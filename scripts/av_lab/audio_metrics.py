"""Core numerical audio analysis: integrity, amplitude, temporal, spectral, stereo, control."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import signal

from scripts.av_lab.wav_io import WavData

EPS_DB_FLOOR = 1e-12
EFFECTIVE_SILENCE_LINEAR = 1e-6  # -120 dBFS
ACTIVE_SAMPLE_THRESHOLD_LINEAR = 1e-5  # -100 dBFS
DUCK_THRESHOLD_LINEAR = 0.999  # gain < 0.999 (~-0.0087 dB) counts as active ducking

FREQUENCY_BAND_SPECS: tuple[tuple[str, str, float, float | None], ...] = (
    ("sub_audible_below_20hz", "< 20 Hz (excl. DC)", 0.0, 20.0),
    ("sub_bass_20_60hz", "20-60 Hz", 20.0, 60.0),
    ("bass_60_250hz", "60-250 Hz", 60.0, 250.0),
    ("low_mid_250_500hz", "250-500 Hz", 250.0, 500.0),
    ("mid_500_2000hz", "500 Hz-2 kHz", 500.0, 2000.0),
    ("upper_mid_2000_4000hz", "2-4 kHz", 2000.0, 4000.0),
    ("presence_4000_6000hz", "4-6 kHz", 4000.0, 6000.0),
    ("brilliance_6000_20000hz", "6-20 kHz", 6000.0, 20000.0),
    ("ultra_20000_nyquist", "20 kHz-Nyquist", 20000.0, None),
)


def _lin_to_dbfs(value: float) -> float | None:
    if not math.isfinite(value) or value <= 0.0:
        return None
    return float(20.0 * math.log10(value))


def _power_to_dbfs(power: float) -> float | None:
    if not math.isfinite(power) or power <= 0.0:
        return None
    return float(10.0 * math.log10(power))


def _bool_run_lengths(mask: np.ndarray) -> list[int]:
    if mask.size == 0 or not bool(np.any(mask)):
        return []
    padded = np.concatenate(([False], mask, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return [int(e - s) for s, e in zip(starts, ends)]


def _integer_full_scale_stats(
    raw_col: np.ndarray, int_min: int, int_max: int
) -> dict[str, Any]:
    # Compare signed integer rails directly, avoiding abs(int16 minimum) overflow.
    pos_mask = raw_col == int_max
    neg_mask = raw_col == int_min
    pos_runs = _bool_run_lengths(pos_mask)
    neg_runs = _bool_run_lengths(neg_mask)
    all_runs = pos_runs + neg_runs
    fs_count = int(np.sum(pos_mask) + np.sum(neg_mask))
    max_run = max(all_runs) if all_runs else 0
    run_count_ge2 = sum(1 for r in all_runs if r >= 2)
    return {
        "full_scale_sample_count": fs_count,
        "positive_full_scale_count": int(np.sum(pos_mask)),
        "negative_full_scale_count": int(np.sum(neg_mask)),
        "negative_int_min_count": int(np.sum(raw_col == int_min)),
        "max_consecutive_full_scale_run": max_run,
        "full_scale_run_count": run_count_ge2,
        "suspected_pcm_clipping": bool(max_run >= 2),
        "confirmed_pcm_clipping": None,
        "float32_over_range_sample_count": None,
    }


def _float_full_scale_stats(col_f64: np.ndarray) -> dict[str, Any]:
    abs_col = np.abs(col_f64)
    return {
        "full_scale_sample_count": int(np.sum(abs_col >= 1.0)),
        "positive_full_scale_count": int(np.sum(col_f64 >= 1.0)),
        "negative_full_scale_count": int(np.sum(col_f64 <= -1.0)),
        "negative_int_min_count": None,
        "max_consecutive_full_scale_run": None,
        "full_scale_run_count": None,
        "suspected_pcm_clipping": None,
        "confirmed_pcm_clipping": None,
        "float32_over_range_sample_count": int(np.sum(abs_col > 1.0)),
    }


def decimate_waveform_minmax(samples_1d: np.ndarray, *, num_bins: int = 2000) -> dict[str, np.ndarray]:
    """Transient-preserving min/max envelope decimation across exact index edges."""
    n = int(samples_1d.shape[0])
    if n == 0:
        empty = np.zeros(0, dtype=np.float64)
        return {"index": empty, "min": empty, "max": empty}
    b = max(1, min(num_bins, n))
    if b == n:
        idx = np.arange(n, dtype=np.float64)
        arr = np.asarray(samples_1d, dtype=np.float64)
        return {"index": idx, "min": arr.copy(), "max": arr.copy()}

    edges = np.floor(np.linspace(0, n, b + 1)).astype(np.int64)
    starts = edges[:-1]
    ends = np.maximum(starts + 1, edges[1:])
    # Compute exact min/max for every slice; fast in numpy via reduceat on starts
    # Ensure strictly increasing starts (guaranteed because b < n)
    mins = np.minimum.reduceat(samples_1d, starts)
    maxs = np.maximum.reduceat(samples_1d, starts)
    centers = 0.5 * (starts + (ends - 1))
    return {"index": centers, "min": mins.astype(np.float64), "max": maxs.astype(np.float64)}


def analyze_integrity(wav: WavData) -> dict[str, Any]:
    """Compute structural container & finite-value signal integrity facts."""
    x = wav.samples_f64
    is_empty = wav.sample_frames == 0
    nan_count = int(np.sum(np.isnan(x)))
    pos_inf_count = int(np.sum(np.isposinf(x)))
    neg_inf_count = int(np.sum(np.isneginf(x)))
    non_finite_count = nan_count + pos_inf_count + neg_inf_count
    has_non_finite = non_finite_count > 0

    if is_empty or has_non_finite:
        is_silent: bool | None = None if has_non_finite else True
        is_eff_silent: bool | None = None if has_non_finite else True
        active_frac: float | None = None if has_non_finite else 0.0
    else:
        peak = float(np.max(np.abs(x)))
        is_silent = peak == 0.0
        is_eff_silent = peak < EFFECTIVE_SILENCE_LINEAR
        frame_peak = np.max(np.abs(x), axis=1)
        active_frac = float(np.mean(frame_peak >= ACTIVE_SAMPLE_THRESHOLD_LINEAR))

    return {
        "sample_rate_hz": wav.sample_rate_hz,
        "channels": wav.channels,
        "bits_per_sample": wav.bits_per_sample,
        "sample_format": wav.sample_format,
        "wav_format_tag": wav.wav_format_tag,
        "effective_format_tag": wav.effective_format_tag,
        "is_floating_point": wav.is_floating_point,
        "sample_frames": wav.sample_frames,
        "duration_secs": float(wav.duration_secs),
        "duration_ms": float(wav.duration_secs * 1000.0),
        "file_bytes": wav.file_bytes,
        "sha256_file": wav.sha256_file,
        "sha256_pcm": wav.sha256_pcm,
        "data_chunk_offset": wav.data_chunk_offset,
        "data_chunk_size": wav.data_chunk_size,
        "riff_chunks": [
            {"id": c.chunk_id, "offset": c.offset, "size": c.size} for c in wav.riff_chunks
        ],
        "is_empty": is_empty,
        "has_non_finite": has_non_finite,
        "non_finite_sample_count": non_finite_count,
        "nan_count": nan_count,
        "pos_inf_count": pos_inf_count,
        "neg_inf_count": neg_inf_count,
        "is_silent": is_silent,
        "is_effectively_silent": is_eff_silent,
        "active_sample_fraction": active_frac,
    }


def _null_amplitude_block(wav: WavData, reason: str, validity: dict[str, Any]) -> dict[str, Any]:
    for key in (
        "peak_linear",
        "peak_dbfs",
        "peak_headroom_db",
        "rms_linear",
        "rms_dbfs",
        "crest_factor_linear",
        "crest_factor_db",
        "dc_offset_linear",
        "dc_offset_dbfs",
        "full_scale_sample_count",
        "suspected_pcm_clipping",
        "confirmed_pcm_clipping",
        "float32_over_range_sample_count",
    ):
        validity[key] = {"status": "unavailable", "reason": reason}

    empty_ch = {
        "peak_linear": None,
        "peak_dbfs": None,
        "peak_headroom_db": None,
        "rms_linear": None,
        "rms_dbfs": None,
        "crest_factor_linear": None,
        "crest_factor_db": None,
        "dc_offset_linear": None,
        "dc_offset_dbfs": None,
        "full_scale_sample_count": None,
        "positive_full_scale_count": None,
        "negative_full_scale_count": None,
        "negative_int_min_count": None,
        "max_consecutive_full_scale_run": None,
        "full_scale_run_count": None,
        "suspected_pcm_clipping": None,
        "confirmed_pcm_clipping": None,
        "float32_over_range_sample_count": None,
    }
    agg = dict(empty_ch)
    agg["max_abs_channel_dc_offset_linear"] = None
    return {
        "aggregation_definitions": {
            "peak_linear": "max absolute sample across all frames and channels",
            "rms_linear": "sqrt(mean(x^2)) across all frames and channels",
            "dc_offset_linear": "mean(x) across all frames and channels (plus max_abs_channel_dc_offset_linear)",
        },
        "aggregate": agg,
        "channels": [{"channel_index": c, **empty_ch} for c in range(wav.channels)],
    }


def analyze_amplitude(
    wav: WavData, integrity: dict[str, Any], validity: dict[str, Any]
) -> dict[str, Any]:
    """Compute lossless per-channel and aggregate amplitude & clipping diagnostics."""
    if integrity["has_non_finite"]:
        return _null_amplitude_block(wav, "non_finite_samples_present", validity)
    if integrity["is_empty"]:
        return _null_amplitude_block(wav, "empty_signal", validity)

    x = wav.samples_f64
    ch_results: list[dict[str, Any]] = []

    for c in range(wav.channels):
        col = x[:, c]
        peak_lin = float(np.max(np.abs(col)))
        peak_db = _lin_to_dbfs(peak_lin)
        headroom_db = -peak_db if peak_db is not None else None
        rms_lin = float(math.sqrt(float(np.mean(col * col))))
        rms_db = _lin_to_dbfs(rms_lin)
        crest_lin = (peak_lin / rms_lin) if rms_lin > 0.0 else None
        crest_db = _lin_to_dbfs(crest_lin) if crest_lin is not None else None
        dc_lin = float(np.mean(col))
        dc_db = _lin_to_dbfs(abs(dc_lin))

        if wav.is_floating_point or wav.raw_int is None or wav.integer_min_value is None or wav.integer_max_value is None:
            fs_stats = _float_full_scale_stats(col)
        else:
            fs_stats = _integer_full_scale_stats(
                wav.raw_int[:, c], wav.integer_min_value, wav.integer_max_value
            )

        ch_results.append(
            {
                "channel_index": c,
                "peak_linear": peak_lin,
                "peak_dbfs": peak_db,
                "peak_headroom_db": headroom_db,
                "rms_linear": rms_lin,
                "rms_dbfs": rms_db,
                "crest_factor_linear": crest_lin,
                "crest_factor_db": crest_db,
                "dc_offset_linear": dc_lin,
                "dc_offset_dbfs": dc_db,
                **fs_stats,
            }
        )

    agg_peak = float(np.max(np.abs(x)))
    agg_peak_db = _lin_to_dbfs(agg_peak)
    agg_headroom = -agg_peak_db if agg_peak_db is not None else None
    agg_rms = float(math.sqrt(float(np.mean(x * x))))
    agg_rms_db = _lin_to_dbfs(agg_rms)
    agg_crest_lin = (agg_peak / agg_rms) if agg_rms > 0.0 else None
    agg_crest_db = _lin_to_dbfs(agg_crest_lin) if agg_crest_lin is not None else None
    agg_dc = float(np.mean(x))
    agg_dc_db = _lin_to_dbfs(abs(agg_dc))
    max_abs_ch_dc = max(abs(ch["dc_offset_linear"]) for ch in ch_results)

    if wav.is_floating_point or wav.raw_int is None:
        agg_fs = {
            "full_scale_sample_count": sum(ch["full_scale_sample_count"] for ch in ch_results),
            "positive_full_scale_count": sum(ch["positive_full_scale_count"] for ch in ch_results),
            "negative_full_scale_count": sum(ch["negative_full_scale_count"] for ch in ch_results),
            "negative_int_min_count": None,
            "max_consecutive_full_scale_run": None,
            "full_scale_run_count": None,
            "suspected_pcm_clipping": None,
            "confirmed_pcm_clipping": None,
            "float32_over_range_sample_count": sum(
                ch["float32_over_range_sample_count"] for ch in ch_results
            ),
        }
        validity["suspected_pcm_clipping"] = {
            "status": "unavailable",
            "reason": "floating_point_preserves_over_range_without_integer_clipping",
        }
        validity["confirmed_pcm_clipping"] = {
            "status": "unavailable",
            "reason": "floating_point_preserves_over_range_without_integer_clipping",
        }
        validity["float32_over_range_sample_count"] = {"status": "valid", "reason": None}
    else:
        agg_fs = {
            "full_scale_sample_count": sum(ch["full_scale_sample_count"] for ch in ch_results),
            "positive_full_scale_count": sum(ch["positive_full_scale_count"] for ch in ch_results),
            "negative_full_scale_count": sum(ch["negative_full_scale_count"] for ch in ch_results),
            "negative_int_min_count": sum(ch["negative_int_min_count"] for ch in ch_results),
            "max_consecutive_full_scale_run": max(
                ch["max_consecutive_full_scale_run"] for ch in ch_results
            ),
            "full_scale_run_count": sum(ch["full_scale_run_count"] for ch in ch_results),
            "suspected_pcm_clipping": any(ch["suspected_pcm_clipping"] for ch in ch_results),
            "confirmed_pcm_clipping": None,
            "float32_over_range_sample_count": None,
        }
        validity["suspected_pcm_clipping"] = {"status": "valid", "reason": None}
        validity["confirmed_pcm_clipping"] = {
            "status": "unavailable",
            "reason": "requires_independent_unclipped_reference_or_saturation_evidence",
        }
        validity["float32_over_range_sample_count"] = {
            "status": "unavailable",
            "reason": "integer_pcm_cannot_exceed_full_scale",
        }

    validity["peak_linear"] = {"status": "valid", "reason": None}
    validity["rms_linear"] = {"status": "valid", "reason": None}
    validity["dc_offset_linear"] = {"status": "valid", "reason": None}
    validity["full_scale_sample_count"] = {"status": "valid", "reason": None}
    validity["peak_dbfs"] = (
        {"status": "valid", "reason": None}
        if agg_peak_db is not None
        else {"status": "unavailable", "reason": "silent_signal"}
    )
    validity["peak_headroom_db"] = validity["peak_dbfs"]
    validity["rms_dbfs"] = (
        {"status": "valid", "reason": None}
        if agg_rms_db is not None
        else {"status": "unavailable", "reason": "silent_signal"}
    )
    validity["crest_factor_db"] = (
        {"status": "valid", "reason": None}
        if agg_crest_db is not None
        else {"status": "unavailable", "reason": "silent_signal"}
    )
    validity["dc_offset_dbfs"] = (
        {"status": "valid", "reason": None}
        if agg_dc_db is not None
        else {"status": "unavailable", "reason": "zero_dc_offset"}
    )

    return {
        "aggregation_definitions": {
            "peak_linear": "max absolute sample across all frames and channels",
            "rms_linear": "sqrt(mean(x^2)) across all frames and channels",
            "dc_offset_linear": "mean(x) across all frames and channels (plus max_abs_channel_dc_offset_linear)",
        },
        "aggregate": {
            "peak_linear": agg_peak,
            "peak_dbfs": agg_peak_db,
            "peak_headroom_db": agg_headroom,
            "rms_linear": agg_rms,
            "rms_dbfs": agg_rms_db,
            "crest_factor_linear": agg_crest_lin,
            "crest_factor_db": agg_crest_db,
            "dc_offset_linear": agg_dc,
            "dc_offset_dbfs": agg_dc_db,
            "max_abs_channel_dc_offset_linear": float(max_abs_ch_dc),
            **agg_fs,
        },
        "channels": ch_results,
    }


def compute_peak_envelope_series(
    samples_f64: np.ndarray, sample_rate_hz: int, *, window_ms: float = 1.0, hop_ms: float = 0.25
) -> dict[str, Any]:
    """Causal sliding peak envelope with right-edge timestamps (no pre-onset leakage)."""
    n = int(samples_f64.shape[0])
    if n == 0:
        return {
            "times_ms": np.zeros(0, dtype=np.float64),
            "peak_linear": np.zeros(0, dtype=np.float64),
            "window_samples": 0,
            "hop_samples": 0,
        }
    mag = np.max(np.abs(samples_f64), axis=1)
    win = max(1, min(int(round(sample_rate_hz * window_ms / 1000.0)), n))
    hop = max(1, min(int(round(sample_rate_hz * hop_ms / 1000.0)), win))

    # Right-edge indices (1-based exclusive end, covering [max(0, end-win), end))
    ends = list(range(hop, n, hop))
    if not ends or ends[-1] != n:
        ends.append(n)
    # Include sample 0 explicitly so t=0 instant impulses are never skipped
    if ends[0] > 1:
        ends.insert(0, 1)

    vals = np.empty(len(ends), dtype=np.float64)
    times = np.empty(len(ends), dtype=np.float64)
    for i, end in enumerate(ends):
        start = max(0, end - win)
        vals[i] = float(np.max(mag[start:end]))
        times[i] = ((end - 1) / float(sample_rate_hz)) * 1000.0

    return {
        "times_ms": times,
        "peak_linear": vals,
        "window_samples": win,
        "hop_samples": hop,
    }


def compute_rms_envelope_series(
    samples_f64: np.ndarray, sample_rate_hz: int, *, window_ms: float = 10.0, hop_ms: float = 2.0
) -> dict[str, Any]:
    """Centered sliding RMS envelope across exact sample blocks."""
    n = int(samples_f64.shape[0])
    if n == 0:
        return {
            "times_ms": np.zeros(0, dtype=np.float64),
            "rms_linear": np.zeros(0, dtype=np.float64),
            "window_samples": 0,
            "hop_samples": 0,
        }
    win = max(1, min(int(round(sample_rate_hz * window_ms / 1000.0)), n))
    hop = max(1, min(int(round(sample_rate_hz * hop_ms / 1000.0)), win))

    frame_power = np.mean(samples_f64 * samples_f64, axis=1)
    csum = np.concatenate(([0.0], np.cumsum(frame_power, dtype=np.float64)))

    starts = list(range(0, n - win + 1, hop))
    if starts[-1] != n - win:
        starts.append(n - win)

    starts_arr = np.asarray(starts, dtype=np.int64)
    ends_arr = starts_arr + win
    mean_sq = np.maximum(0.0, (csum[ends_arr] - csum[starts_arr]) / float(win))
    rms_vals = np.sqrt(mean_sq)
    times_ms = (0.5 * (starts_arr + (ends_arr - 1)) / float(sample_rate_hz)) * 1000.0

    return {
        "times_ms": times_ms,
        "rms_linear": rms_vals,
        "window_samples": win,
        "hop_samples": hop,
    }


def _first_crossing_time_ms(
    times_ms: np.ndarray, values: np.ndarray, threshold: float, *, max_idx: int
) -> float | None:
    sub_v = values[: max_idx + 1]
    hits = np.flatnonzero(sub_v >= threshold)
    if hits.size == 0:
        return None
    idx = int(hits[0])
    if idx == 0:
        return float(times_ms[0])
    v0 = float(values[idx - 1])
    v1 = float(values[idx])
    if v1 > v0:
        frac = (threshold - v0) / (v1 - v0)
        return float(times_ms[idx - 1] + frac * (times_ms[idx] - times_ms[idx - 1]))
    return float(times_ms[idx])


def _rms_decay_time_ms(
    times_ms: np.ndarray, rms_vals: np.ndarray, peak_idx: int, rel_db: float
) -> float | None:
    peak_val = float(rms_vals[peak_idx])
    if peak_val <= 0.0:
        return None
    threshold = peak_val * (10.0 ** (rel_db / 20.0))
    tail_v = rms_vals[peak_idx:]
    tail_t = times_ms[peak_idx:]
    # Reverse running maximum guarantees signal stays permanently below threshold afterward
    trailing_max = np.maximum.accumulate(tail_v[::-1])[::-1]
    below = np.flatnonzero(trailing_max <= threshold)
    if below.size == 0:
        return None
    i = int(below[0])
    if i == 0:
        return 0.0
    v_prev = float(tail_v[i - 1])
    v_curr = float(tail_v[i])
    t_cross = float(tail_t[i])
    if v_prev > threshold >= v_curr and v_prev > v_curr:
        frac = (v_prev - threshold) / (v_prev - v_curr)
        t_cross = float(tail_t[i - 1] + frac * (tail_t[i] - tail_t[i - 1]))
    return max(0.0, t_cross - float(tail_t[0]))


def analyze_temporal(
    wav: WavData,
    integrity: dict[str, Any],
    validity: dict[str, Any],
    *,
    envelope_scope: str = "standalone_wav_unclassified",
    anchor_override_sample: int | None = None,
    anchor_override_reason: str | None = None,
) -> dict[str, Any]:
    """Compute separated peak-envelope attack and RMS-envelope decay/tail metrics."""
    is_composite = envelope_scope == "composite_window_aggregate"
    scope_note_map = {
        "isolated_recipe_or_voice": (
            "Single procedural voice WAV; temporal metrics describe this voice only and do not "
            "establish a complete multi-event Signature cast envelope."
        ),
        "isolated_component": (
            "Single internal DSP component; temporal metrics describe this component layer only."
        ),
        "strict_single_occurrence_clip": (
            "Strict occurrence window containing the proven activation trigger only; melee/projectile "
            "cast attribution remains unknown."
        ),
        "composite_window_aggregate": (
            "Composite mixed audio (runner-context, match-context, production master, or bus stem); "
            "onset, attack, decay, and tail reflect the aggregate window rather than a single cast."
        ),
        "standalone_wav_unclassified": (
            "Standalone WAV without occurrence manifest provenance; temporal metrics describe the file "
            "envelope only without claiming cast-level isolation."
        ),
        "control_signal": "Gain control envelope rather than an acoustic audio signal.",
    }
    scope_note = scope_note_map.get(envelope_scope, scope_note_map["standalone_wav_unclassified"])

    defs = {
        "peak_envelope": {
            "window_ms": 1.0,
            "hop_ms": 0.25,
            "positioning": "causal right-edge window [max(0, end - win), end), timestamp = (end - 1) / sr",
            "reference": "aggregate sample peak_linear (max |x| across all channels)",
            "thresholds": {
                "onset_rel_db": -40.0,
                "attack_low_fraction": 0.10,
                "attack_high_fraction": 0.90,
                "audible_tail_rel_db": [-40.0, -60.0],
                "audible_tail_abs_dbfs": -60.0,
            },
        },
        "rms_envelope": {
            "window_ms": 10.0,
            "hop_ms": 2.0,
            "positioning": "centered sliding block [start, start + win), timestamp = (start + end - 1) / (2 * sr)",
            "reference": "rms_envelope_peak_linear (maximum of the 10 ms RMS envelope itself)",
            "decay_thresholds_rel_rms_peak_db": [-6.0, -20.0, -40.0],
        },
    }

    if integrity["has_non_finite"] or integrity["is_empty"] or integrity["is_silent"]:
        reason = (
            "non_finite_samples_present"
            if integrity["has_non_finite"]
            else ("empty_signal" if integrity["is_empty"] else "silent_signal")
        )
        for k in (
            "peak_time_ms",
            "onset_time_ms",
            "attack_10_90_ms",
            "decay_to_minus20db_ms",
            "audible_tail_rel_minus40db_ms",
        ):
            validity[k] = {"status": "unavailable", "reason": reason}
        return {
            "envelope_scope": envelope_scope,
            "is_composite_mix": is_composite,
            "scope_note": scope_note,
            "peak_reference_definitions": defs,
            "peak_sample_frame": None,
            "peak_time_ms": None,
            "per_channel_peak_time_ms": [None for _ in range(wav.channels)],
            "transient_zoom": {
                "start_sample": 0,
                "end_sample": wav.sample_frames,
                "start_ms": 0.0,
                "end_ms": float(wav.duration_secs * 1000.0),
                "anchor_sample": None,
                "anchor_reason": reason,
            },
            "peak_envelope": {
                "window_samples": 0,
                "hop_samples": 0,
                "onset_time_ms": None,
                "attack_10_90_ms": None,
                "onset_to_peak_ms": None,
                "starts_above_10pct_at_t0": None,
                "audible_tail_rel_minus40db_ms": None,
                "audible_tail_rel_minus60db_ms": None,
                "audible_tail_abs_minus60dbfs_ms": None,
                "tail_truncated_at_clip_end": None,
            },
            "rms_envelope": {
                "window_samples": 0,
                "hop_samples": 0,
                "rms_peak_linear": None,
                "rms_peak_dbfs": None,
                "rms_peak_time_ms": None,
                "decay_to_minus6db_ms": None,
                "decay_to_minus20db_ms": None,
                "decay_to_minus40db_ms": None,
            },
        }

    x = wav.samples_f64
    sr = wav.sample_rate_hz
    n = wav.sample_frames
    abs_x = np.abs(x)
    frame_mag = np.max(abs_x, axis=1)

    peak_sample = int(np.argmax(frame_mag))
    peak_time_ms = (peak_sample / float(sr)) * 1000.0
    peak_linear = float(frame_mag[peak_sample])

    ch_peak_times: list[float | None] = []
    for c in range(wav.channels):
        col_abs = abs_x[:, c]
        if float(np.max(col_abs)) == 0.0:
            ch_peak_times.append(None)
        else:
            ch_peak_times.append((int(np.argmax(col_abs)) / float(sr)) * 1000.0)

    # Causal 1.0 ms peak envelope for attack & audible tail
    p_env = compute_peak_envelope_series(x, sr, window_ms=1.0, hop_ms=0.25)
    p_times = p_env["times_ms"]
    p_vals = p_env["peak_linear"]
    p_peak_idx = int(np.argmax(p_vals))

    onset_thr = peak_linear * (10.0 ** (-40.0 / 20.0))
    onset_ms = _first_crossing_time_ms(p_times, p_vals, onset_thr, max_idx=p_peak_idx)
    t10_ms = _first_crossing_time_ms(p_times, p_vals, 0.10 * peak_linear, max_idx=p_peak_idx)
    t90_ms = _first_crossing_time_ms(p_times, p_vals, 0.90 * peak_linear, max_idx=p_peak_idx)
    attack_10_90_ms = (
        max(0.0, t90_ms - t10_ms) if (t10_ms is not None and t90_ms is not None) else None
    )
    onset_to_peak_ms = max(0.0, peak_time_ms - onset_ms) if onset_ms is not None else None
    starts_above_10 = bool(p_vals[0] >= 0.10 * peak_linear)

    # Audible tail timestamps (last time peak envelope >= threshold)
    def _last_above(thr: float) -> float | None:
        idx = np.flatnonzero(p_vals >= thr)
        return float(p_times[int(idx[-1])]) if idx.size > 0 else None

    tail_rel40 = _last_above(peak_linear * (10.0 ** (-40.0 / 20.0)))
    tail_rel60 = _last_above(peak_linear * (10.0 ** (-60.0 / 20.0)))
    tail_abs60 = _last_above(10.0 ** (-60.0 / 20.0))

    last_5ms_samples = max(1, min(n, int(round(sr * 0.005))))
    tail_truncated = bool(float(np.max(frame_mag[n - last_5ms_samples :])) >= onset_thr)

    # Centered 10.0 ms RMS envelope for decay (referenced to RMS envelope peak)
    r_env = compute_rms_envelope_series(x, sr, window_ms=10.0, hop_ms=2.0)
    r_times = r_env["times_ms"]
    r_vals = r_env["rms_linear"]
    r_peak_idx = int(np.argmax(r_vals))
    r_peak_lin = float(r_vals[r_peak_idx])
    r_peak_db = _lin_to_dbfs(r_peak_lin)
    r_peak_time_ms = float(r_times[r_peak_idx])

    dec6 = _rms_decay_time_ms(r_times, r_vals, r_peak_idx, -6.0)
    dec20 = _rms_decay_time_ms(r_times, r_vals, r_peak_idx, -20.0)
    dec40 = _rms_decay_time_ms(r_times, r_vals, r_peak_idx, -40.0)

    # Short transient zoom window [-5 ms, +45 ms] around anchor (or full clip if <= 60 ms)
    if anchor_override_sample is not None and 0 <= anchor_override_sample < n:
        anchor_smp = int(anchor_override_sample)
        anchor_reason = anchor_override_reason or "event_anchor"
    elif onset_ms is not None:
        anchor_smp = int(round(onset_ms * sr / 1000.0))
        anchor_reason = "detected_onset_minus40db"
    else:
        anchor_smp = peak_sample
        anchor_reason = "sample_peak"

    if wav.duration_secs <= 0.060:
        z_start, z_end = 0, n
    else:
        pre = int(round(0.005 * sr))
        post = int(round(0.045 * sr))
        z_start = max(0, anchor_smp - pre)
        z_end = min(n, anchor_smp + post)
        if z_end <= z_start:
            z_start, z_end = 0, min(n, pre + post)

    status_label = "qualified_composite_window" if is_composite else "valid"
    reason_label = "composite_window_aggregate" if is_composite else None
    validity["peak_time_ms"] = {"status": "valid", "reason": None}
    validity["onset_time_ms"] = {"status": status_label, "reason": reason_label}
    validity["attack_10_90_ms"] = {"status": status_label, "reason": reason_label}
    validity["decay_to_minus20db_ms"] = (
        {"status": status_label, "reason": reason_label}
        if dec20 is not None
        else {"status": "unavailable", "reason": "does_not_decay_below_threshold_before_clip_end"}
    )
    validity["audible_tail_rel_minus40db_ms"] = {"status": status_label, "reason": reason_label}

    return {
        "envelope_scope": envelope_scope,
        "is_composite_mix": is_composite,
        "scope_note": scope_note,
        "peak_reference_definitions": defs,
        "peak_sample_frame": peak_sample,
        "peak_time_ms": float(peak_time_ms),
        "per_channel_peak_time_ms": ch_peak_times,
        "transient_zoom": {
            "start_sample": z_start,
            "end_sample": z_end,
            "start_ms": float((z_start / float(sr)) * 1000.0),
            "end_ms": float((z_end / float(sr)) * 1000.0),
            "anchor_sample": anchor_smp,
            "anchor_reason": anchor_reason,
        },
        "peak_envelope": {
            "window_samples": p_env["window_samples"],
            "hop_samples": p_env["hop_samples"],
            "onset_time_ms": onset_ms,
            "attack_10_90_ms": attack_10_90_ms,
            "onset_to_peak_ms": onset_to_peak_ms,
            "starts_above_10pct_at_t0": starts_above_10,
            "audible_tail_rel_minus40db_ms": tail_rel40,
            "audible_tail_rel_minus60db_ms": tail_rel60,
            "audible_tail_abs_minus60dbfs_ms": tail_abs60,
            "tail_truncated_at_clip_end": tail_truncated,
        },
        "rms_envelope": {
            "window_samples": r_env["window_samples"],
            "hop_samples": r_env["hop_samples"],
            "rms_peak_linear": r_peak_lin,
            "rms_peak_dbfs": r_peak_db,
            "rms_peak_time_ms": r_peak_time_ms,
            "decay_to_minus6db_ms": dec6,
            "decay_to_minus20db_ms": dec20,
            "decay_to_minus40db_ms": dec40,
        },
    }


def compute_display_amplitude_spectrum(
    samples_f64: np.ndarray, sample_rate_hz: int
) -> dict[str, Any]:
    """Hann-windowed coherent-gain-normalized stereo non-cancelling amplitude spectrum."""
    n, channels = samples_f64.shape
    if n <= 1:
        return {
            "freqs_hz": np.zeros(0, dtype=np.float64),
            "amplitude_linear": np.zeros(0, dtype=np.float64),
            "amplitude_dbfs": np.zeros(0, dtype=np.float64),
            "n_fft_display": 0,
            "window_length": n,
            "coherent_gain_sum": 0.0,
        }

    w = signal.windows.hann(n, sym=False)
    s1 = float(np.sum(w))
    if n < 4096:
        n_fft = 4096
    else:
        n_fft = n

    n_fft_bins = (n_fft // 2) + 1
    freqs = (np.arange(n_fft_bins, dtype=np.float64) * float(sample_rate_hz)) / float(n_fft)
    amp_sq_accum = np.zeros(freqs.shape[0], dtype=np.float64)
    even_fft = (n_fft % 2) == 0

    for c in range(channels):
        spec = np.fft.rfft(samples_f64[:, c] * w, n=n_fft)
        mag = np.abs(spec) / s1
        # One-sided coherent amplitude scaling: interior bins x2, DC (and Nyquist if even) x1
        if even_fft:
            mag[1:-1] *= 2.0
        else:
            mag[1:] *= 2.0
        amp_sq_accum += mag * mag

    amp_linear = np.sqrt(amp_sq_accum / float(channels))
    with np.errstate(divide="ignore"):
        amp_dbfs = np.where(amp_linear > 0.0, 20.0 * np.log10(np.maximum(amp_linear, 1e-30)), -300.0)

    return {
        "freqs_hz": freqs,
        "amplitude_linear": amp_linear,
        "amplitude_dbfs": amp_dbfs,
        "n_fft_display": n_fft,
        "window_length": n,
        "coherent_gain_sum": s1,
    }


def compute_welch_psd(samples_f64: np.ndarray, sample_rate_hz: int) -> dict[str, Any]:
    """Welch power spectral density (amplitude^2 / Hz), stereo power-averaged."""
    n, channels = samples_f64.shape
    if n < 2:
        return {
            "freqs_hz": np.zeros(0, dtype=np.float64),
            "psd_linear_per_hz": np.zeros(0, dtype=np.float64),
            "psd_dbfs_per_hz": np.zeros(0, dtype=np.float64),
            "nperseg": 0,
            "noverlap": 0,
        }
    nperseg = min(4096, n)
    noverlap = nperseg // 2
    psd_accum = None
    freqs = None
    for c in range(channels):
        f, pxx = signal.welch(
            samples_f64[:, c],
            fs=float(sample_rate_hz),
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
            detrend=False,
            scaling="density",
        )
        freqs = f
        psd_accum = pxx if psd_accum is None else (psd_accum + pxx)
    assert freqs is not None and psd_accum is not None
    psd_mean = psd_accum / float(channels)
    with np.errstate(divide="ignore"):
        psd_db = np.where(psd_mean > 0.0, 10.0 * np.log10(np.maximum(psd_mean, 1e-30)), -300.0)
    return {
        "freqs_hz": freqs,
        "psd_linear_per_hz": psd_mean,
        "psd_dbfs_per_hz": psd_db,
        "nperseg": nperseg,
        "noverlap": noverlap,
    }


def compute_stft_spectrogram(samples_f64: np.ndarray, sample_rate_hz: int) -> dict[str, Any]:
    """Hann-windowed coherent-gain STFT spectrogram (stereo power-averaged, dBFS)."""
    n, channels = samples_f64.shape
    if n < 2:
        return {
            "freqs_hz": np.zeros(0, dtype=np.float64),
            "times_ms": np.zeros(0, dtype=np.float64),
            "magnitude_dbfs": np.zeros((0, 0), dtype=np.float64),
            "nperseg": 0,
            "noverlap": 0,
            "nfft": 0,
        }
    nperseg = min(1024, n)
    noverlap = (3 * nperseg) // 4
    if noverlap >= nperseg:
        noverlap = nperseg - 1
    nfft = max(2048, 1 << (nperseg - 1).bit_length())

    pow_accum = None
    freqs = None
    times = None
    for c in range(channels):
        f, t, zxx = signal.stft(
            samples_f64[:, c],
            fs=float(sample_rate_hz),
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft,
            detrend=False,
            return_onesided=True,
            boundary="zeros",
            padded=True,
            scaling="spectrum",
        )
        # scipy scaling='spectrum' divides by sum(w); double interior bins for one-sided sine peak = 0 dBFS
        mag = np.abs(zxx)
        if nfft % 2 == 0:
            mag[1:-1, :] *= 2.0
        else:
            mag[1:, :] *= 2.0
        p = mag * mag
        freqs = f
        times = t
        pow_accum = p if pow_accum is None else (pow_accum + p)

    assert freqs is not None and times is not None and pow_accum is not None
    mean_pow = pow_accum / float(channels)
    with np.errstate(divide="ignore"):
        db = np.where(mean_pow > 0.0, 10.0 * np.log10(np.maximum(mean_pow, 1e-30)), -300.0)
    return {
        "freqs_hz": freqs,
        "times_ms": times * 1000.0,
        "magnitude_dbfs": db,
        "nperseg": nperseg,
        "noverlap": noverlap,
        "nfft": nfft,
    }


def analyze_spectral(
    wav: WavData, integrity: dict[str, Any], validity: dict[str, Any]
) -> dict[str, Any]:
    """Compute exact Parseval band energy, spectral descriptors, Welch PSD & dominant peaks."""
    nyquist = wav.sample_rate_hz / 2.0
    scaling_docs = {
        "parseval_band_fft": "unwindowed exact N-point rFFT per channel; one-sided mean-square power P_c[k] = w_k * |X_c[k]|^2 / N^2 (w_k=1 at DC and even-N Nyquist, w_k=2 for interior bins); stereo power = mean_c(P_c[k]) (anti-phase non-cancelling)",
        "amplitude_spectrum": "periodic Hann window length N, coherent-gain normalized by S1=sum(w), one-sided interior bins x2 so unit sine peaks at 0.0 dBFS",
        "welch_psd": "scipy.signal.welch per channel (Hann, 50% overlap, detrend=False, scaling='density', units amplitude^2/Hz / dBFS/Hz), stereo power-averaged",
        "stft_spectrogram": "scipy.signal.stft per channel (Hann, nperseg=min(1024,N), 75% overlap, nfft>=2048, scaling='spectrum' with one-sided interior x2), stereo power-averaged, fixed display colorbar [-100, 0] dBFS",
        "descriptors_weighting": "power-weighted across AC bins (k >= 1, DC excluded) using non-cancelling stereo power P_ac[k]",
    }

    if integrity["has_non_finite"] or integrity["is_empty"]:
        reason = "non_finite_samples_present" if integrity["has_non_finite"] else "empty_signal"
        for k in (
            "spectral_centroid_hz",
            "spectral_bandwidth_hz",
            "spectral_rolloff_85_hz",
            "spectral_rolloff_95_hz",
        ):
            validity[k] = {"status": "unavailable", "reason": reason}
        return {
            "nyquist_hz": nyquist,
            "scaling_definitions": scaling_docs,
            "resolution": {
                "native_fft_length": 0,
                "native_df_hz": None,
                "display_fft_length": 0,
                "display_fft_df_hz": None,
            },
            "parseval": {
                "time_domain_mean_square": None,
                "freq_domain_mean_square": None,
                "absolute_error": None,
                "relative_error": None,
                "bins_counted": 0,
                "total_rfft_bins": 0,
            },
            "dc_energy": {
                "mean_square_power": None,
                "power_dbfs": None,
                "energy_fraction": None,
                "bin_count": 0,
            },
            "bands": [],
            "descriptors": {
                "spectral_centroid_hz": None,
                "spectral_bandwidth_hz": None,
                "spectral_rolloff_85_hz": None,
                "spectral_rolloff_95_hz": None,
            },
            "dominant_peaks": [],
            "welch_summary": {"nperseg": 0, "noverlap": 0, "peak_psd_dbfs_per_hz": None, "peak_psd_freq_hz": None},
            "stft_settings": {"window": "hann", "nperseg": 0, "noverlap": 0, "nfft": 0},
        }

    x = wav.samples_f64
    sr = wav.sample_rate_hz
    n = wav.sample_frames
    channels = wav.channels

    # Exact N-point Parseval one-sided power spectrum per channel (odd & even N exact).
    # Compute k * sr / n directly (instead of rfftfreq(n, 1/sr)) to avoid 1-ULP Nyquist overshoot.
    n_bins = (n // 2) + 1
    freqs = (np.arange(n_bins, dtype=np.float64) * float(sr)) / float(n)
    weights = np.full(n_bins, 2.0, dtype=np.float64)
    weights[0] = 1.0
    if n % 2 == 0 and n_bins > 1:
        weights[-1] = 1.0

    power_accum = np.zeros(n_bins, dtype=np.float64)
    inv_n2 = 1.0 / (float(n) * float(n))
    for c in range(channels):
        spec_c = np.fft.rfft(x[:, c], n=n)
        power_accum += weights * (spec_c.real * spec_c.real + spec_c.imag * spec_c.imag) * inv_n2
    power_mean = power_accum / float(channels)

    time_ms = float(np.mean(x * x))
    freq_ms = float(np.sum(power_mean))
    abs_err = abs(freq_ms - time_ms)
    rel_err = abs_err / max(1.0, time_ms) if time_ms > 0.0 else abs_err

    dc_pow = float(power_mean[0])
    dc_frac = (dc_pow / freq_ms) if freq_ms > 0.0 else None

    # Exact non-overlapping 9-band partition covering every k >= 1 bin ONCE
    active_band_indices = [
        idx for idx, (_, _, low, _) in enumerate(FREQUENCY_BAND_SPECS) if low <= nyquist
    ]
    highest_active_idx = active_band_indices[-1] if active_band_indices else -1
    ac_freqs = freqs[1:]
    ac_power = power_mean[1:]

    bins_counted = 1  # DC bin k == 0
    bands_out: list[dict[str, Any]] = []
    for idx, (band_id, label, low, high_spec) in enumerate(FREQUENCY_BAND_SPECS):
        if low > nyquist:
            bands_out.append(
                {
                    "id": band_id,
                    "label": label,
                    "nominal_low_hz": low,
                    "nominal_high_hz": high_spec,
                    "effective_low_hz": None,
                    "effective_high_hz": None,
                    "status": "unavailable_above_nyquist",
                    "resolution_limited": False,
                    "bin_count": 0,
                    "mean_square_power": None,
                    "power_dbfs": None,
                    "energy_fraction": None,
                    "ac_energy_fraction": None,
                }
            )
            continue

        is_highest = idx == highest_active_idx
        eff_high = nyquist if (high_spec is None or high_spec > nyquist) else high_spec
        if high_spec is not None and high_spec > nyquist:
            status = "partial_nyquist_clamped"
        elif is_highest and low == nyquist:
            status = "nyquist_boundary_point"
        else:
            status = "valid"

        if idx == 0:
            # Strictly > 0 Hz (excludes DC k == 0)
            low_mask = ac_freqs > 0.0
        else:
            low_mask = ac_freqs >= low

        if is_highest:
            high_mask = np.ones_like(ac_freqs, dtype=bool)
        else:
            high_mask = ac_freqs < eff_high

        mask = low_mask & high_mask
        b_count = int(np.sum(mask))
        bins_counted += b_count
        b_pow = float(np.sum(ac_power[mask])) if b_count > 0 else 0.0
        ac_total_pow = float(np.sum(ac_power))
        b_frac = (b_pow / freq_ms) if freq_ms > 0.0 else None
        b_ac_frac = (b_pow / ac_total_pow) if ac_total_pow > 0.0 else None
        bands_out.append(
            {
                "id": band_id,
                "label": label,
                "nominal_low_hz": low,
                "nominal_high_hz": high_spec,
                "effective_low_hz": low,
                "effective_high_hz": float(eff_high),
                "status": status,
                "resolution_limited": bool(b_count == 0),
                "bin_count": b_count,
                "mean_square_power": b_pow,
                "power_dbfs": _power_to_dbfs(b_pow),
                "energy_fraction": b_frac,
                "ac_energy_fraction": b_ac_frac,
            }
        )

    assert bins_counted == n_bins, f"FFT bin partition mismatch: {bins_counted} != {n_bins}"

    # Spectral descriptors on AC power (k >= 1, DC excluded)
    ac_total = float(np.sum(ac_power))
    if ac_total <= 0.0 or ac_freqs.size == 0:
        ac_reason = "silent_signal" if integrity["is_silent"] else "no_ac_spectral_energy"
        descriptors = {
            "spectral_centroid_hz": None,
            "spectral_bandwidth_hz": None,
            "spectral_rolloff_85_hz": None,
            "spectral_rolloff_95_hz": None,
        }
        for k in descriptors:
            validity[k] = {"status": "unavailable", "reason": ac_reason}
    else:
        centroid = float(np.sum(ac_freqs * ac_power) / ac_total)
        variance = float(np.sum(((ac_freqs - centroid) ** 2) * ac_power) / ac_total)
        bandwidth = float(math.sqrt(max(0.0, variance)))
        cum_frac = np.cumsum(ac_power) / ac_total
        r85_idx = int(np.searchsorted(cum_frac, 0.85, side="left"))
        r95_idx = int(np.searchsorted(cum_frac, 0.95, side="left"))
        r85 = float(ac_freqs[min(r85_idx, ac_freqs.size - 1)])
        r95 = float(ac_freqs[min(r95_idx, ac_freqs.size - 1)])
        descriptors = {
            "spectral_centroid_hz": centroid,
            "spectral_bandwidth_hz": bandwidth,
            "spectral_rolloff_85_hz": r85,
            "spectral_rolloff_95_hz": r95,
        }
        for k in descriptors:
            validity[k] = {"status": "valid", "reason": None}

    # Display amplitude spectrum & dominant peaks
    disp = compute_display_amplitude_spectrum(x, sr)
    dominant_peaks: list[dict[str, Any]] = []
    if disp["freqs_hz"].size >= 3 and ac_total > 0.0:
        d_freqs = disp["freqs_hz"]
        d_db = disp["amplitude_dbfs"]
        ac_db = d_db[1:]
        max_db = float(np.max(ac_db))
        if max_db > -120.0:
            df_disp = float(sr) / float(disp["n_fft_display"])
            min_dist_bins = max(2, int(round(25.0 / max(df_disp, 1e-6))))
            min_height = max(-90.0, max_db - 40.0)
            peak_indices, props = signal.find_peaks(
                ac_db, height=min_height, prominence=6.0, distance=min_dist_bins
            )
            # Sort by amplitude descending, take top 5
            order = np.argsort(ac_db[peak_indices])[::-1][:5]
            for oi in order:
                p_idx_ac = int(peak_indices[oi])
                k = p_idx_ac + 1  # full-spectrum bin index
                # Parabolic sub-bin interpolation in dB (frequency and peak amplitude)
                if 1 <= k < d_db.size - 1:
                    y0, y1, y2 = float(d_db[k - 1]), float(d_db[k]), float(d_db[k + 1])
                    denom = y0 - 2.0 * y1 + y2
                    delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
                    delta = max(-0.5, min(0.5, delta))
                    amp_db_interp = y1 - 0.25 * (y0 - y2) * delta
                else:
                    delta = 0.0
                    amp_db_interp = float(d_db[k])
                freq_interp = (k + delta) * df_disp
                dominant_peaks.append(
                    {
                        "frequency_hz": float(min(nyquist, max(0.0, freq_interp))),
                        "amplitude_dbfs": float(amp_db_interp),
                        "amplitude_linear": float(10.0 ** (amp_db_interp / 20.0)),
                        "prominence_db": float(props["prominences"][oi]),
                    }
                )

    welch = compute_welch_psd(x, sr)
    if welch["freqs_hz"].size > 1 and ac_total > 0.0:
        w_ac_db = welch["psd_dbfs_per_hz"][1:]
        w_peak_i = int(np.argmax(w_ac_db))
        welch_summary = {
            "nperseg": welch["nperseg"],
            "noverlap": welch["noverlap"],
            "peak_psd_dbfs_per_hz": float(w_ac_db[w_peak_i]),
            "peak_psd_freq_hz": float(welch["freqs_hz"][w_peak_i + 1]),
        }
    else:
        welch_summary = {
            "nperseg": welch["nperseg"],
            "noverlap": welch["noverlap"],
            "peak_psd_dbfs_per_hz": None,
            "peak_psd_freq_hz": None,
        }

    stft_nperseg = min(1024, n) if n >= 2 else 0
    stft_noverlap = ((3 * stft_nperseg) // 4) if stft_nperseg >= 2 else 0
    if stft_nperseg >= 2 and stft_noverlap >= stft_nperseg:
        stft_noverlap = stft_nperseg - 1
    stft_nfft = max(2048, 1 << (stft_nperseg - 1).bit_length()) if stft_nperseg >= 2 else 0

    return {
        "nyquist_hz": float(nyquist),
        "scaling_definitions": scaling_docs,
        "resolution": {
            "native_fft_length": n,
            "native_df_hz": float(sr / float(n)),
            "display_fft_length": int(disp["n_fft_display"]),
            "display_fft_df_hz": (
                float(sr / float(disp["n_fft_display"])) if disp["n_fft_display"] > 0 else None
            ),
        },
        "parseval": {
            "time_domain_mean_square": time_ms,
            "freq_domain_mean_square": freq_ms,
            "absolute_error": abs_err,
            "relative_error": rel_err,
            "bins_counted": bins_counted,
            "total_rfft_bins": n_bins,
        },
        "dc_energy": {
            "mean_square_power": dc_pow,
            "power_dbfs": _power_to_dbfs(dc_pow),
            "energy_fraction": dc_frac,
            "bin_count": 1,
        },
        "bands": bands_out,
        "descriptors": descriptors,
        "dominant_peaks": dominant_peaks,
        "welch_summary": welch_summary,
        "stft_settings": {
            "window": "hann",
            "nperseg": stft_nperseg,
            "noverlap": stft_noverlap,
            "nfft": stft_nfft,
        },
    }


def analyze_stereo(
    wav: WavData,
    integrity: dict[str, Any],
    validity: dict[str, Any],
    *,
    measurement_category: str = "standalone_unclassified",
) -> dict[str, Any]:
    """Compute stereo balance, correlation, Mid/Side energy, and mono compatibility."""
    def _unavail(reason: str) -> dict[str, Any]:
        for k in ("channel_energy_balance_db", "stereo_correlation", "mono_downmix_loss_db"):
            validity[k] = {"status": "unavailable", "reason": reason}
        return {
            "stereo_applicable": False,
            "reason": reason,
            "left": None,
            "right": None,
            "channel_energy_balance_db": None,
            "energy_pan_index": None,
            "stereo_correlation": None,
            "mid_rms_linear": None,
            "mid_rms_dbfs": None,
            "side_rms_linear": None,
            "side_rms_dbfs": None,
            "mid_energy_fraction": None,
            "side_energy_fraction": None,
            "side_to_mid_db": None,
            "mono_downmix_loss_db": None,
            "mono_compatibility": None,
        }

    if measurement_category == "control_signal":
        return _unavail("not_applicable_control_signal")
    if wav.channels == 1:
        return _unavail("mono_input_1_channel")
    if wav.channels != 2:
        return _unavail("unsupported_channel_count_for_stereo_metrics")
    if integrity["has_non_finite"]:
        return _unavail("non_finite_samples_present")
    if integrity["is_empty"]:
        return _unavail("empty_signal")

    left = wav.samples_f64[:, 0]
    right = wav.samples_f64[:, 1]
    e_l = float(np.sum(left * left))
    e_r = float(np.sum(right * right))
    peak_l = float(np.max(np.abs(left)))
    peak_r = float(np.max(np.abs(right)))
    rms_l = float(math.sqrt(e_l / float(wav.sample_frames)))
    rms_r = float(math.sqrt(e_r / float(wav.sample_frames)))

    left_block = {
        "peak_linear": peak_l,
        "peak_dbfs": _lin_to_dbfs(peak_l),
        "rms_linear": rms_l,
        "rms_dbfs": _lin_to_dbfs(rms_l),
    }
    right_block = {
        "peak_linear": peak_r,
        "peak_dbfs": _lin_to_dbfs(peak_r),
        "rms_linear": rms_r,
        "rms_dbfs": _lin_to_dbfs(rms_r),
    }

    if e_l == 0.0 and e_r == 0.0:
        for k in ("channel_energy_balance_db", "stereo_correlation", "mono_downmix_loss_db"):
            validity[k] = {"status": "unavailable", "reason": "silent_signal"}
        return {
            "stereo_applicable": True,
            "reason": "silent_signal",
            "left": left_block,
            "right": right_block,
            "channel_energy_balance_db": None,
            "energy_pan_index": None,
            "stereo_correlation": None,
            "mid_rms_linear": 0.0,
            "mid_rms_dbfs": None,
            "side_rms_linear": 0.0,
            "side_rms_dbfs": None,
            "mid_energy_fraction": None,
            "side_energy_fraction": None,
            "side_to_mid_db": None,
            "mono_downmix_loss_db": None,
            "mono_compatibility": None,
        }

    # Energy balance & pan index
    energy_pan = float((e_r - e_l) / (e_r + e_l))
    if e_l > 0.0 and e_r > 0.0:
        balance_db: float | None = float(10.0 * math.log10(e_r / e_l))
        validity["channel_energy_balance_db"] = {"status": "valid", "reason": None}
    else:
        balance_db = None
        validity["channel_energy_balance_db"] = {
            "status": "unavailable",
            "reason": "single_channel_silent_hard_panned",
        }

    # Pearson AC stereo correlation
    l_ac = left - float(np.mean(left))
    r_ac = right - float(np.mean(right))
    var_l = float(np.sum(l_ac * l_ac))
    var_r = float(np.sum(r_ac * r_ac))
    if var_l > 0.0 and var_r > 0.0:
        corr = float(np.sum(l_ac * r_ac) / math.sqrt(var_l * var_r))
        corr = max(-1.0, min(1.0, corr))
        validity["stereo_correlation"] = {"status": "valid", "reason": None}
    else:
        corr = None
        corr_reason = (
            "single_channel_zero_variance_hard_panned"
            if (e_l == 0.0 or e_r == 0.0)
            else "zero_ac_variance_in_at_least_one_channel"
        )
        validity["stereo_correlation"] = {"status": "unavailable", "reason": corr_reason}

    # Energy-conserving Mid/Side (M = 0.5*(L+R), S = 0.5*(L-R); E_M + E_S == 0.5*(E_L + E_R))
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    e_m = float(np.sum(mid * mid))
    e_s = float(np.sum(side * side))
    e_tot = e_m + e_s
    mid_rms = float(math.sqrt(e_m / float(wav.sample_frames)))
    side_rms = float(math.sqrt(e_s / float(wav.sample_frames)))
    mid_frac = float(e_m / e_tot) if e_tot > 0.0 else None
    side_frac = float(e_s / e_tot) if e_tot > 0.0 else None

    if e_m > 0.0 and e_s > 0.0:
        side_to_mid_db: float | None = float(10.0 * math.log10(e_s / e_m))
    else:
        side_to_mid_db = None

    if e_m > 0.0 and e_tot > 0.0:
        mono_loss_db: float | None = float(10.0 * math.log10(e_m / e_tot))
        validity["mono_downmix_loss_db"] = {"status": "valid", "reason": None}
    else:
        mono_loss_db = None
        validity["mono_downmix_loss_db"] = {
            "status": "unavailable",
            "reason": "total_mono_cancellation",
        }

    # Mono compatibility indicator
    if mono_loss_db is None or (corr is not None and corr < 0.0) or (mid_frac is not None and mid_frac < 0.25):
        mono_compat = "phase_cancellation_risk"
    elif (corr is None) or (corr < 0.5) or (mono_loss_db < -1.5):
        mono_compat = "moderate_width_or_hard_pan"
    else:
        mono_compat = "compatible"

    return {
        "stereo_applicable": True,
        "reason": None,
        "left": left_block,
        "right": right_block,
        "channel_energy_balance_db": balance_db,
        "energy_pan_index": energy_pan,
        "stereo_correlation": corr,
        "mid_rms_linear": mid_rms,
        "mid_rms_dbfs": _lin_to_dbfs(mid_rms),
        "side_rms_linear": side_rms,
        "side_rms_dbfs": _lin_to_dbfs(side_rms),
        "mid_energy_fraction": mid_frac,
        "side_energy_fraction": side_frac,
        "side_to_mid_db": side_to_mid_db,
        "mono_downmix_loss_db": mono_loss_db,
        "mono_compatibility": mono_compat,
    }


def analyze_control_signal(wav: WavData, integrity: dict[str, Any]) -> dict[str, Any]:
    """Analyze a gain/attenuation control envelope such as stems/duck_envelope.wav."""
    if integrity["has_non_finite"] or integrity["is_empty"]:
        return {
            "min_gain_linear": None,
            "max_gain_linear": None,
            "mean_gain_linear": None,
            "min_gain_db": None,
            "max_attenuation_db": None,
            "duck_threshold_linear": DUCK_THRESHOLD_LINEAR,
            "ducked_sample_count": 0,
            "ducked_duration_ms": 0.0,
            "ducked_fraction": None,
            "duck_intervals_ms": [],
        }

    curve = wav.samples_f64[:, 0]
    sr = wav.sample_rate_hz
    min_g = float(np.min(curve))
    max_g = float(np.max(curve))
    mean_g = float(np.mean(curve))
    min_g_db = _lin_to_dbfs(min_g)
    max_atten_db = (-min_g_db) if min_g_db is not None else None

    duck_mask = curve < DUCK_THRESHOLD_LINEAR
    ducked_count = int(np.sum(duck_mask))
    ducked_ms = (ducked_count / float(sr)) * 1000.0
    ducked_frac = ducked_count / float(wav.sample_frames)

    intervals: list[dict[str, Any]] = []
    if ducked_count > 0:
        padded = np.concatenate(([False], duck_mask, [False]))
        diff = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        for s, e in zip(starts, ends):
            seg = curve[s:e]
            seg_min = float(np.min(seg))
            intervals.append(
                {
                    "start_sample": int(s),
                    "end_sample": int(e),
                    "start_ms": float((s / float(sr)) * 1000.0),
                    "end_ms": float((e / float(sr)) * 1000.0),
                    "duration_ms": float(((e - s) / float(sr)) * 1000.0),
                    "min_gain_linear": seg_min,
                    "min_gain_db": _lin_to_dbfs(seg_min),
                }
            )

    return {
        "min_gain_linear": min_g,
        "max_gain_linear": max_g,
        "mean_gain_linear": mean_g,
        "min_gain_db": min_g_db,
        "max_attenuation_db": max_atten_db,
        "duck_threshold_linear": DUCK_THRESHOLD_LINEAR,
        "ducked_sample_count": ducked_count,
        "ducked_duration_ms": float(ducked_ms),
        "ducked_fraction": float(ducked_frac),
        "duck_intervals_ms": intervals,
    }


def analyze_wav_core(
    wav: WavData,
    *,
    measurement_category: str = "standalone_unclassified",
    envelope_scope: str = "standalone_wav_unclassified",
    anchor_override_sample: int | None = None,
    anchor_override_reason: str | None = None,
) -> dict[str, Any]:
    """Run all pure-NumPy/SciPy core metrics for one loaded WAV."""
    validity: dict[str, Any] = {}
    integrity = analyze_integrity(wav)
    amplitude = analyze_amplitude(wav, integrity, validity)

    if measurement_category == "control_signal":
        control = analyze_control_signal(wav, integrity)
        temporal = None
        spectral = None
        stereo = analyze_stereo(wav, integrity, validity, measurement_category=measurement_category)
        for k in (
            "peak_time_ms",
            "onset_time_ms",
            "attack_10_90_ms",
            "decay_to_minus20db_ms",
            "spectral_centroid_hz",
            "spectral_bandwidth_hz",
        ):
            validity[k] = {"status": "unavailable", "reason": "not_applicable_control_signal"}
    else:
        control = None
        temporal = analyze_temporal(
            wav,
            integrity,
            validity,
            envelope_scope=envelope_scope,
            anchor_override_sample=anchor_override_sample,
            anchor_override_reason=anchor_override_reason,
        )
        spectral = analyze_spectral(wav, integrity, validity)
        stereo = analyze_stereo(wav, integrity, validity, measurement_category=measurement_category)

    return {
        "integrity": integrity,
        "amplitude": amplitude,
        "temporal": temporal,
        "spectral": spectral,
        "stereo": stereo,
        "control_signal": control,
        "metric_validity": validity,
    }
