"""FFmpeg EBU R128 / ITU-R BS.1770-4 loudness and true-peak measurement."""

from __future__ import annotations

from functools import lru_cache
import math
import re
import subprocess
from typing import Any

import numpy as np

from scripts.av_lab import FFMPEG_TIMEOUT_SECS
from scripts.av_lab.wav_io import WavData

TRUE_PEAK_RESAMPLING_NOTE = (
    "FFmpeg ebur128 estimates ITU-R BS.1770-4 true peak via internal 4x oversampling FIR filter; "
    "source WAV samples are never resampled, clipped, padded, or normalized."
)


@lru_cache(maxsize=1)
def probe_ffmpeg_versions() -> dict[str, str | None]:
    """Query FFmpeg and FFprobe version banners once per process."""
    out: dict[str, str | None] = {"ffmpeg_version": None, "ffprobe_version": None}
    for exe, key in (("ffmpeg", "ffmpeg_version"), ("ffprobe", "ffprobe_version")):
        try:
            proc = subprocess.run(
                [exe, "-version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=15,
                check=True,
            )
            first_line = next((l.strip() for l in proc.stdout.splitlines() if l.strip()), None)
            out[key] = first_line
        except (OSError, subprocess.SubprocessError):
            out[key] = None
    return out


def _parse_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    txt = raw.strip().lower()
    if txt in {"-inf", "inf", "+inf", "nan", "-nan"}:
        return None
    try:
        val = float(txt)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def _parse_ebur128_summary(stderr_text: str) -> dict[str, float | None]:
    """Extract EOF Summary fields from FFmpeg ebur128 stderr output."""
    lines = stderr_text.splitlines()
    start_idx = None
    for i in range(len(lines) - 1, -1, -1):
        if "Summary:" in lines[i]:
            start_idx = i
            break
    if start_idx is None:
        return {}

    sec = None
    parsed: dict[str, float | None] = {
        "summary_i_lufs": None,
        "summary_i_threshold_lufs": None,
        "summary_lra_lu": None,
        "summary_lra_threshold_lufs": None,
        "summary_lra_low_lufs": None,
        "summary_lra_high_lufs": None,
        "summary_sample_peak_dbfs": None,
        "summary_true_peak_dbtp": None,
    }
    num_re = re.compile(r"([+-]?(?:\d+(?:\.\d+)?|inf|nan))", re.IGNORECASE)
    for line in lines[start_idx + 1 :]:
        s = line.strip()
        if s.startswith("Integrated loudness:"):
            sec = "I"
            continue
        if s.startswith("Loudness range:"):
            sec = "LRA"
            continue
        if s.startswith("Sample peak:"):
            sec = "SP"
            continue
        if s.startswith("True peak:"):
            sec = "TP"
            continue
        if not s:
            continue

        if sec == "I":
            if s.startswith("I:"):
                m = num_re.search(s[2:])
                parsed["summary_i_lufs"] = _parse_float(m.group(1) if m else None)
            elif s.startswith("Threshold:"):
                m = num_re.search(s[10:])
                parsed["summary_i_threshold_lufs"] = _parse_float(m.group(1) if m else None)
        elif sec == "LRA":
            if s.startswith("LRA:"):
                m = num_re.search(s[4:])
                parsed["summary_lra_lu"] = _parse_float(m.group(1) if m else None)
            elif s.startswith("Threshold:"):
                m = num_re.search(s[10:])
                parsed["summary_lra_threshold_lufs"] = _parse_float(m.group(1) if m else None)
            elif s.startswith("LRA low:"):
                m = num_re.search(s[8:])
                parsed["summary_lra_low_lufs"] = _parse_float(m.group(1) if m else None)
            elif s.startswith("LRA high:"):
                m = num_re.search(s[9:])
                parsed["summary_lra_high_lufs"] = _parse_float(m.group(1) if m else None)
        elif sec == "SP" and s.startswith("Peak:"):
            m = num_re.search(s[5:])
            parsed["summary_sample_peak_dbfs"] = _parse_float(m.group(1) if m else None)
        elif sec == "TP" and s.startswith("Peak:"):
            m = num_re.search(s[5:])
            parsed["summary_true_peak_dbtp"] = _parse_float(m.group(1) if m else None)
    return parsed


def _parse_ametadata_frames(stdout_text: str) -> list[dict[str, float | None]]:
    """Parse 10 Hz ametadata frames emitted by ebur128=metadata=1."""
    frames: list[dict[str, float | None]] = []
    cur: dict[str, float | None] | None = None
    pts_re = re.compile(r"pts_time:([+-]?\d+(?:\.\d+)?)")
    for line in stdout_text.splitlines():
        s = line.strip()
        if s.startswith("frame:"):
            if cur is not None:
                frames.append(cur)
            m = pts_re.search(s)
            cur = {"pts_time": _parse_float(m.group(1) if m else None)}
            continue
        if cur is not None and "=" in s:
            k, v = s.split("=", 1)
            cur[k.strip()] = _parse_float(v.strip())
    if cur is not None:
        frames.append(cur)
    return frames


def _window_has_nonzero_energy(wav: WavData, end_time_secs: float, window_secs: float) -> bool:
    """Check directly against source samples whether [end - window, end] has non-zero audio."""
    sr = wav.sample_rate_hz
    end_idx = min(wav.sample_frames, max(0, int(round(end_time_secs * sr))))
    start_idx = max(0, int(round((end_time_secs - window_secs) * sr)))
    if end_idx <= start_idx:
        return False
    seg = wav.samples_f64[start_idx:end_idx, :]
    return bool(np.any(seg != 0.0))


def _unavailable_loudness(
    *,
    reason: str,
    measurement_category: str,
    dual_mono: bool,
    versions: dict[str, str | None],
    validity: dict[str, Any] | None,
) -> dict[str, Any]:
    if validity is not None:
        for k in (
            "true_peak_dbtp",
            "momentary_max_lufs",
            "short_term_max_lufs",
            "integrated_lufs",
            "lra_lu",
        ):
            validity[k] = {"status": "unavailable", "reason": reason}
    return {
        "method": "ffmpeg_ebur128_bs1770_4",
        "ffmpeg_version": versions.get("ffmpeg_version"),
        "ffprobe_version": versions.get("ffprobe_version"),
        "measurement_category": measurement_category,
        "ebur128_dualmono": dual_mono,
        "metadata_precision_decimals": 3,
        "summary_precision_decimals": 1,
        "true_peak_internal_resampling_note": TRUE_PEAK_RESAMPLING_NOTE,
        "reason": reason,
        "true_peak_dbtp": None,
        "true_peak_linear": None,
        "true_peak_source": None,
        "true_peak_status": "unavailable",
        "true_peak_over_sample_peak_db": None,
        "momentary_max_lufs": None,
        "momentary_valid_window_count": 0,
        "momentary_status": "unavailable",
        "momentary_reason": reason,
        "short_term_max_lufs": None,
        "short_term_valid_window_count": 0,
        "short_term_status": "unavailable",
        "short_term_reason": reason,
        "integrated_lufs": None,
        "integrated_threshold_lufs": None,
        "integrated_status": "unavailable",
        "integrated_reason": reason,
        "lra_lu": None,
        "lra_low_lufs": None,
        "lra_high_lufs": None,
        "lra_threshold_lufs": None,
        "lra_status": "unavailable",
        "lra_reason": reason,
        "warnings": [],
    }


def measure_loudness_ebur128(
    wav: WavData,
    core_metrics: dict[str, Any],
    *,
    measurement_category: str = "standalone_unclassified",
    dual_mono: bool = False,
    timeout_secs: int = FFMPEG_TIMEOUT_SECS,
) -> dict[str, Any]:
    """Measure ITU-R BS.1770-4 / EBU R128 loudness and true peak via FFmpeg ebur128."""
    versions = probe_ffmpeg_versions()
    integrity = core_metrics["integrity"]
    validity = core_metrics.get("metric_validity")

    if measurement_category == "control_signal":
        return _unavailable_loudness(
            reason="not_applicable_control_signal",
            measurement_category=measurement_category,
            dual_mono=dual_mono,
            versions=versions,
            validity=validity,
        )
    if integrity["has_non_finite"]:
        return _unavailable_loudness(
            reason="non_finite_samples_present",
            measurement_category=measurement_category,
            dual_mono=dual_mono,
            versions=versions,
            validity=validity,
        )
    if integrity["is_empty"]:
        return _unavailable_loudness(
            reason="empty_signal",
            measurement_category=measurement_category,
            dual_mono=dual_mono,
            versions=versions,
            validity=validity,
        )
    if integrity["is_silent"]:
        return _unavailable_loudness(
            reason="silent_signal",
            measurement_category=measurement_category,
            dual_mono=dual_mono,
            versions=versions,
            validity=validity,
        )

    dm_opt = ":dualmono=true" if dual_mono else ""
    filter_graph = f"ebur128=peak=true+sample:metadata=1{dm_opt},ametadata=mode=print:file=-"
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(wav.path),
        "-filter_complex",
        filter_graph,
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_secs,
        check=True,
    )

    summary = _parse_ebur128_summary(proc.stderr)
    frames = _parse_ametadata_frames(proc.stdout)
    duration = wav.duration_secs
    warnings: list[str] = []

    # 1. True Peak (dBTP): cross-check EOF Summary against 10 Hz metadata
    sum_tp_db = summary.get("summary_true_peak_dbtp")
    meta_tp_lin = None
    for fr in reversed(frames):
        val = fr.get("lavfi.r128.true_peak")
        if val is not None and val > 0.0:
            meta_tp_lin = val
            break

    tp_dbtp: float | None = None
    tp_lin: float | None = None
    tp_source: str | None = None
    tp_status = "unavailable"
    tp_reason: str | None = "ebur128_true_peak_unavailable"

    if meta_tp_lin is not None and sum_tp_db is not None:
        meta_tp_db = 20.0 * math.log10(meta_tp_lin)
        # Summary rounds to 0.1 dB; if metadata agrees within 0.06 dB, keep 3-decimal metadata precision.
        # Otherwise a peak occurred in the trailing partial < 100 ms window after the last metadata frame.
        if abs(meta_tp_db - sum_tp_db) <= 0.06:
            tp_dbtp = float(meta_tp_db)
            tp_lin = float(meta_tp_lin)
            tp_source = "ebur128_metadata_verified_by_summary"
        else:
            tp_dbtp = float(sum_tp_db)
            tp_lin = float(10.0 ** (sum_tp_db / 20.0))
            tp_source = "ebur128_summary_trailing_window"
        tp_status = "valid"
        tp_reason = None
    elif sum_tp_db is not None:
        tp_dbtp = float(sum_tp_db)
        tp_lin = float(10.0 ** (sum_tp_db / 20.0))
        tp_source = "ebur128_summary_short_clip"
        tp_status = "valid"
        tp_reason = None
    elif meta_tp_lin is not None:
        tp_dbtp = float(20.0 * math.log10(meta_tp_lin))
        tp_lin = float(meta_tp_lin)
        tp_source = "ebur128_metadata_only"
        tp_status = "valid"
        tp_reason = None

    sample_peak_dbfs = core_metrics["amplitude"]["aggregate"]["peak_dbfs"]
    tp_over_sp = (
        float(tp_dbtp - sample_peak_dbfs)
        if (tp_dbtp is not None and sample_peak_dbfs is not None)
        else None
    )

    # 2. Momentary Loudness (M): complete 400 ms windows only (do NOT apply integrated -70 LUFS gate)
    valid_m_vals: list[float] = []
    if duration >= 0.4 - 1e-9:
        for idx, fr in enumerate(frames):
            # 10 Hz frames: index 0..2 cover 0.1..0.3 s (< 400 ms); index >= 3 covers complete 400 ms
            pts = fr.get("pts_time")
            eff_end = (idx + 1) * 0.1
            if idx < 3 and (pts is None or pts < 0.3 - 1e-6):
                continue
            m_val = fr.get("lavfi.r128.M")
            if m_val is None:
                continue
            if _window_has_nonzero_energy(wav, eff_end, 0.4):
                valid_m_vals.append(m_val)

    if duration < 0.4 - 1e-9:
        m_max: float | None = None
        m_status = "unavailable"
        m_reason: str | None = "duration_below_400ms_momentary_window"
    elif not valid_m_vals:
        m_max = None
        m_status = "unavailable"
        m_reason = "no_nonzero_complete_400ms_windows"
    else:
        m_max = float(max(valid_m_vals))
        m_status = "valid"
        m_reason = None

    # 3. Short-Term Loudness (S): complete 3000 ms windows only (do NOT apply integrated gate)
    valid_s_vals: list[float] = []
    if duration >= 3.0 - 1e-9:
        for idx, fr in enumerate(frames):
            pts = fr.get("pts_time")
            eff_end = (idx + 1) * 0.1
            if idx < 29 and (pts is None or pts < 2.9 - 1e-6):
                continue
            s_val = fr.get("lavfi.r128.S")
            if s_val is None:
                continue
            if _window_has_nonzero_energy(wav, eff_end, 3.0):
                valid_s_vals.append(s_val)

    if duration < 3.0 - 1e-9:
        s_max: float | None = None
        s_status = "unavailable"
        s_reason: str | None = "duration_below_3000ms_short_term_window"
    elif not valid_s_vals:
        s_max = None
        s_status = "unavailable"
        s_reason = "no_nonzero_complete_3000ms_windows"
    else:
        s_max = float(max(valid_s_vals))
        s_status = "valid"
        s_reason = None

    # 4. Integrated Loudness (I): requires >= 400 ms AND at least one BS.1770-4 block > -70 LUFS
    sum_i = summary.get("summary_i_lufs")
    sum_i_thr = summary.get("summary_i_threshold_lufs")
    meta_i = frames[-1].get("lavfi.r128.I") if frames else None
    has_abs_gated_block = any(m > -70.0 for m in valid_m_vals)

    i_val: float | None = None
    i_thr: float | None = None
    if duration < 0.4 - 1e-9:
        i_status = "unavailable"
        i_reason: str | None = "duration_below_400ms_ebur128_block"
    elif not has_abs_gated_block or (sum_i == -70.0 and sum_i_thr == 0.0):
        i_status = "unavailable"
        i_reason = "below_bs1770_absolute_gate_minus70_lufs"
    else:
        if meta_i is not None and sum_i is not None and abs(meta_i - sum_i) <= 0.15:
            i_val = float(meta_i)
        elif sum_i is not None:
            i_val = float(sum_i)
        elif meta_i is not None:
            i_val = float(meta_i)
        i_thr = float(sum_i_thr) if sum_i_thr is not None else None
        if i_val is None:
            i_status = "unavailable"
            i_reason = "ebur128_integrated_parse_unavailable"
        elif duration < 3.0 - 1e-9:
            i_status = "qualified_short_duration"
            i_reason = "duration_below_3000ms_program_window"
            warnings.append(
                f"Clip duration ({duration:.3f} s < 3.0 s) is shorter than standard program-level "
                "EBU R128 windows; integrated LUFS reflects gated 400 ms blocks only."
            )
        else:
            i_status = "valid"
            i_reason = None

    # 5. Loudness Range (LRA): requires >= 3.0 s, >= 2 gated 3 s blocks, and < 60 s stability qualification
    sum_lra = summary.get("summary_lra_lu")
    sum_lra_thr = summary.get("summary_lra_threshold_lufs")
    sum_lra_low = summary.get("summary_lra_low_lufs")
    sum_lra_high = summary.get("summary_lra_high_lufs")
    meta_lra = frames[-1].get("lavfi.r128.LRA") if frames else None
    meta_lra_low = frames[-1].get("lavfi.r128.LRA.low") if frames else None
    meta_lra_high = frames[-1].get("lavfi.r128.LRA.high") if frames else None
    gated_s_count = sum(1 for s in valid_s_vals if s > -70.0)
    uninit_lra = (
        sum_lra == 0.0
        and sum_lra_thr == 0.0
        and sum_lra_low == 0.0
        and sum_lra_high == 0.0
    )

    lra_val: float | None = None
    lra_low: float | None = None
    lra_high: float | None = None
    lra_thr: float | None = None
    if duration < 3.0 - 1e-9:
        lra_status = "unavailable"
        lra_reason: str | None = "duration_below_3000ms_short_term_window"
    elif gated_s_count < 2 or uninit_lra:
        lra_status = "unavailable"
        lra_reason = "insufficient_gated_short_term_blocks"
    else:
        lra_val = float(meta_lra) if (meta_lra is not None and sum_lra is not None and abs(meta_lra - sum_lra) <= 0.15) else (float(sum_lra) if sum_lra is not None else None)
        lra_low = float(meta_lra_low) if meta_lra_low is not None else (float(sum_lra_low) if sum_lra_low is not None else None)
        lra_high = float(meta_lra_high) if meta_lra_high is not None else (float(sum_lra_high) if sum_lra_high is not None else None)
        lra_thr = float(sum_lra_thr) if sum_lra_thr is not None else None
        if lra_val is None:
            lra_status = "unavailable"
            lra_reason = "ebur128_lra_parse_unavailable"
        elif duration < 60.0 - 1e-9:
            lra_status = "qualified_short_duration"
            lra_reason = "duration_below_60s_lra_stability_window"
            warnings.append(
                f"Clip duration ({duration:.3f} s < 60.0 s) is below EBU Tech 3342 stability length; "
                "LRA is exploratory only and does not represent broadcast-level program LRA."
            )
        else:
            lra_status = "valid"
            lra_reason = None

    if validity is not None:
        validity["true_peak_dbtp"] = {"status": tp_status, "reason": tp_reason}
        validity["momentary_max_lufs"] = {"status": m_status, "reason": m_reason}
        validity["short_term_max_lufs"] = {"status": s_status, "reason": s_reason}
        validity["integrated_lufs"] = {"status": i_status, "reason": i_reason}
        validity["lra_lu"] = {"status": lra_status, "reason": lra_reason}

    return {
        "method": "ffmpeg_ebur128_bs1770_4",
        "ffmpeg_version": versions.get("ffmpeg_version"),
        "ffprobe_version": versions.get("ffprobe_version"),
        "measurement_category": measurement_category,
        "ebur128_dualmono": dual_mono,
        "metadata_precision_decimals": 3,
        "summary_precision_decimals": 1,
        "true_peak_internal_resampling_note": TRUE_PEAK_RESAMPLING_NOTE,
        "reason": None,
        "true_peak_dbtp": tp_dbtp,
        "true_peak_linear": tp_lin,
        "true_peak_source": tp_source,
        "true_peak_status": tp_status,
        "true_peak_over_sample_peak_db": tp_over_sp,
        "momentary_max_lufs": m_max,
        "momentary_valid_window_count": len(valid_m_vals),
        "momentary_status": m_status,
        "momentary_reason": m_reason,
        "short_term_max_lufs": s_max,
        "short_term_valid_window_count": len(valid_s_vals),
        "short_term_status": s_status,
        "short_term_reason": s_reason,
        "integrated_lufs": i_val,
        "integrated_threshold_lufs": i_thr,
        "integrated_status": i_status,
        "integrated_reason": i_reason,
        "lra_lu": lra_val,
        "lra_low_lufs": lra_low,
        "lra_high_lufs": lra_high,
        "lra_threshold_lufs": lra_thr,
        "lra_status": lra_status,
        "lra_reason": lra_reason,
        "warnings": warnings,
    }
