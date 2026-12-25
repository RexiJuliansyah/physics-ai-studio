"""M7.0C manifest loading, target-aware event alignment, and cross-boundary provenance."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from scripts.av_lab.wav_io import (
    WavData,
    resolve_safe_relative_path,
    sha256_file,
)


@dataclass(frozen=True)
class M70CPackage:
    """Loaded M7.0C audio preview package (read-only)."""

    root: Path
    manifest_path: Path
    manifest_sha256: str
    manifest: dict[str, Any]
    mode: str
    events: tuple[dict[str, Any], ...]
    voices: tuple[dict[str, Any], ...]


def _read_jsonl(path: Path) -> tuple[dict[str, Any], ...]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                records.append(json.loads(s))
    return tuple(records)


def load_m70c_package(pkg_dir: Path) -> M70CPackage:
    """Load and validate an immutable M7.0C audio preview package directory."""
    manifest_path = pkg_dir / "audio-preview-manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"M7.0C manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("audio_preview_schema_version") != 1:
        raise ValueError(
            f"unsupported audio_preview_schema_version: {manifest.get('audio_preview_schema_version')!r}"
        )
    mode = str(manifest.get("mode", "unknown"))
    artifacts = manifest.get("artifacts") or {}

    events: tuple[dict[str, Any], ...] = ()
    ev_entry = artifacts.get("audio_events_jsonl")
    if isinstance(ev_entry, dict) and ev_entry.get("path"):
        ev_path = resolve_safe_relative_path(pkg_dir, ev_entry["path"])
        if ev_path.is_file():
            events = _read_jsonl(ev_path)

    voices: tuple[dict[str, Any], ...] = ()
    v_entry = artifacts.get("voices_jsonl")
    if isinstance(v_entry, dict) and v_entry.get("path"):
        v_path = resolve_safe_relative_path(pkg_dir, v_entry["path"])
        if v_path.is_file():
            voices = _read_jsonl(v_path)

    return M70CPackage(
        root=pkg_dir,
        manifest_path=manifest_path,
        manifest_sha256=sha256_file(manifest_path),
        manifest=manifest,
        mode=mode,
        events=events,
        voices=voices,
    )


def verify_manifest_wav_hashes(wav: WavData, manifest_entry: dict[str, Any]) -> dict[str, Any]:
    """Cross-check loaded WAV file & PCM payload hashes against manifest metadata."""
    exp_file = manifest_entry.get("sha256_file")
    exp_pcm = manifest_entry.get("sha256_pcm")
    file_ok = (exp_file == wav.sha256_file) if exp_file is not None else None
    pcm_ok = (exp_pcm == wav.sha256_pcm) if exp_pcm is not None else None
    verified = (file_ok is not False) and (pcm_ok is not False) and (file_ok is True or pcm_ok is True)
    return {
        "verified": verified,
        "sha256_file_matched": file_ok,
        "sha256_pcm_matched": pcm_ok,
        "expected_sha256_file": exp_file,
        "expected_sha256_pcm": exp_pcm,
    }


def extract_provenance_from_entry(entry: dict[str, Any] | None) -> dict[str, Any] | None:
    """Preserve the six-boundary provenance contract fields from an M7.0C artifact entry."""
    if not isinstance(entry, dict):
        return None
    keys = (
        "observation_boundary",
        "audio_provenance_class",
        "normalized",
        "normalization_note",
        "gain_and_pan_applied",
        "ducking_applied",
        "nonlinear_master_applied",
        "is_diagnostic_rerender",
        "reconstructs_production_mix",
        "attribution_class",
        "sfx_kind",
        "component",
        "bus",
        "origin",
        "voice_ordinal",
    )
    return {k: entry[k] for k in keys if k in entry}


def _voice_is_included_in_target(voice: dict[str, Any], target_role: str) -> bool:
    if target_role in {"sequence_selected_pre_master", "sequence_selected_audition"}:
        return bool(voice.get("selected", False))
    if target_role == "complement_pre_master":
        return not bool(voice.get("selected", False))
    if target_role in {"sfx_bus_raw", "sfx_bus_ducked"}:
        return str(voice.get("bus", "")).lower() == "sfx"
    if target_role == "ult_bus":
        return str(voice.get("bus", "")).lower() == "ultimate"
    if target_role in {"pre_master_mix", "production_context_sfx"}:
        return True
    if target_role == "duck_envelope":
        # Control envelope is not an acoustic audio mix; triggers drive attenuation curve only.
        return False
    return False


def _classify_event_marker(ev: dict[str, Any]) -> str:
    outcome = ev.get("outcome") or {}
    if outcome.get("status") == "cooldown_suppressed":
        return "suppressed_voice"
    kind = str(ev.get("event_kind", ""))
    tier = str(ev.get("hitstop_tier", ""))
    if kind == "ultimate_activated":
        return "ultimate_activation"
    if kind == "ultimate_ended":
        return "cast_completion"
    if kind == "enraged":
        return "enrage"
    if kind == "projectile_spawned":
        return "projectile_spawn"
    if kind == "projectile_hit":
        return "projectile_hit"
    if kind == "eliminated":
        return "mini_ko" if tier == "MiniKo" else "final_ko"
    if kind in {"impact", "parry", "wall_slam"}:
        return "impact"
    return "other_event"


def build_target_event_alignment(
    manifest: dict[str, Any],
    events: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    voices: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    *,
    target_role: str,
    voice_ordinal: int | None = None,
) -> dict[str, Any]:
    """Build target-aware event and voice markers using actual sample frame offsets."""
    attributions = dict(
        manifest.get("attributions")
        or {
            "activation_to_occurrence": "proven",
            "fallback_ko_punch": "unattributed_fallback",
            "melee_impact_to_cast": None,
            "projectile_to_cast": None,
        }
    )
    window = manifest.get("window")
    selection = manifest.get("selection") or {}

    # Recipe mode (no match timeline)
    if window is None or target_role in {"recipe_voice", "recipe_component", "recipe_audition_mastered"}:
        return {
            "coordinate_space": "recipe_local",
            "target_role": target_role,
            "occurrence_markers_applicable": False,
            "reason": "standalone_recipe_has_no_match_timeline",
            "attributions": attributions,
            "timeline_events": [],
            "suppressed_events": [],
            "included_voices": [],
            "excluded_voices": [],
            "pre_window_overlapping_tails": [],
            "fallback_ko_punches": [],
            "cast_completions": [],
            "voice_metadata": None,
        }

    sr = int(window.get("sample_rate", 48000))
    w0 = int(window["start_sample_frame"])
    w1 = int(window["end_sample_frame"])
    clip_len = int(window["sample_frame_count"])
    f0 = int(window["first_global_frame"])
    samples_per_frame = int(window.get("samples_per_frame", 800))

    # Individual emitted voice / component WAV: voice_local space (do NOT overlay match markers!)
    if target_role in {"emitted_voice", "emitted_component"}:
        v_meta = None
        if voice_ordinal is not None:
            for v in voices:
                if v.get("voice_ordinal") == voice_ordinal:
                    start_g = int(v["start_sample"])
                    v_meta = {
                        **v,
                        "voice_local_start_sample": 0,
                        "voice_local_end_sample": int(v["duration_samples"]),
                        "clip_local_start_sample": start_g - w0,
                        "clip_local_start_ms": float(((start_g - w0) / float(sr)) * 1000.0),
                    }
                    break
        return {
            "coordinate_space": "voice_local",
            "target_role": target_role,
            "occurrence_markers_applicable": False,
            "reason": "individual_voice_wav_uses_voice_local_coordinates_0_to_duration",
            "window": {
                "first_global_frame": f0,
                "start_sample_frame": w0,
                "end_sample_frame": w1,
                "samples_per_frame": samples_per_frame,
                "sample_rate_hz": sr,
            },
            "attributions": attributions,
            "timeline_events": [],
            "suppressed_events": [],
            "included_voices": [],
            "excluded_voices": [],
            "pre_window_overlapping_tails": [],
            "fallback_ko_punches": [],
            "cast_completions": [],
            "voice_metadata": v_meta,
        }

    # Clip-local occurrence target
    sel_src = selection.get("source_index")
    sel_ord = selection.get("original_event_ordinal")
    sel_end_src = selection.get("end_source_index")

    included_voices: list[dict[str, Any]] = []
    excluded_voices: list[dict[str, Any]] = []
    pre_window_tails: list[dict[str, Any]] = []
    fallback_punches: list[dict[str, Any]] = []

    # Track which (source_index, original_event_ordinal, batch_kind) emitted audible voices in this target
    audible_event_keys: set[tuple[Any, Any, Any]] = set()
    for v in voices:
        g_start = int(v["start_sample"])
        g_end = int(v["end_sample"])
        l_start = g_start - w0
        l_end = g_end - w0
        span_start = max(0, l_start)
        span_end = min(clip_len, l_end)
        if span_end <= span_start:
            continue

        audible = _voice_is_included_in_target(v, target_role)
        drives_control = target_role == "duck_envelope" and str(v.get("bus", "")).lower() == "ultimate"
        pre_overlap = bool(v.get("pre_window_tail_overlap", g_start < w0))
        post_clipped = bool(g_end > w1)

        rec = {
            "voice_ordinal": v.get("voice_ordinal"),
            "sfx_kind": v.get("sfx_kind"),
            "bus": v.get("bus"),
            "origin": v.get("origin"),
            "attribution_class": v.get("attribution_class"),
            "selected_in_package": bool(v.get("selected", False)),
            "audible_in_target": audible,
            "drives_control_envelope": drives_control,
            "source_index": v.get("source_index"),
            "original_event_ordinal": v.get("original_event_ordinal"),
            "batch_kind": v.get("batch_kind"),
            "hitstop_tier": v.get("hitstop_tier"),
            "global_frame": int(v["output_frame"]),
            "clip_local_frame": int(v["output_frame"]) - f0,
            "global_start_sample": g_start,
            "global_end_sample": g_end,
            "clip_local_start_sample": l_start,
            "clip_local_end_sample": l_end,
            "clip_local_start_ms": float((l_start / float(sr)) * 1000.0),
            "clip_local_end_ms": float((l_end / float(sr)) * 1000.0),
            "audible_span_local_samples": [span_start, span_end],
            "audible_span_local_ms": [
                float((span_start / float(sr)) * 1000.0),
                float((span_end / float(sr)) * 1000.0),
            ],
            "pre_window_tail_overlap": pre_overlap,
            "post_window_tail_clipped": post_clipped,
            "gain": v.get("gain"),
            "pan": v.get("pan"),
            "projectile_context": v.get("projectile_context"),
        }
        if audible:
            included_voices.append(rec)
            audible_event_keys.add((v.get("source_index"), v.get("original_event_ordinal"), v.get("batch_kind")))
        else:
            excluded_voices.append(rec)
        if pre_overlap:
            pre_window_tails.append(rec)
        if v.get("origin") == "fallback_ko_punch":
            fallback_punches.append(rec)

    timeline_events: list[dict[str, Any]] = []
    suppressed_events: list[dict[str, Any]] = []
    cast_completions: list[dict[str, Any]] = []

    selected_activation_local_sample: int | None = None
    for ev in events:
        g_off = int(ev["audio_sample_frame_offset"])
        l_off = g_off - w0
        g_frame = int(ev["output_frame"])
        l_frame = g_frame - f0
        outcome = ev.get("outcome") or {}
        status = str(outcome.get("status", "unknown"))
        marker_cat = _classify_event_marker(ev)
        ev_key = (ev.get("source_index"), ev.get("original_event_ordinal"), ev.get("batch_kind"))
        is_sel_act = (
            ev.get("event_kind") == "ultimate_activated"
            and ev.get("source_index") == sel_src
            and ev.get("original_event_ordinal") == sel_ord
        )
        if is_sel_act and 0 <= l_off < clip_len:
            selected_activation_local_sample = l_off

        audible_in_target = (status == "emitted") and (ev_key in audible_event_keys)
        ev_rec = {
            "marker_category": marker_cat,
            "event_kind": ev.get("event_kind"),
            "batch_kind": ev.get("batch_kind"),
            "hitstop_tier": ev.get("hitstop_tier"),
            "source_index": ev.get("source_index"),
            "original_event_ordinal": ev.get("original_event_ordinal"),
            "global_frame": g_frame,
            "clip_local_frame": l_frame,
            "global_sample": g_off,
            "clip_local_sample": l_off,
            "clip_local_time_ms": float((l_off / float(sr)) * 1000.0),
            "outcome_status": status,
            "outcome": outcome,
            "is_selected_activation": is_sel_act,
            "audible_in_target": audible_in_target,
        }
        timeline_events.append(ev_rec)
        if status == "cooldown_suppressed":
            suppressed_events.append(ev_rec)
        if ev.get("event_kind") == "ultimate_ended":
            cast_completions.append(
                {
                    **ev_rec,
                    "matches_selected_end_source_index": (
                        sel_end_src is not None and ev.get("source_index") == sel_end_src
                    ),
                }
            )

    duck_starts_local_ms: list[float] = []
    hist = window.get("audio_history") or {}
    for g_duck in hist.get("duck_window_starts_global") or []:
        l_duck = int(g_duck) - w0
        if -10560 <= l_duck <= clip_len:
            duck_starts_local_ms.append(float((l_duck / float(sr)) * 1000.0))

    return {
        "coordinate_space": "clip_local",
        "target_role": target_role,
        "occurrence_markers_applicable": True,
        "reason": None,
        "window": {
            "first_global_frame": f0,
            "last_global_frame": int(window["last_global_frame"]),
            "local_frame_count": int(window["local_frame_count"]),
            "start_sample_frame": w0,
            "end_sample_frame": w1,
            "sample_frame_count": clip_len,
            "samples_per_frame": samples_per_frame,
            "sample_rate_hz": sr,
        },
        "selection": selection,
        "selected_activation_local_sample": selected_activation_local_sample,
        "duck_starts_local_ms": duck_starts_local_ms,
        "attributions": attributions,
        "counts": {
            "timeline_events": len(timeline_events),
            "suppressed_events": len(suppressed_events),
            "included_voices": len(included_voices),
            "excluded_voices": len(excluded_voices),
            "pre_window_overlapping_tails": len(pre_window_tails),
            "fallback_ko_punches": len(fallback_punches),
            "cast_completions": len(cast_completions),
        },
        "timeline_events": timeline_events,
        "suppressed_events": suppressed_events,
        "included_voices": included_voices,
        "excluded_voices": excluded_voices,
        "pre_window_overlapping_tails": pre_window_tails,
        "fallback_ko_punches": fallback_punches,
        "cast_completions": cast_completions,
        "voice_metadata": None,
    }


def analyze_component_energy_group(
    *,
    parent_label: str,
    parent_wav: WavData,
    components: list[tuple[str, WavData]],
    omitted_components: list[str],
) -> dict[str, Any]:
    """Quantify individual component energies vs parent energy & coherent interference."""
    p_arr = parent_wav.samples_f64
    parent_energy = float(np.sum(p_arr * p_arr))
    comp_entries: list[dict[str, Any]] = []
    comp_sum_energy = 0.0
    waveform_sum = np.zeros_like(p_arr) if components else None
    all_shapes_match = True

    for name, c_wav in components:
        c_arr = c_wav.samples_f64
        c_e = float(np.sum(c_arr * c_arr))
        c_peak = float(np.max(np.abs(c_arr))) if c_arr.size else 0.0
        c_rms = float(math.sqrt(c_e / float(c_arr.size))) if c_arr.size else 0.0
        comp_sum_energy += c_e
        if waveform_sum is not None and c_arr.shape == p_arr.shape and c_wav.sample_rate_hz == parent_wav.sample_rate_hz:
            waveform_sum += c_arr
        else:
            all_shapes_match = False
        comp_entries.append(
            {
                "component": name,
                "path": str(c_wav.path.name),
                "sha256_pcm": c_wav.sha256_pcm,
                "energy": c_e,
                "energy_ratio_to_parent": (c_e / parent_energy) if parent_energy > 0.0 else None,
                "peak_linear": c_peak,
                "peak_dbfs": float(20.0 * math.log10(c_peak)) if c_peak > 0.0 else None,
                "rms_linear": c_rms,
                "rms_dbfs": float(20.0 * math.log10(c_rms)) if c_rms > 0.0 else None,
            }
        )

    ratio = (comp_sum_energy / parent_energy) if parent_energy > 0.0 else None
    names = [name for name, _ in components]
    max_abs_err = None
    if omitted_components or not components:
        reason = "incomplete_component_set"
    elif len(set(names)) != len(names) or not all(names):
        reason = "ambiguous_component_identity"
    elif not all_shapes_match or not p_arr.size:
        reason = "sample_grid_mismatch_or_empty"
    else:
        max_abs_err = float(np.max(np.abs(waveform_sum - p_arr)))
        reason = "valid" if max_abs_err <= 1e-6 else "parent_reconstruction_mismatch"
    cross_term = parent_energy - comp_sum_energy if reason == "valid" else None

    return {
        "parent_label": parent_label,
        "parent_sha256_pcm": parent_wav.sha256_pcm,
        "parent_energy": parent_energy,
        "sum_component_energy": comp_sum_energy,
        "energy_sum_to_parent_ratio": ratio,
        "cross_term_energy": cross_term,
        "coherent_interference_note": (
            "sum(E_i) != E_parent whenever components overlap with nonzero phase correlation; "
            "cross_term_energy = E_parent - sum(E_i) (>0 net constructive, <0 net destructive)."
        ),
        "component_energy_coverage": "partial" if omitted_components or not components else "complete",
        "interference_validity": reason,
        "all_components_present": bool(components) and not omitted_components,
        "omitted_components": list(omitted_components),
        "linear_sum_max_abs_err": max_abs_err,
        "components": comp_entries,
    }


def _total_energy_from_metrics(metrics: dict[str, Any]) -> float | None:
    rms = metrics["amplitude"]["aggregate"]["rms_linear"]
    n = metrics["integrity"]["sample_frames"]
    ch = metrics["integrity"]["channels"]
    if rms is None or n <= 0 or ch <= 0:
        return None
    return float((rms * rms) * float(n * ch))


def analyze_stem_energy_summary(stem_metrics_by_role: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Summarize independent bus & partition energies without mastering stems."""
    energies: dict[str, float | None] = {
        role: _total_energy_from_metrics(m) for role, m in stem_metrics_by_role.items()
    }
    e_raw = energies.get("sfx_bus_raw")
    e_duck = energies.get("sfx_bus_ducked")
    e_ult = energies.get("ult_bus")
    e_pre = energies.get("pre_master_mix")
    e_sel = energies.get("sequence_selected_pre_master")
    e_comp = energies.get("complement_pre_master")

    duck_delta_db: float | None = None
    if e_raw is not None and e_duck is not None and e_raw > 0.0 and e_duck > 0.0:
        duck_delta_db = float(10.0 * math.log10(e_duck / e_raw))

    bus_ratio: float | None = None
    bus_cross: float | None = None
    if e_duck is not None and e_ult is not None and e_pre is not None and e_pre > 0.0:
        bus_ratio = float((e_duck + e_ult) / e_pre)
        bus_cross = float(e_pre - (e_duck + e_ult))

    part_ratio: float | None = None
    part_cross: float | None = None
    if e_sel is not None and e_comp is not None and e_pre is not None and e_pre > 0.0:
        part_ratio = float((e_sel + e_comp) / e_pre)
        part_cross = float(e_pre - (e_sel + e_comp))

    return {
        "energies_linear_sum_sq": energies,
        "ducking_sfx_energy_delta_db": duck_delta_db,
        "bus_ducked_plus_ult_energy_ratio_to_pre_master": bus_ratio,
        "bus_cross_term_energy": bus_cross,
        "selected_plus_complement_energy_ratio_to_pre_master": part_ratio,
        "partition_cross_term_energy": part_cross,
        "nonlinear_master_note": (
            "Stems are measured at pre-master Float32 boundaries without independent mastering; "
            "nonlinear MasterBus (60 Hz HPF + tanh) cannot be linearly reconstructed from mastered stems."
        ),
    }


def compare_cross_boundary_targets(
    ref_record: dict[str, Any],
    tgt_record: dict[str, Any],
    *,
    comparison_kind: str,
    expected_linear_gain_db: float | None = None,
) -> dict[str, Any]:
    """Guarded cross-boundary comparison enforcing source, window, and provenance alignment."""
    ref_role = ref_record.get("target_role")
    tgt_role = tgt_record.get("target_role")
    ref_m = ref_record["metrics"]
    tgt_m = tgt_record["metrics"]
    ref_int = ref_m["integrity"]
    tgt_int = tgt_m["integrity"]

    def _reject(status: str, reason: str) -> dict[str, Any]:
        return {
            "comparison_kind": comparison_kind,
            "reference_role": ref_role,
            "target_role": tgt_role,
            "status": status,
            "reason": reason,
            "deltas": None,
        }

    if ref_record.get("source_id") != tgt_record.get("source_id"):
        return _reject("rejected_source_mismatch", "artifacts belong to different source packages")
    if ref_int["sample_rate_hz"] != tgt_int["sample_rate_hz"]:
        return _reject("rejected_sample_rate_mismatch", "sample rates differ")
    if ref_int["sample_frames"] != tgt_int["sample_frames"]:
        return _reject("rejected_window_length_mismatch", "sample frame counts differ")

    allow_channel_change = comparison_kind == "recipe_mono_to_stereo_mastered_audition"
    if not allow_channel_change and ref_int["channels"] != tgt_int["channels"]:
        return _reject("rejected_channel_layout_mismatch", "channel counts differ")

    ref_prov = ref_record.get("provenance") or {}
    tgt_prov = tgt_record.get("provenance") or {}

    if comparison_kind == "full_pre_master_vs_production_master":
        # Strictly require full pre_master_mix (Boundary 5) vs production_context_sfx (Boundary 6)
        if ref_role != "pre_master_mix" or tgt_role != "production_context_sfx":
            return _reject(
                "rejected_mismatched_mix_scope",
                "full_pre_master_vs_production_master requires full pre_master_mix (Boundary 5) "
                "compared against production_context_sfx (Boundary 6); never attribute selected-only "
                "vs full-mix differences to MasterBus processing.",
            )
        if ref_prov.get("nonlinear_master_applied") is not False or tgt_prov.get("nonlinear_master_applied") is not True:
            return _reject(
                "rejected_invalid_provenance",
                "expected nonlinear_master_applied False (pre-master) vs True (production master)",
            )
    elif comparison_kind == "selected_pre_master_vs_safe_audition":
        if ref_role != "sequence_selected_pre_master" or tgt_role != "sequence_selected_audition":
            return _reject(
                "rejected_mismatched_mix_scope",
                "selected_pre_master_vs_safe_audition requires matching selected pre-master and safe audition",
            )
        if tgt_prov.get("nonlinear_master_applied") is not False:
            return _reject(
                "rejected_invalid_provenance",
                "safe audition must be linear attenuation only (nonlinear_master_applied == False)",
            )

    def _diff(a: float | None, b: float | None) -> float | None:
        return float(b - a) if (a is not None and b is not None) else None

    ref_amp = ref_m["amplitude"]["aggregate"]
    tgt_amp = tgt_m["amplitude"]["aggregate"]
    ref_loud = ref_record.get("loudness") or {}
    tgt_loud = tgt_record.get("loudness") or {}

    band_deltas: dict[str, float | None] = {}
    ref_bands = {b["id"]: b for b in (ref_m.get("spectral") or {}).get("bands", [])}
    tgt_bands = {b["id"]: b for b in (tgt_m.get("spectral") or {}).get("bands", [])}
    for bid, rb in ref_bands.items():
        tb = tgt_bands.get(bid)
        if tb is not None:
            band_deltas[bid] = _diff(rb.get("power_dbfs"), tb.get("power_dbfs"))

    deltas: dict[str, Any] = {
        "peak_delta_db": _diff(ref_amp.get("peak_dbfs"), tgt_amp.get("peak_dbfs")),
        "true_peak_delta_dbtp": _diff(ref_loud.get("true_peak_dbtp"), tgt_loud.get("true_peak_dbtp")),
        "rms_delta_db": _diff(ref_amp.get("rms_dbfs"), tgt_amp.get("rms_dbfs")),
        "crest_factor_delta_db": _diff(ref_amp.get("crest_factor_db"), tgt_amp.get("crest_factor_db")),
        "band_power_delta_db": band_deltas,
    }
    if expected_linear_gain_db is not None:
        deltas["expected_linear_attenuation_db"] = float(expected_linear_gain_db)
        if deltas["rms_delta_db"] is not None:
            deltas["rms_vs_expected_gain_residual_db"] = float(
                deltas["rms_delta_db"] - expected_linear_gain_db
            )

    return {
        "comparison_kind": comparison_kind,
        "reference_role": ref_role,
        "target_role": tgt_role,
        "reference_sha256_pcm": ref_int["sha256_pcm"],
        "target_sha256_pcm": tgt_int["sha256_pcm"],
        "reference_channels": ref_int["channels"],
        "target_channels": tgt_int["channels"],
        "sample_frames": ref_int["sample_frames"],
        "status": "valid",
        "reason": None,
        "deltas": deltas,
    }
