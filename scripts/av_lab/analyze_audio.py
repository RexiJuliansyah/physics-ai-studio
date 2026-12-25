#!/usr/bin/env python3
"""KUROK2D M7.0D Audio Analysis Pipeline — single CLI entry point (wav | package | batch)."""

from __future__ import annotations

import argparse
import fnmatch
import math
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any

# Support direct execution (`python scripts/av_lab/analyze_audio.py`) and module execution (`python -m ...`)
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib
import numpy as np
import PIL
import scipy
import soundfile as sf

from scripts.av_lab import (
    ANALYZER_NAME,
    ANALYZER_VERSION,
    AUDIO_ANALYSIS_SCHEMA_VERSION,
    FFMPEG_TIMEOUT_SECS,
    MAX_BATCH_ITEMS,
    MAX_INPUT_WAV_BYTES,
    MAX_OUTPUT_BYTES_PER_RUN,
    MAX_TARGETS_PER_PACKAGE,
)
from scripts.av_lab.audio_metrics import analyze_wav_core
from scripts.av_lab.audio_plots import (
    SPECTROGRAM_VMAX_DB,
    SPECTROGRAM_VMIN_DB,
    render_target_plots,
)
from scripts.av_lab.event_align import (
    M70CPackage,
    analyze_component_energy_group,
    analyze_stem_energy_summary,
    build_target_event_alignment,
    compare_cross_boundary_targets,
    extract_provenance_from_entry,
    load_m70c_package,
    verify_manifest_wav_hashes,
)
from scripts.av_lab.loudness import measure_loudness_ebur128, probe_ffmpeg_versions
from scripts.av_lab.wav_io import (
    OutputBudget,
    PathSafetyError,
    ResourceLimitError,
    WavData,
    WavFormatError,
    dump_strict_json,
    load_wav_lossless,
    publish_bytes_exclusive,
    resolve_safe_relative_path,
    validate_and_create_output_dir,
)


def _analyzer_metadata() -> dict[str, Any]:
    ff = probe_ffmpeg_versions()
    return {
        "name": ANALYZER_NAME,
        "version": ANALYZER_VERSION,
        "python_version": platform.python_version(),
        "dependencies": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "soundfile": sf.__version__,
            "libsndfile": sf.__libsndfile_version__,
            "pillow": PIL.__version__,
        },
        "ffmpeg_version": ff.get("ffmpeg_version"),
        "ffprobe_version": ff.get("ffprobe_version"),
    }


def _resource_limits_dict() -> dict[str, int]:
    return {
        "max_input_wav_bytes": MAX_INPUT_WAV_BYTES,
        "max_output_bytes_per_run": MAX_OUTPUT_BYTES_PER_RUN,
        "ffmpeg_timeout_secs": FFMPEG_TIMEOUT_SECS,
        "max_targets_per_package": MAX_TARGETS_PER_PACKAGE,
        "max_batch_items": MAX_BATCH_ITEMS,
    }


def _sanitize_slug(raw: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_.")
    return slug or "target"


def _load_group_member(pkg_dir: Path, entry: dict[str, Any]) -> WavData:
    wav = load_wav_lossless(resolve_safe_relative_path(pkg_dir, entry["path"]))
    if entry.get("sha256_pcm") != wav.sha256_pcm:
        raise ValueError(f"Component group PCM identity mismatch for {entry['path']}")
    return wav


def _fmt_opt(val: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "`null`"
    return f"{val:{fmt}}{suffix}"


def _infer_standalone_category(path: Path) -> str:
    name = path.name.lower()
    if name == "duck_envelope.wav":
        return "control_signal"
    if name in {"mastered_sfx_pcm.wav", "production_context_sfx.wav"} or "legacy-reel" in name or name == "demo.wav":
        return "production_mastered_pcm"
    if "audition" in name:
        return "diagnostic_audition"
    return "standalone_unclassified"


def _infer_standalone_scope(category: str) -> str:
    if category == "control_signal":
        return "control_signal"
    if category == "production_mastered_pcm":
        return "composite_window_aggregate"
    return "standalone_wav_unclassified"


def _build_target_report_md(doc: dict[str, Any]) -> str:
    src = doc["source"]
    integ = doc["integrity"]
    amp = doc["amplitude"]["aggregate"]
    loud = doc["loudness"]
    st = doc["stereo"]
    lines = [
        f"# Audio Analysis Report — `{src['label']}`",
        "",
        f"- **Schema:** `audio_analysis_schema_version: {doc['audio_analysis_schema_version']}`",
        f"- **Status:** `{doc['status']}`",
        f"- **Source Path:** `{src['path']}`",
        f"- **Measurement Category:** `{src['measurement_category']}`",
        f"- **Format:** `{integ['sample_format']}` | `{integ['sample_rate_hz']} Hz` | `{integ['channels']} ch` | `{integ['sample_frames']}` frames (`{integ['duration_ms']:.2f} ms`)",
        f"- **RIFF Data Offset:** `{integ['data_chunk_offset']}` B (`{integ['data_chunk_size']}` B PCM) | `sha256_pcm`: `{integ['sha256_pcm']}`",
        "",
        "## Amplitude & Integrity",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Peak (linear / dBFS) | {_fmt_opt(amp['peak_linear'], '.5f')} / {_fmt_opt(amp['peak_dbfs'], '+.2f', ' dBFS')} |",
        f"| Peak Headroom | {_fmt_opt(amp['peak_headroom_db'], '+.2f', ' dB')} |",
        f"| RMS (linear / dBFS) | {_fmt_opt(amp['rms_linear'], '.5f')} / {_fmt_opt(amp['rms_dbfs'], '+.2f', ' dBFS')} |",
        f"| Crest Factor | {_fmt_opt(amp['crest_factor_db'], '.2f', ' dB')} |",
        f"| DC Offset | {_fmt_opt(amp['dc_offset_linear'], '+.3e')} |",
        f"| Full-Scale Samples / Max Run / Runs >=2 | `{amp['full_scale_sample_count']}` / `{amp['max_consecutive_full_scale_run']}` / `{amp['full_scale_run_count']}` |",
        f"| Suspected / Confirmed PCM Clipping | `{amp['suspected_pcm_clipping']}` / `{amp['confirmed_pcm_clipping']}` |",
        f"| Float32 Over-Range Samples (`|x| > 1.0`) | `{amp['float32_over_range_sample_count']}` |",
        f"| Non-Finite Samples | `{integ['non_finite_sample_count']}` |",
        "",
    ]

    if doc["control_signal"] is not None:
        ctl = doc["control_signal"]
        lines.extend(
            [
                "## Control Signal (Gain & Attenuation)",
                "",
                "| Metric | Value |",
                "|---|---|",
                f"| Min / Max Gain (linear) | {_fmt_opt(ctl['min_gain_linear'], '.5f')} / {_fmt_opt(ctl['max_gain_linear'], '.5f')} |",
                f"| Min Gain / Max Attenuation (dB) | {_fmt_opt(ctl['min_gain_db'], '+.3f', ' dB')} / {_fmt_opt(ctl['max_attenuation_db'], '.3f', ' dB')} |",
                f"| Ducked Duration / Fraction | `{ctl['ducked_duration_ms']:.2f} ms` (`{(ctl['ducked_fraction'] or 0.0) * 100.0:.2f}%`) |",
                f"| Active Ducking Intervals | `{len(ctl['duck_intervals_ms'])}` |",
                "",
            ]
        )
    else:
        temp = doc["temporal"]
        spec = doc["spectral"]
        desc = spec["descriptors"]
        lines.extend(
            [
                "## Loudness & True Peak (FFmpeg EBU R128)",
                "",
                "| Metric | Value | Status / Reason |",
                "|---|---|---|",
                f"| True Peak | {_fmt_opt(loud['true_peak_dbtp'], '+.2f', ' dBTP')} (TP-SP: {_fmt_opt(loud['true_peak_over_sample_peak_db'], '+.2f', ' dB')}) | `{loud['true_peak_status']}` (`{loud['true_peak_source']}`) |",
                f"| Integrated Loudness (I) | {_fmt_opt(loud['integrated_lufs'], '.2f', ' LUFS')} | `{loud['integrated_status']}` (`{loud['integrated_reason']}`) |",
                f"| Momentary Max (M, 400 ms) | {_fmt_opt(loud['momentary_max_lufs'], '.2f', ' LUFS')} | `{loud['momentary_status']}` (`{loud['momentary_reason']}`) |",
                f"| Short-Term Max (S, 3 s) | {_fmt_opt(loud['short_term_max_lufs'], '.2f', ' LUFS')} | `{loud['short_term_status']}` (`{loud['short_term_reason']}`) |",
                f"| Loudness Range (LRA) | {_fmt_opt(loud['lra_lu'], '.2f', ' LU')} | `{loud['lra_status']}` (`{loud['lra_reason']}`) |",
                "",
                "## Temporal & Envelope",
                "",
                f"- **Scope:** `{temp['envelope_scope']}` (`is_composite_mix={temp['is_composite_mix']}`) — {temp['scope_note']}",
                f"- **Peak Envelope (1 ms causal):** onset={_fmt_opt(temp['peak_envelope']['onset_time_ms'], '.2f', ' ms')}, attack(10-90%)={_fmt_opt(temp['peak_envelope']['attack_10_90_ms'], '.2f', ' ms')}, peak={_fmt_opt(temp['peak_time_ms'], '.2f', ' ms')}, tail(-40 dB rel)={_fmt_opt(temp['peak_envelope']['audible_tail_rel_minus40db_ms'], '.1f', ' ms')}",
                f"- **RMS Envelope (10 ms centered):** peak={_fmt_opt(temp['rms_envelope']['rms_peak_dbfs'], '+.2f', ' dBFS')}, decay(-6/-20/-40 dB)={_fmt_opt(temp['rms_envelope']['decay_to_minus6db_ms'], '.1f', ' ms')} / {_fmt_opt(temp['rms_envelope']['decay_to_minus20db_ms'], '.1f', ' ms')} / {_fmt_opt(temp['rms_envelope']['decay_to_minus40db_ms'], '.1f', ' ms')}",
                "",
                "## Spectral & Stereo",
                "",
                f"- **Descriptors (AC power-weighted):** centroid={_fmt_opt(desc['spectral_centroid_hz'], '.1f', ' Hz')}, bandwidth={_fmt_opt(desc['spectral_bandwidth_hz'], '.1f', ' Hz')}, rolloff(85%/95%)={_fmt_opt(desc['spectral_rolloff_85_hz'], '.1f', ' Hz')} / {_fmt_opt(desc['spectral_rolloff_95_hz'], '.1f', ' Hz')}",
                f"- **Parseval Verification:** rel_err=`{spec['parseval']['relative_error']}` | bins=`{spec['parseval']['bins_counted']}/{spec['parseval']['total_rfft_bins']}`",
                f"- **Stereo:** applicable=`{st['stereo_applicable']}` | correlation={_fmt_opt(st['stereo_correlation'], '+.4f')} | balance={_fmt_opt(st['channel_energy_balance_db'], '+.2f', ' dB')} | mono_loss={_fmt_opt(st['mono_downmix_loss_db'], '+.2f', ' dB')} | compat=`{st['mono_compatibility']}`",
                "",
            ]
        )

    if doc["warnings"]:
        lines.append("## Warnings")
        lines.append("")
        for w in doc["warnings"]:
            lines.append(f"- {w}")
        lines.append("")

    lines.append("## Generated Artifacts")
    lines.append("")
    for art in doc["artifacts"]:
        lines.append(f"- `{art['path']}` (`{art['bytes']}` B, `sha256={art['sha256'][:12]}`)")
    lines.append("")
    return "\n".join(lines)


def analyze_single_target(
    wav_path: Path,
    out_dir: Path,
    *,
    budget: OutputBudget,
    label: str,
    measurement_category: str,
    envelope_scope: str,
    provenance: dict[str, Any] | None = None,
    manifest_hash_check: dict[str, Any] | None = None,
    alignment: dict[str, Any] | None = None,
    duck_wav: WavData | None = None,
    dual_mono: bool = False,
    relative_spectrum: bool = False,
    skip_loudness: bool = False,
    emit_plots: bool = True,
) -> dict[str, Any]:
    """Load one WAV incrementally, compute metrics + loudness + plots, publish, and release arrays."""
    wav = load_wav_lossless(wav_path)
    anchor_smp = (
        alignment.get("selected_activation_local_sample")
        if (alignment and alignment.get("occurrence_markers_applicable"))
        else None
    )
    anchor_reason = "selected_ultimate_activation" if anchor_smp is not None else None
    core = analyze_wav_core(
        wav,
        measurement_category=measurement_category,
        envelope_scope=envelope_scope,
        anchor_override_sample=anchor_smp,
        anchor_override_reason=anchor_reason,
    )

    if skip_loudness:
        versions = probe_ffmpeg_versions()
        loudness: dict[str, Any] = {
            "method": "skipped_by_cli_flag",
            "ffmpeg_version": versions.get("ffmpeg_version"),
            "ffprobe_version": versions.get("ffprobe_version"),
            "measurement_category": measurement_category,
            "ebur128_dualmono": dual_mono,
            "reason": "skipped_by_cli_flag",
            "true_peak_dbtp": None,
            "true_peak_linear": None,
            "true_peak_source": None,
            "true_peak_status": "unavailable",
            "true_peak_over_sample_peak_db": None,
            "momentary_max_lufs": None,
            "momentary_valid_window_count": 0,
            "momentary_status": "unavailable",
            "momentary_reason": "skipped_by_cli_flag",
            "short_term_max_lufs": None,
            "short_term_valid_window_count": 0,
            "short_term_status": "unavailable",
            "short_term_reason": "skipped_by_cli_flag",
            "integrated_lufs": None,
            "integrated_threshold_lufs": None,
            "integrated_status": "unavailable",
            "integrated_reason": "skipped_by_cli_flag",
            "lra_lu": None,
            "lra_low_lufs": None,
            "lra_high_lufs": None,
            "lra_threshold_lufs": None,
            "lra_status": "unavailable",
            "lra_reason": "skipped_by_cli_flag",
            "warnings": [],
        }
    else:
        loudness = measure_loudness_ebur128(
            wav,
            core,
            measurement_category=measurement_category,
            dual_mono=dual_mono,
        )

    warnings: list[str] = list(loudness.get("warnings") or [])
    if core["integrity"]["has_non_finite"]:
        warnings.append(
            f"Input contains {core['integrity']['non_finite_sample_count']} non-finite sample(s); dependent metrics set to null."
        )
    if (core["amplitude"]["aggregate"]["float32_over_range_sample_count"] or 0) > 0:
        warnings.append(
            f"Float32 signal exceeds +-1.0 full scale ({core['amplitude']['aggregate']['float32_over_range_sample_count']} samples; peak={core['amplitude']['aggregate']['peak_linear']:.4f}). Preserved unclipped."
        )
    if manifest_hash_check is not None and not manifest_hash_check.get("verified"):
        warnings.append("Source WAV hash did not match M7.0C manifest entry.")

    limitations = [
        "Confirmed integer PCM clipping is never inferred from consecutive full-scale runs alone without independent unclipped evidence.",
        "True peak is estimated via FFmpeg ebur128 internal 4x oversampling without modifying source samples.",
    ]
    if alignment is not None:
        limitations.append(
            "Production SimEvent does not expose cast_id: melee_impact_to_cast and projectile_to_cast remain null."
        )

    published_artifacts: list[dict[str, Any]] = []
    skipped_plots: list[str] = []
    if emit_plots:
        png_map = render_target_plots(
            wav,
            core,
            loudness,
            label=label,
            provenance=provenance,
            alignment=alignment,
            duck_wav=duck_wav,
            relative_spectrum=relative_spectrum,
        )
        if measurement_category == "control_signal":
            skipped_plots = [
                "waveform.png",
                "transient-zoom.png",
                "envelope.png",
                "spectrogram.png",
                "spectrum.png",
            ]
        for fname, png_bytes in png_map.items():
            published_artifacts.append(
                publish_bytes_exclusive(out_dir, Path(fname), png_bytes, budget=budget)
            )
        del png_map

    analysis_settings = {
        "reference_full_scale": "0.0 dBFS = 1.0 linear (PCM16 normalized by 32768.0; Float32 preserved unclipped)",
        "spectrogram_db_range": [SPECTROGRAM_VMIN_DB, SPECTROGRAM_VMAX_DB],
        "spectrogram_over_range_highlight": "#C94A4A (> 0.0 dBFS)",
        "relative_spectrum_overlay": relative_spectrum,
        "ebur128_dualmono": dual_mono,
        "envelope_fine_window_ms": 1.0,
        "envelope_fine_hop_ms": 0.25,
        "envelope_rms_window_ms": 10.0,
        "envelope_rms_hop_ms": 2.0,
    }

    doc: dict[str, Any] = {
        "audio_analysis_schema_version": AUDIO_ANALYSIS_SCHEMA_VERSION,
        "status": "COMPLETE",
        "analyzer": _analyzer_metadata(),
        "limits": _resource_limits_dict(),
        "source": {
            "path": str(wav_path),
            "label": label,
            "measurement_category": measurement_category,
            "provenance": provenance,
            "manifest_hash_verification": manifest_hash_check,
        },
        "analysis_settings": analysis_settings,
        "integrity": core["integrity"],
        "amplitude": core["amplitude"],
        "temporal": core["temporal"],
        "spectral": core["spectral"],
        "loudness": loudness,
        "stereo": core["stereo"],
        "control_signal": core["control_signal"],
        "event_alignment": alignment,
        "metric_validity": core["metric_validity"],
        "warnings": warnings,
        "limitations": limitations,
        "skipped_acoustic_plots": skipped_plots,
        "artifacts": published_artifacts,
    }

    if emit_plots:
        report_md = _build_target_report_md(doc)
        rep_rec = publish_bytes_exclusive(
            out_dir, Path("REPORT.md"), report_md.encode("utf-8"), budget=budget
        )
        doc["artifacts"].append(rep_rec)
        publish_bytes_exclusive(
            out_dir,
            Path("metrics.json"),
            dump_strict_json(doc).encode("utf-8"),
            budget=budget,
        )

    # Release WavData before returning compact metrics dictionary
    del wav
    return doc


def _compact_summary_entry(doc: dict[str, Any], *, target_slug: str, target_role: str, has_plots: bool) -> dict[str, Any]:
    integ = doc["integrity"]
    amp = doc["amplitude"]["aggregate"]
    loud = doc["loudness"]
    spec = doc.get("spectral") or {}
    desc = spec.get("descriptors") or {}
    st = doc["stereo"]
    return {
        "target_slug": target_slug,
        "target_role": target_role,
        "has_visual_bundle": has_plots,
        "metrics_path": f"targets/{target_slug}/metrics.json" if has_plots else None,
        "analysis_sheet_path": f"targets/{target_slug}/analysis-sheet.png" if has_plots else None,
        "source_path": doc["source"]["path"],
        "measurement_category": doc["source"]["measurement_category"],
        "provenance": doc["source"]["provenance"],
        "manifest_hash_verified": (doc["source"]["manifest_hash_verification"] or {}).get("verified"),
        "sample_format": integ["sample_format"],
        "sample_rate_hz": integ["sample_rate_hz"],
        "channels": integ["channels"],
        "sample_frames": integ["sample_frames"],
        "duration_ms": integ["duration_ms"],
        "sha256_pcm": integ["sha256_pcm"],
        "peak_linear": amp["peak_linear"],
        "peak_dbfs": amp["peak_dbfs"],
        "rms_dbfs": amp["rms_dbfs"],
        "crest_factor_db": amp["crest_factor_db"],
        "full_scale_sample_count": amp["full_scale_sample_count"],
        "suspected_pcm_clipping": amp["suspected_pcm_clipping"],
        "float32_over_range_sample_count": amp["float32_over_range_sample_count"],
        "true_peak_dbtp": loud["true_peak_dbtp"],
        "true_peak_source": loud["true_peak_source"],
        "integrated_lufs": loud["integrated_lufs"],
        "integrated_status": loud["integrated_status"],
        "momentary_max_lufs": loud["momentary_max_lufs"],
        "short_term_max_lufs": loud["short_term_max_lufs"],
        "lra_lu": loud["lra_lu"],
        "lra_status": loud["lra_status"],
        "spectral_centroid_hz": desc.get("spectral_centroid_hz"),
        "spectral_rolloff_85_hz": desc.get("spectral_rolloff_85_hz"),
        "stereo_correlation": st.get("stereo_correlation"),
        "mono_compatibility": st.get("mono_compatibility"),
        "control_signal": doc.get("control_signal"),
    }


def _matches_any(name: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(name, pat) for pat in patterns)


def _build_package_report_md(summary: dict[str, Any]) -> str:
    pkg = summary["source_package"]
    lines = [
        f"# M7.0C Package Audio Analysis — `{pkg['name']}`",
        "",
        f"- **Schema:** `audio_analysis_schema_version: {summary['audio_analysis_schema_version']}`",
        f"- **Status:** `{summary['status']}` | **Package Mode:** `{pkg['mode']}`",
        f"- **Source Package:** `{pkg['path']}` (`manifest_sha256={pkg['manifest_sha256'][:12]}`)",
        "",
        "## Visual Targets Analyzed",
        "",
        "| Target | Role | Format | Dur (ms) | Peak (dBFS) | True Peak (dBTP) | Int (LUFS) | Centroid (Hz) | Stereo r |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for t in summary["targets"]:
        lines.append(
            f"| `{t['target_slug']}` | `{t['target_role']}` | `{t['sample_format']}` {t['channels']}ch | "
            f"{t['duration_ms']:.1f} | {_fmt_opt(t['peak_dbfs'], '+.2f')} | {_fmt_opt(t['true_peak_dbtp'], '+.2f')} | "
            f"{_fmt_opt(t['integrated_lufs'], '.2f')} (`{t['integrated_status']}`) | "
            f"{_fmt_opt(t['spectral_centroid_hz'], '.0f')} | {_fmt_opt(t['stereo_correlation'], '+.3f')} |"
        )
    lines.append("")

    if summary["cross_boundary_comparisons"]:
        lines.extend(["## Cross-Boundary Comparisons", ""])
        for cmp in summary["cross_boundary_comparisons"]:
            d = cmp.get("deltas") or {}
            lines.append(
                f"- **`{cmp['comparison_kind']}`** (`{cmp['reference_role']}` vs `{cmp['target_role']}`): "
                f"status=`{cmp['status']}` | peakΔ={_fmt_opt(d.get('peak_delta_db'), '+.2f', ' dB')} | "
                f"TPΔ={_fmt_opt(d.get('true_peak_delta_dbtp'), '+.2f', ' dBTP')} | "
                f"RMSΔ={_fmt_opt(d.get('rms_delta_db'), '+.2f', ' dB')} | "
                f"CrestΔ={_fmt_opt(d.get('crest_factor_delta_db'), '+.2f', ' dB')}"
            )
        lines.append("")

    if summary["component_energy_groups"]:
        lines.extend(
            [
                "## DSP Component Energy & Coherent Interference",
                "",
                "| Parent | Components | Sum(E_i)/E_parent | Cross-Term Energy | Linear Sum Max Err | Omitted | Coverage | Interference validity |",
                "|---|---|---:|---:|---:|---|---|---|",
            ]
        )
        for g in summary["component_energy_groups"]:
            cnames = ", ".join(c["component"] for c in g["components"])
            lines.append(
                f"| `{g['parent_label']}` | {cnames} | {_fmt_opt(g['energy_sum_to_parent_ratio'], '.4f')} | "
                f"{_fmt_opt(g['cross_term_energy'], '+.4f')} | {_fmt_opt(g['linear_sum_max_abs_err'], '.2e')} | "
                f"`{len(g['omitted_components'])}` | {g['component_energy_coverage']} | {g['interference_validity']} |"
            )
        lines.append("")

    if summary.get("stem_energy_summary"):
        ses = summary["stem_energy_summary"]
        lines.extend(
            [
                "## Bus & Stem Energy Summary (Pre-Master Float32)",
                "",
                f"- **Ducking SFX Energy Delta (`sfx_bus_ducked` vs `sfx_bus_raw`):** {_fmt_opt(ses['ducking_sfx_energy_delta_db'], '+.3f', ' dB')}",
                f"- **Bus Interference Ratio `(E_sfx_ducked + E_ult) / E_pre_master`:** {_fmt_opt(ses['bus_ducked_plus_ult_energy_ratio_to_pre_master'], '.4f')}",
                f"- **Partition Interference Ratio `(E_selected + E_complement) / E_pre_master`:** {_fmt_opt(ses['selected_plus_complement_energy_ratio_to_pre_master'], '.4f')}",
                "",
            ]
        )

    if summary["errors"]:
        lines.extend(["## Errors", ""])
        for err in summary["errors"]:
            lines.append(f"- `{err['target']}`: {err['error']}")
        lines.append("")

    return "\n".join(lines)


def analyze_m70c_package(
    pkg_dir: Path,
    out_dir: Path,
    *,
    budget: OutputBudget,
    include_stems: bool = True,
    include_voices: bool = False,
    include_components: bool = False,
    component_filters: list[str] | None = None,
    voice_filters: list[str] | None = None,
    target_filters: list[str] | None = None,
    dual_mono: bool = False,
    relative_spectrum: bool = False,
) -> dict[str, Any]:
    """Analyze an M7.0C audio preview package (recipe or occurrence) with bounded memory."""
    pkg: M70CPackage = load_m70c_package(pkg_dir)
    manifest = pkg.manifest
    mode = pkg.mode
    comp_pats = list(component_filters or []) + list(target_filters or [])
    voice_pats = list(voice_filters or []) + list(target_filters or [])

    # Collect target plan: (slug, role, rel_path, entry_dict, category, scope, voice_ord, emit_plots)
    plan: list[tuple[str, str, str, dict[str, Any], str, str, int | None, bool]] = []
    artifacts_sec = manifest.get("artifacts") or {}

    if mode in {"recipe", "recipe-catalog"}:
        for r_entry in artifacts_sec.get("recipes") or []:
            r_slug = _sanitize_slug(f"recipe_{r_entry.get('slug', Path(r_entry['path']).stem)}")
            plan.append(
                (
                    r_slug,
                    "recipe_voice",
                    r_entry["path"],
                    r_entry,
                    "diagnostic_pre_master",
                    "isolated_recipe_or_voice",
                    None,
                    True,
                )
            )
        aud_m = artifacts_sec.get("audition_mastered")
        if isinstance(aud_m, dict) and aud_m.get("path"):
            plan.append(
                (
                    "recipe_audition_mastered",
                    "recipe_audition_mastered",
                    aud_m["path"],
                    aud_m,
                    "diagnostic_audition",
                    "isolated_recipe_or_voice",
                    None,
                    True,
                )
            )
        for c_entry in artifacts_sec.get("components") or []:
            c_stem = Path(c_entry["path"]).stem
            want_plot = (include_components and not comp_pats) or (
                bool(comp_pats) and _matches_any(c_stem, comp_pats)
            )
            plan.append(
                (
                    _sanitize_slug(f"comp_{c_stem}"),
                    "recipe_component",
                    c_entry["path"],
                    c_entry,
                    "diagnostic_pre_master",
                    "isolated_component",
                    None,
                    want_plot,
                )
            )
    else:
        # Occurrence package (strict | runner-context | match-context)
        sel_scope = (
            "strict_single_occurrence_clip"
            if mode == "strict"
            else "composite_window_aggregate"
        )
        for key, role, cat, scope in (
            ("sequence_selected_pre_master", "sequence_selected_pre_master", "diagnostic_pre_master", sel_scope),
            ("production_context_sfx", "production_context_sfx", "production_mastered_pcm", "composite_window_aggregate"),
            ("sequence_selected_audition", "sequence_selected_audition", "diagnostic_audition", sel_scope),
        ):
            entry = artifacts_sec.get(key)
            if isinstance(entry, dict) and entry.get("path"):
                plan.append((role, role, entry["path"], entry, cat, scope, None, True))

        stems_sec = manifest.get("stems") or {}
        if isinstance(stems_sec, dict):
            for s_role in (
                "sfx_bus_raw",
                "sfx_bus_ducked",
                "ult_bus",
                "pre_master_mix",
                "complement_pre_master",
                "duck_envelope",
            ):
                s_entry = stems_sec.get(s_role)
                if isinstance(s_entry, dict) and s_entry.get("path"):
                    cat = "control_signal" if s_role == "duck_envelope" else "diagnostic_pre_master"
                    scope = "control_signal" if s_role == "duck_envelope" else "composite_window_aggregate"
                    plan.append(
                        (
                            f"stem_{s_role}",
                            s_role,
                            s_entry["path"],
                            s_entry,
                            cat,
                            scope,
                            None,
                            include_stems,
                        )
                    )

        for v_entry in manifest.get("emitted_voices") or []:
            v_stem = Path(v_entry["path"]).stem
            want_plot = (include_voices and not voice_pats) or (
                bool(voice_pats) and _matches_any(v_stem, voice_pats)
            )
            plan.append(
                (
                    _sanitize_slug(f"voice_{v_stem}"),
                    "emitted_voice",
                    v_entry["path"],
                    v_entry,
                    "diagnostic_pre_master",
                    "isolated_recipe_or_voice",
                    v_entry.get("voice_ordinal"),
                    want_plot,
                )
            )

        for c_entry in manifest.get("components") or []:
            c_stem = Path(c_entry["path"]).stem
            want_plot = (include_components and not comp_pats) or (
                bool(comp_pats) and _matches_any(c_stem, comp_pats)
            )
            plan.append(
                (
                    _sanitize_slug(f"comp_{c_stem}"),
                    "emitted_component",
                    c_entry["path"],
                    c_entry,
                    "diagnostic_pre_master",
                    "isolated_component",
                    c_entry.get("voice_ordinal"),
                    want_plot,
                )
            )

    visual_count = sum(1 for item in plan if item[7])
    if visual_count > MAX_TARGETS_PER_PACKAGE:
        raise ResourceLimitError(
            f"package visual target count ({visual_count}) exceeds MAX_TARGETS_PER_PACKAGE ({MAX_TARGETS_PER_PACKAGE})"
        )

    # Load optional duck_envelope once for envelope plot overlay (small mono float32)
    duck_wav: WavData | None = None
    stems_sec = manifest.get("stems") or {}
    if isinstance(stems_sec, dict) and isinstance(stems_sec.get("duck_envelope"), dict):
        try:
            d_path = resolve_safe_relative_path(pkg_dir, stems_sec["duck_envelope"]["path"])
            if d_path.is_file():
                duck_wav = load_wav_lossless(d_path)
        except (OSError, ValueError):
            duck_wav = None

    visual_summaries: list[dict[str, Any]] = []
    voice_json_summaries: list[dict[str, Any]] = []
    component_json_summaries: list[dict[str, Any]] = []
    records_by_role: dict[str, dict[str, Any]] = {}
    stem_metrics_by_role: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, str]] = []

    for slug, role, rel_path, entry, cat, scope, v_ord, emit_plots in plan:
        try:
            wav_path = resolve_safe_relative_path(pkg_dir, rel_path)
            wav_tmp = load_wav_lossless(wav_path)
            hash_check = verify_manifest_wav_hashes(wav_tmp, entry)
            del wav_tmp

            align = build_target_event_alignment(
                manifest, pkg.events, pkg.voices, target_role=role, voice_ordinal=v_ord
            )
            prov = extract_provenance_from_entry(entry)
            tgt_dir = out_dir / "targets" / slug
            doc = analyze_single_target(
                wav_path,
                tgt_dir,
                budget=budget,
                label=f"{pkg_dir.name}/{slug}",
                measurement_category=cat,
                envelope_scope=scope,
                provenance=prov,
                manifest_hash_check=hash_check,
                alignment=align,
                duck_wav=(duck_wav if role in {"sequence_selected_pre_master", "production_context_sfx", "sfx_bus_ducked", "pre_master_mix"} else None),
                dual_mono=dual_mono,
                relative_spectrum=relative_spectrum,
                skip_loudness=(not emit_plots and role in {"emitted_voice", "emitted_component", "recipe_component"}),
                emit_plots=emit_plots,
            )
            compact = _compact_summary_entry(doc, target_slug=slug, target_role=role, has_plots=emit_plots)
            if emit_plots:
                visual_summaries.append(compact)
            if role == "emitted_voice":
                voice_json_summaries.append(compact)
            elif role in {"emitted_component", "recipe_component"}:
                component_json_summaries.append(compact)

            if role in {
                "sequence_selected_pre_master",
                "sequence_selected_audition",
                "production_context_sfx",
                "pre_master_mix",
                "sfx_bus_raw",
                "sfx_bus_ducked",
                "ult_bus",
                "complement_pre_master",
                "recipe_voice",
                "recipe_audition_mastered",
            }:
                rec_obj = {
                    "target_role": role,
                    "package_mode": mode,
                    "source_id": pkg.manifest_sha256,
                    "provenance": prov,
                    "metrics": doc,
                    "loudness": doc["loudness"],
                }
                records_by_role[role] = rec_obj
                if role in {
                    "sfx_bus_raw",
                    "sfx_bus_ducked",
                    "ult_bus",
                    "pre_master_mix",
                    "sequence_selected_pre_master",
                    "complement_pre_master",
                }:
                    stem_metrics_by_role[role] = doc
        except Exception as exc:
            errors.append({"target": slug, "path": rel_path, "error": str(exc)})

    del duck_wav

    # Component energy & coherent interference analysis (incrementally loading parent + its components)
    component_groups: list[dict[str, Any]] = []
    if mode in {"recipe", "recipe-catalog"}:
        omitted_by_kind: dict[str, list[str]] = {}
        for om in manifest.get("omitted_component_exports") or []:
            omitted_by_kind.setdefault(str(om.get("sfx_kind", "")), []).append(str(om.get("component", "")))
        comps_by_kind: dict[str, list[dict[str, Any]]] = {}
        for ce in artifacts_sec.get("components") or []:
            comps_by_kind.setdefault(str(ce.get("sfx_kind", "")), []).append(ce)
        for re_entry in artifacts_sec.get("recipes") or []:
            kind = str(re_entry.get("sfx_kind", ""))
            c_list = comps_by_kind.get(kind, [])
            if not c_list and not omitted_by_kind.get(kind):
                continue
            try:
                expected = set(re_entry["component_names"])
                available = {ce["component"] for ce in c_list}
                if available - expected:
                    raise ValueError("Unexpected recipe component identity")
                missing = sorted((expected - available) | set(omitted_by_kind.get(kind, [])))
                p_wav = _load_group_member(pkg_dir, re_entry)
                c_wavs = [
                    (str(ce["component"]), _load_group_member(pkg_dir, ce))
                    for ce in c_list
                ]
                component_groups.append(
                    analyze_component_energy_group(
                        parent_label=str(re_entry.get("slug", kind)),
                        parent_wav=p_wav,
                        components=c_wavs,
                        omitted_components=missing,
                    )
                )
                del p_wav, c_wavs
            except Exception as exc:
                errors.append({"target": f"component_group:{kind}", "error": str(exc)})
    else:
        # Occurrence mode: group exported components by voice_ordinal
        comps_by_vord: dict[int, list[dict[str, Any]]] = {}
        for ce in manifest.get("components") or []:
            if ce.get("voice_ordinal") is not None:
                comps_by_vord.setdefault(int(ce["voice_ordinal"]), []).append(ce)
        omitted_by_vord: dict[int, list[str]] = {}
        for om in manifest.get("omitted_component_exports") or []:
            if om.get("voice_ordinal") is not None:
                omitted_by_vord.setdefault(int(om["voice_ordinal"]), []).append(str(om.get("component", "")))
        for ve in manifest.get("emitted_voices") or []:
            vo = ve.get("voice_ordinal")
            if vo is None or int(vo) not in comps_by_vord:
                continue
            try:
                if any(ce["sfx_kind"] != ve["sfx_kind"] for ce in comps_by_vord[int(vo)]):
                    raise ValueError("Component kind does not match parent voice")
                p_wav = _load_group_member(pkg_dir, ve)
                c_wavs = [
                    (str(ce["component"]), _load_group_member(pkg_dir, ce))
                    for ce in comps_by_vord[int(vo)]
                ]
                component_groups.append(
                    analyze_component_energy_group(
                        parent_label=f"v{int(vo):04d}_{ve.get('sfx_kind', '')}",
                        parent_wav=p_wav,
                        components=c_wavs,
                        omitted_components=omitted_by_vord.get(int(vo), []),
                    )
                )
                del p_wav, c_wavs
            except Exception as exc:
                errors.append({"target": f"component_group:v{vo}", "error": str(exc)})

    # Stem summary & guarded cross-boundary comparisons (Refinement 7)
    stem_summary = analyze_stem_energy_summary(stem_metrics_by_role) if stem_metrics_by_role else None
    comparisons: list[dict[str, Any]] = []
    if "pre_master_mix" in records_by_role and "production_context_sfx" in records_by_role:
        comparisons.append(
            compare_cross_boundary_targets(
                records_by_role["pre_master_mix"],
                records_by_role["production_context_sfx"],
                comparison_kind="full_pre_master_vs_production_master",
            )
        )
    if "sequence_selected_pre_master" in records_by_role and "sequence_selected_audition" in records_by_role:
        aud_safety = artifacts_sec.get("audition_safety") or {}
        comparisons.append(
            compare_cross_boundary_targets(
                records_by_role["sequence_selected_pre_master"],
                records_by_role["sequence_selected_audition"],
                comparison_kind="selected_pre_master_vs_safe_audition",
                expected_linear_gain_db=aud_safety.get("attenuation_gain_db"),
            )
        )
    if mode == "recipe" and "recipe_voice" in records_by_role and "recipe_audition_mastered" in records_by_role:
        comparisons.append(
            compare_cross_boundary_targets(
                records_by_role["recipe_voice"],
                records_by_role["recipe_audition_mastered"],
                comparison_kind="recipe_mono_to_stereo_mastered_audition",
            )
        )

    if errors and not visual_summaries:
        status = "FAILED"
    elif errors:
        status = "PARTIAL"
    else:
        status = "COMPLETE"

    pkg_summary: dict[str, Any] = {
        "audio_analysis_schema_version": AUDIO_ANALYSIS_SCHEMA_VERSION,
        "status": status,
        "analyzer": _analyzer_metadata(),
        "limits": _resource_limits_dict(),
        "source_package": {
            "name": pkg_dir.name,
            "path": str(pkg_dir),
            "mode": mode,
            "manifest_sha256": pkg.manifest_sha256,
            "selection": manifest.get("selection"),
            "window": manifest.get("window"),
            "source_capture": manifest.get("source_capture"),
            "replay_verification": manifest.get("replay_verification"),
            "audition_safety": artifacts_sec.get("audition_safety"),
        },
        "targets": visual_summaries,
        "voice_summaries": voice_json_summaries,
        "component_summaries": component_json_summaries,
        "component_energy_groups": component_groups,
        "stem_energy_summary": stem_summary,
        "cross_boundary_comparisons": comparisons,
        "errors": errors,
        "artifacts": [],
    }

    report_md = _build_package_report_md(pkg_summary)
    rep_rec = publish_bytes_exclusive(
        out_dir, Path("REPORT.md"), report_md.encode("utf-8"), budget=budget
    )
    pkg_summary["artifacts"].append(rep_rec)
    publish_bytes_exclusive(
        out_dir,
        Path("package-analysis.json"),
        dump_strict_json(pkg_summary).encode("utf-8"),
        budget=budget,
    )
    return pkg_summary


def _build_batch_report_md(batch_doc: dict[str, Any]) -> str:
    lines = [
        "# KUROK2D M7.0D Batch Audio Analysis Report",
        "",
        f"- **Schema:** `audio_analysis_schema_version: {batch_doc['audio_analysis_schema_version']}`",
        f"- **Status:** `{batch_doc['status']}`",
        f"- **Items Processed:** `{len(batch_doc['items'])}` | **Elapsed:** `{batch_doc['elapsed_secs']:.2f} s` | **Total Output Bytes:** `{batch_doc['output_bytes_used']}` B (`{batch_doc['output_bytes_used'] / (1024 * 1024):.2f} MiB`)",
        "",
        "## Corpus Overview",
        "",
        "| Item | Kind | Mode / Category | Status | Visual Targets | Voice/Comp JSON | Summary Path |",
        "|---|---|---|---|---:|---:|---|",
    ]
    for it in batch_doc["items"]:
        lines.append(
            f"| `{it['item_slug']}` | `{it['item_kind']}` | `{it['mode_or_category']}` | `{it['status']}` | "
            f"`{it['visual_target_count']}` | `{it['voice_json_count']}/{it['component_json_count']}` | `{it['summary_path']}` |"
        )
    lines.append("")
    if batch_doc["errors"]:
        lines.extend(["## Batch Errors", ""])
        for e in batch_doc["errors"]:
            lines.append(f"- `{e['item']}`: {e['error']}")
        lines.append("")
    return "\n".join(lines)


def _cmd_wav(args: argparse.Namespace) -> int:
    wav_path = Path(args.input_wav)
    if not wav_path.is_file():
        print(f"error: input WAV not found: {wav_path}", file=sys.stderr)
        return 2
    out_dir = validate_and_create_output_dir(
        Path(args.out_dir), protected_roots=[wav_path]
    )
    budget = OutputBudget()
    cat = _infer_standalone_category(wav_path) if args.category == "auto" else args.category
    scope = _infer_standalone_scope(cat)
    label = args.label or wav_path.name
    doc = analyze_single_target(
        wav_path,
        out_dir,
        budget=budget,
        label=label,
        measurement_category=cat,
        envelope_scope=scope,
        dual_mono=args.dual_mono,
        relative_spectrum=args.relative_spectrum,
        skip_loudness=args.skip_loudness,
        emit_plots=True,
    )
    print(
        f"AUDIO_ANALYSIS mode=wav status={doc['status']} out={out_dir} "
        f"bytes={budget.used_bytes} peak_dbfs={doc['amplitude']['aggregate']['peak_dbfs']} "
        f"true_peak_dbtp={doc['loudness']['true_peak_dbtp']}"
    )
    return 0 if doc["status"] == "COMPLETE" else 1


def _cmd_package(args: argparse.Namespace) -> int:
    pkg_dir = Path(args.package_dir)
    if not (pkg_dir / "audio-preview-manifest.json").is_file():
        print(f"error: M7.0C audio-preview-manifest.json not found in {pkg_dir}", file=sys.stderr)
        return 2
    out_dir = validate_and_create_output_dir(
        Path(args.out_dir), protected_roots=[pkg_dir]
    )
    budget = OutputBudget()
    summary = analyze_m70c_package(
        pkg_dir,
        out_dir,
        budget=budget,
        include_stems=not args.no_stems,
        include_voices=args.include_voices,
        include_components=args.include_components,
        component_filters=args.component_filter,
        voice_filters=args.voice_filter,
        target_filters=args.target_filter,
        dual_mono=args.dual_mono,
        relative_spectrum=args.relative_spectrum,
    )
    print(
        f"AUDIO_ANALYSIS mode=package status={summary['status']} pkg={pkg_dir.name} "
        f"targets={len(summary['targets'])} bytes={budget.used_bytes} out={out_dir}"
    )
    return 0 if summary["status"] == "COMPLETE" else 1


def _cmd_batch(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    pkg_dirs: list[Path] = []
    wav_paths: list[Path] = []

    if args.packages_root:
        root = Path(args.packages_root)
        if not root.is_dir():
            print(f"error: packages-root is not a directory: {root}", file=sys.stderr)
            return 2
        for child in sorted(root.iterdir(), key=lambda p: p.name):
            if child.is_dir() and (child / "audio-preview-manifest.json").is_file():
                if not args.include_glob or _matches_any(child.name, args.include_glob):
                    pkg_dirs.append(child)
    for p in args.package or []:
        pkg_dirs.append(Path(p))
    for w in args.wav or []:
        wav_paths.append(Path(w))

    # Deduplicate preserving deterministic order
    seen_p: set[str] = set()
    uniq_pkgs: list[Path] = []
    for p in pkg_dirs:
        key = str(p.resolve())
        if key not in seen_p:
            seen_p.add(key)
            uniq_pkgs.append(p)
    seen_w: set[str] = set()
    uniq_wavs: list[Path] = []
    for w in wav_paths:
        key = str(w.resolve())
        if key not in seen_w:
            seen_w.add(key)
            uniq_wavs.append(w)

    total_items = len(uniq_pkgs) + len(uniq_wavs)
    if total_items == 0:
        print("error: batch requires at least one --packages-root, --package, or --wav input", file=sys.stderr)
        return 2
    if total_items > MAX_BATCH_ITEMS:
        print(f"error: batch item count {total_items} exceeds MAX_BATCH_ITEMS ({MAX_BATCH_ITEMS})", file=sys.stderr)
        return 2

    protected = list(uniq_pkgs) + list(uniq_wavs)
    out_dir = validate_and_create_output_dir(Path(args.out_dir), protected_roots=protected)
    budget = OutputBudget()

    items_out: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    used_slugs: set[str] = set()

    def _unique_slug(base: str) -> str:
        s = _sanitize_slug(base)
        if s not in used_slugs:
            used_slugs.add(s)
            return s
        n = 2
        while f"{s}_{n}" in used_slugs:
            n += 1
        out_s = f"{s}_{n}"
        used_slugs.add(out_s)
        return out_s

    for pkg_dir in uniq_pkgs:
        slug = _unique_slug(pkg_dir.name)
        item_dir = out_dir / "items" / slug
        item_dir.mkdir(parents=True, exist_ok=False)
        try:
            comp_pats = [f"*{pat}*" if "*" not in pat else pat for pat in (args.include_components_for or [])]
            summary = analyze_m70c_package(
                pkg_dir,
                item_dir,
                budget=budget,
                include_stems=not args.no_stems,
                include_voices=False,
                include_components=False,
                component_filters=comp_pats,
                dual_mono=args.dual_mono,
                relative_spectrum=args.relative_spectrum,
            )
            items_out.append(
                {
                    "item_slug": slug,
                    "item_kind": "m70c_package",
                    "source_path": str(pkg_dir),
                    "mode_or_category": summary["source_package"]["mode"],
                    "status": summary["status"],
                    "visual_target_count": len(summary["targets"]),
                    "voice_json_count": len(summary["voice_summaries"]),
                    "component_json_count": len(summary["component_summaries"]),
                    "component_group_count": len(summary["component_energy_groups"]),
                    "cross_boundary_count": len(summary["cross_boundary_comparisons"]),
                    "summary_path": f"items/{slug}/package-analysis.json",
                    "report_path": f"items/{slug}/REPORT.md",
                }
            )
            if summary["status"] != "COMPLETE":
                errors.append({"item": slug, "error": f"package finished with status={summary['status']}"})
        except Exception as exc:
            errors.append({"item": slug, "error": str(exc)})
            items_out.append(
                {
                    "item_slug": slug,
                    "item_kind": "m70c_package",
                    "source_path": str(pkg_dir),
                    "mode_or_category": "unknown",
                    "status": "FAILED",
                    "visual_target_count": 0,
                    "voice_json_count": 0,
                    "component_json_count": 0,
                    "component_group_count": 0,
                    "cross_boundary_count": 0,
                    "summary_path": None,
                    "report_path": None,
                }
            )

    for wav_path in uniq_wavs:
        # Derive readable slug incorporating scenario parent if named mastered_sfx_pcm.wav
        if wav_path.name.lower() == "mastered_sfx_pcm.wav" and len(wav_path.parents) >= 3:
            raw_name = f"prod_{wav_path.parents[2].name}"
        else:
            raw_name = f"wav_{wav_path.stem}"
        slug = _unique_slug(raw_name)
        item_dir = out_dir / "items" / slug
        item_dir.mkdir(parents=True, exist_ok=False)
        try:
            cat = _infer_standalone_category(wav_path)
            scope = _infer_standalone_scope(cat)
            doc = analyze_single_target(
                wav_path,
                item_dir,
                budget=budget,
                label=slug,
                measurement_category=cat,
                envelope_scope=scope,
                dual_mono=args.dual_mono,
                relative_spectrum=args.relative_spectrum,
                emit_plots=True,
            )
            items_out.append(
                {
                    "item_slug": slug,
                    "item_kind": "standalone_wav",
                    "source_path": str(wav_path),
                    "mode_or_category": cat,
                    "status": doc["status"],
                    "visual_target_count": 1,
                    "voice_json_count": 0,
                    "component_json_count": 0,
                    "component_group_count": 0,
                    "cross_boundary_count": 0,
                    "summary_path": f"items/{slug}/metrics.json",
                    "report_path": f"items/{slug}/REPORT.md",
                }
            )
        except Exception as exc:
            errors.append({"item": slug, "error": str(exc)})
            items_out.append(
                {
                    "item_slug": slug,
                    "item_kind": "standalone_wav",
                    "source_path": str(wav_path),
                    "mode_or_category": "unknown",
                    "status": "FAILED",
                    "visual_target_count": 0,
                    "voice_json_count": 0,
                    "component_json_count": 0,
                    "component_group_count": 0,
                    "cross_boundary_count": 0,
                    "summary_path": None,
                    "report_path": None,
                }
            )

    elapsed = time.perf_counter() - t0
    ok_count = sum(1 for it in items_out if it["status"] == "COMPLETE")
    if errors and ok_count == 0:
        status = "FAILED"
    elif errors:
        status = "PARTIAL"
    else:
        status = "COMPLETE"

    batch_doc: dict[str, Any] = {
        "audio_analysis_schema_version": AUDIO_ANALYSIS_SCHEMA_VERSION,
        "status": status,
        "analyzer": _analyzer_metadata(),
        "limits": _resource_limits_dict(),
        "elapsed_secs": float(elapsed),
        "output_bytes_used": budget.used_bytes,
        "items": items_out,
        "errors": errors,
        "artifacts": [],
    }
    report_md = _build_batch_report_md(batch_doc)
    rep_rec = publish_bytes_exclusive(
        out_dir, Path("BATCH_REPORT.md"), report_md.encode("utf-8"), budget=budget
    )
    batch_doc["artifacts"].append(rep_rec)
    batch_doc["output_bytes_used"] = budget.used_bytes
    publish_bytes_exclusive(
        out_dir,
        Path("batch-summary.json"),
        dump_strict_json(batch_doc).encode("utf-8"),
        budget=budget,
    )
    print(
        f"AUDIO_ANALYSIS mode=batch status={status} items={len(items_out)} "
        f"elapsed={elapsed:.2f}s bytes={budget.used_bytes} out={out_dir}"
    )
    return 0 if status == "COMPLETE" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="analyze_audio.py",
        description="KUROK2D M7.0D Audio Analysis Pipeline (schema v1).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_wav = sub.add_parser("wav", help="Analyze a single standalone WAV file.")
    p_wav.add_argument("input_wav", help="Path to input WAV file (PCM16 or IEEE Float32).")
    p_wav.add_argument("--out-dir", required=True, help="New exclusive output directory.")
    p_wav.add_argument(
        "--category",
        default="auto",
        choices=[
            "auto",
            "production_mastered_pcm",
            "diagnostic_audition",
            "diagnostic_pre_master",
            "control_signal",
            "standalone_unclassified",
        ],
        help="Measurement provenance category.",
    )
    p_wav.add_argument("--label", default=None, help="Display label in plots and report.")
    p_wav.add_argument("--dual-mono", action="store_true", help="Enable FFmpeg ebur128 dualmono=true on mono files.")
    p_wav.add_argument("--relative-spectrum", action="store_true", help="Overlay peak-normalized relative spectrum curve.")
    p_wav.add_argument("--skip-loudness", action="store_true", help="Skip FFmpeg ebur128 measurement.")

    p_pkg = sub.add_parser("package", help="Analyze an M7.0C audio preview package directory.")
    p_pkg.add_argument("package_dir", help="Path to M7.0C audio preview package.")
    p_pkg.add_argument("--out-dir", required=True, help="New exclusive output directory.")
    p_pkg.add_argument("--no-stems", action="store_true", help="Skip generating visual PNG bundles for bus stems.")
    p_pkg.add_argument("--include-voices", action="store_true", help="Generate full PNG bundles for all exported voices.")
    p_pkg.add_argument("--include-components", action="store_true", help="Generate full PNG bundles for all exported components.")
    p_pkg.add_argument("--component-filter", action="append", default=[], help="Glob filter selecting components for full PNG bundles.")
    p_pkg.add_argument("--voice-filter", action="append", default=[], help="Glob filter selecting voices for full PNG bundles.")
    p_pkg.add_argument("--target-filter", action="append", default=[], help="Glob filter applied to optional voice/component PNG bundles.")
    p_pkg.add_argument("--dual-mono", action="store_true", help="Enable FFmpeg ebur128 dualmono=true on mono files.")
    p_pkg.add_argument("--relative-spectrum", action="store_true", help="Overlay peak-normalized relative spectrum curve.")

    p_bat = sub.add_parser("batch", help="Analyze multiple M7.0C packages and standalone WAVs.")
    p_bat.add_argument("--out-dir", required=True, help="New exclusive output directory.")
    p_bat.add_argument("--packages-root", default=None, help="Directory containing M7.0C package subdirectories.")
    p_bat.add_argument("--package", action="append", default=[], help="Explicit M7.0C package directory (repeatable).")
    p_bat.add_argument("--wav", action="append", default=[], help="Explicit standalone WAV file (repeatable).")
    p_bat.add_argument("--include-glob", action="append", default=[], help="Filter package directory names under --packages-root.")
    p_bat.add_argument("--no-stems", action="store_true", help="Skip visual PNG bundles for bus stems.")
    p_bat.add_argument(
        "--include-components-for",
        action="append",
        default=[],
        help="Slug/glob pattern for components receiving full PNG bundles (e.g. ultimate-trigger, magic-cast).",
    )
    p_bat.add_argument("--dual-mono", action="store_true", help="Enable FFmpeg ebur128 dualmono=true on mono files.")
    p_bat.add_argument("--relative-spectrum", action="store_true", help="Overlay peak-normalized relative spectrum curve.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "wav":
            return _cmd_wav(args)
        if args.command == "package":
            return _cmd_package(args)
        if args.command == "batch":
            return _cmd_batch(args)
        return 2
    except (PathSafetyError, ResourceLimitError, WavFormatError, FileNotFoundError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
