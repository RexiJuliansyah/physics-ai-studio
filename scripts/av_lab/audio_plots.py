"""Headless comparable Matplotlib + Pillow audio visualizations adhering to DESIGN.md."""

from __future__ import annotations

import io
import math
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.av_lab.audio_metrics import (
    compute_display_amplitude_spectrum,
    compute_peak_envelope_series,
    compute_rms_envelope_series,
    compute_stft_spectrogram,
    compute_welch_psd,
    decimate_waveform_minmax,
)
from scripts.av_lab.wav_io import WavData

# DESIGN.md non-neon studio slate & forged-amber tokens
C_SURFACE = "#16191E"
C_ELEV = "#1E2229"
C_PANEL = "#242932"
C_BORDER = "#313742"
C_BORDER_STRONG = "#454D5C"
C_TEXT = "#E6E8EC"
C_MUTED = "#9AA3B0"
C_PRIMARY = "#D99B4E"
C_SECONDARY = "#7A8491"
C_TERTIARY = "#C25B3E"
C_SUCCESS = "#5E9E6E"
C_ERROR = "#C94A4A"
C_SPARK = "#F2B84B"
C_IVORY = "#EFE9DC"
C_STONE_SHADOW = "#6E6150"

SPECTROGRAM_VMIN_DB = -100.0
SPECTROGRAM_VMAX_DB = 0.0

KUROK_SPEC_CMAP = LinearSegmentedColormap.from_list(
    "kurok_colosseum_spec",
    [
        (0.00, C_SURFACE),
        (0.18, C_PANEL),
        (0.38, "#4E453B"),
        (0.56, "#8F5036"),
        (0.72, C_TERTIARY),
        (0.84, C_PRIMARY),
        (0.93, C_SPARK),
        (1.00, C_IVORY),
    ],
).with_extremes(over=C_ERROR, under=C_SURFACE)


def _style_axis(ax: Any) -> None:
    ax.set_facecolor(C_ELEV)
    ax.tick_params(colors=C_MUTED, labelsize=8)
    ax.xaxis.label.set_color(C_TEXT)
    ax.yaxis.label.set_color(C_TEXT)
    ax.title.set_color(C_TEXT)
    for spine in ax.spines.values():
        spine.set_color(C_BORDER)
        spine.set_linewidth(0.9)
    ax.grid(True, color=C_BORDER, alpha=0.45, linewidth=0.6)


def _fig_to_verified_png(fig: Any, *, dpi: int = 140) -> bytes:
    buf = io.BytesIO()
    try:
        fig.savefig(buf, format="png", dpi=dpi, facecolor=C_SURFACE)
    finally:
        plt.close(fig)
    data = buf.getvalue()
    with Image.open(io.BytesIO(data)) as verify_img:
        verify_img.verify()
    return data


def _pil_to_verified_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()
    with Image.open(io.BytesIO(data)) as verify_img:
        verify_img.verify()
    return data


def _fmt(val: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "null"
    return f"{val:{fmt}}{suffix}"


def _draw_audible_markers(ax: Any, alignment: dict[str, Any] | None, *, show_labels: bool = False) -> None:
    if not alignment or not alignment.get("occurrence_markers_applicable"):
        return
    # Pre-window audible tails (only those actually included in this target!)
    for tail in alignment.get("pre_window_overlapping_tails") or []:
        if not tail.get("audible_in_target"):
            continue
        s_ms, e_ms = tail["audible_span_local_ms"]
        ax.axvspan(s_ms, e_ms, color=C_TERTIARY, alpha=0.14, zorder=0)

    # Audible included voices
    seen_x: set[int] = set()
    for v in alignment.get("included_voices") or []:
        if v.get("pre_window_tail_overlap"):
            continue
        t_ms = v["clip_local_start_ms"]
        bus = str(v.get("bus", "")).lower()
        origin = str(v.get("origin", ""))
        attr = str(v.get("attribution_class", ""))
        if attr == "occurrence_proven":
            col, lw, ls = C_PRIMARY, 1.4, "-"
        elif origin == "fallback_ko_punch":
            col, lw, ls = C_ERROR, 1.1, ":"
        elif bus == "ultimate":
            col, lw, ls = C_SPARK, 1.0, "--"
        else:
            col, lw, ls = C_SUCCESS, 0.75, ":"
        ax.axvline(t_ms, color=col, linewidth=lw, linestyle=ls, alpha=0.75, zorder=3)
        bucket = int(round(t_ms / 85.0))
        if show_labels and bucket not in seen_x and (attr == "occurrence_proven" or origin == "fallback_ko_punch" or v.get("hitstop_tier") in {"MiniKo", "Ko"}):
            seen_x.add(bucket)
            tag = "ACT" if attr == "occurrence_proven" else ("FB-KO" if origin == "fallback_ko_punch" else str(v.get("sfx_kind", ""))[:8])
            ax.text(
                t_ms + 3.0,
                0.96,
                tag,
                transform=ax.get_xaxis_transform(),
                color=col,
                fontsize=7,
                va="top",
                ha="left",
                bbox={"facecolor": C_SURFACE, "edgecolor": col, "alpha": 0.78, "pad": 1.2, "linewidth": 0.6},
            )

    # Selected cast completion marker (timeline reference, non-emitting)
    for cc in alignment.get("cast_completions") or []:
        if cc.get("matches_selected_end_source_index"):
            ax.axvline(cc["clip_local_time_ms"], color=C_MUTED, linewidth=1.0, linestyle="-.", alpha=0.7, zorder=2)


def _render_waveform_png(
    wav: WavData,
    metrics: dict[str, Any],
    alignment: dict[str, Any] | None,
    label: str,
) -> bytes:
    integrity = metrics["integrity"]
    amp = metrics["amplitude"]["aggregate"]
    n = wav.sample_frames
    sr = wav.sample_rate_hz
    dur_ms = integrity["duration_ms"]

    suppressed = (
        (alignment.get("suppressed_events") or [])
        if (alignment and alignment.get("occurrence_markers_applicable"))
        else []
    )
    has_supp_lane = len(suppressed) > 0
    n_rows = wav.channels + (1 if has_supp_lane else 0)
    height_ratios = [1.0] * wav.channels + ([0.26] if has_supp_lane else [])
    fig_h = 3.2 + 1.65 * wav.channels + (0.65 if has_supp_lane else 0.0)

    fig, axes = plt.subplots(
        n_rows,
        1,
        figsize=(11.0, fig_h),
        sharex=True,
        gridspec_kw={"height_ratios": height_ratios, "hspace": 0.14},
    )
    if n_rows == 1:
        axes = [axes]
    fig.patch.set_facecolor(C_SURFACE)

    peak_lin = amp["peak_linear"] or 0.0
    if integrity["has_non_finite"] or n == 0:
        ylim = 1.05
    elif peak_lin > 1.0:
        ylim = peak_lin * 1.12
    else:
        ylim = 1.05

    ch_names = ["Mono"] if wav.channels == 1 else [f"Ch {c + 1} ({'L' if c == 0 else 'R' if c == 1 else c})" for c in range(wav.channels)]
    for c in range(wav.channels):
        ax = axes[c]
        _style_axis(ax)
        ax.set_ylim(-ylim, ylim)
        ax.set_xlim(0.0, max(1.0, dur_ms))
        ax.axhline(0.0, color=C_BORDER_STRONG, linewidth=0.7)
        ax.axhline(1.0, color=C_ERROR, linestyle="--", linewidth=0.8, alpha=0.8)
        ax.axhline(-1.0, color=C_ERROR, linestyle="--", linewidth=0.8, alpha=0.8)
        if ylim > 1.05:
            ax.axhspan(1.0, ylim, color=C_ERROR, alpha=0.09)
            ax.axhspan(-ylim, -1.0, color=C_ERROR, alpha=0.09)

        if not integrity["has_non_finite"] and n > 0:
            dec = decimate_waveform_minmax(wav.samples_f64[:, c], num_bins=2000)
            t_ms = (dec["index"] / float(sr)) * 1000.0
            ax.fill_between(t_ms, dec["min"], dec["max"], color=C_PRIMARY if c == 0 else "#8AA4C8", alpha=0.78, linewidth=0.0)
            ax.plot(t_ms, 0.5 * (dec["min"] + dec["max"]), color=C_IVORY if c == 0 else C_TEXT, linewidth=0.45, alpha=0.7)

        _draw_audible_markers(ax, alignment, show_labels=(c == 0))
        ch_info = metrics["amplitude"]["channels"][c]
        ax.set_ylabel(ch_names[c], fontsize=8.5)
        ax.text(
            0.992,
            0.92,
            f"peak {_fmt(ch_info['peak_linear'], '.4f')} ({_fmt(ch_info['peak_dbfs'], '+.2f', ' dBFS')}) | rms {_fmt(ch_info['rms_dbfs'], '+.2f', ' dBFS')}",
            transform=ax.transAxes,
            color=C_TEXT,
            fontsize=7.5,
            ha="right",
            va="top",
            family="monospace",
            bbox={"facecolor": C_SURFACE, "edgecolor": C_BORDER, "alpha": 0.85, "pad": 2.0},
        )

    if has_supp_lane:
        ax_s = axes[-1]
        _style_axis(ax_s)
        ax_s.set_ylim(-0.6, 0.85)
        ax_s.set_yticks([])
        ax_s.set_ylabel("Suppr.", fontsize=7.5)
        sx = [ev["clip_local_time_ms"] for ev in suppressed]
        ax_s.scatter(sx, [-0.15] * len(sx), marker="x", color=C_TERTIARY, s=28, linewidths=1.2, zorder=4)
        ax_s.text(
            0.008,
            0.88,
            f"NON-AUDIBLE cooldown_suppressed ({len(suppressed)}) — excluded from waveform audio",
            transform=ax_s.transAxes,
            color=C_TERTIARY,
            fontsize=7.2,
            va="top",
            ha="left",
        )

    axes[-1].set_xlabel("Time (ms)", fontsize=9)
    over_tag = (
        f"  |  OVER-RANGE >1.0: {amp['float32_over_range_sample_count']} smp"
        if (amp["float32_over_range_sample_count"] or 0) > 0
        else ""
    )
    fig.suptitle(
        f"Waveform (Min/Max Envelope) — {label}\n"
        f"{integrity['sample_format']} {sr} Hz {wav.channels}ch  |  {dur_ms:.1f} ms{over_tag}",
        color=C_TEXT,
        fontsize=9.5,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.87, bottom=0.11)
    return _fig_to_verified_png(fig)


def _render_transient_zoom_png(
    wav: WavData,
    metrics: dict[str, Any],
    label: str,
) -> bytes:
    integrity = metrics["integrity"]
    temp = metrics["temporal"]
    amp = metrics["amplitude"]["aggregate"]
    sr = wav.sample_rate_hz
    z = temp["transient_zoom"]
    z0, z1 = int(z["start_sample"]), int(z["end_sample"])

    fig, axes = plt.subplots(
        wav.channels, 1, figsize=(10.5, 2.8 + 1.65 * wav.channels), sharex=True, gridspec_kw={"hspace": 0.14}
    )
    if wav.channels == 1:
        axes = [axes]
    fig.patch.set_facecolor(C_SURFACE)

    peak_lin = amp["peak_linear"] or 0.0
    ylim = max(1.05, peak_lin * 1.12) if (not integrity["has_non_finite"] and wav.sample_frames > 0) else 1.05

    for c in range(wav.channels):
        ax = axes[c]
        _style_axis(ax)
        ax.set_ylim(-ylim, ylim)
        ax.axhline(0.0, color=C_BORDER_STRONG, linewidth=0.7)
        ax.axhline(1.0, color=C_ERROR, linestyle="--", linewidth=0.8, alpha=0.8)
        ax.axhline(-1.0, color=C_ERROR, linestyle="--", linewidth=0.8, alpha=0.8)
        if not integrity["has_non_finite"] and z1 > z0:
            seg = wav.samples_f64[z0:z1, c]
            t_ms = (np.arange(z0, z1, dtype=np.float64) / float(sr)) * 1000.0
            ax.plot(t_ms, seg, color=C_PRIMARY if c == 0 else "#8AA4C8", linewidth=0.95)
            ax.set_xlim(float(t_ms[0]), float(t_ms[-1]) if t_ms.size > 1 else float(t_ms[0]) + 1.0)
            onset_ms = temp["peak_envelope"]["onset_time_ms"]
            pk_ms = temp["peak_time_ms"]
            legend_added = False
            if onset_ms is not None and z["start_ms"] <= onset_ms <= z["end_ms"]:
                ax.axvline(onset_ms, color=C_SUCCESS, linestyle="--", linewidth=1.0, label="onset (-40 dB)")
                legend_added = True
            if pk_ms is not None and z["start_ms"] <= pk_ms <= z["end_ms"]:
                ax.axvline(pk_ms, color=C_SPARK, linestyle="-", linewidth=1.1, label="peak")
                legend_added = True
            if c == 0 and legend_added:
                ax.legend(loc="upper right", fontsize=7.5, facecolor=C_SURFACE, edgecolor=C_BORDER, labelcolor=C_TEXT)
        ax.set_ylabel("Mono" if wav.channels == 1 else f"Ch {c + 1}", fontsize=8.5)

    axes[-1].set_xlabel("Clip-Local Time (ms)", fontsize=9)
    p_env = temp["peak_envelope"]
    fig.suptitle(
        f"Transient Zoom [{z['start_ms']:.1f}..{z['end_ms']:.1f} ms] ({z['anchor_reason']}) — {label}\n"
        f"onset={_fmt(p_env['onset_time_ms'], '.2f', ' ms')}  attack(10-90%)={_fmt(p_env['attack_10_90_ms'], '.2f', ' ms')}  peak={_fmt(temp['peak_time_ms'], '.2f', ' ms')}  scope={temp['envelope_scope']}",
        color=C_TEXT,
        fontsize=9.5,
        fontweight="bold",
        y=0.97,
    )
    fig.subplots_adjust(left=0.08, right=0.985, top=0.86, bottom=0.12)
    return _fig_to_verified_png(fig)


def _render_envelope_png(
    wav: WavData,
    metrics: dict[str, Any],
    alignment: dict[str, Any] | None,
    duck_wav: WavData | None,
    label: str,
) -> bytes:
    integrity = metrics["integrity"]
    temp = metrics["temporal"]
    amp = metrics["amplitude"]["aggregate"]
    sr = wav.sample_rate_hz
    dur_ms = integrity["duration_ms"]

    inc_voices = (
        (alignment.get("included_voices") or [])
        if (alignment and alignment.get("occurrence_markers_applicable"))
        else []
    )
    has_voices = len(inc_voices) > 0
    has_duck = duck_wav is not None and duck_wav.sample_frames == wav.sample_frames and duck_wav.sample_frames > 0

    rows = 1 + (1 if has_duck else 0) + (1 if has_voices else 0)
    ratios = [2.2] + ([0.85] if has_duck else []) + ([1.15] if has_voices else [])
    fig_h = 3.8 + (1.4 if has_duck else 0.0) + (1.8 if has_voices else 0.0)

    fig, axes = plt.subplots(rows, 1, figsize=(11.0, fig_h), sharex=True, gridspec_kw={"height_ratios": ratios, "hspace": 0.16})
    if rows == 1:
        axes = [axes]
    fig.patch.set_facecolor(C_SURFACE)

    ax0 = axes[0]
    _style_axis(ax0)
    peak_db = amp["peak_dbfs"] if amp["peak_dbfs"] is not None else 0.0
    ymax = max(6.0, math.ceil(peak_db + 4.0))
    ax0.set_ylim(-96.0, ymax)
    ax0.set_xlim(0.0, max(1.0, dur_ms))
    ax0.axhline(0.0, color=C_ERROR, linestyle="--", linewidth=0.8, alpha=0.8, label="0 dBFS")
    ax0.axhline(-1.0, color=C_SPARK, linestyle=":", linewidth=0.8, alpha=0.7, label="-1 dBFS ceiling")
    ax0.axhline(-40.0, color=C_BORDER_STRONG, linestyle=":", linewidth=0.7)
    ax0.axhline(-60.0, color=C_BORDER_STRONG, linestyle=":", linewidth=0.7)

    if not integrity["has_non_finite"] and not integrity["is_empty"] and not integrity["is_silent"]:
        pe = compute_peak_envelope_series(wav.samples_f64, sr, window_ms=1.0, hop_ms=0.25)
        re_ = compute_rms_envelope_series(wav.samples_f64, sr, window_ms=10.0, hop_ms=2.0)
        with np.errstate(divide="ignore"):
            pe_db = np.where(pe["peak_linear"] > 0.0, 20.0 * np.log10(np.maximum(pe["peak_linear"], 1e-12)), -120.0)
            re_db = np.where(re_["rms_linear"] > 0.0, 20.0 * np.log10(np.maximum(re_["rms_linear"], 1e-12)), -120.0)
        ax0.plot(pe["times_ms"], pe_db, color=C_PRIMARY, linewidth=1.1, label="Peak env (1 ms causal)")
        ax0.plot(re_["times_ms"], re_db, color=C_IVORY, linewidth=1.35, label="RMS env (10 ms centered)")
        _draw_audible_markers(ax0, alignment, show_labels=False)

    ax0.set_ylabel("Level (dBFS)", fontsize=8.5)
    ax0.legend(loc="upper right", fontsize=7.5, facecolor=C_SURFACE, edgecolor=C_BORDER, labelcolor=C_TEXT, ncol=2)

    cur_row = 1
    if has_duck and duck_wav is not None:
        ax_d = axes[cur_row]
        cur_row += 1
        _style_axis(ax_d)
        dec_d = decimate_waveform_minmax(duck_wav.samples_f64[:, 0], num_bins=1500)
        td = (dec_d["index"] / float(sr)) * 1000.0
        with np.errstate(divide="ignore"):
            gd_db = 20.0 * np.log10(np.maximum(dec_d["min"], 1e-6))
        ax_d.plot(td, gd_db, color=C_TERTIARY, linewidth=1.2)
        ax_d.fill_between(td, 0.0, gd_db, color=C_TERTIARY, alpha=0.22)
        ax_d.axhline(-6.0, color=C_MUTED, linestyle="--", linewidth=0.7)
        ax_d.set_ylim(-7.5, 0.8)
        ax_d.set_ylabel("Duck (dB)", fontsize=8)

    if has_voices:
        ax_v = axes[cur_row]
        _style_axis(ax_v)
        shown = inc_voices[:14]
        for idx, v in enumerate(shown):
            s_ms, e_ms = v["audible_span_local_ms"]
            bus = str(v.get("bus", "")).lower()
            origin = str(v.get("origin", ""))
            col = C_PRIMARY if bus == "ultimate" else (C_ERROR if origin == "fallback_ko_punch" else C_SUCCESS)
            hatch = "///" if v.get("pre_window_tail_overlap") else None
            ax_v.barh(idx, max(2.0, e_ms - s_ms), left=s_ms, height=0.65, color=col, alpha=0.72, edgecolor=C_SURFACE, hatch=hatch)
            ax_v.text(
                min(dur_ms - 5.0, s_ms + 4.0),
                idx,
                f"v{v['voice_ordinal']} {v['sfx_kind']}",
                color=C_SURFACE if not hatch else C_TEXT,
                fontsize=6.5,
                va="center",
                ha="left",
                fontweight="bold",
            )
        ax_v.set_yticks(range(len(shown)))
        ax_v.set_yticklabels([f"v{v['voice_ordinal']}" for v in shown], fontsize=7)
        ax_v.invert_yaxis()
        extra = f" (+{len(inc_voices) - len(shown)} more)" if len(inc_voices) > len(shown) else ""
        ax_v.set_ylabel(f"Voices{extra}", fontsize=8)

    axes[-1].set_xlabel("Time (ms)", fontsize=9)
    rms_e = temp["rms_envelope"]
    p_e = temp["peak_envelope"]
    fig.suptitle(
        f"Amplitude Envelope — {label}\n"
        f"RMS decay: -6dB={_fmt(rms_e['decay_to_minus6db_ms'], '.1f', 'ms')}  -20dB={_fmt(rms_e['decay_to_minus20db_ms'], '.1f', 'ms')}  "
        f"|  Tail(-40dB rel)={_fmt(p_e['audible_tail_rel_minus40db_ms'], '.1f', 'ms')}  |  scope={temp['envelope_scope']}",
        color=C_TEXT,
        fontsize=9.5,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.085, right=0.985, top=0.88, bottom=0.10)
    return _fig_to_verified_png(fig)


def _render_spectrogram_png(
    wav: WavData,
    metrics: dict[str, Any],
    alignment: dict[str, Any] | None,
    label: str,
) -> bytes:
    integrity = metrics["integrity"]
    spec = metrics["spectral"]
    sr = wav.sample_rate_hz
    nyq = spec["nyquist_hz"]

    fig, ax = plt.subplots(figsize=(11.0, 4.4))
    fig.patch.set_facecolor(C_SURFACE)
    _style_axis(ax)

    if not integrity["has_non_finite"] and wav.sample_frames >= 2:
        stft = compute_stft_spectrogram(wav.samples_f64, sr)
        freqs = stft["freqs_hz"]
        times_ms = stft["times_ms"]
        mag_db = stft["magnitude_dbfs"]
        f_mask = freqs >= 20.0
        if np.any(f_mask) and times_ms.size >= 1:
            f_plot = freqs[f_mask]
            z_plot = mag_db[f_mask, :]
            if times_ms.size == 1:
                t_edges = np.array([0.0, max(1.0, integrity["duration_ms"])])
                z_plot = np.repeat(z_plot, 2, axis=1)
                pcm = ax.pcolormesh(
                    t_edges, f_plot, z_plot[:, :1], cmap=KUROK_SPEC_CMAP,
                    vmin=SPECTROGRAM_VMIN_DB, vmax=SPECTROGRAM_VMAX_DB, shading="auto"
                )
            else:
                pcm = ax.pcolormesh(
                    times_ms, f_plot, z_plot, cmap=KUROK_SPEC_CMAP,
                    vmin=SPECTROGRAM_VMIN_DB, vmax=SPECTROGRAM_VMAX_DB, shading="auto"
                )
            cbar = fig.colorbar(pcm, ax=ax, extend="max", pad=0.015)
            cbar.set_label("STFT Level (dBFS; red > 0 dBFS)", color=C_TEXT, fontsize=8.5)
            cbar.ax.tick_params(colors=C_MUTED, labelsize=8)
            cbar.outline.set_edgecolor(C_BORDER)
        ax.set_yscale("log")
        ax.set_ylim(20.0, max(40.0, nyq))
        ax.set_xlim(0.0, max(1.0, integrity["duration_ms"]))
        _draw_audible_markers(ax, alignment, show_labels=False)
    else:
        ax.text(0.5, 0.5, "Spectrogram unavailable (empty, < 2 samples, or non-finite)", transform=ax.transAxes, color=C_MUTED, ha="center", va="center")

    ax.set_xlabel("Time (ms)", fontsize=9)
    ax.set_ylabel("Frequency (Hz, log)", fontsize=9)
    st = spec["stft_settings"]
    fig.suptitle(
        f"Log-Frequency STFT Spectrogram — {label}\n"
        f"Hann nperseg={st['nperseg']} noverlap={st['noverlap']} nfft={st['nfft']}  |  Fixed Scale [{SPECTROGRAM_VMIN_DB:.0f}, {SPECTROGRAM_VMAX_DB:.0f}] dBFS  |  Nyquist {nyq:.0f} Hz",
        color=C_TEXT,
        fontsize=9.5,
        fontweight="bold",
        y=0.97,
    )
    fig.subplots_adjust(left=0.08, right=0.94, top=0.86, bottom=0.13)
    return _fig_to_verified_png(fig)


def _render_spectrum_png(
    wav: WavData,
    metrics: dict[str, Any],
    label: str,
    *,
    relative_spectrum: bool = False,
) -> bytes:
    integrity = metrics["integrity"]
    spec = metrics["spectral"]
    sr = wav.sample_rate_hz
    nyq = spec["nyquist_hz"]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(11.0, 6.2), gridspec_kw={"height_ratios": [1.65, 1.0], "hspace": 0.34}
    )
    fig.patch.set_facecolor(C_SURFACE)
    _style_axis(ax_top)
    _style_axis(ax_bot)

    if not integrity["has_non_finite"] and wav.sample_frames >= 2 and not integrity["is_silent"]:
        disp = compute_display_amplitude_spectrum(wav.samples_f64, sr)
        freqs = disp["freqs_hz"]
        amp_db = disp["amplitude_dbfs"]
        mask = freqs >= 20.0
        if np.any(mask):
            f_m = freqs[mask]
            a_m = amp_db[mask]
            peak_spec = float(np.max(a_m))
            ymax = max(6.0, math.ceil(peak_spec + 6.0))
            ax_top.plot(f_m, a_m, color=C_PRIMARY, linewidth=1.0, label="Absolute Amplitude (dBFS)")

            welch = compute_welch_psd(wav.samples_f64, sr)
            w_mask = welch["freqs_hz"] >= 20.0
            if np.any(w_mask):
                ax_top.plot(
                    welch["freqs_hz"][w_mask],
                    welch["psd_dbfs_per_hz"][w_mask],
                    color=C_SECONDARY,
                    linewidth=0.85,
                    linestyle="--",
                    alpha=0.8,
                    label="Welch PSD (dBFS/Hz)",
                )

            if relative_spectrum and math.isfinite(peak_spec):
                ax_top.plot(
                    f_m,
                    a_m - peak_spec,
                    color=C_SUCCESS,
                    linewidth=0.8,
                    linestyle=":",
                    alpha=0.8,
                    label="Relative Peak-Norm (dB rel peak)",
                )

            desc = spec["descriptors"]
            if desc["spectral_centroid_hz"] is not None and desc["spectral_centroid_hz"] >= 20.0:
                ax_top.axvline(desc["spectral_centroid_hz"], color=C_IVORY, linestyle="--", linewidth=1.0, label=f"Centroid {desc['spectral_centroid_hz']:.0f} Hz")
            if desc["spectral_rolloff_85_hz"] is not None and desc["spectral_rolloff_85_hz"] >= 20.0:
                ax_top.axvline(desc["spectral_rolloff_85_hz"], color=C_TERTIARY, linestyle=":", linewidth=1.0, label=f"Rolloff 85% {desc['spectral_rolloff_85_hz']:.0f} Hz")

            for pk in spec["dominant_peaks"][:3]:
                if pk["frequency_hz"] >= 20.0:
                    ax_top.scatter([pk["frequency_hz"]], [pk["amplitude_dbfs"]], color=C_SPARK, s=22, zorder=5)
                    ax_top.annotate(
                        f"{pk['frequency_hz']:.0f} Hz",
                        (pk["frequency_hz"], pk["amplitude_dbfs"]),
                        textcoords="offset points",
                        xytext=(4, 5),
                        color=C_SPARK,
                        fontsize=7.2,
                    )

            ax_top.set_xscale("log")
            ax_top.set_xlim(20.0, max(40.0, nyq))
            ax_top.set_ylim(-110.0, ymax)
            ax_top.axhline(0.0, color=C_ERROR, linestyle="--", linewidth=0.7, alpha=0.7)
            ax_top.legend(loc="lower left", fontsize=7.2, facecolor=C_SURFACE, edgecolor=C_BORDER, labelcolor=C_TEXT, ncol=2)
    else:
        ax_top.text(0.5, 0.5, "Spectrum unavailable (empty, silent, or non-finite)", transform=ax_top.transAxes, color=C_MUTED, ha="center", va="center")

    ax_top.set_xlabel("Frequency (Hz, log)", fontsize=8.5)
    ax_top.set_ylabel("Amplitude (dBFS) / PSD (dBFS/Hz)", fontsize=8.5)

    # Bottom panel: 9 Frequency Bands + DC (Parseval energy fraction %)
    dc_e = spec["dc_energy"]
    labels = ["DC"] + [b["label"].replace(" (excl. DC)", "") for b in spec["bands"]]
    fracs = [(dc_e["energy_fraction"] or 0.0) * 100.0] + [
        (b["energy_fraction"] or 0.0) * 100.0 for b in spec["bands"]
    ]
    colors = [C_SECONDARY] + [
        C_BORDER if b["status"] == "unavailable_above_nyquist" else (C_TERTIARY if b["resolution_limited"] else C_PRIMARY)
        for b in spec["bands"]
    ]
    x_pos = np.arange(len(labels))
    bars = ax_bot.bar(x_pos, fracs, color=colors, edgecolor=C_SURFACE, linewidth=0.6)
    ax_bot.set_xticks(x_pos)
    ax_bot.set_xticklabels(labels, fontsize=7.5, rotation=18, ha="right")
    ax_bot.set_ylabel("Energy Share (%)", fontsize=8.5)
    ax_bot.set_ylim(0.0, max(15.0, max(fracs, default=0.0) * 1.18))
    for bar, fval in zip(bars, fracs):
        if fval >= 0.5:
            ax_bot.text(bar.get_x() + bar.get_width() / 2.0, fval + 0.6, f"{fval:.1f}%", ha="center", va="bottom", color=C_TEXT, fontsize=7.0)

    res = spec["resolution"]
    fig.suptitle(
        f"FFT Spectrum & Parseval Band Energy — {label}\n"
        f"native df={_fmt(res['native_df_hz'], '.2f', ' Hz')} (N={res['native_fft_length']})  |  "
        f"display grid df={_fmt(res['display_fft_df_hz'], '.2f', ' Hz')} (N_fft={res['display_fft_length']})",
        color=C_TEXT,
        fontsize=9.5,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.08, right=0.985, top=0.89, bottom=0.13)
    return _fig_to_verified_png(fig)


def _render_control_gain_png(
    wav: WavData,
    metrics: dict[str, Any],
    alignment: dict[str, Any] | None,
    label: str,
    *,
    db_mode: bool,
) -> bytes:
    ctl = metrics["control_signal"]
    integrity = metrics["integrity"]
    sr = wav.sample_rate_hz
    dur_ms = integrity["duration_ms"]

    fig, ax = plt.subplots(figsize=(11.0, 3.6))
    fig.patch.set_facecolor(C_SURFACE)
    _style_axis(ax)

    if not integrity["has_non_finite"] and wav.sample_frames > 0:
        dec = decimate_waveform_minmax(wav.samples_f64[:, 0], num_bins=2000)
        t_ms = (dec["index"] / float(sr)) * 1000.0
        if db_mode:
            with np.errstate(divide="ignore"):
                y_min = 20.0 * np.log10(np.maximum(dec["min"], 1e-6))
                y_max = 20.0 * np.log10(np.maximum(dec["max"], 1e-6))
            ax.fill_between(t_ms, 0.0, y_min, color=C_TERTIARY, alpha=0.28)
            ax.plot(t_ms, y_min, color=C_PRIMARY, linewidth=1.2)
            ax.axhline(0.0, color=C_BORDER_STRONG, linewidth=0.8)
            ax.axhline(-6.0, color=C_ERROR, linestyle="--", linewidth=0.9, label="-6.0 dB duck floor")
            ax.set_ylim(min(-7.5, (ctl["min_gain_db"] or -6.0) - 1.5), 0.8)
            ax.set_ylabel("Attenuation (dB)", fontsize=9)
        else:
            ax.fill_between(t_ms, dec["min"], dec["max"], color=C_PRIMARY, alpha=0.5)
            ax.plot(t_ms, dec["min"], color=C_PRIMARY, linewidth=1.2)
            ax.axhline(1.0, color=C_SUCCESS, linestyle="--", linewidth=0.8, label="1.0 unity")
            ax.axhline(10.0 ** (-6.0 / 20.0), color=C_ERROR, linestyle="--", linewidth=0.9, label="0.5012 (-6 dB)")
            ax.set_ylim(max(0.0, (ctl["min_gain_linear"] or 0.5) - 0.12), 1.08)
            ax.set_ylabel("Linear Gain", fontsize=9)

        for iv in ctl["duck_intervals_ms"]:
            ax.axvspan(iv["start_ms"], iv["end_ms"], color=C_TERTIARY, alpha=0.14)
        if alignment and alignment.get("duck_starts_local_ms"):
            for ds in alignment["duck_starts_local_ms"]:
                if 0.0 <= ds <= dur_ms:
                    ax.axvline(ds, color=C_SPARK, linestyle=":", linewidth=1.0)
        ax.set_xlim(0.0, max(1.0, dur_ms))
        ax.legend(loc="lower right", fontsize=7.8, facecolor=C_SURFACE, edgecolor=C_BORDER, labelcolor=C_TEXT)

    ax.set_xlabel("Time (ms)", fontsize=9)
    kind_title = "Ducking Attenuation (dB)" if db_mode else "Ducking Linear Gain Curve"
    fig.suptitle(
        f"Control Signal: {kind_title} — {label}\n"
        f"min={_fmt(ctl['min_gain_linear'], '.4f')} ({_fmt(ctl['min_gain_db'], '+.2f', ' dB')})  |  "
        f"ducked={ctl['ducked_duration_ms']:.1f} ms ({(ctl['ducked_fraction'] or 0.0)*100.0:.1f}%)  |  intervals={len(ctl['duck_intervals_ms'])}",
        color=C_TEXT,
        fontsize=9.5,
        fontweight="bold",
        y=0.97,
    )
    fig.subplots_adjust(left=0.08, right=0.985, top=0.85, bottom=0.16)
    return _fig_to_verified_png(fig)


def _paste_fitted(canvas: Image.Image, png_data: bytes, box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    with Image.open(io.BytesIO(png_data)) as img:
        rgb = img.convert("RGB")
        rgb.thumbnail((bw - 4, bh - 4), Image.Resampling.LANCZOS)
        px = x0 + (bw - rgb.width) // 2
        py = y0 + (bh - rgb.height) // 2
        canvas.paste(rgb, (px, py))


def _load_mono_font(size: int) -> ImageFont.ImageFont:
    for candidate in ("consola.ttf", "DejaVuSansMono.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _render_analysis_sheet_png(
    metrics: dict[str, Any],
    loudness: dict[str, Any],
    provenance: dict[str, Any] | None,
    panel_pngs: dict[str, bytes],
    label: str,
    *,
    is_control: bool,
) -> bytes:
    W, H = (1800, 960) if is_control else (1920, 1280)
    canvas = Image.new("RGB", (W, H), C_SURFACE)
    draw = ImageDraw.Draw(canvas)
    f_title = _load_mono_font(20)
    f_sub = _load_mono_font(14)
    f_kpi = _load_mono_font(13)

    # Top provenance header bar
    header_h = 74
    draw.rectangle([0, 0, W - 1, header_h - 1], fill=C_ELEV)
    draw.line([(0, header_h - 1), (W - 1, header_h - 1)], fill=C_PRIMARY, width=2)

    integ = metrics["integrity"]
    amp = metrics["amplitude"]["aggregate"]
    prov_b = provenance.get("observation_boundary") if provenance else None
    prov_c = provenance.get("audio_provenance_class") if provenance else "standalone"
    line1 = (
        f"KUROK2D AUDIO ANALYSIS SHEET  |  {label}  |  "
        f"{integ['sample_format']} {integ['sample_rate_hz']}Hz {integ['channels']}ch ({integ['duration_ms']:.1f} ms)"
    )
    line2 = (
        f"category={loudness['measurement_category']}  |  boundary={prov_b} ({prov_c})  |  "
        f"pcm_sha={integ['sha256_pcm'][:12]}  |  data_off={integ['data_chunk_offset']}B  |  "
        f"schema=v1"
    )
    draw.text((16, 12), line1, fill=C_TEXT, font=f_title)
    draw.text((16, 44), line2, fill=C_MUTED, font=f_sub)

    pad = 12
    if is_control:
        ctl = metrics["control_signal"]
        left_w = 1240
        box1 = (pad, header_h + pad, left_w, header_h + 430)
        box2 = (pad, header_h + 444, left_w, H - pad)
        kpi_box = (left_w + pad, header_h + pad, W - pad, H - pad)
        for b in (box1, box2, kpi_box):
            draw.rectangle(b, fill=C_ELEV, outline=C_BORDER, width=1)
        _paste_fitted(canvas, panel_pngs["gain-curve.png"], box1)
        _paste_fitted(canvas, panel_pngs["attenuation-db.png"], box2)
        lines = [
            "CONTROL SIGNAL METRICS",
            "-" * 42,
            f"Category       : control_signal",
            f"Sample Format  : {integ['sample_format']}",
            f"Frames / Dur   : {integ['sample_frames']} / {integ['duration_ms']:.2f} ms",
            f"Min Gain (lin) : {_fmt(ctl['min_gain_linear'], '.5f')}",
            f"Max Gain (lin) : {_fmt(ctl['max_gain_linear'], '.5f')}",
            f"Min Gain (dB)  : {_fmt(ctl['min_gain_db'], '+.3f', ' dB')}",
            f"Max Atten (dB) : {_fmt(ctl['max_attenuation_db'], '.3f', ' dB')}",
            f"Ducked Dur     : {ctl['ducked_duration_ms']:.2f} ms",
            f"Ducked Frac    : {(ctl['ducked_fraction'] or 0.0)*100.0:.2f}%",
            f"Intervals      : {len(ctl['duck_intervals_ms'])}",
            "",
            "NOTE:",
            "Acoustic spectrogram, spectrum, stereo,",
            "and EBU R128 loudness are marked N/A",
            "(not_applicable_control_signal).",
        ]
        y = kpi_box[1] + 16
        for ln in lines:
            col = C_PRIMARY if ln == "CONTROL SIGNAL METRICS" else C_TEXT
            draw.text((kpi_box[0] + 14, y), ln, fill=col, font=f_kpi)
            y += 22
        return _pil_to_verified_png(canvas)

    # Acoustic 6-slot layout: 3 columns x 2 rows
    col_w = (W - pad * 4) // 3
    row_h = (H - header_h - pad * 3) // 2
    boxes = [
        (pad, header_h + pad, pad + col_w, header_h + pad + row_h),
        (pad * 2 + col_w, header_h + pad, pad * 2 + col_w * 2, header_h + pad + row_h),
        (pad * 3 + col_w * 2, header_h + pad, W - pad, header_h + pad + row_h),
        (pad, header_h + pad * 2 + row_h, pad + col_w, H - pad),
        (pad * 2 + col_w, header_h + pad * 2 + row_h, pad * 2 + col_w * 2, H - pad),
        (pad * 3 + col_w * 2, header_h + pad * 2 + row_h, W - pad, H - pad),
    ]
    for b in boxes:
        draw.rectangle(b, fill=C_ELEV, outline=C_BORDER, width=1)

    _paste_fitted(canvas, panel_pngs["waveform.png"], boxes[0])
    _paste_fitted(canvas, panel_pngs["transient-zoom.png"], boxes[1])
    _paste_fitted(canvas, panel_pngs["envelope.png"], boxes[2])
    _paste_fitted(canvas, panel_pngs["spectrogram.png"], boxes[3])
    _paste_fitted(canvas, panel_pngs["spectrum.png"], boxes[4])

    # Slot 5: Quantitative KPI & Provenance Summary Panel
    kb = boxes[5]
    temp = metrics["temporal"]
    spec = metrics["spectral"]
    st = metrics["stereo"]
    desc = spec["descriptors"]
    pks = spec["dominant_peaks"]
    top_pk = f"{pks[0]['frequency_hz']:.0f}Hz ({pks[0]['amplitude_dbfs']:+.1f}dB)" if pks else "none"

    kpi_lines = [
        ("QUANTITATIVE SUMMARY & PROVENANCE", C_PRIMARY),
        ("-" * 52, C_BORDER_STRONG),
        (f"Peak      : {_fmt(amp['peak_linear'], '.4f')} ({_fmt(amp['peak_dbfs'], '+.2f', ' dBFS')})  Headroom: {_fmt(amp['peak_headroom_db'], '+.2f', ' dB')}", C_TEXT),
        (f"RMS/Crest : {_fmt(amp['rms_dbfs'], '+.2f', ' dBFS')}  Crest: {_fmt(amp['crest_factor_db'], '.2f', ' dB')}  DC: {_fmt(amp['dc_offset_linear'], '+.2e')}", C_TEXT),
        (f"FullScale : {amp['full_scale_sample_count']}  MaxRun: {amp['max_consecutive_full_scale_run']}  SuspClip: {amp['suspected_pcm_clipping']}", C_TEXT),
        (f"F32 >1.0  : {amp['float32_over_range_sample_count']}  NonFinite: {integ['non_finite_sample_count']}  Silent: {integ['is_silent']}", C_ERROR if (amp['float32_over_range_sample_count'] or 0) > 0 else C_TEXT),
        ("-" * 52, C_BORDER_STRONG),
        (f"TruePeak  : {_fmt(loudness['true_peak_dbtp'], '+.2f', ' dBTP')} (TP-SP: {_fmt(loudness['true_peak_over_sample_peak_db'], '+.2f', ' dB')}) [{loudness['true_peak_source']}]", C_TEXT),
        (f"Integ I   : {_fmt(loudness['integrated_lufs'], '.2f', ' LUFS')} [{loudness['integrated_status']}]", C_TEXT),
        (f"Mom / ST  : M={_fmt(loudness['momentary_max_lufs'], '.2f')} [{loudness['momentary_status']}] | S={_fmt(loudness['short_term_max_lufs'], '.2f')} [{loudness['short_term_status']}]", C_TEXT),
        (f"LRA       : {_fmt(loudness['lra_lu'], '.2f', ' LU')} [{loudness['lra_status']}]  dualmono={loudness['ebur128_dualmono']}", C_TEXT),
        ("-" * 52, C_BORDER_STRONG),
        (f"Temporal  : scope={temp['envelope_scope']}", C_MUTED),
        (f"Attack    : onset={_fmt(temp['peak_envelope']['onset_time_ms'], '.2f', 'ms')}  10-90={_fmt(temp['peak_envelope']['attack_10_90_ms'], '.2f', 'ms')}  pk={_fmt(temp['peak_time_ms'], '.1f', 'ms')}", C_TEXT),
        (f"Decay RMS : -6dB={_fmt(temp['rms_envelope']['decay_to_minus6db_ms'], '.1f', 'ms')}  -20dB={_fmt(temp['rms_envelope']['decay_to_minus20db_ms'], '.1f', 'ms')}  Tail-40={_fmt(temp['peak_envelope']['audible_tail_rel_minus40db_ms'], '.1f', 'ms')}", C_TEXT),
        ("-" * 52, C_BORDER_STRONG),
        (f"Spectral  : Centroid={_fmt(desc['spectral_centroid_hz'], '.0f', 'Hz')}  BW={_fmt(desc['spectral_bandwidth_hz'], '.0f', 'Hz')}", C_TEXT),
        (f"Rolloff   : 85%={_fmt(desc['spectral_rolloff_85_hz'], '.0f', 'Hz')}  95%={_fmt(desc['spectral_rolloff_95_hz'], '.0f', 'Hz')}  Top={top_pk}", C_TEXT),
        (f"Parseval  : rel_err={_fmt(spec['parseval']['relative_error'], '.1e')}  bins={spec['parseval']['bins_counted']}/{spec['parseval']['total_rfft_bins']}", C_MUTED),
        ("-" * 52, C_BORDER_STRONG),
        (f"Stereo    : app={st['stereo_applicable']}  r={_fmt(st['stereo_correlation'], '+.3f')}  bal={_fmt(st['channel_energy_balance_db'], '+.2f', 'dB')}", C_TEXT),
        (f"M/S Mono  : mid={_fmt((st['mid_energy_fraction'] or 0.0)*100.0 if st['mid_energy_fraction'] is not None else None, '.1f', '%')}  loss={_fmt(st['mono_downmix_loss_db'], '+.2f', 'dB')}  [{st['mono_compatibility']}]", C_TEXT),
        ("-" * 52, C_BORDER_STRONG),
        (f"MasterApp : {provenance.get('nonlinear_master_applied') if provenance else 'unknown'}  Rerender: {provenance.get('is_diagnostic_rerender') if provenance else 'unknown'}", C_MUTED),
        (f"AttrNote  : melee_impact_to_cast=null | projectile_to_cast=null", C_MUTED),
    ]
    y = kb[1] + 14
    for text, color in kpi_lines:
        draw.text((kb[0] + 12, y), text, fill=color, font=f_kpi)
        y += 22

    return _pil_to_verified_png(canvas)


def render_target_plots(
    wav: WavData,
    metrics: dict[str, Any],
    loudness: dict[str, Any],
    *,
    label: str,
    provenance: dict[str, Any] | None = None,
    alignment: dict[str, Any] | None = None,
    duck_wav: WavData | None = None,
    relative_spectrum: bool = False,
) -> dict[str, bytes]:
    """Render all comparable PNGs for one target and return {filename: verified_png_bytes}."""
    if loudness.get("measurement_category") == "control_signal":
        panels = {
            "gain-curve.png": _render_control_gain_png(wav, metrics, alignment, label, db_mode=False),
            "attenuation-db.png": _render_control_gain_png(wav, metrics, alignment, label, db_mode=True),
        }
        panels["analysis-sheet.png"] = _render_analysis_sheet_png(
            metrics, loudness, provenance, panels, label, is_control=True
        )
        return panels

    panels = {
        "waveform.png": _render_waveform_png(wav, metrics, alignment, label),
        "transient-zoom.png": _render_transient_zoom_png(wav, metrics, label),
        "envelope.png": _render_envelope_png(wav, metrics, alignment, duck_wav, label),
        "spectrogram.png": _render_spectrogram_png(wav, metrics, alignment, label),
        "spectrum.png": _render_spectrum_png(wav, metrics, label, relative_spectrum=relative_spectrum),
    }
    panels["analysis-sheet.png"] = _render_analysis_sheet_png(
        metrics, loudness, provenance, panels, label, is_control=False
    )
    return panels
