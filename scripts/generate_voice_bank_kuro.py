#!/usr/bin/env python3
"""Generate the "Kuro-Neko Arena Master" voice bank via local Kokoro TTS + deterministic DSP.

Outputs 29 stereo 48 kHz 16-bit PCM WAV clips in `assets/voice_bank_kuro/` (100% non-destructive
to legacy `assets/voice_bank/`) plus `out/preview/kuro_voice_audition.wav`.

Voice blending (Kokoro-82M native tensor blend):
  - English lines : 0.60 * am_fenrir + 0.40 * jm_kumo
  - Japanese line : 0.85 * jm_kumo   + 0.15 * am_fenrir  (raw phonemes `haʥime!`)

DSP chain (ffmpeg + numpy, zero scipy, zero external audio assets):
  - Pitch weighting: -1.8 semitones (tempo preserved via `atempo`)
  - Grit & clarity : HPF 100 Hz, -2 dB @ 420 Hz, +3 dB @ 3.6 kHz, light compression + tanh tape sat
  - Dojo slapback  : ~240 ms multi-tap stereo stone IR, LPF 4 kHz on wet tail, 13.5% wet
  - Sonic signature: procedural Hyoshigi / Taiko / dark bronze gong / subtle low feline growl
                     (NO loud percussive layering on the 8 orb names or 8 `*_wins` lines)
  - Final format   : 48000 Hz, 2ch stereo, PCM_16, peak normalized to -1.0 dBFS
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

# Configure Windows eSpeak NG paths before importing kokoro/phonemizer/misaki.
_ESPEAK_DIR = Path(r"C:\Program Files\eSpeak NG")
_ESPEAK_DLL = _ESPEAK_DIR / "libespeak-ng.dll"
if os.name == "nt" and _ESPEAK_DIR.is_dir():
    current_path = os.environ.get("PATH", "")
    if str(_ESPEAK_DIR).lower() not in current_path.lower():
        os.environ["PATH"] = f"{_ESPEAK_DIR}{os.pathsep}{current_path}"
    if _ESPEAK_DLL.is_file() and not os.environ.get("PHONEMIZER_ESPEAK_LIBRARY"):
        os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = str(_ESPEAK_DLL)

import numpy as np
import soundfile as sf
import torch
from kokoro import KPipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "assets" / "voice_bank_kuro"
AUDITION_PATH = REPO_ROOT / "out" / "preview" / "kuro_voice_audition.wav"
RAID_AUDITION_PATH = REPO_ROOT / "out" / "preview" / "phase6e" / "kuro_raid_voice_audition.wav"

RAW_SAMPLE_RATE = 24_000
TARGET_SAMPLE_RATE = 48_000
TARGET_CHANNELS = 2
TARGET_PEAK_DBFS = -1.0
TARGET_PEAK_LINEAR = 10.0 ** (TARGET_PEAK_DBFS / 20.0)
GLOBAL_SEED = 42

PITCH_SEMITONES = -1.8
PITCH_RATIO = 2.0 ** (PITCH_SEMITONES / 12.0)  # ~0.9012505
BASE_TEMPO_COMP = 1.0 / PITCH_RATIO            # ~1.1095694
MAX_EXTRA_TEMPO = 1.35

AUDITION_GAP_SECONDS = 0.55
SEQ_ROUND_GAP_SECONDS = 0.08
SEQ_INTRO_GAP_SECONDS = 0.06


@dataclass(frozen=True)
class ClipSpec:
    clip_id: str
    text: str
    max_dur: float
    layer: str  # "hyoshigi_taiko" | "ko_gong_feline" | "hyoshigi_light" | "none"
    voice_kind: str = "en"  # "en" | "en_crisp" | "jp"
    raw_phonemes: str | None = None
    kokoro_speed: float = 1.12
    tail_budget: float = 0.10
    alias_of: str | None = None
    vocal_onset_delay_ms: float = 0.0
    trim_thresh_db: float = -42.0
    raw_trail_ms: float = 22.0
    shaped_trail_ms: float = 14.0
    category: str = "core"  # "core" | "raid"


CLIPS: list[ClipSpec] = [
    # 1. Duel Action (4)
    ClipSpec(
        "fight",
        "[Fight](/f\u02c8a\u026at/)!",
        0.65,
        "hyoshigi_taiko",
        voice_kind="en_crisp",
        kokoro_speed=1.04,
        tail_budget=0.08,
        vocal_onset_delay_ms=20.0,
        trim_thresh_db=-56.0,
        raw_trail_ms=65.0,
        shaped_trail_ms=55.0,
    ),
    ClipSpec(
        "hajime",
        "Hajime!",
        0.70,
        "hyoshigi_taiko",
        voice_kind="jp",
        raw_phonemes="ha\u02a5ime!",  # haʥime!
        kokoro_speed=1.16,
        tail_budget=0.14,
    ),
    ClipSpec("ko", "Knockout!", 0.85, "ko_gong_feline", kokoro_speed=1.10, tail_budget=0.18),
    ClipSpec(
        "ko_clutch",
        "Clutch! Knockout!",
        0.90,
        "ko_gong_feline",
        kokoro_speed=1.22,
        tail_budget=0.10,
    ),
    # 2. Full-Phrase Winner Callouts (8) — NO loud Taiko/Hyoshigi layering, strict <= 1.00s
    ClipSpec("demon_katana_wins", "Demon Katana wins!", 1.00, "none", kokoro_speed=1.24, tail_budget=0.06),
    ClipSpec("dragon_slayer_wins", "Dragon Slayer wins!", 1.00, "none", kokoro_speed=1.24, tail_budget=0.06),
    ClipSpec(
        "colosseum_gladius_wins",
        "Colosseum [Gladius](/\u0261l\u02c8\u0251di\u0259s/) wins!",
        1.00,
        "none",
        kokoro_speed=1.34,
        tail_budget=0.05,
    ),
    ClipSpec("executioner_axe_wins", "Executioner Axe wins!", 1.00, "none", kokoro_speed=1.32, tail_budget=0.05),
    ClipSpec("primal_spear_wins", "Primal Spear wins!", 1.00, "none", kokoro_speed=1.20, tail_budget=0.06),
    ClipSpec(
        "aegis_shield_wins",
        "[Aegis](/\u02c8i\u02d0d\u0292\u02c8\u026as/), Shield wins!",
        1.00,
        "none",
        voice_kind="en_crisp",
        kokoro_speed=1.24,
        tail_budget=0.05,
    ),
    ClipSpec("titan_bow_wins", "Titan Bow wins!", 1.00, "none", kokoro_speed=1.18, tail_budget=0.06),
    ClipSpec("arcane_wand_wins", "Arcane Wand wins!", 1.00, "none", kokoro_speed=1.22, tail_budget=0.06),
    # 3. Versus + 8 Modular Orb Names — NO loud Taiko/Hyoshigi on weapon names
    ClipSpec("versus", "Versus!", 0.70, "hyoshigi_light", kokoro_speed=1.16, tail_budget=0.10),
    ClipSpec("demon_katana", "Demon Katana!", 0.90, "none", kokoro_speed=1.16, tail_budget=0.08),
    ClipSpec("dragon_slayer", "Dragon Slayer!", 0.90, "none", kokoro_speed=1.16, tail_budget=0.08),
    ClipSpec(
        "colosseum_gladius",
        "Colosseum [Gladius](/\u0261l\u02c8\u0251di\u0259s/)!",
        0.90,
        "none",
        kokoro_speed=1.30,
        tail_budget=0.05,
    ),
    ClipSpec("executioner_axe", "Executioner Axe!", 0.90, "none", kokoro_speed=1.28, tail_budget=0.05),
    ClipSpec("primal_spear", "Primal Spear!", 0.90, "none", kokoro_speed=1.14, tail_budget=0.08),
    ClipSpec(
        "aegis_shield",
        "[Aegis](/\u02c8i\u02d0d\u0292\u02c8\u026as/), Shield!",
        0.90,
        "none",
        voice_kind="en_crisp",
        kokoro_speed=1.18,
        tail_budget=0.06,
    ),
    ClipSpec("titan_bow", "Titan Bow!", 0.90, "none", kokoro_speed=1.14, tail_budget=0.08),
    ClipSpec("arcane_wand", "Arcane Wand!", 0.90, "none", kokoro_speed=1.16, tail_budget=0.08),
    # 4. Tournament Rounds (4 primary) + Legacy Drop-In Aliases (4) = 29 total
    ClipSpec("qf", "Quarter Final!", 1.05, "hyoshigi_taiko", kokoro_speed=1.14, tail_budget=0.16),
    ClipSpec("sf", "Semi Final!", 1.05, "hyoshigi_taiko", kokoro_speed=1.14, tail_budget=0.16),
    ClipSpec("final", "Grand Final!", 1.10, "ko_gong_feline", kokoro_speed=1.12, tail_budget=0.18),
    ClipSpec("champion", "Arena Champion!", 1.20, "ko_gong_feline", kokoro_speed=1.12, tail_budget=0.18),
    ClipSpec("quarterfinal", "Quarter Final!", 1.05, "hyoshigi_taiko", alias_of="qf"),
    ClipSpec("semifinal", "Semi Final!", 1.05, "hyoshigi_taiko", alias_of="sf"),
    ClipSpec("grand_final", "Grand Final!", 1.10, "ko_gong_feline", alias_of="final"),
    ClipSpec("wins", "Wins!", 0.65, "none", kokoro_speed=1.14, tail_budget=0.08),
    # 5. Phase 6E Boss Raid Clips (18): Intro/Outcome + Waves 1..=12 + Final Wave + Phase 2
    ClipSpec(
        "boss_raid",
        "Champion Boss Raid!",
        1.45,
        "ko_gong_feline",
        kokoro_speed=1.10,
        tail_budget=0.20,
        raw_trail_ms=35.0,
        shaped_trail_ms=24.0,
        category="raid",
    ),
    ClipSpec("wave_1", "Wave One!", 1.15, "hyoshigi_taiko", kokoro_speed=1.12, tail_budget=0.18, raw_trail_ms=32.0, shaped_trail_ms=22.0, category="raid"),
    ClipSpec("wave_2", "Wave Two!", 1.15, "hyoshigi_taiko", kokoro_speed=1.12, tail_budget=0.18, raw_trail_ms=32.0, shaped_trail_ms=22.0, category="raid"),
    ClipSpec("wave_3", "Wave Three!", 1.15, "hyoshigi_taiko", kokoro_speed=1.12, tail_budget=0.18, raw_trail_ms=32.0, shaped_trail_ms=22.0, category="raid"),
    ClipSpec("wave_4", "Wave Four!", 1.15, "hyoshigi_taiko", kokoro_speed=1.12, tail_budget=0.18, raw_trail_ms=32.0, shaped_trail_ms=22.0, category="raid"),
    ClipSpec("wave_5", "Wave Five!", 1.15, "hyoshigi_taiko", kokoro_speed=1.12, tail_budget=0.18, raw_trail_ms=32.0, shaped_trail_ms=22.0, category="raid"),
    ClipSpec("wave_6", "Wave Six!", 1.15, "hyoshigi_taiko", kokoro_speed=1.12, tail_budget=0.18, raw_trail_ms=32.0, shaped_trail_ms=22.0, category="raid"),
    ClipSpec("wave_7", "Wave Seven!", 1.15, "hyoshigi_taiko", kokoro_speed=1.12, tail_budget=0.18, raw_trail_ms=32.0, shaped_trail_ms=22.0, category="raid"),
    ClipSpec("wave_8", "Wave Eight!", 1.15, "hyoshigi_taiko", kokoro_speed=1.12, tail_budget=0.18, raw_trail_ms=32.0, shaped_trail_ms=22.0, category="raid"),
    ClipSpec("wave_9", "Wave Nine!", 1.15, "hyoshigi_taiko", kokoro_speed=1.12, tail_budget=0.18, raw_trail_ms=32.0, shaped_trail_ms=22.0, category="raid"),
    ClipSpec("wave_10", "Wave Ten!", 1.15, "hyoshigi_taiko", kokoro_speed=1.12, tail_budget=0.18, raw_trail_ms=32.0, shaped_trail_ms=22.0, category="raid"),
    ClipSpec("wave_11", "Wave Eleven!", 1.20, "hyoshigi_taiko", kokoro_speed=1.12, tail_budget=0.18, raw_trail_ms=32.0, shaped_trail_ms=22.0, category="raid"),
    ClipSpec("wave_12", "Wave Twelve!", 1.15, "hyoshigi_taiko", kokoro_speed=1.12, tail_budget=0.18, raw_trail_ms=32.0, shaped_trail_ms=22.0, category="raid"),
    ClipSpec(
        "final_wave",
        "Final Wave!",
        1.25,
        "ko_gong_feline",
        kokoro_speed=1.08,
        tail_budget=0.20,
        raw_trail_ms=35.0,
        shaped_trail_ms=24.0,
        category="raid",
    ),
    ClipSpec(
        "phase_two",
        "Phase Two!",
        1.15,
        "hyoshigi_taiko",
        kokoro_speed=1.08,
        tail_budget=0.18,
        raw_trail_ms=35.0,
        shaped_trail_ms=24.0,
        category="raid",
    ),
    ClipSpec(
        "raid_cleared",
        "Raid Cleared!",
        1.20,
        "ko_gong_feline",
        kokoro_speed=1.10,
        tail_budget=0.20,
        raw_trail_ms=35.0,
        shaped_trail_ms=24.0,
        category="raid",
    ),
    ClipSpec(
        "boss_wins",
        "Boss Victory!",
        1.00,
        "none",
        kokoro_speed=1.14,
        tail_budget=0.08,
        raw_trail_ms=30.0,
        shaped_trail_ms=20.0,
        category="raid",
    ),
    ClipSpec(
        "raiders_win",
        "Raiders Win!",
        1.00,
        "none",
        kokoro_speed=1.14,
        tail_budget=0.08,
        raw_trail_ms=30.0,
        shaped_trail_ms=20.0,
        category="raid",
    ),
]


def clip_seed(clip_id: str) -> int:
    digest = hashlib.sha256(f"kuro_neko:{GLOBAL_SEED}:{clip_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def trim_silence_mono(
    x: np.ndarray,
    sr: int,
    thresh_db: float = -42.0,
    lead_ms: float = 3.0,
    trail_ms: float = 18.0,
) -> np.ndarray:
    """Trim leading and trailing silence tightly while keeping a micro fade-in."""
    if x.size == 0:
        return x
    peak = float(np.max(np.abs(x)))
    if peak < 1e-6:
        return x
    thresh = peak * (10.0 ** (thresh_db / 20.0))
    idx = np.flatnonzero(np.abs(x) >= thresh)
    if idx.size == 0:
        return x
    lead_keep = int(round(sr * lead_ms / 1000.0))
    trail_keep = int(round(sr * trail_ms / 1000.0))
    start = max(0, int(idx[0]) - lead_keep)
    end = min(x.size, int(idx[-1]) + 1 + trail_keep)
    out = x[start:end].astype(np.float32, copy=True)
    fade_in = min(int(round(sr * 0.0025)), out.size)
    if fade_in > 1:
        out[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    return out


def measure_leading_silence_ms(stereo: np.ndarray, sr: int, thresh_db: float = -42.0) -> float:
    mono = np.max(np.abs(stereo), axis=1)
    peak = float(np.max(mono)) if mono.size else 0.0
    if peak < 1e-6:
        return 0.0
    idx = np.flatnonzero(mono >= peak * (10.0 ** (thresh_db / 20.0)))
    if idx.size == 0:
        return 0.0
    return (int(idx[0]) / sr) * 1000.0


def synthesize_raw(
    pipeline: KPipeline,
    voice_tensor: torch.Tensor,
    spec: ClipSpec,
) -> np.ndarray:
    torch.manual_seed(GLOBAL_SEED)
    chunks: list[np.ndarray] = []
    if spec.raw_phonemes is not None:
        gen = pipeline.generate_from_tokens(
            spec.raw_phonemes,
            voice=voice_tensor,
            speed=spec.kokoro_speed,
        )
    else:
        gen = pipeline(spec.text, voice=voice_tensor, speed=spec.kokoro_speed)

    for result in gen:
        audio = result.audio
        if audio is None:
            continue
        arr = audio.detach().cpu().numpy() if isinstance(audio, torch.Tensor) else np.asarray(audio)
        arr = np.asarray(arr, dtype=np.float32).reshape(-1)
        if arr.size > 0:
            chunks.append(arr)

    if not chunks:
        raise RuntimeError(f"Kokoro returned empty audio for {spec.clip_id!r} ({spec.text!r})")

    return trim_silence_mono(
        np.concatenate(chunks),
        RAW_SAMPLE_RATE,
        thresh_db=spec.trim_thresh_db,
        lead_ms=3.0,
        trail_ms=spec.raw_trail_ms,
    )


def chain_atempo(factor: float) -> str:
    """Build valid ffmpeg atempo filter chain (each node in [0.5, 2.0])."""
    parts: list[str] = []
    remaining = float(factor)
    while remaining > 2.0:
        parts.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        parts.append("atempo=0.5")
        remaining *= 2.0
    parts.append(f"atempo={remaining:.6f}")
    return ",".join(parts)


def run_ffmpeg_voice_shaping(
    ffmpeg_bin: str,
    in_wav: Path,
    out_wav: Path,
    extra_tempo: float,
) -> None:
    total_tempo = BASE_TEMPO_COMP * extra_tempo
    af = ",".join(
        [
            f"asetrate={RAW_SAMPLE_RATE}*{PITCH_RATIO:.7f}",
            f"aresample={TARGET_SAMPLE_RATE}",
            chain_atempo(total_tempo),
            "highpass=f=100",
            "equalizer=f=420:t=q:w=1.4:g=-2.0",
            "equalizer=f=3600:t=q:w=1.1:g=3.0",
            "acompressor=threshold=-16dB:ratio=3.2:attack=5:release=60:makeup=2",
        ]
    )
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(in_wav),
        "-af",
        af,
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-ac",
        "1",
        "-c:a",
        "pcm_f32le",
        str(out_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg voice shaping failed for {out_wav.name}:\n{res.stderr}")


def one_pole_lpf(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    """Deterministic single-pole low-pass filter (no scipy required)."""
    if x.size == 0:
        return x
    rc = 1.0 / (2.0 * np.pi * cutoff_hz)
    dt = 1.0 / sr
    alpha = dt / (rc + dt)
    out = np.empty_like(x, dtype=np.float32)
    acc = 0.0
    for i in range(x.size):
        acc += alpha * (float(x[i]) - acc)
        out[i] = acc
    return out


def one_pole_hpf(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    return x - one_pole_lpf(x, cutoff_hz, sr)


def soft_tube_saturation(x: np.ndarray) -> np.ndarray:
    """Warm tape/tube saturation adding subtle gravelly upper-mid harmonics."""
    pre_peak = float(np.max(np.abs(x)))
    if pre_peak < 1e-6:
        return x
    norm = x / pre_peak
    drive = 1.55
    shaped = np.tanh(drive * norm + 0.04 * norm * norm) / np.tanh(drive)
    out = 0.18 * norm + 0.82 * shaped
    post_peak = float(np.max(np.abs(out)))
    if post_peak > 1e-6:
        out = out * (pre_peak / post_peak)
    return out.astype(np.float32)


def apply_dojo_slapback(mono: np.ndarray, sr: int, wet_mix: float = 0.135) -> np.ndarray:
    """Short ~240 ms stone/dojo multi-tap stereo slapback with 4 kHz low-passed wet tail."""
    tail_len = int(round(sr * 0.240))
    total_len = mono.size + tail_len
    wet_l = np.zeros(total_len, dtype=np.float32)
    wet_r = np.zeros(total_len, dtype=np.float32)

    taps_l = [(0.022, 0.42), (0.047, 0.30), (0.079, 0.22), (0.121, 0.15), (0.173, 0.09), (0.218, 0.05)]
    taps_r = [(0.026, 0.40), (0.051, 0.28), (0.084, 0.21), (0.126, 0.14), (0.179, 0.08), (0.224, 0.045)]

    for delay_s, amp in taps_l:
        d = int(round(delay_s * sr))
        wet_l[d : d + mono.size] += mono * amp
    for delay_s, amp in taps_r:
        d = int(round(delay_s * sr))
        wet_r[d : d + mono.size] += mono * amp

    # Low-pass the reverb tail at 4.0 kHz for warm stone reflections.
    wet_l = one_pole_lpf(wet_l, 4000.0, sr)
    wet_r = one_pole_lpf(wet_r, 4000.0, sr)

    dry = np.zeros(total_len, dtype=np.float32)
    dry[: mono.size] = mono
    out = np.empty((total_len, 2), dtype=np.float32)
    out[:, 0] = dry * (1.0 - wet_mix * 0.35) + wet_l * wet_mix
    out[:, 1] = dry * (1.0 - wet_mix * 0.35) + wet_r * wet_mix
    return out


def synth_hyoshigi_click(length: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Twin hardwood clapper click (Hyoshigi) synthesized from inharmonic wood modes."""
    n = min(length, int(round(sr * 0.085)))
    t = np.arange(n, dtype=np.float32) / sr
    sig = np.zeros(n, dtype=np.float32)
    # Sharp hardwood modes + micro offset double-snap
    for onset_s, gain in [(0.0, 1.0), (0.011, 0.42)]:
        dt = t - onset_s
        mask = dt >= 0.0
        tm = dt[mask]
        env = np.exp(-tm / 0.016)
        modes = (
            0.50 * np.sin(2.0 * np.pi * 2180.0 * tm)
            + 0.35 * np.sin(2.0 * np.pi * 3420.0 * tm)
            + 0.22 * np.sin(2.0 * np.pi * 4890.0 * tm)
        )
        click_noise = one_pole_hpf(rng.standard_normal(tm.size).astype(np.float32), 2800.0, sr)
        click_env = np.exp(-tm / 0.004)
        sig[mask] += gain * (modes * env + 0.35 * click_noise * click_env)
    peak = float(np.max(np.abs(sig)))
    if peak > 1e-6:
        sig /= peak
    return sig


def synth_taiko_hit(length: int, sr: int, f_start: float, f_end: float, decay_s: float) -> np.ndarray:
    n = min(length, int(round(sr * min(0.45, decay_s * 3.0))))
    t = np.arange(n, dtype=np.float32) / sr
    freq = f_end + (f_start - f_end) * np.exp(-t / 0.045)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    env = (1.0 - np.exp(-t / 0.003)) * np.exp(-t / decay_s)
    body = np.sin(phase) + 0.28 * np.sin(1.92 * phase) * np.exp(-t / (decay_s * 0.45))
    sig = (body * env).astype(np.float32)
    peak = float(np.max(np.abs(sig)))
    if peak > 1e-6:
        sig /= peak
    return sig


def synth_dark_bronze_gong(length: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    n = min(length, int(round(sr * 0.65)))
    t = np.arange(n, dtype=np.float32) / sr
    partials = [(165.0, 0.55, 0.36), (248.0, 0.38, 0.28), (392.0, 0.24, 0.21), (587.0, 0.14, 0.16)]
    sig = np.zeros(n, dtype=np.float32)
    for freq, amp, dec in partials:
        detune = 1.0 + float(rng.uniform(-0.004, 0.004))
        sig += amp * np.sin(2.0 * np.pi * freq * detune * t) * np.exp(-t / dec)
    noise = one_pole_lpf(rng.standard_normal(n).astype(np.float32), 2000.0, sr)
    sig += 0.18 * noise * np.exp(-t / 0.035)
    sig = one_pole_lpf(sig, 2200.0, sr)
    env_in = 1.0 - np.exp(-t / 0.004)
    sig = (sig * env_in).astype(np.float32)
    peak = float(np.max(np.abs(sig)))
    if peak > 1e-6:
        sig /= peak
    return sig


def synth_feline_growl_and_claw(length: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Subtle dark low feline growl + crisp claw-swipe hiss (non-cartoon!)."""
    n = min(length, int(round(sr * 0.32)))
    t = np.arange(n, dtype=np.float32) / sr
    # Low purr/growl: saw-like low harmonics amplitude-modulated at ~26 Hz.
    f0 = 86.0 + 18.0 * np.exp(-t / 0.14)
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    carrier = np.sin(phase) + 0.5 * np.sin(2.0 * phase) + 0.25 * np.sin(3.0 * phase)
    growl_mod = 0.55 + 0.45 * np.sin(2.0 * np.pi * 26.0 * t)
    growl_env = (1.0 - np.exp(-t / 0.015)) * np.exp(-t / 0.14)
    growl = one_pole_lpf(carrier * growl_mod * growl_env, 320.0, sr)

    # Claw-swipe metallic air hiss (short, band-limited 2.8-6.2 kHz).
    raw_hiss = rng.standard_normal(n).astype(np.float32)
    band_hiss = one_pole_lpf(one_pole_hpf(raw_hiss, 2800.0, sr), 6200.0, sr)
    hiss_env = (1.0 - np.exp(-t / 0.005)) * np.exp(-t / 0.040)
    claw = band_hiss * hiss_env

    sig = (0.75 * growl + 0.45 * claw).astype(np.float32)
    peak = float(np.max(np.abs(sig)))
    if peak > 1e-6:
        sig /= peak
    return sig


def apply_sonic_signature(
    stereo: np.ndarray,
    layer: str,
    sr: int,
    seed: int,
) -> np.ndarray:
    if layer == "none":
        return stereo

    rng = np.random.default_rng(seed)
    voice_peak = max(float(np.max(np.abs(stereo))), 1e-4)
    n = stereo.shape[0]
    out = stereo.copy()

    def add_mono(sig: np.ndarray, db: float, pan: float = 0.0) -> None:
        gain = voice_peak * (10.0 ** (db / 20.0))
        gl = gain * np.sqrt(0.5 * (1.0 - pan))
        gr = gain * np.sqrt(0.5 * (1.0 + pan))
        m = min(n, sig.size)
        out[:m, 0] += sig[:m] * gl
        out[:m, 1] += sig[:m] * gr

    if layer == "hyoshigi_taiko":
        add_mono(synth_hyoshigi_click(n, sr, rng), db=-8.5, pan=-0.08)
        add_mono(synth_taiko_hit(n, sr, 138.0, 68.0, 0.095), db=-9.5, pan=0.05)
    elif layer == "ko_gong_feline":
        taiko = synth_taiko_hit(n, sr, 102.0, 50.0, 0.24)
        gong = synth_dark_bronze_gong(n, sr, rng)
        low_len = max(taiko.size, gong.size)
        low_hit = np.zeros(low_len, dtype=np.float32)
        low_hit[: taiko.size] += 0.65 * taiko
        low_hit[: gong.size] += 0.45 * gong
        lp = float(np.max(np.abs(low_hit)))
        if lp > 1e-6:
            low_hit /= lp
        add_mono(low_hit, db=-9.0, pan=0.0)
        add_mono(synth_feline_growl_and_claw(n, sr, rng), db=-18.0, pan=0.06)
    elif layer == "hyoshigi_light":
        add_mono(synth_hyoshigi_click(n, sr, rng), db=-11.0, pan=0.0)
    else:
        raise ValueError(f"Unknown sonic signature layer: {layer!r}")

    return out


def finalize_stereo_clip(stereo: np.ndarray, sr: int, max_dur: float) -> np.ndarray:
    """Clamp to `max_dur` with gentle anti-click fade-out and normalize peak to -1.0 dBFS."""
    max_samples = int(round(sr * max_dur))
    if stereo.shape[0] > max_samples:
        stereo = stereo[:max_samples].copy()

    # Smooth 25 ms tail fade-out to eliminate end clicks.
    fade_out = min(int(round(sr * 0.025)), stereo.shape[0])
    if fade_out > 1:
        env = np.linspace(1.0, 0.0, fade_out, dtype=np.float32)[:, None]
        stereo[-fade_out:] *= env

    # Micro 1.5 ms head fade-in.
    fade_in = min(int(round(sr * 0.0015)), stereo.shape[0])
    if fade_in > 1:
        env_in = np.linspace(0.0, 1.0, fade_in, dtype=np.float32)[:, None]
        stereo[:fade_in] *= env_in

    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    if peak > 1e-6:
        stereo = stereo * (TARGET_PEAK_LINEAR / peak)
    stereo = np.clip(stereo, -1.0, 1.0).astype(np.float32)
    return stereo


def build_clip(
    ffmpeg_bin: str,
    pipeline: KPipeline,
    en_voice: torch.Tensor,
    en_crisp_voice: torch.Tensor,
    jp_voice: torch.Tensor,
    spec: ClipSpec,
    tmp_dir: Path,
) -> tuple[Path, float, float, float, float]:
    out_path = OUTPUT_DIR / f"{spec.clip_id}.wav"
    if spec.voice_kind == "jp":
        voice_tensor = jp_voice
    elif spec.voice_kind == "en_crisp":
        voice_tensor = en_crisp_voice
    else:
        voice_tensor = en_voice

    raw_audio = synthesize_raw(pipeline, voice_tensor, spec)
    raw_wav = tmp_dir / f"{spec.clip_id}_raw.wav"
    shaped_wav = tmp_dir / f"{spec.clip_id}_shaped.wav"
    sf.write(raw_wav, raw_audio, RAW_SAMPLE_RATE, subtype="FLOAT")

    # Pass 1: shape with base tempo compensation (-1.8 semitones pitch-locked).
    extra_tempo = 1.0
    run_ffmpeg_voice_shaping(ffmpeg_bin, raw_wav, shaped_wav, extra_tempo)
    shaped, _sr = sf.read(shaped_wav, dtype="float32", always_2d=False)
    shaped = trim_silence_mono(
        np.asarray(shaped, dtype=np.float32).reshape(-1),
        TARGET_SAMPLE_RATE,
        thresh_db=spec.trim_thresh_db,
        lead_ms=2.5,
        trail_ms=spec.shaped_trail_ms,
    )

    # Pass 2 (adaptive, pitch-locked): ensure dry voice + tail fits strictly inside max_dur.
    delay_s = spec.vocal_onset_delay_ms / 1000.0
    target_voice_max = max(0.25, spec.max_dur - spec.tail_budget - delay_s)
    dur_voice = shaped.size / TARGET_SAMPLE_RATE
    if dur_voice > target_voice_max:
        needed = min(MAX_EXTRA_TEMPO, (dur_voice / target_voice_max) * 1.02)
        if needed > 1.01:
            extra_tempo = needed
            run_ffmpeg_voice_shaping(ffmpeg_bin, raw_wav, shaped_wav, extra_tempo)
            shaped, _sr = sf.read(shaped_wav, dtype="float32", always_2d=False)
            shaped = trim_silence_mono(
                np.asarray(shaped, dtype=np.float32).reshape(-1),
                TARGET_SAMPLE_RATE,
                thresh_db=spec.trim_thresh_db,
                lead_ms=2.5,
                trail_ms=spec.shaped_trail_ms,
            )

    # Soft tube/tape saturation + short dojo stone slapback.
    sat = soft_tube_saturation(shaped)
    stereo = apply_dojo_slapback(sat, TARGET_SAMPLE_RATE, wet_mix=0.135)

    # Re-trim any accidental pre-energy silence so leading silence is strictly < 10 ms.
    mono_env = np.max(np.abs(stereo), axis=1)
    peak_env = float(np.max(mono_env)) if mono_env.size else 0.0
    if peak_env > 1e-6:
        idx = np.flatnonzero(mono_env >= peak_env * (10.0 ** (-42.0 / 20.0)))
        if idx.size > 0:
            lead_keep = int(round(TARGET_SAMPLE_RATE * 0.0025))
            start = max(0, int(idx[0]) - lead_keep)
            if start > 0:
                stereo = stereo[start:]

    # Micro onset delay so percussive Hyoshigi click lands cleanly before vocal onset.
    if spec.vocal_onset_delay_ms > 0.0:
        delay_frames = int(round(TARGET_SAMPLE_RATE * spec.vocal_onset_delay_ms / 1000.0))
        if delay_frames > 0:
            pad = np.zeros((delay_frames, TARGET_CHANNELS), dtype=np.float32)
            stereo = np.concatenate([pad, stereo], axis=0)

    # Apply procedural sonic signature according to category.
    stereo = apply_sonic_signature(stereo, spec.layer, TARGET_SAMPLE_RATE, clip_seed(spec.clip_id))
    stereo = finalize_stereo_clip(stereo, TARGET_SAMPLE_RATE, spec.max_dur)

    sf.write(out_path, stereo, TARGET_SAMPLE_RATE, subtype="PCM_16")
    # Re-read quantized PCM16 to report exact final metrics.
    final_data, final_sr = sf.read(out_path, dtype="float32", always_2d=True)
    peak = float(np.max(np.abs(final_data)))
    peak_dbfs = 20.0 * np.log10(max(peak, 1e-9))
    lead_ms = measure_leading_silence_ms(final_data, final_sr)
    dur_s = final_data.shape[0] / final_sr
    return out_path, dur_s, lead_ms, peak_dbfs, extra_tempo


def build_audition_wav(out_dir: Path, audition_path: Path) -> float:
    """Assemble `out/preview/kuro_voice_audition.wav` with 0.55 s gaps between items."""
    audition_path.parent.mkdir(parents=True, exist_ok=True)
    gap = np.zeros((int(round(TARGET_SAMPLE_RATE * AUDITION_GAP_SECONDS)), TARGET_CHANNELS), dtype=np.int16)
    round_gap = np.zeros((int(round(TARGET_SAMPLE_RATE * SEQ_ROUND_GAP_SECONDS)), TARGET_CHANNELS), dtype=np.int16)
    intro_gap = np.zeros((int(round(TARGET_SAMPLE_RATE * SEQ_INTRO_GAP_SECONDS)), TARGET_CHANNELS), dtype=np.int16)

    def read_pcm16(stem: str) -> np.ndarray:
        p = out_dir / f"{stem}.wav"
        data, sr = sf.read(p, dtype="int16", always_2d=True)
        if sr != TARGET_SAMPLE_RATE or data.shape[1] != TARGET_CHANNELS:
            raise RuntimeError(f"Unexpected format in {p.name}: sr={sr}, ch={data.shape[1]}")
        return data

    weapons = [
        "demon_katana",
        "dragon_slayer",
        "colosseum_gladius",
        "executioner_axe",
        "primal_spear",
        "aegis_shield",
        "titan_bow",
        "arcane_wand",
    ]

    sample_seq = np.concatenate(
        [
            read_pcm16("qf"),
            round_gap,
            read_pcm16("demon_katana"),
            intro_gap,
            read_pcm16("versus"),
            intro_gap,
            read_pcm16("aegis_shield"),
        ],
        axis=0,
    )

    items: list[np.ndarray] = []
    # Duel Action
    for stem in ["fight", "hajime", "ko", "ko_clutch"]:
        items.append(read_pcm16(stem))
    # Tournament Rounds
    for stem in ["qf", "sf", "final", "champion"]:
        items.append(read_pcm16(stem))
    # Sample joined Tournament Intro sequence
    items.append(sample_seq)
    # All 8 Orb Names
    for stem in weapons:
        items.append(read_pcm16(stem))
    # All 8 Full-Phrase Winner Callouts
    for stem in weapons:
        items.append(read_pcm16(f"{stem}_wins"))

    segments: list[np.ndarray] = []
    for idx, seg in enumerate(items):
        segments.append(seg)
        if idx < len(items) - 1:
            segments.append(gap)

    combined = np.concatenate(segments, axis=0)
    sf.write(audition_path, combined, TARGET_SAMPLE_RATE, subtype="PCM_16")
    return combined.shape[0] / TARGET_SAMPLE_RATE


def build_raid_audition_wav(out_dir: Path, audition_path: Path) -> float:
    """Assemble `out/preview/phase6e/kuro_raid_voice_audition.wav` for all 18 Boss Raid clips."""
    audition_path.parent.mkdir(parents=True, exist_ok=True)
    gap = np.zeros((int(round(TARGET_SAMPLE_RATE * AUDITION_GAP_SECONDS)), TARGET_CHANNELS), dtype=np.int16)

    raid_ids = [c.clip_id for c in CLIPS if c.category == "raid"]
    segments: list[np.ndarray] = []
    for idx, stem in enumerate(raid_ids):
        p = out_dir / f"{stem}.wav"
        data, sr = sf.read(p, dtype="int16", always_2d=True)
        if sr != TARGET_SAMPLE_RATE or data.shape[1] != TARGET_CHANNELS:
            raise RuntimeError(f"Unexpected format in {p.name}: sr={sr}, ch={data.shape[1]}")
        segments.append(data)
        if idx < len(raid_ids) - 1:
            segments.append(gap)

    combined = np.concatenate(segments, axis=0)
    sf.write(audition_path, combined, TARGET_SAMPLE_RATE, subtype="PCM_16")
    return combined.shape[0] / TARGET_SAMPLE_RATE


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Kuro-Neko Kokoro voice bank WAVs.")
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="CLIP_ID",
        help="Regenerate only the specified clip ID(s) without touching other WAV files.",
    )
    parser.add_argument(
        "--only-raid",
        action="store_true",
        help="Generate only the 18 Boss Raid clips without touching any existing non-raid WAV files.",
    )
    parser.add_argument(
        "--overwrite-existing",
        action="store_true",
        help="Allow overwriting existing non-raid WAV files when running without --only/--only-raid.",
    )
    args = parser.parse_args()

    known_ids = {c.clip_id for c in CLIPS}
    raid_ids = {c.clip_id for c in CLIPS if c.category == "raid"}
    selected_ids: set[str] | None = None
    if args.only and args.only_raid:
        print("ERROR: cannot combine --only with --only-raid", file=sys.stderr)
        return 2
    if args.only:
        unknown = [cid for cid in args.only if cid not in known_ids]
        if unknown:
            print(f"ERROR: unknown clip ID(s): {', '.join(unknown)}", file=sys.stderr)
            return 2
        selected_ids = set(args.only)
    elif args.only_raid:
        selected_ids = set(raid_ids)

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        print("ERROR: ffmpeg not found on PATH.", file=sys.stderr)
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(GLOBAL_SEED)
    np.random.seed(GLOBAL_SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Initializing Kokoro KPipeline (lang_code='a', device={device}, seed={GLOBAL_SEED})...")
    pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")

    print("Loading & blending voicepacks:")
    print("  EN       : 0.60 * am_fenrir + 0.40 * jm_kumo")
    print("  EN_CRISP : 0.85 * am_fenrir + 0.15 * jm_kumo (fight, aegis_shield, aegis_shield_wins)")
    print("  JP       : 0.85 * jm_kumo   + 0.15 * am_fenrir (hajime -> raw phonemes 'haʥime!')")
    am_fenrir = pipeline.load_voice("am_fenrir")
    jm_kumo = pipeline.load_voice("jm_kumo")
    en_voice = 0.60 * am_fenrir + 0.40 * jm_kumo
    en_crisp_voice = 0.85 * am_fenrir + 0.15 * jm_kumo
    jp_voice = 0.85 * jm_kumo + 0.15 * am_fenrir

    rows: list[tuple[str, float, float, float, float, float, float, str]] = []
    metrics_by_id: dict[str, tuple[float, float, float, float]] = {}

    with tempfile.TemporaryDirectory(prefix="kuro_tts_") as tmp_str:
        tmp_dir = Path(tmp_str)
        for idx, spec in enumerate(CLIPS, start=1):
            out_path = OUTPUT_DIR / f"{spec.clip_id}.wav"
            explicitly_selected = selected_ids is not None and (
                spec.clip_id in selected_ids
                or (spec.alias_of is not None and spec.alias_of in selected_ids)
            )
            if selected_ids is not None:
                should_build = explicitly_selected
            else:
                # Safe default: never overwrite existing non-raid WAV files unless --overwrite-existing is passed.
                should_build = args.overwrite_existing or spec.category == "raid" or not out_path.is_file()

            if not should_build:
                if not out_path.is_file():
                    raise RuntimeError(f"Missing existing clip {out_path} while preserving existing bank")
                existing, existing_sr = sf.read(out_path, dtype="float32", always_2d=True)
                peak = float(np.max(np.abs(existing)))
                dur_s = existing.shape[0] / existing_sr
                lead_ms = measure_leading_silence_ms(existing, existing_sr)
                peak_dbfs = 20.0 * np.log10(max(peak, 1e-9))
                metrics_by_id[spec.clip_id] = (dur_s, lead_ms, peak_dbfs, 1.0)
                continue

            if spec.alias_of is not None:
                src = OUTPUT_DIR / f"{spec.alias_of}.wav"
                shutil.copy2(src, out_path)
                dur_s, lead_ms, peak_dbfs, tempo = metrics_by_id[spec.alias_of]
                print(f"[{idx:02d}/{len(CLIPS)}] Alias  {spec.clip_id}.wav <- {spec.alias_of}.wav")
            else:
                print(f"[{idx:02d}/{len(CLIPS)}] Synth  {spec.clip_id}.wav -> {spec.text!r} ({spec.layer}, {spec.voice_kind})")
                _p, dur_s, lead_ms, peak_dbfs, tempo = build_clip(
                    ffmpeg_bin, pipeline, en_voice, en_crisp_voice, jp_voice, spec, tmp_dir
                )
                metrics_by_id[spec.clip_id] = (dur_s, lead_ms, peak_dbfs, tempo)

            final_data, _ = sf.read(out_path, dtype="float32", always_2d=True)
            rms = float(np.sqrt(np.mean(final_data * final_data)))
            rms_dbfs = 20.0 * np.log10(max(rms, 1e-9))
            rows.append((f"{spec.clip_id}.wav", dur_s, spec.max_dur, lead_ms, rms_dbfs, peak_dbfs, tempo, spec.layer))
            if dur_s > spec.max_dur + 1e-3:
                raise RuntimeError(f"{spec.clip_id}.wav duration {dur_s:.3f}s exceeds cap {spec.max_dur:.3f}s")
            if lead_ms >= 10.0:
                raise RuntimeError(f"{spec.clip_id}.wav leading silence {lead_ms:.2f}ms >= 10.0ms")
            if not (-1.20 <= peak_dbfs <= -0.80):
                raise RuntimeError(f"{spec.clip_id}.wav peak {peak_dbfs:.2f} dBFS outside -1.0 dBFS target")

    print("\n=== KURO-NEKO VOICE BANK VERIFICATION (48000 Hz, 2ch Stereo, PCM_16) ===")
    print(f"{'FILE':<28} | {'DUR(s)':>6} | {'CAP(s)':>6} | {'LEAD(ms)':>8} | {'RMS(dBFS)':>9} | {'PEAK(dBFS)':>10} | {'TEMPO':>5} | {'LAYER'}")
    print("-" * 110)
    for fname, dur_s, cap_s, lead_ms, rms_dbfs, peak_dbfs, tempo, layer in rows:
        print(f"{fname:<28} | {dur_s:6.3f} | {cap_s:6.2f} | {lead_ms:8.2f} | {rms_dbfs:9.2f} | {peak_dbfs:10.2f} | {tempo:5.2f} | {layer}")

    # Verify worst-case clutch KO + full-phrase winner callout fits inside --post-ko-secs 2.0.
    ko_clutch_dur = metrics_by_id["ko_clutch"][0]
    wins_candidates = [c.clip_id for c in CLIPS if c.clip_id.endswith("_wins") or c.clip_id == "raiders_win"]
    worst_wins_id = max(wins_candidates, key=lambda cid: metrics_by_id[cid][0])
    worst_wins_dur = metrics_by_id[worst_wins_id][0]
    combo_dur = ko_clutch_dur + 0.050 + worst_wins_dur
    print(f"\nWorst-case clutch combo: ko_clutch ({ko_clutch_dur:.3f}s) + 0.050s + {worst_wins_id} ({worst_wins_dur:.3f}s) = {combo_dur:.3f}s (budget <= 2.000s)")
    if combo_dur > 2.0:
        raise RuntimeError(f"Clutch combo {combo_dur:.3f}s exceeds 2.000s post-KO window!")

    if args.only_raid:
        aud_dur = build_raid_audition_wav(OUTPUT_DIR, RAID_AUDITION_PATH)
        aud_info = sf.info(RAID_AUDITION_PATH)
        print(
            f"Built Raid audition WAV: {RAID_AUDITION_PATH} ({aud_info.samplerate} Hz, {aud_info.channels} ch, "
            f"{aud_info.subtype}, {aud_dur:.2f}s, {RAID_AUDITION_PATH.stat().st_size} bytes)"
        )
    else:
        aud_dur = build_audition_wav(OUTPUT_DIR, AUDITION_PATH)
        aud_info = sf.info(AUDITION_PATH)
        print(
            f"Built audition WAV: {AUDITION_PATH} ({aud_info.samplerate} Hz, {aud_info.channels} ch, "
            f"{aud_info.subtype}, {aud_dur:.2f}s, {AUDITION_PATH.stat().st_size} bytes)"
        )
    print(f"Total clips generated in {OUTPUT_DIR}: {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
