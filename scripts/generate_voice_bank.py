#!/usr/bin/env python3
"""Generate the Colosseum announcer voice bank using Kokoro TTS + FFmpeg post-processing.

Outputs 16 stereo 48 kHz 16-bit PCM WAV clips plus `_preview_all.wav` in `assets/voice_bank/`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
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
OUTPUT_DIR = REPO_ROOT / "assets" / "voice_bank"

RAW_SAMPLE_RATE = 24_000
TARGET_SAMPLE_RATE = 48_000
TARGET_CHANNELS = 2
VOICE_SPEED = 0.95
PREVIEW_GAP_SECONDS = 0.35

CLIPS: list[tuple[str, str]] = [
    # 8 Weapons
    ("demon_katana", "Demon Katana!"),
    ("primal_spear", "Primal Spear!"),
    ("titan_bow", "Titan Bow!"),
    ("arcane_wand", "Arcane Wand!"),
    ("dragon_slayer", "Dragon Slayer!"),
    ("executioner_axe", "Executioner Axe!"),
    ("colosseum_gladius", "Colosseum Gladius!"),
    ("aegis_shield", "Aegis Shield!"),
    # 8 Events / Tournament stages
    ("versus", "Versus!"),
    ("fight", "Fight!"),
    ("ko", "Knockout!"),
    ("wins", "Wins!"),
    ("quarterfinal", "Quarterfinal!"),
    ("semifinal", "Semifinal!"),
    ("grand_final", "Grand Final!"),
    ("champion", "Season One Champion!"),
]

COLOSSEUM_FILTER_CHAIN = ",".join(
    [
        "silenceremove=start_periods=1:start_threshold=-45dB:stop_periods=-1:stop_threshold=-45dB",
        "asetrate=24000*0.92,aresample=48000,atempo=1.087",
        "highpass=f=75",
        "equalizer=f=130:t=q:w=1.2:g=3.5",
        "equalizer=f=3800:t=q:w=1.5:g=3.0",
        "acompressor=threshold=-16dB:ratio=4:attack=5:release=60:makeup=3",
        "aecho=0.85:0.65:35|70:0.22|0.10",
        "alimiter=limit=0.89",
    ]
)


def synthesize_raw(pipeline: KPipeline, blended_voice: torch.Tensor, text: str) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for _gs, _ps, audio in pipeline(text, voice=blended_voice, speed=VOICE_SPEED):
        if audio is None:
            continue
        if isinstance(audio, torch.Tensor):
            arr = audio.detach().cpu().numpy()
        else:
            arr = np.asarray(audio)
        arr = np.asarray(arr, dtype=np.float32).reshape(-1)
        if arr.size > 0:
            chunks.append(arr)

    if not chunks:
        raise RuntimeError(f"Kokoro returned empty audio for text: {text!r}")

    return np.concatenate(chunks)


def process_with_ffmpeg(ffmpeg_bin: str, tmp_path: Path, out_path: Path) -> None:
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(tmp_path),
        "-af",
        COLOSSEUM_FILTER_CHAIN,
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-ac",
        str(TARGET_CHANNELS),
        "-c:a",
        "pcm_s16le",
        str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg failed for {out_path.name} (exit {result.returncode}):\n{result.stderr}"
        )


def build_preview(clip_paths: list[Path], preview_path: Path) -> None:
    gap_samples = int(round(TARGET_SAMPLE_RATE * PREVIEW_GAP_SECONDS))
    silence = np.zeros((gap_samples, TARGET_CHANNELS), dtype=np.int16)

    segments: list[np.ndarray] = []
    for idx, clip_path in enumerate(clip_paths):
        data, sr = sf.read(clip_path, dtype="int16", always_2d=True)
        if sr != TARGET_SAMPLE_RATE or data.shape[1] != TARGET_CHANNELS:
            raise RuntimeError(
                f"Unexpected format in {clip_path.name}: sr={sr}, channels={data.shape[1]}"
            )
        segments.append(data)
        if idx < len(clip_paths) - 1:
            segments.append(silence)

    combined = np.concatenate(segments, axis=0)
    sf.write(preview_path, combined, TARGET_SAMPLE_RATE, subtype="PCM_16")


def main() -> int:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        print("ERROR: ffmpeg not found on PATH.", file=sys.stderr)
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Initializing Kokoro KPipeline (lang_code='a', device={device})...")
    pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")

    print("Loading & blending voicepacks: 0.6 * am_onyx + 0.4 * bm_george...")
    am_onyx = pipeline.load_voice("am_onyx")
    bm_george = pipeline.load_voice("bm_george")
    blended_voice = 0.6 * am_onyx + 0.4 * bm_george

    generated_paths: list[Path] = []
    for idx, (clip_id, text) in enumerate(CLIPS, start=1):
        tmp_path = OUTPUT_DIR / f"_tmp_{clip_id}.wav"
        out_path = OUTPUT_DIR / f"{clip_id}.wav"

        print(f"[{idx:02d}/{len(CLIPS)}] Generating {clip_id}.wav -> {text!r}")
        raw_audio = synthesize_raw(pipeline, blended_voice, text)
        sf.write(tmp_path, raw_audio, RAW_SAMPLE_RATE, subtype="PCM_16")

        try:
            process_with_ffmpeg(ffmpeg_bin, tmp_path, out_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

        info = sf.info(out_path)
        print(
            f"         -> {out_path.name}: {info.samplerate} Hz, {info.channels} ch, "
            f"{info.subtype}, {info.duration:.2f}s, {out_path.stat().st_size} bytes"
        )
        generated_paths.append(out_path)

    preview_path = OUTPUT_DIR / "_preview_all.wav"
    build_preview(generated_paths, preview_path)
    preview_info = sf.info(preview_path)
    print(
        f"Built {preview_path.name}: {preview_info.samplerate} Hz, {preview_info.channels} ch, "
        f"{preview_info.subtype}, {preview_info.duration:.2f}s, {preview_path.stat().st_size} bytes"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
