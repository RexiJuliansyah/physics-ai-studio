"""Bounded presentation decoding and audiovisual comparisons for schema 1."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from functools import lru_cache
import hashlib
from io import BytesIO
import math
from pathlib import Path
import random
import re
import subprocess
import threading
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.av_lab.comparison_inputs import InvalidInput, Unavailable, safe_path, strict_loads
from scripts.av_lab.wav_io import load_wav_lossless, sha256_file
from scripts.vfx_preview_sheet import png_bytes


MAX_MP4_BYTES = 512 * 1024**2
MAX_WAV_BYTES = 256 * 1024**2
MAX_STREAM_FRAMES = 5400
MAX_REVIEW_FRAMES = 64
MAX_SHEET_PIXELS = 16_000_000
MAX_FRAME_PIXELS = 1920 * 1080
MAX_PROCESS_OUTPUT = 8 * 1024**2
PROCESS_TIMEOUT = 60
REVIEW_SAMPLE_LIMIT = 4_320_000
_SURFACE = "#16191E"
_PANEL = "#1E2229"
_TEXT = "#E6E8EC"
_SCHEDULER_KINDS = {"base", "hold", "pre_shatter_hold", "shatter", "interpolated"}


class MediaContractError(InvalidInput):
    """Readable media has drifted from a declared production contract."""


def _read_capped(pipe, limit=MAX_PROCESS_OUTPUT):
    output = bytearray()
    while block := pipe.read(64 * 1024):
        if len(output) + len(block) > limit:
            raise Unavailable(f"subprocess output exceeds {limit} bytes")
        output.extend(block)
    return bytes(output)


def _run_bounded(command, timeout=PROCESS_TIMEOUT, read_stdout=_read_capped):
    """Drain both pipes while an independent wall clock enforces the deadline."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise InvalidInput("subprocess timeout must be finite and positive")
    try:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise Unavailable(f"required executable unavailable: {command[0]}") from exc

    output = {}
    errors = []

    def stop():
        if process.poll() is None:
            try:
                process.kill()
            except OSError:
                pass

    def drain(key, pipe, read):
        try:
            output[key] = read(pipe)
        except Exception as exc:
            errors.append(exc)
            stop()

    with process:
        threads = [
            threading.Thread(target=drain, args=("stdout", process.stdout, read_stdout)),
            threading.Thread(target=drain, args=("stderr", process.stderr, _read_capped)),
        ]
        for worker in threads:
            worker.start()
        expired = False
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            expired = True
            stop()
            process.wait()
        finally:
            if expired or errors:
                stop()
            for worker in threads:
                worker.join(timeout=5.0)
        if expired:
            raise Unavailable(f"{Path(command[0]).name} decode/probe timed out after {timeout:g}s")
        if errors:
            raise errors[0]
        if any(worker.is_alive() for worker in threads) or "stdout" not in output or "stderr" not in output:
            raise Unavailable(f"{Path(command[0]).name} pipe reader did not terminate cleanly")
        if process.returncode or output["stderr"]:
            message = output["stderr"][-2048:].decode("utf-8", errors="replace").strip()
            raise InvalidInput(f"{Path(command[0]).name} failed to read/decode media: {message}")
    return output["stdout"]


@lru_cache(maxsize=4)
def _decoder_version(timeout):
    return _run_bounded(["ffmpeg", "-version"], timeout).decode("utf-8", errors="replace").splitlines()[0]


def _frames_bounded(width, height, frame_count):
    values = (width, height, frame_count)
    if any(type(value) is not int or value <= 0 for value in values):
        raise MediaContractError("expected positive integer dimensions and frame count")
    if max(width, height) > 1920 or width * height > MAX_FRAME_PIXELS:
        raise Unavailable("video dimensions exceed the decoded frame allocation limit")
    if frame_count > MAX_STREAM_FRAMES:
        raise Unavailable(f"video exceeds the {MAX_STREAM_FRAMES} frame limit")


def _mp4_bounded(path):
    if path.stat().st_size > MAX_MP4_BYTES:
        raise Unavailable(f"media exceeds the {MAX_MP4_BYTES} byte MP4 limit")


def _stream_clock(stream):
    try:
        clock = Fraction(stream["time_base"])
    except (ValueError, KeyError, ZeroDivisionError) as exc:
        raise MediaContractError("missing or invalid stream time base") from exc
    if clock <= 0:
        raise MediaContractError("stream time base must be positive")
    return clock


def _packet_timing(probe, video, audio, expected_frames):
    """Check presentation order without treating H.264 decode order as display order."""
    index = video["index"]
    video_pts = []
    audio_packets = []
    for packet in probe.get("packets", []):
        stream_index = packet.get("stream_index")
        pts = packet.get("pts")
        duration = packet.get("duration")
        if type(pts) is not int or type(duration) is not int or duration <= 0:
            raise MediaContractError("missing or invalid packet presentation timestamps")
        if stream_index == index:
            video_pts.append((pts, duration))
            if len(video_pts) > MAX_STREAM_FRAMES:
                raise Unavailable("packet count exceeds frame limit")
        elif audio and stream_index == audio["index"]:
            audio_packets.append((pts, duration))
        else:
            raise MediaContractError("unexpected packet stream")
    video_clock = _stream_clock(video)
    exact_video_duration = Fraction(expected_frames, 60)
    # MP4 container movie headers use a 1000 Hz timescale; silent streams with
    # expected_frames % 3 == 2 floor N/60 by 1/3 ms in duration_ts while every
    # packet retains exact 60 FPS PTS and duration.
    ms_floored_duration = Fraction((expected_frames * 1000) // 60, 1000)
    header_duration = video.get("duration_ts", -1) * video_clock
    if (len(video_pts) != expected_frames or video.get("start_pts") != 0
            or header_duration not in (exact_video_duration, ms_floored_duration)
            or any(pts * video_clock != Fraction(i, 60) or duration * video_clock != Fraction(1, 60)
                   for i, (pts, duration) in enumerate(sorted(video_pts)))):
        raise MediaContractError("video packet count, duration or exact 60 FPS presentation grid drift")
    video_timing = {
        "packets": len(video_pts),
        "packet_duration_exact_s": float(exact_video_duration),
        "stream_header_duration_ts": video.get("duration_ts"),
        "container_ms_truncation_applied": header_duration != exact_video_duration,
    }
    if not audio:
        return {"video": video_timing, "audio": None}

    clock = _stream_clock(audio)
    nominal = expected_frames * 800
    if audio.get("start_pts") != 0 or audio.get("duration_ts", -1) * clock != Fraction(nominal, 48_000):
        raise MediaContractError("AAC stream has unexplained presentation duration or start")
    if not audio_packets or not -1024 <= audio_packets[0][0] * clock * 48_000 <= 0:
        raise MediaContractError("AAC packet priming exceeds one frame")
    last_pts, last_duration = audio_packets[-1]
    padding = (last_pts + last_duration) * clock * 48_000 - nominal
    if (not 0 <= padding <= 1023
            or any(previous + duration != current
                   for (previous, duration), (current, _) in zip(audio_packets, audio_packets[1:]))):
        raise MediaContractError("AAC packet spacing or tail padding is outside the declared route")
    return {
        "video": video_timing,
        "audio": {"packets": len(audio_packets), "packet_priming_samples": int(-audio_packets[0][0] * clock * 48_000),
                  "packet_padding_samples": int(padding), "nominal_sample_frames": nominal},
    }


def inspect_media(path, *, width, height, expected_frames, audio, timeout=PROCESS_TIMEOUT):
    """Validate local MP4 streams and hash decoded payloads via FFmpeg's framehash muxer."""
    _frames_bounded(width, height, expected_frames)
    _mp4_bounded(path)
    input_args = ["-protocol_whitelist", "file,pipe", "-f", "mov"]
    stream_fields = (
        "index,codec_type,codec_name,profile,width,height,pix_fmt,color_range,color_space,"
        "color_transfer,color_primaries,chroma_location,field_order,sample_aspect_ratio,"
        "r_frame_rate,avg_frame_rate,time_base,start_pts,duration_ts,sample_rate,channels,channel_layout"
    )
    probe = strict_loads(_run_bounded([
        "ffprobe", "-v", "error", *input_args, "-show_entries",
        f"stream={stream_fields}:packet=stream_index,pts,duration", "-of", "json", str(path),
    ], timeout))
    streams = probe.get("streams", [])
    video_streams = [stream for stream in streams if stream["codec_type"] == "video"]
    audio_streams = [stream for stream in streams if stream["codec_type"] == "audio"]
    if len(video_streams) != 1 or len(audio_streams) != int(audio) or len(streams) != 1 + int(audio):
        raise MediaContractError("stream count or stream types differ from declared media contract")
    video = video_streams[0]
    soundtrack = audio_streams[0] if audio else None
    if (video.get("codec_name") != "h264" or video.get("width") != width or video.get("height") != height
            or video.get("r_frame_rate") != "60/1" or video.get("avg_frame_rate") != "60/1"
            or video.get("sample_aspect_ratio") not in ("1:1", None)):
        raise MediaContractError("video codec, aspect, dimensions or frame rate differs from contract")
    if soundtrack and (soundtrack.get("codec_name"), soundtrack.get("sample_rate"),
                       soundtrack.get("channels"), soundtrack.get("channel_layout")) != ("aac", "48000", 2, "stereo"):
        raise MediaContractError("audio codec, rate or stereo channel order differs from contract")
    packet_evidence = _packet_timing(probe, video, soundtrack, expected_frames)

    # The muxer emits only checksums. PCM packetization is fixed without sample padding.
    audio_args = ["-map", "0:a:0", "-c:a", "pcm_f32le", "-af", "asetnsamples=n=1024:p=0"] if audio else ["-an"]
    data = _run_bounded([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror", *input_args,
        "-noautorotate", "-i", str(path), "-map", "0:v:0", *audio_args,
        "-fps_mode", "passthrough", "-c:v", "rawvideo", "-pix_fmt", "rgba", "-threads:v", "1",
        "-f", "framehash", "-hash", "sha256", "-",
    ], timeout)
    video_hashes = []
    audio_hashes = []
    audio_samples = 0
    for line in data.decode("ascii").splitlines():
        if not line or line.startswith("#"):
            continue
        index, _, pts, duration, byte_count, sha, *_ = map(str.strip, line.split(","))
        if not re.fullmatch("[0-9a-f]{64}", sha):
            raise InvalidInput("invalid framehash from decoder")
        if index == "0":
            if int(pts) != len(video_hashes) or int(duration) != 1 or int(byte_count) != width * height * 4:
                raise MediaContractError("decoded video row size or presentation grid drift")
            video_hashes.append(sha)
        elif index == "1" and audio:
            decoded_samples = int(byte_count) // 8
            if int(byte_count) % 8 or decoded_samples <= 0 or decoded_samples != int(duration) or int(pts) != audio_samples:
                raise MediaContractError("decoded audio sample count or presentation grid drift")
            audio_samples += decoded_samples
            audio_hashes.append(sha)
        else:
            raise InvalidInput("unexpected decoded stream")
    if len(video_hashes) != expected_frames:
        raise MediaContractError(f"decoded {len(video_hashes)} frames, expected {expected_frames}")
    if audio and not 0 <= audio_samples - expected_frames * 800 <= 1023:
        raise MediaContractError("decoded audio length differs from presentation after AAC padding")
    signature_fields = (
        "codec_name", "profile", "width", "height", "pix_fmt", "color_range", "color_space", "color_transfer",
        "color_primaries", "chroma_location", "field_order", "sample_aspect_ratio", "time_base",
    )
    return {
        "stage": "decoded_mp4",
        "decoder": _decoder_version(timeout),
        "stream_signature": {
            "video": {field: video.get(field) for field in signature_fields},
            "audio": ({field: soundtrack.get(field) for field in
                       ("codec_name", "profile", "sample_rate", "channels", "channel_layout", "time_base")}
                      if soundtrack else None),
        },
        "conversion": {"video": "FFmpeg RGBA8, no autorotation, unspecified source tags recorded",
                       "audio": "FFmpeg interleaved little-endian float32, source stereo order, no padding or resample"
                                if soundtrack else None},
        "frames": len(video_hashes),
        "audio_sample_frames": audio_samples if audio else None,
        "video_sha256": hashlib.sha256("".join(video_hashes).encode("ascii")).hexdigest(),
        "audio_sha256": hashlib.sha256("".join(audio_hashes).encode("ascii")).hexdigest() if audio else None,
        "video_timing": packet_evidence["video"],
        "audio_timing": packet_evidence["audio"],
        "capture_pts_validated": True,
        "decoded_video_frame_sha256": video_hashes,
    }


def inspect_aggregate_mp4(
    path,
    *,
    expected_width=1920,
    expected_height=1080,
    expected_duration_secs=None,
    duration_tolerance_secs=0.25,
    timeout=PROCESS_TIMEOUT,
):
    """Validate and fully decode a concatenated or segment aggregate MP4 without single-capture PCM rules."""
    _mp4_bounded(path)
    input_args = ["-protocol_whitelist", "file,pipe", "-f", "mov"]
    stream_fields = (
        "index,codec_type,codec_name,width,height,pix_fmt,sample_aspect_ratio,"
        "r_frame_rate,avg_frame_rate,sample_rate,channels,channel_layout,duration"
    )
    probe = strict_loads(_run_bounded([
        "ffprobe", "-v", "error", *input_args, "-show_entries",
        f"stream={stream_fields}:format=duration", "-of", "json", str(path),
    ], timeout))
    streams = probe.get("streams", [])
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if len(video_streams) != 1 or len(audio_streams) != 1 or len(streams) != 2:
        raise MediaContractError("aggregate MP4 must contain exactly one video and one audio stream")
    video, audio = video_streams[0], audio_streams[0]
    if (
        video.get("codec_name") != "h264"
        or video.get("width") != expected_width
        or video.get("height") != expected_height
        or video.get("pix_fmt") != "yuv420p"
        or video.get("r_frame_rate") != "60/1"
        or video.get("avg_frame_rate") != "60/1"
        or video.get("sample_aspect_ratio") not in ("1:1", None)
    ):
        raise MediaContractError("aggregate video codec, dimensions, pix_fmt, aspect, or 60 FPS contract violated")
    if (
        audio.get("codec_name"),
        audio.get("sample_rate"),
        audio.get("channels"),
        audio.get("channel_layout"),
    ) != ("aac", "48000", 2, "stereo"):
        raise MediaContractError("aggregate audio codec, 48 kHz rate, or stereo layout contract violated")
    try:
        v_dur = float(video.get("duration") or (probe.get("format") or {}).get("duration"))
        a_dur = float(audio.get("duration") or (probe.get("format") or {}).get("duration"))
    except (TypeError, ValueError) as exc:
        raise MediaContractError("aggregate MP4 lacks parseable stream durations") from exc
    if not (math.isfinite(v_dur) and v_dur > 0 and math.isfinite(a_dur) and a_dur > 0):
        raise MediaContractError("aggregate MP4 durations must be finite and positive")
    if abs(a_dur - v_dur) > duration_tolerance_secs:
        raise MediaContractError(
            f"aggregate MP4 audio duration {a_dur:.4f}s drifts beyond {duration_tolerance_secs}s of video duration {v_dur:.4f}s"
        )
    if expected_duration_secs is not None:
        if (
            not isinstance(expected_duration_secs, (int, float))
            or isinstance(expected_duration_secs, bool)
            or not math.isfinite(expected_duration_secs)
            or expected_duration_secs <= 0
        ):
            raise MediaContractError("expected_duration_secs must be a finite positive number")
        if abs(v_dur - expected_duration_secs) > duration_tolerance_secs:
            raise MediaContractError(
                f"aggregate MP4 video duration {v_dur:.4f}s drifts beyond {duration_tolerance_secs}s of expected {expected_duration_secs:.4f}s"
            )
    # Complete bitstream decode to EOF via null muxer with -xerror.
    _run_bounded([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror",
        *input_args, "-noautorotate", "-i", str(path),
        "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-",
    ], timeout)
    return {
        "width": expected_width,
        "height": expected_height,
        "pix_fmt": "yuv420p",
        "video_duration_secs": v_dur,
        "audio_duration_secs": a_dur,
        "full_decode_ok": True,
    }


def compare_pixel_stages(left_stage, right_stage, left, right):
    """Compare pixel buffers only when both sides share identical stage provenance."""
    raw_stages = {"raw_rgba", "production_encoder_input"}
    decoded_stages = {"decoded_h264", "decoded_mp4"}
    if left_stage != right_stage:
        if ({left_stage, right_stage} <= (raw_stages | decoded_stages)
                and (left_stage in raw_stages) != (right_stage in raw_stages)):
            return {
                "status": "INCOMPARABLE",
                "reason": "raw_vs_decoded_pixel_provenance_incompatible",
                "baseline_stage": left_stage,
                "candidate_stage": right_stage,
            }
        return {
            "status": "INCOMPARABLE",
            "reason": f"pixel_stage_mismatch:{left_stage}_vs_{right_stage}",
            "baseline_stage": left_stage,
            "candidate_stage": right_stage,
        }
    delta = pixel_delta(left, right)
    return {
        "status": "PASS",
        "reason": None,
        "baseline_stage": left_stage,
        "candidate_stage": right_stage,
        "exact_equal": delta["changed_pixels"] == 0,
        **delta,
    }


def pixel_delta(left, right):
    """Compare packed RGBA bytes without unsigned subtraction wrapping."""
    if len(left) != len(right) or not left or len(left) % 4:
        raise InvalidInput("RGBA pixel delta requires equal nonempty packed RGBA8 payloads")
    before = np.frombuffer(left, dtype=np.uint8).reshape(-1, 4)
    after = np.frombuffer(right, dtype=np.uint8).reshape(-1, 4)
    absolute = np.abs(before.astype(np.int16) - after)
    changed = int(np.count_nonzero(np.any(absolute != 0, axis=1)))
    return {
        "changed_pixels": changed,
        "total_pixels": len(before),
        "changed_pixel_fraction": changed / len(before),
        "mae_rgba": float(absolute.mean()),
        "rmse_rgba": math.sqrt(float(np.square(absolute, dtype=np.int32).mean())),
    }


def w6_power_ratio(doc):
    """Use the analyzer's full non-DC Parseval bands; report why no ratio exists."""
    spectral = doc.get("spectral") or {}
    parseval = spectral.get("parseval") or {}
    if (type(parseval.get("total_rfft_bins")) is not int or parseval["total_rfft_bins"] <= 1
            or parseval.get("bins_counted") != parseval["total_rfft_bins"]):
        return {"value_db": None, "reason": "parseval_partition_unavailable"}
    bands = {band["id"]: band for band in spectral.get("bands", [])}
    required = {"bass_60_250hz": (60, 250),
                "mid_500_2000hz": (500, 2000), "upper_mid_2000_4000hz": (2000, 4000)}
    powers = []
    for name, boundaries in required.items():
        band = bands.get(name) or {}
        power = band.get("mean_square_power")
        if ((band.get("effective_low_hz"), band.get("effective_high_hz")) != boundaries
                or band.get("status") != "valid" or band.get("resolution_limited") is not False
                or not band.get("bin_count") or type(power) not in (float, int)
                or not math.isfinite(power) or power < 0):
            return {"value_db": None, "reason": f"invalid_or_unavailable_band:{name}"}
        powers.append(power)
    low, lower, higher = powers
    upper = lower + higher
    if not math.isfinite(upper):
        return {"value_db": None, "reason": "non_finite_aggregated_band_power"}
    if low == 0 or upper == 0:
        return {"value_db": None, "reason": ("both_zero" if low == upper else
                                            "zero_numerator" if low == 0 else "zero_denominator")}
    return {"value_db": 10 * (math.log10(low) - math.log10(upper)), "reason": None,
            "energy_60_250": low, "energy_500_4000": upper}


def _timeline(side):
    return {row["output_frame"]: row for row in side["presentation"] if row.get("kind") in _SCHEDULER_KINDS}


def _production_view(side):
    active = side["manifest"]
    output = active["output"]
    count = active["result"]["output_frames"]
    return {
        "path": side["video"], "frames": side["raw_frames"], "width": output["width"], "height": output["height"],
        "frame_range": [0, count - 1], "audio": active["result"]["final_export_audio_enabled"],
        "aspect": active["export_settings"].get("aspect"),
        "camera": (active["export_settings"].get("theme"), active["export_settings"].get("camera_profile")),
        "stage": "production_encoder_input", "renderer": {**active.get("renderer", {}), **side["provenance"]},
        "manifest": active,
    }


def _preview_view(package, view_type):
    view = package["views"].get(view_type)
    if view is None:
        return None
    record = view["manifest"]
    doc = package["manifest"]
    return {
        "path": view["path"], "frames": view["frames"], "width": record["width"], "height": record["height"],
        "frame_range": record["frame_range_global"], "audio": False, "aspect": record["aspect"],
        "camera": (doc.get("theme"), doc["layers"].get("camera_profile")),
        "stage": f"preview_{view_type}:{record.get('view', 'match')}",
        "renderer": {**doc.get("current_renderer", {}), **package.get("provenance", {})},
        "manifest": doc,
    }


def _sync_views(side):
    for alias, package in side["sfx"].items():
        manifest = package["manifest"]
        for record in manifest.get("sync_videos", []):
            entry = manifest["source_vfx_preview"]
            source = next((p for p in side["vfx"].values() if p["manifest_sha256"] == entry["manifest_sha256"]), None)
            if source is None:
                raise InvalidInput("synchronized audio lacks its verified VFX preview source")
            for key, view in source["views"].items():
                if view["manifest"].get("sha256") == record["source_vfx_sha256"]:
                    derived = _preview_view(source, key)
                    relative = record["path"]
                    yield f"{alias}:{relative}", {
                        **derived, "path": safe_path(package["root"], relative), "frames": {},
                        "audio": True, "stage": f"diagnostic_sync:{key}",
                    }
                    break
            else:
                raise InvalidInput("synchronized audio does not identify a verified preview video")


def _make_video_plan(side, view):
    from scripts.vfx_preview_sheet import CONTEXT_EVENT_KINDS, motion_strip_plan, phase_anchors

    start, end = view["frame_range"]
    schedule = _timeline(side)
    manifest = view["manifest"]
    selection = manifest.get("selection")
    if selection is None:
        event = next((row for row in side["events"] if row["event"].get("kind") == "ultimate_activated"), None)
        if event is not None:
            selection = {
                "runner_id": event["event"]["runner_id"], "activation_ordinal": event.get("activation_ordinal"),
            }
    phase_by_index = {}
    if selection:
        for row in side["simulation"]:
            for entry in row.get("signature_effects", []):
                effect = entry["effect"]
                if (effect["runner_id"], entry.get("activation_ordinal")) == (
                        selection["runner_id"], selection["activation_ordinal"]):
                    phase_by_index[row["source_index"]] = effect
    context = {row["source_index"] for row in side["events"] if row["event"]["kind"] in CONTEXT_EVENT_KINDS}
    metadata = {}
    for frame in range(start, end + 1):
        if frame not in schedule:
            continue
        row = schedule[frame]
        source = row.get("source_index")
        effect = phase_by_index.get(source, {})
        metadata[frame] = {
            "presentation_kind": row["kind"], "phase": effect.get("phase"),
            "step_index": effect.get("step_index"), "empowered": effect.get("empowered"),
            "context_events": source in context,
        }
    effects = [frame for frame, record in metadata.items() if record["phase"] is not None]
    coverage = dict(manifest.get("coverage", {}))
    coverage.update({
        "first_global_frame": start, "last_global_frame": end,
        "first_visible_effect_frame": effects[0] if effects else None,
        "effect_last_frame": effects[-1] if effects else None,
        "activation_frame": coverage.get("activation_frame", effects[0] if effects else None),
    })
    plan = {"coverage": coverage}
    anchors, release, impact, preroll = phase_anchors(plan, metadata)
    motion, reason, center = motion_strip_plan(plan, release, impact)
    return {"anchors": anchors, "motion_frames": motion, "motion_reason": reason, "motion_center": center,
            "pre_activation_available": preroll}


def _fit(image, width):
    height = max(1, round(image.height * width / image.width))
    return image if image.size == (width, height) else image.resize((width, height), Image.Resampling.LANCZOS)


def _read_raw(path, width, height):
    expected = width * height * 4
    if path.stat().st_size != expected:
        raise InvalidInput(f"packed RGBA length for {path.name} disagrees with width and height")
    return path.read_bytes()


def _extract_frames(view, selected, native, timeout):
    if not selected:
        return {}
    if len(selected) > MAX_REVIEW_FRAMES:
        raise Unavailable(f"image extraction exceeds {MAX_REVIEW_FRAMES} frames")
    first = view["frame_range"][0]
    width, height = view["width"], view["height"]
    expression = "+".join(f"eq(n\\,{frame - first})" for frame in selected)

    def read_frames(pipe):
        images = {}
        for frame in selected:
            raw = pipe.read(width * height * 4)
            if len(raw) != width * height * 4:
                break
            image = Image.frombytes("RGBA", (width, height), raw)
            images[frame] = image if frame == native else _fit(image, 420)
        if pipe.read(1):
            raise Unavailable("decoder exceeded planned image extraction")
        return images

    images = _run_bounded([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror",
        "-protocol_whitelist", "file,pipe", "-f", "mov", "-noautorotate", "-i", str(view["path"]),
        "-map", "0:v:0", "-an", "-vf", "select=" + expression, "-fps_mode", "passthrough",
        "-frames:v", str(len(selected)), "-c:v", "rawvideo", "-pix_fmt", "rgba", "-threads:v", "1", "-f", "rawvideo", "-",
    ], timeout, read_frames)
    if len(images) != len(selected):
        raise MediaContractError("decoded image extraction missed planned global frames")
    return images


def _comparison_sheet(before, after, frames, provenance, width, grayscale=False):
    tile_height = max(1, round(before[frames[0]].height * width / before[frames[0]].width))
    # Review preserves the whole frame with invariant tile size for each pair.
    padding, label_height = 12, 27
    size = (2 * width + 3 * padding, len(frames) * (tile_height + label_height + padding) + 36)
    if size[0] * size[1] > MAX_SHEET_PIXELS:
        raise Unavailable(f"review sheet allocation exceeds {MAX_SHEET_PIXELS} pixels")
    sheet = Image.new("RGB", size, _SURFACE)
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=14)
    draw.text((padding, padding), "BASELINE", fill=_TEXT, font=font)
    draw.text((2 * padding + width, padding), "CANDIDATE", fill=_TEXT, font=font)
    for row, frame in enumerate(frames):
        y = 36 + row * (tile_height + label_height + padding)
        for column, images in enumerate((before, after)):
            x = padding + column * (padding + width)
            image = _fit(images[frame], width)
            image = image.convert("L" if grayscale else "RGB")
            sheet.paste(image, (x, y))
            draw.rectangle((x, y + tile_height, x + width - 1, y + tile_height + label_height - 1), fill=_PANEL)
            draw.text((x + 6, y + tile_height + 5), f"f{frame}  {provenance[frame]}", fill=_TEXT, font=font)
    return png_bytes(sheet)


def _render_sheets(a, b, plan, prefix, timeout, publish, grayscale):
    anchors = plan["anchors"]
    motion = plan["motion_frames"]
    native = plan["motion_center"]
    selected = sorted(set(anchors + motion + [native]))
    both_raw = set(a["frames"]) & set(b["frames"])
    decoded = [frame for frame in selected if frame not in both_raw]
    images = []
    for view in (a, b):
        current = _extract_frames(view, decoded, native, timeout)
        for frame in set(selected) & both_raw:
            image = Image.frombytes("RGBA", (view["width"], view["height"]),
                                    _read_raw(view["frames"][frame], view["width"], view["height"]))
            current[frame] = image if frame == native else _fit(image, 420)
        images.append(current)

    source = {frame: "raw RGBA8" if frame in both_raw else "decoded H.264 to RGBA8" for frame in selected}
    name = f"{prefix}/" if prefix else ""
    artifacts = []
    layouts = [
        ("comparison-sheet.png", [native], a["width"]),
        ("comparison-sheet-mobile-360.png", anchors, 360),
        ("comparison-sheet-mobile-420.png", anchors, 420),
        ("motion-comparison.png", motion, 360),
    ]
    for filename, frames, width in layouts:
        artifacts.append(publish(name + filename, _comparison_sheet(*images, frames, source, width)))
    if grayscale:
        artifacts.append(publish(name + "comparison-sheet-grayscale.png",
                                 _comparison_sheet(*images, anchors, source, 360, True)))
    return {"artifacts": artifacts, "frame_stages": [{"frame": frame, "stage": source[frame]} for frame in selected]}


def _render_provenance_status(left, right):
    if left["path"] == right["path"]:
        return "PASS", None
    a, b = left["renderer"], right["renderer"]
    needed = ("adapter", "backend", "driver", "build_profile")
    mismatched = [key for key in needed if a.get(key) and b.get(key) and a[key] != b[key]]
    if mismatched:
        return "INCOMPARABLE", "render provenance differs: " + ", ".join(mismatched)
    missing = [key for key in needed if not a.get(key) or not b.get(key)]
    if missing:
        return "NOT_EVALUATED", "missing render provenance: " + ", ".join(missing)
    return "PASS", None


def _eligible_renderers(left, right):
    return _render_provenance_status(left, right)[0] == "PASS"


def _evaluate_protected_masks(masks_spec, base, raw_left, raw_right, width, height, aligned, exact_render):
    if not masks_spec:
        return {"status": "NOT_EVALUATED", "reason": "verified frame-aligned mask evidence not supplied"}, None
    if not aligned or not exact_render:
        return {"status": "INCOMPARABLE" if not aligned else "NOT_EVALUATED",
                "reason": "raw pixel alignment or render provenance ineligible for protected-region check"}, None
    if not isinstance(masks_spec, list):
        raise InvalidInput("protected_region_masks must be a list")
    from scripts.av_lab.comparison_inputs import checked_sha256, digest_value, local_path

    evaluated = []
    any_changed = False
    for entry in masks_spec:
        if not isinstance(entry, dict):
            raise InvalidInput("protected mask entry must be an object")
        mask_path = local_path(entry.get("path"), base)
        expected_hash = digest_value(entry.get("sha256"), "protected mask sha256")
        if checked_sha256(mask_path) != expected_hash:
            raise InvalidInput(f"protected mask SHA-256 mismatch: {mask_path}")
        if (entry.get("width"), entry.get("height")) != (width, height):
            raise InvalidInput("protected mask dimensions do not match video geometry")
        frames = entry.get("frames")
        if not isinstance(frames, list) or not frames or any(type(f) is not int or f < 0 for f in frames):
            raise InvalidInput("protected mask requires explicit non-negative frame alignment list")
        with Image.open(mask_path) as mask_img:
            if mask_img.size != (width, height):
                raise InvalidInput("protected mask image dimensions differ from declared geometry")
            mask_arr = np.asarray(mask_img.convert("L"), dtype=np.uint8) > 0
        mask_pixels = int(np.count_nonzero(mask_arr))
        if mask_pixels == 0:
            raise InvalidInput("protected mask selects zero pixels")
        missing = [frame for frame in frames if frame not in raw_left or frame not in raw_right]
        if missing:
            return {
                "status": "NOT_EVALUATED",
                "reason": f"protected mask frames absent from paired raw samples: {missing}",
                "source": entry.get("source"),
                "mask_sha256": expected_hash,
            }, None
        for frame in frames:
            before = np.frombuffer(_read_raw(raw_left[frame], width, height), dtype=np.uint8).reshape(height, width, 4)
            after = (before if raw_left[frame] == raw_right[frame]
                     else np.frombuffer(_read_raw(raw_right[frame], width, height), dtype=np.uint8).reshape(height, width, 4))
            diff = np.any(before[mask_arr] != after[mask_arr], axis=1)
            changed = int(np.count_nonzero(diff))
            any_changed |= changed > 0
            evaluated.append({
                "frame": frame, "source": entry.get("source"), "mask_sha256": expected_hash,
                "masked_pixels": mask_pixels, "changed_pixels": changed,
            })
    return {
        "status": "FAIL" if any_changed else "PASS",
        "reason": "protected region changed under verified mask" if any_changed else None,
        "frames": evaluated,
    }, not any_changed


def _range_keys(schedule, window):
    start, end = window
    return [schedule.get(frame) for frame in range(start, end + 1)]


def compare_visual(a, b, policy, publish=None, *, base=None):
    """Validate each media stream and compare only corresponding global frame stages."""
    timeout = policy.get("limits", {}).get("timeout_seconds", policy.get("timeout_seconds", PROCESS_TIMEOUT))
    render = bool(publish and policy.get("render_visuals"))
    schedule_left, schedule_right = _timeline(a), _timeline(b)
    media_cache = {}

    def inspect(view):
        start, end = view["frame_range"]
        args = (view["path"], view["width"], view["height"], end + 1 - start, view["audio"])
        if args not in media_cache:
            try:
                path, width, height, count, audio = args
                media_cache[args] = inspect_media(path, width=width, height=height, expected_frames=count,
                                                 audio=audio, timeout=timeout)
            except MediaContractError as exc:
                media_cache[args] = {"contract_error": str(exc)}
        return media_cache[args]

    def compare_views(left, right, prefix=None, required=None, masks=None):
        statuses = [inspect(view) if view else None for view in (left, right)]
        evidence = [{k: v for k, v in status.items() if k != "decoded_video_frame_sha256"} if status else None
                    for status in statuses]
        camera_same = bool(left and right and all(left[key] == right[key] for key in
                                                  ("width", "height", "aspect", "camera", "frame_range", "stage")))
        if camera_same and left["stage"].startswith("preview_"):
            camera_same = all(left["manifest"].get(key) == right["manifest"].get(key) for key in ("layers", "selection"))
        timeline = _range_keys(schedule_left, left["frame_range"]) if left else []
        aligned = bool(camera_same and timeline and all(timeline)
                       and timeline == _range_keys(schedule_right, right["frame_range"]))
        media_error = any(status and "contract_error" in status for status in statuses)
        verified = bool(all(statuses) and not media_error)
        prov_status, prov_reason = _render_provenance_status(left, right) if (left and right) else ("NOT_EVALUATED", "missing view")
        exact_render = bool(aligned and prov_status == "PASS")
        stream_eligible = bool(verified and aligned and statuses[0]["decoder"] == statuses[1]["decoder"]
                               and statuses[0]["stream_signature"]["video"] == statuses[1]["stream_signature"]["video"])
        compare_count = len(timeline) if stream_eligible else 0
        raw_left = left["frames"] if left else {}
        raw_right = right["frames"] if right else {}
        if required is None:
            required = sorted(set(raw_left) | set(raw_right))
        missing = [frame for frame in required if frame not in raw_left or frame not in raw_right]
        pairs = sorted(set(raw_left) & set(raw_right)) if aligned else []
        raw_rows = []
        for frame in pairs:
            width, height = left["width"], left["height"]
            before = _read_raw(raw_left[frame], width, height)
            after = before if raw_left[frame] == raw_right[frame] else _read_raw(raw_right[frame], width, height)
            row = schedule_left[frame]
            raw_rows.append({"frame": frame, "source_index": row["source_index"], "subframe": row["subframe"],
                             **pixel_delta(before, after)})
        decoded_changes = sum(first != second for first, second in zip(
            statuses[0]["decoded_video_frame_sha256"], statuses[1]["decoded_video_frame_sha256"],
        )) if stream_eligible else None
        audio_eligible = bool(stream_eligible and statuses[0]["audio_sha256"] is not None
                              and statuses[0]["stream_signature"]["audio"] == statuses[1]["stream_signature"]["audio"])
        protected_info, protected_equal = _evaluate_protected_masks(
            masks, base or Path.cwd(), raw_left, raw_right,
            left["width"] if left else 0, left["height"] if left else 0,
            aligned, exact_render,
        )
        result = {
            "status": ("FAIL" if media_error else "PASS" if verified and aligned else "INCOMPARABLE"),
            "media_valid": verified,
            "media_regression": media_error,
            "media": {"baseline": evidence[0], "candidate": evidence[1]},
            "alignment": {"camera_and_stage_match": camera_same, "global_frame_and_subframe_match": aligned,
                          "frame_range_global": left["frame_range"] if aligned else None},
            "raw_stage": {"name": left["stage"] if left else None, "format": "packed RGBA8",
                          "conversion": None, "requires_same_render_environment": True},
            "render_provenance_status": prov_status,
            "render_provenance_reason": prov_reason,
            "raw_eligible": exact_render,
            "raw_equal": all(not row["changed_pixels"] for row in raw_rows) if exact_render and raw_rows else None,
            "raw_coverage": {
                "required_anchors": required, "compared_raw_frames": len(raw_rows),
                "expected_output_frames": len(timeline) if left else None,
                "coverage_fraction": len(raw_rows) / len(timeline) if timeline else None,
                "missing_raw_anchors": missing, "frames": raw_rows,
            },
            "required_raw_complete": bool(exact_render and required and not missing),
            "decoded_comparison_compatible": stream_eligible,
            "decoded_eligible": bool(stream_eligible and exact_render),
            "decoded_full": bool(compare_count and compare_count == len(timeline)),
            "decoded_equal": decoded_changes == 0 if stream_eligible and exact_render else None,
            "decoded_parity_proves_uncompressed_input": False,
            "decoded_audio_equal": statuses[0]["audio_sha256"] == statuses[1]["audio_sha256"] if audio_eligible else None,
            "decoded_compared_frames": compare_count,
            "decoded_observed_changed_frames": decoded_changes,
            "protected_regions": protected_info,
            "protected_regions_equal": protected_equal,
        }
        if render and prefix is not None and verified and aligned:
            plan = _make_video_plan(a, left)
            result.update(plan)
            result["sheets"] = _render_sheets(left, right, plan, prefix, timeout, publish, policy.get("grayscale"))
        return result

    result = compare_views(_production_view(a), _production_view(b), "", policy.get("frame_anchors"),
                           policy.get("protected_region_masks"))
    result["views"] = {}
    for alias in sorted(a["vfx"].keys() | b["vfx"].keys()):
        for kind in ("current_match", "diagnostic"):
            left = _preview_view(a["vfx"][alias], kind) if alias in a["vfx"] else None
            right = _preview_view(b["vfx"][alias], kind) if alias in b["vfx"] else None
            if left or right:
                result["views"][f"{alias}:{kind}"] = compare_views(left, right, f"visual/{alias}/{kind}")
    synced_a, synced_b = dict(_sync_views(a)), dict(_sync_views(b))
    result["sync_media"] = {
        key: compare_views(synced_a.get(key), synced_b.get(key)) for key in sorted(synced_a.keys() | synced_b.keys())
    }
    result["media_regression"] |= any(
        entry["media_regression"] for group in ("views", "sync_media") for entry in result[group].values()
    )
    return result


_METRICS = {
    "duration_ms": ("integrity.duration_ms", "ms"),
    "peak_linear": ("amplitude.aggregate.peak_linear", "FS"),
    "peak_dbfs": ("amplitude.aggregate.peak_dbfs", "dBFS"),
    "rms_dbfs": ("amplitude.aggregate.rms_dbfs", "dBFS"),
    "crest_factor_db": ("amplitude.aggregate.crest_factor_db", "dB"),
    "true_peak_dbtp": ("loudness.true_peak_dbtp", "dBTP"),
    "integrated_lufs": ("loudness.integrated_lufs", "LUFS"),
    "momentary_max_lufs": ("loudness.momentary_max_lufs", "LUFS"),
    "short_term_max_lufs": ("loudness.short_term_max_lufs", "LUFS"),
    "lra_lu": ("loudness.lra_lu", "LU"),
    "attack_10_90_ms": ("temporal.peak_envelope.attack_10_90_ms", "ms"),
    "decay_to_minus20db_ms": ("temporal.rms_envelope.decay_to_minus20db_ms", "ms"),
    "audible_tail_rel_minus40db_ms": ("temporal.peak_envelope.audible_tail_rel_minus40db_ms", "ms"),
    "audible_tail_abs_minus60dbfs_ms": ("temporal.peak_envelope.audible_tail_abs_minus60dbfs_ms", "ms"),
    "spectral_centroid_hz": ("spectral.descriptors.spectral_centroid_hz", "Hz"),
    "stereo_correlation": ("stereo.stereo_correlation", "correlation"),
    "mono_downmix_loss_db": ("stereo.mono_downmix_loss_db", "dB"),
    "float32_over_range_sample_count": ("amplitude.aggregate.float32_over_range_sample_count", "channel samples"),
    "full_scale_sample_count": ("amplitude.aggregate.full_scale_sample_count", "channel samples"),
    "negative_full_scale_count": ("amplitude.aggregate.negative_full_scale_count", "channel samples"),
    "positive_full_scale_count": ("amplitude.aggregate.positive_full_scale_count", "channel samples"),
    "suspected_pcm_clipping": ("amplitude.aggregate.suspected_pcm_clipping", "classification"),
    "confirmed_pcm_clipping": ("amplitude.aggregate.confirmed_pcm_clipping", "classification"),
    "min_gain_db": ("control_signal.min_gain_db", "dB"),
    "max_attenuation_db": ("control_signal.max_attenuation_db", "dB"),
    "ducked_sample_count": ("control_signal.ducked_sample_count", "sample frames"),
    "ducked_duration_ms": ("control_signal.ducked_duration_ms", "ms"),
}
_NATIVE_METRICS = {"duration_ms", "attack_10_90_ms"}
_LOUDNESS_METRICS = {"true_peak_dbtp", "integrated_lufs", "momentary_max_lufs", "short_term_max_lufs", "lra_lu"}
_TEMPORAL_METRICS = {
    "attack_10_90_ms", "decay_to_minus20db_ms",
    "audible_tail_rel_minus40db_ms", "audible_tail_abs_minus60dbfs_ms",
}
_SPECTRAL_METRICS = {"spectral_centroid_hz"}
_AMPLITUDE_METRICS = {
    "peak_linear", "peak_dbfs", "rms_dbfs", "crest_factor_db",
    "float32_over_range_sample_count", "full_scale_sample_count",
    "negative_full_scale_count", "positive_full_scale_count",
    "suspected_pcm_clipping", "confirmed_pcm_clipping",
}
_ACOUSTIC_REVIEW_CATEGORIES = {
    "diagnostic_pre_master", "production_mastered_pcm",
    "diagnostic_audition", "production_distribution_audio",
}
_WINDOW_ALIGNED_REVIEW_BOUNDARIES = {3, 4, 5, 6}


def _nested(doc, dotted):
    result = doc
    for key in dotted.split("."):
        result = result.get(key) if isinstance(result, dict) else None
    return result


def _metric_value(doc, name, path, compact=False):
    value = doc.get(name) if compact else _nested(doc, path)
    validity = (doc.get("metric_validity") or {}).get(name)
    if name in ("negative_full_scale_count", "positive_full_scale_count", "full_scale_sample_count"):
        format_name = doc.get("sample_format") if compact else _nested(doc, "integrity.sample_format")
        if format_name != "pcm_s16le":
            value = None
            validity = {"status": "unavailable", "reason": "metric_requires_pcm16_rails"}
    if validity is None:
        compact_name = {"integrated_lufs": "integrated_status", "lra_lu": "lra_status"}.get(name)
        compact_status = doc.get(compact_name) if compact and compact_name else None
        validity = {"status": compact_status or ("unavailable" if value is None else "valid"),
                    "reason": "analyzer_value_unavailable" if value is None else None}
    elif value is None and not validity.get("reason"):
        validity = {"status": "unavailable", "reason": "analyzer_value_unavailable"}
    return value, validity


def _delta(left, right, unit, compatible, reason=None, scope="identical_window"):
    first, left_status = left
    second, right_status = right
    values = type(first) in (int, float) and type(second) in (int, float)
    valid = all(status.get("status") == "valid" or str(status.get("status")).startswith("qualified")
                for status in (left_status, right_status))
    delta = second - first if compatible and values and valid else None
    if type(delta) is float and not math.isfinite(delta):
        delta, reason = None, "delta_outside_finite_range"
    return {"baseline": first, "candidate": second, "delta": delta, "unit": unit, "scope": scope,
            "baseline_validity": left_status, "candidate_validity": right_status,
            "reason": reason if reason else None if compatible else "observation_boundaries_incompatible"}


def _band_deltas(left, right, eligible):
    fields = []
    before = {b["id"]: b for b in ((left.get("spectral") or {}).get("bands") or [])}
    after = {b["id"]: b for b in ((right.get("spectral") or {}).get("bands") or [])}
    for name in sorted(before.keys() | after.keys()):
        sides = [source.get(name, {}) for source in (before, after)]
        valid = []
        for band in sides:
            status = band.get("status", "unavailable")
            reason = None if status == "valid" and not band.get("resolution_limited") else status
            if band.get("resolution_limited"):
                status, reason = "unavailable", "resolution_limited"
            valid.append({"status": status, "reason": reason})
        bounds = [(band.get("effective_low_hz"), band.get("effective_high_hz"), band.get("bin_count")) for band in sides]
        fields.append({"band": name, "baseline_bounds_and_bins": bounds[0], "candidate_bounds_and_bins": bounds[1],
                       **_delta(*[(band.get("mean_square_power"), status) for band, status in zip(sides, valid)],
                                "FS²", eligible and bounds[0] == bounds[1])})
    return fields


def _occurrence_boundary(manifest):
    selection = manifest.get("selection") or {}
    window = manifest.get("window") or {}
    settings = manifest.get("effective_settings") or {}
    return {
        "mode": manifest.get("mode"),
        "selection": {key: selection.get(key) for key in (
            "runner_id", "weapon_id", "role", "signature_kind", "source_index", "original_event_ordinal",
            "activation_ordinal", "empowered_any",
        )},
        "global_frames": [window.get("first_global_frame"), window.get("last_global_frame")],
        "sample_interval": [window.get("start_sample_frame"), window.get("end_sample_frame")],
        "options": {key: settings.get(key) for key in ("include_eliminations", "include_movement_sfx")},
    }


def _voice_identity(provenance, package, *, include_sfx_kind=True):
    ordinal = provenance.get("voice_ordinal")
    if ordinal is None:
        return None
    if not package:
        return {}
    record = next((row for row in package["voices"] if row.get("voice_ordinal") == ordinal), None)
    if record is None:
        return {}
    keys = ("origin", "source_index", "original_event_ordinal",
            "ordinal_in_batch", "batch_kind", "bus", "start_sample")
    if include_sfx_kind:
        keys = ("sfx_kind", *keys)
    return {key: record.get(key) for key in keys}


def _compare_target(left, right, same_boundary, compact, left_sfx, right_sfx, *, allow_sfx_kind_change=False):
    before, after = left["doc"], right["doc"]

    def context(doc):
        full = doc if compact else doc.get("integrity", {})
        source = doc if compact else doc.get("source", {})
        provenance = source.get("provenance") or {}
        boundary = provenance.get("observation_boundary")
        ignore_keys = {"voice_ordinal"}
        if allow_sfx_kind_change and boundary == 2:
            ignore_keys.add("sfx_kind")
        return (
            tuple(full.get(field) for field in ("sample_rate_hz", "channels", "sample_format")),
            source.get("measurement_category"),
            {key: value for key, value in provenance.items() if key not in ignore_keys},
            full.get("sample_frames"),
            provenance,
        )

    first, second = context(before), context(after)
    metrics_compatible = bool(same_boundary and first[:3] == second[:3])
    for field in ("audio_analysis_schema_version", "analysis_settings", "analyzer"):
        if not compact and before.get(field) != after.get(field):
            metrics_compatible = False
    allow_voice_kind = bool(allow_sfx_kind_change and first[2].get("observation_boundary") == 2)
    voice_before = _voice_identity(first[4], left_sfx, include_sfx_kind=not allow_voice_kind)
    voice_after = _voice_identity(second[4], right_sfx, include_sfx_kind=not allow_voice_kind)
    if voice_before != voice_after or voice_before == {} or voice_after == {}:
        metrics_compatible = False

    # Check measurement meter and definition provenance before producing numeric deltas.
    if compact:
        loudness_method = (None, None)
        loudness_ffmpeg = (None, None)
        loudness_dualmono = (None, None)
        tp_source = (before.get("true_peak_source"), after.get("true_peak_source"))
        loudness_compatible = True
        tp_values_present = type(before.get("true_peak_dbtp")) in (int, float) and type(after.get("true_peak_dbtp")) in (int, float)
        true_peak_compatible = (tp_source[0] == tp_source[1]) and (not tp_values_present or tp_source[0] is None or bool(tp_source[0]))
        if tp_values_present and (tp_source[0] != tp_source[1]):
            true_peak_compatible = False
        amp_defs_ok = temp_defs_ok = spec_defs_ok = True
    else:
        la, lb = (before.get("loudness") or {}), (after.get("loudness") or {})
        loudness_method = (la.get("method"), lb.get("method"))
        loudness_ffmpeg = (la.get("ffmpeg_version"), lb.get("ffmpeg_version"))
        loudness_dualmono = (la.get("ebur128_dualmono"), lb.get("ebur128_dualmono"))
        loudness_cat = (la.get("measurement_category"), lb.get("measurement_category"))
        tp_source = (la.get("true_peak_source"), lb.get("true_peak_source"))
        has_loudness_block = bool(la) or bool(lb)
        has_loudness_numeric = any(
            type(la.get(k)) in (int, float) or type(lb.get(k)) in (int, float)
            for k in _LOUDNESS_METRICS
        )
        loudness_compatible = (
            (not has_loudness_block)
            or (
                loudness_method[0] == loudness_method[1]
                and loudness_ffmpeg[0] == loudness_ffmpeg[1]
                and loudness_dualmono[0] == loudness_dualmono[1]
                and loudness_cat[0] == loudness_cat[1]
                and (not has_loudness_numeric or (isinstance(loudness_method[0], str) and bool(loudness_method[0])))
            )
        )
        has_tp_numeric = type(la.get("true_peak_dbtp")) in (int, float) and type(lb.get("true_peak_dbtp")) in (int, float)
        true_peak_compatible = (
            loudness_compatible
            and tp_source[0] == tp_source[1]
            and (not has_tp_numeric or (isinstance(tp_source[0], str) and bool(tp_source[0])))
        )
        amp_defs_ok = (before.get("amplitude") or {}).get("aggregation_definitions") == (after.get("amplitude") or {}).get("aggregation_definitions")
        temp_defs_ok = (
            (before.get("temporal") or {}).get("peak_reference_definitions") == (after.get("temporal") or {}).get("peak_reference_definitions")
            and (before.get("temporal") or {}).get("envelope_scope") == (after.get("temporal") or {}).get("envelope_scope")
        )
        spec_defs_ok = (
            (before.get("spectral") or {}).get("scaling_definitions") == (after.get("spectral") or {}).get("scaling_definitions")
            and (before.get("spectral") or {}).get("nyquist_hz") == (after.get("spectral") or {}).get("nyquist_hz")
        )
    any_meter_incompatible = not (loudness_compatible and true_peak_compatible and amp_defs_ok and temp_defs_ok and spec_defs_ok)

    # Native-full duration and attack can still be compared when approved isolated recipes change duration.
    native = first[2].get("observation_boundary") in (1, 2)
    window_matches = metrics_compatible and first[3] == second[3]
    metrics = {}
    specifications = _METRICS.items() if not compact else (
        (name, data) for name, data in _METRICS.items() if name in before or name in after)
    for name, (path, unit) in specifications:
        use_native = native and name in _NATIVE_METRICS
        eligible = metrics_compatible if use_native else window_matches
        reason = None if eligible else ("window_length_differs" if metrics_compatible else "observation_or_settings_differ")
        if eligible:
            if name in _LOUDNESS_METRICS and not loudness_compatible:
                eligible, reason = False, "loudness_meter_provenance_incompatible"
            elif name == "true_peak_dbtp" and not true_peak_compatible:
                eligible, reason = False, "true_peak_source_incompatible"
            elif name in _AMPLITUDE_METRICS and not amp_defs_ok:
                eligible, reason = False, "amplitude_measurement_definition_incompatible"
            elif name in _TEMPORAL_METRICS and not temp_defs_ok:
                eligible, reason = False, "temporal_measurement_definition_incompatible"
            elif name in _SPECTRAL_METRICS and not spec_defs_ok:
                eligible, reason = False, "spectral_measurement_definition_incompatible"
        metrics[name] = _delta(_metric_value(before, name, path, compact), _metric_value(after, name, path, compact),
                               unit, eligible, reason, "native_full" if use_native else "identical_window")
    if not compact:
        metrics["parseval_band_power"] = _band_deltas(before, after, window_matches and spec_defs_ok)
    full_voice_before = _voice_identity(first[4], left_sfx, include_sfx_kind=True)
    full_voice_after = _voice_identity(second[4], right_sfx, include_sfx_kind=True)
    result = {"status": "PASS" if metrics_compatible and not any_meter_incompatible and (native or window_matches) else "INCOMPARABLE",
              "observation_boundary": first[2].get("observation_boundary"),
              "measurement_category": first[1],
              "sample_frames": {"baseline": first[3], "candidate": second[3]},
              "voice_identity": {"baseline": full_voice_before, "candidate": full_voice_after},
              "identical_window": window_matches,
              "meter_provenance": {
                  "loudness_method": {"baseline": loudness_method[0], "candidate": loudness_method[1]},
                  "loudness_ffmpeg_version": {"baseline": loudness_ffmpeg[0], "candidate": loudness_ffmpeg[1]},
                  "ebur128_dualmono": {"baseline": loudness_dualmono[0], "candidate": loudness_dualmono[1]},
                  "true_peak_source": {"baseline": tp_source[0], "candidate": tp_source[1]},
                  "definitions_compatible": not any_meter_incompatible,
              },
              "metrics": metrics}
    if first[2].get("observation_boundary") == 5 and first[1] == "control_signal":
        result["duck_intervals_ms"] = {side: (doc.get("control_signal") or {}).get("duck_intervals_ms")
                                       for side, doc in (("baseline", before), ("candidate", after))}
    return result


def _voice_evidence(package):
    if not package:
        return None
    window = _occurrence_boundary(package["manifest"])["sample_interval"]
    if None in window:
        return None
    start, end = window
    points = {}
    origins = Counter()
    bus_totals = Counter()
    tails = 0
    post_cast = []
    for row in package["voices"]:
        first, last = row["start_sample"], row["end_sample"]
        lo, hi = max(start, first), min(end, last)
        if lo >= hi:
            continue
        points[lo] = points.get(lo, 0) + 1
        points[hi] = points.get(hi, 0) - 1
        origins[row["origin"]] += 1
        bus_totals[row["bus"]] += 1
        tails += first < start
        projectile = row.get("projectile_context") or {}
        selection = package["manifest"].get("selection") or {}
        end_source_index = selection.get("end_source_index")
        if (projectile and type(end_source_index) is int and type(row.get("source_index")) is int
                and row["source_index"] > end_source_index):
            post_cast.append({"voice_ordinal": row["voice_ordinal"], "sample_frame": first, "context": projectile})
    active = peak = 0
    peak_segments = []
    ordered = sorted(points.items())
    for (first, delta), (last, _) in zip(ordered, ordered[1:]):
        active += delta
        peak = max(peak, active)
        if active > 1:
            peak_segments.append({"start_sample_frame": first, "end_sample_frame_exclusive": last, "voices": active})
    outcomes = Counter(
        row["outcome"]["status"] for row in package["audio_events"]
        if start <= row["audio_sample_frame_offset"] < end
    )
    return {
        "window_sample_frames": window,
        "event_outcomes": dict(sorted(outcomes.items())),
        "overlapping_voice_origins": dict(origins), "overlapping_voice_buses": dict(bus_totals),
        "maximum_concurrent_voices": peak, "overlap_segments": peak_segments[:128],
        "overlap_segments_omitted": max(0, len(peak_segments) - 128),
        "pre_window_overlapping_tails": tails, "post_cast_projectile_voices": post_cast[:128],
        "post_cast_projectile_voices_omitted": max(0, len(post_cast) - 128),
        "projectile_attribution": (package["manifest"].get("attributions") or {}).get("projectile_to_cast"),
    }


def _components(package):
    groups = {}
    for group in package["manifest"].get("component_energy_groups", []):
        status = group.get("interference_validity")
        complete = group.get("all_components_present") is True and group.get("component_energy_coverage") == "complete"
        tolerance = group.get("linear_sum_max_abs_err")
        valid = complete and status == "valid" and type(tolerance) in (float, int) and 0 <= tolerance <= 1e-6
        groups[group["parent_label"]] = {
            "coverage": group.get("component_energy_coverage"),
            "omitted_components": group.get("omitted_components"),
            "parent_energy": group.get("parent_energy"),
            "available_component_energy_sum": group.get("sum_component_energy"),
            "available_component_ratio_to_parent": group.get("energy_sum_to_parent_ratio"),
            "coherent_interference_validity": "valid" if valid else status if status != "valid" else "invalid_reconstruction",
            "coherent_interference_energy": group.get("cross_term_energy") if valid else None,
            "reconstruction_max_abs_error": tolerance if complete else None,
            "reconstruction_max_abs_tolerance": 1e-6,
        }
    return groups


def compare_audio(a, b, policy):
    """Compare verified analyzer documents without recomputing or redefining metrics."""
    results = {}
    aliases = a["sfx"].keys() | b["sfx"].keys() | a["analysis"].keys() | b["analysis"].keys()
    w6 = {}
    for alias in sorted(aliases):
        sfx_a, sfx_b = a["sfx"].get(alias), b["sfx"].get(alias)
        ana_a, ana_b = a["analysis"].get(alias), b["analysis"].get(alias)
        boundaries = [_occurrence_boundary(p["manifest"]) if p else None for p in (sfx_a, sfx_b)]
        same = bool(sfx_a and sfx_b and boundaries[0] == boundaries[1])
        package = {
            "status": "PASS" if same else "INCOMPARABLE",
            "baseline_boundary": boundaries[0], "candidate_boundary": boundaries[1],
            "voice_observations": {"baseline": _voice_evidence(sfx_a), "candidate": _voice_evidence(sfx_b)},
            "targets": {},
        }
        results[alias] = package
        if not ana_a or not ana_b:
            if ana_a or ana_b:
                package["analysis_status"] = "NOT_EVALUATED"
                package["analysis_unavailable_reason"] = "analysis_package_missing_on_one_side"
            continue
        same &= ana_a["manifest"].get("analyzer") == ana_b["manifest"].get("analyzer")
        same &= ana_a["manifest"].get("analysis_settings") == ana_b["manifest"].get("analysis_settings")
        allow_sfx_change = policy.get("scope", {}).get("kind") in ("sfx-only", "combined")
        groups = ("metrics", "compact")
        for group in groups:
            x, y = ana_a.get(group, {}), ana_b.get(group, {})
            matched_y = set()
            # Build unique anchor lookup for emitted voices when scope allows recipe replacement.
            y_by_anchor = {}
            if allow_sfx_change:
                anchor_counts = Counter()
                anchors = {}
                for slug_y, item_y in y.items():
                    doc_y = item_y["doc"]
                    prov_y = ((doc_y if group == "compact" else doc_y.get("source", {})).get("provenance") or {})
                    if prov_y.get("observation_boundary") == 2 and prov_y.get("voice_ordinal") is not None:
                        ident = _voice_identity(prov_y, sfx_b, include_sfx_kind=False)
                        if ident:
                            key = tuple(sorted(ident.items()))
                            anchor_counts[key] += 1
                            anchors[key] = slug_y
                y_by_anchor = {k: v for k, v in anchors.items() if anchor_counts[k] == 1}
            for target in sorted(x.keys() | y.keys()):
                if target in x and target in y:
                    matched_y.add(target)
                    package["targets"][target] = _compare_target(
                        x[target], y[target], same, group == "compact", sfx_a, sfx_b,
                        allow_sfx_kind_change=allow_sfx_change,
                    )
                elif target in x and allow_sfx_change:
                    doc_x = x[target]["doc"]
                    prov_x = ((doc_x if group == "compact" else doc_x.get("source", {})).get("provenance") or {})
                    ident = (_voice_identity(prov_x, sfx_a, include_sfx_kind=False)
                             if prov_x.get("observation_boundary") == 2 and prov_x.get("voice_ordinal") is not None else None)
                    anchor_key = tuple(sorted(ident.items())) if ident else None
                    paired_y = y_by_anchor.get(anchor_key) if anchor_key else None
                    if paired_y and paired_y not in matched_y:
                        matched_y.add(paired_y)
                        package["targets"][target] = _compare_target(
                            x[target], y[paired_y], same, group == "compact", sfx_a, sfx_b,
                            allow_sfx_kind_change=True,
                        )
                    else:
                        package["targets"].setdefault(target, {"status": "NOT_EVALUATED", "reason": "matching_target_missing"})
                elif target not in matched_y:
                    package["targets"].setdefault(target, {"status": "NOT_EVALUATED", "reason": "matching_target_missing"})
        package["component_groups"] = {"baseline": _components(ana_a), "candidate": _components(ana_b)}
        package["analysis_status"] = "INCOMPARABLE" if any(
            target["status"] == "INCOMPARABLE" for target in package["targets"].values()) else (
                "NOT_EVALUATED" if any(target["status"] == "NOT_EVALUATED" for target in package["targets"].values()) else "PASS")
        before, after = [v.get("metrics", {}).get("stem_pre_master_mix", {}).get("doc") for v in (ana_a, ana_b)]
        if before and after and boundaries[0] and (
                boundaries[0]["mode"], boundaries[0]["global_frames"], boundaries[0]["sample_interval"]
        ) == ("match-context", [0, 101], [0, 81600]):
            first, second = w6_power_ratio(before), w6_power_ratio(after)
            w6_target = package["targets"]["stem_pre_master_mix"]
            eligible = w6_target["identical_window"] and w6_target["status"] == "PASS"
            delta = second["value_db"] - first["value_db"] if (
                eligible and first["value_db"] is not None and second["value_db"] is not None
            ) else None
            w6[alias] = {
                "baseline": first, "candidate": second, "candidate_minus_baseline_db": delta,
                "reason": (None if delta is not None else
                           "observation_boundaries_incompatible" if not eligible else
                           (second["reason"] or first["reason"])),
                "target_reduction_db": 6.0, "target_is_provisional": True,
                "target_applicable": policy.get("acceptance_profile") == "integration" and (
                    policy.get("scope", {}).get("whole_roster") is True or policy.get("whole_roster") is True
                ),
            }
    return {"packages": results, "w6_power_ratio": w6}


def _pcm16_wav(samples, rate):
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(samples.shape[1])
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(np.asarray(samples, dtype="<i2").tobytes())
    return buffer.getvalue()


def _read_review_audio(path):
    # Establish the decoded allocation before libsndfile expands the samples.
    import soundfile as sf

    if path.stat().st_size > MAX_WAV_BYTES:
        raise Unavailable("review WAV exceeds input byte limit")
    try:
        info = sf.info(path)
    except sf.LibsndfileError as exc:
        raise InvalidInput(f"invalid review WAV {path.name}") from exc
    if info.frames > REVIEW_SAMPLE_LIMIT or info.channels not in (1, 2):
        raise Unavailable("review WAV exceeds decoded audio allocation limit")
    return load_wav_lossless(path, max_input_bytes=MAX_WAV_BYTES)


def review_level_match(chunks):
    """Attenuation-only RMS alignment on a pair of finite diagnostic excerpts."""
    peaks, rms = [], []
    for chunk in chunks:
        if not chunk.size or not np.isfinite(chunk).all():
            return None, {"status": "NOT_EVALUATED", "reason": "empty_or_non_finite_diagnostic_signal"}
        peak = float(np.max(np.abs(chunk)))
        peaks.append(peak)
        rms.append(peak * math.sqrt(float(np.square(chunk / peak).mean())) if peak else 0.0)
    nonzero = all(rms)
    if not nonzero:
        return None, {
            "status": "NOT_EVALUATED", "reason": "silent_excerpt",
            "method": "attenuation-only common-window RMS, shared sample-peak safety attenuation",
            "sample_peak_ceiling_dbfs": -1.0,
            "sample_peak_ceiling_note": "Sample-peak safety ceiling only (-1.0 dBFS); distinct from a measured ITU-R BS.1770-4 true-peak ceiling.",
            "uses_lufs": False, "true_peak_evaluated": False, "true_peak_ceiling_dbtp": None,
            "rms_before": rms, "sample_peak_before": peaks, "shared_safety_gain": None,
            "gain_linear": None, "gain_db": None,
        }
    gains = [min(rms) / level for level in rms]
    maximum = max(peak * gain for peak, gain in zip(peaks, gains))
    joint = min(1.0, 10**(-1 / 20) / maximum) if maximum else 1.0
    applied = [joint * gain for gain in gains]
    return applied, {
        "status": "PASS", "reason": None,
        "method": "attenuation-only common-window RMS, shared sample-peak safety attenuation",
        "sample_peak_ceiling_dbfs": -1.0,
        "sample_peak_ceiling_note": "Sample-peak safety ceiling only (-1.0 dBFS); distinct from a measured ITU-R BS.1770-4 true-peak ceiling.",
        "uses_lufs": False, "true_peak_evaluated": False, "true_peak_ceiling_dbtp": None,
        "rms_before": rms, "sample_peak_before": peaks, "shared_safety_gain": joint, "gain_linear": applied,
        "gain_db": [20 * math.log10(gain) if gain else None for gain in applied],
    }


def _review_target(side, alias, slug):
    package = side["analysis"].get(alias) if alias else None
    metric = package.get("metrics", {}).get(slug) if package else None
    if metric is None:
        return {"status": "missing"}
    doc = metric.get("doc") or {}
    source_meta = doc.get("source") or {}
    prov = source_meta.get("provenance") or {}
    category = source_meta.get("measurement_category")
    role = str(metric.get("role") or "")
    slug_l = str(slug or "").lower()
    role_l = role.lower()
    if (
        category == "control_signal"
        or doc.get("control_signal") is not None
        or prov.get("audio_provenance_class") == "control_signal"
        or any(token in role_l or token in slug_l for token in ("duck_envelope", "gain_envelope", "control_signal"))
        or (category is not None and category not in _ACOUSTIC_REVIEW_CATEGORIES)
    ):
        return {
            "status": "rejected",
            "reason": "non_acoustic_control_signal_rejected",
            "measurement_category": category,
            "role": role,
        }
    attachment = side["sfx"].get(alias)
    boundary = _occurrence_boundary(attachment["manifest"]) if attachment else {}
    global_frames = boundary.get("global_frames", [None, None])
    if None in global_frames:
        return {"status": "rejected", "reason": "review_target_missing_global_window"}
    obs_boundary = prov.get("observation_boundary")
    expected_samples = (global_frames[1] - global_frames[0] + 1) * 800
    actual_samples = (doc.get("integrity") or {}).get("sample_frames")
    if obs_boundary not in _WINDOW_ALIGNED_REVIEW_BOUNDARIES or (
        actual_samples is not None and actual_samples != expected_samples
    ):
        return {
            "status": "rejected",
            "reason": "review_target_not_window_aligned_acoustic_boundary",
            "observation_boundary": obs_boundary,
            "sample_frames": actual_samples,
            "expected_sample_frames": expected_samples,
        }
    provenance_sig = {
        "measurement_category": category,
        "observation_boundary": obs_boundary,
        **{key: prov.get(key) for key in (
            "audio_provenance_class", "normalized", "gain_and_pan_applied",
            "ducking_applied", "nonlinear_master_applied", "reconstructs_production_mix",
            "is_diagnostic_rerender",
        )},
    }
    return {"status": "ok", "source": metric["source"], "boundary": boundary, "provenance": provenance_sig}


def _review_clip(view, first, last_exclusive, width, timeout, audio=None):
    _mp4_bounded(view["path"])
    source_first = view["frame_range"][0]
    count = last_exclusive - first
    if count <= 0 or count > MAX_REVIEW_FRAMES:
        raise Unavailable(f"review clip must contain 1 to {MAX_REVIEW_FRAMES} frames")
    cmd = ["ffmpeg", "-v", "error", "-hide_banner", "-nostdin", "-xerror", "-protocol_whitelist", "file,pipe",
           "-f", "mov", "-noautorotate", "-i", str(view["path"])]
    if audio:
        path, offset, gain = audio
        cmd.extend(["-protocol_whitelist", "file,pipe", "-f", "wav", "-i", str(path),
                    "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k",
                    "-af", f"atrim=start_sample={offset}:end_sample={offset + count * 800},asetpts=PTS-STARTPTS,volume={gain:.17g}"])
    else:
        cmd.append("-an")
    vf = f"trim=start_frame={first - source_first}:end_frame={last_exclusive - source_first},setpts=PTS-STARTPTS"
    if width != view["width"]:
        vf += f",scale={width}:-2"
    cmd.extend([
        "-map", "0:v:0", "-map_metadata", "-1", "-map_chapters", "-1", "-fflags", "+bitexact", "-vf", vf,
        "-c:v", "libx264", "-preset", "veryfast", "-threads:v", "1", "-crf", "20", "-pix_fmt", "yuv420p",
        "-movflags", "frag_keyframe+empty_moov+default_base_moof", "-f", "mp4", "-",
    ])
    return _run_bounded(cmd, timeout)


def _pcm16_wav_bytes_from_evidence(pcm, start_frame, end_frame):
    """Extract an unmodified PCM16 stereo slice from verified capture WAV."""
    from scripts.av_lab.comparison_inputs import _no_reparse

    _no_reparse(pcm.path)
    byte_stride = pcm.channels * 2
    byte_offset = pcm.data_chunk_offset + start_frame * byte_stride
    byte_length = (end_frame - start_frame) * byte_stride
    with pcm.path.open("rb") as stream:
        stream.seek(byte_offset)
        raw_pcm = stream.read(byte_length)
    if len(raw_pcm) != byte_length:
        raise InvalidInput(f"truncated original PCM slice in {pcm.path.name}")
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(pcm.channels)
        wav.setsampwidth(2)
        wav.setframerate(pcm.sample_rate_hz)
        wav.writeframes(raw_pcm)
    return buffer.getvalue()


def build_review_media(a, b, policy, publish, *, fixture_id="unspecified"):
    """Build neutral, reproducible excerpts and return separate reviewer/key records."""
    options = policy.get("review")
    if not isinstance(options, dict):
        return None
    timeout = policy.get("limits", {}).get("timeout_seconds", policy.get("timeout_seconds", PROCESS_TIMEOUT))
    alias = options.get("target_alias")
    slug = options.get("target_metric", "sequence_selected_pre_master")
    condition = options.get("condition") or (f"{alias}:{slug}" if alias else slug)
    inputs = (a, b)
    targets = [_review_target(side, alias, slug) for side in inputs]
    production = [_production_view(side) for side in inputs]
    schedule = [_timeline(side) for side in inputs]
    if (not all(production[0][field] == production[1][field] for field in ("width", "height", "frame_range"))
            or schedule[0] != schedule[1]):
        return {"reviewer_index": {"status": "NOT_EVALUATED", "reason": "global_review_mapping_incompatible"},
                "answer_key": {"status": "NOT_EVALUATED"}}
    first = 0
    last = min(production[0]["frame_range"][1] + 1, MAX_REVIEW_FRAMES)
    sources = [None, None]
    audio_review = {"status": "NOT_EVALUATED", "reason": "compatible_diagnostic_audio_unavailable"}
    if alias:
        rejected = [t for t in targets if t["status"] == "rejected"]
        if rejected:
            ctrl = next((t for t in rejected if t["reason"] == "non_acoustic_control_signal_rejected"), rejected[0])
            audio_review = {
                "status": "INCOMPARABLE",
                "reason": ctrl["reason"],
                "target_alias": alias,
                "target_metric": slug,
            }
        elif all(t["status"] == "ok" for t in targets):
            if targets[0]["boundary"] != targets[1]["boundary"] or targets[0]["provenance"] != targets[1]["provenance"]:
                audio_review = {
                    "status": "INCOMPARABLE",
                    "reason": "incompatible_review_observation_boundary",
                    "baseline_provenance": targets[0]["provenance"],
                    "candidate_provenance": targets[1]["provenance"],
                }
            else:
                global_first, global_last = targets[0]["boundary"]["global_frames"]
                first, last = global_first, min(global_last + 1, global_first + MAX_REVIEW_FRAMES)
                sources = [(t["source"], 0) for t in targets]
    elif all(side.get("pcm") for side in inputs):
        pcms = [side["pcm"] for side in inputs]
        routes = [(side["manifest"].get("effective_export_settings") or {}).get("audio_routing") for side in inputs]
        pcm_sigs = [(p.sample_rate_hz, p.channels, p.sample_format, p.sample_frames) for p in pcms]
        if pcm_sigs[0] == pcm_sigs[1] and routes[0] == routes[1]:
            sources = [(side["pcm"].path, 0) for side in inputs]
        else:
            audio_review = {"status": "INCOMPARABLE", "reason": "incompatible_review_observation_boundary"}
    if not 0 <= first < last <= production[0]["frame_range"][1] + 1:
        raise InvalidInput("review sample range lies outside verified video")
    sample_count = (last - first) * 800
    chunks = []
    rates = []
    gains = None
    if all(sources):
        for source in sources:
            wav = _read_review_audio(source[0])
            if source[1] + sample_count > wav.sample_frames:
                raise InvalidInput("review audio does not cover the requested global frame interval")
            rates.append(wav.sample_rate_hz)
            chunks.append(wav.samples_f64[source[1]:source[1] + sample_count].copy())
        if rates == [48000, 48000] and chunks[0].shape == chunks[1].shape:
            gains, audio_review = review_level_match(chunks)
        else:
            audio_review = {"status": "NOT_EVALUATED", "reason": "review_audio_clock_or_channels_incompatible"}
    reviewer_ids = options.get("reviewer_ids") or ["reviewer-1"]
    seed = options.get("seed", 0)
    ids = [hashlib.sha256(f"review-media-v1:{seed}:{fixture_id}:{condition}:{index}".encode("utf-8")).hexdigest()[:12]
           for index in range(2)]
    rng = random.Random(int.from_bytes(
        hashlib.sha256(f"review-order-v1:{seed}:{fixture_id}:{condition}".encode("utf-8")).digest()[:8], "big",
    ))
    randomized = list(reviewer_ids)
    rng.shuffle(randomized)
    initial_flip = rng.randrange(2)
    assignments = {}
    viewer = {"status": "NOT_EVALUATED", "review_pending": True, "reviewers": {}, "clips": {},
              "playback_order": ["silent_visual", "audio_only_level_matched", "synchronized_audiovisual", "original_level_pcm"],
              "notes": ["artifacts cover short aligned excerpts", "review HP and 18 rubric dimensions on real devices"]}
    answer = {"status": "NOT_EVALUATED", "review_pending": True, "seed": seed, "randomization": "review-media-v1",
              "fixture_id": fixture_id, "condition": condition,
              "global_frames_half_open": [first, last], "audio_gain": audio_review, "clips": {}, "assignments": assignments}
    for index, reviewer in enumerate(randomized):
        ordered = ids if (index + initial_flip) % 2 == 0 else ids[::-1]
        assignment = dict(zip(("A", "B"), ordered))
        viewer["reviewers"][reviewer] = assignment
        assignments[reviewer] = {label: ("baseline" if clip == ids[0] else "candidate")
                                 for label, clip in assignment.items()}
    for index, (side, view, clip) in enumerate(zip(inputs, production, ids)):
        folder = f"review/media/{clip}"
        record = {}
        for width, name in ((view["width"], "native"), (360, "mobile-360"), (420, "mobile-420")):
            name = f"{folder}/silent-{name}.mp4"
            publish(name, _review_clip(view, first, last, width, timeout))
            record.setdefault("silent_visual", []).append(name)
        if gains is not None:
            quantized = np.clip(np.rint(chunks[index] * gains[index] * 32768.0), -32768, 32767).astype("<i2")
            name = f"{folder}/listening.wav"
            publish(name, _pcm16_wav(quantized, 48000))
            record["audio_only_level_matched"] = name
            path, offset = sources[index]
            name = f"{folder}/synchronized.mp4"
            publish(name, _review_clip(view, first, last, view["width"], timeout, (path, offset, gains[index])))
            record["synchronized_audiovisual"] = name
        pcm = side.get("pcm")
        if pcm is not None and pcm.sample_format == "pcm_s16le":
            start, end = first * 800, last * 800
            if end <= pcm.sample_frames:
                name = f"{folder}/original-level.wav"
                publish(name, _pcm16_wav_bytes_from_evidence(pcm, start, end))
                record["original_level_pcm"] = name
        viewer["clips"][clip] = record
        answer["clips"][clip] = {"side": "baseline" if index == 0 else "candidate",
                                "source_pcm_sha256": pcm.sha256_pcm if pcm else None,
                                "diagnostic_source": str(sources[index][0]) if sources[index] else None,
                                "diagnostic_offset_samples": sources[index][1] if sources[index] else None}
    return {"reviewer_index": viewer, "answer_key": answer}
