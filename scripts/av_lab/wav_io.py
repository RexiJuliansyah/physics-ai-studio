"""Lossless RIFF/WAV I/O, path safety guards, and exclusive atomic publication."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
from typing import Any, Iterable

import numpy as np
import soundfile as sf

from scripts.av_lab import MAX_INPUT_WAV_BYTES, MAX_OUTPUT_BYTES_PER_RUN

REPO_ROOT = Path(__file__).resolve().parents[2]

IMMUTABLE_CORPUS_RELATIVE_DIRS = (
    Path("out/av-lab/baseline"),
    Path("out/av-lab/m7.0a.4"),
    Path("out/vfx-preview-demo/m7.0b"),
    Path("out/sfx-preview-demo/m7.0c"),
)

GUID_PCM = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
GUID_IEEE_FLOAT = b"\x03\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"


class WavFormatError(ValueError):
    """Raised when an input WAV file is malformed, truncated, or unsupported."""


class PathSafetyError(ValueError):
    """Raised when an input/output path violates immutability or containment rules."""


class ResourceLimitError(ValueError):
    """Raised when input size or output byte quota exceeds documented bounds."""


@dataclass(frozen=True)
class RiffChunkInfo:
    chunk_id: str
    offset: int
    size: int


@dataclass(frozen=True)
class WavData:
    """Lossless decoded WAV payload with full RIFF structural metadata."""

    path: Path
    file_bytes: int
    sha256_file: str
    sha256_pcm: str
    sample_rate_hz: int
    channels: int
    bits_per_sample: int
    wav_format_tag: int
    effective_format_tag: int
    sample_format: str  # e.g. "pcm_s16le", "pcm_f32le", "pcm_s24le", "pcm_s32le", "pcm_f64le"
    is_floating_point: bool
    integer_min_value: int | None
    integer_max_value: int | None
    sample_frames: int
    duration_secs: float
    data_chunk_offset: int
    data_chunk_size: int
    riff_chunks: tuple[RiffChunkInfo, ...]
    samples_f64: np.ndarray  # shape (N, C), float64, unclipped & unnormalized
    raw_int: np.ndarray | None  # shape (N, C), int64/int32/int16 exact raw integer samples when integer PCM


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def dump_strict_json(obj: Any, *, indent: int = 2) -> str:
    """Serialize strict RFC 8259 JSON disallowing NaN/Infinity."""
    return json.dumps(obj, indent=indent, sort_keys=True, allow_nan=False) + "\n"


def _canon_norm(path: Path) -> str:
    return os.path.normcase(os.path.realpath(str(path)))


def _is_within_or_equal(candidate: Path, parent: Path) -> bool:
    cand_s = _canon_norm(candidate)
    par_s = _canon_norm(parent)
    if cand_s == par_s:
        return True
    try:
        return os.path.commonpath([cand_s, par_s]) == par_s
    except ValueError:
        return False


def _resolve_existing_ancestor_canon(path: Path) -> Path:
    """Resolve symlinks/junctions through the deepest existing ancestor."""
    cur = path.absolute()
    tail: list[str] = []
    while not cur.exists():
        parent = cur.parent
        if parent == cur:
            break
        tail.append(cur.name)
        cur = parent
    real_base = Path(os.path.realpath(str(cur)))
    for part in reversed(tail):
        real_base = real_base / part
    return real_base


def resolve_safe_relative_path(base_dir: Path, rel_path: str | Path) -> Path:
    """Resolve a manifest-relative path safely inside base_dir without escapes."""
    raw_str = str(rel_path)
    if not raw_str or raw_str.startswith(("/", "\\")):
        raise PathSafetyError(f"manifest path must be relative: {raw_str!r}")
    rel = Path(raw_str)
    if rel.is_absolute() or rel.drive:
        raise PathSafetyError(f"manifest path must not be absolute or drive-qualified: {raw_str!r}")
    if any(part == ".." for part in rel.parts):
        raise PathSafetyError(f"manifest path contains parent traversal '..': {raw_str!r}")

    base_real = Path(os.path.realpath(str(base_dir)))
    joined = base_dir / rel
    resolved_real = _resolve_existing_ancestor_canon(joined)
    if not _is_within_or_equal(resolved_real, base_real):
        raise PathSafetyError(
            f"manifest path {raw_str!r} escapes base directory {base_dir} via symlink/junction"
        )
    return resolved_real


def validate_and_create_output_dir(
    out_dir: Path,
    *,
    protected_roots: Iterable[Path] = (),
    repo_root: Path = REPO_ROOT,
) -> Path:
    """Validate --out-dir against immutable corpora & inputs, then create exclusively."""
    target_real = _resolve_existing_ancestor_canon(out_dir)

    all_protected: list[Path] = [repo_root / rel for rel in IMMUTABLE_CORPUS_RELATIVE_DIRS]
    for root in protected_roots:
        all_protected.append(Path(root))

    for prot in all_protected:
        prot_real = _resolve_existing_ancestor_canon(prot)
        if _is_within_or_equal(target_real, prot_real):
            raise PathSafetyError(
                f"refusing to write output inside protected path {prot}: {out_dir}"
            )
        if _is_within_or_equal(prot_real, target_real):
            raise PathSafetyError(
                f"refusing to create output dir enclosing protected path {prot}: {out_dir}"
            )

    if out_dir.exists():
        raise PathSafetyError(
            f"output directory already exists (exclusive creation required, no overwrite): {out_dir}"
        )

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        out_dir.mkdir(exist_ok=False)
    except FileExistsError as exc:
        raise PathSafetyError(
            f"output directory already exists (race detected): {out_dir}"
        ) from exc
    return Path(os.path.realpath(str(out_dir)))


class OutputBudget:
    """Tracks cumulative bytes published in an analysis run."""

    def __init__(self, max_bytes: int = MAX_OUTPUT_BYTES_PER_RUN) -> None:
        self.max_bytes = max_bytes
        self.used_bytes = 0

    def reserve(self, size_bytes: int) -> None:
        if self.used_bytes + size_bytes > self.max_bytes:
            raise ResourceLimitError(
                f"output byte quota exceeded ({self.used_bytes + size_bytes} > {self.max_bytes})"
            )
        self.used_bytes += size_bytes


def publish_bytes_exclusive(
    root: Path,
    relative: Path,
    data: bytes,
    *,
    budget: OutputBudget | None = None,
) -> dict[str, Any]:
    """Publish a file atomically via exclusive .part staging + fsync + hard link."""
    if budget is not None:
        budget.reserve(len(data))

    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")

    try:
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        raise
    except OSError:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise

    try:
        os.link(temporary, target)
    except OSError:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise

    retained_staging: str | None = None
    try:
        temporary.unlink()
    except OSError as exc:
        retained_staging = str(relative.with_name(relative.name + ".part")).replace(os.sep, "/")
        print(
            f"warning: failed to remove staging {temporary.name} after publishing {target.name}: {exc}",
            file=sys.stderr,
        )

    record: dict[str, Any] = {
        "path": str(relative).replace(os.sep, "/"),
        "sha256": sha256_bytes(data),
        "bytes": len(data),
    }
    if retained_staging is not None:
        record["retained_staging"] = retained_staging
    return record


def parse_riff_wav_header(raw: bytes) -> tuple[dict[str, Any], int, int, tuple[RiffChunkInfo, ...]]:
    """Parse RIFF/WAVE chunk structure dynamically (supports fact, LIST, JUNK, EXTENSIBLE)."""
    if len(raw) < 12:
        raise WavFormatError("file too short to be a valid RIFF/WAVE container")
    if raw[0:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise WavFormatError("missing RIFF/WAVE header magic")

    declared_riff_end = min(len(raw), 8 + struct.unpack_from("<I", raw, 4)[0])
    pos = 12
    chunks: list[RiffChunkInfo] = []
    fmt_info: dict[str, Any] | None = None
    data_offset: int | None = None
    data_size: int | None = None

    while pos + 8 <= declared_riff_end:
        cid_bytes = raw[pos : pos + 4]
        csz = struct.unpack_from("<I", raw, pos + 4)[0]
        payload_start = pos + 8
        payload_end = payload_start + csz
        if payload_end > len(raw):
            raise WavFormatError(
                f"RIFF chunk {cid_bytes!r} at offset {pos} extends beyond EOF "
                f"({payload_end} > {len(raw)})"
            )
        cid = cid_bytes.decode("ascii", errors="replace")
        chunks.append(RiffChunkInfo(chunk_id=cid, offset=pos, size=csz))

        if cid == "fmt ":
            if csz < 16:
                raise WavFormatError(f"fmt chunk too small ({csz} bytes)")
            fmt_tag, channels, sample_rate, byte_rate, block_align, bits_per_sample = (
                struct.unpack_from("<HHIIHH", raw, payload_start)
            )
            effective_tag = fmt_tag
            if fmt_tag == 0xFFFE:
                if csz < 40:
                    raise WavFormatError(
                        f"WAVE_FORMAT_EXTENSIBLE fmt chunk too small ({csz} bytes)"
                    )
                subformat_guid = raw[payload_start + 24 : payload_start + 40]
                if subformat_guid == GUID_PCM:
                    effective_tag = 1
                elif subformat_guid == GUID_IEEE_FLOAT:
                    effective_tag = 3
                else:
                    raise WavFormatError(
                        f"unsupported WAVE_FORMAT_EXTENSIBLE subformat GUID: {subformat_guid.hex()}"
                    )
            fmt_info = {
                "wav_format_tag": fmt_tag,
                "effective_format_tag": effective_tag,
                "channels": channels,
                "sample_rate_hz": sample_rate,
                "byte_rate": byte_rate,
                "block_align": block_align,
                "bits_per_sample": bits_per_sample,
            }
        elif cid == "data":
            if data_offset is not None:
                raise WavFormatError("duplicate data chunk in WAV container")
            data_offset = payload_start
            data_size = csz

        pos = payload_end + (csz & 1)

    if fmt_info is None:
        raise WavFormatError("missing fmt chunk in WAV container")
    if data_offset is None or data_size is None:
        raise WavFormatError("missing data chunk in WAV container")
    if fmt_info["channels"] <= 0 or fmt_info["sample_rate_hz"] <= 0:
        raise WavFormatError("invalid channels or sample_rate in fmt chunk")

    return fmt_info, data_offset, data_size, tuple(chunks)


def load_wav_lossless(
    path: Path,
    *,
    max_input_bytes: int = MAX_INPUT_WAV_BYTES,
) -> WavData:
    """Load PCM/Float WAV without clipping, normalizing, resampling, or downmixing."""
    if not path.is_file():
        raise FileNotFoundError(f"WAV file not found: {path}")
    file_size = path.stat().st_size
    if file_size > max_input_bytes:
        raise ResourceLimitError(
            f"WAV file {path} exceeds max_input_wav_bytes ({file_size} > {max_input_bytes})"
        )

    raw = path.read_bytes()
    fmt, data_offset, data_size, chunks = parse_riff_wav_header(raw)
    payload = raw[data_offset : data_offset + data_size]

    channels = int(fmt["channels"])
    sample_rate = int(fmt["sample_rate_hz"])
    bits = int(fmt["bits_per_sample"])
    eff_tag = int(fmt["effective_format_tag"])
    block_align = int(fmt["block_align"])
    expected_align = channels * (bits // 8)
    if block_align != expected_align or block_align <= 0:
        raise WavFormatError(
            f"inconsistent block_align={block_align} for channels={channels}, bits={bits}"
        )
    if data_size % block_align != 0:
        raise WavFormatError(
            f"data chunk size ({data_size}) is not a multiple of block_align ({block_align})"
        )

    sample_frames = data_size // block_align
    raw_int: np.ndarray | None = None
    int_min: int | None = None
    int_max: int | None = None

    if eff_tag == 1 and bits == 16:
        sample_format = "pcm_s16le"
        is_float = False
        raw_i16 = np.frombuffer(payload, dtype="<i2").reshape((sample_frames, channels)).copy()
        raw_int = raw_i16
        int_min = -32768
        int_max = 32767
        samples_f64 = raw_i16.astype(np.float64) / 32768.0
    elif eff_tag == 3 and bits == 32:
        sample_format = "pcm_f32le"
        is_float = True
        raw_f32 = np.frombuffer(payload, dtype="<f4").reshape((sample_frames, channels))
        samples_f64 = raw_f32.astype(np.float64, copy=True)
    elif eff_tag == 3 and bits == 64:
        sample_format = "pcm_f64le"
        is_float = True
        samples_f64 = np.frombuffer(payload, dtype="<f8").reshape((sample_frames, channels)).copy()
    elif eff_tag == 1 and bits == 32:
        sample_format = "pcm_s32le"
        is_float = False
        raw_i32 = np.frombuffer(payload, dtype="<i4").reshape((sample_frames, channels)).copy()
        raw_int = raw_i32
        int_min = -(1 << 31)
        int_max = (1 << 31) - 1
        samples_f64 = raw_i32.astype(np.float64) / float(1 << 31)
    elif eff_tag == 1 and bits == 24:
        sample_format = "pcm_s24le"
        is_float = False
        if sample_frames == 0:
            raw_i32 = np.zeros((0, channels), dtype=np.int32)
        else:
            b = np.frombuffer(payload, dtype=np.uint8).reshape((-1, 3))
            # Sign-extend 24-bit little-endian signed integer into int32
            vals = (
                b[:, 0].astype(np.int32)
                | (b[:, 1].astype(np.int32) << 8)
                | (b[:, 2].astype(np.int32) << 16)
            )
            vals = np.where(vals >= (1 << 23), vals - (1 << 24), vals)
            raw_i32 = vals.reshape((sample_frames, channels))
        raw_int = raw_i32
        int_min = -(1 << 23)
        int_max = (1 << 23) - 1
        samples_f64 = raw_i32.astype(np.float64) / float(1 << 23)
    else:
        # Fallback read via soundfile for uncommon PCM encodings (e.g. PCM_U8)
        try:
            info = sf.info(str(path))
            arr, sr_sf = sf.read(str(path), dtype="float64", always_2d=True)
        except Exception as exc:
            raise WavFormatError(
                f"unsupported WAV encoding format_tag={eff_tag}, bits={bits}: {exc}"
            ) from exc
        if sr_sf != sample_rate or arr.shape != (sample_frames, channels):
            raise WavFormatError("soundfile fallback geometry mismatch with RIFF header")
        sample_format = info.subtype.lower()
        is_float = eff_tag == 3
        samples_f64 = arr

    return WavData(
        path=path,
        file_bytes=len(raw),
        sha256_file=sha256_bytes(raw),
        sha256_pcm=sha256_bytes(payload),
        sample_rate_hz=sample_rate,
        channels=channels,
        bits_per_sample=bits,
        wav_format_tag=int(fmt["wav_format_tag"]),
        effective_format_tag=eff_tag,
        sample_format=sample_format,
        is_floating_point=is_float,
        integer_min_value=int_min,
        integer_max_value=int_max,
        sample_frames=sample_frames,
        duration_secs=sample_frames / float(sample_rate),
        data_chunk_offset=data_offset,
        data_chunk_size=data_size,
        riff_chunks=chunks,
        samples_f64=samples_f64,
        raw_int=raw_int,
    )
