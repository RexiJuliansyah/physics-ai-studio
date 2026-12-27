"""Bounded input loading and provenance checks for AV comparisons."""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

import numpy as np

from scripts.av_lab.event_align import analyze_component_energy_group
from scripts.av_lab.wav_io import (
    REPO_ROOT,
    PathSafetyError,
    WavFormatError,
    load_wav_lossless,
    parse_riff_wav_header,
    resolve_safe_relative_path,
    sha256_file,
)

MIB = 1024 * 1024
MAX_INDEX_BYTES = 16 * MIB
MAX_TIMELINE_BYTES = 32 * MIB
MAX_RECORD_BYTES = MIB
MAX_RECORDS = 100_000
MAX_WAV_BYTES = 256 * MIB
MAX_MP4_BYTES = 512 * MIB
MAX_PRODUCTION_FRAMES = 5_400
RECONSTRUCTION_TOLERANCE = 1e-6
FRAME_KINDS = {"base", "hold", "pre_shatter_hold", "shatter", "interpolated"}
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_DEVICE = re.compile(r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|COM[1-9¹²³]|LPT[1-9¹²³])\Z", re.I)


class InvalidInput(ValueError):
    """Malformed descriptor, unsupported contract or unsafe path."""


class IntegrityError(InvalidInput):
    """The supplied artifact bytes do not satisfy their provenance or format."""


class Unavailable(ValueError):
    """Evidence is absent, incomplete or exceeds a resource bound."""


def _valid_part(part: str) -> bool:
    return (
        bool(part)
        and part not in (".", "..")
        and part[-1] not in ". "
        and not any(c in part for c in ':*?"<>|')
        and not any(ord(c) < 32 for c in part)
        and not _DEVICE.fullmatch(part.split(".", 1)[0].rstrip(" "))
    )


def _no_reparse(path: Path) -> None:
    for component in (*reversed(path.parents), path):
        try:
            info = component.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise InvalidInput(f"symlink or reparse point rejected: {component}")


def local_path(value: str | Path, base: Path) -> Path:
    """Resolve an operator-specified local path, checking reparse points first."""
    if not isinstance(value, (str, Path)):
        raise InvalidInput("local path must be a string")
    raw = str(value)
    if not raw or raw.startswith(("\\\\", "//", "\\")):
        raise InvalidInput(f"invalid local path: {raw!r}")
    win = PureWindowsPath(raw)
    native = Path(raw.replace("\\", os.sep))
    if win.drive and (not native.is_absolute() or not re.fullmatch(r"[A-Za-z]:", win.drive)):
        raise InvalidInput(f"invalid local drive path: {raw!r}")
    _, _, suffix = raw.partition(":") if win.drive else ("", "", raw)
    components = re.split(r"[/\\]", suffix.lstrip("/\\"))
    if raw != "." and any(not _valid_part(part) for part in components):
        raise InvalidInput(f"invalid local path: {raw!r}")
    path = (base / native).absolute()
    _no_reparse(path)
    return path.resolve(strict=False)


def safe_path(root: Path, relative: str | Path) -> Path:
    """Return a manifest-relative local path without traversal or aliasing."""
    if not isinstance(relative, (str, Path)):
        raise InvalidInput("manifest path must be a string")
    parts = re.split(r"[/\\]", str(relative))
    if not all(_valid_part(part) for part in parts):
        raise InvalidInput(f"unsafe manifest path: {relative!r}")
    joined = root.absolute().joinpath(*parts)
    _no_reparse(joined)
    try:
        return resolve_safe_relative_path(root, Path(*parts))
    except PathSafetyError as exc:
        raise InvalidInput(str(exc)) from exc


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise InvalidInput(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise InvalidInput(f"non-finite JSON number: {value}")
    return result


def strict_loads(raw: str | bytes):
    """Reject duplicate keys, NaN, infinity, overflow and non-UTF-8 JSON."""
    try:
        source = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        return json.loads(
            source, object_pairs_hook=_unique_object, parse_float=_finite_float,
            parse_constant=_finite_float,
        )
    except (ValueError, RecursionError) as exc:
        raise InvalidInput(f"invalid strict JSON: {exc}") from exc


def _bounded_file(path: Path, maximum: int, *, declared: bool = False) -> int:
    _no_reparse(path)
    try:
        info = path.stat()
    except FileNotFoundError as exc:
        error = IntegrityError if declared else Unavailable
        raise error(f"missing artifact: {path}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise InvalidInput(f"expected a regular file: {path}")
    if info.st_size > maximum:
        raise Unavailable(f"{path.name} exceeds the {maximum}-byte input limit")
    return info.st_size


def strict_json(path: Path):
    _bounded_file(path, MAX_INDEX_BYTES)
    with path.open("rb") as stream:
        raw = stream.read(MAX_INDEX_BYTES + 1)
    if len(raw) > MAX_INDEX_BYTES:
        raise Unavailable(f"{path.name} exceeds the JSON index limit")
    return strict_loads(raw)


def _object(value, field: str) -> dict:
    if not isinstance(value, dict):
        raise InvalidInput(f"{field} must be an object")
    return value


def _list(value, field: str) -> list:
    if not isinstance(value, list):
        raise InvalidInput(f"{field} must be an array")
    return value


def _uint(value, field: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise InvalidInput(f"{field} must be an integer >= {minimum}")
    return value


def digest_value(value, label: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise InvalidInput(f"{label} must be a lowercase SHA-256")
    return value


def read_jsonl(path: Path) -> list[dict]:
    size = _bounded_file(path, MAX_TIMELINE_BYTES)
    result = []
    offset = 0
    with path.open("rb") as stream:
        while raw := stream.readline(MAX_RECORD_BYTES + 1):
            offset += len(raw)
            if len(raw) > MAX_RECORD_BYTES or offset > MAX_TIMELINE_BYTES or len(result) == MAX_RECORDS:
                raise Unavailable(f"{path.name} exceeds JSONL read limits")
            result.append(_object(strict_loads(raw), path.name))
    if offset != size:
        raise IntegrityError(f"{path.name} changed while reading")
    return result


def _signature(path: Path) -> tuple[int, int, int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def checked_sha256(path: Path, maximum: int = MAX_MP4_BYTES) -> str:
    _bounded_file(path, maximum)
    before = _signature(path)
    result = sha256_file(path)
    _no_reparse(path)
    if before != _signature(path):
        raise IntegrityError(f"{path.name} changed while hashing")
    return result


def _file_limit(path: Path) -> int:
    return {
        ".wav": MAX_WAV_BYTES, ".json": MAX_INDEX_BYTES, ".jsonl": MAX_TIMELINE_BYTES,
        ".rgba": 1920 * 1080 * 4,
    }.get(path.suffix.lower(), MAX_MP4_BYTES)


def file_record(root: Path, relative: str | Path, entry: dict) -> Path:
    path = safe_path(root, relative)
    entry = _object(entry, "artifact entry")
    size = _bounded_file(path, _file_limit(path), declared=True)
    expected_size = entry.get("bytes")
    if expected_size is not None and size != _uint(expected_size, "artifact bytes"):
        raise IntegrityError(f"size mismatch: {path}")
    expected = digest_value(entry.get("sha256", entry.get("sha256_file")), str(path))
    if checked_sha256(path, _file_limit(path)) != expected:
        raise IntegrityError(f"SHA-256 mismatch: {path}")
    return path


def _inventory(root: Path, relative: str | None) -> tuple[dict, str | None]:
    if relative is None:
        return {}, None
    path = safe_path(root, relative)
    data = _object(strict_json(path), str(path))
    if len(data) > MAX_RECORDS:
        raise Unavailable(f"too many artifact inventory entries in {path}")
    found = {}
    for name, entry in data.items():
        record = {"sha256": entry} if isinstance(entry, str) else entry
        artifact = file_record(root, name, record)
        if artifact in found:
            raise IntegrityError(f"duplicate inventory artifact: {name}")
        found[artifact] = record.get("sha256", record.get("sha256_file"))
    return found, checked_sha256(path, MAX_INDEX_BYTES)


def _existing_inventory(root: Path, value: str | None) -> tuple[dict, str | None]:
    default = safe_path(root, "checksums.json")
    return _inventory(root, value if value is not None else ("checksums.json" if default.is_file() else None))


def _object_manifest(path: Path, version: str) -> dict:
    document = _object(strict_json(path), str(path))
    if type(document.get(version)) is not int or document[version] != 1:
        raise InvalidInput(f"unsupported or absent {version}: {path}")
    status = document.get("status")
    if status in ("PARTIAL", "FAILED"):
        raise Unavailable(f"source is {status}: {path}")
    if status != "COMPLETE":
        raise InvalidInput(f"unknown package status: {path}")
    if any(document.get(field) for field in ("retained_staging_files", "errors_and_truncation", "errors")):
        raise IntegrityError(f"COMPLETE package reports errors or retained staging: {path}")
    return document


def _recorded_name(value: str) -> str:
    return os.path.normcase(value.replace("\\", "/")).replace("\\", "/").rstrip("/")


def _relocations(value, base: Path) -> dict[str, Path]:
    return {
        _recorded_name(recorded): local_path(actual, base)
        for recorded, actual in _object(value, "relocations").items()
    }


def _recorded_path(value, actual: Path, relocations: dict, *relative_bases: Path) -> bool:
    """Match provenance strings without opening files through legacy paths."""
    if not isinstance(value, str):
        return False
    recorded = _recorded_name(value)
    if recorded == _recorded_name(str(actual)):
        return True
    for old_root, local in sorted(relocations.items(), key=lambda item: -len(item[0])):
        if recorded == old_root:
            return actual == local
        if recorded.startswith(old_root + "/"):
            return actual == safe_path(local, recorded[len(old_root) + 1:])
    if not recorded.startswith("/") and not PureWindowsPath(recorded).drive:
        return any(recorded == _recorded_name(str(actual.relative_to(root)))
                   for root in relative_bases if actual.is_relative_to(root))
    return False


def _require_recorded_path(value, path: Path, relocations: dict, *bases: Path) -> None:
    if not _recorded_path(value, path, relocations, *bases):
        raise IntegrityError(f"recorded path {value!r} does not identify {path}; declare relocation explicitly")


@dataclass(frozen=True)
class WavEvidence:
    path: Path
    file_bytes: int
    sha256_file: str
    sha256_pcm: str
    channels: int
    sample_rate_hz: int
    sample_frames: int
    sample_format: str
    data_chunk_offset: int
    data_chunk_size: int
    channel_mask: int | None


def _hash_range(source, offset: int, size: int) -> str:
    digest = hashlib.sha256()
    for cursor in range(offset, offset + size, 256 * 1024):
        digest.update(source[cursor : min(cursor + 256 * 1024, offset + size)])
    return digest.hexdigest()


def wav_evidence(path: Path, entry: dict | None = None) -> WavEvidence:
    """Reuse RIFF parsing and hash the selected data chunk without decoding it."""
    byte_count = _bounded_file(path, MAX_WAV_BYTES, declared=entry is not None)
    before = _signature(path)
    if byte_count < 12:
        raise IntegrityError(f"truncated WAV: {path}")
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as raw:
        try:
            fmt, offset, size, chunks = parse_riff_wav_header(raw)
        except WavFormatError as exc:
            raise IntegrityError(f"invalid WAV: {path}: {exc}") from exc
        formats = {(1, 16): "pcm_s16le", (1, 24): "pcm_s24le", (1, 32): "pcm_s32le",
                   (3, 32): "pcm_f32le", (3, 64): "pcm_f64le"}
        sample_format = formats.get((fmt["effective_format_tag"], fmt["bits_per_sample"]))
        block = fmt["channels"] * (fmt["bits_per_sample"] // 8)
        if (
            sample_format is None or fmt["channels"] not in (1, 2) or block != fmt["block_align"]
            or int.from_bytes(raw[4:8], "little") + 8 != byte_count
            or size % block or fmt["byte_rate"] != fmt["sample_rate_hz"] * block
        ):
            raise IntegrityError(f"invalid or unsupported WAV format: {path}")
        format_chunks = [chunk for chunk in chunks if chunk.chunk_id == "fmt "]
        if len(format_chunks) != 1:
            raise IntegrityError(f"WAV needs exactly one fmt chunk: {path}")
        mask_offset = format_chunks[0].offset + 28
        channel_mask = int.from_bytes(raw[mask_offset : mask_offset + 4], "little") if fmt["wav_format_tag"] == 0xfffe else None
        wav = WavEvidence(path, byte_count, _hash_range(raw, 0, byte_count),
                          _hash_range(raw, offset, size), fmt["channels"], fmt["sample_rate_hz"],
                          size // block, sample_format, offset, size, channel_mask)
    _no_reparse(path)
    if before != _signature(path):
        raise IntegrityError(f"WAV changed while hashing: {path}")
    if entry is not None:
        actual = {
            "sha256_file": wav.sha256_file, "sha256_pcm": wav.sha256_pcm, "bytes": byte_count,
            "pcm_bytes": size, "channels": wav.channels, "sample_rate": wav.sample_rate_hz,
            "sample_frames": wav.sample_frames, "sample_format": wav.sample_format,
        }
        if not all(entry.get(key) == actual[key] for key in ("sha256_file", "sha256_pcm", "bytes")):
            raise IntegrityError(f"WAV container or PCM identity mismatch: {path}")
        if any(key in entry and entry[key] != observed for key, observed in actual.items()):
            raise IntegrityError(f"WAV sample metadata mismatch: {path}")
    return wav


def _raw_frames(root: Path, records, width: int, height: int, start: int, end: int) -> dict:
    frames = {}
    entries = _list(records, "raw frame entries")
    if len(entries) > 16:
        raise IntegrityError("capture/preview view declares more than 16 raw samples")
    for entry in entries:
        entry = _object(entry, "raw frame")
        frame = _uint(entry.get("output_frame"), "raw output frame")
        if frame in frames or not start <= frame <= end:
            raise IntegrityError(f"duplicate or out-of-range raw frame {frame}")
        if (
            (entry.get("width"), entry.get("height"), entry.get("row_stride")) != (width, height, width * 4)
            or entry.get("pixel_format", entry.get("format")) != "rgba8"
            or entry.get("row_layout") != "tightly packed top-to-bottom"
        ):
            raise IntegrityError(f"raw frame geometry or stage mismatch at {frame}")
        path = file_record(root, entry.get("path"), entry)
        if path.stat().st_size != width * height * 4:
            raise IntegrityError(f"raw RGBA byte length mismatch at {frame}")
        frames[frame] = path
    return frames


def _counted_window(start, end, count, maximum: int, evidence: str) -> tuple[int, int]:
    start = _uint(start, evidence + " start")
    end = _uint(end, evidence + " end")
    count = _uint(count, evidence + " count", minimum=1)
    if count > maximum:
        raise Unavailable(f"{evidence} exceeds {maximum} frames")
    if end - start + 1 != count:
        raise IntegrityError(f"inconsistent {evidence} window")
    return start, end


def normalize_provenance(manifest: dict | None, file_values: dict, path: Path | None) -> dict:
    """Normalize M7.0A.4 or explicit build provenance JSON with optional capture manifest."""
    argv = file_values.get("argv")
    profile = file_values.get("build_profile")
    if profile is None and isinstance(argv, list) and argv[:2] == ["cargo", "build"]:
        profile = "release" if "--release" in argv else "debug"
    target = file_values.get("target")
    if target is None and isinstance(file_values.get("rustc"), str):
        match = re.search(r"^host: (\S+)$", file_values["rustc"], re.MULTILINE)
        target = match.group(1) if match else None
    renderer = _object(manifest.get("renderer"), "renderer provenance") if manifest is not None else {}
    executable = file_values.get("executable_sha256", file_values.get("sha256"))
    if executable is not None:
        digest_value(executable, "build executable")
    for field in ("adapter", "backend", "driver"):
        if field in renderer and field in file_values and renderer[field] != file_values[field]:
            raise IntegrityError(f"declared build and capture disagree on renderer {field}")
    return {
        **file_values,
        "provenance_path": str(path) if path else None,
        "provenance_sha256": checked_sha256(path, MAX_INDEX_BYTES) if path else None,
        "executable_sha256": executable, "build_profile": profile, "target": target,
        "source_commit": file_values.get("source_commit", file_values.get("commit")),
        "runtime_git_commit": manifest.get("source_commit") if manifest is not None else file_values.get("runtime_git_commit"),
        "runtime_git_dirty": manifest.get("source_dirty") if manifest is not None else file_values.get("runtime_git_dirty"),
        "adapter": renderer.get("adapter", file_values.get("adapter")),
        "backend": renderer.get("backend", file_values.get("backend")),
        "driver": renderer.get("driver", file_values.get("driver")),
        "ffmpeg_version": (manifest.get("ffmpeg_version") if manifest is not None else file_values.get("ffmpeg_version")),
    }


def _provenance(manifest: dict, file_values: dict, path: Path | None) -> dict:
    return normalize_provenance(manifest, file_values, path)


def _external_identities(spec, base: Path) -> dict:
    identities = {}
    for recorded, entry in _object(spec, "external_assets").items():
        entry = _object(entry, "external asset binding")
        path = local_path(entry.get("path"), base)
        if "inventory" in entry:
            entries, _ = _inventory(path, entry["inventory"])
            inventory_path = safe_path(path, entry["inventory"])
            actual = set()
            for directory, children, files in path.walk():
                for name in (*children, *files):
                    node = safe_path(path, (directory / name).relative_to(path))
                    if node.is_file() and node != inventory_path:
                        actual.add(node)
                    if len(actual) > MAX_RECORDS:
                        raise Unavailable(f"external asset directory exceeds the inventory limit: {path}")
            if not entries or set(entries) != actual:
                raise IntegrityError(f"external asset inventory does not cover directory: {path}")
            identities[recorded] = {"files": {key.relative_to(path).as_posix(): value for key, value in entries.items()}}
        else:
            expected = digest_value(entry.get("sha256"), recorded)
            if checked_sha256(path) != expected:
                raise IntegrityError(f"external asset hash mismatch: {path}")
            identities[recorded] = {"sha256": expected}
    return identities


def _semantic_fields(config: dict, manifest: dict, spec: dict, base: Path) -> dict:
    identities = _external_identities(spec.get("external_assets", {}), base)
    needed = []

    def normalize(obj):
        if isinstance(obj, list):
            return [normalize(item) for item in obj]
        if not isinstance(obj, dict):
            return obj
        result = {}
        for key, value in obj.items():
            if key in ("bgm_path", "voice_bank_dir", "script_path") and value is not None:
                if key == "script_path" and obj.get("script_source"):
                    result[key] = {"embedded_script_source": True}
                elif isinstance(value, str) and value in identities:
                    result[key] = {"external_content": identities[value]}
                else:
                    needed.append(key)
                    result[key] = value
            else:
                result[key] = normalize(value)
        return result

    requested = _object(manifest.get("export_settings"), "capture export_settings")
    effective = _object(manifest.get("effective_export_settings"), "capture effective_export_settings")
    result = {"config": normalize(config), "export_settings": normalize(requested),
              "effective_export_settings": normalize(effective)}
    if needed:
        raise Unavailable("missing verified external identities: " + ", ".join(sorted(set(needed))))
    return result


def _package(value, base: Path, default_manifest: str, schema: str) -> dict:
    spec = value if isinstance(value, dict) else {"root": value}
    root = local_path(spec.get("root"), base)
    path = safe_path(root, spec.get("manifest", default_manifest))
    inventory, inventory_hash = _existing_inventory(root, spec.get("inventory"))
    manifest = _object_manifest(path, schema)
    prov = {}
    if spec.get("provenance"):
        prov_path = local_path(spec["provenance"], base)
        prov_doc = _object(strict_json(prov_path), "package build provenance")
        fake_manifest = {"renderer": manifest.get("current_renderer") or {}} if "current_renderer" in manifest else None
        prov = normalize_provenance(fake_manifest, prov_doc, prov_path)
    return {"root": root, "manifest": manifest,
            "manifest_sha256": checked_sha256(path, MAX_INDEX_BYTES),
            "manifest_path": path, "inventory": inventory, "inventory_sha256": inventory_hash,
            "provenance": prov, "used_paths": {path}}


def _check_entry(package: dict, entry: dict, relative_key: str = "path") -> Path:
    entry = _object(entry, "manifest artifact entry")
    path = file_record(package["root"], entry.get(relative_key), entry)
    package["used_paths"].add(path)
    return path


def _capture_binding(package: dict, side: dict, relocations: dict) -> None:
    doc = package["manifest"]
    source = _object(doc.get("source_capture"), "preview source capture")
    manifest = side["manifest"]
    _require_recorded_path(source.get("path"), side["capture"], relocations, REPO_ROOT)
    fingerprint = source.get("configuration_fingerprint")
    if isinstance(fingerprint, dict):
        fingerprint = fingerprint.get("value")
    expected = {
        "manifest_sha256": side["capture_manifest_sha256"], "capture_schema_version": 1,
        "source_state_hash": manifest["result"]["final_state_hash"],
        "source_pcm_sha256": side["pcm"].sha256_pcm if side["pcm"] else None,
    }
    if any(source.get(key) != value for key, value in expected.items()):
        raise IntegrityError("preview does not bind to the corresponding source capture and payload")
    if (source.get("seed", source.get("effective_seed")) != manifest.get("effective_seed")
            or fingerprint != manifest["configuration_fingerprint"]["value"]):
        raise IntegrityError("preview source configuration fingerprint or seed mismatch")
    replay = _object(doc.get("replay_verification"), "replay_verification")
    if any(replay.get(field) is not True for field in (
        "simulation_hashes_matched", "events_matched", "presentation_timeline_matched"
    )):
        raise IntegrityError("source capture replay parity is not verified")
    if side["pcm"]:
        result_key = "mastered_sfx_pcm_matched" if "preview_schema_version" in doc else "full_mastered_sfx_pcm_matched"
        if replay.get(result_key) is not True or replay.get("current_pcm_sha256") != expected["source_pcm_sha256"]:
            raise IntegrityError("preview PCM replay parity does not bind to the capture PCM")


def _selection(package: dict, side: dict) -> dict:
    selection = _object(package["manifest"].get("selection"), "preview selection")
    runner_id = selection.get("runner_id")
    runners = [entry for entry in side["config"].get("contestants", []) if entry.get("id") == runner_id]
    if len(runners) != 1:
        raise IntegrityError(f"unknown or ambiguous occurrence runner: {runner_id}")
    runner = runners[0]
    weapon = _object(runner.get("weapon"), "resolved weapon")
    role = str(runner.get("role", "normal")).replace("_", "").lower()
    observed_role = str(selection.get("role", "")).replace("_", "").lower()
    key = (selection.get("source_index"), selection.get("original_event_ordinal"))
    matches = [
        row for row in side["events"]
        if (row.get("source_index"), row.get("original_event_ordinal")) == key
    ]
    if len(matches) != 1:
        raise IntegrityError("preview selection activation is not uniquely present in source capture")
    row = matches[0]
    event = row.get("event", {})
    if (
        weapon.get("id") != selection.get("weapon_id") or role != observed_role
        or event.get("kind") != "ultimate_activated" or event.get("runner_id") != runner_id
        or row.get("simulation_tick") != selection.get("simulation_tick")
        or row.get("activation_ordinal") != selection.get("activation_ordinal")
    ):
        raise IntegrityError("preview occurrence does not match source event, runner, weapon or role")
    snapshots = [s for s in side["simulation"] if s.get("source_index") == key[0]]
    if len(snapshots) != 1 or snapshots[0].get("state_hash_sha256") != selection.get("state_hash"):
        raise IntegrityError("preview occurrence state hash does not match source tick")
    matching_effects = [
        entry["effect"] for entry in snapshots[0].get("signature_effects", [])
        if entry.get("effect", {}).get("runner_id") == runner_id and entry.get("activation_ordinal") == row.get("activation_ordinal")
    ]
    if len(matching_effects) != 1 or (
        matching_effects[0].get("kind") != selection.get("signature_kind")
        or matching_effects[0].get("empowered") != selection.get("empowered_at_activation")
    ):
        raise IntegrityError("preview Signature kind or empowered occurrence state mismatch")
    return selection


def _load_vfx(value, base: Path, side: dict, relocations: dict) -> dict:
    package = _package(value, base, "preview-manifest.json", "preview_schema_version")
    doc = package["manifest"]
    _capture_binding(package, side, relocations)
    _selection(package, side)
    if doc.get("source_audio_route") != side["manifest"]["effective_export_settings"].get("audio_routing"):
        raise IntegrityError("VFX preview source audio route differs from the capture")
    views = {}
    for key in ("current_match", "diagnostic"):
        view = doc.get(key)
        if view is None and key == "diagnostic":
            continue
        view = _object(view, key)
        span = _list(view.get("frame_range_global"), key + " frame range")
        if len(span) != 2:
            raise InvalidInput("preview range requires first and last frames")
        start, end = _counted_window(*span, view.get("frame_count"), 300, "VFX preview")
        width, height = view.get("width"), view.get("height")
        if (
            end >= side["manifest"]["result"]["output_frames"] or view.get("fps") != 60
            or (view.get("aspect"), width, height) not in (("Vertical9x16", 1080, 1920), ("Widescreen16x9", 1920, 1080))
            or view.get("audio") != "none"
        ):
            raise IntegrityError(f"unexpected preview interval, geometry or audio contract: {key}")
        video = _check_entry(package, view)
        frames = _raw_frames(package["root"], view.get("frames"), width, height, start, end)
        package["used_paths"].update(frames.values())
        views[key] = {"path": video, "manifest": view, "frames": frames}
    match = views["current_match"]["manifest"]
    if "diagnostic" in views and views["diagnostic"]["manifest"]["frame_range_global"] != match["frame_range_global"]:
        raise IntegrityError("VFX match and diagnostic windows differ")
    coverage = _object(doc.get("coverage"), "VFX coverage")
    if (
        (coverage.get("first_global_frame"), coverage.get("last_global_frame")) != tuple(match["frame_range_global"])
        or coverage.get("local_frame_count") != match["frame_count"]
        or sum(len(view["frames"]) for view in views.values()) != doc.get("raw_rgba_frames_written")
        or sum(len(view["frames"]) for view in views.values()) > 16
    ):
        raise IntegrityError("VFX view metadata differs from coverage or raw inventory")
    tiles_entry = _object(doc.get("visual_artifacts"), "VFX visual artifact index")
    tiles = _object(strict_json(_check_entry(package, tiles_entry)), "VFX tiles document")
    contents = _object(tiles_entry.get("contents"), "VFX embedded artifact index")
    if tiles != contents:
        raise IntegrityError("VFX tiles document differs from its embedded index")
    presentation = {row["output_frame"]: row for row in side["presentation"] if row.get("kind") in FRAME_KINDS}
    for image in _list(contents.get("images"), "VFX image list"):
        _check_entry(package, image)
    for sheet in _list(contents.get("sheets"), "VFX sheet list"):
        _check_entry(package, _object(sheet, "VFX sheet").get("artifact"))
        for tile in _list(sheet.get("tiles"), "VFX sheet tiles"):
            tile = _object(tile, "VFX sheet tile")
            view = views.get("current_match" if tile.get("view") == "match" else tile.get("view"))
            frame = tile.get("global_frame")
            mapping = presentation.get(frame)
            presented = _object(tile.get("presentation"), "VFX tile presentation")
            if view is None or mapping is None or (
                presented.get("source_index"), presented.get("subframe"), presented.get("presentation_kind")
            ) != (mapping.get("source_index"), mapping.get("subframe"), mapping.get("kind")):
                raise IntegrityError("VFX sheet references the wrong production presentation frame")
            if tile.get("local_frame") != frame - view["manifest"]["frame_range_global"][0]:
                raise IntegrityError("VFX tile references the wrong local preview frame")
            source = tile.get("pixel_source")
            if source == "raw_rgba":
                raw = next((entry for entry in view["manifest"]["frames"] if entry["output_frame"] == frame), None)
                digest = raw["sha256"] if raw else None
            elif source == "decoded_h264":
                digest = view["manifest"]["sha256"]
            else:
                raise IntegrityError("unrecognized VFX pixel source")
            if digest is None or tile.get("source_sha256") != digest:
                raise IntegrityError("VFX tile pixel provenance mismatch")
    package["views"] = views
    return package


def _wav_entries(doc: dict):
    artifacts = _object(doc.get("artifacts"), "SFX artifacts")
    for role, entry in artifacts.items():
        if role in ("recipes", "components"):
            for record in _list(entry, "SFX " + role):
                yield "recipe_voice" if role == "recipes" else "recipe_component", record
        elif role == "recipe_voice" and entry is not None:
            if entry not in _list(artifacts.get("recipes"), "SFX recipes"):
                raise IntegrityError("standalone recipe alias does not match its recipe catalog entry")
        elif isinstance(entry, dict) and isinstance(entry.get("path"), str) and entry["path"].lower().endswith(".wav"):
            yield "recipe_audition_mastered" if role == "audition_mastered" else role, entry
    for role, entry in _object(doc.get("stems", {}), "SFX stems").items():
        yield "stem_" + role, entry
    for entry in _list(doc.get("emitted_voices", []), "SFX emitted voices"):
        yield "emitted_voice", entry
    for entry in _list(doc.get("components", []), "SFX emitted components"):
        yield "emitted_component", entry


def _capture_slice(wav: WavEvidence, start: int, count: int) -> str:
    before = _signature(wav.path)
    _no_reparse(wav.path)
    with wav.path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as raw:
        result = _hash_range(raw, wav.data_chunk_offset + start * 4, count * 4)
    if before != _signature(wav.path):
        raise IntegrityError("capture PCM changed during slice verification")
    return result


def _float_wav(record: dict) -> np.ndarray:
    evidence = record["evidence"]
    if evidence.sample_format != "pcm_f32le" or evidence.sample_frames > 600 * 800:
        raise Unavailable(f"unsupported reconstruction buffer: {evidence.path.name}")
    loaded = load_wav_lossless(evidence.path, max_input_bytes=MAX_WAV_BYTES)
    if (loaded.sha256_file, loaded.sha256_pcm) != (evidence.sha256_file, evidence.sha256_pcm):
        raise IntegrityError(f"reconstruction WAV changed: {evidence.path.name}")
    if not np.isfinite(loaded.samples_f64).all():
        raise IntegrityError(f"non-finite reconstruction WAV: {evidence.path.name}")
    return loaded.samples_f64


def _check_pre_master(package: dict) -> None:
    wavs = {value["role"]: value for value in package["wavs"].values()}
    full = wavs.get("stem_pre_master_mix")
    if not full:
        return
    parent = _float_wav(full)
    required = ("stem_sfx_bus_raw", "stem_sfx_bus_ducked", "stem_ult_bus", "stem_duck_envelope",
                "sequence_selected_pre_master", "stem_complement_pre_master")
    if any(key not in wavs for key in required):
        raise IntegrityError("incomplete stem set for pre-master reconstruction")
    raw, ducked, ultimate, envelope, selected, complement = (_float_wav(wavs[key]) for key in required)
    checks = (raw * envelope + ultimate, ducked + ultimate, selected + complement)
    if any(np.max(np.abs(candidate - parent), initial=0.0) > RECONSTRUCTION_TOLERANCE for candidate in checks):
        raise IntegrityError("replayed SFX stems do not reconstruct pre-master PCM")


def _sync_binding(package: dict, side: dict, relocations: dict) -> None:
    doc = package["manifest"]
    source = doc.get("source_vfx_preview")
    sync = _list(doc.get("sync_videos", []), "SFX sync videos")
    if source is None and not sync:
        return
    source = _object(source, "SFX source VFX preview")
    matches = [vfx for vfx in side["vfx"].values() if vfx["manifest_sha256"] == source.get("manifest_sha256")]
    if not matches:
        raise Unavailable("declare the VFX package referenced by the synchronized SFX manifest")
    vfx = matches[0]
    _require_recorded_path(source.get("path"), vfx["root"], relocations, REPO_ROOT)
    window = doc["window"]
    if (
        source.get("frame_range_global") != [window["first_global_frame"], window["last_global_frame"]]
        or source.get("local_frame_count") != window["local_frame_count"]
        or source.get("frame_range_global") != vfx["views"]["current_match"]["manifest"]["frame_range_global"]
    ):
        raise IntegrityError("SFX sync coverage does not match its declared VFX package")
    key_fields = ("runner_id", "weapon_id", "signature_kind", "activation_ordinal", "source_index",
                  "original_event_ordinal", "simulation_tick")
    if any(vfx["manifest"]["selection"].get(k) != doc["selection"].get(k) for k in key_fields):
        raise IntegrityError("SFX sync and VFX select different source occurrences")
    expected_views = {view["manifest"]["sha256"]: view for view in vfx["views"].values()}
    seen = set()
    for record in sync:
        path = _check_entry(package, record)
        view = expected_views.get(record.get("source_vfx_sha256"))
        wav = package["wavs"].get(record.get("source_audio_path"))
        if (
            view is None or wav is None or record.get("video_stream_hash_matched") is not True
            or record.get("unexplained_timing_offset_ms") != 0.0
            or record.get("video_frame_count") != window["local_frame_count"]
            or record.get("source_pcm_sample_frames") != wav["evidence"].sample_frames
            or record.get("audio_channels") != 2 or record.get("audio_sample_rate") != 48000
            or record.get("source_vfx_sha256") in seen
        ):
            raise IntegrityError(f"SFX synchronized video has incompatible source bindings: {path}")
        _require_recorded_path(record.get("source_vfx_mp4"), view["path"], relocations, REPO_ROOT)
        seen.add(record["source_vfx_sha256"])
    if seen != set(expected_views):
        raise IntegrityError("SFX synchronized package omits a declared VFX view")


def _load_sfx(value, base: Path, side: dict, relocations: dict) -> dict:
    package = _package(value, base, "audio-preview-manifest.json", "audio_preview_schema_version")
    doc = package["manifest"]
    mode = doc.get("mode")
    occurrence = mode in ("strict", "runner-context", "match-context")
    if occurrence:
        _capture_binding(package, side, relocations)
        _selection(package, side)
    elif mode not in ("recipe", "recipe-catalog") or doc.get("source_capture") is not None:
        raise InvalidInput("unsupported SFX package mode or unexpected recipe source capture")
    wavs = {}
    for role, entry in _wav_entries(doc):
        entry = _object(entry, "SFX WAV entry")
        relative = entry.get("path")
        path = safe_path(package["root"], relative)
        relative = path.relative_to(package["root"]).as_posix()
        if relative in wavs:
            raise IntegrityError(f"duplicate SFX WAV declaration: {relative}")
        evidence = wav_evidence(path, entry)
        if evidence.sample_rate_hz != 48000:
            raise IntegrityError(f"unexpected SFX WAV sample rate: {path}")
        wavs[relative] = {"path": path, "entry": entry, "evidence": evidence, "role": role}
        package["used_paths"].add(path)
    if not wavs:
        raise IntegrityError("COMPLETE SFX package has no WAV payloads")
    package.update(wavs=wavs, audio_events=[], voices=[])
    if occurrence:
        _load_sfx_occurrence(package, side, relocations)
    return package


def _load_sfx_occurrence(package: dict, side: dict, relocations: dict) -> None:
    doc = package["manifest"]
    window = _object(doc.get("window"), "SFX occurrence window")
    start, end = _counted_window(window.get("first_global_frame"), window.get("last_global_frame"),
                                 window.get("local_frame_count"), 600, "SFX preview")
    artifacts = doc["artifacts"]
    count = (end - start + 1) * 800
    if (
        end >= side["manifest"]["result"]["output_frames"]
        or (window.get("fps"), window.get("sample_rate"), window.get("samples_per_frame")) != (60, 48000, 800)
        or (window.get("start_sample_frame"), window.get("end_sample_frame"), window.get("sample_frame_count"))
        != (start * 800, (end + 1) * 800, count)
        or doc["source_capture"].get("source_audio_route") != side["manifest"]["effective_export_settings"].get("audio_routing")
    ):
        raise IntegrityError("SFX window, production route or sample clock mismatch")
    for key, field in (("audio_events_jsonl", "audio_events"), ("voices_jsonl", "voices")):
        entry = _object(artifacts.get(key), key)
        rows = read_jsonl(_check_entry(package, entry))
        if entry.get("record_count") != len(rows) or entry.get("truncated") is not False:
            raise IntegrityError(f"incomplete SFX {key}")
        package[field] = rows
    roles = {item["role"]: item["evidence"] for item in package["wavs"].values()}
    captured = side["pcm"]
    production = roles.get("production_context_sfx")
    replay = doc["replay_verification"]
    if (
        captured is None or production is None or roles.get("sequence_selected_pre_master") is None
        or production.sample_format != "pcm_s16le" or production.channels != 2
        or production.sample_frames != count or replay.get("sliced_production_pcm_matched") is not True
    ):
        raise IntegrityError("missing or incompatible SFX production PCM slice")
    digest = _capture_slice(captured, start * 800, count)
    if {production.sha256_pcm, replay.get("current_slice_pcm_sha256"), replay.get("source_slice_pcm_sha256")} != {digest}:
        raise IntegrityError("SFX production context is not the exact verified capture slice")
    for role, evidence in roles.items():
        if (role.startswith("stem_") or role.startswith("sequence_")) and (
            evidence.sample_frames != count or evidence.channels != (1 if role == "stem_duck_envelope" else 2)
        ):
            raise IntegrityError(f"SFX window WAV has incompatible samples/channels: {role}")
    for field in ("selected_plus_complement_max_abs_err_f32", "pre_master_bus_reconstruction_max_abs_err_f32"):
        reported = replay.get(field)
        if type(reported) not in (int, float) or not 0 <= reported <= RECONSTRUCTION_TOLERANCE:
            raise IntegrityError(f"missing or out-of-bound SFX reconstruction: {field}")
    _check_pre_master(package)
    _sync_binding(package, side, relocations)


def _component_groups(groups: list, sfx: dict) -> None:
    wavs = list(sfx["wavs"].values())
    parents = {
        record["entry"].get("slug") or (
            f'v{record["entry"]["voice_ordinal"]:04d}_{record["entry"]["sfx_kind"]}'
            if record["role"] == "emitted_voice" else sfx["manifest"]["effective_settings"].get("slug")
        ): record
        for record in wavs if record["role"] in ("recipe_voice", "emitted_voice")
    }
    components = [record for record in wavs if record["role"] in ("recipe_component", "emitted_component")]
    groups_seen = set()
    for group in groups:
        group = _object(group, "component group")
        label = group.get("parent_label")
        parent_record = parents.get(label)
        if parent_record is None:
            fallback = [record for record in parents.values() if record["entry"]["sha256_pcm"] == group.get("parent_sha256_pcm")]
            parent_record = fallback[0] if len(fallback) == 1 else None
        if parent_record is None or label in groups_seen:
            raise IntegrityError("analysis component group has absent or ambiguous parent identity")
        groups_seen.add(label)
        parent_entry = parent_record["entry"]
        if parent_entry["sha256_pcm"] != group.get("parent_sha256_pcm"):
            raise IntegrityError("analysis component group parent PCM digest differs")
        matching = [record for record in components
                    if (record["entry"].get("voice_ordinal"), record["entry"].get("sfx_kind"))
                    == (parent_entry.get("voice_ordinal"), parent_entry.get("sfx_kind"))]
        observed = _list(group.get("components"), "component group members")
        if [(entry.get("component"), entry.get("sha256_pcm")) for entry in observed] != [
            (record["entry"].get("component"), record["entry"]["sha256_pcm"]) for record in matching
        ]:
            raise IntegrityError("analysis component group differs from verified SFX components")
        declared_omissions = [
            item["component"] for item in sfx["manifest"].get("omitted_component_exports", [])
            if isinstance(item.get("component"), str)
            and item.get("sfx_kind") == parent_entry.get("sfx_kind")
            and item.get("voice_ordinal") == parent_entry.get("voice_ordinal")
        ]
        if group.get("omitted_components") != declared_omissions:
            raise IntegrityError("analysis component coverage disagrees with the SFX omission ledger")

        def load(record):
            meta = record["evidence"]
            if meta.sample_frames > 600 * 800:
                raise Unavailable("component reconstruction window exceeds the sample limit")
            wav = load_wav_lossless(meta.path, max_input_bytes=MAX_WAV_BYTES)
            if (wav.sha256_file, wav.sha256_pcm) != (meta.sha256_file, meta.sha256_pcm):
                raise IntegrityError(f"component WAV changed: {meta.path}")
            return wav

        computed = analyze_component_energy_group(
            parent_label=label, parent_wav=load(parent_record),
            components=[(record["entry"]["component"], load(record)) for record in matching],
            omitted_components=declared_omissions,
        )
        for key in ("linear_sum_max_abs_err", "all_components_present", "component_energy_coverage",
                    "interference_validity", "cross_term_energy"):
            actual, expected = group.get(key), computed[key]
            if type(actual) in (int, float) and type(expected) in (int, float):
                equal = math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12)
            else:
                equal = type(actual) is type(expected) and actual == expected
            if not equal:
                raise IntegrityError(f"analysis component group {label} has incorrect {key}")
        if computed["all_components_present"] and computed["interference_validity"] != "valid":
            raise IntegrityError(f"complete SFX components do not reconstruct {label}")


def _analysis_target(package: dict, target: dict, sfx: dict, relocations: dict) -> tuple[bool, dict]:
    role = target.get("target_role")
    bindings = [
        record for record in sfx["wavs"].values()
        if record["role"].removeprefix("stem_") == role
        and record["evidence"].sha256_pcm == target.get("sha256_pcm")
        and _recorded_path(target.get("source_path"), record["path"], relocations, REPO_ROOT, sfx["root"])
    ]
    if len(bindings) != 1:
        raise IntegrityError(f"analysis target {target.get('target_slug')} has absent or substituted source WAV")
    source = bindings[0]
    wav = source["evidence"]
    sample_fields = {
        "channels": wav.channels, "sample_format": wav.sample_format, "sample_frames": wav.sample_frames,
        "sample_rate_hz": wav.sample_rate_hz,
    }
    if any(target.get(key) != value for key, value in sample_fields.items()):
        raise IntegrityError(f"analysis target sample geometry differs from its WAV: {wav.path.name}")
    result = {"source": wav.path, "source_entry": source["entry"], "source_evidence": wav,
              "role": role, "doc": target}
    if target.get("metrics_path") is None:
        return False, result
    metrics_path = safe_path(package["root"], target["metrics_path"])
    metrics = _object_manifest(metrics_path, "audio_analysis_schema_version")
    package["used_paths"].add(metrics_path)
    metrics_source = _object(metrics.get("source"), "metrics source provenance")
    _require_recorded_path(metrics_source.get("path"), wav.path, relocations, REPO_ROOT, sfx["root"])
    integrity = _object(metrics.get("integrity"), "metrics integrity")
    if any(integrity.get(key) != value for key, value in {
        **sample_fields, "sha256_file": wav.sha256_file, "sha256_pcm": wav.sha256_pcm,
        "file_bytes": wav.file_bytes,
        "data_chunk_offset": wav.data_chunk_offset, "data_chunk_size": wav.data_chunk_size,
    }.items()):
        raise IntegrityError(f"metrics WAV identity or clock mismatch: {metrics_path}")
    declared = _object(metrics_source.get("manifest_hash_verification"), "metrics hash evidence")
    if (
        declared.get("expected_sha256_file") != wav.sha256_file
        or declared.get("expected_sha256_pcm") != wav.sha256_pcm
        or any(declared.get(field) is not True for field in ("verified", "sha256_file_matched", "sha256_pcm_matched"))
    ):
        raise IntegrityError(f"metrics manifest binding is not verified: {metrics_path}")
    if (
        metrics.get("analyzer") != package["manifest"].get("analyzer")
        or not isinstance(metrics.get("analysis_settings"), dict)
        or not isinstance(metrics.get("metric_validity"), dict)
        or metrics_source.get("measurement_category") != target.get("measurement_category")
        or metrics_source.get("provenance") != target.get("provenance")
    ):
        raise IntegrityError(f"analysis target settings/provenance disagree with package index: {metrics_path}")
    provenance = _object(metrics_source.get("provenance"), "metrics observation boundary")
    processing_keys = ("audio_provenance_class", "observation_boundary", "normalized", "gain_and_pan_applied",
                       "ducking_applied", "nonlinear_master_applied", "reconstructs_production_mix",
                       "is_diagnostic_rerender")
    if any(provenance.get(key) != source["entry"].get(key) for key in processing_keys):
        raise IntegrityError(f"metrics observation boundary or processing flags do not match WAV manifest: {metrics_path}")
    for artifact in _list(metrics.get("artifacts"), "metrics artifacts"):
        path = file_record(metrics_path.parent, _object(artifact, "metrics artifact").get("path"), artifact)
        package["used_paths"].add(path)
    return True, result | {"path": metrics_path, "doc": metrics}


def _load_analysis(value, base: Path, sfx: dict, relocations: dict) -> dict:
    package = _package(value, base, "package-analysis.json", "audio_analysis_schema_version")
    doc = package["manifest"]
    source = _object(doc.get("source_package"), "analysis source SFX package")
    _require_recorded_path(source.get("path"), sfx["root"], relocations, REPO_ROOT)
    if (
        source.get("manifest_sha256") != sfx["manifest_sha256"]
        or any(source.get(field) != sfx["manifest"].get(field)
               for field in ("mode", "selection", "window", "source_capture", "replay_verification"))
    ):
        raise IntegrityError("analysis package does not bind to its corresponding SFX package")
    analyzer = _object(doc.get("analyzer"), "analysis tool provenance")
    if not analyzer.get("name") or not analyzer.get("version"):
        raise InvalidInput("analysis requires a versioned analyzer identity")
    for artifact in _list(doc.get("artifacts"), "analysis package artifacts"):
        _check_entry(package, artifact)
    combined = {}
    for key in ("targets", "voice_summaries", "component_summaries"):
        for target in _list(doc.get(key), "analysis " + key):
            target = _object(target, "analysis target")
            slug = target.get("target_slug")
            if not isinstance(slug, str) or not _valid_part(slug):
                raise InvalidInput("invalid analysis target slug")
            previous = combined.get(slug)
            if previous is not None and previous != target:
                raise IntegrityError(f"conflicting analysis target declarations: {slug}")
            combined[slug] = target
    if not combined or len(combined) > 128:
        raise Unavailable("analysis package requires 1 to 128 targets")
    package.update(metrics={}, compact={})
    for slug, target in combined.items():
        complete, verified = _analysis_target(package, target, sfx, relocations)
        package["metrics" if complete else "compact"][slug] = verified
    _component_groups(_list(doc.get("component_energy_groups"), "analysis component groups"), sfx)
    return package


def _initial_observation(manifest, config):
    if "initial_pre_step" not in manifest:
        return None
    initial = _object(manifest["initial_pre_step"], "initial pre-step observation")
    snapshot = _object(initial.get("snapshot"), "initial pre-step snapshot")
    if (_uint(initial.get("simulation_tick"), "initial pre-step simulation_tick") != 0
            or _uint(snapshot.get("tick"), "initial pre-step snapshot tick") != 0):
        raise InvalidInput("initial pre-step observation must record tick 0")
    if {"source_index", "output_frame", "audio_sample_frame_offset"} & initial.keys():
        raise InvalidInput("initial pre-step observation must have no timeline anchor")
    digest_value(initial.get("state_hash_sha256"), "initial pre-step snapshot hash")
    elapsed = snapshot.get("elapsed_secs")
    if (type(elapsed) not in (int, float) or elapsed != 0
            or _uint(snapshot.get("hit_stop_ticks"), "initial hit-stop ticks") != 0):
        raise InvalidInput("initial pre-step snapshot has elapsed time or hit stop")
    if any(_list(snapshot.get(name), f"initial pre-step {name}") for name in (
            "events", "projectiles", "script_warnings", "signature_effects")):
        raise InvalidInput("initial pre-step snapshot has post-step activity")
    _list(snapshot.get("prefabs"), "initial pre-step prefabs")
    stats = _object(snapshot.get("stats"), "initial pre-step stats")
    if stats.get("is_finished") is not False:
        raise InvalidInput("initial pre-step snapshot must show an unfinished match")
    rules = _object(config.get("rules", {}), "resolved match rules")
    if snapshot.get("ultimate_mode") != rules.get("ultimate_mode", "classic"):
        raise InvalidInput("initial pre-step ultimate mode disagrees with resolved configuration")
    contestants = _list(config.get("contestants"), "resolved contestants")
    runner_ids = [_object(contestant, "resolved contestant").get("id") for contestant in contestants]
    bodies = _list(snapshot.get("bodies"), "initial pre-step bodies")
    body_ids = [_object(body, "initial pre-step body").get("id") for body in bodies]
    if not runner_ids or not all(isinstance(runner, str) for runner in runner_ids) or body_ids != sorted(runner_ids):
        raise InvalidInput("initial pre-step bodies disagree with resolved runner identities")
    for body in bodies:
        if any(type(body.get(key)) not in (int, float) for key in ("rotation_rad", "weapon_angle", "hp", "max_hp")):
            raise InvalidInput("initial pre-step body is missing numeric pose or health fields")
        for key in ("position", "velocity"):
            pair = _list(body.get(key), f"initial pre-step body {key}")
            if len(pair) != 2 or any(type(component) not in (int, float) for component in pair):
                raise InvalidInput(f"initial pre-step body {key} must contain two numeric coordinates")
    return initial


def load_side(spec: dict, base: Path) -> dict:
    """Independently validate a supplied production and diagnostic artifact graph."""
    spec = _object(spec, "comparison side")
    root = local_path(spec.get("root"), base)
    capture = safe_path(root, spec.get("capture", "capture"))
    video = safe_path(root, spec.get("video", "production.mp4"))
    relocations = _relocations(spec.get("relocations", {}), base)
    inventory, inventory_hash = _existing_inventory(root, spec.get("inventory"))
    manifest_path = safe_path(capture, "manifest.json")
    manifest = _object_manifest(manifest_path, "capture_schema_version")
    config_path = safe_path(capture, manifest.get("resolved_configuration"))
    config = _object(strict_json(config_path), "resolved capture configuration")
    initial = _initial_observation(manifest, config)
    fingerprint = _object(manifest.get("configuration_fingerprint"), "capture fingerprint")
    if type(fingerprint.get("version")) is not int or fingerprint["version"] != 1 or fingerprint.get("algorithm") != "sha256":
        raise InvalidInput("unsupported capture configuration fingerprint")
    if fingerprint.get("path_identity_lossless") is not True:
        raise Unavailable("capture fingerprint does not attest lossless path identity")
    digest_value(fingerprint.get("value"), "configuration fingerprint")
    _uint(manifest.get("effective_seed"), "capture effective seed")
    _uint(config.get("seed"), "resolved configuration seed")
    output = _object(manifest.get("output"), "capture output")
    _require_recorded_path(output.get("path"), video, relocations, REPO_ROOT, root)
    _bounded_file(video, MAX_MP4_BYTES)
    width, height = output.get("width"), output.get("height")
    export_settings = _object(manifest.get("export_settings"), "capture requested settings")
    if (
        output.get("fps") != 60
        or (export_settings.get("aspect"), width, height)
        not in (("Vertical9x16", 1080, 1920), ("Widescreen16x9", 1920, 1080))
    ):
        raise InvalidInput("unsupported production aspect, dimensions or FPS")
    result = _object(manifest.get("result"), "capture result")
    count = _uint(result.get("output_frames"), "production frame count", minimum=1)
    if count > MAX_PRODUCTION_FRAMES:
        raise Unavailable("capture exceeds production frame limit")
    timelines = {name: safe_path(capture, name + ".jsonl") for name in ("simulation", "events", "presentation")}
    if sum(_bounded_file(path, MAX_TIMELINE_BYTES) for path in timelines.values()) > MAX_TIMELINE_BYTES:
        raise Unavailable("capture exceeds aggregate timeline budget")
    records = {name: read_jsonl(path) for name, path in timelines.items()}
    raw_frames = _raw_frames(capture, manifest.get("frames"), width, height, 0, count - 1)
    if not raw_frames:
        raise IntegrityError("COMPLETE capture declares no raw frames")
    audio = manifest.get("audio")
    pcm = None
    effective = _object(manifest.get("effective_export_settings"), "capture effective settings")
    if effective.get("procedural_sfx_enabled") is True:
        audio = _object(audio, "capture PCM")
        pcm = wav_evidence(safe_path(capture, audio.get("path")), audio)
        if (pcm.channels, pcm.sample_format, pcm.sample_rate_hz, pcm.sample_frames) != (2, "pcm_s16le", 48000, count * 800):
            raise IntegrityError("production PCM geometry violates the 800 stereo sample frames contract")
    elif audio is not None:
        raise IntegrityError("disabled procedural SFX unexpectedly declares a capture PCM")
    prov_path = local_path(spec["provenance"], base) if spec.get("provenance") else None
    prov_doc = _object(strict_json(prov_path), "provided build provenance") if prov_path else {}
    invocation_path = local_path(spec["invocation"], base) if spec.get("invocation") else None
    invocation = _object(strict_json(invocation_path), "invocation evidence") if invocation_path else None
    used = {manifest_path, config_path, video, *timelines.values(), *raw_frames.values()}
    if pcm:
        used.add(pcm.path)
    side = {
        "root": root, "capture": capture, "capture_manifest_path": manifest_path,
        "capture_manifest_sha256": checked_sha256(manifest_path, MAX_INDEX_BYTES),
        "video": video, "video_sha256": inventory.get(video) or checked_sha256(video),
        "manifest": manifest, "config": config, "semantic": _semantic_fields(config, manifest, spec, base),
        "initial_pre_step": initial,
        "provenance": _provenance(manifest, prov_doc, prov_path),
        "invocation": invocation, "invocation_path": invocation_path,
        "raw_frames": raw_frames, "pcm": pcm, **records, "vfx": {}, "sfx": {}, "analysis": {},
        "inventory_sha256": inventory_hash,
    }
    capture_uncovered = sorted(str(path) for path in used - inventory.keys())
    package_uncovered = []
    for key in ("vfx", "sfx", "analysis"):
        for alias, item in _object(spec.get(key, {}), key + " references").items():
            if not _valid_part(alias):
                raise InvalidInput(f"invalid package alias: {alias!r}")
            if key == "vfx":
                package = _load_vfx(item, base, side, relocations)
            elif key == "sfx":
                package = _load_sfx(item, base, side, relocations)
            else:
                if alias not in side["sfx"]:
                    raise Unavailable(f"analysis {alias} needs the same alias in the SFX package references")
                package = _load_analysis(item, base, side["sfx"][alias], relocations)
            side[key][alias] = package
            package_uncovered.extend(str(path) for path in package["used_paths"] - package["inventory"].keys())
    uncovered = sorted(capture_uncovered + package_uncovered)
    side["capture_inventory_complete"] = not capture_uncovered
    side["package_inventories_complete"] = not package_uncovered
    side["inventory_complete"] = not uncovered
    side["inventory_uncovered"] = uncovered
    return side
