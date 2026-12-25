#!/usr/bin/env python3
"""Create aligned phase sheets and motion strips for a VFX preview package."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw


QUOTA = 256 * 1024 * 1024
MANIFEST_RESERVE = 1024 * 1024
FRAME_KINDS = {"base", "hold", "pre_shatter_hold", "shatter", "interpolated"}
CONTEXT_EVENT_KINDS = {"impact", "projectile_hit", "parry", "wall_slam", "eliminated"}

# DESIGN.md color tokens (strictly non-neon studio slate palette)
COLOR_SURFACE = (22, 25, 30)            # #16191E
COLOR_SURFACE_ELEVATED = (30, 34, 41)   # #1E2229
COLOR_BORDER_SUBTLE = (49, 55, 66)      # #313742
COLOR_ON_SURFACE = (230, 232, 236)      # #E6E8EC
COLOR_ON_SURFACE_MUTED = (154, 163, 176)  # #9AA3B0
COLOR_PRIMARY = (217, 155, 78)          # #D99B4E


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def sidecar_bytes_used(directory):
    return sum(
        path.stat().st_size
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() != ".mp4"
    )


def publish(directory, relative, data, quota=QUOTA, reserve=MANIFEST_RESERVE):
    """Publish an artifact exclusively with a same-directory hard link."""
    used = sidecar_bytes_used(directory)
    if used + len(data) + reserve > quota:
        raise ValueError("preview sidecar quota exceeded")
    target = directory / relative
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
    cleanup_warning = None
    try:
        temporary.unlink()
    except OSError as error:
        cleanup_warning = f"remove staging {temporary.name} failed after publishing {target.name}: {error}"
        print(f"warning: {cleanup_warning}", file=sys.stderr)
    result = {
        "path": str(relative).replace(os.sep, "/"),
        "sha256": sha256(data),
        "bytes": len(data),
    }
    if cleanup_warning is not None:
        result["retained_staging"] = str(relative.with_name(relative.name + ".part")).replace(os.sep, "/")
    return result


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    data = buffer.getvalue()
    with Image.open(io.BytesIO(data)) as verification:
        verification.verify()
    return data


def tile_dimensions_for_aspect(aspect):
    """Return exact aspect-preserving tile dimensions with zero cropping."""
    if aspect == "Widescreen16x9":
        return (480, 270)
    return (270, 480)


def validate_video(path, frames, dimensions):
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_type,width,height,r_frame_rate,nb_read_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    streams = json.loads(probe.stdout)["streams"]
    if len(streams) != 1 or streams[0]["codec_type"] != "video":
        raise ValueError(f"expected one silent video stream in {path}")
    stream = streams[0]
    if (
        (stream["width"], stream["height"]) != dimensions
        or stream["r_frame_rate"] != "60/1"
        or int(stream["nb_read_frames"]) != frames
    ):
        raise ValueError(
            f"incorrect video dimensions, frame rate, or frame count in {path}"
        )
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-f",
            "null",
            "-",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    return stream


def decode_frame(video, index):
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video),
        "-vf",
        f"select=eq(n\\,{index})",
        "-fps_mode",
        "passthrough",
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "pipe:1",
    ]
    result = subprocess.run(
        command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    if not result.stdout:
        raise ValueError(f"frame {index} could not be decoded from {video}")
    with Image.open(io.BytesIO(result.stdout)) as image:
        return image.convert("RGBA")


def frame_metadata(manifest):
    source = Path(manifest["source_capture"]["path"])
    selected = manifest["selection"]
    phases = {}
    for record in jsonl(source / "simulation.jsonl"):
        phases[record["source_index"]] = {"tick": record["simulation_tick"]}
        for item in record["signature_effects"]:
            effect = item["effect"]
            if (
                effect["runner_id"] == selected["runner_id"]
                and item["activation_ordinal"] == selected["activation_ordinal"]
            ):
                phases[record["source_index"]] = {
                    "tick": record["simulation_tick"],
                    "phase": effect["phase"],
                    "step_index": effect["step_index"],
                    "empowered": effect["empowered"],
                }
    events = {}
    for record in jsonl(source / "events.jsonl"):
        event = record["event"]
        kind = event["kind"]
        if kind in CONTEXT_EVENT_KINDS:
            events.setdefault(record["source_index"], []).append(
                {
                    "kind": kind,
                    "original_event_ordinal": record["original_event_ordinal"],
                    "occurrence_attribution": None,
                }
            )
    frames = {}
    for record in jsonl(source / "presentation.jsonl"):
        if record["kind"] not in FRAME_KINDS:
            continue
        source_index = record["source_index"]
        info = dict(phases.get(source_index, {}))
        info.update(
            {
                "source_index": source_index,
                "presentation_kind": record["kind"],
                "subframe": record["subframe"],
                "interpolation_alpha": record["interpolation_alpha"],
                "ko_split": record.get("ko_split", False),
                "mini_ko_split": record.get("mini_ko_split", False),
                "context_events": events.get(source_index, []),
            }
        )
        frames[record["output_frame"]] = info
    return frames


def phase_anchors(manifest, metadata):
    coverage = manifest["coverage"]
    first = coverage["first_global_frame"]
    last = coverage["last_global_frame"]
    activation_frame = coverage.get("activation_frame")
    effect_first = coverage.get("first_visible_effect_frame")
    effect_last = coverage.get("effect_last_frame")

    anchors = {first, last}
    pre_activation_available = (
        activation_frame is not None and activation_frame > first
    )
    if pre_activation_available:
        anchors.add(activation_frame - 1)
    if effect_first is not None and first <= effect_first <= last:
        anchors.add(effect_first)
    if effect_last is not None and first <= effect_last <= last:
        anchors.add(effect_last)

    transitions = []
    empowered_changes = []
    previous = None
    previous_empowered = None
    release = None
    detonate = None
    impact = None
    hold_spans = []
    current_hold = None

    for frame in range(first, last + 1):
        info = metadata.get(frame, {})
        phase = info.get("phase")
        step_index = info.get("step_index")
        empowered = info.get("empowered")
        marker = (phase, step_index, empowered)
        if phase is not None and marker != previous:
            transitions.append(frame)
            if phase == "active" and release is None:
                release = frame
            if phase == "detonate" and detonate is None:
                detonate = frame
        if phase is not None:
            if previous_empowered is not None and empowered != previous_empowered:
                empowered_changes.append(frame)
            previous_empowered = empowered
        previous = marker

        if impact is None and info.get("context_events"):
            impact = frame

        pres_kind = info.get("presentation_kind", "base")
        if pres_kind in {"pre_shatter_hold", "shatter", "hold", "interpolated"}:
            if current_hold is None:
                current_hold = [frame, frame]
            else:
                current_hold[1] = frame
        elif current_hold is not None:
            hold_spans.append(tuple(current_hold))
            current_hold = None
    if current_hold is not None:
        hold_spans.append(tuple(current_hold))

    if release is not None:
        anchors.add(release)
        if effect_first is not None and release - 1 >= max(first, effect_first):
            anchors.add(release - 1)
    if detonate is not None:
        anchors.add(detonate)
    if impact is not None:
        anchors.add(impact)
    for frame in empowered_changes[:2]:
        anchors.add(frame)
    for start_h, end_h in hold_spans[:2]:
        anchors.add(start_h)
        anchors.add(end_h)

    remaining_transitions = [f for f in transitions if f not in anchors]
    max_columns = 10
    slots = max(0, max_columns - len(anchors))
    if remaining_transitions and slots > 0:
        if len(remaining_transitions) <= slots:
            anchors.update(remaining_transitions)
        elif slots == 1:
            anchors.add(remaining_transitions[len(remaining_transitions) // 2])
        else:
            for idx in range(slots):
                pos = idx * (len(remaining_transitions) - 1) // (slots - 1)
                anchors.add(remaining_transitions[pos])

    return sorted(anchors), release, impact, pre_activation_available


def motion_strip_plan(manifest, release, impact):
    coverage = manifest["coverage"]
    first = coverage["first_global_frame"]
    last = coverage["last_global_frame"]
    if release is not None:
        center = release
        caption = "release"
    elif impact is not None:
        center = impact
        caption = "context_impact"
    else:
        center = first
        caption = "no_observed_release_or_impact"
    start = max(first, center - 2)
    end = min(last, center + 2)
    return list(range(start, end + 1)), caption, center


def format_view_label(view_key, manifest):
    if view_key == "match":
        return "match"
    layers = manifest.get("layers", {})
    base = layers.get("view", "diagnostic")
    tags = []
    if layers.get("owner_projectiles"):
        tags.append("+owner-proj(cast?)")
    if layers.get("global_fx"):
        tags.append("+global-fx")
    if layers.get("context_runner"):
        tags.append(f"+ctx:{layers['context_runner']}")
    return f"{base} {' '.join(tags)}".strip()


def make_sheet(
    directory,
    manifest,
    metadata,
    frames,
    name,
    caption,
    pre_activation_available,
):
    views = [("match", manifest["current_match"])]
    diagnostic = manifest.get("diagnostic")
    if diagnostic and diagnostic.get("path"):
        views.append(("diagnostic", diagnostic))

    tile_w, tile_h = tile_dimensions_for_aspect(manifest["aspect"])
    header_h = 44
    label_h = 56
    pad = 6
    cell_w = tile_w + pad * 2
    row_h = tile_h + label_h + pad * 2
    canvas_w = cell_w * len(frames)
    canvas_h = header_h + row_h * len(views)

    sheet = Image.new("RGB", (canvas_w, canvas_h), COLOR_SURFACE)
    draw = ImageDraw.Draw(sheet)

    # Top provenance header strip using DESIGN.md tokens
    draw.rectangle([0, 0, canvas_w - 1, header_h - 1], fill=COLOR_SURFACE_ELEVATED)
    draw.line([(0, header_h - 1), (canvas_w - 1, header_h - 1)], fill=COLOR_PRIMARY, width=2)
    sel = manifest.get("selection", {})
    cov = manifest.get("coverage", {})
    layers = manifest.get("layers", {})
    diag_label = format_view_label("diagnostic", manifest) if len(views) > 1 else "match-only"
    pre_label = "avail" if pre_activation_available else "unavail"
    emp_label = (
        f"act={sel.get('empowered_at_activation')} any={sel.get('empowered_any')}"
    )
    header_line1 = (
        f"{sel.get('signature_kind', '?')}  |  {sel.get('runner_id', '?')} "
        f"#{sel.get('activation_ordinal', '?')} ({sel.get('role', '?')})  |  "
        f"{manifest.get('aspect', '?')}  |  view: {diag_label}"
    )
    header_line2 = (
        f"sheet={caption}  |  global {cov.get('first_global_frame')}..{cov.get('last_global_frame')}  |  "
        f"pre-act={pre_label}  |  empowered({emp_label})  |  melee/proj-to-cast=unknown"
    )
    draw.text((8, 6), header_line1, fill=COLOR_ON_SURFACE)
    draw.text((8, 23), header_line2, fill=COLOR_ON_SURFACE_MUTED)

    tiles = []
    first = cov["first_global_frame"]
    owner_proj_on = bool(layers.get("owner_projectiles"))

    for row, (view_key, view) in enumerate(views):
        view_label = format_view_label(view_key, manifest)
        raw = {item["output_frame"]: item for item in view["frames"]}
        video = directory / view["path"]
        video_hash = sha256(video.read_bytes())
        row_top = header_h + row * row_h

        for col, frame in enumerate(frames):
            cell_left = col * cell_w
            item = raw.get(frame)
            if item:
                rgba = (directory / item["path"]).read_bytes()
                if sha256(rgba) != item["sha256"]:
                    raise ValueError("raw RGBA checksum mismatch")
                image = Image.frombytes(
                    "RGBA", (item["width"], item["height"]), rgba
                )
                source = "raw_rgba"
                source_hash = item["sha256"]
            else:
                image = decode_frame(video, frame - first)
                source = "decoded_h264"
                source_hash = video_hash

            # Preserve full original frame & exact aspect ratio without auto-cropping or color normalization.
            image.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS)
            img_x = cell_left + pad + (tile_w - image.width) // 2
            img_y = row_top + pad + (tile_h - image.height) // 2
            sheet.paste(image.convert("RGB"), (img_x, img_y))
            draw.rectangle(
                [
                    cell_left + pad - 1,
                    row_top + pad - 1,
                    cell_left + pad + tile_w,
                    row_top + pad + tile_h,
                ],
                outline=COLOR_BORDER_SUBTLE,
            )

            label_top = row_top + pad + tile_h + 2
            draw.rectangle(
                [
                    cell_left + pad - 1,
                    label_top,
                    cell_left + pad + tile_w,
                    row_top + row_h - pad,
                ],
                fill=COLOR_SURFACE_ELEVATED,
                outline=COLOR_BORDER_SUBTLE,
            )

            info = metadata.get(frame, {})
            phase_str = info.get("phase") or "context"
            step_str = (
                f"s{info['step_index']}" if "step_index" in info else "-"
            )
            emp_tag = " EMP" if info.get("empowered") else ""
            pres_kind = info.get("presentation_kind", "base")
            pres_tag = (
                f" [{pres_kind}#{info.get('subframe', 0)}]"
                if pres_kind != "base"
                else ""
            )
            ctx_events = info.get("context_events", [])
            if ctx_events:
                kinds = ",".join(dict.fromkeys(e["kind"] for e in ctx_events))
                line3 = f"ctx:{kinds} (attr unknown)"
            elif view_key == "diagnostic" and owner_proj_on:
                line3 = "owner-proj: cast unknown"
            else:
                line3 = "no observed combat event"

            short_view = "match" if view_key == "match" else layers.get("view", "diag")
            line1 = f"G:{frame} L:{frame - first} | {source} | {short_view}"
            line2 = f"{phase_str} {step_str} t={info.get('tick', '?')}{emp_tag}{pres_tag}"
            draw.text((cell_left + pad + 4, label_top + 4), line1, fill=COLOR_ON_SURFACE)
            draw.text((cell_left + pad + 4, label_top + 19), line2, fill=COLOR_PRIMARY if phase_str != "context" else COLOR_ON_SURFACE_MUTED)
            draw.text((cell_left + pad + 4, label_top + 34), line3, fill=COLOR_ON_SURFACE_MUTED)

            tiles.append(
                {
                    "view": view_key,
                    "view_label": view_label,
                    "global_frame": frame,
                    "local_frame": frame - first,
                    "pixel_source": source,
                    "source_sha256": source_hash,
                    "presentation": info,
                    "row": row,
                    "column": col,
                }
            )
    artifact = publish(directory, Path(name), png_bytes(sheet))
    return {"kind": caption, "artifact": artifact, "tiles": tiles}


def load_manifest_input(directory, input_spec):
    if input_spec == "-":
        return json.loads(sys.stdin.read())
    if input_spec is not None:
        return json.loads(Path(input_spec).read_text(encoding="utf-8"))
    for candidate in ("preview-manifest.json", "preview-input.json"):
        path = directory / candidate
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        f"no preview manifest found in {directory} (pass --input PATH or -)"
    )


def generate(directory, manifest=None):
    if manifest is None:
        manifest = load_manifest_input(directory, None)
    metadata = frame_metadata(manifest)
    dimensions = (
        (1080, 1920)
        if manifest["aspect"] == "Vertical9x16"
        else (1920, 1080)
    )
    frame_count = (
        manifest["coverage"]["last_global_frame"]
        - manifest["coverage"]["first_global_frame"]
        + 1
    )
    views = [manifest["current_match"]]
    diagnostic = manifest.get("diagnostic")
    if diagnostic and diagnostic.get("path"):
        views.append(diagnostic)

    media = {}
    for view in views:
        media[view["path"]] = validate_video(
            directory / view["path"], frame_count, dimensions
        )

    images = []
    for view in views:
        for item in view["frames"]:
            data = (directory / item["path"]).read_bytes()
            if sha256(data) != item["sha256"]:
                raise ValueError("raw RGBA checksum mismatch")
            image = Image.frombytes(
                "RGBA", (item["width"], item["height"]), data
            )
            name = Path("png") / (Path(item["path"]).stem + ".png")
            images.append(
                {
                    **publish(directory, name, png_bytes(image)),
                    "source": "raw_rgba",
                    "global_frame": item["output_frame"],
                    "source_sha256": item["sha256"],
                }
            )

    anchors, release, impact, pre_activation_available = phase_anchors(
        manifest, metadata
    )
    motion_frames, motion_caption, motion_center = motion_strip_plan(
        manifest, release, impact
    )
    phase = make_sheet(
        directory,
        manifest,
        metadata,
        anchors,
        "contact-sheet.png",
        "phase",
        pre_activation_available,
    )
    motion = make_sheet(
        directory,
        manifest,
        metadata,
        motion_frames,
        "motion-strip.png",
        motion_caption,
        pre_activation_available,
    )
    description = {
        "images": images,
        "sheets": [phase, motion],
        "pre_activation_available": pre_activation_available,
        "release_frame": release,
        "context_impact_frame": impact,
        "motion_strip_center_frame": motion_center,
        "media_validation": media,
    }
    publish(
        directory,
        Path("tiles.json"),
        json.dumps(description, indent=2).encode("utf-8"),
    )
    return description


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate aligned phase contact sheets and motion strips for a VFX preview package."
    )
    parser.add_argument("preview_directory", type=Path)
    parser.add_argument(
        "--input",
        default=None,
        help="Path to manifest JSON or '-' to read from stdin.",
    )
    args = parser.parse_args(argv)
    try:
        manifest = load_manifest_input(args.preview_directory, args.input)
        generate(args.preview_directory, manifest)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        raise SystemExit(f"preview sheet generation failed: {error}") from error


if __name__ == "__main__":
    main()
