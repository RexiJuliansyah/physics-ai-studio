"""Engineering and scope gates for the offline AV lab comparator."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
import hashlib
from itertools import groupby
import math
from pathlib import Path
import re
import reprlib

from scripts.av_lab.comparison_inputs import _no_reparse, checked_sha256
from scripts.av_lab.wav_io import sha256_file


GROUPS = (
    "artifact_integrity",
    "input_comparability",
    "engineering_invariants",
    "candidate_repeatability",
    "authorized_change_scope",
    "objective_artistic_targets",
    "human_artistic_review",
)
STATUSES = {"PASS", "FAIL", "NEEDS_REVIEW", "NOT_EVALUATED", "INCOMPARABLE"}
SAMPLES_PER_FRAME = 800
FRAME_KINDS = {"base", "hold", "pre_shatter_hold", "shatter", "interpolated"}
EVENT_KINDS = {"audio_event", "trimmed_event", "event_without_sfx"}
SCOPES = {"diagnostic", "vfx-only", "sfx-only", "combined", "shared"}
PROFILES = {"diagnostic", "weapon", "integration"}


def gate(id, group, status, required=True, reason=None, **details):
    """Make a machine-readable check. Requiredness is owned by the caller."""
    return {"id": id, "group": group, "status": status, "required": required,
            "reason": reason, **details}


FORBIDDEN_POLICY_KEYS = (
    "reconstruction_tolerance", "allow_timeline_differences", "skip_engineering",
    "ignore_corruption", "ignore_missing_records", "sample_offset_tolerance",
    "disable_state_comparison", "allow_duplicate_records", "ignore_event_order",
    "optional_mandatory_evidence", "authorize_shared_changes", "skip_integrity",
    "ignore_event_differences", "relax_sample_alignment", "override_integrity_failure",
)


def validate_policy(policy):
    """Return the normalized declarations. A declaration cannot disable a gate."""
    if not isinstance(policy, dict):
        raise ValueError("comparison policy must be an object")
    scope = policy.get("scope", {"kind": "diagnostic"})
    profile = policy.get("acceptance_profile", "diagnostic")
    initial = policy.get("initial_state_policy", "require_tick0")
    if not isinstance(scope, dict) or not isinstance(scope.get("kind"), str) or scope["kind"] not in SCOPES:
        raise ValueError("unknown scope kind")
    if not isinstance(profile, str) or profile not in PROFILES:
        raise ValueError("unknown acceptance_profile")
    if initial not in ("legacy_tick1", "require_tick0"):
        raise ValueError("unknown initial_state_policy")
    for limit in FORBIDDEN_POLICY_KEYS:
        if limit in policy or limit in scope:
            raise ValueError(f"{limit} is controlled by the comparator")
    if "review" in policy and policy["review"] is not None and not isinstance(policy["review"], dict):
        raise ValueError("policy.review must be an object or null")
    if "frame_anchors" in policy and policy["frame_anchors"] is not None:
        anchors = policy["frame_anchors"]
        if not isinstance(anchors, list) or any(not _index(frame) for frame in anchors):
            raise ValueError("policy.frame_anchors must be a list of non-negative integers")
    if "limits" in policy and policy["limits"] is not None:
        limits = policy["limits"]
        if not isinstance(limits, dict):
            raise ValueError("policy.limits must be an object")
        if "timeout_seconds" in limits:
            timeout = limits["timeout_seconds"]
            if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
                raise ValueError("policy.limits.timeout_seconds must be a finite positive number")
    if "timeout_seconds" in policy and policy["timeout_seconds"] is not None:
        timeout = policy["timeout_seconds"]
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("policy.timeout_seconds must be a finite positive number")
    for name in ("approval_ref", "weapon_id", "runner_id"):
        val = scope.get(name)
        if val is not None and (not isinstance(val, str) or not val.strip()):
            raise ValueError(f"scope.{name} must be a nonempty string")
    for name in ("weapon_ids", "runner_ids"):
        if name not in scope:
            continue
        values = scope[name]
        if (not isinstance(values, list) or not values
                or any(not isinstance(value, str) or not value.strip() for value in values)
                or len(values) != len(set(values))):
            raise ValueError(f"scope.{name} must contain unique nonempty strings")
    if "cue_window" in scope:
        window = scope["cue_window"]
        if not (isinstance(window, list) and len(window) == 2 and all(_index(i) for i in window)
                and window[0] <= window[1]):
            raise ValueError("scope.cue_window must contain first and last global frame, inclusive")
    return {**policy, "scope": scope, "acceptance_profile": profile, "initial_state_policy": initial}


def _is_sha256(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _index(value):
    return type(value) is int and value >= 0


def _brief(value):
    """Prevent an invalid evidence object from flooding the report."""
    if isinstance(value, str) and len(value) > 1200:
        return value[:1200] + "..."
    if isinstance(value, (dict, list, tuple)):
        return reprlib.repr(value)
    return value


def first_difference(expected, observed, path=()):
    """Compare JSON with explicit type and sequence checks."""
    if type(expected) is type(observed):
        if isinstance(expected, dict):
            if expected.keys() == observed.keys():
                for key in expected:
                    difference = first_difference(expected[key], observed[key], (*path, key))
                    if difference:
                        return difference
                return None
            return {"path": list(path), "expected_keys": sorted(expected),
                    "observed_keys": sorted(observed)}
        if isinstance(expected, (tuple, list)):
            for index, (left, right) in enumerate(zip(expected, observed)):
                difference = first_difference(left, right, (*path, index))
                if difference:
                    return difference
            if len(expected) == len(observed):
                return None
            return {"path": list(path), "expected_count": len(expected), "observed_count": len(observed)}
        if expected == observed:
            return None
    return {"path": list(path), "expected": _brief(expected), "observed": _brief(observed)}


def _exact(id, group, expected, observed, *, required=True, mismatch="FAIL"):
    difference = first_difference(expected, observed)
    details = {"first_difference": difference}
    if isinstance(expected, (list, tuple)) and isinstance(observed, (list, tuple)):
        details.update(expected_count=len(expected), observed_count=len(observed))
    return gate(id, group, mismatch if difference else "PASS", required,
                "values differ" if difference else None, **details)


def _assert_evidence(condition, message):
    if not condition:
        raise ValueError(message)


def _state_index(side):
    rows = side["simulation"]
    _assert_evidence(bool(rows), "no observed simulation records")
    for index, row in enumerate(rows):
        _assert_evidence(type(row.get("source_index")) is int and row["source_index"] == index
                         and type(row.get("simulation_tick")) is int and row["simulation_tick"] == index + 1,
                         f"simulation row {index} has an invalid source index or tick")
        _assert_evidence(_is_sha256(row.get("state_hash_sha256")), f"invalid state SHA-256 at tick {index + 1}")
        for name in ("signature_effects", "projectiles"):
            _assert_evidence(isinstance(row.get(name), list), f"missing {name} at simulation row {index}")
    final = side["manifest"]["result"].get("final_state_hash")
    _assert_evidence(_is_sha256(final), "manifest final_state_hash is missing or invalid")
    return rows


def _validate_result_hash_anchor(side, simulation, events, mapping):
    """Resolve and validate manifest.result.final_state_hash against the authoritative combat state."""
    manifest = side["manifest"]
    final = manifest["result"].get("final_state_hash")
    frames = mapping["frames"]
    effective = manifest.get("effective_export_settings") or {}
    post_ko_ticks = effective.get("post_ko_ticks", (manifest.get("export_settings") or {}).get("post_ko_ticks"))
    ko_sources = sorted({row["source_index"] for row in frames if row.get("ko_split") is True})
    _assert_evidence(len(ko_sources) <= 1, f"ambiguous multiple Final KO anchors at source indices {ko_sources}")

    terminal_index = len(simulation) - 1
    terminal_row = simulation[terminal_index]
    if len(ko_sources) == 1:
        ko_src = ko_sources[0]
        _assert_evidence(_index(post_ko_ticks), f"Final KO requires non-negative integer post_ko_ticks, got {post_ko_ticks!r}")
        ko_rows = [row for row in frames if row["source_index"] == ko_src]
        shatter_rows = [row for row in ko_rows if row["kind"] == "shatter"]
        _assert_evidence(
            bool(ko_rows) and len(shatter_rows) == 1
            and all(row["ko_split"] is True and row["mini_ko_split"] is False for row in ko_rows),
            f"inconsistent Final KO presentation rows at source_index {ko_src}",
        )
        has_elim = any(
            source == ko_src and row["event"].get("kind") == "eliminated"
            for (source, _), row in events.items()
        )
        _assert_evidence(has_elim, f"Final KO anchor at source_index {ko_src} lacks an eliminated combat event")
        after_rows = [row for row in frames if row["source_index"] > ko_src]
        _assert_evidence(
            all(row["kind"] == "base" and row["ko_split"] is False and row["mini_ko_split"] is False for row in after_rows),
            f"unexpected non-base or KO presentation rows after Final KO source_index {ko_src}",
        )
        observed_post_ko = terminal_index - ko_src
        # crates/sim-render/src/export.rs sets remaining_tail = post_ko_ticks - 1 on the KO tick;
        # when ko_src + post_ko_ticks >= max_ticks, the post-loop extension steps tail_left ticks
        # (emitting post_ko_ticks - 1 post-KO rows instead of post_ko_ticks).
        max_ticks_cfg = effective.get("max_ticks", (manifest.get("export_settings") or {}).get("max_ticks"))
        if not (_index(max_ticks_cfg) and max_ticks_cfg > 0):
            max_dur = ((side.get("config") or {}).get("rules") or {}).get("max_duration_secs")
            if isinstance(max_dur, (int, float)) and not isinstance(max_dur, bool) and math.isfinite(max_dur) and max_dur > 0:
                max_ticks_cfg = max(1, round(max_dur * 60.0))
            else:
                max_ticks_cfg = None
        near_max_ticks_shortfall = (
            max_ticks_cfg is not None
            and post_ko_ticks > 0
            and (ko_src + post_ko_ticks) >= max_ticks_cfg
            and observed_post_ko == post_ko_ticks - 1
        )
        _assert_evidence(
            observed_post_ko == post_ko_ticks or near_max_ticks_shortfall,
            f"Final KO post-KO row count {observed_post_ko} disagrees with configured post_ko_ticks {post_ko_ticks} "
            f"(ko_source_index={ko_src}, terminal_source_index={terminal_index})",
        )
        anchor_row = simulation[ko_src]
        _assert_evidence(
            final == anchor_row["state_hash_sha256"],
            f"final state hash disagrees with authoritative Final KO row at source_index {ko_src} "
            f"(tick {anchor_row['simulation_tick']})",
        )
        return {
            "anchor_kind": "final_ko",
            "source_index": ko_src,
            "simulation_tick": anchor_row["simulation_tick"],
            "array_index": ko_src,
            "state_hash_sha256": anchor_row["state_hash_sha256"],
            "ko_presentation_rows": len(ko_rows),
            "post_ko_ticks_configured": post_ko_ticks,
            "post_ko_rows_observed": observed_post_ko,
            "near_max_ticks_tail_shortfall": near_max_ticks_shortfall,
            "terminal_source_index": terminal_index,
            "terminal_simulation_tick": terminal_row["simulation_tick"],
            "terminal_state_hash_sha256": terminal_row["state_hash_sha256"],
        }

    # Note: Capture schema v1 does not record per-tick `is_finished`, so timeout-draw captures
    # (no Final KO `ko_split: true` anchor) validate against the terminal observed row.
    _assert_evidence(
        final == terminal_row["state_hash_sha256"],
        "final state hash disagrees with terminal observed row (no Final KO split anchor present)",
    )
    return {
        "anchor_kind": "terminal_row",
        "source_index": terminal_index,
        "simulation_tick": terminal_row["simulation_tick"],
        "array_index": terminal_index,
        "state_hash_sha256": terminal_row["state_hash_sha256"],
        "ko_presentation_rows": 0,
        "post_ko_ticks_configured": post_ko_ticks,
        "post_ko_rows_observed": 0,
        "near_max_ticks_tail_shortfall": False,
        "terminal_source_index": terminal_index,
        "terminal_simulation_tick": terminal_row["simulation_tick"],
        "terminal_state_hash_sha256": terminal_row["state_hash_sha256"],
    }


def _event_key(row):
    return row["source_index"], row["original_event_ordinal"]


def _event_index(side, rows):
    events = {}
    ordinal = defaultdict(int)
    previous = -1
    for row in side["events"]:
        source, event = _event_key(row)
        _assert_evidence(_index(source) and previous <= source < len(rows),
                         f"invalid event source index {source!r}")
        _assert_evidence(_index(event) and event == ordinal[source],
                         f"missing, duplicate or out-of-order event ordinal at source {source}: {event!r}")
        _assert_evidence(row.get("simulation_tick") == rows[source]["simulation_tick"]
                         and row["event"]["tick"] == row["simulation_tick"]
                         and isinstance(row["event"].get("kind"), str),
                         f"event {source}/{event} does not match its simulation tick")
        events[source, event] = row
        ordinal[source] += 1
        previous = source
    return events


def _validate_source_frames(frames):
    """Check the expansion rules used by the production capture v1 scheduler."""
    for source, group in groupby(frames, key=lambda row: row["source_index"]):
        rows = list(group)
        first = rows[0]
        holds = first["extra_holds"]
        final_ko, mini_ko = first["ko_split"], first["mini_ko_split"]
        _assert_evidence(_index(holds) and type(final_ko) is bool and type(mini_ko) is bool
                         and not (final_ko and mini_ko), f"invalid hold/KO metadata at source {source}")
        split = holds > 0 and (final_ko or mini_ko)
        interpolated = first["kind"] == "interpolated"
        if interpolated:
            _assert_evidence(not split and len(rows) > 1, f"invalid interpolated source {source}")
        else:
            _assert_evidence(len(rows) == 1 + holds, f"incorrect hold expansion at source {source}")
        for subframe, row in enumerate(rows):
            if split:
                expected_kind = "shatter" if subframe == holds else "pre_shatter_hold"
            elif interpolated:
                expected_kind = "interpolated"
            else:
                expected_kind = "hold" if subframe else "base"
            alpha = subframe / len(rows) if interpolated else None
            _assert_evidence(_index(row["subframe"]) and row["subframe"] == subframe
                             and row["kind"] == expected_kind
                             and row["interpolation_alpha"] == alpha
                             and row["extra_holds"] == holds and row["ko_split"] is final_ko
                             and row["mini_ko_split"] is mini_ko,
                             f"invalid display mapping for source {source}, subframe {subframe}")


def _presentation_index(side, simulation, events):
    m = side["manifest"]
    output_count = m["result"]["output_frames"]
    trim = m["trim_start_source_index"]
    _assert_evidence(_index(output_count) and output_count > 0 and m["planned_output_frames"] == output_count,
                     "invalid planned or actual output frame count")
    _assert_evidence(_index(trim) and trim < len(simulation), "invalid trim source index")
    frames, encoders, scheduled = [], [], []
    for row in side["presentation"]:
        kind = row["kind"]
        if kind in FRAME_KINDS:
            idx = len(frames)
            lo = frames[-1]["source_index"] if frames else trim
            source = row["source_index"]
            _assert_evidence(_index(source) and lo <= source <= lo + bool(frames)
                             and source < len(simulation) and _index(row["output_frame"])
                             and row["output_frame"] == idx,
                             f"missing, duplicate or out-of-order presentation frame {idx}")
            _assert_evidence(row["audio_sample_frame_offset"] == SAMPLES_PER_FRAME * idx,
                             f"incorrect frame-to-sample offset for frame {idx}")
            frames.append(row)
        elif kind == "encoder_frame":
            _assert_evidence(_index(row["output_frame"]) and row["output_frame"] == len(encoders),
                             f"unexpected encoder frame {row['output_frame']!r}")
            encoders.append(row)
        elif kind in EVENT_KINDS:
            scheduled.append(row)
        else:
            raise ValueError(f"unknown presentation record kind {kind!r}")
    _assert_evidence(len(frames) == len(encoders) == output_count,
                     f"presentation/encoder counts {len(frames)}/{len(encoders)} differ from {output_count}")
    _assert_evidence(frames[-1]["source_index"] == len(simulation) - 1,
                     "presentation stops before the final observed simulation record")
    _assert_evidence(m["capture_window"]["first_output_frame"] == 0
                     and m["capture_window"]["last_output_frame"] == output_count - 1,
                     "capture window does not cover the complete output")
    _validate_source_frames(frames)
    _validate_event_anchors(scheduled, frames, events, trim, _procedural_sfx(side))
    return {"frames": frames, "scheduled": scheduled, "count": output_count}


def _procedural_sfx(side):
    m = side["manifest"]
    effective = m.get("effective_export_settings", {})
    return effective.get("procedural_sfx_enabled", m["export_settings"].get("procedural_sfx_enabled"))


def _validate_event_anchors(scheduled, frames, events, trim, procedural_sfx):
    source_start = {}
    source_shatter = {}
    for row in frames:
        source = row["source_index"]
        source_start.setdefault(source, row["output_frame"])
        if row["kind"] == "shatter":
            source_shatter[source] = row["output_frame"]
    visited = set()
    previous_batch, next_ordinal, previous_frame = -1, 0, -1
    for row in scheduled:
        key = _event_key(row)
        _assert_evidence(key in events and key not in visited, f"unbound or repeated mixer event {key}")
        visited.add(key)
        kind, frame, offset = row["kind"], row["output_frame"], row["audio_sample_frame_offset"]
        source = row["source_index"]
        if source < trim:
            _assert_evidence(kind == "trimmed_event" and frame is None and offset is None,
                             f"incorrect trim treatment at event {key}")
            continue
        event = events[key]["event"]
        shatter = source_shatter.get(source)
        expected_batch = ("elimination" if event["kind"] == "eliminated" else "blow") if shatter is not None else "all"
        expected_frame = shatter if expected_batch == "elimination" else source_start.get(source)
        _assert_evidence(_index(frame) and frame == expected_frame,
                         f"audio event {key} has incorrect output frame {frame}; expected {expected_frame}")
        if not procedural_sfx:
            _assert_evidence(kind == "event_without_sfx" and offset is None
                             and row["voice_status"] == "procedural_sfx_disabled",
                             f"incorrect no-SFX mapping at event {key}")
            continue
        _assert_evidence(kind == "audio_event" and offset == SAMPLES_PER_FRAME * frame
                         and row["batch_kind"] == expected_batch,
                         f"incorrect batch or audio sample offset at event {key}")
        batch = row["mixer_batch_ordinal"]
        _assert_evidence(_index(batch) and batch >= previous_batch and frame >= previous_frame,
                         f"out-of-order batch at event {key}")
        if batch != previous_batch:
            if previous_batch >= 0:
                _assert_evidence(batch == previous_batch + 1,
                                 f"non-contiguous mixer batch ordinal at event {key}: {batch} after {previous_batch}")
            next_ordinal = 0
        elif previous_frame >= 0:
            _assert_evidence(frame == previous_frame,
                             f"distinct frames share mixer batch {batch} at event {key}")
        _assert_evidence(_index(row["ordinal_in_batch"]) and row["ordinal_in_batch"] == next_ordinal,
                         f"invalid mixer ordinal at event {key}")
        emitted = row["emitted_voice_count"]
        status = "emitted" if emitted else "no_voice_suppressed_or_no_recipe"
        _assert_evidence(_index(emitted) and row["voice_status"] == status, f"invalid voice status at event {key}")
        previous_batch, next_ordinal, previous_frame = batch, next_ordinal + 1, frame
    _assert_evidence(len(visited) == len(events),
                     f"presentation maps {len(visited)} of {len(events)} simulation events")


def _validate_pcm(side, count):
    pcm = side.get("pcm")
    if _procedural_sfx(side):
        if pcm is None:
            return "NOT_EVALUATED", "procedural PCM sidecar is missing"
        if (pcm.sample_rate_hz, pcm.channels, pcm.sample_format, pcm.sample_frames) != (
            48_000, 2, "pcm_s16le", count * SAMPLES_PER_FRAME,
        ):
            return "FAIL", "production PCM does not satisfy the stereo 48 kHz / 800 samples per frame contract"
    elif pcm is not None:
        return "FAIL", "unexpected production PCM while procedural SFX is disabled"
    return "PASS", None


def _validate_timeline(side, label):
    group = "engineering_invariants"
    actual = [len(side[key]) for key in ("simulation", "events", "presentation")]
    bounds = side["manifest"].get("record_counts")
    if bounds != actual:
        return gate(f"{label}_timeline", group, "FAIL", reason="manifest record counts do not match",
                    expected=bounds, observed=actual), None
    try:
        simulation = _state_index(side)
        events = _event_index(side, simulation)
        mapping = _presentation_index(side, simulation, events)
        anchor = _validate_result_hash_anchor(side, simulation, events, mapping)
        mapping["result_hash_anchor"] = anchor
    except (ValueError, KeyError, TypeError) as error:
        return gate(f"{label}_timeline", group, "FAIL", reason=str(error), observed_counts=actual), None
    split = [{
        name: row[name] for name in ("batch_kind", "source_index", "original_event_ordinal",
                                    "output_frame", "audio_sample_frame_offset")
    } for row in mapping["scheduled"] if row.get("batch_kind") in ("blow", "elimination")]
    return gate(f"{label}_timeline", group, "PASS", observed_counts=actual,
                result_hash_anchor=anchor,
                split_audio_anchors=split[:40], split_audio_anchor_count=len(split)), mapping


def _semantic_input(side):
    m = side["manifest"]
    return {**side.get("semantic", {
        "config": side["config"], "export_settings": m["export_settings"],
        "effective_export_settings": m.get("effective_export_settings"),
    }), "effective_seed": m["effective_seed"],
        "capture_schema_version": m["capture_schema_version"],
        "output_contract": {k: m["output"][k] for k in ("width", "height", "fps")},
        "audio_format": m.get("audio_format")}


def _fingerprint_check(a, b):
    group = "input_comparability"
    manifests = [side["manifest"] for side in (a, b)]
    digests = [m.get("configuration_fingerprint") or {} for m in manifests]
    if not all(_is_sha256(x.get("value")) and x.get("path_identity_lossless") is True for x in digests):
        return gate("configuration_fingerprint", group, "NOT_EVALUATED",
                    reason="lossless capture fingerprint evidence is unavailable")
    definitions = ("algorithm", "version", "format")
    if any(digests[0].get(name) != digests[1].get(name) for name in definitions):
        return gate("configuration_fingerprint", group, "INCOMPARABLE", reason="fingerprint definitions differ")
    observed = [x["value"] for x in digests]
    if observed[0] == observed[1]:
        return gate("configuration_fingerprint", group, "PASS", observed=observed)
    # A positive comparison of normalized semantics precedes this check.
    # A raw config/path difference is explainable only via the validated
    # normalization in the loader. Never reserialize Rust's fingerprint input.
    raw_differences = first_difference(
        (a["config"], manifests[0]["export_settings"]),
        (b["config"], manifests[1]["export_settings"]),
    )
    if raw_differences and a.get("semantic") is not None and b.get("semantic") is not None:
        return gate("configuration_fingerprint", group, "PASS",
                    reason="path-bearing inputs differ after explicit content identities were verified",
                    observed=observed, first_raw_difference=raw_differences)
    return gate("configuration_fingerprint", group, "INCOMPARABLE",
                reason="fingerprints differ without a verified relocation", observed=observed)


def _initial_checks(a, b, policy):
    group = "engineering_invariants"
    observed = [{"tick": side["simulation"][0]["simulation_tick"],
                 "sha256": side["simulation"][0]["state_hash_sha256"]} for side in (a, b)]
    initial = _exact("initial_observed", group, *observed)
    initial.update(expected=observed[0], observed=observed[1], policy=policy["initial_state_policy"])
    legacy = policy["initial_state_policy"] == "legacy_tick1" and all(
        side["manifest"]["capture_schema_version"] == 1 for side in (a, b)
    )
    observations = [side.get("initial_pre_step") for side in (a, b)]
    if all(record is not None for record in observations):
        pre = _exact("initial_pre_step", group, *observations)
        pre.update(policy=policy["initial_state_policy"], legacy_tick1_applied=False,
                   simulation_tick=0, pre_step_render_snapshot_verified=pre["status"] == "PASS",
                   full_initialization_state_verified=False)
        return [initial, pre]
    required = policy["acceptance_profile"] != "diagnostic" and not legacy
    reason = "at least one capture has no pre-step render snapshot"
    return [initial, gate("initial_pre_step", group, "NOT_EVALUATED", required,
                           reason, policy=policy["initial_state_policy"], legacy_tick1_applied=legacy,
                           pre_step_render_snapshot_verified=False,
                           full_initialization_state_verified=False)]


def _ordered_evidence(gate_id, group, baseline, candidate):
    check = _exact(gate_id, group, baseline, candidate)
    difference = check["first_difference"]
    if difference is not None:
        row_index = difference["path"][0] if difference["path"] else min(len(baseline), len(candidate))
        for label, rows in (("baseline_row", baseline), ("candidate_row", candidate)):
            if row_index < len(rows):
                row = rows[row_index]
                context = {key: row[key] for key in ("source_index", "simulation_tick", "output_frame",
                                                    "original_event_ordinal", "kind") if key in row}
                if "simulation_tick" not in context and _index(context.get("source_index")):
                    context["simulation_tick"] = context["source_index"] + 1
                difference[label] = context
    return check


def _preview_identity(package):
    m = package["manifest"]
    w = m.get("window") or {}
    selection = m.get("selection") or {}
    settings = m.get("effective_settings") or {}
    return {
        "mode": m["mode"], "selection": selection,
        "window": {k: w.get(k) for k in ("first_global_frame", "last_global_frame",
                                        "start_sample_frame", "end_sample_frame", "sample_rate",
                                        "samples_per_frame", "local_frame_count")},
        "selection_flags": {k: settings.get(k) for k in ("include_eliminations", "include_movement_sfx")},
    }


_VOICE_ANCHOR_FIELDS = (
    "source_index", "original_event_ordinal", "mixer_batch_ordinal", "ordinal_in_batch",
    "batch_kind", "output_frame", "start_sample", "origin", "bus", "hitstop_tier",
)
_EVENT_ANCHOR_FIELDS = (
    "source_index", "original_event_ordinal", "mixer_batch_ordinal",
    "ordinal_in_batch", "batch_kind", "output_frame", "audio_sample_frame_offset",
)


def _fields(row, keys):
    return {key: row.get(key) for key in keys}


def _affected_ids(scope, side):
    allowed_weapons = set(scope.get("weapon_ids", []))
    allowed_runners = set(scope.get("runner_ids", []))
    if scope.get("weapon_id"):
        allowed_weapons.add(scope["weapon_id"])
    if scope.get("runner_id"):
        allowed_runners.add(scope["runner_id"])
    runner_weapons = {
        runner["id"]: runner["weapon"]["id"] for runner in side["config"].get("contestants", [])
        if isinstance(runner.get("weapon"), dict) and "id" in runner["weapon"]
    }
    return allowed_weapons, allowed_runners, runner_weapons


def _protected_voice_mapping(row, events, side, scope, identities):
    """Keep generic cue kinds stable. A scoped Signature activation can use a new recipe."""
    evidence = _fields(row, _VOICE_ANCHOR_FIELDS)
    event = events.get((row["source_index"], row["original_event_ordinal"]), {})
    weapon_ids, runner_ids, runner_weapons = identities
    runner = event.get("runner_id")
    selected = runner in runner_ids or runner_weapons.get(runner) in weapon_ids
    window = scope.get("cue_window")
    if window is not None:
        selected = selected and window[0] <= row["output_frame"] <= window[1]
    can_replace = (
        scope["kind"] in ("sfx-only", "combined") and selected and row["origin"] == "event"
        and event.get("kind") == "ultimate_activated"
        and side["simulation"][row["source_index"]].get("ultimate_mode") == "signature"
    )
    if not can_replace:
        evidence["sfx_kind"] = row.get("sfx_kind")
    return evidence


def _observer_covers_window(package, capture, sim_count=None):
    w = package["manifest"]["window"]
    records = package["audio_events"]
    first, last, start, end = (w[k] for k in ("first_global_frame", "last_global_frame",
                                            "start_sample_frame", "end_sample_frame"))
    _assert_evidence(_index(first) and _index(last) and first <= last < capture["count"]
                     and start == first * SAMPLES_PER_FRAME and end == (last + 1) * SAMPLES_PER_FRAME,
                     "invalid SFX observer window")
    expected = [row for row in capture["scheduled"]
                if row["kind"] == "audio_event" and first <= row["output_frame"] <= last]
    _assert_evidence(len(expected) == len(records),
                     f"SFX observer covers {len(records)} of {len(expected)} required window event records")
    for source, record in zip(expected, records):
        _assert_evidence(_fields(source, _EVENT_ANCHOR_FIELDS) == _fields(record, _EVENT_ANCHOR_FIELDS)
                         and source["emitted_voice_count"] == record["outcome"]["emitted_voice_count"],
                         f"SFX observer event {_event_key(record)} disagrees with its capture")
    previous = -1
    for voice in package["voices"]:
        ordinal = voice["voice_ordinal"]
        out_frame = voice["output_frame"]
        duration = voice["duration_samples"]
        first_sample, end_sample = voice["start_sample"], voice["end_sample"]
        _assert_evidence(_index(ordinal) and ordinal > previous
                         and _index(out_frame) and out_frame < capture["count"]
                         and type(duration) is int and duration > 0
                         and type(first_sample) is int and first_sample == out_frame * SAMPLES_PER_FRAME
                         and type(end_sample) is int and end_sample == first_sample + duration
                         and first_sample < end and end_sample > start,
                         f"invalid SFX voice ordering or overlap at voice {ordinal!r}")
        if sim_count is not None and voice.get("source_index") is not None:
            _assert_evidence(_index(voice["source_index"]) and voice["source_index"] < sim_count,
                             f"voice {ordinal} references out-of-range source_index {voice['source_index']!r}")
        was_pre_window = first_sample < start
        _assert_evidence(voice["pre_window_tail_overlap"] is was_pre_window,
                         f"wrong SFX pre-window overlap at voice {ordinal}")
        if voice["origin"] == "fallback_ko_punch":
            _assert_evidence(voice["original_event_ordinal"] is None and voice["ordinal_in_batch"] is None,
                             "fallback KO audio unexpectedly claims event identity")
        previous = ordinal
    return first, last


def _observation_checks(a, b, mappings, policy):
    group = "engineering_invariants"
    packages = [side.get("sfx", {}) for side in (a, b)]
    scope = policy["scope"]
    cues_required = policy["acceptance_profile"] != "diagnostic" and any(_procedural_sfx(side) for side in (a, b))
    comparable_windows = []
    checks = []
    sides = (a, b)
    voice_evidence = [
        ({_event_key(row): row["event"] for row in side["events"]}, _affected_ids(scope, side))
        for side in sides
    ] if any(packages) else None
    for name in sorted(set(packages[0]) | set(packages[1])):
        combo = [side.get(name) for side in packages]
        if any(item is None for item in combo):
            checks.append(gate(f"sfx:{name}", group, "NOT_EVALUATED", reason="missing paired SFX package"))
            continue
        if all(item["manifest"].get("window") is None for item in combo):
            continue  # Recipe payloads have no capture event window.
        identity = _exact(f"sfx_identity:{name}", "input_comparability",
                          _preview_identity(combo[0]), _preview_identity(combo[1]), mismatch="INCOMPARABLE")
        checks.append(identity)
        if identity["status"] != "PASS":
            continue
        try:
            windows = [_observer_covers_window(p, m, sim_count=len(s["simulation"]))
                       for p, m, s in zip(combo, mappings, sides)]
        except (ValueError, TypeError, KeyError) as error:
            checks.append(gate(f"sfx:{name}", group, "FAIL", reason=str(error)))
            continue
        comparable_windows.append(windows[0])
        checks.append(_exact(f"sfx_events:{name}", group, combo[0]["audio_events"], combo[1]["audio_events"]))
        # Duration can move a historical tail into or out of a later window.
        # Its onset remains protected by an observation covering that earlier frame.
        anchors = [[_protected_voice_mapping(row, events, side, scope, identities)
                    for row in item["voices"] if row["output_frame"] >= windows[0][0]]
                   for item, side, (events, identities) in zip(combo, sides, voice_evidence)]
        checks.append(_exact(f"sfx_voices:{name}", group, *anchors))
        if scope["kind"] == "vfx-only":
            checks.append(_exact(f"sfx_protected_voice_metadata:{name}", "authorized_change_scope",
                                 combo[0]["voices"], combo[1]["voices"]))
            payloads = [{
                path: item["entry"].get("sha256_pcm") for path, item in p.get("wavs", {}).items()
            } for p in combo]
            checks.append(_exact(f"sfx_protected_payloads:{name}", "authorized_change_scope", *payloads))
    if cues_required:
        # Acceptance must affirm cooldown and voice evidence over the required
        # capture horizon. More pre/post-roll can be supplied in additional packages.
        end = 0
        for first, last in sorted(comparable_windows):
            if first > end:
                break
            end = max(end, last + 1)
        expected = mappings[0]["count"]
        checks.append(gate("sfx_observer_coverage", group, "PASS" if end >= expected else "NOT_EVALUATED",
                           reason=None if end >= expected else "SFX observation does not cover the full cue horizon",
                           observed_prefix_frame_count=end, expected_frame_count=expected,
                           observed_windows=[list(window) for window in comparable_windows]))
    return checks


def compare_engineering(a, b, policy):
    policy = validate_policy(policy)
    group = "engineering_invariants"
    comparable = _exact("semantic_inputs", "input_comparability",
                        _semantic_input(a), _semantic_input(b), mismatch="INCOMPARABLE")
    checks = [comparable]
    if comparable["status"] != "PASS":
        checks.append(gate("capture_engineering", group, "INCOMPARABLE", reason="semantic inputs differ"))
        return checks
    fingerprint = _fingerprint_check(a, b)
    checks.append(fingerprint)
    profiles_require_inventory = policy["acceptance_profile"] != "diagnostic"
    inventories = [side.get("inventory_complete") is True for side in (a, b)]
    checks.append(gate("external_inventory", "artifact_integrity",
                       "PASS" if all(inventories) else "NOT_EVALUATED", profiles_require_inventory,
                       None if all(inventories) else "external source inventory is incomplete or absent",
                       observed=inventories))
    mappings = []
    for side, label in ((a, "baseline"), (b, "candidate")):
        check, mapping = _validate_timeline(side, label)
        checks.append(check)
        mappings.append(mapping)
        if mapping is not None:
            status, reason = _validate_pcm(side, mapping["count"])
            checks.append(gate(f"{label}_pcm_contract", group, status, reason=reason,
                               expected_sample_frames=mapping["count"] * SAMPLES_PER_FRAME if _procedural_sfx(side) else None))
    if any(mapping is None for mapping in mappings):
        return checks
    if fingerprint["status"] != "PASS":
        checks.append(gate("capture_engineering", group, fingerprint["status"],
                           reason="lossless configuration fingerprint equivalence was not established"))
        return checks
    checks.extend(_initial_checks(a, b, policy))
    checks.extend(_ordered_evidence(id, group, a[key], b[key]) for id, key in (
        ("ordered_simulation", "simulation"), ("ordered_events", "events"),
        ("ordered_presentation", "presentation"),
    ))
    summary_keys = ("output_frames", "start_tick", "first_contact_tick", "final_state_hash",
                    "final_export_audio_enabled")
    checks.append(_exact("final_and_export_summary", group, _fields(a["manifest"]["result"], summary_keys),
                         _fields(b["manifest"]["result"], summary_keys)))
    checks.append(_exact("result_hash_anchor", group, mappings[0]["result_hash_anchor"],
                         mappings[1]["result_hash_anchor"]))
    checks.extend(_observation_checks(a, b, mappings, policy))
    return checks


def _same_path(a, b):
    if a is None or b is None:
        return False
    left, right = Path(a), Path(b)
    if left.resolve() == right.resolve():
        return True
    try:
        return left.samefile(right)
    except OSError:
        return False


def protected_pcm(a, b, *, group="authorized_change_scope"):
    """Check exact production PCM payload under eligible build conditions."""
    pcms = [side.get("pcm") for side in (a, b)]
    if all(wav is None for wav in pcms) and all(_procedural_sfx(side) is False for side in (a, b)):
        return gate("protected_pcm", group, "PASS", reason="procedural SFX disabled on both sides")
    if any(wav is None for wav in pcms):
        return gate("protected_pcm", group, "NOT_EVALUATED", reason="paired production PCM evidence is missing")
    fields = ("sample_format", "channels", "sample_rate_hz", "sample_frames")
    layouts = [tuple(getattr(wav, key) for key in fields) for wav in pcms]
    if layouts[0] != layouts[1]:
        return gate("protected_pcm", group, "INCOMPARABLE", reason="PCM format or interval differs")
    if not _same_path(getattr(pcms[0], "path", a.get("root")), getattr(pcms[1], "path", b.get("root"))):
        provenance = [side.get("provenance", {}) for side in (a, b)]
        for field in ("build_profile", "target"):
            values = [doc.get(field) for doc in provenance]
            if not all(values):
                return gate("protected_pcm", group, "NOT_EVALUATED", reason=f"missing {field} provenance")
            if values[0] != values[1]:
                return gate("protected_pcm", group, "INCOMPARABLE", reason=f"PCM {field} differs")
        for field in ("architecture", "target_features", "dsp_environment"):
            if provenance[0].get(field) != provenance[1].get(field):
                return gate("protected_pcm", group, "INCOMPARABLE", reason=f"PCM {field} provenance differs")
    return _exact("protected_pcm", group, pcms[0].sha256_pcm, pcms[1].sha256_pcm)


def _check_scope_identity(scope, side):
    allowed_weapons, allowed_runners, runner_weapons = _affected_ids(scope, side)
    if not (allowed_weapons or allowed_runners):
        return "NOT_EVALUATED", "affected weapon or runner is not identified"
    if not allowed_weapons.issubset(set(runner_weapons.values())) or not allowed_runners.issubset(runner_weapons):
        return "INCOMPARABLE", "declared affected identity is absent from the resolved roster"
    if allowed_runners and allowed_weapons and not {runner_weapons[key] for key in allowed_runners}.issubset(allowed_weapons):
        return "INCOMPARABLE", "declared runner and weapon do not match in the resolved roster"
    window = scope.get("cue_window")
    if window is not None and window[1] >= side["manifest"]["result"]["output_frames"]:
        return "INCOMPARABLE", "declared cue window exceeds the production timeline"
    return "PASS", None


def _protected_region_gate(policy, visual, group):
    pr = visual.get("protected_regions") or {}
    declared = bool(policy.get("protected_region_masks"))
    if declared:
        status = pr.get("status", "NOT_EVALUATED")
        return [gate("protected_regions", group, status, required=True, reason=pr.get("reason"))]
    if visual.get("protected_regions_equal") is False or pr.get("status") == "FAIL":
        return [gate("protected_regions", group, "FAIL", reason="protected region changed under validated mask")]
    if pr.get("status") == "PASS":
        return [gate("protected_regions", group, "PASS", reason=None)]
    return []


def scope_checks(a, b, policy, visual):
    policy = validate_policy(policy)
    group = "authorized_change_scope"
    scope = policy["scope"]
    kind = scope["kind"]
    acceptance = policy["acceptance_profile"] != "diagnostic"
    visual = visual or {}
    if kind == "diagnostic":
        return [gate("scope_declaration", group, "NOT_EVALUATED", acceptance,
                     "no authorized artistic change scope was evaluated"),
                *_protected_region_gate(policy, visual, group)]
    if kind == "shared":
        return [gate("scope_declaration", group, "NEEDS_REVIEW",
                     reason="shared production policy changes require separate approval and gate support",
                     approval_ref=scope.get("approval_ref"),
                     approval_reference_authenticated=False),
                *_protected_region_gate(policy, visual, group)]
    checks = [gate("scope_declaration", group, "PASS", observed=kind,
                   approval_ref=scope.get("approval_ref"), approval_reference_authenticated=False)]
    if acceptance:
        for label, side in (("baseline", a), ("candidate", b)):
            status, reason = _check_scope_identity(scope, side)
            checks.append(gate(f"{label}_scope_identity", group, status, reason=reason))
    if kind == "vfx-only":
        checks.append(protected_pcm(a, b))
    if kind == "sfx-only":
        prov_status = visual.get("render_provenance_status", "NOT_EVALUATED")
        prov_reason = visual.get("render_provenance_reason")
        exact_raw = visual.get("raw_equal")
        raw_complete = visual.get("required_raw_complete") is True
        if exact_raw is False:
            checks.append(gate("protected_raw_rgba", group, "FAIL", reason="protected raw RGBA samples differ"))
        elif prov_status == "INCOMPARABLE":
            checks.append(gate("protected_raw_rgba", group, "INCOMPARABLE",
                               reason=prov_reason or "render provenance differs"))
        else:
            available = exact_raw is True and raw_complete
            checks.append(gate("protected_raw_rgba", group, "PASS" if available else "NOT_EVALUATED",
                               reason=None if available else (prov_reason or "required eligible raw samples are missing")))
        exact_decoded = visual.get("decoded_equal")
        eligible = visual.get("decoded_eligible") is True and visual.get("decoded_full") is True
        if prov_status == "INCOMPARABLE" or visual.get("decoded_comparison_compatible") is False:
            status = "INCOMPARABLE" if visual.get("media_valid") else "NOT_EVALUATED"
            reason = prov_reason or "decoded stream provenance is incompatible"
        elif eligible and type(exact_decoded) is bool:
            status = "PASS" if exact_decoded else "FAIL"
            reason = None if status == "PASS" else "protected decoded video differs"
        else:
            status = "NOT_EVALUATED"
            reason = prov_reason or "full eligible decoded video is unavailable"
        checks.append(gate("protected_decoded_video", group, status, reason=reason))
    checks.extend(_protected_region_gate(policy, visual, group))
    return checks


def _utc_timestamp(value):
    result = datetime.fromisoformat(value)
    if result.utcoffset() != timedelta(0):
        raise ValueError("invocation timestamp must be UTC")
    return result


def _invocation_target(path, cwd=None):
    target = Path(path)
    if not target.is_absolute():
        if not cwd or not Path(cwd).is_absolute():
            raise ValueError("relative invocation path requires its recorded absolute cwd")
        target = Path(cwd) / target
    return target


def _argv_without_outputs(argv, *, cwd, role_paths, observer_argument=None):
    stripped = [Path(argv[0]).name]
    args = iter(argv[1:])
    found = set()
    for word in args:
        name, equals, inline_value = word.partition("=")
        if name in role_paths:
            if name in found:
                raise ValueError(f"duplicate invocation output option {name}")
            actual = inline_value if equals else next(args, None)
            if not actual or not _same_path(_invocation_target(actual, cwd), role_paths[name]):
                raise ValueError(f"invocation {name} does not match its bound output")
            found.add(name)
        elif word != observer_argument:
            stripped.append(word)
    return stripped, found


def _validate_invocation(side, mode):
    d = side["invocation"]
    invocation_id = d["invocation_id"]
    _assert_evidence(isinstance(invocation_id, str) and invocation_id.strip(), "missing invocation_id")
    start, end = (_utc_timestamp(d[key]) for key in ("started_at", "finished_at"))
    _assert_evidence(start < end, "invocation time interval is not increasing")
    executable = d["executable_sha256"]
    _assert_evidence(_is_sha256(executable) and executable == side["provenance"].get("executable_sha256"),
                     "invocation executable is not bound to the supplied build provenance")
    _assert_evidence(isinstance(d["command_configuration"], dict) and bool(d["command_configuration"]),
                     "invocation lacks recorded command configuration")
    argv = d["argv"]
    _assert_evidence(isinstance(argv, list) and bool(argv) and all(isinstance(arg, str) for arg in argv),
                     "invocation argv must contain the executable and arguments")
    cwd = d.get("cwd")
    if mode == "dsp-observer":
        outputs = {"payload": side["payload"]}
        output_flags = {"--out": side["payload"], "--output": side["payload"]}
    else:
        outputs = {"video": side["video"]}
        output_flags = {"--out": side["video"]}
        if mode == "capture-observer":
            outputs["summary"] = side["summary_path"]
        capture = side.get("capture_manifest")
        if mode == "repeat":
            capture = side["capture"] / "manifest.json"
        if mode == "capture-observer" and d.get("observer_enabled") is True:
            _assert_evidence(capture is not None, "observer ON lacks its capture manifest")
        if capture is not None:
            outputs["capture_manifest"] = capture
            output_flags["--capture-dir"] = capture.parent
    declared = {}
    for role, actual in outputs.items():
        record = d["outputs"][role]
        original = _invocation_target(record["path"], cwd)
        _no_reparse(original)
        _no_reparse(Path(actual))
        _assert_evidence(original.resolve() == Path(actual).resolve(),
                         f"{role} does not refer to the original invocation output location")
        _assert_evidence(_is_sha256(record.get("sha256")) and record["sha256"] == checked_sha256(Path(actual)),
                         f"{role} digest does not match the invocation output")
        declared[role] = original
    observer_arg = d.get("observer_argument") if mode == "dsp-observer" else None
    if mode == "dsp-observer":
        _assert_evidence(observer_arg in ("--observe", "--observe-dsp", "--observer", "--capture-observations")
                         and (observer_arg in argv) is d.get("observer_enabled"),
                         "DSP observer mode requires an explicit observer_argument toggled in argv")
    normalized, found = _argv_without_outputs(argv, cwd=cwd, role_paths=output_flags, observer_argument=observer_arg)
    if mode == "dsp-observer":
        if not found:
            # A single explicit positional payload is a valid DSP output argument.
            candidates = [arg for arg in normalized[1:] if not arg.startswith("-") and
                          (Path(arg).is_absolute() or cwd) and _same_path(_invocation_target(arg, cwd), side["payload"])]
            _assert_evidence(len(candidates) == 1, "DSP invocation argv does not name its bound payload")
            normalized.remove(candidates[0])
        else:
            _assert_evidence(len(found) == 1, "DSP invocation specifies multiple output switches")
    else:
        _assert_evidence(found == set(output_flags), "render invocation argv does not name all bound outputs")
    return executable, d["command_configuration"], normalized, declared


def independent_invocations(a, b, mode="repeat"):
    group = "candidate_repeatability"
    identifier = "invocation_independence"
    if mode not in ("repeat", "capture-observer", "dsp-observer"):
        raise ValueError("unknown independent invocation mode")
    role = "payload" if mode == "dsp-observer" else "video"
    if _same_path(a.get(role, a.get("root")), b.get(role, b.get("root"))):
        return [gate(identifier, group, "FAIL", reason="both inputs reuse the same execution output")]
    if any(not isinstance(side.get("invocation"), dict) for side in (a, b)):
        return [gate(identifier, group, "NOT_EVALUATED", reason="two invocation records are required")]
    docs = [side["invocation"] for side in (a, b)]
    if mode in ("capture-observer", "dsp-observer") and not (
            docs[0].get("observer_enabled") is True and docs[1].get("observer_enabled") is False):
        return [gate(identifier, group, "FAIL", reason="expected observer ON then OFF")]
    if mode == "dsp-observer" and docs[0].get("observer_argument") != docs[1].get("observer_argument"):
        return [gate(identifier, group, "INCOMPARABLE", reason="DSP observer option identity differs")]
    try:
        values = [_validate_invocation(side, mode) for side in (a, b)]
    except (ValueError, TypeError, KeyError, OSError) as error:
        return [gate(identifier, group, "FAIL", reason=f"invalid invocation evidence: {error}")]
    if docs[0]["invocation_id"] == docs[1]["invocation_id"]:
        return [gate(identifier, group, "FAIL", reason="invocation records share invocation_id")]
    times = [tuple(_utc_timestamp(doc[field]) for field in ("started_at", "finished_at")) for doc in docs]
    if times[0] == times[1]:
        return [gate(identifier, group, "FAIL", reason="invocation records share one execution interval")]
    first, second = values
    for key in first[3].keys() & second[3].keys():
        if _same_path(first[3][key], second[3][key]):
            return [gate(identifier, group, "FAIL", reason=f"invocations reuse their original {key} output")]
    env_fields = ("build_profile", "target", "adapter", "backend", "driver", "ffmpeg_version",
                  "architecture", "target_features", "dsp_environment")
    condition_check = _exact("invocation_conditions", group, [*first[:3], _fields(a["provenance"], env_fields)],
                             [*second[:3], _fields(b["provenance"], env_fields)], mismatch="INCOMPARABLE")
    return [gate(identifier, group, "PASS", reason="distinct recorded invocations and bound original outputs",
                 execution_authenticity_attested=False, mode=mode), condition_check]


REQUIRED_DSP_OBSERVER_RELEASE_TESTS = {
    "audio::tests::observed_mixer_matches_unobserved_samples_across_combo_ducking_pan_and_ko_fallback":
        "mixer_observed_vs_unobserved_parity",
    "detailed_mixer_observer_matches_production_and_distinguishes_suppression":
        "detailed_audio_mix_observer_parity",
    "synthesize_with_components_matches_synthesize_bit_identically_for_all_14_recipes":
        "component_synthesis_observer_parity",
    "export::tests::prepare_audio_diagnostic_matches_production_pcm_and_observes_mini_ko_and_final_ko":
        "diagnostic_replay_production_pcm_parity",
}
OPTIONAL_SUPPLEMENTARY_OBSERVER_TESTS = {
    "export::tests::capture_observer_preserves_production_state_pixels_and_pcm":
        "capture_observer_export_invariance",
}
_DSP_EXPECTED_TEST_TARGETS = {
    "audio::tests::observed_mixer_matches_unobserved_samples_across_combo_ducking_pan_and_ko_fallback": ("lib", "lib"),
    "detailed_mixer_observer_matches_production_and_distinguishes_suppression": ("test", "procedural_sfx"),
    "synthesize_with_components_matches_synthesize_bit_identically_for_all_14_recipes": ("test", "procedural_sfx"),
    "export::tests::prepare_audio_diagnostic_matches_production_pcm_and_observes_mini_ko_and_final_ko": ("lib", "lib"),
    "export::tests::capture_observer_preserves_production_state_pixels_and_pcm": ("lib", "lib"),
}
_COMMIT_SHA = re.compile(r"[0-9a-f]{40}\Z")
_TEST_RESULT_RE = re.compile(
    r"test result:\s+(ok|FAILED)\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;\s+(\d+)\s+ignored;"
)
_CONCAT_LINE_RE = re.compile(r"^file '([^']+)'\Z")


def _pos_finite_num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def _validate_cargo_test_argv(argv: list[str], tid: str, tkind: str, tname: str) -> bool:
    """Validate ordered locked release sim-render cargo test invocation (rejecting --no-run)."""
    if len(argv) < 7 or argv[0] != "cargo" or argv[1] != "test":
        return False
    if "--no-run" in argv:
        return False
    before_sep = argv[2:argv.index("--")] if "--" in argv else argv[2:]
    if "--locked" not in before_sep or "--release" not in before_sep or tid not in before_sep:
        return False
    has_pkg = any(
        (before_sep[i] == "-p" and i + 1 < len(before_sep) and before_sep[i + 1] == "sim-render")
        or before_sep[i] == "-p=sim-render"
        or (before_sep[i] == "--package" and i + 1 < len(before_sep) and before_sep[i + 1] == "sim-render")
        or before_sep[i] == "--package=sim-render"
        for i in range(len(before_sep))
    )
    if not has_pkg:
        return False
    if tkind == "lib":
        return "--lib" in before_sep
    return any(
        (before_sep[i] == "--test" and i + 1 < len(before_sep) and before_sep[i + 1] == tname)
        or before_sep[i] == f"--test={tname}"
        for i in range(len(before_sep))
    )


def _extract_single_flag(argv: list[str], flag: str) -> str | None:
    """Extract a single CLI option value (--flag val or --flag=val); reject duplicates or missing values."""
    values = []
    i = 2
    while i < len(argv):
        tok = argv[i]
        if tok == "--":
            break
        if tok == flag:
            if i + 1 >= len(argv):
                return None
            values.append(argv[i + 1])
            i += 2
            continue
        if tok.startswith(flag + "="):
            values.append(tok.split("=", 1)[1])
        i += 1
    if len(values) != 1 or not values[0]:
        return None
    return values[0]


def _resolve_invocation_arg(arg: str, cwd) -> Path:
    p = Path(arg)
    target = p if p.is_absolute() else _invocation_target(arg, cwd)
    _no_reparse(target)
    return target


def _decode_test_log(raw: bytes) -> str:
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    return raw.decode("utf-8")


def validate_dsp_release_test_evidence(reference, base, candidate_side):
    """Validate typed release-mode Rust DSP observer parity test evidence bound to candidate source/build."""
    from scripts.av_lab.comparison_inputs import (
        IntegrityError, InvalidInput, MAX_INDEX_BYTES, Unavailable, digest_value, local_path, strict_json,
    )

    group = "candidate_repeatability"
    if not isinstance(reference, dict) or not isinstance(reference.get("path"), str):
        raise InvalidInput("evidence_reports.dsp_observer requires path and evidence_sha256")
    expected_sha = digest_value(reference.get("evidence_sha256"), "evidence_reports.dsp_observer.evidence_sha256")
    try:
        ev_path = local_path(reference["path"], base)
        if checked_sha256(ev_path, MAX_INDEX_BYTES) != expected_sha:
            return [gate("dsp_observer", "artifact_integrity", "FAIL",
                         reason="DSP release-test evidence file SHA-256 mismatch")]
        doc = strict_json(ev_path)
    except (InvalidInput, IntegrityError, Unavailable, OSError) as exc:
        return [gate("dsp_observer", "artifact_integrity", "FAIL",
                     reason=f"invalid or unreadable DSP release-test evidence: {exc}")]

    if (
        not isinstance(doc, dict)
        or doc.get("evidence_schema_version") != 1
        or doc.get("evidence_type") != "dsp_observer_release_test_evidence"
    ):
        return [gate("dsp_observer", group, "INCOMPARABLE",
                     reason="unsupported DSP release-test evidence schema or type")]

    ctx = doc.get("build_context")
    cand_prov = candidate_side.get("provenance") or {}
    cand_exe = cand_prov.get("executable_sha256")
    if not isinstance(ctx, dict) or not _is_sha256(cand_exe):
        return [gate("dsp_observer", group, "INCOMPARABLE",
                     reason="missing build_context or candidate executable provenance")]
    if ctx.get("build_profile") != "release" or ctx.get("locked_dependencies") is not True or cand_prov.get("build_profile") != "release":
        return [gate("dsp_observer", group, "INCOMPARABLE",
                     reason="DSP release-test evidence requires locked release profile on both test build and candidate build")]
    commit = ctx.get("source_commit")
    cand_commit = cand_prov.get("source_commit")
    if not isinstance(commit, str) or not _COMMIT_SHA.fullmatch(commit) or not isinstance(cand_commit, str) or commit != cand_commit:
        return [gate("dsp_observer", group, "INCOMPARABLE",
                     reason="DSP release-test source_commit missing or disagrees with candidate build provenance")]
    cand_dirty = cand_prov.get("dirty")
    rust_dirty = ctx.get("rust_source_dirty", ctx.get("dirty"))
    non_rust_only = ctx.get("working_tree_dirty_non_rust_only", False)
    if (
        type(cand_dirty) is not bool
        or type(rust_dirty) is not bool
        or type(non_rust_only) is not bool
        or rust_dirty is not cand_dirty
        or (ctx.get("dirty") is True and rust_dirty is False and non_rust_only is not True)
    ):
        return [gate("dsp_observer", group, "INCOMPARABLE",
                     reason="DSP release-test Rust source dirty state missing or disagrees with candidate build")]
    lock_sha = ctx.get("cargo_lock_sha256")
    cand_lock = cand_prov.get("lock_sha256", cand_prov.get("cargo_lock_sha256"))
    if not _is_sha256(lock_sha) or not _is_sha256(cand_lock) or lock_sha != cand_lock:
        return [gate("dsp_observer", group, "INCOMPARABLE",
                     reason="DSP release-test Cargo.lock SHA-256 missing or disagrees with candidate build")]
    for field in ("target", "rustc", "cargo"):
        val = ctx.get(field)
        cval = cand_prov.get(field)
        if not isinstance(val, str) or not val.strip() or not isinstance(cval, str) or not cval.strip() or val != cval:
            return [gate("dsp_observer", group, "INCOMPARABLE",
                         reason=f"DSP release-test {field} missing or disagrees with candidate build provenance")]
    cli_ref = ctx.get("controlled_production_cli")
    if (
        not isinstance(cli_ref, dict)
        or cli_ref.get("executable_sha256") != cand_exe
        or cli_ref.get("test_binary_distinct_from_production_cli") is not True
    ):
        return [gate("dsp_observer", group, "INCOMPARABLE",
                     reason="DSP release-test evidence does not bind candidate sim-cli executable separately from test binaries")]

    tests = doc.get("tests")
    if not isinstance(tests, list) or not 1 <= len(tests) <= 32:
        return [gate("dsp_observer", group, "INCOMPARABLE", reason="DSP release-test evidence lacks test records")]

    ev_base = ev_path.parent
    seen_ids = {}
    verified_rows = []
    for row in tests:
        if not isinstance(row, dict):
            return [gate("dsp_observer", "artifact_integrity", "FAIL", reason="malformed DSP test record")]
        tid = row.get("test_id")
        if not isinstance(tid, str) or not tid.strip() or tid in seen_ids:
            return [gate("dsp_observer", "artifact_integrity", "FAIL", reason=f"invalid or duplicate test_id: {tid!r}")]
        tkind = row.get("target_kind")
        tname = row.get("target_name")
        gclass = row.get("guarantee_class")
        argv = row.get("argv")
        if (
            row.get("crate") != "sim-render"
            or tkind not in ("lib", "test")
            or not isinstance(tname, str) or not tname.strip()
            or not isinstance(gclass, str) or not gclass.strip()
            or not isinstance(argv, list) or not all(isinstance(a, str) for a in argv)
        ):
            return [gate("dsp_observer", group, "INCOMPARABLE", reason=f"invalid crate/target/argv metadata for {tid}")]
        expected_target = _DSP_EXPECTED_TEST_TARGETS.get(tid)
        if expected_target is not None and (tkind, tname) != expected_target:
            return [gate("dsp_observer", group, "INCOMPARABLE",
                         reason=f"test {tid} declared wrong target {(tkind, tname)}, expected {expected_target}")]
        if not _validate_cargo_test_argv(argv, tid, tkind, tname):
            return [gate("dsp_observer", group, "INCOMPARABLE",
                         reason=f"test argv for {tid} must execute locked release sim-render test without --no-run")]

        inv = row.get("invocation")
        try:
            if not isinstance(inv, dict) or not isinstance(inv.get("invocation_id"), str) or not inv["invocation_id"].strip():
                raise ValueError("missing invocation_id")
            if not (_utc_timestamp(inv["started_at"]) < _utc_timestamp(inv["finished_at"])):
                raise ValueError("invocation timestamps not increasing")
        except (ValueError, KeyError, TypeError) as exc:
            return [gate("dsp_observer", group, "INCOMPARABLE", reason=f"invalid invocation for {tid}: {exc}")]

        tbin = row.get("test_executable")
        if (
            not isinstance(tbin, dict)
            or not isinstance(tbin.get("path"), str)
            or type(tbin.get("bytes")) is not int or tbin["bytes"] <= 0
            or not _is_sha256(tbin.get("sha256"))
        ):
            return [gate("dsp_observer", group, "INCOMPARABLE", reason=f"missing test_executable provenance for {tid}")]
        if tbin["sha256"] == cand_exe:
            return [gate("dsp_observer", group, "INCOMPARABLE",
                         reason=f"test_executable for {tid} must not reuse production sim-cli executable digest")]
        try:
            tbin_path = local_path(tbin["path"], ev_base)
            if not tbin_path.is_file() or tbin_path.stat().st_size != tbin["bytes"] or checked_sha256(tbin_path) != tbin["sha256"]:
                return [gate("dsp_observer", "artifact_integrity", "FAIL",
                             reason=f"test executable missing or size/SHA-256 mismatch on disk for {tid}")]
        except (InvalidInput, IntegrityError, Unavailable, OSError) as exc:
            return [gate("dsp_observer", "artifact_integrity", "FAIL",
                         reason=f"unsafe or unreadable test executable for {tid}: {exc}")]

        log_spec = row.get("log")
        if (
            not isinstance(log_spec, dict)
            or not isinstance(log_spec.get("path"), str)
            or type(log_spec.get("bytes")) is not int or log_spec["bytes"] <= 0
            or not _is_sha256(log_spec.get("sha256"))
        ):
            return [gate("dsp_observer", "artifact_integrity", "FAIL", reason=f"invalid log descriptor for {tid}")]
        try:
            log_path = local_path(log_spec["path"], ev_base)
            if not log_path.is_file():
                raise IntegrityError("missing test log")
            size = log_path.stat().st_size
            if size > MAX_INDEX_BYTES:
                raise Unavailable("test log exceeds index byte limit")
            raw_log = log_path.read_bytes()
            if len(raw_log) != log_spec["bytes"] or hashlib.sha256(raw_log).hexdigest() != log_spec["sha256"]:
                return [gate("dsp_observer", "artifact_integrity", "FAIL",
                             reason=f"test log size or SHA-256 mismatch for {tid}")]
            log_text = _decode_test_log(raw_log)
        except (InvalidInput, IntegrityError, Unavailable, UnicodeDecodeError, OSError) as exc:
            return [gate("dsp_observer", "artifact_integrity", "FAIL",
                         reason=f"unreadable test log for {tid}: {exc}")]

        if "Finished `release` profile" not in log_text:
            return [gate("dsp_observer", group, "INCOMPARABLE",
                         reason=f"test log for {tid} does not attest Finished `release` profile")]
        run_pat = (
            rf"Running\s+unittests\s+\S+\s+\([^)\r\n]*{re.escape(tbin_path.name)}\)"
            if tkind == "lib"
            else rf"Running\s+tests[/\\]{re.escape(tname)}\.rs\s+\([^)\r\n]*{re.escape(tbin_path.name)}\)"
        )
        if not re.search(run_pat, log_text):
            return [gate("dsp_observer", group, "INCOMPARABLE",
                         reason=f"test log for {tid} does not bind executed test binary {tbin_path.name}")]
        if type(row.get("exit_code")) is not int or row["exit_code"] != 0:
            return [gate("dsp_observer", group, "FAIL", reason=f"DSP release test {tid} exited non-zero: {row.get('exit_code')!r}")]
        res_matches = _TEST_RESULT_RE.findall(log_text)
        if len(res_matches) != 1:
            return [gate("dsp_observer", group, "FAIL",
                         reason=f"test log for {tid} must contain exactly one cargo test result summary (found {len(res_matches)})")]
        status_word, passed_s, failed_s, ignored_s = res_matches[0]
        passed_n, failed_n, ignored_n = int(passed_s), int(failed_s), int(ignored_s)
        passed_line_re = re.compile(rf"^test {re.escape(tid)} \.\.\. ok\r?$", re.MULTILINE)
        if (
            status_word != "ok"
            or passed_n < 1
            or failed_n != 0
            or ignored_n != 0
            or type(row.get("executed_passed_count")) is not int or row["executed_passed_count"] != passed_n
            or type(row.get("executed_failed_count")) is not int or row["executed_failed_count"] != 0
            or type(row.get("executed_ignored_count")) is not int or row["executed_ignored_count"] != 0
            or not passed_line_re.search(log_text)
        ):
            return [gate("dsp_observer", group, "FAIL",
                         reason=f"DSP release test {tid} did not record a passing non-zero test execution in its verified log")]

        seen_ids[tid] = gclass
        verified_rows.append({
            "test_id": tid, "guarantee_class": gclass, "passed": passed_n,
            "test_executable_sha256": tbin["sha256"], "log_sha256": log_spec["sha256"],
        })

    missing_or_wrong = [
        tid for tid, expected_class in REQUIRED_DSP_OBSERVER_RELEASE_TESTS.items()
        if seen_ids.get(tid) != expected_class
    ]
    if missing_or_wrong:
        return [gate("dsp_observer", group, "INCOMPARABLE",
                     reason=f"DSP release-test evidence lacks required observer parity tests or guarantee classes: {missing_or_wrong}")]

    supplementary = [
        tid for tid, expected_class in OPTIONAL_SUPPLEMENTARY_OBSERVER_TESTS.items()
        if seen_ids.get(tid) == expected_class
    ]
    return [
        gate(
            "dsp_observer", group, "PASS", required=True,
            evidence_method="release_test_evidence",
            evidence_sha256=expected_sha,
            dsp_observer_release_tests_status="PASS",
            dsp_observer_cli_pair_status="NOT_EVALUATED",
            dsp_observer_cli_pair_reason="sim-cli exposes no standalone CLI DSP observer ON/OFF toggle; parity verified via release_test_evidence",
            verified_tests=verified_rows,
            supplementary_tests=supplementary,
            source_commit=commit,
            cargo_lock_sha256=lock_sha,
            rust_source_dirty=rust_dirty,
            working_tree_dirty_non_rust_only=non_rust_only,
        ),
        gate(
            "dsp_observer_cli_pair", group, "NOT_EVALUATED", required=False,
            reason="standalone CLI DSP observer ON/OFF pair was not executed; integration requirement satisfied via release_test_evidence",
        ),
    ]


def validate_aggregate_export_evidence(name, reference, base, candidate_side, *, timeout=60):
    """Validate typed Tournament or Boss Raid aggregate export evidence without fabricating capture v1."""
    from scripts.av_lab.comparison_inputs import (
        IntegrityError, InvalidInput, MAX_INDEX_BYTES, Unavailable, digest_value,
        local_path, normalize_provenance, safe_path, strict_json,
    )
    from scripts.av_lab.comparison_media import MediaContractError, inspect_aggregate_mp4

    group = "authorized_change_scope"
    if name not in ("tournament", "raid"):
        return gate(name, group, "INCOMPARABLE", reason="aggregate_production_export_evidence applies only to tournament or raid")
    if not isinstance(reference, dict) or not isinstance(reference.get("path"), str):
        raise InvalidInput(f"evidence_reports.{name} requires path and evidence_sha256")
    expected_sha = digest_value(reference.get("evidence_sha256"), f"evidence_reports.{name}.evidence_sha256")
    try:
        ev_path = local_path(reference["path"], base)
        if checked_sha256(ev_path, MAX_INDEX_BYTES) != expected_sha:
            return gate(name, "artifact_integrity", "FAIL",
                        reason=f"{name} aggregate evidence file SHA-256 mismatch")
        doc = strict_json(ev_path)
    except (InvalidInput, IntegrityError, Unavailable, OSError) as exc:
        return gate(name, "artifact_integrity", "FAIL",
                    reason=f"invalid or unreadable {name} aggregate evidence: {exc}")

    if (
        not isinstance(doc, dict)
        or doc.get("evidence_schema_version") != 1
        or doc.get("evidence_type") != "aggregate_production_export_evidence"
        or doc.get("export_kind") != name
    ):
        return gate(name, group, "INCOMPARABLE",
                    reason=f"aggregate evidence type or export_kind does not match {name}")

    ev_base = ev_path.parent
    cand_prov = candidate_side.get("provenance") or {}
    cand_exe = cand_prov.get("executable_sha256")
    if not _is_sha256(cand_exe) or cand_prov.get("build_profile") != "release":
        return gate(name, group, "INCOMPARABLE", reason="missing release candidate executable provenance")

    try:
        prov_path = local_path(doc.get("provenance"), ev_base)
        prov = normalize_provenance(None, strict_json(prov_path), prov_path)
    except (InvalidInput, IntegrityError, Unavailable, OSError, TypeError) as exc:
        return gate(name, "artifact_integrity", "FAIL", reason=f"unreadable aggregate provenance: {exc}")
    cand_lock = cand_prov.get("lock_sha256", cand_prov.get("cargo_lock_sha256"))
    prov_lock = prov.get("lock_sha256", prov.get("cargo_lock_sha256"))
    if (
        prov.get("executable_sha256") != cand_exe
        or prov.get("build_profile") != "release"
        or not isinstance(cand_prov.get("target"), str) or prov.get("target") != cand_prov.get("target")
        or not isinstance(cand_prov.get("source_commit"), str) or prov.get("source_commit") != cand_prov.get("source_commit")
        or type(cand_prov.get("dirty")) is not bool or prov.get("dirty") is not cand_prov.get("dirty")
        or (cand_lock is not None and prov_lock != cand_lock)
    ):
        return gate(name, group, "INCOMPARABLE",
                    reason=f"{name} aggregate provenance does not bind the controlled release candidate build")

    if type(doc.get("production_exit_code")) is not int or doc["production_exit_code"] != 0:
        return gate(name, group, "FAIL", reason=f"{name} aggregate production exit code is non-zero or non-integer")

    try:
        export_root = local_path(doc.get("export_root"), ev_base)
        if not export_root.is_dir():
            raise IntegrityError(f"export_root is not a directory: {export_root}")
        cfg_spec = doc.get("config")
        if not isinstance(cfg_spec, dict) or not isinstance(cfg_spec.get("path"), str) or not _is_sha256(cfg_spec.get("sha256")):
            raise InvalidInput("missing aggregate config binding")
        cfg_path = local_path(cfg_spec["path"], ev_base)
        if checked_sha256(cfg_path, MAX_INDEX_BYTES) != cfg_spec["sha256"]:
            raise IntegrityError("aggregate config SHA-256 mismatch")
        inv_path = local_path(doc.get("invocation"), ev_base)
        inv = strict_json(inv_path)
    except (InvalidInput, IntegrityError, Unavailable, OSError) as exc:
        return gate(name, "artifact_integrity", "FAIL", reason=f"aggregate build/config/invocation error: {exc}")

    try:
        if not isinstance(inv, dict) or not isinstance(inv.get("invocation_id"), str) or not inv["invocation_id"].strip():
            raise ValueError("missing invocation_id")
        if not (_utc_timestamp(inv["started_at"]) < _utc_timestamp(inv["finished_at"])):
            raise ValueError("invocation timestamps not increasing")
        if inv.get("executable_sha256") != cand_exe:
            raise ValueError("invocation executable disagrees with candidate build")
        argv = inv.get("argv")
        if not isinstance(argv, list) or len(argv) < 2 or not all(isinstance(a, str) for a in argv) or argv[1] != name:
            raise ValueError(f"invocation argv does not run subcommand {name}")
        cfg_arg = _extract_single_flag(argv, "--config")
        out_arg = _extract_single_flag(argv, "--out-dir")
        if not cfg_arg or not out_arg:
            raise ValueError("invocation argv must provide single --config and --out-dir options")
        inv_cwd = inv.get("cwd")
        if not _same_path(_resolve_invocation_arg(cfg_arg, inv_cwd), cfg_path):
            raise ValueError("invocation --config does not bind declared config")
        if not _same_path(_resolve_invocation_arg(out_arg, inv_cwd), export_root):
            raise ValueError("invocation --out-dir does not bind declared export_root")
    except (ValueError, KeyError, IndexError, TypeError, InvalidInput, IntegrityError, OSError) as exc:
        return gate(name, group, "INCOMPARABLE", reason=f"aggregate invocation not bound: {exc}")

    # Load optional checksums.json inside export_root and enforce full coverage if present.
    checksums = None
    chk_path = safe_path(export_root, "checksums.json")
    if chk_path.is_file():
        try:
            checksums = strict_json(chk_path)
            if not isinstance(checksums, dict):
                raise IntegrityError("export checksums.json must be a JSON object")
        except (InvalidInput, IntegrityError, Unavailable, OSError) as exc:
            return gate(name, "artifact_integrity", "FAIL", reason=f"corrupt export checksums.json: {exc}")

    def check_export_file(entry, label, *, expected_name=None, max_bytes=None):
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("path"), str)
            or (expected_name is not None and entry["path"] != expected_name)
            or type(entry.get("bytes")) is not int or entry["bytes"] <= 0
            or not _is_sha256(entry.get("sha256"))
        ):
            raise InvalidInput(f"malformed aggregate entry for {label}")
        fpath = safe_path(export_root, entry["path"])
        if not fpath.is_file() or fpath.stat().st_size != entry["bytes"]:
            raise IntegrityError(f"missing or size-mismatched aggregate file {label}: {entry['path']}")
        actual_sha = checked_sha256(fpath, max_bytes) if max_bytes else checked_sha256(fpath)
        if actual_sha != entry["sha256"]:
            raise IntegrityError(f"SHA-256 mismatch on aggregate file {label}: {entry['path']}")
        rel = fpath.relative_to(export_root).as_posix()
        if checksums is not None:
            if rel not in checksums:
                raise IntegrityError(f"export checksums.json omits verified file {rel}")
            chk_entry = checksums[rel]
            if isinstance(chk_entry, str):
                recorded = chk_entry
            elif isinstance(chk_entry, dict) and isinstance(chk_entry.get("sha256"), str):
                recorded = chk_entry["sha256"]
            else:
                raise IntegrityError(f"malformed export checksums.json entry for {rel}")
            if recorded != actual_sha:
                raise IntegrityError(f"export checksums.json disagrees with {rel}")
        return fpath, actual_sha

    expected_final_name = "tournament_final.mp4" if name == "tournament" else "raid_final.mp4"
    try:
        res_path, _ = check_export_file(doc.get("results_json"), "results_json", expected_name="results.json", max_bytes=MAX_INDEX_BYTES)
        man_path, _ = check_export_file(doc.get("manifest_json"), "manifest_json", expected_name="manifest.json", max_bytes=MAX_INDEX_BYTES)
        concat_path, _ = check_export_file(doc.get("concat_list_txt"), "concat_list_txt", expected_name="concat_list.txt", max_bytes=MAX_INDEX_BYTES)
        chapters_path, _ = check_export_file(doc.get("chapters_txt"), "chapters_txt", expected_name="chapters.txt", max_bytes=MAX_INDEX_BYTES)
        final_path, final_sha = check_export_file(doc.get("final_media"), "final_media", expected_name=expected_final_name)
        results_doc = strict_json(res_path)
        manifest_doc = strict_json(man_path)
        concat_text = concat_path.read_text(encoding="utf-8")
        chapters_text = chapters_path.read_text(encoding="utf-8")
        if not chapters_text.strip():
            raise IntegrityError("chapters.txt is empty")
    except (InvalidInput, IntegrityError, Unavailable, UnicodeDecodeError, OSError) as exc:
        return gate(name, "artifact_integrity", "FAIL", reason=str(exc))

    if (
        not isinstance(results_doc, dict) or not isinstance(manifest_doc, dict)
        or not isinstance(results_doc.get("config_hash"), str) or not results_doc["config_hash"]
        or results_doc["config_hash"] != manifest_doc.get("config_hash")
    ):
        return gate(name, group, "FAIL", reason=f"{name} results.json and manifest.json config_hash mismatch")

    long_form = manifest_doc.get("long_form")
    if (
        not isinstance(long_form, dict)
        or long_form.get("concat_list") != "concat_list.txt"
        or long_form.get("chapters") != "chapters.txt"
        or long_form.get("final_video") != expected_final_name
        or not _pos_finite_num(long_form.get("final_video_duration_secs"))
    ):
        return gate(name, group, "FAIL", reason=f"{name} manifest long_form pointers or duration do not match contract")

    man_segs = long_form.get("segments")
    ev_segs = doc.get("segments")
    if (
        not isinstance(man_segs, list) or not 1 <= len(man_segs) <= 256
        or not all(isinstance(seg, dict) for seg in man_segs)
        or not isinstance(ev_segs, list) or len(ev_segs) != len(man_segs)
    ):
        return gate(name, group, "FAIL", reason=f"{name} segment list or count mismatch between manifest and evidence")

    # Verify concat_list.txt exact order, syntax, and uniqueness.
    concat_names = []
    for raw_line in concat_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _CONCAT_LINE_RE.match(line)
        if not m:
            return gate(name, group, "FAIL", reason=f"malformed concat_list.txt line: {line!r}")
        concat_names.append(m.group(1))
    man_names = [seg.get("filename") for seg in man_segs]
    if (
        not all(isinstance(fn, str) and fn for fn in man_names)
        or len(concat_names) != len(man_names)
        or len(set(concat_names)) != len(concat_names)
        or concat_names != man_names
    ):
        return gate(name, group, "FAIL", reason=f"{name} concat_list.txt is reordered, duplicated, or inconsistent with manifest segments")

    # Verify declared segment inventory matches manifest order & exact bytes/SHA-256 on disk.
    verified_seg_paths = []
    for man_seg, ev_seg in zip(man_segs, ev_segs):
        if (
            not isinstance(ev_seg, dict)
            or ev_seg.get("filename") != man_seg.get("filename")
            or ev_seg.get("kind") != man_seg.get("kind")
            or not _pos_finite_num(man_seg.get("video_duration_secs"))
        ):
            return gate(name, group, "FAIL", reason=f"{name} evidence segment inventory disagrees with manifest order/kind/duration")
        try:
            spath, _ = check_export_file({"path": ev_seg["filename"], "bytes": ev_seg.get("bytes"), "sha256": ev_seg.get("sha256")},
                                         f"segment:{ev_seg['filename']}")
        except (InvalidInput, IntegrityError, Unavailable, OSError) as exc:
            return gate(name, "artifact_integrity", "FAIL", reason=str(exc))
        verified_seg_paths.append((spath, man_seg))

    # Validate domain counts, coverage qualification, and deterministic state hashes.
    cov = doc.get("coverage")
    bounded_smoke_flags = any(
        tok in ("--max-ticks", "--scene-frames") or tok.startswith(("--max-ticks=", "--scene-frames="))
        for tok in argv[2:]
    )
    if (
        not isinstance(cov, dict)
        or cov.get("segment_count") != len(man_segs)
        or cov.get("per_tick_capture_compared") is not False
        or cov.get("independent_repeatability_verified") is not False
        or type(cov.get("full_length_completed")) is not bool
        or (bounded_smoke_flags and cov["full_length_completed"] is True)
    ):
        return gate(name, group, "FAIL", reason=f"{name} aggregate coverage qualification is invalid or overstates completion/capture")

    kinds_present = {seg.get("kind") for seg in man_segs}
    if name == "tournament":
        matches = results_doc.get("matches")
        match_segs = [seg for seg in man_segs if seg.get("kind") == "match"]
        req_kinds = {"intro_bracket", "spotlight", "match", "transition", "champion_podium"}
        if (
            not isinstance(matches, list) or not matches
            or cov.get("matches_played") != len(matches)
            or len(match_segs) != len(matches)
            or not req_kinds.issubset(kinds_present)
            or not isinstance(results_doc.get("champion_id"), str) or not results_doc["champion_id"].strip()
        ):
            return gate(name, group, "FAIL", reason="tournament match count, required segments, or champion_id inconsistent")
        for res_m, seg in zip(matches, match_segs):
            seg_m = seg.get("match")
            if (
                not isinstance(res_m, dict) or not isinstance(seg_m, dict)
                or not _is_sha256(seg_m.get("final_state_hash"))
                or seg_m.get("final_state_hash") != res_m.get("final_state_hash")
            ):
                return gate(name, group, "FAIL", reason="tournament segment final_state_hash disagrees with results.json")
    else:
        waves = results_doc.get("waves")
        wave_segs = [seg for seg in man_segs if seg.get("kind") == "wave"]
        req_kinds = {"raid_intro", "spotlight", "wave", "raid_finale"}
        boss_id = manifest_doc.get("boss_weapon_id")
        if (
            not isinstance(waves, list) or not waves
            or cov.get("waves_played") != len(waves)
            or len(wave_segs) != len(waves)
            or not req_kinds.issubset(kinds_present)
            or not isinstance(boss_id, str) or not boss_id.strip()
            or boss_id != results_doc.get("boss_weapon_id")
        ):
            return gate(name, group, "FAIL", reason="raid wave count, required segments, or boss_weapon_id inconsistent")
        for res_w, seg in zip(waves, wave_segs):
            seg_w = seg.get("wave")
            if (
                not isinstance(res_w, dict) or not isinstance(seg_w, dict)
                or not _is_sha256(seg_w.get("final_state_hash"))
                or seg_w.get("final_state_hash") != res_w.get("final_state_hash")
            ):
                return gate(name, group, "FAIL", reason="raid wave segment final_state_hash disagrees with results.json")

    # Probe and fully decode final MP4 and every constituent segment; verify summed video duration.
    try:
        final_media_info = inspect_aggregate_mp4(
            final_path, expected_width=1920, expected_height=1080,
            expected_duration_secs=long_form["final_video_duration_secs"],
            duration_tolerance_secs=0.25, timeout=timeout,
        )
        sum_seg_video_secs = 0.0
        for spath, man_seg in verified_seg_paths:
            seg_info = inspect_aggregate_mp4(
                spath, expected_width=1920, expected_height=1080,
                expected_duration_secs=man_seg["video_duration_secs"],
                duration_tolerance_secs=0.15, timeout=timeout,
            )
            sum_seg_video_secs += seg_info["video_duration_secs"]
        if abs(final_media_info["video_duration_secs"] - sum_seg_video_secs) > 0.25:
            raise MediaContractError(
                f"final video duration {final_media_info['video_duration_secs']:.4f}s disagrees with segment sum {sum_seg_video_secs:.4f}s"
            )
    except Unavailable as exc:
        return gate(name, group, "NOT_EVALUATED", reason=f"{name} aggregate media inspection unavailable: {exc}")
    except (MediaContractError, InvalidInput) as exc:
        return gate(name, group, "FAIL", reason=f"{name} aggregate media decode/contract failure: {exc}")

    return gate(
        name, group, "PASS", required=True,
        evidence_method="aggregate_production_export_evidence",
        evidence_sha256=expected_sha,
        export_kind=name,
        coverage=cov,
        segments_verified=len(verified_seg_paths),
        final_media_sha256=final_sha,
        final_media_duration_secs=final_media_info["video_duration_secs"],
        segment_video_duration_sum_secs=round(sum_seg_video_secs, 6),
        full_decode_verified=True,
        per_tick_capture_compared=False,
        independent_repeatability_verified=False,
    )
