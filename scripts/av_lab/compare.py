"""Offline comparison of already captured KUROK2D audiovisual evidence."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.av_lab.comparison_gates import (
    FORBIDDEN_POLICY_KEYS, _affected_ids, compare_engineering, gate, independent_invocations,
    protected_pcm, scope_checks, validate_aggregate_export_evidence,
    validate_dsp_release_test_evidence, validate_policy,
)
from scripts.av_lab.comparison_inputs import (
    InvalidInput, Unavailable, digest_value, load_side, local_path, normalize_provenance,
    safe_path, strict_json, wav_evidence,
)
from scripts.av_lab.comparison_media import (
    MediaContractError, PROCESS_TIMEOUT, compare_audio, compare_visual, inspect_media,
)
from scripts.av_lab.wav_io import (
    REPO_ROOT, OutputBudget, PathSafetyError, ResourceLimitError, WavFormatError,
    dump_strict_json, publish_bytes_exclusive, sha256_bytes, sha256_file,
    validate_and_create_output_dir,
)

SCHEMA_VERSION = 1
COMPARATOR_VERSION = "1.0.0"
MIB = 1024 * 1024
MANIFEST_RESERVE = MIB
DEFAULT_OUTPUT = 512 * MIB
MAX_CASES = 256
MIN_CASE_RESERVE = 8 * 1024
MAX_PACKAGE_ARTIFACTS = 2048
MANIFEST = "comparison-manifest.json"
REGISTRY = REPO_ROOT / "scripts/av_lab/fixtures/comparison-cases.json"
GROUPS = (
    "artifact_integrity", "input_comparability", "engineering_invariants",
    "candidate_repeatability", "authorized_change_scope", "objective_artistic_targets",
    "human_artistic_review",
)
STATUSES = ("FAIL", "INCOMPARABLE", "NEEDS_REVIEW", "NOT_EVALUATED", "PASS")
CORPORA = tuple(REPO_ROOT / "out" / name for name in (
    "av-lab/baseline", "av-lab/m7.0a.4", "vfx-preview-demo", "sfx-preview-demo",
    "audio-analysis-demo", "av-lab/observer",
))
EXPECTED_ERRORS = (InvalidInput, Unavailable, MediaContractError, PathSafetyError,
                   ResourceLimitError, WavFormatError, OSError, ValueError)


def exit_priority(codes):
    return next((code for code in (2, 1, 3) if code in codes), 0)


def check_exit(checks):
    codes = []
    for check in checks:
        if not check["required"]:
            continue
        status = check["status"]
        if status == "FAIL":
            codes.append(2 if check["group"] == "artifact_integrity" else 1)
        elif status != "PASS":
            codes.append(3)
    return exit_priority(codes)


def summarize(checks):
    summary = {}
    for group in GROUPS:
        rows = [check for check in checks if check["group"] == group]
        statuses = {check["status"] for check in rows if check["required"]}
        if not statuses:
            statuses = {check["status"] for check in rows}
        summary[group] = next((status for status in STATUSES if status in statuses), "NOT_EVALUATED")
    return summary


class Package:
    """Publish inside a newly created root, reserving space for the final index."""

    def __init__(self, root, max_bytes=DEFAULT_OUTPUT, *, budget=None, reserve=MANIFEST_RESERVE):
        self.root = root
        self.budget = budget if budget is not None else OutputBudget(max_bytes)
        self.reserve = reserve
        self.records = {}
        self.sealed = False

    def publish(self, name, data):
        relative = Path(name).as_posix()
        if self.sealed or relative == MANIFEST or relative in self.records:
            raise InvalidInput(f"artifact cannot be published twice: {name}")
        safe_path(self.root, relative)
        if self.budget.used_bytes + len(data) + self.reserve > self.budget.max_bytes:
            raise ResourceLimitError(f"comparison output quota exceeded while publishing {name}")
        record = publish_bytes_exclusive(self.root, Path(relative), data, budget=self.budget)
        self.records[relative] = record
        if record.get("retained_staging"):
            raise ResourceLimitError(f"staging was retained for {name}")
        return record

    def json(self, name, document):
        return self.publish(name, dump_strict_json(document).encode("utf-8"))

    def seal(self, document):
        if self.sealed:
            raise InvalidInput("comparison already sealed")
        policy = document.get("policy") if isinstance(document.get("policy"), dict) else {}
        effective_timeout = (policy.get("limits") or {}).get(
            "timeout_seconds", policy.get("timeout_seconds", PROCESS_TIMEOUT)
        )
        document = {
            **document, "comparison_schema_version": SCHEMA_VERSION,
            "comparator_version": COMPARATOR_VERSION,
            "limits": {
                "max_output_bytes": self.budget.max_bytes,
                "manifest_reserve_bytes": MANIFEST_RESERVE,
                "max_cases_per_batch": MAX_CASES,
                "subprocess_timeout_seconds": effective_timeout,
            },
            "artifacts": list(self.records.values()),
        }
        data = dump_strict_json(document).encode("utf-8")
        if len(data) > MANIFEST_RESERVE:
            raise ResourceLimitError("comparison manifest reserve exceeded")
        safe_path(self.root, MANIFEST)
        record = publish_bytes_exclusive(self.root, Path(MANIFEST), data, budget=self.budget)
        self.sealed = True
        if record.get("retained_staging"):
            raise ResourceLimitError("comparison manifest staging was retained")
        return document


def verify_package(root, manifest_sha256=None):
    manifest_path = safe_path(root, MANIFEST)
    doc = strict_json(manifest_path)
    if manifest_sha256 is not None and sha256_file(manifest_path) != manifest_sha256:
        raise InvalidInput("comparison manifest does not match the external SHA-256")
    if not isinstance(doc, dict) or doc.get("comparison_schema_version") != SCHEMA_VERSION:
        raise InvalidInput("unsupported comparison schema")
    kind = doc.get("kind")
    state = doc.get("package_status")
    if kind not in {"fixture", "batch", "repeatability"} or state not in {"COMPLETE", "PARTIAL", "FAILED"}:
        raise InvalidInput("invalid comparison kind or package status")
    if type(doc.get("exit_code")) is not int or doc["exit_code"] not in (0, 1, 2, 3):
        raise InvalidInput("invalid recorded comparison exit code")
    if state != "COMPLETE" and doc["exit_code"] == 0:
        raise InvalidInput("incomplete comparison cannot record a successful execution")
    if state == "COMPLETE":
        statuses = doc.get("statuses")
        if (not isinstance(statuses, dict) or set(statuses) != set(GROUPS)
                or any(value not in STATUSES for value in statuses.values())):
            raise InvalidInput("comparison status groups are incomplete or invalid")
    artifacts = doc.get("artifacts")
    if not isinstance(artifacts, list) or len(artifacts) > MAX_PACKAGE_ARTIFACTS:
        raise InvalidInput("missing comparison artifact index")
    indexed = {}
    for entry in artifacts:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise InvalidInput("invalid comparison artifact entry")
        relative = entry["path"]
        path = safe_path(root, relative)
        if path in indexed or path == manifest_path:
            raise InvalidInput(f"duplicate or self-referential artifact: {relative}")
        indexed[path] = entry
        if (not path.is_file() or type(entry.get("bytes")) is not int
                or not 0 <= entry["bytes"] <= 16 * DEFAULT_OUTPUT
                or entry["bytes"] != path.stat().st_size or entry.get("sha256") != sha256_file(path)):
            raise InvalidInput(f"comparison artifact checksum or size mismatch: {relative}")
        if state == "COMPLETE" and entry.get("retained_staging"):
            raise InvalidInput("complete comparison retains staging")
    children = []
    if kind == "batch":
        cases = doc.get("cases")
        requested = doc.get("requested_cases")
        if (not isinstance(cases, list) or type(requested) is not int
                or not 0 <= len(cases) <= requested <= MAX_CASES or (state == "COMPLETE" and len(cases) != requested)):
            raise InvalidInput("batch case index is incomplete or invalid")
        used_ids = set()
        verified_rows = []
        for row in cases:
            if not isinstance(row, dict) or not isinstance(row.get("fixture_id"), str):
                raise InvalidInput("invalid batch case record")
            child_path = safe_path(root, row.get("manifest", ""))
            if row["fixture_id"] in used_ids or child_path not in indexed or child_path.name != MANIFEST:
                raise InvalidInput("batch child manifest is duplicated or not indexed")
            used_ids.add(row["fixture_id"])
            child, child_code = _verify_child(child_path, indexed[child_path]["sha256"])
            if (child.get("fixture_id") != row["fixture_id"] or child["kind"] != "fixture"
                    or child["exit_code"] != row.get("exit_code")
                    or child["package_status"] != row.get("status")
                    or child.get("statuses") != row.get("statuses")):
                raise InvalidInput("batch case manifest does not match case record")
            children.append((child_path.parent, child_code))
            verified_rows.append(child)
        if state == "COMPLETE" and any(code != 0 for _, code in children):
            raise InvalidInput("complete batch contains an incomplete child package")
        expected_exit = exit_priority([c["exit_code"] for c in verified_rows] + ([3] if state != "COMPLETE" else []))
        if doc["exit_code"] != expected_exit:
            raise InvalidInput("batch exit code does not match the child reports")
        expected_aggregate = {
            group: next((s for s in STATUSES if any((c.get("statuses") or {}).get(group) == s for c in verified_rows)),
                        "NOT_EVALUATED")
            for group in GROUPS
        }
        if doc.get("statuses") != expected_aggregate:
            raise InvalidInput("batch aggregate statuses do not match the child reports")
        expected_counts = {str(code): sum(c["exit_code"] == code for c in verified_rows) for code in (0, 1, 2, 3)}
        if doc.get("counts_by_exit") != expected_counts:
            raise InvalidInput("batch counts_by_exit does not match the child reports")
    elif state == "COMPLETE":
        engineering_file = root / "engineering-gates.json"
        if engineering_file not in indexed:
            raise InvalidInput("complete comparison lacks engineering-gates.json")
        engineering = strict_json(engineering_file)
        rows = engineering.get("checks") if isinstance(engineering, dict) else None
        if (not isinstance(rows, list) or not rows or any(
            not isinstance(row, dict) or row.get("group") not in GROUPS
            or row.get("status") not in STATUSES or type(row.get("required")) is not bool for row in rows
        )):
            raise InvalidInput("comparison check records are malformed")
        if check_exit(rows) != doc["exit_code"] or summarize(rows) != doc["statuses"]:
            raise InvalidInput("comparison gate summary does not match the check records")
    _verify_inventory_shape(root, manifest_path, indexed, children, state)
    return doc, 0 if state == "COMPLETE" else 3


def _verify_child(path, digest):
    # Prevent recursive batch nesting before following any child artifact paths.
    child = strict_json(path)
    if not isinstance(child, dict) or child.get("kind") != "fixture":
        raise InvalidInput("batch child must be a fixture comparison")
    return verify_package(path.parent, digest)


def _verify_inventory_shape(root, manifest, indexed, children, status):
    if status != "COMPLETE":
        return
    child_roots = {child for child, _ in children}
    pending = [root]
    visited = 0
    for directory in pending:
        for path in directory.iterdir():
            visited += 1
            if visited > MAX_PACKAGE_ARTIFACTS * 2:
                raise InvalidInput("comparison package directory inventory exceeds its bound")
            safe_path(root, path.relative_to(root).as_posix())
            if path in child_roots:
                continue
            if path.is_dir():
                pending.append(path)
            elif path != manifest and path not in indexed:
                raise InvalidInput(f"unindexed file in complete comparison: {path.name}")


def _compare_case(case, base, package):
    checks = []
    result = {"kind": "fixture", "fixture_id": case["fixture_id"], "package_status": "COMPLETE",
              "descriptor_sha256": _document_id(case)}
    try:
        policy = validate_policy(case["policy"])
        result["policy"] = policy
        result["policy_sha256"] = _document_id(policy)
        a = load_side(case["baseline"], base)
        b = a if case.get("self_comparison") is True else load_side(case["candidate"], base)
        result["sources"] = {"baseline": _source(a), "candidate": _source(b)}
        result["comparison_mode"] = "baseline_self" if a["root"] == b["root"] else "cross_version"
        if "reference" in case:
            _registry_reference(case["reference"], a)
        checks.append(gate("source_graph", "artifact_integrity", "PASS"))
        checks.extend(compare_engineering(a, b, policy))
        visual = compare_visual(a, b, policy, publish=package.publish, base=base)
        _visual_checks(visual, checks, policy)
        package.json("visual-comparison.json", visual)
        audio = compare_audio(a, b, policy)
        package.json("audio-comparison.json", audio)
        checks.extend(scope_checks(a, b, policy, visual))
        _declared_control(policy, a, b, visual, checks)
        _metric_checks(audio, policy, checks)
        _acceptance_evidence(case, base, a, b, policy, checks)
        if policy.get("review") is not None:
            _publish_review(a, b, policy, package, fixture_id=case["fixture_id"])
    except EXPECTED_ERRORS as exc:
        _record_error(exc, checks, result)
    except (KeyError, TypeError, IndexError) as exc:
        _record_error(InvalidInput(f"invalid case record: {exc}"), checks, result)
    return _finish(package, result, checks)


def _source(side):
    manifest = side["manifest"]
    pcm = side.get("pcm")
    return {
        "root": str(side["root"]), "capture_manifest_sha256": sha256_file(side["capture"] / "manifest.json"),
        "production_media_sha256": sha256_file(side["video"]),
        "capture_schema_version": manifest["capture_schema_version"],
        "configuration_fingerprint": manifest.get("configuration_fingerprint"),
        "effective_seed": manifest.get("effective_seed"),
        "runtime_git": manifest.get("source_commit"),
        "runtime_git_dirty": manifest.get("source_dirty"),
        "renderer": manifest.get("renderer"), "ffmpeg_version": manifest.get("ffmpeg_version"),
        "output": {key: manifest["output"].get(key) for key in ("width", "height", "fps")},
        "routing": manifest.get("effective_export_settings", {}).get("audio_routing"),
        "rules": side["config"].get("rules"),
        "weapon_ids": sorted({row["weapon"]["id"] for row in side["config"].get("contestants", [])}),
        "ko_splits": {
            "mini": sum(row.get("kind") == "shatter" and row.get("mini_ko_split") is True for row in side["presentation"]),
            "final": sum(row.get("kind") == "shatter" and row.get("ko_split") is True for row in side["presentation"]),
        },
        "capture_final_state_hash": manifest["result"]["final_state_hash"],
        "terminal_simulation_state_hash": (
            side["simulation"][-1].get("state_hash_sha256")
            if side.get("simulation") and isinstance(side["simulation"][-1], dict) else None
        ),
        "terminal_simulation_tick": (
            side["simulation"][-1].get("simulation_tick")
            if side.get("simulation") and isinstance(side["simulation"][-1], dict) else None
        ),
        "pcm_payload_sha256": pcm.sha256_pcm if pcm is not None else None,
        "provenance": side["provenance"],
        "capture_inventory_complete": side.get("capture_inventory_complete", False),
        "package_inventories_complete": side.get("package_inventories_complete", False),
        "inventory_complete": side.get("inventory_complete", False),
        "inventory_uncovered_count": len(side.get("inventory_uncovered", [])),
        "preview_vfx": _package_sources(side.get("vfx", {}), "preview_schema_version", "current_renderer"),
        "preview_sfx": _package_sources(side.get("sfx", {}), "audio_preview_schema_version", "current_tool"),
        "analyses": _package_sources(side.get("analysis", {}), "audio_analysis_schema_version", "analyzer"),
    }


def _package_sources(pairs, schema, environment):
    out = {}
    for key, item in pairs.items():
        manifest = item["manifest"]
        source_capture = manifest.get("source_capture") or {}
        historical = manifest.get("historical_match") or {}
        entry = {
            "manifest_sha256": item["manifest_sha256"],
            "schema_version": manifest.get(schema),
            "environment": manifest.get(environment),
            "external_inventory_complete": not (item.get("used_paths", set()) - item.get("inventory", {}).keys()),
        }
        if "checksum_verified" in source_capture:
            entry["source_capture_checksum_verified"] = source_capture["checksum_verified"]
        if "checksum_verified" in historical:
            entry["historical_match_checksum_verified"] = historical["checksum_verified"]
        out[key] = entry
    return out


def _document_id(document):
    return sha256_bytes(dump_strict_json(document).encode("utf-8"))


def _registry_reference(reference, side):
    manifest, first = side["manifest"], side["simulation"][0]
    observed = {
        "seed": manifest["effective_seed"], "fps": manifest["output"]["fps"],
        "aspect": f"{9 if manifest['output']['width'] < manifest['output']['height'] else 16}:"
                  f"{16 if manifest['output']['width'] < manifest['output']['height'] else 9}",
        "output_frames": manifest["result"]["output_frames"],
        "initial_observed_hash": first["state_hash_sha256"],
        "final_hash": manifest["result"]["final_state_hash"], "tick_start": first["simulation_tick"],
    }
    if reference != observed:
        raise InvalidInput("registry baseline does not match the pinned fixture identity")


def _collect_media_contract_errors(visual):
    errors = []

    def scan(label, block):
        if not isinstance(block, dict):
            return
        media = block.get("media")
        if isinstance(media, dict):
            for side in ("baseline", "candidate"):
                info = media.get(side)
                if isinstance(info, dict) and info.get("contract_error"):
                    errors.append(f"{label}.{side}: {info['contract_error']}")

    scan("production", visual)
    for group in ("views", "sync_media"):
        entries = visual.get(group)
        if isinstance(entries, dict):
            for key, block in sorted(entries.items()):
                scan(f"{group}.{key}", block)
    return errors


def _visual_checks(visual, checks, policy=None):
    regression = visual.get("media_regression")
    if regression:
        details = _collect_media_contract_errors(visual)
        reason = "; ".join(details) if details else "media stream violated production contract"
        checks.append(gate("production_stream_contract", "engineering_invariants", "FAIL",
                           reason=reason, contract_errors=details))
    elif visual.get("media_valid") is False:
        checks.append(gate("production_stream_contract", "engineering_invariants", "NOT_EVALUATED",
                           reason=visual.get("reason", "production media not evaluated")))
    else:
        checks.append(gate("production_stream_contract", "engineering_invariants", "PASS"))
    coverage = visual.get("raw_coverage") or {}
    required_anchors = coverage.get("required_anchors") or []
    missing_anchors = coverage.get("missing_raw_anchors") or []
    if visual.get("required_raw_complete") is False and required_anchors:
        prov_status = visual.get("render_provenance_status", "NOT_EVALUATED")
        status = "INCOMPARABLE" if prov_status == "INCOMPARABLE" and not missing_anchors else "NOT_EVALUATED"
        explicit_anchors = bool((policy or {}).get("frame_anchors"))
        required = bool(missing_anchors) or explicit_anchors
        reason = (f"missing required raw anchors: {missing_anchors}" if missing_anchors
                  else visual.get("render_provenance_reason") or "required raw anchors unavailable")
        checks.append(gate("raw_required_anchors", "engineering_invariants", status,
                           required=required, reason=reason,
                           missing_raw_anchors=missing_anchors, required_anchors=required_anchors))


def _metric_checks(audio, policy, checks):
    # Targets are provisional. No metric delta can override an engineering result.
    ratios = audio.get("w6_power_ratio") or {}
    scope = policy.get("scope") or {}
    whole_roster = (policy.get("acceptance_profile") == "integration"
                    and (scope.get("whole_roster") is True or policy.get("whole_roster") is True))
    evaluated = []
    if whole_roster and isinstance(ratios, dict):
        for alias, entry in sorted(ratios.items()):
            delta = entry.get("candidate_minus_baseline_db") if isinstance(entry, dict) else None
            if type(delta) in (int, float):
                evaluated.append((alias, entry, delta))
    if evaluated:
        for alias, entry, delta in evaluated:
            check_id = "w6_power_ratio_provisional" if len(evaluated) == 1 else f"w6_power_ratio_provisional:{alias}"
            checks.append(gate(
                check_id, "objective_artistic_targets",
                "PASS" if delta <= -6.0 else "NEEDS_REVIEW", required=False,
                expected={"maximum_delta_db": -6.0, "provisional": True,
                          "m70e_ref": "docs/SIGNATURE_ULTIMATES_AV.md#13-proposed-numerical-design-targets"},
                observed=delta,
                baseline_db=(entry.get("baseline") or {}).get("value_db"),
                candidate_db=(entry.get("candidate") or {}).get("value_db"),
            ))
    else:
        checks.append(gate("objective_targets", "objective_artistic_targets", "NOT_EVALUATED", required=False,
                           reason="no applicable evaluated whole-roster target"))


def _candidate_fixture_signature(side):
    manifest = side.get("manifest") or {}
    output = manifest.get("output") or {}
    return {
        "effective_seed": manifest.get("effective_seed"),
        "output": {key: output.get(key) for key in ("width", "height", "fps")},
        "routing": (manifest.get("effective_export_settings") or {}).get("audio_routing"),
        "rules": (side.get("config") or {}).get("rules"),
        "weapon_ids": sorted({
            row["weapon"]["id"] for row in (side.get("config") or {}).get("contestants", [])
            if isinstance(row.get("weapon"), dict) and "id" in row["weapon"]
        }),
        "capture_final_state_hash": (manifest.get("result") or {}).get("final_state_hash"),
    }


def _source_matches_fixture(source, expected_sig):
    if not isinstance(source, dict):
        return False
    return all(source.get(key) == value and value is not None for key, value in expected_sig.items())


def _provenance_matches_candidate(prov, candidate_prov):
    if not isinstance(prov, dict) or not isinstance(candidate_prov, dict):
        return False
    expected_exe = candidate_prov.get("executable_sha256")
    if expected_exe is None or prov.get("executable_sha256") != expected_exe:
        return False
    for field in ("build_profile", "target"):
        expected = candidate_prov.get(field)
        if expected is not None and prov.get(field) != expected:
            return False
    return True


def _required_report_gates_state(report_root, doc, kind, mode, parent_policy):
    """Inspect verified engineering-gates.json and require all applicable gates to PASS."""
    gates_path = safe_path(report_root, "engineering-gates.json")
    rows = strict_json(gates_path).get("checks", [])
    by_id = {row["id"]: row for row in rows if isinstance(row, dict) and isinstance(row.get("id"), str)}
    statuses = doc.get("statuses") or {}
    if mode == "repeat":
        req_groups = ("artifact_integrity", "input_comparability", "engineering_invariants", "candidate_repeatability")
        req_ids = [
            "source_graph", "semantic_inputs", "invocation_independence", "invocation_conditions",
            "initial_observed", "ordered_simulation", "ordered_events", "ordered_presentation",
            "final_and_export_summary", "production_stream_contract", "repeat_video", "repeat_pcm",
        ]
    elif mode == "capture-observer":
        req_groups = ("artifact_integrity", "candidate_repeatability")
        req_ids = [
            "source_graph", "invocation_independence", "invocation_conditions",
            "observer_width", "observer_height", "observer_output_frames",
            "observer_audio_enabled", "observer_final_state_hash", "observer_audio_routing",
            "observer_decoded_media",
        ]
    elif mode == "dsp-observer":
        req_groups = ("artifact_integrity", "candidate_repeatability")
        req_ids = ["source_graph", "invocation_independence", "invocation_conditions", "observer_pcm"]
    else:
        req_groups = ("artifact_integrity", "input_comparability", "engineering_invariants", "authorized_change_scope")
        req_ids = [
            "source_graph", "semantic_inputs", "initial_observed", "ordered_simulation",
            "ordered_events", "ordered_presentation", "final_and_export_summary",
            "production_stream_contract", "unaffected_surface_control",
        ]
    if parent_policy.get("initial_state_policy") == "require_tick0" and mode in ("repeat", "cross_version"):
        req_ids.append("initial_pre_step")

    for grp in req_groups:
        val = statuses.get(grp)
        if val == "FAIL":
            return "FAIL", f"linked report status group {grp} failed"
        if val == "INCOMPARABLE":
            return "INCOMPARABLE", f"linked report status group {grp} is incomparable"
        if val != "PASS":
            return "NOT_EVALUATED", f"linked report status group {grp} is {val}"
    for cid in req_ids:
        row = by_id.get(cid)
        if row is None:
            return "NOT_EVALUATED", f"linked report lacks required gate {cid}"
        if row.get("status") == "FAIL":
            return "FAIL", f"linked report required gate {cid} failed"
        if row.get("status") == "INCOMPARABLE":
            return "INCOMPARABLE", f"linked report required gate {cid} is incomparable"
        if row.get("status") != "PASS" or row.get("required") is not True:
            return "NOT_EVALUATED", f"linked report required gate {cid} did not pass as required"
    return "PASS", None


def _acceptance_evidence(case, base, a, b, policy, checks):
    profile = policy["acceptance_profile"]
    if profile == "diagnostic":
        checks.append(gate("diagnostic_only", "candidate_repeatability", "NOT_EVALUATED", required=False,
                           reason="fixture diagnostics do not demonstrate independent runs"))
        return
    links = case.get("evidence_reports", {})
    if not isinstance(links, dict):
        raise InvalidInput("evidence_reports must be an object")
    required = {"repeatability": ("repeatability", "repeat"),
                "unaffected_control": ("fixture", "cross_version")}
    if profile == "integration":
        required.update({
            "capture_observer": ("repeatability", "capture-observer"),
            "dsp_observer": ("repeatability", "dsp-observer"),
            "classic": ("fixture", "cross_version"), "tournament": ("fixture", "cross_version"),
            "raid": ("fixture", "cross_version"), "landscape": ("fixture", "cross_version"),
            "final_ko": ("fixture", "cross_version"), "automix": ("fixture", "cross_version"),
        })
    elif policy.get("observer_changed") is True:
        required["capture_observer"] = ("repeatability", "capture-observer")
    cand_sig = _candidate_fixture_signature(b)
    raw_timeout = (policy.get("limits") or {}).get("timeout_seconds")
    if raw_timeout is None:
        raw_timeout = policy.get("timeout_seconds")
    timeout = PROCESS_TIMEOUT if raw_timeout is None else raw_timeout
    for name, (kind, mode) in required.items():
        group = "candidate_repeatability" if kind == "repeatability" else "authorized_change_scope"
        reference = links.get(name)
        if reference is None:
            checks.append(gate(name, group, "NOT_EVALUATED", reason=f"{name} evidence package required"))
            continue
        if not isinstance(reference, dict) or not isinstance(reference.get("path"), str):
            raise InvalidInput(f"evidence_reports.{name} requires path and manifest_sha256/evidence_sha256")
        ev_type = reference.get("evidence_type")
        if ev_type is not None and ev_type != "comparator_package":
            if ev_type == "dsp_observer_release_test_evidence" and name == "dsp_observer":
                checks.extend(validate_dsp_release_test_evidence(reference, base, b))
            elif ev_type == "aggregate_production_export_evidence" and name in ("tournament", "raid"):
                checks.append(validate_aggregate_export_evidence(name, reference, base, b, timeout=timeout))
            else:
                checks.append(gate(name, group, "INCOMPARABLE",
                                   reason=f"unsupported or misplaced evidence_type {ev_type!r} for {name}"))
            continue
        expected_digest = digest_value(reference.get("manifest_sha256"), f"evidence_reports.{name}.manifest_sha256")
        report_root = local_path(reference["path"], base)
        doc, status = verify_package(report_root, expected_digest)
        sources = doc.get("sources") if isinstance(doc.get("sources"), dict) else {}
        base_source = sources.get("baseline") if isinstance(sources.get("baseline"), dict) else {}
        cand_source = sources.get("candidate") if isinstance(sources.get("candidate"), dict) else {}
        cand_prov = cand_source.get("provenance")
        base_prov = base_source.get("provenance")
        scope_document = doc.get("policy") if isinstance(doc.get("policy"), dict) else {}
        explicit_control = name in scope_document.get("control_tags", [])
        cand_bound = _provenance_matches_candidate(cand_prov, b["provenance"])
        if kind == "repeatability":
            both_exe = cand_bound and _provenance_matches_candidate(base_prov, b["provenance"])
            if mode == "repeat":
                fixture_bound = (
                    doc.get("fixture_id") == case.get("fixture_id")
                    and _source_matches_fixture(base_source, cand_sig)
                    and _source_matches_fixture(cand_source, cand_sig)
                )
            else:
                fixture_bound = True
            bound = doc["kind"] == kind and doc.get("comparison_mode") == mode and both_exe and fixture_bound
        else:
            distinct_from_candidate = (
                name != "unaffected_control"
                or (
                    doc.get("fixture_id") != case.get("fixture_id")
                    and cand_source.get("capture_manifest_sha256") is not None
                    and cand_source.get("capture_manifest_sha256") != b.get("capture_manifest_sha256")
                )
            )
            bound = (
                doc["kind"] == kind and doc.get("comparison_mode") == mode
                and cand_bound and explicit_control and distinct_from_candidate
                and (scope_document.get("scope") or {}).get("kind") != "shared"
                and _control_conditions(name, cand_source, policy, b)
            )
        if not bound:
            checks.append(gate(name, group, "INCOMPARABLE",
                               reason="control evidence does not bind the candidate, fixture, mode and scope"))
        elif doc["exit_code"] == 2:
            checks.append(gate(name, "artifact_integrity", "FAIL",
                               reason=f"bound {name} evidence package recorded integrity failure"))
        elif status != 0 or doc["exit_code"] == 3:
            checks.append(gate(name, group, "NOT_EVALUATED",
                               reason=f"bound {name} evidence package is incomplete or inconclusive"))
        elif doc["exit_code"] == 1:
            checks.append(gate(name, group, "FAIL",
                               reason=f"bound {name} evidence package recorded a measured regression"))
        else:
            gate_status, gate_reason = _required_report_gates_state(report_root, doc, kind, mode, policy)
            checks.append(gate(name, group, gate_status, reason=gate_reason))
    scope_kind = policy["scope"]["kind"]
    paired_analyses = set(a.get("analysis", {})) & set(b.get("analysis", {}))
    if scope_kind in {"sfx-only", "combined"} and not paired_analyses:
        checks.append(gate("analysis_required", "artifact_integrity", "NOT_EVALUATED",
                           reason="SFX candidates require compatible verified analysis for both sides"))


def _control_conditions(name, source, policy, candidate_side=None):
    if name == "unaffected_control":
        scope = policy["scope"]
        if candidate_side is not None and isinstance(candidate_side.get("config"), dict):
            allowed_weapons, allowed_runners, runner_weapons = _affected_ids(scope, candidate_side)
            impacted = set(allowed_weapons) | {runner_weapons[r] for r in allowed_runners if r in runner_weapons}
        else:
            impacted = set(scope.get("weapon_ids") or [])
            if scope.get("weapon_id"):
                impacted.add(scope["weapon_id"])
        roster = source.get("weapon_ids", [])
        if not impacted and (scope.get("whole_roster") is True or policy.get("whole_roster") is True):
            return bool(roster) and (source.get("rules") or {}).get("ultimate_mode") == "classic"
        return bool(impacted) and bool(roster) and not impacted.intersection(roster)
    if name == "classic":
        return (source.get("rules") or {}).get("ultimate_mode") == "classic"
    if name == "landscape":
        return (source.get("output", {}).get("width"), source.get("output", {}).get("height")) == (1920, 1080)
    if name == "automix":
        return source.get("routing") == "ffmpeg_automix"
    if name == "final_ko":
        return source.get("ko_splits", {}).get("final", 0) > 0
    if name == "raid":
        return source.get("ko_splits", {}).get("mini", 0) > 0
    # Tournament evidence is an operator-declared fixture purpose. Capture v1 has no bracket schema.
    return name == "tournament" and bool(source.get("weapon_ids")) and source.get("ko_splits", {}).get("mini", 0) == 0


def _declared_control(policy, a, b, visual, checks):
    if not policy.get("control_tags"):
        return
    pcm_gate = protected_pcm(a, b, group="authorized_change_scope")
    audio_expected = bool(a["manifest"]["result"].get("final_export_audio_enabled")
                          or b["manifest"]["result"].get("final_export_audio_enabled"))
    decoded_audio = visual.get("decoded_audio_equal")
    prov_status = visual.get("render_provenance_status", "NOT_EVALUATED")
    video_eligible = (visual.get("decoded_eligible") and visual.get("decoded_full")
                      and visual.get("raw_equal") is not None and visual.get("required_raw_complete"))
    if pcm_gate["status"] == "FAIL" or visual.get("decoded_equal") is False or visual.get("raw_equal") is False or (
        audio_expected and decoded_audio is False
    ):
        status, reason = "FAIL", "unaffected control surface changed"
    elif pcm_gate["status"] == "INCOMPARABLE" or prov_status == "INCOMPARABLE" or (
        audio_expected and decoded_audio is None and visual.get("decoded_full")
    ):
        status, reason = "INCOMPARABLE", "unaffected control render or audio provenance is incompatible"
    elif video_eligible and pcm_gate["status"] == "PASS" and (not audio_expected or decoded_audio is True):
        status, reason = "PASS", None
    else:
        status, reason = "NOT_EVALUATED", "unaffected control lacks complete eligible parity evidence"
    checks.append(gate("unaffected_surface_control", "authorized_change_scope", status, reason=reason))


def _publish_review(a, b, policy, package, *, fixture_id="unspecified"):
    from scripts.av_lab.comparison_media import build_review_media

    review = build_review_media(a, b, policy, package.publish, fixture_id=fixture_id)
    package.json("review/index.json", review["reviewer_index"])
    package.json("private/answer-key.json", review["answer_key"])
    rubric = REPO_ROOT / "docs/SIGNATURE_ULTIMATES_AV.md"
    sections = rubric.read_text(encoding="utf-8").split("## 15. Artistic evaluation rubric", 1)[1].split("## 16.", 1)[0]
    table = "\n".join(line for line in sections.splitlines() if line.startswith("|"))
    dimensions = [line.split("|")[1].strip() for line in table.splitlines()[2:]]
    fields = "\n".join(f"| {label} |  |  |  |" for label in dimensions)
    package.publish("review/human-review-template.md", (
        "# Human review\n\nStatus: pending. Record only firsthand evaluations.\n\n"
        "Record pseudonym, device, condition, pair ID, assigned order, preference and timestamps.\n"
        "Review silent VFX, audio-only diagnostics, synchronized AV and original-level delivery separately.\n\n"
        "| Dimension | A (1–5) | B (1–5) | Comment and timestamp |\n"
        "| --- | --- | --- | --- |\n" + fields +
        "\n\nFor eight-way recognition, record clip ID, condition, answer, confidence and device. "
        "Use held-out clips and retain responses separately.\n\n## Rubric\n\n" + table + "\n"
    ).encode("utf-8"))
    csv_rows = ["pseudonym,device,condition,pair_id,order,dimension,score_a,score_b,preference,timestamp_ms,notes"]
    csv_rows.extend(f",,,,,\"{label}\",,,,," for label in dimensions)
    package.publish("review/human-review-template.csv", ("\n".join(csv_rows) + "\n").encode("utf-8"))


def _load_observer_side(spec, base, mode):
    root = local_path(spec["root"], base)
    prov_path = local_path(spec["provenance"], base)
    prov_raw = strict_json(prov_path)
    result = {
        "root": root, "invocation": strict_json(local_path(spec["invocation"], base)),
        "provenance": normalize_provenance(None, prov_raw, prov_path),
    }
    if mode == "dsp-observer":
        result["payload"] = safe_path(root, spec["payload"])
    else:
        result["video"] = safe_path(root, spec["video"])
        result["summary_path"] = safe_path(root, spec["summary"])
        result["observer_summary"] = strict_json(result["summary_path"])
        if result["invocation"].get("observer_enabled") is True:
            capture_manifest = safe_path(root, spec.get("capture_manifest", "capture/manifest.json"))
            captured = load_side({**spec, "capture": capture_manifest.parent.relative_to(root).as_posix()}, base)
            manifest = captured["manifest"]
            output = manifest["output"]
            summary = result["observer_summary"]
            expected = {
                "width": output["width"], "height": output["height"],
                "output_frames": manifest["result"]["output_frames"],
                "final_state_hash": manifest["result"]["final_state_hash"],
                "audio_enabled": manifest["result"]["final_export_audio_enabled"],
                "audio_routing": manifest["effective_export_settings"]["audio_routing"],
            }
            if any(summary.get(key) != value for key, value in expected.items()):
                raise InvalidInput("observer ON summary is not bound to its production capture")
            # Cross-check capture manifest renderer/ffmpeg against build provenance without
            # injecting capture-only fields that cannot exist on the observer-OFF side.
            normalize_provenance(manifest, prov_raw, prov_path)
            if (prov_raw.get("ffmpeg_version") is not None
                    and manifest.get("ffmpeg_version") is not None
                    and prov_raw["ffmpeg_version"] != manifest["ffmpeg_version"]):
                raise InvalidInput("observer ON capture and provenance disagree on ffmpeg_version")
            result.update({"capture_manifest": capture_manifest, "capture": capture_manifest.parent})
    return result


def _observer_checks(a, b, policy, mode):
    rows = [gate("capture_only_observations", "engineering_invariants", "NOT_EVALUATED", required=False,
                 reason="observer OFF does not emit capture-only timeline or pre-AAC artifacts")]
    timeout = policy.get("limits", {}).get("timeout_seconds", policy.get("timeout_seconds", PROCESS_TIMEOUT))
    prov = [side.get("provenance") or {} for side in (a, b)]
    required_prov = ("build_profile", "target") if mode == "dsp-observer" else (
        "build_profile", "target", "adapter", "backend", "driver"
    )
    for field in required_prov:
        vals = [doc.get(field) for doc in prov]
        if vals[0] and vals[1] and vals[0] != vals[1]:
            rows.append(gate(f"observer_{field}_provenance", "candidate_repeatability", "INCOMPARABLE",
                             reason=f"observer {field} differs", expected=vals[0], observed=vals[1]))
            return rows
        if not all(vals):
            rows.append(gate(f"observer_{field}_provenance", "candidate_repeatability", "NOT_EVALUATED",
                             reason=f"missing {field} provenance for observer parity"))
            return rows
    if mode == "dsp-observer":
        waves = [wav_evidence(side["payload"]) for side in (a, b)]
        formats = [(wav.sample_format, wav.sample_rate_hz, wav.channels, wav.sample_frames, wav.channel_mask) for wav in waves]
        layout = [side["invocation"]["command_configuration"].get("channel_layout") for side in (a, b)]
        eligible = formats[0] == formats[1] and layout[0] == layout[1] and bool(layout[0])
        equal = waves[0].sha256_pcm == waves[1].sha256_pcm
        rows.append(gate("observer_pcm", "candidate_repeatability",
                         ("PASS" if equal else "FAIL") if eligible else "INCOMPARABLE",
                         expected=formats[0], observed=formats[1]))
        return rows
    summaries = [side["observer_summary"] for side in (a, b)]
    expected_keys = ("width", "height", "output_frames", "audio_enabled", "final_state_hash",
                     "audio_routing")
    for field in expected_keys:
        values = [summary.get(field) for summary in summaries]
        if None in values:
            raise Unavailable(f"missing observer summary field: {field}")
        rows.append(gate(f"observer_{field}", "candidate_repeatability",
                         "PASS" if values[0] == values[1] else "FAIL",
                         expected=values[0], observed=values[1]))
    media = [inspect_media(side["video"], width=summary["width"], height=summary["height"],
                           expected_frames=summary["output_frames"], audio=summary["audio_enabled"],
                           timeout=timeout)
             for side, summary in zip((a, b), summaries)]
    eligible = all(media[0][field] == media[1][field] for field in ("stream_signature", "decoder"))
    same = all(media[0][field] == media[1][field] for field in
               ("video_sha256", "audio_sha256", "frames", "audio_sample_frames"))
    rows.append(gate("observer_decoded_media", "candidate_repeatability",
                     ("PASS" if same else "FAIL") if eligible else "INCOMPARABLE",
                     decoded_parity_proves_uncompressed_input=False))
    return rows


def _repeat_case(case, base, package):
    checks = []
    config = case["policy"]
    mode = case.get("mode", "repeat")
    result = {"kind": "repeatability", "fixture_id": case["fixture_id"],
              "comparison_mode": mode, "package_status": "COMPLETE", "descriptor_sha256": _document_id(case)}
    try:
        if mode not in {"repeat", "capture-observer", "dsp-observer"}:
            raise InvalidInput("unsupported repeatability mode")
        policy = validate_policy(config)
        result["policy"] = policy
        result["policy_sha256"] = _document_id(policy)
        is_full = mode == "repeat"
        a, b = (load_side(case[name], base) if is_full else _load_observer_side(case[name], base, mode)
                for name in ("run_a", "run_b"))
        result["sources"] = (
            {"baseline": _source(a), "candidate": _source(b)} if is_full else
            {"baseline": {"provenance": a["provenance"]}, "candidate": {"provenance": b["provenance"]}}
        )
        checks.append(gate("source_graph", "artifact_integrity", "PASS"))
        result["execution_evidence_note"] = "Offline consistency check of supplied invocation evidence. Metadata is unauthenticated."
        independence = independent_invocations(a, b, mode=mode)
        checks.extend(independence)
        if check_exit(independence):
            return _finish(package, result, checks)
        if is_full:
            checks.extend(compare_engineering(a, b, policy))
            visual = compare_visual(a, b, policy, base=base)
            _visual_checks(visual, checks, policy)
            package.json("visual-comparison.json", visual)
            prov_status = visual.get("render_provenance_status", "NOT_EVALUATED")
            audio_expected = bool(a["manifest"]["result"].get("final_export_audio_enabled")
                                  or b["manifest"]["result"].get("final_export_audio_enabled"))
            decoded_audio = visual.get("decoded_audio_equal")
            eligible = (visual.get("decoded_eligible") and visual.get("decoded_full")
                        and visual.get("required_raw_complete"))
            raw = visual.get("raw_equal")
            if raw is False or visual.get("decoded_equal") is False or (audio_expected and decoded_audio is False):
                video_status = "FAIL"
                video_reason = "repeated execution video or decoded audio differs"
            elif prov_status == "INCOMPARABLE" or (audio_expected and decoded_audio is None and visual.get("decoded_full")):
                video_status = "INCOMPARABLE"
                video_reason = visual.get("render_provenance_reason") or "decoded audio stream signatures differ"
            elif eligible and raw is True and visual.get("decoded_equal") is True and (not audio_expected or decoded_audio is True):
                video_status = "PASS"
                video_reason = None
            else:
                video_status = "NOT_EVALUATED"
                video_reason = visual.get("render_provenance_reason") or "incomplete raw or decoded parity evidence"
            checks.append(gate("repeat_video", "candidate_repeatability", video_status, reason=video_reason))
            pcm_check = protected_pcm(a, b, group="candidate_repeatability")
            pcm_check["id"] = "repeat_pcm"
            checks.append(pcm_check)
        else:
            checks.extend(_observer_checks(a, b, policy, mode))
    except EXPECTED_ERRORS as exc:
        _record_error(exc, checks, result)
    except (KeyError, TypeError, IndexError) as exc:
        _record_error(InvalidInput(f"invalid repeatability evidence: {exc}"), checks, result)
    return _finish(package, result, checks)


def _record_error(exc, checks, result):
    if isinstance(exc, MediaContractError):
        checks.append(gate("media_contract", "engineering_invariants", "FAIL", reason=str(exc)))
    elif isinstance(exc, (Unavailable, ResourceLimitError)):
        checks.append(gate("evidence_unavailable", "engineering_invariants", "NOT_EVALUATED", reason=str(exc)))
        result["package_status"] = "PARTIAL"
    else:
        checks.append(gate("invalid_source", "artifact_integrity", "FAIL", reason=str(exc)))
        result["package_status"] = "FAILED"
    result.setdefault("errors", []).append(str(exc))


def _finish(package, result, checks):
    checks.append(gate("review_pending", "human_artistic_review", "NOT_EVALUATED", required=False,
                       reason="no human review responses have been collected"))
    result["statuses"] = summarize(checks)
    try:
        package.json("engineering-gates.json", {"checks": checks})
        markdown = [f"# Comparison · {result['fixture_id']}", "", "| Gate group | Status |", "| --- | --- |"]
        markdown.extend(f"| {key} | {status} |" for key, status in result["statuses"].items())
        markdown.extend(("", "Human evaluation remains pending.", "", "See engineering-gates.json for evidence and limits."))
        package.publish("REPORT.md", ("\n".join(markdown) + "\n").encode("utf-8"))
    except ResourceLimitError as exc:
        _record_error(exc, checks, result)
        result["statuses"] = summarize(checks)
    result["exit_code"] = check_exit(checks)
    return package.seal(result)


def _case_shape(case, repeat=False):
    if not isinstance(case, dict):
        raise InvalidInput("case descriptor must be an object")
    identifier = case.get("fixture_id")
    if not isinstance(identifier, str) or not identifier or len(identifier) > 100 or not all(
        char.isascii() and (char.isalnum() or char in "-_") for char in identifier
    ):
        raise InvalidInput("invalid fixture_id")
    for bad_key in FORBIDDEN_POLICY_KEYS:
        if bad_key in case:
            raise InvalidInput(f"{bad_key} is controlled by the comparator")
    flat_policy_keys = ("acceptance_profile", "initial_state_policy", "scope", "render_visuals",
                        "review", "limits", "timeout_seconds", "frame_anchors", "protected_region_masks",
                        "control_tags", "whole_roster", "observer_changed", "grayscale")
    if "policy" in case:
        if not isinstance(case.get("policy"), dict):
            raise InvalidInput("case policy must be an object")
        overlap = [k for k in flat_policy_keys if k in case]
        if overlap:
            raise InvalidInput(f"policy keys must not be duplicated at top level and under policy: {overlap}")
        normalized = case
    elif "acceptance_profile" in case or "scope" in case:
        policy = {k: case[k] for k in flat_policy_keys if k in case}
        normalized = {**{k: v for k, v in case.items() if k not in flat_policy_keys}, "policy": policy}
    else:
        raise InvalidInput("case policy must be an object")
    required = ("run_a", "run_b") if repeat else ("baseline", "candidate")
    for name in required:
        if name == "candidate" and normalized.get("self_comparison") is True:
            continue
        if not isinstance(normalized.get(name), dict) or not isinstance(normalized[name].get("root"), str):
            raise InvalidInput(f"missing {name} descriptor or root")
    return normalized


def _descriptor(path):
    document = strict_json(path)
    base = REPO_ROOT if isinstance(document, dict) and document.get("path_base") == "repository" else path.parent
    return document, base


def _batch_cases(path, diagnostics):
    document, base = _descriptor(path)
    raw = document.get("cases") if isinstance(document, dict) else document
    if isinstance(document, dict) and diagnostics and isinstance(raw, list):
        raw = raw + document.get("diagnostics", [])
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_CASES:
        raise InvalidInput(f"batch must declare 1–{MAX_CASES} cases")
    results = []
    ids = set()
    for index, row in enumerate(raw):
        case_base, protected_file = base, None
        try:
            if isinstance(row, str):
                protected_file = safe_path(base, row)
                row, case_base = _descriptor(protected_file)
            row = _case_shape(row)
            if row["fixture_id"] in ids:
                raise InvalidInput(f"duplicate fixture_id: {row['fixture_id']}")
        except EXPECTED_ERRORS as exc:
            row = {"fixture_id": f"invalid-entry-{index + 1}", "_descriptor_error": str(exc)}
        ids.add(row["fixture_id"])
        results.append((row, case_base, protected_file))
    return results


def _protected(cases):
    paths = list(CORPORA)

    def protect(ref, base):
        if isinstance(ref, str):
            paths.append(base / Path(ref))

    for case, base, descriptor_path in cases:
        if descriptor_path:
            paths.append(descriptor_path)
        policy = case.get("policy") if isinstance(case.get("policy"), dict) else {}
        if isinstance(policy.get("protected_region_masks"), list):
            for entry in policy["protected_region_masks"]:
                if isinstance(entry, dict):
                    protect(entry.get("path"), base)
        for key in ("baseline", "candidate", "run_a", "run_b"):
            side = case.get(key)
            if not isinstance(side, dict):
                continue
            for name in ("root", "provenance", "invocation"):
                protect(side.get(name), base)
            if isinstance(side.get("external_assets"), dict):
                for entry in side["external_assets"].values():
                    if isinstance(entry, dict):
                        protect(entry.get("path"), base)
            if isinstance(side.get("relocations"), dict):
                for target_ref in side["relocations"].values():
                    protect(target_ref, base)
            for name in ("vfx", "sfx", "analysis"):
                if isinstance(side.get(name), dict):
                    for value in side[name].values():
                        if isinstance(value, dict):
                            protect(value.get("root"), base)
                            protect(value.get("provenance"), base)
                        else:
                            protect(value, base)
        if isinstance(case.get("evidence_reports"), dict):
            for row in case["evidence_reports"].values():
                if isinstance(row, dict):
                    protect(row.get("path"), base)
                    protect(row.get("export_root"), base)
                    if row.get("evidence_type") in ("aggregate_production_export_evidence", "dsp_observer_release_test_evidence") and isinstance(row.get("path"), str):
                        try:
                            ev_file = local_path(row["path"], base)
                            ev_doc = strict_json(ev_file)
                            if isinstance(ev_doc, dict):
                                protect(ev_doc.get("export_root"), ev_file.parent)
                                protect(ev_doc.get("provenance"), ev_file.parent)
                                protect(ev_doc.get("invocation"), ev_file.parent)
                                if isinstance(ev_doc.get("config"), dict):
                                    protect(ev_doc["config"].get("path"), ev_file.parent)
                                for trow in ev_doc.get("tests", []) if isinstance(ev_doc.get("tests"), list) else []:
                                    if isinstance(trow, dict):
                                        if isinstance(trow.get("log"), dict):
                                            protect(trow["log"].get("path"), ev_file.parent)
                                        if isinstance(trow.get("test_executable"), dict):
                                            protect(trow["test_executable"].get("path"), ev_file.parent)
                        except EXPECTED_ERRORS:
                            pass
    return paths


def _batch_run(cases, package):
    rows = []
    status = "COMPLETE"
    for index, (case, base, _) in enumerate(cases):
        rel = f"cases/{index + 1:03d}-{case['fixture_id']}"
        root = safe_path(package.root, rel)
        root.mkdir(parents=True, exist_ok=False)
        # Keep MANIFEST_RESERVE once for the root batch manifest plus MIN_CASE_RESERVE
        # for each remaining case receipt, and reserve MIN_CASE_RESERVE for this child's manifest.
        remaining = len(cases) - index
        reserved_for_later = MANIFEST_RESERVE + (remaining - 1) * MIN_CASE_RESERVE
        child_reserve = reserved_for_later + MIN_CASE_RESERVE
        child = Package(root, budget=package.budget, reserve=child_reserve)
        bytes_left = package.budget.max_bytes - package.budget.used_bytes
        if bytes_left < child_reserve:
            checks = [gate("batch_output_budget", "engineering_invariants", "NOT_EVALUATED",
                           reason="output budget reserved for mandatory batch receipts")]
            report = child.seal({
                "kind": "fixture", "fixture_id": case["fixture_id"], "package_status": "PARTIAL",
                "exit_code": 3, "statuses": summarize(checks), "unpublished_checks": checks,
            })
        elif "_descriptor_error" in case:
            interim = {"kind": "fixture", "fixture_id": case["fixture_id"], "package_status": "FAILED"}
            checks = []
            _record_error(InvalidInput(case["_descriptor_error"]), checks, interim)
            report = _finish(child, interim, checks)
        else:
            report = _compare_case(case, base, child)
        path = root / MANIFEST
        name = f"{rel}/{MANIFEST}"
        package.records[name] = {"path": name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        rows.append({"fixture_id": case["fixture_id"], "manifest": name, "exit_code": report["exit_code"],
                     "status": report["package_status"], "statuses": report["statuses"]})
        if report["package_status"] != "COMPLETE":
            status = "PARTIAL"
    counts = {code: sum(row["exit_code"] == code for row in rows) for code in (0, 1, 2, 3)}
    summary_stats = {
        "requested": len(cases),
        "processed": len(rows),
        "published_complete": sum(r["status"] == "COMPLETE" for r in rows),
        "passed": counts[0],
        "failed_regression": counts[1],
        "invalid_or_corrupt": counts[2],
        "mandatory_unavailable_or_incomparable": counts[3],
        "human_review_pending": sum(r["statuses"].get("human_artistic_review") == "NOT_EVALUATED" for r in rows),
    }
    try:
        report_lines = [
            "# Batch comparison", "",
            f"- Requested cases: {summary_stats['requested']}",
            f"- Processed cases: {summary_stats['processed']}",
            f"- Complete case packages: {summary_stats['published_complete']}",
            f"- Exit 0 (PASS): {summary_stats['passed']}",
            f"- Exit 1 (Regression): {summary_stats['failed_regression']}",
            f"- Exit 2 (Invalid/Corrupt): {summary_stats['invalid_or_corrupt']}",
            f"- Exit 3 (Unavailable/Incomparable/Partial): {summary_stats['mandatory_unavailable_or_incomparable']}",
            f"- Human review pending: {summary_stats['human_review_pending']}",
            "",
            "| Case | Exit | Package | Integrity | Comparability | Engineering | Scope | Human |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in rows:
            st = r["statuses"]
            report_lines.append(
                f"| {r['fixture_id']} | {r['exit_code']} | {r['status']} | {st['artifact_integrity']} | "
                f"{st['input_comparability']} | {st['engineering_invariants']} | {st['authorized_change_scope']} | "
                f"{st['human_artistic_review']} |"
            )
        package.publish("REPORT.md", ("\n".join(report_lines) + "\n").encode("utf-8"))
    except ResourceLimitError:
        status = "PARTIAL"
    aggregate = {group: next((s for s in STATUSES if any(r["statuses"][group] == s for r in rows)), "NOT_EVALUATED")
                 for group in GROUPS}
    return package.seal({"kind": "batch", "package_status": status, "cases": rows, "requested_cases": len(cases),
                         "summary": summary_stats,
                         "counts_by_exit": {str(key): value for key, value in counts.items()}, "statuses": aggregate,
                         "exit_code": exit_priority([r["exit_code"] for r in rows] + ([3] if status != "COMPLETE" else []))})


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="workflow", required=True)
    for name in ("fixture", "batch", "repeatability"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--out-dir", type=Path, required=True)
        sub.add_argument("--output-bytes", type=int, default=DEFAULT_OUTPUT)
        if name == "fixture":
            choice = sub.add_mutually_exclusive_group(required=True)
            choice.add_argument("--case", type=Path)
            choice.add_argument("--canonical", metavar="FIXTURE_ID")
            sub.add_argument("--review-seed", type=int)
        elif name == "batch":
            sub.add_argument("--cases", type=Path, required=True)
            sub.add_argument("--include-diagnostics", action="store_true")
        else:
            sub.add_argument("--case", type=Path, required=True)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--report-dir", type=Path, required=True)
    verify.add_argument("--manifest-sha256")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    cwd = Path.cwd()
    try:
        if args.workflow == "verify":
            root = local_path(str(args.report_dir), cwd)
            doc, code = verify_package(root, args.manifest_sha256)
            print(f"{root}: {doc['package_status']}, recorded gate exit {doc['exit_code']}")
            return code
        if not MANIFEST_RESERVE * 2 <= args.output_bytes <= 16 * DEFAULT_OUTPUT:
            raise InvalidInput("--output-bytes must be between 2 MiB and 8 GiB")
        if args.workflow == "batch":
            path = local_path(str(args.cases), cwd)
            cases = _batch_cases(path, args.include_diagnostics)
        elif args.workflow == "fixture" and args.canonical:
            path = REGISTRY
            cases = [case for case in _batch_cases(path, True) if case[0]["fixture_id"] == args.canonical]
            if len(cases) != 1:
                raise InvalidInput(f"fixture not present in registry: {args.canonical}")
        else:
            path = local_path(str(args.case), cwd)
            raw, base = _descriptor(path)
            cases = [(_case_shape(raw, args.workflow == "repeatability"), base, path)]
        if args.workflow == "fixture" and args.review_seed is not None:
            case, base, source = cases[0]
            policy = case["policy"]
            review = policy.get("review", {})
            if not isinstance(review, dict):
                raise InvalidInput("review policy must be an object")
            cases = [({**case, "policy": {**policy, "review": {**review, "seed": args.review_seed}}},
                      base, source)]
        descriptor_hash = sha256_file(path)
        if args.workflow == "batch" and args.output_bytes < MANIFEST_RESERVE + len(cases) * MIN_CASE_RESERVE + 16 * 1024:
            raise InvalidInput("--output-bytes cannot hold the batch index and all case receipts")
        root = validate_and_create_output_dir(local_path(str(args.out_dir), cwd),
                                              protected_roots=[path, *_protected(cases)])
        package = Package(root, args.output_bytes)
        package.json("comparison-request.json", {
            "descriptor": str(path), "descriptor_sha256": descriptor_hash, "workflow": args.workflow,
            "output_bytes": args.output_bytes, "manifest_reserve_bytes": MANIFEST_RESERVE,
            "included_cases": [row["fixture_id"] for row, _, _ in cases],
        })
        if args.workflow == "batch":
            result = _batch_run(cases, package)
        else:
            case, base, _ = cases[0]
            callback = _repeat_case if args.workflow == "repeatability" else _compare_case
            result = callback(case, base, package)
        print(f"{root}: {result['package_status']}, gate exit {result['exit_code']}")
        return result["exit_code"]
    except (Unavailable, ResourceLimitError) as exc:
        print(f"comparison incomplete: {exc}", file=sys.stderr)
        return 3
    except (*EXPECTED_ERRORS, KeyError, TypeError, IndexError) as exc:
        print(f"invalid comparison: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
