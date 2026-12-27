"""Comparator tests use temporary, explicitly synthetic evidence."""

import json
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave

from scripts.av_lab.compare import (
    Package,
    check_exit,
    exit_priority,
    main,
    verify_package,
)
from scripts.av_lab.comparison_inputs import InvalidInput
from scripts.av_lab.wav_io import ResourceLimitError, sha256_file


class PublicationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "comparison"
        self.root.mkdir()

    def make_failed_gate(self, package):
        package.json("engineering-gates.json", {"checks": [
            {"group": "artifact_integrity", "status": "PASS", "required": True},
            {"group": "input_comparability", "status": "PASS", "required": True},
            {"group": "engineering_invariants", "status": "FAIL", "required": True},
        ]})
        package.seal({
            "kind": "fixture",
            "fixture_id": "synthetic",
            "package_status": "COMPLETE",
            "exit_code": 1,
            "statuses": {
                "artifact_integrity": "PASS",
                "input_comparability": "PASS",
                "engineering_invariants": "FAIL",
                "authorized_change_scope": "NOT_EVALUATED",
                "candidate_repeatability": "NOT_EVALUATED",
                "objective_artistic_targets": "NOT_EVALUATED",
                "human_artistic_review": "NOT_EVALUATED",
            },
        })

    def test_complete_failed_quality_gate_verifies(self):
        package = Package(self.root, 2 * 1024 * 1024)
        self.make_failed_gate(package)
        report, code = verify_package(self.root)
        self.assertEqual(report["exit_code"], 1)
        self.assertEqual(code, 0)

    def test_corruption_and_external_manifest_digest(self):
        package = Package(self.root, 2 * 1024 * 1024)
        self.make_failed_gate(package)
        digest = sha256_file(self.root / "comparison-manifest.json")
        self.assertEqual(verify_package(self.root, digest)[1], 0)
        with self.assertRaises(InvalidInput):
            verify_package(self.root, "0" * 64)
        (self.root / "engineering-gates.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(InvalidInput):
            verify_package(self.root)

    def test_quota_preserves_manifest_space_and_never_overwrites(self):
        package = Package(self.root, 1024 * 1024 + 2)
        package.publish("a.txt", b"x")
        with self.assertRaises(ResourceLimitError):
            package.publish("b.txt", b"yy")
        with self.assertRaises((InvalidInput, FileExistsError)):
            package.publish("a.txt", b"y")
        package.seal({
            "kind": "fixture",
            "fixture_id": "synthetic",
            "package_status": "PARTIAL",
            "exit_code": 3,
        })
        self.assertEqual((self.root / "a.txt").read_bytes(), b"x")
        self.assertEqual(verify_package(self.root)[1], 3)

    def test_strict_manifest_and_rejected_artifact_path(self):
        self.make_failed_gate(Package(self.root, 2 * 1024 * 1024))
        manifest = self.root / "comparison-manifest.json"
        data = json.loads(manifest.read_bytes())
        data["artifacts"][0]["path"] = "../outside"
        manifest.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(InvalidInput):
            verify_package(self.root)
        manifest.write_text('{"kind":"fixture","kind":"batch"}', encoding="utf-8")
        with self.assertRaises(InvalidInput):
            verify_package(self.root)

    def test_required_evidence_and_batch_precedence(self):
        rows = [{"group": "artifact_integrity", "status": "PASS", "required": True},
                {"group": "engineering_invariants", "status": "NOT_EVALUATED", "required": True}]
        self.assertEqual(check_exit(rows), 3)
        self.assertEqual(exit_priority([0, 3, 1, 2]), 2)
        rows.append({"group": "engineering_invariants", "status": "FAIL", "required": True})
        self.assertEqual(check_exit(rows), 1)


class DspObserverWorkflowTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def observer(self, label, enabled, samples=b"\x00\x01" * 8):
        root = self.root / label
        root.mkdir()
        wav = root / "voice.wav"
        with wave.open(str(wav), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(48000)
            stream.writeframes(samples)
        marker = "1" if enabled else "2"
        provenance = self.root / f"{label}-build.json"
        invocation = self.root / f"{label}-invocation.json"
        self.write(provenance, {"executable_sha256": "a" * 64, "build_profile": "release", "target": "synthetic"})
        self.write(invocation, {
            "invocation_id": f"synthetic-{label}", "started_at": f"2026-12-01T12:0{marker}:00Z",
            "finished_at": f"2026-12-01T12:0{marker}:01Z", "executable_sha256": "a" * 64,
            "observer_enabled": enabled, "observer_argument": "--observe",
            "command_configuration": {"recipe": "synthetic", "seed": 1, "channel_layout": "mono"},
            "argv": ["synthetic-dsp", *(["--observe"] if enabled else []), "--out", str(wav)],
            "outputs": {"payload": {"path": str(wav), "sha256": sha256_file(wav)}},
        })
        return {"root": str(root), "payload": wav.name, "provenance": str(provenance), "invocation": str(invocation)}

    @staticmethod
    def write(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    def run_pair(self, a, b, name):
        descriptor = self.root / f"{name}.json"
        target = self.root / f"{name}-output"
        self.write(descriptor, {"fixture_id": "synthetic-dsp", "mode": "dsp-observer",
                                "policy": {"acceptance_profile": "diagnostic"}, "run_a": a, "run_b": b})
        with contextlib.redirect_stdout(io.StringIO()):
            exit_code = main(["repeatability", "--case", str(descriptor), "--out-dir", str(target)])
            verify_code = main(["verify", "--report-dir", str(target)])
        return exit_code, verify_code, json.loads((target / "engineering-gates.json").read_bytes())["checks"]

    def test_exact_observer_pair_only_claims_shared_payload(self):
        code, verified, rows = self.run_pair(self.observer("on", True), self.observer("off", False), "pass")
        self.assertEqual((code, verified), (0, 0))
        by_id = {row["id"]: row for row in rows}
        self.assertEqual(by_id["observer_pcm"]["status"], "PASS")
        self.assertEqual(by_id["capture_only_observations"]["status"], "NOT_EVALUATED")
        self.assertFalse(by_id["capture_only_observations"]["required"])

    def test_reused_output_and_changed_observer_pcm_are_detected(self):
        a = self.observer("on", True)
        code, verified, _ = self.run_pair(a, a, "reuse")
        self.assertEqual((code, verified), (1, 0))
        b = self.observer("off", False, samples=b"\x10\x01" * 8)
        code, verified, rows = self.run_pair(a, b, "changed")
        self.assertEqual((code, verified), (1, 0))
        self.assertIn("observer_pcm", {row["id"] for row in rows if row["status"] == "FAIL"})


class DefectRegressionTests(unittest.TestCase):
    """RED-first regression tests for defects audited across CP1-CP4."""

    def test_packet_timing_allows_mp4_1ms_header_floor_on_mod3_eq_2_when_packets_exact(self):
        from scripts.av_lab.comparison_media import _packet_timing

        # 92 frames @ 60 FPS -> 92000/60000 s, MP4 mvhd 1000 Hz floors to 1533ms -> 91980/60000
        video = {
            "index": 0,
            "time_base": "1/60000",
            "start_pts": 0,
            "duration_ts": 91980,
        }
        packets = [{"stream_index": 0, "pts": i * 1000, "duration": 1000} for i in range(92)]
        _packet_timing({"packets": packets}, video, None, 92)

        # A real missing/drifted frame duration (e.g., 91000) must still fail!
        from scripts.av_lab.comparison_media import MediaContractError
        bad_video = {**video, "duration_ts": 91000}
        with self.assertRaises(MediaContractError):
            _packet_timing({"packets": packets}, bad_video, None, 92)

    def test_visual_checks_reports_actual_contract_error_and_missing_raw_anchors(self):
        from scripts.av_lab.compare import _visual_checks

        visual = {
            "media_valid": True,
            "media_regression": True,
            "media": {"baseline": {"frames": 10}, "candidate": {"frames": 10}},
            "views": {
                "primary:current_match": {
                    "media_regression": True,
                    "media": {
                        "baseline": {"contract_error": "synthetic packet grid drift"},
                        "candidate": {"contract_error": "synthetic packet grid drift"},
                    },
                }
            },
            "sync_media": {},
            "required_raw_complete": False,
            "raw_coverage": {
                "required_anchors": [0, 10],
                "missing_raw_anchors": [10],
            },
        }
        checks = []
        _visual_checks(visual, checks)
        by_id = {row["id"]: row for row in checks}
        self.assertEqual(by_id["production_stream_contract"]["status"], "FAIL")
        self.assertIn("synthetic packet grid drift", by_id["production_stream_contract"]["reason"])
        self.assertIn("raw_required_anchors", by_id)
        self.assertEqual(by_id["raw_required_anchors"]["status"], "NOT_EVALUATED")

    def test_metric_checks_activates_w6_provisional_only_for_whole_roster_integration(self):
        from scripts.av_lab.compare import _metric_checks

        audio = {
            "packages": {},
            "w6_power_ratio": {
                "w6": {
                    "baseline": {"value_db": 11.69, "reason": None},
                    "candidate": {"value_db": 5.20, "reason": None},
                    "candidate_minus_baseline_db": -6.49,
                    "target_reduction_db": 6.0,
                    "target_is_provisional": True,
                    "target_applicable": True,
                }
            },
        }
        # Single-weapon profile must NOT gate on W6 whole-roster ratio
        weapon_checks = []
        _metric_checks(audio, {"acceptance_profile": "weapon", "scope": {"kind": "sfx-only"}}, weapon_checks)
        self.assertEqual(weapon_checks[0]["status"], "NOT_EVALUATED")

        # Integration + whole_roster evaluates provisional target (PASS when delta <= -6.0)
        integ_checks = []
        _metric_checks(
            audio,
            {"acceptance_profile": "integration", "scope": {"kind": "combined", "whole_roster": True}},
            integ_checks,
        )
        by_id = {row["id"]: row for row in integ_checks}
        self.assertIn("w6_power_ratio_provisional", by_id)
        self.assertEqual(by_id["w6_power_ratio_provisional"]["status"], "PASS")
        self.assertFalse(by_id["w6_power_ratio_provisional"]["required"])

        # Integration + whole_roster with delta > -6.0 -> NEEDS_REVIEW (not FAIL)
        audio_small = {
            "packages": {},
            "w6_power_ratio": {
                "w6": {
                    "baseline": {"value_db": 11.69, "reason": None},
                    "candidate": {"value_db": 8.69, "reason": None},
                    "candidate_minus_baseline_db": -3.0,
                    "target_reduction_db": 6.0,
                    "target_is_provisional": True,
                    "target_applicable": True,
                }
            },
        }
        integ_review = []
        _metric_checks(
            audio_small,
            {"acceptance_profile": "integration", "scope": {"kind": "combined", "whole_roster": True}},
            integ_review,
        )
        self.assertEqual(integ_review[0]["status"], "NEEDS_REVIEW")

    def test_review_level_match_returns_none_gains_on_silence(self):
        import numpy as np
        from scripts.av_lab.comparison_media import review_level_match

        silent = np.zeros((800, 2), dtype=np.float64)
        gains, meta = review_level_match([silent, silent])
        self.assertIsNone(gains)
        self.assertEqual(meta["status"], "NOT_EVALUATED")
        self.assertEqual(meta["reason"], "silent_excerpt")

    def test_raw_vs_decoded_pixel_stages_are_incomparable(self):
        from scripts.av_lab.comparison_media import compare_pixel_stages

        payload = b"\x10\x20\x30\xff" * 16
        same = compare_pixel_stages("raw_rgba", "raw_rgba", payload, payload)
        self.assertEqual(same["status"], "PASS")
        self.assertEqual(same["changed_pixels"], 0)

        mixed = compare_pixel_stages("raw_rgba", "decoded_h264", payload, payload)
        self.assertEqual(mixed["status"], "INCOMPARABLE")
        self.assertIn("raw_vs_decoded", mixed["reason"])

    def test_validate_policy_rejects_weakening_declarations(self):
        from scripts.av_lab.comparison_gates import validate_policy

        for bad_key in (
            "disable_state_comparison",
            "allow_duplicate_records",
            "ignore_event_order",
            "optional_mandatory_evidence",
            "authorize_shared_changes",
            "skip_integrity",
        ):
            with self.assertRaises(ValueError):
                validate_policy({"acceptance_profile": "weapon", "scope": {"kind": "vfx-only"}, bad_key: True})

    def test_flat_descriptor_form_is_accepted_and_normalized(self):
        from scripts.av_lab.compare import _case_shape

        flat = {
            "fixture_id": "synthetic-flat",
            "acceptance_profile": "diagnostic",
            "initial_state_policy": "legacy_tick1",
            "scope": {"kind": "diagnostic"},
            "self_comparison": True,
            "baseline": {"root": "some/path"},
        }
        normalized = _case_shape(flat)
        self.assertEqual(normalized["policy"]["acceptance_profile"], "diagnostic")
        self.assertEqual(normalized["policy"]["initial_state_policy"], "legacy_tick1")
        self.assertEqual(normalized["policy"]["scope"]["kind"], "diagnostic")

    def test_legacy_tick1_explicitly_records_full_init_not_verified(self):
        from scripts.av_lab.comparison_gates import _initial_checks

        side = {
            "manifest": {"capture_schema_version": 1},
            "simulation": [{"simulation_tick": 1, "state_hash_sha256": "a" * 64}],
        }
        rows = _initial_checks(
            side,
            side,
            {"acceptance_profile": "weapon", "initial_state_policy": "legacy_tick1"},
        )
        by_id = {row["id"]: row for row in rows}
        self.assertEqual(by_id["initial_observed"]["status"], "PASS")
        self.assertEqual(by_id["initial_pre_step"]["status"], "NOT_EVALUATED")
        self.assertFalse(by_id["initial_pre_step"]["required"])
        self.assertTrue(by_id["initial_pre_step"]["legacy_tick1_applied"])
        self.assertFalse(by_id["initial_pre_step"]["full_initialization_state_verified"])


def _write_json(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def _make_pcm16_wav(path: Path, sample_frames: int, channels: int = 2, amp: int = 4000) -> dict:
    import hashlib
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(sample_frames, dtype=np.float64) / 48000.0
    mono = np.rint(amp * np.sin(2.0 * np.pi * 440.0 * t)).astype("<i2")
    if channels == 2:
        data = np.column_stack([mono, mono]).astype("<i2")
    else:
        data = mono.reshape(-1, 1)
    raw_pcm = data.tobytes()
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(channels)
        stream.setsampwidth(2)
        stream.setframerate(48000)
        stream.writeframes(raw_pcm)
    return {
        "path": path.name,
        "bytes": path.stat().st_size,
        "pcm_bytes": len(raw_pcm),
        "channels": channels,
        "sample_rate": 48000,
        "bits_per_sample": 16,
        "sample_format": "pcm_s16le",
        "sample_frames": sample_frames,
        "sha256_file": sha256_file(path),
        "sha256_pcm": hashlib.sha256(raw_pcm).hexdigest(),
    }


def _encode_synthetic_mp4(mp4_path: Path, rgba_frames: list[bytes], width: int, height: int, wav_path: Path | None) -> None:
    import subprocess

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{width}x{height}", "-r", "60", "-i", "pipe:0",
    ]
    if wav_path is not None:
        cmd.extend(["-i", str(wav_path), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k"])
    else:
        cmd.extend(["-map", "0:v:0", "-an"])
    cmd.extend([
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-video_track_timescale", "60000", "-threads", "1", str(mp4_path),
    ])
    proc = subprocess.run(cmd, input=b"".join(rgba_frames), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"synthetic ffmpeg encode failed: {proc.stderr.decode('utf-8', errors='replace')}")


def _regenerate_inventory(case_root: Path) -> None:
    checksums = {}
    for path in sorted(case_root.rglob("*")):
        if path.is_file() and path.name != "checksums.json":
            checksums[path.relative_to(case_root).as_posix()] = sha256_file(path)
    _write_json(case_root / "checksums.json", checksums)


def _build_synthetic_capture(
    case_root: Path,
    *,
    width: int = 1080,
    height: int = 1920,
    aspect: str = "Vertical9x16",
    frames: int = 3,
    seed: int = 48209,
    pixel_rgba: tuple[int, int, int, int] = (40, 50, 60, 255),
    pcm_amp: int = 4000,
    build_profile: str = "release",
    driver: str | None = "560.94",
    weapon_id: str = "executioner_axe",
    opponent_id: str = "aegis_shield",
    bgm_path: str | None = None,
    executable_sha: str | None = None,
    invocation_id: str = "synthetic-run-1",
    started_at: str = "2026-12-25T10:00:00Z",
    finished_at: str = "2026-12-25T10:00:05Z",
) -> dict:
    import hashlib

    case_root.mkdir(parents=True, exist_ok=True)
    capture = case_root / "capture"
    frames_dir = capture / "frames"
    audio_dir = capture / "audio"
    frames_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    exe_sha = executable_sha or ("a" * 64)
    rgba_bytes = bytes(pixel_rgba) * (width * height)
    rgba_sha = hashlib.sha256(rgba_bytes).hexdigest()
    frame_entries = []
    rgba_list = []
    for f in range(frames):
        rgba_list.append(rgba_bytes)
        if f in (0, frames - 1):
            rel = f"frames/{f:08d}.rgba"
            (capture / rel).write_bytes(rgba_bytes)
            frame_entries.append({
                "output_frame": f, "path": rel, "width": width, "height": height,
                "pixel_format": "rgba8", "row_stride": width * 4,
                "row_layout": "tightly packed top-to-bottom", "sha256": rgba_sha,
            })

    wav_path = audio_dir / "mastered_sfx_pcm.wav"
    wav_info = _make_pcm16_wav(wav_path, frames * 800, channels=2, amp=pcm_amp)
    audio_entry = {
        **wav_info,
        "path": "audio/mastered_sfx_pcm.wav",
        "capture_point": "mastered procedural SFX WAV, direct AAC encoder input",
    }

    video_path = case_root / "production.mp4"
    _encode_synthetic_mp4(video_path, rgba_list, width, height, wav_path)

    sim_rows = []
    for idx in range(frames):
        state_hash = hashlib.sha256(f"synthetic-state:{seed}:{idx + 1}".encode()).hexdigest()
        sim_rows.append({
            "source_index": idx,
            "simulation_tick": idx + 1,
            "state_hash_sha256": state_hash,
            "ultimate_mode": "signature",
            "signature_effects": [
                {
                    "activation_ordinal": 1,
                    "effect": {
                        "runner_id": weapon_id,
                        "kind": "guillotine_rampage",
                        "phase": "telegraph" if idx == 0 else "active",
                        "progress": 0.0 if idx == 0 else 0.5,
                        "step_index": idx,
                        "empowered": False,
                    },
                }
            ],
            "projectiles": [],
        })

    event_rows = [
        {
            "source_index": 0,
            "simulation_tick": 1,
            "original_event_ordinal": 0,
            "activation_ordinal": 1,
            "event": {
                "kind": "ultimate_activated",
                "tick": 1,
                "runner_id": weapon_id,
                "ultimate_name": "Guillotine Rampage",
            },
        }
    ]

    pres_rows = []
    for f in range(frames):
        pres_rows.append({
            "kind": "base",
            "output_frame": f,
            "source_index": f,
            "subframe": 0,
            "interpolation_alpha": None,
            "extra_holds": 0,
            "ko_split": False,
            "mini_ko_split": False,
            "audio_sample_frame_offset": f * 800,
        })
        if f == 0:
            pres_rows.append({
                "kind": "audio_event",
                "source_index": 0,
                "original_event_ordinal": 0,
                "mixer_batch_ordinal": 0,
                "ordinal_in_batch": 0,
                "batch_kind": "all",
                "output_frame": 0,
                "audio_sample_frame_offset": 0,
                "emitted_voice_count": 1,
                "voice_status": "emitted",
            })
        pres_rows.append({"kind": "encoder_frame", "output_frame": f})

    _write_jsonl(capture / "simulation.jsonl", sim_rows)
    _write_jsonl(capture / "events.jsonl", event_rows)
    _write_jsonl(capture / "presentation.jsonl", pres_rows)

    config = {
        "seed": seed,
        "rules": {"ultimate_mode": "signature", "ultimates_enabled": True},
        "contestants": [
            {"id": weapon_id, "role": "normal", "weapon": {"id": weapon_id}},
            {"id": opponent_id, "role": "normal", "weapon": {"id": opponent_id}},
        ],
    }
    _write_json(capture / "resolved-config.json", config)

    export_settings = {
        "aspect": aspect, "theme": "Colosseum", "procedural_sfx_enabled": True,
        "bgm_path": bgm_path, "voice_bank_dir": None, "post_ko_ticks": 90,
        "intro_announcer": "Disabled", "max_ticks": frames,
    }
    fp_payload = json.dumps({"version": 1, "seed": seed, "config": config, "export_settings": export_settings},
                            sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest = {
        "capture_schema_version": 1,
        "status": "COMPLETE",
        "effective_seed": seed,
        "resolved_configuration": "resolved-config.json",
        "configuration_fingerprint": {
            "version": 1, "algorithm": "sha256",
            "format": "canonical serde_json compact, recursively sorted object keys, version 1",
            "path_identity_lossless": True,
            "value": hashlib.sha256(fp_payload).hexdigest(),
        },
        "output": {"path": str(video_path), "width": width, "height": height, "fps": 60},
        "audio_format": {"channels": 2, "format": "pcm_s16le", "sample_rate": 48000},
        "export_settings": export_settings,
        "effective_export_settings": {
            "procedural_sfx_enabled": True, "final_export_audio_expected": True,
            "audio_routing": "direct_aac", "post_ko_ticks": 90, "intro_announcer": "Disabled",
        },
        "planned_output_frames": frames,
        "trim_start_source_index": 0,
        "capture_window": {"first_output_frame": 0, "last_output_frame": frames - 1},
        "record_counts": [len(sim_rows), len(event_rows), len(pres_rows)],
        "frames": frame_entries,
        "audio": audio_entry,
        "result": {
            "output_frames": frames, "start_tick": 0, "first_contact_tick": None,
            "final_state_hash": sim_rows[-1]["state_hash_sha256"],
            "final_export_audio_enabled": True,
        },
        "renderer": {"adapter": "Synthetic Test GPU", "backend": "Vulkan"},
        "ffmpeg_version": "ffmpeg synthetic",
        "source_commit": "0" * 40,
        "source_dirty": False,
        "errors_and_truncation": [],
        "retained_staging_files": [],
        "warnings": [],
    }
    _write_json(capture / "manifest.json", manifest)
    _regenerate_inventory(case_root)

    prov_path = case_root.parent / f"{case_root.name}-provenance.json"
    prov_doc = {
        "executable_sha256": exe_sha, "build_profile": build_profile,
        "target": "x86_64-pc-windows-msvc", "adapter": "Synthetic Test GPU",
        "backend": "Vulkan",
    }
    if driver is not None:
        prov_doc["driver"] = driver
    _write_json(prov_path, prov_doc)

    inv_path = case_root.parent / f"{case_root.name}-invocation.json"
    _write_json(inv_path, {
        "invocation_id": invocation_id,
        "started_at": started_at,
        "finished_at": finished_at,
        "executable_sha256": exe_sha,
        "observer_enabled": True,
        "command_configuration": {"seed": seed, "aspect": aspect, "frames": frames},
        "argv": ["sim-cli", "render", "--seed", str(seed), "--out", str(video_path), "--capture-dir", str(capture)],
        "outputs": {
            "video": {"path": str(video_path), "sha256": sha256_file(video_path)},
            "capture_manifest": {"path": str(capture / "manifest.json"), "sha256": sha256_file(capture / "manifest.json")},
        },
    })
    return {
        "root": str(case_root),
        "provenance": str(prov_path),
        "invocation": str(inv_path),
    }


class SyntheticGateMatrixTests(unittest.TestCase):
    """Comprehensive synthetic positive/negative gate tests per M7.0F.1 §14."""

    @classmethod
    def setUpClass(cls):
        cls._shared_tmp = TemporaryDirectory()
        cls.shared_root = Path(cls._shared_tmp.name)
        cls.base_spec = _build_synthetic_capture(cls.shared_root / "base", invocation_id="synthetic-base")

    @classmethod
    def tearDownClass(cls):
        cls._shared_tmp.cleanup()

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def clone_base(self, name: str, *, mutate_fn=None, regen_inventory: bool = True, **prov_overrides) -> dict:
        import shutil

        dst = self.tmp / name
        shutil.copytree(Path(self.base_spec["root"]), dst)
        # Re-bind recorded output path to dst/production.mp4
        mpath = dst / "capture" / "manifest.json"
        m = json.loads(mpath.read_bytes())
        m["output"]["path"] = str(dst / "production.mp4")
        _write_json(mpath, m)
        if mutate_fn is not None:
            mutate_fn(dst)
        if regen_inventory:
            _regenerate_inventory(dst)
        prov = json.loads(Path(self.base_spec["provenance"]).read_bytes())
        prov.update(prov_overrides)
        prov_path = self.tmp / f"{name}-provenance.json"
        _write_json(prov_path, prov)
        return {"root": str(dst), "provenance": str(prov_path)}

    def run_fixture_case(self, case_doc: dict, name: str, extra_args=()):
        desc = self.tmp / f"{name}.json"
        out = self.tmp / f"{name}-out"
        _write_json(desc, case_doc)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            code = main(["fixture", "--case", str(desc), "--out-dir", str(out), *extra_args])
        manifest = json.loads((out / "comparison-manifest.json").read_bytes()) if (out / "comparison-manifest.json").is_file() else None
        eg = json.loads((out / "engineering-gates.json").read_bytes())["checks"] if (out / "engineering-gates.json").is_file() else []
        return code, out, manifest, eg

    def test_mutated_simulation_hash_fails_engineering_gate(self):
        def mutate(dst: Path):
            sim_p = dst / "capture" / "simulation.jsonl"
            rows = [json.loads(ln) for ln in sim_p.read_text(encoding="utf-8").splitlines()]
            rows[1]["state_hash_sha256"] = "f" * 64
            _write_jsonl(sim_p, rows)

        cand = self.clone_base("mut-hash", mutate_fn=mutate)
        code, out, m, checks = self.run_fixture_case({
            "fixture_id": "synthetic-mut-hash",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1", "scope": {"kind": "diagnostic"}},
            "baseline": self.base_spec, "candidate": cand,
        }, "mut-hash")
        self.assertEqual(code, 1)
        self.assertEqual(m["package_status"], "COMPLETE")
        self.assertEqual(m["statuses"]["engineering_invariants"], "FAIL")
        by_id = {r["id"]: r for r in checks}
        self.assertEqual(by_id["ordered_simulation"]["status"], "FAIL")
        self.assertEqual(by_id["ordered_simulation"]["first_difference"]["path"], [1, "state_hash_sha256"])
        self.assertEqual(by_id["ordered_simulation"]["first_difference"].get("baseline_row", {}).get("simulation_tick"), 2)
        self.assertEqual(verify_package(out)[1], 0)

    def test_tick_zero_compares_the_observed_snapshot_and_rejects_post_step_metadata(self):
        from scripts.av_lab.comparison_gates import compare_engineering
        from scripts.av_lab.comparison_inputs import InvalidInput, load_side

        def with_initial(name, *, tick=0, hp=100.0, malformed=False):
            def mutate(dst):
                path = dst / "capture" / "manifest.json"
                manifest = json.loads(path.read_bytes())
                config = json.loads(path.with_name("resolved-config.json").read_bytes())
                runners = sorted(contestant["id"] for contestant in config["contestants"])
                snapshot = {
                    "tick": tick, "elapsed_secs": 0.0, "hit_stop_ticks": 0,
                    "bodies": [{"id": runner, "hp": hp, "max_hp": 100.0, "rotation_rad": 0.0,
                                "weapon_angle": 0.0, "position": [0.0, 0.0], "velocity": [0.0, 0.0]}
                               for runner in runners],
                    "ultimate_mode": "signature", "stats": {"is_finished": False},
                    "events": [], "projectiles": [], "script_warnings": [], "signature_effects": [], "prefabs": [],
                }
                if malformed:
                    snapshot["bodies"][0].pop("velocity")
                manifest["initial_pre_step"] = {
                    "simulation_tick": tick,
                    "state_hash_sha256": "a" * 64,
                    "snapshot": snapshot,
                }
                _write_json(path, manifest)

            return self.clone_base(name, mutate_fn=mutate)

        baseline = load_side(with_initial("tick0-a"), self.tmp)
        policy = {"acceptance_profile": "weapon", "initial_state_policy": "require_tick0"}
        passes = {row["id"]: row for row in compare_engineering(
            baseline, load_side(with_initial("tick0-b"), self.tmp), policy
        )}["initial_pre_step"]
        self.assertEqual(passes["status"], "PASS")
        self.assertTrue(passes["pre_step_render_snapshot_verified"])
        self.assertFalse(passes["full_initialization_state_verified"])

        differs = {row["id"]: row for row in compare_engineering(
            baseline, load_side(with_initial("tick0-mut", hp=99.0), self.tmp), policy
        )}["initial_pre_step"]
        self.assertEqual(differs["status"], "FAIL")
        self.assertEqual(differs["first_difference"]["path"], ["snapshot", "bodies", 0, "hp"])

        with self.assertRaisesRegex(InvalidInput, "tick 0"):
            load_side(with_initial("post-step", tick=1), self.tmp)
        with self.assertRaisesRegex(InvalidInput, "body velocity"):
            load_side(with_initial("incomplete-snapshot", malformed=True), self.tmp)

    def test_missing_duplicate_reordered_and_additional_records_fail(self):
        # 1. Missing simulation record (with updated record_counts)
        def drop_sim(dst: Path):
            sim_p = dst / "capture" / "simulation.jsonl"
            rows = [json.loads(ln) for ln in sim_p.read_text(encoding="utf-8").splitlines()][:-1]
            _write_jsonl(sim_p, rows)
            mp = dst / "capture" / "manifest.json"
            m = json.loads(mp.read_bytes())
            m["record_counts"][0] = len(rows)
            m["result"]["final_state_hash"] = rows[-1]["state_hash_sha256"]
            _write_json(mp, m)

        code, _, _, checks = self.run_fixture_case({
            "fixture_id": "synthetic-missing-row",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1", "scope": {"kind": "diagnostic"}},
            "baseline": self.base_spec, "candidate": self.clone_base("missing-row", mutate_fn=drop_sim),
        }, "missing-row")
        self.assertEqual(code, 1)
        self.assertIn("FAIL", {r["status"] for r in checks if r["group"] == "engineering_invariants"})

        # 2. Duplicate event record
        def dup_event(dst: Path):
            ev_p = dst / "capture" / "events.jsonl"
            rows = [json.loads(ln) for ln in ev_p.read_text(encoding="utf-8").splitlines()]
            rows.append(dict(rows[0]))
            _write_jsonl(ev_p, rows)
            mp = dst / "capture" / "manifest.json"
            m = json.loads(mp.read_bytes())
            m["record_counts"][1] = len(rows)
            _write_json(mp, m)

        code, _, _, _ = self.run_fixture_case({
            "fixture_id": "synthetic-dup-event",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1", "scope": {"kind": "diagnostic"}},
            "baseline": self.base_spec, "candidate": self.clone_base("dup-event", mutate_fn=dup_event),
        }, "dup-event")
        self.assertEqual(code, 1)

        # 3. Reordered presentation records
        def reorder_pres(dst: Path):
            p = dst / "capture" / "presentation.jsonl"
            rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines()]
            rows[0], rows[-1] = rows[-1], rows[0]
            _write_jsonl(p, rows)

        code, _, _, _ = self.run_fixture_case({
            "fixture_id": "synthetic-reorder",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1", "scope": {"kind": "diagnostic"}},
            "baseline": self.base_spec, "candidate": self.clone_base("reorder", mutate_fn=reorder_pres),
        }, "reorder")
        self.assertEqual(code, 1)

        # 4. Additional simulation record beyond manifest count
        def extra_sim(dst: Path):
            sim_p = dst / "capture" / "simulation.jsonl"
            rows = [json.loads(ln) for ln in sim_p.read_text(encoding="utf-8").splitlines()]
            extra = dict(rows[-1], source_index=len(rows), simulation_tick=len(rows) + 1)
            rows.append(extra)
            _write_jsonl(sim_p, rows)

        code, _, _, _ = self.run_fixture_case({
            "fixture_id": "synthetic-extra-row",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1", "scope": {"kind": "diagnostic"}},
            "baseline": self.base_spec, "candidate": self.clone_base("extra-row", mutate_fn=extra_sim),
        }, "extra-row")
        self.assertEqual(code, 1)

    def test_changed_presentation_mapping_and_bad_sample_offset_fail(self):
        def mutate_mapping(dst: Path):
            p = dst / "capture" / "presentation.jsonl"
            rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines()]
            rows[0]["mini_ko_split"] = True
            _write_jsonl(p, rows)

        code, _, _, _ = self.run_fixture_case({
            "fixture_id": "synthetic-bad-mapping",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1", "scope": {"kind": "diagnostic"}},
            "baseline": self.base_spec, "candidate": self.clone_base("bad-map", mutate_fn=mutate_mapping),
        }, "bad-map")
        self.assertEqual(code, 1)

        def mutate_offset(dst: Path):
            p = dst / "capture" / "presentation.jsonl"
            rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines()]
            for row in rows:
                if row["kind"] == "audio_event":
                    row["audio_sample_frame_offset"] = 123
            _write_jsonl(p, rows)

        code, _, _, _ = self.run_fixture_case({
            "fixture_id": "synthetic-bad-offset",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1", "scope": {"kind": "diagnostic"}},
            "baseline": self.base_spec, "candidate": self.clone_base("bad-offset", mutate_fn=mutate_offset),
        }, "bad-offset")
        self.assertEqual(code, 1)

    def test_wrong_seed_config_and_aspect_are_incomparable(self):
        wrong_seed = _build_synthetic_capture(self.tmp / "wrong-seed", seed=99999)
        code, _, m, _ = self.run_fixture_case({
            "fixture_id": "synthetic-wrong-seed",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1", "scope": {"kind": "diagnostic"}},
            "baseline": self.base_spec, "candidate": wrong_seed,
        }, "wrong-seed")
        self.assertEqual(code, 3)
        self.assertEqual(m["statuses"]["input_comparability"], "INCOMPARABLE")

        wrong_aspect = _build_synthetic_capture(self.tmp / "wrong-aspect", width=1920, height=1080, aspect="Widescreen16x9")
        code, _, m, _ = self.run_fixture_case({
            "fixture_id": "synthetic-wrong-aspect",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1", "scope": {"kind": "diagnostic"}},
            "baseline": self.base_spec, "candidate": wrong_aspect,
        }, "wrong-aspect")
        self.assertEqual(code, 3)
        self.assertEqual(m["statuses"]["input_comparability"], "INCOMPARABLE")

        wrong_weapon = _build_synthetic_capture(self.tmp / "wrong-cfg", weapon_id="demon_katana")
        code, _, m, _ = self.run_fixture_case({
            "fixture_id": "synthetic-wrong-cfg",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1", "scope": {"kind": "diagnostic"}},
            "baseline": self.base_spec, "candidate": wrong_weapon,
        }, "wrong-cfg")
        self.assertEqual(code, 3)
        self.assertEqual(m["statuses"]["input_comparability"], "INCOMPARABLE")

    def test_ineligible_build_profile_marks_byte_exact_incomparable_while_state_passes(self):
        debug_cand = self.clone_base("debug-build", build_profile="debug")
        code, _, m, checks = self.run_fixture_case({
            "fixture_id": "synthetic-debug-vs-release",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1", "scope": {"kind": "vfx-only"}},
            "baseline": self.base_spec, "candidate": debug_cand,
        }, "debug-vs-release")
        self.assertEqual(code, 3)
        self.assertEqual(m["statuses"]["engineering_invariants"], "PASS")
        by_id = {r["id"]: r for r in checks}
        self.assertEqual(by_id["protected_pcm"]["status"], "INCOMPARABLE")

    def test_vfx_only_and_sfx_only_scope_gates_and_protected_mask(self):
        # 1. VFX-only with authorized pixel change and unchanged PCM -> PASS (exit 0)
        vfx_ok = _build_synthetic_capture(
            self.tmp / "vfx-ok", pixel_rgba=(90, 120, 150, 255), pcm_amp=4000, executable_sha="b" * 64,
        )
        code, out, m, _ = self.run_fixture_case({
            "fixture_id": "synthetic-vfx-ok",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1", "scope": {"kind": "vfx-only"}},
            "baseline": self.base_spec, "candidate": vfx_ok,
        }, "vfx-ok")
        self.assertEqual(code, 0)
        self.assertEqual(m["statuses"]["authorized_change_scope"], "PASS")
        visual = json.loads((out / "visual-comparison.json").read_bytes())
        self.assertGreater(visual["raw_coverage"]["frames"][0]["changed_pixels"], 0)
        self.assertGreater(visual["raw_coverage"]["frames"][0]["mae_rgba"], 0.0)

        # 2. VFX-only with unauthorized PCM change -> FAIL (exit 1)
        vfx_bad_pcm = _build_synthetic_capture(
            self.tmp / "vfx-bad-pcm", pixel_rgba=(90, 120, 150, 255), pcm_amp=7000, executable_sha="b" * 64,
        )
        code, _, m, checks = self.run_fixture_case({
            "fixture_id": "synthetic-vfx-bad-pcm",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1", "scope": {"kind": "vfx-only"}},
            "baseline": self.base_spec, "candidate": vfx_bad_pcm,
        }, "vfx-bad-pcm")
        self.assertEqual(code, 1)
        self.assertEqual(m["statuses"]["authorized_change_scope"], "FAIL")
        self.assertEqual({r["id"]: r["status"] for r in checks}["protected_pcm"], "FAIL")

        # 3. SFX-only with authorized PCM change and unchanged pixels -> PASS (exit 0)
        sfx_ok = _build_synthetic_capture(
            self.tmp / "sfx-ok", pixel_rgba=(40, 50, 60, 255), pcm_amp=7000, executable_sha="c" * 64,
        )
        code, _, m, _ = self.run_fixture_case({
            "fixture_id": "synthetic-sfx-ok",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1", "scope": {"kind": "sfx-only"}},
            "baseline": self.base_spec, "candidate": sfx_ok,
        }, "sfx-ok")
        self.assertEqual(code, 0)
        self.assertEqual(m["statuses"]["authorized_change_scope"], "PASS")

        # 4. SFX-only with unauthorized pixel change -> FAIL (exit 1)
        code, _, m, checks = self.run_fixture_case({
            "fixture_id": "synthetic-sfx-bad-px",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1", "scope": {"kind": "sfx-only"}},
            "baseline": self.base_spec, "candidate": vfx_ok,
        }, "sfx-bad-px")
        self.assertEqual(code, 1)
        self.assertEqual(m["statuses"]["authorized_change_scope"], "FAIL")
        by_id = {r["id"]: r["status"] for r in checks}
        self.assertEqual(by_id["protected_raw_rgba"], "FAIL")
        self.assertEqual(by_id["protected_decoded_video"], "FAIL")

        # 5. Verified protected-region mask detects protected pixel change under VFX-only scope
        from PIL import Image
        mask_path = self.tmp / "hud-mask.png"
        mask_img = Image.new("L", (1080, 1920), 0)
        for y in range(20):
            for x in range(20):
                mask_img.putpixel((x, y), 255)
        mask_img.save(mask_path)
        code, out, _, checks = self.run_fixture_case({
            "fixture_id": "synthetic-protected-mask",
            "policy": {
                "acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1",
                "scope": {"kind": "vfx-only"},
                "protected_region_masks": [{
                    "path": str(mask_path), "sha256": sha256_file(mask_path),
                    "source": "synthetic-hud-box", "width": 1080, "height": 1920, "frames": [0],
                }],
            },
            "baseline": self.base_spec, "candidate": vfx_ok,
        }, "protected-mask")
        self.assertEqual(code, 1)
        self.assertEqual({r["id"]: r["status"] for r in checks}["protected_regions"], "FAIL")

    def test_corrupted_artifact_and_missing_required_evidence(self):
        # Corrupted RGBA without updating inventory -> integrity FAIL (exit 2)
        def corrupt_raw(dst: Path):
            raw = dst / "capture" / "frames" / "00000000.rgba"
            raw.write_bytes(b"\x00" * raw.stat().st_size)

        corrupt_cand = self.clone_base("corrupt-raw", mutate_fn=corrupt_raw, regen_inventory=False)
        code, _, m, _ = self.run_fixture_case({
            "fixture_id": "synthetic-corrupt",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1", "scope": {"kind": "diagnostic"}},
            "baseline": self.base_spec, "candidate": corrupt_cand,
        }, "corrupt")
        self.assertEqual(code, 2)
        self.assertEqual(m["package_status"], "FAILED")
        self.assertEqual(m["statuses"]["artifact_integrity"], "FAIL")

        # Weapon acceptance profile without require_tick0 evidence / repeatability / control -> exit 3
        code, _, m, checks = self.run_fixture_case({
            "fixture_id": "synthetic-missing-req",
            "policy": {
                "acceptance_profile": "weapon",
                "initial_state_policy": "require_tick0",
                "scope": {"kind": "vfx-only", "weapon_id": "executioner_axe"},
            },
            "baseline": self.base_spec, "candidate": self.clone_base("weapon-cand"),
        }, "missing-req")
        self.assertEqual(code, 3)
        by_id = {r["id"]: r for r in checks}
        self.assertEqual(by_id["initial_pre_step"]["status"], "NOT_EVALUATED")
        self.assertTrue(by_id["initial_pre_step"]["required"])
        self.assertEqual(by_id["repeatability"]["status"], "NOT_EVALUATED")
        self.assertEqual(by_id["unaffected_control"]["status"], "NOT_EVALUATED")

    def test_path_relocation_with_verified_external_asset_identity(self):
        bgm_a = self.tmp / "dir_a" / "theme.wav"
        bgm_b = self.tmp / "dir_b" / "theme_relocated.wav"
        _make_pcm16_wav(bgm_a, 800, channels=2, amp=1000)
        bgm_b.parent.mkdir(parents=True, exist_ok=True)
        bgm_b.write_bytes(bgm_a.read_bytes())
        bgm_sha = sha256_file(bgm_a)

        side_a = _build_synthetic_capture(self.tmp / "reloc-a", bgm_path=str(bgm_a))
        side_b = _build_synthetic_capture(self.tmp / "reloc-b", bgm_path=str(bgm_b))
        side_a["external_assets"] = {str(bgm_a): {"path": str(bgm_a), "sha256": bgm_sha}}
        side_b["external_assets"] = {str(bgm_b): {"path": str(bgm_b), "sha256": bgm_sha}}
        code, _, m, checks = self.run_fixture_case({
            "fixture_id": "synthetic-reloc",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1", "scope": {"kind": "diagnostic"}},
            "baseline": side_a, "candidate": side_b,
        }, "reloc-pass")
        self.assertEqual(code, 0)
        self.assertEqual(m["statuses"]["input_comparability"], "PASS")
        by_id = {r["id"]: r for r in checks}
        self.assertEqual(by_id["configuration_fingerprint"]["status"], "PASS")

        # Without external_assets -> Unavailable (exit 3)
        side_a_missing = {k: v for k, v in side_a.items() if k != "external_assets"}
        code, _, m, _ = self.run_fixture_case({
            "fixture_id": "synthetic-reloc-missing",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1", "scope": {"kind": "diagnostic"}},
            "baseline": side_a_missing, "candidate": side_b,
        }, "reloc-missing")
        self.assertEqual(code, 3)
        self.assertEqual(m["package_status"], "PARTIAL")

    def test_repeatability_and_capture_observer_on_off_workflows(self):
        run_a = _build_synthetic_capture(
            self.tmp / "rep-a", invocation_id="inv-a",
            started_at="2026-12-25T11:00:00Z", finished_at="2026-12-25T11:00:05Z",
        )
        run_b = _build_synthetic_capture(
            self.tmp / "rep-b", invocation_id="inv-b",
            started_at="2026-12-25T11:01:00Z", finished_at="2026-12-25T11:01:05Z",
        )
        desc = self.tmp / "repeat-pass.json"
        out = self.tmp / "repeat-pass-out"
        _write_json(desc, {
            "fixture_id": "synthetic-repeat", "mode": "repeat",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1"},
            "run_a": run_a, "run_b": run_b,
        })
        with contextlib.redirect_stdout(io.StringIO()):
            code = main(["repeatability", "--case", str(desc), "--out-dir", str(out)])
            vcode = main(["verify", "--report-dir", str(out)])
        self.assertEqual((code, vcode), (0, 0))
        m = json.loads((out / "comparison-manifest.json").read_bytes())
        self.assertIn("unauthenticated", m["execution_evidence_note"])

        # Reused single execution must FAIL repeatability
        desc_reuse = self.tmp / "repeat-reuse.json"
        out_reuse = self.tmp / "repeat-reuse-out"
        _write_json(desc_reuse, {
            "fixture_id": "synthetic-repeat-reuse", "mode": "repeat",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1"},
            "run_a": run_a, "run_b": run_a,
        })
        with contextlib.redirect_stdout(io.StringIO()):
            code = main(["repeatability", "--case", str(desc_reuse), "--out-dir", str(out_reuse)])
        self.assertEqual(code, 1)

        # Capture observer ON vs OFF (OFF legitimately lacks capture manifest/timelines/PCM)
        obs_off_root = self.tmp / "obs-off"
        obs_off_root.mkdir()
        off_video = obs_off_root / "production.mp4"
        off_video.write_bytes((Path(run_a["root"]) / "production.mp4").read_bytes())
        on_manifest = json.loads((Path(run_a["root"]) / "capture" / "manifest.json").read_bytes())
        summary_doc = {
            "width": 1080, "height": 1920, "output_frames": 3,
            "final_state_hash": on_manifest["result"]["final_state_hash"],
            "audio_enabled": True, "audio_routing": "direct_aac",
        }
        on_summary = Path(run_a["root"]) / "observer-summary.json"
        off_summary = obs_off_root / "observer-summary.json"
        _write_json(on_summary, summary_doc)
        _write_json(off_summary, summary_doc)
        _regenerate_inventory(Path(run_a["root"]))
        on_inv = json.loads(Path(run_a["invocation"]).read_bytes())
        on_inv["outputs"]["summary"] = {"path": str(on_summary), "sha256": sha256_file(on_summary)}
        on_inv_path = self.tmp / "obs-on-inv.json"
        _write_json(on_inv_path, on_inv)
        off_inv_path = self.tmp / "obs-off-inv.json"
        _write_json(off_inv_path, {
            "invocation_id": "inv-off", "started_at": "2026-12-25T11:02:00Z", "finished_at": "2026-12-25T11:02:05Z",
            "executable_sha256": "a" * 64, "observer_enabled": False,
            "command_configuration": {"seed": 48209, "aspect": "Vertical9x16", "frames": 3},
            "argv": ["sim-cli", "render", "--seed", "48209", "--out", str(off_video)],
            "outputs": {
                "video": {"path": str(off_video), "sha256": sha256_file(off_video)},
                "summary": {"path": str(off_summary), "sha256": sha256_file(off_summary)},
            },
        })
        desc_obs = self.tmp / "obs-pair.json"
        out_obs = self.tmp / "obs-pair-out"
        _write_json(desc_obs, {
            "fixture_id": "synthetic-capture-observer", "mode": "capture-observer",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1"},
            "run_a": {
                "root": run_a["root"], "video": "production.mp4", "summary": "observer-summary.json",
                "provenance": run_a["provenance"], "invocation": str(on_inv_path),
            },
            "run_b": {
                "root": str(obs_off_root), "video": "production.mp4", "summary": "observer-summary.json",
                "provenance": run_a["provenance"], "invocation": str(off_inv_path),
            },
        })
        with contextlib.redirect_stdout(io.StringIO()):
            code = main(["repeatability", "--case", str(desc_obs), "--out-dir", str(out_obs)])
            vcode = main(["verify", "--report-dir", str(out_obs)])
        self.assertEqual((code, vcode), (0, 0))
        checks = json.loads((out_obs / "engineering-gates.json").read_bytes())["checks"]
        by_id = {r["id"]: r for r in checks}
        self.assertEqual(by_id["observer_decoded_media"]["status"], "PASS")
        self.assertEqual(by_id["capture_only_observations"]["status"], "NOT_EVALUATED")
        self.assertFalse(by_id["capture_only_observations"]["required"])

    def test_human_review_pack_separates_keys_and_preserves_original_pcm(self):
        cand = _build_synthetic_capture(
            self.tmp / "rev-cand", pixel_rgba=(70, 80, 90, 255), pcm_amp=6000, executable_sha="d" * 64,
        )
        code, out, m, _ = self.run_fixture_case({
            "fixture_id": "synthetic-review",
            "policy": {
                "acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1",
                "scope": {"kind": "vfx-only"},
                "review": {"seed": 42, "reviewer_ids": ["rev-alpha", "rev-beta"]},
            },
            "baseline": self.base_spec, "candidate": cand,
        }, "review-pack")
        self.assertEqual(code, 1)  # PCM mutated under vfx-only, review pack still published cleanly
        self.assertEqual(m["statuses"]["human_artistic_review"], "NOT_EVALUATED")
        self.assertEqual(verify_package(out)[1], 0)
        review_index = (out / "review" / "index.json").read_text(encoding="utf-8")
        self.assertNotIn("baseline", review_index.lower())
        self.assertNotIn("candidate", review_index.lower())
        self.assertNotIn("executioner_axe", review_index.lower())
        answer_key = json.loads((out / "private" / "answer-key.json").read_bytes())
        self.assertTrue(answer_key["review_pending"])
        self.assertEqual(answer_key["audio_gain"]["status"], "PASS")
        self.assertEqual(len(answer_key["assignments"]), 2)
        template_md = (out / "review" / "human-review-template.md").read_text(encoding="utf-8")
        self.assertIn("Weapon identity", template_md)
        self.assertIn("Mobile-speaker clarity", template_md)
        template_csv = (out / "review" / "human-review-template.csv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(template_csv), 19)  # header + 18 rubric dimensions

    def test_path_safety_rejects_traversal_ads_device_and_junctions(self):
        import os
        import subprocess
        from scripts.av_lab.comparison_inputs import local_path, safe_path

        for bad in ("../escape.json", "foo:ads.txt", "NUL", "CON.json", r"\\server\share\x"):
            with self.assertRaises(InvalidInput):
                safe_path(self.tmp, bad)
            with self.assertRaises(InvalidInput):
                local_path(bad, self.tmp)

        # Protected corpus overlap rejection
        buf = io.StringIO()
        desc = self.tmp / "prot.json"
        _write_json(desc, {
            "fixture_id": "synthetic-prot", "self_comparison": True,
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1"},
            "baseline": self.base_spec,
        })
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            code = main(["fixture", "--case", str(desc), "--out-dir", "out/av-lab/baseline/forbidden-write"])
        self.assertEqual(code, 2)

        # Windows directory junction rejection
        if os.name == "nt":
            target_dir = self.tmp / "real_target"
            target_dir.mkdir()
            (target_dir / "file.json").write_text("{}", encoding="utf-8")
            junc = self.tmp / "junc_escape"
            res = subprocess.run(["cmd", "/c", "mklink", "/J", str(junc), str(target_dir)],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if res.returncode == 0:
                with self.assertRaises(InvalidInput):
                    safe_path(self.tmp, "junc_escape/file.json")
                with self.assertRaises(InvalidInput):
                    local_path(str(junc / "file.json"), self.tmp)

    def test_decode_timeout_and_quota_exhaustion_yield_partial_exit_3(self):
        from scripts.av_lab.comparison_media import _run_bounded
        from scripts.av_lab.comparison_inputs import Unavailable
        import sys

        with self.assertRaises(Unavailable):
            _run_bounded([sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.2)

        # Quota exhaustion during fixture run using noisy RGBA PNG (> 1 MiB) preserves manifest reserve -> PARTIAL (exit 3)
        import numpy as np
        rng = np.random.default_rng(7)
        noisy_root = self.tmp / "noisy-quota"
        noisy_spec = _build_synthetic_capture(noisy_root, frames=3)
        # Replace frame 0 raw RGBA with high-entropy noise so native comparison-sheet PNG exceeds 1 MiB
        noisy_rgba = rng.integers(0, 256, size=(1080 * 1920 * 4,), dtype=np.uint8).tobytes()
        noisy_path = noisy_root / "capture" / "frames" / "00000000.rgba"
        noisy_path.write_bytes(noisy_rgba)
        mpath = noisy_root / "capture" / "manifest.json"
        mdoc = json.loads(mpath.read_bytes())
        mdoc["frames"][0]["sha256"] = sha256_file(noisy_path)
        _write_json(mpath, mdoc)
        _regenerate_inventory(noisy_root)

        desc = self.tmp / "quota.json"
        out = self.tmp / "quota-out"
        _write_json(desc, {
            "fixture_id": "synthetic-quota", "self_comparison": True,
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1", "render_visuals": True},
            "baseline": noisy_spec,
        })
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = main(["fixture", "--case", str(desc), "--out-dir", str(out), "--output-bytes", str(2 * 1024 * 1024)])
        self.assertEqual(code, 3)
        self.assertEqual(json.loads((out / "comparison-manifest.json").read_bytes())["package_status"], "PARTIAL")
        self.assertEqual(verify_package(out)[1], 3)

    def test_copied_directory_rejected_for_repeatability_and_shared_scope_needs_review(self):
        import shutil

        # Copied directory with changed invocation_id & timestamp still FAILS because original bound output path differs
        copied_root = self.tmp / "copied-run"
        shutil.copytree(Path(self.base_spec["root"]), copied_root)
        copied_inv = json.loads(Path(self.base_spec["invocation"]).read_bytes())
        copied_inv["invocation_id"] = "synthetic-copied-id"
        copied_inv["started_at"] = "2026-12-25T12:00:00Z"
        copied_inv["finished_at"] = "2026-12-25T12:00:05Z"
        copied_inv_path = self.tmp / "copied-inv.json"
        _write_json(copied_inv_path, copied_inv)
        desc_copy = self.tmp / "repeat-copy.json"
        out_copy = self.tmp / "repeat-copy-out"
        _write_json(desc_copy, {
            "fixture_id": "synthetic-repeat-copy", "mode": "repeat",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1"},
            "run_a": self.base_spec,
            "run_b": {"root": str(copied_root), "provenance": self.base_spec["provenance"], "invocation": str(copied_inv_path)},
        })
        # 1. Raw copied directory without relocation is already rejected at source_graph integrity (exit 2)
        with contextlib.redirect_stdout(io.StringIO()):
            code_raw_copy = main(["repeatability", "--case", str(desc_copy), "--out-dir", str(out_copy)])
        self.assertEqual(code_raw_copy, 2)

        # 2. Even with explicit relocation in load_side, invocation_independence STILL rejects copied output (exit 1)
        out_copy_reloc = self.tmp / "repeat-copy-reloc-out"
        desc_copy_reloc = self.tmp / "repeat-copy-reloc.json"
        _write_json(desc_copy_reloc, {
            "fixture_id": "synthetic-repeat-copy-reloc", "mode": "repeat",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1"},
            "run_a": self.base_spec,
            "run_b": {
                "root": str(copied_root),
                "relocations": {self.base_spec["root"]: str(copied_root)},
                "provenance": self.base_spec["provenance"],
                "invocation": str(copied_inv_path),
            },
        })
        with contextlib.redirect_stdout(io.StringIO()):
            code = main(["repeatability", "--case", str(desc_copy_reloc), "--out-dir", str(out_copy_reloc)])
        self.assertEqual(code, 1)
        checks = json.loads((out_copy_reloc / "engineering-gates.json").read_bytes())["checks"]
        self.assertEqual({r["id"]: r["status"] for r in checks}["invocation_independence"], "FAIL")

        # Shared scope requires separate approval -> NEEDS_REVIEW (exit 3), approval_reference_authenticated=False
        code, _, m, checks = self.run_fixture_case({
            "fixture_id": "synthetic-shared-scope", "self_comparison": True,
            "policy": {
                "acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1",
                "scope": {"kind": "shared", "approval_ref": "UNAUTHENTICATED-OP-REF-1"},
            },
            "baseline": self.base_spec,
        }, "shared-scope")
        self.assertEqual(code, 3)
        self.assertEqual(m["statuses"]["authorized_change_scope"], "NEEDS_REVIEW")
        scope_row = next(r for r in checks if r["id"] == "scope_declaration")
        self.assertFalse(scope_row["approval_reference_authenticated"])

        # Wrong PCM sample count (!= 800 * N) fails loader/contract
        def bad_pcm_len(dst: Path):
            wav_p = dst / "capture" / "audio" / "mastered_sfx_pcm.wav"
            info = _make_pcm16_wav(wav_p, 800 * 2, channels=2, amp=4000)
            mp = dst / "capture" / "manifest.json"
            md = json.loads(mp.read_bytes())
            md["audio"].update(info)
            md["audio"]["path"] = "audio/mastered_sfx_pcm.wav"
            _write_json(mp, md)

        code, _, m, _ = self.run_fixture_case({
            "fixture_id": "synthetic-bad-pcm-count",
            "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1", "scope": {"kind": "diagnostic"}},
            "baseline": self.base_spec, "candidate": self.clone_base("bad-pcm-len", mutate_fn=bad_pcm_len),
        }, "bad-pcm-len")
        self.assertEqual(code, 2)
        self.assertEqual(m["statuses"]["artifact_integrity"], "FAIL")

    def test_batch_precedence_retains_every_case_result(self):
        # Mix exit 0 (identical), exit 1 (mutated hash), exit 3 (wrong seed), exit 2 (corrupt)
        def mut_hash(dst: Path):
            p = dst / "capture" / "simulation.jsonl"
            rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines()]
            rows[0]["state_hash_sha256"] = "e" * 64
            _write_jsonl(p, rows)

        def corrupt(dst: Path):
            (dst / "capture" / "frames" / "00000000.rgba").write_bytes(b"\x01" * (1080 * 1920 * 4))

        batch_doc = {
            "cases": [
                {
                    "fixture_id": "case-pass", "self_comparison": True,
                    "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1"},
                    "baseline": self.base_spec,
                },
                {
                    "fixture_id": "case-reg",
                    "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1"},
                    "baseline": self.base_spec, "candidate": self.clone_base("b-reg", mutate_fn=mut_hash),
                },
                {
                    "fixture_id": "case-incomp",
                    "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1"},
                    "baseline": self.base_spec,
                    "candidate": _build_synthetic_capture(self.tmp / "b-seed", seed=12345),
                },
                {
                    "fixture_id": "case-corrupt",
                    "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1"},
                    "baseline": self.base_spec,
                    "candidate": self.clone_base("b-corrupt", mutate_fn=corrupt, regen_inventory=False),
                },
            ]
        }
        batch_file = self.tmp / "batch.json"
        batch_out = self.tmp / "batch-out"
        _write_json(batch_file, batch_doc)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = main(["batch", "--cases", str(batch_file), "--out-dir", str(batch_out)])
        self.assertEqual(code, 2)
        m = json.loads((batch_out / "comparison-manifest.json").read_bytes())
        self.assertEqual(m["requested_cases"], 4)
        self.assertEqual([c["exit_code"] for c in m["cases"]], [0, 1, 3, 2])
        self.assertEqual(m["package_status"], "PARTIAL")
        self.assertEqual(verify_package(batch_out)[1], 3)


class AudioMetricsAndObserverUnitTests(unittest.TestCase):
    """Focused unit tests for W6 power ratio, zero/DC cases, cooldown/fallback, and audio boundaries."""

    def _band_doc(self, p_60_250, p_500_2000, p_2000_4000, *, status="valid", res_limited=False, dc_power=0.0):
        return {
            "spectral": {
                "parseval": {"bins_counted": 1025, "total_rfft_bins": 1025},
                "dc_energy": {"mean_square_power": dc_power, "bin_count": 1},
                "bands": [
                    {"id": "bass_60_250hz", "effective_low_hz": 60, "effective_high_hz": 250,
                     "status": status, "resolution_limited": res_limited, "bin_count": 10, "mean_square_power": p_60_250},
                    {"id": "mid_500_2000hz", "effective_low_hz": 500, "effective_high_hz": 2000,
                     "status": status, "resolution_limited": res_limited, "bin_count": 40, "mean_square_power": p_500_2000},
                    {"id": "upper_mid_2000_4000hz", "effective_low_hz": 2000, "effective_high_hz": 4000,
                     "status": status, "resolution_limited": res_limited, "bin_count": 50, "mean_square_power": p_2000_4000},
                ],
            }
        }

    def test_w6_power_ratio_linear_parseval_zero_dc_and_canonical_baseline(self):
        from scripts.av_lab.comparison_media import w6_power_ratio

        # Valid linear power aggregation (NOT sum of dB!)
        valid = w6_power_ratio(self._band_doc(0.08, 0.004, 0.004))
        self.assertIsNone(valid["reason"])
        self.assertAlmostEqual(valid["value_db"], 10.0, places=9)

        # Zero numerator, zero denominator, both zero (even with huge DC energy!)
        self.assertEqual(w6_power_ratio(self._band_doc(0.0, 0.01, 0.01))["reason"], "zero_numerator")
        self.assertIsNone(w6_power_ratio(self._band_doc(0.0, 0.01, 0.01))["value_db"])
        self.assertEqual(w6_power_ratio(self._band_doc(0.01, 0.0, 0.0))["reason"], "zero_denominator")
        self.assertEqual(w6_power_ratio(self._band_doc(0.0, 0.0, 0.0, dc_power=1.0))["reason"], "both_zero")

        # Resolution-limited / invalid band -> null with reason
        res_lim = w6_power_ratio(self._band_doc(0.08, 0.004, 0.004, res_limited=True))
        self.assertIsNone(res_lim["value_db"])
        self.assertIn("invalid_or_unavailable_band", res_lim["reason"])

        # Canonical M7.0D W6 pre-master baseline near +11.69 dB
        canonical = Path("out/audio-analysis-demo/m7.0d-final-20261225T060330Z/items/16-raid-simul-6x-sync/targets/stem_pre_master_mix/metrics.json")
        if canonical.is_file():
            doc = json.loads(canonical.read_bytes())
            ratio = w6_power_ratio(doc)
            self.assertIsNone(ratio["reason"])
            self.assertAlmostEqual(ratio["value_db"], 11.691, places=2)

    def test_cooldown_and_fallback_outcome_mutations_are_detected(self):
        from scripts.av_lab.comparison_gates import _observation_checks

        base_manifest = {
            "mode": "runner-context",
            "selection": {"runner_id": "axe", "weapon_id": "executioner_axe", "activation_ordinal": 1},
            "window": {
                "first_global_frame": 0, "last_global_frame": 1,
                "start_sample_frame": 0, "end_sample_frame": 1600,
                "sample_rate": 48000, "samples_per_frame": 800, "local_frame_count": 2,
            },
            "effective_settings": {"include_eliminations": True, "include_movement_sfx": False},
        }
        ev_a = [{
            "source_index": 0, "original_event_ordinal": 0, "mixer_batch_ordinal": 0,
            "ordinal_in_batch": 0, "batch_kind": "all", "output_frame": 0,
            "audio_sample_frame_offset": 0, "outcome": {"status": "emitted", "emitted_voice_count": 1},
        }]
        ev_b = [{
            "source_index": 0, "original_event_ordinal": 0, "mixer_batch_ordinal": 0,
            "ordinal_in_batch": 0, "batch_kind": "all", "output_frame": 0,
            "audio_sample_frame_offset": 0,
            "outcome": {"status": "cooldown_suppressed", "emitted_voice_count": 0, "cooldown_samples": 1440},
        }]
        v_a = [{
            "voice_ordinal": 0, "source_index": 0, "original_event_ordinal": 0,
            "mixer_batch_ordinal": 0, "ordinal_in_batch": 0, "batch_kind": "all",
            "output_frame": 0, "start_sample": 0, "end_sample": 800, "duration_samples": 800,
            "pre_window_tail_overlap": False, "origin": "event", "bus": "sfx",
            "hitstop_tier": "None", "sfx_kind": "HitHeavy",
        }]
        v_fallback = [
            *v_a,
            {
                "voice_ordinal": 1, "source_index": 1, "original_event_ordinal": None,
                "mixer_batch_ordinal": 1, "ordinal_in_batch": None, "batch_kind": "elimination",
                "output_frame": 1, "start_sample": 800, "end_sample": 1600, "duration_samples": 800,
                "pre_window_tail_overlap": False, "origin": "fallback_ko_punch", "bus": "sfx",
                "hitstop_tier": "MiniKo", "sfx_kind": "ImpactPunch",
            },
        ]
        side_base = {
            "manifest": {"export_settings": {"procedural_sfx_enabled": True}, "effective_export_settings": {"procedural_sfx_enabled": True}},
            "config": {"contestants": [{"id": "axe", "weapon": {"id": "executioner_axe"}}]},
            "simulation": [{"ultimate_mode": "signature"}, {"ultimate_mode": "signature"}],
            "events": [{"source_index": 0, "original_event_ordinal": 0, "event": {"kind": "impact", "runner_id": "axe"}}],
        }
        mapping_emitted = {"count": 2, "scheduled": [{
            "kind": "audio_event", "source_index": 0, "original_event_ordinal": 0,
            "mixer_batch_ordinal": 0, "ordinal_in_batch": 0, "batch_kind": "all",
            "output_frame": 0, "audio_sample_frame_offset": 0, "emitted_voice_count": 1,
        }]}
        mapping_supp = {"count": 2, "scheduled": [{**mapping_emitted["scheduled"][0], "emitted_voice_count": 0}]}

        # 1. Cooldown outcome changed -> FAIL
        a = {**side_base, "sfx": {"p": {"manifest": base_manifest, "audio_events": ev_a, "voices": v_a}}}
        b = {**side_base, "sfx": {"p": {"manifest": base_manifest, "audio_events": ev_b, "voices": []}}}
        rows = _observation_checks(a, b, [mapping_emitted, mapping_supp],
                                   {"acceptance_profile": "diagnostic", "scope": {"kind": "sfx-only"}})
        by_id = {r["id"]: r for r in rows}
        self.assertEqual(by_id["sfx_events:p"]["status"], "FAIL")

        # 2. Fallback KO punch added unexpectedly -> FAIL
        b_fb = {**side_base, "sfx": {"p": {"manifest": base_manifest, "audio_events": ev_a, "voices": v_fallback}}}
        rows_fb = _observation_checks(a, b_fb, [mapping_emitted, mapping_emitted],
                                      {"acceptance_profile": "diagnostic", "scope": {"kind": "sfx-only"}})
        by_id_fb = {r["id"]: r for r in rows_fb}
        self.assertEqual(by_id_fb["sfx_voices:p"]["status"], "FAIL")

    def test_audio_boundary_mismatch_duration_change_and_component_semantics(self):
        from scripts.av_lab.comparison_media import _compare_target, _components

        def target_doc(boundary, frames, duration_ms, attack_ms, rms_dbfs, analyzer_ver="1.0.0"):
            return {
                "doc": {
                    "audio_analysis_schema_version": 1,
                    "analyzer": {"name": "kurok2d-audio-analyzer", "version": analyzer_ver},
                    "analysis_settings": {"ebur128_dualmono": False},
                    "integrity": {"sample_rate_hz": 48000, "channels": 1, "sample_format": "pcm_f32le",
                                  "sample_frames": frames, "duration_ms": duration_ms},
                    "source": {"measurement_category": "diagnostic_pre_master",
                               "provenance": {"observation_boundary": boundary}},
                    "amplitude": {"aggregate": {"rms_dbfs": rms_dbfs}},
                    "temporal": {"peak_envelope": {"attack_10_90_ms": attack_ms}},
                    "metric_validity": {
                        "duration_ms": {"status": "valid", "reason": None},
                        "attack_10_90_ms": {"status": "valid", "reason": None},
                        "rms_dbfs": {"status": "valid", "reason": None},
                    },
                    "spectral": {"bands": []},
                }
            }

        # 1. Authorized recipe (boundary 2) with changed duration: native_full compares duration/attack; identical_window nulls RMS
        t_a = target_doc(2, 16320, 340.0, 106.0, -14.0)
        t_b = target_doc(2, 9600, 200.0, 12.0, -12.0)
        res = _compare_target(t_a, t_b, True, False, None, None)
        self.assertEqual(res["status"], "PASS")
        self.assertFalse(res["identical_window"])
        self.assertEqual(res["metrics"]["duration_ms"]["scope"], "native_full")
        self.assertAlmostEqual(res["metrics"]["duration_ms"]["delta"], -140.0)
        self.assertEqual(res["metrics"]["attack_10_90_ms"]["scope"], "native_full")
        self.assertAlmostEqual(res["metrics"]["attack_10_90_ms"]["delta"], -94.0)
        self.assertEqual(res["metrics"]["rms_dbfs"]["scope"], "identical_window")
        self.assertIsNone(res["metrics"]["rms_dbfs"]["delta"])
        self.assertEqual(res["metrics"]["rms_dbfs"]["reason"], "window_length_differs")

        # 2. Boundary mismatch (boundary 3 vs boundary 5) -> INCOMPARABLE, all deltas null
        bad_b = _compare_target(target_doc(3, 8000, 166.7, 10.0, -14.0),
                                target_doc(5, 8000, 166.7, 10.0, -14.0), True, False, None, None)
        self.assertEqual(bad_b["status"], "INCOMPARABLE")
        self.assertIsNone(bad_b["metrics"]["rms_dbfs"]["delta"])

        # 3. Complete vs incomplete component energy and >1e-6 tolerance rejection
        comp = _components({
            "manifest": {
                "component_energy_groups": [
                    {
                        "parent_label": "complete_ok", "all_components_present": True,
                        "component_energy_coverage": "complete", "omitted_components": [],
                        "parent_energy": 100.0, "sum_component_energy": 95.0,
                        "energy_sum_to_parent_ratio": 0.95, "interference_validity": "valid",
                        "cross_term_energy": 5.0, "linear_sum_max_abs_err": 1e-7,
                    },
                    {
                        "parent_label": "partial_missing", "all_components_present": False,
                        "component_energy_coverage": "partial", "omitted_components": ["grit"],
                        "parent_energy": 100.0, "sum_component_energy": 80.0,
                        "energy_sum_to_parent_ratio": 0.80, "interference_validity": "incomplete_component_set",
                        "cross_term_energy": None, "linear_sum_max_abs_err": None,
                    },
                    {
                        "parent_label": "exceeds_tol", "all_components_present": True,
                        "component_energy_coverage": "complete", "omitted_components": [],
                        "parent_energy": 100.0, "sum_component_energy": 95.0,
                        "energy_sum_to_parent_ratio": 0.95, "interference_validity": "valid",
                        "cross_term_energy": 5.0, "linear_sum_max_abs_err": 5e-5,
                    },
                ]
            }
        })
        self.assertEqual(comp["complete_ok"]["coherent_interference_validity"], "valid")
        self.assertEqual(comp["complete_ok"]["coherent_interference_energy"], 5.0)
        self.assertEqual(comp["partial_missing"]["coherent_interference_validity"], "incomplete_component_set")
        self.assertIsNone(comp["partial_missing"]["coherent_interference_energy"])
        self.assertEqual(comp["exceeds_tol"]["coherent_interference_validity"], "invalid_reconstruction")
        self.assertIsNone(comp["exceeds_tol"]["coherent_interference_energy"])


class CodeReviewFixRegressionTests(unittest.TestCase):
    """RED-first regression tests for all Critical and Important code review findings."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_review_blinding_randomizes_single_reviewer_and_varies_across_fixtures(self):
        from scripts.av_lab.comparison_media import build_review_media

        a_spec = _build_synthetic_capture(self.tmp / "rev-a", pcm_amp=4000)
        b_spec = _build_synthetic_capture(self.tmp / "rev-b", pcm_amp=6000)
        from scripts.av_lab.comparison_inputs import load_side
        a = load_side(a_spec, self.tmp)
        b = load_side(b_spec, self.tmp)

        first_orders = set()
        clip_id_sets = set()
        published_a = {}
        for seed in range(12):
            published = {}
            res = build_review_media(
                a, b,
                {"review": {"seed": seed, "reviewer_ids": ["reviewer-1"]}},
                lambda name, data, p=published: p.__setitem__(name, data) or {"path": name, "bytes": len(data)},
                fixture_id=f"fixture-{seed % 2}",
            )
            first_orders.add(res["answer_key"]["assignments"]["reviewer-1"]["A"])
            clip_id_sets.add(tuple(sorted(res["reviewer_index"]["clips"].keys())))
            if seed == 0:
                published_a = published
                self.assertEqual(res["answer_key"]["fixture_id"], "fixture-0")
        # Across 12 seeds, single-reviewer A must be randomized (both baseline and candidate occur!)
        self.assertEqual(first_orders, {"baseline", "candidate"})
        # Different fixture_ids with the same seed must produce distinct clip IDs
        res_f0 = build_review_media(a, b, {"review": {"seed": 7, "reviewer_ids": ["r1"]}}, lambda n, d: {"path": n}, fixture_id="case-alpha")
        res_f1 = build_review_media(a, b, {"review": {"seed": 7, "reviewer_ids": ["r1"]}}, lambda n, d: {"path": n}, fixture_id="case-beta")
        self.assertNotEqual(set(res_f0["reviewer_index"]["clips"]), set(res_f1["reviewer_index"]["clips"]))
        # Original-level WAV preserves exact capture PCM16 bytes
        orig_wavs = [data for name, data in published_a.items() if name.endswith("/original-level.wav")]
        self.assertEqual(len(orig_wavs), 2)
        with wave.open(io.BytesIO(orig_wavs[0]), "rb") as w_out, wave.open(str(a["pcm"].path), "rb") as w_src:
            self.assertEqual(w_out.readframes(w_out.getnframes()), w_src.readframes(w_src.getnframes()))

    def test_acceptance_evidence_rejects_null_sha_and_propagates_regression_exit_1(self):
        from scripts.av_lab.compare import _acceptance_evidence

        # Build a sealed COMPLETE repeatability report with recorded regression exit_code=1
        rep_dir = self.tmp / "rep-fail"
        rep_dir.mkdir()
        pkg = Package(rep_dir, 2 * 1024 * 1024)
        pkg.json("engineering-gates.json", {"checks": [
            {"id": "repeat_pcm", "group": "candidate_repeatability", "status": "FAIL", "required": True},
        ]})
        pkg.seal({
            "kind": "repeatability", "fixture_id": "synthetic", "comparison_mode": "repeat",
            "package_status": "COMPLETE", "exit_code": 1,
            "sources": {
                "baseline": {
                    "effective_seed": 48209, "output": {"width": 1080, "height": 1920, "fps": 60},
                    "routing": "direct_aac", "rules": {"ultimate_mode": "signature"},
                    "weapon_ids": ["aegis_shield", "executioner_axe"], "capture_final_state_hash": "2" * 64,
                    "provenance": {"executable_sha256": "b" * 64},
                },
                "candidate": {
                    "effective_seed": 48209, "output": {"width": 1080, "height": 1920, "fps": 60},
                    "routing": "direct_aac", "rules": {"ultimate_mode": "signature"},
                    "weapon_ids": ["aegis_shield", "executioner_axe"], "capture_final_state_hash": "2" * 64,
                    "provenance": {"executable_sha256": "b" * 64},
                },
            },
            "statuses": {
                "artifact_integrity": "NOT_EVALUATED", "input_comparability": "NOT_EVALUATED",
                "engineering_invariants": "NOT_EVALUATED", "candidate_repeatability": "FAIL",
                "authorized_change_scope": "NOT_EVALUATED", "objective_artistic_targets": "NOT_EVALUATED",
                "human_artistic_review": "NOT_EVALUATED",
            },
        })
        rep_sha = sha256_file(rep_dir / "comparison-manifest.json")
        side_b = {
            "capture_manifest_sha256": "3" * 64,
            "manifest": {
                "effective_seed": 48209,
                "output": {"width": 1080, "height": 1920, "fps": 60},
                "effective_export_settings": {"audio_routing": "direct_aac"},
                "result": {"final_state_hash": "2" * 64},
            },
            "provenance": {"executable_sha256": "b" * 64},
            "config": {
                "rules": {"ultimate_mode": "signature"},
                "contestants": [
                    {"id": "executioner_axe", "weapon": {"id": "executioner_axe"}},
                    {"id": "aegis_shield", "weapon": {"id": "aegis_shield"}},
                ],
            },
            "analysis": {},
        }
        policy = {"acceptance_profile": "weapon", "scope": {"kind": "vfx-only", "weapon_id": "executioner_axe"}}

        # 1. manifest_sha256: None must raise InvalidInput (cannot bypass digest pinning!)
        with self.assertRaises(InvalidInput):
            _acceptance_evidence(
                {"fixture_id": "synthetic", "evidence_reports": {"repeatability": {"path": str(rep_dir), "manifest_sha256": None}}},
                self.tmp, side_b, side_b, policy, [],
            )

        # 2. Bound failing repeatability report (exit_code=1) must propagate FAIL (exit 1), NOT INCOMPARABLE (exit 3)!
        checks = []
        _acceptance_evidence(
            {"fixture_id": "synthetic", "evidence_reports": {"repeatability": {"path": str(rep_dir), "manifest_sha256": rep_sha}}},
            self.tmp, side_b, side_b, policy, checks,
        )
        by_id = {c["id"]: c for c in checks}
        self.assertEqual(by_id["repeatability"]["status"], "FAIL")

    def test_batch_minimum_2mib_quota_runs_and_seals_without_skipping(self):
        spec = _build_synthetic_capture(self.tmp / "minq-base")
        batch_file = self.tmp / "minq-batch.json"
        batch_out = self.tmp / "minq-out"
        _write_json(batch_file, {
            "cases": [{
                "fixture_id": "minq-case", "self_comparison": True,
                "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1"},
                "baseline": spec,
            }]
        })
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = main(["batch", "--cases", str(batch_file), "--out-dir", str(batch_out), "--output-bytes", str(2 * 1024 * 1024)])
        self.assertEqual(code, 0)
        self.assertEqual(verify_package(batch_out)[1], 0)

    def test_declared_protected_region_mask_never_silently_dropped(self):
        from scripts.av_lab.comparison_gates import scope_checks

        policy = {
            "acceptance_profile": "diagnostic",
            "scope": {"kind": "vfx-only"},
            "protected_region_masks": [{"path": "mask.png", "sha256": "a" * 64, "width": 1080, "height": 1920, "frames": [0]}],
        }
        a = {"manifest": {"export_settings": {"procedural_sfx_enabled": False}, "effective_export_settings": {"procedural_sfx_enabled": False}}}
        visual = {"protected_regions": {"status": "NOT_EVALUATED", "reason": "protected mask frames absent"}, "protected_regions_equal": None}
        rows = scope_checks(a, a, policy, visual)
        by_id = {r["id"]: r for r in rows}
        self.assertIn("protected_regions", by_id)
        self.assertEqual(by_id["protected_regions"]["status"], "NOT_EVALUATED")
        self.assertTrue(by_id["protected_regions"]["required"])

        # Diagnostic scope with explicit protected_region_masks FAIL must not be dropped either
        diag_policy = {**policy, "scope": {"kind": "diagnostic"}}
        rows_diag = scope_checks(a, a, diag_policy, {"protected_regions": {"status": "FAIL", "reason": "changed"}, "protected_regions_equal": False})
        by_id_diag = {r["id"]: r for r in rows_diag}
        self.assertIn("protected_regions", by_id_diag)
        self.assertEqual(by_id_diag["protected_regions"]["status"], "FAIL")

    def test_observer_normalizes_real_m70a4_provenance_and_requires_dsp_flag(self):
        # 1. DSP observer using real M7.0A.4 provenance.json schema ("sha256", "argv", "rustc")
        for label, enabled, minute in (("on", True, "1"), ("off", False, "2")):
            d = self.tmp / f"dsp-{label}"
            d.mkdir()
            wav = d / "voice.wav"
            _make_pcm16_wav(wav, 800, channels=1, amp=2000)
            _write_json(self.tmp / f"dsp-{label}-prov.json", {
                "sha256": "a" * 64,
                "argv": ["cargo", "build", "--locked", "--release", "-p", "sim-cli"],
                "rustc": "rustc 1.100.1\nhost: x86_64-pc-windows-msvc\n",
            })
            _write_json(self.tmp / f"dsp-{label}-inv.json", {
                "invocation_id": f"dsp-real-prov-{label}",
                "started_at": f"2026-12-25T12:0{minute}:00Z", "finished_at": f"2026-12-25T12:0{minute}:01Z",
                "executable_sha256": "a" * 64, "observer_enabled": enabled, "observer_argument": "--observe",
                "command_configuration": {"recipe": "synthetic", "channel_layout": "mono"},
                "argv": ["sim-cli", *(["--observe"] if enabled else []), "--out", str(wav)],
                "outputs": {"payload": {"path": str(wav), "sha256": sha256_file(wav)}},
            })
        desc = self.tmp / "dsp-real-prov.json"
        out = self.tmp / "dsp-real-prov-out"
        _write_json(desc, {
            "fixture_id": "synthetic-dsp-real-prov", "mode": "dsp-observer",
            "policy": {"acceptance_profile": "diagnostic"},
            "run_a": {"root": str(self.tmp / "dsp-on"), "payload": "voice.wav",
                      "provenance": str(self.tmp / "dsp-on-prov.json"), "invocation": str(self.tmp / "dsp-on-inv.json")},
            "run_b": {"root": str(self.tmp / "dsp-off"), "payload": "voice.wav",
                      "provenance": str(self.tmp / "dsp-off-prov.json"), "invocation": str(self.tmp / "dsp-off-inv.json")},
        })
        with contextlib.redirect_stdout(io.StringIO()):
            code = main(["repeatability", "--case", str(desc), "--out-dir", str(out)])
        self.assertEqual(code, 0)

        # 2. DSP observer omitting observer_argument must NOT pass!
        for label in ("on", "off"):
            inv_p = self.tmp / f"dsp-{label}-inv.json"
            inv = json.loads(inv_p.read_bytes())
            inv.pop("observer_argument", None)
            inv["argv"] = ["sim-cli", "--out", str(self.tmp / f"dsp-{label}" / "voice.wav")]
            _write_json(inv_p, inv)
        out_no_flag = self.tmp / "dsp-no-flag-out"
        with contextlib.redirect_stdout(io.StringIO()):
            code_no_flag = main(["repeatability", "--case", str(desc), "--out-dir", str(out_no_flag)])
        self.assertEqual(code_no_flag, 1)

    def test_verify_package_rejects_tampered_batch_statuses_and_counts(self):
        spec = _build_synthetic_capture(self.tmp / "vb-base")
        batch_file = self.tmp / "vb-batch.json"
        batch_out = self.tmp / "vb-out"
        _write_json(batch_file, {
            "cases": [{
                "fixture_id": "vb-case", "self_comparison": True,
                "policy": {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1"},
                "baseline": spec,
            }]
        })
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["batch", "--cases", str(batch_file), "--out-dir", str(batch_out)]), 0)
        mpath = batch_out / "comparison-manifest.json"
        doc = json.loads(mpath.read_bytes())
        doc["statuses"]["engineering_invariants"] = "FAIL"
        _write_json(mpath, doc)
        with self.assertRaises(InvalidInput):
            verify_package(batch_out)

    def test_protected_roots_cover_external_assets_relocations_and_masks(self):
        from scripts.av_lab.compare import _protected

        ext = self.tmp / "bgm.wav"
        rel = self.tmp / "relocated"
        msk = self.tmp / "mask.png"
        case = {
            "fixture_id": "p",
            "policy": {"protected_region_masks": [{"path": str(msk)}]},
            "baseline": {
                "root": str(self.tmp / "root"),
                "external_assets": {"old.wav": {"path": str(ext)}},
                "relocations": {"C:/old": str(rel)},
                "vfx": {"primary": {"root": str(self.tmp / "vfx"), "provenance": str(self.tmp / "vfx-prov.json")}},
            },
        }
        protected = {p.resolve() for p in _protected([(case, self.tmp, None)])}
        self.assertIn(ext.resolve(), protected)
        self.assertIn(rel.resolve(), protected)
        self.assertIn(msk.resolve(), protected)
        self.assertIn((self.tmp / "vfx-prov.json").resolve(), protected)

    def test_flat_descriptor_rejects_top_level_policy_weakening(self):
        from scripts.av_lab.compare import _case_shape

        flat_bad = {
            "fixture_id": "flat-weaken",
            "acceptance_profile": "weapon",
            "scope": {"kind": "vfx-only"},
            "skip_engineering": True,
            "self_comparison": True,
            "baseline": {"root": "some/path"},
        }
        with self.assertRaises(InvalidInput):
            _case_shape(flat_bad)

    def test_authorized_sfx_kind_replacement_pairs_emitted_voice_by_anchor(self):
        from scripts.av_lab.comparison_media import _compare_target

        voice_a = {"voice_ordinal": 0, "origin": "event", "sfx_kind": "UltimateTrigger",
                   "source_index": 0, "original_event_ordinal": 0, "ordinal_in_batch": 0,
                   "batch_kind": "all", "bus": "ultimate", "start_sample": 0}
        voice_b = {**voice_a, "sfx_kind": "AxeGuillotineCast"}
        sfx_a = {"voices": [voice_a]}
        sfx_b = {"voices": [voice_b]}

        def mk(sfx_kind, dur_ms, frames):
            return {"doc": {
                "audio_analysis_schema_version": 1,
                "analyzer": {"name": "kurok2d-audio-analyzer", "version": "1.0.0"},
                "analysis_settings": {"ebur128_dualmono": False},
                "integrity": {"sample_rate_hz": 48000, "channels": 1, "sample_format": "pcm_f32le",
                              "sample_frames": frames, "duration_ms": dur_ms},
                "source": {"measurement_category": "diagnostic_pre_master",
                           "provenance": {"observation_boundary": 2, "voice_ordinal": 0, "sfx_kind": sfx_kind}},
                "amplitude": {"aggregate": {"rms_dbfs": -14.0}},
                "temporal": {"peak_envelope": {"attack_10_90_ms": 15.0}},
                "metric_validity": {"duration_ms": {"status": "valid", "reason": None},
                                    "attack_10_90_ms": {"status": "valid", "reason": None},
                                    "rms_dbfs": {"status": "valid", "reason": None}},
                "spectral": {"bands": []},
            }}

        res = _compare_target(mk("UltimateTrigger", 340.0, 16320), mk("AxeGuillotineCast", 210.0, 10080),
                              True, False, sfx_a, sfx_b, allow_sfx_kind_change=True)
        self.assertEqual(res["status"], "PASS")
        self.assertAlmostEqual(res["metrics"]["duration_ms"]["delta"], -130.0)

    def test_policy_and_observer_window_boundary_validations(self):
        from scripts.av_lab.comparison_gates import _observer_covers_window, validate_policy

        with self.assertRaises(ValueError):
            validate_policy({"acceptance_profile": "diagnostic", "review": True})
        with self.assertRaises(ValueError):
            validate_policy({"acceptance_profile": "diagnostic", "limits": {"timeout_seconds": True}})
        with self.assertRaises(ValueError):
            validate_policy({"acceptance_profile": "diagnostic", "frame_anchors": [-1]})

        pkg = {
            "manifest": {"window": {"first_global_frame": 0, "last_global_frame": 1,
                                    "start_sample_frame": 0, "end_sample_frame": 1600}},
            "audio_events": [],
            "voices": [{
                "voice_ordinal": 0, "output_frame": 0, "source_index": 999,
                "start_sample": 0, "end_sample": -800, "duration_samples": -800,
                "pre_window_tail_overlap": False, "origin": "event",
            }],
        }
        with self.assertRaises(ValueError):
            _observer_covers_window(pkg, {"count": 2, "scheduled": []}, sim_count=2)


class FinalContractHardeningTests(unittest.TestCase):
    """TDD tests for M7.0F.3 Phase 1 contracts: acceptance binding, audio meters, and review target safety."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _seal_report(self, name: str, manifest_body: dict, checks: list[dict]) -> tuple[Path, str]:
        report_dir = self.tmp / name
        report_dir.mkdir(parents=True, exist_ok=True)
        pkg = Package(report_dir, 2 * 1024 * 1024)
        pkg.json("engineering-gates.json", {"checks": checks})
        pkg.seal(manifest_body)
        return report_dir, sha256_file(report_dir / "comparison-manifest.json")

    def _pass_checks(self, ids_and_groups: list[tuple[str, str]]) -> list[dict]:
        return [{"id": cid, "group": grp, "status": "PASS", "required": True, "reason": None}
                for cid, grp in ids_and_groups]

    def test_acceptance_evidence_rejects_unrelated_fixture_baseline_self_missing_gates_and_wrong_scope(self):
        from scripts.av_lab.compare import _acceptance_evidence, summarize

        cand_exe = "b" * 64
        cand_manifest_sha = "1" * 64
        cand_final_hash = "2" * 64
        side_a = {
            "capture_manifest_sha256": "0" * 64,
            "manifest": {
                "effective_seed": 48209,
                "output": {"width": 1080, "height": 1920, "fps": 60},
                "effective_export_settings": {"audio_routing": "direct_aac"},
                "result": {"final_state_hash": cand_final_hash},
            },
            "config": {
                "rules": {"ultimate_mode": "signature"},
                "contestants": [
                    {"id": "executioner_axe", "weapon": {"id": "executioner_axe"}},
                    {"id": "aegis_shield", "weapon": {"id": "aegis_shield"}},
                ],
            },
            "provenance": {"executable_sha256": "a" * 64, "build_profile": "release", "target": "x86_64-pc-windows-msvc"},
            "analysis": {},
        }
        side_b = {
            **side_a,
            "capture_manifest_sha256": cand_manifest_sha,
            "provenance": {"executable_sha256": cand_exe, "build_profile": "release", "target": "x86_64-pc-windows-msvc"},
        }
        policy = {
            "acceptance_profile": "weapon",
            "initial_state_policy": "legacy_tick1",
            "scope": {"kind": "vfx-only", "weapon_id": "executioner_axe"},
        }
        repeat_gate_ids = [
            ("source_graph", "artifact_integrity"),
            ("semantic_inputs", "input_comparability"),
            ("invocation_independence", "candidate_repeatability"),
            ("invocation_conditions", "candidate_repeatability"),
            ("initial_observed", "engineering_invariants"),
            ("ordered_simulation", "engineering_invariants"),
            ("ordered_events", "engineering_invariants"),
            ("ordered_presentation", "engineering_invariants"),
            ("final_and_export_summary", "engineering_invariants"),
            ("production_stream_contract", "engineering_invariants"),
            ("repeat_video", "candidate_repeatability"),
            ("repeat_pcm", "candidate_repeatability"),
        ]
        control_gate_ids = [
            ("source_graph", "artifact_integrity"),
            ("semantic_inputs", "input_comparability"),
            ("initial_observed", "engineering_invariants"),
            ("ordered_simulation", "engineering_invariants"),
            ("ordered_events", "engineering_invariants"),
            ("ordered_presentation", "engineering_invariants"),
            ("final_and_export_summary", "engineering_invariants"),
            ("production_stream_contract", "engineering_invariants"),
            ("unaffected_surface_control", "authorized_change_scope"),
        ]

        def source_block(exe, seed, weapons, final_hash, cap_sha):
            return {
                "capture_manifest_sha256": cap_sha,
                "effective_seed": seed,
                "output": {"width": 1080, "height": 1920, "fps": 60},
                "routing": "direct_aac",
                "rules": {"ultimate_mode": "signature"},
                "weapon_ids": sorted(weapons),
                "capture_final_state_hash": final_hash,
                "provenance": {"executable_sha256": exe, "build_profile": "release", "target": "x86_64-pc-windows-msvc"},
            }

        # 1. Repeatability bound to an UNRELATED fixture (different fixture_id/weapons/seed) -> INCOMPARABLE
        rep_wrong_fix_checks = self._pass_checks(repeat_gate_ids)
        rep_wrong_dir, rep_wrong_sha = self._seal_report("rep-wrong-fix", {
            "kind": "repeatability", "fixture_id": "01-demon_katana", "comparison_mode": "repeat",
            "package_status": "COMPLETE", "exit_code": 0,
            "policy": {"initial_state_policy": "legacy_tick1"},
            "sources": {
                "baseline": source_block(cand_exe, 99999, ["demon_katana", "aegis_shield"], "9" * 64, "3" * 64),
                "candidate": source_block(cand_exe, 99999, ["demon_katana", "aegis_shield"], "9" * 64, "4" * 64),
            },
            "statuses": summarize(rep_wrong_fix_checks),
        }, rep_wrong_fix_checks)

        # 2. Repeatability for right fixture, exit_code=0, BUT missing mandatory repeat_video / invocation_independence
        rep_sparse_checks = self._pass_checks([("source_graph", "artifact_integrity")])
        rep_sparse_dir, rep_sparse_sha = self._seal_report("rep-sparse", {
            "kind": "repeatability", "fixture_id": "04-executioner_axe-normal", "comparison_mode": "repeat",
            "package_status": "COMPLETE", "exit_code": 0,
            "policy": {"initial_state_policy": "legacy_tick1"},
            "sources": {
                "baseline": source_block(cand_exe, 48209, ["executioner_axe", "aegis_shield"], cand_final_hash, "5" * 64),
                "candidate": source_block(cand_exe, 48209, ["executioner_axe", "aegis_shield"], cand_final_hash, cand_manifest_sha),
            },
            "statuses": summarize(rep_sparse_checks),
        }, rep_sparse_checks)

        # 3. Valid bound repeatability
        rep_ok_checks = self._pass_checks(repeat_gate_ids)
        rep_ok_dir, rep_ok_sha = self._seal_report("rep-ok", {
            "kind": "repeatability", "fixture_id": "04-executioner_axe-normal", "comparison_mode": "repeat",
            "package_status": "COMPLETE", "exit_code": 0,
            "policy": {"initial_state_policy": "legacy_tick1"},
            "sources": {
                "baseline": source_block(cand_exe, 48209, ["executioner_axe", "aegis_shield"], cand_final_hash, "5" * 64),
                "candidate": source_block(cand_exe, 48209, ["executioner_axe", "aegis_shield"], cand_final_hash, cand_manifest_sha),
            },
            "statuses": summarize(rep_ok_checks),
        }, rep_ok_checks)

        # 4. Control report that is baseline_self -> INCOMPARABLE
        ctrl_ok_checks = self._pass_checks(control_gate_ids)
        ctrl_self_dir, ctrl_self_sha = self._seal_report("ctrl-self", {
            "kind": "fixture", "fixture_id": "01-demon_katana", "comparison_mode": "baseline_self",
            "package_status": "COMPLETE", "exit_code": 0,
            "policy": {"initial_state_policy": "legacy_tick1", "control_tags": ["unaffected_control"]},
            "sources": {
                "baseline": source_block(cand_exe, 48209, ["demon_katana", "aegis_shield"], "8" * 64, "6" * 64),
                "candidate": source_block(cand_exe, 48209, ["demon_katana", "aegis_shield"], "8" * 64, "6" * 64),
            },
            "statuses": summarize(ctrl_ok_checks),
        }, ctrl_ok_checks)

        # 5. Control report with scope_declaration PASS but WITHOUT unaffected_surface_control -> NOT PASS
        ctrl_no_surface_checks = self._pass_checks([
            ("source_graph", "artifact_integrity"),
            ("semantic_inputs", "input_comparability"),
            ("initial_observed", "engineering_invariants"),
            ("ordered_simulation", "engineering_invariants"),
            ("ordered_events", "engineering_invariants"),
            ("ordered_presentation", "engineering_invariants"),
            ("final_and_export_summary", "engineering_invariants"),
            ("production_stream_contract", "engineering_invariants"),
            ("scope_declaration", "authorized_change_scope"),
        ])
        ctrl_nosurf_dir, ctrl_nosurf_sha = self._seal_report("ctrl-nosurf", {
            "kind": "fixture", "fixture_id": "01-demon_katana", "comparison_mode": "cross_version",
            "package_status": "COMPLETE", "exit_code": 0,
            "policy": {"initial_state_policy": "legacy_tick1", "control_tags": ["unaffected_control"]},
            "sources": {
                "baseline": source_block("a" * 64, 48209, ["demon_katana", "aegis_shield"], "8" * 64, "6" * 64),
                "candidate": source_block(cand_exe, 48209, ["demon_katana", "aegis_shield"], "8" * 64, "7" * 64),
            },
            "statuses": summarize(ctrl_no_surface_checks),
        }, ctrl_no_surface_checks)

        # 6. Valid bound unaffected_control
        ctrl_ok_dir, ctrl_ok_sha = self._seal_report("ctrl-ok", {
            "kind": "fixture", "fixture_id": "01-demon_katana", "comparison_mode": "cross_version",
            "package_status": "COMPLETE", "exit_code": 0,
            "policy": {"initial_state_policy": "legacy_tick1", "control_tags": ["unaffected_control"]},
            "sources": {
                "baseline": source_block("a" * 64, 48209, ["demon_katana", "aegis_shield"], "8" * 64, "6" * 64),
                "candidate": source_block(cand_exe, 48209, ["demon_katana", "aegis_shield"], "8" * 64, "7" * 64),
            },
            "statuses": summarize(ctrl_ok_checks),
        }, ctrl_ok_checks)

        # Assert bad bindings are rejected
        checks_bad1 = []
        _acceptance_evidence({
            "fixture_id": "04-executioner_axe-normal",
            "evidence_reports": {
                "repeatability": {"path": str(rep_wrong_dir), "manifest_sha256": rep_wrong_sha},
                "unaffected_control": {"path": str(ctrl_self_dir), "manifest_sha256": ctrl_self_sha},
            },
        }, self.tmp, side_a, side_b, policy, checks_bad1)
        by_id1 = {c["id"]: c for c in checks_bad1}
        self.assertEqual(by_id1["repeatability"]["status"], "INCOMPARABLE")
        self.assertEqual(by_id1["unaffected_control"]["status"], "INCOMPARABLE")

        checks_bad2 = []
        _acceptance_evidence({
            "fixture_id": "04-executioner_axe-normal",
            "evidence_reports": {
                "repeatability": {"path": str(rep_sparse_dir), "manifest_sha256": rep_sparse_sha},
                "unaffected_control": {"path": str(ctrl_nosurf_dir), "manifest_sha256": ctrl_nosurf_sha},
            },
        }, self.tmp, side_a, side_b, policy, checks_bad2)
        by_id2 = {c["id"]: c for c in checks_bad2}
        self.assertNotEqual(by_id2["repeatability"]["status"], "PASS")
        self.assertNotEqual(by_id2["unaffected_control"]["status"], "PASS")

        # Require_tick0 parent must NOT accept a legacy_tick1 linked report lacking initial_pre_step PASS
        checks_tick0 = []
        _acceptance_evidence({
            "fixture_id": "04-executioner_axe-normal",
            "evidence_reports": {
                "repeatability": {"path": str(rep_ok_dir), "manifest_sha256": rep_ok_sha},
                "unaffected_control": {"path": str(ctrl_ok_dir), "manifest_sha256": ctrl_ok_sha},
            },
        }, self.tmp, side_a, side_b, {**policy, "initial_state_policy": "require_tick0"}, checks_tick0)
        by_id_t0 = {c["id"]: c for c in checks_tick0}
        self.assertNotEqual(by_id_t0["repeatability"]["status"], "PASS")
        self.assertNotEqual(by_id_t0["unaffected_control"]["status"], "PASS")

        # Positive bound case passes cleanly
        checks_ok = []
        _acceptance_evidence({
            "fixture_id": "04-executioner_axe-normal",
            "evidence_reports": {
                "repeatability": {"path": str(rep_ok_dir), "manifest_sha256": rep_ok_sha},
                "unaffected_control": {"path": str(ctrl_ok_dir), "manifest_sha256": ctrl_ok_sha},
            },
        }, self.tmp, side_a, side_b, policy, checks_ok)
        by_id_ok = {c["id"]: c for c in checks_ok}
        self.assertEqual(by_id_ok["repeatability"]["status"], "PASS")
        self.assertEqual(by_id_ok["unaffected_control"]["status"], "PASS")

    def test_audio_meter_compatibility_blocks_mismatched_loudness_method_true_peak_source_and_definitions(self):
        from scripts.av_lab.comparison_media import _compare_target

        def make_full(method="ffmpeg_ebur128_bs1770_4", tp_source="ebur128_metadata_verified_by_summary",
                      dualmono=False, tp_val=-1.2, lufs_val=-14.0, env_pos="causal"):
            return {"doc": {
                "audio_analysis_schema_version": 1,
                "analyzer": {"name": "kurok2d-audio-analyzer", "version": "1.0.0"},
                "analysis_settings": {"ebur128_dualmono": False},
                "integrity": {"sample_rate_hz": 48000, "channels": 2, "sample_format": "pcm_s16le",
                              "sample_frames": 48000, "duration_ms": 1000.0},
                "source": {"measurement_category": "production_mastered_pcm",
                           "provenance": {"observation_boundary": 6}},
                "amplitude": {"aggregate": {"rms_dbfs": -15.0, "peak_dbfs": -1.5},
                              "aggregation_definitions": {"rms_linear": "sqrt(mean(x^2))"}},
                "loudness": {
                    "method": method, "ffmpeg_version": "ffmpeg 9.1",
                    "measurement_category": "production_mastered_pcm",
                    "ebur128_dualmono": dualmono,
                    "true_peak_dbtp": tp_val, "true_peak_source": tp_source,
                    "integrated_lufs": lufs_val, "momentary_max_lufs": -10.0,
                },
                "temporal": {
                    "peak_envelope": {"attack_10_90_ms": 5.0},
                    "peak_reference_definitions": {"peak_envelope": {"positioning": env_pos}},
                },
                "spectral": {"bands": [], "scaling_definitions": {"parseval_band_fft": "unwindowed"}},
                "metric_validity": {
                    "rms_dbfs": {"status": "valid", "reason": None},
                    "peak_dbfs": {"status": "valid", "reason": None},
                    "true_peak_dbtp": {"status": "valid", "reason": None},
                    "integrated_lufs": {"status": "valid", "reason": None},
                    "momentary_max_lufs": {"status": "valid", "reason": None},
                    "attack_10_90_ms": {"status": "valid", "reason": None},
                },
            }}

        # 1. Matching meter methods -> numeric deltas computed and provenance recorded
        ok = _compare_target(make_full(), make_full(tp_val=-1.0, lufs_val=-13.5), True, False, None, None)
        self.assertEqual(ok["status"], "PASS")
        self.assertAlmostEqual(ok["metrics"]["true_peak_dbtp"]["delta"], 0.2)
        self.assertAlmostEqual(ok["metrics"]["integrated_lufs"]["delta"], 0.5)
        self.assertEqual(ok["meter_provenance"]["loudness_method"]["baseline"], "ffmpeg_ebur128_bs1770_4")
        self.assertEqual(ok["meter_provenance"]["true_peak_source"]["candidate"], "ebur128_metadata_verified_by_summary")

        # 2. Mismatched loudness.method -> loudness deltas MUST be None and target INCOMPARABLE
        bad_method = _compare_target(make_full(), make_full(method="custom_k_weighted"), True, False, None, None)
        self.assertEqual(bad_method["status"], "INCOMPARABLE")
        self.assertIsNone(bad_method["metrics"]["integrated_lufs"]["delta"])
        self.assertIsNone(bad_method["metrics"]["true_peak_dbtp"]["delta"])
        self.assertEqual(bad_method["metrics"]["integrated_lufs"]["reason"], "loudness_meter_provenance_incompatible")

        # 3. Mismatched true_peak_source -> true_peak_dbtp delta MUST be None and target INCOMPARABLE
        bad_tp = _compare_target(make_full(), make_full(tp_source="sample_peak_fallback"), True, False, None, None)
        self.assertEqual(bad_tp["status"], "INCOMPARABLE")
        self.assertIsNone(bad_tp["metrics"]["true_peak_dbtp"]["delta"])
        self.assertEqual(bad_tp["metrics"]["true_peak_dbtp"]["reason"], "true_peak_source_incompatible")

        # 4. Compact summary mismatched true_peak_source -> true_peak_dbtp delta MUST be None and INCOMPARABLE
        c_a = {"doc": {
            "sample_rate_hz": 48000, "channels": 2, "sample_format": "pcm_s16le", "sample_frames": 48000,
            "measurement_category": "production_mastered_pcm", "provenance": {"observation_boundary": 6},
            "true_peak_dbtp": -1.2, "true_peak_source": "ebur128_metadata_verified_by_summary",
        }}
        c_b = {"doc": {**c_a["doc"], "true_peak_dbtp": -1.0, "true_peak_source": "ebur128_summary_short_clip"}}
        bad_compact_tp = _compare_target(c_a, c_b, True, True, None, None)
        self.assertEqual(bad_compact_tp["status"], "INCOMPARABLE")
        self.assertIsNone(bad_compact_tp["metrics"]["true_peak_dbtp"]["delta"])

        # 5. Mismatched temporal envelope definition -> temporal delta MUST be None and target INCOMPARABLE
        bad_env = _compare_target(make_full(), make_full(env_pos="centered"), True, False, None, None)
        self.assertEqual(bad_env["status"], "INCOMPARABLE")
        self.assertIsNone(bad_env["metrics"]["attack_10_90_ms"]["delta"])

    def test_human_review_rejects_control_signal_gain_envelopes_and_incompatible_boundaries(self):
        from scripts.av_lab.comparison_inputs import load_side
        from scripts.av_lab.comparison_media import build_review_media

        a_spec = _build_synthetic_capture(self.tmp / "rev-safe-a", frames=3, pcm_amp=4000)
        b_spec = _build_synthetic_capture(self.tmp / "rev-safe-b", frames=3, pcm_amp=5000)
        a = load_side(a_spec, self.tmp)
        b = load_side(b_spec, self.tmp)

        # Create a mono gain-envelope WAV and attach as a control_signal analysis target
        env_wav = self.tmp / "duck_envelope.wav"
        _make_pcm16_wav(env_wav, 3 * 800, channels=1, amp=16000)
        sfx_stub = {
            "manifest": {
                "mode": "match-context",
                "selection": {"runner_id": "executioner_axe", "weapon_id": "executioner_axe"},
                "window": {"first_global_frame": 0, "last_global_frame": 2,
                           "start_sample_frame": 0, "end_sample_frame": 2400},
                "effective_settings": {"include_eliminations": True, "include_movement_sfx": False},
            }
        }

        def attach_target(side, slug, role, category, boundary, wav_path, ctrl=None):
            side["sfx"]["w6"] = sfx_stub
            side["analysis"]["w6"] = {
                "metrics": {
                    slug: {
                        "source": wav_path,
                        "role": role,
                        "doc": {
                            "control_signal": ctrl,
                            "integrity": {"sample_rate_hz": 48000, "channels": 1 if ctrl else 2,
                                          "sample_format": "pcm_s16le", "sample_frames": 2400},
                            "source": {
                                "measurement_category": category,
                                "provenance": {"observation_boundary": boundary,
                                               "audio_provenance_class": "isolated_diagnostic_pre_master"},
                            },
                        },
                    }
                }
            }

        # 1. Ducking control signal MUST be rejected and NEVER generate listening.wav or synchronized.mp4
        attach_target(a, "stem_duck_envelope", "duck_envelope", "control_signal", 5, env_wav, ctrl={"min_gain_db": -6.0})
        attach_target(b, "stem_duck_envelope", "duck_envelope", "control_signal", 5, env_wav, ctrl={"min_gain_db": -6.0})
        published_ctrl = {}
        res_ctrl = build_review_media(
            a, b,
            {"review": {"seed": 11, "target_alias": "w6", "target_metric": "stem_duck_envelope"}},
            lambda n, d: published_ctrl.__setitem__(n, d) or {"path": n},
            fixture_id="synthetic-ctrl-review",
        )
        self.assertEqual(res_ctrl["answer_key"]["audio_gain"]["status"], "INCOMPARABLE")
        self.assertEqual(res_ctrl["answer_key"]["audio_gain"]["reason"], "non_acoustic_control_signal_rejected")
        self.assertFalse(any(k.endswith("listening.wav") or k.endswith("synchronized.mp4") for k in published_ctrl))

        # 2. Incompatible observation boundaries (boundary 3 vs boundary 6) MUST be rejected
        attach_target(a, "seq", "sequence_selected_pre_master", "diagnostic_pre_master", 3, a["pcm"].path)
        attach_target(b, "seq", "production_context_sfx", "production_mastered_pcm", 6, b["pcm"].path)
        published_bnd = {}
        res_bnd = build_review_media(
            a, b,
            {"review": {"seed": 11, "target_alias": "w6", "target_metric": "seq"}},
            lambda n, d: published_bnd.__setitem__(n, d) or {"path": n},
            fixture_id="synthetic-bnd-review",
        )
        self.assertEqual(res_bnd["answer_key"]["audio_gain"]["status"], "INCOMPARABLE")
        self.assertEqual(res_bnd["answer_key"]["audio_gain"]["reason"], "incompatible_review_observation_boundary")
        self.assertFalse(any(k.endswith("listening.wav") or k.endswith("synchronized.mp4") for k in published_bnd))

        # 3. Unaligned isolated voice boundary (boundary 2) MUST NOT be muxed against global video frames
        attach_target(a, "v0000", "emitted_voice", "diagnostic_pre_master", 2, a["pcm"].path)
        attach_target(b, "v0000", "emitted_voice", "diagnostic_pre_master", 2, b["pcm"].path)
        published_iso = {}
        res_iso = build_review_media(
            a, b,
            {"review": {"seed": 11, "target_alias": "w6", "target_metric": "v0000"}},
            lambda n, d: published_iso.__setitem__(n, d) or {"path": n},
            fixture_id="synthetic-iso-review",
        )
        self.assertEqual(res_iso["answer_key"]["audio_gain"]["status"], "INCOMPARABLE")
        self.assertFalse(any(k.endswith("listening.wav") or k.endswith("synchronized.mp4") for k in published_iso))

        # 4. Valid acoustic target generates listening copy and keeps sample-peak ceiling distinct from true peak
        attach_target(a, "seq_ok", "sequence_selected_pre_master", "diagnostic_pre_master", 3, a["pcm"].path)
        attach_target(b, "seq_ok", "sequence_selected_pre_master", "diagnostic_pre_master", 3, b["pcm"].path)
        published_ok = {}
        res_ok = build_review_media(
            a, b,
            {"review": {"seed": 11, "target_alias": "w6", "target_metric": "seq_ok"}},
            lambda n, d: published_ok.__setitem__(n, d) or {"path": n},
            fixture_id="synthetic-ok-review",
        )
        gain_meta = res_ok["answer_key"]["audio_gain"]
        self.assertEqual(gain_meta["status"], "PASS")
        self.assertEqual(gain_meta["sample_peak_ceiling_dbfs"], -1.0)
        self.assertFalse(gain_meta["true_peak_evaluated"])
        self.assertIsNone(gain_meta["true_peak_ceiling_dbtp"])
        self.assertTrue(any(k.endswith("listening.wav") for k in published_ok))


class FinalKoResultHashTests(unittest.TestCase):
    """RED->GREEN TDD tests for BLK-01: authoritative Final KO result-hash validation across 11 cases."""

    @staticmethod
    def _make_side(
        *,
        pre_ko_ticks: int = 5,
        post_ko_ticks: int = 90,
        final_ko: bool = True,
        mini_ko_at: int | None = None,
        trim_start: int = 0,
        configured_post_ko_ticks: int | None = None,
        override_final_hash: str | None = None,
        mutate_post_ko_idx: int | None = None,
        corrupt_terminal_row: bool = False,
        drop_ko_split_flag: bool = False,
        duplicate_ko_split: bool = False,
    ) -> dict:
        import hashlib

        total_sim = pre_ko_ticks + (post_ko_ticks if final_ko else 0)
        ko_src = pre_ko_ticks - 1 if final_ko else None
        cfg_post_ko = post_ko_ticks if configured_post_ko_ticks is None else configured_post_ko_ticks

        sim_rows = []
        for idx in range(total_sim):
            h = hashlib.sha256(f"sim:{idx + 1}".encode()).hexdigest()
            if mutate_post_ko_idx is not None and idx == mutate_post_ko_idx:
                h = "c" * 64
            row = {
                "source_index": idx,
                "simulation_tick": idx + 1,
                "state_hash_sha256": "not-a-sha" if (corrupt_terminal_row and idx == total_sim - 1) else h,
                "ultimate_mode": "signature",
                "signature_effects": [],
                "projectiles": [],
            }
            sim_rows.append(row)

        events = []
        if trim_start > 0:
            events.append({
                "source_index": 0, "simulation_tick": 1, "original_event_ordinal": 0,
                "event": {"kind": "wall_bounce", "tick": 1, "runner_id": "executioner_axe"},
            })
        if mini_ko_at is not None:
            events.append({
                "source_index": mini_ko_at, "simulation_tick": mini_ko_at + 1, "original_event_ordinal": 0,
                "event": {"kind": "eliminated", "tick": mini_ko_at + 1, "runner_id": "raider_1"},
            })
        if final_ko:
            events.append({
                "source_index": ko_src, "simulation_tick": ko_src + 1, "original_event_ordinal": 0,
                "event": {"kind": "impact", "tick": ko_src + 1, "attacker_id": "executioner_axe"},
            })
            events.append({
                "source_index": ko_src, "simulation_tick": ko_src + 1, "original_event_ordinal": 1,
                "event": {"kind": "eliminated", "tick": ko_src + 1, "runner_id": "aegis_shield"},
            })
        events.sort(key=lambda r: (r["source_index"], r["original_event_ordinal"]))

        pres = []
        out_f = 0
        src_start = {}
        src_shatter = {}
        for src in range(trim_start, total_sim):
            is_fko = (final_ko and src == ko_src and not drop_ko_split_flag) or (duplicate_ko_split and src == max(trim_start, (ko_src or 1) - 1))
            is_mko = (mini_ko_at is not None and src == mini_ko_at and not is_fko)
            src_start[src] = out_f
            if is_fko:
                holds = 8
                for sub in range(holds + 1):
                    kind = "shatter" if sub == holds else "pre_shatter_hold"
                    if kind == "shatter":
                        src_shatter[src] = out_f
                    pres.append({
                        "kind": kind, "output_frame": out_f, "source_index": src, "subframe": sub,
                        "interpolation_alpha": None, "extra_holds": holds,
                        "ko_split": True, "mini_ko_split": False,
                        "audio_sample_frame_offset": out_f * 800,
                    })
                    out_f += 1
            elif is_mko:
                holds = 4
                for sub in range(holds + 1):
                    kind = "shatter" if sub == holds else "pre_shatter_hold"
                    if kind == "shatter":
                        src_shatter[src] = out_f
                    pres.append({
                        "kind": kind, "output_frame": out_f, "source_index": src, "subframe": sub,
                        "interpolation_alpha": None, "extra_holds": holds,
                        "ko_split": False, "mini_ko_split": True,
                        "audio_sample_frame_offset": out_f * 800,
                    })
                    out_f += 1
            else:
                pres.append({
                    "kind": "base", "output_frame": out_f, "source_index": src, "subframe": 0,
                    "interpolation_alpha": None, "extra_holds": 0,
                    "ko_split": False, "mini_ko_split": False,
                    "audio_sample_frame_offset": out_f * 800,
                })
                out_f += 1

        batch_ord = 0
        for ev in events:
            src = ev["source_index"]
            if src < trim_start:
                pres.append({
                    "kind": "trimmed_event", "source_index": src,
                    "original_event_ordinal": ev["original_event_ordinal"],
                    "output_frame": None, "audio_sample_frame_offset": None,
                })
                continue
            shat = src_shatter.get(src)
            if shat is not None:
                bkind = "elimination" if ev["event"]["kind"] == "eliminated" else "blow"
                frame = shat if bkind == "elimination" else src_start[src]
            else:
                bkind = "all"
                frame = src_start[src]
            pres.append({
                "kind": "audio_event", "source_index": src,
                "original_event_ordinal": ev["original_event_ordinal"],
                "mixer_batch_ordinal": batch_ord, "ordinal_in_batch": 0,
                "batch_kind": bkind, "output_frame": frame,
                "audio_sample_frame_offset": frame * 800,
                "emitted_voice_count": 1, "voice_status": "emitted",
            })
            batch_ord += 1

        for f in range(out_f):
            pres.append({"kind": "encoder_frame", "output_frame": f})

        default_final = sim_rows[ko_src]["state_hash_sha256"] if final_ko else sim_rows[-1]["state_hash_sha256"]
        final_hash = default_final if override_final_hash is None else override_final_hash
        pcm_stub = type("PcmStub", (), {
            "sample_rate_hz": 48_000, "channels": 2, "sample_format": "pcm_s16le",
            "sample_frames": out_f * 800, "sha256_pcm": "a" * 64, "path": Path("synthetic.wav"),
        })()
        cfg = {
            "seed": 48219, "rules": {"ultimate_mode": "signature", "ultimates_enabled": True},
            "contestants": [
                {"id": "executioner_axe", "weapon": {"id": "executioner_axe"}},
                {"id": "aegis_shield", "weapon": {"id": "aegis_shield"}},
            ],
        }
        manifest = {
            "capture_schema_version": 1, "effective_seed": 48219,
            "configuration_fingerprint": {"version": 1, "algorithm": "sha256", "format": "v1", "path_identity_lossless": True, "value": "d" * 64},
            "output": {"width": 1080, "height": 1920, "fps": 60},
            "audio_format": {"channels": 2, "format": "pcm_s16le", "sample_rate": 48000},
            "export_settings": {"procedural_sfx_enabled": True, "post_ko_ticks": cfg_post_ko},
            "effective_export_settings": {"procedural_sfx_enabled": True, "post_ko_ticks": cfg_post_ko, "audio_routing": "direct_aac"},
            "planned_output_frames": out_f, "trim_start_source_index": trim_start,
            "capture_window": {"first_output_frame": 0, "last_output_frame": out_f - 1},
            "record_counts": [len(sim_rows), len(events), len(pres)],
            "result": {
                "output_frames": out_f, "start_tick": trim_start, "first_contact_tick": trim_start + 1,
                "final_state_hash": final_hash, "final_export_audio_enabled": True,
            },
        }
        return {
            "root": Path("synthetic-root"), "manifest": manifest, "config": cfg,
            "simulation": sim_rows, "events": events, "presentation": pres,
            "pcm": pcm_stub, "sfx": {}, "inventory_complete": True,
            "provenance": {"build_profile": "release", "target": "x86_64-pc-windows-msvc"},
        }

    def test_1_to_6_valid_unfinished_final_ko_90_120_0_trimmed_and_miniko(self):
        from scripts.av_lab.comparison_gates import _validate_timeline

        # 1. Unfinished max-tick fixture
        g1, m1 = _validate_timeline(self._make_side(pre_ko_ticks=10, final_ko=False), "baseline")
        self.assertEqual(g1["status"], "PASS")
        self.assertEqual(g1["result_hash_anchor"]["anchor_kind"], "terminal_row")
        self.assertEqual(g1["result_hash_anchor"]["source_index"], 9)
        self.assertEqual(g1["result_hash_anchor"]["simulation_tick"], 10)

        # 2. Final KO with 90 post-KO ticks
        g2, _ = _validate_timeline(self._make_side(pre_ko_ticks=12, post_ko_ticks=90, final_ko=True), "baseline")
        self.assertEqual(g2["status"], "PASS")
        self.assertEqual(g2["result_hash_anchor"]["anchor_kind"], "final_ko")
        self.assertEqual(g2["result_hash_anchor"]["source_index"], 11)
        self.assertEqual(g2["result_hash_anchor"]["simulation_tick"], 12)
        self.assertEqual(g2["result_hash_anchor"]["post_ko_rows_observed"], 90)
        self.assertEqual(g2["result_hash_anchor"]["terminal_source_index"], 101)

        # 3. Final KO with 120 post-KO ticks
        g3, _ = _validate_timeline(self._make_side(pre_ko_ticks=8, post_ko_ticks=120, final_ko=True), "baseline")
        self.assertEqual(g3["status"], "PASS")
        self.assertEqual(g3["result_hash_anchor"]["post_ko_rows_observed"], 120)
        self.assertEqual(g3["result_hash_anchor"]["terminal_source_index"], 127)

        # 4. Final KO with 0 post-KO ticks
        g4, _ = _validate_timeline(self._make_side(pre_ko_ticks=8, post_ko_ticks=0, final_ko=True), "baseline")
        self.assertEqual(g4["status"], "PASS")
        self.assertEqual(g4["result_hash_anchor"]["anchor_kind"], "final_ko")
        self.assertEqual(g4["result_hash_anchor"]["source_index"], 7)
        self.assertEqual(g4["result_hash_anchor"]["post_ko_rows_observed"], 0)

        # 5. Trimmed Final KO
        g5, _ = _validate_timeline(self._make_side(pre_ko_ticks=15, post_ko_ticks=90, final_ko=True, trim_start=4), "baseline")
        self.assertEqual(g5["status"], "PASS")
        self.assertEqual(g5["result_hash_anchor"]["source_index"], 14)

        # 6. Mini-KO without Final KO (must anchor on terminal row, NOT Mini-KO row!)
        mko_side = self._make_side(pre_ko_ticks=10, final_ko=False, mini_ko_at=4)
        g6, _ = _validate_timeline(mko_side, "baseline")
        self.assertEqual(g6["status"], "PASS")
        self.assertEqual(g6["result_hash_anchor"]["anchor_kind"], "terminal_row")
        self.assertEqual(g6["result_hash_anchor"]["source_index"], 9)
        mko_wrong_hash = self._make_side(pre_ko_ticks=10, final_ko=False, mini_ko_at=4,
                                         override_final_hash=mko_side["simulation"][4]["state_hash_sha256"])
        g6_bad, _ = _validate_timeline(mko_wrong_hash, "baseline")
        self.assertEqual(g6_bad["status"], "FAIL")

    def test_7_to_11_rejects_bad_ko_hash_mutated_post_ko_missing_ambiguous_inconsistent_and_corrupt_terminal(self):
        from scripts.av_lab.comparison_gates import _validate_timeline, compare_engineering

        # 7. Incorrect result hash at authoritative KO anchor -> FAIL
        g7, _ = _validate_timeline(self._make_side(pre_ko_ticks=8, post_ko_ticks=10, final_ko=True, override_final_hash="e" * 64), "baseline")
        self.assertEqual(g7["status"], "FAIL")

        # 8. Mutated post-KO state despite matching authoritative combat result hash -> FAIL ordered_simulation
        base = self._make_side(pre_ko_ticks=8, post_ko_ticks=10, final_ko=True)
        mut = self._make_side(pre_ko_ticks=8, post_ko_ticks=10, final_ko=True, mutate_post_ko_idx=12)
        rows = compare_engineering(base, mut, {"acceptance_profile": "diagnostic", "initial_state_policy": "legacy_tick1"})
        by_id = {r["id"]: r for r in rows}
        self.assertEqual(by_id["baseline_timeline"]["status"], "PASS")
        self.assertEqual(by_id["candidate_timeline"]["status"], "PASS")
        self.assertEqual(by_id["ordered_simulation"]["status"], "FAIL")

        # 9a. Missing Final KO anchor (ko_split dropped while result hash points to earlier KO tick) -> FAIL
        g9a, _ = _validate_timeline(self._make_side(pre_ko_ticks=8, post_ko_ticks=10, final_ko=True, drop_ko_split_flag=True), "baseline")
        self.assertEqual(g9a["status"], "FAIL")

        # 9b. Ambiguous duplicate Final KO anchors -> FAIL
        g9b, _ = _validate_timeline(self._make_side(pre_ko_ticks=8, post_ko_ticks=10, final_ko=True, duplicate_ko_split=True), "baseline")
        self.assertEqual(g9b["status"], "FAIL")

        # 10. Inconsistent post_ko_ticks count vs observed post-KO simulation rows -> FAIL
        g10, _ = _validate_timeline(self._make_side(pre_ko_ticks=8, post_ko_ticks=10, final_ko=True, configured_post_ko_ticks=90), "baseline")
        self.assertEqual(g10["status"], "FAIL")

        # 11. Invalid terminal state record (corrupt hash on final post-KO row) -> FAIL
        g11, _ = _validate_timeline(self._make_side(pre_ko_ticks=8, post_ko_ticks=10, final_ko=True, corrupt_terminal_row=True), "baseline")
        self.assertEqual(g11["status"], "FAIL")


class DspReleaseTestEvidenceTests(unittest.TestCase):
    """RED->GREEN TDD tests for BLK-02: typed DSP observer release-test evidence contract."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _build_dsp_evidence(
        self,
        *,
        build_profile: str = "release",
        source_commit: str | None = None,
        lock_sha: str | None = None,
        cli_sha: str | None = None,
        same_binary_as_cli: bool = False,
        omit_test_idx: int | None = None,
        zero_passed_idx: int | None = None,
        failed_test_idx: int | None = None,
        corrupt_log_after: bool = False,
        unrelated_only: bool = False,
    ) -> tuple[dict, dict, Path, str]:
        commit = source_commit or ("1" * 40)
        lock = lock_sha or ("2" * 64)
        exe = cli_sha or ("a" * 64)
        cand_side = {
            "capture_manifest_sha256": "3" * 64,
            "manifest": {
                "effective_seed": 48209,
                "output": {"width": 1080, "height": 1920, "fps": 60},
                "effective_export_settings": {"audio_routing": "direct_aac"},
                "result": {"final_state_hash": "4" * 64},
            },
            "config": {"rules": {"ultimate_mode": "signature"}, "contestants": []},
            "provenance": {
                "executable_sha256": exe,
                "source_commit": commit,
                "dirty": False,
                "lock_sha256": lock,
                "build_profile": "release",
                "target": "x86_64-pc-windows-msvc",
                "rustc": "rustc 1.100.1",
                "cargo": "cargo 1.100.1",
            },
            "analysis": {},
        }
        test_bin_lib = self.tmp / "sim_render-test-bin.exe"
        test_bin_int = self.tmp / "procedural_sfx-test-bin.exe"
        test_bin_lib.write_bytes(b"synthetic-release-lib-test-binary")
        test_bin_int.write_bytes(b"synthetic-release-int-test-binary")

        specs = [
            ("audio::tests::observed_mixer_matches_unobserved_samples_across_combo_ducking_pan_and_ko_fallback",
             "lib", "lib", "mixer_observed_vs_unobserved_parity", test_bin_lib),
            ("detailed_mixer_observer_matches_production_and_distinguishes_suppression",
             "test", "procedural_sfx", "detailed_audio_mix_observer_parity", test_bin_int),
            ("synthesize_with_components_matches_synthesize_bit_identically_for_all_14_recipes",
             "test", "procedural_sfx", "component_synthesis_observer_parity", test_bin_int),
            ("export::tests::prepare_audio_diagnostic_matches_production_pcm_and_observes_mini_ko_and_final_ko",
             "lib", "lib", "diagnostic_replay_production_pcm_parity", test_bin_lib),
        ]
        if unrelated_only:
            specs = [("unrelated::tests::some_other_pass", "lib", "lib", "unrelated", test_bin_lib)]

        records = []
        for idx, (tid, tkind, tname, gclass, tbin) in enumerate(specs):
            if omit_test_idx == idx:
                continue
            log_p = self.tmp / f"test-{idx}.log"
            passed = 0 if zero_passed_idx == idx else 1
            failed = 1 if failed_test_idx == idx else 0
            status_word = "FAILED" if failed else "ok"
            run_hdr = "Running unittests src\\lib.rs" if tkind == "lib" else f"Running tests\\{tname}.rs"
            body = (
                f"    Finished `{build_profile}` profile [optimized] target(s) in 0.10s\n"
                f"     {run_hdr} ({tbin})\n\n"
                f"running {passed + failed} test\n"
                + (f"test {tid} ... {status_word}\n\n" if passed + failed else "\n")
                + f"test result: {status_word}. {passed} passed; {failed} failed; 0 ignored; 0 measured; 10 filtered out; finished in 0.02s\n"
            )
            log_p.write_text(body, encoding="utf-8")
            argv = [
                "cargo", "test", "--locked", f"--{build_profile}", "-p", "sim-render",
                *(["--lib"] if tkind == "lib" else ["--test", tname]),
                tid, "--", "--exact", "--nocapture",
            ]
            tbin_sha = exe if same_binary_as_cli else sha256_file(tbin)
            records.append({
                "test_id": tid, "crate": "sim-render", "target_kind": tkind, "target_name": tname,
                "guarantee_class": gclass, "argv": argv,
                "exit_code": 101 if failed else 0,
                "executed_passed_count": passed, "executed_failed_count": failed, "executed_ignored_count": 0,
                "invocation": {
                    "invocation_id": f"dsp-rel-{idx}",
                    "started_at": f"2026-12-25T13:0{idx}:00Z",
                    "finished_at": f"2026-12-25T13:0{idx}:01Z",
                },
                "test_executable": {"path": str(tbin), "bytes": tbin.stat().st_size, "sha256": tbin_sha},
                "log": {"path": str(log_p), "bytes": log_p.stat().st_size, "sha256": sha256_file(log_p)},
            })

        ev_doc = {
            "evidence_schema_version": 1,
            "evidence_type": "dsp_observer_release_test_evidence",
            "build_context": {
                "build_profile": build_profile,
                "locked_dependencies": True,
                "source_commit": commit,
                "dirty": False,
                "cargo_lock_sha256": lock,
                "target": "x86_64-pc-windows-msvc",
                "rustc": "rustc 1.100.1",
                "cargo": "cargo 1.100.1",
                "controlled_production_cli": {
                    "executable_sha256": exe,
                    "test_binary_distinct_from_production_cli": True,
                },
            },
            "tests": records,
        }
        ev_path = self.tmp / "dsp-evidence.json"
        _write_json(ev_path, ev_doc)
        ev_sha = sha256_file(ev_path)
        if corrupt_log_after and records:
            Path(records[0]["log"]["path"]).write_text("tampered", encoding="utf-8")
        return cand_side, ev_doc, ev_path, ev_sha

    def test_valid_dsp_release_evidence_passes_and_keeps_cli_pair_not_evaluated(self):
        from scripts.av_lab.compare import _acceptance_evidence

        side, _, ev_path, ev_sha = self._build_dsp_evidence()
        checks = []
        policy = {"acceptance_profile": "integration", "initial_state_policy": "legacy_tick1",
                  "scope": {"kind": "combined", "weapon_id": "executioner_axe"}}
        _acceptance_evidence({
            "fixture_id": "10-test-raid-w6-1v5",
            "evidence_reports": {
                "dsp_observer": {
                    "evidence_type": "dsp_observer_release_test_evidence",
                    "path": str(ev_path),
                    "evidence_sha256": ev_sha,
                }
            },
        }, self.tmp, side, side, policy, checks)
        by_id = {c["id"]: c for c in checks}
        self.assertEqual(by_id["dsp_observer"]["status"], "PASS")
        self.assertEqual(by_id["dsp_observer"]["evidence_method"], "release_test_evidence")
        self.assertEqual(by_id["dsp_observer"]["dsp_observer_release_tests_status"], "PASS")
        self.assertEqual(by_id["dsp_observer"]["dsp_observer_cli_pair_status"], "NOT_EVALUATED")
        self.assertEqual(by_id["dsp_observer_cli_pair"]["status"], "NOT_EVALUATED")
        self.assertFalse(by_id["dsp_observer_cli_pair"]["required"])

    def test_dsp_release_evidence_rejects_bad_profile_commit_zero_filter_failed_stale_and_unrelated(self):
        from scripts.av_lab.compare import _acceptance_evidence

        policy = {"acceptance_profile": "integration", "initial_state_policy": "legacy_tick1",
                  "scope": {"kind": "combined", "weapon_id": "executioner_axe"}}

        def eval_case(side, ev_path, ev_sha):
            checks = []
            _acceptance_evidence({
                "fixture_id": "10-test-raid-w6-1v5",
                "evidence_reports": {
                    "dsp_observer": {
                        "evidence_type": "dsp_observer_release_test_evidence",
                        "path": str(ev_path),
                        "evidence_sha256": ev_sha,
                    }
                },
            }, self.tmp, side, side, policy, checks)
            return {c["id"]: c for c in checks}["dsp_observer"]

        # Debug build profile -> INCOMPARABLE
        side, _, p, s = self._build_dsp_evidence(build_profile="debug")
        self.assertEqual(eval_case(side, p, s)["status"], "INCOMPARABLE")

        # Mismatched source commit -> INCOMPARABLE
        side, _, p, s = self._build_dsp_evidence()
        side_other = {**side, "provenance": {**side["provenance"], "source_commit": "f" * 40}}
        self.assertEqual(eval_case(side_other, p, s)["status"], "INCOMPARABLE")

        # Missing one required DSP test / unrelated only -> INCOMPARABLE
        side, _, p, s = self._build_dsp_evidence(omit_test_idx=2)
        self.assertEqual(eval_case(side, p, s)["status"], "INCOMPARABLE")
        side, _, p, s = self._build_dsp_evidence(unrelated_only=True)
        self.assertEqual(eval_case(side, p, s)["status"], "INCOMPARABLE")

        # Zero-test filter (0 passed) -> FAIL
        side, _, p, s = self._build_dsp_evidence(zero_passed_idx=0)
        self.assertEqual(eval_case(side, p, s)["status"], "FAIL")

        # Failed test -> FAIL
        side, _, p, s = self._build_dsp_evidence(failed_test_idx=1)
        self.assertEqual(eval_case(side, p, s)["status"], "FAIL")

        # Stale / tampered log digest -> artifact_integrity FAIL
        side, _, p, s = self._build_dsp_evidence(corrupt_log_after=True)
        row = eval_case(side, p, s)
        self.assertEqual((row["group"], row["status"]), ("artifact_integrity", "FAIL"))

        # Test binary pretending to be sim-cli.exe -> INCOMPARABLE
        side, _, p, s = self._build_dsp_evidence(same_binary_as_cli=True)
        self.assertEqual(eval_case(side, p, s)["status"], "INCOMPARABLE")

        # Rust source dirty mismatch -> INCOMPARABLE; non-Rust-only dirty with rust_source_dirty=False -> PASS
        side, ev_doc, p, _ = self._build_dsp_evidence()
        ev_doc["build_context"]["rust_source_dirty"] = True
        _write_json(p, ev_doc)
        self.assertEqual(eval_case(side, p, sha256_file(p))["status"], "INCOMPARABLE")
        ev_doc["build_context"]["rust_source_dirty"] = False
        ev_doc["build_context"]["working_tree_dirty_non_rust_only"] = True
        _write_json(p, ev_doc)
        self.assertEqual(eval_case(side, p, sha256_file(p))["status"], "PASS")


class AggregateProductionEvidenceTests(unittest.TestCase):
    """RED->GREEN TDD tests for BLK-03: typed aggregate Tournament & Boss Raid export evidence."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _make_tiny_mp4(self, mp4_path: Path, frames: int = 3) -> None:
        wav_p = mp4_path.with_suffix(".tmp.wav")
        _make_pcm16_wav(wav_p, frames * 800, channels=2, amp=2000)
        rgba = bytes((40, 50, 60, 255)) * (1920 * 1080)
        _encode_synthetic_mp4(mp4_path, [rgba] * frames, 1920, 1080, wav_p)
        wav_p.unlink()

    def _build_aggregate_export(
        self,
        export_kind: str = "raid",
        *,
        exe_sha: str | None = None,
        reorder_concat: bool = False,
        corrupt_segment: bool = False,
        remove_segment: bool = False,
        remove_final: bool = False,
        wrong_count: bool = False,
        wrong_evidence_type: str = "aggregate_production_export_evidence",
        bad_manifest_sha: bool = False,
    ) -> tuple[dict, Path, str]:
        exe = exe_sha or ("a" * 64)
        exp_root = self.tmp / f"{export_kind}-export"
        exp_root.mkdir(parents=True, exist_ok=True)
        cfg_path = self.tmp / f"{export_kind}-cfg.json"
        _write_json(cfg_path, {"title": f"Synthetic {export_kind}"})

        if export_kind == "raid":
            seg_specs = [
                ("00_raid_intro.mp4", "raid_intro", None),
                ("01_w1_spotlight.mp4", "spotlight", None),
                ("02_w1_wave.mp4", "wave", {"wave_label": "W1", "final_state_hash": "1" * 64}),
                ("03_raid_finale.mp4", "raid_finale", None),
            ]
            final_name = "raid_final.mp4"
        else:
            seg_specs = [
                ("00_intro_bracket.mp4", "intro_bracket", None),
                ("01_qf1_spotlight.mp4", "spotlight", None),
                ("02_qf1_match.mp4", "match", {"match_label": "QF1", "winner": "demon_katana", "final_state_hash": "2" * 64}),
                ("03_qf1_transition.mp4", "transition", None),
                ("04_champion_podium.mp4", "champion_podium", None),
            ]
            final_name = "tournament_final.mp4"

        seg_manifest_rows = []
        seg_evidence_rows = []
        base_mp4 = self.tmp / "template-seg.mp4"
        if not base_mp4.is_file():
            self._make_tiny_mp4(base_mp4, frames=3)
        base_bytes = base_mp4.read_bytes()

        for fname, kind, extra in seg_specs:
            sp = exp_root / fname
            sp.write_bytes(base_bytes)
            row = {"filename": fname, "kind": kind, "video_duration_secs": 0.05}
            if extra is not None:
                row["wave" if export_kind == "raid" else "match"] = extra
            seg_manifest_rows.append(row)
            seg_evidence_rows.append({"filename": fname, "kind": kind, "bytes": sp.stat().st_size, "sha256": sha256_file(sp)})

        final_p = exp_root / final_name
        total_frames = 3 * len(seg_specs)
        final_template = self.tmp / f"template-final-{total_frames}.mp4"
        if not final_template.is_file():
            self._make_tiny_mp4(final_template, frames=total_frames)
        final_p.write_bytes(final_template.read_bytes())
        total_dur = round(total_frames / 60.0, 6)

        concat_names = [s[0] for s in seg_specs]
        if reorder_concat:
            concat_names[0], concat_names[1] = concat_names[1], concat_names[0]
        concat_p = exp_root / "concat_list.txt"
        concat_p.write_text("\n".join(f"file '{n}'" for n in concat_names) + "\n", encoding="utf-8")
        chapters_p = exp_root / "chapters.txt"
        chapters_p.write_text("00:00 Intro\n", encoding="utf-8")

        if export_kind == "raid":
            res_doc = {"config_hash": "cfg-hash-1", "boss_weapon_id": "executioner_axe",
                       "waves": [{"wave_label": "W1", "final_state_hash": "1" * 64}]}
            man_doc = {
                "config_hash": "cfg-hash-1", "boss_weapon_id": "executioner_axe",
                "waves": res_doc["waves"],
                "long_form": {
                    "concat_list": "concat_list.txt", "chapters": "chapters.txt",
                    "final_video": final_name, "final_video_duration_secs": total_dur,
                    "segments": seg_manifest_rows,
                },
            }
            cov = {"scope": "bounded_smoke_control", "waves_played": 99 if wrong_count else 1,
                   "segment_count": len(seg_specs), "full_length_completed": False,
                   "per_tick_capture_compared": False, "independent_repeatability_verified": False,
                   "limitations": ["bounded smoke"]}
        else:
            res_doc = {"config_hash": "cfg-hash-2", "champion_id": "demon_katana",
                       "matches": [{"match_label": "QF1", "winner": "demon_katana", "final_state_hash": "2" * 64}]}
            man_doc = {
                "config_hash": "cfg-hash-2",
                "long_form": {
                    "concat_list": "concat_list.txt", "chapters": "chapters.txt",
                    "final_video": final_name, "final_video_duration_secs": total_dur,
                    "segments": seg_manifest_rows,
                },
            }
            cov = {"scope": "bounded_smoke_control", "matches_played": 99 if wrong_count else 1,
                   "segment_count": len(seg_specs), "full_length_completed": False,
                   "per_tick_capture_compared": False, "independent_repeatability_verified": False,
                   "limitations": ["bounded smoke"]}

        res_p = exp_root / "results.json"
        man_p = exp_root / "manifest.json"
        _write_json(res_p, res_doc)
        _write_json(man_p, man_doc)

        prov_p = self.tmp / f"{export_kind}-prov.json"
        _write_json(prov_p, {
            "executable_sha256": exe, "source_commit": "1" * 40, "dirty": False,
            "lock_sha256": "b" * 64, "build_profile": "release", "target": "x86_64-pc-windows-msvc",
        })
        inv_p = self.tmp / f"{export_kind}-inv.json"
        _write_json(inv_p, {
            "invocation_id": f"agg-{export_kind}-1",
            "started_at": "2026-12-25T13:20:00Z", "finished_at": "2026-12-25T13:20:10Z",
            "executable_sha256": exe,
            "argv": ["sim-cli.exe", export_kind, "--config", str(cfg_path), "--out-dir", str(exp_root)],
        })

        ev_doc = {
            "evidence_schema_version": 1,
            "evidence_type": wrong_evidence_type,
            "export_kind": export_kind,
            "production_exit_code": 0,
            "provenance": str(prov_p),
            "invocation": str(inv_p),
            "config": {"path": str(cfg_path), "sha256": sha256_file(cfg_path)},
            "export_root": str(exp_root),
            "results_json": {"path": "results.json", "bytes": res_p.stat().st_size, "sha256": sha256_file(res_p)},
            "manifest_json": {"path": "manifest.json", "bytes": man_p.stat().st_size,
                              "sha256": ("0" * 64) if bad_manifest_sha else sha256_file(man_p)},
            "concat_list_txt": {"path": "concat_list.txt", "bytes": concat_p.stat().st_size, "sha256": sha256_file(concat_p)},
            "chapters_txt": {"path": "chapters.txt", "bytes": chapters_p.stat().st_size, "sha256": sha256_file(chapters_p)},
            "final_media": {"path": final_name, "bytes": final_p.stat().st_size, "sha256": sha256_file(final_p)},
            "segments": seg_evidence_rows,
            "coverage": cov,
        }
        ev_p = self.tmp / f"{export_kind}-evidence.json"
        _write_json(ev_p, ev_doc)
        ev_sha = sha256_file(ev_p)

        if corrupt_segment:
            (exp_root / seg_specs[0][0]).write_bytes(b"corrupted-not-mp4")
        if remove_segment:
            (exp_root / seg_specs[0][0]).unlink()
        if remove_final:
            final_p.unlink()

        cand_side = {
            "capture_manifest_sha256": "3" * 64,
            "manifest": {"effective_seed": 76003, "output": {"width": 1080, "height": 1920, "fps": 60},
                         "effective_export_settings": {"audio_routing": "direct_aac"},
                         "result": {"final_state_hash": "4" * 64}},
            "config": {"rules": {"ultimate_mode": "signature"}, "contestants": []},
            "provenance": {"executable_sha256": "a" * 64, "source_commit": "1" * 40, "dirty": False,
                           "lock_sha256": "b" * 64, "build_profile": "release", "target": "x86_64-pc-windows-msvc"},
            "analysis": {},
        }
        return cand_side, ev_p, ev_sha

    def test_valid_tournament_and_raid_aggregate_evidence_pass(self):
        from scripts.av_lab.compare import _acceptance_evidence

        policy = {"acceptance_profile": "integration", "initial_state_policy": "legacy_tick1",
                  "scope": {"kind": "combined", "weapon_id": "executioner_axe"}}
        for kind in ("tournament", "raid"):
            side, ev_p, ev_sha = self._build_aggregate_export(kind)
            checks = []
            _acceptance_evidence({
                "fixture_id": "10-test-raid-w6-1v5",
                "evidence_reports": {
                    kind: {
                        "evidence_type": "aggregate_production_export_evidence",
                        "path": str(ev_p), "evidence_sha256": ev_sha,
                    }
                },
            }, self.tmp, side, side, policy, checks)
            row = {c["id"]: c for c in checks}[kind]
            self.assertEqual(row["status"], "PASS", f"{kind} failed: {row}")
            self.assertEqual(row["evidence_method"], "aggregate_production_export_evidence")
            self.assertFalse(row["per_tick_capture_compared"])
            self.assertFalse(row["independent_repeatability_verified"])

    def test_aggregate_evidence_rejects_all_negative_cases(self):
        from scripts.av_lab.compare import _acceptance_evidence

        policy = {"acceptance_profile": "integration", "initial_state_policy": "legacy_tick1",
                  "scope": {"kind": "combined", "weapon_id": "executioner_axe"}}

        def eval_agg(kind, side, ev_p, ev_sha, declared_type="aggregate_production_export_evidence"):
            checks = []
            _acceptance_evidence({
                "fixture_id": "10-test-raid-w6-1v5",
                "evidence_reports": {kind: {"evidence_type": declared_type, "path": str(ev_p), "evidence_sha256": ev_sha}},
            }, self.tmp, side, side, policy, checks)
            return {c["id"]: c for c in checks}[kind]

        # Wrong evidence type / swapped kind -> INCOMPARABLE
        side, p, s = self._build_aggregate_export("raid", wrong_evidence_type="bogus_type")
        self.assertEqual(eval_agg("raid", side, p, s)["status"], "INCOMPARABLE")
        side, p, s = self._build_aggregate_export("raid")
        self.assertEqual(eval_agg("tournament", side, p, s)["status"], "INCOMPARABLE")

        # Unrelated executable -> INCOMPARABLE
        side, p, s = self._build_aggregate_export("raid", exe_sha="f" * 64)
        self.assertEqual(eval_agg("raid", side, p, s)["status"], "INCOMPARABLE")

        # Invalid manifest digest -> artifact_integrity FAIL
        side, p, s = self._build_aggregate_export("raid", bad_manifest_sha=True)
        self.assertEqual((eval_agg("raid", side, p, s)["group"], eval_agg("raid", side, p, s)["status"]),
                         ("artifact_integrity", "FAIL"))

        # Missing segment / corrupted segment / missing final media -> artifact_integrity FAIL
        for kw in ({"remove_segment": True}, {"corrupt_segment": True}, {"remove_final": True}):
            side, p, s = self._build_aggregate_export("raid", **kw)
            row = eval_agg("raid", side, p, s)
            self.assertEqual((row["group"], row["status"]), ("artifact_integrity", "FAIL"), f"kw={kw} row={row}")

        # Reordered concat list / wrong wave count -> FAIL
        for kw in ({"reorder_concat": True}, {"wrong_count": True}):
            side, p, s = self._build_aggregate_export("raid", **kw)
            row = eval_agg("raid", side, p, s)
            self.assertEqual(row["status"], "FAIL", f"kw={kw} row={row}")

        # Failed decode on a segment whose declared SHA-256 matches the corrupt payload -> FAIL (decode catches it!)
        side, p, _ = self._build_aggregate_export("raid")
        ev_doc = json.loads(p.read_bytes())
        bad_seg = Path(ev_doc["export_root"]) / ev_doc["segments"][0]["filename"]
        bad_seg.write_bytes(b"corrupted-mp4-bytes-with-matching-sha")
        ev_doc["segments"][0]["bytes"] = bad_seg.stat().st_size
        ev_doc["segments"][0]["sha256"] = sha256_file(bad_seg)
        _write_json(p, ev_doc)
        row_dec = eval_agg("raid", side, p, sha256_file(p))
        self.assertEqual(row_dec["status"], "FAIL")
        self.assertIn("decode", (row_dec.get("reason") or "").lower())

        # Unrelated PASS comparator report passed as aggregate evidence -> INCOMPARABLE
        unrelated_dir = self.tmp / "unrelated-pass-pkg"
        unrelated_dir.mkdir()
        pkg = Package(unrelated_dir, 2 * 1024 * 1024)
        pkg.json("engineering-gates.json", {"checks": [{"id": "source_graph", "group": "artifact_integrity", "status": "PASS", "required": True}]})
        pkg.seal({
            "kind": "fixture", "fixture_id": "unrelated", "comparison_mode": "cross_version",
            "package_status": "COMPLETE", "exit_code": 0,
            "statuses": {g: ("PASS" if g == "artifact_integrity" else "NOT_EVALUATED") for g in (
                "artifact_integrity", "input_comparability", "engineering_invariants",
                "candidate_repeatability", "authorized_change_scope", "objective_artistic_targets", "human_artistic_review",
            )},
        })
        unrel_man = unrelated_dir / "comparison-manifest.json"
        row_unrel = eval_agg("raid", side, unrel_man, sha256_file(unrel_man))
        self.assertEqual(row_unrel["status"], "INCOMPARABLE")

        # Misplaced aggregate evidence_type on a non-aggregate gate (final_ko) -> INCOMPARABLE
        checks_mis = []
        side_ok, p_ok, s_ok = self._build_aggregate_export("raid")
        _acceptance_evidence({
            "fixture_id": "10-test-raid-w6-1v5",
            "evidence_reports": {"final_ko": {"evidence_type": "aggregate_production_export_evidence", "path": str(p_ok), "evidence_sha256": s_ok}},
        }, self.tmp, side_ok, side_ok, policy, checks_mis)
        self.assertEqual({c["id"]: c for c in checks_mis}["final_ko"]["status"], "INCOMPARABLE")


class M70f4ReviewHardeningTests(unittest.TestCase):
    """RED->GREEN TDD tests covering Senior Code Review findings C1-C4, I1-I5, M1-M3."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_c1_c3_i2_m2_dsp_evidence_hardening(self):
        from scripts.av_lab.comparison_gates import validate_dsp_release_test_evidence

        helper = DspReleaseTestEvidenceTests()
        helper.tmp = self.tmp

        # C1: verify_on_disk=False must NOT bypass missing test binary check
        side, ev_doc, ev_p, _ = helper._build_dsp_evidence()
        missing_bin = self.tmp / "nonexistent-bin.exe"
        ev_doc["tests"][0]["test_executable"] = {
            "path": str(missing_bin), "bytes": 123, "sha256": "e" * 64, "verify_on_disk": False,
        }
        _write_json(ev_p, ev_doc)
        res = validate_dsp_release_test_evidence({"path": str(ev_p), "evidence_sha256": sha256_file(ev_p)}, self.tmp, side)
        self.assertEqual((res[0]["group"], res[0]["status"]), ("artifact_integrity", "FAIL"))

        # C3: sparse cand_prov missing rustc/lock_sha256/dirty or debug build_profile -> INCOMPARABLE
        side, ev_doc, ev_p, ev_sha = helper._build_dsp_evidence()
        for bad_prov in (
            {k: v for k, v in side["provenance"].items() if k != "rustc"},
            {k: v for k, v in side["provenance"].items() if k != "lock_sha256"},
            {k: v for k, v in side["provenance"].items() if k != "dirty"},
            {**side["provenance"], "build_profile": "debug"},
        ):
            res = validate_dsp_release_test_evidence(
                {"path": str(ev_p), "evidence_sha256": ev_sha}, self.tmp, {**side, "provenance": bad_prov},
            )
            self.assertEqual(res[0]["status"], "INCOMPARABLE", f"failed to reject bad_prov={bad_prov}")

        # I2.1: multi-summary log (ok then FAILED) -> FAIL
        side, ev_doc, ev_p, _ = helper._build_dsp_evidence()
        lp = Path(ev_doc["tests"][0]["log"]["path"])
        lp.write_text(lp.read_text(encoding="utf-8") + "\ntest result: FAILED. 0 passed; 1 failed; 0 ignored;\n", encoding="utf-8")
        ev_doc["tests"][0]["log"]["bytes"] = lp.stat().st_size
        ev_doc["tests"][0]["log"]["sha256"] = sha256_file(lp)
        _write_json(ev_p, ev_doc)
        res = validate_dsp_release_test_evidence({"path": str(ev_p), "evidence_sha256": sha256_file(ev_p)}, self.tmp, side)
        self.assertEqual(res[0]["status"], "FAIL")

        # I2.2: unanchored substring "test <id> ... ok" inside comment -> FAIL
        side, ev_doc, ev_p, _ = helper._build_dsp_evidence()
        tid = ev_doc["tests"][0]["test_id"]
        lp = Path(ev_doc["tests"][0]["log"]["path"])
        lp.write_text(lp.read_text(encoding="utf-8").replace(f"test {tid} ... ok", f"note: test {tid} ... ok fake"), encoding="utf-8")
        ev_doc["tests"][0]["log"]["bytes"] = lp.stat().st_size
        ev_doc["tests"][0]["log"]["sha256"] = sha256_file(lp)
        _write_json(ev_p, ev_doc)
        res = validate_dsp_release_test_evidence({"path": str(ev_p), "evidence_sha256": sha256_file(ev_p)}, self.tmp, side)
        self.assertEqual(res[0]["status"], "FAIL")

        # I2.3: bool as int (exit_code=False or executed_passed_count=True) -> FAIL/INCOMPARABLE
        side, ev_doc, ev_p, _ = helper._build_dsp_evidence()
        ev_doc["tests"][0]["exit_code"] = False
        _write_json(ev_p, ev_doc)
        res = validate_dsp_release_test_evidence({"path": str(ev_p), "evidence_sha256": sha256_file(ev_p)}, self.tmp, side)
        self.assertNotEqual(res[0]["status"], "PASS")

        # I2.4: --no-run in argv or unrelated binary name not in Running line -> INCOMPARABLE
        side, ev_doc, ev_p, _ = helper._build_dsp_evidence()
        ev_doc["tests"][0]["argv"].append("--no-run")
        _write_json(ev_p, ev_doc)
        res = validate_dsp_release_test_evidence({"path": str(ev_p), "evidence_sha256": sha256_file(ev_p)}, self.tmp, side)
        self.assertEqual(res[0]["status"], "INCOMPARABLE")

        side, ev_doc, ev_p, _ = helper._build_dsp_evidence()
        fake_bin = self.tmp / "totally-unrelated.exe"
        fake_bin.write_bytes(b"unrelated-binary")
        ev_doc["tests"][0]["test_executable"] = {"path": str(fake_bin), "bytes": fake_bin.stat().st_size, "sha256": sha256_file(fake_bin)}
        _write_json(ev_p, ev_doc)
        res = validate_dsp_release_test_evidence({"path": str(ev_p), "evidence_sha256": sha256_file(ev_p)}, self.tmp, side)
        self.assertEqual(res[0]["status"], "INCOMPARABLE")

        # M2: dirty=True + rust_source_dirty=False without working_tree_dirty_non_rust_only=True -> INCOMPARABLE
        side, ev_doc, ev_p, _ = helper._build_dsp_evidence()
        ev_doc["build_context"]["dirty"] = True
        ev_doc["build_context"]["rust_source_dirty"] = False
        _write_json(ev_p, ev_doc)
        res = validate_dsp_release_test_evidence({"path": str(ev_p), "evidence_sha256": sha256_file(ev_p)}, self.tmp, side)
        self.assertEqual(res[0]["status"], "INCOMPARABLE")
        ev_doc["build_context"]["working_tree_dirty_non_rust_only"] = True
        _write_json(ev_p, ev_doc)
        res_ok = validate_dsp_release_test_evidence({"path": str(ev_p), "evidence_sha256": sha256_file(ev_p)}, self.tmp, side)
        self.assertEqual(res_ok[0]["status"], "PASS")
        self.assertIs(res_ok[0]["rust_source_dirty"], False)
        self.assertIs(res_ok[0]["working_tree_dirty_non_rust_only"], True)

    def test_c2_c3_c4_i3_i4_aggregate_evidence_hardening(self):
        from scripts.av_lab.comparison_gates import validate_aggregate_export_evidence
        from unittest import mock
        from scripts.av_lab.comparison_inputs import Unavailable

        helper = AggregateProductionEvidenceTests()
        helper.tmp = self.tmp

        # C2: malformed non-dict elements in man_segs / checksums.json / wave must NOT crash with AttributeError
        side, ev_p, _ = helper._build_aggregate_export("raid")
        ev_doc = json.loads(ev_p.read_bytes())
        exp_root = Path(ev_doc["export_root"])
        man_p = exp_root / "manifest.json"
        man_doc = json.loads(man_p.read_bytes())
        man_doc["long_form"]["segments"] = [123]
        _write_json(man_p, man_doc)
        ev_doc["manifest_json"]["bytes"] = man_p.stat().st_size
        ev_doc["manifest_json"]["sha256"] = sha256_file(man_p)
        _write_json(ev_p, ev_doc)
        row = validate_aggregate_export_evidence("raid", {"path": str(ev_p), "evidence_sha256": sha256_file(ev_p)}, self.tmp, side)
        self.assertEqual(row["status"], "FAIL")

        side, ev_p, _ = helper._build_aggregate_export("raid")
        ev_doc = json.loads(ev_p.read_bytes())
        exp_root = Path(ev_doc["export_root"])
        chk_p = exp_root / "checksums.json"
        _write_json(chk_p, {"results.json": 123})
        row = validate_aggregate_export_evidence("raid", {"path": str(ev_p), "evidence_sha256": sha256_file(ev_p)}, self.tmp, side)
        chk_p.unlink()
        self.assertEqual((row["group"], row["status"]), ("artifact_integrity", "FAIL"))

        # C3: candidate build_profile != release -> INCOMPARABLE
        side, ev_p, ev_sha = helper._build_aggregate_export("raid")
        row = validate_aggregate_export_evidence(
            "raid", {"path": str(ev_p), "evidence_sha256": ev_sha}, self.tmp,
            {**side, "provenance": {**side["provenance"], "build_profile": "debug"}},
        )
        self.assertEqual(row["status"], "INCOMPARABLE")

        # C4.1: final_media duration mismatch vs segment sum (0.50s vs 0.20s -> > 0.25s drift) -> FAIL
        side, ev_p, _ = helper._build_aggregate_export("raid")
        ev_doc = json.loads(ev_p.read_bytes())
        exp_root = Path(ev_doc["export_root"])
        short_final = exp_root / "raid_final.mp4"
        helper._make_tiny_mp4(short_final, frames=30)
        man_p = exp_root / "manifest.json"
        man_doc = json.loads(man_p.read_bytes())
        man_doc["long_form"]["final_video_duration_secs"] = 0.50
        _write_json(man_p, man_doc)
        ev_doc["manifest_json"] = {"path": "manifest.json", "bytes": man_p.stat().st_size, "sha256": sha256_file(man_p)}
        ev_doc["final_media"] = {"path": "raid_final.mp4", "bytes": short_final.stat().st_size, "sha256": sha256_file(short_final)}
        _write_json(ev_p, ev_doc)
        row = validate_aggregate_export_evidence("raid", {"path": str(ev_p), "evidence_sha256": sha256_file(ev_p)}, self.tmp, side)
        self.assertEqual(row["status"], "FAIL")

        # C4.2: missing/string final_video_duration_secs -> FAIL without TypeError
        side, ev_p, _ = helper._build_aggregate_export("raid")
        ev_doc = json.loads(ev_p.read_bytes())
        man_p = Path(ev_doc["export_root"]) / "manifest.json"
        man_doc = json.loads(man_p.read_bytes())
        man_doc["long_form"]["final_video_duration_secs"] = "not-a-number"
        _write_json(man_p, man_doc)
        ev_doc["manifest_json"] = {"path": "manifest.json", "bytes": man_p.stat().st_size, "sha256": sha256_file(man_p)}
        _write_json(ev_p, ev_doc)
        row = validate_aggregate_export_evidence("raid", {"path": str(ev_p), "evidence_sha256": sha256_file(ev_p)}, self.tmp, side)
        self.assertEqual(row["status"], "FAIL")

        # C4.3: inspect_aggregate_mp4 rejects audio/video duration mismatch (truncated audio)
        from scripts.av_lab.comparison_media import MediaContractError, inspect_aggregate_mp4
        bad_av = self.tmp / "truncated-audio.mp4"
        wav_short = self.tmp / "short.wav"
        _make_pcm16_wav(wav_short, 800 * 3, channels=2, amp=2000)  # 0.05s audio
        rgba = bytes((40, 50, 60, 255)) * (1920 * 1080)
        _encode_synthetic_mp4(bad_av, [rgba] * 30, 1920, 1080, wav_short)  # 0.50s video vs 0.05s audio
        with self.assertRaises(MediaContractError):
            inspect_aggregate_mp4(bad_av, expected_width=1920, expected_height=1080, expected_duration_secs=0.50, duration_tolerance_secs=0.25)

        # I3: Unavailable during media decode maps to NOT_EVALUATED (exit 3), not FAIL (exit 1)
        side, ev_p, ev_sha = helper._build_aggregate_export("raid")
        with mock.patch("scripts.av_lab.comparison_media.inspect_aggregate_mp4", side_effect=Unavailable("timeout")):
            row = validate_aggregate_export_evidence("raid", {"path": str(ev_p), "evidence_sha256": ev_sha}, self.tmp, side)
        self.assertEqual(row["status"], "NOT_EVALUATED")

        # I4: full_length_completed=True with --max-ticks in argv -> FAIL; invalid UTF-8 chapters.txt -> artifact_integrity FAIL
        side, ev_p, _ = helper._build_aggregate_export("raid")
        ev_doc = json.loads(ev_p.read_bytes())
        inv_p = Path(ev_doc["invocation"])
        inv_doc = json.loads(inv_p.read_bytes())
        inv_doc["argv"].extend(["--max-ticks", "120"])
        _write_json(inv_p, inv_doc)
        ev_doc["coverage"]["full_length_completed"] = True
        _write_json(ev_p, ev_doc)
        row = validate_aggregate_export_evidence("raid", {"path": str(ev_p), "evidence_sha256": sha256_file(ev_p)}, self.tmp, side)
        self.assertEqual(row["status"], "FAIL")

        side, ev_p, _ = helper._build_aggregate_export("raid")
        ev_doc = json.loads(ev_p.read_bytes())
        chap_p = Path(ev_doc["export_root"]) / "chapters.txt"
        chap_p.write_bytes(b"\xff\xfe\xff\xff")
        ev_doc["chapters_txt"] = {"path": "chapters.txt", "bytes": chap_p.stat().st_size, "sha256": sha256_file(chap_p)}
        _write_json(ev_p, ev_doc)
        row = validate_aggregate_export_evidence("raid", {"path": str(ev_p), "evidence_sha256": sha256_file(ev_p)}, self.tmp, side)
        self.assertEqual((row["group"], row["status"]), ("artifact_integrity", "FAIL"))

    def test_i1_i5_m1_m3_near_max_ticks_ko_protected_paths_and_source_safety(self):
        from scripts.av_lab.compare import _protected, _source
        from scripts.av_lab.comparison_gates import compare_engineering

        # I1: Near-max_ticks Final KO (ko_src=95 + post_ko_ticks=5 >= max_ticks=100, observed=4) -> PASS
        side_near = FinalKoResultHashTests._make_side(
            pre_ko_ticks=96, post_ko_ticks=4, configured_post_ko_ticks=5, final_ko=True,
        )
        side_near["manifest"]["effective_export_settings"]["max_ticks"] = 100
        checks_near = {c["id"]: c for c in compare_engineering(side_near, side_near, {"initial_state_policy": "legacy_tick1"})}
        self.assertEqual(checks_near["baseline_timeline"]["status"], "PASS", checks_near["baseline_timeline"])
        self.assertTrue(checks_near["baseline_timeline"]["result_hash_anchor"]["near_max_ticks_tail_shortfall"])

        # Same shortfall when NOT near max_ticks (max_ticks=500) must STILL FAIL
        side_bad = {**side_near, "manifest": {**side_near["manifest"], "effective_export_settings": {**side_near["manifest"]["effective_export_settings"], "max_ticks": 500}}}
        checks_bad = {c["id"]: c for c in compare_engineering(side_bad, side_bad, {"initial_state_policy": "legacy_tick1"})}
        self.assertEqual(checks_bad["baseline_timeline"]["status"], "FAIL")

        # I5: _protected includes DSP test_executable and aggregate config
        agg_helper = AggregateProductionEvidenceTests()
        agg_helper.tmp = self.tmp
        _, agg_ev_p, _ = agg_helper._build_aggregate_export("raid")
        agg_doc = json.loads(agg_ev_p.read_bytes())
        dsp_helper = DspReleaseTestEvidenceTests()
        dsp_helper.tmp = self.tmp
        _, dsp_doc, dsp_ev_p, _ = dsp_helper._build_dsp_evidence()
        prot = _protected([(
            {"evidence_reports": {
                "raid": {"evidence_type": "aggregate_production_export_evidence", "path": str(agg_ev_p)},
                "dsp_observer": {"evidence_type": "dsp_observer_release_test_evidence", "path": str(dsp_ev_p)},
            }},
            self.tmp, None,
        )])
        self.assertIn(Path(agg_doc["config"]["path"]).resolve(), prot)
        self.assertIn(Path(dsp_doc["tests"][0]["test_executable"]["path"]).resolve(), prot)

        # M1: _source handles malformed last simulation row without KeyError
        cap_dir = self.tmp / "src-safe" / "capture"
        cap_dir.mkdir(parents=True)
        _write_json(cap_dir / "manifest.json", {"capture_schema_version": 1})
        vid = self.tmp / "src-safe" / "video.mp4"
        vid.write_bytes(b"v")
        src = _source({
            "root": self.tmp / "src-safe", "capture": cap_dir, "video": vid,
            "manifest": {"capture_schema_version": 1, "output": {"width": 1080, "height": 1920, "fps": 60},
                         "result": {"final_state_hash": "a" * 64}},
            "config": {"contestants": []}, "presentation": [], "simulation": [{"bad": 1}],
            "provenance": {},
        })
        self.assertIsNone(src["terminal_simulation_state_hash"])
        self.assertIsNone(src["terminal_simulation_tick"])
