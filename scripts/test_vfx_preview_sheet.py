"""Focused Level 1 tests for VFX preview sheet, motion strip, and publication contract."""

import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from PIL import Image

import vfx_preview_sheet as sheet


class PreviewSheetTests(unittest.TestCase):
    def test_decode_exact_frame_from_lossless_video(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
            for index, color in enumerate(colors):
                Image.new("RGB", (32, 24), color).save(directory / f"{index:02}.png")
            video = directory / "test.mkv"
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-framerate",
                    "60",
                    "-i",
                    str(directory / "%02d.png"),
                    "-c:v",
                    "ffv1",
                    str(video),
                ],
                check=True,
            )
            self.assertEqual(
                sheet.decode_frame(video, 1).getpixel((0, 0)), (0, 255, 0, 255)
            )

    def test_phase_anchors_include_pre_activation_anticipation_release_cast_end_and_hold_shatter(self):
        manifest = {
            "coverage": {
                "first_global_frame": 10,
                "last_global_frame": 45,
                "activation_frame": 15,
                "first_visible_effect_frame": 15,
                "effect_last_frame": 35,
            }
        }
        metadata = {}
        for f in range(10, 46):
            info = {
                "tick": f + 1,
                "source_index": f,
                "presentation_kind": "base",
                "subframe": 0,
                "interpolation_alpha": None,
                "context_events": [],
            }
            if 15 <= f <= 19:
                info.update({"phase": "telegraph", "step_index": 0, "empowered": False})
            elif 20 <= f <= 29:
                info.update({"phase": "active", "step_index": f - 19, "empowered": False})
            elif 30 <= f <= 35:
                info.update({"phase": "detonate", "step_index": 10, "empowered": True})
            if f in (25, 26):
                info["presentation_kind"] = "pre_shatter_hold"
            elif f == 27:
                info["presentation_kind"] = "shatter"
            if f == 22:
                info["context_events"] = [
                    {"kind": "impact", "original_event_ordinal": 0, "occurrence_attribution": None}
                ]
            metadata[f] = info

        anchors, release, impact, pre_avail = sheet.phase_anchors(manifest, metadata)
        self.assertTrue(pre_avail)
        self.assertEqual(release, 20)
        self.assertEqual(impact, 22)
        for expected in (10, 14, 15, 19, 20, 22, 25, 27, 30, 35, 45):
            self.assertIn(expected, anchors)

    def test_motion_strip_falls_back_to_context_impact_or_unobserved(self):
        manifest = {"coverage": {"first_global_frame": 5, "last_global_frame": 20}}
        frames, caption, center = sheet.motion_strip_plan(manifest, None, 12)
        self.assertEqual((caption, center), ("context_impact", 12))
        self.assertEqual(frames, [10, 11, 12, 13, 14])

        frames2, caption2, center2 = sheet.motion_strip_plan(manifest, None, None)
        self.assertEqual((caption2, center2), ("no_observed_release_or_impact", 5))
        self.assertEqual(frames2, [5, 6, 7])

    def test_tile_dimensions_preserve_aspect_for_portrait_and_landscape(self):
        self.assertEqual(sheet.tile_dimensions_for_aspect("Vertical9x16"), (270, 480))
        self.assertEqual(sheet.tile_dimensions_for_aspect("Widescreen16x9"), (480, 270))

    def test_publish_enforces_quota_and_rejects_stale_part(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            stale = directory / "artifact.png.part"
            stale.write_bytes(b"stale")
            with self.assertRaises(FileExistsError):
                sheet.publish(directory, Path("artifact.png"), b"new")
            self.assertEqual(stale.read_bytes(), b"stale")

            with self.assertRaises(ValueError):
                sheet.publish(
                    directory,
                    Path("too_big.json"),
                    b"x" * 64,
                    quota=100,
                    reserve=60,
                )
            self.assertFalse((directory / "too_big.json").exists())
            self.assertFalse((directory / "too_big.json.part").exists())

            info = sheet.publish(directory, Path("ok.json"), b'{"ok":true}', quota=1024, reserve=64)
            self.assertEqual(info["path"], "ok.json")
            self.assertEqual(info["bytes"], 11)
            self.assertTrue((directory / "ok.json").is_file())
            self.assertFalse((directory / "ok.json.part").exists())

    def test_png_bytes_round_trips_losslessly(self):
        img = Image.new("RGBA", (8, 6), (217, 155, 78, 255))
        raw_png = sheet.png_bytes(img)
        with Image.open(io.BytesIO(raw_png)) as decoded:
            self.assertEqual(decoded.size, (8, 6))
            self.assertEqual(decoded.getpixel((0, 0)), (217, 155, 78, 255))

    def test_make_sheet_uses_design_tokens_and_labels_raw_vs_h264(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "frames").mkdir()
            # Build a 4-frame 16:9 test video (64x36 scaled check via make_sheet directly)
            for idx, rgb in enumerate([(200, 40, 40), (40, 200, 40), (40, 40, 200), (200, 200, 40)]):
                Image.new("RGB", (64, 36), rgb).save(directory / f"f{idx:02}.png")
            video = directory / "match.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-framerate",
                    "60",
                    "-i",
                    str(directory / "f%02d.png"),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(video),
                ],
                check=True,
            )
            raw_rgba = Image.new("RGBA", (64, 36), (200, 40, 40, 255)).tobytes()
            raw_path = directory / "frames" / "match-00000000.rgba"
            raw_path.write_bytes(raw_rgba)
            manifest = {
                "aspect": "Widescreen16x9",
                "selection": {
                    "runner_id": "dragon_slayer",
                    "role": "normal",
                    "activation_ordinal": 1,
                    "signature_kind": "seismic_cleave",
                    "empowered_at_activation": False,
                    "empowered_any": False,
                },
                "coverage": {"first_global_frame": 0, "last_global_frame": 3},
                "layers": {"view": "match", "owner_projectiles": False, "global_fx": False},
                "current_match": {
                    "path": "match.mp4",
                    "frames": [
                        {
                            "path": "frames/match-00000000.rgba",
                            "output_frame": 0,
                            "width": 64,
                            "height": 36,
                            "sha256": sheet.sha256(raw_rgba),
                        }
                    ],
                },
                "diagnostic": None,
            }
            metadata = {
                0: {"tick": 1, "phase": "telegraph", "step_index": 0, "empowered": False, "presentation_kind": "base", "subframe": 0, "context_events": []},
                2: {"tick": 3, "phase": "active", "step_index": 1, "empowered": False, "presentation_kind": "base", "subframe": 0, "context_events": [{"kind": "impact", "original_event_ordinal": 0, "occurrence_attribution": None}]},
            }
            result = sheet.make_sheet(
                directory, manifest, metadata, [0, 2], "contact-sheet.png", "phase", False
            )
            self.assertEqual(result["tiles"][0]["pixel_source"], "raw_rgba")
            self.assertEqual(result["tiles"][1]["pixel_source"], "decoded_h264")
            with Image.open(directory / "contact-sheet.png") as rendered:
                # Top-left header uses DESIGN.md surface-elevated (#1E2229)
                self.assertEqual(rendered.getpixel((0, 0)), sheet.COLOR_SURFACE_ELEVATED)
                # Sheet width matches 2 landscape columns (480 + 12 = 492 per col -> 984)
                self.assertEqual(rendered.width, (480 + 12) * 2)


if __name__ == "__main__":
    unittest.main()
