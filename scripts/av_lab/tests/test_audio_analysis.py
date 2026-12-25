"""Level 1 deterministic numerical & integration tests for M7.0D audio analyzer."""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _build_wav_bytes(
    *,
    sample_rate: int,
    channels: int,
    sample_format: str,
    payload: bytes,
    layout: str = "standard",
) -> bytes:
    """Construct exact RIFF/WAVE bytes across multiple known chunk layouts."""
    if sample_format == "pcm_s16le":
        bits = 16
        fmt_tag = 1
        subformat_guid = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
    elif sample_format == "pcm_f32le":
        bits = 32
        fmt_tag = 3
        subformat_guid = b"\x03\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
    else:
        raise ValueError(f"unsupported test format {sample_format}")

    block_align = channels * (bits // 8)
    byte_rate = sample_rate * block_align
    n_frames = len(payload) // block_align

    def chunk(cid: bytes, data: bytes) -> bytes:
        pad = b"\x00" if (len(data) & 1) else b""
        return cid + struct.pack("<I", len(data)) + data + pad

    parts: list[bytes] = []
    if layout == "standard":
        fmt_body = struct.pack(
            "<HHIIHH", fmt_tag, channels, sample_rate, byte_rate, block_align, bits
        )
        parts.append(chunk(b"fmt ", fmt_body))
        parts.append(chunk(b"data", payload))
    elif layout == "extensible":
        channel_mask = 0x4 if channels == 1 else 0x3
        fmt_body = (
            struct.pack(
                "<HHIIHHHH",
                0xFFFE,
                channels,
                sample_rate,
                byte_rate,
                block_align,
                bits,
                22,
                bits,
            )
            + struct.pack("<I", channel_mask)
            + subformat_guid
        )
        parts.append(chunk(b"fmt ", fmt_body))
        parts.append(chunk(b"data", payload))
    elif layout == "fact":
        fmt_body = struct.pack(
            "<HHIIHHH", fmt_tag, channels, sample_rate, byte_rate, block_align, bits, 0
        )
        parts.append(chunk(b"fmt ", fmt_body))
        parts.append(chunk(b"fact", struct.pack("<I", n_frames)))
        parts.append(chunk(b"data", payload))
    elif layout == "junk_list":
        fmt_body = struct.pack(
            "<HHIIHH", fmt_tag, channels, sample_rate, byte_rate, block_align, bits
        )
        parts.append(chunk(b"JUNK", b"\x00" * 24))
        parts.append(chunk(b"fmt ", fmt_body))
        parts.append(chunk(b"LIST", b"INFO" + chunk(b"ISFT", b"kurok2d-test\x00\x00")))
        parts.append(chunk(b"data", payload))
    else:
        raise ValueError(f"unknown layout {layout}")

    body = b"WAVE" + b"".join(parts)
    return b"RIFF" + struct.pack("<I", len(body)) + body


class TestCP1WavIoAndSafety(unittest.TestCase):
    """CP1: Lossless WAV loading, RIFF chunk layouts, path safety, atomic publication."""

    def test_fixture18_riff_chunk_layout_variations_preserve_pcm_and_hashes(self):
        from scripts.av_lab.wav_io import load_wav_lossless

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pcm_i16 = np.array([0, 16384, -16384, 32767, -32768, 1234], dtype="<i2")
            payload_i16 = pcm_i16.tobytes()
            expected_sha_i16 = hashlib.sha256(payload_i16).hexdigest()

            p_std = root / "std_i16.wav"
            p_std.write_bytes(
                _build_wav_bytes(
                    sample_rate=48000,
                    channels=2,
                    sample_format="pcm_s16le",
                    payload=payload_i16,
                    layout="standard",
                )
            )
            p_junk = root / "junk_list_i16.wav"
            p_junk.write_bytes(
                _build_wav_bytes(
                    sample_rate=48000,
                    channels=2,
                    sample_format="pcm_s16le",
                    payload=payload_i16,
                    layout="junk_list",
                )
            )

            w_std = load_wav_lossless(p_std)
            w_junk = load_wav_lossless(p_junk)
            self.assertEqual(w_std.data_chunk_offset, 44)
            self.assertGreater(w_junk.data_chunk_offset, 44)
            self.assertEqual(w_std.sha256_pcm, expected_sha_i16)
            self.assertEqual(w_junk.sha256_pcm, expected_sha_i16)
            self.assertNotEqual(w_std.sha256_file, w_junk.sha256_file)
            np.testing.assert_array_equal(w_std.raw_int, w_junk.raw_int)
            np.testing.assert_array_equal(w_std.samples_f64, w_junk.samples_f64)
            self.assertEqual(w_std.sample_frames, 3)
            self.assertEqual(w_std.channels, 2)
            # Raw int16 preserves +32767 and -32768 exactly
            self.assertEqual(int(w_std.raw_int[1, 1]), 32767)
            self.assertEqual(int(w_std.raw_int[2, 0]), -32768)

            pcm_f32 = np.array([0.0, 2.5, -3.25, 0.5], dtype="<f4")
            payload_f32 = pcm_f32.tobytes()
            expected_sha_f32 = hashlib.sha256(payload_f32).hexdigest()

            p_ext = root / "ext_f32.wav"
            p_ext.write_bytes(
                _build_wav_bytes(
                    sample_rate=48000,
                    channels=1,
                    sample_format="pcm_f32le",
                    payload=payload_f32,
                    layout="extensible",
                )
            )
            p_fact = root / "fact_f32.wav"
            p_fact.write_bytes(
                _build_wav_bytes(
                    sample_rate=48000,
                    channels=1,
                    sample_format="pcm_f32le",
                    payload=payload_f32,
                    layout="fact",
                )
            )
            w_ext = load_wav_lossless(p_ext)
            w_fact = load_wav_lossless(p_fact)
            self.assertEqual(w_ext.data_chunk_offset, 68)
            self.assertEqual(w_fact.data_chunk_offset, 58)
            self.assertEqual(w_ext.wav_format_tag, 0xFFFE)
            self.assertEqual(w_fact.wav_format_tag, 3)
            self.assertEqual(w_ext.sha256_pcm, expected_sha_f32)
            self.assertEqual(w_fact.sha256_pcm, expected_sha_f32)
            np.testing.assert_array_equal(w_ext.samples_f64, w_fact.samples_f64)
            # Float32 over-range values > 1.0 preserved unclipped
            self.assertAlmostEqual(float(w_ext.samples_f64[1, 0]), 2.5, places=6)
            self.assertAlmostEqual(float(w_ext.samples_f64[2, 0]), -3.25, places=6)

    def test_fixture15_non_finite_float32_and_corrupt_wav(self):
        from scripts.av_lab.wav_io import WavFormatError, load_wav_lossless

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arr = np.array([0.25, np.nan, np.inf, -np.inf], dtype="<f4")
            p_nf = root / "nonfinite.wav"
            p_nf.write_bytes(
                _build_wav_bytes(
                    sample_rate=48000,
                    channels=1,
                    sample_format="pcm_f32le",
                    payload=arr.tobytes(),
                    layout="extensible",
                )
            )
            w_nf = load_wav_lossless(p_nf)
            self.assertEqual(w_nf.sample_frames, 4)
            self.assertTrue(math.isnan(float(w_nf.samples_f64[1, 0])))
            self.assertTrue(math.isinf(float(w_nf.samples_f64[2, 0])))
            self.assertTrue(math.isinf(float(w_nf.samples_f64[3, 0])))

            p_bad = root / "corrupt.wav"
            p_bad.write_bytes(b"NOT_A_RIFF_FILE_1234567890")
            with self.assertRaises(WavFormatError):
                load_wav_lossless(p_bad)

            p_trunc = root / "truncated.wav"
            p_trunc.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00")
            with self.assertRaises(WavFormatError):
                load_wav_lossless(p_trunc)

    def test_safe_relative_path_and_protected_output_guards(self):
        from scripts.av_lab.wav_io import (
            PathSafetyError,
            resolve_safe_relative_path,
            validate_and_create_output_dir,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "pkg"
            pkg.mkdir()
            good = pkg / "stems" / "ult_bus.wav"
            good.parent.mkdir()
            good.write_bytes(b"ok")

            self.assertEqual(
                resolve_safe_relative_path(pkg, "stems/ult_bus.wav"),
                good.resolve(),
            )
            with self.assertRaises(PathSafetyError):
                resolve_safe_relative_path(pkg, "../escape.wav")
            with self.assertRaises(PathSafetyError):
                resolve_safe_relative_path(pkg, str(good))

            # Reject existing output dir (no overwrite)
            existing = root / "existing_out"
            existing.mkdir()
            with self.assertRaises(PathSafetyError):
                validate_and_create_output_dir(existing, protected_roots=[pkg])

            # Reject output dir inside protected root
            with self.assertRaises(PathSafetyError):
                validate_and_create_output_dir(pkg / "nested_out", protected_roots=[pkg])

            # Reject output dir inside immutable repo corpora
            with self.assertRaises(PathSafetyError):
                validate_and_create_output_dir(
                    REPO_ROOT / "out" / "sfx-preview-demo" / "m7.0c" / "illegal-analysis",
                    protected_roots=[],
                )

            # Create fresh exclusive dir successfully
            fresh = root / "fresh_out"
            created = validate_and_create_output_dir(fresh, protected_roots=[pkg])
            self.assertTrue(created.is_dir())

    def test_exclusive_publish_hardlink_and_strict_json(self):
        from scripts.av_lab.wav_io import dump_strict_json, publish_bytes_exclusive

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stale = root / "metrics.json.part"
            stale.write_bytes(b"stale")
            with self.assertRaises(FileExistsError):
                publish_bytes_exclusive(root, Path("metrics.json"), b"{}")
            self.assertEqual(stale.read_bytes(), b"stale")

            rec = publish_bytes_exclusive(root, Path("sub/test.json"), b'{"ok":true}')
            self.assertEqual(rec["path"], "sub/test.json")
            self.assertEqual(rec["bytes"], 11)
            self.assertTrue((root / "sub" / "test.json").is_file())
            self.assertFalse((root / "sub" / "test.json.part").exists())

            with self.assertRaises(ValueError):
                dump_strict_json({"bad": float("nan")})
            with self.assertRaises(ValueError):
                dump_strict_json({"bad": float("inf")})
            self.assertEqual(json.loads(dump_strict_json({"x": None})), {"x": None})


def _make_wav_data(
    samples: np.ndarray,
    *,
    sample_rate: int = 48000,
    sample_format: str = "pcm_f32le",
    layout: str = "extensible",
    tmp_dir: Path,
    name: str = "test.wav",
):
    from scripts.av_lab.wav_io import load_wav_lossless

    arr = np.asarray(samples)
    if arr.ndim == 1:
        arr = arr[:, None]
    channels = arr.shape[1]
    if sample_format == "pcm_s16le":
        payload = np.asarray(arr, dtype="<i2").tobytes()
    elif sample_format == "pcm_f32le":
        payload = np.asarray(arr, dtype="<f4").tobytes()
    else:
        raise ValueError(sample_format)
    p = tmp_dir / name
    p.write_bytes(
        _build_wav_bytes(
            sample_rate=sample_rate,
            channels=channels,
            sample_format=sample_format,
            payload=payload,
            layout=layout,
        )
    )
    return load_wav_lossless(p)


class TestCP2CoreAudioMetrics(unittest.TestCase):
    """CP2: Signal integrity, amplitude, temporal, spectral, stereo, and control metrics."""

    def test_fixture01_silence_returns_explicit_nulls(self):
        from scripts.av_lab.audio_metrics import analyze_wav_core
        from scripts.av_lab.wav_io import dump_strict_json

        with tempfile.TemporaryDirectory() as tmp:
            wav = _make_wav_data(
                np.zeros((48000, 2), dtype="<f4"), tmp_dir=Path(tmp), name="silence.wav"
            )
            res = analyze_wav_core(wav, envelope_scope="standalone_wav_unclassified")
            self.assertTrue(res["integrity"]["is_silent"])
            self.assertEqual(res["amplitude"]["aggregate"]["peak_linear"], 0.0)
            self.assertEqual(res["amplitude"]["aggregate"]["rms_linear"], 0.0)
            self.assertIsNone(res["amplitude"]["aggregate"]["peak_dbfs"])
            self.assertIsNone(res["amplitude"]["aggregate"]["crest_factor_db"])
            self.assertIsNone(res["spectral"]["descriptors"]["spectral_centroid_hz"])
            self.assertIsNone(res["stereo"]["stereo_correlation"])
            self.assertEqual(res["metric_validity"]["peak_dbfs"]["reason"], "silent_signal")
            json.loads(dump_strict_json(res))

    def test_fixture02_sine_440hz_exact_amplitude_crest_and_spectrum(self):
        from scripts.av_lab.audio_metrics import analyze_wav_core

        with tempfile.TemporaryDirectory() as tmp:
            sr = 48000
            t = np.arange(sr, dtype=np.float64) / sr
            x = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
            wav = _make_wav_data(x.astype("<f4"), sample_rate=sr, tmp_dir=Path(tmp), name="s440.wav")
            res = analyze_wav_core(wav, envelope_scope="isolated_recipe_or_voice")

            agg = res["amplitude"]["aggregate"]
            self.assertAlmostEqual(agg["peak_linear"], 0.5, delta=1e-6)
            self.assertAlmostEqual(agg["peak_dbfs"], 20.0 * math.log10(0.5), delta=1e-3)
            self.assertAlmostEqual(agg["rms_linear"], 0.5 / math.sqrt(2.0), delta=1e-6)
            self.assertAlmostEqual(agg["crest_factor_db"], 3.0103, delta=2e-3)
            self.assertLess(abs(agg["dc_offset_linear"]), 1e-6)

            spec = res["spectral"]
            self.assertAlmostEqual(spec["descriptors"]["spectral_centroid_hz"], 440.0, delta=1.0)
            self.assertLessEqual(spec["descriptors"]["spectral_bandwidth_hz"], 2.0)
            self.assertGreaterEqual(len(spec["dominant_peaks"]), 1)
            self.assertAlmostEqual(spec["dominant_peaks"][0]["frequency_hz"], 440.0, delta=0.5)
            self.assertAlmostEqual(
                spec["dominant_peaks"][0]["amplitude_dbfs"], 20.0 * math.log10(0.5), delta=0.05
            )
            band_map = {b["id"]: b for b in spec["bands"]}
            self.assertGreaterEqual(band_map["low_mid_250_500hz"]["energy_fraction"], 0.9999)
            self.assertAlmostEqual(spec["parseval"]["relative_error"], 0.0, delta=1e-11)

    def test_fixture03_multi_frequency_parseval_bands_and_peaks(self):
        from scripts.av_lab.audio_metrics import analyze_wav_core

        with tempfile.TemporaryDirectory() as tmp:
            sr = 48000
            t = np.arange(sr, dtype=np.float64) / sr
            x = (
                0.4 * np.sin(2.0 * np.pi * 300.0 * t)
                + 0.4 * np.sin(2.0 * np.pi * 3000.0 * t)
                + 0.2 * np.sin(2.0 * np.pi * 10000.0 * t)
            )
            wav = _make_wav_data(x.astype("<f4"), sample_rate=sr, tmp_dir=Path(tmp), name="multi.wav")
            res = analyze_wav_core(wav)
            spec = res["spectral"]
            peaks = sorted(p["frequency_hz"] for p in spec["dominant_peaks"][:3])
            self.assertEqual(len(peaks), 3)
            self.assertAlmostEqual(peaks[0], 300.0, delta=1.0)
            self.assertAlmostEqual(peaks[1], 3000.0, delta=1.0)
            self.assertAlmostEqual(peaks[2], 10000.0, delta=1.0)

            band_map = {b["id"]: b for b in spec["bands"]}
            self.assertAlmostEqual(band_map["low_mid_250_500hz"]["energy_fraction"], 4.0 / 9.0, delta=1e-3)
            self.assertAlmostEqual(band_map["upper_mid_2000_4000hz"]["energy_fraction"], 4.0 / 9.0, delta=1e-3)
            self.assertAlmostEqual(band_map["brilliance_6000_20000hz"]["energy_fraction"], 1.0 / 9.0, delta=1e-3)
            total_frac = spec["dc_energy"]["energy_fraction"] + sum(
                b["energy_fraction"] for b in spec["bands"] if b["energy_fraction"] is not None
            )
            self.assertAlmostEqual(total_frac, 1.0, delta=1e-9)

    def test_fixture04_amplitude_rms_and_crest_factor_square_and_impulse(self):
        from scripts.av_lab.audio_metrics import analyze_wav_core

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sq = np.where((np.arange(48000) // 100) % 2 == 0, 0.5, -0.5).astype("<f4")
            w_sq = _make_wav_data(sq, tmp_dir=root, name="sq.wav")
            r_sq = analyze_wav_core(w_sq)
            self.assertAlmostEqual(r_sq["amplitude"]["aggregate"]["crest_factor_linear"], 1.0, delta=1e-6)
            self.assertAlmostEqual(r_sq["amplitude"]["aggregate"]["crest_factor_db"], 0.0, delta=1e-3)

            imp = np.zeros(48000, dtype="<f4")
            imp[::100] = 0.8
            w_imp = _make_wav_data(imp, tmp_dir=root, name="imp.wav")
            r_imp = analyze_wav_core(w_imp)
            self.assertAlmostEqual(r_imp["amplitude"]["aggregate"]["crest_factor_linear"], 10.0, delta=1e-5)
            self.assertAlmostEqual(r_imp["amplitude"]["aggregate"]["crest_factor_db"], 20.0, delta=5e-3)

    def test_fixture05_short_transient_peak_attack_and_rms_decay_separated(self):
        from scripts.av_lab.audio_metrics import analyze_wav_core, decimate_waveform_minmax

        with tempfile.TemporaryDirectory() as tmp:
            sr = 48000
            n = int(0.060 * sr)  # 60 ms
            t = np.arange(n, dtype=np.float64) / sr
            x = np.zeros(n, dtype=np.float64)
            # 10 ms silence, 2 ms linear ramp to 0.8 at 12 ms, exp decay tau = 5 ms
            ramp_mask = (t >= 0.010) & (t < 0.012)
            x[ramp_mask] = 0.8 * ((t[ramp_mask] - 0.010) / 0.002)
            decay_mask = t >= 0.012
            x[decay_mask] = 0.8 * np.exp(-(t[decay_mask] - 0.012) / 0.005)

            wav = _make_wav_data(x.astype("<f4"), sample_rate=sr, tmp_dir=Path(tmp), name="trans.wav")
            res = analyze_wav_core(wav, envelope_scope="isolated_recipe_or_voice")
            temp = res["temporal"]

            # Min/max decimation preserves exact peak even with coarse bins
            bins = decimate_waveform_minmax(wav.samples_f64[:, 0], num_bins=64)
            self.assertAlmostEqual(float(np.max(bins["max"])), 0.8, delta=1e-6)

            # Peak-envelope attack (causal 1 ms peak window)
            self.assertAlmostEqual(temp["peak_time_ms"], 12.0, delta=0.1)
            self.assertAlmostEqual(temp["peak_envelope"]["onset_time_ms"], 10.02, delta=0.35)
            self.assertAlmostEqual(temp["peak_envelope"]["attack_10_90_ms"], 1.6, delta=0.35)

            # RMS-envelope decay referenced to RMS envelope peak (tau = 5 ms -> -20 dB in 11.51 ms)
            # Window 10 ms -> RMS peak sits near t=14..15 ms, then pure exponential with tau=5 ms
            rms_env = temp["rms_envelope"]
            self.assertIsNotNone(rms_env["decay_to_minus6db_ms"])
            self.assertAlmostEqual(rms_env["decay_to_minus20db_ms"], 5.0 * math.log(10.0), delta=2.0)
            self.assertAlmostEqual(rms_env["decay_to_minus40db_ms"], 5.0 * math.log(100.0), delta=2.5)
            self.assertFalse(temp["is_composite_mix"])

            # Composite scope guard
            res_comp = analyze_wav_core(wav, envelope_scope="composite_window_aggregate")
            self.assertTrue(res_comp["temporal"]["is_composite_mix"])
            self.assertEqual(res_comp["temporal"]["envelope_scope"], "composite_window_aggregate")

    def test_fixture06_dc_offset_and_pure_dc_separated_from_sub20hz(self):
        from scripts.av_lab.audio_metrics import analyze_wav_core

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 48000
            t = np.arange(sr, dtype=np.float64) / sr
            x = 0.25 + 0.25 * np.sin(2.0 * np.pi * 1000.0 * t)
            wav = _make_wav_data(x.astype("<f4"), sample_rate=sr, tmp_dir=root, name="dc.wav")
            res = analyze_wav_core(wav)
            self.assertAlmostEqual(res["amplitude"]["aggregate"]["dc_offset_linear"], 0.25, delta=1e-6)
            self.assertAlmostEqual(res["spectral"]["dc_energy"]["energy_fraction"], 2.0 / 3.0, delta=1e-3)
            band_map = {b["id"]: b for b in res["spectral"]["bands"]}
            self.assertLessEqual(band_map["sub_audible_below_20hz"]["energy_fraction"], 1e-9)
            self.assertAlmostEqual(res["spectral"]["descriptors"]["spectral_centroid_hz"], 1000.0, delta=1.0)

            # Pure DC signal -> AC spectral descriptors must be null
            wav_dc = _make_wav_data(np.full(4096, 0.5, dtype="<f4"), sample_rate=sr, tmp_dir=root, name="puredc.wav")
            res_dc = analyze_wav_core(wav_dc)
            self.assertAlmostEqual(res_dc["spectral"]["dc_energy"]["energy_fraction"], 1.0, delta=1e-9)
            self.assertIsNone(res_dc["spectral"]["descriptors"]["spectral_centroid_hz"])
            self.assertEqual(
                res_dc["metric_validity"]["spectral_centroid_hz"]["reason"],
                "no_ac_spectral_energy",
            )

    def test_fixture07_and_08_float32_overrange_vs_pcm16_clipping_and_plateaus(self):
        from scripts.av_lab.audio_metrics import analyze_wav_core

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 48000
            t = np.arange(sr, dtype=np.float64) / sr

            # Fixture 7: Float32 over-range (A=2.5)
            f32_over = (2.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype("<f4")
            w_f32 = _make_wav_data(f32_over, sample_rate=sr, sample_format="pcm_f32le", tmp_dir=root, name="f32_over.wav")
            r_f32 = analyze_wav_core(w_f32)
            agg_f32 = r_f32["amplitude"]["aggregate"]
            self.assertAlmostEqual(agg_f32["peak_linear"], 2.5, delta=1e-5)
            self.assertAlmostEqual(agg_f32["peak_headroom_db"], -20.0 * math.log10(2.5), delta=1e-2)
            self.assertGreater(agg_f32["float32_over_range_sample_count"], 1000)
            self.assertIsNone(agg_f32["suspected_pcm_clipping"])
            self.assertIsNone(agg_f32["confirmed_pcm_clipping"])
            # Scale-aware Parseval check on over-range Float32
            self.assertLessEqual(r_f32["spectral"]["parseval"]["relative_error"], 1e-11)

            # Fixture 8a: Deliberately hard-clipped PCM16 sine
            clipped = np.clip(np.round(1.5 * 32767.0 * np.sin(2.0 * np.pi * 440.0 * t)), -32768, 32767).astype("<i2")
            w_clip = _make_wav_data(clipped, sample_rate=sr, sample_format="pcm_s16le", layout="standard", tmp_dir=root, name="clipped.wav")
            r_clip = analyze_wav_core(w_clip)
            agg_clip = r_clip["amplitude"]["aggregate"]
            self.assertGreater(agg_clip["full_scale_sample_count"], 100)
            self.assertGreaterEqual(agg_clip["max_consecutive_full_scale_run"], 10)
            self.assertGreaterEqual(agg_clip["full_scale_run_count"], 10)
            self.assertTrue(agg_clip["suspected_pcm_clipping"])
            self.assertIsNone(agg_clip["confirmed_pcm_clipping"])
            self.assertIsNone(agg_clip["float32_over_range_sample_count"])

            # Fixture 8b: Isolated single-sample +32767 and -32768 (no consecutive run)
            iso = np.zeros(1000, dtype="<i2")
            iso[100] = 32767
            iso[500] = -32768
            w_iso = _make_wav_data(iso, sample_rate=sr, sample_format="pcm_s16le", layout="standard", tmp_dir=root, name="iso_fs.wav")
            r_iso = analyze_wav_core(w_iso)
            agg_iso = r_iso["amplitude"]["aggregate"]
            self.assertEqual(agg_iso["full_scale_sample_count"], 2)
            self.assertEqual(agg_iso["max_consecutive_full_scale_run"], 1)
            self.assertEqual(agg_iso["full_scale_run_count"], 0)
            self.assertFalse(agg_iso["suspected_pcm_clipping"])
            self.assertIsNone(agg_iso["confirmed_pcm_clipping"])

            # Fixture 8c: Legitimate full-scale plateau (square wave at +-32767)
            plat = np.where((np.arange(1000) // 50) % 2 == 0, 32767, -32767).astype("<i2")
            w_plat = _make_wav_data(plat, sample_rate=sr, sample_format="pcm_s16le", layout="standard", tmp_dir=root, name="plat.wav")
            r_plat = analyze_wav_core(w_plat)
            agg_plat = r_plat["amplitude"]["aggregate"]
            self.assertEqual(agg_plat["full_scale_sample_count"], 500)
            self.assertEqual(agg_plat["max_consecutive_full_scale_run"], 50)
            self.assertTrue(agg_plat["suspected_pcm_clipping"])
            # Must NOT claim confirmed clipping without independent unclipped evidence
            self.assertIsNone(agg_plat["confirmed_pcm_clipping"])

    def test_pcm16_near_rail_breaks_run(self):
        from scripts.av_lab.audio_metrics import _integer_full_scale_stats

        stats = _integer_full_scale_stats(np.array([-32768, -32767, -32767, -32768, 32767], dtype="<i2"), -32768, 32767)
        self.assertEqual(stats["full_scale_sample_count"], 3)
        self.assertEqual(stats["negative_full_scale_count"], 2)
        self.assertEqual(stats["positive_full_scale_count"], 1)
        self.assertEqual(stats["max_consecutive_full_scale_run"], 1)
        self.assertFalse(stats["suspected_pcm_clipping"])
        self.assertIsNone(stats["confirmed_pcm_clipping"])

    def test_fixtures09_to_12_mono_dualmono_hardpan_and_antiphase_stereo(self):
        from scripts.av_lab.audio_metrics import analyze_wav_core

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 48000
            t = np.arange(sr, dtype=np.float64) / sr
            s = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype("<f4")

            # Fixture 9: Mono
            r_mono = analyze_wav_core(_make_wav_data(s, sample_rate=sr, tmp_dir=root, name="mono.wav"))
            self.assertFalse(r_mono["stereo"]["stereo_applicable"])
            self.assertEqual(r_mono["stereo"]["reason"], "mono_input_1_channel")
            self.assertIsNone(r_mono["stereo"]["stereo_correlation"])
            self.assertIsNone(r_mono["stereo"]["channel_energy_balance_db"])

            # Fixture 10: Dual-mono stereo
            r_dm = analyze_wav_core(_make_wav_data(np.column_stack([s, s]), sample_rate=sr, tmp_dir=root, name="dm.wav"))
            st_dm = r_dm["stereo"]
            self.assertTrue(st_dm["stereo_applicable"])
            self.assertAlmostEqual(st_dm["stereo_correlation"], 1.0, delta=1e-6)
            self.assertAlmostEqual(st_dm["channel_energy_balance_db"], 0.0, delta=1e-6)
            self.assertAlmostEqual(st_dm["mid_energy_fraction"], 1.0, delta=1e-6)
            self.assertAlmostEqual(st_dm["side_energy_fraction"], 0.0, delta=1e-6)
            self.assertAlmostEqual(st_dm["mono_downmix_loss_db"], 0.0, delta=1e-6)
            self.assertEqual(st_dm["mono_compatibility"], "compatible")

            # Fixture 11: Hard-panned stereo (L=s, R=0)
            r_hp = analyze_wav_core(_make_wav_data(np.column_stack([s, np.zeros_like(s)]), sample_rate=sr, tmp_dir=root, name="hp.wav"))
            st_hp = r_hp["stereo"]
            self.assertIsNone(st_hp["channel_energy_balance_db"])
            self.assertAlmostEqual(st_hp["energy_pan_index"], -1.0, delta=1e-6)
            self.assertIsNone(st_hp["stereo_correlation"])
            self.assertAlmostEqual(st_hp["mid_energy_fraction"], 0.5, delta=1e-6)
            self.assertAlmostEqual(st_hp["side_energy_fraction"], 0.5, delta=1e-6)
            self.assertAlmostEqual(st_hp["mono_downmix_loss_db"], -3.0103, delta=5e-3)

            # Fixture 12: Anti-phase stereo (L=s, R=-s) -> NO spectral cancellation!
            r_ap = analyze_wav_core(_make_wav_data(np.column_stack([s, -s]), sample_rate=sr, tmp_dir=root, name="ap.wav"))
            st_ap = r_ap["stereo"]
            self.assertAlmostEqual(st_ap["stereo_correlation"], -1.0, delta=1e-6)
            self.assertAlmostEqual(st_ap["mid_energy_fraction"], 0.0, delta=1e-6)
            self.assertAlmostEqual(st_ap["side_energy_fraction"], 1.0, delta=1e-6)
            self.assertIsNone(st_ap["mono_downmix_loss_db"])
            self.assertEqual(st_ap["mono_compatibility"], "phase_cancellation_risk")
            b_ap = {b["id"]: b for b in r_ap["spectral"]["bands"]}
            self.assertAlmostEqual(b_ap["low_mid_250_500hz"]["mean_square_power"], 0.125, delta=1e-5)

    def test_fixture13_nyquist_boundaries_odd_even_empty_and_one_sample(self):
        from scripts.av_lab.audio_metrics import analyze_wav_core

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Near-Nyquist 22 kHz at 48 kHz
            t48 = np.arange(48000, dtype=np.float64) / 48000.0
            w22 = _make_wav_data((0.5 * np.sin(2.0 * np.pi * 22000.0 * t48)).astype("<f4"), sample_rate=48000, tmp_dir=root, name="nyq22.wav")
            r22 = analyze_wav_core(w22)
            self.assertEqual(r22["spectral"]["nyquist_hz"], 24000.0)
            b22 = {b["id"]: b for b in r22["spectral"]["bands"]}
            self.assertGreaterEqual(b22["ultra_20000_nyquist"]["energy_fraction"], 0.999)
            self.assertEqual(r22["spectral"]["parseval"]["bins_counted"], 24001)
            self.assertEqual(r22["spectral"]["parseval"]["total_rfft_bins"], 24001)

            # Lower sample rate 16 kHz (Nyquist = 8 kHz)
            t16 = np.arange(16000, dtype=np.float64) / 16000.0
            w16 = _make_wav_data((0.5 * np.sin(2.0 * np.pi * 6500.0 * t16)).astype("<f4"), sample_rate=16000, tmp_dir=root, name="sr16.wav")
            r16 = analyze_wav_core(w16)
            b16 = {b["id"]: b for b in r16["spectral"]["bands"]}
            self.assertEqual(b16["brilliance_6000_20000hz"]["status"], "partial_nyquist_clamped")
            self.assertEqual(b16["brilliance_6000_20000hz"]["effective_high_hz"], 8000.0)
            self.assertGreaterEqual(b16["brilliance_6000_20000hz"]["energy_fraction"], 0.999)
            self.assertEqual(b16["ultra_20000_nyquist"]["status"], "unavailable_above_nyquist")
            self.assertIsNone(b16["ultra_20000_nyquist"]["energy_fraction"])
            self.assertEqual(r16["spectral"]["parseval"]["bins_counted"], 8001)

            # Nyquist equals band boundary (sr=40000 -> Nyquist=20000 Hz, and sr=12000 -> Nyquist=6000 Hz)
            for sr_edge in (40000, 12000):
                # Alternating +0.5/-0.5 puts 100% energy right at exact Nyquist bin!
                alt = (0.5 * np.where(np.arange(sr_edge) % 2 == 0, 1.0, -1.0)).astype("<f4")
                we = _make_wav_data(alt, sample_rate=sr_edge, tmp_dir=root, name=f"edge_{sr_edge}.wav")
                re_ = analyze_wav_core(we)
                self.assertEqual(
                    re_["spectral"]["parseval"]["bins_counted"],
                    re_["spectral"]["parseval"]["total_rfft_bins"],
                )
                self.assertLessEqual(re_["spectral"]["parseval"]["relative_error"], 1e-11)

            # Odd FFT length (N=4095) Parseval & bin count exact
            t_odd = np.arange(4095, dtype=np.float64) / 48000.0
            w_odd = _make_wav_data((0.6 * np.sin(2.0 * np.pi * 1000.0 * t_odd)).astype("<f4"), sample_rate=48000, tmp_dir=root, name="odd.wav")
            r_odd = analyze_wav_core(w_odd)
            self.assertEqual(r_odd["spectral"]["parseval"]["bins_counted"], 2048)
            self.assertEqual(r_odd["spectral"]["parseval"]["total_rfft_bins"], 2048)
            self.assertLessEqual(r_odd["spectral"]["parseval"]["relative_error"], 1e-11)

            # Non-power-of-two multiples of 11/113 at 48 kHz (e.g. bow-release 5280, parry 10560, raid 90400)
            # Previously triggered a 1-ULP IEEE-754 overshoot in np.fft.rfftfreq(n, 1/48000) > 24000.0
            for n_tricky in (5280, 10560, 90400):
                t_tr = np.arange(n_tricky, dtype=np.float64) / 48000.0
                w_tr = _make_wav_data(
                    (0.5 * np.sin(2.0 * np.pi * 1000.0 * t_tr)).astype("<f4"),
                    sample_rate=48000,
                    tmp_dir=root,
                    name=f"tricky_{n_tricky}.wav",
                )
                r_tr = analyze_wav_core(w_tr)
                self.assertEqual(
                    r_tr["spectral"]["parseval"]["bins_counted"],
                    r_tr["spectral"]["parseval"]["total_rfft_bins"],
                )
                self.assertLessEqual(r_tr["spectral"]["parseval"]["relative_error"], 1e-11)

            # One-sample input (N=1) and empty input (N=0)
            w_one = _make_wav_data(np.array([[0.5]], dtype="<f4"), sample_rate=48000, tmp_dir=root, name="one.wav")
            r_one = analyze_wav_core(w_one)
            self.assertEqual(r_one["integrity"]["sample_frames"], 1)
            self.assertAlmostEqual(r_one["spectral"]["dc_energy"]["energy_fraction"], 1.0, delta=1e-9)
            self.assertIsNone(r_one["spectral"]["descriptors"]["spectral_centroid_hz"])

            w_emp = _make_wav_data(np.zeros((0, 1), dtype="<f4"), sample_rate=48000, tmp_dir=root, name="empty.wav")
            r_emp = analyze_wav_core(w_emp)
            self.assertTrue(r_emp["integrity"]["is_empty"])
            self.assertIsNone(r_emp["amplitude"]["aggregate"]["peak_linear"])
            self.assertIsNone(r_emp["spectral"]["descriptors"]["spectral_centroid_hz"])

    def test_fixture15_non_finite_metrics_and_control_signal_duck_curve(self):
        from scripts.av_lab.audio_metrics import analyze_wav_core
        from scripts.av_lab.wav_io import dump_strict_json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nf = np.array([0.1, np.nan, np.inf, -np.inf, 0.2], dtype="<f4")
            w_nf = _make_wav_data(nf, tmp_dir=root, name="nf2.wav")
            r_nf = analyze_wav_core(w_nf)
            self.assertTrue(r_nf["integrity"]["has_non_finite"])
            self.assertEqual(r_nf["integrity"]["non_finite_sample_count"], 3)
            self.assertEqual(r_nf["integrity"]["nan_count"], 1)
            self.assertEqual(r_nf["integrity"]["pos_inf_count"], 1)
            self.assertEqual(r_nf["integrity"]["neg_inf_count"], 1)
            self.assertIsNone(r_nf["amplitude"]["aggregate"]["peak_linear"])
            self.assertIsNone(r_nf["spectral"]["descriptors"]["spectral_centroid_hz"])
            json.loads(dump_strict_json(r_nf))

            # Control signal (duck_envelope: 1.0, dips to -6 dB = 0.501187 for 200 ms, returns to 1.0)
            sr = 48000
            curve = np.ones(sr, dtype="<f4")
            duck_gain = float(10.0 ** (-6.0 / 20.0))
            curve[4800:14400] = duck_gain
            w_ctl = _make_wav_data(curve, sample_rate=sr, tmp_dir=root, name="duck.wav")
            r_ctl = analyze_wav_core(w_ctl, measurement_category="control_signal", envelope_scope="control_signal")
            ctl = r_ctl["control_signal"]
            self.assertIsNotNone(ctl)
            self.assertAlmostEqual(ctl["min_gain_linear"], duck_gain, delta=1e-5)
            self.assertAlmostEqual(ctl["min_gain_db"], -6.0, delta=0.01)
            self.assertEqual(ctl["ducked_sample_count"], 9600)
            self.assertAlmostEqual(ctl["ducked_duration_ms"], 200.0, delta=0.1)
            self.assertEqual(len(ctl["duck_intervals_ms"]), 1)
            self.assertAlmostEqual(ctl["duck_intervals_ms"][0]["start_ms"], 100.0, delta=0.1)
            self.assertAlmostEqual(ctl["duck_intervals_ms"][0]["end_ms"], 300.0, delta=0.1)


class TestCP3LoudnessAndTruePeak(unittest.TestCase):
    """CP3: FFmpeg ebur128 loudness validity, true peak, short clips, and gating."""

    def test_fixture14_short_clips_no_padding_and_duration_qualification(self):
        from scripts.av_lab.audio_metrics import analyze_wav_core
        from scripts.av_lab.loudness import measure_loudness_ebur128

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 48000

            # 48 ms (< 100 ms & < 400 ms): I/M/S/LRA null (no silence padding), true_peak valid from Summary
            t48 = np.arange(int(0.048 * sr), dtype=np.float64) / sr
            w48 = _make_wav_data((0.5 * np.sin(2.0 * np.pi * 1000.0 * t48)).astype("<f4"), sample_rate=sr, tmp_dir=root, name="c48ms.wav")
            core48 = analyze_wav_core(w48)
            l48 = measure_loudness_ebur128(w48, core48, measurement_category="diagnostic_pre_master")
            self.assertIsNone(l48["integrated_lufs"])
            self.assertIsNone(l48["momentary_max_lufs"])
            self.assertIsNone(l48["short_term_max_lufs"])
            self.assertIsNone(l48["lra_lu"])
            self.assertEqual(l48["integrated_status"], "unavailable")
            self.assertEqual(l48["true_peak_source"], "ebur128_summary_short_clip")
            self.assertAlmostEqual(l48["true_peak_dbtp"], -6.02, delta=0.15)

            # 250 ms (< 400 ms): still no M/I/S/LRA, metadata+summary true_peak valid
            t250 = np.arange(int(0.250 * sr), dtype=np.float64) / sr
            w250 = _make_wav_data((0.5 * np.sin(2.0 * np.pi * 1000.0 * t250)).astype("<f4"), sample_rate=sr, tmp_dir=root, name="c250ms.wav")
            core250 = analyze_wav_core(w250)
            l250 = measure_loudness_ebur128(w250, core250, measurement_category="diagnostic_pre_master")
            self.assertIsNone(l250["integrated_lufs"])
            self.assertIsNone(l250["momentary_max_lufs"])
            self.assertAlmostEqual(l250["true_peak_dbtp"], -6.02, delta=0.1)

            # 1.0 s (0.4 <= dur < 3.0 s): M valid, I qualified_short_duration, S/LRA null
            t1 = np.arange(sr, dtype=np.float64) / sr
            w1 = _make_wav_data((0.5 * np.sin(2.0 * np.pi * 1000.0 * t1)).astype("<f4"), sample_rate=sr, tmp_dir=root, name="c1s.wav")
            core1 = analyze_wav_core(w1)
            l1 = measure_loudness_ebur128(w1, core1, measurement_category="diagnostic_pre_master")
            self.assertIsNotNone(l1["momentary_max_lufs"])
            self.assertEqual(l1["momentary_status"], "valid")
            self.assertIsNotNone(l1["integrated_lufs"])
            self.assertEqual(l1["integrated_status"], "qualified_short_duration")
            self.assertIsNone(l1["short_term_max_lufs"])
            self.assertIsNone(l1["lra_lu"])

            # 4.0 s dynamic signal (3.0 <= dur < 60.0 s): I valid, S valid, LRA qualified_short_duration (NOT broadcast-stable!)
            t4 = np.arange(4 * sr, dtype=np.float64) / sr
            env4 = np.where(t4 < 2.0, 0.15, 0.65)
            w4 = _make_wav_data((env4 * np.sin(2.0 * np.pi * 1000.0 * t4)).astype("<f4"), sample_rate=sr, tmp_dir=root, name="c4s.wav")
            core4 = analyze_wav_core(w4)
            l4 = measure_loudness_ebur128(w4, core4, measurement_category="production_mastered_pcm")
            self.assertEqual(l4["integrated_status"], "valid")
            self.assertEqual(l4["short_term_status"], "valid")
            self.assertIsNotNone(l4["short_term_max_lufs"])
            self.assertIsNotNone(l4["lra_lu"])
            self.assertEqual(l4["lra_status"], "qualified_short_duration")

    def test_loudness_distinct_gating_trailing_peak_intersample_and_overrange(self):
        from scripts.av_lab.audio_metrics import analyze_wav_core
        from scripts.av_lab.loudness import measure_loudness_ebur128

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 48000

            # 1. Quiet -80 dBFS 1.0 s tone: Momentary valid (~ -80 LUFS), Integrated gated to null!
            t1 = np.arange(sr, dtype=np.float64) / sr
            amp_m80 = 10.0 ** (-80.0 / 20.0)
            w_quiet = _make_wav_data((amp_m80 * np.sin(2.0 * np.pi * 1000.0 * t1)).astype("<f4"), sample_rate=sr, tmp_dir=root, name="quiet80.wav")
            core_q = analyze_wav_core(w_quiet)
            l_q = measure_loudness_ebur128(w_quiet, core_q)
            self.assertIsNotNone(l_q["momentary_max_lufs"])
            self.assertLess(l_q["momentary_max_lufs"], -72.0)
            self.assertIsNone(l_q["integrated_lufs"])
            self.assertEqual(l_q["integrated_status"], "unavailable")

            # 2. Trailing partial window peak (150 ms file; quiet 0..115 ms, peak 0.9 at 135 ms -> must use Summary!)
            n150 = int(0.150 * sr)
            tr = np.zeros(n150, dtype=np.float64)
            tr[: int(0.115 * sr)] = 0.05 * np.sin(2.0 * np.pi * 1000.0 * np.arange(int(0.115 * sr)) / sr)
            s_idx = int(0.125 * sr)
            e_idx = int(0.145 * sr)
            tr[s_idx:e_idx] = 0.9 * np.sin(2.0 * np.pi * 1000.0 * np.arange(e_idx - s_idx) / sr)
            w_tr = _make_wav_data(tr.astype("<f4"), sample_rate=sr, tmp_dir=root, name="trail_peak.wav")
            core_tr = analyze_wav_core(w_tr)
            l_tr = measure_loudness_ebur128(w_tr, core_tr)
            self.assertEqual(l_tr["true_peak_source"], "ebur128_summary_trailing_window")
            self.assertAlmostEqual(l_tr["true_peak_dbtp"], 20.0 * math.log10(0.9), delta=0.15)

            # 3. Inter-sample true peak (12 kHz pi/4 phase with 5 ms fade: sample peak -3.01 dBFS, true peak ~0.0 dBTP)
            t05 = np.arange(int(0.5 * sr), dtype=np.float64) / sr
            fade = np.ones_like(t05)
            fn = int(0.005 * sr)
            fade[:fn] = np.linspace(0.0, 1.0, fn)
            fade[-fn:] = np.linspace(1.0, 0.0, fn)
            isp = fade * np.sin(2.0 * np.pi * 12000.0 * t05 + math.pi / 4.0)
            w_isp = _make_wav_data(isp.astype("<f4"), sample_rate=sr, tmp_dir=root, name="isp12k.wav")
            core_isp = analyze_wav_core(w_isp)
            l_isp = measure_loudness_ebur128(w_isp, core_isp)
            self.assertAlmostEqual(core_isp["amplitude"]["aggregate"]["peak_dbfs"], -3.0103, delta=0.02)
            self.assertGreaterEqual(l_isp["true_peak_over_sample_peak_db"], 2.8)

            # 4. Float32 over-range A=2.5 (1.0 s): true peak +7.96 dBTP (not clamped) AND Integrated valid!
            w_over = _make_wav_data((2.5 * np.sin(2.0 * np.pi * 1000.0 * t1)).astype("<f4"), sample_rate=sr, tmp_dir=root, name="over25.wav")
            core_over = analyze_wav_core(w_over)
            l_over = measure_loudness_ebur128(w_over, core_over)
            self.assertAlmostEqual(l_over["true_peak_dbtp"], 20.0 * math.log10(2.5), delta=0.15)
            self.assertIsNotNone(l_over["integrated_lufs"])

            # 5. Control signal & silence return null cleanly
            w_ctl = _make_wav_data(np.ones(sr, dtype="<f4"), sample_rate=sr, tmp_dir=root, name="ctl.wav")
            core_ctl = analyze_wav_core(w_ctl, measurement_category="control_signal", envelope_scope="control_signal")
            l_ctl = measure_loudness_ebur128(w_ctl, core_ctl, measurement_category="control_signal")
            self.assertIsNone(l_ctl["true_peak_dbtp"])
            self.assertEqual(l_ctl["true_peak_status"], "unavailable")
            self.assertEqual(l_ctl["reason"], "not_applicable_control_signal")


class TestCP4EventAlignmentAndProvenance(unittest.TestCase):
    """CP4: Target-aware event alignment, Mini-KO mapping, component interference, and cross-boundary guards."""

    def test_fixture16_and_17_global_offset_miniko_split_and_target_filtering(self):
        from scripts.av_lab.event_align import build_target_event_alignment

        manifest = {
            "audio_preview_schema_version": 1,
            "mode": "runner-context",
            "status": "COMPLETE",
            "selection": {
                "runner_id": "boss_executioner_axe",
                "weapon_id": "executioner_axe",
                "signature_kind": "guillotine_rampage",
                "activation_ordinal": 2,
                "source_index": 164,
                "simulation_tick": 165,
                "original_event_ordinal": 0,
                "end_source_index": 227,
                "end_tick": 228,
            },
            "attributions": {
                "activation_to_occurrence": "proven",
                "fallback_ko_punch": "unattributed_fallback",
                "melee_impact_to_cast": None,
                "projectile_to_cast": None,
            },
            "window": {
                "first_global_frame": 149,
                "last_global_frame": 261,
                "local_frame_count": 113,
                "start_sample_frame": 119200,
                "end_sample_frame": 209600,
                "sample_frame_count": 90400,
                "sample_rate": 48000,
                "fps": 60,
                "samples_per_frame": 800,
                "audio_history": {"duck_window_starts_global": [0, 104800, 131200]},
            },
        }
        events = [
            {
                "source_index": 164,
                "original_event_ordinal": 0,
                "output_frame": 164,
                "audio_sample_frame_offset": 131200,
                "batch_kind": "all",
                "event_kind": "ultimate_activated",
                "hitstop_tier": "None",
                "outcome": {"status": "emitted", "emitted_voice_count": 1},
            },
            {
                "source_index": 192,
                "original_event_ordinal": 1,
                "output_frame": 192,
                "audio_sample_frame_offset": 153600,
                "batch_kind": "all",
                "event_kind": "impact",
                "hitstop_tier": "None",
                "outcome": {
                    "status": "cooldown_suppressed",
                    "emitted_voice_count": 0,
                    "sfx_kind": "HitHeavy",
                    "source_key": "boss_executioner_axe",
                    "cooldown_samples": 1440,
                    "delta_samples": 0,
                    "previous_sample": 153600,
                },
            },
            {
                "source_index": 196,
                "original_event_ordinal": 0,
                "output_frame": 196,
                "audio_sample_frame_offset": 156800,
                "batch_kind": "blow",
                "event_kind": "impact",
                "hitstop_tier": "MiniKo",
                "outcome": {"status": "emitted", "emitted_voice_count": 2},
            },
            {
                "source_index": 196,
                "original_event_ordinal": 1,
                "output_frame": 200,
                "audio_sample_frame_offset": 160000,
                "batch_kind": "elimination",
                "event_kind": "eliminated",
                "hitstop_tier": "MiniKo",
                "outcome": {"status": "emitted", "emitted_voice_count": 1},
            },
            {
                "source_index": 227,
                "original_event_ordinal": 0,
                "output_frame": 231,
                "audio_sample_frame_offset": 184800,
                "batch_kind": "all",
                "event_kind": "ultimate_ended",
                "hitstop_tier": "None",
                "outcome": {"status": "no_recipe", "emitted_voice_count": 0},
            },
        ]
        voices = [
            # Pre-window overlapping tail from another runner (excluded from selected!)
            {
                "voice_ordinal": 92,
                "sfx_kind": "UltimateTrigger",
                "bus": "ultimate",
                "origin": "event",
                "attribution_class": "other_runner_context",
                "selected": False,
                "output_frame": 131,
                "source_index": 131,
                "original_event_ordinal": 1,
                "start_sample": 104800,
                "end_sample": 121120,
                "duration_samples": 16320,
                "pre_window_tail_overlap": True,
                "gain": 0.9,
                "pan": 0.0,
                "batch_kind": "all",
                "hitstop_tier": "None",
                "projectile_context": None,
            },
            # Selected activation
            {
                "voice_ordinal": 104,
                "sfx_kind": "UltimateTrigger",
                "bus": "ultimate",
                "origin": "event",
                "attribution_class": "occurrence_proven",
                "selected": True,
                "output_frame": 164,
                "source_index": 164,
                "original_event_ordinal": 0,
                "start_sample": 131200,
                "end_sample": 147520,
                "duration_samples": 16320,
                "pre_window_tail_overlap": False,
                "gain": 0.9,
                "pan": -0.28,
                "batch_kind": "all",
                "hitstop_tier": "None",
                "projectile_context": None,
            },
            # Mini-KO Elimination + FallbackKoPunch at output_frame=200 (NOT 196!)
            {
                "voice_ordinal": 123,
                "sfx_kind": "MiniKo",
                "bus": "sfx",
                "origin": "event",
                "attribution_class": "runner_killer_cast_unknown",
                "selected": True,
                "output_frame": 200,
                "source_index": 196,
                "original_event_ordinal": 1,
                "start_sample": 160000,
                "end_sample": 175360,
                "duration_samples": 15360,
                "pre_window_tail_overlap": False,
                "gain": 0.95,
                "pan": -0.25,
                "batch_kind": "elimination",
                "hitstop_tier": "MiniKo",
                "projectile_context": None,
            },
            {
                "voice_ordinal": 124,
                "sfx_kind": "ImpactPunch",
                "bus": "sfx",
                "origin": "fallback_ko_punch",
                "attribution_class": "unattributed_fallback",
                "selected": False,
                "output_frame": 200,
                "source_index": 196,
                "original_event_ordinal": None,
                "start_sample": 160000,
                "end_sample": 162304,
                "duration_samples": 2304,
                "pre_window_tail_overlap": False,
                "gain": 0.46,
                "pan": -0.25,
                "batch_kind": "elimination",
                "hitstop_tier": "MiniKo",
                "projectile_context": None,
            },
        ]

        # 1. Target = sequence_selected_pre_master: only selected voices are included_in_target
        align_sel = build_target_event_alignment(
            manifest, events, voices, target_role="sequence_selected_pre_master"
        )
        self.assertEqual(align_sel["coordinate_space"], "clip_local")
        inc_ids = [v["voice_ordinal"] for v in align_sel["included_voices"]]
        exc_ids = [v["voice_ordinal"] for v in align_sel["excluded_voices"]]
        self.assertEqual(inc_ids, [104, 123])
        self.assertEqual(exc_ids, [92, 124])
        # Verify exact global -> clip-local offset (131200 - 119200 = 12000 smp = 250 ms)
        act_v = next(v for v in align_sel["included_voices"] if v["voice_ordinal"] == 104)
        self.assertEqual(act_v["clip_local_start_sample"], 12000)
        self.assertAlmostEqual(act_v["clip_local_start_ms"], 250.0, delta=1e-6)
        # Verify Mini-KO Elimination maps to frame 200 (local_frame = 51, local_sample = 40800), NOT 196
        miniko_v = next(v for v in align_sel["included_voices"] if v["voice_ordinal"] == 123)
        self.assertEqual(miniko_v["clip_local_frame"], 51)
        self.assertEqual(miniko_v["clip_local_start_sample"], 40800)
        # Verify cast_completion maps to output_frame = 231 (local_frame = 82, +4 shift vs src=227)
        self.assertEqual(len(align_sel["cast_completions"]), 1)
        self.assertEqual(align_sel["cast_completions"][0]["clip_local_frame"], 82)
        self.assertTrue(align_sel["cast_completions"][0]["matches_selected_end_source_index"])
        # Verify suppressed events isolated & non-audible
        self.assertEqual(len(align_sel["suppressed_events"]), 1)
        self.assertFalse(align_sel["suppressed_events"][0]["audible_in_target"])
        # Verify pre-window overlapping tail clipped cleanly to [0, 1920]
        self.assertEqual(len(align_sel["pre_window_overlapping_tails"]), 1)
        tail = align_sel["pre_window_overlapping_tails"][0]
        self.assertEqual(tail["audible_span_local_samples"], [0, 1920])
        self.assertFalse(tail["audible_in_target"])  # voice 92 is excluded from selected!
        # Verify unknown attribution preserved
        self.assertIsNone(align_sel["attributions"]["melee_impact_to_cast"])
        self.assertIsNone(align_sel["attributions"]["projectile_to_cast"])

        # 2. Target = production_context_sfx: ALL 4 voices (including FallbackKoPunch & pre-window 92) are audible!
        align_prod = build_target_event_alignment(
            manifest, events, voices, target_role="production_context_sfx"
        )
        self.assertEqual([v["voice_ordinal"] for v in align_prod["included_voices"]], [92, 104, 123, 124])
        self.assertEqual(align_prod["excluded_voices"], [])
        self.assertEqual(len(align_prod["fallback_ko_punches"]), 1)
        self.assertTrue(align_prod["fallback_ko_punches"][0]["audible_in_target"])

        # 3. Target = stems/ult_bus: only bus == "ultimate" voices are audible!
        align_ult = build_target_event_alignment(
            manifest, events, voices, target_role="ult_bus"
        )
        self.assertEqual([v["voice_ordinal"] for v in align_ult["included_voices"]], [92, 104])
        self.assertEqual([v["voice_ordinal"] for v in align_ult["excluded_voices"]], [123, 124])

        # 4. Target = individual voice WAV: voice_local coordinate space (no match-wide markers!)
        align_voice = build_target_event_alignment(
            manifest, events, voices, target_role="emitted_voice", voice_ordinal=104
        )
        self.assertEqual(align_voice["coordinate_space"], "voice_local")
        self.assertEqual(align_voice["timeline_events"], [])
        self.assertEqual(align_voice["voice_metadata"]["voice_ordinal"], 104)

    def test_incomplete_component_energy(self):
        from scripts.av_lab.event_align import analyze_component_energy_group

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = _make_wav_data(np.array([1, 1], dtype="<f4"), sample_rate=48000, tmp_dir=root, name="parent.wav")
            tone = _make_wav_data(np.array([0.5, 0.5], dtype="<f4"), sample_rate=48000, tmp_dir=root, name="tone.wav")
            group = analyze_component_energy_group(parent_label="fixture", parent_wav=parent,
                components=[("tone", tone)], omitted_components=["grit"])
            self.assertFalse(group["all_components_present"])
            self.assertEqual(group["component_energy_coverage"], "partial")
            self.assertEqual(group["interference_validity"], "incomplete_component_set")
            self.assertEqual(group["parent_energy"], 2)
            self.assertEqual(group["components"][0]["energy"], 0.5)
            self.assertEqual(group["sum_component_energy"], 0.5)
            self.assertEqual(group["energy_sum_to_parent_ratio"], 0.25)
            self.assertIsNone(group["cross_term_energy"])
            self.assertIsNone(group["linear_sum_max_abs_err"])

    def test_component_coherent_interference_and_cross_boundary_guards(self):
        from scripts.av_lab.audio_metrics import analyze_wav_core
        from scripts.av_lab.event_align import (
            analyze_component_energy_group,
            compare_cross_boundary_targets,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 48000
            t = np.arange(4800, dtype=np.float64) / sr
            # Two coherent in-phase 440 Hz components: c1 = 0.3*sin, c2 = 0.3*sin -> parent = 0.6*sin
            # E(c1) + E(c2) = 0.5 * E(parent) (constructive interference -> ratio = 0.5!)
            c1 = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype("<f4")
            c2 = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype("<f4")
            parent = (c1 + c2).astype("<f4")

            w_p = _make_wav_data(parent, sample_rate=sr, tmp_dir=root, name="parent.wav")
            w_c1 = _make_wav_data(c1, sample_rate=sr, tmp_dir=root, name="c1.wav")
            w_c2 = _make_wav_data(c2, sample_rate=sr, tmp_dir=root, name="c2.wav")

            grp = analyze_component_energy_group(
                parent_label="test-voice",
                parent_wav=w_p,
                components=[("c1", w_c1), ("c2", w_c2)],
                omitted_components=[],
            )
            self.assertAlmostEqual(grp["energy_sum_to_parent_ratio"], 0.5, delta=1e-5)
            self.assertGreater(grp["cross_term_energy"], 0.0)
            self.assertLessEqual(grp["linear_sum_max_abs_err"], 1e-6)

            # An equal-length signal at a different rate cannot share the parent's sample grid.
            other_rate = _make_wav_data(c2, sample_rate=24000, tmp_dir=root, name="other_rate.wav")
            for second_name, second_wav, reason in (
                ("c2", other_rate, "sample_grid_mismatch_or_empty"),
                ("c1", w_c2, "ambiguous_component_identity"),
            ):
                with self.subTest(reason=reason):
                    invalid = analyze_component_energy_group(parent_label="test-voice", parent_wav=w_p,
                        components=[("c1", w_c1), (second_name, second_wav)], omitted_components=[])
                    self.assertEqual(invalid["interference_validity"], reason)
                    self.assertIsNone(invalid["cross_term_energy"])
                    self.assertIsNone(invalid["linear_sum_max_abs_err"])

            # Cross-boundary guard MUST reject selected_only (runner-context) vs full production_context_sfx
            w_st = _make_wav_data(
                np.column_stack([parent, parent]), sample_rate=sr, tmp_dir=root, name="st_pre.wav"
            )
            w_ms = _make_wav_data(
                np.clip(np.round(np.column_stack([parent, parent]) * 32767.0), -32768, 32767).astype("<i2"),
                sample_rate=sr,
                sample_format="pcm_s16le",
                layout="standard",
                tmp_dir=root,
                name="st_ms.wav",
            )
            m_pre = analyze_wav_core(w_st)
            m_ms = analyze_wav_core(w_ms)
            rec_sel = {
                "target_role": "sequence_selected_pre_master",
                "package_mode": "runner-context",
                "source_id": "pkg1",
                "provenance": {"nonlinear_master_applied": False, "observation_boundary": 3},
                "metrics": m_pre,
                "loudness": {"true_peak_dbtp": -4.4},
            }
            rec_full = {
                "target_role": "pre_master_mix",
                "package_mode": "runner-context",
                "source_id": "pkg1",
                "provenance": {"nonlinear_master_applied": False, "observation_boundary": 5},
                "metrics": m_pre,
                "loudness": {"true_peak_dbtp": -4.4},
            }
            rec_prod = {
                "target_role": "production_context_sfx",
                "package_mode": "runner-context",
                "source_id": "pkg1",
                "provenance": {"nonlinear_master_applied": True, "observation_boundary": 6},
                "metrics": m_ms,
                "loudness": {"true_peak_dbtp": -4.4},
            }

            bad_cmp = compare_cross_boundary_targets(
                rec_sel, rec_prod, comparison_kind="full_pre_master_vs_production_master"
            )
            self.assertEqual(bad_cmp["status"], "rejected_mismatched_mix_scope")

            ok_cmp = compare_cross_boundary_targets(
                rec_full, rec_prod, comparison_kind="full_pre_master_vs_production_master"
            )
            self.assertEqual(ok_cmp["status"], "valid")
            self.assertAlmostEqual(ok_cmp["deltas"]["rms_delta_db"], 0.0, delta=0.02)


class TestCP5PlotsAndCliEndToEnd(unittest.TestCase):
    """CP5: Comparable plots, control-signal plots, and wav/package/batch CLI workflows."""

    def test_standalone_wav_cli_generates_all_8_valid_artifacts_and_rejects_overwrite(self):
        from PIL import Image
        from scripts.av_lab.analyze_audio import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 48000
            t = np.arange(int(0.5 * sr), dtype=np.float64) / sr
            l_ch = (1.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype("<f4")
            r_ch = (0.75 * np.sin(2.0 * np.pi * 880.0 * t)).astype("<f4")
            wav_path = root / "overrange_stereo.wav"
            wav_path.write_bytes(
                _build_wav_bytes(
                    sample_rate=sr,
                    channels=2,
                    sample_format="pcm_f32le",
                    payload=np.column_stack([l_ch, r_ch]).tobytes(),
                    layout="extensible",
                )
            )
            out_dir = root / "analysis_wav"
            rc = cli_main(["wav", str(wav_path), "--out-dir", str(out_dir), "--relative-spectrum"])
            self.assertEqual(rc, 0)

            expected = [
                "metrics.json",
                "REPORT.md",
                "waveform.png",
                "transient-zoom.png",
                "envelope.png",
                "spectrogram.png",
                "spectrum.png",
                "analysis-sheet.png",
            ]
            for name in expected:
                self.assertTrue((out_dir / name).is_file(), f"missing {name}")
                if name.endswith(".png"):
                    with Image.open(out_dir / name) as img:
                        img.verify()

            m = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(m["audio_analysis_schema_version"], 1)
            self.assertEqual(m["status"], "COMPLETE")
            self.assertGreater(m["amplitude"]["aggregate"]["float32_over_range_sample_count"], 0)
            self.assertEqual(len(m["artifacts"]), 7)  # 6 PNGs + REPORT.md hashed inside metrics.json
            for art in m["artifacts"]:
                actual = hashlib.sha256((out_dir / art["path"]).read_bytes()).hexdigest()
                self.assertEqual(actual, art["sha256"])

            # Running again into the exact same --out-dir must fail without overwriting
            rc_dup = cli_main(["wav", str(wav_path), "--out-dir", str(out_dir)])
            self.assertNotEqual(rc_dup, 0)

    def test_control_signal_cli_generates_gain_plots_without_misleading_spectrogram(self):
        from PIL import Image
        from scripts.av_lab.analyze_audio import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 48000
            curve = np.ones(sr, dtype="<f4")
            curve[4800:14400] = float(10.0 ** (-6.0 / 20.0))
            wav_path = root / "duck_envelope.wav"
            wav_path.write_bytes(
                _build_wav_bytes(
                    sample_rate=sr,
                    channels=1,
                    sample_format="pcm_f32le",
                    payload=curve.tobytes(),
                    layout="extensible",
                )
            )
            out_dir = root / "analysis_ctl"
            rc = cli_main(
                ["wav", str(wav_path), "--category", "control_signal", "--out-dir", str(out_dir)]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "gain-curve.png").is_file())
            self.assertTrue((out_dir / "attenuation-db.png").is_file())
            self.assertTrue((out_dir / "analysis-sheet.png").is_file())
            self.assertFalse((out_dir / "spectrogram.png").exists())
            for png_name in ("gain-curve.png", "attenuation-db.png", "analysis-sheet.png"):
                with Image.open(out_dir / png_name) as img:
                    img.verify()
            m = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertIsNone(m["loudness"]["true_peak_dbtp"])
            self.assertIsNotNone(m["control_signal"])
            self.assertAlmostEqual(m["control_signal"]["min_gain_db"], -6.0, delta=0.02)

    def test_package_and_batch_cli_smoke_on_real_m70c_package(self):
        from PIL import Image
        from scripts.av_lab.analyze_audio import main as cli_main

        real_pkg = REPO_ROOT / "out" / "sfx-preview-demo" / "m7.0c" / "02-recipe-hazard-grind-solo"
        if not (real_pkg / "audio-preview-manifest.json").is_file():
            self.skipTest("M7.0C demo corpus not present on disk")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg_out = root / "pkg_out"
            rc = cli_main(
                ["package", str(real_pkg), "--include-components", "--out-dir", str(pkg_out)]
            )
            self.assertEqual(rc, 0)
            summary = json.loads((pkg_out / "package-analysis.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["audio_analysis_schema_version"], 1)
            self.assertEqual(summary["status"], "COMPLETE")
            self.assertGreaterEqual(len(summary["component_energy_groups"]), 1)
            self.assertAlmostEqual(
                summary["component_energy_groups"][0]["linear_sum_max_abs_err"], 0.0, delta=1e-6
            )
            self.assertTrue((pkg_out / "REPORT.md").is_file())

            batch_out = root / "batch_out"
            rc_b = cli_main(
                ["batch", "--package", str(real_pkg), "--out-dir", str(batch_out)]
            )
            self.assertEqual(rc_b, 0)
            bs = json.loads((batch_out / "batch-summary.json").read_text(encoding="utf-8"))
            self.assertEqual(bs["status"], "COMPLETE")
            self.assertEqual(len(bs["items"]), 1)
            self.assertTrue((batch_out / "BATCH_REPORT.md").is_file())
            sheet_png = next(batch_out.rglob("analysis-sheet.png"))
            with Image.open(sheet_png) as img:
                img.verify()

    def test_partial_failure_status_and_manifest_path_traversal_rejection(self):
        from scripts.av_lab.analyze_audio import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "bad_pkg"
            pkg.mkdir()
            good_wav = pkg / "recipe_voice.wav"
            t = np.arange(2400, dtype=np.float64) / 48000.0
            good_payload = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype("<f4").tobytes()
            good_bytes = _build_wav_bytes(
                sample_rate=48000,
                channels=1,
                sample_format="pcm_f32le",
                payload=good_payload,
                layout="extensible",
            )
            good_wav.write_bytes(good_bytes)
            manifest = {
                "audio_preview_schema_version": 1,
                "mode": "recipe",
                "status": "COMPLETE",
                "artifacts": {
                    "recipes": [
                        {
                            "path": "recipe_voice.wav",
                            "slug": "good-recipe",
                            "sfx_kind": "ImpactPunch",
                            "sha256_file": hashlib.sha256(good_bytes).hexdigest(),
                            "sha256_pcm": hashlib.sha256(good_payload).hexdigest(),
                            "observation_boundary": 2,
                            "audio_provenance_class": "isolated_diagnostic_pre_master",
                            "nonlinear_master_applied": False,
                        }
                    ],
                    # Malicious manifest-relative traversal path must be caught per-target -> PARTIAL + non-zero exit
                    "audition_mastered": {
                        "path": "../escape.wav",
                        "observation_boundary": 6,
                        "audio_provenance_class": "diagnostic_rerender_mastered",
                        "nonlinear_master_applied": True,
                    },
                    "components": [],
                },
                "omitted_component_exports": [],
            }
            (pkg / "audio-preview-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            out_dir = root / "partial_out"
            rc = cli_main(["package", str(pkg), "--out-dir", str(out_dir)])
            self.assertNotEqual(rc, 0)
            summary = json.loads((out_dir / "package-analysis.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "PARTIAL")
            self.assertEqual(len(summary["targets"]), 1)
            self.assertEqual(len(summary["errors"]), 1)
            self.assertIn("..", summary["errors"][0]["error"])


if __name__ == "__main__":
    unittest.main()
