//! AC-4b & AC-4c: End-to-end `sim-cli render` MP4 + `ffprobe` verification and error handling.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

fn sim_cli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_sim-cli")
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

#[test]
fn cli_render_exports_valid_60fps_mp4_verified_by_ffprobe() -> Result<(), Box<dyn std::error::Error>>
{
    let match_path = workspace_root().join("assets/arenas/colosseum_mvp.json");
    let out_dir = std::env::temp_dir().join(format!("sim_cli_render_ac4b_{}", std::process::id()));
    let out_mp4 = out_dir.join("shorts_ac4b_test.mp4");
    let _ = fs::remove_dir_all(&out_dir);

    let match_str = match_path.to_str().ok_or("non-utf8 match path")?;
    let out_str = out_mp4.to_str().ok_or("non-utf8 out path")?;

    let render_output = Command::new(sim_cli_bin())
        .args([
            "render",
            "--match",
            match_str,
            "--seed",
            "48243",
            "--aspect",
            "9:16",
            "--max-ticks",
            "60",
            "--out",
            out_str,
        ])
        .output()?;

    assert!(
        render_output.status.success(),
        "sim-cli render failed: stdout={}, stderr={}",
        String::from_utf8_lossy(&render_output.stdout),
        String::from_utf8_lossy(&render_output.stderr)
    );
    assert!(out_mp4.exists(), "rendered MP4 should exist");

    // Verify MP4 integrity via `ffprobe`.
    let probe_output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            out_str,
        ])
        .output()?;

    assert!(
        probe_output.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&probe_output.stderr)
    );

    let probe_json: Value = serde_json::from_slice(&probe_output.stdout)?;
    let streams = probe_json
        .get("streams")
        .and_then(Value::as_array)
        .ok_or("missing streams array in ffprobe output")?;

    let video = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("video"))
        .ok_or("MP4 must contain a video stream")?;
    assert_eq!(
        video.get("codec_name").and_then(Value::as_str),
        Some("h264")
    );
    assert_eq!(
        video.get("pix_fmt").and_then(Value::as_str),
        Some("yuv420p")
    );
    assert_eq!(
        video.get("r_frame_rate").and_then(Value::as_str),
        Some("60/1")
    );
    assert_eq!(video.get("width").and_then(Value::as_u64), Some(1080));
    assert_eq!(video.get("height").and_then(Value::as_u64), Some(1920));

    let duration_str = probe_json
        .get("format")
        .and_then(|f| f.get("duration"))
        .and_then(Value::as_str)
        .ok_or("missing format.duration in ffprobe output")?;
    let duration: f64 = duration_str.parse()?;
    assert!(
        duration > 0.5,
        "MP4 duration must be > 0.5s for 60 ticks, got {duration}"
    );

    let audio = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("audio"))
        .ok_or("MP4 must contain a valid synchronized audio stream")?;
    assert_eq!(audio.get("codec_name").and_then(Value::as_str), Some("aac"));
    assert_eq!(
        audio.get("sample_rate").and_then(Value::as_str),
        Some("48000")
    );
    assert_eq!(audio.get("channels").and_then(Value::as_u64), Some(2));

    let _ = fs::remove_dir_all(&out_dir);
    Ok(())
}

#[test]
fn cli_render_rejects_invalid_aspect_and_invalid_output_path()
-> Result<(), Box<dyn std::error::Error>> {
    let match_path = workspace_root().join("assets/arenas/colosseum_mvp.json");
    let match_str = match_path.to_str().ok_or("non-utf8 match path")?;
    let temp_dir = std::env::temp_dir();
    let temp_dir_str = temp_dir.to_str().ok_or("non-utf8 temp dir")?;

    // 1. Invalid aspect ratio -> non-zero exit without panic.
    let bad_aspect_out = temp_dir.join("unused_invalid_aspect.mp4");
    let bad_aspect = Command::new(sim_cli_bin())
        .args([
            "render",
            "--match",
            match_str,
            "--seed",
            "48243",
            "--aspect",
            "4:3",
            "--max-ticks",
            "10",
            "--out",
            bad_aspect_out.to_str().ok_or("non-utf8 out path")?,
        ])
        .output()?;
    assert!(
        !bad_aspect.status.success(),
        "invalid --aspect must exit non-zero"
    );

    // 2. Output path pointing to an existing directory -> non-zero exit without panic.
    let bad_out = Command::new(sim_cli_bin())
        .args([
            "render",
            "--match",
            match_str,
            "--seed",
            "48243",
            "--aspect",
            "16:9",
            "--max-ticks",
            "10",
            "--out",
            temp_dir_str,
        ])
        .output()?;
    assert!(
        !bad_out.status.success(),
        "directory as --out must exit non-zero"
    );

    // 3. Missing match file -> non-zero exit without panic.
    let missing_out = temp_dir.join("unused_missing_match.mp4");
    let missing_match = Command::new(sim_cli_bin())
        .args([
            "render",
            "--match",
            "assets/arenas/does_not_exist_ac4c.json",
            "--seed",
            "48243",
            "--out",
            missing_out.to_str().ok_or("non-utf8 out path")?,
        ])
        .output()?;
    assert!(
        !missing_match.status.success(),
        "missing match file must exit non-zero"
    );

    Ok(())
}

/// Writes a valid 0.5-second 48 kHz 16-bit stereo PCM WAV file (shorter than a 1.0s video to
/// exercise FFmpeg `-stream_loop -1`, trimming, volume scaling, and fade-out).
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn write_short_test_wav(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let sample_rate: u32 = 48_000;
    let channels: u16 = 2;
    let bits_per_sample: u16 = 16;
    let frame_count: u32 = 24_000; // 0.5s
    let data_bytes: u32 = frame_count * u32::from(channels) * u32::from(bits_per_sample / 8);
    let riff_size: u32 = 36 + data_bytes;
    let byte_rate: u32 = sample_rate * u32::from(channels) * u32::from(bits_per_sample / 8);
    let block_align: u16 = channels * (bits_per_sample / 8);

    let mut buf = Vec::with_capacity((44 + data_bytes) as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16_u32.to_le_bytes());
    buf.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&bits_per_sample.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());

    for i in 0..frame_count {
        let t = (i as f32) / (sample_rate as f32);
        let sample =
            ((std::f32::consts::TAU * 220.0 * t).sin() * 0.25 * f32::from(i16::MAX)) as i16;
        buf.extend_from_slice(&sample.to_le_bytes());
        buf.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, buf)?;
    Ok(())
}

#[test]
fn cli_render_with_bgm_wav_exports_valid_60fps_mp4_verified_by_ffprobe()
-> Result<(), Box<dyn std::error::Error>> {
    let match_path = workspace_root().join("assets/arenas/colosseum_mvp.json");
    let out_dir = std::env::temp_dir().join(format!("sim_cli_render_bgm_{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    fs::create_dir_all(&out_dir)?;

    let bgm_wav = out_dir.join("short_bgm.wav");
    write_short_test_wav(&bgm_wav)?;
    let out_mp4 = out_dir.join("shorts_with_bgm.mp4");

    let match_str = match_path.to_str().ok_or("non-utf8 match path")?;
    let bgm_str = bgm_wav.to_str().ok_or("non-utf8 bgm path")?;
    let out_str = out_mp4.to_str().ok_or("non-utf8 out path")?;

    let render_output = Command::new(sim_cli_bin())
        .args([
            "render",
            "--match",
            match_str,
            "--seed",
            "48243",
            "--aspect",
            "9:16",
            "--max-ticks",
            "60",
            "--bgm",
            bgm_str,
            "--bgm-volume",
            "0.25",
            "--out",
            out_str,
        ])
        .output()?;

    assert!(
        render_output.status.success(),
        "sim-cli render with --bgm failed: stdout={}, stderr={}",
        String::from_utf8_lossy(&render_output.stdout),
        String::from_utf8_lossy(&render_output.stderr)
    );
    assert!(out_mp4.exists(), "rendered MP4 with BGM should exist");

    let probe_output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            out_str,
        ])
        .output()?;
    assert!(
        probe_output.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&probe_output.stderr)
    );

    let probe_json: Value = serde_json::from_slice(&probe_output.stdout)?;
    let streams = probe_json
        .get("streams")
        .and_then(Value::as_array)
        .ok_or("missing streams array in ffprobe output")?;

    let video = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("video"))
        .ok_or("MP4 must contain a video stream")?;
    assert_eq!(
        video.get("codec_name").and_then(Value::as_str),
        Some("h264")
    );
    assert_eq!(
        video.get("pix_fmt").and_then(Value::as_str),
        Some("yuv420p")
    );
    assert_eq!(
        video.get("r_frame_rate").and_then(Value::as_str),
        Some("60/1")
    );
    assert_eq!(video.get("width").and_then(Value::as_u64), Some(1080));
    assert_eq!(video.get("height").and_then(Value::as_u64), Some(1920));

    let audio = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("audio"))
        .ok_or("MP4 must contain a valid mixed audio stream")?;
    assert_eq!(audio.get("codec_name").and_then(Value::as_str), Some("aac"));
    assert_eq!(
        audio.get("sample_rate").and_then(Value::as_str),
        Some("48000")
    );
    assert_eq!(audio.get("channels").and_then(Value::as_u64), Some(2));

    let _ = fs::remove_dir_all(&out_dir);
    Ok(())
}

#[test]
fn cli_render_rejects_invalid_bgm_path_and_volume() -> Result<(), Box<dyn std::error::Error>> {
    let match_path = workspace_root().join("assets/arenas/colosseum_mvp.json");
    let match_str = match_path.to_str().ok_or("non-utf8 match path")?;
    let temp_dir = std::env::temp_dir();
    let out_mp4 = temp_dir.join(format!("unused_invalid_bgm_{}.mp4", std::process::id()));
    let out_str = out_mp4.to_str().ok_or("non-utf8 out path")?;

    // 1. Missing BGM file -> non-zero exit.
    let missing_bgm = Command::new(sim_cli_bin())
        .args([
            "render",
            "--match",
            match_str,
            "--seed",
            "48243",
            "--max-ticks",
            "10",
            "--bgm",
            "assets/audio/bgm/does_not_exist_m45.mp3",
            "--out",
            out_str,
        ])
        .output()?;
    assert!(
        !missing_bgm.status.success(),
        "missing --bgm file must exit non-zero"
    );

    // 2. BGM volume > 1.0 -> non-zero exit.
    let high_vol = Command::new(sim_cli_bin())
        .args([
            "render",
            "--match",
            match_str,
            "--seed",
            "48243",
            "--max-ticks",
            "10",
            "--bgm-volume",
            "1.5",
            "--out",
            out_str,
        ])
        .output()?;
    assert!(
        !high_vol.status.success(),
        "--bgm-volume > 1.0 must exit non-zero"
    );

    // 3. Negative BGM volume -> non-zero exit.
    let neg_vol = Command::new(sim_cli_bin())
        .args([
            "render",
            "--match",
            match_str,
            "--seed",
            "48243",
            "--max-ticks",
            "10",
            "--bgm-volume=-0.1",
            "--out",
            out_str,
        ])
        .output()?;
    assert!(
        !neg_vol.status.success(),
        "negative --bgm-volume must exit non-zero"
    );

    Ok(())
}

#[test]
fn cli_render_with_ultimates_on_exports_valid_60fps_mp4_verified_by_ffprobe()
-> Result<(), Box<dyn std::error::Error>> {
    let match_path = workspace_root().join("assets/arenas/colosseum_mvp.json");
    let out_dir = std::env::temp_dir().join(format!("sim_cli_render_ult_{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    let out_mp4 = out_dir.join("shorts_ult_on.mp4");

    let match_str = match_path.to_str().ok_or("non-utf8 match path")?;
    let out_str = out_mp4.to_str().ok_or("non-utf8 out path")?;

    let render_output = Command::new(sim_cli_bin())
        .args([
            "render",
            "--match",
            match_str,
            "--seed",
            "48243",
            "--aspect",
            "9:16",
            "--max-ticks",
            "60",
            "--ultimates",
            "on",
            "--out",
            out_str,
        ])
        .output()?;
    assert!(
        render_output.status.success(),
        "sim-cli render --ultimates on failed: stdout={}, stderr={}",
        String::from_utf8_lossy(&render_output.stdout),
        String::from_utf8_lossy(&render_output.stderr)
    );
    let stdout = String::from_utf8_lossy(&render_output.stdout);
    assert!(
        stdout.contains("ultimates=on"),
        "expected render output to report ultimates=on, got: {stdout}"
    );
    assert!(out_mp4.exists(), "rendered MP4 must exist");

    let probe_output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            out_str,
        ])
        .output()?;
    assert!(
        probe_output.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&probe_output.stderr)
    );

    let probe_json: Value = serde_json::from_slice(&probe_output.stdout)?;
    let streams = probe_json
        .get("streams")
        .and_then(Value::as_array)
        .ok_or("missing streams array in ffprobe output")?;
    let video = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("video"))
        .ok_or("missing video stream")?;
    assert_eq!(
        video.get("codec_name").and_then(Value::as_str),
        Some("h264")
    );
    assert_eq!(
        video.get("pix_fmt").and_then(Value::as_str),
        Some("yuv420p")
    );
    assert_eq!(
        video.get("r_frame_rate").and_then(Value::as_str),
        Some("60/1")
    );
    assert_eq!(video.get("width").and_then(Value::as_u64), Some(1080));
    assert_eq!(video.get("height").and_then(Value::as_u64), Some(1920));

    let audio = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("audio"))
        .ok_or("missing audio stream")?;
    assert_eq!(audio.get("codec_name").and_then(Value::as_str), Some("aac"));
    assert_eq!(
        audio.get("sample_rate").and_then(Value::as_str),
        Some("48000")
    );
    assert_eq!(audio.get("channels").and_then(Value::as_u64), Some(2));

    let _ = fs::remove_dir_all(&out_dir);
    Ok(())
}

#[test]
fn cli_render_with_left_right_ranged_matchup_exports_valid_mp4_verified_by_ffprobe()
-> Result<(), Box<dyn std::error::Error>> {
    let out_dir = std::env::temp_dir().join(format!("sim_cli_render_m5b_{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    let out_mp4 = out_dir.join("bow_vs_wand_test.mp4");
    let out_str = out_mp4.to_str().ok_or("non-utf8 out path")?;

    let render_output = Command::new(sim_cli_bin())
        .args([
            "render",
            "--left",
            "titan_bow",
            "--right",
            "arcane_wand",
            "--seed",
            "48243",
            "--aspect",
            "9:16",
            "--max-ticks",
            "60",
            "--ultimates",
            "on",
            "--out",
            out_str,
        ])
        .output()?;
    assert!(
        render_output.status.success(),
        "sim-cli render --left titan_bow --right arcane_wand failed: stdout={}, stderr={}",
        String::from_utf8_lossy(&render_output.stdout),
        String::from_utf8_lossy(&render_output.stderr)
    );
    assert!(out_mp4.exists(), "rendered ranged MP4 must exist");

    let probe_output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            out_str,
        ])
        .output()?;
    assert!(
        probe_output.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&probe_output.stderr)
    );
    let probe_json: Value = serde_json::from_slice(&probe_output.stdout)?;
    let streams = probe_json
        .get("streams")
        .and_then(Value::as_array)
        .ok_or("missing streams array in ffprobe output")?;
    let video = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("video"))
        .ok_or("missing video stream")?;
    assert_eq!(
        video.get("codec_name").and_then(Value::as_str),
        Some("h264")
    );
    assert_eq!(
        video.get("r_frame_rate").and_then(Value::as_str),
        Some("60/1")
    );
    assert_eq!(video.get("width").and_then(Value::as_u64), Some(1080));
    assert_eq!(video.get("height").and_then(Value::as_u64), Some(1920));

    let _ = fs::remove_dir_all(&out_dir);
    Ok(())
}

#[test]
fn cli_render_with_voice_bank_and_bgm_automix_exports_valid_mp4()
-> Result<(), Box<dyn std::error::Error>> {
    let out_dir =
        std::env::temp_dir().join(format!("sim_cli_render_automix_{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    let voice_dir = out_dir.join("voice_bank");
    fs::create_dir_all(&voice_dir)?;

    // Seed a tiny synthetic voice bank (48 kHz stereo PCM16 WAVs) + short BGM wav.
    for clip in ["primal_spear", "versus", "arcane_wand", "ko", "wins"] {
        write_short_test_wav(&voice_dir.join(format!("{clip}.wav")))?;
    }
    let bgm_wav = out_dir.join("bgm.wav");
    write_short_test_wav(&bgm_wav)?;

    let out_mp4 = out_dir.join("automix_test.mp4");
    let voice_str = voice_dir.to_str().ok_or("non-utf8 voice dir")?;
    let bgm_str = bgm_wav.to_str().ok_or("non-utf8 bgm path")?;
    let out_str = out_mp4.to_str().ok_or("non-utf8 out path")?;

    let render_output = Command::new(sim_cli_bin())
        .args([
            "render",
            "--left",
            "primal_spear",
            "--right",
            "arcane_wand",
            "--seed",
            "48272",
            "--aspect",
            "9:16",
            "--max-ticks",
            "60",
            "--voice-bank",
            voice_str,
            "--bgm",
            bgm_str,
            "--bgm-start",
            "0.1",
            "--bgm-db",
            "-17.0",
            "--sfx-db",
            "-1.5",
            "--announcer-db",
            "0.0",
            "--out",
            out_str,
        ])
        .output()?;
    assert!(
        render_output.status.success(),
        "sim-cli render with auto-mix failed: stdout={}, stderr={}",
        String::from_utf8_lossy(&render_output.stdout),
        String::from_utf8_lossy(&render_output.stderr)
    );
    assert!(out_mp4.exists(), "rendered auto-mix MP4 must exist");

    let probe_output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            out_str,
        ])
        .output()?;
    assert!(probe_output.status.success());
    let probe_json: Value = serde_json::from_slice(&probe_output.stdout)?;
    let streams = probe_json
        .get("streams")
        .and_then(Value::as_array)
        .ok_or("missing streams array in ffprobe output")?;
    let audio = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("audio"))
        .ok_or("missing audio stream")?;
    assert_eq!(audio.get("codec_name").and_then(Value::as_str), Some("aac"));
    assert_eq!(
        audio.get("sample_rate").and_then(Value::as_str),
        Some("48000")
    );
    assert_eq!(audio.get("channels").and_then(Value::as_u64), Some(2));

    let _ = fs::remove_dir_all(&out_dir);
    Ok(())
}

#[test]
fn cli_render_rejects_invalid_voice_bank_and_bgm_start() -> Result<(), Box<dyn std::error::Error>> {
    let out_dir =
        std::env::temp_dir().join(format!("sim_cli_render_automix_err_{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    fs::create_dir_all(&out_dir)?;

    let bgm_wav = out_dir.join("bgm.wav");
    write_short_test_wav(&bgm_wav)?;
    let out_mp4 = out_dir.join("unused.mp4");
    let bgm_str = bgm_wav.to_str().ok_or("non-utf8 bgm path")?;
    let out_str = out_mp4.to_str().ok_or("non-utf8 out path")?;

    let bad_vb = Command::new(sim_cli_bin())
        .args([
            "render",
            "--left",
            "primal_spear",
            "--right",
            "arcane_wand",
            "--seed",
            "48272",
            "--max-ticks",
            "10",
            "--voice-bank",
            "assets/voice_bank_does_not_exist_automix",
            "--out",
            out_str,
        ])
        .output()?;
    assert!(
        !bad_vb.status.success(),
        "non-existent --voice-bank directory must exit non-zero"
    );

    let neg_start = Command::new(sim_cli_bin())
        .args([
            "render",
            "--left",
            "primal_spear",
            "--right",
            "arcane_wand",
            "--seed",
            "48272",
            "--max-ticks",
            "10",
            "--bgm",
            bgm_str,
            "--bgm-start",
            "-2.0",
            "--out",
            out_str,
        ])
        .output()?;
    assert!(
        !neg_start.status.success(),
        "negative --bgm-start must exit non-zero"
    );

    let _ = fs::remove_dir_all(&out_dir);
    Ok(())
}

#[test]
fn cli_render_supports_theme_flag_for_colosseum_and_dark_fallback()
-> Result<(), Box<dyn std::error::Error>> {
    let out_dir = std::env::temp_dir().join(format!("sim_cli_render_theme_{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    fs::create_dir_all(&out_dir)?;
    for theme in ["colosseum", "dark"] {
        let out_mp4 = out_dir.join(format!("shorts_{theme}.mp4"));
        let out_str = out_mp4.to_str().ok_or("non-utf8 out path")?;
        let output = Command::new(sim_cli_bin())
            .args([
                "render",
                "--left",
                "demon_katana",
                "--right",
                "dragon_slayer",
                "--seed",
                "48351",
                "--aspect",
                "9:16",
                "--theme",
                theme,
                "--max-ticks",
                "20",
                "--no-audio",
                "--out",
                out_str,
            ])
            .output()?;
        assert!(
            output.status.success(),
            "sim-cli render --theme {theme} failed: stdout={}, stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(out_mp4.is_file(), "expected rendered MP4 for theme {theme}");
    }

    let _ = fs::remove_dir_all(&out_dir);
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn cli_render_retention_hook_preserves_hash_trims_duration_and_has_zero_av_drift()
-> Result<(), Box<dyn std::error::Error>> {
    let out_dir = std::env::temp_dir().join(format!(
        "sim_cli_render_retention_hook_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&out_dir);
    let voice_dir = out_dir.join("voice_bank");
    fs::create_dir_all(&voice_dir)?;
    for clip in [
        "demon_katana",
        "versus",
        "executioner_axe",
        "fight",
        "ko",
        "wins",
    ] {
        write_short_test_wav(&voice_dir.join(format!("{clip}.wav")))?;
    }
    let bgm_wav = out_dir.join("bgm.wav");
    write_short_test_wav(&bgm_wav)?;

    let baseline_mp4 = out_dir.join("baseline.mp4");
    let hook_mp4 = out_dir.join("hook_opt2.mp4");
    let voice_str = voice_dir.to_str().ok_or("non-utf8 voice dir")?;
    let bgm_str = bgm_wav.to_str().ok_or("non-utf8 bgm path")?;
    let base_str = baseline_mp4.to_str().ok_or("non-utf8 base path")?;
    let hook_str = hook_mp4.to_str().ok_or("non-utf8 hook path")?;

    // Match 14 (`demon_katana` vs `executioner_axe`, seed 49883) has first_contact ~ 1.30s.
    // Run 120 ticks (2.00s) so first_contact is reached while keeping test fast.
    let base_out = Command::new(sim_cli_bin())
        .args([
            "render",
            "--left",
            "demon_katana",
            "--right",
            "executioner_axe",
            "--seed",
            "49883",
            "--arena",
            "decagon",
            "--physics",
            "classic",
            "--aspect",
            "9:16",
            "--theme",
            "colosseum",
            "--ultimates",
            "on",
            "--voice-bank",
            voice_str,
            "--bgm",
            bgm_str,
            "--bgm-start",
            "0.1",
            "--max-ticks",
            "120",
            "--out",
            base_str,
        ])
        .output()?;
    assert!(
        base_out.status.success(),
        "baseline render failed: stdout={}, stderr={}",
        String::from_utf8_lossy(&base_out.stdout),
        String::from_utf8_lossy(&base_out.stderr)
    );

    let hook_out = Command::new(sim_cli_bin())
        .args([
            "render",
            "--left",
            "demon_katana",
            "--right",
            "executioner_axe",
            "--seed",
            "49883",
            "--arena",
            "decagon",
            "--physics",
            "classic",
            "--aspect",
            "9:16",
            "--theme",
            "colosseum",
            "--ultimates",
            "on",
            "--voice-bank",
            voice_str,
            "--bgm",
            bgm_str,
            "--bgm-start",
            "0.1",
            "--pre-contact-lead",
            "0.25",
            "--hook-callout",
            "PICK YOUR WINNER!",
            "--post-ko-secs",
            "1.4",
            "--max-ticks",
            "120",
            "--out",
            hook_str,
        ])
        .output()?;
    assert!(
        hook_out.status.success(),
        "retention hook render failed: stdout={}, stderr={}",
        String::from_utf8_lossy(&hook_out.stdout),
        String::from_utf8_lossy(&hook_out.stderr)
    );

    // Extract `hash=` from stdout and confirm 100% identical final_state_hash.
    let extract_hash = |stdout: &str| -> Option<String> {
        stdout
            .split_whitespace()
            .find_map(|tok| tok.strip_prefix("hash=").map(str::to_owned))
    };
    let base_stdout = String::from_utf8_lossy(&base_out.stdout);
    let hook_stdout = String::from_utf8_lossy(&hook_out.stdout);
    let base_hash = extract_hash(&base_stdout).ok_or("baseline stdout missing hash=")?;
    let hook_hash = extract_hash(&hook_stdout).ok_or("hook stdout missing hash=")?;
    assert_eq!(
        base_hash, hook_hash,
        "pre-contact trim must not change simulation final_state_hash"
    );

    // Probe both MP4s with ffprobe to verify trimmed duration and 0.000 ms A/V drift.
    let probe_av = |path: &str| -> Result<(f64, f64), Box<dyn std::error::Error>> {
        let output = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_streams",
                path,
            ])
            .output()?;
        assert!(output.status.success());
        let json: Value = serde_json::from_slice(&output.stdout)?;
        let streams = json
            .get("streams")
            .and_then(Value::as_array)
            .ok_or("missing streams")?;
        let v_dur: f64 = streams
            .iter()
            .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("video"))
            .and_then(|s| s.get("duration").and_then(Value::as_str))
            .ok_or("missing video duration")?
            .parse()?;
        let a_dur: f64 = streams
            .iter()
            .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("audio"))
            .and_then(|s| s.get("duration").and_then(Value::as_str))
            .ok_or("missing audio duration")?
            .parse()?;
        Ok((v_dur, a_dur))
    };

    let (base_v, _) = probe_av(base_str)?;
    let (hook_v, hook_a) = probe_av(hook_str)?;
    // Match 14 first contact is ~1.30s -> lead 0.25s trims ~1.05s from the 2.00s window.
    assert!(
        base_v - hook_v > 0.8 && base_v - hook_v < 1.3,
        "expected hook MP4 ({hook_v:.3}s) to be ~1.05s shorter than baseline ({base_v:.3}s)"
    );
    let av_drift_ms = (hook_v - hook_a).abs() * 1000.0;
    assert!(
        av_drift_ms < 0.001,
        "expected 0.000 ms A/V drift, got {av_drift_ms:.4} ms (v={hook_v:.6}s, a={hook_a:.6}s)"
    );

    // Reject negative --pre-contact-lead and --post-ko-secs cleanly.
    let bad_lead = Command::new(sim_cli_bin())
        .args([
            "render",
            "--left",
            "demon_katana",
            "--right",
            "executioner_axe",
            "--seed",
            "49883",
            "--pre-contact-lead",
            "-0.5",
            "--max-ticks",
            "10",
            "--out",
            hook_str,
        ])
        .output()?;
    assert!(
        !bad_lead.status.success(),
        "negative --pre-contact-lead must fail cleanly"
    );

    let bad_post_ko = Command::new(sim_cli_bin())
        .args([
            "render",
            "--left",
            "demon_katana",
            "--right",
            "executioner_axe",
            "--seed",
            "49883",
            "--post-ko-secs",
            "-1.0",
            "--max-ticks",
            "10",
            "--out",
            hook_str,
        ])
        .output()?;
    assert!(
        !bad_post_ko.status.success(),
        "negative --post-ko-secs must fail cleanly"
    );

    let _ = fs::remove_dir_all(&out_dir);
    Ok(())
}

#[test]
fn cli_render_accepts_intro_announcer_modes_and_rejects_invalid()
-> Result<(), Box<dyn std::error::Error>> {
    let out_dir =
        std::env::temp_dir().join(format!("sim_cli_render_intro_modes_{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    fs::create_dir_all(&out_dir)?;
    let out_mp4 = out_dir.join("render.mp4");
    let out_str = out_mp4.to_str().ok_or("non-utf8 out path")?;

    for mode in ["matchup", "fight-only", "fight-immediate", "disabled"] {
        let output = Command::new(sim_cli_bin())
            .args([
                "render",
                "--left",
                "demon_katana",
                "--right",
                "executioner_axe",
                "--seed",
                "49883",
                "--aspect",
                "9:16",
                "--intro-announcer",
                mode,
                "--max-ticks",
                "5",
                "--out",
                out_str,
            ])
            .output()?;
        assert!(
            output.status.success(),
            "`--intro-announcer {mode}` failed: stdout={}, stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let bad = Command::new(sim_cli_bin())
        .args([
            "render",
            "--left",
            "demon_katana",
            "--right",
            "executioner_axe",
            "--seed",
            "49883",
            "--intro-announcer",
            "bogus",
            "--max-ticks",
            "5",
            "--out",
            out_str,
        ])
        .output()?;
    assert!(
        !bad.status.success(),
        "invalid --intro-announcer value must fail cleanly"
    );

    let _ = fs::remove_dir_all(&out_dir);
    Ok(())
}
