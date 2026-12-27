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

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    use std::fmt::Write;
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn run_capture_duel(
    out_mp4: &Path,
    capture_dir: Option<&Path>,
    max_ticks: &str,
) -> Result<std::process::Output, Box<dyn std::error::Error>> {
    let mut cmd = Command::new(sim_cli_bin());
    cmd.args([
        "render",
        "--left",
        "demon_katana",
        "--right",
        "aegis_shield",
        "--seed",
        "48209",
        "--aspect",
        "9:16",
        "--theme",
        "colosseum",
        "--ultimates",
        "on",
        "--ultimate-mode",
        "signature",
        "--intro-announcer",
        "disabled",
        "--max-ticks",
        max_ticks,
        "--out",
        out_mp4.to_str().ok_or("non-utf8 path")?,
    ]);
    if let Some(dir) = capture_dir {
        cmd.args(["--capture-dir", dir.to_str().ok_or("non-utf8 path")?]);
    }
    Ok(cmd.output()?)
}

fn probe_mp4_streams(
    mp4_path: &Path,
    expected_frames: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    let mp4_str = mp4_path.to_str().ok_or("non-utf8 mp4 path")?;
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-count_frames",
            mp4_str,
        ])
        .output()?;
    assert!(
        probe.status.success(),
        "ffprobe failed for {mp4_str}: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let json: Value = serde_json::from_slice(&probe.stdout)?;
    let streams = json
        .get("streams")
        .and_then(Value::as_array)
        .ok_or("missing streams")?;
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
    assert_eq!(
        video.get("nb_read_frames").and_then(Value::as_str),
        Some(expected_frames.to_string().as_str())
    );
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
    Ok(())
}

fn dir_disk_bytes(dir: &Path) -> std::io::Result<u64> {
    let mut total = 0_u64;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            total = total.saturating_add(dir_disk_bytes(&path)?);
        } else {
            total = total.saturating_add(entry.metadata()?.len());
        }
    }
    Ok(total)
}

fn verify_capture_timelines_and_manifest_accounting(
    capture_dir: &Path,
    manifest: &Value,
    expected_hash: &str,
    expected_frames: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    let resolved: Value =
        serde_json::from_slice(&fs::read(capture_dir.join("resolved-config.json"))?)?;
    assert!(
        resolved
            .get("contestants")
            .and_then(Value::as_array)
            .is_some()
    );
    assert_eq!(
        manifest
            .pointer("/configuration_fingerprint/version")
            .and_then(Value::as_u64),
        Some(1)
    );
    assert_eq!(
        manifest
            .pointer("/configuration_fingerprint/path_identity_lossless")
            .and_then(Value::as_bool),
        Some(true)
    );
    assert_eq!(
        manifest
            .pointer("/configuration_fingerprint/value")
            .and_then(Value::as_str)
            .map(str::len),
        Some(64)
    );
    assert_eq!(
        manifest
            .pointer("/export_settings/procedural_sfx_enabled")
            .and_then(Value::as_bool),
        Some(true)
    );
    assert_eq!(
        manifest
            .pointer("/result/final_export_audio_enabled")
            .and_then(Value::as_bool),
        Some(true)
    );
    assert_eq!(
        manifest
            .get("retained_staging_files")
            .and_then(Value::as_array)
            .map(Vec::len),
        Some(0)
    );
    assert_eq!(
        manifest.get("resource_usage_bytes").and_then(Value::as_u64),
        Some(dir_disk_bytes(capture_dir)?)
    );

    let sim_lines: Vec<Value> = fs::read_to_string(capture_dir.join("simulation.jsonl"))?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    assert_eq!(sim_lines.len() as u64, expected_frames);
    assert_eq!(
        sim_lines
            .last()
            .and_then(|r| r.get("state_hash_sha256"))
            .and_then(Value::as_str),
        Some(expected_hash)
    );

    let event_lines: Vec<Value> = fs::read_to_string(capture_dir.join("events.jsonl"))?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    for row in &event_lines {
        assert!(
            row.get("original_event_ordinal")
                .and_then(Value::as_u64)
                .is_some()
        );
    }

    let pres_lines: Vec<Value> = fs::read_to_string(capture_dir.join("presentation.jsonl"))?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    let encoder_frames = pres_lines
        .iter()
        .filter(|r| r.get("kind").and_then(Value::as_str) == Some("encoder_frame"))
        .count();
    assert_eq!(encoder_frames as u64, expected_frames);
    for audio_ev in pres_lines
        .iter()
        .filter(|r| r.get("kind").and_then(Value::as_str) == Some("audio_event"))
    {
        assert!(
            matches!(
                audio_ev.get("batch_kind").and_then(Value::as_str),
                Some("all" | "blow" | "elimination")
            ),
            "audio_event must carry batch_kind: {audio_ev}"
        );
    }
    Ok(())
}

fn verify_initial_snapshot(
    capture_dir: &Path,
    manifest: &Value,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut config: sim_core::MatchConfig =
        serde_json::from_slice(&fs::read(capture_dir.join("resolved-config.json"))?)?;
    config.seed = manifest
        .get("effective_seed")
        .and_then(Value::as_u64)
        .ok_or("missing effective seed")?;
    let world = sim_core::SimulationWorld::try_new(&config)?;
    let initial = world.snapshot();
    assert_eq!(
        manifest
            .pointer("/initial_pre_step/simulation_tick")
            .and_then(Value::as_u64),
        Some(0),
        "missing pre-step observation"
    );
    assert_eq!(
        manifest
            .pointer("/initial_pre_step/state_hash_sha256")
            .and_then(Value::as_str),
        Some(initial.state_hash_sha256().as_str())
    );
    let observed_snapshot: sim_core::RenderSnapshot = serde_json::from_value(
        manifest
            .pointer("/initial_pre_step/snapshot")
            .cloned()
            .ok_or("missing initial snapshot")?,
    )?;
    assert_eq!(observed_snapshot, initial);
    Ok(())
}

fn verify_capture_sidecar(
    capture_dir: &Path,
    expected_hash: &str,
    expected_frames: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    let manifest: Value = serde_json::from_slice(&fs::read(capture_dir.join("manifest.json"))?)?;
    verify_initial_snapshot(capture_dir, &manifest)?;
    assert_eq!(
        manifest
            .get("capture_schema_version")
            .and_then(Value::as_u64),
        Some(1)
    );
    assert_eq!(
        manifest.get("status").and_then(Value::as_str),
        Some("COMPLETE")
    );
    assert!(
        manifest
            .get("renderer")
            .and_then(|r| r.get("adapter"))
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty()),
        "manifest must record selected WGPU adapter"
    );
    assert!(
        manifest
            .get("renderer")
            .and_then(|r| r.get("backend"))
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty()),
        "manifest must record selected WGPU backend"
    );
    assert_eq!(
        manifest
            .get("result")
            .and_then(|r| r.get("final_state_hash"))
            .and_then(Value::as_str),
        Some(expected_hash)
    );
    assert_eq!(
        manifest
            .get("result")
            .and_then(|r| r.get("output_frames"))
            .and_then(Value::as_u64),
        Some(expected_frames)
    );

    let wav_bytes = fs::read(capture_dir.join("audio/mastered_sfx_pcm.wav"))?;
    assert_eq!(
        manifest
            .get("audio")
            .and_then(|a| a.get("sample_frames"))
            .and_then(Value::as_u64),
        Some(expected_frames * 800)
    );
    assert_eq!(
        manifest
            .get("audio")
            .and_then(|a| a.get("sha256_file"))
            .and_then(Value::as_str),
        Some(sha256_hex(&wav_bytes).as_str())
    );
    assert_eq!(
        manifest
            .get("audio")
            .and_then(|a| a.get("sha256_pcm"))
            .and_then(Value::as_str),
        Some(sha256_hex(wav_bytes.get(44..).ok_or("short wav")?).as_str())
    );

    let frames = manifest
        .get("frames")
        .and_then(Value::as_array)
        .ok_or("missing frames array")?;
    assert!(!frames.is_empty() && frames.len() <= 16);
    for entry in frames {
        let rel = entry
            .get("path")
            .and_then(Value::as_str)
            .ok_or("missing frame path")?;
        let rgba = fs::read(capture_dir.join(rel))?;
        assert_eq!(rgba.len(), 1080 * 1920 * 4);
        assert_eq!(
            entry.get("sha256").and_then(Value::as_str),
            Some(sha256_hex(&rgba).as_str())
        );
    }
    verify_capture_timelines_and_manifest_accounting(
        capture_dir,
        &manifest,
        expected_hash,
        expected_frames,
    )?;
    Ok(())
}

#[test]
fn cli_render_capture_dir_writes_complete_sidecar_and_isolates_existing_dir()
-> Result<(), Box<dyn std::error::Error>> {
    let out_dir =
        std::env::temp_dir().join(format!("sim_cli_render_capture_{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    fs::create_dir_all(&out_dir)?;

    let baseline_mp4 = out_dir.join("observer_off.mp4");
    let captured_mp4 = out_dir.join("observer_on.mp4");
    let capture_dir = out_dir.join("capture");

    let run_off = run_capture_duel(&baseline_mp4, None, "20")?;
    assert!(
        run_off.status.success(),
        "observer-off render failed: {}",
        String::from_utf8_lossy(&run_off.stderr)
    );
    let run_on = run_capture_duel(&captured_mp4, Some(&capture_dir), "20")?;
    assert!(
        run_on.status.success(),
        "observer-on render failed: {}",
        String::from_utf8_lossy(&run_on.stderr)
    );

    let extract_field = |stdout: &str, key: &str| -> Option<String> {
        stdout
            .split_whitespace()
            .find_map(|tok| tok.strip_prefix(key).map(str::to_owned))
    };
    let off_stdout = String::from_utf8_lossy(&run_off.stdout);
    let on_stdout = String::from_utf8_lossy(&run_on.stdout);
    let expected_hash = extract_field(&off_stdout, "hash=").ok_or("missing hash=")?;
    assert_eq!(
        Some(expected_hash.as_str()),
        extract_field(&on_stdout, "hash=").as_deref(),
        "observer must preserve final_state_hash"
    );
    assert_eq!(
        extract_field(&off_stdout, "frames="),
        extract_field(&on_stdout, "frames="),
        "observer must preserve output frame count"
    );

    probe_mp4_streams(&baseline_mp4, 20)?;
    probe_mp4_streams(&captured_mp4, 20)?;
    verify_capture_sidecar(&capture_dir, &expected_hash, 20)?;

    // Existing capture directory is never overwritten and does not abort MP4 export.
    let sentinel = capture_dir.join("sentinel.txt");
    fs::write(&sentinel, b"immutable")?;
    let existing_mp4 = out_dir.join("existing_dir_export.mp4");
    let run_existing = run_capture_duel(&existing_mp4, Some(&capture_dir), "5")?;
    assert!(
        run_existing.status.success(),
        "existing --capture-dir must not abort MP4 export: {}",
        String::from_utf8_lossy(&run_existing.stderr)
    );
    assert!(
        String::from_utf8_lossy(&run_existing.stderr).contains("CAPTURE FAILED"),
        "existing --capture-dir must report CAPTURE FAILED on stderr"
    );
    assert_eq!(fs::read(&sentinel)?, b"immutable");
    assert!(existing_mp4.metadata()?.len() > 0);

    // Production export failure (invalid --bgm path) exits non-zero and writes status=FAILED.
    let failed_capture_dir = out_dir.join("capture_failed_export");
    let failed_mp4 = out_dir.join("failed_export.mp4");
    let failed_run = Command::new(sim_cli_bin())
        .args([
            "render",
            "--left",
            "demon_katana",
            "--right",
            "aegis_shield",
            "--seed",
            "48209",
            "--aspect",
            "9:16",
            "--max-ticks",
            "5",
            "--bgm",
            out_dir
                .join("definitely_missing_bgm.wav")
                .to_str()
                .ok_or("non-utf8 path")?,
            "--out",
            failed_mp4.to_str().ok_or("non-utf8 path")?,
            "--capture-dir",
            failed_capture_dir.to_str().ok_or("non-utf8 path")?,
        ])
        .output()?;
    assert!(
        !failed_run.status.success(),
        "missing --bgm must fail production export"
    );
    let failed_manifest: Value =
        serde_json::from_slice(&fs::read(failed_capture_dir.join("manifest.json"))?)?;
    assert_eq!(
        failed_manifest.get("status").and_then(Value::as_str),
        Some("FAILED")
    );
    assert!(failed_manifest.get("result").is_none());

    let _ = fs::remove_dir_all(&out_dir);
    Ok(())
}
