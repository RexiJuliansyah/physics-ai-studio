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
