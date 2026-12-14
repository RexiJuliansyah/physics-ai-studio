//! End-to-end CLI tests for `sim-cli tournament` (Milestone 5.5).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;
use sim_core::{GrandFinalFormat, SeedHuntParams, TournamentBracket, TournamentConfig};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn sim_cli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_sim-cli")
}

fn unique_temp_dir(tag: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "sim_cli_tournament_{tag}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn sample_bo1_config(seed: u64) -> TournamentConfig {
    TournamentConfig {
        title: "Smoke Test Cup".to_owned(),
        tournament_seed: seed,
        ultimates: true,
        grand_final_format: GrandFinalFormat::Bo1,
        entrants: vec![
            "demon_katana".to_owned(),
            "dragon_slayer".to_owned(),
            "executioner_axe".to_owned(),
            "primal_spear".to_owned(),
            "aegis_shield".to_owned(),
            "colosseum_gladius".to_owned(),
            "titan_bow".to_owned(),
            "arcane_wand".to_owned(),
        ],
        seed_hunt: SeedHuntParams {
            min_duration_secs: 35.0,
            max_duration_secs: 45.0,
            max_attempts: 1,
        },
    }
}

fn probe_json(path: &Path) -> Result<Value, Box<dyn std::error::Error>> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
        ])
        .arg(path)
        .output()?;
    assert!(
        out.status.success(),
        "ffprobe failed on {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(serde_json::from_slice(&out.stdout)?)
}

#[test]
fn cli_tournament_rejects_invalid_config_without_panic() -> Result<(), Box<dyn std::error::Error>> {
    let dir = unique_temp_dir("invalid")?;
    let cfg_path = dir.join("bad_tournament.json");
    let out_dir = dir.join("out");

    let mut bad = sample_bo1_config(101);
    bad.entrants.truncate(4);
    fs::write(&cfg_path, serde_json::to_string_pretty(&bad)?)?;

    let output = Command::new(sim_cli_bin())
        .args(["tournament", "--config"])
        .arg(&cfg_path)
        .arg("--out-dir")
        .arg(&out_dir)
        .output()?;

    assert!(
        !output.status.success(),
        "invalid 4-entrant config must fail cleanly"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("entrants"),
        "expected entrants validation error in stderr, got: {stderr}"
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn cli_tournament_end_to_end_bo1_renders_all_outputs_and_supports_resume_and_guards_mismatch()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = unique_temp_dir("e2e_bo1")?;
    let cfg_path = dir.join("tournament.json");
    let out_dir = dir.join("out_cup");

    let cfg = sample_bo1_config(55_101);
    fs::write(&cfg_path, serde_json::to_string_pretty(&cfg)?)?;

    // Run 1: full fast BO1 tournament (`--max-ticks 15 --scene-frames 15`, 23 segments + concat + chapters + results).
    let run1 = Command::new(sim_cli_bin())
        .args(["tournament", "--config"])
        .arg(&cfg_path)
        .arg("--out-dir")
        .arg(&out_dir)
        .args(["--max-ticks", "15", "--scene-frames", "15"])
        .output()?;
    assert!(
        run1.status.success(),
        "run 1 failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&run1.stdout),
        String::from_utf8_lossy(&run1.stderr)
    );

    // 1. Check results.json
    let results_raw = fs::read_to_string(out_dir.join("results.json"))?;
    let bracket: TournamentBracket = serde_json::from_str(&results_raw)?;
    assert_eq!(bracket.matches.len(), 7);
    assert_eq!(bracket.config_hash, cfg.canonical_hash_sha256());

    // 2. Check concat_list.txt (23 ordered segments for BO1: 1 intro + 7*3 + 1 champion)
    let concat_raw = fs::read_to_string(out_dir.join("concat_list.txt"))?;
    let concat_lines: Vec<&str> = concat_raw.lines().collect();
    assert_eq!(concat_lines.len(), 23);
    assert_eq!(concat_lines.first().copied(), Some("file '00_intro_bracket.mp4'"));
    assert_eq!(
        concat_lines.last().copied(),
        Some("file '22_champion_podium.mp4'")
    );
    for line in &concat_lines {
        let name = line
            .strip_prefix("file '")
            .and_then(|s| s.strip_suffix('\''))
            .ok_or("malformed concat_list.txt line")?;
        let seg_meta = fs::metadata(out_dir.join(name))?;
        assert!(seg_meta.len() > 0, "segment {name} must be non-empty");
    }

    // 3. Check chapters.txt (YouTube-safe, starts at 0:00, spoiler-free SF/GF, merged Champion)
    let chapters_raw = fs::read_to_string(out_dir.join("chapters.txt"))?;
    let chapter_lines: Vec<&str> = chapters_raw.lines().collect();
    assert_eq!(chapter_lines.len(), 7, "BO1 should emit 7 YouTube chapters");
    assert!(
        chapter_lines
            .first()
            .is_some_and(|l| l.starts_with("0:00 Intro & Quarterfinal 1:")),
        "unexpected first chapter: {:?}",
        chapter_lines.first()
    );
    assert!(
        chapter_lines.iter().any(|l| l.ends_with("Semifinal 1")),
        "missing spoiler-free Semifinal 1 chapter: {chapters_raw}"
    );
    assert!(
        chapter_lines
            .last()
            .is_some_and(|l| l.ends_with("Grand Final & Champion Podium")),
        "champion scene must merge into final chapter: {:?}",
        chapter_lines.last()
    );

    // 4. Verify final concatenated MP4 via ffprobe
    let final_mp4 = out_dir.join("tournament_final.mp4");
    let probe = probe_json(&final_mp4)?;
    let streams = probe
        .get("streams")
        .and_then(Value::as_array)
        .ok_or("missing streams")?;
    let video = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("video"))
        .ok_or("missing video stream")?;
    let audio = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("audio"))
        .ok_or("missing audio stream")?;
    assert_eq!(video.get("codec_name").and_then(Value::as_str), Some("h264"));
    assert_eq!(video.get("pix_fmt").and_then(Value::as_str), Some("yuv420p"));
    assert_eq!(video.get("width").and_then(Value::as_u64), Some(1920));
    assert_eq!(video.get("height").and_then(Value::as_u64), Some(1080));
    assert_eq!(video.get("r_frame_rate").and_then(Value::as_str), Some("60/1"));
    assert_eq!(audio.get("codec_name").and_then(Value::as_str), Some("aac"));
    assert_eq!(
        audio.get("sample_rate").and_then(Value::as_str),
        Some("48000")
    );
    assert_eq!(audio.get("channels").and_then(Value::as_u64), Some(2));

    // Run 2: delete 1 segment + corrupt another to 0 bytes, run with `--resume`.
    fs::remove_file(out_dir.join("22_champion_podium.mp4"))?;
    fs::write(out_dir.join("00_intro_bracket.mp4"), b"")?;

    let run2 = Command::new(sim_cli_bin())
        .args(["tournament", "--config"])
        .arg(&cfg_path)
        .arg("--out-dir")
        .arg(&out_dir)
        .args(["--max-ticks", "15", "--scene-frames", "15", "--resume"])
        .output()?;
    assert!(
        run2.status.success(),
        "resume run failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&run2.stdout),
        String::from_utf8_lossy(&run2.stderr)
    );
    let run2_stdout = String::from_utf8_lossy(&run2.stdout);
    assert!(
        run2_stdout.contains("SKIP"),
        "resume should skip already valid segments: {run2_stdout}"
    );
    assert!(fs::metadata(out_dir.join("00_intro_bracket.mp4"))?.len() > 0);
    assert!(fs::metadata(out_dir.join("22_champion_podium.mp4"))?.len() > 0);
    let _ = probe_json(&final_mp4)?;

    // Run 3: mutate config seed and attempt `--resume` -> must fail with mismatch guard.
    let changed_cfg = sample_bo1_config(55_102);
    fs::write(&cfg_path, serde_json::to_string_pretty(&changed_cfg)?)?;
    let run3 = Command::new(sim_cli_bin())
        .args(["tournament", "--config"])
        .arg(&cfg_path)
        .arg("--out-dir")
        .arg(&out_dir)
        .args(["--max-ticks", "15", "--resume"])
        .output()?;
    assert!(
        !run3.status.success(),
        "resume with mismatched config must exit non-zero"
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
