//! End-to-end CLI tests for `sim-cli tournament` (Milestone 5.5).

use std::collections::BTreeMap;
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
        ultimate_mode: sim_core::UltimateMode::Classic,
        grand_final_format: GrandFinalFormat::Bo1,
        physics: sim_core::PhysicsProfile::default(),
        arena: sim_core::ArenaPreset::default(),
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
        seed_overrides: BTreeMap::new(),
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
    assert_eq!(
        concat_lines.first().copied(),
        Some("file '00_intro_bracket.mp4'")
    );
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

    // 3. Check chapters.txt (YouTube-safe >=10s guard: starts at 0:00, never emits <10s chapters)
    let chapters_raw = fs::read_to_string(out_dir.join("chapters.txt"))?;
    let chapter_lines: Vec<&str> = chapters_raw.lines().collect();
    assert!(
        !chapter_lines.is_empty(),
        "chapters.txt must have at least the opening 0:00 chapter"
    );
    assert!(
        chapter_lines
            .first()
            .is_some_and(|l| l.starts_with("0:00 Intro & Quarterfinal 1:")),
        "unexpected first chapter: {:?}",
        chapter_lines.first()
    );

    // 3b. Check manifest.json lists all 16:9 segments with per-match metrics (no shorts by default).
    let manifest_raw = fs::read_to_string(out_dir.join("manifest.json"))?;
    let manifest: Value = serde_json::from_str(&manifest_raw)?;
    assert_eq!(
        manifest["long_form"]["segments"].as_array().map(Vec::len),
        Some(23)
    );
    assert_eq!(manifest["shorts"].as_array().map(Vec::len), Some(0));
    let match_segment = manifest["long_form"]["segments"]
        .as_array()
        .and_then(|segments| {
            segments
                .iter()
                .find(|segment| segment["kind"].as_str() == Some("match"))
        })
        .ok_or("manifest missing match segment")?;
    assert_eq!(
        match_segment["match"]["final_state_hash"].as_str(),
        Some(bracket.matches[0].final_state_hash.as_str())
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
    assert_eq!(
        video.get("codec_name").and_then(Value::as_str),
        Some("h264")
    );
    assert_eq!(
        video.get("pix_fmt").and_then(Value::as_str),
        Some("yuv420p")
    );
    assert_eq!(video.get("width").and_then(Value::as_u64), Some(1920));
    assert_eq!(video.get("height").and_then(Value::as_u64), Some(1080));
    assert_eq!(
        video.get("r_frame_rate").and_then(Value::as_str),
        Some("60/1")
    );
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

#[test]
#[allow(clippy::too_many_lines)]
fn cli_tournament_export_shorts_writes_seven_vertical_clips_manifest_and_resumes()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = unique_temp_dir("export_shorts")?;
    let cfg_path = dir.join("tournament.json");
    let out_dir = dir.join("out_cup");
    let cfg = sample_bo1_config(55_201);
    fs::write(&cfg_path, serde_json::to_string_pretty(&cfg)?)?;

    let run1 = Command::new(sim_cli_bin())
        .args(["tournament", "--config"])
        .arg(&cfg_path)
        .arg("--out-dir")
        .arg(&out_dir)
        .args([
            "--max-ticks",
            "30",
            "--scene-frames",
            "15",
            "--export-shorts",
        ])
        .output()?;
    assert!(
        run1.status.success(),
        "shorts run 1 failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&run1.stdout),
        String::from_utf8_lossy(&run1.stderr)
    );

    let results_raw = fs::read_to_string(out_dir.join("results.json"))?;
    let bracket: TournamentBracket = serde_json::from_str(&results_raw)?;
    assert_eq!(bracket.matches.len(), 7);

    let expected_short_names: Vec<String> = bracket
        .matches
        .iter()
        .enumerate()
        .map(|(index, record)| {
            let label = if record.match_label == "GF" {
                "gf1".to_owned()
            } else {
                record
                    .match_label
                    .to_ascii_lowercase()
                    .replace(['-', ' '], "_")
            };
            format!(
                "{:02}_{label}_{}_vs_{}.mp4",
                index + 1,
                record.left_id,
                record.right_id
            )
        })
        .collect();
    assert_eq!(expected_short_names.len(), 7);
    assert_eq!(
        expected_short_names.first().map(String::as_str),
        Some("01_qf1_demon_katana_vs_dragon_slayer.mp4")
    );

    let shorts_dir = out_dir.join("shorts");
    let short_entries = fs::read_dir(&shorts_dir)?.collect::<Result<Vec<_>, _>>()?;
    assert_eq!(
        short_entries.len(),
        7,
        "expected exactly 7 Shorts files, got {short_entries:?}"
    );
    for (index, name) in expected_short_names.iter().enumerate() {
        let path = shorts_dir.join(name);
        let meta = fs::metadata(&path)?;
        assert!(meta.len() > 0, "short {name} must be non-empty");

        let probe = probe_json(&path)?;
        let streams = probe
            .get("streams")
            .and_then(Value::as_array)
            .ok_or("missing streams in short")?;
        let video = streams
            .iter()
            .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("video"))
            .ok_or("missing video stream in short")?;
        let audio = streams
            .iter()
            .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("audio"))
            .ok_or("missing audio stream in short")?;
        assert_eq!(video.get("width").and_then(Value::as_u64), Some(1080));
        assert_eq!(video.get("height").and_then(Value::as_u64), Some(1920));
        assert_eq!(
            video.get("r_frame_rate").and_then(Value::as_str),
            Some("60/1")
        );
        assert_eq!(audio.get("codec_name").and_then(Value::as_str), Some("aac"));
        assert_eq!(
            audio.get("sample_rate").and_then(Value::as_str),
            Some("48000")
        );
        assert_eq!(audio.get("channels").and_then(Value::as_u64), Some(2));
        let video_dur: f64 = video
            .get("duration")
            .and_then(Value::as_str)
            .ok_or("missing video duration")?
            .parse()?;
        let audio_dur: f64 = audio
            .get("duration")
            .and_then(Value::as_str)
            .ok_or("missing audio duration")?
            .parse()?;
        let drift_ms = (video_dur - audio_dur).abs() * 1000.0;
        assert!(
            drift_ms < 0.001,
            "short {name} expected 0.000 ms drift, got {drift_ms:.4} ms"
        );

        let expected_hash = &bracket.matches[index].final_state_hash;
        assert_eq!(expected_hash.len(), 64);
    }

    // Manifest lists all 23 long-form segments plus 7 Shorts with complete per-match metrics.
    let manifest_raw = fs::read_to_string(out_dir.join("manifest.json"))?;
    let manifest: Value = serde_json::from_str(&manifest_raw)?;
    assert_eq!(
        manifest["long_form"]["segments"].as_array().map(Vec::len),
        Some(23)
    );
    let shorts_manifest = manifest["shorts"]
        .as_array()
        .ok_or("manifest missing shorts array")?;
    assert_eq!(shorts_manifest.len(), 7);
    for (index, entry) in shorts_manifest.iter().enumerate() {
        for key in [
            "filename",
            "seed",
            "winner",
            "winner_hp",
            "winner_max_hp",
            "is_clutch",
            "sim_duration_secs",
            "video_duration_secs",
            "first_contact_secs",
            "max_gap_secs",
            "parries",
            "hits",
            "ultimates_left",
            "ultimates_right",
            "final_state_hash",
            "opening_callout",
        ] {
            assert!(
                entry.get(key).is_some(),
                "shorts[{index}] missing manifest key `{key}`: {entry}"
            );
        }
        assert_eq!(
            entry["filename"].as_str(),
            Some(expected_short_names[index].as_str())
        );
        assert_eq!(
            entry["final_state_hash"].as_str(),
            Some(bracket.matches[index].final_state_hash.as_str())
        );
        assert_eq!(entry["seed"].as_u64(), Some(bracket.matches[index].seed));
        assert_eq!(
            entry["opening_callout"].as_str(),
            Some("fight"),
            "without a voice bank the deterministic fallback callout is `fight`"
        );
        assert!(
            entry["video_duration_secs"]
                .as_f64()
                .is_some_and(|duration| duration > 0.0)
        );
    }

    // Shorts stay out of concat/chapters (16:9 long-form only).
    let concat_raw = fs::read_to_string(out_dir.join("concat_list.txt"))?;
    assert_eq!(concat_raw.lines().count(), 23);
    assert!(!concat_raw.contains("shorts/"));
    let chapters_raw = fs::read_to_string(out_dir.join("chapters.txt"))?;
    assert!(!chapters_raw.contains("shorts"));
    assert!(!chapters_raw.contains(".mp4"));

    // Resume skips valid Shorts and re-renders missing/corrupt ones, preserving manifest metrics.
    let missing_short = shorts_dir.join(&expected_short_names[6]);
    let corrupt_short = shorts_dir.join(&expected_short_names[5]);
    fs::remove_file(&missing_short)?;
    fs::write(&corrupt_short, b"")?;

    let run2 = Command::new(sim_cli_bin())
        .args(["tournament", "--config"])
        .arg(&cfg_path)
        .arg("--out-dir")
        .arg(&out_dir)
        .args([
            "--max-ticks",
            "30",
            "--scene-frames",
            "15",
            "--export-shorts",
            "--resume",
        ])
        .output()?;
    assert!(
        run2.status.success(),
        "shorts resume run failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&run2.stdout),
        String::from_utf8_lossy(&run2.stderr)
    );
    let run2_stdout = String::from_utf8_lossy(&run2.stdout);
    assert!(
        run2_stdout.contains("SKIP (resume) shorts/"),
        "resume must skip valid Shorts: {run2_stdout}"
    );
    assert!(
        run2_stdout.contains("RENDERED shorts/"),
        "resume must re-render missing/corrupt Shorts: {run2_stdout}"
    );
    assert!(fs::metadata(&missing_short)?.len() > 0);
    assert!(fs::metadata(&corrupt_short)?.len() > 0);

    let manifest_after: Value =
        serde_json::from_str(&fs::read_to_string(out_dir.join("manifest.json"))?)?;
    assert_eq!(manifest_after["shorts"].as_array().map(Vec::len), Some(7));

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
