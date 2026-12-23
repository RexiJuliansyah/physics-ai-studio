//! End-to-end CLI tests for `sim-cli raid` and `boss_raid_config.schema.json` (Phase 6D).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;
use sim_core::{
    ArenaPreset, BossRaidConfig, BossRaidRun, DEFAULT_BOSS_SIZE_SCALE, FighterOverride,
    PhysicsProfile, RaidCarryOverMode, RaidWaveConfig, SeedHuntParams,
    default_raider_override_for_squad,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn sim_cli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_sim-cli")
}

fn unique_temp_dir(tag: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("sim_cli_raid_{tag}_{}_{seq}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn sample_two_wave_raid_config(seed: u64) -> BossRaidConfig {
    let boss_overrides = FighterOverride {
        size_scale: Some(DEFAULT_BOSS_SIZE_SCALE),
        role_hp_mult: Some(3.05),
        ult_gain_mult: Some(0.50),
        passive_scaling_mult: Some(0.55),
        damage_mult: Some(1.08),
        enrage_hp_threshold: Some(0.50),
        enrage_spin_mult: Some(1.10),
        enrage_ult_gain_mult: Some(1.15),
        ..FighterOverride::default()
    };
    BossRaidConfig {
        title: String::from("SMOKE TEST BOSS RAID"),
        raid_seed: seed,
        boss_weapon_id: String::from("executioner_axe"),
        boss_base_overrides: boss_overrides,
        raider_base_overrides: FighterOverride::default(),
        carry_over: RaidCarryOverMode::ResetPerWave,
        ultimates: true,
        ultimate_mode: sim_core::UltimateMode::Classic,
        physics: PhysicsProfile::Bouncy,
        arena: ArenaPreset::ChamferedSquare,
        waves: vec![
            RaidWaveConfig {
                label: String::from("W1"),
                raider_weapon_ids: vec![
                    String::from("colosseum_gladius"),
                    String::from("primal_spear"),
                ],
                arena_scale: Some(1.00),
                boss_overrides: None,
                raider_overrides: Some(default_raider_override_for_squad(2)),
                ..RaidWaveConfig::default()
            },
            RaidWaveConfig {
                label: String::from("W2"),
                raider_weapon_ids: vec![
                    String::from("aegis_shield"),
                    String::from("arcane_wand"),
                    String::from("dragon_slayer"),
                ],
                arena_scale: Some(1.00),
                boss_overrides: None,
                raider_overrides: Some(default_raider_override_for_squad(3)),
                ..RaidWaveConfig::default()
            },
        ],
        seed_hunt: SeedHuntParams {
            min_duration_secs: 25.0,
            max_duration_secs: 42.0,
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
fn cli_schema_command_writes_boss_raid_config_schema() -> TestResult {
    let out_dir = unique_temp_dir("schema")?;
    let output = Command::new(sim_cli_bin())
        .args(["schema", "--out"])
        .arg(&out_dir)
        .output()?;
    assert!(
        output.status.success(),
        "sim-cli schema failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let schema_path = out_dir.join("boss_raid_config.schema.json");
    let raw = fs::read_to_string(&schema_path)?;
    let parsed: Value = serde_json::from_str(&raw)?;
    assert!(
        parsed.is_object(),
        "boss_raid_config.schema.json must be a JSON object"
    );
    assert!(
        raw.contains("BossRaidConfig"),
        "schema should describe BossRaidConfig"
    );
    assert!(
        raw.contains("wave_label") && raw.contains("squad_color_override"),
        "boss_raid_config.schema.json must expose UI-ready wave_label and squad_color_override fields"
    );

    let _ = fs::remove_dir_all(&out_dir);
    Ok(())
}

#[test]
fn cli_raid_rejects_invalid_config_without_panic() -> TestResult {
    let dir = unique_temp_dir("invalid")?;
    let cfg_path = dir.join("bad_raid.json");
    let out_dir = dir.join("out");

    let mut bad = sample_two_wave_raid_config(701);
    bad.waves.clear();
    fs::write(&cfg_path, serde_json::to_string_pretty(&bad)?)?;

    let output = Command::new(sim_cli_bin())
        .args(["raid", "--config"])
        .arg(&cfg_path)
        .arg("--out-dir")
        .arg(&out_dir)
        .output()?;

    assert!(
        !output.status.success(),
        "invalid 0-wave raid config must fail cleanly"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("waves"),
        "expected waves validation error in stderr, got: {stderr}"
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn cli_raid_end_to_end_renders_16x9_concat_shorts_manifest_chapters_and_resume_guard() -> TestResult
{
    let dir = unique_temp_dir("e2e_raid")?;
    let cfg_path = dir.join("raid.json");
    let out_dir = dir.join("out_raid");

    let cfg = sample_two_wave_raid_config(66_101);
    fs::write(&cfg_path, serde_json::to_string_pretty(&cfg)?)?;

    // Run 1: fast 2-wave Raid with both 16:9 Long-Form and 9:16 Shorts.
    let run1 = Command::new(sim_cli_bin())
        .args(["raid", "--config"])
        .arg(&cfg_path)
        .arg("--out-dir")
        .arg(&out_dir)
        .args([
            "--max-ticks",
            "20",
            "--scene-frames",
            "15",
            "--export-shorts",
        ])
        .output()?;
    assert!(
        run1.status.success(),
        "raid run 1 failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&run1.stdout),
        String::from_utf8_lossy(&run1.stderr)
    );

    // 1. Check results.json
    let results_raw = fs::read_to_string(out_dir.join("results.json"))?;
    let run: BossRaidRun = serde_json::from_str(&results_raw)?;
    assert_eq!(run.waves.len(), 2);
    assert_eq!(run.config_hash, cfg.canonical_hash_sha256());

    // 2. Check concat_list.txt (7 ordered segments: intro + W1(spot,wave,trans) + W2(spot,wave) + finale)
    let concat_raw = fs::read_to_string(out_dir.join("concat_list.txt"))?;
    let concat_lines: Vec<&str> = concat_raw.lines().collect();
    assert_eq!(
        concat_lines,
        vec![
            "file '00_raid_intro.mp4'",
            "file '01_w1_spotlight.mp4'",
            "file '02_w1_wave.mp4'",
            "file '03_w1_transition.mp4'",
            "file '04_w2_spotlight.mp4'",
            "file '05_w2_wave.mp4'",
            "file '06_raid_finale.mp4'",
        ]
    );
    assert!(
        !concat_raw.contains("shorts/"),
        "Shorts must stay excluded from concat_list.txt"
    );
    for line in &concat_lines {
        let name = line
            .strip_prefix("file '")
            .and_then(|s| s.strip_suffix('\''))
            .ok_or("malformed concat_list.txt line")?;
        assert!(
            fs::metadata(out_dir.join(name))?.len() > 0,
            "segment {name} must be non-empty"
        );
    }

    // 3. Check spoiler-free chapters.txt (16:9 only, starts at 0:00)
    let chapters_raw = fs::read_to_string(out_dir.join("chapters.txt"))?;
    let chapter_lines: Vec<&str> = chapters_raw.lines().collect();
    assert!(
        chapter_lines
            .first()
            .is_some_and(|l| l == &"0:00 Intro & Wave 1 (1v2)"),
        "unexpected first chapter: {:?}",
        chapter_lines.first()
    );
    assert!(!chapters_raw.contains("shorts"));
    assert!(!chapters_raw.contains("CLEARED"));
    assert!(!chapters_raw.contains("DEFEATED"));

    // 4. Verify raid_final.mp4 streams via ffprobe
    let final_mp4 = out_dir.join("raid_final.mp4");
    let probe = probe_json(&final_mp4)?;
    let streams = probe
        .get("streams")
        .and_then(Value::as_array)
        .ok_or("missing streams in raid_final.mp4")?;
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

    // 5. Verify 9:16 Shorts in `<out-dir>/shorts/` (exact naming + 0.000 ms A/V drift)
    let expected_shorts = [
        "01_w1_executioner_axe_vs_2raiders.mp4",
        "02_w2_executioner_axe_vs_3raiders.mp4",
    ];
    let shorts_dir = out_dir.join("shorts");
    for name in expected_shorts {
        let spath = shorts_dir.join(name);
        assert!(
            fs::metadata(&spath)?.len() > 0,
            "Short {name} must be non-empty"
        );
        let short_probe = probe_json(&spath)?;
        let short_streams = short_probe
            .get("streams")
            .and_then(Value::as_array)
            .ok_or("missing streams in short")?;
        let sv = short_streams
            .iter()
            .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("video"))
            .ok_or("missing video stream in short")?;
        let sa = short_streams
            .iter()
            .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("audio"))
            .ok_or("missing audio stream in short")?;
        assert_eq!(sv.get("width").and_then(Value::as_u64), Some(1080));
        assert_eq!(sv.get("height").and_then(Value::as_u64), Some(1920));
        assert_eq!(sv.get("r_frame_rate").and_then(Value::as_str), Some("60/1"));
        let vdur: f64 = sv
            .get("duration")
            .and_then(Value::as_str)
            .ok_or("missing short video duration")?
            .parse()?;
        let adur: f64 = sa
            .get("duration")
            .and_then(Value::as_str)
            .ok_or("missing short audio duration")?
            .parse()?;
        let drift_ms = (vdur - adur).abs() * 1000.0;
        assert!(
            drift_ms < 0.001,
            "short {name} expected 0.000 ms drift, got {drift_ms:.4} ms"
        );
    }

    // 6. Verify manifest.json schema and per-wave metrics
    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(out_dir.join("manifest.json"))?)?;
    assert_eq!(manifest["title"].as_str(), Some("SMOKE TEST BOSS RAID"));
    assert_eq!(
        manifest["config_hash"].as_str(),
        Some(cfg.canonical_hash_sha256().as_str())
    );
    assert_eq!(manifest["boss_weapon_id"].as_str(), Some("executioner_axe"));
    assert!(manifest.get("carry_over_mode").is_some());
    assert!(
        manifest
            .get("boss_cleared_all")
            .and_then(Value::as_bool)
            .is_some()
    );
    assert_eq!(
        manifest["long_form"]["final_video"].as_str(),
        Some("raid_final.mp4")
    );
    assert_eq!(
        manifest["long_form"]["segments"].as_array().map(Vec::len),
        Some(7)
    );
    let manifest_waves = manifest["waves"]
        .as_array()
        .ok_or("manifest missing waves array")?;
    assert_eq!(manifest_waves.len(), 2);
    let manifest_shorts = manifest["shorts"]
        .as_array()
        .ok_or("manifest missing shorts array")?;
    assert_eq!(manifest_shorts.len(), 2);

    for (idx, entry) in manifest_waves.iter().enumerate() {
        for key in [
            "wave_label",
            "raider_ids",
            "arena_scale",
            "seed",
            "boss_hp_start",
            "boss_hp_end",
            "boss_hp_healed",
            "winning_team",
            "raiders_eliminated",
            "mini_kos",
            "sim_duration_secs",
            "video_duration_secs",
            "first_contact_secs",
            "max_gap_secs",
            "parries",
            "hits",
            "boss_ultimates",
            "raider_ultimates",
            "opening_callout",
            "final_state_hash",
        ] {
            assert!(
                entry.get(key).is_some(),
                "manifest waves[{idx}] missing key `{key}`: {entry}"
            );
        }
        assert_eq!(
            entry["final_state_hash"].as_str(),
            Some(run.waves[idx].final_state_hash.as_str())
        );
    }
    assert_eq!(
        manifest_shorts[0]["filename"].as_str(),
        Some(expected_shorts[0])
    );
    assert_eq!(
        manifest_shorts[1]["filename"].as_str(),
        Some(expected_shorts[1])
    );

    // 7. Run 2: delete 1 long-form segment + corrupt 1 short, verify `--resume` skips valid clips
    //    and re-renders missing/corrupt ones.
    fs::remove_file(out_dir.join("06_raid_finale.mp4"))?;
    fs::write(shorts_dir.join(expected_shorts[1]), b"")?;

    let run2 = Command::new(sim_cli_bin())
        .args(["raid", "--config"])
        .arg(&cfg_path)
        .arg("--out-dir")
        .arg(&out_dir)
        .args([
            "--max-ticks",
            "20",
            "--scene-frames",
            "15",
            "--export-shorts",
            "--resume",
        ])
        .output()?;
    assert!(
        run2.status.success(),
        "raid resume run failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&run2.stdout),
        String::from_utf8_lossy(&run2.stderr)
    );
    let run2_stdout = String::from_utf8_lossy(&run2.stdout);
    assert!(
        run2_stdout.contains("SKIP (resume) 00_raid_intro.mp4"),
        "resume must skip valid 16:9 segments: {run2_stdout}"
    );
    assert!(
        run2_stdout.contains("SKIP (resume) shorts/01_w1_executioner_axe_vs_2raiders.mp4"),
        "resume must skip valid Shorts: {run2_stdout}"
    );
    assert!(
        run2_stdout.contains("RENDERED shorts/02_w2_executioner_axe_vs_3raiders.mp4"),
        "resume must re-render corrupt Short: {run2_stdout}"
    );
    assert!(fs::metadata(out_dir.join("06_raid_finale.mp4"))?.len() > 0);
    assert!(fs::metadata(shorts_dir.join(expected_shorts[1]))?.len() > 0);

    // 8. Run 3: mutate raid_seed -> `--resume` MUST reject due to config_hash mismatch.
    let changed_cfg = sample_two_wave_raid_config(66_102);
    fs::write(&cfg_path, serde_json::to_string_pretty(&changed_cfg)?)?;
    let run3 = Command::new(sim_cli_bin())
        .args(["raid", "--config"])
        .arg(&cfg_path)
        .arg("--out-dir")
        .arg(&out_dir)
        .args(["--max-ticks", "20", "--resume"])
        .output()?;
    assert!(
        !run3.status.success(),
        "resume with mismatched config_hash must fail"
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn season2_boss_raid_config_is_valid_deterministic_and_matches_all_six_pinned_hashes() -> TestResult
{
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .ok_or("workspace root not found")?
        .to_path_buf();
    let cfg_path = repo_root.join("configs").join("season2_boss_raid.json");
    let raw = fs::read_to_string(&cfg_path)?;
    let cfg: BossRaidConfig = serde_json::from_str(&raw)?;
    cfg.validate()?;
    assert!(
        !cfg.title.to_ascii_uppercase().contains("SEASON"),
        "configs/season2_boss_raid.json title must be evergreen without SEASON label, got `{}`",
        cfg.title
    );
    assert_eq!(cfg.title, "Champion Boss Raid: Executioner Axe");

    let run1 = sim_core::run_boss_raid(&cfg)?;
    let run2 = sim_core::run_boss_raid(&cfg)?;
    assert_eq!(run1.config_hash, run2.config_hash);
    assert_eq!(run1.ultimate_mode, sim_core::UltimateMode::Signature);
    assert_eq!(run1.waves.len(), 6);
    assert!(run1.stats.boss_cleared_all);
    assert_eq!(run1.stats.waves_won_by_boss, 6);

    let expected: [(&str, u64, &str); 6] = [
        (
            "W1",
            81_132,
            "1de6b1e2fe8b8167a8daaa258be2c5861b73a49adae6f4f0d50288742cba1caa",
        ),
        (
            "W2",
            82_400,
            "5fd47e9df93ca2a5594ce5bd8cefe8bbc04b4ce4b4367d07b3d2e587829e4329",
        ),
        (
            "W3",
            83_394,
            "3ff54961c2da8ff357d32db56b3b09b5597122b6a520d8c5e01a9914c47a2f09",
        ),
        (
            "W4",
            84_451,
            "4e15ddfc089a716ecdc784b142f6b3b23e2b68fdf7b208557e0eded7a08bb58c",
        ),
        (
            "W5",
            85_073,
            "cf64c295a7d00f5d9de1067467eeb38c7bba1a9739d8ed0edd85355f1c58ed8f",
        ),
        (
            "W6",
            86_044,
            "25a839da19e74af2bba5f4a5c357372637795278dca2dfcc75c24eb48fe5566d",
        ),
    ];

    for (idx, (label, seed, hash)) in expected.iter().enumerate() {
        let w1 = &run1.waves[idx];
        let w2 = &run2.waves[idx];
        assert_eq!(w1.wave_label, *label);
        assert_eq!(w1.seed, *seed);
        assert_eq!(w1.final_state_hash, *hash, "{label} hash mismatch");
        assert_eq!(w1.final_state_hash, w2.final_state_hash);
        assert!(w1.boss_won, "{label} must be won by Boss");
        assert!(
            w1.first_contact_secs.is_some_and(|fc| fc <= 1.2),
            "{label} first_contact_secs must be <= 1.2s, got {:?}",
            w1.first_contact_secs
        );
        assert!(
            w1.max_gap_secs <= 4.5,
            "{label} max_gap_secs must be <= 4.5s, got {}",
            w1.max_gap_secs
        );
        assert!(
            (22.0..=42.0).contains(&w1.duration_secs),
            "{label} duration_secs must be in 22..=42s, got {}",
            w1.duration_secs
        );
    }

    assert!(run1.waves[5].boss_enraged, "W6 must trigger Phase 2 Enrage");
    assert!(
        run1.waves[5].boss_hp_end / run1.waves[5].boss_max_hp <= 0.15,
        "W6 must be a <= 15% HP clutch clear"
    );

    Ok(())
}

#[test]
fn cli_raid_six_wave_e2e_produces_spoiler_free_chapters_and_six_deterministic_hashes() -> TestResult
{
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .ok_or("workspace root not found")?
        .to_path_buf();
    let cfg_path = repo_root.join("configs").join("season2_boss_raid.json");
    let raw = fs::read_to_string(&cfg_path)?;
    let mut cfg: BossRaidConfig = serde_json::from_str(&raw)?;
    // Use ResetPerWave so a fast 20-tick smoke run always plays all 6 waves end-to-end.
    cfg.carry_over = RaidCarryOverMode::ResetPerWave;

    let dir = unique_temp_dir("e2e_6wave")?;
    let tmp_cfg = dir.join("raid6.json");
    let out_dir = dir.join("out");
    fs::write(&tmp_cfg, serde_json::to_string_pretty(&cfg)?)?;

    let status = Command::new(sim_cli_bin())
        .args(["raid", "--config"])
        .arg(&tmp_cfg)
        .arg("--out-dir")
        .arg(&out_dir)
        .args(["--max-ticks", "20", "--scene-frames", "12"])
        .output()?;
    assert!(
        status.status.success(),
        "6-wave raid CLI failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&status.stdout),
        String::from_utf8_lossy(&status.stderr)
    );

    let results: BossRaidRun =
        serde_json::from_str(&fs::read_to_string(out_dir.join("results.json"))?)?;
    assert_eq!(results.waves.len(), 6);
    for wave in &results.waves {
        assert_eq!(wave.final_state_hash.len(), 64);
    }
    let chapters = fs::read_to_string(out_dir.join("chapters.txt"))?;
    assert!(chapters.starts_with("0:00 Intro & Wave 1 (1v2)"));
    assert!(!chapters.contains("CLEARED"));
    assert!(!chapters.contains("DEFEATED"));

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn cli_ultimate_mode_flag_overrides_config_and_schemas_expose_signature() -> TestResult {
    let dir = unique_temp_dir("ult_mode_flag")?;

    // 1. Export schemas and confirm `ultimate_mode` + `signature` appear in all 3 config schemas.
    let schema_dir = dir.join("schemas");
    let schema_out = Command::new(sim_cli_bin())
        .args(["schema", "--out"])
        .arg(&schema_dir)
        .output()?;
    assert!(schema_out.status.success());
    for file in [
        "match_config.schema.json",
        "tournament_config.schema.json",
        "boss_raid_config.schema.json",
    ] {
        let raw = fs::read_to_string(schema_dir.join(file))?;
        assert!(
            raw.contains("ultimate_mode"),
            "{file} missing ultimate_mode"
        );
        assert!(
            raw.contains("signature"),
            "{file} missing signature variant"
        );
    }

    // 2. Verify `--ultimate-mode signature` vs `classic` on `sim-cli hunt` produces distinct deterministic hashes.
    let out_classic = dir.join("hunt_classic.json");
    let out_sig = dir.join("hunt_sig.json");
    for (mode, dest) in [("classic", &out_classic), ("signature", &out_sig)] {
        let res = Command::new(sim_cli_bin())
            .args([
                "hunt",
                "--left",
                "titan_bow",
                "--right",
                "primal_spear",
                "--seeds",
                "1",
                "--start-seed",
                "80046",
                "--ultimates",
                "on",
                "--ultimate-mode",
                mode,
                "--out",
            ])
            .arg(dest)
            .output()?;
        assert!(
            res.status.success(),
            "hunt --ultimate-mode {mode} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
    }
    let classic_json: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out_classic)?)?;
    let sig_json: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out_sig)?)?;
    let classic_hash = classic_json["reports"][0]["final_state_hash"]
        .as_str()
        .ok_or("missing classic final_state_hash")?;
    let sig_hash = sig_json["reports"][0]["final_state_hash"]
        .as_str()
        .ok_or("missing signature final_state_hash")?;
    assert_eq!(classic_hash.len(), 64);
    assert_eq!(sig_hash.len(), 64);
    assert_ne!(
        classic_hash, sig_hash,
        "classic vs signature ultimate mode must diverge deterministically on seed 80046"
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
