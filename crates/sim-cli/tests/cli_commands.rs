//! Integration tests for `sim-cli` (`schema`, `validate`, and `hunt` subcommands).

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use sim_core::{HuntReport, PrefabKind, PrefabNode, default_colosseum_match};

fn unique_temp_dir(label: &str) -> std::io::Result<PathBuf> {
    let dir = env::temp_dir().join(format!("physics_ai_studio_{label}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

#[test]
fn cli_schema_command_writes_valid_json_schemas() {
    let out_dir = unique_temp_dir("schema").expect("create temp dir");
    let status = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
        .args(["schema", "--out"])
        .arg(&out_dir)
        .status()
        .expect("run sim-cli schema");
    assert!(status.success(), "sim-cli schema must exit 0");

    for filename in [
        "arena_config.schema.json",
        "weapon_config.schema.json",
        "match_config.schema.json",
    ] {
        let path = out_dir.join(filename);
        let raw = fs::read_to_string(&path).expect("schema file must exist");
        let parsed: serde_json::Value =
            serde_json::from_str(&raw).expect("schema file must be valid JSON");
        assert!(parsed.is_object(), "{filename} must be a JSON object");
    }

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn cli_validate_command_accepts_valid_match_and_rejects_invalid_match() {
    let work_dir = unique_temp_dir("validate").expect("create temp dir");

    // 1. Valid match config -> exit 0
    let valid_path = work_dir.join("valid_match.json");
    let valid_cfg = default_colosseum_match(48_209);
    fs::write(
        &valid_path,
        serde_json::to_string_pretty(&valid_cfg).expect("serialize valid match"),
    )
    .expect("write valid match");

    let ok_output = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
        .args(["validate", "--match"])
        .arg(&valid_path)
        .output()
        .expect("run sim-cli validate on valid file");
    assert!(
        ok_output.status.success(),
        "valid match must exit 0, stderr: {}",
        String::from_utf8_lossy(&ok_output.stderr)
    );

    // 2. Overlapping prefab match config -> non-zero exit code
    let invalid_path = work_dir.join("invalid_match.json");
    let mut invalid_cfg = default_colosseum_match(48_209);
    invalid_cfg.arena.nodes.push(PrefabNode {
        id: "overlap_cog".to_owned(),
        anchor_position: Some([-3.5, 0.0]),
        rotation_deg: 0.0,
        prefab: PrefabKind::RotatingIronCog {
            radius: 1.5,
            teeth: 6,
            angular_speed: 2.0,
            contact_damage: 5.0,
        },
    });
    fs::write(
        &invalid_path,
        serde_json::to_string_pretty(&invalid_cfg).expect("serialize invalid match"),
    )
    .expect("write invalid match");

    let fail_output = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
        .args(["validate", "--match"])
        .arg(&invalid_path)
        .output()
        .expect("run sim-cli validate on invalid file");
    assert!(
        !fail_output.status.success(),
        "invalid match must return non-zero exit code"
    );

    // 3. Invalid Rhai script syntax -> non-zero exit code
    let bad_script_path = work_dir.join("bad_script_match.json");
    let mut bad_script_cfg = default_colosseum_match(48_209);
    if let Some(first) = bad_script_cfg.contestants.first_mut() {
        first.weapon.script_source = Some("fn on_weapon_impact(ctx) { let broken = ; }".to_owned());
    }
    fs::write(
        &bad_script_path,
        serde_json::to_string_pretty(&bad_script_cfg).expect("serialize bad script match"),
    )
    .expect("write bad script match");

    let script_fail = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
        .args(["validate", "--match"])
        .arg(&bad_script_path)
        .output()
        .expect("run sim-cli validate on bad script file");
    assert!(
        !script_fail.status.success(),
        "invalid Rhai script must return non-zero exit code"
    );

    let _ = fs::remove_dir_all(&work_dir);
}

#[test]
fn cli_hunt_generates_top_k_table_and_json_report_and_rejects_invalid_args() {
    let work_dir = unique_temp_dir("hunt").expect("create temp dir");
    let out_json = work_dir.join("reports").join("hunt_out.json");
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let fixture_path = manifest_dir
        .join("..")
        .join("..")
        .join("assets")
        .join("arenas")
        .join("colosseum_mvp.json");

    // 1. Valid hunt run -> exit 0, stdout contains Top-K table, JSON file parses as HuntReport.
    let ok_output = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
        .args(["hunt", "--match"])
        .arg(&fixture_path)
        .args([
            "--seeds",
            "8",
            "--start-seed",
            "48200",
            "--max-ticks",
            "1800",
            "--top",
            "3",
            "--out",
        ])
        .arg(&out_json)
        .output()
        .expect("run sim-cli hunt");

    assert!(
        ok_output.status.success(),
        "sim-cli hunt must exit 0, stderr: {}",
        String::from_utf8_lossy(&ok_output.stderr)
    );
    let stdout = String::from_utf8_lossy(&ok_output.stdout);
    assert!(stdout.contains("HUNT arena=`colosseum_basic`"));
    assert!(stdout.contains("RANK"));
    assert!(stdout.contains("SCORE"));

    let raw_report = fs::read_to_string(&out_json).expect("hunt report JSON must exist");
    let parsed: HuntReport =
        serde_json::from_str(&raw_report).expect("hunt report JSON must parse into HuntReport");
    assert_eq!(parsed.arena_id, "colosseum_basic");
    assert_eq!(parsed.start_seed, 48_200);
    assert_eq!(parsed.seed_count, 8);
    assert_eq!(parsed.max_ticks, 1_800);
    assert_eq!(parsed.reports.len(), 8);
    assert_eq!(parsed.top_reports(3).len(), 3);

    // 2. Invalid --seeds 0 -> non-zero exit code.
    let zero_seeds = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
        .args(["hunt", "--match"])
        .arg(&fixture_path)
        .args(["--seeds", "0"])
        .output()
        .expect("run sim-cli hunt with --seeds 0");
    assert!(
        !zero_seeds.status.success(),
        "sim-cli hunt --seeds 0 must return non-zero exit code"
    );

    // 3. Invalid --top 0 -> non-zero exit code.
    let zero_top = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
        .args(["hunt", "--match"])
        .arg(&fixture_path)
        .args(["--seeds", "4", "--top", "0"])
        .output()
        .expect("run sim-cli hunt with --top 0");
    assert!(
        !zero_top.status.success(),
        "sim-cli hunt --top 0 must return non-zero exit code"
    );

    let _ = fs::remove_dir_all(&work_dir);
}

#[test]
fn cli_hunt_supports_ultimates_on_and_off_override() {
    let work_dir = unique_temp_dir("hunt_ultimates").expect("create temp dir");
    let out_off = work_dir.join("hunt_off.json");
    let out_on = work_dir.join("hunt_on.json");
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let fixture_path = manifest_dir
        .join("..")
        .join("..")
        .join("assets")
        .join("arenas")
        .join("colosseum_mvp.json");

    let run_off = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
        .args(["hunt", "--match"])
        .arg(&fixture_path)
        .args([
            "--seeds",
            "6",
            "--start-seed",
            "48240",
            "--max-ticks",
            "2400",
            "--top",
            "3",
            "--ultimates",
            "off",
            "--out",
        ])
        .arg(&out_off)
        .output()
        .expect("run sim-cli hunt --ultimates off");
    assert!(
        run_off.status.success(),
        "hunt --ultimates off failed: {}",
        String::from_utf8_lossy(&run_off.stderr)
    );
    let report_off: HuntReport =
        serde_json::from_str(&fs::read_to_string(&out_off).expect("read hunt_off.json"))
            .expect("parse hunt_off.json");
    let total_ults_off: u32 = report_off
        .reports
        .iter()
        .map(|r| r.ultimate_activations)
        .sum();
    assert_eq!(
        total_ults_off, 0,
        "--ultimates off must record zero ultimate activations"
    );

    let run_on = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
        .args(["hunt", "--match"])
        .arg(&fixture_path)
        .args([
            "--seeds",
            "6",
            "--start-seed",
            "48240",
            "--max-ticks",
            "2400",
            "--top",
            "3",
            "--ultimates",
            "on",
            "--out",
        ])
        .arg(&out_on)
        .output()
        .expect("run sim-cli hunt --ultimates on");
    assert!(
        run_on.status.success(),
        "hunt --ultimates on failed: {}",
        String::from_utf8_lossy(&run_on.stderr)
    );
    let report_on: HuntReport =
        serde_json::from_str(&fs::read_to_string(&out_on).expect("read hunt_on.json"))
            .expect("parse hunt_on.json");
    let total_ults_on: u32 = report_on
        .reports
        .iter()
        .map(|r| r.ultimate_activations)
        .sum();
    assert!(
        total_ults_on > 0,
        "--ultimates on must record > 0 ultimate activations across batch"
    );

    let _ = fs::remove_dir_all(&work_dir);
}

#[test]
fn cli_list_weapons_and_hunt_left_right_matchup_work_and_reject_invalid_args() {
    // 1. Both `--list-weapons` and `weapons` print all 8 starter weapon IDs & names.
    for args in [&["--list-weapons"][..], &["weapons"][..]] {
        let output = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
            .args(args)
            .output()
            .expect("run sim-cli list weapons");
        assert!(
            output.status.success(),
            "sim-cli {args:?} must exit 0, stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        for id in [
            "demon_katana",
            "dragon_slayer",
            "colosseum_gladius",
            "executioner_axe",
            "primal_spear",
            "aegis_shield",
            "titan_bow",
            "arcane_wand",
        ] {
            assert!(
                stdout.contains(id),
                "expected `{id}` in weapon list output, got:\n{stdout}"
            );
        }
    }

    // 2. `hunt --left titan_bow --right arcane_wand` succeeds cleanly.
    let work_dir = unique_temp_dir("hunt_left_right").expect("create temp dir");
    let out_json = work_dir.join("bow_vs_wand_hunt.json");
    let hunt_ok = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
        .args([
            "hunt",
            "--left",
            "titan_bow",
            "--right",
            "arcane_wand",
            "--seeds",
            "4",
            "--start-seed",
            "48240",
            "--max-ticks",
            "900",
            "--ultimates",
            "on",
            "--out",
        ])
        .arg(&out_json)
        .output()
        .expect("run sim-cli hunt --left --right");
    assert!(
        hunt_ok.status.success(),
        "hunt --left --right failed: {}",
        String::from_utf8_lossy(&hunt_ok.stderr)
    );
    let parsed: HuntReport =
        serde_json::from_str(&fs::read_to_string(&out_json).expect("read hunt json"))
            .expect("parse hunt json");
    assert_eq!(parsed.reports.len(), 4);

    // 3. Partial `--left` without `--right` or unknown weapon ID fails cleanly.
    let partial = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
        .args(["hunt", "--left", "titan_bow", "--seeds", "2"])
        .output()
        .expect("run sim-cli hunt partial");
    assert!(!partial.status.success(), "partial --left must fail");

    let unknown = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
        .args([
            "hunt",
            "--left",
            "titan_bow",
            "--right",
            "railgun_9000",
            "--seeds",
            "2",
        ])
        .output()
        .expect("run sim-cli hunt unknown weapon");
    assert!(!unknown.status.success(), "unknown weapon id must fail");

    let _ = fs::remove_dir_all(&work_dir);
}

#[test]
fn cli_hunt_supports_duration_overrides_and_records_first_contact() {
    let work_dir = unique_temp_dir("hunt_duration_override").expect("create temp dir");
    let out_json = work_dir.join("hunt_override.json");

    let ok_output = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
        .args([
            "hunt",
            "--left",
            "demon_katana",
            "--right",
            "dragon_slayer",
            "--seeds",
            "4",
            "--start-seed",
            "48209",
            "--max-ticks",
            "1800",
            "--min-duration",
            "20.0",
            "--max-duration",
            "28.0",
            "--ultimates",
            "on",
            "--out",
        ])
        .arg(&out_json)
        .output()
        .expect("run sim-cli hunt with duration overrides");
    assert!(
        ok_output.status.success(),
        "hunt --min-duration --max-duration failed: {}",
        String::from_utf8_lossy(&ok_output.stderr)
    );
    let stdout = String::from_utf8_lossy(&ok_output.stdout);
    assert!(stdout.contains("target=20.0..=28.0s"));
    assert!(stdout.contains("1ST"));

    let parsed: HuntReport =
        serde_json::from_str(&fs::read_to_string(&out_json).expect("read hunt override json"))
            .expect("parse hunt override json");
    assert_eq!(parsed.reports.len(), 4);
    assert!(
        parsed
            .reports
            .iter()
            .any(|r| r.first_contact_secs.is_some()),
        "at least one simulated duel must record first_contact_secs"
    );

    // Inverted bounds must fail cleanly.
    let bad_bounds = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
        .args([
            "hunt",
            "--left",
            "demon_katana",
            "--right",
            "dragon_slayer",
            "--seeds",
            "2",
            "--min-duration",
            "35.0",
            "--max-duration",
            "25.0",
        ])
        .output()
        .expect("run sim-cli hunt with inverted duration bounds");
    assert!(
        !bad_bounds.status.success(),
        "inverted --min-duration / --max-duration must fail"
    );

    let _ = fs::remove_dir_all(&work_dir);
}

#[test]
fn cli_sfx_preview_renders_deterministic_non_clipping_wav() {
    let work_dir = unique_temp_dir("sfx_preview").expect("create temp dir");
    let wav_a = work_dir.join("preview_a.wav");
    let wav_b = work_dir.join("preview_b.wav");

    for dest in [&wav_a, &wav_b] {
        let output = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
            .args(["sfx-preview", "--out"])
            .arg(dest)
            .args(["--seed", "48209"])
            .output()
            .expect("run sim-cli sfx-preview");
        assert!(
            output.status.success(),
            "sim-cli sfx-preview failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            stdout.contains("6x rapid parry combo"),
            "preview stdout must list the 6x rapid parry combo cue:\n{stdout}"
        );
        assert!(
            stdout.contains("SFX_PREVIEW"),
            "preview stdout must print summary line:\n{stdout}"
        );
    }

    let bytes_a = fs::read(&wav_a).expect("read preview_a.wav");
    let bytes_b = fs::read(&wav_b).expect("read preview_b.wav");
    assert!(bytes_a.len() > 44, "WAV file must contain PCM audio data");
    assert_eq!(
        bytes_a, bytes_b,
        "identical seed must render bit-identical WAV output"
    );
    assert_eq!(
        bytes_a.get(0..4),
        Some(&b"RIFF"[..]),
        "output must be a valid RIFF WAV"
    );
    assert_eq!(
        bytes_a.get(8..12),
        Some(&b"WAVE"[..]),
        "output must have WAVE header"
    );

    let _ = fs::remove_dir_all(&work_dir);
}

#[test]
fn cli_physics_flag_defaults_to_bouncy_and_supports_classic() {
    let work_dir = unique_temp_dir("physics_flag").expect("create temp dir");
    let default_json = work_dir.join("default.json");
    let bouncy_json = work_dir.join("bouncy.json");
    let classic_json = work_dir.join("classic.json");

    let run_hunt = |extra: &[&str], out: &std::path::Path| {
        let mut args = vec![
            "hunt",
            "--left",
            "demon_katana",
            "--right",
            "dragon_slayer",
            "--start-seed",
            "48351",
            "--seeds",
            "1",
            "--ultimates",
            "on",
            "--out",
        ];
        let out_str = out.to_str().expect("utf-8 temp path");
        args.push(out_str);
        args.extend_from_slice(extra);
        let output = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
            .args(args)
            .output()
            .expect("run sim-cli hunt");
        assert!(
            output.status.success(),
            "sim-cli hunt ({extra:?}) failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8_lossy(&output.stdout).into_owned()
    };

    let out_default = run_hunt(&[], &default_json);
    let out_bouncy = run_hunt(&["--physics", "bouncy"], &bouncy_json);
    let out_classic = run_hunt(
        &["--arena", "decagon", "--physics", "classic"],
        &classic_json,
    );

    assert!(out_default.contains("physics=bouncy"), "{out_default}");
    assert!(
        out_default.contains("arena_preset=chamfered"),
        "{out_default}"
    );
    assert!(out_bouncy.contains("physics=bouncy"), "{out_bouncy}");
    assert!(out_classic.contains("physics=classic"), "{out_classic}");
    assert!(
        out_classic.contains("arena_preset=decagon"),
        "{out_classic}"
    );

    let load_hash = |p: &std::path::Path| -> String {
        let raw = fs::read_to_string(p).expect("read hunt report");
        let report: HuntReport = serde_json::from_str(&raw).expect("parse HuntReport");
        report
            .reports
            .first()
            .expect("at least one report")
            .final_state_hash
            .clone()
    };
    let h_default = load_hash(&default_json);
    let h_bouncy = load_hash(&bouncy_json);
    let h_classic = load_hash(&classic_json);

    assert_eq!(h_default, h_bouncy);
    assert_ne!(h_bouncy, h_classic);
    assert_eq!(
        h_classic,
        "936d642cffd2682dc684dcba374dd677572dfe21da742330249846e1963c8ce6"
    );

    // Invalid physics value must exit non-zero cleanly.
    let bad = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
        .args([
            "hunt",
            "--left",
            "demon_katana",
            "--right",
            "dragon_slayer",
            "--seeds",
            "1",
            "--physics",
            "ultra",
        ])
        .output()
        .expect("run sim-cli hunt with invalid physics");
    assert!(!bad.status.success(), "invalid --physics must fail");

    // Verify `render` and `tournament` subcommands also expose `--physics`.
    for sub in ["render", "tournament"] {
        let help = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
            .args([sub, "--help"])
            .output()
            .expect("run help");
        assert!(help.status.success());
        let text = String::from_utf8_lossy(&help.stdout);
        assert!(
            text.contains("--physics"),
            "`sim-cli {sub} --help` must advertise --physics:\n{text}"
        );
    }

    let _ = fs::remove_dir_all(&work_dir);
}

#[test]
fn cli_arena_flag_defaults_to_chamfered_and_supports_decagon() {
    let work_dir = unique_temp_dir("arena_flag").expect("create temp dir");
    let default_json = work_dir.join("default.json");
    let chamfered_json = work_dir.join("chamfered.json");
    let decagon_json = work_dir.join("decagon.json");

    let run_hunt = |extra: &[&str], out: &std::path::Path| {
        let mut args = vec![
            "hunt",
            "--left",
            "demon_katana",
            "--right",
            "dragon_slayer",
            "--start-seed",
            "48351",
            "--seeds",
            "1",
            "--ultimates",
            "on",
            "--max-ticks",
            "300",
            "--out",
        ];
        args.push(out.to_str().expect("utf-8 path"));
        args.extend_from_slice(extra);
        let output = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
            .args(args)
            .output()
            .expect("run sim-cli hunt");
        assert!(
            output.status.success(),
            "sim-cli hunt ({extra:?}) failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8_lossy(&output.stdout).into_owned()
    };

    let out_default = run_hunt(&[], &default_json);
    let out_chamfered = run_hunt(&["--arena", "chamfered"], &chamfered_json);
    let out_decagon = run_hunt(&["--arena", "decagon"], &decagon_json);

    assert!(
        out_default.contains("arena=`colosseum_chamfered`"),
        "{out_default}"
    );
    assert!(
        out_default.contains("arena_preset=chamfered"),
        "{out_default}"
    );
    assert!(
        out_chamfered.contains("arena_preset=chamfered"),
        "{out_chamfered}"
    );
    assert!(
        out_decagon.contains("arena=`colosseum_basic`"),
        "{out_decagon}"
    );
    assert!(
        out_decagon.contains("arena_preset=decagon"),
        "{out_decagon}"
    );

    let load_hash = |p: &std::path::Path| -> String {
        let raw = fs::read_to_string(p).expect("read hunt report");
        let report: HuntReport = serde_json::from_str(&raw).expect("parse HuntReport");
        report.reports[0].final_state_hash.clone()
    };
    assert_eq!(load_hash(&default_json), load_hash(&chamfered_json));
    assert_ne!(load_hash(&chamfered_json), load_hash(&decagon_json));

    // Invalid arena preset must exit non-zero cleanly.
    let bad = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
        .args([
            "hunt",
            "--left",
            "demon_katana",
            "--right",
            "dragon_slayer",
            "--seeds",
            "1",
            "--arena",
            "triangle",
        ])
        .output()
        .expect("run invalid arena");
    assert!(!bad.status.success(), "invalid --arena must fail");

    // Verify `render` and `tournament` subcommands advertise `--arena`.
    for sub in ["render", "tournament"] {
        let help = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
            .args([sub, "--help"])
            .output()
            .expect("run help");
        assert!(help.status.success());
        let text = String::from_utf8_lossy(&help.stdout);
        assert!(
            text.contains("--arena"),
            "`sim-cli {sub} --help` must advertise --arena:\n{text}"
        );
    }

    let _ = fs::remove_dir_all(&work_dir);
}

#[test]
fn hardening_script_path_is_relative_to_match() -> Result<(), Box<dyn std::error::Error>> {
    let root = unique_temp_dir("script_path")?;
    let preset = root.join("presets");
    let other = root.join("other");
    fs::create_dir(&preset)?;
    fs::create_dir(&other)?;
    let mut cfg = default_colosseum_match(48209);
    let weapon = &mut cfg.contestants.first_mut().ok_or("missing fighter")?.weapon;
    weapon.script_source = None;
    weapon.script_path = Some("behavior.rhai".into());
    fs::write(preset.join("match.json"), serde_json::to_vec(&cfg)?)?;
    fs::write(preset.join("behavior.rhai"), "fn on_tick(ctx) {}")?;
    fs::write(
        other.join("behavior.rhai"),
        "fn on_tick(ctx) { ctx.add_damage(1); }",
    )?;
    let hunt = |cwd: &std::path::Path| -> Result<String, Box<dyn std::error::Error>> {
        let output = Command::new(env!("CARGO_BIN_EXE_sim-cli"))
            .current_dir(cwd)
            .args(["hunt", "--seeds", "1", "--max-ticks", "3", "--match"])
            .arg(preset.join("match.json"))
            .arg("--out")
            .arg(root.join("report.json"))
            .output()?;
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report: HuntReport = serde_json::from_slice(&fs::read(root.join("report.json"))?)?;
        Ok(report
            .reports
            .first()
            .ok_or("missing seed")?
            .final_state_hash
            .clone())
    };
    let expected = hunt(&preset)?;
    assert_eq!(hunt(&other)?, expected);
    fs::write(root.join("Cargo.toml"), "[workspace]")?;
    fs::rename(preset.join("behavior.rhai"), root.join("behavior.rhai"))?;
    assert_eq!(hunt(&other)?, expected);
    fs::remove_dir_all(root)?;
    Ok(())
}
