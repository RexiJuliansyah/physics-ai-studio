//! Integration tests for `sim-cli` (`schema` and `validate` subcommands).

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use sim_core::{PrefabKind, PrefabNode, default_colosseum_match};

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
        anchor_position: Some([0.5, 0.0]),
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
