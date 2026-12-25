//! End-to-end integration tests for `sim-cli vfx-preview` (M7.0B).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

fn sim_cli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_sim-cli")
}

fn temp_dir(tag: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "sim_cli_vfx_preview_{tag}_{}_{nonce}",
        std::process::id()
    ));
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn create_source_capture(root: &Path) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let mut cfg = sim_core::build_duel_match_with_arena(
        48_209,
        "colosseum_gladius",
        "aegis_shield",
        sim_core::ArenaPreset::ChamferedSquare,
    )?;
    cfg.rules.ultimates_enabled = true;
    cfg.rules.ultimate_mode = sim_core::UltimateMode::Signature;
    if let Some(first) = cfg.contestants.first_mut() {
        first.overrides = Some(sim_core::FighterOverride {
            initial_ult_gauge: Some(100.0),
            ..sim_core::FighterOverride::default()
        });
    }
    let match_json = root.join("gladius_sig.json");
    fs::write(&match_json, serde_json::to_vec_pretty(&cfg)?)?;

    let capture_dir = root.join("source_capture");
    let prod_mp4 = root.join("production.mp4");
    let cap_out = Command::new(sim_cli_bin())
        .args([
            "render",
            "--match",
            match_json.to_str().ok_or("utf8 match")?,
            "--seed",
            "48209",
            "--aspect",
            "9:16",
            "--max-ticks",
            "75",
            "--intro-announcer",
            "disabled",
            "--out",
            prod_mp4.to_str().ok_or("utf8 mp4")?,
            "--capture-dir",
            capture_dir.to_str().ok_or("utf8 capture")?,
        ])
        .output()?;
    assert!(
        cap_out.status.success(),
        "production capture failed: {}",
        String::from_utf8_lossy(&cap_out.stderr)
    );
    Ok(capture_dir)
}

fn run_preview_ok(
    capture: &Path,
    out_dir: &Path,
    extra: &[&str],
) -> Result<Value, Box<dyn std::error::Error>> {
    let out = Command::new(sim_cli_bin())
        .arg("vfx-preview")
        .arg("--capture")
        .arg(capture)
        .args(extra)
        .arg("--out-dir")
        .arg(out_dir)
        .output()?;
    assert!(
        out.status.success(),
        "vfx-preview failed ({extra:?}): {}",
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(serde_json::from_slice(&fs::read(
        out_dir.join("preview-manifest.json"),
    )?)?)
}

#[test]
fn cli_vfx_preview_exports_match_isolated_overlay_and_dual_aspect()
-> Result<(), Box<dyn std::error::Error>> {
    let root = temp_dir("views")?;
    let capture_dir = create_source_capture(&root)?;

    // 1. Preview --view match (default 9:16).
    let match_dir = root.join("preview_match");
    let m_match = run_preview_ok(
        &capture_dir,
        &match_dir,
        &[
            "--runner-id",
            "colosseum_gladius",
            "--activation-ordinal",
            "1",
            "--expect-kind",
            "gladiator_crescent",
            "--expect-tick",
            "1",
            "--view",
            "match",
        ],
    )?;
    assert_eq!(m_match["preview_schema_version"].as_u64(), Some(1));
    assert_eq!(m_match["status"].as_str(), Some("COMPLETE"));
    assert_eq!(m_match["aspect"].as_str(), Some("Vertical9x16"));
    assert_eq!(m_match["audio"].as_str(), Some("none"));
    assert_eq!(
        m_match["replay_verification"]["mastered_sfx_pcm_matched"].as_bool(),
        Some(true)
    );
    assert!(m_match["diagnostic"].is_null());
    assert!(match_dir.join("match.mp4").is_file());
    assert!(match_dir.join("contact-sheet.png").is_file());
    assert!(match_dir.join("motion-strip.png").is_file());
    assert!(match_dir.join("tiles.json").is_file());
    assert!(!match_dir.join("preview-input.json").exists());

    // 2. Preview --view isolated-cast with --context owner-projectiles in landscape 16:9.
    let iso_dir = root.join("preview_iso_16x9");
    let m_iso = run_preview_ok(
        &capture_dir,
        &iso_dir,
        &[
            "--runner-id",
            "colosseum_gladius",
            "--activation-ordinal",
            "1",
            "--view",
            "isolated-cast",
            "--context",
            "owner-projectiles",
            "--aspect",
            "16:9",
        ],
    )?;
    assert_eq!(m_iso["status"].as_str(), Some("COMPLETE"));
    assert_eq!(m_iso["aspect"].as_str(), Some("Widescreen16x9"));
    assert_eq!(m_iso["dimensions"]["width"].as_u64(), Some(1920));
    assert_eq!(m_iso["dimensions"]["height"].as_u64(), Some(1080));
    assert_eq!(
        m_iso["layers"]["attributions"]["owner_projectiles"].as_str(),
        Some("owner_known_cast_unknown")
    );
    assert!(m_iso["layers"]["attributions"]["projectile_to_cast"].is_null());
    assert!(m_iso["layers"]["attributions"]["melee_impact_to_cast"].is_null());
    assert!(m_iso["raw_rgba_frames_written"].as_u64().unwrap_or(99) <= 16);
    assert!(iso_dir.join("isolated-cast.mp4").is_file());

    // 3. Preview --view overlay-only with explicit --frames-global START..END.
    let ov_dir = root.join("preview_overlay_window");
    let m_ov = run_preview_ok(
        &capture_dir,
        &ov_dir,
        &[
            "--runner-id",
            "colosseum_gladius",
            "--activation-ordinal",
            "1",
            "--view",
            "overlay-only",
            "--frames-global",
            "10..29",
        ],
    )?;
    assert_eq!(m_ov["status"].as_str(), Some("COMPLETE"));
    assert_eq!(m_ov["coverage"]["first_global_frame"].as_u64(), Some(10));
    assert_eq!(m_ov["coverage"]["last_global_frame"].as_u64(), Some(29));
    assert_eq!(m_ov["coverage"]["local_frame_count"].as_u64(), Some(20));
    assert_eq!(
        m_ov["coverage"]["temporal_coverage"].as_str(),
        Some("partial")
    );
    assert!(ov_dir.join("overlay-only.mp4").is_file());

    let _ = fs::remove_dir_all(&root);
    Ok(())
}

fn run_preview_expect_fail(
    capture: &Path,
    out_dir: &Path,
    extra: &[&str],
) -> Result<(), Box<dyn std::error::Error>> {
    let res = Command::new(sim_cli_bin())
        .args(["vfx-preview", "--capture"])
        .arg(capture)
        .args(extra)
        .arg("--out-dir")
        .arg(out_dir)
        .output()?;
    assert!(
        !res.status.success(),
        "preview unexpectedly succeeded for {extra:?}"
    );
    Ok(())
}

fn assert_invalid_selectors_rejected(
    capture_dir: &Path,
    root: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let invalid_cases: [&[&str]; 6] = [
        &[
            "--runner-id",
            "colosseum_gladius",
            "--activation-ordinal",
            "0",
            "--view",
            "match",
        ],
        &[
            "--runner-id",
            "colosseum_gladius",
            "--activation-ordinal",
            "1",
            "--expect-kind",
            "wrong_kind",
            "--view",
            "match",
        ],
        &[
            "--runner-id",
            "colosseum_gladius",
            "--activation-ordinal",
            "1",
            "--expect-tick",
            "999",
            "--view",
            "match",
        ],
        &[
            "--runner-id",
            "colosseum_gladius",
            "--activation-ordinal",
            "1",
            "--view",
            "match",
            "--context",
            "global-fx",
        ],
        &[
            "--runner-id",
            "colosseum_gladius",
            "--activation-ordinal",
            "1",
            "--view",
            "overlay-only",
            "--context-runner",
            "aegis_shield",
        ],
        &[
            "--runner-id",
            "colosseum_gladius",
            "--activation-ordinal",
            "1",
            "--view",
            "overlay-only",
            "--frames-global",
            "0..300",
        ],
    ];
    for (idx, extra) in invalid_cases.iter().enumerate() {
        let bad_dir = root.join(format!("bad_{idx}"));
        run_preview_expect_fail(capture_dir, &bad_dir, extra)?;
        assert!(!bad_dir.exists(), "case {idx} should not create out_dir");
    }
    Ok(())
}

#[test]
fn cli_vfx_preview_enforces_exclusive_dir_and_validation_guards()
-> Result<(), Box<dyn std::error::Error>> {
    let root = temp_dir("guards")?;
    let capture_dir = create_source_capture(&root)?;

    // 1. Exclusive directory guard: existing directory is never overwritten.
    let existing = root.join("existing_dir");
    fs::create_dir(&existing)?;
    let sentinel = existing.join("sentinel.txt");
    fs::write(&sentinel, b"untouched")?;
    run_preview_expect_fail(
        &capture_dir,
        &existing,
        &[
            "--runner-id",
            "colosseum_gladius",
            "--activation-ordinal",
            "1",
            "--view",
            "match",
        ],
    )?;
    assert_eq!(fs::read(&sentinel)?, b"untouched");

    // 2. Invalid selector / layer combinations exit non-zero without creating output dir.
    assert_invalid_selectors_rejected(&capture_dir, &root)?;

    // 3. Tampered capture fingerprint is rejected before creating out_dir.
    let tampered = root.join("tampered_capture");
    fs::create_dir(&tampered)?;
    for name in [
        "manifest.json",
        "resolved-config.json",
        "simulation.jsonl",
        "events.jsonl",
        "presentation.jsonl",
    ] {
        fs::copy(capture_dir.join(name), tampered.join(name))?;
    }
    let mut bad_manifest: Value =
        serde_json::from_slice(&fs::read(tampered.join("manifest.json"))?)?;
    bad_manifest["configuration_fingerprint"]["value"] = Value::String(String::from("0000"));
    fs::write(
        tampered.join("manifest.json"),
        serde_json::to_vec_pretty(&bad_manifest)?,
    )?;
    let bad_out = root.join("tampered_out");
    run_preview_expect_fail(
        &tampered,
        &bad_out,
        &[
            "--runner-id",
            "colosseum_gladius",
            "--activation-ordinal",
            "1",
            "--view",
            "match",
        ],
    )?;
    assert!(!bad_out.exists());

    let _ = fs::remove_dir_all(&root);
    Ok(())
}
