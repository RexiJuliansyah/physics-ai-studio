//! End-to-end integration tests for `sim-cli sfx-preview` (M7.0C Signature SFX Lab).

#![allow(clippy::indexing_slicing)]

use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;
use sha2::{Digest, Sha256};

type TestResult = Result<(), Box<dyn Error>>;

fn unique_temp_dir(tag: &str) -> Result<PathBuf, Box<dyn Error>> {
    let dir = std::env::temp_dir().join(format!(
        "kurok_cli_sfx_preview_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_sim-cli"))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn read_manifest(dir: &Path) -> Result<Value, Box<dyn Error>> {
    Ok(serde_json::from_str(&fs::read_to_string(
        dir.join("audio-preview-manifest.json"),
    )?)?)
}

fn render_capture_fixture(
    work: &Path,
    name: &str,
    cfg: &sim_core::MatchConfig,
    seed: u64,
    max_ticks: u64,
    extra_args: &[&str],
) -> Result<PathBuf, Box<dyn Error>> {
    let json_path = work.join(format!("{name}.json"));
    let mp4_path = work.join(format!("{name}.mp4"));
    let cap_dir = work.join(format!("{name}_capture"));
    fs::write(&json_path, serde_json::to_vec_pretty(cfg)?)?;
    let out = cli()
        .args(["render", "--match"])
        .arg(&json_path)
        .args([
            "--seed",
            &seed.to_string(),
            "--aspect",
            "9:16",
            "--intro-announcer",
            "disabled",
            "--max-ticks",
            &max_ticks.to_string(),
        ])
        .args(extra_args)
        .arg("--out")
        .arg(&mp4_path)
        .arg("--capture-dir")
        .arg(&cap_dir)
        .output()?;
    assert!(
        out.status.success(),
        "render capture `{name}` failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(cap_dir)
}

fn build_simultaneous_mini_ko_raid_fixture() -> Result<sim_core::MatchConfig, Box<dyn Error>> {
    let raid_cfg = sim_core::BossRaidConfig {
        title: String::from("M7.0C Simultaneous Raid + Mini-KO Fixture"),
        raid_seed: 2026,
        boss_weapon_id: String::from("executioner_axe"),
        boss_base_overrides: sim_core::FighterOverride {
            size_scale: Some(1.45),
            role_hp_mult: Some(3.25),
            initial_hp: Some(150.0),
            enrage_hp_threshold: Some(0.99),
            initial_ult_gauge: Some(100.0),
            ..sim_core::FighterOverride::default()
        },
        raider_base_overrides: sim_core::FighterOverride {
            initial_ult_gauge: Some(100.0),
            ..sim_core::FighterOverride::default()
        },
        carry_over: sim_core::RaidCarryOverMode::ResetPerWave,
        ultimates: true,
        ultimate_mode: sim_core::UltimateMode::Signature,
        physics: sim_core::PhysicsProfile::Bouncy,
        arena: sim_core::ArenaPreset::ChamferedSquare,
        waves: vec![sim_core::RaidWaveConfig {
            label: String::from("W6"),
            raider_weapon_ids: vec![
                String::from("colosseum_gladius"),
                String::from("colosseum_gladius"),
                String::from("aegis_shield"),
                String::from("titan_bow"),
                String::from("arcane_wand"),
            ],
            arena_scale: Some(1.12),
            ..sim_core::RaidWaveConfig::default()
        }],
        seed_hunt: sim_core::SeedHuntParams::default(),
        seed_overrides: BTreeMap::new(),
    };
    let mut cfg = sim_core::build_raid_wave_match(&raid_cfg, 0, 76_003, None, None)?;
    if let Some(slot2) = cfg.contestants.get_mut(2) {
        slot2.id = String::from("raider_2_demon_katana");
    }
    if let Some(slot3) = cfg.contestants.get_mut(3) {
        slot3.overrides = Some(sim_core::FighterOverride {
            initial_hp: Some(1.0),
            ..slot3.overrides.clone().unwrap_or_default()
        });
    }
    Ok(cfg)
}

fn build_bow_signature_duel() -> Result<sim_core::MatchConfig, Box<dyn Error>> {
    let mut cfg = sim_core::build_duel_match(48_209, "titan_bow", "aegis_shield")?;
    cfg.rules.ultimates_enabled = true;
    cfg.rules.ultimate_mode = sim_core::UltimateMode::Signature;
    cfg.contestants[0].overrides = Some(sim_core::FighterOverride {
        initial_ult_gauge: Some(100.0),
        ..sim_core::FighterOverride::default()
    });
    Ok(cfg)
}

#[test]
fn legacy_sfx_preview_default_demo_reel_remains_bit_identical() -> TestResult {
    let work = unique_temp_dir("legacy")?;
    let wav_a = work.join("legacy_a.wav");
    let wav_b = work.join("legacy_b.wav");
    for dest in [&wav_a, &wav_b] {
        let out = cli()
            .args(["sfx-preview", "--out"])
            .arg(dest)
            .args(["--seed", "48209"])
            .output()?;
        assert!(
            out.status.success(),
            "legacy sfx-preview failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("SFX_PREVIEW"));
        assert!(stdout.contains("cues=19"));
    }
    let bytes_a = fs::read(&wav_a)?;
    let bytes_b = fs::read(&wav_b)?;
    assert_eq!(bytes_a, bytes_b);

    let expected_wav = work.join("expected.wav");
    sim_render::render_sfx_preview(48_209)
        .track
        .write_wav(&expected_wav)?;
    assert_eq!(bytes_a, fs::read(&expected_wav)?);
    let _ = fs::remove_dir_all(&work);
    Ok(())
}

#[test]
fn recipe_mode_exports_single_recipe_components_and_all_14_catalog_with_documented_cap()
-> TestResult {
    let work = unique_temp_dir("recipe")?;
    let single_dir = work.join("single_ult");
    let out = cli()
        .args([
            "sfx-preview",
            "--recipe",
            "ultimate-trigger",
            "--seed",
            "48209",
            "--emit-components",
            "--emit-mastered-audition",
            "--out-dir",
        ])
        .arg(&single_dir)
        .output()?;
    assert!(
        out.status.success(),
        "single recipe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let manifest = read_manifest(&single_dir)?;
    assert_eq!(manifest["audio_preview_schema_version"], 1);
    assert_eq!(manifest["status"], "COMPLETE");
    assert_eq!(manifest["mode"], "recipe");
    assert!(single_dir.join("recipe_voice.wav").is_file());
    assert!(single_dir.join("recipe_audition_mastered.wav").is_file());
    assert!(
        single_dir
            .join("components/ultimate-trigger_sub.wav")
            .is_file()
    );
    assert!(
        single_dir
            .join("components/ultimate-trigger_riser.wav")
            .is_file()
    );
    assert_eq!(
        manifest["artifacts"]["audition_mastered"]["audio_provenance_class"],
        "diagnostic_rerender_mastered"
    );
    assert_eq!(
        manifest["artifacts"]["audition_mastered"]["reconstructs_production_mix"],
        false
    );

    let catalog_dir = work.join("all_14");
    let cat_out = cli()
        .args([
            "sfx-preview",
            "--recipe",
            "all",
            "--seed",
            "48209",
            "--emit-components",
            "--out-dir",
        ])
        .arg(&catalog_dir)
        .output()?;
    assert!(
        cat_out.status.success(),
        "all-recipe catalog failed: {}",
        String::from_utf8_lossy(&cat_out.stderr)
    );
    let cat_manifest = read_manifest(&catalog_dir)?;
    assert_eq!(cat_manifest["status"], "COMPLETE");
    assert_eq!(
        cat_manifest["artifacts"]["recipes"]
            .as_array()
            .map(Vec::len),
        Some(14)
    );
    assert_eq!(
        cat_manifest["artifacts"]["components"]
            .as_array()
            .map(Vec::len),
        Some(32)
    );
    let omitted = cat_manifest["omitted_component_exports"]
        .as_array()
        .ok_or("missing omitted_component_exports")?;
    assert_eq!(omitted.len(), 1);
    assert!(
        omitted[0]["reproduce_command"]
            .as_str()
            .is_some_and(|cmd| cmd.contains("--recipe") && cmd.contains("--emit-components"))
    );
    let _ = fs::remove_dir_all(&work);
    Ok(())
}

#[test]
fn recipe_mode_exports_guillotine_rampage_signature_recipe_and_components() -> TestResult {
    let work = unique_temp_dir("guillotine_rampage")?;
    let axe_dir = work.join("single_guillotine_rampage");
    let axe_out = cli()
        .args([
            "sfx-preview",
            "--recipe",
            "guillotine-rampage",
            "--seed",
            "48209",
            "--emit-components",
            "--emit-mastered-audition",
            "--out-dir",
        ])
        .arg(&axe_dir)
        .output()?;
    assert!(
        axe_out.status.success(),
        "guillotine-rampage recipe failed: {}",
        String::from_utf8_lossy(&axe_out.stderr)
    );
    let axe_manifest = read_manifest(&axe_dir)?;
    assert_eq!(axe_manifest["status"], "COMPLETE");
    assert_eq!(axe_manifest["mode"], "recipe");
    assert_eq!(
        axe_manifest["artifacts"]["recipe_voice"]["sfx_kind"],
        "GuillotineRampage"
    );
    assert_eq!(
        axe_manifest["artifacts"]["recipe_voice"]["sample_frames"],
        5_760
    );
    assert!(
        axe_manifest["artifacts"]["recipe_voice"]["component_reconstruction_max_abs_err_f32"]
            .as_f64()
            .is_some_and(|e| e <= 1e-6)
    );
    for comp in ["iron_edge", "iron_modes", "low_mid_weight", "blade_air"] {
        assert!(
            axe_dir
                .join(format!("components/guillotine-rampage_{comp}.wav"))
                .is_file(),
            "missing component WAV for `{comp}`"
        );
    }
    assert!(axe_dir.join("recipe_audition_mastered.wav").is_file());

    // Unknown recipe error hint must advertise guillotine-rampage alongside core slugs.
    let bad_dir = work.join("bad_recipe");
    let bad_out = cli()
        .args(["sfx-preview", "--recipe", "nonexistent-recipe", "--out-dir"])
        .arg(&bad_dir)
        .output()?;
    assert!(!bad_out.status.success());
    assert!(
        String::from_utf8_lossy(&bad_out.stderr).contains("guillotine-rampage"),
        "unknown recipe error must list guillotine-rampage"
    );
    let _ = fs::remove_dir_all(&work);
    Ok(())
}

fn verify_exact_pcm_slice_bytes(cap_dir: &Path, out_dir: &Path, manifest: &Value) -> TestResult {
    let start_smp = usize::try_from(
        manifest["window"]["start_sample_frame"]
            .as_u64()
            .ok_or("missing start_sample_frame")?,
    )?;
    let end_smp = usize::try_from(
        manifest["window"]["end_sample_frame"]
            .as_u64()
            .ok_or("missing end_sample_frame")?,
    )?;
    let src_wav = fs::read(cap_dir.join("audio/mastered_sfx_pcm.wav"))?;
    let (src_off, _) = sim_render::audio_diag::wav_data_chunk_range(&src_wav)?;
    let expected_slice = &src_wav[src_off + start_smp * 4..src_off + end_smp * 4];
    let out_wav = fs::read(out_dir.join("production_context_sfx.wav"))?;
    let (out_off, out_len) = sim_render::audio_diag::wav_data_chunk_range(&out_wav)?;
    assert_eq!(&out_wav[out_off..out_off + out_len], expected_slice);
    assert_eq!(
        manifest["artifacts"]["production_context_sfx"]["sha256_pcm"].as_str(),
        Some(sha256_hex(expected_slice).as_str())
    );
    Ok(())
}

fn verify_error_guards(work: &Path, cap_dir: &Path, existing_out: &Path) -> TestResult {
    let dup = cli()
        .args(["sfx-preview", "--capture"])
        .arg(cap_dir)
        .args([
            "--runner-id",
            "titan_bow",
            "--activation-ordinal",
            "1",
            "--out-dir",
        ])
        .arg(existing_out)
        .output()?;
    assert!(!dup.status.success());

    let inside_src = cap_dir.join("forbidden_sub");
    let inside_run = cli()
        .args(["sfx-preview", "--capture"])
        .arg(cap_dir)
        .args([
            "--runner-id",
            "titan_bow",
            "--activation-ordinal",
            "1",
            "--out-dir",
        ])
        .arg(&inside_src)
        .output()?;
    assert!(!inside_run.status.success());
    assert!(!inside_src.exists());

    let cfg = build_bow_signature_duel()?;
    let no_audio_cap = render_capture_fixture(work, "no_audio", &cfg, 48_209, 60, &["--no-audio"])?;
    let rej_dir = work.join("rejected_no_audio");
    let rej = cli()
        .args(["sfx-preview", "--capture"])
        .arg(&no_audio_cap)
        .args([
            "--runner-id",
            "titan_bow",
            "--activation-ordinal",
            "1",
            "--out-dir",
        ])
        .arg(&rej_dir)
        .output()?;
    assert!(!rej.status.success());
    assert!(!rej_dir.exists());
    Ok(())
}

fn verify_mid_tail_window(work: &Path, cap_dir: &Path) -> TestResult {
    let mid_dir = work.join("bow_mid_tail");
    let mid = cli()
        .args(["sfx-preview", "--capture"])
        .arg(cap_dir)
        .args([
            "--runner-id",
            "titan_bow",
            "--activation-ordinal",
            "1",
            "--mode",
            "runner-context",
            "--frames-global",
            "5..70",
            "--emit-stems",
            "--out-dir",
        ])
        .arg(&mid_dir)
        .output()?;
    assert!(
        mid.status.success(),
        "{}",
        String::from_utf8_lossy(&mid.stderr)
    );
    let m_mid = read_manifest(&mid_dir)?;
    assert!(
        m_mid["window"]["audio_history"]["pre_window_overlapping_voice_count"]
            .as_u64()
            .is_some_and(|n| n >= 1)
    );
    let voices_txt = fs::read_to_string(mid_dir.join("voices.jsonl"))?;
    assert!(
        voices_txt.contains("\"spawned_during_cast_window\":true")
            && voices_txt.contains("\"projectile_to_cast\":null")
    );
    Ok(())
}

#[test]
fn occurrence_mode_verifies_exact_pcm_slice_post_cast_projectiles_pre_window_tail_and_guards()
-> TestResult {
    let work = unique_temp_dir("occurrence")?;
    let cfg = build_bow_signature_duel()?;
    let cap_dir = render_capture_fixture(&work, "bow_sig", &cfg, 48_209, 100, &[])?;

    let out_strict = work.join("bow_strict");
    let out_runner = work.join("bow_runner");
    for (mode, dest) in [("strict", &out_strict), ("runner-context", &out_runner)] {
        let run = cli()
            .args(["sfx-preview", "--capture"])
            .arg(&cap_dir)
            .args([
                "--runner-id",
                "titan_bow",
                "--activation-ordinal",
                "1",
                "--expect-kind",
                "cyclone_volley",
                "--expect-tick",
                "1",
                "--mode",
                mode,
                "--pre-frames",
                "15",
                "--post-frames",
                "45",
                "--emit-voices",
                "--emit-stems",
                "--emit-components",
                "--out-dir",
            ])
            .arg(dest)
            .output()?;
        assert!(
            run.status.success(),
            "occurrence `{mode}` failed: {}",
            String::from_utf8_lossy(&run.stderr)
        );
    }

    let m_strict = read_manifest(&out_strict)?;
    let m_runner = read_manifest(&out_runner)?;
    assert_eq!(m_runner["audio_preview_schema_version"], 1);
    assert_eq!(m_runner["status"], "COMPLETE");
    assert_eq!(
        m_runner["replay_verification"]["full_mastered_sfx_pcm_matched"],
        true
    );
    assert_eq!(
        m_runner["replay_verification"]["sliced_production_pcm_matched"],
        true
    );
    assert!(
        m_runner["replay_verification"]["pre_master_bus_reconstruction_max_abs_err_f32"]
            .as_f64()
            .is_some_and(|e| e <= 1e-6)
    );
    assert!(
        m_runner["replay_verification"]["selected_plus_complement_max_abs_err_f32"]
            .as_f64()
            .is_some_and(|e| e <= 1e-6)
    );
    assert_eq!(
        m_runner["attributions"]["melee_impact_to_cast"],
        Value::Null
    );
    assert_eq!(m_runner["attributions"]["projectile_to_cast"], Value::Null);
    assert_ne!(
        m_strict["artifacts"]["sequence_selected_pre_master"]["sha256_pcm"],
        m_runner["artifacts"]["sequence_selected_pre_master"]["sha256_pcm"]
    );
    verify_exact_pcm_slice_bytes(&cap_dir, &out_runner, &m_runner)?;
    verify_mid_tail_window(&work, &cap_dir)?;
    verify_error_guards(&work, &cap_dir, &out_runner)?;
    let _ = fs::remove_dir_all(&work);
    Ok(())
}

fn verify_duplicate_and_mismatch_sync(work: &Path, raid_cap: &Path, vfx_dir: &Path) -> TestResult {
    let dup_dir = work.join("sfx_dup_weapon");
    let dup_run = cli()
        .args(["sfx-preview", "--capture"])
        .arg(raid_cap)
        .args([
            "--runner-id",
            "raider_2_demon_katana",
            "--activation-ordinal",
            "1",
            "--expect-kind",
            "gladiator_crescent",
            "--mode",
            "runner-context",
            "--emit-voices",
            "--out-dir",
        ])
        .arg(&dup_dir)
        .output()?;
    assert!(
        dup_run.status.success(),
        "duplicate weapon failed: {}",
        String::from_utf8_lossy(&dup_run.stderr)
    );
    let m_dup = read_manifest(&dup_dir)?;
    assert_eq!(m_dup["selection"]["runner_id"], "raider_2_demon_katana");
    assert_eq!(m_dup["selection"]["weapon_id"], "colosseum_gladius");
    assert_eq!(m_dup["selection"]["signature_kind"], "gladiator_crescent");

    let bad_sync = work.join("bad_sync");
    let bad_run = cli()
        .args(["sfx-preview", "--capture"])
        .arg(raid_cap)
        .args([
            "--runner-id",
            "raider_2_demon_katana",
            "--activation-ordinal",
            "1",
            "--sync-vfx-dir",
        ])
        .arg(vfx_dir)
        .arg("--out-dir")
        .arg(&bad_sync)
        .output()?;
    assert!(!bad_run.status.success());
    assert!(!bad_sync.exists());
    Ok(())
}

#[test]
fn raid_simultaneous_mini_ko_duplicate_weapon_safe_audition_and_av_sync_end_to_end() -> TestResult {
    let work = unique_temp_dir("raid_sync_e2e")?;
    let raid_cfg = build_simultaneous_mini_ko_raid_fixture()?;
    let raid_cap = render_capture_fixture(&work, "raid_w6", &raid_cfg, 76_003, 95, &[])?;

    let vfx_dir = work.join("vfx_boss_iso");
    let vfx_run = cli()
        .args(["vfx-preview", "--capture"])
        .arg(&raid_cap)
        .args([
            "--runner-id",
            "boss_executioner_axe",
            "--activation-ordinal",
            "1",
            "--expect-kind",
            "guillotine_rampage",
            "--expect-tick",
            "1",
            "--view",
            "isolated-cast",
            "--post-frames",
            "15",
            "--out-dir",
        ])
        .arg(&vfx_dir)
        .output()?;
    assert!(
        vfx_run.status.success(),
        "vfx-preview failed: {}",
        String::from_utf8_lossy(&vfx_run.stderr)
    );

    let sync_dir = work.join("sfx_raid_sync");
    let sync_run = cli()
        .args(["sfx-preview", "--capture"])
        .arg(&raid_cap)
        .args([
            "--runner-id",
            "boss_executioner_axe",
            "--activation-ordinal",
            "1",
            "--expect-kind",
            "guillotine_rampage",
            "--expect-tick",
            "1",
            "--mode",
            "match-context",
            "--emit-voices",
            "--emit-stems",
            "--emit-components",
            "--sync-vfx-dir",
        ])
        .arg(&vfx_dir)
        .arg("--out-dir")
        .arg(&sync_dir)
        .output()?;
    assert!(
        sync_run.status.success(),
        "sfx-preview sync failed: {}",
        String::from_utf8_lossy(&sync_run.stderr)
    );

    let m_sync = read_manifest(&sync_dir)?;
    assert_eq!(m_sync["status"], "COMPLETE");
    let raw_peak = m_sync["artifacts"]["sequence_selected_pre_master"]["peak_abs_f32"]
        .as_f64()
        .ok_or("missing raw peak")?;
    assert!(raw_peak > 1.0);
    assert!(sync_dir.join("sequence_selected_audition.wav").is_file());
    let sync_videos = m_sync["sync_videos"]
        .as_array()
        .ok_or("missing sync_videos")?;
    assert_eq!(sync_videos.len(), 2);
    for vid in sync_videos {
        assert_eq!(vid["video_stream_hash_matched"], true);
        assert_eq!(vid["audio_codec"], "aac");
        assert!(
            sync_dir
                .join(vid["path"].as_str().ok_or("missing path")?)
                .is_file()
        );
    }
    assert_eq!(
        sync_videos[1]["source_audio_provenance_class"],
        "diagnostic_audition_attenuated"
    );
    assert_eq!(
        sync_videos[1]["audition_attenuation"]["attenuation_required"],
        true
    );

    verify_duplicate_and_mismatch_sync(&work, &raid_cap, &vfx_dir)?;
    let _ = fs::remove_dir_all(&work);
    Ok(())
}
