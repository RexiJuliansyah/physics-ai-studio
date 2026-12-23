//! Integration and regression tests for Multi-Fighter teams, `FighterOverride`, and `BossRaidConfig`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use sim_core::{
    ArenaPreset, BOSS_TEAM_ID, BossRaidConfig, CompiledMatch, DEFAULT_BOSS_SIZE_SCALE,
    DEFAULT_HP_SIZE_ALPHA, FighterOverride, FighterRole, MAX_FIGHTER_SIZE_SCALE, MAX_RAID_WAVES,
    MAX_RAIDERS_PER_WAVE, MIN_FIGHTER_SIZE_SCALE, MIN_RAID_WAVES, MIN_RAIDERS_PER_WAVE,
    PhysicsProfile, RAIDER_TEAM_ID, RaidCarryOverMode, RaidProgressEvent, RaidWaveConfig,
    SeedHuntParams, SimEvent, SimulationWorld, SurvivalHealMode, arena_for_raid,
    arena_for_raid_with_radii, boss_raid_config_schema, build_duel_match, build_raid_wave_match,
    default_raider_override_for_squad, default_raider_size_scale, evaluate_raid_wave_seed,
    run_boss_raid_with_max_ticks, run_boss_raid_with_progress, starter_weapon_catalog,
    validate_match_config,
};

fn baseline_four_wave_raid(carry_over: RaidCarryOverMode, role_hp_mult: f32) -> BossRaidConfig {
    BossRaidConfig {
        title: "SEASON 2 BOSS RAID: EXECUTIONER AXE".to_owned(),
        raid_seed: 202_606,
        boss_weapon_id: "executioner_axe".to_owned(),
        boss_base_overrides: FighterOverride {
            size_scale: Some(1.25),
            role_hp_mult: Some(role_hp_mult),
            ult_gain_mult: Some(0.55),
            passive_scaling_mult: Some(0.60),
            enrage_hp_threshold: Some(0.50),
            enrage_spin_mult: Some(1.10),
            enrage_ult_gain_mult: Some(1.15),
            ..FighterOverride::default()
        },
        raider_base_overrides: FighterOverride::default(),
        carry_over,
        ultimates: true,
        ultimate_mode: sim_core::UltimateMode::Classic,
        physics: PhysicsProfile::Bouncy,
        arena: ArenaPreset::ChamferedSquare,
        waves: vec![
            RaidWaveConfig {
                label: "W1".to_owned(),
                raider_weapon_ids: vec!["colosseum_gladius".to_owned(), "primal_spear".to_owned()],
                arena_scale: Some(1.0),
                boss_overrides: None,
                raider_overrides: None,
                ..RaidWaveConfig::default()
            },
            RaidWaveConfig {
                label: "W2".to_owned(),
                raider_weapon_ids: vec!["demon_katana".to_owned(), "titan_bow".to_owned()],
                arena_scale: Some(1.0),
                boss_overrides: None,
                raider_overrides: None,
                ..RaidWaveConfig::default()
            },
            RaidWaveConfig {
                label: "W3".to_owned(),
                raider_weapon_ids: vec![
                    "aegis_shield".to_owned(),
                    "arcane_wand".to_owned(),
                    "dragon_slayer".to_owned(),
                ],
                arena_scale: Some(1.15),
                boss_overrides: None,
                raider_overrides: None,
                ..RaidWaveConfig::default()
            },
            RaidWaveConfig {
                label: "W4".to_owned(),
                raider_weapon_ids: vec![
                    "demon_katana".to_owned(),
                    "aegis_shield".to_owned(),
                    "titan_bow".to_owned(),
                    "arcane_wand".to_owned(),
                ],
                arena_scale: Some(1.20),
                boss_overrides: None,
                raider_overrides: None,
                ..RaidWaveConfig::default()
            },
        ],
        seed_hunt: SeedHuntParams {
            min_duration_secs: 25.0,
            max_duration_secs: 42.0,
            max_attempts: 4,
        },
        seed_overrides: BTreeMap::new(),
    }
}

#[test]
fn default_fighter_override_matches_none_1v1_fast_path_bit_identically() {
    let mut cfg_none = build_duel_match(49_585, "demon_katana", "aegis_shield").expect("duel");
    cfg_none.rules.ultimates_enabled = true;

    let mut cfg_default_ov = cfg_none.clone();
    for c in &mut cfg_default_ov.contestants {
        c.overrides = Some(FighterOverride::default());
    }
    assert!(FighterOverride::default().is_identity());

    let mut w_none = SimulationWorld::try_new(&cfg_none).expect("world none");
    let mut w_ov = SimulationWorld::try_new(&cfg_default_ov).expect("world default ov");

    for _ in 0..900 {
        let s1 = w_none.step_tick();
        let s2 = w_ov.step_tick();
        assert_eq!(s1.state_hash_sha256(), s2.state_hash_sha256());
        if s1.stats.is_finished {
            break;
        }
    }
}

fn assert_no_friendly_fire_event(ev: &SimEvent, raider_ids: &BTreeSet<String>) {
    match ev {
        SimEvent::Impact {
            attacker_id,
            defender_id,
            ..
        }
        | SimEvent::WallSlam {
            attacker_id,
            defender_id,
            ..
        } => {
            assert!(
                !(raider_ids.contains(attacker_id) && raider_ids.contains(defender_id)),
                "friendly fire impact/wall-slam between allies: {attacker_id} -> {defender_id}"
            );
        }
        SimEvent::Parry {
            first_id,
            second_id,
            ..
        } => {
            assert!(
                !(raider_ids.contains(first_id) && raider_ids.contains(second_id)),
                "allies should never parry each other: {first_id} vs {second_id}"
            );
        }
        SimEvent::ProjectileHit {
            owner_id,
            target_id,
            ..
        } => {
            assert!(
                !(raider_ids.contains(owner_id) && raider_ids.contains(target_id)),
                "friendly fire projectile hit between allies: {owner_id} -> {target_id}"
            );
        }
        _ => {}
    }
}

#[test]
fn friendly_fire_is_disabled_and_team_match_ends_with_multiple_surviving_raiders() {
    let mut cfg = baseline_four_wave_raid(RaidCarryOverMode::ResetPerWave, 0.35);
    // Weak Boss so Raiders decisively win with 2..3 survivors.
    cfg.boss_base_overrides.size_scale = Some(1.0);
    cfg.boss_base_overrides.role_hp_mult = Some(0.35);
    let wave_match = build_raid_wave_match(&cfg, 2, 77_701, None, None).expect("build wave");
    validate_match_config(&wave_match).expect("valid wave match");

    let mut world = SimulationWorld::try_new(&wave_match).expect("world");
    let raider_ids: BTreeSet<String> = wave_match
        .contestants
        .iter()
        .filter(|c| c.team_id == Some(RAIDER_TEAM_ID))
        .map(|c| c.id.clone())
        .collect();
    assert_eq!(raider_ids.len(), 3);

    let mut saw_finish = false;
    let mut final_snap = world.snapshot();
    for _ in 0..2400 {
        let snap = world.step_tick();
        for ev in &snap.events {
            assert_no_friendly_fire_event(ev, &raider_ids);
        }
        // Teammates must stay separated (never collapse into the same center).
        let living_raiders: Vec<_> = snap
            .bodies
            .iter()
            .filter(|b| !b.eliminated && b.team_id == Some(RAIDER_TEAM_ID))
            .collect();
        for i in 0..living_raiders.len() {
            for j in (i + 1)..living_raiders.len() {
                let a = living_raiders[i];
                let b = living_raiders[j];
                let dist = (a.position[0] - b.position[0]).hypot(a.position[1] - b.position[1]);
                let min_expected = (a.body_radius + b.body_radius) * 0.45;
                assert!(
                    dist >= min_expected,
                    "allies overlapped excessively at tick {}: dist={dist:.3}",
                    snap.tick
                );
            }
        }
        final_snap = snap;
        if final_snap.stats.is_finished {
            saw_finish = true;
            break;
        }
    }

    assert!(
        saw_finish,
        "team match must terminate once Boss is defeated"
    );
    assert_eq!(final_snap.stats.winning_team, Some(RAIDER_TEAM_ID));
    let survivors: Vec<_> = final_snap
        .bodies
        .iter()
        .filter(|b| !b.eliminated && b.team_id == Some(RAIDER_TEAM_ID))
        .collect();
    assert!(
        survivors.len() >= 2,
        "expected >= 2 surviving raiders when weak boss falls, got {}",
        survivors.len()
    );
    let expected_lead = survivors
        .iter()
        .max_by(|a, b| {
            a.hp.total_cmp(&b.hp)
                .then_with(|| a.damage_dealt.total_cmp(&b.damage_dealt))
                .then_with(|| b.id.cmp(&a.id))
        })
        .expect("lead survivor");
    assert_eq!(
        final_snap.stats.winner_id.as_deref(),
        Some(expected_lead.id.as_str())
    );
}

#[test]
fn multi_fighter_1v2_1v3_1v4_are_deterministic_across_threads() {
    let cfg = baseline_four_wave_raid(RaidCarryOverMode::ResetPerWave, 1.8);
    for wave_idx in [0_usize, 2, 3] {
        let match_cfg = build_raid_wave_match(&cfg, wave_idx, 55_000 + wave_idx as u64, None, None)
            .expect("build wave");
        let compiled_a = CompiledMatch::try_new(&match_cfg).expect("compile a");
        let compiled_b = CompiledMatch::try_new(&match_cfg).expect("compile b");
        let seed = 88_100 + wave_idx as u64;

        let h1 = thread::spawn(move || {
            evaluate_raid_wave_seed(&compiled_a, seed, 1800, 25.0, 42.0).expect("eval a")
        });
        let h2 = thread::spawn(move || {
            evaluate_raid_wave_seed(&compiled_b, seed, 1800, 25.0, 42.0).expect("eval b")
        });
        let r1 = h1.join().expect("join 1");
        let r2 = h2.join().expect("join 2");
        assert_eq!(r1.final_state_hash, r2.final_state_hash);
        assert_eq!(r1.winning_team, r2.winning_team);
        assert_eq!(r1.mini_kos, r2.mini_kos);
        assert_eq!(r1.boss_hp_end.to_bits(), r2.boss_hp_end.to_bits());
    }
}

#[test]
fn fighter_override_size_scaling_clamps_hp_radius_and_bouncy_speed_band() {
    let catalog = starter_weapon_catalog();
    let axe = catalog
        .iter()
        .find(|w| w.id == "executioner_axe")
        .expect("axe");

    // Verify size_scale clamps to MAX_FIGHTER_SIZE_SCALE (1.55) and MIN_FIGHTER_SIZE_SCALE (0.70).
    let huge = FighterOverride {
        size_scale: Some(2.5),
        role_hp_mult: Some(2.0),
        ..FighterOverride::default()
    };
    assert!((huge.effective_size_scale() - MAX_FIGHTER_SIZE_SCALE).abs() < 1e-6);

    let tiny = FighterOverride {
        size_scale: Some(0.25),
        ..FighterOverride::default()
    };
    assert!((tiny.effective_size_scale() - MIN_FIGHTER_SIZE_SCALE).abs() < 1e-6);

    let mut cfg = baseline_four_wave_raid(RaidCarryOverMode::ResetPerWave, 2.0);
    cfg.boss_base_overrides.size_scale = Some(1.50);
    cfg.boss_base_overrides.role_hp_mult = Some(2.0);

    let match_cfg = build_raid_wave_match(&cfg, 0, 12_345, None, None).expect("wave");
    let mut world = SimulationWorld::try_new(&match_cfg).expect("world");
    let snap0 = world.snapshot();
    let boss = snap0
        .bodies
        .iter()
        .find(|b| b.role == FighterRole::RaidBoss)
        .expect("boss body");

    let expected_radius = axe.body_radius * 1.50;
    let expected_hp = axe.base_hp * 1.50_f32.powf(DEFAULT_HP_SIZE_ALPHA) * 2.0;
    assert!((boss.body_radius - expected_radius).abs() < 1e-4);
    assert!((boss.max_hp - expected_hp).abs() < 1e-2);

    // Per-runner speed ceiling in Bouncy mode must obey `13.5 * 1.50^-0.15`.
    let expected_max_speed = 13.5_f32 * 1.50_f32.powf(-0.15);
    for _ in 0..300 {
        let snap = world.step_tick();
        if let Some(b) = snap.bodies.iter().find(|b| b.role == FighterRole::RaidBoss) {
            if b.eliminated {
                break;
            }
            let speed = b.velocity[0].hypot(b.velocity[1]);
            assert!(
                speed <= expected_max_speed + 0.05,
                "scaled boss speed {speed:.3} exceeded per-runner cap {expected_max_speed:.3}"
            );
        }
    }
}

#[test]
fn enrage_latches_once_per_wave_even_after_heal_and_applies_spin_buff() {
    // Use Colosseum Gladius (which heals on impact & ultimate) with high threshold 0.98
    // so it crosses quickly, heals, and must still emit `SimEvent::Enraged` strictly once.
    let mut cfg = baseline_four_wave_raid(RaidCarryOverMode::ResetPerWave, 2.0);
    cfg.boss_weapon_id = "colosseum_gladius".to_owned();
    cfg.boss_base_overrides = FighterOverride {
        size_scale: Some(1.15),
        role_hp_mult: Some(2.0),
        enrage_hp_threshold: Some(0.95),
        enrage_spin_mult: Some(1.20),
        enrage_ult_gain_mult: Some(1.25),
        ..FighterOverride::default()
    };

    let match_cfg = build_raid_wave_match(&cfg, 0, 31_415, None, None).expect("wave");
    let mut world = SimulationWorld::try_new(&match_cfg).expect("world");

    let mut enrage_events = 0_u32;
    let mut stayed_enraged = true;
    for _ in 0..1200 {
        let snap = world.step_tick();
        for ev in &snap.events {
            if let SimEvent::Enraged { runner_id, .. } = ev
                && runner_id.starts_with("boss_")
            {
                enrage_events += 1;
            }
        }
        if enrage_events > 0
            && let Some(b) = snap.bodies.iter().find(|b| b.role == FighterRole::RaidBoss)
            && !b.enraged
        {
            stayed_enraged = false;
        }
        if snap.stats.is_finished {
            break;
        }
    }

    assert_eq!(
        enrage_events, 1,
        "Enrage must latch and emit SimEvent::Enraged exactly once per wave"
    );
    assert!(
        stayed_enraged,
        "enraged latch must remain true after healing"
    );
}

#[test]
fn passive_disabled_ranged_keeps_primary_fire_and_disables_wall_slam() {
    let mut cfg = baseline_four_wave_raid(RaidCarryOverMode::ResetPerWave, 1.5);
    cfg.waves[0].raider_weapon_ids = vec!["titan_bow".to_owned(), "aegis_shield".to_owned()];
    cfg.raider_base_overrides.passive_enabled = Some(false);

    let match_cfg = build_raid_wave_match(&cfg, 0, 9_999, None, None).expect("wave");
    let mut world = SimulationWorld::try_new(&match_cfg).expect("world");

    let mut bow_arrows_spawned = 0_u32;
    let mut shield_wall_slams = 0_u32;
    for _ in 0..360 {
        let snap = world.step_tick();
        for ev in &snap.events {
            match ev {
                SimEvent::ProjectileSpawned { owner_id, .. } if owner_id.contains("titan_bow") => {
                    bow_arrows_spawned += 1;
                }
                SimEvent::WallSlam { attacker_id, .. } if attacker_id.contains("aegis_shield") => {
                    shield_wall_slams += 1;
                }
                _ => {}
            }
        }
        if snap.stats.is_finished {
            break;
        }
    }

    assert!(
        bow_arrows_spawned >= 3,
        "ranged titan_bow must keep firing primary arrows even with passive_enabled=false"
    );
    assert_eq!(
        shield_wall_slams, 0,
        "aegis_shield wall slam must be suppressed when passive_enabled=false"
    );
}

#[test]
fn arena_for_raid_validates_all_scales_and_max_boss_size_for_both_presets() {
    let max_boss_radius = 0.66_f32 * MAX_FIGHTER_SIZE_SCALE; // Aegis Shield @ 1.55x
    for preset in [ArenaPreset::ChamferedSquare, ArenaPreset::Decagon] {
        for (raiders, scale) in [(2_usize, 1.0_f32), (3, 1.15), (4, 1.20), (4, 1.0)] {
            let arena = arena_for_raid(preset, scale, raiders, max_boss_radius)
                .expect("raid arena generation");
            sim_core::validate_and_compile_arena(&arena).unwrap_or_else(|err| {
                panic!(
                    "failed validation for preset={preset} raiders={raiders} scale={scale}: {err}"
                )
            });
        }
    }
}

#[test]
fn survival_heal_modes_and_carry_over_progression_work_deterministically() {
    assert!((SurvivalHealMode::None.compute_heal(200.0, 500.0) - 0.0).abs() < 1e-6);
    assert!(
        (SurvivalHealMode::PctMaxHp { pct: 0.25 }.compute_heal(200.0, 500.0) - 125.0).abs() < 1e-4
    );
    assert!(
        (SurvivalHealMode::PctMaxHp { pct: 0.25 }.compute_heal(450.0, 500.0) - 50.0).abs() < 1e-4
    );
    assert!(
        (SurvivalHealMode::PctMissingHp { pct: 0.30 }.compute_heal(200.0, 500.0) - 90.0).abs()
            < 1e-4
    );

    // 1. ResetPerWave: W2 starts at full max_hp with 0.0 healed.
    let mut reset_cfg = baseline_four_wave_raid(RaidCarryOverMode::ResetPerWave, 3.0);
    reset_cfg.waves.truncate(2);
    reset_cfg.seed_hunt.max_attempts = 2;
    let reset_run = run_boss_raid_with_max_ticks(&reset_cfg, Some(2400)).expect("reset run");
    assert_eq!(reset_run.waves.len(), 2);
    assert!((reset_run.waves[1].boss_hp_start - reset_run.waves[1].boss_max_hp).abs() < 1e-3);
    assert!((reset_run.waves[1].boss_hp_healed_before_wave - 0.0).abs() < 1e-6);

    // 2. Survival with PctMissingHp(0.30) + carry_ult_gauge: W2 starts at exact carried HP + heal.
    let mut surv_cfg = baseline_four_wave_raid(
        RaidCarryOverMode::Survival {
            heal_mode: SurvivalHealMode::PctMissingHp { pct: 0.30 },
            carry_ult_gauge: true,
            stop_on_boss_defeat: true,
        },
        3.5,
    );
    surv_cfg.waves.truncate(2);
    surv_cfg.seed_hunt.max_attempts = 2;
    let surv_run = run_boss_raid_with_max_ticks(&surv_cfg, Some(2400)).expect("survival run");
    assert!(surv_run.waves[0].boss_won, "tanky boss should clear W1");
    assert_eq!(surv_run.waves[0].winning_team, Some(BOSS_TEAM_ID));
    assert_eq!(surv_run.waves.len(), 2);
    let expected_heal = SurvivalHealMode::PctMissingHp { pct: 0.30 }
        .compute_heal(surv_run.waves[0].boss_hp_end, surv_run.waves[1].boss_max_hp);
    let expected_w2_start =
        (surv_run.waves[0].boss_hp_end + expected_heal).clamp(1.0, surv_run.waves[1].boss_max_hp);
    assert!((surv_run.waves[1].boss_hp_healed_before_wave - expected_heal).abs() < 1e-2);
    assert!((surv_run.waves[1].boss_hp_start - expected_w2_start).abs() < 1e-2);

    // 3. Survival stop_on_boss_defeat halts immediately after W1 loss.
    let mut fragile_cfg =
        baseline_four_wave_raid(RaidCarryOverMode::season2_survival_default(), 0.25);
    fragile_cfg.boss_base_overrides.size_scale = Some(1.0);
    fragile_cfg.seed_hunt.max_attempts = 2;
    let fragile_run = run_boss_raid_with_max_ticks(&fragile_cfg, Some(2400)).expect("fragile run");
    assert!(!fragile_run.waves[0].boss_won);
    assert_eq!(fragile_run.waves.len(), 1);
    assert!(fragile_run.stats.stopped_early);
    assert!(!fragile_run.stats.boss_cleared_all);
}

#[test]
fn raid_config_hash_schema_progress_and_cooperative_cancel_work() {
    let schema = boss_raid_config_schema();
    let schema_json = serde_json::to_string(&schema).expect("serialize schema");
    assert!(schema_json.contains("boss_weapon_id"));
    assert!(schema_json.contains("carry_over"));
    assert!(schema_json.contains("waves"));

    let mut cfg_a = baseline_four_wave_raid(RaidCarryOverMode::season2_survival_default(), 2.5);
    cfg_a.waves.truncate(2);
    cfg_a.seed_hunt.max_attempts = 2;

    let mut cfg_b = cfg_a.clone();
    cfg_b.waves[0].arena_scale = Some(1.10);
    assert_ne!(cfg_a.canonical_hash_sha256(), cfg_b.canonical_hash_sha256());

    let events: Mutex<Vec<RaidProgressEvent>> = Mutex::new(Vec::new());
    let run = run_boss_raid_with_progress(&cfg_a, Some(1800), None, |ev| {
        if let Ok(mut guard) = events.lock() {
            guard.push(ev);
        }
    })
    .expect("progress run");
    assert_eq!(run.config_hash, cfg_a.canonical_hash_sha256());

    let recorded = events.lock().expect("lock").clone();
    assert!(
        recorded
            .iter()
            .any(|e| matches!(e, RaidProgressEvent::WaveHuntStarted { .. }))
    );
    assert!(
        recorded
            .iter()
            .any(|e| matches!(e, RaidProgressEvent::WaveResolved { .. }))
    );
    assert!(
        recorded
            .iter()
            .any(|e| matches!(e, RaidProgressEvent::RaidComplete { .. }))
    );

    // Cooperative cancel aborts immediately and emits Cancelled event.
    let cancel_flag = AtomicBool::new(true);
    let saw_cancel = AtomicBool::new(false);
    let err = run_boss_raid_with_progress(&cfg_a, Some(1800), Some(&cancel_flag), |ev| {
        if matches!(ev, RaidProgressEvent::Cancelled { .. }) {
            saw_cancel.store(true, Ordering::Relaxed);
        }
    });
    assert!(err.is_err());
    assert!(saw_cancel.load(Ordering::Relaxed));
}

#[test]
fn fighter_override_weapon_caps_and_flat_scaling_bounds_hold() {
    // Verify max_weapon_scale bounds Dragon Slayer and projectile_cap bounds Arcane Wand.
    let mut cfg = baseline_four_wave_raid(RaidCarryOverMode::ResetPerWave, 2.0);
    cfg.boss_weapon_id = "dragon_slayer".to_owned();
    cfg.boss_base_overrides = FighterOverride {
        size_scale: Some(1.20),
        role_hp_mult: Some(2.0),
        max_weapon_scale: Some(1.35),
        flat_effect_hp_scale: Some(true),
        bonus_damage_mult: Some(0.5),
        heal_mult: Some(1.5),
        wall_slam_damage_mult: Some(1.25),
        thorns_mult: Some(0.75),
        ..FighterOverride::default()
    };
    cfg.waves[0].raider_weapon_ids = vec!["arcane_wand".to_owned(), "aegis_shield".to_owned()];
    cfg.raider_base_overrides = FighterOverride {
        projectile_cap: Some(2),
        ..FighterOverride::default()
    };

    let match_cfg = build_raid_wave_match(&cfg, 0, 42_042, None, None).expect("wave");
    validate_match_config(&match_cfg).expect("valid match");
    let mut world = SimulationWorld::try_new(&match_cfg).expect("world");

    for _ in 0..900 {
        let snap = world.step_tick();
        if let Some(boss) = snap.bodies.iter().find(|b| b.role == FighterRole::RaidBoss) {
            assert!(
                boss.weapon_scale <= 1.35 + 1e-4,
                "boss weapon_scale {} exceeded max_weapon_scale 1.35",
                boss.weapon_scale
            );
        }
        let wand_orbs = snap
            .projectiles
            .iter()
            .filter(|p| p.owner_id.contains("arcane_wand"))
            .count();
        assert!(
            wand_orbs <= 2,
            "arcane_wand active projectiles {wand_orbs} exceeded projectile_cap 2"
        );
        if snap.stats.is_finished {
            break;
        }
    }
}

#[test]
fn option_b_swarm_helpers_size_bounds_and_zero_hp_alpha_keep_base_hp_with_physics_scaling() {
    assert!((MIN_FIGHTER_SIZE_SCALE - 0.65).abs() < 1e-6);
    assert!((MAX_FIGHTER_SIZE_SCALE - 1.80).abs() < 1e-6);
    assert!((DEFAULT_BOSS_SIZE_SCALE - 1.45).abs() < 1e-6);
    assert!((default_raider_size_scale(2) - 0.85).abs() < 1e-6);
    assert!((default_raider_size_scale(3) - 0.82).abs() < 1e-6);
    assert!((default_raider_size_scale(4) - 0.78).abs() < 1e-6);

    let catalog = starter_weapon_catalog();
    let katana = catalog
        .iter()
        .find(|w| w.id == "demon_katana")
        .expect("demon_katana");

    let mut cfg = baseline_four_wave_raid(RaidCarryOverMode::ResetPerWave, 3.0);
    cfg.boss_base_overrides.size_scale = Some(DEFAULT_BOSS_SIZE_SCALE);
    for wave in &mut cfg.waves {
        wave.arena_scale = None;
        assert!(
            (wave.effective_arena_scale() - 1.00).abs() < 1e-6,
            "Option B default arena_scale must be 1.00 across all wave sizes"
        );
        wave.raider_overrides = Some(default_raider_override_for_squad(
            wave.raider_weapon_ids.len(),
        ));
    }
    cfg.validate().expect("Option B 4-wave raid must validate");

    // Verify W4 (1v4 at arena_scale=1.00, Boss 1.45x, Raiders 0.78x with hp_size_alpha=0.0):
    let w4_match = build_raid_wave_match(&cfg, 3, 20_264, None, None).expect("build w4");
    validate_match_config(&w4_match).expect("valid w4 match");
    let mut world = SimulationWorld::try_new(&w4_match).expect("world w4");
    let snap0 = world.snapshot();

    let raider_katana = snap0
        .bodies
        .iter()
        .find(|b| b.id.contains("demon_katana"))
        .expect("raider katana");
    // HP stays exact Season 2 base_hp when hp_size_alpha == 0.0.
    assert!(
        (raider_katana.max_hp - katana.base_hp).abs() < 1e-5,
        "Raider with hp_size_alpha=0.0 must keep exact base_hp {}, got {}",
        katana.base_hp,
        raider_katana.max_hp
    );
    assert!(
        (raider_katana.hp - katana.base_hp).abs() < 1e-5,
        "Raider starting HP must match base_hp"
    );
    // Body radius scales by 0.78x.
    assert!(
        (raider_katana.body_radius - katana.body_radius * 0.78).abs() < 1e-4,
        "Raider body_radius must scale by 0.78x"
    );
    // Agile speed ceiling scales by 0.78^-0.15 (> 13.5 m/s).
    let expected_min_speed = 7.0_f32 * 0.78_f32.powf(-0.15);
    let expected_max_speed = 13.5_f32 * 0.78_f32.powf(-0.15);
    let mut saw_faster_than_classic_floor = false;
    for _ in 0..180 {
        let snap = world.step_tick();
        if let Some(r) = snap.bodies.iter().find(|b| b.id.contains("demon_katana")) {
            if r.eliminated {
                break;
            }
            let spd = r.velocity[0].hypot(r.velocity[1]);
            assert!(
                spd <= expected_max_speed + 0.08,
                "Raider speed {spd:.3} exceeded 0.78^-0.15 cap {expected_max_speed:.3}"
            );
            if spd >= expected_min_speed - 0.1 {
                saw_faster_than_classic_floor = true;
            }
        }
    }
    assert!(
        saw_faster_than_classic_floor,
        "Raider speed compensation 0.78^-0.15 must stay active"
    );
}

#[test]
fn arena_for_raid_at_fixed_scale_1_00_supports_boss_up_to_1_80_vs_swarm_raiders() {
    let max_boss_r = 0.66_f32 * 1.80; // Aegis Shield @ 1.80x = 1.188 m
    for preset in [ArenaPreset::ChamferedSquare, ArenaPreset::Decagon] {
        for (raider_count, raider_scale) in [(2_usize, 0.85_f32), (3, 0.82), (4, 0.78)] {
            let max_raider_r = 0.66_f32 * raider_scale;
            let arena =
                arena_for_raid_with_radii(preset, 1.00, raider_count, max_boss_r, max_raider_r)
                    .expect("arena_for_raid_with_radii");
            sim_core::validate_and_compile_arena(&arena).unwrap_or_else(|err| {
                panic!("fixed 1.00x arena failed for {preset} 1v{raider_count}: {err}")
            });
        }
    }
}

#[test]
fn dynamic_raid_limits_swarm_scales_and_ui_ready_wave_fields_validate() {
    assert_eq!(MIN_RAID_WAVES, 1);
    assert_eq!(MAX_RAID_WAVES, 12);
    assert_eq!(MIN_RAIDERS_PER_WAVE, 1);
    assert_eq!(MAX_RAIDERS_PER_WAVE, 8);

    // Swarm scale progression 1..=8 (preserving Option B 0.85/0.82/0.78 for 2..=4).
    let expected_scales = [
        (1_usize, 0.95_f32),
        (2, 0.85),
        (3, 0.82),
        (4, 0.78),
        (5, 0.75),
        (6, 0.75),
        (7, 0.72),
        (8, 0.72),
    ];
    for (count, expected) in expected_scales {
        assert!(
            (default_raider_size_scale(count) - expected).abs() < 1e-6,
            "default_raider_size_scale({count}) expected {expected}, got {}",
            default_raider_size_scale(count)
        );
    }

    // Default effective_arena_scale when arena_scale == None: 1..=4 => 1.00, 5..=6 => 1.12, 7..=8 => 1.22.
    let expected_arena_scales = [
        (1_usize, 1.00_f32),
        (2, 1.00),
        (3, 1.00),
        (4, 1.00),
        (5, 1.12),
        (6, 1.12),
        (7, 1.22),
        (8, 1.22),
    ];
    for (count, expected) in expected_arena_scales {
        let wave = RaidWaveConfig {
            label: format!("W{count}"),
            raider_weapon_ids: vec!["demon_katana".to_owned(); count],
            arena_scale: None,
            boss_overrides: None,
            raider_overrides: Some(default_raider_override_for_squad(count)),
            wave_label: Some(format!("Custom Wave {count}")),
            squad_color_override: Some("#2A6D7A".to_owned()),
        };
        assert!(
            (wave.effective_arena_scale() - expected).abs() < 1e-6,
            "effective_arena_scale for {count} raiders expected {expected}, got {}",
            wave.effective_arena_scale()
        );
        assert_eq!(
            wave.display_wave_label(count - 1),
            format!("Custom Wave {count}")
        );
    }

    // Build a valid 12-wave config covering 1..=8 Raiders and UI-ready optional fields.
    let mut cfg = baseline_four_wave_raid(RaidCarryOverMode::ResetPerWave, 3.0);
    cfg.boss_base_overrides.size_scale = Some(DEFAULT_BOSS_SIZE_SCALE);
    cfg.waves = (0..12)
        .map(|idx| {
            let count = (idx % 8) + 1;
            RaidWaveConfig {
                label: format!("W{}", idx + 1),
                raider_weapon_ids: vec!["demon_katana".to_owned(); count],
                arena_scale: None,
                boss_overrides: None,
                raider_overrides: Some(default_raider_override_for_squad(count)),
                wave_label: (idx == 0).then(|| "Opening Duel".to_owned()),
                squad_color_override: (idx == 1).then(|| "#3B7DD8".to_owned()),
            }
        })
        .collect();
    cfg.validate()
        .expect("12-wave config with 1..=8 raiders must validate");

    // 13 waves must fail cleanly.
    let mut too_many_waves = cfg.clone();
    too_many_waves.waves.push(RaidWaveConfig {
        label: "W13".to_owned(),
        raider_weapon_ids: vec!["demon_katana".to_owned()],
        arena_scale: None,
        boss_overrides: None,
        raider_overrides: None,
        wave_label: None,
        squad_color_override: None,
    });
    assert!(
        too_many_waves.validate().is_err(),
        "13 waves must be rejected"
    );

    // 9 raiders in one wave must fail cleanly.
    let mut too_many_raiders = cfg.clone();
    too_many_raiders.waves[0].raider_weapon_ids = vec!["demon_katana".to_owned(); 9];
    assert!(
        too_many_raiders.validate().is_err(),
        "9 raiders must be rejected"
    );

    // Invalid hex in squad_color_override must fail cleanly.
    let mut bad_hex = cfg.clone();
    bad_hex.waves[0].squad_color_override = Some("not_a_hex".to_owned());
    assert!(
        bad_hex.validate().is_err(),
        "invalid squad_color_override hex must be rejected"
    );
}

#[test]
fn arena_for_raid_with_radii_validates_1_to_8_raiders_and_boss_up_to_1_80_both_presets() {
    let max_boss_r = 0.66_f32 * MAX_FIGHTER_SIZE_SCALE; // Aegis Shield @ 1.80x = 1.188 m
    for preset in [ArenaPreset::ChamferedSquare, ArenaPreset::Decagon] {
        for raider_count in 1..=8_usize {
            let raider_scale = default_raider_size_scale(raider_count);
            let max_raider_r = 0.66_f32 * raider_scale;
            let default_scale = match raider_count {
                1..=4 => 1.00_f32,
                5..=6 => 1.12_f32,
                _ => 1.22_f32,
            };
            for scale in [default_scale, 1.00_f32] {
                let arena =
                    arena_for_raid_with_radii(preset, scale, raider_count, max_boss_r, max_raider_r)
                        .unwrap_or_else(|err| {
                            panic!(
                                "arena_for_raid_with_radii failed for {preset} 1v{raider_count} scale={scale}: {err}"
                            )
                        });
                let compiled = sim_core::validate_and_compile_arena(&arena).unwrap_or_else(|err| {
                    panic!(
                        "validate_and_compile_arena failed for {preset} 1v{raider_count} scale={scale}: {err}"
                    )
                });
                // Verify all spawn pits exist and satisfy effective_body_radius <= spawn_pit.radius.
                for idx in 0..raider_count {
                    let pit = compiled
                        .prefabs
                        .get(&format!("spawn_raider_{idx}"))
                        .expect("raider spawn pit");
                    let sim_core::PrefabKind::StoneSpawnPit { radius, .. } = pit.prefab else {
                        panic!("expected StoneSpawnPit");
                    };
                    assert!(
                        max_raider_r <= radius + 1e-4,
                        "raider radius {max_raider_r} exceeded pit radius {radius}"
                    );
                }
            }
        }
    }
}

#[test]
fn duplicate_raider_weapons_are_deterministic_and_isolate_per_runner_state() {
    // 1. Twin Demon Katanas (1v2): verify distinct runner_ids, deterministic hash, and independent state.
    let mut katana_cfg = baseline_four_wave_raid(RaidCarryOverMode::ResetPerWave, 2.5);
    katana_cfg.waves = vec![RaidWaveConfig {
        label: "W1".to_owned(),
        raider_weapon_ids: vec!["demon_katana".to_owned(), "demon_katana".to_owned()],
        arena_scale: None,
        boss_overrides: None,
        raider_overrides: Some(default_raider_override_for_squad(2)),
        wave_label: Some("Twin Blades".to_owned()),
        squad_color_override: None,
    }];
    katana_cfg.validate().expect("twin katana config valid");

    let m_katana = build_raid_wave_match(&katana_cfg, 0, 42_101, None, None).expect("build wave");
    assert_eq!(m_katana.contestants[1].id, "raider_1_demon_katana");
    assert_eq!(m_katana.contestants[2].id, "raider_2_demon_katana");
    // Opposite initial angular velocities so clones clash naturally.
    assert!(
        m_katana.contestants[1].weapon.initial_angular_velocity
            * m_katana.contestants[2].weapon.initial_angular_velocity
            < 0.0
    );

    let comp_a = CompiledMatch::try_new(&m_katana).expect("compile a");
    let comp_b = CompiledMatch::try_new(&m_katana).expect("compile b");
    let eval_a = evaluate_raid_wave_seed(&comp_a, 42_101, 1800, 22.0, 42.0).expect("eval a");
    let eval_b = evaluate_raid_wave_seed(&comp_b, 42_101, 1800, 22.0, 42.0).expect("eval b");
    assert_eq!(eval_a.final_state_hash, eval_b.final_state_hash);
    assert!(!eval_a.had_script_fault);

    // Run step-by-step and verify the two clones diverge in HP/stacks/ult/damage (isolated state).
    let mut w_katana = SimulationWorld::from_compiled(&comp_a, 42_101).expect("world");
    let mut saw_divergent_clone_state = false;
    for _ in 0..900 {
        let snap = w_katana.step_tick();
        let r1 = snap.bodies.iter().find(|b| b.id == "raider_1_demon_katana");
        let r2 = snap.bodies.iter().find(|b| b.id == "raider_2_demon_katana");
        if let (Some(a), Some(b)) = (r1, r2)
            && ((a.hp - b.hp).abs() > 0.5
                || a.stacks != b.stacks
                || (a.ultimate_gauge - b.ultimate_gauge).abs() > 0.5)
        {
            saw_divergent_clone_state = true;
            break;
        }
        if snap.stats.is_finished {
            break;
        }
    }
    assert!(
        saw_divergent_clone_state,
        "duplicate demon_katana runners must track isolated HP/stacks/ult state per runner_id"
    );

    // 2. Triple Titan Bows (1v3): verify each clone owns its own projectiles keyed by runner_id.
    let mut bow_cfg = baseline_four_wave_raid(RaidCarryOverMode::ResetPerWave, 2.5);
    bow_cfg.waves = vec![RaidWaveConfig {
        label: "W1".to_owned(),
        raider_weapon_ids: vec![
            "titan_bow".to_owned(),
            "titan_bow".to_owned(),
            "titan_bow".to_owned(),
        ],
        arena_scale: None,
        boss_overrides: None,
        raider_overrides: Some(default_raider_override_for_squad(3)),
        wave_label: Some("Triple Volley".to_owned()),
        squad_color_override: None,
    }];
    bow_cfg.validate().expect("triple bow config valid");
    let m_bow = build_raid_wave_match(&bow_cfg, 0, 55_303, None, None).expect("build bow");
    let mut w_bow = SimulationWorld::try_new(&m_bow).expect("world bow");
    let mut arrow_owners: BTreeSet<String> = BTreeSet::new();
    for _ in 0..360 {
        let snap = w_bow.step_tick();
        for ev in &snap.events {
            if let SimEvent::ProjectileSpawned { owner_id, .. } = ev {
                arrow_owners.insert(owner_id.clone());
            }
        }
        if snap.stats.is_finished {
            break;
        }
    }
    assert!(
        arrow_owners.contains("raider_1_titan_bow")
            && arrow_owners.contains("raider_2_titan_bow")
            && arrow_owners.contains("raider_3_titan_bow"),
        "all three duplicate titan_bow runners must spawn arrows with distinct runner_id owners, got {arrow_owners:?}"
    );
}
