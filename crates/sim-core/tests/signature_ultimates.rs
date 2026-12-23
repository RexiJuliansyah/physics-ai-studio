//! TDD integration tests for `UltimateMode::Signature` and all 8 bespoke Signature Ultimates.

use std::collections::BTreeMap;

use sim_core::{
    ArenaPreset, BossRaidConfig, DEFAULT_CHAMFERED_CHAMFER, DEFAULT_CHAMFERED_HALF_EXTENT,
    DEFAULT_CHAMFERED_WALL_THICKNESS, FighterOverride, MatchRules, PhysicsProfile, ProjectileKind,
    RaidCarryOverMode, RaidWaveConfig, SeedHuntParams, SignatureKind, SignaturePhase, SimEvent,
    SimulationWorld, UltimateMode, boss_raid_config_schema, build_duel_match_with_arena,
    build_raid_wave_match, chamfered_square_half_planes_local, chamfered_square_inner_params,
    match_config_schema, starter_weapon_catalog, tournament_config_schema,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[test]
fn ultimate_mode_defaults_to_classic_and_appears_in_json_schemas() -> TestResult {
    assert_eq!(UltimateMode::default(), UltimateMode::Classic);

    let rules: MatchRules = serde_json::from_str(r#"{"ultimates_enabled": true}"#)?;
    assert_eq!(rules.ultimate_mode, UltimateMode::Classic);

    let sig_rules: MatchRules =
        serde_json::from_str(r#"{"ultimates_enabled": true, "ultimate_mode": "signature"}"#)?;
    assert_eq!(sig_rules.ultimate_mode, UltimateMode::Signature);

    let match_schema_json = serde_json::to_string(&match_config_schema())?;
    let raid_schema_json = serde_json::to_string(&boss_raid_config_schema())?;
    let tourney_schema_json = serde_json::to_string(&tournament_config_schema())?;
    for (name, schema) in [
        ("match", &match_schema_json),
        ("raid", &raid_schema_json),
        ("tournament", &tourney_schema_json),
    ] {
        assert!(
            schema.contains("ultimate_mode"),
            "{name} JSON schema must include `ultimate_mode`"
        );
        assert!(
            schema.contains("signature"),
            "{name} JSON schema must expose `signature` variant"
        );
    }
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn all_eight_signature_ultimates_activate_deterministically_and_stay_within_chamfer_bounds()
-> TestResult {
    let expected_kinds = [
        ("titan_bow", SignatureKind::CycloneVolley),
        ("primal_spear", SignatureKind::TripleSkewer),
        ("colosseum_gladius", SignatureKind::GladiatorCrescent),
        ("demon_katana", SignatureKind::IaidoFlashCut),
        ("dragon_slayer", SignatureKind::SeismicCleave),
        ("aegis_shield", SignatureKind::AegisBastionNova),
        ("arcane_wand", SignatureKind::StarfallRicochet),
        ("executioner_axe", SignatureKind::GuillotineRampage),
    ];

    let (inner_h, inner_c) = chamfered_square_inner_params(
        DEFAULT_CHAMFERED_HALF_EXTENT,
        DEFAULT_CHAMFERED_CHAMFER,
        DEFAULT_CHAMFERED_WALL_THICKNESS,
    );
    let half_planes = chamfered_square_half_planes_local(inner_h, inner_c);

    for &(weapon_id, expected_kind) in &expected_kinds {
        let opponent_id = if weapon_id == "aegis_shield" {
            "titan_bow"
        } else {
            "aegis_shield"
        };
        let mut cfg = build_duel_match_with_arena(
            48_209,
            weapon_id,
            opponent_id,
            ArenaPreset::ChamferedSquare,
        )?;
        cfg.rules.ultimates_enabled = true;
        cfg.rules.ultimate_mode = UltimateMode::Signature;
        // Start caster at full gauge so Signature Ultimate fires cleanly on tick 1.
        cfg.contestants[0].overrides = Some(FighterOverride {
            initial_ult_gauge: Some(100.0),
            ..FighterOverride::default()
        });
        if weapon_id == "executioner_axe" {
            // Also enable Phase 2 Enrage on Executioner Axe to exercise the extra shockwave path.
            cfg.contestants[0].overrides = Some(FighterOverride {
                initial_ult_gauge: Some(100.0),
                enrage_hp_threshold: Some(0.99),
                initial_hp: Some(150.0),
                ..FighterOverride::default()
            });
        }

        let mut world_a = SimulationWorld::try_new(&cfg)?;
        let mut world_b = SimulationWorld::try_new(&cfg)?;

        let mut saw_telegraph = false;
        let mut saw_active = false;
        let mut saw_crescent = false;
        let mut arrow_spawns = 0_u32;
        let mut orb_spawns = 0_u32;
        let mut script_warnings = 0_usize;

        for _ in 0..180 {
            let sa = world_a.step_tick();
            let sb = world_b.step_tick();
            assert_eq!(
                sa.state_hash_sha256(),
                sb.state_hash_sha256(),
                "{weapon_id}: Signature Ultimate simulation must be 100% deterministic at tick {}",
                sa.tick
            );
            script_warnings += sa.script_warnings.len();

            for body in &sa.bodies {
                if !body.eliminated {
                    for &(normal, dist) in &half_planes {
                        let proj = body.position[0] * normal[0] + body.position[1] * normal[1];
                        assert!(
                            proj <= dist - body.body_radius + 0.05,
                            "{weapon_id}: fighter `{}` clipped outside chamfer plane (proj={proj:.3}, max={:.3}) at tick {}",
                            body.id,
                            dist - body.body_radius,
                            sa.tick
                        );
                    }
                }
            }

            for eff in &sa.signature_effects {
                if eff.runner_id == weapon_id && eff.kind == expected_kind {
                    if eff.phase == SignaturePhase::Telegraph {
                        saw_telegraph = true;
                    }
                    if eff.phase == SignaturePhase::Active {
                        saw_active = true;
                    }
                }
            }

            for ev in &sa.events {
                if let SimEvent::ProjectileSpawned {
                    owner_id,
                    projectile_kind,
                    ..
                } = ev
                    && owner_id == weapon_id
                {
                    match projectile_kind {
                        ProjectileKind::CrescentSlash => saw_crescent = true,
                        ProjectileKind::Arrow => arrow_spawns += 1,
                        ProjectileKind::ArcaneOrb => orb_spawns += 1,
                    }
                }
            }
        }

        assert_eq!(
            script_warnings, 0,
            "{weapon_id}: expected 0 script warnings"
        );
        assert!(
            saw_telegraph && saw_active,
            "{weapon_id}: must progress through Telegraph ({saw_telegraph}) and Active ({saw_active}) phases"
        );
        if weapon_id == "colosseum_gladius" {
            assert!(
                saw_crescent,
                "colosseum_gladius Signature Ultimate must spawn CrescentSlash wave projectile"
            );
        }
        if weapon_id == "titan_bow" {
            assert!(
                arrow_spawns >= 8,
                "titan_bow Cyclone Volley must fire >= 8 arrows, got {arrow_spawns}"
            );
        }
        if weapon_id == "arcane_wand" {
            assert!(
                orb_spawns >= 3,
                "arcane_wand Starfall Ricochet must fire >= 3 orbs, got {orb_spawns}"
            );
        }
    }

    assert_eq!(starter_weapon_catalog().len(), 8);
    Ok(())
}

#[test]
fn point_blank_guard_prevents_single_tick_oneshot_against_boss() -> TestResult {
    let raid_cfg = BossRaidConfig {
        title: String::from("Point Blank Guard Audit"),
        raid_seed: 99,
        boss_weapon_id: String::from("executioner_axe"),
        boss_base_overrides: FighterOverride {
            size_scale: Some(1.45),
            role_hp_mult: Some(3.25),
            ..FighterOverride::default()
        },
        raider_base_overrides: FighterOverride {
            initial_ult_gauge: Some(100.0),
            ..FighterOverride::default()
        },
        carry_over: RaidCarryOverMode::ResetPerWave,
        ultimates: true,
        ultimate_mode: UltimateMode::Signature,
        physics: PhysicsProfile::Bouncy,
        arena: ArenaPreset::ChamferedSquare,
        waves: vec![RaidWaveConfig {
            label: String::from("W1"),
            raider_weapon_ids: vec![
                String::from("titan_bow"),
                String::from("titan_bow"),
                String::from("arcane_wand"),
            ],
            arena_scale: Some(1.0),
            ..RaidWaveConfig::default()
        }],
        seed_hunt: SeedHuntParams::default(),
        seed_overrides: BTreeMap::new(),
    };

    let match_cfg = build_raid_wave_match(&raid_cfg, 0, 77_001, None, None)?;
    let mut world = SimulationWorld::try_new(&match_cfg)?;
    let mut prev_boss_hp = world
        .snapshot()
        .bodies
        .iter()
        .find(|b| b.id.starts_with("boss_"))
        .map_or(1180.0, |b| b.hp);
    let boss_max_hp = prev_boss_hp;

    for _ in 0..240 {
        let snap = world.step_tick();
        if let Some(boss) = snap.bodies.iter().find(|b| b.id.starts_with("boss_")) {
            let single_tick_drop = prev_boss_hp - boss.hp;
            assert!(
                single_tick_drop < boss_max_hp * 0.25,
                "single-tick boss HP drop {single_tick_drop:.1} exceeded 25% of max HP ({boss_max_hp:.1}) at tick {}",
                snap.tick
            );
            prev_boss_hp = boss.hp;
        }
        if snap.stats.is_finished {
            break;
        }
    }
    Ok(())
}

#[test]
fn duplicate_weapons_in_signature_raid_are_isolated_and_deterministic() -> TestResult {
    let raid_cfg = BossRaidConfig {
        title: String::from("Twin Katana Signature Test"),
        raid_seed: 2026,
        boss_weapon_id: String::from("executioner_axe"),
        boss_base_overrides: FighterOverride {
            size_scale: Some(1.45),
            role_hp_mult: Some(3.25),
            initial_ult_gauge: Some(100.0),
            ..FighterOverride::default()
        },
        raider_base_overrides: FighterOverride {
            initial_ult_gauge: Some(100.0),
            ..FighterOverride::default()
        },
        carry_over: RaidCarryOverMode::ResetPerWave,
        ultimates: true,
        ultimate_mode: UltimateMode::Signature,
        physics: PhysicsProfile::Bouncy,
        arena: ArenaPreset::ChamferedSquare,
        waves: vec![RaidWaveConfig {
            label: String::from("W1"),
            raider_weapon_ids: vec![String::from("demon_katana"), String::from("demon_katana")],
            arena_scale: Some(1.0),
            ..RaidWaveConfig::default()
        }],
        seed_hunt: SeedHuntParams::default(),
        seed_overrides: BTreeMap::new(),
    };

    let match_cfg = build_raid_wave_match(&raid_cfg, 0, 72_480, None, None)?;
    let mut world_a = SimulationWorld::try_new(&match_cfg)?;
    let mut world_b = SimulationWorld::try_new(&match_cfg)?;

    let mut katana_1_saw_sig = false;
    let mut katana_2_saw_sig = false;
    for _ in 0..300 {
        let sa = world_a.step_tick();
        let sb = world_b.step_tick();
        assert_eq!(sa.state_hash_sha256(), sb.state_hash_sha256());
        assert_eq!(sa.script_warnings.len(), 0);
        for eff in &sa.signature_effects {
            if eff.runner_id == "raider_1_demon_katana" && eff.kind == SignatureKind::IaidoFlashCut
            {
                katana_1_saw_sig = true;
            }
            if eff.runner_id == "raider_2_demon_katana" && eff.kind == SignatureKind::IaidoFlashCut
            {
                katana_2_saw_sig = true;
            }
        }
        if sa.stats.is_finished {
            break;
        }
    }

    assert!(
        katana_1_saw_sig && katana_2_saw_sig,
        "both duplicate demon_katana runners must execute independent Iaido Flash Cuts"
    );
    Ok(())
}
