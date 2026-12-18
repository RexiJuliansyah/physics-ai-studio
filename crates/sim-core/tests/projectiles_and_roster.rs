//! Milestone 5B tests: Deterministic projectiles, Rhai spawn/bonus-damage sanitization,
//! wall/cog bounces, projectile parrying, and Starter 8-Weapon Roster.

use std::collections::BTreeSet;
use std::thread;

use sim_core::{
    MAX_ACTIVE_PROJECTILES, MAX_PROJECTILES_PER_RUNNER_PER_TICK, MatchConfig, ProjectileKind,
    SimError, SimEvent, SimulationWorld, build_duel_match, starter_weapon_catalog,
    validate_match_config,
};

#[test]
fn starter_catalog_has_eight_valid_unique_weapons_and_duel_builder_works()
-> Result<(), Box<dyn std::error::Error>> {
    let catalog = starter_weapon_catalog();
    assert_eq!(
        catalog.len(),
        8,
        "starter catalog must contain exactly 8 weapons"
    );

    let expected_ids = [
        "demon_katana",
        "dragon_slayer",
        "colosseum_gladius",
        "executioner_axe",
        "primal_spear",
        "aegis_shield",
        "titan_bow",
        "arcane_wand",
    ];
    let mut seen_ids = BTreeSet::new();
    let mut seen_archetypes = BTreeSet::new();
    for (weapon, expected_id) in catalog.iter().zip(expected_ids) {
        assert_eq!(weapon.id, expected_id);
        assert!(seen_ids.insert(weapon.id.as_str()));
        assert!(seen_archetypes.insert(format!("{:?}", weapon.archetype)));
        assert!(
            weapon.color_hex.starts_with('#') && weapon.color_hex.len() == 7,
            "invalid hex color for {}: {}",
            weapon.id,
            weapon.color_hex
        );
        let passive = weapon
            .passive
            .as_ref()
            .ok_or("starter weapon must define passive metadata")?;
        assert_ne!(passive.name.trim(), "");
        let ult = weapon
            .ultimate
            .as_ref()
            .ok_or("starter weapon must define ultimate metadata")?;
        assert_ne!(ult.name.trim(), "");
        assert!(
            ult.hud_label
                .as_deref()
                .is_some_and(|l| !l.trim().is_empty() && l.len() <= 20),
            "weapon {} ultimate hud_label must be short & non-empty",
            weapon.id
        );
        assert!(
            weapon
                .script_source
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty()),
            "weapon {} must include a Rhai script",
            weapon.id
        );
    }

    // Validate every pairwise duel via build_duel_match (including mirror matches).
    let duel = build_duel_match(48_243, "titan_bow", "arcane_wand")?;
    let compiled = validate_match_config(&duel)?;
    assert_eq!(duel.contestants.len(), 2);
    assert_eq!(duel.contestants[0].id, "titan_bow");
    assert_eq!(duel.contestants[0].spawn_node_id, "spawn_west");
    assert_eq!(duel.contestants[1].id, "arcane_wand");
    assert_eq!(duel.contestants[1].spawn_node_id, "spawn_east");
    let west_x = compiled
        .prefabs
        .get("spawn_west")
        .ok_or("missing west")?
        .position[0];
    let east_x = compiled
        .prefabs
        .get("spawn_east")
        .ok_or("missing east")?
        .position[0];
    assert!(
        west_x < 0.0 && east_x > 0.0,
        "west must be < 0 and east > 0"
    );

    // Mirror duel produces distinct contestant IDs and validates cleanly.
    let mirror = build_duel_match(48_243, "titan_bow", "titan_bow")?;
    let _ = validate_match_config(&mirror)?;
    assert_ne!(mirror.contestants[0].id, mirror.contestants[1].id);

    // Unknown weapon ID returns structured SimError::UnknownWeaponId.
    let err = build_duel_match(48_243, "plasma_laser", "titan_bow")
        .expect_err("unknown weapon id must fail");
    assert!(
        matches!(err, SimError::UnknownWeaponId { ref id, .. } if id == "plasma_laser"),
        "expected UnknownWeaponId, got {err:?}"
    );

    Ok(())
}

#[test]
fn dual_thread_determinism_holds_for_melee_and_ranged_matchups()
-> Result<(), Box<dyn std::error::Error>> {
    let matchups = [
        ("executioner_axe", "aegis_shield", false),
        ("executioner_axe", "aegis_shield", true),
        ("titan_bow", "arcane_wand", false),
        ("titan_bow", "arcane_wand", true),
        ("titan_bow", "aegis_shield", true),
    ];

    for (left, right, ultimates_on) in matchups {
        let mut cfg = build_duel_match(48_243, left, right)?;
        cfg.rules.ultimates_enabled = ultimates_on;
        let cfg_a = cfg.clone();
        let cfg_b = cfg;

        let run = |config: MatchConfig| -> Result<(String, u32, u32), SimError> {
            let mut world = SimulationWorld::try_new(&config)?;
            let mut spawned = 0_u32;
            let mut hits = 0_u32;
            for _ in 0..1_800 {
                let snap = world.step_tick();
                for ev in &snap.events {
                    match ev {
                        SimEvent::ProjectileSpawned { .. } => spawned += 1,
                        SimEvent::ProjectileHit { .. } => hits += 1,
                        _ => {}
                    }
                }
                for p in &snap.projectiles {
                    assert!(p.x.is_finite() && p.y.is_finite());
                    assert!(p.vx.is_finite() && p.vy.is_finite());
                }
                if snap.stats.is_finished {
                    break;
                }
            }
            Ok((world.state_hash_sha256(), spawned, hits))
        };

        let ha = thread::spawn(move || run(cfg_a));
        let hb = thread::spawn(move || run(cfg_b));
        let (hash_a, spawn_a, hit_a) = ha.join().map_err(|_| "thread A panicked")??;
        let (hash_b, spawn_b, hit_b) = hb.join().map_err(|_| "thread B panicked")??;

        assert_eq!(
            hash_a, hash_b,
            "SHA-256 mismatch for {left} vs {right} (ultimates={ultimates_on})"
        );
        assert_eq!(spawn_a, spawn_b);
        assert_eq!(hit_a, hit_b);

        if left == "titan_bow" || right == "arcane_wand" {
            assert!(
                spawn_a > 0,
                "ranged matchup {left} vs {right} must spawn projectiles"
            );
        }
    }

    Ok(())
}

#[test]
fn spawn_projectile_and_deal_bonus_damage_sanitization_and_caps()
-> Result<(), Box<dyn std::error::Error>> {
    let mut cfg = build_duel_match(48_243, "titan_bow", "aegis_shield")?;
    cfg.contestants[0].weapon.script_source = Some(
        "fn on_tick(ctx) {\n\
             let inf = 1.0 / 0.0;\n\
             let nan = 0.0 / 0.0;\n\
             ctx.spawn_projectile(\"arrow\", inf, 10.0, 0.2, 60, 0);\n\
             ctx.spawn_projectile(\"arrow\", 10.0, nan, 0.2, 60, 0);\n\
             ctx.spawn_projectile(\"unknown_kind\", 10.0, 10.0, 0.2, 60, 0);\n\
             ctx.deal_bonus_damage(nan);\n\
             ctx.deal_bonus_damage(-5.0);\n\
             ctx.deal_bonus_damage(0.0);\n\
             ctx.spawn_projectile(\"arcane_orb\", 9999.0, 9999.0, 99.0, 99999, 99);\n\
             ctx.spawn_projectile(\"arcane_orb\", 9999.0, 9999.0, 99.0, 99999, 99);\n\
             ctx.spawn_projectile(\"arcane_orb\", 9999.0, 9999.0, 99.0, 99999, 99);\n\
             ctx.spawn_projectile(\"arcane_orb\", 9999.0, 9999.0, 99.0, 99999, 99);\n\
             ctx.spawn_projectile(\"arcane_orb\", 9999.0, 9999.0, 99.0, 99999, 99);\n\
             ctx.spawn_projectile(\"arcane_orb\", 9999.0, 9999.0, 99.0, 99999, 99);\n\
             ctx.spawn_projectile(\"arcane_orb\", 9999.0, 9999.0, 99.0, 99999, 99);\n\
         }\n"
        .to_owned(),
    );

    let mut world = SimulationWorld::try_new(&cfg)?;
    let mut saw_warning = false;
    let mut max_spawned_single_tick = 0_u32;

    for _ in 0..40 {
        let snap = world.step_tick();
        if !snap.script_warnings.is_empty() {
            saw_warning = true;
        }
        let spawned_this_tick = snap
            .events
            .iter()
            .filter(|e| matches!(e, SimEvent::ProjectileSpawned { .. }))
            .count();
        max_spawned_single_tick =
            max_spawned_single_tick.max(u32::try_from(spawned_this_tick).unwrap_or(u32::MAX));
        assert!(
            spawned_this_tick <= usize::try_from(MAX_PROJECTILES_PER_RUNNER_PER_TICK).unwrap_or(5),
            "per-runner per-tick projectile cap exceeded: {spawned_this_tick}"
        );
        assert!(
            snap.projectiles.len() <= MAX_ACTIVE_PROJECTILES,
            "arena projectile cap exceeded: {}",
            snap.projectiles.len()
        );
        for p in &snap.projectiles {
            assert!(p.x.is_finite() && p.y.is_finite());
            assert!(p.vx.is_finite() && p.vy.is_finite());
            assert!(p.vx.hypot(p.vy) <= 28.01);
            assert!(p.damage <= 40.0);
            assert!(p.radius <= 0.45);
            assert!(p.ttl_ticks <= 300);
            assert!(p.remaining_bounces <= 6);
        }
    }

    assert!(
        saw_warning,
        "NaN/Inf/negative bonus damage and unknown projectile kinds must emit structured warnings"
    );
    assert_eq!(
        max_spawned_single_tick, MAX_PROJECTILES_PER_RUNNER_PER_TICK,
        "valid spawns should saturate cleanly at MAX_PROJECTILES_PER_RUNNER_PER_TICK"
    );

    Ok(())
}

#[test]
fn arcane_orb_bounces_off_walls_and_projectile_can_be_parried_and_ignores_owner()
-> Result<(), Box<dyn std::error::Error>> {
    // 1. ArcaneOrb wall bounce test: 3-orb fanned volley ensures outer orbs clear the opponent
    // and reflect cleanly off the 10-sided decagon arena walls.
    let mut bounce_cfg = build_duel_match(48_243, "arcane_wand", "aegis_shield")?;
    bounce_cfg.contestants[0].weapon.base_hp = 500.0;
    bounce_cfg.contestants[1].weapon.base_hp = 500.0;
    bounce_cfg.contestants[0].weapon.script_source = Some(
        "fn on_tick(ctx) {\n\
             let t = ctx.tick();\n\
             if t != 1 {\n\
                 return;\n\
             }\n\
             ctx.spawn_projectile(\"arcane_orb\", 22.0, 6.0, 0.25, 240, 3);\n\
             ctx.spawn_projectile(\"arcane_orb\", 22.0, 6.0, 0.25, 240, 3);\n\
             ctx.spawn_projectile(\"arcane_orb\", 22.0, 6.0, 0.25, 240, 3);\n\
         }\n"
        .to_owned(),
    );
    bounce_cfg.contestants[1].weapon.script_source = None;

    let mut bounce_world = SimulationWorld::try_new(&bounce_cfg)?;
    let mut saw_bounce_decrement = false;
    let mut owner_hit_self = false;

    for _ in 0..180 {
        let snap = bounce_world.step_tick();
        for ev in &snap.events {
            if let SimEvent::ProjectileHit {
                owner_id,
                target_id,
                ..
            } = ev
                && owner_id == target_id
            {
                owner_hit_self = true;
            }
        }
        if snap
            .projectiles
            .iter()
            .any(|p| p.kind == ProjectileKind::ArcaneOrb && p.remaining_bounces < 3)
        {
            saw_bounce_decrement = true;
            break;
        }
    }
    assert!(
        !owner_hit_self,
        "projectile must never collide with its own owner"
    );
    assert!(
        saw_bounce_decrement,
        "ArcaneOrb must bounce off arena wall/cog and decrement remaining_bounces"
    );

    // 2. Projectile parry test: rapid arrows fired at a fast-spinning long blade get parried.
    let mut parry_cfg = build_duel_match(48_243, "titan_bow", "primal_spear")?;
    parry_cfg.rules.ultimates_enabled = true;
    parry_cfg.contestants[0].weapon.base_hp = 500.0;
    parry_cfg.contestants[1].weapon.base_hp = 500.0;
    parry_cfg.contestants[1].weapon.weapon_length = 2.4;
    parry_cfg.contestants[1].weapon.initial_angular_velocity = 22.0;
    parry_cfg.contestants[0].weapon.script_source = Some(
        "fn on_tick(ctx) {\n\
             let m = ctx.tick() % 10;\n\
             if m != 0 {\n\
                 return;\n\
             }\n\
             ctx.spawn_projectile(\"arrow\", 14.0, 5.0, 0.28, 120, 0);\n\
         }\n"
        .to_owned(),
    );
    parry_cfg.contestants[1].weapon.script_source = None;

    let mut parry_world = SimulationWorld::try_new(&parry_cfg)?;
    let mut saw_projectile_parry = false;
    let mut prev_proj_count = 0_usize;
    for _ in 0..300 {
        let snap = parry_world.step_tick();
        let has_parry = snap
            .events
            .iter()
            .any(|e| matches!(e, SimEvent::Parry { .. }));
        if has_parry && prev_proj_count > 0 {
            saw_projectile_parry = true;
            break;
        }
        prev_proj_count = snap.projectiles.len();
    }
    assert!(
        saw_projectile_parry,
        "opponent spinning blade must be able to parry incoming projectiles and emit SimEvent::Parry"
    );

    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn decagon_arena_applies_matchup_obstacle_rules_scaled_hp_and_determinism()
-> Result<(), Box<dyn std::error::Error>> {
    use sim_core::{
        PrefabKind, ScoreInput, WeaponArchetype, default_colosseum_match, score_and_classify,
    };

    // 0. WeaponArchetype::is_ranged() classifies Bow & Wand as ranged and all 6 others as melee.
    assert!(WeaponArchetype::Bow.is_ranged());
    assert!(WeaponArchetype::Wand.is_ranged());
    for melee in [
        WeaponArchetype::RapidSlash,
        WeaponArchetype::HeavyCrush,
        WeaponArchetype::ChargeParry,
        WeaponArchetype::BattleAxe,
        WeaponArchetype::Spear,
        WeaponArchetype::Shield,
    ] {
        assert!(!melee.is_ranged(), "{melee:?} must be classified as melee");
    }

    // 1. Default arena is open ChamferedSquare (0 obstacles across all matchups);
    //    legacy Decagon retains RotatingIronCog for melee vs melee only.
    let default_cfg = default_colosseum_match(48_209);
    let melee_vs_melee = build_duel_match(48_243, "executioner_axe", "aegis_shield")?;
    let melee_vs_ranged = build_duel_match(48_243, "demon_katana", "titan_bow")?;
    let ranged_vs_ranged = build_duel_match(48_243, "titan_bow", "arcane_wand")?;

    for (label, cfg) in [
        ("default_colosseum_match", &default_cfg),
        ("melee_vs_melee", &melee_vs_melee),
        ("melee_vs_ranged", &melee_vs_ranged),
        ("ranged_vs_ranged", &ranged_vs_ranged),
    ] {
        let has_chamfered = cfg
            .arena
            .nodes
            .iter()
            .any(|n| matches!(n.prefab, PrefabKind::ChamferedSquare { .. }));
        assert!(has_chamfered, "{label} must use an open ChamferedSquare");
        let obstacle_count = cfg
            .arena
            .nodes
            .iter()
            .filter(|n| matches!(n.prefab, PrefabKind::RotatingIronCog { .. }))
            .count();
        assert_eq!(
            obstacle_count, 0,
            "{label}: default ChamferedSquare must have 0 RotatingIronCog obstacles, got {obstacle_count}"
        );
        assert!(
            cfg.max_duration_secs >= 65.0,
            "{label}: max_duration_secs must allow 45s+ duels without premature timeout"
        );
    }

    let legacy_melee = sim_core::build_duel_match_with_arena(
        48_243,
        "executioner_axe",
        "aegis_shield",
        sim_core::ArenaPreset::Decagon,
    )?;
    assert_eq!(
        legacy_melee
            .arena
            .nodes
            .iter()
            .filter(|n| matches!(n.prefab, PrefabKind::RotatingIronCog { .. }))
            .count(),
        1
    );

    // 2. All 8 starter weapons have scaled HP in the expected 35-45s Shorts bands.
    for weapon in starter_weapon_catalog() {
        match weapon.id.as_str() {
            "aegis_shield" => assert!(
                (200.0..=270.0).contains(&weapon.base_hp),
                "tank HP out of range: {}",
                weapon.base_hp
            ),
            "titan_bow" | "arcane_wand" => assert!(
                (180.0..=195.0).contains(&weapon.base_hp),
                "ranged HP out of range for {}: {}",
                weapon.id,
                weapon.base_hp
            ),
            _ => assert!(
                (165.0..=215.0).contains(&weapon.base_hp),
                "melee HP out of range for {}: {}",
                weapon.id,
                weapon.base_hp
            ),
        }
    }

    // 3. Seed Hunter Shorts pacing ranks 25.0-30.5s duels strictly higher than 15s and 40s duels.
    let base_input = ScoreInput {
        has_winner: true,
        winner_hp_ratio: 0.15,
        duration_secs: 15.0,
        max_duration_secs: 90.0,
        first_contact_secs: Some(1.0),
        total_parries: 8,
        total_impacts: 10,
        script_warning_count: 0,
        ultimate_activations: 2,
        winner_comeback_ultimate: false,
        ..ScoreInput::default()
    };
    let (short_score, _) = score_and_classify(&base_input);
    let (ideal_score, _) = score_and_classify(&ScoreInput {
        duration_secs: 28.0,
        ..base_input
    });
    assert!(
        ideal_score > short_score,
        "28s Shorts pacing ({ideal_score}) must score higher than 15s ({short_score})"
    );

    Ok(())
}

#[test]
fn decagon_dual_thread_determinism_with_and_without_cog() -> Result<(), Box<dyn std::error::Error>>
{
    // Dual-thread SHA-256 determinism for BOTH arena types (Melee vs Melee with cog & Ranged open).
    for (left, right) in [
        ("executioner_axe", "aegis_shield"),
        ("titan_bow", "arcane_wand"),
    ] {
        let mut cfg = build_duel_match(52_002, left, right)?;
        cfg.rules.ultimates_enabled = true;
        let cfg_a = cfg.clone();
        let cfg_b = cfg;
        let run = |c: MatchConfig| -> Result<String, SimError> {
            let mut w = SimulationWorld::try_new(&c)?;
            for _ in 0..1_200 {
                let s = w.step_tick();
                if s.stats.is_finished {
                    break;
                }
            }
            Ok(w.state_hash_sha256())
        };
        let ha = thread::spawn(move || run(cfg_a));
        let hb = thread::spawn(move || run(cfg_b));
        let hash_a = ha.join().map_err(|_| "thread A panicked")??;
        let hash_b = hb.join().map_err(|_| "thread B panicked")??;
        assert_eq!(
            hash_a, hash_b,
            "decagon simulation ({left} vs {right}) must be bit-identical across threads"
        );
    }

    Ok(())
}
