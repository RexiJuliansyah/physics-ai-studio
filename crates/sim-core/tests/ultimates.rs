//! AC-5 tests for Milestone 5A: Passive & Toggleable Ultimate Skill System.

use std::thread;

use sim_core::{
    HuntConfig, MAX_WEAPON_SCALE, MatchConfig, MatchRules, PassiveSkillSpec, ScoreInput,
    ScriptDiagnostic, SimError, SimEvent, SimulationWorld, UltimateSkillSpec,
    default_colosseum_match, hunt_seeds, match_config_schema, score_and_classify,
    validate_match_config, weapon_config_schema,
};

/// Strict pre-M5 legacy JSON fixture omitting `rules`, `ultimate_override`, `passive`, and `ultimate`.
const LEGACY_COLOSSEUM_JSON: &str = r##"{
  "schema_version": 1,
  "seed": 48209,
  "max_duration_secs": 90.0,
  "arena": {
    "schema_version": 1,
    "id": "colosseum_basic",
    "theme": "ancient_colosseum",
    "width_meters": 24.0,
    "height_meters": 13.5,
    "gravity": [0.0, -4.5],
    "nodes": [
      {
        "id": "ring_main",
        "anchor_position": [0.0, 0.0],
        "rotation_deg": 0.0,
        "prefab": {
          "kind": "colosseum_ring",
          "outer_radius": 6.5,
          "wall_thickness": 0.5,
          "segments": 24
        }
      },
      {
        "id": "center_cog",
        "anchor_position": null,
        "rotation_deg": 0.0,
        "prefab": {
          "kind": "rotating_iron_cog",
          "radius": 1.4,
          "teeth": 8,
          "angular_speed": 2.2,
          "contact_damage": 6.0
        }
      },
      {
        "id": "spawn_west",
        "anchor_position": null,
        "rotation_deg": 0.0,
        "prefab": {
          "kind": "stone_spawn_pit",
          "radius": 1.1,
          "launch_speed": 8.5
        }
      },
      {
        "id": "spawn_east",
        "anchor_position": null,
        "rotation_deg": 180.0,
        "prefab": {
          "kind": "stone_spawn_pit",
          "radius": 1.1,
          "launch_speed": 8.5
        }
      }
    ],
    "connections": [
      { "from_node": "ring_main", "from_port": "center", "to_node": "center_cog", "to_port": "entry_port" },
      { "from_node": "ring_main", "from_port": "west_bay", "to_node": "spawn_west", "to_port": "entry_port" },
      { "from_node": "ring_main", "from_port": "east_bay", "to_node": "spawn_east", "to_port": "entry_port" }
    ]
  },
  "contestants": [
    {
      "id": "dragon_slayer",
      "spawn_node_id": "spawn_west",
      "weapon": {
        "schema_version": 1,
        "id": "dragon_greatsword",
        "display_name": "Dragon Slayer",
        "archetype": "heavy_crush",
        "base_hp": 120.0,
        "body_radius": 0.65,
        "body_mass": 4.8,
        "restitution": 0.65,
        "weapon_length": 1.8,
        "weapon_thickness": 0.28,
        "weapon_mass": 3.2,
        "base_damage": 14.0,
        "initial_angular_velocity": 5.5,
        "color_hex": "#9E3B2E",
        "script_path": null,
        "script_source": "fn on_weapon_impact(ctx) {\n    ctx.add_damage(2.5);\n    ctx.add_weapon_scale(0.04);\n    ctx.add_stacks(1);\n    ctx.add_hitstop(2);\n}\n\nfn on_parry(ctx) {\n    ctx.add_hitstop(1);\n}\n"
      }
    },
    {
      "id": "demon_katana",
      "spawn_node_id": "spawn_east",
      "weapon": {
        "schema_version": 1,
        "id": "demon_katana",
        "display_name": "Demon Katana",
        "archetype": "rapid_slash",
        "base_hp": 100.0,
        "body_radius": 0.55,
        "body_mass": 2.1,
        "restitution": 0.85,
        "weapon_length": 1.6,
        "weapon_thickness": 0.16,
        "weapon_mass": 1.3,
        "base_damage": 9.0,
        "initial_angular_velocity": -12.5,
        "color_hex": "#3D4F63",
        "script_path": null,
        "script_source": "fn on_weapon_impact(ctx) {\n    ctx.add_damage(1.0);\n    ctx.add_spin_speed(1.2);\n    ctx.self_damage(1.5);\n    ctx.add_stacks(1);\n}\n\nfn on_parry(ctx) {\n    ctx.add_spin_speed(0.5);\n}\n"
      }
    }
  ]
}"##;

#[test]
fn legacy_json_deserializes_with_ultimates_off_and_schema_includes_new_fields()
-> Result<(), Box<dyn std::error::Error>> {
    let legacy: MatchConfig = serde_json::from_str(LEGACY_COLOSSEUM_JSON)?;
    assert!(!legacy.rules.ultimates_enabled);
    for contestant in &legacy.contestants {
        assert_eq!(contestant.ultimate_override, None);
        assert!(!contestant.effective_ultimate_enabled(&legacy.rules));
        assert!(contestant.weapon.passive.is_none());
        assert!(contestant.weapon.ultimate.is_none());
    }
    let _ = validate_match_config(&legacy)?;

    // Truth table for effective_ultimate_enabled.
    let rules_off = MatchRules {
        ultimates_enabled: false,
        ..MatchRules::default()
    };
    let rules_on = MatchRules {
        ultimates_enabled: true,
        ..MatchRules::default()
    };
    let mut c = legacy.contestants[0].clone();
    c.ultimate_override = None;
    assert!(!c.effective_ultimate_enabled(&rules_off));
    assert!(c.effective_ultimate_enabled(&rules_on));
    c.ultimate_override = Some(true);
    assert!(c.effective_ultimate_enabled(&rules_off));
    assert!(c.effective_ultimate_enabled(&rules_on));
    c.ultimate_override = Some(false);
    assert!(!c.effective_ultimate_enabled(&rules_off));
    assert!(!c.effective_ultimate_enabled(&rules_on));

    // Starter match populates passive & ultimate metadata while keeping global ultimates OFF.
    let starter = default_colosseum_match(48_209);
    assert!(!starter.rules.ultimates_enabled);
    for contestant in &starter.contestants {
        let passive: &PassiveSkillSpec = contestant
            .weapon
            .passive
            .as_ref()
            .ok_or("starter weapon must define passive metadata")?;
        assert_ne!(passive.name, "");
        let ultimate: &UltimateSkillSpec = contestant
            .weapon
            .ultimate
            .as_ref()
            .ok_or("starter weapon must define ultimate spec")?;
        assert_ne!(ultimate.name, "");
        assert!(ultimate.duration_ticks >= 60);
    }

    let match_schema = serde_json::to_string(&match_config_schema())?;
    assert!(match_schema.contains("ultimates_enabled"));
    assert!(match_schema.contains("ultimate_override"));

    let weapon_schema = serde_json::to_string(&weapon_config_schema())?;
    assert!(weapon_schema.contains("UltimateSkillSpec"));
    assert!(weapon_schema.contains("PassiveSkillSpec"));

    Ok(())
}

#[test]
fn schema_validation_rejects_invalid_ultimate_spec() {
    // 1. duration_ticks == 0 rejected.
    let mut zero_dur = default_colosseum_match(48_209);
    if let Some(c) = zero_dur.contestants.first_mut() {
        c.weapon.ultimate = Some(UltimateSkillSpec {
            duration_ticks: 0,
            ..UltimateSkillSpec::default()
        });
    }
    assert!(matches!(
        validate_match_config(&zero_dur),
        Err(SimError::InvalidContestant { .. })
    ));

    // 2. duration_ticks > 3600 rejected.
    let mut huge_dur = default_colosseum_match(48_209);
    if let Some(c) = huge_dur.contestants.first_mut() {
        c.weapon.ultimate = Some(UltimateSkillSpec {
            duration_ticks: 3_601,
            ..UltimateSkillSpec::default()
        });
    }
    assert!(matches!(
        validate_match_config(&huge_dur),
        Err(SimError::InvalidContestant { .. })
    ));

    // 3. Negative gauge rate rejected.
    let mut neg_rate = default_colosseum_match(48_209);
    if let Some(c) = neg_rate.contestants.first_mut() {
        c.weapon.ultimate = Some(UltimateSkillSpec {
            gauge_per_parry: -1.0,
            ..UltimateSkillSpec::default()
        });
    }
    assert!(matches!(
        validate_match_config(&neg_rate),
        Err(SimError::InvalidContestant { .. })
    ));

    // 4. NaN gauge rate rejected.
    let mut nan_rate = default_colosseum_match(48_209);
    if let Some(c) = nan_rate.contestants.first_mut() {
        c.weapon.ultimate = Some(UltimateSkillSpec {
            gauge_per_damage_taken: f32::NAN,
            ..UltimateSkillSpec::default()
        });
    }
    assert!(matches!(
        validate_match_config(&nan_rate),
        Err(SimError::InvalidContestant { .. })
    ));
}

#[test]
fn legacy_json_without_ultimate_fields_matches_default_off_hash()
-> Result<(), Box<dyn std::error::Error>> {
    let legacy: MatchConfig = serde_json::from_str(LEGACY_COLOSSEUM_JSON)?;
    let mut annotated_off = legacy.clone();
    annotated_off.rules.ultimates_enabled = false;
    for contestant in &mut annotated_off.contestants {
        contestant.weapon.passive = Some(PassiveSkillSpec {
            name: "Legacy Passive".to_owned(),
            hud_tag: Some("DMG".to_owned()),
        });
        contestant.weapon.ultimate = Some(UltimateSkillSpec::default());
    }

    let mut world_legacy = SimulationWorld::try_new(&legacy)?;
    let mut world_starter = SimulationWorld::try_new(&annotated_off)?;

    for _ in 0..1_800 {
        let snap_l = world_legacy.step_tick();
        let snap_s = world_starter.step_tick();

        for ev in &snap_l.events {
            assert!(
                !matches!(
                    ev,
                    SimEvent::UltimateActivated { .. } | SimEvent::UltimateEnded { .. }
                ),
                "no ultimate events may fire when ultimates_enabled == false"
            );
        }
        for body in &snap_l.bodies {
            assert!(!body.ultimate_enabled);
            assert!((body.ultimate_gauge - 0.0).abs() <= f32::EPSILON);
            assert_eq!(body.ultimate_active_ticks, 0);
            assert_eq!(body.ultimate_duration_ticks, 0);
            assert_eq!(body.ultimate_activations, 0);
        }

        if snap_l.stats.is_finished && snap_s.stats.is_finished {
            break;
        }
    }

    assert_eq!(
        world_legacy.state_hash_sha256(),
        world_starter.state_hash_sha256(),
        "legacy JSON without ultimate fields must match default OFF match hash bit-for-bit"
    );
    Ok(())
}

#[test]
fn ultimates_on_is_deterministic_and_runs_full_activation_expiry_lifecycle()
-> Result<(), Box<dyn std::error::Error>> {
    let mut cfg = default_colosseum_match(48_243);
    cfg.rules.ultimates_enabled = true;

    let cfg_a = cfg.clone();
    let cfg_b = cfg;

    let run = |config: MatchConfig| -> Result<(String, u32, u32, bool), SimError> {
        let mut world = SimulationWorld::try_new(&config)?;
        let mut activated = 0_u32;
        let mut ended = 0_u32;
        let mut saw_draining_active = false;

        for _ in 0..3_600 {
            let snap = world.step_tick();
            for ev in &snap.events {
                match ev {
                    SimEvent::UltimateActivated { duration_ticks, .. } => {
                        assert!(*duration_ticks > 0);
                        activated += 1;
                    }
                    SimEvent::UltimateEnded { .. } => {
                        ended += 1;
                    }
                    _ => {}
                }
            }
            for body in &snap.bodies {
                assert!(body.ultimate_enabled);
                assert!(body.ultimate_duration_ticks > 0);
                assert!((0.0..=100.0).contains(&body.ultimate_gauge));
                if body.ultimate_active_ticks > 0
                    && body.ultimate_active_ticks < body.ultimate_duration_ticks
                {
                    saw_draining_active = true;
                }
            }
            if snap.stats.is_finished {
                break;
            }
        }
        Ok((
            world.state_hash_sha256(),
            activated,
            ended,
            saw_draining_active,
        ))
    };

    let h_a = thread::spawn(move || run(cfg_a));
    let h_b = thread::spawn(move || run(cfg_b));

    let (hash_a, act_a, end_a, drain_a) = h_a.join().map_err(|_| "thread A panicked")??;
    let (hash_b, act_b, end_b, drain_b) = h_b.join().map_err(|_| "thread B panicked")??;

    assert_eq!(
        hash_a, hash_b,
        "AC-5 dual-run SHA-256 must match bit-for-bit"
    );
    assert_eq!(act_a, act_b);
    assert_eq!(end_a, end_b);
    assert!(act_a >= 1, "expected at least one UltimateActivated event");
    assert!(end_a >= 1, "expected at least one UltimateEnded event");
    assert!(
        drain_a && drain_b,
        "expected active countdown ticks to drain"
    );
    Ok(())
}

#[test]
fn boss_mode_ultimate_override_enables_only_targeted_contestant()
-> Result<(), Box<dyn std::error::Error>> {
    // 1. Global OFF + Boss override Some(true) on dragon_slayer only.
    let mut boss_cfg = default_colosseum_match(48_243);
    boss_cfg.rules.ultimates_enabled = false;
    for c in &mut boss_cfg.contestants {
        if c.id == "dragon_slayer" {
            c.ultimate_override = Some(true);
        }
    }
    let mut world = SimulationWorld::try_new(&boss_cfg)?;
    let mut dragon_activated = 0_u32;
    let mut katana_activated = 0_u32;

    for _ in 0..3_600 {
        let snap = world.step_tick();
        for ev in &snap.events {
            if let SimEvent::UltimateActivated { runner_id, .. } = ev {
                if runner_id == "dragon_slayer" {
                    dragon_activated += 1;
                } else {
                    katana_activated += 1;
                }
            }
        }
        for body in &snap.bodies {
            if body.id == "dragon_slayer" {
                assert!(body.ultimate_enabled);
                assert!(body.ultimate_duration_ticks > 0);
            } else {
                assert!(!body.ultimate_enabled);
                assert_eq!(body.ultimate_duration_ticks, 0);
                assert!((body.ultimate_gauge - 0.0).abs() <= f32::EPSILON);
                assert_eq!(body.ultimate_activations, 0);
            }
        }
        if snap.stats.is_finished {
            break;
        }
    }
    assert!(
        dragon_activated >= 1,
        "boss dragon_slayer with ultimate_override=Some(true) must activate ultimate"
    );
    assert_eq!(
        katana_activated, 0,
        "challenger must never activate ultimate"
    );

    // 2. Reverse Boss Mode: Global ON + demon_katana override Some(false).
    let mut reverse_cfg = default_colosseum_match(48_243);
    reverse_cfg.rules.ultimates_enabled = true;
    for c in &mut reverse_cfg.contestants {
        if c.id == "demon_katana" {
            c.ultimate_override = Some(false);
        }
    }
    let rev_world = SimulationWorld::try_new(&reverse_cfg)?;
    let snap0 = rev_world.snapshot();
    for body in &snap0.bodies {
        if body.id == "demon_katana" {
            assert!(!body.ultimate_enabled);
        } else {
            assert!(body.ultimate_enabled);
        }
    }
    Ok(())
}

#[test]
fn ultimate_rhai_hooks_are_failsafe_on_infinite_loop_and_missing_hooks()
-> Result<(), Box<dyn std::error::Error>> {
    // (a) Infinite loop in on_ultimate + NaN move impulse -> aborts cleanly, stays deterministic.
    let mut bad_cfg = default_colosseum_match(48_243);
    bad_cfg.rules.ultimates_enabled = true;
    for c in &mut bad_cfg.contestants {
        if c.id == "dragon_slayer" {
            c.weapon.ultimate = Some(UltimateSkillSpec {
                gauge_per_parry: 60.0,
                gauge_per_impact: 60.0,
                gauge_per_damage_taken: 5.0,
                duration_ticks: 60,
                ..UltimateSkillSpec::default()
            });
            c.weapon.script_source = Some(
                "fn on_ultimate(ctx) { ctx.add_move_impulse(1.0 / 0.0); loop {} }\n\
                 fn on_ultimate_end(ctx) { ctx.add_damage(0.0 / 0.0); }\n"
                    .to_owned(),
            );
        }
    }

    let mut world_a = SimulationWorld::try_new(&bad_cfg)?;
    let mut world_b = SimulationWorld::try_new(&bad_cfg)?;
    let mut warnings: Vec<ScriptDiagnostic> = Vec::new();
    for _ in 0..1_200 {
        let sa = world_a.step_tick();
        let _ = world_b.step_tick();
        warnings.extend(sa.script_warnings);
        for body in &sa.bodies {
            assert!(body.position[0].is_finite() && body.position[1].is_finite());
            assert!(body.velocity[0].is_finite() && body.velocity[1].is_finite());
            assert!(body.ultimate_gauge.is_finite());
        }
        if sa.stats.is_finished {
            break;
        }
    }
    assert!(
        warnings.iter().any(|w| w.hook == "on_ultimate"),
        "expected structured ScriptDiagnostic for faulting on_ultimate hook"
    );
    assert_eq!(
        world_a.state_hash_sha256(),
        world_b.state_hash_sha256(),
        "faulted on_ultimate must remain 100% deterministic"
    );

    // (b) Legacy JSON (no ultimate spec, no on_ultimate/on_ultimate_end hooks) with ultimates ON.
    let mut legacy_on: MatchConfig = serde_json::from_str(LEGACY_COLOSSEUM_JSON)?;
    legacy_on.seed = 48_243;
    legacy_on.rules.ultimates_enabled = true;
    let mut legacy_world = SimulationWorld::try_new(&legacy_on)?;
    let mut legacy_activated = 0_u32;
    let mut legacy_ended = 0_u32;
    for _ in 0..2_400 {
        let snap = legacy_world.step_tick();
        assert!(
            snap.script_warnings.is_empty(),
            "missing optional ultimate hooks must skip cleanly with zero warnings"
        );
        for ev in &snap.events {
            match ev {
                SimEvent::UltimateActivated { .. } => legacy_activated += 1,
                SimEvent::UltimateEnded { .. } => legacy_ended += 1,
                _ => {}
            }
        }
        if snap.stats.is_finished {
            break;
        }
    }
    assert!(
        legacy_activated >= 1 && legacy_ended >= 1,
        "legacy JSON with --ultimates on must fall back cleanly to default gauge/duration"
    );

    Ok(())
}

#[test]
fn ultimate_end_rollback_prevents_clamp_drift_and_preserves_passive_progress()
-> Result<(), Box<dyn std::error::Error>> {
    // Configure dragon_slayer to reach scale 2.30 via on_tick before its fast ultimate triggers.
    // on_ultimate adds +0.35 (clamped to MAX_WEAPON_SCALE = 2.50 -> only +0.20 actually applied).
    // on_ultimate_end subtracts -0.35 -> clamp-drift protection caps rollback to -0.20, keeping >= 2.30!
    let mut cfg = default_colosseum_match(48_243);
    cfg.rules.ultimates_enabled = true;
    for c in &mut cfg.contestants {
        if c.id == "dragon_slayer" {
            c.weapon.base_hp = 500.0;
            c.weapon.ultimate = Some(UltimateSkillSpec {
                name: "Clamp Test".to_owned(),
                hud_label: Some("CLAMP".to_owned()),
                duration_ticks: 30,
                gauge_per_parry: 50.0,
                gauge_per_impact: 50.0,
                gauge_per_damage_taken: 0.0,
            });
            c.weapon.script_source = Some(
                "fn on_parry(ctx) {\n\
                     ctx.add_weapon_scale(0.65);\n\
                 }\n\
                 fn on_weapon_impact(ctx) {\n\
                     ctx.add_weapon_scale(0.65);\n\
                 }\n\
                 fn on_ultimate(ctx) {\n\
                     ctx.add_weapon_scale(0.35);\n\
                     ctx.add_damage(8.0);\n\
                     ctx.add_move_impulse(16.0);\n\
                 }\n\
                 fn on_ultimate_end(ctx) {\n\
                     ctx.add_weapon_scale(-0.35);\n\
                     ctx.add_damage(-8.0);\n\
                 }\n"
                .to_owned(),
            );
        } else {
            c.weapon.base_hp = 500.0;
        }
    }

    let mut world = SimulationWorld::try_new(&cfg)?;
    let mut saw_activated_at_cap = false;
    let mut saw_ended_without_drift = false;

    for _ in 0..1_200 {
        let snap = world.step_tick();
        let dragon = snap
            .bodies
            .iter()
            .find(|b| b.id == "dragon_slayer")
            .ok_or("missing dragon_slayer")?;

        for ev in &snap.events {
            match ev {
                SimEvent::UltimateActivated { runner_id, .. } if runner_id == "dragon_slayer" => {
                    assert!(
                        (dragon.weapon_scale - MAX_WEAPON_SCALE).abs() <= 1e-4,
                        "expected scale clamped to MAX_WEAPON_SCALE ({MAX_WEAPON_SCALE}), got {}",
                        dragon.weapon_scale
                    );
                    saw_activated_at_cap = true;
                }
                SimEvent::UltimateEnded { runner_id, .. } if runner_id == "dragon_slayer" => {
                    assert!(
                        dragon.weapon_scale >= 2.299,
                        "rollback must not erode permanent passive scale below 2.30, got {}",
                        dragon.weapon_scale
                    );
                    saw_ended_without_drift = true;
                }
                _ => {}
            }
        }
        if saw_ended_without_drift {
            break;
        }
    }

    assert!(
        saw_activated_at_cap,
        "expected dragon_slayer ultimate activation"
    );
    assert!(
        saw_ended_without_drift,
        "expected dragon_slayer ultimate expiry without drift"
    );
    Ok(())
}

#[test]
fn seed_hunter_tracks_ultimate_activations_and_bounds_comeback_clutch_score()
-> Result<(), Box<dyn std::error::Error>> {
    // 1. Unit check on score_and_classify: comeback ultimate adds bounded bonus within 0..=100.
    let base = ScoreInput {
        has_winner: true,
        winner_hp_ratio: 0.30,
        duration_secs: 24.0,
        max_duration_secs: 60.0,
        first_contact_secs: Some(1.0),
        total_parries: 6,
        total_impacts: 8,
        script_warning_count: 0,
        ultimate_activations: 0,
        winner_comeback_ultimate: false,
        ..ScoreInput::default()
    };
    let comeback = ScoreInput {
        ultimate_activations: 2,
        winner_comeback_ultimate: true,
        ..base
    };
    let (base_score, _) = score_and_classify(&base);
    let (comeback_score, _) = score_and_classify(&comeback);
    assert!(
        comeback_score > base_score,
        "comeback ultimate must boost clutch_score ({comeback_score} > {base_score})"
    );
    assert!((0.0..=100.0).contains(&comeback_score));

    // Maxed metrics + comeback bonus must still clamp strictly to <= 100.0.
    let (capped_score, _) = score_and_classify(&ScoreInput {
        has_winner: true,
        winner_hp_ratio: 0.01,
        duration_secs: 28.0,
        max_duration_secs: 60.0,
        first_contact_secs: Some(1.0),
        total_parries: 20,
        total_impacts: 20,
        script_warning_count: 0,
        ultimate_activations: 10,
        winner_comeback_ultimate: true,
        ..ScoreInput::default()
    });
    assert!(
        capped_score.is_finite() && (0.0..=100.0).contains(&capped_score),
        "clutch_score must stay bounded in 0..=100, got {capped_score}"
    );

    // 2. Parallel Seed Hunter batch with ultimates ON is deterministic and records activations.
    let mut cfg = default_colosseum_match(48_240);
    cfg.rules.ultimates_enabled = true;
    let hunt = HuntConfig {
        start_seed: 48_240,
        seed_count: 8,
        max_ticks: 2_400,
        top_k: 4,
        ..HuntConfig::default()
    };
    let report_a = hunt_seeds(&cfg, &hunt)?;
    let report_b = hunt_seeds(&cfg, &hunt)?;
    assert_eq!(
        report_a, report_b,
        "Seed Hunter with ultimates ON must be 100% deterministic"
    );

    let mut total_ults = 0_u32;
    for seed_rep in &report_a.reports {
        assert!(seed_rep.clutch_score.is_finite());
        assert!((0.0..=100.0).contains(&seed_rep.clutch_score));
        total_ults = total_ults.saturating_add(seed_rep.ultimate_activations);
    }
    assert!(
        total_ults > 0,
        "expected Seed Hunter batch with ultimates ON to record ultimate_activations > 0"
    );

    Ok(())
}
