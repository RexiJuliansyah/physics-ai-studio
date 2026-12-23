//! TDD integration tests for `ArenaPreset::ChamferedSquare` (open default arena).

use std::collections::BTreeMap;
use std::f32::consts::SQRT_2;
use std::thread;

use sim_core::{
    ArenaPreset, GrandFinalFormat, MatchConfig, PhysicsProfile, PrefabKind, PrefabNode,
    SeedHuntParams, SimError, SimEvent, SimulationWorld, TournamentConfig, arena_config_schema,
    boundary_inner_vertices, boundary_outer_vertices, build_duel_match,
    build_duel_match_with_arena, chamfered_square_inner_params, chamfered_square_vertices,
    default_colosseum_match, default_colosseum_match_with_arena, match_config_schema,
    tournament_config_schema, validate_and_compile_arena, validate_match_config,
};

/// Golden Season 2 `final_state_hash` for Match 17 (`demon_katana` vs `dragon_slayer`,
/// seed `48351`, ultimates ON, legacy `Decagon` + `Classic` physics).
const GOLDEN_M17_DECAGON_CLASSIC_HASH: &str =
    "936d642cffd2682dc684dcba374dd677572dfe21da742330249846e1963c8ce6";

fn cross_2d(o: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

#[test]
fn chamfered_square_geometry_is_convex_ccw_symmetric_and_uniform_wall() {
    let h = 6.0_f32;
    let c = 2.0_f32;
    let t = 0.5_f32;
    let verts = chamfered_square_vertices(h, c);
    let expected = [
        [h - c, -h],
        [h, -h + c],
        [h, h - c],
        [h - c, h],
        [-h + c, h],
        [-h, h - c],
        [-h, -h + c],
        [-h + c, -h],
    ];
    assert_eq!(verts.len(), 8);
    for (got, want) in verts.iter().zip(expected.iter()) {
        assert!(
            (got[0] - want[0]).abs() <= 1e-6,
            "got {got:?}, want {want:?}"
        );
        assert!(
            (got[1] - want[1]).abs() <= 1e-6,
            "got {got:?}, want {want:?}"
        );
    }

    // Strictly convex CCW winding (every cross product > 0).
    for i in 0..8 {
        let prev = verts[i];
        let curr = verts[(i + 1) % 8];
        let next = verts[(i + 2) % 8];
        assert!(
            cross_2d(prev, curr, next) > 0.0,
            "vertex {i} must turn strictly CCW: {prev:?} -> {curr:?} -> {next:?}"
        );
    }

    // 4-fold + 45-degree diagonal symmetry (|x| and |y| swap symmetry).
    for &[x, y] in &verts {
        for mirror in [[x, -y], [-x, y], [-x, -y], [y, x], [-y, x]] {
            assert!(
                verts
                    .iter()
                    .any(|&v| (v[0] - mirror[0]).abs() <= 1e-5 && (v[1] - mirror[1]).abs() <= 1e-5),
                "missing symmetric counterpart {mirror:?} for {x:?},{y:?}"
            );
        }
    }

    // Inner polygon offset must yield exact uniform wall thickness `t` across all 8 edges.
    let (inner_h, inner_c) = chamfered_square_inner_params(h, c, t);
    assert!((inner_h - 5.5).abs() <= 1e-5);
    let expected_inner_c = c - t * (2.0 - SQRT_2);
    assert!((inner_c - expected_inner_c).abs() <= 1e-5);

    let outer = chamfered_square_vertices(h, c);
    let inner = chamfered_square_vertices(inner_h, inner_c);
    for i in 0..8 {
        let oa = outer[i];
        let ob = outer[(i + 1) % 8];
        let dx = ob[0] - oa[0];
        let dy = ob[1] - oa[1];
        let len = dx.hypot(dy);
        let n_out = [dy / len, -dx / len];
        let d_out = oa[0] * n_out[0] + oa[1] * n_out[1];
        let d_in = inner[i][0] * n_out[0] + inner[i][1] * n_out[1];
        assert!(
            ((d_out - d_in) - t).abs() <= 1e-4,
            "edge {i} thickness mismatch: d_out={d_out}, d_in={d_in}, expected {t}"
        );
    }

    let prefab = PrefabKind::ChamferedSquare {
        half_extent: h,
        chamfer: c,
        wall_thickness: t,
    };
    let world_out = boundary_outer_vertices(&prefab, [0.0, 0.0], 0.0).expect("outer verts");
    let world_in = boundary_inner_vertices(&prefab, [0.0, 0.0], 0.0).expect("inner verts");
    assert_eq!(world_out.len(), 8);
    assert_eq!(world_in.len(), 8);
}

#[test]
#[allow(clippy::too_many_lines)]
fn chamfered_square_is_default_open_arena_and_asset_matches_schema()
-> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(ArenaPreset::default(), ArenaPreset::ChamferedSquare);
    assert_eq!(ArenaPreset::ChamferedSquare.as_str(), "chamfered");
    assert_eq!(ArenaPreset::Decagon.as_str(), "decagon");

    // Serde canonical names & alias.
    assert_eq!(
        serde_json::to_string(&ArenaPreset::ChamferedSquare)?,
        "\"chamfered\""
    );
    assert_eq!(
        serde_json::from_str::<ArenaPreset>("\"chamfered_square\"")?,
        ArenaPreset::ChamferedSquare
    );
    assert_eq!(
        serde_json::from_str::<ArenaPreset>("\"decagon\"")?,
        ArenaPreset::Decagon
    );

    // Default match and all duel matchups (including melee vs melee) use ChamferedSquare with 0 obstacles.
    let checks = [
        default_colosseum_match(48_209),
        build_duel_match(48_351, "demon_katana", "dragon_slayer")?,
        build_duel_match(48_351, "executioner_axe", "aegis_shield")?,
        build_duel_match(48_351, "demon_katana", "titan_bow")?,
        build_duel_match(48_351, "titan_bow", "arcane_wand")?,
    ];
    for cfg in &checks {
        assert_eq!(cfg.arena.id, "colosseum_chamfered");
        assert_eq!(cfg.arena.gravity, [0.0, -4.5]);
        assert_eq!(cfg.physics, PhysicsProfile::Bouncy);
        let compiled = validate_match_config(cfg)?;
        assert_eq!(compiled.prefabs.len(), 3);
        let sq = compiled
            .prefabs
            .values()
            .find(|p| matches!(p.prefab, PrefabKind::ChamferedSquare { .. }))
            .ok_or("default arena must contain ChamferedSquare")?;
        assert!(matches!(
            sq.prefab,
            PrefabKind::ChamferedSquare {
                half_extent,
                chamfer,
                wall_thickness,
            } if (half_extent - 6.0).abs() <= 1e-5
                && (chamfer - 2.0).abs() <= 1e-5
                && (wall_thickness - 0.5).abs() <= 1e-5
        ));
        let obstacles = compiled
            .prefabs
            .values()
            .filter(|p| matches!(p.prefab, PrefabKind::RotatingIronCog { .. }))
            .count();
        assert_eq!(
            obstacles, 0,
            "ChamferedSquare default must have 0 obstacles"
        );
        let west = compiled.prefabs.get("spawn_west").ok_or("spawn_west")?;
        let east = compiled.prefabs.get("spawn_east").ok_or("spawn_east")?;
        assert!((west.position[0] + east.position[0]).abs() <= 1e-5);
        assert!(west.position[0] < -2.5 && east.position[0] > 2.5);
    }

    // Legacy Decagon preset still includes RotatingIronCog on melee vs melee and matches Season 1 M17 hash.
    let decagon_default = default_colosseum_match_with_arena(48_209, ArenaPreset::Decagon);
    assert!(
        decagon_default
            .arena
            .nodes
            .iter()
            .any(|n| matches!(n.prefab, PrefabKind::ColosseumRing { segments: 10, .. }))
    );
    assert_eq!(
        decagon_default
            .arena
            .nodes
            .iter()
            .filter(|n| matches!(n.prefab, PrefabKind::RotatingIronCog { .. }))
            .count(),
        1
    );

    let mut m17 = build_duel_match_with_arena(
        48_351,
        "demon_katana",
        "dragon_slayer",
        ArenaPreset::Decagon,
    )?;
    m17.physics = PhysicsProfile::Classic;
    m17.rules.ultimates_enabled = true;
    let mut world = SimulationWorld::try_new(&m17)?;
    let mut snap = world.snapshot();
    for _ in 0..5_400 {
        snap = world.step_tick();
        if snap.stats.is_finished {
            break;
        }
    }
    assert_eq!(snap.state_hash_sha256(), GOLDEN_M17_DECAGON_CLASSIC_HASH);

    // On-disk `assets/arenas/colosseum_chamfered.json` parses, validates, and matches default_colosseum_match(48209)
    // in arena geometry, physics profile, rules, and contestant base specs (asset file stays untouched).
    let asset_raw = include_str!("../../../assets/arenas/colosseum_chamfered.json");
    let asset_cfg: MatchConfig = serde_json::from_str(asset_raw)?;
    let _ = validate_match_config(&asset_cfg)?;
    let default_cfg = default_colosseum_match(48_209);
    assert_eq!(asset_cfg.arena, default_cfg.arena);
    assert_eq!(asset_cfg.rules, default_cfg.rules);
    assert_eq!(asset_cfg.physics, default_cfg.physics);
    assert_eq!(asset_cfg.contestants.len(), default_cfg.contestants.len());
    for (a, d) in asset_cfg.contestants.iter().zip(&default_cfg.contestants) {
        assert_eq!(a.id, d.id);
        assert_eq!(a.spawn_node_id, d.spawn_node_id);
        assert_eq!(a.weapon.id, d.weapon.id);
        assert!((a.weapon.base_hp - d.weapon.base_hp).abs() <= 1e-4);
    }

    // Legacy `assets/arenas/colosseum_mvp.json` still loads untouched as Decagon + cog.
    let legacy_raw = include_str!("../../../assets/arenas/colosseum_mvp.json");
    let legacy_cfg: MatchConfig = serde_json::from_str(legacy_raw)?;
    assert_eq!(legacy_cfg.arena.id, "colosseum_basic");
    assert_eq!(legacy_cfg.arena.nodes.len(), 4);

    // JSON Schemas include chamfered_square and arena preset.
    assert!(serde_json::to_string(&arena_config_schema())?.contains("chamfered_square"));
    assert!(serde_json::to_string(&match_config_schema())?.contains("chamfered_square"));
    assert!(serde_json::to_string(&tournament_config_schema())?.contains("ArenaPreset"));

    Ok(())
}

#[test]
fn chamfered_square_validator_rejects_degenerate_params_and_wall_overlap() {
    let mut bad_chamfer = default_colosseum_match(1);
    bad_chamfer.arena.nodes[0].prefab = PrefabKind::ChamferedSquare {
        half_extent: 6.0,
        chamfer: 0.1, // inner chamfer becomes negative when wall_thickness = 0.5
        wall_thickness: 0.5,
    };
    assert!(matches!(
        validate_and_compile_arena(&bad_chamfer.arena),
        Err(SimError::InvalidDimensions { .. })
    ));

    let mut huge_chamfer = default_colosseum_match(1);
    huge_chamfer.arena.nodes[0].prefab = PrefabKind::ChamferedSquare {
        half_extent: 6.0,
        chamfer: 6.0,
        wall_thickness: 0.5,
    };
    assert!(matches!(
        validate_and_compile_arena(&huge_chamfer.arena),
        Err(SimError::InvalidDimensions { .. })
    ));

    // Diagonal 45-degree corner wall clipping check:
    // inner diagonal plane is x + y <= (2*5.5 - 1.7071) = 9.2929 -> (4.6, 4.6) is only ~0.065m from wall.
    let mut corner_clip = default_colosseum_match(1);
    corner_clip.arena.nodes.push(PrefabNode {
        id: "corner_cog".to_owned(),
        anchor_position: Some([4.6, 4.6]),
        rotation_deg: 0.0,
        prefab: PrefabKind::RotatingIronCog {
            radius: 0.8,
            teeth: 6,
            angular_speed: 1.0,
            contact_damage: 4.0,
        },
    });
    assert!(matches!(
        validate_and_compile_arena(&corner_clip.arena),
        Err(SimError::PrefabOverlap { .. })
    ));
}

#[test]
fn tournament_config_hash_depends_on_arena_preset() {
    let mut cfg = TournamentConfig {
        title: "Cup".to_owned(),
        tournament_seed: 202_601,
        ultimates: true,
        ultimate_mode: sim_core::UltimateMode::Classic,
        grand_final_format: GrandFinalFormat::Bo3,
        physics: PhysicsProfile::Bouncy,
        arena: ArenaPreset::ChamferedSquare,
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
        seed_hunt: SeedHuntParams::default(),
        seed_overrides: BTreeMap::new(),
    };
    let h_chamfered = cfg.canonical_hash_sha256();
    cfg.arena = ArenaPreset::Decagon;
    let h_decagon = cfg.canonical_hash_sha256();
    assert_ne!(
        h_chamfered, h_decagon,
        "TournamentConfig canonical hash must change when arena preset changes"
    );
}

#[test]
fn chamfered_bouncy_is_deterministic_across_threads() -> Result<(), Box<dyn std::error::Error>> {
    let run = || -> Result<(String, sim_core::RenderSnapshot), String> {
        let mut cfg =
            build_duel_match(48_351, "demon_katana", "dragon_slayer").map_err(|e| e.to_string())?;
        cfg.rules.ultimates_enabled = true;
        let mut world = SimulationWorld::try_new(&cfg).map_err(|e| e.to_string())?;
        let mut snap = world.snapshot();
        for _ in 0..3_600 {
            snap = world.step_tick();
            if snap.stats.is_finished {
                break;
            }
        }
        Ok((snap.state_hash_sha256(), snap))
    };

    let t1 = thread::spawn(run);
    let t2 = thread::spawn(run);
    let (h1, s1) = t1.join().map_err(|_| "thread 1 panicked")??;
    let (h2, s2) = t2.join().map_err(|_| "thread 2 panicked")??;
    assert_eq!(
        h1, h2,
        "chamfered+bouncy must be bit-identical across threads"
    );
    assert_eq!(s1, s2);
    assert_ne!(h1, GOLDEN_M17_DECAGON_CLASSIC_HASH);
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn chamfered_bouncy_stress_stays_inside_all_eight_half_planes_and_avoids_floor_pin()
-> Result<(), Box<dyn std::error::Error>> {
    let (inner_h, inner_c) = chamfered_square_inner_params(6.0, 2.0, 0.5);
    let inner_verts = chamfered_square_vertices(inner_h, inner_c);
    let planes: Vec<([f32; 2], f32)> = (0..8)
        .map(|i| {
            let a = inner_verts[i];
            let b = inner_verts[(i + 1) % 8];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let len = dx.hypot(dy);
            let n_out = [dy / len, -dx / len];
            let d = a[0] * n_out[0] + a[1] * n_out[1];
            (n_out, d)
        })
        .collect();

    // High-energy corner & floor shots + ranged projectile bounces.
    let cases = [
        (
            "demon_katana",
            "dragon_slayer",
            48_351_u64,
            Some((-45.0_f32, -135.0_f32, 18.0_f32)),
        ),
        (
            "demon_katana",
            "dragon_slayer",
            48_209_u64,
            Some((45.0_f32, 135.0_f32, 18.0_f32)),
        ),
        (
            "executioner_axe",
            "aegis_shield",
            51_251_u64,
            Some((-5.0_f32, -175.0_f32, 14.0_f32)),
        ),
        ("titan_bow", "arcane_wand", 48_265_u64, None),
    ];

    for (left, right, seed, launch_override) in cases {
        let mut cfg = build_duel_match(seed, left, right)?;
        cfg.rules.ultimates_enabled = true;
        if let Some((w_deg, e_deg, speed)) = launch_override {
            for node in &mut cfg.arena.nodes {
                if let PrefabKind::StoneSpawnPit { launch_speed, .. } = &mut node.prefab {
                    *launch_speed = speed;
                    node.rotation_deg = if node.id == "spawn_west" {
                        w_deg
                    } else {
                        e_deg
                    };
                }
            }
        }
        let radii: BTreeMap<String, f32> = cfg
            .contestants
            .iter()
            .map(|c| (c.id.clone(), c.weapon.body_radius))
            .collect();

        let mut world = SimulationWorld::try_new(&cfg)?;
        let mut wall_bounces = 0_u32;
        for _ in 0..3_600 {
            let snap = world.step_tick();
            for ev in &snap.events {
                if matches!(ev, SimEvent::WallBounce { .. }) {
                    wall_bounces = wall_bounces.saturating_add(1);
                }
            }
            for body in &snap.bodies {
                if body.eliminated {
                    continue;
                }
                assert!(
                    body.position[0].is_finite()
                        && body.position[1].is_finite()
                        && body.velocity[0].is_finite()
                        && body.velocity[1].is_finite(),
                    "non-finite body state for {} on {left} vs {right} seed {seed}",
                    body.id
                );
                let spd = body.velocity[0].hypot(body.velocity[1]);
                assert!(
                    spd <= 13.52,
                    "speed {spd} exceeded 13.5 m/s cap for {} on seed {seed}",
                    body.id
                );
                let r = radii.get(&body.id).copied().unwrap_or(0.5);
                for (plane_idx, &(n_out, d)) in planes.iter().enumerate() {
                    let proj = body.position[0] * n_out[0] + body.position[1] * n_out[1];
                    assert!(
                        proj <= d - r + 0.08,
                        "runner {} escaped plane {plane_idx} (proj={proj:.3}, max={:.3}) at tick {} ({left} vs {right} seed {seed})",
                        body.id,
                        d - r,
                        snap.tick
                    );
                }
            }
            if snap.stats.is_finished {
                break;
            }
        }
        assert!(
            wall_bounces >= 2,
            "expected active wall bounces on {left} vs {right} seed {seed}, got {wall_bounces}"
        );
    }

    // Specific flat bottom floor anti-gliding check.
    let mut flat = build_duel_match(19, "titan_bow", "arcane_wand")?;
    flat.rules.ultimates_enabled = false;
    for node in &mut flat.arena.nodes {
        if let PrefabKind::StoneSpawnPit { launch_speed, .. } = &mut node.prefab {
            *launch_speed = 9.0;
            node.rotation_deg = if node.id == "spawn_west" {
                -75.0
            } else {
                -105.0
            };
        }
    }
    let mut world = SimulationWorld::try_new(&flat)?;
    let mut max_y = f32::NEG_INFINITY;
    let mut low_ticks = 0_u32;
    for tick in 1..=360 {
        let snap = world.step_tick();
        if tick > 90 {
            let mut both_low = true;
            for body in &snap.bodies {
                if !body.eliminated {
                    max_y = max_y.max(body.position[1]);
                    if body.position[1] > -4.2 {
                        both_low = false;
                    }
                }
            }
            if both_low {
                low_ticks += 1;
            }
        }
    }
    assert!(
        max_y > -1.0,
        "runners must rebound high off flat bottom floor (max_y={max_y:.2})"
    );
    assert!(
        low_ticks < 60,
        "runners must not glide continuously along bottom floor (low_ticks={low_ticks})"
    );

    Ok(())
}
