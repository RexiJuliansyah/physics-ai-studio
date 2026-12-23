//! Modular prefab port-snapping and overlap validation tests for `sim-core`.

use sim_core::{
    ArenaPreset, PortConnection, PrefabKind, PrefabNode, SimError, default_colosseum_match,
    default_colosseum_match_with_arena, validate_and_compile_arena, validate_match_config,
};

#[test]
fn prefab_port_snapping_resolves_deterministic_coordinates() {
    let config = default_colosseum_match(48_209);
    let compiled = validate_and_compile_arena(&config.arena).expect("default arena must be valid");

    let keys: Vec<&str> = compiled.prefabs.keys().map(String::as_str).collect();
    assert_eq!(keys, vec!["ring_main", "spawn_east", "spawn_west"]);

    let ring = compiled
        .prefabs
        .get("ring_main")
        .expect("ring_main resolved");
    assert!(
        matches!(ring.prefab, PrefabKind::ChamferedSquare { .. }),
        "default colosseum must be an open ChamferedSquare, got {:?}",
        ring.prefab
    );

    // Legacy Decagon preset still snaps center_cog + 10-sided ring + spawns.
    let legacy = default_colosseum_match_with_arena(48_209, ArenaPreset::Decagon);
    let legacy_compiled =
        validate_and_compile_arena(&legacy.arena).expect("decagon arena must be valid");
    let legacy_keys: Vec<&str> = legacy_compiled.prefabs.keys().map(String::as_str).collect();
    assert_eq!(
        legacy_keys,
        vec!["center_cog", "ring_main", "spawn_east", "spawn_west"]
    );
    let legacy_ring = legacy_compiled
        .prefabs
        .get("ring_main")
        .expect("legacy ring_main");
    assert!(
        matches!(
            legacy_ring.prefab,
            PrefabKind::ColosseumRing { segments: 10, .. }
        ),
        "decagon preset must be a 10-sided decagon, got {:?}",
        legacy_ring.prefab
    );
    let cog = legacy_compiled
        .prefabs
        .get("center_cog")
        .expect("center_cog resolved");
    assert!((cog.position[0] - 0.0).abs() <= 1e-5);
    assert!((cog.position[1] - 0.0).abs() <= 1e-5);

    let west = compiled
        .prefabs
        .get("spawn_west")
        .expect("spawn_west resolved");
    let east = compiled
        .prefabs
        .get("spawn_east")
        .expect("spawn_east resolved");
    assert!(west.position[0] < -2.0);
    assert!(east.position[0] > 2.0);
    assert!((west.position[0] + east.position[0]).abs() <= 1e-5);
}

#[test]
fn prefab_validator_rejects_overlapping_prefabs() {
    let mut config = default_colosseum_match(48_209);
    config.arena.nodes.push(PrefabNode {
        id: "cog_a".to_owned(),
        anchor_position: Some([0.0, 0.0]),
        rotation_deg: 0.0,
        prefab: PrefabKind::RotatingIronCog {
            radius: 1.4,
            teeth: 6,
            angular_speed: 1.5,
            contact_damage: 4.0,
        },
    });
    config.arena.nodes.push(PrefabNode {
        id: "rogue_cog".to_owned(),
        anchor_position: Some([0.8, 0.0]),
        rotation_deg: 0.0,
        prefab: PrefabKind::RotatingIronCog {
            radius: 1.4,
            teeth: 6,
            angular_speed: 1.5,
            contact_damage: 4.0,
        },
    });

    let err =
        validate_and_compile_arena(&config.arena).expect_err("overlapping cogs must be rejected");
    assert!(
        matches!(err, SimError::PrefabOverlap { .. }),
        "expected PrefabOverlap, got {err:?}"
    );
}

#[test]
fn prefab_validator_rejects_ring_wall_intersection() {
    let mut config = default_colosseum_match(48_209);
    // Ring inner radius is 6.5 - 0.5 = 6.0; placing a radius-1.0 cog at x = 5.5 intersects the wall.
    config.arena.nodes.push(PrefabNode {
        id: "wall_clipping_cog".to_owned(),
        anchor_position: Some([5.5, 0.0]),
        rotation_deg: 0.0,
        prefab: PrefabKind::RotatingIronCog {
            radius: 1.0,
            teeth: 6,
            angular_speed: 1.0,
            contact_damage: 5.0,
        },
    });

    let err = validate_and_compile_arena(&config.arena)
        .expect_err("prefab intersecting ColosseumRing wall must be rejected");
    assert!(
        matches!(err, SimError::PrefabOverlap { .. }),
        "expected PrefabOverlap for ring wall intersection, got {err:?}"
    );
}

#[test]
fn prefab_validator_rejects_cycles_and_invalid_ports() {
    // Unknown port
    let mut bad_port = default_colosseum_match(48_209);
    if let Some(conn) = bad_port.arena.connections.first_mut() {
        conn.from_port = "nonexistent_port".to_owned();
    }
    assert!(matches!(
        validate_and_compile_arena(&bad_port.arena),
        Err(SimError::UnknownPort { .. })
    ));

    // Port type mismatch (Exit -> Exit)
    let mut mismatch = default_colosseum_match(48_209);
    if let Some(conn) = mismatch.arena.connections.first_mut() {
        conn.to_port = "exit_port".to_owned();
    }
    assert!(matches!(
        validate_and_compile_arena(&mismatch.arena),
        Err(SimError::PortTypeMismatch { .. })
    ));

    // Cyclic graph
    let mut cyclic = default_colosseum_match(48_209);
    cyclic.arena.nodes.clear();
    cyclic.arena.nodes.push(PrefabNode {
        id: "a".to_owned(),
        anchor_position: None,
        rotation_deg: 0.0,
        prefab: PrefabKind::StoneSpawnPit {
            radius: 1.0,
            launch_speed: 5.0,
        },
    });
    cyclic.arena.nodes.push(PrefabNode {
        id: "b".to_owned(),
        anchor_position: None,
        rotation_deg: 0.0,
        prefab: PrefabKind::StoneSpawnPit {
            radius: 1.0,
            launch_speed: 5.0,
        },
    });
    cyclic.arena.connections = vec![
        PortConnection {
            from_node: "a".to_owned(),
            from_port: "exit_port".to_owned(),
            to_node: "b".to_owned(),
            to_port: "entry_port".to_owned(),
        },
        PortConnection {
            from_node: "b".to_owned(),
            from_port: "exit_port".to_owned(),
            to_node: "a".to_owned(),
            to_port: "entry_port".to_owned(),
        },
    ];
    assert!(matches!(
        validate_and_compile_arena(&cyclic.arena),
        Err(SimError::CyclicGraph { .. })
    ));

    // Duplicate node id
    let mut dup = default_colosseum_match(48_209);
    dup.arena.nodes.push(PrefabNode {
        id: "spawn_west".to_owned(),
        anchor_position: Some([0.0, 3.5]),
        rotation_deg: 0.0,
        prefab: PrefabKind::StoneSpawnPit {
            radius: 0.8,
            launch_speed: 4.0,
        },
    });
    assert!(matches!(
        validate_and_compile_arena(&dup.arena),
        Err(SimError::DuplicateNodeId { .. })
    ));

    // Out of bounds
    let mut oob = default_colosseum_match(48_209);
    oob.arena.width_meters = 8.0;
    assert!(matches!(
        validate_and_compile_arena(&oob.arena),
        Err(SimError::OutOfArenaBounds { .. })
    ));

    // Missing spawn pit
    let mut no_spawn = default_colosseum_match(48_209);
    no_spawn
        .arena
        .nodes
        .retain(|n| !matches!(n.prefab, PrefabKind::StoneSpawnPit { .. }));
    no_spawn
        .arena
        .connections
        .retain(|c| c.to_node == "center_cog");
    assert!(matches!(
        validate_and_compile_arena(&no_spawn.arena),
        Err(SimError::MissingSpawnPit)
    ));
}

#[test]
fn prefab_validator_rejects_non_finite_and_invalid_contestants() {
    let mut nan_arena = default_colosseum_match(48_209);
    nan_arena.arena.gravity = [f32::NAN, 0.0];
    assert!(matches!(
        validate_and_compile_arena(&nan_arena.arena),
        Err(SimError::NonFiniteValue { .. })
    ));

    let mut oversized = default_colosseum_match(48_209);
    if let Some(first) = oversized.contestants.first_mut() {
        first.weapon.body_radius = 2.0; // larger than spawn_west radius (1.1)
    }
    assert!(matches!(
        validate_match_config(&oversized),
        Err(SimError::InvalidContestant { .. })
    ));

    let mut bad_mass = default_colosseum_match(48_209);
    if let Some(first) = bad_mass.contestants.first_mut() {
        first.weapon.body_mass = 0.0;
    }
    assert!(matches!(
        validate_match_config(&bad_mass),
        Err(SimError::InvalidContestant { .. })
    ));

    let mut wrong_spawn = default_colosseum_match(48_209);
    if let Some(first) = wrong_spawn.contestants.first_mut() {
        first.spawn_node_id = "ring_main".to_owned();
    }
    assert!(matches!(
        validate_match_config(&wrong_spawn),
        Err(SimError::InvalidContestant { .. })
    ));
}

#[test]
fn hardening_spawn_outside_closed_ring() {
    let mut cfg = default_colosseum_match_with_arena(1, ArenaPreset::Decagon);
    cfg.arena.connections.retain(|c| c.to_node != "spawn_east");
    for n in &mut cfg.arena.nodes {
        if n.id == "spawn_east" {
            n.anchor_position = Some([9.0, 0.0]);
        }
    }
    let err = validate_match_config(&cfg).expect_err("outside spawn must be unreachable");
    assert!(
        matches!(
            &err,
            SimError::UnreachableSpawn { spawn, barrier }
                if spawn == "spawn_east" && barrier == "ring_main"
        ),
        "expected UnreachableSpawn for outside spawn_east, got: {err:?}"
    );
}

#[test]
fn hardening_spawn_overlapping_ring_wall_reports_prefab_overlap() {
    let mut cfg = default_colosseum_match_with_arena(1, ArenaPreset::Decagon);
    cfg.arena.connections.retain(|c| c.to_node != "spawn_east");
    for n in &mut cfg.arena.nodes {
        if n.id == "spawn_east" {
            // Ring inner_radius = 6.0, outer_radius = 6.5, pit radius = 1.1:
            // center at x = 6.2 intersects the stone ring wall instead of lying outside it.
            n.anchor_position = Some([6.2, 0.0]);
        }
    }
    let err = validate_match_config(&cfg).expect_err("wall-overlapping spawn must be rejected");
    assert!(
        matches!(
            &err,
            SimError::PrefabOverlap {
                first_id,
                second_id,
                ..
            } if (first_id == "ring_main" && second_id == "spawn_east")
                || (first_id == "spawn_east" && second_id == "ring_main")
        ),
        "expected PrefabOverlap when spawn pit intersects ring wall, got: {err:?}"
    );
}

#[test]
fn hardening_cog_partition_between_spawn_pits() {
    let mut cfg = default_colosseum_match(1);
    // Five tangent cogs span the eleven-meter playable height.
    for i in -2_i16..=2 {
        cfg.arena.nodes.push(PrefabNode {
            id: format!("divider_{i}"),
            rotation_deg: 0.0,
            anchor_position: Some([0.0, f32::from(i) * 2.2]),
            prefab: PrefabKind::RotatingIronCog {
                radius: 1.1,
                teeth: 8,
                angular_speed: 1.0,
                contact_damage: 1.0,
            },
        });
    }
    let err = validate_match_config(&cfg).expect_err("wall of cogs disconnects spawn pits");
    assert!(err.to_string().contains("unreachable"), "{err}");
    assert!(
        validate_and_compile_arena(&cfg.arena).is_err(),
        "arena-only validation must detect a closed partition"
    );
    cfg.arena.nodes.retain(|n| n.id != "divider_0");
    validate_match_config(&cfg).expect("opening in the partition reconnects both sides");
}

#[test]
fn spawn_with_clearance_inside_a_decagon_corner_is_reachable() {
    let mut cfg = default_colosseum_match_with_arena(1, ArenaPreset::Decagon);
    cfg.arena.connections.retain(|c| c.to_node != "spawn_east");
    for node in &mut cfg.arena.nodes {
        match &mut node.prefab {
            PrefabKind::ColosseumRing { wall_thickness, .. } => *wall_thickness = 0.1,
            PrefabKind::StoneSpawnPit { radius, .. } if node.id == "spawn_east" => {
                // The disk is outside the incircle but inside both adjacent wall planes.
                node.anchor_position = Some([6.3, 2.0]);
                *radius = 0.06;
            }
            _ => {}
        }
    }
    validate_and_compile_arena(&cfg.arena).expect("valid decagon corner spawn");
}
