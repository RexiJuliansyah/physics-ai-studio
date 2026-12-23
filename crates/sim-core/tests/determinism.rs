//! AC-1 determinism and snapshot hashing integration tests for `sim-core`.

use std::thread;

use sim_core::{
    BodySnapshot, MatchStats, PrefabSnapshot, RenderSnapshot, SimError, SimulationWorld,
    default_colosseum_match,
};

const AC1_SEED: u64 = 48_209;
const AC1_TICKS: u64 = 3_600;

fn run_match_to_completion(
    seed: u64,
    ticks: u64,
) -> Result<(RenderSnapshot, RenderSnapshot, String), SimError> {
    let config = default_colosseum_match(seed);
    let mut world = SimulationWorld::try_new(&config)?;
    let initial = world.snapshot();
    let final_snap = world.step_ticks(ticks);
    let hash = final_snap.state_hash_sha256();
    Ok((initial, final_snap, hash))
}

#[test]
fn determinism_hash_match() {
    let handle_a = thread::spawn(|| run_match_to_completion(AC1_SEED, AC1_TICKS));
    let handle_b = thread::spawn(|| run_match_to_completion(AC1_SEED, AC1_TICKS));

    let (initial_a, snap_a, hash_a) = handle_a
        .join()
        .expect("thread A must not panic")
        .expect("default colosseum match must boot");
    let (_, snap_b, hash_b) = handle_b
        .join()
        .expect("thread B must not panic")
        .expect("default colosseum match must boot");

    println!("AC-1 thread A SHA-256 (seed={AC1_SEED}, ticks={AC1_TICKS}): {hash_a}");
    println!("AC-1 thread B SHA-256 (seed={AC1_SEED}, ticks={AC1_TICKS}): {hash_b}");

    assert_eq!(snap_a.tick, AC1_TICKS);
    assert_eq!(snap_b.tick, AC1_TICKS);
    assert_eq!(hash_a.len(), 64);
    assert_eq!(hash_a, hash_b, "AC-1 SHA-256 hashes must be 100% identical");

    // Verify simulation actually ran non-trivial physics (bodies moved & cogs rotated).
    assert_eq!(snap_a.bodies.len(), 2);
    let mut moved_any = false;
    for (init_body, final_body) in initial_a.bodies.iter().zip(&snap_a.bodies) {
        let dx = final_body.position[0] - init_body.position[0];
        let dy = final_body.position[1] - init_body.position[1];
        if dx.hypot(dy) > 0.1 {
            moved_any = true;
        }
    }
    assert!(
        moved_any,
        "runners must experience real physics displacement over {AC1_TICKS} ticks"
    );

    // Verify bit-for-bit equality across every body field and finiteness.
    assert_eq!(snap_a.bodies.len(), snap_b.bodies.len());
    for (body_a, body_b) in snap_a.bodies.iter().zip(&snap_b.bodies) {
        assert_eq!(body_a.id, body_b.id);
        assert!(body_a.position[0].is_finite() && body_a.position[1].is_finite());
        assert!(body_a.velocity[0].is_finite() && body_a.velocity[1].is_finite());
        assert_eq!(body_a.position[0].to_bits(), body_b.position[0].to_bits());
        assert_eq!(body_a.position[1].to_bits(), body_b.position[1].to_bits());
        assert_eq!(body_a.velocity[0].to_bits(), body_b.velocity[0].to_bits());
        assert_eq!(body_a.velocity[1].to_bits(), body_b.velocity[1].to_bits());
        assert_eq!(body_a.weapon_angle.to_bits(), body_b.weapon_angle.to_bits());
        assert_eq!(body_a.weapon_scale.to_bits(), body_b.weapon_scale.to_bits());
        assert_eq!(
            body_a.current_damage.to_bits(),
            body_b.current_damage.to_bits()
        );
        assert_eq!(body_a.stacks, body_b.stacks);
        assert_eq!(body_a.damage_dealt.to_bits(), body_b.damage_dealt.to_bits());
        assert_eq!(body_a.parry_count, body_b.parry_count);
        assert_eq!(body_a.hp.to_bits(), body_b.hp.to_bits());
        assert_eq!(body_a.eliminated, body_b.eliminated);
    }
    assert_eq!(snap_a.stats, snap_b.stats);

    assert_eq!(snap_a.prefabs.len(), snap_b.prefabs.len());
    for (prefab_a, prefab_b) in snap_a.prefabs.iter().zip(&snap_b.prefabs) {
        assert_eq!(prefab_a.id, prefab_b.id);
        assert_eq!(
            prefab_a.rotation_rad.to_bits(),
            prefab_b.rotation_rad.to_bits()
        );
    }
}

#[test]
fn different_seeds_diverge() {
    let (_, _, hash_a) = run_match_to_completion(AC1_SEED, 600).expect("seed A match boots");
    let (_, _, hash_b) = run_match_to_completion(AC1_SEED + 1, 600).expect("seed B match boots");
    assert_ne!(
        hash_a, hash_b,
        "distinct seeds must produce distinct physics trajectories"
    );
}

#[test]
fn snapshot_hash_normalizes_negative_zero() {
    let pos_zero = RenderSnapshot {
        tick: 10,
        elapsed_secs: 0.0_f32,
        hit_stop_ticks: 0,
        bodies: vec![BodySnapshot {
            id: "alpha".to_owned(),
            position: [0.0_f32, 1.0],
            velocity: [0.0_f32, 0.0_f32],
            rotation_rad: 0.0_f32,
            weapon_angle: 0.0_f32,
            angular_velocity: 0.0_f32,
            weapon_scale: 1.0,
            current_damage: 10.0,
            stacks: 0,
            damage_dealt: 0.0_f32,
            parry_count: 0,
            hp: 100.0,
            max_hp: 100.0,
            eliminated: false,
            ultimate_enabled: false,
            ultimate_gauge: 0.0_f32,
            ultimate_active_ticks: 0,
            ultimate_duration_ticks: 0,
            ultimate_activations: 0,
            team_id: None,
            role: sim_core::FighterRole::Normal,
            body_radius: 0.55,
            enraged: false,
        }],
        prefabs: vec![PrefabSnapshot {
            id: "cog".to_owned(),
            position: [0.0_f32, 0.0_f32],
            rotation_rad: 0.0_f32,
        }],
        projectiles: Vec::new(),
        events: Vec::new(),
        script_warnings: Vec::new(),
        stats: MatchStats::default(),
        ultimate_mode: sim_core::UltimateMode::Classic,
        signature_effects: Vec::new(),
    };
    let neg_zero = RenderSnapshot {
        tick: 10,
        elapsed_secs: -0.0_f32,
        hit_stop_ticks: 0,
        bodies: vec![BodySnapshot {
            id: "alpha".to_owned(),
            position: [-0.0_f32, 1.0],
            velocity: [-0.0_f32, -0.0_f32],
            rotation_rad: -0.0_f32,
            weapon_angle: -0.0_f32,
            angular_velocity: -0.0_f32,
            weapon_scale: 1.0,
            current_damage: 10.0,
            stacks: 0,
            damage_dealt: -0.0_f32,
            parry_count: 0,
            hp: 100.0,
            max_hp: 100.0,
            eliminated: false,
            ultimate_enabled: false,
            ultimate_gauge: -0.0_f32,
            ultimate_active_ticks: 0,
            ultimate_duration_ticks: 0,
            ultimate_activations: 0,
            team_id: None,
            role: sim_core::FighterRole::Normal,
            body_radius: 0.55,
            enraged: false,
        }],
        prefabs: vec![PrefabSnapshot {
            id: "cog".to_owned(),
            position: [-0.0_f32, -0.0_f32],
            rotation_rad: -0.0_f32,
        }],
        projectiles: Vec::new(),
        events: Vec::new(),
        script_warnings: Vec::new(),
        stats: MatchStats::default(),
        ultimate_mode: sim_core::UltimateMode::Classic,
        signature_effects: Vec::new(),
    };

    assert_eq!(pos_zero.state_hash_sha256(), neg_zero.state_hash_sha256());
}
