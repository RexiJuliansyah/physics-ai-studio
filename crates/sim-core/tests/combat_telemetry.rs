//! Combat telemetry, weapon scaling, parry/impact/KO, and hit-stop/post-finish tests.

use sim_core::{SimEvent, SimulationWorld, default_colosseum_match};

const DUEL_SEED: u64 = 48_209;
const MAX_DUEL_TICKS: u64 = 5_400;

#[test]
fn combat_duel_emits_parry_impact_scaling_and_ko() {
    let config = default_colosseum_match(DUEL_SEED);
    let mut world = SimulationWorld::try_new(&config).expect("starter duel boots");
    let initial = world.snapshot();

    let mut parry_events = 0_u32;
    let mut impact_events = 0_u32;
    let mut eliminated_events = 0_u32;
    let mut wall_bounce_events = 0_u32;
    let mut hazard_events = 0_u32;
    let mut finished_tick = None;

    for _ in 0..MAX_DUEL_TICKS {
        let snap = world.step_tick();
        for event in &snap.events {
            match event {
                SimEvent::Parry {
                    first_id,
                    second_id,
                    ..
                } => {
                    assert!(
                        first_id < second_id,
                        "Parry event IDs must be canonically ordered"
                    );
                    parry_events += 1;
                }
                SimEvent::Impact {
                    attacker_id,
                    defender_id,
                    damage,
                    ..
                } => {
                    assert_ne!(attacker_id, defender_id, "runner cannot impact itself");
                    assert!(*damage > 0.0 && damage.is_finite());
                    impact_events += 1;
                }
                SimEvent::WallBounce { .. } => wall_bounce_events += 1,
                SimEvent::HazardHit { .. } => hazard_events += 1,
                SimEvent::Eliminated { .. } => eliminated_events += 1,
                SimEvent::UltimateActivated { .. }
                | SimEvent::UltimateEnded { .. }
                | SimEvent::ProjectileSpawned { .. }
                | SimEvent::ProjectileHit { .. }
                | SimEvent::Healed { .. }
                | SimEvent::WallSlam { .. }
                | SimEvent::Enraged { .. } => {}
            }
        }
        if snap.stats.is_finished {
            finished_tick = Some(snap.tick);
            break;
        }
    }

    let final_snap = world.snapshot();
    println!(
        "Combat telemetry (seed={DUEL_SEED}): finished_tick={finished_tick:?}, parries={parry_events}, impacts={impact_events}, wall_bounces={wall_bounce_events}, hazards={hazard_events}, eliminations={eliminated_events}, winner={:?}",
        final_snap.stats.winner_id
    );

    assert!(
        parry_events > 0,
        "duel must produce at least one Parry event"
    );
    assert!(
        impact_events > 0,
        "duel must produce at least one Impact event"
    );
    assert!(
        eliminated_events > 0,
        "duel must produce an Eliminated event"
    );
    assert!(
        final_snap.stats.is_finished,
        "duel must reach KO / finished state within {MAX_DUEL_TICKS} ticks"
    );
    assert_eq!(final_snap.stats.total_parries, parry_events);
    assert_eq!(final_snap.stats.total_impacts, impact_events);

    // Verify real HP drop and Rhai scaling occurred on at least one contestant.
    let hp_changed = initial
        .bodies
        .iter()
        .zip(&final_snap.bodies)
        .any(|(before, after)| after.hp < before.hp);
    assert!(
        hp_changed,
        "at least one contestant must lose HP during duel"
    );

    let rhai_scaled = final_snap
        .bodies
        .iter()
        .any(|body| body.stacks > 0 || body.weapon_scale > 1.0);
    assert!(
        rhai_scaled,
        "Rhai scaling hooks must mutate stacks or weapon_scale during duel"
    );
}

#[test]
fn hit_stop_pauses_physics_and_post_finish_ticks_are_deterministic() {
    let config = default_colosseum_match(DUEL_SEED);
    let mut world = SimulationWorld::try_new(&config).expect("starter duel boots");

    let mut observed_hitstop_freeze = false;
    let mut prev_positions: Vec<[f32; 2]> =
        world.snapshot().bodies.iter().map(|b| b.position).collect();
    let mut prev_hitstop = 0_u32;

    for _ in 0..MAX_DUEL_TICKS {
        let snap = world.step_tick();
        if prev_hitstop > 0 && !snap.stats.is_finished {
            let cur_positions: Vec<[f32; 2]> = snap.bodies.iter().map(|b| b.position).collect();
            assert_eq!(
                prev_positions, cur_positions,
                "physics positions must stay paused during hit-stop ticks"
            );
            assert_eq!(
                snap.hit_stop_ticks,
                prev_hitstop - 1,
                "hit_stop_ticks must decrement by 1 per tick"
            );
            observed_hitstop_freeze = true;
        }
        prev_positions = snap.bodies.iter().map(|b| b.position).collect();
        prev_hitstop = snap.hit_stop_ticks;

        if snap.stats.is_finished {
            let finished_bodies = snap.bodies.clone();
            // Step 30 more ticks after match completion: must remain frozen, safe, and event-free.
            for _ in 0..30 {
                let post = world.step_tick();
                assert!(post.stats.is_finished);
                assert_eq!(post.events.len(), 0);
                assert_eq!(post.bodies, finished_bodies);
            }
            break;
        }
    }

    assert!(
        observed_hitstop_freeze,
        "duel must trigger and observe at least one hit-stop freeze tick"
    );
}
