//! TDD integration tests for `PhysicsProfile` (`Bouncy` default vs `Classic` regression).

use std::thread;

use std::collections::BTreeMap;

use sim_core::{
    ArenaPreset, GrandFinalFormat, MatchConfig, PhysicsProfile, PrefabKind, SeedHuntParams,
    SimEvent, SimulationWorld, TournamentConfig, boundary_inner_vertices, build_duel_match,
    build_duel_match_with_arena, default_colosseum_match, match_config_schema,
    tournament_config_schema,
};

/// Golden Season 2 `final_state_hash` for Match 17 (`demon_katana` vs `dragon_slayer`,
/// seed `48351`, ultimates ON, legacy `Decagon` + `Classic` physics).
const SEASON2_M17_CLASSIC_HASH: &str =
    "936d642cffd2682dc684dcba374dd677572dfe21da742330249846e1963c8ce6";

struct TelemetrySummary {
    ticks: u64,
    avg_speed: f64,
    wall_bounces: u32,
    energetic_bounces: u32,
    max_speed: f32,
    all_valid: bool,
}

#[allow(clippy::too_many_lines)]
fn run_telemetry(
    mut config: MatchConfig,
    physics: PhysicsProfile,
    ultimates: bool,
    max_ticks: u64,
) -> Result<TelemetrySummary, Box<dyn std::error::Error>> {
    config.physics = physics;
    config.rules.ultimates_enabled = ultimates;

    let boundary_planes: Vec<([f32; 2], f32)> = config
        .arena
        .nodes
        .iter()
        .find_map(|n| {
            let verts = boundary_inner_vertices(
                &n.prefab,
                n.anchor_position.unwrap_or([0.0, 0.0]),
                n.rotation_deg.to_radians(),
            )?;
            let len = verts.len();
            let mut planes = Vec::with_capacity(len);
            for i in 0..len {
                let a = verts.get(i).copied().unwrap_or([0.0, 0.0]);
                let b = verts.get((i + 1) % len).copied().unwrap_or([0.0, 0.0]);
                let dx = b[0] - a[0];
                let dy = b[1] - a[1];
                let edge_len = dx.hypot(dy);
                let n_out = [dy / edge_len, -dx / edge_len];
                let dist = a[0] * n_out[0] + a[1] * n_out[1];
                planes.push((n_out, dist));
            }
            Some(planes)
        })
        .unwrap_or_default();
    let cog_hub_radius = config.arena.nodes.iter().find_map(|n| match n.prefab {
        PrefabKind::RotatingIronCog { radius, .. } => Some(radius * 0.72),
        _ => None,
    });
    let body_radii: std::collections::BTreeMap<String, f32> = config
        .contestants
        .iter()
        .map(|c| (c.id.clone(), c.weapon.body_radius))
        .collect();

    let mut world = SimulationWorld::try_new(&config)?;
    let mut speed_sum = 0.0_f64;
    let mut speed_samples = 0_u64;
    let mut max_speed_seen = 0.0_f32;
    let mut wall_bounces = 0_u32;
    let mut energetic_bounces = 0_u32;
    let mut all_valid = true;
    let mut last_snap = world.snapshot();

    for _ in 0..max_ticks {
        last_snap = world.step_tick();
        for ev in &last_snap.events {
            if let SimEvent::WallBounce { speed, .. } = ev {
                wall_bounces = wall_bounces.saturating_add(1);
                if *speed >= 4.0 {
                    energetic_bounces = energetic_bounces.saturating_add(1);
                }
            }
        }
        let cog_pos = last_snap
            .prefabs
            .iter()
            .find(|p| p.id == "center_cog")
            .map_or([0.0, 0.0], |p| p.position);
        for body in &last_snap.bodies {
            if body.eliminated {
                continue;
            }
            if !body.position[0].is_finite()
                || !body.position[1].is_finite()
                || !body.velocity[0].is_finite()
                || !body.velocity[1].is_finite()
            {
                all_valid = false;
                continue;
            }
            let spd = body.velocity[0].hypot(body.velocity[1]);
            speed_sum += f64::from(spd);
            speed_samples = speed_samples.saturating_add(1);
            max_speed_seen = max_speed_seen.max(spd);

            let radius = body_radii.get(&body.id).copied().unwrap_or(0.5);
            for &(n_out, dist) in &boundary_planes {
                let proj = body.position[0] * n_out[0] + body.position[1] * n_out[1];
                if proj + radius > dist + 0.08 {
                    all_valid = false;
                }
            }
            if let Some(hub_r) = cog_hub_radius {
                let dist = (body.position[0] - cog_pos[0]).hypot(body.position[1] - cog_pos[1]);
                if dist < hub_r + radius - 0.15 {
                    all_valid = false;
                }
            }
        }
        if last_snap.stats.is_finished {
            break;
        }
    }

    #[allow(clippy::cast_precision_loss)]
    let avg_speed = if speed_samples > 0 {
        speed_sum / speed_samples as f64
    } else {
        0.0
    };
    Ok(TelemetrySummary {
        ticks: last_snap.tick,
        avg_speed,
        wall_bounces,
        energetic_bounces,
        max_speed: max_speed_seen,
        all_valid,
    })
}

#[test]
fn bouncy_default_serde_roundtrip_and_schema() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(PhysicsProfile::default(), PhysicsProfile::Bouncy);
    assert_eq!(default_colosseum_match(1).physics, PhysicsProfile::Bouncy);
    assert_eq!(
        build_duel_match(1, "demon_katana", "dragon_slayer")?.physics,
        PhysicsProfile::Bouncy
    );

    let legacy_raw = include_str!("../../../assets/arenas/colosseum_mvp.json");
    let legacy_cfg: MatchConfig = serde_json::from_str(legacy_raw)?;
    assert_eq!(
        legacy_cfg.physics,
        PhysicsProfile::Bouncy,
        "legacy JSON without `physics` must default to Bouncy"
    );

    let mut classic_cfg = legacy_cfg;
    classic_cfg.physics = PhysicsProfile::Classic;
    let encoded = serde_json::to_string(&classic_cfg)?;
    assert!(encoded.contains("\"physics\":\"classic\""));
    let decoded: MatchConfig = serde_json::from_str(&encoded)?;
    assert_eq!(decoded.physics, PhysicsProfile::Classic);

    let match_schema = serde_json::to_string(&match_config_schema())?;
    assert!(match_schema.contains("\"physics\""));
    assert!(match_schema.contains("PhysicsProfile"));

    let tourn_schema = serde_json::to_string(&tournament_config_schema())?;
    assert!(tourn_schema.contains("\"physics\""));

    let mut t_bouncy = TournamentConfig {
        title: "Cup".to_owned(),
        tournament_seed: 1,
        ultimates: true,
        ultimate_mode: sim_core::UltimateMode::Classic,
        grand_final_format: GrandFinalFormat::Bo1,
        physics: PhysicsProfile::Bouncy,
        arena: ArenaPreset::default(),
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
    let hash_bouncy = t_bouncy.canonical_hash_sha256();
    t_bouncy.physics = PhysicsProfile::Classic;
    let hash_classic = t_bouncy.canonical_hash_sha256();
    assert_ne!(
        hash_bouncy, hash_classic,
        "TournamentConfig hash must change when physics profile changes"
    );
    Ok(())
}

#[test]
fn classic_matches_season1_m17_golden_hash() -> Result<(), Box<dyn std::error::Error>> {
    let mut cfg = build_duel_match_with_arena(
        48_351,
        "demon_katana",
        "dragon_slayer",
        ArenaPreset::Decagon,
    )?;
    cfg.physics = PhysicsProfile::Classic;
    cfg.rules.ultimates_enabled = true;

    let mut world = SimulationWorld::try_new(&cfg)?;
    let mut snap = world.snapshot();
    for _ in 0..5_400 {
        snap = world.step_tick();
        if snap.stats.is_finished {
            break;
        }
    }

    assert_eq!(
        snap.state_hash_sha256(),
        SEASON2_M17_CLASSIC_HASH,
        "PhysicsProfile::Classic must reproduce Season 2 Match 17 golden hash bit-for-bit"
    );
    assert!(snap.stats.is_finished, "Classic M17 must finish cleanly");
    assert!(snap.stats.total_parries > 0 && snap.stats.total_impacts > 0);
    assert!(snap.stats.winner_id.is_some());
    Ok(())
}

#[test]
fn print_m17_classic_vs_bouncy_comparison() -> Result<(), Box<dyn std::error::Error>> {
    for (label, arena, profile) in [
        (
            "decagon+cog_classic",
            ArenaPreset::Decagon,
            PhysicsProfile::Classic,
        ),
        (
            "decagon+cog_bouncy",
            ArenaPreset::Decagon,
            PhysicsProfile::Bouncy,
        ),
        (
            "chamfered_bouncy",
            ArenaPreset::ChamferedSquare,
            PhysicsProfile::Bouncy,
        ),
    ] {
        let mut cfg = build_duel_match_with_arena(48_351, "demon_katana", "dragon_slayer", arena)?;
        cfg.physics = profile;
        cfg.rules.ultimates_enabled = true;
        let mut world = SimulationWorld::try_new(&cfg)?;
        let mut snap = world.snapshot();
        let mut first_contact_tick: Option<u64> = None;
        let mut wall_bounces = 0_u32;
        let mut speed_sum = 0.0_f64;
        let mut speed_count = 0_u64;
        let mut max_speed = 0.0_f32;
        for _ in 0..5_400 {
            snap = world.step_tick();
            for ev in &snap.events {
                if first_contact_tick.is_none()
                    && matches!(
                        ev,
                        SimEvent::Impact { .. }
                            | SimEvent::Parry { .. }
                            | SimEvent::ProjectileHit { .. }
                    )
                {
                    first_contact_tick = Some(snap.tick);
                }
                if matches!(ev, SimEvent::WallBounce { .. }) {
                    wall_bounces = wall_bounces.saturating_add(1);
                }
            }
            for body in &snap.bodies {
                if !body.eliminated {
                    let s = body.velocity[0].hypot(body.velocity[1]);
                    speed_sum += f64::from(s);
                    speed_count = speed_count.saturating_add(1);
                    max_speed = max_speed.max(s);
                }
            }
            if snap.stats.is_finished {
                break;
            }
        }
        let winner_id = snap.stats.winner_id.as_deref().unwrap_or("-");
        let winner_hp_pct = snap
            .stats
            .winner_id
            .as_deref()
            .and_then(|wid| snap.bodies.iter().find(|b| b.id == wid))
            .map_or(0.0, |b| {
                if b.max_hp > 0.0 {
                    b.hp / b.max_hp * 100.0
                } else {
                    0.0
                }
            });
        #[allow(clippy::cast_precision_loss)]
        let avg_speed = if speed_count > 0 {
            speed_sum / speed_count as f64
        } else {
            0.0
        };
        println!(
            "M17_STAT variant={label} profile={profile} tick={} dur={:.2}s first_contact_tick={first_contact_tick:?} wall_bounces={wall_bounces} parries={} hits={} ults={} winner={winner_id} hp_pct={winner_hp_pct:.1}% avg_speed={avg_speed:.2} max_speed={max_speed:.2} hash={}",
            snap.tick,
            snap.elapsed_secs,
            snap.stats.total_parries,
            snap.stats.total_impacts,
            snap.stats.total_ultimate_activations,
            snap.state_hash_sha256(),
        );
    }
    Ok(())
}

#[test]
fn bouncy_is_deterministic_across_threads() -> Result<(), Box<dyn std::error::Error>> {
    let run = || -> Result<(String, sim_core::RenderSnapshot), Box<dyn std::error::Error + Send + Sync>> {
        let mut cfg = build_duel_match(48_351, "demon_katana", "dragon_slayer")?;
        cfg.physics = PhysicsProfile::Bouncy;
        cfg.rules.ultimates_enabled = true;
        let mut world = SimulationWorld::try_new(&cfg)?;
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
    let (hash_a, snap_a) = t1
        .join()
        .map_err(|_| "thread A panicked")?
        .map_err(|e| e.to_string())?;
    let (hash_b, snap_b) = t2
        .join()
        .map_err(|_| "thread B panicked")?
        .map_err(|e| e.to_string())?;

    assert_eq!(hash_a.len(), 64);
    assert_eq!(
        hash_a, hash_b,
        "Bouncy runs with equal seed must be bit-identical"
    );
    assert_eq!(snap_a, snap_b);
    assert_ne!(
        hash_a, SEASON2_M17_CLASSIC_HASH,
        "Bouncy must diverge from Classic on Match 17"
    );
    Ok(())
}

#[test]
fn bouncy_is_faster_bouncier_and_stays_in_bounds() -> Result<(), Box<dyn std::error::Error>> {
    let cases = [
        ("demon_katana", "dragon_slayer", 48_351_u64),
        ("demon_katana", "dragon_slayer", 48_209_u64),
        ("executioner_axe", "aegis_shield", 51_251_u64),
        ("titan_bow", "arcane_wand", 48_265_u64),
    ];

    let mut classic_speed_sum = 0.0_f64;
    let mut bouncy_speed_sum = 0.0_f64;
    let mut classic_bounce_rate_sum = 0.0_f64;
    let mut bouncy_bounce_rate_sum = 0.0_f64;

    for (left, right, seed) in cases {
        let cfg = build_duel_match(seed, left, right)?;
        let c = run_telemetry(cfg.clone(), PhysicsProfile::Classic, true, 3_600)?;
        let b = run_telemetry(cfg, PhysicsProfile::Bouncy, true, 3_600)?;

        assert!(
            c.all_valid,
            "Classic run ({left} vs {right}, {seed}) became invalid"
        );
        assert!(
            b.all_valid,
            "Bouncy run ({left} vs {right}, {seed}) had NaN/Inf or out-of-bounds tunneling"
        );
        assert!(
            b.max_speed <= 13.51,
            "Bouncy max speed exceeded 13.5 m/s cap ({:.3}) on {left} vs {right} seed {seed}",
            b.max_speed
        );
        assert!(
            b.avg_speed <= 13.5,
            "Bouncy avg speed ({:.3}) must stay <= 13.5 m/s on {left} vs {right} seed {seed}",
            b.avg_speed
        );
        assert!(
            b.avg_speed > c.avg_speed,
            "Bouncy avg speed ({:.3}) must exceed Classic ({:.3}) on {left} vs {right} seed {seed}",
            b.avg_speed,
            c.avg_speed
        );

        #[allow(clippy::cast_precision_loss)]
        {
            let c_secs = c.ticks.max(1) as f64 / 60.0;
            let b_secs = b.ticks.max(1) as f64 / 60.0;
            println!(
                "CASE {left} vs {right} seed={seed}: classic(spd={:.2}, raw={:.2}/s, hi={:.2}/s) bouncy(spd={:.2}, raw={:.2}/s, hi={:.2}/s)",
                c.avg_speed,
                f64::from(c.wall_bounces) / c_secs,
                f64::from(c.energetic_bounces) / c_secs,
                b.avg_speed,
                f64::from(b.wall_bounces) / b_secs,
                f64::from(b.energetic_bounces) / b_secs,
            );
            classic_speed_sum += c.avg_speed;
            bouncy_speed_sum += b.avg_speed;
            // Count energetic rebounds (`speed >= 4.0 m/s`) so flat-floor resting contact chatter
            // in damped `Classic` does not masquerade as high-energy wall rebounds.
            classic_bounce_rate_sum += f64::from(c.energetic_bounces) / c_secs;
            bouncy_bounce_rate_sum += f64::from(b.energetic_bounces) / b_secs;
        }
    }

    assert!(
        bouncy_speed_sum > classic_speed_sum,
        "Bouncy aggregate mean speed ({bouncy_speed_sum:.2}) must exceed Classic ({classic_speed_sum:.2})"
    );
    assert!(
        bouncy_bounce_rate_sum > classic_bounce_rate_sum,
        "Bouncy wall-bounce rate ({bouncy_bounce_rate_sum:.2}/s) must exceed Classic ({classic_bounce_rate_sum:.2}/s)"
    );
    Ok(())
}

#[test]
fn bouncy_anti_gliding_deflects_shallow_floor_bounce() -> Result<(), Box<dyn std::error::Error>> {
    // Open decagon arena with gravity [0.0, -4.5] and fighters launched downward at a very shallow angle.
    let mut cfg = build_duel_match(7, "titan_bow", "arcane_wand")?;
    cfg.physics = PhysicsProfile::Bouncy;
    cfg.rules.ultimates_enabled = false;
    for node in &mut cfg.arena.nodes {
        if let PrefabKind::StoneSpawnPit { launch_speed, .. } = &mut node.prefab {
            *launch_speed = 9.0;
            node.rotation_deg = if node.id == "spawn_west" {
                -78.0
            } else {
                -102.0
            };
        }
    }

    let mut world = SimulationWorld::try_new(&cfg)?;
    let mut max_y_after_drop = f32::NEG_INFINITY;
    let mut wall_bounces = 0_u32;
    let mut low_floor_ticks = 0_u32;

    for tick in 1..=360_u64 {
        let snap = world.step_tick();
        for ev in &snap.events {
            if matches!(ev, SimEvent::WallBounce { .. }) {
                wall_bounces = wall_bounces.saturating_add(1);
            }
        }
        if tick > 90 {
            let mut both_stuck_low = true;
            for body in &snap.bodies {
                if !body.eliminated {
                    max_y_after_drop = max_y_after_drop.max(body.position[1]);
                    if body.position[1] > -4.6 {
                        both_stuck_low = false;
                    }
                }
            }
            if both_stuck_low {
                low_floor_ticks = low_floor_ticks.saturating_add(1);
            }
        }
    }

    assert!(
        wall_bounces >= 2,
        "expected multiple wall bounces, got {wall_bounces}"
    );
    assert!(
        max_y_after_drop > -1.0,
        "Bouncy runners must rebound high out of the bottom decagon wall (max_y={max_y_after_drop:.2})"
    );
    assert!(
        low_floor_ticks < 60,
        "Bouncy runners must not remain gliding along the bottom floor (low_floor_ticks={low_floor_ticks})"
    );
    Ok(())
}
