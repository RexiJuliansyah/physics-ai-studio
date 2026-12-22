//! TDD tests for Cinematic KO (`sim-render` only):
//! 1. Slow-motion lead-in timeline expansion (`KO_SLOWMO_LEAD_TICKS`, `3x` interpolated frames,
//!    no double expansion on `Parry`/`Normal` ticks inside lead-in, `KO_HITSTOP_FRAMES = 8`).
//! 2. Deterministic 60 fps snapshot interpolation (linear orb/projectile motion, continuous
//!    `weapon_angle` across `±π`, zero event/SFX duplication).
//! 3. Post-KO `WinnerFollowThrough`: weapon spin completion (`210°–360°`) in pre-KO `omega`
//!    direction with smooth ease-out to rest, active slash trail that fades naturally, inertial
//!    body glide strictly clamped inside `ChamferedSquare` and `ColosseumRing`, and non-melee KO safety.
//! 4. 9:16 (`y = 512 / 1404`) & 16:9 HUD clearance under peak slow-mo + KO micro-zoom (`1.025x`).
//! 5. Exact `total_output_frames * 800` audio/announcer sample count (`0.000 ms` A/V drift),
//!    bit-identical Match 17 `sim-core` `final_state_hash`, and `ExportSummary` telemetry.

#![allow(
    clippy::indexing_slicing,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use std::f32::consts::{FRAC_1_SQRT_2, PI, TAU};
use std::fs;
use std::path::Path;

use sim_core::{
    ArenaPreset, FIXED_DT, ProjectileKind, ProjectileState, SimEvent, SimulationWorld,
    build_duel_match, build_duel_match_with_arena, chamfered_square_inner_params,
    chamfered_square_world_vertices,
};
use sim_render::cinematic::{
    ArenaInteriorBounds, BODY_GLIDE_FRAMES, DEFAULT_FOLLOW_THROUGH_FRAMES, WinnerFollowThrough,
    interpolate_snapshot, shortest_arc_delta, slowmo_zoom_at,
};
use sim_render::hitstop::{
    HitstopTier, KO_HITSTOP_FRAMES, KO_SLOWMO_FRAMES_PER_TICK, KO_SLOWMO_LEAD_TICKS,
    KO_SLOWMO_PEAK_ZOOM, build_expanded_timeline, plan_match_hitstop,
};
use sim_render::scene::ULTIMATE_BANNER_Y_16X9;
use sim_render::{
    AnnouncerSpec, AnnouncerTrack, AspectRatio, AudioTrack, Camera2D, ExportOptions, FxState,
    MatchIntroAnnouncer, RenderConfig, RenderTheme, SAMPLES_PER_TICK, export_match_to_mp4,
};

#[test]
fn slowmo_timeline_expands_lead_in_skips_double_expansion_on_parry_and_uses_8f_ko_hitstop()
-> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(KO_HITSTOP_FRAMES, 8);
    assert!((6..=8).contains(&KO_SLOWMO_LEAD_TICKS));
    assert_eq!(KO_SLOWMO_FRAMES_PER_TICK, 3);
    assert!((KO_SLOWMO_PEAK_ZOOM - 1.025).abs() < 1e-5);

    let cfg = build_duel_match(48_351, "demon_katana", "dragon_slayer")?;
    let base = SimulationWorld::try_new(&cfg)?.snapshot();

    // Construct a 12-tick timeline: ticks 0..10 normal, tick 8 has a Parry (inside 7-tick lead-in
    // before KO at tick 11) with core_hit_stop_ticks = 2, tick 9 has core_hit_stop_ticks = 1,
    // tick 10 is clean physics motion into KO at tick 11.
    let mut ticks = Vec::with_capacity(12);
    for idx in 0..12_u64 {
        let mut s = base.clone();
        s.tick = idx + 1;
        s.elapsed_secs = (idx as f32 + 1.0) * FIXED_DT;
        if idx == 8 {
            s.hit_stop_ticks = 2;
            s.events.push(SimEvent::Parry {
                tick: s.tick,
                first_id: String::from("demon_katana"),
                second_id: String::from("dragon_slayer"),
                position: [0.0, 0.0],
                impact_speed: 12.0,
            });
        } else if idx == 9 {
            s.hit_stop_ticks = 1;
        } else if idx == 11 {
            s.hit_stop_ticks = 2;
            s.events.push(SimEvent::Impact {
                tick: s.tick,
                attacker_id: String::from("demon_katana"),
                defender_id: String::from("dragon_slayer"),
                damage: 24.0,
                position: [0.2, 0.0],
            });
            s.events.push(SimEvent::Eliminated {
                tick: s.tick,
                runner_id: String::from("dragon_slayer"),
                killer_id: Some(String::from("demon_katana")),
                position: [0.2, 0.0],
            });
            s.stats.is_finished = true;
            s.stats.winner_id = Some(String::from("demon_katana"));
        }
        ticks.push(s);
    }

    let timeline = build_expanded_timeline(&ticks, 0, Some(11));

    // Invariant: NO entry ever combines hitstop extra_holds > 0 with slowmo_frames > 1.
    for entry in timeline.entries() {
        assert!(
            !(entry.extra_holds > 0 && entry.slowmo_frames > 1),
            "entry sim_index={} double-expanded with extra_holds={} and slowmo_frames={}",
            entry.sim_index,
            entry.extra_holds,
            entry.slowmo_frames
        );
    }

    // Tick 8 (Parry, core_hit_stop_ticks=2) & tick 9 (core_hit_stop_ticks=1) inside lead-in must
    // NOT get slowmo_frames > 1. Under the smooth 60 FPS standard, Parry produces HitstopTier::None
    // (0 extra freeze frames) while `core_hit_stop_ticks > 0` still guards against double expansion.
    let parry_entry = timeline
        .entry_for_sim_index(8)
        .ok_or("missing tick 8 entry")?;
    assert_eq!(parry_entry.trigger.tier, HitstopTier::None);
    assert_eq!(parry_entry.extra_holds, 0);
    assert_eq!(parry_entry.slowmo_frames, 1);
    let frozen_entry = timeline
        .entry_for_sim_index(9)
        .ok_or("missing tick 9 entry")?;
    assert_eq!(frozen_entry.slowmo_frames, 1);

    // Clean ticks inside lead-in (e.g. ticks 4, 5, 6, 7, 10) expand to 3 slow-mo frames.
    let lead_start = 11_u64.saturating_sub(KO_SLOWMO_LEAD_TICKS);
    for idx in lead_start..11 {
        let e = timeline
            .entry_for_sim_index(idx)
            .ok_or("missing lead-in entry")?;
        if idx == 8 || idx == 9 {
            assert_eq!(e.slowmo_frames, 1);
        } else {
            assert_eq!(
                e.slowmo_frames, KO_SLOWMO_FRAMES_PER_TICK,
                "clean lead-in tick {idx} must expand to 3 slow-mo frames"
            );
            assert!(
                e.slowmo_frame_offset.is_some(),
                "slow-mo tick {idx} must carry a monotonic slowmo_frame_offset"
            );
        }
    }

    // KO entry splits into exactly 8 pre-shatter hold frames + 1 shatter frame.
    let ko_entry = timeline.entry_for_sim_index(11).ok_or("missing KO entry")?;
    assert!(ko_entry.is_ko_split);
    assert_eq!(ko_entry.extra_holds, 8);
    assert_eq!(ko_entry.slowmo_frames, 1);
    assert_eq!(
        timeline.ko_shatter_frame,
        Some(ko_entry.start_render_frame + 8)
    );
    assert_eq!(
        timeline.stats.expanded_output_frames,
        timeline.stats.base_output_frames
            + timeline.stats.extra_freeze_frames
            + timeline.stats.slowmo_extra_frames
    );
    // Inspect real Match 17 pre-KO omega & WinnerFollowThrough metrics for deterministic verification.
    let mut m17_world = SimulationWorld::try_new(&cfg)?;
    let mut prev_s = m17_world.snapshot();
    let mut last_omega: std::collections::BTreeMap<String, f32> = std::collections::BTreeMap::new();
    let mut ko_snap_opt = None;
    for _ in 0..3_600_u64 {
        let s = m17_world.step_tick();
        if prev_s.hit_stop_ticks == 0 {
            for b in &s.bodies {
                if !b.eliminated
                    && let Some(pb) = prev_s.bodies.iter().find(|x| x.id == b.id && !x.eliminated)
                {
                    let d = shortest_arc_delta(pb.weapon_angle, b.weapon_angle);
                    if d.abs() > 1e-4 {
                        last_omega.insert(b.id.clone(), d / FIXED_DT);
                    }
                }
            }
        }
        if s.stats.is_finished {
            ko_snap_opt = Some(s);
            break;
        }
        prev_s = s;
    }
    let m17_ko = ko_snap_opt.ok_or("Match 17 must finish in KO")?;
    let m17_winner = m17_ko.stats.winner_id.as_deref().unwrap_or("");
    let m17_omega = last_omega.get(m17_winner).copied();
    let m17_bounds = ArenaInteriorBounds::from_arena(&cfg.arena, &m17_ko);
    let m17_ft = WinnerFollowThrough::new(&m17_ko, &cfg.contestants, m17_bounds, m17_omega, 85)
        .ok_or("expected Match 17 follow-through")?;
    assert!((210.0..=360.0).contains(&m17_ft.total_arc_deg()));
    println!(
        "MATCH17_CINEMATIC_KO: winner={m17_winner} omega={m17_omega:?} slowmo_lead_ticks={} slowmo_frames={} slowmo_extra={} ko_shatter_frame={:?} output_frames={} ft_frames={} ft_secs={:.2} ft_arc_deg={:.1}",
        timeline.stats.slowmo_lead_ticks,
        timeline.stats.slowmo_frames,
        timeline.stats.slowmo_extra_frames,
        timeline.ko_shatter_frame,
        timeline.output_frames,
        m17_ft.follow_through_frames(),
        m17_ft.duration_secs(),
        m17_ft.total_arc_deg()
    );
    assert_eq!(
        timeline.stats.slowmo_frames,
        u64::from(timeline.stats.slowmo_lead_ticks) * u64::from(KO_SLOWMO_FRAMES_PER_TICK)
    );

    // Short-match clamp: when start_tick = 10, slow-mo window clamps cleanly to [10..11) without violating start_tick.
    let short_tl = build_expanded_timeline(&ticks, 10, Some(11));
    assert_eq!(short_tl.start_tick, 10);
    assert_eq!(short_tl.stats.slowmo_lead_ticks, 1);
    assert_eq!(short_tl.stats.slowmo_frames, 3);
    assert_eq!(short_tl.stats.slowmo_extra_frames, 2);

    Ok(())
}

#[test]
fn snapshot_interpolation_moves_monotonically_across_pi_wrap_and_never_duplicates_events()
-> Result<(), Box<dyn std::error::Error>> {
    let cfg = build_duel_match(48_351, "demon_katana", "dragon_slayer")?;
    let mut prev = SimulationWorld::try_new(&cfg)?.snapshot();
    prev.tick = 50;
    prev.elapsed_secs = 50.0 * FIXED_DT;
    prev.events.push(SimEvent::WallBounce {
        tick: 50,
        runner_id: String::from("demon_katana"),
        position: [-4.0, 0.0],
        speed: 10.0,
    });
    for b in &mut prev.bodies {
        if b.id == "demon_katana" {
            b.position = [-1.0, 0.0];
            b.weapon_angle = PI - 0.12; // just below +pi -> will wrap past +pi to -pi + 0.18
            b.hp = 120.0;
            b.ultimate_gauge = 40.0;
        } else {
            b.position = [2.0, -0.5];
            b.weapon_angle = -PI + 0.10; // moving CW across -pi -> +pi - 0.20
            b.hp = 15.0;
        }
    }
    prev.projectiles.push(ProjectileState {
        id: 7,
        owner_id: String::from("demon_katana"),
        kind: ProjectileKind::Arrow,
        x: 0.0,
        y: 0.5,
        vx: 12.0,
        vy: 0.0,
        radius: 0.14,
        damage: 12.0,
        ttl_ticks: 30,
        remaining_bounces: 0,
        bounce_count: 0,
    });

    let mut next = prev.clone();
    next.tick = 51;
    next.elapsed_secs = 51.0 * FIXED_DT;
    next.events = vec![SimEvent::Impact {
        tick: 51,
        attacker_id: String::from("demon_katana"),
        defender_id: String::from("dragon_slayer"),
        damage: 15.0,
        position: [1.5, -0.3],
    }];
    for b in &mut next.bodies {
        if b.id == "demon_katana" {
            b.position = [-0.4, 0.3];
            b.weapon_angle = -PI + 0.18; // +0.30 rad CCW wrap across +pi
            b.hp = 120.0;
            b.ultimate_gauge = 65.0;
        } else {
            b.position = [1.4, -0.2];
            b.weapon_angle = PI - 0.20; // -0.30 rad CW wrap across -pi
            b.hp = 0.0;
        }
    }
    next.projectiles[0].x = 0.6;
    next.projectiles[0].y = 0.8;

    let sub1 = interpolate_snapshot(&prev, &next, 1.0 / 3.0);
    let sub2 = interpolate_snapshot(&prev, &next, 2.0 / 3.0);

    // Events must NOT be duplicated on interpolated subframes.
    assert!(
        sub1.events.is_empty(),
        "subframe 1/3 must have empty events"
    );
    assert!(
        sub2.events.is_empty(),
        "subframe 2/3 must have empty events"
    );

    // HP & ultimate gauge remain at `prev` until `next` arrives.
    let sub1_slayer = sub1
        .bodies
        .iter()
        .find(|b| b.id == "dragon_slayer")
        .unwrap();
    let sub2_katana = sub2.bodies.iter().find(|b| b.id == "demon_katana").unwrap();
    assert!((sub1_slayer.hp - 15.0).abs() < 1e-5);
    assert!((sub2_katana.ultimate_gauge - 40.0).abs() < 1e-5);

    // Positions & projectiles move strictly linearly and monotonically (no static duplicates).
    let k0 = prev.bodies.iter().find(|b| b.id == "demon_katana").unwrap();
    let k1 = sub1.bodies.iter().find(|b| b.id == "demon_katana").unwrap();
    let k2 = sub2.bodies.iter().find(|b| b.id == "demon_katana").unwrap();
    let k3 = next.bodies.iter().find(|b| b.id == "demon_katana").unwrap();
    assert!((k1.position[0] - (-0.8)).abs() < 1e-4);
    assert!((k2.position[0] - (-0.6)).abs() < 1e-4);
    assert!(
        k0.position[0] < k1.position[0]
            && k1.position[0] < k2.position[0]
            && k2.position[0] < k3.position[0]
    );
    assert!((sub1.projectiles[0].x - 0.2).abs() < 1e-4);
    assert!((sub2.projectiles[0].x - 0.4).abs() < 1e-4);

    // Angles cross +pi (CCW) and -pi (CW) smoothly in small +0.10 / -0.10 rad steps without jumping +/-pi.
    let d_k01 = shortest_arc_delta(k0.weapon_angle, k1.weapon_angle);
    let d_k12 = shortest_arc_delta(k1.weapon_angle, k2.weapon_angle);
    let d_k23 = shortest_arc_delta(k2.weapon_angle, k3.weapon_angle);
    for d in [d_k01, d_k12, d_k23] {
        assert!(
            (d - 0.10).abs() < 1e-3,
            "CCW angle wrap step must be +0.10 rad, got {d}"
        );
    }

    let s0 = prev
        .bodies
        .iter()
        .find(|b| b.id == "dragon_slayer")
        .unwrap();
    let s1 = sub1
        .bodies
        .iter()
        .find(|b| b.id == "dragon_slayer")
        .unwrap();
    let s2 = sub2
        .bodies
        .iter()
        .find(|b| b.id == "dragon_slayer")
        .unwrap();
    let s3 = next
        .bodies
        .iter()
        .find(|b| b.id == "dragon_slayer")
        .unwrap();
    let d_s01 = shortest_arc_delta(s0.weapon_angle, s1.weapon_angle);
    let d_s12 = shortest_arc_delta(s1.weapon_angle, s2.weapon_angle);
    let d_s23 = shortest_arc_delta(s2.weapon_angle, s3.weapon_angle);
    for d in [d_s01, d_s12, d_s23] {
        assert!(
            (d - (-0.10)).abs() < 1e-3,
            "CW angle wrap step must be -0.10 rad, got {d}"
        );
    }

    // Slow-mo zoom ramps monotonically from ~1.00 toward 1.025.
    let z_first = slowmo_zoom_at(0, 21);
    let z_mid = slowmo_zoom_at(10, 21);
    let z_last = slowmo_zoom_at(20, 21);
    assert!(z_first > 1.0 && z_first < z_mid && z_mid < z_last && z_last <= KO_SLOWMO_PEAK_ZOOM);

    // FxState::step_slowmo_subframe updates trail tip smoothly without duplicating events/callouts
    // or shrinking the 7-sample weapon trail on tick arrival.
    let mut fx = FxState::default();
    fx.update_with_contestants(&prev, &cfg.contestants);
    let callouts_before = fx.callouts.len();
    fx.step_slowmo_subframe(&sub1, 3, z_first);
    fx.step_slowmo_subframe(&sub2, 3, z_mid);
    assert_eq!(
        fx.callouts.len(),
        callouts_before,
        "slow-mo subframes must never duplicate callouts"
    );
    assert!(
        (fx.camera_zoom_mult - z_mid).abs() < 1e-5,
        "slow-mo subframe must apply monotonic zoom"
    );
    let tip_angle = fx
        .weapon_trails
        .get("demon_katana")
        .and_then(|q| q.back())
        .map(|s| s.weapon_angle)
        .ok_or("missing slow-mo trail head")?;
    assert!(
        shortest_arc_delta(tip_angle, k2.weapon_angle).abs() < 1e-4,
        "weapon trail head must track interpolated blade tip"
    );
    fx.update_with_contestants(&next, &cfg.contestants);
    assert!(
        fx.weapon_trails["demon_katana"].len() <= sim_render::fx::MAX_TRAIL_SAMPLES,
        "trail must return to bounded full-tick sample count on next sim tick"
    );

    Ok(())
}

#[test]
fn winner_follow_through_completes_weapon_arc_eases_to_stop_and_clamps_inside_arenas()
-> Result<(), Box<dyn std::error::Error>> {
    assert!((36..=48).contains(&DEFAULT_FOLLOW_THROUGH_FRAMES));
    assert!((15..=21).contains(&BODY_GLIDE_FRAMES));

    // Test both ChamferedSquare (default) and ColosseumRing (Decagon), plus both CW & CCW omega,
    // and extreme near-wall high velocity to verify interior clamping.
    for (preset, sign) in [
        (ArenaPreset::ChamferedSquare, 1.0_f32),
        (ArenaPreset::Decagon, -1.0_f32),
    ] {
        let cfg = build_duel_match_with_arena(48_351, "demon_katana", "dragon_slayer", preset)?;
        let mut ko_snap = SimulationWorld::try_new(&cfg)?.snapshot();
        ko_snap.tick = 400;
        // Mirror real `sim-core` KO behavior: `hit_stop_ticks` remains non-zero on post-KO snapshots.
        ko_snap.hit_stop_ticks = 2;
        ko_snap.stats.is_finished = true;
        ko_snap.stats.winner_id = Some(String::from("demon_katana"));

        // Place winner very close to the east/northeast wall rushing outward at high speed.
        let body_r = cfg
            .contestants
            .iter()
            .find(|c| c.id == "demon_katana")
            .ok_or("missing demon_katana")?
            .weapon
            .body_radius;
        for b in &mut ko_snap.bodies {
            if b.id == "demon_katana" {
                b.position = [4.8, 1.2];
                b.velocity = [13.0, 6.0];
                b.weapon_angle = 0.5;
                b.eliminated = false;
            } else {
                b.eliminated = true;
                b.hp = 0.0;
            }
        }
        // Include a leftover projectile (non-melee KO / ranged safety).
        ko_snap.projectiles.push(ProjectileState {
            id: 99,
            owner_id: String::from("demon_katana"),
            kind: ProjectileKind::ArcaneOrb,
            x: 1.0,
            y: 1.0,
            vx: 8.0,
            vy: 0.0,
            radius: 0.18,
            damage: 10.0,
            ttl_ticks: 20,
            remaining_bounces: 2,
            bounce_count: 1,
        });

        let omega = sign * 11.5_f32;
        let bounds = ArenaInteriorBounds::from_arena(&cfg.arena, &ko_snap);
        let mut ft = WinnerFollowThrough::new(
            &ko_snap,
            &cfg.contestants,
            bounds.clone(),
            Some(omega),
            85, // shatter + 84 post-KO frames (1.4s)
        )
        .ok_or("expected active WinnerFollowThrough when winner exists")?;

        assert!(
            (210.0..=360.0).contains(&ft.total_arc_deg()),
            "{preset:?} follow-through arc must be within 210..=360 deg, got {:.1}",
            ft.total_arc_deg()
        );

        let mut fx = FxState::default();
        // Prime FxState with a pre-KO hitstop tick (`hit_stop_ticks = 2`) just like export.rs does.
        fx.update_with_contestants_and_events(&ko_snap, &[], &cfg.contestants, None);
        let mut prev_angle = 0.5_f32;
        let mut cumulative_arc = 0.0_f32;
        let mut step_deltas = Vec::new();
        let mut mid_trail_len = 0_usize;
        let mut mid_trail_tip_delta = f32::INFINITY;

        for frame_k in 0..85_u32 {
            let mut disp = ko_snap.clone();
            ft.apply_frame(&mut disp);
            assert!(
                disp.projectiles.is_empty(),
                "leftover projectiles must be cleared cleanly at/after KO shatter"
            );

            let winner = disp
                .bodies
                .iter()
                .find(|b| b.id == "demon_katana")
                .ok_or("missing winner")?;
            let da = shortest_arc_delta(prev_angle, winner.weapon_angle);
            cumulative_arc += da;
            step_deltas.push(da);
            prev_angle = winner.weapon_angle;

            // Every non-zero step must keep the exact pre-KO spin sign.
            if da.abs() > 1e-5 {
                assert!(
                    da * sign > 0.0,
                    "weapon reversed spin direction at frame {frame_k}: da={da}, sign={sign}"
                );
            }

            // Position must stay 100% strictly inside the playable arena interior.
            assert!(
                bounds.contains_circle(winner.position, body_r),
                "{preset:?} frame {frame_k}: winner pos {:?} breached arena wall!",
                winner.position
            );
            if preset == ArenaPreset::ChamferedSquare {
                let (ih, ic) = chamfered_square_inner_params(6.0, 2.0, 0.5);
                let diag = (2.0 * ih - ic) * FRAC_1_SQRT_2;
                let [x, y] = winner.position;
                assert!(x.abs() <= ih - body_r + 1e-3);
                assert!(y.abs() <= ih - body_r + 1e-3);
                assert!((x.abs() + y.abs()) * FRAC_1_SQRT_2 <= diag - body_r + 1e-3);
            }

            fx.update_with_contestants_and_events(&disp, &[], &cfg.contestants, None);
            if frame_k == 12 {
                mid_trail_len = fx
                    .weapon_trails
                    .get("demon_katana")
                    .map_or(0, std::collections::VecDeque::len);
                mid_trail_tip_delta = fx
                    .weapon_trails
                    .get("demon_katana")
                    .and_then(|q| q.back())
                    .map_or(f32::INFINITY, |s| {
                        shortest_arc_delta(s.weapon_angle, winner.weapon_angle).abs()
                    });
            }
        }

        // Total swept arc matches target sign & magnitude (210°–360°).
        let swept_deg = (cumulative_arc * sign).to_degrees();
        assert!(
            (210.0..=360.0).contains(&swept_deg),
            "{preset:?} actual swept arc must be 210..=360 deg, got {swept_deg:.1}°"
        );
        // Active slash trail was alive and tracking the spinning blade (not frozen at KO angle).
        assert!(
            mid_trail_len >= 4 && mid_trail_tip_delta < 1e-4,
            "slash trail must track winner blade during follow-through (len={mid_trail_len}, tip_delta={mid_trail_tip_delta})"
        );
        // Weapon has come to a complete stop before the final tail frame (last 10 frames have delta ~ 0).
        for (i, &d) in step_deltas.iter().enumerate().skip(70) {
            assert!(
                d.abs() < 1e-5,
                "weapon should be at complete rest by frame {i}, got delta={d}"
            );
        }
        // Deceleration check: angular step near frame 36 is strictly smaller than peak around frame 12.
        assert!(
            step_deltas[36].abs() < step_deltas[12].abs(),
            "follow-through must ease out smoothly (f12={:.4}, f36={:.4})",
            step_deltas[12],
            step_deltas[36]
        );
        // After resting for > MAX_TRAIL_SAMPLES frames, all weapon trail samples converge to the resting angle.
        let final_trail = fx
            .weapon_trails
            .get("demon_katana")
            .ok_or("missing final trail")?;
        let final_span = final_trail
            .iter()
            .map(|s| shortest_arc_delta(prev_angle, s.weapon_angle).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            final_span < 1e-4,
            "slash trail must naturally collapse/fade once weapon rests (span={final_span})"
        );
    }

    Ok(())
}

#[test]
fn slowmo_peak_zoom_and_ko_respect_9x16_and_16x9_hud_clearance()
-> Result<(), Box<dyn std::error::Error>> {
    let cfg = build_duel_match(48_351, "demon_katana", "dragon_slayer")?;
    let (hh, hc) = chamfered_square_inner_params(6.0, 2.0, -0.18);
    let halo_verts = chamfered_square_world_vertices([0.0, 0.0], 0.0, hh, hc);

    let cfg9 = RenderConfig::new(AspectRatio::Vertical9x16).with_theme(RenderTheme::Colosseum);
    let cfg16 = RenderConfig::new(AspectRatio::Widescreen16x9).with_theme(RenderTheme::Colosseum);
    let top_header_16 = ULTIMATE_BANNER_Y_16X9 + 28.0;

    for frame in 0..=21_u32 {
        let zoom = slowmo_zoom_at(frame, 21).max(if frame == 21 {
            KO_SLOWMO_PEAK_ZOOM
        } else {
            1.0
        });
        for punch_y in [-8.0_f32, 0.0, 8.0] {
            let mut cam9 = Camera2D::fit_arena(cfg9, &cfg.arena);
            cam9.apply_impact_camera(
                u64::from(frame),
                1.0,
                [0.0, punch_y],
                zoom,
                false,
                &cfg.arena,
                false,
            );
            let min_y9 = halo_verts
                .iter()
                .map(|v| cam9.world_to_screen_px(*v)[1])
                .fold(f32::INFINITY, f32::min);
            let max_y9 = halo_verts
                .iter()
                .map(|v| cam9.world_to_screen_px(*v)[1])
                .fold(f32::NEG_INFINITY, f32::max);
            assert!(
                min_y9 >= 514.0 && max_y9 <= 1402.0,
                "9:16 slow-mo zoom={zoom:.4} breached HUD (min_y={min_y9:.1}, max_y={max_y9:.1})"
            );

            let mut cam16 = Camera2D::fit_arena_with_banner(cfg16, &cfg.arena);
            cam16.apply_impact_camera(
                u64::from(frame),
                1.0,
                [0.0, punch_y],
                zoom,
                false,
                &cfg.arena,
                true,
            );
            let min_y16 = halo_verts
                .iter()
                .map(|v| cam16.world_to_screen_px(*v)[1])
                .fold(f32::INFINITY, f32::min);
            let max_y16 = halo_verts
                .iter()
                .map(|v| cam16.world_to_screen_px(*v)[1])
                .fold(f32::NEG_INFINITY, f32::max);
            assert!(
                min_y16 >= top_header_16 && max_y16 <= 1034.0,
                "16:9 slow-mo zoom={zoom:.4} breached HUD (min_y={min_y16:.1}, max_y={max_y16:.1})"
            );
        }
    }

    Ok(())
}

#[test]
fn match17_cinematic_ko_preserves_golden_hash_exact_audio_samples_and_export_summary()
-> Result<(), Box<dyn std::error::Error>> {
    // 1. Match 17 Chamfered + Bouncy Season 2 golden hash must remain 100% bit-identical.
    let mut cfg = build_duel_match(48_351, "demon_katana", "dragon_slayer")?;
    cfg.rules.ultimates_enabled = true;
    let (hash, timeline) = plan_match_hitstop(&cfg, 48_351, None, Some(0.25), Some(1.4))?;
    assert_eq!(
        hash,
        "b26bc776d56f81c75a66af751439cf7043b0ab6464a1f726e82137f930904fa0"
    );
    assert_eq!(timeline.stats.ko_events, 1);
    assert!(
        timeline.stats.slowmo_frames >= 3,
        "Match 17 must have slow-mo lead-in frames before KO, got {:?}",
        timeline.stats
    );
    assert_eq!(
        timeline.stats.expanded_output_frames,
        timeline.stats.base_output_frames
            + timeline.stats.extra_freeze_frames
            + timeline.stats.slowmo_extra_frames
    );
    // Inspect real Match 17 pre-KO omega & WinnerFollowThrough metrics for deterministic verification.
    let mut m17_world = SimulationWorld::try_new(&cfg)?;
    let mut prev_s = m17_world.snapshot();
    let mut last_omega: std::collections::BTreeMap<String, f32> = std::collections::BTreeMap::new();
    let mut ko_snap_opt = None;
    for _ in 0..3_600_u64 {
        let s = m17_world.step_tick();
        if prev_s.hit_stop_ticks == 0 {
            for b in &s.bodies {
                if !b.eliminated
                    && let Some(pb) = prev_s.bodies.iter().find(|x| x.id == b.id && !x.eliminated)
                {
                    let d = shortest_arc_delta(pb.weapon_angle, b.weapon_angle);
                    if d.abs() > 1e-4 {
                        last_omega.insert(b.id.clone(), d / FIXED_DT);
                    }
                }
            }
        }
        if s.stats.is_finished {
            ko_snap_opt = Some(s);
            break;
        }
        prev_s = s;
    }
    let m17_ko = ko_snap_opt.ok_or("Match 17 must finish in KO")?;
    let m17_winner = m17_ko.stats.winner_id.as_deref().unwrap_or("");
    let m17_omega = last_omega.get(m17_winner).copied();
    let m17_bounds = ArenaInteriorBounds::from_arena(&cfg.arena, &m17_ko);
    let m17_ft = WinnerFollowThrough::new(&m17_ko, &cfg.contestants, m17_bounds, m17_omega, 85)
        .ok_or("expected Match 17 follow-through")?;
    assert!((210.0..=360.0).contains(&m17_ft.total_arc_deg()));
    println!(
        "MATCH17_CINEMATIC_KO: winner={m17_winner} omega={m17_omega:?} slowmo_lead_ticks={} slowmo_frames={} slowmo_extra={} ko_shatter_frame={:?} output_frames={} ft_frames={} ft_secs={:.2} ft_arc_deg={:.1}",
        timeline.stats.slowmo_lead_ticks,
        timeline.stats.slowmo_frames,
        timeline.stats.slowmo_extra_frames,
        timeline.ko_shatter_frame,
        timeline.output_frames,
        m17_ft.follow_through_frames(),
        m17_ft.duration_secs(),
        m17_ft.total_arc_deg()
    );

    // Exact audio & announcer sample count = output_frames * 800 (0.000 ms drift).
    let expected_samples = usize::try_from(timeline.output_frames)? * SAMPLES_PER_TICK;
    let audio = AudioTrack::new(timeline.output_frames);
    assert_eq!(audio.total_sample_frames(), expected_samples);
    let ann = AnnouncerTrack::assemble(
        Path::new("nonexistent_voice_bank_ok"),
        &AnnouncerSpec {
            total_frames: timeline.output_frames,
            left_id: None,
            left_fallback_id: None,
            right_id: None,
            right_fallback_id: None,
            winner_id: Some(String::from("demon_katana")),
            winner_fallback_id: None,
            ko_tick: timeline.ko_shatter_frame,
            intro_mode: MatchIntroAnnouncer::Disabled,
            ..AnnouncerSpec::default()
        },
    );
    assert_eq!(ann.total_sample_frames(), expected_samples);

    // 2. End-to-end fast quick-KO export verifies ExportSummary slow-mo & follow-through telemetry
    //    and non-melee ranged projectile KO safety.
    let mut ranged = build_duel_match(48_351, "titan_bow", "arcane_wand")?;
    for c in &mut ranged.contestants {
        c.weapon.base_hp = 18.0;
    }
    let out_dir =
        std::env::temp_dir().join(format!("sim_render_cinematic_ko_{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    let mut opts = ExportOptions::new(AspectRatio::Vertical9x16, out_dir.join("ranged_ko.mp4"));
    opts.post_ko_secs = Some(1.4);
    opts.max_ticks = Some(400);
    let summary = export_match_to_mp4(&ranged, 48_351, &opts)?;
    assert!(
        summary.winner_id.is_some(),
        "quick 18 HP ranged match must end in KO"
    );
    assert!(
        summary.slowmo_lead_frames >= 3,
        "ExportSummary must report slow-mo lead-in frames, got {}",
        summary.slowmo_lead_frames
    );
    assert!(
        summary.follow_through_frames >= 36,
        "ExportSummary must report follow-through frames, got {}",
        summary.follow_through_frames
    );
    assert!(
        summary.follow_through_duration_secs >= 0.55
            && summary.follow_through_duration_secs <= 0.85,
        "follow-through duration must be ~0.60-0.80s, got {:.3}s",
        summary.follow_through_duration_secs
    );
    assert!(
        (210.0..=360.0).contains(&summary.follow_through_arc_deg),
        "follow-through arc must be 210..=360 deg, got {:.1}°",
        summary.follow_through_arc_deg
    );
    let _ = fs::remove_dir_all(&out_dir);

    // Verify shortest_arc_delta wraps symmetrically over full TAU multiples.
    assert!((shortest_arc_delta(0.0, TAU) - 0.0).abs() < 1e-5);

    Ok(())
}

#[test]
fn season2_heal_popup_wall_slam_ko_arcane_radius_interp_and_giant_weapon_scaling()
-> Result<(), Box<dyn std::error::Error>> {
    use sim_core::WeaponArchetype;
    use sim_render::fx::CalloutKind;
    use sim_render::scene::weapon_visual_half_thickness;

    // 1. Giant weapon visual half-thickness scales proportionally for HeavyCrush & Shield only.
    assert!(
        weapon_visual_half_thickness(WeaponArchetype::HeavyCrush, 0.28, 2.25)
            > weapon_visual_half_thickness(WeaponArchetype::HeavyCrush, 0.28, 1.0) * 2.2
    );
    assert!(
        weapon_visual_half_thickness(WeaponArchetype::Shield, 0.42, 2.10)
            > weapon_visual_half_thickness(WeaponArchetype::Shield, 0.42, 1.0) * 2.0
    );
    assert!(
        (weapon_visual_half_thickness(WeaponArchetype::Spear, 0.15, 2.15)
            - weapon_visual_half_thickness(WeaponArchetype::Spear, 0.15, 1.0))
        .abs()
            <= 1e-5
    );

    // 2. SimEvent::Healed spawns exactly one CalloutKind::Heal (+12) and never duplicates during slow-mo.
    let cfg_g = build_duel_match(48_243, "colosseum_gladius", "dragon_slayer")?;
    let mut prev = SimulationWorld::try_new(&cfg_g)?.snapshot();
    prev.tick = 100;
    prev.events.push(SimEvent::Healed {
        tick: 100,
        runner_id: String::from("colosseum_gladius"),
        amount: 12.0,
        position: [-1.0, 0.0],
    });
    prev.projectiles.push(ProjectileState {
        id: 1,
        owner_id: String::from("arcane_wand"),
        kind: ProjectileKind::ArcaneOrb,
        x: 0.0,
        y: 0.0,
        vx: 10.0,
        vy: 0.0,
        radius: 0.28,
        damage: 4.2,
        ttl_ticks: 100,
        remaining_bounces: 3,
        bounce_count: 0,
    });
    let mut next = prev.clone();
    next.tick = 101;
    next.events.clear();
    next.projectiles[0].x = 0.2;
    next.projectiles[0].radius = 0.28 * 1.08;
    next.projectiles[0].bounce_count = 1;

    let mut fx = FxState::default();
    fx.update_with_contestants(&prev, &cfg_g.contestants);
    assert_eq!(
        fx.callouts
            .iter()
            .filter(|c| c.kind == CalloutKind::Heal && c.text == "+12")
            .count(),
        1,
        "Healed event must spawn exactly one green +12 heal callout"
    );

    // Interpolated slow-mo subframes must interpolate ArcaneOrb radius smoothly and emit ZERO extra heal popups.
    let sub1 = interpolate_snapshot(&prev, &next, 1.0 / 3.0);
    let sub2 = interpolate_snapshot(&prev, &next, 2.0 / 3.0);
    assert!(sub1.events.is_empty() && sub2.events.is_empty());
    assert!(
        sub1.projectiles[0].radius > prev.projectiles[0].radius
            && sub2.projectiles[0].radius > sub1.projectiles[0].radius
            && sub2.projectiles[0].radius < next.projectiles[0].radius,
        "ArcaneOrb radius must interpolate smoothly across slow-mo subframes"
    );
    fx.step_slowmo_subframe(&sub1, 3, 1.01);
    fx.step_slowmo_subframe(&sub2, 3, 1.02);
    assert_eq!(
        fx.callouts
            .iter()
            .filter(|c| c.kind == CalloutKind::Heal)
            .count(),
        1,
        "slow-mo subframes must never duplicate floating heal popups"
    );

    // 3. Wall-Slam KO triggers HitstopTier::Ko + WinnerFollowThrough + exact 0.000 ms audio sync.
    let cfg_s = build_duel_match(48_243, "aegis_shield", "titan_bow")?;
    let base_s = SimulationWorld::try_new(&cfg_s)?.snapshot();
    let mut snaps = Vec::new();
    for i in 0..16_u64 {
        let mut s = base_s.clone();
        s.tick = i;
        s.elapsed_secs = (i as f32) * FIXED_DT;
        if i == 15 {
            s.stats.is_finished = true;
            s.stats.winner_id = Some(String::from("aegis_shield"));
            for b in &mut s.bodies {
                if b.id == "titan_bow" {
                    b.eliminated = true;
                    b.hp = 0.0;
                }
            }
            s.events.push(SimEvent::WallSlam {
                tick: 15,
                attacker_id: String::from("aegis_shield"),
                defender_id: String::from("titan_bow"),
                damage: 13.0,
                position: [5.0, 0.0],
            });
            s.events.push(SimEvent::Eliminated {
                tick: 15,
                runner_id: String::from("titan_bow"),
                killer_id: Some(String::from("aegis_shield")),
                position: [5.0, 0.0],
            });
        }
        snaps.push(s);
    }
    let tl = build_expanded_timeline(&snaps, 0, Some(15));
    let ko_entry = tl
        .entry_for_sim_index(15)
        .ok_or("missing wall-slam ko entry")?;
    assert_eq!(ko_entry.trigger.tier, HitstopTier::Ko);
    assert_eq!(
        ko_entry.trigger.attacker_id.as_deref(),
        Some("aegis_shield")
    );
    assert_eq!(ko_entry.extra_holds, KO_HITSTOP_FRAMES);

    let bounds = ArenaInteriorBounds::from_arena(&cfg_s.arena, &snaps[15]);
    let ft = WinnerFollowThrough::new(&snaps[15], &cfg_s.contestants, bounds, Some(-7.5), 84)
        .ok_or("Wall-Slam KO must still initialize WinnerFollowThrough")?;
    assert!((210.0..=360.0).contains(&ft.total_arc_deg()));

    let mut track = AudioTrack::for_match(tl.output_frames, 48_243, &cfg_s.contestants);
    track.mix_frame_events_with_tier(
        ko_entry.start_render_frame,
        &snaps[15].events[0..1],
        6.0,
        HitstopTier::Ko,
    );
    track.mix_frame_events_with_tier(
        tl.ko_shatter_frame.ok_or("ko_shatter_frame")?,
        &snaps[15].events[1..2],
        6.0,
        HitstopTier::None,
    );
    assert_eq!(
        track.total_sample_frames(),
        usize::try_from(tl.output_frames)? * SAMPLES_PER_TICK
    );
    assert!(
        track.samples().iter().any(|s| s.abs() > 0.05),
        "Wall-Slam KO audio track must contain non-silent impact & KO finish"
    );

    Ok(())
}
