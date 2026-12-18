//! TDD & regression tests for Phase 3 (`sim-render` only):
//! - Vivid cel-enamel 8-weapon orb palette (luminance, saturation, hue separation, custom fallback, mirror shift)
//! - Tiered deterministic hitstop timeline expansion, same-tick coalescing, `sim-core` dedup, KO pre-shatter split
//! - Victim-only micro-jitter & 2–3 frame solid ivory impact flash
//! - 9:16 & 16:9 HUD clearance under simultaneous max `shake + camera_punch + micro_zoom`
//! - Exact `output_frames * 800` audio sync (`0.000 ms` drift) & Match 17 bit-identical hash
//! - Slender curved `demon_katana` visual proportion & extended slash trail

#![allow(
    clippy::indexing_slicing,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use std::collections::BTreeMap;

use sim_core::{
    ArenaPreset, ContestantConfig, PhysicsProfile, RenderSnapshot, SimEvent, SimulationWorld,
    WeaponArchetype, build_duel_match, build_duel_match_with_arena, chamfered_square_inner_params,
    chamfered_square_world_vertices, starter_weapon_catalog,
};
use sim_render::hitstop::{
    HEAVY_HIT_DAMAGE, HEAVY_HIT_REL_SPEED, HitstopTier, build_expanded_timeline,
    classify_tick_hitstop, plan_match_hitstop,
};
use sim_render::palette::{
    LinearColor, ORB_CORE_BLACK, orb_palette_for_weapon, orb_palette_from_hex,
    resolve_contestant_orb_palettes, starter_orb_palette_table,
};
use sim_render::scene::{ULTIMATE_BANNER_Y_16X9, weapon_visual_length};
use sim_render::{
    AnnouncerSpec, AnnouncerTrack, AspectRatio, AudioTrack, Camera2D, FxState, OffscreenRenderer,
    RenderConfig, RenderTheme, SAMPLES_PER_TICK,
};

fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn linear_to_hsv_and_luma(col: LinearColor) -> (f32, f32, f32, f32) {
    let r = linear_to_srgb(col[0]);
    let g = linear_to_srgb(col[1]);
    let b = linear_to_srgb(col[2]);
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    let hue = if delta <= 1e-6 {
        0.0
    } else if (max - r).abs() <= 1e-6 {
        60.0 * (((g - b) / delta).rem_euclid(6.0))
    } else if (max - g).abs() <= 1e-6 {
        60.0 * (((b - r) / delta) + 2.0)
    } else {
        60.0 * (((r - g) / delta) + 4.0)
    };
    let sat = if max <= 1e-6 { 0.0 } else { delta / max };
    let luma = 0.2126 * col[0] + 0.7152 * col[1] + 0.0722 * col[2];
    (hue, sat, max, luma)
}

fn hue_distance_deg(a: f32, b: f32) -> f32 {
    let diff = (a - b).abs().rem_euclid(360.0);
    diff.min(360.0 - diff)
}

fn srgb_rgb(col: LinearColor) -> [u8; 3] {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    [
        (linear_to_srgb(col[0]) * 255.0).round() as u8,
        (linear_to_srgb(col[1]) * 255.0).round() as u8,
        (linear_to_srgb(col[2]) * 255.0).round() as u8,
    ]
}

#[test]
fn starter_orb_palette_is_vivid_high_contrast_and_distinct_across_all_pairs()
-> Result<(), Box<dyn std::error::Error>> {
    let catalog = starter_weapon_catalog();
    let table = starter_orb_palette_table();
    assert_eq!(table.len(), 8, "all 8 starter weapons must have orb tokens");

    let mut entries = Vec::new();
    for weapon in &catalog {
        let pal = orb_palette_for_weapon(&weapon.id, &weapon.color_hex);
        let (h, s, v, luma) = linear_to_hsv_and_luma(pal.ring);
        assert!(
            v >= 0.88 && s >= 0.58 && luma >= 0.18,
            "{} ring must be vivid & luminous (h={h:.1}, s={s:.2}, v={v:.2}, L={luma:.3})",
            weapon.id
        );
        let (_, _, _, core_luma) = linear_to_hsv_and_luma(ORB_CORE_BLACK);
        let contrast_vs_core = (luma + 0.05) / (core_luma + 0.05);
        assert!(
            contrast_vs_core >= 4.2,
            "{} ring must have high contrast vs black core (ratio={contrast_vs_core:.2})",
            weapon.id
        );
        entries.push((weapon.id.as_str(), h, pal));
    }

    // Verify all 28 unique pairs have at least 30° hue separation.
    for i in 0..entries.len() {
        for j in (i + 1)..entries.len() {
            let (id_a, ha, _) = entries[i];
            let (id_b, hb, _) = entries[j];
            let dist = hue_distance_deg(ha, hb);
            assert!(
                dist >= 30.0,
                "{id_a} ({ha:.1}°) vs {id_b} ({hb:.1}°) hue gap too small: {dist:.1}°"
            );
        }
    }

    // Check iconic Match 17 pair (demon_katana cyan vs dragon_slayer scarlet-orange).
    let katana = orb_palette_for_weapon("demon_katana", "#3D4F63");
    let slayer = orb_palette_for_weapon("dragon_slayer", "#9E3B2E");
    assert_eq!(katana.hex, "#38E4FF");
    assert_eq!(slayer.hex, "#FF4B33");
    let k_rgb = srgb_rgb(katana.ring);
    let s_rgb = srgb_rgb(slayer.ring);
    for (got, want) in k_rgb.into_iter().zip([0x38_u8, 0xE4, 0xFF]) {
        assert!(got.abs_diff(want) <= 5, "katana rgb {k_rgb:?} != #38E4FF");
    }
    for (got, want) in s_rgb.into_iter().zip([0xFF_u8, 0x4B, 0x33]) {
        assert!(got.abs_diff(want) <= 5, "slayer rgb {s_rgb:?} != #FF4B33");
    }

    // Custom/unknown weapon fallback deterministically lifts dull colors.
    let custom_a = orb_palette_from_hex("custom_blade", "#2B3036");
    let custom_b = orb_palette_from_hex("custom_blade", "#2B3036");
    assert_eq!(custom_a.ring, custom_b.ring);
    let (_, cs, cv, cl) = linear_to_hsv_and_luma(custom_a.ring);
    assert!(
        cv >= 0.90 && cs >= 0.65 && cl >= 0.20,
        "custom fallback must lift dull hex (s={cs:.2}, v={cv:.2}, L={cl:.3})"
    );

    // Mirror match shifts right-side fighter hue by >= 120° deterministically.
    let mirror = build_duel_match(101, "demon_katana", "demon_katana")?;
    let world = SimulationWorld::try_new(&mirror)?;
    let snap = world.snapshot();
    let ordered_ids: Vec<&str> = vec!["demon_katana_left", "demon_katana_right"];
    let map: BTreeMap<&str, &ContestantConfig> = mirror
        .contestants
        .iter()
        .map(|c| (c.id.as_str(), c))
        .collect();
    let resolved = resolve_contestant_orb_palettes(&ordered_ids, &map);
    assert_eq!(resolved.len(), snap.bodies.len());
    let (hl, _, _, _) = linear_to_hsv_and_luma(resolved["demon_katana_left"].ring);
    let (hr, sr, vr, _) = linear_to_hsv_and_luma(resolved["demon_katana_right"].ring);
    assert!(
        hue_distance_deg(hl, hr) >= 120.0 && sr >= 0.65 && vr >= 0.90,
        "mirror match right fighter must shift cleanly away (left={hl:.1}°, right={hr:.1}°, s={sr:.2}, v={vr:.2})"
    );

    Ok(())
}

#[test]
fn hitstop_tiers_coalesce_dedup_core_hold_and_split_ko_pre_shatter()
-> Result<(), Box<dyn std::error::Error>> {
    // Tier hierarchy & target ranges.
    assert!(HitstopTier::Parry.target_frames() >= 2 && HitstopTier::Parry.target_frames() <= 3);
    assert!(HitstopTier::Normal.target_frames() >= 3 && HitstopTier::Normal.target_frames() <= 4);
    assert!(HitstopTier::Heavy.target_frames() >= 5 && HitstopTier::Heavy.target_frames() <= 7);
    assert!(HitstopTier::Ko.target_frames() >= 10 && HitstopTier::Ko.target_frames() <= 14);
    assert!(HitstopTier::Parry.target_frames() <= HitstopTier::Normal.target_frames());
    assert!(HitstopTier::Normal.target_frames() < HitstopTier::Heavy.target_frames());
    assert!(HitstopTier::Heavy.target_frames() < HitstopTier::Ko.target_frames());

    let cfg = build_duel_match(48_351, "demon_katana", "dragon_slayer")?;
    let base = SimulationWorld::try_new(&cfg)?.snapshot();

    let mut snap_parry = base.clone();
    snap_parry.tick = 10;
    snap_parry.hit_stop_ticks = 2;
    snap_parry.events.push(SimEvent::Parry {
        tick: 10,
        first_id: String::from("demon_katana"),
        second_id: String::from("dragon_slayer"),
        position: [0.0, 0.0],
        impact_speed: 14.0,
    });
    assert_eq!(
        classify_tick_hitstop(Some(&base), &snap_parry).tier,
        HitstopTier::Parry
    );

    // Normal hit (below heavy damage, no ult, moderate speed).
    let mut snap_norm = base.clone();
    snap_norm.tick = 11;
    snap_norm.hit_stop_ticks = 0;
    snap_norm.events.push(SimEvent::Impact {
        tick: 11,
        attacker_id: String::from("demon_katana"),
        defender_id: String::from("dragon_slayer"),
        damage: 9.0,
        position: [0.2, 0.0],
    });
    assert_eq!(
        classify_tick_hitstop(Some(&base), &snap_norm).tier,
        HitstopTier::Normal
    );

    // Heavy hit via damage, attacker ult, and high relative speed.
    let mut snap_heavy_dmg = snap_norm.clone();
    snap_heavy_dmg.events = vec![SimEvent::Impact {
        tick: 12,
        attacker_id: String::from("dragon_slayer"),
        defender_id: String::from("demon_katana"),
        damage: HEAVY_HIT_DAMAGE,
        position: [0.0, 0.0],
    }];
    assert_eq!(
        classify_tick_hitstop(Some(&base), &snap_heavy_dmg).tier,
        HitstopTier::Heavy
    );

    let mut snap_heavy_ult = snap_norm.clone();
    snap_heavy_ult
        .bodies
        .iter_mut()
        .find(|b| b.id == "demon_katana")
        .unwrap()
        .ultimate_active_ticks = 30;
    assert_eq!(
        classify_tick_hitstop(Some(&base), &snap_heavy_ult).tier,
        HitstopTier::Heavy
    );

    let mut prev_fast = base.clone();
    prev_fast
        .bodies
        .iter_mut()
        .find(|b| b.id == "demon_katana")
        .unwrap()
        .velocity = [HEAVY_HIT_REL_SPEED * 0.6, 0.0];
    prev_fast
        .bodies
        .iter_mut()
        .find(|b| b.id == "dragon_slayer")
        .unwrap()
        .velocity = [-HEAVY_HIT_REL_SPEED * 0.6, 0.0];
    assert_eq!(
        classify_tick_hitstop(Some(&prev_fast), &snap_norm).tier,
        HitstopTier::Heavy
    );

    // Same-tick coalescing: Parry + Normal + Heavy + KO -> KO (max, never summed).
    let mut snap_ko = snap_heavy_dmg.clone();
    snap_ko.tick = 15;
    snap_ko.hit_stop_ticks = 2;
    snap_ko.events.push(SimEvent::Parry {
        tick: 15,
        first_id: String::from("demon_katana"),
        second_id: String::from("dragon_slayer"),
        position: [0.0, 0.0],
        impact_speed: 12.0,
    });
    snap_ko.events.push(SimEvent::Eliminated {
        tick: 15,
        runner_id: String::from("demon_katana"),
        killer_id: Some(String::from("dragon_slayer")),
        position: [0.0, 0.0],
    });
    snap_ko.stats.is_finished = true;
    let ko_trigger = classify_tick_hitstop(Some(&base), &snap_ko);
    assert_eq!(ko_trigger.tier, HitstopTier::Ko);
    assert_eq!(ko_trigger.victim_id.as_deref(), Some("demon_katana"));

    // Build expanded timeline from 4 ticks: [base, snap_parry(core=2), snap_norm(core=0), snap_ko(core=2)].
    let ticks: Vec<RenderSnapshot> = vec![
        base.clone(),
        snap_parry.clone(),
        snap_norm.clone(),
        snap_ko.clone(),
    ];
    let timeline = build_expanded_timeline(&ticks, 0, Some(3));
    let parry_extra = u64::from(HitstopTier::Parry.target_frames().saturating_sub(2));
    let norm_extra = u64::from(HitstopTier::Normal.target_frames());
    let ko_extra = u64::from(HitstopTier::Ko.target_frames());
    assert_eq!(
        timeline.stats.extra_freeze_frames,
        parry_extra + norm_extra + ko_extra
    );
    assert_eq!(
        timeline.output_frames,
        4 + parry_extra + norm_extra + ko_extra
    );
    assert_eq!(timeline.stats.parry_events, 1);
    assert_eq!(timeline.stats.normal_hit_events, 1);
    assert_eq!(timeline.stats.heavy_hit_events, 0);
    assert_eq!(timeline.stats.ko_events, 1);

    // KO shatter frame must be strictly after `ko_extra` pre-shatter hold frames.
    let ko_entry = timeline.entry_for_sim_index(3).unwrap();
    assert!(ko_entry.is_ko_split);
    assert_eq!(ko_entry.extra_holds, HitstopTier::Ko.target_frames());
    assert_eq!(
        timeline.ko_shatter_frame,
        Some(ko_entry.start_render_frame + ko_extra)
    );
    assert_eq!(
        ko_entry.start_render_frame + ko_extra + 1,
        timeline.output_frames
    );

    // Audio & announcer sample counts match `output_frames * 800` exactly.
    let audio = AudioTrack::new(timeline.output_frames);
    assert_eq!(
        audio.total_sample_frames(),
        usize::try_from(timeline.output_frames)? * SAMPLES_PER_TICK
    );
    let ann = AnnouncerTrack::assemble(
        std::path::Path::new("nonexistent_dir_ok"),
        &AnnouncerSpec {
            total_frames: timeline.output_frames,
            left_id: None,
            left_fallback_id: None,
            right_id: None,
            right_fallback_id: None,
            winner_id: Some(String::from("dragon_slayer")),
            winner_fallback_id: None,
            ko_tick: timeline.ko_shatter_frame,
            intro_mode: sim_render::MatchIntroAnnouncer::Disabled,
        },
    );
    assert_eq!(
        ann.samples().len(),
        usize::try_from(timeline.output_frames)? * SAMPLES_PER_TICK * 2
    );

    Ok(())
}

#[test]
fn victim_jitters_and_flashes_solid_ivory_while_attacker_stays_locked()
-> Result<(), Box<dyn std::error::Error>> {
    let cfg = build_duel_match(48_351, "demon_katana", "dragon_slayer")?;
    let mut snap = SimulationWorld::try_new(&cfg)?.snapshot();
    snap.tick = 40;
    for body in &mut snap.bodies {
        body.velocity = [0.0, 0.0];
        body.weapon_angle = std::f32::consts::FRAC_PI_2;
        if body.id == "demon_katana" {
            body.position = [-2.6, 0.0];
        } else {
            body.position = [2.6, 0.0];
        }
    }

    let render_cfg =
        RenderConfig::new(AspectRatio::Vertical9x16).with_theme(RenderTheme::Colosseum);
    let (w, h) = render_cfg.dimensions();
    let stride = usize::try_from(w)?;
    let cam = Camera2D::fit_arena(render_cfg, &cfg.arena);
    let mut renderer = OffscreenRenderer::try_new(render_cfg)?;

    let mut fx_idle = FxState::default();
    fx_idle.update_with_contestants(&snap, &cfg.contestants);
    let f_idle = renderer
        .render_frame(&cfg.arena, &cfg.contestants, &snap, &fx_idle)?
        .to_vec();

    // Trigger Normal impact on dragon_slayer.
    let mut snap_hit = snap.clone();
    snap_hit.events.push(SimEvent::Impact {
        tick: 40,
        attacker_id: String::from("demon_katana"),
        defender_id: String::from("dragon_slayer"),
        damage: 9.0,
        position: [1.8, 0.0],
    });
    let trigger = classify_tick_hitstop(Some(&snap), &snap_hit);
    assert_eq!(trigger.tier, HitstopTier::Normal);

    let mut fx = FxState::default();
    fx.update_with_contestants(&snap, &cfg.contestants);
    fx.update_with_contestants_and_hitstop(&snap_hit, &cfg.contestants, trigger);

    // Frame 0: solid ivory flash active & jitter non-zero on victim, zero on attacker.
    assert!(fx.is_hitstop_active());
    assert_eq!(fx.victim_jitter_px("demon_katana"), [0.0, 0.0]);
    let j0 = fx.victim_jitter_px("dragon_slayer");
    assert!(
        j0[0].hypot(j0[1]) >= 2.0,
        "victim must jitter on frame 0: {j0:?}"
    );

    let f0 = renderer
        .render_frame(&cfg.arena, &cfg.contestants, &snap_hit, &fx)?
        .to_vec();
    let count_ivory = |buf: &[u8], fx_state: &FxState, world_c: [f32; 2], r_m: f32| -> usize {
        let mut cam_fx = cam;
        cam_fx.apply_impact_camera(
            40,
            fx_state.shake_intensity,
            fx_state.camera_punch_px,
            fx_state.camera_zoom_mult,
            fx_state.is_hitstop_active(),
            &cfg.arena,
            false,
        );
        let c = cam_fx.world_to_screen_px(world_c);
        let r = cam_fx.meters_to_px(r_m) as isize;
        let mut n = 0_usize;
        for dy in -r..=r {
            for dx in -r..=r {
                let x = (c[0].round() as isize + dx).clamp(0, stride as isize - 1) as usize;
                let y = (c[1].round() as isize + dy).clamp(0, h as isize - 1) as usize;
                let i = (y * stride + x) * 4;
                if buf[i] >= 245 && buf[i + 1] >= 240 && buf[i + 2] >= 225 {
                    n += 1;
                }
            }
        }
        n
    };
    let ivory_f0 = count_ivory(&f0, &fx, [2.6, 0.0], 0.65);
    assert!(
        ivory_f0 > 1_200,
        "victim ball must flash solid ivory on hitstop frame 0 (found {ivory_f0} px)"
    );

    // Attacker ball pixels (`[-2.6, 0.0]`) stay strictly locked between hitstop frame 0 and frame 1.
    let attacker_patch = |buf: &[u8], fx_state: &FxState| -> Vec<u8> {
        let mut cam_fx = cam;
        cam_fx.apply_impact_camera(
            40,
            fx_state.shake_intensity,
            fx_state.camera_punch_px,
            fx_state.camera_zoom_mult,
            fx_state.is_hitstop_active(),
            &cfg.arena,
            false,
        );
        let c = cam_fx.world_to_screen_px([-2.6, 0.0]);
        let r = cam_fx.meters_to_px(0.55) as isize;
        let mut out = Vec::new();
        for dy in -r..=r {
            for dx in -r..=r {
                let x = (c[0].round() as isize + dx).clamp(0, stride as isize - 1) as usize;
                let y = (c[1].round() as isize + dy).clamp(0, h as isize - 1) as usize;
                let i = (y * stride + x) * 4;
                out.extend_from_slice(&buf[i..i + 3]);
            }
        }
        out
    };
    let att_f0 = attacker_patch(&f0, &fx);

    // Frame 1 hold: jitter flips/changes deterministically, flash still active, attacker locked.
    fx.step_hitstop_hold();
    let j1 = fx.victim_jitter_px("dragon_slayer");
    assert_ne!(j0, j1, "victim jitter must oscillate across hitstop frames");
    let f1 = renderer
        .render_frame(&cfg.arena, &cfg.contestants, &snap_hit, &fx)?
        .to_vec();
    let ivory_f1 = count_ivory(&f1, &fx, [2.6, 0.0], 0.65);
    assert!(
        ivory_f1 > 1_200,
        "victim ball must stay solid ivory on hitstop frame 1 (found {ivory_f1} px)"
    );
    assert_eq!(
        att_f0,
        attacker_patch(&f1, &fx),
        "attacker orb must remain locked during hitstop while victim jitters"
    );

    // Frame 2 hold (Normal flash is 2 frames): solid flash ended -> back to vivid ring + black core.
    fx.step_hitstop_hold();
    let f2 = renderer
        .render_frame(&cfg.arena, &cfg.contestants, &snap_hit, &fx)?
        .to_vec();
    let ivory_f2 = count_ivory(&f2, &fx, [2.6, 0.0], 0.65);
    assert!(
        ivory_f2 < ivory_f0 / 3,
        "solid ivory flash must end by frame 2 for Normal hit (f0={ivory_f0}, f2={ivory_f2})"
    );
    assert_ne!(f0, f_idle);

    Ok(())
}

#[test]
fn impact_camera_punch_and_micro_zoom_respect_hud_clearance_in_9x16_and_16x9()
-> Result<(), Box<dyn std::error::Error>> {
    let cfg = build_duel_match(48_351, "demon_katana", "dragon_slayer")?;
    let (hh, hc) = chamfered_square_inner_params(6.0, 2.0, -0.18);
    let halo_verts = chamfered_square_world_vertices([0.0, 0.0], 0.0, hh, hc);

    // 9:16: check across extreme upward/downward punches, max KO micro-zoom (1.025x), max shake (1.0).
    let cfg9 = RenderConfig::new(AspectRatio::Vertical9x16).with_theme(RenderTheme::Colosseum);
    for punch_y in [-8.0_f32, 0.0, 8.0] {
        for tick in 0..120_u64 {
            let mut cam = Camera2D::fit_arena(cfg9, &cfg.arena);
            cam.apply_impact_camera(tick, 1.0, [0.0, punch_y], 1.025, false, &cfg.arena, false);
            let min_y = halo_verts
                .iter()
                .map(|v| cam.world_to_screen_px(*v)[1])
                .fold(f32::INFINITY, f32::min);
            let max_y = halo_verts
                .iter()
                .map(|v| cam.world_to_screen_px(*v)[1])
                .fold(f32::NEG_INFINITY, f32::max);
            assert!(
                min_y >= 514.0 && max_y <= 1402.0,
                "9:16 arena halo breached HUD under punch_y={punch_y}, tick={tick}: min_y={min_y:.1}, max_y={max_y:.1}"
            );
        }
    }

    // 16:9 tournament banner layout: clear top header (`y = 142`) and bottom footer (`y = 1036`).
    let cfg16 = RenderConfig::new(AspectRatio::Widescreen16x9).with_theme(RenderTheme::Colosseum);
    let top_header_y = ULTIMATE_BANNER_Y_16X9 + 28.0; // header strip bottom (~142..148)
    for punch_y in [-8.0_f32, 0.0, 8.0] {
        for tick in 0..120_u64 {
            let mut cam = Camera2D::fit_arena_with_banner(cfg16, &cfg.arena);
            cam.apply_impact_camera(tick, 1.0, [0.0, punch_y], 1.025, false, &cfg.arena, true);
            let min_y = halo_verts
                .iter()
                .map(|v| cam.world_to_screen_px(*v)[1])
                .fold(f32::INFINITY, f32::min);
            let max_y = halo_verts
                .iter()
                .map(|v| cam.world_to_screen_px(*v)[1])
                .fold(f32::NEG_INFINITY, f32::max);
            assert!(
                min_y >= top_header_y && max_y <= 1034.0,
                "16:9 arena halo breached HUD under punch_y={punch_y}, tick={tick}: min_y={min_y:.1}, max_y={max_y:.1}"
            );
        }
    }

    Ok(())
}

#[test]
fn demon_katana_visual_is_slender_curved_and_extends_past_old_dagger_length()
-> Result<(), Box<dyn std::error::Error>> {
    let vis_len = weapon_visual_length(WeaponArchetype::RapidSlash, 1.60, 1.0);
    assert!(
        vis_len > 1.60 * 1.15 && vis_len <= 1.60 * 1.30,
        "katana visual length should extend sleekly beyond 1.60m hitbox, got {vis_len:.3}m"
    );
    // Other weapons remain 1:1 with hitbox.
    assert!((weapon_visual_length(WeaponArchetype::HeavyCrush, 1.80, 1.0) - 1.80).abs() < 1e-6);

    let cfg = build_duel_match(48_351, "demon_katana", "dragon_slayer")?;
    let mut snap = SimulationWorld::try_new(&cfg)?.snapshot();
    let mut fx = FxState::default();
    for body in &mut snap.bodies {
        if body.id == "demon_katana" {
            body.position = [-1.5, 0.0];
            body.velocity = [0.0, 0.0];
            body.weapon_angle = 0.0;
        } else {
            body.eliminated = true;
            body.hp = 0.0;
        }
    }
    fx.update_with_contestants(&snap, &cfg.contestants);

    let render_cfg =
        RenderConfig::new(AspectRatio::Vertical9x16).with_theme(RenderTheme::Colosseum);
    let (w, h) = render_cfg.dimensions();
    let stride = usize::try_from(w)?;
    let cam = Camera2D::fit_arena(render_cfg, &cfg.arena);
    let mut renderer = OffscreenRenderer::try_new(render_cfg)?;
    let rgba = renderer
        .render_frame(&cfg.arena, &cfg.contestants, &snap, &fx)?
        .to_vec();

    let is_blade_px = |wx: f32, wy: f32| -> bool {
        let px = cam.world_to_screen_px([wx, wy]);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let x = (px[0].round() as usize).min(stride - 1);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let y = (px[1].round() as usize).min(usize::try_from(h).unwrap_or(1) - 1);
        let i = (y * stride + x) * 4;
        let [r, g, b] = [rgba[i], rgba[i + 1], rgba[i + 2]];
        // Dark ink outline, bright steel/ivory edge, or vivid cyan spine (none are warm stone `#C9B99F`).
        let is_ink = r <= 48 && g <= 45 && b <= 42;
        let is_steel = r >= 210 && g >= 210 && b >= 215;
        let is_cyan = b >= 180 && g >= 160 && b > r.saturating_add(80);
        is_ink || is_steel || is_cyan
    };

    // Beyond old 2.15m tip (`-1.5 + 2.28 = +0.78`), new slender curved blade must still be present.
    let mut hit_past_old_tip = false;
    for step in -20_i32..=40 {
        let wy = (step as f32) * 0.01;
        if is_blade_px(-1.5 + 0.55 + vis_len - 0.14, wy) {
            hit_past_old_tip = true;
            break;
        }
    }
    assert!(
        hit_past_old_tip,
        "new katana blade must extend visibly near new visual tip ({:.2}m)",
        0.55 + vis_len
    );

    // Mid-blade silhouette thickness (including ink outline) must be genuinely slender (< 0.22 m).
    let mid_x = -1.5 + 1.55;
    let mut count_y = 0_usize;
    for step in -30_i32..=50 {
        let wy = (step as f32) * 0.01;
        if is_blade_px(mid_x, wy) {
            count_y += 1;
        }
    }
    let thick_m = (count_y as f32) * 0.01;
    assert!(
        (0.08..=0.22).contains(&thick_m),
        "katana mid-blade thickness should be slender (0.08..=0.22 m), got {thick_m:.3} m"
    );

    // Slash trail after a quick swing must also extend past the old 2.15 m tip (at r = 2.30 m).
    let mut snap_swing = snap.clone();
    snap_swing.tick = 2;
    for angle in [-0.35_f32, -0.18, 0.0] {
        snap_swing
            .bodies
            .iter_mut()
            .find(|b| b.id == "demon_katana")
            .unwrap()
            .weapon_angle = angle;
        fx.update_with_contestants(&snap_swing, &cfg.contestants);
    }
    let rgba_trail = renderer
        .render_frame(&cfg.arena, &cfg.contestants, &snap_swing, &fx)?
        .to_vec();
    let trail_angle = -0.12_f32;
    let trail_r = 2.30_f32; // strictly between old 2.15 m tip and new 2.47 m visual tip
    let tpt = [
        -1.5 + trail_angle.cos() * trail_r,
        trail_angle.sin() * trail_r,
    ];
    let tpx = cam.world_to_screen_px(tpt);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let tx = (tpx[0].round() as usize).min(stride - 1);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let ty = (tpx[1].round() as usize).min(usize::try_from(h).unwrap_or(1) - 1);
    let ti = (ty * stride + tx) * 4;
    let [tr, _tg, tb] = [rgba_trail[ti], rgba_trail[ti + 1], rgba_trail[ti + 2]];
    let [sr, _sg, sb] = [rgba[ti], rgba[ti + 1], rgba[ti + 2]];
    assert!(
        tb > sb.saturating_add(12) || tr.abs_diff(sr) > 12,
        "katana slash trail must extend to the new visual tip (r=2.30m): before={sr},{sb} after={tr},{tb}"
    );

    Ok(())
}

#[test]
fn match_17_hitstop_plan_preserves_golden_hashes_and_reports_stats()
-> Result<(), Box<dyn std::error::Error>> {
    // Default Chamfered + Bouncy golden hash must remain 100% bit-identical.
    let mut cfg = build_duel_match(48_351, "demon_katana", "dragon_slayer")?;
    cfg.rules.ultimates_enabled = true;
    let (hash, timeline) = plan_match_hitstop(&cfg, 48_351, None, Some(0.25), Some(1.4))?;
    println!(
        "MATCH17_HITSTOP_STATS: {:?} ko_shatter_frame={:?}",
        timeline.stats, timeline.ko_shatter_frame
    );
    assert_eq!(
        hash,
        "04c66dcb63af8d3ef0a8358d29f3afe6ad8ce63ca6edd900479ded619ab20738"
    );
    assert_eq!(timeline.stats.ko_events, 1);
    assert!(timeline.stats.parry_events > 0);
    assert!(timeline.stats.normal_hit_events + timeline.stats.heavy_hit_events > 0);
    assert!(timeline.stats.extra_freeze_frames > 0);
    assert_eq!(
        timeline.stats.expanded_output_frames,
        timeline.stats.base_output_frames + timeline.stats.extra_freeze_frames
    );

    // Classic Decagon golden hash must also remain 100% bit-identical.
    let mut classic = build_duel_match_with_arena(
        48_351,
        "demon_katana",
        "dragon_slayer",
        ArenaPreset::Decagon,
    )?;
    classic.physics = PhysicsProfile::Classic;
    classic.rules.ultimates_enabled = true;
    let (classic_hash, _) = plan_match_hitstop(&classic, 48_351, None, None, None)?;
    assert_eq!(
        classic_hash,
        "1650a2ed0bb72664d48727563e92ff841990c36c7b9bd4864a0815ed3fd5b8ae"
    );

    Ok(())
}
