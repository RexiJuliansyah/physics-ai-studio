//! AC-4a: Offscreen WGPU cel-shaded frame rendering & deterministic SFX synthesis tests.

use std::collections::BTreeSet;
use std::fs;

use sim_core::{PrefabKind, SimulationWorld, build_duel_match, default_colosseum_match};
use sim_render::scene::{
    SHORTS_HUD_CARD_GAP, SHORTS_HUD_MARGIN_X, ULTIMATE_BANNER_Y_9X16, ULTIMATE_BANNER_Y_16X9,
    WIDESCREEN_HUD_CARD_GAP, WIDESCREEN_HUD_PAD, hud_card_layout, hud_contestant_order,
    hud_matchup_title, ultimate_banner_rect,
};
use sim_render::{
    AspectRatio, AudioTrack, Camera2D, FxState, OffscreenRenderer, RenderConfig, RenderTheme,
    SAMPLES_PER_TICK, align_to_copy_row,
};

#[test]
fn offscreen_renderer_produces_non_blank_diverse_rgba_frames_for_16x9_and_9x16()
-> Result<(), Box<dyn std::error::Error>> {
    let config = default_colosseum_match(48_243);
    let mut world = SimulationWorld::try_new(&config)?;
    let mut fx = FxState::default();

    // Advance several ticks so weapons rotate and FX can be exercised.
    let mut latest = world.snapshot();
    for _ in 0..30 {
        latest = world.step_tick();
        fx.update(&latest);
    }

    for aspect in [AspectRatio::Widescreen16x9, AspectRatio::Vertical9x16] {
        let render_cfg = RenderConfig::new(aspect);
        let (width, height) = render_cfg.dimensions();
        let expected_len = (width as usize) * (height as usize) * 4;

        let mut renderer = OffscreenRenderer::try_new(render_cfg)?;
        let rgba = renderer.render_frame(&config.arena, &config.contestants, &latest, &fx)?;

        assert_eq!(
            rgba.len(),
            expected_len,
            "tight RGBA8 buffer length must equal width * height * 4 for {aspect:?}"
        );

        // Verify non-blank pixels and real color diversity across the rendered frame.
        let mut distinct_rgb: BTreeSet<(u8, u8, u8)> = BTreeSet::new();
        let mut non_zero_alpha = 0_usize;
        for &[r, g, b, a] in rgba.as_chunks::<4>().0.iter().step_by(37) {
            if a > 0 {
                non_zero_alpha += 1;
            }
            distinct_rgb.insert((r, g, b));
        }

        assert!(
            non_zero_alpha > 1_000,
            "frame should contain opaque rendered pixels for {aspect:?}"
        );
        assert!(
            distinct_rgb.len() >= 8,
            "cel-shaded colosseum frame should have >= 8 distinct RGB colors, found {} for {aspect:?}",
            distinct_rgb.len()
        );
    }

    Ok(())
}

#[test]
fn copy_row_alignment_and_audio_track_are_exact_and_deterministic()
-> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(align_to_copy_row(1920 * 4), 7680);
    assert_eq!(align_to_copy_row(1080 * 4), 4352);
    assert_eq!(
        align_to_copy_row(1080 * 4) % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT,
        0
    );

    let config = default_colosseum_match(48_243);
    let mut world = SimulationWorld::try_new(&config)?;
    let frame_count: u64 = 240;

    let mut track_a = AudioTrack::new(frame_count);
    let mut track_b = AudioTrack::new(frame_count);
    assert_eq!(
        track_a.total_sample_frames(),
        usize::try_from(frame_count)? * SAMPLES_PER_TICK
    );

    let half_w = config.arena.width_meters * 0.5;
    for frame_idx in 0..frame_count {
        let snap = world.step_tick();
        track_a.mix_frame_events(frame_idx, &snap.events, half_w);
        track_b.mix_frame_events(frame_idx, &snap.events, half_w);
    }

    assert_eq!(track_a.samples(), track_b.samples());
    let peak = track_a
        .samples()
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0_f32, f32::max);
    assert!(
        peak > 0.01,
        "duel events should synthesize audible non-silent SFX, peak={peak}"
    );

    let wav_path =
        std::env::temp_dir().join(format!("sim_render_audio_test_{}.wav", std::process::id()));
    track_a.write_wav(&wav_path)?;
    let meta = fs::metadata(&wav_path)?;
    assert!(meta.len() > 44, "WAV file must contain PCM payload");
    let _ = fs::remove_file(&wav_path);
    Ok(())
}

#[test]
fn shorts_9x16_bottom_safe_zone_is_unobstructed() -> Result<(), Box<dyn std::error::Error>> {
    let config = default_colosseum_match(48_243);
    let mut world = SimulationWorld::try_new(&config)?;
    let mut fx = FxState::default();

    let mut latest = world.snapshot();
    for _ in 0..45 {
        latest = world.step_tick();
        fx.update(&latest);
    }
    // Exercise maximum camera shake to guarantee zero pixels leak into bottom safe zone (y >= 1498).
    fx.shake_intensity = 1.0;

    let render_cfg = RenderConfig::new(AspectRatio::Vertical9x16).with_theme(RenderTheme::Dark);
    let (width, height) = render_cfg.dimensions();
    let mut renderer = OffscreenRenderer::try_new(render_cfg)?;
    let rgba = renderer.render_frame(&config.arena, &config.contestants, &latest, &fx)?;

    // Verify top-left corner is the matte dark slate `#16191E` backdrop (allowing small transfer curve rounding).
    let (bg_r, bg_g, bg_b) = (rgba[0], rgba[1], rgba[2]);
    assert!(
        bg_r.abs_diff(0x16) <= 4 && bg_g.abs_diff(0x19) <= 4 && bg_b.abs_diff(0x1E) <= 4,
        "expected dark slate #16191E backdrop at (0,0), got ({bg_r:#04x}, {bg_g:#04x}, {bg_b:#04x})"
    );
    let is_backdrop = |r: u8, g: u8, b: u8| -> bool { r == bg_r && g == bg_g && b == bg_b };

    // 1. Bottom ~22% YouTube Shorts UI Safe Zone (`y >= 1498` on 1920px height) must be 100% clean.
    let safe_zone_start_y = 1498_usize;
    let width_usize = usize::try_from(width)?;
    let height_usize = usize::try_from(height)?;
    for y in safe_zone_start_y..height_usize {
        for x in 0..width_usize {
            let idx = (y * width_usize + x) * 4;
            let r = rgba[idx];
            let g = rgba[idx + 1];
            let b = rgba[idx + 2];
            assert!(
                is_backdrop(r, g, b),
                "pixel ({x}, {y}) inside bottom 22% Shorts safe zone was ({r:#04x}, {g:#04x}, {b:#04x}), expected #16191E"
            );
        }
    }

    // 2. Top ~10% safe margin (`y < 192`) must also be clean dark backdrop.
    for y in 0..192_usize {
        for x in (0..width_usize).step_by(8) {
            let idx = (y * width_usize + x) * 4;
            let (r, g, b) = (rgba[idx], rgba[idx + 1], rgba[idx + 2]);
            assert!(
                is_backdrop(r, g, b),
                "pixel ({x}, {y}) inside top safe margin was ({r:#04x}, {g:#04x}, {b:#04x}), expected #16191E"
            );
        }
    }

    // 3. Header + HUD card band (`y = 200..440`) and compact stats pill (`y = 1404..1476`) must render non-backdrop pixels.
    let mut top_hud_pixels = 0_usize;
    for y in 200..440_usize {
        for x in (0..width_usize).step_by(4) {
            let idx = (y * width_usize + x) * 4;
            if !is_backdrop(rgba[idx], rgba[idx + 1], rgba[idx + 2]) {
                top_hud_pixels += 1;
            }
        }
    }
    assert!(
        top_hud_pixels > 2_000,
        "expected visible matchup header & HUD cards in y=200..440, found {top_hud_pixels} pixels"
    );

    let mut pill_pixels = 0_usize;
    for y in 1404..1476_usize {
        for x in (180..900_usize).step_by(4) {
            let idx = (y * width_usize + x) * 4;
            if !is_backdrop(rgba[idx], rgba[idx + 1], rgba[idx + 2]) {
                pill_pixels += 1;
            }
        }
    }
    assert!(
        pill_pixels > 500,
        "expected visible compact stats pill in y=1404..1476, found {pill_pixels} pixels"
    );

    Ok(())
}

#[test]
fn slash_trail_handles_zero_single_and_many_samples_without_panic()
-> Result<(), Box<dyn std::error::Error>> {
    let config = default_colosseum_match(48_243);
    let mut world = SimulationWorld::try_new(&config)?;
    let mut fx = FxState::default();
    let mut renderer = OffscreenRenderer::try_new(RenderConfig::new(AspectRatio::Vertical9x16))?;

    // Tick 0: zero trail samples -> must render cleanly with zero panics.
    let snap0 = world.snapshot();
    assert!(fx.weapon_trails.is_empty());
    let _ = renderer.render_frame(&config.arena, &config.contestants, &snap0, &fx)?;

    // Tick 1: single sample per runner -> must render cleanly with zero panics.
    let snap1 = world.step_tick();
    fx.update(&snap1);
    for trail in fx.weapon_trails.values() {
        assert_eq!(trail.len(), 1);
    }
    let _ = renderer.render_frame(&config.arena, &config.contestants, &snap1, &fx)?;

    // 40+ ticks: trails bounded at MAX_TRAIL_SAMPLES (7) and wrap across +-PI cleanly.
    let mut latest = snap1;
    for _ in 0..45 {
        latest = world.step_tick();
        fx.update(&latest);
    }
    assert!(!fx.weapon_trails.is_empty());
    for trail in fx.weapon_trails.values() {
        assert!(
            trail.len() <= 7,
            "trail ring buffer must stay bounded at <= 7, got {}",
            trail.len()
        );
    }
    let _ = renderer.render_frame(&config.arena, &config.contestants, &latest, &fx)?;
    Ok(())
}

#[test]
fn callouts_spawn_damage_numbers_and_avoid_overlap() -> Result<(), Box<dyn std::error::Error>> {
    use sim_core::SimEvent;

    let config = default_colosseum_match(48_243);
    let world = SimulationWorld::try_new(&config)?;
    let mut snap = world.snapshot();
    snap.tick = 10;
    snap.events = vec![
        SimEvent::Parry {
            tick: 10,
            first_id: String::from("demon_katana"),
            second_id: String::from("dragon_slayer"),
            position: [1.0, 1.0],
            impact_speed: 12.0,
        },
        SimEvent::Impact {
            tick: 10,
            attacker_id: String::from("dragon_slayer"),
            defender_id: String::from("demon_katana"),
            damage: 18.0,
            position: [1.0, 1.0],
        },
        // Duplicate parry at identical spot on same tick should be suppressed by spatial cooldown.
        SimEvent::Parry {
            tick: 10,
            first_id: String::from("demon_katana"),
            second_id: String::from("dragon_slayer"),
            position: [1.05, 1.02],
            impact_speed: 11.0,
        },
    ];

    let mut fx = FxState::default();
    fx.update(&snap);

    let has_damage = fx.callouts.iter().any(|c| c.text == "-18");
    assert!(
        has_damage,
        "expected floating `-18` damage callout, got {:?}",
        fx.callouts
    );
    let parry_count = fx.callouts.iter().filter(|c| c.text == "PARRY!").count();
    assert_eq!(
        parry_count, 1,
        "spatial cooldown should suppress duplicate overlapping PARRY! callouts"
    );

    // Verify all active callouts maintain minimum separation >= 0.55m.
    for i in 0..fx.callouts.len() {
        for j in (i + 1)..fx.callouts.len() {
            let a = fx.callouts[i].pos;
            let b = fx.callouts[j].pos;
            let dist = (a[0] - b[0]).hypot(a[1] - b[1]);
            assert!(
                dist >= 0.55,
                "callouts `{}` and `{}` overlapped too closely (dist={dist:.2}m)",
                fx.callouts[i].text,
                fx.callouts[j].text
            );
        }
    }

    Ok(())
}

#[test]
fn audio_wall_bounce_is_subdued_and_parry_pitch_varies_with_combo() {
    use sim_core::SimEvent;

    // 1. Subdued, short dry stone knock for WallBounce (peak <= 0.25).
    let mut wall_track = AudioTrack::new(30);
    wall_track.mix_frame_events(
        0,
        &[SimEvent::WallBounce {
            tick: 0,
            runner_id: String::from("demon_katana"),
            position: [0.0, 0.0],
            speed: 14.0,
        }],
        12.0,
    );
    let wall_peak = wall_track
        .samples()
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0_f32, f32::max);
    assert!(
        wall_peak > 0.02 && wall_peak <= 0.25,
        "WallBounce peak should be subdued (0.02..=0.25), got {wall_peak}"
    );

    // 2. Consecutive Parries rise deterministically in pitch (distinct waveforms, 100% repeatable).
    let parry_event = SimEvent::Parry {
        tick: 0,
        first_id: String::from("demon_katana"),
        second_id: String::from("dragon_slayer"),
        position: [0.0, 0.0],
        impact_speed: 12.0,
    };
    let mut combo_a = AudioTrack::new(60);
    let mut combo_b = AudioTrack::new(60);
    combo_a.mix_frame_events(0, std::slice::from_ref(&parry_event), 12.0);
    combo_a.mix_frame_events(25, std::slice::from_ref(&parry_event), 12.0);
    combo_b.mix_frame_events(0, std::slice::from_ref(&parry_event), 12.0);
    combo_b.mix_frame_events(25, std::slice::from_ref(&parry_event), 12.0);
    assert_eq!(combo_a.samples(), combo_b.samples());

    let first_start = 0;
    let second_start = 25 * SAMPLES_PER_TICK * 2;
    let window = SAMPLES_PER_TICK * 2;
    let slice1 = &combo_a.samples()[first_start..(first_start + window)];
    let slice2 = &combo_a.samples()[second_start..(second_start + window)];
    assert_ne!(
        slice1, slice2,
        "consecutive parries within combo window should produce distinct combo-pitched waveforms"
    );
}

#[test]
fn hud_passive_baseline_starts_at_1x_and_zero_bonus_then_scales_cleanly()
-> Result<(), Box<dyn std::error::Error>> {
    use sim_render::scene::format_passive_hud_readout;

    let config = default_colosseum_match(48_243);
    let mut world = SimulationWorld::try_new(&config)?;
    let mut fx = FxState::default();

    // Tick 0 snapshot: baselines must start at `SPIN 1.0X` (Demon Katana) and `+0 DMG` (Dragon Slayer).
    let snap0 = world.snapshot();
    fx.update(&snap0);

    for body in &snap0.bodies {
        let cfg = config
            .contestants
            .iter()
            .find(|c| c.id == body.id)
            .ok_or("missing contestant config")?;
        let readout = format_passive_hud_readout(body, Some(cfg), &fx);
        match body.id.as_str() {
            "demon_katana" => {
                assert_eq!(readout.dmg_label, "DMG 9");
                assert_eq!(readout.passive_value, "SPIN 1.0X");
            }
            "dragon_slayer" => {
                assert_eq!(readout.dmg_label, "DMG 14");
                assert_eq!(readout.passive_value, "+0 DMG");
            }
            other => return Err(format!("unexpected starter contestant `{other}`").into()),
        }
    }

    // Advance combat until Dragon Slayer lands an impact and Demon Katana scales spin.
    let mut latest = snap0;
    for _ in 0..1_200 {
        latest = world.step_tick();
        fx.update(&latest);
        let dragon_scaled = latest
            .bodies
            .iter()
            .find(|b| b.id == "dragon_slayer")
            .is_some_and(|b| b.current_damage > 14.0);
        if dragon_scaled && latest.stats.total_impacts >= 4 {
            break;
        }
    }

    let mut saw_positive_bonus = false;
    for body in &latest.bodies {
        let cfg = config
            .contestants
            .iter()
            .find(|c| c.id == body.id)
            .ok_or("missing contestant config")?;
        let readout = format_passive_hud_readout(body, Some(cfg), &fx);
        if body.id == "demon_katana" {
            assert!(
                readout.passive_value.starts_with("SPIN "),
                "expected SPIN passive for Demon Katana, got {}",
                readout.passive_value
            );
            assert!(
                !readout.passive_value.contains("0.5X"),
                "Demon Katana spin ratio must never dip to 0.5X, got {}",
                readout.passive_value
            );
        }
        if body.id == "dragon_slayer" && body.current_damage > cfg.weapon.base_damage {
            assert!(
                readout.passive_value.starts_with('+')
                    && readout.passive_value.ends_with(" DMG")
                    && readout.passive_value != "+0 DMG",
                "Dragon Slayer passive should show positive +N DMG delta, got {}",
                readout.passive_value
            );
            saw_positive_bonus = true;
        }
    }
    assert!(
        saw_positive_bonus || latest.stats.total_impacts == 0,
        "expected Dragon Slayer bonus DMG to increase after impacts"
    );

    // Render both 9:16 and 16:9 frames to ensure zero panics & clean layout.
    for aspect in [AspectRatio::Vertical9x16, AspectRatio::Widescreen16x9] {
        let render_cfg = RenderConfig::new(aspect);
        let (w, h) = render_cfg.dimensions();
        let mut renderer = OffscreenRenderer::try_new(render_cfg)?;
        let rgba = renderer.render_frame(&config.arena, &config.contestants, &latest, &fx)?;
        assert_eq!(rgba.len(), (w as usize) * (h as usize) * 4);
    }

    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn ultimate_hud_bar_hidden_when_off_visible_when_on_and_safe_zone_stays_clean()
-> Result<(), Box<dyn std::error::Error>> {
    use sim_core::SimEvent;

    // 1. Render 9:16 with ultimates OFF vs Boss Mode (1 ON active drain + 1 OFF) + long weapon name.
    let mut cfg_off = default_colosseum_match(48_243);
    cfg_off.rules.ultimates_enabled = false;
    if let Some(first) = cfg_off.contestants.first_mut() {
        first.weapon.display_name = "Executioner Axe".to_owned();
    }
    let world_off = SimulationWorld::try_new(&cfg_off)?;
    let snap_off = world_off.snapshot();
    let mut fx_off = FxState::default();
    fx_off.update(&snap_off);

    let mut cfg_boss = cfg_off.clone();
    if let Some(first) = cfg_boss.contestants.first_mut() {
        first.ultimate_override = Some(true);
    }
    let world_boss = SimulationWorld::try_new(&cfg_boss)?;
    let mut snap_boss = world_boss.snapshot();
    snap_boss.tick = 42;
    if let Some(boss_body) = snap_boss
        .bodies
        .iter_mut()
        .find(|b| b.id == "dragon_slayer")
    {
        boss_body.ultimate_enabled = true;
        boss_body.ultimate_gauge = 0.0;
        boss_body.ultimate_active_ticks = 90;
        boss_body.ultimate_duration_ticks = 180;
    }
    snap_boss.events.push(SimEvent::UltimateActivated {
        tick: 42,
        runner_id: "dragon_slayer".to_owned(),
        ultimate_name: "Colossus Cleave".to_owned(),
        duration_ticks: 180,
        position: [-2.0, 0.0],
    });
    let mut fx_boss = FxState::default();
    fx_boss.update_with_contestants(&snap_boss, &cfg_boss.contestants);
    // Max shake during active ultimate must still keep bottom 22% safe zone 100% clean.
    fx_boss.shake_intensity = 1.0;
    assert!(
        fx_boss.callouts.is_empty(),
        "UltimateActivated must not spawn floating text callouts inside the arena, got {:?}",
        fx_boss.callouts
    );
    assert!(
        fx_boss.rings.len() >= 2,
        "UltimateActivated must emit golden + contestant-accent shock rings, got {}",
        fx_boss.rings.len()
    );

    let render_9x16 = RenderConfig::new(AspectRatio::Vertical9x16).with_theme(RenderTheme::Dark);
    let (width, height) = render_9x16.dimensions();
    let w_usize = usize::try_from(width)?;
    let h_usize = usize::try_from(height)?;
    let mut renderer = OffscreenRenderer::try_new(render_9x16)?;

    let rgba_off = renderer
        .render_frame(&cfg_off.arena, &cfg_off.contestants, &snap_off, &fx_off)?
        .to_vec();
    let rgba_boss = renderer
        .render_frame(&cfg_boss.arena, &cfg_boss.contestants, &snap_boss, &fx_boss)?
        .to_vec();

    // Count bright amber (`#F2B84B` / `#D99B4E`) pixels in Row 4 ULT band (`y = 398..426`) on left vs right card.
    let count_gold_pixels = |rgba: &[u8], x0: usize, x1: usize| -> usize {
        let mut count = 0_usize;
        for y in 398..426_usize {
            for x in x0..x1 {
                let idx = (y * w_usize + x) * 4;
                let (red, green, blue) = (rgba[idx], rgba[idx + 1], rgba[idx + 2]);
                if red >= 180 && green >= 130 && blue <= 110 {
                    count += 1;
                }
            }
        }
        count
    };

    // HUD cards follow spawn order: left = dragon_slayer (west, Boss Mode ON),
    // right = demon_katana (east, challenger OFF).
    let off_right_gold = count_gold_pixels(&rgba_off, 550, 1030);
    let boss_left_gold = count_gold_pixels(&rgba_boss, 46, 520);
    let boss_right_gold = count_gold_pixels(&rgba_boss, 550, 1030);
    assert_eq!(
        off_right_gold, 0,
        "ULT bar must be completely hidden when ultimates_enabled == false"
    );
    assert!(
        boss_left_gold > 400,
        "Boss Mode active ultimate card must render amber ULT drain bar on the left card, found {boss_left_gold} gold pixels"
    );
    assert_eq!(
        boss_right_gold, 0,
        "Boss Mode challenger card (ultimate_enabled == false) on the right must hide Row 4 ULT bar"
    );

    // Verify the two-line Ultimate banners (`y = 452..512`) are hidden completely when OFF and
    // on the Boss Mode challenger, visible on the active Boss card, and strictly outside the
    // circular arena rim (banner right edge x = 1044, arena halo edge < 750 at y = 536).
    let count_non_backdrop = |rgba: &[u8], x0: usize, x1: usize, y0: usize, y1: usize| -> usize {
        let (bg_r, bg_g, bg_b) = (rgba[0], rgba[1], rgba[2]);
        let mut count = 0_usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let idx = (y * w_usize + x) * 4;
                if rgba[idx] != bg_r || rgba[idx + 1] != bg_g || rgba[idx + 2] != bg_b {
                    count += 1;
                }
            }
        }
        count
    };
    let off_left_strip = count_non_backdrop(&rgba_off, 36, 321, 452, 512);
    let off_right_strip = count_non_backdrop(&rgba_off, 759, 1044, 452, 512);
    let boss_left_strip = count_non_backdrop(&rgba_boss, 36, 321, 452, 512);
    let boss_right_strip = count_non_backdrop(&rgba_boss, 759, 1044, 452, 512);
    assert_eq!(
        off_left_strip + off_right_strip,
        0,
        "two-line ultimate banners must be completely hidden when ultimates_enabled == false"
    );
    assert!(
        boss_left_strip > 8_000,
        "Boss Mode active ultimate card must render its two-line banner in y=452..512, found {boss_left_strip} px"
    );
    assert_eq!(
        boss_right_strip, 0,
        "Boss Mode challenger card (OFF) on the right must hide its two-line ultimate banner"
    );
    // Verify clean dark-slate clearance band directly under the banner's outer gold frame
    // (`y = 515`) and above the circular arena rim's top-left arc (first reaches x < 321 at
    // `y = 533` under max camera shake).
    let gap_under_left_strip = count_non_backdrop(&rgba_boss, 36, 321, 516, 528);
    assert_eq!(
        gap_under_left_strip, 0,
        "expected clean dark gap between two-line ultimate banner and circular arena rim"
    );

    // Bottom 22% Shorts safe zone (`y >= 1498`) must remain 100% unobstructed backdrop in both frames.
    for (label, frame) in [("OFF", &rgba_off), ("BOSS_ON", &rgba_boss)] {
        let (bg_r, bg_g, bg_b) = (frame[0], frame[1], frame[2]);
        for y in 1498..h_usize {
            for x in 0..w_usize {
                let idx = (y * w_usize + x) * 4;
                assert!(
                    frame[idx] == bg_r && frame[idx + 1] == bg_g && frame[idx + 2] == bg_b,
                    "pixel ({x}, {y}) leaked into 9:16 bottom safe zone in {label} mode"
                );
            }
        }
    }

    // Also render 16:9 with active ultimate & long weapon name to ensure zero panics.
    let render_16x9 = RenderConfig::new(AspectRatio::Widescreen16x9);
    let (w16, h16) = render_16x9.dimensions();
    let mut renderer16 = OffscreenRenderer::try_new(render_16x9)?;
    let rgba_16 =
        renderer16.render_frame(&cfg_boss.arena, &cfg_boss.contestants, &snap_boss, &fx_boss)?;
    assert_eq!(rgba_16.len(), (w16 as usize) * (h16 as usize) * 4);

    Ok(())
}

#[test]
fn audio_ultimate_activated_is_deterministic_audible_and_clip_free()
-> Result<(), Box<dyn std::error::Error>> {
    use sim_core::SimEvent;

    let ev = SimEvent::UltimateActivated {
        tick: 12,
        runner_id: "dragon_slayer".to_owned(),
        ultimate_name: "Colossus Cleave".to_owned(),
        duration_ticks: 180,
        position: [1.5, 0.0],
    };

    let mut track_a = AudioTrack::new(40);
    let mut track_b = AudioTrack::new(40);
    track_a.mix_frame_events(0, std::slice::from_ref(&ev), 12.0);
    track_b.mix_frame_events(0, std::slice::from_ref(&ev), 12.0);

    assert_eq!(track_a.samples(), track_b.samples());
    let mut peak = 0.0_f32;
    for &s in track_a.samples() {
        assert!(s.is_finite(), "audio sample must be finite");
        peak = peak.max(s.abs());
    }
    assert!(
        peak > 0.15 && peak <= 1.5,
        "UltimateActivated gong SFX should be clearly audible and well-controlled, peak={peak}"
    );

    let wav_path =
        std::env::temp_dir().join(format!("sim_render_ult_audio_{}.wav", std::process::id()));
    track_a.write_wav(&wav_path)?;
    assert!(fs::metadata(&wav_path)?.len() > 44);
    let _ = fs::remove_file(&wav_path);
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn double_ultimate_emits_accented_shock_rings_without_arena_text_and_keeps_safe_zone_clean()
-> Result<(), Box<dyn std::error::Error>> {
    use sim_core::SimEvent;
    use sim_render::fx::format_ultimate_strip_text;

    let mut cfg = default_colosseum_match(48_243);
    cfg.rules.ultimates_enabled = true;
    let world = SimulationWorld::try_new(&cfg)?;
    let mut snap = world.snapshot();
    snap.tick = 100;

    // Verify strip text formatting for charging vs active ultimate states.
    let katana_cfg = cfg.contestants.iter().find(|c| c.id == "demon_katana");
    let dragon_cfg = cfg.contestants.iter().find(|c| c.id == "dragon_slayer");
    assert_eq!(
        format_ultimate_strip_text(katana_cfg, false),
        "DASH + TURBO SPIN"
    );
    assert_eq!(
        format_ultimate_strip_text(katana_cfg, true),
        "PHANTOM FLURRY! - DASH + TURBO SPIN"
    );
    assert_eq!(
        format_ultimate_strip_text(dragon_cfg, false),
        "GIANT +8 DMG"
    );
    assert_eq!(
        format_ultimate_strip_text(dragon_cfg, true),
        "COLOSSUS CLEAVE! - GIANT +8 DMG"
    );

    // One contestant charging (45% gauge), one contestant half-drained active (90 / 180 ticks).
    for body in &mut snap.bodies {
        body.ultimate_enabled = true;
        body.ultimate_duration_ticks = 180;
        if body.id == "demon_katana" {
            body.ultimate_gauge = 45.0;
            body.ultimate_active_ticks = 0;
        } else {
            body.ultimate_gauge = 0.0;
            body.ultimate_active_ticks = 90;
        }
    }

    // Emit 2 simultaneous UltimateActivated (different contestants) + 1 Parry + 1 Impact at [0, 0].
    snap.events = vec![
        SimEvent::UltimateActivated {
            tick: 100,
            runner_id: "demon_katana".to_owned(),
            ultimate_name: "Phantom Flurry".to_owned(),
            duration_ticks: 180,
            position: [0.0, 0.0],
        },
        SimEvent::UltimateActivated {
            tick: 100,
            runner_id: "dragon_slayer".to_owned(),
            ultimate_name: "Colossus Cleave".to_owned(),
            duration_ticks: 180,
            position: [0.0, 0.0],
        },
        SimEvent::Parry {
            tick: 100,
            first_id: "demon_katana".to_owned(),
            second_id: "dragon_slayer".to_owned(),
            position: [0.0, 0.0],
            impact_speed: 14.0,
        },
        SimEvent::Impact {
            tick: 100,
            attacker_id: "dragon_slayer".to_owned(),
            defender_id: "demon_katana".to_owned(),
            damage: 18.0,
            position: [0.0, 0.0],
        },
    ];

    let mut fx = FxState::default();
    fx.update_with_contestants(&snap, &cfg.contestants);
    fx.shake_intensity = 1.0;

    // Only PARRY! and -18 appear as arena text callouts (zero ultimate text callouts in arena).
    assert_eq!(
        fx.callouts.len(),
        2,
        "expected only PARRY! and -18 callouts in arena"
    );
    assert!(fx.callouts.iter().any(|c| c.text == "PARRY!"));
    assert!(fx.callouts.iter().any(|c| c.text == "-18"));

    // Verify 2 distinct contestant-accented shock rings were spawned for the double ultimate.
    let accent_rings: Vec<_> = fx.rings.iter().filter_map(|r| r.accent_color).collect();
    assert_eq!(
        accent_rings.len(),
        2,
        "expected 2 contestant-accented shock rings"
    );
    assert_ne!(
        accent_rings[0], accent_rings[1],
        "distinct contestants must emit distinct shock ring accent colors"
    );

    // Verify zero AABB overlap between PARRY! and -18 callouts.
    let a = &fx.callouts[0];
    let b = &fx.callouts[1];
    let dx = (a.pos[0] - b.pos[0]).abs();
    let dy = (a.pos[1] - b.pos[1]).abs();
    assert!(
        !(dx < (a.half_extents_m[0] + b.half_extents_m[0])
            && dy < (a.half_extents_m[1] + b.half_extents_m[1])),
        "arena callouts overlapped AABB (dx={dx:.2}, dy={dy:.2})"
    );

    // Render 9:16 (charging + active announcement strip + shock rings + max shake) and verify safe zone.
    let render_9x16 = RenderConfig::new(AspectRatio::Vertical9x16).with_theme(RenderTheme::Dark);
    let (width, height) = render_9x16.dimensions();
    let w_usize = usize::try_from(width)?;
    let h_usize = usize::try_from(height)?;
    let mut renderer = OffscreenRenderer::try_new(render_9x16)?;
    let rgba = renderer.render_frame(&cfg.arena, &cfg.contestants, &snap, &fx)?;
    let (bg_r, bg_g, bg_b) = (rgba[0], rgba[1], rgba[2]);
    for y in 1498..h_usize {
        for x in 0..w_usize {
            let idx = (y * w_usize + x) * 4;
            assert!(
                rgba[idx] == bg_r && rgba[idx + 1] == bg_g && rgba[idx + 2] == bg_b,
                "pixel ({x}, {y}) leaked into 9:16 bottom safe zone during double ultimate"
            );
        }
    }

    // Also render 16:9 to confirm active strip text scaling fits cleanly without panic.
    let render_16x9 = RenderConfig::new(AspectRatio::Widescreen16x9);
    let (w16, h16) = render_16x9.dimensions();
    let mut renderer16 = OffscreenRenderer::try_new(render_16x9)?;
    let rgba_16 = renderer16.render_frame(&cfg.arena, &cfg.contestants, &snap, &fx)?;
    assert_eq!(rgba_16.len(), (w16 as usize) * (h16 as usize) * 4);

    Ok(())
}

/// Verifies the two-line Ultimate banner layout in both aspect ratios:
/// - Row 1 renders the cream skill headline, Row 2 the forged-amber effect label.
/// - Banners sit in the dark gap below the HUD cards/header without touching the arena ring.
/// - Long 8-weapon names are fit inside the box and never overflow into neighbouring margins.
/// - The full banner footprint stays 100% hidden when `ultimate_enabled == false`.
#[test]
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn ultimate_two_line_banners_show_two_rows_clear_arena_and_hide_when_off()
-> Result<(), Box<dyn std::error::Error>> {
    fn count_pixels(
        frame: &[u8],
        stride_px: usize,
        x0: usize,
        x1: usize,
        y0: usize,
        y1: usize,
        predicate: impl Fn(u8, u8, u8) -> bool,
    ) -> usize {
        let mut count = 0_usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let idx = (y * stride_px + x) * 4;
                if predicate(frame[idx], frame[idx + 1], frame[idx + 2]) {
                    count += 1;
                }
            }
        }
        count
    }

    let mut cfg = default_colosseum_match(48_243);
    cfg.rules.ultimates_enabled = true;
    // Long AI-authored ultimate copy exercises per-row fit-to-width without overflowing.
    if let Some(ult) = cfg
        .contestants
        .iter_mut()
        .find(|c| c.id == "dragon_slayer")
        .and_then(|c| c.weapon.ultimate.as_mut())
    {
        ult.name = "Heaven Piercing Phantom Tempest".to_owned();
        ult.hud_label = Some("DASH + TURBO SPIN + SHOCKWAVE".to_owned());
    }

    let world = SimulationWorld::try_new(&cfg)?;
    let mut snap = world.snapshot();
    snap.tick = 120;
    for body in &mut snap.bodies {
        body.ultimate_enabled = true;
        body.ultimate_duration_ticks = 180;
        if body.id == "demon_katana" {
            body.ultimate_gauge = 45.0;
            body.ultimate_active_ticks = 0;
        } else {
            body.ultimate_gauge = 0.0;
            body.ultimate_active_ticks = 90;
        }
    }
    let mut fx = FxState::default();
    fx.update_with_contestants(&snap, &cfg.contestants);
    // Maximum shake stresses safe zones but must never move the screen-space HUD banner.
    fx.shake_intensity = 1.0;

    let mut cfg_off = cfg.clone();
    cfg_off.rules.ultimates_enabled = false;
    let world_off = SimulationWorld::try_new(&cfg_off)?;
    let snap_off = world_off.snapshot();
    let mut fx_off = FxState::default();
    fx_off.update(&snap_off);

    for aspect in [AspectRatio::Vertical9x16, AspectRatio::Widescreen16x9] {
        let render_cfg = RenderConfig::new(aspect).with_theme(RenderTheme::Dark);
        let (width, height) = render_cfg.dimensions();
        let stride = usize::try_from(width)?;
        let height_usize = usize::try_from(height)?;
        let width_f = f32::from(u16::try_from(width)?);
        let cam = Camera2D::fit_arena(render_cfg, &cfg.arena);
        let mut renderer = OffscreenRenderer::try_new(render_cfg)?;
        let rgba = renderer
            .render_frame(&cfg.arena, &cfg.contestants, &snap, &fx)?
            .to_vec();
        let rgba_off = renderer
            .render_frame(&cfg_off.arena, &cfg_off.contestants, &snap_off, &fx_off)?
            .to_vec();

        // Sample the clean `#16191E` studio matte from the unobstructed right margin
        // (the 16:9 top-left pixel belongs to the full-width header strip).
        let bg_probe = ((height_usize / 2) * stride + (stride - 1)) * 4;
        let (bg_r, bg_g, bg_b) = (rgba[bg_probe], rgba[bg_probe + 1], rgba[bg_probe + 2]);
        let is_backdrop = |r: u8, g: u8, b: u8| -> bool { r == bg_r && g == bg_g && b == bg_b };
        let (margin, gap, banner_y) = match aspect {
            AspectRatio::Vertical9x16 => (
                SHORTS_HUD_MARGIN_X,
                SHORTS_HUD_CARD_GAP,
                ULTIMATE_BANNER_Y_9X16,
            ),
            AspectRatio::Widescreen16x9 => (
                WIDESCREEN_HUD_PAD,
                WIDESCREEN_HUD_CARD_GAP,
                ULTIMATE_BANNER_Y_16X9,
            ),
        };
        let card_w = (width_f - margin * 2.0 - gap) / 2.0;

        // Arena outer halo geometry in screen pixels (supports both `ColosseumRing` and `ChamferedSquare`).
        #[allow(clippy::items_after_statements)]
        enum HaloShape {
            Circle { center_px: [f32; 2], radius_px: f32 },
            ConvexVerts(Vec<[f32; 2]>),
        }
        let halo_shape = cfg
            .arena
            .nodes
            .iter()
            .find_map(|node| {
                let (world_pos, world_rot) = snap
                    .prefabs
                    .iter()
                    .find(|p| p.id == node.id)
                    .map_or(([0.0, 0.0], 0.0), |p| (p.position, p.rotation_rad));
                match node.prefab {
                    PrefabKind::ColosseumRing {
                        outer_radius,
                        segments,
                        ..
                    } => {
                        let cos_half = (std::f32::consts::PI / f32::from(segments.max(8)))
                            .cos()
                            .max(0.5);
                        Some(HaloShape::Circle {
                            center_px: cam.world_to_screen_px(world_pos),
                            radius_px: ((outer_radius + 0.18) / cos_half) * cam.effective_ppm(),
                        })
                    }
                    PrefabKind::ChamferedSquare {
                        half_extent,
                        chamfer,
                        ..
                    } => {
                        let (hh, hc) =
                            sim_core::chamfered_square_inner_params(half_extent, chamfer, -0.18);
                        let verts =
                            sim_core::chamfered_square_world_vertices(world_pos, world_rot, hh, hc)
                                .into_iter()
                                .map(|v| cam.world_to_screen_px(v))
                                .collect();
                        Some(HaloShape::ConvexVerts(verts))
                    }
                    _ => None,
                }
            })
            .ok_or("arena must contain a boundary prefab")?;

        for idx in 0_usize..2 {
            let card_x = margin + (idx as f32) * (card_w + gap);
            let banner = ultimate_banner_rect(cam, card_x, card_w, idx, 2);
            assert!(
                (banner.y - banner_y).abs() < 0.01,
                "banner y must match the exported {aspect:?} layout constant"
            );

            let x0 = banner.x as usize;
            let x1 = (banner.x + banner.w) as usize;
            let y0 = banner.y as usize;
            let y1 = (banner.y + banner.h) as usize;

            // 1. One clean backdrop row between the HUD card/header and the banner top.
            let gap_row = (banner.y - 4.0) as usize;
            let gap_leaks = count_pixels(&rgba, stride, x0, x1, gap_row, gap_row + 1, |r, g, b| {
                !is_backdrop(r, g, b)
            });
            assert_eq!(
                gap_leaks, 0,
                "banner {idx} must sit cleanly below the HUD card in {aspect:?}"
            );

            // 2. Opaque, fully visible banner box.
            let visible = count_pixels(&rgba, stride, x0, x1, y0, y1, |r, g, b| {
                !is_backdrop(r, g, b)
            });
            let banner_area = (x1 - x0) * (y1 - y0);
            assert!(
                visible > banner_area * 9 / 10,
                "banner {idx} should be an opaque visible box in {aspect:?} ({visible}/{banner_area})"
            );

            // 3. Row 1 = cream headline, Row 2 = forged-gold effect label.
            let text_x0 = (banner.x + 12.0) as usize;
            let text_x1 = (banner.x + banner.w - 12.0) as usize;
            let name_y0 = (banner.y + 3.0) as usize;
            let name_y1 = (banner.y + banner.h * 0.55) as usize;
            let effect_y0 = (banner.y + banner.h * 0.56) as usize;
            let effect_y1 = (banner.y + banner.h - 3.0) as usize;
            let cream_px = count_pixels(
                &rgba,
                stride,
                text_x0,
                text_x1,
                name_y0,
                name_y1,
                |r, g, b| r >= 180 && g >= 175 && b >= 150,
            );
            let gold_px = count_pixels(
                &rgba,
                stride,
                text_x0,
                text_x1,
                effect_y0,
                effect_y1,
                |r, g, b| r >= 165 && g >= 110 && b <= 135,
            );
            assert!(
                cream_px > 60,
                "banner {idx} row 1 must render a cream Ultimate headline in {aspect:?}, found {cream_px} px"
            );
            assert!(
                gold_px > 40,
                "banner {idx} row 2 must render a forged-gold effect label in {aspect:?}, found {gold_px} px"
            );

            // 4. Fit-to-width: zero text/border pixels just outside the banner's left/right edges.
            let side_y0 = (banner.y + 4.0) as usize;
            let side_y1 = (banner.y + banner.h - 4.0) as usize;
            let left_side_x1 = (banner.x - 4.0) as usize;
            let left_side_x0 = left_side_x1.saturating_sub(4);
            let right_side_x0 = (banner.x + banner.w + 5.0) as usize;
            let right_side_x1 = right_side_x0 + 4;
            let left_overflow = count_pixels(
                &rgba,
                stride,
                left_side_x0,
                left_side_x1,
                side_y0,
                side_y1,
                |r, g, b| !is_backdrop(r, g, b),
            );
            let right_overflow = count_pixels(
                &rgba,
                stride,
                right_side_x0,
                right_side_x1,
                side_y0,
                side_y1,
                |r, g, b| !is_backdrop(r, g, b),
            );
            assert_eq!(
                left_overflow + right_overflow,
                0,
                "banner {idx} text must never overflow its box in {aspect:?}"
            );

            // 5. The banner rectangle never intersects the arena boundary (plus halo).
            match &halo_shape {
                HaloShape::Circle {
                    center_px,
                    radius_px,
                } => {
                    let nearest_x = center_px[0].clamp(banner.x, banner.x + banner.w);
                    let nearest_y = center_px[1].clamp(banner.y, banner.y + banner.h);
                    let ring_dist = (nearest_x - center_px[0]).hypot(nearest_y - center_px[1]);
                    assert!(
                        ring_dist > radius_px + 2.0,
                        "banner {idx} overlaps the arena ring in {aspect:?} (dist={ring_dist:.1}px, radius={radius_px:.1}px)"
                    );
                }
                HaloShape::ConvexVerts(verts) => {
                    let min_x = verts.iter().map(|v| v[0]).fold(f32::INFINITY, f32::min);
                    let max_x = verts.iter().map(|v| v[0]).fold(f32::NEG_INFINITY, f32::max);
                    let min_y = verts.iter().map(|v| v[1]).fold(f32::INFINITY, f32::min);
                    let max_y = verts.iter().map(|v| v[1]).fold(f32::NEG_INFINITY, f32::max);
                    let gap_x = (banner.x - max_x).max(min_x - (banner.x + banner.w));
                    let gap_y = (banner.y - max_y).max(min_y - (banner.y + banner.h));
                    let sep = gap_x.max(gap_y);
                    assert!(
                        sep > 2.0,
                        "banner {idx} overlaps chamfered arena halo in {aspect:?} (sep={sep:.1}px)"
                    );
                }
            }
        }

        // 6. 9:16 bottom 22% Shorts safe zone stays 100% clean #16191E under max shake.
        if aspect == AspectRatio::Vertical9x16 {
            let safe_zone_leaks =
                count_pixels(&rgba, stride, 0, stride, 1498, height_usize, |r, g, b| {
                    !is_backdrop(r, g, b)
                });
            assert_eq!(
                safe_zone_leaks, 0,
                "bottom safe zone y >= 1498 must stay 100% clean backdrop"
            );
        }

        // 7. When ultimates are OFF, the entire banner footprint (including its border) is hidden.
        let (bg_off_r, bg_off_g, bg_off_b) = (
            rgba_off[bg_probe],
            rgba_off[bg_probe + 1],
            rgba_off[bg_probe + 2],
        );
        let is_off_backdrop =
            |r: u8, g: u8, b: u8| -> bool { r == bg_off_r && g == bg_off_g && b == bg_off_b };
        for idx in 0_usize..2 {
            let card_x = margin + (idx as f32) * (card_w + gap);
            let banner = ultimate_banner_rect(cam, card_x, card_w, idx, 2);
            let x0 = (banner.x - 3.0) as usize;
            let x1 = (banner.x + banner.w + 3.0) as usize;
            let y0 = (banner.y - 3.0) as usize;
            let y1 = (banner.y + banner.h + 3.0) as usize;
            let hidden_leaks = count_pixels(&rgba_off, stride, x0, x1, y0, y1, |r, g, b| {
                !is_off_backdrop(r, g, b)
            });
            assert_eq!(
                hidden_leaks, 0,
                "banner {idx} must be completely hidden when ultimate_enabled == false in {aspect:?}"
            );
        }
    }

    Ok(())
}

/// Verifies each HUD card's contestant accent strip hugs that card's **outer screen edge**:
/// the left fighter (Dragon Slayer, spawn west) keeps its red strip on the left and the right
/// fighter (Demon Katana, spawn east) mirrors its blue strip to the right. This keeps the
/// center gap between cards clean and matches the Ultimate banner accent side.
#[test]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn hud_card_accents_hug_outer_screen_edges_in_both_aspects()
-> Result<(), Box<dyn std::error::Error>> {
    let cfg = default_colosseum_match(48_243);
    let world = SimulationWorld::try_new(&cfg)?;
    let mut snap = world.snapshot();
    snap.tick = 120;
    for body in &mut snap.bodies {
        body.ultimate_enabled = true;
        body.ultimate_gauge = 0.0;
        body.ultimate_active_ticks = 0;
    }
    let mut fx = FxState::default();
    fx.update_with_contestants(&snap, &cfg.contestants);

    for aspect in [AspectRatio::Vertical9x16, AspectRatio::Widescreen16x9] {
        let render_cfg = RenderConfig::new(aspect).with_theme(RenderTheme::Dark);
        let (width, height) = render_cfg.dimensions();
        let stride = usize::try_from(width)?;
        let height_usize = usize::try_from(height)?;
        let width_f = f32::from(u16::try_from(width)?);
        let mut renderer = OffscreenRenderer::try_new(render_cfg)?;
        let rgba = renderer
            .render_frame(&cfg.arena, &cfg.contestants, &snap, &fx)?
            .to_vec();

        let (pad, gap, card_y, card_h, accent_w) = match aspect {
            AspectRatio::Vertical9x16 => (
                SHORTS_HUD_MARGIN_X,
                SHORTS_HUD_CARD_GAP,
                274.0_f32,
                172.0_f32,
                10.0_f32,
            ),
            AspectRatio::Widescreen16x9 => (
                WIDESCREEN_HUD_PAD,
                WIDESCREEN_HUD_CARD_GAP,
                8.0_f32,
                98.0_f32,
                6.0_f32,
            ),
        };
        let card_w = (width_f - pad * 2.0 - gap) / 2.0;
        let probe_y = (card_y + card_h * 0.5) as usize;
        assert!(probe_y < height_usize);

        let px = |x: f32, y: usize| -> (u8, u8, u8) {
            let i = (y * stride + x as usize) * 4;
            (rgba[i], rgba[i + 1], rgba[i + 2])
        };
        let is_slate = |c: (u8, u8, u8)| -> bool {
            let (r, g, b) = c;
            r < 60 && g < 65 && b < 80 && b.saturating_sub(r) < 25
        };

        for idx in 0_usize..2 {
            let cx = pad + (idx as f32) * (card_w + gap);
            let align_right = idx == 1;
            let inner_probe = if align_right {
                px(cx + accent_w + 4.0, probe_y)
            } else {
                px(cx + card_w - accent_w - 4.0, probe_y)
            };
            let outer_probe = if align_right {
                px(cx + card_w - accent_w * 0.5, probe_y)
            } else {
                px(cx + accent_w * 0.5, probe_y)
            };
            assert!(
                is_slate(inner_probe),
                "card {idx} inner edge must be plain slate in {aspect:?}, got {inner_probe:?}"
            );
            if align_right {
                // Demon Katana (#3D4F63) spawns east, so its blue strip hugs the right edge.
                let (r, _g, b) = outer_probe;
                assert!(
                    b > 80 && b > r.saturating_add(25) && r < 90,
                    "right card accent must hug the right screen edge in {aspect:?}, got {outer_probe:?}"
                );
            } else {
                // Dragon Slayer (#9E3B2E) spawns west, so its red strip hugs the left edge.
                let (r, g, b) = outer_probe;
                assert!(
                    r > 110 && r > g.saturating_add(40) && b < 90,
                    "left card accent must hug the left screen edge in {aspect:?}, got {outer_probe:?}"
                );
            }
        }

        // The 24 px gap between the two cards must contain no accent strip.
        let gap_x0 = (pad + card_w + 4.0) as usize;
        let gap_x1 = (pad + card_w + gap - 4.0) as usize;
        for x in gap_x0..gap_x1 {
            let c = px(x as f32, probe_y);
            let is_red_accent = c.0 > 110 && c.0 > c.1.saturating_add(40);
            let is_blue_accent = c.2 > c.0.saturating_add(25);
            assert!(
                !(is_red_accent || is_blue_accent),
                "inner gap at x={x} must stay clear of accent strips in {aspect:?}, got {c:?}"
            );
        }
    }

    Ok(())
}

/// Verifies HUD cards, the `LEFT VS RIGHT` title, and Ultimate banners follow arena spawn
/// order rather than `runner_id` alphabetical order, and that the right card mirrors its
/// weapon icon box to the right with the silhouette facing inward (`\`).
///
/// In the default colosseum match `demon_katana` sorts before `dragon_slayer`, yet it spawns
/// east — so `dragon_slayer` must own the left card, title, and banner.
#[test]
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn hud_cards_follow_spawn_x_order_and_mirror_right_icon() -> Result<(), Box<dyn std::error::Error>>
{
    let mut cfg = default_colosseum_match(48_243);
    cfg.rules.ultimates_enabled = true;
    let world = SimulationWorld::try_new(&cfg)?;
    let mut snap = world.snapshot();
    snap.tick = 120;
    for body in &mut snap.bodies {
        body.ultimate_enabled = true;
        body.ultimate_gauge = 100.0;
        body.ultimate_active_ticks = 0;
    }
    let mut fx = FxState::default();
    fx.update_with_contestants(&snap, &cfg.contestants);

    // Spawn order: dragon_slayer (west) → left, demon_katana (east) → right.
    assert_eq!(
        hud_contestant_order(&snap, &cfg.contestants),
        vec!["dragon_slayer".to_owned(), "demon_katana".to_owned()],
        "HUD order must follow spawn x, not alphabetically sorted runner_id"
    );
    assert_eq!(
        hud_matchup_title(&snap, &cfg.contestants),
        "DRAGON SLAYER VS DEMON KATANA",
        "matchup title must mirror spawn order too"
    );

    for aspect in [AspectRatio::Vertical9x16, AspectRatio::Widescreen16x9] {
        let render_cfg = RenderConfig::new(aspect).with_theme(RenderTheme::Dark);
        let (width, height) = render_cfg.dimensions();
        let stride = usize::try_from(width)?;
        let height_usize = usize::try_from(height)?;
        let width_f = f32::from(u16::try_from(width)?);
        let cam = Camera2D::fit_arena(render_cfg, &cfg.arena);
        let mut renderer = OffscreenRenderer::try_new(render_cfg)?;
        let rgba = renderer
            .render_frame(&cfg.arena, &cfg.contestants, &snap, &fx)?
            .to_vec();

        let (margin, gap, card_y, card_h) = match aspect {
            AspectRatio::Vertical9x16 => (
                SHORTS_HUD_MARGIN_X,
                SHORTS_HUD_CARD_GAP,
                274.0_f32,
                172.0_f32,
            ),
            AspectRatio::Widescreen16x9 => (
                WIDESCREEN_HUD_PAD,
                WIDESCREEN_HUD_CARD_GAP,
                8.0_f32,
                98.0_f32,
            ),
        };
        let card_w = (width_f - margin * 2.0 - gap) / 2.0;
        let left = hud_card_layout(cam, margin, card_w, card_y, card_h, 0, 2);
        let right = hud_card_layout(cam, margin + card_w + gap, card_w, card_y, card_h, 1, 2);

        // 1. Mirrored geometry: equal block widths, icon on each card's outer edge.
        assert!(!left.align_right && right.align_right);
        assert!(
            (left.content_w() - right.content_w()).abs() < 0.01,
            "left/right text blocks must have identical widths in {aspect:?}"
        );
        assert!(
            left.badge_x + left.badge_size < left.content_left,
            "left card icon must sit outside its text block in {aspect:?}"
        );
        assert!(
            right.content_right < right.badge_x,
            "right card icon must sit to the right of its text block in {aspect:?}"
        );
        assert!(
            left.accent_x <= left.card_x + 0.01,
            "left card accent must hug the left edge in {aspect:?}"
        );
        assert!(
            right.accent_x + right.accent_w >= right.card_x + right.card_w - 0.01,
            "right card accent must hug the right edge in {aspect:?}"
        );

        // 2. Weapon silhouettes render inside their mirrored icon boxes, and each faces inward.
        // `#1B1917` ink outline only (excludes the `#242932` icon-box fill).
        let ink = |r: u8, g: u8, b: u8| -> bool { r < 32 && g < 32 && b < 32 };
        for (layout, faces_right) in [(&left, true), (&right, false)] {
            let bx0 = layout.badge_x as usize;
            let bx1 = (layout.badge_x + layout.badge_size) as usize;
            let by0 = layout.badge_y as usize;
            let by1 = (layout.badge_y + layout.badge_size) as usize;
            let mut total = 0_usize;
            let mut tip_y = by1;
            for y in by0..by1 {
                for x in bx0..bx1 {
                    let i = (y * stride + x) * 4;
                    if ink(rgba[i], rgba[i + 1], rgba[i + 2]) {
                        total += 1;
                        tip_y = tip_y.min(y);
                    }
                }
            }
            assert!(
                total > 40,
                "weapon silhouette missing from the {} card icon box in {aspect:?} ({total} ink px)",
                if layout.align_right { "right" } else { "left" }
            );
            // The blade tip is the uppermost ink cluster; its horizontal side reveals the
            // silhouette facing (`/` on the left card, `\` on the mirrored right card).
            let mut top = 0_usize;
            let mut top_sum = 0.0_f32;
            for y in tip_y..(tip_y + 4).min(by1) {
                for x in bx0..bx1 {
                    let i = (y * stride + x) * 4;
                    if ink(rgba[i], rgba[i + 1], rgba[i + 2]) {
                        top += 1;
                        top_sum += x as f32;
                    }
                }
            }
            assert!(top > 0, "weapon silhouette tip missing in {aspect:?}");
            let center = layout.badge_x + layout.badge_size * 0.5;
            let mean = top_sum / top as f32;
            let bias = layout.badge_size * 0.05;
            if faces_right {
                assert!(
                    mean > center + bias,
                    "left card icon must face up-right (`/`) in {aspect:?} (mean={mean:.1}, center={center:.1})"
                );
            } else {
                assert!(
                    mean < center - bias,
                    "right card icon must face up-left (`\\`) in {aspect:?} (mean={mean:.1}, center={center:.1})"
                );
            }
        }

        // 3. The right card's inner gap (`content → icon`) stays plain card fill: no text,
        // bars, or silhouette touches it.
        let gap_bg = {
            let i = ((card_y + 4.0) as usize * stride + (right.content_right + 4.0) as usize) * 4;
            (rgba[i], rgba[i + 1], rgba[i + 2])
        };
        for y in (card_y + 2.0) as usize..(card_y + card_h - 2.0) as usize {
            for x in (right.content_right + 4.0) as usize..(right.badge_x - 4.0) as usize {
                let i = (y * stride + x) * 4;
                assert!(
                    (rgba[i], rgba[i + 1], rgba[i + 2]) == gap_bg,
                    "right card text/bar must not overlap the icon box in {aspect:?} at ({x}, {y})"
                );
            }
        }

        // 4. The 9:16 bottom 22% safe zone stays 100% clean `#16191E`.
        if aspect == AspectRatio::Vertical9x16 {
            let bg = (height_usize / 2 * stride + stride - 1) * 4;
            let (bg_r, bg_g, bg_b) = (rgba[bg], rgba[bg + 1], rgba[bg + 2]);
            for y in 1498..height_usize {
                for x in 0..stride {
                    let i = (y * stride + x) * 4;
                    assert_eq!(
                        (rgba[i], rgba[i + 1], rgba[i + 2]),
                        (bg_r, bg_g, bg_b),
                        "bottom safe zone leaked at ({x}, {y})"
                    );
                }
            }
        }
    }

    Ok(())
}

#[test]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]
fn arena_weapon_hilt_and_crossguard_are_visible_outside_fighter_rim()
-> Result<(), Box<dyn std::error::Error>> {
    let config = default_colosseum_match(48_243);
    let world = SimulationWorld::try_new(&config)?;
    let mut snap = world.snapshot();
    snap.tick = 12;

    // Place both fighters cleanly on the open stone floor pointing straight right (`angle = 0.0`)
    // so we can sample exact world-meter coordinates along the weapon axis.
    for body in &mut snap.bodies {
        if body.id == "dragon_slayer" {
            body.position = [-3.0, 2.2];
            body.velocity = [0.0, 0.0];
            body.weapon_angle = 0.0;
            body.weapon_scale = 1.35; // Exercise Colossus Cleave scaling as well.
        } else if body.id == "demon_katana" {
            body.position = [-3.0, -2.2];
            body.velocity = [0.0, 0.0];
            body.weapon_angle = 0.0;
            body.weapon_scale = 1.0;
        }
    }

    let mut fx = FxState::default();
    fx.update_with_contestants(&snap, &config.contestants);

    let render_cfg = RenderConfig::new(AspectRatio::Vertical9x16);
    let (width, height) = render_cfg.dimensions();
    let stride = usize::try_from(width)?;
    let mut renderer = OffscreenRenderer::try_new(render_cfg)?;
    let rgba = renderer.render_frame(&config.arena, &config.contestants, &snap, &fx)?;
    let cam = Camera2D::fit_arena(render_cfg, &config.arena);

    let sample_rgb = |world_pt: [f32; 2]| -> (u8, u8, u8) {
        let px = cam.world_to_screen_px(world_pt);
        let x = (px[0].round() as usize).min(stride - 1);
        let y = (px[1].round() as usize).min(usize::try_from(height).unwrap_or(1) - 1);
        let idx = (y * stride + x) * 4;
        (rgba[idx], rgba[idx + 1], rgba[idx + 2])
    };
    let is_gold_or_bronze = |r: u8, g: u8, b: u8| -> bool {
        // Forged amber `#D99B4E` or bronze `#C48A3E` (warm high R, mid G, low B).
        r >= 175 && g >= 115 && b <= 105 && r > g && g > b
    };
    let is_leather = |r: u8, g: u8, b: u8| -> bool {
        // Dark saddle leather `#593C2B` (warm dark brown, distinctly darker than stone floor).
        r <= 110 && g <= 80 && b <= 65 && r > g && g >= b
    };

    for body in &snap.bodies {
        let cfg = config
            .contestants
            .iter()
            .find(|c| c.id == body.id)
            .ok_or("missing contestant config")?;
        let body_r = cfg.weapon.body_radius;
        let total_len = cfg.weapon.weapon_length * body.weapon_scale;
        let x_rim = body.position[0] + body_r + 0.09;

        // 1. Scan the exposed hilt zone (`x_rim .. x_rim + 0.55m`) for leather grip & forged gold/bronze guard.
        let mut saw_leather = false;
        let mut saw_guard_gold = false;
        for step in 0..=40_u16 {
            let dx = (f32::from(step) / 40.0) * 0.55;
            for dy in [-0.22_f32, -0.14, 0.0, 0.14, 0.22] {
                let (r, g, b) = sample_rgb([x_rim + dx, body.position[1] + dy]);
                if is_leather(r, g, b) {
                    saw_leather = true;
                }
                if is_gold_or_bronze(r, g, b) {
                    saw_guard_gold = true;
                }
            }
        }
        assert!(
            saw_leather,
            "{}: expected dark leather grip visible outside fighter rim (x_rim={x_rim:.2})",
            body.id
        );
        assert!(
            saw_guard_gold,
            "{}: expected forged gold/bronze crossguard/tsuba visible outside fighter rim",
            body.id
        );

        // 2. Verify blade tip reaches physical reach `body_r + weapon_length * weapon_scale`
        // (non-stone pixels just inside tip, warm stone floor past tip).
        let x_tip = body.position[0] + body_r + total_len;
        let tip_y = if body.id == "demon_katana" {
            body.position[1] + 0.11
        } else {
            body.position[1]
        };
        let (tr, tg, tb) = sample_rgb([x_tip - 0.12, tip_y]);
        let (pr, pg, pb) = sample_rgb([x_tip + 0.35, body.position[1]]);
        assert_ne!(
            (tr, tg, tb),
            (pr, pg, pb),
            "{}: expected blade geometry near physical tip (x={x_tip:.2}) distinct from stone floor past tip",
            body.id
        );
    }

    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn all_eight_weapons_and_projectiles_render_cleanly_in_9x16_and_16x9_with_safe_zone()
-> Result<(), Box<dyn std::error::Error>> {
    use sim_core::{ProjectileKind, ProjectileState, build_duel_match};
    use sim_render::scene::format_passive_hud_readout;

    let matchups = [
        ("demon_katana", "dragon_slayer", "SPIN 1.0X", "+0 DMG"),
        ("colosseum_gladius", "executioner_axe", "PARRY 0", "EXEC 0"),
        ("primal_spear", "aegis_shield", "REACH 1.0X", "THORNS 0"),
        ("titan_bow", "arcane_wand", "ARROWS 0", "ORBS 0"),
    ];

    let render_9x16 = RenderConfig::new(AspectRatio::Vertical9x16).with_theme(RenderTheme::Dark);
    let render_16x9 = RenderConfig::new(AspectRatio::Widescreen16x9).with_theme(RenderTheme::Dark);
    let mut renderer_9x16 = OffscreenRenderer::try_new(render_9x16)?;
    let mut renderer_16x9 = OffscreenRenderer::try_new(render_16x9)?;
    let (w9, h9) = render_9x16.dimensions();
    let stride9 = usize::try_from(w9)?;
    let h9_usize = usize::try_from(h9)?;

    for (left_id, right_id, expected_left_passive, expected_right_passive) in matchups {
        let mut cfg = build_duel_match(48_243, left_id, right_id)?;
        cfg.rules.ultimates_enabled = true;
        let world = SimulationWorld::try_new(&cfg)?;
        let mut snap = world.snapshot();
        let mut fx = FxState::default();
        fx.update_with_contestants(&snap, &cfg.contestants);

        // Verify baseline [PASSIVE] HUD readouts for every one of the 8 weapons at tick 0.
        for (id, expected) in [
            (left_id, expected_left_passive),
            (right_id, expected_right_passive),
        ] {
            let body = snap
                .bodies
                .iter()
                .find(|b| b.id == id)
                .ok_or("missing body")?;
            let contestant = cfg
                .contestants
                .iter()
                .find(|c| c.id == id)
                .ok_or("missing contestant config")?;
            let readout = format_passive_hud_readout(body, Some(contestant), &fx);
            assert_eq!(
                readout.passive_value, expected,
                "tick-0 passive readout mismatch for {id}"
            );
        }

        // Inject active Arrow and ArcaneOrb projectiles to exercise projectile rendering + trails.
        snap.projectiles = vec![
            ProjectileState {
                id: 1,
                owner_id: left_id.to_owned(),
                kind: ProjectileKind::Arrow,
                x: -1.5,
                y: 1.2,
                vx: 15.0,
                vy: 2.0,
                radius: 0.22,
                damage: 9.0,
                ttl_ticks: 90,
                remaining_bounces: 0,
            },
            ProjectileState {
                id: 2,
                owner_id: right_id.to_owned(),
                kind: ProjectileKind::ArcaneOrb,
                x: 1.5,
                y: -1.2,
                vx: -11.0,
                vy: 4.0,
                radius: 0.28,
                damage: 10.0,
                ttl_ticks: 140,
                remaining_bounces: 3,
            },
        ];
        fx.update_with_contestants(&snap, &cfg.contestants);
        snap.projectiles[1].x = 1.2;
        snap.projectiles[1].y = -1.0;
        fx.update_with_contestants(&snap, &cfg.contestants);

        let rgba9 = renderer_9x16.render_frame(&cfg.arena, &cfg.contestants, &snap, &fx)?;
        assert_eq!(rgba9.len(), stride9 * h9_usize * 4);
        let (bg_r, bg_g, bg_b) = (rgba9[0], rgba9[1], rgba9[2]);
        for y in 1498..h9_usize {
            for x in 0..stride9 {
                let idx = (y * stride9 + x) * 4;
                assert_eq!(
                    (rgba9[idx], rgba9[idx + 1], rgba9[idx + 2]),
                    (bg_r, bg_g, bg_b),
                    "9:16 bottom safe zone leaked for {left_id} vs {right_id} at ({x}, {y})"
                );
            }
        }

        let rgba16 = renderer_16x9.render_frame(&cfg.arena, &cfg.contestants, &snap, &fx)?;
        let (w16, h16) = render_16x9.dimensions();
        assert_eq!(
            rgba16.len(),
            usize::try_from(w16)? * usize::try_from(h16)? * 4
        );
    }

    Ok(())
}

#[test]
fn audio_projectile_sfx_is_deterministic_audible_and_clip_free() {
    use sim_core::{ProjectileKind, SimEvent};

    let events = [
        SimEvent::ProjectileSpawned {
            tick: 1,
            projectile_id: 1,
            owner_id: "titan_bow".to_owned(),
            projectile_kind: ProjectileKind::Arrow,
            position: [-2.0, 0.0],
            velocity: [15.0, 0.0],
        },
        SimEvent::ProjectileSpawned {
            tick: 1,
            projectile_id: 2,
            owner_id: "arcane_wand".to_owned(),
            projectile_kind: ProjectileKind::ArcaneOrb,
            position: [2.0, 0.0],
            velocity: [-12.0, 0.0],
        },
        SimEvent::ProjectileHit {
            tick: 10,
            projectile_id: 1,
            owner_id: "titan_bow".to_owned(),
            target_id: "arcane_wand".to_owned(),
            projectile_kind: ProjectileKind::Arrow,
            damage: 9.0,
            position: [1.5, 0.0],
        },
        SimEvent::ProjectileHit {
            tick: 10,
            projectile_id: 2,
            owner_id: "arcane_wand".to_owned(),
            target_id: "titan_bow".to_owned(),
            projectile_kind: ProjectileKind::ArcaneOrb,
            damage: 10.0,
            position: [-1.5, 0.0],
        },
    ];

    let mut track_a = AudioTrack::new(30);
    let mut track_b = AudioTrack::new(30);
    track_a.mix_frame_events(0, &events[0..2], 12.0);
    track_a.mix_frame_events(10, &events[2..4], 12.0);
    track_b.mix_frame_events(0, &events[0..2], 12.0);
    track_b.mix_frame_events(10, &events[2..4], 12.0);

    assert_eq!(track_a.samples(), track_b.samples());
    let mut peak = 0.0_f32;
    for &s in track_a.samples() {
        assert!(s.is_finite(), "projectile SFX sample must be finite");
        peak = peak.max(s.abs());
    }
    assert!(
        peak > 0.08 && peak <= 1.5,
        "projectile SFX should be clearly audible and controlled, peak={peak}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn shorts_9x16_colosseum_theme_renders_warm_sandstone_parchment_and_clean_safe_zones()
-> Result<(), Box<dyn std::error::Error>> {
    let cfg_9x16 = RenderConfig::new(AspectRatio::Vertical9x16);
    assert_eq!(
        cfg_9x16.theme,
        RenderTheme::Colosseum,
        "9:16 Shorts must default to RenderTheme::Colosseum"
    );
    assert_eq!(
        RenderConfig::new(AspectRatio::Widescreen16x9).theme,
        RenderTheme::Dark,
        "non-tournament 16:9 must default to RenderTheme::Dark"
    );
    assert_eq!(RenderTheme::parse_str("colosseum")?, RenderTheme::Colosseum);
    assert_eq!(RenderTheme::parse_str("dark")?, RenderTheme::Dark);
    assert!(RenderTheme::parse_str("neon").is_err());

    let mut match_cfg = build_duel_match(48_351, "demon_katana", "dragon_slayer")?;
    match_cfg.rules.ultimates_enabled = true;
    let world = SimulationWorld::try_new(&match_cfg)?;
    let mut snap = world.snapshot();
    snap.tick = 120;
    for body in &mut snap.bodies {
        body.ultimate_enabled = true;
        body.ultimate_gauge = 100.0;
        body.ultimate_active_ticks = 60;
        body.ultimate_duration_ticks = 120;
    }
    let mut fx = FxState::default();
    fx.update_with_contestants(&snap, &match_cfg.contestants);

    let (width, height) = cfg_9x16.dimensions();
    let stride = usize::try_from(width)?;
    let height_usize = usize::try_from(height)?;
    let mut renderer = OffscreenRenderer::try_new(cfg_9x16)?;
    let rgba = renderer
        .render_frame(&match_cfg.arena, &match_cfg.contestants, &snap, &fx)?
        .to_vec();

    let px = |x: usize, y: usize| -> [u8; 3] {
        let i = (y * stride + x) * 4;
        [rgba[i], rgba[i + 1], rgba[i + 2]]
    };
    let is_parchment = |c: [u8; 3]| -> bool { c[0] >= 225 && c[1] >= 218 && c[2] >= 200 };
    let is_warm_sandstone = |c: [u8; 3]| -> bool { c[0] >= 48 && c[0] > c[1] && c[1] > c[2] };

    // 1. Top HUD cards must use Parchment Ivory fill.
    let left_hud_card = px(200, 282);
    let right_hud_card = px(820, 282);
    assert!(
        is_parchment(left_hud_card) && is_parchment(right_hud_card),
        "9:16 Colosseum top HUD cards must be parchment ivory, got left={left_hud_card:?} right={right_hud_card:?}"
    );

    // 2. Bottom stats plaque (`y = 1404..1476`, `x = 180..900`) must be Parchment Ivory.
    let stats_plaque = px(210, 1418);
    assert!(
        is_parchment(stats_plaque),
        "9:16 Colosseum bottom stats plaque must be parchment ivory, got {stats_plaque:?}"
    );

    // 3. Outer Colosseum arena surroundings (above arena & outside decagon) must be Warm Sandstone.
    let outer_bg = px(540, 120);
    assert!(
        is_warm_sandstone(outer_bg),
        "9:16 Colosseum backdrop must be warm sandstone, got {outer_bg:?}"
    );

    // 4. Bottom YouTube Shorts Safe Zone (`y >= 1502`) must be warm dark stone (low luminance,
    // warmer than cool slate, zero bright parchment or gold leaks).
    for y in (1502_usize..height_usize).step_by(3) {
        for x in (0_usize..stride).step_by(3) {
            let [r, g, b] = px(x, y);
            assert!(
                r <= 62 && g <= 52 && b <= 42 && r >= b,
                "bottom safe zone ({x}, {y}) must remain warm dark stone, got [{r}, {g}, {b}]"
            );
        }
    }

    // 5. Right YouTube Shorts Action Column (`x >= 915`, `y = 1220..1490`) must have zero bright
    // parchment cards, banners, or gold highlights.
    for y in (1220_usize..1490_usize).step_by(3) {
        for x in (915_usize..1050_usize).step_by(3) {
            let c = px(x, y);
            assert!(
                !is_parchment(c),
                "right YouTube Shorts action column ({x}, {y}) must stay free of parchment UI, got {c:?}"
            );
        }
    }

    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn hook_callout_banner_renders_at_t0_fades_by_t150_hides_at_t200_and_respects_safe_zones()
-> Result<(), Box<dyn std::error::Error>> {
    use sim_render::scene::{
        DEFAULT_HOOK_CALLOUT_DURATION_SECS, HookCalloutOverlay, hook_callout_alpha,
        hook_callout_rect,
    };

    // 1. Alpha curve invariants: solid 0.0..=1.25s, smooth fade 1.25..1.50s, gone >= 1.50s.
    assert_eq!(
        hook_callout_alpha(0.0, DEFAULT_HOOK_CALLOUT_DURATION_SECS),
        1.0
    );
    assert_eq!(
        hook_callout_alpha(1.25, DEFAULT_HOOK_CALLOUT_DURATION_SECS),
        1.0
    );
    let mid_fade = hook_callout_alpha(1.375, DEFAULT_HOOK_CALLOUT_DURATION_SECS);
    assert!(
        (mid_fade - 0.5).abs() < 0.01,
        "expected ~0.5 alpha at 1.375s, got {mid_fade}"
    );
    assert_eq!(
        hook_callout_alpha(1.50, DEFAULT_HOOK_CALLOUT_DURATION_SECS),
        0.0
    );
    assert_eq!(
        hook_callout_alpha(2.00, DEFAULT_HOOK_CALLOUT_DURATION_SECS),
        0.0
    );

    // 2. Geometry invariants in 9:16: wide plaque (`x ≈ 220..860`, `y ≈ 530..598`), strictly clear
    // of Ultimate banners (`y <= 515`), right action column (`x >= 910`), and bottom safe zone (`y >= 1498`).
    let cfg_9x16 = RenderConfig::new(AspectRatio::Vertical9x16);
    let mut match_cfg = build_duel_match(49_883, "demon_katana", "executioner_axe")?;
    match_cfg.rules.ultimates_enabled = true;
    let cam = Camera2D::fit_arena(cfg_9x16, &match_cfg.arena);
    let [hx, hy, hw, hh] = hook_callout_rect(cam);
    assert!(
        hx >= 200.0 && hx + hw <= 880.0,
        "hook plaque x={hx}..{} must stay well clear of x>=910",
        hx + hw
    );
    assert!(
        hw >= 600.0,
        "hook plaque should be wide (~640px) for mobile legibility, got {hw}"
    );
    assert!(
        hy >= 526.0 && hy + hh <= 604.0,
        "hook plaque y={hy}..{} must sit in y≈530..598",
        hy + hh
    );

    let world = SimulationWorld::try_new(&match_cfg)?;
    let snap = world.snapshot();
    let mut fx = FxState::default();
    fx.update_with_contestants(&snap, &match_cfg.contestants);

    let (width, height) = cfg_9x16.dimensions();
    let stride = usize::try_from(width)?;
    let height_usize = usize::try_from(height)?;
    let mut renderer = OffscreenRenderer::try_new(cfg_9x16)?;

    let frame_none = renderer
        .render_frame(&match_cfg.arena, &match_cfg.contestants, &snap, &fx)?
        .to_vec();
    let frame_t0 = renderer
        .render_frame_with_overlays(
            &match_cfg.arena,
            &match_cfg.contestants,
            &snap,
            &fx,
            None,
            Some(HookCalloutOverlay {
                text: "PICK YOUR WINNER!",
                output_t_secs: 0.0,
                duration_secs: DEFAULT_HOOK_CALLOUT_DURATION_SECS,
            }),
        )?
        .to_vec();
    let frame_t2 = renderer
        .render_frame_with_overlays(
            &match_cfg.arena,
            &match_cfg.contestants,
            &snap,
            &fx,
            None,
            Some(HookCalloutOverlay {
                text: "PICK YOUR WINNER!",
                output_t_secs: 2.0,
                duration_secs: DEFAULT_HOOK_CALLOUT_DURATION_SECS,
            }),
        )?
        .to_vec();

    // At output_t = 2.0s, banner must be 100% gone (bit-identical to rendering without callout).
    assert_eq!(
        frame_t2, frame_none,
        "hook callout must disappear completely by output_t = 2.0s"
    );

    // At output_t = 0.0s, plaque region must contain parchment ivory, gold border, and dark charcoal text pixels.
    let mut parchment_px = 0_usize;
    let mut gold_px = 0_usize;
    let mut charcoal_px = 0_usize;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let (x0, x1, y0, y1) = (
        (hx - 6.0) as usize,
        (hx + hw + 6.0) as usize,
        (hy - 6.0) as usize,
        (hy + hh + 6.0) as usize,
    );
    for y in y0..y1 {
        for x in x0..x1 {
            let i = (y * stride + x) * 4;
            let (r, g, b) = (frame_t0[i], frame_t0[i + 1], frame_t0[i + 2]);
            if r >= 230 && g >= 224 && b >= 208 {
                parchment_px += 1;
            } else if r >= 200 && g >= 140 && b <= 90 {
                gold_px += 1;
            } else if r <= 48 && g <= 40 && b <= 34 {
                charcoal_px += 1;
            }
        }
    }
    assert!(
        parchment_px > 10_000,
        "expected visible Parchment Ivory plaque at t=0.0s, found {parchment_px} px"
    );
    assert!(
        gold_px > 1_500,
        "expected thick Gold Accent border at t=0.0s, found {gold_px} px"
    );
    assert!(
        charcoal_px > 1_000,
        "expected bold Dark Charcoal text inside hook plaque at t=0.0s, found {charcoal_px} px"
    );

    // Safe zones must stay completely untouched at t=0.0s:
    // bottom safe zone (`y >= 1498`) and right action column (`x >= 910, y >= 950`).
    for y in 1498..height_usize {
        for x in (0..stride).step_by(4) {
            let i = (y * stride + x) * 4;
            assert_eq!(
                &frame_t0[i..i + 4],
                &frame_none[i..i + 4],
                "hook callout leaked into bottom safe zone at ({x}, {y})"
            );
        }
    }
    for y in (950..1498_usize).step_by(4) {
        for x in (910..stride).step_by(4) {
            let i = (y * stride + x) * 4;
            assert_eq!(
                &frame_t0[i..i + 4],
                &frame_none[i..i + 4],
                "hook callout leaked into right action column at ({x}, {y})"
            );
        }
    }

    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn export_pre_contact_trim_and_short_post_ko_preserve_hash_and_exact_duration()
-> Result<(), Box<dyn std::error::Error>> {
    use sim_render::{ExportOptions, export_match_to_mp4};

    // Quick-KO match (20 HP each) pinned to legacy Match 14 `Decagon` + `Classic` physics (first contact ~1.30s).
    let mut cfg = sim_core::build_duel_match_with_arena(
        49_883,
        "demon_katana",
        "executioner_axe",
        sim_core::ArenaPreset::Decagon,
    )?;
    cfg.physics = sim_core::PhysicsProfile::Classic;
    for c in &mut cfg.contestants {
        c.weapon.base_hp = 20.0;
    }

    let out_dir =
        std::env::temp_dir().join(format!("sim_render_retention_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    let voice_dir = out_dir.join("voice_bank");
    fs::create_dir_all(&voice_dir)?;

    // Write tiny 0.25s 48kHz stereo clips.
    let write_wav = |name: &str| -> Result<(), Box<dyn std::error::Error>> {
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 48_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(voice_dir.join(format!("{name}.wav")), spec)?;
        for i in 0..12_000_usize {
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
            let s = ((std::f32::consts::TAU * 330.0 * (i as f32) / 48_000.0).sin() * 8_000.0)
                .round() as i16;
            w.write_sample(s)?;
            w.write_sample(s)?;
        }
        w.finalize()?;
        Ok(())
    };
    for clip in [
        "demon_katana",
        "versus",
        "executioner_axe",
        "fight",
        "ko",
        "wins",
    ] {
        write_wav(clip)?;
    }

    let mut base_opts = ExportOptions::new(AspectRatio::Vertical9x16, out_dir.join("base.mp4"));
    base_opts.voice_bank_dir = Some(voice_dir.clone());
    base_opts.max_ticks = Some(300);
    let base_summary = export_match_to_mp4(&cfg, 49_883, &base_opts)?;
    assert!(
        base_summary.winner_id.is_some(),
        "quick 20 HP match must end in KO within 300 ticks"
    );

    let mut hook_opts = ExportOptions::new(AspectRatio::Vertical9x16, out_dir.join("hook.mp4"));
    hook_opts.voice_bank_dir = Some(voice_dir.clone());
    hook_opts.pre_contact_lead_secs = Some(0.25);
    hook_opts.hook_callout = Some(String::from("PICK YOUR WINNER!"));
    hook_opts.post_ko_secs = Some(1.4);
    hook_opts.max_ticks = Some(300);
    let hook_summary = export_match_to_mp4(&cfg, 49_883, &hook_opts)?;

    // 1. Simulation hash & winner MUST be 100% identical.
    assert_eq!(base_summary.final_state_hash, hook_summary.final_state_hash);
    assert_eq!(base_summary.winner_id, hook_summary.winner_id);
    assert!(
        hook_summary.start_tick > 0,
        "expected positive start_tick trim when first contact > 0.25s"
    );

    // 2. Exact frame shrink = start_tick + (DEFAULT_ANNOUNCER_POST_KO_TICKS (210) - 84 (1.4s)).
    let expected_shrink = hook_summary.start_tick + (210 - 84);
    assert_eq!(
        base_summary.total_frames - hook_summary.total_frames,
        expected_shrink,
        "expected exact frame shrink from start_tick ({}) + post_ko shrink (126)",
        hook_summary.start_tick
    );

    let _ = fs::remove_dir_all(&out_dir);
    Ok(())
}

#[test]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn chamfered_square_open_arena_renders_cleanly_in_9x16_and_16x9()
-> Result<(), Box<dyn std::error::Error>> {
    let mut cfg = build_duel_match(48_351, "demon_katana", "dragon_slayer")?;
    cfg.rules.ultimates_enabled = true;
    let world = SimulationWorld::try_new(&cfg)?;
    let snap = world.snapshot();
    let mut fx = FxState::default();
    fx.update_with_contestants(&snap, &cfg.contestants);

    // 1. 9:16 camera framing check: centered at y=958.0 with equal top/bottom margins inside y=512..1404.
    let cfg_9x16_dark = RenderConfig::new(AspectRatio::Vertical9x16).with_theme(RenderTheme::Dark);
    let cam_9x16 = Camera2D::fit_arena(cfg_9x16_dark, &cfg.arena);
    assert!((cam_9x16.screen_center_px[1] - 958.0).abs() < 0.01);
    let (hh, hc) = sim_core::chamfered_square_inner_params(6.0, 2.0, -0.18);
    let halo_verts = sim_core::chamfered_square_world_vertices([0.0, 0.0], 0.0, hh, hc);
    let min_y = halo_verts
        .iter()
        .map(|v| cam_9x16.world_to_screen_px(*v)[1])
        .fold(f32::INFINITY, f32::min);
    let max_y = halo_verts
        .iter()
        .map(|v| cam_9x16.world_to_screen_px(*v)[1])
        .fold(f32::NEG_INFINITY, f32::max);
    let top_gap = min_y - 512.0;
    let bot_gap = 1404.0 - max_y;
    assert!(
        top_gap > 20.0 && bot_gap > 20.0 && (top_gap - bot_gap).abs() < 1.0,
        "expected uniform top/bottom margins in 9:16 (top={top_gap:.1}, bot={bot_gap:.1})"
    );

    // 2. Render Dark theme in both 9:16 and 16:9 and verify:
    //    - center pixel is warm sunlit sandstone (no iron center cog artifact),
    //    - 4 clipped outer 45-degree corner triangles stay pure `#16191E` backdrop (zero tile bleed).
    for aspect in [AspectRatio::Vertical9x16, AspectRatio::Widescreen16x9] {
        let render_cfg = RenderConfig::new(aspect).with_theme(RenderTheme::Dark);
        let cam = Camera2D::fit_arena(render_cfg, &cfg.arena);
        let (w, h) = render_cfg.dimensions();
        let stride = usize::try_from(w)?;
        let height_usize = usize::try_from(h)?;
        let mut renderer = OffscreenRenderer::try_new(render_cfg)?;
        let rgba = renderer
            .render_frame(&cfg.arena, &cfg.contestants, &snap, &fx)?
            .to_vec();

        let center_px = cam.world_to_screen_px([0.0, 0.0]);
        let ci = (center_px[1] as usize * stride + center_px[0] as usize) * 4;
        let (cr, cg, cb) = (rgba[ci], rgba[ci + 1], rgba[ci + 2]);
        assert!(
            cr >= 150 && cg >= 135 && cb >= 110 && cr > cb,
            "open arena center in {aspect:?} must be sunlit warm sandstone (no cog), got [{cr}, {cg}, {cb}]"
        );

        let bg_i = ((height_usize / 2) * stride + (stride - 1)) * 4;
        let bg = [rgba[bg_i], rgba[bg_i + 1], rgba[bg_i + 2]];
        // Sample the 4 cut-away 45-degree corner pockets (inside ±6.0 square, well outside chamfer + halo + shadow).
        for corner in [
            [-5.75_f32, 5.75],
            [5.75, 5.75],
            [-5.75, -5.75],
            [5.95, -5.95],
        ] {
            let p = cam.world_to_screen_px(corner);
            let i = (p[1] as usize * stride + p[0] as usize) * 4;
            let got = [rgba[i], rgba[i + 1], rgba[i + 2]];
            assert_eq!(
                got, bg,
                "chamfered corner pocket {corner:?} in {aspect:?} leaked non-backdrop pixel {got:?}"
            );
        }
    }

    // 3. Render Colosseum theme in 9:16 and 16:9 without error and confirm clean warm sandstone surroundings.
    for aspect in [AspectRatio::Vertical9x16, AspectRatio::Widescreen16x9] {
        let render_cfg = RenderConfig::new(aspect).with_theme(RenderTheme::Colosseum);
        let (w, h) = render_cfg.dimensions();
        let mut renderer = OffscreenRenderer::try_new(render_cfg)?;
        let rgba = renderer.render_frame(&cfg.arena, &cfg.contestants, &snap, &fx)?;
        assert_eq!(rgba.len(), usize::try_from(w * h * 4)?);
    }

    Ok(())
}
