//! AC-4a: Offscreen WGPU cel-shaded frame rendering & deterministic SFX synthesis tests.

use std::collections::BTreeSet;
use std::fs;

use sim_core::{SimulationWorld, default_colosseum_match};
use sim_render::{
    AspectRatio, AudioTrack, FxState, OffscreenRenderer, RenderConfig, SAMPLES_PER_TICK,
    align_to_copy_row,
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

    let render_cfg = RenderConfig::new(AspectRatio::Vertical9x16);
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

    let render_9x16 = RenderConfig::new(AspectRatio::Vertical9x16);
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

    // Bodies are sorted alphabetically: index 0 = demon_katana (left, OFF), index 1 = dragon_slayer (right, ON).
    let off_right_gold = count_gold_pixels(&rgba_off, 550, 1030);
    let boss_left_gold = count_gold_pixels(&rgba_boss, 46, 520);
    let boss_right_gold = count_gold_pixels(&rgba_boss, 550, 1030);
    assert_eq!(
        off_right_gold, 0,
        "ULT bar must be completely hidden when ultimates_enabled == false"
    );
    assert_eq!(
        boss_left_gold, 0,
        "Boss Mode challenger card (ultimate_enabled == false) must hide Row 4 ULT bar"
    );
    assert!(
        boss_right_gold > 400,
        "Boss Mode active ultimate card must render amber ULT drain bar, found {boss_right_gold} gold pixels"
    );

    // Verify thin ultimate effect strip (`y = 452..480`) is hidden when OFF & on Boss Mode challenger,
    // visible on the active Boss card, and strictly outside the circular arena rim.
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
    let off_left_strip = count_non_backdrop(&rgba_off, 36, 376, 452, 480);
    let off_right_strip = count_non_backdrop(&rgba_off, 704, 1044, 452, 480);
    let boss_left_strip = count_non_backdrop(&rgba_boss, 36, 376, 452, 480);
    let boss_right_strip = count_non_backdrop(&rgba_boss, 704, 1044, 452, 480);
    assert_eq!(
        off_left_strip + off_right_strip,
        0,
        "ultimate effect strips must be completely hidden when ultimates_enabled == false"
    );
    assert_eq!(
        boss_left_strip, 0,
        "Boss Mode challenger card (OFF) must hide its bottom ultimate effect strip"
    );
    assert!(
        boss_right_strip > 4_000,
        "Boss Mode active ultimate card must render bottom effect strip in y=452..480, found {boss_right_strip} px"
    );
    // Verify clean dark-slate clearance gap between strip bottom (`y = 482`) and arena rim at inner strip corner (`x = 704`).
    let gap_under_right_strip = count_non_backdrop(&rgba_boss, 704, 1044, 484, 494);
    assert_eq!(
        gap_under_right_strip, 0,
        "expected clean dark gap between bottom ultimate effect strip and circular arena rim"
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
    let render_9x16 = RenderConfig::new(AspectRatio::Vertical9x16);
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
