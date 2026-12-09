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
