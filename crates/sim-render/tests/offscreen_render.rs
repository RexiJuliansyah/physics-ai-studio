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
