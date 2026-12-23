//! TDD regression tests for Kuro-Neko voice bank support:
//! 1. Offline BGM auto-ducking (`-5.0 dB`, `15 ms` attack, `180 ms` release, exact sample count).
//! 2. `ko_clutch.wav` (`<= 15%` HP) + full-phrase `<winner>_wins.wav`, `fight`/`hajime` rotation,
//!    gentle `40 ms` tail fade-out on short windows, and seamless legacy voice-bank fallback.
//! 3. Deterministic 16:9 tournament intro scheduling (`[round] -> left -> versus -> right`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use sim_render::procedural_sfx::db_to_gain;
use sim_render::{
    AUDIO_SAMPLE_RATE, AnnouncerClipRef, AnnouncerSpec, AnnouncerTrack, BGM_DUCK_ATTACK_SAMPLES,
    BGM_DUCK_GAIN_DB, BGM_DUCK_RELEASE_SAMPLES, BOSS_RAID_CLIP_IDS, GENTLE_TAIL_FADE_OUT_SAMPLES,
    INTRO_GAP_SAMPLES, INTRO_START_SAMPLES, KO_TO_FULL_WINS_GAP_SAMPLES, MatchIntroAnnouncer,
    MatchKoAnnouncer, PHASE_TWO_MINI_KO_CLEARANCE_SAMPLES, PHASE_TWO_SAFE_GAP_SAMPLES,
    RAID_FINALE_FRAMES, RAID_INTRO_FRAMES, RAID_SPOTLIGHT_BASE_FRAMES, SAMPLES_PER_TICK,
    SPOTLIGHT_ROUND_GAP_SAMPLES, TournamentIntroSpec, apply_bgm_auto_ducking,
    opening_callout_clip_id, resolve_raid_finale_frames, resolve_raid_intro_frames,
    resolve_raid_spotlight_frames, schedule_tournament_intro,
};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "sim_render_kuro_{tag}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn write_const_clip(
    dir: &Path,
    name: &str,
    duration_ms: usize,
    amplitude: f32,
) -> Result<(), Box<dyn std::error::Error>> {
    let frames = (AUDIO_SAMPLE_RATE as usize) * duration_ms / 1000;
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: AUDIO_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let path = dir.join(format!("{name}.wav"));
    let mut writer = hound::WavWriter::create(&path, spec)?;
    let sample = (amplitude.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16;
    for _ in 0..frames {
        writer.write_sample(sample)?;
        writer.write_sample(sample)?;
    }
    writer.finalize()?;
    Ok(())
}

fn frame_l(samples: &[f32], frame: usize) -> f32 {
    samples.get(frame.saturating_mul(2)).copied().unwrap_or(0.0)
}

fn window_peak(samples: &[f32], start_frame: usize, end_frame: usize) -> f32 {
    let from = start_frame.saturating_mul(2);
    let to = end_frame.saturating_mul(2).min(samples.len());
    samples
        .get(from..to)
        .unwrap_or(&[])
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0_f32, f32::max)
}

#[test]
fn bgm_auto_ducking_attenuates_5db_with_15ms_attack_180ms_release_and_exact_samples()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = temp_dir("duck")?;
    write_const_clip(&dir, "fight", 500, 0.5)?;
    write_const_clip(&dir, "ko", 500, 0.5)?;

    let total_frames = 240_u64; // 4.00 s
    let ko_tick = 120_u64; // 2.00 s
    let expected_sample_frames = usize::try_from(total_frames)? * SAMPLES_PER_TICK;

    let spec = AnnouncerSpec {
        total_frames,
        ko_tick: Some(ko_tick),
        intro_mode: MatchIntroAnnouncer::FightImmediate,
        ..AnnouncerSpec::default()
    };
    let announcer = AnnouncerTrack::assemble(&dir, &spec);
    assert_eq!(announcer.total_sample_frames(), expected_sample_frames);
    assert_eq!(announcer.active_windows().len(), 2);

    let base_amp = 0.8_f32;
    let mut bgm = vec![base_amp; expected_sample_frames * 2];
    apply_bgm_auto_ducking(&mut bgm, &announcer);

    // Exact sample count preserved (0.000 ms drift) and all finite.
    assert_eq!(bgm.len(), expected_sample_frames * 2);
    assert!(bgm.iter().all(|s| s.is_finite()));

    let target_duck = db_to_gain(BGM_DUCK_GAIN_DB);
    assert!((target_duck - 0.562_341_3).abs() < 1e-4);

    // At t = 1.50 s (well after fight's 0.50 s + 0.18 s release), BGM is fully recovered.
    let recovered_mid = 72_000_usize;
    assert!(
        (frame_l(&bgm, recovered_mid) / base_amp - 1.0).abs() < 1e-4,
        "BGM should be un-ducked between intro and KO"
    );

    let ko_start = usize::try_from(ko_tick)? * SAMPLES_PER_TICK;
    let ko_end = ko_start + 24_000; // 500 ms

    // Mid-attack (7.5 ms = 360 samples) ramps smoothly between 1.0 and -5 dB.
    let mid_attack_gain = frame_l(&bgm, ko_start + BGM_DUCK_ATTACK_SAMPLES / 2) / base_amp;
    let expected_mid = f32::midpoint(1.0, target_duck);
    assert!(
        (mid_attack_gain - expected_mid).abs() < 0.01,
        "mid-attack gain {mid_attack_gain} should be near {expected_mid}"
    );

    // Hold region is attenuated to -5.0 dB (~0.5623x).
    let hold_gain = frame_l(&bgm, ko_start + 2_000) / base_amp;
    assert!(
        (hold_gain - target_duck).abs() < 0.005,
        "hold gain {hold_gain} should match -5.0 dB ({target_duck})"
    );

    // Mid-release (90 ms = 4_320 samples) recovers smoothly back toward 1.0.
    let mid_release_gain = frame_l(&bgm, ko_end + BGM_DUCK_RELEASE_SAMPLES / 2) / base_amp;
    assert!(
        (mid_release_gain - expected_mid).abs() < 0.01,
        "mid-release gain {mid_release_gain} should be near {expected_mid}"
    );

    // After 180 ms release window ends, gain is back to exact 1.0.
    let after_release_gain = frame_l(&bgm, ko_end + BGM_DUCK_RELEASE_SAMPLES + 60) / base_amp;
    assert!(
        (after_release_gain - 1.0).abs() < 1e-4,
        "post-release gain {after_release_gain} should be 1.0"
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn ko_clutch_and_full_wins_trigger_at_threshold_with_legacy_bank_fallback_and_hajime_rotation()
-> Result<(), Box<dyn std::error::Error>> {
    // --- Kuro bank: distinct amplitudes so we can verify exactly which clip was placed ---
    let kuro_dir = temp_dir("kuro_bank")?;
    write_const_clip(&kuro_dir, "fight", 400, 0.25)?;
    write_const_clip(&kuro_dir, "hajime", 450, 0.45)?;
    write_const_clip(&kuro_dir, "ko", 600, 0.35)?;
    write_const_clip(&kuro_dir, "ko_clutch", 850, 0.70)?;
    write_const_clip(&kuro_dir, "aegis_shield_wins", 950, 0.55)?;
    write_const_clip(&kuro_dir, "titan_bow_wins", 900, 0.60)?;

    assert_eq!(opening_callout_clip_id(&kuro_dir, 63_076), "fight");
    assert_eq!(opening_callout_clip_id(&kuro_dir, 63_077), "hajime");

    // 1. Clutch KO (`5/182 = 2.7% <= 15%`) inside 2.0 s post-KO window:
    //    ko_clutch (850ms) + 50ms + aegis_shield_wins (950ms) = 1.85s <= 2.00s (no cut).
    let ko_tick = 180_u64;
    let total_frames = ko_tick + 120;
    let clutch_spec = AnnouncerSpec {
        total_frames,
        left_id: Some(String::from("aegis_shield")),
        right_id: Some(String::from("titan_bow")),
        winner_id: Some(String::from("aegis_shield")),
        winner_hp_ratio: Some(5.0 / 182.0),
        match_seed: 63_077,
        ko_tick: Some(ko_tick),
        intro_mode: MatchIntroAnnouncer::FightImmediate,
        ..AnnouncerSpec::default()
    };
    let clutch = AnnouncerTrack::assemble_with_options(
        &kuro_dir,
        &clutch_spec,
        MatchKoAnnouncer::FitWindow,
        GENTLE_TAIL_FADE_OUT_SAMPLES,
    );
    assert_eq!(
        clutch.total_sample_frames(),
        usize::try_from(total_frames)? * SAMPLES_PER_TICK
    );
    assert_eq!(clutch.clips_loaded(), 3);
    assert!((window_peak(clutch.samples(), 0, 1_200) - 0.45).abs() < 0.02);

    let ko_start = usize::try_from(ko_tick)? * SAMPLES_PER_TICK;
    assert!((window_peak(clutch.samples(), ko_start, ko_start + 4_000) - 0.70).abs() < 0.02);

    let wins_start = ko_start + (850 * 48) + KO_TO_FULL_WINS_GAP_SAMPLES;
    assert_eq!(
        window_peak(clutch.samples(), wins_start - 1_200, wins_start - 200),
        0.0
    );
    assert!(
        (window_peak(clutch.samples(), wins_start + 100, wins_start + 4_000) - 0.55).abs() < 0.02
    );
    let wins_end = wins_start + (950 * 48);
    assert!((window_peak(clutch.samples(), wins_end - 200, wins_end) - 0.55).abs() < 0.02);

    // 2. Boundary (`winner_hp_ratio == 0.15`) triggers `ko_clutch.wav`.
    let boundary = AnnouncerTrack::assemble(
        &kuro_dir,
        &AnnouncerSpec {
            winner_hp_ratio: Some(0.15),
            ..clutch_spec.clone()
        },
    );
    assert!((window_peak(boundary.samples(), ko_start, ko_start + 2_000) - 0.70).abs() < 0.02);

    // 3. Non-clutch KO (`35% > 15%`) with even seed selects `fight.wav` + `ko.wav`.
    let normal = AnnouncerTrack::assemble(
        &kuro_dir,
        &AnnouncerSpec {
            winner_hp_ratio: Some(0.35),
            match_seed: 63_076,
            ..clutch_spec.clone()
        },
    );
    assert!((window_peak(normal.samples(), 0, 1_200) - 0.25).abs() < 0.02);
    assert!((window_peak(normal.samples(), ko_start, ko_start + 2_000) - 0.35).abs() < 0.02);

    // 4. Very short post-KO window (0.5 s) applies gentle 40 ms fade-out to zero.
    let short_total = ko_tick + 30;
    let short = AnnouncerTrack::assemble_with_options(
        &kuro_dir,
        &AnnouncerSpec {
            total_frames: short_total,
            ..clutch_spec
        },
        MatchKoAnnouncer::FitWindow,
        GENTLE_TAIL_FADE_OUT_SAMPLES,
    );
    assert_eq!(
        short.total_sample_frames(),
        usize::try_from(short_total)? * SAMPLES_PER_TICK
    );
    let tail_l = short
        .samples()
        .get(short.samples().len().saturating_sub(2))
        .copied()
        .unwrap_or(1.0);
    assert!(
        tail_l.abs() < 1e-4,
        "expected gentle fade-out, got {tail_l}"
    );

    let _ = fs::remove_dir_all(&kuro_dir);
    Ok(())
}

#[test]
fn legacy_voice_bank_falls_back_cleanly_without_clutch_or_full_wins()
-> Result<(), Box<dyn std::error::Error>> {
    // --- Legacy bank fallback: no `hajime`, no `ko_clutch`, no `*_wins` ---
    let ko_tick = 180_u64;
    let ko_start = usize::try_from(ko_tick)? * SAMPLES_PER_TICK;
    let legacy_dir = temp_dir("legacy_bank")?;
    write_const_clip(&legacy_dir, "fight", 400, 0.30)?;
    write_const_clip(&legacy_dir, "ko", 600, 0.40)?;
    write_const_clip(&legacy_dir, "aegis_shield", 500, 0.50)?;
    write_const_clip(&legacy_dir, "wins", 450, 0.60)?;

    assert_eq!(opening_callout_clip_id(&legacy_dir, 63_077), "fight");

    let legacy_spec = AnnouncerSpec {
        total_frames: ko_tick + 180,
        left_id: Some(String::from("aegis_shield")),
        right_id: Some(String::from("titan_bow")),
        winner_id: Some(String::from("aegis_shield")),
        winner_hp_ratio: Some(0.03),
        match_seed: 63_077,
        ko_tick: Some(ko_tick),
        intro_mode: MatchIntroAnnouncer::FightImmediate,
        ..AnnouncerSpec::default()
    };
    let legacy = AnnouncerTrack::assemble(&legacy_dir, &legacy_spec);
    assert_eq!(
        legacy.total_sample_frames(),
        usize::try_from(ko_tick + 180)? * SAMPLES_PER_TICK
    );
    // fight + ko + aegis_shield + wins = 4 clips loaded cleanly via legacy fallback.
    assert_eq!(legacy.clips_loaded(), 4);
    assert!((window_peak(legacy.samples(), 0, 1_200) - 0.30).abs() < 0.02);
    assert!((window_peak(legacy.samples(), ko_start, ko_start + 2_000) - 0.40).abs() < 0.02);

    let _ = fs::remove_dir_all(&legacy_dir);
    Ok(())
}

#[test]
fn tournament_intro_sequence_schedules_round_left_versus_right_without_overlap()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = temp_dir("tournament_intro")?;
    write_const_clip(&dir, "qf", 500, 0.30)?;
    write_const_clip(&dir, "demon_katana", 600, 0.40)?;
    write_const_clip(&dir, "versus", 400, 0.50)?;
    write_const_clip(&dir, "aegis_shield", 550, 0.60)?;

    let spec = TournamentIntroSpec {
        total_frames: 240, // 4.00 s
        start_sample: INTRO_START_SAMPLES,
        // Request long name `"quarterfinal"` to verify automatic fallback to `"qf.wav"`.
        round_clip_id: Some(String::from("quarterfinal")),
        left_weapon_id: String::from("demon_katana"),
        left_fallback_id: None,
        right_weapon_id: String::from("aegis_shield"),
        right_fallback_id: None,
    };

    let run_a = schedule_tournament_intro(&dir, &spec);
    let run_b = schedule_tournament_intro(&dir, &spec);

    // Deterministic output & exact duration.
    assert_eq!(run_a.samples(), run_b.samples());
    assert_eq!(run_a.total_sample_frames(), 240 * SAMPLES_PER_TICK);
    assert_eq!(run_a.clips_loaded(), 4);

    let windows = run_a.active_windows();
    assert_eq!(windows.len(), 4);

    // Verify exact non-overlapping spacing:
    // round (500ms) -> 80ms gap -> left (600ms) -> 60ms gap -> versus (400ms) -> 60ms gap -> right (550ms).
    let (w0, w1, w2, w3) = match windows {
        [a, b, c, d] => (*a, *b, *c, *d),
        other => return Err(format!("expected 4 windows, got {}", other.len()).into()),
    };
    assert_eq!(w0, (INTRO_START_SAMPLES, INTRO_START_SAMPLES + 24_000));
    assert_eq!(w1.0 - w0.1, SPOTLIGHT_ROUND_GAP_SAMPLES);
    assert_eq!(w1.1 - w1.0, 28_800);
    assert_eq!(w2.0 - w1.1, INTRO_GAP_SAMPLES);
    assert_eq!(w2.1 - w2.0, 19_200);
    assert_eq!(w3.0 - w2.1, INTRO_GAP_SAMPLES);
    assert_eq!(w3.1 - w3.0, 26_400);

    // Also test without round clip: `left -> versus -> right` (3 non-overlapping windows).
    let no_round = schedule_tournament_intro(
        &dir,
        &TournamentIntroSpec {
            round_clip_id: None,
            ..spec
        },
    );
    assert_eq!(no_round.clips_loaded(), 3);
    assert_eq!(no_round.active_windows().len(), 3);
    assert!(no_round.active_windows().windows(2).all(|pair| {
        pair.first()
            .is_some_and(|a| pair.get(1).is_some_and(|b| a.1 < b.0))
    }));

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn kuro_voice_bank_loads_all_18_boss_raid_clips_without_fallback()
-> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(BOSS_RAID_CLIP_IDS.len(), 18);

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .ok_or("workspace root not found")?
        .to_path_buf();
    let kuro_dir = repo_root.join("assets").join("voice_bank_kuro");
    assert!(
        kuro_dir.is_dir(),
        "expected voice bank directory `{}`",
        kuro_dir.display()
    );

    for clip_id in BOSS_RAID_CLIP_IDS {
        let wav_path = kuro_dir.join(format!("{clip_id}.wav"));
        assert!(
            wav_path.is_file(),
            "missing Phase 6E Boss Raid clip `{}`",
            wav_path.display()
        );
        let reader = hound::WavReader::open(&wav_path)?;
        let spec = reader.spec();
        assert_eq!(
            spec.sample_rate, AUDIO_SAMPLE_RATE,
            "{clip_id}.wav must be 48 kHz"
        );
        assert_eq!(spec.channels, 2, "{clip_id}.wav must be 2ch stereo");
        assert_eq!(spec.bits_per_sample, 16, "{clip_id}.wav must be 16-bit PCM");
        let frames = usize::try_from(reader.duration())?;
        assert!(frames > 0, "{clip_id}.wav must not be empty");
        #[allow(clippy::cast_precision_loss)]
        let dur_secs = (frames as f32) / (AUDIO_SAMPLE_RATE as f32);
        if clip_id == "phase_two" {
            assert!(
                (0.70..=1.40).contains(&dur_secs),
                "phase_two.wav duration {dur_secs:.3}s must be punchy within 0.70..=1.40s"
            );
        }

        let mut peak = 0.0_f32;
        for sample in reader.into_samples::<i16>() {
            let s = (f32::from(sample?) / 32_768.0).abs();
            if s > peak {
                peak = s;
            }
        }
        let peak_dbfs = 20.0 * peak.max(1e-9).log10();
        assert!(
            peak_dbfs <= -0.5,
            "{clip_id}.wav peak {peak_dbfs:.2} dBFS exceeds -0.5 dBFS clipping guard"
        );
        assert!(
            peak_dbfs >= -6.0,
            "{clip_id}.wav peak {peak_dbfs:.2} dBFS is unexpectedly quiet"
        );

        let clips = [AnnouncerClipRef {
            primary_id: clip_id.to_owned(),
            fallback_id: None,
            gap_after_samples: 0,
        }];
        let track = AnnouncerTrack::assemble_optional_sequence(&kuro_dir, 180, 0, &clips);
        assert_eq!(
            track.clips_loaded(),
            1,
            "{clip_id}.wav must load cleanly without fallback"
        );
    }

    Ok(())
}

#[test]
fn raid_spotlight_six_wave_uses_wave_4_for_w4_final_wave_for_w6_and_falls_back_cleanly()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = temp_dir("raid_6wave_spotlight")?;
    write_const_clip(&dir, "boss_raid", 900, 0.20)?;
    write_const_clip(&dir, "executioner_axe", 700, 0.25)?;
    write_const_clip(&dir, "wave_1", 500, 0.30)?;
    write_const_clip(&dir, "wave_4", 550, 0.35)?;
    write_const_clip(&dir, "wave_6", 600, 0.45)?;
    write_const_clip(&dir, "final_wave", 650, 0.65)?;
    write_const_clip(&dir, "versus", 300, 0.85)?;
    write_const_clip(&dir, "demon_katana", 400, 0.90)?;

    // 6-Wave W4 (`wave_index = 3`, `total_waves = 6`): MUST choose `wave_4.wav` (amp 0.35), NOT `final_wave.wav`.
    let w4_track = AnnouncerTrack::assemble_raid_spotlight(&dir, 180, 3, 6, "executioner_axe");
    assert_eq!(w4_track.clips_loaded(), 1);
    assert!(
        (window_peak(
            w4_track.samples(),
            INTRO_START_SAMPLES + 100,
            INTRO_START_SAMPLES + 4_000
        ) - 0.35)
            .abs()
            < 0.02,
        "W4 on 6-Wave must play wave_4.wav (amp 0.35), not final_wave.wav"
    );
    assert_eq!(
        AnnouncerTrack::measure_raid_spotlight_samples(&dir, 3, 6, "executioner_axe"),
        550 * 48
    );

    // 6-Wave W6 (`wave_index = 5`, `total_waves = 6`): MUST choose `final_wave.wav` (amp 0.65).
    let w6_track = AnnouncerTrack::assemble_raid_spotlight(&dir, 180, 5, 6, "executioner_axe");
    assert_eq!(w6_track.clips_loaded(), 1);
    assert!(
        (window_peak(
            w6_track.samples(),
            INTRO_START_SAMPLES + 100,
            INTRO_START_SAMPLES + 4_000
        ) - 0.65)
            .abs()
            < 0.02,
        "W6 (final wave) on 6-Wave must prioritize final_wave.wav (amp 0.65)"
    );
    assert_eq!(
        AnnouncerTrack::measure_raid_spotlight_samples(&dir, 5, 6, "executioner_axe"),
        650 * 48
    );

    // Single-wave raid (`total_waves = 1`): `total_waves > 1` is false, so uses `wave_1.wav` (amp 0.30).
    let single_track = AnnouncerTrack::assemble_raid_spotlight(&dir, 180, 0, 1, "executioner_axe");
    assert_eq!(single_track.clips_loaded(), 1);
    assert!(
        (window_peak(
            single_track.samples(),
            INTRO_START_SAMPLES + 100,
            INTRO_START_SAMPLES + 4_000
        ) - 0.30)
            .abs()
            < 0.02,
        "1-wave raid must use wave_1.wav rather than final_wave.wav"
    );

    // Fallback 1: remove `final_wave.wav` -> W6 falls back cleanly to `wave_6.wav` (amp 0.45).
    fs::remove_file(dir.join("final_wave.wav"))?;
    let w6_fallback_wave =
        AnnouncerTrack::assemble_raid_spotlight(&dir, 180, 5, 6, "executioner_axe");
    assert_eq!(w6_fallback_wave.clips_loaded(), 1);
    assert!(
        (window_peak(
            w6_fallback_wave.samples(),
            INTRO_START_SAMPLES + 100,
            INTRO_START_SAMPLES + 4_000
        ) - 0.45)
            .abs()
            < 0.02,
        "missing final_wave.wav must fall back to wave_6.wav (amp 0.45)"
    );

    // Fallback 2: remove `wave_6.wav` too -> W6 falls back to `<boss_weapon>.wav` (amp 0.25).
    fs::remove_file(dir.join("wave_6.wav"))?;
    let w6_fallback_boss =
        AnnouncerTrack::assemble_raid_spotlight(&dir, 180, 5, 6, "executioner_axe");
    assert_eq!(w6_fallback_boss.clips_loaded(), 1);
    assert!(
        (window_peak(
            w6_fallback_boss.samples(),
            INTRO_START_SAMPLES + 100,
            INTRO_START_SAMPLES + 4_000
        ) - 0.25)
            .abs()
            < 0.02,
        "missing final_wave.wav and wave_6.wav must fall back to <boss_weapon>.wav (amp 0.25)"
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn raid_scenes_auto_extend_duration_when_voice_clips_exceed_base_frames()
-> Result<(), Box<dyn std::error::Error>> {
    let long_dir = temp_dir("raid_scene_auto_extend")?;
    write_const_clip(&long_dir, "final_wave", 3_500, 0.5)?;
    write_const_clip(&long_dir, "boss_raid", 2_500, 0.5)?;
    write_const_clip(&long_dir, "executioner_axe", 2_200, 0.5)?;
    write_const_clip(&long_dir, "raid_cleared", 2_200, 0.5)?;
    write_const_clip(&long_dir, "boss_wins", 2_200, 0.5)?;
    write_const_clip(&long_dir, "champion", 1_800, 0.5)?;

    let spot_frames = resolve_raid_spotlight_frames(Some(&long_dir), 5, 6, "executioner_axe");
    assert!(
        spot_frames > RAID_SPOTLIGHT_BASE_FRAMES,
        "long final_wave clip must auto-extend spotlight frames beyond {RAID_SPOTLIGHT_BASE_FRAMES}, got {spot_frames}"
    );
    let intro_frames = resolve_raid_intro_frames(Some(&long_dir), "executioner_axe");
    assert!(
        intro_frames > RAID_INTRO_FRAMES,
        "long raid intro clips must auto-extend intro frames beyond {RAID_INTRO_FRAMES}, got {intro_frames}"
    );
    let finale_frames = resolve_raid_finale_frames(Some(&long_dir), "executioner_axe", true);
    assert!(
        finale_frames > RAID_FINALE_FRAMES,
        "long raid finale clips must auto-extend finale frames beyond {RAID_FINALE_FRAMES}, got {finale_frames}"
    );

    let _ = fs::remove_dir_all(&long_dir);
    Ok(())
}

#[test]
fn boss_phase_two_enrage_schedules_once_and_avoids_intro_mini_ko_and_ko_overlap()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = temp_dir("phase_two_enrage")?;
    write_const_clip(&dir, "fight", 400, 0.25)?;
    write_const_clip(&dir, "hajime", 450, 0.30)?;
    write_const_clip(&dir, "phase_two", 900, 0.60)?;
    write_const_clip(&dir, "ko", 600, 0.75)?;
    write_const_clip(&dir, "boss_wins", 800, 0.50)?;

    // 1. Standard mid-match enrage at tick 180 (3.00s): places `phase_two.wav` once at exact tick.
    let spec = AnnouncerSpec {
        total_frames: 480, // 8.00 s
        match_seed: 1,     // odd seed -> `hajime`
        ko_tick: Some(360),
        phase_two_tick: Some(180),
        mini_ko_ticks: vec![],
        intro_mode: MatchIntroAnnouncer::FightImmediate,
        raid_winner_clip_id: Some(String::from("boss_wins")),
        ..AnnouncerSpec::default()
    };
    let track = AnnouncerTrack::assemble(&dir, &spec);
    // hajime + phase_two + ko + boss_wins = 4 clips.
    assert_eq!(track.clips_loaded(), 4);
    let p2_start = 180 * SAMPLES_PER_TICK;
    assert_eq!(window_peak(track.samples(), p2_start - 800, p2_start), 0.0);
    assert!((window_peak(track.samples(), p2_start + 100, p2_start + 4_000) - 0.60).abs() < 0.02);

    // 2. Early enrage while `hajime` (450 ms = 21_600 samples) is still playing: must queue cleanly
    //    at `hajime_end + PHASE_TWO_SAFE_GAP_SAMPLES` with zero overlap.
    let early_spec = AnnouncerSpec {
        phase_two_tick: Some(10),
        ..spec.clone()
    };
    let early = AnnouncerTrack::assemble(&dir, &early_spec);
    assert_eq!(early.clips_loaded(), 4);
    let hajime_end = 450 * 48;
    let queued_start = hajime_end + PHASE_TWO_SAFE_GAP_SAMPLES;
    assert_eq!(
        window_peak(early.samples(), hajime_end + 10, queued_start - 10),
        0.0,
        "safe gap between hajime and queued phase_two must stay silent"
    );
    assert!(
        (window_peak(early.samples(), queued_start + 100, queued_start + 4_000) - 0.60).abs()
            < 0.02
    );

    // 3. Enrage right on top of a Mini-KO shatter at tick 180: queues cleanly after
    //    `mini_ko_start + PHASE_TWO_MINI_KO_CLEARANCE_SAMPLES`.
    let mini_ko_spec = AnnouncerSpec {
        phase_two_tick: Some(182),
        mini_ko_ticks: vec![180],
        ..spec.clone()
    };
    let after_mini = AnnouncerTrack::assemble(&dir, &mini_ko_spec);
    assert_eq!(after_mini.clips_loaded(), 4);
    let mini_clear = 180 * SAMPLES_PER_TICK + PHASE_TWO_MINI_KO_CLEARANCE_SAMPLES;
    assert_eq!(
        window_peak(
            after_mini.samples(),
            182 * SAMPLES_PER_TICK,
            mini_clear - 10
        ),
        0.0,
        "phase_two must wait until Mini-KO clearance window finishes"
    );
    assert!(
        (window_peak(after_mini.samples(), mini_clear + 100, mini_clear + 4_000) - 0.60).abs()
            < 0.02
    );

    // 4. Enrage immediately before Final KO (5 ticks before `ko_tick = 360`): must NOT overlap `ko`.
    let late_spec = AnnouncerSpec {
        phase_two_tick: Some(358),
        ko_tick: Some(360),
        ..spec.clone()
    };
    let late = AnnouncerTrack::assemble(&dir, &late_spec);
    assert_eq!(
        late.clips_loaded(),
        3,
        "phase_two colliding with imminent Final KO must be skipped cleanly"
    );
    let ko_start = 360 * SAMPLES_PER_TICK;
    assert!(
        (window_peak(late.samples(), ko_start + 100, ko_start + 4_000) - 0.75).abs() < 0.02,
        "Final KO cue must remain uncorrupted"
    );

    // 5. Fallback when `phase_two.wav` is absent: skips quietly with 3 clips loaded.
    fs::remove_file(dir.join("phase_two.wav"))?;
    let fallback = AnnouncerTrack::assemble(&dir, &spec);
    assert_eq!(fallback.clips_loaded(), 3);

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
