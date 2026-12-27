//! Regression tests for the procedural SFX engine wired through `AudioTrack`.

#![allow(clippy::indexing_slicing)]

use sim_core::{PhysicsProfile, ProjectileKind, SimEvent, build_duel_match};
use sim_render::procedural_sfx::{
    DUCK_HOLD_SAMPLES, MASTER_CEILING, WALL_CLACK_COOLDOWN_SAMPLES, db_to_gain,
};
use sim_render::{AudioTrack, SAMPLES_PER_TICK, SfxKind, render_sfx_preview};

fn parry(a: &str, b: &str) -> SimEvent {
    SimEvent::Parry {
        tick: 0,
        first_id: a.to_owned(),
        second_id: b.to_owned(),
        position: [0.0, 0.0],
        impact_speed: 12.0,
    }
}

fn impact(attacker: &str, damage: f32) -> SimEvent {
    SimEvent::Impact {
        tick: 0,
        attacker_id: attacker.to_owned(),
        defender_id: String::from("dummy"),
        damage,
        position: [0.0, 0.0],
    }
}

fn ultimate() -> SimEvent {
    SimEvent::UltimateActivated {
        tick: 0,
        runner_id: String::from("dragon_slayer"),
        ultimate_name: String::from("Colossus Cleave"),
        duration_ticks: 180,
        position: [0.0, 0.0],
    }
}

fn peak(samples: &[f32]) -> f32 {
    samples.iter().copied().map(f32::abs).fold(0.0, f32::max)
}

#[track_caller]
fn assert_samples_bit_identical(left: &[f32], right: &[f32]) {
    assert_eq!(left.len(), right.len());
    for (i, (a, b)) in left.iter().zip(right).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "sample {i}");
    }
}

#[test]
fn sfx_preview_is_deterministic_and_mastered_below_minus_1_dbfs() {
    let a = render_sfx_preview(48_209);
    let b = render_sfx_preview(48_209);
    assert_eq!(a.track.samples(), b.track.samples());
    assert_eq!(a.cues.len(), 19);
    assert!(a.cues.windows(2).all(|w| w[0].start_secs < w[1].start_secs));
    let mastered = a.track.mastered_samples();
    assert!(mastered.iter().all(|s| s.is_finite()));
    let p = peak(&mastered);
    assert!(p > 0.3 && p <= MASTER_CEILING, "preview peak {p}");

    let other_seed = render_sfx_preview(7);
    assert_ne!(a.track.samples(), other_seed.track.samples());
}

#[test]
fn dense_ten_hits_per_second_never_clips_after_master() {
    let frames = 60 * 4;
    let mut track = AudioTrack::with_seed(frames, 99);
    let attackers = [
        "demon_katana",
        "dragon_slayer",
        "executioner_axe",
        "primal_spear",
        "aegis_shield",
    ];
    for k in 0..40_u64 {
        let frame = k * 6; // 10 events per second
        let attacker = attackers[usize::try_from(k).unwrap_or(0) % attackers.len()];
        let events = vec![
            parry("colosseum_gladius", "demon_katana"),
            impact(attacker, 28.0),
            SimEvent::ProjectileSpawned {
                tick: frame,
                projectile_id: k,
                owner_id: String::from("titan_bow"),
                projectile_kind: ProjectileKind::Arrow,
                position: [0.0, 0.0],
                velocity: [10.0, 0.0],
            },
        ];
        track.mix_frame_events(frame, &events, 6.0);
    }
    track.mix_frame_events(120, &[ultimate()], 6.0);
    let mastered = track.mastered_samples();
    assert!(mastered.iter().all(|s| s.is_finite()));
    assert!(peak(&mastered) <= MASTER_CEILING);
    assert!(peak(&mastered) > 0.5, "dense exchange must stay loud");
}

#[test]
fn duplicate_events_within_30ms_are_ignored() {
    let single = {
        let mut t = AudioTrack::with_seed(30, 5);
        t.mix_frame_events(0, &[parry("a", "b")], 6.0);
        t
    };
    // Same frame duplicate (event_id 1) is dropped -> identical to a single parry.
    let mut same_frame = AudioTrack::with_seed(30, 5);
    same_frame.mix_frame_events(0, &[parry("a", "b"), parry("a", "b")], 6.0);
    assert_eq!(single.samples(), same_frame.samples());

    // Next frame (16.7 ms) is dropped too.
    let mut next_frame = AudioTrack::with_seed(30, 5);
    next_frame.mix_frame_events(0, &[parry("a", "b")], 6.0);
    next_frame.mix_frame_events(1, &[parry("a", "b")], 6.0);
    assert_eq!(single.samples(), next_frame.samples());

    // Two frames (33 ms) later is allowed.
    let mut later = AudioTrack::with_seed(30, 5);
    later.mix_frame_events(0, &[parry("a", "b")], 6.0);
    later.mix_frame_events(2, &[parry("a", "b")], 6.0);
    assert_ne!(single.samples(), later.samples());
}

#[test]
fn ultimate_ducks_other_sfx_by_6db() {
    let slash_frame = 3_u64;
    let mut slash_only = AudioTrack::with_seed(40, 11);
    slash_only.mix_frame_events(slash_frame, &[impact("demon_katana", 9.0)], 6.0);

    let mut ult_only = AudioTrack::with_seed(40, 11);
    ult_only.mix_frame_events(0, &[ultimate()], 6.0);

    let mut both = AudioTrack::with_seed(40, 11);
    both.mix_frame_events(0, &[ultimate()], 6.0);
    both.mix_frame_events(slash_frame, &[impact("demon_katana", 9.0)], 6.0);

    let start = usize::try_from(slash_frame).unwrap_or(0) * SAMPLES_PER_TICK * 2;
    let end = (DUCK_HOLD_SAMPLES - 200) * 2;
    let mut ratio_sum = 0.0_f32;
    let mut count = 0_u32;
    for i in start..end {
        let dry = slash_only.samples()[i];
        if dry.abs() > 0.05 {
            let ducked = both.samples()[i] - ult_only.samples()[i];
            ratio_sum += ducked / dry;
            count += 1;
        }
    }
    assert!(count > 50);
    let ratio = ratio_sum / f32::from(u16::try_from(count).unwrap_or(u16::MAX));
    assert!(
        (ratio - db_to_gain(-6.0)).abs() < 0.01,
        "duck ratio {ratio} should be -6 dB"
    );
}

#[test]
fn shield_parry_adds_quieter_shield_block_layer() {
    let mut plain = AudioTrack::with_seed(30, 3);
    plain.mix_frame_events(0, &[parry("colosseum_gladius", "demon_katana")], 6.0);
    let mut shield = AudioTrack::with_seed(30, 3);
    shield.mix_frame_events(0, &[parry("aegis_shield", "demon_katana")], 6.0);
    let layer: Vec<f32> = shield
        .samples()
        .iter()
        .zip(plain.samples())
        .map(|(s, p)| s - p)
        .collect();
    let layer_peak = peak(&layer);
    assert!(layer_peak > 0.05, "shield layer must be audible");
    assert!(
        layer_peak < peak(plain.samples()),
        "shield layer must be quieter"
    );
}

#[test]
fn for_match_maps_custom_contestant_ids_to_weapon_archetypes()
-> Result<(), Box<dyn std::error::Error>> {
    let config = build_duel_match(1, "executioner_axe", "demon_katana")?;
    let mut axe = config.contestants[0].clone();
    axe.id = String::from("custom_axe");
    let mut mapped = AudioTrack::for_match(30, 1, &[axe]);
    let mut unmapped = AudioTrack::with_seed(30, 1);
    let ev = [impact("custom_axe", 13.0)];
    mapped.mix_frame_events(0, &ev, 6.0);
    unmapped.mix_frame_events(0, &ev, 6.0);
    // HitHeavy body (110 ms) still rings after SlashLight's fallback (60 ms body) is silent.
    let after_70ms = (48_000 * 70 / 1000) * 2;
    assert!(peak(&mapped.samples()[after_70ms..]) > 1e-3);
    assert!(peak(&unmapped.samples()[after_70ms..]) < 1e-6);
    Ok(())
}

#[test]
fn heavy_crit_is_louder_than_normal_heavy() {
    let mut normal = AudioTrack::with_seed(30, 8);
    normal.mix_frame_events(0, &[impact("dragon_slayer", 14.0)], 6.0);
    let mut crit = AudioTrack::with_seed(30, 8);
    crit.mix_frame_events(0, &[impact("dragon_slayer", 28.0)], 6.0);
    assert!(peak(crit.samples()) > peak(normal.samples()) * 1.1);
}

#[test]
fn bouncy_wall_clack_scales_with_speed_respects_cooldown_and_never_clips() {
    let dur_ms = SfxKind::WallClack.duration_ms();
    assert!(
        (25..=45).contains(&dur_ms),
        "WallClack duration must be in 25..=45 ms, got {dur_ms} ms"
    );
    assert!(
        (3_840..=4_800).contains(&WALL_CLACK_COOLDOWN_SAMPLES),
        "WallClack cooldown must be 80..=100 ms at 48 kHz"
    );

    let bounce = |tick: u64, runner: &str, speed: f32| SimEvent::WallBounce {
        tick,
        runner_id: runner.to_owned(),
        position: [0.0, 0.0],
        speed,
    };

    let mut soft = AudioTrack::with_seed(30, 42).with_physics(PhysicsProfile::Bouncy);
    soft.mix_frame_events(0, &[bounce(0, "demon_katana", 4.0)], 6.0);
    let mut hard = AudioTrack::with_seed(30, 42).with_physics(PhysicsProfile::Bouncy);
    hard.mix_frame_events(0, &[bounce(0, "demon_katana", 17.5)], 6.0);

    let soft_peak = peak(soft.samples());
    let hard_peak = peak(hard.samples());
    assert!(soft_peak > 0.01, "soft WallClack must be non-zero");
    assert!(
        hard_peak > soft_peak * 1.25,
        "hard WallClack ({hard_peak}) must be louder than soft ({soft_peak})"
    );
    // Verify waveform shape (pitch) shifts with speed, not merely amplitude scaling.
    let norm_diff = soft
        .samples()
        .iter()
        .zip(hard.samples())
        .map(|(s, h)| (s / soft_peak - h / hard_peak).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        norm_diff > 0.25,
        "WallClack pitch must shift with impact speed (max normalized diff={norm_diff})"
    );
    assert!(hard_peak <= 1.0, "WallClack must never clip ({hard_peak})");

    // Must sit cleanly below Parry.
    let mut parry_track = AudioTrack::with_seed(30, 42).with_physics(PhysicsProfile::Bouncy);
    parry_track.mix_frame_events(0, &[parry("demon_katana", "dragon_slayer")], 6.0);
    assert!(
        hard_peak < peak(parry_track.samples()) * 0.65,
        "WallClack ({hard_peak}) must sit below Parry ({})",
        peak(parry_track.samples())
    );

    // Per-fighter cooldown (~90 ms = 5.4 frames): frame 4 (66.7 ms) is ignored for same fighter,
    // allowed for a different fighter, and allowed at frame 6 (100 ms) for the same fighter.
    let mut same_early = AudioTrack::with_seed(30, 42).with_physics(PhysicsProfile::Bouncy);
    same_early.mix_frame_events(0, &[bounce(0, "demon_katana", 17.5)], 6.0);
    same_early.mix_frame_events(4, &[bounce(4, "demon_katana", 17.5)], 6.0);
    assert_eq!(hard.samples(), same_early.samples());

    let mut other_fighter = AudioTrack::with_seed(30, 42).with_physics(PhysicsProfile::Bouncy);
    other_fighter.mix_frame_events(0, &[bounce(0, "demon_katana", 17.5)], 6.0);
    other_fighter.mix_frame_events(4, &[bounce(4, "dragon_slayer", 17.5)], 6.0);
    assert_ne!(hard.samples(), other_fighter.samples());

    let mut same_after = AudioTrack::with_seed(30, 42).with_physics(PhysicsProfile::Bouncy);
    same_after.mix_frame_events(0, &[bounce(0, "demon_katana", 17.5)], 6.0);
    same_after.mix_frame_events(6, &[bounce(6, "demon_katana", 17.5)], 6.0);
    assert_ne!(hard.samples(), same_after.samples());

    // Classic retains distinct legacy WallTap voice.
    let mut classic = AudioTrack::with_seed(30, 42).with_physics(PhysicsProfile::Classic);
    classic.mix_frame_events(0, &[bounce(0, "demon_katana", 17.5)], 6.0);
    assert_ne!(hard.samples(), classic.samples());
    assert!(peak(classic.samples()) > 0.01);

    // Mastered output across dense bounces stays strictly <= 1.0 (and <= MASTER_CEILING).
    let mastered = same_after.mastered_samples();
    assert!(mastered.iter().all(|s| s.is_finite()));
    assert!(peak(&mastered) <= MASTER_CEILING);

    // Full dynamic pitch & gain range maps across the tuned `7.0..=13.5 m/s` Bouncy band:
    // `7.0 < 10.25 < 13.5`, and speeds above `13.5` saturate identically to `13.5`.
    let render_at = |speed: f32| {
        let mut tr = AudioTrack::with_seed(30, 42).with_physics(PhysicsProfile::Bouncy);
        tr.mix_frame_events(0, &[bounce(0, "demon_katana", speed)], 6.0);
        tr.samples().to_vec()
    };
    let s_low = render_at(7.0);
    let s_mid = render_at(10.25);
    let s_hi = render_at(13.5);
    let s_over = render_at(18.0);
    assert!(
        peak(&s_mid) > peak(&s_low) * 1.15 && peak(&s_hi) > peak(&s_mid) * 1.15,
        "WallClack gain should expand across 7.0..=13.5 m/s (low={}, mid={}, hi={})",
        peak(&s_low),
        peak(&s_mid),
        peak(&s_hi)
    );
    assert_eq!(
        s_hi, s_over,
        "WallClack intensity should saturate at the 13.5 m/s Bouncy cap"
    );
}

#[test]
fn impact_punch_scales_by_tier_is_deterministic_never_clips_and_preserves_parry() {
    use sim_render::SfxParams;
    use sim_render::hitstop::HitstopTier;
    use sim_render::procedural_sfx::synthesize;

    let dur_ms = SfxKind::ImpactPunch.duration_ms();
    assert!(
        (35..=55).contains(&dur_ms),
        "ImpactPunch duration must be in 35..=55 ms, got {dur_ms} ms"
    );

    let a = synthesize(
        SfxKind::ImpactPunch,
        SfxParams {
            pitch: 1.0,
            intensity: 0.8,
        },
        1234,
    );
    let b = synthesize(
        SfxKind::ImpactPunch,
        SfxParams {
            pitch: 1.0,
            intensity: 0.8,
        },
        1234,
    );
    assert_eq!(a, b);
    assert!(peak(&a) > 0.1);

    let mut norm = AudioTrack::with_seed(30, 55);
    norm.mix_frame_events_with_tier(0, &[impact("demon_katana", 9.0)], 6.0, HitstopTier::Normal);
    let mut heavy = AudioTrack::with_seed(30, 55);
    heavy.mix_frame_events_with_tier(0, &[impact("demon_katana", 9.0)], 6.0, HitstopTier::Heavy);
    let mut ko = AudioTrack::with_seed(30, 55);
    ko.mix_frame_events_with_tier(0, &[impact("demon_katana", 9.0)], 6.0, HitstopTier::Ko);

    let p_norm = peak(norm.samples());
    let p_heavy = peak(heavy.samples());
    let p_ko = peak(ko.samples());
    assert!(p_norm > 0.1);
    assert!(
        p_heavy > p_norm,
        "Heavy punch layer must exceed Normal ({p_heavy} vs {p_norm})"
    );
    assert!(
        p_ko >= p_heavy,
        "KO punch layer must be >= Heavy ({p_ko} vs {p_heavy})"
    );
    assert!(peak(&ko.mastered_samples()) <= MASTER_CEILING);
    assert!(peak(&ko.mastered_samples()) <= 1.0);

    // Parry is NOT layered with ImpactPunch.
    let mut parry_base = AudioTrack::with_seed(30, 55);
    parry_base.mix_frame_events(0, &[parry("demon_katana", "dragon_slayer")], 6.0);
    let mut parry_tiered = AudioTrack::with_seed(30, 55);
    parry_tiered.mix_frame_events_with_tier(
        0,
        &[parry("demon_katana", "dragon_slayer")],
        6.0,
        HitstopTier::Parry,
    );
    assert_eq!(parry_base.samples(), parry_tiered.samples());
}

#[test]
fn synthesize_with_components_matches_synthesize_bit_identically_for_all_14_recipes() {
    use sim_render::procedural_sfx::{SfxParams, synthesize, synthesize_with_components};

    let params_cases = [
        SfxParams::default(),
        SfxParams {
            pitch: 1.12,
            intensity: 0.75,
        },
        SfxParams {
            pitch: 0.86,
            intensity: 0.85,
        },
    ];
    let seeds = [1_u64, 42, 48_209, 76_003];

    let mut total_components = 0_usize;
    for kind in SfxKind::ALL {
        for &params in &params_cases {
            for &seed in &seeds {
                let plain = synthesize(kind, params, seed);
                let detailed = synthesize_with_components(kind, params, seed);
                assert_eq!(
                    plain,
                    detailed.composite,
                    "{} composite must be bit-identical for params={params:?} seed={seed}",
                    kind.label()
                );
                assert!(
                    !detailed.components.is_empty(),
                    "{} must expose additive components",
                    kind.label()
                );
                let mut sum = vec![0.0_f32; plain.len()];
                for comp in &detailed.components {
                    assert_eq!(
                        comp.samples.len(),
                        plain.len(),
                        "{}.{} length mismatch",
                        kind.label(),
                        comp.name
                    );
                    assert!(comp.samples.iter().all(|s| s.is_finite()));
                    for (acc, &s) in sum.iter_mut().zip(&comp.samples) {
                        *acc += s;
                    }
                }
                let max_err = plain
                    .iter()
                    .zip(&sum)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_err <= 1e-6,
                    "{} component sum max_err={max_err} exceeds 1e-6",
                    kind.label()
                );
            }
        }
        total_components += synthesize_with_components(kind, SfxParams::default(), 48_209)
            .components
            .len();
    }
    assert_eq!(
        total_components, 33,
        "all 14 recipes should expose 33 total additive components"
    );
}

#[test]
fn detailed_cooldown_reports_rejection_metadata_and_preserves_allow_semantics() {
    use sim_render::procedural_sfx::EventCooldown;

    let mut cd = EventCooldown::default();
    assert!(
        cd.check_and_allow_detailed(
            SfxKind::HitHeavy,
            "boss_executioner_axe",
            153_600,
            SfxKind::HitHeavy.cooldown_samples()
        )
        .is_ok()
    );
    let rej = cd
        .check_and_allow_detailed(
            SfxKind::HitHeavy,
            "boss_executioner_axe",
            154_400,
            SfxKind::HitHeavy.cooldown_samples(),
        )
        .expect_err("duplicate hit 16.7 ms later must be suppressed");
    assert_eq!(rej.kind, SfxKind::HitHeavy);
    assert_eq!(rej.source_key, "boss_executioner_axe");
    assert_eq!(rej.previous_sample, 153_600);
    assert_eq!(rej.delta_samples, 800);
    assert_eq!(rej.cooldown_samples, SfxKind::HitHeavy.cooldown_samples());
    assert!(
        cd.check_and_allow_detailed(
            SfxKind::HitHeavy,
            "boss_executioner_axe",
            153_600 + SfxKind::HitHeavy.cooldown_samples(),
            SfxKind::HitHeavy.cooldown_samples()
        )
        .is_ok()
    );
}

#[test]
fn float32_wav_preserves_over_unity_peaks_and_data_chunk_parser_handles_fact_chunk()
-> Result<(), Box<dyn std::error::Error>> {
    use sim_render::audio_diag::{wav_data_chunk_range, write_pcm_f32_wav};

    let tmp = std::env::temp_dir().join(format!(
        "kurok_f32_wav_test_{}_{}.wav",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    let samples = [0.0_f32, 2.75_f32, -3.125_f32, 0.5_f32];
    write_pcm_f32_wav(&tmp, 2, &samples)?;
    let bytes = std::fs::read(&tmp)?;
    let _ = std::fs::remove_file(&tmp);

    let (offset, len) = wav_data_chunk_range(&bytes)?;
    assert_eq!(len, samples.len() * 4);
    let payload = &bytes[offset..offset + len];
    let decoded: Vec<f32> = payload
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();
    assert_eq!(decoded, samples);
    Ok(())
}

fn simultaneous_raid_and_suppression_batches() -> (Vec<SimEvent>, Vec<SimEvent>, Vec<SimEvent>) {
    let opening_batch = vec![
        SimEvent::Enraged {
            tick: 1,
            runner_id: String::from("boss_axe"),
            hp_ratio: 0.45,
            position: [0.0, 0.0],
        },
        SimEvent::UltimateActivated {
            tick: 1,
            runner_id: String::from("boss_axe"),
            ultimate_name: String::from("Guillotine Rampage"),
            duration_ticks: 52,
            position: [-1.0, 0.0],
        },
        SimEvent::UltimateActivated {
            tick: 1,
            runner_id: String::from("r1"),
            ultimate_name: String::from("Gladiator Crescent"),
            duration_ticks: 46,
            position: [1.0, 0.0],
        },
        SimEvent::UltimateActivated {
            tick: 1,
            runner_id: String::from("r2"),
            ultimate_name: String::from("Iaido Flash Cut"),
            duration_ticks: 44,
            position: [0.5, 0.0],
        },
        SimEvent::UltimateActivated {
            tick: 1,
            runner_id: String::from("r3"),
            ultimate_name: String::from("Aegis Bastion Nova"),
            duration_ticks: 54,
            position: [-0.5, 0.0],
        },
        SimEvent::UltimateActivated {
            tick: 1,
            runner_id: String::from("r4"),
            ultimate_name: String::from("Cyclone Volley"),
            duration_ticks: 48,
            position: [0.2, 0.0],
        },
        SimEvent::UltimateActivated {
            tick: 1,
            runner_id: String::from("r5"),
            ultimate_name: String::from("Starfall Ricochet"),
            duration_ticks: 54,
            position: [-0.2, 0.0],
        },
    ];
    let combat_batch = vec![
        SimEvent::WallBounce {
            tick: 11,
            runner_id: String::from("r1"),
            position: [2.0, 0.0],
            speed: 1.0,
        },
        SimEvent::Healed {
            tick: 11,
            runner_id: String::from("r1"),
            amount: 3.5,
            position: [0.0, 0.0],
        },
        SimEvent::UltimateEnded {
            tick: 11,
            runner_id: String::from("r2"),
            position: [0.0, 0.0],
        },
        impact("executioner_axe", 15.0),
        impact("executioner_axe", 15.0),
    ];
    let mini_ko_elim = vec![SimEvent::Eliminated {
        tick: 31,
        runner_id: String::from("r2"),
        killer_id: Some(String::from("boss_axe")),
        position: [1.5, 0.0],
    }];
    (opening_batch, combat_batch, mini_ko_elim)
}

#[derive(Default)]
struct DetailedCollector {
    events: Vec<sim_render::audio_diag::AudioEventDetail>,
    voices: Vec<(
        sim_render::audio_diag::EmittedVoiceDetail,
        Vec<f32>,
        Vec<sim_render::audio_diag::SynthesizedComponent>,
    )>,
}

impl sim_render::audio_diag::AudioMixObserver for DetailedCollector {
    fn on_event(&mut self, detail: &sim_render::audio_diag::AudioEventDetail) {
        self.events.push(detail.clone());
    }
    fn want_components(&self, detail: &sim_render::audio_diag::EmittedVoiceDetail) -> bool {
        detail.kind == SfxKind::UltimateTrigger
    }
    fn on_voice(
        &mut self,
        detail: &sim_render::audio_diag::EmittedVoiceDetail,
        mono: &[f32],
        components: &[sim_render::audio_diag::SynthesizedComponent],
    ) {
        self.voices
            .push((detail.clone(), mono.to_vec(), components.to_vec()));
    }
}

fn run_simultaneous_raid_mix() -> (AudioTrack, AudioTrack, DetailedCollector) {
    use sim_render::audio_diag::AudioBatchContext;
    use sim_render::capture::AudioBatchKind;
    use sim_render::hitstop::HitstopTier;

    let (opening_batch, combat_batch, mini_ko_elim) = simultaneous_raid_and_suppression_batches();
    let frames = 80_u64;
    let mut plain = AudioTrack::with_seed(frames, 76_003);
    plain.mix_frame_events_with_tier(0, &opening_batch, 6.0, HitstopTier::None);
    plain.mix_frame_events_with_tier(10, &combat_batch, 6.0, HitstopTier::None);
    plain.mix_frame_events_with_tier(30, &mini_ko_elim, 6.0, HitstopTier::MiniKo);
    plain.apply_tail_fade_out(2_400);

    let mut diag = AudioTrack::with_seed(frames, 76_003);
    let mut obs = DetailedCollector::default();
    let opening_ordinals: Vec<usize> = (0..opening_batch.len()).collect();
    let combat_ordinals: Vec<usize> = (0..combat_batch.len()).collect();
    diag.mix_frame_events_detailed(
        &AudioBatchContext {
            source_index: 0,
            mixer_batch_ordinal: 0,
            batch_kind: AudioBatchKind::All,
            output_frame: 0,
            arena_half_width: 6.0,
            tier: HitstopTier::None,
        },
        &opening_batch,
        &opening_ordinals,
        &mut obs,
    );
    diag.mix_frame_events_detailed(
        &AudioBatchContext {
            source_index: 10,
            mixer_batch_ordinal: 1,
            batch_kind: AudioBatchKind::All,
            output_frame: 10,
            arena_half_width: 6.0,
            tier: HitstopTier::None,
        },
        &combat_batch,
        &combat_ordinals,
        &mut obs,
    );
    diag.mix_frame_events_detailed(
        &AudioBatchContext {
            source_index: 30,
            mixer_batch_ordinal: 2,
            batch_kind: AudioBatchKind::Elimination,
            output_frame: 30,
            arena_half_width: 6.0,
            tier: HitstopTier::MiniKo,
        },
        &mini_ko_elim,
        &[1],
        &mut obs,
    );
    diag.apply_tail_fade_out(2_400);
    (plain, diag, obs)
}

#[test]
fn detailed_mixer_observer_matches_production_and_distinguishes_suppression() {
    use sim_render::audio_diag::{AudioBusKind, EventAudioOutcome, VoiceOrigin};

    let (plain, diag, obs) = run_simultaneous_raid_mix();
    assert_eq!(plain.samples(), diag.samples());
    assert_eq!(plain.mastered_samples(), diag.mastered_samples());
    assert_eq!(diag.tail_fade_samples(), 2_400);
    assert!(matches!(
        obs.events[7].outcome,
        EventAudioOutcome::BelowThreshold {
            metric: "wall_bounce_speed",
            ..
        }
    ));
    assert_eq!(obs.events[8].outcome, EventAudioOutcome::NoRecipe);
    assert_eq!(obs.events[9].outcome, EventAudioOutcome::NoRecipe);
    assert!(matches!(
        obs.events[10].outcome,
        EventAudioOutcome::Emitted { voice_count: 2 }
    ));
    assert!(matches!(
        obs.events[11].outcome,
        EventAudioOutcome::CooldownSuppressed(_)
    ));
    assert_eq!(obs.voices[0].0.bus, AudioBusKind::Sfx);
    assert_eq!(obs.voices[0].2.len(), 2);
    assert_eq!(obs.voices[1].0.bus, AudioBusKind::Ultimate);

    let fallback = obs
        .voices
        .iter()
        .find(|(d, _, _)| d.origin == VoiceOrigin::FallbackKoPunch)
        .expect("MiniKo elimination batch must emit FallbackKoPunch");
    assert_eq!(fallback.0.kind, SfxKind::ImpactPunch);
    assert_eq!(fallback.0.original_event_ordinal, None);
    assert_eq!(
        fallback.0.voice_seed,
        sim_render::procedural_sfx::event_seed(76_003, 30, 0x4B4F_504E)
    );
}

#[test]
fn pre_master_buses_reconstruct_linearly_while_nonlinear_master_and_hpf_state_diverge() {
    use sim_render::procedural_sfx::MasterBus;

    let (_, diag, _) = run_simultaneous_raid_mix();
    assert!(peak(diag.ult_bus()) > 1.0);
    assert_eq!(diag.duck_starts(), &[0]);

    let ducked = diag.sfx_bus_ducked();
    let max_bus_err = diag
        .samples()
        .iter()
        .enumerate()
        .map(|(i, &mix)| (mix - (ducked[i] + diag.ult_bus()[i])).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_bus_err <= 1e-6, "bus error {max_bus_err}");

    let remastered = MasterBus::new().process_interleaved(diag.samples());
    assert_eq!(remastered, diag.mastered_samples());
    let master_sfx = MasterBus::new().process_interleaved(&ducked);
    let master_ult = MasterBus::new().process_interleaved(diag.ult_bus());
    let sum_diff = remastered
        .iter()
        .enumerate()
        .map(|(i, &m)| (m - (master_sfx[i] + master_ult[i])).abs())
        .fold(0.0_f32, f32::max);
    assert!(sum_diff > 0.05);

    let mid_idx = 10 * SAMPLES_PER_TICK * 2;
    let fresh_mid = MasterBus::new().process_interleaved(&diag.samples()[mid_idx..]);
    let sliced_mid = &remastered[mid_idx..];
    let hpf_diff = fresh_mid
        .iter()
        .zip(sliced_mid)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        hpf_diff > 1e-4,
        "mid-match fresh MasterBus must differ from full-match slice due to 60 Hz HPF IIR state (diff={hpf_diff})"
    );
}

#[derive(Default)]
struct ActivationTestCollector {
    events: Vec<sim_render::audio_diag::AudioEventDetail>,
    voices: Vec<(
        sim_render::audio_diag::EmittedVoiceDetail,
        Vec<f32>,
        Vec<sim_render::audio_diag::SynthesizedComponent>,
    )>,
}

impl sim_render::audio_diag::AudioMixObserver for ActivationTestCollector {
    fn on_event(&mut self, detail: &sim_render::audio_diag::AudioEventDetail) {
        self.events.push(detail.clone());
    }
    fn want_components(&self, detail: &sim_render::audio_diag::EmittedVoiceDetail) -> bool {
        matches!(
            detail.kind,
            SfxKind::UltimateTrigger
                | SfxKind::GuillotineRampage
                | SfxKind::IaidoFlashCut
                | SfxKind::SeismicCleave
                | SfxKind::StarfallRicochet
                | SfxKind::CycloneVolley
                | SfxKind::AegisBastionNova
                | SfxKind::TripleSkewer
                | SfxKind::GladiatorCrescent
        )
    }
    fn on_voice(
        &mut self,
        detail: &sim_render::audio_diag::EmittedVoiceDetail,
        mono: &[f32],
        components: &[sim_render::audio_diag::SynthesizedComponent],
    ) {
        self.voices
            .push((detail.clone(), mono.to_vec(), components.to_vec()));
    }
}

fn ult_event(tick: u64, runner_id: &str, name: &str, x: f32) -> SimEvent {
    SimEvent::UltimateActivated {
        tick,
        runner_id: runner_id.to_owned(),
        ultimate_name: name.to_owned(),
        duration_ticks: 52,
        position: [x, 0.0],
    }
}

fn mix_batch(
    track: &mut AudioTrack,
    obs: &mut ActivationTestCollector,
    frame: u64,
    batch_ord: u64,
    events: &[SimEvent],
    tier: sim_render::hitstop::HitstopTier,
) {
    let ordinals: Vec<usize> = (0..events.len()).collect();
    track.mix_frame_events_detailed(
        &sim_render::audio_diag::AudioBatchContext {
            source_index: frame,
            mixer_batch_ordinal: batch_ord,
            batch_kind: sim_render::capture::AudioBatchKind::All,
            output_frame: frame,
            arena_half_width: 6.0,
            tier,
        },
        events,
        &ordinals,
        obs,
    );
}

#[test]
fn signature_axe_activation_selects_guillotine_rampage_across_roles_and_preserves_classic_and_peers()
-> Result<(), Box<dyn std::error::Error>> {
    use sim_core::{FighterRole, UltimateMode, starter_weapon_catalog};
    use sim_render::hitstop::HitstopTier;

    // 1. Normal, Boss, and Raider Executioner Axe all select GuillotineRampage in Signature mode.
    let base_duel = build_duel_match(48_209, "executioner_axe", "aegis_shield")?;
    let mut boss_axe = base_duel.contestants[0].clone();
    boss_axe.id = String::from("boss_executioner_axe");
    boss_axe.role = FighterRole::RaidBoss;
    let mut raider_axe = base_duel.contestants[0].clone();
    raider_axe.id = String::from("raider_1_executioner_axe");
    raider_axe.role = FighterRole::Raider;
    let contestants = vec![
        base_duel.contestants[0].clone(),
        boss_axe,
        raider_axe,
        base_duel.contestants[1].clone(),
    ];

    for runner in [
        "executioner_axe",
        "boss_executioner_axe",
        "raider_1_executioner_axe",
    ] {
        let mut sig = AudioTrack::for_match(40, 48_209, &contestants)
            .with_ultimate_mode(UltimateMode::Signature);
        let mut sig_obs = ActivationTestCollector::default();
        mix_batch(
            &mut sig,
            &mut sig_obs,
            0,
            0,
            &[ult_event(1, runner, "Guillotine Rampage", -1.5)],
            HitstopTier::None,
        );
        assert_eq!(sig_obs.voices.len(), 1);
        assert_eq!(
            sig_obs.voices[0].0.kind,
            SfxKind::GuillotineRampage,
            "Signature Axe runner `{runner}` must select GuillotineRampage"
        );

        // 2. Classic mode preserves UltimateTrigger for every Axe role.
        let mut classic = AudioTrack::for_match(40, 48_209, &contestants)
            .with_ultimate_mode(UltimateMode::Classic);
        let mut classic_obs = ActivationTestCollector::default();
        mix_batch(
            &mut classic,
            &mut classic_obs,
            0,
            0,
            &[ult_event(1, runner, "Guillotine Swing", -1.5)],
            HitstopTier::None,
        );
        assert_eq!(classic_obs.voices.len(), 1);
        assert_eq!(
            classic_obs.voices[0].0.kind,
            SfxKind::UltimateTrigger,
            "Classic Axe runner `{runner}` must retain UltimateTrigger"
        );
    }

    // 3. Starter weapons without custom recipes retain UltimateTrigger.
    for weapon in starter_weapon_catalog() {
        if matches!(
            weapon.id.as_str(),
            "executioner_axe"
                | "demon_katana"
                | "dragon_slayer"
                | "arcane_wand"
                | "titan_bow"
                | "aegis_shield"
                | "primal_spear"
                | "colosseum_gladius"
        ) {
            continue;
        }
        let duel = build_duel_match(48_209, &weapon.id, "executioner_axe")?;
        let mut track = AudioTrack::for_match(40, 48_209, &duel.contestants)
            .with_ultimate_mode(UltimateMode::Signature);
        let mut obs = ActivationTestCollector::default();
        mix_batch(
            &mut track,
            &mut obs,
            0,
            0,
            &[ult_event(1, &weapon.id, "Signature", 1.0)],
            HitstopTier::None,
        );
        assert_eq!(obs.voices.len(), 1);
        assert_eq!(
            obs.voices[0].0.kind,
            SfxKind::UltimateTrigger,
            "Signature weapon `{}` without a custom recipe must retain UltimateTrigger",
            weapon.id
        );
    }
    Ok(())
}

#[test]
fn signature_katana_activation_uses_authoritative_roster_and_preserves_classic()
-> Result<(), Box<dyn std::error::Error>> {
    use sim_core::{FighterRole, UltimateMode};
    use sim_render::hitstop::HitstopTier;

    let duel = build_duel_match(48_209, "demon_katana", "aegis_shield")?;
    let katana = &duel.contestants[0];
    let mut raider = katana.clone();
    raider.id = String::from("raider_2_demon_katana");
    raider.role = FighterRole::Raider;
    let mut duplicate = raider.clone();
    duplicate.id = String::from("second_blade");
    let mut custom = katana.clone();
    custom.id = String::from("custom_blade");
    custom.weapon.id = String::from("custom_rapid_slash");
    let mut wrong_archetype = katana.clone();
    wrong_archetype.id = String::from("wrong_archetype");
    wrong_archetype.weapon.archetype = duel.contestants[1].weapon.archetype;

    let batch = [
        ult_event(1, &katana.id, "Iaido Flash Cut", -2.0),
        ult_event(1, &raider.id, "Iaido Flash Cut", -1.0),
        ult_event(1, &duplicate.id, "Misleading name", 0.0),
        ult_event(1, &custom.id, "Iaido Flash Cut", 1.0),
        ult_event(1, &wrong_archetype.id, "Iaido Flash Cut", 2.0),
        ult_event(1, "raider_3_demon_katana", "Iaido Flash Cut", 3.0),
    ];
    let roster = [katana.clone(), raider, duplicate, custom, wrong_archetype];
    for (mode, expected) in [
        (
            UltimateMode::Signature,
            [
                "iaido-flash-cut",
                "iaido-flash-cut",
                "iaido-flash-cut",
                "ultimate-trigger",
                "ultimate-trigger",
                "ultimate-trigger",
            ],
        ),
        (UltimateMode::Classic, ["ultimate-trigger"; 6]),
    ] {
        let mut track = AudioTrack::for_match(40, 48_209, &roster).with_ultimate_mode(mode);
        let mut obs = ActivationTestCollector::default();
        mix_batch(&mut track, &mut obs, 0, 0, &batch, HitstopTier::None);
        let actual: Vec<_> = obs.voices.iter().map(|(d, _, _)| d.kind.slug()).collect();
        assert_eq!(actual, expected, "{mode:?}");
    }
    Ok(())
}

#[test]
fn seismic_cleave_uses_authoritative_dragon_roster_and_generic_cooldown()
-> Result<(), Box<dyn std::error::Error>> {
    use sim_core::{FighterRole, UltimateMode};
    use sim_render::audio_diag::{AudioBusKind, EventAudioOutcome};
    use sim_render::hitstop::HitstopTier;

    let duel = build_duel_match(48_209, "dragon_slayer", "aegis_shield")?;
    let mut raider = duel.contestants[0].clone();
    raider.id = String::from("raider_1_dragon_slayer");
    raider.role = FighterRole::Raider;
    let mut wrong = raider.clone();
    wrong.id = String::from("dragon_slayer_bad_archetype");
    wrong.weapon.archetype = duel.contestants[1].weapon.archetype;
    let mut custom = raider.clone();
    custom.id = String::from("custom_dragon");
    custom.weapon.id = String::from("another_heavy_blade");
    let roster = [duel.contestants[0].clone(), raider, wrong, custom];
    let batch = roster
        .each_ref()
        .map(|runner| ult_event(1, &runner.id, "Shared Label", -0.5));
    let activation = ult_event(2, "dragon_slayer", "Other Label", -0.5);
    for (mode, expected) in [
        (
            UltimateMode::Signature,
            [
                "seismic-cleave",
                "seismic-cleave",
                "ultimate-trigger",
                "ultimate-trigger",
            ],
        ),
        (UltimateMode::Classic, ["ultimate-trigger"; 4]),
    ] {
        let mut track = AudioTrack::for_match(40, 48_209, &roster).with_ultimate_mode(mode);
        let mut obs = ActivationTestCollector::default();
        mix_batch(&mut track, &mut obs, 0, 0, &batch, HitstopTier::None);
        assert_eq!(
            obs.voices
                .iter()
                .map(|(d, _, _)| d.kind.slug())
                .collect::<Vec<_>>(),
            expected
        );
        assert!(
            obs.voices
                .iter()
                .all(|(d, _, _)| d.bus == AudioBusKind::Ultimate && d.start_sample == 0)
        );
        if mode == UltimateMode::Signature {
            assert_eq!(obs.voices[0].2.len(), 3);
        }
        mix_batch(
            &mut track,
            &mut obs,
            1,
            1,
            std::slice::from_ref(&activation),
            HitstopTier::None,
        );
        assert!(matches!(
            &obs.events[4].outcome,
            EventAudioOutcome::CooldownSuppressed(rejection)
                if rejection.kind == SfxKind::UltimateTrigger && rejection.delta_samples == 800
        ));
        mix_batch(
            &mut track,
            &mut obs,
            2,
            2,
            std::slice::from_ref(&activation),
            HitstopTier::None,
        );
        assert_eq!(obs.voices[4].0.kind.slug(), expected[0]);
        assert_eq!(obs.voices[4].0.start_sample, 1_600);
    }
    Ok(())
}

#[test]
fn seismic_cleave_has_repeatable_same_pass_blade_and_stone_components() {
    use sim_render::procedural_sfx::{SfxParams, synthesize, synthesize_with_components};

    let kind = SfxKind::from_slug("seismic-cleave").expect("registered Signature recipe");
    assert!(SfxKind::SIGNATURE_RECIPES.contains(&kind) && !SfxKind::ALL.contains(&kind));
    assert_eq!(kind.len_samples(), 7_680);
    for seed in [1, 48_209, u64::MAX] {
        for pitch in [0.5, 1.0, 2.0] {
            for intensity in [0.0, 1.0] {
                let params = SfxParams { pitch, intensity };
                let plain = synthesize(kind, params, seed);
                let tapped = synthesize_with_components(kind, params, seed);
                assert_samples_bit_identical(&plain, &synthesize(kind, params, seed));
                assert_samples_bit_identical(&plain, &tapped.composite);
                assert!(plain.iter().all(|sample| sample.is_finite()));
                assert_eq!(plain.last().copied(), Some(0.0));
                assert_eq!(tapped.components.len(), 3);
                for (part, name) in
                    tapped
                        .components
                        .iter()
                        .zip(["blade_pressure", "loaded_air", "stone_grain"])
                {
                    assert_eq!(part.name, name);
                    assert_eq!(part.samples.len(), plain.len());
                    assert!(part.samples.iter().all(|sample| sample.is_finite()));
                    assert!(peak(&part.samples) > 0.001);
                }
                assert!(plain.iter().enumerate().all(|(i, &sample)| {
                    let sum: f64 = tapped
                        .components
                        .iter()
                        .map(|part| f64::from(part.samples[i]))
                        .sum();
                    (f64::from(sample) - sum).abs() <= 1e-6
                }));
            }
        }
    }
}

#[test]
fn starfall_ricochet_uses_authoritative_wand_roster_and_generic_cooldown()
-> Result<(), Box<dyn std::error::Error>> {
    use sim_core::{FighterRole, UltimateMode};
    use sim_render::audio_diag::{AudioBusKind, EventAudioOutcome};
    use sim_render::hitstop::HitstopTier;

    let duel = build_duel_match(48_209, "arcane_wand", "aegis_shield")?;
    let mut raider = duel.contestants[0].clone();
    raider.id = String::from("raider_5_arcane_wand");
    raider.role = FighterRole::Raider;
    let mut wrong = raider.clone();
    wrong.id = String::from("arcane_wand_bad_archetype");
    wrong.weapon.archetype = duel.contestants[1].weapon.archetype;
    let mut custom = raider.clone();
    custom.id = String::from("custom_wand");
    custom.weapon.id = String::from("another_magic_wand");
    let roster = [duel.contestants[0].clone(), raider, wrong, custom];
    let batch = roster
        .each_ref()
        .map(|runner| ult_event(1, &runner.id, "Shared Label", -0.2));
    let activation = ult_event(2, "arcane_wand", "Other Label", -0.2);
    for (mode, expected) in [
        (
            UltimateMode::Signature,
            [
                "starfall-ricochet",
                "starfall-ricochet",
                "ultimate-trigger",
                "ultimate-trigger",
            ],
        ),
        (UltimateMode::Classic, ["ultimate-trigger"; 4]),
    ] {
        let mut track = AudioTrack::for_match(40, 48_209, &roster).with_ultimate_mode(mode);
        let mut obs = ActivationTestCollector::default();
        mix_batch(&mut track, &mut obs, 0, 0, &batch, HitstopTier::None);
        assert_eq!(
            obs.voices
                .iter()
                .map(|(d, _, _)| d.kind.slug())
                .collect::<Vec<_>>(),
            expected
        );
        assert!(
            obs.voices
                .iter()
                .all(|(d, _, _)| d.bus == AudioBusKind::Ultimate && d.start_sample == 0)
        );
        if mode == UltimateMode::Signature {
            assert_eq!(obs.voices[0].2.len(), 3);
        }
        mix_batch(
            &mut track,
            &mut obs,
            1,
            1,
            std::slice::from_ref(&activation),
            HitstopTier::None,
        );
        assert!(matches!(
            &obs.events[4].outcome,
            EventAudioOutcome::CooldownSuppressed(rejection)
                if rejection.kind == SfxKind::UltimateTrigger && rejection.delta_samples == 800
        ));
        mix_batch(
            &mut track,
            &mut obs,
            2,
            2,
            std::slice::from_ref(&activation),
            HitstopTier::None,
        );
        assert_eq!(obs.voices[4].0.kind.slug(), expected[0]);
        assert_eq!(obs.voices[4].0.start_sample, 1_600);
    }
    Ok(())
}

#[test]
fn starfall_ricochet_has_repeatable_same_pass_crystalline_components() {
    use sim_render::procedural_sfx::{SfxParams, synthesize, synthesize_with_components};

    let kind = SfxKind::from_slug("starfall-ricochet").expect("registered Signature recipe");
    assert!(SfxKind::SIGNATURE_RECIPES.contains(&kind) && !SfxKind::ALL.contains(&kind));
    assert_eq!(kind.duration_ms(), 105);
    assert_eq!(kind.len_samples(), 5_040);
    for seed in [1, 48_209, 76_003, u64::MAX] {
        for pitch in [0.5, 1.0, 2.0] {
            for intensity in [0.0, 1.0] {
                let params = SfxParams { pitch, intensity };
                let plain = synthesize(kind, params, seed);
                let tapped = synthesize_with_components(kind, params, seed);
                assert_samples_bit_identical(&plain, &synthesize(kind, params, seed));
                assert_samples_bit_identical(&plain, &tapped.composite);
                assert!(plain.iter().all(|sample| sample.is_finite()));
                assert_eq!(plain.last().copied(), Some(0.0));
                assert_eq!(tapped.components.len(), 3);
                for (part, name) in tapped.components.iter().zip([
                    "arcane_chime",
                    "crystal_sparkle",
                    "star_shimmer",
                ]) {
                    assert_eq!(part.name, name);
                    assert_eq!(part.samples.len(), plain.len());
                    assert!(part.samples.iter().all(|sample| sample.is_finite()));
                    assert!(peak(&part.samples) > 0.001);
                }
                assert!(plain.iter().enumerate().all(|(i, &sample)| {
                    let sum: f64 = tapped
                        .components
                        .iter()
                        .map(|part| f64::from(part.samples[i]))
                        .sum();
                    (f64::from(sample) - sum).abs() <= 1e-6
                }));
            }
        }
    }
    let voice = synthesize(kind, SfxParams::default(), 48_209);
    let low = band_energy_ratio(&voice, 20.0, 250.0);
    let crystal = band_energy_ratio(&voice, 450.0, 2_600.0);
    assert!(low < 0.05, "sub-250 Hz energy too high: {low}");
    assert!(
        crystal > 0.70,
        "crystal 450..2600 Hz identity too low: {crystal}"
    );
}

#[test]
fn cyclone_volley_uses_authoritative_bow_roster_and_generic_cooldown()
-> Result<(), Box<dyn std::error::Error>> {
    use sim_core::{FighterRole, UltimateMode};
    use sim_render::audio_diag::{AudioBusKind, EventAudioOutcome};
    use sim_render::hitstop::HitstopTier;

    let duel = build_duel_match(48_209, "titan_bow", "aegis_shield")?;
    let mut raider = duel.contestants[0].clone();
    raider.id = String::from("raider_4_titan_bow");
    raider.role = FighterRole::Raider;
    let mut wrong = raider.clone();
    wrong.id = String::from("titan_bow_bad_archetype");
    wrong.weapon.archetype = duel.contestants[1].weapon.archetype;
    let mut custom = raider.clone();
    custom.id = String::from("custom_bow");
    custom.weapon.id = String::from("another_longbow");
    let roster = [duel.contestants[0].clone(), raider, wrong, custom];
    let batch = roster
        .each_ref()
        .map(|runner| ult_event(1, &runner.id, "Shared Label", 0.2));
    let activation = ult_event(2, "titan_bow", "Other Label", 0.2);
    for (mode, expected) in [
        (
            UltimateMode::Signature,
            [
                "cyclone-volley",
                "cyclone-volley",
                "ultimate-trigger",
                "ultimate-trigger",
            ],
        ),
        (UltimateMode::Classic, ["ultimate-trigger"; 4]),
    ] {
        let mut track = AudioTrack::for_match(40, 48_209, &roster).with_ultimate_mode(mode);
        let mut obs = ActivationTestCollector::default();
        mix_batch(&mut track, &mut obs, 0, 0, &batch, HitstopTier::None);
        assert_eq!(
            obs.voices
                .iter()
                .map(|(d, _, _)| d.kind.slug())
                .collect::<Vec<_>>(),
            expected
        );
        assert!(
            obs.voices
                .iter()
                .all(|(d, _, _)| d.bus == AudioBusKind::Ultimate && d.start_sample == 0)
        );
        if mode == UltimateMode::Signature {
            assert_eq!(obs.voices[0].2.len(), 3);
        }
        mix_batch(
            &mut track,
            &mut obs,
            1,
            1,
            std::slice::from_ref(&activation),
            HitstopTier::None,
        );
        assert!(matches!(
            &obs.events[4].outcome,
            EventAudioOutcome::CooldownSuppressed(rejection)
                if rejection.kind == SfxKind::UltimateTrigger && rejection.delta_samples == 800
        ));
        mix_batch(
            &mut track,
            &mut obs,
            2,
            2,
            std::slice::from_ref(&activation),
            HitstopTier::None,
        );
        assert_eq!(obs.voices[4].0.kind.slug(), expected[0]);
        assert_eq!(obs.voices[4].0.start_sample, 1_600);
    }
    Ok(())
}

#[test]
fn cyclone_volley_has_repeatable_same_pass_string_and_wind_components() {
    use sim_render::procedural_sfx::{SfxParams, synthesize, synthesize_with_components};

    let kind = SfxKind::from_slug("cyclone-volley").expect("registered Signature recipe");
    assert!(SfxKind::SIGNATURE_RECIPES.contains(&kind) && !SfxKind::ALL.contains(&kind));
    assert_eq!(kind.duration_ms(), 85);
    assert_eq!(kind.len_samples(), 4_080);
    for seed in [1, 48_209, 76_003, u64::MAX] {
        for pitch in [0.5, 1.0, 2.0] {
            for intensity in [0.0, 1.0] {
                let params = SfxParams { pitch, intensity };
                let plain = synthesize(kind, params, seed);
                let tapped = synthesize_with_components(kind, params, seed);
                assert_samples_bit_identical(&plain, &synthesize(kind, params, seed));
                assert_samples_bit_identical(&plain, &tapped.composite);
                assert!(plain.iter().all(|sample| sample.is_finite()));
                assert_eq!(plain.last().copied(), Some(0.0));
                assert_eq!(tapped.components.len(), 3);
                for (part, name) in
                    tapped
                        .components
                        .iter()
                        .zip(["string_tension", "bow_fibers", "wind_vane"])
                {
                    assert_eq!(part.name, name);
                    assert_eq!(part.samples.len(), plain.len());
                    assert!(part.samples.iter().all(|sample| sample.is_finite()));
                    assert!(peak(&part.samples) > 0.001);
                }
                assert!(plain.iter().enumerate().all(|(i, &sample)| {
                    let sum: f64 = tapped
                        .components
                        .iter()
                        .map(|part| f64::from(part.samples[i]))
                        .sum();
                    (f64::from(sample) - sum).abs() <= 1e-6
                }));
            }
        }
    }
    let voice = synthesize(kind, SfxParams::default(), 48_209);
    let low = band_energy_ratio(&voice, 20.0, 250.0);
    let aero = band_energy_ratio(&voice, 450.0, 3_500.0);
    assert!(low < 0.05, "sub-250 Hz energy too high: {low}");
    assert!(
        aero > 0.70,
        "aerodynamic 450..3500 Hz identity too low: {aero}"
    );
}

#[test]
fn aegis_bastion_nova_uses_authoritative_shield_roster_and_generic_cooldown()
-> Result<(), Box<dyn std::error::Error>> {
    use sim_core::{FighterRole, UltimateMode};
    use sim_render::audio_diag::{AudioBusKind, EventAudioOutcome};
    use sim_render::hitstop::HitstopTier;

    let duel = build_duel_match(48_209, "aegis_shield", "titan_bow")?;
    let mut raider = duel.contestants[0].clone();
    raider.id = String::from("raider_3_aegis_shield");
    raider.role = FighterRole::Raider;
    let mut wrong = raider.clone();
    wrong.id = String::from("aegis_shield_bad_archetype");
    wrong.weapon.archetype = duel.contestants[1].weapon.archetype;
    let mut custom = raider.clone();
    custom.id = String::from("custom_shield");
    custom.weapon.id = String::from("another_tower_shield");
    let roster = [duel.contestants[0].clone(), raider, wrong, custom];
    let batch = roster
        .each_ref()
        .map(|runner| ult_event(1, &runner.id, "Shared Label", -0.5));
    let activation = ult_event(2, "aegis_shield", "Other Label", -0.5);
    for (mode, expected) in [
        (
            UltimateMode::Signature,
            [
                "aegis-bastion-nova",
                "aegis-bastion-nova",
                "ultimate-trigger",
                "ultimate-trigger",
            ],
        ),
        (UltimateMode::Classic, ["ultimate-trigger"; 4]),
    ] {
        let mut track = AudioTrack::for_match(40, 48_209, &roster).with_ultimate_mode(mode);
        let mut obs = ActivationTestCollector::default();
        mix_batch(&mut track, &mut obs, 0, 0, &batch, HitstopTier::None);
        assert_eq!(
            obs.voices
                .iter()
                .map(|(d, _, _)| d.kind.slug())
                .collect::<Vec<_>>(),
            expected
        );
        assert!(
            obs.voices
                .iter()
                .all(|(d, _, _)| d.bus == AudioBusKind::Ultimate && d.start_sample == 0)
        );
        if mode == UltimateMode::Signature {
            assert_eq!(obs.voices[0].2.len(), 3);
        }
        mix_batch(
            &mut track,
            &mut obs,
            1,
            1,
            std::slice::from_ref(&activation),
            HitstopTier::None,
        );
        assert!(matches!(
            &obs.events[4].outcome,
            EventAudioOutcome::CooldownSuppressed(rejection)
                if rejection.kind == SfxKind::UltimateTrigger && rejection.delta_samples == 800
        ));
        mix_batch(
            &mut track,
            &mut obs,
            2,
            2,
            std::slice::from_ref(&activation),
            HitstopTier::None,
        );
        assert_eq!(obs.voices[4].0.kind.slug(), expected[0]);
        assert_eq!(obs.voices[4].0.start_sample, 1_600);
    }
    Ok(())
}

#[test]
fn aegis_bastion_nova_has_repeatable_same_pass_shield_seat_components() {
    use sim_render::procedural_sfx::{SfxParams, synthesize, synthesize_with_components};

    let kind = SfxKind::from_slug("aegis-bastion-nova").expect("registered Signature recipe");
    assert!(SfxKind::SIGNATURE_RECIPES.contains(&kind) && !SfxKind::ALL.contains(&kind));
    assert_eq!(kind.duration_ms(), 115);
    assert_eq!(kind.len_samples(), 5_520);
    for seed in [1, 48_209, 76_003, u64::MAX] {
        for pitch in [0.5, 1.0, 2.0] {
            for intensity in [0.0, 1.0] {
                let params = SfxParams { pitch, intensity };
                let plain = synthesize(kind, params, seed);
                let tapped = synthesize_with_components(kind, params, seed);
                assert_samples_bit_identical(&plain, &synthesize(kind, params, seed));
                assert_samples_bit_identical(&plain, &tapped.composite);
                assert!(plain.iter().all(|sample| sample.is_finite()));
                assert_eq!(plain.last().copied(), Some(0.0));
                assert_eq!(tapped.components.len(), 3);
                for (part, name) in
                    tapped
                        .components
                        .iter()
                        .zip(["shield_seat", "bastion_lock", "plate_air"])
                {
                    assert_eq!(part.name, name);
                    assert_eq!(part.samples.len(), plain.len());
                    assert!(part.samples.iter().all(|sample| sample.is_finite()));
                    assert!(peak(&part.samples) > 0.001);
                }
                assert!(plain.iter().enumerate().all(|(i, &sample)| {
                    let sum: f64 = tapped
                        .components
                        .iter()
                        .map(|part| f64::from(part.samples[i]))
                        .sum();
                    (f64::from(sample) - sum).abs() <= 1e-6
                }));
            }
        }
    }
    let voice = synthesize(kind, SfxParams::default(), 48_209);
    let low = band_energy_ratio(&voice, 20.0, 250.0);
    let shield = band_energy_ratio(&voice, 320.0, 2_600.0);
    assert!(low < 0.05, "sub-250 Hz energy too high: {low}");
    assert!(
        shield > 0.75,
        "shield 320..2600 Hz identity too low: {shield}"
    );
}

#[test]
fn triple_skewer_uses_authoritative_spear_roster_and_generic_cooldown()
-> Result<(), Box<dyn std::error::Error>> {
    use sim_core::{FighterRole, UltimateMode};
    use sim_render::audio_diag::{AudioBusKind, EventAudioOutcome};
    use sim_render::hitstop::HitstopTier;

    let duel = build_duel_match(48_209, "primal_spear", "aegis_shield")?;
    let mut raider = duel.contestants[0].clone();
    raider.id = String::from("raider_primal_spear");
    raider.role = FighterRole::Raider;
    let mut wrong = raider.clone();
    wrong.id = String::from("primal_spear_bad_archetype");
    wrong.weapon.archetype = duel.contestants[1].weapon.archetype;
    let mut custom = raider.clone();
    custom.id = String::from("custom_spear");
    custom.weapon.id = String::from("another_lance");
    let roster = [duel.contestants[0].clone(), raider, wrong, custom];
    let batch = roster
        .each_ref()
        .map(|runner| ult_event(1, &runner.id, "Shared Label", 0.3));
    let activation = ult_event(2, "primal_spear", "Other Label", 0.3);
    for (mode, expected) in [
        (
            UltimateMode::Signature,
            [
                "triple-skewer",
                "triple-skewer",
                "ultimate-trigger",
                "ultimate-trigger",
            ],
        ),
        (UltimateMode::Classic, ["ultimate-trigger"; 4]),
    ] {
        let mut track = AudioTrack::for_match(40, 48_209, &roster).with_ultimate_mode(mode);
        let mut obs = ActivationTestCollector::default();
        mix_batch(&mut track, &mut obs, 0, 0, &batch, HitstopTier::None);
        assert_eq!(
            obs.voices
                .iter()
                .map(|(d, _, _)| d.kind.slug())
                .collect::<Vec<_>>(),
            expected
        );
        assert!(
            obs.voices
                .iter()
                .all(|(d, _, _)| d.bus == AudioBusKind::Ultimate && d.start_sample == 0)
        );
        if mode == UltimateMode::Signature {
            assert_eq!(obs.voices[0].2.len(), 3);
        }
        mix_batch(
            &mut track,
            &mut obs,
            1,
            1,
            std::slice::from_ref(&activation),
            HitstopTier::None,
        );
        assert!(matches!(
            &obs.events[4].outcome,
            EventAudioOutcome::CooldownSuppressed(rejection)
                if rejection.kind == SfxKind::UltimateTrigger && rejection.delta_samples == 800
        ));
        mix_batch(
            &mut track,
            &mut obs,
            2,
            2,
            std::slice::from_ref(&activation),
            HitstopTier::None,
        );
        assert_eq!(obs.voices[4].0.kind.slug(), expected[0]);
        assert_eq!(obs.voices[4].0.start_sample, 1_600);
    }
    Ok(())
}

#[test]
fn triple_skewer_has_repeatable_same_pass_tension_and_tip_components() {
    use sim_render::procedural_sfx::{SfxParams, synthesize, synthesize_with_components};

    let kind = SfxKind::from_slug("triple-skewer").expect("registered Signature recipe");
    assert!(SfxKind::SIGNATURE_RECIPES.contains(&kind) && !SfxKind::ALL.contains(&kind));
    assert_eq!(kind.duration_ms(), 70);
    assert_eq!(kind.len_samples(), 3_360);
    for seed in [1, 48_209, 76_003, u64::MAX] {
        for pitch in [0.5, 1.0, 2.0] {
            for intensity in [0.0, 1.0] {
                let params = SfxParams { pitch, intensity };
                let plain = synthesize(kind, params, seed);
                let tapped = synthesize_with_components(kind, params, seed);
                assert_samples_bit_identical(&plain, &synthesize(kind, params, seed));
                assert_samples_bit_identical(&plain, &tapped.composite);
                assert!(plain.iter().all(|sample| sample.is_finite()));
                assert_eq!(plain.last().copied(), Some(0.0));
                assert_eq!(tapped.components.len(), 3);
                for (part, name) in
                    tapped
                        .components
                        .iter()
                        .zip(["spear_tension", "tip_friction", "shaft_reed"])
                {
                    assert_eq!(part.name, name);
                    assert_eq!(part.samples.len(), plain.len());
                    assert!(part.samples.iter().all(|sample| sample.is_finite()));
                    assert!(peak(&part.samples) > 0.001);
                }
                assert!(plain.iter().enumerate().all(|(i, &sample)| {
                    let sum: f64 = tapped
                        .components
                        .iter()
                        .map(|part| f64::from(part.samples[i]))
                        .sum();
                    (f64::from(sample) - sum).abs() <= 1e-6
                }));
            }
        }
    }
    let voice = synthesize(kind, SfxParams::default(), 48_209);
    let low = band_energy_ratio(&voice, 20.0, 250.0);
    let spear = band_energy_ratio(&voice, 550.0, 3_000.0);
    assert!(low < 0.05, "sub-250 Hz energy too high: {low}");
    assert!(spear > 0.75, "spear 550..3000 Hz identity too low: {spear}");
}

#[test]
fn gladiator_crescent_uses_authoritative_gladius_roster_and_generic_cooldown()
-> Result<(), Box<dyn std::error::Error>> {
    use sim_core::{FighterRole, UltimateMode};
    use sim_render::audio_diag::{AudioBusKind, EventAudioOutcome};
    use sim_render::hitstop::HitstopTier;

    let duel = build_duel_match(48_209, "colosseum_gladius", "aegis_shield")?;
    let mut raider = duel.contestants[0].clone();
    raider.id = String::from("raider_1_colosseum_gladius");
    raider.role = FighterRole::Raider;
    let mut wrong = raider.clone();
    wrong.id = String::from("gladius_bad_archetype");
    wrong.weapon.archetype = duel.contestants[1].weapon.archetype;
    let mut custom = raider.clone();
    custom.id = String::from("custom_gladius");
    custom.weapon.id = String::from("another_short_sword");
    let roster = [duel.contestants[0].clone(), raider, wrong, custom];
    let batch = roster
        .each_ref()
        .map(|runner| ult_event(1, &runner.id, "Shared Label", 1.0));
    let activation = ult_event(2, "colosseum_gladius", "Other Label", 1.0);
    for (mode, expected) in [
        (
            UltimateMode::Signature,
            [
                "gladiator-crescent",
                "gladiator-crescent",
                "ultimate-trigger",
                "ultimate-trigger",
            ],
        ),
        (UltimateMode::Classic, ["ultimate-trigger"; 4]),
    ] {
        let mut track = AudioTrack::for_match(40, 48_209, &roster).with_ultimate_mode(mode);
        let mut obs = ActivationTestCollector::default();
        mix_batch(&mut track, &mut obs, 0, 0, &batch, HitstopTier::None);
        assert_eq!(
            obs.voices
                .iter()
                .map(|(d, _, _)| d.kind.slug())
                .collect::<Vec<_>>(),
            expected
        );
        assert!(
            obs.voices
                .iter()
                .all(|(d, _, _)| d.bus == AudioBusKind::Ultimate && d.start_sample == 0)
        );
        if mode == UltimateMode::Signature {
            assert_eq!(obs.voices[0].2.len(), 3);
        }
        mix_batch(
            &mut track,
            &mut obs,
            1,
            1,
            std::slice::from_ref(&activation),
            HitstopTier::None,
        );
        assert!(matches!(
            &obs.events[4].outcome,
            EventAudioOutcome::CooldownSuppressed(rejection)
                if rejection.kind == SfxKind::UltimateTrigger && rejection.delta_samples == 800
        ));
        mix_batch(
            &mut track,
            &mut obs,
            2,
            2,
            std::slice::from_ref(&activation),
            HitstopTier::None,
        );
        assert_eq!(obs.voices[4].0.kind.slug(), expected[0]);
        assert_eq!(obs.voices[4].0.start_sample, 1_600);
    }
    Ok(())
}

#[test]
fn gladiator_crescent_has_repeatable_same_pass_bronze_components() {
    use sim_render::procedural_sfx::{SfxParams, synthesize, synthesize_with_components};

    let kind = SfxKind::from_slug("gladiator-crescent").expect("registered Signature recipe");
    assert!(SfxKind::SIGNATURE_RECIPES.contains(&kind) && !SfxKind::ALL.contains(&kind));
    assert_eq!(kind.duration_ms(), 85);
    assert_eq!(kind.len_samples(), 4_080);
    for seed in [1, 48_209, 76_003, u64::MAX] {
        for pitch in [0.5, 1.0, 2.0] {
            for intensity in [0.0, 1.0] {
                let params = SfxParams { pitch, intensity };
                let plain = synthesize(kind, params, seed);
                let tapped = synthesize_with_components(kind, params, seed);
                assert_samples_bit_identical(&plain, &synthesize(kind, params, seed));
                assert_samples_bit_identical(&plain, &tapped.composite);
                assert!(plain.iter().all(|sample| sample.is_finite()));
                assert_eq!(plain.last().copied(), Some(0.0));
                assert_eq!(tapped.components.len(), 3);
                for (part, name) in
                    tapped
                        .components
                        .iter()
                        .zip(["bronze_modes", "gladius_edge", "bronze_air"])
                {
                    assert_eq!(part.name, name);
                    assert_eq!(part.samples.len(), plain.len());
                    assert!(part.samples.iter().all(|sample| sample.is_finite()));
                    assert!(peak(&part.samples) > 0.001);
                }
                assert!(plain.iter().enumerate().all(|(i, &sample)| {
                    let sum: f64 = tapped
                        .components
                        .iter()
                        .map(|part| f64::from(part.samples[i]))
                        .sum();
                    (f64::from(sample) - sum).abs() <= 1e-6
                }));
            }
        }
    }
    let voice = synthesize(kind, SfxParams::default(), 48_209);
    let low = band_energy_ratio(&voice, 20.0, 250.0);
    let bronze = band_energy_ratio(&voice, 550.0, 2_800.0);
    assert!(low < 0.05, "sub-250 Hz energy too high: {low}");
    assert!(
        bronze > 0.75,
        "bronze 550..2800 Hz identity too low: {bronze}"
    );
}

#[test]
fn signature_axe_activation_preserves_enraged_impact_ko_and_mini_ko_mappings()
-> Result<(), Box<dyn std::error::Error>> {
    use sim_core::UltimateMode;
    use sim_render::audio_diag::{AudioBusKind, VoiceOrigin};
    use sim_render::hitstop::HitstopTier;

    let duel = build_duel_match(48_209, "executioner_axe", "aegis_shield")?;
    let events_enrage = [SimEvent::Enraged {
        tick: 1,
        runner_id: String::from("executioner_axe"),
        hp_ratio: 0.45,
        position: [-1.0, 0.0],
    }];
    let events_impact = [impact("executioner_axe", 15.0)];
    let events_elim = [SimEvent::Eliminated {
        tick: 21,
        runner_id: String::from("aegis_shield"),
        killer_id: Some(String::from("executioner_axe")),
        position: [2.0, 0.0],
    }];

    let run = |mode: UltimateMode| {
        let mut track =
            AudioTrack::for_match(60, 48_209, &duel.contestants).with_ultimate_mode(mode);
        let mut obs = ActivationTestCollector::default();
        mix_batch(
            &mut track,
            &mut obs,
            0,
            0,
            &events_enrage,
            HitstopTier::None,
        );
        mix_batch(
            &mut track,
            &mut obs,
            10,
            1,
            &events_impact,
            HitstopTier::Heavy,
        );
        mix_batch(
            &mut track,
            &mut obs,
            20,
            2,
            &events_elim,
            HitstopTier::MiniKo,
        );
        mix_batch(&mut track, &mut obs, 35, 3, &events_elim, HitstopTier::None);
        (track, obs)
    };

    let (sig_track, sig_obs) = run(UltimateMode::Signature);
    let (cls_track, cls_obs) = run(UltimateMode::Classic);

    // Enraged, generic Impact, Mini-KO + FallbackKoPunch, and Final KO must be bit-identical.
    assert_eq!(sig_track.samples(), cls_track.samples());
    assert_eq!(sig_obs.voices.len(), cls_obs.voices.len());
    assert_eq!(sig_obs.voices[0].0.kind, SfxKind::UltimateTrigger);
    assert_eq!(sig_obs.voices[0].0.bus, AudioBusKind::Sfx);
    assert_eq!(sig_obs.voices[1].0.kind, SfxKind::HitHeavy);
    assert_eq!(sig_obs.voices[2].0.kind, SfxKind::ImpactPunch);
    assert_eq!(sig_obs.voices[3].0.kind, SfxKind::MiniKo);
    assert_eq!(sig_obs.voices[4].0.origin, VoiceOrigin::FallbackKoPunch);
    assert_eq!(sig_obs.voices[4].0.kind, SfxKind::ImpactPunch);
    assert_eq!(sig_obs.voices[5].0.kind, SfxKind::KoFinish);
    Ok(())
}

#[test]
fn signature_axe_activation_resolves_duplicate_misleading_and_unresolved_identities()
-> Result<(), Box<dyn std::error::Error>> {
    use sim_core::UltimateMode;
    use sim_render::hitstop::HitstopTier;

    let axe_duel = build_duel_match(48_209, "executioner_axe", "demon_katana")?;
    let mut dup1 = axe_duel.contestants[0].clone();
    dup1.id = String::from("raider_1_axe");
    let mut dup2 = axe_duel.contestants[0].clone();
    dup2.id = String::from("raider_2_axe");
    // Misleading runner ID: named "executioner_axe" but actually equipped with demon_katana.
    let mut spoof_name = axe_duel.contestants[1].clone();
    spoof_name.id = String::from("executioner_axe");
    // Misleading runner ID: named "raider_2_demon_katana" but actually equipped with executioner_axe!
    let mut disguised_axe = axe_duel.contestants[0].clone();
    disguised_axe.id = String::from("raider_2_demon_katana");
    // Custom weapon ID sharing BattleAxe archetype must NOT select Executioner Axe recipe.
    let mut custom_axe = axe_duel.contestants[0].clone();
    custom_axe.id = String::from("custom_battle_axe_runner");
    custom_axe.weapon.id = String::from("custom_battle_axe");
    // Weapon ID "executioner_axe" paired with a non-BattleAxe archetype must NOT select Axe recipe.
    let mut wrong_arch_axe = axe_duel.contestants[0].clone();
    wrong_arch_axe.id = String::from("wrong_archetype_axe");
    wrong_arch_axe.weapon.archetype = sim_core::WeaponArchetype::HeavyCrush;
    // Duplicate contestant ID where a later non-Axe entry overrides an earlier Axe entry.
    let mut overridden_first = axe_duel.contestants[0].clone();
    overridden_first.id = String::from("overridden_runner");
    let mut overridden_second = custom_axe.clone();
    overridden_second.id = String::from("overridden_runner");

    let roster = vec![
        dup1,
        dup2,
        spoof_name,
        disguised_axe,
        custom_axe,
        wrong_arch_axe,
        overridden_first,
        overridden_second,
    ];
    let mut track =
        AudioTrack::for_match(40, 48_209, &roster).with_ultimate_mode(UltimateMode::Signature);
    let mut obs = ActivationTestCollector::default();
    let batch = [
        ult_event(1, "raider_1_axe", "Guillotine Rampage", -2.0),
        ult_event(1, "raider_2_axe", "Guillotine Rampage", -1.0),
        ult_event(1, "executioner_axe", "Guillotine Rampage", 0.0),
        ult_event(1, "raider_2_demon_katana", "Iaido Flash Cut", 1.0),
        ult_event(1, "custom_battle_axe_runner", "Guillotine Rampage", 2.0),
        ult_event(1, "wrong_archetype_axe", "Guillotine Rampage", 2.5),
        ult_event(1, "overridden_runner", "Guillotine Rampage", 2.8),
        ult_event(1, "missing_unknown_runner", "Guillotine Rampage", 3.0),
    ];
    mix_batch(&mut track, &mut obs, 0, 0, &batch, HitstopTier::None);
    let kinds: Vec<SfxKind> = obs.voices.iter().map(|(d, _, _)| d.kind).collect();
    assert_eq!(
        kinds,
        vec![
            SfxKind::GuillotineRampage, // raider_1_axe (authoritative executioner_axe)
            SfxKind::GuillotineRampage, // raider_2_axe (duplicate authoritative executioner_axe)
            SfxKind::IaidoFlashCut,     // "executioner_axe" runner wielding Demon Katana
            SfxKind::GuillotineRampage, // "raider_2_demon_katana" actually wielding executioner_axe
            SfxKind::UltimateTrigger,   // custom weapon.id with BattleAxe archetype
            SfxKind::UltimateTrigger,   // executioner_axe weapon.id with wrong archetype
            SfxKind::UltimateTrigger,   // overridden duplicate ID now wielding a custom axe
            SfxKind::UltimateTrigger,   // unknown runner absent from roster
        ]
    );

    // No-roster AudioTrack::with_seed must NEVER falsely select Axe even in Signature mode.
    let mut no_roster =
        AudioTrack::with_seed(40, 48_209).with_ultimate_mode(UltimateMode::Signature);
    let mut no_roster_obs = ActivationTestCollector::default();
    mix_batch(
        &mut no_roster,
        &mut no_roster_obs,
        0,
        0,
        &[ult_event(1, "executioner_axe", "Guillotine Rampage", 0.0)],
        HitstopTier::None,
    );
    assert_eq!(no_roster_obs.voices[0].0.kind, SfxKind::UltimateTrigger);
    Ok(())
}

fn build_w6_parity_match() -> Result<sim_core::MatchConfig, Box<dyn std::error::Error>> {
    use sim_core::{
        ArenaPreset, BossRaidConfig, FighterOverride, RaidCarryOverMode, RaidWaveConfig,
        SeedHuntParams, UltimateMode, build_raid_wave_match,
    };
    use std::collections::BTreeMap;

    let raid_cfg = BossRaidConfig {
        title: String::from("W6 Mapping Parity"),
        raid_seed: 2026,
        boss_weapon_id: String::from("executioner_axe"),
        boss_base_overrides: FighterOverride::default(),
        raider_base_overrides: FighterOverride::default(),
        carry_over: RaidCarryOverMode::ResetPerWave,
        ultimates: true,
        ultimate_mode: UltimateMode::Signature,
        physics: PhysicsProfile::Bouncy,
        arena: ArenaPreset::ChamferedSquare,
        waves: vec![RaidWaveConfig {
            label: String::from("W6"),
            raider_weapon_ids: vec![
                String::from("colosseum_gladius"),
                String::from("demon_katana"),
                String::from("aegis_shield"),
                String::from("titan_bow"),
                String::from("arcane_wand"),
            ],
            arena_scale: Some(1.12),
            ..RaidWaveConfig::default()
        }],
        seed_hunt: SeedHuntParams::default(),
        seed_overrides: BTreeMap::new(),
    };
    Ok(build_raid_wave_match(&raid_cfg, 0, 76_003, None, None)?)
}

fn assert_w6_voice_invariants(
    sig_obs: &ActivationTestCollector,
    cls_obs: &ActivationTestCollector,
) {
    use sim_render::audio_diag::AudioBusKind;

    assert_eq!(sig_obs.voices.len(), cls_obs.voices.len());
    for (idx, ((sd, smono, _), (cd, cmono, _))) in
        sig_obs.voices.iter().zip(&cls_obs.voices).enumerate()
    {
        assert_eq!(sd.voice_ordinal, cd.voice_ordinal);
        assert_eq!(sd.origin, cd.origin);
        assert_eq!(sd.source_index, cd.source_index);
        assert_eq!(sd.original_event_ordinal, cd.original_event_ordinal);
        assert_eq!(sd.mixer_batch_ordinal, cd.mixer_batch_ordinal);
        assert_eq!(sd.ordinal_in_batch, cd.ordinal_in_batch);
        assert_eq!(sd.batch_kind, cd.batch_kind);
        assert_eq!(sd.output_frame, cd.output_frame);
        assert_eq!(sd.start_sample, cd.start_sample);
        assert_eq!(sd.hitstop_tier, cd.hitstop_tier);
        assert_eq!(sd.bus, cd.bus);
        assert_eq!(sd.event_seed, cd.event_seed);
        assert_eq!(sd.voice_seed, cd.voice_seed);
        assert_eq!(sd.params, cd.params);
        assert_eq!(sd.variation, cd.variation);
        assert_eq!(sd.gain, cd.gain);
        assert_eq!(sd.output_gain_trim, cd.output_gain_trim);
        assert_eq!(sd.pan, cd.pan);
        assert_eq!(sd.stereo_gains, cd.stereo_gains);
        assert_eq!(sd.parry_combo_stacks, cd.parry_combo_stacks);

        if idx == 1 || idx == 7 {
            assert_eq!(sd.kind, SfxKind::GuillotineRampage);
            assert_eq!(cd.kind, SfxKind::UltimateTrigger);
            assert_eq!(sd.bus, AudioBusKind::Ultimate);
        } else if idx == 2 {
            assert_eq!(sd.kind.slug(), "gladiator-crescent");
            assert_eq!(cd.kind, SfxKind::UltimateTrigger);
            assert_eq!(sd.duration_samples, 4_080);
            assert_eq!(sd.bus, AudioBusKind::Ultimate);
        } else if idx == 3 || idx == 8 {
            assert_eq!(sd.kind.slug(), "iaido-flash-cut");
            assert_eq!(cd.kind, SfxKind::UltimateTrigger);
            assert_eq!(sd.duration_samples, 4_320);
            assert_eq!(sd.bus, AudioBusKind::Ultimate);
        } else if idx == 4 {
            assert_eq!(sd.kind.slug(), "aegis-bastion-nova");
            assert_eq!(cd.kind, SfxKind::UltimateTrigger);
            assert_eq!(sd.duration_samples, 5_520);
            assert_eq!(sd.bus, AudioBusKind::Ultimate);
        } else if idx == 5 {
            assert_eq!(sd.kind.slug(), "cyclone-volley");
            assert_eq!(cd.kind, SfxKind::UltimateTrigger);
            assert_eq!(sd.duration_samples, 4_080);
            assert_eq!(sd.bus, AudioBusKind::Ultimate);
        } else if idx == 6 {
            assert_eq!(sd.kind.slug(), "starfall-ricochet");
            assert_eq!(cd.kind, SfxKind::UltimateTrigger);
            assert_eq!(sd.duration_samples, 5_040);
            assert_eq!(sd.bus, AudioBusKind::Ultimate);
        } else {
            assert_eq!(sd, cd, "voice {idx} metadata must stay unchanged");
            assert_samples_bit_identical(smono, cmono);
        }
    }
}

#[test]
fn signature_activation_preserves_w6_order_cooldown_bus_ducking_and_seed_semantics()
-> Result<(), Box<dyn std::error::Error>> {
    use sim_core::UltimateMode;
    use sim_render::audio_diag::EventAudioOutcome;
    use sim_render::hitstop::HitstopTier;
    use sim_render::procedural_sfx::EVENT_COOLDOWN_SAMPLES;

    let match_cfg = build_w6_parity_match()?;
    let boss_id = match_cfg.contestants[0].id.clone();
    let r_ids: Vec<String> = match_cfg.contestants[1..]
        .iter()
        .map(|c| c.id.clone())
        .collect();

    let opening = vec![
        SimEvent::Enraged {
            tick: 1,
            runner_id: boss_id.clone(),
            hp_ratio: 0.45,
            position: [-1.2, 0.0],
        },
        ult_event(1, &boss_id, "Guillotine Rampage", -1.2),
        ult_event(1, &r_ids[0], "Gladiator Crescent", 1.0),
        ult_event(1, &r_ids[1], "Iaido Flash Cut", 0.5),
        ult_event(1, &r_ids[2], "Aegis Bastion Nova", -0.5),
        ult_event(1, &r_ids[3], "Cyclone Volley", 0.2),
        ult_event(1, &r_ids[4], "Starfall Ricochet", -0.2),
        // Same-frame duplicate activation for boss -> must be cooldown suppressed!
        ult_event(1, &boss_id, "Guillotine Rampage", -1.2),
    ];
    let frame1_dup = [
        ult_event(2, &boss_id, "Guillotine Rampage", -1.2),
        ult_event(2, &r_ids[1], "Iaido Flash Cut", 0.5),
    ];
    let frame2_allowed = [
        ult_event(3, &boss_id, "Guillotine Rampage", -1.2),
        ult_event(3, &r_ids[1], "Iaido Flash Cut", 0.5),
        impact(&r_ids[1], 10.0),
    ];

    let run = |mode: UltimateMode| {
        let mut track =
            AudioTrack::for_match(80, 76_003, &match_cfg.contestants).with_ultimate_mode(mode);
        let mut obs = ActivationTestCollector::default();
        mix_batch(&mut track, &mut obs, 0, 0, &opening, HitstopTier::None);
        mix_batch(&mut track, &mut obs, 1, 1, &frame1_dup, HitstopTier::None);
        mix_batch(
            &mut track,
            &mut obs,
            2,
            2,
            &frame2_allowed,
            HitstopTier::None,
        );
        (track, obs)
    };

    let (sig_track, sig_obs) = run(UltimateMode::Signature);
    let (cls_track, cls_obs) = run(UltimateMode::Classic);

    // Observer-OFF Signature AudioTrack must match observer-ON bit-identically.
    let mut unobserved_sig = AudioTrack::for_match(80, 76_003, &match_cfg.contestants)
        .with_ultimate_mode(UltimateMode::Signature);
    unobserved_sig.mix_frame_events_with_tier(0, &opening, 6.0, HitstopTier::None);
    unobserved_sig.mix_frame_events_with_tier(1, &frame1_dup, 6.0, HitstopTier::None);
    unobserved_sig.mix_frame_events_with_tier(2, &frame2_allowed, 6.0, HitstopTier::None);
    assert_samples_bit_identical(unobserved_sig.samples(), sig_track.samples());
    assert_samples_bit_identical(unobserved_sig.ult_bus(), sig_track.ult_bus());
    assert_samples_bit_identical(
        &unobserved_sig.mastered_samples(),
        &sig_track.mastered_samples(),
    );

    // Exact event count, outcomes, and cooldown rejections (cooldown key stays UltimateTrigger).
    assert_eq!(sig_obs.events, cls_obs.events);
    assert!(matches!(
        &sig_obs.events[7].outcome,
        EventAudioOutcome::CooldownSuppressed(rej)
            if rej.kind == SfxKind::UltimateTrigger
                && rej.source_key == boss_id
                && rej.cooldown_samples == EVENT_COOLDOWN_SAMPLES
                && rej.delta_samples == 0
    ));
    assert!(matches!(
        &sig_obs.events[8].outcome,
        EventAudioOutcome::CooldownSuppressed(rej)
            if rej.kind == SfxKind::UltimateTrigger
                && rej.source_key == boss_id
                && rej.delta_samples == SAMPLES_PER_TICK
    ));
    assert!(matches!(
        &sig_obs.events[9].outcome,
        EventAudioOutcome::CooldownSuppressed(rej)
            if rej.kind == SfxKind::UltimateTrigger
                && rej.source_key == r_ids[1]
                && rej.delta_samples == SAMPLES_PER_TICK
    ));
    assert_eq!(
        sig_obs.events[11].outcome,
        EventAudioOutcome::Emitted { voice_count: 1 }
    );

    assert_eq!(sig_track.duck_starts(), cls_track.duck_starts());
    assert_eq!(
        sig_track.duck_envelope_slice(0, 20_000),
        cls_track.duck_envelope_slice(0, 20_000)
    );
    assert_eq!(sig_track.sfx_bus_raw(), cls_track.sfx_bus_raw());
    assert_w6_voice_invariants(&sig_obs, &cls_obs);
    Ok(())
}

#[test]
fn iaido_flash_cut_components_are_deterministic_and_reconstruct() {
    use sim_render::procedural_sfx::{SfxParams, synthesize, synthesize_with_components};

    let kind = SfxKind::from_slug("iaido-flash-cut").expect("registered Signature recipe");
    assert!(SfxKind::SIGNATURE_RECIPES.contains(&kind));
    assert!(!SfxKind::ALL.contains(&kind));
    assert_eq!(kind.duration_ms(), 90);
    let names = ["unsheathe", "steel_edge", "metal_modes", "air_slice"];
    for seed in [1, 42, 48_209, 76_003, u64::MAX] {
        for pitch in [0.5, 1.0, 2.0] {
            for intensity in [0.0, 1.0] {
                let params = SfxParams { pitch, intensity };
                let plain = synthesize(kind, params, seed);
                let detailed = synthesize_with_components(kind, params, seed);
                assert_samples_bit_identical(&plain, &synthesize(kind, params, seed));
                assert_samples_bit_identical(&plain, &detailed.composite);
                assert_eq!(plain.len(), 4_320);
                assert!(plain.iter().all(|s| s.is_finite()));
                assert_eq!(plain.last().copied(), Some(0.0));
                assert_eq!(detailed.components.len(), names.len());
                for (comp, name) in detailed.components.iter().zip(names) {
                    assert_eq!(comp.name, name);
                    assert_eq!(comp.samples.len(), plain.len());
                    assert!(comp.samples.iter().all(|s| s.is_finite()));
                    assert!(peak(&comp.samples) > 1e-3, "{name} must contribute");
                    assert_eq!(comp.samples.last().copied(), Some(0.0));
                }
                let max_error = plain
                    .iter()
                    .enumerate()
                    .map(|(i, &sample)| {
                        let sum: f64 = detailed
                            .components
                            .iter()
                            .map(|c| f64::from(c.samples[i]))
                            .sum();
                        (f64::from(sample) - sum).abs()
                    })
                    .fold(0.0_f64, f64::max);
                assert!(max_error <= 1e-6, "seed={seed}, {params:?}: {max_error}");
            }
        }
    }
}

fn band_energy_ratio(samples: &[f32], lo_hz: f32, hi_hz: f32) -> f64 {
    use std::f64::consts::TAU;
    let sr = 48_000.0_f64;
    let Ok(sample_count) = u32::try_from(samples.len()) else {
        return 0.0;
    };
    let total_energy: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    if total_energy <= 1e-12 || sample_count == 0 {
        return 0.0;
    }
    let total_len = f64::from(sample_count);
    // Exact Parseval band energy across interior bins k_lo..=k_hi: 2 * |X[k]|^2 / N.
    let mut band_power = 0.0_f64;
    for k in 1..(sample_count / 2) {
        let freq = f64::from(k) * sr / total_len;
        if freq < f64::from(lo_hz) || freq > f64::from(hi_hz) {
            continue;
        }
        let omega = TAU * f64::from(k) / total_len;
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for (i, &s) in samples.iter().enumerate() {
            let idx = f64::from(u32::try_from(i).unwrap_or(0));
            let angle = omega * idx;
            re += f64::from(s) * angle.cos();
            im -= f64::from(s) * angle.sin();
        }
        band_power += (re * re + im * im) * 2.0 / total_len;
    }
    (band_power / total_energy).clamp(0.0, 1.0)
}

#[test]
fn guillotine_rampage_recipe_is_deterministic_finite_bounded_and_midband_iron() {
    use sim_render::procedural_sfx::{SfxParams, synthesize};

    assert_eq!(SfxKind::GuillotineRampage.duration_ms(), 120);
    assert_eq!(SfxKind::GuillotineRampage.len_samples(), 5_760);
    assert_eq!(SfxKind::GuillotineRampage.slug(), "guillotine-rampage");
    assert_eq!(SfxKind::GuillotineRampage.label(), "GuillotineRampage");
    assert_eq!(
        SfxKind::from_slug("guillotine-rampage"),
        Some(SfxKind::GuillotineRampage)
    );
    assert_eq!(
        SfxKind::from_slug("guillotine_rampage"),
        Some(SfxKind::GuillotineRampage)
    );
    assert_eq!(
        SfxKind::from_slug("GuillotineRampage"),
        Some(SfxKind::GuillotineRampage)
    );
    assert_eq!(SfxKind::ALL.len(), 14);
    assert!(!SfxKind::ALL.contains(&SfxKind::GuillotineRampage));

    let a = synthesize(SfxKind::GuillotineRampage, SfxParams::default(), 48_209);
    let b = synthesize(SfxKind::GuillotineRampage, SfxParams::default(), 48_209);
    assert_eq!(a, b, "same seed must be bit-identical");
    assert_eq!(a.len(), 5_760);
    assert!(a.iter().all(|s| s.is_finite()));
    let trim = SfxKind::GuillotineRampage.output_gain();
    let a_peak = peak(&a);
    assert!(
        (0.8 * trim..=1.2 * trim).contains(&a_peak),
        "peak {a_peak} outside micro-variation range (trim={trim})"
    );
    assert_eq!(
        a.last().copied(),
        Some(0.0),
        "final sample must fade cleanly to 0.0"
    );

    let other_seed = synthesize(SfxKind::GuillotineRampage, SfxParams::default(), 76_003);
    assert_ne!(
        a, other_seed,
        "different seeds must produce distinct deterministic variation"
    );

    // Supported pitch & intensity boundaries + non-finite sanitization.
    let boundary_params = [
        SfxParams {
            pitch: 0.5,
            intensity: 0.0,
        },
        SfxParams {
            pitch: 2.0,
            intensity: 1.0,
        },
        SfxParams {
            pitch: 1.0,
            intensity: 0.5,
        },
        SfxParams {
            pitch: f32::NAN,
            intensity: f32::INFINITY,
        },
        SfxParams {
            pitch: -3.0,
            intensity: -2.0,
        },
    ];
    for params in boundary_params {
        let out = synthesize(SfxKind::GuillotineRampage, params, 48_209);
        assert_eq!(out.len(), 5_760);
        assert!(out.iter().all(|s| s.is_finite()));
        assert!(peak(&out) >= 0.8 * trim);
    }

    // Material spectral contrast: less sub-bass (20..250 Hz) and stronger mid-band (350..2500 Hz)
    // than legacy UltimateTrigger.
    let ult = synthesize(SfxKind::UltimateTrigger, SfxParams::default(), 48_209);
    let axe_low = band_energy_ratio(&a, 20.0, 250.0);
    let ult_low = band_energy_ratio(&ult, 20.0, 250.0);
    let axe_mid = band_energy_ratio(&a, 350.0, 2_500.0);
    assert!(
        axe_low < ult_low * 0.35,
        "GuillotineRampage sub-250 Hz ratio ({axe_low:.3}) must be much lower than UltimateTrigger ({ult_low:.3})"
    );
    assert!(
        axe_mid > 0.45,
        "GuillotineRampage mid-band 350..2500 Hz ratio ({axe_mid:.3}) must carry the iron identity"
    );
}

#[test]
fn guillotine_rampage_components_match_synthesize_and_reconstruct_within_1e6() {
    use sim_render::procedural_sfx::{SfxParams, synthesize, synthesize_with_components};

    let expected_names = ["iron_edge", "iron_modes", "low_mid_weight", "blade_air"];
    let params_cases = [
        SfxParams::default(),
        SfxParams {
            pitch: 0.5,
            intensity: 0.0,
        },
        SfxParams {
            pitch: 1.0,
            intensity: 1.0,
        },
        SfxParams {
            pitch: 2.0,
            intensity: 0.5,
        },
    ];
    let seeds = [1_u64, 42, 48_209, 76_003, 99_999];

    for &params in &params_cases {
        for &seed in &seeds {
            let plain = synthesize(SfxKind::GuillotineRampage, params, seed);
            let detailed = synthesize_with_components(SfxKind::GuillotineRampage, params, seed);
            assert_eq!(
                plain, detailed.composite,
                "observed vs unobserved composite must be bit-identical (params={params:?}, seed={seed})"
            );
            let names: Vec<&str> = detailed.components.iter().map(|c| c.name).collect();
            assert_eq!(names, expected_names);

            let mut sum = vec![0.0_f32; plain.len()];
            for comp in &detailed.components {
                assert_eq!(comp.samples.len(), 5_760);
                assert!(comp.samples.iter().all(|s| s.is_finite()));
                assert!(
                    peak(&comp.samples) > 1e-3,
                    "component `{}` must contribute real signal (params={params:?}, seed={seed})",
                    comp.name
                );
                assert_eq!(comp.samples.last().copied(), Some(0.0));
                for (acc, &s) in sum.iter_mut().zip(&comp.samples) {
                    *acc += s;
                }
            }
            let max_err = plain
                .iter()
                .zip(&sum)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err <= 1e-6,
                "GuillotineRampage component reconstruction error {max_err} exceeds 1e-6"
            );
        }
    }
}
