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
