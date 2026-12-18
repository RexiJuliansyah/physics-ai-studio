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
