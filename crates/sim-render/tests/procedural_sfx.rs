//! Regression tests for the procedural SFX engine wired through `AudioTrack`.

#![allow(clippy::indexing_slicing)]

use sim_core::{ProjectileKind, SimEvent, build_duel_match};
use sim_render::procedural_sfx::{DUCK_HOLD_SAMPLES, MASTER_CEILING, db_to_gain};
use sim_render::{AudioTrack, SAMPLES_PER_TICK, render_sfx_preview};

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
