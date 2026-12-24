//! Deterministic 48 kHz stereo SFX track driven exclusively by `SimEvent` logs.
//!
//! Every sound is synthesized procedurally by [`crate::procedural_sfx`] (zero external WAV
//! files) at exact sample offset `frame_index * SAMPLES_PER_TICK` (`800` samples per 60 Hz frame
//! = zero A/V drift). This module maps simulation events to weapon-specific recipes and owns the
//! mixer safeguards: 30 ms event cooldown, parry combo pitch scaling, and ultimate auto-ducking.
//! [`AudioTrack::write_wav`] runs the result through the [`MasterBus`] (60 Hz HPF + soft clip).

// Sample positions are bounded by the match length (< 2^24 frames), so `usize`<->`f32`
// conversions are exact.
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use std::collections::BTreeMap;
use std::path::Path;

use sim_core::{
    ContestantConfig, PhysicsProfile, ProjectileKind, SimEvent, WeaponArchetype,
    starter_weapon_catalog,
};

use crate::error::RenderError;
use crate::hitstop::HitstopTier;
use crate::procedural_sfx::{
    Ducker, EventCooldown, MasterBus, ParryCombo, SfxKind, SfxParams, db_to_gain, event_seed,
    impact_sfx_for, synthesize,
};

/// Output audio sample rate in Hz (`48_000 / 60 = 800` exact samples per video frame).
pub const AUDIO_SAMPLE_RATE: u32 = crate::procedural_sfx::SFX_SAMPLE_RATE;
/// Exact number of stereo audio sample frames per 60 FPS simulation tick.
pub const SAMPLES_PER_TICK: usize = 800;

/// BGM attenuation applied whenever an announcer clip is active (`-5.0 dB` ≈ `0.5623x`).
pub const BGM_DUCK_GAIN_DB: f32 = -5.0;
/// BGM auto-ducking attack time in stereo sample frames (`15 ms` at `48 kHz`).
pub const BGM_DUCK_ATTACK_SAMPLES: usize = (AUDIO_SAMPLE_RATE as usize * 15) / 1000;
/// BGM auto-ducking release time in stereo sample frames (`180 ms` at `48 kHz`).
pub const BGM_DUCK_RELEASE_SAMPLES: usize = (AUDIO_SAMPLE_RATE as usize * 180) / 1000;

pub use crate::announcer::{
    CLUTCH_HP_RATIO_THRESHOLD, GENTLE_TAIL_FADE_OUT_SAMPLES, KO_TO_FULL_WINS_GAP_SAMPLES,
    TournamentIntroSpec, opening_callout_clip_id, schedule_tournament_intro,
};

/// Deterministic offline BGM auto-ducker driven by exact announcer clip windows.
///
/// Attenuates BGM gain by [`BGM_DUCK_GAIN_DB`] (`-5.0 dB`, ~`0.562x`) with a linear
/// `15 ms` attack and `180 ms` release while preserving the exact sample count (`0.000 ms` drift).
/// Note: MP4 export applies BGM ducking once via FFmpeg `sidechaincompress` (matching `-5.0 dB`,
/// `15 ms` / `180 ms`) so this helper should not be stacked onto that same FFmpeg-ducked stream.
#[derive(Debug, Clone)]
pub struct BgmAutoDucker {
    windows: Vec<(usize, usize)>,
    duck_gain: f32,
    attack_samples: usize,
    release_samples: usize,
}

impl BgmAutoDucker {
    /// Builds a ducker from announcer active `[start_sample, end_sample)` stereo frame intervals.
    ///
    /// Empty intervals (`end <= start`) are discarded, and overlapping or contiguous intervals are
    /// deterministically sorted and merged so closely spaced words stay smoothly ducked.
    #[must_use]
    pub fn from_windows(windows: &[(usize, usize)]) -> Self {
        let mut sorted: Vec<(usize, usize)> =
            windows.iter().copied().filter(|(s, e)| *e > *s).collect();
        sorted.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(sorted.len());
        for (start, end) in sorted {
            if let Some(last) = merged.last_mut()
                && start <= last.1
            {
                last.1 = last.1.max(end);
            } else {
                merged.push((start, end));
            }
        }
        Self {
            windows: merged,
            duck_gain: db_to_gain(BGM_DUCK_GAIN_DB),
            attack_samples: BGM_DUCK_ATTACK_SAMPLES,
            release_samples: BGM_DUCK_RELEASE_SAMPLES,
        }
    }

    /// Builds a ducker directly from an assembled [`crate::announcer::AnnouncerTrack`].
    #[must_use]
    pub fn from_announcer(track: &crate::announcer::AnnouncerTrack) -> Self {
        Self::from_windows(track.active_windows())
    }

    /// Returns the merged active `[start_sample, end_sample)` intervals.
    #[must_use]
    pub fn windows(&self) -> &[(usize, usize)] {
        &self.windows
    }

    /// Evaluates the linear BGM ducking gain multiplier at stereo `sample_frame`.
    #[must_use]
    pub fn gain_at(&self, sample_frame: usize) -> f32 {
        let mut gain = 1.0_f32;
        for &(start, end) in &self.windows {
            if sample_frame < start {
                break;
            }
            let release_end = end.saturating_add(self.release_samples);
            if sample_frame >= release_end {
                continue;
            }
            let win_gain = if sample_frame < end {
                let elapsed = sample_frame - start;
                if self.attack_samples == 0 || elapsed >= self.attack_samples {
                    self.duck_gain
                } else {
                    let t = (elapsed as f32 / self.attack_samples as f32).clamp(0.0, 1.0);
                    (self.duck_gain - 1.0).mul_add(t, 1.0)
                }
            } else {
                // If the clip was shorter than `attack_samples`, release from the actual gain
                // reached at `end` to guarantee zero step discontinuity.
                let dur = end - start;
                let end_gain = if self.attack_samples == 0 || dur >= self.attack_samples {
                    self.duck_gain
                } else {
                    let t = (dur as f32 / self.attack_samples as f32).clamp(0.0, 1.0);
                    (self.duck_gain - 1.0).mul_add(t, 1.0)
                };
                if self.release_samples == 0 {
                    1.0
                } else {
                    let elapsed = sample_frame - end;
                    let t = (elapsed as f32 / self.release_samples as f32).clamp(0.0, 1.0);
                    (1.0 - end_gain).mul_add(t, end_gain)
                }
            };
            gain = gain.min(win_gain);
        }
        gain
    }

    /// Applies the ducking envelope in-place to interleaved stereo BGM samples `[L0, R0, ...]`.
    ///
    /// Never resizes `bgm_interleaved`, guaranteeing exact `0.000 ms` drift.
    pub fn apply_interleaved(&self, bgm_interleaved: &mut [f32]) {
        if self.windows.is_empty() {
            return;
        }
        let stereo_frames = bgm_interleaved.len() / 2;
        for frame in 0..stereo_frames {
            let g = self.gain_at(frame);
            if g < 1.0 {
                let idx = frame.saturating_mul(2);
                if let Some(l) = bgm_interleaved.get_mut(idx) {
                    *l *= g;
                }
                if let Some(r) = bgm_interleaved.get_mut(idx + 1) {
                    *r *= g;
                }
            }
        }
    }
}

/// Applies deterministic `-5.0 dB` (`15 ms` attack, `180 ms` release) BGM auto-ducking in-place
/// driven by `track.active_windows()`, keeping the exact sample length unchanged.
pub fn apply_bgm_auto_ducking(
    bgm_interleaved: &mut [f32],
    track: &crate::announcer::AnnouncerTrack,
) {
    BgmAutoDucker::from_announcer(track).apply_interleaved(bgm_interleaved);
}

/// Damage at or above which a heavy weapon hit is treated as critical.
pub const HEAVY_CRIT_DAMAGE: f32 = 18.0;
/// Relative level of the extra `ShieldBlock` layer on parries involving a shield.
const SHIELD_PARRY_LAYER_GAIN: f32 = 0.45;

/// Which mixer bus a voice is routed to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bus {
    /// Regular SFX (subject to ultimate ducking).
    Sfx,
    /// Ultimate trigger voices (never ducked).
    Ultimate,
}

/// One scheduled procedural voice.
#[derive(Debug, Clone, Copy)]
struct Voice {
    kind: SfxKind,
    params: SfxParams,
    gain: f32,
    pan: f32,
    seed: u64,
    bus: Bus,
}

/// Deterministic offline stereo audio buffer synchronized to 60 FPS video frames.
#[derive(Debug, Clone)]
pub struct AudioTrack {
    total_frames: usize,
    match_seed: u64,
    /// Pre-master interleaved stereo mix `[L0, R0, L1, R1, ...]` (`sfx * duck + ultimate`).
    samples: Vec<f32>,
    /// Raw (un-ducked) regular SFX bus.
    sfx_bus: Vec<f32>,
    /// Ultimate bus (never ducked).
    ult_bus: Vec<f32>,
    weapons: BTreeMap<String, WeaponArchetype>,
    physics: PhysicsProfile,
    combo: ParryCombo,
    cooldown: EventCooldown,
    ducker: Ducker,
}

impl AudioTrack {
    /// Allocates a silent track for `video_frame_count` frames with match seed `0`.
    ///
    /// Contestant IDs are mapped to weapons via the starter roster catalog.
    #[must_use]
    pub fn new(video_frame_count: u64) -> Self {
        Self::with_seed(video_frame_count, 0)
    }

    /// Allocates a silent track using `match_seed` for deterministic micro-variation.
    #[must_use]
    pub fn with_seed(video_frame_count: u64, match_seed: u64) -> Self {
        let total_frames = usize::try_from(video_frame_count)
            .unwrap_or(0)
            .saturating_mul(SAMPLES_PER_TICK);
        let len = total_frames.saturating_mul(2);
        let weapons = starter_weapon_catalog()
            .into_iter()
            .map(|w| (w.id, w.archetype))
            .collect();
        Self {
            total_frames,
            match_seed,
            samples: vec![0.0; len],
            sfx_bus: vec![0.0; len],
            ult_bus: vec![0.0; len],
            weapons,
            physics: PhysicsProfile::default(),
            combo: ParryCombo::default(),
            cooldown: EventCooldown::default(),
            ducker: Ducker::default(),
        }
    }

    /// Allocates a track for a concrete match: contestant IDs resolve to their configured
    /// weapon archetypes (overriding the starter catalog defaults).
    #[must_use]
    pub fn for_match(
        video_frame_count: u64,
        match_seed: u64,
        contestants: &[ContestantConfig],
    ) -> Self {
        let mut track = Self::with_seed(video_frame_count, match_seed);
        for contestant in contestants {
            track
                .weapons
                .insert(contestant.id.clone(), contestant.weapon.archetype);
        }
        track
    }

    /// Configures the [`PhysicsProfile`] used to select wall-bounce SFX (`WallClack` for
    /// [`PhysicsProfile::Bouncy`], legacy `WallTap` for [`PhysicsProfile::Classic`]).
    #[must_use]
    pub const fn with_physics(mut self, physics: PhysicsProfile) -> Self {
        self.physics = physics;
        self
    }

    /// Returns the total number of stereo sample frames (`video_frames * 800`).
    #[must_use]
    pub const fn total_sample_frames(&self) -> usize {
        self.total_frames
    }

    /// Returns the deterministic match seed used for micro-variation.
    #[must_use]
    pub const fn match_seed(&self) -> u64 {
        self.match_seed
    }

    /// Returns the raw pre-master interleaved stereo samples (`[L, R, ...]`).
    #[must_use]
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// Returns the mastered samples (60 Hz HPF + soft clip, peak `<= -1.0 dBFS`).
    #[must_use]
    pub fn mastered_samples(&self) -> Vec<f32> {
        MasterBus::new().process_interleaved(&self.samples)
    }

    /// Mixes all discrete events from a single rendered frame at exact sample offset.
    pub fn mix_frame_events(
        &mut self,
        frame_index: u64,
        events: &[SimEvent],
        arena_half_width: f32,
    ) {
        self.mix_frame_events_with_tier(frame_index, events, arena_half_width, HitstopTier::None);
    }

    /// Mixes all discrete events from a single expanded render frame at exact sample offset,
    /// scaling the layered [`SfxKind::ImpactPunch`] thump on `Impact` events according to `tier`.
    pub fn mix_frame_events_with_tier(
        &mut self,
        frame_index: u64,
        events: &[SimEvent],
        arena_half_width: f32,
        tier: HitstopTier,
    ) {
        self.mix_frame_events_inner(frame_index, events, arena_half_width, tier, None);
    }

    pub(crate) fn mix_frame_events_observed(
        &mut self,
        frame_index: u64,
        events: &[SimEvent],
        arena_half_width: f32,
        tier: HitstopTier,
        callback: &mut dyn FnMut(usize, usize),
    ) {
        self.mix_frame_events_inner(frame_index, events, arena_half_width, tier, Some(callback));
    }

    fn mix_frame_events_inner(
        &mut self,
        frame_index: u64,
        events: &[SimEvent],
        arena_half_width: f32,
        tier: HitstopTier,
        mut callback: Option<&mut dyn FnMut(usize, usize)>,
    ) {
        let start = usize::try_from(frame_index)
            .unwrap_or(usize::MAX)
            .saturating_mul(SAMPLES_PER_TICK);
        if start >= self.total_frames {
            return;
        }
        let inv_half_w = if arena_half_width.is_finite() && arena_half_width > 0.1 {
            1.0 / arena_half_width
        } else {
            0.1
        };

        // Register duck windows first so same-frame SFX are already ducked under the ultimate.
        if events
            .iter()
            .any(|e| matches!(e, SimEvent::UltimateActivated { .. }))
            && self.ducker.add(start)
        {
            self.refresh_mix(start, start.saturating_add(Ducker::WINDOW_SAMPLES));
        }

        let mut punch_emitted = false;
        for (event_id, event) in events.iter().enumerate() {
            let seed = event_seed(self.match_seed, frame_index, event_id as u64);
            let mut voices: Vec<Voice> = Vec::with_capacity(3);
            self.voices_for_event(event, start, seed, inv_half_w, tier, &mut voices);
            if let Some(callback) = callback.as_mut() {
                callback(event_id, voices.len());
            }
            if voices.iter().any(|v| v.kind == SfxKind::ImpactPunch) {
                punch_emitted = true;
            }
            for voice in voices {
                self.play(start, voice);
            }
        }

        // If a KO or Mini-KO blow occurred without a same-frame `Impact` (e.g. hazard/projectile),
        // still drop a tight impact punch on frame 0 of the pre-shatter freeze.
        if matches!(tier, HitstopTier::Ko | HitstopTier::MiniKo) && !punch_emitted {
            let pan = events.first().map_or(0.0, |ev| match ev {
                SimEvent::Impact { position, .. }
                | SimEvent::ProjectileHit { position, .. }
                | SimEvent::HazardHit { position, .. }
                | SimEvent::WallSlam { position, .. }
                | SimEvent::Eliminated { position, .. } => {
                    sanitize(position[0] * inv_half_w).clamp(-0.6, 0.6)
                }
                _ => 0.0,
            });
            let (pitch, intensity, gain) = if tier == HitstopTier::Ko {
                (0.94, 1.0, 0.58)
            } else {
                (1.0, 0.78, 0.46)
            };
            let seed = event_seed(self.match_seed, frame_index, 0x4B4F_504E);
            self.play(
                start,
                Voice {
                    kind: SfxKind::ImpactPunch,
                    params: SfxParams { pitch, intensity },
                    gain,
                    pan,
                    seed,
                    bus: Bus::Sfx,
                },
            );
        }
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn voices_for_event(
        &mut self,
        event: &SimEvent,
        start: usize,
        seed: u64,
        inv_half_w: f32,
        tier: HitstopTier,
        out: &mut Vec<Voice>,
    ) {
        let pan_of = |p: [f32; 2], limit: f32| sanitize(p[0] * inv_half_w).clamp(-limit, limit);
        let sfx = |kind, gain, pan| Voice {
            kind,
            params: SfxParams::default(),
            gain,
            pan,
            seed,
            bus: Bus::Sfx,
        };
        match event {
            SimEvent::Parry {
                first_id,
                second_id,
                position,
                impact_speed,
                ..
            } => {
                let source = format!("{first_id}|{second_id}");
                if !self.allow_event(SfxKind::Parry, &source, start) {
                    return;
                }
                let pitch = self.combo.register(start);
                let pan = pan_of(*position, 0.75);
                let gain = (sanitize(*impact_speed) / 25.0).clamp(0.0, 0.35) + 0.5;
                out.push(Voice {
                    params: SfxParams {
                        pitch,
                        intensity: 0.0,
                    },
                    ..sfx(SfxKind::Parry, gain, pan)
                });
                let shield_involved = [first_id, second_id]
                    .iter()
                    .any(|id| self.archetype(id) == Some(WeaponArchetype::Shield));
                if shield_involved {
                    out.push(Voice {
                        seed: seed ^ 0x5A1E_1D00_u64,
                        ..sfx(SfxKind::ShieldBlock, gain * SHIELD_PARRY_LAYER_GAIN, pan)
                    });
                }
            }
            SimEvent::Impact {
                attacker_id,
                damage,
                position,
                ..
            } => {
                let archetype = self.archetype(attacker_id);
                let kind = impact_sfx_for(archetype);
                if !self.allow_event(kind, attacker_id, start) {
                    return;
                }
                let damage = sanitize(*damage).max(0.0);
                let pan = pan_of(*position, 0.75);
                let mut gain = (damage / 40.0).clamp(0.0, 0.3) + 0.55;
                let mut params = SfxParams::default();
                if kind == SfxKind::HitHeavy && damage >= HEAVY_CRIT_DAMAGE {
                    gain *= db_to_gain(2.0);
                    params.intensity = ((damage - 14.0) / 14.0).clamp(0.3, 1.0);
                }
                out.push(Voice {
                    params,
                    ..sfx(kind, gain, pan)
                });
                let effective_tier = if tier.is_hit() {
                    tier
                } else if damage >= HEAVY_CRIT_DAMAGE {
                    HitstopTier::Heavy
                } else {
                    HitstopTier::Normal
                };
                let (punch_gain, punch_intensity, punch_pitch) = match effective_tier {
                    HitstopTier::Ko => (0.62_f32, 1.0_f32, 0.94_f32),
                    HitstopTier::MiniKo => (0.50_f32, 0.80_f32, 0.98_f32),
                    HitstopTier::Heavy => (0.48_f32, 0.82_f32, 0.98_f32),
                    _ => (0.28_f32, 0.35_f32, 1.04_f32),
                };
                out.push(Voice {
                    seed: seed ^ 0x494D_5054_u64,
                    params: SfxParams {
                        pitch: punch_pitch,
                        intensity: punch_intensity,
                    },
                    ..sfx(SfxKind::ImpactPunch, punch_gain, pan * 0.7)
                });
            }
            SimEvent::WallBounce {
                runner_id,
                position,
                speed,
                ..
            } => {
                let bounce_speed = sanitize(*speed);
                if bounce_speed < 1.5 {
                    return;
                }
                match self.physics {
                    PhysicsProfile::Bouncy => {
                        if self.allow_event(SfxKind::WallClack, runner_id, start) {
                            const BOUNCY_CLACK_MIN_SPEED: f32 = 7.0;
                            const BOUNCY_CLACK_SPAN: f32 = 13.5 - BOUNCY_CLACK_MIN_SPEED;
                            let intensity = ((bounce_speed - BOUNCY_CLACK_MIN_SPEED)
                                / BOUNCY_CLACK_SPAN)
                                .clamp(0.0, 1.0);
                            let pitch = intensity.mul_add(0.43, 0.85);
                            let gain = intensity.mul_add(0.16, 0.08);
                            out.push(Voice {
                                params: SfxParams { pitch, intensity },
                                ..sfx(SfxKind::WallClack, gain, pan_of(*position, 0.75))
                            });
                        }
                    }
                    PhysicsProfile::Classic => {
                        if self.allow_event(SfxKind::WallTap, runner_id, start) {
                            let gain = ((bounce_speed / 18.0) * 0.2).clamp(0.06, 0.2);
                            out.push(sfx(SfxKind::WallTap, gain, pan_of(*position, 0.75)));
                        }
                    }
                }
            }
            SimEvent::HazardHit {
                runner_id,
                position,
                ..
            } => {
                if self.allow_event(SfxKind::HazardGrind, runner_id, start) {
                    out.push(sfx(SfxKind::HazardGrind, 0.5, pan_of(*position, 0.75)));
                }
            }
            SimEvent::Eliminated {
                runner_id,
                position,
                ..
            } => {
                let (kind, gain) = if tier == HitstopTier::MiniKo {
                    (SfxKind::MiniKo, 0.85)
                } else {
                    (SfxKind::KoFinish, 1.0)
                };
                if self.allow_event(kind, runner_id, start) {
                    out.push(sfx(kind, gain, pan_of(*position, 0.5)));
                }
            }
            SimEvent::UltimateActivated {
                runner_id,
                position,
                ..
            } => {
                if self.allow_event(SfxKind::UltimateTrigger, runner_id, start) {
                    out.push(Voice {
                        bus: Bus::Ultimate,
                        ..sfx(SfxKind::UltimateTrigger, 0.9, pan_of(*position, 0.6))
                    });
                }
            }
            SimEvent::Enraged {
                runner_id,
                position,
                ..
            } => {
                let source = format!("{runner_id}#enrage");
                if self.allow_event(SfxKind::UltimateTrigger, &source, start) {
                    out.push(Voice {
                        params: SfxParams {
                            pitch: 0.86,
                            intensity: 0.85,
                        },
                        ..sfx(SfxKind::UltimateTrigger, 0.65, pan_of(*position, 0.5))
                    });
                }
            }
            SimEvent::UltimateEnded { .. } | SimEvent::Healed { .. } => {}
            SimEvent::ProjectileSpawned {
                owner_id,
                projectile_kind,
                position,
                ..
            } => {
                let (kind, gain) = match projectile_kind {
                    ProjectileKind::Arrow => (SfxKind::BowRelease, 0.45),
                    ProjectileKind::ArcaneOrb => (SfxKind::MagicCast, 0.4),
                    ProjectileKind::CrescentSlash => (SfxKind::SlashLight, 0.55),
                };
                if self.allow_event(kind, owner_id, start) {
                    out.push(sfx(kind, gain, pan_of(*position, 0.75)));
                }
            }
            SimEvent::ProjectileHit {
                owner_id,
                projectile_kind,
                damage,
                position,
                ..
            } => {
                let gain = (sanitize(*damage).max(0.0) / 30.0).clamp(0.0, 0.3) + 0.4;
                let (kind, pitch) = match projectile_kind {
                    ProjectileKind::Arrow => (SfxKind::PierceThrust, 1.08),
                    ProjectileKind::ArcaneOrb => (SfxKind::MagicCast, 0.82),
                    ProjectileKind::CrescentSlash => (SfxKind::HitHeavy, 1.05),
                };
                let source = format!("{owner_id}#hit");
                if self.allow_event(kind, &source, start) {
                    out.push(Voice {
                        params: SfxParams {
                            pitch,
                            intensity: 0.0,
                        },
                        ..sfx(kind, gain, pan_of(*position, 0.75))
                    });
                }
            }
            SimEvent::WallSlam {
                attacker_id,
                damage,
                position,
                ..
            } => {
                let damage = sanitize(*damage).max(0.0);
                let pan = pan_of(*position, 0.75);
                let source = format!("{attacker_id}#wall_slam");
                if self.allow_event(SfxKind::ShieldBlock, &source, start) {
                    let gain = (damage / 25.0).clamp(0.0, 0.30) + 0.65;
                    out.push(Voice {
                        params: SfxParams {
                            pitch: 0.88,
                            intensity: (damage / 17.0).clamp(0.4, 1.0),
                        },
                        ..sfx(SfxKind::ShieldBlock, gain, pan)
                    });
                    let (punch_gain, punch_intensity, punch_pitch) = if tier == HitstopTier::Ko {
                        (0.66_f32, 1.0_f32, 0.90_f32)
                    } else if damage >= 12.0 || tier == HitstopTier::Heavy {
                        (0.52_f32, 0.88_f32, 0.94_f32)
                    } else {
                        (0.38_f32, 0.60_f32, 0.98_f32)
                    };
                    out.push(Voice {
                        seed: seed ^ 0x5741_4C4C_u64,
                        params: SfxParams {
                            pitch: punch_pitch,
                            intensity: punch_intensity,
                        },
                        ..sfx(SfxKind::ImpactPunch, punch_gain, pan * 0.7)
                    });
                }
            }
        }
    }

    /// Applies the per-event cooldown (`100 ms` for `MagicCast`, `90 ms` for `WallClack`, `30 ms` for all others).
    fn allow_event(&mut self, kind: SfxKind, source: &str, start: usize) -> bool {
        self.cooldown
            .allow_with_cooldown(kind, source, start, kind.cooldown_samples())
    }

    fn archetype(&self, contestant_id: &str) -> Option<WeaponArchetype> {
        self.weapons.get(contestant_id).copied()
    }

    fn play(&mut self, start: usize, voice: Voice) {
        let mono = synthesize(voice.kind, voice.params, voice.seed);
        let (gl, gr) = stereo_gains(voice.gain, voice.pan);
        let end = start.saturating_add(mono.len()).min(self.total_frames);
        let ducked = voice.bus == Bus::Sfx && self.ducker.overlaps(start, end);
        for (offset, &s) in mono.iter().enumerate() {
            let pos = start + offset;
            if pos >= self.total_frames {
                break;
            }
            let (l, r) = (s * gl, s * gr);
            let duck = if ducked {
                self.ducker.gain_at(pos)
            } else {
                1.0
            };
            match voice.bus {
                Bus::Sfx => add_stereo(&mut self.sfx_bus, pos, l, r),
                Bus::Ultimate => add_stereo(&mut self.ult_bus, pos, l, r),
            }
            let mix_gain = if voice.bus == Bus::Sfx { duck } else { 1.0 };
            add_stereo(&mut self.samples, pos, l * mix_gain, r * mix_gain);
        }
    }

    /// Recomputes `samples = sfx * duck + ultimate` for frames `from..to`.
    fn refresh_mix(&mut self, from: usize, to: usize) {
        let to = to.min(self.total_frames);
        for pos in from..to {
            let duck = self.ducker.gain_at(pos);
            let base = pos * 2;
            for ch in base..base + 2 {
                let sfx = self.sfx_bus.get(ch).copied().unwrap_or(0.0);
                let ult = self.ult_bus.get(ch).copied().unwrap_or(0.0);
                if let Some(slot) = self.samples.get_mut(ch) {
                    *slot = sfx.mul_add(duck, ult);
                }
            }
        }
    }

    /// Applies a smooth linear fade-out across the last `fade_sample_frames` stereo frames
    /// to avoid clicks/pops when trimming short post-KO tails (`0` is a no-op).
    pub fn apply_tail_fade_out(&mut self, fade_sample_frames: usize) {
        let len = fade_sample_frames.min(self.total_frames);
        if len == 0 {
            return;
        }
        let start_frame = self.total_frames - len;
        let denom = len as f32;
        for i in 0..len {
            let remaining = len.saturating_sub(i + 1) as f32;
            let gain = (remaining / denom).clamp(0.0, 1.0);
            let idx = start_frame.saturating_add(i).saturating_mul(2);
            for buf in [&mut self.samples, &mut self.sfx_bus, &mut self.ult_bus] {
                if let Some(l) = buf.get_mut(idx) {
                    *l *= gain;
                }
                if let Some(r) = buf.get_mut(idx + 1) {
                    *r *= gain;
                }
            }
        }
    }

    /// Writes the mastered 16-bit stereo 48 kHz WAV file to `path`.
    ///
    /// # Errors
    /// Returns [`RenderError::AudioEncode`] if WAV creation or writing fails.
    pub fn write_wav(&self, path: &Path) -> Result<(), RenderError> {
        write_pcm16_wav(path, &self.mastered_samples())
    }
}

/// Writes interleaved stereo `f32` samples (already in `[-1, 1]`) as 16-bit 48 kHz WAV.
fn write_pcm16_wav(path: &Path, samples: &[f32]) -> Result<(), RenderError> {
    let encode_err = |err: hound::Error| RenderError::AudioEncode {
        path: path.to_path_buf(),
        reason: err.to_string(),
    };
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: AUDIO_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).map_err(encode_err)?;
    for &sample in samples {
        let pcm = (sanitize(sample).clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16;
        writer.write_sample(pcm).map_err(encode_err)?;
    }
    writer.finalize().map_err(encode_err)
}

fn add_stereo(buf: &mut [f32], frame_idx: usize, left: f32, right: f32) {
    let base = frame_idx.saturating_mul(2);
    if let Some(slot) = buf.get_mut(base) {
        *slot += left;
    }
    if let Some(slot) = buf.get_mut(base + 1) {
        *slot += right;
    }
}

fn sanitize(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

fn stereo_gains(gain: f32, pan: f32) -> (f32, f32) {
    let p = f32::midpoint(pan.clamp(-1.0, 1.0), 1.0);
    (gain * (1.0 - p).sqrt(), gain * p.sqrt())
}

/// Labeled cue inside an SFX preview track.
#[derive(Debug, Clone, PartialEq)]
pub struct SfxCue {
    /// Human-readable description of the demo segment.
    pub label: String,
    /// Segment start time in seconds.
    pub start_secs: f32,
}

/// Rendered SFX demo reel (see [`render_sfx_preview`]).
#[derive(Debug, Clone)]
pub struct SfxPreview {
    /// The mixed (pre-master) track; call [`AudioTrack::write_wav`] to master and save it.
    pub track: AudioTrack,
    /// Segment cues in playback order.
    pub cues: Vec<SfxCue>,
}

/// Silence between preview segments (`0.4 s` = 24 frames).
const PREVIEW_GAP_FRAMES: u64 = 24;

/// Renders a deterministic demo reel of every procedural SFX (0.4 s gaps), driven through the
/// real `SimEvent` mapping, ending with a 6x rapid parry combo (0.25 s apart) that exercises
/// combo pitch scaling (`1.00x -> 1.20x`).
#[must_use]
pub fn render_sfx_preview(seed: u64) -> SfxPreview {
    let segments = preview_segments();
    let mut cues = Vec::with_capacity(segments.len());
    let mut timeline: BTreeMap<u64, Vec<SimEvent>> = BTreeMap::new();
    let mut cursor: u64 = PREVIEW_GAP_FRAMES / 2;
    for (label, events, tail_kind) in segments {
        let last_offset = events.iter().map(|(o, _)| *o).max().unwrap_or(0);
        for (offset, event) in events {
            timeline
                .entry(cursor + offset)
                .or_default()
                .push(with_tick(event, cursor + offset));
        }
        cues.push(SfxCue {
            label: label.to_owned(),
            start_secs: cursor as f32 / 60.0,
        });
        let tail_frames = (u64::from(tail_kind.duration_ms()) * 60).div_ceil(1000);
        cursor += last_offset + tail_frames + PREVIEW_GAP_FRAMES;
    }
    let mut track = AudioTrack::with_seed(cursor, seed);
    for (frame, events) in &timeline {
        track.mix_frame_events(*frame, events, 6.0);
    }
    SfxPreview { track, cues }
}

type PreviewSegment = (&'static str, Vec<(u64, SimEvent)>, SfxKind);

#[allow(clippy::too_many_lines)]
fn preview_segments() -> Vec<PreviewSegment> {
    let parry = |a: &str, b: &str, x: f32| SimEvent::Parry {
        tick: 0,
        first_id: a.to_owned(),
        second_id: b.to_owned(),
        position: [x, 0.0],
        impact_speed: 12.0,
    };
    let impact = |attacker: &str, damage: f32| SimEvent::Impact {
        tick: 0,
        attacker_id: attacker.to_owned(),
        defender_id: String::from("dummy"),
        damage,
        position: [0.0, 0.0],
    };
    let spawn = |owner: &str, kind| SimEvent::ProjectileSpawned {
        tick: 0,
        projectile_id: 1,
        owner_id: owner.to_owned(),
        projectile_kind: kind,
        position: [0.0, 0.0],
        velocity: [10.0, 0.0],
    };
    let hit = |owner: &str, kind| SimEvent::ProjectileHit {
        tick: 0,
        projectile_id: 1,
        owner_id: owner.to_owned(),
        target_id: String::from("dummy"),
        projectile_kind: kind,
        damage: 8.0,
        position: [0.0, 0.0],
    };
    let ultimate = || SimEvent::UltimateActivated {
        tick: 0,
        runner_id: String::from("dragon_slayer"),
        ultimate_name: String::from("Colossus Cleave"),
        duration_ticks: 180,
        position: [0.0, 0.0],
    };
    let combo: Vec<(u64, SimEvent)> = (0..6_u64)
        .map(|k| {
            let x = if k % 2 == 0 { -1.5 } else { 1.5 };
            (k * 15, parry("demon_katana", "colosseum_gladius", x))
        })
        .collect();
    vec![
        (
            "Parry (Demon Katana vs Colosseum Gladius)",
            vec![(0, parry("colosseum_gladius", "demon_katana", 0.0))],
            SfxKind::Parry,
        ),
        (
            "SlashLight (Demon Katana)",
            vec![(0, impact("demon_katana", 9.0))],
            SfxKind::SlashLight,
        ),
        (
            "SlashLight (Colosseum Gladius)",
            vec![(0, impact("colosseum_gladius", 10.0))],
            SfxKind::SlashLight,
        ),
        (
            "HitHeavy (Executioner Axe)",
            vec![(0, impact("executioner_axe", 13.0))],
            SfxKind::HitHeavy,
        ),
        (
            "HitHeavy CRIT (Dragon Slayer, 28 dmg)",
            vec![(0, impact("dragon_slayer", 28.0))],
            SfxKind::HitHeavy,
        ),
        (
            "PierceThrust (Primal Spear)",
            vec![(0, impact("primal_spear", 10.0))],
            SfxKind::PierceThrust,
        ),
        (
            "BowRelease (Titan Bow)",
            vec![(0, spawn("titan_bow", ProjectileKind::Arrow))],
            SfxKind::BowRelease,
        ),
        (
            "Arrow hit (PierceThrust variant)",
            vec![(0, hit("titan_bow", ProjectileKind::Arrow))],
            SfxKind::PierceThrust,
        ),
        (
            "MagicCast (Arcane Wand)",
            vec![(0, spawn("arcane_wand", ProjectileKind::ArcaneOrb))],
            SfxKind::MagicCast,
        ),
        (
            "Arcane orb hit (MagicCast variant)",
            vec![(0, hit("arcane_wand", ProjectileKind::ArcaneOrb))],
            SfxKind::MagicCast,
        ),
        (
            "ShieldBlock (Aegis Shield bash)",
            vec![(0, impact("aegis_shield", 8.0))],
            SfxKind::ShieldBlock,
        ),
        (
            "Parry + ShieldBlock layer (Aegis Shield vs Demon Katana)",
            vec![(0, parry("aegis_shield", "demon_katana", 0.0))],
            SfxKind::ShieldBlock,
        ),
        (
            "WallTap (wall bounce)",
            vec![(
                0,
                SimEvent::WallBounce {
                    tick: 0,
                    runner_id: String::from("demon_katana"),
                    position: [-5.5, 0.0],
                    speed: 14.0,
                },
            )],
            SfxKind::WallTap,
        ),
        (
            "HazardGrind (iron cog)",
            vec![(
                0,
                SimEvent::HazardHit {
                    tick: 0,
                    runner_id: String::from("demon_katana"),
                    prefab_id: String::from("cog"),
                    damage: 5.0,
                    position: [0.0, 0.0],
                },
            )],
            SfxKind::HazardGrind,
        ),
        (
            "UltimateTrigger",
            vec![(0, ultimate())],
            SfxKind::UltimateTrigger,
        ),
        (
            "UltimateTrigger + slash ducked -6 dB",
            vec![(0, ultimate()), (6, impact("demon_katana", 9.0))],
            SfxKind::UltimateTrigger,
        ),
        (
            "KoFinish",
            vec![(
                0,
                SimEvent::Eliminated {
                    tick: 0,
                    runner_id: String::from("executioner_axe"),
                    killer_id: Some(String::from("demon_katana")),
                    position: [0.0, 0.0],
                },
            )],
            SfxKind::KoFinish,
        ),
        (
            "Cooldown: duplicate parry 16 ms later is ignored",
            vec![
                (0, parry("dragon_slayer", "primal_spear", 0.0)),
                (1, parry("dragon_slayer", "primal_spear", 0.0)),
            ],
            SfxKind::Parry,
        ),
        (
            "6x rapid parry combo (0.25 s apart, 1.00x -> 1.20x pitch)",
            combo,
            SfxKind::Parry,
        ),
    ]
}

fn with_tick(mut event: SimEvent, frame: u64) -> SimEvent {
    match &mut event {
        SimEvent::Impact { tick, .. }
        | SimEvent::Parry { tick, .. }
        | SimEvent::WallBounce { tick, .. }
        | SimEvent::HazardHit { tick, .. }
        | SimEvent::Eliminated { tick, .. }
        | SimEvent::UltimateActivated { tick, .. }
        | SimEvent::UltimateEnded { tick, .. }
        | SimEvent::ProjectileSpawned { tick, .. }
        | SimEvent::ProjectileHit { tick, .. }
        | SimEvent::Healed { tick, .. }
        | SimEvent::WallSlam { tick, .. }
        | SimEvent::Enraged { tick, .. } => *tick = frame,
    }
    event
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arcane_spawn(tick: u64, id: u64) -> SimEvent {
        SimEvent::ProjectileSpawned {
            tick,
            projectile_id: id,
            owner_id: String::from("arcane_wand"),
            projectile_kind: ProjectileKind::ArcaneOrb,
            position: [0.0, 0.0],
            velocity: [10.0, 0.0],
        }
    }

    #[test]
    fn observed_mixer_reports_emitted_voices_after_cooldown() {
        let mut track = AudioTrack::with_seed(20, 77);
        let mut counts = Vec::new();
        track.mix_frame_events_observed(
            0,
            &[arcane_spawn(0, 1)],
            6.0,
            HitstopTier::None,
            &mut |_, count| counts.push(count),
        );
        track.mix_frame_events_observed(
            1,
            &[arcane_spawn(1, 2)],
            6.0,
            HitstopTier::None,
            &mut |_, count| counts.push(count),
        );
        assert_eq!(counts, [1, 0]);
    }

    fn dsp_invariance_schedule() -> Vec<(u64, HitstopTier, Vec<SimEvent>)> {
        let parry = |tick: u64, x: f32, speed: f32| SimEvent::Parry {
            tick,
            first_id: String::from("demon_katana"),
            second_id: String::from("aegis_shield"),
            position: [x, 0.0],
            impact_speed: speed,
        };
        vec![
            (
                0,
                HitstopTier::None,
                vec![parry(1, -4.5, 12.0), parry(1, -4.5, 12.0)],
            ),
            (10, HitstopTier::None, vec![parry(11, 0.0, 13.0)]),
            (20, HitstopTier::None, vec![parry(21, 4.5, 14.0)]),
            (
                30,
                HitstopTier::None,
                vec![
                    SimEvent::UltimateActivated {
                        tick: 31,
                        runner_id: String::from("demon_katana"),
                        ultimate_name: String::from("Iaido Flash Cut"),
                        duration_ticks: 44,
                        position: [-2.0, 1.0],
                    },
                    arcane_spawn(31, 1),
                    arcane_spawn(31, 2),
                ],
            ),
            (
                34,
                HitstopTier::Heavy,
                vec![
                    SimEvent::Impact {
                        tick: 35,
                        attacker_id: String::from("demon_katana"),
                        defender_id: String::from("aegis_shield"),
                        damage: 21.0,
                        position: [3.2, -1.0],
                    },
                    SimEvent::WallSlam {
                        tick: 35,
                        attacker_id: String::from("aegis_shield"),
                        defender_id: String::from("demon_katana"),
                        damage: 14.0,
                        position: [-5.5, 0.0],
                    },
                ],
            ),
            (
                60,
                HitstopTier::Ko,
                vec![SimEvent::Healed {
                    tick: 61,
                    runner_id: String::from("demon_katana"),
                    amount: 5.0,
                    position: [0.0, 0.0],
                }],
            ),
            (
                68,
                HitstopTier::None,
                vec![SimEvent::Eliminated {
                    tick: 61,
                    runner_id: String::from("aegis_shield"),
                    killer_id: Some(String::from("demon_katana")),
                    position: [2.5, 0.5],
                }],
            ),
        ]
    }

    #[test]
    fn observed_mixer_matches_unobserved_samples_across_combo_ducking_pan_and_ko_fallback()
    -> Result<(), Box<dyn std::error::Error>> {
        let contestants =
            sim_core::build_duel_match(48_209, "demon_katana", "aegis_shield")?.contestants;
        let frames = 160_u64;
        let mut unobserved = AudioTrack::for_match(frames, 48_209, &contestants);
        let mut observed = AudioTrack::for_match(frames, 48_209, &contestants);
        let schedule = dsp_invariance_schedule();

        let mut observed_counts = Vec::new();
        for (frame, tier, events) in &schedule {
            unobserved.mix_frame_events_with_tier(*frame, events, 6.0, *tier);
            observed.mix_frame_events_observed(
                *frame,
                events,
                6.0,
                *tier,
                &mut |ordinal, count| observed_counts.push((*frame, ordinal, count)),
            );
        }
        unobserved.apply_tail_fade_out(7_200);
        observed.apply_tail_fade_out(7_200);

        assert_eq!(
            unobserved.samples(),
            observed.samples(),
            "pre-master stereo samples must be bit-identical"
        );
        assert_eq!(
            unobserved.mastered_samples(),
            observed.mastered_samples(),
            "post-master stereo samples must be bit-identical"
        );
        // `Parry` against `aegis_shield` emits 2 voices (`Parry` + `ShieldBlock`).
        assert_eq!(observed_counts.first().copied(), Some((0, 0, 2)));
        assert_eq!(observed_counts.get(1).copied(), Some((0, 1, 0)));
        assert_eq!(observed_counts.get(5).copied(), Some((30, 1, 1)));
        assert_eq!(observed_counts.get(6).copied(), Some((30, 2, 0)));
        assert_eq!(observed_counts.get(9).copied(), Some((60, 0, 0)));
        assert_eq!(observed_counts.get(10).copied(), Some((68, 0, 1)));
        Ok(())
    }

    #[test]
    fn magic_cast_uses_100ms_cooldown_and_sits_below_parry() {
        let mut single = AudioTrack::with_seed(20, 77);
        single.mix_frame_events(0, &[arcane_spawn(0, 1)], 6.0);

        // Rapid volley within < 100 ms (frames 1..=5 = 16.7..83.3 ms) is suppressed.
        let mut barrage = AudioTrack::with_seed(20, 77);
        barrage.mix_frame_events(0, &[arcane_spawn(0, 1)], 6.0);
        for frame in 1..=5_u64 {
            barrage.mix_frame_events(frame, &[arcane_spawn(frame, frame + 1)], 6.0);
        }
        assert_eq!(single.samples(), barrage.samples());

        // Frame 6 (100 ms = 4_800 samples) is allowed again.
        let mut allowed = barrage;
        allowed.mix_frame_events(6, &[arcane_spawn(6, 7)], 6.0);
        assert_ne!(single.samples(), allowed.samples());

        // MagicCast sits well below Parry so weapon clashes dominate the mix.
        let mut parry = AudioTrack::with_seed(20, 77);
        parry.mix_frame_events(
            0,
            &[SimEvent::Parry {
                tick: 0,
                first_id: String::from("arcane_wand"),
                second_id: String::from("primal_spear"),
                position: [0.0, 0.0],
                impact_speed: 12.0,
            }],
            6.0,
        );
        let magic_peak = single
            .samples()
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0_f32, f32::max);
        let parry_peak = parry
            .samples()
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0_f32, f32::max);
        assert!(
            magic_peak > 0.05 && magic_peak < parry_peak * 0.45,
            "MagicCast peak ({magic_peak}) should sit cleanly below Parry ({parry_peak})"
        );
    }
}
