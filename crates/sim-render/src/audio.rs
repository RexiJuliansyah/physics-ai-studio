//! Deterministic 48 kHz stereo PCM SFX synthesizer driven exclusively by `SimEvent` logs.
//!
//! Zero external WAV files and zero audio hardware dependencies: every clash, impact, wall bounce,
//! hazard hit, and KO boom is synthesized deterministically at exact sample offset
//! `frame_index * SAMPLES_PER_TICK` (`800` samples per 60 Hz frame = zero A/V drift).

use std::f32::consts::TAU;
use std::path::Path;

use sim_core::{ProjectileKind, SimEvent};

use crate::error::RenderError;

/// Output audio sample rate in Hz (`48_000 / 60 = 800` exact samples per video frame).
pub const AUDIO_SAMPLE_RATE: u32 = 48_000;
/// Exact number of stereo audio sample frames per 60 FPS simulation tick.
pub const SAMPLES_PER_TICK: usize = 800;

/// Deterministic offline stereo audio buffer synchronized to 60 FPS video frames.
#[derive(Debug, Clone)]
pub struct AudioTrack {
    total_frames: usize,
    /// Interleaved stereo floating-point samples `[L0, R0, L1, R1, ...]`.
    samples: Vec<f32>,
    /// Last frame index where a `Parry` occurred (for deterministic combo pitch rise).
    last_parry_frame: Option<u64>,
    /// Current consecutive parry combo step (`0..=8`).
    parry_combo: u32,
}

const PARRY_COMBO_WINDOW_FRAMES: u64 = 120;

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
impl AudioTrack {
    /// Allocates a silent stereo buffer sized for exact `video_frame_count` 60 FPS frames.
    #[must_use]
    pub fn new(video_frame_count: u64) -> Self {
        let total_frames = usize::try_from(video_frame_count)
            .unwrap_or(0)
            .saturating_mul(SAMPLES_PER_TICK);
        Self {
            total_frames,
            samples: vec![0.0_f32; total_frames.saturating_mul(2)],
            last_parry_frame: None,
            parry_combo: 0,
        }
    }

    /// Returns the total number of stereo sample frames (`video_frames * 800`).
    #[must_use]
    pub const fn total_sample_frames(&self) -> usize {
        self.total_frames
    }

    /// Returns the raw interleaved stereo floating-point samples (`[L, R, ...]`).
    #[must_use]
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// Mixes all discrete events from a single rendered frame at exact sample offset.
    pub fn mix_frame_events(
        &mut self,
        frame_index: u64,
        events: &[SimEvent],
        arena_half_width: f32,
    ) {
        let start_frame = usize::try_from(frame_index)
            .unwrap_or(usize::MAX)
            .saturating_mul(SAMPLES_PER_TICK);
        if start_frame >= self.total_frames {
            return;
        }
        let inv_half_w = if arena_half_width > 0.1 {
            1.0 / arena_half_width
        } else {
            0.1
        };

        for event in events {
            match event {
                SimEvent::Parry {
                    position,
                    impact_speed,
                    ..
                } => {
                    if let Some(prev) = self.last_parry_frame
                        && frame_index.saturating_sub(prev) <= PARRY_COMBO_WINDOW_FRAMES
                    {
                        self.parry_combo = self.parry_combo.saturating_add(1).min(8);
                    } else {
                        self.parry_combo = 0;
                    }
                    self.last_parry_frame = Some(frame_index);
                    let pan = (position[0] * inv_half_w).clamp(-0.75, 0.75);
                    let gain = (0.45 + (*impact_speed / 25.0).clamp(0.0, 0.45)).min(0.85);
                    self.mix_parry_clang(start_frame, gain, pan, self.parry_combo);
                }
                SimEvent::Impact {
                    damage, position, ..
                } => {
                    let pan = (position[0] * inv_half_w).clamp(-0.75, 0.75);
                    let gain = (0.50 + (*damage / 35.0).clamp(0.0, 0.40)).min(0.90);
                    self.mix_impact_thud(start_frame, gain, pan);
                }
                SimEvent::WallBounce {
                    position, speed, ..
                } => {
                    if *speed >= 1.5 {
                        let pan = (position[0] * inv_half_w).clamp(-0.75, 0.75);
                        let gain = ((*speed / 18.0) * 0.20).clamp(0.06, 0.22);
                        self.mix_wall_tap(start_frame, gain, pan);
                    }
                }
                SimEvent::HazardHit { position, .. } => {
                    let pan = (position[0] * inv_half_w).clamp(-0.75, 0.75);
                    self.mix_hazard_grind(start_frame, 0.55, pan);
                }
                SimEvent::Eliminated { position, .. } => {
                    let pan = (position[0] * inv_half_w).clamp(-0.5, 0.5);
                    self.mix_ko_boom(start_frame, 0.95, pan);
                }
                SimEvent::UltimateActivated { position, .. } => {
                    let pan = (position[0] * inv_half_w).clamp(-0.6, 0.6);
                    self.mix_ultimate_gong(start_frame, 0.85, pan);
                }
                SimEvent::UltimateEnded { .. } => {}
                SimEvent::ProjectileSpawned {
                    projectile_kind,
                    position,
                    ..
                } => {
                    let pan = (position[0] * inv_half_w).clamp(-0.75, 0.75);
                    match projectile_kind {
                        ProjectileKind::Arrow => self.mix_bow_twang(start_frame, 0.42, pan),
                        ProjectileKind::ArcaneOrb => self.mix_arcane_cast(start_frame, 0.36, pan),
                    }
                }
                SimEvent::ProjectileHit {
                    projectile_kind,
                    damage,
                    position,
                    ..
                } => {
                    let pan = (position[0] * inv_half_w).clamp(-0.75, 0.75);
                    let gain = (0.38 + (*damage / 30.0).clamp(0.0, 0.35)).min(0.75);
                    match projectile_kind {
                        ProjectileKind::Arrow => self.mix_arrow_hit(start_frame, gain, pan),
                        ProjectileKind::ArcaneOrb => self.mix_arcane_hit(start_frame, gain, pan),
                    }
                }
            }
        }
    }

    /// Writes the soft-limited 16-bit stereo 48 kHz WAV file to `path`.
    ///
    /// # Errors
    /// Returns [`RenderError::AudioEncode`] if WAV creation or writing fails.
    pub fn write_wav(&self, path: &Path) -> Result<(), RenderError> {
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: AUDIO_SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer =
            hound::WavWriter::create(path, spec).map_err(|err| RenderError::AudioEncode {
                path: path.to_path_buf(),
                reason: err.to_string(),
            })?;

        for &sample in &self.samples {
            // Soft limiter (`tanh`) prevents harsh clipping during dense multi-parry exchanges.
            let limited = sample.tanh().clamp(-1.0, 1.0);
            #[allow(clippy::cast_possible_truncation)]
            let pcm = (limited * f32::from(i16::MAX)).round() as i16;
            writer
                .write_sample(pcm)
                .map_err(|err| RenderError::AudioEncode {
                    path: path.to_path_buf(),
                    reason: err.to_string(),
                })?;
        }

        writer.finalize().map_err(|err| RenderError::AudioEncode {
            path: path.to_path_buf(),
            reason: err.to_string(),
        })?;
        Ok(())
    }

    fn mix_parry_clang(&mut self, start_frame: usize, gain: f32, pan: f32, combo: u32) {
        // Metallic dual-inharmonic steel ring rising smoothly with consecutive parry combos,
        // layered with a crisp transient click and thin high-frequency blade scrape.
        let len = (AUDIO_SAMPLE_RATE as usize * 220) / 1000;
        let scrape_len = (AUDIO_SAMPLE_RATE as usize * 90) / 1000;
        let pitch_mult = 1.0 + (combo.min(8) as f32) * 0.045;
        let (gl, gr) = stereo_gains(gain, pan);
        for i in 0..len {
            let t = (i as f32) / (AUDIO_SAMPLE_RATE as f32);
            let env = (-t * 18.0).exp();
            let ring = (TAU * (1480.0 * pitch_mult) * t).sin() * 0.44
                + (TAU * (2210.0 * pitch_mult) * t).sin() * 0.34
                + (TAU * (3570.0 * pitch_mult) * t).sin() * 0.22;
            let click = if i < 96 {
                deterministic_noise(i as u32 ^ 0x51A7 ^ combo.wrapping_mul(17))
                    * (1.0 - (i as f32 / 96.0))
                    * 0.42
            } else {
                0.0
            };
            let scrape = if i < scrape_len {
                let scrape_env = (-t * 36.0).exp();
                let carrier = (TAU * (4600.0 * pitch_mult) * t).sin() * 0.55
                    + (TAU * (6150.0 * pitch_mult) * t).sin() * 0.45;
                let grit = 0.5 + 0.5 * deterministic_noise(i as u32 ^ 0x7B31);
                carrier * grit * scrape_env * 0.14
            } else {
                0.0
            };
            let s = (ring * env + click + scrape) * 0.74;
            self.add_stereo(start_frame + i, s * gl, s * gr);
        }
    }

    fn mix_impact_thud(&mut self, start_frame: usize, gain: f32, pan: f32) {
        // Heavy downward pitch sweep (170 Hz -> 48 Hz) + short crunch transient.
        let len = (AUDIO_SAMPLE_RATE as usize * 190) / 1000;
        let (gl, gr) = stereo_gains(gain, pan);
        let mut phase = 0.0_f32;
        for i in 0..len {
            let t = (i as f32) / (AUDIO_SAMPLE_RATE as f32);
            let freq = 48.0 + 122.0 * (-t * 28.0).exp();
            phase += TAU * freq / (AUDIO_SAMPLE_RATE as f32);
            let env = (-t * 16.0).exp();
            let crunch = deterministic_noise(i as u32 ^ 0x9E37) * (-t * 55.0).exp() * 0.38;
            let s = (phase.sin() * 0.85 + crunch) * env;
            self.add_stereo(start_frame + i, s * gl, s * gr);
        }
    }

    fn mix_wall_tap(&mut self, start_frame: usize, gain: f32, pan: f32) {
        // Short, dry stone impact knock (~190 Hz damped thump + brief rock grit, ~38ms).
        let len = (AUDIO_SAMPLE_RATE as usize * 38) / 1000;
        let (gl, gr) = stereo_gains(gain, pan);
        for i in 0..len {
            let t = (i as f32) / (AUDIO_SAMPLE_RATE as f32);
            let env = (-t * 115.0).exp();
            let stone_body = (TAU * 190.0 * t).sin() * 0.50 + (TAU * 340.0 * t).sin() * 0.15;
            let grit = deterministic_noise(i as u32 ^ 0x2468) * (-t * 165.0).exp() * 0.45;
            let s = stone_body * env + grit;
            self.add_stereo(start_frame + i, s * gl, s * gr);
        }
    }

    fn mix_hazard_grind(&mut self, start_frame: usize, gain: f32, pan: f32) {
        // Metallic iron cog scrape (~420 Hz FM + grit).
        let len = (AUDIO_SAMPLE_RATE as usize * 150) / 1000;
        let (gl, gr) = stereo_gains(gain, pan);
        for i in 0..len {
            let t = (i as f32) / (AUDIO_SAMPLE_RATE as f32);
            let env = (-t * 20.0).exp();
            let mod_sig = (TAU * 95.0 * t).sin() * 2.5;
            let fm = (TAU * 420.0 * t + mod_sig).sin();
            let grit = deterministic_noise(i as u32 ^ 0xC065) * 0.30;
            let s = (fm * 0.70 + grit) * env;
            self.add_stereo(start_frame + i, s * gl, s * gr);
        }
    }

    fn mix_ko_boom(&mut self, start_frame: usize, gain: f32, pan: f32) {
        // Deep dramatic sub-bass KO impact (110 Hz -> 32 Hz) + metallic shimmer + stone rumble.
        let len = (AUDIO_SAMPLE_RATE as usize * 650) / 1000;
        let (gl, gr) = stereo_gains(gain, pan);
        let mut phase = 0.0_f32;
        for i in 0..len {
            let t = (i as f32) / (AUDIO_SAMPLE_RATE as f32);
            let freq = 32.0 + 78.0 * (-t * 10.0).exp();
            phase += TAU * freq / (AUDIO_SAMPLE_RATE as f32);
            let sub_env = (-t * 4.5).exp();
            let rumble = deterministic_noise(i as u32 ^ 0xDEAD) * (-t * 9.0).exp() * 0.32;
            let chime = (TAU * 880.0 * t).sin() * (-t * 12.0).exp() * 0.25;
            let s = phase.sin() * sub_env * 0.85 + rumble + chime;
            self.add_stereo(start_frame + i, s * gl, s * gr);
        }
    }

    fn mix_ultimate_gong(&mut self, start_frame: usize, gain: f32, pan: f32) {
        // Warm forged-bronze colosseum gong (~380ms) layered with a crisp metallic accent chime.
        let len = (AUDIO_SAMPLE_RATE as usize * 380) / 1000;
        let attack_samples = (AUDIO_SAMPLE_RATE as usize * 8) / 1000;
        let chime_len = (AUDIO_SAMPLE_RATE as usize * 120) / 1000;
        let (gl, gr) = stereo_gains(gain, pan);

        for i in 0..len {
            let t = (i as f32) / (AUDIO_SAMPLE_RATE as f32);
            let attack = if i < attack_samples {
                (i as f32) / (attack_samples.max(1) as f32)
            } else {
                1.0
            };
            let body_env = attack * (-t * 6.5).exp();
            let bronze = (TAU * 138.0 * t).sin() * 0.48
                + (TAU * 214.0 * t).sin() * 0.28
                + (TAU * 352.0 * t).sin() * 0.16
                + (TAU * 528.0 * t).sin() * 0.08;
            let chime = if i < chime_len {
                let chime_env = (-t * 24.0).exp();
                let ring = (TAU * 1320.0 * t).sin() * 0.55 + (TAU * 1980.0 * t).sin() * 0.45;
                ring * chime_env * 0.30
            } else {
                0.0
            };
            let strike = if i < 160 {
                deterministic_noise(i as u32 ^ 0xA17E) * (1.0 - (i as f32 / 160.0)) * 0.24
            } else {
                0.0
            };
            let s = (bronze * body_env * 0.88 + chime + strike) * 0.85;
            self.add_stereo(start_frame + i, s * gl, s * gr);
        }
    }

    fn mix_bow_twang(&mut self, start_frame: usize, gain: f32, pan: f32) {
        // Crisp taut bowstring twang (245 Hz -> 145 Hz) + brief feathered air whoosh (~110 ms).
        let len = (AUDIO_SAMPLE_RATE as usize * 110) / 1000;
        let (gl, gr) = stereo_gains(gain, pan);
        let mut phase = 0.0_f32;
        for i in 0..len {
            let t = (i as f32) / (AUDIO_SAMPLE_RATE as f32);
            let freq = 145.0 + 100.0 * (-t * 28.0).exp();
            phase += TAU * freq / (AUDIO_SAMPLE_RATE as f32);
            let env = (-t * 24.0).exp();
            let string_sig = phase.sin() * 0.65 + (phase * 2.0).sin() * 0.25;
            let whoosh = deterministic_noise(i as u32 ^ 0xB077) * (-t * 48.0).exp() * 0.22;
            let s = (string_sig * env + whoosh) * 0.78;
            self.add_stereo(start_frame + i, s * gl, s * gr);
        }
    }

    fn mix_arcane_cast(&mut self, start_frame: usize, gain: f32, pan: f32) {
        // Soft crystalline arcane chime triad (660 Hz / 990 Hz / 1320 Hz, ~140 ms).
        let len = (AUDIO_SAMPLE_RATE as usize * 140) / 1000;
        let attack = (AUDIO_SAMPLE_RATE as usize * 6) / 1000;
        let (gl, gr) = stereo_gains(gain, pan);
        for i in 0..len {
            let t = (i as f32) / (AUDIO_SAMPLE_RATE as f32);
            let att = if i < attack {
                (i as f32) / (attack.max(1) as f32)
            } else {
                1.0
            };
            let env = att * (-t * 19.0).exp();
            let chime = (TAU * 660.0 * t).sin() * 0.48
                + (TAU * 990.0 * t).sin() * 0.32
                + (TAU * 1320.0 * t).sin() * 0.20;
            let s = chime * env * 0.72;
            self.add_stereo(start_frame + i, s * gl, s * gr);
        }
    }

    fn mix_arrow_hit(&mut self, start_frame: usize, gain: f32, pan: f32) {
        // Sharp piercer thunk (~95 ms, crisp wood/stone thwack + short transient).
        let len = (AUDIO_SAMPLE_RATE as usize * 95) / 1000;
        let (gl, gr) = stereo_gains(gain, pan);
        let mut phase = 0.0_f32;
        for i in 0..len {
            let t = (i as f32) / (AUDIO_SAMPLE_RATE as f32);
            let freq = 95.0 + 185.0 * (-t * 45.0).exp();
            phase += TAU * freq / (AUDIO_SAMPLE_RATE as f32);
            let env = (-t * 32.0).exp();
            let snap = deterministic_noise(i as u32 ^ 0xA880) * (-t * 85.0).exp() * 0.36;
            let s = (phase.sin() * 0.75 + snap) * env;
            self.add_stereo(start_frame + i, s * gl, s * gr);
        }
    }

    fn mix_arcane_hit(&mut self, start_frame: usize, gain: f32, pan: f32) {
        // Crystalline shatter-pop (~120 ms, decaying glassy chime + light punch).
        let len = (AUDIO_SAMPLE_RATE as usize * 120) / 1000;
        let (gl, gr) = stereo_gains(gain, pan);
        for i in 0..len {
            let t = (i as f32) / (AUDIO_SAMPLE_RATE as f32);
            let env = (-t * 24.0).exp();
            let glass = (TAU * 1180.0 * t).sin() * 0.42
                + (TAU * 1760.0 * t).sin() * 0.30
                + (TAU * 220.0 * t).sin() * 0.28;
            let pop = deterministic_noise(i as u32 ^ 0xC815) * (-t * 70.0).exp() * 0.25;
            let s = (glass * 0.80 + pop) * env;
            self.add_stereo(start_frame + i, s * gl, s * gr);
        }
    }

    fn add_stereo(&mut self, frame_idx: usize, left: f32, right: f32) {
        let base = frame_idx.saturating_mul(2);
        if let Some(slot) = self.samples.get_mut(base) {
            *slot += left;
        }
        if let Some(slot) = self.samples.get_mut(base + 1) {
            *slot += right;
        }
    }
}

fn stereo_gains(gain: f32, pan: f32) -> (f32, f32) {
    let p = f32::midpoint(pan.clamp(-1.0, 1.0), 1.0);
    (gain * (1.0 - p).sqrt(), gain * p.sqrt())
}

/// Pure deterministic hash-based white noise in `[-1.0, 1.0]` (zero PRNG state needed).
#[allow(clippy::cast_precision_loss)]
fn deterministic_noise(n: u32) -> f32 {
    let mut x = n.wrapping_mul(0x27D4_EB2D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    let unit = (x as f32) / (u32::MAX as f32);
    unit * 2.0 - 1.0
}
