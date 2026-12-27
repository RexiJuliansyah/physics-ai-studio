//! 100% procedural DSP SFX synthesis (zero external `.wav` assets).
//!
//! Every sound is generated from first principles — exponential envelopes, RBJ biquad filters,
//! seeded white noise, exponential pitch sweeps, inharmonic modal banks, and light FM — at the
//! exact 48 kHz sample rate of the 60 FPS video pipeline (`800` samples per tick).
//!
//! # Determinism
//! Each voice is rendered from a [`SfxRng`] (`SplitMix64`) seeded via [`event_seed`]
//! (`match_seed ^ event_tick ^ event_id`). The same seed always yields bit-identical samples,
//! while different events receive a subtle [`MicroVariation`] (`±3 %` pitch, `±1.5 dB` gain) so
//! dense parry exchanges never sound robotic.
//!
//! # Master bus
//! [`MasterBus`] applies a `60 Hz` Butterworth high-pass (phone-speaker clarity) followed by a
//! `tanh` soft clipper whose ceiling is exactly `-1.0 dBFS`, so the output can never digitally
//! clip no matter how many impacts overlap.

// DSP math intentionally converts between sample indices (`usize`) and seconds (`f32`); all
// indices are bounded by short voice lengths (< 1 s = 48 000 samples), so precision is exact.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use std::collections::BTreeMap;
use std::f32::consts::{PI, TAU};

use sim_core::WeaponArchetype;

use crate::audio_diag::{CooldownRejection, SynthesizedComponent, SynthesizedVoice};

/// Synthesis sample rate in Hz (identical to the video pipeline's audio track).
pub const SFX_SAMPLE_RATE: u32 = 48_000;
const SR: f32 = 48_000.0;

/// Maximum relative pitch jitter per event (`±3 %`).
pub const PITCH_JITTER: f32 = 0.03;
/// Maximum gain jitter per event in decibels (`±1.5 dB`).
pub const GAIN_JITTER_DB: f32 = 1.5;

/// Parries closer than this (seconds) stack the combo pitch.
pub const PARRY_COMBO_WINDOW_SECS: f32 = 0.5;
/// Parries further apart than this (seconds) reset the combo pitch to `1.0x`.
pub const PARRY_COMBO_RESET_SECS: f32 = 0.6;
/// Pitch increase per combo stack (`+4 %`).
pub const PARRY_COMBO_STEP: f32 = 0.04;
/// Maximum combo pitch multiplier.
pub const PARRY_COMBO_MAX_PITCH: f32 = 1.35;

/// Identical events re-triggered within this many samples (`30 ms`) are ignored.
pub const EVENT_COOLDOWN_SAMPLES: usize = (SFX_SAMPLE_RATE as usize * 30) / 1000;
/// Longer re-trigger cooldown for [`SfxKind::MagicCast`] (`100 ms`) so rapid orb volleys
/// stay subtle and never stack over weapon duels.
pub const MAGIC_CAST_COOLDOWN_SAMPLES: usize = (SFX_SAMPLE_RATE as usize * 100) / 1000;
/// Per-fighter re-trigger cooldown for [`SfxKind::WallClack`] (`90 ms`) so dense bouncy
/// rebounds stay crisp and tactile without spamming or phase-stacking.
pub const WALL_CLACK_COOLDOWN_SAMPLES: usize = (SFX_SAMPLE_RATE as usize * 90) / 1000;
/// Output gain trim for [`SfxKind::MagicCast`] in decibels (`-5.5 dB`, ~`0.53x` amplitude).
pub const MAGIC_CAST_GAIN_DB: f32 = -5.5;

/// Gain reduction applied to non-ultimate SFX while an ultimate is dominant (`-6 dB`).
pub const DUCK_GAIN_DB: f32 = -6.0;
/// Duration of the full-depth duck after an ultimate triggers (`200 ms`).
pub const DUCK_HOLD_SAMPLES: usize = (SFX_SAMPLE_RATE as usize * 200) / 1000;
const DUCK_ATTACK_SAMPLES: usize = (SFX_SAMPLE_RATE as usize * 5) / 1000;
const DUCK_RELEASE_SAMPLES: usize = (SFX_SAMPLE_RATE as usize * 20) / 1000;

/// Master high-pass cutoff in Hz (removes sub-rumble that phone speakers turn into mud).
pub const MASTER_HPF_HZ: f32 = 60.0;
/// Soft-clipper drive applied before `tanh`.
pub const MASTER_DRIVE: f32 = 1.3;
/// Master output ceiling (`-1.0 dBFS` = `10^(-1/20)`).
pub const MASTER_CEILING: f32 = 0.891_250_96;

/// Procedurally synthesized sound-effect recipes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SfxKind {
    /// Metallic blade clash: band-passed noise click + inharmonic modal ring.
    Parry,
    /// Light blade slash (Demon Katana, Colosseum Gladius).
    SlashLight,
    /// Heavy cleaving hit (Executioner Axe, Dragon Slayer).
    HitHeavy,
    /// Spear thrust / arrow pierce (Primal Spear, Titan Bow arrows).
    PierceThrust,
    /// Bowstring twang + arrow whoosh (Titan Bow).
    BowRelease,
    /// Crystalline FM cast (Arcane Wand).
    MagicCast,
    /// Resonant shield clang + thud (Aegis Shield).
    ShieldBlock,
    /// Sub-bass drop + noise riser when an ultimate activates.
    UltimateTrigger,
    /// Deep KO impact with a long metallic crash tail.
    KoFinish,
    /// Crisp mid-fight Raider elimination break + punchy low thud (`320 ms`, non-final Mini-KO).
    MiniKo,
    /// Short dry stone knock for arena wall bounces (`PhysicsProfile::Classic`).
    WallTap,
    /// Crisp short elastic clack/pop (`36 ms`) for `PhysicsProfile::Bouncy` wall/obstacle bounces.
    WallClack,
    /// Iron cog scrape for arena hazard contacts.
    HazardGrind,
    /// Short low-mid impact thump (`48 ms`, `100–215 Hz`) + crisp transient layered on melee hits & KO blows.
    ImpactPunch,
    /// Executioner Axe Signature Ultimate activation (`120 ms` heavy iron rampage cue).
    GuillotineRampage,
    /// Demon Katana Signature activation, a short dry steel draw.
    IaidoFlashCut,
    /// Dragon Slayer Signature activation with loaded blade pressure and a dry stone accent.
    SeismicCleave,
    /// Arcane Wand Signature activation with damped harmonic chime and crystalline sparkle.
    StarfallRicochet,
    /// Titan Bow Signature activation with drawn bowstring tension and aerodynamic wind vane.
    CycloneVolley,
    /// Aegis Shield Signature activation with a damped metallic shield seat and plate latch.
    AegisBastionNova,
    /// Primal Spear Signature activation with lean aerodynamic draw tension and tip friction.
    TripleSkewer,
    /// Colosseum Gladius Signature activation with damped bronze modes and compact metallic gleam.
    GladiatorCrescent,
}

impl SfxKind {
    /// Every core legacy recipe, in preview order (preserves the 14-recipe catalog contract).
    ///
    /// See also [`Self::SIGNATURE_RECIPES`] for weapon-specific Signature activation recipes.
    pub const ALL: [Self; 14] = [
        Self::Parry,
        Self::SlashLight,
        Self::HitHeavy,
        Self::PierceThrust,
        Self::BowRelease,
        Self::MagicCast,
        Self::ShieldBlock,
        Self::UltimateTrigger,
        Self::KoFinish,
        Self::MiniKo,
        Self::WallTap,
        Self::WallClack,
        Self::HazardGrind,
        Self::ImpactPunch,
    ];

    /// Weapon-specific Signature Ultimate procedural recipes (exposed via explicit slug).
    pub const SIGNATURE_RECIPES: [Self; 8] = [
        Self::GuillotineRampage,
        Self::IaidoFlashCut,
        Self::SeismicCleave,
        Self::StarfallRicochet,
        Self::CycloneVolley,
        Self::AegisBastionNova,
        Self::TripleSkewer,
        Self::GladiatorCrescent,
    ];

    /// Rendered voice length in milliseconds (includes the decay tail).
    #[must_use]
    pub const fn duration_ms(self) -> u32 {
        match self {
            Self::Parry => 220,
            Self::SlashLight | Self::IaidoFlashCut => 90,
            Self::HitHeavy | Self::SeismicCleave => 160,
            Self::PierceThrust | Self::WallTap => 80,
            Self::WallClack => 36,
            Self::ImpactPunch => 48,
            Self::BowRelease => 110,
            Self::MagicCast => 75,
            Self::TripleSkewer => 70,
            Self::CycloneVolley | Self::GladiatorCrescent => 85,
            Self::StarfallRicochet => 105,
            Self::AegisBastionNova => 115,
            Self::HazardGrind => 150,
            Self::ShieldBlock => 190,
            Self::UltimateTrigger => 340,
            Self::GuillotineRampage => 120,
            Self::KoFinish => 950,
            Self::MiniKo => 320,
        }
    }

    /// Rendered voice length in samples at [`SFX_SAMPLE_RATE`].
    #[must_use]
    pub const fn len_samples(self) -> usize {
        (SFX_SAMPLE_RATE as usize * self.duration_ms() as usize) / 1000
    }

    /// Re-trigger cooldown in samples (`100 ms` for [`Self::MagicCast`], `90 ms` for
    /// [`Self::WallClack`], `30 ms` for all others).
    #[must_use]
    pub const fn cooldown_samples(self) -> usize {
        match self {
            Self::MagicCast => MAGIC_CAST_COOLDOWN_SAMPLES,
            Self::WallClack => WALL_CLACK_COOLDOWN_SAMPLES,
            _ => EVENT_COOLDOWN_SAMPLES,
        }
    }

    /// Per-recipe output gain trim applied after peak normalization.
    #[must_use]
    pub fn output_gain(self) -> f32 {
        match self {
            Self::MagicCast => db_to_gain(MAGIC_CAST_GAIN_DB),
            _ => 1.0,
        }
    }

    /// Stable human-readable recipe name.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Parry => "Parry",
            Self::SlashLight => "SlashLight",
            Self::HitHeavy => "HitHeavy",
            Self::PierceThrust => "PierceThrust",
            Self::BowRelease => "BowRelease",
            Self::MagicCast => "MagicCast",
            Self::ShieldBlock => "ShieldBlock",
            Self::UltimateTrigger => "UltimateTrigger",
            Self::GuillotineRampage => "GuillotineRampage",
            Self::IaidoFlashCut => "IaidoFlashCut",
            Self::SeismicCleave => "SeismicCleave",
            Self::StarfallRicochet => "StarfallRicochet",
            Self::CycloneVolley => "CycloneVolley",
            Self::AegisBastionNova => "AegisBastionNova",
            Self::TripleSkewer => "TripleSkewer",
            Self::GladiatorCrescent => "GladiatorCrescent",
            Self::KoFinish => "KoFinish",
            Self::MiniKo => "MiniKo",
            Self::WallTap => "WallTap",
            Self::WallClack => "WallClack",
            Self::HazardGrind => "HazardGrind",
            Self::ImpactPunch => "ImpactPunch",
        }
    }

    /// Stable kebab-case CLI/filename slug for this recipe.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Parry => "parry",
            Self::SlashLight => "slash-light",
            Self::HitHeavy => "hit-heavy",
            Self::PierceThrust => "pierce-thrust",
            Self::BowRelease => "bow-release",
            Self::MagicCast => "magic-cast",
            Self::ShieldBlock => "shield-block",
            Self::UltimateTrigger => "ultimate-trigger",
            Self::GuillotineRampage => "guillotine-rampage",
            Self::IaidoFlashCut => "iaido-flash-cut",
            Self::SeismicCleave => "seismic-cleave",
            Self::StarfallRicochet => "starfall-ricochet",
            Self::CycloneVolley => "cyclone-volley",
            Self::AegisBastionNova => "aegis-bastion-nova",
            Self::TripleSkewer => "triple-skewer",
            Self::GladiatorCrescent => "gladiator-crescent",
            Self::KoFinish => "ko-finish",
            Self::MiniKo => "mini-ko",
            Self::WallTap => "wall-tap",
            Self::WallClack => "wall-clack",
            Self::HazardGrind => "hazard-grind",
            Self::ImpactPunch => "impact-punch",
        }
    }

    /// Parses a recipe slug (`"ultimate-trigger"`), `snake_case`, or `UpperCamelCase` name.
    #[must_use]
    pub fn from_slug(value: &str) -> Option<Self> {
        let normalized = value.trim().to_ascii_lowercase().replace('_', "-");
        match normalized.as_str() {
            "parry" => Some(Self::Parry),
            "slash-light" | "slashlight" => Some(Self::SlashLight),
            "hit-heavy" | "hitheavy" => Some(Self::HitHeavy),
            "pierce-thrust" | "piercethrust" => Some(Self::PierceThrust),
            "bow-release" | "bowrelease" => Some(Self::BowRelease),
            "magic-cast" | "magiccast" => Some(Self::MagicCast),
            "shield-block" | "shieldblock" => Some(Self::ShieldBlock),
            "ultimate-trigger" | "ultimatetrigger" => Some(Self::UltimateTrigger),
            "guillotine-rampage" | "guillotinerampage" => Some(Self::GuillotineRampage),
            "iaido-flash-cut" | "iaidoflashcut" => Some(Self::IaidoFlashCut),
            "seismic-cleave" | "seismiccleave" => Some(Self::SeismicCleave),
            "starfall-ricochet" | "starfallricochet" => Some(Self::StarfallRicochet),
            "cyclone-volley" | "cyclonevolley" => Some(Self::CycloneVolley),
            "aegis-bastion-nova" | "aegisbastionnova" => Some(Self::AegisBastionNova),
            "triple-skewer" | "tripleskewer" => Some(Self::TripleSkewer),
            "gladiator-crescent" | "gladiatorcrescent" => Some(Self::GladiatorCrescent),
            "ko-finish" | "kofinish" => Some(Self::KoFinish),
            "mini-ko" | "miniko" => Some(Self::MiniKo),
            "wall-tap" | "walltap" => Some(Self::WallTap),
            "wall-clack" | "wallclack" => Some(Self::WallClack),
            "hazard-grind" | "hazardgrind" => Some(Self::HazardGrind),
            "impact-punch" | "impactpunch" => Some(Self::ImpactPunch),
            _ => None,
        }
    }
}

/// Maps the attacker's weapon archetype to its melee impact recipe.
///
/// Unknown attackers (custom IDs not in the roster) fall back to [`SfxKind::SlashLight`].
#[must_use]
pub const fn impact_sfx_for(archetype: Option<WeaponArchetype>) -> SfxKind {
    match archetype {
        Some(WeaponArchetype::HeavyCrush | WeaponArchetype::BattleAxe) => SfxKind::HitHeavy,
        Some(WeaponArchetype::Spear) => SfxKind::PierceThrust,
        Some(WeaponArchetype::Shield) => SfxKind::ShieldBlock,
        Some(
            WeaponArchetype::RapidSlash
            | WeaponArchetype::ChargeParry
            | WeaponArchetype::Bow
            | WeaponArchetype::Wand,
        )
        | None => SfxKind::SlashLight,
    }
}

/// Per-voice synthesis parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SfxParams {
    /// Base pitch multiplier (e.g. parry combo scaling); micro-jitter is applied on top.
    pub pitch: f32,
    /// Extra weight in `0.0..=1.0` (critical/heavy hits get more low-end body).
    pub intensity: f32,
}

impl Default for SfxParams {
    fn default() -> Self {
        Self {
            pitch: 1.0,
            intensity: 0.0,
        }
    }
}

impl SfxParams {
    fn sanitized(self) -> Self {
        let pitch = if self.pitch.is_finite() {
            self.pitch.clamp(0.5, 2.0)
        } else {
            1.0
        };
        let intensity = if self.intensity.is_finite() {
            self.intensity.clamp(0.0, 1.0)
        } else {
            0.0
        };
        Self { pitch, intensity }
    }
}

/// Deterministic `SplitMix64` PRNG used for noise and micro-variation.
#[derive(Debug, Clone)]
pub struct SfxRng {
    state: u64,
}

impl SfxRng {
    /// Creates a generator from a 64-bit seed.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Returns the next raw 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a uniform value in `[0.0, 1.0)`.
    pub fn next_unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / 16_777_216.0
    }

    /// Returns a uniform value in `[-1.0, 1.0)` (white noise sample).
    pub fn next_bipolar(&mut self) -> f32 {
        self.next_unit().mul_add(2.0, -1.0)
    }
}

/// Derives the per-event seed `match_seed ^ event_tick ^ event_id`.
///
/// `event_id` is rotated into the high word first so `(tick, id)` pairs such as `(2, 1)` and
/// `(3, 0)` never collide.
#[must_use]
pub const fn event_seed(match_seed: u64, event_tick: u64, event_id: u64) -> u64 {
    match_seed ^ event_tick ^ event_id.rotate_left(32)
}

/// Converts decibels to a linear amplitude factor.
#[must_use]
pub fn db_to_gain(db: f32) -> f32 {
    10.0_f32.powf(db / 20.0)
}

/// Deterministic per-event pitch and gain micro-variation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MicroVariation {
    /// Pitch multiplier in `[0.97, 1.03]`.
    pub pitch_mult: f32,
    /// Linear gain multiplier in `[-1.5 dB, +1.5 dB]`.
    pub gain_mult: f32,
}

impl MicroVariation {
    /// Draws a variation from `rng` (consumes exactly two values).
    pub fn from_rng(rng: &mut SfxRng) -> Self {
        let pitch_mult = rng.next_bipolar().mul_add(PITCH_JITTER, 1.0);
        let gain_mult = db_to_gain(rng.next_bipolar() * GAIN_JITTER_DB);
        Self {
            pitch_mult,
            gain_mult,
        }
    }
}

/// RBJ-cookbook biquad filter (transposed direct form II).
#[derive(Debug, Clone, Copy)]
pub struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    fn omega(fc: f32, q: f32) -> (f32, f32) {
        let fc = if fc.is_finite() {
            fc.clamp(10.0, SR * 0.45)
        } else {
            1_000.0
        };
        let q = if q.is_finite() { q.max(0.1) } else { 0.707 };
        let w0 = TAU * fc / SR;
        (w0.cos(), w0.sin() / (2.0 * q))
    }

    fn from_coeffs(b: [f32; 3], a: [f32; 3]) -> Self {
        let [b0, b1, b2] = b;
        let [a0, a1, a2] = a;
        let inv = if a0.abs() > f32::EPSILON {
            1.0 / a0
        } else {
            1.0
        };
        Self {
            b0: b0 * inv,
            b1: b1 * inv,
            b2: b2 * inv,
            a1: a1 * inv,
            a2: a2 * inv,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Second-order low-pass.
    #[must_use]
    pub fn lowpass(fc: f32, q: f32) -> Self {
        let (cos, alpha) = Self::omega(fc, q);
        Self::from_coeffs(
            [(1.0 - cos) * 0.5, 1.0 - cos, (1.0 - cos) * 0.5],
            [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
        )
    }

    /// Second-order high-pass.
    #[must_use]
    pub fn highpass(fc: f32, q: f32) -> Self {
        let (cos, alpha) = Self::omega(fc, q);
        Self::from_coeffs(
            [
                f32::midpoint(1.0, cos),
                -(1.0 + cos),
                f32::midpoint(1.0, cos),
            ],
            [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
        )
    }

    /// Band-pass with constant `0 dB` peak gain.
    #[must_use]
    pub fn bandpass(fc: f32, q: f32) -> Self {
        let (cos, alpha) = Self::omega(fc, q);
        Self::from_coeffs([alpha, 0.0, -alpha], [1.0 + alpha, -2.0 * cos, 1.0 - alpha])
    }

    /// Band-pass spanning `lo..hi` Hz (geometric center, `Q = fc / bandwidth`).
    #[must_use]
    pub fn band(lo: f32, hi: f32) -> Self {
        let center = (lo * hi).max(1.0).sqrt();
        let width = (hi - lo).abs().max(1.0);
        Self::bandpass(center, center / width)
    }

    /// Re-tunes as a band-pass while preserving filter state (for sweeps).
    pub fn retune_bandpass(&mut self, fc: f32, q: f32) {
        let fresh = Self::bandpass(fc, q);
        self.b0 = fresh.b0;
        self.b1 = fresh.b1;
        self.b2 = fresh.b2;
        self.a1 = fresh.a1;
        self.a2 = fresh.a2;
    }

    /// Filters one sample.
    pub fn process(&mut self, x: f32) -> f32 {
        let y = self.b0.mul_add(x, self.z1);
        self.z1 = self.b1.mul_add(x, (-self.a1).mul_add(y, self.z2));
        self.z2 = self.b2.mul_add(x, -self.a2 * y);
        if y.is_finite() {
            y
        } else {
            self.z1 = 0.0;
            self.z2 = 0.0;
            0.0
        }
    }
}

/// Exponential decay reaching `-60 dB` at `dur` seconds and silence afterwards.
fn decay(t: f32, dur: f32) -> f32 {
    if t >= dur || dur <= 0.0 {
        0.0
    } else {
        (-t * 6.9 / dur).exp()
    }
}

/// Linear attack ramp over `att` seconds.
fn attack(t: f32, att: f32) -> f32 {
    if att <= 0.0 || t >= att { 1.0 } else { t / att }
}

/// Exponential pitch glide from `start` to `end` Hz that settles within `dur` seconds.
fn glide(t: f32, start: f32, end: f32, dur: f32) -> f32 {
    (start - end).mul_add((-t * 5.0 / dur.max(1e-3)).exp(), end)
}

/// Gentle `tanh` saturation that adds odd harmonics so sub-bass reads on phone speakers.
fn saturate(x: f32, drive: f32) -> f32 {
    (x * drive).tanh() / drive.tanh()
}

/// Phase accumulator for swept oscillators.
#[derive(Debug, Clone, Copy, Default)]
struct Osc {
    phase: f32,
}

impl Osc {
    fn tick(&mut self, freq: f32) -> f32 {
        let out = self.phase.sin();
        self.phase = (self.phase + TAU * freq / SR).rem_euclid(TAU);
        out
    }
}

fn time_at(i: usize) -> f32 {
    i as f32 / SR
}

fn secs(n: usize) -> f32 {
    n as f32 / SR
}

/// Synthesizes one deterministic mono voice for `kind`.
///
/// The returned buffer has length [`SfxKind::len_samples`], a peak of `gain_mult` (micro
/// variation, about `0.84..=1.19`), and an anti-click fade-out on its final 4 ms.
#[must_use]
pub fn synthesize(kind: SfxKind, params: SfxParams, seed: u64) -> Vec<f32> {
    synthesize_inner(kind, params, seed, false).composite
}

/// Synthesizes one deterministic mono voice for `kind` while genuinely capturing its additive
/// internal synthesis components during the exact same synthesis pass.
///
/// The composite voice is bit-identical to [`synthesize`], and every component is scaled by the
/// composite voice's exact 4 ms anti-click fade and peak-normalization scale factor.
#[must_use]
pub fn synthesize_with_components(kind: SfxKind, params: SfxParams, seed: u64) -> SynthesizedVoice {
    synthesize_inner(kind, params, seed, true)
}

fn synthesize_inner(
    kind: SfxKind,
    params: SfxParams,
    seed: u64,
    capture_components: bool,
) -> SynthesizedVoice {
    let params = params.sanitized();
    let mut rng = SfxRng::new(seed);
    let variation = MicroVariation::from_rng(&mut rng);
    let pitch = params.pitch * variation.pitch_mult;
    let n = kind.len_samples();
    let mut components = Vec::new();
    let tap = capture_components.then_some(&mut components);
    let mut buf = match kind {
        SfxKind::Parry => parry(n, pitch, &mut rng, tap),
        SfxKind::SlashLight => slash_light(n, pitch, params.intensity, &mut rng, tap),
        SfxKind::HitHeavy => hit_heavy(n, pitch, params.intensity, &mut rng, tap),
        SfxKind::PierceThrust => pierce_thrust(n, pitch, &mut rng, tap),
        SfxKind::BowRelease => bow_release(n, pitch, &mut rng, tap),
        SfxKind::MagicCast => magic_cast(n, pitch, tap),
        SfxKind::ShieldBlock => shield_block(n, pitch, &mut rng, tap),
        SfxKind::UltimateTrigger => ultimate_trigger(n, pitch, &mut rng, tap),
        SfxKind::GuillotineRampage => guillotine_rampage(n, pitch, params.intensity, &mut rng, tap),
        SfxKind::IaidoFlashCut => iaido_flash_cut(n, pitch, params.intensity, &mut rng, tap),
        SfxKind::SeismicCleave => seismic_cleave(n, pitch, params.intensity, &mut rng, tap),
        SfxKind::StarfallRicochet => starfall_ricochet(n, pitch, params.intensity, &mut rng, tap),
        SfxKind::CycloneVolley => cyclone_volley(n, pitch, params.intensity, &mut rng, tap),
        SfxKind::AegisBastionNova => aegis_bastion_nova(n, pitch, params.intensity, &mut rng, tap),
        SfxKind::TripleSkewer => triple_skewer(n, pitch, params.intensity, &mut rng, tap),
        SfxKind::GladiatorCrescent => gladiator_crescent(n, pitch, params.intensity, &mut rng, tap),
        SfxKind::KoFinish => ko_finish(n, pitch, &mut rng, tap),
        SfxKind::MiniKo => mini_ko(n, pitch, &mut rng, tap),
        SfxKind::WallTap => wall_tap(n, pitch, &mut rng, tap),
        SfxKind::WallClack => wall_clack(n, pitch, params.intensity, &mut rng, tap),
        SfxKind::HazardGrind => hazard_grind(n, pitch, &mut rng, tap),
        SfxKind::ImpactPunch => impact_punch(n, pitch, params.intensity, &mut rng, tap),
    };
    let output_gain_trim = kind.output_gain();
    finalize_with_components(
        &mut buf,
        variation.gain_mult * output_gain_trim,
        &mut components,
    );
    SynthesizedVoice {
        composite: buf,
        variation,
        output_gain_trim,
        components,
    }
}

/// Anti-click fade-out, peak normalization to `1.0`, then gain jitter.
fn finalize_with_components(buf: &mut [f32], gain: f32, components: &mut [SynthesizedComponent]) {
    let len = buf.len();
    let fade = ((SFX_SAMPLE_RATE as usize * 4) / 1000).min(len / 4).max(1);
    for (k, s) in buf.iter_mut().rev().take(fade).enumerate() {
        *s *= k as f32 / fade as f32;
    }
    let peak = buf
        .iter()
        .copied()
        .filter(|s| s.is_finite())
        .map(f32::abs)
        .fold(0.0_f32, f32::max);
    let scale = if peak > 1e-6 { gain / peak } else { 0.0 };
    for s in buf.iter_mut() {
        *s = if s.is_finite() { *s * scale } else { 0.0 };
    }
    for comp in components {
        for (k, s) in comp.samples.iter_mut().rev().take(fade).enumerate() {
            *s *= k as f32 / fade as f32;
        }
        for s in &mut comp.samples {
            *s = if s.is_finite() { *s * scale } else { 0.0 };
        }
    }
}

fn push_component_samples(
    tap: &mut Option<&mut Vec<SynthesizedComponent>>,
    names: &[&'static str],
    n: usize,
) {
    if let Some(list) = tap.as_deref_mut() {
        list.reserve(names.len());
        for &name in names {
            list.push(SynthesizedComponent {
                name,
                samples: Vec::with_capacity(n),
            });
        }
    }
}

fn record_components(tap: &mut Option<&mut Vec<SynthesizedComponent>>, values: &[f32]) {
    if let Some(list) = tap.as_deref_mut() {
        for (comp, &val) in list.iter_mut().zip(values) {
            comp.samples.push(val);
        }
    }
}

fn parry(
    n: usize,
    pitch: f32,
    rng: &mut SfxRng,
    mut tap: Option<&mut Vec<SynthesizedComponent>>,
) -> Vec<f32> {
    // Transient 0–15 ms: boosted 2.5–6 kHz band-pass noise (+2.8 dB) for sharp steel-scrape bite.
    // Ring 0–180 ms: inharmonic modal partials (1.0, 2.76, 5.40, 8.93) of ~1050 Hz, with drier
    // upper-partial decay so the tail stays crisp instead of bell-like.
    const RATIOS: [f32; 4] = [1.0, 2.76, 5.40, 8.93];
    const AMPS: [f32; 4] = [1.0, 0.55, 0.35, 0.2];
    const DECAYS: [f32; 4] = [0.18, 0.13, 0.064, 0.041];
    let f0 = 1_050.0 * pitch;
    let mut freqs = [0.0_f32; 4];
    for (f, ratio) in freqs.iter_mut().zip(RATIOS) {
        // ±0.4 % per-partial detune keeps each clash alive.
        *f = f0 * ratio * rng.next_bipolar().mul_add(0.004, 1.0);
    }
    let mut click_bp = Biquad::band(2_500.0, 6_000.0);
    push_component_samples(&mut tap, &["click", "modal"], n);
    (0..n)
        .map(|i| {
            let t = time_at(i);
            let click = if t < 0.015 {
                click_bp.process(rng.next_bipolar()) * decay(t, 0.015) * 4.45
            } else {
                0.0
            };
            let modal: f32 = freqs
                .iter()
                .zip(AMPS)
                .zip(DECAYS)
                .map(|((f, a), d)| (TAU * f * t).sin() * a * decay(t, d))
                .sum();
            let modal_part = modal * 0.5;
            record_components(&mut tap, &[click, modal_part]);
            click + modal_part
        })
        .collect()
}

fn slash_light(
    n: usize,
    pitch: f32,
    intensity: f32,
    rng: &mut SfxRng,
    mut tap: Option<&mut Vec<SynthesizedComponent>>,
) -> Vec<f32> {
    // Tighter body punch (180 -> 75 Hz, -3.5 dB) so it contrasts with HitHeavy, led by a sharp
    // >4 kHz high-pass wind-slice (52 ms).
    let mut osc = Osc::default();
    let mut hp1 = Biquad::highpass(4_200.0, 0.707);
    let mut hp2 = Biquad::highpass(4_200.0, 0.707);
    let body_gain = 0.2f32.mul_add(intensity, 0.6);
    push_component_samples(&mut tap, &["body", "slice"], n);
    (0..n)
        .map(|i| {
            let t = time_at(i);
            let body = saturate(osc.tick(glide(t, 180.0 * pitch, 75.0 * pitch, 0.06)), 2.0)
                * decay(t, 0.06)
                * body_gain;
            let slice = hp2.process(hp1.process(rng.next_bipolar()))
                * attack(t, 0.001)
                * decay(t, 0.052)
                * 1.3;
            record_components(&mut tap, &[body, slice]);
            body + slice
        })
        .collect()
}

fn hit_heavy(
    n: usize,
    pitch: f32,
    intensity: f32,
    rng: &mut SfxRng,
    mut tap: Option<&mut Vec<SynthesizedComponent>>,
) -> Vec<f32> {
    // Deeper body 150 -> 35 Hz (110 ms) + 800 Hz–2 kHz crunch (50 ms); crits push low-end.
    let mut osc = Osc::default();
    let mut crunch_bp = Biquad::band(800.0, 2_000.0);
    let body_gain = 0.5f32.mul_add(intensity, 1.0);
    let drive = 2.5 + intensity;
    push_component_samples(&mut tap, &["body", "crunch"], n);
    (0..n)
        .map(|i| {
            let t = time_at(i);
            let body = saturate(osc.tick(glide(t, 150.0 * pitch, 35.0 * pitch, 0.11)), drive)
                * attack(t, 0.0015)
                * decay(t, 0.11)
                * body_gain;
            let crunch = crunch_bp.process(rng.next_bipolar()) * decay(t, 0.05) * 3.0;
            record_components(&mut tap, &[body, crunch]);
            body + crunch
        })
        .collect()
}

fn pierce_thrust(
    n: usize,
    pitch: f32,
    rng: &mut SfxRng,
    mut tap: Option<&mut Vec<SynthesizedComponent>>,
) -> Vec<f32> {
    // Sharp 3.5–7.5 kHz point bite (25 ms) + >4.5 kHz high-pass thrust air (48 ms) over a lean
    // 240 -> 95 Hz body sweep (-3.8 dB) so thrust feels needle-sharp rather than kick-like.
    let mut osc = Osc::default();
    let mut bp = Biquad::band(3_500.0, 7_500.0);
    let mut hp1 = Biquad::highpass(4_500.0, 0.707);
    let mut hp2 = Biquad::highpass(4_500.0, 0.707);
    push_component_samples(&mut tap, &["tip", "air", "body"], n);
    (0..n)
        .map(|i| {
            let t = time_at(i);
            let noise = rng.next_bipolar();
            let tip = bp.process(noise) * decay(t, 0.025) * 1.8;
            let air = hp2.process(hp1.process(noise)) * attack(t, 0.001) * decay(t, 0.048) * 1.25;
            let body = saturate(osc.tick(glide(t, 240.0 * pitch, 95.0 * pitch, 0.055)), 1.8)
                * decay(t, 0.055)
                * 0.58;
            record_components(&mut tap, &[tip, air, body]);
            tip + air + body
        })
        .collect()
}

fn bow_release(
    n: usize,
    pitch: f32,
    rng: &mut SfxRng,
    mut tap: Option<&mut Vec<SynthesizedComponent>>,
) -> Vec<f32> {
    // Damped string 220 -> 140 Hz (80 ms) + boosted band-pass arrow whoosh (+2.5 dB, 55 ms).
    const WHOOSH_SECS: f32 = 0.055;
    let mut osc = Osc::default();
    let mut bp = Biquad::bandpass(1_500.0, 2.0);
    push_component_samples(&mut tap, &["twang", "whoosh"], n);
    (0..n)
        .map(|i| {
            let t = time_at(i);
            let phase = osc.phase;
            let fundamental = osc.tick(glide(t, 220.0 * pitch, 140.0 * pitch, 0.08));
            let string = fundamental + 0.3 * (2.0 * phase).sin() + 0.12 * (3.0 * phase).sin();
            let twang = string * attack(t, 0.0005) * decay(t, 0.08) * 0.9;
            let whoosh = if t < WHOOSH_SECS {
                if i % 16 == 0 {
                    let progress = t / WHOOSH_SECS;
                    bp.retune_bandpass(1_500.0 * 4.0_f32.powf(progress) * pitch, 2.0);
                }
                bp.process(rng.next_bipolar()) * (PI * t / WHOOSH_SECS).sin() * 3.35
            } else {
                0.0
            };
            record_components(&mut tap, &[twang, whoosh]);
            twang + whoosh
        })
        .collect()
}

fn magic_cast(n: usize, pitch: f32, mut tap: Option<&mut Vec<SynthesizedComponent>>) -> Vec<f32> {
    // Soft crystalline FM sparkle: carriers 880 / 1320 / 2640 Hz, ratio 1:2.5, gentle index
    // (0.88) and short 62 ms decay so rapid projectile volleys sit cleanly behind weapon duels.
    const CARRIERS: [(f32, f32); 3] = [(880.0, 1.0), (1_320.0, 0.7), (2_640.0, 0.25)];
    push_component_samples(
        &mut tap,
        &["carrier_880", "carrier_1320", "carrier_2640"],
        n,
    );
    (0..n)
        .map(|i| {
            let t = time_at(i);
            let index = 0.88 * decay(t, 0.032);
            let mut parts = [0.0_f32; 3];
            for (slot, &(fc, amp)) in parts.iter_mut().zip(&CARRIERS) {
                let fc = fc * pitch;
                let modulator = (TAU * fc * 2.5 * t).sin() * index;
                *slot = (TAU * fc * t + modulator).sin() * amp;
            }
            let tone: f32 = parts.iter().copied().sum();
            let att = attack(t, 0.003);
            let dec = decay(t, 0.062);
            if tap.is_some() {
                record_components(
                    &mut tap,
                    &[
                        parts[0] * att * dec,
                        parts[1] * att * dec,
                        parts[2] * att * dec,
                    ],
                );
            }
            tone * att * dec
        })
        .collect()
}

fn shield_block(
    n: usize,
    pitch: f32,
    rng: &mut SfxRng,
    mut tap: Option<&mut Vec<SynthesizedComponent>>,
) -> Vec<f32> {
    // Resonant clang (320 & 510 Hz + inharmonic 827 Hz, 160 ms) + thud 120 -> 55 Hz (80 ms).
    const MODES: [(f32, f32, f32); 3] =
        [(320.0, 1.0, 0.16), (510.0, 0.8, 0.14), (827.0, 0.35, 0.09)];
    let mut osc = Osc::default();
    let mut click_bp = Biquad::band(1_500.0, 4_000.0);
    push_component_samples(&mut tap, &["clang", "thud", "click"], n);
    (0..n)
        .map(|i| {
            let t = time_at(i);
            let clang: f32 = MODES
                .iter()
                .map(|&(f, a, d)| (TAU * f * pitch * t).sin() * a * decay(t, d))
                .sum();
            let clang_part = clang * 0.55;
            let thud = saturate(osc.tick(glide(t, 120.0 * pitch, 55.0 * pitch, 0.08)), 2.2)
                * decay(t, 0.08)
                * 0.9;
            let click = if t < 0.006 {
                click_bp.process(rng.next_bipolar()) * decay(t, 0.006) * 1.5
            } else {
                0.0
            };
            record_components(&mut tap, &[clang_part, thud, click]);
            clang_part + thud + click
        })
        .collect()
}

fn ultimate_trigger(
    n: usize,
    pitch: f32,
    rng: &mut SfxRng,
    mut tap: Option<&mut Vec<SynthesizedComponent>>,
) -> Vec<f32> {
    // Sub drop 110 -> 35 Hz (300 ms) + short 120 ms noise riser (600 Hz -> 5 kHz).
    let mut osc = Osc::default();
    let mut bp = Biquad::bandpass(600.0, 1.5);
    push_component_samples(&mut tap, &["sub", "riser"], n);
    (0..n)
        .map(|i| {
            let t = time_at(i);
            let sub = saturate(osc.tick(glide(t, 110.0 * pitch, 35.0 * pitch, 0.3)), 3.0)
                * attack(t, 0.004)
                * decay(t, 0.3);
            let riser = if t < 0.128 {
                if i % 16 == 0 {
                    let progress = (t / 0.12).min(1.0);
                    bp.retune_bandpass(600.0 * (5_000.0_f32 / 600.0).powf(progress), 1.5);
                }
                let rise = (t / 0.12).min(1.0).powi(2);
                let cut = if t > 0.12 {
                    1.0 - (t - 0.12) / 0.008
                } else {
                    1.0
                };
                bp.process(rng.next_bipolar()) * rise * cut.max(0.0) * 2.0
            } else {
                0.0
            };
            record_components(&mut tap, &[sub, riser]);
            sub + riser
        })
        .collect()
}

fn guillotine_rampage(
    n: usize,
    pitch: f32,
    intensity: f32,
    rng: &mut SfxRng,
    mut tap: Option<&mut Vec<SynthesizedComponent>>,
) -> Vec<f32> {
    // Executioner Axe Signature activation (120 ms / 5,760 samples): heavy forged iron
    // preparation cue with immediate 1.15–2.2 kHz metallic edge, damped 350–950 Hz
    // inharmonic iron modes, short 520 -> 280 Hz low-mid mass sweep, and controlled
    // 800–2,200 Hz preparatory blade air.
    const IRON_MODES: [(f32, f32, f32); 4] = [
        (372.0, 0.85, 0.095),
        (563.0, 0.90, 0.084),
        (761.0, 0.68, 0.068),
        (937.0, 0.48, 0.052),
    ];
    const EDGE_MODES: [(f32, f32, f32); 3] = [
        (1_280.0, 0.52, 0.019),
        (1_690.0, 0.44, 0.016),
        (2_080.0, 0.30, 0.013),
    ];
    const EDGE_DUR: f32 = 0.025;
    const AIR_DUR: f32 = 0.072;

    let mut mode_freqs = [0.0_f32; 4];
    let mut mode_phases = [0.0_f32; 4];
    for ((freq_slot, phase_slot), (base_hz, _, _)) in
        mode_freqs.iter_mut().zip(&mut mode_phases).zip(IRON_MODES)
    {
        // ±0.6 % per-mode detune and bounded deterministic phase keep repeats alive.
        *freq_slot = base_hz * pitch * rng.next_bipolar().mul_add(0.006, 1.0);
        *phase_slot = rng.next_unit() * 0.6;
    }

    let edge_lo = (1_150.0 * pitch).clamp(600.0, 4_200.0);
    let edge_hi = (2_200.0 * pitch).clamp(edge_lo + 200.0, 8_000.0);
    let mut edge_bp1 = Biquad::band(edge_lo, edge_hi);
    let mut edge_bp2 = Biquad::band(edge_lo, edge_hi);
    let mut weight_osc = Osc::default();
    let air_start_hz = (1_950.0 * pitch).clamp(600.0, 4_800.0);
    let mut air_bp = Biquad::bandpass(air_start_hz, 1.6);
    let mut air_highcut = Biquad::lowpass((2_500.0 * pitch).clamp(1_100.0, 6_500.0), 0.707);

    let edge_boost = 0.15_f32.mul_add(intensity, 1.0);
    let weight_boost = 0.22_f32.mul_add(intensity, 1.0);
    let weight_drive = 0.30_f32.mul_add(intensity, 1.5);

    push_component_samples(
        &mut tap,
        &["iron_edge", "iron_modes", "low_mid_weight", "blade_air"],
        n,
    );
    (0..n)
        .map(|i| {
            let t = time_at(i);

            // Layer 1 — Iron Edge: lead 1.15–2.2 kHz metallic bite + brief scrape transient.
            let iron_edge = if t < EDGE_DUR {
                let filtered = edge_bp2.process(edge_bp1.process(rng.next_bipolar()));
                let scrape: f32 = EDGE_MODES
                    .iter()
                    .map(|&(f, a, d)| (TAU * f * pitch * t).sin() * a * decay(t, d))
                    .sum();
                let att = attack(t, 0.0025);
                let noise_part = filtered * decay(t, 0.023) * 7.2;
                let transient_part = scrape * 0.85;
                (noise_part + transient_part) * att * edge_boost
            } else {
                0.0
            };

            // Layer 2 — Iron Modes: damped inharmonic iron resonance (350–950 Hz).
            let modes_raw: f32 = mode_freqs
                .iter()
                .zip(mode_phases)
                .zip(IRON_MODES)
                .map(|((&f, ph), (_, amp, dur))| (TAU * f * t + ph).sin() * amp * decay(t, dur))
                .sum();
            let iron_modes = saturate(modes_raw * 0.42, 1.35) * attack(t, 0.004) * 0.72;

            // Layer 3 — Low-Mid Weight: short 520 -> 280 Hz sweep (~55 ms) above sub-bass.
            let weight_phase = weight_osc.phase;
            let weight_fund = weight_osc.tick(glide(t, 520.0 * pitch, 280.0 * pitch, 0.055));
            let weight_wave = weight_fund + 0.22 * (2.0 * weight_phase).sin();
            let low_mid_weight = saturate(weight_wave, weight_drive)
                * attack(t, 0.005)
                * decay(t, 0.058)
                * 0.52
                * weight_boost;

            // Layer 4 — Blade Air: 800–2,200 Hz downward-swept air texture (~72 ms).
            let blade_air = if t < AIR_DUR {
                if i % 16 == 0 {
                    let progress = (t / AIR_DUR).clamp(0.0, 1.0);
                    let fc = (1_950.0 * (920.0_f32 / 1_950.0).powf(progress) * pitch)
                        .clamp(450.0, 4_800.0);
                    air_bp.retune_bandpass(fc, 1.6);
                }
                let air_shaped = air_highcut.process(air_bp.process(rng.next_bipolar()));
                air_shaped * attack(t, 0.012) * decay(t, AIR_DUR) * 1.65
            } else {
                0.0
            };

            record_components(
                &mut tap,
                &[iron_edge, iron_modes, low_mid_weight, blade_air],
            );
            iron_edge + iron_modes + low_mid_weight + blade_air
        })
        .collect()
}

fn iaido_flash_cut(
    n: usize,
    pitch: f32,
    intensity: f32,
    rng: &mut SfxRng,
    mut tap: Option<&mut Vec<SynthesizedComponent>>,
) -> Vec<f32> {
    const DRAW_DURATION: f32 = 0.038;
    const EDGE_DURATION: f32 = 0.016;
    const AIR_START: f32 = 0.003;
    const AIR_DURATION: f32 = 0.028;
    const MODES: [(f32, f32, f32); 4] = [
        (1_120.0, 0.18, 0.069),
        (1_753.0, 0.26, 0.053),
        (2_389.0, 0.14, 0.042),
        (3_071.0, 0.08, 0.032),
    ];

    let modes = MODES.map(|(frequency, amplitude, duration)| {
        let detune = rng.next_bipolar().mul_add(0.005, 1.0);
        (
            frequency * pitch * detune,
            amplitude,
            duration,
            rng.next_unit() * 0.7,
        )
    });
    let mut draw = Biquad::bandpass(1_430.0 * pitch, 2.1);
    let mut draw_highpass = Biquad::highpass(1_180.0 * pitch, 0.707);
    let mut draw_lowpass = Biquad::lowpass(3_380.0 * pitch, 0.707);
    let mut edge = Biquad::band(2_450.0 * pitch, 4_320.0 * pitch);
    let mut edge_focus = edge;
    let mut air = Biquad::band(730.0 * pitch, 2_700.0 * pitch);
    let mut air_lowpass = Biquad::lowpass(2_800.0 * pitch, 0.707);
    let friction_level = intensity.mul_add(0.16, 1.0);

    push_component_samples(
        &mut tap,
        &["unsheathe", "steel_edge", "metal_modes", "air_slice"],
        n,
    );
    (0..n)
        .map(|i| {
            let t = time_at(i);
            let unsheathe = if t < DRAW_DURATION {
                if i % 16 == 0 {
                    let center = glide(t, 1_430.0, 2_820.0, DRAW_DURATION) * pitch;
                    draw.retune_bandpass(center, 2.1);
                }
                let friction =
                    draw_lowpass.process(draw_highpass.process(draw.process(rng.next_bipolar())));
                friction
                    * attack(t, 0.005)
                    * decay((t - 0.005).max(0.0), DRAW_DURATION - 0.005)
                    * 4.4
                    * friction_level
            } else {
                0.0
            };
            let steel_edge = if t < EDGE_DURATION {
                edge_focus.process(edge.process(rng.next_bipolar()))
                    * attack(t, 0.002)
                    * decay(t, EDGE_DURATION)
                    * 1.95
            } else {
                0.0
            };
            let metal_modes = modes
                .iter()
                .map(|&(frequency, amplitude, duration, phase)| {
                    (TAU * frequency * t + phase).sin() * amplitude * decay(t, duration)
                })
                .sum::<f32>()
                * attack(t, 0.0035);
            let air_time = t - AIR_START;
            let air_slice = if (0.0..AIR_DURATION).contains(&air_time) {
                air_lowpass.process(air.process(rng.next_bipolar()))
                    * attack(air_time, 0.006)
                    * decay(air_time, AIR_DURATION)
                    * 0.68
            } else {
                0.0
            };

            record_components(&mut tap, &[unsheathe, steel_edge, metal_modes, air_slice]);
            unsheathe + steel_edge + metal_modes + air_slice
        })
        .collect()
}

fn seismic_cleave(
    n: usize,
    pitch: f32,
    intensity: f32,
    rng: &mut SfxRng,
    mut tap: Option<&mut Vec<SynthesizedComponent>>,
) -> Vec<f32> {
    const MODES: [(f32, f32, f32); 3] = [
        (337.0, 0.42, 0.142),
        (481.0, 0.24, 0.128),
        (668.0, 0.11, 0.114),
    ];
    let modes = MODES.map(|(frequency, level, duration)| {
        (
            frequency * pitch * rng.next_bipolar().mul_add(0.006, 1.0),
            level,
            duration,
            rng.next_unit() * TAU,
        )
    });
    let mut blade_air = Biquad::bandpass(540.0 * pitch, 1.45);
    let mut air_highpass = Biquad::highpass(380.0 * pitch, 0.707);
    let mut air_lowpass = Biquad::lowpass(2_180.0 * pitch, 0.707);
    let mut grain = Biquad::band(760.0 * pitch, 2_650.0 * pitch);
    let phase = rng.next_unit() * TAU;
    let pressure_gain = intensity.mul_add(0.18, 1.0);
    push_component_samples(
        &mut tap,
        &["blade_pressure", "loaded_air", "stone_grain"],
        n,
    );

    (0..n)
        .map(|index| {
            let t = time_at(index);
            let blade_pressure = modes
                .iter()
                .map(|&(frequency, level, duration, phase)| {
                    (TAU * frequency * t + phase).sin()
                        * level
                        * decay((t - 0.020).max(0.0), duration)
                })
                .sum::<f32>()
                * attack(t, 0.020)
                * pressure_gain;
            if index % 16 == 0 {
                blade_air.retune_bandpass(glide(t, 540.0, 1_540.0, 0.118) * pitch, 1.45);
            }
            let loaded_air = air_lowpass
                .process(air_highpass.process(blade_air.process(rng.next_bipolar())))
                * attack(t, 0.018)
                * decay((t - 0.018).max(0.0), 0.125)
                * 2.55;
            let grain_time = t - 0.016;
            let stone_grain = if grain_time >= 0.0 {
                let texture = (TAU * 46.0 * grain_time + phase).sin().mul_add(0.32, 0.68);
                grain.process(rng.next_bipolar())
                    * texture
                    * texture
                    * attack(grain_time, 0.010)
                    * decay((grain_time - 0.010).max(0.0), 0.097)
                    * 0.77
            } else {
                0.0
            };
            record_components(&mut tap, &[blade_pressure, loaded_air, stone_grain]);
            blade_pressure + loaded_air + stone_grain
        })
        .collect()
}

fn starfall_ricochet(
    n: usize,
    pitch: f32,
    intensity: f32,
    rng: &mut SfxRng,
    mut tap: Option<&mut Vec<SynthesizedComponent>>,
) -> Vec<f32> {
    // Arcane Wand Signature activation (105 ms / 5,040 samples): warm 528/792 Hz damped
    // harmonic chime, restrained 1.32/1.98 kHz crystalline FM sparkle, and dry 1.1–2.45 kHz
    // starlight air shimmer with zero sub-250 Hz buildup.
    const CHIME_MODES: [(f32, f32, f32); 2] = [(528.0, 0.48, 0.086), (792.0, 0.36, 0.072)];
    let chime_modes = CHIME_MODES.map(|(frequency, level, duration)| {
        (
            frequency * pitch * rng.next_bipolar().mul_add(0.004, 1.0),
            level,
            duration,
            rng.next_unit() * TAU,
        )
    });
    let sparkle_base = 1_320.0 * pitch * rng.next_bipolar().mul_add(0.005, 1.0);
    let sparkle_overtone = 1_980.0 * pitch * rng.next_bipolar().mul_add(0.005, 1.0);
    let sparkle_phase = rng.next_unit() * TAU;

    let shimmer_lo = (1_100.0 * pitch).clamp(550.0, 4_500.0);
    let shimmer_hi = (2_450.0 * pitch).clamp(shimmer_lo + 300.0, 8_000.0);
    let mut shimmer_band = Biquad::band(shimmer_lo, shimmer_hi);
    let mut shimmer_highpass = Biquad::highpass((950.0 * pitch).clamp(450.0, 3_600.0), 0.707);

    let chime_gain = intensity.mul_add(0.14, 1.0);
    let sparkle_gain = intensity.mul_add(0.18, 1.0);

    push_component_samples(
        &mut tap,
        &["arcane_chime", "crystal_sparkle", "star_shimmer"],
        n,
    );

    (0..n)
        .map(|index| {
            let t = time_at(index);
            let arcane_chime = chime_modes
                .iter()
                .map(|&(frequency, level, duration, phase)| {
                    (TAU * frequency * t + phase).sin()
                        * level
                        * decay((t - 0.008).max(0.0), duration)
                })
                .sum::<f32>()
                * attack(t, 0.008)
                * chime_gain;

            let fm_index = 0.58 * decay(t, 0.025);
            let mod1 = (TAU * sparkle_base * 2.5 * t).sin() * fm_index;
            let mod2 = (TAU * sparkle_overtone * 2.5 * t).sin() * (fm_index * 0.55);
            let crystal_sparkle = ((TAU * sparkle_base * t + sparkle_phase + mod1).sin() * 0.34
                + (TAU * sparkle_overtone * t + sparkle_phase * 0.5 + mod2).sin() * 0.11)
                * attack(t, 0.005)
                * decay((t - 0.005).max(0.0), 0.058)
                * sparkle_gain;

            let star_shimmer = shimmer_highpass.process(shimmer_band.process(rng.next_bipolar()))
                * attack(t, 0.010)
                * decay((t - 0.010).max(0.0), 0.052)
                * 0.52;

            record_components(&mut tap, &[arcane_chime, crystal_sparkle, star_shimmer]);
            arcane_chime + crystal_sparkle + star_shimmer
        })
        .collect()
}

fn cyclone_volley(
    n: usize,
    pitch: f32,
    intensity: f32,
    rng: &mut SfxRng,
    mut tap: Option<&mut Vec<SynthesizedComponent>>,
) -> Vec<f32> {
    // Titan Bow Signature activation (85 ms / 4,080 samples): taut rising bowstring
    // tension (460->540 Hz & 700->820 Hz), dry bow fiber creak/click (1.5–2.35 kHz), and
    // short aerodynamic wind vane sweep (900->2.6 kHz) with zero sub-250 Hz buildup.
    let mut primary_osc = Osc::default();
    let mut harmonic_osc = Osc::default();
    let detune = rng.next_bipolar().mul_add(0.005, 1.0);
    let fiber_lo = (1_500.0 * pitch).clamp(700.0, 4_800.0);
    let fiber_hi = (2_350.0 * pitch).clamp(fiber_lo + 250.0, 7_600.0);
    let mut fiber_band = Biquad::band(fiber_lo, fiber_hi);
    let mut wind_sweep = Biquad::bandpass((900.0 * pitch).clamp(450.0, 3_600.0), 1.75);
    let mut wind_highpass = Biquad::highpass((650.0 * pitch).clamp(320.0, 2_800.0), 0.707);
    let mut wind_lowpass = Biquad::lowpass((3_400.0 * pitch).clamp(1_600.0, 8_200.0), 0.707);

    let tension_gain = intensity.mul_add(0.15, 1.0);
    let wind_gain = intensity.mul_add(0.18, 1.0);

    push_component_samples(&mut tap, &["string_tension", "bow_fibers", "wind_vane"], n);

    (0..n)
        .map(|index| {
            let t = time_at(index);
            let f1 = glide(t, 460.0, 540.0, 0.068) * pitch * detune;
            let f2 = glide(t, 700.0, 820.0, 0.068) * pitch * detune;
            let string_tension = (primary_osc.tick(f1) * 0.44 + harmonic_osc.tick(f2) * 0.28)
                * attack(t, 0.007)
                * decay((t - 0.007).max(0.0), 0.062)
                * tension_gain;

            let click_t = t - 0.005;
            let click_env = if click_t >= 0.0 {
                attack(click_t, 0.002) * decay(click_t, 0.014)
            } else {
                0.0
            };
            let fiber_env = attack(t, 0.005) * decay((t - 0.005).max(0.0), 0.050);
            let bow_fibers =
                fiber_band.process(rng.next_bipolar()) * (fiber_env * 0.72 + click_env * 1.15);

            if index % 16 == 0 {
                let center = (glide(t, 900.0, 2_600.0, 0.070) * pitch).clamp(450.0, 7_200.0);
                wind_sweep.retune_bandpass(center, 1.75);
            }
            let wind_vane = wind_lowpass
                .process(wind_highpass.process(wind_sweep.process(rng.next_bipolar())))
                * attack(t, 0.011)
                * decay((t - 0.011).max(0.0), 0.056)
                * 1.45
                * wind_gain;

            record_components(&mut tap, &[string_tension, bow_fibers, wind_vane]);
            string_tension + bow_fibers + wind_vane
        })
        .collect()
}

fn aegis_bastion_nova(
    n: usize,
    pitch: f32,
    intensity: f32,
    rng: &mut SfxRng,
    mut tap: Option<&mut Vec<SynthesizedComponent>>,
) -> Vec<f32> {
    // Aegis Shield Signature activation (115 ms / 5,520 samples): a hard-locking shield seat
    // of three damped metallic chassis modes (350 / 540 / 865 Hz), a brief 1.5–2.8 kHz plate
    // latch, and restrained 480–1,400 Hz pressure air with no sub-250 Hz body.
    const MODES: [(f32, f32, f32); 3] = [
        (350.0, 0.42, 0.085),
        (540.0, 0.30, 0.072),
        (865.0, 0.18, 0.060),
    ];
    const LOCK_DURATION: f32 = 0.018;
    const AIR_START: f32 = 0.006;
    const AIR_DURATION: f32 = 0.065;

    let modes = MODES.map(|(frequency, level, duration)| {
        (
            frequency * pitch * rng.next_bipolar().mul_add(0.005, 1.0),
            level,
            duration,
            rng.next_unit() * TAU,
        )
    });
    let latch_hz = 2_150.0 * pitch * rng.next_bipolar().mul_add(0.005, 1.0);
    let lock_lo = (1_500.0 * pitch).clamp(700.0, 4_800.0);
    let lock_hi = (2_800.0 * pitch).clamp(lock_lo + 300.0, 8_000.0);
    let mut lock_band = Biquad::band(lock_lo, lock_hi);
    let air_lo = (480.0 * pitch).clamp(300.0, 2_400.0);
    let air_hi = (1_400.0 * pitch).clamp(air_lo + 250.0, 5_600.0);
    let mut air_band = Biquad::band(air_lo, air_hi);
    let mut air_highpass = Biquad::highpass((420.0 * pitch).clamp(280.0, 2_000.0), 0.707);

    let seat_gain = intensity.mul_add(0.14, 1.0);
    let lock_gain = intensity.mul_add(0.10, 1.0);

    push_component_samples(&mut tap, &["shield_seat", "bastion_lock", "plate_air"], n);

    (0..n)
        .map(|index| {
            let t = time_at(index);
            let shield_seat = modes
                .iter()
                .map(|&(frequency, level, duration, phase)| {
                    (TAU * frequency * t + phase).sin()
                        * level
                        * decay((t - 0.004).max(0.0), duration)
                })
                .sum::<f32>()
                * attack(t, 0.004)
                * seat_gain;

            let bastion_lock = if t < LOCK_DURATION {
                let tick = lock_band.process(rng.next_bipolar()) * 0.95
                    + (TAU * latch_hz * t).sin() * 0.16;
                tick * attack(t, 0.0015) * decay(t, LOCK_DURATION) * lock_gain
            } else {
                0.0
            };

            let air_time = t - AIR_START;
            let plate_air = if (0.0..AIR_DURATION).contains(&air_time) {
                air_highpass.process(air_band.process(rng.next_bipolar()))
                    * attack(air_time, 0.010)
                    * decay(air_time, AIR_DURATION)
                    * 0.42
            } else {
                0.0
            };

            record_components(&mut tap, &[shield_seat, bastion_lock, plate_air]);
            shield_seat + bastion_lock + plate_air
        })
        .collect()
}

fn triple_skewer(
    n: usize,
    pitch: f32,
    intensity: f32,
    rng: &mut SfxRng,
    mut tap: Option<&mut Vec<SynthesizedComponent>>,
) -> Vec<f32> {
    // Primal Spear Signature activation (70 ms / 3,360 samples): short restrained tension cue
    // preserving the three mechanical thrust timings without adding extra phase audio.
    const MODES: [(f32, f32, f32); 2] = [(620.0, 0.34, 0.052), (985.0, 0.24, 0.040)];
    const TIP_DURATION: f32 = 0.018;

    let modes = MODES.map(|(frequency, level, duration)| {
        (
            frequency * pitch * rng.next_bipolar().mul_add(0.005, 1.0),
            level,
            duration,
            rng.next_unit() * TAU,
        )
    });
    let point_hz = 1_920.0 * pitch * rng.next_bipolar().mul_add(0.005, 1.0);
    let mut air_sweep = Biquad::bandpass((720.0 * pitch).clamp(380.0, 3_200.0), 1.9);
    let mut air_highpass = Biquad::highpass((580.0 * pitch).clamp(300.0, 2_400.0), 0.707);
    let mut air_lowpass = Biquad::lowpass((2_800.0 * pitch).clamp(1_400.0, 7_600.0), 0.707);
    let tip_lo = (1_480.0 * pitch).clamp(700.0, 4_800.0);
    let tip_hi = (2_350.0 * pitch).clamp(tip_lo + 250.0, 7_800.0);
    let mut tip_band = Biquad::band(tip_lo, tip_hi);

    let tension_gain = intensity.mul_add(0.14, 1.0);
    let tip_gain = intensity.mul_add(0.16, 1.0);

    push_component_samples(
        &mut tap,
        &["spear_tension", "tip_friction", "shaft_reed"],
        n,
    );

    (0..n)
        .map(|index| {
            let t = time_at(index);
            if index % 16 == 0 {
                let center = (glide(t, 720.0, 1_380.0, 0.056) * pitch).clamp(400.0, 5_600.0);
                air_sweep.retune_bandpass(center, 1.9);
            }
            let spear_tension = air_lowpass
                .process(air_highpass.process(air_sweep.process(rng.next_bipolar())))
                * attack(t, 0.006)
                * decay((t - 0.006).max(0.0), 0.048)
                * 1.35
                * tension_gain;

            let tip_friction = if t < TIP_DURATION {
                (tip_band.process(rng.next_bipolar()) * 1.15 + (TAU * point_hz * t).sin() * 0.20)
                    * attack(t, 0.0015)
                    * decay(t, TIP_DURATION)
                    * tip_gain
            } else {
                0.0
            };

            let shaft_reed = modes
                .iter()
                .map(|&(frequency, level, duration, phase)| {
                    (TAU * frequency * t + phase).sin()
                        * level
                        * decay((t - 0.004).max(0.0), duration)
                })
                .sum::<f32>()
                * attack(t, 0.004);

            record_components(&mut tap, &[spear_tension, tip_friction, shaft_reed]);
            spear_tension + tip_friction + shaft_reed
        })
        .collect()
}

fn gladiator_crescent(
    n: usize,
    pitch: f32,
    intensity: f32,
    rng: &mut SfxRng,
    mut tap: Option<&mut Vec<SynthesizedComponent>>,
) -> Vec<f32> {
    // Colosseum Gladius Signature activation (85 ms / 4,080 samples): disciplined warm bronze
    // modal resonance (680 / 1,035 / 1,460 Hz), compact metallic edge gleam (1.35–2.8 kHz),
    // and controlled crescent sweep air (620–1,850 Hz) with zero sub-250 Hz buildup.
    const MODES: [(f32, f32, f32); 3] = [
        (680.0, 0.36, 0.068),
        (1_035.0, 0.28, 0.056),
        (1_460.0, 0.16, 0.044),
    ];
    const EDGE_DURATION: f32 = 0.030;
    const AIR_DURATION: f32 = 0.046;

    let modes = MODES.map(|(frequency, level, duration)| {
        (
            frequency * pitch * rng.next_bipolar().mul_add(0.005, 1.0),
            level,
            duration,
            rng.next_unit() * TAU,
        )
    });
    let edge_lo = (1_350.0 * pitch).clamp(650.0, 4_800.0);
    let edge_hi = (2_800.0 * pitch).clamp(edge_lo + 300.0, 8_200.0);
    let mut edge_band = Biquad::band(edge_lo, edge_hi);
    let air_lo = (620.0 * pitch).clamp(360.0, 2_800.0);
    let air_hi = (1_850.0 * pitch).clamp(air_lo + 250.0, 6_400.0);
    let mut air_band = Biquad::band(air_lo, air_hi);
    let mut air_highpass = Biquad::highpass((520.0 * pitch).clamp(300.0, 2_400.0), 0.707);

    let bronze_gain = intensity.mul_add(0.14, 1.0);
    let edge_gain = intensity.mul_add(0.16, 1.0);

    push_component_samples(&mut tap, &["bronze_modes", "gladius_edge", "bronze_air"], n);

    (0..n)
        .map(|index| {
            let t = time_at(index);
            let modes_raw: f32 = modes
                .iter()
                .map(|&(frequency, level, duration, phase)| {
                    (TAU * frequency * t + phase).sin()
                        * level
                        * decay((t - 0.007).max(0.0), duration)
                })
                .sum();
            let bronze_modes = saturate(modes_raw, 1.12) * attack(t, 0.007) * bronze_gain;

            let gladius_edge = if t < EDGE_DURATION {
                edge_band.process(rng.next_bipolar())
                    * attack(t, 0.003)
                    * decay((t - 0.003).max(0.0), EDGE_DURATION)
                    * 0.92
                    * edge_gain
            } else {
                0.0
            };

            let bronze_air = if t < AIR_DURATION {
                air_highpass.process(air_band.process(rng.next_bipolar()))
                    * attack(t, 0.008)
                    * decay((t - 0.008).max(0.0), AIR_DURATION)
                    * 0.54
            } else {
                0.0
            };

            record_components(&mut tap, &[bronze_modes, gladius_edge, bronze_air]);
            bronze_modes + gladius_edge + bronze_air
        })
        .collect()
}

fn ko_finish(
    n: usize,
    pitch: f32,
    rng: &mut SfxRng,
    mut tap: Option<&mut Vec<SynthesizedComponent>>,
) -> Vec<f32> {
    // Deep sub impact 90 -> 28 Hz (450 ms) + long, smoothly decaying metallic crash tail.
    const PARTIALS: [(f32, f32, f32); 6] = [
        (1.0, 0.6, 0.85),
        (1.47, 0.5, 0.75),
        (2.09, 0.4, 0.65),
        (2.56, 0.3, 0.55),
        (3.18, 0.25, 0.48),
        (4.12, 0.2, 0.4),
    ];
    let mut osc = Osc::default();
    let mut crash_bp = Biquad::band(2_500.0, 9_000.0);
    let base = 620.0 * pitch;
    push_component_samples(&mut tap, &["sub", "wash", "metal"], n);
    (0..n)
        .map(|i| {
            let t = time_at(i);
            let sub = saturate(osc.tick(glide(t, 90.0 * pitch, 28.0 * pitch, 0.45)), 3.0)
                * attack(t, 0.003)
                * decay(t, 0.45);
            let wash = crash_bp.process(rng.next_bipolar()) * decay(t, 0.9) * 1.6;
            let metal: f32 = PARTIALS
                .iter()
                .map(|&(r, a, d)| (TAU * base * r * t).sin() * a * decay(t, d))
                .sum();
            let att = attack(t, 0.002);
            let metal_scaled = metal * 0.35;
            let crash = (wash + metal_scaled) * att * 0.5;
            if tap.is_some() {
                record_components(&mut tap, &[sub, wash * att * 0.5, metal_scaled * att * 0.5]);
            }
            sub + crash
        })
        .collect()
}

fn mini_ko(
    n: usize,
    pitch: f32,
    rng: &mut SfxRng,
    mut tap: Option<&mut Vec<SynthesizedComponent>>,
) -> Vec<f32> {
    // Crisp 320 ms metallic shatter break + punchy low thud (155 -> 48 Hz) so mid-raid
    // eliminations pop cleanly without stepping on ongoing multi-fighter combat.
    const PARTIALS: [(f32, f32, f32); 4] = [
        (1.0, 0.55, 0.24),
        (1.53, 0.45, 0.20),
        (2.19, 0.35, 0.16),
        (3.11, 0.25, 0.12),
    ];
    let mut osc = Osc::default();
    let mut shatter_bp = Biquad::band(2_200.0, 7_600.0);
    let base = 740.0 * pitch;
    push_component_samples(&mut tap, &["thud", "crack", "metal_ring"], n);
    (0..n)
        .map(|i| {
            let t = time_at(i);
            let thud = saturate(osc.tick(glide(t, 155.0 * pitch, 48.0 * pitch, 0.18)), 2.5)
                * attack(t, 0.002)
                * decay(t, 0.22);
            let crack = shatter_bp.process(rng.next_bipolar()) * decay(t, 0.14) * 1.45;
            let metal_ring: f32 = PARTIALS
                .iter()
                .map(|&(r, a, d)| (TAU * base * r * t).sin() * a * decay(t, d))
                .sum();
            let thud_part = thud * 0.85;
            let att = attack(t, 0.0015);
            let metal_scaled = metal_ring * 0.42;
            if tap.is_some() {
                record_components(
                    &mut tap,
                    &[thud_part, crack * att * 0.55, metal_scaled * att * 0.55],
                );
            }
            thud_part + (crack + metal_scaled) * att * 0.55
        })
        .collect()
}

fn wall_tap(
    n: usize,
    pitch: f32,
    rng: &mut SfxRng,
    mut tap: Option<&mut Vec<SynthesizedComponent>>,
) -> Vec<f32> {
    // Short dry stone knock (~190 Hz damped thump + brief grit).
    push_component_samples(&mut tap, &["body", "grit"], n);
    (0..n)
        .map(|i| {
            let t = time_at(i);
            let body =
                (TAU * 190.0 * pitch * t).sin() * 0.5 + (TAU * 340.0 * pitch * t).sin() * 0.15;
            let body_part = body * (-t * 115.0).exp();
            let grit = rng.next_bipolar() * (-t * 165.0).exp() * 0.45;
            record_components(&mut tap, &[body_part, grit]);
            body_part + grit
        })
        .collect()
}

fn wall_clack(
    n: usize,
    pitch: f32,
    intensity: f32,
    rng: &mut SfxRng,
    mut tap: Option<&mut Vec<SynthesizedComponent>>,
) -> Vec<f32> {
    // Crisp, short elastic clack/pop (~36 ms): fast pitched sine drop (520 -> 185 Hz) with a soft
    // woody 2nd harmonic and a tight 1.2–3.2 kHz band-pass transient click.
    let mut osc = Osc::default();
    let mut click_bp = Biquad::band(1_200.0, 3_200.0);
    let click_gain = 0.6f32.mul_add(intensity, 1.5);
    push_component_samples(&mut tap, &["pop", "click"], n);
    (0..n)
        .map(|i| {
            let t = time_at(i);
            let phase = osc.phase;
            let fundamental = osc.tick(glide(t, 520.0 * pitch, 185.0 * pitch, 0.022));
            let pop = saturate(fundamental + 0.28 * (2.0 * phase).sin(), 1.4)
                * attack(t, 0.0005)
                * decay(t, 0.030);
            let click = if t < 0.010 {
                click_bp.process(rng.next_bipolar()) * decay(t, 0.009) * click_gain
            } else {
                0.0
            };
            record_components(&mut tap, &[pop, click]);
            pop + click
        })
        .collect()
}

fn hazard_grind(
    n: usize,
    pitch: f32,
    rng: &mut SfxRng,
    mut tap: Option<&mut Vec<SynthesizedComponent>>,
) -> Vec<f32> {
    // Metallic iron cog scrape (~420 Hz FM + grit).
    push_component_samples(&mut tap, &["fm", "grit"], n);
    (0..n)
        .map(|i| {
            let t = time_at(i);
            let modulator = (TAU * 95.0 * t).sin() * 2.5;
            let fm = (TAU * 420.0 * pitch * t + modulator).sin();
            let grit = rng.next_bipolar() * 0.3;
            let env = (-t * 20.0).exp();
            let fm_scaled = fm * 0.7;
            if tap.is_some() {
                record_components(&mut tap, &[fm_scaled * env, grit * env]);
            }
            (fm_scaled + grit) * env
        })
        .collect()
}

fn impact_punch(
    n: usize,
    pitch: f32,
    intensity: f32,
    rng: &mut SfxRng,
    mut tap: Option<&mut Vec<SynthesizedComponent>>,
) -> Vec<f32> {
    // Compact low-mid body thump (100–215 Hz sweep, ~42 ms) + crisp 1.8–4.8 kHz attack transient
    // so melee hits and KO blows punch cleanly through mobile speakers above the 60 Hz master HPF.
    let start_hz = (-20.0_f32).mul_add(intensity, 215.0) * pitch;
    let end_hz = (-15.0_f32).mul_add(intensity, 115.0) * pitch;
    let drive = 0.9_f32.mul_add(intensity, 1.8);
    let click_gain = 0.55_f32.mul_add(intensity, 1.15);
    let body_dur = 0.008_f32.mul_add(intensity, 0.036);
    let mut osc = Osc::default();
    let mut click_bp = Biquad::band(1_800.0, 4_800.0);
    push_component_samples(&mut tap, &["body", "snap"], n);
    (0..n)
        .map(|i| {
            let t = time_at(i);
            let body = saturate(osc.tick(glide(t, start_hz, end_hz, body_dur)), drive)
                * attack(t, 0.0008)
                * decay(t, body_dur);
            let snap = if t < 0.009 {
                click_bp.process(rng.next_bipolar())
                    * attack(t, 0.0003)
                    * decay(t, 0.0075)
                    * click_gain
            } else {
                0.0
            };
            record_components(&mut tap, &[body, snap]);
            body + snap
        })
        .collect()
}

/// Combo pitch multiplier for `stacks` consecutive quick parries (`1.0 + 0.04n`, max `1.35`).
#[must_use]
pub fn combo_pitch_for_stacks(stacks: u32) -> f32 {
    (PARRY_COMBO_STEP * stacks.min(64) as f32 + 1.0).min(PARRY_COMBO_MAX_PITCH)
}

/// Tracks parry timing for combo pitch scaling.
#[derive(Debug, Clone, Default)]
pub struct ParryCombo {
    last_sample: Option<usize>,
    stacks: u32,
}

impl ParryCombo {
    /// Registers a parry at absolute sample position `pos` and returns its pitch multiplier.
    ///
    /// `< 0.5 s` since the previous parry adds a stack, `> 0.6 s` resets, and the gap in between
    /// holds the current pitch.
    pub fn register(&mut self, pos: usize) -> f32 {
        match self.last_sample {
            Some(prev) => {
                let gap = secs(pos.abs_diff(prev));
                if gap < PARRY_COMBO_WINDOW_SECS {
                    self.stacks = self.stacks.saturating_add(1).min(16);
                } else if gap > PARRY_COMBO_RESET_SECS {
                    self.stacks = 0;
                }
            }
            None => self.stacks = 0,
        }
        self.last_sample = Some(pos);
        combo_pitch_for_stacks(self.stacks)
    }

    /// Current number of combo stacks.
    #[must_use]
    pub const fn stacks(&self) -> u32 {
        self.stacks
    }
}

/// Per-`(kind, source)` re-trigger guard against phase stacking (`100 ms` for `MagicCast`,
/// `30 ms` for all other events).
#[derive(Debug, Clone, Default)]
pub struct EventCooldown {
    last: BTreeMap<(SfxKind, String), usize>,
}

impl EventCooldown {
    /// Returns `true` (and records `pos`) when the event may play; `false` if it is a duplicate
    /// within [`SfxKind::cooldown_samples`] and must be ignored.
    pub fn allow(&mut self, kind: SfxKind, source: &str, pos: usize) -> bool {
        self.allow_with_cooldown(kind, source, pos, kind.cooldown_samples())
    }

    /// Like [`Self::allow`], with an explicit cooldown window in samples.
    pub fn allow_with_cooldown(
        &mut self,
        kind: SfxKind,
        source: &str,
        pos: usize,
        cooldown_samples: usize,
    ) -> bool {
        self.check_and_allow_detailed(kind, source, pos, cooldown_samples)
            .is_ok()
    }

    /// Evaluates the cooldown guard and records `pos` on success, or returns structured
    /// [`CooldownRejection`] details when the trigger falls within `cooldown_samples`.
    ///
    /// # Errors
    /// Returns [`CooldownRejection`] when `pos` is closer than `cooldown_samples` to the prior
    /// allowed trigger for `(kind, source)`.
    pub fn check_and_allow_detailed(
        &mut self,
        kind: SfxKind,
        source: &str,
        pos: usize,
        cooldown_samples: usize,
    ) -> Result<(), CooldownRejection> {
        let key = (kind, source.to_owned());
        if let Some(&prev) = self.last.get(&key) {
            let delta = pos.abs_diff(prev);
            if delta < cooldown_samples {
                return Err(CooldownRejection {
                    kind,
                    source_key: key.1,
                    cooldown_samples,
                    previous_sample: prev,
                    delta_samples: delta,
                });
            }
        }
        self.last.insert(key, pos);
        Ok(())
    }
}

/// Ultimate-triggered sidechain ducker for non-ultimate SFX (`-6 dB` for `200 ms`).
#[derive(Debug, Clone, Default)]
pub struct Ducker {
    starts: Vec<usize>,
}

impl Ducker {
    /// Total span affected by one duck window (attack + hold + release).
    pub const WINDOW_SAMPLES: usize = DUCK_HOLD_SAMPLES + DUCK_RELEASE_SAMPLES;

    /// Returns all registered duck window start sample positions in registration order.
    #[must_use]
    pub fn starts(&self) -> &[usize] {
        &self.starts
    }

    /// Registers a duck window at `start`; returns `false` if one already starts there.
    pub fn add(&mut self, start: usize) -> bool {
        if self.starts.contains(&start) {
            return false;
        }
        self.starts.push(start);
        true
    }

    /// Returns `true` if any window overlaps `start..end`.
    #[must_use]
    pub fn overlaps(&self, start: usize, end: usize) -> bool {
        self.starts
            .iter()
            .any(|&s| s < end && start < s.saturating_add(Self::WINDOW_SAMPLES))
    }

    /// Linear gain applied to non-ultimate SFX at absolute sample `pos`.
    #[must_use]
    pub fn gain_at(&self, pos: usize) -> f32 {
        let depth = db_to_gain(DUCK_GAIN_DB);
        self.starts
            .iter()
            .filter(|&&s| pos >= s && pos - s < Self::WINDOW_SAMPLES)
            .map(|&s| {
                let k = pos - s;
                let amount = if k < DUCK_ATTACK_SAMPLES {
                    k as f32 / DUCK_ATTACK_SAMPLES as f32
                } else if k < DUCK_HOLD_SAMPLES {
                    1.0
                } else {
                    1.0 - (k - DUCK_HOLD_SAMPLES) as f32 / DUCK_RELEASE_SAMPLES as f32
                };
                (depth - 1.0).mul_add(amount, 1.0)
            })
            .fold(1.0_f32, f32::min)
    }
}

/// Master chain: `60 Hz` high-pass -> `tanh` soft clip with a `-1.0 dBFS` ceiling.
#[derive(Debug, Clone)]
pub struct MasterBus {
    hpf_l: Biquad,
    hpf_r: Biquad,
}

impl Default for MasterBus {
    fn default() -> Self {
        Self::new()
    }
}

impl MasterBus {
    /// Creates a fresh master chain (Butterworth `Q = 0.707` high-pass).
    #[must_use]
    pub fn new() -> Self {
        Self {
            hpf_l: Biquad::highpass(MASTER_HPF_HZ, std::f32::consts::FRAC_1_SQRT_2),
            hpf_r: Biquad::highpass(MASTER_HPF_HZ, std::f32::consts::FRAC_1_SQRT_2),
        }
    }

    /// Processes one stereo frame.
    pub fn process_frame(&mut self, left: f32, right: f32) -> (f32, f32) {
        (
            soft_clip(self.hpf_l.process(sanitize(left))),
            soft_clip(self.hpf_r.process(sanitize(right))),
        )
    }

    /// Processes an interleaved stereo buffer `[L, R, ...]` into a new mastered buffer.
    pub fn process_interleaved(&mut self, samples: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(samples.len());
        for [l, r] in samples.as_chunks::<2>().0 {
            let (ol, or) = self.process_frame(*l, *r);
            out.push(ol);
            out.push(or);
        }
        out
    }
}

fn sanitize(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

/// `MASTER_CEILING * tanh(x * MASTER_DRIVE)`: dense loudness, never above `-1.0 dBFS`.
#[must_use]
pub fn soft_clip(x: f32) -> f32 {
    MASTER_CEILING * (sanitize(x) * MASTER_DRIVE).tanh()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_recipe_is_deterministic_finite_and_audible() {
        for kind in SfxKind::ALL.into_iter().chain(SfxKind::SIGNATURE_RECIPES) {
            let a = synthesize(kind, SfxParams::default(), 42);
            let b = synthesize(kind, SfxParams::default(), 42);
            assert_eq!(
                a,
                b,
                "{} must be bit-identical for equal seeds",
                kind.label()
            );
            assert_eq!(a.len(), kind.len_samples());
            let peak = a.iter().copied().map(f32::abs).fold(0.0_f32, f32::max);
            assert!(a.iter().all(|s| s.is_finite()));
            let trim = kind.output_gain();
            assert!(
                (0.8 * trim..=1.2 * trim).contains(&peak),
                "{} peak {peak} outside micro-variation range (trim={trim})",
                kind.label()
            );
        }
    }

    #[test]
    fn different_seeds_produce_micro_variation_within_bounds() {
        let a = synthesize(SfxKind::Parry, SfxParams::default(), 1);
        let b = synthesize(SfxKind::Parry, SfxParams::default(), 2);
        assert_ne!(a, b);
        for seed in 0..500 {
            let v = MicroVariation::from_rng(&mut SfxRng::new(seed));
            assert!((0.97..=1.03).contains(&v.pitch_mult));
            assert!((db_to_gain(-1.5)..=db_to_gain(1.5)).contains(&v.gain_mult));
        }
    }

    #[test]
    fn combo_pitch_stacks_caps_and_resets() {
        let tick = 800;
        let mut combo = ParryCombo::default();
        let mut last = combo.register(0);
        assert!((last - 1.0).abs() < 1e-6);
        for k in 1..=12 {
            let p = combo.register(k * 15 * tick); // 0.25 s apart
            assert!(p >= last);
            last = p;
        }
        assert!((last - PARRY_COMBO_MAX_PITCH).abs() < 1e-6);
        // 0.55 s gap holds, 0.7 s gap resets.
        let pos = 12 * 15 * tick;
        let held = combo.register(pos + 33 * tick);
        assert!((held - PARRY_COMBO_MAX_PITCH).abs() < 1e-6);
        let reset = combo.register(pos + 33 * tick + 42 * tick);
        assert!((reset - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cooldown_ignores_duplicates_within_30ms_and_100ms_for_magic_cast() {
        let mut cd = EventCooldown::default();
        assert!(cd.allow(SfxKind::Parry, "a|b", 0));
        assert!(!cd.allow(SfxKind::Parry, "a|b", 800));
        assert!(cd.allow(SfxKind::Parry, "c|d", 800));
        assert!(cd.allow(SfxKind::SlashLight, "a|b", 800));
        assert!(cd.allow(SfxKind::Parry, "a|b", 1_600));

        // MagicCast enforces a 100 ms (4_800 sample) cooldown so Arcane Barrage does not stack.
        assert!(cd.allow(SfxKind::MagicCast, "arcane_wand", 0));
        assert!(!cd.allow(SfxKind::MagicCast, "arcane_wand", 1_600));
        assert!(!cd.allow(SfxKind::MagicCast, "arcane_wand", 4_799));
        assert!(cd.allow(SfxKind::MagicCast, "arcane_wand", 4_800));
    }

    #[test]
    fn ducker_reaches_minus_6db_and_releases() {
        let mut duck = Ducker::default();
        duck.add(1_000);
        assert!((duck.gain_at(999) - 1.0).abs() < 1e-6);
        assert!((duck.gain_at(1_000 + DUCK_HOLD_SAMPLES / 2) - db_to_gain(-6.0)).abs() < 1e-4);
        assert!((duck.gain_at(1_000 + Ducker::WINDOW_SAMPLES) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn master_bus_never_exceeds_minus_1_dbfs_and_removes_dc() {
        let mut bus = MasterBus::new();
        let mut rng = SfxRng::new(7);
        let loud: Vec<f32> = (0..96_000).map(|_| rng.next_bipolar() * 8.0).collect();
        let out = bus.process_interleaved(&loud);
        assert!(
            out.iter()
                .all(|s| s.is_finite() && s.abs() <= MASTER_CEILING)
        );
        assert!((soft_clip(f32::NAN)).abs() < f32::EPSILON);

        let mut bus = MasterBus::new();
        let dc = vec![0.5_f32; 96_000];
        let out = bus.process_interleaved(&dc);
        let tail = out
            .iter()
            .rev()
            .take(200)
            .copied()
            .map(f32::abs)
            .fold(0.0, f32::max);
        assert!(tail < 1e-3, "60 Hz HPF must strip DC, tail={tail}");
    }

    #[test]
    fn impact_mapping_follows_weapon_archetypes() {
        assert_eq!(
            impact_sfx_for(Some(WeaponArchetype::RapidSlash)),
            SfxKind::SlashLight
        );
        assert_eq!(
            impact_sfx_for(Some(WeaponArchetype::ChargeParry)),
            SfxKind::SlashLight
        );
        assert_eq!(
            impact_sfx_for(Some(WeaponArchetype::BattleAxe)),
            SfxKind::HitHeavy
        );
        assert_eq!(
            impact_sfx_for(Some(WeaponArchetype::HeavyCrush)),
            SfxKind::HitHeavy
        );
        assert_eq!(
            impact_sfx_for(Some(WeaponArchetype::Spear)),
            SfxKind::PierceThrust
        );
        assert_eq!(
            impact_sfx_for(Some(WeaponArchetype::Shield)),
            SfxKind::ShieldBlock
        );
        assert_eq!(impact_sfx_for(None), SfxKind::SlashLight);
    }
}
