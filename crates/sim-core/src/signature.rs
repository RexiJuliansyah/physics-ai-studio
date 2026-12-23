//! Bespoke 8-weapon Signature Ultimate state machine types, metadata, and pure geometry helpers.
//!
//! All mutable per-fighter Signature state lives inside `RunnerState` keyed by `runner_id`
//! (never `weapon_id`), guaranteeing 100% isolation for duplicate weapons (`2× demon_katana`, etc.).

use std::collections::BTreeSet;
use std::f32::consts::PI;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::schema::WeaponArchetype;

/// Micro i-frame duration in 60 Hz ticks (`6 ticks = 0.10 s`) applied per `(attacker, target)`
/// during Signature multi-hit abilities to prevent point-blank single-frame one-shots.
pub const SIGNATURE_MICRO_IFRAME_TICKS: u32 = 6;

/// Diminishing point-blank damage multiplier schedule for repeated hits from the same
/// multi-projectile Signature cast (`CycloneVolley`, `StarfallRicochet`) on the same target.
pub const SIGNATURE_MULTI_HIT_DECAY: [f32; 5] = [1.0, 0.72, 0.52, 0.38, 0.28];

/// Identifies which of the 8 bespoke Signature Ultimates is active.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SignatureKind {
    /// `titan_bow`: 360° spinning volley firing 9 fast arrows evenly.
    CycloneVolley,
    /// `primal_spear`: Target lock -> clamped dash -> 3 rapid extended thrusts.
    TripleSkewer,
    /// `colosseum_gladius`: Fires 2 piercing ranged crescent slash waves.
    GladiatorCrescent,
    /// `demon_katana`: Short wind-up -> clamped blink-dash through enemy -> delayed flash cut.
    IaidoFlashCut,
    /// `dragon_slayer`: Heavy 180° enlarged greatsword cleave + forward seismic fan shockwave.
    SeismicCleave,
    /// `aegis_shield`: Fortress stance (high DR + projectile intercept) -> radial repulsion nova.
    AegisBastionNova,
    /// `arcane_wand`: Sequential fast homing ricochet orbs bouncing off chamfer arena walls.
    StarfallRicochet,
    /// `executioner_axe`: Locks lowest-HP enemy -> heavy dash -> giant 360° guillotine (+P2 shockwave).
    GuillotineRampage,
}

impl SignatureKind {
    /// Maps any of the 8 starter weapon archetypes to its bespoke Signature Ultimate.
    #[must_use]
    pub const fn from_archetype(archetype: WeaponArchetype) -> Self {
        match archetype {
            WeaponArchetype::Bow => Self::CycloneVolley,
            WeaponArchetype::Spear => Self::TripleSkewer,
            WeaponArchetype::ChargeParry => Self::GladiatorCrescent,
            WeaponArchetype::RapidSlash => Self::IaidoFlashCut,
            WeaponArchetype::HeavyCrush => Self::SeismicCleave,
            WeaponArchetype::Shield => Self::AegisBastionNova,
            WeaponArchetype::Wand => Self::StarfallRicochet,
            WeaponArchetype::BattleAxe => Self::GuillotineRampage,
        }
    }

    /// Stable canonical discriminant byte for deterministic SHA-256 snapshot hashing.
    #[must_use]
    pub const fn canonical_tag(self) -> u8 {
        match self {
            Self::CycloneVolley => 1,
            Self::TripleSkewer => 2,
            Self::GladiatorCrescent => 3,
            Self::IaidoFlashCut => 4,
            Self::SeismicCleave => 5,
            Self::AegisBastionNova => 6,
            Self::StarfallRicochet => 7,
            Self::GuillotineRampage => 8,
        }
    }

    /// Human-readable Signature Ultimate title emitted in `SimEvent::UltimateActivated`.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::CycloneVolley => "Cyclone Volley",
            Self::TripleSkewer => "Triple Skewer",
            Self::GladiatorCrescent => "Gladiator Crescent",
            Self::IaidoFlashCut => "Iaido Flash Cut",
            Self::SeismicCleave => "Seismic Cleave",
            Self::AegisBastionNova => "Aegis Bastion Nova",
            Self::StarfallRicochet => "Starfall Ricochet",
            Self::GuillotineRampage => "Guillotine Rampage",
        }
    }

    /// Concise uppercase HUD effect sub-label for the Signature Ultimate.
    #[must_use]
    pub const fn hud_label(self) -> &'static str {
        match self {
            Self::CycloneVolley => "360 CYCLONE VOLLEY",
            Self::TripleSkewer => "DASH + 3X SKEWER",
            Self::GladiatorCrescent => "CRESCENT SLASH WAVE",
            Self::IaidoFlashCut => "BLINK + DELAYED CUT",
            Self::SeismicCleave => "180 SEISMIC CLEAVE",
            Self::AegisBastionNova => "FORTRESS + NOVA",
            Self::StarfallRicochet => "HOMING STARFALL",
            Self::GuillotineRampage => "360 GUILLOTINE",
        }
    }

    /// Total deterministic duration in 60 Hz ticks for this Signature Ultimate.
    #[must_use]
    pub const fn total_duration_ticks(self) -> u32 {
        match self {
            Self::IaidoFlashCut => 44,
            Self::GladiatorCrescent => 46,
            Self::CycloneVolley | Self::SeismicCleave => 48,
            Self::TripleSkewer | Self::GuillotineRampage => 52,
            Self::AegisBastionNova | Self::StarfallRicochet => 54,
        }
    }
}

/// Lifecycle phase of an active Signature Ultimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SignaturePhase {
    /// Short anticipation telegraph (`0.15..=0.22 s`) before main execution.
    Telegraph,
    /// Primary execution window (dash, spin volley, thrusts, fortress, cleave, barrage).
    Active,
    /// Follow-through / delayed detonation / shockwave fade window.
    Detonate,
}

impl SignaturePhase {
    /// Stable canonical discriminant byte for deterministic SHA-256 snapshot hashing.
    #[must_use]
    pub const fn canonical_tag(self) -> u8 {
        match self {
            Self::Telegraph => 1,
            Self::Active => 2,
            Self::Detonate => 3,
        }
    }
}

/// Immutable per-tick visual & combat state for an active Signature Ultimate,
/// consumed 1:1 by `sim-render` for synchronized non-neon Colosseum VFX.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignatureEffectSnapshot {
    /// Contestant `runner_id` performing the Signature Ultimate.
    pub runner_id: String,
    /// Which of the 8 Signature Ultimates is active.
    pub kind: SignatureKind,
    /// Current phase (`Telegraph`, `Active`, or `Detonate`).
    pub phase: SignaturePhase,
    /// Normalized progress within the current phase (`0.0..=1.0`).
    pub progress: f32,
    /// Anchor / dash-start world position `[x, y]` in meters.
    pub origin: [f32; 2],
    /// Current or dash-end world position `[x, y]` in meters.
    pub target_pos: [f32; 2],
    /// Primary aim or sweep angle in radians.
    pub angle_rad: f32,
    /// Effect radius, thrust reach, or shockwave radius in meters.
    pub radius_m: f32,
    /// Sub-step index (e.g. thrust `1..=3`, volley count, or wave index).
    pub step_index: u8,
    /// `true` when enhanced by Boss Phase 2 Enrage.
    pub empowered: bool,
}

/// Internal per-`runner_id` Signature Ultimate state machine stored inside `RunnerState`.
#[derive(Debug, Clone)]
pub(crate) struct ActiveSignatureState {
    pub cast_id: u64,
    pub kind: SignatureKind,
    pub elapsed_ticks: u32,
    pub total_ticks: u32,
    pub locked_target: Option<String>,
    pub origin: [f32; 2],
    pub end_pos: [f32; 2],
    pub base_angle: f32,
    pub aim_angle: f32,
    pub marked_targets: BTreeSet<String>,
    pub secondary_hit_targets: BTreeSet<String>,
    pub shots_fired: u8,
    pub empowered: bool,
}

/// Per-projectile deterministic metadata for Signature Ultimate projectiles.
#[derive(Debug, Clone)]
pub(crate) struct SignatureProjectileMeta {
    pub cast_id: u64,
    pub piercing: bool,
    pub ignore_blade_parry: bool,
    pub homing_rate_rad_per_sec: f32,
    pub knockback_impulse: f32,
    pub hit_targets: BTreeSet<String>,
}

/// Returns the signed shortest angular difference `target - from` wrapped into `[-PI, PI]`.
#[must_use]
pub fn shortest_angle_diff(from: f32, target: f32) -> f32 {
    let mut d = (target - from) % std::f32::consts::TAU;
    if d > PI {
        d -= std::f32::consts::TAU;
    } else if d < -PI {
        d += std::f32::consts::TAU;
    }
    d
}

/// Returns the deterministic diminishing multiplier for the `hit_index`-th hit (`0`-based)
/// from the same multi-projectile Signature cast on the same target.
#[must_use]
pub fn multi_hit_decay(hit_index: u8) -> f32 {
    SIGNATURE_MULTI_HIT_DECAY
        .get(usize::from(hit_index))
        .copied()
        .unwrap_or(0.25)
}

/// Gently steers velocity vector `vel` toward `target_dir` by at most `max_turn_rad` radians,
/// preserving exact speed magnitude deterministically.
#[must_use]
pub fn steer_velocity_toward(vel: [f32; 2], target_dir: [f32; 2], max_turn_rad: f32) -> [f32; 2] {
    let speed = vel[0].hypot(vel[1]);
    if !speed.is_finite() || speed <= 1e-4 || !max_turn_rad.is_finite() || max_turn_rad <= 0.0 {
        return vel;
    }
    let cur_angle = vel[1].atan2(vel[0]);
    let desired_angle = target_dir[1].atan2(target_dir[0]);
    let delta = shortest_angle_diff(cur_angle, desired_angle).clamp(-max_turn_rad, max_turn_rad);
    let next_angle = cur_angle + delta;
    let (sin_a, cos_a) = next_angle.sin_cos();
    [cos_a * speed, sin_a * speed]
}

/// Returns `true` if a circle at `target_pos` with `target_radius` overlaps a forward cone/fan
/// centered at `origin` along `aim_angle` with half-angle `half_arc_rad` and reach `max_dist`.
#[must_use]
pub fn circle_in_cone(
    origin: [f32; 2],
    aim_angle: f32,
    half_arc_rad: f32,
    max_dist: f32,
    target_pos: [f32; 2],
    target_radius: f32,
) -> bool {
    let dx = target_pos[0] - origin[0];
    let dy = target_pos[1] - origin[1];
    let dist = dx.hypot(dy);
    if !dist.is_finite() || dist > max_dist + target_radius {
        return false;
    }
    if dist <= target_radius + 0.15 {
        return true;
    }
    let ang = dy.atan2(dx);
    let diff = shortest_angle_diff(aim_angle, ang).abs();
    let angular_slack = (target_radius / dist.max(0.25)).min(0.65);
    diff <= half_arc_rad + angular_slack
}
