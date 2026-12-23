//! Lightweight, bounded deterministic projectiles and pure 2D swept-collision geometry.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Maximum number of active projectiles permitted simultaneously across an arena.
pub const MAX_ACTIVE_PROJECTILES: usize = 24;

/// Maximum number of simultaneous active `ArcaneOrb` projectiles per contestant (oldest evicted).
pub const MAX_ACTIVE_ARCANE_ORBS_PER_RUNNER: usize = 10;

/// Maximum number of Ricochet Escalation wall bounces applied to a single `ArcaneOrb`.
pub const MAX_ARCANE_ESCALATION_BOUNCES: u8 = 3;

/// Damage bonus gained per wall bounce by a `ProjectileKind::ArcaneOrb` (up to 3 bounces = `+3.0`).
pub const ARCANE_ESCALATION_DAMAGE_STEP: f32 = 1.0;

/// Fractional base-radius growth per wall bounce by a `ProjectileKind::ArcaneOrb` (`+8%` × 3 = `1.24x`).
pub const ARCANE_ESCALATION_RADIUS_STEP: f32 = 0.08;

/// Maximum number of projectiles a single contestant may spawn in one simulation tick.
pub const MAX_PROJECTILES_PER_RUNNER_PER_TICK: u32 = 5;

/// Minimum sanitized projectile speed in meters/second.
pub const MIN_PROJECTILE_SPEED: f32 = 2.0;

/// Maximum sanitized projectile speed in meters/second.
pub const MAX_PROJECTILE_SPEED: f32 = 28.0;

/// Minimum sanitized projectile damage.
pub const MIN_PROJECTILE_DAMAGE: f32 = 1.0;

/// Maximum sanitized projectile damage.
pub const MAX_PROJECTILE_DAMAGE: f32 = 40.0;

/// Minimum sanitized projectile collision radius in meters.
pub const MIN_PROJECTILE_RADIUS: f32 = 0.08;

/// Maximum sanitized projectile collision radius in meters.
pub const MAX_PROJECTILE_RADIUS: f32 = 0.45;

/// Minimum sanitized projectile lifetime in fixed 60 Hz ticks.
pub const MIN_PROJECTILE_TTL_TICKS: u32 = 10;

/// Maximum sanitized projectile lifetime in fixed 60 Hz ticks.
pub const MAX_PROJECTILE_TTL_TICKS: u32 = 300;

/// Maximum permitted wall/obstacle bounces for a single projectile.
pub const MAX_PROJECTILE_BOUNCES: u8 = 6;

/// Light knockback impulse magnitude applied when a projectile hits a runner body.
pub const PROJECTILE_KNOCKBACK_IMPULSE: f32 = 4.5;

/// Deterministic Ultimate Gauge bonus awarded to a runner who parries an incoming projectile.
pub const PROJECTILE_PARRY_GAUGE_BONUS: f32 = 2.5;

/// Fraction of `gauge_per_impact` awarded to a projectile's owner when it strikes an opponent.
pub const PROJECTILE_HIT_GAUGE_FRACTION: f32 = 0.6;

/// Angular fan step (radians) applied symmetrically when a hook spawns multiple projectiles in one tick.
pub const PROJECTILE_VOLLEY_SPREAD_RAD: f32 = 0.22;

/// Visual and behavioral archetype of a deterministic projectile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProjectileKind {
    /// Straight high-velocity feathered arrow (`Titan Bow`).
    Arrow,
    /// Wall-bouncing crystalline arcane orb (`Arcane Wand`).
    ArcaneOrb,
    /// Piercing ranged crescent slash wave (`Colosseum Gladius` Signature Ultimate).
    CrescentSlash,
}

impl ProjectileKind {
    /// Parses a Rhai script kind string (`"arrow"`, `"arcane_orb"`, or `"crescent_slash"`).
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "arrow" => Some(Self::Arrow),
            "arcane_orb" | "orb" => Some(Self::ArcaneOrb),
            "crescent_slash" | "crescent" => Some(Self::CrescentSlash),
            _ => None,
        }
    }

    /// Returns a stable deterministic discriminant byte for canonical SHA-256 hashing.
    #[must_use]
    pub const fn canonical_tag(self) -> u8 {
        match self {
            Self::Arrow => 1,
            Self::ArcaneOrb => 2,
            Self::CrescentSlash => 3,
        }
    }
}

/// Sanitized projectile spawn request produced by a Rhai weapon hook.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectileSpawnRequest {
    /// Projectile visual/behavioral kind.
    pub kind: ProjectileKind,
    /// Linear speed in meters/second (clamped to `[MIN_PROJECTILE_SPEED, MAX_PROJECTILE_SPEED]`).
    pub speed: f32,
    /// Damage applied on opponent body impact.
    pub damage: f32,
    /// Collision radius in meters.
    pub radius: f32,
    /// Lifetime in fixed 60 Hz ticks.
    pub ttl_ticks: u32,
    /// Remaining wall/obstacle bounces (`0` = despawn on first wall contact).
    pub max_bounces: u8,
}

/// Complete deterministic state of a single active projectile at a simulation tick.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectileState {
    /// Monotonic unique projectile identifier (`BTreeMap` key).
    pub id: u64,
    /// Contestant ID that spawned this projectile (immune to self-collision).
    pub owner_id: String,
    /// Projectile archetype (`Arrow` or `ArcaneOrb`).
    pub kind: ProjectileKind,
    /// World X coordinate in meters.
    pub x: f32,
    /// World Y coordinate in meters.
    pub y: f32,
    /// Linear velocity X in meters/second.
    pub vx: f32,
    /// Linear velocity Y in meters/second.
    pub vy: f32,
    /// Collision radius in meters.
    pub radius: f32,
    /// Damage applied on opponent body impact.
    pub damage: f32,
    /// Remaining lifetime in fixed 60 Hz ticks.
    pub ttl_ticks: u32,
    /// Remaining wall/obstacle bounces before despawning.
    pub remaining_bounces: u8,
    /// Number of ricochet-escalation bounces already accumulated (`0..=3` for `ArcaneOrb`).
    #[serde(default)]
    pub bounce_count: u8,
}

/// Returns the squared minimum distance from point `p` to line segment `[a, b]`.
#[must_use]
pub fn point_to_segment_dist_sq(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len_sq = abx * abx + aby * aby;
    if len_sq <= 1e-10 {
        let dx = p[0] - a[0];
        let dy = p[1] - a[1];
        return dx * dx + dy * dy;
    }
    let t = (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len_sq).clamp(0.0, 1.0);
    let cx = a[0] + abx * t;
    let cy = a[1] + aby * t;
    let dx = p[0] - cx;
    let dy = p[1] - cy;
    dx * dx + dy * dy
}

/// Returns the squared minimum distance between two 2D line segments `[a0, a1]` and `[b0, b1]`.
#[must_use]
pub fn segment_to_segment_dist_sq(a0: [f32; 2], a1: [f32; 2], b0: [f32; 2], b1: [f32; 2]) -> f32 {
    if segments_intersect(a0, a1, b0, b1) {
        return 0.0;
    }
    point_to_segment_dist_sq(a0, b0, b1)
        .min(point_to_segment_dist_sq(a1, b0, b1))
        .min(point_to_segment_dist_sq(b0, a0, a1))
        .min(point_to_segment_dist_sq(b1, a0, a1))
}

/// Reflects velocity vector `vel` across unit normal `normal` if moving into the surface (`dot < 0`).
#[must_use]
pub fn reflect_velocity(vel: [f32; 2], normal: [f32; 2]) -> [f32; 2] {
    let dot = vel[0] * normal[0] + vel[1] * normal[1];
    if dot >= 0.0 {
        return vel;
    }
    [
        vel[0] - 2.0 * dot * normal[0],
        vel[1] - 2.0 * dot * normal[1],
    ]
}

fn segments_intersect(a0: [f32; 2], a1: [f32; 2], b0: [f32; 2], b1: [f32; 2]) -> bool {
    let d1 = cross(b0, b1, a0);
    let d2 = cross(b0, b1, a1);
    let d3 = cross(a0, a1, b0);
    let d4 = cross(a0, a1, b1);

    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
    {
        return true;
    }
    (d1.abs() <= 1e-6 && on_segment(b0, b1, a0))
        || (d2.abs() <= 1e-6 && on_segment(b0, b1, a1))
        || (d3.abs() <= 1e-6 && on_segment(a0, a1, b0))
        || (d4.abs() <= 1e-6 && on_segment(a0, a1, b1))
}

fn cross(o: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

fn on_segment(a: [f32; 2], b: [f32; 2], p: [f32; 2]) -> bool {
    p[0] >= a[0].min(b[0]) - 1e-6
        && p[0] <= a[0].max(b[0]) + 1e-6
        && p[1] >= a[1].min(b[1]) - 1e-6
        && p[1] <= a[1].max(b[1]) + 1e-6
}
