//! Deterministic collision collection and weapon-ball combat rules.

use std::sync::Mutex;

use rapier2d::prelude::{
    ColliderSet, CollisionEvent, ContactPair, EventHandler, Real, RigidBodySet, SoftBodySet,
    SoftBodyTearEvent,
};

use crate::units::{MAX_ANGULAR_SPEED, sanitize_finite};

/// Cooldown in physics substeps between consecutive parries of the same weapon pair.
pub const PARRY_COOLDOWN_SUBSTEPS: u32 = 4;

/// Invulnerability duration in physics substeps after an attacker hits a defender (8 ticks = 16 substeps).
pub const HIT_INVULN_SUBSTEPS: u32 = 16;

/// Cooldown in physics substeps between wall-bounce events for the same runner.
pub const WALL_BOUNCE_COOLDOWN_SUBSTEPS: u32 = 4;

/// Cooldown in physics substeps between hazard hits for the same `(runner, hazard)` pair.
pub const HAZARD_COOLDOWN_SUBSTEPS: u32 = 24;

/// Default hit-stop freeze ticks triggered on a weapon-vs-weapon parry.
pub const DEFAULT_PARRY_HITSTOP_TICKS: u32 = 2;

/// Default hit-stop freeze ticks triggered on a weapon-vs-body impact.
pub const DEFAULT_IMPACT_HITSTOP_TICKS: u32 = 2;

/// Minimum recoil impulse applied on a weapon parry.
pub const PARRY_RECOIL_IMPULSE: f32 = 8.5;

/// Outward push impulse applied when a runner hits an arena hazard cog.
pub const HAZARD_PUSH_IMPULSE: f32 = 12.0;

/// Deterministic entity classification attached to every Rapier2D collider via `user_data: u128`.
#[derive(Debug, Clone, PartialEq)]
pub enum ColliderEntity {
    /// Static arena boundary wall (`ColosseumRing` segment).
    Wall {
        /// Prefab node identifier.
        prefab_id: String,
    },
    /// Dynamic arena hazard (`RotatingIronCog` hub or tooth).
    Hazard {
        /// Prefab node identifier.
        prefab_id: String,
        /// Contact damage dealt to runners.
        contact_damage: f32,
    },
    /// Circular rigid body belonging to a contestant.
    RunnerBody {
        /// Contestant identifier.
        runner_id: String,
    },
    /// Active rotating weapon sensor collider belonging to a contestant.
    RunnerWeapon {
        /// Contestant identifier.
        runner_id: String,
    },
}

/// Thread-safe, deterministic Rapier2D [`EventHandler`] that collects collision start pairs
/// by monotonic `user_data: u128` collider tags and sorts/deduplicates them before processing.
#[derive(Default)]
pub struct CollisionCollector {
    started_pairs: Mutex<Vec<(u128, u128)>>,
}

impl CollisionCollector {
    /// Creates an empty collision collector.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Drains all collected collision pairs in strictly sorted, deduplicated deterministic order.
    #[must_use]
    pub fn drain_sorted_dedup(&self) -> Vec<(u128, u128)> {
        let Ok(mut guard) = self.started_pairs.lock() else {
            return Vec::new();
        };
        let mut pairs = std::mem::take(&mut *guard);
        pairs.sort_unstable();
        pairs.dedup();
        pairs
    }
}

impl EventHandler for CollisionCollector {
    fn handle_collision_event(
        &self,
        _bodies: &RigidBodySet,
        colliders: &ColliderSet,
        event: CollisionEvent,
        _contact_pair: Option<&ContactPair>,
    ) {
        if let CollisionEvent::Started(h1, h2, _) = event
            && let (Some(c1), Some(c2)) = (colliders.get(h1), colliders.get(h2))
        {
            let tag1 = c1.user_data;
            let tag2 = c2.user_data;
            let canonical = if tag1 <= tag2 {
                (tag1, tag2)
            } else {
                (tag2, tag1)
            };
            if let Ok(mut guard) = self.started_pairs.lock() {
                guard.push(canonical);
            }
        }
    }

    fn handle_contact_force_event(
        &self,
        _dt: Real,
        _bodies: &RigidBodySet,
        _colliders: &ColliderSet,
        _contact_pair: &ContactPair,
        _total_force_magnitude: Real,
    ) {
    }

    fn handle_soft_body_tear_event(&self, _soft_bodies: &SoftBodySet, _event: &SoftBodyTearEvent) {}
}

/// Returns a canonically ordered `(min(a, b), max(a, b))` pair of contestant IDs.
#[must_use]
pub fn canonical_pair(a: &str, b: &str) -> (String, String) {
    if a <= b {
        (a.to_owned(), b.to_owned())
    } else {
        (b.to_owned(), a.to_owned())
    }
}

/// Normalizes a 2D displacement vector, falling back to `[1.0, 0.0]` if degenerate or non-finite.
#[must_use]
pub fn normalize_or_fallback(dx: f32, dy: f32) -> [f32; 2] {
    if !dx.is_finite() || !dy.is_finite() {
        return [1.0, 0.0];
    }
    let len = dx.hypot(dy);
    if !len.is_finite() || len <= 1e-5 {
        return [1.0, 0.0];
    }
    [dx / len, dy / len]
}

/// Computes the reversed weapon angular velocity after a parry, clamped to safe bounds.
#[must_use]
pub fn compute_parry_angular_velocity(current_omega: f32, parry_factor: f32) -> f32 {
    let safe_factor = sanitize_finite(parry_factor, 0.95, 1.05).unwrap_or(1.0);
    let reversed = -current_omega * safe_factor;
    sanitize_finite(reversed, -MAX_ANGULAR_SPEED, MAX_ANGULAR_SPEED).unwrap_or(0.0)
}

/// Computes a sanitized, bounded knockback impulse magnitude from weapon mass, spin, and script bonus.
#[must_use]
pub fn compute_knockback_impulse(weapon_mass: f32, weapon_omega: f32, bonus_knockback: f32) -> f32 {
    let base = (weapon_mass.abs() * weapon_omega.abs() * 0.45) + 4.5 + bonus_knockback.max(0.0);
    sanitize_finite(base, 2.0, 45.0).unwrap_or(6.0)
}
