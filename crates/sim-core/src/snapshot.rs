//! Immutable per-tick simulation snapshots and canonical SHA-256 state hashing.

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Immutable transform and combat snapshot of a single runner body at a simulation tick.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodySnapshot {
    /// Stable contestant identifier.
    pub id: String,
    /// Center position `[x, y]` in world meters.
    pub position: [f32; 2],
    /// Linear velocity `[vx, vy]` in meters/second.
    pub velocity: [f32; 2],
    /// Body rotation angle in radians.
    pub rotation_rad: f32,
    /// Weapon blade angle in radians.
    pub weapon_angle: f32,
    /// Body angular velocity in radians/second.
    pub angular_velocity: f32,
    /// Current health points.
    pub hp: f32,
    /// Maximum health points.
    pub max_hp: f32,
    /// Whether this contestant has been eliminated.
    pub eliminated: bool,
}

/// Immutable transform snapshot of an arena prefab at a simulation tick.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefabSnapshot {
    /// Stable prefab node identifier.
    pub id: String,
    /// Center position `[x, y]` in world meters.
    pub position: [f32; 2],
    /// World rotation angle in radians.
    pub rotation_rad: f32,
}

/// Complete immutable state snapshot emitted by `sim-core` after each simulation tick.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderSnapshot {
    /// Monotonic simulation tick index (0 = initial state before stepping).
    pub tick: u64,
    /// Elapsed simulation time in seconds (`tick * FIXED_DT`).
    pub elapsed_secs: f32,
    /// Runner body snapshots sorted deterministically by `id`.
    pub bodies: Vec<BodySnapshot>,
    /// Arena prefab snapshots sorted deterministically by `id`.
    pub prefabs: Vec<PrefabSnapshot>,
}

impl RenderSnapshot {
    /// Encodes the snapshot into a canonical, platform-independent little-endian byte stream.
    ///
    /// Negative zero (`-0.0_f32`) is normalized to `+0.0_f32` before encoding IEEE-754 bits.
    #[must_use]
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + self.bodies.len() * 64 + self.prefabs.len() * 32);
        out.extend_from_slice(&self.tick.to_le_bytes());
        push_f32(&mut out, self.elapsed_secs);

        push_len(&mut out, self.bodies.len());
        for body in &self.bodies {
            push_str(&mut out, &body.id);
            push_f32(&mut out, body.position[0]);
            push_f32(&mut out, body.position[1]);
            push_f32(&mut out, body.velocity[0]);
            push_f32(&mut out, body.velocity[1]);
            push_f32(&mut out, body.rotation_rad);
            push_f32(&mut out, body.weapon_angle);
            push_f32(&mut out, body.angular_velocity);
            push_f32(&mut out, body.hp);
            push_f32(&mut out, body.max_hp);
            out.push(u8::from(body.eliminated));
        }

        push_len(&mut out, self.prefabs.len());
        for prefab in &self.prefabs {
            push_str(&mut out, &prefab.id);
            push_f32(&mut out, prefab.position[0]);
            push_f32(&mut out, prefab.position[1]);
            push_f32(&mut out, prefab.rotation_rad);
        }

        out
    }

    /// Computes the lowercase 64-character hexadecimal SHA-256 digest of [`Self::canonical_bytes`].
    #[must_use]
    pub fn state_hash_sha256(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(self.canonical_bytes());
        let digest = hasher.finalize();

        let mut hex = String::with_capacity(64);
        for byte in digest {
            let _ = write!(&mut hex, "{byte:02x}");
        }
        hex
    }
}

fn push_f32(buf: &mut Vec<u8>, value: f32) {
    let normalized = if value == 0.0 { 0.0_f32 } else { value };
    buf.extend_from_slice(&normalized.to_le_bytes());
}

fn push_len(buf: &mut Vec<u8>, len: usize) {
    let len_u64 = u64::try_from(len).unwrap_or(u64::MAX);
    buf.extend_from_slice(&len_u64.to_le_bytes());
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    push_len(buf, s.len());
    buf.extend_from_slice(s.as_bytes());
}
