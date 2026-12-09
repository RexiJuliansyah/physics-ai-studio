//! World coordinate units, fixed timestep constants, and numeric guardrails.

/// Pixels per physics meter (`40.0 px/m`). Conversion to pixels occurs only in `sim-render`.
pub const PIXELS_PER_METER: f32 = 40.0;

/// Fixed outer simulation tick duration (`1 / 60` s, 60 Hz).
pub const FIXED_DT: f32 = 1.0 / 60.0;

/// Number of physics substeps executed per outer simulation tick.
pub const SUBSTEPS_PER_TICK: u32 = 2;

/// Fixed substep duration (`1 / 120` s) used by Rapier2D to prevent fast-weapon tunneling.
pub const SUBSTEP_DT: f32 = FIXED_DT / 2.0;

/// Maximum permitted linear velocity magnitude for any dynamic body (meters/second).
pub const MAX_LINEAR_SPEED: f32 = 35.0;

/// Maximum permitted angular velocity magnitude for any weapon or body (radians/second).
pub const MAX_ANGULAR_SPEED: f32 = 45.0;

/// Default horizontal width of a standard 16:9 arena in meters.
pub const DEFAULT_ARENA_WIDTH_METERS: f32 = 24.0;

/// Default vertical height of a standard 16:9 arena in meters.
pub const DEFAULT_ARENA_HEIGHT_METERS: f32 = 13.5;

/// Rejects non-finite floats (`NaN`, `±Inf`) and clamps finite values into `[min, max]`.
///
/// Returns `None` if `value`, `min`, or `max` is non-finite or if `min > max`.
#[must_use]
pub fn sanitize_finite(value: f32, min: f32, max: f32) -> Option<f32> {
    if !value.is_finite() || !min.is_finite() || !max.is_finite() || min > max {
        return None;
    }
    Some(value.clamp(min, max))
}
