//! Pure `sim-render` cinematic KO helpers: 60 fps snapshot interpolation, smooth slow-mo camera
//! micro-zoom, post-KO winner weapon follow-through, and wall-safe inertial body glide.
//!
//! Never mutates or replaces `sim-core` physics or `final_state_hash`; operates strictly on
//! rendered display snapshots during the slow-mo lead-in and post-KO tail.

use std::collections::BTreeMap;
use std::f32::consts::{FRAC_1_SQRT_2, PI, TAU};

use sim_core::{
    ArenaConfig, BodySnapshot, ContestantConfig, FIXED_DT, PrefabKind, RenderSnapshot,
    chamfered_square_inner_params,
};

use crate::hitstop::KO_SLOWMO_PEAK_ZOOM;

/// Default post-shatter duration in 60 Hz frames for the winner's weapon follow-through (`0.70 s`).
pub const DEFAULT_FOLLOW_THROUGH_FRAMES: u32 = 42;
/// Brief slow-mo recovery ramp at the start of shatter (`~167 ms`) so the blade slices cleanly
/// through the victim's shattering burst before sweeping to rest.
pub const SHATTER_RAMP_FRAMES: u32 = 10;
/// Fast inertial body glide duration in 60 Hz frames (`0.30 s`) after KO shatter.
pub const BODY_GLIDE_FRAMES: u32 = 18;

/// Minimum weapon follow-through arc in degrees when the full window is available.
const MIN_FOLLOW_THROUGH_ARC_DEG: f32 = 225.0;
/// Maximum weapon follow-through arc in degrees when the full window is available.
const MAX_FOLLOW_THROUGH_ARC_DEG: f32 = 350.0;
/// Extra visual wall cushion in meters so the winner's dark ink rim never presses into walls.
const WALL_CLAMP_CUSHION_M: f32 = 0.04;
/// Maximum pre-KO linear speed magnitude carried into the post-KO inertial body glide (`m/s`).
const MAX_GLIDE_INITIAL_SPEED: f32 = 14.0;
/// Fallback angular speed magnitude (`rad/s`) when pre-KO omega cannot be measured cleanly.
const FALLBACK_MIN_OMEGA: f32 = 6.0;

/// Returns the signed shortest angular displacement from `from_rad` to `to_rad` in `(-PI, PI]`.
#[must_use]
pub fn shortest_arc_delta(from_rad: f32, to_rad: f32) -> f32 {
    if !from_rad.is_finite() || !to_rad.is_finite() {
        return 0.0;
    }
    let mut diff = (to_rad - from_rad).rem_euclid(TAU);
    if diff > PI {
        diff -= TAU;
    }
    diff
}

/// Interpolates two consecutive simulation snapshots at fraction `alpha` in `0.0..=1.0`.
///
/// - Orb positions, velocities, weapon scales, prefab poses, and active projectiles interpolate
///   smoothly (projectiles that vanish on `next` extrapolate linearly along their velocity so they
///   glide into contact rather than freezing mid-air).
/// - `weapon_angle` and `rotation_rad` interpolate continuously along the shortest signed arc,
///   avoiding `±π` wrap-around jumps.
/// - HP, Ultimate gauges, stacks, and match stats stay at `prev` during `alpha < 1.0`.
/// - `events` is always cleared on interpolated subframes (`alpha > 0.0`) so simulation events
///   and SFX never double-trigger.
#[must_use]
pub fn interpolate_snapshot(
    prev: &RenderSnapshot,
    next: &RenderSnapshot,
    alpha: f32,
) -> RenderSnapshot {
    let t = if alpha.is_finite() {
        alpha.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if t <= 1e-6 {
        return prev.clone();
    }

    let mut out = prev.clone();
    out.elapsed_secs = lerp_f32(prev.elapsed_secs, next.elapsed_secs, t);
    out.events.clear();

    for body in &mut out.bodies {
        if body.eliminated {
            continue;
        }
        let Some(target) = next.bodies.iter().find(|b| b.id == body.id) else {
            continue;
        };
        if target.eliminated {
            continue;
        }
        body.position = [
            lerp_f32(body.position[0], target.position[0], t),
            lerp_f32(body.position[1], target.position[1], t),
        ];
        body.velocity = [
            lerp_f32(body.velocity[0], target.velocity[0], t),
            lerp_f32(body.velocity[1], target.velocity[1], t),
        ];
        body.rotation_rad = lerp_angle(body.rotation_rad, target.rotation_rad, t);
        body.weapon_angle = lerp_angle(body.weapon_angle, target.weapon_angle, t);
        body.weapon_scale = lerp_f32(body.weapon_scale, target.weapon_scale, t);
    }

    for prefab in &mut out.prefabs {
        let Some(target) = next.prefabs.iter().find(|p| p.id == prefab.id) else {
            continue;
        };
        prefab.position = [
            lerp_f32(prefab.position[0], target.position[0], t),
            lerp_f32(prefab.position[1], target.position[1], t),
        ];
        prefab.rotation_rad = lerp_angle(prefab.rotation_rad, target.rotation_rad, t);
    }

    for proj in &mut out.projectiles {
        if let Some(target) = next.projectiles.iter().find(|p| p.id == proj.id) {
            proj.x = lerp_f32(proj.x, target.x, t);
            proj.y = lerp_f32(proj.y, target.y, t);
            proj.vx = lerp_f32(proj.vx, target.vx, t);
            proj.vy = lerp_f32(proj.vy, target.vy, t);
            proj.radius = lerp_f32(proj.radius, target.radius, t);
        } else {
            let dx = sanitize_finite(proj.vx) * FIXED_DT * t;
            let dy = sanitize_finite(proj.vy) * FIXED_DT * t;
            proj.x = sanitize_finite(proj.x + dx);
            proj.y = sanitize_finite(proj.y + dy);
        }
    }

    out
}

/// Returns the deterministic smooth camera micro-zoom multiplier (`1.00x -> 1.025x`) for slow-mo
/// lead-in frame `frame_index` out of `total_slowmo_frames`.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn slowmo_zoom_at(frame_index: u32, total_slowmo_frames: u32) -> f32 {
    if total_slowmo_frames == 0 {
        return 1.0;
    }
    let progress =
        ((frame_index.saturating_add(1)) as f32 / (total_slowmo_frames + 1) as f32).clamp(0.0, 1.0);
    let eased = smoothstep(progress);
    1.0 + (KO_SLOWMO_PEAK_ZOOM - 1.0) * eased
}

/// Single outward-facing convex arena interior wall half-plane.
#[derive(Debug, Clone, Copy, PartialEq)]
struct InteriorHalfPlane {
    outward_normal: [f32; 2],
    distance: f32,
}

/// Circular interior hazard obstacle to keep clear of during inertial glide.
#[derive(Debug, Clone, Copy, PartialEq)]
struct InteriorHazardCircle {
    center: [f32; 2],
    radius: f32,
}

/// Exact convex playable interior boundary extracted from [`ArenaConfig`] + [`RenderSnapshot`]
/// so post-KO inertial body glide can never penetrate `ChamferedSquare` or `ColosseumRing` walls.
#[derive(Debug, Clone, PartialEq)]
pub struct ArenaInteriorBounds {
    center: [f32; 2],
    planes: Vec<InteriorHalfPlane>,
    hazards: Vec<InteriorHazardCircle>,
}

impl ArenaInteriorBounds {
    /// Extracts convex playable interior half-planes and circular hazards from `arena` & `snapshot`.
    #[must_use]
    pub fn from_arena(arena: &ArenaConfig, snapshot: &RenderSnapshot) -> Self {
        let mut center = [0.0_f32, 0.0_f32];
        let mut planes = Vec::new();
        let mut hazards = Vec::new();

        for node in &arena.nodes {
            let (pos, rot) = snapshot
                .prefabs
                .iter()
                .find(|p| p.id == node.id)
                .map_or_else(
                    || {
                        (
                            node.anchor_position.unwrap_or([0.0, 0.0]),
                            node.rotation_deg.to_radians(),
                        )
                    },
                    |p| (p.position, p.rotation_rad),
                );

            match node.prefab {
                PrefabKind::ChamferedSquare {
                    half_extent,
                    chamfer,
                    wall_thickness,
                } => {
                    let (inner_h, inner_c) =
                        chamfered_square_inner_params(half_extent, chamfer, wall_thickness);
                    let diag = (2.0 * inner_h - inner_c) * FRAC_1_SQRT_2;
                    let local: [([f32; 2], f32); 8] = [
                        ([0.0, -1.0], inner_h),
                        ([FRAC_1_SQRT_2, -FRAC_1_SQRT_2], diag),
                        ([1.0, 0.0], inner_h),
                        ([FRAC_1_SQRT_2, FRAC_1_SQRT_2], diag),
                        ([0.0, 1.0], inner_h),
                        ([-FRAC_1_SQRT_2, FRAC_1_SQRT_2], diag),
                        ([-1.0, 0.0], inner_h),
                        ([-FRAC_1_SQRT_2, -FRAC_1_SQRT_2], diag),
                    ];
                    center = pos;
                    planes = local
                        .into_iter()
                        .map(|(n, dist)| InteriorHalfPlane {
                            outward_normal: rotate_2d(n, rot),
                            distance: dist.max(1.0),
                        })
                        .collect();
                }
                PrefabKind::ColosseumRing {
                    outer_radius,
                    wall_thickness,
                    segments,
                } => {
                    let segs = segments.max(8);
                    let step = TAU / f32::from(segs);
                    let inner_apothem = (outer_radius - wall_thickness).max(1.0);
                    center = pos;
                    planes = (0..segs)
                        .map(|idx| {
                            let theta = rot + f32::from(idx) * step;
                            let (sin_t, cos_t) = theta.sin_cos();
                            InteriorHalfPlane {
                                outward_normal: [cos_t, sin_t],
                                distance: inner_apothem,
                            }
                        })
                        .collect();
                }
                PrefabKind::RotatingIronCog { radius, .. } => {
                    hazards.push(InteriorHazardCircle {
                        center: pos,
                        radius: radius.max(0.1),
                    });
                }
                PrefabKind::StoneSpawnPit { .. } => {}
            }
        }

        if planes.is_empty() {
            planes = fallback_rect_planes(arena);
        }

        Self {
            center,
            planes,
            hazards,
        }
    }

    /// Returns `true` when a circle at `pos` with `body_radius` stays strictly within all interior
    /// wall half-planes (with a small floating-point tolerance).
    #[must_use]
    pub fn contains_circle(&self, pos: [f32; 2], body_radius: f32) -> bool {
        if !pos[0].is_finite() || !pos[1].is_finite() {
            return false;
        }
        let rel = [pos[0] - self.center[0], pos[1] - self.center[1]];
        let r = body_radius.max(0.0);
        for plane in &self.planes {
            let signed = rel[0] * plane.outward_normal[0] + rel[1] * plane.outward_normal[1];
            if signed > plane.distance - r + 1e-3 {
                return false;
            }
        }
        true
    }

    /// Clamps `pos` inside the arena interior using 2-pass corner-safe half-plane projection and
    /// strips outward velocity along any contacted wall or interior hazard.
    #[must_use]
    pub fn clamp_circle(
        &self,
        pos: [f32; 2],
        vel: [f32; 2],
        body_radius: f32,
    ) -> ([f32; 2], [f32; 2]) {
        let mut p = [sanitize_finite(pos[0]), sanitize_finite(pos[1])];
        let mut v = [sanitize_finite(vel[0]), sanitize_finite(vel[1])];
        let margin = body_radius.max(0.0) + WALL_CLAMP_CUSHION_M;

        // 2-pass projection keeps circles strictly inside convex corners (e.g. 45° chamfers).
        for _ in 0..2 {
            for plane in &self.planes {
                let rel_x = p[0] - self.center[0];
                let rel_y = p[1] - self.center[1];
                let limit = (plane.distance - margin).max(0.0);
                let signed = rel_x * plane.outward_normal[0] + rel_y * plane.outward_normal[1];
                if signed > limit {
                    let excess = signed - limit;
                    p[0] -= plane.outward_normal[0] * excess;
                    p[1] -= plane.outward_normal[1] * excess;
                    let vn = v[0] * plane.outward_normal[0] + v[1] * plane.outward_normal[1];
                    if vn > 0.0 {
                        v[0] -= plane.outward_normal[0] * vn;
                        v[1] -= plane.outward_normal[1] * vn;
                    }
                }
            }

            for hazard in &self.hazards {
                let dx = p[0] - hazard.center[0];
                let dy = p[1] - hazard.center[1];
                let min_dist = hazard.radius + margin;
                let dist = dx.hypot(dy);
                if dist < min_dist {
                    let (nx, ny) = if dist > 1e-4 {
                        (dx / dist, dy / dist)
                    } else {
                        (1.0, 0.0)
                    };
                    p[0] = hazard.center[0] + nx * min_dist;
                    p[1] = hazard.center[1] + ny * min_dist;
                    let vn = v[0] * nx + v[1] * ny;
                    if vn < 0.0 {
                        v[0] -= nx * vn;
                        v[1] -= ny * vn;
                    }
                }
            }
        }

        (p, v)
    }
}

/// Per-survivor post-KO follow-through animation state.
#[derive(Debug, Clone)]
struct SurvivorFollowThrough {
    runner_id: String,
    body_radius: f32,
    weapon_angle: f32,
    rotation_rad: f32,
    position: [f32; 2],
    glide_vel: [f32; 2],
    body_angvel: f32,
    angle_steps: Vec<f32>,
    total_arc_deg: f32,
}

/// Deterministic post-KO visual animation controller for all surviving winners (1 in 1v1, or
/// 1–4 surviving Raiders in Boss Raid).
///
/// Replaces the static post-KO `sim-core` freeze with:
/// - Smooth weapon spin completion (`~225°–350°`) in the exact pre-KO `omega` direction with a
///   short post-shatter time-recovery ramp and cubic ease-out deceleration to rest (`omega -> 0`).
/// - Wall-clamped inertial body glide (`~0.30 s`) that eases cleanly to a complete stop.
/// - Clean removal of leftover projectiles once shatter occurs.
#[derive(Debug, Clone)]
pub struct WinnerFollowThrough {
    survivors: Vec<SurvivorFollowThrough>,
    bounds: ArenaInteriorBounds,
    glide_frames: u32,
    frame_cursor: u32,
}

impl WinnerFollowThrough {
    /// Initializes a post-KO follow-through controller for the winning fighter in `ko_snap`.
    ///
    /// Returns `None` when there is no surviving winner (e.g., simultaneous double-KO draw) or
    /// `available_post_ko_frames == 0`.
    #[must_use]
    pub fn new(
        ko_snap: &RenderSnapshot,
        contestants: &[ContestantConfig],
        bounds: ArenaInteriorBounds,
        pre_ko_omega: Option<f32>,
        available_post_ko_frames: u64,
    ) -> Option<Self> {
        let mut omegas = BTreeMap::new();
        if let Some(w) = pre_ko_omega {
            let lead_id = ko_snap
                .stats
                .winner_id
                .as_deref()
                .and_then(|id| ko_snap.bodies.iter().find(|b| b.id == id && !b.eliminated))
                .or_else(|| ko_snap.bodies.iter().find(|b| !b.eliminated))
                .map(|b| b.id.clone());
            if let Some(id) = lead_id {
                omegas.insert(id, w);
            }
        }
        Self::new_multi(
            ko_snap,
            contestants,
            bounds,
            &omegas,
            available_post_ko_frames,
        )
    }

    /// Initializes a post-KO follow-through controller covering every surviving fighter in
    /// `ko_snap` (1 survivor in 1v1; up to 4 surviving Raiders when Raiders win a Boss Raid).
    ///
    /// Returns `None` when no living fighter remains or `available_post_ko_frames == 0`.
    #[must_use]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn new_multi(
        ko_snap: &RenderSnapshot,
        contestants: &[ContestantConfig],
        bounds: ArenaInteriorBounds,
        pre_ko_omegas: &BTreeMap<String, f32>,
        available_post_ko_frames: u64,
    ) -> Option<Self> {
        if available_post_ko_frames == 0 {
            return None;
        }
        let max_frames = u32::try_from(available_post_ko_frames.min(u64::from(u32::MAX)))
            .unwrap_or(DEFAULT_FOLLOW_THROUGH_FRAMES);
        // Leave a short calm landing beat at the end when the tail is long enough so the weapon
        // rests cleanly before the final frame.
        let follow_frames = if max_frames > DEFAULT_FOLLOW_THROUGH_FRAMES + 4 {
            DEFAULT_FOLLOW_THROUGH_FRAMES
        } else if max_frames > 12 {
            max_frames
                .saturating_sub(4)
                .min(DEFAULT_FOLLOW_THROUGH_FRAMES)
        } else {
            max_frames
        };
        let glide_frames = BODY_GLIDE_FRAMES.min(max_frames);

        // Order lead winner first so `total_arc_deg()` / `follow_through_frames()` mirror 1v1.
        let mut living: Vec<&BodySnapshot> =
            ko_snap.bodies.iter().filter(|b| !b.eliminated).collect();
        if living.is_empty() {
            return None;
        }
        if let Some(winner_id) = ko_snap.stats.winner_id.as_deref()
            && let Some(pos) = living.iter().position(|b| b.id == winner_id)
            && pos > 0
        {
            living.swap(0, pos);
        }

        let mut survivors = Vec::with_capacity(living.len());
        for body in living {
            let cfg = contestants.iter().find(|c| c.id == body.id);
            let body_radius = if body.body_radius.is_finite() && body.body_radius > 0.0 {
                body.body_radius
            } else {
                cfg.map_or(0.55, |c| c.weapon.body_radius)
            };
            let fallback_speed = cfg.map_or(FALLBACK_MIN_OMEGA, |c| {
                c.weapon
                    .initial_angular_velocity
                    .abs()
                    .max(FALLBACK_MIN_OMEGA)
            });
            let pre_omega = pre_ko_omegas.get(&body.id).copied();
            let omega = match pre_omega {
                Some(w) if w.is_finite() && w.abs() >= 0.5 => w,
                Some(w) if w.is_finite() && w.abs() > 1e-4 => fallback_speed.copysign(w),
                _ => {
                    let sign = cfg.map_or(1.0_f32, |c| {
                        if c.weapon.initial_angular_velocity < 0.0 {
                            -1.0
                        } else {
                            1.0
                        }
                    });
                    fallback_speed * sign
                }
            };
            let sign = if omega < 0.0 { -1.0_f32 } else { 1.0_f32 };

            let length_ratio =
                (follow_frames as f32 / DEFAULT_FOLLOW_THROUGH_FRAMES as f32).clamp(0.15, 1.0);
            let raw_arc_rad = omega.abs() * (follow_frames as f32 * FIXED_DT) * 0.68;
            let min_arc_rad = (MIN_FOLLOW_THROUGH_ARC_DEG * length_ratio).to_radians();
            let max_arc_rad = (MAX_FOLLOW_THROUGH_ARC_DEG * length_ratio).to_radians();
            let target_arc_rad = raw_arc_rad.clamp(min_arc_rad, max_arc_rad);
            let angle_steps =
                build_follow_through_angle_steps(follow_frames, target_arc_rad * sign);

            let init_vel = [
                sanitize_finite(body.velocity[0]),
                sanitize_finite(body.velocity[1]),
            ];
            let speed = init_vel[0].hypot(init_vel[1]);
            let glide_vel = if speed > MAX_GLIDE_INITIAL_SPEED {
                let scale = MAX_GLIDE_INITIAL_SPEED / speed;
                [init_vel[0] * scale, init_vel[1] * scale]
            } else {
                init_vel
            };
            let (clamped_pos, clamped_vel) =
                bounds.clamp_circle(body.position, glide_vel, body_radius);

            survivors.push(SurvivorFollowThrough {
                runner_id: body.id.clone(),
                body_radius,
                weapon_angle: sanitize_finite(body.weapon_angle),
                rotation_rad: sanitize_finite(body.rotation_rad),
                position: clamped_pos,
                glide_vel: clamped_vel,
                body_angvel: sanitize_finite(body.angular_velocity).clamp(-12.0, 12.0),
                angle_steps,
                total_arc_deg: target_arc_rad.to_degrees(),
            });
        }

        Some(Self {
            survivors,
            bounds,
            glide_frames,
            frame_cursor: 0,
        })
    }

    /// Number of surviving fighters being animated in this follow-through controller.
    #[must_use]
    pub fn survivor_count(&self) -> usize {
        self.survivors.len()
    }

    /// Number of active post-shatter weapon follow-through frames (`0.60–0.80 s` typical).
    #[must_use]
    pub fn follow_through_frames(&self) -> u32 {
        self.survivors
            .first()
            .and_then(|s| u32::try_from(s.angle_steps.len()).ok())
            .unwrap_or(0)
    }

    /// Active weapon follow-through duration in seconds.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn duration_secs(&self) -> f32 {
        (self.follow_through_frames() as f32) * FIXED_DT
    }

    /// Total angular arc in degrees swept by the lead surviving winner's weapon during follow-through.
    #[must_use]
    pub fn total_arc_deg(&self) -> f32 {
        self.survivors.first().map_or(0.0, |s| s.total_arc_deg)
    }

    /// Advances the follow-through animation by one 60 Hz frame and writes all updated survivor
    /// poses (and cleared projectiles) into `display_snapshot`.
    #[allow(clippy::cast_precision_loss)]
    pub fn apply_frame(&mut self, display_snapshot: &mut RenderSnapshot) {
        let k = self.frame_cursor;
        let idx = usize::try_from(k).unwrap_or(usize::MAX);

        // Clear stale `sim-core` hitstop counter and leftover projectiles at shatter/post-KO so
        // surviving slash trails stay alive during follow-through and no projectiles freeze mid-air.
        display_snapshot.hit_stop_ticks = 0;
        display_snapshot.projectiles.clear();

        for survivor in &mut self.survivors {
            if let Some(&da) = survivor.angle_steps.get(idx) {
                survivor.weapon_angle = wrap_angle_signed(survivor.weapon_angle + da);
            }

            let current_vel = if k < self.glide_frames && self.glide_frames > 0 {
                let u = (k as f32 + 0.5) / (self.glide_frames as f32);
                let ease_vel = 0.55 * (1.0 - u).powi(2);
                let step_vel = [
                    survivor.glide_vel[0] * ease_vel,
                    survivor.glide_vel[1] * ease_vel,
                ];
                let next_pos = [
                    survivor.position[0] + step_vel[0] * FIXED_DT,
                    survivor.position[1] + step_vel[1] * FIXED_DT,
                ];
                let (clamped_pos, clamped_vel) =
                    self.bounds
                        .clamp_circle(next_pos, survivor.glide_vel, survivor.body_radius);
                survivor.position = clamped_pos;
                survivor.glide_vel = clamped_vel;
                survivor.rotation_rad = wrap_angle_signed(
                    survivor.rotation_rad + survivor.body_angvel * ease_vel * FIXED_DT,
                );
                [
                    survivor.glide_vel[0] * ease_vel,
                    survivor.glide_vel[1] * ease_vel,
                ]
            } else {
                survivor.glide_vel = [0.0, 0.0];
                [0.0, 0.0]
            };

            if let Some(body) = display_snapshot
                .bodies
                .iter_mut()
                .find(|b| b.id == survivor.runner_id && !b.eliminated)
            {
                body.position = survivor.position;
                body.velocity = current_vel;
                body.weapon_angle = survivor.weapon_angle;
                body.rotation_rad = survivor.rotation_rad;
            }
        }

        self.frame_cursor = self.frame_cursor.saturating_add(1);
    }
}

#[allow(clippy::cast_precision_loss)]
fn build_follow_through_angle_steps(frames: u32, signed_total_arc: f32) -> Vec<f32> {
    let n = usize::try_from(frames).unwrap_or(0);
    if n == 0 || !signed_total_arc.is_finite() || signed_total_arc.abs() <= 1e-6 {
        return Vec::new();
    }
    let ramp_len = (SHATTER_RAMP_FRAMES.min(frames.max(1))) as f32;
    let n_f = frames as f32;
    let mut weights = Vec::with_capacity(n);
    let mut sum = 0.0_f32;
    for k in 0..frames {
        let u = (k as f32 + 0.5) / n_f;
        let ramp_t = ((k as f32 + 0.5) / ramp_len).clamp(0.0, 1.0);
        // Start slightly slowed at shatter (~0.35x) and recover smoothly to 1.0x across ~10 frames
        // while multiplying by the cubic ease-out derivative `(1 - u)^2` so angular speed lands
        // smoothly at 0.0 before the final tail frames.
        let ramp = 0.35 + 0.65 * smoothstep(ramp_t);
        let ease_out_vel = (1.0 - u).powi(2);
        let w = (ramp * ease_out_vel).max(0.0);
        weights.push(w);
        sum += w;
    }
    if sum <= 1e-6 {
        return vec![signed_total_arc / n_f; n];
    }
    let norm = signed_total_arc / sum;
    weights.into_iter().map(|w| w * norm).collect()
}

fn smoothstep(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    let a = sanitize_finite(a);
    let b = sanitize_finite(b);
    a + (b - a) * t
}

fn lerp_angle(from_rad: f32, to_rad: f32, t: f32) -> f32 {
    wrap_angle_signed(sanitize_finite(from_rad) + shortest_arc_delta(from_rad, to_rad) * t)
}

fn wrap_angle_signed(angle: f32) -> f32 {
    let mut a = sanitize_finite(angle).rem_euclid(TAU);
    if a > PI {
        a -= TAU;
    }
    a
}

fn rotate_2d(v: [f32; 2], rad: f32) -> [f32; 2] {
    let (s, c) = rad.sin_cos();
    [v[0] * c - v[1] * s, v[0] * s + v[1] * c]
}

fn fallback_rect_planes(arena: &ArenaConfig) -> Vec<InteriorHalfPlane> {
    let hw = (arena.width_meters * 0.5).max(1.0);
    let hh = (arena.height_meters * 0.5).max(1.0);
    vec![
        InteriorHalfPlane {
            outward_normal: [1.0, 0.0],
            distance: hw,
        },
        InteriorHalfPlane {
            outward_normal: [-1.0, 0.0],
            distance: hw,
        },
        InteriorHalfPlane {
            outward_normal: [0.0, 1.0],
            distance: hh,
        },
        InteriorHalfPlane {
            outward_normal: [0.0, -1.0],
            distance: hh,
        },
    ]
}

fn sanitize_finite(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}
