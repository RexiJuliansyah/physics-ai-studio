//! Coordinate-space conversion (`sim-core` meters -> screen pixels -> WGPU NDC) and framing.
//!
//! All Y-axis inversion (`+Y` up in Rapier2D meters -> `+Y` down in screen pixels) is isolated
//! inside this module, keeping `sim-core` 100% pixel-agnostic.

use sim_core::{ArenaConfig, PIXELS_PER_METER, PrefabKind, chamfered_square_world_vertices};

use crate::{AspectRatio, RenderConfig};

/// Explicit vertical screen-space HUD clearance band (`top_y..=bottom_y` in pixels, `+Y` down)
/// used to frame the playable arena cleanly between top and bottom HUD elements (e.g. Boss Raid).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HudClearance {
    /// Lowest Y pixel occupied by top HUD elements (arena top stays strictly below this).
    pub top_y: f32,
    /// Highest Y pixel occupied by bottom HUD elements (arena bottom stays strictly above this).
    pub bottom_y: f32,
}

/// Vertical arena band for `9:16` Boss Raid Shorts (`1080x1920`), clear of top Boss HP bar
/// (`y <= 432`) and bottom Raider Squad cards (`y >= 1276`).
pub const RAID_9X16_CLEARANCE: HudClearance = HudClearance {
    top_y: 438.0,
    bottom_y: 1268.0,
};

/// Vertical arena band for `16:9` Boss Raid Long-Form (`1920x1080`), clear of top Boss HP bar
/// (`y <= 138`) and bottom Raider Squad cards (`y >= 930`).
pub const RAID_16X9_CLEARANCE: HudClearance = HudClearance {
    top_y: 148.0,
    bottom_y: 922.0,
};

/// Orthogonal 2D camera mapping `sim-core` world meters to pixel and WGPU NDC spaces.
#[derive(Debug, Clone, Copy)]
pub struct Camera2D {
    /// Target viewport width in pixels.
    pub width_px: f32,
    /// Target viewport height in pixels.
    pub height_px: f32,
    /// Screen-space pixel anchor `[cx, cy]` corresponding to `center_meters`.
    pub screen_center_px: [f32; 2],
    /// Camera center in world meters (`[x, y]`).
    pub center_meters: [f32; 2],
    /// Isotropic zoom multiplier over `PIXELS_PER_METER` (`pixels = meters * PIXELS_PER_METER * zoom`).
    pub zoom: f32,
    /// Deterministic screen-space shake offset in pixels (`[dx, dy]`).
    pub shake_offset_px: [f32; 2],
    /// Active aspect ratio profile.
    pub aspect: AspectRatio,
}

impl Camera2D {
    /// Constructs a pure screen-space 2D camera (`1:1` pixel-to-NDC mapping) for non-arena scenes
    /// such as tournament brackets, VS spotlights, and champion podiums.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn screen_only(config: RenderConfig) -> Self {
        let (w, h) = config.dimensions();
        let width_px = w as f32;
        let height_px = h as f32;
        Self {
            width_px,
            height_px,
            screen_center_px: [width_px * 0.5, height_px * 0.5],
            center_meters: [0.0, 0.0],
            zoom: 1.0,
            shake_offset_px: [0.0, 0.0],
            aspect: config.aspect,
        }
    }

    /// Constructs a proportional camera framing the entire arena cleanly for `16:9` or `9:16`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn fit_arena(config: RenderConfig, arena: &ArenaConfig) -> Self {
        Self::fit_arena_inner(config, arena, false)
    }

    /// Constructs a proportional camera reserving top clearance for a 16:9 tournament header strip.
    #[must_use]
    pub fn fit_arena_with_banner(config: RenderConfig, arena: &ArenaConfig) -> Self {
        Self::fit_arena_inner(config, arena, true)
    }

    /// Constructs a proportional camera framing `arena` strictly inside `clearance.top_y..=bottom_y`
    /// with safety margins for hitstop/impact camera shake (used by Boss Raid 16:9 and 9:16 HUDs).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn fit_arena_with_clearance(
        config: RenderConfig,
        arena: &ArenaConfig,
        clearance: HudClearance,
    ) -> Self {
        let (w, h) = config.dimensions();
        let width_px = w as f32;
        let height_px = h as f32;
        let (arena_width_m, arena_height_m) = arena_world_span_meters(arena);

        let top = clearance.top_y.clamp(0.0, height_px * 0.5);
        let bottom = clearance.bottom_y.clamp(top + 120.0, height_px);
        let band_h = bottom - top;
        let v_pad = 20.0_f32;
        let viewport_height_px = (band_h - v_pad * 2.0).max(120.0);
        let viewport_width_px = match config.aspect {
            AspectRatio::Widescreen16x9 => width_px * 0.86,
            AspectRatio::Vertical9x16 => width_px * 0.88,
        };
        let screen_center_px = [width_px * 0.5, f32::midpoint(top, bottom)];

        let zoom_x = viewport_width_px / (arena_width_m.max(4.0) * PIXELS_PER_METER);
        let zoom_y = viewport_height_px / (arena_height_m.max(4.0) * PIXELS_PER_METER);
        let zoom = zoom_x.min(zoom_y).max(0.1);

        Self {
            width_px,
            height_px,
            screen_center_px,
            center_meters: [0.0, 0.0],
            zoom,
            shake_offset_px: [0.0, 0.0],
            aspect: config.aspect,
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn fit_arena_inner(config: RenderConfig, arena: &ArenaConfig, has_top_banner: bool) -> Self {
        let (w, h) = config.dimensions();
        let width_px = w as f32;
        let height_px = h as f32;

        // Compute tight bounding span of the arena boundary prefab (or fallback rect).
        let (arena_width_m, arena_height_m) = arena_world_span_meters(arena);
        let chamfered = has_chamfered_square(arena);

        // Reserve clean top/bottom HUD margins so bars and banners never cover the arena boundary.
        // For 9:16 Shorts (`1080x1920`):
        // - Legacy circular/decagon rings stay centered at y=916.
        // - ChamferedSquare (flat horizontal top/bottom edges) centers at y=958.0 (exact midpoint
        //   between Ultimate banners `y<=512` and stats plaque `y>=1404`) with `viewport_h=832.0`,
        //   yielding uniform 30 px top/bottom margins (clear even at max screen shake).
        let (viewport_width_px, viewport_height_px, screen_center_px) = match config.aspect {
            AspectRatio::Widescreen16x9 if has_top_banner => (
                width_px * 0.86,
                height_px * 0.72,
                [width_px * 0.5, height_px * 0.525],
            ),
            AspectRatio::Widescreen16x9 if chamfered => {
                (width_px * 0.86, height_px * 0.76, [width_px * 0.5, 560.0])
            }
            AspectRatio::Widescreen16x9 => (
                width_px * 0.88,
                height_px * 0.78,
                [width_px * 0.5, height_px * 0.5],
            ),
            AspectRatio::Vertical9x16 if chamfered => {
                (width_px * 0.86, 832.0, [width_px * 0.5, 958.0])
            }
            AspectRatio::Vertical9x16 => {
                (width_px * 0.86, height_px * 0.46, [width_px * 0.5, 916.0])
            }
        };

        let zoom_x = viewport_width_px / (arena_width_m.max(4.0) * PIXELS_PER_METER);
        let zoom_y = viewport_height_px / (arena_height_m.max(4.0) * PIXELS_PER_METER);
        let zoom = zoom_x.min(zoom_y).max(0.1);

        Self {
            width_px,
            height_px,
            screen_center_px,
            center_meters: [0.0, 0.0],
            zoom,
            shake_offset_px: [0.0, 0.0],
            aspect: config.aspect,
        }
    }

    /// Returns pixels per meter after applying camera zoom.
    #[must_use]
    pub fn effective_ppm(self) -> f32 {
        PIXELS_PER_METER * self.zoom
    }

    /// Applies deterministic camera shake offset for a given tick and intensity (`0.0..=1.0`).
    #[allow(clippy::cast_precision_loss)]
    pub fn set_shake(&mut self, tick: u64, intensity: f32) {
        let clamped = intensity.clamp(0.0, 1.0);
        if clamped <= 0.001 {
            self.shake_offset_px = [0.0, 0.0];
            return;
        }
        let phase = (tick as f32) * 1.93;
        let max_px = self.width_px.min(self.height_px) * 0.014 * clamped;
        self.shake_offset_px = [(phase * 1.7).sin() * max_px, (phase * 2.3).cos() * max_px];
    }

    /// Applies combined impact camera FX (shake, directional punch in screen px, and micro-zoom),
    /// locking regular shake during active hitstop so the arena and attacker stay rock-solid while
    /// clamping total vertical excursion against HUD clearance bands in both `9:16` and `16:9`.
    ///
    /// When `punch_px == [0.0, 0.0]`, `zoom_mult <= 1.0001`, and `!hitstop_active`, behaves
    /// identically to [`Self::set_shake`].
    #[allow(clippy::too_many_arguments)]
    pub fn apply_impact_camera(
        &mut self,
        tick: u64,
        shake_intensity: f32,
        punch_px: [f32; 2],
        zoom_mult: f32,
        hitstop_active: bool,
        arena: &ArenaConfig,
        has_top_banner: bool,
    ) {
        self.apply_impact_camera_with_clearance(
            tick,
            shake_intensity,
            punch_px,
            zoom_mult,
            hitstop_active,
            arena,
            has_top_banner,
            None,
        );
    }

    /// Same as [`Self::apply_impact_camera`] with an optional custom vertical [`HudClearance`] band.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_impact_camera_with_clearance(
        &mut self,
        tick: u64,
        shake_intensity: f32,
        punch_px: [f32; 2],
        zoom_mult: f32,
        hitstop_active: bool,
        arena: &ArenaConfig,
        has_top_banner: bool,
        clearance: Option<HudClearance>,
    ) {
        let z = if zoom_mult.is_finite() {
            zoom_mult.clamp(1.0, 1.03)
        } else {
            1.0
        };
        let px = if punch_px[0].is_finite() {
            punch_px[0]
        } else {
            0.0
        };
        let py = if punch_px[1].is_finite() {
            punch_px[1]
        } else {
            0.0
        };

        if hitstop_active {
            self.shake_offset_px = [0.0, 0.0];
        } else {
            self.set_shake(tick, shake_intensity);
        }

        let has_impact = (z - 1.0) > 1e-4 || px.abs() > 1e-4 || py.abs() > 1e-4;
        if !has_impact {
            return;
        }

        self.zoom *= z;
        let horiz_limit = self.width_px * 0.025;
        let combined_x = (self.shake_offset_px[0] + px).clamp(-horiz_limit, horiz_limit);
        let mut combined_y = self.shake_offset_px[1] + py;

        let (_, arena_h_m) = arena_world_span_meters(arena);
        let half_h_px = arena_h_m * 0.5 * self.effective_ppm();
        let (top_limit, bottom_limit) = if let Some(c) = clearance {
            (c.top_y + 4.0, c.bottom_y - 4.0)
        } else {
            match self.aspect {
                AspectRatio::Vertical9x16 if has_chamfered_square(arena) => (516.0, 1400.0),
                AspectRatio::Vertical9x16 => (450.0, 1400.0),
                AspectRatio::Widescreen16x9 if has_top_banner => (150.0, self.height_px - 48.0),
                AspectRatio::Widescreen16x9 => (118.0, self.height_px - 48.0),
            }
        };
        let min_dy = top_limit - (self.screen_center_px[1] - half_h_px);
        let max_dy = bottom_limit - (self.screen_center_px[1] + half_h_px);
        combined_y = if min_dy <= max_dy {
            combined_y.clamp(min_dy, max_dy)
        } else {
            f32::midpoint(min_dy, max_dy)
        };
        self.shake_offset_px = [combined_x, combined_y];
    }

    /// Converts a world-space position in meters (`+Y` up) to screen pixels (`+Y` down).
    #[must_use]
    pub fn world_to_screen_px(self, world_m: [f32; 2]) -> [f32; 2] {
        let ppm = self.effective_ppm();
        let dx = (world_m[0] - self.center_meters[0]) * ppm;
        let dy = (world_m[1] - self.center_meters[1]) * ppm;
        [
            self.screen_center_px[0] + dx + self.shake_offset_px[0],
            self.screen_center_px[1] - dy + self.shake_offset_px[1],
        ]
    }

    /// Converts a screen-space pixel position (`+Y` down) to WGPU clip-space NDC (`[-1, 1]`, `+Y` up).
    #[must_use]
    pub fn screen_px_to_ndc(self, px: [f32; 2]) -> [f32; 2] {
        let nx = (px[0] / self.width_px) * 2.0 - 1.0;
        let ny = 1.0 - (px[1] / self.height_px) * 2.0;
        [nx, ny]
    }

    /// Converts a world-space meter position directly to WGPU clip-space NDC.
    #[must_use]
    pub fn world_to_ndc(self, world_m: [f32; 2]) -> [f32; 2] {
        self.screen_px_to_ndc(self.world_to_screen_px(world_m))
    }

    /// Converts a world-space length in meters to screen pixels.
    #[must_use]
    pub fn meters_to_px(self, meters: f32) -> f32 {
        meters * self.effective_ppm()
    }
}

fn has_chamfered_square(arena: &ArenaConfig) -> bool {
    arena
        .nodes
        .iter()
        .any(|node| matches!(node.prefab, PrefabKind::ChamferedSquare { .. }))
}

fn arena_world_span_meters(arena: &ArenaConfig) -> (f32, f32) {
    let mut max_span_x = 0.0_f32;
    let mut max_span_y = 0.0_f32;
    for node in &arena.nodes {
        match node.prefab {
            PrefabKind::ColosseumRing {
                outer_radius,
                wall_thickness,
                segments,
            } => {
                let segs = f32::from(segments.max(8));
                let corner_r = outer_radius / (std::f32::consts::PI / segs).cos();
                let diameter = (corner_r + wall_thickness * 0.45) * 2.0;
                max_span_x = max_span_x.max(diameter);
                max_span_y = max_span_y.max(diameter);
            }
            PrefabKind::ChamferedSquare {
                half_extent,
                chamfer,
                wall_thickness,
            } => {
                let center = node.anchor_position.unwrap_or([0.0, 0.0]);
                let verts = chamfered_square_world_vertices(
                    center,
                    node.rotation_deg.to_radians(),
                    half_extent,
                    chamfer,
                );
                let pad = wall_thickness * 0.45 + 0.16;
                let hx = verts
                    .iter()
                    .map(|v| (v[0] - center[0]).abs())
                    .fold(0.0_f32, f32::max);
                let hy = verts
                    .iter()
                    .map(|v| (v[1] - center[1]).abs())
                    .fold(0.0_f32, f32::max);
                max_span_x = max_span_x.max((hx + pad) * 2.0);
                max_span_y = max_span_y.max((hy + pad) * 2.0);
            }
            PrefabKind::StoneSpawnPit { .. } | PrefabKind::RotatingIronCog { .. } => {}
        }
    }

    if max_span_x > 0.0 && max_span_y > 0.0 {
        (max_span_x, max_span_y)
    } else {
        (arena.width_meters.max(4.0), arena.height_meters.max(4.0))
    }
}
