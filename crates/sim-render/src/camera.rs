//! Coordinate-space conversion (`sim-core` meters -> screen pixels -> WGPU NDC) and framing.
//!
//! All Y-axis inversion (`+Y` up in Rapier2D meters -> `+Y` down in screen pixels) is isolated
//! inside this module, keeping `sim-core` 100% pixel-agnostic.

use sim_core::{ArenaConfig, PIXELS_PER_METER, PrefabKind};

use crate::{AspectRatio, RenderConfig};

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

    #[allow(clippy::cast_precision_loss)]
    fn fit_arena_inner(config: RenderConfig, arena: &ArenaConfig, has_top_banner: bool) -> Self {
        let (w, h) = config.dimensions();
        let width_px = w as f32;
        let height_px = h as f32;

        // Compute tight bounding span of the arena (preferring ColosseumRing outer diameter if present).
        let (arena_width_m, arena_height_m) = arena_world_span_meters(arena);

        // Reserve clean top/bottom HUD margins so bars and banners never cover the colosseum ring.
        // For 9:16 Shorts (`1080x1920`), center the circular arena at y=916 so it sits cleanly
        // between the top HUD cards (`y<=436`) and the stats pill (`y=1404..1476`), preserving
        // an unobstructed 22% bottom YouTube Shorts UI safe zone (`y>=1498`).
        let (viewport_width_px, viewport_height_px, screen_center_px) = match config.aspect {
            AspectRatio::Widescreen16x9 if has_top_banner => (
                width_px * 0.86,
                height_px * 0.72,
                [width_px * 0.5, height_px * 0.525],
            ),
            AspectRatio::Widescreen16x9 => (
                width_px * 0.88,
                height_px * 0.78,
                [width_px * 0.5, height_px * 0.5],
            ),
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

fn arena_world_span_meters(arena: &ArenaConfig) -> (f32, f32) {
    let mut max_ring_diameter = 0.0_f32;
    for node in &arena.nodes {
        if let PrefabKind::ColosseumRing {
            outer_radius,
            wall_thickness,
            segments,
        } = node.prefab
        {
            let segs = f32::from(segments.max(8));
            let corner_r = outer_radius / (std::f32::consts::PI / segs).cos();
            let diameter = (corner_r + wall_thickness * 0.45) * 2.0;
            max_ring_diameter = max_ring_diameter.max(diameter);
        }
    }

    if max_ring_diameter > 0.0 {
        (max_ring_diameter, max_ring_diameter)
    } else {
        (arena.width_meters.max(4.0), arena.height_meters.max(4.0))
    }
}
