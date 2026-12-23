//! Zero-`unsafe` 2D vector mesh builder for cel-shaded geometry, particles, and crisp HUD glyphs.

use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4, PI, TAU};

use sim_core::WeaponArchetype;

use crate::camera::Camera2D;
use crate::palette::{
    ARENA_BRONZE_GUARD, ARENA_IMPACT_DUST, ARENA_IMPACT_SPARK, ARENA_INK_OUTLINE, ARENA_IRON_BASE,
    ARENA_IRON_HIGHLIGHT, ARENA_LEATHER_GRIP, BADGE_ELIM_RED, GOLD_ACCENT, IMPACT_FLASH_IVORY,
    LinearColor, ON_SURFACE, PRIMARY, TEXT_CREAM_LIGHT, with_alpha,
};

/// Byte stride of a single vertex (`position: [f32; 2]` + `color: [f32; 4]`).
pub const VERTEX_STRIDE_BYTES: usize = 24;

/// Reusable indexed triangle mesh serialized directly to little-endian GPU byte buffers.
#[derive(Debug, Default)]
pub struct MeshBuilder {
    vertex_bytes: Vec<u8>,
    index_bytes: Vec<u8>,
    vertex_count: u32,
    index_count: u32,
}

impl MeshBuilder {
    /// Creates a new empty [`MeshBuilder`] with pre-allocated capacity.
    #[must_use]
    pub fn with_capacity(vertices: usize, indices: usize) -> Self {
        Self {
            vertex_bytes: Vec::with_capacity(vertices * VERTEX_STRIDE_BYTES),
            index_bytes: Vec::with_capacity(indices * 4),
            vertex_count: 0,
            index_count: 0,
        }
    }

    /// Clears all geometry while retaining allocated buffer capacity.
    pub fn clear(&mut self) {
        self.vertex_bytes.clear();
        self.index_bytes.clear();
        self.vertex_count = 0;
        self.index_count = 0;
    }

    /// Returns raw little-endian vertex bytes ready for `wgpu::Queue::write_buffer`.
    #[must_use]
    pub fn vertex_bytes(&self) -> &[u8] {
        &self.vertex_bytes
    }

    /// Returns raw little-endian `u32` index bytes ready for `wgpu::Queue::write_buffer`.
    #[must_use]
    pub fn index_bytes(&self) -> &[u8] {
        &self.index_bytes
    }

    /// Returns the total number of indices in the mesh.
    #[must_use]
    pub const fn index_count(&self) -> u32 {
        self.index_count
    }

    /// Appends a single NDC vertex and returns its index.
    pub fn push_ndc_vertex(&mut self, ndc: [f32; 2], color: LinearColor) -> u32 {
        let idx = self.vertex_count;
        self.vertex_bytes.extend_from_slice(&ndc[0].to_le_bytes());
        self.vertex_bytes.extend_from_slice(&ndc[1].to_le_bytes());
        self.vertex_bytes.extend_from_slice(&color[0].to_le_bytes());
        self.vertex_bytes.extend_from_slice(&color[1].to_le_bytes());
        self.vertex_bytes.extend_from_slice(&color[2].to_le_bytes());
        self.vertex_bytes.extend_from_slice(&color[3].to_le_bytes());
        self.vertex_count = self.vertex_count.saturating_add(1);
        idx
    }

    /// Appends a triangle defined by three vertex indices.
    pub fn push_triangle(&mut self, a: u32, b: u32, c: u32) {
        self.index_bytes.extend_from_slice(&a.to_le_bytes());
        self.index_bytes.extend_from_slice(&b.to_le_bytes());
        self.index_bytes.extend_from_slice(&c.to_le_bytes());
        self.index_count = self.index_count.saturating_add(3);
    }

    /// Draws an axis-aligned rectangle in screen pixel coordinates (`+Y` down).
    pub fn push_screen_rect(
        &mut self,
        cam: Camera2D,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        color: LinearColor,
    ) {
        if w <= 0.0 || h <= 0.0 {
            return;
        }
        let v0 = self.push_ndc_vertex(cam.screen_px_to_ndc([x, y]), color);
        let v1 = self.push_ndc_vertex(cam.screen_px_to_ndc([x + w, y]), color);
        let v2 = self.push_ndc_vertex(cam.screen_px_to_ndc([x + w, y + h]), color);
        let v3 = self.push_ndc_vertex(cam.screen_px_to_ndc([x, y + h]), color);
        self.push_triangle(v0, v1, v2);
        self.push_triangle(v0, v2, v3);
    }

    /// Draws a rotated rectangle in screen pixel coordinates (`+Y` down).
    #[allow(clippy::too_many_arguments)]
    pub fn push_screen_oriented_rect(
        &mut self,
        cam: Camera2D,
        center_px: [f32; 2],
        half_len_px: f32,
        half_thick_px: f32,
        angle_rad: f32,
        color: LinearColor,
    ) {
        if half_len_px <= 0.0 || half_thick_px <= 0.0 {
            return;
        }
        let (sin_a, cos_a) = angle_rad.sin_cos();
        let corners = [
            [-half_len_px, -half_thick_px],
            [half_len_px, -half_thick_px],
            [half_len_px, half_thick_px],
            [-half_len_px, half_thick_px],
        ];
        let mut idx = [0_u32; 4];
        for (slot, local) in idx.iter_mut().zip(corners) {
            let sx = center_px[0] + local[0] * cos_a - local[1] * sin_a;
            let sy = center_px[1] + local[0] * sin_a + local[1] * cos_a;
            *slot = self.push_ndc_vertex(cam.screen_px_to_ndc([sx, sy]), color);
        }
        self.push_triangle(idx[0], idx[1], idx[2]);
        self.push_triangle(idx[0], idx[2], idx[3]);
    }

    /// Draws a procedural 2D vector weapon icon badge inside `(x, y, size, size)` matching `archetype`.
    ///
    /// Every [`WeaponArchetype`] has a distinct silhouette, with `ChargeParry` also serving as a
    /// clean balanced default fallback for custom weapon names. When `mirror_x` is `true` the
    /// silhouette is reflected horizontally about the badge center, so mirror-faced HUD cards
    /// can point their blades inward at each other (`/` on the left, `\` on the right).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn push_weapon_icon_badge(
        &mut self,
        cam: Camera2D,
        x: f32,
        y: f32,
        size: f32,
        archetype: WeaponArchetype,
        accent: LinearColor,
        mirror_x: bool,
    ) {
        if size <= 4.0 {
            return;
        }
        let cx = x + size * 0.5;
        let cy = y + size * 0.5;
        // Diagonal bottom-left -> top-right angle in screen space (+Y down).
        let angle = -FRAC_PI_4;
        let (sin_a, cos_a) = angle.sin_cos();
        let to_screen = |lx: f32, ly: f32| -> [f32; 2] {
            let dx = (lx * cos_a - ly * sin_a) * size;
            [
                if mirror_x { cx - dx } else { cx + dx },
                cy + (lx * sin_a + ly * cos_a) * size,
            ]
        };
        // Horizontal screen reflection also mirrors each oriented rect's direction
        // (`θ → π - θ`); otherwise the blade/tsuba/handle components detach.
        let oriented_angle = |a: f32| if mirror_x { PI - a } else { a };

        match archetype {
            WeaponArchetype::RapidSlash => {
                // Slender curved katana silhouette + circular tsuba + wrapped handle.
                let outline = size * 0.045;
                // Handle (bottom-left)
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(-0.26, 0.01),
                    size * 0.14 + outline,
                    size * 0.045 + outline,
                    oriented_angle(angle),
                    ARENA_INK_OUTLINE,
                );
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(-0.26, 0.01),
                    size * 0.14,
                    size * 0.042,
                    oriented_angle(angle),
                    ARENA_IRON_BASE,
                );
                // Tsuba guard
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(-0.11, 0.0),
                    size * 0.032 + outline,
                    size * 0.105 + outline,
                    oriented_angle(angle),
                    ARENA_INK_OUTLINE,
                );
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(-0.11, 0.0),
                    size * 0.028,
                    size * 0.095,
                    oriented_angle(angle),
                    PRIMARY,
                );
                // Curved blade (two angled segments for subtle katana curve)
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(0.08, -0.01),
                    size * 0.19 + outline,
                    size * 0.042 + outline,
                    oriented_angle(angle - 0.05),
                    ARENA_INK_OUTLINE,
                );
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(0.27, -0.045),
                    size * 0.14 + outline,
                    size * 0.032 + outline,
                    oriented_angle(angle - 0.14),
                    ARENA_INK_OUTLINE,
                );
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(0.08, -0.01),
                    size * 0.19,
                    size * 0.038,
                    oriented_angle(angle - 0.05),
                    ON_SURFACE,
                );
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(0.27, -0.045),
                    size * 0.135,
                    size * 0.028,
                    oriented_angle(angle - 0.14),
                    ON_SURFACE,
                );
                // Spine accent along blade back
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(0.10, 0.015),
                    size * 0.18,
                    size * 0.016,
                    oriented_angle(angle - 0.06),
                    accent,
                );
            }
            WeaponArchetype::HeavyCrush => {
                // Broad greatsword silhouette + wide crossguard + heavy pommel.
                let outline = size * 0.045;
                // Pommel & grip
                self.push_screen_circle(
                    cam,
                    to_screen(-0.37, 0.0),
                    size * 0.065 + outline,
                    12,
                    ARENA_INK_OUTLINE,
                );
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(-0.26, 0.0),
                    size * 0.12 + outline,
                    size * 0.045 + outline,
                    oriented_angle(angle),
                    ARENA_INK_OUTLINE,
                );
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(-0.26, 0.0),
                    size * 0.12,
                    size * 0.04,
                    oriented_angle(angle),
                    ARENA_IRON_BASE,
                );
                self.push_screen_circle(cam, to_screen(-0.37, 0.0), size * 0.055, 12, accent);
                // Prominent crossguard
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(-0.12, 0.0),
                    size * 0.045 + outline,
                    size * 0.18 + outline,
                    oriented_angle(angle),
                    ARENA_INK_OUTLINE,
                );
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(-0.12, 0.0),
                    size * 0.04,
                    size * 0.165,
                    oriented_angle(angle),
                    accent,
                );
                // Broad blade body + tapered point
                let blade_pts = [
                    to_screen(-0.08, -0.095),
                    to_screen(0.24, -0.085),
                    to_screen(0.41, 0.0),
                    to_screen(0.24, 0.085),
                    to_screen(-0.08, 0.095),
                ];
                let outline_pts = [
                    to_screen(-0.10, -0.13),
                    to_screen(0.25, -0.12),
                    to_screen(0.45, 0.0),
                    to_screen(0.25, 0.12),
                    to_screen(-0.10, 0.13),
                ];
                self.push_screen_pentagon(cam, outline_pts, ARENA_INK_OUTLINE);
                self.push_screen_pentagon(cam, blade_pts, ARENA_IRON_HIGHLIGHT);
                // Center fuller ridge
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(0.11, 0.0),
                    size * 0.17,
                    size * 0.022,
                    oriented_angle(angle),
                    ON_SURFACE,
                );
            }
            WeaponArchetype::ChargeParry => {
                // Balanced gladius / colosseum blade (also clean default fallback).
                let outline = size * 0.045;
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(-0.27, 0.0),
                    size * 0.12 + outline,
                    size * 0.042 + outline,
                    oriented_angle(angle),
                    ARENA_INK_OUTLINE,
                );
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(-0.27, 0.0),
                    size * 0.12,
                    size * 0.038,
                    oriented_angle(angle),
                    ARENA_IRON_BASE,
                );
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(-0.13, 0.0),
                    size * 0.038 + outline,
                    size * 0.13 + outline,
                    oriented_angle(angle),
                    ARENA_INK_OUTLINE,
                );
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(-0.13, 0.0),
                    size * 0.034,
                    size * 0.12,
                    oriented_angle(angle),
                    PRIMARY,
                );
                let outline_pts = [
                    to_screen(-0.10, -0.105),
                    to_screen(0.22, -0.095),
                    to_screen(0.43, 0.0),
                    to_screen(0.22, 0.095),
                    to_screen(-0.10, 0.105),
                ];
                let blade_pts = [
                    to_screen(-0.08, -0.072),
                    to_screen(0.21, -0.064),
                    to_screen(0.39, 0.0),
                    to_screen(0.21, 0.064),
                    to_screen(-0.08, 0.072),
                ];
                self.push_screen_pentagon(cam, outline_pts, ARENA_INK_OUTLINE);
                self.push_screen_pentagon(cam, blade_pts, ARENA_IRON_HIGHLIGHT);
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(0.10, 0.0),
                    size * 0.16,
                    size * 0.02,
                    oriented_angle(angle),
                    accent,
                );
            }
            WeaponArchetype::BattleAxe => {
                // Double-bit executioner battle-axe on a diagonal shaft.
                let outline = size * 0.042;
                // Shaft
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(-0.04, 0.0),
                    size * 0.36 + outline,
                    size * 0.04 + outline,
                    oriented_angle(angle),
                    ARENA_INK_OUTLINE,
                );
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(-0.04, 0.0),
                    size * 0.36,
                    size * 0.036,
                    oriented_angle(angle),
                    ARENA_LEATHER_GRIP,
                );
                // Pommel
                self.push_screen_circle(
                    cam,
                    to_screen(-0.37, 0.0),
                    size * 0.06 + outline,
                    12,
                    ARENA_INK_OUTLINE,
                );
                self.push_screen_circle(
                    cam,
                    to_screen(-0.37, 0.0),
                    size * 0.055,
                    12,
                    ARENA_BRONZE_GUARD,
                );
                // Flared double-bit axe head (upper & lower blades)
                for side in [-1.0_f32, 1.0_f32] {
                    let out_quad = [
                        to_screen(0.05, side * 0.04),
                        to_screen(0.28, side * 0.04),
                        to_screen(0.36, side * 0.30),
                        to_screen(-0.02, side * 0.25),
                    ];
                    let blade_quad = [
                        to_screen(0.08, side * 0.06),
                        to_screen(0.25, side * 0.06),
                        to_screen(0.31, side * 0.25),
                        to_screen(0.02, side * 0.21),
                    ];
                    self.push_screen_quad(cam, out_quad, ARENA_INK_OUTLINE);
                    self.push_screen_quad(cam, blade_quad, ARENA_IRON_HIGHLIGHT);
                }
                // Central socket collar in accent
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(0.17, 0.0),
                    size * 0.095,
                    size * 0.085,
                    oriented_angle(angle),
                    accent,
                );
            }
            WeaponArchetype::Spear => {
                // Slender long-reach spear shaft + bronze collar + leaf spearhead.
                let outline = size * 0.04;
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(-0.10, 0.0),
                    size * 0.30 + outline,
                    size * 0.032 + outline,
                    oriented_angle(angle),
                    ARENA_INK_OUTLINE,
                );
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(-0.10, 0.0),
                    size * 0.30,
                    size * 0.028,
                    oriented_angle(angle),
                    ARENA_LEATHER_GRIP,
                );
                // Collar band
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(0.14, 0.0),
                    size * 0.04 + outline,
                    size * 0.08 + outline,
                    oriented_angle(angle),
                    ARENA_INK_OUTLINE,
                );
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(0.14, 0.0),
                    size * 0.036,
                    size * 0.072,
                    oriented_angle(angle),
                    PRIMARY,
                );
                // Elongated diamond/leaf spearhead
                let out_head = [
                    to_screen(0.15, 0.0),
                    to_screen(0.26, -0.13),
                    to_screen(0.46, 0.0),
                    to_screen(0.26, 0.13),
                ];
                let fill_head = [
                    to_screen(0.18, 0.0),
                    to_screen(0.26, -0.092),
                    to_screen(0.42, 0.0),
                    to_screen(0.26, 0.092),
                ];
                self.push_screen_quad(cam, out_head, ARENA_INK_OUTLINE);
                self.push_screen_quad(cam, fill_head, ON_SURFACE);
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(0.28, 0.0),
                    size * 0.09,
                    size * 0.018,
                    oriented_angle(angle),
                    accent,
                );
            }
            WeaponArchetype::Shield => {
                // Kite bastion shield with bronze boss & diagonal emblem.
                let out_kite = [
                    to_screen(-0.28, -0.22),
                    to_screen(0.20, -0.24),
                    to_screen(0.38, 0.0),
                    to_screen(0.20, 0.24),
                    to_screen(-0.28, 0.22),
                ];
                let body_kite = [
                    to_screen(-0.23, -0.175),
                    to_screen(0.17, -0.19),
                    to_screen(0.32, 0.0),
                    to_screen(0.17, 0.19),
                    to_screen(-0.23, 0.175),
                ];
                self.push_screen_pentagon(cam, out_kite, ARENA_INK_OUTLINE);
                self.push_screen_pentagon(cam, body_kite, ARENA_IRON_BASE);
                // Inner accent plate + bronze boss
                let inner_kite = [
                    to_screen(-0.16, -0.115),
                    to_screen(0.12, -0.125),
                    to_screen(0.23, 0.0),
                    to_screen(0.12, 0.125),
                    to_screen(-0.16, 0.115),
                ];
                self.push_screen_pentagon(cam, inner_kite, accent);
                self.push_screen_circle(
                    cam,
                    to_screen(0.02, 0.0),
                    size * 0.095,
                    14,
                    ARENA_INK_OUTLINE,
                );
                self.push_screen_circle(cam, to_screen(0.02, 0.0), size * 0.072, 14, PRIMARY);
            }
            WeaponArchetype::Bow => {
                // Curved recurve bow arch (riser -> mid-limb -> back tips) + taut bowstring +
                // fletched nocked arrow pointing up-right (or mirrored up-left).
                let limb_thick = size * 0.062;
                let outline = size * 0.044;
                let p_riser = to_screen(0.14, 0.0);
                let p_up_mid = to_screen(0.08, -0.19);
                let p_up_tip = to_screen(-0.11, -0.33);
                let p_lo_mid = to_screen(0.08, 0.19);
                let p_lo_tip = to_screen(-0.11, 0.33);
                let p_tail = to_screen(-0.28, 0.0);
                let p_shaft_end = to_screen(0.24, 0.0);

                // 1. Taut bowstring connecting the two recurved limb tips.
                self.push_screen_segment(cam, p_up_tip, p_lo_tip, size * 0.026, ON_SURFACE);

                // 2. Dark ink silhouette for curved upper/lower limbs + riser.
                for (a, b) in [
                    (p_riser, p_up_mid),
                    (p_up_mid, p_up_tip),
                    (p_riser, p_lo_mid),
                    (p_lo_mid, p_lo_tip),
                ] {
                    self.push_screen_segment(cam, a, b, limb_thick + outline, ARENA_INK_OUTLINE);
                }
                for pt in [p_up_mid, p_lo_mid, p_up_tip, p_lo_tip, p_riser] {
                    self.push_screen_circle(
                        cam,
                        pt,
                        f32::midpoint(limb_thick, outline),
                        10,
                        ARENA_INK_OUTLINE,
                    );
                }

                // 3. Forged bronze bow limbs + accent riser wrap.
                for (a, b) in [
                    (p_riser, p_up_mid),
                    (p_up_mid, p_up_tip),
                    (p_riser, p_lo_mid),
                    (p_lo_mid, p_lo_tip),
                ] {
                    self.push_screen_segment(cam, a, b, limb_thick, ARENA_BRONZE_GUARD);
                }
                for pt in [p_up_mid, p_lo_mid, p_up_tip, p_lo_tip] {
                    self.push_screen_circle(cam, pt, limb_thick * 0.5, 10, ARENA_BRONZE_GUARD);
                }
                self.push_screen_oriented_rect(
                    cam,
                    p_riser,
                    size * 0.045,
                    size * 0.075,
                    oriented_angle(angle),
                    accent,
                );

                // 4. Nocked arrow: fletching + shaft + sharp iron arrowhead.
                let fletch_out = [
                    to_screen(-0.34, -0.095),
                    to_screen(-0.17, -0.032),
                    to_screen(-0.17, 0.032),
                    to_screen(-0.34, 0.095),
                ];
                let fletch_fill = [
                    to_screen(-0.31, -0.068),
                    to_screen(-0.19, -0.022),
                    to_screen(-0.19, 0.022),
                    to_screen(-0.31, 0.068),
                ];
                self.push_screen_quad(cam, fletch_out, ARENA_INK_OUTLINE);
                self.push_screen_quad(cam, fletch_fill, accent);
                self.push_screen_segment(
                    cam,
                    p_tail,
                    p_shaft_end,
                    size * 0.044 + outline * 0.85,
                    ARENA_INK_OUTLINE,
                );
                self.push_screen_segment(
                    cam,
                    p_tail,
                    p_shaft_end,
                    size * 0.040,
                    ARENA_LEATHER_GRIP,
                );
                let head_out = [
                    to_screen(0.18, -0.125),
                    to_screen(0.42, 0.0),
                    to_screen(0.18, 0.125),
                    to_screen(0.24, 0.0),
                ];
                let head_fill = [
                    to_screen(0.22, -0.088),
                    to_screen(0.38, 0.0),
                    to_screen(0.22, 0.088),
                    to_screen(0.26, 0.0),
                ];
                self.push_screen_quad(cam, head_out, ARENA_INK_OUTLINE);
                self.push_screen_quad(cam, head_fill, ON_SURFACE);
            }
            WeaponArchetype::Wand => {
                // Carved bronze wand shaft + fluted collar + faceted crystal finial.
                let outline = size * 0.04;
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(-0.12, 0.0),
                    size * 0.25 + outline,
                    size * 0.038 + outline,
                    oriented_angle(angle),
                    ARENA_INK_OUTLINE,
                );
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(-0.12, 0.0),
                    size * 0.25,
                    size * 0.032,
                    oriented_angle(angle),
                    ARENA_LEATHER_GRIP,
                );
                // Fluted bronze collar
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(0.11, 0.0),
                    size * 0.042 + outline,
                    size * 0.092 + outline,
                    oriented_angle(angle),
                    ARENA_INK_OUTLINE,
                );
                self.push_screen_oriented_rect(
                    cam,
                    to_screen(0.11, 0.0),
                    size * 0.038,
                    size * 0.082,
                    oriented_angle(angle),
                    PRIMARY,
                );
                // Faceted diamond crystal orb
                let out_gem = [
                    to_screen(0.13, 0.0),
                    to_screen(0.27, -0.155),
                    to_screen(0.44, 0.0),
                    to_screen(0.27, 0.155),
                ];
                let fill_gem = [
                    to_screen(0.17, 0.0),
                    to_screen(0.27, -0.115),
                    to_screen(0.39, 0.0),
                    to_screen(0.27, 0.115),
                ];
                let core_gem = [
                    to_screen(0.22, 0.0),
                    to_screen(0.27, -0.055),
                    to_screen(0.33, 0.0),
                    to_screen(0.27, 0.055),
                ];
                self.push_screen_quad(cam, out_gem, ARENA_INK_OUTLINE);
                self.push_screen_quad(cam, fill_gem, accent);
                self.push_screen_quad(cam, core_gem, ARENA_IMPACT_DUST);
            }
        }
    }

    /// Draws a filled convex quadrilateral in screen pixel coordinates (`+Y` down).
    pub fn push_screen_quad(&mut self, cam: Camera2D, pts: [[f32; 2]; 4], color: LinearColor) {
        let mut idx = [0_u32; 4];
        for (slot, pt) in idx.iter_mut().zip(pts) {
            *slot = self.push_ndc_vertex(cam.screen_px_to_ndc(pt), color);
        }
        self.push_triangle(idx[0], idx[1], idx[2]);
        self.push_triangle(idx[0], idx[2], idx[3]);
    }

    /// Draws a screen-space quad with independent per-vertex colors (for gradients & sunbursts).
    pub fn push_screen_quad_gradient(
        &mut self,
        cam: Camera2D,
        pts_px: [[f32; 2]; 4],
        colors: [LinearColor; 4],
    ) {
        let mut idx = [0_u32; 4];
        for (slot, (pt, col)) in idx.iter_mut().zip(pts_px.into_iter().zip(colors)) {
            *slot = self.push_ndc_vertex(cam.screen_px_to_ndc(pt), col);
        }
        self.push_triangle(idx[0], idx[1], idx[2]);
        self.push_triangle(idx[0], idx[2], idx[3]);
    }

    /// Draws an axis-aligned screen-space rectangle with a smooth vertical gradient (`top -> bottom`).
    #[allow(clippy::too_many_arguments)]
    pub fn push_screen_rect_vgrad(
        &mut self,
        cam: Camera2D,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        top_color: LinearColor,
        bottom_color: LinearColor,
    ) {
        if w <= 0.0 || h <= 0.0 {
            return;
        }
        self.push_screen_quad_gradient(
            cam,
            [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
            [top_color, top_color, bottom_color, bottom_color],
        );
    }

    /// Draws an axis-aligned screen-space rectangle with a smooth horizontal gradient (`left -> right`).
    #[allow(clippy::too_many_arguments)]
    pub fn push_screen_rect_hgrad(
        &mut self,
        cam: Camera2D,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        left_color: LinearColor,
        right_color: LinearColor,
    ) {
        if w <= 0.0 || h <= 0.0 {
            return;
        }
        self.push_screen_quad_gradient(
            cam,
            [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
            [left_color, right_color, right_color, left_color],
        );
    }

    /// Draws a filled regular N-gon in screen pixel coordinates (`+Y` down).
    pub fn push_screen_polygon(
        &mut self,
        cam: Camera2D,
        center_px: [f32; 2],
        circumradius_px: f32,
        segments: u16,
        start_angle_rad: f32,
        color: LinearColor,
    ) {
        let segs = segments.max(3);
        if circumradius_px <= 0.0 {
            return;
        }
        let center = self.push_ndc_vertex(cam.screen_px_to_ndc(center_px), color);
        let first = self.vertex_count;
        for i in 0..segs {
            let angle = start_angle_rad + (f32::from(i) / f32::from(segs)) * TAU;
            let (sin_a, cos_a) = angle.sin_cos();
            let pt = [
                center_px[0] + cos_a * circumradius_px,
                center_px[1] + sin_a * circumradius_px,
            ];
            self.push_ndc_vertex(cam.screen_px_to_ndc(pt), color);
        }
        for i in 0..u32::from(segs) {
            let next = (i + 1) % u32::from(segs);
            self.push_triangle(center, first + i, first + next);
        }
    }

    /// Draws a thick regular N-gon ring/annulus in screen pixel coordinates (`+Y` down).
    #[allow(clippy::too_many_arguments)]
    pub fn push_screen_polygon_ring(
        &mut self,
        cam: Camera2D,
        center_px: [f32; 2],
        inner_circumradius_px: f32,
        outer_circumradius_px: f32,
        segments: u16,
        start_angle_rad: f32,
        color: LinearColor,
    ) {
        let segs = segments.max(3);
        if outer_circumradius_px <= inner_circumradius_px || outer_circumradius_px <= 0.0 {
            return;
        }
        let inner_r = inner_circumradius_px.max(0.0);
        let first = self.vertex_count;
        for i in 0..segs {
            let angle = start_angle_rad + (f32::from(i) / f32::from(segs)) * TAU;
            let (sin_a, cos_a) = angle.sin_cos();
            let inner = [
                center_px[0] + cos_a * inner_r,
                center_px[1] + sin_a * inner_r,
            ];
            let outer = [
                center_px[0] + cos_a * outer_circumradius_px,
                center_px[1] + sin_a * outer_circumradius_px,
            ];
            self.push_ndc_vertex(cam.screen_px_to_ndc(inner), color);
            self.push_ndc_vertex(cam.screen_px_to_ndc(outer), color);
        }
        for i in 0..u32::from(segs) {
            let next = (i + 1) % u32::from(segs);
            let i0 = first + i * 2;
            let o0 = i0 + 1;
            let i1 = first + next * 2;
            let o1 = i1 + 1;
            self.push_triangle(i0, o0, o1);
            self.push_triangle(i0, o1, i1);
        }
    }

    /// Draws a smooth radial gradient disc in screen pixel coordinates (`+Y` down).
    pub fn push_screen_radial_gradient(
        &mut self,
        cam: Camera2D,
        center_px: [f32; 2],
        radius_px: f32,
        segments: u16,
        inner_color: LinearColor,
        outer_color: LinearColor,
    ) {
        let segs = segments.max(8);
        if radius_px <= 0.0 {
            return;
        }
        let center = self.push_ndc_vertex(cam.screen_px_to_ndc(center_px), inner_color);
        let first = self.vertex_count;
        for i in 0..segs {
            let angle = (f32::from(i) / f32::from(segs)) * TAU;
            let (sin_a, cos_a) = angle.sin_cos();
            let pt = [
                center_px[0] + cos_a * radius_px,
                center_px[1] + sin_a * radius_px,
            ];
            self.push_ndc_vertex(cam.screen_px_to_ndc(pt), outer_color);
        }
        for i in 0..u32::from(segs) {
            let next = (i + 1) % u32::from(segs);
            self.push_triangle(center, first + i, first + next);
        }
    }

    /// Draws a straight line segment with explicit pixel thickness in screen space (`+Y` down).
    pub fn push_screen_segment(
        &mut self,
        cam: Camera2D,
        a_px: [f32; 2],
        b_px: [f32; 2],
        thickness_px: f32,
        color: LinearColor,
    ) {
        let dx = b_px[0] - a_px[0];
        let dy = b_px[1] - a_px[1];
        let len = dx.hypot(dy);
        if len <= 1e-4 || thickness_px <= 0.0 {
            return;
        }
        let mid = [
            f32::midpoint(a_px[0], b_px[0]),
            f32::midpoint(a_px[1], b_px[1]),
        ];
        let angle = dy.atan2(dx);
        self.push_screen_oriented_rect(cam, mid, len * 0.5, thickness_px * 0.5, angle, color);
    }

    /// Draws a circular ring (annulus) in screen pixel coordinates (`+Y` down).
    #[allow(clippy::too_many_arguments)]
    pub fn push_screen_ring(
        &mut self,
        cam: Camera2D,
        center_px: [f32; 2],
        inner_radius_px: f32,
        outer_radius_px: f32,
        segments: u16,
        color: LinearColor,
    ) {
        let segs = segments.max(8);
        if outer_radius_px <= inner_radius_px || outer_radius_px <= 0.0 {
            return;
        }
        let inner_r = inner_radius_px.max(0.0);
        let base = self.vertex_count;
        for i in 0..segs {
            let angle = (f32::from(i) / f32::from(segs)) * TAU;
            let (s, c) = angle.sin_cos();
            let inner = [center_px[0] + c * inner_r, center_px[1] + s * inner_r];
            let outer = [
                center_px[0] + c * outer_radius_px,
                center_px[1] + s * outer_radius_px,
            ];
            self.push_ndc_vertex(cam.screen_px_to_ndc(inner), color);
            self.push_ndc_vertex(cam.screen_px_to_ndc(outer), color);
        }
        for i in 0..u32::from(segs) {
            let next = (i + 1) % u32::from(segs);
            let i0 = base + i * 2;
            let o0 = i0 + 1;
            let i1 = base + next * 2;
            let o1 = i1 + 1;
            self.push_triangle(i0, o0, o1);
            self.push_triangle(i0, o1, i1);
        }
    }

    fn push_screen_pentagon(&mut self, cam: Camera2D, pts: [[f32; 2]; 5], color: LinearColor) {
        let mut idx = [0_u32; 5];
        for (slot, pt) in idx.iter_mut().zip(pts) {
            *slot = self.push_ndc_vertex(cam.screen_px_to_ndc(pt), color);
        }
        self.push_triangle(idx[0], idx[1], idx[3]);
        self.push_triangle(idx[0], idx[3], idx[4]);
        self.push_triangle(idx[1], idx[2], idx[3]);
    }

    /// Draws a filled circle in screen pixel coordinates.
    pub fn push_screen_circle(
        &mut self,
        cam: Camera2D,
        center_px: [f32; 2],
        radius_px: f32,
        segments: u16,
        color: LinearColor,
    ) {
        let segs = segments.max(6);
        if radius_px <= 0.0 {
            return;
        }
        let center = self.push_ndc_vertex(cam.screen_px_to_ndc(center_px), color);
        let first = self.vertex_count;
        for i in 0..segs {
            let angle = (f32::from(i) / f32::from(segs)) * TAU;
            let px = [
                center_px[0] + angle.cos() * radius_px,
                center_px[1] + angle.sin() * radius_px,
            ];
            self.push_ndc_vertex(cam.screen_px_to_ndc(px), color);
        }
        for i in 0..u32::from(segs) {
            let next = (i + 1) % u32::from(segs);
            self.push_triangle(center, first + i, first + next);
        }
    }

    /// Draws a filled circle in world meters (`+Y` up).
    pub fn push_world_circle(
        &mut self,
        cam: Camera2D,
        center_m: [f32; 2],
        radius_m: f32,
        segments: u16,
        color: LinearColor,
    ) {
        let center_px = cam.world_to_screen_px(center_m);
        let radius_px = cam.meters_to_px(radius_m);
        self.push_screen_circle(cam, center_px, radius_px, segments, color);
    }

    /// Draws a seam-free filled horizontal capsule (pill) in screen pixels using a single triangle
    /// fan so semi-transparent colors blend with uniform alpha across the entire surface.
    pub fn push_screen_pill(
        &mut self,
        cam: Camera2D,
        center_px: [f32; 2],
        width_px: f32,
        height_px: f32,
        color: LinearColor,
    ) {
        if width_px <= 0.0 || height_px <= 0.0 {
            return;
        }
        let radius = (height_px * 0.5).min(width_px * 0.5);
        let half_flat = (width_px * 0.5 - radius).max(0.0);
        let arc_segs: u16 = 10;
        let center_idx = self.push_ndc_vertex(cam.screen_px_to_ndc(center_px), color);
        let first_idx = self.vertex_count;
        for side in 0..2_u16 {
            let (cap_cx, start_angle) = if side == 0 {
                (center_px[0] + half_flat, -FRAC_PI_2)
            } else {
                (center_px[0] - half_flat, FRAC_PI_2)
            };
            for step in 0..=arc_segs {
                let angle = start_angle + (f32::from(step) / f32::from(arc_segs)) * PI;
                let pt = [
                    cap_cx + angle.cos() * radius,
                    center_px[1] + angle.sin() * radius,
                ];
                self.push_ndc_vertex(cam.screen_px_to_ndc(pt), color);
            }
        }
        let total = u32::from(arc_segs + 1) * 2;
        for i in 0..total {
            let next = (i + 1) % total;
            self.push_triangle(center_idx, first_idx + i, first_idx + next);
        }
    }

    /// Draws a hollow horizontal capsule (pill) outline ring strictly outside `(width_px, height_px)`
    /// so translucent interiors rendered by [`Self::push_screen_pill`] are never double-darkened.
    pub fn push_screen_pill_outline(
        &mut self,
        cam: Camera2D,
        center_px: [f32; 2],
        width_px: f32,
        height_px: f32,
        thickness_px: f32,
        color: LinearColor,
    ) {
        if width_px <= 0.0 || height_px <= 0.0 || thickness_px <= 0.0 {
            return;
        }
        let r_in = (height_px * 0.5).min(width_px * 0.5);
        let r_out = r_in + thickness_px;
        let half_flat = (width_px * 0.5 - r_in).max(0.0);
        let arc_segs: u16 = 10;
        let first_idx = self.vertex_count;
        for side in 0..2_u16 {
            let (cap_cx, start_angle) = if side == 0 {
                (center_px[0] + half_flat, -FRAC_PI_2)
            } else {
                (center_px[0] - half_flat, FRAC_PI_2)
            };
            for step in 0..=arc_segs {
                let angle = start_angle + (f32::from(step) / f32::from(arc_segs)) * PI;
                let (sin_a, cos_a) = angle.sin_cos();
                let inner = [cap_cx + cos_a * r_in, center_px[1] + sin_a * r_in];
                let outer = [cap_cx + cos_a * r_out, center_px[1] + sin_a * r_out];
                self.push_ndc_vertex(cam.screen_px_to_ndc(inner), color);
                self.push_ndc_vertex(cam.screen_px_to_ndc(outer), color);
            }
        }
        let total = u32::from(arc_segs + 1) * 2;
        for i in 0..total {
            let next = (i + 1) % total;
            let i0 = first_idx + i * 2;
            let i1 = i0 + 1;
            let n0 = first_idx + next * 2;
            let n1 = n0 + 1;
            self.push_triangle(i0, i1, n0);
            self.push_triangle(i1, n1, n0);
        }
    }

    /// Draws a smooth, non-overlapping tapered ribbon in world meters fading from alpha `0.0` at
    /// `points[0]` (oldest tail) to `head_color[3]` at the newest sample.
    #[allow(clippy::cast_precision_loss)]
    pub fn push_world_tapered_trail(
        &mut self,
        cam: Camera2D,
        points: &[[f32; 2]],
        tail_radius_m: f32,
        head_radius_m: f32,
        head_color: LinearColor,
    ) {
        if points.len() < 2 || head_color[3] <= 0.0 || head_radius_m <= 0.0 {
            return;
        }
        let mut clean: Vec<[f32; 2]> = Vec::with_capacity(points.len());
        let mut cum_lens: Vec<f32> = Vec::with_capacity(points.len());
        let mut path_len = 0.0_f32;
        for &pt in points {
            if let Some(&prev) = clean.last() {
                let seg = (pt[0] - prev[0]).hypot(pt[1] - prev[1]);
                if seg < 1e-3 {
                    continue;
                }
                path_len += seg;
            }
            clean.push(pt);
            cum_lens.push(path_len);
        }
        if clean.len() < 2 || path_len < 0.04 {
            return;
        }

        let unit = |a: [f32; 2], b: [f32; 2]| -> [f32; 2] {
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let len = dx.hypot(dy);
            if len > 1e-5 {
                [dx / len, dy / len]
            } else {
                [1.0, 0.0]
            }
        };

        // Ramp alpha across the exposed portion behind the orb rim (`head_radius_m`) so the fade
        // reaches full `head_color[3]` right where the trail emerges from behind the opaque orb.
        let exposed_len = (path_len - head_radius_m).max(path_len * 0.35).max(1e-4);
        let first_idx = self.vertex_count;
        let last = clean.len() - 1;
        for (i, &pt) in clean.iter().enumerate() {
            let tangent = match (i > 0, i < last) {
                (false, true) => unit(pt, clean.get(i + 1).copied().unwrap_or(pt)),
                (true, false) => unit(clean.get(i - 1).copied().unwrap_or(pt), pt),
                (true, true) => {
                    let prev_dir = unit(clean.get(i - 1).copied().unwrap_or(pt), pt);
                    let next_dir = unit(pt, clean.get(i + 1).copied().unwrap_or(pt));
                    let sum = [prev_dir[0] + next_dir[0], prev_dir[1] + next_dir[1]];
                    let sum_len = sum[0].hypot(sum[1]);
                    if sum_len > 1e-3 {
                        [sum[0] / sum_len, sum[1] / sum_len]
                    } else {
                        next_dir
                    }
                }
                (false, false) => [1.0, 0.0],
            };
            let normal = [-tangent[1], tangent[0]];
            let dist = cum_lens.get(i).copied().unwrap_or(0.0);
            let frac = (dist / path_len).clamp(0.0, 1.0);
            let alpha_t = (dist / exposed_len).clamp(0.0, 1.0);
            let radius = (head_radius_m - tail_radius_m).mul_add(frac, tail_radius_m);
            let col = [
                head_color[0],
                head_color[1],
                head_color[2],
                head_color[3] * alpha_t,
            ];
            let left = [pt[0] + normal[0] * radius, pt[1] + normal[1] * radius];
            let right = [pt[0] - normal[0] * radius, pt[1] - normal[1] * radius];
            self.push_ndc_vertex(cam.world_to_ndc(left), col);
            self.push_ndc_vertex(cam.world_to_ndc(right), col);
        }

        let seg_count = u32::try_from(last).unwrap_or(0);
        for i in 0..seg_count {
            let a = first_idx + i * 2;
            let b = a + 1;
            let c = a + 2;
            let d = a + 3;
            self.push_triangle(a, b, c);
            self.push_triangle(b, d, c);
        }
    }

    /// Draws a filled regular N-gon in world meters (`+Y` up) with vertices starting at `start_angle_rad`.
    pub fn push_world_polygon(
        &mut self,
        cam: Camera2D,
        center_m: [f32; 2],
        circumradius_m: f32,
        segments: u16,
        start_angle_rad: f32,
        color: LinearColor,
    ) {
        let segs = segments.max(3);
        if circumradius_m <= 0.0 {
            return;
        }
        let center = self.push_ndc_vertex(cam.world_to_ndc(center_m), color);
        let first = self.vertex_count;
        for i in 0..segs {
            let angle = start_angle_rad + (f32::from(i) / f32::from(segs)) * TAU;
            let (sin_a, cos_a) = angle.sin_cos();
            let pt = [
                center_m[0] + cos_a * circumradius_m,
                center_m[1] + sin_a * circumradius_m,
            ];
            self.push_ndc_vertex(cam.world_to_ndc(pt), color);
        }
        for i in 0..u32::from(segs) {
            let next = (i + 1) % u32::from(segs);
            self.push_triangle(center, first + i, first + next);
        }
    }

    /// Draws a filled convex polygon in world meters (`+Y` up) as a triangle fan from `center_m`.
    pub fn push_world_convex_polygon(
        &mut self,
        cam: Camera2D,
        center_m: [f32; 2],
        verts_m: &[[f32; 2]],
        color: LinearColor,
    ) {
        if verts_m.len() < 3 {
            return;
        }
        let Ok(count) = u32::try_from(verts_m.len()) else {
            return;
        };
        let center = self.push_ndc_vertex(cam.world_to_ndc(center_m), color);
        let first = self.vertex_count;
        for &pt in verts_m {
            self.push_ndc_vertex(cam.world_to_ndc(pt), color);
        }
        for i in 0..count {
            let next = (i + 1) % count;
            self.push_triangle(center, first + i, first + next);
        }
    }

    /// Draws a closed world-space polygon ring/strip connecting matching `inner_m` and `outer_m` loops.
    pub fn push_world_polygon_strip(
        &mut self,
        cam: Camera2D,
        inner_m: &[[f32; 2]],
        outer_m: &[[f32; 2]],
        color: LinearColor,
    ) {
        let len = inner_m.len().min(outer_m.len());
        if len < 3 {
            return;
        }
        let Ok(count) = u32::try_from(len) else {
            return;
        };
        let first = self.vertex_count;
        for (&inner, &outer) in inner_m.iter().zip(outer_m.iter()).take(len) {
            self.push_ndc_vertex(cam.world_to_ndc(inner), color);
            self.push_ndc_vertex(cam.world_to_ndc(outer), color);
        }
        for i in 0..count {
            let next = (i + 1) % count;
            let i0 = first + i * 2;
            let o0 = i0 + 1;
            let i1 = first + next * 2;
            let o1 = i1 + 1;
            self.push_triangle(i0, o0, o1);
            self.push_triangle(i0, o1, i1);
        }
    }

    /// Draws a thick regular N-gon ring/annulus in world meters with vertices starting at `start_angle_rad`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_world_polygon_ring(
        &mut self,
        cam: Camera2D,
        center_m: [f32; 2],
        inner_circumradius_m: f32,
        outer_circumradius_m: f32,
        segments: u16,
        start_angle_rad: f32,
        color: LinearColor,
    ) {
        let segs = segments.max(3);
        if outer_circumradius_m <= inner_circumradius_m || outer_circumradius_m <= 0.0 {
            return;
        }
        let first = self.vertex_count;
        for i in 0..segs {
            let angle = start_angle_rad + (f32::from(i) / f32::from(segs)) * TAU;
            let (sin_a, cos_a) = angle.sin_cos();
            let inner = [
                center_m[0] + cos_a * inner_circumradius_m,
                center_m[1] + sin_a * inner_circumradius_m,
            ];
            let outer = [
                center_m[0] + cos_a * outer_circumradius_m,
                center_m[1] + sin_a * outer_circumradius_m,
            ];
            self.push_ndc_vertex(cam.world_to_ndc(inner), color);
            self.push_ndc_vertex(cam.world_to_ndc(outer), color);
        }
        for i in 0..u32::from(segs) {
            let next = (i + 1) % u32::from(segs);
            let i0 = first + i * 2;
            let o0 = i0 + 1;
            let i1 = first + next * 2;
            let o1 = i1 + 1;
            self.push_triangle(i0, o0, o1);
            self.push_triangle(i0, o1, i1);
        }
    }

    /// Draws a thick ring/annulus in world meters (`inner_r..outer_r`).
    pub fn push_world_ring(
        &mut self,
        cam: Camera2D,
        center_m: [f32; 2],
        inner_r_m: f32,
        outer_r_m: f32,
        segments: u16,
        color: LinearColor,
    ) {
        let segs = segments.max(8);
        if outer_r_m <= inner_r_m || outer_r_m <= 0.0 {
            return;
        }
        let first = self.vertex_count;
        for i in 0..segs {
            let angle = (f32::from(i) / f32::from(segs)) * TAU;
            let (sin_a, cos_a) = angle.sin_cos();
            let inner = [
                center_m[0] + cos_a * inner_r_m,
                center_m[1] + sin_a * inner_r_m,
            ];
            let outer = [
                center_m[0] + cos_a * outer_r_m,
                center_m[1] + sin_a * outer_r_m,
            ];
            self.push_ndc_vertex(cam.world_to_ndc(inner), color);
            self.push_ndc_vertex(cam.world_to_ndc(outer), color);
        }
        for i in 0..u32::from(segs) {
            let next = (i + 1) % u32::from(segs);
            let i0 = first + i * 2;
            let o0 = i0 + 1;
            let i1 = first + next * 2;
            let o1 = i1 + 1;
            self.push_triangle(i0, o0, o1);
            self.push_triangle(i0, o1, i1);
        }
    }

    /// Draws an open circular arc ring slice in world meters between `start_angle` and `end_angle`
    /// radians (used for crisp top-left cel-shaded specular highlights on fighter orb rings).
    #[allow(clippy::too_many_arguments)]
    pub fn push_world_arc_ring(
        &mut self,
        cam: Camera2D,
        center_m: [f32; 2],
        inner_r_m: f32,
        outer_r_m: f32,
        start_angle: f32,
        end_angle: f32,
        segments: u16,
        color: LinearColor,
    ) {
        let segs = segments.max(2);
        let span = end_angle - start_angle;
        if outer_r_m <= inner_r_m || outer_r_m <= 0.0 || span.abs() <= 1e-4 {
            return;
        }
        let first = self.vertex_count;
        for i in 0..=segs {
            let t = f32::from(i) / f32::from(segs);
            let angle = start_angle + span * t;
            let (sin_a, cos_a) = angle.sin_cos();
            let inner = [
                center_m[0] + cos_a * inner_r_m,
                center_m[1] + sin_a * inner_r_m,
            ];
            let outer = [
                center_m[0] + cos_a * outer_r_m,
                center_m[1] + sin_a * outer_r_m,
            ];
            self.push_ndc_vertex(cam.world_to_ndc(inner), color);
            self.push_ndc_vertex(cam.world_to_ndc(outer), color);
        }
        for i in 0..u32::from(segs) {
            let i0 = first + i * 2;
            let o0 = i0 + 1;
            let i1 = i0 + 2;
            let o1 = i0 + 3;
            self.push_triangle(i0, o0, o1);
            self.push_triangle(i0, o1, i1);
        }
    }

    /// Draws a rotated rectangle in world meters centered at `center_m`.
    pub fn push_world_oriented_rect(
        &mut self,
        cam: Camera2D,
        center_m: [f32; 2],
        half_len_m: f32,
        half_thick_m: f32,
        angle_rad: f32,
        color: LinearColor,
    ) {
        let (sin_a, cos_a) = angle_rad.sin_cos();
        let corners = [
            [-half_len_m, -half_thick_m],
            [half_len_m, -half_thick_m],
            [half_len_m, half_thick_m],
            [-half_len_m, half_thick_m],
        ];
        let mut idx = [0_u32; 4];
        for (slot, local) in idx.iter_mut().zip(corners) {
            let wx = center_m[0] + local[0] * cos_a - local[1] * sin_a;
            let wy = center_m[1] + local[0] * sin_a + local[1] * cos_a;
            *slot = self.push_ndc_vertex(cam.world_to_ndc([wx, wy]), color);
        }
        self.push_triangle(idx[0], idx[1], idx[2]);
        self.push_triangle(idx[0], idx[2], idx[3]);
    }

    /// Draws a tapered anime/film sword blade in world meters anchored at `origin_m` along `angle_rad`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_world_blade(
        &mut self,
        cam: Camera2D,
        origin_m: [f32; 2],
        start_offset_m: f32,
        length_m: f32,
        half_thick_m: f32,
        angle_rad: f32,
        color: LinearColor,
    ) {
        let (sin_a, cos_a) = angle_rad.sin_cos();
        let x0 = start_offset_m;
        let x_mid = start_offset_m + length_m * 0.78;
        let x_tip = start_offset_m + length_m;

        let local_pts = [
            [x0, -half_thick_m],
            [x_mid, -half_thick_m * 0.92],
            [x_tip, 0.0],
            [x_mid, half_thick_m * 0.92],
            [x0, half_thick_m],
        ];
        let mut idx = [0_u32; 5];
        for (slot, local) in idx.iter_mut().zip(local_pts) {
            let wx = origin_m[0] + local[0] * cos_a - local[1] * sin_a;
            let wy = origin_m[1] + local[0] * sin_a + local[1] * cos_a;
            *slot = self.push_ndc_vertex(cam.world_to_ndc([wx, wy]), color);
        }
        self.push_triangle(idx[0], idx[1], idx[3]);
        self.push_triangle(idx[0], idx[3], idx[4]);
        self.push_triangle(idx[1], idx[2], idx[3]);
    }

    /// Draws a world-space quad with independent per-vertex colors (used for smooth slash trails).
    pub fn push_world_quad_gradient(
        &mut self,
        cam: Camera2D,
        pts_m: [[f32; 2]; 4],
        colors: [LinearColor; 4],
    ) {
        let mut idx = [0_u32; 4];
        for (slot, (pt, col)) in idx.iter_mut().zip(pts_m.into_iter().zip(colors)) {
            *slot = self.push_ndc_vertex(cam.world_to_ndc(pt), col);
        }
        self.push_triangle(idx[0], idx[1], idx[2]);
        self.push_triangle(idx[0], idx[2], idx[3]);
    }

    /// Draws a long, slender single-edge curved Demon Katana with a snug kashira pommel, compact
    /// wrapped tsuka grip, sleek forged-gold tsuba tucked tightly against the orb's outer ink rim
    /// (`start_offset_m + 0.09`), bright `hamon` cutting-edge gleam, and sharp `kissaki` tip.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn push_world_katana_blade(
        &mut self,
        cam: Camera2D,
        origin_m: [f32; 2],
        start_offset_m: f32,
        length_m: f32,
        half_thick_m: f32,
        angle_rad: f32,
        accent: LinearColor,
    ) {
        let (sin_a, cos_a) = angle_rad.sin_cos();
        let to_world = |lx: f32, ly: f32| -> [f32; 2] {
            [
                origin_m[0] + lx * cos_a - ly * sin_a,
                origin_m[1] + lx * sin_a + ly * cos_a,
            ]
        };
        let w_scale = (half_thick_m / 0.08).clamp(0.65, 2.0);
        let outline = 0.044_f32 * (1.0 + (w_scale - 1.0) * 0.45);
        let slim_ht = (half_thick_m * 0.56).clamp(0.028, 0.088);

        // Tuck hilt & tsuba tightly against the outer ink rim (`body_r + 0.09`) so the steel blade
        // dominates the silhouette instead of reading like a thick-hilted dagger.
        let x_rim = start_offset_m + 0.09;
        let x_tip = start_offset_m + length_m;
        let grip_len = (length_m * 0.088).clamp(0.125, 0.28);
        let x_kashira = x_rim + 0.014;
        let x_tsuba = (x_kashira + grip_len).min(x_tip - 0.35);
        let grip_cx = f32::midpoint(x_kashira, x_tsuba);
        let grip_half_len = ((x_tsuba - x_kashira) * 0.5).max(0.05);
        let grip_ht = (slim_ht * 1.16).max(0.040 * w_scale);
        let tsuba_half_len = 0.030_f32 * w_scale;
        let tsuba_half_span = (slim_ht * 3.65).clamp(0.115, 0.34);

        let x_blade_start = x_tsuba + 0.018;
        let blade_span = (x_tip - x_blade_start).max(0.24);
        let curve_tip = (slim_ht * 3.40).clamp(0.095, 0.32);

        // 1. Crisp dark ink silhouette for kashira, tsuka grip, sleek tsuba, and curved blade.
        self.push_world_oriented_rect(
            cam,
            to_world(x_kashira, 0.0),
            0.032 + outline,
            grip_ht * 1.14 + outline,
            angle_rad,
            ARENA_INK_OUTLINE,
        );
        self.push_world_oriented_rect(
            cam,
            to_world(grip_cx, 0.0),
            grip_half_len + outline,
            grip_ht + outline,
            angle_rad,
            ARENA_INK_OUTLINE,
        );
        self.push_world_oriented_rect(
            cam,
            to_world(x_tsuba, 0.0),
            tsuba_half_len + outline,
            tsuba_half_span + outline,
            angle_rad,
            ARENA_INK_OUTLINE,
        );
        self.push_world_katana_strip(
            cam,
            &to_world,
            x_blade_start - 0.016,
            blade_span + 0.016 + outline * 1.15,
            slim_ht,
            curve_tip,
            -1.0,
            1.0,
            outline,
            1.0,
            ARENA_INK_OUTLINE,
        );

        // 2. Compact leather tsuka grip with fine accent wraps, bronze kashira, and gold tsuba.
        self.push_world_oriented_rect(
            cam,
            to_world(grip_cx, 0.0),
            grip_half_len,
            grip_ht,
            angle_rad,
            ARENA_LEATHER_GRIP,
        );
        for frac in [0.32_f32, 0.68_f32] {
            let wrap_x = x_kashira + (x_tsuba - x_kashira) * frac;
            self.push_world_oriented_rect(
                cam,
                to_world(wrap_x, 0.0),
                0.014,
                grip_ht * 0.92,
                angle_rad,
                accent,
            );
        }
        self.push_world_oriented_rect(
            cam,
            to_world(x_kashira, 0.0),
            0.028,
            grip_ht * 1.08,
            angle_rad,
            ARENA_BRONZE_GUARD,
        );
        self.push_world_oriented_rect(
            cam,
            to_world(x_tsuba, 0.0),
            tsuba_half_len,
            tsuba_half_span,
            angle_rad,
            PRIMARY,
        );
        self.push_world_oriented_rect(
            cam,
            to_world(x_tsuba, 0.0),
            tsuba_half_len * 0.50,
            tsuba_half_span * 0.42,
            angle_rad,
            accent,
        );

        // 3. Smooth multi-segment curved single-edge katana blade:
        //    tempered steel base -> subtle `ji` flat -> sleek `mune` accent spine -> bright `hamon` edge.
        self.push_world_katana_strip(
            cam,
            &to_world,
            x_blade_start,
            blade_span,
            slim_ht,
            curve_tip,
            -1.0,
            1.0,
            0.0,
            1.0,
            ON_SURFACE,
        );
        self.push_world_katana_strip(
            cam,
            &to_world,
            x_blade_start + 0.01,
            (blade_span - 0.01).max(0.10),
            slim_ht,
            curve_tip,
            0.02,
            0.96,
            0.0,
            0.92,
            ARENA_IRON_HIGHLIGHT,
        );
        self.push_world_katana_strip(
            cam,
            &to_world,
            x_blade_start + 0.015,
            (blade_span - 0.015).max(0.10),
            slim_ht,
            curve_tip,
            0.42,
            0.96,
            0.0,
            0.88,
            accent,
        );
        self.push_world_katana_strip(
            cam,
            &to_world,
            x_blade_start + 0.01,
            (blade_span - 0.01).max(0.10),
            slim_ht,
            curve_tip,
            -0.98,
            -0.26,
            0.0,
            0.99,
            IMPACT_FLASH_IVORY,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn push_world_katana_strip(
        &mut self,
        cam: Camera2D,
        to_world: &impl Fn(f32, f32) -> [f32; 2],
        x0: f32,
        span: f32,
        slim_ht: f32,
        curve_tip: f32,
        lo_frac: f32,
        hi_frac: f32,
        pad_m: f32,
        t_max: f32,
        color: LinearColor,
    ) {
        const SEGS: usize = 8;
        let first = self.vertex_count;
        for i in 0..=SEGS {
            #[allow(clippy::cast_precision_loss)]
            let t = ((i as f32) / (SEGS as f32)) * t_max.clamp(0.05, 1.0);
            let x = x0 + span * t;
            let sori = t.powf(1.85) * curve_tip;
            // Gentle distal taper followed by a sharp swept single-edge `kissaki` tip after 0.80.
            let (base_lo, base_hi) = if t <= 0.80 {
                let w = slim_ht * (1.0 - 0.16 * (t / 0.80));
                (-w, w)
            } else {
                let u = ((t - 0.80) / 0.20).clamp(0.0, 1.0);
                let w_hi = slim_ht * 0.84 * (1.0 - u);
                let w_lo = slim_ht * 0.84 * (-1.0 + 2.0 * u * u).min(1.0 - u);
                (w_lo, w_hi)
            };
            let half = (base_hi - base_lo) * 0.5;
            let mid = f32::midpoint(base_lo, base_hi);
            let y_lo = sori + mid + half * lo_frac - pad_m * (1.0 - 0.35 * t);
            let y_hi = sori + mid + half * hi_frac + pad_m * (1.0 - 0.35 * t);
            self.push_ndc_vertex(cam.world_to_ndc(to_world(x, y_lo)), color);
            self.push_ndc_vertex(cam.world_to_ndc(to_world(x, y_hi)), color);
        }
        for i in 0..u32::try_from(SEGS).unwrap_or(8) {
            let i0 = first + i * 2;
            let o0 = i0 + 1;
            let i1 = i0 + 2;
            let o1 = i0 + 3;
            self.push_triangle(i0, o0, o1);
            self.push_triangle(i0, o1, i1);
        }
    }

    /// Draws a broad, heavy Dragon Slayer greatsword with exposed pommel, leather grip, prominent
    /// forged crossguard, and beveled fuller outside the fighter ball rim (`start_offset_m = body_radius`),
    /// extending its blade tip to `start_offset_m + length_m` to match the physics hitbox.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn push_world_greatsword_blade(
        &mut self,
        cam: Camera2D,
        origin_m: [f32; 2],
        start_offset_m: f32,
        length_m: f32,
        half_thick_m: f32,
        weapon_scale: f32,
        angle_rad: f32,
        accent: LinearColor,
    ) {
        let (sin_a, cos_a) = angle_rad.sin_cos();
        let to_world = |lx: f32, ly: f32| -> [f32; 2] {
            [
                origin_m[0] + lx * cos_a - ly * sin_a,
                origin_m[1] + lx * sin_a + ly * cos_a,
            ]
        };
        let scale = weapon_scale.clamp(0.5, 2.5);
        let prop_scale = 1.0 + (scale - 1.0) * 0.72;
        let outline = 0.085_f32 * (1.0 + (scale - 1.0) * 0.40);
        let broad_ht = (half_thick_m * 1.25).max(0.09);

        // Anchor pommel/grip cleanly outside the runner ball's `#1B1917` rim (`body_r + 0.09`).
        let x_rim = start_offset_m + 0.09;
        let x_tip = start_offset_m + length_m;
        let grip_len = (length_m * 0.17).clamp(0.26, 0.62);
        let x_pommel = x_rim + 0.05 * prop_scale;
        let x_guard = (x_pommel + grip_len).min(x_tip - 0.35);
        let grip_cx = f32::midpoint(x_pommel, x_guard);
        let grip_half_len = ((x_guard - x_pommel) * 0.5).max(0.09);
        let grip_ht = 0.076_f32 * prop_scale;
        let pommel_r = 0.105_f32 * prop_scale;
        let guard_half_len = 0.082_f32 * prop_scale;
        let guard_half_span = (broad_ht * 2.25).clamp(0.34, 1.15);

        let x_blade_start = x_guard + 0.04;
        let blade_len = (x_tip - x_blade_start).max(0.24);

        // 1. Dark ink silhouette for pommel, grip, wide crossguard, and broad tapered blade.
        self.push_world_circle(
            cam,
            to_world(x_pommel, 0.0),
            pommel_r + outline * 0.85,
            14,
            ARENA_INK_OUTLINE,
        );
        self.push_world_oriented_rect(
            cam,
            to_world(grip_cx, 0.0),
            grip_half_len + outline,
            grip_ht + outline,
            angle_rad,
            ARENA_INK_OUTLINE,
        );
        self.push_world_oriented_rect(
            cam,
            to_world(x_guard, 0.0),
            guard_half_len + outline,
            guard_half_span + outline,
            angle_rad,
            ARENA_INK_OUTLINE,
        );
        self.push_world_blade(
            cam,
            origin_m,
            x_blade_start - 0.02,
            blade_len + outline * 1.15,
            broad_ht + outline,
            angle_rad,
            ARENA_INK_OUTLINE,
        );

        // 2. Dark saddle-leather grip, forged bronze pommel, and gold + accent crossguard.
        self.push_world_oriented_rect(
            cam,
            to_world(grip_cx, 0.0),
            grip_half_len,
            grip_ht,
            angle_rad,
            ARENA_LEATHER_GRIP,
        );
        self.push_world_oriented_rect(
            cam,
            to_world(grip_cx, 0.0),
            0.026,
            grip_ht * 0.96,
            angle_rad,
            ARENA_BRONZE_GUARD,
        );
        self.push_world_circle(
            cam,
            to_world(x_pommel, 0.0),
            pommel_r,
            14,
            ARENA_BRONZE_GUARD,
        );
        self.push_world_circle(cam, to_world(x_pommel, 0.0), pommel_r * 0.48, 10, accent);
        self.push_world_oriented_rect(
            cam,
            to_world(x_guard, 0.0),
            guard_half_len,
            guard_half_span,
            angle_rad,
            PRIMARY,
        );
        self.push_world_oriented_rect(
            cam,
            to_world(x_guard, 0.0),
            guard_half_len * 0.56,
            guard_half_span * 0.72,
            angle_rad,
            accent,
        );

        // 3. Broad steel blade + bright beveled center fuller reaching exact physical `x_tip`.
        self.push_world_blade(
            cam,
            origin_m,
            x_blade_start,
            blade_len,
            broad_ht,
            angle_rad,
            ARENA_IRON_HIGHLIGHT,
        );
        self.push_world_blade(
            cam,
            origin_m,
            x_blade_start + 0.05,
            (blade_len * 0.84).max(0.12),
            broad_ht * 0.42,
            angle_rad,
            ON_SURFACE,
        );
        self.push_world_oriented_rect(
            cam,
            to_world(x_blade_start + blade_len * 0.36, 0.0),
            blade_len * 0.28,
            broad_ht * 0.16,
            angle_rad,
            accent,
        );
    }

    /// Draws a balanced Colosseum gladius / default sword with exposed pommel, leather grip,
    /// bronze crossguard, and tapered steel blade reaching exact physical `start_offset_m + length_m`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_world_gladius_blade(
        &mut self,
        cam: Camera2D,
        origin_m: [f32; 2],
        start_offset_m: f32,
        length_m: f32,
        half_thick_m: f32,
        angle_rad: f32,
        accent: LinearColor,
    ) {
        let (sin_a, cos_a) = angle_rad.sin_cos();
        let to_world = |lx: f32, ly: f32| -> [f32; 2] {
            [
                origin_m[0] + lx * cos_a - ly * sin_a,
                origin_m[1] + lx * sin_a + ly * cos_a,
            ]
        };
        let w_scale = (half_thick_m / 0.10).clamp(0.65, 2.0);
        let outline = 0.08_f32 * (1.0 + (w_scale - 1.0) * 0.45);
        let blade_ht = half_thick_m.max(0.06);

        let x_rim = start_offset_m + 0.09;
        let x_tip = start_offset_m + length_m;
        let grip_len = (length_m * 0.17).clamp(0.20, 0.46);
        let x_pommel = x_rim + 0.04 * w_scale;
        let x_guard = (x_pommel + grip_len).min(x_tip - 0.30);
        let grip_cx = f32::midpoint(x_pommel, x_guard);
        let grip_half_len = ((x_guard - x_pommel) * 0.5).max(0.07);
        let grip_ht = 0.068_f32 * w_scale;
        let pommel_r = 0.085_f32 * w_scale;
        let guard_half_len = 0.065_f32 * w_scale;
        let guard_half_span = (blade_ht * 2.15).clamp(0.16, 0.68);

        let x_blade_start = x_guard + 0.03;
        let blade_len = (x_tip - x_blade_start).max(0.22);

        // 1. Dark ink silhouette.
        self.push_world_circle(
            cam,
            to_world(x_pommel, 0.0),
            pommel_r + outline * 0.85,
            12,
            ARENA_INK_OUTLINE,
        );
        self.push_world_oriented_rect(
            cam,
            to_world(grip_cx, 0.0),
            grip_half_len + outline,
            grip_ht + outline,
            angle_rad,
            ARENA_INK_OUTLINE,
        );
        self.push_world_oriented_rect(
            cam,
            to_world(x_guard, 0.0),
            guard_half_len + outline,
            guard_half_span + outline,
            angle_rad,
            ARENA_INK_OUTLINE,
        );
        self.push_world_blade(
            cam,
            origin_m,
            x_blade_start - 0.02,
            blade_len + outline,
            blade_ht + outline,
            angle_rad,
            ARENA_INK_OUTLINE,
        );

        // 2. Leather grip + bronze pommel & crossguard.
        self.push_world_oriented_rect(
            cam,
            to_world(grip_cx, 0.0),
            grip_half_len,
            grip_ht,
            angle_rad,
            ARENA_LEATHER_GRIP,
        );
        self.push_world_circle(
            cam,
            to_world(x_pommel, 0.0),
            pommel_r,
            12,
            ARENA_BRONZE_GUARD,
        );
        self.push_world_oriented_rect(
            cam,
            to_world(x_guard, 0.0),
            guard_half_len,
            guard_half_span,
            angle_rad,
            PRIMARY,
        );

        // 3. Tapered steel blade + accent center ridge.
        self.push_world_blade(
            cam,
            origin_m,
            x_blade_start,
            blade_len,
            blade_ht,
            angle_rad,
            ARENA_IRON_HIGHLIGHT,
        );
        self.push_world_blade(
            cam,
            origin_m,
            x_blade_start + 0.05,
            (blade_len * 0.84).max(0.10),
            blade_ht * 0.44,
            angle_rad,
            accent,
        );
    }

    /// Draws an Executioner Battle-Axe with exposed pommel & leather shaft outside `body_r`
    /// and a heavy flared double-bit iron axe head reaching `start_offset_m + length_m`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_world_battle_axe(
        &mut self,
        cam: Camera2D,
        origin_m: [f32; 2],
        start_offset_m: f32,
        length_m: f32,
        half_thick_m: f32,
        angle_rad: f32,
        accent: LinearColor,
    ) {
        let (sin_a, cos_a) = angle_rad.sin_cos();
        let to_world = |lx: f32, ly: f32| -> [f32; 2] {
            [
                origin_m[0] + lx * cos_a - ly * sin_a,
                origin_m[1] + lx * sin_a + ly * cos_a,
            ]
        };
        let w_scale = (half_thick_m / 0.17).clamp(0.65, 2.0);
        let outline = 0.08_f32 * (1.0 + (w_scale - 1.0) * 0.45);
        let x_rim = start_offset_m + 0.09;
        let x_tip = start_offset_m + length_m;
        let shaft_cx = f32::midpoint(x_rim, x_tip - 0.10);
        let shaft_half_len = ((x_tip - 0.10 - x_rim) * 0.5).max(0.15);
        let shaft_half_thick = 0.072_f32 * w_scale;
        let pommel_r = 0.095_f32 * w_scale;
        let socket_ht = 0.14_f32 * w_scale;
        let head_start = (x_tip - length_m * 0.48).max(x_rim + 0.25);
        let head_span = (half_thick_m * 2.45).clamp(0.28, 1.15);

        // 1. Dark ink silhouette for pommel, shaft, and double-bit axe head.
        self.push_world_circle(
            cam,
            to_world(x_rim + 0.04, 0.0),
            pommel_r + outline,
            12,
            ARENA_INK_OUTLINE,
        );
        self.push_world_oriented_rect(
            cam,
            to_world(shaft_cx, 0.0),
            shaft_half_len + outline,
            shaft_half_thick + outline,
            angle_rad,
            ARENA_INK_OUTLINE,
        );
        for side in [-1.0_f32, 1.0_f32] {
            self.push_world_quad_gradient(
                cam,
                [
                    to_world(head_start - outline, side * 0.05),
                    to_world(x_tip - 0.08 + outline, side * 0.05),
                    to_world(x_tip + outline, side * (head_span + outline)),
                    to_world(
                        head_start - 0.12 - outline,
                        side * (head_span * 0.84 + outline),
                    ),
                ],
                [ARENA_INK_OUTLINE; 4],
            );
        }

        // 2. Leather-wrapped shaft + bronze pommel.
        self.push_world_oriented_rect(
            cam,
            to_world(shaft_cx, 0.0),
            shaft_half_len,
            shaft_half_thick,
            angle_rad,
            ARENA_LEATHER_GRIP,
        );
        self.push_world_circle(
            cam,
            to_world(x_rim + 0.04, 0.0),
            pommel_r,
            12,
            ARENA_BRONZE_GUARD,
        );

        // 3. Forged iron double-bit blades + bright cutting edge bevels + accent socket.
        for side in [-1.0_f32, 1.0_f32] {
            self.push_world_quad_gradient(
                cam,
                [
                    to_world(head_start, side * 0.06),
                    to_world(x_tip - 0.10, side * 0.06),
                    to_world(x_tip - 0.02, side * head_span),
                    to_world(head_start - 0.08, side * (head_span * 0.82)),
                ],
                [ARENA_IRON_BASE; 4],
            );
            self.push_world_quad_gradient(
                cam,
                [
                    to_world(head_start - 0.04, side * (head_span * 0.62)),
                    to_world(x_tip - 0.04, side * (head_span * 0.72)),
                    to_world(x_tip - 0.02, side * head_span),
                    to_world(head_start - 0.08, side * (head_span * 0.82)),
                ],
                [ON_SURFACE; 4],
            );
        }
        self.push_world_oriented_rect(
            cam,
            to_world(f32::midpoint(head_start, x_tip - 0.10), 0.0),
            (x_tip - 0.10 - head_start).max(0.14) * 0.45,
            socket_ht,
            angle_rad,
            accent,
        );
    }

    /// Draws a long-reach Primal Spear with exposed butt-cap, leather-bound wooden shaft,
    /// bronze collar, and leaf-shaped barbed spearhead reaching `start_offset_m + length_m`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_world_spear(
        &mut self,
        cam: Camera2D,
        origin_m: [f32; 2],
        start_offset_m: f32,
        length_m: f32,
        half_thick_m: f32,
        angle_rad: f32,
        accent: LinearColor,
    ) {
        let (sin_a, cos_a) = angle_rad.sin_cos();
        let to_world = |lx: f32, ly: f32| -> [f32; 2] {
            [
                origin_m[0] + lx * cos_a - ly * sin_a,
                origin_m[1] + lx * sin_a + ly * cos_a,
            ]
        };
        let w_scale = (half_thick_m / 0.075).clamp(0.65, 2.0);
        let outline = 0.075_f32 * (1.0 + (w_scale - 1.0) * 0.45);
        let x_rim = start_offset_m + 0.09;
        let x_tip = start_offset_m + length_m;
        let head_len = (length_m * 0.34).clamp(0.40, 1.10);
        let x_collar = (x_tip - head_len).max(x_rim + 0.30);
        let shaft_cx = f32::midpoint(x_rim, x_collar);
        let shaft_half_len = ((x_collar - x_rim) * 0.5).max(0.12);
        let shaft_half_thick = 0.056_f32 * w_scale;
        let head_ht = (half_thick_m * 1.9).clamp(0.10, 0.42);
        let butt_r = 0.075_f32 * w_scale;
        let rib_ht = 0.036_f32 * w_scale;

        // 1. Dark ink silhouette.
        self.push_world_oriented_rect(
            cam,
            to_world(shaft_cx, 0.0),
            shaft_half_len + outline,
            shaft_half_thick + outline,
            angle_rad,
            ARENA_INK_OUTLINE,
        );
        self.push_world_oriented_rect(
            cam,
            to_world(x_collar, 0.0),
            0.065 * w_scale + outline,
            head_ht * 0.9 + outline,
            angle_rad,
            ARENA_INK_OUTLINE,
        );
        self.push_world_quad_gradient(
            cam,
            [
                to_world(x_collar - 0.02, 0.0),
                to_world(x_collar + head_len * 0.35, -(head_ht + outline)),
                to_world(x_tip + outline * 1.1, 0.0),
                to_world(x_collar + head_len * 0.35, head_ht + outline),
            ],
            [ARENA_INK_OUTLINE; 4],
        );

        // 2. Shaft + butt-cap + bronze collar.
        self.push_world_oriented_rect(
            cam,
            to_world(shaft_cx, 0.0),
            shaft_half_len,
            shaft_half_thick,
            angle_rad,
            ARENA_LEATHER_GRIP,
        );
        self.push_world_circle(
            cam,
            to_world(x_rim + 0.04, 0.0),
            butt_r,
            10,
            ARENA_BRONZE_GUARD,
        );
        self.push_world_oriented_rect(
            cam,
            to_world(x_collar, 0.0),
            0.06 * w_scale,
            head_ht * 0.82,
            angle_rad,
            PRIMARY,
        );

        // 3. Leaf spearhead + accent central rib.
        self.push_world_quad_gradient(
            cam,
            [
                to_world(x_collar + 0.03, 0.0),
                to_world(x_collar + head_len * 0.35, -head_ht),
                to_world(x_tip, 0.0),
                to_world(x_collar + head_len * 0.35, head_ht),
            ],
            [ON_SURFACE; 4],
        );
        self.push_world_oriented_rect(
            cam,
            to_world(x_collar + head_len * 0.44, 0.0),
            head_len * 0.30,
            rib_ht,
            angle_rad,
            accent,
        );
    }

    /// Draws an Aegis Bastion Shield with exposed iron arm-mount outside `body_r` and a thick
    /// iron-and-bronze kite shield face extending to `start_offset_m + length_m`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn push_world_shield(
        &mut self,
        cam: Camera2D,
        origin_m: [f32; 2],
        start_offset_m: f32,
        length_m: f32,
        half_thick_m: f32,
        weapon_scale: f32,
        angle_rad: f32,
        accent: LinearColor,
    ) {
        let (sin_a, cos_a) = angle_rad.sin_cos();
        let to_world = |lx: f32, ly: f32| -> [f32; 2] {
            [
                origin_m[0] + lx * cos_a - ly * sin_a,
                origin_m[1] + lx * sin_a + ly * cos_a,
            ]
        };
        let scale = weapon_scale.clamp(0.5, 2.5);
        let prop_scale = 1.0 + (scale - 1.0) * 0.72;
        let outline = 0.085_f32 * (1.0 + (scale - 1.0) * 0.40);
        let x_rim = start_offset_m + 0.09;
        let x_tip = start_offset_m + length_m;
        let x_shield_back = x_rim + 0.24;
        let shield_span = (half_thick_m * 2.15).clamp(0.30, 1.55);
        let shield_mid = f32::midpoint(x_shield_back, x_tip);
        let tip_bevel = 0.14 * prop_scale;

        // 1. Dark ink silhouette for arm-strap grip and kite bastion slab.
        self.push_world_oriented_rect(
            cam,
            to_world(f32::midpoint(x_rim, x_shield_back), 0.0),
            ((x_shield_back - x_rim) * 0.5).max(0.08) + outline,
            0.10 * prop_scale + outline,
            angle_rad,
            ARENA_INK_OUTLINE,
        );
        self.push_world_quad_gradient(
            cam,
            [
                to_world(x_shield_back - outline, -(shield_span + outline)),
                to_world(x_tip - tip_bevel + outline, -(shield_span * 0.85 + outline)),
                to_world(x_tip + outline, 0.0),
                to_world(x_tip - tip_bevel + outline, shield_span * 0.85 + outline),
            ],
            [ARENA_INK_OUTLINE; 4],
        );
        self.push_world_quad_gradient(
            cam,
            [
                to_world(x_shield_back - outline, -(shield_span + outline)),
                to_world(x_tip + outline, 0.0),
                to_world(x_tip - tip_bevel + outline, shield_span * 0.85 + outline),
                to_world(x_shield_back - outline, shield_span + outline),
            ],
            [ARENA_INK_OUTLINE; 4],
        );

        // 2. Leather grip strap + iron shield plate.
        self.push_world_oriented_rect(
            cam,
            to_world(f32::midpoint(x_rim, x_shield_back), 0.0),
            ((x_shield_back - x_rim) * 0.5).max(0.08),
            0.09 * prop_scale,
            angle_rad,
            ARENA_LEATHER_GRIP,
        );
        self.push_world_quad_gradient(
            cam,
            [
                to_world(x_shield_back, -shield_span),
                to_world(x_tip - tip_bevel, -(shield_span * 0.82)),
                to_world(x_tip - 0.02, 0.0),
                to_world(x_shield_back, shield_span),
            ],
            [ARENA_IRON_BASE; 4],
        );
        self.push_world_quad_gradient(
            cam,
            [
                to_world(x_shield_back, shield_span),
                to_world(x_tip - 0.02, 0.0),
                to_world(x_tip - tip_bevel, shield_span * 0.82),
                to_world(x_shield_back, shield_span * 0.75),
            ],
            [ARENA_IRON_BASE; 4],
        );

        // 3. Accent inner bastion trim, forged bronze corner rivets, and center boss (all scale cleanly).
        self.push_world_oriented_rect(
            cam,
            to_world(shield_mid - 0.06, 0.0),
            ((x_tip - x_shield_back) * 0.28).max(0.10),
            shield_span * 0.68,
            angle_rad,
            accent,
        );
        let rivet_r = 0.055 * prop_scale;
        let rivet_x_back = x_shield_back + (x_tip - x_shield_back) * 0.16;
        let rivet_x_front = x_shield_back + (x_tip - x_shield_back) * 0.68;
        let rivet_y = shield_span * 0.62;
        for &(rx, ry) in &[
            (rivet_x_back, -rivet_y),
            (rivet_x_back, rivet_y),
            (rivet_x_front, -rivet_y * 0.78),
            (rivet_x_front, rivet_y * 0.78),
        ] {
            self.push_world_circle(cam, to_world(rx, ry), rivet_r + 0.022, 8, ARENA_INK_OUTLINE);
            self.push_world_circle(cam, to_world(rx, ry), rivet_r, 8, ARENA_BRONZE_GUARD);
        }
        self.push_world_circle(
            cam,
            to_world(shield_mid, 0.0),
            0.16 * prop_scale,
            14,
            ARENA_INK_OUTLINE,
        );
        self.push_world_circle(
            cam,
            to_world(shield_mid, 0.0),
            0.12 * prop_scale,
            14,
            PRIMARY,
        );
    }

    /// Draws a Titan Recurved Bow with exposed riser grip outside `body_r`, recurved bronze
    /// limbs, taut bowstring, and a nocked arrow reaching `start_offset_m + length_m`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_world_bow(
        &mut self,
        cam: Camera2D,
        origin_m: [f32; 2],
        start_offset_m: f32,
        length_m: f32,
        half_thick_m: f32,
        angle_rad: f32,
        accent: LinearColor,
    ) {
        let (sin_a, cos_a) = angle_rad.sin_cos();
        let to_world = |lx: f32, ly: f32| -> [f32; 2] {
            [
                origin_m[0] + lx * cos_a - ly * sin_a,
                origin_m[1] + lx * sin_a + ly * cos_a,
            ]
        };
        let w_scale = (half_thick_m / 0.12).clamp(0.65, 2.0);
        let outline = 0.065_f32 * (1.0 + (w_scale - 1.0) * 0.45);
        let x_rim = start_offset_m + 0.09;
        let x_tip = start_offset_m + length_m;
        let x_riser = x_rim + length_m * 0.46;
        let x_string = x_rim + 0.12;
        let limb_span = (length_m * 0.56).clamp(0.36, 1.10);

        // 1. Bowstring + recurved limbs (ink outline then bronze fill).
        self.push_world_segment(
            cam,
            to_world(x_string, -limb_span),
            to_world(x_string, limb_span),
            0.036 * w_scale,
            ON_SURFACE,
        );
        for side in [-1.0_f32, 1.0_f32] {
            let a = to_world(x_riser, side * 0.06 * w_scale);
            let b = to_world(x_string, side * limb_span);
            self.push_world_segment(cam, a, b, 0.11 * w_scale + outline, ARENA_INK_OUTLINE);
            self.push_world_segment(cam, a, b, 0.095 * w_scale, ARENA_BRONZE_GUARD);
        }

        // 2. Riser grip handle in leather + accent wrap.
        self.push_world_oriented_rect(
            cam,
            to_world(x_riser, 0.0),
            0.09 * w_scale + outline * 0.7,
            0.16 * w_scale + outline * 0.7,
            angle_rad,
            ARENA_INK_OUTLINE,
        );
        self.push_world_oriented_rect(
            cam,
            to_world(x_riser, 0.0),
            0.08 * w_scale,
            0.15 * w_scale,
            angle_rad,
            ARENA_LEATHER_GRIP,
        );
        self.push_world_oriented_rect(
            cam,
            to_world(x_riser, 0.0),
            0.05 * w_scale,
            0.10 * w_scale,
            angle_rad,
            accent,
        );

        // 3. Nocked arrow shaft + arrowhead pointing cleanly to `x_tip`.
        let arrow_cx = f32::midpoint(x_string, x_tip - 0.14);
        let arrow_hl = ((x_tip - 0.14 - x_string) * 0.5).max(0.15);
        self.push_world_oriented_rect(
            cam,
            to_world(arrow_cx, 0.0),
            arrow_hl + 0.04,
            0.042 * w_scale + 0.03,
            angle_rad,
            ARENA_INK_OUTLINE,
        );
        self.push_world_oriented_rect(
            cam,
            to_world(arrow_cx, 0.0),
            arrow_hl,
            0.036 * w_scale,
            angle_rad,
            ARENA_LEATHER_GRIP,
        );
        let head_w = 0.14 * w_scale;
        let head_inner_w = 0.095 * w_scale;
        self.push_world_quad_gradient(
            cam,
            [
                to_world(x_tip - 0.24, -head_w),
                to_world(x_tip + 0.04, 0.0),
                to_world(x_tip - 0.24, head_w),
                to_world(x_tip - 0.18, 0.0),
            ],
            [ARENA_INK_OUTLINE; 4],
        );
        self.push_world_quad_gradient(
            cam,
            [
                to_world(x_tip - 0.21, -head_inner_w),
                to_world(x_tip, 0.0),
                to_world(x_tip - 0.21, head_inner_w),
                to_world(x_tip - 0.16, 0.0),
            ],
            [ON_SURFACE; 4],
        );
    }

    /// Draws an Arcane Wand with leather grip outside `body_r`, bronze collar, and a flat
    /// faceted crystal finial reaching `start_offset_m + length_m` (zero neon glow).
    #[allow(clippy::too_many_arguments)]
    pub fn push_world_wand(
        &mut self,
        cam: Camera2D,
        origin_m: [f32; 2],
        start_offset_m: f32,
        length_m: f32,
        half_thick_m: f32,
        angle_rad: f32,
        accent: LinearColor,
    ) {
        let (sin_a, cos_a) = angle_rad.sin_cos();
        let to_world = |lx: f32, ly: f32| -> [f32; 2] {
            [
                origin_m[0] + lx * cos_a - ly * sin_a,
                origin_m[1] + lx * sin_a + ly * cos_a,
            ]
        };
        let w_scale = (half_thick_m / 0.08).clamp(0.65, 2.0);
        let outline = 0.07_f32 * (1.0 + (w_scale - 1.0) * 0.45);
        let x_rim = start_offset_m + 0.09;
        let x_tip = start_offset_m + length_m;
        let gem_len = (length_m * 0.34).clamp(0.28, 0.68);
        let x_collar = (x_tip - gem_len).max(x_rim + 0.24);
        let shaft_cx = f32::midpoint(x_rim, x_collar);
        let shaft_hl = ((x_collar - x_rim) * 0.5).max(0.10);
        let gem_r = (gem_len * 0.52 * w_scale).clamp(0.14, 0.46);
        let gem_cx = f32::midpoint(x_collar, x_tip);

        // 1. Dark ink silhouette.
        self.push_world_oriented_rect(
            cam,
            to_world(shaft_cx, 0.0),
            shaft_hl + outline,
            0.058 * w_scale + outline,
            angle_rad,
            ARENA_INK_OUTLINE,
        );
        self.push_world_oriented_rect(
            cam,
            to_world(x_collar, 0.0),
            0.065 * w_scale + outline,
            0.14 * w_scale + outline,
            angle_rad,
            ARENA_INK_OUTLINE,
        );
        self.push_world_quad_gradient(
            cam,
            [
                to_world(x_collar - 0.02, 0.0),
                to_world(gem_cx, -(gem_r + outline)),
                to_world(x_tip + outline, 0.0),
                to_world(gem_cx, gem_r + outline),
            ],
            [ARENA_INK_OUTLINE; 4],
        );

        // 2. Leather grip + bronze collar.
        self.push_world_oriented_rect(
            cam,
            to_world(shaft_cx, 0.0),
            shaft_hl,
            0.055 * w_scale,
            angle_rad,
            ARENA_LEATHER_GRIP,
        );
        self.push_world_oriented_rect(
            cam,
            to_world(x_collar, 0.0),
            0.06 * w_scale,
            0.13 * w_scale,
            angle_rad,
            PRIMARY,
        );

        // 3. Flat faceted crystal finial + warm cream inner facet.
        self.push_world_quad_gradient(
            cam,
            [
                to_world(x_collar + 0.04, 0.0),
                to_world(gem_cx, -gem_r),
                to_world(x_tip, 0.0),
                to_world(gem_cx, gem_r),
            ],
            [accent; 4],
        );
        self.push_world_quad_gradient(
            cam,
            [
                to_world(gem_cx - gem_len * 0.22, 0.0),
                to_world(gem_cx, -(gem_r * 0.48)),
                to_world(gem_cx + gem_len * 0.22, 0.0),
                to_world(gem_cx, gem_r * 0.48),
            ],
            [ARENA_IMPACT_DUST; 4],
        );
    }

    /// Draws a flat 2D feathered Arrow projectile oriented along `angle_rad` with `#1B1917` outline.
    pub fn push_world_arrow_projectile(
        &mut self,
        cam: Camera2D,
        pos_m: [f32; 2],
        radius_m: f32,
        angle_rad: f32,
        accent: LinearColor,
    ) {
        let (sin_a, cos_a) = angle_rad.sin_cos();
        let to_world = |lx: f32, ly: f32| -> [f32; 2] {
            [
                pos_m[0] + lx * cos_a - ly * sin_a,
                pos_m[1] + lx * sin_a + ly * cos_a,
            ]
        };
        let half_len = (radius_m * 2.4).clamp(0.36, 0.65);
        let outline = 0.05_f32;

        // Fletching feathers (tail) + shaft + sharp arrowhead.
        self.push_world_oriented_rect(
            cam,
            pos_m,
            half_len + outline,
            0.045 + outline,
            angle_rad,
            ARENA_INK_OUTLINE,
        );
        self.push_world_quad_gradient(
            cam,
            [
                to_world(-half_len - 0.06, -0.17),
                to_world(-half_len + 0.24, -0.05),
                to_world(-half_len + 0.24, 0.05),
                to_world(-half_len - 0.06, 0.17),
            ],
            [ARENA_INK_OUTLINE; 4],
        );
        self.push_world_quad_gradient(
            cam,
            [
                to_world(half_len - 0.22, -0.16),
                to_world(half_len + 0.18, 0.0),
                to_world(half_len - 0.22, 0.16),
                to_world(half_len - 0.14, 0.0),
            ],
            [ARENA_INK_OUTLINE; 4],
        );

        self.push_world_quad_gradient(
            cam,
            [
                to_world(-half_len - 0.02, -0.12),
                to_world(-half_len + 0.20, -0.04),
                to_world(-half_len + 0.20, 0.04),
                to_world(-half_len - 0.02, 0.12),
            ],
            [accent; 4],
        );
        self.push_world_oriented_rect(cam, pos_m, half_len, 0.042, angle_rad, ARENA_LEATHER_GRIP);
        self.push_world_quad_gradient(
            cam,
            [
                to_world(half_len - 0.19, -0.115),
                to_world(half_len + 0.12, 0.0),
                to_world(half_len - 0.19, 0.115),
                to_world(half_len - 0.12, 0.0),
            ],
            [ON_SURFACE; 4],
        );
    }

    /// Draws a flat 2D crystalline `ArcaneOrb` projectile framed in `#1B1917` with progressive
    /// Ricochet Escalation rings (`bounce_count` in `0..=3`) so charged orbs read immediately.
    pub fn push_world_arcane_orb_projectile(
        &mut self,
        cam: Camera2D,
        pos_m: [f32; 2],
        radius_m: f32,
        bounce_count: u8,
        accent: LinearColor,
        highlight: LinearColor,
    ) {
        let r = radius_m.clamp(0.14, 0.45);
        let outline = 0.065_f32;
        if bounce_count >= 2 {
            // Outer charged escalation halo ring for 2–3x ricochet orbs.
            let halo_color = if bounce_count >= 3 {
                ARENA_IMPACT_SPARK
            } else {
                highlight
            };
            self.push_world_ring(
                cam,
                pos_m,
                r + outline * 0.9,
                r + outline * 1.9,
                16,
                with_alpha(halo_color, if bounce_count >= 3 { 0.90 } else { 0.68 }),
            );
        }
        self.push_world_circle(cam, pos_m, r + outline, 12, ARENA_INK_OUTLINE);
        self.push_world_circle(cam, pos_m, r, 12, accent);
        if bounce_count >= 1 {
            // Crisp inner gleam ring stepping up with ricochet count.
            let ring_col = if bounce_count >= 3 {
                IMPACT_FLASH_IVORY
            } else {
                highlight
            };
            self.push_world_ring(
                cam,
                pos_m,
                r * 0.60,
                r * 0.80,
                12,
                with_alpha(ring_col, 0.85),
            );
        }
        let core_scale = match bounce_count {
            0 => 0.48,
            1 => 0.52,
            2 => 0.56,
            _ => 0.62,
        };
        let core_col = if bounce_count >= 3 {
            IMPACT_FLASH_IVORY
        } else {
            ARENA_IMPACT_DUST
        };
        self.push_world_circle(cam, pos_m, r * core_scale, 10, core_col);
    }

    /// Draws a sharp cel-shaded `CrescentSlash` wave projectile (`Colosseum Gladius` Signature)
    /// framed in `#1B1917` dark ink with a gleaming ivory leading edge and short wind sweep.
    #[allow(clippy::too_many_arguments)]
    pub fn push_world_crescent_slash_projectile(
        &mut self,
        cam: Camera2D,
        pos_m: [f32; 2],
        radius_m: f32,
        angle_rad: f32,
        accent: LinearColor,
        highlight: LinearColor,
        thickness_mult: f32,
    ) {
        let r = radius_m.clamp(0.28, 0.95);
        let t_mult = thickness_mult.clamp(0.65, 1.55);
        let (s, c) = angle_rad.sin_cos();
        // Shift arc center slightly behind `pos_m` so the crescent belly bulges forward along `angle_rad`.
        let center = [pos_m[0] - c * (r * 0.62), pos_m[1] - s * (r * 0.62)];
        let arc_r = r * 1.18;
        let half_span = 0.88_f32;
        let start_a = angle_rad - half_span;
        let end_a = angle_rad + half_span;
        let band_w = (0.20 * t_mult).clamp(0.12, 0.34);
        let ink_pad = (0.06 * t_mult).clamp(0.04, 0.10);

        // Soft trailing wind sweep behind the crescent.
        let wake_center = [pos_m[0] - c * (r * 0.92), pos_m[1] - s * (r * 0.92)];
        self.push_world_arc_ring(
            cam,
            wake_center,
            (arc_r - band_w * 1.35).max(0.08),
            arc_r - band_w * 0.20,
            start_a + 0.14,
            end_a - 0.14,
            12,
            with_alpha(accent, 0.28),
        );
        // Dark ink outer crescent frame.
        self.push_world_arc_ring(
            cam,
            center,
            (arc_r - band_w - ink_pad).max(0.08),
            arc_r + ink_pad,
            start_a - 0.05,
            end_a + 0.05,
            14,
            with_alpha(ARENA_INK_OUTLINE, 0.94),
        );
        // Main crescent slash body in weapon/squad color.
        self.push_world_arc_ring(
            cam,
            center,
            (arc_r - band_w).max(0.08),
            arc_r,
            start_a,
            end_a,
            14,
            with_alpha(accent, 0.92),
        );
        // Gleaming ivory/highlight razor leading edge.
        self.push_world_arc_ring(
            cam,
            center,
            (arc_r - band_w * 0.42).max(0.08),
            arc_r,
            start_a + 0.08,
            end_a - 0.08,
            12,
            with_alpha(IMPACT_FLASH_IVORY, 0.90),
        );
        // Subtle inner highlight glint along crest.
        self.push_world_arc_ring(
            cam,
            center,
            (arc_r - band_w * 0.72).max(0.08),
            (arc_r - band_w * 0.40).max(0.10),
            start_a + 0.20,
            end_a - 0.20,
            10,
            with_alpha(highlight, 0.72),
        );
    }

    /// Draws `@kurok2d`-style sharp angled white eye silhouettes inside a circular fighter body.
    pub fn push_world_kurok_eyes(
        &mut self,
        cam: Camera2D,
        center_m: [f32; 2],
        body_radius_m: f32,
        look_offset_m: [f32; 2],
    ) {
        let r = body_radius_m;
        let ox = center_m[0] + look_offset_m[0];
        let oy = center_m[1] + look_offset_m[1];
        let (eye_dx, half_w, pad) = if r < 0.50 {
            (r * 0.27, r * 0.175, (r * 0.055).min(0.03))
        } else {
            (r * 0.30, r * 0.19, 0.03)
        };
        let eye_y = oy - r * 0.04;
        let half_h = r * 0.11;
        let slant = r * 0.09;

        // Left sharp inward-slanted eye (outer-top -> inner-bottom).
        let left_outline = [
            [ox - eye_dx - half_w - pad, eye_y + half_h + slant + pad],
            [ox - eye_dx + half_w + pad, eye_y + half_h - slant + pad],
            [ox - eye_dx + half_w * 0.72 + pad, eye_y - half_h - pad],
            [
                ox - eye_dx - half_w * 0.65 - pad,
                eye_y - half_h + slant * 0.45 - pad,
            ],
        ];
        let left_white = [
            [ox - eye_dx - half_w, eye_y + half_h + slant],
            [ox - eye_dx + half_w, eye_y + half_h - slant],
            [ox - eye_dx + half_w * 0.72, eye_y - half_h],
            [ox - eye_dx - half_w * 0.65, eye_y - half_h + slant * 0.45],
        ];

        // Right sharp inward-slanted eye (mirrored).
        let right_outline = [
            [ox + eye_dx - half_w - pad, eye_y + half_h - slant + pad],
            [ox + eye_dx + half_w + pad, eye_y + half_h + slant + pad],
            [
                ox + eye_dx + half_w * 0.65 + pad,
                eye_y - half_h + slant * 0.45 - pad,
            ],
            [ox + eye_dx - half_w * 0.72 - pad, eye_y - half_h - pad],
        ];
        let right_white = [
            [ox + eye_dx - half_w, eye_y + half_h - slant],
            [ox + eye_dx + half_w, eye_y + half_h + slant],
            [ox + eye_dx + half_w * 0.65, eye_y - half_h + slant * 0.45],
            [ox + eye_dx - half_w * 0.72, eye_y - half_h],
        ];

        self.push_world_quad_gradient(cam, left_outline, [ARENA_INK_OUTLINE; 4]);
        self.push_world_quad_gradient(cam, right_outline, [ARENA_INK_OUTLINE; 4]);
        self.push_world_quad_gradient(cam, left_white, [ON_SURFACE; 4]);
        self.push_world_quad_gradient(cam, right_white, [ON_SURFACE; 4]);
    }

    /// Draws crisp dark-ink squinted `> <` flinch eyes inside a solid-ivory impact-flashing orb
    /// during the initial 2–3 frames of a hit so the expression remains readable over bright ivory.
    pub fn push_world_kurok_flinch_eyes(
        &mut self,
        cam: Camera2D,
        center_m: [f32; 2],
        body_radius_m: f32,
        look_offset_m: [f32; 2],
    ) {
        let r = body_radius_m;
        let ox = center_m[0] + look_offset_m[0];
        let oy = center_m[1] + look_offset_m[1];
        let eye_dx = r * 0.28;
        let eye_y = oy - r * 0.02;
        let half_w = r * 0.16;
        let half_h = r * 0.12;
        let thick = (r * 0.095).max(0.042);

        // Left `>` chevron.
        let l_tip = [ox - eye_dx + half_w * 0.7, eye_y];
        self.push_world_segment(
            cam,
            [ox - eye_dx - half_w, eye_y + half_h],
            l_tip,
            thick,
            ARENA_INK_OUTLINE,
        );
        self.push_world_segment(
            cam,
            [ox - eye_dx - half_w, eye_y - half_h],
            l_tip,
            thick,
            ARENA_INK_OUTLINE,
        );

        // Right `<` chevron.
        let r_tip = [ox + eye_dx - half_w * 0.7, eye_y];
        self.push_world_segment(
            cam,
            [ox + eye_dx + half_w, eye_y + half_h],
            r_tip,
            thick,
            ARENA_INK_OUTLINE,
        );
        self.push_world_segment(
            cam,
            [ox + eye_dx + half_w, eye_y - half_h],
            r_tip,
            thick,
            ARENA_INK_OUTLINE,
        );
    }

    /// Draws fierce, sharper golden-amber eyes inside an enraged Phase 2 Raid Boss orb.
    pub fn push_world_kurok_enraged_eyes(
        &mut self,
        cam: Camera2D,
        center_m: [f32; 2],
        body_radius_m: f32,
        look_offset_m: [f32; 2],
    ) {
        let r = body_radius_m;
        let ox = center_m[0] + look_offset_m[0];
        let oy = center_m[1] + look_offset_m[1];
        let eye_dx = r * 0.29;
        let eye_y = oy - r * 0.03;
        let half_w = r * 0.21;
        let half_h = r * 0.095;
        let slant = r * 0.14;

        let left_outline = [
            [ox - eye_dx - half_w - 0.035, eye_y + half_h + slant + 0.035],
            [ox - eye_dx + half_w + 0.035, eye_y + half_h - slant + 0.035],
            [ox - eye_dx + half_w * 0.78 + 0.035, eye_y - half_h - 0.035],
            [
                ox - eye_dx - half_w * 0.60 - 0.035,
                eye_y - half_h + slant * 0.50 - 0.035,
            ],
        ];
        let left_fill = [
            [ox - eye_dx - half_w, eye_y + half_h + slant],
            [ox - eye_dx + half_w, eye_y + half_h - slant],
            [ox - eye_dx + half_w * 0.78, eye_y - half_h],
            [ox - eye_dx - half_w * 0.60, eye_y - half_h + slant * 0.50],
        ];

        let right_outline = [
            [ox + eye_dx - half_w - 0.035, eye_y + half_h - slant + 0.035],
            [ox + eye_dx + half_w + 0.035, eye_y + half_h + slant + 0.035],
            [
                ox + eye_dx + half_w * 0.60 + 0.035,
                eye_y - half_h + slant * 0.50 - 0.035,
            ],
            [ox + eye_dx - half_w * 0.78 - 0.035, eye_y - half_h - 0.035],
        ];
        let right_fill = [
            [ox + eye_dx - half_w, eye_y + half_h - slant],
            [ox + eye_dx + half_w, eye_y + half_h + slant],
            [ox + eye_dx + half_w * 0.60, eye_y - half_h + slant * 0.50],
            [ox + eye_dx - half_w * 0.78, eye_y - half_h],
        ];

        self.push_world_quad_gradient(cam, left_outline, [ARENA_INK_OUTLINE; 4]);
        self.push_world_quad_gradient(cam, right_outline, [ARENA_INK_OUTLINE; 4]);
        self.push_world_quad_gradient(
            cam,
            left_fill,
            [
                ARENA_IMPACT_SPARK,
                GOLD_ACCENT,
                GOLD_ACCENT,
                ARENA_IMPACT_SPARK,
            ],
        );
        self.push_world_quad_gradient(
            cam,
            right_fill,
            [
                GOLD_ACCENT,
                ARENA_IMPACT_SPARK,
                ARENA_IMPACT_SPARK,
                GOLD_ACCENT,
            ],
        );
    }

    /// Draws an upright 3-spire forged-gold Boss crown anchored cleanly above the top (`+Y`) rim
    /// of a Raid Boss orb (never rotating with the weapon blade).
    pub fn push_world_boss_crown(
        &mut self,
        cam: Camera2D,
        center_m: [f32; 2],
        body_radius_m: f32,
        enraged: bool,
    ) {
        let r = body_radius_m.max(0.2);
        let cx = center_m[0];
        let base_y = center_m[1] + r + 0.08;
        // 1.20x larger regal crown proportion relative to the Boss's scaled body radius.
        let width = r * 1.32;
        let hw = width * 0.5;
        let height = r * 0.74;
        let top_y = base_y + height;
        let band_h = height * 0.30;
        let band_top = base_y + band_h;
        let pad = 0.055;

        let left_spike = [
            [cx - hw, band_top],
            [cx - hw * 0.90, top_y - height * 0.14],
            [cx - hw * 0.30, band_top + height * 0.24],
            [cx - hw * 0.30, band_top],
        ];
        let center_spike = [
            [cx - hw * 0.34, band_top],
            [cx, top_y],
            [cx + hw * 0.34, band_top],
            [cx, band_top],
        ];
        let right_spike = [
            [cx + hw * 0.30, band_top],
            [cx + hw * 0.30, band_top + height * 0.24],
            [cx + hw * 0.90, top_y - height * 0.14],
            [cx + hw, band_top],
        ];

        for spike in [left_spike, center_spike, right_spike] {
            let out = [
                [spike[0][0] - pad * 0.5, spike[0][1] - pad],
                [spike[1][0], spike[1][1] + pad * 1.2],
                [spike[2][0] + pad * 0.5, spike[2][1] - pad],
                [spike[3][0], spike[3][1] - pad],
            ];
            self.push_world_quad_gradient(cam, out, [ARENA_INK_OUTLINE; 4]);
            self.push_world_quad_gradient(cam, spike, [GOLD_ACCENT; 4]);
        }

        // Horizontal forged bronze-gold crown band.
        self.push_world_oriented_rect(
            cam,
            [cx, base_y + band_h * 0.5],
            hw + pad,
            band_h * 0.5 + pad,
            0.0,
            ARENA_INK_OUTLINE,
        );
        self.push_world_oriented_rect(
            cam,
            [cx, base_y + band_h * 0.5],
            hw,
            band_h * 0.5,
            0.0,
            if enraged {
                GOLD_ACCENT
            } else {
                ARENA_IMPACT_SPARK
            },
        );
        self.push_world_oriented_rect(
            cam,
            [cx, base_y + band_h * 0.28],
            hw * 0.92,
            band_h * 0.16,
            0.0,
            ARENA_BRONZE_GUARD,
        );

        // Tip jewels (warm cream normally, deep crimson when Phase 2 enraged).
        let jewel_col = if enraged {
            BADGE_ELIM_RED
        } else {
            TEXT_CREAM_LIGHT
        };
        let jewel_r = (r * 0.105).clamp(0.05, 0.12);
        for tip in [
            [cx - hw * 0.90, top_y - height * 0.14],
            [cx, top_y],
            [cx + hw * 0.90, top_y - height * 0.14],
        ] {
            self.push_world_circle(cam, tip, jewel_r + 0.03, 10, ARENA_INK_OUTLINE);
            self.push_world_circle(cam, tip, jewel_r, 10, jewel_col);
        }
    }

    /// Draws a world-space line segment with a given thickness in meters.
    pub fn push_world_segment(
        &mut self,
        cam: Camera2D,
        a_m: [f32; 2],
        b_m: [f32; 2],
        thickness_m: f32,
        color: LinearColor,
    ) {
        let dx = b_m[0] - a_m[0];
        let dy = b_m[1] - a_m[1];
        let len = dx.hypot(dy);
        if len <= 1e-5 {
            return;
        }
        let mid = [f32::midpoint(a_m[0], b_m[0]), f32::midpoint(a_m[1], b_m[1])];
        let angle = dy.atan2(dx);
        self.push_world_oriented_rect(cam, mid, len * 0.5, thickness_m * 0.5, angle, color);
    }

    /// Returns the exact screen-space pixel width of `text` rendered at `pixel_size`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn screen_text_width(text: &str, pixel_size: f32) -> f32 {
        let char_count = text.chars().count();
        if char_count == 0 {
            return 0.0;
        }
        (char_count as f32) * (pixel_size * 6.0) - pixel_size
    }

    /// Returns the largest font pixel size no greater than `max_px` whose rendered width
    /// still fits inside `max_width_px`, guaranteeing text never escapes its HUD box.
    #[must_use]
    pub fn fit_screen_text_size(text: &str, max_width_px: f32, max_px: f32) -> f32 {
        let unit_w = Self::screen_text_width(text, 1.0);
        if unit_w <= 0.0 || max_width_px <= 0.0 || max_px <= 0.0 {
            return 0.0;
        }
        (max_width_px / unit_w).min(max_px)
    }

    /// Draws crisp blocky comic/HUD ASCII text centered horizontally at `center_x_px`, top at `top_y_px`.
    #[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
    pub fn push_screen_text_centered(
        &mut self,
        cam: Camera2D,
        text: &str,
        center_x_px: f32,
        top_y_px: f32,
        pixel_size: f32,
        color: LinearColor,
        outline: Option<LinearColor>,
    ) {
        let total_w = Self::screen_text_width(text, pixel_size);
        if total_w <= 0.0 {
            return;
        }
        let start_x = center_x_px - total_w * 0.5;
        self.push_screen_text(cam, text, start_x, top_y_px, pixel_size, color, outline);
    }

    /// Draws centered text with an explicit single-layer outline padding in pixels (ideal for small HUD bars).
    #[allow(clippy::too_many_arguments)]
    pub fn push_screen_text_centered_with_pad(
        &mut self,
        cam: Camera2D,
        text: &str,
        center_x_px: f32,
        top_y_px: f32,
        pixel_size: f32,
        color: LinearColor,
        outline: LinearColor,
        outline_pad_px: f32,
    ) {
        let total_w = Self::screen_text_width(text, pixel_size);
        if total_w <= 0.0 {
            return;
        }
        let start_x = center_x_px - total_w * 0.5;
        self.push_screen_text_layer(
            cam,
            text,
            start_x,
            top_y_px,
            pixel_size,
            outline,
            outline_pad_px,
        );
        self.push_screen_text_layer(cam, text, start_x, top_y_px, pixel_size, color, 0.0);
    }

    /// Draws centered comic text with a double layered outline:
    /// outer contestant accent rim -> thick inner `#1B1917` ink outline -> crisp foreground fill.
    #[allow(clippy::too_many_arguments)]
    pub fn push_screen_text_centered_layered(
        &mut self,
        cam: Camera2D,
        text: &str,
        center_x_px: f32,
        top_y_px: f32,
        pixel_size: f32,
        fill_color: LinearColor,
        inner_outline: LinearColor,
        outer_rim: LinearColor,
    ) {
        let total_w = Self::screen_text_width(text, pixel_size);
        if total_w <= 0.0 {
            return;
        }
        let start_x = center_x_px - total_w * 0.5;
        let inner_pad = (pixel_size * 0.45).max(2.0);
        let outer_pad = inner_pad + (pixel_size * 0.35).max(1.8);
        self.push_screen_text_layer(
            cam, text, start_x, top_y_px, pixel_size, outer_rim, outer_pad,
        );
        self.push_screen_text_layer(
            cam,
            text,
            start_x,
            top_y_px,
            pixel_size,
            inner_outline,
            inner_pad,
        );
        self.push_screen_text_layer(cam, text, start_x, top_y_px, pixel_size, fill_color, 0.0);
    }

    /// Draws centered bold 5x7 text with an 8-direction thick ink outline and optional drop shadow.
    ///
    /// Designed for high-speed diegetic HP readouts over textured warm sandstone so digits remain
    /// chunky and legible while keeping interior glyph counters (`0`, `6`, `8`, `9`) crisp.
    #[allow(clippy::too_many_arguments)]
    pub fn push_screen_text_centered_bold_outlined(
        &mut self,
        cam: Camera2D,
        text: &str,
        center_x_px: f32,
        top_y_px: f32,
        pixel_size: f32,
        fill_color: LinearColor,
        outline_color: LinearColor,
        shadow_color: Option<LinearColor>,
    ) {
        let total_w = Self::screen_text_width(text, pixel_size);
        if total_w <= 0.0 {
            return;
        }
        let start_x = center_x_px - total_w * 0.5;
        let bold_pad = (pixel_size * 0.14).max(0.5);
        let stroke_r = (pixel_size * 0.56).max(2.2);
        let diag = stroke_r * FRAC_1_SQRT_2;

        if let Some(shadow) = shadow_color {
            self.push_screen_text_layer(
                cam,
                text,
                start_x + 1.5,
                top_y_px + 3.0,
                pixel_size,
                shadow,
                bold_pad + stroke_r * 0.88,
            );
        }

        let offsets = [
            [stroke_r, 0.0],
            [-stroke_r, 0.0],
            [0.0, stroke_r],
            [0.0, -stroke_r],
            [diag, diag],
            [diag, -diag],
            [-diag, diag],
            [-diag, -diag],
        ];
        for [ox, oy] in offsets {
            self.push_screen_text_layer(
                cam,
                text,
                start_x + ox,
                top_y_px + oy,
                pixel_size,
                outline_color,
                bold_pad,
            );
        }

        self.push_screen_text_layer(
            cam, text, start_x, top_y_px, pixel_size, fill_color, bold_pad,
        );
    }

    /// Draws crisp 5x7 geometric pixel-block text starting at `(start_x_px, top_y_px)`.
    #[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
    pub fn push_screen_text(
        &mut self,
        cam: Camera2D,
        text: &str,
        start_x_px: f32,
        top_y_px: f32,
        pixel_size: f32,
        color: LinearColor,
        outline: Option<LinearColor>,
    ) {
        if let Some(outline_color) = outline {
            let pad = (pixel_size * 0.45).max(2.0);
            self.push_screen_text_layer(
                cam,
                text,
                start_x_px,
                top_y_px,
                pixel_size,
                outline_color,
                pad,
            );
        }
        self.push_screen_text_layer(cam, text, start_x_px, top_y_px, pixel_size, color, 0.0);
    }

    #[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
    fn push_screen_text_layer(
        &mut self,
        cam: Camera2D,
        text: &str,
        start_x_px: f32,
        top_y_px: f32,
        pixel_size: f32,
        color: LinearColor,
        pad_px: f32,
    ) {
        let step_x = pixel_size * 6.0;
        let rect_size = pixel_size + pad_px * 2.0;
        for (i, ch) in text.chars().enumerate() {
            let glyph = glyph_5x7(ch.to_ascii_uppercase());
            let gx = start_x_px + (i as f32) * step_x;
            for (row_idx, row_bits) in glyph.iter().enumerate() {
                for col_idx in 0..5_u8 {
                    if (row_bits >> (4 - col_idx)) & 1 == 1 {
                        let px = gx + f32::from(col_idx) * pixel_size - pad_px;
                        let py = top_y_px + (row_idx as f32) * pixel_size - pad_px;
                        self.push_screen_rect(cam, px, py, rect_size, rect_size, color);
                    }
                }
            }
        }
    }
}

/// Minimal deterministic 5x7 bitmap glyphs for HUD labels and manga callouts (`PARRY!`, `KO!`, etc.).
const fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x0E, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x01, 0x0E],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '?' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06],
        '-' | '_' | '\u{2013}' | '\u{2014}' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '#' => [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '%' => [0x19, 0x1A, 0x02, 0x04, 0x08, 0x0B, 0x13],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '>' => [0x10, 0x08, 0x04, 0x02, 0x04, 0x08, 0x10],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x06, 0x04, 0x08],
        '\'' | '\u{2019}' => [0x06, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00],
        '\u{2022}' => [0x00, 0x00, 0x04, 0x0E, 0x04, 0x00, 0x00],
        '\u{00D7}' => [0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x00],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        _ => [0x00; 7],
    }
}
