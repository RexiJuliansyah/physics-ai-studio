//! Zero-`unsafe` 2D vector mesh builder for cel-shaded geometry, particles, and crisp HUD glyphs.

use std::f32::consts::{FRAC_PI_4, PI, TAU};

use sim_core::WeaponArchetype;

use crate::camera::Camera2D;
use crate::palette::{
    ARENA_BRONZE_GUARD, ARENA_INK_OUTLINE, ARENA_IRON_BASE, ARENA_IRON_HIGHLIGHT,
    ARENA_LEATHER_GRIP, LinearColor, ON_SURFACE, PRIMARY,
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

    /// Draws a slender curved Demon Katana blade with exposed kashira pommel, wrapped tsuka grip,
    /// and forged gold tsuba handguard outside the fighter ball rim (`start_offset_m = body_radius`),
    /// extending its blade tip to `start_offset_m + length_m` to match the physics hitbox.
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
        let outline = 0.075_f32;
        let slim_ht = (half_thick_m * 0.80).max(0.058);

        // Anchor hilt cleanly at the outer ink rim of the runner ball (`body_r + 0.09`).
        let x_rim = start_offset_m + 0.09;
        let x_tip = start_offset_m + length_m;
        let grip_len = (length_m * 0.17).clamp(0.24, 0.34);
        let x_kashira = x_rim + 0.035;
        let x_tsuba = (x_kashira + grip_len).min(x_tip - 0.30);
        let grip_cx = f32::midpoint(x_kashira, x_tsuba);
        let grip_half_len = ((x_tsuba - x_kashira) * 0.5).max(0.08);
        let grip_ht = (slim_ht * 1.12).max(0.068);
        let tsuba_half_len = 0.052_f32;
        let tsuba_half_span = (slim_ht * 2.85).clamp(0.18, 0.25);

        let x_blade_start = x_tsuba + 0.03;
        let blade_span = (x_tip - x_blade_start).max(0.20);
        let x_mid = x_blade_start + blade_span * 0.56;
        let curve_mid = slim_ht * 0.65;
        let curve_tip = slim_ht * 2.05;

        // 1. Dark ink silhouette for kashira, wrapped tsuka grip, tsuba, and curved blade.
        self.push_world_oriented_rect(
            cam,
            to_world(x_kashira, 0.0),
            0.05 + outline,
            grip_ht * 1.18 + outline,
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
        self.push_world_curved_blade_poly(
            cam,
            to_world,
            x_blade_start - 0.02,
            x_mid,
            x_tip + outline * 1.05,
            slim_ht + outline,
            curve_mid,
            curve_tip,
            ARENA_INK_OUTLINE,
        );

        // 2. Dark leather tsuka grip with subtle wrap bands, bronze kashira, and forged gold tsuba.
        self.push_world_oriented_rect(
            cam,
            to_world(grip_cx, 0.0),
            grip_half_len,
            grip_ht,
            angle_rad,
            ARENA_LEATHER_GRIP,
        );
        for frac in [0.30_f32, 0.68_f32] {
            let wrap_x = x_kashira + (x_tsuba - x_kashira) * frac;
            self.push_world_oriented_rect(
                cam,
                to_world(wrap_x, 0.0),
                0.024,
                grip_ht * 0.96,
                angle_rad,
                accent,
            );
        }
        self.push_world_oriented_rect(
            cam,
            to_world(x_kashira, 0.0),
            0.045,
            grip_ht * 1.12,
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
            tsuba_half_len * 0.55,
            tsuba_half_span * 0.52,
            angle_rad,
            accent,
        );

        // 3. Curved silver-white katana blade + accent spine ridge reaching exact physical `x_tip`.
        self.push_world_curved_blade_poly(
            cam,
            to_world,
            x_blade_start,
            x_mid,
            x_tip,
            slim_ht,
            curve_mid,
            curve_tip,
            ON_SURFACE,
        );
        self.push_world_curved_blade_poly(
            cam,
            to_world,
            x_blade_start + 0.02,
            x_mid,
            (x_tip - 0.10).max(x_blade_start + 0.10),
            slim_ht * 0.44,
            curve_mid - slim_ht * 0.44,
            curve_tip - slim_ht * 0.44,
            accent,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn push_world_curved_blade_poly(
        &mut self,
        cam: Camera2D,
        to_world: impl Fn(f32, f32) -> [f32; 2],
        x0: f32,
        x_mid: f32,
        x_tip: f32,
        ht: f32,
        curve_mid: f32,
        curve_tip: f32,
        color: LinearColor,
    ) {
        let pts = [
            to_world(x0, -ht),
            to_world(x_mid, -ht * 0.90 + curve_mid),
            to_world(x_tip, curve_tip),
            to_world(x_mid, ht * 0.90 + curve_mid),
            to_world(x0, ht),
        ];
        let mut idx = [0_u32; 5];
        for (slot, pt) in idx.iter_mut().zip(pts) {
            *slot = self.push_ndc_vertex(cam.world_to_ndc(pt), color);
        }
        self.push_triangle(idx[0], idx[1], idx[3]);
        self.push_triangle(idx[0], idx[3], idx[4]);
        self.push_triangle(idx[1], idx[2], idx[3]);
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
        let outline = 0.085_f32;
        let broad_ht = (half_thick_m * 1.25).max(0.14);

        // Anchor pommel/grip cleanly outside the runner ball's `#1B1917` rim (`body_r + 0.09`).
        let x_rim = start_offset_m + 0.09;
        let x_tip = start_offset_m + length_m;
        let grip_len = (length_m * 0.18).clamp(0.26, 0.38);
        let x_pommel = x_rim + 0.05;
        let x_guard = (x_pommel + grip_len).min(x_tip - 0.35);
        let grip_cx = f32::midpoint(x_pommel, x_guard);
        let grip_half_len = ((x_guard - x_pommel) * 0.5).max(0.09);
        let grip_ht = 0.076_f32;
        let pommel_r = 0.105_f32;
        let guard_half_len = 0.082_f32;
        let guard_half_span = (broad_ht * 2.25).clamp(0.34, 0.50);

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
        let outline = 0.08_f32;
        let blade_ht = half_thick_m.max(0.09);

        let x_rim = start_offset_m + 0.09;
        let x_tip = start_offset_m + length_m;
        let grip_len = (length_m * 0.17).clamp(0.24, 0.34);
        let x_pommel = x_rim + 0.04;
        let x_guard = (x_pommel + grip_len).min(x_tip - 0.30);
        let grip_cx = f32::midpoint(x_pommel, x_guard);
        let grip_half_len = ((x_guard - x_pommel) * 0.5).max(0.08);
        let grip_ht = 0.068_f32;
        let guard_half_len = 0.065_f32;
        let guard_half_span = (blade_ht * 2.15).clamp(0.24, 0.38);

        let x_blade_start = x_guard + 0.03;
        let blade_len = (x_tip - x_blade_start).max(0.22);

        // 1. Dark ink silhouette.
        self.push_world_circle(
            cam,
            to_world(x_pommel, 0.0),
            0.085 + outline * 0.85,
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
        self.push_world_circle(cam, to_world(x_pommel, 0.0), 0.085, 12, ARENA_BRONZE_GUARD);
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
        let eye_dx = r * 0.30;
        let eye_y = oy - r * 0.04;
        let half_w = r * 0.19;
        let half_h = r * 0.11;
        let slant = r * 0.09;

        // Left sharp inward-slanted eye (outer-top -> inner-bottom).
        let left_outline = [
            [ox - eye_dx - half_w - 0.03, eye_y + half_h + slant + 0.03],
            [ox - eye_dx + half_w + 0.03, eye_y + half_h - slant + 0.03],
            [ox - eye_dx + half_w * 0.72 + 0.03, eye_y - half_h - 0.03],
            [
                ox - eye_dx - half_w * 0.65 - 0.03,
                eye_y - half_h + slant * 0.45 - 0.03,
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
            [ox + eye_dx - half_w - 0.03, eye_y + half_h - slant + 0.03],
            [ox + eye_dx + half_w + 0.03, eye_y + half_h + slant + 0.03],
            [
                ox + eye_dx + half_w * 0.65 + 0.03,
                eye_y - half_h + slant * 0.45 - 0.03,
            ],
            [ox + eye_dx - half_w * 0.72 - 0.03, eye_y - half_h - 0.03],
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
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06],
        '-' | '_' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '#' => [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '%' => [0x19, 0x1A, 0x02, 0x04, 0x08, 0x0B, 0x13],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        _ => [0x00; 7],
    }
}
