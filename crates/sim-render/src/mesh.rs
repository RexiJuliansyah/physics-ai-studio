//! Zero-`unsafe` 2D vector mesh builder for cel-shaded geometry, particles, and crisp HUD glyphs.

use std::f32::consts::TAU;

use crate::camera::Camera2D;
use crate::palette::LinearColor;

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
        let char_count = text.chars().count();
        if char_count == 0 {
            return;
        }
        let step_x = pixel_size * 6.0;
        let total_w = (char_count as f32) * step_x - pixel_size;
        let start_x = center_x_px - total_w * 0.5;
        self.push_screen_text(cam, text, start_x, top_y_px, pixel_size, color, outline);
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
        let step_x = pixel_size * 6.0;
        for (i, ch) in text.chars().enumerate() {
            let glyph = glyph_5x7(ch.to_ascii_uppercase());
            let gx = start_x_px + (i as f32) * step_x;
            if let Some(outline_color) = outline {
                let pad = (pixel_size * 0.35).max(1.5);
                for (row_idx, row_bits) in glyph.iter().enumerate() {
                    for col_idx in 0..5_u8 {
                        if (row_bits >> (4 - col_idx)) & 1 == 1 {
                            let px = gx + f32::from(col_idx) * pixel_size;
                            let py = top_y_px + (row_idx as f32) * pixel_size;
                            self.push_screen_rect(
                                cam,
                                px - pad,
                                py - pad,
                                pixel_size + pad * 2.0,
                                pixel_size + pad * 2.0,
                                outline_color,
                            );
                        }
                    }
                }
            }
            for (row_idx, row_bits) in glyph.iter().enumerate() {
                for col_idx in 0..5_u8 {
                    if (row_bits >> (4 - col_idx)) & 1 == 1 {
                        let px = gx + f32::from(col_idx) * pixel_size;
                        let py = top_y_px + (row_idx as f32) * pixel_size;
                        self.push_screen_rect(cam, px, py, pixel_size, pixel_size, color);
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
