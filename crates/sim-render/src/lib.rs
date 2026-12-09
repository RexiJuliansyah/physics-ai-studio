//! Offscreen cel-shaded renderer and FFmpeg export pipeline for Rust 2D Physics AI Studio.
//!
//! Milestone 1 provides the strongly typed render configuration contract and snapshot validator
//! while keeping GPU/WGPU and FFmpeg encoding isolated for Milestones 3 and 4.

use sim_core::RenderSnapshot;

/// Supported output video aspect ratios (60 FPS MP4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AspectRatio {
    /// Standard widescreen 16:9 (`1920x1080`).
    Widescreen16x9,
    /// Vertical Shorts format (`1080x1920`).
    Vertical9x16,
}

/// Configuration for deterministic offscreen rendering and FFmpeg export.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderConfig {
    /// Target video aspect ratio and pixel dimensions.
    pub aspect: AspectRatio,
    /// Fixed output frame rate (locked to `60` FPS).
    pub fps: u32,
}

impl RenderConfig {
    /// Creates a new [`RenderConfig`] locked to 60 FPS for the requested aspect ratio.
    #[must_use]
    pub const fn new(aspect: AspectRatio) -> Self {
        Self { aspect, fps: 60 }
    }

    /// Returns the exact `(width, height)` pixel resolution for this configuration.
    #[must_use]
    pub const fn dimensions(self) -> (u32, u32) {
        match self.aspect {
            AspectRatio::Widescreen16x9 => (1920, 1080),
            AspectRatio::Vertical9x16 => (1080, 1920),
        }
    }
}

/// Inspects a [`RenderSnapshot`] from `sim-core` and returns the count of finite, renderable bodies.
#[must_use]
pub fn validate_snapshot(snapshot: &RenderSnapshot) -> usize {
    snapshot
        .bodies
        .iter()
        .filter(|body| body.position[0].is_finite() && body.position[1].is_finite())
        .count()
}
