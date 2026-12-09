//! Phase 2 Dioxus desktop workbench placeholder for Rust 2D Physics AI Studio.

use sim_core::{FIXED_DT, PIXELS_PER_METER};
use sim_render::{AspectRatio, RenderConfig};

fn main() {
    let render_cfg = RenderConfig::new(AspectRatio::Widescreen16x9);
    let (width, height) = render_cfg.dimensions();
    println!(
        "sim-studio placeholder (scale={PIXELS_PER_METER} px/m, dt={FIXED_DT:.6}s, default_render={width}x{height}@{}fps)",
        render_cfg.fps
    );
}
