//! Milestone 1 stub tests for `sim-render`.

use sim_core::{SimulationWorld, default_colosseum_match};
use sim_render::{AspectRatio, RenderConfig, validate_snapshot};

#[test]
fn render_config_aspect_dimensions() {
    let wide = RenderConfig::new(AspectRatio::Widescreen16x9);
    assert_eq!(wide.dimensions(), (1920, 1080));
    assert_eq!(wide.fps, 60);

    let shorts = RenderConfig::new(AspectRatio::Vertical9x16);
    assert_eq!(shorts.dimensions(), (1080, 1920));
    assert_eq!(shorts.fps, 60);

    let config = default_colosseum_match(48_209);
    let world = SimulationWorld::try_new(&config).expect("world boots");
    let snap = world.snapshot();
    assert_eq!(validate_snapshot(&snap), 2);
}
