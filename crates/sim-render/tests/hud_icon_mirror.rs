//! Regression tests for the horizontally mirrored HUD weapon icon badges.

#![allow(clippy::indexing_slicing, clippy::cast_precision_loss)]

use sim_core::{WeaponArchetype, default_colosseum_match};
use sim_render::mesh::{MeshBuilder, VERTEX_STRIDE_BYTES};
use sim_render::palette::PRIMARY;
use sim_render::{AspectRatio, Camera2D, RenderConfig};

/// Extracts the `(x, y)` position of every vertex in `mesh` (interleaved `f32` pairs).
fn vertex_positions(mesh: &MeshBuilder) -> Vec<[f32; 2]> {
    let (vertices, _) = mesh.vertex_bytes().as_chunks::<VERTEX_STRIDE_BYTES>();
    vertices
        .iter()
        .map(|chunk| {
            let x = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let y = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            [x, y]
        })
        .collect()
}

/// Every mirrored silhouette must be the **exact** horizontal reflection of its upright twin,
/// otherwise the blade / tsuba / handle components drift apart on the right-hand versus card
/// (regression: a naive local-space `-x` flip rotated the pieces instead of reflecting them).
#[test]
fn mirrored_weapon_icon_is_the_exact_horizontal_reflection() {
    let cfg = default_colosseum_match(48_243);
    let cam = Camera2D::fit_arena(RenderConfig::new(AspectRatio::Vertical9x16), &cfg.arena);
    let size = 64.0_f32;
    let (x, y) = (994.0_f32, 330.0_f32);
    let center_ndc_x = cam.screen_px_to_ndc([x + size * 0.5, y])[0];

    for archetype in [
        WeaponArchetype::HeavyCrush,
        WeaponArchetype::ChargeParry,
        WeaponArchetype::RapidSlash,
        WeaponArchetype::BattleAxe,
        WeaponArchetype::Spear,
        WeaponArchetype::Shield,
        WeaponArchetype::Bow,
        WeaponArchetype::Wand,
    ] {
        let mut upright = MeshBuilder::with_capacity(2048, 4096);
        upright.push_weapon_icon_badge(cam, x, y, size, archetype, PRIMARY, false);
        let mut mirrored = MeshBuilder::with_capacity(2048, 4096);
        mirrored.push_weapon_icon_badge(cam, x, y, size, archetype, PRIMARY, true);

        let upright_pts = vertex_positions(&upright);
        let mirrored_pts = vertex_positions(&mirrored);
        assert!(
            !upright_pts.is_empty(),
            "{archetype:?} badge must draw geometry"
        );
        assert_eq!(
            upright_pts.len(),
            mirrored_pts.len(),
            "{archetype:?} mirrored badge must emit the same vertex count"
        );

        for point in &mirrored_pts {
            let reflected = [2.0 * center_ndc_x - point[0], point[1]];
            let matched = upright_pts.iter().any(|candidate| {
                (candidate[0] - reflected[0]).abs() < 1e-4
                    && (candidate[1] - reflected[1]).abs() < 1e-4
            });
            assert!(
                matched,
                "{archetype:?} mirrored vertex {point:?} has no reflected twin in the upright badge"
            );
        }
    }
}
