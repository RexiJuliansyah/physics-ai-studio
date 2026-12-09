//! Cel-shaded *Ancient Stone Colosseum* scene builder (`sim-core` snapshot -> 2D triangle mesh).

use std::collections::BTreeMap;
use std::f32::consts::{PI, TAU};

use sim_core::{
    ArenaConfig, BodySnapshot, ContestantConfig, PrefabKind, RenderSnapshot, WeaponArchetype,
};

use crate::camera::Camera2D;
use crate::fx::{CalloutKind, FxState, ParticleKind};
use crate::mesh::MeshBuilder;
use crate::palette::{
    ARENA_IMPACT_DUST, ARENA_IMPACT_SPARK, ARENA_INK_OUTLINE, ARENA_IRON_BASE,
    ARENA_IRON_HIGHLIGHT, ARENA_STONE_BASE, ARENA_STONE_LIGHT, ARENA_STONE_SHADOW, BORDER_SUBTLE,
    ERROR, NEUTRAL, ON_SURFACE, ON_SURFACE_MUTED, PRIMARY, PRIMARY_HOVER, SUCCESS,
    SURFACE_ELEVATED, SURFACE_PANEL, TERTIARY, parse_hex_or, with_alpha,
};

const DROP_SHADOW_OFFSET_M: [f32; 2] = [0.22, -0.22];

/// Populates `mesh` with all layered colosseum geometry, cel-shaded entities, FX, and HUD.
pub fn build_scene_mesh(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    arena: &ArenaConfig,
    contestants: &[ContestantConfig],
    snapshot: &RenderSnapshot,
    fx: &FxState,
) {
    mesh.clear();

    let contestant_map: BTreeMap<&str, &ContestantConfig> =
        contestants.iter().map(|c| (c.id.as_str(), c)).collect();
    let prefab_poses: BTreeMap<&str, ([f32; 2], f32)> = snapshot
        .prefabs
        .iter()
        .map(|p| (p.id.as_str(), (p.position, p.rotation_rad)))
        .collect();

    // 1. Colosseum stone floor & architectural rings.
    draw_arena_floor(mesh, cam, arena, &prefab_poses);

    // 2. Persistent floor crack decals from heavy impacts.
    draw_floor_cracks(mesh, cam, fx);

    // 3. Stone spawn pits.
    draw_spawn_pits(mesh, cam, arena, &prefab_poses);

    // 4. Offset 2.5D ground drop shadows (cogs, bodies, weapons).
    draw_drop_shadows(mesh, cam, arena, &prefab_poses, &contestant_map, snapshot);

    // 5. Colosseum outer stone walls & RotatingIronCog hazards.
    draw_arena_walls_and_hazards(mesh, cam, arena, &prefab_poses);

    // 5.5. Semi-transparent 2D weapon arc slash trails (drawn behind balls & blades so ink outlines stay crisp).
    draw_weapon_slash_trails(mesh, cam, &contestant_map, snapshot, fx);

    // 6. Active runner bodies & rotating weapons (cel-shaded with dark ink outlines & @kurok2d eyes).
    for body in &snapshot.bodies {
        if body.eliminated {
            continue;
        }
        let Some(cfg) = contestant_map.get(body.id.as_str()) else {
            continue;
        };
        let is_flashing = fx.hit_flash_by_runner.contains_key(&body.id);
        draw_runner_and_weapon(mesh, cam, body, cfg, is_flashing);
    }

    // 7. Dynamic FX (shock rings, sparks, dust puffs, floating callouts).
    draw_fx_layer(mesh, cam, fx);

    // 8. Clean non-neon HUD bars (top/bottom safe margins) & KO banner.
    draw_hud(mesh, cam, &contestant_map, snapshot, fx);
}

fn draw_arena_floor(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    arena: &ArenaConfig,
    prefab_poses: &BTreeMap<&str, ([f32; 2], f32)>,
) {
    let mut ring_info: Option<([f32; 2], f32, u16)> = None;
    for node in &arena.nodes {
        if let PrefabKind::ColosseumRing {
            outer_radius,
            segments,
            ..
        } = node.prefab
        {
            let pos = prefab_poses
                .get(node.id.as_str())
                .map_or([0.0, 0.0], |(p, _)| *p);
            ring_info = Some((pos, outer_radius, segments));
            break;
        }
    }

    if let Some((center, outer_r, segments)) = ring_info {
        let segs = segments.max(32);
        // Outer ink halo + sunlit warm stone floor.
        mesh.push_world_circle(cam, center, outer_r + 0.18, segs, ARENA_INK_OUTLINE);
        mesh.push_world_circle(cam, center, outer_r, segs, ARENA_STONE_LIGHT);
        // Subtle weathered concentric stone rings for grounded colosseum texture.
        mesh.push_world_ring(
            cam,
            center,
            outer_r * 0.62,
            outer_r * 0.66,
            segs,
            with_alpha(ARENA_STONE_BASE, 0.75),
        );
        mesh.push_world_ring(
            cam,
            center,
            outer_r * 0.30,
            outer_r * 0.33,
            segs,
            with_alpha(ARENA_STONE_BASE, 0.65),
        );

        // Radial stone masonry grout lines.
        let spokes: u16 = 12;
        for i in 0..spokes {
            let angle = (f32::from(i) / f32::from(spokes)) * TAU;
            let (s, c) = angle.sin_cos();
            let a = [
                center[0] + c * (outer_r * 0.33),
                center[1] + s * (outer_r * 0.33),
            ];
            let b = [
                center[0] + c * (outer_r * 0.96),
                center[1] + s * (outer_r * 0.96),
            ];
            mesh.push_world_segment(cam, a, b, 0.05, with_alpha(ARENA_STONE_SHADOW, 0.32));
        }
    } else {
        let hw = arena.width_meters * 0.5;
        let hh = arena.height_meters * 0.5;
        mesh.push_world_oriented_rect(
            cam,
            [0.0, 0.0],
            hw + 0.18,
            hh + 0.18,
            0.0,
            ARENA_INK_OUTLINE,
        );
        mesh.push_world_oriented_rect(cam, [0.0, 0.0], hw, hh, 0.0, ARENA_STONE_LIGHT);
    }
}

fn draw_floor_cracks(mesh: &mut MeshBuilder, cam: Camera2D, fx: &FxState) {
    for crack in &fx.cracks {
        let branches = 4_u8;
        for b in 0..branches {
            let a = crack.angle + f32::from(b) * 1.55;
            let end = [
                crack.pos[0] + a.cos() * crack.scale,
                crack.pos[1] + a.sin() * crack.scale,
            ];
            mesh.push_world_segment(
                cam,
                crack.pos,
                end,
                0.07,
                with_alpha(ARENA_STONE_SHADOW, 0.72),
            );
        }
    }
}

fn draw_spawn_pits(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    arena: &ArenaConfig,
    prefab_poses: &BTreeMap<&str, ([f32; 2], f32)>,
) {
    for node in &arena.nodes {
        if let PrefabKind::StoneSpawnPit { radius, .. } = node.prefab {
            let pos = prefab_poses
                .get(node.id.as_str())
                .map_or([0.0, 0.0], |(p, _)| *p);
            mesh.push_world_circle(cam, pos, radius, 24, with_alpha(ARENA_STONE_SHADOW, 0.55));
            mesh.push_world_ring(cam, pos, radius * 0.80, radius, 24, ARENA_STONE_BASE);
            mesh.push_world_ring(
                cam,
                pos,
                radius * 0.94,
                radius * 1.04,
                24,
                with_alpha(ARENA_INK_OUTLINE, 0.7),
            );
        }
    }
}

fn draw_drop_shadows(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    arena: &ArenaConfig,
    prefab_poses: &BTreeMap<&str, ([f32; 2], f32)>,
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    snapshot: &RenderSnapshot,
) {
    let shadow_color = with_alpha(ARENA_INK_OUTLINE, 0.28);

    for node in &arena.nodes {
        if let PrefabKind::RotatingIronCog { radius, .. } = node.prefab {
            let pos = prefab_poses
                .get(node.id.as_str())
                .map_or([0.0, 0.0], |(p, _)| *p);
            mesh.push_world_circle(
                cam,
                [
                    pos[0] + DROP_SHADOW_OFFSET_M[0],
                    pos[1] + DROP_SHADOW_OFFSET_M[1],
                ],
                radius * 0.96,
                24,
                shadow_color,
            );
        }
    }

    for body in &snapshot.bodies {
        if body.eliminated {
            continue;
        }
        let Some(cfg) = contestant_map.get(body.id.as_str()) else {
            continue;
        };
        let shadow_pos = [
            body.position[0] + DROP_SHADOW_OFFSET_M[0],
            body.position[1] + DROP_SHADOW_OFFSET_M[1],
        ];
        mesh.push_world_circle(cam, shadow_pos, cfg.weapon.body_radius, 24, shadow_color);
        let blade_len = cfg.weapon.weapon_length * body.weapon_scale;
        mesh.push_world_blade(
            cam,
            shadow_pos,
            cfg.weapon.body_radius * 0.85,
            blade_len,
            cfg.weapon.weapon_thickness * 0.55,
            body.weapon_angle,
            shadow_color,
        );
    }
}

fn draw_arena_walls_and_hazards(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    arena: &ArenaConfig,
    prefab_poses: &BTreeMap<&str, ([f32; 2], f32)>,
) {
    for node in &arena.nodes {
        let (pos, rot) = prefab_poses
            .get(node.id.as_str())
            .copied()
            .unwrap_or(([0.0, 0.0], 0.0));
        match node.prefab {
            PrefabKind::ColosseumRing {
                outer_radius,
                wall_thickness,
                segments,
            } => {
                let segs = segments.max(24);
                let inner_r = (outer_radius - wall_thickness).max(1.0);
                // Thick dark ink outline around stone wall.
                mesh.push_world_ring(
                    cam,
                    pos,
                    inner_r - 0.10,
                    outer_radius + 0.14,
                    segs,
                    ARENA_INK_OUTLINE,
                );
                // Weathered stone wall body.
                mesh.push_world_ring(cam, pos, inner_r, outer_radius, segs, ARENA_STONE_SHADOW);
                // Lit top stone bevel.
                mesh.push_world_ring(
                    cam,
                    pos,
                    inner_r + wall_thickness * 0.16,
                    outer_radius - wall_thickness * 0.18,
                    segs,
                    ARENA_STONE_BASE,
                );
            }
            PrefabKind::RotatingIronCog { radius, teeth, .. } => {
                draw_iron_cog(mesh, cam, pos, radius, teeth, rot);
            }
            PrefabKind::StoneSpawnPit { .. } => {}
        }
    }
}

fn draw_iron_cog(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    pos: [f32; 2],
    radius: f32,
    teeth: u8,
    rot: f32,
) {
    let hub_r = radius * 0.72;
    let tooth_count = teeth.max(3);
    let outline_pad = 0.09;

    // 1. Dark ink silhouette for teeth + body.
    for i in 0..tooth_count {
        let angle = rot + (f32::from(i) / f32::from(tooth_count)) * TAU;
        let tooth_center = [
            pos[0] + angle.cos() * (radius * 0.80),
            pos[1] + angle.sin() * (radius * 0.80),
        ];
        mesh.push_world_oriented_rect(
            cam,
            tooth_center,
            radius * 0.25 + outline_pad,
            radius * 0.14 + outline_pad,
            angle,
            ARENA_INK_OUTLINE,
        );
    }
    mesh.push_world_circle(cam, pos, hub_r + outline_pad, 24, ARENA_INK_OUTLINE);

    // 2. Forged iron teeth + wheel fill.
    for i in 0..tooth_count {
        let angle = rot + (f32::from(i) / f32::from(tooth_count)) * TAU;
        let tooth_center = [
            pos[0] + angle.cos() * (radius * 0.80),
            pos[1] + angle.sin() * (radius * 0.80),
        ];
        mesh.push_world_oriented_rect(
            cam,
            tooth_center,
            radius * 0.25,
            radius * 0.13,
            angle,
            ARENA_IRON_BASE,
        );
    }
    mesh.push_world_circle(cam, pos, hub_r, 24, ARENA_IRON_BASE);
    // 3. Cel-shaded iron highlight ring + dark hub axle.
    mesh.push_world_ring(
        cam,
        pos,
        hub_r * 0.56,
        hub_r * 0.80,
        24,
        ARENA_IRON_HIGHLIGHT,
    );
    mesh.push_world_circle(cam, pos, hub_r * 0.30, 16, ARENA_INK_OUTLINE);
    mesh.push_world_circle(cam, pos, hub_r * 0.18, 16, TERTIARY);
}

/// Renders smooth semi-transparent 2D weapon arc slash trails behind each active fighter's blade.
///
/// Uses shortest-arc `(-π, π]` angular interpolation and subdivides fast swings so high angular
/// velocities produce smooth curved ribbons without jagged triangles.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn draw_weapon_slash_trails(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    snapshot: &RenderSnapshot,
    fx: &FxState,
) {
    for body in &snapshot.bodies {
        if body.eliminated {
            continue;
        }
        let Some(cfg) = contestant_map.get(body.id.as_str()) else {
            continue;
        };
        let Some(samples) = fx.weapon_trails.get(&body.id) else {
            continue;
        };
        if samples.len() < 2 {
            continue;
        }

        let accent = parse_hex_or(&cfg.weapon.color_hex, PRIMARY);
        let total_segs = (samples.len() - 1) as f32;
        let inner_r = cfg.weapon.body_radius * 0.92;

        for seg_idx in 0..(samples.len() - 1) {
            let Some(s0) = samples.get(seg_idx) else {
                continue;
            };
            let Some(s1) = samples.get(seg_idx + 1) else {
                continue;
            };
            let delta = shortest_arc_delta(s0.weapon_angle, s1.weapon_angle);
            if delta.abs() < 0.015 {
                continue;
            }

            let outer_r0 =
                cfg.weapon.body_radius * 0.78 + cfg.weapon.weapon_length * s0.weapon_scale;
            let outer_r1 =
                cfg.weapon.body_radius * 0.78 + cfg.weapon.weapon_length * s1.weapon_scale;
            let substeps = ((delta.abs() / 0.14).ceil() as u32).clamp(1, 8);

            for sub in 0..substeps {
                let u0 = (sub as f32) / (substeps as f32);
                let u1 = ((sub + 1) as f32) / (substeps as f32);

                let t0 = ((seg_idx as f32) + u0) / total_segs;
                let t1 = ((seg_idx as f32) + u1) / total_segs;

                let a0 = s0.weapon_angle + delta * u0;
                let a1 = s0.weapon_angle + delta * u1;

                let p0 = [
                    s0.position[0] + (s1.position[0] - s0.position[0]) * u0,
                    s0.position[1] + (s1.position[1] - s0.position[1]) * u0,
                ];
                let p1 = [
                    s0.position[0] + (s1.position[0] - s0.position[0]) * u1,
                    s0.position[1] + (s1.position[1] - s0.position[1]) * u1,
                ];

                let r0 = outer_r0 + (outer_r1 - outer_r0) * u0;
                let r1 = outer_r0 + (outer_r1 - outer_r0) * u1;

                let (sin0, cos0) = a0.sin_cos();
                let (sin1, cos1) = a1.sin_cos();

                let inner0 = [p0[0] + cos0 * inner_r, p0[1] + sin0 * inner_r];
                let outer0 = [p0[0] + cos0 * r0, p0[1] + sin0 * r0];
                let outer1 = [p1[0] + cos1 * r1, p1[1] + sin1 * r1];
                let inner1 = [p1[0] + cos1 * inner_r, p1[1] + sin1 * inner_r];

                // Quadratic fade along tail so leading edge behind blade reads crisp & airy.
                let alpha0 = (t0 * t0) * 0.34;
                let alpha1 = (t1 * t1) * 0.38;

                mesh.push_world_quad_gradient(
                    cam,
                    [inner0, outer0, outer1, inner1],
                    [
                        with_alpha(accent, alpha0 * 0.25),
                        with_alpha(accent, alpha0),
                        with_alpha(accent, alpha1),
                        with_alpha(accent, alpha1 * 0.25),
                    ],
                );

                // Subtle bright outer slash arc rim near the blade tip.
                let rim_r0 = inner_r + (r0 - inner_r) * 0.80;
                let rim_r1 = inner_r + (r1 - inner_r) * 0.80;
                let rim_in0 = [p0[0] + cos0 * rim_r0, p0[1] + sin0 * rim_r0];
                let rim_in1 = [p1[0] + cos1 * rim_r1, p1[1] + sin1 * rim_r1];
                mesh.push_world_quad_gradient(
                    cam,
                    [rim_in0, outer0, outer1, rim_in1],
                    [
                        with_alpha(ON_SURFACE, alpha0 * 0.15),
                        with_alpha(ON_SURFACE, alpha0 * 0.55),
                        with_alpha(ON_SURFACE, alpha1 * 0.55),
                        with_alpha(ON_SURFACE, alpha1 * 0.15),
                    ],
                );
            }
        }
    }
}

/// Computes the signed shortest angular delta from `from_rad` to `to_rad` in `(-π, π]`.
fn shortest_arc_delta(from_rad: f32, to_rad: f32) -> f32 {
    let mut diff = (to_rad - from_rad) % TAU;
    if diff > PI {
        diff -= TAU;
    } else if diff <= -PI {
        diff += TAU;
    }
    diff
}

#[allow(clippy::too_many_lines)]
fn draw_runner_and_weapon(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    body: &BodySnapshot,
    cfg: &ContestantConfig,
    is_flashing: bool,
) {
    let accent = parse_hex_or(&cfg.weapon.color_hex, PRIMARY);
    let body_r = cfg.weapon.body_radius;
    let blade_len = cfg.weapon.weapon_length * body.weapon_scale;
    let blade_half_t = cfg.weapon.weapon_thickness * 0.5;
    let outline_m = 0.09;

    // 1. Archetype-distinct weapon blade silhouette (with clean ChargeParry default fallback).
    match cfg.weapon.archetype {
        WeaponArchetype::RapidSlash => {
            mesh.push_world_katana_blade(
                cam,
                body.position,
                body_r * 0.78,
                blade_len,
                blade_half_t,
                body.weapon_angle,
                accent,
            );
        }
        WeaponArchetype::HeavyCrush => {
            mesh.push_world_greatsword_blade(
                cam,
                body.position,
                body_r * 0.78,
                blade_len,
                blade_half_t,
                body.weapon_angle,
                accent,
            );
        }
        WeaponArchetype::ChargeParry => {
            mesh.push_world_blade(
                cam,
                body.position,
                body_r * 0.72,
                blade_len + outline_m,
                blade_half_t + outline_m,
                body.weapon_angle,
                ARENA_INK_OUTLINE,
            );
            mesh.push_world_blade(
                cam,
                body.position,
                body_r * 0.78,
                blade_len,
                blade_half_t,
                body.weapon_angle,
                ARENA_IRON_HIGHLIGHT,
            );
            mesh.push_world_blade(
                cam,
                body.position,
                body_r * 0.84,
                blade_len * 0.86,
                blade_half_t * 0.45,
                body.weapon_angle,
                accent,
            );
        }
    }

    // 2. Forged dark-steel runner ball with thick manga ink outline.
    mesh.push_world_circle(
        cam,
        body.position,
        body_r + outline_m,
        28,
        ARENA_INK_OUTLINE,
    );
    let fill = if is_flashing {
        ARENA_IMPACT_DUST
    } else {
        SURFACE_PANEL
    };
    mesh.push_world_circle(cam, body.position, body_r, 28, fill);

    // 3. Weapon-color crest ring & directional top-left cel highlight.
    mesh.push_world_ring(cam, body.position, body_r * 0.70, body_r * 0.88, 24, accent);
    let hi_pos = [
        body.position[0] - body_r * 0.24,
        body.position[1] + body_r * 0.26,
    ];
    mesh.push_world_circle(cam, hi_pos, body_r * 0.22, 16, with_alpha(ON_SURFACE, 0.18));

    // 3.5. `@kurok2d`-style sharp white eye silhouettes slightly tracking velocity direction.
    let speed = body.velocity[0].hypot(body.velocity[1]);
    let look_offset = if speed > 0.35 {
        let scale = (body_r * 0.12) / speed;
        [body.velocity[0] * scale, body.velocity[1] * scale]
    } else {
        [0.0, 0.0]
    };
    mesh.push_world_kurok_eyes(cam, body.position, body_r, look_offset);

    // 4. Diegetic mini HP bar directly beneath runner ball.
    let hp_ratio = if body.max_hp > 0.0 {
        (body.hp / body.max_hp).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let bar_center = cam.world_to_screen_px([body.position[0], body.position[1] - body_r - 0.36]);
    let bar_w = cam.meters_to_px(body_r * 2.1).clamp(48.0, 120.0);
    let bar_h = 8.0_f32;
    let bx = bar_center[0] - bar_w * 0.5;
    let by = bar_center[1];
    mesh.push_screen_rect(
        cam,
        bx - 2.0,
        by - 2.0,
        bar_w + 4.0,
        bar_h + 4.0,
        ARENA_INK_OUTLINE,
    );
    mesh.push_screen_rect(cam, bx, by, bar_w, bar_h, NEUTRAL);
    let hp_color = if hp_ratio > 0.45 {
        SUCCESS
    } else if hp_ratio > 0.20 {
        PRIMARY
    } else {
        ERROR
    };
    mesh.push_screen_rect(cam, bx, by, bar_w * hp_ratio, bar_h, hp_color);
}

#[allow(clippy::too_many_lines)]
fn draw_fx_layer(mesh: &mut MeshBuilder, cam: Camera2D, fx: &FxState) {
    // Expanding shock rings.
    for ring in &fx.rings {
        let alpha = (f32::from(ring.ttl) / f32::from(ring.max_ttl.max(1))).clamp(0.0, 1.0);
        let color = if ring.is_gold {
            with_alpha(ARENA_IMPACT_SPARK, alpha * 0.85)
        } else {
            with_alpha(TERTIARY, alpha * 0.85)
        };
        mesh.push_world_ring(
            cam,
            ring.pos,
            (ring.radius - 0.12).max(0.05),
            ring.radius,
            24,
            color,
        );
    }

    // Particles.
    for p in &fx.particles {
        let alpha = (f32::from(p.ttl) / f32::from(p.max_ttl.max(1))).clamp(0.0, 1.0);
        match p.kind {
            ParticleKind::ParrySpark => {
                mesh.push_world_circle(
                    cam,
                    p.pos,
                    p.radius * alpha + 0.04,
                    8,
                    with_alpha(ARENA_INK_OUTLINE, alpha),
                );
                mesh.push_world_circle(
                    cam,
                    p.pos,
                    p.radius * alpha,
                    8,
                    with_alpha(ARENA_IMPACT_SPARK, alpha),
                );
            }
            ParticleKind::ImpactChip => {
                mesh.push_world_circle(
                    cam,
                    p.pos,
                    p.radius * alpha + 0.04,
                    8,
                    with_alpha(ARENA_INK_OUTLINE, alpha),
                );
                mesh.push_world_circle(
                    cam,
                    p.pos,
                    p.radius * alpha,
                    8,
                    with_alpha(TERTIARY, alpha),
                );
            }
            ParticleKind::DustPuff => {
                mesh.push_world_circle(
                    cam,
                    p.pos,
                    p.radius * (1.2 - alpha * 0.4),
                    12,
                    with_alpha(ARENA_IMPACT_DUST, alpha * 0.65),
                );
            }
            ParticleKind::IronSpark => {
                mesh.push_world_circle(
                    cam,
                    p.pos,
                    p.radius * alpha,
                    8,
                    with_alpha(PRIMARY_HOVER, alpha),
                );
            }
        }
    }

    // Floating manga callouts (`PARRY!`, `-18`, `KO!`), clamped cleanly inside the arena band
    // so they never overlap top HUD cards or enter the 9:16 bottom safe zone (`y >= 1498`).
    for callout in &fx.callouts {
        let raw_px = cam.world_to_screen_px(callout.pos);
        let (min_x, max_x, min_y, max_y) = match cam.aspect {
            crate::AspectRatio::Vertical9x16 => (96.0, cam.width_px - 96.0, 460.0, 1345.0),
            crate::AspectRatio::Widescreen16x9 => {
                (110.0, cam.width_px - 110.0, 108.0, cam.height_px - 88.0)
            }
        };
        let cx = raw_px[0].clamp(min_x, max_x);
        let cy = raw_px[1].clamp(min_y, max_y);

        let (size, color) = match callout.kind {
            CalloutKind::Parry => (
                (cam.width_px.min(cam.height_px) * 0.0058).clamp(4.5, 8.0),
                ARENA_IMPACT_SPARK,
            ),
            CalloutKind::Damage => (
                (cam.width_px.min(cam.height_px) * 0.0048).clamp(3.8, 6.5),
                ON_SURFACE,
            ),
            CalloutKind::Ko => (
                (cam.width_px.min(cam.height_px) * 0.0070).clamp(5.5, 9.0),
                PRIMARY_HOVER,
            ),
        };
        mesh.push_screen_text_centered(
            cam,
            &callout.text,
            cx,
            cy,
            size,
            color,
            Some(ARENA_INK_OUTLINE),
        );
    }
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn draw_hud(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    snapshot: &RenderSnapshot,
    fx: &FxState,
) {
    match cam.aspect {
        crate::AspectRatio::Vertical9x16 => {
            draw_hud_shorts_9x16(mesh, cam, contestant_map, snapshot, fx);
        }
        crate::AspectRatio::Widescreen16x9 => {
            draw_hud_widescreen_16x9(mesh, cam, contestant_map, snapshot, fx);
        }
    }
}

/// Renders the 9:16 `YouTube` Shorts Safe-Zone HUD (`1080x1920`) matching `DESIGN.md`:
/// - `y = 0..=200`: Empty top safe margin (~10.4%)
/// - `y = 204..=256`: Centered matchup header (`<LEFT> VS <RIGHT>`)
/// - `y = 286..=436`: 2 flat dark-slate contestant cards side-by-side (accent strip, weapon icon badge,
///   display name, compact passive stats `DMG` / `SPD` / `PARRY`, HP bar; no `ULT` bar in M4.5)
/// - `y = 1404..=1476`: Compact stats pill (`TIME | PARRY | HITS`) directly below the circular arena
/// - `y = 1498..=1920`: 100% unobstructed `#16191E` bottom safe zone (~22%)
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn draw_hud_shorts_9x16(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    snapshot: &RenderSnapshot,
    fx: &FxState,
) {
    let w = cam.width_px;

    // 1. Matchup header (y = 204..=256), auto-scaled to fit cleanly within horizontal margins.
    let header_title = build_matchup_title(contestant_map, snapshot);
    let char_count = header_title.chars().count().max(1) as f32;
    let max_title_w = w - 64.0;
    let title_px = (max_title_w / (char_count * 6.0)).clamp(3.2, 6.2);
    let title_y = 204.0 + (52.0 - title_px * 7.0).max(0.0) * 0.5;
    mesh.push_screen_text_centered(
        cam,
        &header_title,
        w * 0.5,
        title_y,
        title_px,
        PRIMARY_HOVER,
        Some(ARENA_INK_OUTLINE),
    );

    // 2. Side-by-side flat dark-slate contestant HUD cards (y = 286..=436, h = 150).
    let count = snapshot.bodies.len().max(1);
    let margin_x = 36.0_f32;
    let gap = 24.0_f32;
    let card_w = (w - margin_x * 2.0 - gap * ((count.saturating_sub(1)) as f32)) / (count as f32);
    let card_y = 286.0_f32;
    let card_h = 150.0_f32;

    for (idx, body) in snapshot.bodies.iter().enumerate() {
        let cx = margin_x + (idx as f32) * (card_w + gap);
        let cfg = contestant_map.get(body.id.as_str()).copied();
        let accent = cfg.map_or(PRIMARY, |c| parse_hex_or(&c.weapon.color_hex, PRIMARY));
        let label = cfg.map_or(body.id.as_str(), |c| c.weapon.display_name.as_str());
        let archetype = cfg.map_or(WeaponArchetype::ChargeParry, |c| c.weapon.archetype);

        // Card outer border + flat dark-slate surface + vertical left color accent strip.
        mesh.push_screen_rect(
            cam,
            cx - 2.0,
            card_y - 2.0,
            card_w + 4.0,
            card_h + 4.0,
            BORDER_SUBTLE,
        );
        mesh.push_screen_rect(cam, cx, card_y, card_w, card_h, SURFACE_ELEVATED);
        mesh.push_screen_rect(cam, cx, card_y, 10.0, card_h, accent);

        // Procedural weapon icon badge on left side of card.
        let badge_size = 64.0_f32;
        let badge_x = cx + 22.0;
        let badge_y = card_y + (card_h - badge_size) * 0.5;
        mesh.push_screen_rect(
            cam,
            badge_x - 1.0,
            badge_y - 1.0,
            badge_size + 2.0,
            badge_size + 2.0,
            BORDER_SUBTLE,
        );
        mesh.push_screen_rect(cam, badge_x, badge_y, badge_size, badge_size, SURFACE_PANEL);
        mesh.push_weapon_icon_badge(cam, badge_x, badge_y, badge_size, archetype, accent);

        // Text & HP bar region to the right of the icon badge.
        let content_x = badge_x + badge_size + 16.0;
        let content_right = cx + card_w - 18.0;
        let content_w = (content_right - content_x).max(80.0);
        let readout = format_passive_hud_readout(body, cfg, fx);

        // Row 1: Fighter name (left) + right-aligned `DMG <n>` (calmer muted tone for hierarchy).
        let dmg_font_size = 2.6_f32;
        let dmg_w = MeshBuilder::screen_text_width(&readout.dmg_label, dmg_font_size);
        let dmg_x = content_right - dmg_w;
        let name_max_w = (dmg_x - content_x - 12.0).max(60.0);
        let name_chars = label.chars().count().max(1) as f32;
        let name_px = (name_max_w / (name_chars * 6.0)).clamp(2.0, 3.6);
        let row1_y = card_y + 18.0;
        mesh.push_screen_text(cam, label, content_x, row1_y, name_px, ON_SURFACE, None);
        mesh.push_screen_text(
            cam,
            &readout.dmg_label,
            dmg_x,
            row1_y + ((name_px - dmg_font_size) * 7.0 * 0.5).max(0.0),
            dmg_font_size,
            ON_SURFACE_MUTED,
            None,
        );

        // Row 2: Gold-bordered dark `[PASSIVE]` mini badge + live passive value.
        let row2_y = card_y + 56.0;
        let badge_h = 28.0_f32;
        let p_label_px = 1.9_f32;
        let p_label_w = MeshBuilder::screen_text_width("PASSIVE", p_label_px);
        let p_pill_w = p_label_w + 16.0;
        mesh.push_screen_rect(
            cam,
            content_x - 1.5,
            row2_y - 1.5,
            p_pill_w + 3.0,
            badge_h + 3.0,
            PRIMARY,
        );
        mesh.push_screen_rect(cam, content_x, row2_y, p_pill_w, badge_h, SURFACE_PANEL);
        mesh.push_screen_text(
            cam,
            "PASSIVE",
            content_x + 8.0,
            row2_y + (badge_h - p_label_px * 7.0) * 0.5,
            p_label_px,
            PRIMARY,
            None,
        );

        let val_x = content_x + p_pill_w + 12.0;
        let val_max_w = (content_right - val_x).max(40.0);
        let val_chars = readout.passive_value.chars().count().max(1) as f32;
        let val_font_size = (val_max_w / (val_chars * 6.0)).clamp(2.0, 2.7);
        mesh.push_screen_text(
            cam,
            &readout.passive_value,
            val_x,
            row2_y + (badge_h - val_font_size * 7.0) * 0.5,
            val_font_size,
            PRIMARY_HOVER,
            None,
        );

        // Row 3: `HP` label + horizontal HP bar (bar `ULT` intentionally omitted in M4.5).
        let hp_label_px = 2.6_f32;
        let bar_y = card_y + 104.0;
        let bar_h = 22.0_f32;
        mesh.push_screen_text(
            cam,
            "HP",
            content_x,
            bar_y + (bar_h - hp_label_px * 7.0) * 0.5,
            hp_label_px,
            SUCCESS,
            None,
        );
        let bar_x = content_x + 42.0;
        let bar_w = (content_w - 42.0).max(40.0);
        let hp_ratio = if body.max_hp > 0.0 {
            (body.hp / body.max_hp).clamp(0.0, 1.0)
        } else {
            0.0
        };
        mesh.push_screen_rect(
            cam,
            bar_x - 2.0,
            bar_y - 2.0,
            bar_w + 4.0,
            bar_h + 4.0,
            ARENA_INK_OUTLINE,
        );
        mesh.push_screen_rect(cam, bar_x, bar_y, bar_w, bar_h, NEUTRAL);
        let fill_color = if body.eliminated {
            ERROR
        } else if hp_ratio > 0.45 {
            SUCCESS
        } else if hp_ratio > 0.20 {
            PRIMARY
        } else {
            ERROR
        };
        mesh.push_screen_rect(cam, bar_x, bar_y, bar_w * hp_ratio, bar_h, fill_color);
    }

    // 3. Compact stats pill directly below the circular arena (`y = 1404..=1476`),
    // leaving `y = 1498..=1920` (22%) completely clean for YouTube Shorts UI overlays.
    let pill_w = 720.0_f32;
    let pill_h = 72.0_f32;
    let pill_x = (w - pill_w) * 0.5;
    let pill_y = 1404.0_f32;
    mesh.push_screen_rect(
        cam,
        pill_x - 2.0,
        pill_y - 2.0,
        pill_w + 4.0,
        pill_h + 4.0,
        BORDER_SUBTLE,
    );
    mesh.push_screen_rect(cam, pill_x, pill_y, pill_w, pill_h, SURFACE_ELEVATED);

    let pill_text = format!(
        "TIME {:.1}S   PARRY {}   HITS {}",
        snapshot.elapsed_secs, snapshot.stats.total_parries, snapshot.stats.total_impacts
    );
    let pill_text_size = 3.8_f32;
    mesh.push_screen_text_centered(
        cam,
        &pill_text,
        w * 0.5,
        pill_y + (pill_h - pill_text_size * 7.0) * 0.5,
        pill_text_size,
        ON_SURFACE,
        None,
    );

    // 4. KO victory banner centered over the circular arena (`y ≈ 916`).
    if let Some(banner) = &fx.ko_banner {
        let banner_h = 146.0_f32;
        let by = cam.screen_center_px[1] - banner_h * 0.5;
        mesh.push_screen_rect(
            cam,
            0.0,
            by,
            w,
            banner_h,
            with_alpha(ARENA_INK_OUTLINE, 0.78),
        );
        mesh.push_screen_rect(cam, 0.0, by, w, 4.0, PRIMARY);
        mesh.push_screen_rect(cam, 0.0, by + banner_h - 4.0, w, 4.0, PRIMARY);
        let ko_px = 12.0_f32;
        mesh.push_screen_text_centered(
            cam,
            banner,
            w * 0.5,
            by + (banner_h - ko_px * 7.0) * 0.5,
            ko_px,
            PRIMARY_HOVER,
            Some(ARENA_INK_OUTLINE),
        );
    }
}

/// Renders the clean widescreen `16:9` HUD (`1920x1080`) with zero arena/HUD overlap.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn draw_hud_widescreen_16x9(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    snapshot: &RenderSnapshot,
    fx: &FxState,
) {
    let w = cam.width_px;
    let h = cam.height_px;

    // Top HUD header strip.
    let header_h = 96.0_f32;
    mesh.push_screen_rect(
        cam,
        0.0,
        0.0,
        w,
        header_h,
        with_alpha(SURFACE_ELEVATED, 0.92),
    );
    mesh.push_screen_rect(cam, 0.0, header_h - 2.0, w, 2.0, BORDER_SUBTLE);

    // Contestant HP cards in top HUD (3-row anatomy matching 9:16: Name + DMG, [PASSIVE] badge, HP bar).
    let count = snapshot.bodies.len().max(1);
    let pad = 28.0_f32;
    let gap = 20.0_f32;
    let card_w = (w - pad * 2.0 - gap * ((count.saturating_sub(1)) as f32)) / (count as f32);
    let card_y = 10.0_f32;
    let card_h = 74.0_f32;

    for (idx, body) in snapshot.bodies.iter().enumerate() {
        let cx = pad + (idx as f32) * (card_w + gap);
        let cfg = contestant_map.get(body.id.as_str()).copied();
        let accent = cfg.map_or(PRIMARY, |c| parse_hex_or(&c.weapon.color_hex, PRIMARY));
        let label = cfg.map_or(body.id.as_str(), |c| c.weapon.display_name.as_str());
        let archetype = cfg.map_or(WeaponArchetype::ChargeParry, |c| c.weapon.archetype);

        mesh.push_screen_rect(cam, cx, card_y, card_w, card_h, SURFACE_PANEL);
        mesh.push_screen_rect(cam, cx, card_y, 6.0, card_h, accent);

        let badge_size = 52.0_f32;
        let badge_x = cx + 14.0;
        let badge_y = card_y + (card_h - badge_size) * 0.5;
        mesh.push_weapon_icon_badge(cam, badge_x, badge_y, badge_size, archetype, accent);

        let content_x = badge_x + badge_size + 14.0;
        let content_right = cx + card_w - 16.0;
        let readout = format_passive_hud_readout(body, cfg, fx);

        // Row 1: Weapon name (left) + right-aligned `DMG <n>`.
        let dmg_font_size = 2.2_f32;
        let dmg_w = MeshBuilder::screen_text_width(&readout.dmg_label, dmg_font_size);
        let dmg_x = content_right - dmg_w;
        mesh.push_screen_text(cam, label, content_x, card_y + 6.0, 2.4, ON_SURFACE, None);
        mesh.push_screen_text(
            cam,
            &readout.dmg_label,
            dmg_x,
            card_y + 7.0,
            dmg_font_size,
            ON_SURFACE_MUTED,
            None,
        );

        // Row 2: Gold-bordered `[PASSIVE]` badge + live value.
        let row2_y = card_y + 28.0;
        let p_h = 18.0_f32;
        let p_px = 1.4_f32;
        let p_w = MeshBuilder::screen_text_width("PASSIVE", p_px) + 12.0;
        mesh.push_screen_rect(
            cam,
            content_x - 1.0,
            row2_y - 1.0,
            p_w + 2.0,
            p_h + 2.0,
            PRIMARY,
        );
        mesh.push_screen_rect(cam, content_x, row2_y, p_w, p_h, SURFACE_ELEVATED);
        mesh.push_screen_text(
            cam,
            "PASSIVE",
            content_x + 6.0,
            row2_y + (p_h - p_px * 7.0) * 0.5,
            p_px,
            PRIMARY,
            None,
        );
        let val_px = 1.8_f32;
        mesh.push_screen_text(
            cam,
            &readout.passive_value,
            content_x + p_w + 10.0,
            row2_y + (p_h - val_px * 7.0) * 0.5,
            val_px,
            PRIMARY_HOVER,
            None,
        );

        // Row 3: `HP` label + horizontal HP bar.
        let hp_ratio = if body.max_hp > 0.0 {
            (body.hp / body.max_hp).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let bar_y = card_y + 54.0;
        let bar_h = 12.0_f32;
        let hp_px = 1.6_f32;
        mesh.push_screen_text(
            cam,
            "HP",
            content_x,
            bar_y + (bar_h - hp_px * 7.0) * 0.5,
            hp_px,
            SUCCESS,
            None,
        );
        let bar_x = content_x + 28.0;
        let bar_w = (content_right - bar_x).max(20.0);

        mesh.push_screen_rect(cam, bar_x, bar_y, bar_w, bar_h, NEUTRAL);
        let fill_color = if body.eliminated {
            ERROR
        } else if hp_ratio > 0.45 {
            SUCCESS
        } else if hp_ratio > 0.20 {
            PRIMARY
        } else {
            ERROR
        };
        mesh.push_screen_rect(cam, bar_x, bar_y, bar_w * hp_ratio, bar_h, fill_color);
    }

    // Bottom footer strip (match timer & total clashes).
    let footer_h = 52.0_f32;
    let fy = h - footer_h;
    mesh.push_screen_rect(
        cam,
        0.0,
        fy,
        w,
        footer_h,
        with_alpha(SURFACE_ELEVATED, 0.92),
    );
    mesh.push_screen_rect(cam, 0.0, fy, w, 2.0, BORDER_SUBTLE);

    let footer_text = format!(
        "TIME {:.1}S   PARRY {}   HITS {}",
        snapshot.elapsed_secs, snapshot.stats.total_parries, snapshot.stats.total_impacts
    );
    let footer_px = 3.0_f32;
    mesh.push_screen_text_centered(
        cam,
        &footer_text,
        w * 0.5,
        fy + (footer_h - footer_px * 7.0) * 0.5,
        footer_px,
        ON_SURFACE,
        None,
    );

    // KO victory banner when match finishes.
    if let Some(banner) = &fx.ko_banner {
        let banner_h = 120.0_f32;
        let by = (h - banner_h) * 0.5;
        mesh.push_screen_rect(
            cam,
            0.0,
            by,
            w,
            banner_h,
            with_alpha(ARENA_INK_OUTLINE, 0.78),
        );
        mesh.push_screen_rect(cam, 0.0, by, w, 4.0, PRIMARY);
        mesh.push_screen_rect(cam, 0.0, by + banner_h - 4.0, w, 4.0, PRIMARY);
        let ko_px = 10.0_f32;
        mesh.push_screen_text_centered(
            cam,
            banner,
            w * 0.5,
            by + (banner_h - ko_px * 7.0) * 0.5,
            ko_px,
            PRIMARY_HOVER,
            Some(ARENA_INK_OUTLINE),
        );
    }
}

fn build_matchup_title(
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    snapshot: &RenderSnapshot,
) -> String {
    let names: Vec<String> = snapshot
        .bodies
        .iter()
        .map(|b| {
            contestant_map
                .get(b.id.as_str())
                .map_or(b.id.as_str(), |c| c.weapon.display_name.as_str())
                .to_ascii_uppercase()
        })
        .collect();
    match names.as_slice() {
        [first, second, ..] => format!("{first} VS {second}"),
        [first] => first.clone(),
        [] => String::from("COLOSSEUM DUEL"),
    }
}

/// Formatted fighter HUD strings for Row 1 (`DMG <n>`) and Row 2 (`[PASSIVE]` live value).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PassiveHudReadout {
    /// Right-aligned Row 1 damage label (e.g., `"DMG 14"`).
    pub dmg_label: String,
    /// Row 2 live passive value displayed next to the `[PASSIVE]` badge (e.g., `"SPIN 1.8X"`, `"+10 DMG"`).
    pub passive_value: String,
}

/// Computes deterministic HUD passive labels anchored to tick-0 / `ContestantConfig` baselines
/// so tick 0 always begins at `SPIN 1.0X`, `+0 DMG`, or `REACH 1.0X`.
#[must_use]
pub fn format_passive_hud_readout(
    body: &BodySnapshot,
    cfg: Option<&ContestantConfig>,
    fx: &FxState,
) -> PassiveHudReadout {
    let dmg = body.current_damage.round().max(0.0);
    let dmg_label = format!("DMG {dmg:.0}");

    let baseline = fx.runner_baselines.get(&body.id);
    let initial_damage = baseline.map_or_else(
        || cfg.map_or(body.current_damage, |c| c.weapon.base_damage),
        |b| b.initial_damage,
    );
    let initial_scale = baseline
        .map_or(1.0_f32, |b| b.initial_weapon_scale)
        .max(0.01);
    let initial_spin = cfg
        .map(|c| c.weapon.initial_angular_velocity.abs())
        .filter(|v| *v > 0.1)
        .or_else(|| baseline.and_then(|b| b.initial_spin_speed))
        .filter(|v| *v > 0.1)
        .unwrap_or(10.0);

    let archetype = cfg.map_or(WeaponArchetype::ChargeParry, |c| c.weapon.archetype);
    let passive_value = match archetype {
        WeaponArchetype::RapidSlash => {
            let live_spin = baseline
                .and_then(|b| b.live_spin_speed)
                .unwrap_or(initial_spin);
            let spin_ratio = (live_spin / initial_spin).clamp(1.0, 9.9);
            format!("SPIN {spin_ratio:.1}X")
        }
        WeaponArchetype::HeavyCrush => {
            let bonus_dmg = (body.current_damage - initial_damage).max(0.0).round();
            format!("+{bonus_dmg:.0} DMG")
        }
        WeaponArchetype::ChargeParry => {
            let scale_ratio = (body.weapon_scale / initial_scale).clamp(1.0, 9.9);
            if scale_ratio > 1.04 {
                format!("REACH {scale_ratio:.1}X")
            } else {
                let bonus_dmg = (body.current_damage - initial_damage).max(0.0).round();
                format!("+{bonus_dmg:.0} DMG")
            }
        }
    };

    PassiveHudReadout {
        dmg_label,
        passive_value,
    }
}
