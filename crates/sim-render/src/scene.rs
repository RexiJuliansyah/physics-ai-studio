//! Cel-shaded *Ancient Stone Colosseum* scene builder (`sim-core` snapshot -> 2D triangle mesh).

use std::collections::BTreeMap;
use std::f32::consts::TAU;

use sim_core::{ArenaConfig, BodySnapshot, ContestantConfig, PrefabKind, RenderSnapshot};

use crate::camera::Camera2D;
use crate::fx::{FxState, ParticleKind};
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

    // 6. Active runner bodies & rotating weapons (cel-shaded with dark ink outlines).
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

    // 1. Active weapon blade (ink outline -> steel base -> accent edge).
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
    mesh.push_world_ring(cam, body.position, body_r * 0.62, body_r * 0.82, 24, accent);
    let hi_pos = [
        body.position[0] - body_r * 0.25,
        body.position[1] + body_r * 0.25,
    ];
    mesh.push_world_circle(cam, hi_pos, body_r * 0.26, 16, with_alpha(ON_SURFACE, 0.22));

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

    // Floating manga callouts (`PARRY!`).
    for callout in &fx.callouts {
        let px = cam.world_to_screen_px(callout.pos);
        let size = (cam.width_px.min(cam.height_px) * 0.0055).clamp(4.0, 8.0);
        let color = if callout.is_ko {
            PRIMARY_HOVER
        } else {
            ARENA_IMPACT_SPARK
        };
        mesh.push_screen_text_centered(
            cam,
            &callout.text,
            px[0],
            px[1],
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
    let w = cam.width_px;
    let h = cam.height_px;
    let is_vertical = matches!(cam.aspect, crate::AspectRatio::Vertical9x16);

    // Top HUD header strip.
    let header_h = if is_vertical { 190.0 } else { 88.0 };
    mesh.push_screen_rect(
        cam,
        0.0,
        0.0,
        w,
        header_h,
        with_alpha(SURFACE_ELEVATED, 0.92),
    );
    mesh.push_screen_rect(cam, 0.0, header_h - 2.0, w, 2.0, BORDER_SUBTLE);

    // Contestant HP cards in top HUD.
    let count = snapshot.bodies.len().max(1);
    let pad = 28.0_f32;
    let gap = 20.0_f32;
    let card_w = (w - pad * 2.0 - gap * ((count.saturating_sub(1)) as f32)) / (count as f32);
    let card_y = if is_vertical { 34.0 } else { 14.0 };
    let card_h = if is_vertical { 126.0 } else { 60.0 };

    for (idx, body) in snapshot.bodies.iter().enumerate() {
        let cx = pad + (idx as f32) * (card_w + gap);
        let accent = contestant_map
            .get(body.id.as_str())
            .map_or(PRIMARY, |c| parse_hex_or(&c.weapon.color_hex, PRIMARY));
        let label = contestant_map
            .get(body.id.as_str())
            .map_or(body.id.as_str(), |c| c.weapon.display_name.as_str());

        mesh.push_screen_rect(cam, cx, card_y, card_w, card_h, SURFACE_PANEL);
        mesh.push_screen_rect(cam, cx, card_y, 6.0, card_h, accent);

        let text_px = if is_vertical { 4.0 } else { 2.8 };
        mesh.push_screen_text(
            cam,
            label,
            cx + 18.0,
            card_y + 12.0,
            text_px,
            ON_SURFACE,
            None,
        );

        let hp_ratio = if body.max_hp > 0.0 {
            (body.hp / body.max_hp).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let bar_x = cx + 18.0;
        let bar_y = card_y + card_h - if is_vertical { 40.0 } else { 22.0 };
        let bar_w = (card_w - 36.0).max(20.0);
        let bar_h = if is_vertical { 20.0 } else { 12.0 };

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

        if is_vertical {
            let stat_line = format!("DMG:{:.0}  PARRY:{}", body.current_damage, body.parry_count);
            mesh.push_screen_text(
                cam,
                &stat_line,
                cx + 18.0,
                card_y + 52.0,
                2.8,
                ON_SURFACE_MUTED,
                None,
            );
        }
    }

    // Bottom footer strip (match timer & total clashes).
    let footer_h = if is_vertical { 140.0 } else { 52.0 };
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
    let footer_px = if is_vertical { 4.2 } else { 3.0 };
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
        let banner_h = if is_vertical { 150.0 } else { 120.0 };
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
        let ko_px = if is_vertical { 12.0 } else { 10.0 };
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
