//! Cel-shaded *Ancient Stone Colosseum* scene builder (`sim-core` snapshot -> 2D triangle mesh).

use std::collections::BTreeMap;
use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_4, PI, TAU};

use sim_core::{
    ArenaConfig, BOSS_TEAM_ID, BodySnapshot, ContestantConfig, FighterRole, PrefabKind,
    ProjectileKind, RAIDER_TEAM_ID, RenderSnapshot, SignatureEffectSnapshot, SignatureKind,
    SignaturePhase, WeaponArchetype, chamfered_square_inner_params,
    chamfered_square_world_vertices,
};

use crate::RenderTheme;
use crate::camera::Camera2D;
use crate::fx::{CalloutKind, FxState, ParticleKind, format_ultimate_banner_lines_for_mode};
use crate::mesh::MeshBuilder;
use crate::palette::{
    ARENA_IMPACT_DUST, ARENA_IMPACT_SPARK, ARENA_INK_OUTLINE, ARENA_IRON_BASE,
    ARENA_IRON_HIGHLIGHT, ARENA_STONE_BASE, ARENA_STONE_LIGHT, ARENA_STONE_SHADOW, BADGE_ELIM_RED,
    BADGE_WIN_GREEN, BG_SANDSTONE_DARK, BG_SANDSTONE_LIGHT, BG_SANDSTONE_MED, BORDER_SUBTLE,
    BRONZE_BORDER, ERROR, GOLD_ACCENT, HEAL_POPUP_GREEN, HP_PILL_BG, HP_PILL_BORDER,
    HP_TEXT_HEALTHY, HP_TEXT_LOW, HP_TEXT_MID, HUD_BRONZE_DARK, HUD_BRONZE_LIGHT, HUD_BRONZE_MID,
    HUD_DIVIDER, HUD_HP_AMBER_HIGHLIGHT, HUD_HP_HIGHLIGHT, HUD_HP_RED_HIGHLIGHT,
    HUD_PARCHMENT_INNER_RULE, HUD_PARCHMENT_LIGHT, HUD_PARCHMENT_SHADE, HUD_PASSIVE_BG,
    HUD_PASSIVE_BG_SHADE, HUD_TEAM_LEFT_BLUE, HUD_TEAM_RIGHT_CRIMSON, HUD_TRACK_STONE,
    HUD_TRACK_STONE_SHADE, HUD_ULT_FILL_BASE, HUD_ULT_HIGHLIGHT, HUD_ULT_TIP_GLOW,
    IMPACT_FLASH_IVORY, LinearColor, NEUTRAL, ON_SURFACE, ON_SURFACE_MUTED, ORB_CORE_BLACK,
    OrbPalette, PARCHMENT_SHADOW, PRIMARY, PRIMARY_HOVER, SAFE_ZONE_WARM_DARK, SANDSTONE_MORTAR,
    SANDSTONE_WARM_MID, SUCCESS, SURFACE_ELEVATED, SURFACE_PANEL, TERTIARY, TEXT_CREAM_LIGHT,
    TEXT_DARK_CHARCOAL, orb_palette_for_weapon, resolve_contestant_orb_palettes, with_alpha,
};

const DROP_SHADOW_OFFSET_M: [f32; 2] = [0.22, -0.22];

/// Render-only visual length multiplier for `WeaponArchetype::RapidSlash` (`demon_katana`) so the
/// slender curved blade reads unmistakably as a katana instead of a dagger (`sim-core` hitbox unchanged).
pub const KATANA_VISUAL_LENGTH_SCALE: f32 = 1.20;

/// Returns `true` when this match should render using the Boss Raid layout (full-width Boss HP
/// bar at top + 2–4 mini Raider Squad cards at bottom).
///
/// 1v1 matches (`contestants.len() <= 2` and no [`FighterRole::RaidBoss`]) always return `false`
/// so Season 1/2 1v1 rendering stays 100% unchanged.
#[must_use]
pub fn is_raid_layout(contestants: &[ContestantConfig], snapshot: &RenderSnapshot) -> bool {
    contestants.len() > 2
        || snapshot.bodies.len() > 2
        || contestants.iter().any(|c| c.role == FighterRole::RaidBoss)
        || snapshot
            .bodies
            .iter()
            .any(|b| b.role == FighterRole::RaidBoss)
}

fn is_raid_layout_map(
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    snapshot: &RenderSnapshot,
) -> bool {
    contestant_map.len() > 2
        || snapshot.bodies.len() > 2
        || contestant_map
            .values()
            .any(|c| c.role == FighterRole::RaidBoss)
        || snapshot
            .bodies
            .iter()
            .any(|b| b.role == FighterRole::RaidBoss)
}

fn effective_body_radius(body: &BodySnapshot, cfg: &ContestantConfig) -> f32 {
    if body.body_radius.is_finite() && body.body_radius > 0.0 {
        body.body_radius
    } else {
        cfg.weapon.body_radius
    }
}

fn body_size_ratio(body: &BodySnapshot, cfg: &ContestantConfig) -> f32 {
    let body_r = effective_body_radius(body, cfg);
    if (body_r - cfg.weapon.body_radius).abs() < 1e-4 {
        1.0
    } else {
        (body_r / cfg.weapon.body_radius.max(0.1)).clamp(0.60, 2.0)
    }
}

fn effective_base_weapon_length(body: &BodySnapshot, cfg: &ContestantConfig) -> f32 {
    let ratio = body_size_ratio(body, cfg);
    if (ratio - 1.0).abs() < 1e-4 {
        cfg.weapon.weapon_length
    } else {
        cfg.weapon.weapon_length * ratio.powf(0.45)
    }
}

fn orb_ink_outline_m(is_boss: bool, size_ratio: f32) -> f32 {
    if is_boss {
        // 1.33x bolder dark ink outline for commanding Giant Boss silhouette.
        0.12
    } else if size_ratio < 0.95 {
        (0.09 * size_ratio).max(0.072)
    } else {
        0.09
    }
}

/// Returns the rendered weapon length in world meters (leaves `sim-core` physics hitboxes untouched).
#[must_use]
pub fn weapon_visual_length(
    archetype: WeaponArchetype,
    weapon_length: f32,
    weapon_scale: f32,
) -> f32 {
    let base = weapon_length * weapon_scale;
    match archetype {
        WeaponArchetype::RapidSlash => base * KATANA_VISUAL_LENGTH_SCALE,
        _ => base,
    }
}

/// Returns the rendered weapon half-thickness in world meters, scaling proportionally with
/// `weapon_scale` for giant-scale archetypes (`HeavyCrush` & `Shield`) to match `sim-core`.
#[must_use]
pub fn weapon_visual_half_thickness(
    archetype: WeaponArchetype,
    weapon_thickness: f32,
    weapon_scale: f32,
) -> f32 {
    let scale = if matches!(
        archetype,
        WeaponArchetype::HeavyCrush | WeaponArchetype::Shield
    ) {
        weapon_scale.clamp(0.5, 2.5)
    } else {
        1.0
    };
    weapon_thickness * 0.5 * scale
}

/// Two-line Ultimate banner `[width, height]` in the 9:16 Shorts layout.
pub const ULTIMATE_BANNER_9X16_SIZE: [f32; 2] = [268.0, 60.0];
/// Two-line Ultimate banner `[width, height]` in the 16:9 widescreen layout.
pub const ULTIMATE_BANNER_16X9_SIZE: [f32; 2] = [360.0, 42.0];
/// Top edge of the 9:16 banner directly beneath the 172 px HUD cards.
pub const ULTIMATE_BANNER_Y_9X16: f32 = 452.0;
/// Top edge of the 16:9 banner directly beneath the 114 px top header.
pub const ULTIMATE_BANNER_Y_16X9: f32 = 120.0;
/// Outer horizontal HUD margin for the 9:16 Shorts layout (`52 px` / ~`4.8%` per side for 19.5:9–20:9 mobile center-crop safety).
pub const SHORTS_HUD_MARGIN_X: f32 = 52.0;
/// Gap between the two 9:16 HUD cards.
pub const SHORTS_HUD_CARD_GAP: f32 = 24.0;
/// Outer horizontal HUD padding for the 16:9 layout.
pub const WIDESCREEN_HUD_PAD: f32 = 28.0;
/// Gap between the two 16:9 HUD cards.
pub const WIDESCREEN_HUD_CARD_GAP: f32 = 20.0;
/// Default display duration for the opening retention hook callout banner (`1.5 s`).
pub const DEFAULT_HOOK_CALLOUT_DURATION_SECS: f32 = 1.5;
/// Smooth fade-out tail duration at the end of the hook callout (`0.25 s`: `1.25 s .. 1.50 s`).
pub const HOOK_CALLOUT_FADE_OUT_SECS: f32 = 0.25;

/// Optional opening on-screen retention hook callout banner (e.g. `"PICK YOUR WINNER!"`).
///
/// Driven by output video time `output_t_secs = (frame_idx - start_tick) / 60.0` so pre-contact
/// trimming never prematurely ages or hides the banner.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HookCalloutOverlay<'a> {
    /// Callout headline text rendered inside the parchment-gold plaque.
    pub text: &'a str,
    /// Elapsed output video time in seconds (`>= 0.0`).
    pub output_t_secs: f32,
    /// Total visible duration in output seconds (default [`DEFAULT_HOOK_CALLOUT_DURATION_SECS`]).
    pub duration_secs: f32,
}

/// Computes the opacity (`0.0..=1.0`) of an opening hook callout at `output_t_secs`.
///
/// Holds solid `1.0` for `0.0 ..= (duration - 0.25) s`, fades smoothly to `0.0` over the final
/// `0.25 s`, and returns `0.0` for `output_t_secs >= duration_secs` or non-finite inputs.
#[must_use]
pub fn hook_callout_alpha(output_t_secs: f32, duration_secs: f32) -> f32 {
    if !output_t_secs.is_finite()
        || !duration_secs.is_finite()
        || duration_secs <= 0.0
        || output_t_secs < 0.0
        || output_t_secs >= duration_secs
    {
        return 0.0;
    }
    let fade_dur = HOOK_CALLOUT_FADE_OUT_SECS.min(duration_secs);
    let fade_start = (duration_secs - fade_dur).max(0.0);
    if output_t_secs <= fade_start || fade_dur <= 0.0 {
        1.0
    } else {
        ((duration_secs - output_t_secs) / fade_dur).clamp(0.0, 1.0)
    }
}

/// Returns the centered `[x, y, width, height]` screen-space rectangle of the opening hook callout
/// plaque for the active aspect ratio.
///
/// In `9:16` Shorts (`1080x1920`), places a wide `640x64` plaque at `x = 220..860`, `y = 532..596`,
/// cleanly below the Ultimate banners (`y <= 515`), far above the central cog (`y ≈ 816..1016`),
/// and strictly clear of the right `YouTube` Shorts action column (`x >= 910`) and bottom safe zone.
#[must_use]
pub fn hook_callout_rect(cam: Camera2D) -> [f32; 4] {
    match cam.aspect {
        crate::AspectRatio::Vertical9x16 => {
            let w = 640.0_f32.min(cam.width_px - 120.0);
            let h = 64.0_f32;
            let x = (cam.width_px - w) * 0.5;
            let y = 532.0_f32;
            [x, y, w, h]
        }
        crate::AspectRatio::Widescreen16x9 => {
            let w = 560.0_f32.min(cam.width_px - 240.0);
            let h = 52.0_f32;
            let x = (cam.width_px - w) * 0.5;
            let y = 126.0_f32;
            [x, y, w, h]
        }
    }
}

/// Screen-space rectangle of a two-line Ultimate banner beneath one HUD card.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UltimateBannerRect {
    /// Left edge in screen pixels.
    pub x: f32,
    /// Top edge in screen pixels.
    pub y: f32,
    /// Banner width in pixels.
    pub w: f32,
    /// Banner height in pixels.
    pub h: f32,
    /// `true` when the banner hugs the right screen edge (right-hand fighter).
    pub align_right: bool,
}

/// Computes the deterministic two-line Ultimate banner rectangle for one fighter.
///
/// Left-hand banners align flush with the card's outer edge, right-hand banners align flush
/// with the card's inner screen edge, and middle banners (3+ fighters) center under their card.
#[must_use]
pub fn ultimate_banner_rect(
    cam: Camera2D,
    card_x: f32,
    card_w: f32,
    idx: usize,
    count: usize,
) -> UltimateBannerRect {
    let (banner_w, banner_h, y) = match cam.aspect {
        crate::AspectRatio::Vertical9x16 => (
            ULTIMATE_BANNER_9X16_SIZE[0],
            ULTIMATE_BANNER_9X16_SIZE[1],
            ULTIMATE_BANNER_Y_9X16,
        ),
        crate::AspectRatio::Widescreen16x9 => (
            ULTIMATE_BANNER_16X9_SIZE[0],
            ULTIMATE_BANNER_16X9_SIZE[1],
            ULTIMATE_BANNER_Y_16X9,
        ),
    };
    let w = banner_w.min(card_w);
    let align_right = count > 1 && idx + 1 == count;
    let x = if align_right {
        card_x + card_w - w
    } else if idx == 0 {
        card_x
    } else {
        card_x + (card_w - w) * 0.5
    };
    UltimateBannerRect {
        x,
        y,
        w,
        h: banner_h,
        align_right,
    }
}

/// Symmetric screen-space layout of one contestant HUD card.
///
/// The right-hand fighter's card is mirrored: its weapon icon box hugs the outer (right)
/// accent strip while the text/bar block stays on the left, with identical block width and
/// margins as the left-hand card.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HudCardLayout {
    /// Card left edge in screen pixels.
    pub card_x: f32,
    /// Card top edge in screen pixels.
    pub card_y: f32,
    /// Card width in pixels.
    pub card_w: f32,
    /// Card height in pixels.
    pub card_h: f32,
    /// Contestant accent strip left edge in screen pixels (outer screen edge).
    pub accent_x: f32,
    /// Contestant accent strip width in pixels.
    pub accent_w: f32,
    /// Weapon icon box left edge in screen pixels.
    pub badge_x: f32,
    /// Weapon icon box top edge in screen pixels.
    pub badge_y: f32,
    /// Weapon icon box edge length in pixels.
    pub badge_size: f32,
    /// Text/bar block left edge in screen pixels.
    pub content_left: f32,
    /// Text/bar block right edge in screen pixels.
    pub content_right: f32,
    /// `true` when this is the right-hand card (accent + icon hug the right screen edge).
    pub align_right: bool,
}

impl HudCardLayout {
    /// Width of the text/bar block in pixels (identical for the mirrored left/right cards).
    #[must_use]
    pub fn content_w(&self) -> f32 {
        self.content_right - self.content_left
    }
}

/// Computes the deterministic mirrored layout of the HUD card at `idx`.
///
/// The left card draws `accent → icon → text/bar`; the right card mirrors that order to
/// `text/bar → icon → accent`, with the same block width, inner padding, and Row 1 `DMG`
/// breathing room so long fighter names can never collide with the icon box.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn hud_card_layout(
    cam: Camera2D,
    card_x: f32,
    card_w: f32,
    card_y: f32,
    card_h: f32,
    idx: usize,
    count: usize,
) -> HudCardLayout {
    let (accent_w, badge_size, badge_inset, badge_gap, text_edge) = match cam.aspect {
        crate::AspectRatio::Vertical9x16 => (10.0_f32, 64.0_f32, 22.0_f32, 16.0_f32, 18.0_f32),
        crate::AspectRatio::Widescreen16x9 => (6.0_f32, 52.0_f32, 14.0_f32, 14.0_f32, 16.0_f32),
    };
    let align_right = count > 1 && idx + 1 == count;
    let badge_x = if align_right {
        card_x + card_w - badge_inset - badge_size
    } else {
        card_x + badge_inset
    };
    let (content_left, content_right) = if align_right {
        (card_x + text_edge, badge_x - badge_gap)
    } else {
        (
            badge_x + badge_size + badge_gap,
            card_x + card_w - text_edge,
        )
    };
    HudCardLayout {
        card_x,
        card_y,
        card_w,
        card_h,
        accent_x: if align_right {
            card_x + card_w - accent_w
        } else {
            card_x
        },
        accent_w,
        badge_x,
        badge_y: card_y + (card_h - badge_size) * 0.5,
        badge_size,
        content_left,
        content_right,
        align_right,
    }
}

/// Populates `mesh` with all layered colosseum geometry, cel-shaded entities, FX, and HUD.
pub fn build_scene_mesh(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    arena: &ArenaConfig,
    contestants: &[ContestantConfig],
    snapshot: &RenderSnapshot,
    fx: &FxState,
) {
    build_scene_mesh_with_theme_and_banner(
        mesh,
        cam,
        arena,
        contestants,
        snapshot,
        fx,
        RenderTheme::default_for_aspect(cam.aspect),
        None,
    );
}

/// Populates `mesh` with all layered colosseum geometry, FX, HUD, and an optional 16:9 top
/// tournament banner strip (e.g., `"SEASON 1 CHAMPIONSHIP - GRAND FINAL - GAME 2 (1-0)"`).
pub fn build_scene_mesh_with_banner(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    arena: &ArenaConfig,
    contestants: &[ContestantConfig],
    snapshot: &RenderSnapshot,
    fx: &FxState,
    match_banner: Option<&str>,
) {
    let theme = if cam.aspect == crate::AspectRatio::Widescreen16x9 && match_banner.is_some() {
        RenderTheme::Colosseum
    } else {
        RenderTheme::default_for_aspect(cam.aspect)
    };
    build_scene_mesh_with_theme_and_banner(
        mesh,
        cam,
        arena,
        contestants,
        snapshot,
        fx,
        theme,
        match_banner,
    );
}

/// Populates `mesh` with all layered colosseum geometry, FX, HUD, explicit [`RenderTheme`],
/// and optional top tournament banner strip.
#[allow(clippy::too_many_arguments)]
pub fn build_scene_mesh_with_theme_and_banner(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    arena: &ArenaConfig,
    contestants: &[ContestantConfig],
    snapshot: &RenderSnapshot,
    fx: &FxState,
    theme: RenderTheme,
    match_banner: Option<&str>,
) {
    build_scene_mesh_with_overlays(
        mesh,
        cam,
        arena,
        contestants,
        snapshot,
        fx,
        theme,
        match_banner,
        None,
    );
}

/// Populates `mesh` with all layered colosseum geometry, FX, HUD, explicit [`RenderTheme`],
/// optional top tournament banner strip, and optional opening [`HookCalloutOverlay`].
#[allow(clippy::too_many_arguments)]
pub fn build_scene_mesh_with_overlays(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    arena: &ArenaConfig,
    contestants: &[ContestantConfig],
    snapshot: &RenderSnapshot,
    fx: &FxState,
    theme: RenderTheme,
    match_banner: Option<&str>,
    hook_callout: Option<HookCalloutOverlay<'_>>,
) {
    build_scene_mesh_selected(
        mesh,
        cam,
        arena,
        contestants,
        snapshot,
        fx,
        theme,
        match_banner,
        hook_callout,
        None,
    );
}

/// Diagnostic visibility preset applied during scene mesh emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DiagnosticLayerMode {
    /// Isolates the selected fighter, its motion/slash trails, and the selected Signature overlay.
    IsolatedCast,
    /// Isolates only the selected Signature overlay geometry.
    OverlayOnly,
}

/// Visibility controls applied while emitting diagnostic scene geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreviewSelection<'a> {
    /// Identity of the selected fighter.
    pub runner_id: &'a str,
    /// Additional fighter shown for context (effective only in [`DiagnosticLayerMode::IsolatedCast`]).
    pub context_runner_id: Option<&'a str>,
    /// Diagnostic view preset (`IsolatedCast` or `OverlayOnly`).
    pub mode: DiagnosticLayerMode,
    /// Draw the selected runner's Signature overlay and Ultimate aura for this display frame.
    pub draw_signature: bool,
    /// Draw projectiles owned by the selected runner (cast ownership remains unknown).
    pub owner_projectiles: bool,
    /// Draw all global particles, rings and callouts as unattributed context.
    pub global_fx: bool,
}

impl PreviewSelection<'_> {
    /// Returns whether the selected fighter and its trails are visible in this mode.
    #[must_use]
    pub const fn draws_fighter(&self) -> bool {
        matches!(self.mode, DiagnosticLayerMode::IsolatedCast)
    }
}

/// Builds a diagnostic scene with the production layer ordering and geometry.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn build_scene_mesh_selected(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    arena: &ArenaConfig,
    contestants: &[ContestantConfig],
    snapshot: &RenderSnapshot,
    fx: &FxState,
    theme: RenderTheme,
    match_banner: Option<&str>,
    hook_callout: Option<HookCalloutOverlay<'_>>,
    selection: Option<&PreviewSelection<'_>>,
) {
    mesh.clear();

    let contestant_map: BTreeMap<&str, &ContestantConfig> =
        contestants.iter().map(|c| (c.id.as_str(), c)).collect();
    let prefab_poses: BTreeMap<&str, ([f32; 2], f32)> = snapshot
        .prefabs
        .iter()
        .map(|p| (p.id.as_str(), (p.position, p.rotation_rad)))
        .collect();

    // 0.5. Warm Sandstone Colosseum outer tribunes, pillars, and cloth banners.
    if selection.is_none() {
        match (cam.aspect, theme) {
            (crate::AspectRatio::Widescreen16x9, RenderTheme::Colosseum) => {
                draw_tournament_colosseum_surroundings(mesh, cam, &contestant_map, snapshot);
            }
            (crate::AspectRatio::Vertical9x16, RenderTheme::Colosseum) => {
                draw_shorts_colosseum_surroundings(mesh, cam, &contestant_map, snapshot);
            }
            (_, RenderTheme::Dark) => {}
        }
    }

    // 1. Colosseum stone floor & architectural rings (zero residual floor X hit-mark decals).
    if selection.is_none() {
        draw_arena_floor(mesh, cam, arena, &prefab_poses);
    }

    // 2. Offset 2.5D ground drop shadows (cogs, bodies, weapons — follows victim hitstop jitter).
    // Note: `StoneSpawnPit` prefabs remain active in `sim-core` for spawn coordinates and launch
    // velocity, while their dark circular floor rings are intentionally omitted for a clean arena.
    if selection.is_none() {
        draw_drop_shadows(
            mesh,
            cam,
            arena,
            &prefab_poses,
            &contestant_map,
            snapshot,
            fx,
        );
    }

    let orb_palettes = resolve_scene_orb_palettes(snapshot, &contestant_map);

    // 4.5. Subtle low-opacity tapered motion trails behind moving fighter orbs (drawn before walls
    // & cogs so boundary stone naturally clips the oldest trailing rim on tight bounces).
    if selection.is_none_or(PreviewSelection::draws_fighter) {
        draw_orb_motion_trails(
            mesh,
            cam,
            &contestant_map,
            &orb_palettes,
            snapshot,
            fx,
            selection,
        );
    }

    // 5. Colosseum outer stone walls & RotatingIronCog hazards.
    if selection.is_none() {
        draw_arena_walls_and_hazards(mesh, cam, arena, &prefab_poses);
    }

    // 5.5. Semi-transparent 2D weapon arc slash trails (drawn behind balls & blades so ink outlines stay crisp).
    if selection.is_none_or(PreviewSelection::draws_fighter) {
        draw_weapon_slash_trails(
            mesh,
            cam,
            &contestant_map,
            &orb_palettes,
            snapshot,
            fx,
            selection,
        );
    }

    // 6. Active runner bodies & rotating weapons (cel-shaded vivid enamel rings, dark core & @kurok2d eyes).
    for body in &snapshot.bodies {
        if selection.is_some_and(|s| {
            !s.draws_fighter()
                || (body.id != s.runner_id && Some(body.id.as_str()) != s.context_runner_id)
        }) {
            continue;
        }
        if body.eliminated {
            continue;
        }
        let Some(cfg) = contestant_map.get(body.id.as_str()) else {
            continue;
        };
        let is_solid_flash = fx.solid_flash_by_runner.contains_key(&body.id);
        let draw_pos = jittered_world_pos(cam, body.position, fx, &body.id);
        let palette = orb_palettes
            .get(body.id.as_str())
            .copied()
            .unwrap_or_else(|| orb_palette_for_weapon(&cfg.weapon.id, &cfg.weapon.color_hex));
        draw_runner_and_weapon(
            mesh,
            cam,
            body,
            cfg,
            draw_pos,
            palette,
            is_solid_flash,
            snapshot.tick,
            selection,
        );
    }

    let raid_mode = is_raid_layout_map(&contestant_map, snapshot);

    // 6.25. Bespoke Signature Ultimate VFX (`UltimateMode::Signature`, zero floor `X` decals).
    if !snapshot.signature_effects.is_empty() {
        draw_signature_effects(
            mesh,
            cam,
            &contestant_map,
            &orb_palettes,
            (snapshot, fx),
            raid_mode,
            selection,
        );
    }

    // 6.5. Deterministic flat 2D projectiles (`Arrow`, `ArcaneOrb`, `CrescentSlash`).
    if selection.is_none_or(|s| s.owner_projectiles) {
        draw_projectiles(
            mesh,
            cam,
            &contestant_map,
            &orb_palettes,
            snapshot,
            fx,
            raid_mode,
            selection,
        );
    }

    // 6.75. Bold outlined diegetic HP integers directly beneath alive fighters (above weapons,
    // beneath floating damage popups & HUD so readouts stay legible without covering eyes).
    if selection.is_none() {
        draw_runner_hp_readouts(
            mesh,
            cam,
            arena,
            &prefab_poses,
            &contestant_map,
            snapshot,
            fx,
        );
    }

    // 7. Dynamic FX (shock rings, sparks, dust puffs, floating callouts).
    if selection.is_none_or(|s| s.global_fx) {
        draw_fx_layer(mesh, cam, fx, raid_mode);
    }

    // 8. Clean non-neon HUD bars (top/bottom safe margins), hook callout & KO banner.
    if selection.is_none() {
        draw_hud(
            mesh,
            cam,
            &contestant_map,
            snapshot,
            fx,
            theme,
            match_banner,
            hook_callout,
        );
    }
}

fn resolve_scene_orb_palettes<'a>(
    snapshot: &'a RenderSnapshot,
    contestant_map: &BTreeMap<&'a str, &ContestantConfig>,
) -> BTreeMap<&'a str, OrbPalette> {
    let ordered = ordered_hud_bodies(snapshot, contestant_map);
    let ordered_ids: Vec<&str> = ordered.iter().map(|b| b.id.as_str()).collect();
    resolve_contestant_orb_palettes(&ordered_ids, contestant_map)
}

fn jittered_world_pos(cam: Camera2D, pos: [f32; 2], fx: &FxState, runner_id: &str) -> [f32; 2] {
    let [jx, jy] = fx.victim_jitter_px(runner_id);
    if jx.abs() > 1e-4 || jy.abs() > 1e-4 {
        let ppm = cam.effective_ppm().max(1.0);
        return [pos[0] + jx / ppm, pos[1] - jy / ppm];
    }
    let [ox, oy] = fx.orb_jitter_offset_m(runner_id);
    if ox.abs() <= 1e-5 && oy.abs() <= 1e-5 {
        return pos;
    }
    [pos[0] + ox, pos[1] + oy]
}

fn colosseum_side_team_colors(
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    snapshot: &RenderSnapshot,
) -> (LinearColor, LinearColor) {
    let ordered = ordered_hud_bodies(snapshot, contestant_map);
    let palettes = resolve_scene_orb_palettes(snapshot, contestant_map);
    if is_raid_layout_map(contestant_map, snapshot) {
        let boss = ordered
            .iter()
            .copied()
            .find(|b| b.role == FighterRole::RaidBoss || b.team_id == Some(BOSS_TEAM_ID))
            .or_else(|| ordered.first().copied());
        let raider = ordered
            .iter()
            .copied()
            .find(|b| Some(b.id.as_str()) != boss.map(|x| x.id.as_str()));
        let left = boss
            .and_then(|b| palettes.get(b.id.as_str()))
            .map_or(GOLD_ACCENT, |p| p.hud);
        let right = raider
            .and_then(|b| palettes.get(b.id.as_str()))
            .map_or(HUD_TEAM_RIGHT_CRIMSON, |p| p.hud);
        return (left, right);
    }
    let left = ordered
        .first()
        .and_then(|b| palettes.get(b.id.as_str()))
        .map_or(HUD_TEAM_LEFT_BLUE, |p| p.hud);
    let right = ordered
        .get(1)
        .and_then(|b| palettes.get(b.id.as_str()))
        .map_or(HUD_TEAM_RIGHT_CRIMSON, |p| p.hud);
    (left, right)
}

/// Draws the 16:9 Tournament Colosseum outer stone tribunes, architectural pillars, and left/right
/// cloth banners outside the sunlit arena floor, synced to each fighter's weapon color.
#[allow(clippy::too_many_lines)]
fn draw_tournament_colosseum_surroundings(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    snapshot: &RenderSnapshot,
) {
    let w = cam.width_px;
    let h = cam.height_px;
    let center = cam.screen_center_px;

    // 1. Warm sandstone base + radial colosseum sunlit glow centered on the arena.
    mesh.push_screen_rect(cam, 0.0, 0.0, w, h, BG_SANDSTONE_DARK);
    mesh.push_screen_radial_gradient(
        cam,
        center,
        w * 0.62,
        40,
        BG_SANDSTONE_MED,
        BG_SANDSTONE_DARK,
    );

    // 2. Stepped concentric amphitheater stone tribune tiers radiating outside the decagon.
    let tribune_segs = 20_u16;
    let start_a = PI / 20.0;
    let tiers: [(f32, f32, LinearColor); 6] = [
        (860.0, 990.0, BG_SANDSTONE_DARK),
        (745.0, 860.0, BG_SANDSTONE_MED),
        (640.0, 745.0, BG_SANDSTONE_LIGHT),
        (545.0, 640.0, BG_SANDSTONE_MED),
        (460.0, 545.0, SANDSTONE_WARM_MID),
        (382.0, 460.0, BG_SANDSTONE_LIGHT),
    ];
    for &(r_in, r_out, col) in &tiers {
        mesh.push_screen_polygon_ring(cam, center, r_in, r_out, tribune_segs, start_a, col);
        // Dark riser shadow along inner step edge + warm top stone lip.
        mesh.push_screen_polygon_ring(
            cam,
            center,
            r_in - 3.0,
            r_in + 4.0,
            tribune_segs,
            start_a,
            with_alpha(PARCHMENT_SHADOW, 0.65),
        );
        mesh.push_screen_polygon_ring(
            cam,
            center,
            r_out - 5.0,
            r_out,
            tribune_segs,
            start_a,
            with_alpha(ARENA_STONE_BASE, 0.42),
        );
    }

    // Radial masonry aisle & stone block seams radiating across the tribunes.
    for i in 0..tribune_segs {
        let angle = start_a + (f32::from(i) / f32::from(tribune_segs)) * TAU;
        let (s, c) = angle.sin_cos();
        let p0 = [center[0] + c * 384.0, center[1] + s * 384.0];
        let p1 = [center[0] + c * 985.0, center[1] + s * 985.0];
        mesh.push_screen_segment(cam, p0, p1, 3.0, with_alpha(SANDSTONE_MORTAR, 0.52));
        mesh.push_screen_segment(
            cam,
            [p0[0] + 1.5, p0[1] + 1.5],
            [p1[0] + 1.5, p1[1] + 1.5],
            1.5,
            with_alpha(ARENA_STONE_LIGHT, 0.18),
        );
    }

    // 3. Stately left & right Colosseum stone pillars and recessed gladiator arch alcoves.
    draw_colosseum_side_structure(mesh, cam, 240.0, center[1], false);
    draw_colosseum_side_structure(mesh, cam, w - 240.0, center[1], true);

    // 4. Vertical hanging cloth banners synced with left/right fighter colors (bronze rods & gold fringe).
    let (left_banner_color, right_banner_color) =
        colosseum_side_team_colors(contestant_map, snapshot);
    draw_hanging_banner(mesh, cam, 56.0, 366.0, 108.0, 354.0, left_banner_color);
    draw_hanging_banner(
        mesh,
        cam,
        w - 56.0 - 108.0,
        366.0,
        108.0,
        354.0,
        right_banner_color,
    );

    // 5. Outer bronze-gold architectural border rails framing the 16:9 broadcast.
    let m = 14.0_f32;
    mesh.push_screen_rect(cam, m, m, w - m * 2.0, 3.0, GOLD_ACCENT);
    mesh.push_screen_rect(cam, m, h - m - 3.0, w - m * 2.0, 3.0, GOLD_ACCENT);
    mesh.push_screen_rect(cam, m, m, 3.0, h - m * 2.0, GOLD_ACCENT);
    mesh.push_screen_rect(cam, w - m - 3.0, m, 3.0, h - m * 2.0, GOLD_ACCENT);
}

fn draw_colosseum_side_structure(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    center_x: f32,
    center_y: f32,
    mirror_right: bool,
) {
    let dir = if mirror_right { -1.0_f32 } else { 1.0_f32 };
    // Recessed gladiator tunnel gate facing the arena.
    let gate_w = 88.0_f32;
    let gate_h = 208.0_f32;
    let gate_x = center_x - gate_w * 0.5 + dir * 24.0;
    let gate_y = center_y - gate_h * 0.5;
    mesh.push_screen_rect(
        cam,
        gate_x - 8.0,
        gate_y - 10.0,
        gate_w + 16.0,
        gate_h + 20.0,
        PARCHMENT_SHADOW,
    );
    mesh.push_screen_rect(
        cam,
        gate_x - 4.0,
        gate_y - 6.0,
        gate_w + 8.0,
        gate_h + 12.0,
        ARENA_STONE_BASE,
    );
    mesh.push_screen_rect(cam, gate_x, gate_y, gate_w, gate_h, BG_SANDSTONE_DARK);
    // Deep recessed tunnel interior shadow.
    let inner_x = if mirror_right { gate_x + 14.0 } else { gate_x };
    mesh.push_screen_rect(
        cam,
        inner_x,
        gate_y + 14.0,
        gate_w - 14.0,
        gate_h - 28.0,
        PARCHMENT_SHADOW,
    );
    // Stone lintel & keystone accents above/below gate.
    for py in [gate_y - 64.0, gate_y + gate_h + 12.0] {
        let px = center_x - 46.0 + dir * 20.0;
        let pw = 92.0_f32;
        let ph = 52.0_f32;
        // Solid stone shadow
        mesh.push_screen_rect(
            cam,
            px + 5.0,
            py + 5.0,
            pw,
            ph,
            with_alpha(PARCHMENT_SHADOW, 0.65),
        );
        // Dark ink rim + carved stone pillar cap
        mesh.push_screen_rect(
            cam,
            px - 3.0,
            py - 3.0,
            pw + 6.0,
            ph + 6.0,
            PARCHMENT_SHADOW,
        );
        mesh.push_screen_rect(cam, px, py, pw, ph, ARENA_STONE_BASE);
        mesh.push_screen_rect(
            cam,
            px + 6.0,
            py + 6.0,
            pw - 12.0,
            ph - 12.0,
            SANDSTONE_WARM_MID,
        );
        mesh.push_screen_rect(
            cam,
            px + 14.0,
            py + 14.0,
            pw - 28.0,
            ph - 28.0,
            BRONZE_BORDER,
        );
        mesh.push_screen_rect(
            cam,
            px + 18.0,
            py + 18.0,
            pw - 36.0,
            ph - 36.0,
            ARENA_STONE_LIGHT,
        );
    }

    // Outer flanking buttress wall extending toward the edge of screen.
    let wing_x = if mirror_right {
        center_x + 56.0
    } else {
        center_x - 118.0
    };
    mesh.push_screen_rect(cam, wing_x - 3.0, 260.0, 68.0, 620.0, PARCHMENT_SHADOW);
    mesh.push_screen_rect(cam, wing_x, 263.0, 62.0, 614.0, BG_SANDSTONE_MED);
    mesh.push_screen_rect(cam, wing_x + 8.0, 271.0, 46.0, 598.0, BG_SANDSTONE_LIGHT);
    // Horizontal stone courses on buttress wall.
    for row in 0..8_u8 {
        let ry = 310.0 + f32::from(row) * 72.0;
        mesh.push_screen_rect(
            cam,
            wing_x,
            ry,
            62.0,
            2.5,
            with_alpha(SANDSTONE_MORTAR, 0.55),
        );
    }
}

/// Draws a vertical Colosseum cloth banner with bronze rod, golden finials, inner embroidery,
/// V-notched hem, and golden bottom fringe.
#[allow(clippy::too_many_arguments)]
fn draw_hanging_banner(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    left: f32,
    top: f32,
    width: f32,
    height: f32,
    cloth_color: LinearColor,
) {
    let tip_y = top + height;
    let shoulder_y = tip_y - 46.0;
    let center_x = left + width * 0.5;

    // 1. Solid 2D shadow cast onto the stone tribune behind the banner.
    let shadow_col = with_alpha(PARCHMENT_SHADOW, 0.72);
    mesh.push_screen_rect(
        cam,
        left + 7.0,
        top + 8.0,
        width,
        shoulder_y - top,
        shadow_col,
    );
    mesh.push_screen_quad(
        cam,
        [
            [left + 7.0, shoulder_y + 8.0],
            [left + width + 7.0, shoulder_y + 8.0],
            [center_x + 7.0, tip_y + 10.0],
            [center_x + 7.0, tip_y + 10.0],
        ],
        shadow_col,
    );

    // 2. Dark ink silhouette + main hanging cloth body with subtle vertical drape shading.
    mesh.push_screen_rect(
        cam,
        left - 3.0,
        top - 2.0,
        width + 6.0,
        shoulder_y - top + 4.0,
        PARCHMENT_SHADOW,
    );
    mesh.push_screen_quad(
        cam,
        [
            [left - 3.0, shoulder_y],
            [left + width + 3.0, shoulder_y],
            [center_x, tip_y + 4.0],
            [center_x, tip_y + 4.0],
        ],
        PARCHMENT_SHADOW,
    );

    let shaded_edge = [
        cloth_color[0] * 0.72,
        cloth_color[1] * 0.72,
        cloth_color[2] * 0.72,
        1.0,
    ];
    let bright_fold = [
        (cloth_color[0] * 1.15).min(1.0),
        (cloth_color[1] * 1.15).min(1.0),
        (cloth_color[2] * 1.15).min(1.0),
        1.0,
    ];
    mesh.push_screen_quad_gradient(
        cam,
        [
            [left, top],
            [center_x, top],
            [center_x, shoulder_y],
            [left, shoulder_y],
        ],
        [shaded_edge, bright_fold, cloth_color, shaded_edge],
    );
    mesh.push_screen_quad_gradient(
        cam,
        [
            [center_x, top],
            [left + width, top],
            [left + width, shoulder_y],
            [center_x, shoulder_y],
        ],
        [bright_fold, shaded_edge, shaded_edge, cloth_color],
    );
    mesh.push_screen_quad(
        cam,
        [
            [left, shoulder_y],
            [left + width, shoulder_y],
            [center_x, tip_y],
            [center_x, tip_y],
        ],
        cloth_color,
    );

    draw_hanging_banner_trim(mesh, cam, left, top, width, shoulder_y, tip_y, cloth_color);
}

#[allow(clippy::too_many_arguments)]
fn draw_hanging_banner_trim(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    left: f32,
    top: f32,
    width: f32,
    shoulder_y: f32,
    tip_y: f32,
    cloth_color: LinearColor,
) {
    let center_x = left + width * 0.5;
    let inset = 11.0_f32;
    // Embroidered golden inner border & heraldic diamond emblem.
    mesh.push_screen_rect(
        cam,
        left + inset,
        top + 14.0,
        width - inset * 2.0,
        2.5,
        GOLD_ACCENT,
    );
    mesh.push_screen_rect(
        cam,
        left + inset,
        top + 14.0,
        2.5,
        shoulder_y - top - 20.0,
        GOLD_ACCENT,
    );
    mesh.push_screen_rect(
        cam,
        left + width - inset - 2.5,
        top + 14.0,
        2.5,
        shoulder_y - top - 20.0,
        GOLD_ACCENT,
    );
    mesh.push_screen_segment(
        cam,
        [left + inset, shoulder_y - 6.0],
        [center_x, tip_y - 14.0],
        2.5,
        GOLD_ACCENT,
    );
    mesh.push_screen_segment(
        cam,
        [left + width - inset, shoulder_y - 6.0],
        [center_x, tip_y - 14.0],
        2.5,
        GOLD_ACCENT,
    );
    mesh.push_screen_oriented_rect(
        cam,
        [center_x, shoulder_y - 34.0],
        14.0,
        14.0,
        FRAC_PI_4,
        GOLD_ACCENT,
    );
    mesh.push_screen_oriented_rect(
        cam,
        [center_x, shoulder_y - 34.0],
        8.0,
        8.0,
        FRAC_PI_4,
        cloth_color,
    );

    // Golden bottom tassel fringe along both diagonal chevron edges.
    let fringe_steps = 8_u8;
    for step in 0..=fringe_steps {
        let frac = f32::from(step) / f32::from(fringe_steps);
        let lx = left + frac * (center_x - left);
        let ly = shoulder_y + frac * (tip_y - shoulder_y);
        mesh.push_screen_rect(cam, lx - 1.5, ly, 3.0, 11.0, GOLD_ACCENT);
        let rx = left + width - frac * (left + width - center_x);
        mesh.push_screen_rect(cam, rx - 1.5, ly, 3.0, 11.0, GOLD_ACCENT);
    }

    // Horizontal bronze mounting rod & golden spherical finials at top.
    // Narrow 9:16 banners (`width <= 70 px`) use a compact rod overhang & finial so they sit
    // cleanly inside the horizontal mobile safe margin while keeping 16:9 banners unchanged.
    let (rod_overhang, finial_outer_r, finial_inner_r) = if width <= 70.0 {
        (10.0_f32, 7.5_f32, 5.25_f32)
    } else {
        (14.0_f32, 10.0_f32, 7.0_f32)
    };
    let rod_x = left - rod_overhang;
    let rod_w = width + rod_overhang * 2.0;
    let rod_y = top - 10.0;
    mesh.push_screen_rect(
        cam,
        rod_x - 2.0,
        rod_y - 2.0,
        rod_w + 4.0,
        14.0,
        PARCHMENT_SHADOW,
    );
    mesh.push_screen_rect(cam, rod_x, rod_y, rod_w, 10.0, BRONZE_BORDER);
    mesh.push_screen_rect(cam, rod_x, rod_y + 1.5, rod_w, 3.0, GOLD_ACCENT);
    for fx in [rod_x, rod_x + rod_w] {
        mesh.push_screen_circle(cam, [fx, rod_y + 5.0], finial_outer_r, 14, PARCHMENT_SHADOW);
        mesh.push_screen_circle(cam, [fx, rod_y + 5.0], finial_inner_r, 14, GOLD_ACCENT);
    }
}

/// Draws the 9:16 Shorts Warm Sandstone Colosseum surroundings (`0 <= y < 1498`),
/// upper-wing stone pillars & cloth banners (`y < 900`, clear of the decagon bevel and the
/// right `YouTube` Shorts action column), outer bronze-gold frame ending cleanly at `y = 1498`,
/// and the warm dark stone wall bottom safe zone (`y >= 1498`).
#[allow(clippy::too_many_lines)]
fn draw_shorts_colosseum_surroundings(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    snapshot: &RenderSnapshot,
) {
    let w = cam.width_px;
    let h = cam.height_px;
    let safe_y = 1498.0_f32;
    let center = cam.screen_center_px;

    // 1. Warm sandstone base (`0 <= y < 1498`) + radial glow around the decagon arena.
    mesh.push_screen_rect(cam, 0.0, 0.0, w, safe_y, BG_SANDSTONE_DARK);
    mesh.push_screen_radial_gradient(
        cam,
        center,
        w * 0.72,
        40,
        BG_SANDSTONE_MED,
        BG_SANDSTONE_DARK,
    );

    // 2. Concentric tiered Colosseum stone tribunes ringing the central arena.
    let tribune_segs = 20_u16;
    let start_a = PI / 20.0;
    let tiers: [(f32, f32, LinearColor); 5] = [
        (740.0, 865.0, BG_SANDSTONE_DARK),
        (635.0, 740.0, BG_SANDSTONE_MED),
        (540.0, 635.0, BG_SANDSTONE_LIGHT),
        (465.0, 540.0, BG_SANDSTONE_MED),
        (410.0, 465.0, SANDSTONE_WARM_MID),
    ];
    for &(r_in, r_out, col) in &tiers {
        mesh.push_screen_polygon_ring(cam, center, r_in, r_out, tribune_segs, start_a, col);
        mesh.push_screen_polygon_ring(
            cam,
            center,
            r_in - 2.5,
            r_in + 3.5,
            tribune_segs,
            start_a,
            with_alpha(PARCHMENT_SHADOW, 0.60),
        );
        mesh.push_screen_polygon_ring(
            cam,
            center,
            r_out - 4.0,
            r_out,
            tribune_segs,
            start_a,
            with_alpha(ARENA_STONE_BASE, 0.36),
        );
    }
    for i in 0..tribune_segs {
        let angle = start_a + (f32::from(i) / f32::from(tribune_segs)) * TAU;
        let (s, c) = angle.sin_cos();
        let p0 = [center[0] + c * 412.0, center[1] + s * 412.0];
        let p1 = [center[0] + c * 860.0, center[1] + s * 860.0];
        mesh.push_screen_segment(cam, p0, p1, 2.5, with_alpha(SANDSTONE_MORTAR, 0.48));
    }

    // 3. Slim stone pillars & hanging vertical banners in the open upper-left / upper-right
    // pockets outside the Decagon wall (`y = 532..726 < 900`, 100% clear of the Ultimate banners
    // at `y = 452..512` and the right YouTube Shorts action column at `x >= 910, y >= 950`).
    let (left_banner_color, right_banner_color) =
        colosseum_side_team_colors(contestant_map, snapshot);

    draw_shorts_slim_pillar(mesh, cam, 118.0, 534.0, 32.0, 134.0);
    draw_shorts_slim_pillar(mesh, cam, w - 118.0 - 32.0, 534.0, 32.0, 134.0);
    draw_hanging_banner(mesh, cam, 50.0, 542.0, 56.0, 180.0, left_banner_color);
    draw_hanging_banner(
        mesh,
        cam,
        w - 50.0 - 56.0,
        542.0,
        56.0,
        180.0,
        right_banner_color,
    );

    // 4. YouTube Shorts Bottom Safe Zone (`y >= 1498`): warm dark stone wall (`#2A2119` -> `#1E1711`)
    // cleanly clipping any lower tribune geometry and keeping white YouTube UI text high-contrast.
    mesh.push_screen_quad_gradient(
        cam,
        [[0.0, safe_y], [w, safe_y], [w, h], [0.0, h]],
        [
            PARCHMENT_SHADOW,
            PARCHMENT_SHADOW,
            SAFE_ZONE_WARM_DARK,
            SAFE_ZONE_WARM_DARK,
        ],
    );
    // Ultra-subtle low-contrast warm stone courses inside bottom safe zone.
    for row in 1..=4_u8 {
        let ry = safe_y + f32::from(row) * 84.0;
        mesh.push_screen_rect(cam, 0.0, ry, w, 1.5, with_alpha(BG_SANDSTONE_DARK, 0.22));
    }
    // Crisp horizontal stone ledge separating arena zone (`y < 1498`) from bottom safe zone.
    mesh.push_screen_rect(cam, 0.0, safe_y - 4.0, w, 4.0, PARCHMENT_SHADOW);
    mesh.push_screen_rect(cam, 0.0, safe_y - 3.0, w, 2.0, BRONZE_BORDER);

    // 5. Outer bronze border & gold corner ornaments strictly above `y = 1498` (`y = 26..1494`),
    // inset 26 px from screen edges for 19.5:9–20:9 mobile center-crop headroom.
    let m = 26.0_f32;
    let frame_bottom = safe_y - 4.0;
    let frame_w = w - m * 2.0;
    let frame_h = frame_bottom - m;
    mesh.push_screen_rect(cam, m, m, frame_w, 2.5, BRONZE_BORDER);
    mesh.push_screen_rect(cam, m, frame_bottom - 2.5, frame_w, 2.5, BRONZE_BORDER);
    mesh.push_screen_rect(cam, m, m, 2.5, frame_h, BRONZE_BORDER);
    mesh.push_screen_rect(cam, w - m - 2.5, m, 2.5, frame_h, BRONZE_BORDER);
    draw_corner_brackets(mesh, cam, m, m, frame_w, frame_h, 24.0, 3.5, GOLD_ACCENT);
}

fn draw_shorts_slim_pillar(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    left: f32,
    top: f32,
    width: f32,
    height: f32,
) {
    // Solid 2D shadow
    mesh.push_screen_rect(
        cam,
        left + 4.0,
        top + 4.0,
        width,
        height,
        with_alpha(PARCHMENT_SHADOW, 0.65),
    );
    // Dark outline + weathered sandstone column shaft
    mesh.push_screen_rect(
        cam,
        left - 2.5,
        top - 2.5,
        width + 5.0,
        height + 5.0,
        PARCHMENT_SHADOW,
    );
    mesh.push_screen_rect(cam, left, top, width, height, ARENA_STONE_BASE);
    mesh.push_screen_rect(
        cam,
        left + 5.0,
        top + 14.0,
        width - 10.0,
        height - 28.0,
        SANDSTONE_WARM_MID,
    );
    // Carved top capital & lower base cap
    mesh.push_screen_rect(cam, left - 4.0, top, width + 8.0, 12.0, ARENA_STONE_LIGHT);
    mesh.push_screen_rect(
        cam,
        left - 4.0,
        top + height - 12.0,
        width + 8.0,
        12.0,
        ARENA_STONE_SHADOW,
    );
    mesh.push_screen_rect(cam, left, top + 12.0, width, 2.5, BRONZE_BORDER);
    mesh.push_screen_rect(cam, left, top + height - 14.5, width, 2.5, BRONZE_BORDER);
}

#[allow(clippy::too_many_arguments)]
fn draw_corner_brackets(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    left: f32,
    top: f32,
    width: f32,
    height: f32,
    len: f32,
    thick: f32,
    color: LinearColor,
) {
    // Top-left
    mesh.push_screen_rect(cam, left, top, len, thick, color);
    mesh.push_screen_rect(cam, left, top, thick, len, color);
    // Top-right
    mesh.push_screen_rect(cam, left + width - len, top, len, thick, color);
    mesh.push_screen_rect(cam, left + width - thick, top, thick, len, color);
    // Bottom-left
    mesh.push_screen_rect(cam, left, top + height - thick, len, thick, color);
    mesh.push_screen_rect(cam, left, top + height - len, thick, len, color);
    // Bottom-right
    mesh.push_screen_rect(
        cam,
        left + width - len,
        top + height - thick,
        len,
        thick,
        color,
    );
    mesh.push_screen_rect(
        cam,
        left + width - thick,
        top + height - len,
        thick,
        len,
        color,
    );
}

#[allow(clippy::too_many_lines)]
fn draw_arena_floor(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    arena: &ArenaConfig,
    prefab_poses: &BTreeMap<&str, ([f32; 2], f32)>,
) {
    let mut ring_info: Option<([f32; 2], f32, f32, u16)> = None;
    let mut chamfered_info: Option<([f32; 2], f32, f32, f32, f32)> = None;
    for node in &arena.nodes {
        match node.prefab {
            PrefabKind::ColosseumRing {
                outer_radius,
                segments,
                ..
            } => {
                let (pos, rot) = prefab_poses
                    .get(node.id.as_str())
                    .copied()
                    .unwrap_or(([0.0, 0.0], 0.0));
                ring_info = Some((pos, rot, outer_radius, segments));
                break;
            }
            PrefabKind::ChamferedSquare {
                half_extent,
                chamfer,
                wall_thickness,
            } => {
                let (pos, rot) = prefab_poses
                    .get(node.id.as_str())
                    .copied()
                    .unwrap_or(([0.0, 0.0], 0.0));
                chamfered_info = Some((pos, rot, half_extent, chamfer, wall_thickness));
                break;
            }
            PrefabKind::StoneSpawnPit { .. } | PrefabKind::RotatingIronCog { .. } => {}
        }
    }

    if let Some((center, rot, half_extent, chamfer, wall_thickness)) = chamfered_info {
        draw_chamfered_square_floor(mesh, cam, center, rot, half_extent, chamfer, wall_thickness);
        return;
    }

    if let Some((center, rot, outer_apothem, segments)) = ring_info {
        let segs = segments.max(8);
        let half_step = PI / f32::from(segs);
        let cos_half = half_step.cos().max(0.5);
        let start_angle = rot + half_step;
        let outer_corner_r = outer_apothem / cos_half;

        // Outer ink halo + sunlit warm stone N-gon floor (exact 10-sided decagon by default).
        mesh.push_world_polygon(
            cam,
            center,
            outer_corner_r + 0.18 / cos_half,
            segs,
            start_angle,
            ARENA_INK_OUTLINE,
        );
        mesh.push_world_polygon(
            cam,
            center,
            outer_corner_r,
            segs,
            start_angle,
            ARENA_STONE_LIGHT,
        );
        // Subtle weathered concentric stone rings matching the polygon geometry.
        mesh.push_world_polygon_ring(
            cam,
            center,
            outer_corner_r * 0.62,
            outer_corner_r * 0.66,
            segs,
            start_angle,
            with_alpha(ARENA_STONE_BASE, 0.75),
        );
        mesh.push_world_polygon_ring(
            cam,
            center,
            outer_corner_r * 0.30,
            outer_corner_r * 0.33,
            segs,
            start_angle,
            with_alpha(ARENA_STONE_BASE, 0.65),
        );

        // Radial stone masonry grout lines pointing directly to the N polygon corners.
        for i in 0..segs {
            let angle = start_angle + (f32::from(i) / f32::from(segs)) * TAU;
            let (s, c) = angle.sin_cos();
            let a = [
                center[0] + c * (outer_corner_r * 0.33),
                center[1] + s * (outer_corner_r * 0.33),
            ];
            let b = [
                center[0] + c * (outer_corner_r * 0.94),
                center[1] + s * (outer_corner_r * 0.94),
            ];
            mesh.push_world_segment(cam, a, b, 0.05, with_alpha(ARENA_STONE_SHADOW, 0.34));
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

fn rotate_2d_local(v: [f32; 2], angle_rad: f32) -> [f32; 2] {
    let (s, c) = angle_rad.sin_cos();
    [v[0] * c - v[1] * s, v[0] * s + v[1] * c]
}

fn chamfered_verts_at_inset(
    center: [f32; 2],
    rot: f32,
    half_extent: f32,
    chamfer: f32,
    inset: f32,
) -> [[f32; 2]; 8] {
    let (h, c) = chamfered_square_inner_params(half_extent, chamfer, inset);
    chamfered_square_world_vertices(center, rot, h.max(0.1), c.clamp(0.02, h.max(0.12) - 0.02))
}

fn clip_local_segment_to_chamfered(
    a: [f32; 2],
    b: [f32; 2],
    half_extent: f32,
    chamfer: f32,
) -> Option<([f32; 2], [f32; 2])> {
    let s = FRAC_1_SQRT_2;
    let diag = (2.0 * half_extent - chamfer) * s;
    let planes: [([f32; 2], f32); 8] = [
        ([0.0, -1.0], half_extent),
        ([s, -s], diag),
        ([1.0, 0.0], half_extent),
        ([s, s], diag),
        ([0.0, 1.0], half_extent),
        ([-s, s], diag),
        ([-1.0, 0.0], half_extent),
        ([-s, -s], diag),
    ];
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let mut t0 = 0.0_f32;
    let mut t1 = 1.0_f32;
    for (n, dist) in planes {
        let num = dist - (a[0] * n[0] + a[1] * n[1]);
        let den = dx * n[0] + dy * n[1];
        if den.abs() <= 1e-6 {
            if num < 0.0 {
                return None;
            }
        } else {
            let t = num / den;
            if den > 0.0 {
                t1 = t1.min(t);
            } else {
                t0 = t0.max(t);
            }
            if t0 > t1 {
                return None;
            }
        }
    }
    Some((
        [a[0] + dx * t0, a[1] + dy * t0],
        [a[0] + dx * t1, a[1] + dy * t1],
    ))
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn draw_chamfered_square_floor(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    center: [f32; 2],
    rot: f32,
    half_extent: f32,
    chamfer: f32,
    wall_thickness: f32,
) {
    // 1. Offset outer drop shadow matching the 8-vertex chamfered silhouette.
    let shadow_center = [
        center[0] + DROP_SHADOW_OFFSET_M[0],
        center[1] + DROP_SHADOW_OFFSET_M[1],
    ];
    let shadow_verts = chamfered_verts_at_inset(shadow_center, rot, half_extent, chamfer, -0.14);
    mesh.push_world_convex_polygon(
        cam,
        shadow_center,
        &shadow_verts,
        with_alpha(PARCHMENT_SHADOW, 0.48),
    );

    // 2. Outer dark ink halo + sunlit warm sandstone floor fill.
    let halo_verts = chamfered_verts_at_inset(center, rot, half_extent, chamfer, -0.18);
    let outer_verts = chamfered_verts_at_inset(center, rot, half_extent, chamfer, 0.0);
    mesh.push_world_convex_polygon(cam, center, &halo_verts, ARENA_INK_OUTLINE);
    mesh.push_world_convex_polygon(cam, center, &outer_verts, ARENA_STONE_LIGHT);

    let (inner_h, inner_c) = chamfered_square_inner_params(half_extent, chamfer, wall_thickness);
    let clip_h = (inner_h - 0.04).max(0.5);
    let clip_c = (inner_c - 0.03).clamp(0.05, clip_h - 0.05);
    let to_world = |local: [f32; 2]| -> [f32; 2] {
        let r = rotate_2d_local(local, rot);
        [center[0] + r[0], center[1] + r[1]]
    };

    // 3. Subtle square sandstone tile grid strictly clipped to the 8 inner half-planes.
    let tile_step = 1.8_f32;
    let grout_color = with_alpha(ARENA_STONE_SHADOW, 0.19);
    for idx in -4_i8..=4_i8 {
        let coord = f32::from(idx) * tile_step;
        if coord.abs() >= clip_h {
            continue;
        }
        if let Some((a, b)) =
            clip_local_segment_to_chamfered([-clip_h, coord], [clip_h, coord], clip_h, clip_c)
        {
            mesh.push_world_segment(cam, to_world(a), to_world(b), 0.038, grout_color);
        }
        if let Some((a, b)) =
            clip_local_segment_to_chamfered([coord, -clip_h], [coord, clip_h], clip_h, clip_c)
        {
            mesh.push_world_segment(cam, to_world(a), to_world(b), 0.038, grout_color);
        }
    }

    // 4. Concentric inset chamfered-square architectural relief bands (clean open center, no cog artifact).
    for (scale_in, scale_out, alpha) in [(0.68_f32, 0.72_f32, 0.52_f32), (0.34, 0.37, 0.44)] {
        let band_in =
            chamfered_square_world_vertices(center, rot, inner_h * scale_in, inner_c * scale_in);
        let band_out =
            chamfered_square_world_vertices(center, rot, inner_h * scale_out, inner_c * scale_out);
        mesh.push_world_polygon_strip(
            cam,
            &band_in,
            &band_out,
            with_alpha(ARENA_STONE_BASE, alpha),
        );
    }

    // 5. Radial grout lines radiating from the inner relief band toward the 8 chamfer corners.
    let inner_ring = chamfered_square_world_vertices(center, rot, inner_h * 0.37, inner_c * 0.37);
    let near_wall = chamfered_square_world_vertices(center, rot, inner_h * 0.96, inner_c * 0.96);
    for (&a, &b) in inner_ring.iter().zip(near_wall.iter()) {
        mesh.push_world_segment(cam, a, b, 0.042, with_alpha(ARENA_STONE_SHADOW, 0.25));
    }

    // 6. Lightweight deterministic weathering fracture lines clipped cleanly inside the floor.
    let hairline = with_alpha(ARENA_STONE_SHADOW, 0.22);
    let fractures: [([f32; 2], [f32; 2]); 6] = [
        ([-3.2, 2.7], [-2.5, 2.2]),
        ([-2.5, 2.2], [-2.1, 2.4]),
        ([2.8, -2.6], [3.5, -2.1]),
        ([2.8, -2.6], [2.4, -3.1]),
        ([-1.9, -3.6], [-1.3, -3.2]),
        ([1.6, 3.4], [2.3, 3.1]),
    ];
    for (fa, fb) in fractures {
        if let Some((a, b)) = clip_local_segment_to_chamfered(fa, fb, clip_h, clip_c) {
            mesh.push_world_segment(cam, to_world(a), to_world(b), 0.032, hairline);
        }
    }

    // 7. Soft interior wall-cast shadow along upper/left edges (top-left light matching drop shadow).
    let inner_verts = chamfered_square_world_vertices(center, rot, inner_h, inner_c);
    let ao_verts =
        chamfered_verts_at_inset(center, rot, half_extent, chamfer, wall_thickness + 0.26);
    let ao_col = with_alpha(ARENA_STONE_SHADOW, 0.22);
    let ao_clear = with_alpha(ARENA_STONE_SHADOW, 0.0);
    for idx in 0..8 {
        let a = inner_verts.get(idx).copied().unwrap_or([0.0, 0.0]);
        let b = inner_verts
            .get((idx + 1) % 8)
            .copied()
            .unwrap_or([0.0, 0.0]);
        let ai = ao_verts.get(idx).copied().unwrap_or([0.0, 0.0]);
        let bi = ao_verts.get((idx + 1) % 8).copied().unwrap_or([0.0, 0.0]);
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = dx.hypot(dy).max(1e-5);
        // Inward normal for CCW loop is `[-dy/len, dx/len]`; shadow falls along `[+0.7, -0.7]`.
        let shadow_dot = (-dy / len) * FRAC_1_SQRT_2 + (dx / len) * (-FRAC_1_SQRT_2);
        if shadow_dot > 0.25 {
            mesh.push_world_quad_gradient(
                cam,
                [a, b, bi, ai],
                [ao_col, ao_col, ao_clear, ao_clear],
            );
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn draw_chamfered_square_walls(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    center: [f32; 2],
    rot: f32,
    half_extent: f32,
    chamfer: f32,
    wall_thickness: f32,
) {
    let t = wall_thickness.max(0.1);
    let ink_in = chamfered_verts_at_inset(center, rot, half_extent, chamfer, t + 0.10);
    let ink_out = chamfered_verts_at_inset(center, rot, half_extent, chamfer, -0.14);
    let inner = chamfered_verts_at_inset(center, rot, half_extent, chamfer, t);
    let outer = chamfered_verts_at_inset(center, rot, half_extent, chamfer, 0.0);
    let bevel_in = chamfered_verts_at_inset(center, rot, half_extent, chamfer, t * 0.80);
    let bevel_out = chamfered_verts_at_inset(center, rot, half_extent, chamfer, t * 0.18);
    let mid = chamfered_verts_at_inset(center, rot, half_extent, chamfer, t * 0.5);

    // 1. Thick dark ink outline, weathered stone wall body, and lit top stone bevel.
    mesh.push_world_polygon_strip(cam, &ink_in, &ink_out, ARENA_INK_OUTLINE);
    mesh.push_world_polygon_strip(cam, &inner, &outer, ARENA_STONE_SHADOW);
    mesh.push_world_polygon_strip(cam, &bevel_in, &bevel_out, ARENA_STONE_BASE);

    // 2. Directional inner bevel shading (sunlit lower/right faces vs shadowed upper/left faces)
    //    plus carved sandstone masonry seam ticks across each wall segment.
    let seam_col = with_alpha(SANDSTONE_MORTAR, 0.45);
    for idx in 0..8 {
        let a_in = inner.get(idx).copied().unwrap_or([0.0, 0.0]);
        let b_in = inner.get((idx + 1) % 8).copied().unwrap_or([0.0, 0.0]);
        let a_inner_bevel = bevel_in.get(idx).copied().unwrap_or([0.0, 0.0]);
        let b_inner_bevel = bevel_in.get((idx + 1) % 8).copied().unwrap_or([0.0, 0.0]);
        let a_outer_bevel = bevel_out.get(idx).copied().unwrap_or([0.0, 0.0]);
        let b_outer_bevel = bevel_out.get((idx + 1) % 8).copied().unwrap_or([0.0, 0.0]);

        let dx = b_in[0] - a_in[0];
        let dy = b_in[1] - a_in[1];
        let len = dx.hypot(dy).max(1e-5);
        // Light originates from top-left `[-1, +1]`.
        let light_dot = (-dy / len) * (-FRAC_1_SQRT_2) + (dx / len) * FRAC_1_SQRT_2;
        let bevel_col = if light_dot >= 0.0 {
            with_alpha(ARENA_STONE_LIGHT, 0.36 + light_dot * 0.20)
        } else {
            with_alpha(SANDSTONE_MORTAR, 0.34 + (-light_dot) * 0.18)
        };
        mesh.push_world_quad_gradient(
            cam,
            [a_in, b_in, b_inner_bevel, a_inner_bevel],
            [bevel_col; 4],
        );

        let seams: u8 = if idx % 2 == 0 { 2 } else { 1 };
        for s in 1..=seams {
            let frac = f32::from(s) / f32::from(seams + 1);
            let p0 = [
                a_inner_bevel[0] + (b_inner_bevel[0] - a_inner_bevel[0]) * frac,
                a_inner_bevel[1] + (b_inner_bevel[1] - a_inner_bevel[1]) * frac,
            ];
            let p1 = [
                a_outer_bevel[0] + (b_outer_bevel[0] - a_outer_bevel[0]) * frac,
                a_outer_bevel[1] + (b_outer_bevel[1] - a_outer_bevel[1]) * frac,
            ];
            mesh.push_world_segment(cam, p0, p1, 0.045, seam_col);
        }
    }

    // 3. Carved sandstone & bronze pillar caps anchored on all 8 chamfer vertices.
    let cap_half = t * 0.50;
    for (&v_mid, (&v_in, &v_out)) in mid.iter().zip(inner.iter().zip(outer.iter())) {
        let angle = (v_out[1] - v_in[1]).atan2(v_out[0] - v_in[0]);
        mesh.push_world_oriented_rect(
            cam,
            v_mid,
            cap_half + 0.08,
            cap_half + 0.08,
            angle,
            ARENA_INK_OUTLINE,
        );
        mesh.push_world_oriented_rect(cam, v_mid, cap_half, cap_half, angle, ARENA_STONE_BASE);
        mesh.push_world_oriented_rect(
            cam,
            v_mid,
            cap_half * 0.72,
            cap_half * 0.72,
            angle,
            BRONZE_BORDER,
        );
        mesh.push_world_oriented_rect(
            cam,
            v_mid,
            cap_half * 0.44,
            cap_half * 0.44,
            angle,
            ARENA_STONE_LIGHT,
        );
    }
}

fn draw_drop_shadows(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    arena: &ArenaConfig,
    prefab_poses: &BTreeMap<&str, ([f32; 2], f32)>,
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    snapshot: &RenderSnapshot,
    fx: &FxState,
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
        let draw_pos = jittered_world_pos(cam, body.position, fx, &body.id);
        let shadow_pos = [
            draw_pos[0] + DROP_SHADOW_OFFSET_M[0],
            draw_pos[1] + DROP_SHADOW_OFFSET_M[1],
        ];
        let body_r = effective_body_radius(body, cfg);
        let size_ratio = body_size_ratio(body, cfg);
        let base_wlen = effective_base_weapon_length(body, cfg);
        mesh.push_world_circle(cam, shadow_pos, body_r, 24, shadow_color);
        let blade_len = weapon_visual_length(cfg.weapon.archetype, base_wlen, body.weapon_scale);
        let shadow_half_t = if cfg.weapon.archetype == WeaponArchetype::RapidSlash {
            cfg.weapon.weapon_thickness * 0.40 * size_ratio
        } else {
            weapon_visual_half_thickness(
                cfg.weapon.archetype,
                cfg.weapon.weapon_thickness,
                body.weapon_scale,
            ) * size_ratio
                * 1.10
        };
        mesh.push_world_blade(
            cam,
            shadow_pos,
            body_r,
            blade_len,
            shadow_half_t,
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
                let segs = segments.max(8);
                let half_step = PI / f32::from(segs);
                let cos_half = half_step.cos().max(0.5);
                let start_angle = rot + half_step;
                let inner_r = (outer_radius - wall_thickness).max(1.0);
                // Thick dark ink outline around beveled N-gon stone wall.
                mesh.push_world_polygon_ring(
                    cam,
                    pos,
                    (inner_r - 0.10) / cos_half,
                    (outer_radius + 0.14) / cos_half,
                    segs,
                    start_angle,
                    ARENA_INK_OUTLINE,
                );
                // Weathered stone wall body.
                mesh.push_world_polygon_ring(
                    cam,
                    pos,
                    inner_r / cos_half,
                    outer_radius / cos_half,
                    segs,
                    start_angle,
                    ARENA_STONE_SHADOW,
                );
                // Lit top stone bevel.
                mesh.push_world_polygon_ring(
                    cam,
                    pos,
                    (inner_r + wall_thickness * 0.16) / cos_half,
                    (outer_radius - wall_thickness * 0.18) / cos_half,
                    segs,
                    start_angle,
                    ARENA_STONE_BASE,
                );
            }
            PrefabKind::ChamferedSquare {
                half_extent,
                chamfer,
                wall_thickness,
            } => {
                draw_chamfered_square_walls(
                    mesh,
                    cam,
                    pos,
                    rot,
                    half_extent,
                    chamfer,
                    wall_thickness,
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
fn draw_orb_motion_trails(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    orb_palettes: &BTreeMap<&str, OrbPalette>,
    snapshot: &RenderSnapshot,
    fx: &FxState,
    selection: Option<&PreviewSelection<'_>>,
) {
    let mut scratch: Vec<[f32; 2]> = Vec::with_capacity(crate::fx::MAX_ORB_TRAIL_SAMPLES + 1);
    for body in &snapshot.bodies {
        if selection.is_some_and(|s| body.id != s.runner_id) {
            continue;
        }
        if body.eliminated {
            continue;
        }
        let Some(cfg) = contestant_map.get(body.id.as_str()) else {
            continue;
        };
        let Some(samples) = fx.orb_trails.get(&body.id) else {
            continue;
        };
        if samples.len() < 2 {
            continue;
        }
        // Check actual center-to-center motion first so stationary orbs never emit a phantom tail.
        let mut center_dist = 0.0_f32;
        let mut first_dir: Option<([f32; 2], [f32; 2])> = None;
        let mut prev: Option<[f32; 2]> = None;
        for &pt in samples {
            if let Some(p0) = prev {
                let dx = pt[0] - p0[0];
                let dy = pt[1] - p0[1];
                let seg = dx.hypot(dy);
                center_dist += seg;
                if first_dir.is_none() && seg >= 1e-3 {
                    first_dir = Some((p0, [dx / seg, dy / seg]));
                }
            }
            prev = Some(pt);
        }
        let Some((oldest, dir)) = first_dir else {
            continue;
        };
        if center_dist < 0.04 {
            continue;
        }
        let pal = orb_palettes
            .get(body.id.as_str())
            .copied()
            .unwrap_or_else(|| orb_palette_for_weapon(&cfg.weapon.id, &cfg.weapon.color_hex));
        let body_r = effective_body_radius(body, cfg);
        // Anchor the tail tip at the oldest orb's trailing rim so the 5-sample swept silhouette
        // stays visibly legible behind the fighter body at `7.0..=13.5 m/s` cruising speeds.
        scratch.clear();
        scratch.push([
            oldest[0] - dir[0] * (body_r * 1.05),
            oldest[1] - dir[1] * (body_r * 1.05),
        ]);
        scratch.extend(samples.iter().copied());
        mesh.push_world_tapered_trail(
            cam,
            &scratch,
            body_r * 0.25,
            body_r * 0.90,
            with_alpha(pal.ring, 0.23),
        );
    }
}

#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn draw_weapon_slash_trails(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    orb_palettes: &BTreeMap<&str, OrbPalette>,
    snapshot: &RenderSnapshot,
    fx: &FxState,
    selection: Option<&PreviewSelection<'_>>,
) {
    for body in &snapshot.bodies {
        if selection.is_some_and(|s| body.id != s.runner_id) {
            continue;
        }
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

        let pal = orb_palettes
            .get(body.id.as_str())
            .copied()
            .unwrap_or_else(|| orb_palette_for_weapon(&cfg.weapon.id, &cfg.weapon.color_hex));
        let accent = pal.ring;
        let rim_highlight = pal.highlight;
        let total_segs = (samples.len() - 1) as f32;
        let is_giant_weapon = matches!(
            cfg.weapon.archetype,
            WeaponArchetype::HeavyCrush | WeaponArchetype::Shield
        );
        let body_r = effective_body_radius(body, cfg);
        let inner_r = body_r
            + if cfg.weapon.archetype == WeaponArchetype::RapidSlash {
                0.28
            } else if is_giant_weapon && body.weapon_scale > 1.25 {
                0.22
            } else {
                0.34
            };
        let trail_boost = if is_giant_weapon && body.weapon_scale > 1.25 {
            1.18
        } else {
            1.0
        };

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

            let base_wlen = effective_base_weapon_length(body, cfg);
            let outer_r0 =
                body_r + weapon_visual_length(cfg.weapon.archetype, base_wlen, s0.weapon_scale);
            let outer_r1 =
                body_r + weapon_visual_length(cfg.weapon.archetype, base_wlen, s1.weapon_scale);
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

                // Quadratic fade along tail so leading edge behind blade reads crisp & vivid.
                let alpha0 = ((t0 * t0) * 0.36 * trail_boost).min(0.60);
                let alpha1 = ((t1 * t1) * 0.44 * trail_boost).min(0.68);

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

                // Crisp fighter-tinted bright outer slash arc rim near the blade tip.
                let rim_frac = if is_giant_weapon && body.weapon_scale > 1.25 {
                    0.70
                } else {
                    0.78
                };
                let rim_r0 = inner_r + (r0 - inner_r) * rim_frac;
                let rim_r1 = inner_r + (r1 - inner_r) * rim_frac;
                let rim_in0 = [p0[0] + cos0 * rim_r0, p0[1] + sin0 * rim_r0];
                let rim_in1 = [p1[0] + cos1 * rim_r1, p1[1] + sin1 * rim_r1];
                mesh.push_world_quad_gradient(
                    cam,
                    [rim_in0, outer0, outer1, rim_in1],
                    [
                        with_alpha(rim_highlight, alpha0 * 0.20),
                        with_alpha(rim_highlight, alpha0 * 0.78),
                        with_alpha(rim_highlight, alpha1 * 0.78),
                        with_alpha(rim_highlight, alpha1 * 0.20),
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

#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::cast_precision_loss
)]
fn draw_runner_and_weapon(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    body: &BodySnapshot,
    cfg: &ContestantConfig,
    draw_pos: [f32; 2],
    palette: OrbPalette,
    is_solid_flash: bool,
    tick: u64,
    selection: Option<&PreviewSelection<'_>>,
) {
    let accent = palette.ring;
    let body_r = effective_body_radius(body, cfg);
    let size_ratio = body_size_ratio(body, cfg);
    let base_wlen = effective_base_weapon_length(body, cfg);
    let blade_len = weapon_visual_length(cfg.weapon.archetype, base_wlen, body.weapon_scale);
    let blade_half_t = weapon_visual_half_thickness(
        cfg.weapon.archetype,
        cfg.weapon.weapon_thickness,
        body.weapon_scale,
    ) * size_ratio;
    let is_boss = body.role == FighterRole::RaidBoss || cfg.role == FighterRole::RaidBoss;
    let outline_m = orb_ink_outline_m(is_boss, size_ratio);

    // 0. Boss grounded bronze-gold rim aura + Phase 2 Enrage dual pulsing ring (strictly non-neon,
    //    framed with dark ink contrast halos so they pop crisply over Warm Sandstone floor).
    if is_boss {
        let breath = ((tick as f32) * 0.14).sin() * 0.028;
        let aura_in = body_r + outline_m + 0.015;
        let aura_mid = aura_in + 0.115 + breath;
        let aura_out = aura_mid + 0.065;
        // Outer dark ink separator framing the bronze-gold Boss aura on warm sandstone.
        mesh.push_world_ring(
            cam,
            draw_pos,
            aura_out,
            aura_out + 0.045,
            36,
            with_alpha(ARENA_INK_OUTLINE, 0.56),
        );
        mesh.push_world_ring(
            cam,
            draw_pos,
            aura_in,
            aura_mid,
            36,
            with_alpha(GOLD_ACCENT, 0.84),
        );
        mesh.push_world_ring(
            cam,
            draw_pos,
            aura_mid,
            aura_out,
            36,
            with_alpha(BRONZE_BORDER, 0.88),
        );
        if body.enraged {
            let enrage_pulse = ((tick as f32) * 0.30).sin() * 0.05;
            let r_gold_in = body_r * 1.15 + enrage_pulse * 0.6;
            let r_gold_out = body_r * 1.24 + enrage_pulse * 0.6;
            let r_crim_in = body_r * 1.27 + enrage_pulse;
            let r_crim_out = body_r * 1.41 + enrage_pulse;
            mesh.push_world_ring(
                cam,
                draw_pos,
                r_crim_out,
                r_crim_out + 0.045,
                36,
                with_alpha(ARENA_INK_OUTLINE, 0.65),
            );
            mesh.push_world_ring(
                cam,
                draw_pos,
                r_crim_in,
                r_crim_out,
                36,
                with_alpha(BADGE_ELIM_RED, 0.94),
            );
            mesh.push_world_ring(
                cam,
                draw_pos,
                r_gold_out,
                r_crim_in,
                36,
                with_alpha(ARENA_INK_OUTLINE, 0.52),
            );
            mesh.push_world_ring(
                cam,
                draw_pos,
                r_gold_in,
                r_gold_out,
                36,
                with_alpha(GOLD_ACCENT, 0.95),
            );
        }
    }

    // 0.5. Flat 2D concentric aura when Ultimate Skill is active:
    // outer contestant-accent ring -> crisp `#1B1917` ink rim -> inner forged gold (`#F2B84B`) ring.
    // During diagnostic occurrence isolation, suppress the selected runner's Ultimate aura whenever
    // a different activation ordinal is active on the display snapshot.
    if body.ultimate_active_ticks > 0
        && selection.is_none_or(|s| body.id != s.runner_id || s.draw_signature)
    {
        let pulse = ((tick as f32) * 0.25).sin() * 0.05;
        mesh.push_world_ring(
            cam,
            draw_pos,
            body_r * 1.34 + pulse,
            body_r * 1.48 + pulse,
            32,
            with_alpha(accent, 0.82),
        );
        mesh.push_world_ring(
            cam,
            draw_pos,
            body_r * 1.25 + pulse * 0.6,
            body_r * 1.31 + pulse * 0.6,
            32,
            with_alpha(ARENA_INK_OUTLINE, 0.68),
        );
        mesh.push_world_ring(
            cam,
            draw_pos,
            body_r * 1.12 + pulse * 0.5,
            body_r * 1.24 + pulse * 0.5,
            32,
            with_alpha(ARENA_IMPACT_SPARK, 0.85),
        );
    }

    // 1. Archetype-distinct weapon silhouette with exposed hilt/crossguard outside `body_r`.
    match cfg.weapon.archetype {
        WeaponArchetype::RapidSlash => {
            mesh.push_world_katana_blade(
                cam,
                draw_pos,
                body_r,
                blade_len,
                blade_half_t,
                body.weapon_angle,
                accent,
            );
        }
        WeaponArchetype::HeavyCrush => {
            mesh.push_world_greatsword_blade(
                cam,
                draw_pos,
                body_r,
                blade_len,
                blade_half_t,
                body.weapon_scale * size_ratio,
                body.weapon_angle,
                accent,
            );
        }
        WeaponArchetype::ChargeParry => {
            mesh.push_world_gladius_blade(
                cam,
                draw_pos,
                body_r,
                blade_len,
                blade_half_t,
                body.weapon_angle,
                accent,
            );
        }
        WeaponArchetype::BattleAxe => {
            mesh.push_world_battle_axe(
                cam,
                draw_pos,
                body_r,
                blade_len,
                blade_half_t,
                body.weapon_angle,
                accent,
            );
        }
        WeaponArchetype::Spear => {
            mesh.push_world_spear(
                cam,
                draw_pos,
                body_r,
                blade_len,
                blade_half_t,
                body.weapon_angle,
                accent,
            );
        }
        WeaponArchetype::Shield => {
            mesh.push_world_shield(
                cam,
                draw_pos,
                body_r,
                blade_len,
                blade_half_t,
                body.weapon_scale * size_ratio,
                body.weapon_angle,
                accent,
            );
        }
        WeaponArchetype::Bow => {
            mesh.push_world_bow(
                cam,
                draw_pos,
                body_r,
                blade_len,
                blade_half_t,
                body.weapon_angle,
                accent,
            );
        }
        WeaponArchetype::Wand => {
            mesh.push_world_wand(
                cam,
                draw_pos,
                body_r,
                blade_len,
                blade_half_t,
                body.weapon_angle,
                accent,
            );
        }
    }

    let speed = body.velocity[0].hypot(body.velocity[1]);
    let look_offset = if speed > 0.35 {
        let look_frac = if body_r < 0.50 { 0.065 } else { 0.09 };
        let scale = (body_r * look_frac) / speed;
        [body.velocity[0] * scale, body.velocity[1] * scale]
    } else {
        [0.0, 0.0]
    };

    // 2. Outer dark ink silhouette (`body_r + 0.09`) separating the vivid ring from sandstone.
    mesh.push_world_circle(cam, draw_pos, body_r + outline_m, 32, ARENA_INK_OUTLINE);

    if is_solid_flash {
        // 2–3 frame crisp solid-ivory impact flash + dark-ink squinted `> <` flinch eyes.
        mesh.push_world_circle(cam, draw_pos, body_r, 32, IMPACT_FLASH_IVORY);
        mesh.push_world_kurok_flinch_eyes(cam, draw_pos, body_r, look_offset);
        if is_boss {
            mesh.push_world_boss_crown(cam, draw_pos, body_r, body.enraged);
        }
        return;
    }

    // 3. Thick vivid cel-enamel signature ring (`0.70..1.00 * body_r`, zero neon bloom) +
    //    crisp top-left specular highlight arcs -> inner dark bevel -> deep matte black core.
    mesh.push_world_ring(cam, draw_pos, body_r * 0.70, body_r, 32, palette.ring);
    mesh.push_world_arc_ring(
        cam,
        draw_pos,
        body_r * 0.78,
        body_r * 0.93,
        115.0_f32.to_radians(),
        165.0_f32.to_radians(),
        10,
        with_alpha(palette.highlight, 0.86),
    );
    mesh.push_world_arc_ring(
        cam,
        draw_pos,
        body_r * 0.80,
        body_r * 0.91,
        172.0_f32.to_radians(),
        180.0_f32.to_radians(),
        4,
        with_alpha(palette.highlight, 0.78),
    );
    mesh.push_world_circle(cam, draw_pos, body_r * 0.70, 28, ARENA_INK_OUTLINE);
    mesh.push_world_circle(cam, draw_pos, body_r * 0.64, 28, ORB_CORE_BLACK);

    let hi_pos = [draw_pos[0] - body_r * 0.18, draw_pos[1] + body_r * 0.20];
    mesh.push_world_circle(cam, hi_pos, body_r * 0.14, 14, with_alpha(ON_SURFACE, 0.10));

    // 3.5. `@kurok2d`-style sharp eye silhouettes (fierce golden eyes when Phase 2 Enraged).
    if body.enraged {
        mesh.push_world_kurok_enraged_eyes(cam, draw_pos, body_r, look_offset);
    } else {
        mesh.push_world_kurok_eyes(cam, draw_pos, body_r, look_offset);
    }

    // 4. Upright Raid Boss crown anchored above the top orb rim (does not spin with blade).
    if is_boss {
        mesh.push_world_boss_crown(cam, draw_pos, body_r, body.enraged);
    }
}

/// Draws bold outlined integer HP readouts directly beneath each alive fighter.
///
/// Readouts are hidden on KO (`eliminated` or `hp <= 0.0`), transition cleanly across `> 60%`
/// (green), `30%..=60%` (amber), and `< 30%` (red), apply a deterministic micro scale-pop from
/// `fx.hit_flash_by_runner`, and clamp below the ball rim (never covering the body/eyes) while
/// staying strictly clear of the bottom HUD stats plaque.
#[allow(clippy::too_many_lines)]
fn draw_runner_hp_readouts(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    arena: &ArenaConfig,
    prefab_poses: &BTreeMap<&str, ([f32; 2], f32)>,
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    snapshot: &RenderSnapshot,
    fx: &FxState,
) {
    let raid_mode = is_raid_layout_map(contestant_map, snapshot);
    let hud_bottom_limit = match (cam.aspect, raid_mode) {
        (crate::AspectRatio::Vertical9x16, true) => 1264.0_f32,
        (crate::AspectRatio::Vertical9x16, false) => 1396.0_f32,
        (crate::AspectRatio::Widescreen16x9, true) => 918.0_f32,
        (crate::AspectRatio::Widescreen16x9, false) => cam.height_px - 58.0_f32,
    };
    let shadow_color = with_alpha(PARCHMENT_SHADOW, 0.72);
    let border_px = 1.6_f32;

    for body in &snapshot.bodies {
        if body.eliminated || !body.hp.is_finite() || body.hp <= 0.0 {
            continue;
        }
        let Some(cfg) = contestant_map.get(body.id.as_str()) else {
            continue;
        };
        let body_r = effective_body_radius(body, cfg);
        let is_boss = body.role == FighterRole::RaidBoss || cfg.role == FighterRole::RaidBoss;
        let outline_m = orb_ink_outline_m(is_boss, body_size_ratio(body, cfg));
        let hp_ratio = if body.max_hp > 0.0 {
            (body.hp / body.max_hp).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let fill_color = if hp_ratio > 0.60 {
            HP_TEXT_HEALTHY
        } else if hp_ratio >= 0.30 {
            HP_TEXT_MID
        } else {
            HP_TEXT_LOW
        };
        let hp_display = body.hp.ceil().clamp(0.0, 99_999.0);
        let label = format!("{hp_display:.0}");

        // Keep the diegetic readout rock-steady during hitstop (no victim jitter) while retaining
        // the deterministic hit-flash micro scale-pop so HP drops stay immediately legible.
        let draw_pos = body.position;
        let center_px = cam.world_to_screen_px(draw_pos);
        let rim_bottom_px =
            cam.world_to_screen_px([draw_pos[0], draw_pos[1] - body_r - outline_m])[1];
        let raw_top_y =
            cam.world_to_screen_px([draw_pos[0], draw_pos[1] - body_r - outline_m - 0.07])[1];

        let base_px = cam.meters_to_px(0.088).clamp(4.4, 6.1);
        let flash_ticks = fx.hit_flash_by_runner.get(&body.id).copied().unwrap_or(0);
        let pop = (f32::from(flash_ticks) / 8.0).clamp(0.0, 1.0);
        let mut px = base_px * (1.0 + 0.16 * pop);

        let pill_metrics = |font_px: f32| -> (f32, f32, f32, f32, f32, f32) {
            let outline = (font_px * 0.70).max(2.7);
            let tw = MeshBuilder::screen_text_width(&label, font_px);
            let th = font_px * 7.0;
            let pad_x = (font_px * 1.45).clamp(5.0, 10.0);
            let pad_y = (font_px * 0.45).clamp(1.5, 3.8);
            let outer_h = th + (outline + pad_y + border_px) * 2.0;
            (outline, tw, th, pad_x, pad_y, outer_h)
        };

        // When pinned flush against the bottom flat wall under max downward shake, shrink
        // proportionally so the capsule & digits stay strictly between the ball rim and bottom HUD.
        let avail_h = (hud_bottom_limit - rim_bottom_px - 2.0).max(20.0);
        for _ in 0..3 {
            let (_, _, _, _, _, outer_h) = pill_metrics(px);
            if outer_h <= avail_h || px <= 2.4 {
                break;
            }
            px = (px * (avail_h / outer_h)).clamp(2.4, px);
        }

        let (outline_reach, text_w, text_h, pill_pad_x, pill_pad_y, _) = pill_metrics(px);
        let pill_w = text_w + (outline_reach + pill_pad_x) * 2.0;
        let pill_h = text_h + (outline_reach + pill_pad_y) * 2.0;
        let v_margin = outline_reach + pill_pad_y + border_px;

        let min_top_y = rim_bottom_px + v_margin + 1.0;
        let hud_max_top_y = (hud_bottom_limit - text_h - v_margin).max(rim_bottom_px + 1.0);
        let top_y = raw_top_y.max(min_top_y).min(hud_max_top_y);

        let half_span = pill_w * 0.5 + border_px + 1.0;
        let (min_x, max_x) = arena_hp_horizontal_bounds(cam, arena, prefab_poses, half_span);
        let cx = center_px[0].clamp(min_x, max_x);
        let pill_cy = top_y + text_h * 0.5;

        mesh.push_screen_pill(cam, [cx, pill_cy], pill_w, pill_h, HP_PILL_BG);
        mesh.push_screen_pill_outline(
            cam,
            [cx, pill_cy],
            pill_w,
            pill_h,
            border_px,
            HP_PILL_BORDER,
        );
        mesh.push_screen_text_centered_bold_outlined(
            cam,
            &label,
            cx,
            top_y,
            px,
            fill_color,
            ARENA_INK_OUTLINE,
            Some(shadow_color),
        );
    }
}

fn arena_hp_horizontal_bounds(
    cam: Camera2D,
    arena: &ArenaConfig,
    prefab_poses: &BTreeMap<&str, ([f32; 2], f32)>,
    half_span: f32,
) -> (f32, f32) {
    let screen_min = (20.0 + half_span).min(cam.width_px * 0.5);
    let screen_max = (cam.width_px - 20.0 - half_span).max(screen_min);
    let mut left_px = f32::INFINITY;
    let mut right_px = f32::NEG_INFINITY;
    for node in &arena.nodes {
        let (pos, rot) = prefab_poses.get(node.id.as_str()).copied().unwrap_or((
            node.anchor_position.unwrap_or([0.0, 0.0]),
            node.rotation_deg.to_radians(),
        ));
        match node.prefab {
            PrefabKind::ChamferedSquare {
                half_extent,
                chamfer,
                ..
            } => {
                for v in chamfered_square_world_vertices(pos, rot, half_extent, chamfer) {
                    let sx = cam.world_to_screen_px(v)[0];
                    left_px = left_px.min(sx);
                    right_px = right_px.max(sx);
                }
            }
            PrefabKind::ColosseumRing { outer_radius, .. } => {
                let c = cam.world_to_screen_px(pos)[0];
                let r = cam.meters_to_px(outer_radius);
                left_px = left_px.min(c - r);
                right_px = right_px.max(c + r);
            }
            PrefabKind::StoneSpawnPit { .. } | PrefabKind::RotatingIronCog { .. } => {}
        }
    }
    if left_px.is_finite() && right_px.is_finite() && right_px > left_px {
        let min_x = (left_px - 8.0 + half_span).max(screen_min);
        let max_x = (right_px + 8.0 - half_span).min(screen_max).max(min_x);
        (min_x, max_x)
    } else {
        (screen_min, screen_max)
    }
}

#[allow(clippy::cast_precision_loss)]
#[allow(clippy::too_many_arguments)]
fn draw_projectiles(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    orb_palettes: &BTreeMap<&str, OrbPalette>,
    snapshot: &RenderSnapshot,
    fx: &FxState,
    raid_mode: bool,
    selection: Option<&PreviewSelection<'_>>,
) {
    for proj in &snapshot.projectiles {
        if selection.is_some_and(|s| proj.owner_id != s.runner_id) {
            continue;
        }
        let (accent, highlight) = orb_palettes
            .get(proj.owner_id.as_str())
            .map(|p| (p.ring, p.highlight))
            .or_else(|| {
                contestant_map.get(proj.owner_id.as_str()).map(|cfg| {
                    let pal = orb_palette_for_weapon(&cfg.weapon.id, &cfg.weapon.color_hex);
                    (pal.ring, pal.highlight)
                })
            })
            .unwrap_or((PRIMARY, IMPACT_FLASH_IVORY));
        let owner_role = contestant_map
            .get(proj.owner_id.as_str())
            .map_or(FighterRole::Normal, |c| c.role);
        let thickness_mult = signature_thickness_mult(raid_mode, owner_role);
        let pos = [proj.x, proj.y];
        match proj.kind {
            ProjectileKind::Arrow => {
                // Crisp tapered arrow tail for fast Cyclone Volley / Hunter Shot readability.
                if let Some(samples) = fx.projectile_trails.get(&proj.id)
                    && samples.len() >= 2
                {
                    let total = (samples.len() - 1) as f32;
                    for i in 0..(samples.len() - 1) {
                        if let (Some(&a), Some(&b)) = (samples.get(i), samples.get(i + 1)) {
                            let frac = ((i + 1) as f32) / total;
                            mesh.push_world_segment(
                                cam,
                                a,
                                b,
                                (0.065 * thickness_mult) * (0.40 + 0.60 * frac),
                                with_alpha(highlight, 0.36 * frac),
                            );
                        }
                    }
                }
                let angle = proj.vy.atan2(proj.vx);
                mesh.push_world_arrow_projectile(cam, pos, proj.radius, angle, accent);
            }
            ProjectileKind::ArcaneOrb => {
                // Short flat non-neon trail behind bouncing crystalline orb.
                if let Some(samples) = fx.projectile_trails.get(&proj.id)
                    && samples.len() >= 2
                {
                    let total = (samples.len() - 1) as f32;
                    for i in 0..(samples.len() - 1) {
                        if let (Some(&a), Some(&b)) = (samples.get(i), samples.get(i + 1)) {
                            let frac = ((i + 1) as f32) / total;
                            mesh.push_world_segment(
                                cam,
                                a,
                                b,
                                proj.radius * (0.45 + 0.65 * frac) * thickness_mult.min(1.15),
                                with_alpha(accent, 0.42 * frac),
                            );
                        }
                    }
                }
                mesh.push_world_arcane_orb_projectile(
                    cam,
                    pos,
                    proj.radius,
                    proj.bounce_count,
                    accent,
                    highlight,
                );
            }
            ProjectileKind::CrescentSlash => {
                let angle = proj.vy.atan2(proj.vx);
                mesh.push_world_crescent_slash_projectile(
                    cam,
                    pos,
                    proj.radius,
                    angle,
                    accent,
                    highlight,
                    thickness_mult,
                );
            }
        }
    }
}

const fn signature_thickness_mult(raid_mode: bool, role: FighterRole) -> f32 {
    if !raid_mode {
        return 1.0;
    }
    match role {
        FighterRole::RaidBoss => 1.45,
        FighterRole::Raider => 0.75,
        FighterRole::Normal => 1.0,
    }
}

fn draw_signature_effects(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    orb_palettes: &BTreeMap<&str, OrbPalette>,
    (snapshot, fx): (&RenderSnapshot, &FxState),
    raid_mode: bool,
    selection: Option<&PreviewSelection<'_>>,
) {
    for eff in &snapshot.signature_effects {
        if selection.is_some_and(|s| !s.draw_signature || eff.runner_id != s.runner_id) {
            continue;
        }
        let role = contestant_map
            .get(eff.runner_id.as_str())
            .map_or(FighterRole::Normal, |c| c.role);
        let t_mult = signature_thickness_mult(raid_mode, role);
        let base_pal = orb_palettes
            .get(eff.runner_id.as_str())
            .copied()
            .or_else(|| {
                contestant_map
                    .get(eff.runner_id.as_str())
                    .map(|c| orb_palette_for_weapon(&c.weapon.id, &c.weapon.color_hex))
            })
            .unwrap_or_else(|| orb_palette_for_weapon("colosseum_gladius", "#C48A3E"));

        let (primary, secondary) = if raid_mode && role == FighterRole::RaidBoss {
            (BADGE_ELIM_RED, GOLD_ACCENT)
        } else {
            (base_pal.ring, base_pal.highlight)
        };

        let colors = [primary, secondary];
        match eff.kind {
            SignatureKind::CycloneVolley => {
                draw_sig_cyclone_volley(mesh, cam, eff, colors, t_mult, &snapshot.bodies);
            }
            SignatureKind::TripleSkewer => {
                draw_sig_triple_skewer(mesh, cam, eff, colors, t_mult, &snapshot.bodies);
            }
            SignatureKind::GladiatorCrescent => {
                draw_sig_gladiator_crescent(mesh, cam, eff, colors, t_mult, &snapshot.bodies);
            }
            SignatureKind::IaidoFlashCut => draw_sig_iaido_flash_cut(
                mesh,
                cam,
                eff,
                colors,
                t_mult,
                (&snapshot.bodies, fx, contestant_map),
            ),
            SignatureKind::SeismicCleave => {
                draw_sig_seismic_cleave(mesh, cam, eff, colors, t_mult, &snapshot.bodies);
            }
            SignatureKind::AegisBastionNova => {
                draw_sig_aegis_bastion_nova(mesh, cam, eff, colors, t_mult, &snapshot.bodies);
            }
            SignatureKind::StarfallRicochet => {
                draw_sig_starfall_ricochet(mesh, cam, eff, colors, t_mult, &snapshot.bodies);
            }
            SignatureKind::GuillotineRampage => {
                draw_sig_guillotine_rampage(mesh, cam, eff, colors, t_mult, &snapshot.bodies);
            }
        }
    }
}

#[cfg(test)]
mod cyclone_geometry_tests {
    use super::*;
    use crate::mesh::VERTEX_STRIDE_BYTES;
    use sim_core::{CompiledMatch, SimulationWorld, build_duel_match};

    fn effect(phase: SignaturePhase, progress: f32, step_index: u8) -> SignatureEffectSnapshot {
        SignatureEffectSnapshot {
            runner_id: "titan_bow".into(),
            kind: SignatureKind::CycloneVolley,
            phase,
            progress,
            origin: [0.0, 0.0],
            target_pos: [0.0, 0.0],
            angle_rad: 0.0,
            radius_m: 1.9,
            step_index,
            empowered: false,
        }
    }

    fn camera() -> Camera2D {
        Camera2D::screen_only(crate::RenderConfig::new(crate::AspectRatio::Widescreen16x9))
    }

    fn render_with(
        eff: SignatureEffectSnapshot,
        role: FighterRole,
        eliminated: bool,
        enemy_pos: Option<[f32; 2]>,
    ) -> MeshBuilder {
        let mut config = build_duel_match(48_209, "titan_bow", "aegis_shield").unwrap();
        for c in &mut config.contestants {
            if c.id == "titan_bow" {
                c.role = role;
            } else if role == FighterRole::Raider {
                c.role = FighterRole::RaidBoss;
            }
        }
        let compiled = CompiledMatch::try_new(&config).unwrap();
        let mut snapshot = SimulationWorld::from_compiled(&compiled, 48_209)
            .unwrap()
            .snapshot();
        if let Some(caster) = snapshot.bodies.iter_mut().find(|b| b.id == "titan_bow") {
            caster.position = [0.0, 0.0];
            caster.role = role;
            caster.eliminated = eliminated;
        }
        if let Some(pos) = enemy_pos {
            if let Some(enemy) = snapshot.bodies.iter_mut().find(|b| b.id != "titan_bow") {
                enemy.position = pos;
                enemy.eliminated = false;
            }
        } else {
            snapshot.bodies.retain(|b| b.id == "titan_bow");
        }
        snapshot.signature_effects = vec![eff];
        let mut mesh = MeshBuilder::default();
        build_scene_mesh_selected(
            &mut mesh,
            camera(),
            &config.arena,
            &config.contestants,
            &snapshot,
            &FxState::default(),
            RenderTheme::Colosseum,
            None,
            None,
            Some(&PreviewSelection {
                runner_id: "titan_bow",
                context_runner_id: None,
                mode: DiagnosticLayerMode::OverlayOnly,
                draw_signature: true,
                owner_projectiles: false,
                global_fx: false,
            }),
        );
        mesh
    }

    fn triangles(mesh: &MeshBuilder) -> Vec<[[f32; 2]; 3]> {
        let cam = camera();
        let vertices: Vec<_> = mesh
            .vertex_bytes()
            .as_chunks::<VERTEX_STRIDE_BYTES>()
            .0
            .iter()
            .map(|bytes| {
                assert!(
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .all(|num| f32::from_le_bytes(*num).is_finite())
                );
                [
                    f32::from_le_bytes(bytes[..4].try_into().unwrap()) * cam.width_px / 80.0,
                    f32::from_le_bytes(bytes[4..8].try_into().unwrap()) * cam.height_px / 80.0,
                ]
            })
            .collect();
        mesh.index_bytes()
            .as_chunks::<12>()
            .0
            .iter()
            .map(|bytes| {
                std::array::from_fn(|i| {
                    vertices
                        [u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()) as usize]
                })
            })
            .collect()
    }

    #[test]
    fn cyclone_discards_non_finite_and_degenerate_inputs() {
        for invalid_radius in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let mut invalid = effect(SignaturePhase::Telegraph, 0.5, 0);
            invalid.radius_m = invalid_radius;
            assert_eq!(
                render_with(invalid, FighterRole::Normal, false, None).index_count(),
                0
            );
        }
        let mut nan_angle = effect(SignaturePhase::Active, 0.25, 2);
        nan_angle.angle_rad = f32::NAN;
        assert_eq!(
            render_with(nan_angle, FighterRole::Normal, false, None).index_count(),
            0
        );
    }

    #[test]
    fn cyclone_telegraph_is_directional_and_mirrors_aim() {
        let mut cue = effect(SignaturePhase::Telegraph, 0.6, 0);
        let fwd = triangles(&render_with(cue.clone(), FighterRole::Normal, false, None));
        assert_ne!(fwd.as_slice(), &[] as &[[[f32; 2]; 3]]);
        let fwd_n = f32::from(u16::try_from(fwd.len() * 3).unwrap_or(u16::MAX));
        let fwd_x: f32 = fwd.iter().flatten().map(|p| p[0]).sum::<f32>() / fwd_n;
        assert!(
            fwd_x > 0.05,
            "telegraph must point forward (mean_x={fwd_x})"
        );
        cue.angle_rad = PI;
        let rev = triangles(&render_with(cue, FighterRole::Normal, false, None));
        let rev_n = f32::from(u16::try_from(rev.len() * 3).unwrap_or(u16::MAX));
        let rev_x: f32 = rev.iter().flatten().map(|p| p[0]).sum::<f32>() / rev_n;
        assert!(
            rev_x < -0.05 && (fwd_x + rev_x).abs() < 1e-3,
            "reversing aim must mirror telegraph (fwd={fwd_x}, rev={rev_x})"
        );
    }

    #[test]
    fn cyclone_active_tracks_spin_and_step_repeats_on_hold_and_trims_for_raider() {
        let step1 = effect(SignaturePhase::Active, 0.15, 2);
        let mut step2 = step1.clone();
        step2.angle_rad = 1.2;
        step2.step_index = 4;
        let m1 = render_with(step1.clone(), FighterRole::Normal, false, None);
        let m2 = render_with(step2, FighterRole::Normal, false, None);
        assert!(m1.index_count() > 0 && m2.index_count() > 0);
        assert_ne!(m1.vertex_bytes(), m2.vertex_bytes());
        assert_eq!(
            m1.vertex_bytes(),
            render_with(step1.clone(), FighterRole::Normal, false, None).vertex_bytes()
        );
        let raider = render_with(step1, FighterRole::Raider, false, None);
        assert!(raider.index_count() > 0 && raider.index_count() < m1.index_count());
    }

    #[test]
    fn cyclone_detonate_fades_cleanly_and_clears_on_elimination() {
        let early = effect(SignaturePhase::Detonate, 0.25, 10);
        assert!(render_with(early.clone(), FighterRole::Normal, false, None).index_count() > 0);
        assert_eq!(
            render_with(early, FighterRole::Normal, true, None).index_count(),
            0
        );
        assert_eq!(
            render_with(
                effect(SignaturePhase::Detonate, 1.0, 10),
                FighterRole::Normal,
                false,
                None
            )
            .index_count(),
            0
        );
    }

    #[test]
    fn cyclone_clears_living_bodies_and_boss_crown() {
        let enemy_pos = [1.85, 0.0];
        let cue = effect(SignaturePhase::Active, 0.2, 3);
        let tris = triangles(&render_with(
            cue,
            FighterRole::Normal,
            false,
            Some(enemy_pos),
        ));
        assert_ne!(tris.as_slice(), &[] as &[[[f32; 2]; 3]]);
        for tri in tris {
            for i in 0..3 {
                let [ax, ay] = tri[i];
                let [bx, by] = tri[(i + 1) % 3];
                let (dx, dy) = (bx - ax, by - ay);
                let (cx, cy) = (enemy_pos[0] - ax, enemy_pos[1] - ay);
                let len_sq = dx * dx + dy * dy;
                let t = if len_sq > 1e-10 {
                    ((cx * dx + cy * dy) / len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                assert!((cx - t * dx).hypot(cy - t * dy) >= 0.64);
            }
        }
    }
}

fn draw_sig_cyclone_volley(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    eff: &SignatureEffectSnapshot,
    [primary, secondary]: [LinearColor; 2],
    thickness: f32,
    bodies: &[BodySnapshot],
) {
    if !eff.progress.is_finite()
        || !eff.angle_rad.is_finite()
        || !eff.radius_m.is_finite()
        || eff.radius_m <= 0.1
        || !eff.origin.into_iter().all(f32::is_finite)
        || !(0.75..=1.45).contains(&thickness)
        || !primary.into_iter().chain(secondary).all(f32::is_finite)
    {
        return;
    }
    let caster = bodies.iter().find(|body| body.id == eff.runner_id);
    if caster.is_some_and(|body| body.eliminated || !body.position.into_iter().all(f32::is_finite))
    {
        return;
    }
    let center = caster.map_or(eff.origin, |body| body.position);
    let caster_r = caster.map_or(0.55, |body| {
        if body.body_radius.is_finite() && body.body_radius > 0.0 {
            body.body_radius
        } else {
            0.55
        }
    });
    let boss_pad = if caster.is_some_and(|body| body.role == FighterRole::RaidBoss) {
        0.24
    } else {
        0.0
    };
    let progress = eff.progress.clamp(0.0, 1.0);
    let inner_floor = caster_r + boss_pad + 0.14;
    let base_r = eff.radius_m.clamp(inner_floor + 0.24, 3.2);
    let wind_tint = iaido_tint(ARENA_IRON_BASE, primary, 0.56);
    let edge_tint = iaido_tint(IMPACT_FLASH_IVORY, secondary, 0.25);

    match eff.phase {
        SignaturePhase::Telegraph => {
            draw_cyclone_telegraph(
                mesh,
                cam,
                eff.angle_rad,
                center,
                [progress, inner_floor, base_r, thickness],
                [wind_tint, edge_tint],
                bodies,
            );
        }
        SignaturePhase::Active => {
            draw_cyclone_active(
                mesh,
                cam,
                eff,
                center,
                [inner_floor, base_r, thickness],
                [wind_tint, edge_tint],
                bodies,
            );
        }
        SignaturePhase::Detonate => {
            let fade = (1.0 - progress).powi(2);
            if fade <= 0.01 {
                return;
            }
            let cur_r = (base_r * (1.02 + 0.22 * progress)).max(inner_floor + 0.16);
            let fin_count: u8 = if thickness < 1.0 { 2 } else { 3 };
            for idx in 0..fin_count {
                let lead =
                    eff.angle_rad + progress * 0.45 + f32::from(idx) * (TAU / f32::from(fin_count));
                push_cyclone_ribbon(
                    mesh,
                    cam,
                    center,
                    [lead - 0.85, lead],
                    [cur_r - 0.05 * thickness, cur_r + 0.08 * progress],
                    0.075 * thickness * fade.sqrt(),
                    with_alpha(wind_tint, 0.48 * fade),
                    inner_floor,
                    bodies,
                );
                push_cyclone_ribbon(
                    mesh,
                    cam,
                    center,
                    [lead - 0.35, lead],
                    [cur_r, cur_r + 0.08 * progress],
                    0.032 * thickness * fade.sqrt(),
                    with_alpha(edge_tint, 0.65 * fade),
                    inner_floor,
                    bodies,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_cyclone_telegraph(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    aim: f32,
    center: [f32; 2],
    [progress, inner_floor, base_r, thickness]: [f32; 4],
    [wind_tint, edge_tint]: [LinearColor; 2],
    bodies: &[BodySnapshot],
) {
    let cur_r = (base_r * (1.16 - 0.18 * progress)).max(inner_floor + 0.18);
    let alpha = 0.42 + 0.44 * progress;
    // Two asymmetric wind ribbons sweeping forward toward `aim` (readable bowstring draw).
    for sign in [-1.0_f32, 1.0_f32] {
        let start_a = aim + sign * (1.35 - 0.22 * progress);
        let end_a = aim + sign * 0.10;
        let span = if sign > 0.0 {
            [end_a, start_a]
        } else {
            [start_a, end_a]
        };
        push_cyclone_ribbon(
            mesh,
            cam,
            center,
            span,
            [cur_r + 0.10 * thickness, cur_r],
            (0.085 + 0.04 * progress) * thickness,
            with_alpha(ARENA_INK_OUTLINE, 0.64 * alpha),
            inner_floor,
            bodies,
        );
        push_cyclone_ribbon(
            mesh,
            cam,
            center,
            span,
            [cur_r + 0.08 * thickness, cur_r],
            (0.060 + 0.03 * progress) * thickness,
            with_alpha(wind_tint, 0.68 * alpha),
            inner_floor,
            bodies,
        );
    }
    push_cyclone_needle(
        mesh,
        cam,
        center,
        aim,
        [
            (cur_r - 0.08 * thickness).max(inner_floor),
            cur_r + (0.34 + 0.14 * progress) * thickness,
        ],
        (0.075 + 0.03 * progress) * thickness,
        [
            with_alpha(ARENA_INK_OUTLINE, 0.78 * alpha),
            with_alpha(edge_tint, 0.90 * alpha),
        ],
        bodies,
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_cyclone_active(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    eff: &SignatureEffectSnapshot,
    center: [f32; 2],
    [inner_floor, base_r, thickness]: [f32; 3],
    [wind_tint, edge_tint]: [LinearColor; 2],
    bodies: &[BodySnapshot],
) {
    let lead = eff.angle_rad;
    let cur_r = (base_r * 0.98).max(inner_floor + 0.18);
    // Primary sleek tapered slipstream ribbon trailing behind the current bow release angle.
    push_cyclone_ribbon(
        mesh,
        cam,
        center,
        [lead - 1.95, lead + 0.04],
        [cur_r * 0.90, cur_r + 0.04 * thickness],
        0.135 * thickness,
        with_alpha(ARENA_INK_OUTLINE, 0.68),
        inner_floor,
        bodies,
    );
    push_cyclone_ribbon(
        mesh,
        cam,
        center,
        [lead - 1.85, lead + 0.04],
        [cur_r * 0.91, cur_r + 0.03 * thickness],
        0.095 * thickness,
        with_alpha(wind_tint, 0.68),
        inner_floor,
        bodies,
    );
    push_cyclone_ribbon(
        mesh,
        cam,
        center,
        [lead - 0.72, lead + 0.04],
        [cur_r * 0.96, cur_r + 0.04 * thickness],
        0.045 * thickness,
        with_alpha(edge_tint, 0.90),
        inner_floor,
        bodies,
    );

    // Secondary outer wind fins (2 for Normal/Boss, trimmed to 1 for Raider clarity in Raid).
    let fin_count: u8 = if thickness < 1.0 { 1 } else { 2 };
    for idx in 0..fin_count {
        let offset = 2.05 + f32::from(idx) * 2.05;
        let fin_lead = lead - offset;
        let fin_r = cur_r + (0.14 + 0.06 * f32::from(idx)) * thickness;
        push_cyclone_ribbon(
            mesh,
            cam,
            center,
            [fin_lead - 1.05, fin_lead],
            [fin_r - 0.10 * thickness, fin_r],
            0.072 * thickness,
            with_alpha(ARENA_INK_OUTLINE, 0.48),
            inner_floor,
            bodies,
        );
        push_cyclone_ribbon(
            mesh,
            cam,
            center,
            [fin_lead - 0.98, fin_lead],
            [fin_r - 0.09 * thickness, fin_r],
            0.048 * thickness,
            with_alpha(wind_tint, 0.56),
            inner_floor,
            bodies,
        );
    }

    // Crisp radial release needle aligned to current volley angle (scales with step pulse).
    if eff.step_index > 0 {
        let step_accent = 0.75 + 0.25 * f32::from(eff.step_index % 2);
        push_cyclone_needle(
            mesh,
            cam,
            center,
            lead,
            [
                (cur_r - 0.04 * thickness).max(inner_floor),
                cur_r + 0.34 * thickness * step_accent,
            ],
            0.068 * thickness,
            [
                with_alpha(ARENA_INK_OUTLINE, 0.72),
                with_alpha(edge_tint, 0.88),
            ],
            bodies,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn push_cyclone_ribbon(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    center: [f32; 2],
    [start_a, end_a]: [f32; 2],
    [start_r, end_r]: [f32; 2],
    max_width: f32,
    color: LinearColor,
    inner_floor: f32,
    bodies: &[BodySnapshot],
) {
    const SEGMENTS: u8 = 12;
    if color[3] <= 0.005 || max_width <= 0.004 || (end_a - start_a).abs() < 0.01 {
        return;
    }
    let sample = |idx: u8| {
        let u = f32::from(idx) / f32::from(SEGMENTS);
        let angle = start_a + (end_a - start_a) * u;
        let radius = (start_r + (end_r - start_r) * u).max(inner_floor + 0.06);
        let taper = (PI * u).sin().powf(0.75) * (0.35 + 0.65 * u);
        let half = (max_width * taper * 0.5).max(0.004);
        let r0 = (radius - half).max(inner_floor);
        let r1 = (radius + half).max(r0 + 0.006);
        let (s, c) = angle.sin_cos();
        [
            [center[0] + c * r0, center[1] + s * r0],
            [center[0] + c * r1, center[1] + s * r1],
        ]
    };
    let mut prev = sample(0);
    for idx in 1..=SEGMENTS {
        let next = sample(idx);
        let quad = [prev[0], prev[1], next[1], next[0]];
        push_starfall_quad(mesh, cam, quad, color, bodies);
        prev = next;
    }
}

#[allow(clippy::too_many_arguments)]
fn push_cyclone_needle(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    center: [f32; 2],
    angle: f32,
    [r0, r1]: [f32; 2],
    half_width: f32,
    [ink_color, edge_color]: [LinearColor; 2],
    bodies: &[BodySnapshot],
) {
    if r1 - r0 < 0.03 || half_width < 0.005 {
        return;
    }
    let (s, c) = angle.sin_cos();
    let pt = |along: f32, across: f32| {
        [
            center[0] + c * along - s * across,
            center[1] + s * along + c * across,
        ]
    };
    let mid = r0 + (r1 - r0) * 0.28;
    let ink_pad = 0.025;
    let ink = [
        pt((r0 - ink_pad).max(0.05), 0.0),
        pt(mid, -(half_width + ink_pad)),
        pt(r1 + ink_pad * 1.4, 0.0),
        pt(mid, half_width + ink_pad),
    ];
    push_starfall_quad(mesh, cam, ink, ink_color, bodies);
    let edge = [
        pt(r0, 0.0),
        pt(mid, -half_width),
        pt(r1, 0.0),
        pt(mid, half_width),
    ];
    push_starfall_quad(mesh, cam, edge, edge_color, bodies);
}

struct SpearStyle {
    origin: [f32; 2],
    dir: [f32; 2],
    floor: f32,
    reach: f32,
    thickness: f32,
    body: LinearColor,
    tip: LinearColor,
}

fn draw_sig_triple_skewer(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    eff: &SignatureEffectSnapshot,
    [primary, secondary]: [LinearColor; 2],
    thickness: f32,
    bodies: &[BodySnapshot],
) {
    if !eff.progress.is_finite()
        || !eff.angle_rad.is_finite()
        || !eff.radius_m.is_finite()
        || eff.radius_m <= 0.1
        || !eff.origin.into_iter().all(f32::is_finite)
        || !eff.target_pos.into_iter().all(f32::is_finite)
        || !(0.75..=1.45).contains(&thickness)
        || !primary.into_iter().chain(secondary).all(f32::is_finite)
    {
        return;
    }
    let caster = bodies.iter().find(|body| body.id == eff.runner_id);
    if caster.is_some_and(|body| body.eliminated || !body.position.into_iter().all(f32::is_finite))
    {
        return;
    }
    let caster_r = caster.map_or(0.55, |body| {
        if body.body_radius.is_finite() && body.body_radius > 0.0 {
            body.body_radius
        } else {
            0.55
        }
    });
    let boss_pad = if caster.is_some_and(|body| body.role == FighterRole::RaidBoss) {
        0.24
    } else {
        0.0
    };
    let progress = eff.progress.clamp(0.0, 1.0);
    let floor = caster_r + boss_pad + 0.16;
    let (s, c) = eff.angle_rad.sin_cos();
    let style = SpearStyle {
        origin: caster.map_or(eff.origin, |body| body.position),
        dir: [c, s],
        floor,
        reach: eff.radius_m.clamp(floor + 0.45, 5.4),
        thickness,
        body: iaido_tint(ARENA_IRON_BASE, primary, 0.62),
        tip: iaido_tint(IMPACT_FLASH_IVORY, secondary, 0.20),
    };

    match eff.phase {
        SignaturePhase::Telegraph => draw_spear_telegraph(mesh, cam, &style, progress, bodies),
        SignaturePhase::Active if eff.step_index == 0 => {
            draw_spear_dash(mesh, cam, eff, &style, progress, bodies);
        }
        SignaturePhase::Active => {
            draw_spear_thrust(mesh, cam, &style, progress, eff.step_index, bodies);
        }
        SignaturePhase::Detonate => draw_spear_detonate(mesh, cam, &style, progress, bodies),
    }
}

fn draw_spear_telegraph(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    style: &SpearStyle,
    progress: f32,
    bodies: &[BodySnapshot],
) {
    let alpha = 0.40 + 0.48 * progress;
    let end_d = (style.reach * (0.48 + 0.44 * progress)).max(style.floor + 0.35);
    let half_w = (0.055 + 0.025 * progress) * style.thickness;
    push_spear_lance(
        mesh,
        cam,
        style.origin,
        style.dir,
        [style.floor, end_d + 0.07 * style.thickness],
        [half_w + 0.035 * style.thickness, 0.0],
        with_alpha(ARENA_INK_OUTLINE, 0.72 * alpha),
        bodies,
    );
    push_spear_lance(
        mesh,
        cam,
        style.origin,
        style.dir,
        [style.floor, end_d],
        [half_w, 0.0],
        with_alpha(style.body, 0.80 * alpha),
        bodies,
    );
    push_spear_lance(
        mesh,
        cam,
        style.origin,
        style.dir,
        [style.floor + (end_d - style.floor) * 0.35, end_d],
        [half_w * 0.42, 0.0],
        with_alpha(style.tip, 0.88 * alpha),
        bodies,
    );
}

fn draw_spear_dash(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    eff: &SignatureEffectSnapshot,
    style: &SpearStyle,
    progress: f32,
    bodies: &[BodySnapshot],
) {
    let dx = eff.target_pos[0] - eff.origin[0];
    let dy = eff.target_pos[1] - eff.origin[1];
    let dist = dx.hypot(dy);
    if !dist.is_finite() || dist < 0.12 {
        return;
    }
    let dash_dir = [dx / dist, dy / dist];
    let alpha = 0.78 * (1.0 - 0.30 * progress);
    let half_w = 0.095 * style.thickness;
    push_spear_lance(
        mesh,
        cam,
        eff.origin,
        dash_dir,
        [0.0, dist],
        [half_w + 0.04 * style.thickness, half_w * 0.25],
        with_alpha(ARENA_INK_OUTLINE, 0.68 * alpha),
        bodies,
    );
    push_spear_lance(
        mesh,
        cam,
        eff.origin,
        dash_dir,
        [0.0, dist],
        [half_w, half_w * 0.16],
        with_alpha(style.body, 0.78 * alpha),
        bodies,
    );
    push_spear_lance(
        mesh,
        cam,
        eff.origin,
        dash_dir,
        [dist * 0.20, dist],
        [half_w * 0.42, 0.0],
        with_alpha(style.tip, 0.88 * alpha),
        bodies,
    );
}

fn draw_spear_thrust(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    style: &SpearStyle,
    progress: f32,
    step_index: u8,
    bodies: &[BodySnapshot],
) {
    // Fast 4-6 frame fade per thrust leaves crisp quiet gaps between steps 1, 2, and 3.
    let pulse = (1.0 - progress * 1.45).max(0.0);
    if pulse <= 0.01 {
        return;
    }
    let thrust_boost = if step_index >= 3 { 1.24 } else { 1.0 };
    let end_d = (style.reach * (0.86 + 0.14 * (1.0 - pulse))).max(style.floor + 0.45);
    let base_w = 0.135 * style.thickness * thrust_boost * (0.65 + 0.35 * pulse);
    push_spear_lance(
        mesh,
        cam,
        style.origin,
        style.dir,
        [style.floor, end_d + 0.08 * style.thickness],
        [base_w + 0.045 * style.thickness, 0.0],
        with_alpha(ARENA_INK_OUTLINE, 0.80 * pulse),
        bodies,
    );
    push_spear_lance(
        mesh,
        cam,
        style.origin,
        style.dir,
        [style.floor, end_d],
        [base_w, 0.0],
        with_alpha(style.body, 0.88 * pulse),
        bodies,
    );
    push_spear_lance(
        mesh,
        cam,
        style.origin,
        style.dir,
        [style.floor + (end_d - style.floor) * 0.18, end_d],
        [base_w * 0.44, 0.0],
        with_alpha(style.tip, 0.94 * pulse),
        bodies,
    );
    if style.thickness >= 1.0 {
        let perp = [-style.dir[1], style.dir[0]];
        let fleck_start = style.floor + (end_d - style.floor) * (0.42 + 0.18 * progress);
        let fleck_len = (0.34 + 0.08 * thrust_boost) * style.thickness;
        for side in [-1.0_f32, 1.0_f32] {
            let lat = side * (base_w + 0.14 * style.thickness);
            let fleck_origin = [
                style.origin[0] + perp[0] * lat,
                style.origin[1] + perp[1] * lat,
            ];
            push_spear_lance(
                mesh,
                cam,
                fleck_origin,
                style.dir,
                [fleck_start, (fleck_start + fleck_len).min(end_d)],
                [0.028 * style.thickness * thrust_boost, 0.0],
                with_alpha(style.tip, 0.72 * pulse),
                bodies,
            );
        }
    }
}

fn draw_spear_detonate(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    style: &SpearStyle,
    progress: f32,
    bodies: &[BodySnapshot],
) {
    // Clean longitudinal retraction along the spear axis (no radial ring or dust dot).
    let fade = (1.0 - progress).powi(2);
    if fade <= 0.01 {
        return;
    }
    let end_d = (style.floor + (style.reach - style.floor) * (1.0 - 0.58 * progress))
        .max(style.floor + 0.18);
    let half_w = 0.070 * style.thickness * fade.sqrt();
    push_spear_lance(
        mesh,
        cam,
        style.origin,
        style.dir,
        [style.floor, end_d],
        [half_w + 0.028 * style.thickness, 0.0],
        with_alpha(ARENA_INK_OUTLINE, 0.65 * fade),
        bodies,
    );
    push_spear_lance(
        mesh,
        cam,
        style.origin,
        style.dir,
        [style.floor, end_d],
        [half_w, 0.0],
        with_alpha(style.body, 0.72 * fade),
        bodies,
    );
}

#[allow(clippy::too_many_arguments)]
fn push_spear_lance(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    origin: [f32; 2],
    dir: [f32; 2],
    [start_d, end_d]: [f32; 2],
    [start_w, end_w]: [f32; 2],
    color: LinearColor,
    bodies: &[BodySnapshot],
) {
    const SEGMENTS: u8 = 8;
    if !(end_d > start_d && start_w.max(end_w) > 0.002) {
        return;
    }
    let perp = [-dir[1], dir[0]];
    let pair = |index: u8| {
        let t = f32::from(index) / f32::from(SEGMENTS);
        let d = start_d + (end_d - start_d) * t;
        let w = (start_w + (end_w - start_w) * t).max(0.0);
        let cx = origin[0] + dir[0] * d;
        let cy = origin[1] + dir[1] * d;
        [
            [cx + perp[0] * w, cy + perp[1] * w],
            [cx - perp[0] * w, cy - perp[1] * w],
        ]
    };
    let mut last = pair(0);
    for index in 1..=SEGMENTS {
        let next = pair(index);
        let quad = [last[0], last[1], next[1], next[0]];
        if seismic_clear(&quad, bodies) {
            let pts = quad.map(|p| cam.world_to_ndc(p));
            let area = (pts[1][0] - pts[0][0]) * (pts[2][1] - pts[0][1])
                - (pts[1][1] - pts[0][1]) * (pts[2][0] - pts[0][0]);
            if area.is_finite() && area.abs() > 1e-10 {
                let [a, b, c, d] = pts.map(|p| mesh.push_ndc_vertex(p, color));
                mesh.push_triangle(a, b, c);
                mesh.push_triangle(a, c, d);
            }
        }
        last = next;
    }
}

#[cfg(test)]
mod spear_geometry_tests {
    use super::*;
    use crate::mesh::VERTEX_STRIDE_BYTES;
    use sim_core::{CompiledMatch, SimulationWorld, build_duel_match};

    fn effect(
        phase: SignaturePhase,
        progress: f32,
        step_index: u8,
        origin: [f32; 2],
        target_pos: [f32; 2],
    ) -> SignatureEffectSnapshot {
        SignatureEffectSnapshot {
            runner_id: "primal_spear".into(),
            kind: SignatureKind::TripleSkewer,
            phase,
            progress,
            origin,
            target_pos,
            angle_rad: 0.0,
            radius_m: 3.1,
            step_index,
            empowered: false,
        }
    }

    fn camera() -> Camera2D {
        Camera2D::screen_only(crate::RenderConfig::new(crate::AspectRatio::Widescreen16x9))
    }

    fn render_with(
        eff: SignatureEffectSnapshot,
        role: FighterRole,
        eliminated: bool,
        enemy_pos: Option<[f32; 2]>,
    ) -> MeshBuilder {
        let mut config = build_duel_match(48_209, "primal_spear", "aegis_shield").unwrap();
        for c in &mut config.contestants {
            if c.id == "primal_spear" {
                c.role = role;
            } else if role == FighterRole::Raider {
                c.role = FighterRole::RaidBoss;
            }
        }
        let compiled = CompiledMatch::try_new(&config).unwrap();
        let mut snapshot = SimulationWorld::from_compiled(&compiled, 48_209)
            .unwrap()
            .snapshot();
        if let Some(caster) = snapshot.bodies.iter_mut().find(|b| b.id == "primal_spear") {
            caster.position = [0.0, 0.0];
            caster.role = role;
            caster.eliminated = eliminated;
        }
        if let Some(pos) = enemy_pos {
            if let Some(enemy) = snapshot.bodies.iter_mut().find(|b| b.id != "primal_spear") {
                enemy.position = pos;
                enemy.eliminated = false;
            }
        } else {
            snapshot.bodies.retain(|b| b.id == "primal_spear");
        }
        snapshot.signature_effects = vec![eff];
        let mut mesh = MeshBuilder::default();
        build_scene_mesh_selected(
            &mut mesh,
            camera(),
            &config.arena,
            &config.contestants,
            &snapshot,
            &FxState::default(),
            RenderTheme::Colosseum,
            None,
            None,
            Some(&PreviewSelection {
                runner_id: "primal_spear",
                context_runner_id: None,
                mode: DiagnosticLayerMode::OverlayOnly,
                draw_signature: true,
                owner_projectiles: false,
                global_fx: false,
            }),
        );
        mesh
    }

    fn triangles(mesh: &MeshBuilder) -> Vec<[[f32; 2]; 3]> {
        let cam = camera();
        let vertices: Vec<_> = mesh
            .vertex_bytes()
            .as_chunks::<VERTEX_STRIDE_BYTES>()
            .0
            .iter()
            .map(|bytes| {
                assert!(
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .all(|num| f32::from_le_bytes(*num).is_finite())
                );
                [
                    f32::from_le_bytes(bytes[..4].try_into().unwrap()) * cam.width_px / 80.0,
                    f32::from_le_bytes(bytes[4..8].try_into().unwrap()) * cam.height_px / 80.0,
                ]
            })
            .collect();
        mesh.index_bytes()
            .as_chunks::<12>()
            .0
            .iter()
            .map(|bytes| {
                std::array::from_fn(|i| {
                    vertices
                        [u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()) as usize]
                })
            })
            .collect()
    }

    fn max_abs_y(tris: &[[[f32; 2]; 3]]) -> f32 {
        tris.iter()
            .flatten()
            .map(|p| p[1].abs())
            .fold(0.0_f32, f32::max)
    }

    #[test]
    fn spear_rejects_degenerate_eliminated_and_completed_detonate() {
        for bad in [
            SignatureEffectSnapshot {
                progress: f32::NAN,
                ..effect(SignaturePhase::Active, 0.2, 1, [0.0, 0.0], [3.1, 0.0])
            },
            SignatureEffectSnapshot {
                angle_rad: f32::INFINITY,
                ..effect(SignaturePhase::Active, 0.2, 1, [0.0, 0.0], [3.1, 0.0])
            },
            SignatureEffectSnapshot {
                radius_m: 0.05,
                ..effect(SignaturePhase::Active, 0.2, 1, [0.0, 0.0], [3.1, 0.0])
            },
            SignatureEffectSnapshot {
                origin: [f32::NAN, 0.0],
                ..effect(SignaturePhase::Telegraph, 0.4, 0, [0.0, 0.0], [3.1, 0.0])
            },
            effect(SignaturePhase::Detonate, 1.0, 3, [0.0, 0.0], [3.1, 0.0]),
        ] {
            let mesh = render_with(bad, FighterRole::Normal, false, None);
            assert_eq!(mesh.vertex_bytes(), [] as [u8; 0]);
        }
        let elim = render_with(
            effect(SignaturePhase::Active, 0.2, 1, [0.0, 0.0], [3.1, 0.0]),
            FighterRole::Normal,
            true,
            None,
        );
        assert_eq!(elim.vertex_bytes(), [] as [u8; 0]);
    }

    #[test]
    fn spear_telegraph_and_dash_are_directional_bounded_and_clear_caster() {
        let tele = triangles(&render_with(
            effect(SignaturePhase::Telegraph, 0.6, 0, [0.0, 0.0], [3.0, 0.0]),
            FighterRole::Normal,
            false,
            None,
        ));
        assert_ne!(tele, [] as [[[f32; 2]; 3]; 0]);
        for tri in &tele {
            for p in tri {
                assert!(p[0] > 0.60, "telegraph must clear caster body: {p:?}");
            }
        }

        let dash_none = render_with(
            effect(SignaturePhase::Active, 0.5, 0, [0.0, 0.0], [0.02, 0.0]),
            FighterRole::Normal,
            false,
            None,
        );
        assert_eq!(dash_none.vertex_bytes(), [] as [u8; 0]);

        let dash = triangles(&render_with(
            effect(SignaturePhase::Active, 0.5, 0, [-2.4, 0.0], [0.0, 0.0]),
            FighterRole::Normal,
            false,
            None,
        ));
        assert_ne!(dash, [] as [[[f32; 2]; 3]; 0]);
        for tri in &dash {
            for p in tri {
                assert!(
                    p[0].hypot(p[1]) > 0.60,
                    "dash streak must clear caster body: {p:?}"
                );
            }
        }
    }

    #[test]
    fn spear_three_thrusts_have_quiet_gaps_stronger_third_and_raider_simplification() {
        let t1_early = triangles(&render_with(
            effect(SignaturePhase::Active, 0.1, 1, [0.0, 0.0], [3.1, 0.0]),
            FighterRole::Normal,
            false,
            None,
        ));
        let t3_early = triangles(&render_with(
            effect(SignaturePhase::Active, 0.1, 3, [0.0, 0.0], [3.1, 0.0]),
            FighterRole::Normal,
            false,
            None,
        ));
        assert_ne!(t1_early, [] as [[[f32; 2]; 3]; 0]);
        assert_ne!(t3_early, [] as [[[f32; 2]; 3]; 0]);
        assert!(
            max_abs_y(&t3_early) > max_abs_y(&t1_early) * 1.12,
            "third thrust should carry stronger edge weight: t1={}, t3={}",
            max_abs_y(&t1_early),
            max_abs_y(&t3_early)
        );

        let gap = render_with(
            effect(SignaturePhase::Active, 0.78, 1, [0.0, 0.0], [3.1, 0.0]),
            FighterRole::Normal,
            false,
            None,
        );
        assert_eq!(
            gap.vertex_bytes(),
            [] as [u8; 0],
            "thrust pulse must fade fast to leave quiet gaps between thrusts"
        );

        let raider_tris = triangles(&render_with(
            effect(SignaturePhase::Active, 0.1, 2, [0.0, 0.0], [3.1, 0.0]),
            FighterRole::Raider,
            false,
            None,
        ));
        assert_ne!(raider_tris, [] as [[[f32; 2]; 3]; 0]);
        assert!(
            raider_tris.len() < t1_early.len(),
            "raider should omit decorative air flecks: raider={}, normal={}",
            raider_tris.len(),
            t1_early.len()
        );
    }

    #[test]
    fn spear_thrust_clears_enemy_and_boss_crown_and_repeats_on_hold() {
        let eff = effect(SignaturePhase::Active, 0.15, 2, [0.0, 0.0], [3.1, 0.0]);
        let a = render_with(eff.clone(), FighterRole::Normal, false, None);
        let b = render_with(eff.clone(), FighterRole::Normal, false, None);
        assert_eq!(a.vertex_bytes(), b.vertex_bytes());

        let enemy_pos = [2.2, 0.0];
        let guarded = triangles(&render_with(
            eff,
            FighterRole::RaidBoss,
            false,
            Some(enemy_pos),
        ));
        assert_ne!(guarded, [] as [[[f32; 2]; 3]; 0]);
        for tri in &guarded {
            for p in tri {
                assert!(
                    (p[0] - enemy_pos[0]).hypot(p[1] - enemy_pos[1]) > 0.60,
                    "spear thrust must clear enemy body: {p:?}"
                );
                assert!(
                    p[0].hypot(p[1]) > 0.85,
                    "spear thrust must clear boss body + crown: {p:?}"
                );
            }
        }
    }
}

fn gladius_phase_params(
    eff: &SignatureEffectSnapshot,
    base_r: f32,
    floor: f32,
    thickness: f32,
) -> Option<(f32, f32, f32, f32, bool)> {
    let progress = eff.progress.clamp(0.0, 1.0);
    match eff.phase {
        SignaturePhase::Telegraph => Some((
            (base_r * (0.90 + 0.10 * progress)).max(floor + 0.26),
            0.62 + 0.26 * progress,
            (0.14 + 0.06 * progress) * thickness,
            0.46 + 0.44 * progress,
            false,
        )),
        SignaturePhase::Active => {
            let step = f32::from(eff.step_index.min(2));
            let step_boost = match eff.step_index {
                0 => 0.0,
                1 => 0.10,
                _ => 0.18,
            };
            Some((
                (base_r + step_boost * thickness).max(floor + 0.30),
                1.02 + 0.12 * step,
                (0.22 + 0.03 * step) * thickness,
                0.90,
                thickness >= 1.0,
            ))
        }
        SignaturePhase::Detonate => {
            let fade = (1.0 - progress).powi(2);
            (fade > 0.01).then(|| {
                (
                    (base_r * (1.04 - 0.14 * progress)).max(floor + 0.20),
                    0.95 * (1.0 - 0.35 * progress),
                    0.15 * thickness * fade.sqrt(),
                    0.82 * fade,
                    false,
                )
            })
        }
    }
}

fn draw_sig_gladiator_crescent(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    eff: &SignatureEffectSnapshot,
    [primary, secondary]: [LinearColor; 2],
    thickness: f32,
    bodies: &[BodySnapshot],
) {
    if !eff.progress.is_finite()
        || !eff.angle_rad.is_finite()
        || !eff.radius_m.is_finite()
        || eff.radius_m <= 0.1
        || !eff.origin.into_iter().all(f32::is_finite)
        || !(0.75..=1.45).contains(&thickness)
        || !primary.into_iter().chain(secondary).all(f32::is_finite)
    {
        return;
    }
    let caster = bodies.iter().find(|body| body.id == eff.runner_id);
    if caster.is_some_and(|body| body.eliminated || !body.position.into_iter().all(f32::is_finite))
    {
        return;
    }
    let caster_r = caster.map_or(0.55, |body| {
        if body.body_radius.is_finite() && body.body_radius > 0.0 {
            body.body_radius
        } else {
            0.55
        }
    });
    let boss_pad = if caster.is_some_and(|body| body.role == FighterRole::RaidBoss) {
        0.24
    } else {
        0.0
    };
    let floor = caster_r + boss_pad + 0.16;
    let base_r = eff.radius_m.clamp(floor + 0.35, 2.8);
    let Some((radius, span, width, alpha, emit_flecks)) =
        gladius_phase_params(eff, base_r, floor, thickness)
    else {
        return;
    };
    let center = caster.map_or(eff.origin, |body| body.position);
    let bronze_body = iaido_tint(ARENA_IRON_BASE, primary, 0.54);
    let ivory_rim = iaido_tint(IMPACT_FLASH_IVORY, secondary, 0.28);
    let ink = 0.048 * thickness;
    push_gladius_crescent(
        mesh,
        cam,
        center,
        [eff.angle_rad - span - 0.04, eff.angle_rad + span + 0.04],
        [radius + ink, width + ink * 1.9, floor],
        with_alpha(ARENA_INK_OUTLINE, 0.80 * alpha),
        bodies,
    );
    push_gladius_crescent(
        mesh,
        cam,
        center,
        [eff.angle_rad - span, eff.angle_rad + span],
        [radius, width, floor],
        with_alpha(bronze_body, 0.88 * alpha),
        bodies,
    );
    push_gladius_crescent(
        mesh,
        cam,
        center,
        [eff.angle_rad - span * 0.82, eff.angle_rad + span * 0.82],
        [radius, width * 0.34, floor],
        with_alpha(ivory_rim, 0.92 * alpha),
        bodies,
    );
    if emit_flecks {
        push_gladius_flecks(
            mesh,
            cam,
            center,
            eff.angle_rad,
            [radius + 0.06 * thickness, span, thickness],
            with_alpha(ivory_rim, 0.78 * alpha),
            bodies,
        );
    }
}

fn push_gladius_crescent(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    center: [f32; 2],
    [start, end]: [f32; 2],
    [outer_r, max_width, floor]: [f32; 3],
    color: LinearColor,
    bodies: &[BodySnapshot],
) {
    const SEGMENTS: u8 = 16;
    if !(end > start && outer_r > floor && max_width > 0.005) {
        return;
    }
    let slice = |index: u8| {
        let t = f32::from(index) / f32::from(SEGMENTS);
        let angle = start + (end - start) * t;
        // Opposed inner/outer curves converge cleanly to pointed tips at t=0 and t=1.
        let taper = (PI * t).sin();
        let w = max_width * taper;
        let r_out = outer_r - max_width * 0.14 * (1.0 - taper);
        let r_in = (r_out - w).max(floor);
        [
            seismic_point(center, angle, r_in),
            seismic_point(center, angle, r_out),
        ]
    };
    let mut last = slice(0);
    for index in 1..=SEGMENTS {
        let next = slice(index);
        let quad = [last[0], last[1], next[1], next[0]];
        if seismic_clear(&quad, bodies) {
            let pts = quad.map(|p| cam.world_to_ndc(p));
            let area = (pts[1][0] - pts[0][0]) * (pts[2][1] - pts[0][1])
                - (pts[1][1] - pts[0][1]) * (pts[2][0] - pts[0][0]);
            if area.is_finite() && area.abs() > 1e-10 {
                let [a, b, c, d] = pts.map(|p| mesh.push_ndc_vertex(p, color));
                mesh.push_triangle(a, b, c);
                mesh.push_triangle(a, c, d);
            }
        }
        last = next;
    }
}

fn push_gladius_flecks(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    center: [f32; 2],
    aim: f32,
    [radius, span, thickness]: [f32; 3],
    color: LinearColor,
    bodies: &[BodySnapshot],
) {
    for sign in [-1.0_f32, 1.0_f32] {
        let a = aim + sign * (span * 0.62);
        let len = 0.095 * thickness;
        let tri = [
            seismic_point(center, a - 0.03, radius),
            seismic_point(center, a + 0.05, radius + len),
            seismic_point(center, a + 0.02, radius - len * 0.35),
        ];
        if seismic_clear(&tri, bodies) {
            let [v0, v1, v2] = tri.map(|p| mesh.push_ndc_vertex(cam.world_to_ndc(p), color));
            mesh.push_triangle(v0, v1, v2);
        }
    }
}

#[cfg(test)]
mod gladius_geometry_tests {
    use super::*;
    use crate::mesh::VERTEX_STRIDE_BYTES;
    use sim_core::{CompiledMatch, SimulationWorld, build_duel_match};

    fn effect(phase: SignaturePhase, progress: f32, step_index: u8) -> SignatureEffectSnapshot {
        SignatureEffectSnapshot {
            runner_id: "colosseum_gladius".into(),
            kind: SignatureKind::GladiatorCrescent,
            phase,
            progress,
            origin: [0.0, 0.0],
            target_pos: [3.0, 0.0],
            angle_rad: 0.0,
            radius_m: 1.95,
            step_index,
            empowered: false,
        }
    }

    fn camera() -> Camera2D {
        Camera2D::screen_only(crate::RenderConfig::new(crate::AspectRatio::Widescreen16x9))
    }

    fn render_with(
        eff: SignatureEffectSnapshot,
        role: FighterRole,
        eliminated: bool,
        enemy_pos: Option<[f32; 2]>,
    ) -> MeshBuilder {
        let mut config = build_duel_match(48_209, "colosseum_gladius", "aegis_shield").unwrap();
        for c in &mut config.contestants {
            if c.id == "colosseum_gladius" {
                c.role = role;
            } else if role == FighterRole::Raider {
                c.role = FighterRole::RaidBoss;
            }
        }
        let compiled = CompiledMatch::try_new(&config).unwrap();
        let mut snapshot = SimulationWorld::from_compiled(&compiled, 48_209)
            .unwrap()
            .snapshot();
        if let Some(caster) = snapshot
            .bodies
            .iter_mut()
            .find(|b| b.id == "colosseum_gladius")
        {
            caster.position = [0.0, 0.0];
            caster.role = role;
            caster.eliminated = eliminated;
        }
        if let Some(pos) = enemy_pos {
            if let Some(enemy) = snapshot
                .bodies
                .iter_mut()
                .find(|b| b.id != "colosseum_gladius")
            {
                enemy.position = pos;
                enemy.eliminated = false;
            }
        } else {
            snapshot.bodies.retain(|b| b.id == "colosseum_gladius");
        }
        snapshot.signature_effects = vec![eff];
        let mut mesh = MeshBuilder::default();
        build_scene_mesh_selected(
            &mut mesh,
            camera(),
            &config.arena,
            &config.contestants,
            &snapshot,
            &FxState::default(),
            RenderTheme::Colosseum,
            None,
            None,
            Some(&PreviewSelection {
                runner_id: "colosseum_gladius",
                context_runner_id: None,
                mode: DiagnosticLayerMode::OverlayOnly,
                draw_signature: true,
                owner_projectiles: false,
                global_fx: false,
            }),
        );
        mesh
    }

    fn triangles(mesh: &MeshBuilder) -> Vec<[[f32; 2]; 3]> {
        let cam = camera();
        let vertices: Vec<_> = mesh
            .vertex_bytes()
            .as_chunks::<VERTEX_STRIDE_BYTES>()
            .0
            .iter()
            .map(|bytes| {
                assert!(
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .all(|num| f32::from_le_bytes(*num).is_finite())
                );
                [
                    f32::from_le_bytes(bytes[..4].try_into().unwrap()) * cam.width_px / 80.0,
                    f32::from_le_bytes(bytes[4..8].try_into().unwrap()) * cam.height_px / 80.0,
                ]
            })
            .collect();
        mesh.index_bytes()
            .as_chunks::<12>()
            .0
            .iter()
            .map(|bytes| {
                std::array::from_fn(|i| {
                    vertices
                        [u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()) as usize]
                })
            })
            .collect()
    }

    #[test]
    fn gladius_rejects_degenerate_eliminated_and_completed_detonate() {
        for bad in [
            SignatureEffectSnapshot {
                progress: f32::NAN,
                ..effect(SignaturePhase::Active, 0.4, 1)
            },
            SignatureEffectSnapshot {
                angle_rad: f32::INFINITY,
                ..effect(SignaturePhase::Active, 0.4, 1)
            },
            SignatureEffectSnapshot {
                radius_m: 0.05,
                ..effect(SignaturePhase::Active, 0.4, 1)
            },
            SignatureEffectSnapshot {
                origin: [f32::NAN, 0.0],
                ..effect(SignaturePhase::Telegraph, 0.5, 0)
            },
            effect(SignaturePhase::Detonate, 1.0, 2),
        ] {
            let mesh = render_with(bad, FighterRole::Normal, false, None);
            assert_eq!(mesh.vertex_bytes(), [] as [u8; 0]);
        }
        let elim = render_with(
            effect(SignaturePhase::Active, 0.4, 1),
            FighterRole::Normal,
            true,
            None,
        );
        assert_eq!(elim.vertex_bytes(), [] as [u8; 0]);
    }

    #[test]
    fn gladius_telegraph_is_directional_and_tapered_forward() {
        let right = triangles(&render_with(
            effect(SignaturePhase::Telegraph, 0.6, 0),
            FighterRole::Normal,
            false,
            None,
        ));
        let left = triangles(&render_with(
            SignatureEffectSnapshot {
                angle_rad: PI,
                ..effect(SignaturePhase::Telegraph, 0.6, 0)
            },
            FighterRole::Normal,
            false,
            None,
        ));
        assert_ne!(right, [] as [[[f32; 2]; 3]; 0]);
        assert_ne!(left, [] as [[[f32; 2]; 3]; 0]);
        let right_mean_x: f64 = right.iter().flatten().map(|p| f64::from(p[0])).sum::<f64>()
            / f64::from(u32::try_from(right.len() * 3).unwrap_or(1));
        let left_mean_x: f64 = left.iter().flatten().map(|p| f64::from(p[0])).sum::<f64>()
            / f64::from(u32::try_from(left.len() * 3).unwrap_or(1));
        assert!(right_mean_x > 0.7 && left_mean_x < -0.7);
    }

    #[test]
    fn gladius_active_responds_to_step_repeats_on_hold_and_trims_for_raider() {
        let s1_a = render_with(
            effect(SignaturePhase::Active, 0.3, 1),
            FighterRole::Normal,
            false,
            None,
        );
        let s1_b = render_with(
            effect(SignaturePhase::Active, 0.3, 1),
            FighterRole::Normal,
            false,
            None,
        );
        assert_eq!(s1_a.vertex_bytes(), s1_b.vertex_bytes());

        let s2 = render_with(
            effect(SignaturePhase::Active, 0.3, 2),
            FighterRole::Normal,
            false,
            None,
        );
        assert_ne!(s1_a.vertex_bytes(), s2.vertex_bytes());

        let normal_tris = triangles(&s1_a);
        let raider_tris = triangles(&render_with(
            effect(SignaturePhase::Active, 0.3, 1),
            FighterRole::Raider,
            false,
            None,
        ));
        assert_ne!(normal_tris, [] as [[[f32; 2]; 3]; 0]);
        assert_ne!(raider_tris, [] as [[[f32; 2]; 3]; 0]);
        assert!(
            raider_tris.len() < normal_tris.len(),
            "raider should trim release flecks: raider={}, normal={}",
            raider_tris.len(),
            normal_tris.len()
        );
    }

    #[test]
    fn gladius_clears_living_bodies_and_boss_crown() {
        let enemy_pos = [1.95, 0.0];
        let guarded = triangles(&render_with(
            effect(SignaturePhase::Active, 0.4, 1),
            FighterRole::RaidBoss,
            false,
            Some(enemy_pos),
        ));
        assert_ne!(guarded, [] as [[[f32; 2]; 3]; 0]);
        for tri in &guarded {
            for p in tri {
                assert!(
                    (p[0] - enemy_pos[0]).hypot(p[1] - enemy_pos[1]) > 0.60,
                    "gladius crescent must clear enemy body: {p:?}"
                );
                assert!(
                    p[0].hypot(p[1]) > 0.85,
                    "gladius crescent must clear boss body + crown: {p:?}"
                );
            }
        }
    }
}

const IAIDO_MIN_SEGMENT_M: f32 = 0.035;

#[derive(Clone, Copy)]
struct IaidoAxis {
    origin: [f32; 2],
    direction: [f32; 2],
}

impl IaidoAxis {
    fn point(self, along: f32, across: f32) -> [f32; 2] {
        let [x, y] = self.direction;
        [
            self.origin[0] + along * x - across * y,
            self.origin[1] + along * y + across * x,
        ]
    }

    #[allow(clippy::cast_possible_truncation)]
    fn blocked_span(self, center: [f32; 2], radius: f64, span: [f32; 2]) -> Option<[f32; 2]> {
        let [x, y] = self.direction.map(f64::from);
        let dx = f64::from(center[0]) - f64::from(self.origin[0]);
        let dy = f64::from(center[1]) - f64::from(self.origin[1]);
        let along = dx * x + dy * y;
        let across = dx * y - dy * x;
        let chord_sq = radius * radius - across * across;
        if !along.is_finite() || !chord_sq.is_finite() || chord_sq <= 0.0 {
            return None;
        }
        let half = chord_sq.sqrt();
        let left = (along - half).max(f64::from(span[0]));
        let right = (along + half).min(f64::from(span[1]));
        // Narrow only after clipping the chord to the finite candidate span.
        (left < right).then_some([left as f32, right as f32])
    }
}

struct IaidoStroke {
    axis: IaidoAxis,
    span: [f32; 2],
    width: f32,
    edge_width: f32,
    opacity: f32,
    speed: f32,
}

fn iaido_stroke(
    cam: Camera2D,
    eff: &SignatureEffectSnapshot,
    caster: Option<&BodySnapshot>,
    fx: &FxState,
) -> Option<IaidoStroke> {
    if !eff.origin.into_iter().all(f32::is_finite)
        || !eff.target_pos.into_iter().all(f32::is_finite)
        || !eff.angle_rad.is_finite()
        || !(0.0..=1.0).contains(&eff.progress)
        || !eff.radius_m.is_finite()
        || eff.radius_m <= 0.0
        || caster.is_some_and(|body| body.eliminated)
    {
        return None;
    }
    let p = eff.progress;
    match eff.phase {
        SignaturePhase::Telegraph => {
            let (sin, cos) = eff.angle_rad.sin_cos();
            let body_r = caster.map_or(eff.radius_m - 1.2, |body| body.body_radius);
            if !body_r.is_finite() || body_r <= 0.0 {
                return None;
            }
            let origin = caster.map_or(eff.origin, |body| {
                jittered_world_pos(cam, body.position, fx, &body.id)
            });
            let near = body_r + 0.19;
            let length = (eff.radius_m * 0.48).clamp(0.74, 1.02) * (0.94 + 0.06 * p);
            Some(IaidoStroke {
                axis: IaidoAxis {
                    origin,
                    direction: [cos, sin],
                },
                span: [near, near + length],
                width: 0.14,
                edge_width: 0.035,
                opacity: 0.60 + 0.30 * p,
                speed: 0.0,
            })
        }
        SignaturePhase::Active | SignaturePhase::Detonate => {
            let dx = eff.target_pos[0] - eff.origin[0];
            let dy = eff.target_pos[1] - eff.origin[1];
            let length = dx.hypot(dy);
            // Arena and cog projection can lengthen the requested blink. Bound
            // pathological spans in display space without replacing valid endpoints.
            let view_diagonal = cam.width_px.hypot(cam.height_px) / cam.effective_ppm();
            if !(IAIDO_MIN_SEGMENT_M..=2.0 * view_diagonal).contains(&length) {
                return None;
            }
            let axis = IaidoAxis {
                origin: eff.origin,
                direction: [dx / length, dy / length],
            };
            let inset = (length * 0.08).min(0.055);
            let span = [inset, length - inset];
            if eff.phase == SignaturePhase::Active {
                let speed = (1.0 - p * 4.0).max(0.0);
                Some(IaidoStroke {
                    axis,
                    span,
                    width: (0.11 + 0.15 * speed).min(eff.radius_m * 0.75),
                    edge_width: 0.032 + 0.012 * speed,
                    opacity: 0.56 + 0.34 * speed,
                    speed,
                })
            } else {
                // Recover the evaluated step from normalized progress and the
                // configured duration. Held snapshots repeat the same geometry.
                let total = caster.map_or(44, |body| body.ultimate_duration_ticks.max(44));
                let detonate_steps = u16::try_from(total - 23).unwrap_or(u16::MAX);
                let fade = 1.0 - (p * f32::from(detonate_steps)) / 6.0;
                (fade > 0.0).then_some(IaidoStroke {
                    axis,
                    span,
                    width: 0.09 + 0.13 * fade,
                    edge_width: 0.042,
                    opacity: fade,
                    speed: 0.0,
                })
            }
        }
    }
}

fn iaido_blocked_spans(
    cam: Camera2D,
    axis: IaidoAxis,
    span: [f32; 2],
    clearance: f32,
    bodies: &[BodySnapshot],
    fx: &FxState,
    contestants: &BTreeMap<&str, &ContestantConfig>,
) -> Option<Vec<[f32; 2]>> {
    // Use the same displayed transforms as the fighter layer, including interpolation
    // and jitter. Clip marks in place around silhouettes instead of shifting the anchors.
    let mut blocked = Vec::new();
    for body in bodies.iter().filter(|body| !body.eliminated) {
        let radius = body.body_radius;
        let pos = jittered_world_pos(cam, body.position, fx, &body.id);
        if !radius.is_finite() || radius <= 0.0 || !pos.into_iter().all(f32::is_finite) {
            return None;
        }
        let boss = body.role == FighterRole::RaidBoss
            || contestants
                .get(body.id.as_str())
                .is_some_and(|cfg| cfg.role == FighterRole::RaidBoss);
        let padding = f64::from(0.04 + clearance);
        blocked.extend(axis.blocked_span(
            pos,
            f64::from(radius) + f64::from(orb_ink_outline_m(boss, 1.0)) + padding,
            span,
        ));
        if boss {
            // Enclose the rendered crown band, points, and outline jewels.
            let r = radius.max(0.2);
            let crown = [pos[0], pos[1] + 1.37 * r + 0.08];
            if !crown[1].is_finite() {
                return None;
            }
            let jewel = (r * 0.105).clamp(0.05, 0.12) + 0.03;
            let crown_radius = f64::from(0.66 * r + jewel).hypot(f64::from(0.37 * r + jewel));
            blocked.extend(axis.blocked_span(crown, crown_radius + padding, span));
        }
    }
    blocked.sort_by(|a, b| a[0].total_cmp(&b[0]));
    Some(blocked)
}

fn iaido_tint(mut base: LinearColor, tint: LinearColor, weight: f32) -> LinearColor {
    for (channel, tint) in base.iter_mut().zip(tint) {
        *channel = *channel * (1.0 - weight) + tint * weight;
    }
    base
}

fn draw_sig_iaido_flash_cut(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    eff: &SignatureEffectSnapshot,
    colors: [LinearColor; 2],
    thickness: f32,
    (bodies, fx, contestants): (
        &[BodySnapshot],
        &FxState,
        &BTreeMap<&str, &ContestantConfig>,
    ),
) {
    if !(0.75..=1.45).contains(&thickness) || !colors.into_iter().flatten().all(f32::is_finite) {
        return;
    }
    let caster = bodies.iter().find(|body| body.id == eff.runner_id);
    let Some(IaidoStroke {
        axis,
        span,
        width,
        edge_width,
        opacity,
        speed,
    }) = iaido_stroke(cam, eff, caster, fx)
    else {
        return;
    };
    let [axis_x, _] = axis.direction;
    let accent = speed > 0.15 && axis_x.abs() > 0.1;
    let accent_offset = 0.16 * thickness;
    let clearance = if accent {
        accent_offset + 0.018 * thickness
    } else {
        width.max(edge_width) * thickness * 0.5
    };
    let Some(blocked) = iaido_blocked_spans(cam, axis, span, clearance, bodies, fx, contestants)
    else {
        return;
    };
    let [primary, secondary] = colors;
    let steel = iaido_tint(ARENA_IRON_BASE, primary, 0.56);
    let edge = iaido_tint(IMPACT_FLASH_IVORY, secondary, 0.35);
    let mut start = span[0];
    let mut accent_drawn = false;
    for [left, right] in blocked.into_iter().chain([[span[1], span[1]]]) {
        let end = left.min(span[1]);
        let length = end - start;
        if length >= IAIDO_MIN_SEGMENT_M {
            push_iaido_blade(
                mesh,
                cam,
                axis,
                [start, end],
                [width, thickness],
                0.0,
                with_alpha(ARENA_INK_OUTLINE, 0.86 * opacity),
            );
            push_iaido_blade(
                mesh,
                cam,
                axis,
                [start, end],
                [width * 0.65, thickness],
                0.0,
                with_alpha(steel, 0.94 * opacity),
            );
            push_iaido_blade(
                mesh,
                cam,
                axis,
                [start + length * 0.48, end],
                [edge_width, thickness],
                0.0,
                with_alpha(edge, opacity * if eff.empowered { 1.0 } else { 0.92 }),
            );
            if !accent_drawn && accent && length > 0.82 {
                push_iaido_blade(
                    mesh,
                    cam,
                    axis,
                    [start + length * 0.12, start + length * 0.50],
                    [0.036, thickness],
                    accent_offset * axis_x.signum(),
                    with_alpha(edge, 0.54 * speed),
                );
                accent_drawn = true;
            }
        }
        start = start.max(right);
        if start >= span[1] {
            break;
        }
    }
}

/// Width is the full distance across the blade shoulder before role scaling.
fn push_iaido_blade(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    axis: IaidoAxis,
    [start, end]: [f32; 2],
    [width, thickness]: [f32; 2],
    offset: f32,
    color: LinearColor,
) {
    let length = end - start;
    if !length.is_finite()
        || length < IAIDO_MIN_SEGMENT_M * 0.5
        || !width.is_finite()
        || width <= 0.0
    {
        return;
    }
    let half = width.min(length * 0.55) * thickness * 0.5;
    let heel = start + length * 0.13;
    let shoulder = start + length * 0.72;
    let center = axis.point(shoulder, offset);
    let points = [
        axis.point(start, offset),
        axis.point(heel, offset - half * 0.24),
        axis.point(shoulder, offset - half),
        axis.point(end, offset),
        axis.point(shoulder, offset + half),
        axis.point(heel, offset + half * 0.24),
    ];
    let [cx, cy] = cam.world_to_ndc(center);
    let projected = points.map(|point| cam.world_to_ndc(point));
    for ([ax, ay], [bx, by]) in projected
        .into_iter()
        .zip(projected.into_iter().cycle().skip(1))
    {
        let area = (ax - cx) * (by - cy) - (ay - cy) * (bx - cx);
        if !area.is_finite() || area <= 0.0 {
            return;
        }
    }
    mesh.push_world_convex_polygon(cam, center, &points, color);
}

#[cfg(test)]
mod iaido_geometry_tests {
    use super::*;
    use crate::mesh::VERTEX_STRIDE_BYTES;
    use sim_core::{CompiledMatch, MatchConfig, SimulationWorld, build_duel_match};

    fn fixture() -> (MatchConfig, RenderSnapshot) {
        let cfg = build_duel_match(48_209, "demon_katana", "aegis_shield").unwrap();
        let compiled = CompiledMatch::try_new(&cfg).unwrap();
        let snapshot = SimulationWorld::from_compiled(&compiled, 48_209)
            .unwrap()
            .snapshot();
        (cfg, snapshot)
    }

    fn effect(phase: SignaturePhase, progress: f32) -> SignatureEffectSnapshot {
        SignatureEffectSnapshot {
            runner_id: "demon_katana".into(),
            kind: SignatureKind::IaidoFlashCut,
            phase,
            progress,
            origin: [0.0, 0.0],
            target_pos: [4.0, 0.0],
            angle_rad: 0.0,
            radius_m: match phase {
                SignaturePhase::Telegraph => 1.75,
                SignaturePhase::Active => 0.55,
                SignaturePhase::Detonate => 1.45,
            },
            step_index: 0,
            empowered: false,
        }
    }

    fn camera() -> Camera2D {
        Camera2D::screen_only(crate::RenderConfig::new(crate::AspectRatio::Widescreen16x9))
    }

    fn overlay(cfg: &MatchConfig, snapshot: &RenderSnapshot, runner: &str) -> MeshBuilder {
        overlay_with_fx(cfg, snapshot, runner, &FxState::default())
    }

    fn overlay_with_fx(
        cfg: &MatchConfig,
        snapshot: &RenderSnapshot,
        runner: &str,
        fx: &FxState,
    ) -> MeshBuilder {
        let mut mesh = MeshBuilder::default();
        build_scene_mesh_selected(
            &mut mesh,
            camera(),
            &cfg.arena,
            &cfg.contestants,
            snapshot,
            fx,
            RenderTheme::Colosseum,
            None,
            None,
            Some(&PreviewSelection {
                runner_id: runner,
                context_runner_id: None,
                mode: DiagnosticLayerMode::OverlayOnly,
                draw_signature: true,
                owner_projectiles: false,
                global_fx: false,
            }),
        );
        mesh
    }

    fn render(eff: SignatureEffectSnapshot) -> MeshBuilder {
        let (cfg, mut snapshot) = fixture();
        snapshot.bodies.clear();
        snapshot.signature_effects = vec![eff];
        overlay(&cfg, &snapshot, "demon_katana")
    }

    fn triangles(mesh: &MeshBuilder) -> Vec<[[f32; 2]; 3]> {
        let cam = camera();
        let vertices: Vec<_> = mesh
            .vertex_bytes()
            .as_chunks::<VERTEX_STRIDE_BYTES>()
            .0
            .iter()
            .map(|bytes| {
                assert!(
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .all(|bytes| f32::from_le_bytes(*bytes).is_finite())
                );
                [
                    f32::from_le_bytes(bytes[..4].try_into().unwrap()) * cam.width_px / 80.0,
                    f32::from_le_bytes(bytes[4..8].try_into().unwrap()) * cam.height_px / 80.0,
                ]
            })
            .collect();
        mesh.index_bytes()
            .as_chunks::<12>()
            .0
            .iter()
            .map(|bytes| {
                std::array::from_fn(|i| {
                    vertices
                        [u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()) as usize]
                })
            })
            .collect()
    }

    fn assert_clear(mesh: &MeshBuilder, center: [f32; 2], radius: f32) {
        for triangle in triangles(mesh) {
            let mut all_left = true;
            let mut all_right = true;
            for i in 0..3 {
                let [ax, ay] = triangle[i];
                let [bx, by] = triangle[(i + 1) % 3];
                let (dx, dy) = (bx - ax, by - ay);
                let (cx, cy) = (center[0] - ax, center[1] - ay);
                let side = dx * cy - dy * cx;
                all_left &= side >= 0.0;
                all_right &= side <= 0.0;
                let edge_len_sq = dx * dx + dy * dy;
                if edge_len_sq > 1e-10 {
                    let t = ((cx * dx + cy * dy) / edge_len_sq).clamp(0.0, 1.0);
                    assert!((cx - t * dx).hypot(cy - t * dy) >= radius - 1e-4);
                }
            }
            assert!(!all_left && !all_right, "triangle encloses the body center");
        }
    }

    fn assert_span(mesh: &MeshBuilder, length: f32) {
        let triangles = triangles(mesh);
        assert_ne!(triangles.as_slice(), &[] as &[[[f32; 2]; 3]]);
        let mut winding = 0.0;
        for [[ax, ay], [bx, by], [cx, cy]] in triangles {
            for x in [ax, bx, cx] {
                assert!(
                    (-0.0001..=length + 0.0001).contains(&x),
                    "x={x}, length={length}"
                );
            }
            let area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
            assert!(area.abs() > 1e-7);
            if winding == 0.0 {
                winding = area.signum();
            }
            assert!(area * winding > 0.0, "inconsistent winding");
        }
    }

    #[test]
    fn iaido_telegraph_is_directional_and_mirrors_aim() {
        let mut cue = effect(SignaturePhase::Telegraph, 0.6);
        cue.target_pos = [-10.0, 4.0];
        let forward = triangles(&render(cue.clone()));
        cue.angle_rad = PI;
        let reverse = triangles(&render(cue));
        assert_ne!(forward.as_slice(), &[] as &[[[f32; 2]; 3]]);
        assert_eq!(forward.len(), reverse.len());
        for (a, b) in forward.iter().flatten().zip(reverse.iter().flatten()) {
            assert!(a[0] > 0.55 && a[1].abs() < 0.3);
            assert!((a[0] + b[0]).abs() < 1e-4 && (a[1] + b[1]).abs() < 1e-4);
        }
    }

    #[test]
    fn iaido_blink_uses_the_recorded_segment_even_when_wall_clamped() {
        for length in [0.45, 4.0, 6.2, 12.15] {
            let mut cue = effect(SignaturePhase::Active, 0.0);
            cue.target_pos = [length, 0.0];
            cue.angle_rad = FRAC_PI_4;
            assert_span(&render(cue), length);
        }
        let mut oblique = effect(SignaturePhase::Active, 0.0);
        oblique.target_pos = [3.8, 0.9];
        let right = triangles(&render(oblique.clone()));
        oblique.target_pos[0] = -oblique.target_pos[0];
        let left = triangles(&render(oblique));
        assert_eq!(right.len(), left.len());
        for [x, y] in right.iter().flatten() {
            assert!(
                left.iter()
                    .flatten()
                    .any(|[a, b]| (x + a).abs() < 1e-4 && (y - b).abs() < 1e-4)
            );
        }
    }

    #[test]
    fn iaido_invalid_snapshot_geometry_is_omitted() {
        let cue = effect(SignaturePhase::Active, 0.0);
        let mut invalid = [(); 9].map(|()| cue.clone());
        invalid[0].target_pos = [0.0, 0.0];
        invalid[1].target_pos = [0.001, 0.0];
        invalid[2].origin = [f32::NAN, 0.0];
        invalid[3].target_pos = [f32::INFINITY, 0.0];
        invalid[4].angle_rad = f32::NAN;
        invalid[5].radius_m = f32::INFINITY;
        invalid[6].progress = f32::NAN;
        invalid[7].target_pos = [5000.0, 0.0];
        invalid[8].progress = -0.25;
        for (index, cue) in invalid.into_iter().enumerate() {
            assert_eq!(
                render(cue).index_count(),
                0,
                "malformed snapshot case {index}"
            );
        }
    }

    #[test]
    fn iaido_telegraph_respects_actual_boss_body_and_rejects_invalid_body_radius() {
        let (mut cfg, mut snapshot) = fixture();
        cfg.contestants
            .iter_mut()
            .find(|c| c.id == "demon_katana")
            .unwrap()
            .role = FighterRole::RaidBoss;
        snapshot.bodies.retain(|b| b.id == "demon_katana");
        snapshot.bodies[0].role = FighterRole::RaidBoss;
        snapshot.bodies[0].position = [0.0, 0.0];
        snapshot.bodies[0].body_radius = 1.15;
        let mut cue = effect(SignaturePhase::Telegraph, 0.3);
        cue.radius_m = 2.35;
        snapshot.signature_effects = vec![cue];
        let mesh = overlay(&cfg, &snapshot, "demon_katana");
        assert!(mesh.index_count() > 0);
        assert_clear(&mesh, [0.0, 0.0], 1.27);
        snapshot.bodies[0].body_radius = f32::NAN;
        assert_eq!(overlay(&cfg, &snapshot, "demon_katana").index_count(), 0);
    }

    #[test]
    fn iaido_interpolated_fighter_clears_the_mark_without_moving_its_anchors() {
        let (cfg, mut previous) = fixture();
        previous.bodies.retain(|b| b.id == "demon_katana");
        previous.bodies[0].position = [4.0, 0.0];
        previous.signature_effects = vec![effect(SignaturePhase::Active, 0.5)];
        let mut next = previous.clone();
        next.bodies[0].position = [0.0, 0.0];
        let display = crate::cinematic::interpolate_snapshot(&previous, &next, 0.5);
        let mesh = overlay(&cfg, &display, "demon_katana");
        assert_clear(&mesh, [2.0, 0.0], 0.64);
        assert_span(&mesh, 4.0);
        let points = triangles(&mesh);
        assert!(points.iter().flatten().any(|[x, _]| *x < 1.0));
        assert!(points.iter().flatten().any(|[x, _]| *x > 3.0));
    }

    #[test]
    fn iaido_role_scales_width_once_through_the_real_dispatch() {
        let (mut cfg, mut snapshot) = fixture();
        cfg.contestants
            .iter_mut()
            .find(|c| c.id == "aegis_shield")
            .unwrap()
            .role = FighterRole::RaidBoss;
        snapshot.bodies.retain(|b| b.id == "demon_katana");
        snapshot.bodies[0].position = [8.0, 4.0];
        let caster = cfg
            .contestants
            .iter()
            .position(|c| c.id == "demon_katana")
            .unwrap();
        for length in [4.0, 0.22] {
            let mut cue = effect(SignaturePhase::Active, 0.5);
            cue.target_pos[0] = length;
            snapshot.signature_effects = vec![cue];
            let widths = [
                FighterRole::Normal,
                FighterRole::Raider,
                FighterRole::RaidBoss,
            ]
            .map(|role| {
                cfg.contestants[caster].role = role;
                snapshot.bodies[0].role = role;
                let mesh = overlay(&cfg, &snapshot, "demon_katana");
                triangles(&mesh)
                    .iter()
                    .flatten()
                    .fold(0.0_f32, |max, [_, y]| max.max(y.abs()))
            });
            assert!(
                (widths[1] / widths[0] - 0.75).abs() < 0.01,
                "{length}: {widths:?}"
            );
            assert!(
                (widths[2] / widths[0] - 1.45).abs() < 0.01,
                "{length}: {widths:?}"
            );
            assert!((0.04..=0.07).contains(&widths[0]), "{length}: {widths:?}");
        }
    }

    #[test]
    fn iaido_clips_around_a_jittered_boss_crown() {
        let (mut cfg, mut snapshot) = fixture();
        let boss = "aegis_shield";
        cfg.contestants
            .iter_mut()
            .find(|c| c.id == boss)
            .unwrap()
            .role = FighterRole::RaidBoss;
        snapshot.bodies.retain(|b| b.id == boss);
        snapshot.bodies[0].role = FighterRole::RaidBoss;
        snapshot.bodies[0].position = [0.0, 0.0];
        snapshot.bodies[0].body_radius = 1.15;
        let mut fx = FxState::default();
        fx.trigger_orb_jitter(boss, [1.0, 0.0], 0.22, 5);
        let [x, y] = jittered_world_pos(camera(), [0.0, 0.0], &fx, boss);
        assert!(x.abs() > 0.01);
        let mut cue = effect(SignaturePhase::Active, 0.5);
        cue.origin = [x + 0.932_337, y + 1.291_107];
        cue.target_pos = [x + 0.795_365, y + 1.096_356];
        snapshot.signature_effects = vec![cue];
        assert_eq!(
            overlay_with_fx(&cfg, &snapshot, "demon_katana", &fx).index_count(),
            0
        );
    }

    #[test]
    fn iaido_body_clearance_stays_closed_for_overflow_sized_radii() {
        let (cfg, mut snapshot) = fixture();
        snapshot.bodies.retain(|b| b.id == "aegis_shield");
        snapshot.bodies[0].position = [2.0, 0.0];
        snapshot.bodies[0].body_radius = 2.0e19;
        snapshot.signature_effects = vec![effect(SignaturePhase::Active, 0.5)];
        assert_eq!(overlay(&cfg, &snapshot, "demon_katana").index_count(), 0);
    }

    #[test]
    fn iaido_duplicate_weapon_runners_keep_separate_geometry() {
        let (mut cfg, mut snapshot) = fixture();
        let katana = cfg
            .contestants
            .iter()
            .find(|c| c.id == "demon_katana")
            .unwrap()
            .clone();
        let mut other = katana;
        other.id = "second_katana".into();
        cfg.contestants.push(other);
        snapshot.bodies.clear();
        let first = effect(SignaturePhase::Active, 0.5);
        let mut second = first.clone();
        second.runner_id = "second_katana".into();
        second.origin[1] = 3.0;
        second.target_pos[1] = 3.0;
        snapshot.signature_effects = vec![first, second];
        for (runner, y) in [("demon_katana", 0.0), ("second_katana", 3.0)] {
            let points = triangles(&overlay(&cfg, &snapshot, runner));
            assert_ne!(points.as_slice(), &[] as &[[[f32; 2]; 3]]);
            assert!(points.iter().flatten().all(|p| (p[1] - y).abs() < 0.15));
        }
        let (_, original) = fixture();
        let mut first_body = original
            .bodies
            .into_iter()
            .find(|b| b.id == "demon_katana")
            .unwrap();
        first_body.position = [0.0, 0.0];
        let mut second_body = first_body.clone();
        second_body.id = "second_katana".into();
        second_body.position = [0.0, 3.0];
        snapshot.bodies = vec![first_body, second_body];
        let first = effect(SignaturePhase::Telegraph, 0.25);
        let mut second = first.clone();
        second.runner_id = "second_katana".into();
        // Both effect origins match. The selected rendered body supplies the different transform.
        snapshot.signature_effects = vec![first, second];
        let second_only = triangles(&overlay(&cfg, &snapshot, "second_katana"));
        assert_ne!(second_only.as_slice(), &[] as &[[[f32; 2]; 3]]);
        assert!(
            second_only
                .iter()
                .flatten()
                .all(|p| (p[1] - 3.0).abs() < 0.15)
        );
    }

    #[test]
    fn iaido_held_snapshot_is_deterministic_and_disappears_with_the_effect() {
        let (cfg, mut snapshot) = fixture();
        snapshot.bodies.clear();
        snapshot.signature_effects = vec![effect(SignaturePhase::Active, 0.08)];
        snapshot.hit_stop_ticks = 2;
        let first = overlay(&cfg, &snapshot, "demon_katana");
        snapshot.tick += 1;
        snapshot.hit_stop_ticks -= 1;
        let held = overlay(&cfg, &snapshot, "demon_katana");
        assert!(first.index_count() > 0);
        assert_eq!(first.vertex_bytes(), held.vertex_bytes());
        assert_eq!(first.index_bytes(), held.index_bytes());
        snapshot.signature_effects.clear();
        assert_eq!(overlay(&cfg, &snapshot, "demon_katana").index_count(), 0);
    }

    #[test]
    fn iaido_release_draws_without_marks_and_recovery_follows_normalized_progress() {
        let cue = effect(SignaturePhase::Detonate, 0.0);
        let onset = render(cue.clone());
        assert_span(&onset, 4.0);
        let mut marked = cue.clone();
        marked.step_index = 4;
        assert_eq!(onset.vertex_bytes(), render(marked).vertex_bytes());
        let mut recovery = cue.clone();
        recovery.progress = 5.0 / 21.0;
        let fading = render(recovery.clone());
        assert!(fading.index_count() > 0);
        assert_ne!(onset.vertex_bytes(), fading.vertex_bytes());
        recovery.progress = 7.0 / 21.0;
        assert_eq!(render(recovery.clone()).index_count(), 0);
        recovery.progress = 7.0 / 41.0;
        assert!(
            render(recovery.clone()).index_count() > 0,
            "absent-body diagnostic uses the nominal duration"
        );
        let (cfg, mut snapshot) = fixture();
        snapshot.bodies.retain(|b| b.id == "demon_katana");
        snapshot.bodies[0].position = [5.0, 2.0];
        snapshot.bodies[0].ultimate_duration_ticks = 64;
        snapshot.signature_effects = vec![recovery];
        assert_eq!(overlay(&cfg, &snapshot, "demon_katana").index_count(), 0);
        snapshot.signature_effects[0].progress = 5.0 / 41.0;
        assert!(overlay(&cfg, &snapshot, "demon_katana").index_count() > 0);
    }
}

#[cfg(test)]
mod seismic_geometry_tests {
    use super::*;
    use crate::mesh::VERTEX_STRIDE_BYTES;
    use sim_core::{CompiledMatch, SimulationWorld, build_duel_match};

    fn effect(phase: SignaturePhase, progress: f32) -> SignatureEffectSnapshot {
        SignatureEffectSnapshot {
            runner_id: "dragon_slayer".into(),
            kind: SignatureKind::SeismicCleave,
            phase,
            progress,
            origin: [0.0, 0.0],
            target_pos: [0.0, 0.0],
            angle_rad: 0.0,
            radius_m: 3.0,
            step_index: u8::from(phase == SignaturePhase::Detonate),
            empowered: false,
        }
    }

    fn render(eff: SignatureEffectSnapshot, blade_angle: f32, eliminated: bool) -> MeshBuilder {
        let config = build_duel_match(48_209, "dragon_slayer", "aegis_shield").unwrap();
        let compiled = CompiledMatch::try_new(&config).unwrap();
        let mut snapshot = SimulationWorld::from_compiled(&compiled, 48_209)
            .unwrap()
            .snapshot();
        let caster = snapshot
            .bodies
            .iter_mut()
            .find(|body| body.id == eff.runner_id)
            .unwrap();
        caster.position = [0.0, 0.0];
        caster.weapon_angle = blade_angle;
        caster.eliminated = eliminated;
        snapshot.signature_effects = vec![eff];
        let mut mesh = MeshBuilder::default();
        build_scene_mesh_selected(
            &mut mesh,
            Camera2D::screen_only(crate::RenderConfig::new(crate::AspectRatio::Widescreen16x9)),
            &config.arena,
            &config.contestants,
            &snapshot,
            &FxState::default(),
            RenderTheme::Colosseum,
            None,
            None,
            Some(&PreviewSelection {
                runner_id: "dragon_slayer",
                context_runner_id: None,
                mode: DiagnosticLayerMode::OverlayOnly,
                draw_signature: true,
                owner_projectiles: false,
                global_fx: false,
            }),
        );
        mesh
    }

    #[test]
    fn seismic_discards_non_finite_and_degenerate_snapshot_geometry() {
        for invalid_radius in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let mut invalid = effect(SignaturePhase::Telegraph, 0.5);
            invalid.radius_m = invalid_radius;
            assert_eq!(render(invalid, -1.57, false).index_count(), 0);
        }
        let mut invalid = effect(SignaturePhase::Detonate, 0.4);
        invalid.angle_rad = f32::NAN;
        assert_eq!(render(invalid, 0.0, false).index_count(), 0);
    }

    #[test]
    fn seismic_active_follows_displayed_blade_and_repeats_during_hold() {
        let active = effect(SignaturePhase::Active, 0.75);
        let first = render(active.clone(), -0.8, false);
        let advanced = render(active.clone(), 0.5, false);
        assert!(first.index_count() > 0 && advanced.index_count() > 0);
        assert_ne!(first.vertex_bytes(), advanced.vertex_bytes());
        assert_eq!(
            first.vertex_bytes(),
            render(active, -0.8, false).vertex_bytes()
        );
        assert!(
            first
                .vertex_bytes()
                .as_chunks::<VERTEX_STRIDE_BYTES>()
                .0
                .iter()
                .all(|vertex| vertex
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|number| f32::from_le_bytes(*number).is_finite()))
        );
    }

    #[test]
    fn seismic_detonate_observes_recovery_progress_and_caster_elimination() {
        let early = effect(SignaturePhase::Detonate, 0.15);
        assert!(render(early.clone(), 0.0, false).index_count() > 0);
        assert_eq!(render(early, 0.0, true).index_count(), 0);
        assert_eq!(
            render(effect(SignaturePhase::Detonate, 1.0), 0.0, false).index_count(),
            0
        );
    }

    #[test]
    fn seismic_clearance_keeps_nearby_ground_geometry_and_excludes_body_intersections() {
        let config = build_duel_match(48_209, "dragon_slayer", "aegis_shield").unwrap();
        let compiled = CompiledMatch::try_new(&config).unwrap();
        let mut snapshot = SimulationWorld::from_compiled(&compiled, 48_209)
            .unwrap()
            .snapshot();
        let body = &mut snapshot.bodies[0];
        body.position = [0.0, 0.0];
        body.body_radius = 0.65;
        let beside = [[0.80, -0.45], [0.80, 0.45], [1.00, 0.45], [1.00, -0.45]];
        let crosses = [[0.72, -0.45], [0.72, 0.45], [1.00, 0.45], [1.00, -0.45]];
        assert!(seismic_clear(&beside, std::slice::from_ref(body)));
        assert!(!seismic_clear(&crosses, std::slice::from_ref(body)));
        body.role = FighterRole::RaidBoss;
        assert!(!seismic_clear(&beside, std::slice::from_ref(body)));
    }
}

fn draw_sig_seismic_cleave(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    eff: &SignatureEffectSnapshot,
    [primary, secondary]: [LinearColor; 2],
    thickness: f32,
    bodies: &[BodySnapshot],
) {
    if !eff.progress.is_finite()
        || !eff.angle_rad.is_finite()
        || !eff.radius_m.is_finite()
        || eff.radius_m <= 0.1
        || !eff.origin.into_iter().all(f32::is_finite)
        || !(0.75..=1.45).contains(&thickness)
    {
        return;
    }
    let caster = bodies.iter().find(|body| body.id == eff.runner_id);
    if caster.is_some_and(|body| body.eliminated || !body.weapon_angle.is_finite()) {
        return;
    }
    let progress = eff.progress.clamp(0.0, 1.0);
    let radius = eff.radius_m.min(5.8);
    let shoulder = eff.angle_rad.rem_euclid(TAU) - PI * 0.5;
    let center = caster.map_or(eff.origin, |body| body.position);
    let blade = iaido_tint(ARENA_IRON_BASE, primary, 0.58);
    let edge = iaido_tint(IMPACT_FLASH_IVORY, secondary, 0.14);
    let band = |mesh: &mut MeshBuilder, origin, angle, reach, width, color| {
        push_seismic_band(mesh, cam, origin, angle, [reach, width], color, bodies);
    };

    match eff.phase {
        SignaturePhase::Telegraph => {
            let tip = radius * 0.94;
            let sweep = [shoulder - (0.50 + 0.42 * progress), shoulder + 0.08];
            let width = thickness * (0.17 + 0.22 * progress);
            band(
                mesh,
                center,
                sweep,
                tip,
                width,
                with_alpha(ARENA_INK_OUTLINE, 0.61),
            );
            band(
                mesh,
                center,
                sweep,
                tip - 0.018,
                width * 0.70,
                with_alpha(blade, 0.55),
            );
            band(
                mesh,
                center,
                [shoulder - 0.24, shoulder + 0.07],
                tip,
                width * 0.24,
                with_alpha(edge, 0.51),
            );
        }
        SignaturePhase::Active => {
            // The displayed blade includes existing interpolation. The effect progress
            // describes the presentation phase and can advance faster than the blade.
            let swept = caster.map_or(progress * PI * (2.0 / 3.0), |body| {
                let angle = (body.weapon_angle - shoulder).rem_euclid(TAU);
                if angle > TAU - 0.08 {
                    0.0
                } else {
                    angle.min(PI)
                }
            });
            let tip = radius - 0.15;
            let head = shoulder + swept;
            let trail = (swept + 0.27).min(1.70);
            let sweep = [head - trail, head + 0.015];
            let width = 0.61 * thickness;
            band(
                mesh,
                center,
                sweep,
                tip + 0.022,
                width,
                with_alpha(ARENA_INK_OUTLINE, 0.88),
            );
            band(
                mesh,
                center,
                sweep,
                tip,
                width * 0.77,
                with_alpha(blade, 0.85),
            );
            band(
                mesh,
                center,
                [head - trail * 0.30, head + 0.015],
                tip + 0.01,
                width * 0.23,
                with_alpha(edge, 0.94),
            );
        }
        SignaturePhase::Detonate => {
            draw_seismic_ground_fan(mesh, cam, eff, [progress, radius, thickness], edge, bodies);
        }
    }
}

fn draw_seismic_ground_fan(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    eff: &SignatureEffectSnapshot,
    [progress, radius, thickness]: [f32; 3],
    edge: LinearColor,
    bodies: &[BodySnapshot],
) {
    let band = |mesh: &mut MeshBuilder, origin, angle, reach, width, color| {
        push_seismic_band(mesh, cam, origin, angle, [reach, width], color, bodies);
    };
    // Use the recorded cone radius and fade. Beyond half progress the fan
    // recedes at its last radius, including when a duration override is active.
    let fade = (1.0 - progress).powi(2);
    if fade <= 0.005 {
        return;
    }
    let angle = eff.angle_rad.rem_euclid(TAU);
    let arc = [angle - 0.74, angle + 0.74];
    let width = radius * 0.49;
    band(
        mesh,
        eff.origin,
        arc,
        radius,
        width,
        with_alpha(ARENA_STONE_BASE, 0.35 * fade),
    );
    band(
        mesh,
        eff.origin,
        arc,
        radius,
        0.23 * thickness,
        with_alpha(ARENA_STONE_SHADOW, 0.72 * fade),
    );
    band(
        mesh,
        eff.origin,
        [angle - 0.57, angle + 0.57],
        radius - 0.018,
        0.074 * thickness,
        with_alpha(edge, 0.68 * fade),
    );

    let chip_fade = (1.0 - progress * 2.3).max(0.0) * fade;
    if chip_fade < 0.025 {
        return;
    }
    let chip_count = if thickness < 1.0 { 4_u8 } else { 6 };
    for index in 0..chip_count {
        let fraction = (f32::from(index) + 0.5) / f32::from(chip_count);
        let angle = angle + (fraction * 2.0 - 1.0) * 0.64;
        let r = radius * (0.65 + 0.11 * f32::from(index % 3));
        let size = (0.095 + 0.025 * f32::from(index % 3)) * thickness;
        let [p, q, s] = [
            seismic_point(eff.origin, angle - 0.035, r - size),
            seismic_point(eff.origin, angle + 0.045, r - size * 0.3),
            seismic_point(eff.origin, angle - 0.014, r + size),
        ];
        let chip = [p, q, s];
        if seismic_clear(&chip, bodies) {
            let color = if index % 2 == 0 {
                ARENA_STONE_SHADOW
            } else {
                ARENA_STONE_LIGHT
            };
            let vertices = chip.map(|point| {
                mesh.push_ndc_vertex(cam.world_to_ndc(point), with_alpha(color, 0.84 * chip_fade))
            });
            mesh.push_triangle(vertices[0], vertices[1], vertices[2]);
        }
    }
}

fn seismic_point(origin: [f32; 2], angle: f32, radius: f32) -> [f32; 2] {
    let (sine, cosine) = angle.sin_cos();
    [origin[0] + radius * cosine, origin[1] + radius * sine]
}

fn push_seismic_band(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    origin: [f32; 2],
    [start, end]: [f32; 2],
    [reach, width]: [f32; 2],
    color: LinearColor,
    bodies: &[BodySnapshot],
) {
    const SEGMENTS: u8 = 18;
    if reach <= 0.06 || width <= 0.0 {
        return;
    }
    let point = |index: u8| {
        let t = f32::from(index) / f32::from(SEGMENTS);
        let angle = start + (end - start) * t;
        let breadth = width * (0.13 + 0.87 * (PI * t).sin());
        let outer = reach - breadth * 0.11;
        [
            seismic_point(origin, angle, (outer - breadth).max(0.056)),
            seismic_point(origin, angle, outer),
        ]
    };
    let mut last = point(0);
    for index in 1..=SEGMENTS {
        let next = point(index);
        let quad = [last[0], last[1], next[1], next[0]];
        if seismic_clear(&quad, bodies) {
            let points = quad.map(|p| cam.world_to_ndc(p));
            let area = (points[1][0] - points[0][0]) * (points[2][1] - points[0][1])
                - (points[1][1] - points[0][1]) * (points[2][0] - points[0][0]);
            if area.is_finite() && area.abs() > 1e-10 {
                let [a, b, c, d] = points.map(|p| mesh.push_ndc_vertex(p, color));
                mesh.push_triangle(a, b, c);
                mesh.push_triangle(a, c, d);
            }
        }
        last = next;
    }
}

fn seismic_clear<const N: usize>(points: &[[f32; 2]; N], bodies: &[BodySnapshot]) -> bool {
    if !points.iter().flatten().all(|coord| coord.is_finite()) {
        return false;
    }
    bodies.iter().filter(|body| !body.eliminated).all(|body| {
        let crown = if body.role == FighterRole::RaidBoss {
            0.22
        } else {
            0.0
        };
        if !body.position.into_iter().all(f32::is_finite)
            || !body.body_radius.is_finite()
            || body.body_radius <= 0.0
        {
            return false;
        }
        let clearance = f64::from(body.body_radius) + crown + 0.10;
        let [cx, cy] = body.position.map(f64::from);
        let mut sides = [false; 2];
        for (start, end) in points.iter().zip(points.iter().cycle().skip(1)) {
            let [ax, ay] = start.map(f64::from);
            let [bx, by] = end.map(f64::from);
            let (dx, dy) = (bx - ax, by - ay);
            let (x, y) = (cx - ax, cy - ay);
            let cross = dx * y - dy * x;
            sides[0] |= cross < 0.0;
            sides[1] |= cross > 0.0;
            let len_sq = dx * dx + dy * dy;
            let t = if len_sq == 0.0 {
                0.0
            } else {
                ((x * dx + y * dy) / len_sq).clamp(0.0, 1.0)
            };
            let (near_x, near_y) = (x - t * dx, y - t * dy);
            if near_x * near_x + near_y * near_y < clearance * clearance {
                return false;
            }
        }
        // Reject a body center inside the convex cell even when all edges clear its radius.
        sides[0] && sides[1]
    })
}

/// One segmented ring of Aegis shield plates (Telegraph, fortress, or Nova wavefront).
struct AegisRing {
    center: [f32; 2],
    aim: f32,
    radius: f32,
    width: f32,
    gap: f32,
    alpha: f32,
    aim_bias: f32,
    plates: u8,
    bevels: bool,
    floor: f32,
    thickness: f32,
}

fn draw_sig_aegis_bastion_nova(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    eff: &SignatureEffectSnapshot,
    [primary, secondary]: [LinearColor; 2],
    thickness: f32,
    bodies: &[BodySnapshot],
) {
    if !eff.progress.is_finite()
        || !eff.angle_rad.is_finite()
        || !eff.radius_m.is_finite()
        || eff.radius_m <= 0.1
        || !eff.origin.into_iter().all(f32::is_finite)
        || !(0.75..=1.45).contains(&thickness)
        || !primary.into_iter().chain(secondary).all(f32::is_finite)
    {
        return;
    }
    let caster = bodies.iter().find(|body| body.id == eff.runner_id);
    if caster.is_some_and(|body| body.eliminated || !body.position.into_iter().all(f32::is_finite))
    {
        return;
    }
    let caster_r = caster.map_or(0.55, |body| {
        if body.body_radius.is_finite() && body.body_radius > 0.0 {
            body.body_radius
        } else {
            0.55
        }
    });
    let boss_pad = if caster.is_some_and(|body| body.role == FighterRole::RaidBoss) {
        0.24
    } else {
        0.0
    };
    let progress = eff.progress.clamp(0.0, 1.0);
    let floor = caster_r + boss_pad + 0.16;
    let base_r = eff.radius_m.clamp(floor + 0.35, 5.2);
    let mut ring = AegisRing {
        center: caster.map_or(eff.origin, |body| body.position),
        aim: eff.angle_rad,
        radius: base_r,
        width: 0.20 * thickness,
        gap: 0.16,
        alpha: 0.90,
        aim_bias: 0.35,
        plates: if thickness < 1.0 { 6 } else { 8 },
        bevels: thickness >= 1.0,
        floor,
        thickness,
    };
    let colors = [
        iaido_tint(ARENA_IRON_BASE, primary, 0.62),
        iaido_tint(IMPACT_FLASH_IVORY, secondary, 0.25),
    ];
    match eff.phase {
        SignaturePhase::Telegraph => {
            // Plates close inward and seal their seams as the shield seats.
            ring.radius = (base_r * (1.22 - 0.22 * progress)).max(floor + 0.30);
            ring.width = (0.12 + 0.06 * progress) * thickness;
            ring.gap = 0.34 - 0.18 * progress;
            ring.alpha = 0.45 + 0.45 * progress;
            draw_aegis_ring(mesh, cam, &ring, colors, bodies);
        }
        SignaturePhase::Active => draw_aegis_ring(mesh, cam, &ring, colors, bodies),
        SignaturePhase::Detonate => {
            let fade = (1.0 - progress).powi(2);
            if fade <= 0.01 {
                return;
            }
            // One outward pressure wavefront that breaks into separating arcs.
            ring.width = 0.12 * thickness * fade.sqrt().max(0.35);
            ring.gap = 0.22 + 0.30 * progress;
            ring.alpha = 0.85 * fade;
            ring.aim_bias = 0.0;
            draw_aegis_ring(mesh, cam, &ring, colors, bodies);
            let trail_r = ring.radius - ring.width * 2.4;
            if trail_r - ring.width * 0.5 > floor {
                ring.radius = trail_r;
                ring.width *= 0.5;
                ring.alpha *= 0.35;
                ring.bevels = false;
                draw_aegis_ring(mesh, cam, &ring, colors, bodies);
            }
        }
    }
}

fn draw_aegis_ring(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    ring: &AegisRing,
    [body, edge]: [LinearColor; 2],
    bodies: &[BodySnapshot],
) {
    if ring.plates == 0 || ring.alpha <= 0.0 || ring.radius <= ring.floor {
        return;
    }
    let slot = TAU / f32::from(ring.plates);
    let half = slot * (1.0 - ring.gap.clamp(0.05, 0.70)) * 0.5;
    let seam = 0.045 * ring.thickness;
    let seam_angle = seam / ring.radius;
    for index in 0..ring.plates {
        let mid = ring.aim + f32::from(index) * slot;
        let facing = (mid - ring.aim).cos().max(0.0);
        let outer = ring.radius;
        let inner = (outer - ring.width * ring.aim_bias.mul_add(facing, 1.0)).max(ring.floor);
        if outer - inner < 0.02 {
            continue;
        }
        let plate = |mesh: &mut MeshBuilder, spread: f32, radii: [f32; 2], color| {
            push_aegis_plate(
                mesh,
                cam,
                ring.center,
                [mid - spread, mid + spread],
                radii,
                color,
                bodies,
            );
        };
        plate(
            mesh,
            half + seam_angle,
            [(inner - seam).max(ring.floor), outer + seam],
            with_alpha(ARENA_INK_OUTLINE, 0.78 * ring.alpha),
        );
        plate(
            mesh,
            half,
            [inner, outer],
            with_alpha(body, 0.86 * ring.alpha),
        );
        if ring.bevels {
            plate(
                mesh,
                half * 0.70,
                [outer - (outer - inner) * 0.28, outer],
                with_alpha(edge, 0.80 * ring.alpha),
            );
        }
    }
}

fn push_aegis_plate(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    center: [f32; 2],
    [start, end]: [f32; 2],
    [r_in, r_out]: [f32; 2],
    color: LinearColor,
    bodies: &[BodySnapshot],
) {
    const SEGMENTS: u8 = 3;
    if !(r_out > r_in && r_in > 0.0 && end > start) {
        return;
    }
    let edge = |index: u8| {
        let angle = start + (end - start) * f32::from(index) / f32::from(SEGMENTS);
        [
            seismic_point(center, angle, r_in),
            seismic_point(center, angle, r_out),
        ]
    };
    let mut last = edge(0);
    for index in 1..=SEGMENTS {
        let next = edge(index);
        let quad = [last[0], last[1], next[1], next[0]];
        if seismic_clear(&quad, bodies) {
            let points = quad.map(|p| cam.world_to_ndc(p));
            let area = (points[1][0] - points[0][0]) * (points[2][1] - points[0][1])
                - (points[1][1] - points[0][1]) * (points[2][0] - points[0][0]);
            if area.is_finite() && area.abs() > 1e-10 {
                let [a, b, c, d] = points.map(|p| mesh.push_ndc_vertex(p, color));
                mesh.push_triangle(a, b, c);
                mesh.push_triangle(a, c, d);
            }
        }
        last = next;
    }
}

#[cfg(test)]
mod aegis_geometry_tests {
    use super::*;
    use crate::mesh::VERTEX_STRIDE_BYTES;
    use sim_core::{CompiledMatch, SimulationWorld, build_duel_match};

    fn effect(phase: SignaturePhase, progress: f32, radius_m: f32) -> SignatureEffectSnapshot {
        SignatureEffectSnapshot {
            runner_id: "aegis_shield".into(),
            kind: SignatureKind::AegisBastionNova,
            phase,
            progress,
            origin: [0.0, 0.0],
            target_pos: [0.0, 0.0],
            angle_rad: 0.25,
            radius_m,
            step_index: u8::from(phase == SignaturePhase::Detonate),
            empowered: false,
        }
    }

    fn camera() -> Camera2D {
        Camera2D::screen_only(crate::RenderConfig::new(crate::AspectRatio::Widescreen16x9))
    }

    fn render_with(
        eff: SignatureEffectSnapshot,
        role: FighterRole,
        eliminated: bool,
        enemy_pos: Option<[f32; 2]>,
    ) -> MeshBuilder {
        let mut config = build_duel_match(48_209, "aegis_shield", "titan_bow").unwrap();
        for c in &mut config.contestants {
            if c.id == "aegis_shield" {
                c.role = role;
            } else if role == FighterRole::Raider {
                c.role = FighterRole::RaidBoss;
            }
        }
        let compiled = CompiledMatch::try_new(&config).unwrap();
        let mut snapshot = SimulationWorld::from_compiled(&compiled, 48_209)
            .unwrap()
            .snapshot();
        if let Some(caster) = snapshot.bodies.iter_mut().find(|b| b.id == "aegis_shield") {
            caster.position = [0.0, 0.0];
            caster.role = role;
            caster.eliminated = eliminated;
        }
        if let Some(pos) = enemy_pos {
            if let Some(enemy) = snapshot.bodies.iter_mut().find(|b| b.id != "aegis_shield") {
                enemy.position = pos;
                enemy.eliminated = false;
            }
        } else {
            snapshot.bodies.retain(|b| b.id == "aegis_shield");
        }
        snapshot.signature_effects = vec![eff];
        let mut mesh = MeshBuilder::default();
        build_scene_mesh_selected(
            &mut mesh,
            camera(),
            &config.arena,
            &config.contestants,
            &snapshot,
            &FxState::default(),
            RenderTheme::Colosseum,
            None,
            None,
            Some(&PreviewSelection {
                runner_id: "aegis_shield",
                context_runner_id: None,
                mode: DiagnosticLayerMode::OverlayOnly,
                draw_signature: true,
                owner_projectiles: false,
                global_fx: false,
            }),
        );
        mesh
    }

    fn triangles(mesh: &MeshBuilder) -> Vec<[[f32; 2]; 3]> {
        let cam = camera();
        let vertices: Vec<_> = mesh
            .vertex_bytes()
            .as_chunks::<VERTEX_STRIDE_BYTES>()
            .0
            .iter()
            .map(|bytes| {
                assert!(
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .all(|num| f32::from_le_bytes(*num).is_finite())
                );
                [
                    f32::from_le_bytes(bytes[..4].try_into().unwrap()) * cam.width_px / 80.0,
                    f32::from_le_bytes(bytes[4..8].try_into().unwrap()) * cam.height_px / 80.0,
                ]
            })
            .collect();
        mesh.index_bytes()
            .as_chunks::<12>()
            .0
            .iter()
            .map(|bytes| {
                std::array::from_fn(|i| {
                    vertices
                        [u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()) as usize]
                })
            })
            .collect()
    }

    fn mean_radius(tris: &[[[f32; 2]; 3]]) -> f32 {
        assert_ne!(tris, [] as [[[f32; 2]; 3]; 0]);
        let sum: f64 = tris
            .iter()
            .flatten()
            .map(|p| f64::from(p[0]).hypot(f64::from(p[1])))
            .sum();
        let count = f64::from(u32::try_from(tris.len() * 3).unwrap_or(1));
        #[allow(clippy::cast_possible_truncation)]
        {
            (sum / count) as f32
        }
    }

    #[test]
    fn aegis_rejects_degenerate_eliminated_and_completed_detonate() {
        for bad in [
            SignatureEffectSnapshot {
                progress: f32::NAN,
                ..effect(SignaturePhase::Active, 0.5, 2.2)
            },
            SignatureEffectSnapshot {
                angle_rad: f32::INFINITY,
                ..effect(SignaturePhase::Active, 0.5, 2.2)
            },
            SignatureEffectSnapshot {
                radius_m: 0.05,
                ..effect(SignaturePhase::Active, 0.5, 2.2)
            },
            SignatureEffectSnapshot {
                origin: [f32::NAN, 0.0],
                ..effect(SignaturePhase::Telegraph, 0.5, 2.0)
            },
            effect(SignaturePhase::Detonate, 1.0, 4.6),
        ] {
            let mesh = render_with(bad, FighterRole::Normal, false, None);
            assert_eq!(mesh.vertex_bytes(), [] as [u8; 0]);
        }
        let elim = render_with(
            effect(SignaturePhase::Active, 0.4, 2.2),
            FighterRole::Normal,
            true,
            None,
        );
        assert_eq!(elim.vertex_bytes(), [] as [u8; 0]);
    }

    #[test]
    fn aegis_telegraph_closes_inward_with_open_interior() {
        let early = triangles(&render_with(
            effect(SignaturePhase::Telegraph, 0.1, 2.0),
            FighterRole::Normal,
            false,
            None,
        ));
        let late = triangles(&render_with(
            effect(SignaturePhase::Telegraph, 0.9, 2.0),
            FighterRole::Normal,
            false,
            None,
        ));
        assert_ne!(early, [] as [[[f32; 2]; 3]; 0]);
        assert_ne!(late, [] as [[[f32; 2]; 3]; 0]);
        assert!(
            mean_radius(&early) > mean_radius(&late) + 0.15,
            "telegraph plates should close inward: early={}, late={}",
            mean_radius(&early),
            mean_radius(&late)
        );
        for tri in early.iter().chain(&late) {
            for p in tri {
                assert!(
                    p[0].hypot(p[1]) > 0.72,
                    "telegraph must keep open caster interior: {p:?}"
                );
            }
        }
    }

    #[test]
    fn aegis_active_fortress_is_open_centered_rotates_and_simplifies_for_raider() {
        let base_eff = effect(SignaturePhase::Active, 0.4, 2.2);
        let normal_a = render_with(base_eff.clone(), FighterRole::Normal, false, None);
        let normal_b = render_with(base_eff.clone(), FighterRole::Normal, false, None);
        assert_eq!(normal_a.vertex_bytes(), normal_b.vertex_bytes());

        let rotated = render_with(
            SignatureEffectSnapshot {
                angle_rad: 0.95,
                ..base_eff.clone()
            },
            FighterRole::Normal,
            false,
            None,
        );
        assert_ne!(normal_a.vertex_bytes(), rotated.vertex_bytes());

        let normal_tris = triangles(&normal_a);
        assert_ne!(normal_tris, [] as [[[f32; 2]; 3]; 0]);
        for tri in &normal_tris {
            for p in tri {
                assert!(
                    p[0].hypot(p[1]) > 0.78,
                    "active bastion must not fill caster interior/face: {p:?}"
                );
            }
        }

        let raider_tris = triangles(&render_with(base_eff, FighterRole::Raider, false, None));
        assert_ne!(raider_tris, [] as [[[f32; 2]; 3]; 0]);
        assert!(
            raider_tris.len() < normal_tris.len(),
            "raider should simplify plate/bevel geometry: raider={}, normal={}",
            raider_tris.len(),
            normal_tris.len()
        );
    }

    #[test]
    fn aegis_detonate_expands_and_clears_enemy_and_boss_crown() {
        let early = triangles(&render_with(
            effect(SignaturePhase::Detonate, 0.1, 2.1),
            FighterRole::Normal,
            false,
            None,
        ));
        let mid = triangles(&render_with(
            effect(SignaturePhase::Detonate, 0.55, 3.5),
            FighterRole::Normal,
            false,
            None,
        ));
        assert_ne!(early, [] as [[[f32; 2]; 3]; 0]);
        assert_ne!(mid, [] as [[[f32; 2]; 3]; 0]);
        assert!(mean_radius(&mid) > mean_radius(&early) + 0.8);

        let enemy_pos = [2.2, 0.0];
        let guarded = triangles(&render_with(
            effect(SignaturePhase::Active, 0.5, 2.2),
            FighterRole::RaidBoss,
            false,
            Some(enemy_pos),
        ));
        assert_ne!(guarded, [] as [[[f32; 2]; 3]; 0]);
        for tri in &guarded {
            for p in tri {
                assert!(
                    (p[0] - enemy_pos[0]).hypot(p[1] - enemy_pos[1]) > 0.60,
                    "aegis plates must clear enemy body: {p:?}"
                );
                assert!(
                    p[0].hypot(p[1]) > 0.85,
                    "aegis plates must clear boss body + crown: {p:?}"
                );
            }
        }
    }
}

#[cfg(test)]
mod starfall_geometry_tests {
    use super::*;
    use crate::mesh::VERTEX_STRIDE_BYTES;
    use sim_core::{CompiledMatch, SimulationWorld, build_duel_match};

    fn effect(phase: SignaturePhase, progress: f32, step_index: u8) -> SignatureEffectSnapshot {
        SignatureEffectSnapshot {
            runner_id: "arcane_wand".into(),
            kind: SignatureKind::StarfallRicochet,
            phase,
            progress,
            origin: [0.0, 0.0],
            target_pos: [3.5, 0.0],
            angle_rad: 0.0,
            radius_m: 1.9,
            step_index,
            empowered: false,
        }
    }

    fn camera() -> Camera2D {
        Camera2D::screen_only(crate::RenderConfig::new(crate::AspectRatio::Widescreen16x9))
    }

    fn render_with(
        eff: SignatureEffectSnapshot,
        role: FighterRole,
        eliminated: bool,
        enemy_pos: Option<[f32; 2]>,
    ) -> MeshBuilder {
        let mut config = build_duel_match(48_209, "arcane_wand", "aegis_shield").unwrap();
        for c in &mut config.contestants {
            if c.id == "arcane_wand" {
                c.role = role;
            } else if role == FighterRole::Raider {
                c.role = FighterRole::RaidBoss;
            }
        }
        let compiled = CompiledMatch::try_new(&config).unwrap();
        let mut snapshot = SimulationWorld::from_compiled(&compiled, 48_209)
            .unwrap()
            .snapshot();
        if let Some(caster) = snapshot.bodies.iter_mut().find(|b| b.id == "arcane_wand") {
            caster.position = [0.0, 0.0];
            caster.role = role;
            caster.eliminated = eliminated;
        }
        if let Some(pos) = enemy_pos {
            if let Some(enemy) = snapshot.bodies.iter_mut().find(|b| b.id != "arcane_wand") {
                enemy.position = pos;
                enemy.eliminated = false;
            }
        } else {
            snapshot.bodies.retain(|b| b.id == "arcane_wand");
        }
        snapshot.signature_effects = vec![eff];
        let mut mesh = MeshBuilder::default();
        build_scene_mesh_selected(
            &mut mesh,
            camera(),
            &config.arena,
            &config.contestants,
            &snapshot,
            &FxState::default(),
            RenderTheme::Colosseum,
            None,
            None,
            Some(&PreviewSelection {
                runner_id: "arcane_wand",
                context_runner_id: None,
                mode: DiagnosticLayerMode::OverlayOnly,
                draw_signature: true,
                owner_projectiles: false,
                global_fx: false,
            }),
        );
        mesh
    }

    fn triangles(mesh: &MeshBuilder) -> Vec<[[f32; 2]; 3]> {
        let cam = camera();
        let vertices: Vec<_> = mesh
            .vertex_bytes()
            .as_chunks::<VERTEX_STRIDE_BYTES>()
            .0
            .iter()
            .map(|bytes| {
                assert!(
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .all(|num| f32::from_le_bytes(*num).is_finite())
                );
                [
                    f32::from_le_bytes(bytes[..4].try_into().unwrap()) * cam.width_px / 80.0,
                    f32::from_le_bytes(bytes[4..8].try_into().unwrap()) * cam.height_px / 80.0,
                ]
            })
            .collect();
        mesh.index_bytes()
            .as_chunks::<12>()
            .0
            .iter()
            .map(|bytes| {
                std::array::from_fn(|i| {
                    vertices
                        [u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()) as usize]
                })
            })
            .collect()
    }

    #[test]
    fn starfall_discards_non_finite_and_degenerate_inputs() {
        for invalid_radius in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let mut invalid = effect(SignaturePhase::Telegraph, 0.5, 0);
            invalid.radius_m = invalid_radius;
            assert_eq!(
                render_with(invalid, FighterRole::Normal, false, None).index_count(),
                0
            );
        }
        let mut nan_angle = effect(SignaturePhase::Active, 0.25, 1);
        nan_angle.angle_rad = f32::NAN;
        assert_eq!(
            render_with(nan_angle, FighterRole::Normal, false, None).index_count(),
            0
        );
        let mut nan_origin = effect(SignaturePhase::Detonate, 0.2, 4);
        nan_origin.origin = [f32::NAN, 0.0];
        assert_eq!(
            render_with(nan_origin, FighterRole::Normal, false, None).index_count(),
            0
        );
    }

    #[test]
    fn starfall_telegraph_is_directional_and_mirrors_aim() {
        let mut cue = effect(SignaturePhase::Telegraph, 0.6, 0);
        let forward_mesh = render_with(cue.clone(), FighterRole::Normal, false, None);
        let forward_tris = triangles(&forward_mesh);
        assert_ne!(forward_tris.as_slice(), &[] as &[[[f32; 2]; 3]]);
        let forward_count = f32::from(u16::try_from(forward_tris.len() * 3).unwrap_or(u16::MAX));
        let forward_mean_x: f32 =
            forward_tris.iter().flatten().map(|p| p[0]).sum::<f32>() / forward_count;
        assert!(
            forward_mean_x > 0.05,
            "telegraph sigil must orient forward along angle_rad (mean_x={forward_mean_x})"
        );
        cue.angle_rad = PI;
        let reverse_mesh = render_with(cue, FighterRole::Normal, false, None);
        let reverse_tris = triangles(&reverse_mesh);
        let reverse_count = f32::from(u16::try_from(reverse_tris.len() * 3).unwrap_or(u16::MAX));
        let reverse_mean_x: f32 =
            reverse_tris.iter().flatten().map(|p| p[0]).sum::<f32>() / reverse_count;
        assert!(
            reverse_mean_x < -0.05 && (forward_mean_x + reverse_mean_x).abs() < 1e-3,
            "reversing angle_rad must mirror telegraph direction (fwd={forward_mean_x}, rev={reverse_mean_x})"
        );
    }

    #[test]
    fn starfall_active_responds_to_step_index_repeats_on_hold_and_scales_for_raider() {
        let step1 = effect(SignaturePhase::Active, 0.0, 1);
        let step2 = effect(SignaturePhase::Active, 0.0, 2);
        let mesh1 = render_with(step1.clone(), FighterRole::Normal, false, None);
        let mesh2 = render_with(step2, FighterRole::Normal, false, None);
        assert!(mesh1.index_count() > 0 && mesh2.index_count() > 0);
        assert_ne!(
            mesh1.vertex_bytes(),
            mesh2.vertex_bytes(),
            "different step_index fire facets must differ"
        );
        assert_eq!(
            mesh1.vertex_bytes(),
            render_with(step1.clone(), FighterRole::Normal, false, None).vertex_bytes(),
            "held snapshot must repeat identical vertices"
        );
        let raider_mesh = render_with(step1, FighterRole::Raider, false, None);
        assert!(raider_mesh.index_count() > 0);
        assert!(
            raider_mesh.index_count() < mesh1.index_count(),
            "raider role must simplify sigil wedge density ({} vs {})",
            raider_mesh.index_count(),
            mesh1.index_count()
        );
    }

    #[test]
    fn starfall_detonate_fades_cleanly_and_clears_on_elimination() {
        let early = effect(SignaturePhase::Detonate, 0.15, 4);
        assert!(render_with(early.clone(), FighterRole::Normal, false, None).index_count() > 0);
        assert_eq!(
            render_with(early, FighterRole::Normal, true, None).index_count(),
            0
        );
        assert_eq!(
            render_with(
                effect(SignaturePhase::Detonate, 1.0, 4),
                FighterRole::Normal,
                false,
                None
            )
            .index_count(),
            0
        );
    }

    #[test]
    fn starfall_clears_living_bodies_and_boss_crown() {
        let enemy_pos = [1.85, 0.0];
        let cue = effect(SignaturePhase::Active, 0.0, 1);
        let mesh = render_with(cue, FighterRole::Normal, false, Some(enemy_pos));
        let tris = triangles(&mesh);
        assert_ne!(tris.as_slice(), &[] as &[[[f32; 2]; 3]]);
        let clearance = 0.65_f32;
        for tri in tris {
            for i in 0..3 {
                let [ax, ay] = tri[i];
                let [bx, by] = tri[(i + 1) % 3];
                let (dx, dy) = (bx - ax, by - ay);
                let (cx, cy) = (enemy_pos[0] - ax, enemy_pos[1] - ay);
                let len_sq = dx * dx + dy * dy;
                let t = if len_sq > 1e-10 {
                    ((cx * dx + cy * dy) / len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                assert!(
                    (cx - t * dx).hypot(cy - t * dy) >= clearance - 1e-3,
                    "sigil triangle encroached on enemy body clearance"
                );
            }
        }
    }
}

fn draw_sig_starfall_ricochet(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    eff: &SignatureEffectSnapshot,
    [primary, secondary]: [LinearColor; 2],
    thickness: f32,
    bodies: &[BodySnapshot],
) {
    if !eff.progress.is_finite()
        || !eff.angle_rad.is_finite()
        || !eff.radius_m.is_finite()
        || eff.radius_m <= 0.1
        || !eff.origin.into_iter().all(f32::is_finite)
        || !(0.75..=1.45).contains(&thickness)
        || !primary.into_iter().chain(secondary).all(f32::is_finite)
    {
        return;
    }
    let caster = bodies.iter().find(|body| body.id == eff.runner_id);
    if caster.is_some_and(|body| body.eliminated || !body.position.into_iter().all(f32::is_finite))
    {
        return;
    }
    let center = caster.map_or(eff.origin, |body| body.position);
    let caster_r = caster.map_or(0.55, |body| {
        if body.body_radius.is_finite() && body.body_radius > 0.0 {
            body.body_radius
        } else {
            0.55
        }
    });
    let boss_pad = if caster.is_some_and(|body| body.role == FighterRole::RaidBoss) {
        0.24
    } else {
        0.0
    };
    let progress = eff.progress.clamp(0.0, 1.0);
    let inner_floor = caster_r + boss_pad + 0.14;
    let base_r = eff.radius_m.clamp(inner_floor + 0.24, 3.0);
    let body_tint = iaido_tint(ARENA_IRON_BASE, primary, 0.62);
    let crystal_edge = iaido_tint(IMPACT_FLASH_IVORY, secondary, 0.28);
    let wedge_count: u8 = if thickness < 1.0 { 4 } else { 6 };

    match eff.phase {
        SignaturePhase::Telegraph => {
            draw_starfall_telegraph(
                mesh,
                cam,
                eff,
                center,
                [progress, inner_floor, base_r, thickness],
                [body_tint, crystal_edge],
                wedge_count,
                bodies,
            );
        }
        SignaturePhase::Active => {
            draw_starfall_active(
                mesh,
                cam,
                eff,
                center,
                [progress, inner_floor, base_r, thickness],
                [body_tint, crystal_edge],
                wedge_count,
                bodies,
            );
        }
        SignaturePhase::Detonate => {
            let fade = (1.0 - progress).powi(2);
            if fade <= 0.01 {
                return;
            }
            let cur_r = (base_r * (0.96 + 0.18 * progress)).max(inner_floor + 0.14);
            let band = (0.12 * fade.sqrt() + 0.03) * thickness;
            let inner_r = (cur_r - band).max(inner_floor);
            let rot = eff.angle_rad + 1.15 + progress * 0.45;
            let half_span = (TAU / f32::from(wedge_count)) * (0.24 * (0.55 + 0.45 * fade));
            draw_starfall_ring(
                mesh,
                cam,
                center,
                [rot, half_span, inner_r, cur_r],
                [
                    with_alpha(ARENA_INK_OUTLINE, 0.68 * fade),
                    with_alpha(body_tint, 0.60 * fade),
                    with_alpha(crystal_edge, 0.72 * fade),
                ],
                wedge_count,
                thickness,
                bodies,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_starfall_telegraph(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    eff: &SignatureEffectSnapshot,
    center: [f32; 2],
    [progress, inner_floor, base_r, thickness]: [f32; 4],
    [body_tint, crystal_edge]: [LinearColor; 2],
    wedge_count: u8,
    bodies: &[BodySnapshot],
) {
    let cur_r = (base_r * (1.12 - 0.18 * progress)).max(inner_floor + 0.16);
    let band = (0.12 + 0.05 * progress) * thickness;
    let inner_r = (cur_r - band).max(inner_floor);
    let rot = eff.angle_rad + 0.22 * (1.0 - progress);
    let alpha = 0.45 + 0.42 * progress;
    draw_starfall_ring(
        mesh,
        cam,
        center,
        [rot, (TAU / f32::from(wedge_count)) * 0.29, inner_r, cur_r],
        [
            with_alpha(ARENA_INK_OUTLINE, 0.78 * alpha),
            with_alpha(body_tint, 0.72 * alpha),
            with_alpha(crystal_edge, 0.62 * alpha),
        ],
        wedge_count,
        thickness,
        bodies,
    );
    push_starfall_chevron(
        mesh,
        cam,
        center,
        eff.angle_rad,
        [
            (cur_r - 0.04).max(inner_floor),
            cur_r + (0.28 + 0.14 * progress) * thickness,
        ],
        (0.15 + 0.05 * progress) * thickness,
        [
            with_alpha(ARENA_INK_OUTLINE, 0.84 * alpha),
            with_alpha(body_tint, 0.82 * alpha),
            with_alpha(crystal_edge, 0.92 * alpha),
        ],
        bodies,
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_starfall_ring(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    center: [f32; 2],
    [rot, half_span, inner_r, outer_r]: [f32; 4],
    colors: [LinearColor; 3],
    wedge_count: u8,
    thickness: f32,
    bodies: &[BodySnapshot],
) {
    for idx in 0..wedge_count {
        let angle = rot + f32::from(idx) * (TAU / f32::from(wedge_count));
        push_starfall_wedge(
            mesh,
            cam,
            center,
            angle,
            half_span,
            [inner_r, outer_r],
            colors,
            thickness,
            bodies,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_starfall_active(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    eff: &SignatureEffectSnapshot,
    center: [f32; 2],
    [progress, inner_floor, base_r, thickness]: [f32; 4],
    [body_tint, crystal_edge]: [LinearColor; 2],
    wedge_count: u8,
    bodies: &[BodySnapshot],
) {
    let cur_r = (base_r * 0.96).max(inner_floor + 0.18);
    let band = 0.14 * thickness;
    let inner_r = (cur_r - band).max(inner_floor);
    let step_idx = eff.step_index.saturating_sub(1).min(3);
    let (spread, fire_mark) = match step_idx {
        0 => (-0.16_f32, 0.0_f32),
        1 => (0.16_f32, 8.0 / 34.0),
        2 => (-0.06_f32, 16.0 / 34.0),
        _ => (0.06_f32, 24.0 / 34.0),
    };
    let pulse = if eff.step_index == 0 {
        0.35
    } else if progress < fire_mark {
        0.85
    } else {
        (1.0 - ((progress - fire_mark) * 34.0) / 6.0).clamp(0.18, 1.0)
    };
    let rot = eff.angle_rad + progress * 1.15 + f32::from(eff.step_index) * 0.18;
    let half_span = (TAU / f32::from(wedge_count)) * 0.28;
    let launch_angle = eff.angle_rad + spread;
    let highlight_idx = step_idx % wedge_count;
    for idx in 0..wedge_count {
        let angle = rot + f32::from(idx) * (TAU / f32::from(wedge_count));
        let highlight_boost = if idx == highlight_idx { 0.94 } else { 0.56 };
        push_starfall_wedge(
            mesh,
            cam,
            center,
            angle,
            half_span,
            [inner_r, cur_r],
            [
                with_alpha(ARENA_INK_OUTLINE, 0.78),
                with_alpha(body_tint, 0.74),
                with_alpha(crystal_edge, highlight_boost),
            ],
            thickness,
            bodies,
        );
    }
    push_starfall_chevron(
        mesh,
        cam,
        center,
        launch_angle,
        [
            (cur_r - 0.06).max(inner_floor),
            cur_r + (0.30 + 0.22 * pulse) * thickness,
        ],
        (0.14 + 0.08 * pulse) * thickness,
        [
            with_alpha(ARENA_INK_OUTLINE, 0.86 * (0.55 + 0.45 * pulse)),
            with_alpha(body_tint, 0.84 * (0.55 + 0.45 * pulse)),
            with_alpha(crystal_edge, 0.96 * (0.50 + 0.50 * pulse)),
        ],
        bodies,
    );
    if pulse > 0.30 && (thickness >= 1.0 || pulse > 0.50) {
        for sign in [-1.0_f32, 1.0_f32] {
            let shard_angle = launch_angle + sign * 0.18;
            let shard_r0 = (cur_r + 0.04 * thickness).max(inner_floor);
            let shard_r1 = shard_r0 + 0.24 * pulse * thickness;
            push_starfall_chevron(
                mesh,
                cam,
                center,
                shard_angle,
                [shard_r0, shard_r1],
                0.065 * thickness,
                [
                    with_alpha(ARENA_INK_OUTLINE, 0.66 * pulse),
                    with_alpha(body_tint, 0.62 * pulse),
                    with_alpha(crystal_edge, 0.86 * pulse),
                ],
                bodies,
            );
        }
    }
}

fn starfall_point(origin: [f32; 2], angle: f32, radius: f32) -> [f32; 2] {
    let (s, c) = angle.sin_cos();
    [origin[0] + c * radius, origin[1] + s * radius]
}

fn starfall_clear<const N: usize>(points: &[[f32; 2]; N], bodies: &[BodySnapshot]) -> bool {
    if !points.iter().flatten().all(|coord| coord.is_finite()) {
        return false;
    }
    bodies.iter().filter(|body| !body.eliminated).all(|body| {
        if !body.position.into_iter().all(f32::is_finite)
            || !body.body_radius.is_finite()
            || body.body_radius <= 0.0
        {
            return false;
        }
        let crown = if body.role == FighterRole::RaidBoss {
            0.22
        } else {
            0.0
        };
        let clearance = f64::from(body.body_radius) + crown + 0.10;
        let [cx, cy] = body.position.map(f64::from);
        let mut sides = [false; 2];
        for (start, end) in points.iter().zip(points.iter().cycle().skip(1)) {
            let [ax, ay] = start.map(f64::from);
            let [bx, by] = end.map(f64::from);
            let (dx, dy) = (bx - ax, by - ay);
            let (x, y) = (cx - ax, cy - ay);
            let cross = dx * y - dy * x;
            sides[0] |= cross < 0.0;
            sides[1] |= cross > 0.0;
            let len_sq = dx * dx + dy * dy;
            let t = if len_sq == 0.0 {
                0.0
            } else {
                ((x * dx + y * dy) / len_sq).clamp(0.0, 1.0)
            };
            let (near_x, near_y) = (x - t * dx, y - t * dy);
            if near_x * near_x + near_y * near_y < clearance * clearance {
                return false;
            }
        }
        sides[0] && sides[1]
    })
}

fn push_starfall_quad(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    quad: [[f32; 2]; 4],
    color: LinearColor,
    bodies: &[BodySnapshot],
) {
    if color[3] <= 0.005 || !starfall_clear(&quad, bodies) {
        return;
    }
    let ndc = quad.map(|p| cam.world_to_ndc(p));
    let area = (ndc[1][0] - ndc[0][0]) * (ndc[2][1] - ndc[0][1])
        - (ndc[1][1] - ndc[0][1]) * (ndc[2][0] - ndc[0][0]);
    if !area.is_finite() || area.abs() <= 1e-10 {
        return;
    }
    let [a, b, c, d] = ndc.map(|p| mesh.push_ndc_vertex(p, color));
    mesh.push_triangle(a, b, c);
    mesh.push_triangle(a, c, d);
}

#[allow(clippy::too_many_arguments)]
fn push_starfall_wedge(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    center: [f32; 2],
    angle: f32,
    half_span: f32,
    [inner_r, outer_r]: [f32; 2],
    [ink_color, body_color, bevel_color]: [LinearColor; 3],
    thickness: f32,
    bodies: &[BodySnapshot],
) {
    if outer_r - inner_r < 0.03 || half_span < 0.02 {
        return;
    }
    let ink_pad = 0.028 * thickness;
    let bevel_w = ((outer_r - inner_r) * 0.34).max(0.024);
    let build_half = |r0: f32, r1: f32, a0: f32, a1: f32, col: LinearColor, m: &mut MeshBuilder| {
        let quad = [
            starfall_point(center, a0, r0),
            starfall_point(center, a0, r1),
            starfall_point(center, a1, r1),
            starfall_point(center, a1, r0),
        ];
        push_starfall_quad(m, cam, quad, col, bodies);
    };
    let mid_r = outer_r + 0.055 * thickness;
    // Left and right faceted halves meeting at an outward crystal apex at `angle`.
    for &(side_a, side_b) in &[(angle - half_span, angle), (angle, angle + half_span)] {
        let (r0_a, r1_a, r0_b, r1_b) = if side_a < angle {
            (inner_r, outer_r, inner_r + 0.02 * thickness, mid_r)
        } else {
            (inner_r + 0.02 * thickness, mid_r, inner_r, outer_r)
        };
        let ink_quad = [
            starfall_point(center, side_a, (r0_a - ink_pad).max(0.05)),
            starfall_point(center, side_a, r1_a + ink_pad),
            starfall_point(center, side_b, r1_b + ink_pad),
            starfall_point(center, side_b, (r0_b - ink_pad).max(0.05)),
        ];
        push_starfall_quad(mesh, cam, ink_quad, ink_color, bodies);
        let body_quad = [
            starfall_point(center, side_a, r0_a),
            starfall_point(center, side_a, r1_a),
            starfall_point(center, side_b, r1_b),
            starfall_point(center, side_b, r0_b),
        ];
        push_starfall_quad(mesh, cam, body_quad, body_color, bodies);
        build_half(
            (r1_a - bevel_w).max(r0_a),
            r1_a,
            side_a,
            side_b,
            bevel_color,
            mesh,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn push_starfall_chevron(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    center: [f32; 2],
    angle: f32,
    [inner_r, outer_r]: [f32; 2],
    half_width: f32,
    [ink_color, body_color, edge_color]: [LinearColor; 3],
    bodies: &[BodySnapshot],
) {
    if outer_r - inner_r < 0.04 || half_width < 0.01 {
        return;
    }
    let (s, c) = angle.sin_cos();
    let pt = |along: f32, across: f32| {
        [
            center[0] + c * along - s * across,
            center[1] + s * along + c * across,
        ]
    };
    let mid_r = inner_r + (outer_r - inner_r) * 0.38;
    let ink_pad = 0.032;
    let ink_diamond = [
        pt((inner_r - ink_pad).max(0.05), 0.0),
        pt(mid_r, -(half_width + ink_pad)),
        pt(outer_r + ink_pad * 1.4, 0.0),
        pt(mid_r, half_width + ink_pad),
    ];
    push_starfall_quad(mesh, cam, ink_diamond, ink_color, bodies);
    let body_diamond = [
        pt(inner_r, 0.0),
        pt(mid_r, -half_width),
        pt(outer_r, 0.0),
        pt(mid_r, half_width),
    ];
    push_starfall_quad(mesh, cam, body_diamond, body_color, bodies);
    let edge_diamond = [
        pt(mid_r, 0.0),
        pt(mid_r + (outer_r - mid_r) * 0.25, -half_width * 0.44),
        pt(outer_r, 0.0),
        pt(mid_r + (outer_r - mid_r) * 0.25, half_width * 0.44),
    ];
    push_starfall_quad(mesh, cam, edge_diamond, edge_color, bodies);
}

const AXE_DASH_END_PROGRESS: f32 = 0.35;
const AXE_SHOCK_PROGRESS: f32 = AXE_DASH_END_PROGRESS + 0.65 * (15.0 / 20.0);
const AXE_CLEAVE_WIDTH: f32 = 0.59;
const AXE_RECOVERY_WIDTH: f32 = 0.46;

fn draw_sig_guillotine_rampage(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    eff: &SignatureEffectSnapshot,
    colors: [LinearColor; 2],
    thickness: f32,
    bodies: &[BodySnapshot],
) {
    let [primary, secondary] = colors;
    if !eff.radius_m.is_finite()
        || eff.radius_m <= 0.0
        || !eff.progress.is_finite()
        || !eff.angle_rad.is_finite()
        || !eff.origin.iter().all(|axis| axis.is_finite())
        || !thickness.is_finite()
        || thickness <= 0.001
    {
        return;
    }
    let radius = eff.radius_m.clamp(1.0, 6.2);
    let width = AXE_CLEAVE_WIDTH * thickness;
    let material = axe_material_tint(primary);
    let edge = axe_rgb_mix(secondary, IMPACT_FLASH_IVORY, 0.58);
    match eff.phase {
        SignaturePhase::Telegraph => {
            draw_axe_telegraph(mesh, cam, eff, bodies, radius, [material, edge], thickness);
        }
        SignaturePhase::Active if eff.progress < AXE_DASH_END_PROGRESS => {
            let rear_clearance = match bodies.iter().find(|body| body.id == eff.runner_id) {
                Some(body) if body.body_radius.is_finite() && body.body_radius > 0.0 => {
                    body.body_radius + 0.08
                }
                Some(_) => return,
                None => 0.55,
            };
            draw_axe_dash(mesh, cam, eff, material, thickness, rear_clearance);
        }
        SignaturePhase::Active => {
            let sweep = [eff.angle_rad - 2.10, eff.angle_rad];
            let build =
                ((eff.progress - AXE_DASH_END_PROGRESS) / (2.0 * 0.65 / 20.0)).clamp(0.0, 1.0);
            let width = width * (0.72 + 0.28 * build);
            push_axe_cleave_band(
                mesh,
                cam,
                eff.origin,
                radius,
                sweep,
                width,
                0,
                [0.0, 1.0],
                with_alpha(ARENA_INK_OUTLINE, 0.94),
                bodies,
            );
            push_axe_cleave_band(
                mesh,
                cam,
                eff.origin,
                radius,
                sweep,
                width,
                0,
                [0.12, 0.70],
                with_alpha(material, 0.88),
                bodies,
            );
            push_axe_cleave_band(
                mesh,
                cam,
                eff.origin,
                radius,
                sweep,
                width,
                10,
                [0.0, 0.21],
                with_alpha(edge, 0.94),
                bodies,
            );

            draw_axe_pressure_front(mesh, cam, eff, [material, edge], thickness, bodies);
        }
        SignaturePhase::Detonate => {
            draw_axe_recovery(
                mesh,
                cam,
                eff,
                primary,
                AXE_RECOVERY_WIDTH * thickness,
                bodies,
            );
        }
    }
}

fn draw_axe_recovery(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    eff: &SignatureEffectSnapshot,
    primary: LinearColor,
    width: f32,
    bodies: &[BodySnapshot],
) {
    let Some(body) = bodies
        .iter()
        .find(|body| body.id == eff.runner_id && !body.eliminated)
    else {
        return;
    };
    if !body.weapon_angle.is_finite() {
        return;
    }
    // Progress is normalized by the configured recovery length in the core.
    let recovery_steps = body.ultimate_duration_ticks.max(52) - 41;
    #[allow(clippy::cast_precision_loss)]
    let fade = (1.0 - eff.progress * recovery_steps as f32 / 6.0).clamp(0.0, 1.0);
    if fade > 0.0 {
        let angle = body.weapon_angle - 0.18;
        let cleave_radius = if eff.empowered {
            eff.radius_m - 1.8 * eff.progress
        } else {
            eff.radius_m
        };
        push_axe_cleave_band(
            mesh,
            cam,
            body.position,
            cleave_radius.clamp(1.0, 6.2),
            [angle - 0.84 * fade, angle],
            width * 0.45 * fade,
            0,
            [0.0, 1.0],
            with_alpha(axe_iron_tint(primary), 0.32 * fade * fade),
            bodies,
        );
    }
}

fn draw_axe_pressure_front(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    eff: &SignatureEffectSnapshot,
    colors: [LinearColor; 2],
    thickness: f32,
    bodies: &[BodySnapshot],
) {
    // The shock's authored reach is independent of the cleave radius in the snapshot.
    if eff.empowered && eff.step_index == 1 && (eff.progress - AXE_SHOCK_PROGRESS).abs() <= 1e-6 {
        let [material, edge] = colors;
        for sector in 0_u8..4 {
            let center_angle = eff.angle_rad + f32::from(sector) * TAU / 4.0;
            let start = center_angle - 0.24;
            let end = center_angle + 0.24;
            let width = 0.32 * thickness;
            for (angles, band_width, insets, color) in [
                (
                    [start, end],
                    width,
                    [0.0, 1.0],
                    with_alpha(ARENA_INK_OUTLINE, 0.86),
                ),
                (
                    [start, end],
                    width,
                    [0.11, 0.71],
                    with_alpha(material, 0.77),
                ),
                (
                    [start + 0.10, end - 0.04],
                    width * 0.92,
                    [0.0, 0.24],
                    with_alpha(edge, 0.89),
                ),
            ] {
                push_axe_cleave_band(
                    mesh, cam, eff.origin, 4.64, angles, band_width, 0, insets, color, bodies,
                );
            }
        }
    }
}

fn axe_iron_tint(accent: LinearColor) -> LinearColor {
    axe_rgb_mix(ARENA_IRON_BASE, accent, 0.48)
}

fn axe_material_tint(accent: LinearColor) -> LinearColor {
    axe_rgb_mix(ARENA_IRON_BASE, accent, 0.77)
}

fn axe_rgb_mix(mut base: LinearColor, accent: LinearColor, amount: f32) -> LinearColor {
    for (channel, accent) in base[..3].iter_mut().zip(accent) {
        *channel = *channel * (1.0 - amount) + accent * amount;
    }
    base
}

fn draw_axe_telegraph(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    eff: &SignatureEffectSnapshot,
    bodies: &[BodySnapshot],
    radius: f32,
    colors: [LinearColor; 2],
    thickness: f32,
) {
    let progress = eff.progress.clamp(0.0, 1.0);
    let (sin, cos) = eff.angle_rad.sin_cos();
    let caster_radius = bodies
        .iter()
        .find(|body| body.id == eff.runner_id)
        .map_or(0.55, |body| body.body_radius);
    let inner = (radius * 0.42).max(caster_radius + 0.18);
    let outer = radius * 0.82;
    if outer - inner < 0.08 {
        return;
    }
    let [material, edge] = colors;
    let half_width = (0.94 - 0.30 * progress) * thickness * 0.5;
    let center = f32::midpoint(inner, outer);
    // Leave open the side nearest the locked runner; the facet still follows the aim axis.
    let lateral = half_width * 1.05;
    let point = |forward: f32, side: f32| {
        [
            eff.origin[0] + cos * forward - sin * (side + lateral),
            eff.origin[1] + sin * forward + cos * (side + lateral),
        ]
    };
    let facet_center = point(center, 0.0);
    let face = [
        point(inner, -half_width * 0.30),
        point(outer - 0.16, -half_width),
        point(outer, half_width * 0.82),
        point(center + 0.04, half_width),
        point(inner, half_width * 0.39),
    ];
    let inset = face.map(|[x, y]| {
        [
            facet_center[0] + (x - facet_center[0]) * 0.66,
            facet_center[1] + (y - facet_center[1]) * 0.62,
        ]
    });
    for (shape, color) in [
        (face, with_alpha(ARENA_INK_OUTLINE, 0.69 + 0.19 * progress)),
        (inset, with_alpha(material, 0.76)),
    ] {
        let vertex = |mesh: &mut MeshBuilder, point| {
            let alpha = color[3] * axe_body_visibility(point, bodies, 0.06);
            mesh.push_ndc_vertex(cam.world_to_ndc(point), with_alpha(color, alpha))
        };
        let center = vertex(mesh, facet_center);
        let corners = shape.map(|point| vertex(mesh, point));
        for (a, b) in corners.into_iter().zip(corners.into_iter().cycle().skip(1)) {
            mesh.push_triangle(center, a, b);
        }
    }
    let edge_center = [
        f32::midpoint(face[1][0], face[2][0]),
        f32::midpoint(face[1][1], face[2][1]),
    ];
    let visibility = axe_body_visibility(edge_center, bodies, 0.14);
    mesh.push_world_segment(
        cam,
        face[1],
        face[2],
        0.095 * thickness,
        with_alpha(edge, (0.75 + 0.17 * progress) * visibility),
    );
}

fn draw_axe_dash(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    eff: &SignatureEffectSnapshot,
    accent: LinearColor,
    thickness: f32,
    rear_clearance: f32,
) {
    let [x, y] = eff.target_pos;
    let dx = x - eff.origin[0];
    let dy = y - eff.origin[1];
    let distance = dx.hypot(dy);
    let length = distance.min(1.35);
    if !rear_clearance.is_finite()
        || rear_clearance <= 0.0
        || !distance.is_finite()
        || distance <= 0.0
        || length - rear_clearance < 0.04
    {
        return;
    }
    // The snapshot supplies the path endpoints, but cannot identify the previous dash sample.
    let [ux, uy] = [dx / distance, dy / distance];
    let half_width = 0.155 * thickness;
    let tip = [x - ux * length, y - uy * length];
    let [x, y] = [x - ux * rear_clearance, y - uy * rear_clearance];
    let left = [x - uy * half_width, y + ux * half_width];
    let right = [x + uy * half_width, y - ux * half_width];
    let tail = mesh.push_ndc_vertex(cam.world_to_ndc(tip), with_alpha(ARENA_INK_OUTLINE, 0.0));
    let left = mesh.push_ndc_vertex(cam.world_to_ndc(left), with_alpha(ARENA_INK_OUTLINE, 0.86));
    let right = mesh.push_ndc_vertex(cam.world_to_ndc(right), with_alpha(ARENA_INK_OUTLINE, 0.84));
    mesh.push_triangle(tail, right, left);

    let accent_length = (length - rear_clearance) * 0.48;
    let tail = mesh.push_ndc_vertex(
        cam.world_to_ndc([x - ux * accent_length, y - uy * accent_length]),
        with_alpha(accent, 0.10),
    );
    let left = mesh.push_ndc_vertex(
        cam.world_to_ndc([x - uy * half_width * 0.44, y + ux * half_width * 0.44]),
        with_alpha(accent, 0.82),
    );
    let right = mesh.push_ndc_vertex(
        cam.world_to_ndc([x + uy * half_width * 0.44, y - ux * half_width * 0.44]),
        with_alpha(accent, 0.82),
    );
    mesh.push_triangle(tail, right, left);
}

#[allow(clippy::too_many_arguments)]
fn push_axe_cleave_band(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    center: [f32; 2],
    radius: f32,
    angles: [f32; 2],
    width: f32,
    first_sample: u8,
    insets: [f32; 2],
    color: LinearColor,
    bodies: &[BodySnapshot],
) {
    let span = angles[1] - angles[0];
    if width < 0.001 || span < 0.001 {
        return;
    }
    let mut previous: Option<[u32; 2]> = None;
    for i in first_sample..=16 {
        let u = f32::from(i) / 16.0;
        let angle = angles[0] + span * u;
        let width = width * axe_width_profile(u);
        let (sin, cos) = angle.sin_cos();
        let [outer, inner] = insets.map(|inset| {
            let r = radius - width * inset;
            let point = [center[0] + cos * r, center[1] + sin * r];
            let alpha = color[3] * axe_body_visibility(point, bodies, 0.12);
            mesh.push_ndc_vertex(cam.world_to_ndc(point), with_alpha(color, alpha))
        });
        if let Some([last_outer, last_inner]) = previous {
            mesh.push_triangle(last_inner, last_outer, outer);
            mesh.push_triangle(last_inner, outer, inner);
        }
        previous = Some([outer, inner]);
    }
}

fn axe_body_visibility(point: [f32; 2], bodies: &[BodySnapshot], padding: f32) -> f32 {
    // Fade locally over occupied discs while keeping the shared scene order intact.
    bodies
        .iter()
        .filter(|body| !body.eliminated)
        .fold(1.0_f32, |visible, body| {
            let crown = if body.role == FighterRole::RaidBoss {
                0.22
            } else {
                0.0
            };
            let reach = body.body_radius + crown + padding;
            let distance = (body.position[0] - point[0]).hypot(body.position[1] - point[1]);
            visible.min(((distance - reach) / 0.24).clamp(0.10, 1.0))
        })
}

fn axe_width_profile(u: f32) -> f32 {
    let (a, b) = if u < 0.18 {
        ([0.0, 0.10], [0.18, 0.48])
    } else if u < 0.58 {
        ([0.18, 0.48], [0.58, 1.0])
    } else if u < 0.85 {
        ([0.58, 1.0], [0.85, 0.78])
    } else {
        ([0.85, 0.78], [1.0, 0.12])
    };
    a[1] + (b[1] - a[1]) * ((u - a[0]) / (b[0] - a[0]))
}

#[cfg(test)]
mod axe_geometry_tests {
    use super::*;
    use crate::mesh::VERTEX_STRIDE_BYTES;

    fn camera() -> Camera2D {
        Camera2D::screen_only(crate::RenderConfig::new(crate::AspectRatio::Widescreen16x9))
    }

    fn effect(phase: SignaturePhase, progress: f32) -> SignatureEffectSnapshot {
        SignatureEffectSnapshot {
            runner_id: "axe".into(),
            kind: SignatureKind::GuillotineRampage,
            phase,
            progress,
            origin: [0.0, 0.0],
            target_pos: [0.0, 0.0],
            angle_rad: 0.0,
            radius_m: 3.0,
            step_index: 0,
            empowered: false,
        }
    }

    fn render(eff: &SignatureEffectSnapshot, thickness: f32) -> MeshBuilder {
        render_with_bodies(eff, thickness, &[])
    }

    fn render_with_bodies(
        eff: &SignatureEffectSnapshot,
        thickness: f32,
        bodies: &[BodySnapshot],
    ) -> MeshBuilder {
        let mut mesh = MeshBuilder::default();
        draw_sig_guillotine_rampage(
            &mut mesh,
            camera(),
            eff,
            [BADGE_ELIM_RED, GOLD_ACCENT],
            thickness,
            bodies,
        );
        mesh
    }

    fn vertices(mesh: &MeshBuilder) -> Vec<[f32; 2]> {
        mesh.vertex_bytes()
            .as_chunks::<VERTEX_STRIDE_BYTES>()
            .0
            .iter()
            .map(|bytes| {
                let cam = camera();
                [
                    f32::from_le_bytes(bytes[..4].try_into().unwrap()) * cam.width_px / 80.0,
                    f32::from_le_bytes(bytes[4..8].try_into().unwrap()) * cam.height_px / 80.0,
                ]
            })
            .collect()
    }

    fn vertex_colors(mesh: &MeshBuilder) -> impl Iterator<Item = LinearColor> + '_ {
        mesh.vertex_bytes()
            .as_chunks::<VERTEX_STRIDE_BYTES>()
            .0
            .iter()
            .map(|bytes| {
                std::array::from_fn(|i| {
                    f32::from_le_bytes(bytes[8 + i * 4..12 + i * 4].try_into().unwrap())
                })
            })
    }

    #[test]
    fn axe_telegraph_keeps_a_material_face_near_a_target() {
        let eff = effect(SignaturePhase::Telegraph, 0.8);
        let open = render(&eff, 1.0);
        assert!(vertex_colors(&open).any(|color| color[3] >= 0.75));
        let mut target = caster();
        target.id = "target".into();
        target.position = [2.0, 0.4];
        let crowded = render_with_bodies(&eff, 1.0, &[target]);
        assert_eq!(open.index_count(), crowded.index_count());
        assert_ne!(open.vertex_bytes(), crowded.vertex_bytes());
        assert!(vertex_colors(&crowded).any(|color| color[3] > 0.05));
    }

    #[test]
    fn axe_cleave_is_open_tapered_bounded_and_deterministic() {
        let eff = effect(SignaturePhase::Active, 0.55);
        let mesh = render(&eff, 1.0);
        let repeated = render(&eff, 1.0);
        assert_eq!(mesh.vertex_bytes(), repeated.vertex_bytes());
        assert_eq!(mesh.index_bytes(), repeated.index_bytes());
        let points = vertices(&mesh);
        assert_ne!(points.as_slice(), &[] as &[[f32; 2]]);
        assert!(mesh.index_count() <= 3 * 2 * 20 * 3);
        assert!(points.iter().flatten().all(|value| value.is_finite()));
        let mut winding = None;
        for bytes in mesh.index_bytes().as_chunks::<12>().0 {
            let [[ax, ay], [bx, by], [cx, cy]] = std::array::from_fn(|i| {
                points[u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()) as usize]
            });
            let area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
            assert!(area.abs() > 1e-6);
            assert_eq!(
                *winding.get_or_insert(area.is_sign_positive()),
                area.is_sign_positive()
            );
            assert!((bx - ax).hypot(by - ay) < 0.9);
            assert!((cx - ax).hypot(cy - ay) < 0.9);
        }
        let mut widest = 0.0_f32;
        let mut tip = 0.0_f32;
        for [x, y] in points {
            let angle = y.atan2(x);
            let width = 3.0 - x.hypot(y);
            if angle.abs() < 0.005 || (angle + 2.10).abs() < 0.005 {
                tip = tip.max(width);
            }
            widest = widest.max(width);
        }
        assert!(tip > 0.0 && widest > 0.54 && tip < widest * 0.3);
        assert!(vertex_colors(&mesh).any(|color| color[2] > 0.35 && color[3] > 0.85));
    }

    #[test]
    fn axe_cleave_rejects_degenerate_effects() {
        let mut eff = effect(SignaturePhase::Active, 0.55);
        assert_eq!(render(&eff, 1e-7).vertex_bytes(), &[] as &[u8]);
        eff.radius_m = 0.0;
        assert_eq!(render(&eff, 1.0).vertex_bytes(), &[] as &[u8]);
        eff.radius_m = f32::NAN;
        assert_eq!(render(&eff, 1.0).vertex_bytes(), &[] as &[u8]);
    }

    #[test]
    fn axe_dash_uses_only_bounded_snapshot_displacement() {
        let mut eff = effect(SignaturePhase::Active, 0.28);
        assert_eq!(render(&eff, 1.0).vertex_bytes(), &[] as &[u8]);
        eff.target_pos = [0.03, 0.0];
        assert_eq!(render(&eff, 1.0).vertex_bytes(), &[] as &[u8]);
        eff.target_pos = [4.0, 0.0];
        let mesh = render(&eff, 1.0);
        let points = vertices(&mesh);
        assert_ne!(points.as_slice(), &[] as &[[f32; 2]]);
        assert!(points.iter().all(|[x, _]| (2.649..=3.451).contains(x)));
        assert!(vertex_colors(&mesh).any(|color| color[3] > 0.8));
        let mut unrelated = eff.clone();
        unrelated.runner_id = "other-runner".into();
        assert_eq!(mesh.vertex_bytes(), render(&unrelated, 1.0).vertex_bytes());
        assert_eq!(mesh.index_bytes(), render(&eff, 1.0).index_bytes());
    }

    fn assert_finite_mesh_and_valid_indices(mesh: &MeshBuilder) -> Vec<[f32; 2]> {
        let points = vertices(mesh);
        assert!(
            points.iter().flatten().all(|value| value.is_finite()),
            "mesh emitted non-finite vertex coordinates"
        );
        assert!(
            vertex_colors(mesh).flatten().all(f32::is_finite),
            "mesh emitted non-finite vertex colors"
        );
        let vertex_count = points.len();
        assert_eq!(mesh.index_bytes().len() % 4, 0);
        for bytes in mesh.index_bytes().as_chunks::<4>().0 {
            let idx = u32::from_le_bytes(*bytes) as usize;
            assert!(
                idx < vertex_count,
                "index {idx} out of bounds for {vertex_count} vertices"
            );
        }
        points
    }

    #[test]
    fn axe_dash_rejects_malformed_body_radius_and_keeps_valid_clearance() {
        let mut eff = effect(SignaturePhase::Active, 0.28);
        eff.target_pos = [4.0, 0.0];

        // Malformed matching Boss radius must never emit non-finite geometry or fall back to a
        // small radius that could cross a Boss fighter's face.
        for bad_radius in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.5] {
            let mut boss = caster();
            boss.role = FighterRole::RaidBoss;
            boss.body_radius = bad_radius;
            let mesh = render_with_bodies(&eff, 1.45, std::slice::from_ref(&boss));
            assert!(
                mesh.vertex_bytes().is_empty(),
                "expected empty dash mesh for malformed body_radius={bad_radius:?}"
            );
            assert_eq!(
                mesh.index_count(),
                0,
                "expected zero dash indices for malformed body_radius={bad_radius:?}"
            );
        }

        // Direct guard inside `draw_axe_dash` also rejects non-finite or non-positive clearance.
        for bad_clearance in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.2] {
            let mut mesh = MeshBuilder::default();
            draw_axe_dash(
                &mut mesh,
                camera(),
                &eff,
                axe_material_tint(BADGE_ELIM_RED),
                1.0,
                bad_clearance,
            );
            assert!(
                mesh.vertex_bytes().is_empty(),
                "expected empty mesh for malformed rear_clearance={bad_clearance:?}"
            );
            assert_eq!(mesh.index_count(), 0);
        }

        // Valid Normal body uses `body_radius + 0.08` (0.63 m) rear clearance.
        let mut normal_body = caster();
        normal_body.role = FighterRole::Normal;
        normal_body.body_radius = 0.55;
        normal_body.position = [4.0, 0.0];
        let normal_mesh = render_with_bodies(&eff, 1.0, std::slice::from_ref(&normal_body));
        let normal_pts = assert_finite_mesh_and_valid_indices(&normal_mesh);
        assert_ne!(normal_pts.as_slice(), &[] as &[[f32; 2]]);
        let normal_max_x = normal_pts
            .iter()
            .map(|[x, _]| *x)
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            (3.369..=3.371).contains(&normal_max_x),
            "normal dash head x={normal_max_x} should respect 0.55 + 0.08 rear clearance"
        );
        assert!(normal_pts.iter().all(|[x, _]| (2.649..=3.371).contains(x)));

        // Valid larger Boss body uses `body_radius + 0.08` (0.98 m), strictly behind Normal.
        let mut boss_body = caster();
        boss_body.role = FighterRole::RaidBoss;
        boss_body.body_radius = 0.90;
        boss_body.position = [4.0, 0.0];
        let boss_mesh = render_with_bodies(&eff, 1.45, std::slice::from_ref(&boss_body));
        let boss_pts = assert_finite_mesh_and_valid_indices(&boss_mesh);
        assert_ne!(boss_pts.as_slice(), &[] as &[[f32; 2]]);
        let boss_max_x = boss_pts
            .iter()
            .map(|[x, _]| *x)
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            (3.019..=3.021).contains(&boss_max_x),
            "boss dash head x={boss_max_x} should respect 0.90 + 0.08 rear clearance"
        );
        assert!(boss_pts.iter().all(|[x, _]| (2.649..=3.021).contains(x)));
        assert!(boss_max_x < normal_max_x - 0.30);

        // Absent-body diagnostic fallback preserves the exact 0.55 m clearance.
        let absent_mesh = render(&eff, 1.0);
        let absent_pts = assert_finite_mesh_and_valid_indices(&absent_mesh);
        assert_ne!(absent_pts.as_slice(), &[] as &[[f32; 2]]);
        let absent_max_x = absent_pts
            .iter()
            .map(|[x, _]| *x)
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            (3.449..=3.451).contains(&absent_max_x),
            "absent-body fallback head x={absent_max_x} should preserve 0.55 m clearance"
        );
    }

    #[test]
    fn axe_role_scaling_applies_once_with_finite_geometry() {
        let axe_weapon = sim_core::starter_weapon_catalog()
            .into_iter()
            .find(|weapon| weapon.id == "executioner_axe")
            .unwrap();
        let eff = effect(SignaturePhase::Active, 0.55);

        for (raid_mode, role, body_radius, expected_scale) in [
            (false, FighterRole::Normal, 0.55_f32, 1.0_f32),
            (true, FighterRole::Raider, 0.45_f32, 0.75_f32),
            (true, FighterRole::RaidBoss, 0.90_f32, 1.45_f32),
        ] {
            let cfg = ContestantConfig {
                id: "axe".into(),
                spawn_node_id: "spawn_west".into(),
                weapon: axe_weapon.clone(),
                ultimate_override: None,
                team_id: None,
                role,
                overrides: None,
            };
            let mut body = caster();
            body.role = role;
            body.body_radius = body_radius;
            let snapshot = RenderSnapshot {
                tick: 30,
                elapsed_secs: 0.5,
                hit_stop_ticks: 0,
                bodies: vec![body],
                prefabs: Vec::new(),
                projectiles: Vec::new(),
                events: Vec::new(),
                script_warnings: Vec::new(),
                stats: sim_core::MatchStats::default(),
                ultimate_mode: sim_core::UltimateMode::Signature,
                signature_effects: vec![eff.clone()],
            };
            let mut contestant_map = BTreeMap::new();
            contestant_map.insert(cfg.id.as_str(), &cfg);
            let mut orb_palettes = BTreeMap::new();
            orb_palettes.insert(
                cfg.id.as_str(),
                orb_palette_for_weapon(&cfg.weapon.id, &cfg.weapon.color_hex),
            );

            let mut mesh = MeshBuilder::default();
            draw_signature_effects(
                &mut mesh,
                camera(),
                &contestant_map,
                &orb_palettes,
                (&snapshot, &FxState::default()),
                raid_mode,
                None,
            );
            let points = assert_finite_mesh_and_valid_indices(&mesh);
            assert_ne!(points.as_slice(), &[] as &[[f32; 2]]);

            // Peak cleave width must equal `AXE_CLEAVE_WIDTH * expected_scale` (applied once).
            let widest = points
                .iter()
                .map(|[x, y]| eff.radius_m - x.hypot(*y))
                .fold(0.0_f32, f32::max);
            let expected_peak = AXE_CLEAVE_WIDTH * expected_scale;
            assert!(
                (widest - expected_peak).abs() < 0.02,
                "role={role:?} raid_mode={raid_mode}: widest={widest}, expected={expected_peak}"
            );
        }
    }

    #[test]
    fn axe_shock_is_one_authored_state() {
        let shock = 0.35 + 0.65 * (15.0 / 20.0);
        let mut eff = effect(SignaturePhase::Active, shock);
        eff.step_index = 1;
        for progress in [shock, shock + 0.65 / 20.0, 0.35 + 0.65 * 14.0 / 20.0] {
            eff.progress = progress;
            eff.empowered = false;
            let boss = render(&eff, 1.45);
            eff.empowered = true;
            let empowered = render(&eff, 1.45);
            if (progress - 0.8375).abs() < 1e-6 {
                assert!(empowered.index_count() > boss.index_count());
                assert_eq!(empowered.vertex_bytes(), render(&eff, 1.45).vertex_bytes());
                assert!(
                    vertices(&empowered)
                        .iter()
                        .zip(vertex_colors(&empowered))
                        .any(|([x, y], color)| x.hypot(*y) > 4.5 && color[3] > 0.75)
                );
            } else {
                assert_eq!(empowered.vertex_bytes(), boss.vertex_bytes());
            }
        }
        eff.phase = SignaturePhase::Detonate;
        eff.progress = 0.0;
        let mut body = caster();
        let recovery = render_with_bodies(&eff, 1.45, std::slice::from_ref(&body));
        eff.empowered = false;
        eff.radius_m = 3.0;
        assert_eq!(
            recovery.vertex_bytes(),
            render_with_bodies(&eff, 1.45, std::slice::from_ref(&body)).vertex_bytes()
        );
        assert_ne!(recovery.vertex_bytes(), &[] as &[u8]);
        body.weapon_angle = 1.2;
        assert_ne!(
            recovery.vertex_bytes(),
            render_with_bodies(&eff, 1.45, std::slice::from_ref(&body)).vertex_bytes()
        );
        for duration in [52, 104] {
            body.ultimate_duration_ticks = duration;
            #[allow(clippy::cast_precision_loss)]
            let recovery_steps = (duration - 41) as f32;
            eff.progress = 7.0 / recovery_steps;
            assert_eq!(
                render_with_bodies(&eff, 1.45, std::slice::from_ref(&body)).vertex_bytes(),
                &[] as &[u8]
            );
        }
    }

    fn caster() -> BodySnapshot {
        BodySnapshot {
            id: "axe".into(),
            position: [0.0; 2],
            velocity: [0.0; 2],
            rotation_rad: 0.0,
            weapon_angle: 0.0,
            angular_velocity: 0.0,
            weapon_scale: 1.0,
            current_damage: 10.0,
            stacks: 0,
            damage_dealt: 0.0,
            parry_count: 0,
            hp: 100.0,
            max_hp: 100.0,
            eliminated: false,
            ultimate_enabled: true,
            ultimate_gauge: 0.0,
            ultimate_active_ticks: 11,
            ultimate_duration_ticks: 52,
            ultimate_activations: 1,
            team_id: None,
            role: FighterRole::RaidBoss,
            body_radius: 0.55,
            enraged: false,
        }
    }
}

#[allow(clippy::too_many_lines)]
fn draw_fx_layer(mesh: &mut MeshBuilder, cam: Camera2D, fx: &FxState, raid_mode: bool) {
    // Expanding shock rings (gold, contestant-accent, or terracotta).
    for ring in &fx.rings {
        let alpha = (f32::from(ring.ttl) / f32::from(ring.max_ttl.max(1))).clamp(0.0, 1.0);
        let color = if let Some(accent) = ring.accent_color {
            with_alpha(accent, alpha * 0.85)
        } else if ring.is_gold {
            with_alpha(ARENA_IMPACT_SPARK, alpha * 0.85)
        } else {
            with_alpha(TERTIARY, alpha * 0.85)
        };
        mesh.push_world_ring(
            cam,
            ring.pos,
            (ring.radius - ring.thickness.max(0.03)).max(0.04),
            ring.radius,
            32,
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
            ParticleKind::DirectionalSpark => {
                let speed = p.vel[0].hypot(p.vel[1]);
                let angle = p.vel[1].atan2(p.vel[0]);
                let half_len = (speed * 0.030 * (0.45 + 0.55 * alpha)).clamp(0.10, 0.56);
                let half_t = (p.radius * (0.35 + 0.65 * alpha)).clamp(0.02, 0.09);
                mesh.push_world_oriented_rect(
                    cam,
                    p.pos,
                    half_len + 0.032,
                    half_t + 0.032,
                    angle,
                    with_alpha(ARENA_INK_OUTLINE, alpha * 0.92),
                );
                let spark_col = p.color.unwrap_or(IMPACT_FLASH_IVORY);
                mesh.push_world_oriented_rect(
                    cam,
                    p.pos,
                    half_len,
                    half_t,
                    angle,
                    with_alpha(spark_col, alpha),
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

    // Floating manga callouts (`-18`, `KO!`), clamped cleanly inside the arena band
    // so they never overlap HUD cards or enter the 9:16 bottom safe zone (`y >= 1498`).
    for callout in &fx.callouts {
        let raw_px = cam.world_to_screen_px(callout.pos);
        let (min_x, max_x, min_y, max_y) = match (cam.aspect, raid_mode) {
            (crate::AspectRatio::Vertical9x16, true) => {
                (110.0, cam.width_px - 110.0, 460.0, 1246.0)
            }
            (crate::AspectRatio::Vertical9x16, false) => {
                (120.0, cam.width_px - 120.0, 488.0, 1320.0)
            }
            (crate::AspectRatio::Widescreen16x9, true) => {
                (140.0, cam.width_px - 140.0, 168.0, 900.0)
            }
            (crate::AspectRatio::Widescreen16x9, false) => {
                (140.0, cam.width_px - 140.0, 122.0, cam.height_px - 96.0)
            }
        };
        let cx = raw_px[0].clamp(min_x, max_x);
        let cy = raw_px[1].clamp(min_y, max_y);

        let (size, color) = match callout.kind {
            CalloutKind::Damage => (
                (cam.width_px.min(cam.height_px) * 0.0048).clamp(3.8, 6.5),
                ON_SURFACE,
            ),
            CalloutKind::Heal => (
                (cam.width_px.min(cam.height_px) * 0.0048).clamp(3.8, 6.5),
                HEAL_POPUP_GREEN,
            ),
            CalloutKind::MiniKo => (
                (cam.width_px.min(cam.height_px) * 0.0058).clamp(4.6, 7.6),
                GOLD_ACCENT,
            ),
            CalloutKind::Enrage => (
                (cam.width_px.min(cam.height_px) * 0.0062).clamp(4.8, 8.0),
                BADGE_ELIM_RED,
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

/// Resolves one body's static spawn-pit `x` coordinate from the snapshot prefab poses.
fn hud_spawn_x(
    snapshot: &RenderSnapshot,
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    body: &BodySnapshot,
) -> f32 {
    contestant_map
        .get(body.id.as_str())
        .and_then(|cfg| snapshot.prefabs.iter().find(|p| p.id == cfg.spawn_node_id))
        .map_or(0.0, |p| p.position[0])
}

/// Returns the HUD card bodies ordered by arena spawn `x` (west/left first), with a
/// `runner_id` tie-break so the layout stays 100% deterministic.
fn ordered_hud_bodies<'a>(
    snapshot: &'a RenderSnapshot,
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
) -> Vec<&'a BodySnapshot> {
    let mut ordered: Vec<&BodySnapshot> = snapshot.bodies.iter().collect();
    ordered.sort_by(|a, b| {
        hud_spawn_x(snapshot, contestant_map, a)
            .total_cmp(&hud_spawn_x(snapshot, contestant_map, b))
            .then_with(|| a.id.cmp(&b.id))
    });
    ordered
}

/// Returns HUD contestant IDs ordered by arena spawn `x` (left → right), tie-breaking by
/// `runner_id`.
///
/// Cards, the `LEFT VS RIGHT` title, and Ultimate banners share this order, so the fighter
/// spawning on the west side always owns the left card (icon on the left, facing `/`) even
/// when its `runner_id` sorts later alphabetically.
#[must_use]
pub fn hud_contestant_order(
    snapshot: &RenderSnapshot,
    contestants: &[ContestantConfig],
) -> Vec<String> {
    let contestant_map: BTreeMap<&str, &ContestantConfig> =
        contestants.iter().map(|c| (c.id.as_str(), c)).collect();
    ordered_hud_bodies(snapshot, &contestant_map)
        .into_iter()
        .map(|body| body.id.clone())
        .collect()
}

/// Styling specification for a warm aged-parchment HUD card or plaque.
#[derive(Debug, Clone, Copy)]
struct ParchmentFrameSpec {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    outer_ink: f32,
    gold_rim_w: f32,
    trim: f32,
    outer_side_trim: f32,
    outer_side_right: bool,
    inner_ink: f32,
    rule_inset: f32,
    rivet_arm: f32,
    rivet_thick: f32,
    rivet_overhang: f32,
    shadow_offset: [f32; 2],
    trim_color: LinearColor,
    gold_rim_color: LinearColor,
    alpha: f32,
}

/// Draws a `Kurok2D` warm aged-parchment card/plaque with solid shadow, dark ink rim, beveled trim,
/// vertical parchment gradient, recessed inner rule, and 4 stepped bronze corner rivet brackets.
#[allow(clippy::too_many_lines)]
fn draw_parchment_card_frame(mesh: &mut MeshBuilder, cam: Camera2D, spec: ParchmentFrameSpec) {
    let a = spec.alpha.clamp(0.0, 1.0);
    if a <= 0.001 || spec.w <= 0.0 || spec.h <= 0.0 {
        return;
    }
    let ink = with_alpha(ARENA_INK_OUTLINE, a);
    let pad_out = spec.outer_ink + spec.gold_rim_w;

    if spec.shadow_offset[0].abs() > 0.0 || spec.shadow_offset[1].abs() > 0.0 {
        mesh.push_screen_rect(
            cam,
            spec.x + spec.shadow_offset[0],
            spec.y + spec.shadow_offset[1],
            spec.w,
            spec.h,
            with_alpha(PARCHMENT_SHADOW, 0.78 * a),
        );
    }

    mesh.push_screen_rect(
        cam,
        spec.x - pad_out,
        spec.y - pad_out,
        spec.w + pad_out * 2.0,
        spec.h + pad_out * 2.0,
        ink,
    );
    if spec.gold_rim_w > 0.0 {
        mesh.push_screen_rect(
            cam,
            spec.x - spec.gold_rim_w,
            spec.y - spec.gold_rim_w,
            spec.w + spec.gold_rim_w * 2.0,
            spec.h + spec.gold_rim_w * 2.0,
            with_alpha(spec.gold_rim_color, a),
        );
    }

    // Beveled team-accent or bronze frame wrapping all four edges.
    mesh.push_screen_rect(
        cam,
        spec.x - 1.0,
        spec.y - 1.0,
        spec.w + 2.0,
        spec.h + 2.0,
        with_alpha(spec.trim_color, a),
    );
    mesh.push_screen_rect(
        cam,
        spec.x - 1.0,
        spec.y - 1.0,
        spec.w + 2.0,
        1.5,
        with_alpha(TEXT_CREAM_LIGHT, 0.18 * a),
    );
    mesh.push_screen_rect(
        cam,
        spec.x - 1.0,
        spec.y + spec.h - 0.5,
        spec.w + 2.0,
        1.5,
        with_alpha(ARENA_INK_OUTLINE, 0.24 * a),
    );

    // Inner dark ink lip & warm aged parchment gradient surface.
    let left_t = if spec.outer_side_right {
        spec.trim
    } else {
        spec.outer_side_trim
    };
    let right_t = if spec.outer_side_right {
        spec.outer_side_trim
    } else {
        spec.trim
    };
    let ix = spec.x + left_t;
    let iy = spec.y + spec.trim;
    let iw = (spec.w - left_t - right_t).max(4.0);
    let ih = (spec.h - spec.trim * 2.0).max(4.0);
    mesh.push_screen_rect(cam, ix, iy, iw, ih, ink);

    let px = ix + spec.inner_ink;
    let py = iy + spec.inner_ink;
    let pw = (iw - spec.inner_ink * 2.0).max(2.0);
    let ph = (ih - spec.inner_ink * 2.0).max(2.0);
    mesh.push_screen_rect_vgrad(
        cam,
        px,
        py,
        pw,
        ph,
        with_alpha(HUD_PARCHMENT_LIGHT, a),
        with_alpha(HUD_PARCHMENT_SHADE, a),
    );
    // Subtle top sunlit edge & lower inner aging vignette.
    mesh.push_screen_rect(cam, px, py, pw, 2.0, with_alpha(TEXT_CREAM_LIGHT, 0.26 * a));
    let vig_h = 5.0_f32.min(ph * 0.25);
    mesh.push_screen_rect_vgrad(
        cam,
        px,
        py + ph - vig_h,
        pw,
        vig_h,
        with_alpha(HUD_BRONZE_DARK, 0.0),
        with_alpha(HUD_BRONZE_DARK, 0.16 * a),
    );

    // Recessed inner hairline border.
    if spec.rule_inset > 0.0 && pw > spec.rule_inset * 2.0 + 8.0 && ph > spec.rule_inset * 2.0 + 8.0
    {
        let rx = px + spec.rule_inset;
        let ry = py + spec.rule_inset;
        let rw = pw - spec.rule_inset * 2.0;
        let rh = ph - spec.rule_inset * 2.0;
        let rt = 1.5_f32;
        let rule = with_alpha(HUD_PARCHMENT_INNER_RULE, 0.88 * a);
        mesh.push_screen_rect(cam, rx, ry, rw, rt, rule);
        mesh.push_screen_rect(cam, rx, ry + rh - rt, rw, rt, rule);
        mesh.push_screen_rect(cam, rx, ry, rt, rh, rule);
        mesh.push_screen_rect(cam, rx + rw - rt, ry, rt, rh, rule);
    }

    if spec.rivet_arm > 0.0 && spec.rivet_thick > 0.0 {
        draw_bronze_corner_rivets(mesh, cam, spec, pad_out);
    }
}

/// Draws four stepped L-shaped forged bronze corner brackets with square rivet studs.
fn draw_bronze_corner_rivets(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    spec: ParchmentFrameSpec,
    pad_out: f32,
) {
    let a = spec.alpha.clamp(0.0, 1.0);
    let ink = with_alpha(ARENA_INK_OUTLINE, a);
    let dark = with_alpha(HUD_BRONZE_DARK, a);
    let mid = with_alpha(HUD_BRONZE_MID, a);
    let light = with_alpha(HUD_BRONZE_LIGHT, a);
    let ink_pad = 1.5_f32;
    let expand = pad_out + spec.rivet_overhang - ink_pad;
    let left = spec.x - expand;
    let top = spec.y - expand;
    let right = spec.x + spec.w + expand;
    let bottom = spec.y + spec.h + expand;
    let arm = spec.rivet_arm;
    let thick = spec.rivet_thick;
    let blk = thick + 4.0;
    let stud = (blk * 0.42).max(4.0);

    let corners = [
        (left, top, false, false),
        (right, top, true, false),
        (left, bottom, false, true),
        (right, bottom, true, true),
    ];
    for (cx, cy, flip_x, flip_y) in corners {
        let hx = if flip_x { cx - arm } else { cx };
        let hy = if flip_y { cy - thick } else { cy };
        let vx = if flip_x { cx - thick } else { cx };
        let vy = if flip_y { cy - arm } else { cy };
        let bx = if flip_x { cx - blk } else { cx };
        let by = if flip_y { cy - blk } else { cy };

        // Outer dark ink silhouette.
        mesh.push_screen_rect(
            cam,
            hx - ink_pad,
            hy - ink_pad,
            arm + ink_pad * 2.0,
            thick + ink_pad * 2.0,
            ink,
        );
        mesh.push_screen_rect(
            cam,
            vx - ink_pad,
            vy - ink_pad,
            thick + ink_pad * 2.0,
            arm + ink_pad * 2.0,
            ink,
        );
        mesh.push_screen_rect(
            cam,
            bx - ink_pad,
            by - ink_pad,
            blk + ink_pad * 2.0,
            blk + ink_pad * 2.0,
            ink,
        );

        // Dark bronze base & hammered mid bronze fill.
        mesh.push_screen_rect(cam, hx, hy, arm, thick, dark);
        mesh.push_screen_rect(cam, vx, vy, thick, arm, dark);
        mesh.push_screen_rect(cam, bx, by, blk, blk, dark);

        let ins = 1.0_f32;
        mesh.push_screen_rect(
            cam,
            hx + ins,
            hy + ins,
            arm - ins * 2.0,
            thick - ins * 2.0,
            mid,
        );
        mesh.push_screen_rect(
            cam,
            vx + ins,
            vy + ins,
            thick - ins * 2.0,
            arm - ins * 2.0,
            mid,
        );
        mesh.push_screen_rect(
            cam,
            bx + ins,
            by + ins,
            blk - ins * 2.0,
            blk - ins * 2.0,
            mid,
        );

        // Sunlit top/left bevel highlight.
        mesh.push_screen_rect(cam, hx + ins, hy + ins, arm - ins * 2.0, 1.5, light);
        mesh.push_screen_rect(cam, vx + ins, vy + ins, 1.5, arm - ins * 2.0, light);

        // Center forged rivet stud matching ChamferedSquare corner pillar caps.
        let sx = bx + (blk - stud) * 0.5;
        let sy = by + (blk - stud) * 0.5;
        mesh.push_screen_rect(cam, sx, sy, stud, stud, ink);
        if stud > 2.5 {
            mesh.push_screen_rect(cam, sx + 1.0, sy + 1.0, stud - 2.0, stud - 2.0, light);
        }
    }
}

/// Parameters for a recessed dark-stone HUD gauge bar (`HP` or `ULT`) with tactile highlights.
#[derive(Debug, Clone, Copy)]
struct GaugeBarStyle {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    ratio: f32,
    fill_color: LinearColor,
    highlight_color: LinearColor,
    active_ring: Option<LinearColor>,
    leading_sheen: Option<LinearColor>,
}

fn draw_colosseum_gauge_bar(mesh: &mut MeshBuilder, cam: Camera2D, style: GaugeBarStyle) {
    if style.w <= 0.0 || style.h <= 0.0 {
        return;
    }
    if let Some(ring) = style.active_ring {
        mesh.push_screen_rect(
            cam,
            style.x - 3.5,
            style.y - 3.5,
            style.w + 7.0,
            style.h + 7.0,
            ring,
        );
    }
    mesh.push_screen_rect(
        cam,
        style.x - 2.0,
        style.y - 2.0,
        style.w + 4.0,
        style.h + 4.0,
        ARENA_INK_OUTLINE,
    );
    mesh.push_screen_rect(cam, style.x, style.y, style.w, style.h, HUD_TRACK_STONE);
    let track_shadow_h = (style.h * 0.24).clamp(2.0, 4.0);
    mesh.push_screen_rect(
        cam,
        style.x,
        style.y,
        style.w,
        track_shadow_h,
        HUD_TRACK_STONE_SHADE,
    );

    let ratio = style.ratio.clamp(0.0, 1.0);
    let fill_w = style.w * ratio;
    if fill_w <= 0.5 {
        return;
    }
    mesh.push_screen_rect(cam, style.x, style.y, fill_w, style.h, style.fill_color);
    let hi_h = (style.h * 0.25).clamp(2.0, 4.5);
    mesh.push_screen_rect(cam, style.x, style.y, fill_w, hi_h, style.highlight_color);
    let shade_h = (style.h * 0.18).clamp(1.5, 3.0);
    mesh.push_screen_rect(
        cam,
        style.x,
        style.y + style.h - shade_h,
        fill_w,
        shade_h,
        with_alpha(ARENA_INK_OUTLINE, 0.24),
    );
    if let Some(sheen) = style.leading_sheen
        && ratio > 0.02
        && ratio < 0.995
        && fill_w > 8.0
    {
        let sheen_w = (style.w * 0.08).clamp(8.0, 22.0).min(fill_w);
        mesh.push_screen_rect_hgrad(
            cam,
            style.x + fill_w - sheen_w,
            style.y,
            sheen_w,
            style.h,
            with_alpha(sheen, 0.0),
            with_alpha(sheen, 0.72),
        );
        mesh.push_screen_rect(
            cam,
            style.x + fill_w - 2.0,
            style.y,
            2.0,
            style.h,
            with_alpha(sheen, 0.92),
        );
    }
    if ratio < 0.995 {
        mesh.push_screen_rect(
            cam,
            style.x + fill_w,
            style.y,
            1.5,
            style.h,
            with_alpha(ARENA_INK_OUTLINE, 0.55),
        );
    }
}

fn colosseum_hp_bar_colors(eliminated: bool, hp_ratio: f32) -> (LinearColor, LinearColor) {
    if eliminated {
        (BADGE_ELIM_RED, HUD_HP_RED_HIGHLIGHT)
    } else if hp_ratio > 0.60 {
        (BADGE_WIN_GREEN, HUD_HP_HIGHLIGHT)
    } else if hp_ratio >= 0.30 {
        (GOLD_ACCENT, HUD_HP_AMBER_HIGHLIGHT)
    } else {
        (BADGE_ELIM_RED, HUD_HP_RED_HIGHLIGHT)
    }
}

/// Draws centered `TIME | PARRY | HITS` metrics separated by crisp vertical bronze divider bars.
#[allow(clippy::too_many_arguments)]
fn draw_stats_metrics_row(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    snapshot: &RenderSnapshot,
    center_x: f32,
    center_y: f32,
    max_w: f32,
    max_text_px: f32,
    div_h: f32,
    text_color: LinearColor,
) {
    let time_str = format!("TIME {:.1}S", snapshot.elapsed_secs);
    let parry_str = format!("PARRY {}", snapshot.stats.total_parries);
    let hits_str = format!("HITS {}", snapshot.stats.total_impacts);

    let unit_text_w = MeshBuilder::screen_text_width(&time_str, 1.0)
        + MeshBuilder::screen_text_width(&parry_str, 1.0)
        + MeshBuilder::screen_text_width(&hits_str, 1.0);
    let div_w = 2.5_f32;
    let gap_factor = 3.8_f32;
    let raw_w = unit_text_w * max_text_px + 2.0 * (max_text_px * gap_factor * 2.0 + div_w);
    let scale = if raw_w > max_w && raw_w > 0.0 {
        max_w / raw_w
    } else {
        1.0
    };
    let text_px = (max_text_px * scale).max(1.2);
    let div_gap = text_px * gap_factor;
    let w_time = MeshBuilder::screen_text_width(&time_str, text_px);
    let w_parry = MeshBuilder::screen_text_width(&parry_str, text_px);
    let w_hits = MeshBuilder::screen_text_width(&hits_str, text_px);
    let total_w = w_time + w_parry + w_hits + 2.0 * (div_gap * 2.0 + div_w);

    let mut cur_x = center_x - total_w * 0.5;
    let text_y = center_y - text_px * 3.5;
    let div_y = center_y - div_h * 0.5;
    mesh.push_screen_text(cam, &time_str, cur_x, text_y, text_px, text_color, None);
    cur_x += w_time + div_gap;
    mesh.push_screen_rect(cam, cur_x, div_y, div_w, div_h, HUD_DIVIDER);
    cur_x += div_w + div_gap;
    mesh.push_screen_text(cam, &parry_str, cur_x, text_y, text_px, text_color, None);
    cur_x += w_parry + div_gap;
    mesh.push_screen_rect(cam, cur_x, div_y, div_w, div_h, HUD_DIVIDER);
    cur_x += div_w + div_gap;
    mesh.push_screen_text(cam, &hits_str, cur_x, text_y, text_px, text_color, None);
}

#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::too_many_arguments
)]
fn draw_hud(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    snapshot: &RenderSnapshot,
    fx: &FxState,
    theme: RenderTheme,
    match_banner: Option<&str>,
    hook_callout: Option<HookCalloutOverlay<'_>>,
) {
    if is_raid_layout_map(contestant_map, snapshot) {
        match cam.aspect {
            crate::AspectRatio::Vertical9x16 => {
                draw_hud_raid_9x16(
                    mesh,
                    cam,
                    contestant_map,
                    snapshot,
                    fx,
                    theme,
                    match_banner,
                    hook_callout,
                );
            }
            crate::AspectRatio::Widescreen16x9 => {
                draw_hud_raid_16x9(
                    mesh,
                    cam,
                    contestant_map,
                    snapshot,
                    fx,
                    theme,
                    match_banner,
                    hook_callout,
                );
            }
        }
        return;
    }
    match cam.aspect {
        crate::AspectRatio::Vertical9x16 => {
            draw_hud_shorts_9x16(
                mesh,
                cam,
                contestant_map,
                snapshot,
                fx,
                theme,
                match_banner,
                hook_callout,
            );
        }
        crate::AspectRatio::Widescreen16x9 => {
            draw_hud_widescreen_16x9(
                mesh,
                cam,
                contestant_map,
                snapshot,
                fx,
                theme,
                match_banner,
                hook_callout,
            );
        }
    }
}

/// Splits snapshot bodies deterministically into `(boss_body, ordered_raiders)` for Raid HUD rendering.
fn split_raid_bodies<'a>(
    snapshot: &'a RenderSnapshot,
    contestant_map: &BTreeMap<&'a str, &ContestantConfig>,
) -> Option<(&'a BodySnapshot, Vec<&'a BodySnapshot>)> {
    let ordered = ordered_hud_bodies(snapshot, contestant_map);
    let boss = ordered
        .iter()
        .copied()
        .find(|b| b.role == FighterRole::RaidBoss || b.team_id == Some(BOSS_TEAM_ID))
        .or_else(|| ordered.first().copied())?;
    let raiders: Vec<&'a BodySnapshot> = ordered.into_iter().filter(|b| b.id != boss.id).collect();
    Some((boss, raiders))
}

/// Builds individual uppercase HUD labels for `raiders`, adding `#1`/`#2` suffixes whenever a
/// `weapon.id` appears more than once in the same wave.
fn compute_hud_raider_labels(
    raiders: &[&BodySnapshot],
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
) -> Vec<String> {
    let weapon_ids: Vec<String> = raiders
        .iter()
        .map(|r| {
            contestant_map
                .get(r.id.as_str())
                .map_or_else(|| r.id.clone(), |c| c.weapon.id.clone())
        })
        .collect();
    let display_names: Vec<String> = raiders
        .iter()
        .map(|r| {
            contestant_map
                .get(r.id.as_str())
                .map_or_else(|| r.id.clone(), |c| c.weapon.display_name.clone())
        })
        .collect();
    crate::raid_scenes::format_raider_individual_labels(&weapon_ids, &display_names)
}

/// Small upright screen-space crown emblem placed above the Raid Boss HUD weapon badge.
fn draw_mini_screen_crown(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    cx: f32,
    top_y: f32,
    w: f32,
    h: f32,
    enraged: bool,
) {
    let hw = w * 0.5;
    let base_y = top_y + h;
    let band_y = base_y - h * 0.34;
    let spikes = [
        [
            [cx - hw, band_y],
            [cx - hw * 0.88, top_y + h * 0.16],
            [cx - hw * 0.28, band_y - h * 0.24],
            [cx - hw * 0.28, band_y],
        ],
        [
            [cx - hw * 0.34, band_y],
            [cx, top_y],
            [cx + hw * 0.34, band_y],
            [cx, band_y],
        ],
        [
            [cx + hw * 0.28, band_y],
            [cx + hw * 0.28, band_y - h * 0.24],
            [cx + hw * 0.88, top_y + h * 0.16],
            [cx + hw, band_y],
        ],
    ];
    for spike in spikes {
        let out = [
            [spike[0][0] - 1.5, spike[0][1] + 1.5],
            [spike[1][0], spike[1][1] - 2.0],
            [spike[2][0] + 1.5, spike[2][1] + 1.5],
            [spike[3][0], spike[3][1] + 1.5],
        ];
        mesh.push_screen_quad(cam, out, ARENA_INK_OUTLINE);
        mesh.push_screen_quad(cam, spike, GOLD_ACCENT);
    }
    mesh.push_screen_rect(
        cam,
        cx - hw - 1.5,
        band_y - 1.0,
        w + 3.0,
        base_y - band_y + 2.5,
        ARENA_INK_OUTLINE,
    );
    mesh.push_screen_rect(
        cam,
        cx - hw,
        band_y,
        w,
        base_y - band_y,
        if enraged {
            BADGE_ELIM_RED
        } else {
            ARENA_IMPACT_SPARK
        },
    );
}

/// Draws a single compact Raider Squad mini-card strictly contained inside `[x, x + w] x [y, y + h]`.
///
/// Supports three adaptive densities:
/// - Standard 9:16 vertical card (`compact_vertical && h >= 130.0`, for `1..=4` Raiders)
/// - Compact 2-row 9:16 card (`compact_vertical && h < 130.0`, for `5..=8` Raiders inside safe-zone)
/// - Standard or compact 16:9 horizontal card (`!compact_vertical`, 1 row for `1..=6`, 2 rows for `7..=8`)
///
/// When `body.eliminated` is `true`, automatically dims the card and stamps a bold dark-red `KO` seal.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss
)]
fn draw_raid_raider_mini_card(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    body: &BodySnapshot,
    cfg: Option<&ContestantConfig>,
    display_label: &str,
    accent: LinearColor,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    is_colosseum: bool,
    compact_vertical: bool,
) {
    // Keep outer ink, trim, and shadow strictly inside the caller's `[x..x+w, y..y+h]` bounds
    // so 9:16 cards never bleed past `x = 900` or `y = 1476`.
    let pad = if h < 110.0 { 3.5_f32 } else { 4.0_f32 };
    let ix = x + pad;
    let iy = y + pad;
    let iw = (w - pad * 2.0 - 2.0).max(40.0);
    let ih = (h - pad * 2.0 - 2.0).max(36.0);
    let rivet_arm = if h < 110.0 { 6.0_f32 } else { 9.0_f32 };
    let shadow_off = if h < 110.0 { [2.0, 2.0] } else { [2.5, 2.5] };

    if is_colosseum {
        draw_parchment_card_frame(
            mesh,
            cam,
            ParchmentFrameSpec {
                x: ix,
                y: iy,
                w: iw,
                h: ih,
                outer_ink: 1.5,
                gold_rim_w: 0.0,
                trim: 2.0,
                outer_side_trim: 4.5,
                outer_side_right: false,
                inner_ink: 1.0,
                rule_inset: 0.0,
                rivet_arm,
                rivet_thick: 3.0,
                rivet_overhang: 0.0,
                shadow_offset: shadow_off,
                trim_color: if body.eliminated {
                    BADGE_ELIM_RED
                } else {
                    accent
                },
                gold_rim_color: GOLD_ACCENT,
                alpha: 1.0,
            },
        );
    } else {
        mesh.push_screen_rect(cam, ix - 1.5, iy - 1.5, iw + 3.0, ih + 3.0, BORDER_SUBTLE);
        mesh.push_screen_rect(cam, ix, iy, iw, ih, SURFACE_ELEVATED);
        mesh.push_screen_rect(
            cam,
            ix,
            iy,
            5.0,
            ih,
            if body.eliminated { ERROR } else { accent },
        );
    }

    // Crisp top squad faction accent header stripe inside card bounds so uniform Raider faction
    // colors read immediately alongside each Raider's distinct weapon badge.
    let header_col = if body.eliminated {
        if is_colosseum { BADGE_ELIM_RED } else { ERROR }
    } else {
        accent
    };
    mesh.push_screen_rect(
        cam,
        ix + 4.5,
        iy + 2.0,
        (iw - 6.5).max(8.0),
        3.5,
        header_col,
    );

    let label = display_label;
    let archetype = cfg.map_or(WeaponArchetype::ChargeParry, |c| c.weapon.archetype);
    let is_ult_ready_or_active = !body.eliminated
        && body.ultimate_enabled
        && (body.ultimate_active_ticks > 0 || body.ultimate_gauge >= 99.5);
    let text_col = if is_colosseum {
        TEXT_DARK_CHARCOAL
    } else {
        ON_SURFACE
    };
    let hp_ratio = if body.eliminated || body.max_hp <= 0.0 {
        0.0
    } else {
        (body.hp / body.max_hp).clamp(0.0, 1.0)
    };
    let (cur_hp, max_hp) = format_hud_hp_pair(body.hp, body.max_hp, body.eliminated);
    let hp_str = format!("{cur_hp:.0}/{max_hp:.0}");

    if compact_vertical && h < 130.0 {
        // 9:16 2-row compact mini-card (`200..280 px` wide x `97 px` tall, strictly inside safe-zone).
        let badge_s = if iw < 220.0 { 28.0_f32 } else { 32.0_f32 };
        let bx = ix + 9.0;
        let by = iy + 9.0;
        draw_weapon_icon_badge_framed(
            mesh,
            cam,
            bx,
            by,
            badge_s,
            archetype,
            accent,
            is_ult_ready_or_active,
            false,
            is_colosseum,
        );
        let nx = bx + badge_s + 8.0;
        let nw = (ix + iw - 8.0 - nx).max(30.0);
        let name_px = MeshBuilder::fit_screen_text_size(label, nw, 1.75).clamp(1.05, 1.75);
        mesh.push_screen_text(cam, label, nx, by + 2.0, name_px, text_col, None);
        let dmg_str = format!("DMG {:.0}", body.current_damage.round().max(0.0));
        let dmg_px = MeshBuilder::fit_screen_text_size(&dmg_str, nw, 1.35).clamp(1.0, 1.35);
        mesh.push_screen_text(
            cam,
            &dmg_str,
            nx,
            by + badge_s - dmg_px * 7.0,
            dmg_px,
            if is_colosseum {
                BRONZE_BORDER
            } else {
                ON_SURFACE_MUTED
            },
            None,
        );

        let bar_x = ix + 9.0;
        let bar_w = (iw - 18.0).max(30.0);
        let hp_y = by + badge_s + 7.0;
        let hp_h = 17.0_f32;
        if is_colosseum {
            let (fill_color, hi_color) = colosseum_hp_bar_colors(body.eliminated, hp_ratio);
            draw_colosseum_gauge_bar(
                mesh,
                cam,
                GaugeBarStyle {
                    x: bar_x,
                    y: hp_y,
                    w: bar_w,
                    h: hp_h,
                    ratio: hp_ratio,
                    fill_color,
                    highlight_color: hi_color,
                    active_ring: None,
                    leading_sheen: None,
                },
            );
        } else {
            mesh.push_screen_rect(cam, bar_x, hp_y, bar_w, hp_h, NEUTRAL);
            let fill_col = if hp_ratio > 0.60 {
                SUCCESS
            } else if hp_ratio >= 0.30 {
                PRIMARY
            } else {
                ERROR
            };
            mesh.push_screen_rect(cam, bar_x, hp_y, bar_w * hp_ratio, hp_h, fill_col);
        }
        let hp_px = MeshBuilder::fit_screen_text_size(&hp_str, bar_w - 6.0, 1.4).clamp(1.0, 1.4);
        mesh.push_screen_text_centered(
            cam,
            &hp_str,
            bar_x + bar_w * 0.5,
            hp_y + (hp_h - hp_px * 7.0) * 0.5,
            hp_px,
            TEXT_CREAM_LIGHT,
            Some(ARENA_INK_OUTLINE),
        );

        if body.ultimate_enabled {
            let ult_y = hp_y + hp_h + 6.0;
            let ult_h = (iy + ih - 5.0 - ult_y).clamp(7.0, 11.0);
            let ult_ratio = if body.ultimate_active_ticks > 0 {
                if body.ultimate_duration_ticks > 0 {
                    (body.ultimate_active_ticks as f32 / body.ultimate_duration_ticks as f32)
                        .clamp(0.0, 1.0)
                } else {
                    1.0
                }
            } else {
                (body.ultimate_gauge / 100.0).clamp(0.0, 1.0)
            };
            if is_colosseum {
                draw_colosseum_gauge_bar(
                    mesh,
                    cam,
                    GaugeBarStyle {
                        x: bar_x,
                        y: ult_y,
                        w: bar_w,
                        h: ult_h,
                        ratio: ult_ratio,
                        fill_color: if is_ult_ready_or_active {
                            ARENA_IMPACT_SPARK
                        } else {
                            HUD_ULT_FILL_BASE
                        },
                        highlight_color: HUD_ULT_HIGHLIGHT,
                        active_ring: (body.ultimate_active_ticks > 0).then_some(accent),
                        leading_sheen: Some(HUD_ULT_TIP_GLOW),
                    },
                );
            } else {
                mesh.push_screen_rect(cam, bar_x, ult_y, bar_w, ult_h, NEUTRAL);
                mesh.push_screen_rect(cam, bar_x, ult_y, bar_w * ult_ratio, ult_h, PRIMARY);
            }
        }
    } else if compact_vertical {
        // 9:16 standard vertical card (180..410 px wide x 200 px tall, for 1..=4 Raiders).
        let badge_s = if iw < 230.0 { 42.0_f32 } else { 48.0_f32 };
        let bx = ix + 12.0;
        let by = iy + 12.0;
        draw_weapon_icon_badge_framed(
            mesh,
            cam,
            bx,
            by,
            badge_s,
            archetype,
            accent,
            is_ult_ready_or_active,
            false,
            is_colosseum,
        );
        let nx = bx + badge_s + 10.0;
        let nw = (ix + iw - 10.0 - nx).max(32.0);
        let name_px = MeshBuilder::fit_screen_text_size(label, nw, 2.3).clamp(1.2, 2.3);
        mesh.push_screen_text(cam, label, nx, by + 4.0, name_px, text_col, None);
        let dmg_str = format!("DMG {:.0}", body.current_damage.round().max(0.0));
        let dmg_px = MeshBuilder::fit_screen_text_size(&dmg_str, nw, 1.8).clamp(1.1, 1.8);
        mesh.push_screen_text(
            cam,
            &dmg_str,
            nx,
            by + badge_s - dmg_px * 7.0 - 2.0,
            dmg_px,
            if is_colosseum {
                BRONZE_BORDER
            } else {
                ON_SURFACE_MUTED
            },
            None,
        );

        let bar_x = ix + 12.0;
        let bar_w = (iw - 24.0).max(30.0);
        let hp_label_y = by + badge_s + 14.0;
        mesh.push_screen_text(cam, "HP", bar_x, hp_label_y, 1.45, text_col, None);
        let hp_y = hp_label_y + 16.0;
        let hp_h = 24.0_f32;
        if is_colosseum {
            let (fill_color, hi_color) = colosseum_hp_bar_colors(body.eliminated, hp_ratio);
            draw_colosseum_gauge_bar(
                mesh,
                cam,
                GaugeBarStyle {
                    x: bar_x,
                    y: hp_y,
                    w: bar_w,
                    h: hp_h,
                    ratio: hp_ratio,
                    fill_color,
                    highlight_color: hi_color,
                    active_ring: None,
                    leading_sheen: None,
                },
            );
        } else {
            mesh.push_screen_rect(cam, bar_x, hp_y, bar_w, hp_h, NEUTRAL);
            let fill_col = if hp_ratio > 0.60 {
                SUCCESS
            } else if hp_ratio >= 0.30 {
                PRIMARY
            } else {
                ERROR
            };
            mesh.push_screen_rect(cam, bar_x, hp_y, bar_w * hp_ratio, hp_h, fill_col);
        }
        let hp_px = MeshBuilder::fit_screen_text_size(&hp_str, bar_w - 8.0, 1.8).clamp(1.1, 1.8);
        mesh.push_screen_text_centered(
            cam,
            &hp_str,
            bar_x + bar_w * 0.5,
            hp_y + (hp_h - hp_px * 7.0) * 0.5,
            hp_px,
            TEXT_CREAM_LIGHT,
            Some(ARENA_INK_OUTLINE),
        );

        if body.ultimate_enabled {
            let ult_label_y = hp_y + hp_h + 14.0;
            let ult_status = if body.ultimate_active_ticks > 0 {
                "ULT ACTIVE"
            } else if body.ultimate_gauge >= 99.5 {
                "ULT READY"
            } else {
                "ULT"
            };
            mesh.push_screen_text(
                cam,
                ult_status,
                bar_x,
                ult_label_y,
                1.4,
                if is_ult_ready_or_active {
                    BADGE_ELIM_RED
                } else {
                    text_col
                },
                None,
            );
            let ult_y = ult_label_y + 16.0;
            let ult_h = 18.0_f32;
            let ult_ratio = if body.ultimate_active_ticks > 0 {
                if body.ultimate_duration_ticks > 0 {
                    (body.ultimate_active_ticks as f32 / body.ultimate_duration_ticks as f32)
                        .clamp(0.0, 1.0)
                } else {
                    1.0
                }
            } else {
                (body.ultimate_gauge / 100.0).clamp(0.0, 1.0)
            };
            if is_colosseum {
                draw_colosseum_gauge_bar(
                    mesh,
                    cam,
                    GaugeBarStyle {
                        x: bar_x,
                        y: ult_y,
                        w: bar_w,
                        h: ult_h,
                        ratio: ult_ratio,
                        fill_color: if is_ult_ready_or_active {
                            ARENA_IMPACT_SPARK
                        } else {
                            HUD_ULT_FILL_BASE
                        },
                        highlight_color: HUD_ULT_HIGHLIGHT,
                        active_ring: (body.ultimate_active_ticks > 0).then_some(accent),
                        leading_sheen: Some(HUD_ULT_TIP_GLOW),
                    },
                );
            } else {
                mesh.push_screen_rect(cam, bar_x, ult_y, bar_w, ult_h, NEUTRAL);
                mesh.push_screen_rect(cam, bar_x, ult_y, bar_w * ult_ratio, ult_h, PRIMARY);
            }
        }
    } else if h < 90.0 {
        // 16:9 2-row compact horizontal mini-card (`~440 px` wide x `67 px` tall, for 7..=8 Raiders).
        let badge_s = 38.0_f32;
        let bx = ix + 10.0;
        let by = iy + (ih - badge_s) * 0.5;
        draw_weapon_icon_badge_framed(
            mesh,
            cam,
            bx,
            by,
            badge_s,
            archetype,
            accent,
            is_ult_ready_or_active,
            false,
            is_colosseum,
        );
        let cx = bx + badge_s + 10.0;
        let cr = ix + iw - 10.0;
        let cw = (cr - cx).max(60.0);

        let name_px = MeshBuilder::fit_screen_text_size(label, cw * 0.62, 1.65).clamp(1.05, 1.65);
        mesh.push_screen_text(cam, label, cx, iy + 8.0, name_px, text_col, None);
        let hp_px = MeshBuilder::fit_screen_text_size(&hp_str, cw * 0.34, 1.45).clamp(1.0, 1.45);
        let hp_w = MeshBuilder::screen_text_width(&hp_str, hp_px);
        mesh.push_screen_text(cam, &hp_str, cr - hp_w, iy + 9.0, hp_px, text_col, None);

        let hp_y = iy + 26.0;
        let hp_h = 12.0_f32;
        if is_colosseum {
            let (fill_color, hi_color) = colosseum_hp_bar_colors(body.eliminated, hp_ratio);
            draw_colosseum_gauge_bar(
                mesh,
                cam,
                GaugeBarStyle {
                    x: cx,
                    y: hp_y,
                    w: cw,
                    h: hp_h,
                    ratio: hp_ratio,
                    fill_color,
                    highlight_color: hi_color,
                    active_ring: None,
                    leading_sheen: None,
                },
            );
        } else {
            mesh.push_screen_rect(cam, cx, hp_y, cw, hp_h, NEUTRAL);
            mesh.push_screen_rect(cam, cx, hp_y, cw * hp_ratio, hp_h, SUCCESS);
        }

        if body.ultimate_enabled {
            let ult_y = hp_y + hp_h + 5.0;
            let ult_h = (iy + ih - 4.0 - ult_y).clamp(6.0, 9.0);
            let ult_ratio = if body.ultimate_active_ticks > 0 {
                if body.ultimate_duration_ticks > 0 {
                    (body.ultimate_active_ticks as f32 / body.ultimate_duration_ticks as f32)
                        .clamp(0.0, 1.0)
                } else {
                    1.0
                }
            } else {
                (body.ultimate_gauge / 100.0).clamp(0.0, 1.0)
            };
            if is_colosseum {
                draw_colosseum_gauge_bar(
                    mesh,
                    cam,
                    GaugeBarStyle {
                        x: cx,
                        y: ult_y,
                        w: cw,
                        h: ult_h,
                        ratio: ult_ratio,
                        fill_color: if is_ult_ready_or_active {
                            ARENA_IMPACT_SPARK
                        } else {
                            HUD_ULT_FILL_BASE
                        },
                        highlight_color: HUD_ULT_HIGHLIGHT,
                        active_ring: (body.ultimate_active_ticks > 0).then_some(accent),
                        leading_sheen: Some(HUD_ULT_TIP_GLOW),
                    },
                );
            } else {
                mesh.push_screen_rect(cam, cx, ult_y, cw, ult_h, NEUTRAL);
                mesh.push_screen_rect(cam, cx, ult_y, cw * ult_ratio, ult_h, PRIMARY);
            }
        }
    } else {
        // 16:9 horizontal mini-card (`295..420 px` wide x `132 px` tall, for 1..=6 Raiders).
        let badge_s = if iw < 320.0 { 44.0_f32 } else { 56.0_f32 };
        let bx = ix + 12.0;
        let by = iy + (ih - badge_s) * 0.5;
        draw_weapon_icon_badge_framed(
            mesh,
            cam,
            bx,
            by,
            badge_s,
            archetype,
            accent,
            is_ult_ready_or_active,
            false,
            is_colosseum,
        );
        let cx = bx + badge_s + 12.0;
        let cr = ix + iw - 12.0;
        let cw = (cr - cx).max(60.0);

        let dmg_str = format!("DMG {:.0}", body.current_damage.round().max(0.0));
        let dmg_px = if iw < 320.0 { 1.45_f32 } else { 1.7_f32 };
        let dmg_w = MeshBuilder::screen_text_width(&dmg_str, dmg_px);
        let name_px = MeshBuilder::fit_screen_text_size(label, (cw - dmg_w - 8.0).max(40.0), 2.1)
            .clamp(1.15, 2.1);
        mesh.push_screen_text(cam, label, cx, iy + 12.0, name_px, text_col, None);
        mesh.push_screen_text(
            cam,
            &dmg_str,
            cr - dmg_w,
            iy + 14.0,
            dmg_px,
            if is_colosseum {
                BRONZE_BORDER
            } else {
                ON_SURFACE_MUTED
            },
            None,
        );

        let hp_y = iy + 40.0;
        let hp_h = 18.0_f32;
        let hp_bar_w = draw_hud_hp_row_readout(mesh, cam, body, cr, cx, hp_y, hp_h, 1.5, text_col);
        if is_colosseum {
            let (fill_color, hi_color) = colosseum_hp_bar_colors(body.eliminated, hp_ratio);
            draw_colosseum_gauge_bar(
                mesh,
                cam,
                GaugeBarStyle {
                    x: cx,
                    y: hp_y,
                    w: hp_bar_w,
                    h: hp_h,
                    ratio: hp_ratio,
                    fill_color,
                    highlight_color: hi_color,
                    active_ring: None,
                    leading_sheen: None,
                },
            );
        } else {
            mesh.push_screen_rect(cam, cx, hp_y, hp_bar_w, hp_h, NEUTRAL);
            mesh.push_screen_rect(cam, cx, hp_y, hp_bar_w * hp_ratio, hp_h, SUCCESS);
        }

        if body.ultimate_enabled {
            draw_ultimate_bar_row(
                mesh,
                cam,
                body,
                accent,
                cx,
                cx + 34.0,
                iy + 68.0,
                (cw - 34.0).max(30.0),
                13.0,
                1.35,
                1.25,
                is_colosseum,
            );
        }
    }

    // Eliminated state: dim card + bold dark-red `KO` seal strictly inside card bounds.
    if body.eliminated {
        mesh.push_screen_rect(cam, ix, iy, iw, ih, with_alpha(PARCHMENT_SHADOW, 0.58));
        let stamp_w = (iw * 0.44).clamp(56.0, 108.0);
        let stamp_h = (ih * 0.34).clamp(32.0, 46.0);
        let sx = ix + (iw - stamp_w) * 0.5;
        let sy = iy + (ih - stamp_h) * 0.5;
        mesh.push_screen_rect(
            cam,
            sx - 3.0,
            sy - 3.0,
            stamp_w + 6.0,
            stamp_h + 6.0,
            ARENA_INK_OUTLINE,
        );
        mesh.push_screen_rect(
            cam,
            sx - 1.5,
            sy - 1.5,
            stamp_w + 3.0,
            stamp_h + 3.0,
            GOLD_ACCENT,
        );
        mesh.push_screen_rect(cam, sx, sy, stamp_w, stamp_h, BADGE_ELIM_RED);
        let ko_px = MeshBuilder::fit_screen_text_size("KO", stamp_w - 14.0, 3.4).clamp(2.0, 3.4);
        mesh.push_screen_text_centered(
            cam,
            "KO",
            sx + stamp_w * 0.5,
            sy + (stamp_h - ko_px * 7.0) * 0.5,
            ko_px,
            TEXT_CREAM_LIGHT,
            Some(ARENA_INK_OUTLINE),
        );
    }
}

/// Draws the centered KO victory overlay banner (`KO!` + `BOSS VICTORY!` / `RAIDERS WIN!`).
#[allow(clippy::too_many_arguments)]
fn draw_raid_ko_banner(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    snapshot: &RenderSnapshot,
    banner: &str,
    is_colosseum: bool,
) {
    let w = cam.width_px;
    let winner_line = resolve_winner_callout_line(contestant_map, snapshot);
    let is_vertical = cam.aspect == crate::AspectRatio::Vertical9x16;
    let banner_h = match (is_vertical, winner_line.is_some()) {
        (true, true) => 176.0_f32,
        (true, false) => 140.0_f32,
        (false, true) => 156.0_f32,
        (false, false) => 120.0_f32,
    };
    let by = cam.screen_center_px[1] - banner_h * 0.5;
    mesh.push_screen_rect(
        cam,
        0.0,
        by,
        w,
        banner_h,
        with_alpha(
            if is_colosseum {
                PARCHMENT_SHADOW
            } else {
                ARENA_INK_OUTLINE
            },
            0.86,
        ),
    );
    let ko_rail = if is_colosseum { GOLD_ACCENT } else { PRIMARY };
    mesh.push_screen_rect(cam, 0.0, by, w, 4.0, ko_rail);
    mesh.push_screen_rect(cam, 0.0, by + banner_h - 4.0, w, 4.0, ko_rail);
    if let Some(win_text) = winner_line {
        let ko_px = if is_vertical { 10.0_f32 } else { 9.0_f32 };
        mesh.push_screen_text_centered(
            cam,
            banner,
            w * 0.5,
            by + 18.0,
            ko_px,
            if is_colosseum {
                GOLD_ACCENT
            } else {
                PRIMARY_HOVER
            },
            Some(ARENA_INK_OUTLINE),
        );
        let win_px = MeshBuilder::fit_screen_text_size(
            &win_text,
            w - if is_vertical { 120.0 } else { 160.0 },
            if is_vertical { 5.0 } else { 4.6 },
        );
        mesh.push_screen_text_centered(
            cam,
            &win_text,
            w * 0.5,
            by + if is_vertical { 106.0 } else { 96.0 },
            win_px,
            if is_colosseum {
                TEXT_CREAM_LIGHT
            } else {
                ON_SURFACE
            },
            Some(ARENA_INK_OUTLINE),
        );
    } else {
        let ko_px = if is_vertical { 11.5_f32 } else { 10.0_f32 };
        mesh.push_screen_text_centered(
            cam,
            banner,
            w * 0.5,
            by + (banner_h - ko_px * 7.0) * 0.5,
            ko_px,
            if is_colosseum {
                GOLD_ACCENT
            } else {
                PRIMARY_HOVER
            },
            Some(ARENA_INK_OUTLINE),
        );
    }
}

/// Renders the `9:16` Boss Raid Shorts HUD (`1080x1920`):
/// - Boss HP Bar (full width): `x = 54..=1026`, `y = 210..=366` (outer rivets `48.5..=1031.5`)
/// - Boss Ult / Phase 2 Banner slot: `x = 52..=1028`, `y = 378..=432`
/// - Playable Arena: `y = 438..=1268`
/// - Raider Squad strip (2–8 mini cards): `x = 52..=900`, `y = 1276..=1476`
///   (strictly clear of `YouTube` Shorts right buttons `x >= 910` and bottom safe zone `y >= 1498`).
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::cast_precision_loss
)]
fn draw_hud_raid_9x16(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    snapshot: &RenderSnapshot,
    fx: &FxState,
    theme: RenderTheme,
    match_banner: Option<&str>,
    hook_callout: Option<HookCalloutOverlay<'_>>,
) {
    let Some((boss, raiders)) = split_raid_bodies(snapshot, contestant_map) else {
        return;
    };
    let w = cam.width_px;
    let is_colosseum = theme == RenderTheme::Colosseum;
    let orb_palettes = resolve_scene_orb_palettes(snapshot, contestant_map);
    let boss_cfg = contestant_map.get(boss.id.as_str()).copied();
    let boss_accent = orb_palettes
        .get(boss.id.as_str())
        .map_or(GOLD_ACCENT, |p| if is_colosseum { p.hud } else { p.ring });
    let boss_archetype = boss_cfg.map_or(WeaponArchetype::BattleAxe, |c| c.weapon.archetype);
    let boss_name = boss_cfg
        .map_or(boss.id.as_str(), |c| c.weapon.display_name.as_str())
        .to_ascii_uppercase();
    let alive_raiders = raiders.iter().filter(|r| !r.eliminated).count();

    // 0. Optional top banner above Boss HP bar (`x = 52..=1028`, `y = 156..=190`).
    if let Some(raw_banner) = match_banner {
        let banner_text = crate::clean_display_title(raw_banner, "CHAMPION BOSS RAID");
        let sx = SHORTS_HUD_MARGIN_X;
        let sw = w - SHORTS_HUD_MARGIN_X * 2.0;
        let sy = 156.0_f32;
        let sh = 34.0_f32;
        mesh.push_screen_rect(cam, sx - 2.0, sy - 2.0, sw + 4.0, sh + 4.0, GOLD_ACCENT);
        mesh.push_screen_rect(
            cam,
            sx,
            sy,
            sw,
            sh,
            if is_colosseum {
                BG_SANDSTONE_DARK
            } else {
                SURFACE_ELEVATED
            },
        );
        let b_px = MeshBuilder::fit_screen_text_size(banner_text, sw - 28.0, 2.3);
        mesh.push_screen_text_centered(
            cam,
            banner_text,
            w * 0.5,
            sy + (sh - b_px * 7.0) * 0.5,
            b_px,
            GOLD_ACCENT,
            Some(PARCHMENT_SHADOW),
        );
    }

    // 1. Full-width Boss HP Card (`x = 54..=1026`, `y = 210..=366`, `w = 972`, `h = 156`;
    //    outer rivet ink sits at `48.5..=1031.5`, >= 48 px from screen edges).
    let card_x = 54.0_f32;
    let card_y = 210.0_f32;
    let card_w = w - card_x * 2.0;
    let card_h = 156.0_f32;
    if is_colosseum {
        draw_parchment_card_frame(
            mesh,
            cam,
            ParchmentFrameSpec {
                x: card_x,
                y: card_y,
                w: card_w,
                h: card_h,
                outer_ink: 2.0,
                gold_rim_w: 2.0,
                trim: 3.5,
                outer_side_trim: 8.0,
                outer_side_right: false,
                inner_ink: 1.5,
                rule_inset: 3.5,
                rivet_arm: 18.0,
                rivet_thick: 6.0,
                rivet_overhang: 1.5,
                shadow_offset: [4.0, 4.0],
                trim_color: if boss.enraged {
                    BADGE_ELIM_RED
                } else {
                    boss_accent
                },
                gold_rim_color: GOLD_ACCENT,
                alpha: 1.0,
            },
        );
    } else {
        mesh.push_screen_rect(
            cam,
            card_x - 2.0,
            card_y - 2.0,
            card_w + 4.0,
            card_h + 4.0,
            GOLD_ACCENT,
        );
        mesh.push_screen_rect(cam, card_x, card_y, card_w, card_h, SURFACE_ELEVATED);
        mesh.push_screen_rect(cam, card_x, card_y, 10.0, card_h, boss_accent);
    }

    let badge_s = 74.0_f32;
    let badge_x = card_x + 22.0;
    let badge_y = card_y + 44.0;
    let is_boss_ult_hl =
        boss.ultimate_enabled && (boss.ultimate_active_ticks > 0 || boss.ultimate_gauge >= 99.5);
    draw_weapon_icon_badge_framed(
        mesh,
        cam,
        badge_x,
        badge_y,
        badge_s,
        boss_archetype,
        boss_accent,
        is_boss_ult_hl,
        false,
        is_colosseum,
    );
    draw_mini_screen_crown(
        mesh,
        cam,
        badge_x + badge_s * 0.5,
        card_y + 12.0,
        46.0,
        24.0,
        boss.enraged,
    );

    let cx = badge_x + badge_s + 20.0;
    let cr = card_x + card_w - 20.0;
    let cw = (cr - cx).max(160.0);
    let readout = format_passive_hud_readout(boss, boss_cfg, fx);
    let name_col = if is_colosseum {
        TEXT_DARK_CHARCOAL
    } else {
        ON_SURFACE
    };

    // Row 1: `RAID BOSS - <NAME>` + optional `PHASE 2` pill + right-aligned `DMG <n>`.
    let title_str = format!("BOSS - {boss_name}");
    let dmg_px = 2.4_f32;
    let dmg_w = MeshBuilder::screen_text_width(&readout.dmg_label, dmg_px);
    let phase_pill_w = if boss.enraged { 132.0_f32 } else { 0.0 };
    let title_max_w = (cw - dmg_w - phase_pill_w - 34.0).max(120.0);
    let title_px = MeshBuilder::fit_screen_text_size(&title_str, title_max_w, 3.1).clamp(1.8, 3.1);
    mesh.push_screen_text(cam, &title_str, cx, card_y + 16.0, title_px, name_col, None);
    if boss.enraged {
        let px = cr - dmg_w - phase_pill_w - 22.0;
        let py = card_y + 14.0;
        let ph = 26.0_f32;
        mesh.push_screen_rect(
            cam,
            px - 1.5,
            py - 1.5,
            phase_pill_w + 3.0,
            ph + 3.0,
            GOLD_ACCENT,
        );
        mesh.push_screen_rect(cam, px, py, phase_pill_w, ph, BADGE_ELIM_RED);
        mesh.push_screen_text_centered(
            cam,
            "PHASE 2",
            px + phase_pill_w * 0.5,
            py + 6.0,
            2.0,
            TEXT_CREAM_LIGHT,
            Some(ARENA_INK_OUTLINE),
        );
    }
    mesh.push_screen_text(
        cam,
        &readout.dmg_label,
        cr - dmg_w,
        card_y + 18.0,
        dmg_px,
        if is_colosseum {
            BRONZE_BORDER
        } else {
            ON_SURFACE_MUTED
        },
        None,
    );

    // Row 2: `[PASSIVE]` value (left) + live timer & clash stats (right).
    let row2_y = card_y + 48.0;
    let passive_str = format!("PASSIVE: {}", readout.passive_value);
    let stats_str = format!(
        "T {:.1}S | P {} | H {}",
        snapshot.elapsed_secs, snapshot.stats.total_parries, snapshot.stats.total_impacts
    );
    let stats_px = 1.9_f32;
    let stats_w = MeshBuilder::screen_text_width(&stats_str, stats_px);
    let passive_px =
        MeshBuilder::fit_screen_text_size(&passive_str, (cw - stats_w - 18.0).max(80.0), 2.0);
    mesh.push_screen_text(
        cam,
        &passive_str,
        cx,
        row2_y,
        passive_px,
        if is_colosseum {
            BRONZE_BORDER
        } else {
            PRIMARY_HOVER
        },
        None,
    );
    mesh.push_screen_text(
        cam,
        &stats_str,
        cr - stats_w,
        row2_y,
        stats_px,
        name_col,
        None,
    );

    // Row 3: Full-width Boss HP Bar (`h = 26 px`) + right-aligned `cur/max`.
    let hp_y = card_y + 76.0;
    let hp_h = 26.0_f32;
    let hp_ratio = if boss.eliminated || boss.max_hp <= 0.0 {
        0.0
    } else {
        (boss.hp / boss.max_hp).clamp(0.0, 1.0)
    };
    mesh.push_screen_text(cam, "HP", cx, hp_y + 5.0, 2.2, name_col, None);
    let bar_x = cx + 48.0;
    let hp_bar_w = draw_hud_hp_row_readout(mesh, cam, boss, cr, bar_x, hp_y, hp_h, 2.2, name_col);
    if is_colosseum {
        let (fill_color, hi_color) = colosseum_hp_bar_colors(boss.eliminated, hp_ratio);
        draw_colosseum_gauge_bar(
            mesh,
            cam,
            GaugeBarStyle {
                x: bar_x,
                y: hp_y,
                w: hp_bar_w,
                h: hp_h,
                ratio: hp_ratio,
                fill_color,
                highlight_color: hi_color,
                active_ring: boss.enraged.then_some(BADGE_ELIM_RED),
                leading_sheen: None,
            },
        );
    } else {
        mesh.push_screen_rect(cam, bar_x, hp_y, hp_bar_w, hp_h, NEUTRAL);
        mesh.push_screen_rect(cam, bar_x, hp_y, hp_bar_w * hp_ratio, hp_h, ERROR);
    }

    // Row 4: Boss `ULT` bar (`h = 20 px`) when enabled.
    if boss.ultimate_enabled {
        draw_ultimate_bar_row(
            mesh,
            cam,
            boss,
            boss_accent,
            cx,
            bar_x,
            card_y + 114.0,
            (cr - bar_x).max(80.0),
            20.0,
            2.1,
            1.9,
            is_colosseum,
        );
    }

    // 2. Boss Ult / Phase 2 / Squad Status Banner Slot (`x = 52..=1028`, `y = 378..=432`).
    let slot_x = SHORTS_HUD_MARGIN_X;
    let slot_y = 378.0_f32;
    let slot_w = w - SHORTS_HUD_MARGIN_X * 2.0;
    let slot_h = 54.0_f32;
    let (slot_border, slot_bg, slot_text, slot_text_col) = if boss.ultimate_active_ticks > 0 {
        let (headline, effect) = resolve_active_ultimate_banner_lines(boss_cfg, snapshot, &boss.id);
        (
            GOLD_ACCENT,
            BG_SANDSTONE_DARK,
            format!("{headline} - {effect}"),
            GOLD_ACCENT,
        )
    } else if boss.enraged {
        (
            GOLD_ACCENT,
            BADGE_ELIM_RED,
            format!(
                "PHASE 2 ENRAGED!   |   RAIDERS ALIVE: {alive_raiders}/{}",
                raiders.len()
            ),
            TEXT_CREAM_LIGHT,
        )
    } else {
        (
            HUD_BRONZE_MID,
            if is_colosseum {
                BG_SANDSTONE_DARK
            } else {
                SURFACE_ELEVATED
            },
            format!(
                "BOSS RAID   |   RAIDERS ALIVE: {alive_raiders}/{}",
                raiders.len()
            ),
            if is_colosseum {
                TEXT_CREAM_LIGHT
            } else {
                ON_SURFACE
            },
        )
    };
    mesh.push_screen_rect(cam, slot_x, slot_y, slot_w, slot_h, ARENA_INK_OUTLINE);
    mesh.push_screen_rect(
        cam,
        slot_x + 2.0,
        slot_y + 2.0,
        slot_w - 4.0,
        slot_h - 4.0,
        slot_border,
    );
    mesh.push_screen_rect(
        cam,
        slot_x + 5.0,
        slot_y + 5.0,
        slot_w - 10.0,
        slot_h - 10.0,
        slot_bg,
    );
    let banner_font_px = MeshBuilder::fit_screen_text_size(&slot_text, slot_w - 36.0, 2.8);
    mesh.push_screen_text_centered(
        cam,
        &slot_text,
        slot_x + slot_w * 0.5,
        slot_y + (slot_h - banner_font_px * 7.0) * 0.5,
        banner_font_px,
        slot_text_col,
        Some(ARENA_INK_OUTLINE),
    );

    // 3. Raider Squad Mini-Cards (`x = 52..=900`, `y = 1276..=1476` — 100% Shorts safe-zone compliant!).
    //    - 1..=4 Raiders: single full-height row (`h = 200 px`, preserved bit-for-bit).
    //    - 5..=8 Raiders: 2 compact rows (`3+2` / `3+3` / `4+3` / `4+4`, `row_h = 97 px`, `row_gap = 6 px`).
    let raider_labels = compute_hud_raider_labels(&raiders, contestant_map);
    let r_count = raiders.len().max(1);
    let strip_left = SHORTS_HUD_MARGIN_X;
    let strip_right = 900.0_f32;
    let strip_w = strip_right - strip_left;
    let strip_top = 1276.0_f32;
    let strip_h = 200.0_f32;

    if r_count <= 4 {
        let gap = 10.0_f32;
        let card_each_w = (strip_w - gap * ((r_count.saturating_sub(1)) as f32)) / (r_count as f32);
        for (idx, raider) in raiders.iter().enumerate() {
            let rx = strip_left + (idx as f32) * (card_each_w + gap);
            let r_cfg = contestant_map.get(raider.id.as_str()).copied();
            let r_accent =
                orb_palettes
                    .get(raider.id.as_str())
                    .map_or(HUD_TEAM_RIGHT_CRIMSON, |p| {
                        if is_colosseum { p.hud } else { p.ring }
                    });
            let r_label = raider_labels
                .get(idx)
                .map_or(raider.id.as_str(), String::as_str);
            draw_raid_raider_mini_card(
                mesh,
                cam,
                raider,
                r_cfg,
                r_label,
                r_accent,
                rx,
                strip_top,
                card_each_w,
                strip_h,
                is_colosseum,
                true,
            );
        }
    } else {
        let top_count = r_count.div_ceil(2);
        let bot_count = r_count - top_count;
        let col_gap = 8.0_f32;
        let row_gap = 6.0_f32;
        let row_h = (strip_h - row_gap) * 0.5; // 97.0 px (1276..1373 and 1379..1476)
        let card_w =
            (strip_w - col_gap * ((top_count.saturating_sub(1)) as f32)) / (top_count as f32);

        for (idx, raider) in raiders.iter().enumerate() {
            let (row_idx, col_idx, row_cols) = if idx < top_count {
                (0_usize, idx, top_count)
            } else {
                (1_usize, idx - top_count, bot_count.max(1))
            };
            let row_total_w =
                card_w * (row_cols as f32) + col_gap * ((row_cols.saturating_sub(1)) as f32);
            let row_start_x = strip_left + (strip_w - row_total_w) * 0.5;
            let rx = row_start_x + (col_idx as f32) * (card_w + col_gap);
            let ry = strip_top + (row_idx as f32) * (row_h + row_gap);
            let r_cfg = contestant_map.get(raider.id.as_str()).copied();
            let r_accent =
                orb_palettes
                    .get(raider.id.as_str())
                    .map_or(HUD_TEAM_RIGHT_CRIMSON, |p| {
                        if is_colosseum { p.hud } else { p.ring }
                    });
            let r_label = raider_labels
                .get(idx)
                .map_or(raider.id.as_str(), String::as_str);
            draw_raid_raider_mini_card(
                mesh,
                cam,
                raider,
                r_cfg,
                r_label,
                r_accent,
                rx,
                ry,
                card_w,
                row_h,
                is_colosseum,
                true,
            );
        }
    }

    // 4. Optional hook callout & KO victory overlay.
    if let Some(overlay) = hook_callout {
        draw_hook_callout_plaque(mesh, cam, theme, overlay, -68.0);
    }
    if let Some(banner) = &fx.ko_banner {
        draw_raid_ko_banner(mesh, cam, contestant_map, snapshot, banner, is_colosseum);
    }
}

/// Renders the `16:9` Boss Raid Long-Form HUD (`1920x1080`):
/// - Optional Wave Banner: `y = 0..=34`
/// - Boss HP Bar (full width): `x = 120..=1800`, `y = 38..=138`
/// - Playable Arena: `y = 148..=922`
/// - Raider Squad strip (2–4 mini cards, centered): `y = 930..=1066`.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::cast_precision_loss
)]
fn draw_hud_raid_16x9(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    snapshot: &RenderSnapshot,
    fx: &FxState,
    theme: RenderTheme,
    match_banner: Option<&str>,
    hook_callout: Option<HookCalloutOverlay<'_>>,
) {
    let Some((boss, raiders)) = split_raid_bodies(snapshot, contestant_map) else {
        return;
    };
    let w = cam.width_px;
    let is_colosseum = theme == RenderTheme::Colosseum;
    let orb_palettes = resolve_scene_orb_palettes(snapshot, contestant_map);
    let boss_cfg = contestant_map.get(boss.id.as_str()).copied();
    let boss_accent = orb_palettes
        .get(boss.id.as_str())
        .map_or(GOLD_ACCENT, |p| if is_colosseum { p.hud } else { p.ring });
    let boss_archetype = boss_cfg.map_or(WeaponArchetype::BattleAxe, |c| c.weapon.archetype);
    let boss_name = boss_cfg
        .map_or(boss.id.as_str(), |c| c.weapon.display_name.as_str())
        .to_ascii_uppercase();
    let alive_raiders = raiders.iter().filter(|r| !r.eliminated).count();

    // 0. Optional Wave Header Banner (`y = 0..=34`).
    if let Some(raw_banner) = match_banner {
        let banner_text = crate::clean_display_title(raw_banner, "CHAMPION BOSS RAID");
        mesh.push_screen_rect(
            cam,
            0.0,
            0.0,
            w,
            34.0,
            if is_colosseum {
                BG_SANDSTONE_DARK
            } else {
                SURFACE_ELEVATED
            },
        );
        mesh.push_screen_rect(cam, 0.0, 31.5, w, 2.5, GOLD_ACCENT);
        let text_px = MeshBuilder::fit_screen_text_size(banner_text, w - 120.0, 2.6);
        mesh.push_screen_text_centered(
            cam,
            banner_text,
            w * 0.5,
            (32.0 - text_px * 7.0) * 0.5,
            text_px,
            GOLD_ACCENT,
            Some(PARCHMENT_SHADOW),
        );
    }

    // 1. Full-width Boss HP Card (`x = 120..=1800`, `y = 38..=138`, `w = 1680`, `h = 100`).
    let card_x = 126.0_f32;
    let card_y = 42.0_f32;
    let card_w = 1668.0_f32;
    let card_h = 92.0_f32;
    if is_colosseum {
        draw_parchment_card_frame(
            mesh,
            cam,
            ParchmentFrameSpec {
                x: card_x,
                y: card_y,
                w: card_w,
                h: card_h,
                outer_ink: 1.5,
                gold_rim_w: 2.0,
                trim: 2.5,
                outer_side_trim: 6.0,
                outer_side_right: false,
                inner_ink: 1.0,
                rule_inset: 0.0,
                rivet_arm: 14.0,
                rivet_thick: 4.5,
                rivet_overhang: 1.0,
                shadow_offset: [3.0, 3.0],
                trim_color: if boss.enraged {
                    BADGE_ELIM_RED
                } else {
                    boss_accent
                },
                gold_rim_color: GOLD_ACCENT,
                alpha: 1.0,
            },
        );
    } else {
        mesh.push_screen_rect(cam, card_x, card_y, card_w, card_h, SURFACE_PANEL);
        mesh.push_screen_rect(cam, card_x, card_y, 8.0, card_h, boss_accent);
    }

    let badge_s = 54.0_f32;
    let badge_x = card_x + 18.0;
    let badge_y = card_y + 28.0;
    let is_boss_ult_hl =
        boss.ultimate_enabled && (boss.ultimate_active_ticks > 0 || boss.ultimate_gauge >= 99.5);
    draw_weapon_icon_badge_framed(
        mesh,
        cam,
        badge_x,
        badge_y,
        badge_s,
        boss_archetype,
        boss_accent,
        is_boss_ult_hl,
        false,
        is_colosseum,
    );
    draw_mini_screen_crown(
        mesh,
        cam,
        badge_x + badge_s * 0.5,
        card_y + 5.0,
        36.0,
        19.0,
        boss.enraged,
    );

    let cx = badge_x + badge_s + 18.0;
    let cr = card_x + card_w - 18.0;
    let readout = format_passive_hud_readout(boss, boss_cfg, fx);
    let name_col = if is_colosseum {
        TEXT_DARK_CHARCOAL
    } else {
        ON_SURFACE
    };

    // Row 1: `RAID BOSS - <NAME>` + optional `PHASE 2 ENRAGED` pill + stats summary on right.
    let title_str = format!(
        "RAID BOSS - {boss_name}   ({} | {})",
        readout.dmg_label, readout.passive_value
    );
    let stats_str = format!(
        "RAIDERS {alive_raiders}/{}  |  TIME {:.1}S  |  PARRY {}  |  HITS {}",
        raiders.len(),
        snapshot.elapsed_secs,
        snapshot.stats.total_parries,
        snapshot.stats.total_impacts
    );
    let stats_px = 1.9_f32;
    let stats_w = MeshBuilder::screen_text_width(&stats_str, stats_px);
    let phase_pill_w = if boss.enraged { 172.0_f32 } else { 0.0 };
    let title_px = MeshBuilder::fit_screen_text_size(
        &title_str,
        (cr - cx - stats_w - phase_pill_w - 30.0).max(200.0),
        2.4,
    );
    mesh.push_screen_text(cam, &title_str, cx, card_y + 9.0, title_px, name_col, None);
    if boss.enraged {
        let px = cr - stats_w - phase_pill_w - 16.0;
        let py = card_y + 7.0;
        let ph = 22.0_f32;
        mesh.push_screen_rect(
            cam,
            px - 1.5,
            py - 1.5,
            phase_pill_w + 3.0,
            ph + 3.0,
            GOLD_ACCENT,
        );
        mesh.push_screen_rect(cam, px, py, phase_pill_w, ph, BADGE_ELIM_RED);
        mesh.push_screen_text_centered(
            cam,
            "PHASE 2 ENRAGED",
            px + phase_pill_w * 0.5,
            py + 5.0,
            1.65,
            TEXT_CREAM_LIGHT,
            Some(ARENA_INK_OUTLINE),
        );
    }
    mesh.push_screen_text(
        cam,
        &stats_str,
        cr - stats_w,
        card_y + 11.0,
        stats_px,
        name_col,
        None,
    );

    // Row 2: Full-width Boss HP Bar (`h = 22 px`) + right-aligned `cur/max`.
    let hp_y = card_y + 36.0;
    let hp_h = 22.0_f32;
    let hp_ratio = if boss.eliminated || boss.max_hp <= 0.0 {
        0.0
    } else {
        (boss.hp / boss.max_hp).clamp(0.0, 1.0)
    };
    mesh.push_screen_text(cam, "HP", cx, hp_y + 4.0, 1.9, name_col, None);
    let bar_x = cx + 44.0;
    let hp_bar_w = draw_hud_hp_row_readout(mesh, cam, boss, cr, bar_x, hp_y, hp_h, 1.95, name_col);
    if is_colosseum {
        let (fill_color, hi_color) = colosseum_hp_bar_colors(boss.eliminated, hp_ratio);
        draw_colosseum_gauge_bar(
            mesh,
            cam,
            GaugeBarStyle {
                x: bar_x,
                y: hp_y,
                w: hp_bar_w,
                h: hp_h,
                ratio: hp_ratio,
                fill_color,
                highlight_color: hi_color,
                active_ring: boss.enraged.then_some(BADGE_ELIM_RED),
                leading_sheen: None,
            },
        );
    } else {
        mesh.push_screen_rect(cam, bar_x, hp_y, hp_bar_w, hp_h, NEUTRAL);
        mesh.push_screen_rect(cam, bar_x, hp_y, hp_bar_w * hp_ratio, hp_h, ERROR);
    }

    // Row 3: Boss `ULT` bar (`h = 16 px`) + active skill readout on right when enabled.
    if boss.ultimate_enabled {
        let ult_y = card_y + 66.0;
        let ult_h = 16.0_f32;
        let ult_bar_w = if boss.ultimate_active_ticks > 0 {
            let (headline, effect) =
                resolve_active_ultimate_banner_lines(boss_cfg, snapshot, &boss.id);
            let active_str = format!("{headline} - {effect}");
            let a_px = MeshBuilder::fit_screen_text_size(&active_str, 520.0, 1.8);
            let a_w = MeshBuilder::screen_text_width(&active_str, a_px);
            mesh.push_screen_text(
                cam,
                &active_str,
                cr - a_w,
                ult_y + (ult_h - a_px * 7.0) * 0.5,
                a_px,
                BADGE_ELIM_RED,
                None,
            );
            (cr - bar_x - a_w - 18.0).max(160.0)
        } else {
            (cr - bar_x).max(160.0)
        };
        draw_ultimate_bar_row(
            mesh,
            cam,
            boss,
            boss_accent,
            cx,
            bar_x,
            ult_y,
            ult_bar_w,
            ult_h,
            1.75,
            1.65,
            is_colosseum,
        );
    }

    // 2. Centered Bottom Raider Squad Mini-Cards (strictly below arena `y = 922`):
    //    - 1..=4 Raiders: 1 centered row (`y = 932..=1064`, preserved)
    //    - 5..=6 Raiders: 1 snug row across `x = 36..=1884` (`y = 932..=1064`)
    //    - 7..=8 Raiders: 2 compact rows (`y = 928..=1068`, `row_h = 67 px`, 4 top + 3/4 bottom)
    let raider_labels = compute_hud_raider_labels(&raiders, contestant_map);
    let r_count = raiders.len().max(1);
    if r_count <= 6 {
        let gap = if r_count <= 4 { 20.0_f32 } else { 12.0_f32 };
        let card_each_w = match r_count {
            1..=3 => 410.0_f32,
            4 => 386.0_f32,
            _ => ((w - 72.0) - gap * ((r_count.saturating_sub(1)) as f32)) / (r_count as f32),
        };
        let total_strip_w =
            card_each_w * (r_count as f32) + gap * ((r_count.saturating_sub(1)) as f32);
        let strip_left = (w - total_strip_w) * 0.5;
        let strip_top = 932.0_f32;
        let strip_h = 132.0_f32;
        for (idx, raider) in raiders.iter().enumerate() {
            let rx = strip_left + (idx as f32) * (card_each_w + gap);
            let r_cfg = contestant_map.get(raider.id.as_str()).copied();
            let r_accent =
                orb_palettes
                    .get(raider.id.as_str())
                    .map_or(HUD_TEAM_RIGHT_CRIMSON, |p| {
                        if is_colosseum { p.hud } else { p.ring }
                    });
            let r_label = raider_labels
                .get(idx)
                .map_or(raider.id.as_str(), String::as_str);
            draw_raid_raider_mini_card(
                mesh,
                cam,
                raider,
                r_cfg,
                r_label,
                r_accent,
                rx,
                strip_top,
                card_each_w,
                strip_h,
                is_colosseum,
                false,
            );
        }
    } else {
        let top_count = r_count.div_ceil(2);
        let bot_count = r_count - top_count;
        let col_gap = 12.0_f32;
        let row_gap = 6.0_f32;
        let strip_top = 928.0_f32;
        let row_h = 67.0_f32; // 928..995 and 1001..1068
        let usable_w = w - 96.0;
        let card_w =
            (usable_w - col_gap * ((top_count.saturating_sub(1)) as f32)) / (top_count as f32);
        for (idx, raider) in raiders.iter().enumerate() {
            let (row_idx, col_idx, row_cols) = if idx < top_count {
                (0_usize, idx, top_count)
            } else {
                (1_usize, idx - top_count, bot_count.max(1))
            };
            let row_total_w =
                card_w * (row_cols as f32) + col_gap * ((row_cols.saturating_sub(1)) as f32);
            let row_start_x = (w - row_total_w) * 0.5;
            let rx = row_start_x + (col_idx as f32) * (card_w + col_gap);
            let ry = strip_top + (row_idx as f32) * (row_h + row_gap);
            let r_cfg = contestant_map.get(raider.id.as_str()).copied();
            let r_accent =
                orb_palettes
                    .get(raider.id.as_str())
                    .map_or(HUD_TEAM_RIGHT_CRIMSON, |p| {
                        if is_colosseum { p.hud } else { p.ring }
                    });
            let r_label = raider_labels
                .get(idx)
                .map_or(raider.id.as_str(), String::as_str);
            draw_raid_raider_mini_card(
                mesh,
                cam,
                raider,
                r_cfg,
                r_label,
                r_accent,
                rx,
                ry,
                card_w,
                row_h,
                is_colosseum,
                false,
            );
        }
    }

    // 3. Optional hook callout & KO victory overlay.
    if let Some(overlay) = hook_callout {
        draw_hook_callout_plaque(mesh, cam, theme, overlay, 26.0);
    }
    if let Some(banner) = &fx.ko_banner {
        draw_raid_ko_banner(mesh, cam, contestant_map, snapshot, banner, is_colosseum);
    }
}

/// Renders the 9:16 `YouTube` Shorts Safe-Zone HUD (`1080x1920`) matching `DESIGN.md`:
/// - `y = 0..=200`: Empty top safe margin (~10.4%)
/// - `y = 204..=256`: Centered matchup header (`<LEFT> VS <RIGHT>`)
/// - `y = 274..=446` (or `286..=436` when ULT OFF): 2 contestant cards side-by-side (Parchment Ivory
///   in `RenderTheme::Colosseum` or dark slate in `RenderTheme::Dark`)
/// - `y = 1404..=1476`: Compact stats plaque (`TIME | PARRY | HITS`, right edge `<= 900`)
/// - `y = 1498..=1920`: 100% unobstructed bottom safe zone (~22%)
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::too_many_arguments
)]
fn draw_hud_shorts_9x16(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    snapshot: &RenderSnapshot,
    fx: &FxState,
    theme: RenderTheme,
    match_banner: Option<&str>,
    hook_callout: Option<HookCalloutOverlay<'_>>,
) {
    let w = cam.width_px;
    let is_colosseum = theme == RenderTheme::Colosseum;

    // 0. Optional top bronze-gold tournament plaque if `match_banner` is set.
    if let Some(raw_banner) = match_banner {
        let banner_text = crate::clean_display_title(raw_banner, "COLOSSEUM DUEL");
        let strip_h = 34.0_f32;
        let strip_y = 156.0_f32;
        let strip_x = SHORTS_HUD_MARGIN_X;
        let strip_w = w - SHORTS_HUD_MARGIN_X * 2.0;
        if is_colosseum {
            mesh.push_screen_rect(
                cam,
                strip_x + 3.0,
                strip_y + 3.0,
                strip_w,
                strip_h,
                PARCHMENT_SHADOW,
            );
            mesh.push_screen_rect(
                cam,
                strip_x - 2.0,
                strip_y - 2.0,
                strip_w + 4.0,
                strip_h + 4.0,
                GOLD_ACCENT,
            );
            mesh.push_screen_rect(cam, strip_x, strip_y, strip_w, strip_h, BG_SANDSTONE_DARK);
        } else {
            mesh.push_screen_rect(cam, strip_x, strip_y, strip_w, strip_h, SURFACE_ELEVATED);
        }
        let b_px = MeshBuilder::fit_screen_text_size(banner_text, strip_w - 28.0, 2.3);
        mesh.push_screen_text_centered(
            cam,
            banner_text,
            w * 0.5,
            strip_y + (strip_h - b_px * 7.0) * 0.5,
            b_px,
            if is_colosseum {
                GOLD_ACCENT
            } else {
                PRIMARY_HOVER
            },
            Some(PARCHMENT_SHADOW),
        );
    }

    // 1. Matchup header (y = 204..=256), auto-scaled to fit cleanly within horizontal safe margins.
    let header_title = build_matchup_title(contestant_map, snapshot);
    let char_count = header_title.chars().count().max(1) as f32;
    let max_title_w = w - SHORTS_HUD_MARGIN_X * 2.0;
    let title_px = (max_title_w / (char_count * 6.0)).clamp(3.2, 6.2);
    let title_y = 204.0 + (52.0 - title_px * 7.0).max(0.0) * 0.5;
    if is_colosseum {
        mesh.push_screen_text_centered(
            cam,
            &header_title,
            w * 0.5 + 2.5,
            title_y + 2.5,
            title_px,
            PARCHMENT_SHADOW,
            None,
        );
    }
    mesh.push_screen_text_centered(
        cam,
        &header_title,
        w * 0.5,
        title_y,
        title_px,
        if is_colosseum {
            GOLD_ACCENT
        } else {
            PRIMARY_HOVER
        },
        Some(if is_colosseum {
            PARCHMENT_SHADOW
        } else {
            ARENA_INK_OUTLINE
        }),
    );

    // 2. Side-by-side contestant HUD cards (Parchment Ivory in Colosseum, dark slate in Dark).
    let any_ultimate_enabled = snapshot.bodies.iter().any(|b| b.ultimate_enabled);
    let bodies = ordered_hud_bodies(snapshot, contestant_map);
    let orb_palettes = resolve_scene_orb_palettes(snapshot, contestant_map);
    let count = bodies.len().max(1);
    let margin_x = SHORTS_HUD_MARGIN_X;
    let gap = SHORTS_HUD_CARD_GAP;
    let card_w = (w - margin_x * 2.0 - gap * ((count.saturating_sub(1)) as f32)) / (count as f32);
    let (card_y, card_h) = if any_ultimate_enabled {
        (274.0_f32, 172.0_f32)
    } else {
        (286.0_f32, 150.0_f32)
    };

    for (idx, body) in bodies.iter().enumerate() {
        let body = *body;
        let cx = margin_x + (idx as f32) * (card_w + gap);
        let cfg = contestant_map.get(body.id.as_str()).copied();
        let layout = hud_card_layout(cam, cx, card_w, card_y, card_h, idx, count);
        let team_fallback = if layout.align_right {
            HUD_TEAM_RIGHT_CRIMSON
        } else if idx == 0 {
            HUD_TEAM_LEFT_BLUE
        } else {
            PRIMARY
        };
        let accent = orb_palettes
            .get(body.id.as_str())
            .map_or(team_fallback, |p| if is_colosseum { p.hud } else { p.ring });
        let label = cfg.map_or(body.id.as_str(), |c| c.weapon.display_name.as_str());
        let archetype = cfg.map_or(WeaponArchetype::ChargeParry, |c| c.weapon.archetype);

        if is_colosseum {
            draw_parchment_card_frame(
                mesh,
                cam,
                ParchmentFrameSpec {
                    x: cx,
                    y: card_y,
                    w: card_w,
                    h: card_h,
                    outer_ink: 2.0,
                    gold_rim_w: 0.0,
                    trim: 4.0,
                    outer_side_trim: 8.0,
                    outer_side_right: layout.align_right,
                    inner_ink: 1.5,
                    rule_inset: 3.5,
                    rivet_arm: 20.0,
                    rivet_thick: 7.0,
                    rivet_overhang: 2.0,
                    shadow_offset: [4.0, 4.0],
                    trim_color: accent,
                    gold_rim_color: GOLD_ACCENT,
                    alpha: 1.0,
                },
            );
        } else {
            mesh.push_screen_rect(
                cam,
                cx - 2.0,
                card_y - 2.0,
                card_w + 4.0,
                card_h + 4.0,
                BORDER_SUBTLE,
            );
            mesh.push_screen_rect(cam, cx, card_y, card_w, card_h, SURFACE_ELEVATED);
            mesh.push_screen_rect(
                cam,
                layout.accent_x,
                card_y,
                layout.accent_w,
                card_h,
                accent,
            );
        }

        let is_ult_ready_or_active = body.ultimate_enabled
            && (body.ultimate_active_ticks > 0 || body.ultimate_gauge >= 99.5);
        draw_weapon_icon_badge_framed(
            mesh,
            cam,
            layout.badge_x,
            layout.badge_y,
            layout.badge_size,
            archetype,
            accent,
            is_ult_ready_or_active,
            layout.align_right,
            is_colosseum,
        );

        let content_x = layout.content_left;
        let content_right = layout.content_right;
        let content_w = layout.content_w().max(80.0);
        let readout = format_passive_hud_readout(body, cfg, fx);

        // Row 1: Fighter name (left) + right-aligned `DMG <n>` with >= 22px breathing room.
        let dmg_font_size = 2.5_f32;
        let dmg_w = MeshBuilder::screen_text_width(&readout.dmg_label, dmg_font_size);
        let dmg_x = content_right - dmg_w;
        let name_max_w = (dmg_x - content_x - 22.0).max(56.0);
        let unit_name_w = MeshBuilder::screen_text_width(label, 1.0).max(6.0);
        let name_px = (name_max_w / unit_name_w).clamp(1.7, 3.2);
        let row1_y = if any_ultimate_enabled {
            card_y + 16.0
        } else {
            card_y + 18.0
        };
        mesh.push_screen_text(
            cam,
            label,
            content_x,
            row1_y,
            name_px,
            if is_colosseum {
                TEXT_DARK_CHARCOAL
            } else {
                ON_SURFACE
            },
            None,
        );
        mesh.push_screen_text(
            cam,
            &readout.dmg_label,
            dmg_x,
            row1_y + ((name_px - dmg_font_size) * 7.0 * 0.5).max(0.0),
            dmg_font_size,
            if is_colosseum {
                BRONZE_BORDER
            } else {
                ON_SURFACE_MUTED
            },
            None,
        );

        // Row 2: Gold-bordered `[PASSIVE]` mini badge + live passive value.
        let (row2_y, badge_h) = if any_ultimate_enabled {
            (card_y + 50.0, 26.0_f32)
        } else {
            (card_y + 56.0, 28.0_f32)
        };
        let p_label_px = 1.9_f32;
        let p_label_w = MeshBuilder::screen_text_width("PASSIVE", p_label_px);
        let p_pill_w = p_label_w + 16.0;
        if is_colosseum {
            mesh.push_screen_rect(
                cam,
                content_x - 1.5,
                row2_y - 1.5,
                p_pill_w + 3.0,
                badge_h + 3.0,
                HUD_BRONZE_DARK,
            );
            mesh.push_screen_rect_vgrad(
                cam,
                content_x,
                row2_y,
                p_pill_w,
                badge_h,
                HUD_PASSIVE_BG,
                HUD_PASSIVE_BG_SHADE,
            );
            mesh.push_screen_text(
                cam,
                "PASSIVE",
                content_x + 8.0,
                row2_y + (badge_h - p_label_px * 7.0) * 0.5,
                p_label_px,
                TEXT_DARK_CHARCOAL,
                None,
            );
        } else {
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
        }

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
            if is_colosseum {
                TEXT_DARK_CHARCOAL
            } else {
                PRIMARY_HOVER
            },
            None,
        );

        // Row 3: `HP` label + horizontal HP bar.
        let (hp_label_px, bar_y, bar_h, label_col_w) = if any_ultimate_enabled {
            (2.2_f32, card_y + 90.0, 20.0_f32, 56.0_f32)
        } else {
            (2.6_f32, card_y + 104.0, 22.0_f32, 42.0_f32)
        };
        mesh.push_screen_text(
            cam,
            "HP",
            content_x,
            bar_y + (bar_h - hp_label_px * 7.0) * 0.5,
            hp_label_px,
            if is_colosseum {
                TEXT_DARK_CHARCOAL
            } else {
                SUCCESS
            },
            None,
        );
        let bar_x = content_x + label_col_w;
        let bar_w = (content_w - label_col_w).max(40.0);
        let hp_num_px = if any_ultimate_enabled {
            2.1_f32
        } else {
            2.3_f32
        };
        let hp_num_color = if is_colosseum {
            TEXT_DARK_CHARCOAL
        } else {
            ON_SURFACE
        };
        let hp_bar_w = draw_hud_hp_row_readout(
            mesh,
            cam,
            body,
            content_right,
            bar_x,
            bar_y,
            bar_h,
            hp_num_px,
            hp_num_color,
        );
        let hp_ratio = if body.max_hp > 0.0 {
            (body.hp / body.max_hp).clamp(0.0, 1.0)
        } else {
            0.0
        };
        if is_colosseum {
            let (fill_color, highlight_color) = colosseum_hp_bar_colors(body.eliminated, hp_ratio);
            draw_colosseum_gauge_bar(
                mesh,
                cam,
                GaugeBarStyle {
                    x: bar_x,
                    y: bar_y,
                    w: hp_bar_w,
                    h: bar_h,
                    ratio: hp_ratio,
                    fill_color,
                    highlight_color,
                    active_ring: None,
                    leading_sheen: None,
                },
            );
        } else {
            mesh.push_screen_rect(
                cam,
                bar_x - 2.0,
                bar_y - 2.0,
                hp_bar_w + 4.0,
                bar_h + 4.0,
                ARENA_INK_OUTLINE,
            );
            mesh.push_screen_rect(cam, bar_x, bar_y, hp_bar_w, bar_h, NEUTRAL);
            let fill_color = if body.eliminated {
                ERROR
            } else if hp_ratio > 0.60 {
                SUCCESS
            } else if hp_ratio >= 0.30 {
                PRIMARY
            } else {
                ERROR
            };
            mesh.push_screen_rect(cam, bar_x, bar_y, hp_bar_w * hp_ratio, bar_h, fill_color);
        }

        // Row 4: Conditional `ULT` gauge / active countdown drain bar (hidden completely when OFF),
        // paired with a clean two-line effect banner directly beneath the card.
        if body.ultimate_enabled {
            draw_ultimate_bar_row(
                mesh,
                cam,
                body,
                accent,
                content_x,
                bar_x,
                card_y + 124.0,
                bar_w,
                24.0,
                2.2,
                2.0,
                is_colosseum,
            );

            let (headline, effect_label) =
                resolve_active_ultimate_banner_lines(cfg, snapshot, &body.id);
            let banner = ultimate_banner_rect(cam, cx, card_w, idx, count);
            if is_colosseum {
                draw_tournament_ultimate_banner(
                    mesh,
                    cam,
                    banner,
                    &headline,
                    &effect_label,
                    accent,
                    is_ult_ready_or_active,
                    3.2,
                    2.3,
                );
            } else {
                draw_ultimate_banner(
                    mesh,
                    cam,
                    banner,
                    &headline,
                    &effect_label,
                    accent,
                    is_ult_ready_or_active,
                    3.2,
                    2.3,
                );
            }
        }
    }

    // 3. Compact stats plaque directly below the arena (`y = 1404..=1476`, `x = 180..=900`),
    // keeping `x <= 900` clear of YouTube right buttons and `y >= 1498` (22%) clean bottom safe zone.
    let pill_w = 720.0_f32;
    let pill_h = 72.0_f32;
    let pill_x = (w - pill_w) * 0.5;
    let pill_y = 1404.0_f32;
    if is_colosseum {
        draw_parchment_card_frame(
            mesh,
            cam,
            ParchmentFrameSpec {
                x: pill_x,
                y: pill_y,
                w: pill_w,
                h: pill_h,
                outer_ink: 2.0,
                gold_rim_w: 0.0,
                trim: 3.5,
                outer_side_trim: 3.5,
                outer_side_right: false,
                inner_ink: 1.5,
                rule_inset: 4.0,
                rivet_arm: 18.0,
                rivet_thick: 6.5,
                rivet_overhang: 2.0,
                shadow_offset: [4.0, 4.0],
                trim_color: HUD_BRONZE_MID,
                gold_rim_color: GOLD_ACCENT,
                alpha: 1.0,
            },
        );
        draw_stats_metrics_row(
            mesh,
            cam,
            snapshot,
            w * 0.5,
            pill_y + pill_h * 0.5,
            pill_w - 64.0,
            3.6,
            pill_h * 0.50,
            TEXT_DARK_CHARCOAL,
        );
    } else {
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
    }

    // 3.5. Optional opening retention hook callout plaque (e.g. `"PICK YOUR WINNER!"`)
    // placed cleanly at `x ≈ 220..860`, `y ≈ 532..596` beneath Ultimate banners.
    if let Some(overlay) = hook_callout {
        draw_hook_callout_plaque(mesh, cam, theme, overlay, 0.0);
    }

    // 4. KO victory banner centered over the circular arena (`y ≈ 916`), immediately displaying
    // both `KO!` and `<WINNER> WINS!` so the winner reads clearly inside short 1.4s post-KO tails.
    if let Some(banner) = &fx.ko_banner {
        let winner_line = resolve_winner_callout_line(contestant_map, snapshot);
        let banner_h = if winner_line.is_some() {
            180.0_f32
        } else {
            146.0_f32
        };
        let by = cam.screen_center_px[1] - banner_h * 0.5;
        mesh.push_screen_rect(
            cam,
            0.0,
            by,
            w,
            banner_h,
            with_alpha(
                if is_colosseum {
                    PARCHMENT_SHADOW
                } else {
                    ARENA_INK_OUTLINE
                },
                0.86,
            ),
        );
        let ko_rail = if is_colosseum { GOLD_ACCENT } else { PRIMARY };
        mesh.push_screen_rect(cam, 0.0, by, w, 4.0, ko_rail);
        mesh.push_screen_rect(cam, 0.0, by + banner_h - 4.0, w, 4.0, ko_rail);
        if let Some(win_text) = winner_line {
            let ko_px = 10.5_f32;
            mesh.push_screen_text_centered(
                cam,
                banner,
                w * 0.5,
                by + 20.0,
                ko_px,
                if is_colosseum {
                    GOLD_ACCENT
                } else {
                    PRIMARY_HOVER
                },
                Some(ARENA_INK_OUTLINE),
            );
            let win_px = MeshBuilder::fit_screen_text_size(&win_text, w - 120.0, 5.2);
            mesh.push_screen_text_centered(
                cam,
                &win_text,
                w * 0.5,
                by + 112.0 + (46.0 - win_px * 7.0).max(0.0) * 0.5,
                win_px,
                if is_colosseum {
                    TEXT_CREAM_LIGHT
                } else {
                    ON_SURFACE
                },
                Some(ARENA_INK_OUTLINE),
            );
        } else {
            let ko_px = 12.0_f32;
            mesh.push_screen_text_centered(
                cam,
                banner,
                w * 0.5,
                by + (banner_h - ko_px * 7.0) * 0.5,
                ko_px,
                if is_colosseum {
                    GOLD_ACCENT
                } else {
                    PRIMARY_HOVER
                },
                Some(ARENA_INK_OUTLINE),
            );
        }
    }
}

/// Renders the clean widescreen `16:9` HUD (`1920x1080`) with zero arena/HUD overlap.
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::too_many_arguments
)]
fn draw_hud_widescreen_16x9(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    snapshot: &RenderSnapshot,
    fx: &FxState,
    theme: RenderTheme,
    match_banner: Option<&str>,
    hook_callout: Option<HookCalloutOverlay<'_>>,
) {
    let w = cam.width_px;
    let h = cam.height_px;
    let is_tournament = theme == RenderTheme::Colosseum;

    let any_ultimate_enabled = snapshot.bodies.iter().any(|b| b.ultimate_enabled);
    let banner_offset_y = if let Some(raw_banner) = match_banner {
        let banner_text = crate::clean_display_title(raw_banner, "COLOSSEUM TOURNAMENT");
        let strip_h = 36.0_f32;
        mesh.push_screen_rect(cam, 0.0, 0.0, w, strip_h, BG_SANDSTONE_DARK);
        mesh.push_screen_rect(cam, 0.0, strip_h - 3.0, w, 3.0, GOLD_ACCENT);
        let text_px = MeshBuilder::fit_screen_text_size(banner_text, w - 120.0, 2.8);
        mesh.push_screen_text_centered(
            cam,
            banner_text,
            w * 0.5,
            (strip_h - text_px * 7.0) * 0.5,
            text_px,
            GOLD_ACCENT,
            Some(PARCHMENT_SHADOW),
        );
        strip_h
    } else {
        0.0
    };

    // Top HUD header strip (expanded cleanly when any contestant has ultimates enabled).
    let (header_h, card_y, card_h) = if any_ultimate_enabled {
        (114.0_f32, banner_offset_y + 8.0_f32, 98.0_f32)
    } else {
        (96.0_f32, banner_offset_y + 10.0_f32, 74.0_f32)
    };
    if is_tournament {
        mesh.push_screen_rect(
            cam,
            0.0,
            banner_offset_y,
            w,
            header_h,
            with_alpha(BG_SANDSTONE_DARK, 0.88),
        );
        mesh.push_screen_rect(
            cam,
            0.0,
            banner_offset_y + header_h - 2.5,
            w,
            2.5,
            BRONZE_BORDER,
        );
    } else {
        mesh.push_screen_rect(
            cam,
            0.0,
            banner_offset_y,
            w,
            header_h,
            with_alpha(SURFACE_ELEVATED, 0.92),
        );
        mesh.push_screen_rect(
            cam,
            0.0,
            banner_offset_y + header_h - 2.0,
            w,
            2.0,
            BORDER_SUBTLE,
        );
    }

    // Contestant HUD cards in top header (symmetric height in Boss Mode; Row 4 `ULT` hidden when OFF).
    let bodies = ordered_hud_bodies(snapshot, contestant_map);
    let orb_palettes = resolve_scene_orb_palettes(snapshot, contestant_map);
    let count = bodies.len().max(1);
    let pad = WIDESCREEN_HUD_PAD;
    let gap = WIDESCREEN_HUD_CARD_GAP;
    let card_w = (w - pad * 2.0 - gap * ((count.saturating_sub(1)) as f32)) / (count as f32);

    for (idx, body) in bodies.iter().enumerate() {
        let body = *body;
        let cx = pad + (idx as f32) * (card_w + gap);
        let cfg = contestant_map.get(body.id.as_str()).copied();
        let layout = hud_card_layout(cam, cx, card_w, card_y, card_h, idx, count);
        let team_fallback = if layout.align_right {
            HUD_TEAM_RIGHT_CRIMSON
        } else if idx == 0 {
            HUD_TEAM_LEFT_BLUE
        } else {
            PRIMARY
        };
        let accent = orb_palettes
            .get(body.id.as_str())
            .map_or(
                team_fallback,
                |p| if is_tournament { p.hud } else { p.ring },
            );
        let label = cfg.map_or(body.id.as_str(), |c| c.weapon.display_name.as_str());
        let archetype = cfg.map_or(WeaponArchetype::ChargeParry, |c| c.weapon.archetype);

        if is_tournament {
            draw_parchment_card_frame(
                mesh,
                cam,
                ParchmentFrameSpec {
                    x: cx,
                    y: card_y,
                    w: card_w,
                    h: card_h,
                    outer_ink: 1.5,
                    gold_rim_w: 0.0,
                    trim: 2.5,
                    outer_side_trim: 5.5,
                    outer_side_right: layout.align_right,
                    inner_ink: 1.0,
                    rule_inset: 0.0,
                    rivet_arm: 14.0,
                    rivet_thick: 4.5,
                    rivet_overhang: 1.5,
                    shadow_offset: [3.0, 3.0],
                    trim_color: accent,
                    gold_rim_color: GOLD_ACCENT,
                    alpha: 1.0,
                },
            );
        } else {
            mesh.push_screen_rect(cam, cx, card_y, card_w, card_h, SURFACE_PANEL);
            mesh.push_screen_rect(
                cam,
                layout.accent_x,
                card_y,
                layout.accent_w,
                card_h,
                accent,
            );
        }

        let is_ult_ready_or_active = body.ultimate_enabled
            && (body.ultimate_active_ticks > 0 || body.ultimate_gauge >= 99.5);
        draw_weapon_icon_badge_framed(
            mesh,
            cam,
            layout.badge_x,
            layout.badge_y,
            layout.badge_size,
            archetype,
            accent,
            is_ult_ready_or_active,
            layout.align_right,
            is_tournament,
        );

        let content_x = layout.content_left;
        let content_right = layout.content_right;
        let readout = format_passive_hud_readout(body, cfg, fx);

        let name_col = if is_tournament {
            TEXT_DARK_CHARCOAL
        } else {
            ON_SURFACE
        };
        let dmg_col = if is_tournament {
            BRONZE_BORDER
        } else {
            ON_SURFACE_MUTED
        };

        // Row 1: Weapon name (left) + right-aligned `DMG <n>` with >= 18px breathing room.
        let dmg_font_size = 2.1_f32;
        let dmg_w = MeshBuilder::screen_text_width(&readout.dmg_label, dmg_font_size);
        let dmg_x = content_right - dmg_w;
        let name_max_w = (dmg_x - content_x - 18.0).max(56.0);
        let unit_name_w = MeshBuilder::screen_text_width(label, 1.0).max(6.0);
        let name_px = (name_max_w / unit_name_w).clamp(1.6, 2.3);
        let row1_y = if is_tournament {
            card_y + 7.5
        } else {
            card_y + 6.0
        };
        mesh.push_screen_text(cam, label, content_x, row1_y, name_px, name_col, None);
        mesh.push_screen_text(
            cam,
            &readout.dmg_label,
            dmg_x,
            row1_y + ((name_px - dmg_font_size) * 7.0 * 0.5).max(0.0),
            dmg_font_size,
            dmg_col,
            None,
        );

        // Row 2: Gold-bordered `[PASSIVE]` badge + live value.
        let row2_y = card_y + 28.0;
        let p_h = 18.0_f32;
        let p_px = 1.4_f32;
        let p_w = MeshBuilder::screen_text_width("PASSIVE", p_px) + 12.0;
        if is_tournament {
            mesh.push_screen_rect(
                cam,
                content_x - 1.0,
                row2_y - 1.0,
                p_w + 2.0,
                p_h + 2.0,
                HUD_BRONZE_DARK,
            );
            mesh.push_screen_rect_vgrad(
                cam,
                content_x,
                row2_y,
                p_w,
                p_h,
                HUD_PASSIVE_BG,
                HUD_PASSIVE_BG_SHADE,
            );
            mesh.push_screen_text(
                cam,
                "PASSIVE",
                content_x + 6.0,
                row2_y + (p_h - p_px * 7.0) * 0.5,
                p_px,
                TEXT_DARK_CHARCOAL,
                None,
            );
            let val_px = 1.8_f32;
            mesh.push_screen_text(
                cam,
                &readout.passive_value,
                content_x + p_w + 10.0,
                row2_y + (p_h - val_px * 7.0) * 0.5,
                val_px,
                TEXT_DARK_CHARCOAL,
                None,
            );
        } else {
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
        }

        // Row 3: `HP` label + horizontal HP bar.
        let hp_ratio = if body.max_hp > 0.0 {
            (body.hp / body.max_hp).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let bar_y = card_y + 54.0;
        let bar_h = 12.0_f32;
        let hp_px = 1.6_f32;
        let label_col_w = if any_ultimate_enabled {
            40.0_f32
        } else {
            28.0_f32
        };
        let hp_label_col = if is_tournament {
            TEXT_DARK_CHARCOAL
        } else {
            SUCCESS
        };
        mesh.push_screen_text(
            cam,
            "HP",
            content_x,
            bar_y + (bar_h - hp_px * 7.0) * 0.5,
            hp_px,
            hp_label_col,
            None,
        );
        let bar_x = content_x + label_col_w;
        let bar_w = (content_right - bar_x).max(20.0);
        let hp_bar_w = draw_hud_hp_row_readout(
            mesh,
            cam,
            body,
            content_right,
            bar_x,
            bar_y,
            bar_h,
            hp_px,
            name_col,
        );

        if is_tournament {
            let (fill_color, highlight_color) = colosseum_hp_bar_colors(body.eliminated, hp_ratio);
            draw_colosseum_gauge_bar(
                mesh,
                cam,
                GaugeBarStyle {
                    x: bar_x,
                    y: bar_y,
                    w: hp_bar_w,
                    h: bar_h,
                    ratio: hp_ratio,
                    fill_color,
                    highlight_color,
                    active_ring: None,
                    leading_sheen: None,
                },
            );
        } else {
            mesh.push_screen_rect(cam, bar_x, bar_y, hp_bar_w, bar_h, NEUTRAL);
            let fill_color = if body.eliminated {
                ERROR
            } else if hp_ratio > 0.60 {
                SUCCESS
            } else if hp_ratio >= 0.30 {
                PRIMARY
            } else {
                ERROR
            };
            mesh.push_screen_rect(cam, bar_x, bar_y, hp_bar_w * hp_ratio, bar_h, fill_color);
        }

        // Row 4: Conditional `ULT` gauge / active countdown drain bar (hidden completely when OFF),
        // paired with a clean thin effect strip tucked in the outer margin below the header.
        if body.ultimate_enabled {
            draw_ultimate_bar_row(
                mesh,
                cam,
                body,
                accent,
                content_x,
                bar_x,
                card_y + 74.0,
                bar_w,
                14.0,
                1.6,
                1.5,
                is_tournament,
            );

            let (headline, effect_label) =
                resolve_active_ultimate_banner_lines(cfg, snapshot, &body.id);
            let mut banner = ultimate_banner_rect(cam, cx, card_w, idx, count);
            banner.y += banner_offset_y;
            if is_tournament {
                draw_tournament_ultimate_banner(
                    mesh,
                    cam,
                    banner,
                    &headline,
                    &effect_label,
                    accent,
                    is_ult_ready_or_active,
                    2.6,
                    2.0,
                );
            } else {
                draw_ultimate_banner(
                    mesh,
                    cam,
                    banner,
                    &headline,
                    &effect_label,
                    accent,
                    is_ult_ready_or_active,
                    2.6,
                    2.0,
                );
            }
        }
    }

    // Bottom footer strip (match timer & total clashes).
    let footer_h = 52.0_f32;
    let fy = h - footer_h;
    if is_tournament {
        mesh.push_screen_rect(
            cam,
            0.0,
            fy,
            w,
            footer_h,
            with_alpha(BG_SANDSTONE_DARK, 0.94),
        );
        mesh.push_screen_rect(cam, 0.0, fy, w, 2.5, HUD_BRONZE_MID);
        let plaque_w = 660.0_f32;
        let plaque_h = 38.0_f32;
        let plaque_x = (w - plaque_w) * 0.5;
        let plaque_y = fy + 8.0;
        draw_parchment_card_frame(
            mesh,
            cam,
            ParchmentFrameSpec {
                x: plaque_x,
                y: plaque_y,
                w: plaque_w,
                h: plaque_h,
                outer_ink: 1.5,
                gold_rim_w: 0.0,
                trim: 2.5,
                outer_side_trim: 2.5,
                outer_side_right: false,
                inner_ink: 1.0,
                rule_inset: 0.0,
                rivet_arm: 12.0,
                rivet_thick: 4.0,
                rivet_overhang: 1.0,
                shadow_offset: [0.0, 0.0],
                trim_color: HUD_BRONZE_MID,
                gold_rim_color: GOLD_ACCENT,
                alpha: 1.0,
            },
        );
        draw_stats_metrics_row(
            mesh,
            cam,
            snapshot,
            w * 0.5,
            plaque_y + plaque_h * 0.5,
            plaque_w - 48.0,
            2.6,
            20.0,
            TEXT_DARK_CHARCOAL,
        );
    } else {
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
    }

    // Optional opening retention hook callout plaque in 16:9.
    if let Some(overlay) = hook_callout {
        draw_hook_callout_plaque(mesh, cam, theme, overlay, banner_offset_y);
    }

    // KO victory banner when match finishes.
    if let Some(banner) = &fx.ko_banner {
        let winner_line = resolve_winner_callout_line(contestant_map, snapshot);
        let banner_h = if winner_line.is_some() {
            156.0_f32
        } else {
            120.0_f32
        };
        let by = (h - banner_h) * 0.5;
        mesh.push_screen_rect(
            cam,
            0.0,
            by,
            w,
            banner_h,
            with_alpha(
                if is_tournament {
                    PARCHMENT_SHADOW
                } else {
                    ARENA_INK_OUTLINE
                },
                0.86,
            ),
        );
        let ko_rail = if is_tournament { GOLD_ACCENT } else { PRIMARY };
        mesh.push_screen_rect(cam, 0.0, by, w, 4.0, ko_rail);
        mesh.push_screen_rect(cam, 0.0, by + banner_h - 4.0, w, 4.0, ko_rail);
        if let Some(win_text) = winner_line {
            let ko_px = 9.0_f32;
            mesh.push_screen_text_centered(
                cam,
                banner,
                w * 0.5,
                by + 16.0,
                ko_px,
                if is_tournament {
                    GOLD_ACCENT
                } else {
                    PRIMARY_HOVER
                },
                Some(ARENA_INK_OUTLINE),
            );
            let win_px = MeshBuilder::fit_screen_text_size(&win_text, w - 160.0, 4.6);
            mesh.push_screen_text_centered(
                cam,
                &win_text,
                w * 0.5,
                by + 96.0 + (40.0 - win_px * 7.0).max(0.0) * 0.5,
                win_px,
                if is_tournament {
                    TEXT_CREAM_LIGHT
                } else {
                    ON_SURFACE
                },
                Some(ARENA_INK_OUTLINE),
            );
        } else {
            let ko_px = 10.0_f32;
            mesh.push_screen_text_centered(
                cam,
                banner,
                w * 0.5,
                by + (banner_h - ko_px * 7.0) * 0.5,
                ko_px,
                if is_tournament {
                    GOLD_ACCENT
                } else {
                    PRIMARY_HOVER
                },
                Some(ARENA_INK_OUTLINE),
            );
        }
    }
}

fn resolve_winner_callout_line(
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    snapshot: &RenderSnapshot,
) -> Option<String> {
    if is_raid_layout_map(contestant_map, snapshot)
        && let Some(winning_team) = snapshot.stats.winning_team
    {
        return Some(if winning_team == BOSS_TEAM_ID {
            String::from("BOSS VICTORY!")
        } else if winning_team == RAIDER_TEAM_ID {
            String::from("RAIDERS WIN!")
        } else {
            format!("TEAM {winning_team} WINS!")
        });
    }
    let winner_id = snapshot.stats.winner_id.as_deref()?;
    let display = contestant_map
        .get(winner_id)
        .map_or(winner_id, |c| c.weapon.display_name.as_str())
        .to_ascii_uppercase();
    Some(format!("{display} WINS!"))
}

/// Renders the centered parchment-gold opening retention hook plaque with fade-out animation.
fn draw_hook_callout_plaque(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    theme: RenderTheme,
    overlay: HookCalloutOverlay<'_>,
    y_offset: f32,
) {
    let text = overlay.text.trim();
    if text.is_empty() {
        return;
    }
    let alpha = hook_callout_alpha(overlay.output_t_secs, overlay.duration_secs);
    if alpha <= 0.001 {
        return;
    }

    let [x, base_y, w, h] = hook_callout_rect(cam);
    let y = base_y + y_offset;
    let is_colosseum = theme == RenderTheme::Colosseum;

    // 1. Offset 2D drop shadow + outer dark ink rim + hammered gold/bronze aged parchment plaque.
    if is_colosseum {
        draw_parchment_card_frame(
            mesh,
            cam,
            ParchmentFrameSpec {
                x,
                y,
                w,
                h,
                outer_ink: 3.0,
                gold_rim_w: 3.0,
                trim: 1.5,
                outer_side_trim: 1.5,
                outer_side_right: false,
                inner_ink: 1.0,
                rule_inset: 4.0,
                rivet_arm: 16.0,
                rivet_thick: 5.5,
                rivet_overhang: 0.0,
                shadow_offset: [5.0, 6.0],
                trim_color: HUD_BRONZE_DARK,
                gold_rim_color: GOLD_ACCENT,
                alpha,
            },
        );
    } else {
        mesh.push_screen_rect(
            cam,
            x + 5.0,
            y + 6.0,
            w,
            h,
            with_alpha(ARENA_INK_OUTLINE, 0.82 * alpha),
        );
        mesh.push_screen_rect(
            cam,
            x - 6.0,
            y - 6.0,
            w + 12.0,
            h + 12.0,
            with_alpha(ARENA_INK_OUTLINE, alpha),
        );
        mesh.push_screen_rect(
            cam,
            x - 4.0,
            y - 4.0,
            w + 8.0,
            h + 8.0,
            with_alpha(GOLD_ACCENT, alpha),
        );
        mesh.push_screen_rect(cam, x, y, w, h, with_alpha(SURFACE_ELEVATED, alpha));
    }

    // 2. Large bold centered hook text fitted cleanly within the wide plaque.
    let max_px = match cam.aspect {
        crate::AspectRatio::Vertical9x16 => 5.4_f32,
        crate::AspectRatio::Widescreen16x9 => 4.2_f32,
    };
    let text_px = MeshBuilder::fit_screen_text_size(text, w - 48.0, max_px);
    if text_px <= 0.0 {
        return;
    }
    let text_y = y + (h - text_px * 7.0) * 0.5;
    if is_colosseum {
        // Bold dark charcoal ink over Parchment Ivory (slight stroke thickening for mobile punch).
        let ink = with_alpha(TEXT_DARK_CHARCOAL, alpha);
        mesh.push_screen_text_centered_with_pad(
            cam,
            text,
            x + w * 0.5,
            text_y,
            text_px,
            ink,
            ink,
            0.65,
        );
    } else {
        mesh.push_screen_text_centered_with_pad(
            cam,
            text,
            x + w * 0.5,
            text_y,
            text_px,
            with_alpha(ON_SURFACE, alpha),
            with_alpha(ARENA_INK_OUTLINE, alpha),
            1.4,
        );
    }
}

/// Warm aged-parchment variant of the two-line Ultimate banner for `RenderTheme::Colosseum`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn draw_tournament_ultimate_banner(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    rect: UltimateBannerRect,
    headline: &str,
    effect: &str,
    accent: LinearColor,
    is_highlighted: bool,
    headline_max_px: f32,
    effect_max_px: f32,
) {
    let UltimateBannerRect {
        x,
        y,
        w,
        h,
        align_right,
    } = rect;
    if w <= 0.0 || h <= 0.0 {
        return;
    }

    // Strictly inset inside `rect` so the bottom ink rim stays at exact `y + h` (e.g. `y <= 512.0`
    // in 9:16), preserving the full 30 px clearance above the ChamferedSquare flat top wall.
    let bevel_color = if is_highlighted {
        GOLD_ACCENT
    } else {
        HUD_BRONZE_MID
    };
    mesh.push_screen_rect(cam, x, y, w, h, ARENA_INK_OUTLINE);
    mesh.push_screen_rect(cam, x + 2.0, y + 2.0, w - 4.0, h - 4.0, bevel_color);
    if !is_highlighted {
        mesh.push_screen_rect(cam, x + 2.0, y + 2.0, w - 4.0, 1.5, HUD_BRONZE_LIGHT);
        mesh.push_screen_rect(cam, x + 2.0, y + h - 3.5, w - 4.0, 1.5, HUD_BRONZE_DARK);
    }
    mesh.push_screen_rect(cam, x + 4.5, y + 4.5, w - 9.0, h - 9.0, ARENA_INK_OUTLINE);

    let px = x + 5.5;
    let py = y + 5.5;
    let pw = (w - 11.0).max(4.0);
    let ph = (h - 11.0).max(4.0);
    mesh.push_screen_rect_vgrad(
        cam,
        px,
        py,
        pw,
        ph,
        HUD_PARCHMENT_LIGHT,
        HUD_PARCHMENT_SHADE,
    );
    mesh.push_screen_rect(
        cam,
        px,
        py + ph - 3.0,
        pw,
        3.0,
        with_alpha(HUD_BRONZE_DARK, 0.16),
    );

    let accent_w = 5.0_f32;
    let accent_x = if align_right { px + pw - accent_w } else { px };
    mesh.push_screen_rect(cam, accent_x, py, accent_w, ph, accent);

    let pad_inner = 9.0_f32;
    let text_left = if align_right {
        px + pad_inner
    } else {
        px + accent_w + pad_inner
    };
    let text_right = if align_right {
        px + pw - accent_w - pad_inner
    } else {
        px + pw - pad_inner
    };
    let text_area_w = (text_right - text_left).max(20.0);

    let mut headline_px = MeshBuilder::fit_screen_text_size(headline, text_area_w, headline_max_px);
    let mut effect_px = MeshBuilder::fit_screen_text_size(effect, text_area_w, effect_max_px)
        .min(headline_px * 0.82);
    if headline_px <= 0.0 || effect_px <= 0.0 {
        return;
    }

    let mut gap_y = if h <= 46.0 { 3.0_f32 } else { 4.0_f32 };
    let max_text_h = (ph - 4.0).max(8.0);
    let raw_h = headline_px * 7.0 + gap_y + effect_px * 7.0;
    if raw_h > max_text_h {
        let v_scale = max_text_h / raw_h;
        headline_px *= v_scale;
        effect_px *= v_scale;
        gap_y *= v_scale;
    }
    let block_h = headline_px * 7.0 + gap_y + effect_px * 7.0;
    let top_y = py + (ph - block_h) * 0.5;
    let headline_w = MeshBuilder::screen_text_width(headline, headline_px);
    let effect_w = MeshBuilder::screen_text_width(effect, effect_px);
    let name_start_x = if align_right {
        text_right - headline_w
    } else {
        text_left
    };
    let effect_start_x = if align_right {
        text_right - effect_w
    } else {
        text_left
    };

    mesh.push_screen_text(
        cam,
        headline,
        name_start_x,
        top_y,
        headline_px,
        TEXT_DARK_CHARCOAL,
        None,
    );
    mesh.push_screen_text(
        cam,
        effect,
        effect_start_x,
        top_y + headline_px * 7.0 + gap_y,
        effect_px,
        BRONZE_BORDER,
        None,
    );
}

/// Draws a weapon icon badge with a flat 2D contestant-colored backing aura and subtle frame.
/// When `is_ult_highlighted` is true (`ACTIVE` or `READY`), reinforces the frame with `#F2B84B` + accent.
/// `mirror_x` horizontally reflects the weapon silhouette for mirrored right-hand cards.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn draw_weapon_icon_badge_framed(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    badge_x: f32,
    badge_y: f32,
    badge_size: f32,
    archetype: WeaponArchetype,
    accent: LinearColor,
    is_ult_highlighted: bool,
    mirror_x: bool,
    is_colosseum: bool,
) {
    let center = [badge_x + badge_size * 0.5, badge_y + badge_size * 0.5];
    let diamond_half = badge_size * 0.30;
    if is_colosseum {
        // Recessed bronze/iron inset emblem badge with team-tinted well.
        mesh.push_screen_rect(
            cam,
            badge_x - 3.0,
            badge_y - 3.0,
            badge_size + 6.0,
            badge_size + 6.0,
            ARENA_INK_OUTLINE,
        );
        mesh.push_screen_rect(
            cam,
            badge_x - 1.5,
            badge_y - 1.5,
            badge_size + 3.0,
            badge_size + 3.0,
            if is_ult_highlighted {
                ARENA_IMPACT_SPARK
            } else {
                HUD_BRONZE_MID
            },
        );
        if !is_ult_highlighted {
            mesh.push_screen_rect(
                cam,
                badge_x - 1.5,
                badge_y - 1.5,
                badge_size + 3.0,
                1.5,
                HUD_BRONZE_LIGHT,
            );
            mesh.push_screen_rect(
                cam,
                badge_x - 1.5,
                badge_y + badge_size,
                badge_size + 3.0,
                1.5,
                HUD_BRONZE_DARK,
            );
        }
        mesh.push_screen_rect(
            cam,
            badge_x,
            badge_y,
            badge_size,
            badge_size,
            ARENA_INK_OUTLINE,
        );
        let well_x = badge_x + 1.5;
        let well_y = badge_y + 1.5;
        let well_s = (badge_size - 3.0).max(4.0);
        mesh.push_screen_rect(cam, well_x, well_y, well_s, well_s, PARCHMENT_SHADOW);
        mesh.push_screen_rect(
            cam,
            well_x,
            well_y,
            well_s,
            well_s,
            with_alpha(accent, if is_ult_highlighted { 0.86 } else { 0.72 }),
        );
        mesh.push_screen_rect(
            cam,
            well_x,
            well_y,
            well_s,
            3.0,
            with_alpha(ARENA_INK_OUTLINE, 0.34),
        );
        mesh.push_screen_rect(
            cam,
            well_x,
            well_y + well_s - 1.5,
            well_s,
            1.5,
            with_alpha(TEXT_CREAM_LIGHT, 0.14),
        );
        mesh.push_screen_oriented_rect(
            cam,
            center,
            diamond_half,
            diamond_half,
            FRAC_PI_4,
            with_alpha(
                if is_ult_highlighted {
                    ARENA_IMPACT_SPARK
                } else {
                    HUD_BRONZE_LIGHT
                },
                if is_ult_highlighted { 0.28 } else { 0.14 },
            ),
        );
    } else {
        if is_ult_highlighted {
            mesh.push_screen_rect(
                cam,
                badge_x - 3.0,
                badge_y - 3.0,
                badge_size + 6.0,
                badge_size + 6.0,
                ARENA_IMPACT_SPARK,
            );
            mesh.push_screen_rect(
                cam,
                badge_x - 1.5,
                badge_y - 1.5,
                badge_size + 3.0,
                badge_size + 3.0,
                accent,
            );
        } else {
            mesh.push_screen_rect(
                cam,
                badge_x - 1.5,
                badge_y - 1.5,
                badge_size + 3.0,
                badge_size + 3.0,
                BORDER_SUBTLE,
            );
            mesh.push_screen_rect(
                cam,
                badge_x - 0.5,
                badge_y - 0.5,
                badge_size + 1.0,
                badge_size + 1.0,
                with_alpha(accent, 0.55),
            );
        }
        mesh.push_screen_rect(cam, badge_x, badge_y, badge_size, badge_size, SURFACE_PANEL);

        // Subtle flat 2D contestant-colored backing diamond & inner medallion behind the weapon silhouette.
        mesh.push_screen_oriented_rect(
            cam,
            center,
            diamond_half,
            diamond_half,
            FRAC_PI_4,
            with_alpha(accent, if is_ult_highlighted { 0.34 } else { 0.22 }),
        );
        mesh.push_screen_circle(
            cam,
            center,
            badge_size * 0.27,
            20,
            with_alpha(
                if is_ult_highlighted {
                    ARENA_IMPACT_SPARK
                } else {
                    accent
                },
                if is_ult_highlighted { 0.26 } else { 0.16 },
            ),
        );
    }
    mesh.push_weapon_icon_badge(
        cam, badge_x, badge_y, badge_size, archetype, accent, mirror_x,
    );
}

/// Draws a flat, grounded two-line Ultimate banner beneath a fighter's HUD card.
///
/// Row 1 is the large cream skill name (`#EFE9DC`), Row 2 the smaller forged-amber effect label
/// (`#D99B4E`, brightening to `#F2B84B` when READY/ACTIVE). A thick contestant-accent strip hugs
/// the outer screen edge, while a warm gold frame surrounds the dark-slate box. Both rows are
/// fitted independently so long 8-weapon names never escape the banner.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn draw_ultimate_banner(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    rect: UltimateBannerRect,
    headline: &str,
    effect: &str,
    accent: LinearColor,
    is_highlighted: bool,
    headline_max_px: f32,
    effect_max_px: f32,
) {
    let UltimateBannerRect {
        x,
        y,
        w,
        h,
        align_right,
    } = rect;
    if w <= 0.0 || h <= 0.0 {
        return;
    }

    // Warm forged-gold frame; charging stays a step dimmer than READY/ACTIVE.
    let border_w = if is_highlighted { 3.0_f32 } else { 2.0_f32 };
    let border_color = if is_highlighted {
        ARENA_IMPACT_SPARK
    } else {
        with_alpha(PRIMARY, 0.62)
    };
    mesh.push_screen_rect(
        cam,
        x - border_w,
        y - border_w,
        w + border_w * 2.0,
        h + border_w * 2.0,
        border_color,
    );
    mesh.push_screen_rect(cam, x, y, w, h, SURFACE_ELEVATED);

    // Thick contestant accent strip on the outer screen edge.
    let accent_w = 8.0_f32;
    let accent_x = if align_right { x + w - accent_w } else { x };
    mesh.push_screen_rect(
        cam,
        accent_x,
        y,
        accent_w,
        h,
        if is_highlighted {
            accent
        } else {
            with_alpha(accent, 0.78)
        },
    );

    // Inner text box inset from the accent strip and gold frame.
    let pad_inner = 10.0_f32;
    let text_left = if align_right {
        x + pad_inner
    } else {
        x + accent_w + pad_inner
    };
    let text_right = if align_right {
        x + w - accent_w - pad_inner
    } else {
        x + w - pad_inner
    };
    let text_area_w = (text_right - text_left).max(20.0);

    let headline_px = MeshBuilder::fit_screen_text_size(headline, text_area_w, headline_max_px);
    let effect_px = MeshBuilder::fit_screen_text_size(effect, text_area_w, effect_max_px)
        .min(headline_px * 0.82);
    if headline_px <= 0.0 || effect_px <= 0.0 {
        return;
    }

    let gap_y = 4.0_f32;
    let block_h = headline_px * 7.0 + gap_y + effect_px * 7.0;
    let top_y = y + (h - block_h) * 0.5;

    let headline_w = MeshBuilder::screen_text_width(headline, headline_px);
    let effect_w = MeshBuilder::screen_text_width(effect, effect_px);
    let name_start_x = if align_right {
        text_right - headline_w
    } else {
        text_left
    };
    let effect_start_x = if align_right {
        text_right - effect_w
    } else {
        text_left
    };

    let headline_color = if is_highlighted {
        ARENA_IMPACT_DUST
    } else {
        with_alpha(ARENA_IMPACT_DUST, 0.82)
    };
    let effect_color = if is_highlighted {
        ARENA_IMPACT_SPARK
    } else {
        with_alpha(PRIMARY, 0.82)
    };

    mesh.push_screen_text(
        cam,
        headline,
        name_start_x,
        top_y,
        headline_px,
        headline_color,
        None,
    );
    mesh.push_screen_text(
        cam,
        effect,
        effect_start_x,
        top_y + headline_px * 7.0 + gap_y,
        effect_px,
        effect_color,
        None,
    );
}

/// Renders a right-aligned static `cur/max` integer HP readout flush with `content_right`,
/// reserving a fixed column derived from `max/max` so the HP bar width never shifts as HP drops.
/// Returns the remaining horizontal width available for the HP gauge bar.
#[allow(clippy::too_many_arguments)]
/// Formats `(current_hp, max_hp)` for HUD bars using consistent `.round()` on `max_hp` so
/// Boss Raid Intro/Spotlight cards and in-match HUD always agree (e.g. `1180/1180`), while
/// keeping any living fighter at `>= 1` HP.
#[must_use]
pub fn format_hud_hp_pair(hp: f32, max_hp: f32, eliminated: bool) -> (f32, f32) {
    let max_disp = if max_hp.is_finite() {
        max_hp.round().clamp(0.0, 99_999.0)
    } else {
        0.0
    };
    let cur_disp = if eliminated || !hp.is_finite() || hp <= 0.0 {
        0.0
    } else if max_hp.is_finite() && hp >= max_hp - 0.01 {
        max_disp
    } else {
        hp.ceil().clamp(1.0, max_disp.max(1.0))
    };
    (cur_disp, max_disp)
}

fn resolve_active_ultimate_banner_lines(
    cfg: Option<&ContestantConfig>,
    snapshot: &RenderSnapshot,
    runner_id: &str,
) -> (String, String) {
    if let Some(eff) = snapshot
        .signature_effects
        .iter()
        .find(|e| e.runner_id == runner_id)
    {
        return (
            format!("{}!", eff.kind.display_name().to_ascii_uppercase()),
            eff.kind.hud_label().to_owned(),
        );
    }
    format_ultimate_banner_lines_for_mode(cfg, snapshot.ultimate_mode)
}

#[allow(clippy::too_many_arguments)]
fn draw_hud_hp_row_readout(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    body: &BodySnapshot,
    content_right: f32,
    bar_x: f32,
    bar_y: f32,
    bar_h: f32,
    desired_px: f32,
    text_color: LinearColor,
) -> f32 {
    let (cur_hp, max_hp) = format_hud_hp_pair(body.hp, body.max_hp, body.eliminated);
    let template = format!("{max_hp:.0}/{max_hp:.0}");
    let label = format!("{cur_hp:.0}/{max_hp:.0}");
    let gap = 10.0_f32;
    let total_w = (content_right - bar_x).max(20.0);
    let max_text_w = (total_w - 60.0 - gap).max(24.0);
    let px = MeshBuilder::fit_screen_text_size(&template, max_text_w, desired_px).max(1.2);
    let reserved_w = MeshBuilder::screen_text_width(&template, px);
    let hp_bar_w = (total_w - reserved_w - gap).max(20.0);
    let label_w = MeshBuilder::screen_text_width(&label, px);
    let text_x = content_right - label_w;
    let text_y = bar_y + (bar_h - px * 7.0) * 0.5;
    mesh.push_screen_text(cam, &label, text_x, text_y, px, text_color, None);
    hp_bar_w
}

/// Draws Row 4 `ULT` gauge / active countdown drain bar strictly within `DESIGN.md` tokens.
///
/// - Charging: clean warm Forged Amber (`#D99B4E`) fill bar without cluttered text.
/// - Full (`>= 99.5`): bright amber (`#F2B84B`) full bar with `"READY"` + `#1B1917` outline.
/// - Active (`ultimate_active_ticks > 0`): contestant-accent outer border + `#F2B84B` countdown
///   drain bar (`ultimate_active_ticks / ultimate_duration_ticks`) with `"ACTIVE"` + `#1B1917` outline.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss
)]
fn draw_ultimate_bar_row(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    body: &BodySnapshot,
    accent: LinearColor,
    label_x: f32,
    bar_x: f32,
    bar_y: f32,
    bar_w: f32,
    bar_h: f32,
    label_font_size: f32,
    max_status_font_size: f32,
    is_colosseum: bool,
) {
    let is_active = body.ultimate_active_ticks > 0;
    let is_ready = !is_active && body.ultimate_gauge >= 99.5;
    let label_color = if is_colosseum {
        TEXT_DARK_CHARCOAL
    } else if is_active || is_ready {
        ARENA_IMPACT_SPARK
    } else {
        PRIMARY
    };

    mesh.push_screen_text(
        cam,
        "ULT",
        label_x,
        bar_y + (bar_h - label_font_size * 7.0) * 0.5,
        label_font_size,
        label_color,
        None,
    );

    let fill_ratio = if is_active {
        if body.ultimate_duration_ticks > 0 {
            (body.ultimate_active_ticks as f32 / body.ultimate_duration_ticks as f32)
                .clamp(0.0, 1.0)
        } else {
            1.0
        }
    } else {
        (body.ultimate_gauge / 100.0).clamp(0.0, 1.0)
    };

    if is_colosseum {
        let fill_color = if is_active || is_ready {
            ARENA_IMPACT_SPARK
        } else {
            HUD_ULT_FILL_BASE
        };
        draw_colosseum_gauge_bar(
            mesh,
            cam,
            GaugeBarStyle {
                x: bar_x,
                y: bar_y,
                w: bar_w,
                h: bar_h,
                ratio: fill_ratio,
                fill_color,
                highlight_color: HUD_ULT_HIGHLIGHT,
                active_ring: is_active.then_some(accent),
                leading_sheen: Some(HUD_ULT_TIP_GLOW),
            },
        );
    } else {
        if is_active {
            // Contestant accent outer frame highlighting which fighter owns the active ultimate.
            mesh.push_screen_rect(
                cam,
                bar_x - 3.5,
                bar_y - 3.5,
                bar_w + 7.0,
                bar_h + 7.0,
                accent,
            );
            mesh.push_screen_rect(
                cam,
                bar_x - 1.5,
                bar_y - 1.5,
                bar_w + 3.0,
                bar_h + 3.0,
                ARENA_INK_OUTLINE,
            );
        } else {
            mesh.push_screen_rect(
                cam,
                bar_x - 2.0,
                bar_y - 2.0,
                bar_w + 4.0,
                bar_h + 4.0,
                ARENA_INK_OUTLINE,
            );
        }
        mesh.push_screen_rect(cam, bar_x, bar_y, bar_w, bar_h, NEUTRAL);
        let fill_color = if is_active || is_ready {
            ARENA_IMPACT_SPARK
        } else {
            PRIMARY
        };
        mesh.push_screen_rect(cam, bar_x, bar_y, bar_w * fill_ratio, bar_h, fill_color);
    }

    let status_text = if is_active {
        Some("ACTIVE")
    } else if is_ready {
        Some("READY")
    } else {
        None
    };

    if let Some(bar_text) = status_text {
        let max_text_w = (bar_w - 12.0).max(24.0);
        let unit_w = MeshBuilder::screen_text_width(bar_text, 1.0).max(6.0);
        let fitted_px = (max_text_w / unit_w).clamp(1.0, max_status_font_size);
        let center_x = bar_x + bar_w * 0.5;
        let text_y = bar_y + (bar_h - fitted_px * 7.0) * 0.5;
        let outline_pad = (fitted_px * 0.65).clamp(1.2, 1.9);
        mesh.push_screen_text_centered_with_pad(
            cam,
            bar_text,
            center_x,
            text_y,
            fitted_px,
            ARENA_IMPACT_DUST,
            ARENA_INK_OUTLINE,
            outline_pad,
        );
    }
}

fn build_matchup_title(
    contestant_map: &BTreeMap<&str, &ContestantConfig>,
    snapshot: &RenderSnapshot,
) -> String {
    let ordered = ordered_hud_bodies(snapshot, contestant_map);
    if is_raid_layout_map(contestant_map, snapshot) {
        let boss = ordered
            .iter()
            .copied()
            .find(|b| b.role == FighterRole::RaidBoss || b.team_id == Some(BOSS_TEAM_ID))
            .or_else(|| ordered.first().copied());
        if let Some(boss_body) = boss {
            let boss_name = contestant_map
                .get(boss_body.id.as_str())
                .map_or(boss_body.id.as_str(), |c| c.weapon.display_name.as_str())
                .to_ascii_uppercase();
            let raider_count = ordered
                .iter()
                .filter(|b| b.id != boss_body.id)
                .count()
                .max(1);
            return format!("{boss_name} VS {raider_count} RAIDERS");
        }
    }
    let names: Vec<String> = ordered
        .into_iter()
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

/// Returns the uppercase `LEFT VS RIGHT` matchup title in arena spawn order.
///
/// The left side always names the contestant whose spawn pit sits furthest west, matching
/// the left HUD card and banner; the right side names the eastern contestant.
#[must_use]
pub fn hud_matchup_title(snapshot: &RenderSnapshot, contestants: &[ContestantConfig]) -> String {
    let contestant_map: BTreeMap<&str, &ContestantConfig> =
        contestants.iter().map(|c| (c.id.as_str(), c)).collect();
    build_matchup_title(&contestant_map, snapshot)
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
        WeaponArchetype::ChargeParry => format!("RIPOSTE {}", body.stacks),
        WeaponArchetype::BattleAxe => format!("EXEC {}", body.stacks),
        WeaponArchetype::Spear => {
            let scale_ratio = (body.weapon_scale / initial_scale).clamp(1.0, 9.9);
            format!("REACH {scale_ratio:.1}X")
        }
        WeaponArchetype::Shield => format!("SLAM {}", body.stacks),
        WeaponArchetype::Bow => format!("ARROWS {}", body.stacks),
        WeaponArchetype::Wand => format!("ORBS {}", body.stacks),
    };

    PassiveHudReadout {
        dmg_label,
        passive_value,
    }
}
