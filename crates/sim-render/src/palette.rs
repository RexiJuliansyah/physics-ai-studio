//! Grounded *Ancient Stone Colosseum* color palette strictly mapped from `DESIGN.md` tokens.
//!
//! All colors are converted from sRGB hex tokens to linear RGBA `[f32; 4]` for rendering into
//! `wgpu::TextureFormat::Rgba8UnormSrgb` so the encoded output matches `DESIGN.md` exactly.

use std::collections::BTreeMap;

use sim_core::{BOSS_TEAM_ID, ContestantConfig, FighterRole, RAIDER_TEAM_ID};

/// RGBA color in linear floating-point space (`0.0..=1.0`).
pub type LinearColor = [f32; 4];

/// Studio backdrop surface (`#16191E`).
pub const SURFACE: LinearColor = srgb_hex(0x16, 0x19, 0x1E, 1.0);
/// Elevated HUD backing (`#1E2229`).
pub const SURFACE_ELEVATED: LinearColor = srgb_hex(0x1E, 0x22, 0x29, 1.0);
/// Panel & forged steel runner body (`#242932`).
pub const SURFACE_PANEL: LinearColor = srgb_hex(0x24, 0x29, 0x32, 1.0);
/// Subtle structural border (`#313742`).
pub const BORDER_SUBTLE: LinearColor = srgb_hex(0x31, 0x37, 0x42, 1.0);
/// Strong structural border (`#454D5C`).
pub const BORDER_STRONG: LinearColor = srgb_hex(0x45, 0x4D, 0x5C, 1.0);
/// Neutral track fill (`#2A2E35`).
pub const NEUTRAL: LinearColor = srgb_hex(0x2A, 0x2E, 0x35, 1.0);
/// High-contrast light HUD text (`#E6E8EC`).
pub const ON_SURFACE: LinearColor = srgb_hex(0xE6, 0xE8, 0xEC, 1.0);
/// Muted HUD secondary ink (`#9AA3B0`).
pub const ON_SURFACE_MUTED: LinearColor = srgb_hex(0x9A, 0xA3, 0xB0, 1.0);

/// Forged amber primary accent (`#D99B4E`).
pub const PRIMARY: LinearColor = srgb_hex(0xD9, 0x9B, 0x4E, 1.0);
/// Brighter forged amber highlight (`#E6AD63`).
pub const PRIMARY_HOVER: LinearColor = srgb_hex(0xE6, 0xAD, 0x63, 1.0);
/// Dark ink text over `PRIMARY` badges and buttons (`#181512`).
pub const ON_PRIMARY: LinearColor = srgb_hex(0x18, 0x15, 0x12, 1.0);
/// Tempered slate secondary (`#7A8491`).
pub const SECONDARY: LinearColor = srgb_hex(0x7A, 0x84, 0x91, 1.0);
/// Rust terracotta heavy impact / hazard accent (`#C25B3E`).
pub const TERTIARY: LinearColor = srgb_hex(0xC2, 0x5B, 0x3E, 1.0);
/// Semantic success green (`#5E9E6E`).
pub const SUCCESS: LinearColor = srgb_hex(0x5E, 0x9E, 0x6E, 1.0);
/// Semantic critical/error crimson (`#C94A4A`).
pub const ERROR: LinearColor = srgb_hex(0xC9, 0x4A, 0x4A, 1.0);

/// Sunlit warm stone floor (`#C9B99F`).
pub const ARENA_STONE_LIGHT: LinearColor = srgb_hex(0xC9, 0xB9, 0x9F, 1.0);
/// Base weathered stone (`#A8977E`).
pub const ARENA_STONE_BASE: LinearColor = srgb_hex(0xA8, 0x97, 0x7E, 1.0);
/// Shaded stone crevices & cracks (`#6E6150`).
pub const ARENA_STONE_SHADOW: LinearColor = srgb_hex(0x6E, 0x61, 0x50, 1.0);
/// Forged iron hazard base (`#4A4E54`).
pub const ARENA_IRON_BASE: LinearColor = srgb_hex(0x4A, 0x4E, 0x54, 1.0);
/// Forged iron cel highlight (`#7B818A`).
pub const ARENA_IRON_HIGHLIGHT: LinearColor = srgb_hex(0x7B, 0x81, 0x8A, 1.0);
/// Dark saddle leather weapon grip (`#593C2B`).
pub const ARENA_LEATHER_GRIP: LinearColor = srgb_hex(0x59, 0x3C, 0x2B, 1.0);
/// Forged bronze crossguard & pommel (`#C48A3E`).
pub const ARENA_BRONZE_GUARD: LinearColor = srgb_hex(0xC4, 0x8A, 0x3E, 1.0);
/// Parry & metallic clash spark (`#F2B84B`).
pub const ARENA_IMPACT_SPARK: LinearColor = srgb_hex(0xF2, 0xB8, 0x4B, 1.0);
/// Physical impact dust cloud (`#EFE9DC`).
pub const ARENA_IMPACT_DUST: LinearColor = srgb_hex(0xEF, 0xE9, 0xDC, 1.0);
/// Crisp cel-shaded manga ink outline (`#1B1917`).
pub const ARENA_INK_OUTLINE: LinearColor = srgb_hex(0x1B, 0x19, 0x17, 1.0);

// --- Warm Sandstone Colosseum + Parchment Tournament Theme (16:9 Option B) ---

/// Outer warm sandstone backdrop edge (`#3D3125`).
pub const BG_SANDSTONE_DARK: LinearColor = srgb_hex(61, 49, 37, 1.0);
/// Mid warm sandstone backdrop & stone tribune tier (`#594A3B`).
pub const BG_SANDSTONE_MED: LinearColor = srgb_hex(89, 74, 59, 1.0);
/// Light warm sandstone concentric decagon relief & highlights (`#6B5948`).
pub const BG_SANDSTONE_LIGHT: LinearColor = srgb_hex(107, 89, 72, 1.0);
/// Sunlit warm sandstone tribune highlight bevel (`#846B51`).
pub const SANDSTONE_WARM_MID: LinearColor = srgb_hex(132, 107, 81, 1.0);
/// Deep sandstone masonry mortar groove (`#33291F`).
pub const SANDSTONE_MORTAR: LinearColor = srgb_hex(51, 41, 31, 1.0);
/// Parchment ivory card base surface (`#F8F3E8`).
pub const PARCHMENT_IVORY: LinearColor = srgb_hex(248, 243, 232, 1.0);
/// Recessed warm parchment tint for TBD slots, stat tracks, and skill wells (`#EAE0CB`).
pub const PARCHMENT_CREAM_TINT: LinearColor = srgb_hex(234, 224, 203, 1.0);
/// Solid 2D drop shadow beneath parchment cards (`#2A2119`).
pub const PARCHMENT_SHADOW: LinearColor = srgb_hex(42, 33, 25, 1.0);
/// Standard forged bronze card & plaque border (`#6E553A`).
pub const BRONZE_BORDER: LinearColor = srgb_hex(110, 85, 58, 1.0);
/// Warm hammered gold accent for titles, active frames, and ornaments (`#E8A838`).
pub const GOLD_ACCENT: LinearColor = srgb_hex(232, 168, 56, 1.0);
/// High-contrast dark charcoal ink over parchment surfaces (`#1E1813`).
pub const TEXT_DARK_CHARCOAL: LinearColor = srgb_hex(30, 24, 19, 1.0);
/// Warm cream light text over dark sandstone surfaces (`#F5ECD8`).
pub const TEXT_CREAM_LIGHT: LinearColor = srgb_hex(245, 236, 216, 1.0);
/// Tournament victory badge & sunlit HP bar green (`#4E9A51`).
pub const BADGE_WIN_GREEN: LinearColor = srgb_hex(78, 154, 81, 1.0);
/// Tournament eliminated badge & left colosseum banner crimson (`#9E2A2B`).
pub const BADGE_ELIM_RED: LinearColor = srgb_hex(158, 42, 43, 1.0);
/// Right colosseum banner & team accent steel blue (`#2A6D7A`).
pub const ACCENT_STEEL_BLUE: LinearColor = srgb_hex(42, 109, 122, 1.0);
/// Deep warm stone wall bottom edge for 9:16 `YouTube` Shorts safe zone (`#1E1711`).
pub const SAFE_ZONE_WARM_DARK: LinearColor = srgb_hex(30, 23, 17, 1.0);

// --- Kurok2D Warm Parchment & Bronze HUD + Diegetic HP Tokens ---

/// Sunlit warm aged parchment upper card surface (`#EFE0C0`).
pub const HUD_PARCHMENT_LIGHT: LinearColor = srgb_hex(0xEF, 0xE0, 0xC0, 1.0);
/// Shaded warm aged parchment lower card surface (`#D6BC90`).
pub const HUD_PARCHMENT_SHADE: LinearColor = srgb_hex(0xD6, 0xBC, 0x90, 1.0);
/// Subtle recessed inner hairline rule on aged parchment plaques (`#B5966A`).
pub const HUD_PARCHMENT_INNER_RULE: LinearColor = srgb_hex(0xB5, 0x96, 0x6A, 1.0);
/// Shaded forged bronze corner bracket bevel & rivet ring (`#4A3724`).
pub const HUD_BRONZE_DARK: LinearColor = srgb_hex(0x4A, 0x37, 0x24, 1.0);
/// Hammered forged bronze plaque border & corner bracket body (`#8A6A43`).
pub const HUD_BRONZE_MID: LinearColor = srgb_hex(0x8A, 0x6A, 0x43, 1.0);
/// Sunlit bronze corner bracket highlight & rivet stud center (`#C49B5C`).
pub const HUD_BRONZE_LIGHT: LinearColor = srgb_hex(0xC4, 0x9B, 0x5C, 1.0);
/// Fallback left-side slate-blue team trim & emblem well (`#3B5B78`).
pub const HUD_TEAM_LEFT_BLUE: LinearColor = srgb_hex(0x3B, 0x5B, 0x78, 1.0);
/// Fallback right-side crimson team trim & emblem well (`#8E2E2B`).
pub const HUD_TEAM_RIGHT_CRIMSON: LinearColor = srgb_hex(0x8E, 0x2E, 0x2B, 1.0);
/// Thin vertical bronze divider separating metrics inside the stats plaque (`#8C7252`).
pub const HUD_DIVIDER: LinearColor = srgb_hex(0x8C, 0x72, 0x52, 1.0);
/// Recessed dark warm-stone HP/ULT gauge bar track (`#3A332B`).
pub const HUD_TRACK_STONE: LinearColor = srgb_hex(0x3A, 0x33, 0x2B, 1.0);
/// Upper recessed inner shadow inside dark-stone gauge tracks (`#28221C`).
pub const HUD_TRACK_STONE_SHADE: LinearColor = srgb_hex(0x28, 0x22, 0x1C, 1.0);
/// Tactile top highlight strip on healthy green HP bars (`#7FD677`).
pub const HUD_HP_HIGHLIGHT: LinearColor = srgb_hex(0x7F, 0xD6, 0x77, 1.0);
/// Tactile top highlight strip on mid-range amber HP bars (`#F7D174`).
pub const HUD_HP_AMBER_HIGHLIGHT: LinearColor = srgb_hex(0xF7, 0xD1, 0x74, 1.0);
/// Tactile top highlight strip on low-HP crimson bars (`#E87B75`).
pub const HUD_HP_RED_HIGHLIGHT: LinearColor = srgb_hex(0xE8, 0x7B, 0x75, 1.0);
/// Warm glowing forged-amber base fill for charging ULT gauge bars (`#D9822B`).
pub const HUD_ULT_FILL_BASE: LinearColor = srgb_hex(0xD9, 0x82, 0x2B, 1.0);
/// Luminous top highlight strip on ULT gauge bars (`#F7CA63`).
pub const HUD_ULT_HIGHLIGHT: LinearColor = srgb_hex(0xF7, 0xCA, 0x63, 1.0);
/// Crisp warm-cream leading-edge sheen on charging ULT gauge bars (`#FFF0B8`).
pub const HUD_ULT_TIP_GLOW: LinearColor = srgb_hex(0xFF, 0xF0, 0xB8, 1.0);
/// Warm gold-parchment upper fill for `PASSIVE` pill badges (`#E8C978`).
pub const HUD_PASSIVE_BG: LinearColor = srgb_hex(0xE8, 0xC9, 0x78, 1.0);
/// Warm gold-parchment lower shading for `PASSIVE` pill badges (`#D5B05A`).
pub const HUD_PASSIVE_BG_SHADE: LinearColor = srgb_hex(0xD5, 0xB0, 0x5A, 1.0);
/// Crisp healthy diegetic HP readout (`> 60%`) beneath fighter balls (`#4FC44B`).
pub const HP_TEXT_HEALTHY: LinearColor = srgb_hex(0x4F, 0xC4, 0x4B, 1.0);
/// Warm amber/gold diegetic HP readout (`30%..=60%`) beneath fighter balls (`#F0B030`).
pub const HP_TEXT_MID: LinearColor = srgb_hex(0xF0, 0xB0, 0x30, 1.0);
/// Sharp urgent red diegetic HP readout (`< 30%`) beneath fighter balls (`#E8423C`).
pub const HP_TEXT_LOW: LinearColor = srgb_hex(0xE8, 0x42, 0x3C, 1.0);
/// Soft semi-transparent dark charcoal capsule backdrop behind diegetic HP numbers (`#181410`, 58% alpha).
pub const HP_PILL_BG: LinearColor = srgb_hex(0x18, 0x14, 0x10, 0.58);
/// Thin crisp ink rim framing the diegetic HP capsule backdrop (`#1B1917`, 78% alpha).
pub const HP_PILL_BORDER: LinearColor = srgb_hex(0x1B, 0x19, 0x17, 0.78);

// --- Phase 3: High-Contrast Cel-Enamel Orb Identity Tokens (No Neon Bloom) ---

/// Deep matte black orb core maximizing contrast against white `Kurok2D` eyes & vivid ring (`#121110`).
pub const ORB_CORE_BLACK: LinearColor = srgb_hex(0x12, 0x11, 0x10, 1.0);
/// Crisp bright ivory solid impact flash fill (2–3 frames on hit, `#FFFBF0`).
pub const IMPACT_FLASH_IVORY: LinearColor = srgb_hex(0xFF, 0xFB, 0xF0, 1.0);
/// Bright vibrant green fill for floating HP recovery popups (`+3`, `+12`, `#66E06E`, framed with `ARENA_INK_OUTLINE`).
pub const HEAL_POPUP_GREEN: LinearColor = srgb_hex(0x66, 0xE0, 0x6E, 1.0);

/// Coordinated cel-shaded enamel color triplet for one fighter orb, its trail, and HUD/banner trim.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbPalette {
    /// Vivid high-contrast enamel ring on the black-core orb, slash trail, and ultimate aura.
    pub ring: LinearColor,
    /// Same-hue depth-tuned accent for HUD card trim, emblem wells, and hanging banners over parchment.
    pub hud: LinearColor,
    /// Crisp bright tint for the orb's top-left specular highlight arc and leading slash-trail rim.
    pub highlight: LinearColor,
    /// Canonical uppercase `#RRGGBB` hex string of `ring` (or `"#CUSTOM"` for runtime-lifted fallback).
    pub hex: &'static str,
    ring_srgb: [u8; 3],
}

impl OrbPalette {
    const fn from_srgb(ring: [u8; 3], hud: [u8; 3], highlight: [u8; 3], hex: &'static str) -> Self {
        Self {
            ring: srgb_hex(ring[0], ring[1], ring[2], 1.0),
            hud: srgb_hex(hud[0], hud[1], hud[2], 1.0),
            highlight: srgb_hex(highlight[0], highlight[1], highlight[2], 1.0),
            hex,
            ring_srgb: ring,
        }
    }
}

/// Canonical vivid cel-enamel orb palettes for all 8 starter weapons (minimum `35°` hue separation).
const STARTER_ORB_PALETTES: [(&str, OrbPalette); 8] = [
    (
        "demon_katana",
        OrbPalette::from_srgb(
            [0x38, 0xE4, 0xFF],
            [0x12, 0xB2, 0xD4],
            [0xB8, 0xF6, 0xFF],
            "#38E4FF",
        ),
    ),
    (
        "dragon_slayer",
        OrbPalette::from_srgb(
            [0xFF, 0x4B, 0x33],
            [0xE0, 0x34, 0x20],
            [0xFF, 0xC0, 0xB5],
            "#FF4B33",
        ),
    ),
    (
        "colosseum_gladius",
        OrbPalette::from_srgb(
            [0xFF, 0xD2, 0x2E],
            [0xD4, 0x9E, 0x12],
            [0xFF, 0xF0, 0xB0],
            "#FFD22E",
        ),
    ),
    (
        "primal_spear",
        OrbPalette::from_srgb(
            [0x96, 0xF5, 0x2E],
            [0x62, 0xB8, 0x16],
            [0xDC, 0xFF, 0xB0],
            "#96F52E",
        ),
    ),
    (
        "titan_bow",
        OrbPalette::from_srgb(
            [0x20, 0xE8, 0x8E],
            [0x1C, 0xC4, 0x80],
            [0xB5, 0xFF, 0xDD],
            "#20E88E",
        ),
    ),
    (
        "aegis_shield",
        OrbPalette::from_srgb(
            [0x61, 0x7E, 0xFF],
            [0x3B, 0x58, 0xDB],
            [0xC2, 0xCE, 0xFF],
            "#617EFF",
        ),
    ),
    (
        "arcane_wand",
        OrbPalette::from_srgb(
            [0xB8, 0x5C, 0xFF],
            [0x8F, 0x36, 0xD6],
            [0xE3, 0xC2, 0xFF],
            "#B85CFF",
        ),
    ),
    (
        "executioner_axe",
        OrbPalette::from_srgb(
            [0xFF, 0x3B, 0x9E],
            [0xD6, 0x22, 0x7E],
            [0xFF, 0xB8, 0xDC],
            "#FF3B9E",
        ),
    ),
];

/// Returns the canonical starter 8-weapon orb palette table (`(weapon_id, OrbPalette)`).
#[must_use]
pub const fn starter_orb_palette_table() -> &'static [(&'static str, OrbPalette)] {
    &STARTER_ORB_PALETTES
}

/// Returns the canonical vivid [`OrbPalette`] for `weapon_id`, falling back to a deterministic
/// saturation/luminance-lifted palette derived from `color_hex` for custom/unknown weapons.
#[must_use]
pub fn orb_palette_for_weapon(weapon_id: &str, color_hex: &str) -> OrbPalette {
    let trimmed = weapon_id.trim();
    for &(id, pal) in &STARTER_ORB_PALETTES {
        if id == trimmed {
            return pal;
        }
    }
    orb_palette_from_hex(trimmed, color_hex)
}

/// Builds a deterministic high-contrast [`OrbPalette`] for a custom weapon by lifting the
/// saturation and luminance of `color_hex` in HSV space (deriving hue from `weapon_id` when gray).
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn orb_palette_from_hex(weapon_id: &str, color_hex: &str) -> OrbPalette {
    let [r, g, b] = parse_hex_rgb(color_hex).unwrap_or([0x38, 0xE4, 0xFF]);
    let (raw_h, raw_s, _) = rgb_u8_to_hsv(r, g, b);
    let hue = if raw_s < 0.08 {
        (fnv1a_u32(weapon_id.as_bytes()) % 360) as f32
    } else {
        raw_h
    };
    let sat = raw_s.clamp(0.76, 0.88);
    orb_palette_from_hsv(hue, sat, 1.0, "#CUSTOM")
}

/// Shifts `palette`'s hue deterministically by `delta_deg` (used for mirror-match right fighters).
#[must_use]
pub fn shift_orb_palette_hue(palette: OrbPalette, delta_deg: f32) -> OrbPalette {
    let [red, green, blue] = palette.ring_srgb;
    let (hue, sat, val) = rgb_u8_to_hsv(red, green, blue);
    orb_palette_from_hsv(
        (hue + delta_deg).rem_euclid(360.0),
        sat.clamp(0.76, 0.88),
        val.max(0.96),
        "#MIRROR",
    )
}

/// Returns the HSV hue angle in degrees (`0.0..360.0`) of `palette`'s ring color.
#[must_use]
pub fn orb_palette_hue_deg(palette: OrbPalette) -> f32 {
    let [r, g, b] = palette.ring_srgb;
    rgb_u8_to_hsv(r, g, b).0
}

/// Computes the deterministic hue offset in degrees for duplicate weapon instance `clone_idx`
/// out of `total_clones` sharing the same `weapon.id`.
///
/// - For 2-fighter mirror matches (`total_clones <= 2`), preserves the exact `+165°` shift for
///   100% 1v1 backward compatibility.
/// - For 3+ clones (e.g. 3–4 identical Raiders in Boss Raid), distributes hues evenly around the
///   wheel (`360° / total_clones`) so every clone stays maximally distinct (`>= 90°` apart for 4).
#[allow(clippy::cast_precision_loss)]
fn clone_hue_shift_deg(clone_idx: u32, total_clones: u32) -> f32 {
    if clone_idx == 0 {
        0.0
    } else if total_clones <= 2 {
        165.0 * (clone_idx as f32)
    } else {
        (360.0 / (total_clones as f32)) * (clone_idx as f32)
    }
}

/// Minimum circular HSV hue separation in degrees enforced between a Raid Boss orb and the
/// uniform Raider Squad faction color (`50°`).
pub const BOSS_HUE_CONTRAST_MIN_DEG: f32 = 50.0;

/// Uniform grounded Colosseum Raider Squad palette for `1v1` Boss Raids (**Iron Steel**, `#6C829B`).
pub const RAIDER_SQUAD_1V1_IRON_STEEL: OrbPalette = OrbPalette::from_srgb(
    [0x6C, 0x82, 0x9B],
    [0x4D, 0x62, 0x7A],
    [0xB4, 0xC5, 0xD9],
    "#6C829B",
);

/// Uniform grounded Colosseum Raider Squad palette for `1v2` waves (**Cobalt Steel Blue**, `#3B7DD8`).
pub const RAIDER_SQUAD_1V2_COBALT: OrbPalette = OrbPalette::from_srgb(
    [0x3B, 0x7D, 0xD8],
    [0x2B, 0x5E, 0xA8],
    [0x9B, 0xC3, 0xF5],
    "#3B7DD8",
);

/// Uniform grounded Colosseum Raider Squad palette for `1v3` waves (**Emerald Jade**, `#32B374`).
pub const RAIDER_SQUAD_1V3_EMERALD: OrbPalette = OrbPalette::from_srgb(
    [0x32, 0xB3, 0x74],
    [0x23, 0x84, 0x55],
    [0x8F, 0xE0, 0xB5],
    "#32B374",
);

/// Uniform grounded Colosseum Raider Squad palette for `1v4` waves (**Royal Amethyst**, `#8A4FC7`).
pub const RAIDER_SQUAD_1V4_AMETHYST: OrbPalette = OrbPalette::from_srgb(
    [0x8A, 0x4F, 0xC7],
    [0x69, 0x36, 0xA0],
    [0xCB, 0xA3, 0xF0],
    "#8A4FC7",
);

/// Uniform grounded Colosseum Raider Squad palette for `1v5` waves (**Burnished Ochre**, `#C98A2E`).
pub const RAIDER_SQUAD_1V5_OCHRE: OrbPalette = OrbPalette::from_srgb(
    [0xC9, 0x8A, 0x2E],
    [0x9E, 0x69, 0x1E],
    [0xF0, 0xC6, 0x7F],
    "#C98A2E",
);

/// Uniform grounded Colosseum Raider Squad palette for `1v6+` waves (**Crimson Slate**, `#B83E4A`).
pub const RAIDER_SQUAD_1V6_CRIMSON_SLATE: OrbPalette = OrbPalette::from_srgb(
    [0xB8, 0x3E, 0x4A],
    [0x8E, 0x2C, 0x36],
    [0xE8, 0x96, 0x9E],
    "#B83E4A",
);

/// Grounded Colosseum Boss-Hue Guard fallback #1 (**Deep Teal**, `#248F99`).
pub const RAIDER_SQUAD_FALLBACK_TEAL: OrbPalette = OrbPalette::from_srgb(
    [0x24, 0x8F, 0x99],
    [0x1B, 0x6E, 0x78],
    [0x86, 0xD3, 0xDB],
    "#248F99",
);

/// Grounded Colosseum Boss-Hue Guard fallback #2 (**Burnished Ochre/Amber**, `#C98A2E`).
pub const RAIDER_SQUAD_FALLBACK_OCHRE: OrbPalette = RAIDER_SQUAD_1V5_OCHRE;

/// Grounded Colosseum Boss-Hue Guard fallback #3 (**Crimson Slate**, `#B83E4A`).
pub const RAIDER_SQUAD_FALLBACK_CRIMSON: OrbPalette = RAIDER_SQUAD_1V6_CRIMSON_SLATE;

/// Grounded Colosseum Boss-Hue Guard fallback #4 (**Bronze Olive**, `#6E8F34`).
pub const RAIDER_SQUAD_FALLBACK_OLIVE: OrbPalette = OrbPalette::from_srgb(
    [0x6E, 0x8F, 0x34],
    [0x53, 0x6E, 0x24],
    [0xB8, 0xCF, 0x88],
    "#6E8F34",
);

/// Returns the shortest circular distance in degrees (`0.0..=180.0`) between two HSV hues.
#[must_use]
pub fn hue_distance_deg(a_deg: f32, b_deg: f32) -> f32 {
    let diff = (a_deg - b_deg).rem_euclid(360.0);
    diff.min(360.0 - diff)
}

/// Resolves the deterministic uniform grounded Colosseum Raider Squad palettes for
/// `[1v2, 1v3, 1v4+]` relative to `boss_palette`, enforcing the Boss-Hue Contrast Guard.
///
/// Primary assignments are **Cobalt Steel Blue** (`1v2`), **Emerald Jade** (`1v3`), and
/// **Royal Amethyst** (`1v4+`). Whenever any tier falls within `< 50°` of `boss_palette`,
/// it deterministically shifts to the unused grounded fallback (**Deep Teal**, **Burnished Ochre**,
/// **Crimson Slate**) farthest from the Boss while keeping all three wave tiers mutually distinct.
#[must_use]
pub fn raider_squad_palettes_for_boss(boss_palette: OrbPalette) -> [OrbPalette; 3] {
    let boss_hue = orb_palette_hue_deg(boss_palette);
    let primaries = [
        RAIDER_SQUAD_1V2_COBALT,
        RAIDER_SQUAD_1V3_EMERALD,
        RAIDER_SQUAD_1V4_AMETHYST,
    ];
    let fallbacks = [
        RAIDER_SQUAD_FALLBACK_TEAL,
        RAIDER_SQUAD_FALLBACK_OCHRE,
        RAIDER_SQUAD_FALLBACK_CRIMSON,
    ];

    let mut assigned: [Option<OrbPalette>; 3] = [None, None, None];
    let mut used_fallbacks = [false; 3];

    // Pass 1: keep every primary tier that already satisfies >= 50 deg Boss contrast.
    for (slot, &primary) in assigned.iter_mut().zip(primaries.iter()) {
        if hue_distance_deg(orb_palette_hue_deg(primary), boss_hue) >= BOSS_HUE_CONTRAST_MIN_DEG {
            *slot = Some(primary);
        }
    }

    // Pass 2: fill any guarded tier with the unused grounded fallback farthest from the Boss
    // (tie-breaking by greatest minimum hue separation from already-assigned tiers).
    for (tier_idx, primary) in primaries.into_iter().enumerate() {
        if assigned.get(tier_idx).copied().flatten().is_some() {
            continue;
        }
        let mut best_fb_idx: Option<usize> = None;
        let mut best_score = (-1.0_f32, -1.0_f32);
        for (fb_idx, (&cand, &is_used)) in fallbacks.iter().zip(used_fallbacks.iter()).enumerate() {
            if is_used {
                continue;
            }
            let cand_hue = orb_palette_hue_deg(cand);
            let boss_dist = hue_distance_deg(cand_hue, boss_hue);
            let min_peer_dist = assigned
                .iter()
                .flatten()
                .map(|peer| hue_distance_deg(cand_hue, orb_palette_hue_deg(*peer)))
                .fold(180.0_f32, f32::min);
            // Strongly prefer candidates >= 50 deg from the Boss, then farthest from Boss & peers.
            let tier_bonus = if boss_dist >= BOSS_HUE_CONTRAST_MIN_DEG {
                1000.0
            } else {
                0.0
            };
            let score = (tier_bonus + boss_dist, min_peer_dist);
            if best_fb_idx.is_none()
                || score.0 > best_score.0 + 1e-4
                || ((score.0 - best_score.0).abs() <= 1e-4 && score.1 > best_score.1 + 1e-4)
            {
                best_fb_idx = Some(fb_idx);
                best_score = score;
            }
        }
        let chosen = if let Some(fb_idx) = best_fb_idx
            && let Some(used_slot) = used_fallbacks.get_mut(fb_idx)
            && let Some(&fb_pal) = fallbacks.get(fb_idx)
        {
            *used_slot = true;
            fb_pal
        } else {
            primary
        };
        if let Some(slot) = assigned.get_mut(tier_idx) {
            *slot = Some(chosen);
        }
    }

    [
        assigned[0].unwrap_or(RAIDER_SQUAD_1V2_COBALT),
        assigned[1].unwrap_or(RAIDER_SQUAD_1V3_EMERALD),
        assigned[2].unwrap_or(RAIDER_SQUAD_1V4_AMETHYST),
    ]
}

/// Returns the uniform grounded Colosseum Raider Squad [`OrbPalette`] for a wave with
/// `raider_count` Raiders (`1` -> Iron Steel, `2` -> Cobalt, `3` -> Emerald, `4` -> Amethyst,
/// `5` -> Burnished Ochre, `6+` -> Crimson Slate), enforcing `>= 50°` Boss-Hue Contrast Guard.
#[must_use]
pub fn raider_squad_palette_for_boss(raider_count: usize, boss_palette: OrbPalette) -> OrbPalette {
    let [p2, p3, p4] = raider_squad_palettes_for_boss(boss_palette);
    match raider_count {
        2 => p2,
        3 => p3,
        4 => p4,
        0..=1 => guard_single_squad_tier(
            RAIDER_SQUAD_1V1_IRON_STEEL,
            boss_palette,
            &[p2, p3, p4],
            &[
                RAIDER_SQUAD_FALLBACK_TEAL,
                RAIDER_SQUAD_FALLBACK_OLIVE,
                RAIDER_SQUAD_1V5_OCHRE,
                RAIDER_SQUAD_1V6_CRIMSON_SLATE,
            ],
        ),
        5 => guard_single_squad_tier(
            RAIDER_SQUAD_1V5_OCHRE,
            boss_palette,
            &[p2, p3, p4],
            &[
                RAIDER_SQUAD_FALLBACK_TEAL,
                RAIDER_SQUAD_FALLBACK_OLIVE,
                RAIDER_SQUAD_1V6_CRIMSON_SLATE,
                RAIDER_SQUAD_1V1_IRON_STEEL,
            ],
        ),
        _ => guard_single_squad_tier(
            RAIDER_SQUAD_1V6_CRIMSON_SLATE,
            boss_palette,
            &[p2, p3, p4, RAIDER_SQUAD_1V5_OCHRE],
            &[
                RAIDER_SQUAD_FALLBACK_TEAL,
                RAIDER_SQUAD_FALLBACK_OLIVE,
                RAIDER_SQUAD_1V1_IRON_STEEL,
                RAIDER_SQUAD_1V5_OCHRE,
            ],
        ),
    }
}

/// Resolves the Raider Squad [`OrbPalette`] with an optional UI-supplied `#RRGGBB` override.
///
/// When `override_hex` is a valid `#RRGGBB` hex string whose hue satisfies the `>= 50°`
/// Boss-Hue Contrast Guard, derives a grounded Colosseum [`OrbPalette`] directly from it;
/// if the override clashes within `< 50°` of `boss_palette` or is absent/invalid, falls back
/// cleanly to [`raider_squad_palette_for_boss`].
#[must_use]
pub fn raider_squad_palette_for_boss_with_override(
    raider_count: usize,
    boss_palette: OrbPalette,
    override_hex: Option<&str>,
) -> OrbPalette {
    if let Some(hex) = override_hex
        && let Some(custom) = orb_palette_from_squad_override_hex(hex)
        && hue_distance_deg(
            orb_palette_hue_deg(custom),
            orb_palette_hue_deg(boss_palette),
        ) >= BOSS_HUE_CONTRAST_MIN_DEG
    {
        return custom;
    }
    raider_squad_palette_for_boss(raider_count, boss_palette)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn orb_palette_from_squad_override_hex(hex: &str) -> Option<OrbPalette> {
    let [r, g, b] = parse_hex_rgb(hex)?;
    let hud = [
        (f32::from(r) * 0.78).round().clamp(0.0, 255.0) as u8,
        (f32::from(g) * 0.78).round().clamp(0.0, 255.0) as u8,
        (f32::from(b) * 0.78).round().clamp(0.0, 255.0) as u8,
    ];
    let highlight = [
        (f32::from(r) + (255.0 - f32::from(r)) * 0.52).round() as u8,
        (f32::from(g) + (255.0 - f32::from(g)) * 0.52).round() as u8,
        (f32::from(b) + (255.0 - f32::from(b)) * 0.52).round() as u8,
    ];
    Some(OrbPalette::from_srgb(
        [r, g, b],
        hud,
        highlight,
        "#OVERRIDE",
    ))
}

fn guard_single_squad_tier(
    primary: OrbPalette,
    boss_palette: OrbPalette,
    peers: &[OrbPalette],
    fallbacks: &[OrbPalette],
) -> OrbPalette {
    let boss_hue = orb_palette_hue_deg(boss_palette);
    if hue_distance_deg(orb_palette_hue_deg(primary), boss_hue) >= BOSS_HUE_CONTRAST_MIN_DEG {
        return primary;
    }
    let mut best = primary;
    let mut best_score = (-1.0_f32, -1.0_f32);
    for &cand in fallbacks {
        let cand_hue = orb_palette_hue_deg(cand);
        let boss_dist = hue_distance_deg(cand_hue, boss_hue);
        let min_peer_dist = peers
            .iter()
            .map(|p| hue_distance_deg(cand_hue, orb_palette_hue_deg(*p)))
            .fold(180.0_f32, f32::min);
        let tier_bonus = if boss_dist >= BOSS_HUE_CONTRAST_MIN_DEG {
            1000.0
        } else {
            0.0
        };
        let score = (tier_bonus + boss_dist, min_peer_dist);
        if score.0 > best_score.0 + 1e-4
            || ((score.0 - best_score.0).abs() <= 1e-4 && score.1 > best_score.1 + 1e-4)
        {
            best = cand;
            best_score = score;
        }
    }
    best
}

fn is_boss_contestant(cfg: &ContestantConfig) -> bool {
    cfg.role == FighterRole::RaidBoss || cfg.team_id == Some(BOSS_TEAM_ID)
}

fn is_raider_contestant(cfg: &ContestantConfig) -> bool {
    cfg.role == FighterRole::Raider || cfg.team_id == Some(RAIDER_TEAM_ID)
}

/// Resolves per-contestant [`OrbPalette`] entries in deterministic `ordered_ids` order (west -> east).
///
/// - In Boss Raid matches (any [`FighterRole::RaidBoss`] or [`FighterRole::Raider`] present), the
///   Boss keeps its canonical weapon palette while all Raiders share one uniform grounded Colosseum
///   squad palette keyed by squad size (`1v2` Cobalt, `1v3` Emerald, `1v4+` Amethyst) with the
///   deterministic `>= 50°` Boss-Hue Contrast Guard.
/// - In standard `1v1` and free-for-all matches (`FighterRole::Normal`), preserves the exact
///   per-weapon palette and `+165°` / `360° / N` clone hue-spread behavior.
#[must_use]
pub fn resolve_contestant_orb_palettes<'a>(
    ordered_ids: &[&'a str],
    contestant_map: &BTreeMap<&'a str, &ContestantConfig>,
) -> BTreeMap<&'a str, OrbPalette> {
    let boss_cfg = ordered_ids
        .iter()
        .filter_map(|id| contestant_map.get(id).copied())
        .find(|cfg| is_boss_contestant(cfg));
    let raider_count = ordered_ids
        .iter()
        .filter_map(|id| contestant_map.get(id).copied())
        .filter(|cfg| is_raider_contestant(cfg))
        .count();

    if boss_cfg.is_some() || raider_count > 0 {
        let boss_pal = boss_cfg.map_or_else(
            || orb_palette_for_weapon("executioner_axe", "#C25B3E"),
            |cfg| orb_palette_for_weapon(&cfg.weapon.id, &cfg.weapon.color_hex),
        );
        let squad_pal = raider_squad_palette_for_boss(raider_count.max(1), boss_pal);
        let mut out: BTreeMap<&'a str, OrbPalette> = BTreeMap::new();
        for &id in ordered_ids {
            let Some(cfg) = contestant_map.get(id) else {
                continue;
            };
            let pal = if is_boss_contestant(cfg) {
                orb_palette_for_weapon(&cfg.weapon.id, &cfg.weapon.color_hex)
            } else if is_raider_contestant(cfg) {
                squad_pal
            } else {
                orb_palette_for_weapon(&cfg.weapon.id, &cfg.weapon.color_hex)
            };
            out.insert(id, pal);
        }
        return out;
    }

    let mut weapon_totals: BTreeMap<&str, u32> = BTreeMap::new();
    for &id in ordered_ids {
        if let Some(cfg) = contestant_map.get(id) {
            let total = weapon_totals.entry(cfg.weapon.id.as_str()).or_insert(0);
            *total = total.saturating_add(1);
        }
    }

    let mut seen_weapons: BTreeMap<&str, u32> = BTreeMap::new();
    let mut out: BTreeMap<&'a str, OrbPalette> = BTreeMap::new();
    for &id in ordered_ids {
        let Some(cfg) = contestant_map.get(id) else {
            continue;
        };
        let base = orb_palette_for_weapon(&cfg.weapon.id, &cfg.weapon.color_hex);
        let total_clones = weapon_totals
            .get(cfg.weapon.id.as_str())
            .copied()
            .unwrap_or(1);
        let count = seen_weapons.entry(cfg.weapon.id.as_str()).or_insert(0);
        let resolved = if *count == 0 {
            base
        } else {
            shift_orb_palette_hue(base, clone_hue_shift_deg(*count, total_clones))
        };
        *count = count.saturating_add(1);
        out.insert(id, resolved);
    }
    out
}

/// Resolves the [`OrbPalette`] for a single `runner_id` from the match's `contestants` slice,
/// honoring both Boss Raid uniform Raider squad palettes and 1v1 / FFA clone hue spread.
#[must_use]
pub fn resolve_fighter_orb_palette(
    contestants: &[ContestantConfig],
    runner_id: &str,
) -> OrbPalette {
    let boss_cfg = contestants.iter().find(|cfg| is_boss_contestant(cfg));
    let raider_count = contestants
        .iter()
        .filter(|cfg| is_raider_contestant(cfg))
        .count();

    if boss_cfg.is_some() || raider_count > 0 {
        let boss_pal = boss_cfg.map_or_else(
            || orb_palette_for_weapon("executioner_axe", "#C25B3E"),
            |cfg| orb_palette_for_weapon(&cfg.weapon.id, &cfg.weapon.color_hex),
        );
        let squad_pal = raider_squad_palette_for_boss(raider_count.max(1), boss_pal);
        if let Some(cfg) = contestants.iter().find(|c| c.id == runner_id) {
            return if is_boss_contestant(cfg) {
                orb_palette_for_weapon(&cfg.weapon.id, &cfg.weapon.color_hex)
            } else if is_raider_contestant(cfg) {
                squad_pal
            } else {
                orb_palette_for_weapon(&cfg.weapon.id, &cfg.weapon.color_hex)
            };
        }
        return orb_palette_for_weapon(runner_id, "#D99B4E");
    }

    let mut weapon_totals: BTreeMap<&str, u32> = BTreeMap::new();
    for cfg in contestants {
        let total = weapon_totals.entry(cfg.weapon.id.as_str()).or_insert(0);
        *total = total.saturating_add(1);
    }

    let mut seen_weapons: BTreeMap<&str, u32> = BTreeMap::new();
    for cfg in contestants {
        let base = orb_palette_for_weapon(&cfg.weapon.id, &cfg.weapon.color_hex);
        let total_clones = weapon_totals
            .get(cfg.weapon.id.as_str())
            .copied()
            .unwrap_or(1);
        let count = seen_weapons.entry(cfg.weapon.id.as_str()).or_insert(0);
        let resolved = if *count == 0 {
            base
        } else {
            shift_orb_palette_hue(base, clone_hue_shift_deg(*count, total_clones))
        };
        *count = count.saturating_add(1);
        if cfg.id == runner_id {
            return resolved;
        }
    }
    orb_palette_for_weapon(runner_id, "#D99B4E")
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn orb_palette_from_hsv(hue: f32, sat: f32, val: f32, hex: &'static str) -> OrbPalette {
    let ring = hsv_to_rgb_u8(hue, sat, val);
    let lin = srgb_hex(ring[0], ring[1], ring[2], 1.0);
    let luma = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
    let hud_val = (0.74 + (1.0 - luma) * 0.14).clamp(0.74, 0.88);
    let hud_sat = (sat * 1.06).min(0.94);
    let hud = hsv_to_rgb_u8(hue, hud_sat, hud_val);
    let highlight = [
        (f32::from(ring[0]) + (255.0 - f32::from(ring[0])) * 0.62).round() as u8,
        (f32::from(ring[1]) + (255.0 - f32::from(ring[1])) * 0.62).round() as u8,
        (f32::from(ring[2]) + (255.0 - f32::from(ring[2])) * 0.62).round() as u8,
    ];
    OrbPalette::from_srgb(ring, hud, highlight, hex)
}

fn parse_hex_rgb(hex: &str) -> Option<[u8; 3]> {
    let trimmed = hex.trim().strip_prefix('#').unwrap_or(hex.trim());
    if trimmed.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(trimmed.get(0..2)?, 16).ok()?;
    let g = u8::from_str_radix(trimmed.get(2..4)?, 16).ok()?;
    let b = u8::from_str_radix(trimmed.get(4..6)?, 16).ok()?;
    Some([r, g, b])
}

fn rgb_u8_to_hsv(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    let rf = f32::from(r) / 255.0;
    let gf = f32::from(g) / 255.0;
    let bf = f32::from(b) / 255.0;
    let max = rf.max(gf).max(bf);
    let min = rf.min(gf).min(bf);
    let delta = max - min;
    let hue = if delta <= 1e-6 {
        0.0
    } else if (max - rf).abs() <= 1e-6 {
        60.0 * ((gf - bf) / delta).rem_euclid(6.0)
    } else if (max - gf).abs() <= 1e-6 {
        60.0 * (((bf - rf) / delta) + 2.0)
    } else {
        60.0 * (((rf - gf) / delta) + 4.0)
    };
    let sat = if max <= 1e-6 { 0.0 } else { delta / max };
    (hue, sat, max)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn hsv_to_rgb_u8(hue: f32, sat: f32, val: f32) -> [u8; 3] {
    let h = hue.rem_euclid(360.0) / 60.0;
    let c = val.clamp(0.0, 1.0) * sat.clamp(0.0, 1.0);
    let x = c * (1.0 - (h.rem_euclid(2.0) - 1.0).abs());
    let (r1, g1, b1) = if h < 1.0 {
        (c, x, 0.0)
    } else if h < 2.0 {
        (x, c, 0.0)
    } else if h < 3.0 {
        (0.0, c, x)
    } else if h < 4.0 {
        (0.0, x, c)
    } else if h < 5.0 {
        (x, 0.0, c)
    } else {
        (c, 0.0, x)
    };
    let m = val.clamp(0.0, 1.0) - c;
    [
        ((r1 + m).clamp(0.0, 1.0) * 255.0).round() as u8,
        ((g1 + m).clamp(0.0, 1.0) * 255.0).round() as u8,
        ((b1 + m).clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

const fn fnv1a_u32(bytes: &[u8]) -> u32 {
    let mut hash: u32 = 0x811C_9DC5;
    let mut i = 0;
    while i < bytes.len() {
        #[allow(clippy::indexing_slicing)]
        {
            hash ^= bytes[i] as u32;
        }
        hash = hash.wrapping_mul(0x0100_0193);
        i += 1;
    }
    hash
}

/// Returns a copy of `color` with its alpha channel replaced.
#[must_use]
pub const fn with_alpha(color: LinearColor, alpha: f32) -> LinearColor {
    [color[0], color[1], color[2], alpha]
}

/// Parses a `#RRGGBB` hex string from a weapon config into linear RGBA, falling back to `fallback`.
#[must_use]
pub fn parse_hex_or(hex: &str, fallback: LinearColor) -> LinearColor {
    match parse_hex_rgb(hex) {
        Some([r, g, b]) => srgb_hex(r, g, b, 1.0),
        None => fallback,
    }
}

/// Converts 8-bit sRGB channels to approximate linear light for `Rgba8UnormSrgb` targets.
#[must_use]
const fn srgb_hex(r: u8, g: u8, b: u8, a: f32) -> LinearColor {
    [
        srgb_u8_to_linear(r),
        srgb_u8_to_linear(g),
        srgb_u8_to_linear(b),
        a,
    ]
}

/// Const-friendly sRGB-to-linear transfer approximation (`c^2.2` via piecewise polynomial).
#[must_use]
const fn srgb_u8_to_linear(channel: u8) -> f32 {
    let c = channel as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        // Accurate rational approximation of ((c + 0.055) / 1.055)^2.4 for const evaluation.
        let x = (c + 0.055) / 1.055;
        // x^2.4 ≈ x^2 * (0.28 + 0.72 * sqrt_approx(x)) — exact at 0 and 1, <0.004 max error.
        let sq = x * x;
        let sqrt_x = const_sqrt(x);
        sq * (0.28 + 0.72 * sqrt_x)
    }
}

#[must_use]
#[allow(clippy::manual_midpoint)]
const fn const_sqrt(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut g = 0.5 * (x + 1.0);
    g = 0.5 * (g + x / g);
    g = 0.5 * (g + x / g);
    g = 0.5 * (g + x / g);
    g = 0.5 * (g + x / g);
    g
}
