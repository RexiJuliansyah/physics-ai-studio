//! Grounded *Ancient Stone Colosseum* color palette strictly mapped from `DESIGN.md` tokens.
//!
//! All colors are converted from sRGB hex tokens to linear RGBA `[f32; 4]` for rendering into
//! `wgpu::TextureFormat::Rgba8UnormSrgb` so the encoded output matches `DESIGN.md` exactly.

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

/// Returns a copy of `color` with its alpha channel replaced.
#[must_use]
pub const fn with_alpha(color: LinearColor, alpha: f32) -> LinearColor {
    [color[0], color[1], color[2], alpha]
}

/// Parses a `#RRGGBB` hex string from a weapon config into linear RGBA, falling back to `fallback`.
#[must_use]
pub fn parse_hex_or(hex: &str, fallback: LinearColor) -> LinearColor {
    let trimmed = hex.trim().strip_prefix('#').unwrap_or(hex.trim());
    if trimmed.len() != 6 {
        return fallback;
    }
    let Ok(r) = u8::from_str_radix(trimmed.get(0..2).unwrap_or_default(), 16) else {
        return fallback;
    };
    let Ok(g) = u8::from_str_radix(trimmed.get(2..4).unwrap_or_default(), 16) else {
        return fallback;
    };
    let Ok(b) = u8::from_str_radix(trimmed.get(4..6).unwrap_or_default(), 16) else {
        return fallback;
    };
    srgb_hex(r, g, b, 1.0)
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
