//! Offscreen cel-shaded WGPU renderer, deterministic SFX synthesizer, and FFmpeg 60 FPS pipeline.
//!
//! All coordinate conversion (`sim-core` meters `+Y` up -> screen pixels `+Y` down) is isolated
//! inside [`camera`], and all colors strictly follow the grounded *Ancient Stone Colosseum*
//! palette in `DESIGN.md`.

pub mod announcer;
pub mod audio;
pub mod audio_diag;
pub mod camera;
pub mod capture;
pub mod cinematic;
pub mod error;
pub mod export;
pub mod fx;
pub mod gpu;
pub mod hitstop;
pub mod mesh;
pub mod palette;
pub mod procedural_sfx;
pub mod raid_scenes;
pub mod scene;
pub mod tournament_scenes;

use sim_core::RenderSnapshot;

pub use announcer::{
    AnnouncerClipRef, AnnouncerSpec, AnnouncerTrack, BOSS_RAID_CLIP_IDS, CHAMPION_GAP_SAMPLES,
    CHAMPION_START_SAMPLES, CLUTCH_HP_RATIO_THRESHOLD, GENTLE_TAIL_FADE_OUT_SAMPLES,
    INTRO_GAP_SAMPLES, INTRO_START_SAMPLES, KO_TO_FULL_WINS_GAP_SAMPLES, KO_TO_WINNER_GAP_SAMPLES,
    MatchIntroAnnouncer, MatchKoAnnouncer, PHASE_TWO_MINI_KO_CLEARANCE_SAMPLES,
    PHASE_TWO_SAFE_GAP_SAMPLES, SHORT_TAIL_FADE_OUT_SAMPLES, SPOTLIGHT_ROUND_GAP_SAMPLES,
    TAIL_FADE_OUT_SAMPLES, TournamentIntroSpec, WINNER_TO_WINS_GAP_SAMPLES,
    opening_callout_clip_id, raid_wave_clip_id, round_clip_fallback, schedule_tournament_intro,
};
pub use audio::{
    AUDIO_SAMPLE_RATE, AudioTrack, BGM_DUCK_ATTACK_SAMPLES, BGM_DUCK_GAIN_DB,
    BGM_DUCK_RELEASE_SAMPLES, BgmAutoDucker, HEAVY_CRIT_DAMAGE, SAMPLES_PER_TICK, SfxCue,
    SfxPreview, apply_bgm_auto_ducking, render_sfx_preview,
};
pub use camera::{Camera2D, HudClearance, RAID_9X16_CLEARANCE, RAID_16X9_CLEARANCE};
pub use cinematic::{
    ArenaInteriorBounds, BODY_GLIDE_FRAMES, DEFAULT_FOLLOW_THROUGH_FRAMES, SHATTER_RAMP_FRAMES,
    WinnerFollowThrough, interpolate_snapshot, shortest_arc_delta, slowmo_zoom_at,
};
pub use error::RenderError;
pub use export::{
    DEFAULT_ANNOUNCER_DB, DEFAULT_ANNOUNCER_POST_KO_TICKS, DEFAULT_BGM_DB, DEFAULT_BGM_START_SECS,
    DEFAULT_BGM_VOLUME, DEFAULT_POST_KO_TICKS, DEFAULT_SFX_DB, ExportOptions, ExportSummary,
    PreparedAudioDiagnostic, PreviewFrameObserver, PreviewRenderOptions, PreviewViewMode,
    ProbedSyncedMp4, ProbedVideoStream, SHORT_TAIL_FADE_OUT_SECS, SceneAudioOptions,
    SceneExportSummary, compute_pre_contact_start_tick, compute_short_tail_fade_secs,
    concat_segments_to_mp4, export_custom_scene_to_mp4, export_match_to_mp4,
    export_match_to_mp4_observed, export_match_to_mp4_with_renderer, export_vfx_preview,
    mux_video_copy_with_audio_wav, prepare_audio_diagnostic, probe_media_av_duration_secs,
    probe_media_duration_secs, probe_silent_video_integrity, resolve_effective_intro_announcer,
};
pub use fx::{FxState, OrbJitterState};
pub use gpu::{OffscreenRenderer, align_to_copy_row};
pub use hitstop::{
    ExpandedTimeline, HitstopPlanEntry, HitstopStats, HitstopTier, HitstopTrigger,
    ImpactFeelConfig, KO_HITSTOP_FRAMES, KO_SLOWMO_FRAMES_PER_TICK, KO_SLOWMO_LEAD_TICKS,
    KO_SLOWMO_PEAK_ZOOM, MINI_KO_HITSTOP_FRAMES, build_expanded_timeline, classify_tick_hitstop,
    plan_match_hitstop,
};
pub use palette::{
    IMPACT_FLASH_IVORY, ORB_CORE_BLACK, OrbPalette, RAIDER_SQUAD_1V1_IRON_STEEL,
    RAIDER_SQUAD_1V2_COBALT, RAIDER_SQUAD_1V3_EMERALD, RAIDER_SQUAD_1V4_AMETHYST,
    RAIDER_SQUAD_1V5_OCHRE, RAIDER_SQUAD_1V6_CRIMSON_SLATE, orb_palette_for_weapon,
    orb_palette_from_hex, orb_palette_hue_deg, raider_squad_palette_for_boss,
    raider_squad_palette_for_boss_with_override, resolve_contestant_orb_palettes,
    resolve_fighter_orb_palette, starter_orb_palette_table,
};
pub use procedural_sfx::{MasterBus, SfxKind, SfxParams};
pub use raid_scenes::{
    RAID_FINALE_FRAMES, RAID_INTRO_FRAMES, RAID_SPOTLIGHT_BASE_FRAMES,
    RAID_SPOTLIGHT_TAIL_PAD_FRAMES, RAID_TRANSITION_FRAMES, RaidFinaleSceneSpec,
    RaidIntroSceneSpec, RaidIntroViewModel, RaidIntroWaveLayout, RaidSpotlightSceneSpec,
    RaidTransitionSceneSpec, build_raid_finale_scene_mesh, build_raid_intro_scene_mesh,
    build_raid_intro_view_model, build_raid_spotlight_scene_mesh, build_raid_transition_scene_mesh,
    export_raid_finale_scene_to_mp4, export_raid_finale_scene_to_mp4_with_frames,
    export_raid_intro_scene_to_mp4, export_raid_intro_scene_to_mp4_with_frames,
    export_raid_spotlight_scene_to_mp4, export_raid_spotlight_scene_to_mp4_with_frames,
    export_raid_transition_scene_to_mp4, export_raid_transition_scene_to_mp4_with_frames,
    format_raider_grouped_entries, format_raider_grouped_roster_lines,
    format_raider_individual_labels, resolve_raid_finale_frames, resolve_raid_intro_frames,
    resolve_raid_spotlight_frames,
};
pub use scene::{
    DEFAULT_HOOK_CALLOUT_DURATION_SECS, DiagnosticLayerMode, HOOK_CALLOUT_FADE_OUT_SECS,
    HookCalloutOverlay, PreviewSelection, format_hud_hp_pair, hook_callout_alpha,
    hook_callout_rect, is_raid_layout,
};
pub use tournament_scenes::{
    BRACKET_INTRO_FRAMES, BRACKET_TRANSITION_FRAMES, BracketSceneMode, BracketSceneSpec,
    CHAMPION_PODIUM_FRAMES, ChampionSceneSpec, SPOTLIGHT_BASE_FRAMES, SPOTLIGHT_TAIL_PAD_FRAMES,
    SpotlightSceneSpec, TOURNAMENT_CHAMPION_BGM_START_SECS, TOURNAMENT_INTRO_BGM_START_SECS,
    TOURNAMENT_MATCH_BGM_START_SECS, TOURNAMENT_SPOTLIGHT_BGM_START_SECS,
    TOURNAMENT_TRANSITION_BGM_START_SECS, build_bracket_scene_mesh, build_champion_scene_mesh,
    build_spotlight_scene_mesh, export_bracket_scene_to_mp4,
    export_bracket_scene_to_mp4_with_frames, export_champion_scene_to_mp4,
    export_champion_scene_to_mp4_with_frames, export_spotlight_scene_to_mp4,
    export_spotlight_scene_to_mp4_with_frames, resolve_spotlight_frames,
};

/// Supported output video aspect ratios (60 FPS MP4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AspectRatio {
    /// Standard widescreen 16:9 (`1920x1080`).
    Widescreen16x9,
    /// Vertical Shorts format (`1080x1920`).
    Vertical9x16,
}

impl AspectRatio {
    /// Parses a CLI aspect ratio string (`"16:9"` or `"9:16"`).
    ///
    /// # Errors
    /// Returns [`RenderError::InvalidConfig`] for unsupported aspect strings.
    pub fn parse_str(value: &str) -> Result<Self, RenderError> {
        match value.trim() {
            "16:9" | "16x9" | "widescreen" => Ok(Self::Widescreen16x9),
            "9:16" | "9x16" | "shorts" | "vertical" => Ok(Self::Vertical9x16),
            other => Err(RenderError::InvalidConfig {
                field: "aspect",
                reason: format!("unsupported aspect ratio `{other}` (expected `16:9` or `9:16`)"),
            }),
        }
    }
}

/// Visual theme for offscreen scene rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderTheme {
    /// Warm Sandstone Colosseum + Parchment Ivory cards (default for 9:16 Shorts & 16:9 Tournament).
    Colosseum,
    /// Legacy dark studio slate theme (`#16191E` / `#1E2229`) for fallback and regression testing.
    Dark,
}

impl RenderTheme {
    /// Returns the default visual theme for a target [`AspectRatio`].
    ///
    /// `Vertical9x16` Shorts default to [`RenderTheme::Colosseum`]; non-tournament `Widescreen16x9`
    /// studio renders default to [`RenderTheme::Dark`] (16:9 Tournament Mode with `match_banner`
    /// automatically upgrades to [`RenderTheme::Colosseum`]).
    #[must_use]
    pub const fn default_for_aspect(aspect: AspectRatio) -> Self {
        match aspect {
            AspectRatio::Vertical9x16 => Self::Colosseum,
            AspectRatio::Widescreen16x9 => Self::Dark,
        }
    }

    /// Parses a CLI theme string (`"colosseum"` or `"dark"`).
    ///
    /// # Errors
    /// Returns [`RenderError::InvalidConfig`] for unsupported theme names.
    pub fn parse_str(value: &str) -> Result<Self, RenderError> {
        match value.trim().to_ascii_lowercase().as_str() {
            "colosseum" | "sandstone" | "warm" => Ok(Self::Colosseum),
            "dark" | "slate" | "legacy" => Ok(Self::Dark),
            other => Err(RenderError::InvalidConfig {
                field: "theme",
                reason: format!("unsupported theme `{other}` (expected `colosseum` or `dark`)"),
            }),
        }
    }
}

/// Configuration for deterministic offscreen rendering and FFmpeg export.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderConfig {
    /// Target video aspect ratio and pixel dimensions.
    pub aspect: AspectRatio,
    /// Fixed output frame rate (locked to `60` FPS).
    pub fps: u32,
    /// Visual presentation theme (`Colosseum` default for 9:16, `Dark` default for 16:9).
    pub theme: RenderTheme,
}

impl RenderConfig {
    /// Creates a new [`RenderConfig`] locked to 60 FPS with the default theme for `aspect`.
    #[must_use]
    pub const fn new(aspect: AspectRatio) -> Self {
        Self {
            aspect,
            fps: 60,
            theme: RenderTheme::default_for_aspect(aspect),
        }
    }

    /// Returns a copy of this configuration with an explicit [`RenderTheme`].
    #[must_use]
    pub const fn with_theme(mut self, theme: RenderTheme) -> Self {
        self.theme = theme;
        self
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

/// Strips a leading `"Season <N>"` prefix (case-insensitive) plus any following separators
/// (`:`, `-`, `|`, `—`, `–`, `·`, `•`, or whitespace) from a display title.
///
/// Leaves titles without a `"Season <digit+>"` prefix untouched (e.g., `"Seasonal Arena Clash"`).
/// Returns an empty slice when the input contains only a `"Season <N>"` label.
#[must_use]
pub fn strip_season_prefix(title: &str) -> &str {
    let trimmed = title.trim();
    let Some(prefix) = trimmed.get(..6) else {
        return trimmed;
    };
    if !prefix.eq_ignore_ascii_case("season") {
        return trimmed;
    }
    let after_kw = &trimmed[6..];
    let after_ws = after_kw.trim_start_matches(|c: char| c.is_ascii_whitespace());
    let digit_end = after_ws.bytes().take_while(u8::is_ascii_digit).count();
    if digit_end == 0 {
        return trimmed;
    }
    let after_digits = &after_ws[digit_end..];
    let is_sep = |c: char| {
        c.is_ascii_whitespace()
            || matches!(
                c,
                ':' | '-' | '|' | '\u{2014}' | '\u{2013}' | '\u{00B7}' | '\u{2022}'
            )
    };
    if let Some(first_after) = after_digits.chars().next()
        && !is_sep(first_after)
    {
        return trimmed;
    }
    after_digits.trim_start_matches(is_sep).trim_end()
}

/// Strips any leading `"Season <N>"` prefix from `title` and falls back to `fallback` when the
/// cleaned title is empty.
#[must_use]
pub fn clean_display_title<'a>(title: &'a str, fallback: &'a str) -> &'a str {
    let cleaned = strip_season_prefix(title);
    if cleaned.is_empty() {
        fallback
    } else {
        cleaned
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_season_prefix_removes_various_separators_cases_and_multidigit_numbers() {
        assert_eq!(
            strip_season_prefix("Season 2 Champion Boss Raid: Executioner Axe"),
            "Champion Boss Raid: Executioner Axe"
        );
        assert_eq!(
            strip_season_prefix("SEASON 2: COLOSSEUM TOURNAMENT"),
            "COLOSSEUM TOURNAMENT"
        );
        assert_eq!(strip_season_prefix("Season 1 - Weapon Duel"), "Weapon Duel");
        assert_eq!(
            strip_season_prefix("season 12 | Grand Colosseum"),
            "Grand Colosseum"
        );
        assert_eq!(
            strip_season_prefix("Season 3 \u{2014} Iron Gauntlet"),
            "Iron Gauntlet"
        );
        assert_eq!(
            strip_season_prefix("Season 4 \u{00B7} Final Clash"),
            "Final Clash"
        );
        assert_eq!(
            strip_season_prefix("  Season 99:   Colosseum Clash  "),
            "Colosseum Clash"
        );
        assert_eq!(strip_season_prefix("Season 2"), "");
        assert_eq!(strip_season_prefix("SEASON 12 - "), "");
        assert_eq!(
            strip_season_prefix("Champion Boss Raid: Executioner Axe"),
            "Champion Boss Raid: Executioner Axe"
        );
        assert_eq!(
            strip_season_prefix("Seasonal Arena Clash"),
            "Seasonal Arena Clash"
        );
    }

    #[test]
    fn clean_display_title_uses_fallback_when_stripped_title_is_empty() {
        assert_eq!(
            clean_display_title("Season 2", "COLOSSEUM TOURNAMENT"),
            "COLOSSEUM TOURNAMENT"
        );
        assert_eq!(
            clean_display_title("   ", "CHAMPION BOSS RAID"),
            "CHAMPION BOSS RAID"
        );
        assert_eq!(
            clean_display_title("Season 2: 8-Weapon Tournament", "COLOSSEUM TOURNAMENT"),
            "8-Weapon Tournament"
        );
    }
}
