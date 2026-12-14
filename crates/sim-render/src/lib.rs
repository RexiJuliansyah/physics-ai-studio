//! Offscreen cel-shaded WGPU renderer, deterministic SFX synthesizer, and FFmpeg 60 FPS pipeline.
//!
//! All coordinate conversion (`sim-core` meters `+Y` up -> screen pixels `+Y` down) is isolated
//! inside [`camera`], and all colors strictly follow the grounded *Ancient Stone Colosseum*
//! palette in `DESIGN.md`.

pub mod announcer;
pub mod audio;
pub mod camera;
pub mod error;
pub mod export;
pub mod fx;
pub mod gpu;
pub mod mesh;
pub mod palette;
pub mod procedural_sfx;
pub mod scene;
pub mod tournament_scenes;

use sim_core::RenderSnapshot;

pub use announcer::{
    AnnouncerClipRef, AnnouncerSpec, AnnouncerTrack, CHAMPION_GAP_SAMPLES, CHAMPION_START_SAMPLES,
    INTRO_GAP_SAMPLES, INTRO_START_SAMPLES, KO_TO_WINNER_GAP_SAMPLES, MatchIntroAnnouncer,
    SPOTLIGHT_ROUND_GAP_SAMPLES, TAIL_FADE_OUT_SAMPLES, WINNER_TO_WINS_GAP_SAMPLES,
};
pub use audio::{
    AUDIO_SAMPLE_RATE, AudioTrack, HEAVY_CRIT_DAMAGE, SAMPLES_PER_TICK, SfxCue, SfxPreview,
    render_sfx_preview,
};
pub use camera::Camera2D;
pub use error::RenderError;
pub use export::{
    DEFAULT_ANNOUNCER_DB, DEFAULT_ANNOUNCER_POST_KO_TICKS, DEFAULT_BGM_DB, DEFAULT_BGM_START_SECS,
    DEFAULT_BGM_VOLUME, DEFAULT_POST_KO_TICKS, DEFAULT_SFX_DB, ExportOptions, ExportSummary,
    SceneAudioOptions, SceneExportSummary, concat_segments_to_mp4, export_custom_scene_to_mp4,
    export_match_to_mp4, export_match_to_mp4_with_renderer, probe_media_av_duration_secs,
    probe_media_duration_secs,
};
pub use fx::FxState;
pub use gpu::{OffscreenRenderer, align_to_copy_row};
pub use procedural_sfx::{MasterBus, SfxKind, SfxParams};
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
