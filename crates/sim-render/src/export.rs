//! Direct raw `RGBA8` -> `ffmpeg` stdin 60 FPS MP4 exporter with synchronized WAV SFX,
//! optional Colosseum announcer voice-bank, BGM auto-ducking, and `-14 LUFS` loudness mixing.

use std::collections::BTreeMap;
use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use sim_core::{
    BOSS_TEAM_ID, CompiledMatch, ContestantConfig, FIXED_DT, FighterRole, MatchConfig,
    RAIDER_TEAM_ID, SimEvent, SimulationWorld,
};

use crate::announcer::{
    AnnouncerSpec, AnnouncerTrack, GENTLE_TAIL_FADE_OUT_SAMPLES, MatchIntroAnnouncer,
    MatchKoAnnouncer, TAIL_FADE_OUT_SAMPLES,
};
use crate::audio::{AUDIO_SAMPLE_RATE, AudioTrack};
use crate::audio_diag::{AudioBatchContext, AudioMixObserver};
use crate::camera::Camera2D;
use crate::capture::{AudioBatchKind, AudioEventObservation, CaptureObserver, MasteredSfxRoute};
use crate::cinematic::{
    ArenaInteriorBounds, WinnerFollowThrough, interpolate_snapshot, shortest_arc_delta,
    slowmo_zoom_at,
};
use crate::error::RenderError;
use crate::fx::FxState;
use crate::gpu::OffscreenRenderer;
use crate::hitstop::{
    ExpandedTimeline, HitstopStats, HitstopTier, SimTickRecord,
    build_expanded_timeline_from_records, classify_tick_hitstop,
};
use crate::mesh::MeshBuilder;
use crate::scene::{
    DEFAULT_HOOK_CALLOUT_DURATION_SECS, DiagnosticLayerMode, HookCalloutOverlay, PreviewSelection,
    hud_contestant_order, is_raid_layout,
};
use crate::{AspectRatio, RenderConfig, RenderTheme};

/// Default post-KO tail duration in 60 Hz ticks (`1.5 s`).
pub const DEFAULT_POST_KO_TICKS: u64 = 90;
/// Automatic post-KO tail duration in 60 Hz ticks (`3.5 s`) when `--voice-bank` is active,
/// giving the full `"Knockout! [Winner]! Wins!"` callout room to finish cleanly.
pub const DEFAULT_ANNOUNCER_POST_KO_TICKS: u64 = 210;
/// Legacy default linear BGM volume multiplier (`0.0..=1.0`).
pub const DEFAULT_BGM_VOLUME: f32 = 0.25;
/// Default BGM start offset in seconds (`0.0 s`).
pub const DEFAULT_BGM_START_SECS: f32 = 0.0;
/// Default BGM gain in dB (`-17.0 dB` for full orchestra/choir under announcer & parry SFX).
pub const DEFAULT_BGM_DB: f32 = -17.0;
/// Default procedural SFX gain in dB during auto-mix (`-1.5 dB`).
pub const DEFAULT_SFX_DB: f32 = -1.5;
/// Default announcer voice-bank gain in dB (`0.0 dB`).
pub const DEFAULT_ANNOUNCER_DB: f32 = 0.0;

/// Smooth BGM fade-out duration at the end of the video (`1.2 s`).
const BGM_FADE_OUT_SECS: f64 = 1.2;
/// Smooth master audio fade-out duration when an explicit short `--post-ko-secs` tail is used (`0.15 s`).
pub const SHORT_TAIL_FADE_OUT_SECS: f64 = 0.15;
/// Explicit `RGBA8` -> `YUV420p` BT.709 TV-range conversion, square-pixel `SAR 1:1`, and
/// explicit frame-level BT.709 color params so FFmpeg 8 propagates all VUI fields into H.264 SPS & MP4.
const VIDEO_COLOR_FILTER: &str = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1:1,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv";

static TEMP_WAV_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Configuration options for end-to-end deterministic MP4 export.
#[derive(Debug, Clone)]
pub struct ExportOptions {
    /// Target video aspect ratio (`16:9` or `9:16`).
    pub aspect: AspectRatio,
    /// Visual presentation theme (defaults to `Colosseum` for 9:16 and `Dark` for 16:9).
    pub theme: RenderTheme,
    /// Optional hard cap on simulation ticks before forcing stop (`None` = `max_duration_secs * 60`).
    pub max_ticks: Option<u64>,
    /// Extra ticks rendered after a KO so the victory moment is not cut abruptly.
    ///
    /// When `voice_bank_dir` is set and `post_ko_ticks == DEFAULT_POST_KO_TICKS`, this is
    /// automatically extended to [`DEFAULT_ANNOUNCER_POST_KO_TICKS`] (`210` ticks = `3.5 s`).
    pub post_ko_ticks: u64,
    /// Whether to synthesize and mux the deterministic 48 kHz stereo procedural SFX track.
    pub enable_audio: bool,
    /// Optional voice-bank directory containing `48 kHz` stereo `.wav` announcer clips.
    pub voice_bank_dir: Option<PathBuf>,
    /// Optional background music file path (`.mp3`, `.wav`, `.flac`, `.ogg`, etc.) mixed via FFmpeg.
    pub bgm_path: Option<PathBuf>,
    /// Optional legacy linear BGM volume multiplier in `0.0..=1.0` (overrides `bgm_db` when `Some`).
    pub bgm_volume: Option<f32>,
    /// Start offset into the BGM track in seconds (`>= 0.0`, default `0.0`).
    pub bgm_start_secs: f32,
    /// BGM gain in dB (default `-17.0`).
    pub bgm_db: f32,
    /// Procedural SFX gain in dB when auto-mix is active (default `-1.5`).
    pub sfx_db: f32,
    /// Announcer voice-bank gain in dB (default `0.0`).
    pub announcer_db: f32,
    /// Whether to apply `-14 LUFS` / `-1.0 dBTP` loudness normalization during auto-mix (default `true`).
    pub loudnorm: bool,
    /// Which intro announcer clip plays at match start (`Matchup`, `FightOnly`, or `Disabled`).
    pub intro_announcer: MatchIntroAnnouncer,
    /// Optional 16:9 top tournament header banner drawn above the HUD cards.
    pub match_banner: Option<String>,
    /// Optional lead time in seconds retained before first combat contact (`Parry`, `Impact`,
    /// or `ProjectileHit`); when `None`, video and audio start at simulation tick `0`.
    pub pre_contact_lead_secs: Option<f32>,
    /// Optional opening on-screen retention hook callout text (e.g. `"PICK YOUR WINNER!"`).
    pub hook_callout: Option<String>,
    /// Display duration in output video seconds for `hook_callout` (default `1.5 s`).
    pub hook_callout_duration_secs: f32,
    /// Optional explicit post-KO tail duration in seconds (e.g. `1.4`); when `None`, preserves
    /// the legacy `post_ko_ticks` / `3.5 s` voice-bank auto-extension behavior.
    pub post_ko_secs: Option<f32>,
    /// Destination `.mp4` file path.
    pub out_path: PathBuf,
}

/// Output view rendered by [`export_vfx_preview`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PreviewViewMode {
    /// Full production scene layers (Match reference).
    Match,
    /// Diagnostic view isolating the selected fighter, its trails, and the selected Signature overlay.
    IsolatedCast,
    /// Diagnostic view isolating only the selected Signature overlay geometry.
    OverlayOnly,
}

/// Frame and layer selection for a diagnostic replay of a production match.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreviewRenderOptions {
    /// First global presentation frame, inclusive.
    pub first_frame: u64,
    /// Last global presentation frame, inclusive.
    pub last_frame: u64,
    /// Selected runner identifier.
    pub runner_id: String,
    /// One-based per-runner activation ordinal selected for occurrence filtering.
    pub activation_ordinal: u64,
    /// View mode to render (`Match`, `IsolatedCast`, or `OverlayOnly`).
    pub view: PreviewViewMode,
    /// Additional runner shown for context (`IsolatedCast` only).
    pub context_runner_id: Option<String>,
    /// Whether projectiles owned by the selected runner are visible as context.
    pub owner_projectiles: bool,
    /// Whether all global dynamic effects are visible as context.
    pub global_fx: bool,
}

#[derive(Clone, Copy)]
struct PreviewFrameState<'a> {
    options: &'a PreviewRenderOptions,
    occurrence_active: bool,
}

/// Receives selected diagnostic RGBA frames after they have been written to the encoder.
pub trait PreviewFrameObserver {
    /// Receives packed RGBA data and the global presentation frame number.
    fn frame(&mut self, output_frame: u64, width: u32, height: u32, rgba: &[u8]);
}

impl ExportOptions {
    /// Creates default export options (`enable_audio = true`, `post_ko_ticks = 90`,
    /// `bgm_db = -17.0`, `sfx_db = -1.5`, `announcer_db = 0.0`, `loudnorm = true`).
    #[must_use]
    pub fn new(aspect: AspectRatio, out_path: PathBuf) -> Self {
        Self {
            aspect,
            theme: RenderTheme::default_for_aspect(aspect),
            max_ticks: None,
            post_ko_ticks: DEFAULT_POST_KO_TICKS,
            enable_audio: true,
            voice_bank_dir: None,
            bgm_path: None,
            bgm_volume: None,
            bgm_start_secs: DEFAULT_BGM_START_SECS,
            bgm_db: DEFAULT_BGM_DB,
            sfx_db: DEFAULT_SFX_DB,
            announcer_db: DEFAULT_ANNOUNCER_DB,
            loudnorm: true,
            intro_announcer: MatchIntroAnnouncer::Matchup,
            match_banner: None,
            pre_contact_lead_secs: None,
            hook_callout: None,
            hook_callout_duration_secs: DEFAULT_HOOK_CALLOUT_DURATION_SECS,
            post_ko_secs: None,
            out_path,
        }
    }
}

/// Audio mixing options for non-match tournament scenes (`BracketScene`, `SpotlightScene`, `ChampionScene`).
///
/// Uses consistent explicit gain staging without single-pass `loudnorm` so short BGM-only scenes
/// never surge louder than match segments.
#[derive(Debug, Clone)]
pub struct SceneAudioOptions {
    /// Optional background music file path (`.mp3`, `.wav`, `.flac`, `.ogg`).
    pub bgm_path: Option<PathBuf>,
    /// Start offset into the BGM track in seconds (`>= 0.0`, default `0.0`).
    pub bgm_start_secs: f32,
    /// BGM gain in dB (default `-17.0`).
    pub bgm_db: f32,
    /// Announcer track gain in dB (default `0.0`).
    pub announcer_db: f32,
}

impl Default for SceneAudioOptions {
    fn default() -> Self {
        Self {
            bgm_path: None,
            bgm_start_secs: DEFAULT_BGM_START_SECS,
            bgm_db: DEFAULT_BGM_DB,
            announcer_db: DEFAULT_ANNOUNCER_DB,
        }
    }
}

/// Summary metadata returned after exporting a custom 60 FPS tournament scene MP4.
#[derive(Debug, Clone)]
pub struct SceneExportSummary {
    /// Destination `.mp4` path written.
    pub out_path: PathBuf,
    /// Exact video width in pixels.
    pub width: u32,
    /// Exact video height in pixels.
    pub height: u32,
    /// Exact number of 60 FPS video frames piped to `ffmpeg`.
    pub total_frames: u64,
    /// Exact video duration in seconds (`total_frames / 60.0`).
    pub duration_secs: f32,
}

/// Summary metadata returned after a successful deterministic MP4 export.
#[derive(Debug, Clone)]
pub struct ExportSummary {
    /// Destination `.mp4` path written.
    pub out_path: PathBuf,
    /// Seed simulated and rendered.
    pub seed: u64,
    /// Exact video width in pixels.
    pub width: u32,
    /// Exact video height in pixels.
    pub height: u32,
    /// Exact number of 60 FPS video frames piped to `ffmpeg`.
    pub total_frames: u64,
    /// Exact video duration in seconds (`total_frames / 60.0`).
    pub duration_secs: f32,
    /// Whether synchronized AAC audio was muxed into the MP4.
    pub audio_enabled: bool,
    /// Winning contestant ID, if the match ended in a KO.
    pub winner_id: Option<String>,
    /// Zero-based simulation frame index where video/audio output began (`0` unless `--pre-contact-lead` trimmed lead-in).
    pub start_tick: u64,
    /// Zero-based simulation frame index of the first combat contact (`Parry`, `Impact`, or `ProjectileHit`), if any.
    pub first_contact_tick: Option<u64>,
    /// Deterministic SHA-256 hash of the simulation snapshot when the match finished (or reached `max_ticks`),
    /// identical to `sim-core` Seed Hunter regardless of render trimming.
    pub final_state_hash: String,
    /// Aggregate hitstop expansion statistics for the rendered output window.
    pub hitstop: HitstopStats,
    /// Total rendered 60 FPS frames inside the cinematic KO slow-mo lead-in window (`0` if no KO).
    pub slowmo_lead_frames: u64,
    /// Active post-shatter frames during which the winner completes their weapon follow-through.
    pub follow_through_frames: u32,
    /// Active post-shatter winner follow-through duration in seconds (`follow_through_frames / 60.0`).
    pub follow_through_duration_secs: f32,
    /// Total angular arc in degrees swept by the winner's weapon during post-KO follow-through.
    pub follow_through_arc_deg: f32,
}

/// RAII drop guard ensuring temporary WAV files are always removed, even on error.
struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    fn new_unique_wav(prefix: &str, seed: u64) -> Self {
        let seq = TEMP_WAV_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let filename = format!("sim_render_{prefix}_{pid}_{seed}_{seq}.wav");
        Self {
            path: std::env::temp_dir().join(filename),
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Results of headless Pass 1: full simulation length, trim start frame, output frame count,
/// winner/hash metadata, and RAII temp WAV guards.
struct PreparedTimeline {
    sim_total_frames: u64,
    timeline: ExpandedTimeline,
    first_contact_tick: Option<u64>,
    winner_id: Option<String>,
    final_state_hash: String,
    sfx_guard: Option<TempFileGuard>,
    announcer_guard: Option<TempFileGuard>,
    audio_route: Option<MasteredSfxRoute>,
    diagnostic_track: Option<AudioTrack>,
}

/// Controls whether Pass 1 runs for full MP4 export or headless audio diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreparePassMode {
    /// Standard production/preview export: writes SFX & announcer temp WAVs and drops `AudioTrack`.
    ExportFiles,
    /// Headless audio diagnostic replay: skips announcer WAV assembly and retains finalized `AudioTrack`.
    DiagnosticTrack,
}

/// Result of headless production audio replay via [`prepare_audio_diagnostic`].
#[derive(Debug)]
pub struct PreparedAudioDiagnostic {
    /// Total simulated 60 Hz ticks (including post-KO tail ticks).
    pub sim_total_frames: u64,
    /// Exact production presentation schedule after trim and hitstop/slow-mo expansion.
    pub timeline: ExpandedTimeline,
    /// Zero-based simulation index of first combat contact, if any.
    pub first_contact_tick: Option<u64>,
    /// Winning contestant ID, if the match ended in KO.
    pub winner_id: Option<String>,
    /// Canonical SHA-256 simulation state hash at match end.
    pub final_state_hash: String,
    /// Production audio route (`DirectAacInput` vs `AutomixInput`) if procedural SFX was enabled.
    pub audio_route: Option<MasteredSfxRoute>,
    /// Finalized production [`AudioTrack`] containing raw buses, ducking state, and pre-master mix.
    pub track: Option<AudioTrack>,
}

/// Verified stream-level integrity and packet timestamp metadata for an H.264 video stream.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbedVideoStream {
    /// Video codec name reported by `ffprobe` (expected `"h264"`).
    pub codec_name: String,
    /// Encoded frame width in pixels.
    pub width: u32,
    /// Encoded frame height in pixels.
    pub height: u32,
    /// Exact video packet/frame count read from the container.
    pub nb_read_packets: u64,
    /// Presentation timestamp (seconds) of the first video packet.
    pub first_pts_secs: f64,
    /// Presentation timestamp (seconds) of the last video packet.
    pub last_pts_secs: f64,
    /// Maximum absolute deviation (seconds) of inter-packet video PTS delta from `1/60 s`.
    pub max_pts_step_deviation_secs: f64,
    /// Stream duration in seconds reported by `ffprobe`.
    pub duration_secs: f64,
    /// Number of audio streams present in the container (`0` for silent M7.0B preview MP4s).
    pub audio_stream_count: usize,
    /// SHA-256 digest of the raw copied video bitstream (`ffmpeg -c copy -f hash -hash sha256`).
    pub video_stream_sha256: String,
}

/// Verified A/V stream metadata returned by [`mux_video_copy_with_audio_wav`].
#[derive(Debug, Clone, PartialEq)]
pub struct ProbedSyncedMp4 {
    /// Video stream probe confirming exact frame count, timestamps, and bitstream copy hash.
    pub video: ProbedVideoStream,
    /// Encoded audio codec name (`"aac"`).
    pub audio_codec: String,
    /// Encoded audio sample rate in Hz (`48000`).
    pub audio_sample_rate: u32,
    /// Encoded audio channel count (`2`).
    pub audio_channels: u16,
    /// Audio stream `start_time` in seconds reported by `ffprobe` (reflects AAC priming edit list).
    pub audio_start_time_secs: Option<f64>,
    /// First audio packet `pts_time` in seconds.
    pub audio_first_pts_secs: Option<f64>,
    /// Last audio packet `pts_time` in seconds.
    pub audio_last_pts_secs: Option<f64>,
    /// Audio stream duration in seconds reported by `ffprobe`.
    pub audio_duration_secs: f64,
    /// Exact audio packet count read from the container.
    pub audio_nb_packets: u64,
}

/// Computes the zero-based output start frame from `first_contact_tick` and optional lead seconds.
///
/// Returns `0` when `pre_contact_lead_secs` is `None`, `first_contact_tick` is `None`, or the
/// first contact occurs on or before the requested lead window.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn compute_pre_contact_start_tick(
    first_contact_tick: Option<u64>,
    pre_contact_lead_secs: Option<f32>,
) -> u64 {
    let (Some(contact_tick), Some(lead_secs)) = (first_contact_tick, pre_contact_lead_secs) else {
        return 0;
    };
    if !lead_secs.is_finite() || lead_secs < 0.0 {
        return 0;
    }
    let lead_ticks = (f64::from(lead_secs) * 60.0).round() as u64;
    contact_tick.saturating_sub(lead_ticks)
}

/// Resolves the effective match opening announcer mode, guarding multi-fighter / Boss Raid
/// matches so [`MatchIntroAnnouncer::Matchup`] never announces only a single Raider against
/// the Boss (automatically downgrading to [`MatchIntroAnnouncer::FightOnly`], or
/// [`MatchIntroAnnouncer::FightImmediate`] when `pre_contact_lead_secs` is active).
///
/// Standard 1v1 duels (`contestants.len() <= 2` and no [`FighterRole::RaidBoss`]) preserve
/// `requested` unchanged (upgrading `Matchup` to `FightImmediate` only when
/// `pre_contact_lead_secs` is set).
#[must_use]
pub fn resolve_effective_intro_announcer(
    contestants: &[ContestantConfig],
    requested: MatchIntroAnnouncer,
    pre_contact_lead_secs: Option<f32>,
) -> MatchIntroAnnouncer {
    let is_multi_or_boss =
        contestants.len() > 2 || contestants.iter().any(|c| c.role == FighterRole::RaidBoss);
    match requested {
        MatchIntroAnnouncer::Matchup if pre_contact_lead_secs.is_some() => {
            MatchIntroAnnouncer::FightImmediate
        }
        MatchIntroAnnouncer::Matchup if is_multi_or_boss => MatchIntroAnnouncer::FightOnly,
        other => other,
    }
}

/// Computes the clamped smooth master tail fade-out duration in seconds when an explicit
/// `post_ko_secs` override is set (`0.0` when disabled or when either bound is `<= 0.0`).
#[must_use]
pub fn compute_short_tail_fade_secs(post_ko_secs: Option<f32>, duration_secs: f64) -> f64 {
    let Some(post_ko) = post_ko_secs else {
        return 0.0;
    };
    if !post_ko.is_finite() || post_ko <= 0.0 || !duration_secs.is_finite() || duration_secs <= 0.0
    {
        return 0.0;
    }
    f64::from(post_ko)
        .min(duration_secs)
        .clamp(0.0, SHORT_TAIL_FADE_OUT_SECS)
}

/// Runs `sim-core` deterministically, renders cel-shaded `RGBA8` frames offscreen via `wgpu`,
/// synthesizes synchronized SFX / optional Announcer / optional BGM auto-mix, and pipes raw
/// frames directly into `ffmpeg`.
///
/// # Errors
/// Returns [`RenderError`] if validation, WGPU initialization, audio encoding, or `ffmpeg` fails.
pub fn export_match_to_mp4(
    config: &MatchConfig,
    seed: u64,
    options: &ExportOptions,
) -> Result<ExportSummary, RenderError> {
    validate_export_options(options)?;
    let render_config = RenderConfig::new(options.aspect).with_theme(options.theme);
    let mut renderer = OffscreenRenderer::try_new(render_config)?;
    export_match_to_mp4_with_renderer(&mut renderer, config, seed, options)
}

/// Exports through the production pipeline while reporting observations to `observer`.
///
/// # Errors
/// Returns a production validation, renderer, audio, or encoder error.
pub fn export_match_to_mp4_observed(
    config: &MatchConfig,
    seed: u64,
    options: &ExportOptions,
    observer: &mut dyn CaptureObserver,
) -> Result<ExportSummary, RenderError> {
    validate_export_options(options)?;
    let render_config = RenderConfig::new(options.aspect).with_theme(options.theme);
    let mut renderer = OffscreenRenderer::try_new_observed(render_config, observer)?;
    export_match_inner(
        &mut renderer,
        config,
        seed,
        options,
        &mut Some(observer),
        None,
        &mut None,
    )
}

/// Same as [`export_match_to_mp4`], reusing an existing [`OffscreenRenderer`] whose
/// `config().aspect` matches `options.aspect` (avoids repeated GPU initialization across
/// multi-segment tournament exports).
///
/// # Errors
/// Returns [`RenderError`] if validation, aspect matching, audio encoding, or `ffmpeg` fails.
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
pub fn export_match_to_mp4_with_renderer(
    renderer: &mut OffscreenRenderer,
    config: &MatchConfig,
    seed: u64,
    options: &ExportOptions,
) -> Result<ExportSummary, RenderError> {
    export_match_inner(renderer, config, seed, options, &mut None, None, &mut None)
}

/// Executes the headless production simulation, presentation timeline, and procedural SFX pass
/// without initializing WGPU or encoding video.
///
/// Shares the exact `prepare_timeline_and_audio_inner` pipeline used by [`export_match_to_mp4`],
/// returning the finalized [`AudioTrack`] (raw buses, ducking state, pre-master mix) while
/// reporting full capture and detailed mixer observations.
///
/// # Errors
/// Returns [`RenderError`] if configuration validation, simulation compilation, or WAV export fails.
pub fn prepare_audio_diagnostic(
    config: &MatchConfig,
    seed: u64,
    options: &ExportOptions,
    observer: &mut dyn CaptureObserver,
    audio_observer: &mut dyn AudioMixObserver,
) -> Result<PreparedAudioDiagnostic, RenderError> {
    validate_export_options(options)?;
    let max_ticks = options
        .max_ticks
        .unwrap_or_else(|| default_max_ticks(config.max_duration_secs));
    if max_ticks == 0 {
        return Err(RenderError::InvalidConfig {
            field: "max_ticks",
            reason: String::from("max_ticks must be at least 1"),
        });
    }
    let compiled = CompiledMatch::try_new(config)?;
    let mut cap = Some(observer);
    let mut diag = Some(audio_observer);
    let prepared = prepare_timeline_and_audio_inner(
        config,
        &compiled,
        seed,
        max_ticks,
        options,
        &mut cap,
        &mut diag,
        PreparePassMode::DiagnosticTrack,
    )?;
    Ok(PreparedAudioDiagnostic {
        sim_total_frames: prepared.sim_total_frames,
        timeline: prepared.timeline,
        first_contact_tick: prepared.first_contact_tick,
        winner_id: prepared.winner_id,
        final_state_hash: prepared.final_state_hash,
        audio_route: prepared.audio_route,
        track: prepared.diagnostic_track,
    })
}

/// Probes a video container via `ffprobe` and `ffmpeg` to verify codec, resolution, exact video
/// packet/frame count, presentation timestamps, audio stream count, and raw video bitstream SHA-256.
///
/// # Errors
/// Returns [`RenderError`] if `ffprobe`/`ffmpeg` fails or stream metadata is missing/malformed.
pub fn probe_silent_video_integrity(video_path: &Path) -> Result<ProbedVideoStream, RenderError> {
    probe_video_stream_info(video_path)
}

/// Muxes an existing silent preview MP4 (`-c:v copy`) with a 48 kHz WAV into a synchronized MP4
/// (`aac` 48 kHz stereo 192 kbps) and probes both output streams to confirm bitstream integrity
/// and actual A/V presentation timestamps.
///
/// # Errors
/// Returns [`RenderError`] if `ffmpeg` or `ffprobe` fails or output streams are malformed.
pub fn mux_video_copy_with_audio_wav(
    video_path: &Path,
    audio_wav_path: &Path,
    out_path: &Path,
) -> Result<ProbedSyncedMp4, RenderError> {
    ensure_parent_dir(out_path)?;
    let output = Command::new("ffmpeg")
        .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(video_path)
        .arg("-i")
        .arg(audio_wav_path)
        .args([
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
        ])
        .arg(out_path)
        .output()
        .map_err(|err| map_ffmpeg_spawn_err(&err))?;
    if !output.status.success() {
        return Err(RenderError::FfmpegFailed {
            exit_code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        });
    }
    let video = probe_video_stream_info(out_path)?;
    if video.audio_stream_count != 1 {
        return Err(RenderError::FfmpegPipe(format!(
            "expected exactly 1 audio stream in muxed `{}` (got {})",
            out_path.display(),
            video.audio_stream_count
        )));
    }
    let audio_kv = run_ffprobe_kv(
        out_path,
        &[
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name,sample_rate,channels,start_time,duration",
        ],
    )?;
    let audio_codec = audio_kv
        .get("codec_name")
        .cloned()
        .ok_or_else(|| RenderError::FfmpegPipe(String::from("missing audio codec_name")))?;
    let audio_sample_rate: u32 = parse_kv_required(&audio_kv, "sample_rate", out_path)?;
    let audio_channels: u16 = parse_kv_required(&audio_kv, "channels", out_path)?;
    let audio_start_time_secs = audio_kv
        .get("start_time")
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| v.is_finite());
    let audio_duration_secs: f64 = parse_kv_required(&audio_kv, "duration", out_path)?;
    let mut audio_pts = run_ffprobe_packet_pts(out_path, "a:0")?;
    audio_pts.sort_by(f64::total_cmp);
    let audio_nb_packets = u64::try_from(audio_pts.len()).unwrap_or(0);
    let audio_first_pts_secs = audio_pts.first().copied();
    let audio_last_pts_secs = audio_pts.last().copied();
    Ok(ProbedSyncedMp4 {
        video,
        audio_codec,
        audio_sample_rate,
        audio_channels,
        audio_start_time_secs,
        audio_first_pts_secs,
        audio_last_pts_secs,
        audio_duration_secs,
        audio_nb_packets,
    })
}

fn map_ffmpeg_spawn_err(err: &std::io::Error) -> RenderError {
    if err.kind() == ErrorKind::NotFound {
        RenderError::FfmpegNotFound
    } else {
        RenderError::FfmpegPipe(format!("failed to spawn ffmpeg/ffprobe: {err}"))
    }
}

fn run_ffprobe_kv(
    path: &Path,
    extra_args: &[&str],
) -> Result<BTreeMap<String, String>, RenderError> {
    let output = Command::new("ffprobe")
        .args(["-v", "error"])
        .args(extra_args)
        .args(["-of", "default=noprint_wrappers=1"])
        .arg(path)
        .output()
        .map_err(|err| map_ffmpeg_spawn_err(&err))?;
    if !output.status.success() {
        return Err(RenderError::FfmpegFailed {
            exit_code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        });
    }
    let mut map = BTreeMap::new();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        if let Some((k, v)) = line.trim().split_once('=') {
            map.insert(k.to_owned(), v.to_owned());
        }
    }
    Ok(map)
}

fn run_ffprobe_packet_pts(path: &Path, stream_spec: &str) -> Result<Vec<f64>, RenderError> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            stream_spec,
            "-show_entries",
            "packet=pts_time",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(path)
        .output()
        .map_err(|err| map_ffmpeg_spawn_err(&err))?;
    if !output.status.success() {
        return Err(RenderError::FfmpegFailed {
            exit_code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        });
    }
    let mut pts = Vec::new();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed == "N/A" {
            continue;
        }
        let val: f64 = trimmed.parse().map_err(|err| {
            RenderError::FfmpegPipe(format!(
                "invalid packet pts_time `{trimmed}` in `{}`: {err}",
                path.display()
            ))
        })?;
        if !val.is_finite() {
            return Err(RenderError::FfmpegPipe(format!(
                "non-finite packet pts_time in `{}`",
                path.display()
            )));
        }
        pts.push(val);
    }
    Ok(pts)
}

fn parse_kv_required<T: std::str::FromStr>(
    kv: &BTreeMap<String, String>,
    key: &str,
    path: &Path,
) -> Result<T, RenderError> {
    let raw = kv.get(key).ok_or_else(|| {
        RenderError::FfmpegPipe(format!(
            "missing ffprobe field `{key}` for `{}`",
            path.display()
        ))
    })?;
    raw.parse::<T>().map_err(|_| {
        RenderError::FfmpegPipe(format!(
            "invalid ffprobe field `{key}`=`{raw}` for `{}`",
            path.display()
        ))
    })
}

fn probe_video_stream_sha256(path: &Path) -> Result<String, RenderError> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args([
            "-map", "0:v:0", "-c", "copy", "-f", "hash", "-hash", "sha256", "-",
        ])
        .output()
        .map_err(|err| map_ffmpeg_spawn_err(&err))?;
    if !output.status.success() {
        return Err(RenderError::FfmpegFailed {
            exit_code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        });
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let hex = stdout
        .trim()
        .strip_prefix("SHA256=")
        .unwrap_or(stdout.trim())
        .to_ascii_lowercase();
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(RenderError::FfmpegPipe(format!(
            "unexpected ffmpeg stream hash `{}` for `{}`",
            stdout.trim(),
            path.display()
        )));
    }
    Ok(hex)
}

fn probe_video_stream_info(path: &Path) -> Result<ProbedVideoStream, RenderError> {
    let types_out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(path)
        .output()
        .map_err(|err| map_ffmpeg_spawn_err(&err))?;
    if !types_out.status.success() {
        return Err(RenderError::FfmpegFailed {
            exit_code: types_out.status.code(),
            stderr: String::from_utf8_lossy(&types_out.stderr).trim().to_owned(),
        });
    }
    let types_str = String::from_utf8_lossy(&types_out.stdout);
    let video_count = types_str.lines().filter(|l| l.trim() == "video").count();
    let audio_stream_count = types_str.lines().filter(|l| l.trim() == "audio").count();
    if video_count != 1 {
        return Err(RenderError::FfmpegPipe(format!(
            "expected exactly 1 video stream in `{}` (got {video_count})",
            path.display()
        )));
    }
    let kv = run_ffprobe_kv(
        path,
        &[
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,duration",
        ],
    )?;
    let codec_name = kv
        .get("codec_name")
        .cloned()
        .ok_or_else(|| RenderError::FfmpegPipe(String::from("missing video codec_name")))?;
    let width: u32 = parse_kv_required(&kv, "width", path)?;
    let height: u32 = parse_kv_required(&kv, "height", path)?;
    let duration_secs: f64 = parse_kv_required(&kv, "duration", path)?;
    let mut pts = run_ffprobe_packet_pts(path, "v:0")?;
    // H.264 High profile stores packets in decode order (B-frame reordering); sort into
    // presentation order before validating exact 60 FPS PTS spacing and endpoints.
    pts.sort_by(f64::total_cmp);
    let nb_read_packets = u64::try_from(pts.len()).unwrap_or(0);
    let first_pts_secs = pts.first().copied().ok_or_else(|| {
        RenderError::FfmpegPipe(format!(
            "video `{}` contains 0 video packets",
            path.display()
        ))
    })?;
    let last_pts_secs = pts.last().copied().unwrap_or(first_pts_secs);
    let expected_step = 1.0_f64 / 60.0_f64;
    let max_pts_step_deviation_secs = pts
        .windows(2)
        .map(|w| {
            let delta = match w {
                [a, b] => *b - *a,
                _ => expected_step,
            };
            (delta - expected_step).abs()
        })
        .fold(0.0_f64, f64::max);
    let video_stream_sha256 = probe_video_stream_sha256(path)?;
    Ok(ProbedVideoStream {
        codec_name,
        width,
        height,
        nb_read_packets,
        first_pts_secs,
        last_pts_secs,
        max_pts_step_deviation_secs,
        duration_secs,
        audio_stream_count,
        video_stream_sha256,
    })
}

/// Exports a silent diagnostic window while preserving production presentation history.
///
/// # Errors
/// Returns a validation, renderer, simulation, or encoder error.
pub fn export_vfx_preview(
    config: &MatchConfig,
    seed: u64,
    options: &ExportOptions,
    preview: &PreviewRenderOptions,
    observer: &mut dyn CaptureObserver,
    frames: &mut dyn PreviewFrameObserver,
) -> Result<ExportSummary, RenderError> {
    let render_config = RenderConfig::new(options.aspect).with_theme(options.theme);
    let mut renderer = OffscreenRenderer::try_new_observed(render_config, observer)?;
    export_match_inner(
        &mut renderer,
        config,
        seed,
        options,
        &mut Some(observer),
        Some(preview),
        &mut Some(frames),
    )
}

#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn export_match_inner(
    renderer: &mut OffscreenRenderer,
    config: &MatchConfig,
    seed: u64,
    options: &ExportOptions,
    observer: &mut Option<&mut dyn CaptureObserver>,
    preview: Option<&PreviewRenderOptions>,
    preview_frames: &mut Option<&mut dyn PreviewFrameObserver>,
) -> Result<ExportSummary, RenderError> {
    validate_export_options(options)?;
    if renderer.config().aspect != options.aspect {
        return Err(RenderError::InvalidConfig {
            field: "aspect",
            reason: format!(
                "renderer aspect {:?} does not match export aspect {:?}",
                renderer.config().aspect,
                options.aspect
            ),
        });
    }

    // Ensure output parent directory exists before doing GPU/FFmpeg work.
    ensure_parent_dir(&options.out_path)?;

    let max_ticks = options
        .max_ticks
        .unwrap_or_else(|| default_max_ticks(config.max_duration_secs));
    if max_ticks == 0 {
        return Err(RenderError::InvalidConfig {
            field: "max_ticks",
            reason: String::from("max_ticks must be at least 1"),
        });
    }

    // Compile arena & Rhai scripts once for both headless audio pre-pass and video render pass.
    let compiled = CompiledMatch::try_new(config)?;

    // Pass 1 (ultra-fast headless): determine exact `total_frames` (including post-KO tail)
    // and assemble synchronized SFX + Announcer WAV tracks matching video length to the sample.
    let prepared = prepare_timeline_and_audio_inner(
        config,
        &compiled,
        seed,
        max_ticks,
        options,
        observer,
        &mut None,
        PreparePassMode::ExportFiles,
    )?;

    if let Some(view) = preview {
        if view.activation_ordinal == 0 {
            return Err(RenderError::InvalidConfig {
                field: "activation_ordinal",
                reason: String::from("activation_ordinal must be at least 1"),
            });
        }
        if view.first_frame > view.last_frame
            || view.last_frame >= prepared.timeline.output_frames
            || view.last_frame - view.first_frame >= 300
        {
            return Err(RenderError::InvalidConfig {
                field: "preview frames",
                reason: String::from(
                    "preview must contain between 1 and 300 available output frames",
                ),
            });
        }
        if view.view == PreviewViewMode::Match
            && (view.owner_projectiles || view.global_fx || view.context_runner_id.is_some())
        {
            return Err(RenderError::InvalidConfig {
                field: "preview context",
                reason: String::from("Match view cannot enable diagnostic context layers"),
            });
        }
        if view.view == PreviewViewMode::OverlayOnly && view.context_runner_id.is_some() {
            return Err(RenderError::InvalidConfig {
                field: "context_runner_id",
                reason: String::from("context_runner_id is only valid in IsolatedCast view"),
            });
        }
    }

    // Pass 2 (offscreen WGPU -> ffmpeg stdin pipe): step the exact same `total_frames`.
    let render_config = renderer.config();
    let (width, height) = render_config.dimensions();

    let mut encoder_options = options.clone();
    if preview.is_some() {
        encoder_options.enable_audio = false;
        encoder_options.bgm_path = None;
        encoder_options.voice_bank_dir = None;
    }
    let output_frames = preview.map_or(prepared.timeline.output_frames, |view| {
        view.last_frame - view.first_frame + 1
    });
    let mut ffmpeg_cmd = build_ffmpeg_command(
        width,
        height,
        render_config.fps,
        output_frames,
        if preview.is_none() {
            prepared.sfx_guard.as_ref().map(TempFileGuard::path)
        } else {
            None
        },
        if preview.is_none() {
            prepared.announcer_guard.as_ref().map(TempFileGuard::path)
        } else {
            None
        },
        &encoder_options,
    );

    let mut child = spawn_ffmpeg(&mut ffmpeg_cmd)?;
    let stderr_handle = spawn_stderr_drain(child.stderr.take());
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| RenderError::FfmpegPipe(String::from("failed to open ffmpeg stdin")))?;

    let mut world = SimulationWorld::from_compiled(&compiled, seed)?;
    let mut prev_snapshot = world.snapshot();
    let mut current_opt = (prepared.sim_total_frames > 0).then(|| world.step_tick());
    let mut fx = FxState::default();
    let mut pipe_error: Option<RenderError> = None;
    let mut output_frame: u64 = 0;
    let mut last_active_omega: BTreeMap<String, f32> = BTreeMap::new();
    let total_slowmo_frames =
        u32::try_from(prepared.timeline.stats.slowmo_frames).unwrap_or(u32::MAX);
    let mut active_slowmo_zoom: f32 = 1.0;
    let mut ko_passed = false;
    let mut winner_follow_through: Option<WinnerFollowThrough> = None;
    let mut follow_through_frames: u32 = 0;
    let mut follow_through_duration_secs: f32 = 0.0;
    let mut follow_through_arc_deg: f32 = 0.0;
    let mut activation_ordinals: BTreeMap<String, u64> = BTreeMap::new();

    'render_loop: for sim_idx in 0..prepared.sim_total_frames {
        if preview.is_some_and(|view| output_frame > view.last_frame) {
            break 'render_loop;
        }
        let Some(snapshot) = current_opt.take() else {
            break 'render_loop;
        };
        for event in &snapshot.events {
            if let SimEvent::UltimateActivated { runner_id, .. } = event {
                let count = activation_ordinals.entry(runner_id.clone()).or_default();
                *count = count.saturating_add(1);
            }
        }
        let frame_preview = preview.map(|view| PreviewFrameState {
            options: view,
            occurrence_active: activation_ordinals.get(&view.runner_id).copied()
                == Some(view.activation_ordinal),
        });
        let next_snapshot = (sim_idx + 1 < prepared.sim_total_frames).then(|| world.step_tick());

        // Track each living fighter's latest signed weapon angular velocity (`rad/s`) on active
        // physics ticks so post-KO follow-through continues seamlessly in the exact spin direction.
        if prev_snapshot.hit_stop_ticks == 0 && !ko_passed {
            for body in &snapshot.bodies {
                if body.eliminated {
                    continue;
                }
                if let Some(prev_body) = prev_snapshot
                    .bodies
                    .iter()
                    .find(|b| b.id == body.id && !b.eliminated)
                {
                    let delta = shortest_arc_delta(prev_body.weapon_angle, body.weapon_angle);
                    if delta.abs() > 1e-4 {
                        last_active_omega.insert(body.id.clone(), delta / FIXED_DT);
                    }
                }
            }
        }

        if sim_idx < prepared.timeline.start_tick {
            fx.update_with_contestants(&snapshot, &config.contestants);
            prev_snapshot = snapshot;
            current_opt = next_snapshot;
            continue;
        }
        let Some(entry) = prepared.timeline.entry_for_sim_index(sim_idx) else {
            prev_snapshot = snapshot;
            current_opt = next_snapshot;
            continue;
        };

        if entry.is_ko_split && entry.extra_holds > 0 {
            let ko_display = build_ko_hold_snapshot(&prev_snapshot, &snapshot);
            let (blow_events, elim_events): (Vec<SimEvent>, Vec<SimEvent>) = snapshot
                .events
                .iter()
                .cloned()
                .partition(|ev| !matches!(ev, SimEvent::Eliminated { .. }));

            // Frame 0..extra_holds (`8` frames): pre-shatter freeze with victim held visible,
            // jittering & flashing solid ivory at peak KO micro-zoom.
            fx.update_with_contestants_and_events(
                &ko_display,
                &blow_events,
                &config.contestants,
                Some(entry.trigger.clone()),
            );
            if let Err(err) = pipe_single_frame(
                renderer,
                &mut stdin,
                config,
                &ko_display,
                &fx,
                options,
                output_frame,
                observer,
                frame_preview,
                preview_frames,
            ) {
                pipe_error = Some(err);
                break 'render_loop;
            }
            output_frame = output_frame.saturating_add(1);

            for _ in 1..entry.extra_holds {
                fx.step_hitstop_hold();
                if let Err(err) = pipe_single_frame(
                    renderer,
                    &mut stdin,
                    config,
                    &ko_display,
                    &fx,
                    options,
                    output_frame,
                    observer,
                    frame_preview,
                    preview_frames,
                ) {
                    pipe_error = Some(err);
                    break 'render_loop;
                }
                output_frame = output_frame.saturating_add(1);
            }

            // Initialize post-KO follow-through & wall-safe inertial glide for all surviving winners.
            let available_post_ko_frames = prepared.sim_total_frames.saturating_sub(sim_idx);
            let bounds = ArenaInteriorBounds::from_arena(&config.arena, &snapshot);
            winner_follow_through = WinnerFollowThrough::new_multi(
                &snapshot,
                &config.contestants,
                bounds,
                &last_active_omega,
                available_post_ko_frames,
            );
            if let Some(ft) = &winner_follow_through {
                follow_through_frames = ft.follow_through_frames();
                follow_through_duration_secs = ft.duration_secs();
                follow_through_arc_deg = ft.total_arc_deg();
            }

            // Shatter frame: release freeze, hide victim, trigger KO burst & `KO!` banner, and
            // begin the winner's smooth follow-through sweep through the explosion debris.
            let mut shatter_display = snapshot.clone();
            if let Some(ft) = winner_follow_through.as_mut() {
                ft.apply_frame(&mut shatter_display);
            } else {
                shatter_display.projectiles.clear();
            }
            fx.update_with_contestants_and_events(
                &shatter_display,
                &elim_events,
                &config.contestants,
                None,
            );
            if let Err(err) = pipe_single_frame(
                renderer,
                &mut stdin,
                config,
                &shatter_display,
                &fx,
                options,
                output_frame,
                observer,
                frame_preview,
                preview_frames,
            ) {
                pipe_error = Some(err);
                break 'render_loop;
            }
            output_frame = output_frame.saturating_add(1);
            ko_passed = true;
            active_slowmo_zoom = 1.0;
        } else if entry.is_mini_ko_split && entry.extra_holds > 0 && !ko_passed {
            // Non-final mid-raid Mini-KO: brief 5-frame pre-shatter freeze on the eliminated
            // Raider followed by mini-shatter + `"N DOWN!"` callout without ending combat or
            // clearing active projectiles.
            let mini_hold_display = build_ko_hold_snapshot(&prev_snapshot, &snapshot);
            let (blow_events, elim_events): (Vec<SimEvent>, Vec<SimEvent>) = snapshot
                .events
                .iter()
                .cloned()
                .partition(|ev| !matches!(ev, SimEvent::Eliminated { .. }));

            fx.update_with_contestants_and_events(
                &mini_hold_display,
                &blow_events,
                &config.contestants,
                Some(entry.trigger.clone()),
            );
            if let Err(err) = pipe_single_frame(
                renderer,
                &mut stdin,
                config,
                &mini_hold_display,
                &fx,
                options,
                output_frame,
                observer,
                frame_preview,
                preview_frames,
            ) {
                pipe_error = Some(err);
                break 'render_loop;
            }
            output_frame = output_frame.saturating_add(1);

            for _ in 1..entry.extra_holds {
                fx.step_hitstop_hold();
                if let Err(err) = pipe_single_frame(
                    renderer,
                    &mut stdin,
                    config,
                    &mini_hold_display,
                    &fx,
                    options,
                    output_frame,
                    observer,
                    frame_preview,
                    preview_frames,
                ) {
                    pipe_error = Some(err);
                    break 'render_loop;
                }
                output_frame = output_frame.saturating_add(1);
            }

            // Mini-shatter frame: hide eliminated Raider, trigger `"N DOWN!"` FX, keep fighting!
            fx.update_with_contestants_and_events(
                &snapshot,
                &elim_events,
                &config.contestants,
                None,
            );
            if let Err(err) = pipe_single_frame(
                renderer,
                &mut stdin,
                config,
                &snapshot,
                &fx,
                options,
                output_frame,
                observer,
                frame_preview,
                preview_frames,
            ) {
                pipe_error = Some(err);
                break 'render_loop;
            }
            output_frame = output_frame.saturating_add(1);
        } else if ko_passed {
            // Post-KO tail: continue winner weapon follow-through & inertial glide until rest.
            let mut tail_display = snapshot.clone();
            if let Some(ft) = winner_follow_through.as_mut() {
                ft.apply_frame(&mut tail_display);
            } else {
                tail_display.projectiles.clear();
            }
            fx.update_with_contestants_and_events(
                &tail_display,
                &snapshot.events,
                &config.contestants,
                None,
            );
            if let Err(err) = pipe_single_frame(
                renderer,
                &mut stdin,
                config,
                &tail_display,
                &fx,
                options,
                output_frame,
                observer,
                frame_preview,
                preview_frames,
            ) {
                pipe_error = Some(err);
                break 'render_loop;
            }
            output_frame = output_frame.saturating_add(1);
        } else if entry.slowmo_frames > 1 {
            // Cinematic KO slow-mo lead-in: emit `alpha = 0/3, 1/3, 2/3` interpolated frames at
            // 60 FPS with monotonic camera micro-zoom (`1.00x -> 1.025x`) and single event trigger.
            let interp_target = match next_snapshot.as_ref() {
                Some(next_snap)
                    if prepared
                        .timeline
                        .entry_for_sim_index(sim_idx + 1)
                        .is_some_and(|e| e.is_ko_split) =>
                {
                    build_ko_hold_snapshot(&snapshot, next_snap)
                }
                Some(next_snap) => next_snap.clone(),
                None => snapshot.clone(),
            };
            let base_offset = entry.slowmo_frame_offset.unwrap_or(0);
            let zoom_0 = slowmo_zoom_at(base_offset, total_slowmo_frames);
            active_slowmo_zoom = active_slowmo_zoom.max(zoom_0);

            fx.update_with_contestants_and_events(
                &snapshot,
                &snapshot.events,
                &config.contestants,
                None,
            );
            fx.apply_slowmo_zoom(active_slowmo_zoom);
            if let Err(err) = pipe_single_frame(
                renderer,
                &mut stdin,
                config,
                &snapshot,
                &fx,
                options,
                output_frame,
                observer,
                frame_preview,
                preview_frames,
            ) {
                pipe_error = Some(err);
                break 'render_loop;
            }
            output_frame = output_frame.saturating_add(1);

            for sub in 1..entry.slowmo_frames {
                let alpha = (sub as f32) / (entry.slowmo_frames as f32);
                let interp = interpolate_snapshot(&snapshot, &interp_target, alpha);
                let zoom_s = slowmo_zoom_at(base_offset.saturating_add(sub), total_slowmo_frames);
                active_slowmo_zoom = active_slowmo_zoom.max(zoom_s);
                fx.step_slowmo_subframe(&interp, entry.slowmo_frames, active_slowmo_zoom);
                if let Err(err) = pipe_single_frame(
                    renderer,
                    &mut stdin,
                    config,
                    &interp,
                    &fx,
                    options,
                    output_frame,
                    observer,
                    frame_preview,
                    preview_frames,
                ) {
                    pipe_error = Some(err);
                    break 'render_loop;
                }
                output_frame = output_frame.saturating_add(1);
            }
        } else {
            let trig = (entry.trigger.tier != HitstopTier::None).then(|| entry.trigger.clone());
            fx.update_with_contestants_and_events(
                &snapshot,
                &snapshot.events,
                &config.contestants,
                trig,
            );
            if active_slowmo_zoom > 1.0 {
                fx.apply_slowmo_zoom(active_slowmo_zoom);
            }
            if let Err(err) = pipe_single_frame(
                renderer,
                &mut stdin,
                config,
                &snapshot,
                &fx,
                options,
                output_frame,
                observer,
                frame_preview,
                preview_frames,
            ) {
                pipe_error = Some(err);
                break 'render_loop;
            }
            output_frame = output_frame.saturating_add(1);

            for _ in 0..entry.extra_holds {
                fx.step_hitstop_hold();
                if active_slowmo_zoom > 1.0 {
                    fx.apply_slowmo_zoom(active_slowmo_zoom);
                }
                if let Err(err) = pipe_single_frame(
                    renderer,
                    &mut stdin,
                    config,
                    &snapshot,
                    &fx,
                    options,
                    output_frame,
                    observer,
                    frame_preview,
                    preview_frames,
                ) {
                    pipe_error = Some(err);
                    break 'render_loop;
                }
                output_frame = output_frame.saturating_add(1);
            }
        }
        prev_snapshot = snapshot;
        current_opt = next_snapshot;
    }

    // Always close stdin before waiting so ffmpeg flushes and terminates cleanly.
    drop(stdin);

    let status = child
        .wait()
        .map_err(|err| RenderError::FfmpegPipe(format!("failed waiting on ffmpeg: {err}")))?;
    let stderr_output = stderr_handle
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();

    // Explicitly drop temp WAV guards after ffmpeg has finished reading them.
    drop(prepared.sfx_guard);
    drop(prepared.announcer_guard);

    finish_ffmpeg_status(status, &stderr_output, pipe_error)?;

    Ok(ExportSummary {
        out_path: options.out_path.clone(),
        seed,
        width,
        height,
        total_frames: output_frames,
        duration_secs: (output_frames as f32) * FIXED_DT,
        audio_enabled: preview.is_none()
            && (options.enable_audio
                || options.bgm_path.is_some()
                || options.voice_bank_dir.is_some()),
        winner_id: prepared.winner_id,
        start_tick: prepared.timeline.start_tick,
        first_contact_tick: prepared.first_contact_tick,
        final_state_hash: prepared.final_state_hash,
        hitstop: prepared.timeline.stats,
        slowmo_lead_frames: prepared.timeline.stats.slowmo_frames,
        follow_through_frames,
        follow_through_duration_secs,
        follow_through_arc_deg,
    })
}

#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
fn pipe_single_frame(
    renderer: &mut OffscreenRenderer,
    stdin: &mut impl Write,
    config: &MatchConfig,
    snapshot: &sim_core::RenderSnapshot,
    fx: &FxState,
    options: &ExportOptions,
    output_frame: u64,
    observer: &mut Option<&mut dyn CaptureObserver>,
    preview: Option<PreviewFrameState<'_>>,
    preview_frames: &mut Option<&mut dyn PreviewFrameObserver>,
) -> Result<(), RenderError> {
    if preview.is_some_and(|state| {
        output_frame < state.options.first_frame || output_frame > state.options.last_frame
    }) {
        return Ok(());
    }
    let output_t_secs = (output_frame as f32) * FIXED_DT;
    let hook_overlay = options
        .hook_callout
        .as_deref()
        .map(|text| HookCalloutOverlay {
            text,
            output_t_secs,
            duration_secs: options.hook_callout_duration_secs,
        });
    let selection = preview.and_then(|state| {
        let mode = match state.options.view {
            PreviewViewMode::Match => return None,
            PreviewViewMode::IsolatedCast => DiagnosticLayerMode::IsolatedCast,
            PreviewViewMode::OverlayOnly => DiagnosticLayerMode::OverlayOnly,
        };
        Some(PreviewSelection {
            runner_id: &state.options.runner_id,
            context_runner_id: state.options.context_runner_id.as_deref(),
            mode,
            draw_signature: state.occurrence_active,
            owner_projectiles: state.options.owner_projectiles,
            global_fx: state.options.global_fx,
        })
    });
    let rgba = renderer.render_frame_selected(
        &config.arena,
        &config.contestants,
        snapshot,
        fx,
        options.match_banner.as_deref(),
        hook_overlay,
        selection.as_ref(),
    )?;
    stdin.write_all(rgba).map_err(|err| {
        RenderError::FfmpegPipe(format!("failed writing RGBA frame to ffmpeg stdin: {err}"))
    })?;
    #[cfg(test)]
    parity_reference::frame(output_frame, rgba);
    if preview.is_none()
        && let Some(observer) = observer.as_deref_mut()
    {
        let (width, height) = RenderConfig::new(options.aspect).dimensions();
        observer.frame(output_frame, width, height, rgba);
    }
    if let Some(frames) = preview_frames.as_deref_mut() {
        let (width, height) = RenderConfig::new(options.aspect).dimensions();
        frames.frame(output_frame, width, height, rgba);
    }
    Ok(())
}

fn build_ko_hold_snapshot(
    prev: &sim_core::RenderSnapshot,
    ko_snap: &sim_core::RenderSnapshot,
) -> sim_core::RenderSnapshot {
    let mut display = ko_snap.clone();
    for body in &mut display.bodies {
        if body.eliminated
            && let Some(prev_body) = prev
                .bodies
                .iter()
                .find(|b| b.id == body.id && !b.eliminated)
        {
            body.position = prev_body.position;
            body.velocity = prev_body.velocity;
            body.rotation_rad = prev_body.rotation_rad;
            body.weapon_angle = prev_body.weapon_angle;
            body.weapon_scale = prev_body.weapon_scale;
            body.eliminated = false;
            body.hp = 0.0;
        }
    }
    display
}

/// Renders a custom 60 FPS screen-space scene (`total_frames` frames) via `renderer` and encodes
/// a concat-compatible MP4 (`h264 yuv420p` + `aac 48000 Hz stereo 192k`, uniform timescale).
///
/// Always produces both video and audio streams (writing silent 48 kHz PCM when both
/// `announcer_track` and `audio.bgm_path` are absent) so `ffmpeg -f concat -c copy` remains
/// 100% glitch-free alongside match segments.
///
/// # Errors
/// Returns [`RenderError`] if `total_frames == 0`, options are invalid, GPU readback fails, or
/// `ffmpeg` exits non-zero.
#[allow(clippy::cast_precision_loss)]
pub fn export_custom_scene_to_mp4<F>(
    renderer: &mut OffscreenRenderer,
    total_frames: u64,
    out_path: &Path,
    announcer_track: Option<&AnnouncerTrack>,
    audio: &SceneAudioOptions,
    mut build_frame: F,
) -> Result<SceneExportSummary, RenderError>
where
    F: FnMut(&mut MeshBuilder, Camera2D, u64, u64),
{
    if total_frames == 0 {
        return Err(RenderError::InvalidConfig {
            field: "total_frames",
            reason: String::from("scene total_frames must be at least 1"),
        });
    }
    validate_out_path(out_path)?;
    validate_scene_audio_options(audio)?;
    ensure_parent_dir(out_path)?;

    let render_config = renderer.config();
    let (width, height) = render_config.dimensions();

    // Write either the provided announcer WAV or a silent exact-duration WAV when BGM is absent,
    // guaranteeing every segment has an identical 48 kHz stereo AAC audio stream for concat.
    let announcer_guard = if let Some(track) = announcer_track {
        let guard = TempFileGuard::new_unique_wav("scene_ann", total_frames);
        track.write_wav(guard.path())?;
        Some(guard)
    } else if audio.bgm_path.is_none() {
        let silent = AudioTrack::new(total_frames);
        let guard = TempFileGuard::new_unique_wav("scene_silent", total_frames);
        silent.write_wav(guard.path())?;
        Some(guard)
    } else {
        None
    };

    let has_real_announcer = announcer_track.is_some();
    let mut ffmpeg_cmd = build_scene_ffmpeg_command(
        width,
        height,
        render_config.fps,
        total_frames,
        announcer_guard.as_ref().map(TempFileGuard::path),
        has_real_announcer,
        audio,
        out_path,
    );

    let mut child = spawn_ffmpeg(&mut ffmpeg_cmd)?;
    let stderr_handle = spawn_stderr_drain(child.stderr.take());
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| RenderError::FfmpegPipe(String::from("failed to open ffmpeg stdin")))?;

    let mut pipe_error: Option<RenderError> = None;
    for frame_idx in 0..total_frames {
        match renderer.render_custom_frame(|mesh, cam| {
            build_frame(mesh, cam, frame_idx, total_frames);
        }) {
            Ok(rgba) => {
                if let Err(err) = stdin.write_all(rgba) {
                    pipe_error = Some(RenderError::FfmpegPipe(format!(
                        "failed writing RGBA scene frame to ffmpeg stdin: {err}"
                    )));
                    break;
                }
            }
            Err(err) => {
                pipe_error = Some(err);
                break;
            }
        }
    }

    drop(stdin);
    let status = child
        .wait()
        .map_err(|err| RenderError::FfmpegPipe(format!("failed waiting on ffmpeg: {err}")))?;
    let stderr_output = stderr_handle
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    drop(announcer_guard);

    finish_ffmpeg_status(status, &stderr_output, pipe_error)?;

    Ok(SceneExportSummary {
        out_path: out_path.to_path_buf(),
        width,
        height,
        total_frames,
        duration_secs: (total_frames as f32) * FIXED_DT,
    })
}

/// Concatenates an ordered FFmpeg concat demuxer list (`concat_list.txt`) into `out_path` using
/// zero-reencode stream copy (`-c copy -movflags +faststart`).
///
/// # Errors
/// Returns [`RenderError`] if `concat_list` is missing, `ffmpeg` is unavailable, or `ffmpeg` fails.
pub fn concat_segments_to_mp4(concat_list: &Path, out_path: &Path) -> Result<(), RenderError> {
    if !concat_list.is_file() {
        return Err(RenderError::InvalidConfig {
            field: "concat_list",
            reason: format!("concat list `{}` does not exist", concat_list.display()),
        });
    }
    validate_out_path(out_path)?;
    ensure_parent_dir(out_path)?;

    let output = Command::new("ffmpeg")
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
        ])
        .arg(concat_list)
        .args(["-c", "copy", "-movflags", "+faststart"])
        .arg(out_path)
        .output()
        .map_err(|err| {
            if err.kind() == ErrorKind::NotFound {
                RenderError::FfmpegNotFound
            } else {
                RenderError::FfmpegPipe(format!("failed to spawn ffmpeg concat: {err}"))
            }
        })?;

    if !output.status.success() {
        return Err(RenderError::FfmpegFailed {
            exit_code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        });
    }
    Ok(())
}

/// Verifies via `ffprobe` that `path` contains both a valid video and a valid audio stream
/// and returns its container duration in seconds (used by `--resume` to reject truncated or
/// stream-incomplete MP4 files).
///
/// # Errors
/// Returns [`RenderError`] if `ffprobe` fails, either stream is missing, or duration is invalid.
pub fn probe_media_av_duration_secs(path: &Path) -> Result<f64, RenderError> {
    let duration = probe_media_duration_secs(path)?;
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(path)
        .output()
        .map_err(|err| {
            if err.kind() == ErrorKind::NotFound {
                RenderError::FfmpegNotFound
            } else {
                RenderError::FfmpegPipe(format!("failed to spawn ffprobe: {err}"))
            }
        })?;
    if !output.status.success() {
        return Err(RenderError::FfmpegFailed {
            exit_code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        });
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let has_video = stdout.lines().any(|l| l.trim() == "video");
    let has_audio = stdout.lines().any(|l| l.trim() == "audio");
    if !has_video || !has_audio {
        return Err(RenderError::FfmpegPipe(format!(
            "incomplete A/V streams in `{}` (video={has_video}, audio={has_audio})",
            path.display()
        )));
    }
    Ok(duration)
}

/// Probes the container duration of an MP4/media file in seconds via `ffprobe`.
///
/// # Errors
/// Returns [`RenderError`] if `ffprobe` cannot be executed, returns non-zero, or emits a
/// non-finite/non-positive duration.
pub fn probe_media_duration_secs(path: &Path) -> Result<f64, RenderError> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(path)
        .output()
        .map_err(|err| {
            if err.kind() == ErrorKind::NotFound {
                RenderError::FfmpegNotFound
            } else {
                RenderError::FfmpegPipe(format!("failed to spawn ffprobe: {err}"))
            }
        })?;

    if !output.status.success() {
        return Err(RenderError::FfmpegFailed {
            exit_code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        });
    }
    let raw = String::from_utf8_lossy(&output.stdout);
    let parsed: f64 = raw.trim().parse().map_err(|err| {
        RenderError::FfmpegPipe(format!(
            "failed to parse ffprobe duration `{}` for `{}`: {err}",
            raw.trim(),
            path.display()
        ))
    })?;
    if !parsed.is_finite() || parsed <= 0.0 {
        return Err(RenderError::FfmpegPipe(format!(
            "invalid probed duration {parsed} for `{}`",
            path.display()
        )));
    }
    Ok(parsed)
}

fn ensure_parent_dir(out_path: &Path) -> Result<(), RenderError> {
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| RenderError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    Ok(())
}

fn spawn_ffmpeg(cmd: &mut Command) -> Result<std::process::Child, RenderError> {
    cmd.spawn().map_err(|err| {
        if err.kind() == ErrorKind::NotFound {
            RenderError::FfmpegNotFound
        } else {
            RenderError::FfmpegPipe(format!("failed to spawn ffmpeg: {err}"))
        }
    })
}

fn spawn_stderr_drain(
    stderr: Option<std::process::ChildStderr>,
) -> Option<thread::JoinHandle<String>> {
    stderr.map(|mut stderr| {
        thread::spawn(move || {
            let mut buf = String::new();
            let _ = stderr.read_to_string(&mut buf);
            buf
        })
    })
}

fn finish_ffmpeg_status(
    status: std::process::ExitStatus,
    stderr_output: &str,
    pipe_error: Option<RenderError>,
) -> Result<(), RenderError> {
    if let Some(err) = pipe_error {
        if !status.success() && !stderr_output.trim().is_empty() {
            return Err(RenderError::FfmpegFailed {
                exit_code: status.code(),
                stderr: stderr_output.trim().to_owned(),
            });
        }
        return Err(err);
    }

    if !status.success() {
        return Err(RenderError::FfmpegFailed {
            exit_code: status.code(),
            stderr: stderr_output.trim().to_owned(),
        });
    }
    Ok(())
}

#[cfg(test)]
fn prepare_timeline_and_audio(
    config: &MatchConfig,
    compiled: &CompiledMatch,
    seed: u64,
    max_ticks: u64,
    options: &ExportOptions,
) -> Result<PreparedTimeline, RenderError> {
    prepare_timeline_and_audio_inner(
        config,
        compiled,
        seed,
        max_ticks,
        options,
        &mut None,
        &mut None,
        PreparePassMode::ExportFiles,
    )
}

#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn prepare_timeline_and_audio_inner(
    config: &MatchConfig,
    compiled: &CompiledMatch,
    seed: u64,
    max_ticks: u64,
    options: &ExportOptions,
    observer: &mut Option<&mut dyn CaptureObserver>,
    audio_observer: &mut Option<&mut dyn AudioMixObserver>,
    pass_mode: PreparePassMode,
) -> Result<PreparedTimeline, RenderError> {
    let mut world = SimulationWorld::from_compiled(compiled, seed)?;
    let initial_snapshot = world.snapshot();
    if let Some(observer) = observer.as_deref_mut() {
        observer.initial_pre_step(&initial_snapshot);
    }
    let ordered_ids = hud_contestant_order(&initial_snapshot, &config.contestants);

    let effective_post_ko_ticks = if let Some(secs) = options.post_ko_secs {
        (f64::from(secs) * 60.0).round() as u64
    } else if options.voice_bank_dir.is_some() && options.post_ko_ticks == DEFAULT_POST_KO_TICKS {
        DEFAULT_ANNOUNCER_POST_KO_TICKS
    } else {
        options.post_ko_ticks
    };

    let mut event_timeline: Vec<(u64, Vec<sim_core::SimEvent>)> = Vec::new();
    let mut tick_records: Vec<SimTickRecord> = Vec::new();
    let mut sim_total_frames: u64 = 0;
    let mut remaining_tail: Option<u64> = None;
    let mut winner_id: Option<String> = None;
    let mut winner_hp_ratio: Option<f32> = None;
    let mut ko_tick: Option<u64> = None;
    let mut boss_enrage_sim_tick: Option<u64> = None;
    let mut first_contact_tick: Option<u64> = None;
    let mut final_state_hash: Option<String> = None;
    let mut prev_snapshot = initial_snapshot.clone();
    let mut last_combat_snapshot = initial_snapshot;

    for frame_idx in 0..max_ticks {
        let snapshot = world.step_tick();
        sim_total_frames = frame_idx + 1;
        #[cfg(test)]
        parity_reference::simulation(&snapshot);
        if let Some(observer) = observer.as_deref_mut() {
            observer.simulation(frame_idx, &snapshot);
        }

        if first_contact_tick.is_none()
            && snapshot.events.iter().any(|ev| {
                matches!(
                    ev,
                    SimEvent::Parry { .. }
                        | SimEvent::Impact { .. }
                        | SimEvent::ProjectileHit { .. }
                        | SimEvent::WallSlam { .. }
                )
            })
        {
            first_contact_tick = Some(frame_idx);
        }

        if boss_enrage_sim_tick.is_none()
            && snapshot.events.iter().any(|ev| match ev {
                SimEvent::Enraged { runner_id, .. } => config.contestants.iter().any(|c| {
                    c.id == *runner_id
                        && (c.role == FighterRole::RaidBoss || c.team_id == Some(BOSS_TEAM_ID))
                }),
                _ => false,
            })
        {
            boss_enrage_sim_tick = Some(frame_idx);
        }

        if remaining_tail.is_none() {
            last_combat_snapshot = snapshot.clone();
        }

        tick_records.push(SimTickRecord {
            sim_index: frame_idx,
            core_hit_stop_ticks: snapshot.hit_stop_ticks,
            trigger: classify_tick_hitstop(Some(&prev_snapshot), &snapshot),
        });

        if options.enable_audio && !snapshot.events.is_empty() {
            event_timeline.push((frame_idx, snapshot.events.clone()));
        }

        let is_finished = snapshot.stats.is_finished;
        let snap_winner = snapshot.stats.winner_id.clone();
        prev_snapshot = snapshot;

        if let Some(ref mut tail) = remaining_tail {
            if *tail == 0 {
                break;
            }
            *tail -= 1;
        } else if is_finished {
            winner_hp_ratio = last_combat_snapshot
                .bodies
                .iter()
                .find(|b| snap_winner.as_deref() == Some(b.id.as_str()))
                .or_else(|| last_combat_snapshot.bodies.iter().find(|b| !b.eliminated))
                .and_then(|b| {
                    if b.max_hp.is_finite() && b.max_hp > 0.0 && b.hp.is_finite() {
                        Some((b.hp / b.max_hp).clamp(0.0, 1.0))
                    } else {
                        None
                    }
                });
            winner_id = snap_winner;
            ko_tick = Some(frame_idx);
            final_state_hash = Some(last_combat_snapshot.state_hash_sha256());
            if effective_post_ko_ticks == 0 {
                break;
            }
            remaining_tail = Some(effective_post_ko_ticks.saturating_sub(1));
        }
    }

    let final_state_hash =
        final_state_hash.unwrap_or_else(|| last_combat_snapshot.state_hash_sha256());

    // If the match finished near `max_ticks` and we still have tail ticks requested,
    // extend `sim_total_frames` cleanly up to `effective_post_ko_ticks` beyond KO so banners &
    // announcer callouts play out cleanly.
    if let Some(tail_left) = remaining_tail
        && tail_left > 0
    {
        for _ in 0..tail_left {
            let frame_idx = sim_total_frames;
            let snapshot = world.step_tick();
            sim_total_frames += 1;
            #[cfg(test)]
            parity_reference::simulation(&snapshot);
            if let Some(observer) = observer.as_deref_mut() {
                observer.simulation(frame_idx, &snapshot);
            }
            tick_records.push(SimTickRecord {
                sim_index: frame_idx,
                core_hit_stop_ticks: snapshot.hit_stop_ticks,
                trigger: classify_tick_hitstop(Some(&prev_snapshot), &snapshot),
            });
            if options.enable_audio && !snapshot.events.is_empty() {
                event_timeline.push((frame_idx, snapshot.events.clone()));
            }
            prev_snapshot = snapshot;
        }
    }

    let start_tick =
        compute_pre_contact_start_tick(first_contact_tick, options.pre_contact_lead_secs)
            .min(sim_total_frames.saturating_sub(1));
    let timeline = build_expanded_timeline_from_records(&tick_records, start_tick, ko_tick);
    if let Some(observer) = observer.as_deref_mut() {
        observer.timeline(&timeline);
    }
    let output_frames = timeline.output_frames;
    let output_duration_secs = (output_frames as f64) / 60.0;
    let short_tail_fade_secs =
        compute_short_tail_fade_secs(options.post_ko_secs, output_duration_secs);
    let short_tail_fade_samples =
        (short_tail_fade_secs * f64::from(AUDIO_SAMPLE_RATE)).round() as usize;
    let is_case_a = options.voice_bank_dir.is_none() && options.bgm_path.is_none();

    let (sfx_guard, audio_route, diagnostic_track) = if options.enable_audio {
        let mut track = AudioTrack::for_match(output_frames, seed, &config.contestants)
            .with_physics(config.physics)
            .with_ultimate_mode(config.rules.ultimate_mode);
        let half_w = config.arena.width_meters * 0.5;
        let mut mixer_batch_ordinal = 0_u64;
        for (sim_idx, events) in &event_timeline {
            let Some(entry) = timeline.entry_for_sim_index(*sim_idx) else {
                if let Some(observer) = observer.as_deref_mut() {
                    for ordinal in 0..events.len() {
                        observer.trimmed_event(*sim_idx, ordinal);
                    }
                }
                continue;
            };
            if (entry.is_ko_split || entry.is_mini_ko_split) && entry.extra_holds > 0 {
                let (blow_events, elim_events): (Vec<SimEvent>, Vec<SimEvent>) = events
                    .iter()
                    .cloned()
                    .partition(|ev| !matches!(ev, SimEvent::Eliminated { .. }));
                let tier = if entry.is_ko_split {
                    HitstopTier::Ko
                } else {
                    HitstopTier::MiniKo
                };
                mix_capture_batch(
                    &mut track,
                    entry.start_render_frame,
                    &blow_events,
                    events,
                    half_w,
                    tier,
                    *sim_idx,
                    &mut mixer_batch_ordinal,
                    AudioBatchKind::Blow,
                    observer,
                    audio_observer,
                );
                let shatter_frame = entry
                    .start_render_frame
                    .saturating_add(u64::from(entry.extra_holds));
                let shatter_tier = if entry.is_ko_split {
                    HitstopTier::None
                } else {
                    HitstopTier::MiniKo
                };
                mix_capture_batch(
                    &mut track,
                    shatter_frame,
                    &elim_events,
                    events,
                    half_w,
                    shatter_tier,
                    *sim_idx,
                    &mut mixer_batch_ordinal,
                    AudioBatchKind::Elimination,
                    observer,
                    audio_observer,
                );
            } else {
                mix_capture_batch(
                    &mut track,
                    entry.start_render_frame,
                    events,
                    events,
                    half_w,
                    entry.trigger.tier,
                    *sim_idx,
                    &mut mixer_batch_ordinal,
                    AudioBatchKind::All,
                    observer,
                    audio_observer,
                );
            }
        }
        if is_case_a && short_tail_fade_samples > 0 {
            track.apply_tail_fade_out(short_tail_fade_samples);
        }
        let guard = TempFileGuard::new_unique_wav("sfx", seed);
        track.write_wav(guard.path())?;
        #[cfg(test)]
        parity_reference::wav(guard.path());
        let route = if is_case_a {
            MasteredSfxRoute::DirectAacInput
        } else {
            MasteredSfxRoute::AutomixInput
        };
        if let Some(observer) = observer.as_deref_mut() {
            observer.mastered_sfx(guard.path(), route);
        }
        let diag_track = match pass_mode {
            PreparePassMode::ExportFiles => None,
            PreparePassMode::DiagnosticTrack => Some(track),
        };
        (Some(guard), Some(route), diag_track)
    } else {
        (None, None, None)
    };

    let announcer_guard = if pass_mode == PreparePassMode::ExportFiles
        && let Some(voice_bank_dir) = &options.voice_bank_dir
    {
        let raid_mode = is_raid_layout(&config.contestants, &last_combat_snapshot);
        let (left_id, right_id) = if raid_mode {
            let boss_id = config
                .contestants
                .iter()
                .find(|c| c.role == FighterRole::RaidBoss || c.team_id == Some(BOSS_TEAM_ID))
                .map(|c| c.id.clone())
                .or_else(|| ordered_ids.first().cloned());
            let first_raider_id = ordered_ids
                .iter()
                .find(|id| Some((*id).as_str()) != boss_id.as_deref())
                .cloned();
            (boss_id, first_raider_id)
        } else {
            (ordered_ids.first().cloned(), ordered_ids.get(1).cloned())
        };
        let raid_winner_clip_id = if raid_mode {
            match last_combat_snapshot.stats.winning_team {
                Some(t) if t == BOSS_TEAM_ID => Some(String::from("boss_wins")),
                Some(t) if t == RAIDER_TEAM_ID => Some(String::from("raiders_win")),
                _ => None,
            }
        } else {
            None
        };
        let effective_intro_mode = resolve_effective_intro_announcer(
            &config.contestants,
            options.intro_announcer,
            options.pre_contact_lead_secs,
        );
        let output_ko_tick = timeline.ko_shatter_frame;
        let phase_two_tick = boss_enrage_sim_tick
            .and_then(|sim_idx| timeline.entry_for_sim_index(sim_idx))
            .map(|entry| entry.start_render_frame);
        let mini_ko_ticks: Vec<u64> = tick_records
            .iter()
            .filter_map(|rec| {
                let entry = timeline.entry_for_sim_index(rec.sim_index)?;
                if entry.is_mini_ko_split {
                    Some(
                        entry
                            .start_render_frame
                            .saturating_add(u64::from(entry.extra_holds)),
                    )
                } else {
                    None
                }
            })
            .collect();
        let spec = AnnouncerSpec {
            total_frames: output_frames,
            left_fallback_id: left_id
                .as_deref()
                .and_then(|id| weapon_fallback_id(&config.contestants, id)),
            right_fallback_id: right_id
                .as_deref()
                .and_then(|id| weapon_fallback_id(&config.contestants, id)),
            winner_fallback_id: winner_id
                .as_deref()
                .and_then(|id| weapon_fallback_id(&config.contestants, id)),
            left_id,
            right_id,
            winner_id: winner_id.clone(),
            winner_hp_ratio,
            match_seed: seed,
            ko_tick: output_ko_tick,
            intro_mode: effective_intro_mode,
            raid_winner_clip_id,
            phase_two_tick,
            mini_ko_ticks,
        };
        let (ko_mode, ann_fade_samples) = if options.post_ko_secs.is_some() {
            (MatchKoAnnouncer::FitWindow, GENTLE_TAIL_FADE_OUT_SAMPLES)
        } else {
            (MatchKoAnnouncer::Full, TAIL_FADE_OUT_SAMPLES)
        };
        let track =
            AnnouncerTrack::assemble_with_options(voice_bank_dir, &spec, ko_mode, ann_fade_samples);
        let guard = TempFileGuard::new_unique_wav("announcer", seed);
        track.write_wav(guard.path())?;
        Some(guard)
    } else {
        None
    };

    Ok(PreparedTimeline {
        sim_total_frames,
        timeline,
        first_contact_tick,
        winner_id,
        final_state_hash,
        sfx_guard,
        announcer_guard,
        audio_route,
        diagnostic_track,
    })
}

#[allow(clippy::too_many_arguments)]
fn mix_capture_batch(
    track: &mut AudioTrack,
    output_frame: u64,
    batch: &[SimEvent],
    original: &[SimEvent],
    half_width: f32,
    tier: HitstopTier,
    source_index: u64,
    mixer_batch_ordinal: &mut u64,
    batch_kind: AudioBatchKind,
    observer: &mut Option<&mut dyn CaptureObserver>,
    audio_observer: &mut Option<&mut dyn AudioMixObserver>,
) {
    if observer.is_some() || audio_observer.is_some() {
        let original_ordinals: Vec<usize> = original
            .iter()
            .enumerate()
            .filter(|(_, event)| match batch_kind {
                AudioBatchKind::All => true,
                AudioBatchKind::Blow => !matches!(event, SimEvent::Eliminated { .. }),
                AudioBatchKind::Elimination => matches!(event, SimEvent::Eliminated { .. }),
            })
            .map(|(ordinal, _)| ordinal)
            .collect();
        let ctx = AudioBatchContext {
            source_index,
            mixer_batch_ordinal: *mixer_batch_ordinal,
            batch_kind,
            output_frame,
            arena_half_width: half_width,
            tier,
        };
        if let Some(observer) = observer.as_deref_mut() {
            let mut cb = |ordinal_in_batch: usize, emitted_voices: usize| {
                if let Some(&original_ordinal) = original_ordinals.get(ordinal_in_batch) {
                    observer.audio_event(&AudioEventObservation {
                        source_index,
                        original_ordinal,
                        mixer_batch_ordinal: *mixer_batch_ordinal,
                        ordinal_in_batch,
                        batch_kind,
                        output_frame,
                        emitted_voices,
                    });
                }
            };
            track.mix_frame_events_capture_and_diag(
                &ctx,
                batch,
                &original_ordinals,
                Some(&mut cb),
                audio_observer,
            );
        } else {
            track.mix_frame_events_capture_and_diag(
                &ctx,
                batch,
                &original_ordinals,
                None,
                audio_observer,
            );
        }
    } else {
        track.mix_frame_events_with_tier(output_frame, batch, half_width, tier);
    }
    *mixer_batch_ordinal = mixer_batch_ordinal.saturating_add(1);
}

#[cfg(test)]
mod parity_reference {
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::path::Path;

    use sim_core::{RenderSnapshot, SimEvent};

    use crate::capture::{AudioEventObservation, CaptureObserver, MasteredSfxRoute};
    use crate::hitstop::ExpandedTimeline;

    #[derive(Default)]
    pub(super) struct Data {
        pub snapshots: Vec<(String, Vec<SimEvent>)>,
        pub frames: BTreeMap<u64, Vec<u8>>,
        pub wav: Option<Vec<u8>>,
        pub wav_route: Option<MasteredSfxRoute>,
        pub audio_events: Vec<AudioEventObservation>,
        pub trimmed_events: Vec<(u64, usize)>,
        pub timeline: Option<ExpandedTimeline>,
    }

    impl Data {
        fn snapshot(&mut self, snapshot: &RenderSnapshot) {
            self.snapshots
                .push((snapshot.state_hash_sha256(), snapshot.events.clone()));
        }

        fn rgba(&mut self, frame: u64, rgba: &[u8]) {
            if matches!(frame, 0 | 25 | 64) {
                self.frames.insert(frame, rgba.to_vec());
            }
        }
    }

    thread_local! {
        static REFERENCE: RefCell<Option<Data>> = const { RefCell::new(None) };
    }

    pub(super) fn start() {
        REFERENCE.with(|data| *data.borrow_mut() = Some(Data::default()));
    }
    pub(super) fn take() -> Option<Data> {
        REFERENCE.with(|data| data.borrow_mut().take())
    }
    pub(super) fn simulation(snapshot: &RenderSnapshot) {
        REFERENCE.with(|data| {
            if let Some(data) = data.borrow_mut().as_mut() {
                data.snapshot(snapshot);
            }
        });
    }
    pub(super) fn frame(frame: u64, rgba: &[u8]) {
        REFERENCE.with(|data| {
            if let Some(data) = data.borrow_mut().as_mut() {
                data.rgba(frame, rgba);
            }
        });
    }
    pub(super) fn wav(path: &Path) {
        REFERENCE.with(|data| {
            if let Some(data) = data.borrow_mut().as_mut() {
                data.wav = std::fs::read(path).ok();
            }
        });
    }

    impl CaptureObserver for Data {
        fn simulation(&mut self, _: u64, snapshot: &RenderSnapshot) {
            self.snapshot(snapshot);
        }
        fn timeline(&mut self, timeline: &ExpandedTimeline) {
            self.timeline = Some(timeline.clone());
        }
        fn audio_event(&mut self, event: &AudioEventObservation) {
            self.audio_events.push(event.clone());
        }
        fn trimmed_event(&mut self, source_index: u64, original_ordinal: usize) {
            self.trimmed_events.push((source_index, original_ordinal));
        }
        fn mastered_sfx(&mut self, path: &Path, route: MasteredSfxRoute) {
            self.wav = std::fs::read(path).ok();
            self.wav_route = Some(route);
        }
        fn frame(&mut self, frame: u64, _: u32, _: u32, rgba: &[u8]) {
            self.rgba(frame, rgba);
        }
    }
}

fn weapon_fallback_id(contestants: &[ContestantConfig], contestant_id: &str) -> Option<String> {
    contestants
        .iter()
        .find(|c| c.id == contestant_id)
        .map(|c| c.weapon.id.clone())
}

#[allow(clippy::cast_precision_loss)]
fn build_ffmpeg_command(
    width: u32,
    height: u32,
    fps: u32,
    total_frames: u64,
    sfx_wav: Option<&Path>,
    announcer_wav: Option<&Path>,
    options: &ExportOptions,
) -> Command {
    let mut cmd = Command::new("ffmpeg");
    cmd.arg("-y")
        .arg("-hide_banner")
        .arg("-loglevel")
        .arg("error")
        .arg("-f")
        .arg("rawvideo")
        .arg("-pix_fmt")
        .arg("rgba")
        .arg("-s")
        .arg(format!("{width}x{height}"))
        .arg("-r")
        .arg(fps.to_string())
        .arg("-i")
        .arg("pipe:0");

    let bgm_path = options.bgm_path.as_deref();

    // Case A (no voice bank & no BGM): legacy audio pipeline with standardized BT.709/SAR `-vf`.
    if announcer_wav.is_none() && bgm_path.is_none() {
        configure_legacy_ffmpeg_args(&mut cmd, width, height, sfx_wav, &options.out_path);
        return cmd;
    }

    // Case B (auto-mix with voice bank and/or BGM): wire inputs dynamically and build filtergraph.
    let mut next_input_idx = 1_usize;
    let sfx_idx = sfx_wav.map(|wav_path| {
        cmd.arg("-i").arg(wav_path);
        let idx = next_input_idx;
        next_input_idx += 1;
        idx
    });
    let announcer_idx = announcer_wav.map(|wav_path| {
        cmd.arg("-i").arg(wav_path);
        let idx = next_input_idx;
        next_input_idx += 1;
        idx
    });
    let bgm_idx = bgm_path.map(|bgm| {
        // `-vn` strips embedded album cover art in MP3/FLAC BGM tracks so it can never
        // corrupt the video stream or stall FFmpeg.
        cmd.arg("-vn").arg("-stream_loop").arg("-1");
        if options.bgm_start_secs > 0.0 {
            cmd.arg("-ss").arg(format!("{:.3}", options.bgm_start_secs));
        }
        cmd.arg("-i").arg(bgm);
        let idx = next_input_idx;
        next_input_idx += 1;
        idx
    });

    let duration_secs = (total_frames as f64) / f64::from(fps.max(1));
    let audio_filter =
        build_automix_filter_complex(sfx_idx, announcer_idx, bgm_idx, duration_secs, options);
    let filter = format!("[0:v]{VIDEO_COLOR_FILTER}[vout];{audio_filter}");

    cmd.arg("-filter_complex")
        .arg(filter)
        .arg("-map")
        .arg("[vout]")
        .arg("-map")
        .arg("[aout]");
    append_video_encode_args(&mut cmd, width, height);
    cmd.args(["-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k"])
        .args(["-movflags", "+faststart", "-shortest"])
        .arg(&options.out_path);

    cmd.stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    cmd
}

fn configure_legacy_ffmpeg_args(
    cmd: &mut Command,
    width: u32,
    height: u32,
    sfx_wav: Option<&Path>,
    out_path: &Path,
) {
    if let Some(wav_path) = sfx_wav {
        cmd.arg("-i").arg(wav_path);
        cmd.args(["-vf", VIDEO_COLOR_FILTER]);
        append_video_encode_args(cmd, width, height);
        cmd.args([
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            "-shortest",
        ])
        .arg(out_path);
    } else {
        cmd.args(["-vf", VIDEO_COLOR_FILTER]);
        append_video_encode_args(cmd, width, height);
        cmd.args(["-movflags", "+faststart"]).arg(out_path);
    }
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
}

fn aspect_flag_for_dimensions(width: u32, height: u32) -> String {
    let w = u64::from(width);
    let h = u64::from(height);
    if w > 0 && h > 0 {
        if w * 16 == h * 9 {
            return String::from("9:16");
        }
        if w * 9 == h * 16 {
            return String::from("16:9");
        }
    }
    format!("{width}:{height}")
}

fn append_video_encode_args(cmd: &mut Command, width: u32, height: u32) {
    let aspect = aspect_flag_for_dimensions(width, height);
    cmd.args([
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-profile:v",
        "high",
        "-level:v",
        "4.2",
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-aspect",
        &aspect,
        "-r",
        "60",
        "-fps_mode",
        "cfr",
        "-g",
        "60",
        "-keyint_min",
        "60",
        "-sc_threshold",
        "0",
        "-video_track_timescale",
        "60000",
    ]);
}

#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
fn build_scene_ffmpeg_command(
    width: u32,
    height: u32,
    fps: u32,
    total_frames: u64,
    audio_wav: Option<&Path>,
    has_real_announcer: bool,
    audio: &SceneAudioOptions,
    out_path: &Path,
) -> Command {
    let mut cmd = Command::new("ffmpeg");
    cmd.arg("-y")
        .arg("-hide_banner")
        .arg("-loglevel")
        .arg("error")
        .arg("-f")
        .arg("rawvideo")
        .arg("-pix_fmt")
        .arg("rgba")
        .arg("-s")
        .arg(format!("{width}x{height}"))
        .arg("-r")
        .arg(fps.to_string())
        .arg("-i")
        .arg("pipe:0");

    let mut next_idx = 1_usize;
    let wav_idx = audio_wav.map(|p| {
        cmd.arg("-i").arg(p);
        let idx = next_idx;
        next_idx += 1;
        idx
    });
    let bgm_idx = audio.bgm_path.as_deref().map(|bgm| {
        cmd.arg("-vn").arg("-stream_loop").arg("-1");
        if audio.bgm_start_secs > 0.0 {
            cmd.arg("-ss").arg(format!("{:.3}", audio.bgm_start_secs));
        }
        cmd.arg("-i").arg(bgm);
        let idx = next_idx;
        next_idx += 1;
        idx
    });

    let duration_secs = (total_frames as f64) / f64::from(fps.max(1));
    let audio_filter =
        build_scene_audio_filter(wav_idx, has_real_announcer, bgm_idx, duration_secs, audio);
    let filter = format!("[0:v]{VIDEO_COLOR_FILTER}[vout];{audio_filter}");

    cmd.arg("-filter_complex")
        .arg(filter)
        .arg("-map")
        .arg("[vout]")
        .arg("-map")
        .arg("[aout]");
    append_video_encode_args(&mut cmd, width, height);
    cmd.args(["-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k"])
        .args(["-movflags", "+faststart", "-shortest"])
        .arg(out_path);

    cmd.stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    cmd
}

/// Builds a concat-safe, click-free audio filtergraph for non-match tournament scenes.
///
/// Intentionally omits single-pass `loudnorm` so short BGM-only scenes (Bracket Intro/Transition)
/// preserve uniform loudness relative to Match segments.
fn build_scene_audio_filter(
    wav_idx: Option<usize>,
    has_real_announcer: bool,
    bgm_idx: Option<usize>,
    duration_secs: f64,
    audio: &SceneAudioOptions,
) -> String {
    let mut stages: Vec<String> = Vec::with_capacity(6);
    let fade_out_bgm = duration_secs.min(0.8);
    let fade_start_bgm = (duration_secs - fade_out_bgm).max(0.0);

    if let Some(i) = bgm_idx {
        stages.push(format!(
            "[{i}:a]aformat=sample_rates=48000:channel_layouts=stereo,atrim=0:{duration_secs:.6},asetpts=PTS-STARTPTS,volume={:.2}dB,afade=t=in:st=0:d=0.05,afade=t=out:st={fade_start_bgm:.6}:d={fade_out_bgm:.6}[bgm_in]",
            audio.bgm_db
        ));
    }

    let master_in = match (wav_idx, bgm_idx) {
        (Some(w_idx), Some(_)) if has_real_announcer => {
            stages.push(format!(
                "[{w_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={:.2}dB,asplit=2[ann_mix][ann_sc]",
                audio.announcer_db
            ));
            stages.push(String::from(
                "[bgm_in][ann_sc]sidechaincompress=threshold=0.04:ratio=1.8:attack=15:release=180:knee=2.8:makeup=1[bgm_ducked]",
            ));
            stages.push(String::from(
                "[ann_mix][bgm_ducked]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[mixed]",
            ));
            "[mixed]"
        }
        (Some(w_idx), None) => {
            let gain = if has_real_announcer {
                audio.announcer_db
            } else {
                0.0
            };
            stages.push(format!(
                "[{w_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={gain:.2}dB[ann_only]"
            ));
            "[ann_only]"
        }
        (_, Some(_)) => "[bgm_in]",
        (None, None) => {
            stages.push(String::from("anullsrc=r=48000:cl=stereo[silent_src]"));
            "[silent_src]"
        }
    };

    let micro_fade = duration_secs.min(0.015);
    let micro_out_start = (duration_secs - micro_fade).max(0.0);
    stages.push(format!(
        "{master_in}lowpass=f=16500,alimiter=limit=0.80:level=false:attack=5:release=50,apad,atrim=0:{duration_secs:.6},asetpts=PTS-STARTPTS,afade=t=in:st=0:d={micro_fade:.6},afade=t=out:st={micro_out_start:.6}:d={micro_fade:.6}[aout]"
    ));
    stages.join(";")
}

/// Builds the FFmpeg `-filter_complex` graph for Case B auto-mix (per-track gain, BGM trim &
/// `1.2 s` fade-out, Announcer sidechain auto-ducking on BGM & SFX, `amix`, and `-14 LUFS`
/// loudnorm + true-peak ceiling).
fn build_automix_filter_complex(
    sfx_idx: Option<usize>,
    announcer_idx: Option<usize>,
    bgm_idx: Option<usize>,
    duration_secs: f64,
    options: &ExportOptions,
) -> String {
    let mut stages: Vec<String> = Vec::with_capacity(8);

    if let Some(i) = sfx_idx {
        stages.push(format!(
            "[{i}:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={:.2}dB[sfx_in]",
            options.sfx_db
        ));
    }

    if let Some(i) = bgm_idx {
        let fade_dur = duration_secs.min(BGM_FADE_OUT_SECS);
        let fade_start = (duration_secs - fade_dur).max(0.0);
        let bgm_gain = options.bgm_volume.map_or_else(
            || format!("volume={:.2}dB", options.bgm_db),
            |linear| format!("volume={linear:.4}"),
        );
        stages.push(format!(
            "[{i}:a]aformat=sample_rates=48000:channel_layouts=stereo,atrim=0:{duration_secs:.6},asetpts=PTS-STARTPTS,{bgm_gain},afade=t=out:st={fade_start:.6}:d={fade_dur:.6}[bgm_in]"
        ));
    }

    let duck_bgm = announcer_idx.is_some() && bgm_idx.is_some();
    let duck_sfx = announcer_idx.is_some() && sfx_idx.is_some();

    if let Some(i) = announcer_idx {
        let split_count = 1 + usize::from(duck_bgm) + usize::from(duck_sfx);
        if split_count == 1 {
            stages.push(format!(
                "[{i}:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={:.2}dB[ann_mix]",
                options.announcer_db
            ));
        } else {
            let mut split_labels = String::from("[ann_mix]");
            if duck_bgm {
                split_labels.push_str("[ann_sc_bgm]");
            }
            if duck_sfx {
                split_labels.push_str("[ann_sc_sfx]");
            }
            stages.push(format!(
                "[{i}:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={:.2}dB,asplit={split_count}{split_labels}",
                options.announcer_db
            ));
            if duck_bgm {
                // Single BGM ducking path: ducks BGM by ~5.0 dB while announcer speaks
                // (attack 15 ms, release 180 ms; no duplicate PCM ducking applied upstream).
                stages.push(String::from(
                    "[bgm_in][ann_sc_bgm]sidechaincompress=threshold=0.04:ratio=1.8:attack=15:release=180:knee=2.8:makeup=1[bgm_ducked]",
                ));
            }
            if duck_sfx {
                // Ducks SFX lightly by ~4-5 dB while announcer speaks for mobile speaker clarity.
                stages.push(String::from(
                    "[sfx_in][ann_sc_sfx]sidechaincompress=threshold=0.04:ratio=1.65:attack=10:release=180:knee=2.8:makeup=1[sfx_ducked]",
                ));
            }
        }
    }

    let mut mix_inputs: Vec<&str> = Vec::with_capacity(3);
    if sfx_idx.is_some() {
        mix_inputs.push(if duck_sfx { "[sfx_ducked]" } else { "[sfx_in]" });
    }
    if announcer_idx.is_some() {
        mix_inputs.push("[ann_mix]");
    }
    if bgm_idx.is_some() {
        mix_inputs.push(if duck_bgm { "[bgm_ducked]" } else { "[bgm_in]" });
    }

    let master_in = if mix_inputs.len() > 1 {
        stages.push(format!(
            "{}amix=inputs={}:duration=first:dropout_transition=0:normalize=0[mixed]",
            mix_inputs.concat(),
            mix_inputs.len()
        ));
        "[mixed]"
    } else {
        mix_inputs.first().copied().unwrap_or("[bgm_in]")
    };

    let tail_fade_secs = compute_short_tail_fade_secs(options.post_ko_secs, duration_secs);
    let tail_fade_suffix = if tail_fade_secs > 0.0 {
        let fade_start = (duration_secs - tail_fade_secs).max(0.0);
        format!(",afade=t=out:st={fade_start:.6}:d={tail_fade_secs:.6}")
    } else {
        String::new()
    };

    if options.loudnorm {
        // Normalize to mobile standard (-14 LUFS, -1.0 dBTP), resample back to 48 kHz after
        // loudnorm's internal 192 kHz processing, reconstruct contiguous sample timestamps before
        // timestamp-based trimming (avoiding loudnorm EOF flush PTS discontinuities when frame
        // count is not divisible by 6), roll off ultrasonic energy above AAC's 192k brickwall
        // before limiting, clamp peaks at -1.9 dB (`level=false`), and lock exact PCM duration to
        // `duration_secs` for drift-free `concat -c copy`.
        stages.push(format!(
            "{master_in}loudnorm=I=-14:TP=-1.0:LRA=11,aresample=48000,asetpts=N/SR/TB,lowpass=f=16500,alimiter=limit=0.80:level=false:attack=5:release=50,apad,atrim=0:{duration_secs:.6},asetpts=PTS-STARTPTS{tail_fade_suffix}[aout]"
        ));
    } else {
        stages.push(format!(
            "{master_in}lowpass=f=16500,alimiter=limit=0.80:level=false:attack=5:release=50,apad,atrim=0:{duration_secs:.6},asetpts=PTS-STARTPTS{tail_fade_suffix}[aout]"
        ));
    }

    stages.join(";")
}

fn validate_out_path(out_path: &Path) -> Result<(), RenderError> {
    if out_path.as_os_str().is_empty() {
        return Err(RenderError::InvalidConfig {
            field: "out_path",
            reason: String::from("output video path must not be empty"),
        });
    }
    if out_path.is_dir() {
        return Err(RenderError::InvalidConfig {
            field: "out_path",
            reason: format!(
                "output path `{}` is an existing directory, expected a file path",
                out_path.display()
            ),
        });
    }
    Ok(())
}

fn validate_scene_audio_options(audio: &SceneAudioOptions) -> Result<(), RenderError> {
    if !audio.bgm_start_secs.is_finite() || audio.bgm_start_secs < 0.0 {
        return Err(RenderError::InvalidConfig {
            field: "bgm_start_secs",
            reason: format!(
                "bgm_start_secs must be finite and >= 0.0, got {}",
                audio.bgm_start_secs
            ),
        });
    }
    for (field, value) in [
        ("bgm_db", audio.bgm_db),
        ("announcer_db", audio.announcer_db),
    ] {
        if !value.is_finite() {
            return Err(RenderError::InvalidConfig {
                field,
                reason: format!("{field} must be finite, got {value}"),
            });
        }
    }
    if let Some(bgm) = &audio.bgm_path {
        if bgm.as_os_str().is_empty() {
            return Err(RenderError::InvalidConfig {
                field: "bgm_path",
                reason: String::from("bgm_path must not be empty"),
            });
        }
        if !bgm.exists() {
            return Err(RenderError::InvalidConfig {
                field: "bgm_path",
                reason: format!("BGM file `{}` does not exist", bgm.display()),
            });
        }
        if !bgm.is_file() {
            return Err(RenderError::InvalidConfig {
                field: "bgm_path",
                reason: format!("BGM path `{}` is not a regular file", bgm.display()),
            });
        }
    }
    Ok(())
}

fn validate_export_options(options: &ExportOptions) -> Result<(), RenderError> {
    validate_out_path(&options.out_path)?;
    if let Some(bgm_volume) = options.bgm_volume
        && (!bgm_volume.is_finite() || !(0.0..=1.0).contains(&bgm_volume))
    {
        return Err(RenderError::InvalidConfig {
            field: "bgm_volume",
            reason: format!("bgm_volume must be finite and within 0.0..=1.0, got {bgm_volume}"),
        });
    }
    if !options.bgm_start_secs.is_finite() || options.bgm_start_secs < 0.0 {
        return Err(RenderError::InvalidConfig {
            field: "bgm_start_secs",
            reason: format!(
                "bgm_start_secs must be finite and >= 0.0, got {}",
                options.bgm_start_secs
            ),
        });
    }
    for (field, value) in [
        ("bgm_db", options.bgm_db),
        ("sfx_db", options.sfx_db),
        ("announcer_db", options.announcer_db),
    ] {
        if !value.is_finite() {
            return Err(RenderError::InvalidConfig {
                field,
                reason: format!("{field} must be finite, got {value}"),
            });
        }
    }
    if let Some(bgm) = &options.bgm_path {
        if bgm.as_os_str().is_empty() {
            return Err(RenderError::InvalidConfig {
                field: "bgm_path",
                reason: String::from("bgm_path must not be empty"),
            });
        }
        if !bgm.exists() {
            return Err(RenderError::InvalidConfig {
                field: "bgm_path",
                reason: format!("BGM file `{}` does not exist", bgm.display()),
            });
        }
        if !bgm.is_file() {
            return Err(RenderError::InvalidConfig {
                field: "bgm_path",
                reason: format!("BGM path `{}` is not a regular file", bgm.display()),
            });
        }
    }
    if let Some(voice_bank) = &options.voice_bank_dir {
        if voice_bank.as_os_str().is_empty() {
            return Err(RenderError::InvalidConfig {
                field: "voice_bank_dir",
                reason: String::from("voice_bank_dir must not be empty"),
            });
        }
        if !voice_bank.exists() {
            return Err(RenderError::InvalidConfig {
                field: "voice_bank_dir",
                reason: format!(
                    "voice bank directory `{}` does not exist",
                    voice_bank.display()
                ),
            });
        }
        if !voice_bank.is_dir() {
            return Err(RenderError::InvalidConfig {
                field: "voice_bank_dir",
                reason: format!(
                    "voice bank path `{}` is not a directory",
                    voice_bank.display()
                ),
            });
        }
    }
    validate_retention_options(options)?;
    Ok(())
}

fn validate_retention_options(options: &ExportOptions) -> Result<(), RenderError> {
    if let Some(lead) = options.pre_contact_lead_secs
        && (!lead.is_finite() || lead < 0.0)
    {
        return Err(RenderError::InvalidConfig {
            field: "pre_contact_lead_secs",
            reason: format!("pre_contact_lead_secs must be finite and >= 0.0, got {lead}"),
        });
    }
    if let Some(post_ko) = options.post_ko_secs
        && (!post_ko.is_finite() || post_ko < 0.0)
    {
        return Err(RenderError::InvalidConfig {
            field: "post_ko_secs",
            reason: format!("post_ko_secs must be finite and >= 0.0, got {post_ko}"),
        });
    }
    if !options.hook_callout_duration_secs.is_finite() || options.hook_callout_duration_secs <= 0.0
    {
        return Err(RenderError::InvalidConfig {
            field: "hook_callout_duration_secs",
            reason: format!(
                "hook_callout_duration_secs must be finite and > 0.0, got {}",
                options.hook_callout_duration_secs
            ),
        });
    }
    if let Some(callout) = &options.hook_callout
        && callout.trim().is_empty()
    {
        return Err(RenderError::InvalidConfig {
            field: "hook_callout",
            reason: String::from("hook_callout must not be empty or whitespace-only"),
        });
    }
    Ok(())
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn default_max_ticks(max_duration_secs: f32) -> u64 {
    if !max_duration_secs.is_finite() || max_duration_secs <= 0.0 {
        return 3_600;
    }
    let ticks = (max_duration_secs / FIXED_DT).round();
    if !ticks.is_finite() || ticks < 1.0 {
        1
    } else {
        ticks as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_window_retains_prior_fx_history() -> Result<(), Box<dyn std::error::Error>> {
        use sim_core::{FighterOverride, UltimateMode};
        use std::time::{SystemTime, UNIX_EPOCH};

        #[derive(Default)]
        struct FrameProbe(Option<Vec<u8>>);
        impl PreviewFrameObserver for FrameProbe {
            fn frame(&mut self, output_frame: u64, _: u32, _: u32, rgba: &[u8]) {
                if output_frame == 18 {
                    self.0 = Some(rgba.to_vec());
                }
            }
        }
        impl CaptureObserver for FrameProbe {
            fn frame(&mut self, output_frame: u64, _: u32, _: u32, rgba: &[u8]) {
                if output_frame == 18 {
                    self.0 = Some(rgba.to_vec());
                }
            }
        }

        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let dir =
            std::env::temp_dir().join(format!("kurok-preview-{}-{nonce}", std::process::id()));
        fs::create_dir(&dir)?;
        let mut config = sim_core::build_duel_match(48_209, "titan_bow", "arcane_wand")?;
        config.rules.ultimates_enabled = true;
        config.rules.ultimate_mode = UltimateMode::Signature;
        for contestant in &mut config.contestants {
            contestant.overrides = Some(FighterOverride {
                initial_ult_gauge: Some(100.0),
                ..FighterOverride::default()
            });
        }
        let mut options = ExportOptions::new(AspectRatio::Vertical9x16, dir.join("full.mp4"));
        options.max_ticks = Some(25);
        options.intro_announcer = MatchIntroAnnouncer::Disabled;
        let mut preview = PreviewRenderOptions {
            first_frame: 0,
            last_frame: 20,
            runner_id: config.contestants[0].id.clone(),
            activation_ordinal: 1,
            view: PreviewViewMode::IsolatedCast,
            context_runner_id: None,
            owner_projectiles: true,
            global_fx: true,
        };
        let mut full = FrameProbe::default();
        let mut observer = parity_reference::Data::default();
        let full_summary = export_vfx_preview(
            &config,
            48_209,
            &options,
            &preview,
            &mut observer,
            &mut full,
        )?;
        options.out_path = dir.join("slice.mp4");
        preview.first_frame = 18;
        let mut slice = FrameProbe::default();
        let slice_summary = export_vfx_preview(
            &config,
            48_209,
            &options,
            &preview,
            &mut observer,
            &mut slice,
        )?;
        assert!(full.0.is_some());
        assert_eq!(full.0, slice.0);
        assert_eq!(
            full_summary.final_state_hash,
            slice_summary.final_state_hash
        );
        assert_eq!(slice_summary.total_frames, 3);
        assert!(!slice_summary.audio_enabled);
        options.out_path = dir.join("production.mp4");
        let mut production = FrameProbe::default();
        let production_summary =
            export_match_to_mp4_observed(&config, 48_209, &options, &mut production)?;
        options.out_path = dir.join("match-preview.mp4");
        preview.view = PreviewViewMode::Match;
        preview.owner_projectiles = false;
        preview.global_fx = false;
        let mut match_frame = FrameProbe::default();
        let match_summary = export_vfx_preview(
            &config,
            48_209,
            &options,
            &preview,
            &mut observer,
            &mut match_frame,
        )?;
        assert!(production.0.is_some());
        assert_eq!(production.0, match_frame.0);
        assert_eq!(
            production_summary.final_state_hash,
            match_summary.final_state_hash
        );
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    fn is_flat_surface(rgba: &[u8]) -> bool {
        let Some(&first) = rgba.as_chunks::<4>().0.first() else {
            return false;
        };
        // `SURFACE` (`#16191E`) cleared via `srgb_hex`'s const linear approx renders uniformly near dark slate.
        first[3] == 255
            && first[0] <= 32
            && first[1] <= 36
            && first[2] <= 42
            && rgba.as_chunks::<4>().0.iter().all(|&px| px == first)
    }

    #[derive(Default)]
    struct TestFrameCollector(BTreeMap<u64, Vec<u8>>);
    impl CaptureObserver for TestFrameCollector {
        fn frame(&mut self, output_frame: u64, _: u32, _: u32, rgba: &[u8]) {
            self.0.insert(output_frame, rgba.to_vec());
        }
    }
    impl PreviewFrameObserver for TestFrameCollector {
        fn frame(&mut self, output_frame: u64, _: u32, _: u32, rgba: &[u8]) {
            self.0.insert(output_frame, rgba.to_vec());
        }
    }

    fn temp_preview_dir(tag: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
        use std::time::{SystemTime, UNIX_EPOCH};
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "kurok-preview-{tag}-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir(&dir)?;
        Ok(dir)
    }

    #[test]
    fn preview_display_snapshot_isolates_repeated_activations()
    -> Result<(), Box<dyn std::error::Error>> {
        use sim_core::{FighterOverride, UltimateMode};
        let dir = temp_preview_dir("repeat")?;
        let mut axe_cfg = sim_core::build_duel_match_with_arena(
            48_209,
            "executioner_axe",
            "aegis_shield",
            sim_core::ArenaPreset::ChamferedSquare,
        )?;
        axe_cfg.rules.ultimates_enabled = true;
        axe_cfg.rules.ultimate_mode = UltimateMode::Signature;
        axe_cfg.contestants[0].overrides = Some(FighterOverride {
            initial_ult_gauge: Some(100.0),
            initial_hp: Some(150.0),
            enrage_hp_threshold: Some(0.99),
            ..FighterOverride::default()
        });
        let mut options = ExportOptions::new(AspectRatio::Vertical9x16, dir.join("ord1.mp4"));
        options.max_ticks = Some(275);
        options.intro_announcer = MatchIntroAnnouncer::Disabled;

        let ord1_preview = PreviewRenderOptions {
            first_frame: 256,
            last_frame: 266,
            runner_id: String::from("executioner_axe"),
            activation_ordinal: 1,
            view: PreviewViewMode::OverlayOnly,
            context_runner_id: None,
            owner_projectiles: false,
            global_fx: false,
        };
        let mut ord1_probe = TestFrameCollector::default();
        let mut obs = parity_reference::Data::default();
        export_vfx_preview(
            &axe_cfg,
            48_209,
            &options,
            &ord1_preview,
            &mut obs,
            &mut ord1_probe,
        )?;
        assert_eq!(ord1_probe.0.len(), 11);
        for (&frame, rgba) in &ord1_probe.0 {
            assert!(
                is_flat_surface(rgba),
                "ordinal 2 signature overlay leaked into ordinal 1 preview at frame {frame}"
            );
        }

        options.out_path = dir.join("ord2.mp4");
        let ord2_preview = PreviewRenderOptions {
            activation_ordinal: 2,
            ..ord1_preview
        };
        let mut ord2_probe = TestFrameCollector::default();
        export_vfx_preview(
            &axe_cfg,
            48_209,
            &options,
            &ord2_preview,
            &mut obs,
            &mut ord2_probe,
        )?;
        assert!(is_flat_surface(
            ord2_probe.0.get(&256).ok_or("missing frame 256")?
        ));
        assert!(!is_flat_surface(
            ord2_probe.0.get(&262).ok_or("missing frame 262")?
        ));
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn preview_display_snapshot_handles_post_cast_projectiles()
    -> Result<(), Box<dyn std::error::Error>> {
        use sim_core::{FighterOverride, UltimateMode};
        let dir = temp_preview_dir("postcast")?;
        let mut wand_cfg = sim_core::build_duel_match_with_arena(
            48_209,
            "arcane_wand",
            "aegis_shield",
            sim_core::ArenaPreset::ChamferedSquare,
        )?;
        wand_cfg.rules.ultimates_enabled = true;
        wand_cfg.rules.ultimate_mode = UltimateMode::Signature;
        wand_cfg.contestants[0].overrides = Some(FighterOverride {
            initial_ult_gauge: Some(100.0),
            ..FighterOverride::default()
        });
        let mut wand_opts =
            ExportOptions::new(AspectRatio::Vertical9x16, dir.join("wand_strict.mp4"));
        wand_opts.max_ticks = Some(75);
        wand_opts.intro_announcer = MatchIntroAnnouncer::Disabled;

        let wand_strict = PreviewRenderOptions {
            first_frame: 64,
            last_frame: 66,
            runner_id: String::from("arcane_wand"),
            activation_ordinal: 1,
            view: PreviewViewMode::OverlayOnly,
            context_runner_id: None,
            owner_projectiles: false,
            global_fx: false,
        };
        let mut obs = parity_reference::Data::default();
        let mut strict_probe = TestFrameCollector::default();
        export_vfx_preview(
            &wand_cfg,
            48_209,
            &wand_opts,
            &wand_strict,
            &mut obs,
            &mut strict_probe,
        )?;
        assert!(
            is_flat_surface(strict_probe.0.get(&65).ok_or("missing strict frame 65")?),
            "strict post-cast OverlayOnly must not draw owner projectiles"
        );

        wand_opts.out_path = dir.join("wand_ctx.mp4");
        let wand_ctx = PreviewRenderOptions {
            owner_projectiles: true,
            ..wand_strict
        };
        let mut ctx_probe = TestFrameCollector::default();
        export_vfx_preview(
            &wand_cfg,
            48_209,
            &wand_opts,
            &wand_ctx,
            &mut obs,
            &mut ctx_probe,
        )?;
        assert!(
            !is_flat_surface(ctx_probe.0.get(&65).ok_or("missing ctx frame 65")?),
            "owner-projectiles post-cast OverlayOnly must draw live owner projectiles"
        );
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    fn collect_preview_frames(
        config: &MatchConfig,
        seed: u64,
        options: &ExportOptions,
        preview: &PreviewRenderOptions,
    ) -> Result<BTreeMap<u64, Vec<u8>>, Box<dyn std::error::Error>> {
        let mut obs = parity_reference::Data::default();
        let mut frames = TestFrameCollector::default();
        export_vfx_preview(config, seed, options, preview, &mut obs, &mut frames)?;
        Ok(frames.0)
    }

    #[test]
    fn preview_display_snapshot_handles_slowmo_ko_hold_and_shatter()
    -> Result<(), Box<dyn std::error::Error>> {
        use sim_core::{ArenaPreset, FighterOverride, UltimateMode};
        let dir = temp_preview_dir("ko")?;
        let mut ko_cfg = sim_core::build_duel_match_with_arena(
            48_209,
            "demon_katana",
            "aegis_shield",
            ArenaPreset::ChamferedSquare,
        )?;
        ko_cfg.rules.ultimates_enabled = true;
        ko_cfg.rules.ultimate_mode = UltimateMode::Signature;
        ko_cfg.contestants[0].overrides = Some(FighterOverride {
            initial_ult_gauge: Some(100.0),
            ..FighterOverride::default()
        });
        ko_cfg.contestants[1].overrides = Some(FighterOverride {
            initial_hp: Some(12.0),
            ..FighterOverride::default()
        });
        let mut ko_opts = ExportOptions::new(AspectRatio::Vertical9x16, dir.join("ko_prod.mp4"));
        ko_opts.max_ticks = Some(80);
        ko_opts.post_ko_ticks = 10;
        ko_opts.intro_announcer = MatchIntroAnnouncer::Disabled;

        let mut prod_obs = parity_reference::Data::default();
        let prod_summary = export_match_to_mp4_observed(&ko_cfg, 48_209, &ko_opts, &mut prod_obs)?;
        assert!(prod_summary.slowmo_lead_frames > 0);
        let timeline = prod_obs.timeline.as_ref().ok_or("missing timeline")?;
        let slowmo_frame = timeline
            .entries()
            .iter()
            .find(|e| e.slowmo_frames > 1)
            .map(|e| e.start_render_frame + 1)
            .ok_or("missing interpolated slowmo frame")?;
        let ko_entry = timeline
            .entries()
            .iter()
            .find(|e| e.is_ko_split && e.extra_holds > 0)
            .ok_or("missing KO split entry")?;
        let ko_hold_frame = ko_entry.start_render_frame + 1;
        let ko_shatter_frame = ko_entry.start_render_frame + u64::from(ko_entry.extra_holds);

        let mut prod_frames = TestFrameCollector::default();
        export_match_to_mp4_observed(&ko_cfg, 48_209, &ko_opts, &mut prod_frames)?;

        let slice_first = slowmo_frame.saturating_sub(1);
        let slice_last = (ko_shatter_frame + 2).min(timeline.output_frames - 1);
        let ko_match_preview = PreviewRenderOptions {
            first_frame: slice_first,
            last_frame: slice_last,
            runner_id: String::from("demon_katana"),
            activation_ordinal: 1,
            view: PreviewViewMode::Match,
            context_runner_id: None,
            owner_projectiles: false,
            global_fx: false,
        };
        ko_opts.out_path = dir.join("ko_match_preview.mp4");
        let match_frames = collect_preview_frames(&ko_cfg, 48_209, &ko_opts, &ko_match_preview)?;
        for f in [slowmo_frame, ko_hold_frame, ko_shatter_frame] {
            assert_eq!(prod_frames.0.get(&f), match_frames.get(&f));
        }

        let iso_full = PreviewRenderOptions {
            first_frame: 0,
            last_frame: slice_last,
            view: PreviewViewMode::IsolatedCast,
            ..ko_match_preview
        };
        ko_opts.out_path = dir.join("ko_iso_full.mp4");
        let iso_full_frames = collect_preview_frames(&ko_cfg, 48_209, &ko_opts, &iso_full)?;
        let iso_slice = PreviewRenderOptions {
            first_frame: slice_first,
            ..iso_full
        };
        ko_opts.out_path = dir.join("ko_iso_slice.mp4");
        let iso_slice_frames = collect_preview_frames(&ko_cfg, 48_209, &ko_opts, &iso_slice)?;
        for f in [slowmo_frame, ko_hold_frame, ko_shatter_frame] {
            assert_eq!(iso_full_frames.get(&f), iso_slice_frames.get(&f));
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn preview_display_snapshot_handles_mini_ko_hold_and_shatter()
    -> Result<(), Box<dyn std::error::Error>> {
        use sim_core::{
            ArenaPreset, BossRaidConfig, FighterOverride, RaidWaveConfig, UltimateMode,
        };
        let dir = temp_preview_dir("miniko")?;
        let raid_cfg = BossRaidConfig {
            title: String::from("Mini KO Preview Test"),
            boss_weapon_id: String::from("executioner_axe"),
            boss_base_overrides: FighterOverride {
                size_scale: Some(1.45),
                role_hp_mult: Some(3.0),
                initial_ult_gauge: Some(100.0),
                ..FighterOverride::default()
            },
            raider_base_overrides: FighterOverride::default(),
            arena: ArenaPreset::ChamferedSquare,
            physics: sim_core::PhysicsProfile::Bouncy,
            ultimates: true,
            ultimate_mode: UltimateMode::Signature,
            raid_seed: 48_209,
            carry_over: sim_core::RaidCarryOverMode::ResetPerWave,
            waves: vec![RaidWaveConfig {
                label: String::from("W1"),
                raider_weapon_ids: vec![
                    String::from("colosseum_gladius"),
                    String::from("aegis_shield"),
                ],
                arena_scale: Some(1.0),
                boss_overrides: None,
                raider_overrides: None,
                ..RaidWaveConfig::default()
            }],
            seed_hunt: sim_core::SeedHuntParams::default(),
            seed_overrides: BTreeMap::new(),
        };
        let mut mini_cfg = sim_core::build_raid_wave_match(&raid_cfg, 0, 48_209, None, None)?;
        if let Some(raider) = mini_cfg
            .contestants
            .iter_mut()
            .find(|c| c.role == sim_core::FighterRole::Raider)
        {
            let mut ov = raider.overrides.clone().unwrap_or_default();
            ov.initial_hp = Some(10.0);
            raider.overrides = Some(ov);
        }
        let mut mini_opts =
            ExportOptions::new(AspectRatio::Vertical9x16, dir.join("mini_prod.mp4"));
        mini_opts.max_ticks = Some(90);
        mini_opts.post_ko_ticks = 5;
        mini_opts.intro_announcer = MatchIntroAnnouncer::Disabled;

        let mut mini_obs = parity_reference::Data::default();
        export_match_to_mp4_observed(&mini_cfg, 48_209, &mini_opts, &mut mini_obs)?;
        let mini_tl = mini_obs
            .timeline
            .as_ref()
            .ok_or("missing mini-ko timeline")?;
        let mini_entry = mini_tl
            .entries()
            .iter()
            .find(|e| e.is_mini_ko_split && e.extra_holds > 0)
            .ok_or("expected a Mini-KO split entry in low-HP raid")?;
        let hold_f = mini_entry.start_render_frame;
        let shatter_f = mini_entry.start_render_frame + u64::from(mini_entry.extra_holds);

        let mut mini_prod_frames = TestFrameCollector::default();
        export_match_to_mp4_observed(&mini_cfg, 48_209, &mini_opts, &mut mini_prod_frames)?;

        mini_opts.out_path = dir.join("mini_match_preview.mp4");
        let mut preview_obs = parity_reference::Data::default();
        let mut mini_match_frames = TestFrameCollector::default();
        let mini_preview = PreviewRenderOptions {
            first_frame: hold_f.saturating_sub(1),
            last_frame: (shatter_f + 1).min(mini_tl.output_frames - 1),
            runner_id: String::from("boss_executioner_axe"),
            activation_ordinal: 1,
            view: PreviewViewMode::Match,
            context_runner_id: None,
            owner_projectiles: false,
            global_fx: false,
        };
        export_vfx_preview(
            &mini_cfg,
            48_209,
            &mini_opts,
            &mini_preview,
            &mut preview_obs,
            &mut mini_match_frames,
        )?;
        assert_eq!(
            mini_prod_frames.0.get(&hold_f),
            mini_match_frames.0.get(&hold_f)
        );
        assert_eq!(
            mini_prod_frames.0.get(&shatter_f),
            mini_match_frames.0.get(&shatter_f)
        );
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn split_mixer_batches_preserve_original_event_ordinals() {
        let activation = |runner: &str| SimEvent::UltimateActivated {
            tick: 1,
            runner_id: runner.to_owned(),
            ultimate_name: String::from("Ultimate"),
            duration_ticks: 30,
            position: [0.0, 0.0],
        };
        let eliminated = |runner: &str| SimEvent::Eliminated {
            tick: 1,
            runner_id: runner.to_owned(),
            killer_id: None,
            position: [0.0, 0.0],
        };
        let original = vec![
            activation("a"),
            eliminated("b"),
            activation("c"),
            eliminated("d"),
        ];
        let (blow, elimination): (Vec<_>, Vec<_>) = original
            .iter()
            .cloned()
            .partition(|event| !matches!(event, SimEvent::Eliminated { .. }));
        let mut track = AudioTrack::with_seed(40, 48_209);
        let mut observer = parity_reference::Data::default();
        let mut batch_ordinal = 0;
        mix_capture_batch(
            &mut track,
            10,
            &blow,
            &original,
            6.0,
            HitstopTier::Ko,
            5,
            &mut batch_ordinal,
            AudioBatchKind::Blow,
            &mut Some(&mut observer),
            &mut None,
        );
        mix_capture_batch(
            &mut track,
            18,
            &elimination,
            &original,
            6.0,
            HitstopTier::None,
            5,
            &mut batch_ordinal,
            AudioBatchKind::Elimination,
            &mut Some(&mut observer),
            &mut None,
        );
        let batch_mapping: Vec<_> = observer
            .audio_events
            .iter()
            .map(|event| {
                (
                    event.original_ordinal,
                    event.mixer_batch_ordinal,
                    event.ordinal_in_batch,
                    event.batch_kind,
                    event.output_frame,
                )
            })
            .collect();
        assert_eq!(
            batch_mapping,
            [
                (0, 0, 0, AudioBatchKind::Blow, 10),
                (2, 0, 1, AudioBatchKind::Blow, 10),
                (1, 1, 0, AudioBatchKind::Elimination, 18),
                (3, 1, 1, AudioBatchKind::Elimination, 18),
            ]
        );
    }

    #[test]
    fn observed_preparation_records_pre_contact_trim_and_automix_route()
    -> Result<(), Box<dyn std::error::Error>> {
        use sim_core::{FighterOverride, UltimateMode};

        let mut config = sim_core::build_duel_match(48_209, "demon_katana", "aegis_shield")?;
        config.rules.ultimates_enabled = true;
        config.rules.ultimate_mode = UltimateMode::Signature;
        if let Some(first) = config.contestants.first_mut() {
            first.overrides = Some(FighterOverride {
                initial_ult_gauge: Some(100.0),
                ..FighterOverride::default()
            });
        }
        let compiled = sim_core::CompiledMatch::try_new(&config)?;
        let mut options =
            ExportOptions::new(AspectRatio::Vertical9x16, PathBuf::from("unused.mp4"));
        options.max_ticks = Some(120);
        options.pre_contact_lead_secs = Some(0.05);
        options.bgm_path = Some(PathBuf::from("synthetic_bgm.wav"));
        let mut observer = parity_reference::Data::default();
        let prepared = prepare_timeline_and_audio_inner(
            &config,
            &compiled,
            48_209,
            120,
            &options,
            &mut Some(&mut observer),
            &mut None,
            PreparePassMode::ExportFiles,
        )?;
        assert!(
            prepared.timeline.start_tick > 0,
            "fixture must trim at least tick 0 before first contact"
        );
        assert!(
            observer
                .trimmed_events
                .iter()
                .any(|(sim_idx, _)| *sim_idx == 0),
            "tick 0 UltimateActivated event must be reported via trimmed_event"
        );
        assert!(
            observer
                .audio_events
                .iter()
                .all(|ev| ev.source_index >= prepared.timeline.start_tick),
            "trimmed events must not be scheduled into mixer audio_event records"
        );
        assert_eq!(observer.wav_route, Some(MasteredSfxRoute::AutomixInput));
        Ok(())
    }

    fn mini_ko_and_final_ko_raid_fixture() -> Result<MatchConfig, Box<dyn std::error::Error>> {
        use sim_core::{
            ArenaPreset, BossRaidConfig, FighterOverride, PhysicsProfile, RaidCarryOverMode,
            RaidWaveConfig, SeedHuntParams, UltimateMode, build_raid_wave_match,
        };
        use std::collections::BTreeMap;

        let raid_cfg = BossRaidConfig {
            title: String::from("Mini-KO and Final-KO Split Capture Test"),
            raid_seed: 2026,
            boss_weapon_id: String::from("executioner_axe"),
            boss_base_overrides: FighterOverride {
                size_scale: Some(1.45),
                role_hp_mult: Some(3.25),
                initial_ult_gauge: Some(100.0),
                ..FighterOverride::default()
            },
            raider_base_overrides: FighterOverride::default(),
            carry_over: RaidCarryOverMode::ResetPerWave,
            ultimates: true,
            ultimate_mode: UltimateMode::Signature,
            physics: PhysicsProfile::Bouncy,
            arena: ArenaPreset::ChamferedSquare,
            waves: vec![RaidWaveConfig {
                label: String::from("W1"),
                raider_weapon_ids: vec![String::from("demon_katana"), String::from("aegis_shield")],
                arena_scale: Some(1.0),
                ..RaidWaveConfig::default()
            }],
            seed_hunt: SeedHuntParams::default(),
            seed_overrides: BTreeMap::new(),
        };
        let mut config = build_raid_wave_match(&raid_cfg, 0, 76_003, None, None)?;
        if let Some(raider_a) = config.contestants.get_mut(1) {
            raider_a.overrides = Some(FighterOverride {
                initial_hp: Some(1.0),
                ..raider_a.overrides.clone().unwrap_or_default()
            });
        }
        if let Some(raider_b) = config.contestants.get_mut(2) {
            raider_b.overrides = Some(FighterOverride {
                initial_hp: Some(35.0),
                ..raider_b.overrides.clone().unwrap_or_default()
            });
        }
        Ok(config)
    }

    #[test]
    fn observed_preparation_maps_mini_ko_final_ko_and_slowmo_batches()
    -> Result<(), Box<dyn std::error::Error>> {
        let config = mini_ko_and_final_ko_raid_fixture()?;
        let compiled = sim_core::CompiledMatch::try_new(&config)?;
        let mut options =
            ExportOptions::new(AspectRatio::Vertical9x16, PathBuf::from("unused.mp4"));
        options.post_ko_ticks = 4;
        options.max_ticks = Some(1200);
        let mut observer = parity_reference::Data::default();
        let prepared = prepare_timeline_and_audio_inner(
            &config,
            &compiled,
            76_003,
            1200,
            &options,
            &mut Some(&mut observer),
            &mut None,
            PreparePassMode::ExportFiles,
        )?;
        let timeline = observer.timeline.as_ref().ok_or("missing timeline")?;
        assert!(
            timeline
                .entries()
                .iter()
                .any(|e| e.is_mini_ko_split && e.extra_holds == 4),
            "expected a 4-frame Mini-KO split entry"
        );
        assert!(
            timeline
                .entries()
                .iter()
                .any(|e| e.is_ko_split && e.extra_holds == 8),
            "expected an 8-frame Final KO split entry"
        );
        assert!(
            timeline.entries().iter().any(|e| e.slowmo_frames == 3),
            "expected 3x slow-mo lead-in entries before Final KO"
        );
        for kind in [
            AudioBatchKind::All,
            AudioBatchKind::Blow,
            AudioBatchKind::Elimination,
        ] {
            assert!(
                observer.audio_events.iter().any(|ev| ev.batch_kind == kind),
                "expected audio_event with batch_kind {kind:?}"
            );
        }
        assert_eq!(observer.wav_route, Some(MasteredSfxRoute::DirectAacInput));
        let wav = observer.wav.as_ref().ok_or("missing WAV bytes")?;
        let reader = hound::WavReader::new(std::io::Cursor::new(wav))?;
        assert_eq!(
            u64::from(reader.duration()),
            prepared.timeline.output_frames * 800
        );
        Ok(())
    }

    #[test]
    fn capture_observer_preserves_production_state_pixels_and_pcm()
    -> Result<(), Box<dyn std::error::Error>> {
        use sim_core::{FighterOverride, UltimateMode};
        use std::time::{SystemTime, UNIX_EPOCH};

        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let dir = std::env::temp_dir().join(format!("kurok-parity-{}-{nonce}", std::process::id()));
        fs::create_dir(&dir)?;
        let mut config = sim_core::build_duel_match(48_209, "titan_bow", "arcane_wand")?;
        config.rules.ultimates_enabled = true;
        config.rules.ultimate_mode = UltimateMode::Signature;
        for contestant in &mut config.contestants {
            contestant.overrides = Some(FighterOverride {
                initial_ult_gauge: Some(100.0),
                ..FighterOverride::default()
            });
        }
        let mut options = ExportOptions::new(AspectRatio::Vertical9x16, dir.join("disabled.mp4"));
        options.max_ticks = Some(65);
        options.intro_announcer = MatchIntroAnnouncer::Disabled;
        let mut renderer = OffscreenRenderer::try_new(
            RenderConfig::new(options.aspect).with_theme(options.theme),
        )?;
        parity_reference::start();
        let disabled = export_match_to_mp4_with_renderer(&mut renderer, &config, 48_209, &options)?;
        let reference = parity_reference::take().ok_or("missing reference capture")?;
        options.out_path = dir.join("enabled.mp4");
        let mut observed = parity_reference::Data::default();
        let enabled = export_match_inner(
            &mut renderer,
            &config,
            48_209,
            &options,
            &mut Some(&mut observed),
            None,
            &mut None,
        )?;
        assert_eq!(disabled.final_state_hash, enabled.final_state_hash);
        assert_eq!(disabled.total_frames, enabled.total_frames);
        assert_eq!(reference.snapshots, observed.snapshots);
        assert_eq!(reference.frames.len(), 3);
        assert_eq!(reference.frames, observed.frames);
        assert!(reference.wav.is_some());
        assert_eq!(reference.wav, observed.wav);
        let wav = observed.wav.as_ref().ok_or("missing PCM")?;
        let reader = hound::WavReader::new(std::io::Cursor::new(wav))?;
        assert_eq!(reader.spec().sample_rate, 48_000);
        assert_eq!(reader.spec().channels, 2);
        assert_eq!(u64::from(reader.duration()), enabled.total_frames * 800);
        let first = reference.snapshots.first().ok_or("missing first tick")?;
        assert_eq!(
            first
                .1
                .iter()
                .filter(|event| matches!(event, SimEvent::UltimateActivated { .. }))
                .count(),
            2
        );
        assert!(reference.snapshots.iter().any(|(_, events)| {
            events
                .iter()
                .any(|event| matches!(event, SimEvent::ProjectileSpawned { .. }))
        }));
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn automix_filter_builds_3_track_sidechain_and_loudnorm_graph() {
        let opts = ExportOptions::new(AspectRatio::Vertical9x16, PathBuf::from("out.mp4"));
        let filter = build_automix_filter_complex(Some(1), Some(2), Some(3), 40.0, &opts);

        assert!(filter.contains("volume=-1.50dB[sfx_in]"));
        assert!(filter.contains("volume=-17.00dB"));
        assert!(filter.contains("afade=t=out:st=38.800000:d=1.200000[bgm_in]"));
        assert!(filter.contains("asplit=3[ann_mix][ann_sc_bgm][ann_sc_sfx]"));
        assert!(filter.contains(
            "[bgm_in][ann_sc_bgm]sidechaincompress=threshold=0.04:ratio=1.8:attack=15:release=180"
        ));
        assert!(filter.contains(
            "[sfx_in][ann_sc_sfx]sidechaincompress=threshold=0.04:ratio=1.65:attack=10:release=180"
        ));
        assert!(filter.contains(
            "[sfx_ducked][ann_mix][bgm_ducked]amix=inputs=3:duration=first:dropout_transition=0:normalize=0[mixed]"
        ));
        assert!(filter.contains("loudnorm=I=-14:TP=-1.0:LRA=11"));
    }

    #[test]
    fn automix_filter_has_single_bgm_sidechain_stage_and_no_pcm_ducker() {
        let opts = ExportOptions::new(AspectRatio::Vertical9x16, PathBuf::from("out.mp4"));
        let filter = build_automix_filter_complex(Some(1), Some(2), Some(3), 40.0, &opts);

        assert_eq!(
            filter.matches("sidechaincompress=").count(),
            2,
            "expected exactly one BGM and one SFX sidechain stage: {filter}"
        );
        assert_eq!(
            filter
                .matches("[bgm_in][ann_sc_bgm]sidechaincompress=threshold=0.04:ratio=1.8:attack=15:release=180")
                .count(),
            1,
            "BGM ducking must be applied exactly once: {filter}"
        );
        assert!(!filter.contains("BgmAutoDucker"));
        assert!(!filter.contains("apply_bgm_auto_ducking"));
    }

    #[test]
    fn automix_filter_respects_no_loudnorm_and_two_track_combinations() {
        let mut opts = ExportOptions::new(AspectRatio::Vertical9x16, PathBuf::from("out.mp4"));
        opts.loudnorm = false;

        // SFX + BGM only (no announcer -> no asplit / sidechaincompress).
        let sfx_bgm = build_automix_filter_complex(Some(1), None, Some(2), 10.0, &opts);
        assert!(!sfx_bgm.contains("sidechaincompress"));
        assert!(!sfx_bgm.contains("loudnorm"));
        assert!(sfx_bgm.contains(
            "[sfx_in][bgm_in]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[mixed]"
        ));
        assert!(sfx_bgm.contains(
            "[mixed]lowpass=f=16500,alimiter=limit=0.80:level=false:attack=5:release=50,apad,atrim=0:10.000000,asetpts=PTS-STARTPTS[aout]"
        ));

        // SFX + Announcer only (no BGM -> asplit=2, ducks SFX only).
        let sfx_ann = build_automix_filter_complex(Some(1), Some(2), None, 10.0, &opts);
        assert!(sfx_ann.contains("asplit=2[ann_mix][ann_sc_sfx]"));
        assert!(sfx_ann.contains("[sfx_in][ann_sc_sfx]sidechaincompress"));
        assert!(!sfx_ann.contains("ann_sc_bgm"));
    }

    #[test]
    fn ffmpeg_command_case_a_preserves_legacy_pipeline_and_case_b_passes_bgm_start() {
        let mut opts = ExportOptions::new(AspectRatio::Vertical9x16, PathBuf::from("out.mp4"));
        let cmd_a =
            build_ffmpeg_command(1080, 1920, 60, 60, Some(Path::new("sfx.wav")), None, &opts);
        let args_a: Vec<String> = cmd_a
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(
            !args_a.iter().any(|a| a == "-filter_complex"),
            "Case A without voice-bank/BGM must not invoke filter_complex"
        );

        opts.bgm_path = Some(PathBuf::from("assets/bgm/colosseum.mp3"));
        opts.bgm_start_secs = 27.5;
        let cmd_b = build_ffmpeg_command(
            1080,
            1920,
            60,
            60,
            Some(Path::new("sfx.wav")),
            Some(Path::new("announcer.wav")),
            &opts,
        );
        let args_b: Vec<String> = cmd_b
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(args_b.iter().any(|a| a == "-filter_complex"));
        assert!(args_b.windows(2).any(|w| w == ["-ss", "27.500"]));
        assert!(args_b.windows(2).any(|w| w == ["-stream_loop", "-1"]));
    }

    #[test]
    fn pre_contact_start_tick_and_short_tail_fade_clamp_handle_edge_cases() {
        // Normal case: first contact at tick 78 with 0.25s (15 ticks) lead -> start at tick 63.
        assert_eq!(compute_pre_contact_start_tick(Some(78), Some(0.25)), 63);
        // Contact earlier than lead -> clamp to 0.
        assert_eq!(compute_pre_contact_start_tick(Some(10), Some(0.25)), 0);
        // No contact detected -> 0.
        assert_eq!(compute_pre_contact_start_tick(None, Some(0.25)), 0);
        // Feature disabled -> 0.
        assert_eq!(compute_pre_contact_start_tick(Some(78), None), 0);

        // Short tail fade clamp: 1.4s -> 0.15s; 0.05s -> 0.05s; 0.0s -> 0.0s (skipped); None -> 0.0s.
        assert!((compute_short_tail_fade_secs(Some(1.4), 28.8) - 0.15).abs() < 1e-6);
        assert!((compute_short_tail_fade_secs(Some(0.05), 10.0) - 0.05).abs() < 1e-6);
        assert!((compute_short_tail_fade_secs(Some(1.4), 0.10) - 0.10).abs() < 1e-6);
        assert_eq!(compute_short_tail_fade_secs(Some(0.0), 10.0), 0.0);
        assert_eq!(compute_short_tail_fade_secs(None, 28.8), 0.0);

        // Automix filter adds smooth master end fade only when short post_ko_secs fade > 0.
        let mut opts = ExportOptions::new(AspectRatio::Vertical9x16, PathBuf::from("out.mp4"));
        opts.post_ko_secs = Some(1.4);
        opts.loudnorm = false;
        let filter = build_automix_filter_complex(Some(1), Some(2), Some(3), 28.8, &opts);
        assert!(
            filter.contains("afade=t=out:st=28.650000:d=0.150000[aout]"),
            "expected 0.15s master tail fade when post_ko_secs=1.4, got: {filter}"
        );

        opts.post_ko_secs = Some(0.0);
        let filter_zero = build_automix_filter_complex(Some(1), Some(2), Some(3), 28.8, &opts);
        assert!(
            !filter_zero.contains("d=0.000000[aout]"),
            "fade must be skipped when post_ko_secs <= 0.0, got: {filter_zero}"
        );
    }

    #[test]
    fn multi_fighter_intro_announcer_guard_downgrades_matchup_to_fight_only_without_affecting_1v1()
    -> Result<(), Box<dyn std::error::Error>> {
        let duel = sim_core::build_duel_match(42, "executioner_axe", "aegis_shield")?;
        assert_eq!(
            resolve_effective_intro_announcer(
                &duel.contestants,
                MatchIntroAnnouncer::Matchup,
                None
            ),
            MatchIntroAnnouncer::Matchup,
            "1v1 Matchup must remain unchanged"
        );
        assert_eq!(
            resolve_effective_intro_announcer(
                &duel.contestants,
                MatchIntroAnnouncer::Matchup,
                Some(0.25)
            ),
            MatchIntroAnnouncer::FightImmediate,
            "1v1 Shorts with pre_contact_lead must still upgrade Matchup to FightImmediate"
        );

        // Multi-fighter 1v3 (3+ contestants, even with Normal roles) must downgrade Matchup -> FightOnly.
        let mut multi_normal = duel.contestants.clone();
        let mut extra = duel.contestants[1].clone();
        extra.id = String::from("raider_extra");
        multi_normal.push(extra);
        assert_eq!(
            resolve_effective_intro_announcer(&multi_normal, MatchIntroAnnouncer::Matchup, None),
            MatchIntroAnnouncer::FightOnly,
            "multi-fighter (>2 contestants) Matchup must downgrade to FightOnly"
        );

        // Even a 2-fighter match with a RaidBoss role must downgrade Matchup -> FightOnly.
        let mut boss_pair = duel.contestants.clone();
        boss_pair[0].role = FighterRole::RaidBoss;
        assert_eq!(
            resolve_effective_intro_announcer(&boss_pair, MatchIntroAnnouncer::Matchup, None),
            MatchIntroAnnouncer::FightOnly,
            "RaidBoss Matchup must downgrade to FightOnly"
        );
        assert_eq!(
            resolve_effective_intro_announcer(&boss_pair, MatchIntroAnnouncer::Matchup, Some(0.25)),
            MatchIntroAnnouncer::FightImmediate,
            "Raid Shorts with pre_contact_lead must use FightImmediate"
        );
        assert_eq!(
            resolve_effective_intro_announcer(&boss_pair, MatchIntroAnnouncer::Disabled, None),
            MatchIntroAnnouncer::Disabled,
            "explicit Disabled mode must be preserved"
        );

        Ok(())
    }

    #[test]
    fn multi_fighter_intro_announcer_guard_assembles_only_opening_fight_clip()
    -> Result<(), Box<dyn std::error::Error>> {
        let duel = sim_core::build_duel_match(42, "executioner_axe", "aegis_shield")?;
        let mut multi_normal = duel.contestants.clone();
        let mut extra = duel.contestants[1].clone();
        extra.id = String::from("raider_extra");
        multi_normal.push(extra);

        let vdir = std::env::temp_dir().join(format!(
            "sim_render_export_intro_guard_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&vdir);
        fs::create_dir_all(&vdir)?;
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: AUDIO_SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        for stem in ["fight", "executioner_axe", "versus", "aegis_shield"] {
            let mut w = hound::WavWriter::create(vdir.join(format!("{stem}.wav")), spec)?;
            for _ in 0..4_800 {
                w.write_sample(1_000_i16)?;
                w.write_sample(1_000_i16)?;
            }
            w.finalize()?;
        }

        let duel_mode = resolve_effective_intro_announcer(
            &duel.contestants,
            MatchIntroAnnouncer::Matchup,
            None,
        );
        let duel_track = AnnouncerTrack::assemble(
            &vdir,
            &AnnouncerSpec {
                total_frames: 120,
                left_id: Some(String::from("executioner_axe")),
                right_id: Some(String::from("aegis_shield")),
                intro_mode: duel_mode,
                ..AnnouncerSpec::default()
            },
        );
        assert_eq!(
            duel_track.clips_loaded(),
            3,
            "1v1 Matchup must still play left + versus + right"
        );

        let raid_mode =
            resolve_effective_intro_announcer(&multi_normal, MatchIntroAnnouncer::Matchup, None);
        let raid_track = AnnouncerTrack::assemble(
            &vdir,
            &AnnouncerSpec {
                total_frames: 120,
                left_id: Some(String::from("executioner_axe")),
                right_id: Some(String::from("aegis_shield")),
                intro_mode: raid_mode,
                ..AnnouncerSpec::default()
            },
        );
        assert_eq!(
            raid_track.clips_loaded(),
            1,
            "multi-fighter guarded Matchup must play only fight/hajime, never a single Raider name"
        );
        let _ = fs::remove_dir_all(&vdir);

        Ok(())
    }

    #[test]
    fn prepare_timeline_and_audio_triggers_phase_two_clip_once_on_boss_enrage()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut raid_cfg = sim_core::BossRaidConfig {
            title: String::from("Phase 2 Audio Test"),
            raid_seed: 2026,
            boss_weapon_id: String::from("executioner_axe"),
            boss_base_overrides: sim_core::FighterOverride {
                size_scale: Some(1.30),
                role_hp_mult: Some(2.0),
                enrage_hp_threshold: Some(0.99),
                ..sim_core::FighterOverride::default()
            },
            raider_base_overrides: sim_core::FighterOverride::default(),
            carry_over: sim_core::RaidCarryOverMode::ResetPerWave,
            ultimates: true,
            ultimate_mode: sim_core::UltimateMode::Signature,
            physics: sim_core::PhysicsProfile::Bouncy,
            arena: sim_core::ArenaPreset::ChamferedSquare,
            waves: vec![sim_core::RaidWaveConfig {
                label: String::from("W1"),
                raider_weapon_ids: vec![String::from("demon_katana"), String::from("primal_spear")],
                arena_scale: Some(1.0),
                boss_overrides: None,
                raider_overrides: None,
                ..sim_core::RaidWaveConfig::default()
            }],
            seed_hunt: sim_core::SeedHuntParams::default(),
            seed_overrides: BTreeMap::new(),
        };
        let match_cfg = sim_core::build_raid_wave_match(&raid_cfg, 0, 81_132, None, None)?;
        let compiled = CompiledMatch::try_new(&match_cfg)?;

        let vdir = std::env::temp_dir().join(format!(
            "sim_render_export_phase_two_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&vdir);
        fs::create_dir_all(&vdir)?;
        let wav_spec = hound::WavSpec {
            channels: 2,
            sample_rate: AUDIO_SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        for (stem, amp) in [("fight", 6_000_i16), ("phase_two", 22_000_i16)] {
            let mut w = hound::WavWriter::create(vdir.join(format!("{stem}.wav")), wav_spec)?;
            for _ in 0..14_400 {
                w.write_sample(amp)?;
                w.write_sample(amp)?;
            }
            w.finalize()?;
        }

        let mut opts = ExportOptions::new(AspectRatio::Vertical9x16, vdir.join("out.mp4"));
        opts.enable_audio = false;
        opts.voice_bank_dir = Some(vdir.clone());
        opts.intro_announcer = MatchIntroAnnouncer::Disabled;

        // With `enrage_hp_threshold = 0.99`, Boss crosses threshold on first hit -> `phase_two.wav`
        // (amp ~0.67) must appear inside the generated announcer WAV.
        let prepared = prepare_timeline_and_audio(&match_cfg, &compiled, 81_132, 360, &opts)?;
        let ann_path = prepared
            .announcer_guard
            .as_ref()
            .ok_or("expected announcer WAV guard")?
            .path();
        let reader = hound::WavReader::open(ann_path)?;
        let mut peak = 0.0_f32;
        for sample in reader.into_samples::<i16>() {
            peak = peak.max((f32::from(sample?) / 32_768.0).abs());
        }
        assert!(
            peak > 0.55,
            "expected phase_two.wav (amp ~0.67) to be scheduled on Boss Enrage, got peak={peak}"
        );

        // Without enrage threshold, `phase_two.wav` must NOT trigger (pure silence with Disabled intro).
        raid_cfg.boss_base_overrides.enrage_hp_threshold = None;
        let match_no_enrage = sim_core::build_raid_wave_match(&raid_cfg, 0, 81_132, None, None)?;
        let compiled_no = CompiledMatch::try_new(&match_no_enrage)?;
        let prepared_no =
            prepare_timeline_and_audio(&match_no_enrage, &compiled_no, 81_132, 360, &opts)?;
        let ann_no_path = prepared_no
            .announcer_guard
            .as_ref()
            .ok_or("expected announcer WAV guard")?
            .path();
        let reader_no = hound::WavReader::open(ann_no_path)?;
        let mut peak_no = 0.0_f32;
        for sample in reader_no.into_samples::<i16>() {
            peak_no = peak_no.max((f32::from(sample?) / 32_768.0).abs());
        }
        assert!(
            peak_no < 1e-4,
            "without Enrage event, phase_two.wav must remain silent, got peak={peak_no}"
        );

        let _ = fs::remove_dir_all(&vdir);
        Ok(())
    }

    fn assert_common_vui_args(args: &[String], expected_aspect: &str, label: &str) {
        let has_pair =
            |key: &str, val: &str| -> bool { args.windows(2).any(|w| w[0] == key && w[1] == val) };
        assert!(
            has_pair("-aspect", expected_aspect),
            "{label} must pass -aspect {expected_aspect}: {args:?}"
        );
        for (key, val) in [
            ("-color_range", "tv"),
            ("-colorspace", "bt709"),
            ("-color_primaries", "bt709"),
            ("-color_trc", "bt709"),
        ] {
            assert!(
                has_pair(key, val),
                "{label} missing VUI flag {key} {val}: {args:?}"
            );
        }
        assert!(
            !args.iter().any(|a| a == "-use_editlist"),
            "{label} must preserve default MP4 edit list (elst): {args:?}"
        );
    }

    #[test]
    fn ffmpeg_commands_include_bt709_tv_range_sar_and_aspect_for_all_paths() {
        let expected_vfilter = VIDEO_COLOR_FILTER;
        assert!(
            expected_vfilter
                .starts_with("scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1:1")
        );
        let has_pair = |args: &[String], key: &str, val: &str| -> bool {
            args.windows(2).any(|w| w[0] == key && w[1] == val)
        };

        // 1. Case A (no voice bank / BGM): uses `-vf`, never `-filter_complex`, exact `-aspect 9:16` / `16:9`.
        for (aspect, w, h, aspect_str) in [
            (AspectRatio::Vertical9x16, 1080, 1920, "9:16"),
            (AspectRatio::Widescreen16x9, 1920, 1080, "16:9"),
        ] {
            let opts = ExportOptions::new(aspect, PathBuf::from("out.mp4"));
            for sfx in [Some(Path::new("sfx.wav")), None] {
                let cmd = build_ffmpeg_command(w, h, 60, 60, sfx, None, &opts);
                let args: Vec<String> = cmd
                    .get_args()
                    .map(|a| a.to_string_lossy().into_owned())
                    .collect();
                assert!(
                    has_pair(&args, "-vf", expected_vfilter),
                    "Case A ({aspect_str}, sfx={sfx:?}) must pass BT.709/SAR -vf: {args:?}"
                );
                assert!(!args.iter().any(|a| a == "-filter_complex"));
                assert_common_vui_args(&args, aspect_str, "Case A");
            }
        }

        // 2. Case B (auto-mix with BGM / announcer): puts video filter in `-filter_complex` & maps `[vout]`, no `-vf`.
        for (aspect, w, h, aspect_str) in [
            (AspectRatio::Vertical9x16, 1080, 1920, "9:16"),
            (AspectRatio::Widescreen16x9, 1920, 1080, "16:9"),
        ] {
            let mut opts = ExportOptions::new(aspect, PathBuf::from("out.mp4"));
            opts.bgm_path = Some(PathBuf::from("bgm.mp3"));
            let cmd = build_ffmpeg_command(
                w,
                h,
                60,
                60,
                Some(Path::new("sfx.wav")),
                Some(Path::new("ann.wav")),
                &opts,
            );
            let args: Vec<String> = cmd
                .get_args()
                .map(|a| a.to_string_lossy().into_owned())
                .collect();
            assert!(!args.iter().any(|a| a == "-vf"));
            let fc_pos = args
                .iter()
                .position(|a| a == "-filter_complex")
                .expect("Case B must use -filter_complex");
            assert!(
                args[fc_pos + 1].contains(&format!("[0:v]{expected_vfilter}[vout]")),
                "Case B filter_complex missing [vout] chain: {}",
                args[fc_pos + 1]
            );
            assert!(has_pair(&args, "-map", "[vout]"));
            assert_common_vui_args(&args, aspect_str, "Case B");
        }

        // 3. Scene export (`build_scene_ffmpeg_command`): puts video filter in `-filter_complex` & maps `[vout]`.
        let scene_cmd = build_scene_ffmpeg_command(
            1920,
            1080,
            60,
            60,
            Some(Path::new("silent.wav")),
            false,
            &SceneAudioOptions::default(),
            Path::new("scene.mp4"),
        );
        let scene_args: Vec<String> = scene_cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(!scene_args.iter().any(|a| a == "-vf"));
        let fc_pos = scene_args
            .iter()
            .position(|a| a == "-filter_complex")
            .expect("Scene export must use -filter_complex");
        assert!(scene_args[fc_pos + 1].contains(&format!("[0:v]{expected_vfilter}[vout]")));
        assert!(has_pair(&scene_args, "-map", "[vout]"));
        assert_common_vui_args(&scene_args, "16:9", "Scene");
    }

    #[test]
    fn prepare_audio_diagnostic_matches_production_pcm_and_observes_mini_ko_and_final_ko()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::audio_diag::{
            AudioEventDetail, AudioMixObserver, EmittedVoiceDetail, VoiceOrigin,
        };

        #[derive(Default)]
        struct DiagLog {
            events: Vec<AudioEventDetail>,
            voices: Vec<EmittedVoiceDetail>,
        }
        impl AudioMixObserver for DiagLog {
            fn on_event(&mut self, detail: &AudioEventDetail) {
                self.events.push(detail.clone());
            }
            fn on_voice(
                &mut self,
                detail: &EmittedVoiceDetail,
                _mono: &[f32],
                _components: &[crate::audio_diag::SynthesizedComponent],
            ) {
                self.voices.push(detail.clone());
            }
        }

        let config = mini_ko_and_final_ko_raid_fixture()?;
        let compiled = CompiledMatch::try_new(&config)?;
        let mut opts = ExportOptions::new(AspectRatio::Vertical9x16, PathBuf::from("diag.mp4"));
        opts.max_ticks = Some(1200);
        opts.post_ko_ticks = 20;

        let baseline = prepare_timeline_and_audio(&config, &compiled, 76_003, 1200, &opts)?;
        let baseline_wav = std::fs::read(
            baseline
                .sfx_guard
                .as_ref()
                .expect("baseline SFX wav must exist")
                .path(),
        )?;

        let mut cap_obs = parity_reference::Data::default();
        let mut diag_obs = DiagLog::default();
        let diag = prepare_audio_diagnostic(&config, 76_003, &opts, &mut cap_obs, &mut diag_obs)?;

        assert_eq!(diag.final_state_hash, baseline.final_state_hash);
        assert_eq!(diag.timeline.output_frames, baseline.timeline.output_frames);
        assert_eq!(diag.audio_route, Some(MasteredSfxRoute::DirectAacInput));
        let track = diag
            .track
            .as_ref()
            .expect("diagnostic track must be returned");
        let diag_wav = cap_obs
            .wav
            .as_ref()
            .expect("observer must receive mastered WAV");
        assert_eq!(
            diag_wav, &baseline_wav,
            "prepare_audio_diagnostic mastered WAV must be bit-identical to production Pass 1"
        );
        let encoded_s16 =
            crate::audio_diag::encode_pcm_s16_wav_bytes(2, &track.mastered_samples())?;
        assert_eq!(
            encoded_s16, baseline_wav,
            "encode_pcm_s16_wav_bytes(track.mastered_samples()) must be bit-identical to write_wav"
        );
        assert!(
            diag_obs
                .events
                .iter()
                .any(|e| e.batch_kind == AudioBatchKind::Blow)
                && diag_obs
                    .events
                    .iter()
                    .any(|e| e.batch_kind == AudioBatchKind::Elimination),
            "raid fixture must observe Blow and Elimination split batches"
        );
        assert!(
            diag_obs
                .voices
                .iter()
                .any(|v| v.origin == VoiceOrigin::FallbackKoPunch),
            "Mini-KO split must observe FallbackKoPunch"
        );
        Ok(())
    }

    #[test]
    fn mux_video_copy_with_audio_wav_preserves_video_bitstream_and_reports_av_timestamps()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = std::env::temp_dir().join(format!(
            "kurok_av_mux_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir)?;
        let silent_mp4 = dir.join("silent.mp4");
        let audio_wav = dir.join("audio.wav");
        let synced_mp4 = dir.join("synced.mp4");

        // Create a deterministic 30-frame (0.5 s) silent 60 FPS H.264 MP4 matching production flags.
        let status = Command::new("ffmpeg")
            .args([
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=#16191E:s=320x180:r=60:d=0.5",
                "-frames:v",
                "30",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-video_track_timescale",
                "60000",
                "-movflags",
                "+faststart",
            ])
            .arg(&silent_mp4)
            .status()?;
        assert!(
            status.success(),
            "ffmpeg failed generating synthetic silent MP4"
        );

        // Exact 30 frames * 800 stereo sample frames = 24_000 stereo frames = 0.5 s.
        let mut track = AudioTrack::with_seed(30, 48_209);
        track.mix_frame_events(
            5,
            &[SimEvent::UltimateActivated {
                tick: 6,
                runner_id: String::from("demon_katana"),
                ultimate_name: String::from("Iaido Flash Cut"),
                duration_ticks: 44,
                position: [0.0, 0.0],
            }],
            6.0,
        );
        track.write_wav(&audio_wav)?;

        let src_probe = probe_silent_video_integrity(&silent_mp4)?;
        assert_eq!(src_probe.nb_read_packets, 30);
        assert_eq!(src_probe.audio_stream_count, 0);
        assert_eq!(src_probe.video_stream_sha256.len(), 64);

        let synced = mux_video_copy_with_audio_wav(&silent_mp4, &audio_wav, &synced_mp4)?;
        assert_eq!(synced.video.nb_read_packets, 30);
        assert_eq!(
            synced.video.video_stream_sha256, src_probe.video_stream_sha256,
            "video stream-copy bitstream SHA-256 must match source bit-identically"
        );
        assert_eq!(synced.audio_codec, "aac");
        assert_eq!(synced.audio_sample_rate, 48_000);
        assert_eq!(synced.audio_channels, 2);
        assert!(
            (synced.audio_duration_secs - 0.5).abs() < 0.06,
            "AAC duration {} s should stay within priming/padding bounds of 0.5 s",
            synced.audio_duration_secs
        );

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn signature_axe_activation_export_path_routes_signature_and_preserves_classic()
    -> Result<(), Box<dyn std::error::Error>> {
        use sim_core::{FighterOverride, UltimateMode};

        #[derive(Default)]
        struct VoiceLog {
            voices: Vec<crate::audio_diag::EmittedVoiceDetail>,
        }

        impl crate::audio_diag::AudioMixObserver for VoiceLog {
            fn on_voice(
                &mut self,
                detail: &crate::audio_diag::EmittedVoiceDetail,
                _: &[f32],
                _: &[crate::audio_diag::SynthesizedComponent],
            ) {
                self.voices.push(detail.clone());
            }
        }

        let run_mode = |mode: UltimateMode| -> Result<
            (parity_reference::Data, VoiceLog),
            Box<dyn std::error::Error>,
        > {
            let mut config = sim_core::build_duel_match(48_209, "executioner_axe", "aegis_shield")?;
            config.rules.ultimates_enabled = true;
            config.rules.ultimate_mode = mode;
            config.contestants[0].overrides = Some(FighterOverride {
                initial_ult_gauge: Some(100.0),
                ..FighterOverride::default()
            });
            config.contestants[1].overrides = Some(FighterOverride {
                initial_ult_gauge: Some(100.0),
                ..FighterOverride::default()
            });
            let mut opts =
                ExportOptions::new(AspectRatio::Vertical9x16, PathBuf::from("unused.mp4"));
            opts.max_ticks = Some(40);
            opts.intro_announcer = MatchIntroAnnouncer::Disabled;
            let mut cap_obs = parity_reference::Data::default();
            let mut diag_obs = VoiceLog::default();
            let _ = prepare_audio_diagnostic(&config, 48_209, &opts, &mut cap_obs, &mut diag_obs)?;
            Ok((cap_obs, diag_obs))
        };

        let kind_by_runner =
            |cap: &parity_reference::Data,
             log: &VoiceLog|
             -> std::collections::BTreeMap<String, crate::procedural_sfx::SfxKind> {
                let first_events = &cap.snapshots[0].1;
                log.voices
                    .iter()
                    .filter(|v| {
                        v.bus == crate::audio_diag::AudioBusKind::Ultimate && v.output_frame == 0
                    })
                    .filter_map(|v| {
                        let ord = v.original_event_ordinal?;
                        match first_events.get(ord)? {
                            SimEvent::UltimateActivated { runner_id, .. } => {
                                Some((runner_id.clone(), v.kind))
                            }
                            _ => None,
                        }
                    })
                    .collect()
            };

        let (sig_cap, sig_obs) = run_mode(UltimateMode::Signature)?;
        let (cls_cap, cls_obs) = run_mode(UltimateMode::Classic)?;

        let sig_kinds = kind_by_runner(&sig_cap, &sig_obs);
        let cls_kinds = kind_by_runner(&cls_cap, &cls_obs);
        assert_eq!(sig_kinds.len(), 2, "expected 2 frame-0 activations");
        assert_eq!(cls_kinds.len(), 2, "expected 2 frame-0 activations");
        assert_eq!(
            sig_kinds.get("executioner_axe").copied(),
            Some(crate::procedural_sfx::SfxKind::GuillotineRampage),
            "export.rs Signature Axe activation must route to GuillotineRampage"
        );
        assert_eq!(
            sig_kinds.get("aegis_shield").copied(),
            Some(crate::procedural_sfx::SfxKind::AegisBastionNova),
            "export.rs Signature Aegis Shield activation must route to AegisBastionNova"
        );
        assert_eq!(
            cls_kinds.get("executioner_axe").copied(),
            Some(crate::procedural_sfx::SfxKind::UltimateTrigger),
            "export.rs Classic Axe activation must retain UltimateTrigger"
        );
        assert_eq!(
            cls_kinds.get("aegis_shield").copied(),
            Some(crate::procedural_sfx::SfxKind::UltimateTrigger),
            "export.rs Classic Aegis Shield activation must retain UltimateTrigger"
        );
        Ok(())
    }

    mod automix_pts_regression {
        use super::*;
        use std::io::Write;
        use std::sync::atomic::{AtomicU64, Ordering};

        const SR: u32 = 48_000;
        const SAMPLES_PER_FRAME: u32 = 800;
        const TEST_W: u32 = 64;
        const TEST_H: u32 = 64;

        struct TempDirGuard(PathBuf);

        impl TempDirGuard {
            fn new(prefix: &str) -> Result<Self, Box<dyn std::error::Error>> {
                static COUNTER: AtomicU64 = AtomicU64::new(0);
                let id = COUNTER.fetch_add(1, Ordering::Relaxed);
                let dir = std::env::temp_dir().join(format!(
                    "sim_render_{prefix}_{}_{}",
                    std::process::id(),
                    id
                ));
                if dir.exists() {
                    let _ = fs::remove_dir_all(&dir);
                }
                fs::create_dir_all(&dir)?;
                Ok(Self(dir))
            }

            fn path(&self) -> &Path {
                &self.0
            }
        }

        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        #[expect(
            clippy::cast_possible_truncation,
            reason = "diagnostic audio waveform values are clamped to [-0.95, 0.95] before f32 PCM encoding"
        )]
        fn to_pcm_f32(sample: f64) -> f32 {
            sample.clamp(-0.95, 0.95) as f32
        }

        /// Writes a deterministic 48 kHz stereo PCM16 WAV with a steady active bed (engaging
        /// dynamic loudnorm EBU R128 gating), an early marker burst at `[1.00s, 1.08s)`, a
        /// quiet pre-tail reference trough at `[end - 180ms, end - 100ms)`, and a high-energy
        /// near-EOF marker burst at `[end - 75ms, end - 25ms)` plus active final tail bed.
        fn write_diagnostic_sfx_wav(
            path: &Path,
            total_frames: u32,
        ) -> Result<(), Box<dyn std::error::Error>> {
            let total_samples = total_frames * SAMPLES_PER_FRAME;
            let early_start = SR; // 1.000 s
            let early_end = SR + 3_840; // 1.080 s
            let trough_start = total_samples.saturating_sub(8_640); // -180 ms
            let trough_end = total_samples.saturating_sub(4_800); // -100 ms
            let tail_marker_start = total_samples.saturating_sub(3_600); // -75 ms
            let tail_marker_end = total_samples.saturating_sub(1_200); // -25 ms

            let mut pcm = Vec::with_capacity(usize::try_from(total_samples)? * 2);
            for n in 0..total_samples {
                let t = f64::from(n) / f64::from(SR);
                let mut sample = if (trough_start..trough_end).contains(&n) {
                    0.015 * (std::f64::consts::TAU * 220.0 * t).sin()
                } else {
                    0.10 * (std::f64::consts::TAU * 190.0 * t).sin()
                        + 0.06 * (std::f64::consts::TAU * 520.0 * t).sin()
                        + 0.03 * (std::f64::consts::TAU * 1_140.0 * t).sin()
                };
                if (early_start..early_end).contains(&n) {
                    sample += 0.42 * (std::f64::consts::TAU * 1_240.0 * t).sin();
                }
                if (tail_marker_start..tail_marker_end).contains(&n) {
                    sample += 0.45 * (std::f64::consts::TAU * 1_480.0 * t).sin();
                }
                let val = to_pcm_f32(sample);
                pcm.push(val);
                pcm.push(val);
            }
            crate::audio_diag::write_pcm_s16_wav(path, 2, &pcm)?;
            Ok(())
        }

        fn write_diagnostic_bgm_wav(
            path: &Path,
            total_frames: u32,
        ) -> Result<(), Box<dyn std::error::Error>> {
            let total_samples = (total_frames + 60) * SAMPLES_PER_FRAME;
            let mut pcm = Vec::with_capacity(usize::try_from(total_samples)? * 2);
            for n in 0..total_samples {
                let t = f64::from(n) / f64::from(SR);
                let l = to_pcm_f32(
                    0.09 * (std::f64::consts::TAU * 110.0 * t).sin()
                        + 0.05 * (std::f64::consts::TAU * 330.0 * t).sin(),
                );
                let r = to_pcm_f32(
                    0.09 * (std::f64::consts::TAU * 110.0 * t).sin()
                        + 0.05 * (std::f64::consts::TAU * 275.0 * t).sin(),
                );
                pcm.push(l);
                pcm.push(r);
            }
            crate::audio_diag::write_pcm_s16_wav(path, 2, &pcm)?;
            Ok(())
        }

        fn write_diagnostic_announcer_wav(
            path: &Path,
            total_frames: u32,
        ) -> Result<(), Box<dyn std::error::Error>> {
            let total_samples = total_frames * SAMPLES_PER_FRAME;
            let mut pcm = Vec::with_capacity(usize::try_from(total_samples)? * 2);
            for n in 0..total_samples {
                let t = f64::from(n) / f64::from(SR);
                let s = if (9_600..33_600).contains(&n) {
                    to_pcm_f32(0.32 * (std::f64::consts::TAU * 680.0 * t).sin())
                } else {
                    0.0
                };
                pcm.push(s);
                pcm.push(s);
            }
            crate::audio_diag::write_pcm_s16_wav(path, 2, &pcm)?;
            Ok(())
        }

        fn rms_stereo_window(
            interleaved_f32: &[f32],
            start_frame: u32,
            end_frame: u32,
        ) -> Result<f64, Box<dyn std::error::Error>> {
            let start = usize::try_from(start_frame)?.saturating_mul(2);
            let end = usize::try_from(end_frame)?
                .saturating_mul(2)
                .min(interleaved_f32.len());
            if end <= start {
                return Ok(0.0);
            }
            let slice = &interleaved_f32[start..end];
            let count = u32::try_from(slice.len())?;
            let sum_sq: f64 = slice.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            Ok((sum_sq / f64::from(count)).sqrt())
        }

        fn build_filtergraph_cmd(
            input_paths: &[&Path],
            filter: &str,
            out_args: &[&str],
        ) -> Command {
            let mut cmd = Command::new("ffmpeg");
            cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin", "-xerror"]);
            for p in input_paths {
                cmd.arg("-i").arg(p);
            }
            cmd.args(["-filter_complex", filter, "-map", "[aout]"])
                .args(out_args);
            cmd
        }

        fn assert_contiguous_filtergraph_framehash(
            stdout_fh: &str,
            total_frames: u32,
            expected_samples: i64,
        ) -> Result<(), Box<dyn std::error::Error>> {
            let mut running_samples: i64 = 0;
            for line in stdout_fh.lines() {
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let cols: Vec<&str> = line.split(',').map(str::trim).collect();
                assert!(cols.len() >= 6, "unexpected framehash row: {line}");
                let pts: i64 = cols[2].parse()?;
                let dur: i64 = cols[3].parse()?;
                let bytes: i64 = cols[4].parse()?;
                assert_eq!(bytes % 8, 0, "stereo f32 byte count must be divisible by 8");
                let samples = bytes / 8;
                assert_eq!(
                    samples, dur,
                    "frames={total_frames}: filter frame duration mismatch (samples={samples}, dur={dur})"
                );
                assert_eq!(
                    pts,
                    running_samples,
                    "frames={total_frames}: non-contiguous filter-output PTS (pts={pts}, expected={running_samples}, gap={})",
                    pts - running_samples
                );
                running_samples += samples;
            }
            assert_eq!(
                running_samples, expected_samples,
                "frames={total_frames}: filter-output total samples {running_samples} != expected {expected_samples}"
            );
            Ok(())
        }

        /// Runs the exact `build_automix_filter_complex` string through FFmpeg and checks both
        /// contiguous filter-output timestamps (`framehash`) and actual decoded `f32` PCM payload.
        fn run_filtergraph_and_check(
            total_frames: u32,
            sfx_wav: &Path,
            announcer_wav: Option<&Path>,
            bgm_wav: Option<&Path>,
            opts: &ExportOptions,
        ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
            let duration_secs = f64::from(total_frames) / 60.0;
            let mut input_paths: Vec<&Path> = vec![sfx_wav];
            let sfx_idx = Some(0_usize);
            let ann_idx = announcer_wav.map(|p| {
                let idx = input_paths.len();
                input_paths.push(p);
                idx
            });
            let bgm_idx = bgm_wav.map(|p| {
                let idx = input_paths.len();
                input_paths.push(p);
                idx
            });

            let filter =
                build_automix_filter_complex(sfx_idx, ann_idx, bgm_idx, duration_secs, opts);
            let expected_samples_u32 = total_frames * SAMPLES_PER_FRAME;
            let expected_samples = i64::from(expected_samples_u32);

            let out_fh = build_filtergraph_cmd(
                &input_paths,
                &filter,
                &[
                    "-c:a",
                    "pcm_f32le",
                    "-f",
                    "framehash",
                    "-hash",
                    "sha256",
                    "-",
                ],
            )
            .output()?;
            assert!(
                out_fh.status.success(),
                "ffmpeg filtergraph framehash failed for {total_frames}f: {}",
                String::from_utf8_lossy(&out_fh.stderr)
            );
            assert_contiguous_filtergraph_framehash(
                &String::from_utf8(out_fh.stdout)?,
                total_frames,
                expected_samples,
            )?;

            let out_pcm = build_filtergraph_cmd(
                &input_paths,
                &filter,
                &["-c:a", "pcm_f32le", "-f", "f32le", "-"],
            )
            .output()?;
            assert!(
                out_pcm.status.success(),
                "ffmpeg filtergraph f32le dump failed for {total_frames}f: {}",
                String::from_utf8_lossy(&out_pcm.stderr)
            );
            assert_eq!(
                out_pcm.stdout.len(),
                usize::try_from(expected_samples_u32)? * 8,
                "frames={total_frames}: raw PCM byte length mismatch"
            );
            let (chunks, remainder) = out_pcm.stdout.as_chunks::<4>();
            assert!(
                remainder.is_empty(),
                "f32le PCM byte stream must align to 4 bytes"
            );
            Ok(chunks.iter().map(|&c| f32::from_le_bytes(c)).collect())
        }

        fn render_synthetic_mp4(
            total_frames: u32,
            sfx_wav: &Path,
            announcer_wav: Option<&Path>,
            opts: &ExportOptions,
        ) -> Result<(), Box<dyn std::error::Error>> {
            let mut cmd = build_ffmpeg_command(
                TEST_W,
                TEST_H,
                60,
                u64::from(total_frames),
                Some(sfx_wav),
                announcer_wav,
                opts,
            );
            let mut child = cmd.spawn()?;
            let stderr_handle = spawn_stderr_drain(child.stderr.take());
            let mut stdin = child
                .stdin
                .take()
                .ok_or("ffmpeg child stdin pipe unavailable")?;
            let frame_bytes = vec![96_u8; usize::try_from(TEST_W * TEST_H * 4)?];
            let mut write_err = None;
            for _ in 0..total_frames {
                if let Err(err) = stdin.write_all(&frame_bytes) {
                    write_err = Some(err);
                    break;
                }
            }
            drop(stdin);
            let status = child.wait()?;
            let stderr_text = stderr_handle
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            assert!(
                status.success(),
                "production ffmpeg render failed for {total_frames}f (write_err={write_err:?}): {stderr_text}"
            );
            if let Some(err) = write_err {
                return Err(err.into());
            }
            Ok(())
        }

        fn parse_key_value_blocks(
            stdout: &str,
            section_tag: &str,
        ) -> Vec<std::collections::BTreeMap<String, String>> {
            let open = format!("[{section_tag}]");
            let close = format!("[/{section_tag}]");
            let mut blocks = Vec::new();
            let mut current: Option<std::collections::BTreeMap<String, String>> = None;
            for line in stdout.lines().map(str::trim) {
                if line == open {
                    current = Some(std::collections::BTreeMap::new());
                } else if line == close {
                    if let Some(map) = current.take() {
                        blocks.push(map);
                    }
                } else if let Some(map) = current.as_mut()
                    && let Some((k, v)) = line.split_once('=')
                {
                    map.insert(k.to_owned(), v.to_owned());
                }
            }
            blocks
        }

        fn verify_mp4_full_decode(
            mp4: &Path,
            total_frames: u32,
        ) -> Result<(), Box<dyn std::error::Error>> {
            let dec = Command::new("ffmpeg")
                .args([
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-nostdin",
                    "-xerror",
                    "-i",
                ])
                .arg(mp4)
                .args(["-f", "null", "-"])
                .output()?;
            assert!(
                dec.status.success(),
                "full decode failed for {total_frames}f: {}",
                String::from_utf8_lossy(&dec.stderr)
            );
            Ok(())
        }

        fn verify_mp4_audio_packets(
            mp4: &Path,
            total_frames: u32,
        ) -> Result<(), Box<dyn std::error::Error>> {
            let probe = Command::new("ffprobe")
                .args([
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "stream=codec_name,sample_rate,channels,channel_layout,time_base,start_pts,duration_ts:packet=pts,duration",
                    "-of",
                    "default=noprint_wrappers=0",
                ])
                .arg(mp4)
                .output()?;
            assert!(
                probe.status.success(),
                "ffprobe audio failed for {total_frames}f"
            );
            let stdout = String::from_utf8(probe.stdout)?;
            let nominal = i64::from(total_frames * SAMPLES_PER_FRAME);

            let streams = parse_key_value_blocks(&stdout, "STREAM");
            assert_eq!(
                streams.len(),
                1,
                "frames={total_frames}: expected 1 audio stream"
            );
            let s = &streams[0];
            assert_eq!(s.get("codec_name").map(String::as_str), Some("aac"));
            assert_eq!(s.get("sample_rate").map(String::as_str), Some("48000"));
            assert_eq!(s.get("channels").map(String::as_str), Some("2"));
            assert_eq!(s.get("channel_layout").map(String::as_str), Some("stereo"));
            assert_eq!(s.get("time_base").map(String::as_str), Some("1/48000"));
            assert_eq!(s.get("start_pts").map(String::as_str), Some("0"));
            let duration_ts: i64 = s
                .get("duration_ts")
                .ok_or("missing audio duration_ts")?
                .parse()?;
            assert_eq!(
                duration_ts, nominal,
                "frames={total_frames}: audio stream duration_ts {duration_ts} != nominal {nominal}"
            );

            let packet_blocks = parse_key_value_blocks(&stdout, "PACKET");
            assert!(
                !packet_blocks.is_empty(),
                "frames={total_frames}: no AAC packets found"
            );
            let a_pkts: Vec<(i64, i64)> = packet_blocks
                .iter()
                .map(|block| -> Result<(i64, i64), Box<dyn std::error::Error>> {
                    let pts: i64 = block.get("pts").ok_or("missing packet pts")?.parse()?;
                    let dur: i64 = block
                        .get("duration")
                        .ok_or("missing packet duration")?
                        .parse()?;
                    Ok((pts, dur))
                })
                .collect::<Result<_, _>>()?;
            let first_pts = a_pkts[0].0;
            assert!(
                (-1_024..=0).contains(&first_pts),
                "frames={total_frames}: AAC priming exceeds one frame (first_pts={first_pts})"
            );
            for (idx, &(pts, dur)) in a_pkts.iter().enumerate() {
                assert!(
                    dur > 0,
                    "frames={total_frames}: non-positive AAC packet duration {dur} at pkt[{idx}]"
                );
                if idx + 1 < a_pkts.len() {
                    assert_eq!(
                        dur, 1_024,
                        "frames={total_frames}: unexplained internal AAC packet duration {dur} != 1024 at pkt[{idx}] (pts={pts})"
                    );
                    let next_pts = a_pkts[idx + 1].0;
                    assert_eq!(
                        pts + dur,
                        next_pts,
                        "frames={total_frames}: AAC packet PTS discontinuity at pkt[{idx}] ({pts} + {dur} != {next_pts})"
                    );
                }
            }
            let &(last_pts, last_dur) = a_pkts.last().ok_or("no AAC packets")?;
            let pkt_pad = (last_pts + last_dur) - nominal;
            assert!(
                (0..=1_023).contains(&pkt_pad),
                "frames={total_frames}: AAC packet tail padding {pkt_pad} outside 0..=1023 (last_pts={last_pts}, last_dur={last_dur}, nominal={nominal})"
            );
            Ok(())
        }

        fn verify_mp4_video_packets(
            mp4: &Path,
            total_frames: u32,
        ) -> Result<(), Box<dyn std::error::Error>> {
            let v_probe = Command::new("ffprobe")
                .args([
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_name,r_frame_rate,avg_frame_rate,time_base,start_pts,duration_ts:packet=pts,duration",
                    "-of",
                    "default=noprint_wrappers=0",
                ])
                .arg(mp4)
                .output()?;
            assert!(
                v_probe.status.success(),
                "ffprobe video failed for {total_frames}f"
            );
            let v_stdout = String::from_utf8(v_probe.stdout)?;
            let streams = parse_key_value_blocks(&v_stdout, "STREAM");
            assert_eq!(
                streams.len(),
                1,
                "frames={total_frames}: expected 1 video stream"
            );
            let s = &streams[0];
            assert_eq!(s.get("codec_name").map(String::as_str), Some("h264"));
            assert_eq!(s.get("r_frame_rate").map(String::as_str), Some("60/1"));
            assert_eq!(s.get("avg_frame_rate").map(String::as_str), Some("60/1"));
            assert_eq!(s.get("time_base").map(String::as_str), Some("1/60000"));
            assert_eq!(s.get("start_pts").map(String::as_str), Some("0"));
            let duration_ts: i64 = s
                .get("duration_ts")
                .ok_or("missing video duration_ts")?
                .parse()?;
            assert_eq!(
                duration_ts,
                i64::from(total_frames) * 1_000,
                "frames={total_frames}: video duration_ts mismatch"
            );

            let mut v_pkts: Vec<(i64, i64)> = parse_key_value_blocks(&v_stdout, "PACKET")
                .iter()
                .map(|p| -> Result<(i64, i64), Box<dyn std::error::Error>> {
                    let pts: i64 = p.get("pts").ok_or("missing video pts")?.parse()?;
                    let dur: i64 = p.get("duration").ok_or("missing video duration")?.parse()?;
                    Ok((pts, dur))
                })
                .collect::<Result<_, _>>()?;
            assert_eq!(
                v_pkts.len(),
                usize::try_from(total_frames)?,
                "frames={total_frames}: video packet count mismatch"
            );
            v_pkts.sort_by_key(|&(pts, _)| pts);
            for (idx, &(pts, dur)) in v_pkts.iter().enumerate() {
                let expected_pts = i64::from(u32::try_from(idx)?) * 1_000;
                assert_eq!(
                    pts, expected_pts,
                    "frames={total_frames}: exact video PTS drift at frame {idx}"
                );
                assert_eq!(
                    dur, 1_000,
                    "frames={total_frames}: exact video packet duration mismatch at frame {idx}"
                );
            }
            Ok(())
        }

        fn verify_mp4_framehash_contract(
            mp4: &Path,
            total_frames: u32,
        ) -> Result<(), Box<dyn std::error::Error>> {
            let fh = Command::new("ffmpeg")
                .args([
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-nostdin",
                    "-xerror",
                    "-noautorotate",
                    "-i",
                ])
                .arg(mp4)
                .args([
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0",
                    "-c:a",
                    "pcm_f32le",
                    "-af",
                    "asetnsamples=n=1024:p=0",
                    "-fps_mode",
                    "passthrough",
                    "-c:v",
                    "rawvideo",
                    "-pix_fmt",
                    "rgba",
                    "-threads:v",
                    "1",
                    "-f",
                    "framehash",
                    "-hash",
                    "sha256",
                    "-",
                ])
                .output()?;
            assert!(
                fh.status.success(),
                "framehash decode failed for {total_frames}f: {}",
                String::from_utf8_lossy(&fh.stderr)
            );
            let mut decoded_video_frames: u32 = 0;
            let mut decoded_audio_samples: i64 = 0;
            for line in String::from_utf8(fh.stdout)?.lines() {
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let cols: Vec<&str> = line.split(',').map(str::trim).collect();
                assert!(cols.len() >= 6, "unexpected framehash row: {line}");
                let stream_idx = cols[0];
                let pts: i64 = cols[2].parse()?;
                let dur: i64 = cols[3].parse()?;
                let bytes: i64 = cols[4].parse()?;
                if stream_idx == "0" {
                    assert_eq!(pts, i64::from(decoded_video_frames));
                    assert_eq!(dur, 1);
                    assert_eq!(bytes, i64::from(TEST_W * TEST_H * 4));
                    decoded_video_frames += 1;
                } else if stream_idx == "1" {
                    assert_eq!(bytes % 8, 0);
                    let samples = bytes / 8;
                    assert_eq!(samples, dur);
                    assert_eq!(
                        pts,
                        decoded_audio_samples,
                        "frames={total_frames}: decoded MP4 audio PTS drift (pts={pts}, expected={decoded_audio_samples}, gap={})",
                        pts - decoded_audio_samples
                    );
                    decoded_audio_samples += samples;
                }
            }
            assert_eq!(decoded_video_frames, total_frames);
            let expected_samples = i64::from(total_frames * SAMPLES_PER_FRAME);
            let pad = decoded_audio_samples - expected_samples;
            assert!(
                (0..=1_023).contains(&pad),
                "frames={total_frames}: decoded MP4 audio samples {decoded_audio_samples} outside valid AAC padding range [{expected_samples}, {}] (delta={pad})",
                expected_samples + 1_023
            );
            Ok(())
        }

        /// Runs the actual production `build_ffmpeg_command` (H.264 + AAC + MP4 muxing) and
        /// validates the exact production stream contract.
        fn render_and_verify_mp4_contract(
            total_frames: u32,
            sfx_wav: &Path,
            announcer_wav: Option<&Path>,
            opts: &ExportOptions,
        ) -> Result<(), Box<dyn std::error::Error>> {
            render_synthetic_mp4(total_frames, sfx_wav, announcer_wav, opts)?;
            verify_mp4_full_decode(&opts.out_path, total_frames)?;
            verify_mp4_audio_packets(&opts.out_path, total_frames)?;
            verify_mp4_video_packets(&opts.out_path, total_frames)?;
            verify_mp4_framehash_contract(&opts.out_path, total_frames)?;
            Ok(())
        }

        #[test]
        fn automix_loudnorm_filtergraph_preserves_contiguous_pts_and_payload_across_all_six_remainders()
        -> Result<(), Box<dyn std::error::Error>> {
            let tmp = TempDirGuard::new("automix_pts_fg")?;
            let bgm_wav = tmp.path().join("bgm.wav");
            write_diagnostic_bgm_wav(&bgm_wav, 600)?;

            let opts = ExportOptions::new(AspectRatio::Vertical9x16, tmp.path().join("unused.mp4"));

            // Cover <3s (121f, 179f), exact 3.0s loudnorm lookahead boundary (180f -> 181f),
            // and all 6 remainder classes (output_frames % 6 == 0..=5) at both short (~5s,
            // matching W6 304f) and longer (~9s) durations.
            for &total_frames in &[
                121_u32, 179, 180, 181, 300, 301, 302, 303, 304, 305, 540, 541, 542, 543, 544, 545,
            ] {
                let sfx_wav = tmp.path().join(format!("sfx_{total_frames}.wav"));
                let ann_wav = tmp.path().join(format!("ann_{total_frames}.wav"));
                write_diagnostic_sfx_wav(&sfx_wav, total_frames)?;
                write_diagnostic_announcer_wav(&ann_wav, total_frames)?;

                let pcm = run_filtergraph_and_check(
                    total_frames,
                    &sfx_wav,
                    Some(&ann_wav),
                    Some(&bgm_wav),
                    &opts,
                )?;

                // Verify identifiable signal regions are preserved in place (not truncated or
                // replaced with artificial silence), accounting for small filter group delay.
                let total_samples = total_frames * SAMPLES_PER_FRAME;
                let early_rms = rms_stereo_window(&pcm, SR + 400, SR + 3_400)?;
                let trough_rms =
                    rms_stereo_window(&pcm, total_samples - 8_200, total_samples - 5_200)?;
                let tail_marker_rms =
                    rms_stereo_window(&pcm, total_samples - 3_200, total_samples - 1_400)?;
                let final_tail_rms = rms_stereo_window(&pcm, total_samples - 600, total_samples)?;
                assert!(
                    early_rms > trough_rms * 2.0,
                    "frames={total_frames}: early marker burst not preserved (early_rms={early_rms:.5}, trough_rms={trough_rms:.5})"
                );
                assert!(
                    tail_marker_rms > trough_rms * 2.0,
                    "frames={total_frames}: near-EOF trailing marker burst truncated or replaced with silence (tail_marker_rms={tail_marker_rms:.5}, trough_rms={trough_rms:.5})"
                );
                assert!(
                    final_tail_rms > trough_rms * 1.5,
                    "frames={total_frames}: final 600-sample tail missing or padded with silence (final_tail_rms={final_tail_rms:.5}, trough_rms={trough_rms:.5})"
                );
            }

            // Confirm the exact production filter ordering in the loudnorm-enabled branch.
            let sample_filter =
                build_automix_filter_complex(Some(0), Some(1), Some(2), 5.066_667, &opts);
            assert!(
                sample_filter.contains(
                    "loudnorm=I=-14:TP=-1.0:LRA=11,aresample=48000,asetpts=N/SR/TB,lowpass=f=16500"
                ),
                "loudnorm branch must reconstruct contiguous timestamps immediately after aresample=48000: {sample_filter}"
            );
            Ok(())
        }

        #[test]
        fn automix_loudnorm_mp4_delivery_satisfies_production_stream_contract_across_all_six_remainders()
        -> Result<(), Box<dyn std::error::Error>> {
            let tmp = TempDirGuard::new("automix_pts_mp4")?;
            let bgm_wav = tmp.path().join("bgm.wav");
            write_diagnostic_bgm_wav(&bgm_wav, 620)?;

            // <3s (121f), 3s transition (181f), all 6 remainder classes (300..=305), and longer
            // non-divisible remainder-1 (601f).
            for &total_frames in &[121_u32, 181, 300, 301, 302, 303, 304, 305, 601] {
                let sfx_wav = tmp.path().join(format!("sfx_{total_frames}.wav"));
                let ann_wav = tmp.path().join(format!("ann_{total_frames}.wav"));
                let out_mp4 = tmp.path().join(format!("out_{total_frames}.mp4"));
                write_diagnostic_sfx_wav(&sfx_wav, total_frames)?;
                write_diagnostic_announcer_wav(&ann_wav, total_frames)?;

                let mut opts = ExportOptions::new(AspectRatio::Vertical9x16, out_mp4);
                opts.bgm_path = Some(bgm_wav.clone());
                opts.loudnorm = true;

                render_and_verify_mp4_contract(total_frames, &sfx_wav, Some(&ann_wav), &opts)?;
            }
            Ok(())
        }

        #[test]
        fn automix_loudnorm_with_short_tail_fade_preserves_contiguous_pts_and_samples()
        -> Result<(), Box<dyn std::error::Error>> {
            let tmp = TempDirGuard::new("automix_pts_fade")?;
            let bgm_wav = tmp.path().join("bgm.wav");
            write_diagnostic_bgm_wav(&bgm_wav, 320)?;

            for &total_frames in &[301_u32, 304] {
                let sfx_wav = tmp.path().join(format!("sfx_fade_{total_frames}.wav"));
                let ann_wav = tmp.path().join(format!("ann_fade_{total_frames}.wav"));
                let out_mp4 = tmp.path().join(format!("out_fade_{total_frames}.mp4"));
                write_diagnostic_sfx_wav(&sfx_wav, total_frames)?;
                write_diagnostic_announcer_wav(&ann_wav, total_frames)?;

                let mut opts = ExportOptions::new(AspectRatio::Vertical9x16, out_mp4);
                opts.bgm_path = Some(bgm_wav.clone());
                opts.loudnorm = true;
                opts.post_ko_secs = Some(2.0); // triggers 0.15 s short tail fade

                let pcm = run_filtergraph_and_check(
                    total_frames,
                    &sfx_wav,
                    Some(&ann_wav),
                    Some(&bgm_wav),
                    &opts,
                )?;
                let total_samples = total_frames * SAMPLES_PER_FRAME;
                let pre_fade_rms =
                    rms_stereo_window(&pcm, total_samples - 12_000, total_samples - 9_600)?;
                let end_fade_rms = rms_stereo_window(&pcm, total_samples - 480, total_samples)?;
                assert!(
                    end_fade_rms < pre_fade_rms * 0.25,
                    "frames={total_frames}: expected smooth tail fade attenuation (pre={pre_fade_rms:.5}, end={end_fade_rms:.5})"
                );

                render_and_verify_mp4_contract(total_frames, &sfx_wav, Some(&ann_wav), &opts)?;
            }
            Ok(())
        }

        #[test]
        fn unaffected_audio_paths_remain_contiguous_without_loudnorm_timestamp_override()
        -> Result<(), Box<dyn std::error::Error>> {
            let tmp = TempDirGuard::new("automix_unaffected")?;
            let bgm_wav = tmp.path().join("bgm.wav");
            let sfx_wav = tmp.path().join("sfx_304.wav");
            let ann_wav = tmp.path().join("ann_304.wav");
            write_diagnostic_bgm_wav(&bgm_wav, 320)?;
            write_diagnostic_sfx_wav(&sfx_wav, 304)?;
            write_diagnostic_announcer_wav(&ann_wav, 304)?;

            // 1) loudnorm disabled (Case B): must NOT insert asetpts=N/SR/TB and must stay clean.
            let mut opts_no_ln = ExportOptions::new(
                AspectRatio::Vertical9x16,
                tmp.path().join("no_loudnorm_304.mp4"),
            );
            opts_no_ln.bgm_path = Some(bgm_wav.clone());
            opts_no_ln.loudnorm = false;
            let no_ln_filter =
                build_automix_filter_complex(Some(1), Some(2), Some(3), 304.0 / 60.0, &opts_no_ln);
            assert!(!no_ln_filter.contains("loudnorm"));
            assert!(!no_ln_filter.contains("asetpts=N/SR/TB"));
            let _ = run_filtergraph_and_check(
                304,
                &sfx_wav,
                Some(&ann_wav),
                Some(&bgm_wav),
                &opts_no_ln,
            )?;
            render_and_verify_mp4_contract(304, &sfx_wav, Some(&ann_wav), &opts_no_ln)?;

            // 2) Direct AAC Case A (no BGM, no announcer): must not use filter_complex and must pass.
            let opts_case_a =
                ExportOptions::new(AspectRatio::Vertical9x16, tmp.path().join("case_a_304.mp4"));
            let cmd_a =
                build_ffmpeg_command(TEST_W, TEST_H, 60, 304, Some(&sfx_wav), None, &opts_case_a);
            assert!(
                !cmd_a
                    .get_args()
                    .any(|a| a.to_string_lossy() == "-filter_complex"),
                "Case A direct AAC path must remain unaffected"
            );
            render_and_verify_mp4_contract(304, &sfx_wav, None, &opts_case_a)?;

            Ok(())
        }
    }
}
