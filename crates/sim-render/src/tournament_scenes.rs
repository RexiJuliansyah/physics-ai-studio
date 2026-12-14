//! 16:9 (`1920x1080 @ 60 FPS`) Tournament scenes (`BracketScene`, `SpotlightScene`, `ChampionScene`).
//!
//! Strictly adheres to the non-neon *Ancient Stone Colosseum* palette in `DESIGN.md` and shares
//! the concat-safe offscreen WGPU + FFmpeg pipeline from [`crate::export`].

#![allow(clippy::cast_precision_loss)]

use std::collections::{BTreeMap, BTreeSet};
use std::f32::consts::{FRAC_PI_4, TAU};
use std::path::Path;
use std::sync::OnceLock;

use sim_core::{
    GrandFinalFormat, MatchRecord, TournamentBracket, TournamentRound, WeaponArchetype,
    WeaponConfig, starter_weapon_catalog,
};

use crate::announcer::{AnnouncerTrack, INTRO_START_SAMPLES};
use crate::audio::SAMPLES_PER_TICK;
use crate::camera::Camera2D;
use crate::error::RenderError;
use crate::export::{SceneAudioOptions, SceneExportSummary, export_custom_scene_to_mp4};
use crate::gpu::OffscreenRenderer;
use crate::mesh::MeshBuilder;
use crate::palette::{
    ARENA_BRONZE_GUARD, ARENA_IMPACT_DUST, ARENA_IMPACT_SPARK, ARENA_INK_OUTLINE, ARENA_STONE_BASE,
    ARENA_STONE_LIGHT, ARENA_STONE_SHADOW, BORDER_STRONG, BORDER_SUBTLE, ERROR, LinearColor,
    NEUTRAL, ON_PRIMARY, ON_SURFACE, ON_SURFACE_MUTED, PRIMARY, PRIMARY_HOVER, SECONDARY, SUCCESS,
    SURFACE, SURFACE_ELEVATED, SURFACE_PANEL, TERTIARY, parse_hex_or, with_alpha,
};

/// Fixed frame count for the opening full-bracket intro (`4.0 s` at `60 FPS`).
pub const BRACKET_INTRO_FRAMES: u64 = 240;
/// Fixed frame count for each post-match bracket transition (`3.8 s` at `60 FPS`).
pub const BRACKET_TRANSITION_FRAMES: u64 = 228;
/// Base frame count for `SpotlightScene` when no voice-bank clips extend it (`3.0 s` at `60 FPS`).
pub const SPOTLIGHT_BASE_FRAMES: u64 = 180;
/// Extra visual tail padding after voice-bank clips finish in `SpotlightScene` (`0.40 s`).
pub const SPOTLIGHT_TAIL_PAD_FRAMES: u64 = 24;
/// Fixed frame count for the Champion podium finale (`5.0 s` at `60 FPS`).
pub const CHAMPION_PODIUM_FRAMES: u64 = 300;

/// Default BGM offset for `BracketScene` Intro (`0.0 s`, atmospheric opening).
pub const TOURNAMENT_INTRO_BGM_START_SECS: f32 = 0.0;
/// Default BGM offset for `SpotlightScene` (`22.0 s`, build-up leading into `27.5 s` battle drop).
pub const TOURNAMENT_SPOTLIGHT_BGM_START_SECS: f32 = 22.0;
/// Default BGM offset for tournament match segments (`27.5 s`, battle tempo).
pub const TOURNAMENT_MATCH_BGM_START_SECS: f32 = 27.5;
/// Default BGM offset for `BracketScene` Transition (`0.0 s`, atmospheric cooldown).
pub const TOURNAMENT_TRANSITION_BGM_START_SECS: f32 = 0.0;
/// Default BGM offset for `ChampionScene` (`0.0 s`, atmospheric finale).
pub const TOURNAMENT_CHAMPION_BGM_START_SECS: f32 = 0.0;

/// Rendering mode for [`BracketSceneSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BracketSceneMode {
    /// Opening 8-weapon bracket showcase highlighting QF 1 as `UP NEXT`.
    Intro,
    /// Post-match transition animating the result of `bracket.matches[completed_match_index]`.
    Transition {
        /// Zero-based index into [`TournamentBracket::matches`] of the match that just concluded.
        completed_match_index: usize,
    },
}

/// Parameters required to render a `BracketScene` (Intro or post-match Transition).
#[derive(Debug, Clone, Copy)]
pub struct BracketSceneSpec<'a> {
    /// Resolved deterministic tournament bracket.
    pub bracket: &'a TournamentBracket,
    /// Intro or Transition mode.
    pub mode: BracketSceneMode,
}

/// Parameters required to render a pre-match VS `SpotlightScene`.
#[derive(Debug, Clone, Copy)]
pub struct SpotlightSceneSpec<'a> {
    /// Tournament title displayed in the header strip.
    pub title: &'a str,
    /// Match being introduced.
    pub record: &'a MatchRecord,
    /// Whether Ultimate Skills are enabled in this tournament.
    pub ultimates: bool,
    /// Grand Final format (`bo3` or `bo1`).
    pub grand_final_format: GrandFinalFormat,
    /// Grand Final BO3 score *before* this game starts (`Some((l, r))` in BO3 GF, `None` otherwise).
    pub prior_series_score: Option<(u8, u8)>,
}

/// Parameters required to render the closing `ChampionScene` podium.
#[derive(Debug, Clone, Copy)]
pub struct ChampionSceneSpec<'a> {
    /// Resolved deterministic tournament bracket containing champion & aggregate stats.
    pub bracket: &'a TournamentBracket,
}

/// Resolves the exact 60 FPS frame count for `SpotlightScene`.
///
/// Returns [`SPOTLIGHT_BASE_FRAMES`] (`180` = `3.0 s`) when `voice_bank_dir` is `None`, and
/// automatically extends the scene duration when `voice_bank_dir` is present so the full
/// `[round] + [left] + versus + [right]` announcer sequence completes cleanly with a `0.40 s` tail.
#[must_use]
pub fn resolve_spotlight_frames(
    voice_bank_dir: Option<&Path>,
    round: TournamentRound,
    left_id: &str,
    right_id: &str,
) -> u64 {
    let Some(dir) = voice_bank_dir else {
        return SPOTLIGHT_BASE_FRAMES;
    };
    let seq_samples =
        AnnouncerTrack::measure_spotlight_samples(dir, round.voice_clip_id(), left_id, right_id);
    if seq_samples == 0 {
        return SPOTLIGHT_BASE_FRAMES;
    }
    let total_samples = INTRO_START_SAMPLES.saturating_add(seq_samples);
    let speech_frames = u64::try_from(total_samples.div_ceil(SAMPLES_PER_TICK)).unwrap_or(0);
    speech_frames
        .saturating_add(SPOTLIGHT_TAIL_PAD_FRAMES)
        .max(SPOTLIGHT_BASE_FRAMES)
}

/// Exports a 16:9 `BracketScene` (Intro `4.0 s` or Transition `3.8 s`) to a concat-safe MP4.
///
/// # Errors
/// Returns [`RenderError`] if GPU rendering, audio encoding, or FFmpeg fails.
pub fn export_bracket_scene_to_mp4(
    renderer: &mut OffscreenRenderer,
    spec: &BracketSceneSpec<'_>,
    audio: &SceneAudioOptions,
    out_path: &Path,
) -> Result<SceneExportSummary, RenderError> {
    let total_frames = match spec.mode {
        BracketSceneMode::Intro => BRACKET_INTRO_FRAMES,
        BracketSceneMode::Transition { .. } => BRACKET_TRANSITION_FRAMES,
    };
    export_bracket_scene_to_mp4_with_frames(renderer, spec, total_frames, audio, out_path)
}

fn ensure_widescreen_16x9(renderer: &OffscreenRenderer) -> Result<(), RenderError> {
    if renderer.config().aspect != crate::AspectRatio::Widescreen16x9 {
        return Err(RenderError::InvalidConfig {
            field: "aspect",
            reason: format!(
                "tournament scenes require 16:9 widescreen renderer, got {:?}",
                renderer.config().aspect
            ),
        });
    }
    Ok(())
}

/// Same as [`export_bracket_scene_to_mp4`] with an explicit frame count override (for fast tests).
///
/// # Errors
/// Returns [`RenderError`] if `total_frames == 0`, aspect is not `16:9`, GPU rendering, audio
/// encoding, or FFmpeg fails.
pub fn export_bracket_scene_to_mp4_with_frames(
    renderer: &mut OffscreenRenderer,
    spec: &BracketSceneSpec<'_>,
    total_frames: u64,
    audio: &SceneAudioOptions,
    out_path: &Path,
) -> Result<SceneExportSummary, RenderError> {
    ensure_widescreen_16x9(renderer)?;
    export_custom_scene_to_mp4(
        renderer,
        total_frames,
        out_path,
        None,
        audio,
        |mesh, cam, frame_idx, total| {
            build_bracket_scene_mesh(mesh, cam, spec, frame_idx, total);
        },
    )
}

/// Exports a 16:9 `SpotlightScene` (minimum `3.0 s`, auto-extended to fit `--voice-bank`) to MP4.
///
/// # Errors
/// Returns [`RenderError`] if GPU rendering, audio encoding, or FFmpeg fails.
pub fn export_spotlight_scene_to_mp4(
    renderer: &mut OffscreenRenderer,
    spec: &SpotlightSceneSpec<'_>,
    voice_bank_dir: Option<&Path>,
    audio: &SceneAudioOptions,
    out_path: &Path,
) -> Result<SceneExportSummary, RenderError> {
    let total_frames = resolve_spotlight_frames(
        voice_bank_dir,
        spec.record.round,
        &spec.record.left_id,
        &spec.record.right_id,
    );
    export_spotlight_scene_to_mp4_with_frames(
        renderer,
        spec,
        total_frames,
        voice_bank_dir,
        audio,
        out_path,
    )
}

/// Same as [`export_spotlight_scene_to_mp4`] with an explicit frame count override (for fast tests).
///
/// # Errors
/// Returns [`RenderError`] if `total_frames == 0`, GPU rendering, audio encoding, or FFmpeg fails.
pub fn export_spotlight_scene_to_mp4_with_frames(
    renderer: &mut OffscreenRenderer,
    spec: &SpotlightSceneSpec<'_>,
    total_frames: u64,
    voice_bank_dir: Option<&Path>,
    audio: &SceneAudioOptions,
    out_path: &Path,
) -> Result<SceneExportSummary, RenderError> {
    ensure_widescreen_16x9(renderer)?;
    let announcer_track = voice_bank_dir.map(|dir| {
        AnnouncerTrack::assemble_spotlight(
            dir,
            total_frames,
            spec.record.round.voice_clip_id(),
            &spec.record.left_id,
            &spec.record.right_id,
        )
    });
    export_custom_scene_to_mp4(
        renderer,
        total_frames,
        out_path,
        announcer_track.as_ref(),
        audio,
        |mesh, cam, frame_idx, total| {
            build_spotlight_scene_mesh(mesh, cam, spec, frame_idx, total);
        },
    )
}

/// Exports a 16:9 `ChampionScene` (`5.0 s`) to a concat-safe MP4 with optional champion voice-bank.
///
/// # Errors
/// Returns [`RenderError`] if GPU rendering, audio encoding, or FFmpeg fails.
pub fn export_champion_scene_to_mp4(
    renderer: &mut OffscreenRenderer,
    spec: &ChampionSceneSpec<'_>,
    voice_bank_dir: Option<&Path>,
    audio: &SceneAudioOptions,
    out_path: &Path,
) -> Result<SceneExportSummary, RenderError> {
    export_champion_scene_to_mp4_with_frames(
        renderer,
        spec,
        CHAMPION_PODIUM_FRAMES,
        voice_bank_dir,
        audio,
        out_path,
    )
}

/// Same as [`export_champion_scene_to_mp4`] with an explicit frame count override (for fast tests).
///
/// # Errors
/// Returns [`RenderError`] if `total_frames == 0`, GPU rendering, audio encoding, or FFmpeg fails.
pub fn export_champion_scene_to_mp4_with_frames(
    renderer: &mut OffscreenRenderer,
    spec: &ChampionSceneSpec<'_>,
    total_frames: u64,
    voice_bank_dir: Option<&Path>,
    audio: &SceneAudioOptions,
    out_path: &Path,
) -> Result<SceneExportSummary, RenderError> {
    ensure_widescreen_16x9(renderer)?;
    let announcer_track = voice_bank_dir
        .map(|dir| AnnouncerTrack::assemble_champion(dir, total_frames, &spec.bracket.champion_id));
    export_custom_scene_to_mp4(
        renderer,
        total_frames,
        out_path,
        announcer_track.as_ref(),
        audio,
        |mesh, cam, frame_idx, total| {
            build_champion_scene_mesh(mesh, cam, spec, frame_idx, total);
        },
    )
}

// ============================================================================
// Shared Weapon Metadata Lookup & Animation Easing
// ============================================================================

fn weapon_catalog_map() -> &'static BTreeMap<String, WeaponConfig> {
    static CATALOG: OnceLock<BTreeMap<String, WeaponConfig>> = OnceLock::new();
    CATALOG.get_or_init(|| {
        starter_weapon_catalog()
            .into_iter()
            .map(|w| (w.id.clone(), w))
            .collect()
    })
}

fn weapon_display_name<'a>(catalog: &'a BTreeMap<String, WeaponConfig>, id: &'a str) -> &'a str {
    catalog.get(id).map_or(id, |w| w.display_name.as_str())
}

fn weapon_accent(catalog: &BTreeMap<String, WeaponConfig>, id: &str) -> LinearColor {
    catalog
        .get(id)
        .map_or(PRIMARY, |w| parse_hex_or(&w.color_hex, PRIMARY))
}

fn weapon_archetype(catalog: &BTreeMap<String, WeaponConfig>, id: &str) -> WeaponArchetype {
    catalog
        .get(id)
        .map_or(WeaponArchetype::ChargeParry, |w| w.archetype)
}

fn archetype_label(archetype: WeaponArchetype) -> &'static str {
    match archetype {
        WeaponArchetype::RapidSlash => "MELEE | RAPID SLASH",
        WeaponArchetype::HeavyCrush => "MELEE | HEAVY CRUSH",
        WeaponArchetype::ChargeParry => "MELEE | CHARGE PARRY",
        WeaponArchetype::BattleAxe => "MELEE | BATTLE AXE",
        WeaponArchetype::Spear => "MELEE | LONG SPEAR",
        WeaponArchetype::Shield => "MELEE | IRON SHIELD",
        WeaponArchetype::Bow => "RANGED | TITAN BOW",
        WeaponArchetype::Wand => "RANGED | ARCANE WAND",
    }
}

fn ease_out_cubic(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    let inv = 1.0 - x;
    1.0 - inv * inv * inv
}

fn frame_progress(frame_idx: u64, total_frames: u64) -> f32 {
    let denom = total_frames.saturating_sub(1).max(1) as f32;
    (frame_idx as f32 / denom).clamp(0.0, 1.0)
}

fn draw_backdrop_grid(mesh: &mut MeshBuilder, cam: Camera2D) {
    let w = cam.width_px;
    let h = cam.height_px;
    mesh.push_screen_rect(cam, 0.0, 0.0, w, h, SURFACE);
    // Subtle architectural Colosseum framing border & top/bottom accent bars (strictly non-neon).
    mesh.push_screen_rect(cam, 20.0, 20.0, w - 40.0, 2.0, BORDER_SUBTLE);
    mesh.push_screen_rect(cam, 20.0, h - 22.0, w - 40.0, 2.0, BORDER_SUBTLE);
    mesh.push_screen_rect(cam, 20.0, 20.0, 2.0, h - 40.0, BORDER_SUBTLE);
    mesh.push_screen_rect(cam, w - 22.0, 20.0, 2.0, h - 40.0, BORDER_SUBTLE);
}

#[allow(clippy::too_many_arguments)]
fn draw_framed_box(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    border_w: f32,
    border: LinearColor,
    fill: LinearColor,
) {
    mesh.push_screen_rect(
        cam,
        x - border_w,
        y - border_w,
        w + border_w * 2.0,
        h + border_w * 2.0,
        border,
    );
    mesh.push_screen_rect(cam, x, y, w, h, fill);
}

/// Draws a connected polyline up to fractional length `progress` (`0.0..=1.0`) for flowing gold lines.
fn draw_flowing_polyline(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    points: &[[f32; 2]],
    thickness: f32,
    color: LinearColor,
    progress: f32,
) {
    let p = progress.clamp(0.0, 1.0);
    if points.len() < 2 || p <= 0.001 {
        return;
    }
    let mut seg_lens: Vec<f32> = Vec::with_capacity(points.len().saturating_sub(1));
    let mut total_len = 0.0_f32;
    for pair in points.windows(2) {
        if let [a, b] = pair {
            let len = (b[0] - a[0]).hypot(b[1] - a[1]);
            seg_lens.push(len);
            total_len += len;
        }
    }
    if total_len <= 1e-4 {
        return;
    }
    let mut remaining = total_len * p;
    for (pair, &seg_len) in points.windows(2).zip(&seg_lens) {
        if remaining <= 0.0 {
            break;
        }
        if let [a, b] = pair {
            if remaining >= seg_len {
                mesh.push_screen_segment(cam, *a, *b, thickness, color);
                remaining -= seg_len;
            } else if seg_len > 1e-4 {
                let frac = remaining / seg_len;
                let end = [a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac];
                mesh.push_screen_segment(cam, *a, end, thickness, color);
                // Bright tip spark at the leading edge of the flowing gold line.
                mesh.push_screen_circle(cam, end, thickness * 1.3, 12, ARENA_IMPACT_SPARK);
                remaining = 0.0;
            }
        }
    }
}

// ============================================================================
// Scene 1: BracketScene (Intro 4.0s & Post-Match Transition 3.8s)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotStatus {
    Pending,
    UpNext,
    Winner,
    Eliminated,
    ActiveFinalist,
}

#[derive(Debug, Clone, Copy)]
struct SlotCardRect {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    mirror_right: bool,
}

impl SlotCardRect {
    fn mid_y(self) -> f32 {
        self.y + self.h * 0.5
    }

    fn inner_anchor(self) -> [f32; 2] {
        if self.mirror_right {
            [self.x, self.mid_y()]
        } else {
            [self.x + self.w, self.mid_y()]
        }
    }

    fn outer_anchor(self) -> [f32; 2] {
        if self.mirror_right {
            [self.x + self.w, self.mid_y()]
        } else {
            [self.x, self.mid_y()]
        }
    }
}

struct BracketLayout {
    qf: [SlotCardRect; 8],
    sf: [SlotCardRect; 4],
    gf_box: [f32; 4],
    gf_slots: [SlotCardRect; 2],
    champ_box: [f32; 4],
}

#[allow(clippy::too_many_lines)]
fn compute_bracket_layout() -> BracketLayout {
    let qf_w = 312.0_f32;
    let qf_h = 68.0_f32;
    let sf_w = 286.0_f32;
    let sf_h = 72.0_f32;

    let qf_left_x = 46.0_f32;
    let sf_left_x = 428.0_f32;
    let gf_x = 786.0_f32;
    let gf_w = 348.0_f32;
    let sf_right_x = 1206.0_f32;
    let qf_right_x = 1562.0_f32;

    // 4 vertical pairs symmetrically arranged between y=190 and y=930.
    let qf_ys = [
        204.0_f32, 294.0_f32, // QF1 (top-left)
        588.0_f32, 678.0_f32, // QF2 (bottom-left)
        204.0_f32, 294.0_f32, // QF3 (top-right)
        588.0_f32, 678.0_f32, // QF4 (bottom-right)
    ];

    let qf = [
        SlotCardRect {
            x: qf_left_x,
            y: qf_ys[0],
            w: qf_w,
            h: qf_h,
            mirror_right: false,
        },
        SlotCardRect {
            x: qf_left_x,
            y: qf_ys[1],
            w: qf_w,
            h: qf_h,
            mirror_right: false,
        },
        SlotCardRect {
            x: qf_left_x,
            y: qf_ys[2],
            w: qf_w,
            h: qf_h,
            mirror_right: false,
        },
        SlotCardRect {
            x: qf_left_x,
            y: qf_ys[3],
            w: qf_w,
            h: qf_h,
            mirror_right: false,
        },
        SlotCardRect {
            x: qf_right_x,
            y: qf_ys[4],
            w: qf_w,
            h: qf_h,
            mirror_right: true,
        },
        SlotCardRect {
            x: qf_right_x,
            y: qf_ys[5],
            w: qf_w,
            h: qf_h,
            mirror_right: true,
        },
        SlotCardRect {
            x: qf_right_x,
            y: qf_ys[6],
            w: qf_w,
            h: qf_h,
            mirror_right: true,
        },
        SlotCardRect {
            x: qf_right_x,
            y: qf_ys[7],
            w: qf_w,
            h: qf_h,
            mirror_right: true,
        },
    ];

    let sf = [
        SlotCardRect {
            x: sf_left_x,
            y: 356.0,
            w: sf_w,
            h: sf_h,
            mirror_right: false,
        },
        SlotCardRect {
            x: sf_left_x,
            y: 526.0,
            w: sf_w,
            h: sf_h,
            mirror_right: false,
        },
        SlotCardRect {
            x: sf_right_x,
            y: 356.0,
            w: sf_w,
            h: sf_h,
            mirror_right: true,
        },
        SlotCardRect {
            x: sf_right_x,
            y: 526.0,
            w: sf_w,
            h: sf_h,
            mirror_right: true,
        },
    ];

    let gf_box = [gf_x, 326.0, gf_w, 304.0];
    let gf_slots = [
        SlotCardRect {
            x: gf_x + 18.0,
            y: 388.0,
            w: gf_w - 36.0,
            h: 68.0,
            mirror_right: false,
        },
        SlotCardRect {
            x: gf_x + 18.0,
            y: 540.0,
            w: gf_w - 36.0,
            h: 68.0,
            mirror_right: true,
        },
    ];
    let champ_box = [gf_x + 14.0, 674.0, gf_w - 28.0, 128.0];

    BracketLayout {
        qf,
        sf,
        gf_box,
        gf_slots,
        champ_box,
    }
}

/// Builds the full 16:9 triangle mesh for `BracketScene` (Intro or post-match Transition).
#[allow(clippy::too_many_lines)]
pub fn build_bracket_scene_mesh(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    spec: &BracketSceneSpec<'_>,
    frame_idx: u64,
    total_frames: u64,
) {
    let catalog = weapon_catalog_map();
    let layout = compute_bracket_layout();
    let bracket = spec.bracket;
    let progress = frame_progress(frame_idx, total_frames);
    let pulse = 0.5 + 0.5 * ((frame_idx as f32) * 0.14).sin();

    draw_backdrop_grid(mesh, cam);

    // Determine visible match progress depending on Intro vs Transition.
    let (completed_count, active_transition_idx) = match spec.mode {
        BracketSceneMode::Intro => (0_usize, None),
        BracketSceneMode::Transition {
            completed_match_index,
        } => {
            let clamped = completed_match_index.min(bracket.matches.len().saturating_sub(1));
            (clamped + 1, Some(clamped))
        }
    };

    // Transition animation phases:
    // 0.00..0.16: mark winner/eliminated
    // 0.16..0.58: flowing golden connector line to next slot / BO3 score update
    // 0.58..1.00: next slot populated + UP NEXT shifts to upcoming match
    let flow_progress = match spec.mode {
        BracketSceneMode::Intro => 0.0,
        BracketSceneMode::Transition { .. } => {
            ease_out_cubic(((progress - 0.16) / 0.42).clamp(0.0, 1.0))
        }
    };
    let reveal_next_slot = match spec.mode {
        BracketSceneMode::Intro => false,
        BracketSceneMode::Transition { .. } => progress >= 0.56,
    };

    // Header strip.
    let title_upper = bracket.title.to_ascii_uppercase();
    let title_px = MeshBuilder::fit_screen_text_size(&title_upper, 1360.0, 6.2);
    mesh.push_screen_text_centered(
        cam,
        &title_upper,
        cam.width_px * 0.5,
        40.0,
        title_px,
        PRIMARY_HOVER,
        Some(ARENA_INK_OUTLINE),
    );

    let subtitle = match active_transition_idx.and_then(|idx| bracket.matches.get(idx)) {
        None => format!(
            "TOURNAMENT BRACKET  |  8 WEAPONS  |  GRAND FINAL {}",
            bracket.grand_final_format.as_str().to_ascii_uppercase()
        ),
        Some(done) => {
            let winner_name = weapon_display_name(catalog, &done.winner_id).to_ascii_uppercase();
            if let Some((lw, rw)) = done.series_score {
                format!(
                    "{} COMPLETE  |  {} WINS  |  SERIES {lw} - {rw}",
                    done.match_label, winner_name
                )
            } else {
                format!("{} COMPLETE  |  {} ADVANCES", done.match_label, winner_name)
            }
        }
    };
    let sub_px = MeshBuilder::fit_screen_text_size(&subtitle, 1600.0, 2.8);
    mesh.push_screen_text_centered(
        cam,
        &subtitle,
        cam.width_px * 0.5,
        104.0,
        sub_px,
        ON_SURFACE_MUTED,
        None,
    );
    mesh.push_screen_rect(cam, 140.0, 138.0, cam.width_px - 280.0, 2.0, BORDER_STRONG);

    // Column labels.
    for (label, cx) in [
        ("QUARTERFINALS", 202.0_f32),
        ("SEMIFINALS", 571.0_f32),
        ("GRAND FINAL", 960.0_f32),
        ("SEMIFINALS", 1349.0_f32),
        ("QUARTERFINALS", 1718.0_f32),
    ] {
        mesh.push_screen_text_centered(cam, label, cx, 158.0, 2.2, SECONDARY, None);
    }

    // Derive eliminated weapon set and populated SF / GF / Champion slots from completed matches.
    let mut eliminated: BTreeSet<&str> = BTreeSet::new();
    let mut qf_winners: [Option<&str>; 4] = [None; 4];
    let mut sf_winners: [Option<&str>; 2] = [None; 2];
    let mut current_gf_score: Option<(u8, u8)> = None;
    let mut champion_revealed: Option<&str> = None;

    for (idx, m) in bracket.matches.iter().take(completed_count).enumerate() {
        let is_just_finished = active_transition_idx == Some(idx);
        let apply_advancement = !is_just_finished || reveal_next_slot;

        match m.round {
            TournamentRound::Quarterfinal => {
                eliminated.insert(m.loser_id());
                if apply_advancement && let Some(slot) = qf_winners.get_mut(idx) {
                    *slot = Some(m.winner_id.as_str());
                }
            }
            TournamentRound::Semifinal => {
                eliminated.insert(m.loser_id());
                let sf_slot = idx.saturating_sub(4);
                if apply_advancement && let Some(slot) = sf_winners.get_mut(sf_slot) {
                    *slot = Some(m.winner_id.as_str());
                }
            }
            TournamentRound::GrandFinal => {
                if let Some((lw, rw)) = m.series_score {
                    if !is_just_finished || progress >= 0.45 {
                        current_gf_score = Some((lw, rw));
                    } else if idx > 0
                        && let Some(prev) = bracket.matches.get(idx - 1)
                        && prev.round == TournamentRound::GrandFinal
                    {
                        current_gf_score = prev.series_score;
                    } else {
                        current_gf_score = Some((0, 0));
                    }
                    let wins_needed = bracket.grand_final_format.wins_required();
                    if lw >= wins_needed || rw >= wins_needed {
                        if !is_just_finished || progress >= 0.45 {
                            eliminated.insert(m.loser_id());
                        }
                        if apply_advancement {
                            champion_revealed = Some(bracket.champion_id.as_str());
                        }
                    }
                } else {
                    eliminated.insert(m.loser_id());
                    if apply_advancement {
                        champion_revealed = Some(bracket.champion_id.as_str());
                    }
                }
            }
        }
    }

    // Determine which match is UP NEXT (highlighted after transition reveal or during Intro).
    let up_next_idx: Option<usize> = match spec.mode {
        BracketSceneMode::Intro => Some(0),
        BracketSceneMode::Transition { .. } => active_transition_idx
            .filter(|_| reveal_next_slot)
            .and_then(|idx| idx.checked_add(1))
            .filter(|&next| next < bracket.matches.len()),
    };

    // Draw base neutral connectors first, then active/completed golden connectors on top.
    draw_bracket_connectors(
        mesh,
        cam,
        &layout,
        bracket,
        completed_count,
        active_transition_idx,
        flow_progress,
    );

    // Draw QF 1..4 slots (8 entrants) with gentle intro stagger.
    for (slot_idx, rect) in layout.qf.iter().enumerate() {
        let qf_match_idx = slot_idx / 2;
        let reveal_alpha = match spec.mode {
            BracketSceneMode::Intro => {
                let start = (slot_idx as f32) * 0.03;
                ease_out_cubic(((progress - start) / 0.16).clamp(0.0, 1.0))
            }
            BracketSceneMode::Transition { .. } => 1.0,
        };
        let weapon_id = bracket.entrants.get(slot_idx).map(String::as_str);
        let status = match (weapon_id, bracket.matches.get(qf_match_idx)) {
            (Some(id), Some(m)) if qf_match_idx < completed_count => {
                if m.winner_id == id {
                    SlotStatus::Winner
                } else {
                    SlotStatus::Eliminated
                }
            }
            (Some(_), _) if up_next_idx == Some(qf_match_idx) => SlotStatus::UpNext,
            _ => SlotStatus::Pending,
        };
        draw_bracket_slot_card(
            mesh,
            cam,
            *rect,
            weapon_id,
            catalog,
            status,
            pulse,
            reveal_alpha,
        );
    }

    // Draw SF 1..2 slots (4 slots).
    for (sf_slot_idx, rect) in layout.sf.iter().enumerate() {
        let sf_match_idx = 4 + (sf_slot_idx / 2);
        let weapon_id = qf_winners.get(sf_slot_idx).copied().flatten();
        let status = match (weapon_id, bracket.matches.get(sf_match_idx)) {
            (Some(id), Some(m)) if sf_match_idx < completed_count => {
                if m.winner_id == id {
                    SlotStatus::Winner
                } else {
                    SlotStatus::Eliminated
                }
            }
            (Some(_), _) if up_next_idx == Some(sf_match_idx) => SlotStatus::UpNext,
            _ => SlotStatus::Pending,
        };
        draw_bracket_slot_card(mesh, cam, *rect, weapon_id, catalog, status, pulse, 1.0);
    }

    // Draw center Grand Final card & BO3 scoreboard.
    draw_grand_final_center_panel(
        mesh,
        cam,
        &layout,
        bracket,
        catalog,
        sf_winners,
        current_gf_score,
        &eliminated,
        up_next_idx,
        champion_revealed,
        pulse,
    );

    // Bottom status bar (UP NEXT callout or CHAMPION CROWNED).
    draw_bracket_footer(
        mesh,
        cam,
        bracket,
        catalog,
        up_next_idx,
        champion_revealed,
        pulse,
    );
}

fn qf_to_sf_polyline(
    layout: &BracketLayout,
    qf_match_idx: usize,
    winner_is_bottom: bool,
) -> [[f32; 2]; 4] {
    let slot_idx = qf_match_idx * 2 + usize::from(winner_is_bottom);
    let src = layout
        .qf
        .get(slot_idx)
        .copied()
        .unwrap_or(layout.qf[0])
        .inner_anchor();
    let dst = layout
        .sf
        .get(qf_match_idx)
        .copied()
        .unwrap_or(layout.sf[0])
        .outer_anchor();
    let mid_x = f32::midpoint(src[0], dst[0]);
    [src, [mid_x, src[1]], [mid_x, dst[1]], dst]
}

fn sf_to_gf_polyline(
    layout: &BracketLayout,
    sf_match_idx: usize,
    winner_is_bottom: bool,
) -> [[f32; 2]; 4] {
    let slot_idx = sf_match_idx * 2 + usize::from(winner_is_bottom);
    let src = layout
        .sf
        .get(slot_idx)
        .copied()
        .unwrap_or(layout.sf[0])
        .inner_anchor();
    let dst_rect = layout
        .gf_slots
        .get(sf_match_idx)
        .copied()
        .unwrap_or(layout.gf_slots[0]);
    let dst = if sf_match_idx == 0 {
        [layout.gf_box[0], dst_rect.mid_y()]
    } else {
        [layout.gf_box[0] + layout.gf_box[2], dst_rect.mid_y()]
    };
    let mid_x = f32::midpoint(src[0], dst[0]);
    [src, [mid_x, src[1]], [mid_x, dst[1]], dst]
}

#[allow(clippy::too_many_lines)]
fn draw_bracket_connectors(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    layout: &BracketLayout,
    bracket: &TournamentBracket,
    completed_count: usize,
    active_transition_idx: Option<usize>,
    flow_progress: f32,
) {
    // 1. Base muted lines for all QF -> SF and SF -> GF routes.
    for qf_idx in 0..4_usize {
        for is_bottom in [false, true] {
            let pts = qf_to_sf_polyline(layout, qf_idx, is_bottom);
            draw_flowing_polyline(mesh, cam, &pts, 3.0, BORDER_SUBTLE, 1.0);
        }
    }
    for sf_idx in 0..2_usize {
        for is_bottom in [false, true] {
            let pts = sf_to_gf_polyline(layout, sf_idx, is_bottom);
            draw_flowing_polyline(mesh, cam, &pts, 3.0, BORDER_SUBTLE, 1.0);
        }
    }
    // GF -> Champion vertical stem.
    let champ_stem = [
        [960.0, layout.gf_box[1] + layout.gf_box[3]],
        [960.0, layout.champ_box[1]],
    ];
    draw_flowing_polyline(mesh, cam, &champ_stem, 4.0, BORDER_SUBTLE, 1.0);

    // 2. Golden lines for completed advancements & flowing animation for the active transition.
    for (idx, m) in bracket.matches.iter().take(completed_count).enumerate() {
        let is_animating = active_transition_idx == Some(idx);
        let p = if is_animating { flow_progress } else { 1.0 };
        let color = if is_animating {
            ARENA_IMPACT_SPARK
        } else {
            PRIMARY
        };
        let thickness = if is_animating { 5.5 } else { 4.0 };
        let winner_is_bottom = m.winner_id == m.right_id;

        match m.round {
            TournamentRound::Quarterfinal => {
                let pts = qf_to_sf_polyline(layout, idx, winner_is_bottom);
                draw_flowing_polyline(mesh, cam, &pts, thickness, color, p);
            }
            TournamentRound::Semifinal => {
                let sf_idx = idx.saturating_sub(4);
                let pts = sf_to_gf_polyline(layout, sf_idx, winner_is_bottom);
                draw_flowing_polyline(mesh, cam, &pts, thickness, color, p);
            }
            TournamentRound::GrandFinal => {
                let is_deciding = match m.series_score {
                    Some((lw, rw)) => {
                        let req = bracket.grand_final_format.wins_required();
                        lw >= req || rw >= req
                    }
                    None => true,
                };
                if is_deciding {
                    draw_flowing_polyline(mesh, cam, &champ_stem, thickness + 1.0, color, p);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn draw_bracket_slot_card(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    rect: SlotCardRect,
    weapon_id: Option<&str>,
    catalog: &BTreeMap<String, WeaponConfig>,
    status: SlotStatus,
    pulse: f32,
    alpha: f32,
) {
    if alpha <= 0.01 {
        return;
    }
    let is_elim = status == SlotStatus::Eliminated;
    let is_up_next = status == SlotStatus::UpNext;
    let is_winner = status == SlotStatus::Winner;

    let border_color = if is_up_next {
        with_alpha(
            if pulse > 0.5 {
                ARENA_IMPACT_SPARK
            } else {
                PRIMARY
            },
            (0.75 + 0.25 * pulse) * alpha,
        )
    } else if is_winner {
        with_alpha(PRIMARY, alpha)
    } else if is_elim {
        with_alpha(BORDER_SUBTLE, 0.55 * alpha)
    } else {
        with_alpha(BORDER_STRONG, alpha)
    };

    let fill_color = if is_elim {
        with_alpha(SURFACE_ELEVATED, 0.60 * alpha)
    } else if is_up_next {
        with_alpha(SURFACE_PANEL, alpha)
    } else {
        with_alpha(SURFACE_ELEVATED, alpha)
    };

    let border_w = if is_up_next { 3.0 } else { 2.0 };
    draw_framed_box(
        mesh,
        cam,
        rect.x,
        rect.y,
        rect.w,
        rect.h,
        border_w,
        border_color,
        fill_color,
    );

    let Some(id) = weapon_id else {
        mesh.push_screen_text_centered(
            cam,
            "TBD",
            rect.x + rect.w * 0.5,
            rect.y + (rect.h - 16.0) * 0.5,
            2.2,
            with_alpha(ON_SURFACE_MUTED, 0.5 * alpha),
            None,
        );
        return;
    };

    let accent = weapon_accent(catalog, id);
    let accent_alpha = if is_elim { 0.30 * alpha } else { alpha };
    let accent_w = 6.0_f32;
    let accent_x = if rect.mirror_right {
        rect.x + rect.w - accent_w
    } else {
        rect.x
    };
    mesh.push_screen_rect(
        cam,
        accent_x,
        rect.y,
        accent_w,
        rect.h,
        with_alpha(accent, accent_alpha),
    );

    // Weapon icon badge.
    let icon_size = (rect.h - 16.0).clamp(36.0, 52.0);
    let icon_x = if rect.mirror_right {
        rect.x + rect.w - accent_w - 10.0 - icon_size
    } else {
        rect.x + accent_w + 10.0
    };
    let icon_y = rect.y + (rect.h - icon_size) * 0.5;
    mesh.push_screen_rect(
        cam,
        icon_x,
        icon_y,
        icon_size,
        icon_size,
        with_alpha(SURFACE_PANEL, if is_elim { 0.45 * alpha } else { alpha }),
    );
    mesh.push_weapon_icon_badge(
        cam,
        icon_x,
        icon_y,
        icon_size,
        weapon_archetype(catalog, id),
        with_alpha(accent, accent_alpha),
        rect.mirror_right,
    );

    // Name & optional status pill.
    let text_left = if rect.mirror_right {
        rect.x + 12.0
    } else {
        icon_x + icon_size + 10.0
    };
    let text_right = if rect.mirror_right {
        icon_x - 10.0
    } else {
        rect.x + rect.w - 12.0
    };
    let text_w = (text_right - text_left).max(40.0);

    let name = weapon_display_name(catalog, id).to_ascii_uppercase();
    let name_px = MeshBuilder::fit_screen_text_size(&name, text_w, 2.2);
    let name_color = if is_elim {
        with_alpha(ON_SURFACE_MUTED, 0.55 * alpha)
    } else {
        with_alpha(ON_SURFACE, alpha)
    };
    let name_y = if status == SlotStatus::Pending || status == SlotStatus::ActiveFinalist {
        rect.y + (rect.h - name_px * 7.0) * 0.5
    } else {
        rect.y + 12.0
    };
    mesh.push_screen_text(cam, &name, text_left, name_y, name_px, name_color, None);

    // Status pill row (WIN / ELIMINATED / UP NEXT).
    let badge: Option<(&str, LinearColor, LinearColor)> = match status {
        SlotStatus::Winner => Some(("WIN", SUCCESS, ON_PRIMARY)),
        SlotStatus::Eliminated => Some(("ELIMINATED", ERROR, ON_SURFACE)),
        SlotStatus::UpNext => Some(("UP NEXT", PRIMARY, ON_PRIMARY)),
        SlotStatus::Pending | SlotStatus::ActiveFinalist => None,
    };
    if let Some((tag, bg, fg)) = badge {
        let tag_px = 1.5_f32;
        let tag_w = MeshBuilder::screen_text_width(tag, tag_px) + 12.0;
        let tag_h = 20.0_f32;
        let tag_y = rect.y + rect.h - tag_h - 8.0;
        mesh.push_screen_rect(cam, text_left, tag_y, tag_w, tag_h, with_alpha(bg, alpha));
        mesh.push_screen_text(
            cam,
            tag,
            text_left + 6.0,
            tag_y + (tag_h - tag_px * 7.0) * 0.5,
            tag_px,
            with_alpha(fg, alpha),
            None,
        );
    }

    // Subtle horizontal strike-through bar over eliminated fighter card.
    if is_elim {
        mesh.push_screen_rect(
            cam,
            text_left,
            name_y + name_px * 3.2,
            MeshBuilder::screen_text_width(&name, name_px).min(text_w),
            2.0,
            with_alpha(ERROR, 0.75 * alpha),
        );
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn draw_grand_final_center_panel(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    layout: &BracketLayout,
    bracket: &TournamentBracket,
    catalog: &BTreeMap<String, WeaponConfig>,
    sf_winners: [Option<&str>; 2],
    current_gf_score: Option<(u8, u8)>,
    eliminated: &BTreeSet<&str>,
    up_next_idx: Option<usize>,
    champion_revealed: Option<&str>,
    pulse: f32,
) {
    let [gx, gy, gw, gh] = layout.gf_box;
    let gf_is_up_next = up_next_idx
        .and_then(|i| bracket.matches.get(i))
        .is_some_and(|m| m.round == TournamentRound::GrandFinal);
    let gf_border = if gf_is_up_next {
        ARENA_IMPACT_SPARK
    } else {
        PRIMARY
    };
    draw_framed_box(mesh, cam, gx, gy, gw, gh, 3.0, gf_border, SURFACE_PANEL);

    let gf_heading = match bracket.grand_final_format {
        GrandFinalFormat::Bo3 => "GRAND FINAL (BO3)",
        GrandFinalFormat::Bo1 => "GRAND FINAL (BO1)",
    };
    mesh.push_screen_text_centered(
        cam,
        gf_heading,
        gx + gw * 0.5,
        gy + 18.0,
        2.4,
        PRIMARY_HOVER,
        None,
    );

    for (idx, rect) in layout.gf_slots.iter().enumerate() {
        let id = sf_winners.get(idx).copied().flatten();
        let status = match id {
            Some(fid) if champion_revealed == Some(fid) => SlotStatus::Winner,
            Some(fid) if eliminated.contains(fid) => SlotStatus::Eliminated,
            Some(_) if gf_is_up_next => SlotStatus::UpNext,
            Some(_) => SlotStatus::ActiveFinalist,
            None => SlotStatus::Pending,
        };
        draw_bracket_slot_card(mesh, cam, *rect, id, catalog, status, pulse, 1.0);
    }

    // Center BO3 scoreboard strip between the two finalist slots (clean spacing from pips).
    let score_y = 472.0_f32;
    let score_text = match (bracket.grand_final_format, current_gf_score) {
        (GrandFinalFormat::Bo3, Some((lw, rw))) => format!("{lw} - {rw}"),
        (GrandFinalFormat::Bo3, None) => String::from("0 - 0"),
        (GrandFinalFormat::Bo1, _) => String::from("VS"),
    };
    mesh.push_screen_text_centered(
        cam,
        &score_text,
        gx + gw * 0.5,
        score_y + 10.0,
        3.4,
        ARENA_IMPACT_SPARK,
        Some(ARENA_INK_OUTLINE),
    );

    if bracket.grand_final_format == GrandFinalFormat::Bo3 {
        let (lw, rw) = current_gf_score.unwrap_or((0, 0));
        // Left finalist pips (2 pips left of center) and right finalist pips (2 pips right).
        for pip in 0..2_u8 {
            let lx = gx + 36.0 + f32::from(pip) * 24.0;
            let l_col = if pip < lw {
                ARENA_IMPACT_SPARK
            } else {
                NEUTRAL
            };
            draw_framed_box(
                mesh,
                cam,
                lx,
                score_y + 15.0,
                16.0,
                16.0,
                1.5,
                PRIMARY,
                l_col,
            );

            let rx = gx + gw - 52.0 - f32::from(pip) * 24.0;
            let r_col = if pip < rw {
                ARENA_IMPACT_SPARK
            } else {
                NEUTRAL
            };
            draw_framed_box(
                mesh,
                cam,
                rx,
                score_y + 15.0,
                16.0,
                16.0,
                1.5,
                PRIMARY,
                r_col,
            );
        }
    }

    // Champion podium box directly below Grand Final.
    let [cx, cy, cw, ch] = layout.champ_box;
    let champ_border = if champion_revealed.is_some() {
        ARENA_IMPACT_SPARK
    } else {
        BORDER_STRONG
    };
    draw_framed_box(
        mesh,
        cam,
        cx,
        cy,
        cw,
        ch,
        3.0,
        champ_border,
        SURFACE_ELEVATED,
    );
    mesh.push_screen_text_centered(
        cam,
        "CHAMPION",
        cx + cw * 0.5,
        cy + 14.0,
        2.2,
        PRIMARY,
        None,
    );

    if let Some(champ_id) = champion_revealed {
        let accent = weapon_accent(catalog, champ_id);
        let icon_s = 56.0_f32;
        mesh.push_weapon_icon_badge(
            cam,
            cx + 18.0,
            cy + 48.0,
            icon_s,
            weapon_archetype(catalog, champ_id),
            accent,
            false,
        );
        let name = weapon_display_name(catalog, champ_id).to_ascii_uppercase();
        let name_px = MeshBuilder::fit_screen_text_size(&name, cw - 96.0, 2.8);
        mesh.push_screen_text(
            cam,
            &name,
            cx + 84.0,
            cy + 48.0 + (icon_s - name_px * 7.0) * 0.5,
            name_px,
            ARENA_IMPACT_DUST,
            Some(ARENA_INK_OUTLINE),
        );
    } else {
        mesh.push_screen_text_centered(
            cam,
            "CROWN AWAITS",
            cx + cw * 0.5,
            cy + 66.0,
            2.4,
            ON_SURFACE_MUTED,
            None,
        );
    }
}

fn draw_bracket_footer(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    bracket: &TournamentBracket,
    catalog: &BTreeMap<String, WeaponConfig>,
    up_next_idx: Option<usize>,
    champion_revealed: Option<&str>,
    pulse: f32,
) {
    let fx = 160.0_f32;
    let fy = 978.0_f32;
    let fw = cam.width_px - 320.0;
    let fh = 64.0_f32;
    let border = if up_next_idx.is_some() || champion_revealed.is_some() {
        with_alpha(PRIMARY, 0.70 + 0.30 * pulse)
    } else {
        BORDER_SUBTLE
    };
    draw_framed_box(mesh, cam, fx, fy, fw, fh, 2.5, border, SURFACE_ELEVATED);

    let footer_text = if let Some(next_match) = up_next_idx.and_then(|i| bracket.matches.get(i)) {
        let left_name = weapon_display_name(catalog, &next_match.left_id).to_ascii_uppercase();
        let right_name = weapon_display_name(catalog, &next_match.right_id).to_ascii_uppercase();
        format!(
            "UP NEXT: {}  -  {} VS {}",
            format_round_heading(next_match, bracket.grand_final_format),
            left_name,
            right_name
        )
    } else if let Some(champ) = champion_revealed {
        let name = weapon_display_name(catalog, champ).to_ascii_uppercase();
        format!("CHAMPION CROWNED  -  {name}!")
    } else {
        String::from("ADVANCING BRACKET...")
    };

    let px = MeshBuilder::fit_screen_text_size(&footer_text, fw - 48.0, 3.0);
    mesh.push_screen_text_centered(
        cam,
        &footer_text,
        cam.width_px * 0.5,
        fy + (fh - px * 7.0) * 0.5,
        px,
        PRIMARY_HOVER,
        None,
    );
}

fn format_round_heading(record: &MatchRecord, gf_format: GrandFinalFormat) -> String {
    match record.round {
        TournamentRound::Quarterfinal => {
            let num = record.match_label.strip_prefix("QF").unwrap_or("1");
            format!("QUARTERFINAL {num}")
        }
        TournamentRound::Semifinal => {
            let num = record.match_label.strip_prefix("SF").unwrap_or("1");
            format!("SEMIFINAL {num}")
        }
        TournamentRound::GrandFinal => match gf_format {
            GrandFinalFormat::Bo3 => {
                let num = record.match_label.strip_prefix("GF-G").unwrap_or("1");
                format!("GRAND FINAL - GAME {num}")
            }
            GrandFinalFormat::Bo1 => String::from("GRAND FINAL"),
        },
    }
}

// ============================================================================
// Scene 2: SpotlightScene (VS Card, 3.0s base / auto-extended for Voice Bank)
// ============================================================================

/// Builds the full 16:9 triangle mesh for the pre-match VS `SpotlightScene`.
#[allow(clippy::too_many_lines)]
pub fn build_spotlight_scene_mesh(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    spec: &SpotlightSceneSpec<'_>,
    frame_idx: u64,
    total_frames: u64,
) {
    let catalog = weapon_catalog_map();
    let w = cam.width_px;
    let h = cam.height_px;
    let enter_t = ease_out_cubic(((frame_idx as f32) / 24.0).clamp(0.0, 1.0));
    let vs_t = ease_out_cubic((((frame_idx as f32) - 10.0) / 18.0).clamp(0.0, 1.0));
    let pulse = 0.5 + 0.5 * ((frame_idx as f32) * 0.12).sin();
    let _ = total_frames;

    draw_backdrop_grid(mesh, cam);

    // Top tournament title + round header badge.
    let title_upper = spec.title.to_ascii_uppercase();
    mesh.push_screen_text_centered(
        cam,
        &title_upper,
        w * 0.5,
        42.0,
        2.6,
        ON_SURFACE_MUTED,
        None,
    );

    let round_heading = format_round_heading(spec.record, spec.grand_final_format);
    let heading_px = MeshBuilder::fit_screen_text_size(&round_heading, 1400.0, 6.2);
    mesh.push_screen_text_centered(
        cam,
        &round_heading,
        w * 0.5,
        82.0,
        heading_px,
        PRIMARY_HOVER,
        Some(ARENA_INK_OUTLINE),
    );

    // Optional BO3 series score pill in Grand Final.
    if spec.record.round == TournamentRound::GrandFinal
        && spec.grand_final_format == GrandFinalFormat::Bo3
    {
        let (lw, rw) = spec.prior_series_score.unwrap_or((0, 0));
        let tag = if lw == 1 && rw == 1 {
            format!("SERIES {lw} - {rw}  |  DECIDER")
        } else if lw == 1 || rw == 1 {
            format!("SERIES {lw} - {rw}  |  MATCH POINT")
        } else {
            format!("BEST OF 3  |  SERIES {lw} - {rw}")
        };
        let pill_w = MeshBuilder::screen_text_width(&tag, 2.4) + 44.0;
        let pill_x = (w - pill_w) * 0.5;
        draw_framed_box(
            mesh,
            cam,
            pill_x,
            148.0,
            pill_w,
            40.0,
            2.0,
            ARENA_IMPACT_SPARK,
            SURFACE_PANEL,
        );
        mesh.push_screen_text_centered(cam, &tag, w * 0.5, 160.0, 2.4, ARENA_IMPACT_SPARK, None);
    }

    // Two large symmetrical VS cards sliding in from outer screen edges.
    let slide_offset = (1.0 - enter_t) * 240.0;
    let card_w = 754.0_f32;
    let card_h = 700.0_f32;
    let card_y = 216.0_f32;

    draw_spotlight_fighter_card(
        mesh,
        cam,
        88.0 - slide_offset,
        card_y,
        card_w,
        card_h,
        &spec.record.left_id,
        catalog,
        spec.ultimates,
        false,
    );
    draw_spotlight_fighter_card(
        mesh,
        cam,
        w - 88.0 - card_w + slide_offset,
        card_y,
        card_w,
        card_h,
        &spec.record.right_id,
        catalog,
        spec.ultimates,
        true,
    );

    // Center Colosseum VS medallion with impact slam.
    let center = [w * 0.5, card_y + card_h * 0.48];
    let ring_r = 78.0 + (1.0 - vs_t) * 56.0;
    mesh.push_screen_ring(
        cam,
        center,
        ring_r - 6.0,
        ring_r + 4.0,
        36,
        with_alpha(
            ARENA_IMPACT_SPARK,
            (0.35 + 0.45 * vs_t) * (0.75 + 0.25 * pulse),
        ),
    );
    mesh.push_screen_circle(cam, center, 72.0, 36, ARENA_INK_OUTLINE);
    mesh.push_screen_circle(cam, center, 64.0, 36, SURFACE_PANEL);
    mesh.push_screen_ring(cam, center, 56.0, 64.0, 36, PRIMARY);
    let vs_px = (7.2 + (1.0 - vs_t) * 3.0).clamp(6.0, 10.2);
    mesh.push_screen_text_centered_layered(
        cam,
        "VS",
        center[0],
        center[1] - vs_px * 3.5,
        vs_px,
        ARENA_IMPACT_DUST,
        ARENA_INK_OUTLINE,
        PRIMARY,
    );

    // Subtle footer rule strip.
    let rule_text = if spec.ultimates {
        "COLOSSEUM DUEL  |  ULTIMATES: ON  |  FIRST TO KO"
    } else {
        "COLOSSEUM DUEL  |  ULTIMATES: OFF  |  FIRST TO KO"
    };
    mesh.push_screen_text_centered(
        cam,
        rule_text,
        w * 0.5,
        h - 74.0,
        2.4,
        ON_SURFACE_MUTED,
        None,
    );
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn draw_spotlight_fighter_card(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    weapon_id: &str,
    catalog: &BTreeMap<String, WeaponConfig>,
    ultimates_enabled: bool,
    mirror_right: bool,
) {
    let cfg = catalog.get(weapon_id);
    let accent = weapon_accent(catalog, weapon_id);
    let name = weapon_display_name(catalog, weapon_id).to_ascii_uppercase();
    let archetype = weapon_archetype(catalog, weapon_id);

    draw_framed_box(mesh, cam, x, y, w, h, 3.0, BORDER_STRONG, SURFACE_ELEVATED);

    // Outer screen-edge accent strip matching M5A.2 HUD grammar.
    let strip_w = 14.0_f32;
    let strip_x = if mirror_right { x + w - strip_w } else { x };
    mesh.push_screen_rect(cam, strip_x, y, strip_w, h, accent);

    // Large centered weapon emblem medallion in upper half.
    let inner_x = if mirror_right {
        x + 28.0
    } else {
        x + strip_w + 28.0
    };
    let inner_w = w - strip_w - 56.0;
    let card_center_x = inner_x + inner_w * 0.5;

    let icon_size = 188.0_f32;
    let icon_x = card_center_x - icon_size * 0.5;
    let icon_y = y + 36.0;
    draw_framed_box(
        mesh,
        cam,
        icon_x,
        icon_y,
        icon_size,
        icon_size,
        3.0,
        with_alpha(accent, 0.85),
        SURFACE_PANEL,
    );
    let icon_center = [icon_x + icon_size * 0.5, icon_y + icon_size * 0.5];
    mesh.push_screen_oriented_rect(
        cam,
        icon_center,
        icon_size * 0.30,
        icon_size * 0.30,
        FRAC_PI_4,
        with_alpha(accent, 0.22),
    );
    mesh.push_weapon_icon_badge(
        cam,
        icon_x,
        icon_y,
        icon_size,
        archetype,
        accent,
        mirror_right,
    );

    // Weapon display name.
    let name_px = MeshBuilder::fit_screen_text_size(&name, inner_w, 4.6);
    mesh.push_screen_text_centered(
        cam,
        &name,
        card_center_x,
        y + 252.0,
        name_px,
        ON_SURFACE,
        Some(ARENA_INK_OUTLINE),
    );

    // Archetype / Class badge.
    let class_str = archetype_label(archetype);
    let class_px = MeshBuilder::fit_screen_text_size(class_str, inner_w - 24.0, 2.3);
    let class_pill_w = MeshBuilder::screen_text_width(class_str, class_px) + 28.0;
    draw_framed_box(
        mesh,
        cam,
        card_center_x - class_pill_w * 0.5,
        y + 306.0,
        class_pill_w,
        34.0,
        1.5,
        with_alpha(accent, 0.75),
        SURFACE_PANEL,
    );
    mesh.push_screen_text_centered(
        cam,
        class_str,
        card_center_x,
        y + 306.0 + (34.0 - class_px * 7.0) * 0.5,
        class_px,
        PRIMARY_HOVER,
        None,
    );

    // Stat bars: HP (out of 260 max roster HP) and BASE DMG (out of 16 max).
    let hp = cfg.map_or(200.0, |c| c.base_hp);
    let dmg = cfg.map_or(10.0, |c| c.base_damage);
    draw_stat_bar_row(
        mesh,
        cam,
        inner_x,
        y + 370.0,
        inner_w,
        &format!("HP  {hp:.0}"),
        (hp / 260.0).clamp(0.0, 1.0),
        SUCCESS,
    );
    draw_stat_bar_row(
        mesh,
        cam,
        inner_x,
        y + 422.0,
        inner_w,
        &format!("DMG {dmg:.0}"),
        (dmg / 16.0).clamp(0.0, 1.0),
        TERTIARY,
    );

    // Passive box.
    let passive_name = cfg
        .and_then(|c| c.passive.as_ref())
        .map_or("COLOSSEUM MASTERY", |p| p.name.as_str())
        .to_ascii_uppercase();
    draw_skill_info_box(
        mesh,
        cam,
        inner_x,
        y + 482.0,
        inner_w,
        74.0,
        "PASSIVE",
        &passive_name,
        None,
        BORDER_STRONG,
        PRIMARY,
    );

    // Conditional Ultimate Skill box (hidden when ultimates == false per DESIGN.md).
    if ultimates_enabled {
        let ult_name = cfg
            .and_then(|c| c.ultimate.as_ref())
            .map_or("OVERDRIVE", |u| u.name.as_str())
            .to_ascii_uppercase();
        let ult_desc = cfg
            .and_then(|c| c.ultimate.as_ref())
            .and_then(|u| u.hud_label.as_deref())
            .unwrap_or("SIGNATURE BURST")
            .to_ascii_uppercase();
        draw_skill_info_box(
            mesh,
            cam,
            inner_x,
            y + 574.0,
            inner_w,
            96.0,
            "ULTIMATE",
            &ult_name,
            Some(&ult_desc),
            PRIMARY,
            ARENA_IMPACT_SPARK,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_stat_bar_row(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    x: f32,
    y: f32,
    w: f32,
    label: &str,
    ratio: f32,
    fill_color: LinearColor,
) {
    let label_col = 152.0_f32;
    let bar_x = x + label_col;
    let bar_w = (w - label_col).max(60.0);
    let bar_h = 22.0_f32;
    mesh.push_screen_text(cam, label, x, y + 3.0, 2.4, ON_SURFACE, None);
    draw_framed_box(
        mesh,
        cam,
        bar_x,
        y,
        bar_w,
        bar_h,
        2.0,
        ARENA_INK_OUTLINE,
        NEUTRAL,
    );
    mesh.push_screen_rect(cam, bar_x, y, bar_w * ratio, bar_h, fill_color);
}

#[allow(clippy::too_many_arguments)]
fn draw_skill_info_box(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    tag: &str,
    headline: &str,
    subline: Option<&str>,
    border: LinearColor,
    tag_color: LinearColor,
) {
    draw_framed_box(mesh, cam, x, y, w, h, 2.0, border, SURFACE_PANEL);
    let tag_px = 1.9_f32;
    let tag_w = MeshBuilder::screen_text_width(tag, tag_px) + 18.0;
    let tag_h = 26.0_f32;
    let tag_y = y + 12.0;
    mesh.push_screen_rect(cam, x + 14.0, tag_y, tag_w, tag_h, tag_color);
    mesh.push_screen_text(
        cam,
        tag,
        x + 23.0,
        tag_y + (tag_h - tag_px * 7.0) * 0.5,
        tag_px,
        ON_PRIMARY,
        None,
    );

    let head_x = x + 14.0 + tag_w + 16.0;
    let head_max_w = (x + w - 16.0 - head_x).max(60.0);
    let title_font_px = MeshBuilder::fit_screen_text_size(headline, head_max_w, 2.7);
    mesh.push_screen_text(
        cam,
        headline,
        head_x,
        tag_y + (tag_h - title_font_px * 7.0) * 0.5,
        title_font_px,
        ARENA_IMPACT_DUST,
        None,
    );

    if let Some(desc) = subline {
        let desc_px = MeshBuilder::fit_screen_text_size(desc, w - 32.0, 2.3);
        mesh.push_screen_text(
            cam,
            desc,
            x + 16.0,
            y + h - 34.0,
            desc_px,
            PRIMARY_HOVER,
            None,
        );
    }
}

// ============================================================================
// Scene 3: ChampionScene (Podium & Aggregate Tournament Stats, 5.0s / 300f)
// ============================================================================

/// Builds the full 16:9 triangle mesh for the closing `ChampionScene` podium.
#[allow(clippy::too_many_lines)]
pub fn build_champion_scene_mesh(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    spec: &ChampionSceneSpec<'_>,
    frame_idx: u64,
    total_frames: u64,
) {
    let catalog = weapon_catalog_map();
    let bracket = spec.bracket;
    let w = cam.width_px;
    let cx = w * 0.5;
    let enter_t = ease_out_cubic(((frame_idx as f32) / 36.0).clamp(0.0, 1.0));
    let pulse = 0.5 + 0.5 * ((frame_idx as f32) * 0.09).sin();
    let _ = total_frames;

    draw_backdrop_grid(mesh, cam);

    // Deterministic rising golden spark & stone dust particles behind the podium.
    draw_champion_particles(mesh, cam, frame_idx);

    // Header: Tournament Title + CHAMPION crown banner (avoid duplicating "CHAMPIONSHIP CHAMPION").
    let title_upper = bracket.title.to_ascii_uppercase();
    mesh.push_screen_text_centered(cam, &title_upper, cx, 36.0, 2.8, ON_SURFACE_MUTED, None);

    let banner = if title_upper.contains("CHAMPION") {
        String::from("TOURNAMENT CHAMPION")
    } else {
        format!("{title_upper} CHAMPION")
    };
    let banner_px = MeshBuilder::fit_screen_text_size(&banner, 1520.0, 6.0);
    mesh.push_screen_text_centered_layered(
        cam,
        &banner,
        cx,
        78.0,
        banner_px,
        ARENA_IMPACT_SPARK,
        ARENA_INK_OUTLINE,
        PRIMARY,
    );

    // Flat 2D Colosseum Stone Podium centerpiece.
    let champ_id = &bracket.champion_id;
    let champ_accent = weapon_accent(catalog, champ_id);
    let champ_name = weapon_display_name(catalog, champ_id).to_ascii_uppercase();
    let runner_up_name = weapon_display_name(catalog, &bracket.runner_up_id).to_ascii_uppercase();

    let emblem_y = 380.0 + (1.0 - enter_t) * 44.0;
    let emblem_center = [cx, emblem_y];

    // Stepped ancient stone pedestal directly beneath champion crest (clean clearance below aura).
    draw_stone_podium(mesh, cam, cx, 574.0);

    // Flat 2D concentric aura rings (non-neon forged amber + weapon accent).
    let aura_r = 148.0 + pulse * 10.0;
    mesh.push_screen_ring(
        cam,
        emblem_center,
        aura_r + 14.0,
        aura_r + 26.0,
        48,
        with_alpha(champ_accent, 0.55 + 0.25 * pulse),
    );
    mesh.push_screen_ring(
        cam,
        emblem_center,
        aura_r,
        aura_r + 10.0,
        48,
        with_alpha(ARENA_IMPACT_SPARK, 0.72 + 0.20 * pulse),
    );

    // Circular champion medallion + large weapon icon.
    mesh.push_screen_circle(cam, emblem_center, 134.0, 48, ARENA_INK_OUTLINE);
    mesh.push_screen_circle(cam, emblem_center, 124.0, 48, SURFACE_PANEL);
    mesh.push_screen_ring(cam, emblem_center, 110.0, 124.0, 48, champ_accent);
    let icon_size = 188.0_f32;
    mesh.push_weapon_icon_badge(
        cam,
        cx - icon_size * 0.5,
        emblem_y - icon_size * 0.5,
        icon_size,
        weapon_archetype(catalog, champ_id),
        champ_accent,
        false,
    );

    // Vector 2D golden Colosseum crown perched above the medallion.
    draw_vector_crown(mesh, cam, cx, emblem_y - 166.0, 118.0, 52.0);

    // Champion nameplate & Grand Final result line over podium face.
    let name_px = MeshBuilder::fit_screen_text_size(&champ_name, 1120.0, 5.8);
    mesh.push_screen_text_centered_layered(
        cam,
        &champ_name,
        cx,
        610.0,
        name_px,
        ARENA_IMPACT_DUST,
        ARENA_INK_OUTLINE,
        champ_accent,
    );

    let gf_line = match bracket.grand_final_score {
        Some((lw, rw)) => {
            let (win_s, lose_s) = if lw >= rw { (lw, rw) } else { (rw, lw) };
            format!("GRAND FINAL {win_s} - {lose_s}  VS  {runner_up_name}")
        }
        None => format!("DEFEATED {runner_up_name} IN THE GRAND FINAL"),
    };
    let gf_px = MeshBuilder::fit_screen_text_size(&gf_line, 1200.0, 2.7);
    mesh.push_screen_text_centered(cam, &gf_line, cx, 684.0, gf_px, PRIMARY_HOVER, None);

    // Bottom 4-card aggregate tournament stats strip.
    let stats = &bracket.stats;
    let fastest_winner =
        weapon_display_name(catalog, &stats.fastest_ko_winner_id).to_ascii_uppercase();
    let fastest_sub = format!("{} - {}", stats.fastest_ko_match_label, fastest_winner);
    let stat_cards = [
        (
            "TOTAL MATCHES",
            stats.total_matches.to_string(),
            format!(
                "FORMAT {}",
                bracket.grand_final_format.as_str().to_ascii_uppercase()
            ),
            PRIMARY,
        ),
        (
            "TOTAL PARRIES",
            stats.total_parries.to_string(),
            format!("{} TOTAL HITS", stats.total_hits),
            ARENA_IMPACT_SPARK,
        ),
        (
            "TOTAL ULTIMATES",
            stats.total_ultimates.to_string(),
            if bracket.ultimates {
                String::from("ULTIMATES ON")
            } else {
                String::from("ULTIMATES OFF")
            },
            TERTIARY,
        ),
        (
            "FASTEST KO",
            format!("{:.1}S", stats.fastest_ko_secs),
            fastest_sub,
            SUCCESS,
        ),
    ];

    let card_w = 408.0_f32;
    let card_h = 148.0_f32;
    let gap = 28.0_f32;
    let total_w = card_w * 4.0 + gap * 3.0;
    let start_x = (w - total_w) * 0.5;
    let card_y = 856.0_f32;

    for (idx, (label, value, sub, accent)) in stat_cards.iter().enumerate() {
        let sx = start_x + (idx as f32) * (card_w + gap);
        draw_framed_box(
            mesh,
            cam,
            sx,
            card_y,
            card_w,
            card_h,
            2.5,
            BORDER_STRONG,
            SURFACE_ELEVATED,
        );
        mesh.push_screen_rect(cam, sx, card_y, card_w, 6.0, *accent);
        mesh.push_screen_text_centered(
            cam,
            label,
            sx + card_w * 0.5,
            card_y + 20.0,
            2.1,
            ON_SURFACE_MUTED,
            None,
        );
        let val_px = MeshBuilder::fit_screen_text_size(value, card_w - 36.0, 5.0);
        mesh.push_screen_text_centered(
            cam,
            value,
            sx + card_w * 0.5,
            card_y + 52.0,
            val_px,
            ON_SURFACE,
            Some(ARENA_INK_OUTLINE),
        );
        let sub_px = MeshBuilder::fit_screen_text_size(sub, card_w - 28.0, 1.8);
        mesh.push_screen_text_centered(
            cam,
            sub,
            sx + card_w * 0.5,
            card_y + 114.0,
            sub_px,
            *accent,
            None,
        );
    }
}

fn draw_stone_podium(mesh: &mut MeshBuilder, cam: Camera2D, cx: f32, top_y: f32) {
    // Upper stone cap slab.
    draw_framed_box(
        mesh,
        cam,
        cx - 410.0,
        top_y,
        820.0,
        24.0,
        3.0,
        ARENA_INK_OUTLINE,
        ARENA_STONE_LIGHT,
    );
    // Main weathered stone plinth.
    draw_framed_box(
        mesh,
        cam,
        cx - 372.0,
        top_y + 24.0,
        744.0,
        142.0,
        3.0,
        ARENA_INK_OUTLINE,
        SURFACE_ELEVATED,
    );
    // Flanking stone column strips.
    mesh.push_screen_rect(cam, cx - 372.0, top_y + 24.0, 28.0, 142.0, ARENA_STONE_BASE);
    mesh.push_screen_rect(cam, cx + 344.0, top_y + 24.0, 28.0, 142.0, ARENA_STONE_BASE);
    // Lower step base.
    draw_framed_box(
        mesh,
        cam,
        cx - 456.0,
        top_y + 166.0,
        912.0,
        26.0,
        3.0,
        ARENA_INK_OUTLINE,
        ARENA_STONE_SHADOW,
    );
    // Bronze trim rule.
    mesh.push_screen_rect(
        cam,
        cx - 344.0,
        top_y + 24.0,
        688.0,
        4.0,
        ARENA_BRONZE_GUARD,
    );
}

fn draw_vector_crown(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    cx: f32,
    top_y: f32,
    width: f32,
    height: f32,
) {
    let hw = width * 0.5;
    let base_y = top_y + height;
    let band_y = base_y - height * 0.28;

    // 3 crown spires drawn with ink outline + forged gold fill.
    let left_spike = [
        [cx - hw, band_y],
        [cx - hw * 0.92, top_y + height * 0.12],
        [cx - hw * 0.34, band_y - height * 0.25],
        [cx - hw * 0.34, band_y],
    ];
    let center_spike = [
        [cx - hw * 0.36, band_y],
        [cx, top_y],
        [cx + hw * 0.36, band_y],
        [cx, band_y],
    ];
    let right_spike = [
        [cx + hw * 0.34, band_y],
        [cx + hw * 0.34, band_y - height * 0.25],
        [cx + hw * 0.92, top_y + height * 0.12],
        [cx + hw, band_y],
    ];

    for spike in [left_spike, center_spike, right_spike] {
        let out = [
            [spike[0][0], spike[0][1] + 4.0],
            [spike[1][0], spike[1][1] - 5.0],
            [spike[2][0], spike[2][1] + 4.0],
            [spike[3][0], spike[3][1] + 4.0],
        ];
        mesh.push_screen_quad(cam, out, ARENA_INK_OUTLINE);
        mesh.push_screen_quad(cam, spike, ARENA_IMPACT_SPARK);
    }

    draw_framed_box(
        mesh,
        cam,
        cx - hw,
        band_y,
        width,
        base_y - band_y,
        3.0,
        ARENA_INK_OUTLINE,
        PRIMARY,
    );
    // Crown tip jewels.
    for tip in [
        [cx - hw * 0.92, top_y + height * 0.12],
        [cx, top_y],
        [cx + hw * 0.92, top_y + height * 0.12],
    ] {
        mesh.push_screen_circle(cam, tip, 7.0, 12, ARENA_INK_OUTLINE);
        mesh.push_screen_circle(cam, tip, 4.5, 12, ARENA_IMPACT_DUST);
    }
}

fn draw_champion_particles(mesh: &mut MeshBuilder, cam: Camera2D, frame_idx: u64) {
    let t = frame_idx as f32;
    for i in 0..28_u32 {
        let fi = i as f32;
        // Deterministic quasi-random horizontal spread & gentle upward float.
        let base_x = 120.0 + ((fi * 271.3) % (cam.width_px - 240.0).max(1.0));
        let speed = 1.4 + (fi % 5.0) * 0.45;
        let phase = (fi * 37.0 + t * speed) % 860.0;
        let y = 840.0 - phase;
        let sway = ((t * 0.04 + fi * 1.1) % TAU).sin() * 14.0;
        let x = base_x + sway;
        let alpha = (1.0 - (phase / 860.0)).clamp(0.0, 1.0) * 0.55;
        let radius = 3.0 + (fi % 3.0) * 1.6;
        let color = if i % 3 == 0 {
            with_alpha(ARENA_IMPACT_DUST, alpha)
        } else {
            with_alpha(ARENA_IMPACT_SPARK, alpha)
        };
        mesh.push_screen_circle(cam, [x, y], radius, 8, color);
    }
}
