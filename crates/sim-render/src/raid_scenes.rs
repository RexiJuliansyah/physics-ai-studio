//! 16:9 (`1920x1080 @ 60 FPS`) Boss Raid transition scenes (`RaidIntroScene`, `RaidSpotlightScene`,
//! `RaidTransitionScene`, `RaidFinaleScene`).
//!
//! Shares the grounded *Warm Sandstone Colosseum + Parchment* aesthetic from
//! [`crate::tournament_scenes`] and the concat-safe offscreen WGPU + FFmpeg pipeline from
//! [`crate::export`] (`h264 yuv420p` + `aac 48000 Hz stereo 192k`, `0.000 ms` A/V drift).

#![allow(clippy::cast_precision_loss)]

use std::collections::BTreeMap;
use std::f32::consts::{FRAC_PI_4, FRAC_PI_8, PI};
use std::path::Path;

use sim_core::{
    BossRaidConfig, BossRaidRun, DEFAULT_HP_SIZE_ALPHA, FighterOverride, RaidCarryOverMode,
    RaidWaveConfig, compute_boss_wave_max_hp,
};

use crate::announcer::{AnnouncerTrack, CHAMPION_START_SAMPLES, INTRO_START_SAMPLES};
use crate::audio::SAMPLES_PER_TICK;
use crate::camera::Camera2D;
use crate::error::RenderError;
use crate::export::{SceneAudioOptions, SceneExportSummary, export_custom_scene_to_mp4};
use crate::gpu::OffscreenRenderer;
use crate::mesh::MeshBuilder;
use crate::palette::{
    ARENA_IMPACT_SPARK, ARENA_INK_OUTLINE, ARENA_STONE_BASE, BADGE_ELIM_RED, BADGE_WIN_GREEN,
    BG_SANDSTONE_DARK, BRONZE_BORDER, GOLD_ACCENT, HUD_HP_AMBER_HIGHLIGHT, HUD_HP_HIGHLIGHT,
    HUD_HP_RED_HIGHLIGHT, HUD_PASSIVE_BG, HUD_TRACK_STONE, HUD_TRACK_STONE_SHADE, LinearColor,
    OrbPalette, PARCHMENT_CREAM_TINT, PARCHMENT_IVORY, PARCHMENT_SHADOW, TEXT_CREAM_LIGHT,
    TEXT_DARK_CHARCOAL, orb_palette_for_weapon, raider_squad_palette_for_boss_with_override,
    with_alpha,
};
use crate::tournament_scenes::{
    archetype_label, draw_card_corner_brackets, draw_champion_particles, draw_framed_box,
    draw_geometric_sunburst, draw_octagonal_stone_medallion, draw_parchment_card,
    draw_sandstone_backdrop, draw_stone_podium, draw_vector_crown, ease_out_cubic,
    ensure_widescreen_16x9, frame_progress, passive_description, weapon_accent, weapon_archetype,
    weapon_catalog_map, weapon_display_name,
};

/// Fixed frame count for `RaidIntroScene` (`4.0 s` at `60 FPS`).
pub const RAID_INTRO_FRAMES: u64 = 240;
/// Base frame count for `RaidSpotlightScene` (`3.0 s` at `60 FPS`, auto-extended for voice bank).
pub const RAID_SPOTLIGHT_BASE_FRAMES: u64 = 180;
/// Tail padding after voice-bank clips finish in `RaidSpotlightScene` (`0.40 s`).
pub const RAID_SPOTLIGHT_TAIL_PAD_FRAMES: u64 = 24;
/// Fixed frame count for `RaidTransitionScene` (`3.8 s` at `60 FPS`).
pub const RAID_TRANSITION_FRAMES: u64 = 228;
/// Fixed frame count for `RaidFinaleScene` (`5.0 s` at `60 FPS`).
pub const RAID_FINALE_FRAMES: u64 = 300;

/// Parameters for rendering the 16:9 `RaidIntroScene` (Boss card + 4-Wave gauntlet roadmap).
#[derive(Debug, Clone, Copy)]
pub struct RaidIntroSceneSpec<'a> {
    /// Boss Raid configuration (title, boss weapon, overrides, carry-over mode, and waves).
    pub config: &'a BossRaidConfig,
}

/// Parameters for rendering the 16:9 `RaidSpotlightScene` (Boss vs 2–4 Raiders pre-wave card).
#[derive(Debug, Clone, Copy)]
pub struct RaidSpotlightSceneSpec<'a> {
    /// Boss Raid configuration.
    pub config: &'a BossRaidConfig,
    /// Zero-based index into `config.waves`.
    pub wave_index: usize,
    /// Boss starting HP entering this wave (carries over in `Survival`, full max HP in `ResetPerWave`).
    pub boss_hp_start: f32,
    /// Boss maximum HP for this wave.
    pub boss_max_hp: f32,
}

/// Parameters for rendering the 16:9 `RaidTransitionScene` between two waves (`WAVE X CLEARED`
/// + 4-wave stepper + Survival `HP CARRIED: X -> Y (+HEAL)` animation).
#[derive(Debug, Clone, Copy)]
pub struct RaidTransitionSceneSpec<'a> {
    /// Boss Raid configuration.
    pub config: &'a BossRaidConfig,
    /// Zero-based index of the wave that just finished (`0..config.waves.len() - 1`).
    pub completed_wave_index: usize,
    /// Boss HP remaining immediately at the end of `completed_wave_index`.
    pub boss_hp_before_heal: f32,
    /// Boss HP healed between waves (`0.0` in `ResetPerWave` or `SurvivalHealMode::None`).
    pub boss_hp_healed: f32,
    /// Boss HP entering the upcoming wave (`completed_wave_index + 1`).
    pub boss_hp_after_heal: f32,
    /// Boss max HP baseline for the bar display.
    pub boss_max_hp: f32,
}

/// Parameters for rendering the 16:9 `RaidFinaleScene` (podium + 4 aggregate Boss Raid stat cards).
#[derive(Debug, Clone, Copy)]
pub struct RaidFinaleSceneSpec<'a> {
    /// Completed Boss Raid run containing per-wave outcomes and aggregate telemetry.
    pub run: &'a BossRaidRun,
}

/// Resolves the exact 60 FPS frame count for `RaidIntroScene`, auto-extending cleanly if
/// announcer clips (`boss_raid` + `<boss_weapon>`) run longer than [`RAID_INTRO_FRAMES`].
#[must_use]
pub fn resolve_raid_intro_frames(voice_bank_dir: Option<&Path>, boss_weapon_id: &str) -> u64 {
    let Some(dir) = voice_bank_dir else {
        return RAID_INTRO_FRAMES;
    };
    let seq_samples = AnnouncerTrack::measure_raid_intro_samples(dir, boss_weapon_id);
    if seq_samples == 0 {
        return RAID_INTRO_FRAMES;
    }
    let total_samples = INTRO_START_SAMPLES.saturating_add(seq_samples);
    let speech_frames = u64::try_from(total_samples.div_ceil(SAMPLES_PER_TICK)).unwrap_or(0);
    speech_frames
        .saturating_add(RAID_SPOTLIGHT_TAIL_PAD_FRAMES)
        .max(RAID_INTRO_FRAMES)
}

/// Resolves the exact 60 FPS frame count for `RaidSpotlightScene`, auto-extending cleanly if
/// optional + existing announcer clips (`final_wave` / `wave_{n}` / `<boss_weapon>`) run longer
/// than [`RAID_SPOTLIGHT_BASE_FRAMES`].
#[must_use]
pub fn resolve_raid_spotlight_frames(
    voice_bank_dir: Option<&Path>,
    wave_index: usize,
    total_waves: usize,
    boss_weapon_id: &str,
) -> u64 {
    let Some(dir) = voice_bank_dir else {
        return RAID_SPOTLIGHT_BASE_FRAMES;
    };
    let seq_samples = AnnouncerTrack::measure_raid_spotlight_samples(
        dir,
        wave_index,
        total_waves,
        boss_weapon_id,
    );
    if seq_samples == 0 {
        return RAID_SPOTLIGHT_BASE_FRAMES;
    }
    let total_samples = INTRO_START_SAMPLES.saturating_add(seq_samples);
    let speech_frames = u64::try_from(total_samples.div_ceil(SAMPLES_PER_TICK)).unwrap_or(0);
    speech_frames
        .saturating_add(RAID_SPOTLIGHT_TAIL_PAD_FRAMES)
        .max(RAID_SPOTLIGHT_BASE_FRAMES)
}

/// Resolves the exact 60 FPS frame count for `RaidFinaleScene`, auto-extending cleanly if
/// finale clips (`raid_cleared` + `boss_wins` + `champion` or `raiders_win`) run longer than
/// [`RAID_FINALE_FRAMES`].
#[must_use]
pub fn resolve_raid_finale_frames(
    voice_bank_dir: Option<&Path>,
    boss_weapon_id: &str,
    boss_cleared_all: bool,
) -> u64 {
    let Some(dir) = voice_bank_dir else {
        return RAID_FINALE_FRAMES;
    };
    let seq_samples =
        AnnouncerTrack::measure_raid_finale_samples(dir, boss_weapon_id, boss_cleared_all);
    if seq_samples == 0 {
        return RAID_FINALE_FRAMES;
    }
    let total_samples = CHAMPION_START_SAMPLES.saturating_add(seq_samples);
    let speech_frames = u64::try_from(total_samples.div_ceil(SAMPLES_PER_TICK)).unwrap_or(0);
    speech_frames
        .saturating_add(RAID_SPOTLIGHT_TAIL_PAD_FRAMES)
        .max(RAID_FINALE_FRAMES)
}

/// Exports a 16:9 `RaidIntroScene` (`4.0 s` minimum, auto-extended for voice bank) to MP4.
///
/// # Errors
/// Returns [`RenderError`] if aspect is not `16:9`, GPU readback fails, or `ffmpeg` fails.
pub fn export_raid_intro_scene_to_mp4(
    renderer: &mut OffscreenRenderer,
    spec: &RaidIntroSceneSpec<'_>,
    voice_bank_dir: Option<&Path>,
    audio: &SceneAudioOptions,
    out_path: &Path,
) -> Result<SceneExportSummary, RenderError> {
    let total_frames = resolve_raid_intro_frames(voice_bank_dir, &spec.config.boss_weapon_id);
    export_raid_intro_scene_to_mp4_with_frames(
        renderer,
        spec,
        total_frames,
        voice_bank_dir,
        audio,
        out_path,
    )
}

/// Same as [`export_raid_intro_scene_to_mp4`] with an explicit frame count override.
///
/// # Errors
/// Returns [`RenderError`] if `total_frames == 0`, aspect is not `16:9`, GPU fails, or `ffmpeg` fails.
pub fn export_raid_intro_scene_to_mp4_with_frames(
    renderer: &mut OffscreenRenderer,
    spec: &RaidIntroSceneSpec<'_>,
    total_frames: u64,
    voice_bank_dir: Option<&Path>,
    audio: &SceneAudioOptions,
    out_path: &Path,
) -> Result<SceneExportSummary, RenderError> {
    ensure_widescreen_16x9(renderer)?;
    let announcer_track = voice_bank_dir.map(|dir| {
        AnnouncerTrack::assemble_raid_intro(dir, total_frames, &spec.config.boss_weapon_id)
    });
    export_custom_scene_to_mp4(
        renderer,
        total_frames,
        out_path,
        announcer_track.as_ref(),
        audio,
        |mesh, cam, frame_idx, total| {
            build_raid_intro_scene_mesh(mesh, cam, spec, frame_idx, total);
        },
    )
}

/// Exports a 16:9 `RaidSpotlightScene` (`3.0 s` minimum, auto-extended for voice bank) to MP4.
///
/// # Errors
/// Returns [`RenderError`] if aspect is not `16:9`, GPU fails, or `ffmpeg` fails.
pub fn export_raid_spotlight_scene_to_mp4(
    renderer: &mut OffscreenRenderer,
    spec: &RaidSpotlightSceneSpec<'_>,
    voice_bank_dir: Option<&Path>,
    audio: &SceneAudioOptions,
    out_path: &Path,
) -> Result<SceneExportSummary, RenderError> {
    let total_frames = resolve_raid_spotlight_frames(
        voice_bank_dir,
        spec.wave_index,
        spec.config.waves.len(),
        &spec.config.boss_weapon_id,
    );
    export_raid_spotlight_scene_to_mp4_with_frames(
        renderer,
        spec,
        total_frames,
        voice_bank_dir,
        audio,
        out_path,
    )
}

/// Same as [`export_raid_spotlight_scene_to_mp4`] with an explicit frame count override.
///
/// # Errors
/// Returns [`RenderError`] if `total_frames == 0`, aspect is not `16:9`, GPU fails, or `ffmpeg` fails.
pub fn export_raid_spotlight_scene_to_mp4_with_frames(
    renderer: &mut OffscreenRenderer,
    spec: &RaidSpotlightSceneSpec<'_>,
    total_frames: u64,
    voice_bank_dir: Option<&Path>,
    audio: &SceneAudioOptions,
    out_path: &Path,
) -> Result<SceneExportSummary, RenderError> {
    ensure_widescreen_16x9(renderer)?;
    let announcer_track = voice_bank_dir.map(|dir| {
        AnnouncerTrack::assemble_raid_spotlight(
            dir,
            total_frames,
            spec.wave_index,
            spec.config.waves.len(),
            &spec.config.boss_weapon_id,
        )
    });
    export_custom_scene_to_mp4(
        renderer,
        total_frames,
        out_path,
        announcer_track.as_ref(),
        audio,
        |mesh, cam, frame_idx, total| {
            build_raid_spotlight_scene_mesh(mesh, cam, spec, frame_idx, total);
        },
    )
}

/// Exports a 16:9 `RaidTransitionScene` (`3.8 s`) to a concat-safe MP4.
///
/// # Errors
/// Returns [`RenderError`] if aspect is not `16:9`, GPU fails, or `ffmpeg` fails.
pub fn export_raid_transition_scene_to_mp4(
    renderer: &mut OffscreenRenderer,
    spec: &RaidTransitionSceneSpec<'_>,
    voice_bank_dir: Option<&Path>,
    audio: &SceneAudioOptions,
    out_path: &Path,
) -> Result<SceneExportSummary, RenderError> {
    export_raid_transition_scene_to_mp4_with_frames(
        renderer,
        spec,
        RAID_TRANSITION_FRAMES,
        voice_bank_dir,
        audio,
        out_path,
    )
}

/// Same as [`export_raid_transition_scene_to_mp4`] with an explicit frame count override.
///
/// # Errors
/// Returns [`RenderError`] if `total_frames == 0`, aspect is not `16:9`, GPU fails, or `ffmpeg` fails.
pub fn export_raid_transition_scene_to_mp4_with_frames(
    renderer: &mut OffscreenRenderer,
    spec: &RaidTransitionSceneSpec<'_>,
    total_frames: u64,
    voice_bank_dir: Option<&Path>,
    audio: &SceneAudioOptions,
    out_path: &Path,
) -> Result<SceneExportSummary, RenderError> {
    ensure_widescreen_16x9(renderer)?;
    let next_idx = spec.completed_wave_index.saturating_add(1);
    let announcer_track = voice_bank_dir
        .map(|dir| AnnouncerTrack::assemble_raid_transition(dir, total_frames, next_idx));
    export_custom_scene_to_mp4(
        renderer,
        total_frames,
        out_path,
        announcer_track.as_ref(),
        audio,
        |mesh, cam, frame_idx, total| {
            build_raid_transition_scene_mesh(mesh, cam, spec, frame_idx, total);
        },
    )
}

/// Exports a 16:9 `RaidFinaleScene` (`5.0 s` minimum, auto-extended for voice bank) to MP4.
///
/// # Errors
/// Returns [`RenderError`] if aspect is not `16:9`, GPU fails, or `ffmpeg` fails.
pub fn export_raid_finale_scene_to_mp4(
    renderer: &mut OffscreenRenderer,
    spec: &RaidFinaleSceneSpec<'_>,
    voice_bank_dir: Option<&Path>,
    audio: &SceneAudioOptions,
    out_path: &Path,
) -> Result<SceneExportSummary, RenderError> {
    let total_frames = resolve_raid_finale_frames(
        voice_bank_dir,
        &spec.run.boss_weapon_id,
        spec.run.stats.boss_cleared_all,
    );
    export_raid_finale_scene_to_mp4_with_frames(
        renderer,
        spec,
        total_frames,
        voice_bank_dir,
        audio,
        out_path,
    )
}

/// Same as [`export_raid_finale_scene_to_mp4`] with an explicit frame count override.
///
/// # Errors
/// Returns [`RenderError`] if `total_frames == 0`, aspect is not `16:9`, GPU fails, or `ffmpeg` fails.
pub fn export_raid_finale_scene_to_mp4_with_frames(
    renderer: &mut OffscreenRenderer,
    spec: &RaidFinaleSceneSpec<'_>,
    total_frames: u64,
    voice_bank_dir: Option<&Path>,
    audio: &SceneAudioOptions,
    out_path: &Path,
) -> Result<SceneExportSummary, RenderError> {
    ensure_widescreen_16x9(renderer)?;
    let announcer_track = voice_bank_dir.map(|dir| {
        AnnouncerTrack::assemble_raid_finale(
            dir,
            total_frames,
            &spec.run.boss_weapon_id,
            spec.run.stats.boss_cleared_all,
        )
    });
    export_custom_scene_to_mp4(
        renderer,
        total_frames,
        out_path,
        announcer_track.as_ref(),
        audio,
        |mesh, cam, frame_idx, total| {
            build_raid_finale_scene_mesh(mesh, cam, spec, frame_idx, total);
        },
    )
}

// ============================================================================
// Shared Duplicate-Weapon Labeling Helpers
// ============================================================================

/// Builds individual uppercase Raider display labels for HUD mini-cards and `RaidSpotlightScene`.
///
/// Whenever a `weapon_id` appears more than once in the same wave, each instance receives a
/// deterministic `#1`, `#2`, ... suffix (e.g. `"DEMON KATANA #1"`, `"DEMON KATANA #2"`).
/// Unique weapons keep their clean uppercase name (e.g. `"AEGIS SHIELD"`).
#[must_use]
pub fn format_raider_individual_labels(
    weapon_ids: &[String],
    display_names: &[String],
) -> Vec<String> {
    let mut totals: BTreeMap<&str, usize> = BTreeMap::new();
    for wid in weapon_ids {
        *totals.entry(wid.as_str()).or_insert(0) += 1;
    }
    let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
    weapon_ids
        .iter()
        .enumerate()
        .map(|(idx, wid)| {
            let base = display_names
                .get(idx)
                .map_or(wid.as_str(), String::as_str)
                .to_ascii_uppercase();
            let total = totals.get(wid.as_str()).copied().unwrap_or(1);
            if total > 1 {
                let slot = seen.entry(wid.as_str()).or_insert(0);
                *slot += 1;
                format!("{base} #{slot}")
            } else {
                base
            }
        })
        .collect()
}

/// Groups duplicate Raider weapons in deterministic first-appearance order into
/// `(weapon_id, count, uppercase_grouped_label)` entries (e.g. `("demon_katana", 2, "2× DEMON KATANA")`).
#[must_use]
pub fn format_raider_grouped_entries(
    weapon_ids: &[String],
    display_names: &[String],
) -> Vec<(String, usize, String)> {
    let mut order: Vec<(String, String, usize)> = Vec::new();
    for (idx, wid) in weapon_ids.iter().enumerate() {
        if let Some(existing) = order.iter_mut().find(|(id, _, _)| id == wid) {
            existing.2 += 1;
        } else {
            let base = display_names
                .get(idx)
                .map_or(wid.as_str(), String::as_str)
                .to_ascii_uppercase();
            order.push((wid.clone(), base, 1));
        }
    }
    order
        .into_iter()
        .map(|(wid, base, count)| {
            let label = if count > 1 {
                format!("{count}\u{00D7} {base}")
            } else {
                base
            };
            (wid, count, label)
        })
        .collect()
}

/// Formats grouped Raider weapon names into crisp wrapped roster lines for `RaidIntroScene`
/// and `RaidTransitionScene` (e.g. `["2× DEMON KATANA"]` or `["2× TITAN BOW  •  AEGIS SHIELD"]`).
#[must_use]
pub fn format_raider_grouped_roster_lines(
    weapon_ids: &[String],
    display_names: &[String],
) -> Vec<String> {
    let grouped: Vec<String> = format_raider_grouped_entries(weapon_ids, display_names)
        .into_iter()
        .map(|(_, _, label)| label)
        .collect();
    wrap_raider_roster_lines(&grouped)
}

// ============================================================================
// 1. RaidIntroScene (`4.0 s`)
// ============================================================================

/// Precomputed per-wave visual & textual layout for [`RaidIntroSceneSpec`].
#[derive(Debug, Clone, PartialEq)]
pub struct RaidIntroWaveLayout {
    /// One-based wave number (`1..=N`).
    pub wave_number: usize,
    /// Left dark pill label (`"WAVE 1"`..`"WAVE 4"`).
    pub wave_badge: String,
    /// Squad-colored format pill label (`"1V2"`, `"1V3"`, `"1V4"`).
    pub format_badge: String,
    /// Uniform faction palette for this wave (respecting Boss-Hue Contrast Guard).
    pub squad_palette: OrbPalette,
    /// Right-aligned total Raider HP pool pill (`"TOTAL 365 HP"`).
    pub total_hp_label: String,
    /// Compact swarm count + effective size scale summary (`"2 RAIDERS  •  0.85X"`).
    pub swarm_meta_label: String,
    /// Whether this wave is the closing finale wave (`FINAL WAVE` crimson-gold badge).
    pub is_final_wave: bool,
    /// Raider weapon IDs in wave order (for icon medallion rendering).
    pub raider_weapon_ids: Vec<String>,
    /// Wrapped display lines for Raider weapon names (`1` line for `<= 2`, `2` lines for `3..=4`).
    pub roster_lines: Vec<String>,
}

/// Pure deterministic text & palette view model consumed by [`build_raid_intro_scene_mesh`].
#[derive(Debug, Clone, PartialEq)]
pub struct RaidIntroViewModel {
    /// Evergreen uppercase top banner title (with any `"Season <N>"` prefix stripped).
    pub header_title: String,
    /// Single concise rule context subtitle displayed once in the top banner.
    pub header_subtitle: String,
    /// Uppercase Champion Boss display name.
    pub boss_name: String,
    /// Boss archetype sub-label (`"MELEE | BATTLE AXE"`, etc.).
    pub boss_archetype_label: String,
    /// Boss full-bar `MAX HP` label (`"MAX HP: 1108"`).
    pub boss_hp_label: String,
    /// Boss wave-0 maximum HP.
    pub boss_max_hp: f32,
    /// Optional Boss Phase 2 enrage threshold (`0.0 < t < 1.0`).
    pub boss_enrage_threshold: Option<f32>,
    /// Three bottom stat chips `(label, value)` on the Champion Boss card.
    pub boss_chips: [(String, String); 3],
    /// Boss passive description inside the bottom framed box.
    pub boss_passive: String,
    /// Right-panel full-width ribbon title (`"4-WAVE ESCALATING GAUNTLET"`).
    pub gauntlet_heading: String,
    /// Right-panel gold range chip (`"1V2 -> 1V4"`).
    pub gauntlet_range_chip: String,
    /// Ordered wave cards rendered inside the gauntlet roadmap.
    pub waves: Vec<RaidIntroWaveLayout>,
}

impl RaidIntroViewModel {
    /// Returns every human-readable text string rendered by [`build_raid_intro_scene_mesh`].
    #[must_use]
    pub fn all_texts(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(16 + self.waves.len() * 6);
        out.push(self.header_title.clone());
        out.push(self.header_subtitle.clone());
        out.push(String::from("CHAMPION RAID BOSS"));
        out.push(self.boss_name.clone());
        out.push(self.boss_archetype_label.clone());
        out.push(self.boss_hp_label.clone());
        out.push(String::from("FULL HP"));
        if let Some(th) = self.boss_enrage_threshold {
            out.push(format!("P2 {:.0}%", th * 100.0));
        }
        for (label, value) in &self.boss_chips {
            out.push(label.clone());
            out.push(value.clone());
        }
        out.push(String::from("PASSIVE"));
        out.push(self.boss_passive.clone());
        out.push(self.gauntlet_heading.clone());
        out.push(self.gauntlet_range_chip.clone());
        for wave in &self.waves {
            out.push(wave.wave_badge.clone());
            out.push(wave.format_badge.clone());
            out.push(wave.swarm_meta_label.clone());
            out.push(wave.total_hp_label.clone());
            if wave.is_final_wave {
                out.push(String::from("FINAL WAVE"));
            }
            for line in &wave.roster_lines {
                out.push(line.clone());
            }
        }
        out
    }
}

/// Builds the deterministic [`RaidIntroViewModel`] for `config`, serving as the single source
/// of truth for both WGPU scene rendering and unit/integration assertions.
#[must_use]
pub fn build_raid_intro_view_model(config: &BossRaidConfig) -> RaidIntroViewModel {
    let catalog = weapon_catalog_map();
    let boss_id = &config.boss_weapon_id;
    let boss_name = weapon_display_name(catalog, boss_id).to_ascii_uppercase();
    let boss_arch = weapon_archetype(catalog, boss_id);
    let boss_ov = config.effective_boss_overrides_for_wave(0);
    let boss_max_hp = compute_boss_wave_max_hp(config, 0).round().max(1.0);
    let boss_scale = boss_ov.effective_size_scale();
    let boss_enrage_threshold = boss_ov
        .enrage_hp_threshold
        .filter(|t| t.is_finite() && *t > 0.0 && *t < 1.0);
    let ult_enabled = boss_ov.ultimate_enabled.unwrap_or(config.ultimates);
    let ult_gain = boss_ov.ult_gain_mult.unwrap_or(1.0);

    let mid_chip = if let Some(th) = boss_enrage_threshold {
        (String::from("PHASE 2"), format!("<= {:.0}%", th * 100.0))
    } else {
        let mode_val = match config.carry_over {
            RaidCarryOverMode::Survival { .. } => String::from("SURVIVAL"),
            RaidCarryOverMode::ResetPerWave => String::from("RESET"),
        };
        (String::from("MODE"), mode_val)
    };
    let ult_val = if ult_enabled {
        format!("{ult_gain:.2}X")
    } else {
        String::from("OFF")
    };

    let wave_count = config.waves.len();
    let first_r = config
        .waves
        .iter()
        .map(|wv| wv.raider_weapon_ids.len().max(1))
        .min()
        .unwrap_or(2);
    let last_r = config
        .waves
        .iter()
        .map(|wv| wv.raider_weapon_ids.len().max(1))
        .max()
        .unwrap_or(first_r);
    let gauntlet_range_chip = if first_r == last_r {
        format!("1V{first_r}")
    } else {
        format!("1V{first_r} -> 1V{last_r}")
    };

    let waves = config
        .waves
        .iter()
        .enumerate()
        .map(|(idx, wave)| build_intro_wave_layout(config, catalog, boss_id, idx, wave, wave_count))
        .collect();

    RaidIntroViewModel {
        header_title: crate::clean_display_title(&config.title, "CHAMPION BOSS RAID")
            .to_ascii_uppercase(),
        header_subtitle: carry_over_mode_badge(config.carry_over),
        boss_name,
        boss_archetype_label: archetype_label(boss_arch).to_owned(),
        boss_hp_label: format!("MAX HP: {boss_max_hp:.0}"),
        boss_max_hp,
        boss_enrage_threshold,
        boss_chips: [
            (String::from("SIZE"), format!("{boss_scale:.2}X")),
            mid_chip,
            (String::from("ULT"), ult_val),
        ],
        boss_passive: passive_description(boss_arch).to_owned(),
        gauntlet_heading: format!("{wave_count}-WAVE ESCALATING GAUNTLET"),
        gauntlet_range_chip,
        waves,
    }
}

fn build_intro_wave_layout(
    config: &BossRaidConfig,
    catalog: &BTreeMap<String, sim_core::WeaponConfig>,
    boss_id: &str,
    idx: usize,
    wave: &RaidWaveConfig,
    wave_count: usize,
) -> RaidIntroWaveLayout {
    let r_count = wave.raider_weapon_ids.len().max(1);
    let raider_ov = config.effective_raider_overrides_for_wave(idx);
    let raider_scale = raider_ov.effective_size_scale();
    let squad_total_hp: f32 = wave
        .raider_weapon_ids
        .iter()
        .map(|rid| {
            let base_hp = catalog.get(rid).map_or(200.0, |cfg| cfg.base_hp);
            compute_fighter_effective_hp(base_hp, &raider_ov)
        })
        .sum();
    let squad_palette = raid_wave_raider_palette_for_wave(catalog, boss_id, wave);
    let names: Vec<String> = wave
        .raider_weapon_ids
        .iter()
        .map(|id| weapon_display_name(catalog, id).to_ascii_uppercase())
        .collect();
    let roster_lines = format_raider_grouped_roster_lines(&wave.raider_weapon_ids, &names);
    let raider_noun = if r_count == 1 { "RAIDER" } else { "RAIDERS" };

    RaidIntroWaveLayout {
        wave_number: idx + 1,
        wave_badge: wave.display_wave_label(idx).to_ascii_uppercase(),
        format_badge: format!("1V{r_count}"),
        squad_palette,
        total_hp_label: format!("TOTAL {:.0} HP", squad_total_hp.round()),
        swarm_meta_label: format!("{r_count} {raider_noun}  \u{2022}  {raider_scale:.2}X"),
        is_final_wave: wave_count > 1 && idx + 1 == wave_count,
        raider_weapon_ids: wave.raider_weapon_ids.clone(),
        roster_lines,
    }
}

fn wrap_raider_roster_lines(names: &[String]) -> Vec<String> {
    if names.is_empty() {
        return Vec::new();
    }
    if names.len() <= 2 {
        return vec![names.join("  \u{2022}  ")];
    }
    let chunk_size = if names.len() <= 5 { 2 } else { 3 };
    names
        .chunks(chunk_size)
        .map(|chunk| chunk.join("  \u{2022}  "))
        .collect()
}

/// Builds the 16:9 broadcast-grade `RaidIntroScene` frame:
/// double-bordered Colosseum header, Champion Raid Boss panel on left (matching
/// `RaidSpotlightScene` visual language), and squad-colored `4-WAVE ESCALATING GAUNTLET`
/// roadmap with vertical escalation connectors on right.
pub fn build_raid_intro_scene_mesh(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    spec: &RaidIntroSceneSpec<'_>,
    frame_idx: u64,
    total_frames: u64,
) {
    let w = cam.width_px;
    let catalog = weapon_catalog_map();
    let vm = build_raid_intro_view_model(spec.config);

    // Deterministic entrance timing (~4.0 s full scene, proportionally compressed for short tests).
    let dur_secs = (total_frames.max(1) as f32) / 60.0;
    let t_secs = (frame_idx as f32) / 60.0;
    let time_scale = (dur_secs / 2.2).clamp(0.15, 1.0);

    let slide_dur = (0.30 * time_scale).max(1e-3);
    let enter = ease_out_cubic((t_secs / slide_dur).clamp(0.0, 1.0));
    let hp_start = 0.14 * time_scale;
    let hp_dur = (0.64 * time_scale).max(1e-3);
    let hp_anim = ease_out_cubic(((t_secs - hp_start) / hp_dur).clamp(0.0, 1.0));
    let sunburst_rot = (frame_idx as f32) * 0.005;

    draw_sandstone_backdrop(mesh, cam);
    draw_spotlight_broadcast_header(mesh, cam, &vm.header_title, &vm.header_subtitle);

    // Shared broadcast layout geometry matching `RaidSpotlightScene`:
    // 76 | 740 Boss Panel | 36 Gap | 992 Gauntlet Roadmap | 76 = 1920 px, y = 182..1026 (h = 844).
    let card_y = 182.0_f32;
    let card_h = 844.0_f32;
    let left_w = 740.0_f32;
    let center_gap = 36.0_f32;
    let right_w = w - 76.0 * 2.0 - left_w - center_gap;
    let slide_px = (1.0 - enter) * 90.0;
    let lx = 76.0 - slide_px;
    let rx = 76.0 + left_w + center_gap + slide_px;

    draw_intro_boss_panel(
        mesh,
        cam,
        spec.config,
        &vm,
        catalog,
        [lx, card_y, left_w, card_h],
        enter,
        hp_anim,
        sunburst_rot,
    );

    draw_intro_gauntlet_panel(
        mesh,
        cam,
        &vm,
        catalog,
        [rx, card_y, right_w, card_h],
        enter,
        t_secs,
        time_scale,
    );
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn draw_intro_boss_panel(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    config: &BossRaidConfig,
    vm: &RaidIntroViewModel,
    catalog: &std::collections::BTreeMap<String, sim_core::WeaponConfig>,
    rect: [f32; 4],
    enter: f32,
    hp_anim: f32,
    sunburst_rot: f32,
) {
    let [lx, ly, lw, lh] = rect;
    let bcx = lx + lw * 0.5;
    let boss_id = &config.boss_weapon_id;
    let boss_arch = weapon_archetype(catalog, boss_id);
    let boss_accent = weapon_accent(catalog, boss_id);

    draw_parchment_card(
        mesh,
        cam,
        lx,
        ly,
        lw,
        lh,
        4.0,
        GOLD_ACCENT,
        PARCHMENT_IVORY,
        8.0,
        enter,
    );

    // 1. Full-width crimson-bronze top header ribbon (`y = ly..=ly + 54`) + gold rule.
    let ribbon_h = 54.0_f32;
    mesh.push_screen_rect(cam, lx, ly, lw, ribbon_h, BADGE_ELIM_RED);
    mesh.push_screen_rect(cam, lx, ly, lw, 6.0, with_alpha(GOLD_ACCENT, 0.24));
    mesh.push_screen_rect(cam, lx, ly + ribbon_h, lw, 4.0, GOLD_ACCENT);
    mesh.push_screen_rect(cam, lx, ly + ribbon_h + 4.0, lw, 2.0, PARCHMENT_SHADOW);
    mesh.push_screen_oriented_rect(
        cam,
        [lx + 26.0, ly + ribbon_h * 0.5],
        6.0,
        6.0,
        FRAC_PI_4,
        GOLD_ACCENT,
    );
    mesh.push_screen_oriented_rect(
        cam,
        [lx + lw - 26.0, ly + ribbon_h * 0.5],
        6.0,
        6.0,
        FRAC_PI_4,
        GOLD_ACCENT,
    );
    mesh.push_screen_text_centered(
        cam,
        "CHAMPION RAID BOSS",
        bcx,
        ly + 17.0,
        2.9,
        TEXT_CREAM_LIGHT,
        Some(ARENA_INK_OUTLINE),
    );

    draw_card_corner_brackets(
        mesh,
        cam,
        lx + 8.0,
        ly + ribbon_h + 10.0,
        lw - 16.0,
        lh - ribbon_h - 18.0,
        20.0,
        3.5,
        GOLD_ACCENT,
    );

    // 2. Rotating warm radial sunburst + double beveled octagon frame + vector crown at apex.
    let emblem_center = [bcx, ly + 242.0];
    draw_geometric_sunburst(
        mesh,
        cam,
        emblem_center,
        110.0,
        178.0,
        16,
        sunburst_rot,
        with_alpha(GOLD_ACCENT, 0.42),
    );
    mesh.push_screen_polygon(
        cam,
        [emblem_center[0] + 4.0, emblem_center[1] + 5.0],
        122.0,
        8,
        FRAC_PI_8,
        with_alpha(PARCHMENT_SHADOW, 0.50),
    );
    mesh.push_screen_polygon(cam, emblem_center, 122.0, 8, FRAC_PI_8, PARCHMENT_SHADOW);
    mesh.push_screen_polygon(cam, emblem_center, 118.0, 8, FRAC_PI_8, GOLD_ACCENT);
    mesh.push_screen_polygon(cam, emblem_center, 111.0, 8, FRAC_PI_8, BRONZE_BORDER);
    draw_octagonal_stone_medallion(
        mesh,
        cam,
        emblem_center,
        104.0,
        boss_arch,
        boss_accent,
        false,
    );
    draw_vector_crown(mesh, cam, bcx, ly + 72.0, 126.0, 60.0);

    // 3. Boss name + decorative gold rule + archetype label.
    let bname_px = MeshBuilder::fit_screen_text_size(&vm.boss_name, lw - 64.0, 4.6);
    mesh.push_screen_text_centered(
        cam,
        &vm.boss_name,
        bcx,
        ly + 382.0,
        bname_px,
        TEXT_DARK_CHARCOAL,
        None,
    );
    let rule_y = ly + 426.0;
    mesh.push_screen_rect(cam, bcx - 130.0, rule_y, 260.0, 2.5, GOLD_ACCENT);
    mesh.push_screen_oriented_rect(cam, [bcx, rule_y + 1.25], 5.0, 5.0, FRAC_PI_4, GOLD_ACCENT);
    mesh.push_screen_text_centered(
        cam,
        &vm.boss_archetype_label,
        bcx,
        ly + 438.0,
        2.0,
        BRONZE_BORDER,
        None,
    );

    // 4. Framed `MAX HP` beveled bar with gloss sheen + crimson-gold `P2 50%` Enrage marker.
    let hp_box_x = lx + 38.0;
    let hp_box_w = lw - 76.0;
    let hp_box_y = ly + 474.0;
    let hp_box_h = 114.0_f32;
    draw_framed_box(
        mesh,
        cam,
        hp_box_x,
        hp_box_y,
        hp_box_w,
        hp_box_h,
        2.0,
        BRONZE_BORDER,
        PARCHMENT_CREAM_TINT,
    );

    let bar_x = hp_box_x + 20.0;
    let bar_w = hp_box_w - 40.0;
    let bar_y = hp_box_y + 44.0;
    let bar_h = 34.0_f32;

    let hp_lbl_px = MeshBuilder::fit_screen_text_size(&vm.boss_hp_label, bar_w * 0.68, 2.25);
    mesh.push_screen_text(
        cam,
        &vm.boss_hp_label,
        bar_x,
        hp_box_y + 14.0,
        hp_lbl_px,
        TEXT_DARK_CHARCOAL,
        None,
    );
    let full_lbl = "FULL HP";
    let full_px = 1.95_f32;
    let full_w = MeshBuilder::screen_text_width(full_lbl, full_px);
    mesh.push_screen_text(
        cam,
        full_lbl,
        bar_x + bar_w - full_w,
        hp_box_y + 16.0,
        full_px,
        BADGE_WIN_GREEN,
        None,
    );

    draw_boss_beveled_hp_bar(
        mesh,
        cam,
        [bar_x, bar_y, bar_w, bar_h],
        hp_anim,
        1.0,
        vm.boss_enrage_threshold,
    );

    // 5. Three framed Stat Chips (`SIZE`, `PHASE 2` / `MODE`, `ULT`).
    let chip_y = ly + 606.0;
    let chip_h = 84.0_f32;
    let chip_gap = 14.0_f32;
    let chip_w = (hp_box_w - chip_gap * 2.0) / 3.0;
    let chip_accents = [
        GOLD_ACCENT,
        if vm.boss_enrage_threshold.is_some() {
            BADGE_ELIM_RED
        } else {
            GOLD_ACCENT
        },
        BRONZE_BORDER,
    ];
    for (idx, ((label, val), accent)) in vm.boss_chips.iter().zip(chip_accents).enumerate() {
        let cx = hp_box_x + (idx as f32) * (chip_w + chip_gap);
        draw_framed_box(
            mesh,
            cam,
            cx,
            chip_y,
            chip_w,
            chip_h,
            2.0,
            BRONZE_BORDER,
            PARCHMENT_CREAM_TINT,
        );
        mesh.push_screen_rect(cam, cx, chip_y, chip_w, 5.0, accent);
        mesh.push_screen_text_centered(
            cam,
            label,
            cx + chip_w * 0.5,
            chip_y + 16.0,
            1.75,
            BRONZE_BORDER,
            None,
        );
        let val_px = MeshBuilder::fit_screen_text_size(val, chip_w - 20.0, 2.75);
        let val_color = if idx == 1 && vm.boss_enrage_threshold.is_some() {
            BADGE_ELIM_RED
        } else {
            TEXT_DARK_CHARCOAL
        };
        mesh.push_screen_text_centered(
            cam,
            val,
            cx + chip_w * 0.5,
            chip_y + 44.0,
            val_px,
            val_color,
            None,
        );
    }

    // 6. Framed `PASSIVE` box at bottom (`y = ly + 708..=ly + 812`) — zero duplicated subtitle text.
    let pass_y = ly + 708.0;
    let pass_h = 104.0_f32;
    draw_framed_box(
        mesh,
        cam,
        hp_box_x,
        pass_y,
        hp_box_w,
        pass_h,
        2.5,
        BRONZE_BORDER,
        PARCHMENT_CREAM_TINT,
    );
    let badge_w = 148.0_f32;
    let badge_h = 28.0_f32;
    draw_framed_box(
        mesh,
        cam,
        bcx - badge_w * 0.5,
        pass_y + 12.0,
        badge_w,
        badge_h,
        2.0,
        ARENA_INK_OUTLINE,
        HUD_PASSIVE_BG,
    );
    mesh.push_screen_text_centered(
        cam,
        "PASSIVE",
        bcx,
        pass_y + 19.0,
        1.95,
        TEXT_DARK_CHARCOAL,
        None,
    );
    let p_px = MeshBuilder::fit_screen_text_size(&vm.boss_passive, hp_box_w - 40.0, 2.35);
    mesh.push_screen_text_centered(
        cam,
        &vm.boss_passive,
        bcx,
        pass_y + 58.0,
        p_px,
        TEXT_DARK_CHARCOAL,
        None,
    );
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn draw_intro_gauntlet_panel(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    vm: &RaidIntroViewModel,
    catalog: &std::collections::BTreeMap<String, sim_core::WeaponConfig>,
    rect: [f32; 4],
    enter: f32,
    t_secs: f32,
    time_scale: f32,
) {
    let [rx, ry, rw, rh] = rect;
    draw_parchment_card(
        mesh,
        cam,
        rx,
        ry,
        rw,
        rh,
        4.0,
        BRONZE_BORDER,
        PARCHMENT_IVORY,
        8.0,
        enter,
    );

    // 1. Full-width dark colosseum bronze header ribbon (same 54 px height as Boss panel ribbon).
    let ribbon_h = 54.0_f32;
    mesh.push_screen_rect(cam, rx, ry, rw, ribbon_h, BG_SANDSTONE_DARK);
    mesh.push_screen_rect(cam, rx, ry, rw, 5.0, with_alpha(GOLD_ACCENT, 0.22));
    mesh.push_screen_rect(cam, rx, ry + ribbon_h, rw, 4.0, GOLD_ACCENT);
    mesh.push_screen_rect(cam, rx, ry + ribbon_h + 4.0, rw, 2.0, PARCHMENT_SHADOW);

    // Gold range chip (`1V2 -> 1V4`) anchored on right of ribbon.
    let chip_w = 194.0_f32;
    let chip_h = 34.0_f32;
    let chip_x = rx + rw - 22.0 - chip_w;
    let chip_y = ry + (ribbon_h - chip_h) * 0.5;
    draw_framed_box(
        mesh,
        cam,
        chip_x,
        chip_y,
        chip_w,
        chip_h,
        2.0,
        ARENA_INK_OUTLINE,
        GOLD_ACCENT,
    );
    let range_font_px =
        MeshBuilder::fit_screen_text_size(&vm.gauntlet_range_chip, chip_w - 20.0, 2.15);
    mesh.push_screen_text_centered(
        cam,
        &vm.gauntlet_range_chip,
        chip_x + chip_w * 0.5,
        chip_y + (chip_h - range_font_px * 7.0) * 0.5,
        range_font_px,
        TEXT_DARK_CHARCOAL,
        None,
    );

    let heading_max_w = (chip_x - (rx + 26.0) - 18.0).max(120.0);
    let heading_px = MeshBuilder::fit_screen_text_size(&vm.gauntlet_heading, heading_max_w, 2.65);
    mesh.push_screen_text(
        cam,
        &vm.gauntlet_heading,
        rx + 26.0,
        ry + (ribbon_h - heading_px * 7.0) * 0.5,
        heading_px,
        TEXT_CREAM_LIGHT,
        Some(ARENA_INK_OUTLINE),
    );

    draw_card_corner_brackets(
        mesh,
        cam,
        rx + 7.0,
        ry + ribbon_h + 9.0,
        rw - 14.0,
        rh - ribbon_h - 16.0,
        13.0,
        2.5,
        BRONZE_BORDER,
    );

    // 2. Adaptive Wave Roadmap:
    //    - 1..=4 waves: single-column broadcast layout (100% preserved)
    //    - 5..=8 waves: 2-column escalating grid (W1..W_mid left, W_mid+1..W_n right)
    //    - 9..=12 waves: 2x3 primary grid (W1..W6) + Colosseum summary banner for remaining waves
    let wave_count = vm.waves.len().max(1);
    let list_top = ry + 84.0; // y = 266.0 (clear of top corner brackets)
    let list_h = rh - 108.0; // 736.0 px

    if wave_count <= 4 {
        let card_gap = 28.0_f32;
        let row_h = ((list_h - card_gap * (wave_count.saturating_sub(1) as f32))
            / (wave_count as f32))
            .max(96.0);
        let wx = rx + 28.0;
        let ww = rw - 56.0;

        let reveal_base = 0.22 * time_scale;
        let reveal_step = 0.24 * time_scale;
        let reveal_dur = (0.30 * time_scale).max(1e-3);

        for (idx, wave) in vm.waves.iter().enumerate() {
            let start_s = reveal_base + (idx as f32) * reveal_step;
            let reveal_t = ease_out_cubic(((t_secs - start_s) / reveal_dur).clamp(0.0, 1.0));
            let base_wy = list_top + (idx as f32) * (row_h + card_gap);
            let wy = base_wy + (1.0 - reveal_t) * 14.0;

            draw_intro_wave_card(mesh, cam, catalog, wave, [wx, wy, ww, row_h], reveal_t);

            if idx + 1 < wave_count {
                let conn_start = start_s + reveal_step * 0.55;
                let conn_dur = (0.18 * time_scale).max(1e-3);
                let conn_t = ease_out_cubic(((t_secs - conn_start) / conn_dur).clamp(0.0, 1.0));
                if conn_t > 0.05 {
                    draw_wave_escalation_connector(
                        mesh,
                        cam,
                        wx + ww * 0.5,
                        base_wy + row_h,
                        card_gap,
                        conn_t,
                    );
                }
            }
        }
    } else {
        let has_overflow = wave_count > 8;
        let visible_waves = if has_overflow { 6 } else { wave_count };
        let left_count = visible_waves.div_ceil(2);
        let right_count = visible_waves - left_count;
        let overflow_banner_h = if has_overflow { 70.0_f32 } else { 0.0 };
        let grid_h = list_h - overflow_banner_h - if has_overflow { 16.0 } else { 0.0 };
        let row_gap = if left_count <= 3 { 24.0_f32 } else { 16.0_f32 };
        let row_h = ((grid_h - row_gap * (left_count.saturating_sub(1) as f32))
            / (left_count as f32))
            .max(120.0);
        let col_gap = 26.0_f32;
        let pad_x = 26.0_f32;
        let col_w = (rw - pad_x * 2.0 - col_gap) * 0.5;
        let left_x = rx + pad_x;
        let right_x = left_x + col_w + col_gap;

        let reveal_base = 0.20 * time_scale;
        let reveal_step = (1.15 / (visible_waves as f32)).min(0.20) * time_scale;
        let reveal_dur = (0.28 * time_scale).max(1e-3);

        for (idx, wave) in vm.waves.iter().take(visible_waves).enumerate() {
            let (col_x, row_idx, col_len) = if idx < left_count {
                (left_x, idx, left_count)
            } else {
                (right_x, idx - left_count, right_count)
            };
            let start_s = reveal_base + (idx as f32) * reveal_step;
            let reveal_t = ease_out_cubic(((t_secs - start_s) / reveal_dur).clamp(0.0, 1.0));
            let base_wy = list_top + (row_idx as f32) * (row_h + row_gap);
            let wy = base_wy + (1.0 - reveal_t) * 14.0;

            draw_intro_wave_card_compact(
                mesh,
                cam,
                catalog,
                wave,
                [col_x, wy, col_w, row_h],
                reveal_t,
            );

            if row_idx + 1 < col_len {
                let conn_start = start_s + reveal_step * 0.55;
                let conn_dur = (0.16 * time_scale).max(1e-3);
                let conn_t = ease_out_cubic(((t_secs - conn_start) / conn_dur).clamp(0.0, 1.0));
                if conn_t > 0.05 {
                    draw_wave_escalation_connector(
                        mesh,
                        cam,
                        col_x + col_w * 0.5,
                        base_wy + row_h,
                        row_gap,
                        conn_t,
                    );
                }
            }
        }

        // Column-bridge chevron centered in the vertical gutter between Left and Right columns.
        let bridge_start = reveal_base + (left_count as f32) * reveal_step * 0.85;
        let bridge_t = ease_out_cubic(
            ((t_secs - bridge_start) / (0.22 * time_scale).max(1e-3)).clamp(0.0, 1.0),
        );
        if bridge_t > 0.05 {
            draw_column_bridge_chevron(
                mesh,
                cam,
                left_x + col_w + col_gap * 0.5,
                list_top + grid_h * 0.5,
                bridge_t,
            );
        }

        if has_overflow {
            let remaining = wave_count - visible_waves;
            let max_r = vm
                .waves
                .iter()
                .skip(visible_waves)
                .map(|w| w.raider_weapon_ids.len())
                .max()
                .unwrap_or(4);
            let banner_y = list_top + grid_h + 16.0;
            let banner_x = rx + pad_x;
            let banner_w = rw - pad_x * 2.0;
            draw_framed_box(
                mesh,
                cam,
                banner_x,
                banner_y,
                banner_w,
                overflow_banner_h,
                2.5,
                GOLD_ACCENT,
                BG_SANDSTONE_DARK,
            );
            let summary = format!(
                "+ {remaining} MORE ESCALATING WAVES  \u{2022}  WAVE {} -> WAVE {wave_count}  (UP TO 1V{max_r})",
                visible_waves + 1
            );
            let s_px = MeshBuilder::fit_screen_text_size(&summary, banner_w - 36.0, 2.25);
            mesh.push_screen_text_centered(
                cam,
                &summary,
                banner_x + banner_w * 0.5,
                banner_y + (overflow_banner_h - s_px * 7.0) * 0.5,
                s_px,
                GOLD_ACCENT,
                Some(ARENA_INK_OUTLINE),
            );
        }
    }
}

#[allow(clippy::too_many_lines)]
fn draw_intro_wave_card_compact(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    catalog: &std::collections::BTreeMap<String, sim_core::WeaponConfig>,
    wave: &RaidIntroWaveLayout,
    rect: [f32; 4],
    reveal_t: f32,
) {
    let [wx, wy, ww, row_h] = rect;
    let squad_acc = wave.squad_palette.hud;
    let squad_hi = wave.squad_palette.highlight;
    let border_col = if wave.is_final_wave {
        GOLD_ACCENT
    } else {
        squad_acc
    };
    let border_w = if wave.is_final_wave { 3.0 } else { 2.5 };

    draw_parchment_card(
        mesh,
        cam,
        wx,
        wy,
        ww,
        row_h,
        border_w,
        border_col,
        PARCHMENT_CREAM_TINT,
        5.0,
        reveal_t,
    );
    if reveal_t <= 0.05 {
        return;
    }

    let inner_x = wx + border_w;
    let inner_y = wy + border_w;
    let inner_w = (ww - border_w * 2.0).max(20.0);
    let inner_h = (row_h - border_w * 2.0).max(20.0);
    let stripe_w = 8.0_f32;
    let header_h = if row_h >= 195.0 { 40.0_f32 } else { 34.0_f32 };

    // Left inset faction accent stripe + header wash.
    mesh.push_screen_rect(cam, inner_x, inner_y, stripe_w, inner_h, squad_acc);
    mesh.push_screen_rect(
        cam,
        inner_x + stripe_w - 2.0,
        inner_y,
        2.0,
        inner_h,
        with_alpha(squad_hi, 0.42),
    );
    mesh.push_screen_rect(
        cam,
        inner_x + stripe_w,
        inner_y,
        inner_w - stripe_w,
        header_h,
        with_alpha(squad_acc, 0.12),
    );
    mesh.push_screen_rect(
        cam,
        inner_x + stripe_w,
        inner_y + header_h,
        inner_w - stripe_w,
        1.5,
        with_alpha(squad_acc, 0.35),
    );

    // Header strip: `WAVE N` + `1VK` on left, `TOTAL HP` + optional `FINAL WAVE` on right.
    let pill_h = (header_h - 10.0).clamp(22.0, 28.0);
    let pill_y = inner_y + (header_h - pill_h) * 0.5;
    let wave_pill_x = inner_x + stripe_w + 10.0;
    let wave_pill_w = 96.0_f32;
    draw_framed_box(
        mesh,
        cam,
        wave_pill_x,
        pill_y,
        wave_pill_w,
        pill_h,
        1.8,
        if wave.is_final_wave {
            GOLD_ACCENT
        } else {
            ARENA_INK_OUTLINE
        },
        BG_SANDSTONE_DARK,
    );
    let wp_px = MeshBuilder::fit_screen_text_size(&wave.wave_badge, wave_pill_w - 12.0, 1.85);
    mesh.push_screen_text_centered(
        cam,
        &wave.wave_badge,
        wave_pill_x + wave_pill_w * 0.5,
        pill_y + (pill_h - wp_px * 7.0) * 0.5,
        wp_px,
        TEXT_CREAM_LIGHT,
        None,
    );

    let fmt_pill_x = wave_pill_x + wave_pill_w + 6.0;
    let fmt_pill_w = 56.0_f32;
    draw_framed_box(
        mesh,
        cam,
        fmt_pill_x,
        pill_y,
        fmt_pill_w,
        pill_h,
        1.8,
        ARENA_INK_OUTLINE,
        squad_acc,
    );
    let fp_px = MeshBuilder::fit_screen_text_size(&wave.format_badge, fmt_pill_w - 10.0, 1.85);
    mesh.push_screen_text_centered(
        cam,
        &wave.format_badge,
        fmt_pill_x + fmt_pill_w * 0.5,
        pill_y + (pill_h - fp_px * 7.0) * 0.5,
        fp_px,
        TEXT_CREAM_LIGHT,
        Some(ARENA_INK_OUTLINE),
    );

    let mut right_cursor = wx + ww - 12.0;
    if wave.is_final_wave {
        let final_w = 112.0_f32;
        let final_x = right_cursor - final_w;
        draw_framed_box(
            mesh,
            cam,
            final_x,
            pill_y,
            final_w,
            pill_h,
            1.8,
            GOLD_ACCENT,
            BADGE_ELIM_RED,
        );
        let badge_font_px = MeshBuilder::fit_screen_text_size("FINAL WAVE", final_w - 12.0, 1.6);
        mesh.push_screen_text_centered(
            cam,
            "FINAL WAVE",
            final_x + final_w * 0.5,
            pill_y + (pill_h - badge_font_px * 7.0) * 0.5,
            badge_font_px,
            TEXT_CREAM_LIGHT,
            Some(ARENA_INK_OUTLINE),
        );
        right_cursor = final_x - 6.0;
    }

    let hp_pill_w = if wave.is_final_wave {
        126.0_f32
    } else {
        148.0_f32
    };
    let hp_pill_x = right_cursor - hp_pill_w;
    draw_framed_box(
        mesh,
        cam,
        hp_pill_x,
        pill_y,
        hp_pill_w,
        pill_h,
        1.8,
        squad_acc,
        BG_SANDSTONE_DARK,
    );
    let hp_px = MeshBuilder::fit_screen_text_size(&wave.total_hp_label, hp_pill_w - 12.0, 1.65);
    mesh.push_screen_text_centered(
        cam,
        &wave.total_hp_label,
        hp_pill_x + hp_pill_w * 0.5,
        pill_y + (pill_h - hp_px * 7.0) * 0.5,
        hp_px,
        TEXT_CREAM_LIGHT,
        None,
    );

    // Body: Top horizontal weapon medallion row + Bottom crisp grouped roster lines.
    let body_x = inner_x + stripe_w + 12.0;
    let body_w = (wx + ww - 14.0 - body_x).max(120.0);
    let body_top = inner_y + header_h + 4.0;
    let body_h = (inner_h - header_h - 6.0).max(56.0);

    let icon_row_h = (body_h * 0.44).clamp(40.0, 62.0);
    let icon_cy = body_top + icon_row_h * 0.5 + 2.0;
    let med_r = (icon_row_h * 0.36).clamp(14.5, 21.0);
    let outer_r = med_r + 4.5;

    // Show all individual medallions up to 5 fighters; for 6..=8 group duplicates with ×N badges.
    let display_icons: Vec<(String, usize)> = if wave.raider_weapon_ids.len() <= 5 {
        wave.raider_weapon_ids
            .iter()
            .map(|id| (id.clone(), 1))
            .collect()
    } else {
        let names: Vec<String> = wave
            .raider_weapon_ids
            .iter()
            .map(|id| weapon_display_name(catalog, id).to_ascii_uppercase())
            .collect();
        format_raider_grouped_entries(&wave.raider_weapon_ids, &names)
            .into_iter()
            .take(5)
            .map(|(wid, cnt, _)| (wid, cnt))
            .collect()
    };

    let icon_count = display_icons.len().max(1);
    let max_pitch = outer_r * 2.0 + 12.0;
    let pitch = if icon_count > 1 {
        ((body_w - outer_r * 2.0) / ((icon_count - 1) as f32)).min(max_pitch)
    } else {
        0.0
    };
    let icons_total_w = outer_r * 2.0 + pitch * (icon_count.saturating_sub(1) as f32);
    let icons_start_x = body_x + (body_w - icons_total_w) * 0.5 + outer_r;

    for (ri, (rid, badge_cnt)) in display_icons.iter().enumerate() {
        let icx = icons_start_x + (ri as f32) * pitch;
        let r_arch = weapon_archetype(catalog, rid);
        draw_mini_squad_octagon_icon(
            mesh,
            cam,
            [icx, icon_cy],
            med_r,
            r_arch,
            squad_acc,
            squad_hi,
        );
        if *badge_cnt > 1 {
            let b_txt = format!("\u{00D7}{badge_cnt}");
            let bw = 24.0_f32;
            let bh = 16.0_f32;
            let bx = icx + med_r - bw * 0.55;
            let by = icon_cy + med_r - bh * 0.65;
            draw_framed_box(
                mesh,
                cam,
                bx,
                by,
                bw,
                bh,
                1.5,
                GOLD_ACCENT,
                BG_SANDSTONE_DARK,
            );
            mesh.push_screen_text_centered(
                cam,
                &b_txt,
                bx + bw * 0.5,
                by + 3.0,
                1.35,
                GOLD_ACCENT,
                None,
            );
        }
    }

    // Subtle divider between icons and wrapped roster lines.
    let div_y = body_top + icon_row_h + 6.0;
    mesh.push_screen_rect(
        cam,
        body_x + 12.0,
        div_y,
        body_w - 24.0,
        1.2,
        with_alpha(BRONZE_BORDER, 0.35),
    );

    let text_top = div_y + 6.0;
    let text_avail_h = (inner_y + inner_h - 6.0 - text_top).max(24.0);
    if !wave.roster_lines.is_empty() {
        let line_count = wave.roster_lines.len();
        let max_px = match line_count {
            1 => 2.35_f32,
            2 => 2.05_f32,
            _ => 1.80_f32,
        };
        let line_gap = if line_count <= 2 { 10.0_f32 } else { 7.0_f32 };
        let h_cap_px = ((text_avail_h - line_gap * ((line_count - 1) as f32))
            / ((line_count as f32) * 7.0))
            .clamp(1.25, max_px);
        let font_px = wave
            .roster_lines
            .iter()
            .map(|line| MeshBuilder::fit_screen_text_size(line, body_w - 10.0, h_cap_px))
            .fold(h_cap_px, f32::min);
        let line_h = font_px * 7.0;
        let block_h = (line_count as f32) * line_h + ((line_count - 1) as f32) * line_gap;
        let start_y = text_top + (text_avail_h - block_h) * 0.5;
        let cx = body_x + body_w * 0.5;
        for (li, line) in wave.roster_lines.iter().enumerate() {
            let ly = start_y + (li as f32) * (line_h + line_gap);
            mesh.push_screen_text_centered(cam, line, cx, ly, font_px, TEXT_DARK_CHARCOAL, None);
        }
    }
}

fn draw_column_bridge_chevron(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    cx: f32,
    cy: f32,
    reveal_t: f32,
) {
    let alpha = reveal_t.clamp(0.0, 1.0);
    // Subtle vertical divider rail + rightward gold chevron showing left -> right progression.
    mesh.push_screen_rect(
        cam,
        cx - 1.0,
        cy - 180.0,
        2.0,
        150.0,
        with_alpha(BRONZE_BORDER, 0.32 * alpha),
    );
    mesh.push_screen_rect(
        cam,
        cx - 1.0,
        cy + 30.0,
        2.0,
        150.0,
        with_alpha(BRONZE_BORDER, 0.32 * alpha),
    );
    let r = 11.0 * alpha;
    let o0 = mesh.push_ndc_vertex(
        cam.screen_px_to_ndc([cx - r * 0.65, cy - r]),
        with_alpha(ARENA_INK_OUTLINE, alpha),
    );
    let o1 = mesh.push_ndc_vertex(
        cam.screen_px_to_ndc([cx - r * 0.65, cy + r]),
        with_alpha(ARENA_INK_OUTLINE, alpha),
    );
    let o2 = mesh.push_ndc_vertex(
        cam.screen_px_to_ndc([cx + r * 0.85, cy]),
        with_alpha(ARENA_INK_OUTLINE, alpha),
    );
    mesh.push_triangle(o0, o1, o2);

    let ir = 7.5 * alpha;
    let i0 = mesh.push_ndc_vertex(
        cam.screen_px_to_ndc([cx - ir * 0.55, cy - ir]),
        with_alpha(GOLD_ACCENT, alpha),
    );
    let i1 = mesh.push_ndc_vertex(
        cam.screen_px_to_ndc([cx - ir * 0.55, cy + ir]),
        with_alpha(GOLD_ACCENT, alpha),
    );
    let i2 = mesh.push_ndc_vertex(
        cam.screen_px_to_ndc([cx + ir * 0.75, cy]),
        with_alpha(GOLD_ACCENT, alpha),
    );
    mesh.push_triangle(i0, i1, i2);
}

#[allow(clippy::too_many_lines)]
fn draw_intro_wave_card(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    catalog: &std::collections::BTreeMap<String, sim_core::WeaponConfig>,
    wave: &RaidIntroWaveLayout,
    rect: [f32; 4],
    reveal_t: f32,
) {
    let [wx, wy, ww, row_h] = rect;
    let squad_acc = wave.squad_palette.hud;
    let squad_hi = wave.squad_palette.highlight;
    let border_col = if wave.is_final_wave {
        GOLD_ACCENT
    } else {
        squad_acc
    };
    let border_w = if wave.is_final_wave { 3.0 } else { 2.5 };

    draw_parchment_card(
        mesh,
        cam,
        wx,
        wy,
        ww,
        row_h,
        border_w,
        border_col,
        PARCHMENT_CREAM_TINT,
        5.0,
        reveal_t,
    );
    if reveal_t <= 0.05 {
        return;
    }

    // 1. Left squad color accent ribbon (`10 px`) inset cleanly inside the card frame + soft header wash.
    let inner_x = wx + border_w;
    let inner_y = wy + border_w;
    let inner_w = (ww - border_w * 2.0).max(20.0);
    let inner_h = (row_h - border_w * 2.0).max(20.0);
    let stripe_w = 10.0_f32;
    let header_h = (inner_h * 0.305).clamp(40.0, 48.0);
    mesh.push_screen_rect(cam, inner_x, inner_y, stripe_w, inner_h, squad_acc);
    mesh.push_screen_rect(
        cam,
        inner_x + stripe_w - 2.5,
        inner_y,
        2.5,
        inner_h,
        with_alpha(squad_hi, 0.42),
    );
    mesh.push_screen_rect(
        cam,
        inner_x + stripe_w,
        inner_y,
        inner_w - stripe_w,
        header_h,
        with_alpha(squad_acc, 0.11),
    );
    mesh.push_screen_rect(
        cam,
        inner_x + stripe_w,
        inner_y + header_h,
        inner_w - stripe_w,
        1.5,
        with_alpha(squad_acc, 0.35),
    );

    // 2. Wave Header Strip: left `WAVE N` + squad-colored `1VK`, right `TOTAL HP` + optional `FINAL WAVE`.
    let pill_h = (header_h - 14.0).clamp(26.0, 32.0);
    let pill_y = inner_y + (header_h - pill_h) * 0.5;

    let wave_pill_x = inner_x + stripe_w + 14.0;
    let wave_pill_w = 124.0_f32;
    draw_framed_box(
        mesh,
        cam,
        wave_pill_x,
        pill_y,
        wave_pill_w,
        pill_h,
        2.0,
        if wave.is_final_wave {
            GOLD_ACCENT
        } else {
            ARENA_INK_OUTLINE
        },
        BG_SANDSTONE_DARK,
    );
    let wp_px = MeshBuilder::fit_screen_text_size(&wave.wave_badge, wave_pill_w - 16.0, 2.1);
    mesh.push_screen_text_centered(
        cam,
        &wave.wave_badge,
        wave_pill_x + wave_pill_w * 0.5,
        pill_y + (pill_h - wp_px * 7.0) * 0.5,
        wp_px,
        TEXT_CREAM_LIGHT,
        None,
    );

    let fmt_pill_x = wave_pill_x + wave_pill_w + 10.0;
    let fmt_pill_w = 78.0_f32;
    draw_framed_box(
        mesh,
        cam,
        fmt_pill_x,
        pill_y,
        fmt_pill_w,
        pill_h,
        2.0,
        ARENA_INK_OUTLINE,
        squad_acc,
    );
    let fp_px = MeshBuilder::fit_screen_text_size(&wave.format_badge, fmt_pill_w - 14.0, 2.15);
    mesh.push_screen_text_centered(
        cam,
        &wave.format_badge,
        fmt_pill_x + fmt_pill_w * 0.5,
        pill_y + (pill_h - fp_px * 7.0) * 0.5,
        fp_px,
        TEXT_CREAM_LIGHT,
        Some(ARENA_INK_OUTLINE),
    );
    let left_end_x = fmt_pill_x + fmt_pill_w;

    // Right-aligned pills: optional `FINAL WAVE` badge (far right) + `TOTAL {sum} HP` pill.
    let mut right_cursor = wx + ww - 18.0;
    if wave.is_final_wave {
        let final_w = 166.0_f32;
        let final_x = right_cursor - final_w;
        draw_framed_box(
            mesh,
            cam,
            final_x,
            pill_y,
            final_w,
            pill_h,
            2.0,
            GOLD_ACCENT,
            BADGE_ELIM_RED,
        );
        let final_badge_px = MeshBuilder::fit_screen_text_size("FINAL WAVE", final_w - 18.0, 1.95);
        mesh.push_screen_text_centered(
            cam,
            "FINAL WAVE",
            final_x + final_w * 0.5,
            pill_y + (pill_h - final_badge_px * 7.0) * 0.5,
            final_badge_px,
            TEXT_CREAM_LIGHT,
            Some(ARENA_INK_OUTLINE),
        );
        right_cursor = final_x - 10.0;
    }

    let hp_pill_w = 186.0_f32;
    let hp_pill_x = right_cursor - hp_pill_w;
    draw_framed_box(
        mesh,
        cam,
        hp_pill_x,
        pill_y,
        hp_pill_w,
        pill_h,
        2.0,
        squad_acc,
        BG_SANDSTONE_DARK,
    );
    let hp_px = MeshBuilder::fit_screen_text_size(&wave.total_hp_label, hp_pill_w - 18.0, 1.95);
    mesh.push_screen_text_centered(
        cam,
        &wave.total_hp_label,
        hp_pill_x + hp_pill_w * 0.5,
        pill_y + (pill_h - hp_px * 7.0) * 0.5,
        hp_px,
        TEXT_CREAM_LIGHT,
        None,
    );

    // Compact swarm count + scale summary (`2 RAIDERS • 0.85X`) if space between pills is comfortable.
    let meta_avail_w = hp_pill_x - left_end_x - 32.0;
    if meta_avail_w >= 140.0 {
        let meta_px = MeshBuilder::fit_screen_text_size(&wave.swarm_meta_label, meta_avail_w, 1.85);
        let meta_w = MeshBuilder::screen_text_width(&wave.swarm_meta_label, meta_px);
        mesh.push_screen_text(
            cam,
            &wave.swarm_meta_label,
            hp_pill_x - 16.0 - meta_w,
            inner_y + (header_h - meta_px * 7.0) * 0.5,
            meta_px,
            BRONZE_BORDER,
            None,
        );
    }

    // 3. Wave Body: Mini-octagon weapon medallions with bold squad rings + 1- or 2-row crisp roster.
    let body_top = inner_y + header_h + 2.0;
    let body_h = (inner_h - header_h - 2.0).max(40.0);
    let body_cy = body_top + body_h * 0.5;

    let med_r = (body_h * 0.255).clamp(18.0, 27.5);
    let outer_r = med_r + 5.0;
    let icon_gap = 10.0_f32;
    let pitch = outer_r * 2.0 + icon_gap;
    let icons_start_x = inner_x + stripe_w + 18.0;

    for (ri, rid) in wave.raider_weapon_ids.iter().enumerate() {
        let icx = icons_start_x + outer_r + (ri as f32) * pitch;
        let r_arch = weapon_archetype(catalog, rid);
        draw_mini_squad_octagon_icon(
            mesh,
            cam,
            [icx, body_cy],
            med_r,
            r_arch,
            squad_acc,
            squad_hi,
        );
    }

    let icons_end_x = if wave.raider_weapon_ids.is_empty() {
        icons_start_x
    } else {
        icons_start_x + (wave.raider_weapon_ids.len() as f32) * pitch - icon_gap
    };
    let sep_x = icons_end_x + 14.0;
    let sep_h = (body_h * 0.54).clamp(28.0, 56.0);
    mesh.push_screen_rect(
        cam,
        sep_x,
        body_cy - sep_h * 0.5,
        1.5,
        sep_h,
        with_alpha(BRONZE_BORDER, 0.42),
    );

    let text_x = sep_x + 16.0;
    let text_w = (wx + ww - 22.0 - text_x).max(120.0);
    if !wave.roster_lines.is_empty() {
        let line_count = wave.roster_lines.len();
        let max_px = if line_count == 1 { 2.75_f32 } else { 2.65_f32 };
        let font_px = wave
            .roster_lines
            .iter()
            .map(|line| MeshBuilder::fit_screen_text_size(line, text_w, max_px))
            .fold(max_px, f32::min);
        let line_h = font_px * 7.0;
        let line_gap = if line_count > 1 { 14.0_f32 } else { 0.0 };
        let block_h = (line_count as f32) * line_h + ((line_count - 1) as f32) * line_gap;
        let top_y = body_cy - block_h * 0.5;
        for (li, line) in wave.roster_lines.iter().enumerate() {
            let ly = top_y + (li as f32) * (line_h + line_gap);
            mesh.push_screen_text(cam, line, text_x, ly, font_px, TEXT_DARK_CHARCOAL, None);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_mini_squad_octagon_icon(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    center: [f32; 2],
    radius: f32,
    archetype: sim_core::WeaponArchetype,
    squad_acc: LinearColor,
    squad_hi: LinearColor,
) {
    // Bold squad-colored octagonal ring around a crisp stone-inlaid weapon medallion.
    mesh.push_screen_polygon(
        cam,
        [center[0] + 2.0, center[1] + 2.5],
        radius + 5.0,
        8,
        FRAC_PI_8,
        with_alpha(PARCHMENT_SHADOW, 0.45),
    );
    mesh.push_screen_polygon(cam, center, radius + 5.0, 8, FRAC_PI_8, ARENA_INK_OUTLINE);
    mesh.push_screen_polygon(cam, center, radius + 3.5, 8, FRAC_PI_8, squad_acc);
    mesh.push_screen_polygon(cam, center, radius + 1.0, 8, FRAC_PI_8, squad_hi);
    mesh.push_screen_polygon(cam, center, radius - 1.5, 8, FRAC_PI_8, ARENA_STONE_BASE);
    mesh.push_screen_polygon(cam, center, radius - 4.5, 8, FRAC_PI_8, BG_SANDSTONE_DARK);
    mesh.push_screen_oriented_rect(
        cam,
        center,
        radius * 0.42,
        radius * 0.42,
        FRAC_PI_4,
        with_alpha(squad_acc, 0.30),
    );
    let icon_s = radius * 1.48;
    mesh.push_weapon_icon_badge(
        cam,
        center[0] - icon_s * 0.5,
        center[1] - icon_s * 0.5,
        icon_s,
        archetype,
        squad_hi,
        false,
    );
}

fn draw_wave_escalation_connector(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    cx: f32,
    gap_top: f32,
    gap_h: f32,
    reveal_t: f32,
) {
    let alpha = reveal_t.clamp(0.0, 1.0);
    // Start below the 5 px drop shadow of the wave card above.
    let stem_top = gap_top + 6.0;
    let avail_h = (gap_h - 9.0).max(10.0);
    let stem_h = (avail_h * 0.52 * alpha).max(2.0);
    let tip_y = (stem_top + avail_h * alpha).min(gap_top + gap_h - 3.0);
    let head_y = (tip_y - 9.5 * alpha).max(stem_top);

    // Subtle flanking bronze ticks framing the vertical gauntlet step.
    let mid_y = stem_top + avail_h * 0.45;
    mesh.push_screen_rect(
        cam,
        cx - 46.0,
        mid_y - 1.0,
        24.0,
        2.0,
        with_alpha(BRONZE_BORDER, 0.42 * alpha),
    );
    mesh.push_screen_rect(
        cam,
        cx + 22.0,
        mid_y - 1.0,
        24.0,
        2.0,
        with_alpha(BRONZE_BORDER, 0.42 * alpha),
    );

    // Ink-outlined forged gold vertical stem.
    mesh.push_screen_rect(
        cam,
        cx - 3.0,
        stem_top,
        6.0,
        stem_h,
        with_alpha(ARENA_INK_OUTLINE, alpha),
    );
    mesh.push_screen_rect(
        cam,
        cx - 1.5,
        stem_top + 1.0,
        3.0,
        (stem_h - 1.0).max(1.0),
        with_alpha(GOLD_ACCENT, alpha),
    );

    // Downward arrowhead chevron (outer ink + inner gold triangle).
    let half_w_out = 9.5 * alpha;
    let half_w_in = 6.5 * alpha;
    let o0 = mesh.push_ndc_vertex(
        cam.screen_px_to_ndc([cx - half_w_out, head_y]),
        with_alpha(ARENA_INK_OUTLINE, alpha),
    );
    let o1 = mesh.push_ndc_vertex(
        cam.screen_px_to_ndc([cx + half_w_out, head_y]),
        with_alpha(ARENA_INK_OUTLINE, alpha),
    );
    let o2 = mesh.push_ndc_vertex(
        cam.screen_px_to_ndc([cx, tip_y + 1.5]),
        with_alpha(ARENA_INK_OUTLINE, alpha),
    );
    mesh.push_triangle(o0, o1, o2);

    let i0 = mesh.push_ndc_vertex(
        cam.screen_px_to_ndc([cx - half_w_in, head_y + 1.5]),
        with_alpha(GOLD_ACCENT, alpha),
    );
    let i1 = mesh.push_ndc_vertex(
        cam.screen_px_to_ndc([cx + half_w_in, head_y + 1.5]),
        with_alpha(GOLD_ACCENT, alpha),
    );
    let i2 = mesh.push_ndc_vertex(
        cam.screen_px_to_ndc([cx, tip_y - 0.5]),
        with_alpha(GOLD_ACCENT, alpha),
    );
    mesh.push_triangle(i0, i1, i2);
}

// ============================================================================
// 2. RaidSpotlightScene (`3.0 s` auto-extend)
// ============================================================================

/// Builds the 16:9 broadcast-grade `RaidSpotlightScene` frame:
/// ornate double-bordered header, Champion Raid Boss panel on left (crimson ribbon, rotating
/// sunburst, double-beveled octagon, vector crown, animated `ENTERING HP` bar with Enrage P2
/// marker, 3 stat chips, framed passive panel), central pillar + 3-layer `VS` medallion with
/// format pill & Total HP pool readout, and squad-colored Raider Squad panel on right (`1v2`/`1v3`/`1v4`).
pub fn build_raid_spotlight_scene_mesh(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    spec: &RaidSpotlightSceneSpec<'_>,
    frame_idx: u64,
    total_frames: u64,
) {
    let w = cam.width_px;
    let catalog = weapon_catalog_map();
    let Some(wave) = spec.config.waves.get(spec.wave_index) else {
        draw_sandstone_backdrop(mesh, cam);
        return;
    };

    // Deterministic entrance timing: smooth 0.34 s slide-in, VS scale-pop, slow sunburst rotation,
    // and animated HP bar fill (compressed proportionally on short test renders so final frames settle).
    let dur_secs = (total_frames.max(1) as f32) / 60.0;
    let t_secs = (frame_idx as f32) / 60.0;
    let slide_dur = 0.34_f32.min(dur_secs * 0.40).max(1e-3);
    let enter = ease_out_cubic((t_secs / slide_dur).clamp(0.0, 1.0));
    let vs_start = 0.10_f32.min(dur_secs * 0.15);
    let vs_dur = 0.28_f32.min(dur_secs * 0.35).max(1e-3);
    let vs_t = ease_out_cubic(((t_secs - vs_start) / vs_dur).clamp(0.0, 1.0));
    let hp_start = 0.14_f32.min(dur_secs * 0.18);
    let hp_dur = 0.62_f32.min(dur_secs * 0.55).max(1e-3);
    let hp_anim = ease_out_cubic(((t_secs - hp_start) / hp_dur).clamp(0.0, 1.0));
    let sunburst_rot = (frame_idx as f32) * 0.005;

    let total_waves = spec.config.waves.len().max(1);
    let wave_num = spec.wave_index.saturating_add(1);
    let r_count = wave.raider_weapon_ids.len().max(1);
    let wave_tag = if total_waves > 1 && wave_num == total_waves {
        format!("1V{r_count} FINAL WAVE")
    } else {
        format!("1V{r_count} BOSS RAID")
    };
    let mode_tag = match spec.config.carry_over {
        RaidCarryOverMode::Survival { .. } => "SURVIVAL MODE",
        RaidCarryOverMode::ResetPerWave => "RESET PER WAVE",
    };
    let subtitle = format!("WAVE {wave_num} OF {total_waves}  |  {wave_tag}  |  {mode_tag}");

    draw_sandstone_backdrop(mesh, cam);
    let display_title =
        crate::clean_display_title(&spec.config.title, "CHAMPION BOSS RAID").to_ascii_uppercase();
    draw_spotlight_broadcast_header(mesh, cam, &display_title, &subtitle);

    let boss_ov = spec
        .config
        .effective_boss_overrides_for_wave(spec.wave_index);
    let raider_ov = spec
        .config
        .effective_raider_overrides_for_wave(spec.wave_index);
    let raider_scale = raider_ov.effective_size_scale();
    let raider_hps: Vec<f32> = wave
        .raider_weapon_ids
        .iter()
        .map(|rid| {
            let base_hp = catalog.get(rid).map_or(200.0, |cfg| cfg.base_hp);
            compute_fighter_effective_hp(base_hp, &raider_ov)
        })
        .collect();
    let squad_total_hp: f32 = raider_hps.iter().sum();

    let boss_display_enter_hp = if spec.boss_hp_start > 0.0 {
        spec.boss_hp_start.ceil()
    } else {
        0.0
    };

    // Main horizontal layout: 76 | 740 Boss | 288 VS Corridor | 740 Raider Squad | 76 = 1920 px.
    let card_y = 182.0_f32;
    let card_h = 844.0_f32;
    let panel_w = 740.0_f32;
    let slide_px = (1.0 - enter) * 140.0;
    let lx = 76.0 - slide_px;
    let rx = w - 76.0 - panel_w + slide_px;

    // 1. Center vertical bronze-gold pillar + format pill + 3-layer VS medallion + HP pool box.
    draw_spotlight_center_corridor(
        mesh,
        cam,
        w * 0.5,
        card_y,
        card_h,
        r_count,
        boss_display_enter_hp,
        squad_total_hp,
        vs_t,
    );

    // 2. Left Panel: Champion Raid Boss broadcast card.
    draw_spotlight_boss_panel(
        mesh,
        cam,
        spec,
        catalog,
        &boss_ov,
        [lx, card_y, panel_w, card_h],
        enter,
        hp_anim,
        sunburst_rot,
    );

    // 3. Right Panel: Raider Squad card with uniform faction palette & per-fighter stat strips.
    let squad_pal = raid_wave_raider_palette_for_wave(catalog, &spec.config.boss_weapon_id, wave);
    draw_spotlight_raider_squad_panel(
        mesh,
        cam,
        catalog,
        &wave.raider_weapon_ids,
        &raider_hps,
        raider_scale,
        squad_total_hp,
        squad_pal,
        [rx, card_y, panel_w, card_h],
        enter,
    );
}

fn draw_spotlight_broadcast_header(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    title: &str,
    subtitle: &str,
) {
    let w = cam.width_px;
    let hx = 120.0_f32;
    let hy = 36.0_f32;
    let hw = w - 240.0;
    let hh = 120.0_f32;

    // Drop shadow + outer gold border + dark sandstone body.
    mesh.push_screen_rect(
        cam,
        hx - 4.0 + 5.0,
        hy - 4.0 + 6.0,
        hw + 8.0,
        hh + 8.0,
        with_alpha(PARCHMENT_SHADOW, 0.85),
    );
    draw_framed_box(
        mesh,
        cam,
        hx,
        hy,
        hw,
        hh,
        4.0,
        GOLD_ACCENT,
        BG_SANDSTONE_DARK,
    );
    // Double inner bronze border rule + bold corner brackets + flanking diamond studs.
    let ix = hx + 9.0;
    let iy = hy + 9.0;
    let iw = hw - 18.0;
    let ih = hh - 18.0;
    mesh.push_screen_rect(cam, ix, iy, iw, 2.0, BRONZE_BORDER);
    mesh.push_screen_rect(cam, ix, iy + ih - 2.0, iw, 2.0, BRONZE_BORDER);
    mesh.push_screen_rect(cam, ix, iy, 2.0, ih, BRONZE_BORDER);
    mesh.push_screen_rect(cam, ix + iw - 2.0, iy, 2.0, ih, BRONZE_BORDER);
    draw_card_corner_brackets(mesh, cam, ix, iy, iw, ih, 22.0, 3.5, GOLD_ACCENT);

    let mid_y = hy + hh * 0.5;
    mesh.push_screen_oriented_rect(cam, [hx + 28.0, mid_y], 6.5, 6.5, FRAC_PI_4, GOLD_ACCENT);
    mesh.push_screen_oriented_rect(
        cam,
        [hx + hw - 28.0, mid_y],
        6.5,
        6.5,
        FRAC_PI_4,
        GOLD_ACCENT,
    );

    let title_px = MeshBuilder::fit_screen_text_size(title, hw - 110.0, 4.6);
    mesh.push_screen_text_centered(
        cam,
        title,
        w * 0.5,
        hy + 18.0,
        title_px,
        GOLD_ACCENT,
        Some(PARCHMENT_SHADOW),
    );

    // Subtle divider rule with center gold diamond between title and match context subtitle.
    let rule_y = hy + 64.0;
    let rule_w = hw - 220.0;
    mesh.push_screen_rect(
        cam,
        (w - rule_w) * 0.5,
        rule_y,
        rule_w,
        1.5,
        with_alpha(BRONZE_BORDER, 0.80),
    );
    mesh.push_screen_oriented_rect(
        cam,
        [w * 0.5, rule_y + 0.75],
        5.0,
        5.0,
        FRAC_PI_4,
        GOLD_ACCENT,
    );

    let sub_px = MeshBuilder::fit_screen_text_size(subtitle, hw - 120.0, 2.5);
    mesh.push_screen_text_centered(
        cam,
        subtitle,
        w * 0.5,
        hy + 78.0,
        sub_px,
        TEXT_CREAM_LIGHT,
        Some(PARCHMENT_SHADOW),
    );
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn draw_spotlight_boss_panel(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    spec: &RaidSpotlightSceneSpec<'_>,
    catalog: &std::collections::BTreeMap<String, sim_core::WeaponConfig>,
    boss_ov: &FighterOverride,
    rect: [f32; 4],
    enter: f32,
    hp_anim: f32,
    sunburst_rot: f32,
) {
    let [lx, ly, lw, lh] = rect;
    let bcx = lx + lw * 0.5;
    let boss_id = &spec.config.boss_weapon_id;
    let boss_name = weapon_display_name(catalog, boss_id).to_ascii_uppercase();
    let boss_arch = weapon_archetype(catalog, boss_id);
    let boss_accent = weapon_accent(catalog, boss_id);

    draw_parchment_card(
        mesh,
        cam,
        lx,
        ly,
        lw,
        lh,
        4.0,
        GOLD_ACCENT,
        PARCHMENT_IVORY,
        8.0,
        enter,
    );

    // 1. Full-width crimson-bronze top header ribbon (`y = ly..=ly + 58`).
    let ribbon_h = 54.0_f32;
    mesh.push_screen_rect(cam, lx, ly, lw, ribbon_h, BADGE_ELIM_RED);
    mesh.push_screen_rect(cam, lx, ly, lw, 6.0, with_alpha(GOLD_ACCENT, 0.24));
    mesh.push_screen_rect(cam, lx, ly + ribbon_h, lw, 4.0, GOLD_ACCENT);
    mesh.push_screen_rect(cam, lx, ly + ribbon_h + 4.0, lw, 2.0, PARCHMENT_SHADOW);
    mesh.push_screen_oriented_rect(
        cam,
        [lx + 26.0, ly + ribbon_h * 0.5],
        6.0,
        6.0,
        FRAC_PI_4,
        GOLD_ACCENT,
    );
    mesh.push_screen_oriented_rect(
        cam,
        [lx + lw - 26.0, ly + ribbon_h * 0.5],
        6.0,
        6.0,
        FRAC_PI_4,
        GOLD_ACCENT,
    );
    mesh.push_screen_text_centered(
        cam,
        "CHAMPION RAID BOSS",
        bcx,
        ly + 17.0,
        2.9,
        TEXT_CREAM_LIGHT,
        Some(ARENA_INK_OUTLINE),
    );

    // Inner lower corner brackets so top ribbon stays uninterrupted.
    draw_card_corner_brackets(
        mesh,
        cam,
        lx + 8.0,
        ly + ribbon_h + 10.0,
        lw - 16.0,
        lh - ribbon_h - 18.0,
        20.0,
        3.5,
        GOLD_ACCENT,
    );

    // 2. Warm rotating sunburst + double beveled octagon frame + vector crown perched at apex.
    let emblem_center = [bcx, ly + 242.0];
    draw_geometric_sunburst(
        mesh,
        cam,
        emblem_center,
        68.0,
        182.0,
        16,
        sunburst_rot,
        with_alpha(GOLD_ACCENT, 0.28),
    );
    // Double beveled octagon frame behind the stone medallion.
    mesh.push_screen_polygon(
        cam,
        [emblem_center[0] + 4.0, emblem_center[1] + 5.0],
        122.0,
        8,
        FRAC_PI_8,
        with_alpha(PARCHMENT_SHADOW, 0.50),
    );
    mesh.push_screen_polygon(cam, emblem_center, 122.0, 8, FRAC_PI_8, PARCHMENT_SHADOW);
    mesh.push_screen_polygon(cam, emblem_center, 118.0, 8, FRAC_PI_8, GOLD_ACCENT);
    mesh.push_screen_polygon(cam, emblem_center, 111.0, 8, FRAC_PI_8, BRONZE_BORDER);
    draw_octagonal_stone_medallion(
        mesh,
        cam,
        emblem_center,
        104.0,
        boss_arch,
        boss_accent,
        false,
    );
    draw_vector_crown(mesh, cam, bcx, ly + 72.0, 126.0, 60.0);

    // 3. Boss display name + decorative rule + archetype label.
    let bname_px = MeshBuilder::fit_screen_text_size(&boss_name, lw - 64.0, 4.6);
    mesh.push_screen_text_centered(
        cam,
        &boss_name,
        bcx,
        ly + 382.0,
        bname_px,
        TEXT_DARK_CHARCOAL,
        None,
    );
    let rule_y = ly + 426.0;
    mesh.push_screen_rect(cam, bcx - 130.0, rule_y, 260.0, 2.5, GOLD_ACCENT);
    mesh.push_screen_oriented_rect(cam, [bcx, rule_y + 1.25], 5.0, 5.0, FRAC_PI_4, GOLD_ACCENT);
    mesh.push_screen_text_centered(
        cam,
        archetype_label(boss_arch),
        bcx,
        ly + 438.0,
        2.0,
        BRONZE_BORDER,
        None,
    );

    // 4. Enriched `ENTERING HP` panel with beveled bar, top sheen, and Enrage P2 threshold marker.
    let hp_box_x = lx + 38.0;
    let hp_box_w = lw - 76.0;
    let hp_box_y = ly + 474.0;
    let hp_box_h = 114.0_f32;
    draw_framed_box(
        mesh,
        cam,
        hp_box_x,
        hp_box_y,
        hp_box_w,
        hp_box_h,
        2.0,
        BRONZE_BORDER,
        PARCHMENT_CREAM_TINT,
    );

    let hp_ratio = if spec.boss_max_hp > 0.0 {
        (spec.boss_hp_start / spec.boss_max_hp).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let bar_x = hp_box_x + 20.0;
    let bar_w = hp_box_w - 40.0;
    let bar_y = hp_box_y + 44.0;
    let bar_h = 34.0_f32;

    mesh.push_screen_text(
        cam,
        "ENTERING HP",
        bar_x,
        hp_box_y + 15.0,
        2.15,
        BRONZE_BORDER,
        None,
    );
    let enter_hp_disp = if spec.boss_hp_start > 0.0 {
        spec.boss_hp_start.ceil()
    } else {
        0.0
    };
    let hp_val_txt = format!(
        "{:.0} / {:.0} ({:.0}%)",
        enter_hp_disp,
        spec.boss_max_hp.round().max(1.0),
        hp_ratio * 100.0
    );
    let hp_val_px = MeshBuilder::fit_screen_text_size(&hp_val_txt, bar_w * 0.65, 2.25);
    let hp_val_w = MeshBuilder::screen_text_width(&hp_val_txt, hp_val_px);
    mesh.push_screen_text(
        cam,
        &hp_val_txt,
        bar_x + bar_w - hp_val_w,
        hp_box_y + 14.0,
        hp_val_px,
        TEXT_DARK_CHARCOAL,
        None,
    );

    let enrage_thresh = boss_ov
        .enrage_hp_threshold
        .filter(|t| t.is_finite() && *t > 0.0 && *t < 1.0);
    draw_spotlight_boss_hp_bar(
        mesh,
        cam,
        [bar_x, bar_y, bar_w, bar_h],
        hp_ratio * hp_anim,
        enrage_thresh,
    );

    // 5. Three framed Stat Chips (`SIZE`, `PHASE 2` or `MAX HP`, `ULT CHARGE`).
    let chip_y = ly + 606.0;
    let chip_h = 84.0_f32;
    let chip_gap = 14.0_f32;
    let chip_w = (hp_box_w - chip_gap * 2.0) / 3.0;
    let boss_scale = boss_ov.effective_size_scale();
    let ult_enabled = boss_ov.ultimate_enabled.unwrap_or(spec.config.ultimates);
    let ult_gain = boss_ov.ult_gain_mult.unwrap_or(1.0);

    let (mid_label, mid_val, mid_accent) = if let Some(th) = enrage_thresh {
        (
            "PHASE 2",
            format!("<= {:.0}% HP", th * 100.0),
            BADGE_ELIM_RED,
        )
    } else {
        (
            "MAX HP",
            format!("{:.0} HP", spec.boss_max_hp.round().max(1.0)),
            GOLD_ACCENT,
        )
    };
    let ult_val = if ult_enabled {
        format!("{ult_gain:.2}X")
    } else {
        String::from("OFF")
    };
    let chips = [
        ("SIZE SCALE", format!("{boss_scale:.2}X"), GOLD_ACCENT),
        (mid_label, mid_val, mid_accent),
        ("ULT CHARGE", ult_val, BRONZE_BORDER),
    ];
    for (idx, (label, val, accent)) in chips.iter().enumerate() {
        let cx = hp_box_x + (idx as f32) * (chip_w + chip_gap);
        draw_framed_box(
            mesh,
            cam,
            cx,
            chip_y,
            chip_w,
            chip_h,
            2.0,
            BRONZE_BORDER,
            PARCHMENT_CREAM_TINT,
        );
        mesh.push_screen_rect(cam, cx, chip_y, chip_w, 5.0, *accent);
        mesh.push_screen_text_centered(
            cam,
            label,
            cx + chip_w * 0.5,
            chip_y + 16.0,
            1.75,
            BRONZE_BORDER,
            None,
        );
        let val_px = MeshBuilder::fit_screen_text_size(val, chip_w - 20.0, 2.75);
        let val_color = if idx == 1 && enrage_thresh.is_some() {
            BADGE_ELIM_RED
        } else {
            TEXT_DARK_CHARCOAL
        };
        mesh.push_screen_text_centered(
            cam,
            val,
            cx + chip_w * 0.5,
            chip_y + 44.0,
            val_px,
            val_color,
            None,
        );
    }

    // 6. Framed `PASSIVE` panel with hammered gold pill badge at bottom (`y = ly + 708..=ly + 812`).
    let pass_y = ly + 708.0;
    let pass_h = 104.0_f32;
    draw_framed_box(
        mesh,
        cam,
        hp_box_x,
        pass_y,
        hp_box_w,
        pass_h,
        2.5,
        BRONZE_BORDER,
        PARCHMENT_CREAM_TINT,
    );
    let badge_w = 148.0_f32;
    let badge_h = 28.0_f32;
    draw_framed_box(
        mesh,
        cam,
        bcx - badge_w * 0.5,
        pass_y + 12.0,
        badge_w,
        badge_h,
        2.0,
        ARENA_INK_OUTLINE,
        HUD_PASSIVE_BG,
    );
    mesh.push_screen_text_centered(
        cam,
        "PASSIVE",
        bcx,
        pass_y + 19.0,
        1.95,
        TEXT_DARK_CHARCOAL,
        None,
    );
    let p_txt = passive_description(boss_arch);
    let p_px = MeshBuilder::fit_screen_text_size(p_txt, hp_box_w - 40.0, 2.35);
    mesh.push_screen_text_centered(
        cam,
        p_txt,
        bcx,
        pass_y + 58.0,
        p_px,
        TEXT_DARK_CHARCOAL,
        None,
    );
}

fn draw_spotlight_boss_hp_bar(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    rect: [f32; 4],
    ratio: f32,
    enrage_threshold: Option<f32>,
) {
    draw_boss_beveled_hp_bar(mesh, cam, rect, ratio, ratio, enrage_threshold);
}

fn draw_boss_beveled_hp_bar(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    rect: [f32; 4],
    fill_ratio: f32,
    color_ratio: f32,
    enrage_threshold: Option<f32>,
) {
    let [x, y, w, h] = rect;
    // Outer bronze bevel + crisp dark ink well + recessed warm stone track + upper groove shadow.
    mesh.push_screen_rect(cam, x - 5.0, y - 5.0, w + 10.0, h + 10.0, BRONZE_BORDER);
    mesh.push_screen_rect(cam, x - 2.5, y - 2.5, w + 5.0, h + 5.0, ARENA_INK_OUTLINE);
    mesh.push_screen_rect(cam, x, y, w, h, HUD_TRACK_STONE);
    mesh.push_screen_rect(cam, x, y, w, 5.0, HUD_TRACK_STONE_SHADE);

    let clamped = fill_ratio.clamp(0.0, 1.0);
    let tone = color_ratio.clamp(0.0, 1.0);
    let (fill, hi): (LinearColor, LinearColor) = if tone > 0.60 {
        (BADGE_WIN_GREEN, HUD_HP_HIGHLIGHT)
    } else if tone >= 0.30 {
        (GOLD_ACCENT, HUD_HP_AMBER_HIGHLIGHT)
    } else {
        (BADGE_ELIM_RED, HUD_HP_RED_HIGHLIGHT)
    };
    let fill_w = w * clamped;
    if fill_w > 0.5 {
        mesh.push_screen_rect(cam, x, y, fill_w, h, fill);
        // Subtle top gloss strip for tactile beveled feel.
        mesh.push_screen_rect(cam, x, y, fill_w, (h * 0.24).clamp(4.0, 8.0), hi);
        // Subtle lower depth shade.
        mesh.push_screen_rect(
            cam,
            x,
            y + h - 4.0,
            fill_w,
            4.0,
            with_alpha(PARCHMENT_SHADOW, 0.25),
        );
    }

    if let Some(thresh) = enrage_threshold {
        let clamped_thresh = thresh.clamp(0.05, 0.95);
        let mx = x + w * clamped_thresh;
        // Vertical crimson-gold Enrage threshold marker + top diamond pip + crisp P2 label below.
        mesh.push_screen_rect(cam, mx - 2.5, y - 4.0, 5.0, h + 8.0, ARENA_INK_OUTLINE);
        mesh.push_screen_rect(cam, mx - 1.5, y - 3.0, 3.0, h + 6.0, BADGE_ELIM_RED);
        mesh.push_screen_rect(cam, mx - 0.5, y - 2.0, 1.2, h + 4.0, GOLD_ACCENT);
        mesh.push_screen_oriented_rect(cam, [mx, y - 5.0], 4.5, 4.5, FRAC_PI_4, GOLD_ACCENT);

        let tag = format!("P2 {:.0}%", thresh * 100.0);
        let tag_px = 1.65_f32;
        let half_tw = MeshBuilder::screen_text_width(&tag, tag_px) * 0.5;
        let label_x = mx.clamp(x + half_tw + 2.0, x + w - half_tw - 2.0);
        mesh.push_screen_text_centered(
            cam,
            &tag,
            label_x,
            y + h + 8.0,
            tag_px,
            BADGE_ELIM_RED,
            None,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_spotlight_center_corridor(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    cx: f32,
    card_y: f32,
    card_h: f32,
    raider_count: usize,
    boss_enter_hp: f32,
    squad_total_hp: f32,
    vs_t: f32,
) {
    let vs_y = card_y + card_h * 0.48; // ~587 px

    // 1. Thin vertical bronze-gold architectural pillar cleanly split around the central VS block.
    let top_y0 = card_y + 12.0;
    let top_y1 = vs_y - 166.0;
    let bot_y0 = vs_y + 174.0;
    let bot_y1 = card_y + card_h - 12.0;
    for (y0, y1) in [(top_y0, top_y1), (bot_y0, bot_y1)] {
        if y1 > y0 {
            mesh.push_screen_rect(
                cam,
                cx - 3.0,
                y0,
                6.0,
                y1 - y0,
                with_alpha(PARCHMENT_SHADOW, 0.72),
            );
            mesh.push_screen_rect(
                cam,
                cx - 1.5,
                y0,
                3.0,
                y1 - y0,
                with_alpha(GOLD_ACCENT, 0.72),
            );
        }
    }
    mesh.push_screen_oriented_rect(cam, [cx, top_y0], 6.5, 6.5, FRAC_PI_4, GOLD_ACCENT);
    mesh.push_screen_oriented_rect(cam, [cx, bot_y1], 6.5, 6.5, FRAC_PI_4, GOLD_ACCENT);

    // 2. Format pill (`1V2` / `1V3` / `1V4`) above the VS medallion.
    let pill_w = 152.0_f32;
    let pill_h = 44.0_f32;
    let pill_y = vs_y - 154.0;
    draw_parchment_card(
        mesh,
        cam,
        cx - pill_w * 0.5,
        pill_y,
        pill_w,
        pill_h,
        3.0,
        GOLD_ACCENT,
        BG_SANDSTONE_DARK,
        5.0,
        1.0,
    );
    let fmt_label = format!("1V{raider_count}");
    mesh.push_screen_text_centered(
        cam,
        &fmt_label,
        cx,
        pill_y + 10.0,
        3.4,
        GOLD_ACCENT,
        Some(ARENA_INK_OUTLINE),
    );

    // 3. Three-layer VS medallion (dark ink -> hammered gold -> crimson) + diamond crest behind it.
    draw_spotlight_vs_medallion(mesh, cam, [cx, vs_y], vs_t);

    // 4. Compact Total HP comparison box below VS medallion (`620 VS 765 HP`).
    let box_w = 248.0_f32;
    let box_h = 66.0_f32;
    let box_y = vs_y + 102.0;
    draw_parchment_card(
        mesh,
        cam,
        cx - box_w * 0.5,
        box_y,
        box_w,
        box_h,
        2.5,
        GOLD_ACCENT,
        BG_SANDSTONE_DARK,
        5.0,
        1.0,
    );
    mesh.push_screen_text_centered(
        cam,
        "TOTAL HP POOL",
        cx,
        box_y + 11.0,
        1.65,
        GOLD_ACCENT,
        None,
    );
    let hp_cmp = format!("{boss_enter_hp:.0} VS {:.0} HP", squad_total_hp.round());
    let cmp_px = MeshBuilder::fit_screen_text_size(&hp_cmp, box_w - 22.0, 2.35);
    mesh.push_screen_text_centered(
        cam,
        &hp_cmp,
        cx,
        box_y + 34.0,
        cmp_px,
        TEXT_CREAM_LIGHT,
        Some(ARENA_INK_OUTLINE),
    );
}

fn draw_spotlight_vs_medallion(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    vs_center: [f32; 2],
    vs_t: f32,
) {
    let [cx, vs_y] = vs_center;
    let pop_scale = (0.72 + 0.28 * vs_t + 0.06 * (vs_t * PI).sin()).clamp(0.65, 1.08);
    let d_outer = 68.0 * pop_scale;
    mesh.push_screen_oriented_rect(
        cam,
        [cx + 4.0, vs_y + 6.0],
        d_outer + 4.0,
        d_outer + 4.0,
        FRAC_PI_4,
        with_alpha(PARCHMENT_SHADOW, 0.72),
    );
    mesh.push_screen_oriented_rect(
        cam,
        vs_center,
        d_outer + 3.0,
        d_outer + 3.0,
        FRAC_PI_4,
        ARENA_INK_OUTLINE,
    );
    mesh.push_screen_oriented_rect(cam, vs_center, d_outer, d_outer, FRAC_PI_4, BRONZE_BORDER);
    mesh.push_screen_oriented_rect(
        cam,
        vs_center,
        d_outer - 6.0,
        d_outer - 6.0,
        FRAC_PI_4,
        GOLD_ACCENT,
    );
    mesh.push_screen_circle(
        cam,
        [cx + 4.0, vs_y + 6.0],
        74.0 * pop_scale,
        32,
        with_alpha(PARCHMENT_SHADOW, 0.68),
    );
    mesh.push_screen_circle(cam, vs_center, 74.0 * pop_scale, 32, ARENA_INK_OUTLINE);
    mesh.push_screen_circle(cam, vs_center, 67.0 * pop_scale, 32, GOLD_ACCENT);
    mesh.push_screen_ring(
        cam,
        vs_center,
        58.0 * pop_scale,
        62.0 * pop_scale,
        32,
        BRONZE_BORDER,
    );
    mesh.push_screen_circle(cam, vs_center, 58.0 * pop_scale, 32, BADGE_ELIM_RED);

    let vs_px = (5.8 * pop_scale).clamp(4.2, 6.4);
    mesh.push_screen_text_centered_layered(
        cam,
        "VS",
        cx,
        vs_y - vs_px * 3.5,
        vs_px,
        TEXT_CREAM_LIGHT,
        ARENA_INK_OUTLINE,
        GOLD_ACCENT,
    );
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn draw_spotlight_raider_squad_panel(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    catalog: &std::collections::BTreeMap<String, sim_core::WeaponConfig>,
    raider_ids: &[String],
    raider_hps: &[f32],
    raider_scale: f32,
    squad_total_hp: f32,
    squad_pal: OrbPalette,
    rect: [f32; 4],
    enter: f32,
) {
    let [rx, ry, rw, rh] = rect;
    let squad_acc = squad_pal.hud;
    let squad_hi = squad_pal.highlight;
    let r_count = raider_ids.len().max(1);

    draw_parchment_card(
        mesh,
        cam,
        rx,
        ry,
        rw,
        rh,
        4.0,
        squad_acc,
        PARCHMENT_IVORY,
        8.0,
        enter,
    );

    // 1. Full-width faction-colored Squad Header Banner (`y = ry..=ry + 58`).
    let banner_h = 54.0_f32;
    mesh.push_screen_rect(cam, rx, ry, rw, banner_h, squad_acc);
    mesh.push_screen_rect(cam, rx, ry, rw, 5.0, with_alpha(squad_hi, 0.30));
    mesh.push_screen_rect(cam, rx, ry + banner_h, rw, 4.0, GOLD_ACCENT);
    mesh.push_screen_rect(cam, rx, ry + banner_h + 4.0, rw, 2.0, PARCHMENT_SHADOW);

    let fighter_noun = if r_count == 1 { "FIGHTER" } else { "FIGHTERS" };
    let squad_title = format!("RAIDER SQUAD  \u{2022}  {r_count} {fighter_noun}");
    let title_px = MeshBuilder::fit_screen_text_size(&squad_title, rw - 250.0, 2.45);
    mesh.push_screen_text(
        cam,
        &squad_title,
        rx + 24.0,
        ry + (banner_h - title_px * 7.0) * 0.5,
        title_px,
        TEXT_CREAM_LIGHT,
        Some(ARENA_INK_OUTLINE),
    );

    // Right stat chip inside header banner: `TOTAL {sum} HP`.
    let chip_w = 194.0_f32;
    let chip_h = 34.0_f32;
    let chip_x = rx + rw - 20.0 - chip_w;
    let chip_y = ry + (banner_h - chip_h) * 0.5;
    draw_framed_box(
        mesh,
        cam,
        chip_x,
        chip_y,
        chip_w,
        chip_h,
        2.0,
        ARENA_INK_OUTLINE,
        BG_SANDSTONE_DARK,
    );
    let total_lbl = format!("TOTAL {:.0} HP", squad_total_hp.round());
    let total_px = MeshBuilder::fit_screen_text_size(&total_lbl, chip_w - 18.0, 2.0);
    mesh.push_screen_text_centered(
        cam,
        &total_lbl,
        chip_x + chip_w * 0.5,
        chip_y + (chip_h - total_px * 7.0) * 0.5,
        total_px,
        TEXT_CREAM_LIGHT,
        None,
    );

    // 2. Adaptive Raider Sub-Cards (`1`: 1x1; `2`: 1x2; `3..=4`: 2x2; `5..=6`: 2x3; `7..=8`: 2x4).
    let raw_names: Vec<String> = raider_ids
        .iter()
        .map(|rid| weapon_display_name(catalog, rid).to_ascii_uppercase())
        .collect();
    let display_labels = format_raider_individual_labels(raider_ids, &raw_names);

    let cols = if r_count <= 2 { 1 } else { 2 };
    let rows = r_count.div_ceil(cols);
    let pad_x = 26.0_f32;
    let pad_top = banner_h + if rows >= 4 { 18.0 } else { 22.0 };
    let pad_bot = if rows >= 4 { 18.0 } else { 22.0 };
    let gap = match rows {
        1..=2 => 20.0_f32,
        3 => 16.0_f32,
        _ => 12.0_f32,
    };
    let cell_w = (rw - pad_x * 2.0 - gap * ((cols - 1) as f32)) / (cols as f32);
    let cell_h = (rh - pad_top - pad_bot - gap * ((rows - 1) as f32)) / (rows as f32);
    let horizontal_cell = rows >= 4;

    for (idx, rid) in raider_ids.iter().enumerate() {
        let col = idx % cols;
        let row = idx / cols;
        // Center any lone final fighter cleanly on the bottom row for odd 2-column squads (3, 5, 7).
        let is_lone_bottom = cols == 2 && r_count % 2 == 1 && idx + 1 == r_count;
        let cx = if is_lone_bottom {
            rx + (rw - cell_w) * 0.5
        } else {
            rx + pad_x + (col as f32) * (cell_w + gap)
        };
        let cy = ry + pad_top + (row as f32) * (cell_h + gap);
        let r_arch = weapon_archetype(catalog, rid);
        let r_name = display_labels.get(idx).map_or(rid.as_str(), String::as_str);
        let r_hp = raider_hps.get(idx).copied().unwrap_or(200.0);

        draw_parchment_card(
            mesh,
            cam,
            cx,
            cy,
            cell_w,
            cell_h,
            2.5,
            squad_acc,
            PARCHMENT_CREAM_TINT,
            5.0,
            enter,
        );

        let top_ribbon_h = if horizontal_cell { 6.0_f32 } else { 7.0_f32 };
        mesh.push_screen_rect(cam, cx, cy, cell_w, top_ribbon_h, squad_acc);
        mesh.push_screen_rect(cam, cx, cy, cell_w, 2.0, with_alpha(squad_hi, 0.35));

        if horizontal_cell {
            // 7..=8 Raiders (`2x4`, ~334 x 174 px): horizontal split so medallion, #1/#2 name,
            // passive, and HP/scale pill remain crisp with generous padding.
            let body_cy = cy + top_ribbon_h + (cell_h - top_ribbon_h) * 0.5;
            let med_r = 36.0_f32;
            let med_center = [cx + 58.0, body_cy];
            mesh.push_screen_polygon(
                cam,
                med_center,
                med_r + 8.0,
                8,
                FRAC_PI_8,
                ARENA_INK_OUTLINE,
            );
            mesh.push_screen_polygon(cam, med_center, med_r + 6.5, 8, FRAC_PI_8, squad_acc);
            mesh.push_screen_polygon(cam, med_center, med_r + 3.5, 8, FRAC_PI_8, squad_hi);
            draw_octagonal_stone_medallion(mesh, cam, med_center, med_r, r_arch, squad_acc, true);

            let tx = cx + 112.0;
            let tw = (cx + cell_w - 14.0 - tx).max(100.0);
            let name_px = MeshBuilder::fit_screen_text_size(r_name, tw, 2.35);
            mesh.push_screen_text(
                cam,
                r_name,
                tx,
                cy + 24.0,
                name_px,
                TEXT_DARK_CHARCOAL,
                None,
            );

            let passive_text = passive_description(r_arch);
            let passive_px = MeshBuilder::fit_screen_text_size(passive_text, tw, 1.45);
            mesh.push_screen_text(
                cam,
                passive_text,
                tx,
                cy + 58.0,
                passive_px,
                BRONZE_BORDER,
                None,
            );

            let strip_h = 34.0_f32;
            let strip_y = cy + cell_h - strip_h - 16.0;
            draw_framed_box(
                mesh,
                cam,
                tx,
                strip_y,
                tw,
                strip_h,
                1.8,
                squad_acc,
                BG_SANDSTONE_DARK,
            );
            let stat_line = format!("{:.0} HP  \u{2022}  {raider_scale:.2}X", r_hp.round());
            let stat_px = MeshBuilder::fit_screen_text_size(&stat_line, tw - 16.0, 1.9);
            mesh.push_screen_text_centered(
                cam,
                &stat_line,
                tx + tw * 0.5,
                strip_y + (strip_h - stat_px * 7.0) * 0.5,
                stat_px,
                TEXT_CREAM_LIGHT,
                None,
            );
        } else {
            let is_three_row = rows == 3;
            mesh.push_screen_rect(
                cam,
                cx,
                cy + top_ribbon_h,
                cell_w,
                if is_three_row { 42.0 } else { 58.0 },
                with_alpha(squad_acc, 0.09),
            );

            let med_r = if r_count == 1 {
                84.0_f32
            } else if cols == 1 {
                62.0_f32
            } else if is_three_row {
                36.0_f32
            } else {
                54.0_f32
            };
            let med_top_pad = if is_three_row {
                18.0_f32
            } else if r_count == 1 {
                80.0_f32
            } else {
                36.0_f32
            };
            let med_center = [cx + cell_w * 0.5, cy + top_ribbon_h + med_r + med_top_pad];
            let rim_out = if is_three_row { 8.0_f32 } else { 10.0_f32 };
            mesh.push_screen_polygon(
                cam,
                med_center,
                med_r + rim_out,
                8,
                FRAC_PI_8,
                ARENA_INK_OUTLINE,
            );
            mesh.push_screen_polygon(
                cam,
                med_center,
                med_r + rim_out - 2.0,
                8,
                FRAC_PI_8,
                squad_acc,
            );
            mesh.push_screen_polygon(
                cam,
                med_center,
                med_r + rim_out - 5.0,
                8,
                FRAC_PI_8,
                squad_hi,
            );
            draw_octagonal_stone_medallion(mesh, cam, med_center, med_r, r_arch, squad_acc, true);

            let text_max_w = (cell_w - 30.0).max(80.0);
            let name_y = med_center[1] + med_r + if is_three_row { 14.0 } else { 22.0 };
            let name_px = MeshBuilder::fit_screen_text_size(
                r_name,
                text_max_w,
                if cols == 1 {
                    3.2
                } else if is_three_row {
                    2.4
                } else {
                    2.8
                },
            );
            mesh.push_screen_text_centered(
                cam,
                r_name,
                cx + cell_w * 0.5,
                name_y,
                name_px,
                TEXT_DARK_CHARCOAL,
                None,
            );

            let passive_text = passive_description(r_arch);
            let passive_y = name_y + if is_three_row { 24.0 } else { 34.0 };
            let passive_px = MeshBuilder::fit_screen_text_size(
                passive_text,
                text_max_w,
                if cols == 1 {
                    2.0
                } else if is_three_row {
                    1.45
                } else {
                    1.65
                },
            );
            mesh.push_screen_text_centered(
                cam,
                passive_text,
                cx + cell_w * 0.5,
                passive_y,
                passive_px,
                BRONZE_BORDER,
                None,
            );

            let strip_h = if is_three_row { 34.0_f32 } else { 42.0_f32 };
            let strip_y = cy + cell_h - strip_h - if is_three_row { 12.0 } else { 14.0 };
            let div_y = f32::midpoint(passive_y + passive_px * 7.0, strip_y);
            mesh.push_screen_rect(
                cam,
                cx + 28.0,
                div_y,
                cell_w - 56.0,
                1.5,
                with_alpha(BRONZE_BORDER, 0.38),
            );

            let strip_x = cx + 16.0;
            let strip_w = cell_w - 32.0;
            draw_framed_box(
                mesh,
                cam,
                strip_x,
                strip_y,
                strip_w,
                strip_h,
                2.0,
                squad_acc,
                BG_SANDSTONE_DARK,
            );
            let stat_line = format!("{:.0} HP  \u{2022}  {raider_scale:.2}X", r_hp.round());
            let stat_px = MeshBuilder::fit_screen_text_size(
                &stat_line,
                strip_w - 20.0,
                if is_three_row { 1.95 } else { 2.25 },
            );
            mesh.push_screen_text_centered(
                cam,
                &stat_line,
                cx + cell_w * 0.5,
                strip_y + (strip_h - stat_px * 7.0) * 0.5,
                stat_px,
                TEXT_CREAM_LIGHT,
                None,
            );
        }
    }
}

fn compute_fighter_effective_hp(base_hp: f32, ov: &FighterOverride) -> f32 {
    let s = ov.effective_size_scale();
    let role_hp_mult = ov.role_hp_mult.unwrap_or(1.0);
    if (s - 1.0).abs() <= f32::EPSILON && (role_hp_mult - 1.0).abs() <= f32::EPSILON {
        base_hp
    } else if (s - 1.0).abs() <= f32::EPSILON {
        base_hp * role_hp_mult
    } else {
        let alpha = ov.hp_size_alpha.unwrap_or(DEFAULT_HP_SIZE_ALPHA);
        let scaled = if alpha.abs() <= f32::EPSILON {
            base_hp
        } else {
            base_hp * s.powf(alpha)
        };
        if (role_hp_mult - 1.0).abs() <= f32::EPSILON {
            scaled
        } else {
            scaled * role_hp_mult
        }
    }
}

fn raid_wave_raider_palette_for_wave(
    catalog: &std::collections::BTreeMap<String, sim_core::WeaponConfig>,
    boss_weapon_id: &str,
    wave: &RaidWaveConfig,
) -> OrbPalette {
    let boss_hex = catalog
        .get(boss_weapon_id)
        .map_or("#C25B3E", |w| w.color_hex.as_str());
    let boss_pal = orb_palette_for_weapon(boss_weapon_id, boss_hex);
    raider_squad_palette_for_boss_with_override(
        wave.raider_weapon_ids.len().max(1),
        boss_pal,
        wave.squad_color_override.as_deref(),
    )
}

// ============================================================================
// 3. RaidTransitionScene (`3.8 s`)
// ============================================================================

/// Builds the 16:9 `RaidTransitionScene` frame: `WAVE X CLEARED`, 4-wave stepper, animated
/// Survival `HP CARRIED: X -> Y (+HEAL)` bar, and `UP NEXT: WAVE X+1` preview.
#[allow(clippy::too_many_lines)]
pub fn build_raid_transition_scene_mesh(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    spec: &RaidTransitionSceneSpec<'_>,
    frame_idx: u64,
    total_frames: u64,
) {
    let w = cam.width_px;
    let catalog = weapon_catalog_map();
    let p = frame_progress(frame_idx, total_frames);
    let heal_anim = ease_out_cubic(((p - 0.18) / 0.48).clamp(0.0, 1.0));
    let wave_num = spec.completed_wave_index.saturating_add(1);
    let total_waves = spec.config.waves.len().max(1);

    draw_sandstone_backdrop(mesh, cam);
    let display_title =
        crate::clean_display_title(&spec.config.title, "CHAMPION BOSS RAID").to_ascii_uppercase();
    draw_raid_header_plaque(
        mesh,
        cam,
        &format!("WAVE {wave_num} CLEARED!"),
        &display_title,
    );

    // 1. Dynamic 1..=12 Wave Stepper Bar (`y = 192..=284`, strictly inside `x = 80..=1840`).
    let step_y = 192.0_f32;
    let step_h = 92.0_f32;
    let max_stepper_w = w - 160.0;
    let step_gap = match total_waves {
        1..=4 => 28.0_f32,
        5..=8 => 14.0_f32,
        _ => 8.0_f32,
    };
    let step_w = ((max_stepper_w - step_gap * ((total_waves.saturating_sub(1)) as f32))
        / (total_waves as f32))
        .min(340.0);
    let total_step_w =
        step_w * (total_waves as f32) + step_gap * ((total_waves.saturating_sub(1)) as f32);
    let step_start_x = (w - total_step_w) * 0.5;
    let compact_nodes = total_waves > 8;

    for idx in 0..total_waves {
        let sx = step_start_x + (idx as f32) * (step_w + step_gap);
        let is_done = idx <= spec.completed_wave_index;
        let is_next = idx == spec.completed_wave_index.saturating_add(1);
        let (border, fill, status) = if is_done {
            (
                BADGE_WIN_GREEN,
                PARCHMENT_IVORY,
                if compact_nodes { "CLEAR" } else { "CLEARED" },
            )
        } else if is_next {
            (
                GOLD_ACCENT,
                PARCHMENT_IVORY,
                if compact_nodes { "NEXT" } else { "UP NEXT" },
            )
        } else {
            (
                BRONZE_BORDER,
                PARCHMENT_CREAM_TINT,
                if compact_nodes { "..." } else { "LOCKED" },
            )
        };
        draw_parchment_card(
            mesh, cam, sx, step_y, step_w, step_h, 3.0, border, fill, 5.0, 1.0,
        );
        let r_cnt = spec
            .config
            .waves
            .get(idx)
            .map_or(2, |wv| wv.raider_weapon_ids.len());
        let label = if compact_nodes {
            format!("W{} 1V{r_cnt}", idx + 1)
        } else {
            format!("WAVE {} (1V{r_cnt})", idx + 1)
        };
        let label_px = MeshBuilder::fit_screen_text_size(&label, step_w - 16.0, 2.4);
        mesh.push_screen_text_centered(
            cam,
            &label,
            sx + step_w * 0.5,
            step_y + 18.0,
            label_px,
            TEXT_DARK_CHARCOAL,
            None,
        );
        let status_col = if is_done {
            BADGE_WIN_GREEN
        } else if is_next {
            BADGE_ELIM_RED
        } else {
            BRONZE_BORDER
        };
        let status_px = MeshBuilder::fit_screen_text_size(status, step_w - 16.0, 2.1);
        mesh.push_screen_text_centered(
            cam,
            status,
            sx + step_w * 0.5,
            step_y + 54.0,
            status_px,
            status_col,
            None,
        );
    }

    // 2. Central Boss Status / Survival HP Carry-Over Panel (`y = 324..=660`).
    let panel_x = 180.0_f32;
    let panel_y = 324.0_f32;
    let panel_w = w - 360.0;
    let panel_h = 336.0_f32;
    draw_parchment_card(
        mesh,
        cam,
        panel_x,
        panel_y,
        panel_w,
        panel_h,
        4.0,
        GOLD_ACCENT,
        PARCHMENT_IVORY,
        8.0,
        1.0,
    );
    draw_card_corner_brackets(
        mesh,
        cam,
        panel_x + 10.0,
        panel_y + 10.0,
        panel_w - 20.0,
        panel_h - 20.0,
        24.0,
        4.0,
        GOLD_ACCENT,
    );

    let boss_id = &spec.config.boss_weapon_id;
    let boss_name = weapon_display_name(catalog, boss_id).to_ascii_uppercase();
    let boss_arch = weapon_archetype(catalog, boss_id);
    let boss_accent = weapon_accent(catalog, boss_id);
    draw_octagonal_stone_medallion(
        mesh,
        cam,
        [panel_x + 146.0, panel_y + panel_h * 0.5],
        96.0,
        boss_arch,
        boss_accent,
        false,
    );
    draw_vector_crown(mesh, cam, panel_x + 146.0, panel_y + 24.0, 96.0, 48.0);

    let bx = panel_x + 292.0;
    let bw = panel_w - 344.0;
    let boss_heading = format!("RAID BOSS: {boss_name}");
    mesh.push_screen_text(
        cam,
        &boss_heading,
        bx,
        panel_y + 38.0,
        3.6,
        TEXT_DARK_CHARCOAL,
        None,
    );

    let max_hp = spec.boss_max_hp.max(1.0);
    let before_hp = spec.boss_hp_before_heal.clamp(0.0, max_hp);
    let after_hp = spec.boss_hp_after_heal.clamp(0.0, max_hp);
    let anim_hp = before_hp + (after_hp - before_hp) * heal_anim;
    let before_ratio = (before_hp / max_hp).clamp(0.0, 1.0);
    let anim_ratio = (anim_hp / max_hp).clamp(0.0, 1.0);

    let is_survival = matches!(spec.config.carry_over, RaidCarryOverMode::Survival { .. });
    let carry_text = if is_survival {
        if spec.boss_hp_healed > 0.5 {
            format!(
                "HP CARRIED: {:.0} -> {:.0} (+{:.0} HEAL)",
                before_hp.round(),
                after_hp.round(),
                spec.boss_hp_healed.round()
            )
        } else {
            format!(
                "HP CARRIED: {:.0} -> {:.0} (NO HEAL)",
                before_hp.round(),
                after_hp.round()
            )
        }
    } else {
        format!(
            "HP RESET FOR NEXT WAVE: {:.0} / {:.0}",
            after_hp.round(),
            max_hp.round()
        )
    };
    let carry_px = MeshBuilder::fit_screen_text_size(&carry_text, bw, 3.2);
    mesh.push_screen_text(
        cam,
        &carry_text,
        bx,
        panel_y + 98.0,
        carry_px,
        if is_survival {
            BADGE_WIN_GREEN
        } else {
            BRONZE_BORDER
        },
        None,
    );

    draw_scene_hp_bar(
        mesh,
        cam,
        bx,
        panel_y + 158.0,
        bw,
        48.0,
        anim_ratio,
        (after_hp > before_hp + 0.5).then_some(before_ratio),
    );
    let bar_label = format!(
        "{:.0} / {:.0} HP ({:.0}%)",
        anim_hp.round(),
        max_hp.round(),
        anim_ratio * 100.0
    );
    mesh.push_screen_text_centered(
        cam,
        &bar_label,
        bx + bw * 0.5,
        panel_y + 170.0,
        2.8,
        TEXT_CREAM_LIGHT,
        Some(ARENA_INK_OUTLINE),
    );

    let note = if is_survival {
        "SURVIVAL MODE: BOSS HP CARRIES OVER INTO THE NEXT WAVE!"
    } else {
        "BOSS REFORGES FULL HP FOR THE NEXT ESCALATING WAVE!"
    };
    let note_px = MeshBuilder::fit_screen_text_size(note, bw, 2.2);
    mesh.push_screen_text(cam, note, bx, panel_y + 240.0, note_px, BRONZE_BORDER, None);

    // 3. Bottom `UP NEXT` preview card (`y = 700..=980`).
    let next_idx = spec.completed_wave_index.saturating_add(1);
    if let Some(next_wave) = spec.config.waves.get(next_idx) {
        let nx = 180.0_f32;
        let ny = 704.0_f32;
        let nw = w - 360.0;
        let nh = 266.0_f32;
        draw_parchment_card(
            mesh,
            cam,
            nx,
            ny,
            nw,
            nh,
            3.5,
            BRONZE_BORDER,
            PARCHMENT_IVORY,
            6.0,
            1.0,
        );
        let next_raw_names: Vec<String> = next_wave
            .raider_weapon_ids
            .iter()
            .map(|id| weapon_display_name(catalog, id).to_ascii_uppercase())
            .collect();
        let next_grouped =
            format_raider_grouped_entries(&next_wave.raider_weapon_ids, &next_raw_names);
        let grouped_summary = next_grouped
            .iter()
            .map(|(_, _, lbl)| lbl.as_str())
            .collect::<Vec<_>>()
            .join("  \u{2022}  ");
        let up_next = format!(
            "UP NEXT: WAVE {}  (1V{})",
            next_idx + 1,
            next_wave.raider_weapon_ids.len(),
        );
        mesh.push_screen_text_centered(
            cam,
            &up_next,
            w * 0.5,
            ny + 18.0,
            3.0,
            BADGE_ELIM_RED,
            None,
        );
        let summary_px = MeshBuilder::fit_screen_text_size(&grouped_summary, nw - 80.0, 1.85);
        mesh.push_screen_text_centered(
            cam,
            &grouped_summary,
            w * 0.5,
            ny + 52.0,
            summary_px,
            BRONZE_BORDER,
            None,
        );

        let r_cnt = next_wave.raider_weapon_ids.len().max(1);
        let next_squad_acc = raid_wave_raider_palette_for_wave(catalog, boss_id, next_wave).hud;
        let next_labels =
            format_raider_individual_labels(&next_wave.raider_weapon_ids, &next_raw_names);
        let rows = if r_cnt <= 4 { 1_usize } else { 2_usize };
        let top_cols = if rows == 1 { r_cnt } else { r_cnt.div_ceil(2) };
        let bot_cols = r_cnt.saturating_sub(top_cols);
        let row_gap = 12.0_f32;
        let avail_h = 166.0_f32;
        let rh = if rows == 1 {
            150.0_f32
        } else {
            (avail_h - row_gap) * 0.5
        };
        let card_gap = if top_cols <= 4 { 16.0_f32 } else { 12.0_f32 };

        for (idx, rid) in next_wave.raider_weapon_ids.iter().enumerate() {
            let (row_idx, col_idx, row_cols) = if idx < top_cols {
                (0_usize, idx, top_cols)
            } else {
                (1_usize, idx - top_cols, bot_cols.max(1))
            };
            let card_w = ((nw - 80.0) - card_gap * ((top_cols.saturating_sub(1)) as f32))
                / (top_cols as f32);
            let row_total_w =
                card_w * (row_cols as f32) + card_gap * ((row_cols.saturating_sub(1)) as f32);
            let row_start_x = nx + (nw - row_total_w) * 0.5;
            let rx = row_start_x + (col_idx as f32) * (card_w + card_gap);
            let ry = ny + 84.0 + (row_idx as f32) * (rh + row_gap);
            let r_arch = weapon_archetype(catalog, rid);
            let r_name = next_labels.get(idx).map_or(rid.as_str(), String::as_str);
            draw_parchment_card(
                mesh,
                cam,
                rx,
                ry,
                card_w,
                rh,
                2.5,
                next_squad_acc,
                PARCHMENT_CREAM_TINT,
                3.0,
                1.0,
            );
            let ic_s = if rows == 1 { 64.0_f32 } else { 46.0_f32 };
            let ic_x = rx + 14.0;
            let ic_y = ry + (rh - ic_s) * 0.5;
            draw_framed_box(
                mesh,
                cam,
                ic_x,
                ic_y,
                ic_s,
                ic_s,
                2.0,
                next_squad_acc,
                BG_SANDSTONE_DARK,
            );
            mesh.push_weapon_icon_badge(cam, ic_x, ic_y, ic_s, r_arch, next_squad_acc, true);
            let tx = ic_x + ic_s + 14.0;
            let tw = (rx + card_w - 14.0 - tx).max(40.0);
            let name_font_px =
                MeshBuilder::fit_screen_text_size(r_name, tw, if rows == 1 { 2.4 } else { 1.95 });
            mesh.push_screen_text(
                cam,
                r_name,
                tx,
                ry + if rows == 1 { 40.0 } else { 14.0 },
                name_font_px,
                TEXT_DARK_CHARCOAL,
                None,
            );
            let passive_font_px = MeshBuilder::fit_screen_text_size(
                passive_description(r_arch),
                tw,
                if rows == 1 { 1.65 } else { 1.3 },
            );
            mesh.push_screen_text(
                cam,
                passive_description(r_arch),
                tx,
                ry + if rows == 1 { 84.0 } else { 44.0 },
                passive_font_px,
                BRONZE_BORDER,
                None,
            );
        }
    }
}

// ============================================================================
// 4. RaidFinaleScene (`5.0 s`)
// ============================================================================

/// Builds the 16:9 `RaidFinaleScene` frame: podium outcome + 4 aggregate Boss Raid stat cards.
#[allow(clippy::too_many_lines)]
pub fn build_raid_finale_scene_mesh(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    spec: &RaidFinaleSceneSpec<'_>,
    frame_idx: u64,
    total_frames: u64,
) {
    let w = cam.width_px;
    let catalog = weapon_catalog_map();
    let p = frame_progress(frame_idx, total_frames);
    let enter = ease_out_cubic((p / 0.28).clamp(0.0, 1.0));
    let run = spec.run;
    let boss_name = weapon_display_name(catalog, &run.boss_weapon_id).to_ascii_uppercase();
    let boss_arch = weapon_archetype(catalog, &run.boss_weapon_id);
    let boss_accent = weapon_accent(catalog, &run.boss_weapon_id);

    let cleared_all = run.stats.boss_cleared_all;
    let waves_total = run.stats.waves_configured;
    let waves_won = run.stats.waves_won_by_boss;
    let total_raiders_eliminated: u32 = run.waves.iter().map(|wv| wv.raiders_eliminated).sum();
    let total_raiders_faced: u32 = run.waves.iter().map(|wv| wv.raiders_total).sum();
    let total_duration_secs: f32 = run.waves.iter().map(|wv| wv.duration_secs).sum();

    draw_sandstone_backdrop(mesh, cam);
    if cleared_all {
        draw_champion_particles(mesh, cam, frame_idx);
    }

    let headline = if cleared_all {
        format!("BOSS CLEARED ALL {waves_total} WAVES!")
    } else {
        let stop_wave = waves_won.saturating_add(1).min(waves_total.max(1));
        format!("BOSS DEFEATED AT WAVE {stop_wave}!")
    };
    let display_title =
        crate::clean_display_title(&run.title, "CHAMPION BOSS RAID").to_ascii_uppercase();
    draw_raid_header_plaque(mesh, cam, &headline, &display_title);

    let cx = w * 0.5;
    let podium_y = 548.0_f32;
    draw_geometric_sunburst(
        mesh,
        cam,
        [cx, 390.0],
        96.0,
        360.0,
        16,
        p * 0.9,
        with_alpha(
            if cleared_all {
                GOLD_ACCENT
            } else {
                BADGE_ELIM_RED
            },
            0.22,
        ),
    );
    draw_stone_podium(mesh, cam, cx, podium_y);
    draw_vector_crown(mesh, cam, cx, 196.0, 146.0, 72.0);
    draw_octagonal_stone_medallion(mesh, cam, [cx, 396.0], 132.0, boss_arch, boss_accent, false);

    let bname_px = MeshBuilder::fit_screen_text_size(&boss_name, 700.0, 5.2);
    mesh.push_screen_text_centered(
        cam,
        &boss_name,
        cx,
        podium_y + 54.0,
        bname_px,
        TEXT_CREAM_LIGHT,
        Some(PARCHMENT_SHADOW),
    );
    let verdict = if cleared_all {
        "UNDEFEATED COLOSSEUM RAID BOSS"
    } else {
        "RAIDER SQUAD TRIUMPHS!"
    };
    mesh.push_screen_text_centered(
        cam,
        verdict,
        cx,
        podium_y + 112.0,
        2.8,
        if cleared_all {
            GOLD_ACCENT
        } else {
            ARENA_IMPACT_SPARK
        },
        Some(PARCHMENT_SHADOW),
    );

    // 4 Aggregate Stat Cards at bottom (`y = 776..=996`).
    let cards = [
        (
            "WAVES CLEARED",
            format!("{waves_won} / {waves_total}"),
            if cleared_all {
                "FULL GAUNTLET CLEAR"
            } else {
                "GAUNTLET HALTED"
            },
        ),
        (
            "RAIDERS KO'D",
            format!("{total_raiders_eliminated} / {total_raiders_faced}"),
            "TOTAL ELIMINATIONS",
        ),
        (
            "TOTAL COMBAT TIME",
            format!("{total_duration_secs:.1}S"),
            "60 FPS DETERMINISTIC",
        ),
        (
            "PARRIES / HITS",
            format!("{} / {}", run.stats.total_parries, run.stats.total_hits),
            "BOSS RAID TELEMETRY",
        ),
    ];

    let card_y = 782.0_f32;
    let card_h = 198.0_f32;
    let gap = 28.0_f32;
    let card_w = 406.0_f32;
    let total_w = card_w * 4.0 + gap * 3.0;
    let start_x = (w - total_w) * 0.5;
    for (idx, (title, value, sub)) in cards.iter().enumerate() {
        let sx = start_x + (idx as f32) * (card_w + gap);
        draw_parchment_card(
            mesh,
            cam,
            sx,
            card_y,
            card_w,
            card_h,
            3.0,
            if idx == 0 { GOLD_ACCENT } else { BRONZE_BORDER },
            PARCHMENT_IVORY,
            6.0,
            enter,
        );
        mesh.push_screen_text_centered(
            cam,
            title,
            sx + card_w * 0.5,
            card_y + 24.0,
            2.2,
            BRONZE_BORDER,
            None,
        );
        let val_px = MeshBuilder::fit_screen_text_size(value, card_w - 36.0, 4.4);
        mesh.push_screen_text_centered(
            cam,
            value,
            sx + card_w * 0.5,
            card_y + 78.0,
            val_px,
            TEXT_DARK_CHARCOAL,
            None,
        );
        let sub_px = MeshBuilder::fit_screen_text_size(sub, card_w - 32.0, 1.9);
        mesh.push_screen_text_centered(
            cam,
            sub,
            sx + card_w * 0.5,
            card_y + 148.0,
            sub_px,
            BRONZE_BORDER,
            None,
        );
    }
}

// ============================================================================
// Internal Shared Scene Helpers
// ============================================================================

fn draw_raid_header_plaque(mesh: &mut MeshBuilder, cam: Camera2D, title: &str, subtitle: &str) {
    let w = cam.width_px;
    let hx = 140.0_f32;
    let hy = 40.0_f32;
    let hw = w - 280.0;
    let hh = 114.0_f32;
    draw_framed_box(
        mesh,
        cam,
        hx,
        hy,
        hw,
        hh,
        3.5,
        GOLD_ACCENT,
        BG_SANDSTONE_DARK,
    );
    let title_px = MeshBuilder::fit_screen_text_size(title, hw - 64.0, 5.0);
    mesh.push_screen_text_centered(
        cam,
        title,
        w * 0.5,
        hy + 18.0,
        title_px,
        GOLD_ACCENT,
        Some(PARCHMENT_SHADOW),
    );
    let sub_px = MeshBuilder::fit_screen_text_size(subtitle, hw - 80.0, 2.4);
    mesh.push_screen_text_centered(
        cam,
        subtitle,
        w * 0.5,
        hy + 74.0,
        sub_px,
        TEXT_CREAM_LIGHT,
        Some(PARCHMENT_SHADOW),
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_scene_hp_bar(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    ratio: f32,
    prior_ratio: Option<f32>,
) {
    mesh.push_screen_rect(cam, x - 3.0, y - 3.0, w + 6.0, h + 6.0, ARENA_INK_OUTLINE);
    mesh.push_screen_rect(cam, x, y, w, h, HUD_TRACK_STONE);
    let clamped = ratio.clamp(0.0, 1.0);
    let (fill, hi): (LinearColor, LinearColor) = if clamped > 0.60 {
        (BADGE_WIN_GREEN, HUD_HP_HIGHLIGHT)
    } else if clamped >= 0.30 {
        (GOLD_ACCENT, HUD_HP_AMBER_HIGHLIGHT)
    } else {
        (BADGE_ELIM_RED, HUD_HP_RED_HIGHLIGHT)
    };
    let fill_w = w * clamped;
    if fill_w > 0.5 {
        mesh.push_screen_rect(cam, x, y, fill_w, h, fill);
        mesh.push_screen_rect(cam, x, y, fill_w, (h * 0.26).clamp(3.0, 8.0), hi);
    }
    if let Some(prev) = prior_ratio {
        let prev_w = w * prev.clamp(0.0, 1.0);
        if fill_w > prev_w + 1.0 {
            mesh.push_screen_rect(
                cam,
                x + prev_w,
                y,
                fill_w - prev_w,
                h,
                with_alpha(HUD_HP_HIGHLIGHT, 0.55),
            );
            mesh.push_screen_rect(cam, x + prev_w, y, 2.5, h, TEXT_CREAM_LIGHT);
        }
    }
}

fn carry_over_mode_badge(mode: RaidCarryOverMode) -> String {
    match mode {
        RaidCarryOverMode::ResetPerWave => String::from("RESET PER WAVE GAUNTLET"),
        RaidCarryOverMode::Survival { heal_mode, .. } => match heal_mode {
            sim_core::SurvivalHealMode::None => {
                String::from("SURVIVAL GAUNTLET  |  NO HEAL BETWEEN WAVES")
            }
            sim_core::SurvivalHealMode::PctMaxHp { pct } => format!(
                "SURVIVAL GAUNTLET  |  +{:.0}% MAX HP HEAL BETWEEN WAVES",
                pct * 100.0
            ),
            sim_core::SurvivalHealMode::PctMissingHp { pct } => format!(
                "SURVIVAL GAUNTLET  |  +{:.0}% MISSING HP HEAL BETWEEN WAVES",
                pct * 100.0
            ),
        },
    }
}
