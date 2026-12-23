//! 16:9 (`1920x1080 @ 60 FPS`) Boss Raid transition scenes (`RaidIntroScene`, `RaidSpotlightScene`,
//! `RaidTransitionScene`, `RaidFinaleScene`).
//!
//! Shares the grounded *Warm Sandstone Colosseum + Parchment* aesthetic from
//! [`crate::tournament_scenes`] and the concat-safe offscreen WGPU + FFmpeg pipeline from
//! [`crate::export`] (`h264 yuv420p` + `aac 48000 Hz stereo 192k`, `0.000 ms` A/V drift).

#![allow(clippy::cast_precision_loss)]

use std::path::Path;

use sim_core::{BossRaidConfig, BossRaidRun, RaidCarryOverMode, compute_boss_wave_max_hp};

use crate::announcer::{AnnouncerTrack, INTRO_START_SAMPLES};
use crate::audio::SAMPLES_PER_TICK;
use crate::camera::Camera2D;
use crate::error::RenderError;
use crate::export::{SceneAudioOptions, SceneExportSummary, export_custom_scene_to_mp4};
use crate::gpu::OffscreenRenderer;
use crate::mesh::MeshBuilder;
use crate::palette::{
    ARENA_IMPACT_SPARK, ARENA_INK_OUTLINE, BADGE_ELIM_RED, BADGE_WIN_GREEN, BG_SANDSTONE_DARK,
    BRONZE_BORDER, GOLD_ACCENT, HUD_HP_AMBER_HIGHLIGHT, HUD_HP_HIGHLIGHT, HUD_HP_RED_HIGHLIGHT,
    HUD_TRACK_STONE, LinearColor, PARCHMENT_CREAM_TINT, PARCHMENT_IVORY, PARCHMENT_SHADOW,
    TEXT_CREAM_LIGHT, TEXT_DARK_CHARCOAL, orb_palette_for_weapon, raider_squad_palette_for_boss,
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

/// Resolves the exact 60 FPS frame count for `RaidSpotlightScene`, auto-extending cleanly if
/// optional + existing announcer clips run longer than [`RAID_SPOTLIGHT_BASE_FRAMES`].
#[must_use]
pub fn resolve_raid_spotlight_frames(
    voice_bank_dir: Option<&Path>,
    wave_index: usize,
    boss_weapon_id: &str,
    lead_raider_id: &str,
) -> u64 {
    let Some(dir) = voice_bank_dir else {
        return RAID_SPOTLIGHT_BASE_FRAMES;
    };
    let seq_samples = AnnouncerTrack::measure_raid_spotlight_samples(
        dir,
        wave_index,
        boss_weapon_id,
        lead_raider_id,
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

/// Exports a 16:9 `RaidIntroScene` (`4.0 s`) to a concat-safe MP4.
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
    export_raid_intro_scene_to_mp4_with_frames(
        renderer,
        spec,
        RAID_INTRO_FRAMES,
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
    let lead_raider = spec
        .config
        .waves
        .get(spec.wave_index)
        .and_then(|w| w.raider_weapon_ids.first())
        .map_or("demon_katana", String::as_str);
    let total_frames = resolve_raid_spotlight_frames(
        voice_bank_dir,
        spec.wave_index,
        &spec.config.boss_weapon_id,
        lead_raider,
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
    let lead_raider = spec
        .config
        .waves
        .get(spec.wave_index)
        .and_then(|w| w.raider_weapon_ids.first())
        .map_or("demon_katana", String::as_str);
    let announcer_track = voice_bank_dir.map(|dir| {
        AnnouncerTrack::assemble_raid_spotlight(
            dir,
            total_frames,
            spec.wave_index,
            &spec.config.boss_weapon_id,
            lead_raider,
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

/// Exports a 16:9 `RaidFinaleScene` (`5.0 s`) to a concat-safe MP4.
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
    export_raid_finale_scene_to_mp4_with_frames(
        renderer,
        spec,
        RAID_FINALE_FRAMES,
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
// 1. RaidIntroScene (`4.0 s`)
// ============================================================================

/// Builds the 16:9 `RaidIntroScene` frame: Boss profile + gold crown on left, 4-Wave roadmap on right.
#[allow(clippy::too_many_lines)]
pub fn build_raid_intro_scene_mesh(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    spec: &RaidIntroSceneSpec<'_>,
    frame_idx: u64,
    total_frames: u64,
) {
    let w = cam.width_px;
    let catalog = weapon_catalog_map();
    let p = frame_progress(frame_idx, total_frames);
    let enter = ease_out_cubic((p / 0.25).clamp(0.0, 1.0));

    draw_sandstone_backdrop(mesh, cam);
    draw_raid_header_plaque(
        mesh,
        cam,
        &spec.config.title,
        &carry_over_mode_badge(spec.config.carry_over),
    );

    // Left panel: Featured Raid Boss card with gold crown and sunburst.
    let boss_id = &spec.config.boss_weapon_id;
    let boss_name = weapon_display_name(catalog, boss_id).to_ascii_uppercase();
    let boss_arch = weapon_archetype(catalog, boss_id);
    let boss_accent = weapon_accent(catalog, boss_id);
    let boss_max_hp = compute_boss_wave_max_hp(spec.config, 0);
    let boss_scale = spec.config.boss_base_overrides.effective_size_scale();

    let lx = 86.0 - (1.0 - enter) * 44.0;
    let ly = 186.0_f32;
    let lw = 740.0_f32;
    let lh = 804.0_f32;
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
    draw_card_corner_brackets(
        mesh,
        cam,
        lx + 8.0,
        ly + 8.0,
        lw - 16.0,
        lh - 16.0,
        26.0,
        4.0,
        GOLD_ACCENT,
    );

    let bcx = lx + lw * 0.5;
    draw_framed_box(
        mesh,
        cam,
        bcx - 160.0,
        ly + 24.0,
        320.0,
        40.0,
        2.5,
        GOLD_ACCENT,
        BADGE_ELIM_RED,
    );
    mesh.push_screen_text_centered(
        cam,
        "CHAMPION RAID BOSS",
        bcx,
        ly + 36.0,
        2.4,
        TEXT_CREAM_LIGHT,
        Some(ARENA_INK_OUTLINE),
    );

    draw_geometric_sunburst(
        mesh,
        cam,
        [bcx, ly + 286.0],
        84.0,
        215.0,
        14,
        p * 0.65,
        with_alpha(GOLD_ACCENT, 0.24),
    );
    draw_vector_crown(mesh, cam, bcx, ly + 92.0, 124.0, 62.0);
    draw_octagonal_stone_medallion(
        mesh,
        cam,
        [bcx, ly + 286.0],
        122.0,
        boss_arch,
        boss_accent,
        false,
    );

    let name_px = MeshBuilder::fit_screen_text_size(&boss_name, lw - 64.0, 5.2);
    mesh.push_screen_text_centered(
        cam,
        &boss_name,
        bcx,
        ly + 432.0,
        name_px,
        TEXT_DARK_CHARCOAL,
        None,
    );
    let arch_str = archetype_label(boss_arch);
    mesh.push_screen_text_centered(cam, arch_str, bcx, ly + 482.0, 2.2, BRONZE_BORDER, None);

    // Boss stats summary box.
    let stat_x = lx + 42.0;
    let stat_w = lw - 84.0;
    draw_framed_box(
        mesh,
        cam,
        stat_x,
        ly + 528.0,
        stat_w,
        122.0,
        2.0,
        BRONZE_BORDER,
        PARCHMENT_CREAM_TINT,
    );
    let stat_rows = [
        format!("BOSS MAX HP: {:.0}", boss_max_hp.round()),
        format!("SIZE SCALE: {boss_scale:.2}X   |   PHASE 2 ENRAGE: <= 50% HP"),
        format!("PASSIVE: {}", passive_description(boss_arch)),
    ];
    for (idx, line) in stat_rows.iter().enumerate() {
        let sy = ly + 546.0 + (idx as f32) * 34.0;
        let px = MeshBuilder::fit_screen_text_size(line, stat_w - 32.0, 2.15);
        mesh.push_screen_text_centered(cam, line, bcx, sy, px, TEXT_DARK_CHARCOAL, None);
    }

    // Bottom mode rule strip.
    let mode_line = match spec.config.carry_over {
        RaidCarryOverMode::ResetPerWave => String::from("MODE: RESET HP PER WAVE"),
        RaidCarryOverMode::Survival { heal_mode, .. } => format!(
            "SURVIVAL GAUNTLET  |  BETWEEN-WAVE HEAL: {}",
            survival_heal_label(heal_mode)
        ),
    };
    let mode_px = MeshBuilder::fit_screen_text_size(&mode_line, lw - 64.0, 2.2);
    mesh.push_screen_text_centered(
        cam,
        &mode_line,
        bcx,
        ly + 694.0,
        mode_px,
        BADGE_ELIM_RED,
        None,
    );
    let sub_line = format!(
        "GAUNTLET: {} ESCALATING WAVES (1V2 -> 1V4)",
        spec.config.waves.len()
    );
    let sub_px = MeshBuilder::fit_screen_text_size(&sub_line, lw - 64.0, 2.1);
    mesh.push_screen_text_centered(cam, &sub_line, bcx, ly + 742.0, sub_px, BRONZE_BORDER, None);

    // Right panel: 4-Wave Escalating Gauntlet Roadmap.
    let rx = 868.0 + (1.0 - enter) * 44.0;
    let rw = w - rx - 86.0;
    draw_parchment_card(
        mesh,
        cam,
        rx,
        ly,
        rw,
        lh,
        3.5,
        BRONZE_BORDER,
        PARCHMENT_IVORY,
        8.0,
        enter,
    );
    mesh.push_screen_text_centered(
        cam,
        "4-WAVE ESCALATING GAUNTLET",
        rx + rw * 0.5,
        ly + 28.0,
        3.2,
        TEXT_DARK_CHARCOAL,
        None,
    );
    mesh.push_screen_rect(
        mesh_cam_guard(cam),
        rx + 36.0,
        ly + 68.0,
        rw - 72.0,
        3.0,
        GOLD_ACCENT,
    );

    let wave_count = spec.config.waves.len().max(1);
    let card_gap = 18.0_f32;
    let list_top = ly + 92.0;
    let list_h = lh - 122.0;
    let row_h = (list_h - card_gap * ((wave_count.saturating_sub(1)) as f32)) / (wave_count as f32);

    for (idx, wave) in spec.config.waves.iter().enumerate() {
        let reveal_t = ease_out_cubic(((p - (idx as f32) * 0.11) / 0.24).clamp(0.0, 1.0));
        let wy = list_top + (idx as f32) * (row_h + card_gap);
        let wx = rx + 34.0;
        let ww = rw - 68.0;
        let is_first = idx == 0;
        draw_parchment_card(
            mesh,
            cam,
            wx,
            wy,
            ww,
            row_h,
            if is_first { 3.0 } else { 2.0 },
            if is_first { GOLD_ACCENT } else { BRONZE_BORDER },
            PARCHMENT_CREAM_TINT,
            4.0,
            reveal_t,
        );
        if reveal_t <= 0.05 {
            continue;
        }
        let wave_badge = format!("WAVE {}  (1V{})", idx + 1, wave.raider_weapon_ids.len());
        let badge_w = 230.0_f32;
        draw_framed_box(
            mesh,
            cam,
            wx + 18.0,
            wy + 16.0,
            badge_w,
            34.0,
            2.0,
            ARENA_INK_OUTLINE,
            if is_first {
                GOLD_ACCENT
            } else {
                BG_SANDSTONE_DARK
            },
        );
        mesh.push_screen_text_centered(
            cam,
            &wave_badge,
            wx + 18.0 + badge_w * 0.5,
            wy + 25.0,
            2.1,
            if is_first {
                TEXT_DARK_CHARCOAL
            } else {
                TEXT_CREAM_LIGHT
            },
            None,
        );

        let scale_tag = format!("ARENA {:.2}X", wave.effective_arena_scale());
        let st_px = 1.9_f32;
        let st_w = MeshBuilder::screen_text_width(&scale_tag, st_px);
        mesh.push_screen_text(
            cam,
            &scale_tag,
            wx + ww - st_w - 22.0,
            wy + 26.0,
            st_px,
            BRONZE_BORDER,
            None,
        );

        // Raider weapon mini-icons + display names inside wave row (uniform squad color).
        let squad_acc = raid_wave_raider_accent(catalog, boss_id, wave.raider_weapon_ids.len());
        let r_names: Vec<String> = wave
            .raider_weapon_ids
            .iter()
            .map(|id| weapon_display_name(catalog, id).to_ascii_uppercase())
            .collect();
        let roster_line = r_names.join("  +  ");
        let icon_s = 46.0_f32;
        let icon_y = wy + row_h - icon_s - 18.0;
        for (ri, rid) in wave.raider_weapon_ids.iter().enumerate() {
            let ix = wx + 22.0 + (ri as f32) * (icon_s + 10.0);
            let r_arch = weapon_archetype(catalog, rid);
            draw_framed_box(
                mesh,
                cam,
                ix,
                icon_y,
                icon_s,
                icon_s,
                2.0,
                squad_acc,
                BG_SANDSTONE_DARK,
            );
            mesh.push_weapon_icon_badge(cam, ix, icon_y, icon_s, r_arch, squad_acc, false);
        }
        let text_x = wx + 28.0 + (wave.raider_weapon_ids.len() as f32) * (icon_s + 10.0);
        let text_w = (wx + ww - 20.0 - text_x).max(80.0);
        let r_px = MeshBuilder::fit_screen_text_size(&roster_line, text_w, 2.25);
        mesh.push_screen_text(
            cam,
            &roster_line,
            text_x,
            icon_y + (icon_s - r_px * 7.0) * 0.5,
            r_px,
            TEXT_DARK_CHARCOAL,
            None,
        );
    }
}

// ============================================================================
// 2. RaidSpotlightScene (`3.0 s` auto-extend)
// ============================================================================

/// Builds the 16:9 `RaidSpotlightScene` frame: Boss on left vs 2–4 Raider Squad grid on right.
#[allow(clippy::too_many_lines)]
pub fn build_raid_spotlight_scene_mesh(
    mesh: &mut MeshBuilder,
    cam: Camera2D,
    spec: &RaidSpotlightSceneSpec<'_>,
    frame_idx: u64,
    total_frames: u64,
) {
    let w = cam.width_px;
    let catalog = weapon_catalog_map();
    let p = frame_progress(frame_idx, total_frames);
    let enter = ease_out_cubic((p / 0.28).clamp(0.0, 1.0));
    let total_waves = spec.config.waves.len().max(1);
    let wave_num = spec.wave_index.saturating_add(1);
    let Some(wave) = spec.config.waves.get(spec.wave_index) else {
        draw_sandstone_backdrop(mesh, cam);
        return;
    };

    draw_sandstone_backdrop(mesh, cam);
    let subtitle = format!(
        "WAVE {wave_num} OF {total_waves}   |   1V{} BOSS RAID   |   ARENA {:.2}X",
        wave.raider_weapon_ids.len(),
        wave.effective_arena_scale()
    );
    draw_raid_header_plaque(mesh, cam, &spec.config.title, &subtitle);

    // Left Card: Boss Profile + current HP bar entering this wave.
    let boss_id = &spec.config.boss_weapon_id;
    let boss_name = weapon_display_name(catalog, boss_id).to_ascii_uppercase();
    let boss_arch = weapon_archetype(catalog, boss_id);
    let boss_accent = weapon_accent(catalog, boss_id);

    let lx = 86.0 - (1.0 - enter) * 70.0;
    let card_y = 200.0_f32;
    let card_h = 780.0_f32;
    let left_w = 720.0_f32;
    draw_parchment_card(
        mesh,
        cam,
        lx,
        card_y,
        left_w,
        card_h,
        4.0,
        GOLD_ACCENT,
        PARCHMENT_IVORY,
        8.0,
        enter,
    );
    draw_card_corner_brackets(
        mesh,
        cam,
        lx + 8.0,
        card_y + 8.0,
        left_w - 16.0,
        card_h - 16.0,
        24.0,
        4.0,
        GOLD_ACCENT,
    );
    let bcx = lx + left_w * 0.5;
    draw_geometric_sunburst(
        mesh,
        cam,
        [bcx, card_y + 270.0],
        80.0,
        200.0,
        12,
        p * 0.7,
        with_alpha(GOLD_ACCENT, 0.22),
    );
    draw_vector_crown(mesh, cam, bcx, card_y + 72.0, 118.0, 58.0);
    draw_octagonal_stone_medallion(
        mesh,
        cam,
        [bcx, card_y + 270.0],
        116.0,
        boss_arch,
        boss_accent,
        false,
    );

    let bname_px = MeshBuilder::fit_screen_text_size(&boss_name, left_w - 64.0, 4.8);
    mesh.push_screen_text_centered(
        cam,
        &boss_name,
        bcx,
        card_y + 422.0,
        bname_px,
        TEXT_DARK_CHARCOAL,
        None,
    );
    mesh.push_screen_text_centered(
        cam,
        "RAID BOSS",
        bcx,
        card_y + 478.0,
        2.5,
        BADGE_ELIM_RED,
        None,
    );

    // Boss HP bar entering this wave.
    let bar_x = lx + 56.0;
    let bar_w = left_w - 112.0;
    let bar_y = card_y + 544.0;
    let bar_h = 34.0_f32;
    let hp_ratio = if spec.boss_max_hp > 0.0 {
        (spec.boss_hp_start / spec.boss_max_hp).clamp(0.0, 1.0)
    } else {
        1.0
    };
    draw_scene_hp_bar(mesh, cam, bar_x, bar_y, bar_w, bar_h, hp_ratio, None);
    let hp_txt = format!(
        "ENTERING HP: {:.0} / {:.0} ({:.0}%)",
        spec.boss_hp_start.round().max(0.0),
        spec.boss_max_hp.round().max(1.0),
        hp_ratio * 100.0
    );
    let hp_px = MeshBuilder::fit_screen_text_size(&hp_txt, bar_w, 2.35);
    mesh.push_screen_text_centered(
        cam,
        &hp_txt,
        bcx,
        bar_y + 52.0,
        hp_px,
        TEXT_DARK_CHARCOAL,
        None,
    );
    let p_txt = format!("PASSIVE: {}", passive_description(boss_arch));
    let p_px = MeshBuilder::fit_screen_text_size(&p_txt, left_w - 72.0, 2.1);
    mesh.push_screen_text_centered(cam, &p_txt, bcx, card_y + 686.0, p_px, BRONZE_BORDER, None);

    // Center `VS` octagonal emblem.
    let vs_center = [w * 0.5, card_y + card_h * 0.5];
    mesh.push_screen_circle(cam, vs_center, 66.0, 24, PARCHMENT_SHADOW);
    mesh.push_screen_circle(cam, vs_center, 60.0, 24, GOLD_ACCENT);
    mesh.push_screen_circle(cam, vs_center, 52.0, 24, BADGE_ELIM_RED);
    mesh.push_screen_text_centered(
        cam,
        "VS",
        vs_center[0],
        vs_center[1] - 18.0,
        5.2,
        TEXT_CREAM_LIGHT,
        Some(ARENA_INK_OUTLINE),
    );

    // Right Panel: 2–4 Raider Squad grid.
    let right_w = 720.0_f32;
    let rx = w - 86.0 - right_w + (1.0 - enter) * 70.0;
    draw_parchment_card(
        mesh,
        cam,
        rx,
        card_y,
        right_w,
        card_h,
        4.0,
        BRONZE_BORDER,
        PARCHMENT_IVORY,
        8.0,
        enter,
    );
    let squad_title = format!("RAIDER SQUAD ({} FIGHTERS)", wave.raider_weapon_ids.len());
    mesh.push_screen_text_centered(
        cam,
        &squad_title,
        rx + right_w * 0.5,
        card_y + 28.0,
        3.0,
        TEXT_DARK_CHARCOAL,
        None,
    );

    let r_count = wave.raider_weapon_ids.len().max(1);
    let cols = if r_count <= 2 { 1 } else { 2 };
    let rows = r_count.div_ceil(cols);
    let pad_x = 32.0_f32;
    let pad_top = 86.0_f32;
    let gap = 22.0_f32;
    let cell_w = (right_w - pad_x * 2.0 - gap * ((cols - 1) as f32)) / (cols as f32);
    let cell_h = (card_h - pad_top - 34.0 - gap * ((rows - 1) as f32)) / (rows as f32);

    let squad_acc = raid_wave_raider_accent(catalog, boss_id, wave.raider_weapon_ids.len());
    for (idx, rid) in wave.raider_weapon_ids.iter().enumerate() {
        let col = idx % cols;
        let row = idx / cols;
        let cx = rx + pad_x + (col as f32) * (cell_w + gap);
        let cy = card_y + pad_top + (row as f32) * (cell_h + gap);
        let r_arch = weapon_archetype(catalog, rid);
        let r_name = weapon_display_name(catalog, rid).to_ascii_uppercase();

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
            4.0,
            enter,
        );
        let med_r = if cols == 1 { 68.0_f32 } else { 54.0_f32 };
        let med_center = [cx + cell_w * 0.5, cy + med_r + 28.0];
        draw_octagonal_stone_medallion(mesh, cam, med_center, med_r, r_arch, squad_acc, true);

        let name_font_px = MeshBuilder::fit_screen_text_size(&r_name, cell_w - 28.0, 2.9);
        mesh.push_screen_text_centered(
            cam,
            &r_name,
            cx + cell_w * 0.5,
            med_center[1] + med_r + 20.0,
            name_font_px,
            TEXT_DARK_CHARCOAL,
            None,
        );
        let passive_text = passive_description(r_arch);
        let passive_font_px = MeshBuilder::fit_screen_text_size(passive_text, cell_w - 28.0, 1.75);
        mesh.push_screen_text_centered(
            cam,
            passive_text,
            cx + cell_w * 0.5,
            med_center[1] + med_r + 56.0,
            passive_font_px,
            BRONZE_BORDER,
            None,
        );
    }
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
    draw_raid_header_plaque(
        mesh,
        cam,
        &format!("WAVE {wave_num} CLEARED!"),
        &spec.config.title,
    );

    // 1. 4-Wave Stepper Bar (`y = 186..=292`).
    let step_y = 192.0_f32;
    let step_h = 92.0_f32;
    let step_gap = 28.0_f32;
    let step_w = 340.0_f32;
    let total_step_w =
        step_w * (total_waves as f32) + step_gap * ((total_waves.saturating_sub(1)) as f32);
    let step_start_x = (w - total_step_w) * 0.5;

    for idx in 0..total_waves {
        let sx = step_start_x + (idx as f32) * (step_w + step_gap);
        let is_done = idx <= spec.completed_wave_index;
        let is_next = idx == spec.completed_wave_index.saturating_add(1);
        let (border, fill, status) = if is_done {
            (BADGE_WIN_GREEN, PARCHMENT_IVORY, "CLEARED")
        } else if is_next {
            (GOLD_ACCENT, PARCHMENT_IVORY, "UP NEXT")
        } else {
            (BRONZE_BORDER, PARCHMENT_CREAM_TINT, "LOCKED")
        };
        draw_parchment_card(
            mesh, cam, sx, step_y, step_w, step_h, 3.0, border, fill, 5.0, 1.0,
        );
        let r_cnt = spec
            .config
            .waves
            .get(idx)
            .map_or(2, |wv| wv.raider_weapon_ids.len());
        let label = format!("WAVE {} (1V{r_cnt})", idx + 1);
        mesh.push_screen_text_centered(
            cam,
            &label,
            sx + step_w * 0.5,
            step_y + 18.0,
            2.4,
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
        mesh.push_screen_text_centered(
            cam,
            status,
            sx + step_w * 0.5,
            step_y + 54.0,
            2.1,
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
        let up_next = format!(
            "UP NEXT: WAVE {}  (1V{}  |  ARENA {:.2}X)",
            next_idx + 1,
            next_wave.raider_weapon_ids.len(),
            next_wave.effective_arena_scale()
        );
        mesh.push_screen_text_centered(
            cam,
            &up_next,
            w * 0.5,
            ny + 26.0,
            3.2,
            BADGE_ELIM_RED,
            None,
        );

        let r_cnt = next_wave.raider_weapon_ids.len().max(1);
        let next_squad_acc =
            raid_wave_raider_accent(catalog, boss_id, next_wave.raider_weapon_ids.len());
        let card_gap = 20.0_f32;
        let card_w = ((nw - 80.0) - card_gap * ((r_cnt - 1) as f32)) / (r_cnt as f32);
        for (idx, rid) in next_wave.raider_weapon_ids.iter().enumerate() {
            let rx = nx + 40.0 + (idx as f32) * (card_w + card_gap);
            let ry = ny + 84.0;
            let rh = 150.0_f32;
            let r_arch = weapon_archetype(catalog, rid);
            let r_name = weapon_display_name(catalog, rid).to_ascii_uppercase();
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
            let ic_s = 68.0_f32;
            let ic_x = rx + 20.0;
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
            let tx = ic_x + ic_s + 18.0;
            let tw = (rx + card_w - 16.0 - tx).max(40.0);
            let name_font_px = MeshBuilder::fit_screen_text_size(&r_name, tw, 2.5);
            mesh.push_screen_text(
                cam,
                &r_name,
                tx,
                ry + 42.0,
                name_font_px,
                TEXT_DARK_CHARCOAL,
                None,
            );
            let passive_font_px =
                MeshBuilder::fit_screen_text_size(passive_description(r_arch), tw, 1.65);
            mesh.push_screen_text(
                cam,
                passive_description(r_arch),
                tx,
                ry + 86.0,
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
    draw_raid_header_plaque(mesh, cam, &headline, &run.title);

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

fn raid_wave_raider_accent(
    catalog: &std::collections::BTreeMap<String, sim_core::WeaponConfig>,
    boss_weapon_id: &str,
    raider_count: usize,
) -> LinearColor {
    let boss_hex = catalog
        .get(boss_weapon_id)
        .map_or("#C25B3E", |w| w.color_hex.as_str());
    let boss_pal = orb_palette_for_weapon(boss_weapon_id, boss_hex);
    raider_squad_palette_for_boss(raider_count, boss_pal).hud
}

fn mesh_cam_guard(cam: Camera2D) -> Camera2D {
    cam
}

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
        RaidCarryOverMode::ResetPerWave => {
            String::from("RESET-PER-WAVE GAUNTLET  |  4 ESCALATING WAVES")
        }
        RaidCarryOverMode::Survival { heal_mode, .. } => format!(
            "SURVIVAL GAUNTLET  |  BETWEEN-WAVE HEAL: {}",
            survival_heal_label(heal_mode)
        ),
    }
}

fn survival_heal_label(mode: sim_core::SurvivalHealMode) -> String {
    match mode {
        sim_core::SurvivalHealMode::None => String::from("NONE (0%)"),
        sim_core::SurvivalHealMode::PctMaxHp { pct } => format!("+{:.0}% MAX HP", pct * 100.0),
        sim_core::SurvivalHealMode::PctMissingHp { pct } => {
            format!("+{:.0}% MISSING HP", pct * 100.0)
        }
    }
}
