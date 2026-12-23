//! 16:9 (`1920x1080 @ 60 FPS`) Boss Raid transition scenes (`RaidIntroScene`, `RaidSpotlightScene`,
//! `RaidTransitionScene`, `RaidFinaleScene`).
//!
//! Shares the grounded *Warm Sandstone Colosseum + Parchment* aesthetic from
//! [`crate::tournament_scenes`] and the concat-safe offscreen WGPU + FFmpeg pipeline from
//! [`crate::export`] (`h264 yuv420p` + `aac 48000 Hz stereo 192k`, `0.000 ms` A/V drift).

#![allow(clippy::cast_precision_loss)]

use std::f32::consts::{FRAC_PI_4, FRAC_PI_8, PI};
use std::path::Path;

use sim_core::{
    BossRaidConfig, BossRaidRun, DEFAULT_HP_SIZE_ALPHA, FighterOverride, RaidCarryOverMode,
    compute_boss_wave_max_hp,
};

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
    HUD_PASSIVE_BG, HUD_TRACK_STONE, HUD_TRACK_STONE_SHADE, LinearColor, OrbPalette,
    PARCHMENT_CREAM_TINT, PARCHMENT_IVORY, PARCHMENT_SHADOW, TEXT_CREAM_LIGHT, TEXT_DARK_CHARCOAL,
    orb_palette_for_weapon, raider_squad_palette_for_boss, with_alpha,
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
) -> u64 {
    let Some(dir) = voice_bank_dir else {
        return RAID_SPOTLIGHT_BASE_FRAMES;
    };
    let seq_samples =
        AnnouncerTrack::measure_raid_spotlight_samples(dir, wave_index, boss_weapon_id);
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
    let total_frames =
        resolve_raid_spotlight_frames(voice_bank_dir, spec.wave_index, &spec.config.boss_weapon_id);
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
    let display_title =
        crate::clean_display_title(&spec.config.title, "CHAMPION BOSS RAID").to_ascii_uppercase();
    draw_raid_header_plaque(
        mesh,
        cam,
        &display_title,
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
    let squad_pal = raid_wave_raider_palette(catalog, &spec.config.boss_weapon_id, r_count);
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
    let [x, y, w, h] = rect;
    // Outer bronze bevel + crisp dark ink well + recessed warm stone track + upper groove shadow.
    mesh.push_screen_rect(cam, x - 5.0, y - 5.0, w + 10.0, h + 10.0, BRONZE_BORDER);
    mesh.push_screen_rect(cam, x - 2.5, y - 2.5, w + 5.0, h + 5.0, ARENA_INK_OUTLINE);
    mesh.push_screen_rect(cam, x, y, w, h, HUD_TRACK_STONE);
    mesh.push_screen_rect(cam, x, y, w, 5.0, HUD_TRACK_STONE_SHADE);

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

    let squad_title = format!("RAIDER SQUAD  \u{2022}  {r_count} FIGHTERS");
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

    // 2. Adaptive Raider Sub-Cards (`1v2`: 1x2; `1v3`: 2 top + 1 centered bottom; `1v4`: 2x2).
    let cols = if r_count <= 2 { 1 } else { 2 };
    let rows = r_count.div_ceil(cols);
    let pad_x = 26.0_f32;
    let pad_top = banner_h + 24.0;
    let pad_bot = 24.0_f32;
    let gap = 20.0_f32;
    let cell_w = (rw - pad_x * 2.0 - gap * ((cols - 1) as f32)) / (cols as f32);
    let cell_h = (rh - pad_top - pad_bot - gap * ((rows - 1) as f32)) / (rows as f32);

    for (idx, rid) in raider_ids.iter().enumerate() {
        let col = idx % cols;
        let row = idx / cols;
        // Center the lone 3rd fighter nicely on the bottom row for 1v3 squads.
        let cx = if r_count == 3 && idx == 2 {
            rx + (rw - cell_w) * 0.5
        } else {
            rx + pad_x + (col as f32) * (cell_w + gap)
        };
        let cy = ry + pad_top + (row as f32) * (cell_h + gap);
        let r_arch = weapon_archetype(catalog, rid);
        let r_name = weapon_display_name(catalog, rid).to_ascii_uppercase();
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

        // Top squad accent ribbon (7 px) + soft tinted header wash.
        let top_ribbon_h = 7.0_f32;
        mesh.push_screen_rect(cam, cx, cy, cell_w, top_ribbon_h, squad_acc);
        mesh.push_screen_rect(cam, cx, cy, cell_w, 2.0, with_alpha(squad_hi, 0.35));
        mesh.push_screen_rect(
            cam,
            cx,
            cy + top_ribbon_h,
            cell_w,
            58.0,
            with_alpha(squad_acc, 0.09),
        );

        // Octagon medallion framed by an outer squad-colored faction ring.
        let med_r = if cols == 1 { 62.0_f32 } else { 54.0_f32 };
        let med_center = [cx + cell_w * 0.5, cy + top_ribbon_h + med_r + 36.0];
        mesh.push_screen_polygon(
            cam,
            med_center,
            med_r + 10.0,
            8,
            FRAC_PI_8,
            ARENA_INK_OUTLINE,
        );
        mesh.push_screen_polygon(cam, med_center, med_r + 8.0, 8, FRAC_PI_8, squad_acc);
        mesh.push_screen_polygon(cam, med_center, med_r + 4.5, 8, FRAC_PI_8, squad_hi);
        draw_octagonal_stone_medallion(mesh, cam, med_center, med_r, r_arch, squad_acc, true);

        // Weapon name + passive text with generous >= 16 px horizontal padding.
        let text_max_w = (cell_w - 34.0).max(80.0);
        let name_y = med_center[1] + med_r + 22.0;
        let name_px = MeshBuilder::fit_screen_text_size(
            &r_name,
            text_max_w,
            if cols == 1 { 3.2 } else { 2.8 },
        );
        mesh.push_screen_text_centered(
            cam,
            &r_name,
            cx + cell_w * 0.5,
            name_y,
            name_px,
            TEXT_DARK_CHARCOAL,
            None,
        );

        let passive_text = passive_description(r_arch);
        let passive_y = name_y + 34.0;
        let passive_px = MeshBuilder::fit_screen_text_size(
            passive_text,
            text_max_w,
            if cols == 1 { 2.0 } else { 1.65 },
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

        // Subtle divider above footer stat strip.
        let strip_h = 42.0_f32;
        let strip_y = cy + cell_h - strip_h - 14.0;
        let div_y = f32::midpoint(passive_y + passive_px * 7.0, strip_y);
        mesh.push_screen_rect(
            cam,
            cx + 28.0,
            div_y,
            cell_w - 56.0,
            1.5,
            with_alpha(BRONZE_BORDER, 0.38),
        );

        // Bottom stat footer strip: `{hp} HP  •  {size:.2}X`.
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
        let stat_px = MeshBuilder::fit_screen_text_size(&stat_line, strip_w - 20.0, 2.25);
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

fn raid_wave_raider_palette(
    catalog: &std::collections::BTreeMap<String, sim_core::WeaponConfig>,
    boss_weapon_id: &str,
    raider_count: usize,
) -> OrbPalette {
    let boss_hex = catalog
        .get(boss_weapon_id)
        .map_or("#C25B3E", |w| w.color_hex.as_str());
    let boss_pal = orb_palette_for_weapon(boss_weapon_id, boss_hex);
    raider_squad_palette_for_boss(raider_count, boss_pal)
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
