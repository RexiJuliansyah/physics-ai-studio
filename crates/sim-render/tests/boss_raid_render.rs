//! Integration & regression tests for Phase 6C (`sim-render` Champion Boss Raid).
//!
//! Covers:
//! - Mini-KO vs Final Cinematic KO classification, timeline split, FX callouts, and `SfxKind::MiniKo`
//! - Multi-survivor `WinnerFollowThrough` for 2–4 surviving Raiders
//! - `glyph_5x7` `>` / `<` rendering, Boss crown & Enrage visuals, and clone palette hue spread
//! - 1v4 offscreen rendering in `16:9` and `9:16`, including strict `9:16` Shorts safe-zone guards
//! - 16:9 Raid scenes (`RaidIntro`, `RaidSpotlight`, `RaidTransition`, `RaidFinale`) & concat `ffprobe`

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use sim_core::{
    ArenaPreset, BOSS_TEAM_ID, BodySnapshot, BossRaidConfig, CompiledMatch, ContestantConfig,
    FighterOverride, FighterRole, MatchConfig, MatchStats, PhysicsProfile, RAIDER_TEAM_ID,
    RaidCarryOverMode, RaidWaveConfig, RenderSnapshot, SeedHuntParams, SimEvent, SimulationWorld,
    SurvivalHealMode, build_raid_wave_match, run_boss_raid_with_max_ticks, starter_weapon_catalog,
};
use sim_render::hitstop::{
    HitstopTier, MINI_KO_HITSTOP_FRAMES, build_expanded_timeline, classify_tick_hitstop,
};
use sim_render::mesh::MeshBuilder;
use sim_render::palette::{
    BOSS_HUE_CONTRAST_MIN_DEG, ON_SURFACE, RAIDER_SQUAD_1V1_IRON_STEEL, RAIDER_SQUAD_1V2_COBALT,
    RAIDER_SQUAD_1V3_EMERALD, RAIDER_SQUAD_1V4_AMETHYST, RAIDER_SQUAD_1V5_OCHRE,
    RAIDER_SQUAD_1V6_CRIMSON_SLATE, hue_distance_deg, orb_palette_for_weapon, orb_palette_hue_deg,
    raider_squad_palette_for_boss, raider_squad_palette_for_boss_with_override,
    raider_squad_palettes_for_boss, resolve_contestant_orb_palettes, resolve_fighter_orb_palette,
};
use sim_render::{
    AnnouncerTrack, ArenaInteriorBounds, AspectRatio, AudioTrack, Camera2D, FxState,
    OffscreenRenderer, RaidFinaleSceneSpec, RaidIntroSceneSpec, RaidSpotlightSceneSpec,
    RaidTransitionSceneSpec, RenderConfig, RenderTheme, SceneAudioOptions, SfxKind,
    WinnerFollowThrough, build_raid_intro_scene_mesh, build_raid_intro_view_model,
    build_raid_spotlight_scene_mesh, build_raid_transition_scene_mesh, concat_segments_to_mp4,
    export_raid_finale_scene_to_mp4_with_frames, export_raid_intro_scene_to_mp4_with_frames,
    export_raid_spotlight_scene_to_mp4_with_frames,
    export_raid_transition_scene_to_mp4_with_frames, format_raider_grouped_roster_lines,
    format_raider_individual_labels, is_raid_layout, procedural_sfx::synthesize, raid_wave_clip_id,
    resolve_raid_spotlight_frames,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[test]
fn diagnostic_scene_filters_geometry_without_changing_full_scene() -> TestResult {
    use sim_render::scene::{
        DiagnosticLayerMode, PreviewSelection, build_scene_mesh_selected,
        build_scene_mesh_with_overlays,
    };

    let mut cfg = sim_core::build_duel_match_with_arena(
        48_209,
        "titan_bow",
        "primal_spear",
        ArenaPreset::ChamferedSquare,
    )?;
    cfg.rules.ultimates_enabled = true;
    cfg.rules.ultimate_mode = sim_core::UltimateMode::Signature;
    for contestant in &mut cfg.contestants {
        contestant.overrides = Some(FighterOverride {
            initial_ult_gauge: Some(100.0),
            ..FighterOverride::default()
        });
    }
    let mut world = SimulationWorld::try_new(&cfg)?;
    let snapshot = world.step_tick();
    let mut fx = FxState::default();
    fx.update_with_contestants(&snapshot, &cfg.contestants);
    let cam = Camera2D::fit_arena(RenderConfig::new(AspectRatio::Vertical9x16), &cfg.arena);
    let mut production = MeshBuilder::default();
    let mut selected = MeshBuilder::default();
    build_scene_mesh_with_overlays(
        &mut production,
        cam,
        &cfg.arena,
        &cfg.contestants,
        &snapshot,
        &fx,
        RenderTheme::Colosseum,
        None,
        None,
    );
    build_scene_mesh_selected(
        &mut selected,
        cam,
        &cfg.arena,
        &cfg.contestants,
        &snapshot,
        &fx,
        RenderTheme::Colosseum,
        None,
        None,
        None,
    );
    assert_eq!(production.vertex_bytes(), selected.vertex_bytes());
    assert_eq!(production.index_bytes(), selected.index_bytes());

    let runner_id = snapshot
        .signature_effects
        .first()
        .ok_or("missing signature")?
        .runner_id
        .as_str();
    let mut selection = PreviewSelection {
        runner_id,
        context_runner_id: None,
        mode: DiagnosticLayerMode::OverlayOnly,
        draw_signature: true,
        owner_projectiles: false,
        global_fx: false,
    };
    build_scene_mesh_selected(
        &mut selected,
        cam,
        &cfg.arena,
        &cfg.contestants,
        &snapshot,
        &fx,
        RenderTheme::Colosseum,
        None,
        None,
        Some(&selection),
    );
    assert!(selected.index_count() > 0);
    selection.draw_signature = false;
    build_scene_mesh_selected(
        &mut selected,
        cam,
        &cfg.arena,
        &cfg.contestants,
        &snapshot,
        &fx,
        RenderTheme::Colosseum,
        None,
        None,
        Some(&selection),
    );
    assert_eq!(selected.index_count(), 0);
    Ok(())
}

#[test]
fn diagnostic_signature_mesh_supports_all_weapons_in_both_aspects() -> TestResult {
    use sim_render::scene::{DiagnosticLayerMode, PreviewSelection, build_scene_mesh_selected};
    let pairs = [
        ("titan_bow", "primal_spear"),
        ("colosseum_gladius", "demon_katana"),
        ("dragon_slayer", "aegis_shield"),
        ("arcane_wand", "executioner_axe"),
    ];
    for (left, right) in pairs {
        let mut cfg = sim_core::build_duel_match_with_arena(
            48_209,
            left,
            right,
            ArenaPreset::ChamferedSquare,
        )?;
        cfg.rules.ultimates_enabled = true;
        cfg.rules.ultimate_mode = sim_core::UltimateMode::Signature;
        for contestant in &mut cfg.contestants {
            contestant.overrides = Some(FighterOverride {
                initial_ult_gauge: Some(100.0),
                ..FighterOverride::default()
            });
        }
        let mut world = SimulationWorld::try_new(&cfg)?;
        let snapshot = world.step_tick();
        let mut fx = FxState::default();
        fx.update_with_contestants(&snapshot, &cfg.contestants);
        assert_eq!(snapshot.signature_effects.len(), 2);
        for aspect in [AspectRatio::Widescreen16x9, AspectRatio::Vertical9x16] {
            let cam = Camera2D::fit_arena(RenderConfig::new(aspect), &cfg.arena);
            for effect in &snapshot.signature_effects {
                let selection = PreviewSelection {
                    runner_id: &effect.runner_id,
                    context_runner_id: None,
                    mode: DiagnosticLayerMode::OverlayOnly,
                    draw_signature: true,
                    owner_projectiles: false,
                    global_fx: false,
                };
                let mut mesh = MeshBuilder::default();
                build_scene_mesh_selected(
                    &mut mesh,
                    cam,
                    &cfg.arena,
                    &cfg.contestants,
                    &snapshot,
                    &fx,
                    RenderTheme::Colosseum,
                    None,
                    None,
                    Some(&selection),
                );
                assert!(mesh.index_count() > 0, "{} in {aspect:?}", effect.runner_id);
            }
        }
    }
    Ok(())
}

fn build_overlapping_duplicate_raid_fixture()
-> Result<(sim_core::MatchConfig, sim_core::RenderSnapshot, FxState), Box<dyn std::error::Error>> {
    use sim_core::{ProjectileKind, ProjectileState};
    let raid_cfg = BossRaidConfig {
        title: String::from("Duplicate Identity Isolation Test"),
        boss_weapon_id: String::from("executioner_axe"),
        boss_base_overrides: FighterOverride {
            size_scale: Some(1.45),
            role_hp_mult: Some(3.0),
            initial_ult_gauge: Some(100.0),
            ..FighterOverride::default()
        },
        raider_base_overrides: FighterOverride {
            initial_ult_gauge: Some(100.0),
            ..FighterOverride::default()
        },
        arena: ArenaPreset::ChamferedSquare,
        physics: PhysicsProfile::Bouncy,
        ultimates: true,
        ultimate_mode: sim_core::UltimateMode::Signature,
        raid_seed: 48_209,
        carry_over: RaidCarryOverMode::ResetPerWave,
        waves: vec![RaidWaveConfig {
            label: String::from("W1"),
            raider_weapon_ids: vec![
                String::from("colosseum_gladius"),
                String::from("colosseum_gladius"),
            ],
            arena_scale: Some(1.0),
            boss_overrides: None,
            raider_overrides: None,
            ..RaidWaveConfig::default()
        }],
        seed_hunt: sim_core::SeedHuntParams::default(),
        seed_overrides: BTreeMap::new(),
    };
    let match_cfg = build_raid_wave_match(&raid_cfg, 0, 48_209, None, None)?;
    let mut world = SimulationWorld::try_new(&match_cfg)?;
    let mut snapshot = world.step_tick();
    let mut fx = FxState::default();
    fx.update_with_contestants(&snapshot, &match_cfg.contestants);

    let raider_ids: Vec<String> = match_cfg
        .contestants
        .iter()
        .filter(|c| c.role == sim_core::FighterRole::Raider)
        .map(|c| c.id.clone())
        .collect();
    assert_eq!(raider_ids.len(), 2);
    let shared_pos = [1.5_f32, -0.5_f32];
    for body in &mut snapshot.bodies {
        if raider_ids.contains(&body.id) {
            body.position = shared_pos;
        }
    }
    for eff in &mut snapshot.signature_effects {
        if raider_ids.contains(&eff.runner_id) {
            eff.origin = shared_pos;
        }
    }
    for (idx, rid) in raider_ids.iter().enumerate() {
        snapshot.projectiles.push(ProjectileState {
            id: 101 + idx as u64,
            owner_id: rid.clone(),
            kind: ProjectileKind::CrescentSlash,
            x: 1.8,
            y: -0.5,
            vx: if idx == 0 { 9.0 } else { -9.0 },
            vy: 0.0,
            radius: 0.5,
            damage: 8.0,
            ttl_ticks: 40,
            remaining_bounces: 0,
            bounce_count: 0,
        });
    }
    Ok((match_cfg, snapshot, fx))
}

#[test]
fn diagnostic_mesh_masks_by_identity_not_coordinates_and_preserves_owner_projectiles() -> TestResult
{
    use sim_render::scene::{DiagnosticLayerMode, PreviewSelection, build_scene_mesh_selected};

    let (match_cfg, snapshot, fx) = build_overlapping_duplicate_raid_fixture()?;
    let raider_ids: Vec<&str> = match_cfg
        .contestants
        .iter()
        .filter(|c| c.role == sim_core::FighterRole::Raider)
        .map(|c| c.id.as_str())
        .collect();
    let (r1, r2) = (raider_ids[0], raider_ids[1]);
    let cam = Camera2D::fit_arena_with_clearance(
        RenderConfig::new(AspectRatio::Vertical9x16),
        &match_cfg.arena,
        sim_render::RAID_9X16_CLEARANCE,
    );
    let sel_r1 = PreviewSelection {
        runner_id: r1,
        context_runner_id: None,
        mode: DiagnosticLayerMode::OverlayOnly,
        draw_signature: true,
        owner_projectiles: false,
        global_fx: false,
    };
    let mut mesh_a = MeshBuilder::default();
    build_scene_mesh_selected(
        &mut mesh_a,
        cam,
        &match_cfg.arena,
        &match_cfg.contestants,
        &snapshot,
        &fx,
        RenderTheme::Colosseum,
        None,
        None,
        Some(&sel_r1),
    );
    assert!(mesh_a.index_count() > 0);

    // Mutate overlapping duplicate raider r2: r1's isolated mesh stays byte-identical.
    let mut mutated = snapshot.clone();
    for eff in &mut mutated.signature_effects {
        if eff.runner_id == r2 {
            eff.angle_rad += 1.25;
            eff.radius_m += 2.0;
        }
    }
    let mut mesh_b = MeshBuilder::default();
    build_scene_mesh_selected(
        &mut mesh_b,
        cam,
        &match_cfg.arena,
        &match_cfg.contestants,
        &mutated,
        &fx,
        RenderTheme::Colosseum,
        None,
        None,
        Some(&sel_r1),
    );
    assert_eq!(mesh_a.vertex_bytes(), mesh_b.vertex_bytes());
    assert_eq!(mesh_a.index_bytes(), mesh_b.index_bytes());

    // Contextual owner-projectiles emits ONLY r1's projectile (ignoring overlapping r2 projectile).
    let sel_r1_proj = PreviewSelection {
        owner_projectiles: true,
        ..sel_r1
    };
    let mut mesh_proj = MeshBuilder::default();
    build_scene_mesh_selected(
        &mut mesh_proj,
        cam,
        &match_cfg.arena,
        &match_cfg.contestants,
        &snapshot,
        &fx,
        RenderTheme::Colosseum,
        None,
        None,
        Some(&sel_r1_proj),
    );
    assert!(mesh_proj.index_count() > mesh_a.index_count());
    let mut without_r2_proj = snapshot;
    without_r2_proj.projectiles.retain(|p| p.owner_id != r2);
    let mut mesh_proj_no_r2 = MeshBuilder::default();
    build_scene_mesh_selected(
        &mut mesh_proj_no_r2,
        cam,
        &match_cfg.arena,
        &match_cfg.contestants,
        &without_r2_proj,
        &fx,
        RenderTheme::Colosseum,
        None,
        None,
        Some(&sel_r1_proj),
    );
    assert_eq!(mesh_proj.vertex_bytes(), mesh_proj_no_r2.vertex_bytes());
    assert_eq!(mesh_proj.index_bytes(), mesh_proj_no_r2.index_bytes());
    Ok(())
}

#[test]
fn diagnostic_mesh_suppresses_inactive_aura_and_uses_surface_clear_color() -> TestResult {
    use sim_render::scene::{DiagnosticLayerMode, PreviewSelection, build_scene_mesh_selected};

    let (match_cfg, snapshot, fx) = build_overlapping_duplicate_raid_fixture()?;
    let boss = match_cfg
        .contestants
        .iter()
        .find(|c| c.role == sim_core::FighterRole::RaidBoss)
        .ok_or("missing boss")?
        .id
        .as_str();
    let cam = Camera2D::fit_arena_with_clearance(
        RenderConfig::new(AspectRatio::Vertical9x16),
        &match_cfg.arena,
        sim_render::RAID_9X16_CLEARANCE,
    );
    let sel_boss_active = PreviewSelection {
        runner_id: boss,
        context_runner_id: None,
        mode: DiagnosticLayerMode::IsolatedCast,
        draw_signature: true,
        owner_projectiles: false,
        global_fx: false,
    };
    let sel_boss_suppressed = PreviewSelection {
        draw_signature: false,
        ..sel_boss_active
    };
    let mut mesh_boss_on = MeshBuilder::default();
    let mut mesh_boss_off = MeshBuilder::default();
    build_scene_mesh_selected(
        &mut mesh_boss_on,
        cam,
        &match_cfg.arena,
        &match_cfg.contestants,
        &snapshot,
        &fx,
        RenderTheme::Colosseum,
        None,
        None,
        Some(&sel_boss_active),
    );
    build_scene_mesh_selected(
        &mut mesh_boss_off,
        cam,
        &match_cfg.arena,
        &match_cfg.contestants,
        &snapshot,
        &fx,
        RenderTheme::Colosseum,
        None,
        None,
        Some(&sel_boss_suppressed),
    );
    assert!(mesh_boss_off.index_count() > 0);
    assert!(mesh_boss_on.index_count() > mesh_boss_off.index_count());

    // Confirm neutral SURFACE clear color matches `render_custom_frame` (empty SURFACE pass) bit-exact.
    let mut renderer = OffscreenRenderer::try_new(RenderConfig::new(AspectRatio::Vertical9x16))?;
    let expected_surface = renderer.render_custom_frame(|_, _| {})?[..4].to_vec();
    let rgba = renderer.render_frame_selected(
        &match_cfg.arena,
        &match_cfg.contestants,
        &snapshot,
        &fx,
        None,
        None,
        Some(&sel_boss_active),
    )?;
    assert_eq!(&rgba[..4], expected_surface.as_slice());
    Ok(())
}

#[test]
fn diagnostic_overlay_reflects_empowered_state_transition_on_display_snapshot() -> TestResult {
    use sim_render::scene::{DiagnosticLayerMode, PreviewSelection, build_scene_mesh_selected};

    let mut cfg = sim_core::build_duel_match_with_arena(
        48_209,
        "executioner_axe",
        "aegis_shield",
        ArenaPreset::ChamferedSquare,
    )?;
    cfg.rules.ultimates_enabled = true;
    cfg.rules.ultimate_mode = sim_core::UltimateMode::Signature;
    cfg.contestants[0].overrides = Some(FighterOverride {
        initial_ult_gauge: Some(100.0),
        initial_hp: Some(150.0),
        enrage_hp_threshold: Some(0.99),
        ..FighterOverride::default()
    });
    let mut world = SimulationWorld::try_new(&cfg)?;
    let mut snap = None;
    for _ in 0..60 {
        let candidate = world.step_tick();
        if candidate.signature_effects.iter().any(|e| {
            e.runner_id == "executioner_axe"
                && e.phase == sim_core::SignaturePhase::Active
                && e.empowered
                && e.step_index >= 1
        }) {
            snap = Some(candidate);
            break;
        }
    }
    let snap = snap.ok_or("expected empowered GuillotineRampage step_index >= 1 snapshot")?;
    let fx = FxState::default();
    let cam = Camera2D::fit_arena(RenderConfig::new(AspectRatio::Vertical9x16), &cfg.arena);
    let sel = PreviewSelection {
        runner_id: "executioner_axe",
        context_runner_id: None,
        mode: DiagnosticLayerMode::OverlayOnly,
        draw_signature: true,
        owner_projectiles: false,
        global_fx: false,
    };

    let mut normal_snap = snap.clone();
    for eff in &mut normal_snap.signature_effects {
        eff.empowered = false;
    }
    let mut empowered_snap = snap;
    for eff in &mut empowered_snap.signature_effects {
        eff.empowered = true;
    }

    let mut mesh_normal = MeshBuilder::default();
    let mut mesh_empowered = MeshBuilder::default();
    build_scene_mesh_selected(
        &mut mesh_normal,
        cam,
        &cfg.arena,
        &cfg.contestants,
        &normal_snap,
        &fx,
        RenderTheme::Colosseum,
        None,
        None,
        Some(&sel),
    );
    build_scene_mesh_selected(
        &mut mesh_empowered,
        cam,
        &cfg.arena,
        &cfg.contestants,
        &empowered_snap,
        &fx,
        RenderTheme::Colosseum,
        None,
        None,
        Some(&sel),
    );
    assert!(mesh_normal.index_count() > 0);
    assert!(
        mesh_empowered.index_count() > mesh_normal.index_count(),
        "empowered Guillotine Rampage shockwave must emit additional geometry on display snapshot"
    );
    Ok(())
}

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "sim_render_boss_raid_{tag}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn preset_s7_boss_raid_config() -> BossRaidConfig {
    let boss_overrides = FighterOverride {
        size_scale: Some(1.30),
        role_hp_mult: Some(3.60),
        ult_gain_mult: Some(0.50),
        passive_scaling_mult: Some(0.55),
        damage_mult: Some(1.08),
        enrage_hp_threshold: Some(0.50),
        enrage_spin_mult: Some(1.10),
        enrage_ult_gain_mult: Some(1.15),
        ..FighterOverride::default()
    };
    BossRaidConfig {
        title: String::from("SEASON 2 CHAMPION BOSS RAID"),
        boss_weapon_id: String::from("executioner_axe"),
        boss_base_overrides: boss_overrides,
        raider_base_overrides: FighterOverride::default(),
        arena: ArenaPreset::ChamferedSquare,
        physics: PhysicsProfile::Bouncy,
        ultimates: true,
        ultimate_mode: sim_core::UltimateMode::Classic,
        raid_seed: 2026,
        carry_over: RaidCarryOverMode::Survival {
            heal_mode: SurvivalHealMode::PctMissingHp { pct: 0.30 },
            carry_ult_gauge: false,
            stop_on_boss_defeat: true,
        },
        waves: vec![
            RaidWaveConfig {
                label: String::from("W1"),
                raider_weapon_ids: vec![
                    String::from("colosseum_gladius"),
                    String::from("primal_spear"),
                ],
                arena_scale: Some(1.00),
                boss_overrides: None,
                raider_overrides: None,
                ..RaidWaveConfig::default()
            },
            RaidWaveConfig {
                label: String::from("W2"),
                raider_weapon_ids: vec![String::from("demon_katana"), String::from("titan_bow")],
                arena_scale: Some(1.00),
                boss_overrides: None,
                raider_overrides: None,
                ..RaidWaveConfig::default()
            },
            RaidWaveConfig {
                label: String::from("W3"),
                raider_weapon_ids: vec![
                    String::from("aegis_shield"),
                    String::from("arcane_wand"),
                    String::from("dragon_slayer"),
                ],
                arena_scale: Some(1.15),
                boss_overrides: None,
                raider_overrides: None,
                ..RaidWaveConfig::default()
            },
            RaidWaveConfig {
                label: String::from("W4"),
                raider_weapon_ids: vec![
                    String::from("demon_katana"),
                    String::from("aegis_shield"),
                    String::from("titan_bow"),
                    String::from("arcane_wand"),
                ],
                arena_scale: Some(1.20),
                boss_overrides: None,
                raider_overrides: None,
                ..RaidWaveConfig::default()
            },
        ],
        seed_overrides: BTreeMap::new(),
        seed_hunt: SeedHuntParams::default(),
    }
}

fn raid_1v4_match_config() -> Result<MatchConfig, Box<dyn std::error::Error>> {
    let raid = preset_s7_boss_raid_config();
    Ok(build_raid_wave_match(&raid, 3, 2026, None, None)?)
}

fn empty_snapshot(tick: u32, bodies: Vec<BodySnapshot>) -> RenderSnapshot {
    RenderSnapshot {
        tick: u64::from(tick),
        elapsed_secs: f32::from(u16::try_from(tick).unwrap_or(0)) / 60.0,
        hit_stop_ticks: 0,
        bodies,
        prefabs: Vec::new(),
        projectiles: Vec::new(),
        events: Vec::new(),
        script_warnings: Vec::new(),
        stats: MatchStats::default(),
        ultimate_mode: sim_core::UltimateMode::Classic,
        signature_effects: Vec::new(),
    }
}

fn mock_body(id: &str, team: u8, role: FighterRole, pos: [f32; 2], hp: f32) -> BodySnapshot {
    BodySnapshot {
        id: id.to_owned(),
        position: pos,
        velocity: [3.0, -2.0],
        rotation_rad: 0.2,
        angular_velocity: 4.0,
        hp,
        max_hp: 200.0,
        eliminated: hp <= 0.0,
        weapon_angle: 0.5,
        weapon_scale: 1.0,
        current_damage: 14.0,
        stacks: 0,
        ultimate_gauge: 40.0,
        ultimate_active_ticks: 0,
        ultimate_duration_ticks: 180,
        ultimate_enabled: true,
        damage_dealt: 0.0,
        parry_count: 0,
        ultimate_activations: 0,
        team_id: Some(team),
        role,
        body_radius: if role == FighterRole::RaidBoss {
            0.715
        } else {
            0.55
        },
        enraged: false,
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn mini_ko_is_separated_from_final_ko_in_hitstop_timeline_and_fx() -> TestResult {
    let cfg = raid_1v4_match_config()?;

    let s0 = empty_snapshot(
        0,
        vec![
            mock_body(
                "boss",
                BOSS_TEAM_ID,
                FighterRole::RaidBoss,
                [-2.0, 0.0],
                900.0,
            ),
            mock_body("r1", RAIDER_TEAM_ID, FighterRole::Raider, [2.0, 1.0], 5.0),
            mock_body(
                "r2",
                RAIDER_TEAM_ID,
                FighterRole::Raider,
                [2.0, -1.0],
                180.0,
            ),
        ],
    );

    let mut s1 = s0.clone();
    s1.tick = 1;
    s1.bodies[1].hp = 0.0;
    s1.bodies[1].eliminated = true;
    s1.stats.is_finished = false;
    s1.events = vec![
        SimEvent::Impact {
            tick: 1,
            attacker_id: String::from("boss"),
            defender_id: String::from("r2"),
            damage: 10.0,
            position: [2.0, -1.0],
        },
        SimEvent::Impact {
            tick: 1,
            attacker_id: String::from("boss"),
            defender_id: String::from("r1"),
            damage: 28.0,
            position: [2.0, 1.0],
        },
        SimEvent::Eliminated {
            tick: 1,
            runner_id: String::from("r1"),
            killer_id: Some(String::from("boss")),
            position: [2.0, 1.0],
        },
    ];

    let mut s2 = s1.clone();
    s2.tick = 2;
    s2.bodies[0].hp = 440.0;
    s2.bodies[0].enraged = true;
    s2.events = vec![SimEvent::Enraged {
        tick: 2,
        runner_id: String::from("boss"),
        hp_ratio: 0.48,
        position: [-2.0, 0.0],
    }];

    let mut s3 = s2.clone();
    s3.tick = 3;
    s3.bodies[2].hp = 0.0;
    s3.bodies[2].eliminated = true;
    s3.stats.is_finished = true;
    s3.stats.winner_id = Some(String::from("boss"));
    s3.stats.winning_team = Some(BOSS_TEAM_ID);
    s3.events = vec![
        SimEvent::Impact {
            tick: 3,
            attacker_id: String::from("boss"),
            defender_id: String::from("r2"),
            damage: 32.0,
            position: [2.0, -1.0],
        },
        SimEvent::Eliminated {
            tick: 3,
            runner_id: String::from("r2"),
            killer_id: Some(String::from("boss")),
            position: [2.0, -1.0],
        },
    ];

    let trig_mini = classify_tick_hitstop(Some(&s0), &s1);
    assert_eq!(trig_mini.tier, HitstopTier::MiniKo);
    assert_eq!(trig_mini.victim_id.as_deref(), Some("r1"));
    assert!(
        (trig_mini.damage - 28.0).abs() < 1e-3,
        "same_tick_impact must match defender_id == runner_id (expected 28.0, got {})",
        trig_mini.damage
    );

    let trig_final = classify_tick_hitstop(Some(&s2), &s3);
    assert_eq!(trig_final.tier, HitstopTier::Ko);

    let timeline = build_expanded_timeline(
        &[s0.clone(), s1.clone(), s2.clone(), s3.clone()],
        0,
        Some(3),
    );
    let e1 = timeline.entry_for_sim_index(1).ok_or("missing entry 1")?;
    assert!(
        e1.is_mini_ko_split,
        "tick 1 must be marked is_mini_ko_split"
    );
    assert!(
        !e1.is_ko_split,
        "tick 1 must NOT be marked final is_ko_split"
    );
    assert_eq!(e1.extra_holds, MINI_KO_HITSTOP_FRAMES);
    assert_eq!(
        e1.slowmo_frames, 1,
        "Mini-KO must not trigger slow-mo lead-in"
    );

    let e3 = timeline.entry_for_sim_index(3).ok_or("missing entry 3")?;
    assert!(e3.is_ko_split, "tick 3 must be marked final is_ko_split");
    assert!(!e3.is_mini_ko_split);

    let mut fx = FxState::default();
    fx.update_with_contestants(&s0, &cfg.contestants);
    fx.update_with_contestants(&s1, &cfg.contestants);
    assert!(
        fx.ko_banner.is_none(),
        "Mini-KO must never set persistent ko_banner"
    );
    assert!(
        fx.callouts.iter().any(|c| c.text == "1 DOWN!"),
        "Mini-KO must emit `1 DOWN!` callout, got {:?}",
        fx.callouts
    );

    fx.update_with_contestants(&s2, &cfg.contestants);
    assert!(
        fx.callouts.iter().any(|c| c.text == "PHASE 2!"),
        "SimEvent::Enraged must emit `PHASE 2!` callout, got {:?}",
        fx.callouts
    );

    fx.update_with_contestants(&s3, &cfg.contestants);
    assert_eq!(fx.ko_banner.as_deref(), Some("KO!"));
    Ok(())
}

#[test]
fn multi_survivor_follow_through_animates_all_living_raiders() -> TestResult {
    let cfg = raid_1v4_match_config()?;
    let mut ko_snap = empty_snapshot(
        100,
        vec![
            mock_body(
                &cfg.contestants[0].id,
                BOSS_TEAM_ID,
                FighterRole::RaidBoss,
                [-2.0, 0.0],
                0.0,
            ),
            mock_body(
                &cfg.contestants[1].id,
                RAIDER_TEAM_ID,
                FighterRole::Raider,
                [1.5, 1.5],
                120.0,
            ),
            mock_body(
                &cfg.contestants[2].id,
                RAIDER_TEAM_ID,
                FighterRole::Raider,
                [1.5, 0.0],
                95.0,
            ),
            mock_body(
                &cfg.contestants[3].id,
                RAIDER_TEAM_ID,
                FighterRole::Raider,
                [1.5, -1.5],
                80.0,
            ),
        ],
    );
    ko_snap.stats.is_finished = true;
    ko_snap.stats.winner_id = Some(cfg.contestants[1].id.clone());
    ko_snap.stats.winning_team = Some(RAIDER_TEAM_ID);

    let bounds = ArenaInteriorBounds::from_arena(&cfg.arena, &ko_snap);
    let mut omegas = BTreeMap::new();
    omegas.insert(cfg.contestants[1].id.clone(), 12.0_f32);
    omegas.insert(cfg.contestants[2].id.clone(), -10.0_f32);
    omegas.insert(cfg.contestants[3].id.clone(), 8.0_f32);

    let mut ft =
        WinnerFollowThrough::new_multi(&ko_snap, &cfg.contestants, bounds.clone(), &omegas, 60)
            .ok_or("expected multi-survivor follow-through")?;
    assert_eq!(ft.survivor_count(), 3);

    let initial_angles: Vec<f32> = ko_snap.bodies[1..].iter().map(|b| b.weapon_angle).collect();
    let mut display = ko_snap.clone();
    for _ in 0..10 {
        ft.apply_frame(&mut display);
    }
    for (idx, body) in display.bodies[1..].iter().enumerate() {
        assert!(
            (body.weapon_angle - initial_angles[idx]).abs() > 0.05,
            "survivor {} weapon must rotate during follow-through",
            body.id
        );
        assert!(
            bounds.contains_circle(body.position, body.body_radius),
            "survivor {} must remain inside arena interior bounds",
            body.id
        );
    }
    Ok(())
}

#[test]
fn mini_ko_sfx_recipe_is_distinct_shorter_and_mixed_for_mini_ko_tier() {
    assert_eq!(SfxKind::MiniKo.duration_ms(), 320);
    assert!(SfxKind::MiniKo.len_samples() < SfxKind::KoFinish.len_samples());
    let mono = synthesize(SfxKind::MiniKo, sim_render::SfxParams::default(), 42);
    assert_eq!(mono.len(), SfxKind::MiniKo.len_samples());
    let peak = mono.iter().copied().map(f32::abs).fold(0.0_f32, f32::max);
    assert!(peak > 0.3, "MiniKo SFX must be audible, peak={peak}");

    let elim = vec![SimEvent::Eliminated {
        tick: 10,
        runner_id: String::from("r1"),
        killer_id: Some(String::from("boss")),
        position: [0.0, 0.0],
    }];
    let mut mini_track = AudioTrack::with_seed(120, 7);
    mini_track.mix_frame_events_with_tier(10, &elim, 10.0, HitstopTier::MiniKo);
    let mut final_track = AudioTrack::with_seed(120, 7);
    final_track.mix_frame_events_with_tier(10, &elim, 10.0, HitstopTier::Ko);

    // At +350..+450 ms after frame 10, MiniKo (320 ms) is strictly silent while KoFinish (950 ms) rings.
    let probe_start = (8_000 + 16_800) * 2;
    let probe_end = (8_000 + 21_600) * 2;
    let mini_tail = mini_track.samples()[probe_start..probe_end]
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0_f32, f32::max);
    let final_tail = final_track.samples()[probe_start..probe_end]
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0_f32, f32::max);
    assert!(
        mini_tail < 1e-4,
        "MiniKo (320 ms) should be silent at +350..450 ms, got {mini_tail}"
    );
    assert!(
        final_tail > 0.01,
        "KoFinish (950 ms) should still ring at +350..450 ms, got {final_tail}"
    );
}

#[test]
fn arrow_glyphs_render_non_blank_and_four_clone_hues_stay_widely_separated() -> TestResult {
    let cam = Camera2D::screen_only(RenderConfig::new(AspectRatio::Widescreen16x9));
    let mut right_arrow_mesh = MeshBuilder::default();
    right_arrow_mesh.push_screen_text(cam, ">", 100.0, 100.0, 4.0, ON_SURFACE, None);
    assert!(
        right_arrow_mesh.index_count() > 0,
        "`>` glyph must emit visible triangles for `HP CARRIED: X -> Y`"
    );

    let mut left_arrow_mesh = MeshBuilder::default();
    left_arrow_mesh.push_screen_text(cam, "<", 100.0, 100.0, 4.0, ON_SURFACE, None);
    assert!(
        left_arrow_mesh.index_count() > 0,
        "`<` glyph must emit visible triangles"
    );

    let mut apostrophe_mesh = MeshBuilder::default();
    apostrophe_mesh.push_screen_text(cam, "'", 100.0, 100.0, 4.0, ON_SURFACE, None);
    assert!(
        apostrophe_mesh.index_count() > 0,
        "`'` apostrophe glyph must emit visible triangles for `RAIDERS KO'D`"
    );

    let mut bullet_mesh = MeshBuilder::default();
    bullet_mesh.push_screen_text(cam, "\u{2022}", 100.0, 100.0, 4.0, ON_SURFACE, None);
    assert!(
        bullet_mesh.index_count() > 0,
        "`•` bullet glyph must emit visible triangles for spotlight stat labels"
    );

    // Verify 4 identical FFA (`FighterRole::Normal`) clones spread evenly (~90 deg apart).
    let katana = starter_weapon_catalog()
        .into_iter()
        .find(|w| w.id == "demon_katana")
        .ok_or("demon_katana missing from catalog")?;
    let clones: Vec<ContestantConfig> = (1..=4)
        .map(|i| ContestantConfig {
            id: format!("clone_{i}"),
            spawn_node_id: format!("spawn_{i}"),
            weapon: katana.clone(),
            ultimate_override: None,
            team_id: None,
            role: FighterRole::Normal,
            overrides: None,
        })
        .collect();
    let cmap: BTreeMap<&str, &ContestantConfig> =
        clones.iter().map(|c| (c.id.as_str(), c)).collect();
    let ordered: Vec<&str> = clones.iter().map(|c| c.id.as_str()).collect();
    let resolved = resolve_contestant_orb_palettes(&ordered, &cmap);
    let hues: Vec<f32> = ordered
        .iter()
        .map(|id| orb_palette_hue_deg(resolved[id]))
        .collect();
    for i in 0..hues.len() {
        for j in (i + 1)..hues.len() {
            let raw = (hues[i] - hues[j]).abs();
            let dist = raw.min(360.0 - raw);
            assert!(
                dist >= 80.0,
                "4-clone hues must stay separated by >= 80 deg, got {dist:.1} between {:?} ({:?})",
                (i, j),
                hues
            );
        }
    }
    Ok(())
}

#[test]
fn raid_1v4_offscreen_render_16x9_and_9x16_respects_shorts_safe_zone() -> TestResult {
    let cfg = raid_1v4_match_config()?;
    let compiled = CompiledMatch::try_new(&cfg)?;
    let mut world = SimulationWorld::from_compiled(&compiled, 2026)?;
    let mut snap = world.snapshot();
    let mut fx = FxState::default();
    for _ in 0..12 {
        snap = world.step_tick();
        fx.update_with_contestants(&snap, &cfg.contestants);
    }
    snap.bodies[0].enraged = true;
    snap.bodies[1].hp = 0.0;
    snap.bodies[1].eliminated = true;
    assert!(is_raid_layout(&cfg.contestants, &snap));

    let mut r16 = OffscreenRenderer::try_new(RenderConfig::new(AspectRatio::Widescreen16x9))?;
    let rgba16 = r16.render_frame_with_banner(
        &cfg.arena,
        &cfg.contestants,
        &snap,
        &fx,
        Some("WAVE 4 OF 4"),
    )?;
    assert_eq!(rgba16.len(), 1920 * 1080 * 4);

    let mut r9 = OffscreenRenderer::try_new(
        RenderConfig::new(AspectRatio::Vertical9x16).with_theme(RenderTheme::Dark),
    )?;
    let rgba9 = r9.render_frame_with_banner(&cfg.arena, &cfg.contestants, &snap, &fx, None)?;
    assert_eq!(rgba9.len(), 1080 * 1920 * 4);

    let bg = [rgba9[8], rgba9[9], rgba9[10]];
    let mut right_margin_leaks = 0_usize;
    for y in 1270..1498 {
        for x in 901..1080 {
            let off = (y * 1080 + x) * 4;
            let px = [rgba9[off], rgba9[off + 1], rgba9[off + 2]];
            if px != bg {
                right_margin_leaks += 1;
            }
        }
    }
    assert_eq!(
        right_margin_leaks, 0,
        "9:16 Raider HUD must have ZERO pixels past x = 900 (YouTube Shorts right button column)"
    );

    let mut bottom_safe_leaks = 0_usize;
    for y in 1477..1920 {
        for x in 0..1080 {
            let off = (y * 1080 + x) * 4;
            let px = [rgba9[off], rgba9[off + 1], rgba9[off + 2]];
            if px != bg {
                bottom_safe_leaks += 1;
            }
        }
    }
    assert_eq!(
        bottom_safe_leaks, 0,
        "9:16 Raider HUD must have ZERO pixels below y = 1476 (bottom safe zone)"
    );

    let mut raider_pixels = 0_usize;
    for y in 1280..1470 {
        for x in 40..895 {
            let off = (y * 1080 + x) * 4;
            let px = [rgba9[off], rgba9[off + 1], rgba9[off + 2]];
            if px != bg {
                raider_pixels += 1;
            }
        }
    }
    assert!(
        raider_pixels > 50_000,
        "expected rich Raider Squad mini-cards inside safe strip, got {raider_pixels} pixels"
    );
    Ok(())
}

fn ffprobe_stream_duration(path: &Path, selector: &str) -> Result<f64, Box<dyn std::error::Error>> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            selector,
            "-show_entries",
            "stream=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(path)
        .output()?;
    assert!(
        out.status.success(),
        "ffprobe failed for {}",
        path.display()
    );
    Ok(String::from_utf8_lossy(&out.stdout).trim().parse::<f64>()?)
}

#[test]
#[allow(clippy::too_many_lines)]
fn raid_16x9_scenes_concat_and_ffprobe_zero_av_drift() -> TestResult {
    let dir = temp_dir("scenes_concat")?;
    let raid_cfg = preset_s7_boss_raid_config();
    let run = run_boss_raid_with_max_ticks(&raid_cfg, Some(180))?;

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .ok_or("workspace root not found")?
        .to_path_buf();
    let voice_dir = repo_root.join("assets").join("voice_bank_kuro");
    let bgm_path = repo_root.join("assets").join("bgm").join("colosseum.mp3");
    let voice_opt = voice_dir.is_dir().then_some(voice_dir.as_path());
    let audio = SceneAudioOptions {
        bgm_path: bgm_path.is_file().then_some(bgm_path),
        bgm_start_secs: 0.0,
        ..SceneAudioOptions::default()
    };

    if let Some(vdir) = voice_opt {
        let intro_track = AnnouncerTrack::assemble_raid_intro(vdir, 240, "executioner_axe");
        assert!(
            intro_track.clips_loaded() >= 2,
            "expected `boss_raid + <boss>` (or fallback `<boss> + champion`) clips from voice_bank_kuro"
        );
        let spot_track = AnnouncerTrack::assemble_raid_spotlight(
            vdir,
            180,
            3,
            raid_cfg.waves.len(),
            "executioner_axe",
        );
        assert_eq!(
            spot_track.clips_loaded(),
            1,
            "RaidSpotlightScene on voice_bank_kuro must load exactly 1 clip (`final_wave`/`wave_N`/`<boss>`)"
        );
        let spot_frames =
            resolve_raid_spotlight_frames(Some(vdir), 0, raid_cfg.waves.len(), "executioner_axe");
        assert!(spot_frames >= 180);
    }

    let mut renderer = OffscreenRenderer::try_new(RenderConfig::new(AspectRatio::Widescreen16x9))?;

    let intro_mp4 = dir.join("01_intro.mp4");
    let spot_mp4 = dir.join("02_spotlight.mp4");
    let trans_mp4 = dir.join("03_transition.mp4");
    let finale_mp4 = dir.join("04_finale.mp4");

    export_raid_intro_scene_to_mp4_with_frames(
        &mut renderer,
        &RaidIntroSceneSpec { config: &raid_cfg },
        30,
        voice_opt,
        &audio,
        &intro_mp4,
    )?;
    export_raid_spotlight_scene_to_mp4_with_frames(
        &mut renderer,
        &RaidSpotlightSceneSpec {
            config: &raid_cfg,
            wave_index: 3,
            boss_hp_start: 620.0,
            boss_max_hp: 1110.0,
        },
        30,
        voice_opt,
        &audio,
        &spot_mp4,
    )?;
    export_raid_transition_scene_to_mp4_with_frames(
        &mut renderer,
        &RaidTransitionSceneSpec {
            config: &raid_cfg,
            completed_wave_index: 0,
            boss_hp_before_heal: 540.0,
            boss_hp_healed: 171.0,
            boss_hp_after_heal: 711.0,
            boss_max_hp: 1110.0,
        },
        30,
        voice_opt,
        &audio,
        &trans_mp4,
    )?;
    export_raid_finale_scene_to_mp4_with_frames(
        &mut renderer,
        &RaidFinaleSceneSpec { run: &run },
        30,
        voice_opt,
        &audio,
        &finale_mp4,
    )?;

    for seg in [&intro_mp4, &spot_mp4, &trans_mp4, &finale_mp4] {
        let seg_v = ffprobe_stream_duration(seg, "v:0")?;
        let seg_a = ffprobe_stream_duration(seg, "a:0")?;
        let seg_drift_ms = (seg_v - seg_a).abs() * 1000.0;
        assert!(
            seg_drift_ms < 0.001,
            "Raid scene {} must have exact 0.000 ms A/V drift (v={seg_v:.6}s, a={seg_a:.6}s, drift={seg_drift_ms:.4} ms)",
            seg.display()
        );
    }

    let list_path = dir.join("concat.txt");
    let mut list_content = String::new();
    for seg in [&intro_mp4, &spot_mp4, &trans_mp4, &finale_mp4] {
        let _ = writeln!(
            list_content,
            "file '{}'",
            seg.to_string_lossy().replace('\\', "/")
        );
    }
    fs::write(&list_path, list_content)?;
    let merged_mp4 = dir.join("merged_raid_scenes.mp4");
    concat_segments_to_mp4(&list_path, &merged_mp4)?;

    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels,duration",
            "-of",
            "compact=p=0:nk=1",
        ])
        .arg(&merged_mp4)
        .output()?;
    assert!(probe.status.success(), "ffprobe must succeed");
    let out = String::from_utf8_lossy(&probe.stdout);
    let mut video_dur = None;
    let mut audio_dur = None;
    for line in out.lines() {
        let cols: Vec<&str> = line.split('|').collect();
        if cols.contains(&"video") {
            assert!(line.contains("h264"), "expected h264 video stream: {line}");
            assert!(line.contains("1920|1080"), "expected 1920x1080: {line}");
            assert!(line.contains("60/1"), "expected 60 fps: {line}");
            video_dur = cols.last().and_then(|s| s.parse::<f64>().ok());
        } else if cols.contains(&"audio") {
            assert!(line.contains("aac"), "expected aac audio stream: {line}");
            assert!(line.contains("48000"), "expected 48000 Hz audio: {line}");
            audio_dur = cols.last().and_then(|s| s.parse::<f64>().ok());
        }
    }
    let vd = video_dur.ok_or("missing video duration")?;
    let ad = audio_dur.ok_or("missing audio duration")?;
    assert!(
        (vd - 2.0).abs() < 0.001,
        "concatenated 4x30f video must be exact 2.000s, got {vd:.6}s"
    );
    let drift_ms = (vd - ad).abs() * 1000.0;
    assert!(
        drift_ms <= 25.0,
        "stream-copy concat A/V drift must stay within 1 AAC frame (<=25ms), got {drift_ms:.3} ms"
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn smooth_60fps_feel_eliminates_arena_shake_and_isolates_orb_jitter_in_1v1_and_1v4() -> TestResult {
    // 1. 1v4 Boss Raid: regular Parry / WeaponImpact / Heavy Impact / ProjectileHit / WallSlam /
    //    UltimateActivated all return HitstopTier::None, zero global shake/punch, and apply local
    //    `orb_jitter` strictly to the involved runner(s) while leaving all other orbs at (0, 0).
    let cfg = raid_1v4_match_config()?;
    let boss_id = cfg.contestants[0].id.clone();
    let r1_id = cfg.contestants[1].id.clone();
    let r2_id = cfg.contestants[2].id.clone();
    let r3_id = cfg.contestants[3].id.clone();
    let r4_id = cfg.contestants[4].id.clone();

    let base = empty_snapshot(
        10,
        vec![
            mock_body(
                &boss_id,
                BOSS_TEAM_ID,
                FighterRole::RaidBoss,
                [-3.0, 0.0],
                900.0,
            ),
            mock_body(
                &r1_id,
                RAIDER_TEAM_ID,
                FighterRole::Raider,
                [1.5, 2.5],
                200.0,
            ),
            mock_body(
                &r2_id,
                RAIDER_TEAM_ID,
                FighterRole::Raider,
                [2.2, 0.8],
                200.0,
            ),
            mock_body(
                &r3_id,
                RAIDER_TEAM_ID,
                FighterRole::Raider,
                [2.2, -1.2],
                200.0,
            ),
            mock_body(
                &r4_id,
                RAIDER_TEAM_ID,
                FighterRole::Raider,
                [1.5, -2.8],
                200.0,
            ),
        ],
    );

    // 1a. WeaponImpact on r1 only: r1 jitters locally, boss & r2/r3/r4 stay exactly [0.0, 0.0].
    let mut s_hit = base.clone();
    s_hit.tick = 11;
    s_hit.events = vec![SimEvent::Impact {
        tick: 11,
        attacker_id: boss_id.clone(),
        defender_id: r1_id.clone(),
        damage: 10.0,
        position: [1.0, 2.3],
    }];
    let trig_hit = classify_tick_hitstop(Some(&base), &s_hit);
    assert_eq!(trig_hit.tier, HitstopTier::None);
    let mut fx = FxState::default();
    fx.update_with_contestants_and_hitstop(&s_hit, &cfg.contestants, trig_hit);
    assert!(fx.shake_intensity.abs() < 1e-6);
    assert_eq!(fx.camera_punch_px, [0.0, 0.0]);
    let norm_amp = fx.orb_jitter_offset_m(&r1_id);
    assert!(
        norm_amp[0].hypot(norm_amp[1]) > 0.03,
        "hit victim must jitter locally: {norm_amp:?}"
    );
    for uninvolved in [&boss_id, &r2_id, &r3_id, &r4_id] {
        assert_eq!(
            fx.orb_jitter_offset_m(uninvolved),
            [0.0, 0.0],
            "uninvolved orb {uninvolved} must have zero orb_jitter"
        );
    }

    // 1b. Heavy WallSlam on r2: stronger jitter than normal hit, still zero global shake/hitstop.
    let mut s_slam = base.clone();
    s_slam.tick = 20;
    s_slam.events = vec![SimEvent::WallSlam {
        tick: 20,
        attacker_id: boss_id.clone(),
        defender_id: r2_id.clone(),
        damage: 22.0,
        position: [5.0, 0.8],
    }];
    let trig_slam = classify_tick_hitstop(Some(&base), &s_slam);
    assert_eq!(trig_slam.tier, HitstopTier::None);
    let mut fx_slam = FxState::default();
    fx_slam.update_with_contestants_and_hitstop(&s_slam, &cfg.contestants, trig_slam);
    assert!(fx_slam.shake_intensity.abs() < 1e-6);
    assert_eq!(fx_slam.camera_punch_px, [0.0, 0.0]);
    let heavy_amp = fx_slam.orb_jitter_offset_m(&r2_id);
    assert!(
        heavy_amp[0].hypot(heavy_amp[1]) > norm_amp[0].hypot(norm_amp[1]),
        "heavy wall-slam orb_jitter ({heavy_amp:?}) must exceed normal hit ({norm_amp:?})"
    );
    for uninvolved in [&boss_id, &r1_id, &r3_id, &r4_id] {
        assert_eq!(fx_slam.orb_jitter_offset_m(uninvolved), [0.0, 0.0]);
    }

    // 1c. ProjectileHit on boss: boss jitters locally, all 4 raiders stay [0.0, 0.0], zero shake.
    let mut s_proj = base.clone();
    s_proj.tick = 21;
    s_proj.events = vec![SimEvent::ProjectileHit {
        tick: 21,
        projectile_id: 1,
        owner_id: r3_id.clone(),
        target_id: boss_id.clone(),
        projectile_kind: sim_core::ProjectileKind::Arrow,
        damage: 11.0,
        position: [-2.4, 0.0],
    }];
    assert_eq!(
        classify_tick_hitstop(Some(&base), &s_proj).tier,
        HitstopTier::None
    );
    let mut fx_proj = FxState::default();
    fx_proj.update_with_contestants(&s_proj, &cfg.contestants);
    assert!(fx_proj.shake_intensity.abs() < 1e-6);
    assert!(
        fx_proj.orb_jitter_offset_m(&boss_id)[0].hypot(fx_proj.orb_jitter_offset_m(&boss_id)[1])
            > 0.02
    );
    for uninvolved in [&r1_id, &r2_id, &r3_id, &r4_id] {
        assert_eq!(fx_proj.orb_jitter_offset_m(uninvolved), [0.0, 0.0]);
    }

    // 1d. Parry between boss and r4: ONLY boss & r4 jitter; r1/r2/r3 stay [0.0, 0.0]; zero shake.
    let mut s_parry = base.clone();
    s_parry.tick = 22;
    s_parry.events = vec![SimEvent::Parry {
        tick: 22,
        first_id: boss_id.clone(),
        second_id: r4_id.clone(),
        position: [-0.8, -1.4],
        impact_speed: 14.0,
    }];
    assert_eq!(
        classify_tick_hitstop(Some(&base), &s_parry).tier,
        HitstopTier::None
    );
    let mut fx_parry = FxState::default();
    fx_parry.update_with_contestants(&s_parry, &cfg.contestants);
    assert!(fx_parry.shake_intensity.abs() < 1e-6);
    assert!(
        fx_parry.orb_jitter_offset_m(&boss_id)[0].hypot(fx_parry.orb_jitter_offset_m(&boss_id)[1])
            > 0.02
    );
    assert!(
        fx_parry.orb_jitter_offset_m(&r4_id)[0].hypot(fx_parry.orb_jitter_offset_m(&r4_id)[1])
            > 0.02
    );
    for uninvolved in [&r1_id, &r2_id, &r3_id] {
        assert_eq!(fx_parry.orb_jitter_offset_m(uninvolved), [0.0, 0.0]);
    }

    // 1e. Climax moments (Enraged, MiniKo, FinalKo) retain global shake & climax hitstop.
    let mut s_enrage = base.clone();
    s_enrage.tick = 23;
    s_enrage.events = vec![SimEvent::Enraged {
        tick: 23,
        runner_id: boss_id.clone(),
        hp_ratio: 0.49,
        position: [-3.0, 0.0],
    }];
    let mut fx_enrage = FxState::default();
    fx_enrage.update_with_contestants(&s_enrage, &cfg.contestants);
    assert!(
        fx_enrage.shake_intensity > 0.4,
        "SimEvent::Enraged must retain firm climax camera shake"
    );

    let mut s_mini = base.clone();
    s_mini.tick = 24;
    s_mini.bodies[1].hp = 0.0;
    s_mini.bodies[1].eliminated = true;
    s_mini.stats.is_finished = false;
    s_mini.events = vec![SimEvent::Eliminated {
        tick: 24,
        runner_id: r1_id.clone(),
        killer_id: Some(boss_id),
        position: [1.5, 2.5],
    }];
    let trig_mini = classify_tick_hitstop(Some(&base), &s_mini);
    assert_eq!(trig_mini.tier, HitstopTier::MiniKo);
    assert_eq!(trig_mini.tier.target_frames(), MINI_KO_HITSTOP_FRAMES);
    assert!((3..=4).contains(&MINI_KO_HITSTOP_FRAMES));
    let mut fx_mini = FxState::default();
    fx_mini.update_with_contestants_and_hitstop(&s_mini, &cfg.contestants, trig_mini);
    assert!(fx_mini.is_hitstop_active());
    assert!(fx_mini.shake_intensity > 0.4);
    assert!(fx_mini.camera_punch_px[0].hypot(fx_mini.camera_punch_px[1]) >= 4.0);

    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn uniform_raider_squad_palettes_differ_across_1v2_1v3_1v4_and_respect_boss_hue_guard() -> TestResult
{
    let catalog = starter_weapon_catalog();
    let find_weapon = |id: &str| -> Result<sim_core::WeaponConfig, Box<dyn std::error::Error>> {
        catalog
            .iter()
            .find(|w| w.id == id)
            .cloned()
            .ok_or_else(|| format!("missing weapon {id}").into())
    };

    // 1. Executioner Axe Boss: 1v2=Cobalt, 1v3=Emerald, 1v4=Amethyst, all Raiders uniform per wave.
    let axe = find_weapon("executioner_axe")?;
    let wave_rosters: [(usize, Vec<&str>, sim_render::palette::OrbPalette); 3] = [
        (
            2,
            vec!["colosseum_gladius", "primal_spear"],
            RAIDER_SQUAD_1V2_COBALT,
        ),
        (
            3,
            vec!["aegis_shield", "arcane_wand", "dragon_slayer"],
            RAIDER_SQUAD_1V3_EMERALD,
        ),
        (
            4,
            vec!["demon_katana", "aegis_shield", "titan_bow", "arcane_wand"],
            RAIDER_SQUAD_1V4_AMETHYST,
        ),
    ];

    let mut squad_hexes = Vec::new();
    for (count, raider_ids, expected_pal) in &wave_rosters {
        let mut contestants = vec![ContestantConfig {
            id: "boss_executioner_axe".to_owned(),
            spawn_node_id: "spawn_boss".to_owned(),
            weapon: axe.clone(),
            ultimate_override: None,
            team_id: Some(BOSS_TEAM_ID),
            role: FighterRole::RaidBoss,
            overrides: None,
        }];
        for (idx, wid) in raider_ids.iter().enumerate() {
            contestants.push(ContestantConfig {
                id: format!("raider_{}_{wid}", idx + 1),
                spawn_node_id: format!("spawn_raider_{idx}"),
                weapon: find_weapon(wid)?,
                ultimate_override: None,
                team_id: Some(RAIDER_TEAM_ID),
                role: FighterRole::Raider,
                overrides: None,
            });
        }
        let ordered: Vec<&str> = contestants.iter().map(|c| c.id.as_str()).collect();
        let cmap: BTreeMap<&str, &ContestantConfig> =
            contestants.iter().map(|c| (c.id.as_str(), c)).collect();
        let resolved = resolve_contestant_orb_palettes(&ordered, &cmap);

        // Boss retains its canonical weapon palette.
        assert_eq!(
            resolved["boss_executioner_axe"],
            orb_palette_for_weapon(&axe.id, &axe.color_hex)
        );
        // Every Raider in this wave shares the exact same uniform squad palette.
        for raider in &contestants[1..] {
            assert_eq!(
                resolved[raider.id.as_str()],
                *expected_pal,
                "1v{count} Raider {} must share uniform squad palette",
                raider.id
            );
            assert_eq!(
                resolve_fighter_orb_palette(&contestants, &raider.id),
                *expected_pal,
                "resolve_fighter_orb_palette must agree with resolve_contestant_orb_palettes"
            );
        }
        squad_hexes.push(expected_pal.hex);
    }
    assert_ne!(squad_hexes[0], squad_hexes[1]);
    assert_ne!(squad_hexes[1], squad_hexes[2]);
    assert_ne!(squad_hexes[0], squad_hexes[2]);

    // 2. Boss-Hue Contrast Guard: deterministic >= 50 deg separation and mutual distinctness for
    //    every starter weapon (specifically verifying blue `aegis_shield` and purple `arcane_wand`).
    for weapon in &catalog {
        let boss_pal = orb_palette_for_weapon(&weapon.id, &weapon.color_hex);
        let boss_hue = orb_palette_hue_deg(boss_pal);
        let [p2, p3, p4] = raider_squad_palettes_for_boss(boss_pal);
        assert_eq!(p2, raider_squad_palette_for_boss(2, boss_pal));
        assert_eq!(p3, raider_squad_palette_for_boss(3, boss_pal));
        assert_eq!(p4, raider_squad_palette_for_boss(4, boss_pal));
        assert_ne!(
            p2.hex, p3.hex,
            "1v2 & 1v3 must differ for Boss {}",
            weapon.id
        );
        assert_ne!(
            p3.hex, p4.hex,
            "1v3 & 1v4 must differ for Boss {}",
            weapon.id
        );
        assert_ne!(
            p2.hex, p4.hex,
            "1v2 & 1v4 must differ for Boss {}",
            weapon.id
        );
        for (tier, pal) in [("1v2", p2), ("1v3", p3), ("1v4", p4)] {
            let d = hue_distance_deg(boss_hue, orb_palette_hue_deg(pal));
            assert!(
                d >= BOSS_HUE_CONTRAST_MIN_DEG,
                "Boss {} ({boss_hue:.1} deg) vs {tier} {} ({:.1} deg): hue distance {d:.1} < 50 deg",
                weapon.id,
                pal.hex,
                orb_palette_hue_deg(pal)
            );
        }
    }

    // Explicitly verify blue Aegis Shield shifts 1v2 off Cobalt and purple Arcane Wand shifts 1v4 off Amethyst.
    let aegis_pal = orb_palette_for_weapon("aegis_shield", "#7A8491");
    assert_ne!(
        raider_squad_palette_for_boss(2, aegis_pal),
        RAIDER_SQUAD_1V2_COBALT,
        "Aegis Shield (blue) Boss must trigger guard on 1v2 Cobalt"
    );
    let wand_pal = orb_palette_for_weapon("arcane_wand", "#86628E");
    assert_ne!(
        raider_squad_palette_for_boss(4, wand_pal),
        RAIDER_SQUAD_1V4_AMETHYST,
        "Arcane Wand (purple) Boss must trigger guard on 1v4 Amethyst"
    );

    // 3. Standard 1v1 (`FighterRole::Normal`, no Boss) preserves exact per-weapon palettes.
    let duel = sim_core::build_duel_match(7, "demon_katana", "aegis_shield")?;
    let duel_ids: Vec<&str> = duel.contestants.iter().map(|c| c.id.as_str()).collect();
    let duel_map: BTreeMap<&str, &ContestantConfig> = duel
        .contestants
        .iter()
        .map(|c| (c.id.as_str(), c))
        .collect();
    let duel_pals = resolve_contestant_orb_palettes(&duel_ids, &duel_map);
    assert_eq!(
        duel_pals["demon_katana"],
        orb_palette_for_weapon("demon_katana", "#3D4F63")
    );
    assert_eq!(
        duel_pals["aegis_shield"],
        orb_palette_for_weapon("aegis_shield", "#7A8491")
    );

    // 4. Option B (fixed arena_scale=1.00, Boss 1.45x, Raiders 0.78x) emits squad-colored shatter
    //    particles on Mini-KO and keeps 9:16 Shorts safe-zone 100% leak-free.
    let mut opt_b = preset_s7_boss_raid_config();
    opt_b.boss_base_overrides.size_scale = Some(sim_core::DEFAULT_BOSS_SIZE_SCALE);
    opt_b.boss_base_overrides.role_hp_mult = Some(3.05);
    for wave in &mut opt_b.waves {
        wave.arena_scale = Some(1.00);
        wave.raider_overrides = Some(sim_core::default_raider_override_for_squad(
            wave.raider_weapon_ids.len(),
        ));
    }
    let w4_match = build_raid_wave_match(&opt_b, 3, 2026, None, None)?;
    let compiled = CompiledMatch::try_new(&w4_match)?;
    let mut world = SimulationWorld::from_compiled(&compiled, 2026)?;
    let mut snap = world.step_tick();
    snap.bodies[0].enraged = true;
    snap.bodies[1].hp = 0.0;
    snap.bodies[1].eliminated = true;
    snap.stats.is_finished = false;
    snap.events = vec![SimEvent::Eliminated {
        tick: snap.tick,
        runner_id: w4_match.contestants[1].id.clone(),
        killer_id: Some(w4_match.contestants[0].id.clone()),
        position: [1.5, 1.0],
    }];
    let mut fx = FxState::default();
    fx.update_with_contestants(&snap, &w4_match.contestants);
    assert!(
        fx.particles
            .iter()
            .any(|p| p.color == Some(RAIDER_SQUAD_1V4_AMETHYST.ring)),
        "1v4 Raider Mini-KO shatter particles must use uniform Royal Amethyst squad color"
    );

    let mut r9 = OffscreenRenderer::try_new(
        RenderConfig::new(AspectRatio::Vertical9x16).with_theme(RenderTheme::Dark),
    )?;
    let rgba9 =
        r9.render_frame_with_banner(&w4_match.arena, &w4_match.contestants, &snap, &fx, None)?;
    let bg = [rgba9[8], rgba9[9], rgba9[10]];
    for y in 1270..1498 {
        for x in 901..1080 {
            let off = (y * 1080 + x) * 4;
            assert_eq!(
                [rgba9[off], rgba9[off + 1], rgba9[off + 2]],
                bg,
                "Option B 9:16 Raider HUD leaked past x=900 at ({x}, {y})"
            );
        }
    }
    for y in 1477..1920 {
        for x in 0..1080 {
            let off = (y * 1080 + x) * 4;
            assert_eq!(
                [rgba9[off], rgba9[off + 1], rgba9[off + 2]],
                bg,
                "Option B 9:16 Raider HUD leaked below y=1476 at ({x}, {y})"
            );
        }
    }

    Ok(())
}

#[test]
fn raid_spotlight_renders_1v2_1v3_and_1v4_with_distinct_squad_banners_and_boss_ribbon() -> TestResult
{
    let mut cfg = preset_s7_boss_raid_config();
    cfg.boss_base_overrides.size_scale = Some(sim_core::DEFAULT_BOSS_SIZE_SCALE);
    cfg.boss_base_overrides.role_hp_mult = Some(3.05);
    for wave in &mut cfg.waves {
        wave.arena_scale = Some(1.00);
        wave.raider_overrides = Some(sim_core::default_raider_override_for_squad(
            wave.raider_weapon_ids.len(),
        ));
    }

    let mut renderer = OffscreenRenderer::try_new(
        RenderConfig::new(AspectRatio::Widescreen16x9).with_theme(RenderTheme::Colosseum),
    )?;

    let mut squad_banner_rgb: Vec<[u8; 3]> = Vec::new();
    for &wave_index in &[0_usize, 2, 3] {
        let spec = RaidSpotlightSceneSpec {
            config: &cfg,
            wave_index,
            boss_hp_start: 620.0,
            boss_max_hp: 1108.0,
        };
        let rgba = renderer.render_custom_frame(|mesh, cam| {
            build_raid_spotlight_scene_mesh(mesh, cam, &spec, 120, 180);
        })?;
        assert_eq!(rgba.len(), 1920 * 1080 * 4);

        // Sample inside the full-width crimson Boss Header Ribbon (`x = 120, y = 200`, clear of text).
        let boss_off = (200 * 1920 + 120) * 4;
        let boss_rgb = [rgba[boss_off], rgba[boss_off + 1], rgba[boss_off + 2]];
        assert!(
            boss_rgb[0] > boss_rgb[1].saturating_add(40)
                && boss_rgb[0] > boss_rgb[2].saturating_add(40),
            "Boss spotlight top header ribbon must be crimson-dominant, got RGB {boss_rgb:?} for wave {wave_index}"
        );

        // Sample inside the full-width Raider Squad Header Banner (`x = 1580, y = 200`, clear of text/chip).
        let squad_off = (200 * 1920 + 1580) * 4;
        let squad_rgb = [rgba[squad_off], rgba[squad_off + 1], rgba[squad_off + 2]];
        squad_banner_rgb.push(squad_rgb);
    }

    assert_ne!(
        squad_banner_rgb[0], squad_banner_rgb[1],
        "1v2 Cobalt and 1v3 Emerald spotlight squad banners must have distinct colors"
    );
    assert_ne!(
        squad_banner_rgb[1], squad_banner_rgb[2],
        "1v3 Emerald and 1v4 Amethyst spotlight squad banners must have distinct colors"
    );
    assert_ne!(
        squad_banner_rgb[0], squad_banner_rgb[2],
        "1v2 Cobalt and 1v4 Amethyst spotlight squad banners must have distinct colors"
    );
    Ok(())
}

#[test]
fn raid_intro_view_model_omits_arena_and_season_avoids_duplicate_subtitle_and_wraps_4_wave_rosters()
{
    let mut cfg = preset_s7_boss_raid_config();
    cfg.boss_base_overrides.size_scale = Some(sim_core::DEFAULT_BOSS_SIZE_SCALE);
    cfg.boss_base_overrides.role_hp_mult = Some(3.05);
    for wave in &mut cfg.waves {
        wave.arena_scale = Some(1.00);
        wave.raider_overrides = Some(sim_core::default_raider_override_for_squad(
            wave.raider_weapon_ids.len(),
        ));
    }

    let vm = build_raid_intro_view_model(&cfg);
    let all_texts = vm.all_texts();

    for txt in &all_texts {
        let upper = txt.to_ascii_uppercase();
        assert!(
            !upper.contains("ARENA "),
            "RaidIntroScene must never display technical `ARENA ` text, found `{txt}`"
        );
        assert!(
            !upper.contains("SEASON"),
            "RaidIntroScene must strip `SEASON` prefixes via clean_display_title, found `{txt}`"
        );
    }

    // Header rule subtitle must appear once (never duplicated at the bottom of the Boss card).
    let subtitle_hits = all_texts
        .iter()
        .filter(|t| t.as_str() == vm.header_subtitle)
        .count();
    assert_eq!(
        subtitle_hits, 1,
        "header subtitle `{}` must not be duplicated elsewhere on RaidIntroScene",
        vm.header_subtitle
    );
    assert!(
        all_texts
            .iter()
            .filter(|t| t.contains("BETWEEN WAVES") || t.contains("BETWEEN-WAVE"))
            .count()
            == 1,
        "carry-over rule summary must only appear once in the top header"
    );

    assert_eq!(vm.waves.len(), 4, "expected 4 waves in gauntlet view model");
    assert_eq!(vm.gauntlet_range_chip, "1V2 -> 1V4");
    assert_eq!(vm.waves[0].roster_lines.len(), 1, "1v2 W1 fits on 1 row");
    assert_eq!(vm.waves[1].roster_lines.len(), 1, "1v2 W2 fits on 1 row");
    assert_eq!(vm.waves[2].roster_lines.len(), 2, "1v3 W3 wraps to 2 rows");
    assert_eq!(vm.waves[3].roster_lines.len(), 2, "1v4 W4 wraps to 2 rows");

    for (idx, wave) in vm.waves.iter().enumerate() {
        assert!(
            wave.total_hp_label.starts_with("TOTAL ") && wave.total_hp_label.ends_with(" HP"),
            "wave {} must display `TOTAL <sum> HP`, got `{}`",
            idx + 1,
            wave.total_hp_label
        );
        assert_eq!(
            wave.is_final_wave,
            idx == 3,
            "only final wave W4 should carry FINAL WAVE badge"
        );
        for line in &wave.roster_lines {
            assert!(
                !line.contains('+'),
                "wave {} roster line must use crisp bullet separator instead of `+`: `{line}`",
                idx + 1
            );
        }
    }

    // 1v2 (W1), 1v3 (W3), and 1v4 (W4) must use 3 mutually distinct squad palettes.
    assert_ne!(vm.waves[0].squad_palette, vm.waves[2].squad_palette);
    assert_ne!(vm.waves[2].squad_palette, vm.waves[3].squad_palette);
    assert_ne!(vm.waves[0].squad_palette, vm.waves[3].squad_palette);

    // Verify ResetPerWave mode also produces clean evergreen header text without duplication.
    let mut reset_cfg = cfg;
    reset_cfg.carry_over = RaidCarryOverMode::ResetPerWave;
    let reset_vm = build_raid_intro_view_model(&reset_cfg);
    assert!(reset_vm.header_subtitle.contains("RESET PER WAVE"));
    for txt in reset_vm.all_texts() {
        let upper = txt.to_ascii_uppercase();
        assert!(!upper.contains("ARENA "));
        assert!(!upper.contains("SEASON"));
    }
}

#[test]
fn raid_intro_renders_4_waves_with_boss_ribbon_and_distinct_squad_stripes() -> TestResult {
    let mut cfg = preset_s7_boss_raid_config();
    cfg.boss_base_overrides.size_scale = Some(sim_core::DEFAULT_BOSS_SIZE_SCALE);
    cfg.boss_base_overrides.role_hp_mult = Some(3.05);
    for wave in &mut cfg.waves {
        wave.arena_scale = Some(1.00);
        wave.raider_overrides = Some(sim_core::default_raider_override_for_squad(
            wave.raider_weapon_ids.len(),
        ));
    }

    let mut renderer = OffscreenRenderer::try_new(
        RenderConfig::new(AspectRatio::Widescreen16x9).with_theme(RenderTheme::Colosseum),
    )?;
    let spec = RaidIntroSceneSpec { config: &cfg };

    // Verify entrance, mid-reveal, and settled frames all render cleanly without panics.
    for frame in [0_u64, 60, 210] {
        let rgba = renderer.render_custom_frame(|mesh, cam| {
            build_raid_intro_scene_mesh(mesh, cam, &spec, frame, 240);
        })?;
        assert_eq!(rgba.len(), 1920 * 1080 * 4);
    }

    let settled = renderer.render_custom_frame(|mesh, cam| {
        build_raid_intro_scene_mesh(mesh, cam, &spec, 210, 240);
    })?;

    // 1. Sample left Champion Raid Boss full-width crimson ribbon (`x = 120, y = 200`).
    let boss_off = (200 * 1920 + 120) * 4;
    let boss_rgb = [
        settled[boss_off],
        settled[boss_off + 1],
        settled[boss_off + 2],
    ];
    assert!(
        boss_rgb[0] > boss_rgb[1].saturating_add(40)
            && boss_rgb[0] > boss_rgb[2].saturating_add(40),
        "RaidIntroScene Boss top header ribbon must be crimson-dominant, got RGB {boss_rgb:?}"
    );

    // 2. Sample left squad accent stripes inside each of the 4 wave cards (W1=Cobalt, W3=Emerald, W4=Amethyst).
    // Right panel starts at x = 852, wave cards start at wx = 880, inner accent bar spans x = 883..893.
    // list_top = 266, row_h = 163, card_gap = 28 -> wave card vertical centers at 347, 538, 729, 920.
    let sample_stripe = |y: usize| -> [u8; 3] {
        let off = (y * 1920 + 886) * 4;
        [settled[off], settled[off + 1], settled[off + 2]]
    };
    let w1_rgb = sample_stripe(347);
    let w3_rgb = sample_stripe(729);
    let w4_rgb = sample_stripe(920);

    assert_ne!(
        w1_rgb, w3_rgb,
        "W1 (1v2 Cobalt) and W3 (1v3 Emerald) accent stripes must differ: {w1_rgb:?} vs {w3_rgb:?}"
    );
    assert_ne!(
        w3_rgb, w4_rgb,
        "W3 (1v3 Emerald) and W4 (1v4 Amethyst) accent stripes must differ: {w3_rgb:?} vs {w4_rgb:?}"
    );
    assert_ne!(
        w1_rgb, w4_rgb,
        "W1 (1v2 Cobalt) and W4 (1v4 Amethyst) accent stripes must differ: {w1_rgb:?} vs {w4_rgb:?}"
    );
    Ok(())
}

#[test]
fn extended_squad_palettes_1v1_to_1v6_pass_boss_hue_guard_and_support_override() {
    let catalog = starter_weapon_catalog();
    // Verify executioner_axe (magenta ~330 deg) gets Iron Steel (1v1), Cobalt (1v2), Emerald (1v3),
    // Amethyst (1v4), Burnished Ochre (1v5), and Boss-Hue-Guarded tier for 1v6+.
    let axe_pal = orb_palette_for_weapon("executioner_axe", "#C25B3E");
    assert_eq!(
        raider_squad_palette_for_boss(1, axe_pal),
        RAIDER_SQUAD_1V1_IRON_STEEL
    );
    assert_eq!(
        raider_squad_palette_for_boss(2, axe_pal),
        RAIDER_SQUAD_1V2_COBALT
    );
    assert_eq!(
        raider_squad_palette_for_boss(3, axe_pal),
        RAIDER_SQUAD_1V3_EMERALD
    );
    assert_eq!(
        raider_squad_palette_for_boss(4, axe_pal),
        RAIDER_SQUAD_1V4_AMETHYST
    );
    assert_eq!(
        raider_squad_palette_for_boss(5, axe_pal),
        RAIDER_SQUAD_1V5_OCHRE
    );
    assert_ne!(
        RAIDER_SQUAD_1V5_OCHRE.hex,
        RAIDER_SQUAD_1V6_CRIMSON_SLATE.hex
    );

    // Every starter weapon Boss must maintain >= 50 deg separation across ALL tiers 1..=8.
    for weapon in &catalog {
        let boss_pal = orb_palette_for_weapon(&weapon.id, &weapon.color_hex);
        let boss_hue = orb_palette_hue_deg(boss_pal);
        for count in 1..=8_usize {
            let pal = raider_squad_palette_for_boss(count, boss_pal);
            let dist = hue_distance_deg(boss_hue, orb_palette_hue_deg(pal));
            assert!(
                dist >= BOSS_HUE_CONTRAST_MIN_DEG,
                "Boss {} ({boss_hue:.1} deg) vs 1v{count} {} ({:.1} deg): dist {dist:.1} < 50 deg",
                weapon.id,
                pal.hex,
                orb_palette_hue_deg(pal)
            );
        }
    }

    // Valid `#RRGGBB` squad_color_override overrides the tier color cleanly.
    let overridden = raider_squad_palette_for_boss_with_override(5, axe_pal, Some("#2A6D7A"));
    assert_ne!(overridden, RAIDER_SQUAD_1V5_OCHRE);
    assert_eq!(
        raider_squad_palette_for_boss_with_override(5, axe_pal, None),
        RAIDER_SQUAD_1V5_OCHRE
    );
}

#[test]
fn duplicate_weapon_labeling_and_times_glyph_work_for_hud_spotlight_and_intro() {
    let cam = Camera2D::screen_only(RenderConfig::new(AspectRatio::Widescreen16x9));
    let mut times_mesh = MeshBuilder::default();
    times_mesh.push_screen_text(cam, "\u{00D7}", 100.0, 100.0, 4.0, ON_SURFACE, None);
    assert!(
        times_mesh.index_count() > 0,
        "`×` multiplication glyph must emit visible triangles"
    );

    let twin_ids = vec!["demon_katana".to_owned(), "demon_katana".to_owned()];
    let twin_names = vec!["DEMON KATANA".to_owned(), "DEMON KATANA".to_owned()];
    assert_eq!(
        format_raider_individual_labels(&twin_ids, &twin_names),
        vec!["DEMON KATANA #1", "DEMON KATANA #2"]
    );
    assert_eq!(
        format_raider_grouped_roster_lines(&twin_ids, &twin_names),
        vec!["2\u{00D7} DEMON KATANA"]
    );

    let volley_ids = vec![
        "titan_bow".to_owned(),
        "titan_bow".to_owned(),
        "aegis_shield".to_owned(),
    ];
    let volley_names = vec![
        "TITAN BOW".to_owned(),
        "TITAN BOW".to_owned(),
        "AEGIS SHIELD".to_owned(),
    ];
    assert_eq!(
        format_raider_individual_labels(&volley_ids, &volley_names),
        vec!["TITAN BOW #1", "TITAN BOW #2", "AEGIS SHIELD"]
    );
    assert_eq!(
        format_raider_grouped_roster_lines(&volley_ids, &volley_names),
        vec!["2\u{00D7} TITAN BOW  \u{2022}  AEGIS SHIELD"]
    );

    // Announcer wave clip IDs support 1..=12.
    assert_eq!(raid_wave_clip_id(0), "wave_1");
    assert_eq!(raid_wave_clip_id(4), "wave_5");
    assert_eq!(raid_wave_clip_id(5), "wave_6");
    assert_eq!(raid_wave_clip_id(11), "wave_12");
}

fn sample_six_wave_raid_config() -> BossRaidConfig {
    let mut cfg = preset_s7_boss_raid_config();
    cfg.title = String::from("Champion Boss Raid: Executioner Axe");
    cfg.boss_base_overrides.size_scale = Some(sim_core::DEFAULT_BOSS_SIZE_SCALE);
    cfg.boss_base_overrides.role_hp_mult = Some(3.25);
    let wave_specs: [(&str, &[&str]); 6] = [
        ("W1", &["colosseum_gladius", "primal_spear"]),
        ("W2", &["demon_katana", "demon_katana"]),
        ("W3", &["titan_bow", "titan_bow", "aegis_shield"]),
        ("W4", &["aegis_shield", "arcane_wand", "dragon_slayer"]),
        (
            "W5",
            &["demon_katana", "aegis_shield", "titan_bow", "arcane_wand"],
        ),
        (
            "W6",
            &[
                "colosseum_gladius",
                "demon_katana",
                "aegis_shield",
                "titan_bow",
                "arcane_wand",
            ],
        ),
    ];
    cfg.waves = wave_specs
        .into_iter()
        .map(|(label, ids)| RaidWaveConfig {
            label: label.to_owned(),
            raider_weapon_ids: ids.iter().map(|s| (*s).to_owned()).collect(),
            arena_scale: None,
            boss_overrides: None,
            raider_overrides: Some(sim_core::default_raider_override_for_squad(ids.len())),
            ..RaidWaveConfig::default()
        })
        .collect();
    cfg
}

#[test]
fn raid_intro_spotlight_and_transition_support_6_8_12_waves_and_1_to_8_raiders() -> TestResult {
    let cfg6 = sample_six_wave_raid_config();
    let vm6 = build_raid_intro_view_model(&cfg6);
    assert_eq!(vm6.waves.len(), 6);
    assert_eq!(vm6.gauntlet_heading, "6-WAVE ESCALATING GAUNTLET");
    assert_eq!(vm6.gauntlet_range_chip, "1V2 -> 1V5");
    assert_eq!(vm6.waves[1].roster_lines, vec!["2\u{00D7} DEMON KATANA"]);
    assert_eq!(
        vm6.waves[2].roster_lines,
        vec!["2\u{00D7} TITAN BOW  \u{2022}  AEGIS SHIELD"]
    );
    assert!(vm6.waves[5].is_final_wave);
    assert_eq!(vm6.waves[5].squad_palette, RAIDER_SQUAD_1V5_OCHRE);

    let mut cfg8 = cfg6.clone();
    cfg8.waves.push(RaidWaveConfig {
        label: String::from("W7"),
        raider_weapon_ids: vec![String::from("demon_katana"); 6],
        arena_scale: None,
        boss_overrides: None,
        raider_overrides: Some(sim_core::default_raider_override_for_squad(6)),
        ..RaidWaveConfig::default()
    });
    cfg8.waves.push(RaidWaveConfig {
        label: String::from("W8"),
        raider_weapon_ids: vec![
            String::from("colosseum_gladius"),
            String::from("primal_spear"),
            String::from("demon_katana"),
            String::from("demon_katana"),
            String::from("aegis_shield"),
            String::from("titan_bow"),
            String::from("arcane_wand"),
            String::from("dragon_slayer"),
        ],
        arena_scale: None,
        boss_overrides: None,
        raider_overrides: Some(sim_core::default_raider_override_for_squad(8)),
        ..RaidWaveConfig::default()
    });

    let mut cfg12 = cfg8.clone();
    for i in 9..=12 {
        cfg12.waves.push(RaidWaveConfig {
            label: format!("W{i}"),
            raider_weapon_ids: vec![String::from("titan_bow"); 4],
            arena_scale: None,
            boss_overrides: None,
            raider_overrides: Some(sim_core::default_raider_override_for_squad(4)),
            ..RaidWaveConfig::default()
        });
    }

    let mut renderer = OffscreenRenderer::try_new(
        RenderConfig::new(AspectRatio::Widescreen16x9).with_theme(RenderTheme::Colosseum),
    )?;

    // Render 6-wave, 8-wave, and 12-wave RaidIntroScene frames cleanly.
    for cfg in [&cfg6, &cfg8, &cfg12] {
        let spec = RaidIntroSceneSpec { config: cfg };
        let rgba = renderer.render_custom_frame(|mesh, cam| {
            build_raid_intro_scene_mesh(mesh, cam, &spec, 210, 240);
        })?;
        assert_eq!(rgba.len(), 1920 * 1080 * 4);
    }

    // Render RaidSpotlightScene for 1v2 twin katanas, 1v5 (2x3), and 1v8 (2x4).
    for (cfg, wave_index) in [(&cfg6, 1_usize), (&cfg6, 5), (&cfg8, 7)] {
        let spec = RaidSpotlightSceneSpec {
            config: cfg,
            wave_index,
            boss_hp_start: 700.0,
            boss_max_hp: 1180.0,
        };
        let rgba = renderer.render_custom_frame(|mesh, cam| {
            build_raid_spotlight_scene_mesh(mesh, cam, &spec, 120, 180);
        })?;
        assert_eq!(rgba.len(), 1920 * 1080 * 4);
    }

    // Render RaidTransitionScene for 6-wave and 12-wave dynamic steppers.
    for (cfg, completed_wave_index) in [(&cfg6, 4_usize), (&cfg12, 10)] {
        let spec = RaidTransitionSceneSpec {
            config: cfg,
            completed_wave_index,
            boss_hp_before_heal: 500.0,
            boss_hp_healed: 220.0,
            boss_hp_after_heal: 720.0,
            boss_max_hp: 1180.0,
        };
        let rgba = renderer.render_custom_frame(|mesh, cam| {
            build_raid_transition_scene_mesh(mesh, cam, &spec, 180, 228);
        })?;
        assert_eq!(rgba.len(), 1920 * 1080 * 4);
    }

    Ok(())
}

#[test]
fn raid_1v5_and_1v8_9x16_hud_have_zero_pixels_outside_shorts_safe_zone() -> TestResult {
    let mut cfg = sample_six_wave_raid_config();
    cfg.waves.push(RaidWaveConfig {
        label: String::from("W7"),
        raider_weapon_ids: vec![
            String::from("colosseum_gladius"),
            String::from("primal_spear"),
            String::from("demon_katana"),
            String::from("demon_katana"),
            String::from("aegis_shield"),
            String::from("titan_bow"),
            String::from("arcane_wand"),
            String::from("dragon_slayer"),
        ],
        arena_scale: None,
        boss_overrides: None,
        raider_overrides: Some(sim_core::default_raider_override_for_squad(8)),
        ..RaidWaveConfig::default()
    });

    let mut r16 = OffscreenRenderer::try_new(
        RenderConfig::new(AspectRatio::Widescreen16x9).with_theme(RenderTheme::Colosseum),
    )?;
    let mut r9 = OffscreenRenderer::try_new(
        RenderConfig::new(AspectRatio::Vertical9x16).with_theme(RenderTheme::Dark),
    )?;

    for (wave_idx, expected_raiders) in [(5_usize, 5_usize), (6, 8)] {
        let match_cfg = build_raid_wave_match(&cfg, wave_idx, 2026 + wave_idx as u64, None, None)?;
        let compiled = CompiledMatch::try_new(&match_cfg)?;
        let mut world = SimulationWorld::from_compiled(&compiled, 2026 + wave_idx as u64)?;
        let mut snap = world.step_tick();
        snap.bodies[0].enraged = true;
        snap.bodies[1].hp = 0.0;
        snap.bodies[1].eliminated = true;
        let fx = FxState::default();

        // 16:9 renders cleanly without panic.
        let rgba16 = r16.render_frame_with_banner(
            &match_cfg.arena,
            &match_cfg.contestants,
            &snap,
            &fx,
            Some("FINAL WAVE"),
        )?;
        assert_eq!(rgba16.len(), 1920 * 1080 * 4);

        // 9:16 Shorts: strictly 0 leaked pixels past x=900 or below y=1476!
        let rgba9 = r9.render_frame_with_banner(
            &match_cfg.arena,
            &match_cfg.contestants,
            &snap,
            &fx,
            None,
        )?;
        assert_eq!(rgba9.len(), 1080 * 1920 * 4);

        let bg = [rgba9[8], rgba9[9], rgba9[10]];
        let mut right_leaks = 0_usize;
        for y in 1270..1498 {
            for x in 901..1080 {
                let off = (y * 1080 + x) * 4;
                if [rgba9[off], rgba9[off + 1], rgba9[off + 2]] != bg {
                    right_leaks += 1;
                }
            }
        }
        assert_eq!(
            right_leaks, 0,
            "1v{expected_raiders} 9:16 Raider HUD leaked {right_leaks} pixels past x = 900"
        );

        let mut bottom_leaks = 0_usize;
        for y in 1477..1920 {
            for x in 0..1080 {
                let off = (y * 1080 + x) * 4;
                if [rgba9[off], rgba9[off + 1], rgba9[off + 2]] != bg {
                    bottom_leaks += 1;
                }
            }
        }
        assert_eq!(
            bottom_leaks, 0,
            "1v{expected_raiders} 9:16 Raider HUD leaked {bottom_leaks} pixels below y = 1476"
        );

        let mut drawn_pixels = 0_usize;
        for y in 1276..=1476 {
            for x in 36..=900 {
                let off = (y * 1080 + x) * 4;
                if [rgba9[off], rgba9[off + 1], rgba9[off + 2]] != bg {
                    drawn_pixels += 1;
                }
            }
        }
        assert!(
            drawn_pixels > 55_000,
            "1v{expected_raiders} 9:16 2-row Raider HUD expected > 55k pixels, got {drawn_pixels}"
        );
    }

    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn signature_vfx_all_eight_weapons_render_cleanly_in_16x9_and_9x16_safe_zone() -> TestResult {
    use sim_core::{UltimateMode, build_duel_match_with_arena};
    use sim_render::format_hud_hp_pair;

    // Consistent HUD Max HP rounding matches RaidIntro/RaidSpotlight `.round()` (`1180` vs `1181`).
    assert_eq!(
        format_hud_hp_pair(1180.064, 1180.064, false),
        (1180.0, 1180.0)
    );
    assert_eq!(format_hud_hp_pair(0.25, 1180.064, false), (1.0, 1180.0));
    assert_eq!(format_hud_hp_pair(0.0, 1180.064, true), (0.0, 1180.0));

    let mut r16 = OffscreenRenderer::try_new(
        RenderConfig::new(AspectRatio::Widescreen16x9).with_theme(RenderTheme::Colosseum),
    )?;
    let mut r9 = OffscreenRenderer::try_new(
        RenderConfig::new(AspectRatio::Vertical9x16).with_theme(RenderTheme::Dark),
    )?;

    // 1. Exercise all 8 starter weapons in 1v1 Signature mode (both 16:9 and 9:16).
    let pairs = [
        ("titan_bow", "primal_spear"),
        ("colosseum_gladius", "demon_katana"),
        ("dragon_slayer", "aegis_shield"),
        ("arcane_wand", "executioner_axe"),
    ];
    for (left, right) in pairs {
        let mut cfg =
            build_duel_match_with_arena(48_209, left, right, ArenaPreset::ChamferedSquare)?;
        cfg.rules.ultimates_enabled = true;
        cfg.rules.ultimate_mode = UltimateMode::Signature;
        for c in &mut cfg.contestants {
            c.overrides = Some(FighterOverride {
                initial_ult_gauge: Some(100.0),
                ..FighterOverride::default()
            });
        }
        let mut world = SimulationWorld::try_new(&cfg)?;
        let mut fx = FxState::default();
        let mut rendered_sig = false;
        for t in 0..48 {
            let snap = world.step_tick();
            fx.update_with_contestants(&snap, &cfg.contestants);
            if matches!(t, 5 | 15 | 28 | 42) && !snap.signature_effects.is_empty() {
                rendered_sig = true;
                let buf16 = r16.render_frame(&cfg.arena, &cfg.contestants, &snap, &fx)?;
                assert_eq!(buf16.len(), 1920 * 1080 * 4);
                let buf9 = r9.render_frame(&cfg.arena, &cfg.contestants, &snap, &fx)?;
                assert_eq!(buf9.len(), 1080 * 1920 * 4);
                for effect in &snap.signature_effects {
                    for mode in [
                        sim_render::DiagnosticLayerMode::IsolatedCast,
                        sim_render::DiagnosticLayerMode::OverlayOnly,
                    ] {
                        let selection = sim_render::scene::PreviewSelection {
                            runner_id: &effect.runner_id,
                            context_runner_id: None,
                            mode,
                            draw_signature: true,
                            owner_projectiles: false,
                            global_fx: false,
                        };
                        assert_eq!(
                            r16.render_frame_selected(
                                &cfg.arena,
                                &cfg.contestants,
                                &snap,
                                &fx,
                                None,
                                None,
                                Some(&selection)
                            )?
                            .len(),
                            1920 * 1080 * 4
                        );
                        assert_eq!(
                            r9.render_frame_selected(
                                &cfg.arena,
                                &cfg.contestants,
                                &snap,
                                &fx,
                                None,
                                None,
                                Some(&selection)
                            )?
                            .len(),
                            1080 * 1920 * 4
                        );
                    }
                }
            }
        }
        assert!(
            rendered_sig,
            "{left} vs {right}: expected active Signature VFX snapshots to render"
        );
    }

    // 2. Boss Raid 1v5 W6 with active Signature Ultimates in 9:16 Shorts safe-zone (0 pixel leak).
    let mut raid_cfg = sample_six_wave_raid_config();
    raid_cfg.ultimate_mode = UltimateMode::Signature;
    raid_cfg.boss_base_overrides.initial_ult_gauge = Some(100.0);
    raid_cfg.boss_base_overrides.enrage_hp_threshold = Some(0.99);
    raid_cfg.raider_base_overrides.initial_ult_gauge = Some(100.0);
    let match_cfg = build_raid_wave_match(&raid_cfg, 5, 76_003, Some(1000.0), None)?;
    let mut world = SimulationWorld::try_new(&match_cfg)?;
    let mut fx = FxState::default();
    let mut active_snap = world.snapshot();
    for _ in 0..26 {
        active_snap = world.step_tick();
        fx.update_with_contestants(&active_snap, &match_cfg.contestants);
    }
    assert!(
        !active_snap.signature_effects.is_empty(),
        "expected active Boss + Raider Signature VFX in 1v5 wave"
    );

    let rgba9 = r9.render_frame_with_banner(
        &match_cfg.arena,
        &match_cfg.contestants,
        &active_snap,
        &fx,
        None,
    )?;
    let bg = [rgba9[8], rgba9[9], rgba9[10]];
    let mut bottom_leaks = 0_usize;
    for y in 1477..1920 {
        for x in 0..1080 {
            let off = (y * 1080 + x) * 4;
            if [rgba9[off], rgba9[off + 1], rgba9[off + 2]] != bg {
                bottom_leaks += 1;
            }
        }
    }
    assert_eq!(
        bottom_leaks, 0,
        "1v5 Signature 9:16 Shorts leaked {bottom_leaks} pixels below y = 1476"
    );
    Ok(())
}
