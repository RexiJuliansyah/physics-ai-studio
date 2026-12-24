//! Tests for Milestone 5.5 16:9 tournament scenes, sequence announcer, and concat-safe FFmpeg pipe.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use sim_core::{
    ArenaPreset, GrandFinalFormat, MatchRecord, PhysicsProfile, TournamentBracket, TournamentRound,
    TournamentStats, build_duel_match, build_duel_match_with_arena,
};
use sim_render::{
    AUDIO_SAMPLE_RATE, AnnouncerSpec, AnnouncerTrack, AspectRatio, BRACKET_INTRO_FRAMES,
    BRACKET_TRANSITION_FRAMES, BracketSceneMode, BracketSceneSpec, CHAMPION_PODIUM_FRAMES,
    CHAMPION_START_SAMPLES, ChampionSceneSpec, ExportOptions, INTRO_START_SAMPLES,
    MatchIntroAnnouncer, OffscreenRenderer, RenderConfig, RenderTheme, SAMPLES_PER_TICK,
    SPOTLIGHT_BASE_FRAMES, SceneAudioOptions, SpotlightSceneSpec, build_bracket_scene_mesh,
    build_champion_scene_mesh, build_spotlight_scene_mesh, concat_segments_to_mp4,
    export_bracket_scene_to_mp4, export_champion_scene_to_mp4, export_custom_scene_to_mp4,
    export_match_to_mp4, export_match_to_mp4_with_renderer, export_spotlight_scene_to_mp4,
    palette::{
        ACCENT_STEEL_BLUE, BADGE_ELIM_RED, BADGE_WIN_GREEN, BG_SANDSTONE_DARK, BG_SANDSTONE_LIGHT,
        BG_SANDSTONE_MED, BRONZE_BORDER, GOLD_ACCENT, ON_PRIMARY, PARCHMENT_IVORY,
        PARCHMENT_SHADOW, PRIMARY, SURFACE_ELEVATED, TEXT_CREAM_LIGHT, TEXT_DARK_CHARCOAL,
    },
    probe_media_duration_secs, resolve_spotlight_frames,
};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(tag: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "sim_render_tournament_{tag}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn write_tone_wav(
    dir: &Path,
    stem: &str,
    duration_ms: usize,
    amplitude: f32,
) -> Result<(), Box<dyn std::error::Error>> {
    let frames = (AUDIO_SAMPLE_RATE as usize) * duration_ms / 1000;
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: AUDIO_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(dir.join(format!("{stem}.wav")), spec)?;
    for i in 0..frames {
        let t = (i as f32) / (AUDIO_SAMPLE_RATE as f32);
        let s = ((std::f32::consts::TAU * 330.0 * t).sin() * amplitude * f32::from(i16::MAX))
            .round() as i16;
        writer.write_sample(s)?;
        writer.write_sample(s)?;
    }
    writer.finalize()?;
    Ok(())
}

fn window_peak(samples: &[f32], start_frame: usize, end_frame: usize) -> f32 {
    let from = start_frame.saturating_mul(2);
    let to = end_frame.saturating_mul(2).min(samples.len());
    samples
        .get(from..to)
        .unwrap_or(&[])
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0_f32, f32::max)
}

fn ffprobe_stream_entries(
    path: &Path,
    selector: &str,
) -> Result<BTreeMap<String, String>, Box<dyn std::error::Error>> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            selector,
            "-show_entries",
            "stream=codec_type,codec_name,pix_fmt,width,height,sample_aspect_ratio,display_aspect_ratio,color_range,color_space,color_primaries,color_transfer,r_frame_rate,sample_rate,channels",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(path)
        .output()?;
    assert!(
        output.status.success(),
        "ffprobe failed for {}: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout)?;
    let mut map = BTreeMap::new();
    for line in stdout.lines() {
        if let Some((k, v)) = line.split_once('=') {
            map.insert(k.trim().to_owned(), v.trim().to_owned());
        }
    }
    Ok(map)
}

#[test]
fn announcer_spotlight_champion_and_fight_only_sequences_match_exact_samples()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = unique_temp_dir("announcer_seq")?;
    write_tone_wav(&dir, "quarterfinal", 300, 0.5)?;
    write_tone_wav(&dir, "demon_katana", 350, 0.5)?;
    write_tone_wav(&dir, "versus", 200, 0.5)?;
    write_tone_wav(&dir, "dragon_slayer", 350, 0.5)?;
    write_tone_wav(&dir, "champion", 400, 0.6)?;
    write_tone_wav(&dir, "fight", 250, 0.6)?;
    write_tone_wav(&dir, "ko", 200, 0.6)?;
    write_tone_wav(&dir, "wins", 200, 0.6)?;

    // 1. Spotlight sequence: quarterfinal + left + versus + right
    let measured = AnnouncerTrack::measure_spotlight_samples(
        &dir,
        "quarterfinal",
        "demon_katana",
        "dragon_slayer",
    );
    assert!(
        measured > (AUDIO_SAMPLE_RATE as usize),
        "spotlight sequence should exceed 1.0s, got {measured} samples"
    );
    let spotlight_frames = 180_u64;
    let spot = AnnouncerTrack::assemble_spotlight(
        &dir,
        spotlight_frames,
        "quarterfinal",
        "demon_katana",
        "dragon_slayer",
    );
    assert_eq!(spot.clips_loaded(), 4);
    assert_eq!(
        spot.total_sample_frames(),
        usize::try_from(spotlight_frames)? * SAMPLES_PER_TICK
    );
    assert!(window_peak(spot.samples(), 2_400, 14_000) > 0.3);

    // 2. Champion sequence: [champion_id] + champion
    let champ = AnnouncerTrack::assemble_champion(&dir, 300, "demon_katana");
    assert_eq!(champ.clips_loaded(), 2);
    assert_eq!(champ.total_sample_frames(), 300 * SAMPLES_PER_TICK);
    assert!(window_peak(champ.samples(), 12_000, 26_000) > 0.3);

    // 3. MatchIntroAnnouncer::FightOnly plays only fight.wav (not left/versus/right) + KO sequence
    let fight_spec = AnnouncerSpec {
        total_frames: 240,
        left_id: Some("demon_katana".to_owned()),
        left_fallback_id: None,
        right_id: Some("dragon_slayer".to_owned()),
        right_fallback_id: None,
        winner_id: Some("demon_katana".to_owned()),
        winner_fallback_id: None,
        ko_tick: Some(120),
        intro_mode: MatchIntroAnnouncer::FightOnly,
        ..AnnouncerSpec::default()
    };
    let fight_track = AnnouncerTrack::assemble(&dir, &fight_spec);
    // fight (1) + ko + demon_katana + wins (3) = 4 clips total.
    assert_eq!(fight_track.clips_loaded(), 4);
    assert!(window_peak(fight_track.samples(), 2_400, 12_000) > 0.4);
    // After fight.wav (0.25s = 12_000 samples) until ko_tick (2.0s = 96_000) must be silent.
    assert_eq!(window_peak(fight_track.samples(), 20_000, 95_000), 0.0);

    // 4. MatchIntroAnnouncer::Disabled skips intro completely, still plays KO + winner + wins.
    let disabled_spec = AnnouncerSpec {
        intro_mode: MatchIntroAnnouncer::Disabled,
        ..fight_spec
    };
    let disabled_track = AnnouncerTrack::assemble(&dir, &disabled_spec);
    assert_eq!(disabled_track.clips_loaded(), 3);
    assert_eq!(window_peak(disabled_track.samples(), 0, 95_000), 0.0);
    assert!(window_peak(disabled_track.samples(), 96_000, 105_000) > 0.4);

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn custom_scene_without_bgm_or_voice_still_exports_concat_compatible_av_streams()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = unique_temp_dir("silent_scene")?;
    let out_mp4 = dir.join("00_custom_scene.mp4");
    let mut renderer = OffscreenRenderer::try_new(RenderConfig::new(AspectRatio::Widescreen16x9))?;

    let summary = export_custom_scene_to_mp4(
        &mut renderer,
        30,
        &out_mp4,
        None,
        &SceneAudioOptions::default(),
        |mesh, cam, _frame_idx, _total| {
            mesh.push_screen_rect(cam, 0.0, 0.0, cam.width_px, cam.height_px, SURFACE_ELEVATED);
            mesh.push_screen_rect(cam, 120.0, 120.0, 420.0, 80.0, PRIMARY);
            mesh.push_screen_segment(cam, [120.0, 260.0], [1800.0, 260.0], 6.0, PRIMARY);
            mesh.push_screen_text_centered(
                cam,
                "GRAND FINAL - GAME 1 (0-0)",
                960.0,
                145.0,
                4.0,
                ON_PRIMARY,
                None,
            );
        },
    )?;

    assert_eq!(summary.total_frames, 30);
    assert!(out_mp4.is_file());

    let video = ffprobe_stream_entries(&out_mp4, "v:0")?;
    let audio = ffprobe_stream_entries(&out_mp4, "a:0")?;

    assert_eq!(video.get("codec_name").map(String::as_str), Some("h264"));
    assert_eq!(video.get("pix_fmt").map(String::as_str), Some("yuv420p"));
    assert_eq!(video.get("width").map(String::as_str), Some("1920"));
    assert_eq!(video.get("height").map(String::as_str), Some("1080"));
    assert_eq!(video.get("pix_fmt").map(String::as_str), Some("yuv420p"));
    assert_eq!(
        video.get("sample_aspect_ratio").map(String::as_str),
        Some("1:1")
    );
    assert_eq!(
        video.get("display_aspect_ratio").map(String::as_str),
        Some("16:9")
    );
    assert_eq!(video.get("color_range").map(String::as_str), Some("tv"));
    assert_eq!(video.get("color_space").map(String::as_str), Some("bt709"));
    assert_eq!(
        video.get("color_primaries").map(String::as_str),
        Some("bt709")
    );
    assert_eq!(
        video.get("color_transfer").map(String::as_str),
        Some("bt709")
    );
    assert_eq!(video.get("r_frame_rate").map(String::as_str), Some("60/1"));
    assert_eq!(audio.get("codec_name").map(String::as_str), Some("aac"));
    assert_eq!(audio.get("sample_rate").map(String::as_str), Some("48000"));
    assert_eq!(audio.get("channels").map(String::as_str), Some("2"));

    let probed_dur = probe_media_duration_secs(&out_mp4)?;
    assert!(
        (probed_dur - 0.5).abs() < 0.15,
        "expected ~0.50s duration, got {probed_dur}"
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn concat_segments_joins_custom_scene_and_match_with_stream_copy()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = unique_temp_dir("concat_copy")?;
    let scene_mp4 = dir.join("00_scene.mp4");
    let match_mp4 = dir.join("01_match.mp4");
    let concat_list = dir.join("concat_list.txt");
    let final_mp4 = dir.join("tournament_final.mp4");

    let mut renderer = OffscreenRenderer::try_new(RenderConfig::new(AspectRatio::Widescreen16x9))?;
    export_custom_scene_to_mp4(
        &mut renderer,
        30,
        &scene_mp4,
        None,
        &SceneAudioOptions::default(),
        |mesh, cam, _frame_idx, _total| {
            mesh.push_screen_rect(cam, 0.0, 0.0, cam.width_px, cam.height_px, SURFACE_ELEVATED);
        },
    )?;

    let mut match_cfg = build_duel_match(48_209, "demon_katana", "dragon_slayer")?;
    match_cfg.rules.ultimates_enabled = true;
    let mut opts = ExportOptions::new(AspectRatio::Widescreen16x9, match_mp4.clone());
    opts.max_ticks = Some(30);
    opts.post_ko_ticks = 0;
    opts.intro_announcer = MatchIntroAnnouncer::FightOnly;
    opts.match_banner = Some("SEASON 1 CHAMPIONSHIP - QUARTERFINAL 1".to_owned());
    export_match_to_mp4_with_renderer(&mut renderer, &match_cfg, 48_209, &opts)?;

    fs::write(&concat_list, "file '00_scene.mp4'\nfile '01_match.mp4'\n")?;
    concat_segments_to_mp4(&concat_list, &final_mp4)?;

    let video = ffprobe_stream_entries(&final_mp4, "v:0")?;
    let audio = ffprobe_stream_entries(&final_mp4, "a:0")?;

    assert_eq!(video.get("width").map(String::as_str), Some("1920"));
    assert_eq!(video.get("height").map(String::as_str), Some("1080"));
    assert_eq!(video.get("pix_fmt").map(String::as_str), Some("yuv420p"));
    assert_eq!(
        video.get("sample_aspect_ratio").map(String::as_str),
        Some("1:1")
    );
    assert_eq!(
        video.get("display_aspect_ratio").map(String::as_str),
        Some("16:9")
    );
    assert_eq!(video.get("color_range").map(String::as_str), Some("tv"));
    assert_eq!(video.get("color_space").map(String::as_str), Some("bt709"));
    assert_eq!(
        video.get("color_primaries").map(String::as_str),
        Some("bt709")
    );
    assert_eq!(
        video.get("color_transfer").map(String::as_str),
        Some("bt709")
    );
    assert_eq!(video.get("r_frame_rate").map(String::as_str), Some("60/1"));
    assert_eq!(audio.get("codec_name").map(String::as_str), Some("aac"));
    assert_eq!(audio.get("sample_rate").map(String::as_str), Some("48000"));
    assert_eq!(audio.get("channels").map(String::as_str), Some("2"));

    let total_dur = probe_media_duration_secs(&final_mp4)?;
    assert!(
        (total_dur - 1.0).abs() < 0.2,
        "concatenated 30f+30f video should be ~1.0s, got {total_dur}"
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn sample_bo3_bracket() -> TournamentBracket {
    let mk = |round, label: &str, l: &str, r: &str, w: &str, dur: f32, score| MatchRecord {
        round,
        match_label: label.to_owned(),
        left_id: l.to_owned(),
        right_id: r.to_owned(),
        winner_id: w.to_owned(),
        seed: 48_209,
        duration_secs: dur,
        parries: 14,
        hits: 22,
        ultimates: 3,
        winner_hp_pct: 18.5,
        first_contact_secs: Some(0.5),
        max_gap_secs: 2.0,
        ultimates_left: 1,
        ultimates_right: 2,
        winner_hp: 30.0,
        winner_max_hp: 180.0,
        is_clutch: false,
        series_score: score,
        clutch_score: 84.0,
        attempts_evaluated: 48,
        final_state_hash: "0".repeat(64),
    };
    let matches = vec![
        mk(
            TournamentRound::Quarterfinal,
            "QF1",
            "demon_katana",
            "dragon_slayer",
            "demon_katana",
            38.2,
            None,
        ),
        mk(
            TournamentRound::Quarterfinal,
            "QF2",
            "executioner_axe",
            "primal_spear",
            "primal_spear",
            41.0,
            None,
        ),
        mk(
            TournamentRound::Quarterfinal,
            "QF3",
            "aegis_shield",
            "colosseum_gladius",
            "colosseum_gladius",
            36.5,
            None,
        ),
        mk(
            TournamentRound::Quarterfinal,
            "QF4",
            "titan_bow",
            "arcane_wand",
            "arcane_wand",
            39.8,
            None,
        ),
        mk(
            TournamentRound::Semifinal,
            "SF1",
            "demon_katana",
            "primal_spear",
            "demon_katana",
            42.1,
            None,
        ),
        mk(
            TournamentRound::Semifinal,
            "SF2",
            "colosseum_gladius",
            "arcane_wand",
            "colosseum_gladius",
            37.4,
            None,
        ),
        mk(
            TournamentRound::GrandFinal,
            "GF-G1",
            "demon_katana",
            "colosseum_gladius",
            "demon_katana",
            40.0,
            Some((1, 0)),
        ),
        mk(
            TournamentRound::GrandFinal,
            "GF-G2",
            "demon_katana",
            "colosseum_gladius",
            "colosseum_gladius",
            35.4,
            Some((1, 1)),
        ),
        mk(
            TournamentRound::GrandFinal,
            "GF-G3",
            "demon_katana",
            "colosseum_gladius",
            "demon_katana",
            44.2,
            Some((2, 1)),
        ),
    ];
    TournamentBracket {
        title: "Season 1 Championship".to_owned(),
        tournament_seed: 202_601,
        ultimates: true,
        ultimate_mode: sim_core::UltimateMode::Classic,
        grand_final_format: GrandFinalFormat::Bo3,
        physics: sim_core::PhysicsProfile::default(),
        arena: sim_core::ArenaPreset::default(),
        entrants: [
            "demon_katana".to_owned(),
            "dragon_slayer".to_owned(),
            "executioner_axe".to_owned(),
            "primal_spear".to_owned(),
            "aegis_shield".to_owned(),
            "colosseum_gladius".to_owned(),
            "titan_bow".to_owned(),
            "arcane_wand".to_owned(),
        ],
        config_hash: "a".repeat(64),
        matches,
        champion_id: "demon_katana".to_owned(),
        runner_up_id: "colosseum_gladius".to_owned(),
        grand_final_score: Some((2, 1)),
        stats: TournamentStats {
            total_matches: 9,
            total_parries: 126,
            total_hits: 198,
            total_ultimates: 27,
            fastest_ko_secs: 35.4,
            fastest_ko_match_label: "GF-G2".to_owned(),
            fastest_ko_winner_id: "colosseum_gladius".to_owned(),
        },
    }
}

fn distinct_rgb_count(rgba: &[u8]) -> usize {
    let mut colors: BTreeSet<(u8, u8, u8)> = BTreeSet::new();
    for &[r, g, b, _] in rgba.as_chunks::<4>().0.iter().step_by(43) {
        colors.insert((r, g, b));
    }
    colors.len()
}

#[test]
#[allow(clippy::too_many_lines)]
fn all_three_tournament_scenes_render_non_blank_animated_and_deterministic_frames()
-> Result<(), Box<dyn std::error::Error>> {
    let bracket = sample_bo3_bracket();
    let mut renderer = OffscreenRenderer::try_new(RenderConfig::new(AspectRatio::Widescreen16x9))?;
    let expected_len = 1920 * 1080 * 4;

    // 1. BracketScene Intro & Transition (QF1 + GF-G1 + GF-G3)
    for (mode, total) in [
        (BracketSceneMode::Intro, BRACKET_INTRO_FRAMES),
        (
            BracketSceneMode::Transition {
                completed_match_index: 0,
            },
            BRACKET_TRANSITION_FRAMES,
        ),
        (
            BracketSceneMode::Transition {
                completed_match_index: 6,
            },
            BRACKET_TRANSITION_FRAMES,
        ),
        (
            BracketSceneMode::Transition {
                completed_match_index: 8,
            },
            BRACKET_TRANSITION_FRAMES,
        ),
    ] {
        let spec = BracketSceneSpec {
            bracket: &bracket,
            mode,
        };
        let f_start = renderer
            .render_custom_frame(|mesh, cam| {
                build_bracket_scene_mesh(mesh, cam, &spec, 0, total);
            })?
            .to_vec();
        let f_mid = renderer
            .render_custom_frame(|mesh, cam| {
                build_bracket_scene_mesh(mesh, cam, &spec, total / 2, total);
            })?
            .to_vec();
        let f_mid_repeat = renderer
            .render_custom_frame(|mesh, cam| {
                build_bracket_scene_mesh(mesh, cam, &spec, total / 2, total);
            })?
            .to_vec();
        assert_eq!(f_start.len(), expected_len);
        assert_eq!(f_mid, f_mid_repeat, "scene rendering must be deterministic");
        assert_ne!(f_start, f_mid, "bracket scene must animate across frames");
        assert!(
            distinct_rgb_count(&f_mid) >= 8,
            "bracket scene must have rich colosseum palette diversity"
        );
    }

    // 2. SpotlightScene (QF1 & GF-G2 with prior BO3 score 1-0)
    let gf_g2 = bracket.matches.get(7).ok_or("missing GF-G2")?;
    let spot_spec = SpotlightSceneSpec {
        title: &bracket.title,
        record: gf_g2,
        ultimates: true,
        grand_final_format: GrandFinalFormat::Bo3,
        prior_series_score: Some((1, 0)),
    };
    let s0 = renderer
        .render_custom_frame(|mesh, cam| {
            build_spotlight_scene_mesh(mesh, cam, &spot_spec, 0, SPOTLIGHT_BASE_FRAMES);
        })?
        .to_vec();
    let s_mid = renderer
        .render_custom_frame(|mesh, cam| {
            build_spotlight_scene_mesh(mesh, cam, &spot_spec, 90, SPOTLIGHT_BASE_FRAMES);
        })?
        .to_vec();
    assert_eq!(s_mid.len(), expected_len);
    assert_ne!(s0, s_mid, "spotlight scene must animate entrance");
    assert!(distinct_rgb_count(&s_mid) >= 8);

    // 3. ChampionScene
    let champ_spec = ChampionSceneSpec { bracket: &bracket };
    let c0 = renderer
        .render_custom_frame(|mesh, cam| {
            build_champion_scene_mesh(mesh, cam, &champ_spec, 0, CHAMPION_PODIUM_FRAMES);
        })?
        .to_vec();
    let c_mid = renderer
        .render_custom_frame(|mesh, cam| {
            build_champion_scene_mesh(mesh, cam, &champ_spec, 150, CHAMPION_PODIUM_FRAMES);
        })?
        .to_vec();
    assert_eq!(c_mid.len(), expected_len);
    assert_ne!(
        c0, c_mid,
        "champion scene must animate podium particles/aura"
    );
    // 4. Regression: Transition with out-of-range `usize::MAX` must not overflow or wrap to QF1,
    // and 9:16 renderer must be rejected cleanly by 16:9 scene exporters.
    let overflow_spec = BracketSceneSpec {
        bracket: &bracket,
        mode: BracketSceneMode::Transition {
            completed_match_index: usize::MAX,
        },
    };
    let overflow_frame = renderer.render_custom_frame(|mesh, cam| {
        build_bracket_scene_mesh(
            mesh,
            cam,
            &overflow_spec,
            BRACKET_TRANSITION_FRAMES - 1,
            BRACKET_TRANSITION_FRAMES,
        );
    })?;
    assert_eq!(overflow_frame.len(), expected_len);

    let mut vertical_renderer =
        OffscreenRenderer::try_new(RenderConfig::new(AspectRatio::Vertical9x16))?;
    let vertical_err = export_bracket_scene_to_mp4(
        &mut vertical_renderer,
        &overflow_spec,
        &SceneAudioOptions::default(),
        Path::new("unused_vertical.mp4"),
    );
    assert!(
        vertical_err.is_err(),
        "16:9 tournament scene exporter must reject 9:16 renderer"
    );

    Ok(())
}

#[test]
fn spotlight_auto_extends_duration_when_voice_bank_exceeds_three_seconds()
-> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(
        resolve_spotlight_frames(
            None,
            TournamentRound::Quarterfinal,
            "demon_katana",
            "dragon_slayer",
        ),
        SPOTLIGHT_BASE_FRAMES
    );

    let dir = unique_temp_dir("spotlight_extend")?;
    write_tone_wav(&dir, "quarterfinal", 1_160, 0.5)?;
    write_tone_wav(&dir, "colosseum_gladius", 1_560, 0.5)?;
    write_tone_wav(&dir, "versus", 730, 0.5)?;
    write_tone_wav(&dir, "executioner_axe", 1_480, 0.5)?;

    let frames = resolve_spotlight_frames(
        Some(&dir),
        TournamentRound::Quarterfinal,
        "colosseum_gladius",
        "executioner_axe",
    );
    // Total clips = 4.93s + gaps (~0.20s) + lead-in (0.05s) + tail pad (0.40s) ≈ 5.58s ≈ 335 frames.
    assert!(
        frames >= 320,
        "spotlight frames must auto-extend past 3.0s to fit full 4-clip voice-bank, got {frames}"
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn tournament_scene_exporters_produce_concat_compatible_16x9_mp4s()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = unique_temp_dir("full_scene_concat")?;
    let vb_dir = dir.join("vb");
    fs::create_dir_all(&vb_dir)?;
    write_tone_wav(&vb_dir, "quarterfinal", 300, 0.5)?;
    write_tone_wav(&vb_dir, "demon_katana", 300, 0.5)?;
    write_tone_wav(&vb_dir, "versus", 200, 0.5)?;
    write_tone_wav(&vb_dir, "dragon_slayer", 300, 0.5)?;
    write_tone_wav(&vb_dir, "champion", 350, 0.6)?;

    let bracket = sample_bo3_bracket();
    let qf1 = bracket.matches.first().ok_or("missing QF1")?;
    let mut renderer = OffscreenRenderer::try_new(RenderConfig::new(AspectRatio::Widescreen16x9))?;
    let audio = SceneAudioOptions::default();

    let intro_mp4 = dir.join("00_intro.mp4");
    let spot_mp4 = dir.join("01_spot.mp4");
    let champ_mp4 = dir.join("02_champ.mp4");
    let concat_list = dir.join("concat_list.txt");
    let final_mp4 = dir.join("final.mp4");

    export_bracket_scene_to_mp4(
        &mut renderer,
        &BracketSceneSpec {
            bracket: &bracket,
            mode: BracketSceneMode::Intro,
        },
        &audio,
        &intro_mp4,
    )?;
    export_spotlight_scene_to_mp4(
        &mut renderer,
        &SpotlightSceneSpec {
            title: &bracket.title,
            record: qf1,
            ultimates: true,
            grand_final_format: GrandFinalFormat::Bo3,
            prior_series_score: None,
        },
        Some(&vb_dir),
        &audio,
        &spot_mp4,
    )?;
    export_champion_scene_to_mp4(
        &mut renderer,
        &ChampionSceneSpec { bracket: &bracket },
        Some(&vb_dir),
        &audio,
        &champ_mp4,
    )?;

    fs::write(
        &concat_list,
        "file '00_intro.mp4'\nfile '01_spot.mp4'\nfile '02_champ.mp4'\n",
    )?;
    concat_segments_to_mp4(&concat_list, &final_mp4)?;

    let video = ffprobe_stream_entries(&final_mp4, "v:0")?;
    let audio_s = ffprobe_stream_entries(&final_mp4, "a:0")?;
    assert_eq!(video.get("width").map(String::as_str), Some("1920"));
    assert_eq!(video.get("height").map(String::as_str), Some("1080"));
    assert_eq!(video.get("pix_fmt").map(String::as_str), Some("yuv420p"));
    assert_eq!(
        video.get("sample_aspect_ratio").map(String::as_str),
        Some("1:1")
    );
    assert_eq!(
        video.get("display_aspect_ratio").map(String::as_str),
        Some("16:9")
    );
    assert_eq!(video.get("color_range").map(String::as_str), Some("tv"));
    assert_eq!(video.get("color_space").map(String::as_str), Some("bt709"));
    assert_eq!(
        video.get("color_primaries").map(String::as_str),
        Some("bt709")
    );
    assert_eq!(
        video.get("color_transfer").map(String::as_str),
        Some("bt709")
    );
    assert_eq!(video.get("r_frame_rate").map(String::as_str), Some("60/1"));
    assert_eq!(audio_s.get("codec_name").map(String::as_str), Some("aac"));
    assert_eq!(
        audio_s.get("sample_rate").map(String::as_str),
        Some("48000")
    );
    assert_eq!(audio_s.get("channels").map(String::as_str), Some("2"));

    let total_dur = probe_media_duration_secs(&final_mp4)?;
    // Intro (4.0s) + Spotlight (3.0s) + Champion (5.0s) = 12.0s
    assert!(
        (total_dur - 12.0).abs() < 0.35,
        "expected ~12.0s concatenated duration, got {total_dur}"
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

fn pixel_rgb_at(rgba: &[u8], width: usize, x: usize, y: usize) -> Result<[u8; 3], String> {
    let idx = y
        .checked_mul(width)
        .and_then(|row| row.checked_add(x))
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| format!("pixel index overflow for ({x}, {y})"))?;
    let slice = rgba
        .get(idx..idx + 3)
        .ok_or_else(|| format!("pixel out of bounds at ({x}, {y})"))?;
    <[u8; 3]>::try_from(slice).map_err(|err| format!("pixel slice error at ({x}, {y}): {err}"))
}

fn is_gold_spark(rgb: [u8; 3]) -> bool {
    rgb[0] >= 200 && rgb[1] >= 165 && rgb[0] > rgb[2].saturating_add(50)
}

#[test]
#[allow(clippy::too_many_lines)]
fn bo3_scoreboard_pips_light_up_accurately_and_clear_score_text_for_all_states()
-> Result<(), Box<dyn std::error::Error>> {
    struct Bo3PipCase {
        expected: (u8, u8),
        completed_idx: usize,
        override_score: Option<(u8, u8)>,
    }

    let base = sample_bo3_bracket();
    let mut renderer = OffscreenRenderer::try_new(RenderConfig::new(AspectRatio::Widescreen16x9))?;

    // Check all 8 BO3 score states:
    // (0,0) before GF, (1,0), (0,1), (1,1), (2,0), (0,2), (2,1), (1,2).
    let cases = [
        Bo3PipCase {
            expected: (0, 0),
            completed_idx: 0,
            override_score: None,
        },
        Bo3PipCase {
            expected: (1, 0),
            completed_idx: 6,
            override_score: Some((1, 0)),
        },
        Bo3PipCase {
            expected: (0, 1),
            completed_idx: 6,
            override_score: Some((0, 1)),
        },
        Bo3PipCase {
            expected: (1, 1),
            completed_idx: 7,
            override_score: Some((1, 1)),
        },
        Bo3PipCase {
            expected: (2, 0),
            completed_idx: 7,
            override_score: Some((2, 0)),
        },
        Bo3PipCase {
            expected: (0, 2),
            completed_idx: 7,
            override_score: Some((0, 2)),
        },
        Bo3PipCase {
            expected: (2, 1),
            completed_idx: 8,
            override_score: Some((2, 1)),
        },
        Bo3PipCase {
            expected: (1, 2),
            completed_idx: 8,
            override_score: Some((1, 2)),
        },
    ];

    for Bo3PipCase {
        expected: (lw, rw),
        completed_idx,
        override_score,
    } in cases
    {
        let mut bracket = base.clone();
        if let Some(score) = override_score {
            let slot = bracket
                .matches
                .get_mut(completed_idx)
                .ok_or("missing GF match slot in sample bracket")?;
            slot.series_score = Some(score);
            if lw >= 2 {
                slot.winner_id.clone_from(&slot.left_id);
                bracket.champion_id.clone_from(&slot.left_id);
                bracket.runner_up_id.clone_from(&slot.right_id);
                bracket.grand_final_score = Some((lw, rw));
            } else if rw >= 2 {
                slot.winner_id.clone_from(&slot.right_id);
                bracket.champion_id.clone_from(&slot.right_id);
                bracket.runner_up_id.clone_from(&slot.left_id);
                bracket.grand_final_score = Some((lw, rw));
            }
            // Trim any subsequent matches if the series ended in 2 games (2-0 or 0-2).
            if lw >= 2 || rw >= 2 {
                bracket.matches.truncate(completed_idx + 1);
            }
        }

        let spec = BracketSceneSpec {
            bracket: &bracket,
            mode: BracketSceneMode::Transition {
                completed_match_index: completed_idx,
            },
        };
        let frame = renderer
            .render_custom_frame(|mesh, cam| {
                build_bracket_scene_mesh(
                    mesh,
                    cam,
                    &spec,
                    BRACKET_TRANSITION_FRAMES - 1,
                    BRACKET_TRANSITION_FRAMES,
                );
            })?
            .to_vec();

        // Left finalist pips (top slot): x=830 (pip 0), x=854 (pip 1), y=495.
        let left_pips = [
            pixel_rgb_at(&frame, 1920, 830, 495)?,
            pixel_rgb_at(&frame, 1920, 854, 495)?,
        ];
        // Right finalist pips (bottom slot): x=1090 (pip 0), x=1066 (pip 1), y=495.
        let right_pips = [
            pixel_rgb_at(&frame, 1920, 1090, 495)?,
            pixel_rgb_at(&frame, 1920, 1066, 495)?,
        ];

        for (pip_idx, rgb) in left_pips.into_iter().enumerate() {
            let expected_lit = pip_idx < usize::from(lw);
            assert_eq!(
                is_gold_spark(rgb),
                expected_lit,
                "score {lw}-{rw}: left pip {pip_idx} expected lit={expected_lit}, got rgb={rgb:?}"
            );
        }
        for (pip_idx, rgb) in right_pips.into_iter().enumerate() {
            let expected_lit = pip_idx < usize::from(rw);
            assert_eq!(
                is_gold_spark(rgb),
                expected_lit,
                "score {lw}-{rw}: right pip {pip_idx} expected lit={expected_lit}, got rgb={rgb:?}"
            );
        }

        // Verify clean gap columns between pips and centered "{lw} - {rw}" score text
        // (no text glyph pixels encroaching into x=884 or x=1036 across y=482..=508).
        for gap_x in [884_usize, 1036_usize] {
            for y in 482_usize..=508_usize {
                let rgb = pixel_rgb_at(&frame, 1920, gap_x, y)?;
                assert!(
                    !is_gold_spark(rgb),
                    "score {lw}-{rw}: unexpected bright glyph pixel at ({gap_x}, {y}) rgb={rgb:?} — score text overlapping pips"
                );
            }
        }
    }

    Ok(())
}

fn is_warm_sandstone(rgb: [u8; 3]) -> bool {
    // Warm sandstone always leans amber-brown (R > G > B) and never cool dark slate (#16191E).
    rgb[0] >= 48 && rgb[0] > rgb[1] && rgb[1] > rgb[2]
}

fn is_parchment_ivory(rgb: [u8; 3]) -> bool {
    rgb[0] >= 225 && rgb[1] >= 218 && rgb[2] >= 200 && rgb[0] >= rgb[2]
}

#[test]
fn warm_sandstone_palette_constants_have_valid_linear_channels() {
    let tokens = [
        BG_SANDSTONE_DARK,
        BG_SANDSTONE_MED,
        BG_SANDSTONE_LIGHT,
        PARCHMENT_IVORY,
        PARCHMENT_SHADOW,
        BRONZE_BORDER,
        GOLD_ACCENT,
        TEXT_DARK_CHARCOAL,
        TEXT_CREAM_LIGHT,
        BADGE_WIN_GREEN,
        BADGE_ELIM_RED,
        ACCENT_STEEL_BLUE,
    ];
    for c in tokens {
        for ch in c {
            assert!(
                (0.0..=1.0).contains(&ch),
                "palette channel out of range: {c:?}"
            );
        }
        assert!(
            (c[3] - 1.0).abs() < 1e-6,
            "opaque token must have alpha 1.0"
        );
    }
    // Warm sandstone dark must be warmer (R > B) and parchment much brighter than shadow.
    const {
        assert!(BG_SANDSTONE_DARK[0] > BG_SANDSTONE_DARK[2]);
        assert!(PARCHMENT_IVORY[0] > PARCHMENT_SHADOW[0] + 0.5);
        assert!(GOLD_ACCENT[0] > GOLD_ACCENT[2] + 0.3);
        assert!(BADGE_WIN_GREEN[1] > BADGE_WIN_GREEN[0]);
        assert!(BADGE_ELIM_RED[0] > BADGE_ELIM_RED[2]);
        assert!(ACCENT_STEEL_BLUE[2] > ACCENT_STEEL_BLUE[0]);
    }
}

#[test]
fn tournament_scenes_render_warm_sandstone_backdrop_and_parchment_cards()
-> Result<(), Box<dyn std::error::Error>> {
    let bracket = sample_bo3_bracket();
    let mut renderer = OffscreenRenderer::try_new(RenderConfig::new(AspectRatio::Widescreen16x9))?;

    // 1. BracketScene: warm sandstone backdrop + parchment participant card + parchment footer.
    let bracket_spec = BracketSceneSpec {
        bracket: &bracket,
        mode: BracketSceneMode::Intro,
    };
    let b_frame = renderer
        .render_custom_frame(|mesh, cam| {
            build_bracket_scene_mesh(
                mesh,
                cam,
                &bracket_spec,
                BRACKET_INTRO_FRAMES / 2,
                BRACKET_INTRO_FRAMES,
            );
        })?
        .to_vec();
    let b_bg = pixel_rgb_at(&b_frame, 1920, 8, 540)?;
    assert!(
        is_warm_sandstone(b_bg),
        "bracket backdrop edge must be warm sandstone, got {b_bg:?}"
    );
    // Inside QF1 top-left card parchment area (right half of card, away from icon & text).
    let b_card = pixel_rgb_at(&b_frame, 1920, 330, 252)?;
    assert!(
        is_parchment_ivory(b_card),
        "bracket slot card must use parchment ivory fill, got {b_card:?}"
    );
    // Inside bottom parchment banner (left padding clear of centered text).
    let b_footer = pixel_rgb_at(&b_frame, 1920, 210, 1010)?;
    assert!(
        is_parchment_ivory(b_footer),
        "bracket bottom banner must use parchment ivory fill, got {b_footer:?}"
    );

    // 2. SpotlightScene: warm sandstone backdrop + parchment left/right cards.
    let qf1 = bracket.matches.first().ok_or("missing QF1")?;
    let spot_spec = SpotlightSceneSpec {
        title: &bracket.title,
        record: qf1,
        ultimates: true,
        grand_final_format: GrandFinalFormat::Bo3,
        prior_series_score: None,
    };
    let s_frame = renderer
        .render_custom_frame(|mesh, cam| {
            build_spotlight_scene_mesh(mesh, cam, &spot_spec, 90, SPOTLIGHT_BASE_FRAMES);
        })?
        .to_vec();
    let s_bg = pixel_rgb_at(&s_frame, 1920, 10, 540)?;
    assert!(
        is_warm_sandstone(s_bg),
        "spotlight backdrop edge must be warm sandstone, got {s_bg:?}"
    );
    // Left & right parchment card interior near top corners (away from medallion and text).
    let s_left_card = pixel_rgb_at(&s_frame, 1920, 145, 260)?;
    let s_right_card = pixel_rgb_at(&s_frame, 1920, 1775, 260)?;
    assert!(
        is_parchment_ivory(s_left_card),
        "spotlight left card must be parchment ivory, got {s_left_card:?}"
    );
    assert!(
        is_parchment_ivory(s_right_card),
        "spotlight right card must be parchment ivory, got {s_right_card:?}"
    );

    // 3. ChampionScene: warm sandstone backdrop + parchment bottom stat card.
    let champ_spec = ChampionSceneSpec { bracket: &bracket };
    let c_frame = renderer
        .render_custom_frame(|mesh, cam| {
            build_champion_scene_mesh(mesh, cam, &champ_spec, 150, CHAMPION_PODIUM_FRAMES);
        })?
        .to_vec();
    let c_bg = pixel_rgb_at(&c_frame, 1920, 10, 540)?;
    assert!(
        is_warm_sandstone(c_bg),
        "champion backdrop edge must be warm sandstone, got {c_bg:?}"
    );
    // Inside first bottom stat card parchment interior (top-left padding away from text).
    let c_stat = pixel_rgb_at(&c_frame, 1920, 130, 886)?;
    assert!(
        is_parchment_ivory(c_stat),
        "champion stat card must use parchment ivory fill, got {c_stat:?}"
    );

    Ok(())
}

#[test]
fn match_arena_16x9_tournament_mode_renders_sandstone_tribunes_and_hanging_banners()
-> Result<(), Box<dyn std::error::Error>> {
    let mut cfg = build_duel_match(48_209, "dragon_slayer", "titan_bow")?;
    cfg.rules.ultimates_enabled = true;
    let world = sim_core::SimulationWorld::try_new(&cfg)?;
    let snap = world.snapshot();
    let mut fx = sim_render::FxState::default();
    fx.update_with_contestants(&snap, &cfg.contestants);

    let mut renderer = OffscreenRenderer::try_new(RenderConfig::new(AspectRatio::Widescreen16x9))?;
    let frame = renderer
        .render_frame_with_banner(
            &cfg.arena,
            &cfg.contestants,
            &snap,
            &fx,
            Some("SEASON 1 CHAMPIONSHIP | GRAND FINAL - GAME 3 (1-1)"),
        )?
        .to_vec();

    // Outer left/right tribune tiers between side pillars and the decagon must be warm sandstone.
    let left_tribune_px = pixel_rgb_at(&frame, 1920, 420, 540)?;
    let right_tribune_px = pixel_rgb_at(&frame, 1920, 1500, 540)?;
    assert!(
        is_warm_sandstone(left_tribune_px) && is_warm_sandstone(right_tribune_px),
        "tournament 16:9 match arena outer tribunes must be warm sandstone, got left={left_tribune_px:?} right={right_tribune_px:?}"
    );

    // Left vertical banner zone must contain crimson cloth pixels (`BADGE_ELIM_RED`).
    let mut red_banner_px = 0_usize;
    for y in 420_usize..660_usize {
        for x in 45_usize..175_usize {
            let [r, g, b] = pixel_rgb_at(&frame, 1920, x, y)?;
            if r >= 120 && r > g.saturating_add(45) && r > b.saturating_add(45) {
                red_banner_px += 1;
            }
        }
    }
    assert!(
        red_banner_px > 2_000,
        "expected left crimson colosseum banner in tournament 16:9 arena, found {red_banner_px} px"
    );

    // Right vertical banner zone must contain steel-blue cloth pixels (`ACCENT_STEEL_BLUE`).
    let mut blue_banner_px = 0_usize;
    for y in 420_usize..660_usize {
        for x in 1745_usize..1875_usize {
            let [r, g, b] = pixel_rgb_at(&frame, 1920, x, y)?;
            if b >= 95 && b > r.saturating_add(35) && g > r.saturating_add(25) {
                blue_banner_px += 1;
            }
        }
    }
    assert!(
        blue_banner_px > 2_000,
        "expected right steel-blue colosseum banner in tournament 16:9 arena, found {blue_banner_px} px"
    );

    Ok(())
}

#[test]
fn bracket_up_next_badge_and_champion_stat_sublabels_have_high_dark_contrast()
-> Result<(), Box<dyn std::error::Error>> {
    let bracket = sample_bo3_bracket();
    let mut renderer = OffscreenRenderer::try_new(RenderConfig::new(AspectRatio::Widescreen16x9))?;

    let is_dark_charcoal = |rgb: [u8; 3]| -> bool { rgb[0] <= 50 && rgb[1] <= 45 && rgb[2] <= 40 };

    // 1. BracketScene Intro (QF1 UP NEXT badge) & Transition (GF-G2 -> GF-G3 UP NEXT finalist badge):
    // crisp 2x2-aligned dark charcoal glyph strokes inside the gold UP NEXT pill.
    let intro_spec = BracketSceneSpec {
        bracket: &bracket,
        mode: BracketSceneMode::Intro,
    };
    let intro_frame = renderer
        .render_custom_frame(|mesh, cam| {
            build_bracket_scene_mesh(
                mesh,
                cam,
                &intro_spec,
                BRACKET_INTRO_FRAMES / 2,
                BRACKET_INTRO_FRAMES,
            );
        })?
        .to_vec();
    let mut qf_up_next_dark_px = 0_usize;
    for y in 244_usize..264_usize {
        for x in 126_usize..222_usize {
            if is_dark_charcoal(pixel_rgb_at(&intro_frame, 1920, x, y)?) {
                qf_up_next_dark_px += 1;
            }
        }
    }
    assert!(
        qf_up_next_dark_px >= 220,
        "QF1 UP NEXT badge must render crisp bold dark charcoal text, found {qf_up_next_dark_px} px"
    );

    let gf_spec = BracketSceneSpec {
        bracket: &bracket,
        mode: BracketSceneMode::Transition {
            completed_match_index: 7,
        },
    };
    let gf_frame = renderer
        .render_custom_frame(|mesh, cam| {
            build_bracket_scene_mesh(
                mesh,
                cam,
                &gf_spec,
                BRACKET_TRANSITION_FRAMES - 1,
                BRACKET_TRANSITION_FRAMES,
            );
        })?
        .to_vec();
    let mut gf_up_next_dark_px = 0_usize;
    for y in 428_usize..448_usize {
        for x in 884_usize..980_usize {
            if is_dark_charcoal(pixel_rgb_at(&gf_frame, 1920, x, y)?) {
                gf_up_next_dark_px += 1;
            }
        }
    }
    assert!(
        gf_up_next_dark_px >= 220,
        "Grand Final UP NEXT badge must render crisp bold dark charcoal text, found {gf_up_next_dark_px} px"
    );

    // 2. ChampionScene: all 4 bottom stat card sub-labels must use high-contrast dark charcoal
    // over PARCHMENT_IVORY (not faint green/terracotta accent tones).
    let champ_spec = ChampionSceneSpec { bracket: &bracket };
    let champ_frame = renderer
        .render_custom_frame(|mesh, cam| {
            build_champion_scene_mesh(mesh, cam, &champ_spec, 150, CHAMPION_PODIUM_FRAMES);
        })?
        .to_vec();
    for (card_idx, card_left) in [102_usize, 538, 974, 1410].into_iter().enumerate() {
        let mut dark_sub_px = 0_usize;
        for y in 964_usize..992_usize {
            for x in (card_left + 16)..(card_left + 392) {
                if is_dark_charcoal(pixel_rgb_at(&champ_frame, 1920, x, y)?) {
                    dark_sub_px += 1;
                }
            }
        }
        assert!(
            dark_sub_px >= 120,
            "ChampionScene stat card {card_idx} sub-label must use high-contrast dark charcoal over parchment, found {dark_sub_px} px"
        );
    }

    Ok(())
}

#[test]
fn real_kuro_voice_bank_loads_full_spotlight_and_champion_clips()
-> Result<(), Box<dyn std::error::Error>> {
    let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    let kuro_dir = workspace_root.join("assets/voice_bank_kuro");
    assert!(
        kuro_dir.is_dir(),
        "expected tracked voice bank at {}",
        kuro_dir.display()
    );

    for (round, left, right) in [
        (
            TournamentRound::Quarterfinal,
            "demon_katana",
            "aegis_shield",
        ),
        (TournamentRound::Semifinal, "aegis_shield", "titan_bow"),
        (
            TournamentRound::GrandFinal,
            "aegis_shield",
            "executioner_axe",
        ),
    ] {
        let frames = resolve_spotlight_frames(Some(&kuro_dir), round, left, right);
        let track = AnnouncerTrack::assemble_spotlight(
            &kuro_dir,
            frames,
            round.voice_clip_id(),
            left,
            right,
        );
        assert_eq!(
            track.clips_loaded(),
            4,
            "Spotlight {round:?} must load round + left + versus + right clips"
        );
        assert_eq!(
            track.total_sample_frames(),
            usize::try_from(frames)? * SAMPLES_PER_TICK
        );
        assert_eq!(
            track.active_windows().first().map(|window| window.0),
            Some(INTRO_START_SAMPLES)
        );
    }

    let champion =
        AnnouncerTrack::assemble_champion(&kuro_dir, CHAMPION_PODIUM_FRAMES, "executioner_axe");
    assert_eq!(
        champion.clips_loaded(),
        2,
        "ChampionScene must load champion weapon clip and champion.wav"
    );
    assert_eq!(
        champion.total_sample_frames(),
        usize::try_from(CHAMPION_PODIUM_FRAMES)? * SAMPLES_PER_TICK
    );
    assert_eq!(
        champion.active_windows().first().map(|window| window.0),
        Some(CHAMPION_START_SAMPLES)
    );
    Ok(())
}

fn ffprobe_stream_duration(path: &Path, selector: &str) -> Result<f64, Box<dyn std::error::Error>> {
    let output = Command::new("ffprobe")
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
        output.status.success(),
        "ffprobe duration failed for {}: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(String::from_utf8(output.stdout)?.trim().parse()?)
}

#[test]
fn shorts_fight_immediate_starts_at_sample_zero_with_hajime_rotation()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = unique_temp_dir("shorts_immediate")?;
    write_tone_wav(&dir, "fight", 200, 0.30)?;
    write_tone_wav(&dir, "hajime", 200, 0.60)?;

    let even_track = AnnouncerTrack::assemble(
        &dir,
        &AnnouncerSpec {
            total_frames: 60,
            match_seed: 49_584,
            intro_mode: MatchIntroAnnouncer::FightImmediate,
            ..AnnouncerSpec::default()
        },
    );
    assert_eq!(even_track.clips_loaded(), 1);
    assert_eq!(
        even_track.active_windows().first().map(|window| window.0),
        Some(0),
        "FightImmediate must start at sample 0"
    );
    assert!((window_peak(even_track.samples(), 0, 1_000) - 0.30).abs() < 0.02);

    let odd_track = AnnouncerTrack::assemble(
        &dir,
        &AnnouncerSpec {
            total_frames: 60,
            match_seed: 49_585,
            intro_mode: MatchIntroAnnouncer::FightImmediate,
            ..AnnouncerSpec::default()
        },
    );
    assert_eq!(
        odd_track.active_windows().first().map(|window| window.0),
        Some(0),
        "Hajime FightImmediate must also start at sample 0"
    );
    assert!((window_peak(odd_track.samples(), 0, 1_000) - 0.60).abs() < 0.02);

    let fight_only = AnnouncerTrack::assemble(
        &dir,
        &AnnouncerSpec {
            total_frames: 60,
            match_seed: 49_585,
            intro_mode: MatchIntroAnnouncer::FightOnly,
            ..AnnouncerSpec::default()
        },
    );
    assert_eq!(
        fight_only.active_windows().first().map(|window| window.0),
        Some(INTRO_START_SAMPLES),
        "FightOnly must keep the 0.05s tournament offset"
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn shorts_vertical_9x16_export_has_zero_av_drift_with_fight_immediate_and_sidechain_audio()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = unique_temp_dir("shorts_export")?;
    let voice_dir = dir.join("voice");
    fs::create_dir_all(&voice_dir)?;
    for (stem, ms, amp) in [
        ("fight", 200_usize, 0.30_f32),
        ("hajime", 220, 0.45),
        ("ko", 260, 0.40),
        ("ko_clutch", 280, 0.50),
        ("demon_katana_wins", 300, 0.55),
        ("aegis_shield_wins", 300, 0.55),
        ("wins", 180, 0.35),
    ] {
        write_tone_wav(&voice_dir, stem, ms, amp)?;
    }
    write_tone_wav(&dir, "bgm", 2_000, 0.45)?;
    let bgm_path = dir.join("bgm.wav");
    let out_mp4 = dir.join("shorts_qf1.mp4");

    let mut config = build_duel_match_with_arena(
        49_585,
        "demon_katana",
        "aegis_shield",
        ArenaPreset::ChamferedSquare,
    )?;
    config.rules.ultimates_enabled = true;
    config.physics = PhysicsProfile::Bouncy;

    let mut opts = ExportOptions::new(AspectRatio::Vertical9x16, out_mp4.clone());
    opts.theme = RenderTheme::Colosseum;
    opts.max_ticks = Some(90);
    opts.voice_bank_dir = Some(voice_dir);
    opts.bgm_path = Some(bgm_path);
    opts.bgm_start_secs = 0.0;
    opts.intro_announcer = MatchIntroAnnouncer::FightImmediate;
    opts.pre_contact_lead_secs = Some(0.25);
    opts.post_ko_secs = Some(2.0);
    opts.hook_callout = Some(String::from("PICK YOUR WINNER!"));
    opts.match_banner = Some(String::from(
        "SEASON 2: 8-WEAPON COLOSSEUM TOURNAMENT  |  QUARTERFINAL 1",
    ));

    let summary = export_match_to_mp4(&config, 49_585, &opts)?;
    assert_eq!(summary.width, 1080);
    assert_eq!(summary.height, 1920);
    assert!(
        summary.start_tick > 0,
        "0.25s pre-contact lead must trim lead-in"
    );
    assert!(summary.audio_enabled);

    let video = ffprobe_stream_entries(&out_mp4, "v:0")?;
    let audio = ffprobe_stream_entries(&out_mp4, "a:0")?;
    assert_eq!(video.get("codec_name").map(String::as_str), Some("h264"));
    assert_eq!(video.get("width").map(String::as_str), Some("1080"));
    assert_eq!(video.get("height").map(String::as_str), Some("1920"));
    assert_eq!(video.get("pix_fmt").map(String::as_str), Some("yuv420p"));
    assert_eq!(
        video.get("sample_aspect_ratio").map(String::as_str),
        Some("1:1")
    );
    assert_eq!(
        video.get("display_aspect_ratio").map(String::as_str),
        Some("9:16")
    );
    assert_eq!(video.get("color_range").map(String::as_str), Some("tv"));
    assert_eq!(video.get("color_space").map(String::as_str), Some("bt709"));
    assert_eq!(
        video.get("color_primaries").map(String::as_str),
        Some("bt709")
    );
    assert_eq!(
        video.get("color_transfer").map(String::as_str),
        Some("bt709")
    );
    assert_eq!(video.get("r_frame_rate").map(String::as_str), Some("60/1"));
    assert_eq!(audio.get("codec_name").map(String::as_str), Some("aac"));
    assert_eq!(audio.get("sample_rate").map(String::as_str), Some("48000"));
    assert_eq!(audio.get("channels").map(String::as_str), Some("2"));

    let video_dur = ffprobe_stream_duration(&out_mp4, "v:0")?;
    let audio_dur = ffprobe_stream_duration(&out_mp4, "a:0")?;
    let drift_ms = (video_dur - audio_dur).abs() * 1000.0;
    assert!(
        drift_ms < 0.001,
        "expected 0.000 ms A/V drift, got {drift_ms:.4} ms (v={video_dur:.6}s, a={audio_dur:.6}s)"
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn shorts_9x16_case_a_mp4_has_bt709_tv_sar_1_1_and_9x16_dar()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = unique_temp_dir("shorts_case_a_vui")?;
    let out_mp4 = dir.join("shorts_case_a.mp4");

    let config = build_duel_match_with_arena(
        48_243,
        "executioner_axe",
        "primal_spear",
        ArenaPreset::ChamferedSquare,
    )?;
    let mut opts = ExportOptions::new(AspectRatio::Vertical9x16, out_mp4.clone());
    opts.max_ticks = Some(30);
    opts.post_ko_ticks = 0;

    let summary = export_match_to_mp4(&config, 48_243, &opts)?;
    assert_eq!(summary.width, 1080);
    assert_eq!(summary.height, 1920);

    let video = ffprobe_stream_entries(&out_mp4, "v:0")?;
    assert_eq!(video.get("codec_name").map(String::as_str), Some("h264"));
    assert_eq!(video.get("width").map(String::as_str), Some("1080"));
    assert_eq!(video.get("height").map(String::as_str), Some("1920"));
    assert_eq!(video.get("pix_fmt").map(String::as_str), Some("yuv420p"));
    assert_eq!(
        video.get("sample_aspect_ratio").map(String::as_str),
        Some("1:1")
    );
    assert_eq!(
        video.get("display_aspect_ratio").map(String::as_str),
        Some("9:16")
    );
    assert_eq!(video.get("color_range").map(String::as_str), Some("tv"));
    assert_eq!(video.get("color_space").map(String::as_str), Some("bt709"));
    assert_eq!(
        video.get("color_primaries").map(String::as_str),
        Some("bt709")
    );
    assert_eq!(
        video.get("color_transfer").map(String::as_str),
        Some("bt709")
    );
    assert_eq!(video.get("r_frame_rate").map(String::as_str), Some("60/1"));

    let video_dur = ffprobe_stream_duration(&out_mp4, "v:0")?;
    let audio_dur = ffprobe_stream_duration(&out_mp4, "a:0")?;
    let drift_ms = (video_dur - audio_dur).abs() * 1000.0;
    assert!(
        drift_ms < 50.0,
        "Case A 9:16 A/V drift must stay tightly bounded, got {drift_ms:.2} ms"
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
