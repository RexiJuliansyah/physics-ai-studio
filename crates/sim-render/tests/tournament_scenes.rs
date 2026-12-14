//! Tests for Milestone 5.5 16:9 tournament scenes, sequence announcer, and concat-safe FFmpeg pipe.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use sim_core::build_duel_match;
use sim_render::{
    AUDIO_SAMPLE_RATE, AnnouncerSpec, AnnouncerTrack, AspectRatio, ExportOptions,
    MatchIntroAnnouncer, OffscreenRenderer, RenderConfig, SAMPLES_PER_TICK, SceneAudioOptions,
    concat_segments_to_mp4, export_custom_scene_to_mp4, export_match_to_mp4_with_renderer,
    palette::{ON_PRIMARY, PRIMARY, SURFACE_ELEVATED},
    probe_media_duration_secs,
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
            "stream=codec_type,codec_name,pix_fmt,width,height,r_frame_rate,sample_rate,channels",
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
