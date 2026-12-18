//! End-to-end 16:9 Tournament CLI orchestrator (`sim-cli tournament`).
//!
//! Runs deterministic headless auto-seed hunting via `sim-core`, renders every scene and match
//! segment atomically with one reused `OffscreenRenderer`, supports safe `--resume` guarded by
//! `results.json` `config_hash`, emits `concat_list.txt` & YouTube-safe `chapters.txt`, and joins
//! all segments into `tournament_final.mp4` via zero-reencode FFmpeg `-c copy`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use sim_core::{
    ArenaPreset, GrandFinalFormat, MatchRecord, PhysicsProfile, TournamentBracket,
    TournamentConfig, TournamentRound, build_duel_match_with_arena, run_tournament_with_max_ticks,
    starter_weapon_catalog,
};
use sim_render::{
    AspectRatio, BracketSceneMode, BracketSceneSpec, ChampionSceneSpec, DEFAULT_POST_KO_TICKS,
    ExportOptions, MatchIntroAnnouncer, OffscreenRenderer, RenderConfig, RenderTheme,
    SceneAudioOptions, SpotlightSceneSpec, TOURNAMENT_CHAMPION_BGM_START_SECS,
    TOURNAMENT_INTRO_BGM_START_SECS, TOURNAMENT_MATCH_BGM_START_SECS,
    TOURNAMENT_SPOTLIGHT_BGM_START_SECS, concat_segments_to_mp4, export_bracket_scene_to_mp4,
    export_bracket_scene_to_mp4_with_frames, export_champion_scene_to_mp4,
    export_champion_scene_to_mp4_with_frames, export_match_to_mp4_with_renderer,
    export_spotlight_scene_to_mp4, export_spotlight_scene_to_mp4_with_frames,
    probe_media_av_duration_secs, probe_media_duration_secs,
};

/// Atmospheric BGM start offsets (in seconds) rotated deterministically across
/// `BracketScene::Transition` segments so transitions keep a consistent Colosseum mood without
/// repeating the `0.0 s` opening horn sting 8–9 times per tournament.
pub const TRANSITION_BGM_START_ROTATION_SECS: [f32; 4] = [4.0, 8.0, 12.0, 16.0];

/// Resolves the deterministic BGM start offset (in seconds) for a tournament segment kind,
/// wrapping safely against `bgm_duration_secs` when a shorter BGM file is provided.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn bgm_start_secs_for_segment(kind: SegmentKind, bgm_duration_secs: Option<f64>) -> f32 {
    let raw = match kind {
        SegmentKind::IntroBracket => TOURNAMENT_INTRO_BGM_START_SECS,
        SegmentKind::Spotlight { .. } => TOURNAMENT_SPOTLIGHT_BGM_START_SECS,
        SegmentKind::Match { .. } => TOURNAMENT_MATCH_BGM_START_SECS,
        SegmentKind::Transition { match_index } => {
            let slot = match_index % TRANSITION_BGM_START_ROTATION_SECS.len();
            TRANSITION_BGM_START_ROTATION_SECS
                .get(slot)
                .copied()
                .unwrap_or(4.0)
        }
        SegmentKind::ChampionPodium => TOURNAMENT_CHAMPION_BGM_START_SECS,
    };
    if let Some(dur) = bgm_duration_secs
        && dur.is_finite()
        && dur > 0.0
        && f64::from(raw) >= dur
    {
        return (f64::from(raw) % dur) as f32;
    }
    raw
}

/// Parsed CLI options for `sim-cli tournament`.
#[derive(Debug, Clone)]
pub struct TournamentCliArgs {
    /// Path to `TournamentConfig` JSON file.
    pub config: PathBuf,
    /// Single output directory storing segments, `concat_list.txt`, `chapters.txt`, `results.json`, and `tournament_final.mp4`.
    pub out_dir: PathBuf,
    /// Optional 48 kHz stereo voice-bank directory.
    pub voice_bank: Option<PathBuf>,
    /// Optional background music track path.
    pub bgm: Option<PathBuf>,
    /// BGM gain in dB.
    pub bgm_db: f32,
    /// Procedural SFX gain in dB (match segments).
    pub sfx_db: f32,
    /// Announcer voice-bank gain in dB.
    pub announcer_db: f32,
    /// Whether `-14 LUFS` loudnorm is applied on match segments (scene segments always use consistent explicit gain).
    pub loudnorm: bool,
    /// Skip existing valid (> 0 bytes & ffprobe-verified) segment MP4s after validating `results.json`.
    pub resume: bool,
    /// Optional hard cap on simulation ticks per match (useful for fast smoke tests).
    pub max_ticks: Option<u64>,
    /// Optional physics profile override (`bouncy` or `classic`; defaults to config `bouncy`).
    pub physics: Option<PhysicsProfile>,
    /// Optional arena preset override (`chamfered` or `decagon`; defaults to config `chamfered`).
    pub arena: Option<ArenaPreset>,
    /// Optional fixed frame count override for non-match scenes (useful for fast debug CI tests).
    pub scene_frames: Option<u64>,
}

/// Kind of rendered segment in the deterministic tournament timeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentKind {
    /// `00_intro_bracket.mp4` (`4.0 s`).
    IntroBracket,
    /// Pre-match VS spotlight card for `bracket.matches[match_index]`.
    Spotlight {
        /// Zero-based index into `TournamentBracket::matches`.
        match_index: usize,
    },
    /// Physics duel simulation segment for `bracket.matches[match_index]`.
    Match {
        /// Zero-based index into `TournamentBracket::matches`.
        match_index: usize,
    },
    /// Post-match bracket advancement transition for `bracket.matches[match_index]`.
    Transition {
        /// Zero-based index into `TournamentBracket::matches`.
        match_index: usize,
    },
    /// Closing Champion podium (`5.0 s`).
    ChampionPodium,
}

/// Single ordered MP4 segment planned inside `--out-dir`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedSegment {
    /// Sequential 0-based order index (`00`, `01`, ...).
    pub index: usize,
    /// Filename relative to `--out-dir` (e.g., `"00_intro_bracket.mp4"`).
    pub filename: String,
    /// Segment type & match reference.
    pub kind: SegmentKind,
}

/// Produces the exact deterministic sequence of MP4 segments for `bracket`.
#[must_use]
pub fn plan_tournament_segments(bracket: &TournamentBracket) -> Vec<PlannedSegment> {
    let mut plan = Vec::with_capacity(2 + bracket.matches.len().saturating_mul(3));
    let mut idx = 0_usize;

    plan.push(PlannedSegment {
        index: idx,
        filename: format!("{idx:02}_intro_bracket.mp4"),
        kind: SegmentKind::IntroBracket,
    });
    idx += 1;

    for (match_index, record) in bracket.matches.iter().enumerate() {
        let slug = match_label_slug(&record.match_label);
        plan.push(PlannedSegment {
            index: idx,
            filename: format!("{idx:02}_{slug}_spotlight.mp4"),
            kind: SegmentKind::Spotlight { match_index },
        });
        idx += 1;
        plan.push(PlannedSegment {
            index: idx,
            filename: format!("{idx:02}_{slug}_match.mp4"),
            kind: SegmentKind::Match { match_index },
        });
        idx += 1;
        plan.push(PlannedSegment {
            index: idx,
            filename: format!("{idx:02}_{slug}_transition.mp4"),
            kind: SegmentKind::Transition { match_index },
        });
        idx += 1;
    }

    plan.push(PlannedSegment {
        index: idx,
        filename: format!("{idx:02}_champion_podium.mp4"),
        kind: SegmentKind::ChampionPodium,
    });

    plan
}

fn match_label_slug(label: &str) -> String {
    label.trim().to_ascii_lowercase().replace(['-', ' '], "_")
}

/// Formats relative segment filenames into an FFmpeg concat demuxer manifest (LF endings, single-quote safe).
#[must_use]
pub fn format_concat_list(filenames: &[String]) -> String {
    let mut out = String::new();
    for name in filenames {
        let escaped = name.replace('\'', "'\\''");
        let _ = writeln!(&mut out, "file '{escaped}'");
    }
    out
}

/// Formats a non-negative timestamp in seconds using `YouTube` chapter notation (`M:SS` or `H:MM:SS`).
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn format_youtube_timestamp(total_secs: f64) -> String {
    let whole = if total_secs.is_finite() && total_secs > 0.0 {
        total_secs.floor() as u64
    } else {
        0
    };
    let hours = whole / 3_600;
    let minutes = (whole % 3_600) / 60;
    let seconds = whole % 60;
    if hours > 0 {
        format!("{hours}:{minutes:02}:{seconds:02}")
    } else {
        format!("{minutes}:{seconds:02}")
    }
}

/// Formats `YouTube`-safe, spoiler-free `chapters.txt` from actual probed segment durations.
///
/// Follows `YouTube` chapter rules:
/// - Starts at `0:00` (`Intro & Quarterfinal 1` merged so no opening chapter is `< 10 s`).
/// - Quarterfinal chapters show seeded matchups (already visible in Intro Bracket).
/// - Semifinal & Grand Final chapters omit winner names to avoid timeline spoilers.
/// - The closing `5.0 s` Champion Podium merges into the final Grand Final chapter so no trailing
///   chapter violates the 10-second `YouTube` minimum.
#[must_use]
pub fn format_chapters_txt(
    bracket: &TournamentBracket,
    segments: &[(PlannedSegment, f64)],
) -> String {
    const MIN_YOUTUBE_CHAPTER_SECS: u64 = 10;

    let display_names: BTreeMap<String, String> = starter_weapon_catalog()
        .into_iter()
        .map(|w| (w.id, w.display_name))
        .collect();
    let name_of = |id: &str| display_names.get(id).map_or(id, String::as_str).to_owned();

    let last_match_index = bracket.matches.len().saturating_sub(1);
    let mut out = String::new();
    let mut elapsed = 0.0_f64;
    let mut last_chapter_secs = 0_u64;

    for (seg, dur) in segments {
        match seg.kind {
            SegmentKind::IntroBracket => {
                let title = bracket.matches.first().map_or_else(
                    || String::from("Intro & Quarterfinal 1"),
                    |qf1| {
                        format!(
                            "Intro & Quarterfinal 1: {} vs {}",
                            name_of(&qf1.left_id),
                            name_of(&qf1.right_id)
                        )
                    },
                );
                let _ = writeln!(&mut out, "0:00 {title}");
            }
            SegmentKind::Spotlight { match_index } if match_index > 0 => {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let current_secs = if elapsed.is_finite() && elapsed > 0.0 {
                    elapsed.floor() as u64
                } else {
                    0
                };
                if current_secs >= last_chapter_secs.saturating_add(MIN_YOUTUBE_CHAPTER_SECS)
                    && let Some(record) = bracket.matches.get(match_index)
                {
                    last_chapter_secs = current_secs;
                    let ts = format_youtube_timestamp(elapsed);
                    let is_last = match_index == last_match_index;
                    let label = match record.round {
                        TournamentRound::Quarterfinal => {
                            let num = record.match_label.strip_prefix("QF").unwrap_or("2");
                            format!(
                                "Quarterfinal {num}: {} vs {}",
                                name_of(&record.left_id),
                                name_of(&record.right_id)
                            )
                        }
                        TournamentRound::Semifinal => {
                            let num = record.match_label.strip_prefix("SF").unwrap_or("1");
                            format!("Semifinal {num}")
                        }
                        TournamentRound::GrandFinal => {
                            let base = match bracket.grand_final_format {
                                GrandFinalFormat::Bo3 => {
                                    let num =
                                        record.match_label.strip_prefix("GF-G").unwrap_or("1");
                                    format!("Grand Final - Game {num}")
                                }
                                GrandFinalFormat::Bo1 => String::from("Grand Final"),
                            };
                            if is_last {
                                format!("{base} & Champion Podium")
                            } else {
                                base
                            }
                        }
                    };
                    let _ = writeln!(&mut out, "{ts} {label}");
                }
            }
            _ => {}
        }
        if dur.is_finite() && *dur > 0.0 {
            elapsed += *dur;
        }
    }

    out
}

/// Validates that an existing `results.json` matches the newly computed deterministic `bracket`
/// before permitting `--resume` to skip existing segment MP4 files.
///
/// # Errors
/// Returns an error if `results.json` cannot be parsed or its `config_hash` / match schedule
/// disagrees with `bracket`.
pub fn verify_resume_compatibility(
    existing_results_path: &Path,
    bracket: &TournamentBracket,
) -> Result<()> {
    if !existing_results_path.is_file() {
        return Ok(());
    }
    let raw = fs::read_to_string(existing_results_path).with_context(|| {
        format!(
            "failed to read existing `{}` for --resume verification",
            existing_results_path.display()
        )
    })?;
    let existing: TournamentBracket = serde_json::from_str(&raw).with_context(|| {
        format!(
            "existing `{}` is corrupt JSON; remove stale outputs or use a fresh --out-dir",
            existing_results_path.display()
        )
    })?;
    if existing.config_hash != bracket.config_hash {
        bail!(
            "existing `{}` does not match the current tournament config (config_hash mismatch); use a new --out-dir or re-run without --resume",
            existing_results_path.display()
        );
    }
    let existing_keys: Vec<(&str, &str, &str, u64, &str)> = existing
        .matches
        .iter()
        .map(|m| {
            (
                m.match_label.as_str(),
                m.left_id.as_str(),
                m.right_id.as_str(),
                m.seed,
                m.winner_id.as_str(),
            )
        })
        .collect();
    let current_keys: Vec<(&str, &str, &str, u64, &str)> = bracket
        .matches
        .iter()
        .map(|m| {
            (
                m.match_label.as_str(),
                m.left_id.as_str(),
                m.right_id.as_str(),
                m.seed,
                m.winner_id.as_str(),
            )
        })
        .collect();
    if existing_keys != current_keys {
        bail!(
            "existing `{}` has different match outcomes/seeds than the current bracket; re-run without --resume",
            existing_results_path.display()
        );
    }
    Ok(())
}

fn validate_cli_args(args: &TournamentCliArgs) -> Result<()> {
    if args.scene_frames == Some(0) {
        bail!("--scene-frames must be at least 1");
    }
    if args.max_ticks == Some(0) {
        bail!("--max-ticks must be at least 1");
    }
    for (flag, val) in [
        ("--bgm-db", args.bgm_db),
        ("--sfx-db", args.sfx_db),
        ("--announcer-db", args.announcer_db),
    ] {
        if !val.is_finite() {
            bail!("{flag} must be finite, got {val}");
        }
    }
    if let Some(bgm) = &args.bgm
        && !bgm.is_file()
    {
        bail!(
            "--bgm file `{}` does not exist or is not a file",
            bgm.display()
        );
    }
    if let Some(vb) = &args.voice_bank
        && !vb.is_dir()
    {
        bail!(
            "--voice-bank directory `{}` does not exist or is not a directory",
            vb.display()
        );
    }
    Ok(())
}

/// Runs the full `sim-cli tournament` pipeline end-to-end.
///
/// # Errors
/// Returns an error if config loading/validation, headless bracket hunting, GPU rendering,
/// FFmpeg encoding/concatenation, or `--resume` compatibility checks fail.
#[allow(clippy::too_many_lines)]
pub fn run_tournament_cli(args: &TournamentCliArgs) -> Result<()> {
    let started = Instant::now();
    validate_cli_args(args)?;
    let raw = fs::read_to_string(&args.config).with_context(|| {
        format!(
            "failed to read tournament config `{}`",
            args.config.display()
        )
    })?;
    let mut config: TournamentConfig = serde_json::from_str(&raw).with_context(|| {
        format!(
            "failed to parse TournamentConfig JSON in `{}`",
            args.config.display()
        )
    })?;
    if let Some(physics) = args.physics {
        config.physics = physics;
    }
    if let Some(arena) = args.arena {
        config.arena = arena;
    }
    config
        .validate()
        .with_context(|| format!("invalid tournament config `{}`", args.config.display()))?;

    fs::create_dir_all(&args.out_dir).with_context(|| {
        format!(
            "failed to create tournament output directory `{}`",
            args.out_dir.display()
        )
    })?;

    // Phase 1: Deterministic headless bracket & auto-seed hunting.
    let hunt_started = Instant::now();
    let bracket = run_tournament_with_max_ticks(&config, args.max_ticks)
        .context("failed to run deterministic tournament bracket simulation")?;
    println!(
        "TOURNAMENT title=`{}` format={} ultimates={} physics={} arena={} matches={} champion={} hunt_elapsed={:.2}s",
        bracket.title,
        bracket.grand_final_format,
        if bracket.ultimates { "on" } else { "off" },
        bracket.physics,
        bracket.arena,
        bracket.matches.len(),
        bracket.champion_id,
        hunt_started.elapsed().as_secs_f64()
    );

    let results_path = args.out_dir.join("results.json");
    let plan = plan_tournament_segments(&bracket);
    if args.resume {
        if results_path.is_file() {
            verify_resume_compatibility(&results_path, &bracket)?;
        } else if plan.iter().any(|s| args.out_dir.join(&s.filename).exists()) {
            bail!(
                "cannot --resume in `{}`: existing segment MP4s found without `results.json`; use a fresh --out-dir or re-run without --resume",
                args.out_dir.display()
            );
        }
    }

    // Write `results.json` atomically before segment rendering so interrupted runs can resume safely.
    let results_json = serde_json::to_string_pretty(&bracket)
        .context("failed to serialize TournamentBracket to JSON")?;
    write_file_atomic(&results_path, results_json.as_bytes())?;

    // Phase 2: Render all ordered 16:9 segments reusing a single WGPU OffscreenRenderer.
    let bgm_duration_secs = args
        .bgm
        .as_deref()
        .and_then(|bgm| probe_media_duration_secs(bgm).ok());
    let mut renderer = OffscreenRenderer::try_new(RenderConfig::new(AspectRatio::Widescreen16x9))
        .context("failed to initialize 16:9 offscreen WGPU renderer")?;

    let mut probed_segments: Vec<(PlannedSegment, f64)> = Vec::with_capacity(plan.len());
    let mut rendered_count = 0_usize;
    let mut skipped_count = 0_usize;

    for seg in plan {
        let final_path = args.out_dir.join(&seg.filename);
        if args.resume
            && let Some(dur) = probe_resumable_mp4(&final_path)?
        {
            println!("SKIP (resume) {} ({dur:.2}s)", seg.filename);
            skipped_count += 1;
            probed_segments.push((seg, dur));
            continue;
        }

        let tmp_path = args.out_dir.join(format!(".tmp_{}", seg.filename));
        let _ = fs::remove_file(&tmp_path);

        let render_result = render_single_segment(
            &mut renderer,
            &bracket,
            seg.kind,
            bgm_duration_secs,
            args,
            &tmp_path,
        );
        if let Err(err) = render_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(err)
                .with_context(|| format!("failed rendering segment `{}`", seg.filename));
        }

        replace_file_atomic(&tmp_path, &final_path)?;
        let dur = probe_media_duration_secs(&final_path).with_context(|| {
            format!("failed probing rendered segment `{}`", final_path.display())
        })?;
        println!("RENDERED {} ({dur:.2}s)", seg.filename);
        rendered_count += 1;
        probed_segments.push((seg, dur));
    }

    // Phase 3: Write `concat_list.txt`, concatenate via `-c copy`, and write `chapters.txt`.
    let filenames: Vec<String> = probed_segments
        .iter()
        .map(|(seg, _)| seg.filename.clone())
        .collect();
    let concat_list_path = args.out_dir.join("concat_list.txt");
    write_file_atomic(&concat_list_path, format_concat_list(&filenames).as_bytes())?;

    let final_tmp = args.out_dir.join(".tmp_tournament_final.mp4");
    let final_mp4 = args.out_dir.join("tournament_final.mp4");
    let _ = fs::remove_file(&final_tmp);
    if let Err(err) = concat_segments_to_mp4(&concat_list_path, &final_tmp) {
        let _ = fs::remove_file(&final_tmp);
        return Err(err).context("failed to concatenate tournament segments into final MP4");
    }
    replace_file_atomic(&final_tmp, &final_mp4)?;

    let chapters_path = args.out_dir.join("chapters.txt");
    let chapters_txt = format_chapters_txt(&bracket, &probed_segments);
    write_file_atomic(&chapters_path, chapters_txt.as_bytes())?;

    let total_dur = probe_media_duration_secs(&final_mp4)
        .context("failed probing final concatenated tournament MP4")?;
    println!(
        "TOURNAMENT_COMPLETE out={} duration={:.2}s segments={} rendered={} skipped={} champion={} elapsed={:.2}s",
        final_mp4.display(),
        total_dur,
        probed_segments.len(),
        rendered_count,
        skipped_count,
        bracket.champion_id,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn render_single_segment(
    renderer: &mut OffscreenRenderer,
    bracket: &TournamentBracket,
    kind: SegmentKind,
    bgm_duration_secs: Option<f64>,
    args: &TournamentCliArgs,
    tmp_path: &Path,
) -> Result<()> {
    let bgm_start_secs = bgm_start_secs_for_segment(kind, bgm_duration_secs);
    let make_scene_audio = || SceneAudioOptions {
        bgm_path: args.bgm.clone(),
        bgm_start_secs,
        bgm_db: args.bgm_db,
        announcer_db: args.announcer_db,
    };

    match kind {
        SegmentKind::IntroBracket => {
            let spec = BracketSceneSpec {
                bracket,
                mode: BracketSceneMode::Intro,
            };
            let audio = make_scene_audio();
            if let Some(frames) = args.scene_frames {
                export_bracket_scene_to_mp4_with_frames(renderer, &spec, frames, &audio, tmp_path)?;
            } else {
                export_bracket_scene_to_mp4(renderer, &spec, &audio, tmp_path)?;
            }
        }
        SegmentKind::Spotlight { match_index } => {
            let record = bracket
                .matches
                .get(match_index)
                .with_context(|| format!("missing match record index {match_index}"))?;
            let prior_series_score = prior_gf_score_before(bracket, match_index);
            let spec = SpotlightSceneSpec {
                title: &bracket.title,
                record,
                ultimates: bracket.ultimates,
                grand_final_format: bracket.grand_final_format,
                prior_series_score,
            };
            let audio = make_scene_audio();
            if let Some(frames) = args.scene_frames {
                export_spotlight_scene_to_mp4_with_frames(
                    renderer,
                    &spec,
                    frames,
                    args.voice_bank.as_deref(),
                    &audio,
                    tmp_path,
                )?;
            } else {
                export_spotlight_scene_to_mp4(
                    renderer,
                    &spec,
                    args.voice_bank.as_deref(),
                    &audio,
                    tmp_path,
                )?;
            }
        }
        SegmentKind::Match { match_index } => {
            let record = bracket
                .matches
                .get(match_index)
                .with_context(|| format!("missing match record index {match_index}"))?;
            let mut match_cfg = build_duel_match_with_arena(
                record.seed,
                &record.left_id,
                &record.right_id,
                bracket.arena,
            )
            .with_context(|| {
                format!(
                    "failed building duel `{}` vs `{}`",
                    record.left_id, record.right_id
                )
            })?;
            match_cfg.rules.ultimates_enabled = bracket.ultimates;
            match_cfg.physics = bracket.physics;
            let prior_score = prior_gf_score_before(bracket, match_index);
            let banner = build_match_banner_text(bracket, record, prior_score);

            let opts = ExportOptions {
                theme: RenderTheme::Colosseum,
                max_ticks: args.max_ticks,
                post_ko_ticks: DEFAULT_POST_KO_TICKS,
                enable_audio: true,
                voice_bank_dir: args.voice_bank.clone(),
                bgm_path: args.bgm.clone(),
                bgm_volume: None,
                bgm_start_secs,
                bgm_db: args.bgm_db,
                sfx_db: args.sfx_db,
                announcer_db: args.announcer_db,
                loudnorm: args.loudnorm,
                intro_announcer: MatchIntroAnnouncer::FightOnly,
                match_banner: Some(banner),
                ..ExportOptions::new(AspectRatio::Widescreen16x9, tmp_path.to_path_buf())
            };
            export_match_to_mp4_with_renderer(renderer, &match_cfg, record.seed, &opts)?;
        }
        SegmentKind::Transition { match_index } => {
            let spec = BracketSceneSpec {
                bracket,
                mode: BracketSceneMode::Transition {
                    completed_match_index: match_index,
                },
            };
            let audio = make_scene_audio();
            if let Some(frames) = args.scene_frames {
                export_bracket_scene_to_mp4_with_frames(renderer, &spec, frames, &audio, tmp_path)?;
            } else {
                export_bracket_scene_to_mp4(renderer, &spec, &audio, tmp_path)?;
            }
        }
        SegmentKind::ChampionPodium => {
            let spec = ChampionSceneSpec { bracket };
            let audio = make_scene_audio();
            if let Some(frames) = args.scene_frames {
                export_champion_scene_to_mp4_with_frames(
                    renderer,
                    &spec,
                    frames,
                    args.voice_bank.as_deref(),
                    &audio,
                    tmp_path,
                )?;
            } else {
                export_champion_scene_to_mp4(
                    renderer,
                    &spec,
                    args.voice_bank.as_deref(),
                    &audio,
                    tmp_path,
                )?;
            }
        }
    }
    Ok(())
}

fn prior_gf_score_before(bracket: &TournamentBracket, match_index: usize) -> Option<(u8, u8)> {
    let record = bracket.matches.get(match_index)?;
    if record.round != TournamentRound::GrandFinal
        || bracket.grand_final_format != GrandFinalFormat::Bo3
    {
        return None;
    }
    if match_index > 0
        && let Some(prev) = bracket.matches.get(match_index - 1)
        && prev.round == TournamentRound::GrandFinal
    {
        return prev.series_score;
    }
    Some((0, 0))
}

fn build_match_banner_text(
    bracket: &TournamentBracket,
    record: &MatchRecord,
    prior_score: Option<(u8, u8)>,
) -> String {
    let round_part = match record.round {
        TournamentRound::Quarterfinal => {
            let num = record.match_label.strip_prefix("QF").unwrap_or("1");
            format!("QUARTERFINAL {num}")
        }
        TournamentRound::Semifinal => {
            let num = record.match_label.strip_prefix("SF").unwrap_or("1");
            format!("SEMIFINAL {num}")
        }
        TournamentRound::GrandFinal => match (bracket.grand_final_format, prior_score) {
            (GrandFinalFormat::Bo3, Some((lw, rw))) => {
                let num = record.match_label.strip_prefix("GF-G").unwrap_or("1");
                format!("GRAND FINAL - GAME {num}  ({lw}-{rw})")
            }
            (GrandFinalFormat::Bo3, None) => {
                let num = record.match_label.strip_prefix("GF-G").unwrap_or("1");
                format!("GRAND FINAL - GAME {num}")
            }
            (GrandFinalFormat::Bo1, _) => String::from("GRAND FINAL"),
        },
    };
    format!("{}  |  {round_part}", bracket.title.to_ascii_uppercase())
}

fn probe_resumable_mp4(path: &Path) -> Result<Option<f64>> {
    let Ok(meta) = fs::metadata(path) else {
        return Ok(None);
    };
    if !meta.is_file() || meta.len() == 0 {
        return Ok(None);
    }
    match probe_media_av_duration_secs(path) {
        Ok(dur) => Ok(Some(dur)),
        Err(sim_render::RenderError::FfmpegNotFound) => {
            Err(sim_render::RenderError::FfmpegNotFound.into())
        }
        Err(_) => Ok(None),
    }
}

fn write_file_atomic(dest: &Path, bytes: &[u8]) -> Result<()> {
    let file_name = dest
        .file_name()
        .map_or_else(|| "tmp".to_owned(), |n| n.to_string_lossy().into_owned());
    let tmp = dest.with_file_name(format!(".tmp_{file_name}"));
    fs::write(&tmp, bytes)
        .with_context(|| format!("failed writing temporary file `{}`", tmp.display()))?;
    replace_file_atomic(&tmp, dest)
}

fn replace_file_atomic(tmp: &Path, dest: &Path) -> Result<()> {
    if !dest.exists() {
        return fs::rename(tmp, dest).with_context(|| {
            format!(
                "failed moving `{}` into `{}`",
                tmp.display(),
                dest.display()
            )
        });
    }
    let file_name = dest
        .file_name()
        .map_or_else(|| "bak".to_owned(), |n| n.to_string_lossy().into_owned());
    let backup = dest.with_file_name(format!(".bak_{file_name}"));
    let _ = fs::remove_file(&backup);
    fs::rename(dest, &backup).with_context(|| {
        format!(
            "failed staging backup `{}` before replacing `{}`",
            backup.display(),
            dest.display()
        )
    })?;
    if let Err(err) = fs::rename(tmp, dest) {
        // Restore previous valid file if the swap fails so we never leave the destination missing.
        let _ = fs::rename(&backup, dest);
        return Err(err).with_context(|| {
            format!(
                "failed moving `{}` into `{}` (previous file restored)",
                tmp.display(),
                dest.display()
            )
        });
    }
    let _ = fs::remove_file(&backup);
    Ok(())
}

#[cfg(test)]
mod tests {
    use sim_core::TournamentStats;

    use super::*;

    #[allow(clippy::too_many_lines)]
    fn dummy_bracket(gf_format: GrandFinalFormat, gf_games: u8) -> TournamentBracket {
        let mk = |round, label: &str, l: &str, r: &str, w: &str, score| MatchRecord {
            round,
            match_label: label.to_owned(),
            left_id: l.to_owned(),
            right_id: r.to_owned(),
            winner_id: w.to_owned(),
            seed: 1,
            duration_secs: 38.0,
            parries: 10,
            hits: 20,
            ultimates: 2,
            winner_hp_pct: 25.0,
            series_score: score,
            clutch_score: 80.0,
            attempts_evaluated: 48,
            final_state_hash: "0".repeat(64),
        };
        let mut matches = vec![
            mk(
                TournamentRound::Quarterfinal,
                "QF1",
                "demon_katana",
                "dragon_slayer",
                "demon_katana",
                None,
            ),
            mk(
                TournamentRound::Quarterfinal,
                "QF2",
                "executioner_axe",
                "primal_spear",
                "primal_spear",
                None,
            ),
            mk(
                TournamentRound::Quarterfinal,
                "QF3",
                "aegis_shield",
                "colosseum_gladius",
                "colosseum_gladius",
                None,
            ),
            mk(
                TournamentRound::Quarterfinal,
                "QF4",
                "titan_bow",
                "arcane_wand",
                "arcane_wand",
                None,
            ),
            mk(
                TournamentRound::Semifinal,
                "SF1",
                "demon_katana",
                "primal_spear",
                "demon_katana",
                None,
            ),
            mk(
                TournamentRound::Semifinal,
                "SF2",
                "colosseum_gladius",
                "arcane_wand",
                "colosseum_gladius",
                None,
            ),
        ];
        match gf_format {
            GrandFinalFormat::Bo1 => {
                matches.push(mk(
                    TournamentRound::GrandFinal,
                    "GF",
                    "demon_katana",
                    "colosseum_gladius",
                    "demon_katana",
                    None,
                ));
            }
            GrandFinalFormat::Bo3 => {
                matches.push(mk(
                    TournamentRound::GrandFinal,
                    "GF-G1",
                    "demon_katana",
                    "colosseum_gladius",
                    "demon_katana",
                    Some((1, 0)),
                ));
                if gf_games == 2 {
                    matches.push(mk(
                        TournamentRound::GrandFinal,
                        "GF-G2",
                        "demon_katana",
                        "colosseum_gladius",
                        "demon_katana",
                        Some((2, 0)),
                    ));
                } else {
                    matches.push(mk(
                        TournamentRound::GrandFinal,
                        "GF-G2",
                        "demon_katana",
                        "colosseum_gladius",
                        "colosseum_gladius",
                        Some((1, 1)),
                    ));
                    matches.push(mk(
                        TournamentRound::GrandFinal,
                        "GF-G3",
                        "demon_katana",
                        "colosseum_gladius",
                        "demon_katana",
                        Some((2, 1)),
                    ));
                }
            }
        }
        TournamentBracket {
            title: "Season 1 Championship".to_owned(),
            tournament_seed: 202_601,
            ultimates: true,
            grand_final_format: gf_format,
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
            grand_final_score: match gf_format {
                GrandFinalFormat::Bo3 => Some(if gf_games == 2 { (2, 0) } else { (2, 1) }),
                GrandFinalFormat::Bo1 => None,
            },
            stats: TournamentStats {
                total_matches: 9,
                total_parries: 90,
                total_hits: 180,
                total_ultimates: 18,
                fastest_ko_secs: 38.0,
                fastest_ko_match_label: "QF1".to_owned(),
                fastest_ko_winner_id: "demon_katana".to_owned(),
            },
        }
    }

    #[test]
    fn segment_planning_counts_and_names_match_bo1_and_bo3_variants() {
        let bo1 = plan_tournament_segments(&dummy_bracket(GrandFinalFormat::Bo1, 1));
        assert_eq!(bo1.len(), 23);
        assert_eq!(
            bo1.first().map(|s| s.filename.as_str()),
            Some("00_intro_bracket.mp4")
        );
        assert_eq!(
            bo1.last().map(|s| s.filename.as_str()),
            Some("22_champion_podium.mp4")
        );

        let bo3_sweep = plan_tournament_segments(&dummy_bracket(GrandFinalFormat::Bo3, 2));
        assert_eq!(bo3_sweep.len(), 26);
        assert_eq!(
            bo3_sweep.last().map(|s| s.filename.as_str()),
            Some("25_champion_podium.mp4")
        );

        let bo3_full = plan_tournament_segments(&dummy_bracket(GrandFinalFormat::Bo3, 3));
        assert_eq!(bo3_full.len(), 29);
        assert_eq!(
            bo3_full.get(19).map(|s| s.filename.as_str()),
            Some("19_gf_g1_spotlight.mp4")
        );
        assert_eq!(
            bo3_full.last().map(|s| s.filename.as_str()),
            Some("28_champion_podium.mp4")
        );
    }

    #[test]
    fn timestamp_concat_and_youtube_chapters_format_correctly() {
        assert_eq!(format_youtube_timestamp(0.0), "0:00");
        assert_eq!(format_youtube_timestamp(48.9), "0:48");
        assert_eq!(format_youtube_timestamp(3_665.2), "1:01:05");

        let manifest = format_concat_list(&[
            "00_intro_bracket.mp4".to_owned(),
            "01_qf1_spotlight.mp4".to_owned(),
        ]);
        assert_eq!(
            manifest,
            "file '00_intro_bracket.mp4'\nfile '01_qf1_spotlight.mp4'\n"
        );

        let bracket = dummy_bracket(GrandFinalFormat::Bo3, 3);
        let plan = plan_tournament_segments(&bracket);
        let timed: Vec<(PlannedSegment, f64)> = plan
            .into_iter()
            .map(|seg| {
                let d = match seg.kind {
                    SegmentKind::IntroBracket => 4.0,
                    SegmentKind::Spotlight { .. } | SegmentKind::ChampionPodium => 5.0,
                    SegmentKind::Match { .. } => 40.0,
                    SegmentKind::Transition { .. } => 3.8,
                };
                (seg, d)
            })
            .collect();

        let chapters = format_chapters_txt(&bracket, &timed);
        let lines: Vec<&str> = chapters.lines().collect();
        assert_eq!(lines.len(), 9);
        assert_eq!(
            lines.first().copied(),
            Some("0:00 Intro & Quarterfinal 1: Demon Katana vs Dragon Slayer")
        );
        assert_eq!(
            lines.get(1).copied(),
            Some("0:52 Quarterfinal 2: Executioner Axe vs Primal Spear")
        );
        assert_eq!(lines.get(4).copied(), Some("3:19 Semifinal 1"));
        assert_eq!(lines.get(6).copied(), Some("4:56 Grand Final - Game 1"));
        assert_eq!(
            lines.last().copied(),
            Some("6:34 Grand Final - Game 3 & Champion Podium")
        );

        // Short sub-10s segments must never emit a YouTube chapter separated by < 10 seconds.
        let short_timed: Vec<(PlannedSegment, f64)> = plan_tournament_segments(&bracket)
            .into_iter()
            .map(|seg| (seg, 1.0))
            .collect();
        let short_chapters = format_chapters_txt(&bracket, &short_timed);
        let short_lines: Vec<&str> = short_chapters.lines().collect();
        assert!(
            short_lines.len() >= 2 && short_lines.len() < 9,
            "sub-10s segments should coalesce chapters to respect YouTube 10s rule: {short_chapters}"
        );
    }

    #[test]
    fn bgm_start_offset_varies_deterministically_for_transitions_and_wraps_short_bgm() {
        let colosseum_dur = Some(178.89_f64);
        assert!(
            (bgm_start_secs_for_segment(SegmentKind::IntroBracket, colosseum_dur) - 0.0).abs()
                < f32::EPSILON
        );
        assert!(
            (bgm_start_secs_for_segment(SegmentKind::Spotlight { match_index: 0 }, colosseum_dur)
                - 22.0)
                .abs()
                < f32::EPSILON
        );
        assert!(
            (bgm_start_secs_for_segment(SegmentKind::Match { match_index: 0 }, colosseum_dur)
                - 27.5)
                .abs()
                < f32::EPSILON
        );
        assert!(
            (bgm_start_secs_for_segment(SegmentKind::ChampionPodium, colosseum_dur) - 0.0).abs()
                < f32::EPSILON
        );

        let expected_transitions = [4.0_f32, 8.0, 12.0, 16.0, 4.0, 8.0, 12.0, 16.0, 4.0];
        for (match_index, &want) in expected_transitions.iter().enumerate() {
            let got =
                bgm_start_secs_for_segment(SegmentKind::Transition { match_index }, colosseum_dur);
            assert!(
                (got - want).abs() < f32::EPSILON,
                "transition match_index={match_index}: expected {want}, got {got}"
            );
            assert!(
                got > 0.0,
                "transition segment must never repeat the 0.0s opening horn"
            );
        }

        // Short BGM track (10.0s) wraps offsets >= 10.0s safely below track duration.
        let wrapped_match =
            bgm_start_secs_for_segment(SegmentKind::Match { match_index: 0 }, Some(10.0));
        assert!((wrapped_match - 7.5).abs() < 1e-4, "got {wrapped_match}");
        let wrapped_transition =
            bgm_start_secs_for_segment(SegmentKind::Transition { match_index: 2 }, Some(10.0));
        assert!(
            (wrapped_transition - 2.0).abs() < 1e-4,
            "got {wrapped_transition}"
        );
    }
}
