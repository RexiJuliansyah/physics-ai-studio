//! End-to-end Pattern A Champion Boss Raid CLI orchestrator (`sim-cli raid`).
//!
//! Runs deterministic headless wave resolution via `sim-core::run_boss_raid_with_progress`,
//! renders 16:9 Long-Form gauntlet segments (`RaidIntro` -> per-wave `RaidSpotlight` + `Wave` +
//! `RaidTransition` -> `RaidFinale`) with one reused `OffscreenRenderer`, optionally exports
//! standalone 9:16 Shorts per played wave (`--export-shorts`, `FightImmediate`), enforces atomic
//! writes & `--resume` consistency guarded by `results.json`, emits spoiler-free `chapters.txt`
//! and `manifest.json`, and joins 16:9 segments via zero-reencode `ffmpeg -c copy`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::render_cache::RenderCache;
use anyhow::{Context, Result, bail};
use serde_json::json;
use sim_core::{
    ArenaPreset, BossRaidConfig, BossRaidRun, PhysicsProfile, RaidCarryOverMode, RaidProgressEvent,
    RaidWaveRecord, UltimateMode, build_raid_wave_match, compute_boss_wave_max_hp,
    run_boss_raid_with_progress,
};
use sim_render::{
    AspectRatio, DEFAULT_POST_KO_TICKS, ExportOptions, MatchIntroAnnouncer, OffscreenRenderer,
    RaidFinaleSceneSpec, RaidIntroSceneSpec, RaidSpotlightSceneSpec, RaidTransitionSceneSpec,
    RenderConfig, RenderTheme, SceneAudioOptions, TOURNAMENT_CHAMPION_BGM_START_SECS,
    TOURNAMENT_INTRO_BGM_START_SECS, TOURNAMENT_MATCH_BGM_START_SECS,
    TOURNAMENT_SPOTLIGHT_BGM_START_SECS, concat_segments_to_mp4, export_match_to_mp4_with_renderer,
    export_raid_finale_scene_to_mp4, export_raid_finale_scene_to_mp4_with_frames,
    export_raid_intro_scene_to_mp4, export_raid_intro_scene_to_mp4_with_frames,
    export_raid_spotlight_scene_to_mp4, export_raid_spotlight_scene_to_mp4_with_frames,
    export_raid_transition_scene_to_mp4, export_raid_transition_scene_to_mp4_with_frames,
    probe_media_duration_secs,
};

use crate::tournament::{
    DEFAULT_VOICE_POST_KO_SECS, TRANSITION_BGM_START_ROTATION_SECS, format_concat_list,
    format_youtube_timestamp, json_f64, replace_file_atomic, write_file_atomic,
};

/// Parsed CLI options for `sim-cli raid`.
#[derive(Debug, Clone)]
pub struct RaidCliArgs {
    /// Path to `BossRaidConfig` JSON file.
    pub config: PathBuf,
    /// Output directory storing 16:9 segments, `shorts/`, `concat_list.txt`, `chapters.txt`,
    /// `results.json`, `manifest.json`, and `raid_final.mp4`.
    pub out_dir: PathBuf,
    /// Optional 48 kHz stereo voice-bank directory.
    pub voice_bank: Option<PathBuf>,
    /// Optional background music track path.
    pub bgm: Option<PathBuf>,
    /// BGM gain in dB.
    pub bgm_db: f32,
    /// Procedural SFX gain in dB (wave match segments).
    pub sfx_db: f32,
    /// Announcer voice-bank gain in dB.
    pub announcer_db: f32,
    /// Whether `-14 LUFS` loudnorm is applied on wave match segments.
    pub loudnorm: bool,
    /// Skip existing valid (> 0 bytes & ffprobe-verified) MP4 segments after validating `results.json`.
    pub resume: bool,
    /// Optional hard cap on simulation ticks per wave (useful for fast smoke tests).
    pub max_ticks: Option<u64>,
    /// Optional ultimate mode override (`classic` or `signature`).
    pub ultimate_mode: Option<UltimateMode>,
    /// Optional physics profile override (`bouncy` or `classic`).
    pub physics: Option<PhysicsProfile>,
    /// Optional arena preset override (`chamfered` or `decagon`).
    pub arena: Option<ArenaPreset>,
    /// Optional fixed frame count override for non-match scenes (fast debug test harness).
    pub scene_frames: Option<u64>,
    /// Also export standalone 9:16 Shorts per played wave into `<out-dir>/shorts/`.
    pub export_shorts: bool,
    /// Optional explicit 16:9 wave post-KO tail in seconds (defaults to `2.2` when `--voice-bank` is set).
    pub post_ko_secs: Option<f32>,
    /// 9:16 Shorts post-KO tail in seconds (default `2.0`).
    pub shorts_post_ko_secs: f32,
    /// Retained lead before first combat contact in 9:16 Shorts (default `0.25`).
    pub shorts_pre_contact_lead: f32,
    /// Optional override for the Shorts opening hook callout.
    pub shorts_hook_callout: Option<String>,
}

/// Kind of rendered segment in the deterministic 16:9 Boss Raid timeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RaidSegmentKind {
    /// `00_raid_intro.mp4` (`4.0 s`).
    RaidIntro,
    /// Pre-wave Boss vs Raider Squad spotlight card for `run.waves[wave_index]`.
    Spotlight {
        /// Zero-based index into `BossRaidRun::waves`.
        wave_index: usize,
    },
    /// Physics combat wave simulation segment for `run.waves[wave_index]`.
    Wave {
        /// Zero-based index into `BossRaidRun::waves`.
        wave_index: usize,
    },
    /// Post-wave carry-over / heal transition card after `run.waves[completed_wave_index]`.
    Transition {
        /// Zero-based index of the wave that just completed (`< run.waves.len() - 1`).
        completed_wave_index: usize,
    },
    /// Closing Raid Finale podium (`5.0 s`).
    RaidFinale,
}

/// Single ordered 16:9 MP4 segment planned inside `--out-dir`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedRaidSegment {
    /// Sequential 0-based order index (`00`, `01`, ...).
    pub index: usize,
    /// Filename relative to `--out-dir` (e.g. `"00_raid_intro.mp4"`).
    pub filename: String,
    /// Segment type & wave reference.
    pub kind: RaidSegmentKind,
}

/// Produces the exact deterministic sequence of 16:9 MP4 segments for `run`.
///
/// Emits `RaidIntro`, then for each played wave `Spotlight` + `Wave` + (`Transition` if another
/// played wave follows), and closes with `RaidFinale`.
#[must_use]
pub fn plan_raid_segments(run: &BossRaidRun) -> Vec<PlannedRaidSegment> {
    let mut plan = Vec::with_capacity(2 + run.waves.len().saturating_mul(3));
    let mut idx = 0_usize;

    plan.push(PlannedRaidSegment {
        index: idx,
        filename: format!("{idx:02}_raid_intro.mp4"),
        kind: RaidSegmentKind::RaidIntro,
    });
    idx += 1;

    let played_count = run.waves.len();
    for (wave_pos, record) in run.waves.iter().enumerate() {
        let wave_num = record.wave_index + 1;
        plan.push(PlannedRaidSegment {
            index: idx,
            filename: format!("{idx:02}_w{wave_num}_spotlight.mp4"),
            kind: RaidSegmentKind::Spotlight {
                wave_index: wave_pos,
            },
        });
        idx += 1;

        plan.push(PlannedRaidSegment {
            index: idx,
            filename: format!("{idx:02}_w{wave_num}_wave.mp4"),
            kind: RaidSegmentKind::Wave {
                wave_index: wave_pos,
            },
        });
        idx += 1;

        if wave_pos + 1 < played_count {
            plan.push(PlannedRaidSegment {
                index: idx,
                filename: format!("{idx:02}_w{wave_num}_transition.mp4"),
                kind: RaidSegmentKind::Transition {
                    completed_wave_index: wave_pos,
                },
            });
            idx += 1;
        }
    }

    plan.push(PlannedRaidSegment {
        index: idx,
        filename: format!("{idx:02}_raid_finale.mp4"),
        kind: RaidSegmentKind::RaidFinale,
    });

    plan
}

/// Resolves the deterministic BGM start offset (in seconds) for a Boss Raid segment kind,
/// wrapping safely against `bgm_duration_secs` when a shorter BGM file is provided.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn bgm_start_secs_for_raid_segment(
    kind: RaidSegmentKind,
    bgm_duration_secs: Option<f64>,
) -> f32 {
    let raw = match kind {
        RaidSegmentKind::RaidIntro => TOURNAMENT_INTRO_BGM_START_SECS,
        RaidSegmentKind::Spotlight { .. } => TOURNAMENT_SPOTLIGHT_BGM_START_SECS,
        RaidSegmentKind::Wave { .. } => TOURNAMENT_MATCH_BGM_START_SECS,
        RaidSegmentKind::Transition {
            completed_wave_index,
        } => {
            let slot = completed_wave_index % TRANSITION_BGM_START_ROTATION_SECS.len();
            TRANSITION_BGM_START_ROTATION_SECS
                .get(slot)
                .copied()
                .unwrap_or(4.0)
        }
        RaidSegmentKind::RaidFinale => TOURNAMENT_CHAMPION_BGM_START_SECS,
    };
    wrap_bgm_offset(raw, bgm_duration_secs)
}

#[allow(clippy::cast_possible_truncation)]
fn wrap_bgm_offset(raw: f32, bgm_duration_secs: Option<f64>) -> f32 {
    if let Some(dur) = bgm_duration_secs
        && dur.is_finite()
        && dur > 0.0
        && f64::from(raw) >= dur
    {
        return (f64::from(raw) % dur) as f32;
    }
    raw
}

/// Formats `YouTube`-safe, spoiler-free `chapters.txt` for the 16:9 Boss Raid long-form video.
///
/// Follows `YouTube` chapter rules:
/// - Starts at `0:00 Intro & Wave 1 (1vN)` (merging the `4.0 s` Intro so no chapter is `< 10 s`).
/// - Emits `M:SS Wave K (1vN)` at each subsequent wave spotlight separated by `>= 10 s`.
/// - Merges `& Raid Finale` into the final wave chapter with zero outcome spoilers.
#[must_use]
pub fn format_raid_chapters_txt(
    run: &BossRaidRun,
    segments: &[(PlannedRaidSegment, f64)],
) -> String {
    const MIN_YOUTUBE_CHAPTER_SECS: u64 = 10;

    let last_wave_pos = run.waves.len().saturating_sub(1);
    let mut out = String::new();
    let mut elapsed = 0.0_f64;
    let mut last_chapter_secs = 0_u64;

    for (seg, dur) in segments {
        match seg.kind {
            RaidSegmentKind::RaidIntro => {
                let first_raiders = run.waves.first().map_or(2, |w| w.raiders_total);
                let title = if run.waves.len() <= 1 {
                    format!("Intro & Wave 1 (1v{first_raiders}) & Raid Finale")
                } else {
                    format!("Intro & Wave 1 (1v{first_raiders})")
                };
                let _ = writeln!(&mut out, "0:00 {title}");
            }
            RaidSegmentKind::Spotlight { wave_index } if wave_index > 0 => {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let current_secs = if elapsed.is_finite() && elapsed > 0.0 {
                    elapsed.floor() as u64
                } else {
                    0
                };
                if current_secs >= last_chapter_secs.saturating_add(MIN_YOUTUBE_CHAPTER_SECS)
                    && let Some(record) = run.waves.get(wave_index)
                {
                    last_chapter_secs = current_secs;
                    let ts = format_youtube_timestamp(elapsed);
                    let wave_num = record.wave_index + 1;
                    let raiders = record.raiders_total;
                    if wave_index == last_wave_pos {
                        let _ =
                            writeln!(&mut out, "{ts} Wave {wave_num} (1v{raiders}) & Raid Finale");
                    } else {
                        let _ = writeln!(&mut out, "{ts} Wave {wave_num} (1v{raiders})");
                    }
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

type WaveResumeKey<'a> = (&'a str, &'a str, &'a [String], u64, Option<u8>);

/// Validates that an existing `results.json` matches the newly computed deterministic [`BossRaidRun`]
/// (`config_hash` and per-wave `(wave_label, boss_id, raider_ids, seed, winning_team)`) before
/// permitting `--resume` to reuse existing MP4 segments.
///
/// # Errors
/// Returns an error if `results.json` cannot be read/parsed or disagrees with `run`.
pub fn verify_raid_resume_compatibility(
    existing_results_path: &Path,
    run: &BossRaidRun,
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
    let existing: BossRaidRun = serde_json::from_str(&raw).with_context(|| {
        format!(
            "existing `{}` is corrupt JSON; remove stale outputs or use a fresh --out-dir",
            existing_results_path.display()
        )
    })?;
    if existing.config_hash != run.config_hash {
        bail!(
            "existing `{}` does not match the current Boss Raid config (config_hash mismatch); use a new --out-dir or re-run without --resume",
            existing_results_path.display()
        );
    }

    let existing_keys: Vec<WaveResumeKey<'_>> = existing
        .waves
        .iter()
        .map(|w| {
            (
                w.wave_label.as_str(),
                w.boss_id.as_str(),
                w.raider_ids.as_slice(),
                w.seed,
                w.winning_team,
            )
        })
        .collect();
    let current_keys: Vec<WaveResumeKey<'_>> = run
        .waves
        .iter()
        .map(|w| {
            (
                w.wave_label.as_str(),
                w.boss_id.as_str(),
                w.raider_ids.as_slice(),
                w.seed,
                w.winning_team,
            )
        })
        .collect();
    if existing_keys != current_keys {
        bail!(
            "existing `{}` has different wave outcomes/seeds/teams than the current Boss Raid run; re-run without --resume",
            existing_results_path.display()
        );
    }
    Ok(())
}

/// Builds the canonical Pattern A 9:16 Short filename for a played Raid wave:
/// `{:02}_w{n}_{boss}_vs_{count}raiders.mp4`.
#[must_use]
pub fn raid_short_filename(wave_pos: usize, record: &RaidWaveRecord) -> String {
    let wave_num = record.wave_index + 1;
    format!(
        "{:02}_w{wave_num}_{}_vs_{}raiders.mp4",
        wave_pos + 1,
        record.boss_weapon_id,
        record.raiders_total
    )
}

/// Resolves the opening 9:16 Shorts retention hook callout for a Raid wave.
///
/// Defaults to `"WAVE 1/4: 1V2!"`, `"WAVE 2/4: 1V2!"`, `"WAVE 3/4: 1V3!"`, and
/// `"FINAL WAVE: 1V4!"` (for the last configured wave when `waves_configured > 1`), unless
/// overridden via `--shorts-hook-callout`.
#[must_use]
pub fn raid_short_hook_callout(
    wave_index: usize,
    total_configured_waves: usize,
    raiders_total: u32,
    override_callout: Option<&str>,
) -> String {
    if let Some(callout) = override_callout {
        return callout.to_owned();
    }
    let wave_num = wave_index + 1;
    if total_configured_waves > 1 && wave_num == total_configured_waves {
        format!("FINAL WAVE: 1V{raiders_total}!")
    } else {
        format!("WAVE {wave_num}/{total_configured_waves}: 1V{raiders_total}!")
    }
}

fn validate_raid_cli_args(args: &RaidCliArgs) -> Result<()> {
    if args.scene_frames == Some(0) {
        bail!("--scene-frames must be at least 1");
    }
    if args.max_ticks == Some(0) {
        bail!("--max-ticks must be at least 1");
    }
    for (flag, val) in [
        ("--shorts-post-ko-secs", args.shorts_post_ko_secs),
        ("--shorts-pre-contact-lead", args.shorts_pre_contact_lead),
    ] {
        if !val.is_finite() || val < 0.0 {
            bail!("{flag} must be finite and >= 0.0, got {val}");
        }
    }
    if let Some(post_ko_secs) = args.post_ko_secs
        && (!post_ko_secs.is_finite() || post_ko_secs < 0.0)
    {
        bail!("--post-ko-secs must be finite and >= 0.0, got {post_ko_secs}");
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
    if let Some(callout) = &args.shorts_hook_callout
        && callout.trim().is_empty()
    {
        bail!("--shorts-hook-callout must not be empty or whitespace-only");
    }
    Ok(())
}

/// Recomputes the exact `(carried_boss_hp, carried_boss_ult)` inputs that
/// `sim_core::run_boss_raid_with_progress` passed into `build_raid_wave_match` for `wave_pos`,
/// guaranteeing bit-identical simulation replay during 16:9 and 9:16 rendering.
fn reconstruct_wave_carry_over(
    config: &BossRaidConfig,
    run: &BossRaidRun,
    wave_pos: usize,
) -> (Option<f32>, Option<f32>) {
    if wave_pos == 0 {
        return (None, None);
    }
    let Some(prev) = run.waves.get(wave_pos - 1) else {
        return (None, None);
    };
    let Some(curr) = run.waves.get(wave_pos) else {
        return (None, None);
    };
    match config.carry_over {
        RaidCarryOverMode::ResetPerWave => (None, None),
        RaidCarryOverMode::Survival {
            heal_mode,
            carry_ult_gauge,
            ..
        } => {
            if prev.boss_won && prev.boss_hp_end > 0.0 {
                let next_max_hp = compute_boss_wave_max_hp(config, curr.wave_index);
                let clamped_prev = prev.boss_hp_end.min(next_max_hp);
                let heal = heal_mode.compute_heal(clamped_prev, next_max_hp);
                let carried_hp = (clamped_prev + heal).clamp(1.0, next_max_hp);
                let carried_ult = carry_ult_gauge.then_some(prev.boss_ult_gauge_end);
                (Some(carried_hp), carried_ult)
            } else {
                (None, None)
            }
        }
    }
}

/// Runs the full `sim-cli raid` Pattern A pipeline end-to-end.
///
/// # Errors
/// Returns an error if config loading/validation, headless wave resolution, GPU rendering,
/// FFmpeg encoding/concatenation, or `--resume` compatibility checks fail.
#[allow(clippy::too_many_lines)]
pub fn run_raid_cli(args: &RaidCliArgs) -> Result<()> {
    let started = Instant::now();
    validate_raid_cli_args(args)?;

    let raw = fs::read_to_string(&args.config).with_context(|| {
        format!(
            "failed to read Boss Raid config `{}`",
            args.config.display()
        )
    })?;
    let mut config: BossRaidConfig = serde_json::from_str(&raw).with_context(|| {
        format!(
            "failed to parse BossRaidConfig JSON in `{}`",
            args.config.display()
        )
    })?;
    if let Some(mode) = args.ultimate_mode {
        config.ultimate_mode = mode;
    }
    if let Some(physics) = args.physics {
        config.physics = physics;
    }
    if let Some(arena) = args.arena {
        config.arena = arena;
    }
    config
        .validate()
        .with_context(|| format!("invalid Boss Raid config `{}`", args.config.display()))?;

    fs::create_dir_all(&args.out_dir).with_context(|| {
        format!(
            "failed to create Boss Raid output directory `{}`",
            args.out_dir.display()
        )
    })?;

    // Phase 1: Deterministic headless Boss Raid wave resolution via shared UI-ready runner.
    let sim_started = Instant::now();
    let run = run_boss_raid_with_progress(&config, args.max_ticks, None, |event| {
        if let RaidProgressEvent::WaveResolved { record, .. } = event {
            println!(
                "WAVE_RESOLVED {} (1v{}) seed={} boss_hp={:.0}->{:.0} (+{:.0}) winner_team={:?} dur={:.2}s enraged={} mini_kos={}",
                record.wave_label,
                record.raiders_total,
                record.seed,
                record.boss_hp_start.round(),
                record.boss_hp_end.round(),
                record.boss_hp_healed_before_wave.round(),
                record.winning_team,
                record.duration_secs,
                record.boss_enraged,
                record.mini_kos,
            );
        }
    })
    .context("failed to run deterministic Boss Raid simulation")?;

    println!(
        "RAID title=`{}` boss={} waves_played={}/{} cleared_all={} physics={} arena={} sim_elapsed={:.2}s",
        run.title,
        run.boss_weapon_id,
        run.stats.waves_played,
        run.stats.waves_configured,
        run.stats.boss_cleared_all,
        run.physics,
        run.arena,
        sim_started.elapsed().as_secs_f64()
    );

    let cache = RenderCache::open(
        &args.out_dir,
        &json!([config, run]),
        args.bgm.as_deref(),
        args.voice_bank.as_deref(),
        [args.bgm_db, args.announcer_db],
    )?;
    let results_path = args.out_dir.join("results.json");
    let plan = plan_raid_segments(&run);
    if args.resume {
        if results_path.is_file() {
            verify_raid_resume_compatibility(&results_path, &run)?;
        } else if plan.iter().any(|s| args.out_dir.join(&s.filename).exists()) {
            bail!(
                "cannot --resume in `{}`: existing segment MP4s found without `results.json`; use a fresh --out-dir or re-run without --resume",
                args.out_dir.display()
            );
        }
    }

    // Write `results.json` atomically before segment rendering so interrupted runs can resume safely.
    let results_json =
        serde_json::to_string_pretty(&run).context("failed to serialize BossRaidRun to JSON")?;
    write_file_atomic(&results_path, results_json.as_bytes())?;

    // Phase 2: Render all ordered 16:9 segments reusing a single WGPU OffscreenRenderer.
    let bgm_duration_secs = args
        .bgm
        .as_deref()
        .and_then(|bgm| probe_media_duration_secs(bgm).ok());
    let mut renderer = OffscreenRenderer::try_new(
        RenderConfig::new(AspectRatio::Widescreen16x9).with_theme(RenderTheme::Colosseum),
    )
    .context("failed to initialize 16:9 offscreen WGPU renderer")?;

    let mut probed_segments: Vec<(PlannedRaidSegment, f64)> = Vec::with_capacity(plan.len());
    let mut rendered_count = 0_usize;
    let mut skipped_count = 0_usize;

    for seg in plan {
        let final_path = args.out_dir.join(&seg.filename);
        let options = segment_options(args, &config, &run, seg.kind);
        let fingerprint = cache.segment(
            &seg.filename,
            AspectRatio::Widescreen16x9,
            bgm_start_secs_for_raid_segment(seg.kind, bgm_duration_secs),
            &options,
        )?;
        if args.resume
            && let Some(dur) = fingerprint.reusable(&final_path)?
        {
            println!("SKIP (resume) {} ({dur:.2}s)", seg.filename);
            skipped_count += 1;
            probed_segments.push((seg, dur));
            continue;
        }

        let tmp_path = args.out_dir.join(format!(".tmp_{}", seg.filename));
        let _ = fs::remove_file(&tmp_path);

        let render_result = render_single_raid_segment(
            &mut renderer,
            &config,
            &run,
            seg.kind,
            bgm_duration_secs,
            args,
            &tmp_path,
        );
        if let Err(err) = render_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(err)
                .with_context(|| format!("failed rendering Raid segment `{}`", seg.filename));
        }

        fingerprint.publish(&tmp_path, &final_path)?;
        let dur = probe_media_duration_secs(&final_path).with_context(|| {
            format!(
                "failed probing rendered Raid segment `{}`",
                final_path.display()
            )
        })?;
        println!("RENDERED {} ({dur:.2}s)", seg.filename);
        rendered_count += 1;
        probed_segments.push((seg, dur));
    }

    // Phase 2b: Optional Pattern A standalone 9:16 Shorts per played wave.
    let short_entries = if args.export_shorts {
        render_raid_shorts(
            &config,
            &run,
            bgm_duration_secs,
            args,
            &cache,
            &args.out_dir.join("shorts"),
        )?
    } else {
        Vec::new()
    };

    // Phase 3: Write `concat_list.txt`, concatenate atomically via `-c copy`, write `chapters.txt` & `manifest.json`.
    let filenames: Vec<String> = probed_segments
        .iter()
        .map(|(seg, _)| seg.filename.clone())
        .collect();
    let concat_list_path = args.out_dir.join("concat_list.txt");
    write_file_atomic(&concat_list_path, format_concat_list(&filenames).as_bytes())?;

    let final_tmp = args.out_dir.join(".tmp_raid_final.mp4");
    let final_mp4 = args.out_dir.join("raid_final.mp4");
    let _ = fs::remove_file(&final_tmp);
    if let Err(err) = concat_segments_to_mp4(&concat_list_path, &final_tmp) {
        let _ = fs::remove_file(&final_tmp);
        return Err(err).context("failed to concatenate Raid segments into final MP4");
    }
    replace_file_atomic(&final_tmp, &final_mp4)?;

    let chapters_path = args.out_dir.join("chapters.txt");
    let chapters_txt = format_raid_chapters_txt(&run, &probed_segments);
    write_file_atomic(&chapters_path, chapters_txt.as_bytes())?;

    let total_dur = probe_media_duration_secs(&final_mp4)
        .context("failed probing final concatenated Raid MP4")?;
    let manifest = build_raid_manifest_json(
        &run,
        total_dur,
        &probed_segments,
        &short_entries,
        args.voice_bank.as_deref(),
    );
    let manifest_json = serde_json::to_string_pretty(&manifest)
        .context("failed to serialize Boss Raid manifest")?;
    write_file_atomic(
        &args.out_dir.join("manifest.json"),
        manifest_json.as_bytes(),
    )?;

    println!(
        "RAID_COMPLETE out={} duration={:.2}s segments={} rendered={} skipped={} shorts={} cleared_all={} elapsed={:.2}s",
        final_mp4.display(),
        total_dur,
        probed_segments.len(),
        rendered_count,
        skipped_count,
        short_entries.len(),
        run.stats.boss_cleared_all,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

fn segment_options(
    args: &RaidCliArgs,
    config: &BossRaidConfig,
    run: &BossRaidRun,
    kind: RaidSegmentKind,
) -> serde_json::Value {
    let bank = args.voice_bank.as_deref();
    let frames = match (kind, args.scene_frames) {
        (RaidSegmentKind::Wave { .. }, _) => {
            return json!({
                "max_ticks": args.max_ticks,
                "post_ko_secs": args.post_ko_secs.or_else(|| bank.map(|_| DEFAULT_VOICE_POST_KO_SECS)),
                "sfx_db": args.sfx_db,
                "loudnorm": args.loudnorm
            });
        }
        (_, Some(frames)) => frames,
        (RaidSegmentKind::RaidIntro, None) => {
            sim_render::resolve_raid_intro_frames(bank, &config.boss_weapon_id)
        }
        (RaidSegmentKind::Spotlight { wave_index }, None) => {
            sim_render::resolve_raid_spotlight_frames(
                bank,
                wave_index,
                config.waves.len(),
                &config.boss_weapon_id,
            )
        }
        (RaidSegmentKind::Transition { .. }, None) => sim_render::RAID_TRANSITION_FRAMES,
        (RaidSegmentKind::RaidFinale, None) => sim_render::resolve_raid_finale_frames(
            bank,
            &config.boss_weapon_id,
            run.stats.boss_cleared_all,
        ),
    };
    json!({"scene_frames":frames})
}

#[allow(clippy::too_many_lines)]
fn render_single_raid_segment(
    renderer: &mut OffscreenRenderer,
    config: &BossRaidConfig,
    run: &BossRaidRun,
    kind: RaidSegmentKind,
    bgm_duration_secs: Option<f64>,
    args: &RaidCliArgs,
    tmp_path: &Path,
) -> Result<()> {
    let bgm_start_secs = bgm_start_secs_for_raid_segment(kind, bgm_duration_secs);
    let make_scene_audio = || SceneAudioOptions {
        bgm_path: args.bgm.clone(),
        bgm_start_secs,
        bgm_db: args.bgm_db,
        announcer_db: args.announcer_db,
    };

    match kind {
        RaidSegmentKind::RaidIntro => {
            let spec = RaidIntroSceneSpec { config };
            let audio = make_scene_audio();
            if let Some(frames) = args.scene_frames {
                export_raid_intro_scene_to_mp4_with_frames(
                    renderer,
                    &spec,
                    frames,
                    args.voice_bank.as_deref(),
                    &audio,
                    tmp_path,
                )?;
            } else {
                export_raid_intro_scene_to_mp4(
                    renderer,
                    &spec,
                    args.voice_bank.as_deref(),
                    &audio,
                    tmp_path,
                )?;
            }
        }
        RaidSegmentKind::Spotlight { wave_index } => {
            let record = run
                .waves
                .get(wave_index)
                .with_context(|| format!("missing wave record index {wave_index}"))?;
            let spec = RaidSpotlightSceneSpec {
                config,
                wave_index: record.wave_index,
                boss_hp_start: record.boss_hp_start,
                boss_max_hp: record.boss_max_hp,
            };
            let audio = make_scene_audio();
            if let Some(frames) = args.scene_frames {
                export_raid_spotlight_scene_to_mp4_with_frames(
                    renderer,
                    &spec,
                    frames,
                    args.voice_bank.as_deref(),
                    &audio,
                    tmp_path,
                )?;
            } else {
                export_raid_spotlight_scene_to_mp4(
                    renderer,
                    &spec,
                    args.voice_bank.as_deref(),
                    &audio,
                    tmp_path,
                )?;
            }
        }
        RaidSegmentKind::Wave { wave_index } => {
            let record = run
                .waves
                .get(wave_index)
                .with_context(|| format!("missing wave record index {wave_index}"))?;
            let (carried_hp, carried_ult) = reconstruct_wave_carry_over(config, run, wave_index);
            let match_cfg = build_raid_wave_match(
                config,
                record.wave_index,
                record.seed,
                carried_hp,
                carried_ult,
            )
            .with_context(|| format!("failed building match for wave `{}`", record.wave_label))?;
            let banner = build_raid_wave_banner(config, record);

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
                post_ko_secs: args
                    .post_ko_secs
                    .or_else(|| args.voice_bank.as_ref().map(|_| DEFAULT_VOICE_POST_KO_SECS)),
                ..ExportOptions::new(AspectRatio::Widescreen16x9, tmp_path.to_path_buf())
            };
            let summary =
                export_match_to_mp4_with_renderer(renderer, &match_cfg, record.seed, &opts)?;
            if summary.final_state_hash != record.final_state_hash {
                bail!(
                    "determinism mismatch while rendering wave `{}`: expected {}, got {}",
                    record.wave_label,
                    record.final_state_hash,
                    summary.final_state_hash
                );
            }
        }
        RaidSegmentKind::Transition {
            completed_wave_index,
        } => {
            let completed = run
                .waves
                .get(completed_wave_index)
                .with_context(|| format!("missing completed wave index {completed_wave_index}"))?;
            let next = run
                .waves
                .get(completed_wave_index + 1)
                .with_context(|| format!("missing upcoming wave after {completed_wave_index}"))?;
            let spec = RaidTransitionSceneSpec {
                config,
                completed_wave_index: completed.wave_index,
                boss_hp_before_heal: completed.boss_hp_end,
                boss_hp_healed: next.boss_hp_healed_before_wave,
                boss_hp_after_heal: next.boss_hp_start,
                boss_max_hp: next.boss_max_hp,
            };
            let audio = make_scene_audio();
            if let Some(frames) = args.scene_frames {
                export_raid_transition_scene_to_mp4_with_frames(
                    renderer,
                    &spec,
                    frames,
                    args.voice_bank.as_deref(),
                    &audio,
                    tmp_path,
                )?;
            } else {
                export_raid_transition_scene_to_mp4(
                    renderer,
                    &spec,
                    args.voice_bank.as_deref(),
                    &audio,
                    tmp_path,
                )?;
            }
        }
        RaidSegmentKind::RaidFinale => {
            let spec = RaidFinaleSceneSpec { run };
            let audio = make_scene_audio();
            if let Some(frames) = args.scene_frames {
                export_raid_finale_scene_to_mp4_with_frames(
                    renderer,
                    &spec,
                    frames,
                    args.voice_bank.as_deref(),
                    &audio,
                    tmp_path,
                )?;
            } else {
                export_raid_finale_scene_to_mp4(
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

fn build_raid_wave_banner(config: &BossRaidConfig, record: &RaidWaveRecord) -> String {
    let clean_title =
        sim_render::clean_display_title(&config.title, "CHAMPION BOSS RAID").to_ascii_uppercase();
    format!(
        "{clean_title}  |  WAVE {} OF {}  (1V{})",
        record.wave_index + 1,
        config.waves.len(),
        record.raiders_total
    )
}

#[derive(Debug, Clone)]
struct RaidShortManifestEntry {
    filename: String,
    metrics: RaidWaveManifestMetrics,
}

#[derive(Debug, Clone)]
struct RaidWaveManifestMetrics {
    wave_label: String,
    raider_ids: Vec<String>,
    arena_scale: f32,
    seed: u64,
    boss_hp_start: f32,
    boss_hp_end: f32,
    boss_hp_healed: f32,
    boss_max_hp: f32,
    boss_enraged: bool,
    winning_team: Option<u8>,
    raiders_eliminated: u32,
    mini_kos: u32,
    sim_duration_secs: f32,
    video_duration_secs: f64,
    first_contact_secs: Option<f32>,
    max_gap_secs: f32,
    parries: u32,
    hits: u32,
    boss_ultimates: u32,
    raider_ultimates: u32,
    opening_callout: String,
    final_state_hash: String,
}

impl RaidWaveManifestMetrics {
    fn from_record(
        record: &RaidWaveRecord,
        video_duration_secs: f64,
        voice_bank: Option<&Path>,
    ) -> Self {
        Self {
            wave_label: record.wave_label.clone(),
            raider_ids: record.raider_ids.clone(),
            arena_scale: record.arena_scale,
            seed: record.seed,
            boss_hp_start: record.boss_hp_start,
            boss_hp_end: record.boss_hp_end,
            boss_hp_healed: record.boss_hp_healed_before_wave,
            boss_max_hp: record.boss_max_hp,
            boss_enraged: record.boss_enraged,
            winning_team: record.winning_team,
            raiders_eliminated: record.raiders_eliminated,
            mini_kos: record.mini_kos,
            sim_duration_secs: record.duration_secs,
            video_duration_secs,
            first_contact_secs: record.first_contact_secs,
            max_gap_secs: record.max_gap_secs,
            parries: record.parries,
            hits: record.hits,
            boss_ultimates: record.boss_ultimates,
            raider_ultimates: record.raider_ultimates,
            opening_callout: voice_bank.map_or_else(
                || String::from("fight"),
                |path| sim_render::opening_callout_clip_id(path, record.seed).to_owned(),
            ),
            final_state_hash: record.final_state_hash.clone(),
        }
    }

    fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "wave_label": self.wave_label,
            "raider_ids": self.raider_ids,
            "arena_scale": self.arena_scale,
            "seed": self.seed,
            "boss_hp_start": self.boss_hp_start,
            "boss_hp_end": self.boss_hp_end,
            "boss_hp_healed": self.boss_hp_healed,
            "boss_max_hp": self.boss_max_hp,
            "boss_enraged": self.boss_enraged,
            "winning_team": self.winning_team,
            "raiders_eliminated": self.raiders_eliminated,
            "mini_kos": self.mini_kos,
            "sim_duration_secs": self.sim_duration_secs,
            "video_duration_secs": self.video_duration_secs,
            "first_contact_secs": self.first_contact_secs,
            "max_gap_secs": self.max_gap_secs,
            "parries": self.parries,
            "hits": self.hits,
            "boss_ultimates": self.boss_ultimates,
            "raider_ultimates": self.raider_ultimates,
            "opening_callout": self.opening_callout,
            "final_state_hash": self.final_state_hash,
        })
    }
}

fn render_raid_shorts(
    config: &BossRaidConfig,
    run: &BossRaidRun,
    bgm_duration_secs: Option<f64>,
    args: &RaidCliArgs,
    cache: &RenderCache,
    shorts_dir: &Path,
) -> Result<Vec<RaidShortManifestEntry>> {
    fs::create_dir_all(shorts_dir).with_context(|| {
        format!(
            "failed to create Raid Shorts output directory `{}`",
            shorts_dir.display()
        )
    })?;

    let mut renderer = OffscreenRenderer::try_new(
        RenderConfig::new(AspectRatio::Vertical9x16).with_theme(RenderTheme::Colosseum),
    )
    .context("failed to initialize 9:16 offscreen WGPU renderer")?;
    let total_configured_waves = config.waves.len();
    let short_bgm_start = wrap_bgm_offset(TOURNAMENT_MATCH_BGM_START_SECS, bgm_duration_secs);
    let mut entries = Vec::with_capacity(run.waves.len());

    for (wave_pos, record) in run.waves.iter().enumerate() {
        let filename = raid_short_filename(wave_pos, record);
        let final_path = shorts_dir.join(&filename);
        let fingerprint = cache.segment(
            &filename,
            AspectRatio::Vertical9x16,
            short_bgm_start,
            &json!({
                "max_ticks": args.max_ticks,
                "lead": args.shorts_pre_contact_lead,
                "tail": args.shorts_post_ko_secs,
                "hook": args.shorts_hook_callout,
                "sfx_db": args.sfx_db,
                "loudnorm": args.loudnorm
            }),
        )?;
        if args.resume
            && let Some(duration) = fingerprint.reusable(&final_path)?
        {
            println!("SKIP (resume) shorts/{filename} ({duration:.2}s)");
            entries.push(RaidShortManifestEntry {
                filename,
                metrics: RaidWaveManifestMetrics::from_record(
                    record,
                    duration,
                    args.voice_bank.as_deref(),
                ),
            });
            continue;
        }

        let tmp_path = shorts_dir.join(format!(".tmp_{filename}"));
        let _ = fs::remove_file(&tmp_path);

        let summary = render_single_raid_short(
            &mut renderer,
            config,
            run,
            wave_pos,
            record,
            total_configured_waves,
            short_bgm_start,
            args,
            &tmp_path,
            &filename,
        )?;

        fingerprint.publish(&tmp_path, &final_path)?;
        let probed_dur = probe_media_duration_secs(&final_path)
            .unwrap_or_else(|_| f64::from(summary.duration_secs));
        println!("RENDERED shorts/{filename} ({probed_dur:.2}s)");
        entries.push(RaidShortManifestEntry {
            filename,
            metrics: RaidWaveManifestMetrics::from_record(
                record,
                probed_dur,
                args.voice_bank.as_deref(),
            ),
        });
    }

    Ok(entries)
}

#[allow(clippy::too_many_arguments)]
fn render_single_raid_short(
    renderer: &mut OffscreenRenderer,
    config: &BossRaidConfig,
    run: &BossRaidRun,
    wave_pos: usize,
    record: &RaidWaveRecord,
    total_configured_waves: usize,
    short_bgm_start: f32,
    args: &RaidCliArgs,
    tmp_path: &Path,
    filename: &str,
) -> Result<sim_render::ExportSummary> {
    let (carried_hp, carried_ult) = reconstruct_wave_carry_over(config, run, wave_pos);
    let match_cfg = build_raid_wave_match(
        config,
        record.wave_index,
        record.seed,
        carried_hp,
        carried_ult,
    )
    .with_context(|| {
        format!(
            "failed building 9:16 Short match for wave `{}`",
            record.wave_label
        )
    })?;
    let hook_callout = raid_short_hook_callout(
        record.wave_index,
        total_configured_waves,
        record.raiders_total,
        args.shorts_hook_callout.as_deref(),
    );

    let opts = ExportOptions {
        theme: RenderTheme::Colosseum,
        max_ticks: args.max_ticks,
        enable_audio: true,
        voice_bank_dir: args.voice_bank.clone(),
        bgm_path: args.bgm.clone(),
        bgm_start_secs: short_bgm_start,
        bgm_db: args.bgm_db,
        sfx_db: args.sfx_db,
        announcer_db: args.announcer_db,
        loudnorm: args.loudnorm,
        intro_announcer: MatchIntroAnnouncer::FightImmediate,
        match_banner: None,
        pre_contact_lead_secs: Some(args.shorts_pre_contact_lead),
        hook_callout: Some(hook_callout),
        post_ko_secs: Some(args.shorts_post_ko_secs),
        ..ExportOptions::new(AspectRatio::Vertical9x16, tmp_path.to_path_buf())
    };
    let summary = match export_match_to_mp4_with_renderer(renderer, &match_cfg, record.seed, &opts)
    {
        Ok(summary) => summary,
        Err(err) => {
            let _ = fs::remove_file(tmp_path);
            return Err(err)
                .with_context(|| format!("failed rendering Raid Short `shorts/{filename}`"));
        }
    };
    if summary.final_state_hash != record.final_state_hash {
        let _ = fs::remove_file(tmp_path);
        bail!(
            "determinism mismatch while rendering Short `shorts/{filename}`: expected {}, got {}",
            record.final_state_hash,
            summary.final_state_hash
        );
    }
    Ok(summary)
}

fn build_raid_manifest_json(
    run: &BossRaidRun,
    final_video_duration_secs: f64,
    probed_segments: &[(PlannedRaidSegment, f64)],
    short_entries: &[RaidShortManifestEntry],
    voice_bank: Option<&Path>,
) -> serde_json::Value {
    let mut wave_metrics_list: Vec<serde_json::Value> = Vec::with_capacity(run.waves.len());
    let segments: Vec<serde_json::Value> = probed_segments
        .iter()
        .map(|(segment, duration)| {
            let wave_json = match segment.kind {
                RaidSegmentKind::Wave { wave_index } => run.waves.get(wave_index).map(|record| {
                    let json = RaidWaveManifestMetrics::from_record(record, *duration, voice_bank)
                        .to_json();
                    wave_metrics_list.push(json.clone());
                    json
                }),
                _ => None,
            };
            let mut object = serde_json::Map::new();
            object.insert(
                String::from("filename"),
                serde_json::Value::String(segment.filename.clone()),
            );
            object.insert(
                String::from("kind"),
                serde_json::Value::String(raid_segment_kind_name(segment.kind).to_owned()),
            );
            object.insert(String::from("video_duration_secs"), json_f64(*duration));
            if let Some(wave) = wave_json {
                object.insert(String::from("wave"), wave);
            }
            serde_json::Value::Object(object)
        })
        .collect();

    let shorts: Vec<serde_json::Value> = short_entries
        .iter()
        .map(|entry| {
            let mut object = match entry.metrics.to_json() {
                serde_json::Value::Object(map) => map,
                _ => serde_json::Map::new(),
            };
            object.insert(
                String::from("filename"),
                serde_json::Value::String(entry.filename.clone()),
            );
            serde_json::Value::Object(object)
        })
        .collect();

    let carry_over_mode = serde_json::to_value(run.carry_over).unwrap_or(serde_json::Value::Null);

    serde_json::json!({
        "title": run.title,
        "config_hash": run.config_hash,
        "boss_weapon_id": run.boss_weapon_id,
        "carry_over_mode": carry_over_mode,
        "boss_cleared_all": run.stats.boss_cleared_all,
        "long_form": {
            "final_video": "raid_final.mp4",
            "final_video_duration_secs": final_video_duration_secs,
            "concat_list": "concat_list.txt",
            "chapters": "chapters.txt",
            "segments": segments,
        },
        "waves": wave_metrics_list,
        "shorts": shorts,
    })
}

const fn raid_segment_kind_name(kind: RaidSegmentKind) -> &'static str {
    match kind {
        RaidSegmentKind::RaidIntro => "raid_intro",
        RaidSegmentKind::Spotlight { .. } => "spotlight",
        RaidSegmentKind::Wave { .. } => "wave",
        RaidSegmentKind::Transition { .. } => "transition",
        RaidSegmentKind::RaidFinale => "raid_finale",
    }
}

#[cfg(test)]
mod tests {
    use sim_core::{BOSS_TEAM_ID, RAIDER_TEAM_ID, RaidRunStats, SurvivalHealMode};

    use super::*;

    fn dummy_raid_run(wave_raider_counts: &[u32], boss_cleared_all: bool) -> BossRaidRun {
        let waves: Vec<RaidWaveRecord> = wave_raider_counts
            .iter()
            .enumerate()
            .map(|(idx, &count)| RaidWaveRecord {
                wave_index: idx,
                wave_label: format!("W{}", idx + 1),
                boss_id: String::from("boss_executioner_axe"),
                boss_weapon_id: String::from("executioner_axe"),
                raider_ids: (1..=count).map(|n| format!("raider_{n}_weapon")).collect(),
                raider_weapon_ids: (1..=count).map(|_| String::from("demon_katana")).collect(),
                arena_scale: 1.0,
                seed: 10_000 + idx as u64,
                winning_team: Some(if boss_cleared_all || idx + 1 < wave_raider_counts.len() {
                    BOSS_TEAM_ID
                } else {
                    RAIDER_TEAM_ID
                }),
                boss_won: boss_cleared_all || idx + 1 < wave_raider_counts.len(),
                winner_id: Some(String::from("boss_executioner_axe")),
                boss_hp_start: 1108.0,
                boss_hp_end: 500.0,
                boss_max_hp: 1108.0,
                boss_hp_healed_before_wave: if idx == 0 { 0.0 } else { 150.0 },
                boss_ult_gauge_end: 40.0,
                boss_enraged: idx >= 2,
                raiders_eliminated: count,
                raiders_total: count,
                mini_kos: count.saturating_sub(1),
                duration_secs: 32.0,
                first_contact_secs: Some(0.55),
                max_gap_secs: 2.1,
                parries: 18,
                hits: 42,
                boss_ultimates: 2,
                raider_ultimates: 3,
                boss_damage_dealt: 600.0,
                clutch_score: 88.0,
                attempts_evaluated: 1,
                final_state_hash: "a".repeat(64),
            })
            .collect();

        let played = u32::try_from(waves.len()).unwrap_or(0);
        BossRaidRun {
            title: String::from("SEASON 2 CHAMPION BOSS RAID"),
            raid_seed: 202_602,
            boss_weapon_id: String::from("executioner_axe"),
            carry_over: RaidCarryOverMode::Survival {
                heal_mode: SurvivalHealMode::PctMissingHp { pct: 0.30 },
                carry_ult_gauge: false,
                stop_on_boss_defeat: true,
            },
            ultimates: true,
            ultimate_mode: UltimateMode::Classic,
            physics: PhysicsProfile::Bouncy,
            arena: ArenaPreset::ChamferedSquare,
            config_hash: "b".repeat(64),
            waves,
            stats: RaidRunStats {
                waves_configured: 4,
                waves_played: played,
                waves_won_by_boss: if boss_cleared_all {
                    played
                } else {
                    played.saturating_sub(1)
                },
                boss_cleared_all,
                stopped_early: !boss_cleared_all && played < 4,
                total_parries: 72,
                total_hits: 168,
                total_mini_kos: 7,
                total_boss_ultimates: 8,
                total_raider_ultimates: 12,
                total_boss_damage_dealt: 2400.0,
            },
        }
    }

    #[test]
    fn plan_raid_segments_handles_full_4_waves_and_early_boss_defeat() {
        let full = dummy_raid_run(&[2, 2, 3, 4], true);
        let plan4 = plan_raid_segments(&full);
        assert_eq!(plan4.len(), 13);
        assert_eq!(plan4[0].filename, "00_raid_intro.mp4");
        assert_eq!(plan4[1].filename, "01_w1_spotlight.mp4");
        assert_eq!(plan4[2].filename, "02_w1_wave.mp4");
        assert_eq!(plan4[3].filename, "03_w1_transition.mp4");
        assert_eq!(plan4[10].filename, "10_w4_spotlight.mp4");
        assert_eq!(plan4[11].filename, "11_w4_wave.mp4");
        assert_eq!(plan4[12].filename, "12_raid_finale.mp4");

        // Early stop after Boss defeat on Wave 2 -> 7 segments, no W2 transition.
        let early = dummy_raid_run(&[2, 2], false);
        let plan2 = plan_raid_segments(&early);
        assert_eq!(plan2.len(), 7);
        assert_eq!(plan2[4].filename, "04_w2_spotlight.mp4");
        assert_eq!(plan2[5].filename, "05_w2_wave.mp4");
        assert_eq!(plan2[6].filename, "06_raid_finale.mp4");
    }

    #[test]
    fn raid_chapters_are_spoiler_free_and_follow_youtube_10s_rule() {
        let run = dummy_raid_run(&[2, 2, 3, 4], true);
        let timed: Vec<(PlannedRaidSegment, f64)> = plan_raid_segments(&run)
            .into_iter()
            .map(|seg| {
                let d = match seg.kind {
                    RaidSegmentKind::RaidIntro => 4.0,
                    RaidSegmentKind::Spotlight { .. } => 3.5,
                    RaidSegmentKind::Wave { .. } => 34.0,
                    RaidSegmentKind::Transition { .. } => 3.8,
                    RaidSegmentKind::RaidFinale => 5.0,
                };
                (seg, d)
            })
            .collect();

        let chapters = format_raid_chapters_txt(&run, &timed);
        let lines: Vec<&str> = chapters.lines().collect();
        assert_eq!(
            lines,
            vec![
                "0:00 Intro & Wave 1 (1v2)",
                "0:45 Wave 2 (1v2)",
                "1:26 Wave 3 (1v3)",
                "2:07 Wave 4 (1v4) & Raid Finale",
            ]
        );
    }

    #[test]
    fn raid_short_filenames_and_hook_callouts_match_pattern_a_spec() {
        let run = dummy_raid_run(&[2, 2, 3, 4], true);
        assert_eq!(
            raid_short_filename(0, &run.waves[0]),
            "01_w1_executioner_axe_vs_2raiders.mp4"
        );
        assert_eq!(
            raid_short_filename(2, &run.waves[2]),
            "03_w3_executioner_axe_vs_3raiders.mp4"
        );
        assert_eq!(
            raid_short_filename(3, &run.waves[3]),
            "04_w4_executioner_axe_vs_4raiders.mp4"
        );

        assert_eq!(raid_short_hook_callout(0, 4, 2, None), "WAVE 1/4: 1V2!");
        assert_eq!(raid_short_hook_callout(1, 4, 2, None), "WAVE 2/4: 1V2!");
        assert_eq!(raid_short_hook_callout(2, 4, 3, None), "WAVE 3/4: 1V3!");
        assert_eq!(raid_short_hook_callout(3, 4, 4, None), "FINAL WAVE: 1V4!");
        assert_eq!(
            raid_short_hook_callout(3, 4, 4, Some("BOSS GAUNTLET!")),
            "BOSS GAUNTLET!"
        );
    }

    #[test]
    fn raid_resume_compatibility_verifies_hash_and_wave_tuples()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir =
            std::env::temp_dir().join(format!("sim_cli_raid_unit_resume_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        let res_path = dir.join("results.json");

        let run = dummy_raid_run(&[2, 2, 3, 4], true);
        fs::write(&res_path, serde_json::to_string_pretty(&run)?)?;
        verify_raid_resume_compatibility(&res_path, &run)?;

        let mut bad_hash = run.clone();
        bad_hash.config_hash = "c".repeat(64);
        assert!(verify_raid_resume_compatibility(&res_path, &bad_hash).is_err());

        let mut bad_seed = run.clone();
        bad_seed.waves[1].seed += 1;
        assert!(verify_raid_resume_compatibility(&res_path, &bad_seed).is_err());

        let mut bad_team = run.clone();
        bad_team.waves[3].winning_team = Some(RAIDER_TEAM_ID);
        assert!(verify_raid_resume_compatibility(&res_path, &bad_team).is_err());

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn raid_bgm_offsets_rotate_transitions_and_wrap_short_bgm() {
        let dur = Some(178.89_f64);
        assert!(
            (bgm_start_secs_for_raid_segment(RaidSegmentKind::RaidIntro, dur) - 0.0).abs()
                < f32::EPSILON
        );
        assert!(
            (bgm_start_secs_for_raid_segment(RaidSegmentKind::Spotlight { wave_index: 0 }, dur)
                - 22.0)
                .abs()
                < f32::EPSILON
        );
        assert!(
            (bgm_start_secs_for_raid_segment(RaidSegmentKind::Wave { wave_index: 0 }, dur) - 27.5)
                .abs()
                < f32::EPSILON
        );
        assert!(
            (bgm_start_secs_for_raid_segment(
                RaidSegmentKind::Transition {
                    completed_wave_index: 0
                },
                dur
            ) - 4.0)
                .abs()
                < f32::EPSILON
        );
        assert!(
            (bgm_start_secs_for_raid_segment(
                RaidSegmentKind::Transition {
                    completed_wave_index: 1
                },
                dur
            ) - 8.0)
                .abs()
                < f32::EPSILON
        );
        assert!(
            (bgm_start_secs_for_raid_segment(RaidSegmentKind::Wave { wave_index: 0 }, Some(10.0))
                - 7.5)
                .abs()
                < 1e-4
        );
    }

    #[test]
    fn raid_wave_banner_strips_season_prefix() {
        let mut cfg = sim_core::BossRaidConfig {
            title: String::from("Season 2 Champion Boss Raid: Executioner Axe"),
            raid_seed: 1,
            boss_weapon_id: String::from("executioner_axe"),
            boss_base_overrides: sim_core::FighterOverride::default(),
            raider_base_overrides: sim_core::FighterOverride::default(),
            carry_over: sim_core::RaidCarryOverMode::ResetPerWave,
            ultimates: true,
            ultimate_mode: UltimateMode::Classic,
            physics: sim_core::PhysicsProfile::Bouncy,
            arena: sim_core::ArenaPreset::ChamferedSquare,
            waves: vec![sim_core::RaidWaveConfig {
                label: String::from("W1"),
                raider_weapon_ids: vec![
                    String::from("colosseum_gladius"),
                    String::from("primal_spear"),
                ],
                arena_scale: Some(1.0),
                boss_overrides: None,
                raider_overrides: None,
                ..sim_core::RaidWaveConfig::default()
            }],
            seed_hunt: sim_core::SeedHuntParams::default(),
            seed_overrides: std::collections::BTreeMap::new(),
        };
        let run = dummy_raid_run(&[2], true);
        let banner = build_raid_wave_banner(&cfg, &run.waves[0]);
        assert!(
            !banner.to_ascii_uppercase().contains("SEASON"),
            "raid wave banner must not contain SEASON, got `{banner}`"
        );
        assert!(banner.starts_with("CHAMPION BOSS RAID: EXECUTIONER AXE"));

        cfg.title = String::from("Season 2");
        let fallback_banner = build_raid_wave_banner(&cfg, &run.waves[0]);
        assert!(fallback_banner.starts_with("CHAMPION BOSS RAID  |"));
    }

    #[test]
    fn six_and_twelve_wave_plans_chapters_and_shorts_scale_dynamically() {
        let run6 = dummy_raid_run(&[2, 2, 3, 3, 4, 5], true);
        let plan6 = plan_raid_segments(&run6);
        // 1 intro + 6*(spotlight + wave) + 5 transitions + 1 finale = 19 segments.
        assert_eq!(plan6.len(), 19);
        assert_eq!(plan6[0].filename, "00_raid_intro.mp4");
        assert_eq!(plan6[16].filename, "16_w6_spotlight.mp4");
        assert_eq!(plan6[17].filename, "17_w6_wave.mp4");
        assert_eq!(plan6[18].filename, "18_raid_finale.mp4");

        let timed6: Vec<(PlannedRaidSegment, f64)> = plan6
            .into_iter()
            .map(|seg| {
                let d = match seg.kind {
                    RaidSegmentKind::RaidIntro => 4.0,
                    RaidSegmentKind::Spotlight { .. } => 3.5,
                    RaidSegmentKind::Wave { .. } => 34.0,
                    RaidSegmentKind::Transition { .. } => 3.8,
                    RaidSegmentKind::RaidFinale => 5.0,
                };
                (seg, d)
            })
            .collect();
        let ch6 = format_raid_chapters_txt(&run6, &timed6);
        let lines6: Vec<&str> = ch6.lines().collect();
        assert_eq!(lines6.len(), 6);
        assert_eq!(lines6[0], "0:00 Intro & Wave 1 (1v2)");
        assert!(lines6[5].ends_with("Wave 6 (1v5) & Raid Finale"));
        assert!(!ch6.contains("CLEARED") && !ch6.contains("DEFEATED"));

        assert_eq!(
            raid_short_filename(5, &run6.waves[5]),
            "06_w6_executioner_axe_vs_5raiders.mp4"
        );
        assert_eq!(raid_short_hook_callout(4, 6, 4, None), "WAVE 5/6: 1V4!");
        assert_eq!(raid_short_hook_callout(5, 6, 5, None), "FINAL WAVE: 1V5!");

        let run12 = dummy_raid_run(&[1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8], true);
        let plan12 = plan_raid_segments(&run12);
        // 1 + 12*2 + 11 + 1 = 37 segments.
        assert_eq!(plan12.len(), 37);
        assert_eq!(plan12[36].filename, "36_raid_finale.mp4");
    }
}
