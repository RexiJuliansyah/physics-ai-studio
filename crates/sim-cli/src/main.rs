//! Phase 1 CLI entry point for schema export, match validation, Seed Hunter, render, tournament, and Boss Raid mode.

mod capture;
mod raid;
mod render_cache;
mod tournament;
mod vfx_preview;

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use sim_core::{
    ArenaConfig, ArenaPreset, DEFAULT_HUNT_MAX_DURATION_SECS, DEFAULT_HUNT_MIN_DURATION_SECS,
    FIXED_DT, HuntConfig, HuntReport, MatchConfig, PhysicsProfile, PrefabKind, UltimateMode,
    WeaponArchetype, arena_config_schema, arena_for_preset, boss_raid_config_schema,
    build_duel_match_with_arena, hunt_seeds, match_config_schema, starter_weapon_catalog,
    tournament_config_schema, validate_match_config, weapon_config_schema,
};
use sim_render::{
    AspectRatio, DEFAULT_ANNOUNCER_DB, DEFAULT_BGM_DB, DEFAULT_BGM_START_SECS,
    DEFAULT_POST_KO_TICKS, DEFAULT_SFX_DB, ExportOptions, MatchIntroAnnouncer, RenderConfig,
    RenderTheme, export_match_to_mp4, export_match_to_mp4_observed, render_sfx_preview,
};

/// Visual theme CLI value (`colosseum` or `dark`) for `sim-cli render`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ThemeArg {
    /// Warm Sandstone Colosseum + Parchment Ivory cards (default for 9:16 Shorts).
    Colosseum,
    /// Legacy dark studio slate theme (`#16191E` / `#1E2229`).
    Dark,
}

impl ThemeArg {
    const fn into_render_theme(self) -> RenderTheme {
        match self {
            Self::Colosseum => RenderTheme::Colosseum,
            Self::Dark => RenderTheme::Dark,
        }
    }
}

/// Opening announcer mode for a rendered duel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum IntroAnnouncerArg {
    Matchup,
    FightOnly,
    FightImmediate,
    Disabled,
}

impl IntroAnnouncerArg {
    const fn into_match_intro_announcer(self) -> MatchIntroAnnouncer {
        match self {
            Self::Matchup => MatchIntroAnnouncer::Matchup,
            Self::FightOnly => MatchIntroAnnouncer::FightOnly,
            Self::FightImmediate => MatchIntroAnnouncer::FightImmediate,
            Self::Disabled => MatchIntroAnnouncer::Disabled,
        }
    }
}

/// Binary CLI toggle value (`on` or `off`) for overriding boolean match rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ToggleArg {
    /// Enable the feature.
    On,
    /// Disable the feature.
    Off,
}

impl ToggleArg {
    const fn as_bool(self) -> bool {
        matches!(self, Self::On)
    }
}

/// Physics profile CLI value (`bouncy` or `classic`) overriding the config default (`bouncy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum PhysicsArg {
    /// High-restitution elastic physics profile (default).
    Bouncy,
    /// Legacy Season 1 physics profile (preserves original golden hashes bit-for-bit).
    Classic,
}

impl PhysicsArg {
    const fn into_physics_profile(self) -> PhysicsProfile {
        match self {
            Self::Bouncy => PhysicsProfile::Bouncy,
            Self::Classic => PhysicsProfile::Classic,
        }
    }
}

/// Ultimate mode CLI value (`classic` or `signature`) overriding the config default (`classic`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum UltimateModeArg {
    /// Legacy stat-boost Rhai ultimates (default; preserves all Season 1/2 hashes).
    Classic,
    /// Bespoke 8-weapon choreographed Signature Ultimates.
    Signature,
}

impl UltimateModeArg {
    const fn into_ultimate_mode(self) -> UltimateMode {
        match self {
            Self::Classic => UltimateMode::Classic,
            Self::Signature => UltimateMode::Signature,
        }
    }
}

/// Arena geometry preset CLI value (`chamfered` or `decagon`; default `chamfered`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ArenaArg {
    /// Open 8-vertex convex chamfered square with zero center obstacles (default).
    Chamfered,
    /// Legacy 10-sided decagon Colosseum ring (retains `RotatingIronCog` for melee-vs-melee).
    Decagon,
}

impl ArenaArg {
    const fn into_arena_preset(self) -> ArenaPreset {
        match self {
            Self::Chamfered => ArenaPreset::ChamferedSquare,
            Self::Decagon => ArenaPreset::Decagon,
        }
    }
}

/// Rust 2D Physics AI Studio — Phase 1 CLI.
#[derive(Debug, Parser)]
#[command(
    name = "sim-cli",
    version,
    about = "Deterministic 2D Physics AI Studio CLI"
)]
struct Cli {
    /// Print all 8 starter weapon IDs and names, then exit.
    #[arg(long = "list-weapons", default_value_t = false)]
    list_weapons: bool,
    #[command(subcommand)]
    command: Option<Commands>,
}

/// CLI arguments for the parallel headless Seed Hunter (`sim-cli hunt`).
#[derive(Debug, Args)]
struct HuntCliArgs {
    /// Path to the JSON `MatchConfig` file to simulate (omit when using `--left` and `--right`).
    #[arg(long = "match")]
    match_path: Option<PathBuf>,
    /// Starter weapon ID for the west/left fighter (must be paired with `--right`).
    #[arg(long = "left")]
    left: Option<String>,
    /// Starter weapon ID for the east/right fighter (must be paired with `--left`).
    #[arg(long = "right")]
    right: Option<String>,
    /// Number of consecutive seeds to evaluate (`>= 1`).
    #[arg(long = "seeds")]
    seed_count: u32,
    /// Starting seed (defaults to `seed` in the match JSON or `48209`).
    #[arg(long = "start-seed")]
    start_seed: Option<u64>,
    /// Maximum 60 Hz simulation ticks per seed (defaults to `max_duration_secs * 60`).
    #[arg(long = "max-ticks")]
    max_ticks: Option<u64>,
    /// Preferred minimum duel duration in seconds (default `25.0` for Shorts pacing).
    #[arg(long = "min-duration", default_value_t = DEFAULT_HUNT_MIN_DURATION_SECS)]
    min_duration: f32,
    /// Preferred maximum duel duration in seconds (default `30.5` for Shorts pacing).
    #[arg(long = "max-duration", default_value_t = DEFAULT_HUNT_MAX_DURATION_SECS)]
    max_duration: f32,
    /// Number of top-ranked seeds to display (`>= 1`).
    #[arg(long = "top", default_value_t = 5)]
    top_k: usize,
    /// Optional path to write the complete sorted `HuntReport` JSON.
    #[arg(long = "out")]
    out: Option<PathBuf>,
    /// Optional override for `MatchRules.ultimates_enabled` (`on` or `off`).
    #[arg(long = "ultimates", value_enum)]
    ultimates: Option<ToggleArg>,
    /// Optional override for `MatchRules.ultimate_mode` (`classic` or `signature`).
    #[arg(long = "ultimate-mode", value_enum)]
    ultimate_mode: Option<UltimateModeArg>,
    /// Physics tuning profile (`bouncy` or `classic`; defaults to config `bouncy`).
    #[arg(long = "physics", value_enum)]
    physics: Option<PhysicsArg>,
    /// Arena geometry preset (`chamfered` or `decagon`; defaults to `chamfered`, or file arena with `--match`).
    #[arg(long = "arena", value_enum)]
    arena: Option<ArenaArg>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Render a diagnostic view of an observed Signature activation.
    VfxPreview(vfx_preview::PreviewArgs),
    /// List all 8 starter weapon IDs, display names, passives, and ultimates.
    Weapons,
    /// Export AI-ready JSON Schema files for `ArenaConfig`, `WeaponConfig`, `MatchConfig`, and `BossRaidConfig`.
    Schema {
        /// Output directory where `.schema.json` files will be written.
        #[arg(long)]
        out: PathBuf,
    },
    /// Validate a JSON match blueprint (`ArenaConfig` prefabs, ports, overlaps, and Rhai scripts).
    Validate {
        /// Path to the JSON `MatchConfig` file to validate.
        #[arg(long = "match")]
        match_path: PathBuf,
    },
    /// Run the parallel headless Seed Hunter to rank the most dramatic seeds.
    Hunt(HuntCliArgs),
    /// Render a deterministic 60 FPS cel-shaded MP4 video via offscreen WGPU and FFmpeg pipe.
    Render {
        /// Path to the JSON `MatchConfig` file to simulate and render (omit when using `--left` and `--right`).
        #[arg(long = "match")]
        match_path: Option<PathBuf>,
        /// Starter weapon ID for the west/left fighter (must be paired with `--right`).
        #[arg(long = "left")]
        left: Option<String>,
        /// Starter weapon ID for the east/right fighter (must be paired with `--left`).
        #[arg(long = "right")]
        right: Option<String>,
        /// Deterministic simulation seed to render.
        #[arg(long = "seed")]
        seed: u64,
        /// Destination `.mp4` output file path.
        #[arg(long = "out")]
        out: PathBuf,
        /// Create a new directory for optional production capture sidecars.
        #[arg(long = "capture-dir")]
        capture_dir: Option<PathBuf>,
        /// Target aspect ratio (`16:9` for 1920x1080 or `9:16` for 1080x1920 Shorts).
        #[arg(long = "aspect", default_value = "16:9")]
        aspect: String,
        /// Optional maximum simulation ticks before forcing stop (defaults to `max_duration_secs * 60`).
        #[arg(long = "max-ticks")]
        max_ticks: Option<u64>,
        /// Disable deterministic synthesized SFX audio muxing.
        #[arg(long = "no-audio", default_value_t = false)]
        no_audio: bool,
        /// Optional voice-bank directory (`48 kHz` stereo `.wav` announcer clips).
        #[arg(long = "voice-bank")]
        voice_bank: Option<PathBuf>,
        /// Optional background music file (`.mp3`, `.wav`, `.flac`, `.ogg`) mixed via FFmpeg.
        #[arg(long = "bgm")]
        bgm: Option<PathBuf>,
        /// Legacy linear background music volume multiplier in `0.0..=1.0` (overrides `--bgm-db`).
        #[arg(long = "bgm-volume", allow_hyphen_values = true)]
        bgm_volume: Option<f32>,
        /// Start offset into the BGM track in seconds (default `0.0`).
        #[arg(long = "bgm-start", default_value_t = DEFAULT_BGM_START_SECS, allow_hyphen_values = true)]
        bgm_start: f32,
        /// BGM gain in dB (default `-17.0`).
        #[arg(long = "bgm-db", default_value_t = DEFAULT_BGM_DB, allow_hyphen_values = true)]
        bgm_db: f32,
        /// Procedural SFX gain in dB when auto-mix is active (default `-1.5`).
        #[arg(long = "sfx-db", default_value_t = DEFAULT_SFX_DB, allow_hyphen_values = true)]
        sfx_db: f32,
        /// Announcer voice-bank gain in dB (default `0.0`).
        #[arg(long = "announcer-db", default_value_t = DEFAULT_ANNOUNCER_DB, allow_hyphen_values = true)]
        announcer_db: f32,
        /// Disable `-14 LUFS` / `-1.0 dBTP` loudness normalization during auto-mix.
        #[arg(long = "no-loudnorm", default_value_t = false)]
        no_loudnorm: bool,
        /// Optional override for `MatchRules.ultimates_enabled` (`on` or `off`).
        #[arg(long = "ultimates", value_enum)]
        ultimates: Option<ToggleArg>,
        /// Optional override for `MatchRules.ultimate_mode` (`classic` or `signature`).
        #[arg(long = "ultimate-mode", value_enum)]
        ultimate_mode: Option<UltimateModeArg>,
        /// Physics tuning profile (`bouncy` or `classic`; defaults to config `bouncy`).
        #[arg(long = "physics", value_enum)]
        physics: Option<PhysicsArg>,
        /// Arena geometry preset (`chamfered` or `decagon`; defaults to `chamfered`, or file arena with `--match`).
        #[arg(long = "arena", value_enum)]
        arena: Option<ArenaArg>,
        /// Visual presentation theme (`colosseum` or `dark`; defaults to `colosseum` for 9:16 and `dark` for 16:9).
        #[arg(long = "theme", value_enum)]
        theme: Option<ThemeArg>,
        /// Optional lead time in seconds retained before first combat contact (e.g. `0.25` for Shorts retention hook).
        #[arg(long = "pre-contact-lead", allow_hyphen_values = true)]
        pre_contact_lead: Option<f32>,
        /// Optional opening on-screen retention hook callout text displayed for `1.5 s` (e.g. `"PICK YOUR WINNER!"`).
        #[arg(long = "hook-callout")]
        hook_callout: Option<String>,
        /// Optional explicit post-KO tail duration in seconds (defaults to `3.5 s` with `--voice-bank`, `1.5 s` without).
        #[arg(long = "post-ko-secs", allow_hyphen_values = true)]
        post_ko_secs: Option<f32>,
        /// Opening announcer mode (`matchup`, `fight-only`, `fight-immediate`, or `disabled`).
        #[arg(long = "intro-announcer", value_enum, default_value_t = IntroAnnouncerArg::Matchup)]
        intro_announcer: IntroAnnouncerArg,
    },
    /// Render a demo `.wav` of every procedural SFX (0.4 s gaps) incl. a 6x rapid parry combo.
    SfxPreview {
        /// Destination `.wav` output file path.
        #[arg(long = "out", default_value = "sfx_preview.wav")]
        out: PathBuf,
        /// Deterministic seed driving per-event micro-variation.
        #[arg(long = "seed", default_value_t = 48_209)]
        seed: u64,
    },
    /// Run a full 16:9 8-weapon single-elimination tournament (BO3/BO1 Grand Final) into one output folder.
    Tournament {
        /// Path to the JSON `TournamentConfig` file.
        #[arg(long = "config")]
        config: PathBuf,
        /// Output directory where all segments, `concat_list.txt`, `chapters.txt`, `results.json`, and `tournament_final.mp4` are written.
        #[arg(long = "out-dir")]
        out_dir: PathBuf,
        /// Optional voice-bank directory (`48 kHz` stereo `.wav` announcer clips).
        #[arg(long = "voice-bank")]
        voice_bank: Option<PathBuf>,
        /// Optional background music file (`.mp3`, `.wav`, `.flac`, `.ogg`) mixed via FFmpeg.
        #[arg(long = "bgm")]
        bgm: Option<PathBuf>,
        /// BGM gain in dB (default `-17.0`).
        #[arg(long = "bgm-db", default_value_t = DEFAULT_BGM_DB, allow_hyphen_values = true)]
        bgm_db: f32,
        /// Procedural SFX gain in dB for match segments (default `-1.5`).
        #[arg(long = "sfx-db", default_value_t = DEFAULT_SFX_DB, allow_hyphen_values = true)]
        sfx_db: f32,
        /// Announcer voice-bank gain in dB (default `0.0`).
        #[arg(long = "announcer-db", default_value_t = DEFAULT_ANNOUNCER_DB, allow_hyphen_values = true)]
        announcer_db: f32,
        /// Disable `-14 LUFS` loudness normalization on match segments.
        #[arg(long = "no-loudnorm", default_value_t = false)]
        no_loudnorm: bool,
        /// Reuse ffprobe-verified segments whose stored render fingerprint matches the current inputs.
        #[arg(long = "resume", default_value_t = false)]
        resume: bool,
        /// Optional hard cap on simulation ticks per match (useful for fast smoke tests).
        #[arg(long = "max-ticks")]
        max_ticks: Option<u64>,
        /// Optional override for `TournamentConfig.ultimate_mode` (`classic` or `signature`).
        #[arg(long = "ultimate-mode", value_enum)]
        ultimate_mode: Option<UltimateModeArg>,
        /// Physics tuning profile (`bouncy` or `classic`; defaults to config `bouncy`).
        #[arg(long = "physics", value_enum)]
        physics: Option<PhysicsArg>,
        /// Arena geometry preset (`chamfered` or `decagon`; defaults to config `chamfered`).
        #[arg(long = "arena", value_enum)]
        arena: Option<ArenaArg>,
        /// Optional fixed frame count override for non-match scenes (fast debug test harness).
        #[arg(long = "scene-frames", hide = true)]
        scene_frames: Option<u64>,
        /// Also export seven standalone 9:16 Shorts into `<out-dir>/shorts/`.
        #[arg(long = "export-shorts", default_value_t = false)]
        export_shorts: bool,
        /// Explicit 16:9 match post-KO tail in seconds (defaults to 2.2 with a voice bank).
        #[arg(long = "post-ko-secs", allow_hyphen_values = true)]
        post_ko_secs: Option<f32>,
        /// 9:16 Shorts post-KO tail in seconds (default 2.0).
        #[arg(
            long = "shorts-post-ko-secs",
            default_value_t = 2.0,
            allow_hyphen_values = true
        )]
        shorts_post_ko_secs: f32,
        /// Retained lead before first combat contact in 9:16 Shorts (default 0.25 seconds).
        #[arg(
            long = "shorts-pre-contact-lead",
            default_value_t = 0.25,
            allow_hyphen_values = true
        )]
        shorts_pre_contact_lead: f32,
        /// Optional override for the Shorts opening hook callout.
        #[arg(long = "shorts-hook-callout")]
        shorts_hook_callout: Option<String>,
    },
    /// Run a Pattern A Champion Boss Raid (16:9 escalating multi-wave gauntlet + optional 9:16 Shorts).
    Raid {
        /// Path to the JSON `BossRaidConfig` file.
        #[arg(long = "config")]
        config: PathBuf,
        /// Output directory where all segments, `shorts/`, `concat_list.txt`, `chapters.txt`, `results.json`, `manifest.json`, and `raid_final.mp4` are written.
        #[arg(long = "out-dir")]
        out_dir: PathBuf,
        /// Optional voice-bank directory (`48 kHz` stereo `.wav` announcer clips).
        #[arg(long = "voice-bank")]
        voice_bank: Option<PathBuf>,
        /// Optional background music file (`.mp3`, `.wav`, `.flac`, `.ogg`) mixed via FFmpeg.
        #[arg(long = "bgm")]
        bgm: Option<PathBuf>,
        /// BGM gain in dB (default `-17.0`).
        #[arg(long = "bgm-db", default_value_t = DEFAULT_BGM_DB, allow_hyphen_values = true)]
        bgm_db: f32,
        /// Procedural SFX gain in dB for wave match segments (default `-1.5`).
        #[arg(long = "sfx-db", default_value_t = DEFAULT_SFX_DB, allow_hyphen_values = true)]
        sfx_db: f32,
        /// Announcer voice-bank gain in dB (default `0.0`).
        #[arg(long = "announcer-db", default_value_t = DEFAULT_ANNOUNCER_DB, allow_hyphen_values = true)]
        announcer_db: f32,
        /// Disable `-14 LUFS` loudness normalization on wave match segments.
        #[arg(long = "no-loudnorm", default_value_t = false)]
        no_loudnorm: bool,
        /// Reuse ffprobe-verified segments whose stored render fingerprint matches the current inputs.
        #[arg(long = "resume", default_value_t = false)]
        resume: bool,
        /// Optional hard cap on simulation ticks per wave (useful for fast smoke tests).
        #[arg(long = "max-ticks")]
        max_ticks: Option<u64>,
        /// Optional override for `BossRaidConfig.ultimate_mode` (`classic` or `signature`).
        #[arg(long = "ultimate-mode", value_enum)]
        ultimate_mode: Option<UltimateModeArg>,
        /// Physics tuning profile (`bouncy` or `classic`; defaults to config `bouncy`).
        #[arg(long = "physics", value_enum)]
        physics: Option<PhysicsArg>,
        /// Arena geometry preset (`chamfered` or `decagon`; defaults to config `chamfered`).
        #[arg(long = "arena", value_enum)]
        arena: Option<ArenaArg>,
        /// Optional fixed frame count override for non-match scenes (fast debug test harness).
        #[arg(long = "scene-frames", hide = true)]
        scene_frames: Option<u64>,
        /// Also export standalone 9:16 Shorts per played wave into `<out-dir>/shorts/`.
        #[arg(long = "export-shorts", default_value_t = false)]
        export_shorts: bool,
        /// Explicit 16:9 wave post-KO tail in seconds (defaults to 2.2 with a voice bank).
        #[arg(long = "post-ko-secs", allow_hyphen_values = true)]
        post_ko_secs: Option<f32>,
        /// 9:16 Shorts post-KO tail in seconds (default 2.0).
        #[arg(
            long = "shorts-post-ko-secs",
            default_value_t = 2.0,
            allow_hyphen_values = true
        )]
        shorts_post_ko_secs: f32,
        /// Retained lead before first combat contact in 9:16 Shorts (default 0.25 seconds).
        #[arg(
            long = "shorts-pre-contact-lead",
            default_value_t = 0.25,
            allow_hyphen_values = true
        )]
        shorts_pre_contact_lead: f32,
        /// Optional override for the Shorts opening hook callout.
        #[arg(long = "shorts-hook-callout")]
        shorts_hook_callout: Option<String>,
    },
}

#[allow(clippy::too_many_lines)]
fn main() -> Result<()> {
    let cli = Cli::parse();
    if cli.list_weapons {
        print_starter_weapons();
        return Ok(());
    }
    let Some(command) = cli.command else {
        bail!("missing subcommand (use `--help` or `--list-weapons`)");
    };
    match command {
        Commands::VfxPreview(args) => vfx_preview::run(&args),
        Commands::Weapons => {
            print_starter_weapons();
            Ok(())
        }
        Commands::Schema { out } => run_schema_export(&out),
        Commands::Validate { match_path } => run_validate(&match_path),
        Commands::Hunt(args) => run_hunt(&args),
        Commands::Render {
            match_path,
            left,
            right,
            seed,
            out,
            capture_dir,
            aspect,
            max_ticks,
            no_audio,
            voice_bank,
            bgm,
            bgm_volume,
            bgm_start,
            bgm_db,
            sfx_db,
            announcer_db,
            no_loudnorm,
            ultimates,
            ultimate_mode,
            physics,
            arena,
            theme,
            pre_contact_lead,
            hook_callout,
            post_ko_secs,
            intro_announcer,
        } => run_render(&RenderArgs {
            match_path,
            left,
            right,
            seed,
            out,
            capture_dir,
            aspect,
            max_ticks,
            enable_audio: !no_audio,
            voice_bank,
            bgm,
            bgm_volume,
            bgm_start,
            bgm_db,
            sfx_db,
            announcer_db,
            loudnorm: !no_loudnorm,
            ultimates,
            ultimate_mode,
            physics,
            arena,
            theme,
            pre_contact_lead,
            hook_callout,
            post_ko_secs,
            intro_announcer,
        }),
        Commands::SfxPreview { out, seed } => run_sfx_preview(&out, seed),
        Commands::Tournament {
            config,
            out_dir,
            voice_bank,
            bgm,
            bgm_db,
            sfx_db,
            announcer_db,
            no_loudnorm,
            resume,
            max_ticks,
            ultimate_mode,
            physics,
            arena,
            scene_frames,
            export_shorts,
            post_ko_secs,
            shorts_post_ko_secs,
            shorts_pre_contact_lead,
            shorts_hook_callout,
        } => tournament::run_tournament_cli(&tournament::TournamentCliArgs {
            config,
            out_dir,
            voice_bank,
            bgm,
            bgm_db,
            sfx_db,
            announcer_db,
            loudnorm: !no_loudnorm,
            resume,
            max_ticks,
            ultimate_mode: ultimate_mode.map(UltimateModeArg::into_ultimate_mode),
            physics: physics.map(PhysicsArg::into_physics_profile),
            arena: arena.map(ArenaArg::into_arena_preset),
            scene_frames,
            export_shorts,
            post_ko_secs,
            shorts_post_ko_secs,
            shorts_pre_contact_lead,
            shorts_hook_callout,
        }),
        Commands::Raid {
            config,
            out_dir,
            voice_bank,
            bgm,
            bgm_db,
            sfx_db,
            announcer_db,
            no_loudnorm,
            resume,
            max_ticks,
            ultimate_mode,
            physics,
            arena,
            scene_frames,
            export_shorts,
            post_ko_secs,
            shorts_post_ko_secs,
            shorts_pre_contact_lead,
            shorts_hook_callout,
        } => raid::run_raid_cli(&raid::RaidCliArgs {
            config,
            out_dir,
            voice_bank,
            bgm,
            bgm_db,
            sfx_db,
            announcer_db,
            loudnorm: !no_loudnorm,
            resume,
            max_ticks,
            ultimate_mode: ultimate_mode.map(UltimateModeArg::into_ultimate_mode),
            physics: physics.map(PhysicsArg::into_physics_profile),
            arena: arena.map(ArenaArg::into_arena_preset),
            scene_frames,
            export_shorts,
            post_ko_secs,
            shorts_post_ko_secs,
            shorts_pre_contact_lead,
            shorts_hook_callout,
        }),
    }
}

fn run_sfx_preview(out_path: &Path, seed: u64) -> Result<()> {
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).with_context(|| {
            format!(
                "failed to create output directory for {}",
                out_path.display()
            )
        })?;
    }
    let started = Instant::now();
    let preview = render_sfx_preview(seed);
    preview
        .track
        .write_wav(out_path)
        .with_context(|| format!("failed to write SFX preview to {}", out_path.display()))?;
    for cue in &preview.cues {
        println!("{:>6.2}s  {}", cue.start_secs, cue.label);
    }
    #[allow(clippy::cast_precision_loss)]
    let duration = preview.track.total_sample_frames() as f64 / 48_000.0;
    println!(
        "SFX_PREVIEW out={} seed={} cues={} duration={:.2}s elapsed={:.2}s",
        out_path.display(),
        seed,
        preview.cues.len(),
        duration,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

fn print_starter_weapons() {
    println!(
        "{:<20} | {:<18} | {:<6} | {:<18} | {:<20}",
        "ID", "NAME", "CLASS", "PASSIVE", "ULTIMATE"
    );
    println!("{}", "-".repeat(94));
    for weapon in starter_weapon_catalog() {
        let class = match weapon.archetype {
            WeaponArchetype::Bow | WeaponArchetype::Wand => "Ranged",
            _ => "Melee",
        };
        let passive = weapon.passive.as_ref().map_or("-", |p| p.name.as_str());
        let ultimate = weapon.ultimate.as_ref().map_or("-", |u| u.name.as_str());
        println!(
            "{:<20} | {:<18} | {:<6} | {:<18} | {:<20}",
            weapon.id, weapon.display_name, class, passive, ultimate
        );
    }
}

fn resolve_match_config(
    match_path: Option<&Path>,
    left: Option<&str>,
    right: Option<&str>,
    seed: u64,
    arena_override: Option<ArenaArg>,
) -> Result<(MatchConfig, String)> {
    match (match_path, left, right) {
        (None, Some(l), Some(r)) => {
            let preset =
                arena_override.map_or_else(ArenaPreset::default, ArenaArg::into_arena_preset);
            let cfg = build_duel_match_with_arena(seed, l, r, preset)
                .with_context(|| format!("failed to build duel `{l}` vs `{r}`"))?;
            Ok((cfg, format!("{l}_vs_{r}")))
        }
        (Some(path), None, None) => {
            let mut cfg = load_match_config(path)?;
            if let Some(arg) = arena_override {
                let both_melee = cfg
                    .contestants
                    .iter()
                    .all(|c| !c.weapon.archetype.is_ranged());
                cfg.arena = arena_for_preset(arg.into_arena_preset(), both_melee);
            }
            Ok((cfg, path.display().to_string()))
        }
        (Some(_), Some(_), _) | (Some(_), _, Some(_)) => {
            bail!("cannot combine `--match` with `--left`/`--right`")
        }
        (None, Some(_), None) | (None, None, Some(_)) => {
            bail!("both `--left` and `--right` must be specified together")
        }
        (None, None, None) => {
            bail!("specify either `--match <path>` or both `--left <id> --right <id>`")
        }
    }
}

fn arena_summary_label(arena: &ArenaConfig) -> &str {
    for node in &arena.nodes {
        match node.prefab {
            PrefabKind::ChamferedSquare { .. } => return ArenaPreset::ChamferedSquare.as_str(),
            PrefabKind::ColosseumRing { .. } => return ArenaPreset::Decagon.as_str(),
            PrefabKind::StoneSpawnPit { .. } | PrefabKind::RotatingIronCog { .. } => {}
        }
    }
    arena.id.as_str()
}

fn run_schema_export(out_dir: &Path) -> Result<()> {
    fs::create_dir_all(out_dir).with_context(|| {
        format!(
            "failed to create schema output directory {}",
            out_dir.display()
        )
    })?;

    let schemas = [
        ("arena_config.schema.json", arena_config_schema()),
        ("weapon_config.schema.json", weapon_config_schema()),
        ("match_config.schema.json", match_config_schema()),
        ("tournament_config.schema.json", tournament_config_schema()),
        ("boss_raid_config.schema.json", boss_raid_config_schema()),
    ];

    for (filename, schema) in schemas {
        let dest = out_dir.join(filename);
        let serialized = serde_json::to_string_pretty(&schema)
            .with_context(|| format!("failed to serialize {filename}"))?;
        fs::write(&dest, serialized)
            .with_context(|| format!("failed to write {}", dest.display()))?;
        println!("wrote {}", dest.display());
    }

    Ok(())
}

fn run_validate(match_path: &Path) -> Result<()> {
    let config = load_match_config(match_path)?;
    let compiled = validate_match_config(&config)
        .with_context(|| format!("validation failed for {}", match_path.display()))?;

    let script_count = config
        .contestants
        .iter()
        .filter(|c| c.weapon.script_source.is_some())
        .count();
    let default_render = RenderConfig::new(AspectRatio::Widescreen16x9);
    let (width, height) = default_render.dimensions();
    println!(
        "VALID match `{}` (prefabs={}, contestants={}, scripts={}, seed={}, render_target={}x{}@{}fps)",
        compiled.arena_id,
        compiled.prefabs.len(),
        config.contestants.len(),
        script_count,
        config.seed,
        width,
        height,
        default_render.fps
    );
    Ok(())
}

fn run_hunt(args: &HuntCliArgs) -> Result<()> {
    if args.top_k == 0 {
        bail!("--top must be at least 1");
    }

    let (mut config, source_label) = resolve_match_config(
        args.match_path.as_deref(),
        args.left.as_deref(),
        args.right.as_deref(),
        args.start_seed.unwrap_or(48_209),
        args.arena,
    )?;
    if let Some(toggle) = args.ultimates {
        config.rules.ultimates_enabled = toggle.as_bool();
    }
    if let Some(mode) = args.ultimate_mode {
        config.rules.ultimate_mode = mode.into_ultimate_mode();
    }
    if let Some(physics) = args.physics {
        config.physics = physics.into_physics_profile();
    }
    let resolved_start = args.start_seed.unwrap_or(config.seed);
    let resolved_max_ticks = args
        .max_ticks
        .unwrap_or_else(|| default_max_ticks(config.max_duration_secs));

    let hunt_cfg = HuntConfig {
        start_seed: resolved_start,
        seed_count: args.seed_count,
        max_ticks: resolved_max_ticks,
        top_k: args.top_k,
        min_duration_secs: args.min_duration,
        max_duration_secs: args.max_duration,
    };

    let started = Instant::now();
    let report = hunt_seeds(&config, &hunt_cfg)
        .with_context(|| format!("seed hunt failed for {source_label}"))?;
    let elapsed = started.elapsed();

    let end_seed = resolved_start.saturating_add(u64::from(args.seed_count.saturating_sub(1)));
    println!(
        "HUNT arena=`{}` arena_preset={} seeds={} range={}..={} max_ticks={} target={:.1}..={:.1}s ultimates={} physics={} elapsed={:.2}s",
        report.arena_id,
        arena_summary_label(&config.arena),
        report.seed_count,
        report.start_seed,
        end_seed,
        report.max_ticks,
        hunt_cfg.min_duration_secs,
        hunt_cfg.max_duration_secs,
        if config.rules.ultimates_enabled {
            "on"
        } else {
            "off"
        },
        config.physics,
        elapsed.as_secs_f64()
    );
    print_hunt_table(&report, args.top_k);

    if let Some(dest) = args.out.as_deref() {
        if let Some(parent) = dest.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create output directory for {}", dest.display())
            })?;
        }
        let serialized = serde_json::to_string_pretty(&report)
            .context("failed to serialize HuntReport to JSON")?;
        fs::write(dest, serialized)
            .with_context(|| format!("failed to write hunt report to {}", dest.display()))?;
        println!("wrote {}", dest.display());
    }

    Ok(())
}

fn print_hunt_table(report: &HuntReport, top_k: usize) {
    println!(
        "{:<4} | {:<10} | {:>6} | {:<20} | {:<16} | {:>6} | {:>5} | {:>5} | {:>5} | {:>4} | {:>3} | {:<12}",
        "RANK",
        "SEED",
        "SCORE",
        "CLASS",
        "WINNER",
        "TIME",
        "1ST",
        "HP%",
        "PARRY",
        "HIT",
        "ULT",
        "HASH"
    );
    println!("{}", "-".repeat(122));

    for (idx, seed_report) in report.top_reports(top_k).iter().enumerate() {
        let winner = seed_report.winner_id.as_deref().unwrap_or("-");
        let first_contact = seed_report
            .first_contact_secs
            .map_or_else(|| "-".to_owned(), |t| format!("{t:.1}s"));
        let hash_prefix = seed_report
            .final_state_hash
            .get(..12)
            .unwrap_or(&seed_report.final_state_hash);
        println!(
            "{:<4} | {:<10} | {:>6.2} | {:<20} | {:<16} | {:>5.1}s | {:>5} | {:>4.0}% | {:>5} | {:>4} | {:>3} | {:<12}",
            idx + 1,
            seed_report.seed,
            seed_report.clutch_score,
            seed_report.classification.label(),
            winner,
            seed_report.duration_secs,
            first_contact,
            seed_report.winner_hp_ratio * 100.0,
            seed_report.total_parries,
            seed_report.total_impacts,
            seed_report.ultimate_activations,
            hash_prefix
        );
    }
}

struct RenderArgs {
    match_path: Option<PathBuf>,
    left: Option<String>,
    right: Option<String>,
    seed: u64,
    out: PathBuf,
    capture_dir: Option<PathBuf>,
    aspect: String,
    max_ticks: Option<u64>,
    enable_audio: bool,
    voice_bank: Option<PathBuf>,
    bgm: Option<PathBuf>,
    bgm_volume: Option<f32>,
    bgm_start: f32,
    bgm_db: f32,
    sfx_db: f32,
    announcer_db: f32,
    loudnorm: bool,
    ultimates: Option<ToggleArg>,
    ultimate_mode: Option<UltimateModeArg>,
    physics: Option<PhysicsArg>,
    arena: Option<ArenaArg>,
    theme: Option<ThemeArg>,
    pre_contact_lead: Option<f32>,
    hook_callout: Option<String>,
    post_ko_secs: Option<f32>,
    intro_announcer: IntroAnnouncerArg,
}

fn run_render(args: &RenderArgs) -> Result<()> {
    let aspect = AspectRatio::parse_str(&args.aspect)
        .with_context(|| format!("invalid --aspect argument `{}`", args.aspect))?;
    let theme = args.theme.map_or_else(
        || RenderTheme::default_for_aspect(aspect),
        ThemeArg::into_render_theme,
    );
    let (mut config, source_label) = resolve_match_config(
        args.match_path.as_deref(),
        args.left.as_deref(),
        args.right.as_deref(),
        args.seed,
        args.arena,
    )?;
    if let Some(toggle) = args.ultimates {
        config.rules.ultimates_enabled = toggle.as_bool();
    }
    if let Some(mode) = args.ultimate_mode {
        config.rules.ultimate_mode = mode.into_ultimate_mode();
    }
    if let Some(physics) = args.physics {
        config.physics = physics.into_physics_profile();
    }

    let options = ExportOptions {
        aspect,
        theme,
        max_ticks: args.max_ticks,
        post_ko_ticks: DEFAULT_POST_KO_TICKS,
        enable_audio: args.enable_audio,
        voice_bank_dir: args.voice_bank.clone(),
        bgm_path: args.bgm.clone(),
        bgm_volume: args.bgm_volume,
        bgm_start_secs: args.bgm_start,
        bgm_db: args.bgm_db,
        sfx_db: args.sfx_db,
        announcer_db: args.announcer_db,
        loudnorm: args.loudnorm,
        pre_contact_lead_secs: args.pre_contact_lead,
        hook_callout: args.hook_callout.clone(),
        post_ko_secs: args.post_ko_secs,
        intro_announcer: args.intro_announcer.into_match_intro_announcer(),
        ..ExportOptions::new(aspect, args.out.clone())
    };

    let started = Instant::now();
    let mut capture = args.capture_dir.as_deref().and_then(|dir| {
        match capture::CaptureSink::create_production(dir, &config, args.seed, &options) {
            Ok(sink) => Some(sink),
            Err(err) => {
                eprintln!("CAPTURE FAILED dir={} error={err}", dir.display());
                None
            }
        }
    });
    let result = if let Some(observer) = capture.as_mut() {
        export_match_to_mp4_observed(&config, args.seed, &options, observer)
    } else {
        export_match_to_mp4(&config, args.seed, &options)
    };
    if let Some(observer) = capture.as_mut() {
        observer.finish(result.as_ref());
    }
    let summary = result.with_context(|| format!("render failed for {source_label}"))?;
    let elapsed = started.elapsed();

    let winner = summary.winner_id.as_deref().unwrap_or("-");
    println!(
        "RENDERED out={} seed={} resolution={}x{}@60fps frames={} start_tick={} duration={:.2}s winner={} audio={} ultimates={} physics={} arena={} hash={} elapsed={:.2}s",
        summary.out_path.display(),
        summary.seed,
        summary.width,
        summary.height,
        summary.total_frames,
        summary.start_tick,
        summary.duration_secs,
        winner,
        if summary.audio_enabled { "on" } else { "off" },
        if config.rules.ultimates_enabled {
            "on"
        } else {
            "off"
        },
        config.physics,
        arena_summary_label(&config.arena),
        summary.final_state_hash,
        elapsed.as_secs_f64()
    );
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

fn load_match_config(match_path: &Path) -> Result<MatchConfig> {
    let raw = fs::read_to_string(match_path)
        .with_context(|| format!("failed to read match file {}", match_path.display()))?;
    let mut config: MatchConfig = serde_json::from_str(&raw).with_context(|| {
        format!(
            "failed to parse MatchConfig JSON in {}",
            match_path.display()
        )
    })?;
    hydrate_weapon_scripts(match_path, &mut config)?;
    Ok(config)
}

fn hydrate_weapon_scripts(match_path: &Path, config: &mut MatchConfig) -> Result<()> {
    for contestant in &mut config.contestants {
        if contestant.weapon.script_source.is_none()
            && let Some(script_path) = &contestant.weapon.script_path
        {
            let resolved = resolve_config_asset(match_path, Path::new(script_path))?;
            let source = fs::read_to_string(&resolved).with_context(|| {
                format!(
                    "failed to read Rhai script `{}` for weapon `{}`",
                    resolved.display(),
                    contestant.weapon.id
                )
            })?;
            contestant.weapon.script_source = Some(source);
        }
    }
    Ok(())
}

/// Resolves local preset files first, then assets rooted at a containing workspace.
fn resolve_config_asset(config: &Path, asset: &Path) -> Result<PathBuf> {
    if asset.is_absolute() {
        return Ok(asset.to_owned());
    }
    let absolute = std::path::absolute(config)?;
    let parent = absolute
        .parent()
        .context("configuration has no parent directory")?;
    let local = parent.join(asset);
    if local.try_exists()? {
        return Ok(local);
    }
    for ancestor in parent.ancestors().skip(1) {
        if ancestor.join("Cargo.toml").is_file() || ancestor.join("assets").is_dir() {
            let candidate = ancestor.join(asset);
            if candidate.try_exists()? {
                return Ok(candidate);
            }
        }
    }
    Ok(local)
}
