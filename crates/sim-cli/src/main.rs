//! Phase 1 CLI entry point for schema export, match validation, and headless Seed Hunter.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use sim_core::{
    FIXED_DT, HuntConfig, MatchConfig, WeaponArchetype, arena_config_schema, build_duel_match,
    hunt_seeds, match_config_schema, starter_weapon_catalog, validate_match_config,
    weapon_config_schema,
};
use sim_render::{
    AspectRatio, DEFAULT_BGM_VOLUME, DEFAULT_POST_KO_TICKS, ExportOptions, RenderConfig,
    export_match_to_mp4, render_sfx_preview,
};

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

#[derive(Debug, Subcommand)]
enum Commands {
    /// List all 8 starter weapon IDs, display names, passives, and ultimates.
    Weapons,
    /// Export AI-ready JSON Schema files for `ArenaConfig`, `WeaponConfig`, and `MatchConfig`.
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
    Hunt {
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
        /// Number of top-ranked seeds to display (`>= 1`).
        #[arg(long = "top", default_value_t = 5)]
        top_k: usize,
        /// Optional path to write the complete sorted `HuntReport` JSON.
        #[arg(long = "out")]
        out: Option<PathBuf>,
        /// Optional override for `MatchRules.ultimates_enabled` (`on` or `off`).
        #[arg(long = "ultimates", value_enum)]
        ultimates: Option<ToggleArg>,
    },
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
        /// Target aspect ratio (`16:9` for 1920x1080 or `9:16` for 1080x1920 Shorts).
        #[arg(long = "aspect", default_value = "16:9")]
        aspect: String,
        /// Optional maximum simulation ticks before forcing stop (defaults to `max_duration_secs * 60`).
        #[arg(long = "max-ticks")]
        max_ticks: Option<u64>,
        /// Disable deterministic synthesized SFX audio muxing.
        #[arg(long = "no-audio", default_value_t = false)]
        no_audio: bool,
        /// Optional background music file (`.mp3`, `.wav`, `.flac`, `.ogg`) mixed via FFmpeg.
        #[arg(long = "bgm")]
        bgm: Option<PathBuf>,
        /// Background music volume multiplier in `0.0..=1.0` (default `0.25`).
        #[arg(long = "bgm-volume", default_value_t = DEFAULT_BGM_VOLUME, allow_hyphen_values = true)]
        bgm_volume: f32,
        /// Optional override for `MatchRules.ultimates_enabled` (`on` or `off`).
        #[arg(long = "ultimates", value_enum)]
        ultimates: Option<ToggleArg>,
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
}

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
        Commands::Weapons => {
            print_starter_weapons();
            Ok(())
        }
        Commands::Schema { out } => run_schema_export(&out),
        Commands::Validate { match_path } => run_validate(&match_path),
        Commands::Hunt {
            match_path,
            left,
            right,
            seed_count,
            start_seed,
            max_ticks,
            top_k,
            out,
            ultimates,
        } => run_hunt(
            match_path.as_deref(),
            left.as_deref(),
            right.as_deref(),
            seed_count,
            start_seed,
            max_ticks,
            top_k,
            out.as_deref(),
            ultimates,
        ),
        Commands::Render {
            match_path,
            left,
            right,
            seed,
            out,
            aspect,
            max_ticks,
            no_audio,
            bgm,
            bgm_volume,
            ultimates,
        } => run_render(
            match_path.as_deref(),
            left.as_deref(),
            right.as_deref(),
            seed,
            &out,
            &aspect,
            max_ticks,
            !no_audio,
            bgm.as_deref(),
            bgm_volume,
            ultimates,
        ),
        Commands::SfxPreview { out, seed } => run_sfx_preview(&out, seed),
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
) -> Result<(MatchConfig, String)> {
    match (match_path, left, right) {
        (None, Some(l), Some(r)) => {
            let cfg = build_duel_match(seed, l, r)
                .with_context(|| format!("failed to build duel `{l}` vs `{r}`"))?;
            Ok((cfg, format!("{l}_vs_{r}")))
        }
        (Some(path), None, None) => {
            let cfg = load_match_config(path)?;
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

#[allow(clippy::too_many_arguments)]
fn run_hunt(
    match_path: Option<&Path>,
    left: Option<&str>,
    right: Option<&str>,
    seed_count: u32,
    start_seed: Option<u64>,
    max_ticks: Option<u64>,
    top_k: usize,
    out_path: Option<&Path>,
    ultimates: Option<ToggleArg>,
) -> Result<()> {
    if top_k == 0 {
        bail!("--top must be at least 1");
    }

    let (mut config, source_label) =
        resolve_match_config(match_path, left, right, start_seed.unwrap_or(48_209))?;
    if let Some(toggle) = ultimates {
        config.rules.ultimates_enabled = toggle.as_bool();
    }
    let resolved_start = start_seed.unwrap_or(config.seed);
    let resolved_max_ticks =
        max_ticks.unwrap_or_else(|| default_max_ticks(config.max_duration_secs));

    let hunt_cfg = HuntConfig {
        start_seed: resolved_start,
        seed_count,
        max_ticks: resolved_max_ticks,
        top_k,
    };

    let started = Instant::now();
    let report = hunt_seeds(&config, &hunt_cfg)
        .with_context(|| format!("seed hunt failed for {source_label}"))?;
    let elapsed = started.elapsed();

    let end_seed = resolved_start.saturating_add(u64::from(seed_count.saturating_sub(1)));
    println!(
        "HUNT arena=`{}` seeds={} range={}..={} max_ticks={} ultimates={} elapsed={:.2}s",
        report.arena_id,
        report.seed_count,
        report.start_seed,
        end_seed,
        report.max_ticks,
        if config.rules.ultimates_enabled {
            "on"
        } else {
            "off"
        },
        elapsed.as_secs_f64()
    );
    println!(
        "{:<4} | {:<10} | {:>6} | {:<20} | {:<16} | {:>6} | {:>5} | {:>5} | {:>4} | {:>3} | {:<12}",
        "RANK", "SEED", "SCORE", "CLASS", "WINNER", "TIME", "HP%", "PARRY", "HIT", "ULT", "HASH"
    );
    println!("{}", "-".repeat(114));

    for (idx, seed_report) in report.top_reports(top_k).iter().enumerate() {
        let winner = seed_report.winner_id.as_deref().unwrap_or("-");
        let hash_prefix = seed_report
            .final_state_hash
            .get(..12)
            .unwrap_or(&seed_report.final_state_hash);
        println!(
            "{:<4} | {:<10} | {:>6.2} | {:<20} | {:<16} | {:>5.1}s | {:>4.0}% | {:>5} | {:>4} | {:>3} | {:<12}",
            idx + 1,
            seed_report.seed,
            seed_report.clutch_score,
            seed_report.classification.label(),
            winner,
            seed_report.duration_secs,
            seed_report.winner_hp_ratio * 100.0,
            seed_report.total_parries,
            seed_report.total_impacts,
            seed_report.ultimate_activations,
            hash_prefix
        );
    }

    if let Some(dest) = out_path {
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

#[allow(clippy::too_many_arguments)]
fn run_render(
    match_path: Option<&Path>,
    left: Option<&str>,
    right: Option<&str>,
    seed: u64,
    out_path: &Path,
    aspect_str: &str,
    max_ticks: Option<u64>,
    enable_audio: bool,
    bgm_path: Option<&Path>,
    bgm_volume: f32,
    ultimates: Option<ToggleArg>,
) -> Result<()> {
    let aspect = AspectRatio::parse_str(aspect_str)
        .with_context(|| format!("invalid --aspect argument `{aspect_str}`"))?;
    let (mut config, source_label) = resolve_match_config(match_path, left, right, seed)?;
    if let Some(toggle) = ultimates {
        config.rules.ultimates_enabled = toggle.as_bool();
    }

    let options = ExportOptions {
        aspect,
        max_ticks,
        post_ko_ticks: DEFAULT_POST_KO_TICKS,
        enable_audio,
        bgm_path: bgm_path.map(Path::to_path_buf),
        bgm_volume,
        out_path: out_path.to_path_buf(),
    };

    let started = Instant::now();
    let summary = export_match_to_mp4(&config, seed, &options)
        .with_context(|| format!("render failed for {source_label}"))?;
    let elapsed = started.elapsed();

    let winner = summary.winner_id.as_deref().unwrap_or("-");
    println!(
        "RENDERED out={} seed={} resolution={}x{}@60fps frames={} duration={:.2}s winner={} audio={} ultimates={} elapsed={:.2}s",
        summary.out_path.display(),
        summary.seed,
        summary.width,
        summary.height,
        summary.total_frames,
        summary.duration_secs,
        winner,
        if summary.audio_enabled { "on" } else { "off" },
        if config.rules.ultimates_enabled {
            "on"
        } else {
            "off"
        },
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
    let base_dir = match_path.parent().unwrap_or_else(|| Path::new("."));
    for contestant in &mut config.contestants {
        if contestant.weapon.script_source.is_none()
            && let Some(script_path) = &contestant.weapon.script_path
        {
            let candidate = Path::new(script_path);
            let resolved = if candidate.is_absolute() || candidate.exists() {
                candidate.to_path_buf()
            } else {
                base_dir.join(candidate)
            };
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
