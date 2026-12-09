//! Phase 1 CLI entry point for schema export and match blueprint validation.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use sim_core::{
    MatchConfig, arena_config_schema, match_config_schema, validate_match_config,
    weapon_config_schema,
};
use sim_render::{AspectRatio, RenderConfig};

/// Rust 2D Physics AI Studio — Phase 1 CLI.
#[derive(Debug, Parser)]
#[command(
    name = "sim-cli",
    version,
    about = "Deterministic 2D Physics AI Studio CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Export AI-ready JSON Schema files for `ArenaConfig`, `WeaponConfig`, and `MatchConfig`.
    Schema {
        /// Output directory where `.schema.json` files will be written.
        #[arg(long)]
        out: PathBuf,
    },
    /// Validate a JSON match blueprint (`ArenaConfig` prefabs, ports, overlaps, and contestants).
    Validate {
        /// Path to the JSON `MatchConfig` file to validate.
        #[arg(long = "match")]
        match_path: PathBuf,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Schema { out } => run_schema_export(&out),
        Commands::Validate { match_path } => run_validate(&match_path),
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
    let raw = fs::read_to_string(match_path)
        .with_context(|| format!("failed to read match file {}", match_path.display()))?;
    let config: MatchConfig = serde_json::from_str(&raw).with_context(|| {
        format!(
            "failed to parse MatchConfig JSON in {}",
            match_path.display()
        )
    })?;
    let compiled = validate_match_config(&config)
        .with_context(|| format!("validation failed for {}", match_path.display()))?;

    let default_render = RenderConfig::new(AspectRatio::Widescreen16x9);
    let (width, height) = default_render.dimensions();
    println!(
        "VALID match `{}` (prefabs={}, contestants={}, seed={}, render_target={}x{}@{}fps)",
        compiled.arena_id,
        compiled.prefabs.len(),
        config.contestants.len(),
        config.seed,
        width,
        height,
        default_render.fps
    );
    Ok(())
}
