//! Signature SFX Lab (`sim-cli sfx-preview`): legacy demo reel, 14-recipe component inspection,
//! occurrence-based production audio observation, pre-master bus stems, and M7.0B AV sync.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::{Args, ValueEnum};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sim_render::audio_diag::{
    AudioBusKind, AudioEventDetail, AudioMixObserver, EmittedVoiceDetail, EventAudioOutcome,
    SynthesizedComponent, VoiceOrigin, encode_pcm_f32_wav_bytes, encode_pcm_s16_wav_bytes,
    wav_data_chunk_range,
};
use sim_render::capture::MasteredSfxRoute;
use sim_render::procedural_sfx::{
    MASTER_CEILING, MasterBus, SfxKind, SfxParams, synthesize_with_components,
};
use sim_render::{
    AUDIO_SAMPLE_RATE, ProbedSyncedMp4, ProbedVideoStream, SAMPLES_PER_TICK,
    mux_video_copy_with_audio_wav, prepare_audio_diagnostic, probe_silent_video_integrity,
    render_sfx_preview,
};

use crate::vfx_preview::{
    DEFAULT_POST_FRAMES, DEFAULT_PRE_FRAMES, MANIFEST_RESERVE_BYTES, MAX_TIMELINE_BYTES,
    MAX_TIMELINE_RECORDS, Occurrence, PreviewPublisher, ReplayVerifier, SIDECAR_QUOTA_BYTES,
    capture_aspect, display_clean_path, hash_file, probe_ffmpeg_version, probe_runtime_git,
    records, resolve_occurrence, source_options,
};

const AUDIO_PREVIEW_SCHEMA_VERSION: u64 = 1;
const MAX_AUDIO_ONLY_FRAMES: u64 = 600;
const MAX_SYNC_AV_FRAMES: u64 = 300;
const MAX_EMITTED_VOICE_FILES: usize = 32;
const MAX_COMPONENT_FILES: usize = 32;
/// Audition ceiling matching `-1.0 dBFS` (`MASTER_CEILING`) so diagnostic AAC never clips.
const AUDITION_SAFE_PEAK: f32 = MASTER_CEILING;
/// Maximum allowed legitimate AAC priming + trailing packet padding delta before flagging.
const AAC_LEGITIMATE_DURATION_PAD_SECS: f64 = 0.065;
/// Maximum acceptable video packet PTS jitter away from 60 FPS (`1/60 s`).
const VIDEO_PTS_TOLERANCE_SECS: f64 = 0.002;

/// Additive CLI options for `sim-cli sfx-preview`.
///
/// When neither `--recipe` nor `--capture` is supplied, preserves the exact legacy 19-cue demo
/// reel (`--out sfx_preview.wav --seed 48209`).
#[derive(Debug, Args)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct SfxPreviewArgs {
    /// Legacy demo reel destination `.wav` file path (only valid in legacy mode).
    #[arg(long = "out")]
    pub out: Option<PathBuf>,
    /// Deterministic seed driving micro-variation (legacy reel and `--recipe` mode).
    #[arg(long = "seed", default_value_t = 48_209)]
    pub seed: u64,

    /// Individual procedural recipe slug (or `"all"` for the 14-recipe catalog).
    #[arg(long = "recipe", conflicts_with = "capture")]
    pub recipe: Option<String>,
    /// Completed `capture_schema_version: 1` directory for occurrence-based audio inspection.
    #[arg(long = "capture", conflicts_with = "recipe")]
    pub capture: Option<PathBuf>,
    /// Exclusive destination directory for structured recipe/occurrence diagnostic packages.
    #[arg(long = "out-dir")]
    pub out_dir: Option<PathBuf>,

    /// Recipe base pitch multiplier (`0.5..=2.0`, default `1.0`).
    #[arg(long = "pitch", default_value_t = 1.0)]
    pub pitch: f32,
    /// Recipe intensity parameter (`0.0..=1.0`, default `0.0`).
    #[arg(long = "intensity", default_value_t = 0.0)]
    pub intensity: f32,
    /// Recipe audition gain (`> 0.0..=4.0`, default `1.0`).
    #[arg(long = "gain", default_value_t = 1.0)]
    pub gain: f32,
    /// Recipe stereo pan (`-1.0..=1.0`, default `0.0`).
    #[arg(long = "pan", default_value_t = 0.0, allow_hyphen_values = true)]
    pub pan: f32,
    /// Export a separate mastered stereo audition WAV in `--recipe` mode (labeled diagnostic rerender).
    #[arg(long = "emit-mastered-audition", default_value_t = false)]
    pub emit_mastered_audition: bool,

    /// Fighter identity in the production match (`--capture` mode).
    #[arg(long = "runner-id")]
    pub runner_id: Option<String>,
    /// One-based activation ordinal for `--runner-id` (`--capture` mode).
    #[arg(long = "activation-ordinal")]
    pub activation_ordinal: Option<u64>,
    /// Assert expected serialized `SignatureKind` (`--capture` mode).
    #[arg(long = "expect-kind")]
    pub expect_kind: Option<String>,
    /// Assert expected activation `simulation_tick` (`--capture` mode).
    #[arg(long = "expect-tick")]
    pub expect_tick: Option<u64>,
    /// Audio isolation scope (`strict`, `runner-context`, or `match-context`).
    #[arg(long = "mode", value_enum, default_value_t = AudioPreviewMode::Strict)]
    pub mode: AudioPreviewMode,
    /// Output presentation frames retained before activation (default `15`).
    #[arg(long = "pre-frames", conflicts_with = "frames_global")]
    pub pre_frames: Option<u64>,
    /// Output presentation frames retained after observed cast end (default `30`).
    #[arg(long = "post-frames", conflicts_with = "frames_global")]
    pub post_frames: Option<u64>,
    /// Inclusive zero-based global presentation frame interval `START..END`.
    #[arg(long = "frames-global")]
    pub frames_global: Option<String>,
    /// Include runner `WallBounce`/`HazardHit` movement SFX in `runner-context` (default off).
    #[arg(long = "include-movement-sfx", default_value_t = false)]
    pub include_movement_sfx: bool,
    /// Exclude killer-associated `Eliminated` SFX from `runner-context` (default included).
    #[arg(long = "exclude-eliminations", default_value_t = false)]
    pub exclude_eliminations: bool,

    /// Export prioritized actual observed voice WAVs (max 32, IEEE Float32).
    #[arg(long = "emit-voices", default_value_t = false)]
    pub emit_voices: bool,
    /// Export actual pre-master bus, ducking envelope, and selected/complement stems (IEEE Float32).
    #[arg(long = "emit-stems", default_value_t = false)]
    pub emit_stems: bool,
    /// Export genuine additive internal synthesis components (max 32, IEEE Float32).
    #[arg(long = "emit-components", default_value_t = false)]
    pub emit_components: bool,
    /// Existing M7.0B VFX preview directory for read-only `-c:v copy` audiovisual sync.
    #[arg(long = "sync-vfx-dir")]
    pub sync_vfx_dir: Option<PathBuf>,
}

/// Occurrence audio isolation scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum AudioPreviewMode {
    Strict,
    RunnerContext,
    MatchContext,
}

impl AudioPreviewMode {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::RunnerContext => "runner-context",
            Self::MatchContext => "match-context",
        }
    }
}

/// Entry point for `sim-cli sfx-preview`.
pub(crate) fn run(args: &SfxPreviewArgs) -> Result<()> {
    if args.recipe.is_none() && args.capture.is_none() {
        ensure_legacy_args_only(args)?;
        let out = args
            .out
            .clone()
            .unwrap_or_else(|| PathBuf::from("sfx_preview.wav"));
        return run_legacy_sfx_preview(&out, args.seed);
    }
    ensure!(
        args.out.is_none(),
        "`--out` is only valid in legacy demo reel mode; use `--out-dir` for diagnostic packages"
    );
    if let Some(recipe_arg) = &args.recipe {
        return run_recipe_mode(args, recipe_arg);
    }
    run_occurrence_mode(args)
}

fn ensure_legacy_args_only(args: &SfxPreviewArgs) -> Result<()> {
    ensure!(
        args.out_dir.is_none()
            && args.runner_id.is_none()
            && args.activation_ordinal.is_none()
            && args.expect_kind.is_none()
            && args.expect_tick.is_none()
            && args.pre_frames.is_none()
            && args.post_frames.is_none()
            && args.frames_global.is_none()
            && args.sync_vfx_dir.is_none()
            && !args.emit_voices
            && !args.emit_stems
            && !args.emit_components
            && !args.emit_mastered_audition
            && !args.include_movement_sfx
            && !args.exclude_eliminations
            && args.mode == AudioPreviewMode::Strict,
        "diagnostic flags require either `--recipe <SLUG|all>` or `--capture <DIR>`"
    );
    Ok(())
}

fn run_legacy_sfx_preview(out_path: &Path, seed: u64) -> Result<()> {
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

fn normalize_path_key(path: &Path) -> String {
    let cleaned = display_clean_path(path);
    #[cfg(windows)]
    {
        cleaned.replace('/', "\\").to_ascii_lowercase()
    }
    #[cfg(not(windows))]
    {
        cleaned
    }
}

fn ensure_safe_exclusive_out_dir(out_dir: &Path, extra_protected: &[&Path]) -> Result<()> {
    ensure!(
        !out_dir.as_os_str().is_empty(),
        "--out-dir must not be empty"
    );
    ensure!(
        fs::symlink_metadata(out_dir).is_err(),
        "output directory already exists (exclusive creation required): {}",
        out_dir.display()
    );
    let parent = out_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let canon_parent = fs::canonicalize(parent).with_context(|| {
        format!(
            "audio preview output parent directory must exist: {}",
            parent.display()
        )
    })?;
    let parent_key = normalize_path_key(&canon_parent);
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let default_protected = [
        workspace.join("out/av-lab/baseline"),
        workspace.join("out/av-lab/m7.0a.4"),
        workspace.join("out/vfx-preview-demo/m7.0b"),
    ];
    for protected in default_protected
        .iter()
        .map(PathBuf::as_path)
        .chain(extra_protected.iter().copied())
    {
        if let Ok(canon_protected) = fs::canonicalize(protected) {
            let prot_key = normalize_path_key(&canon_protected);
            ensure!(
                parent_key != prot_key
                    && !parent_key.starts_with(&format!("{prot_key}\\"))
                    && !parent_key.starts_with(&format!("{prot_key}/")),
                "output directory cannot be placed inside protected path: {}",
                display_clean_path(&canon_protected)
            );
        }
    }
    fs::create_dir(out_dir)
        .with_context(|| format!("create exclusive audio preview dir {}", out_dir.display()))?;
    Ok(())
}

fn sha256_bytes(bytes: &[u8]) -> String {
    crate::render_cache::hex(&Sha256::digest(bytes))
}

fn wav_hashes_and_stats(wav_bytes: &[u8]) -> Result<(String, String, usize)> {
    let sha_file = sha256_bytes(wav_bytes);
    let (offset, len) = wav_data_chunk_range(wav_bytes)
        .map_err(|err| anyhow::anyhow!("invalid WAV data chunk: {err}"))?;
    let payload = wav_bytes
        .get(offset..offset + len)
        .context("WAV data chunk out of bounds")?;
    let sha_pcm = sha256_bytes(payload);
    Ok((sha_file, sha_pcm, len))
}

fn peak_abs(samples: &[f32]) -> f32 {
    samples
        .iter()
        .copied()
        .filter(|s| s.is_finite())
        .map(f32::abs)
        .fold(0.0_f32, f32::max)
}

#[derive(Debug, Clone, Copy)]
struct ReconstructionError {
    max_abs: f32,
    max_rel: f32,
    rms: f64,
}

fn compare_buffers(actual: &[f32], reconstructed: &[f32]) -> ReconstructionError {
    let mut max_abs = 0.0_f32;
    let mut peak_reference = 0.0_f32;
    let mut sq_sum = 0.0_f64;
    let count = actual.len().min(reconstructed.len());
    for (&a, &r) in actual.iter().zip(reconstructed.iter()) {
        let diff = (a - r).abs();
        max_abs = max_abs.max(diff);
        peak_reference = peak_reference.max(a.abs());
        sq_sum += f64::from(diff) * f64::from(diff);
    }
    let max_rel = if peak_reference > 1e-12 {
        max_abs / peak_reference
    } else {
        0.0
    };
    #[allow(clippy::cast_precision_loss)]
    let rms = if count > 0 {
        (sq_sum / count as f64).sqrt()
    } else {
        0.0
    };
    ReconstructionError {
        max_abs,
        max_rel,
        rms,
    }
}

fn current_tool_provenance(workspace: &Path, include_ffmpeg: bool) -> Result<Value> {
    let executable = std::env::current_exe().context("resolve current executable")?;
    let executable_sha256 = hash_file(&executable)?;
    let (runtime_git_commit, runtime_git_dirty) = probe_runtime_git(workspace);
    Ok(json!({
        "crate_version": env!("CARGO_PKG_VERSION"),
        "executable": display_clean_path(&executable),
        "executable_sha256": executable_sha256,
        "build_source_commit": option_env!("SIM_BUILD_GIT_COMMIT"),
        "runtime_git_commit": runtime_git_commit,
        "runtime_git_dirty": runtime_git_dirty,
        "ffmpeg_version": if include_ffmpeg { probe_ffmpeg_version() } else { None }
    }))
}

struct WavArtifactFlags {
    normalized: bool,
    gain_and_pan_applied: bool,
    ducking_applied: bool,
}

struct WavProvenanceFlags {
    nonlinear_master_applied: bool,
    is_diagnostic_rerender: bool,
    reconstructs_production_mix: bool,
}

struct WavArtifactSpec<'a> {
    rel_path: &'a str,
    provenance_class: &'a str,
    observation_boundary: u8,
    channels: u16,
    sample_format: &'a str,
    sample_frames: usize,
    peak_abs_f32: f32,
    dsp: WavArtifactFlags,
    provenance: WavProvenanceFlags,
}

fn wav_artifact_json(spec: &WavArtifactSpec<'_>, wav_bytes: &[u8]) -> Result<Value> {
    let (sha_file, sha_pcm, pcm_bytes) = wav_hashes_and_stats(wav_bytes)?;
    Ok(json!({
        "path": spec.rel_path,
        "audio_provenance_class": spec.provenance_class,
        "observation_boundary": spec.observation_boundary,
        "sample_rate": AUDIO_SAMPLE_RATE,
        "channels": spec.channels,
        "sample_format": spec.sample_format,
        "sample_frames": spec.sample_frames,
        "normalized": spec.dsp.normalized,
        "gain_and_pan_applied": spec.dsp.gain_and_pan_applied,
        "ducking_applied": spec.dsp.ducking_applied,
        "nonlinear_master_applied": spec.provenance.nonlinear_master_applied,
        "is_diagnostic_rerender": spec.provenance.is_diagnostic_rerender,
        "reconstructs_production_mix": spec.provenance.reconstructs_production_mix,
        "peak_abs_f32": spec.peak_abs_f32,
        "bytes": wav_bytes.len(),
        "pcm_bytes": pcm_bytes,
        "sha256_file": sha_file,
        "sha256_pcm": sha_pcm
    }))
}

fn validate_recipe_args(args: &SfxPreviewArgs) -> Result<()> {
    ensure!(
        args.out_dir.is_some(),
        "`--recipe` mode requires `--out-dir <NEW_EXCLUSIVE_DIR>`"
    );
    ensure!(
        args.runner_id.is_none()
            && args.activation_ordinal.is_none()
            && args.expect_kind.is_none()
            && args.expect_tick.is_none()
            && args.pre_frames.is_none()
            && args.post_frames.is_none()
            && args.frames_global.is_none()
            && args.sync_vfx_dir.is_none()
            && !args.emit_voices
            && !args.emit_stems,
        "occurrence-only flags cannot be combined with `--recipe`"
    );
    ensure!(
        args.pitch.is_finite() && (0.5..=2.0).contains(&args.pitch),
        "--pitch must be finite within 0.5..=2.0"
    );
    ensure!(
        args.intensity.is_finite() && (0.0..=1.0).contains(&args.intensity),
        "--intensity must be finite within 0.0..=1.0"
    );
    ensure!(
        args.gain.is_finite() && args.gain > 0.0 && args.gain <= 4.0,
        "--gain must be finite within (0.0, 4.0]"
    );
    ensure!(
        args.pan.is_finite() && (-1.0..=1.0).contains(&args.pan),
        "--pan must be finite within -1.0..=1.0"
    );
    Ok(())
}

/// Deterministic priority order for the 14-recipe catalog so `UltimateTrigger` and primary
/// Signature combat recipes are always included inside the 32-component file cap.
const CATALOG_COMPONENT_PRIORITY: [SfxKind; 14] = [
    SfxKind::UltimateTrigger,
    SfxKind::SlashLight,
    SfxKind::HitHeavy,
    SfxKind::PierceThrust,
    SfxKind::BowRelease,
    SfxKind::MagicCast,
    SfxKind::ShieldBlock,
    SfxKind::Parry,
    SfxKind::ImpactPunch,
    SfxKind::MiniKo,
    SfxKind::KoFinish,
    SfxKind::WallClack,
    SfxKind::WallTap,
    SfxKind::HazardGrind,
];

#[allow(clippy::too_many_lines)]
fn run_recipe_mode(args: &SfxPreviewArgs, recipe_arg: &str) -> Result<()> {
    validate_recipe_args(args)?;
    let is_catalog = recipe_arg.trim().eq_ignore_ascii_case("all");
    let kinds: Vec<SfxKind> = if is_catalog {
        CATALOG_COMPONENT_PRIORITY.to_vec()
    } else {
        let kind = SfxKind::from_slug(recipe_arg).with_context(|| {
            let valid: Vec<&str> = SfxKind::ALL
                .iter()
                .chain(SfxKind::SIGNATURE_RECIPES.iter())
                .map(|k| k.slug())
                .collect();
            format!(
                "unknown recipe `{recipe_arg}` (expected `all` or one of: {})",
                valid.join(", ")
            )
        })?;
        vec![kind]
    };

    let out_dir = args.out_dir.as_ref().context("missing --out-dir")?;
    ensure_safe_exclusive_out_dir(out_dir, &[])?;
    let mut publisher = PreviewPublisher::new(
        out_dir.clone(),
        SIDECAR_QUOTA_BYTES,
        MANIFEST_RESERVE_BYTES,
        0,
    );
    let params = SfxParams {
        pitch: args.pitch,
        intensity: args.intensity,
    };
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let tool_meta = current_tool_provenance(&workspace, false)?;

    let mut recipes_json = Vec::new();
    let mut components_json = Vec::new();
    let mut omitted_components = Vec::new();
    let mut single_voice_json = Value::Null;
    let mut audition_json = Value::Null;

    let outcome = (|| -> Result<()> {
        if is_catalog {
            fs::create_dir(out_dir.join("recipes"))?;
        }
        if args.emit_components {
            fs::create_dir(out_dir.join("components"))?;
        }

        let mut comp_files_written = 0_usize;
        for kind in &kinds {
            let synth = synthesize_with_components(*kind, params, args.seed);
            let mut sum = vec![0.0_f32; synth.composite.len()];
            for comp in &synth.components {
                for (acc, &val) in sum.iter_mut().zip(&comp.samples) {
                    *acc += val;
                }
            }
            let recon = compare_buffers(&synth.composite, &sum);
            let wav_bytes = encode_pcm_f32_wav_bytes(1, &synth.composite)?;
            let rel = if is_catalog {
                format!("recipes/{}.wav", kind.slug())
            } else {
                String::from("recipe_voice.wav")
            };
            publisher.publish_sidecar(&rel, &wav_bytes, !is_catalog, !is_catalog)?;
            let mut art = wav_artifact_json(
                &WavArtifactSpec {
                    rel_path: &rel,
                    provenance_class: "isolated_diagnostic_pre_master",
                    observation_boundary: 2,
                    channels: 1,
                    sample_format: "pcm_f32le",
                    sample_frames: synth.composite.len(),
                    peak_abs_f32: peak_abs(&synth.composite),
                    dsp: WavArtifactFlags {
                        normalized: true,
                        gain_and_pan_applied: false,
                        ducking_applied: false,
                    },
                    provenance: WavProvenanceFlags {
                        nonlinear_master_applied: false,
                        is_diagnostic_rerender: false,
                        reconstructs_production_mix: false,
                    },
                },
                &wav_bytes,
            )?;
            if let Some(obj) = art.as_object_mut() {
                obj.insert(String::from("sfx_kind"), json!(kind.label()));
                obj.insert(String::from("slug"), json!(kind.slug()));
                obj.insert(String::from("seed"), json!(args.seed));
                obj.insert(
                    String::from("micro_variation"),
                    json!({
                        "pitch_mult": synth.variation.pitch_mult,
                        "gain_mult": synth.variation.gain_mult
                    }),
                );
                obj.insert(
                    String::from("output_gain_trim"),
                    json!(synth.output_gain_trim),
                );
                obj.insert(
                    String::from("component_names"),
                    json!(synth.components.iter().map(|c| c.name).collect::<Vec<_>>()),
                );
                obj.insert(
                    String::from("component_reconstruction_max_abs_err_f32"),
                    json!(recon.max_abs),
                );
                obj.insert(
                    String::from("component_reconstruction_max_rel_err_f32"),
                    json!(recon.max_rel),
                );
            }
            if !is_catalog {
                single_voice_json = art.clone();
            }
            recipes_json.push(art);

            if args.emit_components {
                for comp in &synth.components {
                    if comp_files_written >= MAX_COMPONENT_FILES {
                        omitted_components.push(json!({
                            "sfx_kind": kind.label(),
                            "slug": kind.slug(),
                            "component": comp.name,
                            "reason": format!("max component file limit reached ({MAX_COMPONENT_FILES})"),
                            "reproduce_command": format!(
                                "sim-cli sfx-preview --recipe {} --seed {} --pitch {} --intensity {} --emit-components --out-dir <NEW_DIR>",
                                kind.slug(),
                                args.seed,
                                args.pitch,
                                args.intensity
                            )
                        }));
                        continue;
                    }
                    let comp_rel = format!("components/{}_{}.wav", kind.slug(), comp.name);
                    let comp_wav = encode_pcm_f32_wav_bytes(1, &comp.samples)?;
                    publisher.publish_sidecar(&comp_rel, &comp_wav, false, false)?;
                    comp_files_written = comp_files_written.saturating_add(1);
                    let mut comp_art = wav_artifact_json(
                        &WavArtifactSpec {
                            rel_path: &comp_rel,
                            provenance_class: "isolated_diagnostic_pre_master",
                            observation_boundary: 1,
                            channels: 1,
                            sample_format: "pcm_f32le",
                            sample_frames: comp.samples.len(),
                            peak_abs_f32: peak_abs(&comp.samples),
                            dsp: WavArtifactFlags {
                                normalized: true,
                                gain_and_pan_applied: false,
                                ducking_applied: false,
                            },
                            provenance: WavProvenanceFlags {
                                nonlinear_master_applied: false,
                                is_diagnostic_rerender: false,
                                reconstructs_production_mix: false,
                            },
                        },
                        &comp_wav,
                    )?;
                    if let Some(obj) = comp_art.as_object_mut() {
                        obj.insert(String::from("sfx_kind"), json!(kind.label()));
                        obj.insert(String::from("component"), json!(comp.name));
                        obj.insert(
                            String::from("normalization_note"),
                            json!("scaled by composite voice finalize gain/peak (not independently normalized)"),
                        );
                    }
                    components_json.push(comp_art);
                }
            }

            if args.emit_mastered_audition && !is_catalog {
                let p = f32::midpoint(args.pan.clamp(-1.0, 1.0), 1.0);
                let gl = args.gain * (1.0 - p).sqrt();
                let gr = args.gain * p.sqrt();
                let mut stereo = Vec::with_capacity(synth.composite.len().saturating_mul(2));
                for &s in &synth.composite {
                    stereo.push(s * gl);
                    stereo.push(s * gr);
                }
                let mastered = MasterBus::new().process_interleaved(&stereo);
                let aud_wav = encode_pcm_s16_wav_bytes(2, &mastered)?;
                publisher.publish_sidecar(
                    "recipe_audition_mastered.wav",
                    &aud_wav,
                    false,
                    false,
                )?;
                audition_json = wav_artifact_json(
                    &WavArtifactSpec {
                        rel_path: "recipe_audition_mastered.wav",
                        provenance_class: "diagnostic_rerender_mastered",
                        observation_boundary: 6,
                        channels: 2,
                        sample_format: "pcm_s16le",
                        sample_frames: synth.composite.len(),
                        peak_abs_f32: peak_abs(&mastered),
                        dsp: WavArtifactFlags {
                            normalized: true,
                            gain_and_pan_applied: true,
                            ducking_applied: false,
                        },
                        provenance: WavProvenanceFlags {
                            nonlinear_master_applied: true,
                            is_diagnostic_rerender: true,
                            reconstructs_production_mix: false,
                        },
                    },
                    &aud_wav,
                )?;
            }
        }
        Ok(())
    })();

    let mut errors = publisher.errors.clone();
    if let Err(err) = &outcome {
        errors.push(err.to_string());
    }
    let status = if outcome.is_err() {
        "FAILED"
    } else if !errors.is_empty() {
        "PARTIAL"
    } else {
        "COMPLETE"
    };
    let manifest = json!({
        "audio_preview_schema_version": AUDIO_PREVIEW_SCHEMA_VERSION,
        "mode": if is_catalog { "recipe-catalog" } else { "recipe" },
        "status": status,
        "source_capture": Value::Null,
        "current_tool": tool_meta,
        "effective_settings": {
            "recipe": recipe_arg,
            "seed": args.seed,
            "pitch": args.pitch,
            "intensity": args.intensity,
            "gain": args.gain,
            "pan": args.pan,
            "emit_components": args.emit_components,
            "emit_mastered_audition": args.emit_mastered_audition
        },
        "artifacts": {
            "recipe_voice": single_voice_json,
            "audition_mastered": audition_json,
            "recipes": recipes_json,
            "components": components_json
        },
        "omitted_component_exports": omitted_components,
        "limits": {
            "sidecar_quota_bytes": SIDECAR_QUOTA_BYTES,
            "manifest_reserve_bytes": MANIFEST_RESERVE_BYTES,
            "max_component_files": MAX_COMPONENT_FILES
        },
        "resource_usage_before_manifest_bytes": publisher.written_sidecar_bytes,
        "retained_staging_files": publisher.retained_staging_files,
        "warnings": publisher.warnings,
        "errors_and_truncation": errors,
        "limitations": [
            "Recipe mode synthesizes standalone voices without match scheduling, cooldowns, or ducking.",
            "Optional recipe_audition_mastered.wav is a diagnostic rerender and does not represent a production match master."
        ]
    });
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    publisher.publish_sidecar("audio-preview-manifest.json", &manifest_bytes, true, true)?;
    outcome?;
    ensure!(
        publisher.errors.is_empty(),
        "audio preview completed with errors: {}",
        publisher.errors.join("; ")
    );
    println!(
        "SFX_PREVIEW_PACKAGE mode={} status=COMPLETE out_dir={} recipes={} components={}",
        if is_catalog {
            "recipe-catalog"
        } else {
            "recipe"
        },
        out_dir.display(),
        kinds.len(),
        components_json.len()
    );
    Ok(())
}

struct AudioClipWindow {
    first_frame: u64,
    last_frame: u64,
    clipped_by_max_frames: bool,
    truncation_reason: Option<String>,
}

fn compute_audio_window(
    args: &SfxPreviewArgs,
    occurrence: &Occurrence,
    total_frames: u64,
    max_frames: u64,
    forced_range: Option<(u64, u64)>,
) -> Result<AudioClipWindow> {
    ensure!(total_frames > 0, "capture has no presentation frames");
    if let Some((vfx_first, vfx_last)) = forced_range {
        if let Some(range) = &args.frames_global {
            let (first, last) = parse_frame_range(range, total_frames, max_frames)?;
            ensure!(
                first == vfx_first && last == vfx_last,
                "requested --frames-global {first}..{last} does not match --sync-vfx-dir frame range {vfx_first}..{vfx_last}"
            );
        } else if args.pre_frames.is_some() || args.post_frames.is_some() {
            let pre = args.pre_frames.unwrap_or(DEFAULT_PRE_FRAMES);
            let post = args.post_frames.unwrap_or(DEFAULT_POST_FRAMES);
            let req_first = occurrence.first_frame.saturating_sub(pre);
            let req_last = occurrence
                .last_frame
                .saturating_add(post)
                .min(total_frames.saturating_sub(1))
                .min(req_first.saturating_add(max_frames - 1));
            ensure!(
                req_first == vfx_first && req_last == vfx_last,
                "requested pre/post window {req_first}..{req_last} does not match --sync-vfx-dir frame range {vfx_first}..{vfx_last}"
            );
        }
        ensure!(
            vfx_first <= vfx_last && vfx_last < total_frames && vfx_last - vfx_first < max_frames,
            "VFX sync frame interval {vfx_first}..{vfx_last} exceeds bounds (max {max_frames} frames)"
        );
        return Ok(AudioClipWindow {
            first_frame: vfx_first,
            last_frame: vfx_last,
            clipped_by_max_frames: false,
            truncation_reason: None,
        });
    }

    if let Some(range) = &args.frames_global {
        let (first, last) = parse_frame_range(range, total_frames, max_frames)?;
        return Ok(AudioClipWindow {
            first_frame: first,
            last_frame: last,
            clipped_by_max_frames: false,
            truncation_reason: None,
        });
    }

    let pre = args.pre_frames.unwrap_or(DEFAULT_PRE_FRAMES);
    let post = args.post_frames.unwrap_or(DEFAULT_POST_FRAMES);
    let first = occurrence.first_frame.saturating_sub(pre);
    let requested_end = occurrence.last_frame.saturating_add(post);
    let max_by_source = total_frames.saturating_sub(1);
    let max_by_cap = first.saturating_add(max_frames - 1);
    let last = requested_end.min(max_by_source).min(max_by_cap);
    ensure!(
        first <= last && last < total_frames && last - first < max_frames,
        "computed audio window must contain 1 to {max_frames} available frames"
    );
    let clipped_by_max_frames = requested_end.min(max_by_source) > max_by_cap;
    let truncation_reason = if clipped_by_max_frames {
        Some(format!(
            "clipped to {max_frames}-frame cap; use --frames-global {}..{} for continuation",
            last.saturating_add(1),
            requested_end.min(max_by_source)
        ))
    } else if requested_end > max_by_source {
        Some(String::from("clamped to source capture end"))
    } else {
        None
    };
    Ok(AudioClipWindow {
        first_frame: first,
        last_frame: last,
        clipped_by_max_frames,
        truncation_reason,
    })
}

fn parse_frame_range(range: &str, total_frames: u64, max_frames: u64) -> Result<(u64, u64)> {
    let (first_s, last_s) = range
        .split_once("..")
        .context("frame interval must be START..END")?;
    let first: u64 = first_s.parse().context("invalid START frame")?;
    let last: u64 = last_s.parse().context("invalid END frame")?;
    ensure!(
        first <= last && last < total_frames && last - first < max_frames,
        "frame interval must contain 1 to {max_frames} available frames (0..={})",
        total_frames.saturating_sub(1)
    );
    Ok((first, last))
}

struct VerifiedVfxSyncPackage {
    dir: PathBuf,
    manifest_sha256: String,
    first_global_frame: u64,
    last_global_frame: u64,
    local_frame_count: u64,
    match_video_path: PathBuf,
    match_video_sha256: String,
    match_probe: ProbedVideoStream,
    diagnostic_view: Option<String>,
    diagnostic_video_path: Option<PathBuf>,
    diagnostic_video_sha256: Option<String>,
    diagnostic_probe: Option<ProbedVideoStream>,
}

#[allow(clippy::indexing_slicing, clippy::too_many_lines)]
fn verify_vfx_sync_package(
    vfx_dir: &Path,
    capture_manifest: &Value,
    occurrence: &Occurrence,
) -> Result<VerifiedVfxSyncPackage> {
    let manifest_path = vfx_dir.join("preview-manifest.json");
    ensure!(
        manifest_path.is_file(),
        "missing preview-manifest.json in --sync-vfx-dir {}",
        vfx_dir.display()
    );
    let manifest_sha256 = hash_file(&manifest_path)?;
    let vfx_manifest: Value = serde_json::from_reader(File::open(&manifest_path)?)?;
    ensure!(
        vfx_manifest["preview_schema_version"].as_u64() == Some(1)
            && vfx_manifest["status"].as_str() == Some("COMPLETE"),
        "--sync-vfx-dir must be a COMPLETE preview_schema_version 1 package"
    );
    let vfx_fp = vfx_manifest["source_capture"]["configuration_fingerprint"]["value"]
        .as_str()
        .or_else(|| vfx_manifest["source_capture"]["configuration_fingerprint"].as_str());
    ensure!(
        vfx_fp.is_some()
            && vfx_fp == capture_manifest["configuration_fingerprint"]["value"].as_str(),
        "--sync-vfx-dir configuration fingerprint does not match --capture"
    );
    ensure!(
        vfx_manifest["source_state_hash"].as_str()
            == capture_manifest["result"]["final_state_hash"].as_str(),
        "--sync-vfx-dir final state hash does not match --capture"
    );
    ensure!(
        vfx_manifest["source_capture"]["source_pcm_sha256"].as_str()
            == capture_manifest["audio"]["sha256_pcm"].as_str(),
        "--sync-vfx-dir source PCM hash does not match --capture"
    );
    ensure!(
        vfx_manifest["selection"]["runner_id"].as_str() == Some(occurrence.runner_id.as_str())
            && vfx_manifest["selection"]["activation_ordinal"].as_u64() == Some(occurrence.ordinal)
            && vfx_manifest["selection"]["signature_kind"].as_str()
                == Some(occurrence.kind.as_str())
            && vfx_manifest["selection"]["simulation_tick"].as_u64() == Some(occurrence.tick),
        "--sync-vfx-dir occurrence selection does not match requested occurrence"
    );
    let first_global_frame = vfx_manifest["coverage"]["first_global_frame"]
        .as_u64()
        .context("missing first_global_frame in VFX manifest")?;
    let last_global_frame = vfx_manifest["coverage"]["last_global_frame"]
        .as_u64()
        .context("missing last_global_frame in VFX manifest")?;
    let local_frame_count = vfx_manifest["coverage"]["local_frame_count"]
        .as_u64()
        .context("missing local_frame_count in VFX manifest")?;
    ensure!(
        local_frame_count
            == last_global_frame
                .saturating_sub(first_global_frame)
                .saturating_add(1),
        "inconsistent local_frame_count in VFX manifest"
    );

    let match_rel = vfx_manifest["current_match"]["path"]
        .as_str()
        .unwrap_or("match.mp4");
    let match_video_path = vfx_dir.join(match_rel);
    let expected_match_sha = vfx_manifest["current_match"]["sha256"]
        .as_str()
        .context("missing current_match.sha256 in VFX manifest")?
        .to_owned();
    ensure!(
        hash_file(&match_video_path)? == expected_match_sha,
        "VFX package match video SHA-256 mismatch: {}",
        match_video_path.display()
    );
    let match_probe = probe_silent_video_integrity(&match_video_path)?;
    validate_silent_input_probe(&match_probe, local_frame_count, &match_video_path)?;

    let (diagnostic_view, diagnostic_video_path, diagnostic_video_sha256, diagnostic_probe) =
        if vfx_manifest["diagnostic"].is_object() {
            let view = vfx_manifest["diagnostic"]["view"]
                .as_str()
                .context("missing diagnostic.view")?
                .to_owned();
            let diag_rel = vfx_manifest["diagnostic"]["path"]
                .as_str()
                .context("missing diagnostic.path")?;
            let diag_path = vfx_dir.join(diag_rel);
            let diag_sha = vfx_manifest["diagnostic"]["sha256"]
                .as_str()
                .context("missing diagnostic.sha256")?
                .to_owned();
            ensure!(
                hash_file(&diag_path)? == diag_sha,
                "VFX package diagnostic video SHA-256 mismatch: {}",
                diag_path.display()
            );
            let diag_probe = probe_silent_video_integrity(&diag_path)?;
            validate_silent_input_probe(&diag_probe, local_frame_count, &diag_path)?;
            (
                Some(view),
                Some(diag_path),
                Some(diag_sha),
                Some(diag_probe),
            )
        } else {
            (None, None, None, None)
        };

    Ok(VerifiedVfxSyncPackage {
        dir: fs::canonicalize(vfx_dir)?,
        manifest_sha256,
        first_global_frame,
        last_global_frame,
        local_frame_count,
        match_video_path,
        match_video_sha256: expected_match_sha,
        match_probe,
        diagnostic_view,
        diagnostic_video_path,
        diagnostic_video_sha256,
        diagnostic_probe,
    })
}

fn validate_silent_input_probe(
    probe: &ProbedVideoStream,
    expected_frames: u64,
    path: &Path,
) -> Result<()> {
    ensure!(
        probe.audio_stream_count == 0,
        "expected silent input video `{}` (found {} audio streams)",
        path.display(),
        probe.audio_stream_count
    );
    ensure!(
        probe.nb_read_packets == expected_frames,
        "input video `{}` frame count mismatch (expected {expected_frames}, probed {})",
        path.display(),
        probe.nb_read_packets
    );
    ensure!(
        probe.first_pts_secs.abs() <= VIDEO_PTS_TOLERANCE_SECS,
        "input video `{}` unexpected non-zero first PTS {:.6}s",
        path.display(),
        probe.first_pts_secs
    );
    ensure!(
        probe.max_pts_step_deviation_secs <= VIDEO_PTS_TOLERANCE_SECS,
        "input video `{}` PTS step deviates from 60 FPS by {:.6}s",
        path.display(),
        probe.max_pts_step_deviation_secs
    );
    Ok(())
}

struct RetainedVoice {
    detail: EmittedVoiceDetail,
    attribution_class: &'static str,
    selected: bool,
    mono: Vec<f32>,
}

struct RetainedComponents {
    detail: EmittedVoiceDetail,
    attribution_class: &'static str,
    components: Vec<SynthesizedComponent>,
}

struct ContextFilterFlags {
    include_movement_sfx: bool,
    include_eliminations: bool,
}

struct CaptureRetentionFlags {
    want_emit_voices: bool,
    want_emit_components: bool,
}

struct TimelineTruncationState {
    events_truncated: bool,
    voices_truncated: bool,
}

struct BoundedAudioDiagObserver {
    window_first_frame: u64,
    window_last_frame: u64,
    window_start_sample: usize,
    window_end_sample: usize,
    mode: AudioPreviewMode,
    runner_id: String,
    activation_source_index: u64,
    activation_event_ordinal: usize,
    cast_first_source: u64,
    cast_last_source: u64,
    context_flags: ContextFilterFlags,
    retention_flags: CaptureRetentionFlags,
    events_by_key: BTreeMap<(u64, usize), Value>,
    projectile_spawns: BTreeMap<u64, (u64, String, String)>,

    // Window-sized independent accumulators (never computed by subtraction).
    selected_sfx_raw: Vec<f32>,
    selected_ult: Vec<f32>,
    complement_sfx_raw: Vec<f32>,
    complement_ult: Vec<f32>,

    // Bounded observation logs (capped during observation).
    event_records: Vec<Value>,
    voice_records: Vec<Value>,
    jsonl_bytes_used: u64,
    truncation: TimelineTruncationState,

    // Bounded deterministic priority caches for optional WAV artifacts.
    retained_voices: BTreeMap<(u8, u64), RetainedVoice>,
    retained_components: BTreeMap<(u8, u64), RetainedComponents>,
    retained_component_file_count: usize,
    omitted_voice_exports: Vec<Value>,
    omitted_component_exports: Vec<Value>,
    pre_window_overlapping_voices: u64,
    clipped_voice_tails: Vec<Value>,
}

impl BoundedAudioDiagObserver {
    #[allow(clippy::too_many_arguments, clippy::indexing_slicing)]
    fn new(
        window: &AudioClipWindow,
        occurrence: &Occurrence,
        args: &SfxPreviewArgs,
        events: &[Value],
    ) -> Self {
        let start_sample = usize::try_from(window.first_frame)
            .unwrap_or(0)
            .saturating_mul(SAMPLES_PER_TICK);
        let end_sample = usize::try_from(window.last_frame.saturating_add(1))
            .unwrap_or(0)
            .saturating_mul(SAMPLES_PER_TICK);
        let win_len = end_sample.saturating_sub(start_sample).saturating_mul(2);

        let mut events_by_key = BTreeMap::new();
        let mut projectile_spawns = BTreeMap::new();
        for rec in events {
            if let (Some(src), Some(ord)) = (
                rec["source_index"].as_u64(),
                rec["original_event_ordinal"]
                    .as_u64()
                    .and_then(|v| usize::try_from(v).ok()),
            ) {
                events_by_key.insert((src, ord), rec.clone());
                if rec["event"]["kind"].as_str() == Some("projectile_spawned")
                    && let Some(pid) = rec["event"]["projectile_id"].as_u64()
                {
                    let owner = rec["event"]["owner_id"]
                        .as_str()
                        .unwrap_or_default()
                        .to_owned();
                    let pkind = rec["event"]["projectile_kind"]
                        .as_str()
                        .unwrap_or_default()
                        .to_owned();
                    projectile_spawns.insert(pid, (src, owner, pkind));
                }
            }
        }
        let cast_last_source = occurrence.end_source_index.unwrap_or(u64::MAX);
        Self {
            window_first_frame: window.first_frame,
            window_last_frame: window.last_frame,
            window_start_sample: start_sample,
            window_end_sample: end_sample,
            mode: args.mode,
            runner_id: occurrence.runner_id.clone(),
            activation_source_index: occurrence.source_index,
            activation_event_ordinal: usize::try_from(occurrence.event_ordinal).unwrap_or(0),
            cast_first_source: occurrence.source_index,
            cast_last_source,
            context_flags: ContextFilterFlags {
                include_movement_sfx: args.include_movement_sfx,
                include_eliminations: !args.exclude_eliminations,
            },
            retention_flags: CaptureRetentionFlags {
                want_emit_voices: args.emit_voices,
                want_emit_components: args.emit_components,
            },
            events_by_key,
            projectile_spawns,
            selected_sfx_raw: vec![0.0; win_len],
            selected_ult: vec![0.0; win_len],
            complement_sfx_raw: vec![0.0; win_len],
            complement_ult: vec![0.0; win_len],
            event_records: Vec::new(),
            voice_records: Vec::new(),
            jsonl_bytes_used: 0,
            truncation: TimelineTruncationState {
                events_truncated: false,
                voices_truncated: false,
            },
            retained_voices: BTreeMap::new(),
            retained_components: BTreeMap::new(),
            retained_component_file_count: 0,
            omitted_voice_exports: Vec::new(),
            omitted_component_exports: Vec::new(),
            pre_window_overlapping_voices: 0,
            clipped_voice_tails: Vec::new(),
        }
    }

    fn overlaps_window(&self, start_sample: usize, end_sample: usize) -> bool {
        start_sample < self.window_end_sample && end_sample > self.window_start_sample
    }

    fn in_window_frame(&self, frame: u64) -> bool {
        frame >= self.window_first_frame && frame <= self.window_last_frame
    }

    #[allow(clippy::indexing_slicing)]
    fn projectile_context_json(&self, ev: &Value) -> Value {
        let Some(pid) = ev["projectile_id"].as_u64() else {
            return Value::Null;
        };
        let spawn_src = self.projectile_spawns.get(&pid).map(|(s, _, _)| *s);
        let spawned_during_cast =
            spawn_src.is_some_and(|s| s >= self.cast_first_source && s <= self.cast_last_source);
        json!({
            "projectile_id": pid,
            "owner_id": ev["owner_id"],
            "projectile_kind": ev["projectile_kind"],
            "spawn_source_index": spawn_src,
            "spawned_during_cast_window": spawned_during_cast,
            "projectile_to_cast": Value::Null
        })
    }

    #[allow(clippy::indexing_slicing)]
    fn classify_voice(&self, detail: &EmittedVoiceDetail) -> (bool, &'static str, u8, Value) {
        if detail.origin == VoiceOrigin::FallbackKoPunch {
            let selected = self.mode == AudioPreviewMode::MatchContext;
            return (selected, "unattributed_fallback", 1, Value::Null);
        }
        let Some(orig_ord) = detail.original_event_ordinal else {
            return (
                self.mode == AudioPreviewMode::MatchContext,
                "unattributed_fallback",
                3,
                Value::Null,
            );
        };
        let Some(ev_rec) = self.events_by_key.get(&(detail.source_index, orig_ord)) else {
            return (
                self.mode == AudioPreviewMode::MatchContext,
                "other_runner_context",
                3,
                Value::Null,
            );
        };
        let ev = &ev_rec["event"];
        let kind = ev["kind"].as_str().unwrap_or("unknown");
        let rid = self.runner_id.as_str();
        let proj_meta = self.projectile_context_json(ev);

        // `on_voice` guarantees every classified voice overlaps `[window_start_sample, window_end_sample)`.
        // Including pre-window overlapping tails for the selected runner keeps `runner-context`
        // consistent with pre-window activation tails while still excluding other activations.
        match kind {
            "ultimate_activated" => {
                if detail.source_index == self.activation_source_index
                    && orig_ord == self.activation_event_ordinal
                {
                    return (true, "occurrence_proven", 0, proj_meta);
                }
                let attr = if ev["runner_id"].as_str() == Some(rid) {
                    "other_occurrence_same_runner"
                } else {
                    "other_runner_context"
                };
                (
                    self.mode == AudioPreviewMode::MatchContext,
                    attr,
                    3,
                    proj_meta,
                )
            }
            "enraged" if ev["runner_id"].as_str() == Some(rid) => {
                let sel = matches!(
                    self.mode,
                    AudioPreviewMode::MatchContext | AudioPreviewMode::RunnerContext
                );
                (sel, "runner_enrage_state", 1, proj_meta)
            }
            "impact" | "wall_slam" if ev["attacker_id"].as_str() == Some(rid) => {
                let sel = matches!(
                    self.mode,
                    AudioPreviewMode::MatchContext | AudioPreviewMode::RunnerContext
                );
                (sel, "runner_actor_cast_unknown", 2, proj_meta)
            }
            "projectile_spawned" | "projectile_hit" if ev["owner_id"].as_str() == Some(rid) => {
                let sel = matches!(
                    self.mode,
                    AudioPreviewMode::MatchContext | AudioPreviewMode::RunnerContext
                );
                (sel, "runner_owner_projectile_cast_unknown", 2, proj_meta)
            }
            "parry"
                if ev["first_id"].as_str() == Some(rid)
                    || ev["second_id"].as_str() == Some(rid) =>
            {
                let sel = matches!(
                    self.mode,
                    AudioPreviewMode::MatchContext | AudioPreviewMode::RunnerContext
                );
                (sel, "runner_participant_cast_unknown", 2, proj_meta)
            }
            "eliminated" if ev["killer_id"].as_str() == Some(rid) => {
                let sel = self.mode == AudioPreviewMode::MatchContext
                    || (self.mode == AudioPreviewMode::RunnerContext
                        && self.context_flags.include_eliminations);
                (sel, "runner_killer_cast_unknown", 1, proj_meta)
            }
            "wall_bounce" | "hazard_hit" if ev["runner_id"].as_str() == Some(rid) => {
                let sel = self.mode == AudioPreviewMode::MatchContext
                    || (self.mode == AudioPreviewMode::RunnerContext
                        && self.context_flags.include_movement_sfx);
                (sel, "runner_movement_sfx_cast_unknown", 3, proj_meta)
            }
            _ => (
                self.mode == AudioPreviewMode::MatchContext,
                "other_runner_context",
                3,
                proj_meta,
            ),
        }
    }

    fn try_push_jsonl(&mut self, is_event: bool, val: Value) {
        let len = if is_event {
            self.event_records.len()
        } else {
            self.voice_records.len()
        };
        if len >= MAX_TIMELINE_RECORDS {
            if is_event {
                self.truncation.events_truncated = true;
            } else {
                self.truncation.voices_truncated = true;
            }
            return;
        }
        let approx_bytes = serde_json::to_vec(&val).map_or(256, |b| b.len() as u64 + 1);
        if self.jsonl_bytes_used.saturating_add(approx_bytes) > MAX_TIMELINE_BYTES {
            if is_event {
                self.truncation.events_truncated = true;
            } else {
                self.truncation.voices_truncated = true;
            }
            return;
        }
        self.jsonl_bytes_used = self.jsonl_bytes_used.saturating_add(approx_bytes);
        if is_event {
            self.event_records.push(val);
        } else {
            self.voice_records.push(val);
        }
    }

    fn record_retained_voice(
        &mut self,
        priority: u8,
        detail: &EmittedVoiceDetail,
        attribution_class: &'static str,
        selected: bool,
        mono: &[f32],
    ) {
        let key = (priority, detail.voice_ordinal);
        if self.retained_voices.len() < MAX_EMITTED_VOICE_FILES {
            self.retained_voices.insert(
                key,
                RetainedVoice {
                    detail: detail.clone(),
                    attribution_class,
                    selected,
                    mono: mono.to_vec(),
                },
            );
            return;
        }
        if let Some(&last_key) = self.retained_voices.keys().next_back()
            && key < last_key
        {
            if let Some(evicted) = self.retained_voices.remove(&last_key) {
                self.omitted_voice_exports.push(json!({
                    "voice_ordinal": evicted.detail.voice_ordinal,
                    "output_frame": evicted.detail.output_frame,
                    "sfx_kind": evicted.detail.kind.label(),
                    "attribution_class": evicted.attribution_class,
                    "reason": format!("evicted by higher-priority voice under max {MAX_EMITTED_VOICE_FILES} cap")
                }));
            }
            self.retained_voices.insert(
                key,
                RetainedVoice {
                    detail: detail.clone(),
                    attribution_class,
                    selected,
                    mono: mono.to_vec(),
                },
            );
        } else {
            self.omitted_voice_exports.push(json!({
                "voice_ordinal": detail.voice_ordinal,
                "output_frame": detail.output_frame,
                "sfx_kind": detail.kind.label(),
                "attribution_class": attribution_class,
                "reason": format!("omitted under max {MAX_EMITTED_VOICE_FILES} voice file cap")
            }));
        }
    }

    fn record_retained_components(
        &mut self,
        priority: u8,
        detail: &EmittedVoiceDetail,
        attribution_class: &'static str,
        components: &[SynthesizedComponent],
    ) {
        if components.is_empty() {
            return;
        }
        let needed = components.len();
        if needed > MAX_COMPONENT_FILES {
            return;
        }
        let key = (priority, detail.voice_ordinal);
        while self.retained_component_file_count.saturating_add(needed) > MAX_COMPONENT_FILES {
            let Some(&last_key) = self.retained_components.keys().next_back() else {
                break;
            };
            if key >= last_key {
                self.omitted_component_exports.push(json!({
                    "voice_ordinal": detail.voice_ordinal,
                    "output_frame": detail.output_frame,
                    "sfx_kind": detail.kind.label(),
                    "component_count": needed,
                    "reason": format!("omitted under max {MAX_COMPONENT_FILES} component file cap")
                }));
                return;
            }
            if let Some(evicted) = self.retained_components.remove(&last_key) {
                self.retained_component_file_count = self
                    .retained_component_file_count
                    .saturating_sub(evicted.components.len());
                self.omitted_component_exports.push(json!({
                    "voice_ordinal": evicted.detail.voice_ordinal,
                    "output_frame": evicted.detail.output_frame,
                    "sfx_kind": evicted.detail.kind.label(),
                    "component_count": evicted.components.len(),
                    "reason": format!("evicted by higher-priority voice under max {MAX_COMPONENT_FILES} component file cap")
                }));
            }
        }
        if self.retained_component_file_count.saturating_add(needed) <= MAX_COMPONENT_FILES {
            self.retained_component_file_count += needed;
            self.retained_components.insert(
                key,
                RetainedComponents {
                    detail: detail.clone(),
                    attribution_class,
                    components: components.to_vec(),
                },
            );
        }
    }
}

impl AudioMixObserver for BoundedAudioDiagObserver {
    #[allow(clippy::indexing_slicing)]
    fn on_event(&mut self, detail: &AudioEventDetail) {
        if !self.in_window_frame(detail.output_frame) {
            return;
        }
        let ev_kind = self
            .events_by_key
            .get(&(detail.source_index, detail.original_event_ordinal))
            .and_then(|rec| rec["event"]["kind"].as_str())
            .unwrap_or("unknown");
        let suppression = match &detail.outcome {
            EventAudioOutcome::Emitted { voice_count } => json!({
                "status": "emitted",
                "emitted_voice_count": voice_count
            }),
            EventAudioOutcome::NoRecipe => json!({
                "status": "no_recipe",
                "emitted_voice_count": 0
            }),
            EventAudioOutcome::BelowThreshold {
                metric,
                value,
                threshold,
            } => json!({
                "status": "below_threshold",
                "emitted_voice_count": 0,
                "metric": metric,
                "value": value,
                "threshold": threshold
            }),
            EventAudioOutcome::CooldownSuppressed(rej) => json!({
                "status": "cooldown_suppressed",
                "emitted_voice_count": 0,
                "sfx_kind": rej.kind.label(),
                "source_key": rej.source_key,
                "cooldown_samples": rej.cooldown_samples,
                "previous_sample": rej.previous_sample,
                "delta_samples": rej.delta_samples
            }),
            _ => json!({"status": detail.outcome.status_str()}),
        };
        let rec = json!({
            "source_index": detail.source_index,
            "original_event_ordinal": detail.original_event_ordinal,
            "event_kind": ev_kind,
            "mixer_batch_ordinal": detail.mixer_batch_ordinal,
            "ordinal_in_batch": detail.ordinal_in_batch,
            "batch_kind": detail.batch_kind.as_str(),
            "output_frame": detail.output_frame,
            "audio_sample_frame_offset": detail.sample_frame_offset,
            "hitstop_tier": format!("{:?}", detail.hitstop_tier),
            "event_seed": detail.event_seed,
            "outcome": suppression
        });
        self.try_push_jsonl(true, rec);
    }

    fn want_components(&self, detail: &EmittedVoiceDetail) -> bool {
        if !self.retention_flags.want_emit_components
            || !self.overlaps_window(detail.start_sample, detail.end_sample)
        {
            return false;
        }
        let (_, _, priority, _) = self.classify_voice(detail);
        if self.retained_component_file_count < MAX_COMPONENT_FILES {
            return true;
        }
        let key = (priority, detail.voice_ordinal);
        self.retained_components
            .keys()
            .next_back()
            .is_some_and(|&last_key| key < last_key)
    }

    fn on_voice(
        &mut self,
        detail: &EmittedVoiceDetail,
        mono: &[f32],
        components: &[SynthesizedComponent],
    ) {
        if !self.overlaps_window(detail.start_sample, detail.end_sample) {
            return;
        }
        let (selected, attribution_class, priority, proj_meta) = self.classify_voice(detail);
        let pre_window_overlap = detail.start_sample < self.window_start_sample;
        if pre_window_overlap {
            self.pre_window_overlapping_voices =
                self.pre_window_overlapping_voices.saturating_add(1);
        }
        if detail.end_sample > self.window_end_sample {
            self.clipped_voice_tails.push(json!({
                "voice_ordinal": detail.voice_ordinal,
                "sfx_kind": detail.kind.label(),
                "start_sample": detail.start_sample,
                "end_sample": detail.end_sample,
                "clipped_samples": detail.end_sample.saturating_sub(self.window_end_sample),
                "selected": selected
            }));
        }

        // Accumulate independently into selected OR complement (never derived by subtraction).
        let overlap_start = detail.start_sample.max(self.window_start_sample);
        let overlap_end = detail
            .start_sample
            .saturating_add(mono.len())
            .min(self.window_end_sample);
        let [gl, gr] = detail.stereo_gains;
        let target_buf = match (selected, detail.bus) {
            (true, AudioBusKind::Ultimate) => &mut self.selected_ult,
            (false, AudioBusKind::Ultimate) => &mut self.complement_ult,
            (true, _) => &mut self.selected_sfx_raw,
            (false, _) => &mut self.complement_sfx_raw,
        };
        for global_pos in overlap_start..overlap_end {
            let src_idx = global_pos - detail.start_sample;
            let dst_base = (global_pos - self.window_start_sample).saturating_mul(2);
            if let Some(&sample) = mono.get(src_idx) {
                if let Some(slot_l) = target_buf.get_mut(dst_base) {
                    *slot_l += sample * gl;
                }
                if let Some(slot_r) = target_buf.get_mut(dst_base + 1) {
                    *slot_r += sample * gr;
                }
            }
        }

        if self.retention_flags.want_emit_voices {
            self.record_retained_voice(priority, detail, attribution_class, selected, mono);
        }
        if self.retention_flags.want_emit_components {
            if components.is_empty() {
                self.omitted_component_exports.push(json!({
                    "voice_ordinal": detail.voice_ordinal,
                    "output_frame": detail.output_frame,
                    "sfx_kind": detail.kind.label(),
                    "attribution_class": attribution_class,
                    "reason": format!("skipped synthesis under max {MAX_COMPONENT_FILES} component file cap")
                }));
            } else {
                self.record_retained_components(priority, detail, attribution_class, components);
            }
        }

        let voice_rec = json!({
            "voice_ordinal": detail.voice_ordinal,
            "origin": detail.origin.as_str(),
            "source_index": detail.source_index,
            "original_event_ordinal": detail.original_event_ordinal,
            "mixer_batch_ordinal": detail.mixer_batch_ordinal,
            "ordinal_in_batch": detail.ordinal_in_batch,
            "batch_kind": detail.batch_kind.as_str(),
            "output_frame": detail.output_frame,
            "start_sample": detail.start_sample,
            "duration_samples": detail.duration_samples,
            "end_sample": detail.end_sample,
            "hitstop_tier": format!("{:?}", detail.hitstop_tier),
            "sfx_kind": detail.kind.label(),
            "bus": detail.bus.as_str(),
            "event_seed": detail.event_seed,
            "voice_seed": detail.voice_seed,
            "params": {
                "pitch": detail.params.pitch,
                "intensity": detail.params.intensity
            },
            "micro_variation": {
                "pitch_mult": detail.variation.pitch_mult,
                "gain_mult": detail.variation.gain_mult
            },
            "output_gain_trim": detail.output_gain_trim,
            "gain": detail.gain,
            "pan": detail.pan,
            "stereo_gains": detail.stereo_gains,
            "parry_combo_stacks": detail.parry_combo_stacks,
            "peak_mono_f32": peak_abs(mono),
            "selected": selected,
            "attribution_class": attribution_class,
            "pre_window_tail_overlap": pre_window_overlap,
            "projectile_context": proj_meta
        });
        self.try_push_jsonl(false, voice_rec);
    }
}

fn serialize_jsonl(records: &[Value]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for rec in records {
        serde_json::to_writer(&mut out, rec)?;
        out.push(b'\n');
    }
    Ok(out)
}

fn validate_occurrence_args(args: &SfxPreviewArgs) -> Result<(&Path, &str, u64, &Path)> {
    let capture = args
        .capture
        .as_deref()
        .context("occurrence mode requires --capture <CAPTURE_DIR>")?;
    let runner_id = args
        .runner_id
        .as_deref()
        .context("occurrence mode requires --runner-id <RUNNER_ID>")?;
    let ordinal = args
        .activation_ordinal
        .context("occurrence mode requires --activation-ordinal <1-BASED>")?;
    let out_dir = args
        .out_dir
        .as_deref()
        .context("occurrence mode requires --out-dir <NEW_EXCLUSIVE_DIR>")?;
    ensure!(
        !args.emit_mastered_audition,
        "`--emit-mastered-audition` is only valid in `--recipe` mode"
    );
    Ok((capture, runner_id, ordinal, out_dir))
}

#[allow(clippy::indexing_slicing)]
fn verify_capture_checksums(capture_dir: &Path) -> Result<bool> {
    let Some(scenario_dir) = capture_dir.parent() else {
        return Ok(false);
    };
    let checksums_path = scenario_dir.join("checksums.json");
    if !checksums_path.is_file() {
        return Ok(false);
    }
    let checksums: Value = serde_json::from_reader(File::open(&checksums_path)?)?;
    for name in [
        "manifest.json",
        "resolved-config.json",
        "simulation.jsonl",
        "events.jsonl",
        "presentation.jsonl",
        "audio/mastered_sfx_pcm.wav",
    ] {
        if let Some(expected) = checksums[format!("capture/{name}")].as_str() {
            ensure!(
                hash_file(&capture_dir.join(name))? == expected,
                "source capture checksum mismatch for {name}"
            );
        }
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn build_sync_video_record(
    rel_path: &str,
    source_vfx_path: &Path,
    source_vfx_sha256: &str,
    source_vfx_probe: &ProbedVideoStream,
    source_audio_rel: &str,
    source_audio_provenance: &str,
    source_pcm_sample_frames: usize,
    is_final_production_mix: bool,
    audition_attenuation: Option<&Value>,
    synced: &ProbedSyncedMp4,
    synced_sha256: &str,
) -> Result<Value> {
    #[allow(clippy::cast_precision_loss)]
    let expected_duration_secs = source_vfx_probe.nb_read_packets as f64 / 60.0;
    let video_stream_hash_matched =
        synced.video.video_stream_sha256 == source_vfx_probe.video_stream_sha256;
    ensure!(
        video_stream_hash_matched,
        "video stream-copy bitstream hash mismatch for {rel_path}"
    );
    ensure!(
        synced.video.nb_read_packets == source_vfx_probe.nb_read_packets,
        "synced video frame count mismatch for {rel_path} (expected {}, got {})",
        source_vfx_probe.nb_read_packets,
        synced.video.nb_read_packets
    );
    ensure!(
        synced.audio_sample_rate == AUDIO_SAMPLE_RATE && synced.audio_channels == 2,
        "unexpected synced audio format in {rel_path} (expected 48000 Hz stereo, got {} Hz {} ch)",
        synced.audio_sample_rate,
        synced.audio_channels
    );
    let duration_delta_secs = synced.audio_duration_secs - expected_duration_secs;
    let audio_pts_offset_secs = synced
        .audio_first_pts_secs
        .filter(|t| t.abs() > AAC_LEGITIMATE_DURATION_PAD_SECS)
        .unwrap_or(0.0);
    let unexplained_offset_secs = if synced.video.first_pts_secs.abs() > VIDEO_PTS_TOLERANCE_SECS {
        synced.video.first_pts_secs
    } else if audio_pts_offset_secs != 0.0 {
        audio_pts_offset_secs
    } else if duration_delta_secs.abs() > AAC_LEGITIMATE_DURATION_PAD_SECS {
        duration_delta_secs
    } else {
        0.0
    };
    ensure!(
        unexplained_offset_secs == 0.0,
        "unexplained A/V timing offset {:.3} ms in {rel_path} (video_first_pts={:.6}s, audio_dur={:.6}s, expected={:.6}s)",
        unexplained_offset_secs * 1000.0,
        synced.video.first_pts_secs,
        synced.audio_duration_secs,
        expected_duration_secs
    );
    Ok(json!({
        "path": rel_path,
        "sha256_file": synced_sha256,
        "source_vfx_mp4": display_clean_path(source_vfx_path),
        "source_vfx_sha256": source_vfx_sha256,
        "source_audio_path": source_audio_rel,
        "source_audio_provenance_class": source_audio_provenance,
        "distribution_provenance_class": "distribution_aac_muxed",
        "is_final_production_mix": is_final_production_mix,
        "audition_attenuation": audition_attenuation.cloned().unwrap_or(Value::Null),
        "source_pcm_sample_frames": source_pcm_sample_frames,
        "expected_duration_secs": expected_duration_secs,
        "video_codec": synced.video.codec_name,
        "video_frame_count": synced.video.nb_read_packets,
        "video_stream_sha256": synced.video.video_stream_sha256,
        "video_stream_hash_matched": video_stream_hash_matched,
        "video_first_pts_secs": synced.video.first_pts_secs,
        "video_last_pts_secs": synced.video.last_pts_secs,
        "video_duration_secs": synced.video.duration_secs,
        "audio_codec": synced.audio_codec,
        "audio_sample_rate": synced.audio_sample_rate,
        "audio_channels": synced.audio_channels,
        "audio_start_time_secs": synced.audio_start_time_secs,
        "audio_first_pts_secs": synced.audio_first_pts_secs,
        "audio_last_pts_secs": synced.audio_last_pts_secs,
        "audio_duration_secs": synced.audio_duration_secs,
        "audio_nb_packets": synced.audio_nb_packets,
        "aac_priming_or_padding_delta_ms": duration_delta_secs * 1000.0,
        "unexplained_timing_offset_ms": unexplained_offset_secs * 1000.0
    }))
}

#[allow(clippy::indexing_slicing, clippy::too_many_lines)]
fn run_occurrence_mode(args: &SfxPreviewArgs) -> Result<()> {
    let (capture_arg, runner_id, ordinal, out_dir) = validate_occurrence_args(args)?;
    let occurrence = resolve_occurrence(capture_arg, runner_id, ordinal)?;
    ensure!(
        args.expect_kind
            .as_ref()
            .is_none_or(|kind| kind == &occurrence.kind),
        "signature kind mismatch: expected `{}` but occurrence is `{}`",
        args.expect_kind.as_deref().unwrap_or_default(),
        occurrence.kind
    );
    ensure!(
        args.expect_tick.is_none_or(|tick| tick == occurrence.tick),
        "activation tick mismatch: expected {} but occurrence activated at tick {}",
        args.expect_tick.unwrap_or_default(),
        occurrence.tick
    );

    let source_dir = fs::canonicalize(capture_arg).context("canonicalize --capture")?;
    let manifest_path = source_dir.join("manifest.json");
    let manifest_sha256 = hash_file(&manifest_path)?;
    let manifest: Value = serde_json::from_reader(File::open(&manifest_path)?)?;
    ensure!(
        manifest["export_settings"]["procedural_sfx_enabled"].as_bool() == Some(true),
        "source capture has procedural_sfx_enabled=false; audio preview requires a capture with procedural SFX"
    );
    let source_wav_path = source_dir.join("audio/mastered_sfx_pcm.wav");
    ensure!(
        source_wav_path.is_file(),
        "source capture missing audio/mastered_sfx_pcm.wav"
    );
    let source_pcm_sha256 = manifest["audio"]["sha256_pcm"]
        .as_str()
        .context("missing audio.sha256_pcm in capture manifest")?
        .to_owned();
    let source_checksum_verified = verify_capture_checksums(&source_dir)?;

    let config: sim_core::MatchConfig =
        serde_json::from_reader(File::open(source_dir.join("resolved-config.json"))?)?;
    let total_frames = manifest["result"]["output_frames"]
        .as_u64()
        .context("missing result.output_frames in capture manifest")?;
    let seed = manifest["effective_seed"]
        .as_u64()
        .context("missing effective_seed in capture manifest")?;
    let expected_hash = manifest["result"]["final_state_hash"]
        .as_str()
        .context("missing result.final_state_hash in capture manifest")?
        .to_owned();
    let source_aspect = capture_aspect(&manifest)?;

    let verified_vfx = match &args.sync_vfx_dir {
        Some(vfx_dir) => Some(verify_vfx_sync_package(vfx_dir, &manifest, &occurrence)?),
        None => None,
    };
    let max_frames = if verified_vfx.is_some() {
        MAX_SYNC_AV_FRAMES
    } else {
        MAX_AUDIO_ONLY_FRAMES
    };
    let forced_range = verified_vfx
        .as_ref()
        .map(|v| (v.first_global_frame, v.last_global_frame));
    let window = compute_audio_window(args, &occurrence, total_frames, max_frames, forced_range)?;

    let mut protected_refs: Vec<&Path> = vec![source_dir.as_path()];
    if let Some(vfx) = &verified_vfx {
        protected_refs.push(vfx.dir.as_path());
    }
    ensure_safe_exclusive_out_dir(out_dir, &protected_refs)?;

    let mut publisher = PreviewPublisher::new(
        out_dir.to_path_buf(),
        SIDECAR_QUOTA_BYTES,
        MANIFEST_RESERVE_BYTES,
        0,
    );
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let tool_meta = current_tool_provenance(&workspace, verified_vfx.is_some())?;

    let mut artifacts_json = json!({});
    let mut stems_json = Value::Null;
    let mut voices_json = Vec::new();
    let mut components_json = Vec::new();
    let mut sync_videos_json = Vec::new();
    let mut replay_verification_json = Value::Null;
    let mut window_extra_json = json!({});
    let mut omitted_voices_json = Vec::new();
    let mut omitted_components_json = Vec::new();
    let mut audio_route_label: &'static str = "unknown";

    let outcome = (|| -> Result<()> {
        let events_records = records(&source_dir.join("events.jsonl"))?;
        let (options, _effective_settings) = source_options(
            &manifest,
            source_aspect,
            out_dir.join("unused_headless.mp4"),
            &mut publisher.warnings,
        )?;
        let mut verifier = ReplayVerifier::new(&source_dir, Some(source_pcm_sha256.clone()))?;
        let mut diag_obs =
            BoundedAudioDiagObserver::new(&window, &occurrence, args, &events_records);
        let prepared =
            prepare_audio_diagnostic(&config, seed, &options, &mut verifier, &mut diag_obs)?;
        verifier.finish_headless()?;
        ensure!(
            prepared.final_state_hash == expected_hash,
            "headless audio replay state hash differs from source capture"
        );
        let track = prepared
            .track
            .as_ref()
            .context("headless replay produced no AudioTrack")?;
        audio_route_label = match prepared.audio_route {
            Some(MasteredSfxRoute::DirectAacInput) => "direct_aac",
            Some(MasteredSfxRoute::AutomixInput) => "automix_input",
            Some(_) => "unknown",
            None => "none",
        };

        let start_smp = diag_obs.window_start_sample;
        let end_smp = diag_obs.window_end_sample;
        let win_samples = end_smp.saturating_sub(start_smp);
        let start_idx = start_smp.saturating_mul(2);
        let end_idx = end_smp.saturating_mul(2);

        // Finalize independent selected & complement buffers with full-match Ducker + single Case A tail fade.
        let mut selected_pre_master = Vec::with_capacity(win_samples.saturating_mul(2));
        let mut complement_pre_master = Vec::with_capacity(win_samples.saturating_mul(2));
        for local_pos in 0..win_samples {
            let global_pos = start_smp + local_pos;
            let duck = track.duck_gain_at(global_pos);
            let tail = track.tail_fade_gain_at(global_pos);
            let base = local_pos.saturating_mul(2);
            for ch in 0..2 {
                let s_sfx = diag_obs
                    .selected_sfx_raw
                    .get(base + ch)
                    .copied()
                    .unwrap_or(0.0);
                let s_ult = diag_obs.selected_ult.get(base + ch).copied().unwrap_or(0.0);
                selected_pre_master.push(s_sfx.mul_add(duck, s_ult) * tail);

                let c_sfx = diag_obs
                    .complement_sfx_raw
                    .get(base + ch)
                    .copied()
                    .unwrap_or(0.0);
                let c_ult = diag_obs
                    .complement_ult
                    .get(base + ch)
                    .copied()
                    .unwrap_or(0.0);
                complement_pre_master.push(c_sfx.mul_add(duck, c_ult) * tail);
            }
        }

        let pre_master_slice = track
            .samples()
            .get(start_idx..end_idx)
            .context("window exceeds track pre-master length")?;
        let sfx_bus_raw_slice = track
            .sfx_bus_raw()
            .get(start_idx..end_idx)
            .context("window exceeds track sfx_bus length")?;
        let ult_bus_slice = track
            .ult_bus()
            .get(start_idx..end_idx)
            .context("window exceeds track ult_bus length")?;
        let duck_env_slice = track.duck_envelope_slice(start_smp, end_smp);
        let mut sfx_bus_ducked_slice = Vec::with_capacity(sfx_bus_raw_slice.len());
        let mut bus_sum_check = Vec::with_capacity(pre_master_slice.len());
        for local_pos in 0..win_samples {
            let duck = duck_env_slice.get(local_pos).copied().unwrap_or(1.0);
            let base = local_pos.saturating_mul(2);
            for ch in 0..2 {
                let raw = sfx_bus_raw_slice.get(base + ch).copied().unwrap_or(0.0);
                let ult = ult_bus_slice.get(base + ch).copied().unwrap_or(0.0);
                let ducked = raw * duck;
                sfx_bus_ducked_slice.push(ducked);
                bus_sum_check.push(ducked + ult);
            }
        }
        let sel_plus_comp: Vec<f32> = selected_pre_master
            .iter()
            .zip(&complement_pre_master)
            .map(|(a, b)| a + b)
            .collect();
        let bus_err = compare_buffers(pre_master_slice, &bus_sum_check);
        let sel_err = compare_buffers(pre_master_slice, &sel_plus_comp);

        // Full-match MasterBus -> exact slice -> PCM16 parity check against capture/audio/mastered_sfx_pcm.wav.
        let full_mastered = track.mastered_samples();
        let mastered_slice = full_mastered
            .get(start_idx..end_idx)
            .context("window exceeds mastered track length")?;
        let prod_ctx_wav = encode_pcm_s16_wav_bytes(2, mastered_slice)?;
        let (_, prod_ctx_pcm_sha, prod_ctx_pcm_len) = wav_hashes_and_stats(&prod_ctx_wav)?;

        let src_wav_bytes = fs::read(&source_wav_path)?;
        let (src_off, src_len) = wav_data_chunk_range(&src_wav_bytes)
            .map_err(|err| anyhow::anyhow!("source capture WAV parse failed: {err}"))?;
        let byte_start = start_smp.saturating_mul(4);
        let byte_end = end_smp.saturating_mul(4);
        ensure!(
            byte_end <= src_len,
            "window byte slice exceeds source mastered_sfx_pcm.wav length"
        );
        let src_slice_bytes = src_wav_bytes
            .get(src_off + byte_start..src_off + byte_end)
            .context("source mastered PCM slice out of bounds")?;
        let src_slice_sha = sha256_bytes(src_slice_bytes);
        let sliced_pcm_matched =
            prod_ctx_pcm_sha == src_slice_sha && prod_ctx_pcm_len == src_slice_bytes.len();
        ensure!(
            sliced_pcm_matched,
            "sliced production PCM hash mismatch (expected {src_slice_sha}, observed {prod_ctx_pcm_sha})"
        );

        // Publish mandatory observation logs and core WAVs.
        let events_jsonl_bytes = serialize_jsonl(&diag_obs.event_records)?;
        publisher.publish_sidecar("audio-events.jsonl", &events_jsonl_bytes, true, true)?;
        let voices_jsonl_bytes = serialize_jsonl(&diag_obs.voice_records)?;
        publisher.publish_sidecar("voices.jsonl", &voices_jsonl_bytes, true, true)?;
        publisher.publish_sidecar("production_context_sfx.wav", &prod_ctx_wav, true, true)?;

        let seq_wav = encode_pcm_f32_wav_bytes(2, &selected_pre_master)?;
        publisher.publish_sidecar("sequence_selected_pre_master.wav", &seq_wav, true, true)?;

        let prod_art = wav_artifact_json(
            &WavArtifactSpec {
                rel_path: "production_context_sfx.wav",
                provenance_class: "production_sfx_mastered_pcm",
                observation_boundary: 6,
                channels: 2,
                sample_format: "pcm_s16le",
                sample_frames: win_samples,
                peak_abs_f32: peak_abs(mastered_slice),
                dsp: WavArtifactFlags {
                    normalized: true,
                    gain_and_pan_applied: true,
                    ducking_applied: true,
                },
                provenance: WavProvenanceFlags {
                    nonlinear_master_applied: true,
                    is_diagnostic_rerender: false,
                    reconstructs_production_mix: true,
                },
            },
            &prod_ctx_wav,
        )?;
        let seq_art = wav_artifact_json(
            &WavArtifactSpec {
                rel_path: "sequence_selected_pre_master.wav",
                provenance_class: "isolated_diagnostic_pre_master",
                observation_boundary: 3,
                channels: 2,
                sample_format: "pcm_f32le",
                sample_frames: win_samples,
                peak_abs_f32: peak_abs(&selected_pre_master),
                dsp: WavArtifactFlags {
                    normalized: true,
                    gain_and_pan_applied: true,
                    ducking_applied: true,
                },
                provenance: WavProvenanceFlags {
                    nonlinear_master_applied: false,
                    is_diagnostic_rerender: false,
                    reconstructs_production_mix: true,
                },
            },
            &seq_wav,
        )?;
        artifacts_json = json!({
            "audio_events_jsonl": {
                "path": "audio-events.jsonl",
                "record_count": diag_obs.event_records.len(),
                "bytes": events_jsonl_bytes.len(),
                "truncated": diag_obs.truncation.events_truncated,
                "sha256": sha256_bytes(&events_jsonl_bytes)
            },
            "voices_jsonl": {
                "path": "voices.jsonl",
                "record_count": diag_obs.voice_records.len(),
                "bytes": voices_jsonl_bytes.len(),
                "truncated": diag_obs.truncation.voices_truncated,
                "sha256": sha256_bytes(&voices_jsonl_bytes)
            },
            "production_context_sfx": prod_art,
            "sequence_selected_pre_master": seq_art
        });

        // Optional stems (--emit-stems).
        if args.emit_stems {
            fs::create_dir(out_dir.join("stems"))?;
            let stem_specs: [(&str, u8, u16, &[f32], bool); 6] = [
                ("stems/sfx_bus_raw.wav", 4, 2, sfx_bus_raw_slice, false),
                (
                    "stems/sfx_bus_ducked.wav",
                    5,
                    2,
                    &sfx_bus_ducked_slice,
                    true,
                ),
                ("stems/ult_bus.wav", 4, 2, ult_bus_slice, false),
                ("stems/pre_master_mix.wav", 5, 2, pre_master_slice, true),
                (
                    "stems/complement_pre_master.wav",
                    5,
                    2,
                    &complement_pre_master,
                    true,
                ),
                ("stems/duck_envelope.wav", 5, 1, &duck_env_slice, true),
            ];
            let mut stem_map = serde_json::Map::new();
            for (rel, boundary, ch, buf, ducked) in stem_specs {
                let wav = encode_pcm_f32_wav_bytes(ch, buf)?;
                publisher.publish_sidecar(rel, &wav, false, false)?;
                let art = wav_artifact_json(
                    &WavArtifactSpec {
                        rel_path: rel,
                        provenance_class: "isolated_diagnostic_pre_master",
                        observation_boundary: boundary,
                        channels: ch,
                        sample_format: "pcm_f32le",
                        sample_frames: win_samples,
                        peak_abs_f32: peak_abs(buf),
                        dsp: WavArtifactFlags {
                            normalized: boundary != 5 || ch == 2,
                            gain_and_pan_applied: ch == 2,
                            ducking_applied: ducked,
                        },
                        provenance: WavProvenanceFlags {
                            nonlinear_master_applied: false,
                            is_diagnostic_rerender: false,
                            reconstructs_production_mix: true,
                        },
                    },
                    &wav,
                )?;
                let key = rel
                    .trim_start_matches("stems/")
                    .trim_end_matches(".wav")
                    .to_owned();
                stem_map.insert(key, art);
            }
            stems_json = Value::Object(stem_map);
        }

        // Optional prioritized actual emitted voice WAVs (--emit-voices).
        if args.emit_voices {
            fs::create_dir(out_dir.join("voices"))?;
            for rv in diag_obs.retained_voices.values() {
                let rel = format!(
                    "voices/v{:04}_f{:04}_{}.wav",
                    rv.detail.voice_ordinal,
                    rv.detail.output_frame,
                    rv.detail.kind.slug()
                );
                let wav = encode_pcm_f32_wav_bytes(1, &rv.mono)?;
                publisher.publish_sidecar(&rel, &wav, false, false)?;
                let mut art = wav_artifact_json(
                    &WavArtifactSpec {
                        rel_path: &rel,
                        provenance_class: "isolated_diagnostic_pre_master",
                        observation_boundary: 2,
                        channels: 1,
                        sample_format: "pcm_f32le",
                        sample_frames: rv.mono.len(),
                        peak_abs_f32: peak_abs(&rv.mono),
                        dsp: WavArtifactFlags {
                            normalized: true,
                            gain_and_pan_applied: false,
                            ducking_applied: false,
                        },
                        provenance: WavProvenanceFlags {
                            nonlinear_master_applied: false,
                            is_diagnostic_rerender: false,
                            reconstructs_production_mix: true,
                        },
                    },
                    &wav,
                )?;
                if let Some(obj) = art.as_object_mut() {
                    obj.insert(
                        String::from("voice_ordinal"),
                        json!(rv.detail.voice_ordinal),
                    );
                    obj.insert(String::from("origin"), json!(rv.detail.origin.as_str()));
                    obj.insert(String::from("sfx_kind"), json!(rv.detail.kind.label()));
                    obj.insert(String::from("bus"), json!(rv.detail.bus.as_str()));
                    obj.insert(String::from("output_frame"), json!(rv.detail.output_frame));
                    obj.insert(String::from("start_sample"), json!(rv.detail.start_sample));
                    obj.insert(String::from("selected"), json!(rv.selected));
                    obj.insert(
                        String::from("attribution_class"),
                        json!(rv.attribution_class),
                    );
                }
                voices_json.push(art);
            }
        }

        // Optional prioritized in-pass internal synthesis components (--emit-components).
        if args.emit_components {
            fs::create_dir(out_dir.join("components"))?;
            for rc in diag_obs.retained_components.values() {
                for comp in &rc.components {
                    let rel = format!(
                        "components/v{:04}_{}_{}.wav",
                        rc.detail.voice_ordinal,
                        rc.detail.kind.slug(),
                        comp.name
                    );
                    let wav = encode_pcm_f32_wav_bytes(1, &comp.samples)?;
                    publisher.publish_sidecar(&rel, &wav, false, false)?;
                    let mut art = wav_artifact_json(
                        &WavArtifactSpec {
                            rel_path: &rel,
                            provenance_class: "isolated_diagnostic_pre_master",
                            observation_boundary: 1,
                            channels: 1,
                            sample_format: "pcm_f32le",
                            sample_frames: comp.samples.len(),
                            peak_abs_f32: peak_abs(&comp.samples),
                            dsp: WavArtifactFlags {
                                normalized: true,
                                gain_and_pan_applied: false,
                                ducking_applied: false,
                            },
                            provenance: WavProvenanceFlags {
                                nonlinear_master_applied: false,
                                is_diagnostic_rerender: false,
                                reconstructs_production_mix: true,
                            },
                        },
                        &wav,
                    )?;
                    if let Some(obj) = art.as_object_mut() {
                        obj.insert(
                            String::from("voice_ordinal"),
                            json!(rc.detail.voice_ordinal),
                        );
                        obj.insert(String::from("sfx_kind"), json!(rc.detail.kind.label()));
                        obj.insert(String::from("component"), json!(comp.name));
                        obj.insert(
                            String::from("attribution_class"),
                            json!(rc.attribution_class),
                        );
                    }
                    components_json.push(art);
                }
            }
        }

        // Safe diagnostic audition check: never clip over-range raw pre-master into listening media.
        let raw_selected_peak = peak_abs(&selected_pre_master);
        let (audition_audio_rel, audition_audio_prov, audition_meta) = if raw_selected_peak
            > AUDITION_SAFE_PEAK
        {
            let gain_lin = AUDITION_SAFE_PEAK / raw_selected_peak;
            let gain_db = 20.0 * gain_lin.log10();
            let scaled: Vec<f32> = selected_pre_master.iter().map(|&s| s * gain_lin).collect();
            let aud_wav = encode_pcm_s16_wav_bytes(2, &scaled)?;
            let aud_rel = "sequence_selected_audition.wav";
            publisher.publish_sidecar(aud_rel, &aud_wav, false, false)?;
            let aud_art = wav_artifact_json(
                &WavArtifactSpec {
                    rel_path: aud_rel,
                    provenance_class: "diagnostic_audition_attenuated",
                    observation_boundary: 6,
                    channels: 2,
                    sample_format: "pcm_s16le",
                    sample_frames: win_samples,
                    peak_abs_f32: peak_abs(&scaled),
                    dsp: WavArtifactFlags {
                        normalized: true,
                        gain_and_pan_applied: true,
                        ducking_applied: true,
                    },
                    provenance: WavProvenanceFlags {
                        nonlinear_master_applied: false,
                        is_diagnostic_rerender: true,
                        reconstructs_production_mix: false,
                    },
                },
                &aud_wav,
            )?;
            if let Some(obj) = artifacts_json.as_object_mut() {
                obj.insert(String::from("sequence_selected_audition"), aud_art);
            }
            publisher.warnings.push(format!(
                    "raw selected pre-master peaked at {raw_selected_peak:.4} (> {AUDITION_SAFE_PEAK:.4}); attenuated by {gain_db:.2} dB into {aud_rel} for safe diagnostic audition"
                ));
            (
                aud_rel,
                "diagnostic_audition_attenuated",
                json!({
                    "attenuation_required": true,
                    "source_peak_abs_f32": raw_selected_peak,
                    "target_peak_ceiling_f32": AUDITION_SAFE_PEAK,
                    "attenuation_gain_linear": gain_lin,
                    "attenuation_gain_db": gain_db,
                    "audition_wav_path": aud_rel
                }),
            )
        } else {
            (
                "sequence_selected_pre_master.wav",
                "isolated_diagnostic_pre_master",
                json!({
                    "attenuation_required": false,
                    "source_peak_abs_f32": raw_selected_peak,
                    "target_peak_ceiling_f32": AUDITION_SAFE_PEAK,
                    "attenuation_gain_linear": 1.0,
                    "attenuation_gain_db": 0.0,
                    "audition_wav_path": Value::Null
                }),
            )
        };
        if let Some(obj) = artifacts_json.as_object_mut() {
            obj.insert(String::from("audition_safety"), audition_meta.clone());
        }

        // Optional AV synchronization with verified M7.0B preview package (--sync-vfx-dir).
        if let Some(vfx) = &verified_vfx {
            fs::create_dir(out_dir.join("sync"))?;
            let is_final_prod = audio_route_label == "direct_aac";
            let match_stage_rel = "sync/sync-match-production-sfx.part.mp4";
            let match_target_rel = "sync/sync-match-production-sfx.mp4";
            let match_stage = out_dir.join(match_stage_rel);
            let synced_match = mux_video_copy_with_audio_wav(
                &vfx.match_video_path,
                &out_dir.join("production_context_sfx.wav"),
                &match_stage,
            )?;
            publisher.publish_video(match_stage_rel, match_target_rel)?;
            let synced_match_sha = hash_file(&out_dir.join(match_target_rel))?;
            sync_videos_json.push(build_sync_video_record(
                match_target_rel,
                &vfx.match_video_path,
                &vfx.match_video_sha256,
                &vfx.match_probe,
                "production_context_sfx.wav",
                "production_sfx_mastered_pcm",
                win_samples,
                is_final_prod,
                None,
                &synced_match,
                &synced_match_sha,
            )?);

            if let (Some(diag_vid), Some(diag_sha), Some(diag_probe)) = (
                &vfx.diagnostic_video_path,
                &vfx.diagnostic_video_sha256,
                &vfx.diagnostic_probe,
            ) {
                let diag_stage_rel = "sync/sync-diagnostic-isolated.part.mp4";
                let diag_target_rel = "sync/sync-diagnostic-isolated.mp4";
                let diag_stage = out_dir.join(diag_stage_rel);
                let synced_diag = mux_video_copy_with_audio_wav(
                    diag_vid,
                    &out_dir.join(audition_audio_rel),
                    &diag_stage,
                )?;
                publisher.publish_video(diag_stage_rel, diag_target_rel)?;
                let synced_diag_sha = hash_file(&out_dir.join(diag_target_rel))?;
                sync_videos_json.push(build_sync_video_record(
                    diag_target_rel,
                    diag_vid,
                    diag_sha,
                    diag_probe,
                    audition_audio_rel,
                    audition_audio_prov,
                    win_samples,
                    false,
                    Some(&audition_meta),
                    &synced_diag,
                    &synced_diag_sha,
                )?);
            }
        }

        replay_verification_json = json!({
            "simulation_hashes_matched": true,
            "events_matched": true,
            "presentation_timeline_matched": true,
            "full_mastered_sfx_pcm_matched": true,
            "sliced_production_pcm_matched": sliced_pcm_matched,
            "source_pcm_sha256": source_pcm_sha256,
            "current_pcm_sha256": verifier.observed_pcm_sha256,
            "source_slice_pcm_sha256": src_slice_sha,
            "current_slice_pcm_sha256": prod_ctx_pcm_sha,
            "pre_master_bus_reconstruction_max_abs_err_f32": bus_err.max_abs,
            "pre_master_bus_reconstruction_max_rel_err_f32": bus_err.max_rel,
            "pre_master_bus_reconstruction_rms_err_f64": bus_err.rms,
            "selected_plus_complement_max_abs_err_f32": sel_err.max_abs,
            "selected_plus_complement_max_rel_err_f32": sel_err.max_rel,
            "selected_plus_complement_rms_err_f64": sel_err.rms
        });
        window_extra_json = json!({
            "duck_window_starts_global": track.duck_starts(),
            "case_a_tail_fade_samples": track.tail_fade_samples(),
            "pre_window_overlapping_voice_count": diag_obs.pre_window_overlapping_voices,
            "voice_tails_clipped": diag_obs.clipped_voice_tails
        });
        omitted_voices_json = diag_obs.omitted_voice_exports;
        omitted_components_json = diag_obs.omitted_component_exports;
        Ok(())
    })();

    let _ = publisher.sync_sidecar_usage_from_disk();
    let mut errors = publisher.errors.clone();
    if let Err(err) = &outcome {
        errors.push(err.to_string());
    }
    let status = if outcome.is_err() {
        "FAILED"
    } else if !errors.is_empty() {
        "PARTIAL"
    } else {
        "COMPLETE"
    };
    let contestant = config
        .contestants
        .iter()
        .find(|c| c.id == occurrence.runner_id);
    let win_frames = window.last_frame - window.first_frame + 1;
    let start_sample = window.first_frame.saturating_mul(SAMPLES_PER_TICK as u64);
    let end_sample = window
        .last_frame
        .saturating_add(1)
        .saturating_mul(SAMPLES_PER_TICK as u64);

    let manifest_out = json!({
        "audio_preview_schema_version": AUDIO_PREVIEW_SCHEMA_VERSION,
        "mode": args.mode.as_str(),
        "status": status,
        "source_capture": {
            "path": display_clean_path(&source_dir),
            "capture_schema_version": manifest["capture_schema_version"],
            "manifest_sha256": manifest_sha256,
            "configuration_fingerprint": manifest["configuration_fingerprint"]["value"],
            "effective_seed": seed,
            "source_state_hash": expected_hash,
            "source_pcm_sha256": source_pcm_sha256,
            "source_audio_route": audio_route_label,
            "checksum_verified": source_checksum_verified
        },
        "source_vfx_preview": verified_vfx.as_ref().map(|v| json!({
            "path": display_clean_path(&v.dir),
            "manifest_sha256": v.manifest_sha256,
            "diagnostic_view": v.diagnostic_view,
            "frame_range_global": [v.first_global_frame, v.last_global_frame],
            "local_frame_count": v.local_frame_count
        })),
        "current_tool": tool_meta,
        "effective_settings": {
            "mode": args.mode.as_str(),
            "include_movement_sfx": args.include_movement_sfx,
            "include_eliminations": !args.exclude_eliminations,
            "emit_voices": args.emit_voices,
            "emit_stems": args.emit_stems,
            "emit_components": args.emit_components,
            "sync_vfx_enabled": verified_vfx.is_some(),
            "source_export_settings": manifest["export_settings"],
            "source_effective_export_settings": manifest["effective_export_settings"]
        },
        "selection": {
            "runner_id": occurrence.runner_id,
            "weapon_id": contestant.map(|c| c.weapon.id.as_str()),
            "weapon_display_name": contestant.map(|c| c.weapon.display_name.as_str()),
            "role": contestant.map(|c| format!("{:?}", c.role).to_ascii_lowercase()),
            "activation_ordinal": occurrence.ordinal,
            "signature_kind": occurrence.kind,
            "source_index": occurrence.source_index,
            "simulation_tick": occurrence.tick,
            "original_event_ordinal": occurrence.event_ordinal,
            "end_source_index": occurrence.end_source_index,
            "end_tick": occurrence.end_tick,
            "state_hash": occurrence.state_hash,
            "empowered_at_activation": occurrence.empowered_at_activation,
            "empowered_any": occurrence.empowered_any
        },
        "window": {
            "first_global_frame": window.first_frame,
            "last_global_frame": window.last_frame,
            "local_frame_count": win_frames,
            "start_sample_frame": start_sample,
            "end_sample_frame": end_sample,
            "sample_frame_count": end_sample.saturating_sub(start_sample),
            "sample_rate": AUDIO_SAMPLE_RATE,
            "fps": 60,
            "samples_per_frame": SAMPLES_PER_TICK,
            "clipped_by_max_frames": window.clipped_by_max_frames,
            "truncation_reason": window.truncation_reason,
            "audio_history": window_extra_json
        },
        "replay_verification": replay_verification_json,
        "artifacts": artifacts_json,
        "stems": stems_json,
        "emitted_voices": voices_json,
        "components": components_json,
        "sync_videos": sync_videos_json,
        "omitted_voice_exports": omitted_voices_json,
        "omitted_component_exports": omitted_components_json,
        "attributions": {
            "activation_to_occurrence": "proven",
            "melee_impact_to_cast": Value::Null,
            "projectile_to_cast": Value::Null,
            "fallback_ko_punch": "unattributed_fallback",
            "runner_context_note": "Combat, projectile, enrage, and elimination cues linked by runner/owner/killer ID only; cast_id is not exposed by SimEvent."
        },
        "limits": {
            "sidecar_quota_bytes": SIDECAR_QUOTA_BYTES,
            "manifest_reserve_bytes": MANIFEST_RESERVE_BYTES,
            "max_timeline_bytes": MAX_TIMELINE_BYTES,
            "max_timeline_records": MAX_TIMELINE_RECORDS,
            "max_window_frames": max_frames,
            "max_emitted_voice_files": MAX_EMITTED_VOICE_FILES,
            "max_component_files": MAX_COMPONENT_FILES
        },
        "resource_usage_before_manifest_bytes": publisher.written_sidecar_bytes,
        "retained_staging_files": publisher.retained_staging_files,
        "warnings": publisher.warnings,
        "errors_and_truncation": errors,
        "limitations": [
            "Pre-master stems and voices are IEEE Float32 WAVs without MasterBus processing; mastering stems independently does not sum to production_context_sfx.wav.",
            "When source_audio_route is automix_input, production_context_sfx.wav represents pre-automix procedural SFX (excluding BGM, announcer, sidechain, loudnorm, lowpass, and limiter).",
            "Synchronized MP4 files use lossy AAC for human/agent audition and are never used as a PCM parity oracle."
        ]
    });
    let manifest_bytes = serde_json::to_vec_pretty(&manifest_out)?;
    publisher.publish_sidecar("audio-preview-manifest.json", &manifest_bytes, true, true)?;
    outcome?;
    ensure!(
        publisher.errors.is_empty(),
        "audio preview completed with errors: {}",
        publisher.errors.join("; ")
    );
    println!(
        "SFX_PREVIEW_PACKAGE mode={} status=COMPLETE out_dir={} frames={}..{} voices={} components={} sync_videos={}",
        args.mode.as_str(),
        out_dir.display(),
        window.first_frame,
        window.last_frame,
        voices_json.len(),
        components_json.len(),
        sync_videos_json.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim_core::SimEvent;
    use sim_render::AudioTrack;
    use sim_render::audio_diag::AudioBatchContext;
    use sim_render::capture::AudioBatchKind;
    use sim_render::hitstop::HitstopTier;

    fn test_observer_args() -> SfxPreviewArgs {
        SfxPreviewArgs {
            out: None,
            seed: 48_209,
            recipe: None,
            capture: None,
            out_dir: None,
            pitch: 1.0,
            intensity: 0.0,
            gain: 1.0,
            pan: 0.0,
            emit_mastered_audition: false,
            runner_id: None,
            activation_ordinal: None,
            expect_kind: None,
            expect_tick: None,
            mode: AudioPreviewMode::RunnerContext,
            pre_frames: None,
            post_frames: None,
            frames_global: None,
            include_movement_sfx: false,
            exclude_eliminations: false,
            emit_voices: true,
            emit_stems: false,
            emit_components: true,
            sync_vfx_dir: None,
        }
    }

    #[test]
    fn bounded_observer_evicts_low_priority_voices_and_preserves_activation_under_32_cap() {
        let window = AudioClipWindow {
            first_frame: 0,
            last_frame: 30,
            clipped_by_max_frames: false,
            truncation_reason: None,
        };
        let occ = Occurrence {
            runner_id: String::from("boss"),
            ordinal: 1,
            source_index: 5,
            tick: 6,
            event_ordinal: 40,
            kind: String::from("guillotine_rampage"),
            first_frame: 5,
            last_frame: 20,
            activation_frame: Some(5),
            end_tick: Some(21),
            end_source_index: Some(20),
            state_hash: String::new(),
            empowered_at_activation: false,
            empowered_any: false,
            empowered_transitions: Vec::new(),
            phase_transitions: Vec::new(),
        };
        let args = test_observer_args();
        // 40 distinct low-priority wall bounces followed by Tier-0 boss UltimateActivated.
        let mut sim_events = Vec::new();
        let mut json_events = Vec::new();
        for idx in 0..40_usize {
            let runner = format!("other_{idx}");
            sim_events.push(SimEvent::WallBounce {
                tick: 6,
                runner_id: runner.clone(),
                position: [0.0, 0.0],
                speed: 11.0,
            });
            json_events.push(json!({
                "source_index": 5,
                "original_event_ordinal": idx,
                "event": {"kind": "wall_bounce", "runner_id": runner}
            }));
        }
        sim_events.push(SimEvent::UltimateActivated {
            tick: 6,
            runner_id: String::from("boss"),
            ultimate_name: String::from("Guillotine Rampage"),
            duration_ticks: 52,
            position: [0.0, 0.0],
        });
        json_events.push(json!({
            "source_index": 5,
            "original_event_ordinal": 40,
            "event": {"kind": "ultimate_activated", "runner_id": "boss"}
        }));

        let mut obs = BoundedAudioDiagObserver::new(&window, &occ, &args, &json_events);
        let mut track = AudioTrack::with_seed(40, 48_209);
        let ordinals: Vec<usize> = (0..sim_events.len()).collect();
        track.mix_frame_events_detailed(
            &AudioBatchContext {
                source_index: 5,
                mixer_batch_ordinal: 0,
                batch_kind: AudioBatchKind::All,
                output_frame: 5,
                arena_half_width: 6.0,
                tier: HitstopTier::None,
            },
            &sim_events,
            &ordinals,
            &mut obs,
        );

        assert_eq!(obs.retained_voices.len(), MAX_EMITTED_VOICE_FILES);
        assert!(
            obs.retained_voices.keys().any(|&(tier, _)| tier == 0),
            "Tier-0 activation voice must evict lower-priority voices and stay retained"
        );
        assert!(obs.retained_component_file_count <= MAX_COMPONENT_FILES);
        assert!(
            obs.retained_components.keys().any(|&(tier, _)| tier == 0),
            "Tier-0 activation components must stay retained under 32-file cap"
        );
        assert_eq!(
            obs.omitted_voice_exports.len(),
            41 - obs.retained_voices.len()
        );
        assert_eq!(
            obs.omitted_component_exports.len(),
            41 - obs.retained_components.len(),
            "every omitted voice must be recorded in omitted_component_exports even when want_components skipped synthesis"
        );
    }

    #[test]
    fn runner_context_retains_pre_window_overlapping_enrage_tail() {
        let window = AudioClipWindow {
            first_frame: 5,
            last_frame: 20,
            clipped_by_max_frames: false,
            truncation_reason: None,
        };
        let occ = Occurrence {
            runner_id: String::from("executioner_axe"),
            ordinal: 1,
            source_index: 0,
            tick: 1,
            event_ordinal: 1,
            kind: String::from("guillotine_rampage"),
            first_frame: 0,
            last_frame: 20,
            activation_frame: Some(0),
            end_tick: Some(21),
            end_source_index: Some(20),
            state_hash: String::new(),
            empowered_at_activation: true,
            empowered_any: true,
            empowered_transitions: Vec::new(),
            phase_transitions: Vec::new(),
        };
        let args = test_observer_args();
        let sim_events = [
            SimEvent::Enraged {
                tick: 1,
                runner_id: String::from("executioner_axe"),
                hp_ratio: 0.45,
                position: [0.0, 0.0],
            },
            SimEvent::UltimateActivated {
                tick: 1,
                runner_id: String::from("executioner_axe"),
                ultimate_name: String::from("Guillotine Rampage"),
                duration_ticks: 52,
                position: [0.0, 0.0],
            },
        ];
        let json_events = [
            json!({
                "source_index": 0,
                "original_event_ordinal": 0,
                "event": {"kind": "enraged", "runner_id": "executioner_axe"}
            }),
            json!({
                "source_index": 0,
                "original_event_ordinal": 1,
                "event": {"kind": "ultimate_activated", "runner_id": "executioner_axe"}
            }),
        ];
        let mut obs = BoundedAudioDiagObserver::new(&window, &occ, &args, &json_events);
        let mut track = AudioTrack::with_seed(30, 48_209);
        track.mix_frame_events_detailed(
            &AudioBatchContext {
                source_index: 0,
                mixer_batch_ordinal: 0,
                batch_kind: AudioBatchKind::All,
                output_frame: 0,
                arena_half_width: 6.0,
                tier: HitstopTier::None,
            },
            &sim_events,
            &[0, 1],
            &mut obs,
        );
        assert_eq!(obs.pre_window_overlapping_voices, 2);
        assert_eq!(obs.voice_records.len(), 2);
        assert!(
            obs.voice_records
                .iter()
                .all(|rec| rec["selected"].as_bool() == Some(true)),
            "both pre-window overlapping Enraged and UltimateActivated tails must remain selected in runner-context"
        );
    }

    #[test]
    fn protected_path_guard_blocks_immutable_subdir_and_existing_directory() {
        let tmp = std::env::temp_dir().join(format!(
            "kurok_sfx_path_guard_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let protected = tmp.join("immutable_root");
        let _ = fs::create_dir_all(&protected);
        let bad_child = protected.join("attempt");
        assert!(ensure_safe_exclusive_out_dir(&bad_child, &[&protected]).is_err());
        assert!(!bad_child.exists());

        #[cfg(windows)]
        {
            let upper_alias = tmp.join("IMMUTABLE_ROOT").join("attempt_upper");
            assert!(ensure_safe_exclusive_out_dir(&upper_alias, &[&protected]).is_err());
            assert!(!upper_alias.exists());
        }

        let ok_dir = tmp.join("ok_exclusive");
        assert!(ensure_safe_exclusive_out_dir(&ok_dir, &[&protected]).is_ok());
        assert!(ensure_safe_exclusive_out_dir(&ok_dir, &[&protected]).is_err());
        let _ = fs::remove_dir_all(&tmp);
    }
}
