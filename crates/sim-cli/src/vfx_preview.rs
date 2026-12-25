//! Occurrence selection, replay verification, and diagnostic packaging for Signature VFX previews.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail, ensure};
use clap::{Args, ValueEnum};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub(crate) const SIDECAR_QUOTA_BYTES: u64 = 256 * 1024 * 1024;
pub(crate) const MANIFEST_RESERVE_BYTES: u64 = 1024 * 1024;
pub(crate) const MAX_TIMELINE_BYTES: u64 = 32 * 1024 * 1024;
pub(crate) const MAX_TIMELINE_RECORDS: usize = 100_000;
const MAX_CLIP_FRAMES: u64 = 300;
const MAX_RAW_RGBA_FRAMES: usize = 16;
pub(crate) const DEFAULT_PRE_FRAMES: u64 = 15;
pub(crate) const DEFAULT_POST_FRAMES: u64 = 30;
const PRESENTATION_FRAME_KINDS: [&str; 5] = [
    "base",
    "hold",
    "pre_shatter_hold",
    "shatter",
    "interpolated",
];
const CONTEXT_COMBAT_EVENT_KINDS: [&str; 5] = [
    "impact",
    "projectile_hit",
    "parry",
    "wall_slam",
    "eliminated",
];

/// Options for a diagnostic view of one observed Signature activation.
#[derive(Debug, Args)]
pub(crate) struct PreviewArgs {
    /// Completed production capture directory.
    #[arg(long)]
    pub capture: PathBuf,
    /// Fighter identity in the production match.
    #[arg(long)]
    pub runner_id: String,
    /// One-based activation ordinal for the selected fighter.
    #[arg(long)]
    pub activation_ordinal: u64,
    /// View to generate.
    #[arg(long, value_enum)]
    pub view: PreviewView,
    /// Exclusive destination directory.
    #[arg(long)]
    pub out_dir: PathBuf,
    /// Optional output aspect ratio, defaulting to the source capture.
    #[arg(long)]
    pub aspect: Option<String>,
    /// Assert the expected serialized Signature kind.
    #[arg(long)]
    pub expect_kind: Option<String>,
    /// Assert the simulation tick of activation.
    #[arg(long)]
    pub expect_tick: Option<u64>,
    /// Number of presentation frames to retain before the activation.
    #[arg(long, conflicts_with = "frames_global")]
    pub pre_frames: Option<u64>,
    /// Number of presentation frames to retain after the cast.
    #[arg(long, conflicts_with = "frames_global")]
    pub post_frames: Option<u64>,
    /// Inclusive zero-based global frame interval, written as START..END.
    #[arg(long)]
    pub frames_global: Option<String>,
    /// Add owner projectiles or global dynamic effects as context.
    #[arg(long, value_enum)]
    pub context: Vec<PreviewContext>,
    /// Show an additional fighter in isolated view.
    #[arg(long)]
    pub context_runner: Option<String>,
}

/// Available preview views.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum PreviewView {
    Match,
    IsolatedCast,
    OverlayOnly,
}

impl PreviewView {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Match => "match",
            Self::IsolatedCast => "isolated-cast",
            Self::OverlayOnly => "overlay-only",
        }
    }

    const fn render_mode(self) -> sim_render::PreviewViewMode {
        match self {
            Self::Match => sim_render::PreviewViewMode::Match,
            Self::IsolatedCast => sim_render::PreviewViewMode::IsolatedCast,
            Self::OverlayOnly => sim_render::PreviewViewMode::OverlayOnly,
        }
    }
}

/// Additional contextual layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, ValueEnum)]
pub(crate) enum PreviewContext {
    OwnerProjectiles,
    GlobalFx,
}

impl PreviewContext {
    const fn as_str(self) -> &'static str {
        match self {
            Self::OwnerProjectiles => "owner-projectiles",
            Self::GlobalFx => "global-fx",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PhaseTransition {
    pub phase: String,
    pub step_index: u64,
    pub empowered: bool,
    pub source_index: u64,
    pub simulation_tick: u64,
    pub first_output_frame: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EmpoweredTransition {
    pub source_index: u64,
    pub simulation_tick: u64,
    pub first_output_frame: Option<u64>,
    pub from: bool,
    pub to: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Occurrence {
    pub runner_id: String,
    pub ordinal: u64,
    pub source_index: u64,
    pub tick: u64,
    pub event_ordinal: u64,
    pub kind: String,
    pub first_frame: u64,
    pub last_frame: u64,
    pub activation_frame: Option<u64>,
    pub end_tick: Option<u64>,
    pub end_source_index: Option<u64>,
    pub state_hash: String,
    pub empowered_at_activation: bool,
    pub empowered_any: bool,
    pub empowered_transitions: Vec<EmpoweredTransition>,
    pub phase_transitions: Vec<PhaseTransition>,
}

#[derive(Clone, Copy)]
struct FileOps {
    hard_link: fn(&Path, &Path) -> io::Result<()>,
    remove_file: fn(&Path) -> io::Result<()>,
    sync_file: fn(&mut File) -> io::Result<()>,
}

impl Default for FileOps {
    fn default() -> Self {
        Self {
            hard_link: |src, dst| fs::hard_link(src, dst),
            remove_file: |path| fs::remove_file(path),
            sync_file: |file| file.flush().and_then(|()| file.sync_all()),
        }
    }
}

pub(crate) struct PreviewPublisher {
    pub(crate) dir: PathBuf,
    limit: u64,
    reserve: u64,
    pub(crate) written_sidecar_bytes: u64,
    raw_rgba_limit: usize,
    raw_rgba_written: usize,
    ops: FileOps,
    pub(crate) errors: Vec<String>,
    pub(crate) warnings: Vec<String>,
    pub(crate) retained_staging_files: BTreeSet<String>,
}

impl PreviewPublisher {
    pub(crate) fn new(dir: PathBuf, limit: u64, reserve: u64, raw_rgba_limit: usize) -> Self {
        Self::with_ops(dir, limit, reserve, raw_rgba_limit, FileOps::default())
    }

    fn with_ops(
        dir: PathBuf,
        limit: u64,
        reserve: u64,
        raw_rgba_limit: usize,
        ops: FileOps,
    ) -> Self {
        Self {
            dir,
            limit,
            reserve,
            written_sidecar_bytes: 0,
            raw_rgba_limit,
            raw_rgba_written: 0,
            ops,
            errors: Vec::new(),
            warnings: Vec::new(),
            retained_staging_files: BTreeSet::new(),
        }
    }

    pub(crate) fn publish_sidecar(
        &mut self,
        rel_path: &str,
        bytes: &[u8],
        required: bool,
        preserve_stage_on_err: bool,
    ) -> io::Result<()> {
        let size =
            u64::try_from(bytes.len()).map_err(|_| io::Error::other("artifact exceeds u64"))?;
        let reserved = if required { 0 } else { self.reserve };
        if self
            .written_sidecar_bytes
            .saturating_add(size)
            .saturating_add(reserved)
            > self.limit
        {
            return Err(io::Error::other("preview sidecar quota exceeded"));
        }
        let target = self.dir.join(rel_path);
        let stage_rel = format!("{rel_path}.part");
        let stage = self.dir.join(&stage_rel);
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&stage)?;
        let write_result = file
            .write_all(bytes)
            .and_then(|()| (self.ops.sync_file)(&mut file));
        drop(file);
        if let Err(error) = write_result {
            self.account_failed_stage(&stage, &stage_rel, size, preserve_stage_on_err);
            return Err(error);
        }
        if let Err(error) = (self.ops.hard_link)(&stage, &target) {
            let preserve = preserve_stage_on_err && error.kind() != io::ErrorKind::AlreadyExists;
            self.account_failed_stage(&stage, &stage_rel, size, preserve);
            return Err(error);
        }
        self.written_sidecar_bytes = self.written_sidecar_bytes.saturating_add(size);
        if required {
            self.reserve = self.reserve.saturating_sub(size);
        }
        if let Err(error) = (self.ops.remove_file)(&stage) {
            self.retained_staging_files.insert(stage_rel.clone());
            self.errors.push(format!(
                "remove staging {stage_rel} after publishing {rel_path}: {error}"
            ));
        }
        Ok(())
    }

    fn publish_raw_rgba(&mut self, rel_path: &str, rgba: &[u8]) -> io::Result<()> {
        if self.raw_rgba_written >= self.raw_rgba_limit {
            return Err(io::Error::other(format!(
                "raw RGBA frame budget exceeded (max {})",
                self.raw_rgba_limit
            )));
        }
        self.publish_sidecar(rel_path, rgba, false, false)?;
        self.raw_rgba_written = self.raw_rgba_written.saturating_add(1);
        Ok(())
    }

    pub(crate) fn publish_video(&mut self, staging_rel: &str, target_rel: &str) -> io::Result<()> {
        let staging = self.dir.join(staging_rel);
        let target = self.dir.join(target_rel);
        let mut file = OpenOptions::new().write(true).open(&staging)?;
        let sync_result = (self.ops.sync_file)(&mut file);
        drop(file);
        if let Err(error) = sync_result {
            let _ = (self.ops.remove_file)(&staging);
            if staging.exists() {
                self.retained_staging_files.insert(staging_rel.to_owned());
            }
            return Err(error);
        }
        if let Err(error) = (self.ops.hard_link)(&staging, &target) {
            if error.kind() != io::ErrorKind::AlreadyExists {
                self.retained_staging_files.insert(staging_rel.to_owned());
            }
            return Err(error);
        }
        if let Err(error) = (self.ops.remove_file)(&staging) {
            self.retained_staging_files.insert(staging_rel.to_owned());
            self.errors.push(format!(
                "remove staging {staging_rel} after publishing {target_rel}: {error}"
            ));
        }
        Ok(())
    }

    fn account_failed_stage(
        &mut self,
        stage: &Path,
        stage_rel: &str,
        expected_max: u64,
        preserve: bool,
    ) {
        let kept = if preserve {
            true
        } else {
            (self.ops.remove_file)(stage).is_err()
        };
        if kept {
            self.retained_staging_files.insert(stage_rel.to_owned());
            let remaining = fs::metadata(stage)
                .map_or(expected_max, |metadata| metadata.len().min(expected_max));
            self.written_sidecar_bytes = self.written_sidecar_bytes.saturating_add(remaining);
        }
    }

    pub(crate) fn sync_sidecar_usage_from_disk(&mut self) -> io::Result<u64> {
        let mut total = 0_u64;
        let mut stack = vec![self.dir.clone()];
        while let Some(dir) = stack.pop() {
            for entry in fs::read_dir(&dir)? {
                let entry = entry?;
                let path = entry.path();
                let meta = entry.metadata()?;
                if meta.is_dir() {
                    stack.push(path);
                } else if meta.is_file()
                    && !path
                        .extension()
                        .and_then(|ext| ext.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4"))
                {
                    total = total.saturating_add(meta.len());
                }
            }
        }
        self.written_sidecar_bytes = total;
        Ok(total)
    }
}

fn is_presentation_frame_kind(kind: &str) -> bool {
    PRESENTATION_FRAME_KINDS.contains(&kind)
}

pub(crate) fn records(path: &Path) -> Result<Vec<Value>> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    ensure!(
        file.metadata()?.len() <= MAX_TIMELINE_BYTES,
        "timeline exceeds byte limit: {}",
        path.display()
    );
    let mut result = Vec::new();
    for line in BufReader::new(file).lines() {
        ensure!(
            result.len() < MAX_TIMELINE_RECORDS,
            "timeline record limit exceeded"
        );
        let line = line?;
        result.push(
            serde_json::from_str(&line).with_context(|| {
                format!("invalid record {} in {}", result.len(), path.display())
            })?,
        );
    }
    Ok(result)
}

#[allow(clippy::indexing_slicing)]
fn candidate_summary(events: &[Value], simulation: &[Value]) -> String {
    let mut kinds: BTreeMap<(String, u64), String> = BTreeMap::new();
    for record in simulation {
        if let Some(effects) = record["signature_effects"].as_array() {
            for entry in effects {
                if let (Some(runner), Some(ordinal), Some(kind)) = (
                    entry["effect"]["runner_id"].as_str(),
                    entry["activation_ordinal"].as_u64(),
                    entry["effect"]["kind"].as_str(),
                ) {
                    kinds
                        .entry((runner.to_owned(), ordinal))
                        .or_insert_with(|| kind.to_owned());
                }
            }
        }
    }
    let mut items = Vec::new();
    for record in events {
        if record["event"]["kind"].as_str() != Some("ultimate_activated") {
            continue;
        }
        let runner = record["event"]["runner_id"].as_str().unwrap_or("?");
        let ordinal = record["activation_ordinal"].as_u64().unwrap_or(0);
        let tick = record["simulation_tick"].as_u64().unwrap_or(0);
        let kind = kinds
            .get(&(runner.to_owned(), ordinal))
            .map_or("unknown", String::as_str);
        items.push(format!("{runner}#{ordinal} ({kind}, tick {tick})"));
    }
    if items.is_empty() {
        String::from("none")
    } else {
        items.join(", ")
    }
}

/// Resolve one per-runner activation against the recorded presentation schedule.
#[allow(clippy::indexing_slicing)] // serde_json object lookup returns null for missing fields.
pub(crate) fn resolve_occurrence(
    capture: &Path,
    runner_id: &str,
    ordinal: u64,
) -> Result<Occurrence> {
    let manifest: Value = serde_json::from_reader(
        File::open(capture.join("manifest.json")).context("open capture manifest")?,
    )?;
    ensure!(
        manifest["capture_schema_version"].as_u64() == Some(1)
            && manifest["status"].as_str() == Some("COMPLETE"),
        "capture must be COMPLETE schema version 1"
    );
    let config: sim_core::MatchConfig = serde_json::from_reader(
        File::open(capture.join("resolved-config.json")).context("open resolved configuration")?,
    )?;
    let config_value = serde_json::to_value(config)?;
    let seed = manifest["effective_seed"]
        .as_u64()
        .context("missing effective seed")?;
    ensure!(
        manifest["configuration_fingerprint"]["version"].as_u64() == Some(1),
        "unsupported configuration fingerprint version"
    );
    let fingerprint = crate::capture::compute_config_fingerprint(
        &config_value,
        seed,
        &manifest["export_settings"],
    )?;
    ensure!(
        manifest["configuration_fingerprint"]["value"].as_str() == Some(fingerprint.as_str()),
        "configuration fingerprint mismatch"
    );
    let mut timeline_bytes = 0_u64;
    for name in ["events.jsonl", "simulation.jsonl", "presentation.jsonl"] {
        timeline_bytes = timeline_bytes
            .checked_add(fs::metadata(capture.join(name))?.len())
            .context("timeline byte count overflow")?;
    }
    ensure!(
        timeline_bytes <= MAX_TIMELINE_BYTES,
        "combined timeline byte limit exceeded"
    );
    let events = records(&capture.join("events.jsonl"))?;
    let simulation = records(&capture.join("simulation.jsonl"))?;
    let presentation = records(&capture.join("presentation.jsonl"))?;
    resolve_records(&events, &simulation, &presentation, runner_id, ordinal)
}

#[allow(clippy::indexing_slicing, clippy::too_many_lines)] // serde_json lookup is null-safe.
fn resolve_records(
    events: &[Value],
    simulation: &[Value],
    presentation: &[Value],
    runner_id: &str,
    ordinal: u64,
) -> Result<Occurrence> {
    let candidates = candidate_summary(events, simulation);
    ensure!(
        ordinal > 0,
        "activation ordinal must be at least 1 (available: {candidates})"
    );
    let matches: Vec<_> = events
        .iter()
        .filter(|record| {
            record["event"]["kind"].as_str() == Some("ultimate_activated")
                && record["event"]["runner_id"].as_str() == Some(runner_id)
                && record["activation_ordinal"].as_u64() == Some(ordinal)
        })
        .collect();
    ensure!(
        matches.len() == 1,
        "expected 1 activation for `{runner_id}` ordinal {ordinal}, found {} (available: {candidates})",
        matches.len()
    );
    let activation = matches.first().context("missing activation")?;
    let source_index = activation["source_index"]
        .as_u64()
        .context("missing source index")?;
    let tick = activation["simulation_tick"]
        .as_u64()
        .context("missing activation tick")?;
    let event_ordinal = activation["original_event_ordinal"]
        .as_u64()
        .context("missing event ordinal")?;

    let mut first_frame_by_source: BTreeMap<u64, u64> = BTreeMap::new();
    for record in presentation {
        let Some(kind) = record["kind"].as_str() else {
            continue;
        };
        if !is_presentation_frame_kind(kind) {
            continue;
        }
        if let (Some(src), Some(frame)) = (
            record["source_index"].as_u64(),
            record["output_frame"].as_u64(),
        ) {
            first_frame_by_source.entry(src).or_insert(frame);
        }
    }

    let mut kind: Option<String> = None;
    let mut source_indices = BTreeSet::new();
    let mut state_hash: Option<String> = None;
    let mut empowered_at_activation: Option<bool> = None;
    let mut empowered_any = false;
    let mut prev_empowered: Option<bool> = None;
    let mut empowered_transitions = Vec::new();
    let mut prev_marker: Option<(String, u64, bool)> = None;
    let mut phase_transitions = Vec::new();

    for record in simulation {
        let rec_source = record["source_index"]
            .as_u64()
            .context("missing source index in simulation record")?;
        let rec_tick = record["simulation_tick"]
            .as_u64()
            .unwrap_or(rec_source.saturating_add(1));
        let Some(effects) = record["signature_effects"].as_array() else {
            bail!("missing signature effects in simulation record");
        };
        for entry in effects {
            if entry["effect"]["runner_id"].as_str() == Some(runner_id)
                && entry["activation_ordinal"].as_u64() == Some(ordinal)
            {
                let candidate = entry["effect"]["kind"]
                    .as_str()
                    .context("missing signature kind")?;
                ensure!(
                    kind.as_deref().is_none_or(|value| value == candidate),
                    "inconsistent signature kind for `{runner_id}` ordinal {ordinal}"
                );
                kind = Some(candidate.to_owned());
                source_indices.insert(rec_source);

                let phase = entry["effect"]["phase"]
                    .as_str()
                    .unwrap_or("unknown")
                    .to_owned();
                let step_index = entry["effect"]["step_index"].as_u64().unwrap_or(0);
                let empowered = entry["effect"]["empowered"].as_bool().unwrap_or(false);
                if rec_source == source_index {
                    state_hash = record["state_hash_sha256"].as_str().map(str::to_owned);
                    empowered_at_activation = Some(empowered);
                }
                empowered_any |= empowered;
                if let Some(previous) = prev_empowered
                    && previous != empowered
                {
                    empowered_transitions.push(EmpoweredTransition {
                        source_index: rec_source,
                        simulation_tick: rec_tick,
                        first_output_frame: first_frame_by_source.get(&rec_source).copied(),
                        from: previous,
                        to: empowered,
                    });
                }
                prev_empowered = Some(empowered);
                let marker = (phase.clone(), step_index, empowered);
                if prev_marker.as_ref() != Some(&marker) {
                    phase_transitions.push(PhaseTransition {
                        phase,
                        step_index,
                        empowered,
                        source_index: rec_source,
                        simulation_tick: rec_tick,
                        first_output_frame: first_frame_by_source.get(&rec_source).copied(),
                    });
                    prev_marker = Some(marker);
                }
            }
        }
    }
    let kind = kind.with_context(|| {
        format!(
            "activation `{runner_id}` ordinal {ordinal} has no matching signature effect (available: {candidates})"
        )
    })?;
    ensure!(
        source_indices.contains(&source_index),
        "activation `{runner_id}` ordinal {ordinal} has no signature effect at source index {source_index}"
    );
    let frames: Vec<u64> = presentation
        .iter()
        .filter_map(|record| {
            let rec_kind = record["kind"].as_str()?;
            if !is_presentation_frame_kind(rec_kind) {
                return None;
            }
            let source = record["source_index"].as_u64()?;
            source_indices
                .contains(&source)
                .then(|| record["output_frame"].as_u64())
                .flatten()
        })
        .collect();
    let first_frame = *frames.first().with_context(|| {
        format!(
            "occurrence `{runner_id}` ordinal {ordinal} is absent from presentation (fully trimmed; available: {candidates})"
        )
    })?;
    let last_frame = *frames
        .last()
        .context("occurrence is absent from presentation")?;
    let activation_frame = first_frame_by_source.get(&source_index).copied();
    let end_event = events.iter().find(|record| {
        record["event"]["kind"].as_str() == Some("ultimate_ended")
            && record["event"]["runner_id"].as_str() == Some(runner_id)
            && record["activation_ordinal"].as_u64() == Some(ordinal)
    });
    let end_tick = end_event.and_then(|record| record["simulation_tick"].as_u64());
    let end_source_index = end_event.and_then(|record| record["source_index"].as_u64());

    Ok(Occurrence {
        runner_id: runner_id.to_owned(),
        ordinal,
        source_index,
        tick,
        event_ordinal,
        kind,
        first_frame,
        last_frame,
        activation_frame,
        end_tick,
        end_source_index,
        state_hash: state_hash.unwrap_or_default(),
        empowered_at_activation: empowered_at_activation.unwrap_or(false),
        empowered_any,
        empowered_transitions,
        phase_transitions,
    })
}

/// Compares the production preparation pass with the original captured simulation, timeline, and PCM.
pub(crate) struct ReplayVerifier {
    simulation: Vec<Value>,
    events: Vec<Value>,
    presentation: Vec<Value>,
    expected_pcm_sha256: Option<String>,
    next_simulation: usize,
    next_event: usize,
    timeline_verified: bool,
    errors: Vec<String>,
    pub adapter: Option<(String, String)>,
    pub observed_pcm_sha256: Option<String>,
    pub observed_audio_route: Option<&'static str>,
}

impl ReplayVerifier {
    pub fn new(capture: &Path, expected_pcm_sha256: Option<String>) -> Result<Self> {
        Ok(Self {
            simulation: records(&capture.join("simulation.jsonl"))?,
            events: records(&capture.join("events.jsonl"))?,
            presentation: records(&capture.join("presentation.jsonl"))?
                .into_iter()
                .filter(|record| {
                    record["kind"]
                        .as_str()
                        .is_some_and(is_presentation_frame_kind)
                })
                .collect(),
            expected_pcm_sha256,
            next_simulation: 0,
            next_event: 0,
            timeline_verified: false,
            errors: Vec::new(),
            adapter: None,
            observed_pcm_sha256: None,
            observed_audio_route: None,
        })
    }

    pub fn finish(&self) -> Result<()> {
        self.finish_inner(true)
    }

    pub fn finish_headless(&self) -> Result<()> {
        self.finish_inner(false)
    }

    fn finish_inner(&self, require_adapter: bool) -> Result<()> {
        ensure!(
            self.errors.is_empty(),
            "replay mismatch: {}",
            self.errors.join(", ")
        );
        ensure!(
            self.next_simulation == self.simulation.len(),
            "replay simulation record count mismatch (expected {}, observed {})",
            self.simulation.len(),
            self.next_simulation
        );
        ensure!(
            self.next_event == self.events.len(),
            "replay event record count mismatch (expected {}, observed {})",
            self.events.len(),
            self.next_event
        );
        if require_adapter {
            ensure!(self.adapter.is_some(), "renderer adapter was not recorded");
        }
        ensure!(
            self.timeline_verified,
            "presentation timeline was not verified"
        );
        if let Some(expected_pcm) = &self.expected_pcm_sha256 {
            ensure!(
                self.observed_pcm_sha256.as_deref() == Some(expected_pcm.as_str()),
                "mastered SFX PCM hash mismatch (expected {expected_pcm}, observed {:?})",
                self.observed_pcm_sha256
            );
        }
        Ok(())
    }
}

impl sim_render::capture::CaptureObserver for ReplayVerifier {
    fn adapter(&mut self, name: &str, backend: &str) {
        self.adapter = Some((name.to_owned(), backend.to_owned()));
    }

    #[allow(clippy::indexing_slicing)]
    fn simulation(&mut self, source_index: u64, snapshot: &sim_core::RenderSnapshot) {
        let expected = self.simulation.get(self.next_simulation);
        if !expected.is_some_and(|record| {
            record["source_index"].as_u64() == Some(source_index)
                && record["simulation_tick"].as_u64() == Some(snapshot.tick)
                && record["state_hash_sha256"].as_str()
                    == Some(snapshot.state_hash_sha256().as_str())
        }) {
            self.errors
                .push(format!("simulation at source {source_index}"));
        }
        self.next_simulation += 1;
        for (ordinal, event) in snapshot.events.iter().enumerate() {
            let expected = self.events.get(self.next_event);
            if !expected.is_some_and(|record| {
                record["source_index"].as_u64() == Some(source_index)
                    && record["original_event_ordinal"].as_u64() == u64::try_from(ordinal).ok()
                    && serde_json::from_value::<sim_core::SimEvent>(record["event"].clone())
                        .is_ok_and(|captured| captured == *event)
            }) {
                self.errors
                    .push(format!("event {ordinal} at source {source_index}"));
            }
            self.next_event += 1;
        }
    }

    #[allow(clippy::indexing_slicing)]
    fn timeline(&mut self, timeline: &sim_render::ExpandedTimeline) {
        let mut index = 0;
        for entry in timeline.entries() {
            let split = (entry.is_ko_split || entry.is_mini_ko_split) && entry.extra_holds > 0;
            let count = if entry.slowmo_frames > 1 {
                entry.slowmo_frames
            } else {
                1_u32.saturating_add(entry.extra_holds)
            };
            for sub in 0..count {
                let frame = entry.start_render_frame.saturating_add(u64::from(sub));
                let kind = if split && sub < entry.extra_holds {
                    "pre_shatter_hold"
                } else if split {
                    "shatter"
                } else if entry.slowmo_frames > 1 {
                    "interpolated"
                } else if sub > 0 {
                    "hold"
                } else {
                    "base"
                };
                let expected_alpha = (entry.slowmo_frames > 1)
                    .then(|| f64::from(sub) / f64::from(entry.slowmo_frames));
                let valid = self.presentation.get(index).is_some_and(|record| {
                    let alpha = record["interpolation_alpha"].as_f64();
                    let alpha_matches = match (alpha, expected_alpha) {
                        (None, None) => true,
                        (Some(a), Some(b)) => (a - b).abs() < 1e-12,
                        _ => false,
                    };
                    record["kind"].as_str() == Some(kind)
                        && record["source_index"].as_u64() == Some(entry.sim_index)
                        && record["output_frame"].as_u64() == Some(frame)
                        && record["subframe"].as_u64() == Some(u64::from(sub))
                        && record["extra_holds"].as_u64() == Some(u64::from(entry.extra_holds))
                        && record["ko_split"].as_bool() == Some(entry.is_ko_split)
                        && record["mini_ko_split"].as_bool() == Some(entry.is_mini_ko_split)
                        && record["audio_sample_frame_offset"].as_u64()
                            == Some(frame.saturating_mul(800))
                        && alpha_matches
                });
                if !valid {
                    self.errors.push(format!("presentation frame {frame}"));
                }
                index += 1;
            }
        }
        if index != self.presentation.len() {
            self.errors.push(String::from("presentation record count"));
        }
        self.timeline_verified = true;
    }

    fn mastered_sfx(&mut self, path: &Path, route: sim_render::capture::MasteredSfxRoute) {
        self.observed_audio_route = Some(match route {
            sim_render::capture::MasteredSfxRoute::DirectAacInput => "direct_aac",
            sim_render::capture::MasteredSfxRoute::AutomixInput => "ffmpeg_automix",
            _ => "unknown",
        });
        match hash_wav_pcm(path) {
            Ok(hash) => {
                if let Some(expected) = &self.expected_pcm_sha256
                    && hash != *expected
                {
                    self.errors
                        .push(format!("mastered SFX PCM mismatch ({hash} != {expected})"));
                }
                self.observed_pcm_sha256 = Some(hash);
            }
            Err(error) => self
                .errors
                .push(format!("hash replayed mastered SFX WAV: {error}")),
        }
    }
}

pub(crate) fn hash_file(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0_u8; 65_536];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(buffer.get(..count).context("invalid read length")?);
    }
    Ok(crate::render_cache::hex(&digest.finalize()))
}

fn hash_wav_pcm(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut header = [0_u8; 44];
    file.read_exact(&mut header)
        .context("read 44-byte WAV header")?;
    ensure!(
        header.get(0..4) == Some(b"RIFF") && header.get(8..12) == Some(b"WAVE"),
        "invalid WAV header"
    );
    let mut digest = Sha256::new();
    let mut buffer = vec![0_u8; 65_536];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(buffer.get(..count).context("invalid read length")?);
    }
    Ok(crate::render_cache::hex(&digest.finalize()))
}

pub(crate) fn display_clean_path(path: &Path) -> String {
    let raw = path.to_string_lossy();
    #[cfg(windows)]
    if let Some(stripped) = raw.strip_prefix(r"\\?\") {
        return stripped.to_owned();
    }
    raw.into_owned()
}

struct FrameSink<'a> {
    publisher: &'a mut PreviewPublisher,
    prefix: &'a str,
    selected: BTreeSet<u64>,
    frames: Vec<Value>,
    errors: Vec<String>,
}

impl sim_render::export::PreviewFrameObserver for FrameSink<'_> {
    fn frame(&mut self, output_frame: u64, width: u32, height: u32, rgba: &[u8]) {
        if !self.selected.contains(&output_frame) {
            return;
        }
        let result = (|| -> Result<Value> {
            let expected = u64::from(width) * u64::from(height) * 4;
            ensure!(
                u64::try_from(rgba.len())? == expected,
                "unexpected RGBA byte count"
            );
            let name = format!("{}-{output_frame:08}.rgba", self.prefix);
            let rel = format!("frames/{name}");
            self.publisher.publish_raw_rgba(&rel, rgba)?;
            Ok(json!({
                "path": rel,
                "output_frame": output_frame,
                "width": width,
                "height": height,
                "row_stride": u64::from(width) * 4,
                "row_layout": "tightly packed top-to-bottom",
                "format": "rgba8",
                "bytes": expected,
                "sha256": crate::render_cache::hex(&Sha256::digest(rgba))
            }))
        })();
        match result {
            Ok(frame) => self.frames.push(frame),
            Err(error) => self.errors.push(error.to_string()),
        }
    }
}

#[allow(clippy::indexing_slicing)]
pub(crate) fn source_options(
    manifest: &Value,
    aspect: sim_render::AspectRatio,
    out: PathBuf,
    warnings: &mut Vec<String>,
) -> Result<(sim_render::ExportOptions, Value)> {
    use sim_render::{ExportOptions, MatchIntroAnnouncer, RenderTheme};
    let settings = &manifest["export_settings"];
    let mut options = ExportOptions::new(aspect, out);
    options.theme = match settings["theme"].as_str() {
        Some("Colosseum") => RenderTheme::Colosseum,
        Some("Dark") => RenderTheme::Dark,
        _ => bail!("unknown capture theme"),
    };
    options.max_ticks = settings["max_ticks"].as_u64();
    options.post_ko_ticks = settings["post_ko_ticks"]
        .as_u64()
        .context("missing post-KO ticks")?;
    options.post_ko_secs = optional_f32(&settings["post_ko_secs"])?;
    options.enable_audio = settings["procedural_sfx_enabled"]
        .as_bool()
        .context("missing SFX setting")?;
    options.voice_bank_dir = optional_path(&settings["voice_bank_dir"])?;
    options.bgm_path = optional_path(&settings["bgm_path"])?;
    options.bgm_volume = optional_f32(&settings["bgm_volume"])?;
    options.bgm_start_secs = required_f32(&settings["bgm_start_secs"])?;
    options.bgm_db = required_f32(&settings["bgm_db"])?;
    options.sfx_db = required_f32(&settings["sfx_db"])?;
    options.announcer_db = required_f32(&settings["announcer_db"])?;
    options.loudnorm = settings["loudnorm"]
        .as_bool()
        .context("missing loudnorm setting")?;
    options.intro_announcer = match settings["intro_announcer"].as_str() {
        Some("Matchup") => MatchIntroAnnouncer::Matchup,
        Some("FightOnly") => MatchIntroAnnouncer::FightOnly,
        Some("FightImmediate") => MatchIntroAnnouncer::FightImmediate,
        Some("Disabled") => MatchIntroAnnouncer::Disabled,
        _ => bail!("unknown intro announcer"),
    };
    options.match_banner = settings["match_banner"].as_str().map(str::to_owned);
    options.pre_contact_lead_secs = optional_f32(&settings["pre_contact_lead_secs"])?;
    options.hook_callout = settings["hook_callout"].as_str().map(str::to_owned);
    options.hook_callout_duration_secs = required_f32(&settings["hook_callout_duration_secs"])?;

    // If external audio assets referenced by the capture have moved, keep exact effective
    // post-KO tick duration for silent visual replay and record a provenance warning.
    if let Some(voice_dir) = &options.voice_bank_dir
        && !voice_dir.is_dir()
    {
        warnings.push(format!(
            "source capture voice_bank_dir unavailable for silent preview replay: {}; retaining effective post_ko_ticks",
            voice_dir.display()
        ));
        if let Some(eff_ticks) = manifest["effective_export_settings"]["post_ko_ticks"].as_u64() {
            options.post_ko_ticks = eff_ticks;
        }
        options.voice_bank_dir = None;
    }
    if let Some(bgm) = &options.bgm_path
        && !bgm.is_file()
    {
        warnings.push(format!(
            "source capture bgm_path unavailable for silent preview replay: {}",
            bgm.display()
        ));
        options.bgm_path = None;
    }

    let mut effective_settings = settings.clone();
    if let Some(obj) = effective_settings.as_object_mut() {
        obj.insert(String::from("aspect"), json!(format!("{aspect:?}")));
    }
    Ok((options, effective_settings))
}

fn required_f32(value: &Value) -> Result<f32> {
    serde_json::from_value(value.clone()).context("invalid floating point setting")
}

fn optional_f32(value: &Value) -> Result<Option<f32>> {
    serde_json::from_value(value.clone()).context("invalid optional floating point setting")
}

#[allow(clippy::indexing_slicing)] // serde_json object lookup returns null for missing fields.
fn optional_path(value: &Value) -> Result<Option<PathBuf>> {
    if value.is_null() {
        return Ok(None);
    }
    if let Some(path) = value.as_str() {
        return Ok(Some(PathBuf::from(path)));
    }
    #[cfg(windows)]
    if value["encoding"].as_str() == Some("windows_utf16_units") {
        use std::os::windows::ffi::OsStringExt;
        let units = value["utf16_units"]
            .as_array()
            .context("missing path units")?
            .iter()
            .map(|unit| {
                unit.as_u64()
                    .and_then(|v| u16::try_from(v).ok())
                    .context("invalid path unit")
            })
            .collect::<Result<Vec<_>>>()?;
        return Ok(Some(PathBuf::from(std::ffi::OsString::from_wide(&units))));
    }
    #[cfg(unix)]
    if value["encoding"].as_str() == Some("unix_bytes_hex") {
        use std::os::unix::ffi::OsStringExt;
        let hex = value["bytes_hex"].as_str().context("missing path bytes")?;
        ensure!(
            hex.len().is_multiple_of(2) && hex.is_ascii(),
            "invalid path bytes"
        );
        let bytes = hex
            .as_bytes()
            .chunks_exact(2)
            .map(|pair| {
                u8::from_str_radix(std::str::from_utf8(pair)?, 16).context("invalid path byte")
            })
            .collect::<Result<Vec<_>>>()?;
        return Ok(Some(PathBuf::from(std::ffi::OsString::from_vec(bytes))));
    }
    bail!("capture path cannot be losslessly restored on this platform")
}

#[allow(clippy::indexing_slicing)]
fn select_preview_rgba_frames(
    first: u64,
    last: u64,
    occurrence: &Occurrence,
    events: &[Value],
    presentation: &[Value],
    per_view_cap: usize,
) -> BTreeSet<u64> {
    let mut selected = BTreeSet::new();
    let mut try_insert = |frame: u64| {
        if frame >= first && frame <= last && selected.len() < per_view_cap {
            selected.insert(frame);
        }
    };

    // 1. Endpoints and pre-activation anchor (when available).
    try_insert(first);
    try_insert(last);
    if let Some(act_frame) = occurrence.activation_frame
        && act_frame > first
    {
        try_insert(act_frame.saturating_sub(1));
    }

    // 2. First visible effect frame, end of anticipation, release (`active`), detonate, and cast end.
    try_insert(occurrence.first_frame);
    let release_frame = occurrence
        .phase_transitions
        .iter()
        .find(|t| t.phase == "active")
        .and_then(|t| t.first_output_frame);
    if let Some(rel) = release_frame {
        if rel > occurrence.first_frame {
            try_insert(rel.saturating_sub(1));
        }
        try_insert(rel);
    }
    if let Some(det) = occurrence
        .phase_transitions
        .iter()
        .find(|t| t.phase == "detonate")
        .and_then(|t| t.first_output_frame)
    {
        try_insert(det);
    }
    try_insert(occurrence.last_frame);

    // 3. Empowered transitions and hold/shatter boundary frames inside the window.
    for trans in &occurrence.empowered_transitions {
        if let Some(frame) = trans.first_output_frame {
            try_insert(frame);
        }
    }
    let mut first_hold: Option<u64> = None;
    let mut shatter_frame: Option<u64> = None;
    let mut source_to_frame: BTreeMap<u64, u64> = BTreeMap::new();
    for record in presentation {
        let Some(kind) = record["kind"].as_str() else {
            continue;
        };
        if !is_presentation_frame_kind(kind) {
            continue;
        }
        let Some(frame) = record["output_frame"].as_u64() else {
            continue;
        };
        if let Some(src) = record["source_index"].as_u64() {
            source_to_frame.entry(src).or_insert(frame);
        }
        if frame < first || frame > last {
            continue;
        }
        if kind == "pre_shatter_hold" && first_hold.is_none() {
            first_hold = Some(frame);
        } else if kind == "shatter" && shatter_frame.is_none() {
            shatter_frame = Some(frame);
        }
    }
    if let Some(frame) = first_hold {
        try_insert(frame);
    }
    if let Some(frame) = shatter_frame {
        try_insert(frame);
    }

    // 4. First observed context combat event frame inside the window.
    for record in events {
        if let Some(ev_kind) = record["event"]["kind"].as_str()
            && CONTEXT_COMBAT_EVENT_KINDS.contains(&ev_kind)
            && let Some(src) = record["source_index"].as_u64()
            && let Some(&frame) = source_to_frame.get(&src)
            && frame >= first
            && frame <= last
        {
            try_insert(frame);
            break;
        }
    }

    // 5. Remaining phase/step transitions inside the window.
    for trans in &occurrence.phase_transitions {
        if let Some(frame) = trans.first_output_frame {
            try_insert(frame);
        }
    }

    selected
}

#[allow(clippy::indexing_slicing)]
fn owner_projectiles_alive_at_frame(
    simulation: &[Value],
    presentation: &[Value],
    runner_id: &str,
    frame: u64,
) -> Vec<u64> {
    let target_source = presentation.iter().find_map(|record| {
        let kind = record["kind"].as_str()?;
        (is_presentation_frame_kind(kind) && record["output_frame"].as_u64() == Some(frame))
            .then(|| record["source_index"].as_u64())
            .flatten()
    });
    let Some(target_source) = target_source else {
        return Vec::new();
    };
    simulation
        .iter()
        .find(|record| record["source_index"].as_u64() == Some(target_source))
        .and_then(|record| record["projectiles"].as_array())
        .map(|projectiles| {
            projectiles
                .iter()
                .filter(|proj| proj["owner_id"].as_str() == Some(runner_id))
                .filter_map(|proj| proj["id"].as_u64())
                .collect()
        })
        .unwrap_or_default()
}

#[allow(clippy::indexing_slicing)] // serde_json object lookup returns null for missing fields.
pub(crate) fn capture_aspect(manifest: &Value) -> Result<sim_render::AspectRatio> {
    match manifest["export_settings"]["aspect"].as_str() {
        Some("Vertical9x16") => Ok(sim_render::AspectRatio::Vertical9x16),
        Some("Widescreen16x9") => Ok(sim_render::AspectRatio::Widescreen16x9),
        _ => bail!("unsupported capture aspect"),
    }
}

struct ClipWindow {
    first: u64,
    last: u64,
    clipped_by_max_frames: bool,
    truncation_reason: Option<String>,
}

fn compute_window(
    args: &PreviewArgs,
    occurrence: &Occurrence,
    total_frames: u64,
) -> Result<ClipWindow> {
    ensure!(total_frames > 0, "capture has no presentation frames");
    if let Some(range) = &args.frames_global {
        let (first_s, last_s) = range
            .split_once("..")
            .context("frame interval must be START..END")?;
        let first: u64 = first_s.parse().context("invalid START frame")?;
        let last: u64 = last_s.parse().context("invalid END frame")?;
        ensure!(
            first <= last && last < total_frames && last - first < MAX_CLIP_FRAMES,
            "frame interval must contain 1 to {MAX_CLIP_FRAMES} available frames (0..={})",
            total_frames.saturating_sub(1)
        );
        return Ok(ClipWindow {
            first,
            last,
            clipped_by_max_frames: false,
            truncation_reason: None,
        });
    }

    let pre = args.pre_frames.unwrap_or(DEFAULT_PRE_FRAMES);
    let post = args.post_frames.unwrap_or(DEFAULT_POST_FRAMES);
    let first = occurrence.first_frame.saturating_sub(pre);
    let requested_end = occurrence.last_frame.saturating_add(post);
    let max_by_source = total_frames.saturating_sub(1);
    let max_by_cap = first.saturating_add(MAX_CLIP_FRAMES - 1);
    let last = requested_end.min(max_by_source).min(max_by_cap);
    ensure!(
        first <= last && last < total_frames && last - first < MAX_CLIP_FRAMES,
        "computed frame interval must contain 1 to {MAX_CLIP_FRAMES} available frames"
    );
    let clipped_by_max_frames = requested_end.min(max_by_source) > max_by_cap;
    let truncation_reason = if clipped_by_max_frames {
        Some(format!(
            "clipped to {MAX_CLIP_FRAMES}-frame diagnostic clip cap; use --frames-global {}..{} to inspect continuation",
            last.saturating_add(1),
            requested_end.min(max_by_source)
        ))
    } else if requested_end > max_by_source {
        Some(String::from("clamped to source capture end"))
    } else {
        None
    };
    Ok(ClipWindow {
        first,
        last,
        clipped_by_max_frames,
        truncation_reason,
    })
}

pub(crate) fn probe_ffmpeg_version() -> Option<String> {
    Command::new("ffmpeg")
        .arg("-version")
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| {
            String::from_utf8_lossy(&output.stdout)
                .lines()
                .next()
                .map(str::to_owned)
        })
}

pub(crate) fn probe_runtime_git(dir: &Path) -> (Option<String>, Option<bool>) {
    let run = |args: &[&str]| {
        Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .output()
            .ok()
            .filter(|output| output.status.success())
            .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
    };
    let commit = run(&["rev-parse", "HEAD"]).filter(|c| !c.is_empty());
    let dirty = run(&["status", "--porcelain"]).map(|status| !status.is_empty());
    match (commit, dirty) {
        (Some(commit), Some(dirty)) => (Some(commit), Some(dirty)),
        _ => (None, None),
    }
}

fn camera_profile_name(
    config: &sim_core::MatchConfig,
    aspect: sim_render::AspectRatio,
    match_banner: Option<&str>,
) -> &'static str {
    let is_raid = config.contestants.len() > 2
        || config
            .contestants
            .iter()
            .any(|c| c.role != sim_core::FighterRole::Normal);
    match (is_raid, aspect, match_banner.is_some()) {
        (true, sim_render::AspectRatio::Vertical9x16, _) => "production_raid_9x16_clearance",
        (true, sim_render::AspectRatio::Widescreen16x9, _) => "production_raid_16x9_clearance",
        (false, _, true) => "production_duel_with_banner_clearance",
        (false, _, false) => "production_duel_fit_arena",
    }
}

fn diagnostic_layer_lists(
    view: PreviewView,
    has_context_runner: bool,
    owner_projectiles: bool,
    global_fx: bool,
) -> (Vec<&'static str>, Vec<&'static str>) {
    let mut effective = Vec::new();
    let mut omissions = Vec::new();
    match view {
        PreviewView::Match => {
            effective.extend([
                "colosseum_surroundings",
                "arena_floor",
                "drop_shadows",
                "orb_motion_trails",
                "arena_walls_and_hazards",
                "weapon_slash_trails",
                "runner_bodies_and_weapons",
                "signature_effects_all",
                "projectiles_all",
                "runner_hp_readouts",
                "global_fx_layer",
                "hud",
            ]);
        }
        PreviewView::IsolatedCast | PreviewView::OverlayOnly => {
            effective.push("neutral_surface_background");
            if view == PreviewView::IsolatedCast {
                effective.extend([
                    "selected_orb_motion_trail",
                    "selected_weapon_slash_trail",
                    "selected_runner_body_and_weapon",
                ]);
                if has_context_runner {
                    effective.push("context_runner_body_and_weapon");
                }
            } else {
                omissions.extend([
                    "orb_motion_trails",
                    "weapon_slash_trails",
                    "runner_bodies_and_weapons",
                ]);
            }
            effective.push("selected_signature_overlay");
            if owner_projectiles {
                effective.push("owner_projectiles_context");
            } else {
                omissions.push("projectiles");
            }
            if global_fx {
                effective.push("global_fx_context");
            } else {
                omissions.push("global_fx_layer");
            }
            omissions.extend([
                "colosseum_surroundings",
                "arena_floor",
                "drop_shadows",
                "arena_walls_and_hazards",
                "other_fighters",
                "other_signature_effects",
                "runner_hp_readouts",
                "hud",
            ]);
        }
    }
    (effective, omissions)
}

fn describe_layers(
    args: &PreviewArgs,
    owner_projectiles: bool,
    global_fx: bool,
    camera_profile: &str,
) -> Value {
    let requested_context: Vec<&'static str> = args
        .context
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(PreviewContext::as_str)
        .collect();
    let (effective_layers, omissions) = diagnostic_layer_lists(
        args.view,
        args.context_runner.is_some(),
        owner_projectiles,
        global_fx,
    );
    json!({
        "view": args.view.as_str(),
        "requested_context": requested_context,
        "effective_layers": effective_layers,
        "context_runner": args.context_runner,
        "owner_projectiles": owner_projectiles,
        "global_fx": global_fx,
        "camera_profile": camera_profile,
        "background_token": if args.view == PreviewView::Match { "production_theme" } else { "SURFACE (#16191E)" },
        "attributions": {
            "signature_overlay": "selected_occurrence",
            "caster_body_and_trails": if args.view == PreviewView::OverlayOnly { "omitted" } else { "selected_runner" },
            "owner_projectiles": if owner_projectiles { "owner_known_cast_unknown" } else { "omitted" },
            "global_fx": if global_fx { "unattributed_global_context" } else { "omitted" },
            "melee_impact_to_cast": Value::Null,
            "projectile_to_cast": Value::Null,
        },
        "omissions": omissions,
    })
}

fn run_sheet_generator(workspace: &Path, out_dir: &Path, draft_manifest: &Value) -> Result<()> {
    let script = workspace.join("scripts/vfx_preview_sheet.py");
    let python = workspace.join(if cfg!(windows) {
        ".venv-av/Scripts/python.exe"
    } else {
        ".venv-av/bin/python"
    });
    let python = if python.exists() {
        python.into_os_string()
    } else {
        "python".into()
    };
    let mut child = Command::new(python)
        .arg(script)
        .arg(out_dir)
        .arg("--input")
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("spawn preview sheet generator")?;
    let payload = serde_json::to_vec(draft_manifest)?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(&payload)
            .context("write manifest input to preview sheet generator")?;
    }
    let output = child
        .wait_with_output()
        .context("wait for preview sheet generator")?;
    ensure!(
        output.status.success(),
        "preview sheet generator failed: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(())
}

/// Exports a diagnostic package from an existing production capture.
#[allow(clippy::indexing_slicing, clippy::too_many_lines)] // Manifest values are JSON objects.
pub(crate) fn run(args: &PreviewArgs) -> Result<()> {
    use sim_render::{PreviewRenderOptions, PreviewViewMode, export_vfx_preview};

    let occurrence = resolve_occurrence(&args.capture, &args.runner_id, args.activation_ordinal)?;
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
    ensure!(
        args.view != PreviewView::Match
            || (args.context.is_empty() && args.context_runner.is_none()),
        "Match view cannot select diagnostic context"
    );
    ensure!(
        args.view == PreviewView::IsolatedCast || args.context_runner.is_none(),
        "context runner requires isolated-cast view"
    );

    let manifest_path = args.capture.join("manifest.json");
    let manifest: Value = serde_json::from_reader(File::open(&manifest_path)?)?;
    let config: sim_core::MatchConfig =
        serde_json::from_reader(File::open(args.capture.join("resolved-config.json"))?)?;
    if let Some(context) = &args.context_runner {
        ensure!(
            config
                .contestants
                .iter()
                .any(|contestant| &contestant.id == context),
            "context runner `{context}` does not exist in match configuration"
        );
    }

    let source_aspect = capture_aspect(&manifest)?;
    let aspect = match &args.aspect {
        Some(aspect_str) => sim_render::AspectRatio::parse_str(aspect_str)?,
        None => source_aspect,
    };
    let (width, height) = sim_render::RenderConfig::new(aspect).dimensions();
    let total_frames = manifest["result"]["output_frames"]
        .as_u64()
        .context("missing output frame count")?;
    let clip = compute_window(args, &occurrence, total_frames)?;
    let seed = manifest["effective_seed"]
        .as_u64()
        .context("missing seed")?;
    let expected_hash = manifest["result"]["final_state_hash"]
        .as_str()
        .context("missing final state hash")?;
    let source_pcm_sha256 = manifest["audio"]["sha256_pcm"].as_str().map(str::to_owned);
    let source_dir = fs::canonicalize(&args.capture)?;
    let source_display = display_clean_path(&source_dir);
    let scenario_dir = source_dir
        .parent()
        .context("capture has no parent directory")?;
    let checksums_path = scenario_dir.join("checksums.json");

    let executable = std::env::current_exe()?;
    let executable_sha256 = hash_file(&executable)?;
    let mut source_checksum_verified = false;
    let historical_match = if checksums_path.is_file() {
        let checksums: Value = serde_json::from_reader(File::open(&checksums_path)?)?;
        for name in [
            "manifest.json",
            "resolved-config.json",
            "simulation.jsonl",
            "events.jsonl",
            "presentation.jsonl",
        ] {
            let expected = checksums[format!("capture/{name}")]
                .as_str()
                .context("source checksum missing")?;
            ensure!(
                hash_file(&source_dir.join(name))? == expected,
                "source checksum mismatch for {name}"
            );
        }
        source_checksum_verified = true;
        let video = scenario_dir.join("production.mp4");
        let expected_video_sha = checksums["production.mp4"]
            .as_str()
            .context("historical Match checksum missing")?;
        ensure!(
            hash_file(&video)? == expected_video_sha,
            "historical Match checksum mismatch"
        );
        let mut historical_executable: Option<String> = None;
        if let Some(run_dir) = scenario_dir.parent() {
            let provenance_path = run_dir.join("provenance.json");
            if provenance_path.is_file() {
                let provenance: Value = serde_json::from_reader(File::open(provenance_path)?)?;
                if let Some(expected_exe) = provenance["sha256"].as_str() {
                    historical_executable = Some(expected_exe.to_owned());
                }
            }
        }
        let matches_current_executable = historical_executable
            .as_deref()
            .is_some_and(|exe| exe == executable_sha256);
        json!({
            "path": display_clean_path(&video),
            "sha256": expected_video_sha,
            "checksum_verified": true,
            "aspect": manifest["export_settings"]["aspect"],
            "renderer": manifest["renderer"],
            "source_commit": manifest["source_commit"],
            "source_dirty": manifest["source_dirty"],
            "build_executable_sha256": historical_executable,
            "matches_current_executable": matches_current_executable,
            "matches_current_aspect": aspect == source_aspect
        })
    } else {
        json!({
            "path": manifest["output"]["path"],
            "sha256": Value::Null,
            "checksum_verified": false,
            "aspect": manifest["export_settings"]["aspect"],
            "renderer": manifest["renderer"],
            "source_commit": manifest["source_commit"],
            "source_dirty": manifest["source_dirty"],
            "build_executable_sha256": Value::Null,
            "matches_current_executable": false,
            "matches_current_aspect": aspect == source_aspect
        })
    };

    let parent = args
        .out_dir
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let parent = fs::canonicalize(parent).context("preview output parent must exist")?;
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for immutable in [
        workspace.join("out/av-lab/baseline"),
        workspace.join("out/av-lab/m7.0a.4"),
    ] {
        if let Ok(immutable) = fs::canonicalize(immutable) {
            ensure!(
                !parent.starts_with(immutable),
                "preview directory cannot be inside an immutable baseline"
            );
        }
    }
    ensure!(
        !parent.starts_with(&source_dir),
        "preview directory cannot be inside the source capture"
    );
    fs::create_dir(&args.out_dir).context("create exclusive preview directory")?;

    let mut publisher = PreviewPublisher::new(
        args.out_dir.clone(),
        SIDECAR_QUOTA_BYTES,
        MANIFEST_RESERVE_BYTES,
        MAX_RAW_RGBA_FRAMES,
    );

    let outcome = (|| -> Result<()> {
        fs::create_dir(args.out_dir.join("frames"))?;
        fs::create_dir(args.out_dir.join("png"))?;

        let events_records = records(&source_dir.join("events.jsonl"))?;
        let sim_records = records(&source_dir.join("simulation.jsonl"))?;
        let pres_records = records(&source_dir.join("presentation.jsonl"))?;
        let owner_projectiles_alive_at_end = owner_projectiles_alive_at_frame(
            &sim_records,
            &pres_records,
            &occurrence.runner_id,
            clip.last,
        );

        let per_view_rgba_cap = if args.view == PreviewView::Match {
            MAX_RAW_RGBA_FRAMES
        } else {
            MAX_RAW_RGBA_FRAMES / 2
        };
        let selected = select_preview_rgba_frames(
            clip.first,
            clip.last,
            &occurrence,
            &events_records,
            &pres_records,
            per_view_rgba_cap,
        );

        let owner_projectiles = args.context.contains(&PreviewContext::OwnerProjectiles);
        let global_fx = args.context.contains(&PreviewContext::GlobalFx);
        let (mut options, effective_settings) = source_options(
            &manifest,
            aspect,
            args.out_dir.join("match.part.mp4"),
            &mut publisher.warnings,
        )?;
        let config_value = serde_json::to_value(&config)?;
        let effective_fingerprint =
            crate::capture::compute_config_fingerprint(&config_value, seed, &effective_settings)?;

        ensure!(
            !options.out_path.exists(),
            "staging video already exists: {}",
            options.out_path.display()
        );
        let match_preview_opts = PreviewRenderOptions {
            first_frame: clip.first,
            last_frame: clip.last,
            runner_id: occurrence.runner_id.clone(),
            activation_ordinal: occurrence.ordinal,
            view: PreviewViewMode::Match,
            context_runner_id: None,
            owner_projectiles: false,
            global_fx: false,
        };
        let mut match_observer = ReplayVerifier::new(&args.capture, source_pcm_sha256.clone())?;
        let mut match_frames = FrameSink {
            publisher: &mut publisher,
            prefix: "match",
            selected: selected.clone(),
            frames: Vec::new(),
            errors: Vec::new(),
        };
        let match_summary = export_vfx_preview(
            &config,
            seed,
            &options,
            &match_preview_opts,
            &mut match_observer,
            &mut match_frames,
        )?;
        match_observer.finish()?;
        ensure!(
            match_summary.final_state_hash == expected_hash,
            "current Match state hash differs from source"
        );
        ensure!(
            match_frames.errors.is_empty() && match_frames.frames.len() == selected.len(),
            "failed to capture Match RGBA: {:?}",
            match_frames.errors
        );
        let captured_match_frames = match_frames.frames;
        publisher.publish_video("match.part.mp4", "match.mp4")?;
        let adapter = match_observer
            .adapter
            .clone()
            .context("missing adapter provenance")?;
        let observed_pcm_sha = match_observer.observed_pcm_sha256.clone();
        let observed_audio_route = match_observer.observed_audio_route;

        let mut diagnostic_section = Value::Null;
        if args.view != PreviewView::Match {
            let diag_staging = args.out_dir.join("diagnostic.part.mp4");
            ensure!(
                !diag_staging.exists(),
                "staging video already exists: {}",
                diag_staging.display()
            );
            options.out_path = diag_staging;
            let diag_opts = PreviewRenderOptions {
                first_frame: clip.first,
                last_frame: clip.last,
                runner_id: occurrence.runner_id.clone(),
                activation_ordinal: occurrence.ordinal,
                view: args.view.render_mode(),
                context_runner_id: args.context_runner.clone(),
                owner_projectiles,
                global_fx,
            };
            let mut diag_observer = ReplayVerifier::new(&args.capture, source_pcm_sha256.clone())?;
            let mut diag_sink = FrameSink {
                publisher: &mut publisher,
                prefix: "diagnostic",
                selected: selected.clone(),
                frames: Vec::new(),
                errors: Vec::new(),
            };
            let diag_summary = export_vfx_preview(
                &config,
                seed,
                &options,
                &diag_opts,
                &mut diag_observer,
                &mut diag_sink,
            )?;
            diag_observer.finish()?;
            ensure!(
                diag_summary.final_state_hash == expected_hash,
                "diagnostic state hash differs from source"
            );
            ensure!(
                diag_observer.adapter.as_ref() == Some(&adapter),
                "renderer adapter changed between views"
            );
            ensure!(
                diag_sink.errors.is_empty() && diag_sink.frames.len() == selected.len(),
                "failed to capture diagnostic RGBA: {:?}",
                diag_sink.errors
            );
            let captured_diag_frames = diag_sink.frames;
            let diag_name = match args.view {
                PreviewView::IsolatedCast => "isolated-cast.mp4",
                PreviewView::OverlayOnly => "overlay-only.mp4",
                PreviewView::Match => bail!("invalid diagnostic view"),
            };
            publisher.publish_video("diagnostic.part.mp4", diag_name)?;
            diagnostic_section = json!({
                "view": args.view.as_str(),
                "path": diag_name,
                "sha256": hash_file(&args.out_dir.join(diag_name))?,
                "aspect": format!("{aspect:?}"),
                "width": width,
                "height": height,
                "fps": 60,
                "background_token": "SURFACE (#16191E)",
                "audio": "none",
                "frame_range_global": [clip.first, clip.last],
                "frame_count": clip.last - clip.first + 1,
                "frames": captured_diag_frames
            });
        }

        let fighter = config
            .contestants
            .iter()
            .find(|contestant| contestant.id == args.runner_id)
            .context("selected runner is missing from configuration")?;
        let fighter_json = serde_json::to_value(fighter)?;
        let (git_commit, git_dirty) = probe_runtime_git(&workspace);
        if git_commit.is_none() || git_dirty.is_none() {
            publisher.warnings.push(String::from(
                "runtime git provenance unavailable; runtime working tree is not verified build provenance",
            ));
        }
        let camera_profile = camera_profile_name(&config, aspect, options.match_banner.as_deref());
        let layers = describe_layers(args, owner_projectiles, global_fx, camera_profile);
        let phase_transitions_json: Vec<Value> = occurrence
            .phase_transitions
            .iter()
            .map(|t| {
                json!({
                    "phase": t.phase,
                    "step_index": t.step_index,
                    "empowered": t.empowered,
                    "source_index": t.source_index,
                    "simulation_tick": t.simulation_tick,
                    "first_output_frame": t.first_output_frame
                })
            })
            .collect();
        let empowered_transitions_json: Vec<Value> = occurrence
            .empowered_transitions
            .iter()
            .map(|t| {
                json!({
                    "source_index": t.source_index,
                    "simulation_tick": t.simulation_tick,
                    "first_output_frame": t.first_output_frame,
                    "from": t.from,
                    "to": t.to
                })
            })
            .collect();
        let clipped_before_activation = occurrence.activation_frame.is_none_or(|f| f < clip.first);
        let clipped_before_effect_end = clip.last < occurrence.last_frame;
        let temporal_coverage = if clipped_before_activation
            || clipped_before_effect_end
            || clip.clipped_by_max_frames
            || occurrence.end_tick.is_none()
        {
            "partial"
        } else {
            "complete"
        };

        let mut preview_manifest = json!({
            "preview_schema_version": 1,
            "status": "IN_PROGRESS",
            "source_capture": {
                "path": source_display,
                "capture_schema_version": 1,
                "manifest_sha256": hash_file(&manifest_path)?,
                "configuration_fingerprint": manifest["configuration_fingerprint"],
                "seed": seed,
                "source_state_hash": expected_hash,
                "source_pcm_sha256": source_pcm_sha256,
                "checksum_verified": source_checksum_verified
            },
            "historical_match": historical_match,
            "current_renderer": {
                "crate_version": env!("CARGO_PKG_VERSION"),
                "executable": display_clean_path(&executable),
                "executable_sha256": executable_sha256,
                "build_source_commit": Value::Null,
                "build_provenance_note": "runtime git working tree does not attest executable build source; use executable_sha256 to distinguish builds",
                "runtime_git_commit": git_commit,
                "runtime_git_dirty": git_dirty,
                "adapter": adapter.0,
                "backend": adapter.1,
                "ffmpeg_version": probe_ffmpeg_version()
            },
            "selection": {
                "runner_id": occurrence.runner_id,
                "weapon_id": fighter_json["weapon"]["id"],
                "weapon_display_name": fighter_json["weapon"]["display_name"],
                "role": fighter_json["role"],
                "activation_ordinal": occurrence.ordinal,
                "signature_kind": occurrence.kind,
                "simulation_tick": occurrence.tick,
                "source_index": occurrence.source_index,
                "original_event_ordinal": occurrence.event_ordinal,
                "end_tick": occurrence.end_tick,
                "end_source_index": occurrence.end_source_index,
                "state_hash": occurrence.state_hash,
                "empowered_at_activation": occurrence.empowered_at_activation,
                "empowered_any": occurrence.empowered_any,
                "empowered_transitions": empowered_transitions_json,
                "phase_transitions": phase_transitions_json,
                "owner_projectiles_alive_at_clip_end": owner_projectiles_alive_at_end,
                "owner_projectile_attribution": "owner_known_cast_unknown"
            },
            "coverage": {
                "first_global_frame": clip.first,
                "last_global_frame": clip.last,
                "local_frame_count": clip.last - clip.first + 1,
                "activation_frame": occurrence.activation_frame,
                "activation_presented": occurrence.activation_frame.is_some(),
                "first_visible_effect_frame": occurrence.first_frame,
                "effect_last_frame": occurrence.last_frame,
                "source_frames": total_frames,
                "pre_frames_requested": if args.frames_global.is_some() { Value::Null } else { json!(args.pre_frames.unwrap_or(DEFAULT_PRE_FRAMES)) },
                "post_frames_requested": if args.frames_global.is_some() { Value::Null } else { json!(args.post_frames.unwrap_or(DEFAULT_POST_FRAMES)) },
                "frames_global_explicit": args.frames_global,
                "clipped_before_activation": clipped_before_activation,
                "clipped_before_effect_end": clipped_before_effect_end,
                "clipped_by_max_frames": clip.clipped_by_max_frames,
                "cast_end_observed": occurrence.end_tick.is_some(),
                "temporal_coverage": temporal_coverage,
                "truncation_reason": clip.truncation_reason
            },
            "layers": layers,
            "replay_verification": {
                "simulation_hashes_matched": true,
                "events_matched": true,
                "presentation_timeline_matched": true,
                "mastered_sfx_pcm_matched": source_pcm_sha256.as_ref().map(|expected| observed_pcm_sha.as_deref() == Some(expected.as_str())),
                "source_pcm_sha256": source_pcm_sha256,
                "current_pcm_sha256": observed_pcm_sha,
                "source_state_hash": expected_hash,
                "current_state_hash": match_summary.final_state_hash
            },
            "source_state_hash": expected_hash,
            "current_state_hash": match_summary.final_state_hash,
            "aspect": format!("{aspect:?}"),
            "dimensions": {"width": width, "height": height},
            "theme": format!("{:?}", options.theme),
            "fps": 60,
            "audio": "none",
            "source_audio_route": observed_audio_route.unwrap_or("none"),
            "effective_configuration_fingerprint": {
                "algorithm": "sha256",
                "format": "canonical serde_json compact, recursively sorted object keys, version 1",
                "version": 1,
                "value": effective_fingerprint
            },
            "current_match": {
                "path": "match.mp4",
                "sha256": hash_file(&args.out_dir.join("match.mp4"))?,
                "aspect": format!("{aspect:?}"),
                "width": width,
                "height": height,
                "fps": 60,
                "audio": "none",
                "frame_range_global": [clip.first, clip.last],
                "frame_count": clip.last - clip.first + 1,
                "frames": captured_match_frames
            },
            "diagnostic": diagnostic_section,
            "limits": {
                "max_clip_frames": MAX_CLIP_FRAMES,
                "max_raw_rgba_frames": MAX_RAW_RGBA_FRAMES,
                "sidecar_bytes": SIDECAR_QUOTA_BYTES,
                "manifest_reserve_bytes": MANIFEST_RESERVE_BYTES,
                "timeline_bytes": MAX_TIMELINE_BYTES,
                "records_per_timeline": MAX_TIMELINE_RECORDS
            },
            "limitations": [
                "Melee impact and projectile-to-cast attribution are unknown where production events do not expose cast_id.",
                "When owner-projectiles context is enabled, projectiles are labeled as owner-associated with unknown cast ownership.",
                "When global-fx context is enabled, all dynamic FX particles, shock rings, and callouts are shown unattributed.",
                "Diagnostic MP4 clips are silent by default; mastered SFX PCM parity is verified against the source capture during replay.",
                "Historical Match references from earlier builds are recorded separately and never silently equated with current-build renders."
            ]
        });

        run_sheet_generator(&workspace, &args.out_dir, &preview_manifest)?;
        let tiles_path = args.out_dir.join("tiles.json");
        let tiles: Value = serde_json::from_reader(File::open(&tiles_path)?)?;
        preview_manifest["visual_artifacts"] = json!({
            "path": "tiles.json",
            "sha256": hash_file(&tiles_path)?,
            "contents": tiles
        });

        let final_status = if publisher.errors.is_empty() {
            "COMPLETE"
        } else {
            "PARTIAL"
        };
        let retained: Vec<&String> = publisher.retained_staging_files.iter().collect();
        preview_manifest["status"] = json!(final_status);
        preview_manifest["raw_rgba_frames_written"] = json!(publisher.raw_rgba_written);
        preview_manifest["errors_and_truncation"] = json!(publisher.errors);
        preview_manifest["warnings"] = json!(publisher.warnings);
        preview_manifest["retained_staging_files"] = json!(retained);

        let before_manifest = publisher.sync_sidecar_usage_from_disk()?;
        preview_manifest["resource_usage_before_manifest_bytes"] = json!(before_manifest);
        preview_manifest["resource_usage_bytes"] = json!(before_manifest);
        for _ in 0..8 {
            let bytes = serde_json::to_vec_pretty(&preview_manifest)?;
            let total = before_manifest.saturating_add(u64::try_from(bytes.len())?);
            if preview_manifest["resource_usage_bytes"].as_u64() == Some(total) {
                break;
            }
            preview_manifest["resource_usage_bytes"] = json!(total);
        }
        let manifest_bytes = serde_json::to_vec_pretty(&preview_manifest)?;
        publisher.publish_sidecar("preview-manifest.json", &manifest_bytes, true, true)?;
        ensure!(
            final_status == "COMPLETE",
            "preview package finished with status {final_status}: {:?}",
            publisher.errors
        );
        println!(
            "PREVIEW {final_status} dir={} view={} aspect={aspect:?} frames={}..={} raw_rgba={}",
            args.out_dir.display(),
            args.view.as_str(),
            clip.first,
            clip.last,
            publisher.raw_rgba_written
        );
        Ok(())
    })();

    if let Err(error) = &outcome {
        for candidate in ["match.part.mp4", "diagnostic.part.mp4"] {
            if args.out_dir.join(candidate).exists() {
                publisher
                    .retained_staging_files
                    .insert(candidate.to_owned());
            }
        }
        let mut errors = publisher.errors.clone();
        errors.push(error.to_string());
        let has_video = args.out_dir.join("match.mp4").is_file();
        let failure_status = if has_video { "PARTIAL" } else { "FAILED" };
        let retained: Vec<&String> = publisher.retained_staging_files.iter().collect();
        let failure = json!({
            "preview_schema_version": 1,
            "status": failure_status,
            "error": error.to_string(),
            "errors_and_truncation": errors,
            "warnings": publisher.warnings,
            "retained_staging_files": retained,
            "source_capture": source_display
        });
        let manifest_target = args.out_dir.join("preview-manifest.json");
        if !manifest_target.exists()
            && let Ok(bytes) = serde_json::to_vec_pretty(&failure)
            && let Err(manifest_error) =
                publisher.publish_sidecar("preview-manifest.json", &bytes, true, true)
        {
            eprintln!("preview failure manifest could not be published: {manifest_error}");
        }
    }
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_test_dir(tag: &str) -> Result<PathBuf> {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "kurok-vfx-preview-{tag}-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir(&dir)?;
        Ok(dir)
    }

    #[test]
    fn separates_repeated_and_simultaneous_activations() -> Result<()> {
        let events = vec![
            json!({"event":{"kind":"ultimate_activated","runner_id":"a"},"activation_ordinal":1,"source_index":0,"simulation_tick":1,"original_event_ordinal":0}),
            json!({"event":{"kind":"ultimate_activated","runner_id":"b"},"activation_ordinal":1,"source_index":0,"simulation_tick":1,"original_event_ordinal":1}),
            json!({"event":{"kind":"ultimate_activated","runner_id":"a"},"activation_ordinal":2,"source_index":2,"simulation_tick":3,"original_event_ordinal":0}),
        ];
        let simulation = vec![
            json!({"source_index":0,"simulation_tick":1,"state_hash_sha256":"h0","signature_effects":[{"activation_ordinal":1,"effect":{"runner_id":"a","kind":"gladiator_crescent","phase":"telegraph","step_index":0,"empowered":false}},{"activation_ordinal":1,"effect":{"runner_id":"b","kind":"gladiator_crescent","phase":"telegraph","step_index":0,"empowered":false}}]}),
            json!({"source_index":2,"simulation_tick":3,"state_hash_sha256":"h2","signature_effects":[{"activation_ordinal":2,"effect":{"runner_id":"a","kind":"gladiator_crescent","phase":"telegraph","step_index":0,"empowered":true}}]}),
        ];
        let presentation = vec![
            json!({"source_index":0,"output_frame":0,"kind":"pre_shatter_hold"}),
            json!({"source_index":0,"output_frame":1,"kind":"shatter"}),
            json!({"source_index":2,"output_frame":2,"kind":"base"}),
        ];
        let first = resolve_records(&events, &simulation, &presentation, "a", 1)?;
        let second = resolve_records(&events, &simulation, &presentation, "a", 2)?;
        let other = resolve_records(&events, &simulation, &presentation, "b", 1)?;
        assert_eq!((first.first_frame, first.last_frame), (0, 1));
        assert_eq!((second.first_frame, second.last_frame), (2, 2));
        assert_eq!((other.first_frame, other.event_ordinal), (0, 1));
        let missing_err = resolve_records(&events, &simulation, &presentation, "missing", 1)
            .expect_err("missing runner must fail")
            .to_string();
        assert!(
            missing_err.contains("a#1") && missing_err.contains("b#1"),
            "missing runner error should list available candidates: {missing_err}"
        );
        Ok(())
    }

    #[test]
    fn handles_partial_trim_full_trim_and_empowered_transition() -> Result<()> {
        let events = vec![
            json!({"event":{"kind":"ultimate_activated","runner_id":"axe"},"activation_ordinal":1,"source_index":0,"simulation_tick":1,"original_event_ordinal":0}),
        ];
        let simulation = vec![
            json!({"source_index":0,"simulation_tick":1,"state_hash_sha256":"h0","signature_effects":[{"activation_ordinal":1,"effect":{"runner_id":"axe","kind":"guillotine_rampage","phase":"telegraph","step_index":0,"empowered":false}}]}),
            json!({"source_index":1,"simulation_tick":2,"state_hash_sha256":"h1","signature_effects":[{"activation_ordinal":1,"effect":{"runner_id":"axe","kind":"guillotine_rampage","phase":"active","step_index":1,"empowered":true}}]}),
        ];
        // Partial trim: source_index 0 was trimmed, source_index 1 is presented at output_frame 0.
        let partial_pres = vec![json!({"source_index":1,"output_frame":0,"kind":"base"})];
        let occ = resolve_records(&events, &simulation, &partial_pres, "axe", 1)?;
        assert_eq!(occ.activation_frame, None);
        assert_eq!((occ.first_frame, occ.last_frame), (0, 0));
        assert!(!occ.empowered_at_activation);
        assert!(occ.empowered_any);
        assert_eq!(occ.empowered_transitions.len(), 1);
        assert_eq!(
            (
                occ.empowered_transitions[0].from,
                occ.empowered_transitions[0].to,
                occ.empowered_transitions[0].first_output_frame
            ),
            (false, true, Some(0))
        );
        assert_eq!(occ.end_tick, None);

        // Full trim: neither source_index 0 nor 1 appears in presentation -> error.
        let full_trim_pres = vec![json!({"source_index":10,"output_frame":0,"kind":"base"})];
        assert!(resolve_records(&events, &simulation, &full_trim_pres, "axe", 1).is_err());
        Ok(())
    }

    #[test]
    fn publisher_enforces_quota_raw_rgba_cap_and_staging_contract() -> Result<()> {
        let dir = temp_test_dir("publisher")?;
        fs::create_dir(dir.join("frames"))?;

        // 1. Stale .part file is never overwritten.
        let stale = dir.join("frames/stale.rgba.part");
        fs::write(&stale, b"stale")?;
        let mut pub_ok = PreviewPublisher::new(dir.clone(), 1024, 256, 2);
        assert!(
            pub_ok
                .publish_raw_rgba("frames/stale.rgba", b"new")
                .is_err()
        );
        assert_eq!(fs::read(&stale)?, b"stale");

        // 2. Max raw RGBA frame cap is enforced.
        pub_ok.publish_raw_rgba("frames/a.rgba", b"aaaa")?;
        pub_ok.publish_raw_rgba("frames/b.rgba", b"bbbb")?;
        assert!(pub_ok.publish_raw_rgba("frames/c.rgba", b"cccc").is_err());
        assert!(!dir.join("frames/c.rgba").exists());
        assert!(!dir.join("frames/c.rgba.part").exists());

        // 3. Quota + reserve enforcement prevents optional artifacts from starving manifest.
        let mut pub_small = PreviewPublisher::new(dir.clone(), 100, 80, 16);
        assert!(
            pub_small
                .publish_raw_rgba("frames/too_big.rgba", &[0_u8; 30])
                .is_err()
        );
        pub_small.publish_sidecar("preview-manifest.json", &[b'{'; 50], true, true)?;
        assert!(dir.join("preview-manifest.json").is_file());

        // 4. Post-publication remove_file failure preserves published artifact and records retained staging.
        let ops_fail_remove = FileOps {
            remove_file: |_| {
                Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "mock cleanup fail",
                ))
            },
            ..FileOps::default()
        };
        let mut pub_cleanup =
            PreviewPublisher::with_ops(dir.clone(), 4096, 256, 16, ops_fail_remove);
        pub_cleanup.publish_sidecar("kept.json", b"{}", false, false)?;
        assert!(dir.join("kept.json").is_file());
        assert!(dir.join("kept.json.part").is_file());
        assert!(
            pub_cleanup
                .retained_staging_files
                .contains("kept.json.part")
        );
        assert_eq!(pub_cleanup.errors.len(), 1);

        // 5. Hard-link failure on required artifact preserves .part diagnostic file.
        let ops_fail_link = FileOps {
            hard_link: |_, _| Err(io::Error::new(io::ErrorKind::Unsupported, "no hard links")),
            ..FileOps::default()
        };
        let mut pub_link = PreviewPublisher::with_ops(dir.clone(), 4096, 256, 16, ops_fail_link);
        assert!(
            pub_link
                .publish_sidecar("req.json", b"diag", true, true)
                .is_err()
        );
        assert!(!dir.join("req.json").exists());
        assert!(dir.join("req.json.part").is_file());
        assert!(pub_link.retained_staging_files.contains("req.json.part"));

        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn resolves_simultaneous_and_repeated_raid_activations() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../out/av-lab/m7.0a.4/20261225T003456Z-717ad9c-b383f1/10-test-raid-w6-1v5/capture",
        );
        if !root.exists() {
            return Ok(());
        }
        let first = resolve_occurrence(&root, "boss_executioner_axe", 1)?;
        let second = resolve_occurrence(&root, "boss_executioner_axe", 2)?;
        let raider = resolve_occurrence(&root, "raider_4_titan_bow", 1)?;
        assert_eq!(
            (first.tick, first.first_frame, first.kind.as_str()),
            (1, 0, "guillotine_rampage")
        );
        assert_eq!((second.tick, second.first_frame), (165, 164));
        assert_eq!(
            (raider.tick, raider.first_frame, raider.kind.as_str()),
            (1, 0, "cyclone_volley")
        );
        assert!(resolve_occurrence(&root, "boss_executioner_axe", 0).is_err());
        assert!(resolve_occurrence(&root, "missing", 1).is_err());
        Ok(())
    }

    #[test]
    fn resolves_all_corpus_activations() -> Result<()> {
        let corpus = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../out/av-lab/m7.0a.4/20261225T003456Z-717ad9c-b383f1");
        if !corpus.exists() {
            return Ok(());
        }
        let mut count = 0;
        for scenario in fs::read_dir(&corpus)? {
            let capture = scenario?.path().join("capture");
            if !capture.is_dir() {
                continue;
            }
            for record in records(&capture.join("events.jsonl"))? {
                if record["event"]["kind"].as_str() != Some("ultimate_activated") {
                    continue;
                }
                let runner = record["event"]["runner_id"].as_str().context("runner")?;
                let ordinal = record["activation_ordinal"].as_u64().context("ordinal")?;
                let occurrence = resolve_occurrence(&capture, runner, ordinal)?;
                assert_eq!(
                    occurrence.source_index,
                    record["source_index"].as_u64().context("source index")?
                );
                count += 1;
            }
        }
        assert_eq!(count, 23);
        Ok(())
    }

    #[test]
    fn verifies_captured_state_and_event_order() -> Result<()> {
        use sim_render::capture::CaptureObserver;
        let capture = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../out/av-lab/m7.0a.4/20261225T003456Z-717ad9c-b383f1/01-demon_katana/capture",
        );
        if !capture.exists() {
            return Ok(());
        }
        let config: sim_core::MatchConfig =
            serde_json::from_reader(File::open(capture.join("resolved-config.json"))?)?;
        let mut world = sim_core::SimulationWorld::try_new(&config)?;
        let mut verifier = ReplayVerifier::new(&capture, None)?;
        verifier.adapter("fixture", "fixture");
        let mut snapshots = Vec::new();
        for index in 0..300 {
            let snapshot = world.step_tick();
            verifier.simulation(index, &snapshot);
            snapshots.push(snapshot);
        }
        verifier.timeline(&sim_render::build_expanded_timeline(&snapshots, 0, None));
        verifier.finish()?;
        Ok(())
    }

    #[test]
    fn verifies_raid_timeline_with_mini_ko_holds() -> Result<()> {
        use sim_render::capture::CaptureObserver;
        let capture = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../out/av-lab/m7.0a.4/20261225T003456Z-717ad9c-b383f1/10-test-raid-w6-1v5/capture",
        );
        if !capture.exists() {
            return Ok(());
        }
        let config: sim_core::MatchConfig =
            serde_json::from_reader(File::open(capture.join("resolved-config.json"))?)?;
        let mut world = sim_core::SimulationWorld::try_new(&config)?;
        let mut verifier = ReplayVerifier::new(&capture, None)?;
        verifier.adapter("fixture", "fixture");
        let mut snapshots = Vec::new();
        for index in 0..300 {
            let snapshot = world.step_tick();
            verifier.simulation(index, &snapshot);
            snapshots.push(snapshot);
        }
        let timeline = sim_render::build_expanded_timeline(&snapshots, 0, None);
        assert_eq!(timeline.output_frames, 304);
        verifier.timeline(&timeline);
        verifier.finish()?;
        Ok(())
    }
}
