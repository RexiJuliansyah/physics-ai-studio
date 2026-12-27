//! Bounded sidecar storage for production capture.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, Read, Seek, Write};
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sim_core::{MatchConfig, RenderSnapshot, SimEvent};
use sim_render::{
    DEFAULT_ANNOUNCER_POST_KO_TICKS, DEFAULT_POST_KO_TICKS, ExpandedTimeline, ExportOptions,
    ExportSummary, RenderError,
    capture::{AudioEventObservation, CaptureObserver, MasteredSfxRoute},
    resolve_effective_intro_announcer,
};

const QUOTA: u64 = 256 * 1024 * 1024;
const MANIFEST_RESERVE: u64 = 1024 * 1024;
const INITIAL_SNAPSHOT_LIMIT: usize = 256 * 1024;
const METADATA_LIMIT: u64 = 32 * 1024 * 1024;
const RECORD_LIMIT: u64 = 100_000;
const FRAME_LIMIT: usize = 16;
const ACTIVATION_INDEX_CAP: usize = 64;
const STREAM_NAMES: [&str; 3] = ["simulation.jsonl", "events.jsonl", "presentation.jsonl"];

#[derive(Clone, Copy)]
struct FileOps {
    hard_link: fn(&Path, &Path) -> io::Result<()>,
    remove_file: fn(&Path) -> io::Result<()>,
    sync_file: fn(&mut std::fs::File, &str) -> io::Result<()>,
    git_dir: Option<&'static Path>,
}

impl Default for FileOps {
    fn default() -> Self {
        Self {
            hard_link: |src, dst| fs::hard_link(src, dst),
            remove_file: |path| fs::remove_file(path),
            sync_file: |file, _| file.flush().and_then(|()| file.sync_all()),
            git_dir: Some(Path::new(env!("CARGO_MANIFEST_DIR"))),
        }
    }
}

struct PublishOutcome {
    cleanup_error: Option<io::Error>,
}

struct ProductionCapture {
    manifest: Value,
    streams: [Option<std::fs::File>; 3],
    record_counts: [u64; 3],
    stream_bytes: [u64; 3],
    stream_intact: [bool; 3],
    metadata_bytes: u64,
    errors: Vec<String>,
    warnings: Vec<String>,
    retained_staging_files: BTreeSet<String>,
    activations: BTreeMap<String, u64>,
    activation_indices: Vec<u64>,
    timeline_observed: bool,
    frames: Vec<Value>,
    selected_frames: Vec<u64>,
    encoder_frames: u64,
    audio: Value,
}

pub(crate) struct CaptureSink {
    dir: PathBuf,
    limit: u64,
    reserve: u64,
    written: u64,
    ops: FileOps,
    production: Option<ProductionCapture>,
}

impl CaptureSink {
    #[cfg(test)]
    fn create(dir: &Path, limit: u64, reserve: u64) -> io::Result<Self> {
        Self::create_with_ops(dir, limit, reserve, FileOps::default())
    }

    fn create_with_ops(dir: &Path, limit: u64, reserve: u64, ops: FileOps) -> io::Result<Self> {
        if reserve > limit {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "reserve exceeds capture quota",
            ));
        }
        fs::create_dir(dir)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            limit,
            reserve,
            written: 0,
            ops,
            production: None,
        })
    }

    fn bytes_written(&self) -> u64 {
        self.written
    }

    #[cfg(test)]
    fn write_required(&mut self, name: &str, bytes: &[u8]) -> io::Result<PublishOutcome> {
        self.write_staged(name, bytes, false, false)
    }

    fn write_optional(&mut self, name: &str, bytes: &[u8]) -> io::Result<PublishOutcome> {
        self.write_staged(name, bytes, true, false)
    }

    fn write_staged(
        &mut self,
        name: &str,
        bytes: &[u8],
        optional: bool,
        preserve_stage_on_publish_err: bool,
    ) -> io::Result<PublishOutcome> {
        let size =
            u64::try_from(bytes.len()).map_err(|_| io::Error::other("artifact too large"))?;
        let reserved = if optional { self.reserve } else { 0 };
        if self.written.saturating_add(size).saturating_add(reserved) > self.limit {
            return Err(io::Error::other("capture quota exceeded"));
        }
        let target = self.dir.join(name);
        let stage = self.dir.join(format!("{name}.part"));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&stage)?;
        let write_result = file
            .write_all(bytes)
            .and_then(|()| (self.ops.sync_file)(&mut file, name));
        drop(file);
        if let Err(error) = write_result {
            self.account_failed_stage(&stage, size, preserve_stage_on_publish_err);
            return Err(error);
        }
        if let Err(error) = (self.ops.hard_link)(&stage, &target) {
            let preserve =
                preserve_stage_on_publish_err && error.kind() != io::ErrorKind::AlreadyExists;
            self.account_failed_stage(&stage, size, preserve);
            return Err(error);
        }
        self.written = self.written.saturating_add(size);
        if !optional {
            self.reserve = self.reserve.saturating_sub(size);
        }
        let cleanup_error = (self.ops.remove_file)(&stage).err();
        Ok(PublishOutcome { cleanup_error })
    }

    fn account_failed_stage(&mut self, stage: &Path, expected_max: u64, preserve: bool) {
        let kept = if preserve {
            true
        } else {
            (self.ops.remove_file)(stage).is_err()
        };
        if kept {
            let remaining = fs::metadata(stage)
                .map_or(expected_max, |metadata| metadata.len().min(expected_max));
            self.written = self.written.saturating_add(remaining);
        }
    }

    pub(crate) fn create_production(
        dir: &Path,
        config: &MatchConfig,
        seed: u64,
        options: &ExportOptions,
    ) -> io::Result<Self> {
        Self::create_production_with_ops(dir, config, seed, options, FileOps::default())
    }

    fn create_production_with_ops(
        dir: &Path,
        config: &MatchConfig,
        seed: u64,
        options: &ExportOptions,
        ops: FileOps,
    ) -> io::Result<Self> {
        let (settings, settings_lossy) = build_export_settings(options);
        let (out_path_value, out_path_lossy) = encode_path_value(&options.out_path);
        let effective_settings = build_effective_export_settings(config, options);
        let config_value = serde_json::to_value(config).map_err(io::Error::other)?;
        let fingerprint = compute_config_fingerprint(&config_value, seed, &settings)?;
        let resolved = serde_json::to_vec_pretty(config).map_err(io::Error::other)?;
        let mut sink = Self::create_with_ops(dir, QUOTA, MANIFEST_RESERVE, ops)?;

        let mut errors = Vec::new();
        let mut warnings = Vec::new();
        let mut retained_staging_files = BTreeSet::new();
        if settings_lossy || out_path_lossy {
            warnings.push(String::from(
                "one or more non-UTF-8 paths used lossy encoding on this platform",
            ));
        }

        let resolved_name = publish_resolved_config(
            &mut sink,
            dir,
            &resolved,
            &mut errors,
            &mut retained_staging_files,
        );
        sink.reserve = MANIFEST_RESERVE.saturating_add(METADATA_LIMIT);

        let (commit, dirty) = probe_runtime_git(ops.git_dir);
        let provenance = if commit.is_none() || dirty.is_none() {
            warnings.push(String::from(
                "runtime git provenance unavailable (source_commit/source_dirty are null; runtime working tree is not verified build provenance)",
            ));
            "runtime git working tree unavailable; not verified build provenance"
        } else {
            "runtime git working tree, not verified build provenance"
        };
        let ffmpeg = probe_ffmpeg_version();
        if ffmpeg.is_none() {
            errors.push(String::from("FFmpeg version unavailable"));
        }

        let manifest = build_initial_manifest(
            options,
            seed,
            &InitialManifestFields {
                commit,
                dirty,
                provenance,
                resolved_name,
                fingerprint,
                settings_lossy,
                settings,
                effective_settings,
                out_path_value,
                ffmpeg,
            },
        );
        let streams = init_capture_layout(dir, &mut errors);
        let stream_intact = streams.each_ref().map(Option::is_some);
        sink.production = Some(ProductionCapture {
            manifest,
            streams,
            record_counts: [0; 3],
            stream_bytes: [0; 3],
            stream_intact,
            metadata_bytes: 0,
            errors,
            warnings,
            retained_staging_files,
            activations: BTreeMap::new(),
            activation_indices: Vec::new(),
            timeline_observed: false,
            frames: Vec::new(),
            selected_frames: Vec::new(),
            encoder_frames: 0,
            audio: Value::Null,
        });
        Ok(sink)
    }

    fn record(&mut self, stream: usize, record: &Value) {
        let Some(production) = self.production.as_mut() else {
            return;
        };
        let Some(slot) = production.streams.get_mut(stream) else {
            return;
        };
        let Some(count) = production.record_counts.get_mut(stream) else {
            return;
        };
        let Some(stream_bytes) = production.stream_bytes.get_mut(stream) else {
            return;
        };
        let Some(intact) = production.stream_intact.get_mut(stream) else {
            return;
        };
        if slot.is_none() {
            return;
        }
        let mut bytes = match serde_json::to_vec(record) {
            Ok(bytes) => bytes,
            Err(error) => {
                *intact = false;
                production
                    .errors
                    .push(format!("serialize timeline: {error}"));
                *slot = None;
                return;
            }
        };
        bytes.push(b'\n');
        let size = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        if *count >= RECORD_LIMIT
            || production.metadata_bytes.saturating_add(size) > METADATA_LIMIT
            || self
                .written
                .saturating_add(size)
                .saturating_add(MANIFEST_RESERVE)
                > self.limit
        {
            production.errors.push(format!(
                "timeline {stream} truncated at quota or record limit"
            ));
            let name = STREAM_NAMES.get(stream).copied().unwrap_or("timeline");
            if let Some(mut file) = slot.take()
                && let Err(error) = (self.ops.sync_file)(&mut file, name)
            {
                *intact = false;
                production.errors.push(format!("sync {name}: {error}"));
            }
            return;
        }
        if let Some(file) = slot.as_mut()
            && let Err(error) = file.write_all(&bytes)
        {
            let partial = file.metadata().ok().map_or(size, |metadata| {
                metadata.len().saturating_sub(*stream_bytes).min(size)
            });
            self.written = self.written.saturating_add(partial);
            production.metadata_bytes = production.metadata_bytes.saturating_add(partial);
            *stream_bytes = stream_bytes.saturating_add(partial);
            *intact = false;
            production
                .errors
                .push(format!("timeline {stream} write: {error}"));
            *slot = None;
            return;
        }
        self.written = self.written.saturating_add(size);
        production.metadata_bytes = production.metadata_bytes.saturating_add(size);
        *stream_bytes = stream_bytes.saturating_add(size);
        *count = count.saturating_add(1);
        self.reserve = MANIFEST_RESERVE
            .saturating_add(METADATA_LIMIT.saturating_sub(production.metadata_bytes));
    }

    fn error(&mut self, message: String) {
        if let Some(production) = self.production.as_mut() {
            production.errors.push(message);
        }
    }

    fn retain_staging(&mut self, rel_path: String) {
        if let Some(production) = self.production.as_mut() {
            production.retained_staging_files.insert(rel_path);
        }
    }

    fn silent_events(&mut self, timeline: &ExpandedTimeline) -> io::Result<()> {
        if let Some(production) = self.production.as_mut() {
            if let Some(mut file) = production.streams[1].take() {
                let sync_res = (self.ops.sync_file)(&mut file, "events.jsonl");
                drop(file);
                if let Err(error) = sync_res {
                    production.stream_intact[1] = false;
                    return Err(error);
                }
            }
            if !production.stream_intact[1] {
                return Err(io::Error::other(
                    "events timeline is incomplete; cannot map events without procedural SFX",
                ));
            }
        }
        let file = std::fs::File::open(self.dir.join("events.jsonl.part"))?;
        for line in io::BufReader::new(file).lines() {
            let event: Value = serde_json::from_str(&line?).map_err(io::Error::other)?;
            let source_index = event
                .get("source_index")
                .and_then(Value::as_u64)
                .ok_or_else(|| io::Error::other("event missing source index"))?;
            let ordinal = event
                .get("original_event_ordinal")
                .and_then(Value::as_u64)
                .ok_or_else(|| io::Error::other("event missing ordinal"))?;
            if let Some(entry) = timeline.entry_for_sim_index(source_index) {
                let eliminated = event
                    .get("event")
                    .and_then(|value| value.get("kind"))
                    .and_then(Value::as_str)
                    == Some("eliminated");
                let split = (entry.is_ko_split || entry.is_mini_ko_split)
                    && entry.extra_holds > 0
                    && eliminated;
                let frame = entry.start_render_frame.saturating_add(if split {
                    u64::from(entry.extra_holds)
                } else {
                    0
                });
                self.record(
                    2,
                    &json!({
                        "kind": "event_without_sfx",
                        "source_index": source_index,
                        "original_event_ordinal": ordinal,
                        "output_frame": frame,
                        "audio_sample_frame_offset": null,
                        "voice_status": "procedural_sfx_disabled"
                    }),
                );
            } else {
                self.record(
                    2,
                    &json!({
                        "kind": "trimmed_event",
                        "source_index": source_index,
                        "original_event_ordinal": ordinal,
                        "output_frame": null,
                        "audio_sample_frame_offset": null
                    }),
                );
            }
        }
        Ok(())
    }

    fn finalize_streams(&self, production: &mut ProductionCapture) {
        for ((slot, intact), name) in production
            .streams
            .iter_mut()
            .zip(production.stream_intact)
            .zip(STREAM_NAMES)
        {
            let mut stream_ok = intact;
            if let Some(mut file) = slot.take() {
                if let Err(error) = (self.ops.sync_file)(&mut file, name) {
                    stream_ok = false;
                    production.errors.push(format!("sync {name}: {error}"));
                }
                drop(file);
            }
            let stage_name = format!("{name}.part");
            let stage = self.dir.join(&stage_name);
            if !stream_ok {
                if stage.exists() {
                    production.retained_staging_files.insert(stage_name);
                    production
                        .errors
                        .push(format!("preserved incomplete staging file for {name}"));
                }
                continue;
            }
            if stage.exists() {
                match (self.ops.hard_link)(&stage, &self.dir.join(name)) {
                    Ok(()) => {
                        if let Err(error) = (self.ops.remove_file)(&stage) {
                            production.retained_staging_files.insert(stage_name.clone());
                            production.errors.push(format!(
                                "remove staging {stage_name} after publishing {name}: {error}"
                            ));
                        }
                    }
                    Err(error) => {
                        production.retained_staging_files.insert(stage_name);
                        production
                            .errors
                            .push(format!("publish {name}: {error}; staging file preserved"));
                    }
                }
            } else {
                production.errors.push(format!("missing timeline {name}"));
            }
        }
    }

    fn finalize_manifest(&mut self, manifest: &mut Value, status: &str) {
        self.reserve = MANIFEST_RESERVE;
        set_manifest(manifest, "resource_usage_bytes", json!(self.written));
        for _ in 0..8 {
            let Ok(bytes) = serde_json::to_vec_pretty(manifest) else {
                break;
            };
            let size = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
            let total = self.written.saturating_add(size);
            if manifest.get("resource_usage_bytes").and_then(Value::as_u64) == Some(total) {
                break;
            }
            set_manifest(manifest, "resource_usage_bytes", json!(total));
        }
        match serde_json::to_vec_pretty(manifest)
            .map_err(io::Error::other)
            .and_then(|bytes| self.write_staged("manifest.json", &bytes, false, true))
        {
            Ok(PublishOutcome {
                cleanup_error: None,
            }) => eprintln!(
                "CAPTURE {status} dir={} bytes={}",
                self.dir.display(),
                self.bytes_written()
            ),
            Ok(PublishOutcome {
                cleanup_error: Some(error),
            }) => eprintln!(
                "CAPTURE {status} dir={} bytes={} warning=\"remove staging manifest.json.part failed: {error}\"",
                self.dir.display(),
                self.bytes_written()
            ),
            Err(error) => {
                let stage_note = if self.dir.join("manifest.json.part").exists() {
                    " (staging preserved: manifest.json.part)"
                } else {
                    ""
                };
                eprintln!(
                    "CAPTURE FAILED dir={} manifest: {error}{stage_note}",
                    self.dir.display()
                );
            }
        }
    }

    fn archive_mastered_sfx_stream<R: Read>(
        &mut self,
        source: &mut R,
        size: u64,
        payload_len: u32,
        route: MasteredSfxRoute,
    ) -> io::Result<(Value, Option<io::Error>)> {
        if self
            .written
            .saturating_add(size)
            .saturating_add(self.reserve)
            > self.limit
        {
            return Err(io::Error::other("PCM exceeds capture quota"));
        }
        let stage_rel = "audio/mastered_sfx_pcm.wav.part";
        let target_rel = "audio/mastered_sfx_pcm.wav";
        let stage = self.dir.join(stage_rel);
        let target = self.dir.join(target_rel);
        let mut output = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&stage)?;
        let mut hasher = Sha256::new();
        let mut pcm_hasher = Sha256::new();
        let mut buffer = [0_u8; 8192];
        let mut bytes_read = 0_u64;
        let copy_result = (|| -> io::Result<()> {
            loop {
                let count = source.read(&mut buffer)?;
                if count == 0 {
                    break;
                }
                let next_total =
                    bytes_read.saturating_add(u64::try_from(count).unwrap_or(u64::MAX));
                if next_total > size {
                    return Err(io::Error::other(format!(
                        "mastered SFX byte count mismatch: read exceeded expected {size} bytes"
                    )));
                }
                let chunk = buffer
                    .get(..count)
                    .ok_or_else(|| io::Error::other("invalid read length"))?;
                output.write_all(chunk)?;
                hasher.update(chunk);
                let skip = usize::try_from(44_u64.saturating_sub(bytes_read))
                    .unwrap_or(usize::MAX)
                    .min(chunk.len());
                if let Some(pcm) = chunk.get(skip..) {
                    pcm_hasher.update(pcm);
                }
                bytes_read = next_total;
            }
            if bytes_read != size {
                return Err(io::Error::other(format!(
                    "mastered SFX byte count mismatch: expected {size} bytes, read {bytes_read}"
                )));
            }
            (self.ops.sync_file)(&mut output, target_rel)?;
            drop(output);
            (self.ops.hard_link)(&stage, &target)
        })();
        if let Err(error) = copy_result {
            self.account_failed_stage(&stage, bytes_read.max(size), false);
            if stage.exists() {
                self.retain_staging(String::from(stage_rel));
            }
            return Err(error);
        }
        self.written = self.written.saturating_add(size);
        let cleanup_error = (self.ops.remove_file)(&stage).err();
        let capture_point = match route {
            MasteredSfxRoute::DirectAacInput => {
                "mastered procedural SFX WAV, direct AAC encoder input"
            }
            MasteredSfxRoute::AutomixInput => "mastered procedural SFX WAV, FFmpeg automix input",
            _ => "mastered procedural SFX WAV, unknown route",
        };
        Ok((
            json!({
                "path": target_rel,
                "sha256_file": crate::render_cache::hex(&hasher.finalize()),
                "sha256_pcm": crate::render_cache::hex(&pcm_hasher.finalize()),
                "bytes": size,
                "sample_frames": u64::from(payload_len) / 4,
                "sample_rate": 48000,
                "channels": 2,
                "bits_per_sample": 16,
                "capture_point": capture_point
            }),
            cleanup_error,
        ))
    }

    pub(crate) fn finish(&mut self, result: Result<&ExportSummary, &RenderError>) {
        let Some(mut production) = self.production.take() else {
            return;
        };
        self.finalize_streams(&mut production);
        if let Ok(summary) = result {
            validate_completed_capture(&mut production, summary);
        }
        let status = match result {
            Err(error) => {
                production
                    .errors
                    .push(format!("production export: {error}"));
                "FAILED"
            }
            Ok(_) if !production.errors.is_empty() => "PARTIAL",
            Ok(_) => "COMPLETE",
        };
        if let Ok(summary) = result {
            set_manifest(
                &mut production.manifest,
                "result",
                json!({
                    "final_state_hash": summary.final_state_hash,
                    "output_frames": summary.total_frames,
                    "start_tick": summary.start_tick,
                    "first_contact_tick": summary.first_contact_tick,
                    "final_export_audio_enabled": summary.audio_enabled
                }),
            );
        }
        let retained: Vec<&String> = production.retained_staging_files.iter().collect();
        set_manifest(&mut production.manifest, "status", json!(status));
        set_manifest(&mut production.manifest, "audio", production.audio);
        set_manifest(&mut production.manifest, "frames", json!(production.frames));
        set_manifest(
            &mut production.manifest,
            "record_counts",
            json!(production.record_counts),
        );
        set_manifest(
            &mut production.manifest,
            "resource_usage_before_manifest_bytes",
            json!(self.written),
        );
        set_manifest(
            &mut production.manifest,
            "errors_and_truncation",
            json!(production.errors),
        );
        set_manifest(
            &mut production.manifest,
            "warnings",
            json!(production.warnings),
        );
        set_manifest(
            &mut production.manifest,
            "retained_staging_files",
            json!(retained),
        );
        set_manifest(
            &mut production.manifest,
            "limitations",
            json!([
                "Event-to-cast and impact attribution is unknown where the production event does not expose it.",
                "A zero event voice count can mean cooldown suppression or that the event has no sound recipe.",
                "Fallback KO punch voices are not attributed to an individual event.",
                "Fingerprint includes external audio asset paths but not asset contents.",
                "Source provenance describes the runtime working tree and does not attest the executable build.",
                "Finalized artifact publication requires same-directory hard-link support; no unsafe overwrite fallback is used."
            ]),
        );
        self.finalize_manifest(&mut production.manifest, status);
    }
}

struct InitialManifestFields {
    commit: Option<String>,
    dirty: Option<bool>,
    provenance: &'static str,
    resolved_name: Value,
    fingerprint: String,
    settings_lossy: bool,
    settings: Value,
    effective_settings: Value,
    out_path_value: Value,
    ffmpeg: Option<String>,
}

fn publish_resolved_config(
    sink: &mut CaptureSink,
    dir: &Path,
    resolved: &[u8],
    errors: &mut Vec<String>,
    retained_staging_files: &mut BTreeSet<String>,
) -> Value {
    match sink.write_staged("resolved-config.json", resolved, false, true) {
        Ok(outcome) => {
            if let Some(error) = outcome.cleanup_error {
                retained_staging_files.insert(String::from("resolved-config.json.part"));
                errors.push(format!(
                    "remove staging resolved-config.json.part after publishing resolved-config.json: {error}"
                ));
            }
            Value::String(String::from("resolved-config.json"))
        }
        Err(error) => {
            if dir.join("resolved-config.json.part").exists() {
                retained_staging_files.insert(String::from("resolved-config.json.part"));
            }
            errors.push(format!("publish resolved-config.json: {error}"));
            Value::Null
        }
    }
}

fn build_initial_manifest(
    options: &ExportOptions,
    seed: u64,
    fields: &InitialManifestFields,
) -> Value {
    let (width, height) = sim_render::RenderConfig::new(options.aspect).dimensions();
    json!({
        "capture_schema_version": 1,
        "status": "IN_PROGRESS",
        "source_commit": fields.commit,
        "source_dirty": fields.dirty,
        "source_provenance": fields.provenance,
        "resolved_configuration": fields.resolved_name,
        "effective_seed": seed,
        "configuration_fingerprint": {
            "algorithm": "sha256",
            "format": "canonical serde_json compact, recursively sorted object keys, version 1",
            "version": 1,
            "path_identity_lossless": !fields.settings_lossy,
            "value": fields.fingerprint
        },
        "export_settings": fields.settings,
        "effective_export_settings": fields.effective_settings,
        "output": {"width": width, "height": height, "fps": 60, "path": fields.out_path_value},
        "audio_format": {"sample_rate": 48000, "channels": 2, "format": "pcm_s16le"},
        "ffmpeg_version": fields.ffmpeg,
        "renderer": null,
        "limits": {
            "max_raw_frames": FRAME_LIMIT,
            "sidecar_bytes": QUOTA,
            "metadata_bytes": METADATA_LIMIT,
            "records_per_timeline": RECORD_LIMIT
        },
    })
}

fn init_capture_layout(dir: &Path, errors: &mut Vec<String>) -> [Option<std::fs::File>; 3] {
    for subdir in ["audio", "frames"] {
        if let Err(error) = fs::create_dir(dir.join(subdir)) {
            errors.push(format!("create {subdir}: {error}"));
        }
    }
    let mut streams: [Option<std::fs::File>; 3] = [None, None, None];
    for (slot, name) in streams.iter_mut().zip(STREAM_NAMES) {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(dir.join(format!("{name}.part")))
        {
            Ok(file) => *slot = Some(file),
            Err(error) => errors.push(format!("create {name}: {error}")),
        }
    }
    streams
}

fn validate_completed_capture(production: &mut ProductionCapture, summary: &ExportSummary) {
    if production.manifest.get("initial_pre_step").is_none() {
        production
            .errors
            .push(String::from("initial pre-step snapshot was not captured"));
    }
    if !production.timeline_observed {
        production.errors.push(String::from(
            "presentation timeline callback was not received",
        ));
    }
    if summary.total_frames > 0 && production.selected_frames.is_empty() {
        production.errors.push(format!(
            "no frames were selected for a {}-frame export",
            summary.total_frames
        ));
    }
    if production.encoder_frames != summary.total_frames {
        production.errors.push(format!(
            "encoder received {} frames; expected {}",
            production.encoder_frames, summary.total_frames
        ));
    }
    if production.frames.len() != production.selected_frames.len() {
        production.errors.push(format!(
            "captured {} of {} selected frames",
            production.frames.len(),
            production.selected_frames.len()
        ));
    }
    let sfx_enabled = production
        .manifest
        .get("export_settings")
        .and_then(|settings| settings.get("procedural_sfx_enabled"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if sfx_enabled
        && production
            .audio
            .get("sample_frames")
            .and_then(Value::as_u64)
            != Some(summary.total_frames.saturating_mul(800))
    {
        production.errors.push(String::from(
            "mastered SFX sample-frame count is missing or inconsistent",
        ));
    }
}

fn encode_path_value(path: &Path) -> (Value, bool) {
    if let Some(utf8) = path.to_str() {
        return (Value::String(utf8.to_owned()), false);
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let utf16_units: Vec<u16> = path.as_os_str().encode_wide().collect();
        (
            json!({
                "non_utf8": true,
                "encoding": "windows_utf16_units",
                "lossless": true,
                "utf16_units": utf16_units,
                "lossy_display": path.to_string_lossy().into_owned(),
            }),
            false,
        )
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let bytes_hex = crate::render_cache::hex(path.as_os_str().as_bytes());
        (
            json!({
                "non_utf8": true,
                "encoding": "unix_bytes_hex",
                "lossless": true,
                "bytes_hex": bytes_hex,
                "lossy_display": path.to_string_lossy().into_owned(),
            }),
            false,
        )
    }
    #[cfg(not(any(windows, unix)))]
    {
        (
            json!({
                "non_utf8": true,
                "encoding": "lossy_utf8",
                "lossless": false,
                "lossy_display": path.to_string_lossy().into_owned(),
            }),
            true,
        )
    }
}

fn encode_optional_path(path: Option<&Path>) -> (Value, bool) {
    match path {
        Some(path) => encode_path_value(path),
        None => (Value::Null, false),
    }
}

fn build_export_settings(options: &ExportOptions) -> (Value, bool) {
    let (voice_bank_dir, voice_lossy) = encode_optional_path(options.voice_bank_dir.as_deref());
    let (bgm_path, bgm_lossy) = encode_optional_path(options.bgm_path.as_deref());
    let settings = json!({
        "aspect": format!("{:?}", options.aspect),
        "theme": format!("{:?}", options.theme),
        "max_ticks": options.max_ticks,
        "post_ko_ticks": options.post_ko_ticks,
        "post_ko_secs": options.post_ko_secs,
        "procedural_sfx_enabled": options.enable_audio,
        "voice_bank_dir": voice_bank_dir,
        "bgm_path": bgm_path,
        "bgm_volume": options.bgm_volume,
        "bgm_start_secs": options.bgm_start_secs,
        "bgm_db": options.bgm_db,
        "sfx_db": options.sfx_db,
        "announcer_db": options.announcer_db,
        "loudnorm": options.loudnorm,
        "intro_announcer": format!("{:?}", options.intro_announcer),
        "match_banner": options.match_banner,
        "pre_contact_lead_secs": options.pre_contact_lead_secs,
        "hook_callout": options.hook_callout,
        "hook_callout_duration_secs": options.hook_callout_duration_secs,
    });
    (settings, voice_lossy || bgm_lossy)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn build_effective_export_settings(config: &MatchConfig, options: &ExportOptions) -> Value {
    let effective_post_ko_ticks = if let Some(secs) = options.post_ko_secs {
        (f64::from(secs) * 60.0).round().max(0.0) as u64
    } else if options.voice_bank_dir.is_some() && options.post_ko_ticks == DEFAULT_POST_KO_TICKS {
        DEFAULT_ANNOUNCER_POST_KO_TICKS
    } else {
        options.post_ko_ticks
    };
    let effective_intro_announcer = resolve_effective_intro_announcer(
        &config.contestants,
        options.intro_announcer,
        options.pre_contact_lead_secs,
    );
    let has_automix_sources = options.voice_bank_dir.is_some() || options.bgm_path.is_some();
    let final_export_audio_expected = options.enable_audio || has_automix_sources;
    let audio_routing = if has_automix_sources {
        "ffmpeg_automix"
    } else if options.enable_audio {
        "direct_aac"
    } else {
        "none"
    };
    json!({
        "post_ko_ticks": effective_post_ko_ticks,
        "intro_announcer": format!("{effective_intro_announcer:?}"),
        "procedural_sfx_enabled": options.enable_audio,
        "final_export_audio_expected": final_export_audio_expected,
        "audio_routing": audio_routing,
    })
}

fn canonicalize_json_value(value: Value) -> Value {
    match value {
        Value::Array(items) => {
            Value::Array(items.into_iter().map(canonicalize_json_value).collect())
        }
        Value::Object(map) => {
            let sorted: BTreeMap<String, Value> = map
                .into_iter()
                .map(|(k, v)| (k, canonicalize_json_value(v)))
                .collect();
            let mut out = serde_json::Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k, v);
            }
            Value::Object(out)
        }
        other => other,
    }
}

pub(crate) fn compute_config_fingerprint(
    config_value: &Value,
    seed: u64,
    settings: &Value,
) -> io::Result<String> {
    let input = canonicalize_json_value(json!({
        "version": 1,
        "config": config_value,
        "seed": seed,
        "export_settings": settings
    }));
    let bytes = serde_json::to_vec(&input).map_err(io::Error::other)?;
    Ok(crate::render_cache::hex(&Sha256::digest(&bytes)))
}

fn probe_runtime_git(git_dir: Option<&Path>) -> (Option<String>, Option<bool>) {
    let Some(dir) = git_dir else {
        return (None, None);
    };
    let run = |args: &[&str]| {
        std::process::Command::new("git")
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

fn probe_ffmpeg_version() -> Option<String> {
    std::process::Command::new("ffmpeg")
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

fn validate_wav_header(header: &[u8; 44], size: u64) -> io::Result<u32> {
    let length_bytes: [u8; 4] = header
        .get(40..44)
        .ok_or_else(|| io::Error::other("short WAV header"))?
        .try_into()
        .map_err(io::Error::other)?;
    let payload_len = u32::from_le_bytes(length_bytes);
    if header.get(0..4) != Some(b"RIFF")
        || header.get(8..16) != Some(b"WAVEfmt ")
        || header.get(16..24) != Some(&[16, 0, 0, 0, 1, 0, 2, 0])
        || header.get(24..28) != Some(&48_000_u32.to_le_bytes())
        || header.get(32..36) != Some(&[4, 0, 16, 0])
        || header.get(36..40) != Some(b"data")
        || u64::from(payload_len).checked_add(44) != Some(size)
        || !payload_len.is_multiple_of(4)
    {
        return Err(io::Error::other("unexpected production PCM WAV layout"));
    }
    Ok(payload_len)
}

fn select_capture_frames(activation_indices: &[u64], timeline: &ExpandedTimeline) -> Vec<u64> {
    if timeline.output_frames == 0 {
        return Vec::new();
    }
    let mut selected = BTreeSet::new();
    selected.insert(0);
    selected.insert(timeline.output_frames.saturating_sub(1));
    for (index, entry) in activation_indices
        .iter()
        .copied()
        .filter_map(|idx| timeline.entry_for_sim_index(idx).map(|entry| (idx, entry)))
        .take(3)
    {
        for frame in [
            entry.start_render_frame.saturating_sub(15),
            entry.start_render_frame,
        ] {
            if selected.len() < FRAME_LIMIT {
                selected.insert(frame);
            }
        }
        for offset in [15_u64, 30, 45] {
            if selected.len() < FRAME_LIMIT
                && let Some(later) = timeline.entry_for_sim_index(index.saturating_add(offset))
            {
                selected.insert(later.start_render_frame);
            }
        }
    }
    for index in 0..FRAME_LIMIT {
        if selected.len() >= FRAME_LIMIT {
            break;
        }
        selected.insert(
            timeline
                .output_frames
                .saturating_sub(1)
                .saturating_mul(index as u64)
                / (FRAME_LIMIT as u64 - 1),
        );
    }
    selected.into_iter().collect()
}

fn set_manifest(manifest: &mut Value, key: &str, value: Value) {
    if let Some(object) = manifest.as_object_mut() {
        object.insert(key.to_owned(), value);
    }
}

impl CaptureObserver for CaptureSink {
    fn adapter(&mut self, name: &str, backend: &str) {
        if let Some(production) = self.production.as_mut() {
            set_manifest(
                &mut production.manifest,
                "renderer",
                json!({"adapter": name, "backend": backend}),
            );
        }
    }

    fn initial_pre_step(&mut self, snapshot: &RenderSnapshot) {
        let Some(production) = self.production.as_mut() else {
            return;
        };
        if snapshot.tick != 0 || production.manifest.get("initial_pre_step").is_some() {
            self.error(String::from("invalid or duplicate pre-step snapshot"));
            return;
        }
        let snapshot_value = match serde_json::to_value(snapshot) {
            Ok(value) => value,
            Err(error) => {
                self.error(format!("serialize initial pre-step snapshot: {error}"));
                return;
            }
        };
        let observation = json!({
            "simulation_tick": snapshot.tick,
            "state_hash_sha256": snapshot.state_hash_sha256(),
            "snapshot": snapshot_value,
        });
        // Keep the optional snapshot within a bounded portion of the manifest reserve.
        match serde_json::to_vec_pretty(&observation) {
            Ok(bytes) if bytes.len() <= INITIAL_SNAPSHOT_LIMIT => {
                set_manifest(&mut production.manifest, "initial_pre_step", observation);
            }
            Ok(_) => self.error(format!(
                "initial pre-step snapshot exceeds {INITIAL_SNAPSHOT_LIMIT} bytes"
            )),
            Err(error) => self.error(format!("serialize initial pre-step snapshot: {error}")),
        }
    }

    fn simulation(&mut self, source_index: u64, snapshot: &RenderSnapshot) {
        for (ordinal, event) in snapshot.events.iter().enumerate() {
            let mut activation_ordinal = None;
            if let Some(production) = self.production.as_mut() {
                if let SimEvent::UltimateActivated { runner_id, .. } = event {
                    let count = production.activations.entry(runner_id.clone()).or_default();
                    *count = count.saturating_add(1);
                    activation_ordinal = Some(*count);
                    if production.activation_indices.last() != Some(&source_index)
                        && production.activation_indices.len() < ACTIVATION_INDEX_CAP
                    {
                        production.activation_indices.push(source_index);
                    }
                } else if let SimEvent::UltimateEnded { runner_id, .. } = event {
                    activation_ordinal = production.activations.get(runner_id).copied();
                }
            }
            match serde_json::to_value(event) {
                Ok(event_value) => self.record(
                    1,
                    &json!({
                        "source_index": source_index,
                        "simulation_tick": snapshot.tick,
                        "original_event_ordinal": ordinal,
                        "activation_ordinal": activation_ordinal,
                        "event": event_value
                    }),
                ),
                Err(error) => {
                    self.error(format!("serialize event {source_index}/{ordinal}: {error}"));
                }
            }
        }
        let mut effects = Vec::with_capacity(snapshot.signature_effects.len());
        for effect in &snapshot.signature_effects {
            let ordinal = self
                .production
                .as_ref()
                .and_then(|p| p.activations.get(&effect.runner_id))
                .copied();
            match serde_json::to_value(effect) {
                Ok(effect_value) => {
                    effects.push(json!({"effect": effect_value, "activation_ordinal": ordinal}));
                }
                Err(error) => {
                    self.error(format!(
                        "serialize signature effect {source_index}: {error}"
                    ));
                }
            }
        }
        let projectiles_value = match serde_json::to_value(&snapshot.projectiles) {
            Ok(value) => value,
            Err(error) => {
                self.error(format!("serialize projectiles {source_index}: {error}"));
                Value::Array(Vec::new())
            }
        };
        let ultimate_mode_value = match serde_json::to_value(snapshot.ultimate_mode) {
            Ok(value) => value,
            Err(error) => {
                self.error(format!("serialize ultimate_mode {source_index}: {error}"));
                Value::Null
            }
        };
        self.record(
            0,
            &json!({
                "source_index": source_index,
                "simulation_tick": snapshot.tick,
                "state_hash_sha256": snapshot.state_hash_sha256(),
                "ultimate_mode": ultimate_mode_value,
                "signature_effects": effects,
                "projectiles": projectiles_value,
                "hit_stop_ticks": snapshot.hit_stop_ticks
            }),
        );
    }

    fn timeline(&mut self, timeline: &ExpandedTimeline) {
        if let Some(production) = self.production.as_mut() {
            production.timeline_observed = true;
            set_manifest(
                &mut production.manifest,
                "planned_output_frames",
                json!(timeline.output_frames),
            );
            set_manifest(
                &mut production.manifest,
                "trim_start_source_index",
                json!(timeline.start_tick),
            );
            production.selected_frames =
                select_capture_frames(&production.activation_indices, timeline);
            set_manifest(
                &mut production.manifest,
                "frame_selection",
                json!(
                    "up to 16 frames, prioritizing first three presented activation source indices and output endpoints"
                ),
            );
            set_manifest(
                &mut production.manifest,
                "capture_window",
                json!({
                    "first_output_frame": 0,
                    "last_output_frame": timeline.output_frames.saturating_sub(1),
                    "scope": "entire production output; pre-trim simulation metadata retained"
                }),
            );
        }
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
                self.record(
                    2,
                    &json!({
                        "kind": kind,
                        "source_index": entry.sim_index,
                        "output_frame": frame,
                        "subframe": sub,
                        "interpolation_alpha": if entry.slowmo_frames > 1 {
                            Some(f64::from(sub) / f64::from(entry.slowmo_frames))
                        } else {
                            None
                        },
                        "extra_holds": entry.extra_holds,
                        "ko_split": entry.is_ko_split,
                        "mini_ko_split": entry.is_mini_ko_split,
                        "audio_sample_frame_offset": frame.saturating_mul(800)
                    }),
                );
            }
        }
        let sfx_disabled = self
            .production
            .as_ref()
            .and_then(|production| production.manifest.get("export_settings"))
            .and_then(|settings| settings.get("procedural_sfx_enabled"))
            .and_then(Value::as_bool)
            == Some(false);
        if sfx_disabled && let Err(error) = self.silent_events(timeline) {
            self.error(format!("map events without SFX: {error}"));
        }
    }

    fn audio_event(&mut self, event: &AudioEventObservation) {
        self.record(
            2,
            &json!({
                "kind": "audio_event",
                "source_index": event.source_index,
                "original_event_ordinal": event.original_ordinal,
                "mixer_batch_ordinal": event.mixer_batch_ordinal,
                "ordinal_in_batch": event.ordinal_in_batch,
                "batch_kind": event.batch_kind.as_str(),
                "output_frame": event.output_frame,
                "audio_sample_frame_offset": event.output_frame.saturating_mul(800),
                "emitted_voice_count": event.emitted_voices,
                "voice_status": if event.emitted_voices > 0 {
                    "emitted"
                } else {
                    "no_voice_suppressed_or_no_recipe"
                }
            }),
        );
    }

    fn trimmed_event(&mut self, source_index: u64, original_ordinal: usize) {
        self.record(
            2,
            &json!({
                "kind": "trimmed_event",
                "source_index": source_index,
                "original_event_ordinal": original_ordinal,
                "output_frame": null,
                "audio_sample_frame_offset": null
            }),
        );
    }

    fn mastered_sfx(&mut self, path: &Path, route: MasteredSfxRoute) {
        let result = (|| -> io::Result<(Value, Option<io::Error>)> {
            let mut source = std::fs::File::open(path)?;
            let size = source.metadata()?.len();
            let mut header = [0_u8; 44];
            source.read_exact(&mut header)?;
            let payload_len = validate_wav_header(&header, size)?;
            source.rewind()?;
            self.archive_mastered_sfx_stream(&mut source, size, payload_len, route)
        })();
        match result {
            Ok((value, cleanup_error)) => {
                if let Some(production) = self.production.as_mut() {
                    production.audio = value;
                }
                if let Some(error) = cleanup_error {
                    self.retain_staging(String::from("audio/mastered_sfx_pcm.wav.part"));
                    self.error(format!(
                        "remove staging audio/mastered_sfx_pcm.wav.part after publishing audio/mastered_sfx_pcm.wav: {error}"
                    ));
                }
            }
            Err(error) => {
                if self.dir.join("audio/mastered_sfx_pcm.wav.part").exists() {
                    self.retain_staging(String::from("audio/mastered_sfx_pcm.wav.part"));
                }
                self.error(format!("archive mastered SFX: {error}"));
            }
        }
    }

    fn frame(&mut self, output_frame: u64, width: u32, height: u32, rgba: &[u8]) {
        if let Some(production) = self.production.as_mut() {
            production.encoder_frames = production.encoder_frames.saturating_add(1);
        }
        self.record(
            2,
            &json!({"kind": "encoder_frame", "output_frame": output_frame}),
        );
        let selected = self
            .production
            .as_ref()
            .is_some_and(|p| p.selected_frames.contains(&output_frame));
        if !selected {
            return;
        }
        let name = format!("frames/{output_frame:08}.rgba");
        match self.write_optional(&name, rgba) {
            Ok(outcome) => {
                if let Some(production) = self.production.as_mut() {
                    production.frames.push(json!({
                        "path": name,
                        "output_frame": output_frame,
                        "width": width,
                        "height": height,
                        "pixel_format": "rgba8",
                        "row_stride": u64::from(width).saturating_mul(4),
                        "row_layout": "tightly packed top-to-bottom",
                        "sha256": crate::render_cache::hex(&Sha256::digest(rgba))
                    }));
                }
                if let Some(error) = outcome.cleanup_error {
                    let stage_rel = format!("{name}.part");
                    self.retain_staging(stage_rel.clone());
                    self.error(format!(
                        "remove staging {stage_rel} after publishing {name}: {error}"
                    ));
                }
            }
            Err(error) => {
                let stage_rel = format!("{name}.part");
                if self.dir.join(&stage_rel).exists() {
                    self.retain_staging(stage_rel);
                }
                self.error(format!("frame {output_frame}: {error}"));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn path(name: &str) -> std::path::PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "kurok-capture-{name}-{}-{nonce}",
            std::process::id()
        ))
    }

    #[test]
    fn existing_directory_is_never_overwritten() {
        let dir = path("existing");
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("keep"), b"original").unwrap();
        assert!(CaptureSink::create(&dir, 1024, 128).is_err());
        assert_eq!(std::fs::read(dir.join("keep")).unwrap(), b"original");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn optional_data_cannot_consume_critical_reserve() {
        let dir = path("quota");
        let mut sink = CaptureSink::create(&dir, 10, 4).unwrap();
        assert!(sink.write_optional("frame", b"1234567").is_err());
        sink.write_required("metadata", b"1234").unwrap();
        assert_eq!(sink.bytes_written(), 4);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn stale_staging_file_is_preserved() {
        let dir = path("staging");
        let mut sink = CaptureSink::create(&dir, 1024, 0).unwrap();
        std::fs::write(dir.join("frame.part"), b"evidence").unwrap();
        assert!(sink.write_optional("frame", b"data").is_err());
        assert_eq!(std::fs::read(dir.join("frame.part")).unwrap(), b"evidence");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn existing_artifact_is_never_overwritten() {
        let dir = path("artifact");
        let mut sink = CaptureSink::create(&dir, 1024, 0).unwrap();
        std::fs::write(dir.join("frame"), b"original").unwrap();
        assert!(sink.write_optional("frame", b"replacement").is_err());
        assert_eq!(std::fs::read(dir.join("frame")).unwrap(), b"original");
        assert_eq!(sink.bytes_written(), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn failed_stream_is_reported_and_other_streams_remain_available() {
        let dir = path("stream");
        let config = sim_core::build_duel_match(48_209, "demon_katana", "aegis_shield").unwrap();
        let options = sim_render::ExportOptions::new(
            sim_render::AspectRatio::Vertical9x16,
            dir.with_extension("mp4"),
        );
        let mut sink = CaptureSink::create_production(&dir, &config, 48_209, &options).unwrap();
        let input = std::fs::File::open(dir.join("resolved-config.json")).unwrap();
        *sink
            .production
            .as_mut()
            .unwrap()
            .streams
            .get_mut(0)
            .unwrap() = Some(input);
        sink.record(0, &serde_json::json!({"tick": 1}));
        sink.record(1, &serde_json::json!({"event": "still available"}));
        let production = sink.production.as_ref().unwrap();
        assert!(
            production
                .errors
                .iter()
                .any(|error| error.contains("timeline 0 write"))
        );
        assert_eq!(production.record_counts.get(1), Some(&1));
        drop(sink);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn production_export_survives_capture_quota_and_sink_failures()
    -> Result<(), Box<dyn std::error::Error>> {
        for quota_failure in [true, false] {
            let dir = path("production-failure");
            std::fs::create_dir(&dir)?;
            let capture_dir = dir.join("capture");
            let config = sim_core::build_duel_match(48_209, "demon_katana", "aegis_shield")?;
            let mut options = sim_render::ExportOptions::new(
                sim_render::AspectRatio::Vertical9x16,
                dir.join("production.mp4"),
            );
            options.max_ticks = Some(2);
            options.enable_audio = false;
            let mut sink = CaptureSink::create_production(&capture_dir, &config, 48_209, &options)?;
            if quota_failure {
                sink.limit = sink.written + MANIFEST_RESERVE + 200;
            } else {
                let input = std::fs::File::open(capture_dir.join("resolved-config.json"))?;
                if let Some(production) = sink.production.as_mut()
                    && let Some(slot) = production.streams.get_mut(0)
                {
                    *slot = Some(input);
                }
            }
            let result =
                sim_render::export_match_to_mp4_observed(&config, 48_209, &options, &mut sink);
            sink.finish(result.as_ref());
            assert_eq!(result?.total_frames, 2);
            let manifest: Value =
                serde_json::from_slice(&std::fs::read(capture_dir.join("manifest.json"))?)?;
            assert_eq!(
                manifest.get("status").and_then(Value::as_str),
                Some("PARTIAL")
            );
            let errors = manifest
                .get("errors_and_truncation")
                .and_then(Value::as_array)
                .ok_or("missing errors")?;
            assert!(
                errors.iter().any(
                    |value| value.as_str().is_some_and(|error| if quota_failure {
                        error.contains("quota")
                    } else {
                        error.contains("timeline 0 write")
                    })
                )
            );
            assert!(dir.join("production.mp4").metadata()?.len() > 0);
            std::fs::remove_dir_all(dir)?;
        }
        Ok(())
    }

    #[test]
    fn simultaneous_activations_deduplicate_source_indices_for_frame_selection() {
        let dir = path("dedup-activations");
        let config = sim_core::build_duel_match(48_209, "demon_katana", "aegis_shield").unwrap();
        let options = sim_render::ExportOptions::new(
            sim_render::AspectRatio::Vertical9x16,
            dir.with_extension("mp4"),
        );
        let mut sink = CaptureSink::create_production(&dir, &config, 48_209, &options).unwrap();
        let make_activation = |tick: u64, runner: &str| SimEvent::UltimateActivated {
            tick,
            runner_id: runner.to_owned(),
            ultimate_name: String::from("Signature"),
            duration_ticks: 48,
            position: [0.0, 0.0],
        };
        let mut world = sim_core::SimulationWorld::try_new(&config).unwrap();
        let mut snap0 = world.step_tick();
        snap0.events = vec![
            make_activation(1, "boss"),
            make_activation(1, "raider_1"),
            make_activation(1, "raider_2"),
            make_activation(1, "raider_3"),
            make_activation(1, "raider_4"),
            make_activation(1, "raider_5"),
        ];
        sink.simulation(0, &snap0);

        let mut snap100 = world.step_tick();
        snap100.tick = 101;
        snap100.events = vec![make_activation(101, "boss")];
        sink.simulation(100, &snap100);

        let mut snap200 = world.step_tick();
        snap200.tick = 201;
        snap200.events = vec![make_activation(201, "raider_1")];
        sink.simulation(200, &snap200);

        let production = sink.production.as_ref().unwrap();
        assert_eq!(production.activation_indices, vec![0, 100, 200]);
        assert_eq!(production.activations.get("boss"), Some(&2));
        assert_eq!(production.activations.get("raider_1"), Some(&2));
        drop(sink);
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn write_test_wav(path: &Path, sample_frames: u32) -> io::Result<u64> {
        let payload_len = sample_frames * 4;
        let riff_len = 36 + payload_len;
        let mut bytes = Vec::with_capacity(44 + payload_len as usize);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&riff_len.to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&[16, 0, 0, 0, 1, 0, 2, 0]);
        bytes.extend_from_slice(&48_000_u32.to_le_bytes());
        bytes.extend_from_slice(&192_000_u32.to_le_bytes());
        bytes.extend_from_slice(&[4, 0, 16, 0]);
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&payload_len.to_le_bytes());
        bytes.resize(44 + payload_len as usize, 0x2A);
        fs::write(path, &bytes)?;
        Ok(bytes.len() as u64)
    }

    #[cfg(any(windows, unix))]
    fn non_utf8_path(tag: u16) -> PathBuf {
        #[cfg(windows)]
        {
            use std::ffi::OsString;
            use std::os::windows::ffi::OsStringExt;
            let units = [u16::from(b'p'), u16::from(b'_'), 0xD800 + tag];
            PathBuf::from(OsString::from_wide(&units))
        }
        #[cfg(unix)]
        {
            use std::ffi::OsStr;
            use std::os::unix::ffi::OsStrExt;
            let bytes = [b'p', b'_', 0xFF, (tag as u8).wrapping_add(1)];
            PathBuf::from(OsStr::from_bytes(&bytes))
        }
    }

    #[cfg(any(windows, unix))]
    #[test]
    fn non_utf8_paths_do_not_panic_and_produce_distinct_fingerprints()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir_a = path("non-utf8-a");
        let dir_b = path("non-utf8-b");
        let config = sim_core::build_duel_match(48_209, "demon_katana", "aegis_shield")?;

        let mut opts_a =
            sim_render::ExportOptions::new(sim_render::AspectRatio::Vertical9x16, non_utf8_path(0));
        opts_a.bgm_path = Some(non_utf8_path(1));
        opts_a.voice_bank_dir = Some(non_utf8_path(2));

        let mut opts_b =
            sim_render::ExportOptions::new(sim_render::AspectRatio::Vertical9x16, non_utf8_path(0));
        opts_b.bgm_path = Some(non_utf8_path(3));
        opts_b.voice_bank_dir = Some(non_utf8_path(2));

        let sink_a = CaptureSink::create_production(&dir_a, &config, 48_209, &opts_a)?;
        let sink_b = CaptureSink::create_production(&dir_b, &config, 48_209, &opts_b)?;
        let fp_a = sink_a
            .production
            .as_ref()
            .and_then(|p| p.manifest.get("configuration_fingerprint"))
            .and_then(|f| f.get("value"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        let fp_b = sink_b
            .production
            .as_ref()
            .and_then(|p| p.manifest.get("configuration_fingerprint"))
            .and_then(|f| f.get("value"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        assert!(fp_a.is_some());
        assert_ne!(
            fp_a, fp_b,
            "distinct non-UTF-8 external paths must not collide in configuration_fingerprint"
        );
        let bgm_entry = sink_a
            .production
            .as_ref()
            .and_then(|p| p.manifest.get("export_settings"))
            .and_then(|s| s.get("bgm_path"))
            .ok_or("missing bgm_path")?;
        assert_eq!(
            bgm_entry.get("non_utf8").and_then(Value::as_bool),
            Some(true)
        );
        assert_eq!(
            bgm_entry.get("lossless").and_then(Value::as_bool),
            Some(true)
        );
        drop(sink_a);
        drop(sink_b);
        fs::remove_dir_all(dir_a)?;
        fs::remove_dir_all(dir_b)?;
        Ok(())
    }

    #[test]
    fn mastered_sfx_respects_remaining_metadata_reserve() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = path("pcm-reserve");
        let wav_path = dir.with_extension("wav");
        let wav_size = write_test_wav(&wav_path, 400)?;
        let config = sim_core::build_duel_match(48_209, "demon_katana", "aegis_shield")?;
        let options = sim_render::ExportOptions::new(
            sim_render::AspectRatio::Vertical9x16,
            dir.with_extension("mp4"),
        );
        let mut sink = CaptureSink::create_production(&dir, &config, 48_209, &options)?;
        sink.record(0, &json!({"tick": 1}));
        sink.limit = sink.written + wav_size + MANIFEST_RESERVE + 64;
        sink.mastered_sfx(&wav_path, MasteredSfxRoute::DirectAacInput);

        let production = sink.production.as_ref().ok_or("missing production")?;
        assert_eq!(production.audio, Value::Null);
        assert!(
            production.errors.iter().any(|err| err.contains("quota")),
            "expected quota error, got {:?}",
            production.errors
        );
        assert!(!dir.join("audio/mastered_sfx_pcm.wav").exists());
        drop(sink);
        fs::remove_file(wav_path)?;
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn trimmed_activations_do_not_consume_rgba_priority_slots()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = path("trimmed-priority");
        let config = sim_core::build_duel_match(48_209, "demon_katana", "aegis_shield")?;
        let mut options = sim_render::ExportOptions::new(
            sim_render::AspectRatio::Vertical9x16,
            dir.with_extension("mp4"),
        );
        options.enable_audio = false;
        let mut sink = CaptureSink::create_production(&dir, &config, 48_209, &options)?;
        let mut world = sim_core::SimulationWorld::try_new(&config)?;
        let mut snapshots = Vec::with_capacity(120);
        for idx in 0_u64..120 {
            let mut snap = world.step_tick();
            snap.events.clear();
            if matches!(idx, 0 | 1 | 2 | 50 | 80) {
                snap.events.push(SimEvent::UltimateActivated {
                    tick: snap.tick,
                    runner_id: String::from("demon_katana"),
                    ultimate_name: String::from("Iaido Flash Cut"),
                    duration_ticks: 44,
                    position: [0.0, 0.0],
                });
            }
            sink.simulation(idx, &snap);
            snapshots.push(snap);
        }
        let timeline = sim_render::build_expanded_timeline(&snapshots, 10, None);
        sink.timeline(&timeline);
        let selected = &sink
            .production
            .as_ref()
            .ok_or("missing production")?
            .selected_frames;
        for expected in [25_u64, 40, 55, 70] {
            assert!(
                selected.contains(&expected),
                "expected post-trim activation/pre-roll frame {expected} in {selected:?}"
            );
        }
        drop(sink);
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn finish_rejects_complete_when_timeline_or_frame_selection_missing()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = path("missing-timeline");
        let config = sim_core::build_duel_match(48_209, "demon_katana", "aegis_shield")?;
        let mut options = sim_render::ExportOptions::new(
            sim_render::AspectRatio::Vertical9x16,
            dir.with_extension("mp4"),
        );
        options.enable_audio = false;
        let mut sink = CaptureSink::create_production(&dir, &config, 48_209, &options)?;
        sink.frame(0, 1080, 1920, &[0; 16]);
        sink.frame(1, 1080, 1920, &[0; 16]);
        let summary = ExportSummary {
            out_path: dir.with_extension("mp4"),
            seed: 48_209,
            width: 1080,
            height: 1920,
            total_frames: 2,
            duration_secs: 2.0 / 60.0,
            audio_enabled: false,
            winner_id: None,
            start_tick: 0,
            first_contact_tick: None,
            final_state_hash: String::from("abc"),
            hitstop: sim_render::HitstopStats::default(),
            slowmo_lead_frames: 0,
            follow_through_frames: 0,
            follow_through_duration_secs: 0.0,
            follow_through_arc_deg: 0.0,
        };
        sink.finish(Ok(&summary));
        let manifest: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        assert_eq!(
            manifest.get("status").and_then(Value::as_str),
            Some("PARTIAL"),
            "missing timeline/frame selection must never yield COMPLETE"
        );
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    fn dummy_summary(out_path: PathBuf, total_frames: u64, audio_enabled: bool) -> ExportSummary {
        let frames_f32 = f32::from(u16::try_from(total_frames).unwrap_or(u16::MAX));
        ExportSummary {
            out_path,
            seed: 48_209,
            width: 1080,
            height: 1920,
            total_frames,
            duration_secs: frames_f32 / 60.0,
            audio_enabled,
            winner_id: None,
            start_tick: 0,
            first_contact_tick: None,
            final_state_hash: String::from("abc"),
            hitstop: sim_render::HitstopStats::default(),
            slowmo_lead_frames: 0,
            follow_through_frames: 0,
            follow_through_duration_secs: 0.0,
            follow_through_arc_deg: 0.0,
        }
    }

    fn read_jsonl(path: &Path) -> Result<Vec<Value>, Box<dyn std::error::Error>> {
        let text = fs::read_to_string(path)?;
        let mut rows = Vec::new();
        for line in text.lines() {
            if !line.trim().is_empty() {
                rows.push(serde_json::from_str(line)?);
            }
        }
        Ok(rows)
    }

    #[test]
    fn hard_link_failure_preserves_staging_evidence_without_unsafe_overwrite()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = path("hard-link-fail");
        let config = sim_core::build_duel_match(48_209, "demon_katana", "aegis_shield")?;
        let mut options = sim_render::ExportOptions::new(
            sim_render::AspectRatio::Vertical9x16,
            dir.with_extension("mp4"),
        );
        options.enable_audio = false;
        let ops = FileOps {
            hard_link: |_, _| Err(io::Error::new(io::ErrorKind::Unsupported, "no hard links")),
            ..FileOps::default()
        };
        // Startup must NOT abort capture after `create_dir`; it records the failure and continues.
        let mut sink =
            CaptureSink::create_production_with_ops(&dir, &config, 48_209, &options, ops)?;
        let mut world = sim_core::SimulationWorld::try_new(&config)?;
        let snap = world.step_tick();
        sink.simulation(0, &snap);
        let timeline = sim_render::build_expanded_timeline(&[snap], 0, None);
        sink.timeline(&timeline);
        sink.frame(0, 1080, 1920, &[1, 2, 3, 4]);
        let summary = dummy_summary(dir.with_extension("mp4"), 1, false);
        sink.finish(Ok(&summary));

        // Finalized files must NOT be silently created via unsafe fallback; staging `.part`
        // evidence for config, streams, and manifest is preserved.
        assert!(!dir.join("resolved-config.json").exists());
        assert!(dir.join("resolved-config.json.part").exists());
        assert!(!dir.join("simulation.jsonl").exists());
        assert!(dir.join("simulation.jsonl.part").exists());
        assert!(!dir.join("events.jsonl").exists());
        assert!(dir.join("events.jsonl.part").exists());
        assert!(!dir.join("presentation.jsonl").exists());
        assert!(dir.join("presentation.jsonl.part").exists());
        assert!(!dir.join("manifest.json").exists());
        assert!(dir.join("manifest.json.part").exists());
        let staged_manifest: Value =
            serde_json::from_slice(&fs::read(dir.join("manifest.json.part"))?)?;
        assert_eq!(
            staged_manifest.get("status").and_then(Value::as_str),
            Some("PARTIAL")
        );
        assert_eq!(
            staged_manifest.get("resolved_configuration"),
            Some(&Value::Null)
        );
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn staging_cleanup_failure_preserves_finalized_artifact_metadata_and_marks_partial()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = path("cleanup-fail");
        let wav_path = dir.with_extension("wav");
        let _ = write_test_wav(&wav_path, 800)?;
        let config = sim_core::build_duel_match(48_209, "demon_katana", "aegis_shield")?;
        let options = sim_render::ExportOptions::new(
            sim_render::AspectRatio::Vertical9x16,
            dir.with_extension("mp4"),
        );
        let ops = FileOps {
            remove_file: |_| Err(io::Error::new(io::ErrorKind::PermissionDenied, "locked")),
            ..FileOps::default()
        };
        let mut sink =
            CaptureSink::create_production_with_ops(&dir, &config, 48_209, &options, ops)?;
        let mut world = sim_core::SimulationWorld::try_new(&config)?;
        let snap = world.step_tick();
        sink.simulation(0, &snap);
        let timeline = sim_render::build_expanded_timeline(&[snap], 0, None);
        sink.timeline(&timeline);
        sink.mastered_sfx(&wav_path, MasteredSfxRoute::DirectAacInput);
        sink.frame(0, 2, 2, &[9; 16]);
        let summary = dummy_summary(dir.with_extension("mp4"), 1, true);
        sink.finish(Ok(&summary));

        // All finalized artifacts exist AND their metadata is preserved in manifest.json.
        assert!(dir.join("resolved-config.json").exists());
        assert!(dir.join("audio/mastered_sfx_pcm.wav").exists());
        assert!(dir.join("frames/00000000.rgba").exists());
        assert!(dir.join("manifest.json").exists());
        let manifest: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        assert_eq!(
            manifest.get("status").and_then(Value::as_str),
            Some("PARTIAL")
        );
        assert_eq!(
            manifest
                .get("resolved_configuration")
                .and_then(Value::as_str),
            Some("resolved-config.json")
        );
        assert_eq!(
            manifest
                .get("audio")
                .and_then(|a| a.get("sample_frames"))
                .and_then(Value::as_u64),
            Some(800)
        );
        assert_eq!(
            manifest
                .get("frames")
                .and_then(Value::as_array)
                .map(Vec::len),
            Some(1)
        );
        let retained: Vec<&str> = manifest
            .get("retained_staging_files")
            .and_then(Value::as_array)
            .ok_or("missing retained_staging_files")?
            .iter()
            .filter_map(Value::as_str)
            .collect();
        for expected in [
            "resolved-config.json.part",
            "simulation.jsonl.part",
            "events.jsonl.part",
            "presentation.jsonl.part",
            "audio/mastered_sfx_pcm.wav.part",
            "frames/00000000.rgba.part",
        ] {
            assert!(
                retained.contains(&expected),
                "expected {expected} in retained_staging_files={retained:?}"
            );
        }
        fs::remove_file(wav_path)?;
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn stream_sync_failure_prevents_jsonl_publication_and_preserves_part()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = path("sync-fail");
        let config = sim_core::build_duel_match(48_209, "demon_katana", "aegis_shield")?;
        let mut options = sim_render::ExportOptions::new(
            sim_render::AspectRatio::Vertical9x16,
            dir.with_extension("mp4"),
        );
        options.enable_audio = false;
        let ops = FileOps {
            sync_file: |file, name| {
                if name == "simulation.jsonl" {
                    Err(io::Error::other("injected sync failure"))
                } else {
                    file.flush().and_then(|()| file.sync_all())
                }
            },
            ..FileOps::default()
        };
        let mut sink =
            CaptureSink::create_production_with_ops(&dir, &config, 48_209, &options, ops)?;
        let mut world = sim_core::SimulationWorld::try_new(&config)?;
        let snap = world.step_tick();
        sink.simulation(0, &snap);
        let timeline = sim_render::build_expanded_timeline(&[snap], 0, None);
        sink.timeline(&timeline);
        sink.frame(0, 2, 2, &[7; 16]);
        let summary = dummy_summary(dir.with_extension("mp4"), 1, false);
        sink.finish(Ok(&summary));

        assert!(
            !dir.join("simulation.jsonl").exists(),
            "un-synced stream must not be published as .jsonl"
        );
        assert!(
            dir.join("simulation.jsonl.part").exists(),
            "incomplete staging file must be preserved"
        );
        assert!(dir.join("events.jsonl").exists());
        assert!(dir.join("presentation.jsonl").exists());
        let manifest: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        assert_eq!(
            manifest.get("status").and_then(Value::as_str),
            Some("PARTIAL")
        );
        assert!(
            manifest
                .get("retained_staging_files")
                .and_then(Value::as_array)
                .is_some_and(|arr| arr
                    .iter()
                    .any(|v| v.as_str() == Some("simulation.jsonl.part")))
        );
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn mastered_sfx_rejects_short_and_long_byte_count_mismatches()
    -> Result<(), Box<dyn std::error::Error>> {
        for actual_len in [100_usize, 500_usize] {
            let dir = path("pcm-mismatch");
            let config = sim_core::build_duel_match(48_209, "demon_katana", "aegis_shield")?;
            let options = sim_render::ExportOptions::new(
                sim_render::AspectRatio::Vertical9x16,
                dir.with_extension("mp4"),
            );
            let mut sink = CaptureSink::create_production(&dir, &config, 48_209, &options)?;
            let before = sink.bytes_written();
            let mut cursor = io::Cursor::new(vec![0x55_u8; actual_len]);
            let err = sink
                .archive_mastered_sfx_stream(
                    &mut cursor,
                    244,
                    200,
                    MasteredSfxRoute::DirectAacInput,
                )
                .err()
                .ok_or("expected byte count mismatch error")?;
            assert!(
                err.to_string().contains("byte count mismatch"),
                "unexpected error: {err}"
            );
            assert!(!dir.join("audio/mastered_sfx_pcm.wav").exists());
            assert!(!dir.join("audio/mastered_sfx_pcm.wav.part").exists());
            assert_eq!(sink.bytes_written(), before);
            drop(sink);
            fs::remove_dir_all(dir)?;
        }
        Ok(())
    }

    #[test]
    fn unavailable_runtime_git_records_warning_and_allows_complete_capture()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = path("no-git");
        let config = sim_core::build_duel_match(48_209, "demon_katana", "aegis_shield")?;
        let mut options = sim_render::ExportOptions::new(
            sim_render::AspectRatio::Vertical9x16,
            dir.with_extension("mp4"),
        );
        options.enable_audio = false;
        let ops = FileOps {
            git_dir: None,
            ..FileOps::default()
        };
        let mut sink =
            CaptureSink::create_production_with_ops(&dir, &config, 48_209, &options, ops)?;
        let mut world = sim_core::SimulationWorld::try_new(&config)?;
        sink.initial_pre_step(&world.snapshot());
        let snap = world.step_tick();
        sink.simulation(0, &snap);
        let timeline = sim_render::build_expanded_timeline(&[snap], 0, None);
        sink.timeline(&timeline);
        sink.frame(0, 2, 2, &[0; 16]);
        let summary = dummy_summary(dir.with_extension("mp4"), 1, false);
        sink.finish(Ok(&summary));

        let manifest: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        assert_eq!(
            manifest.get("status").and_then(Value::as_str),
            Some("COMPLETE")
        );
        assert_eq!(manifest.get("source_commit"), Some(&Value::Null));
        assert_eq!(manifest.get("source_dirty"), Some(&Value::Null));
        assert!(
            manifest
                .get("warnings")
                .and_then(Value::as_array)
                .is_some_and(|w| w
                    .iter()
                    .any(|item| item.as_str().is_some_and(|s| s.contains("git provenance"))))
        );
        assert_eq!(
            manifest
                .get("errors_and_truncation")
                .and_then(Value::as_array)
                .map(Vec::len),
            Some(0)
        );
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn duplicate_weapon_raiders_attribute_independent_activation_ordinals()
    -> Result<(), Box<dyn std::error::Error>> {
        use sim_core::{
            ArenaPreset, BossRaidConfig, FighterOverride, PhysicsProfile, RaidCarryOverMode,
            RaidWaveConfig, SeedHuntParams, UltimateMode, build_raid_wave_match,
        };

        let dir = path("dup-raiders");
        let raid_cfg = BossRaidConfig {
            title: String::from("Duplicate Katana Capture Test"),
            raid_seed: 2026,
            boss_weapon_id: String::from("executioner_axe"),
            boss_base_overrides: FighterOverride {
                size_scale: Some(1.45),
                role_hp_mult: Some(3.25),
                initial_ult_gauge: Some(100.0),
                ..FighterOverride::default()
            },
            raider_base_overrides: FighterOverride {
                initial_ult_gauge: Some(100.0),
                ..FighterOverride::default()
            },
            carry_over: RaidCarryOverMode::ResetPerWave,
            ultimates: true,
            ultimate_mode: UltimateMode::Signature,
            physics: PhysicsProfile::Bouncy,
            arena: ArenaPreset::ChamferedSquare,
            waves: vec![RaidWaveConfig {
                label: String::from("W1"),
                raider_weapon_ids: vec![String::from("demon_katana"), String::from("demon_katana")],
                arena_scale: Some(1.0),
                ..RaidWaveConfig::default()
            }],
            seed_hunt: SeedHuntParams::default(),
            seed_overrides: BTreeMap::new(),
        };
        let config = build_raid_wave_match(&raid_cfg, 0, 72_480, None, None)?;
        let mut options = sim_render::ExportOptions::new(
            sim_render::AspectRatio::Vertical9x16,
            dir.with_extension("mp4"),
        );
        options.enable_audio = false;
        let mut sink = CaptureSink::create_production(&dir, &config, 72_480, &options)?;
        let mut world = sim_core::SimulationWorld::try_new(&config)?;
        let mut snapshots = Vec::new();
        for idx in 0_u64..12 {
            let snap = world.step_tick();
            sink.simulation(idx, &snap);
            snapshots.push(snap);
        }
        let timeline = sim_render::build_expanded_timeline(&snapshots, 0, None);
        sink.timeline(&timeline);
        for f in 0..timeline.output_frames {
            sink.frame(f, 2, 2, &[0; 16]);
        }
        let summary = dummy_summary(dir.with_extension("mp4"), timeline.output_frames, false);
        sink.finish(Ok(&summary));

        let events = read_jsonl(&dir.join("events.jsonl"))?;
        let sim_rows = read_jsonl(&dir.join("simulation.jsonl"))?;
        for runner in ["raider_1_demon_katana", "raider_2_demon_katana"] {
            assert!(
                events.iter().any(|row| {
                    row.get("activation_ordinal").and_then(Value::as_u64) == Some(1)
                        && row.pointer("/event/kind").and_then(Value::as_str)
                            == Some("ultimate_activated")
                        && row.pointer("/event/runner_id").and_then(Value::as_str) == Some(runner)
                }),
                "expected activation_ordinal=1 event for {runner}"
            );
            assert!(
                sim_rows.iter().any(|row| {
                    row.get("signature_effects")
                        .and_then(Value::as_array)
                        .is_some_and(|effects| {
                            effects.iter().any(|e| {
                                e.get("activation_ordinal").and_then(Value::as_u64) == Some(1)
                                    && e.pointer("/effect/runner_id").and_then(Value::as_str)
                                        == Some(runner)
                            })
                        })
                }),
                "expected signature_effects attribution for {runner}"
            );
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn empowered_axe_records_enraged_event_and_empowered_signature_effect()
    -> Result<(), Box<dyn std::error::Error>> {
        use sim_core::{ArenaPreset, FighterOverride, UltimateMode, build_duel_match_with_arena};

        let dir = path("empowered-axe");
        let mut config = build_duel_match_with_arena(
            48_209,
            "executioner_axe",
            "aegis_shield",
            ArenaPreset::ChamferedSquare,
        )?;
        config.rules.ultimates_enabled = true;
        config.rules.ultimate_mode = UltimateMode::Signature;
        if let Some(axe) = config.contestants.first_mut() {
            axe.overrides = Some(FighterOverride {
                initial_ult_gauge: Some(100.0),
                enrage_hp_threshold: Some(0.99),
                initial_hp: Some(150.0),
                ..FighterOverride::default()
            });
        }
        let mut options = sim_render::ExportOptions::new(
            sim_render::AspectRatio::Vertical9x16,
            dir.with_extension("mp4"),
        );
        options.enable_audio = false;
        let mut sink = CaptureSink::create_production(&dir, &config, 48_209, &options)?;
        let mut world = sim_core::SimulationWorld::try_new(&config)?;
        let mut snapshots = Vec::new();
        for idx in 0_u64..45 {
            let snap = world.step_tick();
            sink.simulation(idx, &snap);
            snapshots.push(snap);
        }
        let timeline = sim_render::build_expanded_timeline(&snapshots, 0, None);
        sink.timeline(&timeline);
        for f in 0..timeline.output_frames {
            sink.frame(f, 2, 2, &[0; 16]);
        }
        sink.finish(Ok(&dummy_summary(
            dir.with_extension("mp4"),
            timeline.output_frames,
            false,
        )));

        let events = read_jsonl(&dir.join("events.jsonl"))?;
        let sim_rows = read_jsonl(&dir.join("simulation.jsonl"))?;
        assert!(
            events.iter().any(|row| {
                row.pointer("/event/kind").and_then(Value::as_str) == Some("enraged")
                    && row.pointer("/event/runner_id").and_then(Value::as_str)
                        == Some("executioner_axe")
            }),
            "expected SimEvent::Enraged for executioner_axe"
        );
        assert!(
            sim_rows.iter().any(|row| {
                row.get("signature_effects")
                    .and_then(Value::as_array)
                    .is_some_and(|effects| {
                        effects.iter().any(|e| {
                            e.pointer("/effect/runner_id").and_then(Value::as_str)
                                == Some("executioner_axe")
                                && e.pointer("/effect/empowered").and_then(Value::as_bool)
                                    == Some(true)
                                && e.get("activation_ordinal").and_then(Value::as_u64) == Some(1)
                        })
                    })
            }),
            "expected empowered=true signature effect for executioner_axe"
        );
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn projectiles_persisting_after_cast_end_are_recorded_with_ids_and_owners()
    -> Result<(), Box<dyn std::error::Error>> {
        use sim_core::{ArenaPreset, FighterOverride, UltimateMode, build_duel_match_with_arena};

        let dir = path("post-cast-proj");
        let mut config = build_duel_match_with_arena(
            48_209,
            "arcane_wand",
            "aegis_shield",
            ArenaPreset::ChamferedSquare,
        )?;
        config.rules.ultimates_enabled = true;
        config.rules.ultimate_mode = UltimateMode::Signature;
        if let Some(wand) = config.contestants.first_mut() {
            wand.overrides = Some(FighterOverride {
                initial_ult_gauge: Some(100.0),
                ..FighterOverride::default()
            });
        }
        let mut options = sim_render::ExportOptions::new(
            sim_render::AspectRatio::Vertical9x16,
            dir.with_extension("mp4"),
        );
        options.enable_audio = false;
        let mut sink = CaptureSink::create_production(&dir, &config, 48_209, &options)?;
        let mut world = sim_core::SimulationWorld::try_new(&config)?;
        let mut snapshots = Vec::new();
        for idx in 0_u64..120 {
            let snap = world.step_tick();
            sink.simulation(idx, &snap);
            snapshots.push(snap);
        }
        let timeline = sim_render::build_expanded_timeline(&snapshots, 0, None);
        sink.timeline(&timeline);
        for f in 0..timeline.output_frames {
            sink.frame(f, 2, 2, &[0; 16]);
        }
        sink.finish(Ok(&dummy_summary(
            dir.with_extension("mp4"),
            timeline.output_frames,
            false,
        )));

        let events = read_jsonl(&dir.join("events.jsonl"))?;
        let sim_rows = read_jsonl(&dir.join("simulation.jsonl"))?;
        let ended_idx = events
            .iter()
            .find_map(|row| {
                (row.pointer("/event/kind").and_then(Value::as_str) == Some("ultimate_ended")
                    && row.pointer("/event/runner_id").and_then(Value::as_str)
                        == Some("arcane_wand"))
                .then(|| row.get("source_index").and_then(Value::as_u64))
                .flatten()
            })
            .ok_or("expected UltimateEnded for arcane_wand")?;
        assert!(
            sim_rows.iter().any(|row| {
                row.get("source_index")
                    .and_then(Value::as_u64)
                    .is_some_and(|idx| idx > ended_idx)
                    && row
                        .get("projectiles")
                        .and_then(Value::as_array)
                        .is_some_and(|projs| {
                            projs.iter().any(|p| {
                                p.get("owner_id").and_then(Value::as_str) == Some("arcane_wand")
                                    && p.get("id").and_then(Value::as_u64).is_some()
                            })
                        })
            }),
            "expected arcane_wand projectiles with id & owner_id persisting after cast end tick {ended_idx}"
        );
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn no_audio_pre_contact_trim_and_silent_events_complete_cleanly()
    -> Result<(), Box<dyn std::error::Error>> {
        use sim_core::{FighterOverride, UltimateMode};

        let dir = path("no-audio-trim");
        let mut config = sim_core::build_duel_match(48_209, "demon_katana", "aegis_shield")?;
        config.rules.ultimates_enabled = true;
        config.rules.ultimate_mode = UltimateMode::Signature;
        if let Some(first) = config.contestants.first_mut() {
            first.overrides = Some(FighterOverride {
                initial_ult_gauge: Some(100.0),
                ..FighterOverride::default()
            });
        }
        let mut options = sim_render::ExportOptions::new(
            sim_render::AspectRatio::Vertical9x16,
            dir.with_extension("mp4"),
        );
        options.enable_audio = false;
        options.pre_contact_lead_secs = Some(0.05);
        let mut sink = CaptureSink::create_production(&dir, &config, 48_209, &options)?;
        let mut world = sim_core::SimulationWorld::try_new(&config)?;
        sink.initial_pre_step(&world.snapshot());
        let mut snapshots = Vec::new();
        for idx in 0_u64..80 {
            let snap = world.step_tick();
            sink.simulation(idx, &snap);
            snapshots.push(snap);
        }
        let timeline = sim_render::build_expanded_timeline(&snapshots, 10, None);
        sink.timeline(&timeline);
        for f in 0..timeline.output_frames {
            sink.frame(f, 2, 2, &[0; 16]);
        }
        sink.finish(Ok(&dummy_summary(
            dir.with_extension("mp4"),
            timeline.output_frames,
            false,
        )));

        let manifest: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        assert_eq!(
            manifest.get("status").and_then(Value::as_str),
            Some("COMPLETE")
        );
        assert_eq!(manifest.get("audio"), Some(&Value::Null));
        assert_eq!(
            manifest
                .pointer("/export_settings/procedural_sfx_enabled")
                .and_then(Value::as_bool),
            Some(false)
        );
        assert_eq!(
            manifest
                .pointer("/result/final_export_audio_enabled")
                .and_then(Value::as_bool),
            Some(false)
        );
        assert_eq!(
            manifest
                .get("trim_start_source_index")
                .and_then(Value::as_u64),
            Some(10)
        );
        assert!(!dir.join("audio/mastered_sfx_pcm.wav").exists());
        let pres = read_jsonl(&dir.join("presentation.jsonl"))?;
        assert!(pres.iter().any(|r| r.get("kind").and_then(Value::as_str)
            == Some("trimmed_event")
            && r.get("source_index").and_then(Value::as_u64) == Some(0)));
        assert!(pres.iter().any(|r| {
            r.get("kind").and_then(Value::as_str) == Some("event_without_sfx")
                && r.get("voice_status").and_then(Value::as_str) == Some("procedural_sfx_disabled")
                && r.get("audio_sample_frame_offset") == Some(&Value::Null)
        }));
        assert!(
            !pres
                .iter()
                .any(|r| r.get("kind").and_then(Value::as_str) == Some("audio_event"))
        );
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    fn mini_ko_raid_fixture() -> Result<MatchConfig, Box<dyn std::error::Error>> {
        use sim_core::{
            ArenaPreset, BossRaidConfig, FighterOverride, PhysicsProfile, RaidCarryOverMode,
            RaidWaveConfig, SeedHuntParams, UltimateMode, build_raid_wave_match,
        };

        let raid_cfg = BossRaidConfig {
            title: String::from("CaptureSink KO Slowmo"),
            raid_seed: 2026,
            boss_weapon_id: String::from("executioner_axe"),
            boss_base_overrides: FighterOverride {
                size_scale: Some(1.45),
                role_hp_mult: Some(3.25),
                initial_ult_gauge: Some(100.0),
                ..FighterOverride::default()
            },
            raider_base_overrides: FighterOverride::default(),
            carry_over: RaidCarryOverMode::ResetPerWave,
            ultimates: true,
            ultimate_mode: UltimateMode::Signature,
            physics: PhysicsProfile::Bouncy,
            arena: ArenaPreset::ChamferedSquare,
            waves: vec![RaidWaveConfig {
                label: String::from("W1"),
                raider_weapon_ids: vec![String::from("demon_katana"), String::from("aegis_shield")],
                arena_scale: Some(1.0),
                ..RaidWaveConfig::default()
            }],
            seed_hunt: SeedHuntParams::default(),
            seed_overrides: BTreeMap::new(),
        };
        let mut config = build_raid_wave_match(&raid_cfg, 0, 76_003, None, None)?;
        if let Some(r1) = config.contestants.get_mut(1) {
            r1.overrides = Some(FighterOverride {
                initial_hp: Some(1.0),
                ..r1.overrides.clone().unwrap_or_default()
            });
        }
        if let Some(r2) = config.contestants.get_mut(2) {
            r2.overrides = Some(FighterOverride {
                initial_hp: Some(35.0),
                ..r2.overrides.clone().unwrap_or_default()
            });
        }
        Ok(config)
    }

    #[test]
    fn capture_sink_maps_mini_ko_final_ko_and_slowmo_in_presentation_jsonl()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = path("ko-slowmo");
        let config = mini_ko_raid_fixture()?;
        let mut options = sim_render::ExportOptions::new(
            sim_render::AspectRatio::Vertical9x16,
            dir.with_extension("mp4"),
        );
        options.enable_audio = false;
        let mut sink = CaptureSink::create_production(&dir, &config, 76_003, &options)?;
        let mut world = sim_core::SimulationWorld::try_new(&config)?;
        let mut snapshots = Vec::new();
        let mut ko_tick = None;
        for idx in 0_u64..1200 {
            let snap = world.step_tick();
            let finished = snap.stats.is_finished;
            sink.simulation(idx, &snap);
            snapshots.push(snap);
            if finished {
                ko_tick = Some(idx);
                break;
            }
        }
        let timeline = sim_render::build_expanded_timeline(&snapshots, 0, ko_tick);
        sink.timeline(&timeline);
        for f in 0..timeline.output_frames {
            sink.frame(f, 2, 2, &[0; 16]);
        }
        sink.finish(Ok(&dummy_summary(
            dir.with_extension("mp4"),
            timeline.output_frames,
            false,
        )));

        let pres = read_jsonl(&dir.join("presentation.jsonl"))?;
        assert!(pres.iter().any(|r| {
            r.get("kind").and_then(Value::as_str) == Some("pre_shatter_hold")
                && r.get("mini_ko_split").and_then(Value::as_bool) == Some(true)
        }));
        assert!(pres.iter().any(|r| {
            r.get("kind").and_then(Value::as_str) == Some("shatter")
                && r.get("mini_ko_split").and_then(Value::as_bool) == Some(true)
        }));
        assert!(pres.iter().any(|r| {
            r.get("kind").and_then(Value::as_str) == Some("pre_shatter_hold")
                && r.get("ko_split").and_then(Value::as_bool) == Some(true)
        }));
        assert!(pres.iter().any(|r| {
            r.get("kind").and_then(Value::as_str) == Some("shatter")
                && r.get("ko_split").and_then(Value::as_bool) == Some(true)
        }));
        assert!(pres.iter().any(|r| {
            r.get("kind").and_then(Value::as_str) == Some("interpolated")
                && r.get("subframe").and_then(Value::as_u64) == Some(1)
                && r.get("interpolation_alpha")
                    .and_then(Value::as_f64)
                    .is_some_and(|a| (a - (1.0 / 3.0)).abs() < 1e-6)
        }));
        // Every timeline row with a non-null audio_sample_frame_offset equals output_frame * 800.
        for row in &pres {
            if let (Some(frame), Some(offset)) = (
                row.get("output_frame").and_then(Value::as_u64),
                row.get("audio_sample_frame_offset").and_then(Value::as_u64),
            ) {
                assert_eq!(offset, frame * 800);
            }
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn automix_route_records_automix_capture_point_and_effective_settings()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = path("automix-prov");
        let wav_path = dir.with_extension("wav");
        let _ = write_test_wav(&wav_path, 800)?;
        let config = sim_core::build_duel_match(48_209, "demon_katana", "aegis_shield")?;
        let mut options = sim_render::ExportOptions::new(
            sim_render::AspectRatio::Vertical9x16,
            dir.with_extension("mp4"),
        );
        options.bgm_path = Some(PathBuf::from("assets/bgm.wav"));
        options.voice_bank_dir = Some(PathBuf::from("assets/voice_bank_kuro"));
        let mut sink = CaptureSink::create_production(&dir, &config, 48_209, &options)?;
        let mut world = sim_core::SimulationWorld::try_new(&config)?;
        sink.initial_pre_step(&world.snapshot());
        let snap = world.step_tick();
        sink.simulation(0, &snap);
        let timeline = sim_render::build_expanded_timeline(&[snap], 0, None);
        sink.timeline(&timeline);
        sink.mastered_sfx(&wav_path, MasteredSfxRoute::AutomixInput);
        sink.frame(0, 2, 2, &[0; 16]);
        sink.finish(Ok(&dummy_summary(dir.with_extension("mp4"), 1, true)));

        let manifest: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        assert_eq!(
            manifest.get("status").and_then(Value::as_str),
            Some("COMPLETE")
        );
        assert_eq!(
            manifest
                .pointer("/audio/capture_point")
                .and_then(Value::as_str),
            Some("mastered procedural SFX WAV, FFmpeg automix input")
        );
        assert_eq!(
            manifest
                .pointer("/effective_export_settings/post_ko_ticks")
                .and_then(Value::as_u64),
            Some(DEFAULT_ANNOUNCER_POST_KO_TICKS)
        );
        assert_eq!(
            manifest
                .pointer("/effective_export_settings/audio_routing")
                .and_then(Value::as_str),
            Some("ffmpeg_automix")
        );
        fs::remove_file(wav_path)?;
        fs::remove_dir_all(dir)?;

        // Combining --no-audio with --bgm keeps procedural_sfx_enabled=false while
        // effective_export_settings.final_export_audio_expected=true.
        let dir2 = path("no-sfx-with-bgm");
        let mut opts2 = sim_render::ExportOptions::new(
            sim_render::AspectRatio::Vertical9x16,
            dir2.with_extension("mp4"),
        );
        opts2.enable_audio = false;
        opts2.bgm_path = Some(PathBuf::from("assets/bgm.wav"));
        let mut sink2 = CaptureSink::create_production(&dir2, &config, 48_209, &opts2)?;
        let mut world2 = sim_core::SimulationWorld::try_new(&config)?;
        sink2.initial_pre_step(&world2.snapshot());
        let snap2 = world2.step_tick();
        sink2.simulation(0, &snap2);
        let tl2 = sim_render::build_expanded_timeline(&[snap2], 0, None);
        sink2.timeline(&tl2);
        sink2.frame(0, 2, 2, &[0; 16]);
        sink2.finish(Ok(&dummy_summary(dir2.with_extension("mp4"), 1, true)));
        let manifest2: Value = serde_json::from_slice(&fs::read(dir2.join("manifest.json"))?)?;
        assert_eq!(
            manifest2.get("status").and_then(Value::as_str),
            Some("COMPLETE")
        );
        assert_eq!(
            manifest2
                .pointer("/export_settings/procedural_sfx_enabled")
                .and_then(Value::as_bool),
            Some(false)
        );
        assert_eq!(
            manifest2
                .pointer("/effective_export_settings/final_export_audio_expected")
                .and_then(Value::as_bool),
            Some(true)
        );
        assert_eq!(
            manifest2
                .pointer("/result/final_export_audio_enabled")
                .and_then(Value::as_bool),
            Some(true)
        );
        fs::remove_dir_all(dir2)?;
        Ok(())
    }

    #[test]
    fn silent_events_closes_events_stream_and_rejects_incomplete_events_stream()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = path("silent-stream-guard");
        let config = sim_core::build_duel_match(48_209, "demon_katana", "aegis_shield")?;
        let mut options = sim_render::ExportOptions::new(
            sim_render::AspectRatio::Vertical9x16,
            dir.with_extension("mp4"),
        );
        options.enable_audio = false;
        let mut sink = CaptureSink::create_production(&dir, &config, 48_209, &options)?;
        let mut world = sim_core::SimulationWorld::try_new(&config)?;
        let snap = world.step_tick();
        sink.simulation(0, &snap);
        if let Some(prod) = sink.production.as_mut() {
            prod.stream_intact[1] = false;
        }
        let timeline = sim_render::build_expanded_timeline(&[snap], 0, None);
        sink.timeline(&timeline);
        let prod = sink.production.as_ref().ok_or("missing production")?;
        assert!(
            prod.streams[1].is_none(),
            "events stream handle must be closed during silent_events"
        );
        assert!(
            prod.errors
                .iter()
                .any(|e| e.contains("map events without SFX")),
            "incomplete events stream must record error rather than parse corrupt staging data"
        );
        drop(sink);
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn export_failure_writes_failed_manifest_status() -> Result<(), Box<dyn std::error::Error>> {
        let dir = path("export-failed");
        let config = sim_core::build_duel_match(48_209, "demon_katana", "aegis_shield")?;
        let options = sim_render::ExportOptions::new(
            sim_render::AspectRatio::Vertical9x16,
            dir.with_extension("mp4"),
        );
        let mut sink = CaptureSink::create_production(&dir, &config, 48_209, &options)?;
        let err = RenderError::InvalidConfig {
            field: "test",
            reason: String::from("injected export error"),
        };
        sink.finish(Err(&err));

        let manifest: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        assert_eq!(
            manifest.get("status").and_then(Value::as_str),
            Some("FAILED")
        );
        assert!(manifest.get("result").is_none());
        assert!(
            manifest
                .get("errors_and_truncation")
                .and_then(Value::as_array)
                .is_some_and(|arr| arr
                    .iter()
                    .any(|v| v.as_str().is_some_and(|s| s.contains("production export:"))))
        );
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn canonicalize_json_sorts_nested_object_keys_deterministically()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut inner = serde_json::Map::new();
        inner.insert(String::from("z"), json!(1));
        inner.insert(String::from("a"), json!(2));
        let mut outer = serde_json::Map::new();
        outer.insert(String::from("beta"), Value::Object(inner));
        outer.insert(String::from("alpha"), json!([{"d": 4, "c": 3}]));

        let canonical = canonicalize_json_value(Value::Object(outer));
        let bytes = serde_json::to_vec(&canonical)?;
        assert_eq!(
            String::from_utf8(bytes)?,
            r#"{"alpha":[{"c":3,"d":4}],"beta":{"a":2,"z":1}}"#
        );
        Ok(())
    }

    #[test]
    fn truncation_sync_failure_prevents_stream_publication()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = path("truncation-sync-fail");
        let config = sim_core::build_duel_match(48_209, "demon_katana", "aegis_shield")?;
        let mut options = sim_render::ExportOptions::new(
            sim_render::AspectRatio::Vertical9x16,
            dir.with_extension("mp4"),
        );
        options.enable_audio = false;
        let ops = FileOps {
            sync_file: |file, name| {
                if name == "simulation.jsonl" {
                    Err(io::Error::other("injected truncation sync error"))
                } else {
                    file.flush().and_then(|()| file.sync_all())
                }
            },
            ..FileOps::default()
        };
        let mut sink =
            CaptureSink::create_production_with_ops(&dir, &config, 48_209, &options, ops)?;
        sink.record(0, &json!({"tick": 1}));
        // Force quota truncation on the next record of stream 0.
        sink.limit = sink.written + MANIFEST_RESERVE + 4;
        sink.record(0, &json!({"tick": 2, "pad": "exceeds_quota"}));
        let summary = dummy_summary(dir.with_extension("mp4"), 1, false);
        sink.finish(Ok(&summary));

        assert!(!dir.join("simulation.jsonl").exists());
        assert!(dir.join("simulation.jsonl.part").exists());
        let manifest: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        assert_eq!(
            manifest.get("status").and_then(Value::as_str),
            Some("PARTIAL")
        );
        assert!(
            manifest
                .get("retained_staging_files")
                .and_then(Value::as_array)
                .is_some_and(|arr| arr
                    .iter()
                    .any(|v| v.as_str() == Some("simulation.jsonl.part")))
        );
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn render_accepts_optional_capture_directory() {
        use clap::Parser;
        let parsed = crate::Cli::try_parse_from([
            "sim-cli",
            "render",
            "--left",
            "demon_katana",
            "--right",
            "dragon_slayer",
            "--seed",
            "48209",
            "--out",
            "match.mp4",
            "--capture-dir",
            "capture",
        ])
        .unwrap();
        assert!(
            matches!(parsed.command, Some(crate::Commands::Render { capture_dir: Some(dir), .. }) if dir == std::path::Path::new("capture"))
        );
    }
}
