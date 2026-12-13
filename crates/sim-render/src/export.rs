//! Direct raw `RGBA8` -> `ffmpeg` stdin 60 FPS MP4 exporter with synchronized WAV SFX muxing.

use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use sim_core::{CompiledMatch, FIXED_DT, MatchConfig, SimulationWorld};

use crate::audio::AudioTrack;
use crate::error::RenderError;
use crate::fx::FxState;
use crate::gpu::OffscreenRenderer;
use crate::{AspectRatio, RenderConfig};

/// Default post-KO tail duration in 60 Hz ticks (1.5 seconds).
pub const DEFAULT_POST_KO_TICKS: u64 = 90;
/// Default background music (BGM) volume multiplier (`0.0..=1.0`).
pub const DEFAULT_BGM_VOLUME: f32 = 0.25;

static TEMP_WAV_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Configuration options for end-to-end deterministic MP4 export.
#[derive(Debug, Clone)]
pub struct ExportOptions {
    /// Target video aspect ratio (`16:9` or `9:16`).
    pub aspect: AspectRatio,
    /// Optional hard cap on simulation ticks before forcing stop (`None` = `max_duration_secs * 60`).
    pub max_ticks: Option<u64>,
    /// Extra ticks rendered after a KO so the victory moment is not cut abruptly.
    pub post_ko_ticks: u64,
    /// Whether to synthesize and mux the deterministic 48 kHz stereo SFX track.
    pub enable_audio: bool,
    /// Optional background music file path (`.mp3`, `.wav`, `.flac`, `.ogg`, etc.) mixed via FFmpeg.
    pub bgm_path: Option<PathBuf>,
    /// Background music linear volume multiplier in `0.0..=1.0` (default `0.25`).
    pub bgm_volume: f32,
    /// Destination `.mp4` file path.
    pub out_path: PathBuf,
}

impl ExportOptions {
    /// Creates default export options (`enable_audio = true`, `post_ko_ticks = 90`, `bgm_volume = 0.25`).
    #[must_use]
    pub fn new(aspect: AspectRatio, out_path: PathBuf) -> Self {
        Self {
            aspect,
            max_ticks: None,
            post_ko_ticks: DEFAULT_POST_KO_TICKS,
            enable_audio: true,
            bgm_path: None,
            bgm_volume: DEFAULT_BGM_VOLUME,
            out_path,
        }
    }
}

/// Summary metadata returned after a successful deterministic MP4 export.
#[derive(Debug, Clone)]
pub struct ExportSummary {
    /// Destination `.mp4` path written.
    pub out_path: PathBuf,
    /// Seed simulated and rendered.
    pub seed: u64,
    /// Exact video width in pixels.
    pub width: u32,
    /// Exact video height in pixels.
    pub height: u32,
    /// Exact number of 60 FPS video frames piped to `ffmpeg`.
    pub total_frames: u64,
    /// Exact video duration in seconds (`total_frames / 60.0`).
    pub duration_secs: f32,
    /// Whether synchronized AAC audio was muxed into the MP4.
    pub audio_enabled: bool,
    /// Winning contestant ID, if the match ended in a KO.
    pub winner_id: Option<String>,
}

/// RAII drop guard ensuring temporary WAV files are always removed, even on error.
struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    fn new_unique_wav(seed: u64) -> Self {
        let seq = TEMP_WAV_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let filename = format!("sim_render_sfx_{pid}_{seed}_{seq}.wav");
        Self {
            path: std::env::temp_dir().join(filename),
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Runs `sim-core` deterministically, renders cel-shaded `RGBA8` frames offscreen via `wgpu`,
/// synthesizes synchronized SFX (if enabled), and pipes raw frames directly into `ffmpeg`.
///
/// # Errors
/// Returns [`RenderError`] if validation, WGPU initialization, audio encoding, or `ffmpeg` fails.
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
pub fn export_match_to_mp4(
    config: &MatchConfig,
    seed: u64,
    options: &ExportOptions,
) -> Result<ExportSummary, RenderError> {
    validate_export_options(options)?;

    // Ensure output parent directory exists before doing GPU/FFmpeg work.
    if let Some(parent) = options.out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| RenderError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }

    let max_ticks = options
        .max_ticks
        .unwrap_or_else(|| default_max_ticks(config.max_duration_secs));
    if max_ticks == 0 {
        return Err(RenderError::InvalidConfig {
            field: "max_ticks",
            reason: String::from("max_ticks must be at least 1"),
        });
    }

    // Compile arena & Rhai scripts once for both headless audio pre-pass and video render pass.
    let compiled = CompiledMatch::try_new(config)?;

    // Pass 1 (ultra-fast headless): determine exact `total_frames` (including post-KO tail)
    // and collect synchronized audio events so WAV length == video length to the exact sample.
    let (total_frames, winner_id, audio_guard) =
        prepare_timeline_and_audio(config, &compiled, seed, max_ticks, options)?;

    // Pass 2 (offscreen WGPU -> ffmpeg stdin pipe): step the exact same `total_frames`.
    let render_config = RenderConfig::new(options.aspect);
    let (width, height) = render_config.dimensions();
    let mut renderer = OffscreenRenderer::try_new(render_config)?;

    let mut ffmpeg_cmd = build_ffmpeg_command(
        width,
        height,
        render_config.fps,
        total_frames,
        audio_guard.as_ref().map(TempFileGuard::path),
        options.bgm_path.as_deref(),
        options.bgm_volume,
        &options.out_path,
    );

    let mut child = ffmpeg_cmd.spawn().map_err(|err| {
        if err.kind() == ErrorKind::NotFound {
            RenderError::FfmpegNotFound
        } else {
            RenderError::FfmpegPipe(format!("failed to spawn ffmpeg: {err}"))
        }
    })?;

    // Drain stderr on a background thread so ffmpeg can never deadlock on a full pipe buffer.
    let stderr_handle = child.stderr.take().map(|mut stderr| {
        thread::spawn(move || {
            let mut buf = String::new();
            let _ = stderr.read_to_string(&mut buf);
            buf
        })
    });

    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| RenderError::FfmpegPipe(String::from("failed to open ffmpeg stdin")))?;

    let mut world = SimulationWorld::from_compiled(&compiled, seed)?;
    let mut fx = FxState::default();
    let mut pipe_error: Option<RenderError> = None;

    for _frame_idx in 0..total_frames {
        let snapshot = world.step_tick();
        fx.update_with_contestants(&snapshot, &config.contestants);
        match renderer.render_frame(&config.arena, &config.contestants, &snapshot, &fx) {
            Ok(rgba) => {
                if let Err(err) = stdin.write_all(rgba) {
                    pipe_error = Some(RenderError::FfmpegPipe(format!(
                        "failed writing RGBA frame to ffmpeg stdin: {err}"
                    )));
                    break;
                }
            }
            Err(err) => {
                pipe_error = Some(err);
                break;
            }
        }
    }

    // Always close stdin before waiting so ffmpeg flushes and terminates cleanly.
    drop(stdin);

    let status = child
        .wait()
        .map_err(|err| RenderError::FfmpegPipe(format!("failed waiting on ffmpeg: {err}")))?;
    let stderr_output = stderr_handle
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();

    // Explicitly drop temp WAV guard after ffmpeg has finished reading it.
    drop(audio_guard);

    if let Some(err) = pipe_error {
        if !status.success() && !stderr_output.trim().is_empty() {
            return Err(RenderError::FfmpegFailed {
                exit_code: status.code(),
                stderr: stderr_output.trim().to_owned(),
            });
        }
        return Err(err);
    }

    if !status.success() {
        return Err(RenderError::FfmpegFailed {
            exit_code: status.code(),
            stderr: stderr_output.trim().to_owned(),
        });
    }

    Ok(ExportSummary {
        out_path: options.out_path.clone(),
        seed,
        width,
        height,
        total_frames,
        duration_secs: (total_frames as f32) * FIXED_DT,
        audio_enabled: options.enable_audio || options.bgm_path.is_some(),
        winner_id,
    })
}

fn prepare_timeline_and_audio(
    config: &MatchConfig,
    compiled: &CompiledMatch,
    seed: u64,
    max_ticks: u64,
    options: &ExportOptions,
) -> Result<(u64, Option<String>, Option<TempFileGuard>), RenderError> {
    let mut world = SimulationWorld::from_compiled(compiled, seed)?;
    let mut event_timeline: Vec<(u64, Vec<sim_core::SimEvent>)> = Vec::new();
    let mut total_frames: u64 = 0;
    let mut remaining_tail: Option<u64> = None;
    let mut winner_id: Option<String> = None;

    for frame_idx in 0..max_ticks {
        let snapshot = world.step_tick();
        total_frames = frame_idx + 1;

        if options.enable_audio && !snapshot.events.is_empty() {
            event_timeline.push((frame_idx, snapshot.events));
        }

        if let Some(ref mut tail) = remaining_tail {
            if *tail == 0 {
                break;
            }
            *tail -= 1;
        } else if snapshot.stats.is_finished {
            winner_id = snapshot.stats.winner_id;
            if options.post_ko_ticks == 0 {
                break;
            }
            remaining_tail = Some(options.post_ko_ticks.saturating_sub(1));
        }
    }

    // If the match finished near `max_ticks` and we still have tail ticks requested,
    // extend `total_frames` cleanly up to `post_ko_ticks` beyond KO so the KO banner plays out.
    if let Some(tail_left) = remaining_tail
        && tail_left > 0
    {
        for extra in 0..tail_left {
            let frame_idx = total_frames;
            let snapshot = world.step_tick();
            total_frames += 1;
            if options.enable_audio && !snapshot.events.is_empty() {
                event_timeline.push((frame_idx, snapshot.events));
            }
            let _ = extra;
        }
    }

    let audio_guard = if options.enable_audio {
        let mut track = AudioTrack::for_match(total_frames, seed, &config.contestants);
        let half_w = config.arena.width_meters * 0.5;
        for (frame_idx, events) in &event_timeline {
            track.mix_frame_events(*frame_idx, events, half_w);
        }
        let guard = TempFileGuard::new_unique_wav(seed);
        track.write_wav(guard.path())?;
        Some(guard)
    } else {
        None
    };

    Ok((total_frames, winner_id, audio_guard))
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss
)]
fn build_ffmpeg_command(
    width: u32,
    height: u32,
    fps: u32,
    total_frames: u64,
    audio_wav: Option<&Path>,
    bgm_path: Option<&Path>,
    bgm_volume: f32,
    out_path: &Path,
) -> Command {
    let mut cmd = Command::new("ffmpeg");
    cmd.arg("-y")
        .arg("-hide_banner")
        .arg("-loglevel")
        .arg("error")
        .arg("-f")
        .arg("rawvideo")
        .arg("-pix_fmt")
        .arg("rgba")
        .arg("-s")
        .arg(format!("{width}x{height}"))
        .arg("-r")
        .arg(fps.to_string())
        .arg("-i")
        .arg("pipe:0");

    let duration_secs = (total_frames as f64) / f64::from(fps.max(1));
    let fade_dur = duration_secs.min(1.0);
    let fade_start = (duration_secs - fade_dur).max(0.0);

    match (audio_wav, bgm_path) {
        (Some(wav_path), Some(bgm)) => {
            // `-vn` strips embedded album cover art in MP3/FLAC BGM tracks so it can never
            // corrupt the video stream or stall FFmpeg.
            let filter = format!(
                "[2:a]aformat=sample_rates=48000:channel_layouts=stereo,atrim=0:{duration_secs:.6},asetpts=PTS-STARTPTS,volume={bgm_volume:.4},afade=t=out:st={fade_start:.6}:d={fade_dur:.6}[bgm];[1:a][bgm]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,alimiter=limit=0.95[aout]"
            );
            cmd.arg("-i")
                .arg(wav_path)
                .arg("-vn")
                .arg("-stream_loop")
                .arg("-1")
                .arg("-i")
                .arg(bgm)
                .arg("-filter_complex")
                .arg(filter)
                .arg("-map")
                .arg("0:v:0")
                .arg("-map")
                .arg("[aout]")
                .arg("-c:v")
                .arg("libx264")
                .arg("-preset")
                .arg("medium")
                .arg("-crf")
                .arg("18")
                .arg("-pix_fmt")
                .arg("yuv420p")
                .arg("-c:a")
                .arg("aac")
                .arg("-ar")
                .arg("48000")
                .arg("-ac")
                .arg("2")
                .arg("-b:a")
                .arg("192k")
                .arg("-movflags")
                .arg("+faststart")
                .arg("-shortest")
                .arg(out_path);
        }
        (None, Some(bgm)) => {
            let filter = format!(
                "[1:a]aformat=sample_rates=48000:channel_layouts=stereo,atrim=0:{duration_secs:.6},asetpts=PTS-STARTPTS,volume={bgm_volume:.4},afade=t=out:st={fade_start:.6}:d={fade_dur:.6}[aout]"
            );
            cmd.arg("-vn")
                .arg("-stream_loop")
                .arg("-1")
                .arg("-i")
                .arg(bgm)
                .arg("-filter_complex")
                .arg(filter)
                .arg("-map")
                .arg("0:v:0")
                .arg("-map")
                .arg("[aout]")
                .arg("-c:v")
                .arg("libx264")
                .arg("-preset")
                .arg("medium")
                .arg("-crf")
                .arg("18")
                .arg("-pix_fmt")
                .arg("yuv420p")
                .arg("-c:a")
                .arg("aac")
                .arg("-ar")
                .arg("48000")
                .arg("-ac")
                .arg("2")
                .arg("-b:a")
                .arg("192k")
                .arg("-movflags")
                .arg("+faststart")
                .arg("-shortest")
                .arg(out_path);
        }
        (Some(wav_path), None) => {
            cmd.arg("-i")
                .arg(wav_path)
                .arg("-c:v")
                .arg("libx264")
                .arg("-preset")
                .arg("medium")
                .arg("-crf")
                .arg("18")
                .arg("-pix_fmt")
                .arg("yuv420p")
                .arg("-c:a")
                .arg("aac")
                .arg("-b:a")
                .arg("192k")
                .arg("-movflags")
                .arg("+faststart")
                .arg("-shortest")
                .arg(out_path);
        }
        (None, None) => {
            cmd.arg("-c:v")
                .arg("libx264")
                .arg("-preset")
                .arg("medium")
                .arg("-crf")
                .arg("18")
                .arg("-pix_fmt")
                .arg("yuv420p")
                .arg("-movflags")
                .arg("+faststart")
                .arg(out_path);
        }
    }

    cmd.stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    cmd
}

fn validate_export_options(options: &ExportOptions) -> Result<(), RenderError> {
    if options.out_path.as_os_str().is_empty() {
        return Err(RenderError::InvalidConfig {
            field: "out_path",
            reason: String::from("output video path must not be empty"),
        });
    }
    if options.out_path.is_dir() {
        return Err(RenderError::InvalidConfig {
            field: "out_path",
            reason: format!(
                "output path `{}` is an existing directory, expected a file path",
                options.out_path.display()
            ),
        });
    }
    if !options.bgm_volume.is_finite() || !(0.0..=1.0).contains(&options.bgm_volume) {
        return Err(RenderError::InvalidConfig {
            field: "bgm_volume",
            reason: format!(
                "bgm_volume must be finite and within 0.0..=1.0, got {}",
                options.bgm_volume
            ),
        });
    }
    if let Some(bgm) = &options.bgm_path {
        if bgm.as_os_str().is_empty() {
            return Err(RenderError::InvalidConfig {
                field: "bgm_path",
                reason: String::from("bgm_path must not be empty"),
            });
        }
        if !bgm.exists() {
            return Err(RenderError::InvalidConfig {
                field: "bgm_path",
                reason: format!("BGM file `{}` does not exist", bgm.display()),
            });
        }
        if !bgm.is_file() {
            return Err(RenderError::InvalidConfig {
                field: "bgm_path",
                reason: format!("BGM path `{}` is not a regular file", bgm.display()),
            });
        }
    }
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
