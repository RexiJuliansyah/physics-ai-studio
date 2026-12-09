//! Structured error types for offscreen rendering, audio synthesis, and FFmpeg video export.

use std::path::PathBuf;

use thiserror::Error;

/// Structured error returned by `sim-render` operations (zero panics in production paths).
#[derive(Debug, Error)]
pub enum RenderError {
    /// Underlying simulation setup or validation error from `sim-core`.
    #[error("simulation error: {0}")]
    Simulation(#[from] sim_core::SimError),

    /// No compatible GPU or software fallback WGPU adapter could be acquired.
    #[error("failed to acquire a WGPU adapter (hardware and fallback both unavailable): {reason}")]
    AdapterUnavailable {
        /// Diagnostic description from WGPU adapter request.
        reason: String,
    },

    /// WGPU logical device creation failed.
    #[error("failed to request WGPU device: {0}")]
    DeviceRequest(String),

    /// WGPU staging buffer readback mapping failed.
    #[error("GPU frame readback failed: {0}")]
    Readback(String),

    /// Invalid render or export configuration parameters.
    #[error("invalid render configuration for `{field}`: {reason}")]
    InvalidConfig {
        /// Offending field or CLI option name.
        field: &'static str,
        /// Human-readable validation explanation.
        reason: String,
    },

    /// Filesystem I/O failure while creating output directories or writing temporary files.
    #[error("filesystem I/O error at `{path}`: {source}")]
    Io {
        /// File or directory path involved in the failure.
        path: PathBuf,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },

    /// WAV encoding failure during deterministic SFX mixing.
    #[error("failed to write deterministic SFX WAV track `{path}`: {reason}")]
    AudioEncode {
        /// Temporary WAV path.
        path: PathBuf,
        /// Underlying encoder message.
        reason: String,
    },

    /// `ffmpeg` executable was not found on `PATH`.
    #[error("`ffmpeg` executable not found on PATH; install FFmpeg and ensure it is accessible")]
    FfmpegNotFound,

    /// Failed to spawn or pipe frames into `ffmpeg`.
    #[error("failed to communicate with `ffmpeg`: {0}")]
    FfmpegPipe(String),

    /// `ffmpeg` exited with a non-zero status code.
    #[error("`ffmpeg` exited with status {exit_code:?}: {stderr}")]
    FfmpegFailed {
        /// Exit code returned by `ffmpeg` (if available).
        exit_code: Option<i32>,
        /// Captured `stderr` diagnostic output.
        stderr: String,
    },
}
