//! Observational diagnostic types and lossless PCM WAV helpers for Signature SFX Lab.
//!
//! Everything in this module is strictly observational and never alters production synthesis,
//! scheduling, cooldown, ducking, or mastering behavior.

use std::io::Cursor;
use std::path::Path;

use crate::audio::AUDIO_SAMPLE_RATE;
use crate::capture::AudioBatchKind;
use crate::error::RenderError;
use crate::hitstop::HitstopTier;
use crate::procedural_sfx::{MicroVariation, SfxKind, SfxParams};

/// One linearly additive internal synthesis component scaled by the composite voice's
/// `finalize` fade and peak-normalization factor.
#[derive(Debug, Clone, PartialEq)]
pub struct SynthesizedComponent {
    /// Stable component name within its [`SfxKind`] recipe (e.g. `"sub"`, `"riser"`).
    pub name: &'static str,
    /// Mono 48 kHz `f32` samples scaled by the parent composite voice's finalization gain.
    pub samples: Vec<f32>,
}

/// Complete post-`finalize` procedural voice plus its genuinely observed internal components.
#[derive(Debug, Clone, PartialEq)]
pub struct SynthesizedVoice {
    /// Bit-identical composite mono voice matching [`crate::procedural_sfx::synthesize`].
    pub composite: Vec<f32>,
    /// Deterministic micro-variation drawn for this voice.
    pub variation: MicroVariation,
    /// Per-recipe output gain trim (`SfxKind::output_gain`).
    pub output_gain_trim: f32,
    /// Additive internal components scaled by the composite voice's exact fade and peak scale.
    pub components: Vec<SynthesizedComponent>,
}

/// Detailed cooldown rejection recorded when an event is suppressed by [`crate::procedural_sfx::EventCooldown`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CooldownRejection {
    /// Recipe kind whose cooldown rejected the event.
    pub kind: SfxKind,
    /// Mixer cooldown key (runner ID, pair key, or `#hit`/`#enrage`/`#wall_slam` suffix).
    pub source_key: String,
    /// Required cooldown window in stereo sample frames.
    pub cooldown_samples: usize,
    /// Absolute sample position of the previous allowed trigger for `(kind, source_key)`.
    pub previous_sample: usize,
    /// Sample delta between the suppressed trigger and `previous_sample`.
    pub delta_samples: usize,
}

/// Mixer bus routing target for an emitted procedural voice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AudioBusKind {
    /// Regular SFX bus (subject to `-6 dB` ultimate ducking).
    Sfx,
    /// Ultimate bus (never ducked).
    Ultimate,
}

impl AudioBusKind {
    /// Returns the stable lowercase label used in serialized observation logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sfx => "sfx",
            Self::Ultimate => "ultimate",
        }
    }
}

/// Origin category of an emitted voice inside a mixer batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum VoiceOrigin {
    /// Emitted directly while routing a simulation event in `voices_for_event`.
    Event,
    /// Emitted by the mixer's KO/Mini-KO fallback `ImpactPunch` (`0x4B4F_504E`).
    FallbackKoPunch,
}

impl VoiceOrigin {
    /// Returns the stable lowercase label used in serialized observation logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Event => "event",
            Self::FallbackKoPunch => "fallback_ko_punch",
        }
    }
}

/// Exact outcome of routing one simulation event through the production mixer.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum EventAudioOutcome {
    /// One or more procedural voices were synthesized and scheduled.
    Emitted {
        /// Number of voices scheduled for this event.
        voice_count: usize,
    },
    /// Event kind intentionally has no synthesis recipe (`UltimateEnded`, `Healed`).
    NoRecipe,
    /// Event fell below a hard physical trigger threshold (`WallBounce` with `speed < 1.5`).
    BelowThreshold {
        /// Metric name compared against `threshold`.
        metric: &'static str,
        /// Sanitized event metric value.
        value: f32,
        /// Minimum threshold required to trigger audio.
        threshold: f32,
    },
    /// Event was suppressed by the active per-`(kind, source_key)` cooldown window.
    CooldownSuppressed(CooldownRejection),
}

impl EventAudioOutcome {
    /// Returns the stable lowercase status string for serialized logs.
    #[must_use]
    pub const fn status_str(&self) -> &'static str {
        match self {
            Self::Emitted { .. } => "emitted",
            Self::NoRecipe => "no_recipe",
            Self::BelowThreshold { .. } => "below_threshold",
            Self::CooldownSuppressed(_) => "cooldown_suppressed",
        }
    }
}

/// Detailed observation of one simulation event passing through a mixer batch.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct AudioEventDetail {
    /// Zero-based simulation step index (`source_index`).
    pub source_index: u64,
    /// Zero-based ordinal within the original snapshot event list.
    pub original_event_ordinal: usize,
    /// Zero-based ordinal of the mixer batch invocation.
    pub mixer_batch_ordinal: u64,
    /// Zero-based ordinal within this mixer batch.
    pub ordinal_in_batch: usize,
    /// Mixer split category (`All`, `Blow`, or `Elimination`).
    pub batch_kind: AudioBatchKind,
    /// Presentation output frame index where the batch was mixed.
    pub output_frame: u64,
    /// Exact stereo sample frame offset (`output_frame * 800`).
    pub sample_frame_offset: usize,
    /// Hitstop tier supplied to the mixer for this batch.
    pub hitstop_tier: HitstopTier,
    /// Derived event seed (`event_seed(match_seed, output_frame, ordinal_in_batch)`).
    pub event_seed: u64,
    /// Exact routing/suppression outcome.
    pub outcome: EventAudioOutcome,
}

/// Detailed observation of one actual synthesized procedural voice.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct EmittedVoiceDetail {
    /// Monotonic zero-based voice ordinal across the full production match replay.
    pub voice_ordinal: u64,
    /// Whether the voice came from an event or the KO/Mini-KO fallback punch.
    pub origin: VoiceOrigin,
    /// Zero-based simulation step index (`source_index`).
    pub source_index: u64,
    /// Original snapshot event ordinal (`None` for [`VoiceOrigin::FallbackKoPunch`]).
    pub original_event_ordinal: Option<usize>,
    /// Zero-based mixer batch ordinal.
    pub mixer_batch_ordinal: u64,
    /// Zero-based ordinal within the mixer batch (`None` for [`VoiceOrigin::FallbackKoPunch`]).
    pub ordinal_in_batch: Option<usize>,
    /// Mixer split category (`All`, `Blow`, or `Elimination`).
    pub batch_kind: AudioBatchKind,
    /// Presentation output frame index where the voice started.
    pub output_frame: u64,
    /// Absolute stereo sample frame start (`output_frame * 800`).
    pub start_sample: usize,
    /// Complete synthesized voice length in samples (`SfxKind::len_samples`).
    pub duration_samples: usize,
    /// Exclusive end sample (`start_sample + duration_samples`, unclamped by track end).
    pub end_sample: usize,
    /// Hitstop tier active for this mixer batch.
    pub hitstop_tier: HitstopTier,
    /// Synthesized recipe kind.
    pub kind: SfxKind,
    /// Mixer bus receiving this voice.
    pub bus: AudioBusKind,
    /// Event seed for the triggering event (or fallback seed for fallback punch).
    pub event_seed: u64,
    /// Actual seed passed into `synthesize` (including XOR layer mask or `0x4B4F_504E`).
    pub voice_seed: u64,
    /// Base synthesis parameters passed into `synthesize`.
    pub params: SfxParams,
    /// Actual micro-variation drawn during synthesis.
    pub variation: MicroVariation,
    /// Per-recipe output gain trim (`SfxKind::output_gain`).
    pub output_gain_trim: f32,
    /// Pre-pan linear voice gain configured by the mixer.
    pub gain: f32,
    /// Clamped stereo pan position in `[-1.0, 1.0]`.
    pub pan: f32,
    /// Equal-power `[left_gain, right_gain]` derived by `stereo_gains(gain, pan)`.
    pub stereo_gains: [f32; 2],
    /// Active parry combo stack count when this voice was a `Parry` trigger.
    pub parry_combo_stacks: Option<u32>,
}

/// Batch-level context passed to [`crate::AudioTrack::mix_frame_events_detailed`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioBatchContext {
    /// Zero-based simulation step index (`source_index`).
    pub source_index: u64,
    /// Zero-based ordinal of this mixer invocation across the match.
    pub mixer_batch_ordinal: u64,
    /// Mixer split category (`All`, `Blow`, or `Elimination`).
    pub batch_kind: AudioBatchKind,
    /// Presentation output frame index where this batch is mixed.
    pub output_frame: u64,
    /// Arena half-width in meters used for stereo panning.
    pub arena_half_width: f32,
    /// Hitstop tier passed to the production mixer for this batch.
    pub tier: HitstopTier,
}

/// Passive observer receiving exact mixer routing decisions and synthesized voices in place.
///
/// Implementations must never alter simulation or DSP behavior. Returning `true` from
/// [`Self::want_components`] requests in-pass component observation for that specific voice so
/// components are captured directly during the production synthesis pass with bounded memory.
pub trait AudioMixObserver {
    /// Receives the exact routing or suppression decision for one simulation event.
    fn on_event(&mut self, _detail: &AudioEventDetail) {}

    /// Returns `true` when internal additive components should be observed during the single
    /// production synthesis pass for this voice. Defaults to `false` for zero overhead.
    fn want_components(&self, _detail: &EmittedVoiceDetail) -> bool {
        false
    }

    /// Receives one emitted voice immediately after synthesis and before accumulation into buses.
    ///
    /// `mono` is the exact post-`finalize` mono voice; `components` is populated when
    /// [`Self::want_components`] returned `true`.
    fn on_voice(
        &mut self,
        _detail: &EmittedVoiceDetail,
        _mono: &[f32],
        _components: &[SynthesizedComponent],
    ) {
    }
}

/// Encodes `samples` (interleaved `f32` at 48 kHz) into a complete 32-bit IEEE Float WAV buffer.
///
/// Preserves values above `1.0` without clipping so pre-master buses and stems remain lossless.
///
/// # Errors
/// Returns [`RenderError::AudioEncode`] if WAV encoding fails or `channels == 0`.
pub fn encode_pcm_f32_wav_bytes(channels: u16, samples: &[f32]) -> Result<Vec<u8>, RenderError> {
    if channels == 0 {
        return Err(RenderError::InvalidConfig {
            field: "channels",
            reason: String::from("WAV channel count must be at least 1"),
        });
    }
    if !samples.len().is_multiple_of(usize::from(channels)) {
        return Err(RenderError::InvalidConfig {
            field: "samples",
            reason: format!(
                "interleaved sample count ({}) is not a multiple of channels ({channels})",
                samples.len()
            ),
        });
    }
    let encode_err = |err: hound::Error| RenderError::AudioEncode {
        path: std::path::PathBuf::from("<memory-f32-wav>"),
        reason: err.to_string(),
    };
    let spec = hound::WavSpec {
        channels,
        sample_rate: AUDIO_SAMPLE_RATE,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut cursor = Cursor::new(Vec::with_capacity(samples.len().saturating_mul(4) + 64));
    {
        let mut writer = hound::WavWriter::new(&mut cursor, spec).map_err(encode_err)?;
        for &sample in samples {
            let clean = if sample.is_finite() { sample } else { 0.0 };
            writer.write_sample(clean).map_err(encode_err)?;
        }
        writer.finalize().map_err(encode_err)?;
    }
    Ok(cursor.into_inner())
}

/// Writes `samples` (interleaved `f32` at 48 kHz) as a 32-bit IEEE Float WAV file.
///
/// # Errors
/// Returns [`RenderError::AudioEncode`] on encoding or I/O failure.
pub fn write_pcm_f32_wav(path: &Path, channels: u16, samples: &[f32]) -> Result<(), RenderError> {
    let bytes = encode_pcm_f32_wav_bytes(channels, samples)?;
    std::fs::write(path, bytes).map_err(|err| RenderError::AudioEncode {
        path: path.to_path_buf(),
        reason: err.to_string(),
    })
}

/// Encodes `samples` (interleaved `f32` in `[-1.0, 1.0]` at 48 kHz) into a 16-bit PCM WAV buffer
/// using the exact production quantization formula from `AudioTrack::write_wav`.
///
/// # Errors
/// Returns [`RenderError::AudioEncode`] if WAV encoding fails or `channels == 0`.
#[allow(clippy::cast_possible_truncation)]
pub fn encode_pcm_s16_wav_bytes(channels: u16, samples: &[f32]) -> Result<Vec<u8>, RenderError> {
    if channels == 0 {
        return Err(RenderError::InvalidConfig {
            field: "channels",
            reason: String::from("WAV channel count must be at least 1"),
        });
    }
    if !samples.len().is_multiple_of(usize::from(channels)) {
        return Err(RenderError::InvalidConfig {
            field: "samples",
            reason: format!(
                "interleaved sample count ({}) is not a multiple of channels ({channels})",
                samples.len()
            ),
        });
    }
    let encode_err = |err: hound::Error| RenderError::AudioEncode {
        path: std::path::PathBuf::from("<memory-s16-wav>"),
        reason: err.to_string(),
    };
    let spec = hound::WavSpec {
        channels,
        sample_rate: AUDIO_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cursor = Cursor::new(Vec::with_capacity(samples.len().saturating_mul(2) + 44));
    {
        let mut writer = hound::WavWriter::new(&mut cursor, spec).map_err(encode_err)?;
        for &sample in samples {
            let clean = if sample.is_finite() { sample } else { 0.0 };
            let pcm = (clean.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16;
            writer.write_sample(pcm).map_err(encode_err)?;
        }
        writer.finalize().map_err(encode_err)?;
    }
    Ok(cursor.into_inner())
}

/// Writes `samples` (interleaved `f32` in `[-1.0, 1.0]` at 48 kHz) as a 16-bit PCM WAV file.
///
/// # Errors
/// Returns [`RenderError::AudioEncode`] on encoding or I/O failure.
pub fn write_pcm_s16_wav(path: &Path, channels: u16, samples: &[f32]) -> Result<(), RenderError> {
    let bytes = encode_pcm_s16_wav_bytes(channels, samples)?;
    std::fs::write(path, bytes).map_err(|err| RenderError::AudioEncode {
        path: path.to_path_buf(),
        reason: err.to_string(),
    })
}

/// Parses a RIFF WAVE buffer and returns `(payload_offset, payload_len)` for its `data` chunk.
///
/// Handles arbitrary chunk order and optional metadata chunks (such as `fact` in IEEE Float WAVs)
/// instead of hardcoding a 44-byte header offset.
///
/// # Errors
/// Returns [`RenderError::AudioEncode`] if the buffer is not a valid RIFF WAVE with a bounded
/// `data` chunk.
pub fn wav_data_chunk_range(bytes: &[u8]) -> Result<(usize, usize), RenderError> {
    let bad = |reason: &str| RenderError::AudioEncode {
        path: std::path::PathBuf::from("<wav>"),
        reason: reason.to_owned(),
    };
    if bytes.len() < 12 || bytes.get(0..4) != Some(b"RIFF") || bytes.get(8..12) != Some(b"WAVE") {
        return Err(bad("missing RIFF/WAVE header"));
    }
    let mut offset = 12_usize;
    while offset.saturating_add(8) <= bytes.len() {
        let chunk_id = bytes
            .get(offset..offset + 4)
            .ok_or_else(|| bad("truncated RIFF chunk id"))?;
        let size_bytes: [u8; 4] = bytes
            .get(offset + 4..offset + 8)
            .and_then(|slice| slice.try_into().ok())
            .ok_or_else(|| bad("truncated RIFF chunk size"))?;
        let chunk_len = usize::try_from(u32::from_le_bytes(size_bytes))
            .map_err(|_| bad("RIFF chunk length overflow"))?;
        let payload_start = offset
            .checked_add(8)
            .ok_or_else(|| bad("RIFF payload offset overflow"))?;
        let payload_end = payload_start
            .checked_add(chunk_len)
            .ok_or_else(|| bad("RIFF payload end overflow"))?;
        if payload_end > bytes.len() {
            return Err(bad("RIFF chunk exceeds file length"));
        }
        if chunk_id == b"data" {
            return Ok((payload_start, chunk_len));
        }
        // RIFF chunks are word-aligned (padded with 1 byte when length is odd).
        offset = payload_end
            .checked_add(chunk_len & 1)
            .ok_or_else(|| bad("RIFF next offset overflow"))?;
    }
    Err(bad("RIFF WAVE missing data chunk"))
}
