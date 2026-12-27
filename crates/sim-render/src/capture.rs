//! Optional observation hooks for the existing match export pipeline.

use std::path::Path;

use sim_core::RenderSnapshot;

use crate::hitstop::ExpandedTimeline;

/// Category of the production mixer batch in which an event was mixed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AudioBatchKind {
    /// Unsplit tick batch containing all events for the source tick.
    All,
    /// Pre-shatter blow partition of a KO or Mini-KO split tick.
    Blow,
    /// Shatter elimination partition of a KO or Mini-KO split tick.
    Elimination,
}

impl AudioBatchKind {
    /// Returns the stable lowercase label used in serialized observation timelines.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Blow => "blow",
            Self::Elimination => "elimination",
        }
    }
}

/// Destination of the mastered procedural SFX WAV in the FFmpeg export graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MasteredSfxRoute {
    /// Direct audio input to the AAC encoder (no voice bank or BGM automix).
    DirectAacInput,
    /// Procedural SFX branch feeding the FFmpeg automix filter graph.
    AutomixInput,
}

/// Scheduling and mixer result for one event in the original simulation order.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct AudioEventObservation {
    /// Zero-based simulation step index.
    pub source_index: u64,
    /// Zero-based ordinal in the original snapshot event list.
    pub original_ordinal: usize,
    /// Zero-based ordinal of the actual mixer invocation.
    pub mixer_batch_ordinal: u64,
    /// Zero-based ordinal within that mixer invocation.
    pub ordinal_in_batch: usize,
    /// Mixer split category (`All`, `Blow`, or `Elimination`) for this invocation.
    pub batch_kind: AudioBatchKind,
    /// Frame selected by the production scheduler.
    pub output_frame: u64,
    /// Number of voices produced by the event after mixer suppression rules.
    pub emitted_voices: usize,
}

/// Receives borrowed production data without controlling simulation or export.
/// Implementations must isolate their own failures from the production pipeline.
pub trait CaptureObserver {
    /// Identifies the adapter selected for this export.
    fn adapter(&mut self, _name: &str, _backend: &str) {}
    /// Observes the initialized tick-0 snapshot before the first preparation step.
    /// This snapshot has no source index, presentation frame, or audio anchor.
    fn initial_pre_step(&mut self, _snapshot: &RenderSnapshot) {}
    /// Observes one actual simulation step from the preparation pass.
    fn simulation(&mut self, _source_index: u64, _snapshot: &RenderSnapshot) {}
    /// Observes the production presentation schedule after trimming and expansion.
    fn timeline(&mut self, _timeline: &ExpandedTimeline) {}
    /// Observes an event at the actual mixer call after voice selection.
    fn audio_event(&mut self, _event: &AudioEventObservation) {}
    /// Reports an original event removed from presentation by pre-contact trimming
    /// during procedural SFX scheduling (invoked when `ExportOptions::enable_audio` is `true`).
    fn trimmed_event(&mut self, _source_index: u64, _original_ordinal: usize) {}
    /// Observes the production mastered SFX WAV before its temporary file is removed.
    fn mastered_sfx(&mut self, _path: &Path, _route: MasteredSfxRoute) {}
    /// Observes the exact tightly packed bytes passed to the encoder.
    fn frame(&mut self, _output_frame: u64, _width: u32, _height: u32, _rgba: &[u8]) {}
}
