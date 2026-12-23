//! Colosseum announcer voice-bank track assembler (`48 kHz`, stereo, 16-bit PCM WAV).
//!
//! Reads pre-rendered `.wav` announcer clips from a voice-bank directory (via `hound`, zero extra
//! dependencies) and assembles a single frame-exact `announcer_track.wav` whose duration matches
//! the 60 FPS video (`total_frames * 800` stereo sample frames):
//!
//! 1. **Intro Hook (`t = 0.05 s`):** `[left_id].wav` + `60 ms` + `versus.wav` + `60 ms` + `[right_id].wav`
//! 2. **KO & Winner (`t = ko_tick / 60.0`):** `ko.wav` + `200 ms` + `[winner_id].wav` + `80 ms` + `wins.wav`
//!
//! Missing or unreadable clips emit a warning to `stderr` and are skipped gracefully so rendering
//! never fails or panics. When the remaining video tail after `ko_tick` is too short for the full
//! KO callout, inter-clip gaps are tightened first and any remaining overflow is safely truncated
//! with a `50 ms` fade-out before the end of the video.

use std::path::Path;

use crate::audio::{AUDIO_SAMPLE_RATE, SAMPLES_PER_TICK};
use crate::error::RenderError;

/// Intro start offset in stereo sample frames (`0.05 s` at `48 kHz`).
pub const INTRO_START_SAMPLES: usize = 2_400;
/// Gap between intro clips (`[left]`, `versus`, `[right]`): `60 ms` at `48 kHz`.
pub const INTRO_GAP_SAMPLES: usize = 2_880;
/// Gap between `ko.wav` and `[winner_id].wav`: `200 ms` at `48 kHz`.
pub const KO_TO_WINNER_GAP_SAMPLES: usize = 9_600;
/// Gap between `[winner_id].wav` and `wins.wav`: `80 ms` at `48 kHz`.
pub const WINNER_TO_WINS_GAP_SAMPLES: usize = 3_840;
/// Safety fade-out applied before track end if any clip is truncated: `50 ms` at `48 kHz`.
pub const TAIL_FADE_OUT_SAMPLES: usize = 2_400;
/// Gentle safety fade-out applied when a short `--post-ko-secs` window truncates a clip: `40 ms` at `48 kHz`.
pub const GENTLE_TAIL_FADE_OUT_SAMPLES: usize = 1_920;
/// Smooth fade-out applied when trimming short post-KO tails (`150 ms` at `48 kHz`).
pub const SHORT_TAIL_FADE_OUT_SAMPLES: usize = 7_200;
/// Tight gap between `ko` / `ko_clutch` and full-phrase `<winner>_wins.wav`: `50 ms` at `48 kHz`.
pub const KO_TO_FULL_WINS_GAP_SAMPLES: usize = 2_400;
/// Winner remaining HP ratio threshold (`<= 15%`) that triggers `ko_clutch.wav` when available.
pub const CLUTCH_HP_RATIO_THRESHOLD: f32 = 0.15;
/// Gap after the round callout (`quarterfinal` / `semifinal` / `grand_final`) in `SpotlightScene`: `80 ms`.
pub const SPOTLIGHT_ROUND_GAP_SAMPLES: usize = 3_840;
/// Start offset for the champion announcement in `ChampionScene`: `250 ms` at `48 kHz`.
pub const CHAMPION_START_SAMPLES: usize = 12_000;
/// Gap between `[champion_id].wav` and `champion.wav` in `ChampionScene`: `100 ms` at `48 kHz`.
pub const CHAMPION_GAP_SAMPLES: usize = 4_800;
/// Safe spacing (`120 ms` at `48 kHz`) kept between opening/KO cues and in-match `phase_two.wav`.
pub const PHASE_TWO_SAFE_GAP_SAMPLES: usize = 5_760;
/// Clearance window (`400 ms` at `48 kHz`: `320 ms` Mini-KO SFX + `80 ms` breathing gap) so
/// `phase_two.wav` queues cleanly after any simultaneous mid-raid Mini-KO shatter.
pub const PHASE_TWO_MINI_KO_CLEARANCE_SAMPLES: usize = 19_200;
/// Minimum audible duration (`350 ms` at `48 kHz`) required to play `phase_two.wav` before KO;
/// shorter remaining windows skip the cue cleanly instead of emitting a tiny clipped fragment.
const PHASE_TWO_MIN_PLAY_SAMPLES: usize = 16_800;

/// Complete list of all 18 Phase 6E Boss Raid announcer clip stems (`<id>.wav`).
pub const BOSS_RAID_CLIP_IDS: [&str; 18] = [
    "boss_raid",
    "wave_1",
    "wave_2",
    "wave_3",
    "wave_4",
    "wave_5",
    "wave_6",
    "wave_7",
    "wave_8",
    "wave_9",
    "wave_10",
    "wave_11",
    "wave_12",
    "final_wave",
    "phase_two",
    "raid_cleared",
    "boss_wins",
    "raiders_win",
];

/// Controls which intro callout plays when a match segment begins.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MatchIntroAnnouncer {
    /// Default standalone duel behavior (`t = 0.05 s`): `[left_id] + versus + [right_id]`.
    #[default]
    Matchup,
    /// Tournament mode (`t = 0.05 s`): plays `fight.wav` only since `SpotlightScene` already announced the matchup.
    FightOnly,
    /// Shorts retention hook (`t = 0.00 s` / frame 0): plays `fight.wav` immediately at sample `0` for an instant opening punch.
    FightImmediate,
    /// Suppresses intro callout completely (only KO & Winner callouts play at `ko_tick`).
    Disabled,
}

/// Controls how the post-KO announcer cue sequence adapts to the remaining video tail after `ko_tick`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MatchKoAnnouncer {
    /// Plays the full `ko + [winner] + wins` sequence, tightening gaps and truncating with a fade if needed (legacy default).
    #[default]
    Full,
    /// Drops trailing clips (`wins`, then `[winner]`) that would be cut off mid-word inside a short post-KO window.
    FitWindow,
}

/// One clip entry in a sequential voice-bank announcer cue list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnnouncerClipRef {
    /// Primary clip stem (`<primary_id>.wav`) inside the voice-bank directory.
    pub primary_id: String,
    /// Optional fallback clip stem if `primary_id` is absent.
    pub fallback_id: Option<String>,
    /// Silent gap appended after this clip in stereo sample frames (`48 kHz`).
    pub gap_after_samples: usize,
}

/// Structured specification for a 16:9 tournament intro callout sequence:
/// `[optional round_clip] -> <left_weapon> -> versus -> <right_weapon>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TournamentIntroSpec {
    /// Exact total number of 60 FPS video frames (`total_sample_frames = total_frames * 800`).
    pub total_frames: u64,
    /// Start offset in stereo sample frames (`48 kHz`).
    pub start_sample: usize,
    /// Optional tournament round clip stem (e.g. `"quarterfinal"`, `"qf"`, `"semifinal"`, `"sf"`, `"grand_final"`, `"final"`).
    pub round_clip_id: Option<String>,
    /// Left (west) weapon clip stem.
    pub left_weapon_id: String,
    /// Optional fallback clip stem for the left weapon.
    pub left_fallback_id: Option<String>,
    /// Right (east) weapon clip stem.
    pub right_weapon_id: String,
    /// Optional fallback clip stem for the right weapon.
    pub right_fallback_id: Option<String>,
}

/// Maps zero-based Boss Raid wave index (`0..=11`) to its optional Phase 6E clip stem
/// (`"wave_1"`..`"wave_12"`). Missing clips (`wave_5.wav`..`wave_12.wav`) fall back cleanly via
/// `load_clip_quiet` without warning spam.
#[must_use]
pub const fn raid_wave_clip_id(wave_index: usize) -> &'static str {
    match wave_index {
        0 => "wave_1",
        1 => "wave_2",
        2 => "wave_3",
        3 => "wave_4",
        4 => "wave_5",
        5 => "wave_6",
        6 => "wave_7",
        7 => "wave_8",
        8 => "wave_9",
        9 => "wave_10",
        10 => "wave_11",
        _ => "wave_12",
    }
}

/// Maps tournament round clip stems to their alternate alias (`quarterfinal <-> qf`,
/// `semifinal <-> sf`, `grand_final <-> final`).
#[must_use]
pub fn round_clip_fallback(round_clip_id: &str) -> Option<&'static str> {
    match round_clip_id {
        "quarterfinal" => Some("qf"),
        "qf" => Some("quarterfinal"),
        "semifinal" => Some("sf"),
        "sf" => Some("semifinal"),
        "grand_final" => Some("final"),
        "final" => Some("grand_final"),
        _ => None,
    }
}

/// Deterministically selects the opening callout clip stem (`"fight"` or `"hajime"`).
///
/// Rotates deterministically on `match_seed % 2` only when `hajime.wav` exists in
/// `voice_bank_dir`; otherwise always falls back cleanly to `"fight"`.
#[must_use]
pub fn opening_callout_clip_id(voice_bank_dir: &Path, match_seed: u64) -> &'static str {
    if match_seed % 2 == 1 && voice_bank_dir.join("hajime.wav").is_file() {
        "hajime"
    } else {
        "fight"
    }
}

/// Schedules a 16:9 tournament intro sequence (`[round_clip] -> <left> -> versus -> <right>`)
/// with deterministic inter-clip spacing and zero overlap.
#[must_use]
pub fn schedule_tournament_intro(
    voice_bank_dir: &Path,
    spec: &TournamentIntroSpec,
) -> AnnouncerTrack {
    let mut clips = Vec::with_capacity(4);
    if let Some(round_id) = spec.round_clip_id.as_deref() {
        clips.push(AnnouncerClipRef {
            primary_id: round_id.to_owned(),
            fallback_id: round_clip_fallback(round_id).map(str::to_owned),
            gap_after_samples: SPOTLIGHT_ROUND_GAP_SAMPLES,
        });
    }
    clips.push(AnnouncerClipRef {
        primary_id: spec.left_weapon_id.clone(),
        fallback_id: spec.left_fallback_id.clone(),
        gap_after_samples: INTRO_GAP_SAMPLES,
    });
    clips.push(AnnouncerClipRef {
        primary_id: String::from("versus"),
        fallback_id: None,
        gap_after_samples: INTRO_GAP_SAMPLES,
    });
    clips.push(AnnouncerClipRef {
        primary_id: spec.right_weapon_id.clone(),
        fallback_id: spec.right_fallback_id.clone(),
        gap_after_samples: 0,
    });
    AnnouncerTrack::assemble_sequence(voice_bank_dir, spec.total_frames, spec.start_sample, &clips)
}

/// Match metadata specifying which announcer clips to place and at which 60 Hz ticks.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AnnouncerSpec {
    /// Exact total number of 60 FPS video frames (`total_sample_frames = total_frames * 800`).
    pub total_frames: u64,
    /// Left (west) contestant ID used as primary clip filename (`<id>.wav`).
    pub left_id: Option<String>,
    /// Optional fallback weapon ID for the left contestant (e.g. mirror matchups).
    pub left_fallback_id: Option<String>,
    /// Right (east) contestant ID used as primary clip filename (`<id>.wav`).
    pub right_id: Option<String>,
    /// Optional fallback weapon ID for the right contestant (e.g. mirror matchups).
    pub right_fallback_id: Option<String>,
    /// Winning contestant ID, if the match ended in a KO.
    pub winner_id: Option<String>,
    /// Optional fallback weapon ID for the winner (e.g. mirror matchups).
    pub winner_fallback_id: Option<String>,
    /// Winner remaining HP ratio (`winner_hp / winner_max_hp`) at KO, used to trigger `ko_clutch.wav`.
    pub winner_hp_ratio: Option<f32>,
    /// Deterministic match seed used for opening callout rotation (`fight.wav` / `hajime.wav`).
    pub match_seed: u64,
    /// Exact 60 Hz frame index when the KO occurred (`ko_time_sec = ko_tick / 60.0`).
    pub ko_tick: Option<u64>,
    /// Which intro announcement plays at match start (`Matchup`, `FightOnly`, or `Disabled`).
    pub intro_mode: MatchIntroAnnouncer,
    /// Optional Phase 6E Boss Raid winner clip stem (`"boss_wins"` or `"raiders_win"`),
    /// probed quietly via `load_clip_quiet` before falling back to existing `<winner>_wins.wav`.
    pub raid_winner_clip_id: Option<String>,
    /// Optional 60 Hz output render frame index when the Raid Boss enters Phase 2 Enrage
    /// (`SimEvent::Enraged`). Triggers optional `phase_two.wav` at most once per match.
    pub phase_two_tick: Option<u64>,
    /// Optional 60 Hz output render frame indices of mid-raid Mini-KO shatters so `phase_two.wav`
    /// queues cleanly after any simultaneous Mini-KO SFX burst.
    pub mini_ko_ticks: Vec<u64>,
}

/// Frame-exact 48 kHz stereo announcer audio buffer ready to write to WAV.
#[derive(Debug, Clone)]
pub struct AnnouncerTrack {
    total_sample_frames: usize,
    /// Interleaved stereo samples `[L0, R0, L1, R1, ...]` in `[-1.0, 1.0]`.
    samples: Vec<f32>,
    clips_loaded: usize,
    /// Exact active `[start_sample, end_sample)` windows for placed clips (stereo sample frames).
    active_windows: Vec<(usize, usize)>,
}

impl AnnouncerTrack {
    /// Loads clips from `voice_bank_dir` and assembles a stereo track whose length equals
    /// `spec.total_frames * SAMPLES_PER_TICK` (`total_frames * 800` stereo sample frames).
    ///
    /// Missing or invalid `.wav` clips emit a warning to `stderr` and are skipped without error.
    #[must_use]
    pub fn assemble(voice_bank_dir: &Path, spec: &AnnouncerSpec) -> Self {
        Self::assemble_with_options(
            voice_bank_dir,
            spec,
            MatchKoAnnouncer::Full,
            TAIL_FADE_OUT_SAMPLES,
        )
    }

    /// Assembles a frame-exact stereo announcer track with explicit post-KO cue fit mode and
    /// tail fade-out length (`0` disables tail fade-out).
    #[must_use]
    pub fn assemble_with_options(
        voice_bank_dir: &Path,
        spec: &AnnouncerSpec,
        ko_mode: MatchKoAnnouncer,
        tail_fade_samples: usize,
    ) -> Self {
        let total_sample_frames = usize::try_from(spec.total_frames)
            .unwrap_or(0)
            .saturating_mul(SAMPLES_PER_TICK);
        let mut samples = vec![0.0_f32; total_sample_frames.saturating_mul(2)];
        let mut active_windows = Vec::new();
        let mut clips_loaded = 0_usize;
        let mut truncated = false;

        let (intro_loaded, intro_truncated) = mix_intro_sequence(
            voice_bank_dir,
            spec,
            &mut samples,
            total_sample_frames,
            &mut active_windows,
        );
        clips_loaded += intro_loaded;
        truncated |= intro_truncated;

        if let Some(phase_two_tick) = spec.phase_two_tick {
            let (p2_loaded, p2_truncated) = mix_phase_two_cue(
                voice_bank_dir,
                spec,
                phase_two_tick,
                &mut samples,
                total_sample_frames,
                &mut active_windows,
            );
            clips_loaded += p2_loaded;
            truncated |= p2_truncated;
        }

        if let Some(ko_tick) = spec.ko_tick {
            let (ko_loaded, ko_truncated) = mix_ko_sequence(
                voice_bank_dir,
                spec,
                ko_tick,
                ko_mode,
                &mut samples,
                total_sample_frames,
                &mut active_windows,
            );
            clips_loaded += ko_loaded;
            truncated |= ko_truncated;
        }

        if truncated && total_sample_frames > 0 && tail_fade_samples > 0 {
            apply_tail_fade_out(&mut samples, total_sample_frames, tail_fade_samples);
        }

        Self {
            total_sample_frames,
            samples,
            clips_loaded,
            active_windows,
        }
    }

    /// Assembles a custom sequential voice-bank announcer track starting at `start_sample`
    /// stereo frames, matching `total_frames * 800` exact sample frames.
    ///
    /// Missing or invalid clips emit a `stderr` warning and are skipped without failing.
    #[must_use]
    pub fn assemble_sequence(
        voice_bank_dir: &Path,
        total_frames: u64,
        start_sample: usize,
        clips: &[AnnouncerClipRef],
    ) -> Self {
        let total_sample_frames = usize::try_from(total_frames)
            .unwrap_or(0)
            .saturating_mul(SAMPLES_PER_TICK);
        let mut samples = vec![0.0_f32; total_sample_frames.saturating_mul(2)];

        let mut loaded: Vec<(Vec<f32>, usize)> = Vec::with_capacity(clips.len());
        for clip_ref in clips {
            if let Some(buf) = load_clip(
                voice_bank_dir,
                &clip_ref.primary_id,
                clip_ref.fallback_id.as_deref(),
            ) {
                loaded.push((buf, clip_ref.gap_after_samples));
            }
        }
        if let Some(last) = loaded.last_mut() {
            last.1 = 0;
        }

        let mut truncated = false;
        let mut active_windows = Vec::with_capacity(loaded.len());
        let mut cursor = start_sample;
        for (buf, gap) in &loaded {
            if cursor >= total_sample_frames {
                truncated = true;
                break;
            }
            let clip_frames = buf.len() / 2;
            let end_frame = cursor.saturating_add(clip_frames).min(total_sample_frames);
            if end_frame > cursor {
                active_windows.push((cursor, end_frame));
            }
            if mix_clip(&mut samples, total_sample_frames, cursor, buf) {
                truncated = true;
            }
            cursor = cursor.saturating_add(clip_frames).saturating_add(*gap);
        }

        if truncated && total_sample_frames > 0 {
            apply_tail_fade_out(&mut samples, total_sample_frames, TAIL_FADE_OUT_SAMPLES);
        }

        Self {
            total_sample_frames,
            samples,
            clips_loaded: loaded.len(),
            active_windows,
        }
    }

    /// Assembles a custom sequential voice-bank announcer track using quiet optional slot lookups
    /// (`load_clip_quiet`) so future Phase 6E clips (`boss_raid`, `wave_1..4`, `raid_cleared`,
    /// `boss_wins`, `raiders_win`) are automatically used when present without warning spam when absent.
    #[must_use]
    pub fn assemble_optional_sequence(
        voice_bank_dir: &Path,
        total_frames: u64,
        start_sample: usize,
        clips: &[AnnouncerClipRef],
    ) -> Self {
        let total_sample_frames = usize::try_from(total_frames)
            .unwrap_or(0)
            .saturating_mul(SAMPLES_PER_TICK);
        let mut samples = vec![0.0_f32; total_sample_frames.saturating_mul(2)];

        let mut loaded: Vec<(Vec<f32>, usize)> = Vec::with_capacity(clips.len());
        for clip_ref in clips {
            if let Some(buf) = load_clip_quiet(
                voice_bank_dir,
                &clip_ref.primary_id,
                clip_ref.fallback_id.as_deref(),
            ) {
                loaded.push((buf, clip_ref.gap_after_samples));
            }
        }
        if let Some(last) = loaded.last_mut() {
            last.1 = 0;
        }

        let mut truncated = false;
        let mut active_windows = Vec::with_capacity(loaded.len());
        let mut cursor = start_sample;
        for (buf, gap) in &loaded {
            if cursor >= total_sample_frames {
                truncated = true;
                break;
            }
            let clip_frames = buf.len() / 2;
            let end_frame = cursor.saturating_add(clip_frames).min(total_sample_frames);
            if end_frame > cursor {
                active_windows.push((cursor, end_frame));
            }
            if mix_clip(&mut samples, total_sample_frames, cursor, buf) {
                truncated = true;
            }
            cursor = cursor.saturating_add(clip_frames).saturating_add(*gap);
        }

        if truncated && total_sample_frames > 0 {
            apply_tail_fade_out(&mut samples, total_sample_frames, TAIL_FADE_OUT_SAMPLES);
        }

        Self {
            total_sample_frames,
            samples,
            clips_loaded: loaded.len(),
            active_windows,
        }
    }

    /// Measures the exact total stereo sample frames needed for a `RaidIntroScene` announcement.
    #[must_use]
    pub fn measure_raid_intro_samples(voice_bank_dir: &Path, boss_weapon_id: &str) -> usize {
        let clips = raid_intro_clip_refs(voice_bank_dir, boss_weapon_id);
        Self::measure_sequence_samples(voice_bank_dir, &clips)
    }

    /// Assembles the `RaidIntroScene` announcer track: plays `boss_raid.wav` + `<boss_weapon_id>.wav`
    /// when `boss_raid.wav` is present, falling back to `<boss_weapon_id>.wav` + `champion.wav`.
    #[must_use]
    pub fn assemble_raid_intro(
        voice_bank_dir: &Path,
        total_frames: u64,
        boss_weapon_id: &str,
    ) -> Self {
        let clips = raid_intro_clip_refs(voice_bank_dir, boss_weapon_id);
        Self::assemble_optional_sequence(voice_bank_dir, total_frames, INTRO_START_SAMPLES, &clips)
    }

    /// Measures the exact total stereo sample frames needed for a `RaidSpotlightScene` announcement.
    ///
    /// When `total_waves > 1 && wave_index + 1 == total_waves`, prioritizes `final_wave.wav`
    /// (falling back to `wave_{n}.wav`, then `<boss_weapon_id>.wav`). For non-final waves,
    /// prioritizes `wave_{n}.wav` (falling back to `<boss_weapon_id>.wav`), never speaking
    /// `versus` or an individual Raider name.
    #[must_use]
    pub fn measure_raid_spotlight_samples(
        voice_bank_dir: &Path,
        wave_index: usize,
        total_waves: usize,
        boss_weapon_id: &str,
    ) -> usize {
        let clips =
            raid_spotlight_clip_refs(voice_bank_dir, wave_index, total_waves, boss_weapon_id);
        Self::measure_sequence_samples(voice_bank_dir, &clips)
    }

    /// Assembles the `RaidSpotlightScene` announcer track starting at `t = 0.05 s`, prioritizing
    /// `final_wave.wav` on the closing wave (`total_waves > 1 && wave_index + 1 == total_waves`)
    /// or `wave_{n}.wav` on earlier waves, and falling back cleanly to `<boss_weapon_id>.wav`
    /// without ever speaking `versus` or an individual Raider name.
    #[must_use]
    pub fn assemble_raid_spotlight(
        voice_bank_dir: &Path,
        total_frames: u64,
        wave_index: usize,
        total_waves: usize,
        boss_weapon_id: &str,
    ) -> Self {
        let clips =
            raid_spotlight_clip_refs(voice_bank_dir, wave_index, total_waves, boss_weapon_id);
        Self::assemble_optional_sequence(voice_bank_dir, total_frames, INTRO_START_SAMPLES, &clips)
    }

    /// Assembles the `RaidTransitionScene` announcer track using optional `wave_<next>.wav`
    /// (falling back cleanly to silence when absent so BGM breathes cleanly between waves).
    #[must_use]
    pub fn assemble_raid_transition(
        voice_bank_dir: &Path,
        total_frames: u64,
        next_wave_index: usize,
    ) -> Self {
        let clips = [AnnouncerClipRef {
            primary_id: raid_wave_clip_id(next_wave_index).to_owned(),
            fallback_id: None,
            gap_after_samples: 0,
        }];
        Self::assemble_optional_sequence(
            voice_bank_dir,
            total_frames,
            CHAMPION_START_SAMPLES,
            &clips,
        )
    }

    /// Measures the exact total stereo sample frames needed for a `RaidFinaleScene` announcement.
    #[must_use]
    pub fn measure_raid_finale_samples(
        voice_bank_dir: &Path,
        boss_weapon_id: &str,
        boss_cleared_all: bool,
    ) -> usize {
        let clips = raid_finale_clip_refs(boss_weapon_id, boss_cleared_all);
        Self::measure_sequence_samples(voice_bank_dir, &clips)
    }

    /// Assembles the `RaidFinaleScene` announcer track using optional `raid_cleared.wav` /
    /// `boss_wins.wav` / `raiders_win.wav` slots with clean fallback to existing clips
    /// (`<boss_weapon_id>_wins.wav`, `<boss_weapon_id>.wav` + `champion.wav`, or `ko.wav`).
    #[must_use]
    pub fn assemble_raid_finale(
        voice_bank_dir: &Path,
        total_frames: u64,
        boss_weapon_id: &str,
        boss_cleared_all: bool,
    ) -> Self {
        let clips = raid_finale_clip_refs(boss_weapon_id, boss_cleared_all);
        Self::assemble_optional_sequence(
            voice_bank_dir,
            total_frames,
            CHAMPION_START_SAMPLES,
            &clips,
        )
    }

    /// Measures the exact total stereo sample frames required by `clips` (including inter-clip gaps)
    /// without allocating a full output mix buffer.
    #[must_use]
    pub fn measure_sequence_samples(voice_bank_dir: &Path, clips: &[AnnouncerClipRef]) -> usize {
        let mut total = 0_usize;
        let mut last_gap = 0_usize;
        let mut loaded_any = false;
        for clip_ref in clips {
            if let Some(frames) = probe_clip_frames(
                voice_bank_dir,
                &clip_ref.primary_id,
                clip_ref.fallback_id.as_deref(),
            ) {
                total = total
                    .saturating_add(frames)
                    .saturating_add(clip_ref.gap_after_samples);
                last_gap = clip_ref.gap_after_samples;
                loaded_any = true;
            }
        }
        if loaded_any {
            total.saturating_sub(last_gap)
        } else {
            0
        }
    }

    /// Measures the total stereo sample frames needed for a tournament `SpotlightScene`
    /// announcement (`[round] + 80 ms + [left_id] + 60 ms + versus + 60 ms + [right_id]`).
    #[must_use]
    pub fn measure_spotlight_samples(
        voice_bank_dir: &Path,
        round_clip_id: &str,
        left_id: &str,
        right_id: &str,
    ) -> usize {
        let clips = spotlight_clip_refs(round_clip_id, left_id, right_id);
        Self::measure_sequence_samples(voice_bank_dir, &clips)
    }

    /// Assembles the `SpotlightScene` announcer track (`[round] + [left] + versus + [right]`)
    /// starting at `t = 0.05 s`.
    #[must_use]
    pub fn assemble_spotlight(
        voice_bank_dir: &Path,
        total_frames: u64,
        round_clip_id: &str,
        left_id: &str,
        right_id: &str,
    ) -> Self {
        let clips = spotlight_clip_refs(round_clip_id, left_id, right_id);
        Self::assemble_sequence(voice_bank_dir, total_frames, INTRO_START_SAMPLES, &clips)
    }

    /// Assembles the `ChampionScene` announcer track (`[champion_id] + 100 ms + champion`)
    /// starting at `t = 0.25 s`.
    #[must_use]
    pub fn assemble_champion(voice_bank_dir: &Path, total_frames: u64, champion_id: &str) -> Self {
        let clips = [
            AnnouncerClipRef {
                primary_id: champion_id.to_owned(),
                fallback_id: None,
                gap_after_samples: CHAMPION_GAP_SAMPLES,
            },
            AnnouncerClipRef {
                primary_id: String::from("champion"),
                fallback_id: None,
                gap_after_samples: 0,
            },
        ];
        Self::assemble_sequence(voice_bank_dir, total_frames, CHAMPION_START_SAMPLES, &clips)
    }

    /// Returns the exact number of stereo sample frames (`video_frames * 800`).
    #[must_use]
    pub const fn total_sample_frames(&self) -> usize {
        self.total_sample_frames
    }

    /// Returns the interleaved stereo samples (`[L0, R0, L1, R1, ...]`).
    #[must_use]
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// Returns how many voice-bank `.wav` clips were successfully loaded and scheduled.
    #[must_use]
    pub const fn clips_loaded(&self) -> usize {
        self.clips_loaded
    }

    /// Returns the exact active `[start_sample, end_sample)` windows for all placed announcer
    /// clips (in stereo sample frames at `48 kHz`), clamped to `total_sample_frames`.
    #[must_use]
    pub fn active_windows(&self) -> &[(usize, usize)] {
        &self.active_windows
    }

    /// Writes this track as a `48 kHz`, 2-channel, 16-bit PCM `.wav` file.
    ///
    /// # Errors
    /// Returns [`RenderError::AudioEncode`] if WAV creation or sample encoding fails.
    #[allow(clippy::cast_possible_truncation)]
    pub fn write_wav(&self, path: &Path) -> Result<(), RenderError> {
        let encode_err = |err: hound::Error| RenderError::AudioEncode {
            path: path.to_path_buf(),
            reason: err.to_string(),
        };
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: AUDIO_SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(path, spec).map_err(encode_err)?;
        for &sample in &self.samples {
            let clean = if sample.is_finite() { sample } else { 0.0 };
            let pcm = (clean.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16;
            writer.write_sample(pcm).map_err(encode_err)?;
        }
        writer.finalize().map_err(encode_err)
    }
}

fn raid_intro_clip_refs(voice_bank_dir: &Path, boss_weapon_id: &str) -> Vec<AnnouncerClipRef> {
    if probe_clip_frames(voice_bank_dir, "boss_raid", None).is_some() {
        vec![
            AnnouncerClipRef {
                primary_id: String::from("boss_raid"),
                fallback_id: None,
                gap_after_samples: SPOTLIGHT_ROUND_GAP_SAMPLES,
            },
            AnnouncerClipRef {
                primary_id: boss_weapon_id.to_owned(),
                fallback_id: None,
                gap_after_samples: 0,
            },
        ]
    } else {
        vec![
            AnnouncerClipRef {
                primary_id: boss_weapon_id.to_owned(),
                fallback_id: None,
                gap_after_samples: CHAMPION_GAP_SAMPLES,
            },
            AnnouncerClipRef {
                primary_id: String::from("champion"),
                fallback_id: None,
                gap_after_samples: 0,
            },
        ]
    }
}

fn raid_finale_clip_refs(boss_weapon_id: &str, boss_cleared_all: bool) -> Vec<AnnouncerClipRef> {
    if boss_cleared_all {
        vec![
            AnnouncerClipRef {
                primary_id: String::from("raid_cleared"),
                fallback_id: None,
                gap_after_samples: CHAMPION_GAP_SAMPLES,
            },
            AnnouncerClipRef {
                primary_id: String::from("boss_wins"),
                fallback_id: Some(format!("{boss_weapon_id}_wins")),
                gap_after_samples: CHAMPION_GAP_SAMPLES,
            },
            AnnouncerClipRef {
                primary_id: String::from("champion"),
                fallback_id: None,
                gap_after_samples: 0,
            },
        ]
    } else {
        vec![AnnouncerClipRef {
            primary_id: String::from("raiders_win"),
            fallback_id: Some(String::from("ko")),
            gap_after_samples: 0,
        }]
    }
}

fn raid_spotlight_clip_refs(
    voice_bank_dir: &Path,
    wave_index: usize,
    total_waves: usize,
    boss_weapon_id: &str,
) -> Vec<AnnouncerClipRef> {
    let is_final_wave = total_waves > 1 && wave_index + 1 == total_waves;
    let wave_id = raid_wave_clip_id(wave_index);

    if is_final_wave && probe_clip_frames(voice_bank_dir, "final_wave", None).is_some() {
        return vec![AnnouncerClipRef {
            primary_id: String::from("final_wave"),
            fallback_id: None,
            gap_after_samples: 0,
        }];
    }

    if probe_clip_frames(voice_bank_dir, wave_id, None).is_some() {
        return vec![AnnouncerClipRef {
            primary_id: wave_id.to_owned(),
            fallback_id: None,
            gap_after_samples: 0,
        }];
    }

    vec![AnnouncerClipRef {
        primary_id: boss_weapon_id.to_owned(),
        fallback_id: None,
        gap_after_samples: 0,
    }]
}

fn spotlight_clip_refs(
    round_clip_id: &str,
    left_id: &str,
    right_id: &str,
) -> [AnnouncerClipRef; 4] {
    [
        AnnouncerClipRef {
            primary_id: round_clip_id.to_owned(),
            fallback_id: round_clip_fallback(round_clip_id).map(str::to_owned),
            gap_after_samples: SPOTLIGHT_ROUND_GAP_SAMPLES,
        },
        AnnouncerClipRef {
            primary_id: left_id.to_owned(),
            fallback_id: None,
            gap_after_samples: INTRO_GAP_SAMPLES,
        },
        AnnouncerClipRef {
            primary_id: String::from("versus"),
            fallback_id: None,
            gap_after_samples: INTRO_GAP_SAMPLES,
        },
        AnnouncerClipRef {
            primary_id: right_id.to_owned(),
            fallback_id: None,
            gap_after_samples: 0,
        },
    ]
}

/// Mixes the configured match intro hook starting at `t = 0.05 s` (or `t = 0.00 s` for `FightImmediate`).
fn mix_intro_sequence(
    voice_bank_dir: &Path,
    spec: &AnnouncerSpec,
    samples: &mut [f32],
    total_sample_frames: usize,
    active_windows: &mut Vec<(usize, usize)>,
) -> (usize, bool) {
    let mut intro_clips: Vec<Vec<f32>> = Vec::with_capacity(3);
    match spec.intro_mode {
        MatchIntroAnnouncer::Matchup => {
            if let Some(left_id) = spec.left_id.as_deref()
                && let Some(clip) =
                    load_clip(voice_bank_dir, left_id, spec.left_fallback_id.as_deref())
            {
                intro_clips.push(clip);
            }
            if let Some(clip) = load_clip(voice_bank_dir, "versus", None) {
                intro_clips.push(clip);
            }
            if let Some(right_id) = spec.right_id.as_deref()
                && let Some(clip) =
                    load_clip(voice_bank_dir, right_id, spec.right_fallback_id.as_deref())
            {
                intro_clips.push(clip);
            }
        }
        MatchIntroAnnouncer::FightOnly | MatchIntroAnnouncer::FightImmediate => {
            let opening_id = opening_callout_clip_id(voice_bank_dir, spec.match_seed);
            let fallback = (opening_id != "fight").then_some("fight");
            if let Some(clip) = load_clip(voice_bank_dir, opening_id, fallback) {
                intro_clips.push(clip);
            }
        }
        MatchIntroAnnouncer::Disabled => return (0, false),
    }

    let mut truncated = false;
    let mut cursor = match spec.intro_mode {
        MatchIntroAnnouncer::FightImmediate => 0,
        MatchIntroAnnouncer::Matchup
        | MatchIntroAnnouncer::FightOnly
        | MatchIntroAnnouncer::Disabled => INTRO_START_SAMPLES,
    };
    for (idx, clip) in intro_clips.iter().enumerate() {
        if cursor >= total_sample_frames {
            truncated = true;
            break;
        }
        let clip_frames = clip.len() / 2;
        let end_frame = cursor.saturating_add(clip_frames).min(total_sample_frames);
        if end_frame > cursor {
            active_windows.push((cursor, end_frame));
        }
        if mix_clip(samples, total_sample_frames, cursor, clip) {
            truncated = true;
        }
        cursor = cursor.saturating_add(clip_frames);
        if idx + 1 < intro_clips.len() {
            cursor = cursor.saturating_add(INTRO_GAP_SAMPLES);
        }
    }
    (intro_clips.len(), truncated)
}

/// Mixes optional in-match `phase_two.wav` once when the Raid Boss enters Phase 2 Enrage,
/// queueing cleanly after opening intro cues or simultaneous Mini-KO SFX bursts and never
/// colliding with Final KO callouts.
fn mix_phase_two_cue(
    voice_bank_dir: &Path,
    spec: &AnnouncerSpec,
    phase_two_tick: u64,
    samples: &mut [f32],
    total_sample_frames: usize,
    active_windows: &mut Vec<(usize, usize)>,
) -> (usize, bool) {
    let Some(mut clip) = load_clip_quiet(voice_bank_dir, "phase_two", None) else {
        return (0, false);
    };
    let clip_frames = clip.len() / 2;
    if clip_frames == 0 || total_sample_frames == 0 {
        return (0, false);
    }

    let mut start = usize::try_from(phase_two_tick)
        .unwrap_or(usize::MAX)
        .saturating_mul(SAMPLES_PER_TICK);

    // 1. Never overlap opening intro callouts (`fight` / `hajime` / matchup).
    if let Some(&(_, intro_end)) = active_windows.last() {
        let intro_clear = intro_end.saturating_add(PHASE_TWO_SAFE_GAP_SAMPLES);
        if start < intro_clear {
            start = intro_clear;
        }
    }

    // 2. Queue cleanly past any simultaneous Mini-KO shatter burst (including its 4-frame pre-shatter freeze).
    let mut mini_ticks = spec.mini_ko_ticks.clone();
    mini_ticks.sort_unstable();
    let pre_shatter_guard = SAMPLES_PER_TICK.saturating_mul(5);
    for mini_tick in mini_ticks {
        let mini_start = usize::try_from(mini_tick)
            .unwrap_or(usize::MAX)
            .saturating_mul(SAMPLES_PER_TICK);
        let mini_clear = mini_start.saturating_add(PHASE_TWO_MINI_KO_CLEARANCE_SAMPLES);
        if start.saturating_add(pre_shatter_guard) >= mini_start && start < mini_clear {
            start = mini_clear;
        }
    }

    if start >= total_sample_frames {
        return (0, false);
    }

    // 3. Never overlap Final KO callout: leave `PHASE_TWO_SAFE_GAP_SAMPLES` breathing room before `ko_tick`.
    let mut limit = total_sample_frames;
    let mut bounded_by_ko = false;
    if let Some(ko_tick) = spec.ko_tick {
        let ko_start = usize::try_from(ko_tick)
            .unwrap_or(usize::MAX)
            .saturating_mul(SAMPLES_PER_TICK);
        let ko_limit = ko_start.saturating_sub(PHASE_TWO_SAFE_GAP_SAMPLES);
        let min_req = clip_frames.min(PHASE_TWO_MIN_PLAY_SAMPLES);
        if start.saturating_add(min_req) > ko_limit {
            return (0, false);
        }
        if ko_limit < limit {
            limit = ko_limit;
            bounded_by_ko = true;
        }
    }

    let available = limit.saturating_sub(start);
    let play_frames = clip_frames.min(available);
    if play_frames == 0 {
        return (0, false);
    }

    let truncated_by_ko = bounded_by_ko && play_frames < clip_frames;
    let truncated_by_track = !bounded_by_ko && play_frames < clip_frames;
    if truncated_by_ko {
        clip.truncate(play_frames.saturating_mul(2));
        apply_tail_fade_out(&mut clip, play_frames, GENTLE_TAIL_FADE_OUT_SAMPLES);
    }

    let end_frame = start.saturating_add(play_frames).min(total_sample_frames);
    if end_frame > start {
        active_windows.push((start, end_frame));
    }
    let _ = mix_clip(samples, total_sample_frames, start, &clip);
    (1, truncated_by_track)
}

fn build_ko_items(voice_bank_dir: &Path, spec: &AnnouncerSpec) -> Vec<(Vec<f32>, usize)> {
    let mut ko_items: Vec<(Vec<f32>, usize)> = Vec::with_capacity(3);
    let is_clutch = spec
        .winner_hp_ratio
        .is_some_and(|r| r.is_finite() && r <= CLUTCH_HP_RATIO_THRESHOLD);
    let ko_clip = if is_clutch {
        load_clip_quiet(voice_bank_dir, "ko_clutch", None)
            .or_else(|| load_clip(voice_bank_dir, "ko", None))
    } else {
        load_clip(voice_bank_dir, "ko", None)
    };

    let raid_winner_clip = spec
        .raid_winner_clip_id
        .as_deref()
        .and_then(|clip_id| load_clip_quiet(voice_bank_dir, clip_id, None));

    let full_wins_clip = raid_winner_clip.or_else(|| {
        spec.winner_id.as_deref().and_then(|winner_id| {
            let primary = format!("{winner_id}_wins");
            let fallback = spec
                .winner_fallback_id
                .as_deref()
                .filter(|fb| *fb != winner_id)
                .map(|fb| format!("{fb}_wins"));
            load_clip_quiet(voice_bank_dir, &primary, fallback.as_deref())
        })
    });

    if let Some(full_wins) = full_wins_clip {
        if let Some(ko) = ko_clip {
            ko_items.push((ko, KO_TO_FULL_WINS_GAP_SAMPLES));
        }
        ko_items.push((full_wins, 0));
    } else {
        if let Some(ko) = ko_clip {
            ko_items.push((ko, KO_TO_WINNER_GAP_SAMPLES));
        }
        if let Some(winner_id) = spec.winner_id.as_deref()
            && let Some(winner_clip) = load_clip(
                voice_bank_dir,
                winner_id,
                spec.winner_fallback_id.as_deref(),
            )
        {
            ko_items.push((winner_clip, WINNER_TO_WINS_GAP_SAMPLES));
        }
        if let Some(wins_clip) = load_clip(voice_bank_dir, "wins", None) {
            ko_items.push((wins_clip, 0));
        }
    }

    if let Some(last) = ko_items.last_mut() {
        last.1 = 0;
    }
    if ko_items.len() == 2
        && spec.winner_id.is_none()
        && let Some(first) = ko_items.first_mut()
    {
        first.1 = WINNER_TO_WINS_GAP_SAMPLES;
    }
    ko_items
}

/// Mixes the KO & winner announcement starting at `ko_tick`.
///
/// Uses `ko_clutch.wav` when `winner_hp_ratio <= CLUTCH_HP_RATIO_THRESHOLD` (if present, else
/// `ko.wav`). Prefers full-phrase `<winner>_wins.wav` with a tight `50 ms` gap when available;
/// falls back seamlessly to the legacy `[winner] + 80ms + wins` sequence otherwise.
fn mix_ko_sequence(
    voice_bank_dir: &Path,
    spec: &AnnouncerSpec,
    ko_tick: u64,
    ko_mode: MatchKoAnnouncer,
    samples: &mut [f32],
    total_sample_frames: usize,
    active_windows: &mut Vec<(usize, usize)>,
) -> (usize, bool) {
    let ko_start = usize::try_from(ko_tick)
        .unwrap_or(usize::MAX)
        .saturating_mul(SAMPLES_PER_TICK);
    let mut ko_items = build_ko_items(voice_bank_dir, spec);
    if ko_items.is_empty() {
        return (0, false);
    }

    let available = total_sample_frames.saturating_sub(ko_start);
    if available == 0 {
        return (ko_items.len(), false);
    }

    // In FitWindow mode (short post-KO tail such as 1.4s), drop trailing clips that cannot
    // complete inside `available` so words are never sliced mid-syllable.
    if ko_mode == MatchKoAnnouncer::FitWindow {
        while ko_items.len() > 1 {
            let sum: usize = ko_items.iter().map(|(clip, _)| clip.len() / 2).sum();
            if sum <= available {
                break;
            }
            ko_items.pop();
        }
        if let Some(last) = ko_items.last_mut() {
            last.1 = 0;
        }
    }

    let clip_frames_sum: usize = ko_items.iter().map(|(clip, _)| clip.len() / 2).sum();
    let gap_frames_sum: usize = ko_items.iter().map(|(_, gap)| *gap).sum();

    // Tighten inter-clip gaps proportionally first when the post-KO window is short.
    if clip_frames_sum.saturating_add(gap_frames_sum) > available {
        if clip_frames_sum <= available && gap_frames_sum > 0 {
            let gap_budget = available - clip_frames_sum;
            for (_, gap) in &mut ko_items {
                *gap = (*gap).saturating_mul(gap_budget) / gap_frames_sum;
            }
        } else {
            for (_, gap) in &mut ko_items {
                *gap = 0;
            }
        }
    }

    let mut truncated = false;
    let mut cursor = ko_start;
    for (clip, gap) in &ko_items {
        if cursor >= total_sample_frames {
            truncated = true;
            break;
        }
        let clip_frames = clip.len() / 2;
        let end_frame = cursor.saturating_add(clip_frames).min(total_sample_frames);
        if end_frame > cursor {
            active_windows.push((cursor, end_frame));
        }
        if mix_clip(samples, total_sample_frames, cursor, clip) {
            truncated = true;
        }
        cursor = cursor.saturating_add(clip_frames).saturating_add(*gap);
    }

    (ko_items.len(), truncated)
}

/// Mixes interleaved stereo `clip` into `dst` starting at stereo frame offset `start_frame`.
///
/// Returns `true` if `clip` extended past `total_sample_frames` and had to be truncated.
fn mix_clip(dst: &mut [f32], total_sample_frames: usize, start_frame: usize, clip: &[f32]) -> bool {
    let clip_frames = clip.len() / 2;
    if start_frame >= total_sample_frames {
        return clip_frames > 0;
    }
    let available = total_sample_frames - start_frame;
    let copy_frames = clip_frames.min(available);
    let truncated = clip_frames > available;

    for offset in 0..copy_frames {
        let src_idx = offset.saturating_mul(2);
        let dst_idx = start_frame.saturating_add(offset).saturating_mul(2);
        if let (Some(&l_src), Some(&r_src)) = (clip.get(src_idx), clip.get(src_idx + 1)) {
            if let Some(l_dst) = dst.get_mut(dst_idx) {
                *l_dst = (*l_dst + l_src).clamp(-1.0, 1.0);
            }
            if let Some(r_dst) = dst.get_mut(dst_idx + 1) {
                *r_dst = (*r_dst + r_src).clamp(-1.0, 1.0);
            }
        }
    }
    truncated
}

/// Applies a smooth linear fade-out across the last `fade_frames` stereo frames of `samples`.
#[allow(clippy::cast_precision_loss)]
fn apply_tail_fade_out(samples: &mut [f32], total_sample_frames: usize, fade_frames: usize) {
    let len = fade_frames.min(total_sample_frames);
    if len == 0 {
        return;
    }
    let start_frame = total_sample_frames - len;
    let denom = len as f32;
    for i in 0..len {
        let remaining = len.saturating_sub(i + 1) as f32;
        let gain = (remaining / denom).clamp(0.0, 1.0);
        let idx = start_frame.saturating_add(i).saturating_mul(2);
        if let Some(l) = samples.get_mut(idx) {
            *l *= gain;
        }
        if let Some(r) = samples.get_mut(idx + 1) {
            *r *= gain;
        }
    }
}

/// Resolves `<primary_id>.wav` (or `<fallback_id>.wav`) inside `voice_bank_dir`.
fn resolve_clip_path(
    voice_bank_dir: &Path,
    primary_id: &str,
    fallback_id: Option<&str>,
) -> Option<std::path::PathBuf> {
    let primary_path = voice_bank_dir.join(format!("{primary_id}.wav"));
    if primary_path.is_file() {
        return Some(primary_path);
    }
    if let Some(fallback) = fallback_id
        && fallback != primary_id
    {
        let fallback_path = voice_bank_dir.join(format!("{fallback}.wav"));
        if fallback_path.is_file() {
            return Some(fallback_path);
        }
        eprintln!(
            "warning: announcer clip `{primary_id}.wav` (fallback `{fallback}.wav`) not found in `{}`; skipping",
            voice_bank_dir.display()
        );
        return None;
    }
    eprintln!(
        "warning: announcer clip `{primary_id}.wav` not found in `{}`; skipping",
        voice_bank_dir.display()
    );
    None
}

/// Quietly resolves `<primary_id>.wav` (or `<fallback_id>.wav`) without emitting warnings.
fn resolve_clip_path_quiet(
    voice_bank_dir: &Path,
    primary_id: &str,
    fallback_id: Option<&str>,
) -> Option<std::path::PathBuf> {
    let primary_path = voice_bank_dir.join(format!("{primary_id}.wav"));
    if primary_path.is_file() {
        return Some(primary_path);
    }
    if let Some(fallback) = fallback_id
        && fallback != primary_id
    {
        let fallback_path = voice_bank_dir.join(format!("{fallback}.wav"));
        if fallback_path.is_file() {
            return Some(fallback_path);
        }
    }
    None
}

/// Reads only the WAV header to return the clip duration in stereo sample frames (`48 kHz`),
/// enforcing the exact same sample format (`16-bit PCM` / `32-bit float`) as [`load_clip`].
fn probe_clip_frames(
    voice_bank_dir: &Path,
    primary_id: &str,
    fallback_id: Option<&str>,
) -> Option<usize> {
    let chosen_path = resolve_clip_path_quiet(voice_bank_dir, primary_id, fallback_id)?;
    let reader = hound::WavReader::open(&chosen_path).ok()?;
    let spec = reader.spec();
    let format_ok = matches!(
        (spec.sample_format, spec.bits_per_sample),
        (hound::SampleFormat::Int, 16) | (hound::SampleFormat::Float, 32)
    );
    if !format_ok
        || spec.sample_rate != AUDIO_SAMPLE_RATE
        || (spec.channels != 1 && spec.channels != 2)
    {
        return None;
    }
    usize::try_from(reader.duration()).ok()
}

/// Quietly loads a `48 kHz` `.wav` clip without warning if the file does not exist.
fn load_clip_quiet(
    voice_bank_dir: &Path,
    primary_id: &str,
    fallback_id: Option<&str>,
) -> Option<Vec<f32>> {
    let chosen_path = resolve_clip_path_quiet(voice_bank_dir, primary_id, fallback_id)?;
    load_clip_from_path(&chosen_path)
}

/// Reads a `48 kHz` `.wav` clip from `voice_bank_dir`, returning interleaved stereo `f32` samples.
///
/// Logs a warning to `stderr` and returns `None` on missing or incompatible files.
fn load_clip(
    voice_bank_dir: &Path,
    primary_id: &str,
    fallback_id: Option<&str>,
) -> Option<Vec<f32>> {
    let chosen_path = resolve_clip_path(voice_bank_dir, primary_id, fallback_id)?;
    load_clip_from_path(&chosen_path)
}

fn load_clip_from_path(chosen_path: &Path) -> Option<Vec<f32>> {
    let reader = match hound::WavReader::open(chosen_path) {
        Ok(reader) => reader,
        Err(err) => {
            eprintln!(
                "warning: failed to open announcer clip `{}`: {err}; skipping",
                chosen_path.display()
            );
            return None;
        }
    };

    let spec = reader.spec();
    if spec.sample_rate != AUDIO_SAMPLE_RATE {
        eprintln!(
            "warning: announcer clip `{}` has sample rate {} Hz (expected {} Hz); skipping",
            chosen_path.display(),
            spec.sample_rate,
            AUDIO_SAMPLE_RATE
        );
        return None;
    }
    if spec.channels != 1 && spec.channels != 2 {
        eprintln!(
            "warning: announcer clip `{}` has unsupported channel count {} (expected 1 or 2); skipping",
            chosen_path.display(),
            spec.channels
        );
        return None;
    }

    let raw_samples = decode_wav_samples(reader, spec, chosen_path)?;
    if spec.channels == 1 {
        let mut stereo = Vec::with_capacity(raw_samples.len().saturating_mul(2));
        for s in raw_samples {
            stereo.push(s);
            stereo.push(s);
        }
        Some(stereo)
    } else {
        let mut stereo = raw_samples;
        stereo.truncate(stereo.len() & !1);
        Some(stereo)
    }
}

/// Decodes PCM16 or float32 samples from an open `hound::WavReader` into normalized `f32`.
fn decode_wav_samples(
    reader: hound::WavReader<std::io::BufReader<std::fs::File>>,
    spec: hound::WavSpec,
    path: &Path,
) -> Option<Vec<f32>> {
    let capacity = usize::try_from(reader.len()).unwrap_or(0);
    match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Int, 16) => {
            let mut buf = Vec::with_capacity(capacity);
            for sample in reader.into_samples::<i16>() {
                match sample {
                    Ok(v) => buf.push(f32::from(v) / 32_768.0),
                    Err(err) => {
                        eprintln!(
                            "warning: failed reading PCM16 sample from `{}`: {err}; skipping",
                            path.display()
                        );
                        return None;
                    }
                }
            }
            Some(buf)
        }
        (hound::SampleFormat::Float, 32) => {
            let mut buf = Vec::with_capacity(capacity);
            for sample in reader.into_samples::<f32>() {
                match sample {
                    Ok(v) => buf.push(if v.is_finite() {
                        v.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    }),
                    Err(err) => {
                        eprintln!(
                            "warning: failed reading float32 sample from `{}`: {err}; skipping",
                            path.display()
                        );
                        return None;
                    }
                }
            }
            Some(buf)
        }
        (fmt, bits) => {
            eprintln!(
                "warning: announcer clip `{}` has unsupported format {fmt:?} {bits}-bit (expected 16-bit PCM); skipping",
                path.display()
            );
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_voice_bank_dir(tag: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "sim_render_announcer_{tag}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn write_test_clip(
        dir: &Path,
        name: &str,
        duration_ms: usize,
        amplitude: f32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let frames = (AUDIO_SAMPLE_RATE as usize) * duration_ms / 1000;
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: AUDIO_SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let path = dir.join(format!("{name}.wav"));
        let mut writer = hound::WavWriter::create(&path, spec)?;
        for i in 0..frames {
            let t = (i as f32) / (AUDIO_SAMPLE_RATE as f32);
            let s = ((std::f32::consts::TAU * 440.0 * t).sin() * amplitude * f32::from(i16::MAX))
                .round() as i16;
            writer.write_sample(s)?;
            writer.write_sample(s)?;
        }
        writer.finalize()?;
        Ok(())
    }

    fn window_peak(samples: &[f32], start_frame: usize, end_frame: usize) -> f32 {
        let from = start_frame.saturating_mul(2);
        let to = end_frame.saturating_mul(2).min(samples.len());
        samples
            .get(from..to)
            .unwrap_or(&[])
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0_f32, f32::max)
    }

    #[test]
    fn announcer_track_matches_exact_video_duration_and_places_intro_and_ko_cues()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_voice_bank_dir("timing")?;
        write_test_clip(&dir, "primal_spear", 300, 0.5)?;
        write_test_clip(&dir, "versus", 200, 0.5)?;
        write_test_clip(&dir, "arcane_wand", 300, 0.5)?;
        write_test_clip(&dir, "ko", 250, 0.6)?;
        write_test_clip(&dir, "wins", 200, 0.6)?;

        let total_frames = 360_u64; // 6.00 s
        let ko_tick = 240_u64; // 4.00 s
        let spec = AnnouncerSpec {
            total_frames,
            left_id: Some(String::from("primal_spear")),
            left_fallback_id: None,
            right_id: Some(String::from("arcane_wand")),
            right_fallback_id: None,
            winner_id: Some(String::from("primal_spear")),
            winner_fallback_id: None,
            ko_tick: Some(ko_tick),
            intro_mode: MatchIntroAnnouncer::Matchup,
            ..AnnouncerSpec::default()
        };

        let track = AnnouncerTrack::assemble(&dir, &spec);
        let expected_sample_frames = usize::try_from(total_frames)? * SAMPLES_PER_TICK;
        assert_eq!(track.total_sample_frames(), expected_sample_frames);
        assert_eq!(track.samples().len(), expected_sample_frames * 2);
        assert_eq!(track.clips_loaded(), 6);

        // Before t = 0.05s (2400 samples) must be silent.
        assert_eq!(
            window_peak(track.samples(), 0, INTRO_START_SAMPLES),
            0.0,
            "pre-intro lead-in must be silent"
        );
        // Intro hook active right after t = 0.05s.
        let intro_peak = window_peak(
            track.samples(),
            INTRO_START_SAMPLES,
            INTRO_START_SAMPLES + 14_400,
        );
        assert!(
            intro_peak > 0.3,
            "expected audible intro clip at t = 0.05s, peak={intro_peak}"
        );

        // Mid-match window (2.0s .. 3.9s) must be silent.
        assert_eq!(
            window_peak(track.samples(), 96_000, 187_200),
            0.0,
            "mid-match region between Intro and KO must be silent"
        );

        // KO & Winner must begin right at ko_tick (4.00 s = 192_000 samples).
        let ko_sample = usize::try_from(ko_tick)? * SAMPLES_PER_TICK;
        assert_eq!(
            window_peak(track.samples(), ko_sample - 400, ko_sample),
            0.0,
            "samples immediately before ko_tick must be silent"
        );
        let ko_peak = window_peak(track.samples(), ko_sample, ko_sample + 12_000);
        assert!(
            ko_peak > 0.4,
            "expected audible KO clip right at ko_tick, peak={ko_peak}"
        );

        // Verify written WAV header and exact sample frame count via `hound`.
        let wav_path = dir.join("announcer_track.wav");
        track.write_wav(&wav_path)?;
        let reader = hound::WavReader::open(&wav_path)?;
        assert_eq!(reader.spec().sample_rate, AUDIO_SAMPLE_RATE);
        assert_eq!(reader.spec().channels, 2);
        assert_eq!(reader.spec().bits_per_sample, 16);
        assert_eq!(usize::try_from(reader.duration())?, expected_sample_frames);

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn announcer_skips_missing_clips_and_fades_safely_when_ko_near_end()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_voice_bank_dir("fallback_and_tail")?;
        // Deliberately omit `unknown_left.wav` and `versus.wav` to verify graceful skip.
        write_test_clip(&dir, "arcane_wand", 400, 0.5)?;
        write_test_clip(&dir, "ko", 600, 0.7)?;
        write_test_clip(&dir, "wins", 500, 0.7)?;

        // KO happens only 0.40s (24 ticks) before the end of a 2.00s video (total KO clips = 1.50s).
        let total_frames = 120_u64;
        let ko_tick = 96_u64;
        let spec = AnnouncerSpec {
            total_frames,
            left_id: Some(String::from("unknown_left")),
            left_fallback_id: None,
            right_id: Some(String::from("arcane_wand")),
            right_fallback_id: None,
            winner_id: Some(String::from("arcane_wand")),
            winner_fallback_id: None,
            ko_tick: Some(ko_tick),
            intro_mode: MatchIntroAnnouncer::Matchup,
            ..AnnouncerSpec::default()
        };

        let track = AnnouncerTrack::assemble(&dir, &spec);
        let expected_sample_frames = usize::try_from(total_frames)? * SAMPLES_PER_TICK;
        assert_eq!(track.total_sample_frames(), expected_sample_frames);
        assert_eq!(track.samples().len(), expected_sample_frames * 2);
        // Only arcane_wand (intro), ko, arcane_wand (winner), wins exist -> 4 loaded clips.
        assert_eq!(track.clips_loaded(), 4);

        // Final sample must fade cleanly to 0.0 (no abrupt cut / click).
        let last_l = track
            .samples()
            .get(track.samples().len().saturating_sub(2))
            .copied()
            .unwrap_or(1.0);
        let last_r = track.samples().last().copied().unwrap_or(1.0);
        assert!(
            last_l.abs() < 1e-4 && last_r.abs() < 1e-4,
            "truncated tail must fade smoothly to silence at track end, got ({last_l}, {last_r})"
        );

        // Also test an empty voice bank directory -> pure silence, zero panics.
        let empty_dir = temp_voice_bank_dir("empty")?;
        let silent = AnnouncerTrack::assemble(&empty_dir, &spec);
        assert_eq!(silent.clips_loaded(), 0);
        assert_eq!(silent.total_sample_frames(), expected_sample_frames);
        assert_eq!(
            window_peak(silent.samples(), 0, expected_sample_frames),
            0.0
        );

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&empty_dir);
        Ok(())
    }

    #[test]
    fn fight_immediate_starts_at_sample_zero_and_fit_window_avoids_mid_word_cut()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_voice_bank_dir("retention_hook")?;
        write_test_clip(&dir, "fight", 500, 0.6)?;
        write_test_clip(&dir, "ko", 760, 0.7)?;
        write_test_clip(&dir, "executioner_axe", 1_480, 0.7)?;
        write_test_clip(&dir, "wins", 660, 0.7)?;

        // Match ends at tick 180 (3.00s) with 1.40s (84 ticks) post-KO tail -> 264 frames total.
        let total_frames = 264_u64;
        let ko_tick = 180_u64;
        let spec = AnnouncerSpec {
            total_frames,
            left_id: Some(String::from("demon_katana")),
            left_fallback_id: None,
            right_id: Some(String::from("executioner_axe")),
            right_fallback_id: None,
            winner_id: Some(String::from("executioner_axe")),
            winner_fallback_id: None,
            ko_tick: Some(ko_tick),
            intro_mode: MatchIntroAnnouncer::FightImmediate,
            ..AnnouncerSpec::default()
        };

        let track = AnnouncerTrack::assemble_with_options(
            &dir,
            &spec,
            MatchKoAnnouncer::FitWindow,
            SHORT_TAIL_FADE_OUT_SAMPLES,
        );
        let expected_sample_frames = usize::try_from(total_frames)? * SAMPLES_PER_TICK;
        assert_eq!(track.total_sample_frames(), expected_sample_frames);

        // Opening audio punch (`fight.wav`) must be active immediately from sample 0 (t = 0.0s).
        let punch_peak = window_peak(track.samples(), 0, 1_200);
        assert!(
            punch_peak > 0.4,
            "FightImmediate must deliver immediate opening audio punch at t=0.0s, peak={punch_peak}"
        );

        // FitWindow in 1.40s tail cannot fit ko (0.76s) + executioner_axe (1.48s), so it plays
        // only `ko.wav` cleanly without slicing the weapon name mid-word:
        // active at ko_tick..ko_tick+0.76s, then silent before track end.
        let ko_start = usize::try_from(ko_tick)? * SAMPLES_PER_TICK;
        let ko_peak = window_peak(track.samples(), ko_start, ko_start + 12_000);
        assert!(ko_peak > 0.4, "expected audible KO cue right at ko_tick");
        let after_ko_peak = window_peak(track.samples(), ko_start + 38_400, expected_sample_frames);
        assert_eq!(
            after_ko_peak, 0.0,
            "FitWindow should not start a 1.48s winner clip that would be sliced off mid-word"
        );
        // Only `fight` + `ko` should be loaded.
        assert_eq!(track.clips_loaded(), 2);

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn raid_spotlight_audio_prioritizes_phase_6e_clips_and_never_speaks_versus_or_raider_on_fallback()
    -> Result<(), Box<dyn std::error::Error>> {
        // 1. Pre-6E voice bank (has boss, versus, and raiders, but no wave_N/final_wave):
        //    must fall back cleanly to `<boss_weapon>.wav` ONLY — never `versus` or any Raider.
        let dir_pre6e = temp_voice_bank_dir("raid_spot_pre6e")?;
        write_test_clip(&dir_pre6e, "executioner_axe", 400, 0.6)?;
        write_test_clip(&dir_pre6e, "versus", 250, 0.6)?;
        write_test_clip(&dir_pre6e, "demon_katana", 350, 0.6)?;
        let expected_boss_frames = (AUDIO_SAMPLE_RATE as usize) * 400 / 1000;

        let measured_pre6e =
            AnnouncerTrack::measure_raid_spotlight_samples(&dir_pre6e, 3, 6, "executioner_axe");
        assert_eq!(
            measured_pre6e, expected_boss_frames,
            "pre-6E fallback must measure ONLY <boss_weapon>.wav (never versus or raider)"
        );
        let track_pre6e =
            AnnouncerTrack::assemble_raid_spotlight(&dir_pre6e, 180, 3, 6, "executioner_axe");
        assert_eq!(
            track_pre6e.clips_loaded(),
            1,
            "pre-6E fallback must load exactly 1 clip (<boss_weapon>.wav)"
        );
        assert_eq!(track_pre6e.active_windows().len(), 1);
        assert_eq!(
            track_pre6e.active_windows()[0],
            (
                INTRO_START_SAMPLES,
                INTRO_START_SAMPLES + expected_boss_frames
            )
        );

        // 2. Full Phase 6E voice bank (`wave_4.wav` + `final_wave.wav` + `boss_raid.wav` present):
        //    non-final W4 on 6-Wave plays `wave_4` ONLY; closing W4 on 4-Wave plays `final_wave` ONLY.
        let dir_6e = temp_voice_bank_dir("raid_spot_6e")?;
        write_test_clip(&dir_6e, "wave_4", 300, 0.6)?;
        write_test_clip(&dir_6e, "final_wave", 360, 0.6)?;
        write_test_clip(&dir_6e, "boss_raid", 350, 0.6)?;
        write_test_clip(&dir_6e, "executioner_axe", 400, 0.6)?;
        write_test_clip(&dir_6e, "versus", 250, 0.6)?;
        write_test_clip(&dir_6e, "demon_katana", 350, 0.6)?;
        let wave4_frames = (AUDIO_SAMPLE_RATE as usize) * 300 / 1000;
        let final_wave_frames = (AUDIO_SAMPLE_RATE as usize) * 360 / 1000;

        assert_eq!(
            AnnouncerTrack::measure_raid_spotlight_samples(&dir_6e, 3, 6, "executioner_axe"),
            wave4_frames,
            "non-final W4 on 6-Wave must select wave_4.wav"
        );
        assert_eq!(
            AnnouncerTrack::assemble_raid_spotlight(&dir_6e, 180, 3, 6, "executioner_axe")
                .clips_loaded(),
            1
        );
        assert_eq!(
            AnnouncerTrack::measure_raid_spotlight_samples(&dir_6e, 3, 4, "executioner_axe"),
            final_wave_frames,
            "final W4 on 4-Wave must select final_wave.wav"
        );
        assert_eq!(
            AnnouncerTrack::assemble_raid_spotlight(&dir_6e, 180, 3, 4, "executioner_axe")
                .clips_loaded(),
            1
        );

        // 3. Partial Phase 6E (`wave_2.wav` only, no `final_wave.wav`): plays `wave_2` cleanly.
        let dir_partial = temp_voice_bank_dir("raid_spot_6e_partial")?;
        write_test_clip(&dir_partial, "wave_2", 280, 0.6)?;
        write_test_clip(&dir_partial, "executioner_axe", 400, 0.6)?;
        write_test_clip(&dir_partial, "versus", 250, 0.6)?;
        let wave2_frames = (AUDIO_SAMPLE_RATE as usize) * 280 / 1000;
        assert_eq!(
            AnnouncerTrack::measure_raid_spotlight_samples(&dir_partial, 1, 2, "executioner_axe"),
            wave2_frames
        );
        assert_eq!(
            AnnouncerTrack::assemble_raid_spotlight(&dir_partial, 180, 1, 2, "executioner_axe")
                .clips_loaded(),
            1
        );

        let _ = fs::remove_dir_all(&dir_pre6e);
        let _ = fs::remove_dir_all(&dir_6e);
        let _ = fs::remove_dir_all(&dir_partial);
        Ok(())
    }
}
