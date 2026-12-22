//! Deterministic, `sim-render`-only climax hitstop timeline expansion & impact feel config.
//!
//! Computes on-screen freeze durations from `sim-core` snapshots without modifying simulation
//! physics, rules, or `final_state_hash`, uniformly across all modes (`1v1`, Tournament, Boss Raid):
//! - `Parry`, `Normal`, `Heavy`, `ProjectileHit`, `WallSlam`, `HazardHit`, `Ultimate`: `0` freeze
//!   frames (`HitstopTier::None`) for fluid 60 FPS motion — impact weight is conveyed through
//!   per-entity local `orb_jitter`, solid ivory hit-flash, directional sparks, and procedural SFX.
//! - `MiniKo` (non-final mid-raid Raider elimination): `4` frames (`~67 ms`) pre-shatter hold
//!   without slow-mo lead-in.
//! - `Ko` (final finishing blow ending the match/wave): `8` frames (`~133 ms`) held *before* the
//!   victim shatters & `"KNOCKOUT!"` enters, preceded by the `3x` cinematic slow-mo lead-in.

use sim_core::{CompiledMatch, MatchConfig, RenderSnapshot, SimEvent, SimulationWorld};

use crate::error::RenderError;
use crate::export::{
    DEFAULT_ANNOUNCER_POST_KO_TICKS, DEFAULT_POST_KO_TICKS, compute_pre_contact_start_tick,
};

/// Minimum impact damage classified as a [`HitstopTier::Heavy`] hit (matches `HEAVY_CRIT_DAMAGE`).
pub const HEAVY_HIT_DAMAGE: f32 = 18.0;
/// Minimum relative fighter speed (`m/s`) at impact classified as [`HitstopTier::Heavy`].
pub const HEAVY_HIT_REL_SPEED: f32 = 22.0;
/// Minimum projectile damage required to trigger a hitstop freeze (keeps rapid chip volleys snappy).
pub const PROJECTILE_HITSTOP_MIN_DAMAGE: f32 = 10.0;
/// Minimum hazard damage required to trigger a short hitstop freeze.
pub const HAZARD_HITSTOP_MIN_DAMAGE: f32 = 8.0;

/// Target perceived freeze frames for a weapon-vs-weapon parry (`0` in smooth 60 FPS standard).
pub const PARRY_HITSTOP_FRAMES: u32 = 0;
/// Target perceived freeze frames for a normal weapon hit (`0` in smooth 60 FPS standard).
pub const NORMAL_HITSTOP_FRAMES: u32 = 0;
/// Target perceived freeze frames for a heavy/Ultimate hit (`0` in smooth 60 FPS standard).
pub const HEAVY_HITSTOP_FRAMES: u32 = 0;
/// Target pre-shatter freeze frames for a mid-raid Raider Mini-KO (`~67 ms` @ 60 FPS).
pub const MINI_KO_HITSTOP_FRAMES: u32 = 4;
/// Target pre-shatter freeze frames for a KO finishing blow (`~133 ms` @ 60 FPS).
pub const KO_HITSTOP_FRAMES: u32 = 8;
/// Number of simulation ticks immediately preceding `ko_sim_tick` eligible for slow-mo lead-in.
pub const KO_SLOWMO_LEAD_TICKS: u64 = 7;
/// Rendered 60 FPS frames per slow-mo lead-in simulation tick (`3` frames = `~0.33x` speed).
pub const KO_SLOWMO_FRAMES_PER_TICK: u32 = 3;
/// Peak subtle camera micro-zoom multiplier reached at the end of the KO slow-mo lead-in.
pub const KO_SLOWMO_PEAK_ZOOM: f32 = 1.025;

/// Centralized, UI-ready impact feel configuration controlling climax hitstop, local orb jitter,
/// and climax-only camera shake/punch uniformly across all modes (`1v1`, Tournament, Boss Raid).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpactFeelConfig {
    /// Pre-shatter hold frames for a non-final mid-raid Raider Mini-KO (`4` frames).
    pub mini_ko_hitstop_frames: u32,
    /// Pre-shatter hold frames for a Final KO finishing blow (`8` frames).
    pub ko_hitstop_frames: u32,
    /// Mini-KO victim micro-jitter amplitude in screen pixels during pre-shatter freeze (`3.0 px`).
    pub mini_ko_jitter_px: f32,
    /// Mini-KO directional camera punch in screen pixels (`4.5 px`).
    pub mini_ko_camera_punch_px: f32,
    /// Mini-KO subtle camera micro-zoom multiplier (`1.012`).
    pub mini_ko_camera_zoom: f32,
    /// Final KO victim micro-jitter amplitude in screen pixels during pre-shatter freeze (`5.0 px`).
    pub ko_jitter_px: f32,
    /// Final KO directional camera punch in screen pixels (`8.0 px`).
    pub ko_camera_punch_px: f32,
    /// Final KO subtle camera micro-zoom multiplier (`1.025`).
    pub ko_camera_zoom: f32,
    /// Global camera shake intensity (`0.0..=1.0`) for `SimEvent::Enraged`.
    pub enrage_camera_shake: f32,
    /// Global camera shake intensity (`0.0..=1.0`) for `HitstopTier::MiniKo`.
    pub mini_ko_camera_shake: f32,
    /// Global camera shake intensity (`0.0..=1.0`) for `HitstopTier::Ko` (Final KO).
    pub ko_camera_shake: f32,
    /// Local world-meter orb jitter amplitude on weapon parries (applied to both orbs).
    pub parry_orb_jitter_m: f32,
    /// Local orb jitter duration in 60 Hz frames for weapon parries.
    pub parry_orb_jitter_frames: u16,
    /// Local world-meter orb jitter amplitude on projectile / hazard hits.
    pub projectile_orb_jitter_m: f32,
    /// Local orb jitter duration in 60 Hz frames for projectile / hazard hits.
    pub projectile_orb_jitter_frames: u16,
    /// Local world-meter orb jitter amplitude on normal melee weapon impacts.
    pub normal_hit_orb_jitter_m: f32,
    /// Local orb jitter duration in 60 Hz frames for normal melee weapon impacts.
    pub normal_hit_orb_jitter_frames: u16,
    /// Local world-meter orb jitter amplitude on heavy impacts, executes, and wall-slams.
    pub heavy_hit_orb_jitter_m: f32,
    /// Local orb jitter duration in 60 Hz frames for heavy impacts and wall-slams.
    pub heavy_hit_orb_jitter_frames: u16,
}

impl ImpactFeelConfig {
    /// Default smooth 60 FPS standard used uniformly across 1v1, Tournament, and Boss Raid.
    pub const SMOOTH_60FPS: Self = Self {
        mini_ko_hitstop_frames: MINI_KO_HITSTOP_FRAMES,
        ko_hitstop_frames: KO_HITSTOP_FRAMES,
        mini_ko_jitter_px: 3.0,
        mini_ko_camera_punch_px: 4.5,
        mini_ko_camera_zoom: 1.012,
        ko_jitter_px: 5.0,
        ko_camera_punch_px: 8.0,
        ko_camera_zoom: KO_SLOWMO_PEAK_ZOOM,
        enrage_camera_shake: 0.65,
        mini_ko_camera_shake: 0.55,
        ko_camera_shake: 1.0,
        parry_orb_jitter_m: 0.050,
        parry_orb_jitter_frames: 4,
        projectile_orb_jitter_m: 0.055,
        projectile_orb_jitter_frames: 4,
        normal_hit_orb_jitter_m: 0.070,
        normal_hit_orb_jitter_frames: 5,
        heavy_hit_orb_jitter_m: 0.115,
        heavy_hit_orb_jitter_frames: 6,
    };

    /// Resolves pre-shatter hold frames for `tier`.
    #[must_use]
    pub const fn target_frames(self, tier: HitstopTier) -> u32 {
        match tier {
            HitstopTier::MiniKo => self.mini_ko_hitstop_frames,
            HitstopTier::Ko => self.ko_hitstop_frames,
            HitstopTier::None | HitstopTier::Parry | HitstopTier::Normal | HitstopTier::Heavy => 0,
        }
    }

    /// Resolves victim hitstop jitter amplitude in screen pixels for `tier`.
    #[must_use]
    pub const fn jitter_amp_px(self, tier: HitstopTier) -> f32 {
        match tier {
            HitstopTier::MiniKo => self.mini_ko_jitter_px,
            HitstopTier::Ko => self.ko_jitter_px,
            HitstopTier::None | HitstopTier::Parry | HitstopTier::Normal | HitstopTier::Heavy => {
                0.0
            }
        }
    }

    /// Resolves directional camera punch magnitude in screen pixels for `tier`.
    #[must_use]
    pub const fn camera_punch_px(self, tier: HitstopTier) -> f32 {
        match tier {
            HitstopTier::MiniKo => self.mini_ko_camera_punch_px,
            HitstopTier::Ko => self.ko_camera_punch_px,
            HitstopTier::None | HitstopTier::Parry | HitstopTier::Normal | HitstopTier::Heavy => {
                0.0
            }
        }
    }

    /// Resolves subtle camera micro-zoom multiplier for `tier`.
    #[must_use]
    pub const fn camera_zoom_mult(self, tier: HitstopTier) -> f32 {
        match tier {
            HitstopTier::MiniKo => self.mini_ko_camera_zoom,
            HitstopTier::Ko => self.ko_camera_zoom,
            HitstopTier::None | HitstopTier::Parry | HitstopTier::Normal | HitstopTier::Heavy => {
                1.0
            }
        }
    }
}

impl Default for ImpactFeelConfig {
    fn default() -> Self {
        Self::SMOOTH_60FPS
    }
}

/// Coalesced impact severity tier for one 60 Hz simulation tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum HitstopTier {
    /// No hitstop triggered on this tick.
    #[default]
    None,
    /// Legacy blade clash tier (`0` freeze frames in smooth 60 FPS standard).
    Parry,
    /// Legacy standard hit tier (`0` freeze frames in smooth 60 FPS standard; retained for audio helpers).
    Normal,
    /// Legacy heavy hit tier (`0` freeze frames in smooth 60 FPS standard; retained for audio helpers).
    Heavy,
    /// Non-final mid-raid Raider elimination (`4` pre-shatter hold frames, no slow-mo lead-in).
    MiniKo,
    /// Finishing blow that ends the match (`8` pre-shatter hold frames).
    Ko,
}

impl HitstopTier {
    /// Target on-screen freeze length in 60 Hz frames.
    #[must_use]
    pub const fn target_frames(self) -> u32 {
        ImpactFeelConfig::SMOOTH_60FPS.target_frames(self)
    }

    /// Number of initial rendered frames the victim flashes solid ivory (`IMPACT_FLASH_IVORY`).
    #[must_use]
    pub const fn solid_flash_frames(self) -> u16 {
        match self {
            Self::None | Self::Parry => 0,
            Self::Normal | Self::MiniKo => 2,
            Self::Heavy | Self::Ko => 3,
        }
    }

    /// Deterministic victim micro-jitter amplitude in screen pixels during climax hitstop.
    #[must_use]
    pub const fn jitter_amp_px(self) -> f32 {
        ImpactFeelConfig::SMOOTH_60FPS.jitter_amp_px(self)
    }

    /// Directional camera punch magnitude in screen pixels along the blow vector.
    #[must_use]
    pub const fn camera_punch_px(self) -> f32 {
        ImpactFeelConfig::SMOOTH_60FPS.camera_punch_px(self)
    }

    /// Subtle camera micro-zoom multiplier (reserved for climax `MiniKo` and `Ko` impacts).
    #[must_use]
    pub const fn camera_zoom_mult(self) -> f32 {
        ImpactFeelConfig::SMOOTH_60FPS.camera_zoom_mult(self)
    }

    /// Returns `true` when this tier represents a damaging hit (`Normal`, `Heavy`, `MiniKo`, or `Ko`).
    #[must_use]
    pub const fn is_hit(self) -> bool {
        matches!(self, Self::Normal | Self::Heavy | Self::MiniKo | Self::Ko)
    }
}

/// Coalesced winning hitstop event selected from a single simulation tick.
#[derive(Debug, Clone, PartialEq)]
pub struct HitstopTrigger {
    /// Winning maximum severity tier (same-tick events never sum).
    pub tier: HitstopTier,
    /// Victim contestant ID to jitter & flash (`None` for neutral weapon parries).
    pub victim_id: Option<String>,
    /// Attacking contestant ID, when applicable.
    pub attacker_id: Option<String>,
    /// Normalized world-space impulse direction (`attacker -> victim`, `+Y` up).
    pub impact_dir: [f32; 2],
    /// World-space contact point in meters.
    pub contact_pos: [f32; 2],
    /// Damage magnitude associated with this trigger (`0.0` for parries).
    pub damage: f32,
}

impl Default for HitstopTrigger {
    fn default() -> Self {
        Self {
            tier: HitstopTier::None,
            victim_id: None,
            attacker_id: None,
            impact_dir: [1.0, 0.0],
            contact_pos: [0.0, 0.0],
            damage: 0.0,
        }
    }
}

/// Lightweight per-tick record retained during Pass 1 to expand the timeline without cloning full snapshots.
#[derive(Debug, Clone)]
pub(crate) struct SimTickRecord {
    pub(crate) sim_index: u64,
    pub(crate) core_hit_stop_ticks: u32,
    pub(crate) trigger: HitstopTrigger,
}

/// Schedule entry mapping one retained simulation tick to its expanded 60 FPS render frames.
#[derive(Debug, Clone, PartialEq)]
pub struct HitstopPlanEntry {
    /// Zero-based simulation step index (`0..sim_total_frames`).
    pub sim_index: u64,
    /// Zero-based output render frame where this tick begins.
    pub start_render_frame: u64,
    /// Number of extra duplicated hold frames inserted for this tick.
    pub extra_holds: u32,
    /// Number of rendered frames emitted for this tick's motion (`1` normally, `3` during slow-mo).
    pub slowmo_frames: u32,
    /// Zero-based frame offset inside the KO slow-mo lead-in sequence (`None` when not slow-mo).
    pub slowmo_frame_offset: Option<u32>,
    /// When `true`, `extra_holds` pre-shatter freeze frames play *before* the Final KO shatter frame.
    pub is_ko_split: bool,
    /// When `true`, `extra_holds` (`4`) pre-shatter freeze frames play *before* a non-final Mini-KO shatter
    /// frame without entering post-KO tail mode or clearing active projectiles.
    pub is_mini_ko_split: bool,
    /// Coalesced hitstop trigger for this tick.
    pub trigger: HitstopTrigger,
}

/// Aggregate hitstop telemetry for a rendered match segment.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HitstopStats {
    /// Count of coalesced `Parry`-tier ticks inside the rendered window.
    pub parry_events: u32,
    /// Count of coalesced `Normal`-tier hit ticks inside the rendered window.
    pub normal_hit_events: u32,
    /// Count of coalesced `Heavy`-tier hit ticks inside the rendered window.
    pub heavy_hit_events: u32,
    /// Count of coalesced `MiniKo`-tier mid-raid elimination ticks inside the rendered window.
    pub mini_ko_events: u32,
    /// Count of coalesced `Ko`-tier ticks inside the rendered window.
    pub ko_events: u32,
    /// Total extra hold frames inserted by hitstop freezes.
    pub extra_freeze_frames: u64,
    /// Sum of `target_frames` across all triggered ticks (including `sim-core`'s built-in pause ticks).
    pub total_effective_freeze_frames: u64,
    /// Number of simulation ticks expanded by the cinematic KO slow-mo lead-in window.
    pub slowmo_lead_ticks: u32,
    /// Total rendered frames inside the cinematic KO slow-mo lead-in (`slowmo_lead_ticks * 3`).
    pub slowmo_frames: u64,
    /// Extra interpolated frames inserted by the KO slow-mo lead-in (`slowmo_frames - slowmo_lead_ticks`).
    pub slowmo_extra_frames: u64,
    /// Output frame count prior to hitstop and slow-mo expansion.
    pub base_output_frames: u64,
    /// Final output frame count after hitstop and slow-mo expansion (drives video, SFX, and announcer length).
    pub expanded_output_frames: u64,
}

/// Deterministic expanded 60 FPS render timeline produced from simulation ticks `start_tick..`.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpandedTimeline {
    /// First simulation tick index included in the rendered output.
    pub start_tick: u64,
    /// Exact total rendered video frames (always `>= 1`).
    pub output_frames: u64,
    /// Output render frame where the KO shatter & `"KNOCKOUT!"` announcer cue fire, if any.
    pub ko_shatter_frame: Option<u64>,
    /// Aggregate hitstop statistics for this timeline.
    pub stats: HitstopStats,
    entries: Vec<HitstopPlanEntry>,
}

impl ExpandedTimeline {
    /// Returns the schedule entry for zero-based simulation index `sim_index`, if inside `start_tick..`.
    #[must_use]
    pub fn entry_for_sim_index(&self, sim_index: u64) -> Option<&HitstopPlanEntry> {
        let offset = usize::try_from(sim_index.checked_sub(self.start_tick)?).ok()?;
        self.entries.get(offset)
    }

    /// Returns all ordered schedule entries covering `start_tick..`.
    #[must_use]
    pub fn entries(&self) -> &[HitstopPlanEntry] {
        &self.entries
    }
}

/// Classifies all discrete events in `snap` and coalesces them to the single strongest [`HitstopTrigger`].
///
/// Under the smooth 60 FPS standard, only eliminations trigger global hitstop freeze frames:
/// - `SimEvent::Eliminated` with `!snap.stats.is_finished` -> [`HitstopTier::MiniKo`] (`4f`)
/// - `SimEvent::Eliminated` with `snap.stats.is_finished` -> [`HitstopTier::Ko`] (`8f`)
///
/// All regular combat events (`Parry`, `Impact`, `ProjectileHit`, `WallSlam`, `HazardHit`,
/// `UltimateActivated`) classify as [`HitstopTier::None`] (`0` freeze frames) and convey impact
/// weight via per-entity local `orb_jitter`, solid ivory flash, particles, and procedural SFX.
#[must_use]
pub fn classify_tick_hitstop(
    prev: Option<&RenderSnapshot>,
    snap: &RenderSnapshot,
) -> HitstopTrigger {
    let mut best = HitstopTrigger::default();
    if snap.events.is_empty() {
        return best;
    }

    for event in &snap.events {
        let SimEvent::Eliminated {
            runner_id,
            killer_id,
            position,
            ..
        } = event
        else {
            continue;
        };

        let matched_impact = find_same_tick_impact_for_victim(&snap.events, runner_id);
        let attacker = killer_id
            .as_deref()
            .or_else(|| matched_impact.map(|(a, _)| a));
        let damage = matched_impact.map_or(0.0, |(_, d)| d);
        let dir = attacker.map_or([1.0, 0.0], |a| direction_between(prev, snap, a, runner_id));
        let tier = if snap.stats.is_finished {
            HitstopTier::Ko
        } else {
            HitstopTier::MiniKo
        };
        let candidate = HitstopTrigger {
            tier,
            victim_id: Some(runner_id.clone()),
            attacker_id: attacker.map(str::to_owned),
            impact_dir: dir,
            contact_pos: *position,
            damage: sanitize_nonneg(damage),
        };

        if candidate.tier > best.tier
            || (candidate.tier == best.tier && candidate.damage > best.damage)
        {
            best = candidate;
        }
    }

    best
}

/// Builds an [`ExpandedTimeline`] from an ordered slice of per-tick snapshots starting at `start_tick`.
#[must_use]
pub fn build_expanded_timeline(
    snapshots: &[RenderSnapshot],
    start_tick: u64,
    ko_tick: Option<u64>,
) -> ExpandedTimeline {
    let mut records = Vec::with_capacity(snapshots.len());
    let mut prev: Option<&RenderSnapshot> = None;
    for (idx, snap) in snapshots.iter().enumerate() {
        records.push(SimTickRecord {
            sim_index: idx as u64,
            core_hit_stop_ticks: snap.hit_stop_ticks,
            trigger: classify_tick_hitstop(prev, snap),
        });
        prev = Some(snap);
    }
    build_expanded_timeline_from_records(&records, start_tick, ko_tick)
}

#[allow(clippy::too_many_lines)]
pub(crate) fn build_expanded_timeline_from_records(
    records: &[SimTickRecord],
    start_tick: u64,
    ko_tick: Option<u64>,
) -> ExpandedTimeline {
    let total_sim = records.len() as u64;
    let clamped_start = start_tick.min(total_sim.saturating_sub(1));
    let start_usize = usize::try_from(clamped_start).unwrap_or(0);
    let slice = records.get(start_usize..).unwrap_or(&[]);

    let mut entries = Vec::with_capacity(slice.len());
    let mut stats = HitstopStats {
        base_output_frames: (slice.len() as u64).max(1),
        ..HitstopStats::default()
    };
    let mut cursor: u64 = 0;
    let mut ko_shatter_frame: Option<u64> = None;

    // Only activate the cinematic KO slow-mo lead-in when `ko_tick` is a true KO elimination
    // inside the retained window (never on timeout draws).
    let slowmo_window: Option<(u64, u64)> = ko_tick.and_then(|ko_idx| {
        let is_real_ko = slice
            .iter()
            .any(|rec| rec.sim_index == ko_idx && rec.trigger.tier == HitstopTier::Ko);
        if !is_real_ko {
            return None;
        }
        let window_start = ko_idx
            .saturating_sub(KO_SLOWMO_LEAD_TICKS)
            .max(clamped_start);
        (window_start < ko_idx).then_some((window_start, ko_idx))
    });
    let mut slowmo_cursor: u32 = 0;

    for rec in slice {
        let tier = rec.trigger.tier;
        let is_ko_split = tier == HitstopTier::Ko;
        let is_mini_ko_split = tier == HitstopTier::MiniKo;
        let target = tier.target_frames();
        let core_hold = if is_ko_split || is_mini_ko_split {
            0
        } else {
            rec.core_hit_stop_ticks
        };
        let extra_holds = target.saturating_sub(core_hold);

        // Expand active, non-hitstop simulation ticks inside the slow-mo lead-in window to 3x
        // interpolated frames. Ticks that carry Parry/Normal/Heavy/MiniKo hitstop or `sim-core` freeze
        // ticks stay at `slowmo_frames = 1` so we never double-expand hitstop + slow-mo.
        let in_slowmo_window =
            slowmo_window.is_some_and(|(s, e)| rec.sim_index >= s && rec.sim_index < e);
        let (slowmo_frames, slowmo_frame_offset) =
            if in_slowmo_window && tier == HitstopTier::None && rec.core_hit_stop_ticks == 0 {
                let offset = slowmo_cursor;
                slowmo_cursor = slowmo_cursor.saturating_add(KO_SLOWMO_FRAMES_PER_TICK);
                stats.slowmo_lead_ticks = stats.slowmo_lead_ticks.saturating_add(1);
                stats.slowmo_frames = stats
                    .slowmo_frames
                    .saturating_add(u64::from(KO_SLOWMO_FRAMES_PER_TICK));
                stats.slowmo_extra_frames = stats
                    .slowmo_extra_frames
                    .saturating_add(u64::from(KO_SLOWMO_FRAMES_PER_TICK.saturating_sub(1)));
                (KO_SLOWMO_FRAMES_PER_TICK, Some(offset))
            } else {
                (1, None)
            };

        match tier {
            HitstopTier::None => {}
            HitstopTier::Parry => stats.parry_events = stats.parry_events.saturating_add(1),
            HitstopTier::Normal => {
                stats.normal_hit_events = stats.normal_hit_events.saturating_add(1);
            }
            HitstopTier::Heavy => {
                stats.heavy_hit_events = stats.heavy_hit_events.saturating_add(1);
            }
            HitstopTier::MiniKo => {
                stats.mini_ko_events = stats.mini_ko_events.saturating_add(1);
            }
            HitstopTier::Ko => stats.ko_events = stats.ko_events.saturating_add(1),
        }
        stats.total_effective_freeze_frames = stats
            .total_effective_freeze_frames
            .saturating_add(u64::from(target));
        stats.extra_freeze_frames = stats
            .extra_freeze_frames
            .saturating_add(u64::from(extra_holds));

        let start_render_frame = cursor;
        if ko_tick == Some(rec.sim_index) {
            ko_shatter_frame = Some(if is_ko_split {
                start_render_frame.saturating_add(u64::from(extra_holds))
            } else {
                start_render_frame
            });
        }

        entries.push(HitstopPlanEntry {
            sim_index: rec.sim_index,
            start_render_frame,
            extra_holds,
            slowmo_frames,
            slowmo_frame_offset,
            is_ko_split,
            is_mini_ko_split,
            trigger: rec.trigger.clone(),
        });
        cursor = cursor
            .saturating_add(u64::from(slowmo_frames))
            .saturating_add(u64::from(extra_holds));
    }

    let output_frames = cursor.max(1);
    stats.expanded_output_frames = output_frames;
    ExpandedTimeline {
        start_tick: clamped_start,
        output_frames,
        ko_shatter_frame,
        stats,
        entries,
    }
}

/// Runs a fast headless simulation pass (no GPU or `FFmpeg`) to compute the bit-identical
/// `final_state_hash` and expanded [`ExpandedTimeline`] for `config` and `seed`.
///
/// # Errors
/// Returns [`RenderError`] if `config` fails compilation or world initialization.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn plan_match_hitstop(
    config: &MatchConfig,
    seed: u64,
    max_ticks: Option<u64>,
    pre_contact_lead_secs: Option<f32>,
    post_ko_secs: Option<f32>,
) -> Result<(String, ExpandedTimeline), RenderError> {
    let compiled = CompiledMatch::try_new(config)?;
    let mut world = SimulationWorld::from_compiled(&compiled, seed)?;
    let limit = max_ticks.unwrap_or_else(|| {
        let secs = if config.max_duration_secs.is_finite() && config.max_duration_secs > 0.0 {
            config.max_duration_secs
        } else {
            60.0
        };
        (secs * 60.0).round().max(1.0) as u64
    });
    let effective_post_ko = post_ko_secs.map_or(DEFAULT_POST_KO_TICKS, |secs| {
        if secs.is_finite() && secs >= 0.0 {
            (f64::from(secs) * 60.0).round() as u64
        } else {
            DEFAULT_ANNOUNCER_POST_KO_TICKS
        }
    });

    let mut records = Vec::new();
    let mut prev = world.snapshot();
    let mut last_combat = prev.clone();
    let mut first_contact: Option<u64> = None;
    let mut ko_tick: Option<u64> = None;
    let mut remaining_tail: Option<u64> = None;
    let mut final_hash: Option<String> = None;

    for sim_index in 0..limit {
        let snap = world.step_tick();
        if first_contact.is_none()
            && snap.events.iter().any(|ev| {
                matches!(
                    ev,
                    SimEvent::Parry { .. }
                        | SimEvent::Impact { .. }
                        | SimEvent::ProjectileHit { .. }
                        | SimEvent::WallSlam { .. }
                )
            })
        {
            first_contact = Some(sim_index);
        }
        if remaining_tail.is_none() {
            last_combat = snap.clone();
        }
        records.push(SimTickRecord {
            sim_index,
            core_hit_stop_ticks: snap.hit_stop_ticks,
            trigger: classify_tick_hitstop(Some(&prev), &snap),
        });
        prev = snap;

        if let Some(ref mut tail) = remaining_tail {
            if *tail == 0 {
                break;
            }
            *tail -= 1;
        } else if prev.stats.is_finished {
            ko_tick = Some(sim_index);
            final_hash = Some(last_combat.state_hash_sha256());
            if effective_post_ko == 0 {
                break;
            }
            remaining_tail = Some(effective_post_ko.saturating_sub(1));
        }
    }

    if let Some(tail_left) = remaining_tail {
        for _ in 0..tail_left {
            let sim_index = records.len() as u64;
            let snap = world.step_tick();
            records.push(SimTickRecord {
                sim_index,
                core_hit_stop_ticks: snap.hit_stop_ticks,
                trigger: classify_tick_hitstop(Some(&prev), &snap),
            });
            prev = snap;
        }
    }

    let hash = final_hash.unwrap_or_else(|| last_combat.state_hash_sha256());
    let start_tick = compute_pre_contact_start_tick(first_contact, pre_contact_lead_secs);
    let timeline = build_expanded_timeline_from_records(&records, start_tick, ko_tick);
    Ok((hash, timeline))
}

fn find_same_tick_impact_for_victim<'a>(
    events: &'a [SimEvent],
    victim_id: &str,
) -> Option<(&'a str, f32)> {
    // Prefer an exact same-tick `Impact` or `WallSlam` whose `defender_id == victim_id`
    // (crucial in multi-fighter Boss Raid ticks where multiple impacts happen simultaneously).
    let mut best: Option<(&'a str, f32)> = None;
    for ev in events {
        let candidate = match ev {
            SimEvent::Impact {
                attacker_id,
                defender_id,
                damage,
                ..
            }
            | SimEvent::WallSlam {
                attacker_id,
                defender_id,
                damage,
                ..
            } if defender_id == victim_id => Some((attacker_id.as_str(), *damage)),
            SimEvent::ProjectileHit {
                owner_id,
                target_id,
                damage,
                ..
            } if target_id == victim_id => Some((owner_id.as_str(), *damage)),
            _ => None,
        };
        if let Some((att, dmg)) = candidate
            && best.is_none_or(|(_, prev_dmg)| dmg > prev_dmg)
        {
            best = Some((att, dmg));
        }
    }
    best.or_else(|| {
        events.iter().find_map(|ev| match ev {
            SimEvent::Impact {
                attacker_id,
                damage,
                ..
            }
            | SimEvent::WallSlam {
                attacker_id,
                damage,
                ..
            } => Some((attacker_id.as_str(), *damage)),
            _ => None,
        })
    })
}

fn find_body<'a>(snap: &'a RenderSnapshot, id: &str) -> Option<&'a sim_core::BodySnapshot> {
    snap.bodies.iter().find(|b| b.id == id)
}

fn direction_between(
    prev: Option<&RenderSnapshot>,
    snap: &RenderSnapshot,
    from_id: &str,
    to_id: &str,
) -> [f32; 2] {
    let pair = prev
        .and_then(|p| Some((find_body(p, from_id)?, find_body(p, to_id)?)))
        .or_else(|| Some((find_body(snap, from_id)?, find_body(snap, to_id)?)));
    let Some((a, b)) = pair else {
        return [1.0, 0.0];
    };
    normalize_or_default([b.position[0] - a.position[0], b.position[1] - a.position[1]])
}

fn normalize_or_default(v: [f32; 2]) -> [f32; 2] {
    let len = v[0].hypot(v[1]);
    if len.is_finite() && len > 1e-4 {
        [v[0] / len, v[1] / len]
    } else {
        [1.0, 0.0]
    }
}

fn sanitize_nonneg(x: f32) -> f32 {
    if x.is_finite() && x > 0.0 { x } else { 0.0 }
}
