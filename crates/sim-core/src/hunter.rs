//! Headless parallel Seed Hunter with pre-compiled arena/Rhai batching and deterministic scoring.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::SimError;
use crate::prefab::{CompiledArena, validate_match_config};
use crate::schema::MatchConfig;
use crate::script::{CompiledWeaponScript, WeaponScriptEngine};
use crate::snapshot::SimEvent;
use crate::units::{FIXED_DT, sanitize_finite};
use crate::world::SimulationWorld;

/// Default minimum target duel duration in seconds for Shorts Seed Hunter (`25.0 s`).
///
/// Combined with the `3.5 s` announcer post-KO tail (`210` ticks @ 60 FPS), a `25.0..=30.5 s`
/// combat duration yields a `28.5..=34.0 s` final Shorts MP4.
pub const DEFAULT_HUNT_MIN_DURATION_SECS: f32 = 25.0;

/// Default maximum target duel duration in seconds for Shorts Seed Hunter (`30.5 s`).
pub const DEFAULT_HUNT_MAX_DURATION_SECS: f32 = 30.5;

/// Default maximum preferred time to first combat contact in seconds (`1.5 s`) for Shorts hooks.
pub const DEFAULT_MAX_FIRST_CONTACT_SECS: f32 = 1.5;

const fn default_hunt_min_duration_secs() -> f32 {
    DEFAULT_HUNT_MIN_DURATION_SECS
}

const fn default_hunt_max_duration_secs() -> f32 {
    DEFAULT_HUNT_MAX_DURATION_SECS
}

/// Pre-validated arena and pre-compiled Rhai weapon scripts shared across parallel seed runs.
///
/// Compiling once before entering the `rayon` batch loop eliminates per-seed prefab validation
/// and Rhai AST parsing overhead while guaranteeing bit-identical initialization with
/// [`SimulationWorld::try_new`].
pub struct CompiledMatch {
    config: MatchConfig,
    arena: CompiledArena,
    script_engine: Arc<WeaponScriptEngine>,
    compiled_scripts: BTreeMap<String, Arc<CompiledWeaponScript>>,
}

impl CompiledMatch {
    /// Validates `config` and compiles all contestant weapon Rhai scripts once.
    ///
    /// # Errors
    /// Returns [`SimError`] if the arena prefab graph, any contestant configuration, or any
    /// weapon Rhai script fails validation or compilation.
    pub fn try_new(config: &MatchConfig) -> Result<Self, SimError> {
        let arena = validate_match_config(config)?;
        let script_engine = Arc::new(WeaponScriptEngine::new());
        let mut compiled_scripts = BTreeMap::new();

        for contestant in &config.contestants {
            if let Some(source) = &contestant.weapon.script_source {
                let compiled = script_engine.compile(&contestant.weapon.id, source)?;
                compiled_scripts.insert(contestant.id.clone(), Arc::new(compiled));
            }
        }

        Ok(Self {
            config: config.clone(),
            arena,
            script_engine,
            compiled_scripts,
        })
    }

    /// Returns the validated [`MatchConfig`].
    #[must_use]
    pub const fn config(&self) -> &MatchConfig {
        &self.config
    }

    /// Returns the compiled modular [`CompiledArena`].
    #[must_use]
    pub const fn arena(&self) -> &CompiledArena {
        &self.arena
    }

    /// Returns the shared sandboxed [`WeaponScriptEngine`].
    #[must_use]
    pub const fn script_engine(&self) -> &Arc<WeaponScriptEngine> {
        &self.script_engine
    }

    /// Returns the pre-compiled Rhai script for a contestant, if configured.
    #[must_use]
    pub fn script_for_contestant(&self, contestant_id: &str) -> Option<Arc<CompiledWeaponScript>> {
        self.compiled_scripts.get(contestant_id).map(Arc::clone)
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CompiledMatch>();
};

/// Configuration for a parallel headless Seed Hunter batch run.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HuntConfig {
    /// First seed evaluated in the batch (inclusive).
    pub start_seed: u64,
    /// Total number of consecutive seeds to simulate (`>= 1`).
    pub seed_count: u32,
    /// Maximum 60 Hz simulation ticks per seed (`>= 1`).
    pub max_ticks: u64,
    /// Preferred number of top-ranked seeds to display.
    pub top_k: usize,
    /// Preferred minimum duel duration in seconds (`> 0.0`, default `25.0`).
    #[serde(default = "default_hunt_min_duration_secs")]
    pub min_duration_secs: f32,
    /// Preferred maximum duel duration in seconds (`>= min_duration_secs`, default `30.5`).
    #[serde(default = "default_hunt_max_duration_secs")]
    pub max_duration_secs: f32,
}

impl Default for HuntConfig {
    fn default() -> Self {
        Self {
            start_seed: 48_209,
            seed_count: 100,
            max_ticks: 3_600,
            top_k: 5,
            min_duration_secs: DEFAULT_HUNT_MIN_DURATION_SECS,
            max_duration_secs: DEFAULT_HUNT_MAX_DURATION_SECS,
        }
    }
}

impl HuntConfig {
    /// Validates batch bounds, including overflow protection on `start_seed + (seed_count - 1)`
    /// and pacing window bounds (`0.0 < min_duration_secs <= max_duration_secs`).
    ///
    /// # Errors
    /// Returns [`SimError::InvalidHuntConfig`] if `seed_count == 0`, `max_ticks == 0`,
    /// the seed range overflows `u64`, or duration bounds are non-finite / inverted.
    pub fn validate(&self) -> Result<(), SimError> {
        if self.seed_count == 0 {
            return Err(SimError::InvalidHuntConfig {
                field: "seed_count",
                reason: "must be at least 1".to_owned(),
            });
        }
        if self.max_ticks == 0 {
            return Err(SimError::InvalidHuntConfig {
                field: "max_ticks",
                reason: "must be at least 1".to_owned(),
            });
        }
        let max_offset = u64::from(self.seed_count - 1);
        if self.start_seed.checked_add(max_offset).is_none() {
            return Err(SimError::InvalidHuntConfig {
                field: "start_seed",
                reason: format!(
                    "start_seed ({}) + (seed_count - 1) ({max_offset}) overflows u64",
                    self.start_seed
                ),
            });
        }
        if !self.min_duration_secs.is_finite() || self.min_duration_secs <= 0.0 {
            return Err(SimError::InvalidHuntConfig {
                field: "min_duration_secs",
                reason: format!("must be finite and > 0.0, got {}", self.min_duration_secs),
            });
        }
        if !self.max_duration_secs.is_finite() || self.max_duration_secs < self.min_duration_secs {
            return Err(SimError::InvalidHuntConfig {
                field: "max_duration_secs",
                reason: format!(
                    "must be finite and >= min_duration_secs ({}), got {}",
                    self.min_duration_secs, self.max_duration_secs
                ),
            });
        }
        Ok(())
    }
}

/// Deterministic quality classification assigned to a simulated seed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeedClassification {
    /// Dramatic close finish with strong combat action.
    BestDramaClutch,
    /// High-intensity clash with strong parry/impact activity.
    HighAction,
    /// Balanced, decisive duel without extreme closeness or stalemate.
    Solid,
    /// Decisive finish that ended too quickly or with overwhelming HP advantage.
    OneSided,
    /// Timeout, zero-impact duel, or low-action/faulted seed.
    Stale,
}

impl SeedClassification {
    /// Returns the human-readable badge label for CLI tables and UI seed cards.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::BestDramaClutch => "BEST DRAMA / CLUTCH",
            Self::HighAction => "HIGH ACTION",
            Self::Solid => "SOLID",
            Self::OneSided => "ONE-SIDED",
            Self::Stale => "STALE",
        }
    }
}

impl fmt::Display for SeedClassification {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Per-seed telemetry, score, classification, and final state hash emitted by Seed Hunter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeedReport {
    /// Deterministic PRNG seed simulated for this match.
    pub seed: u64,
    /// Winning contestant ID, or `None` if the match reached timeout without a KO.
    pub winner_id: Option<String>,
    /// Tick at which the match finished (or `max_ticks` on timeout).
    pub finished_tick: u64,
    /// Simulated match duration in seconds (`finished_tick * FIXED_DT`).
    pub duration_secs: f32,
    /// Elapsed time in seconds of the first combat contact (`Impact`, `Parry`, or `ProjectileHit`),
    /// or `None` if no combat contact occurred before match end.
    #[serde(default)]
    pub first_contact_secs: Option<f32>,
    /// Longest interval without a combat event, including the tail to match end.
    #[serde(default)]
    pub max_gap_secs: f32,
    /// Winner's remaining HP ratio in `0.0..=1.0` (`0.0` if no winner).
    pub winner_hp_ratio: f32,
    /// Total weapon-vs-weapon parry events during the match.
    pub total_parries: u32,
    /// Total weapon-vs-body impact events during the match.
    pub total_impacts: u32,
    /// Total runner-vs-hazard contact events during the match.
    pub total_hazard_hits: u32,
    /// Total Ultimate Skill activations recorded during the match (`0` when ultimates are OFF).
    #[serde(default)]
    pub ultimate_activations: u32,
    /// Ultimate activations by the left contestant.
    #[serde(default)]
    pub ultimates_left: u32,
    /// Ultimate activations by the right contestant.
    #[serde(default)]
    pub ultimates_right: u32,
    /// Winner absolute remaining HP at match end.
    #[serde(default)]
    pub winner_hp: f32,
    /// Winner maximum HP at match end.
    #[serde(default)]
    pub winner_max_hp: f32,
    /// Whether the winner finished at or below 15 percent HP.
    #[serde(default)]
    pub is_clutch: bool,
    /// Total non-fatal Rhai script warnings or faults recorded during the match.
    pub script_warning_count: u32,
    /// Deterministic Clutch Drama Score in `0.0..=100.0`.
    pub clutch_score: f32,
    /// Assigned drama/pacing classification.
    pub classification: SeedClassification,
    /// Lowercase hex SHA-256 hash of the final [`crate::RenderSnapshot`] at `finished_tick`.
    pub final_state_hash: String,
}

/// Complete, deterministically sorted output of a Seed Hunter batch run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HuntReport {
    /// Arena identifier evaluated across the batch.
    pub arena_id: String,
    /// First seed evaluated in the batch.
    pub start_seed: u64,
    /// Number of consecutive seeds evaluated.
    pub seed_count: u32,
    /// Maximum ticks simulated per seed.
    pub max_ticks: u64,
    /// All seed reports sorted deterministically (best first).
    pub reports: Vec<SeedReport>,
}

impl HuntReport {
    /// Returns a slice of up to `top_k` highest-ranked seed reports.
    #[must_use]
    pub fn top_reports(&self, top_k: usize) -> &[SeedReport] {
        let count = top_k.min(self.reports.len());
        self.reports.get(..count).unwrap_or(&self.reports)
    }
}

/// Pure telemetry inputs used by [`score_and_classify`] to compute `clutch_score` and class.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoreInput {
    /// Whether the match ended with a decisive winner.
    pub has_winner: bool,
    /// Winner remaining HP ratio (`0.0..=1.0`; ignored when `!has_winner`).
    pub winner_hp_ratio: f32,
    /// Simulated duration in seconds.
    pub duration_secs: f32,
    /// Maximum possible duration in seconds for this batch.
    pub max_duration_secs: f32,
    /// Preferred minimum duel duration in seconds (defaults to [`DEFAULT_HUNT_MIN_DURATION_SECS`]).
    pub target_min_duration_secs: f32,
    /// Preferred maximum duel duration in seconds (defaults to [`DEFAULT_HUNT_MAX_DURATION_SECS`]).
    pub target_max_duration_secs: f32,
    /// Elapsed time in seconds of the first combat contact (`Impact`, `Parry`, or `ProjectileHit`).
    pub first_contact_secs: Option<f32>,
    /// Maximum preferred first-contact time in seconds (`Some(1.5)` for Shorts, `None` to disable penalty).
    pub max_first_contact_secs: Option<f32>,
    /// Total weapon-vs-weapon parry events.
    pub total_parries: u32,
    /// Total weapon-vs-body impact events.
    pub total_impacts: u32,
    /// Total Rhai script warnings/faults recorded.
    pub script_warning_count: u32,
    /// Total Ultimate Skill activations recorded during the match.
    pub ultimate_activations: u32,
    /// Whether the match winner activated an Ultimate Skill while at low HP (`<= 45%`).
    pub winner_comeback_ultimate: bool,
}

impl Default for ScoreInput {
    fn default() -> Self {
        Self {
            has_winner: false,
            winner_hp_ratio: 0.0,
            duration_secs: 0.0,
            max_duration_secs: 60.0,
            target_min_duration_secs: DEFAULT_HUNT_MIN_DURATION_SECS,
            target_max_duration_secs: DEFAULT_HUNT_MAX_DURATION_SECS,
            first_contact_secs: None,
            max_first_contact_secs: Some(DEFAULT_MAX_FIRST_CONTACT_SECS),
            total_parries: 0,
            total_impacts: 0,
            script_warning_count: 0,
            ultimate_activations: 0,
            winner_comeback_ultimate: false,
        }
    }
}

/// Computes a finite `clutch_score` in `0.0..=100.0` and deterministic [`SeedClassification`].
#[must_use]
pub fn score_and_classify(input: &ScoreInput) -> (f32, SeedClassification) {
    let hp_ratio = if input.has_winner {
        sanitize_finite(input.winner_hp_ratio, 0.0, 1.0).unwrap_or(0.0)
    } else {
        0.0
    };
    let duration = sanitize_finite(input.duration_secs, 0.0, 10_000.0).unwrap_or(0.0);
    let max_duration = sanitize_finite(input.max_duration_secs, 1.0, 10_000.0).unwrap_or(60.0);
    let raw_target_min = sanitize_finite(input.target_min_duration_secs, 0.5, 10_000.0)
        .unwrap_or(DEFAULT_HUNT_MIN_DURATION_SECS);
    let raw_target_max = sanitize_finite(input.target_max_duration_secs, 0.5, 10_000.0)
        .unwrap_or(DEFAULT_HUNT_MAX_DURATION_SECS);
    let (target_min, target_max) = if raw_target_min <= raw_target_max {
        (raw_target_min, raw_target_max)
    } else {
        (raw_target_max, raw_target_min)
    };

    // 1. Close finish / comeback bonus (0..=40 pts).
    let close_score = if input.has_winner {
        let closeness = (1.0 - (hp_ratio / 0.55).clamp(0.0, 1.0)).clamp(0.0, 1.0);
        40.0 * closeness
    } else {
        0.0
    };

    // 2. Parry & combat intensity (0..=35 pts, capped to avoid overflow).
    let parries_f = f32::from(u16::try_from(input.total_parries.min(12)).unwrap_or(12));
    let impacts_f = f32::from(u16::try_from(input.total_impacts.min(14)).unwrap_or(14));
    let parry_score = 20.0 * (parries_f / 12.0).clamp(0.0, 1.0);
    let impact_score = 15.0 * (impacts_f / 14.0).clamp(0.0, 1.0);

    // 3. Pacing sweet spot (0..=25 pts; Shorts default 25.0..=30.5s, Tournament 35.0..=45.0s).
    let (pacing_score, instant_ko_penalty) = if !input.has_winner {
        (0.0, 0.0)
    } else if duration >= target_min && duration <= target_max {
        let instant_ko = if duration < 5.0 { 10.0 } else { 0.0 };
        (25.0, instant_ko)
    } else if duration < 5.0 {
        (0.0, 10.0)
    } else if duration < target_min {
        if duration < 10.0 {
            (8.0 * ((duration - 5.0) / 5.0), 4.0)
        } else {
            let ramp_span = (target_min - 10.0).max(1.0);
            (
                8.0 + 17.0 * ((duration - 10.0) / ramp_span).clamp(0.0, 1.0),
                0.0,
            )
        }
    } else {
        let tail_span = (max_duration - target_max).max(20.0);
        let tail_frac = ((duration - target_max) / tail_span).clamp(0.0, 1.0);
        (25.0 - 20.0 * tail_frac, 0.0)
    };

    // 4. Bounded comeback ultimate bonus (0..=8 pts; 0 when ultimates are OFF).
    let ultimate_bonus = if !input.has_winner || input.total_impacts == 0 {
        0.0
    } else if input.winner_comeback_ultimate {
        8.0
    } else if input.ultimate_activations > 0 {
        2.0
    } else {
        0.0
    };

    // 5. Fast first-contact penalty for Shorts hook (> 1.5s opening dead-air penalized 8..=20 pts).
    let first_contact_penalty = match (input.first_contact_secs, input.max_first_contact_secs) {
        (Some(fc), Some(limit)) => {
            let sanitized_fc = sanitize_finite(fc, 0.0, 10_000.0).unwrap_or(0.0);
            let sanitized_limit =
                sanitize_finite(limit, 0.0, 10_000.0).unwrap_or(DEFAULT_MAX_FIRST_CONTACT_SECS);
            if sanitized_fc > sanitized_limit {
                let excess = sanitized_fc - sanitized_limit;
                (8.0 + 6.0 * excess).min(20.0)
            } else {
                0.0
            }
        }
        _ => 0.0,
    };

    // 6. Stale and script warning penalties.
    let warnings_f = f32::from(u16::try_from(input.script_warning_count.min(4)).unwrap_or(4));
    let warning_penalty = 15.0 * warnings_f;
    let mut raw_score = close_score + parry_score + impact_score + pacing_score + ultimate_bonus
        - instant_ko_penalty
        - first_contact_penalty
        - warning_penalty;

    if !input.has_winner {
        raw_score = (raw_score - 60.0).min(25.0);
    }
    if input.total_impacts == 0 {
        raw_score = (raw_score - 50.0).min(20.0);
    }

    let clutch_score = sanitize_finite(raw_score, 0.0, 100.0).unwrap_or(0.0);

    let classification =
        if !input.has_winner || input.total_impacts == 0 || input.script_warning_count >= 3 {
            SeedClassification::Stale
        } else if hp_ratio <= 0.25 && clutch_score >= 70.0 {
            SeedClassification::BestDramaClutch
        } else if clutch_score >= 60.0 || (input.total_parries >= 6 && clutch_score >= 50.0) {
            SeedClassification::HighAction
        } else if hp_ratio >= 0.70 || duration < 5.0 {
            SeedClassification::OneSided
        } else if clutch_score < 25.0 {
            SeedClassification::Stale
        } else {
            SeedClassification::Solid
        };

    (clutch_score, classification)
}

/// Evaluates a batch of consecutive seeds in parallel using `rayon` and returns a
/// deterministically sorted [`HuntReport`].
///
/// # Errors
/// Returns [`SimError`] if `hunt` parameters are invalid or `config` fails arena/script
/// validation.
pub fn hunt_seeds(config: &MatchConfig, hunt: &HuntConfig) -> Result<HuntReport, SimError> {
    hunt_seeds_with_progress(config, hunt, |_, _| {})
}

/// Evaluates a batch of consecutive seeds in parallel with a thread-safe progress callback
/// `on_progress(completed_seeds, total_seeds)`.
///
/// # Errors
/// Returns [`SimError`] if `hunt` parameters are invalid or `config` fails arena/script
/// validation.
pub fn hunt_seeds_with_progress<F>(
    config: &MatchConfig,
    hunt: &HuntConfig,
    on_progress: F,
) -> Result<HuntReport, SimError>
where
    F: Fn(usize, usize) + Sync,
{
    hunt.validate()?;
    let compiled = CompiledMatch::try_new(config)?;

    let total = usize::try_from(hunt.seed_count).unwrap_or(usize::MAX);
    let completed = AtomicUsize::new(0);

    let eval_target = SeedEvalTarget {
        min_duration: hunt.min_duration_secs,
        max_duration: hunt.max_duration_secs,
        max_first_contact: Some(DEFAULT_MAX_FIRST_CONTACT_SECS),
    };

    let mut reports: Vec<SeedReport> = (0..hunt.seed_count)
        .into_par_iter()
        .map(|offset| {
            let seed = hunt.start_seed + u64::from(offset);
            let report = evaluate_seed(&compiled, seed, hunt.max_ticks, eval_target)?;
            let done = completed.fetch_add(1, Ordering::Relaxed) + 1;
            on_progress(done, total);
            Ok(report)
        })
        .collect::<Result<Vec<SeedReport>, SimError>>()?;

    sort_reports_deterministically(&mut reports, hunt.min_duration_secs, hunt.max_duration_secs);

    Ok(HuntReport {
        arena_id: compiled.arena().arena_id.clone(),
        start_seed: hunt.start_seed,
        seed_count: hunt.seed_count,
        max_ticks: hunt.max_ticks,
        reports,
    })
}

/// Pacing and first-contact scoring target (all values in seconds) passed to internal single-seed evaluation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SeedEvalTarget {
    /// Preferred minimum duel duration in seconds.
    pub min_duration: f32,
    /// Preferred maximum duel duration in seconds.
    pub max_duration: f32,
    /// Optional first-contact threshold in seconds (`Some(1.5)` for Shorts, `None` for Tournament).
    pub max_first_contact: Option<f32>,
}

/// Extended single-seed evaluation telemetry used internally by the tournament auto-seed hunter.
pub(crate) struct EvaluatedSeed {
    /// Standard Seed Hunter report for this seed.
    pub report: SeedReport,
    /// Deterministic tie-break winner ID if `report.winner_id` is `None` (timeout/draw).
    pub tiebreak_winner_id: String,
    /// Remaining HP ratio (`0.0..=1.0`) of `tiebreak_winner_id`.
    pub tiebreak_winner_hp_ratio: f32,
}

fn evaluate_seed(
    compiled: &CompiledMatch,
    seed: u64,
    max_ticks: u64,
    target: SeedEvalTarget,
) -> Result<SeedReport, SimError> {
    Ok(evaluate_seed_detailed(compiled, seed, max_ticks, target)?.report)
}

#[allow(clippy::too_many_lines)]
pub(crate) fn evaluate_seed_detailed(
    compiled: &CompiledMatch,
    seed: u64,
    max_ticks: u64,
    target: SeedEvalTarget,
) -> Result<EvaluatedSeed, SimError> {
    let mut world = SimulationWorld::from_compiled(compiled, seed)?;
    let mut last_snapshot = world.snapshot();
    let mut script_warning_count: u32 = 0;
    let mut low_hp_ultimate_runners: BTreeSet<String> = BTreeSet::new();
    let mut first_contact_secs: Option<f32> = None;
    let mut combat_ticks: Vec<u64> = Vec::new();
    let mut ultimates_left: u32 = 0;
    let mut ultimates_right: u32 = 0;
    let left_id = compiled
        .config()
        .contestants
        .first()
        .map_or("", |contestant| contestant.id.as_str());
    let right_id = compiled
        .config()
        .contestants
        .get(1)
        .map_or("", |contestant| contestant.id.as_str());

    for _ in 0..max_ticks {
        last_snapshot = world.step_tick();
        let tick_warnings = u32::try_from(last_snapshot.script_warnings.len()).unwrap_or(u32::MAX);
        script_warning_count = script_warning_count.saturating_add(tick_warnings);
        for event in &last_snapshot.events {
            match event {
                SimEvent::Impact { tick, .. }
                | SimEvent::Parry { tick, .. }
                | SimEvent::ProjectileHit { tick, .. }
                | SimEvent::WallSlam { tick, .. }
                | SimEvent::HazardHit { tick, .. } => combat_ticks.push(*tick),
                SimEvent::UltimateActivated { runner_id, .. } => {
                    if runner_id == left_id {
                        ultimates_left = ultimates_left.saturating_add(1);
                    } else if runner_id == right_id {
                        ultimates_right = ultimates_right.saturating_add(1);
                    }
                }
                _ => {}
            }
            if first_contact_secs.is_none()
                && matches!(
                    event,
                    SimEvent::Impact { .. }
                        | SimEvent::Parry { .. }
                        | SimEvent::ProjectileHit { .. }
                        | SimEvent::WallSlam { .. }
                )
            {
                first_contact_secs = sanitize_finite(last_snapshot.elapsed_secs, 0.0, f32::MAX);
            }
            if let SimEvent::UltimateActivated { runner_id, .. } = event
                && let Some(body) = last_snapshot.bodies.iter().find(|b| &b.id == runner_id)
                && body.max_hp > 0.0
                && (body.hp / body.max_hp) <= 0.45
            {
                low_hp_ultimate_runners.insert(runner_id.clone());
            }
        }
        if last_snapshot.stats.is_finished {
            break;
        }
    }

    let winner_id = last_snapshot.stats.winner_id.clone();
    let winner_comeback_ultimate = winner_id
        .as_ref()
        .is_some_and(|winner| low_hp_ultimate_runners.contains(winner));
    let winner_hp_ratio = match &winner_id {
        Some(winner) => last_snapshot
            .bodies
            .iter()
            .find(|body| &body.id == winner)
            .and_then(|body| {
                if body.max_hp > 0.0 {
                    sanitize_finite(body.hp / body.max_hp, 0.0, 1.0)
                } else {
                    Some(0.0)
                }
            })
            .unwrap_or(0.0),
        None => 0.0,
    };
    let (tiebreak_winner_id, tiebreak_winner_hp_ratio) = match &winner_id {
        Some(winner) => (winner.clone(), winner_hp_ratio),
        None => resolve_draw_tiebreak(compiled, &last_snapshot),
    };
    let effective_winner_id = winner_id.as_deref().unwrap_or(tiebreak_winner_id.as_str());
    let (winner_hp, winner_max_hp) = last_snapshot
        .bodies
        .iter()
        .find(|body| body.id == effective_winner_id)
        .map_or((0.0, 0.0), |body| (body.hp.max(0.0), body.max_hp.max(0.0)));
    let effective_winner_hp_ratio = if winner_id.is_some() {
        winner_hp_ratio
    } else {
        tiebreak_winner_hp_ratio
    };

    combat_ticks.sort_unstable();
    combat_ticks.dedup();
    let mut last_combat_tick = 0_u64;
    let mut max_gap_ticks = 0_u64;
    for tick in combat_ticks {
        if tick >= last_combat_tick {
            max_gap_ticks = max_gap_ticks.max(tick - last_combat_tick);
            last_combat_tick = tick;
        }
    }
    let finished_tick = last_snapshot.tick;
    if finished_tick > last_combat_tick {
        max_gap_ticks = max_gap_ticks.max(finished_tick - last_combat_tick);
    }
    #[allow(clippy::cast_precision_loss)]
    let max_gap_secs = (max_gap_ticks as f32) * FIXED_DT;

    let duration_secs = sanitize_finite(last_snapshot.elapsed_secs, 0.0, f32::MAX).unwrap_or(0.0);
    #[allow(clippy::cast_precision_loss)]
    let max_duration_secs = (max_ticks as f32) * FIXED_DT;

    let (clutch_score, classification) = score_and_classify(&ScoreInput {
        has_winner: winner_id.is_some(),
        winner_hp_ratio,
        duration_secs,
        max_duration_secs,
        target_min_duration_secs: target.min_duration,
        target_max_duration_secs: target.max_duration,
        first_contact_secs,
        max_first_contact_secs: target.max_first_contact,
        total_parries: last_snapshot.stats.total_parries,
        total_impacts: last_snapshot.stats.total_impacts,
        script_warning_count,
        ultimate_activations: last_snapshot.stats.total_ultimate_activations,
        winner_comeback_ultimate,
    });

    Ok(EvaluatedSeed {
        report: SeedReport {
            seed,
            winner_id,
            finished_tick,
            duration_secs,
            first_contact_secs,
            max_gap_secs,
            winner_hp_ratio,
            total_parries: last_snapshot.stats.total_parries,
            total_impacts: last_snapshot.stats.total_impacts,
            total_hazard_hits: last_snapshot.stats.total_hazard_hits,
            ultimate_activations: last_snapshot.stats.total_ultimate_activations,
            ultimates_left,
            ultimates_right,
            winner_hp,
            winner_max_hp,
            is_clutch: effective_winner_hp_ratio <= 0.15,
            script_warning_count,
            clutch_score,
            classification,
            final_state_hash: last_snapshot.state_hash_sha256(),
        },
        tiebreak_winner_id,
        tiebreak_winner_hp_ratio,
    })
}

fn resolve_draw_tiebreak(
    compiled: &CompiledMatch,
    last_snapshot: &crate::snapshot::RenderSnapshot,
) -> (String, f32) {
    let mut best: Option<(String, f32, f32, usize)> = None;
    for (order_idx, contestant) in compiled.config().contestants.iter().enumerate() {
        let (hp_ratio, dmg_dealt) = last_snapshot
            .bodies
            .iter()
            .find(|body| body.id == contestant.id)
            .map_or((0.0, 0.0), |body| {
                let ratio = if body.max_hp > 0.0 {
                    sanitize_finite(body.hp / body.max_hp, 0.0, 1.0).unwrap_or(0.0)
                } else {
                    0.0
                };
                let dmg = sanitize_finite(body.damage_dealt, 0.0, f32::MAX).unwrap_or(0.0);
                (ratio, dmg)
            });
        let replace = match &best {
            None => true,
            Some((_, best_ratio, best_dmg, best_idx)) => hp_ratio
                .total_cmp(best_ratio)
                .then_with(|| dmg_dealt.total_cmp(best_dmg))
                .then_with(|| best_idx.cmp(&order_idx))
                .is_gt(),
        };
        if replace {
            best = Some((contestant.id.clone(), hp_ratio, dmg_dealt, order_idx));
        }
    }
    best.map_or_else(
        || {
            let fallback_id = compiled
                .config()
                .contestants
                .first()
                .map_or_else(String::new, |c| c.id.clone());
            (fallback_id, 0.0)
        },
        |(id, ratio, _, _)| (id, ratio),
    )
}

fn sort_reports_deterministically(reports: &mut [SeedReport], min_dur: f32, max_dur: f32) {
    reports.sort_by(|a, b| {
        let a_ideal = (min_dur..=max_dur).contains(&a.duration_secs);
        let b_ideal = (min_dur..=max_dur).contains(&b.duration_secs);
        let a_fast_contact = a
            .first_contact_secs
            .is_some_and(|t| t <= DEFAULT_MAX_FIRST_CONTACT_SECS);
        let b_fast_contact = b
            .first_contact_secs
            .is_some_and(|t| t <= DEFAULT_MAX_FIRST_CONTACT_SECS);
        b.clutch_score
            .total_cmp(&a.clutch_score)
            .then_with(|| b_ideal.cmp(&a_ideal))
            .then_with(|| b_fast_contact.cmp(&a_fast_contact))
            .then_with(|| b.total_parries.cmp(&a.total_parries))
            .then_with(|| a.seed.cmp(&b.seed))
    });
}
