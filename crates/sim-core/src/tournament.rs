//! Deterministic 8-weapon single-elimination tournament schemas, validation, and bracket models.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};

use rayon::prelude::*;
use schemars::{JsonSchema, Schema, schema_for};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::SimError;
use crate::hunter::{CompiledMatch, EvaluatedSeed, SeedEvalTarget, evaluate_seed_detailed};
use crate::prefab::boundary_inner_vertices;
use crate::schema::{ArenaPreset, PhysicsProfile, PrefabKind, UltimateMode, arena_for_preset};
use crate::units::FIXED_DT;
use crate::weapons::{build_duel_match_with_arena, starter_weapon_catalog};

/// Exact number of unique weapon entrants required for a tournament bracket.
pub const TOURNAMENT_ENTRANT_COUNT: usize = 8;

/// Default minimum target duel duration in seconds for tournament auto-seed hunting.
pub const DEFAULT_TOURNAMENT_MIN_DURATION_SECS: f32 = 35.0;

/// Default maximum target duel duration in seconds for tournament auto-seed hunting.
pub const DEFAULT_TOURNAMENT_MAX_DURATION_SECS: f32 = 45.0;

/// Default number of deterministic candidate seeds evaluated per tournament match.
pub const DEFAULT_TOURNAMENT_MAX_ATTEMPTS: u32 = 48;

/// Maximum permitted duration bound for a single tournament match in seconds.
pub const MAX_TOURNAMENT_MATCH_DURATION_SECS: f32 = 90.0;

/// Series format played in the tournament Grand Final.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GrandFinalFormat {
    /// Best-of-3 series (first to 2 wins; stops immediately at 2-0 or 2-1).
    #[default]
    Bo3,
    /// Single decisive match (first to 1 win).
    Bo1,
}

impl GrandFinalFormat {
    /// Returns the number of wins required to claim the championship in the Grand Final.
    #[must_use]
    pub const fn wins_required(self) -> u8 {
        match self {
            Self::Bo3 => 2,
            Self::Bo1 => 1,
        }
    }

    /// Returns the maximum number of games that can be played in the Grand Final.
    #[must_use]
    pub const fn max_games(self) -> u8 {
        match self {
            Self::Bo3 => 3,
            Self::Bo1 => 1,
        }
    }

    /// Returns the canonical lowercase string label (`"bo3"` or `"bo1"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bo3 => "bo3",
            Self::Bo1 => "bo1",
        }
    }
}

impl fmt::Display for GrandFinalFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Optional deterministic auto-seed hunt bounds per tournament match.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SeedHuntParams {
    /// Preferred minimum match duration in seconds (`> 0.0`, default `35.0`).
    #[serde(default = "default_min_duration_secs")]
    pub min_duration_secs: f32,
    /// Preferred maximum match duration in seconds (`>= min_duration_secs`, default `45.0`).
    #[serde(default = "default_max_duration_secs")]
    pub max_duration_secs: f32,
    /// Number of deterministic candidate seeds evaluated per match (`>= 1`, default `48`).
    #[serde(default = "default_max_attempts")]
    pub max_attempts: u32,
}

impl Default for SeedHuntParams {
    fn default() -> Self {
        Self {
            min_duration_secs: DEFAULT_TOURNAMENT_MIN_DURATION_SECS,
            max_duration_secs: DEFAULT_TOURNAMENT_MAX_DURATION_SECS,
            max_attempts: DEFAULT_TOURNAMENT_MAX_ATTEMPTS,
        }
    }
}

const fn default_min_duration_secs() -> f32 {
    DEFAULT_TOURNAMENT_MIN_DURATION_SECS
}

const fn default_max_duration_secs() -> f32 {
    DEFAULT_TOURNAMENT_MAX_DURATION_SECS
}

const fn default_max_attempts() -> u32 {
    DEFAULT_TOURNAMENT_MAX_ATTEMPTS
}

const fn default_ultimates_enabled() -> bool {
    true
}

/// JSON-serializable configuration for an 8-weapon single-elimination tournament.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TournamentConfig {
    /// Human-readable tournament title (e.g., `"Season 1 Championship"`).
    pub title: String,
    /// Root deterministic seed from which every match's candidate seeds are derived.
    pub tournament_seed: u64,
    /// Whether weapon Ultimate Skills are enabled across all tournament matches (default `true`).
    #[serde(default = "default_ultimates_enabled")]
    pub ultimates: bool,
    /// Selects between `Classic` stat-boost ultimates (default) and 8-weapon `Signature` ultimates.
    #[serde(default)]
    pub ultimate_mode: UltimateMode,
    /// Grand Final series format (`"bo3"` or `"bo1"`, default `"bo3"`).
    #[serde(default)]
    pub grand_final_format: GrandFinalFormat,
    /// Deterministic physics tuning profile (defaults to [`PhysicsProfile::Bouncy`]).
    #[serde(default)]
    pub physics: PhysicsProfile,
    /// Canonical arena geometry preset (defaults to [`ArenaPreset::ChamferedSquare`]).
    #[serde(default)]
    pub arena: ArenaPreset,
    /// Exactly 8 unique starter weapon IDs in manual seeding order:
    /// `[QF1_Left, QF1_Right, QF2_Left, QF2_Right, QF3_Left, QF3_Right, QF4_Left, QF4_Right]`.
    pub entrants: Vec<String>,
    /// Deterministic per-match auto-seed hunter parameters.
    #[serde(default)]
    pub seed_hunt: SeedHuntParams,
    /// Optional pinned simulation seed per canonical bracket key (`QF1..QF4`, `SF1`, `SF2`, `GF1`).
    #[serde(default)]
    pub seed_overrides: BTreeMap<String, u64>,
}

impl TournamentConfig {
    /// Validates title, entrant roster uniqueness/membership, and auto-seed hunt bounds.
    ///
    /// # Errors
    /// Returns [`SimError::InvalidTournamentConfig`] or [`SimError::UnknownWeaponId`] if any
    /// constraint is violated.
    pub fn validate(&self) -> Result<(), SimError> {
        if self.title.trim().is_empty() {
            return Err(SimError::InvalidTournamentConfig {
                field: "title",
                reason: "tournament title must not be empty".to_owned(),
            });
        }

        if self.entrants.len() != TOURNAMENT_ENTRANT_COUNT {
            return Err(SimError::InvalidTournamentConfig {
                field: "entrants",
                reason: format!(
                    "expected exactly {TOURNAMENT_ENTRANT_COUNT} unique weapon entrants, got {}",
                    self.entrants.len()
                ),
            });
        }

        let catalog = starter_weapon_catalog();
        let valid_ids: BTreeSet<&str> = catalog.iter().map(|w| w.id.as_str()).collect();
        let available = valid_ids.iter().copied().collect::<Vec<_>>().join(", ");

        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for entrant in &self.entrants {
            if !valid_ids.contains(entrant.as_str()) {
                return Err(SimError::UnknownWeaponId {
                    id: entrant.clone(),
                    available,
                });
            }
            if !seen.insert(entrant.as_str()) {
                return Err(SimError::InvalidTournamentConfig {
                    field: "entrants",
                    reason: format!("duplicate weapon entrant `{entrant}`"),
                });
            }
        }

        validate_seed_hunt(&self.seed_hunt)?;
        for label in self.seed_overrides.keys() {
            if !matches!(
                label.as_str(),
                "QF1" | "QF2" | "QF3" | "QF4" | "SF1" | "SF2" | "GF1"
            ) {
                return Err(SimError::InvalidTournamentConfig {
                    field: "seed_overrides",
                    reason: format!(
                        "unsupported seed override key `{label}`; expected QF1..QF4, SF1, SF2, or GF1"
                    ),
                });
            }
        }
        Ok(())
    }

    /// Computes a deterministic lowercase hex SHA-256 fingerprint of this configuration
    /// for `--resume` consistency checks.
    #[must_use]
    pub fn canonical_hash_sha256(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(b"sim-core:tournament-config:v2\0");
        hash_str(&mut hasher, self.title.trim());
        hasher.update(self.tournament_seed.to_le_bytes());
        hasher.update([u8::from(self.ultimates)]);
        if self.ultimate_mode != UltimateMode::Classic {
            hasher.update(b"ult_mode:");
            hash_str(&mut hasher, self.ultimate_mode.as_str());
        }
        hash_str(&mut hasher, self.grand_final_format.as_str());
        hash_str(&mut hasher, self.physics.as_str());
        hash_arena_preset(&mut hasher, self.arena);
        hasher.update(
            u32::try_from(self.entrants.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        for entrant in &self.entrants {
            hash_str(&mut hasher, entrant);
        }
        hasher.update(canonical_f32_bits(self.seed_hunt.min_duration_secs).to_le_bytes());
        hasher.update(canonical_f32_bits(self.seed_hunt.max_duration_secs).to_le_bytes());
        hasher.update(self.seed_hunt.max_attempts.to_le_bytes());
        hasher.update(
            u32::try_from(self.seed_overrides.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        for (label, seed) in &self.seed_overrides {
            hash_str(&mut hasher, label);
            hasher.update(seed.to_le_bytes());
        }

        let digest = hasher.finalize();
        let mut hex = String::with_capacity(64);
        for byte in digest {
            let _ = write!(&mut hex, "{byte:02x}");
        }
        hex
    }
}

fn validate_seed_hunt(params: &SeedHuntParams) -> Result<(), SimError> {
    if !params.min_duration_secs.is_finite() || params.min_duration_secs <= 0.0 {
        return Err(SimError::InvalidTournamentConfig {
            field: "seed_hunt",
            reason: format!(
                "min_duration_secs must be finite and > 0.0, got {}",
                params.min_duration_secs
            ),
        });
    }
    if !params.max_duration_secs.is_finite()
        || params.max_duration_secs > MAX_TOURNAMENT_MATCH_DURATION_SECS
    {
        return Err(SimError::InvalidTournamentConfig {
            field: "seed_hunt",
            reason: format!(
                "max_duration_secs must be finite and <= {MAX_TOURNAMENT_MATCH_DURATION_SECS}, got {}",
                params.max_duration_secs
            ),
        });
    }
    if params.min_duration_secs > params.max_duration_secs {
        return Err(SimError::InvalidTournamentConfig {
            field: "seed_hunt",
            reason: format!(
                "min_duration_secs ({}) must be <= max_duration_secs ({})",
                params.min_duration_secs, params.max_duration_secs
            ),
        });
    }
    if params.max_attempts == 0 {
        return Err(SimError::InvalidTournamentConfig {
            field: "seed_hunt",
            reason: "max_attempts must be at least 1".to_owned(),
        });
    }
    Ok(())
}

fn hash_arena_preset(hasher: &mut Sha256, preset: ArenaPreset) {
    hash_str(hasher, preset.as_str());
    let arena_cfg = arena_for_preset(preset, true);
    hash_str(hasher, &arena_cfg.id);
    for node in &arena_cfg.nodes {
        let pos = node.anchor_position.unwrap_or([0.0, 0.0]);
        let rot = node.rotation_deg.to_radians();
        if let Some(verts) = boundary_inner_vertices(&node.prefab, pos, rot) {
            hasher.update(u32::try_from(verts.len()).unwrap_or(u32::MAX).to_le_bytes());
            for v in verts {
                hasher.update(canonical_f32_bits(v[0]).to_le_bytes());
                hasher.update(canonical_f32_bits(v[1]).to_le_bytes());
            }
        }
        if matches!(node.prefab, PrefabKind::RotatingIronCog { .. }) {
            hasher.update(b"cog");
        }
    }
}

fn hash_str(hasher: &mut Sha256, value: &str) {
    hasher.update(u64::try_from(value.len()).unwrap_or(u64::MAX).to_le_bytes());
    hasher.update(value.as_bytes());
}

fn canonical_f32_bits(value: f32) -> u32 {
    if value.is_nan() {
        f32::NAN.to_bits()
    } else if value == 0.0 {
        0.0_f32.to_bits()
    } else {
        value.to_bits()
    }
}

/// Round classification within the 8-weapon single-elimination bracket.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum TournamentRound {
    /// Quarterfinal round (`QF1..QF4`).
    Quarterfinal,
    /// Semifinal round (`SF1..SF2`).
    Semifinal,
    /// Grand Final round (`GF` or `GF-G1..GF-G3`).
    GrandFinal,
}

impl TournamentRound {
    /// Returns the deterministic 0-based round index (`0` = QF, `1` = SF, `2` = GF).
    #[must_use]
    pub const fn round_index(self) -> u32 {
        match self {
            Self::Quarterfinal => 0,
            Self::Semifinal => 1,
            Self::GrandFinal => 2,
        }
    }

    /// Returns the voice-bank clip stem corresponding to this round.
    #[must_use]
    pub const fn voice_clip_id(self) -> &'static str {
        match self {
            Self::Quarterfinal => "quarterfinal",
            Self::Semifinal => "semifinal",
            Self::GrandFinal => "grand_final",
        }
    }

    /// Returns the uppercase display label used in scene headers.
    #[must_use]
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::Quarterfinal => "QUARTERFINAL",
            Self::Semifinal => "SEMIFINAL",
            Self::GrandFinal => "GRAND FINAL",
        }
    }
}

/// Complete deterministic record of a single played match inside a tournament bracket.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MatchRecord {
    /// Bracket round containing this match.
    pub round: TournamentRound,
    /// Short canonical match label (e.g., `"QF1"`, `"SF2"`, `"GF-G1"`, `"GF"`).
    pub match_label: String,
    /// West/left contestant weapon ID.
    pub left_id: String,
    /// East/right contestant weapon ID.
    pub right_id: String,
    /// Winning contestant weapon ID.
    pub winner_id: String,
    /// Deterministic simulation seed selected by the auto-seed hunter.
    pub seed: u64,
    /// Simulated match duration in seconds.
    pub duration_secs: f32,
    /// Total weapon-vs-weapon parry events during the match.
    pub parries: u32,
    /// Total weapon-vs-body impact events during the match.
    pub hits: u32,
    /// Total Ultimate Skill activations during the match.
    pub ultimates: u32,
    /// Winner remaining HP percentage in `0.0..=100.0`.
    pub winner_hp_pct: f32,
    /// First combat contact in seconds, if combat contact occurred.
    #[serde(default)]
    pub first_contact_secs: Option<f32>,
    /// Longest combat-free interval in seconds, including the tail to match end.
    #[serde(default)]
    pub max_gap_secs: f32,
    /// Ultimate activations by the left contestant.
    #[serde(default)]
    pub ultimates_left: u32,
    /// Ultimate activations by the right contestant.
    #[serde(default)]
    pub ultimates_right: u32,
    /// Winner's absolute remaining HP at match end.
    #[serde(default)]
    pub winner_hp: f32,
    /// Winner's maximum HP at match end.
    #[serde(default)]
    pub winner_max_hp: f32,
    /// Whether the winner finished at or below 15 percent HP.
    #[serde(default)]
    pub is_clutch: bool,
    /// Running Grand Final BO3 series score `(left_wins, right_wins)` after this game,
    /// or `None` for single-game rounds (`QF`, `SF`, or `BO1` Grand Final).
    pub series_score: Option<(u8, u8)>,
    /// Deterministic Clutch Drama Score (`0.0..=100.0`) of the chosen seed.
    pub clutch_score: f32,
    /// Number of candidate seeds evaluated to pick this match seed.
    pub attempts_evaluated: u32,
    /// Lowercase hex SHA-256 hash of the final [`crate::RenderSnapshot`] for replay verification.
    pub final_state_hash: String,
}

impl MatchRecord {
    /// Returns the losing contestant weapon ID for this match.
    #[must_use]
    pub fn loser_id(&self) -> &str {
        if self.winner_id == self.left_id {
            &self.right_id
        } else {
            &self.left_id
        }
    }
}

/// Aggregate telemetry displayed on the Champion podium and saved in `results.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TournamentStats {
    /// Total number of matches played (`7` for BO1, `8` for BO3 2-0, `9` for BO3 2-1).
    pub total_matches: u32,
    /// Sum of parries across all tournament matches.
    pub total_parries: u32,
    /// Sum of impacts/hits across all tournament matches.
    pub total_hits: u32,
    /// Sum of Ultimate Skill activations across all tournament matches.
    pub total_ultimates: u32,
    /// Duration in seconds of the fastest match in the tournament.
    pub fastest_ko_secs: f32,
    /// Match label of the fastest match (e.g., `"QF2"`).
    pub fastest_ko_match_label: String,
    /// Winner weapon ID of the fastest match.
    pub fastest_ko_winner_id: String,
}

/// Complete resolved tournament bracket, selected seeds, aggregate stats, and champion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TournamentBracket {
    /// Human-readable tournament title.
    pub title: String,
    /// Root deterministic seed used to generate this bracket.
    pub tournament_seed: u64,
    /// Whether Ultimate Skills were enabled across all matches.
    pub ultimates: bool,
    /// Ultimate Skill mode used across all matches (`classic` or `signature`).
    #[serde(default)]
    pub ultimate_mode: UltimateMode,
    /// Grand Final series format (`"bo3"` or `"bo1"`).
    pub grand_final_format: GrandFinalFormat,
    /// Physics tuning profile used for all matches in this bracket.
    #[serde(default)]
    pub physics: PhysicsProfile,
    /// Arena preset used for all matches in this bracket.
    #[serde(default)]
    pub arena: ArenaPreset,
    /// Exact 8 seeded entrant weapon IDs (`[QF1_L, QF1_R, ..., QF4_L, QF4_R]`).
    pub entrants: [String; TOURNAMENT_ENTRANT_COUNT],
    /// Canonical SHA-256 fingerprint of the originating [`TournamentConfig`].
    pub config_hash: String,
    /// Chronologically ordered list of all played matches (`QF1..QF4`, `SF1..SF2`, `GF*`).
    pub matches: Vec<MatchRecord>,
    /// Winning champion weapon ID.
    pub champion_id: String,
    /// Grand Final runner-up weapon ID.
    pub runner_up_id: String,
    /// Final Grand Final BO3 series score `(sf1_winner_wins, sf2_winner_wins)`, or `None` for BO1.
    pub grand_final_score: Option<(u8, u8)>,
    /// Aggregate statistics across all played matches.
    pub stats: TournamentStats,
}

/// Generates the JSON Schema for [`TournamentConfig`].
#[must_use]
pub fn tournament_config_schema() -> Schema {
    schema_for!(TournamentConfig)
}

/// Deterministically derives a candidate simulation seed for a specific tournament slot and attempt.
///
/// Uses domain-separated SHA-256 over `(tournament_seed, round_index, match_index, game_index, attempt)`
/// so seeds across rounds, matches, BO3 games, and attempts have zero correlation and remain
/// bit-identical across platforms and thread schedules.
#[must_use]
pub fn derive_candidate_seed(
    tournament_seed: u64,
    round_index: u32,
    match_index: u32,
    game_index: u32,
    attempt: u32,
) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(b"sim-core:tournament-seed:v1\0");
    hasher.update(tournament_seed.to_le_bytes());
    hasher.update(round_index.to_le_bytes());
    hasher.update(match_index.to_le_bytes());
    hasher.update(game_index.to_le_bytes());
    hasher.update(attempt.to_le_bytes());
    let digest = hasher.finalize();
    let mut bytes = [0_u8; 8];
    if let Some(prefix) = digest.get(..8) {
        bytes.copy_from_slice(prefix);
    }
    u64::from_le_bytes(bytes)
}

/// Runs a complete deterministic 8-weapon single-elimination tournament (with BO3 or BO1 Grand Final)
/// using the parallel headless auto-seed hunter for every match.
///
/// # Errors
/// Returns [`SimError`] if `config` fails validation or any underlying match simulation fails to
/// compile or initialize.
pub fn run_tournament(config: &TournamentConfig) -> Result<TournamentBracket, SimError> {
    run_tournament_with_max_ticks(config, None)
}

/// Runs a complete deterministic tournament with an optional per-match tick cap override
/// (primarily useful for fast smoke tests and regression harnesses).
///
/// # Errors
/// Returns [`SimError`] if `config` fails validation, `max_ticks_override` is `Some(0)`, or any
/// underlying match simulation fails to compile or initialize.
#[allow(clippy::too_many_lines)]
pub fn run_tournament_with_max_ticks(
    config: &TournamentConfig,
    max_ticks_override: Option<u64>,
) -> Result<TournamentBracket, SimError> {
    config.validate()?;
    if let Some(0) = max_ticks_override {
        return Err(SimError::InvalidTournamentConfig {
            field: "max_ticks",
            reason: "max_ticks override must be at least 1".to_owned(),
        });
    }

    let entrants_array: [String; TOURNAMENT_ENTRANT_COUNT] = config
        .entrants
        .clone()
        .try_into()
        .map_err(|_| SimError::InvalidTournamentConfig {
            field: "entrants",
            reason: format!("expected exactly {TOURNAMENT_ENTRANT_COUNT} weapon entrants"),
        })?;

    let mut matches: Vec<MatchRecord> = Vec::with_capacity(9);

    // 1. Quarterfinals (QF1..QF4)
    let mut qf_winners: Vec<String> = Vec::with_capacity(4);
    for qf_idx in 0..4_usize {
        let left_id =
            entrants_array
                .get(qf_idx * 2)
                .ok_or_else(|| SimError::InvalidTournamentConfig {
                    field: "entrants",
                    reason: "missing quarterfinal left entrant".to_owned(),
                })?;
        let right_id = entrants_array.get(qf_idx * 2 + 1).ok_or_else(|| {
            SimError::InvalidTournamentConfig {
                field: "entrants",
                reason: "missing quarterfinal right entrant".to_owned(),
            }
        })?;
        let match_index = u32::try_from(qf_idx).unwrap_or(0);
        let record = hunt_and_play_match(
            config,
            TournamentRound::Quarterfinal,
            match_index,
            0,
            format!("QF{}", qf_idx + 1),
            left_id,
            right_id,
            max_ticks_override,
        )?;
        qf_winners.push(record.winner_id.clone());
        matches.push(record);
    }

    // 2. Semifinals (SF1 = QF1 vs QF2, SF2 = QF3 vs QF4)
    let mut sf_winners: Vec<String> = Vec::with_capacity(2);
    for sf_idx in 0..2_usize {
        let left_id =
            qf_winners
                .get(sf_idx * 2)
                .ok_or_else(|| SimError::InvalidTournamentConfig {
                    field: "entrants",
                    reason: "missing semifinal left finalist".to_owned(),
                })?;
        let right_id =
            qf_winners
                .get(sf_idx * 2 + 1)
                .ok_or_else(|| SimError::InvalidTournamentConfig {
                    field: "entrants",
                    reason: "missing semifinal right finalist".to_owned(),
                })?;
        let match_index = u32::try_from(sf_idx).unwrap_or(0);
        let record = hunt_and_play_match(
            config,
            TournamentRound::Semifinal,
            match_index,
            0,
            format!("SF{}", sf_idx + 1),
            left_id,
            right_id,
            max_ticks_override,
        )?;
        sf_winners.push(record.winner_id.clone());
        matches.push(record);
    }

    // 3. Grand Final (BO3 or BO1)
    let gf_left = sf_winners
        .first()
        .ok_or_else(|| SimError::InvalidTournamentConfig {
            field: "entrants",
            reason: "missing grand final left finalist".to_owned(),
        })?
        .clone();
    let gf_right = sf_winners
        .get(1)
        .ok_or_else(|| SimError::InvalidTournamentConfig {
            field: "entrants",
            reason: "missing grand final right finalist".to_owned(),
        })?
        .clone();

    let wins_needed = config.grand_final_format.wins_required();
    let max_games = config.grand_final_format.max_games();
    let mut left_wins: u8 = 0;
    let mut right_wins: u8 = 0;

    for game_idx in 0..max_games {
        let label = match config.grand_final_format {
            GrandFinalFormat::Bo3 => format!("GF-G{}", game_idx + 1),
            GrandFinalFormat::Bo1 => "GF".to_owned(),
        };
        let mut record = hunt_and_play_match(
            config,
            TournamentRound::GrandFinal,
            0,
            u32::from(game_idx),
            label,
            &gf_left,
            &gf_right,
            max_ticks_override,
        )?;
        if record.winner_id == gf_left {
            left_wins = left_wins.saturating_add(1);
        } else {
            right_wins = right_wins.saturating_add(1);
        }
        if config.grand_final_format == GrandFinalFormat::Bo3 {
            record.series_score = Some((left_wins, right_wins));
        }
        matches.push(record);
        if left_wins >= wins_needed || right_wins >= wins_needed {
            break;
        }
    }

    let (champion_id, runner_up_id) = if left_wins >= right_wins {
        (gf_left, gf_right)
    } else {
        (gf_right, gf_left)
    };
    let grand_final_score = match config.grand_final_format {
        GrandFinalFormat::Bo3 => Some((left_wins, right_wins)),
        GrandFinalFormat::Bo1 => None,
    };
    let stats = compute_tournament_stats(&matches);

    Ok(TournamentBracket {
        title: config.title.trim().to_owned(),
        tournament_seed: config.tournament_seed,
        ultimates: config.ultimates,
        ultimate_mode: config.ultimate_mode,
        grand_final_format: config.grand_final_format,
        physics: config.physics,
        arena: config.arena,
        entrants: entrants_array,
        config_hash: config.canonical_hash_sha256(),
        matches,
        champion_id,
        runner_up_id,
        grand_final_score,
        stats,
    })
}

#[allow(clippy::too_many_arguments)]
fn hunt_and_play_match(
    config: &TournamentConfig,
    round: TournamentRound,
    match_index: u32,
    game_index: u32,
    match_label: String,
    left_id: &str,
    right_id: &str,
    max_ticks_override: Option<u64>,
) -> Result<MatchRecord, SimError> {
    let mut match_cfg = build_duel_match_with_arena(0, left_id, right_id, config.arena)?;
    match_cfg.rules.ultimates_enabled = config.ultimates;
    match_cfg.rules.ultimate_mode = config.ultimate_mode;
    match_cfg.physics = config.physics;
    let compiled = CompiledMatch::try_new(&match_cfg)?;
    let max_ticks =
        max_ticks_override.unwrap_or_else(|| default_max_ticks(match_cfg.max_duration_secs));

    let override_key = canonical_override_label(&match_label);
    let locked_seed = config.seed_overrides.get(override_key).copied();
    let attempts = if locked_seed.is_some() {
        1
    } else {
        config.seed_hunt.max_attempts
    };
    let round_index = round.round_index();
    let min_dur = config.seed_hunt.min_duration_secs;
    let max_dur = config.seed_hunt.max_duration_secs;
    let eval_target = SeedEvalTarget {
        min_duration: min_dur,
        max_duration: max_dur,
        max_first_contact: None,
    };
    let candidate_seeds: Vec<(u32, u64)> = match locked_seed {
        Some(seed) => vec![(0, seed)],
        None => (0..config.seed_hunt.max_attempts)
            .map(|attempt| {
                (
                    attempt,
                    derive_candidate_seed(
                        config.tournament_seed,
                        round_index,
                        match_index,
                        game_index,
                        attempt,
                    ),
                )
            })
            .collect(),
    };
    let mut candidates: Vec<(u32, EvaluatedSeed)> = candidate_seeds
        .into_par_iter()
        .map(|(attempt, seed)| {
            let evaluated = evaluate_seed_detailed(&compiled, seed, max_ticks, eval_target)?;
            Ok((attempt, evaluated))
        })
        .collect::<Result<Vec<(u32, EvaluatedSeed)>, SimError>>()?;

    candidates.sort_by(|(attempt_a, eval_a), (attempt_b, eval_b)| {
        compare_candidates(*attempt_a, eval_a, *attempt_b, eval_b, min_dur, max_dur)
    });

    let (_, best) =
        candidates
            .into_iter()
            .next()
            .ok_or_else(|| SimError::InvalidTournamentConfig {
                field: "seed_hunt",
                reason: "max_attempts must evaluate at least one candidate".to_owned(),
            })?;

    let (winner_id, winner_hp_ratio) = match best.report.winner_id {
        Some(winner) => (winner, best.report.winner_hp_ratio),
        None => (best.tiebreak_winner_id, best.tiebreak_winner_hp_ratio),
    };
    let winner_hp_pct = (winner_hp_ratio * 100.0).clamp(0.0, 100.0);

    Ok(MatchRecord {
        round,
        match_label,
        left_id: left_id.to_owned(),
        right_id: right_id.to_owned(),
        winner_id,
        seed: best.report.seed,
        duration_secs: best.report.duration_secs,
        parries: best.report.total_parries,
        hits: best.report.total_impacts,
        ultimates: best.report.ultimate_activations,
        winner_hp_pct,
        first_contact_secs: best.report.first_contact_secs,
        max_gap_secs: best.report.max_gap_secs,
        ultimates_left: best.report.ultimates_left,
        ultimates_right: best.report.ultimates_right,
        winner_hp: best.report.winner_hp,
        winner_max_hp: best.report.winner_max_hp,
        is_clutch: best.report.is_clutch,
        series_score: None,
        clutch_score: best.report.clutch_score,
        attempts_evaluated: attempts,
        final_state_hash: best.report.final_state_hash,
    })
}

fn canonical_override_label(match_label: &str) -> &str {
    if match_label == "GF" {
        "GF1"
    } else {
        match_label
    }
}

fn candidate_tier(eval: &EvaluatedSeed, min_dur: f32, max_dur: f32) -> u8 {
    if eval.report.winner_id.is_some() {
        u8::from(!(min_dur..=max_dur).contains(&eval.report.duration_secs))
    } else {
        2
    }
}

fn distance_to_window(duration: f32, min_dur: f32, max_dur: f32) -> f32 {
    if duration < min_dur {
        min_dur - duration
    } else if duration > max_dur {
        duration - max_dur
    } else {
        0.0
    }
}

fn compare_candidates(
    attempt_a: u32,
    eval_a: &EvaluatedSeed,
    attempt_b: u32,
    eval_b: &EvaluatedSeed,
    min_dur: f32,
    max_dur: f32,
) -> Ordering {
    let tier_a = candidate_tier(eval_a, min_dur, max_dur);
    let tier_b = candidate_tier(eval_b, min_dur, max_dur);
    tier_a
        .cmp(&tier_b)
        .then_with(|| match tier_a {
            0 => eval_b
                .report
                .clutch_score
                .total_cmp(&eval_a.report.clutch_score)
                .then_with(|| {
                    eval_b
                        .report
                        .total_parries
                        .cmp(&eval_a.report.total_parries)
                }),
            1 => {
                let dist_a = distance_to_window(eval_a.report.duration_secs, min_dur, max_dur);
                let dist_b = distance_to_window(eval_b.report.duration_secs, min_dur, max_dur);
                dist_a
                    .total_cmp(&dist_b)
                    .then_with(|| {
                        eval_b
                            .report
                            .clutch_score
                            .total_cmp(&eval_a.report.clutch_score)
                    })
                    .then_with(|| {
                        eval_b
                            .report
                            .total_parries
                            .cmp(&eval_a.report.total_parries)
                    })
            }
            _ => eval_b
                .report
                .total_impacts
                .cmp(&eval_a.report.total_impacts)
                .then_with(|| {
                    eval_b
                        .report
                        .clutch_score
                        .total_cmp(&eval_a.report.clutch_score)
                }),
        })
        .then_with(|| attempt_a.cmp(&attempt_b))
        .then_with(|| eval_a.report.seed.cmp(&eval_b.report.seed))
}

fn compute_tournament_stats(matches: &[MatchRecord]) -> TournamentStats {
    let mut total_parries: u32 = 0;
    let mut total_hits: u32 = 0;
    let mut total_ultimates: u32 = 0;
    let mut fastest: Option<&MatchRecord> = None;

    for record in matches {
        total_parries = total_parries.saturating_add(record.parries);
        total_hits = total_hits.saturating_add(record.hits);
        total_ultimates = total_ultimates.saturating_add(record.ultimates);
        let is_faster = match fastest {
            None => true,
            Some(prev) => record.duration_secs.total_cmp(&prev.duration_secs).is_lt(),
        };
        if is_faster {
            fastest = Some(record);
        }
    }

    let (fastest_ko_secs, fastest_ko_match_label, fastest_ko_winner_id) = fastest.map_or_else(
        || (0.0, String::new(), String::new()),
        |m| (m.duration_secs, m.match_label.clone(), m.winner_id.clone()),
    );

    TournamentStats {
        total_matches: u32::try_from(matches.len()).unwrap_or(u32::MAX),
        total_parries,
        total_hits,
        total_ultimates,
        fastest_ko_secs,
        fastest_ko_match_label,
        fastest_ko_winner_id,
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn default_max_ticks(max_duration_secs: f32) -> u64 {
    if !max_duration_secs.is_finite() || max_duration_secs <= 0.0 {
        return 5_400;
    }
    let ticks = (max_duration_secs / FIXED_DT).round();
    if !ticks.is_finite() || ticks < 1.0 {
        1
    } else {
        ticks as u64
    }
}
