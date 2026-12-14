//! Deterministic 8-weapon single-elimination tournament schemas, validation, and bracket models.

use std::collections::BTreeSet;
use std::fmt::{self, Write as _};

use schemars::{JsonSchema, Schema, schema_for};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::SimError;
use crate::weapons::starter_weapon_catalog;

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
    /// Grand Final series format (`"bo3"` or `"bo1"`, default `"bo3"`).
    #[serde(default)]
    pub grand_final_format: GrandFinalFormat,
    /// Exactly 8 unique starter weapon IDs in manual seeding order:
    /// `[QF1_Left, QF1_Right, QF2_Left, QF2_Right, QF3_Left, QF3_Right, QF4_Left, QF4_Right]`.
    pub entrants: Vec<String>,
    /// Deterministic per-match auto-seed hunter parameters.
    #[serde(default)]
    pub seed_hunt: SeedHuntParams,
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
        Ok(())
    }

    /// Computes a deterministic lowercase hex SHA-256 fingerprint of this configuration
    /// for `--resume` consistency checks.
    #[must_use]
    pub fn canonical_hash_sha256(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(b"sim-core:tournament-config:v1\0");
        hash_str(&mut hasher, self.title.trim());
        hasher.update(self.tournament_seed.to_le_bytes());
        hasher.update([u8::from(self.ultimates)]);
        hash_str(&mut hasher, self.grand_final_format.as_str());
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

fn hash_str(hasher: &mut Sha256, value: &str) {
    hasher.update(u64::try_from(value.len()).unwrap_or(u64::MAX).to_le_bytes());
    hasher.update(value.as_bytes());
}

fn canonical_f32_bits(value: f32) -> u32 {
    if value == 0.0 { 0.0_f32.to_bits() } else { value.to_bits() }
}

/// Round classification within the 8-weapon single-elimination bracket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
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
    /// Grand Final series format (`"bo3"` or `"bo1"`).
    pub grand_final_format: GrandFinalFormat,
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
