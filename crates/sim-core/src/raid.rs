//! Deterministic Champion Boss Raid (1v2 / 1v3 / 1v4) configuration, wave progression,
//! `ResetPerWave` and `Survival` carry-over logic, canonical hashing, and UI-ready runner.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering as AtomicOrdering};

use rayon::prelude::*;
use schemars::{JsonSchema, Schema, schema_for};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::SimError;
use crate::hunter::{
    CompiledMatch, DEFAULT_MAX_FIRST_CONTACT_SECS, ScoreInput, score_and_classify,
};
use crate::prefab::boundary_inner_vertices;
use crate::schema::{
    ArenaPreset, BOSS_TEAM_ID, ContestantConfig, DEFAULT_HP_SIZE_ALPHA, FighterOverride,
    FighterRole, MatchConfig, MatchRules, PhysicsProfile, RAIDER_TEAM_ID, SCHEMA_VERSION,
    UltimateMode, arena_for_raid, arena_for_raid_with_radii, is_exact_f32, is_exact_one,
};
use crate::snapshot::SimEvent;
use crate::tournament::{MAX_TOURNAMENT_MATCH_DURATION_SECS, SeedHuntParams};
use crate::units::FIXED_DT;
use crate::weapons::starter_weapon_catalog;
use crate::world::SimulationWorld;

/// Minimum number of waves permitted in a [`BossRaidConfig`].
pub const MIN_RAID_WAVES: usize = 1;

/// Maximum number of waves permitted in a [`BossRaidConfig`].
pub const MAX_RAID_WAVES: usize = 12;

/// Minimum number of Raiders facing the Boss in a single Raid wave.
pub const MIN_RAIDERS_PER_WAVE: usize = 1;

/// Maximum number of Raiders facing the Boss in a single Raid wave.
pub const MAX_RAIDERS_PER_WAVE: usize = 8;

/// Default minimum target wave duration in seconds for Raid auto-seed hunting.
pub const DEFAULT_RAID_MIN_DURATION_SECS: f32 = 25.0;

/// Default maximum target wave duration in seconds for Raid auto-seed hunting.
pub const DEFAULT_RAID_MAX_DURATION_SECS: f32 = 42.0;

/// Default number of candidate seeds evaluated per Raid wave when no override is pinned.
pub const DEFAULT_RAID_MAX_ATTEMPTS: u32 = 32;

/// Default Giant Boss body size multiplier for Option B Progressive Swarm Raids (`1.45×`).
pub const DEFAULT_BOSS_SIZE_SCALE: f32 = 1.45;

/// Returns the progressive swarm Raider `size_scale` for `raider_count` fighters:
/// - `1` -> `0.95`
/// - `2` -> `0.85` (Option B)
/// - `3` -> `0.82` (Option B)
/// - `4` -> `0.78` (Option B)
/// - `5..=6` -> `0.75`
/// - `7..=8` -> `0.72`
#[must_use]
pub const fn default_raider_size_scale(raider_count: usize) -> f32 {
    match raider_count {
        0..=1 => 0.95,
        2 => 0.85,
        3 => 0.82,
        4 => 0.78,
        5..=6 => 0.75,
        _ => 0.72,
    }
}

/// Builds the canonical Option B Raider [`FighterOverride`] for a squad of `raider_count`:
/// progressive agile body scale (`0.85 / 0.82 / 0.78`) with `hp_size_alpha = 0.0` so every
/// Raider retains its exact Season 2 `base_hp` while receiving size-compensated physics.
#[must_use]
pub fn default_raider_override_for_squad(raider_count: usize) -> FighterOverride {
    FighterOverride {
        size_scale: Some(default_raider_size_scale(raider_count)),
        hp_size_alpha: Some(0.0),
        ..FighterOverride::default()
    }
}

const fn default_true() -> bool {
    true
}

fn default_raid_seed_hunt() -> SeedHuntParams {
    SeedHuntParams {
        min_duration_secs: DEFAULT_RAID_MIN_DURATION_SECS,
        max_duration_secs: DEFAULT_RAID_MAX_DURATION_SECS,
        max_attempts: DEFAULT_RAID_MAX_ATTEMPTS,
    }
}

/// Between-wave Boss HP recovery rule used when [`RaidCarryOverMode::Survival`] is active.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SurvivalHealMode {
    /// Zero recovery between waves; Boss enters the next wave with exact leftover HP.
    #[default]
    None,
    /// Heals a fraction (`0.0..=1.0`) of the Boss's maximum HP, clamped to `max_hp`.
    PctMaxHp {
        /// Fraction of max HP to recover (`0.0..=1.0`).
        pct: f32,
    },
    /// Heals a fraction (`0.0..=1.0`) of the Boss's missing HP (`max_hp - current_hp`).
    PctMissingHp {
        /// Fraction of missing HP to recover (`0.0..=1.0`).
        pct: f32,
    },
}

impl SurvivalHealMode {
    /// Computes the deterministic HP heal amount recovered before entering the next wave.
    #[must_use]
    pub fn compute_heal(self, current_hp: f32, max_hp: f32) -> f32 {
        if !current_hp.is_finite() || !max_hp.is_finite() || max_hp <= 0.0 {
            return 0.0;
        }
        let clamped_cur = current_hp.clamp(0.0, max_hp);
        let missing = (max_hp - clamped_cur).max(0.0);
        match self {
            Self::None => 0.0,
            Self::PctMaxHp { pct } => (max_hp * pct.clamp(0.0, 1.0)).min(missing),
            Self::PctMissingHp { pct } => (missing * pct.clamp(0.0, 1.0)).min(missing),
        }
    }

    fn validate(self) -> Result<(), SimError> {
        match self {
            Self::None => Ok(()),
            Self::PctMaxHp { pct } | Self::PctMissingHp { pct } => {
                if !pct.is_finite() || !(0.0..=1.0).contains(&pct) {
                    return Err(SimError::InvalidRaidConfig {
                        field: "carry_over.heal_mode.pct",
                        reason: format!("pct must be finite and in [0.0, 1.0] (got {pct})"),
                    });
                }
                Ok(())
            }
        }
    }
}

/// Boss progression mode controlling HP and Ultimate Gauge persistence across Raid waves.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum RaidCarryOverMode {
    /// Boss HP and Ultimate Gauge reset cleanly to full on every wave (with per-wave `role_hp_mult`).
    #[default]
    ResetPerWave,
    /// Boss HP (and optionally Ultimate Gauge) carries over across waves with optional recovery.
    Survival {
        /// Recovery rule applied to the Boss between cleared waves.
        heal_mode: SurvivalHealMode,
        /// Whether leftover Boss Ultimate Gauge carries into the next wave (default `false`).
        #[serde(default)]
        carry_ult_gauge: bool,
        /// Whether the gauntlet stops immediately if the Boss is defeated (default `true`).
        #[serde(default = "default_true")]
        stop_on_boss_defeat: bool,
    },
}

impl RaidCarryOverMode {
    /// Returns the locked Season 2 Episode #1 default Survival preset
    /// (`PctMissingHp(0.30)`, `carry_ult_gauge = false`, `stop_on_boss_defeat = true`).
    #[must_use]
    pub const fn season2_survival_default() -> Self {
        Self::Survival {
            heal_mode: SurvivalHealMode::PctMissingHp { pct: 0.30 },
            carry_ult_gauge: false,
            stop_on_boss_defeat: true,
        }
    }
}

/// Single wave blueprint inside a [`BossRaidConfig`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RaidWaveConfig {
    /// Canonical wave label (e.g., `"W1"`, `"W2"`, ..., `"W12"`).
    pub label: String,
    /// `1..=8` starter weapon IDs comprising the Raider Squad for this wave (duplicates allowed).
    pub raider_weapon_ids: Vec<String>,
    /// Optional arena geometry scale factor (`0.8..=2.0`); when omitted, defaults to `1.00` for
    /// `1..=4` Raiders (Option B uniform framing), `1.12` for `5..=6`, and `1.22` for `7..=8`.
    #[serde(default)]
    pub arena_scale: Option<f32>,
    /// Optional per-wave Boss overrides merged on top of [`BossRaidConfig::boss_base_overrides`].
    #[serde(default)]
    pub boss_overrides: Option<FighterOverride>,
    /// Optional per-wave Raider overrides merged on top of [`BossRaidConfig::raider_base_overrides`].
    #[serde(default)]
    pub raider_overrides: Option<FighterOverride>,
    /// Optional UI-ready display label for this wave (falls back to `"Wave {n}"` when omitted).
    #[serde(default)]
    pub wave_label: Option<String>,
    /// Optional `#RRGGBB` squad faction color override for UI/broadcast customization.
    #[serde(default)]
    pub squad_color_override: Option<String>,
}

impl RaidWaveConfig {
    /// Resolves the effective arena scale factor (`1..=4 => 1.00`, `5..=6 => 1.12`, `7..=8 => 1.22`)
    /// when `arena_scale` is not manually overridden.
    #[must_use]
    pub fn effective_arena_scale(&self) -> f32 {
        self.arena_scale
            .unwrap_or(match self.raider_weapon_ids.len() {
                0..=4 => 1.00,
                5..=6 => 1.12,
                _ => 1.22,
            })
    }

    /// Resolves the human-readable display label for this wave, falling back to `"Wave {n}"`.
    #[must_use]
    pub fn display_wave_label(&self, wave_index: usize) -> String {
        if let Some(custom) = self.wave_label.as_deref() {
            let trimmed = custom.trim();
            if !trimmed.is_empty() {
                return trimmed.to_owned();
            }
        }
        format!("Wave {}", wave_index + 1)
    }
}

/// JSON-serializable blueprint for an escalating multi-wave Champion Boss Raid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BossRaidConfig {
    /// Human-readable Boss Raid title (e.g., `"SEASON 2 CHAMPION BOSS RAID: EXECUTIONER AXE"`).
    pub title: String,
    /// Root deterministic seed from which per-wave candidate seeds are derived.
    pub raid_seed: u64,
    /// Starter weapon ID wielded by the Champion Raid Boss.
    pub boss_weapon_id: String,
    /// Base physical/passive/ultimate/enrage overrides applied to the Boss across all waves.
    #[serde(default)]
    pub boss_base_overrides: FighterOverride,
    /// Base overrides applied to every Raider across all waves.
    #[serde(default)]
    pub raider_base_overrides: FighterOverride,
    /// Carry-over progression mode (`ResetPerWave` or `Survival`).
    #[serde(default)]
    pub carry_over: RaidCarryOverMode,
    /// Whether Ultimate Skills are enabled globally for the Raid (default `true`).
    #[serde(default = "default_true")]
    pub ultimates: bool,
    /// Selects between `Classic` stat-boost ultimates (default) and 8-weapon `Signature` ultimates.
    #[serde(default)]
    pub ultimate_mode: UltimateMode,
    /// Deterministic physics profile (defaults to [`PhysicsProfile::Bouncy`]).
    #[serde(default)]
    pub physics: PhysicsProfile,
    /// Canonical arena geometry preset (defaults to [`ArenaPreset::ChamferedSquare`]).
    #[serde(default)]
    pub arena: ArenaPreset,
    /// Ordered escalating wave specifications (`1..=12` waves, each with `1..=8` Raiders).
    pub waves: Vec<RaidWaveConfig>,
    /// Deterministic per-wave auto-seed hunter parameters.
    #[serde(default = "default_raid_seed_hunt")]
    pub seed_hunt: SeedHuntParams,
    /// Optional pinned simulation seeds keyed by wave label (`"W1"`, `"W2"`, ...).
    #[serde(default)]
    pub seed_overrides: BTreeMap<String, u64>,
}

impl BossRaidConfig {
    /// Resolves merged Boss overrides for `wave_index` (base + per-wave overlay).
    #[must_use]
    pub fn effective_boss_overrides_for_wave(&self, wave_index: usize) -> FighterOverride {
        match self
            .waves
            .get(wave_index)
            .and_then(|w| w.boss_overrides.as_ref())
        {
            Some(overlay) => self.boss_base_overrides.merged_with(overlay),
            None => self.boss_base_overrides.clone(),
        }
    }

    /// Resolves merged Raider overrides for `wave_index` (base + per-wave overlay).
    #[must_use]
    pub fn effective_raider_overrides_for_wave(&self, wave_index: usize) -> FighterOverride {
        match self
            .waves
            .get(wave_index)
            .and_then(|w| w.raider_overrides.as_ref())
        {
            Some(overlay) => self.raider_base_overrides.merged_with(overlay),
            None => self.raider_base_overrides.clone(),
        }
    }

    /// Validates all Boss Raid configuration fields, wave labels, weapon membership, arena scales,
    /// overrides, carry-over settings, and `seed_overrides`.
    ///
    /// # Errors
    /// Returns [`SimError::InvalidRaidConfig`], [`SimError::UnknownWeaponId`], or arena validation
    /// errors if any constraint is violated.
    pub fn validate(&self) -> Result<(), SimError> {
        if self.title.trim().is_empty() {
            return Err(SimError::InvalidRaidConfig {
                field: "title",
                reason: "raid title must not be empty".to_owned(),
            });
        }
        if !(MIN_RAID_WAVES..=MAX_RAID_WAVES).contains(&self.waves.len()) {
            return Err(SimError::InvalidRaidConfig {
                field: "waves",
                reason: format!(
                    "expected {MIN_RAID_WAVES}..={MAX_RAID_WAVES} waves, got {}",
                    self.waves.len()
                ),
            });
        }

        if let RaidCarryOverMode::Survival { heal_mode, .. } = self.carry_over {
            heal_mode.validate()?;
        }

        validate_raid_seed_hunt(&self.seed_hunt)?;

        let catalog = starter_weapon_catalog();
        let valid_ids: BTreeSet<&str> = catalog.iter().map(|w| w.id.as_str()).collect();
        let available = valid_ids.iter().copied().collect::<Vec<_>>().join(", ");

        if !valid_ids.contains(self.boss_weapon_id.as_str()) {
            return Err(SimError::UnknownWeaponId {
                id: self.boss_weapon_id.clone(),
                available,
            });
        }

        let mut seen_labels: BTreeSet<&str> = BTreeSet::new();
        for (idx, wave) in self.waves.iter().enumerate() {
            let expected_label = format!("W{}", idx + 1);
            if wave.label.trim().is_empty() {
                return Err(SimError::InvalidRaidConfig {
                    field: "waves.label",
                    reason: format!(
                        "wave {idx} label must not be empty (expected `{expected_label}`)"
                    ),
                });
            }
            if !seen_labels.insert(wave.label.as_str()) {
                return Err(SimError::InvalidRaidConfig {
                    field: "waves.label",
                    reason: format!("duplicate wave label `{}`", wave.label),
                });
            }
            if !(MIN_RAIDERS_PER_WAVE..=MAX_RAIDERS_PER_WAVE)
                .contains(&wave.raider_weapon_ids.len())
            {
                return Err(SimError::InvalidRaidConfig {
                    field: "waves.raider_weapon_ids",
                    reason: format!(
                        "wave `{}` must have {MIN_RAIDERS_PER_WAVE}..={MAX_RAIDERS_PER_WAVE} raiders, got {}",
                        wave.label,
                        wave.raider_weapon_ids.len()
                    ),
                });
            }
            for raider_weapon in &wave.raider_weapon_ids {
                if !valid_ids.contains(raider_weapon.as_str()) {
                    return Err(SimError::UnknownWeaponId {
                        id: raider_weapon.clone(),
                        available: available.clone(),
                    });
                }
            }

            let scale = wave.effective_arena_scale();
            if !scale.is_finite() || !(0.8..=2.0).contains(&scale) {
                return Err(SimError::InvalidRaidConfig {
                    field: "waves.arena_scale",
                    reason: format!(
                        "wave `{}` arena_scale must be finite and in [0.8, 2.0] (got {scale})",
                        wave.label
                    ),
                });
            }
            if let Some(hex) = wave.squad_color_override.as_deref()
                && !is_valid_rrggbb_hex(hex)
            {
                return Err(SimError::InvalidRaidConfig {
                    field: "waves.squad_color_override",
                    reason: format!(
                        "wave `{}` squad_color_override must be `#RRGGBB` hex (got `{hex}`)",
                        wave.label
                    ),
                });
            }

            // Validate full match compilation & arena geometry/pit clearances for each wave.
            let sample_match = build_raid_wave_match(self, idx, 1, None, None)?;
            let _ = crate::prefab::validate_match_config(&sample_match)?;
        }

        for label in self.seed_overrides.keys() {
            if !seen_labels.contains(label.as_str()) {
                return Err(SimError::InvalidRaidConfig {
                    field: "seed_overrides",
                    reason: format!(
                        "unsupported seed override key `{label}`; expected one of the configured wave labels"
                    ),
                });
            }
        }

        Ok(())
    }

    /// Computes a deterministic lowercase 64-character hex SHA-256 fingerprint of this
    /// configuration for `--resume` consistency checks.
    #[must_use]
    pub fn canonical_hash_sha256(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(b"sim-core:boss-raid-config:v1\0");
        hash_str(&mut hasher, self.title.trim());
        hasher.update(self.raid_seed.to_le_bytes());
        hash_str(&mut hasher, &self.boss_weapon_id);
        hash_fighter_override(&mut hasher, &self.boss_base_overrides);
        hash_fighter_override(&mut hasher, &self.raider_base_overrides);
        hash_carry_over(&mut hasher, self.carry_over);
        hasher.update([u8::from(self.ultimates)]);
        if self.ultimate_mode != UltimateMode::Classic {
            hasher.update(b"ult_mode:");
            hash_str(&mut hasher, self.ultimate_mode.as_str());
        }
        hash_str(&mut hasher, self.physics.as_str());
        hash_str(&mut hasher, self.arena.as_str());

        hasher.update(
            u32::try_from(self.waves.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        let boss_base_radius = starter_weapon_catalog()
            .into_iter()
            .find(|w| w.id == self.boss_weapon_id)
            .map_or(0.63, |w| w.body_radius);
        for (idx, wave) in self.waves.iter().enumerate() {
            hash_str(&mut hasher, &wave.label);
            let scale = wave.effective_arena_scale();
            hasher.update(canonical_f32_bits(scale).to_le_bytes());
            hasher.update(
                u32::try_from(wave.raider_weapon_ids.len())
                    .unwrap_or(u32::MAX)
                    .to_le_bytes(),
            );
            for rid in &wave.raider_weapon_ids {
                hash_str(&mut hasher, rid);
            }
            if let Some(wl) = wave.wave_label.as_deref() {
                hasher.update([1]);
                hash_str(&mut hasher, wl.trim());
            }
            if let Some(sc) = wave.squad_color_override.as_deref() {
                hasher.update([2]);
                hash_str(&mut hasher, sc.trim());
            }
            let boss_ov = self.effective_boss_overrides_for_wave(idx);
            let raider_ov = self.effective_raider_overrides_for_wave(idx);
            hash_fighter_override(&mut hasher, &boss_ov);
            hash_fighter_override(&mut hasher, &raider_ov);

            let eff_boss_r = boss_base_radius * boss_ov.effective_size_scale();
            if let Ok(arena_cfg) =
                arena_for_raid(self.arena, scale, wave.raider_weapon_ids.len(), eff_boss_r)
            {
                hash_str(&mut hasher, &arena_cfg.id);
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
                }
            }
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

/// Generates the JSON Schema for [`BossRaidConfig`].
#[must_use]
pub fn boss_raid_config_schema() -> Schema {
    schema_for!(BossRaidConfig)
}

/// Builds a deterministic, validated [`MatchConfig`] for a single Raid wave.
///
/// # Errors
/// Returns [`SimError::InvalidRaidConfig`], [`SimError::UnknownWeaponId`], or
/// [`SimError::InvalidDimensions`] if the wave index, weapon IDs, or arena parameters are invalid.
pub fn build_raid_wave_match(
    config: &BossRaidConfig,
    wave_index: usize,
    seed: u64,
    carried_boss_hp: Option<f32>,
    carried_boss_ult_gauge: Option<f32>,
) -> Result<MatchConfig, SimError> {
    let wave = config
        .waves
        .get(wave_index)
        .ok_or_else(|| SimError::InvalidRaidConfig {
            field: "waves",
            reason: format!("wave_index {wave_index} out of bounds"),
        })?;

    let catalog = starter_weapon_catalog();
    let available = catalog
        .iter()
        .map(|w| w.id.as_str())
        .collect::<Vec<_>>()
        .join(", ");

    let boss_weapon = catalog
        .iter()
        .find(|w| w.id == config.boss_weapon_id)
        .cloned()
        .ok_or_else(|| SimError::UnknownWeaponId {
            id: config.boss_weapon_id.clone(),
            available: available.clone(),
        })?;

    let mut boss_ov = config.effective_boss_overrides_for_wave(wave_index);
    if let Some(hp) = carried_boss_hp {
        boss_ov.initial_hp = Some(hp);
    }
    if let Some(gauge) = carried_boss_ult_gauge {
        boss_ov.initial_ult_gauge = Some(gauge);
    }
    let eff_boss_radius = boss_weapon.body_radius * boss_ov.effective_size_scale();
    let raider_ov = config.effective_raider_overrides_for_wave(wave_index);
    let raider_size_scale = raider_ov.effective_size_scale();
    let mut raider_weapons = Vec::with_capacity(wave.raider_weapon_ids.len());
    let mut max_raider_radius = 0.55_f32 * raider_size_scale;
    for weapon_id in &wave.raider_weapon_ids {
        let weapon = catalog
            .iter()
            .find(|w| w.id == *weapon_id)
            .cloned()
            .ok_or_else(|| SimError::UnknownWeaponId {
                id: weapon_id.clone(),
                available: available.clone(),
            })?;
        max_raider_radius = max_raider_radius.max(weapon.body_radius * raider_size_scale);
        raider_weapons.push(weapon);
    }

    let arena = arena_for_raid_with_radii(
        config.arena,
        wave.effective_arena_scale(),
        wave.raider_weapon_ids.len(),
        eff_boss_radius,
        max_raider_radius,
    )?;

    let mut contestants = Vec::with_capacity(1 + raider_weapons.len());
    contestants.push(ContestantConfig {
        id: format!("boss_{}", boss_weapon.id),
        spawn_node_id: "spawn_boss".to_owned(),
        weapon: boss_weapon,
        ultimate_override: None,
        team_id: Some(BOSS_TEAM_ID),
        role: FighterRole::RaidBoss,
        overrides: (!boss_ov.is_identity()).then_some(boss_ov),
    });

    let mut seen_raider_weapons: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, mut weapon) in raider_weapons.into_iter().enumerate() {
        // Alternate spin direction on duplicate raider weapons so clones clash naturally.
        let count = seen_raider_weapons.entry(weapon.id.clone()).or_insert(0);
        if *count % 2 == 1 {
            weapon.initial_angular_velocity = -weapon.initial_angular_velocity;
        }
        *count += 1;

        contestants.push(ContestantConfig {
            id: format!("raider_{}_{}", idx + 1, weapon.id),
            spawn_node_id: format!("spawn_raider_{idx}"),
            weapon,
            ultimate_override: None,
            team_id: Some(RAIDER_TEAM_ID),
            role: FighterRole::Raider,
            overrides: (!raider_ov.is_identity()).then_some(raider_ov.clone()),
        });
    }

    Ok(MatchConfig {
        schema_version: SCHEMA_VERSION,
        seed,
        max_duration_secs: MAX_TOURNAMENT_MATCH_DURATION_SECS,
        arena,
        contestants,
        rules: MatchRules {
            ultimates_enabled: config.ultimates,
            ultimate_mode: config.ultimate_mode,
        },
        physics: config.physics,
    })
}

/// Computes the expected Boss maximum HP for `wave_index` from base weapon stats and overrides.
#[must_use]
pub fn compute_boss_wave_max_hp(config: &BossRaidConfig, wave_index: usize) -> f32 {
    let base_hp = starter_weapon_catalog()
        .into_iter()
        .find(|w| w.id == config.boss_weapon_id)
        .map_or(200.0, |w| w.base_hp);
    let ov = config.effective_boss_overrides_for_wave(wave_index);
    let s = ov.effective_size_scale();
    let role_hp_mult = ov.role_hp_mult.unwrap_or(1.0);
    if is_exact_one(s) && is_exact_one(role_hp_mult) {
        base_hp
    } else if is_exact_one(s) {
        base_hp * role_hp_mult
    } else {
        let alpha = ov.hp_size_alpha.unwrap_or(DEFAULT_HP_SIZE_ALPHA);
        let scaled = if is_exact_f32(alpha, 0.0) {
            base_hp
        } else {
            base_hp * s.powf(alpha)
        };
        if is_exact_one(role_hp_mult) {
            scaled
        } else {
            scaled * role_hp_mult
        }
    }
}

/// Complete deterministic record of a single resolved Raid wave.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RaidWaveRecord {
    /// Zero-based wave index (`0` = W1).
    pub wave_index: usize,
    /// Canonical wave label (e.g., `"W1"`).
    pub wave_label: String,
    /// Boss contestant ID (`boss_<weapon_id>`).
    pub boss_id: String,
    /// Boss starter weapon ID.
    pub boss_weapon_id: String,
    /// Ordered Raider contestant IDs (`raider_1_<weapon>`, ...).
    pub raider_ids: Vec<String>,
    /// Ordered Raider starter weapon IDs.
    pub raider_weapon_ids: Vec<String>,
    /// Resolved arena geometry scale factor.
    pub arena_scale: f32,
    /// Selected deterministic simulation seed.
    pub seed: u64,
    /// Winning team ID (`Some(0)` = Boss, `Some(1)` = Raiders), or `None` on timeout tie.
    pub winning_team: Option<u8>,
    /// Whether the Boss won this wave (including deterministic tiebreak on timeout).
    pub boss_won: bool,
    /// Winning contestant ID (Boss ID if Boss won; lead surviving Raider if Raiders won).
    pub winner_id: Option<String>,
    /// Boss starting HP at tick 0 of this wave.
    pub boss_hp_start: f32,
    /// Boss remaining HP at the end of this wave (`0.0` if defeated).
    pub boss_hp_end: f32,
    /// Boss maximum HP for this wave.
    pub boss_max_hp: f32,
    /// HP recovered via [`SurvivalHealMode`] immediately prior to this wave (`0.0` for W1 / reset).
    pub boss_hp_healed_before_wave: f32,
    /// Boss Ultimate Gauge at wave end (`0.0..=100.0`).
    pub boss_ult_gauge_end: f32,
    /// Whether Boss Phase 2 / Enrage latched during this wave.
    pub boss_enraged: bool,
    /// Number of Raiders eliminated during this wave.
    pub raiders_eliminated: u32,
    /// Total Raiders in this wave (`2..=4`).
    pub raiders_total: u32,
    /// Number of mid-wave non-final Raider eliminations (Mini-KOs).
    pub mini_kos: u32,
    /// Simulated wave duration in seconds.
    pub duration_secs: f32,
    /// Elapsed seconds to first combat contact (`Impact`, `Parry`, `ProjectileHit`, `WallSlam`).
    pub first_contact_secs: Option<f32>,
    /// Longest combat-free interval in seconds.
    pub max_gap_secs: f32,
    /// Total parry events in this wave.
    pub parries: u32,
    /// Total impact events in this wave.
    pub hits: u32,
    /// Total Boss Ultimate activations in this wave.
    pub boss_ultimates: u32,
    /// Total Raider Ultimate activations across all Raiders in this wave.
    pub raider_ultimates: u32,
    /// Total damage dealt by the Boss in this wave.
    pub boss_damage_dealt: f32,
    /// Deterministic Clutch Drama Score (`0.0..=100.0`).
    pub clutch_score: f32,
    /// Number of candidate seeds evaluated for this wave.
    pub attempts_evaluated: u32,
    /// Lowercase 64-char SHA-256 hash of the final [`crate::RenderSnapshot`].
    pub final_state_hash: String,
}

/// Aggregate telemetry across a completed Boss Raid run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RaidRunStats {
    /// Total waves defined in [`BossRaidConfig::waves`].
    pub waves_configured: u32,
    /// Number of waves actually played (may be `< waves_configured` when Boss falls early).
    pub waves_played: u32,
    /// Number of waves won by the Boss.
    pub waves_won_by_boss: u32,
    /// `true` iff the Boss won every configured wave.
    pub boss_cleared_all: bool,
    /// `true` iff `Survival { stop_on_boss_defeat: true }` halted the run before the final wave.
    pub stopped_early: bool,
    /// Sum of parries across all played waves.
    pub total_parries: u32,
    /// Sum of impacts across all played waves.
    pub total_hits: u32,
    /// Sum of mid-wave Mini-KOs across all played waves.
    pub total_mini_kos: u32,
    /// Sum of Boss Ultimate activations across all played waves.
    pub total_boss_ultimates: u32,
    /// Sum of Raider Ultimate activations across all played waves.
    pub total_raider_ultimates: u32,
    /// Sum of Boss damage dealt across all played waves.
    pub total_boss_damage_dealt: f32,
}

/// Complete resolved Champion Boss Raid output saved to `results.json` and consumed by CLI/UI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BossRaidRun {
    /// Human-readable raid title.
    pub title: String,
    /// Root deterministic seed.
    pub raid_seed: u64,
    /// Boss starter weapon ID.
    pub boss_weapon_id: String,
    /// Carry-over mode used for this run.
    pub carry_over: RaidCarryOverMode,
    /// Whether Ultimate Skills were enabled.
    pub ultimates: bool,
    /// Ultimate Skill mode used for this run (`classic` or `signature`).
    #[serde(default)]
    pub ultimate_mode: UltimateMode,
    /// Physics profile used.
    pub physics: PhysicsProfile,
    /// Arena geometry preset used.
    pub arena: ArenaPreset,
    /// Canonical SHA-256 fingerprint of the originating [`BossRaidConfig`].
    pub config_hash: String,
    /// Ordered played wave records (`W1..`).
    pub waves: Vec<RaidWaveRecord>,
    /// Aggregate Raid statistics.
    pub stats: RaidRunStats,
}

/// Structured live progress event emitted by [`run_boss_raid_with_progress`] for `sim-cli` and `sim-studio`.
#[derive(Debug, Clone, PartialEq)]
pub enum RaidProgressEvent {
    /// Candidate seed hunting started for a wave.
    WaveHuntStarted {
        /// Zero-based wave index.
        wave_index: usize,
        /// Canonical wave label (e.g. `"W1"`).
        wave_label: String,
        /// Total candidate seeds to evaluate (`1` if pinned via `seed_overrides`).
        total_attempts: u32,
    },
    /// Incremental candidate evaluation progress inside a wave.
    WaveHuntProgress {
        /// Zero-based wave index.
        wave_index: usize,
        /// Canonical wave label.
        wave_label: String,
        /// Completed candidate seeds so far.
        completed_attempts: u32,
        /// Total candidate seeds for this wave.
        total_attempts: u32,
    },
    /// Wave simulation resolved with its winning seed and telemetry.
    WaveResolved {
        /// Zero-based wave index.
        wave_index: usize,
        /// Full resolved wave record.
        record: Box<RaidWaveRecord>,
    },
    /// Run was cancelled cooperatively via the caller's [`AtomicBool`].
    Cancelled {
        /// Number of waves completed before cancellation.
        waves_completed: usize,
    },
    /// All scheduled waves finished cleanly.
    RaidComplete {
        /// Number of waves played.
        waves_played: usize,
        /// Whether the Boss cleared every configured wave.
        boss_cleared_all: bool,
    },
}

/// Deterministic candidate seed derivation for a Raid wave attempt (domain-separated SHA-256).
#[must_use]
pub fn derive_raid_candidate_seed(raid_seed: u64, wave_index: usize, attempt: u32) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(b"sim-core:boss-raid-seed:v1\0");
    hasher.update(raid_seed.to_le_bytes());
    hasher.update(u64::try_from(wave_index).unwrap_or(u64::MAX).to_le_bytes());
    hasher.update(attempt.to_le_bytes());
    let digest = hasher.finalize();
    let mut bytes = [0_u8; 8];
    for (dst, src) in bytes.iter_mut().zip(digest.iter()) {
        *dst = *src;
    }
    u64::from_le_bytes(bytes)
}

/// Detailed single-seed evaluation telemetry for a Raid wave (used by hunting and balance audits).
#[derive(Debug, Clone, PartialEq)]
pub struct EvaluatedRaidWave {
    /// Evaluated simulation seed.
    pub seed: u64,
    /// Winning team ID (`Some(0)` = Boss, `Some(1)` = Raiders), or `None` on timeout.
    pub winning_team: Option<u8>,
    /// Whether the Boss won (or won deterministic tiebreak on timeout).
    pub boss_won: bool,
    /// Lead survivor ID (Boss ID if Boss won; lead surviving Raider if Raiders won).
    pub winner_id: Option<String>,
    /// Boss starting HP at tick 0.
    pub boss_hp_start: f32,
    /// Boss ending HP at final tick.
    pub boss_hp_end: f32,
    /// Boss maximum HP.
    pub boss_max_hp: f32,
    /// Boss Ultimate Gauge at final tick.
    pub boss_ult_gauge_end: f32,
    /// Whether Boss Phase 2 / Enrage latched.
    pub boss_enraged: bool,
    /// Number of Raiders eliminated.
    pub raiders_eliminated: u32,
    /// Total Raiders in this wave.
    pub raiders_total: u32,
    /// Number of mid-wave non-final eliminations (Mini-KOs).
    pub mini_kos: u32,
    /// Simulated duration in seconds.
    pub duration_secs: f32,
    /// First combat contact time in seconds.
    pub first_contact_secs: Option<f32>,
    /// Longest combat-free gap in seconds.
    pub max_gap_secs: f32,
    /// Total parry events.
    pub parries: u32,
    /// Total impact events.
    pub hits: u32,
    /// Total Boss Ultimate activations.
    pub boss_ultimates: u32,
    /// Total Raider Ultimate activations.
    pub raider_ultimates: u32,
    /// Total damage dealt by the Boss.
    pub boss_damage_dealt: f32,
    /// Whether any Rhai script fault occurred.
    pub had_script_fault: bool,
    /// Deterministic Clutch Drama Score (`0.0..=100.0`).
    pub clutch_score: f32,
    /// Lowercase SHA-256 digest of the final snapshot.
    pub final_state_hash: String,
}

/// Simulates a single pre-compiled Raid wave seed headlessly and collects complete team telemetry.
///
/// # Errors
/// Returns [`SimError`] if world initialization fails.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn evaluate_raid_wave_seed(
    compiled: &CompiledMatch,
    seed: u64,
    max_ticks: u64,
    min_duration_secs: f32,
    max_duration_secs: f32,
) -> Result<EvaluatedRaidWave, SimError> {
    let mut world = SimulationWorld::from_compiled(compiled, seed)?;
    let initial_snap = world.snapshot();

    let boss_id = initial_snap
        .bodies
        .iter()
        .find(|b| b.role == FighterRole::RaidBoss || b.team_id == Some(BOSS_TEAM_ID))
        .map(|b| b.id.clone())
        .unwrap_or_default();
    let boss_hp_start = initial_snap
        .bodies
        .iter()
        .find(|b| b.id == boss_id)
        .map_or(0.0, |b| b.hp);
    let boss_max_hp = initial_snap
        .bodies
        .iter()
        .find(|b| b.id == boss_id)
        .map_or(1.0, |b| b.max_hp);
    let raiders_total = u32::try_from(
        initial_snap
            .bodies
            .iter()
            .filter(|b| b.id != boss_id)
            .count(),
    )
    .unwrap_or(0);

    let mut script_warning_count: u32 = 0;
    let mut first_contact_tick: Option<u64> = None;
    let mut last_combat_tick: u64 = 0;
    let mut max_gap_ticks: u64 = 0;
    let mut mini_kos: u32 = 0;
    let mut boss_enraged = false;
    let mut boss_comeback_ultimate = false;
    let mut final_snap = initial_snap;

    for _ in 0..max_ticks {
        let snap = world.step_tick();
        if !snap.script_warnings.is_empty() {
            script_warning_count = script_warning_count
                .saturating_add(u32::try_from(snap.script_warnings.len()).unwrap_or(1));
        }
        let mut tick_had_combat = false;
        let mut tick_elims: u32 = 0;
        for ev in &snap.events {
            match ev {
                SimEvent::Impact { tick, .. }
                | SimEvent::Parry { tick, .. }
                | SimEvent::ProjectileHit { tick, .. }
                | SimEvent::WallSlam { tick, .. } => {
                    if first_contact_tick.is_none() {
                        first_contact_tick = Some(*tick);
                    }
                    tick_had_combat = true;
                }
                SimEvent::Eliminated { .. } => {
                    tick_elims = tick_elims.saturating_add(1);
                }
                SimEvent::UltimateActivated { runner_id, .. } if *runner_id == boss_id => {
                    if snap
                        .bodies
                        .iter()
                        .find(|b| b.id == boss_id)
                        .is_some_and(|b| b.max_hp > 0.0 && (b.hp / b.max_hp) <= 0.45)
                    {
                        boss_comeback_ultimate = true;
                    }
                }
                SimEvent::Enraged { runner_id, .. } if *runner_id == boss_id => {
                    boss_enraged = true;
                }
                _ => {}
            }
        }
        if tick_had_combat {
            max_gap_ticks = max_gap_ticks.max(snap.tick.saturating_sub(last_combat_tick));
            last_combat_tick = snap.tick;
        }
        if !snap.stats.is_finished {
            mini_kos = mini_kos.saturating_add(tick_elims);
        }
        let finished = snap.stats.is_finished;
        final_snap = snap;
        if finished {
            break;
        }
    }

    max_gap_ticks = max_gap_ticks.max(final_snap.tick.saturating_sub(last_combat_tick));
    let duration_secs = (final_snap.tick as f32) * FIXED_DT;
    let first_contact_secs = first_contact_tick.map(|t| (t as f32) * FIXED_DT);
    let max_gap_secs = (max_gap_ticks as f32) * FIXED_DT;

    let boss_body = final_snap.bodies.iter().find(|b| b.id == boss_id);
    let boss_hp_end = boss_body.map_or(0.0, |b| b.hp);
    let boss_ult_gauge_end = boss_body.map_or(0.0, |b| b.ultimate_gauge);
    let boss_damage_dealt = boss_body.map_or(0.0, |b| b.damage_dealt);
    if boss_body.is_some_and(|b| b.enraged) {
        boss_enraged = true;
    }

    let raiders_eliminated = u32::try_from(
        final_snap
            .bodies
            .iter()
            .filter(|b| b.id != boss_id && b.eliminated)
            .count(),
    )
    .unwrap_or(0);

    let boss_ultimates = final_snap
        .stats
        .ultimate_activations_by_runner
        .get(&boss_id)
        .copied()
        .unwrap_or(0);
    let raider_ultimates = final_snap
        .stats
        .total_ultimate_activations
        .saturating_sub(boss_ultimates);

    let winning_team = final_snap.stats.winning_team;
    let boss_won = match winning_team {
        Some(BOSS_TEAM_ID) => true,
        Some(_) => false,
        None => {
            // Deterministic timeout tiebreak: Boss HP ratio vs Raider team aggregate HP ratio.
            let boss_ratio = if boss_max_hp > 0.0 {
                (boss_hp_end / boss_max_hp).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let (raider_hp_sum, raider_max_sum, raider_dmg_sum) = final_snap
                .bodies
                .iter()
                .filter(|b| b.id != boss_id)
                .fold((0.0_f32, 0.0_f32, 0.0_f32), |(hp, max, dmg), b| {
                    (hp + b.hp, max + b.max_hp, dmg + b.damage_dealt)
                });
            let raider_ratio = if raider_max_sum > 0.0 {
                (raider_hp_sum / raider_max_sum).clamp(0.0, 1.0)
            } else {
                0.0
            };
            match boss_ratio.total_cmp(&raider_ratio) {
                Ordering::Greater => true,
                Ordering::Less => false,
                Ordering::Equal => boss_damage_dealt >= raider_dmg_sum,
            }
        }
    };

    let winner_hp_ratio = if boss_won {
        if boss_max_hp > 0.0 {
            (boss_hp_end / boss_max_hp).clamp(0.0, 1.0)
        } else {
            0.0
        }
    } else {
        let (hp_sum, max_sum) = final_snap
            .bodies
            .iter()
            .filter(|b| b.id != boss_id)
            .fold((0.0_f32, 0.0_f32), |(hp, max), b| {
                (hp + b.hp, max + b.max_hp)
            });
        if max_sum > 0.0 {
            (hp_sum / max_sum).clamp(0.0, 1.0)
        } else {
            0.0
        }
    };

    let (clutch_score, _) = score_and_classify(&ScoreInput {
        has_winner: winning_team.is_some(),
        winner_hp_ratio,
        duration_secs,
        max_duration_secs: (max_ticks as f32) * FIXED_DT,
        target_min_duration_secs: min_duration_secs,
        target_max_duration_secs: max_duration_secs,
        first_contact_secs,
        max_first_contact_secs: Some(DEFAULT_MAX_FIRST_CONTACT_SECS),
        total_parries: final_snap.stats.total_parries,
        total_impacts: final_snap.stats.total_impacts,
        script_warning_count,
        ultimate_activations: final_snap.stats.total_ultimate_activations,
        winner_comeback_ultimate: boss_won && boss_comeback_ultimate,
    });

    Ok(EvaluatedRaidWave {
        seed,
        winning_team,
        boss_won,
        winner_id: final_snap.stats.winner_id.clone(),
        boss_hp_start,
        boss_hp_end,
        boss_max_hp,
        boss_ult_gauge_end,
        boss_enraged,
        raiders_eliminated,
        raiders_total,
        mini_kos,
        duration_secs,
        first_contact_secs,
        max_gap_secs,
        parries: final_snap.stats.total_parries,
        hits: final_snap.stats.total_impacts,
        boss_ultimates,
        raider_ultimates,
        boss_damage_dealt,
        had_script_fault: script_warning_count > 0,
        clutch_score,
        final_state_hash: final_snap.state_hash_sha256(),
    })
}

/// Runs a complete Champion Boss Raid using the default match duration cap (`90 s`).
///
/// # Errors
/// Returns [`SimError`] if configuration validation or simulation fails.
pub fn run_boss_raid(config: &BossRaidConfig) -> Result<BossRaidRun, SimError> {
    run_boss_raid_with_max_ticks(config, None)
}

/// Runs a complete Champion Boss Raid with an optional `max_ticks_override`.
///
/// # Errors
/// Returns [`SimError`] if configuration validation or simulation fails.
pub fn run_boss_raid_with_max_ticks(
    config: &BossRaidConfig,
    max_ticks_override: Option<u64>,
) -> Result<BossRaidRun, SimError> {
    run_boss_raid_with_progress(config, max_ticks_override, None, |_| {})
}

/// Runs a complete Champion Boss Raid with live structured progress callbacks and cooperative
/// cancellation (shared by `sim-cli raid` and future `sim-studio` Dioxus UI).
///
/// # Errors
/// Returns [`SimError`] if configuration validation, simulation, or cancellation aborts the run.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]
pub fn run_boss_raid_with_progress<F>(
    config: &BossRaidConfig,
    max_ticks_override: Option<u64>,
    cancel: Option<&AtomicBool>,
    on_progress: F,
) -> Result<BossRaidRun, SimError>
where
    F: Fn(RaidProgressEvent) + Sync,
{
    config.validate()?;
    let config_hash = config.canonical_hash_sha256();
    let max_ticks = max_ticks_override
        .unwrap_or_else(|| ((MAX_TOURNAMENT_MATCH_DURATION_SECS / FIXED_DT).round() as u64).max(1));

    let mut records: Vec<RaidWaveRecord> = Vec::with_capacity(config.waves.len());
    let mut carried_boss_hp: Option<f32> = None;
    let mut carried_boss_ult: Option<f32> = None;
    let mut healed_before_wave: f32 = 0.0;
    let mut stopped_early = false;

    for (wave_idx, wave) in config.waves.iter().enumerate() {
        if cancel.is_some_and(|flag| flag.load(AtomicOrdering::Relaxed)) {
            on_progress(RaidProgressEvent::Cancelled {
                waves_completed: records.len(),
            });
            return Err(SimError::InvalidRaidConfig {
                field: "cancel",
                reason: "boss raid run cancelled".to_owned(),
            });
        }

        let match_cfg =
            build_raid_wave_match(config, wave_idx, 0, carried_boss_hp, carried_boss_ult)?;
        let boss_id = match_cfg
            .contestants
            .first()
            .map(|c| c.id.clone())
            .unwrap_or_default();
        let raider_ids: Vec<String> = match_cfg
            .contestants
            .iter()
            .skip(1)
            .map(|c| c.id.clone())
            .collect();
        let compiled = CompiledMatch::try_new(&match_cfg)?;

        let pinned_seed = config.seed_overrides.get(&wave.label).copied();
        let candidate_seeds: Vec<(u32, u64)> = if let Some(seed) = pinned_seed {
            vec![(0, seed)]
        } else {
            (0..config.seed_hunt.max_attempts)
                .map(|attempt| {
                    (
                        attempt,
                        derive_raid_candidate_seed(config.raid_seed, wave_idx, attempt),
                    )
                })
                .collect()
        };
        let total_attempts = u32::try_from(candidate_seeds.len()).unwrap_or(1);

        on_progress(RaidProgressEvent::WaveHuntStarted {
            wave_index: wave_idx,
            wave_label: wave.label.clone(),
            total_attempts,
        });

        let completed_counter = AtomicU32::new(0);
        let evaluated_res: Result<Vec<(u32, EvaluatedRaidWave)>, SimError> = candidate_seeds
            .into_par_iter()
            .map(|(attempt, seed)| {
                if cancel.is_some_and(|flag| flag.load(AtomicOrdering::Relaxed)) {
                    return Err(SimError::InvalidRaidConfig {
                        field: "cancel",
                        reason: "boss raid run cancelled".to_owned(),
                    });
                }
                let eval = evaluate_raid_wave_seed(
                    &compiled,
                    seed,
                    max_ticks,
                    config.seed_hunt.min_duration_secs,
                    config.seed_hunt.max_duration_secs,
                )?;
                let done = completed_counter.fetch_add(1, AtomicOrdering::Relaxed) + 1;
                on_progress(RaidProgressEvent::WaveHuntProgress {
                    wave_index: wave_idx,
                    wave_label: wave.label.clone(),
                    completed_attempts: done,
                    total_attempts,
                });
                Ok((attempt, eval))
            })
            .collect();

        let mut evaluated = match evaluated_res {
            Ok(list) => list,
            Err(err) => {
                if cancel.is_some_and(|flag| flag.load(AtomicOrdering::Relaxed)) {
                    on_progress(RaidProgressEvent::Cancelled {
                        waves_completed: records.len(),
                    });
                }
                return Err(err);
            }
        };

        evaluated.sort_by(|(att_a, a), (att_b, b)| {
            compare_raid_candidates(
                (*att_a, a),
                (*att_b, b),
                config.seed_hunt.min_duration_secs,
                config.seed_hunt.max_duration_secs,
            )
        });

        let Some((_, chosen)) = evaluated.into_iter().next() else {
            return Err(SimError::InvalidRaidConfig {
                field: "seed_hunt",
                reason: "no candidate seeds evaluated".to_owned(),
            });
        };

        let record = RaidWaveRecord {
            wave_index: wave_idx,
            wave_label: wave.label.clone(),
            boss_id,
            boss_weapon_id: config.boss_weapon_id.clone(),
            raider_ids,
            raider_weapon_ids: wave.raider_weapon_ids.clone(),
            arena_scale: wave.effective_arena_scale(),
            seed: chosen.seed,
            winning_team: chosen.winning_team,
            boss_won: chosen.boss_won,
            winner_id: chosen.winner_id,
            boss_hp_start: chosen.boss_hp_start,
            boss_hp_end: chosen.boss_hp_end,
            boss_max_hp: chosen.boss_max_hp,
            boss_hp_healed_before_wave: healed_before_wave,
            boss_ult_gauge_end: chosen.boss_ult_gauge_end,
            boss_enraged: chosen.boss_enraged,
            raiders_eliminated: chosen.raiders_eliminated,
            raiders_total: chosen.raiders_total,
            mini_kos: chosen.mini_kos,
            duration_secs: chosen.duration_secs,
            first_contact_secs: chosen.first_contact_secs,
            max_gap_secs: chosen.max_gap_secs,
            parries: chosen.parries,
            hits: chosen.hits,
            boss_ultimates: chosen.boss_ultimates,
            raider_ultimates: chosen.raider_ultimates,
            boss_damage_dealt: chosen.boss_damage_dealt,
            clutch_score: chosen.clutch_score,
            attempts_evaluated: total_attempts,
            final_state_hash: chosen.final_state_hash,
        };

        let boss_won_wave = record.boss_won;
        let boss_hp_after = record.boss_hp_end;
        let boss_ult_after = record.boss_ult_gauge_end;

        on_progress(RaidProgressEvent::WaveResolved {
            wave_index: wave_idx,
            record: Box::new(record.clone()),
        });
        records.push(record);

        let has_next_wave = wave_idx + 1 < config.waves.len();
        match config.carry_over {
            RaidCarryOverMode::ResetPerWave => {
                carried_boss_hp = None;
                carried_boss_ult = None;
                healed_before_wave = 0.0;
            }
            RaidCarryOverMode::Survival {
                heal_mode,
                carry_ult_gauge,
                stop_on_boss_defeat,
            } => {
                if !boss_won_wave && stop_on_boss_defeat {
                    if has_next_wave {
                        stopped_early = true;
                    }
                    break;
                }
                if has_next_wave {
                    if boss_won_wave && boss_hp_after > 0.0 {
                        let next_max_hp = compute_boss_wave_max_hp(config, wave_idx + 1);
                        let clamped_prev = boss_hp_after.min(next_max_hp);
                        let heal = heal_mode.compute_heal(clamped_prev, next_max_hp);
                        carried_boss_hp = Some((clamped_prev + heal).clamp(1.0, next_max_hp));
                        healed_before_wave = heal;
                        carried_boss_ult = carry_ult_gauge.then_some(boss_ult_after);
                    } else {
                        // Boss lost but `stop_on_boss_defeat == false`: respawn fresh for next wave.
                        carried_boss_hp = None;
                        carried_boss_ult = None;
                        healed_before_wave = 0.0;
                    }
                }
            }
        }
    }

    let waves_configured = u32::try_from(config.waves.len()).unwrap_or(0);
    let waves_played = u32::try_from(records.len()).unwrap_or(0);
    let waves_won_by_boss =
        u32::try_from(records.iter().filter(|r| r.boss_won).count()).unwrap_or(0);
    let boss_cleared_all =
        waves_played == waves_configured && waves_won_by_boss == waves_configured;

    let stats = RaidRunStats {
        waves_configured,
        waves_played,
        waves_won_by_boss,
        boss_cleared_all,
        stopped_early,
        total_parries: records.iter().map(|r| r.parries).sum(),
        total_hits: records.iter().map(|r| r.hits).sum(),
        total_mini_kos: records.iter().map(|r| r.mini_kos).sum(),
        total_boss_ultimates: records.iter().map(|r| r.boss_ultimates).sum(),
        total_raider_ultimates: records.iter().map(|r| r.raider_ultimates).sum(),
        total_boss_damage_dealt: records.iter().map(|r| r.boss_damage_dealt).sum(),
    };

    on_progress(RaidProgressEvent::RaidComplete {
        waves_played: records.len(),
        boss_cleared_all,
    });

    Ok(BossRaidRun {
        title: config.title.clone(),
        raid_seed: config.raid_seed,
        boss_weapon_id: config.boss_weapon_id.clone(),
        carry_over: config.carry_over,
        ultimates: config.ultimates,
        ultimate_mode: config.ultimate_mode,
        physics: config.physics,
        arena: config.arena,
        config_hash,
        waves: records,
        stats,
    })
}

fn compare_raid_candidates(
    (att_a, a): (u32, &EvaluatedRaidWave),
    (att_b, b): (u32, &EvaluatedRaidWave),
    min_secs: f32,
    max_secs: f32,
) -> Ordering {
    let tier = |e: &EvaluatedRaidWave| -> u8 {
        if e.had_script_fault {
            return 3;
        }
        let decisive = e.winning_team.is_some();
        let in_window = e.duration_secs >= min_secs && e.duration_secs <= max_secs;
        let fast_contact = e
            .first_contact_secs
            .is_some_and(|t| t <= DEFAULT_MAX_FIRST_CONTACT_SECS);
        if decisive && in_window && fast_contact {
            0
        } else if decisive {
            1
        } else {
            2
        }
    };

    tier(a)
        .cmp(&tier(b))
        .then_with(|| b.clutch_score.total_cmp(&a.clutch_score))
        .then_with(|| att_a.cmp(&att_b))
        .then_with(|| a.seed.cmp(&b.seed))
}

fn validate_raid_seed_hunt(params: &SeedHuntParams) -> Result<(), SimError> {
    if !params.min_duration_secs.is_finite() || params.min_duration_secs <= 0.0 {
        return Err(SimError::InvalidRaidConfig {
            field: "seed_hunt.min_duration_secs",
            reason: format!(
                "min_duration_secs must be finite and > 0.0 (got {})",
                params.min_duration_secs
            ),
        });
    }
    if !params.max_duration_secs.is_finite()
        || params.max_duration_secs > MAX_TOURNAMENT_MATCH_DURATION_SECS
    {
        return Err(SimError::InvalidRaidConfig {
            field: "seed_hunt.max_duration_secs",
            reason: format!(
                "max_duration_secs must be finite and <= {MAX_TOURNAMENT_MATCH_DURATION_SECS} (got {})",
                params.max_duration_secs
            ),
        });
    }
    if params.min_duration_secs > params.max_duration_secs {
        return Err(SimError::InvalidRaidConfig {
            field: "seed_hunt",
            reason: format!(
                "min_duration_secs ({}) must be <= max_duration_secs ({})",
                params.min_duration_secs, params.max_duration_secs
            ),
        });
    }
    if params.max_attempts == 0 {
        return Err(SimError::InvalidRaidConfig {
            field: "seed_hunt.max_attempts",
            reason: "max_attempts must be at least 1".to_owned(),
        });
    }
    Ok(())
}

fn hash_carry_over(hasher: &mut Sha256, mode: RaidCarryOverMode) {
    match mode {
        RaidCarryOverMode::ResetPerWave => hasher.update([0]),
        RaidCarryOverMode::Survival {
            heal_mode,
            carry_ult_gauge,
            stop_on_boss_defeat,
        } => {
            hasher.update([1]);
            match heal_mode {
                SurvivalHealMode::None => hasher.update([0]),
                SurvivalHealMode::PctMaxHp { pct } => {
                    hasher.update([1]);
                    hasher.update(canonical_f32_bits(pct).to_le_bytes());
                }
                SurvivalHealMode::PctMissingHp { pct } => {
                    hasher.update([2]);
                    hasher.update(canonical_f32_bits(pct).to_le_bytes());
                }
            }
            hasher.update([u8::from(carry_ult_gauge), u8::from(stop_on_boss_defeat)]);
        }
    }
}

fn hash_fighter_override(hasher: &mut Sha256, ov: &FighterOverride) {
    hash_opt_f32(hasher, ov.size_scale);
    hash_opt_f32(hasher, ov.hp_size_alpha);
    hash_opt_f32(hasher, ov.role_hp_mult);
    hash_opt_f32(hasher, ov.initial_hp);
    hash_opt_f32(hasher, ov.initial_ult_gauge);
    hash_opt_bool(hasher, ov.passive_enabled);
    hash_opt_bool(hasher, ov.ultimate_enabled);
    hash_opt_f32(hasher, ov.ult_gain_mult);
    hash_opt_u32(hasher, ov.ult_duration_ticks);
    hash_opt_f32(hasher, ov.damage_mult);
    hash_opt_f32(hasher, ov.passive_scaling_mult);
    hash_opt_bool(hasher, ov.flat_effect_hp_scale);
    hash_opt_f32(hasher, ov.bonus_damage_mult);
    hash_opt_f32(hasher, ov.heal_mult);
    hash_opt_f32(hasher, ov.wall_slam_damage_mult);
    hash_opt_f32(hasher, ov.thorns_mult);
    hash_opt_f32(hasher, ov.max_weapon_scale);
    match ov.projectile_cap {
        Some(v) => {
            hasher.update([1]);
            hasher.update(u64::try_from(v).unwrap_or(u64::MAX).to_le_bytes());
        }
        None => hasher.update([0]),
    }
    hash_opt_f32(hasher, ov.enrage_hp_threshold);
    hash_opt_f32(hasher, ov.enrage_spin_mult);
    hash_opt_f32(hasher, ov.enrage_ult_gain_mult);
}

fn hash_opt_f32(hasher: &mut Sha256, val: Option<f32>) {
    match val {
        Some(v) => {
            hasher.update([1]);
            hasher.update(canonical_f32_bits(v).to_le_bytes());
        }
        None => hasher.update([0]),
    }
}

fn hash_opt_bool(hasher: &mut Sha256, val: Option<bool>) {
    match val {
        Some(b) => hasher.update([1, u8::from(b)]),
        None => hasher.update([0]),
    }
}

fn hash_opt_u32(hasher: &mut Sha256, val: Option<u32>) {
    match val {
        Some(v) => {
            hasher.update([1]);
            hasher.update(v.to_le_bytes());
        }
        None => hasher.update([0]),
    }
}

fn hash_str(hasher: &mut Sha256, value: &str) {
    hasher.update(u64::try_from(value.len()).unwrap_or(u64::MAX).to_le_bytes());
    hasher.update(value.as_bytes());
}

fn is_valid_rrggbb_hex(hex: &str) -> bool {
    let trimmed = hex.trim();
    let Some(body) = trimmed.strip_prefix('#') else {
        return false;
    };
    body.len() == 6 && body.bytes().all(|b| b.is_ascii_hexdigit())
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
