//! AI-ready JSON schemas for modular arenas, weapons, and match blueprints.

use schemars::{JsonSchema, Schema, schema_for};
use serde::{Deserialize, Serialize};

use crate::error::SimError;
use crate::prefab::chamfered_square_inner_params;
use crate::units::{DEFAULT_ARENA_HEIGHT_METERS, DEFAULT_ARENA_WIDTH_METERS};

/// Current JSON schema version for arena, weapon, and match configs.
pub const SCHEMA_VERSION: u32 = 1;

/// Minimum clamped body size multiplier for [`FighterOverride::size_scale`].
pub const MIN_FIGHTER_SIZE_SCALE: f32 = 0.65;

/// Maximum clamped body size multiplier for [`FighterOverride::size_scale`].
pub const MAX_FIGHTER_SIZE_SCALE: f32 = 1.80;

/// Default exponent `alpha` linking body `size_scale` to HP (`hp_mult = size_scale^alpha`).
pub const DEFAULT_HP_SIZE_ALPHA: f32 = 1.5;

/// Canonical team ID assigned to the Raid Boss in Boss Raid matches.
pub const BOSS_TEAM_ID: u8 = 0;

/// Canonical team ID assigned to the Raider Squad in Boss Raid matches.
pub const RAIDER_TEAM_ID: u8 = 1;

/// Exact IEEE-754 bit comparison against `1.0_f32` for zero-overhead 1v1 fast-path checks.
#[must_use]
pub(crate) const fn is_exact_one(v: f32) -> bool {
    v.to_bits() == 1.0_f32.to_bits()
}

/// Exact IEEE-754 bit comparison between two `f32` values for identity fast-path checks.
#[must_use]
pub(crate) const fn is_exact_f32(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits()
}

/// Default active Ultimate Skill duration in fixed 60 Hz ticks (`3.0` seconds).
pub const DEFAULT_ULTIMATE_DURATION_TICKS: u32 = 180;

/// Maximum permitted Ultimate Skill duration in fixed 60 Hz ticks (`60.0` seconds).
pub const MAX_ULTIMATE_DURATION_TICKS: u32 = 3_600;

/// Default Ultimate Gauge charge awarded per parry (`0.0..=100.0`).
pub const DEFAULT_GAUGE_PER_PARRY: f32 = 18.0;

/// Default Ultimate Gauge charge awarded per weapon-vs-body impact dealt (`0.0..=100.0`).
pub const DEFAULT_GAUGE_PER_IMPACT: f32 = 22.0;

/// Default Ultimate Gauge charge awarded per `1.0` HP of damage taken (`0.0..=100.0`).
pub const DEFAULT_GAUGE_PER_DAMAGE_TAKEN: f32 = 1.1;

/// Default outer half-extent `H` (in meters) for the canonical `ChamferedSquare` arena.
pub const DEFAULT_CHAMFERED_HALF_EXTENT: f32 = 6.0;

/// Default 45-degree corner chamfer cut `c` (in meters) for the canonical `ChamferedSquare` arena.
pub const DEFAULT_CHAMFERED_CHAMFER: f32 = 2.0;

/// Default uniform stone wall thickness `t` (in meters) for the canonical `ChamferedSquare` arena.
pub const DEFAULT_CHAMFERED_WALL_THICKNESS: f32 = 0.5;

/// Visual theme preset for an arena (strictly grounded non-neon Colosseum aesthetics).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ArenaTheme {
    /// Weathered ancient stone colosseum.
    AncientColosseum,
    /// Grounded martial tournament arena.
    TournamentGround,
    /// Crumbling temple ruins.
    MysticRuins,
}

/// Direction of a prefab snapping port.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PortKind {
    /// Incoming attachment point on a child prefab.
    Entry,
    /// Outgoing attachment point on a parent prefab.
    Exit,
}

/// Directed port-snapping edge connecting a parent prefab's exit port to a child's entry port.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PortConnection {
    /// Identifier of the parent node exposing the exit port.
    pub from_node: String,
    /// Name of the exit port on `from_node`.
    pub from_port: String,
    /// Identifier of the child node exposing the entry port.
    pub to_node: String,
    /// Name of the entry port on `to_node`.
    pub to_port: String,
}

/// Validated modular arena prefab variants (raw arbitrary LLM polygons are disallowed).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PrefabKind {
    /// Circular stone boundary ring built from static segmented walls.
    ColosseumRing {
        /// Outer radius of the stone ring in meters.
        outer_radius: f32,
        /// Wall thickness of the ring in meters.
        wall_thickness: f32,
        /// Number of straight wall segments forming the ring (minimum 8).
        segments: u16,
    },
    /// Symmetric 8-vertex convex chamfered square (45-degree cut corners) with uniform wall thickness.
    ChamferedSquare {
        /// Outer half-extent `H` from center to each cardinal wall face in meters.
        half_extent: f32,
        /// Outer 45-degree corner cut length `c` in meters (`0 < c < half_extent`).
        chamfer: f32,
        /// Uniform perpendicular wall thickness `t` across all 8 segments in meters.
        wall_thickness: f32,
    },
    /// Stone launch pit where contestants spawn with deterministic initial impulse.
    StoneSpawnPit {
        /// Clear interior radius of the spawn pit in meters.
        radius: f32,
        /// Initial launch speed in meters/second.
        launch_speed: f32,
    },
    /// Rotating iron hazard cog with kinematic angular velocity and radial teeth.
    RotatingIronCog {
        /// Outer radius of the cog (including teeth) in meters.
        radius: f32,
        /// Number of radial iron teeth (minimum 3).
        teeth: u8,
        /// Constant kinematic angular velocity in radians/second.
        angular_speed: f32,
        /// Contact damage dealt when a runner hits the cog.
        contact_damage: f32,
    },
}

/// Single node in the modular arena prefab graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PrefabNode {
    /// Unique identifier for this node within the arena.
    pub id: String,
    /// World meter anchor `[x, y]` for root nodes; `None` for port-snapped children.
    pub anchor_position: Option<[f32; 2]>,
    /// Rotation angle in degrees (counter-clockwise).
    pub rotation_deg: f32,
    /// Modular prefab specification.
    pub prefab: PrefabKind,
}

/// Modular arena blueprint assembled strictly from validated prefab blocks and port connections.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArenaConfig {
    /// Schema format version.
    pub schema_version: u32,
    /// Stable arena slug identifier.
    pub id: String,
    /// Grounded visual theme.
    pub theme: ArenaTheme,
    /// Total arena width in meters.
    pub width_meters: f32,
    /// Total arena height in meters.
    pub height_meters: f32,
    /// World gravity vector `[gx, gy]` in meters/second^2 (`[0.0, 0.0]` for top-down).
    pub gravity: [f32; 2],
    /// Modular prefab nodes.
    pub nodes: Vec<PrefabNode>,
    /// Directed port-snapping edges (`exit_port` -> `entry_port`).
    pub connections: Vec<PortConnection>,
}

/// Combat archetype classifying a weapon's baseline physics behavior and visual silhouette.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WeaponArchetype {
    /// Heavy, high-mass greatsword archetype (`Dragon Slayer`).
    #[serde(alias = "greatsword")]
    HeavyCrush,
    /// Balanced parry-charging gladius archetype (`Colosseum Gladius`).
    #[serde(alias = "gladius")]
    ChargeParry,
    /// Fast, lightweight snowballing katana archetype (`Demon Katana`).
    #[serde(alias = "katana")]
    RapidSlash,
    /// Heavy executing battle-axe archetype (`Executioner Axe`).
    BattleAxe,
    /// Long-reach scaling spear archetype (`Primal Spear`).
    Spear,
    /// High-HP thorns bastion shield archetype (`Aegis Shield`).
    Shield,
    /// Ranged straight-arrow bow archetype (`Titan Bow`).
    Bow,
    /// Ranged wall-bouncing arcane orb wand archetype (`Arcane Wand`).
    Wand,
}

impl WeaponArchetype {
    /// Returns `true` for ranged projectile archetypes (`Bow`, `Wand`) and `false` for melee.
    #[must_use]
    pub const fn is_ranged(self) -> bool {
        matches!(self, Self::Bow | Self::Wand)
    }
}

/// Canonical selectable arena geometry preset for duels, seed hunts, and tournaments.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ArenaPreset {
    /// Open 8-vertex convex chamfered square with zero center obstacles (default).
    #[default]
    #[serde(rename = "chamfered", alias = "chamfered_square")]
    ChamferedSquare,
    /// Legacy 10-sided decagon Colosseum ring (retains `RotatingIronCog` for melee-vs-melee).
    Decagon,
}

impl ArenaPreset {
    /// Returns the canonical lowercase CLI/schema slug (`"chamfered"` or `"decagon"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ChamferedSquare => "chamfered",
            Self::Decagon => "decagon",
        }
    }
}

impl std::fmt::Display for ArenaPreset {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Deterministic physics tuning profile controlling restitution, damping, speed bounds, and bounce response.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PhysicsProfile {
    /// High-restitution elastic profile (default): crisp rebounds, low damping, `7.0..=13.5 m/s`
    /// speed band, elastic body-to-body separation, and anti-gliding shallow-angle deflection.
    #[default]
    Bouncy,
    /// Legacy physics profile preserving all original Season 1 constants and golden hashes bit-for-bit.
    Classic,
}

impl PhysicsProfile {
    /// Returns the canonical lowercase CLI/schema slug (`"bouncy"` or `"classic"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bouncy => "bouncy",
            Self::Classic => "classic",
        }
    }
}

impl std::fmt::Display for PhysicsProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Selects between legacy stat-boost Rhai ultimates (`Classic`) and the 8 bespoke
/// choreographed Signature Ultimates (`Signature`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum UltimateMode {
    /// Legacy Season 1/2 Rhai `on_ultimate` stat boosts (preserves all existing golden hashes).
    #[default]
    Classic,
    /// Bespoke choreographed Signature Ultimates for each of the 8 starter weapons.
    Signature,
}

impl UltimateMode {
    /// Returns the canonical lowercase CLI/schema slug (`"classic"` or `"signature"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Classic => "classic",
            Self::Signature => "signature",
        }
    }
}

impl std::fmt::Display for UltimateMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Global rule toggles controlling optional match mechanics.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct MatchRules {
    /// Global toggle enabling weapon Ultimate Skills (defaults to `false`).
    #[serde(default)]
    pub ultimates_enabled: bool,
    /// Selects between `Classic` stat-boost ultimates (default) and bespoke 8-weapon `Signature` ultimates.
    #[serde(default)]
    pub ultimate_mode: UltimateMode,
}

/// Concise display metadata for a weapon's permanent Passive Skill (for Shorts/Tournament HUD).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PassiveSkillSpec {
    /// Human-readable passive skill name (e.g., `"Blood Frenzy"`).
    pub name: String,
    /// Optional short uppercase HUD tag (e.g., `"SPIN"`, `"CRUSH"`).
    #[serde(default)]
    pub hud_tag: Option<String>,
}

/// Deterministic configuration and gauge charge rates for a weapon's toggleable Ultimate Skill.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UltimateSkillSpec {
    /// Human-readable ultimate skill name (e.g., `"Phantom Flurry"`, `"Colossus Cleave"`).
    #[serde(default = "default_ultimate_name")]
    pub name: String,
    /// Optional short uppercase HUD label (e.g., `"FLURRY"`, `"CLEAVE"`).
    #[serde(default)]
    pub hud_label: Option<String>,
    /// Active ultimate duration in fixed 60 Hz ticks (`1..=3600`, default `180`).
    #[serde(default = "default_ultimate_duration_ticks")]
    pub duration_ticks: u32,
    /// Ultimate gauge gained per parry (`0.0..=100.0`, default `18.0`).
    #[serde(default = "default_gauge_per_parry")]
    pub gauge_per_parry: f32,
    /// Ultimate gauge gained per weapon-vs-body impact dealt (`0.0..=100.0`, default `22.0`).
    #[serde(default = "default_gauge_per_impact")]
    pub gauge_per_impact: f32,
    /// Ultimate gauge gained per `1.0` HP of damage taken (`0.0..=100.0`, default `1.1`).
    #[serde(default = "default_gauge_per_damage_taken")]
    pub gauge_per_damage_taken: f32,
}

impl Default for UltimateSkillSpec {
    fn default() -> Self {
        Self {
            name: default_ultimate_name(),
            hud_label: None,
            duration_ticks: DEFAULT_ULTIMATE_DURATION_TICKS,
            gauge_per_parry: DEFAULT_GAUGE_PER_PARRY,
            gauge_per_impact: DEFAULT_GAUGE_PER_IMPACT,
            gauge_per_damage_taken: DEFAULT_GAUGE_PER_DAMAGE_TAKEN,
        }
    }
}

fn default_ultimate_name() -> String {
    "Overdrive".to_owned()
}

const fn default_ultimate_duration_ticks() -> u32 {
    DEFAULT_ULTIMATE_DURATION_TICKS
}

const fn default_gauge_per_parry() -> f32 {
    DEFAULT_GAUGE_PER_PARRY
}

const fn default_gauge_per_impact() -> f32 {
    DEFAULT_GAUGE_PER_IMPACT
}

const fn default_gauge_per_damage_taken() -> f32 {
    DEFAULT_GAUGE_PER_DAMAGE_TAKEN
}

/// Weapon and runner body physical parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WeaponConfig {
    /// Schema format version.
    pub schema_version: u32,
    /// Stable weapon identifier.
    pub id: String,
    /// Human-readable display name.
    pub display_name: String,
    /// Weapon combat archetype.
    pub archetype: WeaponArchetype,
    /// Starting health points.
    pub base_hp: f32,
    /// Circular runner body radius in meters.
    pub body_radius: f32,
    /// Runner body mass in kilograms.
    pub body_mass: f32,
    /// Restitution (bounciness) coefficient in `[0.0, 1.0]`.
    pub restitution: f32,
    /// Active weapon blade length in meters.
    pub weapon_length: f32,
    /// Active weapon blade thickness in meters.
    pub weapon_thickness: f32,
    /// Weapon mass in kilograms.
    pub weapon_mass: f32,
    /// Base damage dealt on weapon-vs-body impact.
    pub base_damage: f32,
    /// Initial weapon angular velocity in radians/second.
    pub initial_angular_velocity: f32,
    /// Grounded palette color token hex string.
    pub color_hex: String,
    /// Optional path to a sandboxed Rhai weapon script.
    pub script_path: Option<String>,
    /// Optional inline Rhai weapon script source injected in memory (`sim-core` never reads disk).
    #[serde(default)]
    pub script_source: Option<String>,
    /// Optional display metadata for the weapon's permanent Passive Skill.
    #[serde(default)]
    pub passive: Option<PassiveSkillSpec>,
    /// Optional configuration for the weapon's toggleable Ultimate Skill.
    #[serde(default)]
    pub ultimate: Option<UltimateSkillSpec>,
}

/// Combat role classification for a contestant (used for Boss Raid HUD, aura, and telemetry).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FighterRole {
    /// Standard 1v1 or free-for-all contestant.
    #[default]
    Normal,
    /// Champion Raid Boss facing 2..=4 coordinated Raiders.
    RaidBoss,
    /// Squad Raider challenging a Raid Boss.
    Raider,
}

impl FighterRole {
    /// Returns a stable canonical tag byte for deterministic hashing.
    #[must_use]
    pub const fn canonical_tag(self) -> u8 {
        match self {
            Self::Normal => 0,
            Self::RaidBoss => 1,
            Self::Raider => 2,
        }
    }
}

/// Optional per-fighter physical, passive, ultimate, and Boss Enrage overrides (`#[serde(default)]`).
///
/// When all fields are `None` or set to their exact identity defaults (`size_scale == 1.0`,
/// `role_hp_mult == 1.0`, etc.), `sim-core` executes the exact zero-overhead 1v1 fast-path
/// without introducing any `powf` or extra floating-point multiplications.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FighterOverride {
    /// Body size multiplier, clamped to `0.65..=1.80` (default `1.0`).
    /// Drives linked HP (`s^alpha`) and 4 physics compensations (`weapon_len = s^0.45`,
    /// `mass = s^1.0`, `spin_speed = s^-0.25`, `move_speed = s^-0.15`).
    #[serde(default)]
    pub size_scale: Option<f32>,
    /// Exponent `alpha` linking `size_scale` to HP (`s^alpha`, default `1.5`).
    #[serde(default)]
    pub hp_size_alpha: Option<f32>,
    /// Role-based HP multiplier applied on top of size-linked HP (default `1.0`).
    #[serde(default)]
    pub role_hp_mult: Option<f32>,
    /// Optional starting HP override for `Survival` wave carry-over (clamped to `1.0..=max_hp`).
    #[serde(default)]
    pub initial_hp: Option<f32>,
    /// Optional starting Ultimate Gauge override for `Survival` carry-over (`0.0..=100.0`).
    #[serde(default)]
    pub initial_ult_gauge: Option<f32>,
    /// Toggles weapon passive scaling/bonuses (default `true`; ranged weapons keep primary fire).
    #[serde(default)]
    pub passive_enabled: Option<bool>,
    /// Per-fighter Ultimate Skill toggle (takes precedence over `ContestantConfig::ultimate_override`).
    #[serde(default)]
    pub ultimate_enabled: Option<bool>,
    /// Multiplier applied to all Ultimate Gauge gain sources (default `1.0`).
    #[serde(default)]
    pub ult_gain_mult: Option<f32>,
    /// Overrides the active Ultimate Skill duration in fixed 60 Hz ticks.
    #[serde(default)]
    pub ult_duration_ticks: Option<u32>,
    /// Multiplier applied to base melee and projectile damage (default `1.0`).
    #[serde(default)]
    pub damage_mult: Option<f32>,
    /// Multiplier throttling passive per-hit/parry scaling deltas (`dmg`, `spin`, `scale`, `proj_dmg`).
    #[serde(default)]
    pub passive_scaling_mult: Option<f32>,
    /// When `true`, scales flat heal, self-damage, and script bonus damage by `role_hp_mult`.
    #[serde(default)]
    pub flat_effect_hp_scale: Option<bool>,
    /// Multiplier applied to script `deal_bonus_damage` (Execute, Riposte, Thorns, Tipper, Bloodlust).
    #[serde(default)]
    pub bonus_damage_mult: Option<f32>,
    /// Multiplier applied to script `heal` amounts (e.g., Colosseum Gladius sustain).
    #[serde(default)]
    pub heal_mult: Option<f32>,
    /// Multiplier applied to Rust-computed Aegis Shield Wall-Slam damage.
    #[serde(default)]
    pub wall_slam_damage_mult: Option<f32>,
    /// Multiplier applied to Aegis Shield body thorns and parry thorns damage.
    #[serde(default)]
    pub thorns_mult: Option<f32>,
    /// Upper clamp on dynamic `weapon_scale` (`passive_scale_cap` and `total_scale_cap`).
    #[serde(default)]
    pub max_weapon_scale: Option<f32>,
    /// Per-runner active projectile cap override (default `10` for `ArcaneOrb`, unbounded per runner otherwise).
    #[serde(default)]
    pub projectile_cap: Option<usize>,
    /// Optional Phase 2 / Enrage HP ratio threshold in `(0.0, 1.0)` (latches once per wave).
    #[serde(default)]
    pub enrage_hp_threshold: Option<f32>,
    /// Optional spin-speed multiplier applied while enraged (default `1.0`, visual-only).
    #[serde(default)]
    pub enrage_spin_mult: Option<f32>,
    /// Optional Ultimate Gauge gain multiplier applied while enraged (default `1.0`, visual-only).
    #[serde(default)]
    pub enrage_ult_gain_mult: Option<f32>,
}

impl FighterOverride {
    /// Returns the clamped effective `size_scale` (`1.0` when unset).
    #[must_use]
    pub fn effective_size_scale(&self) -> f32 {
        match self.size_scale {
            Some(s) if s.is_finite() => s.clamp(MIN_FIGHTER_SIZE_SCALE, MAX_FIGHTER_SIZE_SCALE),
            _ => 1.0,
        }
    }

    /// Returns `true` when every override field is either `None` or its exact identity value,
    /// guaranteeing the bit-identical 1v1 simulation fast-path.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        let eq_opt = |opt: Option<f32>, identity: f32| match opt {
            None => true,
            Some(v) => is_exact_f32(v, identity),
        };
        eq_opt(self.size_scale, 1.0)
            && eq_opt(self.hp_size_alpha, DEFAULT_HP_SIZE_ALPHA)
            && eq_opt(self.role_hp_mult, 1.0)
            && self.initial_hp.is_none()
            && self.initial_ult_gauge.is_none()
            && self.passive_enabled.is_none_or(|b| b)
            && self.ultimate_enabled.is_none()
            && eq_opt(self.ult_gain_mult, 1.0)
            && self.ult_duration_ticks.is_none()
            && eq_opt(self.damage_mult, 1.0)
            && eq_opt(self.passive_scaling_mult, 1.0)
            && self.flat_effect_hp_scale.is_none_or(|b| !b)
            && eq_opt(self.bonus_damage_mult, 1.0)
            && eq_opt(self.heal_mult, 1.0)
            && eq_opt(self.wall_slam_damage_mult, 1.0)
            && eq_opt(self.thorns_mult, 1.0)
            && self.max_weapon_scale.is_none()
            && self.projectile_cap.is_none()
            && self.enrage_hp_threshold.is_none()
            && eq_opt(self.enrage_spin_mult, 1.0)
            && eq_opt(self.enrage_ult_gain_mult, 1.0)
    }

    /// Merges `overlay` on top of `self`, preferring `Some(_)` fields from `overlay`.
    #[must_use]
    pub fn merged_with(&self, overlay: &Self) -> Self {
        Self {
            size_scale: overlay.size_scale.or(self.size_scale),
            hp_size_alpha: overlay.hp_size_alpha.or(self.hp_size_alpha),
            role_hp_mult: overlay.role_hp_mult.or(self.role_hp_mult),
            initial_hp: overlay.initial_hp.or(self.initial_hp),
            initial_ult_gauge: overlay.initial_ult_gauge.or(self.initial_ult_gauge),
            passive_enabled: overlay.passive_enabled.or(self.passive_enabled),
            ultimate_enabled: overlay.ultimate_enabled.or(self.ultimate_enabled),
            ult_gain_mult: overlay.ult_gain_mult.or(self.ult_gain_mult),
            ult_duration_ticks: overlay.ult_duration_ticks.or(self.ult_duration_ticks),
            damage_mult: overlay.damage_mult.or(self.damage_mult),
            passive_scaling_mult: overlay.passive_scaling_mult.or(self.passive_scaling_mult),
            flat_effect_hp_scale: overlay.flat_effect_hp_scale.or(self.flat_effect_hp_scale),
            bonus_damage_mult: overlay.bonus_damage_mult.or(self.bonus_damage_mult),
            heal_mult: overlay.heal_mult.or(self.heal_mult),
            wall_slam_damage_mult: overlay.wall_slam_damage_mult.or(self.wall_slam_damage_mult),
            thorns_mult: overlay.thorns_mult.or(self.thorns_mult),
            max_weapon_scale: overlay.max_weapon_scale.or(self.max_weapon_scale),
            projectile_cap: overlay.projectile_cap.or(self.projectile_cap),
            enrage_hp_threshold: overlay.enrage_hp_threshold.or(self.enrage_hp_threshold),
            enrage_spin_mult: overlay.enrage_spin_mult.or(self.enrage_spin_mult),
            enrage_ult_gain_mult: overlay.enrage_ult_gain_mult.or(self.enrage_ult_gain_mult),
        }
    }
}

/// Contestant assignment binding a weapon preset to a validated `StoneSpawnPit` node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContestantConfig {
    /// Unique contestant identifier.
    pub id: String,
    /// Node ID of the `StoneSpawnPit` where this contestant spawns.
    pub spawn_node_id: String,
    /// Equipped weapon and body configuration.
    pub weapon: WeaponConfig,
    /// Optional per-contestant Ultimate toggle overriding `MatchRules.ultimates_enabled` (Boss Mode).
    #[serde(default)]
    pub ultimate_override: Option<bool>,
    /// Optional team identifier (`None` = free-for-all / legacy 1v1; equal `Some(t)` = allies).
    #[serde(default)]
    pub team_id: Option<u8>,
    /// Combat role metadata (`Normal`, `RaidBoss`, or `Raider`).
    #[serde(default)]
    pub role: FighterRole,
    /// Optional physical, passive, ultimate, and Boss Enrage overrides.
    #[serde(default)]
    pub overrides: Option<FighterOverride>,
}

impl ContestantConfig {
    /// Resolves whether Ultimate Skills are enabled for this contestant under `rules`.
    #[must_use]
    pub fn effective_ultimate_enabled(&self, rules: &MatchRules) -> bool {
        if let Some(enabled) = self.overrides.as_ref().and_then(|o| o.ultimate_enabled) {
            return enabled;
        }
        match self.ultimate_override {
            Some(enabled) => enabled,
            None => rules.ultimates_enabled,
        }
    }
}

/// Complete deterministic match blueprint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MatchConfig {
    /// Schema format version.
    pub schema_version: u32,
    /// Deterministic PRNG seed (`ChaCha8Rng::seed_from_u64`).
    pub seed: u64,
    /// Maximum match duration in seconds before stalemate.
    pub max_duration_secs: f32,
    /// Modular arena blueprint.
    pub arena: ArenaConfig,
    /// Contestants participating in the match.
    pub contestants: Vec<ContestantConfig>,
    /// Optional global rule toggles (defaults to `ultimates_enabled = false`).
    #[serde(default)]
    pub rules: MatchRules,
    /// Deterministic physics tuning profile (defaults to [`PhysicsProfile::Bouncy`]).
    #[serde(default)]
    pub physics: PhysicsProfile,
}

/// Generates the JSON Schema for [`ArenaConfig`].
#[must_use]
pub fn arena_config_schema() -> Schema {
    schema_for!(ArenaConfig)
}

/// Generates the JSON Schema for [`WeaponConfig`].
#[must_use]
pub fn weapon_config_schema() -> Schema {
    schema_for!(WeaponConfig)
}

/// Generates the JSON Schema for [`MatchConfig`].
#[must_use]
pub fn match_config_schema() -> Schema {
    schema_for!(MatchConfig)
}

/// Constructs a canonical Colosseum [`MatchConfig`] suitable for deterministic verification
/// using the default [`ArenaPreset::ChamferedSquare`] open arena and [`PhysicsProfile::Bouncy`].
#[must_use]
pub fn default_colosseum_match(seed: u64) -> MatchConfig {
    default_colosseum_match_with_arena(seed, ArenaPreset::default())
}

/// Constructs a canonical Colosseum [`MatchConfig`] for an explicit [`ArenaPreset`].
#[must_use]
pub fn default_colosseum_match_with_arena(seed: u64, preset: ArenaPreset) -> MatchConfig {
    MatchConfig {
        schema_version: SCHEMA_VERSION,
        seed,
        max_duration_secs: 90.0,
        arena: arena_for_preset(preset, true),
        contestants: default_colosseum_contestants(),
        rules: MatchRules::default(),
        physics: PhysicsProfile::default(),
    }
}

/// Builds the canonical [`ArenaConfig`] for `preset`.
///
/// `include_center_cog` only applies to [`ArenaPreset::Decagon`] (preserving the legacy
/// `RotatingIronCog` on melee-vs-melee matchups); [`ArenaPreset::ChamferedSquare`] is always open.
#[must_use]
pub fn arena_for_preset(preset: ArenaPreset, include_center_cog: bool) -> ArenaConfig {
    match preset {
        ArenaPreset::ChamferedSquare => default_chamfered_arena(),
        ArenaPreset::Decagon if include_center_cog => default_colosseum_arena_with_cog(),
        ArenaPreset::Decagon => default_colosseum_arena_open(),
    }
}

/// Builds a validated, scaled modular [`ArenaConfig`] for a 1vN Champion Boss Raid wave.
///
/// Delegates to [`arena_for_raid_with_radii`] using a standard Raider body radius baseline
/// (`0.70 m`), ensuring all starter weapons fit cleanly at `arena_scale = 1.00`.
///
/// # Errors
/// Returns [`SimError::InvalidDimensions`] if `arena_scale`, `raider_count`, or `boss_radius`
/// are outside valid bounds.
pub fn arena_for_raid(
    preset: ArenaPreset,
    arena_scale: f32,
    raider_count: usize,
    boss_radius: f32,
) -> Result<ArenaConfig, SimError> {
    arena_for_raid_with_radii(preset, arena_scale, raider_count, boss_radius, 0.70)
}

#[allow(clippy::cast_precision_loss)]
fn validate_raid_arena_inputs(
    arena_scale: f32,
    raider_count: usize,
    boss_radius: f32,
    max_raider_radius: f32,
) -> Result<(), SimError> {
    if !arena_scale.is_finite() || !(0.8..=2.0).contains(&arena_scale) {
        return Err(SimError::InvalidDimensions {
            field: "arena_scale",
            value: arena_scale,
        });
    }
    if !(1..=8).contains(&raider_count) {
        return Err(SimError::InvalidDimensions {
            field: "raider_count",
            value: raider_count as f32,
        });
    }
    if !boss_radius.is_finite() || boss_radius <= 0.0 || boss_radius > 2.5 {
        return Err(SimError::InvalidDimensions {
            field: "boss_radius",
            value: boss_radius,
        });
    }
    if !max_raider_radius.is_finite() || max_raider_radius <= 0.0 || max_raider_radius > 2.0 {
        return Err(SimError::InvalidDimensions {
            field: "max_raider_radius",
            value: max_raider_radius,
        });
    }
    Ok(())
}

/// Builds a validated, scaled modular [`ArenaConfig`] for a 1vN Champion Boss Raid wave
/// sized explicitly for both `boss_radius` (up to `size_scale = 1.80`) and `max_raider_radius`.
///
/// Scales `width_meters`, `height_meters`, and boundary dimensions proportionally by
/// `arena_scale` while keeping `wall_thickness = 0.5 m` constant. Places `spawn_boss` on the
/// west flank (`radius = max(1.1, boss_radius + 0.15)`) and `raider_count` (`1..=8`)
/// non-overlapping `spawn_raider_{i}` pits aimed at the Boss:
/// - `1..=4` Raiders: preserves the exact single east-facing arc (Option B bit-identical).
/// - `5..=8` Raiders: staggered 2-layer east-side phalanx (front + back rows) sized strictly
///   inside the arena bounds, chamfer half-planes, and inter-pit clearances.
///
/// # Errors
/// Returns [`SimError::InvalidDimensions`] if `arena_scale`, `raider_count`, `boss_radius`,
/// or `max_raider_radius` are outside valid bounds.
#[allow(clippy::cast_precision_loss)]
pub fn arena_for_raid_with_radii(
    preset: ArenaPreset,
    arena_scale: f32,
    raider_count: usize,
    boss_radius: f32,
    max_raider_radius: f32,
) -> Result<ArenaConfig, SimError> {
    validate_raid_arena_inputs(arena_scale, raider_count, boss_radius, max_raider_radius)?;

    let wall_thickness = DEFAULT_CHAMFERED_WALL_THICKNESS;
    let (id, boundary_prefab, inner_h, inner_c_opt) = match preset {
        ArenaPreset::ChamferedSquare => {
            let half_extent = DEFAULT_CHAMFERED_HALF_EXTENT * arena_scale;
            let chamfer = DEFAULT_CHAMFERED_CHAMFER * arena_scale;
            let (ih, ic) = chamfered_square_inner_params(half_extent, chamfer, wall_thickness);
            let prefab = PrefabKind::ChamferedSquare {
                half_extent,
                chamfer,
                wall_thickness,
            };
            ("colosseum_chamfered_raid", prefab, ih, Some(ic))
        }
        ArenaPreset::Decagon => {
            let outer_radius = 6.5 * arena_scale;
            let prefab = PrefabKind::ColosseumRing {
                outer_radius,
                wall_thickness,
                segments: 10,
            };
            (
                "colosseum_decagon_raid",
                prefab,
                outer_radius - wall_thickness,
                None,
            )
        }
    };

    let boss_pit_radius = 1.1_f32.max(boss_radius + 0.15);
    let boss_x = -((inner_h - boss_pit_radius - 0.55).min(inner_h * 0.62)).max(1.2);
    let boss_pos = [boss_x, 0.0];

    let mut nodes = Vec::with_capacity(2 + raider_count);
    nodes.push(PrefabNode {
        id: "ring_main".to_owned(),
        anchor_position: Some([0.0, 0.0]),
        rotation_deg: 0.0,
        prefab: boundary_prefab,
    });
    nodes.push(PrefabNode {
        id: "spawn_boss".to_owned(),
        anchor_position: Some(boss_pos),
        rotation_deg: 0.0,
        prefab: PrefabKind::StoneSpawnPit {
            radius: boss_pit_radius,
            launch_speed: 8.5,
        },
    });

    if raider_count <= 4 {
        let raider_pit_radius = (max_raider_radius + 0.15).max(0.85);
        let arc_radius = (inner_h - raider_pit_radius - 0.45).min(inner_h * 0.70);
        let angles_deg: &[f32] = match raider_count {
            1 => &[0.0],
            2 => &[-35.0, 35.0],
            3 => &[-48.0, 0.0, 48.0],
            _ => &[-57.0, -19.0, 19.0, 57.0],
        };

        for (idx, &deg) in angles_deg.iter().enumerate() {
            let (sin_a, cos_a) = deg.to_radians().sin_cos();
            let (rx, ry) = (arc_radius * cos_a, arc_radius * sin_a);
            let aim_deg = (boss_pos[1] - ry).atan2(boss_pos[0] - rx).to_degrees();
            nodes.push(PrefabNode {
                id: format!("spawn_raider_{idx}"),
                anchor_position: Some([rx, ry]),
                rotation_deg: aim_deg,
                prefab: PrefabKind::StoneSpawnPit {
                    radius: raider_pit_radius,
                    launch_speed: 8.5,
                },
            });
        }
    } else {
        append_two_layer_raider_pits(
            &mut nodes,
            raider_count,
            inner_h,
            inner_c_opt,
            boss_pos,
            boss_pit_radius,
            max_raider_radius,
        );
    }

    Ok(ArenaConfig {
        schema_version: SCHEMA_VERSION,
        id: id.to_owned(),
        theme: ArenaTheme::AncientColosseum,
        width_meters: DEFAULT_ARENA_WIDTH_METERS * arena_scale,
        height_meters: DEFAULT_ARENA_HEIGHT_METERS * arena_scale,
        gravity: [0.0, -4.5],
        nodes,
        connections: Vec::new(),
    })
}

/// Appends `5..=8` non-overlapping Raider spawn pits arranged in a staggered 2-layer east phalanx.
#[allow(clippy::cast_precision_loss)]
fn append_two_layer_raider_pits(
    nodes: &mut Vec<PrefabNode>,
    raider_count: usize,
    inner_h: f32,
    inner_c_opt: Option<f32>,
    boss_pos: [f32; 2],
    boss_pit_radius: f32,
    max_raider_radius: f32,
) {
    let front_count = raider_count.div_ceil(2);
    let back_count = raider_count - front_count;
    let boss_right = boss_pos[0] + boss_pit_radius;
    let min_pit_r = (max_raider_radius + 0.06).max(0.55);
    let desired_pit_r = (max_raider_radius + 0.15).max(0.85);

    let y_limit_at = |x: f32, r: f32| -> f32 {
        let raw = if let Some(ic) = inner_c_opt {
            let diag = (2.0 * inner_h - ic) - std::f32::consts::SQRT_2 * r - x.abs();
            (inner_h - r).min(diag)
        } else {
            let rad = (inner_h - r).max(0.0);
            (rad * rad - x * x).max(0.0).sqrt()
        };
        (raw - 0.10).max(0.0)
    };

    // Pick the largest pit radius in [min_pit_r, desired_pit_r] that guarantees full clearance.
    let mut chosen_r = min_pit_r;
    let mut chosen_x_front = (boss_right + min_pit_r + 0.25).max(0.40);
    let mut chosen_x_back = chosen_x_front + 2.0 * min_pit_r + 0.14;
    for step in 0..=16_u32 {
        let frac = (16 - step) as f32 / 16.0;
        let cand_r = min_pit_r + (desired_pit_r - min_pit_r) * frac;
        let x_front_min = (boss_right + cand_r + 0.28).max(0.35);
        let x_back_max = inner_h - cand_r - 0.30;
        let x_front_pref = (inner_h * 0.20).max(x_front_min);
        let x_front = if x_front_pref + 2.0 * cand_r + 0.14 <= x_back_max {
            x_front_pref
        } else {
            x_front_min
        };
        let x_back_min = x_front + 2.0 * cand_r + 0.14;
        if x_back_min > x_back_max {
            continue;
        }
        let x_back = (inner_h * 0.56).clamp(x_back_min, x_back_max);
        let front_need = if front_count > 1 {
            ((front_count - 1) as f32) * (cand_r + 0.06)
        } else {
            0.0
        };
        let back_need = if back_count > 1 {
            ((back_count - 1) as f32) * (cand_r + 0.06)
        } else {
            0.0
        };
        if y_limit_at(x_front, cand_r) >= front_need && y_limit_at(x_back, cand_r) >= back_need {
            chosen_r = cand_r;
            chosen_x_front = x_front;
            chosen_x_back = x_back;
            break;
        }
    }

    let place_row = |count: usize, x: f32, stagger_sign: f32| -> Vec<[f32; 2]> {
        let y_lim = y_limit_at(x, chosen_r);
        if count <= 1 {
            return vec![[x, 0.0]];
        }
        let preferred_step = 2.0 * chosen_r + 0.34;
        let half_span = (((count - 1) as f32) * preferred_step * 0.5).min(y_lim);
        let step = (2.0 * half_span) / ((count - 1) as f32);
        let stagger = if stagger_sign == 0.0 {
            0.0
        } else {
            ((y_lim - half_span) * 0.45).clamp(0.0, 0.32) * stagger_sign
        };
        (0..count)
            .map(|i| {
                let y = -half_span + (i as f32) * step + stagger;
                [x, y.clamp(-y_lim, y_lim)]
            })
            .collect()
    };

    let even_rows = front_count == back_count;
    let front_positions = place_row(
        front_count,
        chosen_x_front,
        if even_rows { 1.0 } else { 0.0 },
    );
    let back_positions = place_row(
        back_count,
        chosen_x_back,
        if even_rows { -1.0 } else { 0.0 },
    );

    for (idx, [rx, ry]) in front_positions
        .into_iter()
        .chain(back_positions)
        .enumerate()
    {
        let aim_deg = (boss_pos[1] - ry).atan2(boss_pos[0] - rx).to_degrees();
        nodes.push(PrefabNode {
            id: format!("spawn_raider_{idx}"),
            anchor_position: Some([rx, ry]),
            rotation_deg: aim_deg,
            prefab: PrefabKind::StoneSpawnPit {
                radius: chosen_r,
                launch_speed: 8.5,
            },
        });
    }
}

/// Open 8-vertex Chamfered Square Colosseum arena (`H = 6.0 m`, `c = 2.0 m`, `t = 0.5 m`, 0 obstacles).
pub(crate) fn default_chamfered_arena() -> ArenaConfig {
    ArenaConfig {
        schema_version: SCHEMA_VERSION,
        id: "colosseum_chamfered".to_owned(),
        theme: ArenaTheme::AncientColosseum,
        width_meters: DEFAULT_ARENA_WIDTH_METERS,
        height_meters: DEFAULT_ARENA_HEIGHT_METERS,
        gravity: [0.0, -4.5],
        nodes: vec![
            PrefabNode {
                id: "ring_main".to_owned(),
                anchor_position: Some([0.0, 0.0]),
                rotation_deg: 0.0,
                prefab: PrefabKind::ChamferedSquare {
                    half_extent: DEFAULT_CHAMFERED_HALF_EXTENT,
                    chamfer: DEFAULT_CHAMFERED_CHAMFER,
                    wall_thickness: DEFAULT_CHAMFERED_WALL_THICKNESS,
                },
            },
            PrefabNode {
                id: "spawn_west".to_owned(),
                anchor_position: None,
                rotation_deg: 0.0,
                prefab: PrefabKind::StoneSpawnPit {
                    radius: 1.1,
                    launch_speed: 8.5,
                },
            },
            PrefabNode {
                id: "spawn_east".to_owned(),
                anchor_position: None,
                rotation_deg: 180.0,
                prefab: PrefabKind::StoneSpawnPit {
                    radius: 1.1,
                    launch_speed: 8.5,
                },
            },
        ],
        connections: vec![
            PortConnection {
                from_node: "ring_main".to_owned(),
                from_port: "west_bay".to_owned(),
                to_node: "spawn_west".to_owned(),
                to_port: "entry_port".to_owned(),
            },
            PortConnection {
                from_node: "ring_main".to_owned(),
                from_port: "east_bay".to_owned(),
                to_node: "spawn_east".to_owned(),
                to_port: "entry_port".to_owned(),
            },
        ],
    }
}

/// Decagon Colosseum arena with the central `RotatingIronCog` hazard (for Melee vs Melee duels).
pub(crate) fn default_colosseum_arena_with_cog() -> ArenaConfig {
    let mut arena = default_colosseum_arena_open();
    arena.nodes.insert(
        1,
        PrefabNode {
            id: "center_cog".to_owned(),
            anchor_position: None,
            rotation_deg: 0.0,
            prefab: PrefabKind::RotatingIronCog {
                radius: 1.4,
                teeth: 8,
                angular_speed: 2.2,
                contact_damage: 6.0,
            },
        },
    );
    arena.connections.insert(
        0,
        PortConnection {
            from_node: "ring_main".to_owned(),
            from_port: "center".to_owned(),
            to_node: "center_cog".to_owned(),
            to_port: "entry_port".to_owned(),
        },
    );
    arena
}

/// Open decagon Colosseum arena with zero center obstacles (for Melee vs Ranged & Ranged vs Ranged).
pub(crate) fn default_colosseum_arena_open() -> ArenaConfig {
    ArenaConfig {
        schema_version: SCHEMA_VERSION,
        id: "colosseum_basic".to_owned(),
        theme: ArenaTheme::AncientColosseum,
        width_meters: DEFAULT_ARENA_WIDTH_METERS,
        height_meters: DEFAULT_ARENA_HEIGHT_METERS,
        gravity: [0.0, -4.5],
        nodes: vec![
            PrefabNode {
                id: "ring_main".to_owned(),
                anchor_position: Some([0.0, 0.0]),
                rotation_deg: 0.0,
                prefab: PrefabKind::ColosseumRing {
                    outer_radius: 6.5,
                    wall_thickness: 0.5,
                    segments: 10,
                },
            },
            PrefabNode {
                id: "spawn_west".to_owned(),
                anchor_position: None,
                rotation_deg: 0.0,
                prefab: PrefabKind::StoneSpawnPit {
                    radius: 1.1,
                    launch_speed: 8.5,
                },
            },
            PrefabNode {
                id: "spawn_east".to_owned(),
                anchor_position: None,
                rotation_deg: 180.0,
                prefab: PrefabKind::StoneSpawnPit {
                    radius: 1.1,
                    launch_speed: 8.5,
                },
            },
        ],
        connections: vec![
            PortConnection {
                from_node: "ring_main".to_owned(),
                from_port: "west_bay".to_owned(),
                to_node: "spawn_west".to_owned(),
                to_port: "entry_port".to_owned(),
            },
            PortConnection {
                from_node: "ring_main".to_owned(),
                from_port: "east_bay".to_owned(),
                to_node: "spawn_east".to_owned(),
                to_port: "entry_port".to_owned(),
            },
        ],
    }
}

fn default_colosseum_contestants() -> Vec<ContestantConfig> {
    vec![
        ContestantConfig {
            id: "dragon_slayer".to_owned(),
            spawn_node_id: "spawn_west".to_owned(),
            weapon: WeaponConfig {
                schema_version: SCHEMA_VERSION,
                id: "dragon_greatsword".to_owned(),
                display_name: "Dragon Slayer".to_owned(),
                archetype: WeaponArchetype::HeavyCrush,
                base_hp: 210.0,
                body_radius: 0.65,
                body_mass: 4.8,
                restitution: 0.65,
                weapon_length: 1.8,
                weapon_thickness: 0.28,
                weapon_mass: 3.2,
                base_damage: 14.0,
                initial_angular_velocity: 5.5,
                color_hex: "#9E3B2E".to_owned(),
                script_path: None,
                script_source: Some(DRAGON_GREATSWORD_SCRIPT.to_owned()),
                passive: Some(PassiveSkillSpec {
                    name: "Crushing Momentum".to_owned(),
                    hud_tag: Some("DMG".to_owned()),
                }),
                ultimate: Some(UltimateSkillSpec {
                    name: "Colossus Cleave".to_owned(),
                    hud_label: Some("GIANT +8 DMG".to_owned()),
                    duration_ticks: DEFAULT_ULTIMATE_DURATION_TICKS,
                    gauge_per_parry: DEFAULT_GAUGE_PER_PARRY,
                    gauge_per_impact: DEFAULT_GAUGE_PER_IMPACT,
                    gauge_per_damage_taken: DEFAULT_GAUGE_PER_DAMAGE_TAKEN,
                }),
            },
            ultimate_override: None,
            team_id: None,
            role: FighterRole::Normal,
            overrides: None,
        },
        ContestantConfig {
            id: "demon_katana".to_owned(),
            spawn_node_id: "spawn_east".to_owned(),
            weapon: WeaponConfig {
                schema_version: SCHEMA_VERSION,
                id: "demon_katana".to_owned(),
                display_name: "Demon Katana".to_owned(),
                archetype: WeaponArchetype::RapidSlash,
                base_hp: 195.0,
                body_radius: 0.55,
                body_mass: 2.1,
                restitution: 0.85,
                weapon_length: 1.6,
                weapon_thickness: 0.16,
                weapon_mass: 1.3,
                base_damage: 9.0,
                initial_angular_velocity: -12.5,
                color_hex: "#3D4F63".to_owned(),
                script_path: None,
                script_source: Some(DEMON_KATANA_SCRIPT.to_owned()),
                passive: Some(PassiveSkillSpec {
                    name: "Blood Frenzy".to_owned(),
                    hud_tag: Some("SPIN".to_owned()),
                }),
                ultimate: Some(UltimateSkillSpec {
                    name: "Phantom Flurry".to_owned(),
                    hud_label: Some("DASH + TURBO SPIN".to_owned()),
                    duration_ticks: DEFAULT_ULTIMATE_DURATION_TICKS,
                    gauge_per_parry: DEFAULT_GAUGE_PER_PARRY,
                    gauge_per_impact: DEFAULT_GAUGE_PER_IMPACT,
                    gauge_per_damage_taken: DEFAULT_GAUGE_PER_DAMAGE_TAKEN,
                }),
            },
            ultimate_override: None,
            team_id: None,
            role: FighterRole::Normal,
            overrides: None,
        },
    ]
}

/// Starter Rhai script for the Dragon Slayer greatsword (`HeavyCrush` archetype).
pub const DRAGON_GREATSWORD_SCRIPT: &str = "\
fn on_weapon_impact(ctx) {
    ctx.add_damage(2.5);
    ctx.add_weapon_scale(0.04, 2.25);
    ctx.add_stacks(1);
    ctx.add_hitstop(2);
}

fn on_parry(ctx) {
    ctx.add_hitstop(1);
}

fn on_ultimate(ctx) {
    ctx.add_weapon_scale(0.70, 2.25);
    ctx.add_damage(8.0);
    ctx.add_hitstop(3);
}

fn on_ultimate_end(ctx) {
    ctx.add_weapon_scale(-0.70);
    ctx.add_damage(-8.0);
}
";

/// Starter Rhai script for the Demon Katana (`RapidSlash` archetype).
pub const DEMON_KATANA_SCRIPT: &str = "\
fn on_weapon_impact(ctx) {
    ctx.add_damage(1.0);
    ctx.add_spin_speed(1.2, 24.0);
    let ult = ctx.is_ultimate_active();
    let sd = 2.5;
    if ult {
        sd = 0.0;
    }
    ctx.self_damage(sd);
    ctx.add_stacks(1);
    let hp = ctx.hp();
    let max_hp = ctx.max_hp();
    let threshold = max_hp * 0.40;
    if hp > threshold {
        return;
    }
    ctx.deal_bonus_damage(3.0);
}

fn on_parry(ctx) {
    ctx.add_spin_speed(0.5, 24.0);
}

fn on_ultimate(ctx) {
    ctx.add_spin_speed(7.5, 31.5);
    ctx.add_move_impulse(16.0);
    ctx.add_hitstop(2);
}

fn on_ultimate_end(ctx) {
    ctx.add_spin_speed(-7.5);
}
";
