//! AI-ready JSON schemas for modular arenas, weapons, and match blueprints.

use schemars::{JsonSchema, Schema, schema_for};
use serde::{Deserialize, Serialize};

use crate::units::{DEFAULT_ARENA_HEIGHT_METERS, DEFAULT_ARENA_WIDTH_METERS};

/// Current JSON schema version for arena, weapon, and match configs.
pub const SCHEMA_VERSION: u32 = 1;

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

/// Combat archetype classifying a weapon's baseline physics behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WeaponArchetype {
    /// Heavy, high-mass greatsword archetype.
    HeavyCrush,
    /// Balanced parry-charging blade archetype.
    ChargeParry,
    /// Fast, lightweight snowballing katana archetype.
    RapidSlash,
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

/// Constructs a canonical Colosseum [`MatchConfig`] suitable for deterministic verification.
#[must_use]
pub fn default_colosseum_match(seed: u64) -> MatchConfig {
    MatchConfig {
        schema_version: SCHEMA_VERSION,
        seed,
        max_duration_secs: 90.0,
        arena: default_colosseum_arena(),
        contestants: default_colosseum_contestants(),
    }
}

fn default_colosseum_arena() -> ArenaConfig {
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
                    segments: 24,
                },
            },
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
                from_port: "center".to_owned(),
                to_node: "center_cog".to_owned(),
                to_port: "entry_port".to_owned(),
            },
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
                base_hp: 120.0,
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
            },
        },
        ContestantConfig {
            id: "demon_katana".to_owned(),
            spawn_node_id: "spawn_east".to_owned(),
            weapon: WeaponConfig {
                schema_version: SCHEMA_VERSION,
                id: "demon_katana".to_owned(),
                display_name: "Demon Katana".to_owned(),
                archetype: WeaponArchetype::RapidSlash,
                base_hp: 100.0,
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
            },
        },
    ]
}

/// Starter Rhai script for the Dragon Slayer greatsword (`HeavyCrush` archetype).
pub const DRAGON_GREATSWORD_SCRIPT: &str = "\
fn on_weapon_impact(ctx) {
    ctx.add_damage(2.5);
    ctx.add_weapon_scale(0.04);
    ctx.add_stacks(1);
    ctx.add_hitstop(2);
}

fn on_parry(ctx) {
    ctx.add_hitstop(1);
}
";

/// Starter Rhai script for the Demon Katana (`RapidSlash` archetype).
pub const DEMON_KATANA_SCRIPT: &str = "\
fn on_weapon_impact(ctx) {
    ctx.add_damage(1.0);
    ctx.add_spin_speed(1.2);
    ctx.self_damage(1.5);
    ctx.add_stacks(1);
}

fn on_parry(ctx) {
    ctx.add_spin_speed(0.5);
}
";
