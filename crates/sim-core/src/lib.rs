//! Headless deterministic 2D physics simulation core for Rust 2D Physics AI Studio.

pub mod error;
pub mod prefab;
pub mod schema;
pub mod snapshot;
pub mod units;
pub mod world;

pub use error::SimError;
pub use prefab::{
    CompiledArena, PortSpec, ResolvedPrefab, prefab_ports, validate_and_compile_arena,
    validate_match_config,
};
pub use schema::{
    ArenaConfig, ArenaTheme, ContestantConfig, MatchConfig, PortConnection, PortKind, PrefabKind,
    PrefabNode, SCHEMA_VERSION, WeaponArchetype, WeaponConfig, arena_config_schema,
    default_colosseum_match, match_config_schema, weapon_config_schema,
};
pub use snapshot::{BodySnapshot, PrefabSnapshot, RenderSnapshot};
pub use units::{
    DEFAULT_ARENA_HEIGHT_METERS, DEFAULT_ARENA_WIDTH_METERS, FIXED_DT, MAX_ANGULAR_SPEED,
    MAX_LINEAR_SPEED, PIXELS_PER_METER, SUBSTEP_DT, SUBSTEPS_PER_TICK, sanitize_finite,
};
pub use world::{
    GROUP_ARENA_HAZARD, GROUP_ARENA_WALL, GROUP_RUNNER_BODY, GROUP_WEAPON_BLADE, SimulationWorld,
};
