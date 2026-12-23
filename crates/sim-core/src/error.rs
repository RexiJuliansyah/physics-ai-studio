//! Structured error types returned by `sim-core` validation and simulation APIs.

use thiserror::Error;

/// Error returned when validating or initializing an arena, weapon, or match configuration.
#[derive(Debug, Clone, PartialEq, Error)]
#[must_use]
pub enum SimError {
    /// A numeric dimension or physical parameter was non-finite or outside its valid range.
    #[error("invalid dimension `{field}`: {value}")]
    InvalidDimensions {
        /// Name of the invalid field.
        field: &'static str,
        /// Invalid numeric value supplied.
        value: f32,
    },

    /// A required numeric field contained `NaN` or infinity.
    #[error("non-finite value in {context}")]
    NonFiniteValue {
        /// Context describing where the non-finite value appeared.
        context: String,
    },

    /// Two prefab nodes declared the same identifier.
    #[error("duplicate prefab node id `{id}`")]
    DuplicateNodeId {
        /// Duplicated node identifier.
        id: String,
    },

    /// A port connection or contestant referenced an unknown node identifier.
    #[error("unknown prefab node id `{id}`")]
    UnknownNodeId {
        /// Missing node identifier.
        id: String,
    },

    /// A port connection referenced a port name not defined on the target prefab.
    #[error("unknown port `{port}` on node `{node_id}`")]
    UnknownPort {
        /// Node identifier.
        node_id: String,
        /// Unknown port name.
        port: String,
    },

    /// A port connection did not connect an exit port to an entry port.
    #[error("port type mismatch: `{from_node}.{from_port}` -> `{to_node}.{to_port}`")]
    PortTypeMismatch {
        /// Source node identifier.
        from_node: String,
        /// Source port name.
        from_port: String,
        /// Destination node identifier.
        to_node: String,
        /// Destination port name.
        to_port: String,
    },

    /// A node received more than one incoming port-snapping parent connection.
    #[error("node `{node_id}` has multiple incoming parent connections")]
    MultipleParents {
        /// Conflicting child node identifier.
        node_id: String,
    },

    /// A node without a parent connection omitted `anchor_position`.
    #[error("root prefab node `{node_id}` is missing `anchor_position`")]
    MissingAnchorPosition {
        /// Root node identifier.
        node_id: String,
    },

    /// The prefab port connection graph contains a cycle.
    #[error("cyclic prefab connection graph involving node `{node_id}`")]
    CyclicGraph {
        /// Node identifier involved in the cycle.
        node_id: String,
    },

    /// Two prefabs overlap or an interior prefab intersects a ring wall.
    #[error("prefab overlap between `{first_id}` and `{second_id}` by {overlap_meters:.3}m")]
    PrefabOverlap {
        /// First prefab node identifier.
        first_id: String,
        /// Second prefab node identifier.
        second_id: String,
        /// Penetration depth in meters.
        overlap_meters: f32,
    },

    /// A resolved prefab extends outside the configured arena bounds.
    #[error("prefab `{node_id}` extends outside arena bounds")]
    OutOfArenaBounds {
        /// Out-of-bounds node identifier.
        node_id: String,
    },

    /// A closed boundary or an obstacle partition separates a spawn from the playable interior.
    #[error("unreachable spawn `{spawn}`: outside or disconnected from `{barrier}`")]
    UnreachableSpawn {
        /// Spawn pit that cannot be reached.
        spawn: String,
        /// Boundary or destination spawn identifying the disconnected region.
        barrier: String,
    },

    /// The arena contains no `StoneSpawnPit` prefab for spawning contestants.
    #[error("arena must contain at least one stone_spawn_pit prefab")]
    MissingSpawnPit,

    /// A contestant configuration is invalid (duplicate ID, bad spawn target, or bad weapon).
    #[error("invalid contestant `{id}`: {reason}")]
    InvalidContestant {
        /// Contestant identifier.
        id: String,
        /// Explanation of why the contestant failed validation.
        reason: String,
    },

    /// A weapon's sandboxed Rhai script failed syntax or expression-depth compilation checks.
    #[error("invalid Rhai script for weapon `{weapon_id}`: {message}")]
    ScriptCompileError {
        /// Weapon identifier whose script failed to compile.
        weapon_id: String,
        /// Compiler diagnostic message.
        message: String,
    },

    /// A Seed Hunter configuration contained an invalid or overflowing parameter.
    #[error("invalid hunt configuration `{field}`: {reason}")]
    InvalidHuntConfig {
        /// Name of the invalid hunt parameter.
        field: &'static str,
        /// Explanation of why the parameter is invalid.
        reason: String,
    },

    /// A requested weapon identifier was not found in the starter weapon catalog.
    #[error("unknown weapon id `{id}` (available: {available})")]
    UnknownWeaponId {
        /// Unknown weapon identifier supplied by the caller.
        id: String,
        /// Comma-separated list of valid starter weapon IDs.
        available: String,
    },

    /// A tournament configuration contained an invalid field or seeding constraint violation.
    #[error("invalid tournament configuration `{field}`: {reason}")]
    InvalidTournamentConfig {
        /// Name of the invalid tournament configuration field.
        field: &'static str,
        /// Explanation of why the field failed validation.
        reason: String,
    },

    /// A boss raid configuration contained an invalid field or wave constraint violation.
    #[error("invalid raid configuration `{field}`: {reason}")]
    InvalidRaidConfig {
        /// Name of the invalid raid configuration field.
        field: &'static str,
        /// Explanation of why the field failed validation.
        reason: String,
    },
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync + 'static>() {}
    assert_send_sync::<SimError>();
};
