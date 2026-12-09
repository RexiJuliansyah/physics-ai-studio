//! Modular prefab port definitions, deterministic port-snapping, and overlap validation.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::SimError;
use crate::schema::{
    ArenaConfig, MAX_ULTIMATE_DURATION_TICKS, MatchConfig, PortKind, PrefabKind, PrefabNode,
};
use crate::script::WeaponScriptEngine;
use crate::units::{MAX_ANGULAR_SPEED, MAX_LINEAR_SPEED};

/// Geometric tolerance in meters for overlap and boundary checks.
const GEOM_EPS: f32 = 1e-4;

/// Named snapping port exposed by a modular prefab.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PortSpec {
    /// Port identifier referenced by [`crate::PortConnection`].
    pub name: &'static str,
    /// Direction (`Entry` or `Exit`).
    pub kind: PortKind,
    /// Offset from the prefab center in local meters (before node rotation).
    pub local_offset: [f32; 2],
}

/// Prefab with resolved deterministic world coordinates in meters.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedPrefab {
    /// Stable node identifier.
    pub id: String,
    /// World center position `[x, y]` in meters.
    pub position: [f32; 2],
    /// World rotation in radians (counter-clockwise).
    pub rotation_rad: f32,
    /// Outer bounding radius in meters.
    pub bounding_radius: f32,
    /// Validated modular prefab definition.
    pub prefab: PrefabKind,
}

/// Validated, port-snapped arena ready to be instantiated in Rapier2D.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledArena {
    /// Arena slug identifier.
    pub arena_id: String,
    /// Total arena width in meters.
    pub width_meters: f32,
    /// Total arena height in meters.
    pub height_meters: f32,
    /// Gravity vector `[gx, gy]` in meters/second^2.
    pub gravity: [f32; 2],
    /// Deterministic map of resolved prefabs ordered by node ID.
    pub prefabs: BTreeMap<String, ResolvedPrefab>,
}

/// Returns the deterministic list of snapping ports supported by a prefab variant.
#[must_use]
pub fn prefab_ports(prefab: &PrefabKind) -> Vec<PortSpec> {
    match *prefab {
        PrefabKind::ColosseumRing {
            outer_radius,
            wall_thickness,
            ..
        } => {
            let inner_radius = (outer_radius - wall_thickness).max(0.0);
            let bay = inner_radius * 0.65;
            vec![
                PortSpec {
                    name: "entry_port",
                    kind: PortKind::Entry,
                    local_offset: [0.0, 0.0],
                },
                PortSpec {
                    name: "center",
                    kind: PortKind::Exit,
                    local_offset: [0.0, 0.0],
                },
                PortSpec {
                    name: "west_bay",
                    kind: PortKind::Exit,
                    local_offset: [-bay, 0.0],
                },
                PortSpec {
                    name: "east_bay",
                    kind: PortKind::Exit,
                    local_offset: [bay, 0.0],
                },
                PortSpec {
                    name: "north_bay",
                    kind: PortKind::Exit,
                    local_offset: [0.0, bay],
                },
                PortSpec {
                    name: "south_bay",
                    kind: PortKind::Exit,
                    local_offset: [0.0, -bay],
                },
            ]
        }
        PrefabKind::StoneSpawnPit { radius, .. } | PrefabKind::RotatingIronCog { radius, .. } => {
            vec![
                PortSpec {
                    name: "entry_port",
                    kind: PortKind::Entry,
                    local_offset: [0.0, 0.0],
                },
                PortSpec {
                    name: "exit_port",
                    kind: PortKind::Exit,
                    local_offset: [radius, 0.0],
                },
            ]
        }
    }
}

/// Validates an [`ArenaConfig`] and resolves all prefab coordinates via deterministic port-snapping.
///
/// # Errors
/// Returns [`SimError`] if dimensions are invalid/non-finite, node IDs collide, port connections
/// are invalid or cyclic, prefabs overlap or intersect a ring wall, prefabs exceed arena bounds,
/// or no `StoneSpawnPit` exists.
pub fn validate_and_compile_arena(config: &ArenaConfig) -> Result<CompiledArena, SimError> {
    validate_arena_header(config)?;
    let nodes_by_id = index_and_validate_nodes(&config.nodes)?;
    let incoming = validate_connections(config, &nodes_by_id)?;
    let prefabs = resolve_all_positions(&nodes_by_id, &incoming)?;

    validate_bounds(config, &prefabs)?;
    validate_no_overlaps(&prefabs)?;

    let has_spawn_pit = prefabs
        .values()
        .any(|p| matches!(p.prefab, PrefabKind::StoneSpawnPit { .. }));
    if !has_spawn_pit {
        return Err(SimError::MissingSpawnPit);
    }

    Ok(CompiledArena {
        arena_id: config.id.clone(),
        width_meters: config.width_meters,
        height_meters: config.height_meters,
        gravity: config.gravity,
        prefabs,
    })
}

/// Validates a complete [`MatchConfig`] (arena + all contestants) before physics initialization.
///
/// # Errors
/// Returns [`SimError`] if the arena fails validation or any contestant has invalid parameters,
/// duplicate IDs, or references a non-spawn prefab.
pub fn validate_match_config(config: &MatchConfig) -> Result<CompiledArena, SimError> {
    if !config.max_duration_secs.is_finite() || config.max_duration_secs <= 0.0 {
        return Err(SimError::InvalidDimensions {
            field: "max_duration_secs",
            value: config.max_duration_secs,
        });
    }

    let compiled = validate_and_compile_arena(&config.arena)?;
    let script_engine = WeaponScriptEngine::new();

    let mut seen_contestants = BTreeSet::new();
    for contestant in &config.contestants {
        if contestant.id.trim().is_empty() {
            return Err(SimError::InvalidContestant {
                id: contestant.id.clone(),
                reason: "contestant id must not be empty".to_owned(),
            });
        }
        if !seen_contestants.insert(contestant.id.as_str()) {
            return Err(SimError::InvalidContestant {
                id: contestant.id.clone(),
                reason: "duplicate contestant id".to_owned(),
            });
        }

        let spawn_node = compiled
            .prefabs
            .get(&contestant.spawn_node_id)
            .ok_or_else(|| SimError::InvalidContestant {
                id: contestant.id.clone(),
                reason: format!("unknown spawn_node_id `{}`", contestant.spawn_node_id),
            })?;

        let PrefabKind::StoneSpawnPit { radius, .. } = spawn_node.prefab else {
            return Err(SimError::InvalidContestant {
                id: contestant.id.clone(),
                reason: format!(
                    "spawn_node_id `{}` is not a stone_spawn_pit",
                    contestant.spawn_node_id
                ),
            });
        };

        validate_weapon_for_contestant(&contestant.id, &contestant.weapon, radius)?;
        if let Some(source) = &contestant.weapon.script_source {
            let _ = script_engine.compile(&contestant.weapon.id, source)?;
        }
    }

    Ok(compiled)
}

fn validate_arena_header(config: &ArenaConfig) -> Result<(), SimError> {
    if !config.width_meters.is_finite() || config.width_meters <= 0.0 {
        return Err(SimError::InvalidDimensions {
            field: "width_meters",
            value: config.width_meters,
        });
    }
    if !config.height_meters.is_finite() || config.height_meters <= 0.0 {
        return Err(SimError::InvalidDimensions {
            field: "height_meters",
            value: config.height_meters,
        });
    }
    if !config.gravity[0].is_finite() || !config.gravity[1].is_finite() {
        return Err(SimError::NonFiniteValue {
            context: "arena.gravity".to_owned(),
        });
    }
    Ok(())
}

fn index_and_validate_nodes(nodes: &[PrefabNode]) -> Result<BTreeMap<&str, &PrefabNode>, SimError> {
    let mut map = BTreeMap::new();
    for node in nodes {
        if !node.rotation_deg.is_finite() {
            return Err(SimError::NonFiniteValue {
                context: format!("node `{}`.rotation_deg", node.id),
            });
        }
        if let Some([x, y]) = node.anchor_position
            && (!x.is_finite() || !y.is_finite())
        {
            return Err(SimError::NonFiniteValue {
                context: format!("node `{}`.anchor_position", node.id),
            });
        }
        validate_prefab_params(&node.id, &node.prefab)?;
        if map.insert(node.id.as_str(), node).is_some() {
            return Err(SimError::DuplicateNodeId {
                id: node.id.clone(),
            });
        }
    }
    Ok(map)
}

fn validate_prefab_params(node_id: &str, prefab: &PrefabKind) -> Result<(), SimError> {
    match *prefab {
        PrefabKind::ColosseumRing {
            outer_radius,
            wall_thickness,
            segments,
        } => {
            if !outer_radius.is_finite() || outer_radius <= 0.0 {
                return Err(SimError::InvalidDimensions {
                    field: "outer_radius",
                    value: outer_radius,
                });
            }
            if !wall_thickness.is_finite()
                || wall_thickness <= 0.0
                || wall_thickness >= outer_radius
            {
                return Err(SimError::InvalidDimensions {
                    field: "wall_thickness",
                    value: wall_thickness,
                });
            }
            if segments < 8 {
                return Err(SimError::InvalidDimensions {
                    field: "segments",
                    value: f32::from(segments),
                });
            }
        }
        PrefabKind::StoneSpawnPit {
            radius,
            launch_speed,
        } => {
            if !radius.is_finite() || radius <= 0.0 {
                return Err(SimError::InvalidDimensions {
                    field: "radius",
                    value: radius,
                });
            }
            if !launch_speed.is_finite() || !(0.0..=MAX_LINEAR_SPEED).contains(&launch_speed) {
                return Err(SimError::NonFiniteValue {
                    context: format!("node `{node_id}`.launch_speed"),
                });
            }
        }
        PrefabKind::RotatingIronCog {
            radius,
            teeth,
            angular_speed,
            contact_damage,
        } => {
            if !radius.is_finite() || radius <= 0.0 {
                return Err(SimError::InvalidDimensions {
                    field: "radius",
                    value: radius,
                });
            }
            if teeth < 3 {
                return Err(SimError::InvalidDimensions {
                    field: "teeth",
                    value: f32::from(teeth),
                });
            }
            if !angular_speed.is_finite() || angular_speed.abs() > MAX_ANGULAR_SPEED {
                return Err(SimError::NonFiniteValue {
                    context: format!("node `{node_id}`.angular_speed"),
                });
            }
            if !contact_damage.is_finite() || contact_damage < 0.0 {
                return Err(SimError::InvalidDimensions {
                    field: "contact_damage",
                    value: contact_damage,
                });
            }
        }
    }
    Ok(())
}

struct ParentLink<'a> {
    parent_id: &'a str,
    parent_port_offset: [f32; 2],
    child_port_offset: [f32; 2],
}

fn validate_connections<'a>(
    config: &'a ArenaConfig,
    nodes_by_id: &BTreeMap<&'a str, &'a PrefabNode>,
) -> Result<BTreeMap<&'a str, ParentLink<'a>>, SimError> {
    let mut incoming: BTreeMap<&'a str, ParentLink<'a>> = BTreeMap::new();

    for conn in &config.connections {
        let from_node =
            nodes_by_id
                .get(conn.from_node.as_str())
                .ok_or_else(|| SimError::UnknownNodeId {
                    id: conn.from_node.clone(),
                })?;
        let to_node =
            nodes_by_id
                .get(conn.to_node.as_str())
                .ok_or_else(|| SimError::UnknownNodeId {
                    id: conn.to_node.clone(),
                })?;

        let from_port =
            find_port(&from_node.prefab, &conn.from_port).ok_or_else(|| SimError::UnknownPort {
                node_id: conn.from_node.clone(),
                port: conn.from_port.clone(),
            })?;
        let to_port =
            find_port(&to_node.prefab, &conn.to_port).ok_or_else(|| SimError::UnknownPort {
                node_id: conn.to_node.clone(),
                port: conn.to_port.clone(),
            })?;

        if from_port.kind != PortKind::Exit || to_port.kind != PortKind::Entry {
            return Err(SimError::PortTypeMismatch {
                from_node: conn.from_node.clone(),
                from_port: conn.from_port.clone(),
                to_node: conn.to_node.clone(),
                to_port: conn.to_port.clone(),
            });
        }

        if incoming
            .insert(
                conn.to_node.as_str(),
                ParentLink {
                    parent_id: conn.from_node.as_str(),
                    parent_port_offset: from_port.local_offset,
                    child_port_offset: to_port.local_offset,
                },
            )
            .is_some()
        {
            return Err(SimError::MultipleParents {
                node_id: conn.to_node.clone(),
            });
        }
    }

    Ok(incoming)
}

fn resolve_all_positions<'a>(
    nodes_by_id: &BTreeMap<&'a str, &'a PrefabNode>,
    incoming: &BTreeMap<&'a str, ParentLink<'a>>,
) -> Result<BTreeMap<String, ResolvedPrefab>, SimError> {
    let mut resolved: BTreeMap<String, ResolvedPrefab> = BTreeMap::new();

    // Seed all root nodes (nodes without an incoming port connection).
    for (&id, &node) in nodes_by_id {
        if !incoming.contains_key(id) {
            let pos = node
                .anchor_position
                .ok_or_else(|| SimError::MissingAnchorPosition {
                    node_id: node.id.clone(),
                })?;
            resolved.insert(
                node.id.clone(),
                ResolvedPrefab {
                    id: node.id.clone(),
                    position: pos,
                    rotation_rad: node.rotation_deg.to_radians(),
                    bounding_radius: prefab_bounding_radius(&node.prefab),
                    prefab: node.prefab.clone(),
                },
            );
        }
    }

    // Iteratively resolve port-snapped children in deterministic BTreeMap order.
    let max_passes = nodes_by_id.len();
    for _ in 0..max_passes {
        if resolved.len() == nodes_by_id.len() {
            break;
        }
        let mut progressed = false;
        for (&id, &node) in nodes_by_id {
            if resolved.contains_key(id) {
                continue;
            }
            if let Some(link) = incoming.get(id)
                && let Some(parent) = resolved.get(link.parent_id)
            {
                let parent_exit = rotate_2d(link.parent_port_offset, parent.rotation_rad);
                let child_rot = node.rotation_deg.to_radians();
                let child_entry = rotate_2d(link.child_port_offset, child_rot);
                let world_pos = [
                    parent.position[0] + parent_exit[0] - child_entry[0],
                    parent.position[1] + parent_exit[1] - child_entry[1],
                ];
                resolved.insert(
                    node.id.clone(),
                    ResolvedPrefab {
                        id: node.id.clone(),
                        position: world_pos,
                        rotation_rad: child_rot,
                        bounding_radius: prefab_bounding_radius(&node.prefab),
                        prefab: node.prefab.clone(),
                    },
                );
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }

    if resolved.len() != nodes_by_id.len() {
        for &id in nodes_by_id.keys() {
            if !resolved.contains_key(id) {
                return Err(SimError::CyclicGraph {
                    node_id: id.to_owned(),
                });
            }
        }
    }

    Ok(resolved)
}

fn validate_bounds(
    config: &ArenaConfig,
    prefabs: &BTreeMap<String, ResolvedPrefab>,
) -> Result<(), SimError> {
    let half_w = config.width_meters * 0.5;
    let half_h = config.height_meters * 0.5;

    for prefab in prefabs.values() {
        let r = prefab.bounding_radius;
        if prefab.position[0].abs() + r > half_w + GEOM_EPS
            || prefab.position[1].abs() + r > half_h + GEOM_EPS
        {
            return Err(SimError::OutOfArenaBounds {
                node_id: prefab.id.clone(),
            });
        }
    }
    Ok(())
}

fn validate_no_overlaps(prefabs: &BTreeMap<String, ResolvedPrefab>) -> Result<(), SimError> {
    let ordered: Vec<&ResolvedPrefab> = prefabs.values().collect();
    for (idx, first) in ordered.iter().enumerate() {
        for second in ordered.iter().skip(idx + 1) {
            check_pair_clearance(first, second)?;
        }
    }
    Ok(())
}

fn check_pair_clearance(a: &ResolvedPrefab, b: &ResolvedPrefab) -> Result<(), SimError> {
    let dx = b.position[0] - a.position[0];
    let dy = b.position[1] - a.position[1];
    let dist = dx.hypot(dy);

    match (&a.prefab, &b.prefab) {
        (
            PrefabKind::ColosseumRing {
                outer_radius,
                wall_thickness,
                ..
            },
            PrefabKind::StoneSpawnPit { .. } | PrefabKind::RotatingIronCog { .. },
        ) => check_ring_and_interior(a, *outer_radius, *wall_thickness, b, dist),
        (
            PrefabKind::StoneSpawnPit { .. } | PrefabKind::RotatingIronCog { .. },
            PrefabKind::ColosseumRing {
                outer_radius,
                wall_thickness,
                ..
            },
        ) => check_ring_and_interior(b, *outer_radius, *wall_thickness, a, dist),
        _ => {
            let min_dist = a.bounding_radius + b.bounding_radius;
            if dist + GEOM_EPS < min_dist {
                return Err(SimError::PrefabOverlap {
                    first_id: a.id.clone(),
                    second_id: b.id.clone(),
                    overlap_meters: min_dist - dist,
                });
            }
            Ok(())
        }
    }
}

fn check_ring_and_interior(
    ring: &ResolvedPrefab,
    outer_radius: f32,
    wall_thickness: f32,
    other: &ResolvedPrefab,
    dist: f32,
) -> Result<(), SimError> {
    let inner_radius = outer_radius - wall_thickness;
    let fits_inside = dist + other.bounding_radius <= inner_radius + GEOM_EPS;
    let fits_outside = dist >= outer_radius + other.bounding_radius - GEOM_EPS;
    if !fits_inside && !fits_outside {
        let overlap_in = (dist + other.bounding_radius) - inner_radius;
        let overlap_out = (outer_radius + other.bounding_radius) - dist;
        return Err(SimError::PrefabOverlap {
            first_id: ring.id.clone(),
            second_id: other.id.clone(),
            overlap_meters: overlap_in.min(overlap_out).max(0.0),
        });
    }
    Ok(())
}

fn validate_weapon_for_contestant(
    contestant_id: &str,
    weapon: &crate::schema::WeaponConfig,
    spawn_radius: f32,
) -> Result<(), SimError> {
    let check_pos = |val: f32, name: &str| -> Result<(), SimError> {
        if !val.is_finite() || val <= 0.0 {
            return Err(SimError::InvalidContestant {
                id: contestant_id.to_owned(),
                reason: format!("weapon.{name} must be finite and > 0 (got {val})"),
            });
        }
        Ok(())
    };

    check_pos(weapon.base_hp, "base_hp")?;
    check_pos(weapon.body_radius, "body_radius")?;
    check_pos(weapon.body_mass, "body_mass")?;
    check_pos(weapon.weapon_length, "weapon_length")?;
    check_pos(weapon.weapon_thickness, "weapon_thickness")?;
    check_pos(weapon.weapon_mass, "weapon_mass")?;
    check_pos(weapon.base_damage, "base_damage")?;

    if !weapon.restitution.is_finite() || !(0.0..=1.0).contains(&weapon.restitution) {
        return Err(SimError::InvalidContestant {
            id: contestant_id.to_owned(),
            reason: format!(
                "weapon.restitution must be in [0.0, 1.0] (got {})",
                weapon.restitution
            ),
        });
    }
    if !weapon.initial_angular_velocity.is_finite()
        || weapon.initial_angular_velocity.abs() > MAX_ANGULAR_SPEED
    {
        return Err(SimError::InvalidContestant {
            id: contestant_id.to_owned(),
            reason: format!(
                "weapon.initial_angular_velocity must be finite and <= {MAX_ANGULAR_SPEED}"
            ),
        });
    }
    if weapon.body_radius > spawn_radius + GEOM_EPS {
        return Err(SimError::InvalidContestant {
            id: contestant_id.to_owned(),
            reason: format!(
                "weapon.body_radius ({}) exceeds spawn pit radius ({spawn_radius})",
                weapon.body_radius
            ),
        });
    }
    if let Some(ult) = &weapon.ultimate {
        if ult.duration_ticks == 0 || ult.duration_ticks > MAX_ULTIMATE_DURATION_TICKS {
            return Err(SimError::InvalidContestant {
                id: contestant_id.to_owned(),
                reason: format!(
                    "weapon.ultimate.duration_ticks must be in 1..={MAX_ULTIMATE_DURATION_TICKS} (got {})",
                    ult.duration_ticks
                ),
            });
        }
        let check_rate = |val: f32, field: &str| -> Result<(), SimError> {
            if !val.is_finite() || !(0.0..=100.0).contains(&val) {
                return Err(SimError::InvalidContestant {
                    id: contestant_id.to_owned(),
                    reason: format!(
                        "weapon.ultimate.{field} must be finite and in [0.0, 100.0] (got {val})"
                    ),
                });
            }
            Ok(())
        };
        check_rate(ult.gauge_per_parry, "gauge_per_parry")?;
        check_rate(ult.gauge_per_impact, "gauge_per_impact")?;
        check_rate(ult.gauge_per_damage_taken, "gauge_per_damage_taken")?;
    }
    Ok(())
}

fn find_port(prefab: &PrefabKind, name: &str) -> Option<PortSpec> {
    prefab_ports(prefab).into_iter().find(|p| p.name == name)
}

fn prefab_bounding_radius(prefab: &PrefabKind) -> f32 {
    match *prefab {
        PrefabKind::ColosseumRing { outer_radius, .. } => outer_radius,
        PrefabKind::StoneSpawnPit { radius, .. } | PrefabKind::RotatingIronCog { radius, .. } => {
            radius
        }
    }
}

fn rotate_2d(v: [f32; 2], angle_rad: f32) -> [f32; 2] {
    let (sin, cos) = angle_rad.sin_cos();
    [v[0] * cos - v[1] * sin, v[0] * sin + v[1] * cos]
}
