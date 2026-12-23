//! Static clearance checks for disk-shaped runners in convex arenas.
use super::{CompiledArena, PrefabKind, ResolvedPrefab, SimError, boundary_inner_vertices};
use std::collections::{BTreeSet, VecDeque};

// Bound grid size independently of user-provided arena dimensions.
const CELLS: u16 = 64;

type Point = [f64; 2];
type Disk = (Point, f64);

struct Wall {
    normal: Point,
    dist: f64,
    label: String,
}

struct Region {
    // Outward unit normal, support distance, and boundary identifier of each inner wall.
    walls: Vec<Wall>,
    obstacles: Vec<Disk>,
    min: Point,
    max: Point,
}

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}

impl Region {
    fn from_arena(arena: &CompiledArena) -> Self {
        let w = f64::from(arena.width_meters) * 0.5;
        let h = f64::from(arena.height_meters) * 0.5;
        let arena_label = arena.arena_id.clone();
        let mut region = Self {
            walls: vec![
                Wall {
                    normal: [1., 0.],
                    dist: w,
                    label: arena_label.clone(),
                },
                Wall {
                    normal: [-1., 0.],
                    dist: w,
                    label: arena_label.clone(),
                },
                Wall {
                    normal: [0., 1.],
                    dist: h,
                    label: arena_label.clone(),
                },
                Wall {
                    normal: [0., -1.],
                    dist: h,
                    label: arena_label,
                },
            ],
            obstacles: Vec::new(),
            min: [-w, -h],
            max: [w, h],
        };
        for node in arena.prefabs.values() {
            if let PrefabKind::RotatingIronCog { radius, .. } = node.prefab {
                region
                    .obstacles
                    .push((node.position.map(f64::from), f64::from(radius)));
            }
            if let Some(vertices) =
                boundary_inner_vertices(&node.prefab, node.position, node.rotation_rad)
            {
                let mut min = [f64::INFINITY; 2];
                let mut max = [f64::NEG_INFINITY; 2];
                for &[x, y] in &vertices {
                    min = [min[0].min(f64::from(x)), min[1].min(f64::from(y))];
                    max = [max[0].max(f64::from(x)), max[1].max(f64::from(y))];
                }
                region.min = [region.min[0].max(min[0]), region.min[1].max(min[1])];
                region.max = [region.max[0].min(max[0]), region.max[1].min(max[1])];
                for (a, b) in vertices.iter().zip(vertices.iter().cycle().skip(1)) {
                    let [dx, dy] = sub(b.map(f64::from), a.map(f64::from));
                    let length = dx.hypot(dy);
                    if length > 0.0 {
                        let normal = [dy / length, -dx / length];
                        region.walls.push(Wall {
                            normal,
                            dist: dot(a.map(f64::from), normal),
                            label: node.id.clone(),
                        });
                    }
                }
            }
        }
        region
    }

    fn outside_barrier(&self, p: Point, radius: f64) -> Option<&str> {
        let eps = f64::from(super::GEOM_EPS);
        self.walls
            .iter()
            .find(|wall| dot(p, wall.normal) + radius > wall.dist + eps)
            .map(|wall| wall.label.as_str())
    }

    fn inside(&self, p: Point, radius: f64) -> bool {
        self.outside_barrier(p, radius).is_none()
    }

    // Endpoints inside a convex boundary imply the entire straight segment stays inside.
    // Check the swept runner disk, so even obstacles thinner than a grid cell block a step.
    fn clear(&self, a: Point, b: Point, radius: f64) -> bool {
        let edge = sub(b, a);
        let len_sq = dot(edge, edge);
        self.obstacles.iter().all(|&(center, r)| {
            let delta = sub(center, a);
            let t = if len_sq > 0.0 {
                (dot(delta, edge) / len_sq).clamp(0., 1.)
            } else {
                0.
            };
            let nearest = [delta[0] - t * edge[0], delta[1] - t * edge[1]];
            dot(nearest, nearest) > (r + radius).powi(2)
        })
    }

    fn connected(&self, start: Point, goal: Point, radius: f64) -> bool {
        if self.clear(start, goal, radius) {
            return true;
        }
        let center = |x: u16, y: u16| {
            let uv = [x, y].map(|i| (f64::from(i) + 0.5) / f64::from(CELLS));
            [
                self.min[0] + uv[0] * (self.max[0] - self.min[0]),
                self.min[1] + uv[1] * (self.max[1] - self.min[1]),
            ]
        };
        let mut queue = VecDeque::new();
        let mut seen = BTreeSet::new();
        for x in 0..CELLS {
            for y in 0..CELLS {
                let p = center(x, y);
                if self.inside(p, radius) && self.clear(start, p, radius) {
                    if self.clear(p, goal, radius) {
                        return true;
                    }
                    queue.push_back((x, y));
                    seen.insert((x, y));
                }
            }
        }
        while let Some((x, y)) = queue.pop_front() {
            let p = center(x, y);
            for (nx, ny) in [
                (x.saturating_sub(1), y),
                (x + 1, y),
                (x, y.saturating_sub(1)),
                (x, y + 1),
            ] {
                if nx >= CELLS || ny >= CELLS || seen.contains(&(nx, ny)) {
                    continue;
                }
                let next = center(nx, ny);
                if self.inside(next, radius) && self.clear(p, next, radius) {
                    if self.clear(next, goal, radius) {
                        return true;
                    }
                    seen.insert((nx, ny));
                    queue.push_back((nx, ny));
                }
            }
        }
        false
    }
}

pub(super) fn validate_routes(
    arena: &CompiledArena,
    spawns: &[(&ResolvedPrefab, f32)],
) -> Result<(), SimError> {
    let Some(&(anchor, _)) = spawns.iter().max_by(|a, b| a.1.total_cmp(&b.1)) else {
        return Ok(());
    };
    // Use the largest runner's pit as the common destination. Each runner travels with
    // its own effective radius, including Boss Raid size overrides.
    let region = Region::from_arena(arena);
    for &(spawn, radius) in spawns {
        let start = spawn.position.map(f64::from);
        if let Some(barrier) = region.outside_barrier(start, f64::from(radius)) {
            return Err(SimError::UnreachableSpawn {
                spawn: spawn.id.clone(),
                barrier: barrier.to_owned(),
            });
        }
        if !region.connected(start, anchor.position.map(f64::from), f64::from(radius)) {
            let barrier = if spawn.id == anchor.id {
                arena.arena_id.clone()
            } else {
                anchor.id.clone()
            };
            return Err(SimError::UnreachableSpawn {
                spawn: spawn.id.clone(),
                barrier,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn anchor_failing_interior_check_does_not_reference_itself_as_barrier() {
        let mut prefabs = BTreeMap::new();
        prefabs.insert(
            String::from("ring_main"),
            ResolvedPrefab {
                id: String::from("ring_main"),
                position: [0.0, 0.0],
                rotation_rad: 0.0,
                bounding_radius: 6.5,
                prefab: PrefabKind::ColosseumRing {
                    outer_radius: 6.5,
                    wall_thickness: 0.5,
                    segments: 10,
                },
            },
        );
        let anchor_spawn = ResolvedPrefab {
            id: String::from("spawn_boss"),
            position: [5.5, 0.0],
            rotation_rad: 0.0,
            bounding_radius: 1.2,
            prefab: PrefabKind::StoneSpawnPit {
                radius: 1.2,
                launch_speed: 8.0,
            },
        };
        let other_spawn = ResolvedPrefab {
            id: String::from("spawn_raider"),
            position: [-3.0, 0.0],
            rotation_rad: 0.0,
            bounding_radius: 0.8,
            prefab: PrefabKind::StoneSpawnPit {
                radius: 0.8,
                launch_speed: 8.0,
            },
        };
        prefabs.insert(anchor_spawn.id.clone(), anchor_spawn.clone());
        prefabs.insert(other_spawn.id.clone(), other_spawn.clone());

        let arena = CompiledArena {
            arena_id: String::from("test_colosseum"),
            width_meters: 24.0,
            height_meters: 13.5,
            gravity: [0.0, 0.0],
            prefabs,
        };

        let err = validate_routes(&arena, &[(&anchor_spawn, 1.15), (&other_spawn, 0.5)])
            .expect_err("anchor extending past inner wall must be rejected");
        match err {
            SimError::UnreachableSpawn { spawn, barrier } => {
                assert_eq!(spawn, "spawn_boss");
                assert_ne!(
                    barrier, "spawn_boss",
                    "anchor interior failure must not report itself as the barrier"
                );
            }
            other => panic!("expected UnreachableSpawn, got: {other:?}"),
        }
    }
}
