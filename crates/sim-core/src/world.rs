//! Deterministic 2D physics simulation world backed by Rapier2D (`enhanced-determinism`).

use std::collections::BTreeMap;
use std::f32::consts::TAU;

use rand::RngExt;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;
use rapier2d::prelude::{
    CCDSolver, ColliderBuilder, ColliderSet, DefaultBroadPhase, Group, ImpulseJointSet,
    IntegrationParameters, InteractionGroups, InteractionTestMode, IslandManager,
    MultibodyJointSet, NarrowPhase, PhysicsPipeline, RigidBodyBuilder, RigidBodyHandle,
    RigidBodySet, SoftBodySet, Vector,
};

use crate::error::SimError;
use crate::prefab::{CompiledArena, ResolvedPrefab, validate_match_config};
use crate::schema::{MatchConfig, PrefabKind};
use crate::snapshot::{BodySnapshot, PrefabSnapshot, RenderSnapshot};
use crate::units::{
    FIXED_DT, MAX_ANGULAR_SPEED, MAX_LINEAR_SPEED, SUBSTEP_DT, SUBSTEPS_PER_TICK, sanitize_finite,
};

/// Collision bitmask for static arena walls (`ColosseumRing` segments and bounds).
pub const GROUP_ARENA_WALL: u32 = 0b0001;

/// Collision bitmask for dynamic arena hazards (`RotatingIronCog`).
pub const GROUP_ARENA_HAZARD: u32 = 0b0010;

/// Collision bitmask for dynamic runner bodies.
pub const GROUP_RUNNER_BODY: u32 = 0b0100;

/// Collision bitmask for active weapon blades (reserved for Milestone 2 combat).
pub const GROUP_WEAPON_BLADE: u32 = 0b1000;

struct RunnerState {
    body_handle: RigidBodyHandle,
    hp: f32,
    max_hp: f32,
    weapon_angle: f32,
    weapon_angular_velocity: f32,
    eliminated: bool,
}

struct DynamicPrefabState {
    body_handle: RigidBodyHandle,
}

/// Headless, deterministic 2D physics simulation world.
///
/// All entity registries use [`BTreeMap`] (zero `HashMap` iteration) and all randomness flows
/// through a single [`ChaCha8Rng`] seeded from [`MatchConfig::seed`].
pub struct SimulationWorld {
    gravity: Vector,
    integration_parameters: IntegrationParameters,
    physics_pipeline: PhysicsPipeline,
    island_manager: IslandManager,
    broad_phase: DefaultBroadPhase,
    narrow_phase: NarrowPhase,
    rigid_body_set: RigidBodySet,
    collider_set: ColliderSet,
    impulse_joint_set: ImpulseJointSet,
    multibody_joint_set: MultibodyJointSet,
    soft_body_set: SoftBodySet,
    ccd_solver: CCDSolver,
    rng: ChaCha8Rng,
    runners: BTreeMap<String, RunnerState>,
    dynamic_prefabs: BTreeMap<String, DynamicPrefabState>,
    static_prefabs: BTreeMap<String, ResolvedPrefab>,
    tick: u64,
}

impl SimulationWorld {
    /// Validates `config` and constructs a deterministic simulation world ready at tick `0`.
    ///
    /// # Errors
    /// Returns [`SimError`] if the arena prefab graph or any contestant configuration is invalid.
    pub fn try_new(config: &MatchConfig) -> Result<Self, SimError> {
        let compiled = validate_match_config(config)?;
        let mut rng = ChaCha8Rng::seed_from_u64(config.seed);

        let mut rigid_body_set = RigidBodySet::new();
        let mut collider_set = ColliderSet::new();
        let mut dynamic_prefabs = BTreeMap::new();
        let mut static_prefabs = BTreeMap::new();

        spawn_arena_prefabs(
            &compiled,
            &mut rigid_body_set,
            &mut collider_set,
            &mut dynamic_prefabs,
            &mut static_prefabs,
        );

        let runners = spawn_contestants(
            config,
            &compiled,
            &mut rng,
            &mut rigid_body_set,
            &mut collider_set,
        )?;

        let integration_parameters = IntegrationParameters {
            dt: SUBSTEP_DT,
            ..IntegrationParameters::default()
        };

        Ok(Self {
            gravity: Vector::new(compiled.gravity[0], compiled.gravity[1]),
            integration_parameters,
            physics_pipeline: PhysicsPipeline::new(),
            island_manager: IslandManager::new(),
            broad_phase: DefaultBroadPhase::new(),
            narrow_phase: NarrowPhase::new(),
            rigid_body_set,
            collider_set,
            impulse_joint_set: ImpulseJointSet::new(),
            multibody_joint_set: MultibodyJointSet::new(),
            soft_body_set: SoftBodySet::new(),
            ccd_solver: CCDSolver::new(),
            rng,
            runners,
            dynamic_prefabs,
            static_prefabs,
            tick: 0,
        })
    }

    /// Returns the current monotonic simulation tick count.
    #[must_use]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Advances the simulation by one fixed 60 Hz tick (`SUBSTEPS_PER_TICK` physics substeps).
    pub fn step_tick(&mut self) -> RenderSnapshot {
        let physics_hooks = ();
        let event_handler = ();

        for _ in 0..SUBSTEPS_PER_TICK {
            self.physics_pipeline.step(
                self.gravity,
                &self.integration_parameters,
                &mut self.island_manager,
                &mut self.broad_phase,
                &mut self.narrow_phase,
                &mut self.rigid_body_set,
                &mut self.collider_set,
                &mut self.impulse_joint_set,
                &mut self.multibody_joint_set,
                &mut self.soft_body_set,
                &mut self.ccd_solver,
                &physics_hooks,
                &event_handler,
            );

            self.clamp_runner_velocities_and_advance_weapons();
        }

        self.tick = self.tick.saturating_add(1);
        self.snapshot()
    }

    /// Advances the simulation by `count` fixed ticks and returns the final [`RenderSnapshot`].
    pub fn step_ticks(&mut self, count: u64) -> RenderSnapshot {
        for _ in 0..count {
            let _ = self.step_tick();
        }
        self.snapshot()
    }

    /// Captures a deterministic [`RenderSnapshot`] of the current simulation state.
    #[must_use]
    pub fn snapshot(&self) -> RenderSnapshot {
        let mut bodies = Vec::with_capacity(self.runners.len());
        for (id, runner) in &self.runners {
            if let Some(rb) = self.rigid_body_set.get(runner.body_handle) {
                let pos = rb.translation();
                let vel = rb.linvel();
                bodies.push(BodySnapshot {
                    id: id.clone(),
                    position: [pos.x, pos.y],
                    velocity: [vel.x, vel.y],
                    rotation_rad: rb.rotation().angle(),
                    weapon_angle: runner.weapon_angle,
                    angular_velocity: rb.angvel(),
                    hp: runner.hp,
                    max_hp: runner.max_hp,
                    eliminated: runner.eliminated,
                });
            }
        }

        // Merge static and dynamic prefabs into a single BTreeMap-sorted Vec by node ID.
        let mut prefab_map = BTreeMap::new();
        for (id, prefab) in &self.static_prefabs {
            prefab_map.insert(
                id.as_str(),
                PrefabSnapshot {
                    id: id.clone(),
                    position: prefab.position,
                    rotation_rad: prefab.rotation_rad,
                },
            );
        }
        for (id, dyn_prefab) in &self.dynamic_prefabs {
            if let Some(rb) = self.rigid_body_set.get(dyn_prefab.body_handle) {
                let pos = rb.translation();
                prefab_map.insert(
                    id.as_str(),
                    PrefabSnapshot {
                        id: id.clone(),
                        position: [pos.x, pos.y],
                        rotation_rad: rb.rotation().angle(),
                    },
                );
            }
        }

        let prefabs = prefab_map.into_values().collect();
        #[allow(clippy::cast_precision_loss)]
        let elapsed_secs = (self.tick as f32) * FIXED_DT;

        RenderSnapshot {
            tick: self.tick,
            elapsed_secs,
            bodies,
            prefabs,
        }
    }

    /// Computes the canonical SHA-256 hex digest of the current simulation state.
    #[must_use]
    pub fn state_hash_sha256(&self) -> String {
        self.snapshot().state_hash_sha256()
    }

    /// Exposes the deterministic PRNG for future subsystems (combat micro-jitter, Rhai hooks).
    #[must_use]
    pub const fn rng_mut(&mut self) -> &mut ChaCha8Rng {
        &mut self.rng
    }

    fn clamp_runner_velocities_and_advance_weapons(&mut self) {
        for runner in self.runners.values_mut() {
            if let Some(rb) = self.rigid_body_set.get_mut(runner.body_handle) {
                let vel = rb.linvel();
                let speed = vel.x.hypot(vel.y);
                if !speed.is_finite() {
                    rb.set_linvel(Vector::new(0.0, 0.0), true);
                } else if speed > MAX_LINEAR_SPEED {
                    let scale = MAX_LINEAR_SPEED / speed;
                    rb.set_linvel(Vector::new(vel.x * scale, vel.y * scale), true);
                }

                let angvel = sanitize_finite(rb.angvel(), -MAX_ANGULAR_SPEED, MAX_ANGULAR_SPEED)
                    .unwrap_or(0.0);
                rb.set_angvel(angvel, true);
            }

            let next_angle =
                (runner.weapon_angle + runner.weapon_angular_velocity * SUBSTEP_DT).rem_euclid(TAU);
            if next_angle.is_finite() {
                runner.weapon_angle = next_angle;
            }
        }
    }
}

fn spawn_arena_prefabs(
    compiled: &CompiledArena,
    rigid_body_set: &mut RigidBodySet,
    collider_set: &mut ColliderSet,
    dynamic_prefabs: &mut BTreeMap<String, DynamicPrefabState>,
    static_prefabs: &mut BTreeMap<String, ResolvedPrefab>,
) {
    let wall_groups = InteractionGroups::new(
        Group::from_bits_truncate(GROUP_ARENA_WALL),
        Group::from_bits_truncate(GROUP_RUNNER_BODY | GROUP_WEAPON_BLADE),
        InteractionTestMode::And,
    );
    let hazard_groups = InteractionGroups::new(
        Group::from_bits_truncate(GROUP_ARENA_HAZARD),
        Group::from_bits_truncate(GROUP_RUNNER_BODY | GROUP_WEAPON_BLADE),
        InteractionTestMode::And,
    );

    for (id, resolved) in &compiled.prefabs {
        match resolved.prefab {
            PrefabKind::ColosseumRing {
                outer_radius,
                wall_thickness,
                segments,
            } => {
                spawn_colosseum_ring(
                    resolved,
                    outer_radius,
                    wall_thickness,
                    segments,
                    wall_groups,
                    collider_set,
                );
                static_prefabs.insert(id.clone(), resolved.clone());
            }
            PrefabKind::StoneSpawnPit { .. } => {
                static_prefabs.insert(id.clone(), resolved.clone());
            }
            PrefabKind::RotatingIronCog {
                radius,
                teeth,
                angular_speed,
                ..
            } => {
                let handle = spawn_rotating_cog(
                    resolved,
                    radius,
                    teeth,
                    angular_speed,
                    hazard_groups,
                    rigid_body_set,
                    collider_set,
                );
                dynamic_prefabs.insert(
                    id.clone(),
                    DynamicPrefabState {
                        body_handle: handle,
                    },
                );
            }
        }
    }
}

fn spawn_colosseum_ring(
    resolved: &ResolvedPrefab,
    outer_radius: f32,
    wall_thickness: f32,
    segments: u16,
    groups: InteractionGroups,
    collider_set: &mut ColliderSet,
) {
    let count = usize::from(segments);
    let mid_radius = outer_radius - (wall_thickness * 0.5);
    let step = TAU / f32::from(segments);
    // Slight chord overlap prevents micro-gaps between adjacent wall segments.
    let half_chord = (mid_radius * (step * 0.5).sin()) + (wall_thickness * 0.15);
    let half_thick = wall_thickness * 0.5;

    for idx in 0..count {
        let idx_u16 = u16::try_from(idx).unwrap_or(0);
        let theta = resolved.rotation_rad + (f32::from(idx_u16) * step);
        let (sin_t, cos_t) = theta.sin_cos();
        let cx = resolved.position[0] + mid_radius * cos_t;
        let cy = resolved.position[1] + mid_radius * sin_t;

        let collider = ColliderBuilder::cuboid(half_thick, half_chord)
            .translation(Vector::new(cx, cy))
            .rotation(theta)
            .restitution(0.85)
            .friction(0.15)
            .collision_groups(groups)
            .build();
        collider_set.insert(collider);
    }
}

fn spawn_rotating_cog(
    resolved: &ResolvedPrefab,
    radius: f32,
    teeth: u8,
    angular_speed: f32,
    groups: InteractionGroups,
    rigid_body_set: &mut RigidBodySet,
    collider_set: &mut ColliderSet,
) -> RigidBodyHandle {
    let body = RigidBodyBuilder::kinematic_velocity_based()
        .translation(Vector::new(resolved.position[0], resolved.position[1]))
        .rotation(resolved.rotation_rad)
        .angvel(angular_speed)
        .build();
    let handle = rigid_body_set.insert(body);

    let hub_radius = radius * 0.72;
    let hub = ColliderBuilder::ball(hub_radius)
        .restitution(0.95)
        .friction(0.1)
        .collision_groups(groups)
        .build();
    collider_set.insert_with_parent(hub, handle, rigid_body_set);

    let tooth_half_len = (radius - hub_radius) * 0.55;
    let tooth_half_width = (radius * 0.14).max(0.08);
    let tooth_center_r = hub_radius + tooth_half_len * 0.65;
    let step = TAU / f32::from(teeth);

    for idx in 0..teeth {
        let theta = f32::from(idx) * step;
        let (sin_t, cos_t) = theta.sin_cos();
        let tooth = ColliderBuilder::cuboid(tooth_half_len, tooth_half_width)
            .translation(Vector::new(tooth_center_r * cos_t, tooth_center_r * sin_t))
            .rotation(theta)
            .restitution(0.95)
            .friction(0.1)
            .collision_groups(groups)
            .build();
        collider_set.insert_with_parent(tooth, handle, rigid_body_set);
    }

    handle
}

fn spawn_contestants(
    config: &MatchConfig,
    compiled: &CompiledArena,
    rng: &mut ChaCha8Rng,
    rigid_body_set: &mut RigidBodySet,
    collider_set: &mut ColliderSet,
) -> Result<BTreeMap<String, RunnerState>, SimError> {
    let body_groups = InteractionGroups::new(
        Group::from_bits_truncate(GROUP_RUNNER_BODY),
        Group::from_bits_truncate(
            GROUP_ARENA_WALL | GROUP_ARENA_HAZARD | GROUP_RUNNER_BODY | GROUP_WEAPON_BLADE,
        ),
        InteractionTestMode::And,
    );

    // Sort contestants deterministically by ID before consuming PRNG draws.
    let mut ordered_contestants = BTreeMap::new();
    for contestant in &config.contestants {
        ordered_contestants.insert(contestant.id.as_str(), contestant);
    }

    let mut runners = BTreeMap::new();
    for (&id, contestant) in &ordered_contestants {
        let spawn_node = compiled
            .prefabs
            .get(&contestant.spawn_node_id)
            .ok_or_else(|| SimError::UnknownNodeId {
                id: contestant.spawn_node_id.clone(),
            })?;

        let launch_speed = match spawn_node.prefab {
            PrefabKind::StoneSpawnPit { launch_speed, .. } => launch_speed,
            _ => 0.0,
        };

        // Perturb spawn launch direction deterministically via ChaCha8Rng.
        let jitter_rad: f32 = rng.random_range(-0.35_f32..=0.35_f32);
        let launch_angle = spawn_node.rotation_rad + jitter_rad;
        let (sin_a, cos_a) = launch_angle.sin_cos();
        let init_vel = Vector::new(launch_speed * cos_a, launch_speed * sin_a);

        let rb = RigidBodyBuilder::dynamic()
            .translation(Vector::new(spawn_node.position[0], spawn_node.position[1]))
            .linvel(init_vel)
            .ccd_enabled(true)
            .linear_damping(0.05)
            .angular_damping(0.05)
            .build();
        let handle = rigid_body_set.insert(rb);

        let collider = ColliderBuilder::ball(contestant.weapon.body_radius)
            .mass(contestant.weapon.body_mass)
            .restitution(contestant.weapon.restitution)
            .friction(0.1)
            .collision_groups(body_groups)
            .build();
        collider_set.insert_with_parent(collider, handle, rigid_body_set);

        let initial_weapon_angle: f32 = rng.random_range(0.0_f32..TAU);

        runners.insert(
            id.to_owned(),
            RunnerState {
                body_handle: handle,
                hp: contestant.weapon.base_hp,
                max_hp: contestant.weapon.base_hp,
                weapon_angle: initial_weapon_angle,
                weapon_angular_velocity: contestant.weapon.initial_angular_velocity,
                eliminated: false,
            },
        );
    }

    Ok(runners)
}
