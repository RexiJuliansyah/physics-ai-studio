//! Deterministic 2D physics simulation world backed by Rapier2D (`enhanced-determinism`)
//! with active weapon colliders, combat resolution, and sandboxed Rhai hooks.

use std::collections::{BTreeMap, BTreeSet};
use std::f32::consts::{FRAC_PI_2, PI, SQRT_2, TAU};
use std::sync::Arc;

use rand::RngExt;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;
use rapier2d::prelude::{
    ActiveEvents, CCDSolver, CoefficientCombineRule, ColliderBuilder, ColliderHandle, ColliderSet,
    DefaultBroadPhase, Group, ImpulseJointSet, IntegrationParameters, InteractionGroups,
    InteractionTestMode, IslandManager, MultibodyJointSet, NarrowPhase, PhysicsPipeline,
    RigidBodyBuilder, RigidBodyHandle, RigidBodySet, SharedShape, SoftBodySet, Vector,
};

use crate::combat::{
    ColliderEntity, CollisionCollector, DEFAULT_IMPACT_HITSTOP_TICKS, DEFAULT_PARRY_HITSTOP_TICKS,
    HAZARD_COOLDOWN_SUBSTEPS, HAZARD_PUSH_IMPULSE, HIT_INVULN_SUBSTEPS, PARRY_COOLDOWN_SUBSTEPS,
    PARRY_RECOIL_IMPULSE, WALL_BOUNCE_COOLDOWN_SUBSTEPS, canonical_pair, compute_knockback_impulse,
    compute_parry_angular_velocity, normalize_or_fallback,
};
use crate::error::SimError;
use crate::hunter::CompiledMatch;
use crate::prefab::{
    CompiledArena, ResolvedPrefab, chamfered_square_half_planes_local,
    chamfered_square_inner_params, chamfered_square_world_vertices, rotate_2d,
};
use crate::projectile::{
    ARCANE_ESCALATION_DAMAGE_STEP, ARCANE_ESCALATION_RADIUS_STEP,
    MAX_ACTIVE_ARCANE_ORBS_PER_RUNNER, MAX_ACTIVE_PROJECTILES, MAX_ARCANE_ESCALATION_BOUNCES,
    MAX_PROJECTILE_DAMAGE, MAX_PROJECTILE_RADIUS, MAX_PROJECTILES_PER_RUNNER_PER_TICK,
    PROJECTILE_HIT_GAUGE_FRACTION, PROJECTILE_KNOCKBACK_IMPULSE, PROJECTILE_PARRY_GAUGE_BONUS,
    PROJECTILE_VOLLEY_SPREAD_RAD, ProjectileKind, ProjectileSpawnRequest, ProjectileState,
    point_to_segment_dist_sq, reflect_velocity, segment_to_segment_dist_sq,
};
use crate::schema::{
    DEFAULT_HP_SIZE_ALPHA, FighterOverride, FighterRole, MAX_FIGHTER_SIZE_SCALE,
    MIN_FIGHTER_SIZE_SCALE, MatchConfig, PhysicsProfile, PrefabKind, UltimateMode, WeaponArchetype,
    is_exact_f32, is_exact_one,
};
use crate::script::{
    CompiledWeaponScript, MAX_EFFECTIVE_DAMAGE, MAX_SCRIPT_PROJECTILE_DAMAGE_BONUS,
    MAX_WEAPON_SCALE, MIN_EFFECTIVE_DAMAGE, MIN_WEAPON_SCALE, SanitizedScriptActions, ScriptHook,
    ScriptRunOutcome, ScriptStateSnapshot, WeaponScriptEngine,
};
use crate::signature::{
    ActiveSignatureState, SIGNATURE_MICRO_IFRAME_TICKS, SignatureEffectSnapshot, SignatureKind,
    SignaturePhase, SignatureProjectileMeta, circle_in_cone, multi_hit_decay,
    steer_velocity_toward,
};
use crate::snapshot::{
    BodySnapshot, MatchStats, PrefabSnapshot, RenderSnapshot, ScriptDiagnostic, SimEvent,
};
use crate::units::{
    FIXED_DT, MAX_ANGULAR_SPEED, MAX_LINEAR_SPEED, SUBSTEP_DT, SUBSTEPS_PER_TICK, sanitize_finite,
};

/// Collision bitmask for static arena walls (`ColosseumRing` segments and bounds).
pub const GROUP_ARENA_WALL: u32 = 0b0001;

/// Collision bitmask for dynamic arena hazards (`RotatingIronCog`).
pub const GROUP_ARENA_HAZARD: u32 = 0b0010;

/// Collision bitmask for dynamic runner bodies.
pub const GROUP_RUNNER_BODY: u32 = 0b0100;

/// Collision bitmask for active weapon blades.
pub const GROUP_WEAPON_BLADE: u32 = 0b1000;

/// Minimum angular speed magnitude preserved when reverting negative `add_spin_speed` deltas.
const MIN_WEAPON_SPIN_SPEED: f32 = 1.0;

// `PhysicsProfile::Bouncy` tuning constants (gravity stays at `arena.gravity`, e.g. `[0.0, -4.5]`).
const BOUNCY_WALL_RESTITUTION: f32 = 1.00;
const BOUNCY_WALL_FRICTION: f32 = 0.02;
const BOUNCY_COG_RESTITUTION: f32 = 1.01;
const BOUNCY_COG_FRICTION: f32 = 0.02;
const BOUNCY_BODY_RESTITUTION_FLOOR: f32 = 0.95;
const BOUNCY_BODY_FRICTION: f32 = 0.02;
const BOUNCY_LINEAR_DAMPING: f32 = 0.02;
const BOUNCY_MIN_SPEED: f32 = 7.0;
const BOUNCY_MAX_SPEED: f32 = 13.5;
const BOUNCY_SPEED_FLOOR_BLEND: f32 = 0.15;
const BOUNCY_BODY_BOUNCE_COOLDOWN_SUBSTEPS: u32 = 4;
const BOUNCY_BODY_SEPARATION_DV: f32 = 2.8;
const TEAMMATE_SOFT_SEPARATION_FACTOR: f32 = 0.60;
const BOUNCY_BODY_SEPARATION_MAX_IMPULSE: f32 = 18.0;
const BOUNCY_SHALLOW_STREAK_WINDOW_TICKS: u64 = 60;

struct RunnerOverrideState {
    passive_enabled: bool,
    passive_scaling_mult: f32,
    damage_mult: f32,
    bonus_damage_mult: f32,
    heal_mult: f32,
    self_damage_mult: f32,
    wall_slam_damage_mult: f32,
    thorns_mult: f32,
    max_weapon_scale_override: Option<f32>,
    projectile_cap_override: Option<usize>,
    enrage_hp_threshold: Option<f32>,
    enrage_spin_mult: f32,
    enrage_ult_gain_mult: f32,
    enraged: bool,
}

struct RunnerState {
    body_handle: RigidBodyHandle,
    body_collider: ColliderHandle,
    weapon_collider: ColliderHandle,
    archetype: WeaponArchetype,
    body_radius: f32,
    body_mass: f32,
    base_weapon_length: f32,
    weapon_thickness: f32,
    weapon_mass: f32,
    base_damage: f32,
    passive_damage_bonus: f32,
    ult_damage_bonus: f32,
    passive_scale_bonus: f32,
    ult_scale_bonus: f32,
    passive_scale_cap: f32,
    total_scale_cap: f32,
    weapon_scale: f32,
    current_damage: f32,
    stacks: u32,
    damage_dealt: f32,
    parry_count: u32,
    hp: f32,
    max_hp: f32,
    weapon_angle: f32,
    spin_sign: f32,
    passive_spin_mag: f32,
    ult_spin_bonus: f32,
    passive_spin_cap: f32,
    total_spin_cap: f32,
    weapon_angular_velocity: f32,
    damage_reduction: f32,
    body_thorns: f32,
    projectile_damage_bonus: f32,
    eliminated: bool,
    ultimate_enabled: bool,
    ultimate_name: String,
    ultimate_duration_ticks: u32,
    gauge_per_parry: f32,
    gauge_per_impact: f32,
    gauge_per_damage_taken: f32,
    ultimate_gauge: f32,
    ultimate_active_ticks: u32,
    ultimate_activations: u32,
    team_id: Option<u8>,
    role: FighterRole,
    min_speed: f32,
    max_speed: f32,
    ov: RunnerOverrideState,
    signature: Option<ActiveSignatureState>,
    script: Option<Arc<CompiledWeaponScript>>,
    script_disabled: bool,
}

impl RunnerState {
    fn effective_weapon_thickness(&self) -> f32 {
        if matches!(
            self.archetype,
            WeaponArchetype::HeavyCrush | WeaponArchetype::Shield
        ) {
            self.weapon_thickness * self.weapon_scale
        } else {
            self.weapon_thickness
        }
    }

    fn recompute_effective_stats(&mut self) {
        self.current_damage =
            (self.base_damage + self.passive_damage_bonus + self.ult_damage_bonus)
                .clamp(MIN_EFFECTIVE_DAMAGE, MAX_EFFECTIVE_DAMAGE);
        let max_passive_scale_bonus = (self.passive_scale_cap - 1.0).max(MIN_WEAPON_SCALE - 1.0);
        self.passive_scale_bonus = self
            .passive_scale_bonus
            .clamp(MIN_WEAPON_SCALE - 1.0, max_passive_scale_bonus);
        self.weapon_scale = (1.0 + self.passive_scale_bonus + self.ult_scale_bonus)
            .clamp(MIN_WEAPON_SCALE, self.total_scale_cap);
        self.passive_spin_mag = self.passive_spin_mag.clamp(0.0, self.passive_spin_cap);
        let raw_eff_spin_mag =
            (self.passive_spin_mag + self.ult_spin_bonus).clamp(0.0, self.total_spin_cap);
        let eff_spin_mag = if self.ov.enraged && !is_exact_one(self.ov.enrage_spin_mult) {
            (raw_eff_spin_mag * self.ov.enrage_spin_mult).clamp(0.0, MAX_ANGULAR_SPEED)
        } else {
            raw_eff_spin_mag
        };
        self.weapon_angular_velocity = sanitize_finite(
            self.spin_sign * eff_spin_mag,
            -MAX_ANGULAR_SPEED,
            MAX_ANGULAR_SPEED,
        )
        .unwrap_or(0.0);
    }

    fn clear_ultimate_bonuses(&mut self) {
        self.ult_damage_bonus = 0.0;
        self.ult_spin_bonus = 0.0;
        self.ult_scale_bonus = 0.0;
        self.damage_reduction = 0.0;
        self.body_thorns = 0.0;
        self.recompute_effective_stats();
    }
}

#[derive(Debug, Clone)]
struct WallSlamPrime {
    attacker_id: String,
    remaining_ticks: u32,
}

struct DynamicPrefabState {
    body_handle: RigidBodyHandle,
}

#[derive(Debug, Clone, Copy)]
struct WallHalfPlane {
    /// Unit outward normal pointing away from the playable interior.
    outward_normal: [f32; 2],
    /// Signed distance from `center` to the inner wall face (`(p - center) · n <= distance`).
    distance: f32,
}

#[derive(Debug, Clone)]
struct ArenaBoundary {
    center: [f32; 2],
    planes: Vec<WallHalfPlane>,
}

/// Headless, deterministic 2D physics simulation world with weapon combat and sandboxed Rhai hooks.
///
/// All entity registries use [`BTreeMap`] (zero `HashMap` iteration) and all randomness flows
/// through a single [`ChaCha8Rng`] seeded from [`MatchConfig::seed`].
pub struct SimulationWorld {
    physics: PhysicsProfile,
    ultimate_mode: UltimateMode,
    gravity: Vector,
    max_duration_secs: f32,
    initial_contestants: usize,
    arena_half_width: f32,
    arena_half_height: f32,
    arena_boundary: Option<ArenaBoundary>,
    cog_obstacles: BTreeMap<String, f32>,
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
    script_engine: Arc<WeaponScriptEngine>,
    collider_entities: BTreeMap<u128, ColliderEntity>,
    runners: BTreeMap<String, RunnerState>,
    dynamic_prefabs: BTreeMap<String, DynamicPrefabState>,
    static_prefabs: BTreeMap<String, ResolvedPrefab>,
    parry_cooldowns: BTreeMap<(String, String), u32>,
    hit_cooldowns: BTreeMap<(String, String), u32>,
    wall_cooldowns: BTreeMap<String, u32>,
    hazard_cooldowns: BTreeMap<(String, String), u32>,
    body_bounce_cooldowns: BTreeMap<(String, String), u32>,
    shallow_bounce_state: BTreeMap<String, (u64, u32)>,
    wall_slam_primed: BTreeMap<String, WallSlamPrime>,
    projectiles: BTreeMap<u64, ProjectileState>,
    next_projectile_id: u64,
    projectiles_spawned_this_tick: BTreeMap<String, u32>,
    next_signature_cast_id: u64,
    signature_target_cooldowns: BTreeMap<(String, String), u32>,
    signature_cast_hit_counts: BTreeMap<(u64, String), u8>,
    signature_projectiles: BTreeMap<u64, SignatureProjectileMeta>,
    active_signature_effects: Vec<SignatureEffectSnapshot>,
    hit_stop_ticks: u32,
    tick_events: Vec<SimEvent>,
    tick_warnings: Vec<ScriptDiagnostic>,
    stats: MatchStats,
    tick: u64,
}

impl SimulationWorld {
    /// Validates `config`, compiles weapon Rhai scripts once, and constructs a world at tick `0`.
    ///
    /// # Errors
    /// Returns [`SimError`] if the arena prefab graph, any contestant configuration, or any
    /// weapon Rhai script fails validation.
    pub fn try_new(config: &MatchConfig) -> Result<Self, SimError> {
        let compiled = CompiledMatch::try_new(config)?;
        Self::from_compiled(&compiled, config.seed)
    }

    /// Constructs a world at tick `0` from a pre-validated [`CompiledMatch`] and explicit `seed`.
    ///
    /// Reuses the pre-compiled arena geometry and Rhai `AST`s without re-validating or
    /// re-parsing scripts, ensuring bit-identical initialization with [`Self::try_new`].
    ///
    /// # Errors
    /// Returns [`SimError`] if a contestant references an unknown spawn node.
    pub fn from_compiled(compiled_match: &CompiledMatch, seed: u64) -> Result<Self, SimError> {
        let config = compiled_match.config();
        let compiled = compiled_match.arena();
        let script_engine = Arc::clone(compiled_match.script_engine());
        let mut rng = ChaCha8Rng::seed_from_u64(seed);

        let mut rigid_body_set = RigidBodySet::new();
        let mut collider_set = ColliderSet::new();
        let mut collider_entities = BTreeMap::new();
        let mut next_tag: u128 = 1;
        let mut dynamic_prefabs = BTreeMap::new();
        let mut static_prefabs = BTreeMap::new();

        spawn_arena_prefabs(
            compiled,
            config.physics,
            &mut rigid_body_set,
            &mut collider_set,
            &mut collider_entities,
            &mut next_tag,
            &mut dynamic_prefabs,
            &mut static_prefabs,
        );

        let runners = spawn_contestants(
            config,
            compiled,
            compiled_match,
            &mut rng,
            &mut rigid_body_set,
            &mut collider_set,
            &mut collider_entities,
            &mut next_tag,
        )?;

        let mut stats = MatchStats::default();
        for id in runners.keys() {
            stats.damage_dealt_by_runner.insert(id.clone(), 0.0);
            stats.parries_by_runner.insert(id.clone(), 0);
            stats.ultimate_activations_by_runner.insert(id.clone(), 0);
        }

        let integration_parameters = IntegrationParameters {
            dt: SUBSTEP_DT,
            ..IntegrationParameters::default()
        };

        let (arena_boundary, cog_obstacles) = extract_arena_bounds(compiled);

        Ok(Self {
            physics: config.physics,
            ultimate_mode: config.rules.ultimate_mode,
            gravity: Vector::new(compiled.gravity[0], compiled.gravity[1]),
            max_duration_secs: config.max_duration_secs,
            initial_contestants: runners.len(),
            arena_half_width: compiled.width_meters * 0.5,
            arena_half_height: compiled.height_meters * 0.5,
            arena_boundary,
            cog_obstacles,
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
            script_engine,
            collider_entities,
            runners,
            dynamic_prefabs,
            static_prefabs,
            parry_cooldowns: BTreeMap::new(),
            hit_cooldowns: BTreeMap::new(),
            wall_cooldowns: BTreeMap::new(),
            hazard_cooldowns: BTreeMap::new(),
            body_bounce_cooldowns: BTreeMap::new(),
            shallow_bounce_state: BTreeMap::new(),
            wall_slam_primed: BTreeMap::new(),
            projectiles: BTreeMap::new(),
            next_projectile_id: 1,
            projectiles_spawned_this_tick: BTreeMap::new(),
            next_signature_cast_id: 1,
            signature_target_cooldowns: BTreeMap::new(),
            signature_cast_hit_counts: BTreeMap::new(),
            signature_projectiles: BTreeMap::new(),
            active_signature_effects: Vec::new(),
            hit_stop_ticks: 0,
            tick_events: Vec::new(),
            tick_warnings: Vec::new(),
            stats,
            tick: 0,
        })
    }

    /// Returns the current monotonic simulation tick count.
    #[must_use]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Returns cumulative match statistics.
    #[must_use]
    pub const fn stats(&self) -> &MatchStats {
        &self.stats
    }

    /// Advances the simulation by one fixed 60 Hz tick (`SUBSTEPS_PER_TICK` physics substeps).
    ///
    /// - When `hit_stop_ticks > 0`, physics integration is paused while `tick` advances and
    ///   `hit_stop_ticks` decrements deterministically.
    /// - When `stats.is_finished == true`, subsequent calls remain safe and deterministic.
    pub fn step_tick(&mut self) -> RenderSnapshot {
        self.tick_events.clear();
        self.tick_warnings.clear();
        self.projectiles_spawned_this_tick.clear();
        self.tick = self.tick.saturating_add(1);

        if self.stats.is_finished {
            return self.snapshot();
        }

        if self.hit_stop_ticks > 0 {
            self.hit_stop_ticks -= 1;
            self.update_match_completion();
            return self.snapshot();
        }

        let physics_hooks = ();

        for _ in 0..SUBSTEPS_PER_TICK {
            decrement_cooldowns(&mut self.parry_cooldowns);
            decrement_cooldowns(&mut self.hit_cooldowns);
            decrement_cooldowns(&mut self.wall_cooldowns);
            decrement_cooldowns(&mut self.hazard_cooldowns);
            decrement_cooldowns(&mut self.body_bounce_cooldowns);

            self.sync_all_weapon_colliders();

            let collector = CollisionCollector::new();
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
                &collector,
            );

            let pairs = collector.drain_sorted_dedup();
            self.process_collision_pairs(&pairs);
            self.clamp_runner_velocities_and_advance_weapons();
        }

        self.decrement_wall_slam_primes();
        if !self.signature_target_cooldowns.is_empty() {
            decrement_cooldowns(&mut self.signature_target_cooldowns);
        }
        self.step_projectiles();
        self.update_enrage_states();
        self.update_ultimates();
        self.run_on_tick_hooks();
        if self.physics == PhysicsProfile::Bouncy {
            self.enforce_bouncy_speed_cap();
        }
        self.update_match_completion();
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
                    weapon_scale: runner.weapon_scale,
                    current_damage: runner.current_damage,
                    stacks: runner.stacks,
                    damage_dealt: runner.damage_dealt,
                    parry_count: runner.parry_count,
                    hp: runner.hp,
                    max_hp: runner.max_hp,
                    eliminated: runner.eliminated,
                    ultimate_enabled: runner.ultimate_enabled,
                    ultimate_gauge: runner.ultimate_gauge,
                    ultimate_active_ticks: runner.ultimate_active_ticks,
                    ultimate_duration_ticks: if runner.ultimate_enabled {
                        runner.ultimate_duration_ticks
                    } else {
                        0
                    },
                    ultimate_activations: runner.ultimate_activations,
                    team_id: runner.team_id,
                    role: runner.role,
                    body_radius: runner.body_radius,
                    enraged: runner.ov.enraged,
                });
            }
        }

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
            hit_stop_ticks: self.hit_stop_ticks,
            bodies,
            prefabs,
            projectiles: self.projectiles.values().cloned().collect(),
            events: self.tick_events.clone(),
            script_warnings: self.tick_warnings.clone(),
            stats: self.stats.clone(),
            ultimate_mode: self.ultimate_mode,
            signature_effects: self.active_signature_effects.clone(),
        }
    }

    /// Computes the canonical SHA-256 hex digest of the current simulation state.
    #[must_use]
    pub fn state_hash_sha256(&self) -> String {
        self.snapshot().state_hash_sha256()
    }

    /// Exposes the deterministic PRNG for future subsystems.
    #[must_use]
    pub const fn rng_mut(&mut self) -> &mut ChaCha8Rng {
        &mut self.rng
    }

    fn are_allies(&self, first_id: &str, second_id: &str) -> bool {
        matches!(
            (
                self.runners.get(first_id).and_then(|r| r.team_id),
                self.runners.get(second_id).and_then(|r| r.team_id),
            ),
            (Some(ta), Some(tb)) if ta == tb
        )
    }

    const fn max_active_projectiles(&self) -> usize {
        if self.initial_contestants <= 2 {
            MAX_ACTIVE_PROJECTILES
        } else {
            let scaled = self.initial_contestants.saturating_mul(12);
            if scaled > MAX_ACTIVE_PROJECTILES {
                scaled
            } else {
                MAX_ACTIVE_PROJECTILES
            }
        }
    }

    fn process_collision_pairs(&mut self, pairs: &[(u128, u128)]) {
        let mut parried_this_substep: BTreeSet<(String, String)> = BTreeSet::new();

        for &(tag1, tag2) in pairs {
            let Some(entity1) = self.collider_entities.get(&tag1).cloned() else {
                continue;
            };
            let Some(entity2) = self.collider_entities.get(&tag2).cloned() else {
                continue;
            };

            match (entity1, entity2) {
                (
                    ColliderEntity::RunnerWeapon { runner_id: a },
                    ColliderEntity::RunnerWeapon { runner_id: b },
                ) => {
                    if a != b && !self.are_allies(&a, &b) {
                        let pair = canonical_pair(&a, &b);
                        if parried_this_substep.insert(pair.clone()) {
                            self.resolve_parry(&pair.0, &pair.1);
                        }
                    }
                }
                (
                    ColliderEntity::RunnerWeapon {
                        runner_id: attacker,
                    },
                    ColliderEntity::RunnerBody {
                        runner_id: defender,
                    },
                )
                | (
                    ColliderEntity::RunnerBody {
                        runner_id: defender,
                    },
                    ColliderEntity::RunnerWeapon {
                        runner_id: attacker,
                    },
                ) => {
                    if attacker != defender && !self.are_allies(&attacker, &defender) {
                        self.resolve_weapon_impact(&attacker, &defender);
                    }
                }
                (ColliderEntity::RunnerBody { runner_id }, ColliderEntity::Wall { .. })
                | (ColliderEntity::Wall { .. }, ColliderEntity::RunnerBody { runner_id }) => {
                    self.resolve_wall_bounce(&runner_id);
                }
                (
                    ColliderEntity::RunnerBody { runner_id: a },
                    ColliderEntity::RunnerBody { runner_id: b },
                ) if self.physics == PhysicsProfile::Bouncy && a != b => {
                    let pair = canonical_pair(&a, &b);
                    self.resolve_body_bounce(&pair.0, &pair.1);
                }
                (
                    ColliderEntity::RunnerBody { runner_id },
                    ColliderEntity::Hazard {
                        prefab_id,
                        contact_damage,
                    },
                )
                | (
                    ColliderEntity::Hazard {
                        prefab_id,
                        contact_damage,
                    },
                    ColliderEntity::RunnerBody { runner_id },
                ) => {
                    self.resolve_hazard_hit(&runner_id, &prefab_id, contact_damage);
                }
                _ => {}
            }
        }
    }

    fn resolve_parry(&mut self, first_id: &str, second_id: &str) {
        let pair_key = canonical_pair(first_id, second_id);
        if self.parry_cooldowns.contains_key(&pair_key) {
            return;
        }

        let (Some(first_pos), Some(second_pos), Some(first_vel), Some(second_vel)) = (
            self.runner_position(first_id),
            self.runner_position(second_id),
            self.runner_velocity(first_id),
            self.runner_velocity(second_id),
        ) else {
            return;
        };

        if self.is_runner_eliminated(first_id) || self.is_runner_eliminated(second_id) {
            return;
        }

        self.parry_cooldowns
            .insert(pair_key, PARRY_COOLDOWN_SUBSTEPS);

        let parry_factor_a: f32 = self.rng.random_range(0.95_f32..=1.05_f32);
        let parry_factor_b: f32 = self.rng.random_range(0.95_f32..=1.05_f32);

        if let Some(first) = self.runners.get_mut(first_id) {
            let reversed = compute_parry_angular_velocity(
                first.spin_sign * first.passive_spin_mag,
                parry_factor_a,
            );
            first.spin_sign = if reversed < 0.0 { -1.0 } else { 1.0 };
            first.passive_spin_mag = reversed.abs().min(first.passive_spin_cap);
            first.recompute_effective_stats();
            first.parry_count = first.parry_count.saturating_add(1);
        }
        if let Some(second) = self.runners.get_mut(second_id) {
            let reversed = compute_parry_angular_velocity(
                second.spin_sign * second.passive_spin_mag,
                parry_factor_b,
            );
            second.spin_sign = if reversed < 0.0 { -1.0 } else { 1.0 };
            second.passive_spin_mag = reversed.abs().min(second.passive_spin_cap);
            second.recompute_effective_stats();
            second.parry_count = second.parry_count.saturating_add(1);
        }

        let normal =
            normalize_or_fallback(second_pos[0] - first_pos[0], second_pos[1] - first_pos[1]);
        self.apply_runner_impulse(
            first_id,
            [
                -normal[0] * PARRY_RECOIL_IMPULSE,
                -normal[1] * PARRY_RECOIL_IMPULSE,
            ],
        );
        self.apply_runner_impulse(
            second_id,
            [
                normal[0] * PARRY_RECOIL_IMPULSE,
                normal[1] * PARRY_RECOIL_IMPULSE,
            ],
        );

        let midpoint = [
            f32::midpoint(first_pos[0], second_pos[0]),
            f32::midpoint(first_pos[1], second_pos[1]),
        ];
        let impact_speed = (first_vel[0] - second_vel[0]).hypot(first_vel[1] - second_vel[1]);

        self.stats.total_parries = self.stats.total_parries.saturating_add(1);
        if let Some(entry) = self.stats.parries_by_runner.get_mut(first_id) {
            *entry = entry.saturating_add(1);
        }
        if let Some(entry) = self.stats.parries_by_runner.get_mut(second_id) {
            *entry = entry.saturating_add(1);
        }

        self.hit_stop_ticks = self.hit_stop_ticks.max(DEFAULT_PARRY_HITSTOP_TICKS);
        self.tick_events.push(SimEvent::Parry {
            tick: self.tick,
            first_id: first_id.to_owned(),
            second_id: second_id.to_owned(),
            position: midpoint,
            impact_speed: sanitize_finite(impact_speed, 0.0, MAX_LINEAR_SPEED * 2.0).unwrap_or(0.0),
        });

        // Charge Ultimate Gauge deterministically in canonical ID order (`first_id < second_id`).
        let first_parry_charge = self
            .runners
            .get(first_id)
            .map_or(0.0, |r| r.gauge_per_parry);
        let second_parry_charge = self
            .runners
            .get(second_id)
            .map_or(0.0, |r| r.gauge_per_parry);
        self.charge_ultimate_gauge(first_id, first_parry_charge);
        self.charge_ultimate_gauge(second_id, second_parry_charge);

        // Invoke Rhai on_parry in canonical ID order (passing opposing runner for Thorns).
        let _ = self.invoke_runner_hook(first_id, ScriptHook::OnParry, midpoint, Some(second_id));
        let _ = self.invoke_runner_hook(second_id, ScriptHook::OnParry, midpoint, Some(first_id));
    }

    #[allow(clippy::too_many_lines)]
    fn resolve_weapon_impact(&mut self, attacker_id: &str, defender_id: &str) {
        if attacker_id == defender_id || self.are_allies(attacker_id, defender_id) {
            return;
        }
        if self.is_runner_eliminated(attacker_id) || self.is_runner_eliminated(defender_id) {
            return;
        }

        let cooldown_key = (attacker_id.to_owned(), defender_id.to_owned());
        if self.hit_cooldowns.contains_key(&cooldown_key) {
            return;
        }

        let (Some(attacker_pos), Some(defender_pos)) = (
            self.runner_position(attacker_id),
            self.runner_position(defender_id),
        ) else {
            return;
        };

        let (
            raw_damage,
            weapon_mass,
            weapon_omega,
            attacker_weapon_angle,
            attacker_body_radius,
            attacker_effective_len,
        ) = match self.runners.get(attacker_id) {
            Some(attacker) => (
                attacker.current_damage,
                attacker.weapon_mass,
                attacker.weapon_angular_velocity,
                attacker.weapon_angle,
                attacker.body_radius,
                attacker.base_weapon_length * attacker.weapon_scale,
            ),
            None => return,
        };
        let (defender_dr, defender_body_thorns) = self
            .runners
            .get(defender_id)
            .map_or((0.0, 0.0), |d| (d.damage_reduction, d.body_thorns));
        let damage = (raw_damage * (1.0 - defender_dr)).max(0.0);

        let (sin_w, cos_w) = attacker_weapon_angle.sin_cos();
        let rel_x = defender_pos[0] - attacker_pos[0];
        let rel_y = defender_pos[1] - attacker_pos[1];
        let proj_along_blade = rel_x * cos_w + rel_y * sin_w;
        let hit_blade_fraction = ((proj_along_blade - attacker_body_radius)
            / attacker_effective_len.max(0.01))
        .clamp(0.0, 1.0);

        self.hit_cooldowns.insert(cooldown_key, HIT_INVULN_SUBSTEPS);

        let mut defender_eliminated_now = false;
        if let Some(defender) = self.runners.get_mut(defender_id) {
            defender.hp = (defender.hp - damage).max(0.0);
            if defender.hp <= 0.0 && !defender.eliminated {
                defender_eliminated_now = true;
            }
        }
        if let Some(attacker) = self.runners.get_mut(attacker_id) {
            attacker.damage_dealt += damage;
        }

        self.stats.total_impacts = self.stats.total_impacts.saturating_add(1);
        if let Some(entry) = self.stats.damage_dealt_by_runner.get_mut(attacker_id) {
            *entry += damage;
        }

        let midpoint = [
            f32::midpoint(attacker_pos[0], defender_pos[0]),
            f32::midpoint(attacker_pos[1], defender_pos[1]),
        ];
        self.hit_stop_ticks = self.hit_stop_ticks.max(DEFAULT_IMPACT_HITSTOP_TICKS);
        self.tick_events.push(SimEvent::Impact {
            tick: self.tick,
            attacker_id: attacker_id.to_owned(),
            defender_id: defender_id.to_owned(),
            damage,
            position: midpoint,
        });

        // Charge Ultimate Gauge deterministically for attacker (Impact) and surviving defender (Damage Taken).
        let attacker_charge = self
            .runners
            .get(attacker_id)
            .map_or(0.0, |r| r.gauge_per_impact);
        self.charge_ultimate_gauge(attacker_id, attacker_charge);
        if !defender_eliminated_now {
            let defender_charge = self
                .runners
                .get(defender_id)
                .map_or(0.0, |r| damage * r.gauge_per_damage_taken);
            self.charge_ultimate_gauge(defender_id, defender_charge);
        }

        let bonus_knockback = self.invoke_runner_hook_with_fraction(
            attacker_id,
            ScriptHook::OnWeaponImpact,
            midpoint,
            Some(defender_id),
            hit_blade_fraction,
        );

        let normal = normalize_or_fallback(
            defender_pos[0] - attacker_pos[0],
            defender_pos[1] - attacker_pos[1],
        );
        let impulse_mag = compute_knockback_impulse(weapon_mass, weapon_omega, bonus_knockback);
        self.apply_runner_impulse(
            defender_id,
            [normal[0] * impulse_mag, normal[1] * impulse_mag],
        );

        let defender_dead = defender_eliminated_now || self.is_runner_hp_depleted(defender_id);
        if defender_dead {
            self.eliminate_runner(defender_id, Some(attacker_id), defender_pos);
        } else if defender_body_thorns > 0.0 && !self.is_runner_eliminated(attacker_id) {
            self.apply_body_thorns_reflection(
                defender_id,
                attacker_id,
                defender_body_thorns,
                midpoint,
            );
        }
    }

    fn resolve_wall_bounce(&mut self, runner_id: &str) {
        if self.is_runner_eliminated(runner_id) || self.wall_cooldowns.contains_key(runner_id) {
            return;
        }
        let (Some(pos), Some(vel)) = (
            self.runner_position(runner_id),
            self.runner_velocity(runner_id),
        ) else {
            return;
        };

        self.wall_cooldowns
            .insert(runner_id.to_owned(), WALL_BOUNCE_COOLDOWN_SUBSTEPS);
        let max_speed = if self.physics == PhysicsProfile::Bouncy {
            self.runners
                .get(runner_id)
                .map_or(BOUNCY_MAX_SPEED, |r| r.max_speed)
        } else {
            MAX_LINEAR_SPEED
        };
        let speed = sanitize_finite(vel[0].hypot(vel[1]), 0.0, max_speed).unwrap_or(0.0);

        if self.physics == PhysicsProfile::Bouncy {
            self.apply_bouncy_shallow_wall_nudge(runner_id, pos, vel);
        }

        self.tick_events.push(SimEvent::WallBounce {
            tick: self.tick,
            runner_id: runner_id.to_owned(),
            position: pos,
            speed,
        });

        // Immediately consume any active Slam-Prime on first wall contact (anti double-trigger).
        if let Some(prime) = self.wall_slam_primed.remove(runner_id)
            && !self.is_runner_eliminated(runner_id)
        {
            self.resolve_wall_slam_impact(&prime.attacker_id, runner_id, pos);
        }

        if !self.is_runner_eliminated(runner_id) {
            let _ = self.invoke_runner_hook(runner_id, ScriptHook::OnWallBounce, pos, None);
        }
    }

    fn decrement_wall_slam_primes(&mut self) {
        let runners = &self.runners;
        self.wall_slam_primed.retain(|victim_id, prime| {
            let alive = runners.get(victim_id).is_some_and(|r| !r.eliminated);
            if !alive || prime.remaining_ticks <= 1 {
                false
            } else {
                prime.remaining_ticks -= 1;
                true
            }
        });
    }

    #[allow(clippy::cast_precision_loss)]
    fn resolve_wall_slam_impact(&mut self, attacker_id: &str, defender_id: &str, pos: [f32; 2]) {
        if self.are_allies(attacker_id, defender_id) {
            return;
        }
        let (
            attacker_stacks,
            attacker_ult_active,
            attacker_impact_charge,
            attacker_passive_enabled,
            wall_slam_damage_mult,
        ) = self
            .runners
            .get(attacker_id)
            .map_or((0, false, 0.0, true, 1.0), |a| {
                (
                    a.stacks,
                    a.ultimate_active_ticks > 0,
                    a.gauge_per_impact,
                    a.ov.passive_enabled,
                    a.ov.wall_slam_damage_mult,
                )
            });
        if !attacker_passive_enabled {
            return;
        }
        let base_slam = (4.0 + 0.5 * (attacker_stacks as f32)).min(8.5);
        let mut raw_damage = base_slam + if attacker_ult_active { 2.5 } else { 0.0 };
        if !is_exact_one(wall_slam_damage_mult) {
            raw_damage *= wall_slam_damage_mult;
        }
        let defender_dr = self
            .runners
            .get(defender_id)
            .map_or(0.0, |d| d.damage_reduction);
        let damage = (raw_damage * (1.0 - defender_dr)).max(0.0);

        let mut eliminated_now = false;
        if let Some(defender) = self.runners.get_mut(defender_id) {
            if defender.eliminated {
                return;
            }
            defender.hp = (defender.hp - damage).max(0.0);
            if defender.hp <= 0.0 {
                eliminated_now = true;
            }
        }
        if let Some(attacker) = self.runners.get_mut(attacker_id) {
            attacker.damage_dealt += damage;
            attacker.stacks = attacker.stacks.saturating_add(1);
        }
        self.stats.total_impacts = self.stats.total_impacts.saturating_add(1);
        if let Some(entry) = self.stats.damage_dealt_by_runner.get_mut(attacker_id) {
            *entry += damage;
        }
        self.hit_stop_ticks = self.hit_stop_ticks.max(DEFAULT_IMPACT_HITSTOP_TICKS);
        self.tick_events.push(SimEvent::WallSlam {
            tick: self.tick,
            attacker_id: attacker_id.to_owned(),
            defender_id: defender_id.to_owned(),
            damage,
            position: pos,
        });

        self.charge_ultimate_gauge(attacker_id, attacker_impact_charge * 0.5);
        if eliminated_now {
            self.eliminate_runner(defender_id, Some(attacker_id), pos);
        } else {
            let defender_charge = self
                .runners
                .get(defender_id)
                .map_or(0.0, |d| damage * d.gauge_per_damage_taken);
            self.charge_ultimate_gauge(defender_id, defender_charge);
        }
    }

    /// Applies Body Thorns reflection damage without ever recursively triggering Body Thorns
    /// (guaranteed free of infinite loops in Shield mirror matches).
    fn apply_body_thorns_reflection(
        &mut self,
        shield_id: &str,
        attacker_id: &str,
        raw_thorns: f32,
        contact_pos: [f32; 2],
    ) {
        if !raw_thorns.is_finite()
            || raw_thorns <= 0.0
            || shield_id == attacker_id
            || self.are_allies(shield_id, attacker_id)
        {
            return;
        }
        let target_dr = self
            .runners
            .get(attacker_id)
            .map_or(0.0, |r| r.damage_reduction);
        let damage = (raw_thorns * (1.0 - target_dr)).max(0.0);
        if damage <= 0.0 {
            return;
        }

        let mut attacker_eliminated = false;
        if let Some(target) = self.runners.get_mut(attacker_id) {
            if target.eliminated {
                return;
            }
            target.hp = (target.hp - damage).max(0.0);
            if target.hp <= 0.0 {
                attacker_eliminated = true;
            }
        }
        if let Some(shield) = self.runners.get_mut(shield_id) {
            shield.damage_dealt += damage;
        }
        if let Some(entry) = self.stats.damage_dealt_by_runner.get_mut(shield_id) {
            *entry += damage;
        }
        self.stats.total_impacts = self.stats.total_impacts.saturating_add(1);
        self.tick_events.push(SimEvent::Impact {
            tick: self.tick,
            attacker_id: shield_id.to_owned(),
            defender_id: attacker_id.to_owned(),
            damage,
            position: contact_pos,
        });

        if attacker_eliminated {
            let pos = self.runner_position(attacker_id).unwrap_or(contact_pos);
            self.eliminate_runner(attacker_id, Some(shield_id), pos);
        } else {
            let charge = self
                .runners
                .get(attacker_id)
                .map_or(0.0, |r| damage * r.gauge_per_damage_taken);
            self.charge_ultimate_gauge(attacker_id, charge);
        }
    }

    fn resolve_body_bounce(&mut self, first_id: &str, second_id: &str) {
        if self.is_runner_eliminated(first_id) || self.is_runner_eliminated(second_id) {
            return;
        }
        let pair_key = canonical_pair(first_id, second_id);
        if self.body_bounce_cooldowns.contains_key(&pair_key) {
            return;
        }
        let (Some(pos_a), Some(pos_b)) = (
            self.runner_position(first_id),
            self.runner_position(second_id),
        ) else {
            return;
        };
        self.body_bounce_cooldowns
            .insert(pair_key, BOUNCY_BODY_BOUNCE_COOLDOWN_SUBSTEPS);

        let normal = normalize_or_fallback(pos_b[0] - pos_a[0], pos_b[1] - pos_a[1]);
        let mass_a = self.runners.get(first_id).map_or(2.5, |r| r.body_mass);
        let mass_b = self.runners.get(second_id).map_or(2.5, |r| r.body_mass);
        let separation_dv = if self.are_allies(first_id, second_id) {
            BOUNCY_BODY_SEPARATION_DV * TEAMMATE_SOFT_SEPARATION_FACTOR
        } else {
            BOUNCY_BODY_SEPARATION_DV
        };
        let imp_a = (mass_a * separation_dv).min(BOUNCY_BODY_SEPARATION_MAX_IMPULSE);
        let imp_b = (mass_b * separation_dv).min(BOUNCY_BODY_SEPARATION_MAX_IMPULSE);
        self.apply_runner_impulse(first_id, [-normal[0] * imp_a, -normal[1] * imp_a]);
        self.apply_runner_impulse(second_id, [normal[0] * imp_b, normal[1] * imp_b]);
    }

    fn nearest_wall_inward_normal(&self, pos: [f32; 2]) -> [f32; 2] {
        if let Some(boundary) = self.arena_boundary.as_ref() {
            let rx = pos[0] - boundary.center[0];
            let ry = pos[1] - boundary.center[1];
            let mut best_margin = f32::INFINITY;
            let mut best_inward = [0.0_f32, 1.0_f32];
            for plane in &boundary.planes {
                let proj = rx * plane.outward_normal[0] + ry * plane.outward_normal[1];
                let margin = plane.distance - proj;
                if margin < best_margin {
                    best_margin = margin;
                    best_inward = [-plane.outward_normal[0], -plane.outward_normal[1]];
                }
            }
            // Blend adjacent faces near obtuse 135-degree chamfer corners so nudges never oscillate.
            let mut sum_x = 0.0_f32;
            let mut sum_y = 0.0_f32;
            let mut near_count = 0_u32;
            for plane in &boundary.planes {
                let proj = rx * plane.outward_normal[0] + ry * plane.outward_normal[1];
                let margin = plane.distance - proj;
                if margin <= best_margin + 0.14 {
                    sum_x -= plane.outward_normal[0];
                    sum_y -= plane.outward_normal[1];
                    near_count += 1;
                }
            }
            if near_count > 1 {
                normalize_or_fallback(sum_x, sum_y)
            } else {
                best_inward
            }
        } else {
            let dx = self.arena_half_width - pos[0].abs();
            let dy = self.arena_half_height - pos[1].abs();
            if dx <= dy {
                if pos[0] >= 0.0 {
                    [-1.0, 0.0]
                } else {
                    [1.0, 0.0]
                }
            } else if pos[1] >= 0.0 {
                [0.0, -1.0]
            } else {
                [0.0, 1.0]
            }
        }
    }

    fn apply_bouncy_shallow_wall_nudge(&mut self, runner_id: &str, pos: [f32; 2], vel: [f32; 2]) {
        let speed = vel[0].hypot(vel[1]);
        if !speed.is_finite() {
            return;
        }
        let inward = self.nearest_wall_inward_normal(pos);
        let (min_speed, max_speed) = self
            .runners
            .get(runner_id)
            .map_or((BOUNCY_MIN_SPEED, BOUNCY_MAX_SPEED), |r| {
                (r.min_speed, r.max_speed)
            });
        let target_speed = speed.clamp(min_speed, max_speed);

        if speed <= 1e-4 {
            if let Some(runner) = self.runners.get(runner_id)
                && let Some(rb) = self.rigid_body_set.get_mut(runner.body_handle)
            {
                rb.set_linvel(
                    Vector::new(inward[0] * target_speed, inward[1] * target_speed),
                    true,
                );
            }
            return;
        }

        let v_hat = [vel[0] / speed, vel[1] / speed];
        let inward_dot = v_hat[0] * inward[0] + v_hat[1] * inward[1];
        // Bottom decagon faces point inward upward; use a slightly higher angle threshold so
        // downward gravity (`-4.5 m/s^2`) never pins runners gliding along the floor V.
        let is_floor = inward[1] > 0.45;
        let shallow_thresh = if is_floor { 0.45 } else { 0.34 };
        let immediate_thresh = if is_floor { 0.32 } else { 0.22 };

        if inward_dot >= shallow_thresh {
            self.shallow_bounce_state.remove(runner_id);
            return;
        }

        let streak = match self.shallow_bounce_state.get(runner_id).copied() {
            Some((prev_tick, prev_streak))
                if self.tick.saturating_sub(prev_tick) <= BOUNCY_SHALLOW_STREAK_WINDOW_TICKS =>
            {
                prev_streak.saturating_add(1).min(6)
            }
            _ => 1,
        };
        self.shallow_bounce_state
            .insert(runner_id.to_owned(), (self.tick, streak));

        if inward_dot >= immediate_thresh && streak < 2 {
            return;
        }

        let center = self
            .arena_boundary
            .as_ref()
            .map_or([0.0, 0.0], |b| b.center);
        let to_target = self
            .nearest_living_opponent_id(runner_id)
            .and_then(|opp_id| self.runner_position(opp_id))
            .map_or_else(
                || normalize_or_fallback(center[0] - pos[0], center[1] - pos[1]),
                |opp| normalize_or_fallback(opp[0] - pos[0], opp[1] - pos[1]),
            );
        let mut guide = normalize_or_fallback(
            inward[0].mul_add(0.65, to_target[0] * 0.35),
            inward[1].mul_add(0.65, to_target[1] * 0.35),
        );
        let guide_in = guide[0] * inward[0] + guide[1] * inward[1];
        if guide_in < 0.45 {
            let add = 0.45 - guide_in;
            guide = normalize_or_fallback(guide[0] + inward[0] * add, guide[1] + inward[1] * add);
        }

        let base_v = if inward_dot < 0.0 {
            reflect_velocity(v_hat, inward)
        } else {
            v_hat
        };
        let extra_steps = f32::from(u8::try_from(streak.saturating_sub(1)).unwrap_or(5));
        let blend = extra_steps.mul_add(0.12, 0.28).clamp(0.28, 0.70);
        let mut dir = normalize_or_fallback(
            base_v[0].mul_add(1.0 - blend, guide[0] * blend),
            base_v[1].mul_add(1.0 - blend, guide[1] * blend),
        );
        let min_inward = if is_floor { 0.50 } else { 0.40 };
        let dir_in = dir[0] * inward[0] + dir[1] * inward[1];
        if dir_in < min_inward {
            let add = min_inward - dir_in;
            dir = normalize_or_fallback(dir[0] + inward[0] * add, dir[1] + inward[1] * add);
        }

        if let Some(runner) = self.runners.get(runner_id)
            && let Some(rb) = self.rigid_body_set.get_mut(runner.body_handle)
        {
            rb.set_linvel(
                Vector::new(dir[0] * target_speed, dir[1] * target_speed),
                true,
            );
        }
    }

    fn clamp_bouncy_runners_and_advance_weapons(&mut self) {
        let runner_ids: Vec<String> = self.runners.keys().cloned().collect();
        let cog_positions: Vec<([f32; 2], f32)> = self
            .cog_obstacles
            .iter()
            .map(|(id, &r)| (self.prefab_position(id).unwrap_or([0.0, 0.0]), r * 0.72))
            .collect();

        for runner_id in runner_ids {
            let Some((handle, radius, eliminated, min_speed, max_speed)) =
                self.runners.get(&runner_id).map(|r| {
                    (
                        r.body_handle,
                        r.body_radius,
                        r.eliminated,
                        r.min_speed,
                        r.max_speed,
                    )
                })
            else {
                continue;
            };
            if eliminated {
                continue;
            }

            let fallback_dir = self.compute_move_impulse_direction(&runner_id);
            if let Some(rb) = self.rigid_body_set.get_mut(handle) {
                let mut pos = [rb.translation().x, rb.translation().y];
                let mut vel = [rb.linvel().x, rb.linvel().y];

                if !pos[0].is_finite() || !pos[1].is_finite() {
                    pos = self
                        .arena_boundary
                        .as_ref()
                        .map_or([0.0, 0.0], |b| b.center);
                }

                // Active speed floor & safe visual/anti-tunneling cap (default `7.0..=13.5 m/s`,
                // scaled per runner by `size_scale^-0.15` when `size_scale != 1.0`).
                let speed = vel[0].hypot(vel[1]);
                if !speed.is_finite() || speed < 0.25 {
                    let next_speed = min_speed * BOUNCY_SPEED_FLOOR_BLEND;
                    vel = [fallback_dir[0] * next_speed, fallback_dir[1] * next_speed];
                } else if speed < min_speed {
                    let next_speed = (min_speed - speed).mul_add(BOUNCY_SPEED_FLOOR_BLEND, speed);
                    let scale = next_speed / speed;
                    vel = [vel[0] * scale, vel[1] * scale];
                } else if speed > max_speed {
                    let scale = max_speed / speed;
                    vel = [vel[0] * scale, vel[1] * scale];
                }

                // Anti-tunneling guardrail against dynamic convex polygon half-planes (2 passes for corners).
                if let Some(boundary) = self.arena_boundary.as_ref() {
                    clamp_runner_to_boundary(boundary, radius, &mut pos, &mut vel);
                }

                // Anti-tunneling guardrail against solid rotating cog hub core.
                for &(cog_pos, hub_r) in &cog_positions {
                    let min_dist = hub_r + radius;
                    let dx = pos[0] - cog_pos[0];
                    let dy = pos[1] - cog_pos[1];
                    let dist = dx.hypot(dy);
                    if dist.is_finite() && dist < min_dist - 0.02 {
                        let outward = normalize_or_fallback(dx, dy);
                        pos[0] = cog_pos[0] + outward[0] * min_dist;
                        pos[1] = cog_pos[1] + outward[1] * min_dist;
                        let in_dot = vel[0] * outward[0] + vel[1] * outward[1];
                        if in_dot < 0.0 {
                            let factor = (1.0 + BOUNCY_COG_RESTITUTION) * in_dot;
                            vel[0] -= factor * outward[0];
                            vel[1] -= factor * outward[1];
                        }
                    }
                }

                let clamped_speed = vel[0].hypot(vel[1]);
                if clamped_speed.is_finite() && clamped_speed > max_speed {
                    let scale = max_speed / clamped_speed;
                    vel = [vel[0] * scale, vel[1] * scale];
                } else if !clamped_speed.is_finite() {
                    vel = [0.0, 0.0];
                }

                rb.set_translation(Vector::new(pos[0], pos[1]), true);
                rb.set_linvel(Vector::new(vel[0], vel[1]), true);
                let angvel = sanitize_finite(rb.angvel(), -MAX_ANGULAR_SPEED, MAX_ANGULAR_SPEED)
                    .unwrap_or(0.0);
                rb.set_angvel(angvel, true);
            }

            if let Some(runner) = self.runners.get_mut(&runner_id) {
                let next_angle = (runner.weapon_angle
                    + runner.weapon_angular_velocity * SUBSTEP_DT)
                    .rem_euclid(TAU);
                if next_angle.is_finite() {
                    runner.weapon_angle = next_angle;
                }
            }
        }
    }

    fn enforce_bouncy_speed_cap(&mut self) {
        for runner in self.runners.values() {
            if runner.eliminated {
                continue;
            }
            if let Some(rb) = self.rigid_body_set.get_mut(runner.body_handle) {
                let vel = rb.linvel();
                let speed = vel.x.hypot(vel.y);
                if !speed.is_finite() {
                    rb.set_linvel(Vector::new(0.0, 0.0), true);
                } else if speed > runner.max_speed {
                    let scale = runner.max_speed / speed;
                    rb.set_linvel(Vector::new(vel.x * scale, vel.y * scale), true);
                }
            }
        }
    }

    fn resolve_hazard_hit(&mut self, runner_id: &str, prefab_id: &str, contact_damage: f32) {
        if self.is_runner_eliminated(runner_id) {
            return;
        }
        let key = (runner_id.to_owned(), prefab_id.to_owned());
        if self.hazard_cooldowns.contains_key(&key) {
            return;
        }
        let Some(runner_pos) = self.runner_position(runner_id) else {
            return;
        };

        self.hazard_cooldowns.insert(key, HAZARD_COOLDOWN_SUBSTEPS);

        let hazard_pos = self.prefab_position(prefab_id).unwrap_or([0.0, 0.0]);
        let outward =
            normalize_or_fallback(runner_pos[0] - hazard_pos[0], runner_pos[1] - hazard_pos[1]);
        self.apply_runner_impulse(
            runner_id,
            [
                outward[0] * HAZARD_PUSH_IMPULSE,
                outward[1] * HAZARD_PUSH_IMPULSE,
            ],
        );

        let safe_damage = sanitize_finite(contact_damage, 0.0, MAX_EFFECTIVE_DAMAGE).unwrap_or(0.0);
        let mut eliminated_now = false;
        if let Some(runner) = self.runners.get_mut(runner_id) {
            runner.hp = (runner.hp - safe_damage).max(0.0);
            if runner.hp <= 0.0 && !runner.eliminated {
                eliminated_now = true;
            }
        }

        self.stats.total_hazard_hits = self.stats.total_hazard_hits.saturating_add(1);
        if self.physics == PhysicsProfile::Bouncy && !self.wall_cooldowns.contains_key(runner_id) {
            self.wall_cooldowns
                .insert(runner_id.to_owned(), WALL_BOUNCE_COOLDOWN_SUBSTEPS);
            let bounce_speed = self
                .runner_velocity(runner_id)
                .and_then(|v| sanitize_finite(v[0].hypot(v[1]), 0.0, BOUNCY_MAX_SPEED))
                .unwrap_or(BOUNCY_MIN_SPEED);
            self.tick_events.push(SimEvent::WallBounce {
                tick: self.tick,
                runner_id: runner_id.to_owned(),
                position: runner_pos,
                speed: bounce_speed,
            });
        }
        self.tick_events.push(SimEvent::HazardHit {
            tick: self.tick,
            runner_id: runner_id.to_owned(),
            prefab_id: prefab_id.to_owned(),
            damage: safe_damage,
            position: runner_pos,
        });

        if eliminated_now {
            self.eliminate_runner(runner_id, None, runner_pos);
        } else {
            let hazard_charge = self
                .runners
                .get(runner_id)
                .map_or(0.0, |r| safe_damage * r.gauge_per_damage_taken);
            self.charge_ultimate_gauge(runner_id, hazard_charge);
        }
    }

    fn charge_ultimate_gauge(&mut self, runner_id: &str, delta: f32) {
        if !delta.is_finite() || delta <= 0.0 {
            return;
        }
        if let Some(runner) = self.runners.get_mut(runner_id) {
            if !runner.ultimate_enabled || runner.eliminated || runner.ultimate_active_ticks > 0 {
                return;
            }
            let effective_delta =
                if runner.ov.enraged && !is_exact_one(runner.ov.enrage_ult_gain_mult) {
                    delta * runner.ov.enrage_ult_gain_mult
                } else {
                    delta
                };
            runner.ultimate_gauge =
                sanitize_finite(runner.ultimate_gauge + effective_delta, 0.0, 100.0)
                    .unwrap_or(100.0);
        }
    }

    fn update_enrage_states(&mut self) {
        let mut newly_enraged: Vec<(String, f32)> = Vec::new();
        for (id, runner) in &mut self.runners {
            if runner.eliminated || runner.ov.enraged || runner.hp <= 0.0 || runner.max_hp <= 0.0 {
                continue;
            }
            let Some(threshold) = runner.ov.enrage_hp_threshold else {
                continue;
            };
            let hp_ratio = (runner.hp / runner.max_hp).clamp(0.0, 1.0);
            if hp_ratio <= threshold {
                runner.ov.enraged = true;
                runner.recompute_effective_stats();
                newly_enraged.push((id.clone(), hp_ratio));
            }
        }
        for (runner_id, hp_ratio) in newly_enraged {
            let pos = self.runner_position(&runner_id).unwrap_or([0.0, 0.0]);
            self.tick_events.push(SimEvent::Enraged {
                tick: self.tick,
                runner_id,
                hp_ratio,
                position: pos,
            });
        }
    }

    fn update_ultimates(&mut self) {
        if self.ultimate_mode == UltimateMode::Signature {
            self.update_signature_ultimates();
            return;
        }
        let runner_ids: Vec<String> = self.runners.keys().cloned().collect();
        for runner_id in runner_ids {
            let Some((enabled, eliminated, active_ticks, gauge, duration_ticks, ult_name)) =
                self.runners.get(&runner_id).map(|r| {
                    (
                        r.ultimate_enabled,
                        r.eliminated,
                        r.ultimate_active_ticks,
                        r.ultimate_gauge,
                        r.ultimate_duration_ticks,
                        r.ultimate_name.clone(),
                    )
                })
            else {
                continue;
            };
            if !enabled || eliminated {
                continue;
            }

            let pos = self.runner_position(&runner_id).unwrap_or([0.0, 0.0]);
            if active_ticks > 0 {
                let remaining = active_ticks - 1;
                if let Some(runner) = self.runners.get_mut(&runner_id) {
                    runner.ultimate_active_ticks = remaining;
                }
                if remaining == 0 {
                    self.tick_events.push(SimEvent::UltimateEnded {
                        tick: self.tick,
                        runner_id: runner_id.clone(),
                        position: pos,
                    });
                    let _ =
                        self.invoke_runner_hook(&runner_id, ScriptHook::OnUltimateEnd, pos, None);
                    let mut scale_reverted = false;
                    if let Some(runner) = self.runners.get_mut(&runner_id) {
                        let prev_scale = runner.weapon_scale;
                        runner.clear_ultimate_bonuses();
                        scale_reverted = (runner.weapon_scale - prev_scale).abs() > 1e-5;
                    }
                    if scale_reverted {
                        self.sync_single_weapon_shape(&runner_id);
                    }
                }
            } else if gauge >= 100.0 {
                if let Some(runner) = self.runners.get_mut(&runner_id) {
                    runner.ultimate_gauge = 0.0;
                    runner.ultimate_active_ticks = duration_ticks;
                    runner.ultimate_activations = runner.ultimate_activations.saturating_add(1);
                    runner.clear_ultimate_bonuses();
                }
                self.stats.total_ultimate_activations =
                    self.stats.total_ultimate_activations.saturating_add(1);
                if let Some(entry) = self
                    .stats
                    .ultimate_activations_by_runner
                    .get_mut(&runner_id)
                {
                    *entry = entry.saturating_add(1);
                }
                self.tick_events.push(SimEvent::UltimateActivated {
                    tick: self.tick,
                    runner_id: runner_id.clone(),
                    ultimate_name: ult_name,
                    duration_ticks,
                    position: pos,
                });
                let _ = self.invoke_runner_hook(&runner_id, ScriptHook::OnUltimate, pos, None);
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn update_signature_ultimates(&mut self) {
        self.active_signature_effects.clear();
        let runner_ids: Vec<String> = self.runners.keys().cloned().collect();

        for runner_id in runner_ids {
            let Some((
                enabled,
                eliminated,
                active_ticks,
                gauge,
                duration_ticks,
                archetype,
                enraged,
                weapon_angle,
                ult_name,
            )) = self.runners.get(&runner_id).map(|r| {
                (
                    r.ultimate_enabled,
                    r.eliminated,
                    r.ultimate_active_ticks,
                    r.ultimate_gauge,
                    r.ultimate_duration_ticks,
                    r.archetype,
                    r.ov.enraged,
                    r.weapon_angle,
                    r.ultimate_name.clone(),
                )
            })
            else {
                continue;
            };
            if !enabled || eliminated {
                continue;
            }

            let pos = self.runner_position(&runner_id).unwrap_or([0.0, 0.0]);
            if active_ticks == 0 && gauge >= 100.0 {
                let kind = SignatureKind::from_archetype(archetype);
                let total_ticks = duration_ticks.max(kind.total_duration_ticks());
                let cast_id = self.next_signature_cast_id;
                self.next_signature_cast_id = self.next_signature_cast_id.saturating_add(1);

                let locked_target = if kind == SignatureKind::GuillotineRampage {
                    self.lowest_hp_living_opponent_id(&runner_id)
                } else {
                    self.nearest_living_opponent_id(&runner_id)
                        .map(str::to_owned)
                };
                let aim_angle = locked_target
                    .as_deref()
                    .and_then(|tid| self.runner_position(tid))
                    .map_or(weapon_angle, |tp| (tp[1] - pos[1]).atan2(tp[0] - pos[0]));

                if let Some(runner) = self.runners.get_mut(&runner_id) {
                    runner.ultimate_gauge = 0.0;
                    runner.ultimate_active_ticks = total_ticks;
                    runner.ultimate_activations = runner.ultimate_activations.saturating_add(1);
                    runner.clear_ultimate_bonuses();
                    runner.signature = Some(ActiveSignatureState {
                        cast_id,
                        kind,
                        elapsed_ticks: 0,
                        total_ticks,
                        locked_target,
                        origin: pos,
                        end_pos: pos,
                        base_angle: weapon_angle,
                        aim_angle,
                        marked_targets: BTreeSet::new(),
                        secondary_hit_targets: BTreeSet::new(),
                        shots_fired: 0,
                        empowered: enraged,
                    });
                }
                self.stats.total_ultimate_activations =
                    self.stats.total_ultimate_activations.saturating_add(1);
                if let Some(entry) = self
                    .stats
                    .ultimate_activations_by_runner
                    .get_mut(&runner_id)
                {
                    *entry = entry.saturating_add(1);
                }
                self.tick_events.push(SimEvent::UltimateActivated {
                    tick: self.tick,
                    runner_id: runner_id.clone(),
                    ultimate_name: ult_name,
                    duration_ticks: total_ticks,
                    position: pos,
                });
            }

            let has_sig = self
                .runners
                .get(&runner_id)
                .is_some_and(|r| !r.eliminated && r.signature.is_some());
            if !has_sig {
                continue;
            }

            let finished = self.step_runner_signature(&runner_id);
            if finished {
                let end_pos = self.runner_position(&runner_id).unwrap_or(pos);
                let mut scale_reverted = false;
                if let Some(runner) = self.runners.get_mut(&runner_id) {
                    let prev_scale = runner.weapon_scale;
                    runner.ultimate_active_ticks = 0;
                    runner.signature = None;
                    runner.clear_ultimate_bonuses();
                    scale_reverted = (runner.weapon_scale - prev_scale).abs() > 1e-5;
                }
                if scale_reverted {
                    self.sync_single_weapon_shape(&runner_id);
                }
                self.tick_events.push(SimEvent::UltimateEnded {
                    tick: self.tick,
                    runner_id,
                    position: end_pos,
                });
            }
        }
    }

    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    fn step_runner_signature(&mut self, runner_id: &str) -> bool {
        let Some(mut sig) = self
            .runners
            .get_mut(runner_id)
            .and_then(|r| r.signature.take())
        else {
            return true;
        };

        let elapsed = sig.elapsed_ticks;
        let total = sig.total_ticks.max(1);
        let pos = self.runner_position(runner_id).unwrap_or(sig.origin);
        let (body_r, base_len, damage_mult, bonus_damage_mult, heal_mult, enraged) = self
            .runners
            .get(runner_id)
            .map_or((0.55, 1.5, 1.0, 1.0, 1.0, false), |r| {
                (
                    r.body_radius,
                    r.base_weapon_length,
                    r.ov.damage_mult,
                    r.ov.bonus_damage_mult,
                    r.ov.heal_mult,
                    r.ov.enraged,
                )
            });
        sig.empowered = sig.empowered || enraged;

        let effect = match sig.kind {
            SignatureKind::CycloneVolley => {
                self.step_sig_cyclone_volley(runner_id, &mut sig, elapsed, pos, body_r, damage_mult)
            }
            SignatureKind::TripleSkewer => {
                self.step_sig_triple_skewer(runner_id, &mut sig, elapsed, pos, body_r, base_len)
            }
            SignatureKind::GladiatorCrescent => self.step_sig_gladiator_crescent(
                runner_id,
                &mut sig,
                elapsed,
                pos,
                body_r,
                damage_mult,
                heal_mult,
            ),
            SignatureKind::IaidoFlashCut => {
                self.step_sig_iaido_flash_cut(runner_id, &mut sig, elapsed, pos, body_r)
            }
            SignatureKind::SeismicCleave => {
                self.step_sig_seismic_cleave(runner_id, &mut sig, elapsed, pos, body_r, base_len)
            }
            SignatureKind::AegisBastionNova => {
                self.step_sig_aegis_bastion_nova(runner_id, &mut sig, elapsed, pos, body_r)
            }
            SignatureKind::StarfallRicochet => self.step_sig_starfall_ricochet(
                runner_id,
                &mut sig,
                elapsed,
                pos,
                body_r,
                damage_mult,
            ),
            SignatureKind::GuillotineRampage => self.step_sig_guillotine_rampage(
                runner_id,
                &mut sig,
                elapsed,
                pos,
                body_r,
                base_len,
                bonus_damage_mult,
            ),
        };

        self.active_signature_effects.push(effect);

        sig.elapsed_ticks = elapsed.saturating_add(1);
        let remaining = total.saturating_sub(sig.elapsed_ticks);
        if let Some(runner) = self.runners.get_mut(runner_id) {
            runner.ultimate_active_ticks = remaining;
            if remaining > 0 {
                runner.signature = Some(sig);
            }
        }
        remaining == 0
    }

    #[allow(clippy::cast_precision_loss)]
    fn step_sig_cyclone_volley(
        &mut self,
        runner_id: &str,
        sig: &mut ActiveSignatureState,
        elapsed: u32,
        pos: [f32; 2],
        body_r: f32,
        damage_mult: f32,
    ) -> SignatureEffectSnapshot {
        const TELEGRAPH: u32 = 10;
        const ACTIVE_LEN: u32 = 36;
        const ARROW_COUNT: u8 = 10;

        if elapsed == 0
            && let Some((tid, tpos, _)) =
                self.resolve_signature_target_pos(runner_id, sig.locked_target.as_deref())
        {
            sig.locked_target = Some(tid);
            sig.base_angle = (tpos[1] - pos[1]).atan2(tpos[0] - pos[0]);
            // Light ranger backstep away from close-range rushers during wind-up.
            let away = normalize_or_fallback(pos[0] - tpos[0], pos[1] - tpos[1]);
            self.apply_runner_impulse(runner_id, [away[0] * 6.0, away[1] * 6.0]);
        }

        if elapsed < TELEGRAPH {
            return make_sig_effect(
                runner_id,
                SignatureKind::CycloneVolley,
                SignaturePhase::Telegraph,
                (elapsed as f32) / (TELEGRAPH as f32),
                pos,
                pos,
                sig.base_angle,
                body_r + 1.15,
                0,
                sig.empowered,
            );
        }

        let active_t = elapsed - TELEGRAPH;
        if active_t < ACTIVE_LEN {
            let prog = (active_t as f32) / (ACTIVE_LEN as f32);
            let spin_angle = (sig.base_angle + prog * TAU).rem_euclid(TAU);
            if let Some(runner) = self.runners.get_mut(runner_id) {
                runner.weapon_angle = spin_angle;
            }
            let expected_shots = u8::try_from((active_t * u32::from(ARROW_COUNT)) / ACTIVE_LEN)
                .unwrap_or(ARROW_COUNT)
                .saturating_add(1)
                .min(ARROW_COUNT);
            if sig.shots_fired < expected_shots {
                let fire_angle =
                    sig.base_angle + (f32::from(sig.shots_fired) / f32::from(ARROW_COUNT)) * TAU;
                let (s, c) = fire_angle.sin_cos();
                let dmg = if is_exact_one(damage_mult) {
                    13.5
                } else {
                    13.5 * damage_mult
                };
                self.spawn_signature_projectile(
                    runner_id,
                    ProjectileKind::Arrow,
                    pos,
                    [c, s],
                    24.5,
                    dmg,
                    0.25,
                    105,
                    2,
                    SignatureProjectileMeta {
                        cast_id: sig.cast_id,
                        piercing: false,
                        ignore_blade_parry: false,
                        homing_rate_rad_per_sec: 1.05,
                        knockback_impulse: 4.5,
                        hit_targets: BTreeSet::new(),
                    },
                );
                sig.shots_fired = sig.shots_fired.saturating_add(1);
            }
            return make_sig_effect(
                runner_id,
                SignatureKind::CycloneVolley,
                SignaturePhase::Active,
                prog,
                pos,
                pos,
                spin_angle,
                body_r + 1.35,
                sig.shots_fired,
                sig.empowered,
            );
        }

        let det_prog = ((elapsed - TELEGRAPH - ACTIVE_LEN) as f32 / 2.0).clamp(0.0, 1.0);
        make_sig_effect(
            runner_id,
            SignatureKind::CycloneVolley,
            SignaturePhase::Detonate,
            det_prog,
            pos,
            pos,
            sig.base_angle,
            body_r + 1.45,
            sig.shots_fired,
            sig.empowered,
        )
    }

    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn step_sig_triple_skewer(
        &mut self,
        runner_id: &str,
        sig: &mut ActiveSignatureState,
        elapsed: u32,
        pos: [f32; 2],
        body_r: f32,
        base_len: f32,
    ) -> SignatureEffectSnapshot {
        const TELEGRAPH: u32 = 10;
        const DASH_END: u32 = 18;
        const THRUST_TICKS: [u32; 3] = [19, 29, 39];

        if let Some((tid, tpos, _)) =
            self.resolve_signature_target_pos(runner_id, sig.locked_target.as_deref())
        {
            sig.locked_target = Some(tid);
            sig.aim_angle = (tpos[1] - pos[1]).atan2(tpos[0] - pos[0]);
            sig.end_pos = tpos;
        }
        if let Some(runner) = self.runners.get_mut(runner_id) {
            runner.weapon_angle = sig.aim_angle.rem_euclid(TAU);
        }

        if elapsed < TELEGRAPH {
            return make_sig_effect(
                runner_id,
                SignatureKind::TripleSkewer,
                SignaturePhase::Telegraph,
                (elapsed as f32) / (TELEGRAPH as f32),
                pos,
                sig.end_pos,
                sig.aim_angle,
                body_r + base_len * 1.35,
                0,
                sig.empowered,
            );
        }

        if elapsed == TELEGRAPH {
            self.set_runner_ult_scale_bonus(runner_id, 0.55);
            sig.origin = pos;
        }

        if elapsed < DASH_END {
            if let Some((_, tpos, tr)) =
                self.resolve_signature_target_pos(runner_id, sig.locked_target.as_deref())
            {
                let dx = tpos[0] - pos[0];
                let dy = tpos[1] - pos[1];
                let dist = dx.hypot(dy);
                let stop_dist = body_r + tr + 0.60;
                if dist > stop_dist + 0.05 {
                    let step = ((dist - stop_dist) * 0.42).min(0.65);
                    let dir = [dx / dist, dy / dist];
                    let next_pos = self.clamp_point_inside_arena(
                        [pos[0] + dir[0] * step, pos[1] + dir[1] * step],
                        body_r,
                    );
                    self.teleport_runner_clamped(runner_id, next_pos, [dir[0] * 9.5, dir[1] * 9.5]);
                }
            }
            let cur = self.runner_position(runner_id).unwrap_or(pos);
            return make_sig_effect(
                runner_id,
                SignatureKind::TripleSkewer,
                SignaturePhase::Active,
                ((elapsed - TELEGRAPH) as f32) / ((DASH_END - TELEGRAPH) as f32),
                sig.origin,
                cur,
                sig.aim_angle,
                body_r + base_len * 1.55,
                0,
                sig.empowered,
            );
        }

        let reach = body_r + base_len * 1.55 + 0.55;
        for (idx, &t_tick) in THRUST_TICKS.iter().enumerate() {
            if elapsed == t_tick {
                let thrust_num = u8::try_from(idx + 1).unwrap_or(1);
                sig.shots_fired = thrust_num;
                let (sin_a, cos_a) = sig.aim_angle.sin_cos();
                let dir = [cos_a, sin_a];
                let tip = [pos[0] + dir[0] * reach, pos[1] + dir[1] * reach];
                let dmg = match thrust_num {
                    1 => 9.0,
                    2 => 10.5,
                    _ => 13.0,
                };
                let kb = if thrust_num == 3 { 9.5 } else { 3.2 };
                for eid in self.living_enemy_ids(runner_id) {
                    if let (Some(epos), Some(er)) = (
                        self.runner_position(&eid),
                        self.runners.get(&eid).map(|r| r.body_radius),
                    ) {
                        let hit_r = er + 0.50;
                        if point_to_segment_dist_sq(epos, pos, tip) <= hit_r * hit_r {
                            let _ = self.apply_signature_damage(
                                runner_id, &eid, dmg, epos, dir, kb, None, true,
                            );
                        }
                    }
                }
            }
        }

        let active_thrust = THRUST_TICKS
            .iter()
            .enumerate()
            .rev()
            .find(|(_, t)| elapsed >= **t)
            .map_or(0_u8, |(i, _)| u8::try_from(i + 1).unwrap_or(1));
        let since_thrust = THRUST_TICKS
            .iter()
            .rev()
            .find(|t| elapsed >= **t)
            .map_or(0, |t| elapsed - *t);
        let phase = if elapsed >= 46 {
            SignaturePhase::Detonate
        } else {
            SignaturePhase::Active
        };
        let prog = if phase == SignaturePhase::Detonate {
            ((elapsed - 46) as f32 / 6.0).clamp(0.0, 1.0)
        } else {
            ((since_thrust as f32) / 10.0).clamp(0.0, 1.0)
        };
        let (sin_a, cos_a) = sig.aim_angle.sin_cos();
        make_sig_effect(
            runner_id,
            SignatureKind::TripleSkewer,
            phase,
            prog,
            pos,
            [pos[0] + cos_a * reach, pos[1] + sin_a * reach],
            sig.aim_angle,
            reach,
            active_thrust,
            sig.empowered,
        )
    }

    #[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
    fn step_sig_gladiator_crescent(
        &mut self,
        runner_id: &str,
        sig: &mut ActiveSignatureState,
        elapsed: u32,
        pos: [f32; 2],
        body_r: f32,
        damage_mult: f32,
        heal_mult: f32,
    ) -> SignatureEffectSnapshot {
        const TELEGRAPH: u32 = 10;
        const WAVE_TICKS: [u32; 2] = [12, 26];

        if let Some((tid, tpos, _)) =
            self.resolve_signature_target_pos(runner_id, sig.locked_target.as_deref())
        {
            sig.locked_target = Some(tid);
            sig.aim_angle = (tpos[1] - pos[1]).atan2(tpos[0] - pos[0]);
            sig.end_pos = tpos;
        }

        if elapsed == 0 {
            let heal = if is_exact_one(heal_mult) {
                3.5
            } else {
                3.5 * heal_mult
            };
            self.heal_runner_direct(runner_id, heal, pos);
        }

        if elapsed < TELEGRAPH {
            return make_sig_effect(
                runner_id,
                SignatureKind::GladiatorCrescent,
                SignaturePhase::Telegraph,
                (elapsed as f32) / (TELEGRAPH as f32),
                pos,
                sig.end_pos,
                sig.aim_angle,
                body_r + 1.4,
                0,
                sig.empowered,
            );
        }

        for (idx, &w_tick) in WAVE_TICKS.iter().enumerate() {
            if elapsed == w_tick {
                sig.shots_fired = u8::try_from(idx + 1).unwrap_or(1);
                let (sin_a, cos_a) = sig.aim_angle.sin_cos();
                if let Some(runner) = self.runners.get_mut(runner_id) {
                    runner.weapon_angle = sig.aim_angle.rem_euclid(TAU);
                }
                let dmg = if is_exact_one(damage_mult) {
                    10.5
                } else {
                    10.5 * damage_mult
                };
                self.spawn_signature_projectile(
                    runner_id,
                    ProjectileKind::CrescentSlash,
                    pos,
                    [cos_a, sin_a],
                    18.5,
                    dmg,
                    0.55,
                    62,
                    0,
                    SignatureProjectileMeta {
                        cast_id: sig.cast_id,
                        piercing: true,
                        ignore_blade_parry: true,
                        homing_rate_rad_per_sec: 0.0,
                        knockback_impulse: 5.5,
                        hit_targets: BTreeSet::new(),
                    },
                );
            }
        }

        let phase = if elapsed >= 40 {
            SignaturePhase::Detonate
        } else {
            SignaturePhase::Active
        };
        let prog = if phase == SignaturePhase::Detonate {
            ((elapsed - 40) as f32 / 6.0).clamp(0.0, 1.0)
        } else {
            ((elapsed - TELEGRAPH) as f32 / 30.0).clamp(0.0, 1.0)
        };
        make_sig_effect(
            runner_id,
            SignatureKind::GladiatorCrescent,
            phase,
            prog,
            pos,
            sig.end_pos,
            sig.aim_angle,
            body_r + 1.5,
            sig.shots_fired,
            sig.empowered,
        )
    }

    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn step_sig_iaido_flash_cut(
        &mut self,
        runner_id: &str,
        sig: &mut ActiveSignatureState,
        elapsed: u32,
        pos: [f32; 2],
        body_r: f32,
    ) -> SignatureEffectSnapshot {
        const TELEGRAPH: u32 = 11;
        const DETONATE_TICK: u32 = 23;

        if elapsed < TELEGRAPH {
            if let Some((tid, tpos, _)) =
                self.resolve_signature_target_pos(runner_id, sig.locked_target.as_deref())
            {
                sig.locked_target = Some(tid);
                sig.aim_angle = (tpos[1] - pos[1]).atan2(tpos[0] - pos[0]);
                sig.end_pos = tpos;
            }
            sig.origin = pos;
            return make_sig_effect(
                runner_id,
                SignatureKind::IaidoFlashCut,
                SignaturePhase::Telegraph,
                (elapsed as f32) / (TELEGRAPH as f32),
                pos,
                sig.end_pos,
                sig.aim_angle,
                body_r + 1.2,
                0,
                sig.empowered,
            );
        }

        if elapsed == TELEGRAPH {
            sig.origin = pos;
            let (dir, desired_dist) = if let Some((_, tpos, tr)) =
                self.resolve_signature_target_pos(runner_id, sig.locked_target.as_deref())
            {
                let dx = tpos[0] - pos[0];
                let dy = tpos[1] - pos[1];
                let d = dx.hypot(dy);
                let dir = normalize_or_fallback(dx, dy);
                sig.aim_angle = dir[1].atan2(dir[0]);
                (dir, (d + tr + body_r + 1.6).min(6.2))
            } else {
                let (s, c) = sig.aim_angle.sin_cos();
                ([c, s], 4.5)
            };

            let raw_end = [
                pos[0] + dir[0] * desired_dist,
                pos[1] + dir[1] * desired_dist,
            ];
            let clamped_end = self.clamp_point_inside_arena(raw_end, body_r);
            sig.end_pos = clamped_end;
            self.teleport_runner_clamped(runner_id, clamped_end, [dir[0] * 7.5, dir[1] * 7.5]);
            if let Some(runner) = self.runners.get_mut(runner_id) {
                runner.weapon_angle = (sig.aim_angle + PI).rem_euclid(TAU);
            }

            for eid in self.living_enemy_ids(runner_id) {
                if let (Some(epos), Some(er)) = (
                    self.runner_position(&eid),
                    self.runners.get(&eid).map(|r| r.body_radius),
                ) {
                    let hit_r = er + body_r + 0.55;
                    if point_to_segment_dist_sq(epos, sig.origin, sig.end_pos) <= hit_r * hit_r {
                        sig.marked_targets.insert(eid);
                    }
                }
            }
        }

        if elapsed < DETONATE_TICK {
            let prog = ((elapsed - TELEGRAPH) as f32) / ((DETONATE_TICK - TELEGRAPH) as f32);
            return make_sig_effect(
                runner_id,
                SignatureKind::IaidoFlashCut,
                SignaturePhase::Active,
                prog,
                sig.origin,
                sig.end_pos,
                sig.aim_angle,
                body_r,
                u8::try_from(sig.marked_targets.len()).unwrap_or(u8::MAX),
                sig.empowered,
            );
        }

        if elapsed == DETONATE_TICK {
            let marked: Vec<String> = sig.marked_targets.iter().cloned().collect();
            let (s, c) = sig.aim_angle.sin_cos();
            let perp = [-s, c];
            for eid in marked {
                if self.is_runner_eliminated(&eid) {
                    continue;
                }
                let target_pos = self.runner_position(&eid).unwrap_or(sig.end_pos);
                let low_hp = self
                    .runners
                    .get(&eid)
                    .is_some_and(|r| r.max_hp > 0.0 && (r.hp / r.max_hp) <= 0.45);
                let dmg = if low_hp { 23.0 } else { 18.0 };
                let _ = self.apply_signature_damage(
                    runner_id, &eid, dmg, target_pos, perp, 8.0, None, false,
                );
            }
        }

        let det_len = sig.total_ticks.saturating_sub(DETONATE_TICK).max(1);
        let det_prog = ((elapsed - DETONATE_TICK) as f32 / (det_len as f32)).clamp(0.0, 1.0);
        make_sig_effect(
            runner_id,
            SignatureKind::IaidoFlashCut,
            SignaturePhase::Detonate,
            det_prog,
            sig.origin,
            sig.end_pos,
            sig.aim_angle,
            body_r + 0.9,
            u8::try_from(sig.marked_targets.len()).unwrap_or(u8::MAX),
            sig.empowered,
        )
    }

    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn step_sig_seismic_cleave(
        &mut self,
        runner_id: &str,
        sig: &mut ActiveSignatureState,
        elapsed: u32,
        pos: [f32; 2],
        body_r: f32,
        base_len: f32,
    ) -> SignatureEffectSnapshot {
        const TELEGRAPH: u32 = 12;
        const SWEEP_END: u32 = 30;
        const CONE_START: u32 = 24;

        if elapsed == 0 {
            self.set_runner_ult_scale_bonus(runner_id, 0.65);
        }

        if elapsed < TELEGRAPH {
            if let Some((tid, tpos, _)) =
                self.resolve_signature_target_pos(runner_id, sig.locked_target.as_deref())
            {
                sig.locked_target = Some(tid);
                sig.aim_angle = (tpos[1] - pos[1]).atan2(tpos[0] - pos[0]);
            }
            if let Some(runner) = self.runners.get_mut(runner_id) {
                runner.weapon_angle = (sig.aim_angle - FRAC_PI_2).rem_euclid(TAU);
            }
            return make_sig_effect(
                runner_id,
                SignatureKind::SeismicCleave,
                SignaturePhase::Telegraph,
                (elapsed as f32) / (TELEGRAPH as f32),
                pos,
                pos,
                sig.aim_angle,
                body_r + base_len * 1.65,
                0,
                sig.empowered,
            );
        }

        let blade_scale = self.runners.get(runner_id).map_or(1.65, |r| r.weapon_scale);
        let cleave_reach = body_r + base_len * blade_scale + 0.40;

        if elapsed < SWEEP_END {
            let prog = ((elapsed - TELEGRAPH) as f32) / ((SWEEP_END - TELEGRAPH) as f32);
            if let Some(runner) = self.runners.get_mut(runner_id) {
                runner.weapon_angle = (sig.aim_angle - FRAC_PI_2 + prog * PI).rem_euclid(TAU);
            }
            for eid in self.living_enemy_ids(runner_id) {
                if sig.marked_targets.contains(&eid) {
                    continue;
                }
                if let (Some(epos), Some(er)) = (
                    self.runner_position(&eid),
                    self.runners.get(&eid).map(|r| r.body_radius),
                ) && circle_in_cone(pos, sig.aim_angle, FRAC_PI_2, cleave_reach, epos, er)
                {
                    let dir = normalize_or_fallback(epos[0] - pos[0], epos[1] - pos[1]);
                    if self
                        .apply_signature_damage(runner_id, &eid, 17.5, epos, dir, 14.0, None, true)
                    {
                        sig.marked_targets.insert(eid);
                    }
                }
            }
        }

        if elapsed >= CONE_START {
            let cone_len = sig.total_ticks.saturating_sub(CONE_START).max(1);
            let cone_prog = ((elapsed - CONE_START) as f32 / (cone_len as f32)).clamp(0.0, 1.0);
            let cone_radius = 1.4 + 3.8 * (cone_prog * 2.0).min(1.0);
            if elapsed <= CONE_START + 12 {
                for eid in self.living_enemy_ids(runner_id) {
                    if sig.secondary_hit_targets.contains(&eid) {
                        continue;
                    }
                    if let (Some(epos), Some(er)) = (
                        self.runner_position(&eid),
                        self.runners.get(&eid).map(|r| r.body_radius),
                    ) && circle_in_cone(pos, sig.aim_angle, 0.74, cone_radius, epos, er)
                    {
                        let dir = normalize_or_fallback(epos[0] - pos[0], epos[1] - pos[1]);
                        let dmg = if sig.marked_targets.contains(&eid) {
                            6.0
                        } else {
                            10.5
                        };
                        if self.apply_signature_damage(
                            runner_id, &eid, dmg, epos, dir, 15.5, None, true,
                        ) {
                            sig.secondary_hit_targets.insert(eid);
                        }
                    }
                }
            }
            return make_sig_effect(
                runner_id,
                SignatureKind::SeismicCleave,
                SignaturePhase::Detonate,
                cone_prog,
                pos,
                pos,
                sig.aim_angle,
                cone_radius,
                1,
                sig.empowered,
            );
        }

        let prog =
            ((elapsed - TELEGRAPH) as f32 / ((CONE_START - TELEGRAPH) as f32)).clamp(0.0, 1.0);
        make_sig_effect(
            runner_id,
            SignatureKind::SeismicCleave,
            SignaturePhase::Active,
            prog,
            pos,
            pos,
            sig.aim_angle,
            cleave_reach,
            0,
            sig.empowered,
        )
    }

    #[allow(clippy::cast_precision_loss)]
    fn step_sig_aegis_bastion_nova(
        &mut self,
        runner_id: &str,
        sig: &mut ActiveSignatureState,
        elapsed: u32,
        pos: [f32; 2],
        body_r: f32,
    ) -> SignatureEffectSnapshot {
        const TELEGRAPH: u32 = 9;
        const FORTRESS_END: u32 = 39;
        const NOVA_RADIUS: f32 = 4.6;

        if elapsed == TELEGRAPH {
            if let Some(runner) = self.runners.get_mut(runner_id) {
                runner.damage_reduction = 0.65;
                runner.body_thorns = 2.0 * runner.ov.thorns_mult;
            }
            self.set_runner_ult_scale_bonus(runner_id, 0.40);
        }

        if elapsed < TELEGRAPH {
            return make_sig_effect(
                runner_id,
                SignatureKind::AegisBastionNova,
                SignaturePhase::Telegraph,
                (elapsed as f32) / (TELEGRAPH as f32),
                pos,
                pos,
                sig.base_angle,
                body_r + 1.35,
                0,
                sig.empowered,
            );
        }

        if elapsed < FORTRESS_END {
            let fortress_r = body_r + 1.55;
            self.destroy_enemy_projectiles_in_radius(runner_id, pos, fortress_r);
            let prog = ((elapsed - TELEGRAPH) as f32) / ((FORTRESS_END - TELEGRAPH) as f32);
            return make_sig_effect(
                runner_id,
                SignatureKind::AegisBastionNova,
                SignaturePhase::Active,
                prog,
                pos,
                pos,
                sig.base_angle + prog * 1.2,
                fortress_r,
                0,
                sig.empowered,
            );
        }

        if elapsed == FORTRESS_END {
            self.destroy_enemy_projectiles_in_radius(runner_id, pos, NOVA_RADIUS);
            for eid in self.living_enemy_ids(runner_id) {
                if let (Some(epos), Some(er)) = (
                    self.runner_position(&eid),
                    self.runners.get(&eid).map(|r| r.body_radius),
                ) {
                    let dx = epos[0] - pos[0];
                    let dy = epos[1] - pos[1];
                    if dx.hypot(dy) <= NOVA_RADIUS + er {
                        let dir = normalize_or_fallback(dx, dy);
                        let _ = self.apply_signature_damage(
                            runner_id,
                            &eid,
                            15.5,
                            epos,
                            dir,
                            17.5,
                            Some(26),
                            false,
                        );
                    }
                }
            }
        }

        let det_len = sig.total_ticks.saturating_sub(FORTRESS_END).max(1);
        let det_prog = ((elapsed - FORTRESS_END) as f32 / (det_len as f32)).clamp(0.0, 1.0);
        make_sig_effect(
            runner_id,
            SignatureKind::AegisBastionNova,
            SignaturePhase::Detonate,
            det_prog,
            pos,
            pos,
            sig.base_angle,
            body_r + 1.4 + (NOVA_RADIUS - body_r - 1.4) * det_prog,
            1,
            sig.empowered,
        )
    }

    #[allow(clippy::cast_precision_loss)]
    fn step_sig_starfall_ricochet(
        &mut self,
        runner_id: &str,
        sig: &mut ActiveSignatureState,
        elapsed: u32,
        pos: [f32; 2],
        body_r: f32,
        damage_mult: f32,
    ) -> SignatureEffectSnapshot {
        const TELEGRAPH: u32 = 10;
        const FIRE_TICKS: [u32; 4] = [10, 18, 26, 34];

        if let Some((tid, tpos, _)) =
            self.resolve_signature_target_pos(runner_id, sig.locked_target.as_deref())
        {
            sig.locked_target = Some(tid);
            sig.aim_angle = (tpos[1] - pos[1]).atan2(tpos[0] - pos[0]);
            sig.end_pos = tpos;
        }

        if elapsed == 0
            && let Some((_, tpos, _)) =
                self.resolve_signature_target_pos(runner_id, sig.locked_target.as_deref())
        {
            let away = normalize_or_fallback(pos[0] - tpos[0], pos[1] - tpos[1]);
            self.apply_runner_impulse(runner_id, [away[0] * 5.5, away[1] * 5.5]);
        }

        if elapsed < TELEGRAPH {
            return make_sig_effect(
                runner_id,
                SignatureKind::StarfallRicochet,
                SignaturePhase::Telegraph,
                (elapsed as f32) / (TELEGRAPH as f32),
                pos,
                sig.end_pos,
                sig.aim_angle,
                body_r + 1.25,
                0,
                sig.empowered,
            );
        }

        for (idx, &f_tick) in FIRE_TICKS.iter().enumerate() {
            if elapsed == f_tick {
                let spread = match idx {
                    0 => -0.16_f32,
                    1 => 0.16_f32,
                    2 => -0.06_f32,
                    _ => 0.06_f32,
                };
                let lead_angle = if let Some(ref tid) = sig.locked_target
                    && let (Some(tpos), Some(tvel)) =
                        (self.runner_position(tid), self.runner_velocity(tid))
                {
                    let dist = (tpos[0] - pos[0]).hypot(tpos[1] - pos[1]);
                    let lead_t = (dist / 17.5).clamp(0.0, 0.35);
                    let lx = tpos[0] + tvel[0] * lead_t * 0.55;
                    let ly = tpos[1] + tvel[1] * lead_t * 0.55;
                    (ly - pos[1]).atan2(lx - pos[0])
                } else {
                    sig.aim_angle
                };
                let (s, c) = (lead_angle + spread).sin_cos();
                let dmg = if is_exact_one(damage_mult) {
                    12.5
                } else {
                    12.5 * damage_mult
                };
                self.spawn_signature_projectile(
                    runner_id,
                    ProjectileKind::ArcaneOrb,
                    pos,
                    [c, s],
                    18.0,
                    dmg,
                    0.28,
                    175,
                    4,
                    SignatureProjectileMeta {
                        cast_id: sig.cast_id,
                        piercing: false,
                        ignore_blade_parry: false,
                        homing_rate_rad_per_sec: 2.50,
                        knockback_impulse: 4.5,
                        hit_targets: BTreeSet::new(),
                    },
                );
                sig.shots_fired = u8::try_from(idx + 1).unwrap_or(1);
            }
        }

        let phase = if elapsed >= 44 {
            SignaturePhase::Detonate
        } else {
            SignaturePhase::Active
        };
        let prog = if phase == SignaturePhase::Detonate {
            ((elapsed - 44) as f32 / 10.0).clamp(0.0, 1.0)
        } else {
            ((elapsed - TELEGRAPH) as f32 / 34.0).clamp(0.0, 1.0)
        };
        make_sig_effect(
            runner_id,
            SignatureKind::StarfallRicochet,
            phase,
            prog,
            pos,
            sig.end_pos,
            sig.aim_angle,
            body_r + 1.35,
            sig.shots_fired,
            sig.empowered,
        )
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::too_many_arguments,
        clippy::too_many_lines
    )]
    fn step_sig_guillotine_rampage(
        &mut self,
        runner_id: &str,
        sig: &mut ActiveSignatureState,
        elapsed: u32,
        pos: [f32; 2],
        body_r: f32,
        base_len: f32,
        bonus_damage_mult: f32,
    ) -> SignatureEffectSnapshot {
        const TELEGRAPH: u32 = 11;
        const DASH_END: u32 = 21;
        const SPIN_END: u32 = 41;
        const P2_SHOCK_TICK: u32 = 36;
        const P2_SHOCK_R: f32 = 4.8;

        let target_still_alive = sig
            .locked_target
            .as_deref()
            .is_some_and(|tid| !self.is_runner_eliminated(tid));
        if !target_still_alive {
            sig.locked_target = self.lowest_hp_living_opponent_id(runner_id);
        }
        if let Some(ref tid) = sig.locked_target
            && let Some(tpos) = self.runner_position(tid)
        {
            sig.aim_angle = (tpos[1] - pos[1]).atan2(tpos[0] - pos[0]);
            sig.end_pos = tpos;
        }

        if elapsed < TELEGRAPH {
            return make_sig_effect(
                runner_id,
                SignatureKind::GuillotineRampage,
                SignaturePhase::Telegraph,
                (elapsed as f32) / (TELEGRAPH as f32),
                pos,
                sig.end_pos,
                sig.aim_angle,
                body_r + base_len * 1.35,
                0,
                sig.empowered,
            );
        }

        if elapsed == TELEGRAPH {
            sig.origin = pos;
            self.set_runner_ult_scale_bonus(runner_id, 0.35);
        }

        if elapsed < DASH_END {
            if let Some(ref tid) = sig.locked_target
                && let (Some(tpos), Some(tr)) = (
                    self.runner_position(tid),
                    self.runners.get(tid).map(|r| r.body_radius),
                )
            {
                let dx = tpos[0] - pos[0];
                let dy = tpos[1] - pos[1];
                let dist = dx.hypot(dy);
                let stop_dist = body_r + tr + 0.55;
                if dist > stop_dist + 0.05 {
                    let step = ((dist - stop_dist) * 0.38).min(0.60);
                    let dir = [dx / dist, dy / dist];
                    let next_pos = self.clamp_point_inside_arena(
                        [pos[0] + dir[0] * step, pos[1] + dir[1] * step],
                        body_r,
                    );
                    self.teleport_runner_clamped(
                        runner_id,
                        next_pos,
                        [dir[0] * 10.0, dir[1] * 10.0],
                    );
                }
            }
            let cur = self.runner_position(runner_id).unwrap_or(pos);
            let prog = ((elapsed - TELEGRAPH) as f32) / ((DASH_END - TELEGRAPH) as f32);
            return make_sig_effect(
                runner_id,
                SignatureKind::GuillotineRampage,
                SignaturePhase::Active,
                prog * 0.35,
                sig.origin,
                cur,
                sig.aim_angle,
                body_r + base_len * 1.35,
                0,
                sig.empowered,
            );
        }

        let blade_scale = self.runners.get(runner_id).map_or(1.35, |r| r.weapon_scale);
        let cleave_r = body_r + base_len * blade_scale + 0.42;

        if elapsed < SPIN_END {
            let spin_prog = ((elapsed - DASH_END) as f32) / ((SPIN_END - DASH_END) as f32);
            let sweep_angle = (sig.aim_angle + spin_prog * TAU).rem_euclid(TAU);
            if let Some(runner) = self.runners.get_mut(runner_id) {
                runner.weapon_angle = sweep_angle;
            }
            for eid in self.living_enemy_ids(runner_id) {
                if sig.marked_targets.contains(&eid) {
                    continue;
                }
                if let (Some(epos), Some(er)) = (
                    self.runner_position(&eid),
                    self.runners.get(&eid).map(|r| r.body_radius),
                ) && (epos[0] - pos[0]).hypot(epos[1] - pos[1]) <= cleave_r + er
                {
                    let hp_ratio = self.resolve_target_hp_ratio(runner_id, Some(&eid));
                    let exec_raw = if hp_ratio <= 0.35 {
                        7.0
                    } else if hp_ratio <= 0.55 {
                        3.0
                    } else {
                        0.0
                    };
                    let exec_bonus = if is_exact_one(bonus_damage_mult) {
                        exec_raw
                    } else {
                        exec_raw * bonus_damage_mult
                    };
                    let dir = normalize_or_fallback(epos[0] - pos[0], epos[1] - pos[1]);
                    if self.apply_signature_damage(
                        runner_id,
                        &eid,
                        10.0 + exec_bonus,
                        epos,
                        dir,
                        11.5,
                        None,
                        true,
                    ) {
                        sig.marked_targets.insert(eid);
                    }
                }
            }

            if sig.empowered && elapsed == P2_SHOCK_TICK {
                for eid in self.living_enemy_ids(runner_id) {
                    if let (Some(epos), Some(er)) = (
                        self.runner_position(&eid),
                        self.runners.get(&eid).map(|r| r.body_radius),
                    ) && (epos[0] - pos[0]).hypot(epos[1] - pos[1]) <= P2_SHOCK_R + er
                    {
                        let dir = normalize_or_fallback(epos[0] - pos[0], epos[1] - pos[1]);
                        let dmg = if sig.marked_targets.contains(&eid) {
                            4.5
                        } else {
                            8.0
                        };
                        let _ = self.apply_signature_damage(
                            runner_id, &eid, dmg, epos, dir, 13.5, None, true,
                        );
                    }
                }
            }

            return make_sig_effect(
                runner_id,
                SignatureKind::GuillotineRampage,
                SignaturePhase::Active,
                0.35 + spin_prog * 0.65,
                pos,
                pos,
                sweep_angle,
                cleave_r,
                u8::from(sig.empowered && elapsed >= P2_SHOCK_TICK),
                sig.empowered,
            );
        }

        let det_len = sig.total_ticks.saturating_sub(SPIN_END).max(1);
        let det_prog = ((elapsed - SPIN_END) as f32 / (det_len as f32)).clamp(0.0, 1.0);
        make_sig_effect(
            runner_id,
            SignatureKind::GuillotineRampage,
            SignaturePhase::Detonate,
            det_prog,
            pos,
            pos,
            sig.aim_angle,
            if sig.empowered {
                cleave_r + 1.8 * det_prog
            } else {
                cleave_r
            },
            u8::from(sig.empowered),
            sig.empowered,
        )
    }

    fn set_runner_ult_scale_bonus(&mut self, runner_id: &str, bonus: f32) {
        let mut changed = false;
        if let Some(runner) = self.runners.get_mut(runner_id) {
            let prev = runner.weapon_scale;
            runner.ult_scale_bonus = bonus.clamp(0.0, MAX_WEAPON_SCALE);
            runner.recompute_effective_stats();
            changed = (runner.weapon_scale - prev).abs() > 1e-5;
        }
        if changed {
            self.sync_single_weapon_shape(runner_id);
        }
    }

    fn heal_runner_direct(&mut self, runner_id: &str, amount: f32, pos: [f32; 2]) {
        if !amount.is_finite() || amount <= 0.0 {
            return;
        }
        let mut healed_actual = 0.0_f32;
        if let Some(runner) = self.runners.get_mut(runner_id)
            && !runner.eliminated
        {
            let next_hp = (runner.hp + amount).min(runner.max_hp);
            healed_actual = (next_hp - runner.hp).max(0.0);
            runner.hp = next_hp;
        }
        if healed_actual > 1e-3 {
            self.tick_events.push(SimEvent::Healed {
                tick: self.tick,
                runner_id: runner_id.to_owned(),
                amount: healed_actual,
                position: pos,
            });
        }
    }

    fn clamp_point_inside_arena(&self, mut pos: [f32; 2], radius: f32) -> [f32; 2] {
        if !pos[0].is_finite() || !pos[1].is_finite() {
            pos = self
                .arena_boundary
                .as_ref()
                .map_or([0.0, 0.0], |b| b.center);
        }
        let margin = radius + 0.08;
        if let Some(boundary) = self.arena_boundary.as_ref() {
            for _ in 0..3 {
                for plane in &boundary.planes {
                    let max_proj = (plane.distance - margin).max(0.4);
                    let [cos_t, sin_t] = plane.outward_normal;
                    let proj = (pos[0] - boundary.center[0]) * cos_t
                        + (pos[1] - boundary.center[1]) * sin_t;
                    if proj > max_proj {
                        let excess = proj - max_proj;
                        pos[0] -= cos_t * excess;
                        pos[1] -= sin_t * excess;
                    }
                }
            }
        } else {
            let max_x = (self.arena_half_width - margin).max(0.4);
            let max_y = (self.arena_half_height - margin).max(0.4);
            pos[0] = pos[0].clamp(-max_x, max_x);
            pos[1] = pos[1].clamp(-max_y, max_y);
        }
        for (cog_id, &cog_r) in &self.cog_obstacles {
            let cog_pos = self.prefab_position(cog_id).unwrap_or([0.0, 0.0]);
            let min_dist = cog_r * 0.72 + radius + 0.06;
            let dx = pos[0] - cog_pos[0];
            let dy = pos[1] - cog_pos[1];
            let dist = dx.hypot(dy);
            if dist.is_finite() && dist < min_dist {
                let out = normalize_or_fallback(dx, dy);
                pos[0] = cog_pos[0] + out[0] * min_dist;
                pos[1] = cog_pos[1] + out[1] * min_dist;
            }
        }
        if let Some(boundary) = self.arena_boundary.as_ref() {
            for plane in &boundary.planes {
                let max_proj = (plane.distance - margin).max(0.4);
                let [cos_t, sin_t] = plane.outward_normal;
                let proj =
                    (pos[0] - boundary.center[0]) * cos_t + (pos[1] - boundary.center[1]) * sin_t;
                if proj > max_proj {
                    let excess = proj - max_proj;
                    pos[0] -= cos_t * excess;
                    pos[1] -= sin_t * excess;
                }
            }
        }
        pos
    }

    fn teleport_runner_clamped(&mut self, runner_id: &str, clamped_pos: [f32; 2], vel: [f32; 2]) {
        if let Some(runner) = self.runners.get(runner_id)
            && !runner.eliminated
            && let Some(rb) = self.rigid_body_set.get_mut(runner.body_handle)
        {
            rb.set_translation(Vector::new(clamped_pos[0], clamped_pos[1]), true);
            let vx = sanitize_finite(vel[0], -runner.max_speed, runner.max_speed).unwrap_or(0.0);
            let vy = sanitize_finite(vel[1], -runner.max_speed, runner.max_speed).unwrap_or(0.0);
            rb.set_linvel(Vector::new(vx, vy), true);
        }
        self.sync_all_weapon_colliders();
    }

    fn living_enemy_ids(&self, runner_id: &str) -> Vec<String> {
        self.runners
            .iter()
            .filter(|(id, r)| {
                id.as_str() != runner_id && !r.eliminated && !self.are_allies(runner_id, id)
            })
            .map(|(id, _)| id.clone())
            .collect()
    }

    fn lowest_hp_living_opponent_id(&self, runner_id: &str) -> Option<String> {
        let origin = self.runner_position(runner_id)?;
        let mut best: Option<(String, f32, f32)> = None;
        for (other_id, other) in &self.runners {
            if other_id == runner_id || other.eliminated || self.are_allies(runner_id, other_id) {
                continue;
            }
            let Some(other_pos) = self.runner_position(other_id) else {
                continue;
            };
            let dist_sq = (other_pos[0] - origin[0]).hypot(other_pos[1] - origin[1]);
            let is_better = match &best {
                None => true,
                Some((_, best_hp, best_dist)) => match other.hp.total_cmp(best_hp) {
                    std::cmp::Ordering::Less => true,
                    std::cmp::Ordering::Equal => dist_sq < *best_dist,
                    std::cmp::Ordering::Greater => false,
                },
            };
            if is_better {
                best = Some((other_id.clone(), other.hp, dist_sq));
            }
        }
        best.map(|(id, _, _)| id)
    }

    fn resolve_signature_target_pos(
        &self,
        runner_id: &str,
        locked: Option<&str>,
    ) -> Option<(String, [f32; 2], f32)> {
        if let Some(tid) = locked
            && !self.is_runner_eliminated(tid)
            && !self.are_allies(runner_id, tid)
            && let (Some(pos), Some(r)) = (
                self.runner_position(tid),
                self.runners.get(tid).map(|r| r.body_radius),
            )
        {
            return Some((tid.to_owned(), pos, r));
        }
        let nearest = self.nearest_living_opponent_id(runner_id)?.to_owned();
        let pos = self.runner_position(&nearest)?;
        let r = self.runners.get(&nearest)?.body_radius;
        Some((nearest, pos, r))
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_signature_damage(
        &mut self,
        attacker_id: &str,
        target_id: &str,
        raw_damage: f32,
        contact_pos: [f32; 2],
        knockback_dir: [f32; 2],
        knockback_mag: f32,
        prime_wall_slam_ticks: Option<u32>,
        enforce_micro_iframe: bool,
    ) -> bool {
        if attacker_id == target_id
            || self.are_allies(attacker_id, target_id)
            || self.is_runner_eliminated(target_id)
            || !raw_damage.is_finite()
            || raw_damage <= 0.0
        {
            return false;
        }
        let cd_key = (attacker_id.to_owned(), target_id.to_owned());
        if enforce_micro_iframe && self.signature_target_cooldowns.contains_key(&cd_key) {
            return false;
        }
        self.signature_target_cooldowns
            .insert(cd_key, SIGNATURE_MICRO_IFRAME_TICKS);

        let att_mult = self
            .runners
            .get(attacker_id)
            .map_or(1.0, |a| a.ov.damage_mult);
        let scaled = if is_exact_one(att_mult) {
            raw_damage
        } else {
            raw_damage * att_mult
        };
        let target_dr = self
            .runners
            .get(target_id)
            .map_or(0.0, |t| t.damage_reduction);
        let damage = (scaled * (1.0 - target_dr)).clamp(0.0, MAX_EFFECTIVE_DAMAGE);
        if damage <= 0.0 {
            return false;
        }

        let mut eliminated_now = false;
        if let Some(target) = self.runners.get_mut(target_id) {
            target.hp = (target.hp - damage).max(0.0);
            if target.hp <= 0.0 && !target.eliminated {
                eliminated_now = true;
            }
        }
        if let Some(attacker) = self.runners.get_mut(attacker_id) {
            attacker.damage_dealt += damage;
        }
        self.stats.total_impacts = self.stats.total_impacts.saturating_add(1);
        if let Some(entry) = self.stats.damage_dealt_by_runner.get_mut(attacker_id) {
            *entry += damage;
        }
        self.tick_events.push(SimEvent::Impact {
            tick: self.tick,
            attacker_id: attacker_id.to_owned(),
            defender_id: target_id.to_owned(),
            damage,
            position: contact_pos,
        });

        let dir = normalize_or_fallback(knockback_dir[0], knockback_dir[1]);
        self.apply_runner_impulse(target_id, [dir[0] * knockback_mag, dir[1] * knockback_mag]);

        if let Some(prime_ticks) = prime_wall_slam_ticks
            && !eliminated_now
        {
            self.wall_slam_primed.insert(
                target_id.to_owned(),
                WallSlamPrime {
                    attacker_id: attacker_id.to_owned(),
                    remaining_ticks: prime_ticks,
                },
            );
        }

        if eliminated_now || self.is_runner_hp_depleted(target_id) {
            let tpos = self.runner_position(target_id).unwrap_or(contact_pos);
            self.eliminate_runner(target_id, Some(attacker_id), tpos);
        } else {
            let charge = self
                .runners
                .get(target_id)
                .map_or(0.0, |r| damage * r.gauge_per_damage_taken);
            self.charge_ultimate_gauge(target_id, charge);
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_signature_projectile(
        &mut self,
        owner_id: &str,
        kind: ProjectileKind,
        owner_pos: [f32; 2],
        dir: [f32; 2],
        speed: f32,
        damage: f32,
        radius: f32,
        ttl_ticks: u32,
        max_bounces: u8,
        meta: SignatureProjectileMeta,
    ) {
        let global_cap = self.max_active_projectiles();
        if self.projectiles.len() >= global_cap {
            return;
        }
        let Some((body_radius, proj_bonus)) = self
            .runners
            .get(owner_id)
            .map(|r| (r.body_radius, r.projectile_damage_bonus))
        else {
            return;
        };
        let unit = normalize_or_fallback(dir[0], dir[1]);
        let raw_spawn = [
            owner_pos[0] + unit[0] * (body_radius + radius + 0.10),
            owner_pos[1] + unit[1] * (body_radius + radius + 0.10),
        ];
        let clamped_spawn = self.clamp_point_inside_arena(raw_spawn, radius);
        let vx = unit[0] * speed;
        let vy = unit[1] * speed;
        if !vx.is_finite() || !vy.is_finite() {
            return;
        }
        let id = self.next_projectile_id;
        self.next_projectile_id = self.next_projectile_id.saturating_add(1);
        let eff_damage = (damage + proj_bonus).clamp(1.0, MAX_PROJECTILE_DAMAGE);
        self.projectiles.insert(
            id,
            ProjectileState {
                id,
                owner_id: owner_id.to_owned(),
                kind,
                x: clamped_spawn[0],
                y: clamped_spawn[1],
                vx,
                vy,
                radius,
                damage: eff_damage,
                ttl_ticks,
                remaining_bounces: max_bounces,
                bounce_count: 0,
            },
        );
        self.signature_projectiles.insert(id, meta);
        self.tick_events.push(SimEvent::ProjectileSpawned {
            tick: self.tick,
            projectile_id: id,
            owner_id: owner_id.to_owned(),
            projectile_kind: kind,
            position: clamped_spawn,
            velocity: [vx, vy],
        });
    }

    fn destroy_enemy_projectiles_in_radius(
        &mut self,
        defender_id: &str,
        center: [f32; 2],
        radius: f32,
    ) {
        let mut to_remove: Vec<(u64, String, [f32; 2], f32)> = Vec::new();
        for (&pid, proj) in &self.projectiles {
            if proj.owner_id == defender_id || self.are_allies(defender_id, &proj.owner_id) {
                continue;
            }
            let dist = (proj.x - center[0]).hypot(proj.y - center[1]);
            if dist <= radius + proj.radius {
                let spd = sanitize_finite(proj.vx.hypot(proj.vy), 0.0, MAX_LINEAR_SPEED * 2.0)
                    .unwrap_or(0.0);
                to_remove.push((pid, proj.owner_id.clone(), [proj.x, proj.y], spd));
            }
        }
        for (pid, owner_id, pos, spd) in to_remove {
            self.projectiles.remove(&pid);
            self.signature_projectiles.remove(&pid);
            if let Some(defender) = self.runners.get_mut(defender_id) {
                defender.parry_count = defender.parry_count.saturating_add(1);
            }
            self.stats.total_parries = self.stats.total_parries.saturating_add(1);
            if let Some(entry) = self.stats.parries_by_runner.get_mut(defender_id) {
                *entry = entry.saturating_add(1);
            }
            let (first_id, second_id) = canonical_pair(&owner_id, defender_id);
            self.tick_events.push(SimEvent::Parry {
                tick: self.tick,
                first_id,
                second_id,
                position: pos,
                impact_speed: spd,
            });
        }
    }

    fn run_on_tick_hooks(&mut self) {
        let runner_ids: Vec<String> = self.runners.keys().cloned().collect();
        for runner_id in runner_ids {
            if self.is_runner_eliminated(&runner_id) {
                continue;
            }
            if let Some(pos) = self.runner_position(&runner_id) {
                let _ = self.invoke_runner_hook(&runner_id, ScriptHook::OnTick, pos, None);
            }
        }
    }

    /// Invokes a Rhai hook for `runner_id`, applies sanitized mutations, and returns bonus knockback.
    fn invoke_runner_hook(
        &mut self,
        runner_id: &str,
        hook: ScriptHook,
        contact_pos: [f32; 2],
        target_id: Option<&str>,
    ) -> f32 {
        self.invoke_runner_hook_inner(runner_id, hook, contact_pos, target_id, 0.0, false)
    }

    fn invoke_runner_hook_with_fraction(
        &mut self,
        runner_id: &str,
        hook: ScriptHook,
        contact_pos: [f32; 2],
        target_id: Option<&str>,
        hit_blade_fraction: f32,
    ) -> f32 {
        self.invoke_runner_hook_inner(
            runner_id,
            hook,
            contact_pos,
            target_id,
            hit_blade_fraction,
            false,
        )
    }

    fn invoke_runner_hook_inner(
        &mut self,
        runner_id: &str,
        hook: ScriptHook,
        contact_pos: [f32; 2],
        target_id: Option<&str>,
        hit_blade_fraction: f32,
        allow_eliminated: bool,
    ) -> f32 {
        let Some(runner) = self.runners.get(runner_id) else {
            return 0.0;
        };
        if (runner.eliminated && !allow_eliminated) || runner.script_disabled {
            return 0.0;
        }
        let Some(script) = runner.script.as_ref() else {
            return 0.0;
        };
        if !script.has_hook(hook) {
            return 0.0;
        }

        let target_hp_ratio = self.resolve_target_hp_ratio(runner_id, target_id);
        let state = ScriptStateSnapshot {
            hp: runner.hp,
            max_hp: runner.max_hp,
            damage: runner.current_damage,
            weapon_scale: runner.weapon_scale,
            weapon_length: runner.base_weapon_length * runner.weapon_scale,
            spin_speed: runner.weapon_angular_velocity,
            stacks: runner.stacks,
            ultimate_gauge: runner.ultimate_gauge,
            ultimate_active_ticks: if self.ultimate_mode == UltimateMode::Signature {
                0
            } else {
                runner.ultimate_active_ticks
            },
            target_hp_ratio,
            hit_x: contact_pos[0],
            hit_y: contact_pos[1],
            hit_blade_fraction: hit_blade_fraction.clamp(0.0, 1.0),
            dt: FIXED_DT,
            tick: self.tick,
        };

        let outcome = self.script_engine.run_hook(script, hook, state);
        match outcome {
            ScriptRunOutcome::Skipped => 0.0,
            ScriptRunOutcome::Faulted { message } => {
                if let Some(runner_mut) = self.runners.get_mut(runner_id) {
                    runner_mut.script_disabled = true;
                }
                self.tick_warnings.push(ScriptDiagnostic {
                    tick: self.tick,
                    runner_id: runner_id.to_owned(),
                    hook: hook.fn_name().to_owned(),
                    message,
                });
                0.0
            }
            ScriptRunOutcome::Applied(actions) => {
                self.apply_sanitized_actions(runner_id, hook, actions, contact_pos, target_id)
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn apply_sanitized_actions(
        &mut self,
        runner_id: &str,
        hook: ScriptHook,
        mut actions: SanitizedScriptActions,
        contact_pos: [f32; 2],
        target_id: Option<&str>,
    ) -> f32 {
        for warning in actions.warnings {
            self.tick_warnings.push(ScriptDiagnostic {
                tick: self.tick,
                runner_id: runner_id.to_owned(),
                hook: hook.fn_name().to_owned(),
                message: warning,
            });
        }

        let is_ultimate_hook = matches!(hook, ScriptHook::OnUltimate | ScriptHook::OnUltimateEnd);
        let (
            passive_enabled,
            passive_scaling_mult,
            bonus_damage_mult,
            heal_mult,
            self_damage_mult,
            thorns_mult,
            max_weapon_scale_override,
            archetype,
        ) = self.runners.get(runner_id).map_or(
            (
                true,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                None,
                WeaponArchetype::ChargeParry,
            ),
            |r| {
                (
                    r.ov.passive_enabled,
                    r.ov.passive_scaling_mult,
                    r.ov.bonus_damage_mult,
                    r.ov.heal_mult,
                    r.ov.self_damage_mult,
                    r.ov.thorns_mult,
                    r.ov.max_weapon_scale_override,
                    r.archetype,
                )
            },
        );

        if !passive_enabled && !is_ultimate_hook {
            actions.damage_delta = 0.0;
            actions.spin_speed_delta = 0.0;
            actions.spin_speed_cap = None;
            actions.weapon_scale_delta = 0.0;
            actions.weapon_scale_cap = None;
            actions.weapon_scale_override = None;
            actions.projectile_damage_delta = 0.0;
            actions.projectile_damage_cap = None;
            actions.bonus_target_damage = 0.0;
            actions.heal_amount = 0.0;
            actions.self_damage = 0.0;
            actions.wall_slam_prime_ticks = None;
            actions.stacks_delta = 0;
            // Ranged weapons keep primary firing in `on_tick`; disable passive parry shots.
            if !(archetype.is_ranged() && hook == ScriptHook::OnTick) {
                actions.projectile_spawns.clear();
            }
        } else if !is_ultimate_hook && !is_exact_one(passive_scaling_mult) {
            if actions.damage_delta != 0.0 {
                actions.damage_delta *= passive_scaling_mult;
            }
            if actions.spin_speed_delta != 0.0 {
                actions.spin_speed_delta *= passive_scaling_mult;
            }
            if actions.weapon_scale_delta != 0.0 {
                actions.weapon_scale_delta *= passive_scaling_mult;
            }
            if actions.projectile_damage_delta != 0.0 {
                actions.projectile_damage_delta *= passive_scaling_mult;
            }
        }

        if actions.bonus_target_damage > 0.0 {
            if !is_exact_one(bonus_damage_mult) {
                actions.bonus_target_damage *= bonus_damage_mult;
            }
            if hook == ScriptHook::OnParry
                && archetype == WeaponArchetype::Shield
                && !is_exact_one(thorns_mult)
            {
                actions.bonus_target_damage *= thorns_mult;
            }
        }
        if actions.heal_amount > 0.0 && !is_exact_one(heal_mult) {
            actions.heal_amount *= heal_mult;
        }
        if actions.self_damage > 0.0 && !is_exact_one(self_damage_mult) {
            actions.self_damage *= self_damage_mult;
        }
        if let Some(ref mut thorns) = actions.body_thorns_override
            && !is_exact_one(thorns_mult)
        {
            *thorns *= thorns_mult;
        }

        let mut scale_changed = false;
        let mut healed_actual = 0.0_f32;

        if let Some(runner) = self.runners.get_mut(runner_id) {
            let prev_scale = runner.weapon_scale;

            if actions.damage_delta != 0.0 {
                match hook {
                    ScriptHook::OnUltimate => {
                        runner.ult_damage_bonus = (runner.ult_damage_bonus + actions.damage_delta)
                            .clamp(-MAX_EFFECTIVE_DAMAGE, MAX_EFFECTIVE_DAMAGE);
                    }
                    ScriptHook::OnUltimateEnd => {
                        runner.ult_damage_bonus = 0.0;
                    }
                    _ => {
                        let min_passive = MIN_EFFECTIVE_DAMAGE - runner.base_damage;
                        let max_passive = MAX_EFFECTIVE_DAMAGE - runner.base_damage;
                        runner.passive_damage_bonus = (runner.passive_damage_bonus
                            + actions.damage_delta)
                            .clamp(min_passive, max_passive);
                    }
                }
            }

            if actions.spin_speed_delta != 0.0 || actions.spin_speed_cap.is_some() {
                match hook {
                    ScriptHook::OnUltimate => {
                        if let Some(cap) = actions.spin_speed_cap {
                            runner.total_spin_cap = cap.clamp(1.0, MAX_ANGULAR_SPEED);
                        }
                        runner.ult_spin_bonus = (runner.ult_spin_bonus + actions.spin_speed_delta)
                            .clamp(0.0, MAX_ANGULAR_SPEED);
                    }
                    ScriptHook::OnUltimateEnd => {
                        runner.ult_spin_bonus = 0.0;
                    }
                    _ => {
                        if let Some(cap) = actions.spin_speed_cap {
                            runner.passive_spin_cap = cap.clamp(1.0, MAX_ANGULAR_SPEED);
                        }
                        let before_mag = runner.passive_spin_mag;
                        let floor = if actions.spin_speed_delta < 0.0
                            && before_mag >= MIN_WEAPON_SPIN_SPEED
                        {
                            MIN_WEAPON_SPIN_SPEED
                        } else {
                            0.0
                        };
                        runner.passive_spin_mag = (before_mag + actions.spin_speed_delta)
                            .clamp(floor, runner.passive_spin_cap);
                    }
                }
            }

            if let Some(override_scale) = actions.weapon_scale_override {
                runner.passive_scale_bonus =
                    override_scale.clamp(MIN_WEAPON_SCALE, runner.passive_scale_cap) - 1.0;
            }
            if actions.weapon_scale_delta != 0.0 || actions.weapon_scale_cap.is_some() {
                match hook {
                    ScriptHook::OnUltimate => {
                        if let Some(cap) = actions.weapon_scale_cap {
                            let bounded = max_weapon_scale_override.map_or(cap, |m| cap.min(m));
                            runner.total_scale_cap =
                                bounded.clamp(MIN_WEAPON_SCALE, MAX_WEAPON_SCALE);
                        }
                        runner.ult_scale_bonus = (runner.ult_scale_bonus
                            + actions.weapon_scale_delta)
                            .clamp(0.0, MAX_WEAPON_SCALE);
                    }
                    ScriptHook::OnUltimateEnd => {
                        runner.ult_scale_bonus = 0.0;
                    }
                    _ => {
                        if let Some(cap) = actions.weapon_scale_cap {
                            let bounded = max_weapon_scale_override.map_or(cap, |m| cap.min(m));
                            runner.passive_scale_cap =
                                bounded.clamp(MIN_WEAPON_SCALE, MAX_WEAPON_SCALE);
                        }
                        let max_passive =
                            (runner.passive_scale_cap - 1.0).max(MIN_WEAPON_SCALE - 1.0);
                        runner.passive_scale_bonus = (runner.passive_scale_bonus
                            + actions.weapon_scale_delta)
                            .clamp(MIN_WEAPON_SCALE - 1.0, max_passive);
                    }
                }
            }

            runner.recompute_effective_stats();
            scale_changed = (runner.weapon_scale - prev_scale).abs() > 1e-5;

            if actions.stacks_delta > 0 {
                let inc = u32::try_from(actions.stacks_delta).unwrap_or(0);
                runner.stacks = runner.stacks.saturating_add(inc);
            } else if actions.stacks_delta < 0 {
                runner.stacks = runner
                    .stacks
                    .saturating_sub(actions.stacks_delta.unsigned_abs());
            }

            // Self-damage clamps to a minimum floor of 1.0 HP (never self-KOs, never charges Ult).
            if actions.self_damage > 0.0 && !runner.eliminated && runner.hp > 1.0 {
                runner.hp = (runner.hp - actions.self_damage).max(1.0);
            }

            // Self-heal clamps to <= max_hp and never revives an eliminated fighter.
            if actions.heal_amount > 0.0 && !runner.eliminated {
                let next_hp = (runner.hp + actions.heal_amount).min(runner.max_hp);
                healed_actual = (next_hp - runner.hp).max(0.0);
                runner.hp = next_hp;
            }

            if let Some(dr) = actions.damage_reduction_override {
                runner.damage_reduction = dr;
            }
            if let Some(thorns) = actions.body_thorns_override {
                runner.body_thorns = thorns;
            }
            if actions.projectile_damage_delta != 0.0 {
                let cap = actions
                    .projectile_damage_cap
                    .unwrap_or(MAX_SCRIPT_PROJECTILE_DAMAGE_BONUS);
                runner.projectile_damage_bonus = (runner.projectile_damage_bonus
                    + actions.projectile_damage_delta)
                    .clamp(0.0, cap);
            }
        }

        if healed_actual > 1e-3 {
            let heal_pos = self.runner_position(runner_id).unwrap_or(contact_pos);
            self.tick_events.push(SimEvent::Healed {
                tick: self.tick,
                runner_id: runner_id.to_owned(),
                amount: healed_actual,
                position: heal_pos,
            });
        }

        if actions.self_impulse.abs() > 1e-5 && !self.is_runner_eliminated(runner_id) {
            let dir = self.compute_move_impulse_direction(runner_id);
            self.apply_runner_impulse(
                runner_id,
                [dir[0] * actions.self_impulse, dir[1] * actions.self_impulse],
            );
        }

        if actions.hitstop_ticks > 0 {
            self.hit_stop_ticks = self.hit_stop_ticks.max(actions.hitstop_ticks);
        }

        if scale_changed {
            self.sync_single_weapon_shape(runner_id);
        }

        if let Some(prime_ticks) = actions.wall_slam_prime_ticks
            && let Some(tid) = target_id
            && tid != runner_id
            && !self.are_allies(runner_id, tid)
            && !self.is_runner_eliminated(tid)
        {
            self.wall_slam_primed.insert(
                tid.to_owned(),
                WallSlamPrime {
                    attacker_id: runner_id.to_owned(),
                    remaining_ticks: prime_ticks,
                },
            );
        }

        if actions.bonus_target_damage > 0.0
            && let Some(tid) = target_id
            && tid != runner_id
            && !self.are_allies(runner_id, tid)
            && !self.is_runner_eliminated(tid)
        {
            self.apply_bonus_target_damage(
                runner_id,
                tid,
                hook,
                actions.bonus_target_damage,
                contact_pos,
            );
        }

        if !actions.projectile_spawns.is_empty() && !self.is_runner_eliminated(runner_id) {
            self.spawn_projectiles_for_runner(runner_id, &actions.projectile_spawns);
        }

        actions.bonus_knockback
    }

    fn resolve_target_hp_ratio(&self, runner_id: &str, target_id: Option<&str>) -> f32 {
        let resolved_id = target_id.or_else(|| self.nearest_living_opponent_id(runner_id));
        let Some(tid) = resolved_id else {
            return 1.0;
        };
        self.runners.get(tid).map_or(1.0, |target| {
            if target.max_hp > 0.0 {
                (target.hp / target.max_hp).clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
    }

    fn nearest_living_opponent_id(&self, runner_id: &str) -> Option<&str> {
        let origin = self.runner_position(runner_id)?;
        let mut best_dist_sq = f32::INFINITY;
        let mut best_id: Option<&str> = None;

        for (other_id, other) in &self.runners {
            if other_id == runner_id || other.eliminated || self.are_allies(runner_id, other_id) {
                continue;
            }
            let Some(other_pos) = self.runner_position(other_id) else {
                continue;
            };
            let dx = other_pos[0] - origin[0];
            let dy = other_pos[1] - origin[1];
            let dist_sq = dx * dx + dy * dy;
            if dist_sq.is_finite() && dist_sq < best_dist_sq {
                best_dist_sq = dist_sq;
                best_id = Some(other_id.as_str());
            }
        }
        best_id
    }

    fn is_runner_hp_depleted(&self, runner_id: &str) -> bool {
        self.runners
            .get(runner_id)
            .is_some_and(|r| !r.eliminated && r.hp <= 0.0)
    }

    fn apply_bonus_target_damage(
        &mut self,
        attacker_id: &str,
        target_id: &str,
        hook: ScriptHook,
        raw_bonus_damage: f32,
        contact_pos: [f32; 2],
    ) {
        if !raw_bonus_damage.is_finite() || raw_bonus_damage <= 0.0 {
            return;
        }
        let target_dr = self
            .runners
            .get(target_id)
            .map_or(0.0, |t| t.damage_reduction);
        let bonus_damage = (raw_bonus_damage * (1.0 - target_dr)).max(0.0);
        if bonus_damage <= 0.0 {
            return;
        }
        let mut target_eliminated = false;
        if let Some(target) = self.runners.get_mut(target_id) {
            target.hp = (target.hp - bonus_damage).max(0.0);
            if target.hp <= 0.0 && !target.eliminated {
                target_eliminated = true;
            }
        }
        if let Some(attacker) = self.runners.get_mut(attacker_id) {
            attacker.damage_dealt += bonus_damage;
        }
        if let Some(entry) = self.stats.damage_dealt_by_runner.get_mut(attacker_id) {
            *entry += bonus_damage;
        }

        if hook == ScriptHook::OnWeaponImpact {
            // Fold Execute bonus into the current tick's Impact event so damage callout matches total.
            if let Some(SimEvent::Impact { damage, .. }) =
                self.tick_events.iter_mut().rev().find(|ev| {
                    matches!(
                        ev,
                        SimEvent::Impact {
                            attacker_id: a,
                            defender_id: d,
                            ..
                        } if a == attacker_id && d == target_id
                    )
                })
            {
                *damage += bonus_damage;
            }
        } else {
            // Thorns reflect on Parry emits an explicit Impact event for SFX and floating `-DMG`.
            self.stats.total_impacts = self.stats.total_impacts.saturating_add(1);
            self.tick_events.push(SimEvent::Impact {
                tick: self.tick,
                attacker_id: attacker_id.to_owned(),
                defender_id: target_id.to_owned(),
                damage: bonus_damage,
                position: contact_pos,
            });
        }

        if target_eliminated {
            let pos = self.runner_position(target_id).unwrap_or(contact_pos);
            self.eliminate_runner(target_id, Some(attacker_id), pos);
        } else {
            let charge = self
                .runners
                .get(target_id)
                .map_or(0.0, |r| bonus_damage * r.gauge_per_damage_taken);
            self.charge_ultimate_gauge(target_id, charge);
        }
    }

    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn spawn_projectiles_for_runner(
        &mut self,
        runner_id: &str,
        requests: &[ProjectileSpawnRequest],
    ) {
        let Some(runner_pos) = self.runner_position(runner_id) else {
            return;
        };
        let Some((body_radius, projectile_damage_bonus, damage_mult, projectile_cap_override)) =
            self.runners.get(runner_id).map(|r| {
                (
                    r.body_radius,
                    r.projectile_damage_bonus,
                    r.ov.damage_mult,
                    r.ov.projectile_cap_override,
                )
            })
        else {
            return;
        };
        let base_dir = self.compute_move_impulse_direction(runner_id);
        let base_angle = base_dir[1].atan2(base_dir[0]);
        let batch_len = requests.len();
        let global_projectile_cap = self.max_active_projectiles();

        for (idx, req) in requests.iter().enumerate() {
            // Cap active `ArcaneOrb` count per fighter (or custom `projectile_cap_override`)
            // by deterministically evicting the oldest projectile (smallest monotonic ID).
            let per_runner_cap = if req.kind == ProjectileKind::ArcaneOrb {
                Some(projectile_cap_override.unwrap_or(MAX_ACTIVE_ARCANE_ORBS_PER_RUNNER))
            } else {
                projectile_cap_override
            };
            if let Some(cap) = per_runner_cap {
                loop {
                    let mut oldest_id: Option<u64> = None;
                    let mut owned_count = 0_usize;
                    for (&pid, p) in &self.projectiles {
                        let matches_kind = projectile_cap_override.is_some() || p.kind == req.kind;
                        if p.owner_id == runner_id && matches_kind {
                            if oldest_id.is_none() {
                                oldest_id = Some(pid);
                            }
                            owned_count += 1;
                        }
                    }
                    if owned_count < cap {
                        break;
                    }
                    if let Some(evict_id) = oldest_id {
                        self.projectiles.remove(&evict_id);
                    } else {
                        break;
                    }
                }
            }
            if self.projectiles.len() >= global_projectile_cap {
                break;
            }
            let spawned_so_far = self
                .projectiles_spawned_this_tick
                .get(runner_id)
                .copied()
                .unwrap_or(0);
            if spawned_so_far >= MAX_PROJECTILES_PER_RUNNER_PER_TICK {
                break;
            }

            let fan_offset = if batch_len > 1 {
                let center = (batch_len as f32 - 1.0) * 0.5;
                (idx as f32 - center) * PROJECTILE_VOLLEY_SPREAD_RAD
            } else {
                0.0
            };
            let angle = base_angle + fan_offset;
            let (sin_a, cos_a) = angle.sin_cos();
            let dir = [cos_a, sin_a];

            // Spawn cleanly outside the owner's body rim aimed toward the target.
            let spawn_offset = body_radius + req.radius + 0.12;
            let mut sx = runner_pos[0] + dir[0] * spawn_offset;
            let mut sy = runner_pos[1] + dir[1] * spawn_offset;

            // Keep spawn point inside the convex arena wall half-planes if the owner hugs the rim.
            if let Some(boundary) = self.arena_boundary.as_ref() {
                for plane in &boundary.planes {
                    let max_proj = (plane.distance - req.radius - 0.04).max(0.5);
                    let [cos_t, sin_t] = plane.outward_normal;
                    let proj =
                        (sx - boundary.center[0]) * cos_t + (sy - boundary.center[1]) * sin_t;
                    if proj > max_proj {
                        let excess = proj - max_proj;
                        sx -= cos_t * excess;
                        sy -= sin_t * excess;
                    }
                }
            }

            let vx = dir[0] * req.speed;
            let vy = dir[1] * req.speed;
            if !sx.is_finite() || !sy.is_finite() || !vx.is_finite() || !vy.is_finite() {
                continue;
            }

            let id = self.next_projectile_id;
            self.next_projectile_id = self.next_projectile_id.saturating_add(1);
            *self
                .projectiles_spawned_this_tick
                .entry(runner_id.to_owned())
                .or_insert(0) += 1;

            let scaled_req_damage = if is_exact_one(damage_mult) {
                req.damage
            } else {
                req.damage * damage_mult
            };
            let effective_damage =
                (scaled_req_damage + projectile_damage_bonus).clamp(1.0, MAX_PROJECTILE_DAMAGE);
            self.projectiles.insert(
                id,
                ProjectileState {
                    id,
                    owner_id: runner_id.to_owned(),
                    kind: req.kind,
                    x: sx,
                    y: sy,
                    vx,
                    vy,
                    radius: req.radius,
                    damage: effective_damage,
                    ttl_ticks: req.ttl_ticks,
                    remaining_bounces: req.max_bounces,
                    bounce_count: 0,
                },
            );
            self.tick_events.push(SimEvent::ProjectileSpawned {
                tick: self.tick,
                projectile_id: id,
                owner_id: runner_id.to_owned(),
                projectile_kind: req.kind,
                position: [sx, sy],
                velocity: [vx, vy],
            });
        }
    }

    #[allow(clippy::too_many_lines)]
    fn step_projectiles(&mut self) {
        if self.projectiles.is_empty() {
            return;
        }
        let ids: Vec<u64> = self.projectiles.keys().copied().collect();
        let runner_ids: Vec<String> = self.runners.keys().cloned().collect();

        for id in ids {
            let Some(mut proj) = self.projectiles.remove(&id) else {
                self.signature_projectiles.remove(&id);
                continue;
            };
            let mut sig_meta = self.signature_projectiles.remove(&id);
            if proj.ttl_ticks <= 1 {
                continue;
            }
            proj.ttl_ticks -= 1;

            // Gentle deterministic homing for `StarfallRicochet` signature orbs.
            if let Some(ref meta) = sig_meta
                && meta.homing_rate_rad_per_sec > 0.0
            {
                let mut best_dist_sq = f32::INFINITY;
                let mut best_dir: Option<[f32; 2]> = None;
                for rid in &runner_ids {
                    if rid == &proj.owner_id
                        || self.are_allies(rid, &proj.owner_id)
                        || self.is_runner_eliminated(rid)
                    {
                        continue;
                    }
                    if let Some(rpos) = self.runner_position(rid) {
                        let dx = rpos[0] - proj.x;
                        let dy = rpos[1] - proj.y;
                        let dsq = dx * dx + dy * dy;
                        if dsq.is_finite() && dsq < best_dist_sq {
                            best_dist_sq = dsq;
                            best_dir = Some([dx, dy]);
                        }
                    }
                }
                if let Some(dir) = best_dir {
                    let steered = steer_velocity_toward(
                        [proj.vx, proj.vy],
                        dir,
                        meta.homing_rate_rad_per_sec * FIXED_DT,
                    );
                    proj.vx = steered[0];
                    proj.vy = steered[1];
                }
            }

            let prev = [proj.x, proj.y];
            let mut next = [proj.x + proj.vx * FIXED_DT, proj.y + proj.vy * FIXED_DT];
            if !next[0].is_finite() || !next[1].is_finite() {
                continue;
            }

            let ignore_blade_parry = sig_meta.as_ref().is_some_and(|m| m.ignore_blade_parry);
            // 1. Check opponent weapon blades (immune to own owner_id and allies).
            let mut parried_by: Option<(String, [f32; 2])> = None;
            if !ignore_blade_parry {
                for rid in &runner_ids {
                    if rid == &proj.owner_id || self.are_allies(rid, &proj.owner_id) {
                        continue;
                    }
                    let Some(runner) = self.runners.get(rid) else {
                        continue;
                    };
                    if runner.eliminated {
                        continue;
                    }
                    let Some(rpos) = self.runner_position(rid) else {
                        continue;
                    };
                    let (sin_w, cos_w) = runner.weapon_angle.sin_cos();
                    let start_r = runner.body_radius;
                    let end_r =
                        runner.body_radius + runner.base_weapon_length * runner.weapon_scale;
                    let blade_a = [rpos[0] + cos_w * start_r, rpos[1] + sin_w * start_r];
                    let blade_b = [rpos[0] + cos_w * end_r, rpos[1] + sin_w * end_r];
                    let hit_r = proj.radius + runner.effective_weapon_thickness() * 0.5;
                    if segment_to_segment_dist_sq(prev, next, blade_a, blade_b) <= hit_r * hit_r {
                        parried_by = Some((rid.clone(), next));
                        break;
                    }
                }
            }
            if let Some((defender_id, contact_pos)) = parried_by {
                let (first_id, second_id) = canonical_pair(&proj.owner_id, &defender_id);
                let speed = sanitize_finite(proj.vx.hypot(proj.vy), 0.0, MAX_LINEAR_SPEED * 2.0)
                    .unwrap_or(0.0);
                if let Some(defender) = self.runners.get_mut(&defender_id) {
                    defender.parry_count = defender.parry_count.saturating_add(1);
                }
                self.stats.total_parries = self.stats.total_parries.saturating_add(1);
                if let Some(entry) = self.stats.parries_by_runner.get_mut(&defender_id) {
                    *entry = entry.saturating_add(1);
                }
                self.charge_ultimate_gauge(&defender_id, PROJECTILE_PARRY_GAUGE_BONUS);
                self.tick_events.push(SimEvent::Parry {
                    tick: self.tick,
                    first_id,
                    second_id,
                    position: contact_pos,
                    impact_speed: speed,
                });
                continue;
            }

            // 2. Check opponent runner bodies (immune to own owner_id and allies).
            let is_piercing = sig_meta.as_ref().is_some_and(|m| m.piercing);
            let mut hit_targets: Vec<(String, [f32; 2])> = Vec::new();
            for rid in &runner_ids {
                if rid == &proj.owner_id || self.are_allies(rid, &proj.owner_id) {
                    continue;
                }
                if let Some(ref meta) = sig_meta
                    && meta.hit_targets.contains(rid)
                {
                    continue;
                }
                let Some(runner) = self.runners.get(rid) else {
                    continue;
                };
                if runner.eliminated {
                    continue;
                }
                let Some(rpos) = self.runner_position(rid) else {
                    continue;
                };
                let hit_r = runner.body_radius + proj.radius;
                if point_to_segment_dist_sq(rpos, prev, next) <= hit_r * hit_r {
                    hit_targets.push((rid.clone(), next));
                    if !is_piercing {
                        break;
                    }
                }
            }
            if !hit_targets.is_empty() {
                for (target_id, contact_pos) in hit_targets {
                    if let Some(ref mut meta) = sig_meta {
                        meta.hit_targets.insert(target_id.clone());
                    }
                    let mut raw_proj_dmg = proj.damage;
                    let mut kb_mag = PROJECTILE_KNOCKBACK_IMPULSE;
                    if let Some(ref meta) = sig_meta {
                        kb_mag = meta.knockback_impulse;
                        let cd_key = (proj.owner_id.clone(), target_id.clone());
                        if !meta.piercing && self.signature_target_cooldowns.contains_key(&cd_key) {
                            // Point-blank micro i-frame blocks stacked single-tick volley hits.
                            raw_proj_dmg = 0.0;
                        } else {
                            self.signature_target_cooldowns
                                .insert(cd_key, SIGNATURE_MICRO_IFRAME_TICKS);
                            if !meta.piercing {
                                let cast_key = (meta.cast_id, target_id.clone());
                                let hit_idx = self
                                    .signature_cast_hit_counts
                                    .get(&cast_key)
                                    .copied()
                                    .unwrap_or(0);
                                raw_proj_dmg *= multi_hit_decay(hit_idx);
                                self.signature_cast_hit_counts
                                    .insert(cast_key, hit_idx.saturating_add(1));
                            }
                        }
                    }

                    let (target_dr, target_body_thorns) = self
                        .runners
                        .get(&target_id)
                        .map_or((0.0, 0.0), |t| (t.damage_reduction, t.body_thorns));
                    let effective_damage = (raw_proj_dmg * (1.0 - target_dr)).max(0.0);
                    if effective_damage <= 0.0 {
                        continue;
                    }

                    let mut eliminated_now = false;
                    if let Some(target) = self.runners.get_mut(&target_id) {
                        target.hp = (target.hp - effective_damage).max(0.0);
                        if target.hp <= 0.0 && !target.eliminated {
                            eliminated_now = true;
                        }
                    }
                    if let Some(owner) = self.runners.get_mut(&proj.owner_id) {
                        owner.damage_dealt += effective_damage;
                    }
                    self.stats.total_impacts = self.stats.total_impacts.saturating_add(1);
                    if let Some(entry) = self.stats.damage_dealt_by_runner.get_mut(&proj.owner_id) {
                        *entry += effective_damage;
                    }

                    let dir = normalize_or_fallback(proj.vx, proj.vy);
                    self.apply_runner_impulse(&target_id, [dir[0] * kb_mag, dir[1] * kb_mag]);

                    let owner_charge = self
                        .runners
                        .get(&proj.owner_id)
                        .map_or(0.0, |r| r.gauge_per_impact * PROJECTILE_HIT_GAUGE_FRACTION);
                    self.charge_ultimate_gauge(&proj.owner_id, owner_charge);
                    if !eliminated_now {
                        let target_charge = self
                            .runners
                            .get(&target_id)
                            .map_or(0.0, |r| effective_damage * r.gauge_per_damage_taken);
                        self.charge_ultimate_gauge(&target_id, target_charge);
                    }

                    self.tick_events.push(SimEvent::ProjectileHit {
                        tick: self.tick,
                        projectile_id: proj.id,
                        owner_id: proj.owner_id.clone(),
                        target_id: target_id.clone(),
                        projectile_kind: proj.kind,
                        damage: effective_damage,
                        position: contact_pos,
                    });

                    let _ = self.invoke_runner_hook(
                        &proj.owner_id,
                        ScriptHook::OnProjectileHit,
                        contact_pos,
                        Some(&target_id),
                    );

                    if eliminated_now || self.is_runner_hp_depleted(&target_id) {
                        let tpos = self.runner_position(&target_id).unwrap_or(contact_pos);
                        self.eliminate_runner(&target_id, Some(&proj.owner_id), tpos);
                    } else if target_body_thorns > 0.0 && !self.is_runner_eliminated(&proj.owner_id)
                    {
                        self.apply_body_thorns_reflection(
                            &target_id,
                            &proj.owner_id,
                            target_body_thorns,
                            contact_pos,
                        );
                    }
                }
                if !is_piercing {
                    continue;
                }
            }

            // 3. Check central cog obstacles (`RotatingIronCog`).
            let mut despawn = false;
            let cog_list: Vec<(String, f32)> = self
                .cog_obstacles
                .iter()
                .map(|(k, &r)| (k.clone(), r))
                .collect();
            for (cog_id, cog_r) in cog_list {
                let cog_pos = self.prefab_position(&cog_id).unwrap_or([0.0, 0.0]);
                let min_dist = cog_r + proj.radius;
                let dx = next[0] - cog_pos[0];
                let dy = next[1] - cog_pos[1];
                if dx * dx + dy * dy <= min_dist * min_dist {
                    if proj.remaining_bounces > 0 {
                        let normal = normalize_or_fallback(dx, dy);
                        let reflected = reflect_velocity([proj.vx, proj.vy], normal);
                        proj.vx = reflected[0];
                        proj.vy = reflected[1];
                        next = [
                            cog_pos[0] + normal[0] * (min_dist + 0.03),
                            cog_pos[1] + normal[1] * (min_dist + 0.03),
                        ];
                        proj.remaining_bounces -= 1;
                    } else {
                        despawn = true;
                    }
                    break;
                }
            }
            if despawn {
                continue;
            }

            // 4. Check arena boundary (dynamic convex polygon half-planes or rect bounds).
            if let Some(boundary) = self.arena_boundary.as_ref() {
                let mut hit_face_normal: Option<[f32; 2]> = None;
                let mut worst_excess = 0.0_f32;
                for plane in &boundary.planes {
                    let max_proj = (plane.distance - proj.radius).max(0.5);
                    let [cos_t, sin_t] = plane.outward_normal;
                    let signed = (next[0] - boundary.center[0]) * cos_t
                        + (next[1] - boundary.center[1]) * sin_t;
                    if signed >= max_proj {
                        let excess = signed - max_proj;
                        if hit_face_normal.is_none() || excess > worst_excess {
                            worst_excess = excess;
                            hit_face_normal = Some([-cos_t, -sin_t]);
                        }
                    }
                }
                if let Some(inward) = hit_face_normal {
                    if proj.remaining_bounces > 0 {
                        let reflected = reflect_velocity([proj.vx, proj.vy], inward);
                        proj.vx = reflected[0];
                        proj.vy = reflected[1];
                        // Push cleanly inside all polygon half-planes so corners never trap orbs.
                        for plane in &boundary.planes {
                            let max_proj = (plane.distance - proj.radius).max(0.5);
                            let [cos_t, sin_t] = plane.outward_normal;
                            let signed = (next[0] - boundary.center[0]) * cos_t
                                + (next[1] - boundary.center[1]) * sin_t;
                            if signed > max_proj - 0.03 {
                                let push = signed - (max_proj - 0.03);
                                next[0] -= cos_t * push;
                                next[1] -= sin_t * push;
                            }
                        }
                        proj.remaining_bounces -= 1;
                        let owner_passive_enabled = self
                            .runners
                            .get(&proj.owner_id)
                            .is_none_or(|r| r.ov.passive_enabled);
                        if owner_passive_enabled {
                            escalate_arcane_orb(&mut proj);
                        }
                        // Re-clamp inside half-planes using the updated escalated radius.
                        for plane in &boundary.planes {
                            let max_proj = (plane.distance - proj.radius).max(0.5);
                            let [cos_t, sin_t] = plane.outward_normal;
                            let signed = (next[0] - boundary.center[0]) * cos_t
                                + (next[1] - boundary.center[1]) * sin_t;
                            if signed > max_proj - 0.03 {
                                let push = signed - (max_proj - 0.03);
                                next[0] -= cos_t * push;
                                next[1] -= sin_t * push;
                            }
                        }
                    } else {
                        continue;
                    }
                }
            } else {
                let max_x = (self.arena_half_width - proj.radius).max(0.5);
                let max_y = (self.arena_half_height - proj.radius).max(0.5);
                let hit_x = next[0].abs() >= max_x;
                let hit_y = next[1].abs() >= max_y;
                if hit_x || hit_y {
                    if proj.remaining_bounces > 0 {
                        if hit_x {
                            proj.vx = -proj.vx;
                            next[0] = next[0].clamp(-max_x + 0.03, max_x - 0.03);
                        }
                        if hit_y {
                            proj.vy = -proj.vy;
                            next[1] = next[1].clamp(-max_y + 0.03, max_y - 0.03);
                        }
                        proj.remaining_bounces -= 1;
                        let owner_passive_enabled = self
                            .runners
                            .get(&proj.owner_id)
                            .is_none_or(|r| r.ov.passive_enabled);
                        if owner_passive_enabled {
                            escalate_arcane_orb(&mut proj);
                        }
                    } else {
                        continue;
                    }
                }
            }

            proj.x = next[0];
            proj.y = next[1];
            if proj.x.is_finite()
                && proj.y.is_finite()
                && proj.vx.is_finite()
                && proj.vy.is_finite()
            {
                self.projectiles.insert(id, proj);
                if let Some(meta) = sig_meta {
                    self.signature_projectiles.insert(id, meta);
                }
            }
        }
    }

    /// Computes a deterministic unit impulse vector aimed at the nearest living opponent
    /// (tie-broken by canonical `BTreeMap` runner ID order), falling back to `weapon_angle`.
    fn compute_move_impulse_direction(&self, runner_id: &str) -> [f32; 2] {
        let fallback = self.runners.get(runner_id).map_or([1.0, 0.0], |r| {
            let (s, c) = r.weapon_angle.sin_cos();
            [c, s]
        });
        let Some(origin) = self.runner_position(runner_id) else {
            return fallback;
        };

        let mut best_dist_sq = f32::INFINITY;
        let mut best_vec: Option<[f32; 2]> = None;

        // `self.runners` is a `BTreeMap`, so strict `<` deterministically tie-breaks by canonical ID.
        for (other_id, other) in &self.runners {
            if other_id == runner_id || other.eliminated || self.are_allies(runner_id, other_id) {
                continue;
            }
            let Some(other_pos) = self.runner_position(other_id) else {
                continue;
            };
            let dx = other_pos[0] - origin[0];
            let dy = other_pos[1] - origin[1];
            let dist_sq = dx * dx + dy * dy;
            if dist_sq.is_finite() && dist_sq < best_dist_sq {
                best_dist_sq = dist_sq;
                best_vec = Some([dx, dy]);
            }
        }

        if let Some([dx, dy]) = best_vec {
            let dist = dx.hypot(dy);
            if dist.is_finite() && dist >= 1e-4 {
                return [dx / dist, dy / dist];
            }
        }
        fallback
    }

    fn eliminate_runner(&mut self, runner_id: &str, killer_id: Option<&str>, position: [f32; 2]) {
        let mut was_ultimate_active = false;
        if let Some(runner) = self.runners.get_mut(runner_id) {
            if runner.eliminated {
                return;
            }
            runner.eliminated = true;
            runner.hp = 0.0;
            if runner.ultimate_active_ticks > 0 {
                was_ultimate_active = true;
                runner.ultimate_active_ticks = 0;
            }
            runner.signature = None;
            if let Some(body_col) = self.collider_set.get_mut(runner.body_collider) {
                body_col.set_enabled(false);
            }
            if let Some(weapon_col) = self.collider_set.get_mut(runner.weapon_collider) {
                weapon_col.set_enabled(false);
            }
            if let Some(rb) = self.rigid_body_set.get_mut(runner.body_handle) {
                rb.set_linvel(Vector::new(0.0, 0.0), false);
                rb.set_angvel(0.0, false);
                rb.set_enabled(false);
            }
        }

        self.wall_slam_primed.remove(runner_id);
        if was_ultimate_active {
            self.tick_events.push(SimEvent::UltimateEnded {
                tick: self.tick,
                runner_id: runner_id.to_owned(),
                position,
            });
            if self.ultimate_mode == UltimateMode::Classic {
                let _ = self.invoke_runner_hook_inner(
                    runner_id,
                    ScriptHook::OnUltimateEnd,
                    position,
                    None,
                    0.0,
                    true,
                );
            }
            if let Some(runner) = self.runners.get_mut(runner_id) {
                runner.clear_ultimate_bonuses();
            }
        }

        self.tick_events.push(SimEvent::Eliminated {
            tick: self.tick,
            runner_id: runner_id.to_owned(),
            killer_id: killer_id.map(str::to_owned),
            position,
        });
    }

    fn update_match_completion(&mut self) {
        if self.stats.is_finished {
            return;
        }

        let has_teams = self.runners.values().any(|r| r.team_id.is_some());
        #[allow(clippy::cast_precision_loss)]
        let elapsed_secs = (self.tick as f32) * FIXED_DT;

        if has_teams {
            let mut living_teams: BTreeSet<u8> = BTreeSet::new();
            for runner in self.runners.values() {
                if !runner.eliminated
                    && let Some(team) = runner.team_id
                {
                    living_teams.insert(team);
                }
            }
            if living_teams.len() <= 1 {
                self.stats.is_finished = true;
                if let Some(&win_team) = living_teams.iter().next() {
                    self.stats.winning_team = Some(win_team);
                    // Lead survivor contract: highest remaining HP, tie-broken by damage_dealt DESC,
                    // then canonical runner ID ASC (`BTreeMap` iteration order).
                    self.stats.winner_id = self
                        .runners
                        .iter()
                        .filter(|(_, r)| !r.eliminated && r.team_id == Some(win_team))
                        .max_by(|(id_a, a), (id_b, b)| {
                            a.hp.total_cmp(&b.hp)
                                .then_with(|| a.damage_dealt.total_cmp(&b.damage_dealt))
                                .then_with(|| id_b.cmp(id_a))
                        })
                        .map(|(id, _)| id.clone());
                } else {
                    self.stats.winning_team = None;
                    self.stats.winner_id = None;
                }
            } else if elapsed_secs >= self.max_duration_secs {
                self.stats.is_finished = true;
                self.stats.winning_team = None;
                self.stats.winner_id = None;
            }
            return;
        }

        let survivors: Vec<&String> = self
            .runners
            .iter()
            .filter_map(|(id, r)| (!r.eliminated).then_some(id))
            .collect();

        if self.initial_contestants >= 2 && survivors.len() <= 1 {
            self.stats.is_finished = true;
            self.stats.winner_id = survivors.first().map(|id| (*id).clone());
        } else if elapsed_secs >= self.max_duration_secs {
            self.stats.is_finished = true;
            self.stats.winner_id = if survivors.len() == 1 {
                survivors.first().map(|id| (*id).clone())
            } else {
                None
            };
        }
    }

    fn sync_all_weapon_colliders(&mut self) {
        for runner in self.runners.values() {
            if runner.eliminated {
                continue;
            }
            let body_rot = self
                .rigid_body_set
                .get(runner.body_handle)
                .map_or(0.0, |rb| rb.rotation().angle());
            let local_angle = runner.weapon_angle - body_rot;
            let effective_len = runner.base_weapon_length * runner.weapon_scale;
            let offset_r = runner.body_radius + (effective_len * 0.5);
            let (sin_a, cos_a) = local_angle.sin_cos();

            if let Some(col) = self.collider_set.get_mut(runner.weapon_collider) {
                col.set_translation_wrt_parent(Vector::new(offset_r * cos_a, offset_r * sin_a));
                col.set_rotation_wrt_parent(local_angle);
            }
        }
    }

    fn sync_single_weapon_shape(&mut self, runner_id: &str) {
        let Some(runner) = self.runners.get(runner_id) else {
            return;
        };
        let half_len = (runner.base_weapon_length * runner.weapon_scale * 0.5).max(0.05);
        let half_thick = (runner.effective_weapon_thickness() * 0.5).max(0.02);
        if let Some(col) = self.collider_set.get_mut(runner.weapon_collider) {
            col.set_shape(SharedShape::cuboid(half_len, half_thick));
        }
    }

    fn clamp_runner_velocities_and_advance_weapons(&mut self) {
        if self.physics == PhysicsProfile::Bouncy {
            self.clamp_bouncy_runners_and_advance_weapons();
            return;
        }
        for runner in self.runners.values_mut() {
            if runner.eliminated {
                continue;
            }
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

    fn apply_runner_impulse(&mut self, runner_id: &str, impulse: [f32; 2]) {
        let Some(ix) = sanitize_finite(impulse[0], -50.0, 50.0) else {
            return;
        };
        let Some(iy) = sanitize_finite(impulse[1], -50.0, 50.0) else {
            return;
        };
        if let Some(runner) = self.runners.get(runner_id)
            && !runner.eliminated
            && let Some(rb) = self.rigid_body_set.get_mut(runner.body_handle)
        {
            rb.apply_impulse(Vector::new(ix, iy), true);
        }
    }

    fn runner_position(&self, runner_id: &str) -> Option<[f32; 2]> {
        let runner = self.runners.get(runner_id)?;
        let rb = self.rigid_body_set.get(runner.body_handle)?;
        let pos = rb.translation();
        Some([pos.x, pos.y])
    }

    fn runner_velocity(&self, runner_id: &str) -> Option<[f32; 2]> {
        let runner = self.runners.get(runner_id)?;
        let rb = self.rigid_body_set.get(runner.body_handle)?;
        let vel = rb.linvel();
        Some([vel.x, vel.y])
    }

    fn prefab_position(&self, prefab_id: &str) -> Option<[f32; 2]> {
        if let Some(dyn_prefab) = self.dynamic_prefabs.get(prefab_id)
            && let Some(rb) = self.rigid_body_set.get(dyn_prefab.body_handle)
        {
            let pos = rb.translation();
            return Some([pos.x, pos.y]);
        }
        self.static_prefabs.get(prefab_id).map(|p| p.position)
    }

    fn is_runner_eliminated(&self, runner_id: &str) -> bool {
        self.runners
            .get(runner_id)
            .is_none_or(|runner| runner.eliminated)
    }
}

#[allow(clippy::too_many_arguments)]
fn make_sig_effect(
    runner_id: &str,
    kind: SignatureKind,
    phase: SignaturePhase,
    progress: f32,
    origin: [f32; 2],
    target_pos: [f32; 2],
    angle_rad: f32,
    radius_m: f32,
    step_index: u8,
    empowered: bool,
) -> SignatureEffectSnapshot {
    SignatureEffectSnapshot {
        runner_id: runner_id.to_owned(),
        kind,
        phase,
        progress: progress.clamp(0.0, 1.0),
        origin,
        target_pos,
        angle_rad,
        radius_m,
        step_index,
        empowered,
    }
}

fn clamp_runner_to_boundary(
    boundary: &ArenaBoundary,
    radius: f32,
    pos: &mut [f32; 2],
    vel: &mut [f32; 2],
) {
    for _pass in 0..2 {
        for plane in &boundary.planes {
            let max_proj = (plane.distance - radius).max(0.5);
            let [cos_t, sin_t] = plane.outward_normal;
            let proj =
                (pos[0] - boundary.center[0]) * cos_t + (pos[1] - boundary.center[1]) * sin_t;
            if proj > max_proj + 0.005 {
                let excess = proj - max_proj;
                pos[0] -= cos_t * excess;
                pos[1] -= sin_t * excess;
                let out_dot = vel[0] * cos_t + vel[1] * sin_t;
                if out_dot > 0.0 {
                    let factor = (1.0 + BOUNCY_WALL_RESTITUTION) * out_dot;
                    vel[0] -= factor * cos_t;
                    vel[1] -= factor * sin_t;
                    // Prevent slow floor scraping along flat or 45-degree bottom faces under gravity.
                    if -sin_t > 0.45 && vel[1] < 2.5 {
                        vel[1] = 2.5;
                    }
                }
            }
        }
    }
}

fn extract_arena_bounds(
    compiled: &CompiledArena,
) -> (Option<ArenaBoundary>, BTreeMap<String, f32>) {
    let mut arena_boundary = None;
    let mut cog_obstacles = BTreeMap::new();
    for (id, resolved) in &compiled.prefabs {
        match resolved.prefab {
            PrefabKind::ColosseumRing {
                outer_radius,
                wall_thickness,
                segments,
            } => {
                let segs = segments.max(8);
                let step = TAU / f32::from(segs);
                let inner_apothem = (outer_radius - wall_thickness).max(1.0);
                let planes = (0..segs)
                    .map(|idx| {
                        let theta = resolved.rotation_rad + f32::from(idx) * step;
                        let (sin_t, cos_t) = theta.sin_cos();
                        WallHalfPlane {
                            outward_normal: [cos_t, sin_t],
                            distance: inner_apothem,
                        }
                    })
                    .collect();
                arena_boundary = Some(ArenaBoundary {
                    center: resolved.position,
                    planes,
                });
            }
            PrefabKind::ChamferedSquare {
                half_extent,
                chamfer,
                wall_thickness,
            } => {
                let (inner_h, inner_c) =
                    chamfered_square_inner_params(half_extent, chamfer, wall_thickness);
                let planes = chamfered_square_half_planes_local(inner_h, inner_c)
                    .into_iter()
                    .map(|(n_local, dist)| WallHalfPlane {
                        outward_normal: rotate_2d(n_local, resolved.rotation_rad),
                        distance: dist.max(1.0),
                    })
                    .collect();
                arena_boundary = Some(ArenaBoundary {
                    center: resolved.position,
                    planes,
                });
            }
            PrefabKind::RotatingIronCog { radius, .. } => {
                cog_obstacles.insert(id.clone(), radius);
            }
            PrefabKind::StoneSpawnPit { .. } => {}
        }
    }
    (arena_boundary, cog_obstacles)
}

fn apply_collider_material(
    builder: ColliderBuilder,
    physics: PhysicsProfile,
    classic_restitution: f32,
    classic_friction: f32,
    bouncy_restitution: f32,
    bouncy_friction: f32,
) -> ColliderBuilder {
    match physics {
        PhysicsProfile::Bouncy => builder
            .restitution(bouncy_restitution)
            .friction(bouncy_friction)
            .restitution_combine_rule(CoefficientCombineRule::Max)
            .friction_combine_rule(CoefficientCombineRule::Min),
        PhysicsProfile::Classic => builder
            .restitution(classic_restitution)
            .friction(classic_friction),
    }
}

fn decrement_cooldowns<K: Ord>(map: &mut BTreeMap<K, u32>) {
    map.retain(|_, remaining| {
        if *remaining > 1 {
            *remaining -= 1;
            true
        } else {
            false
        }
    });
}

fn alloc_tag(next_tag: &mut u128) -> u128 {
    let tag = *next_tag;
    *next_tag = next_tag.saturating_add(1);
    tag
}

#[allow(clippy::too_many_arguments)]
fn spawn_arena_prefabs(
    compiled: &CompiledArena,
    physics: PhysicsProfile,
    rigid_body_set: &mut RigidBodySet,
    collider_set: &mut ColliderSet,
    collider_entities: &mut BTreeMap<u128, ColliderEntity>,
    next_tag: &mut u128,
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
                    id,
                    resolved,
                    outer_radius,
                    wall_thickness,
                    segments,
                    physics,
                    wall_groups,
                    collider_set,
                    collider_entities,
                    next_tag,
                );
                static_prefabs.insert(id.clone(), resolved.clone());
            }
            PrefabKind::ChamferedSquare {
                half_extent,
                chamfer,
                wall_thickness,
            } => {
                spawn_chamfered_square(
                    id,
                    resolved,
                    half_extent,
                    chamfer,
                    wall_thickness,
                    physics,
                    wall_groups,
                    collider_set,
                    collider_entities,
                    next_tag,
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
                contact_damage,
            } => {
                let handle = spawn_rotating_cog(
                    id,
                    resolved,
                    radius,
                    teeth,
                    angular_speed,
                    contact_damage,
                    physics,
                    hazard_groups,
                    rigid_body_set,
                    collider_set,
                    collider_entities,
                    next_tag,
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

#[allow(clippy::too_many_arguments)]
fn spawn_colosseum_ring(
    prefab_id: &str,
    resolved: &ResolvedPrefab,
    outer_radius: f32,
    wall_thickness: f32,
    segments: u16,
    physics: PhysicsProfile,
    groups: InteractionGroups,
    collider_set: &mut ColliderSet,
    collider_entities: &mut BTreeMap<u128, ColliderEntity>,
    next_tag: &mut u128,
) {
    let count = usize::from(segments);
    let mid_radius = outer_radius - (wall_thickness * 0.5);
    let step = TAU / f32::from(segments);
    let half_chord = (mid_radius * (step * 0.5).sin()) + (wall_thickness * 0.15);
    let half_thick = wall_thickness * 0.5;

    for idx in 0..count {
        let idx_u16 = u16::try_from(idx).unwrap_or(0);
        let theta = resolved.rotation_rad + (f32::from(idx_u16) * step);
        let (sin_t, cos_t) = theta.sin_cos();
        let cx = resolved.position[0] + mid_radius * cos_t;
        let cy = resolved.position[1] + mid_radius * sin_t;

        let tag = alloc_tag(next_tag);
        let collider = apply_collider_material(
            ColliderBuilder::cuboid(half_thick, half_chord)
                .translation(Vector::new(cx, cy))
                .rotation(theta)
                .collision_groups(groups)
                .user_data(tag),
            physics,
            0.85,
            0.15,
            BOUNCY_WALL_RESTITUTION,
            BOUNCY_WALL_FRICTION,
        )
        .build();
        collider_set.insert(collider);
        collider_entities.insert(
            tag,
            ColliderEntity::Wall {
                prefab_id: prefab_id.to_owned(),
            },
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_chamfered_square(
    prefab_id: &str,
    resolved: &ResolvedPrefab,
    half_extent: f32,
    chamfer: f32,
    wall_thickness: f32,
    physics: PhysicsProfile,
    groups: InteractionGroups,
    collider_set: &mut ColliderSet,
    collider_entities: &mut BTreeMap<u128, ColliderEntity>,
    next_tag: &mut u128,
) {
    let half_thick = wall_thickness * 0.5;
    let (mid_h, mid_c) = chamfered_square_inner_params(half_extent, chamfer, half_thick);
    let verts =
        chamfered_square_world_vertices(resolved.position, resolved.rotation_rad, mid_h, mid_c);
    // Extend each wall cuboid along its tangent to the outer 135-degree miter intersection
    // (`tan(22.5 deg) = sqrt(2) - 1`); because the arena is convex, the overlap stays strictly
    // inside the solid wall and never protrudes into the playable interior.
    let miter_ext = half_thick * (SQRT_2 - 1.0) + 0.02;

    for idx in 0..8 {
        let a = verts.get(idx).copied().unwrap_or([0.0, 0.0]);
        let b = verts.get((idx + 1) % 8).copied().unwrap_or([0.0, 0.0]);
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = dx.hypot(dy);
        if len <= 1e-5 {
            continue;
        }
        let mid_x = f32::midpoint(a[0], b[0]);
        let mid_y = f32::midpoint(a[1], b[1]);
        let nx = dy / len;
        let ny = -dx / len;
        let theta = ny.atan2(nx);

        let tag = alloc_tag(next_tag);
        let collider = apply_collider_material(
            ColliderBuilder::cuboid(half_thick, len * 0.5 + miter_ext)
                .translation(Vector::new(mid_x, mid_y))
                .rotation(theta)
                .collision_groups(groups)
                .user_data(tag),
            physics,
            0.85,
            0.15,
            BOUNCY_WALL_RESTITUTION,
            BOUNCY_WALL_FRICTION,
        )
        .build();
        collider_set.insert(collider);
        collider_entities.insert(
            tag,
            ColliderEntity::Wall {
                prefab_id: prefab_id.to_owned(),
            },
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_rotating_cog(
    prefab_id: &str,
    resolved: &ResolvedPrefab,
    radius: f32,
    teeth: u8,
    angular_speed: f32,
    contact_damage: f32,
    physics: PhysicsProfile,
    groups: InteractionGroups,
    rigid_body_set: &mut RigidBodySet,
    collider_set: &mut ColliderSet,
    collider_entities: &mut BTreeMap<u128, ColliderEntity>,
    next_tag: &mut u128,
) -> RigidBodyHandle {
    let body = RigidBodyBuilder::kinematic_velocity_based()
        .translation(Vector::new(resolved.position[0], resolved.position[1]))
        .rotation(resolved.rotation_rad)
        .angvel(angular_speed)
        .build();
    let handle = rigid_body_set.insert(body);

    let hub_radius = radius * 0.72;
    let hub_tag = alloc_tag(next_tag);
    let hub = apply_collider_material(
        ColliderBuilder::ball(hub_radius)
            .collision_groups(groups)
            .user_data(hub_tag),
        physics,
        0.95,
        0.1,
        BOUNCY_COG_RESTITUTION,
        BOUNCY_COG_FRICTION,
    )
    .build();
    collider_set.insert_with_parent(hub, handle, rigid_body_set);
    collider_entities.insert(
        hub_tag,
        ColliderEntity::Hazard {
            prefab_id: prefab_id.to_owned(),
            contact_damage,
        },
    );

    let tooth_half_len = (radius - hub_radius) * 0.55;
    let tooth_half_width = (radius * 0.14).max(0.08);
    let tooth_center_r = hub_radius + tooth_half_len * 0.65;
    let step = TAU / f32::from(teeth);

    for idx in 0..teeth {
        let theta = f32::from(idx) * step;
        let (sin_t, cos_t) = theta.sin_cos();
        let tooth_tag = alloc_tag(next_tag);
        let tooth = apply_collider_material(
            ColliderBuilder::cuboid(tooth_half_len, tooth_half_width)
                .translation(Vector::new(tooth_center_r * cos_t, tooth_center_r * sin_t))
                .rotation(theta)
                .collision_groups(groups)
                .user_data(tooth_tag),
            physics,
            0.95,
            0.1,
            BOUNCY_COG_RESTITUTION,
            BOUNCY_COG_FRICTION,
        )
        .build();
        collider_set.insert_with_parent(tooth, handle, rigid_body_set);
        collider_entities.insert(
            tooth_tag,
            ColliderEntity::Hazard {
                prefab_id: prefab_id.to_owned(),
                contact_damage,
            },
        );
    }

    handle
}

#[allow(clippy::too_many_arguments)]
fn spawn_contestants(
    config: &MatchConfig,
    compiled: &CompiledArena,
    compiled_match: &CompiledMatch,
    rng: &mut ChaCha8Rng,
    rigid_body_set: &mut RigidBodySet,
    collider_set: &mut ColliderSet,
    collider_entities: &mut BTreeMap<u128, ColliderEntity>,
    next_tag: &mut u128,
) -> Result<BTreeMap<String, RunnerState>, SimError> {
    let body_groups = InteractionGroups::new(
        Group::from_bits_truncate(GROUP_RUNNER_BODY),
        Group::from_bits_truncate(
            GROUP_ARENA_WALL | GROUP_ARENA_HAZARD | GROUP_RUNNER_BODY | GROUP_WEAPON_BLADE,
        ),
        InteractionTestMode::And,
    );
    let weapon_groups = InteractionGroups::new(
        Group::from_bits_truncate(GROUP_WEAPON_BLADE),
        Group::from_bits_truncate(GROUP_RUNNER_BODY | GROUP_WEAPON_BLADE),
        InteractionTestMode::And,
    );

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
        let runner = spawn_single_contestant(
            id,
            contestant,
            contestant.effective_ultimate_enabled(&config.rules),
            config.rules.ultimate_mode,
            config.physics,
            spawn_node,
            body_groups,
            weapon_groups,
            compiled_match.script_for_contestant(id),
            rng,
            rigid_body_set,
            collider_set,
            collider_entities,
            next_tag,
        );
        runners.insert(id.to_owned(), runner);
    }

    Ok(runners)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn spawn_single_contestant(
    id: &str,
    contestant: &crate::schema::ContestantConfig,
    ultimate_enabled: bool,
    ultimate_mode: UltimateMode,
    physics: PhysicsProfile,
    spawn_node: &ResolvedPrefab,
    body_groups: InteractionGroups,
    weapon_groups: InteractionGroups,
    compiled_script: Option<Arc<CompiledWeaponScript>>,
    rng: &mut ChaCha8Rng,
    rigid_body_set: &mut RigidBodySet,
    collider_set: &mut ColliderSet,
    collider_entities: &mut BTreeMap<u128, ColliderEntity>,
    next_tag: &mut u128,
) -> RunnerState {
    let base_launch_speed = match spawn_node.prefab {
        PrefabKind::StoneSpawnPit { launch_speed, .. } => launch_speed,
        _ => 0.0,
    };

    let w = &contestant.weapon;
    let ov: Option<&FighterOverride> = contestant.overrides.as_ref().filter(|o| !o.is_identity());

    // Exact 1v1 fast-path: when `size_scale == 1.0 && role_hp_mult == 1.0` (or `ov.is_none()`),
    // skip all `powf` and float multiplications so Season 1 & 2 hashes stay 100% bit-identical.
    let size_scale = ov.and_then(|o| o.size_scale).map_or(1.0, |s| {
        s.clamp(MIN_FIGHTER_SIZE_SCALE, MAX_FIGHTER_SIZE_SCALE)
    });
    let role_hp_mult = ov.and_then(|o| o.role_hp_mult).unwrap_or(1.0);
    let has_size_scale = !is_exact_one(size_scale);

    let (
        body_radius,
        body_mass,
        weapon_length,
        weapon_mass,
        init_omega,
        launch_speed,
        min_speed,
        max_speed,
    ) = if has_size_scale {
        let weapon_len_mult = size_scale.powf(0.45);
        let spin_mult = size_scale.powf(-0.25);
        let move_speed_mult = size_scale.powf(-0.15);
        (
            w.body_radius * size_scale,
            w.body_mass * size_scale,
            w.weapon_length * weapon_len_mult,
            w.weapon_mass * size_scale,
            w.initial_angular_velocity * spin_mult,
            base_launch_speed * move_speed_mult,
            BOUNCY_MIN_SPEED * move_speed_mult,
            BOUNCY_MAX_SPEED * move_speed_mult,
        )
    } else {
        (
            w.body_radius,
            w.body_mass,
            w.weapon_length,
            w.weapon_mass,
            w.initial_angular_velocity,
            base_launch_speed,
            BOUNCY_MIN_SPEED,
            BOUNCY_MAX_SPEED,
        )
    };

    let max_hp = if !has_size_scale && is_exact_one(role_hp_mult) {
        w.base_hp
    } else if !has_size_scale {
        w.base_hp * role_hp_mult
    } else {
        let alpha = ov
            .and_then(|o| o.hp_size_alpha)
            .unwrap_or(DEFAULT_HP_SIZE_ALPHA);
        let scaled = if is_exact_f32(alpha, 0.0) {
            w.base_hp
        } else {
            w.base_hp * size_scale.powf(alpha)
        };
        if is_exact_one(role_hp_mult) {
            scaled
        } else {
            scaled * role_hp_mult
        }
    };

    let starting_hp = ov
        .and_then(|o| o.initial_hp)
        .map_or(max_hp, |v| v.clamp(1.0, max_hp));

    let jitter_rad: f32 = rng.random_range(-0.35_f32..=0.35_f32);
    let launch_angle = spawn_node.rotation_rad + jitter_rad;
    let (sin_a, cos_a) = launch_angle.sin_cos();
    let init_vel = Vector::new(launch_speed * cos_a, launch_speed * sin_a);

    let linear_damping = match physics {
        PhysicsProfile::Bouncy => BOUNCY_LINEAR_DAMPING,
        PhysicsProfile::Classic => 0.05,
    };
    let rb = RigidBodyBuilder::dynamic()
        .translation(Vector::new(spawn_node.position[0], spawn_node.position[1]))
        .linvel(init_vel)
        .ccd_enabled(true)
        .linear_damping(linear_damping)
        .angular_damping(0.05)
        .build();
    let body_handle = rigid_body_set.insert(rb);

    let body_tag = alloc_tag(next_tag);
    let body_collider = apply_collider_material(
        ColliderBuilder::ball(body_radius)
            .mass(body_mass)
            .collision_groups(body_groups)
            .active_events(ActiveEvents::COLLISION_EVENTS)
            .user_data(body_tag),
        physics,
        w.restitution,
        0.1,
        w.restitution.max(BOUNCY_BODY_RESTITUTION_FLOOR),
        BOUNCY_BODY_FRICTION,
    )
    .build();
    let body_collider_handle =
        collider_set.insert_with_parent(body_collider, body_handle, rigid_body_set);
    collider_entities.insert(
        body_tag,
        ColliderEntity::RunnerBody {
            runner_id: id.to_owned(),
        },
    );

    let initial_weapon_angle: f32 = rng.random_range(0.0_f32..TAU);
    let half_len = (weapon_length * 0.5).max(0.05);
    let half_thick = (w.weapon_thickness * 0.5).max(0.02);
    let offset_r = body_radius + half_len;
    let (sin_w, cos_w) = initial_weapon_angle.sin_cos();

    let weapon_tag = alloc_tag(next_tag);
    let weapon_collider = ColliderBuilder::cuboid(half_len, half_thick)
        .translation(Vector::new(offset_r * cos_w, offset_r * sin_w))
        .rotation(initial_weapon_angle)
        .sensor(true)
        .collision_groups(weapon_groups)
        .active_events(ActiveEvents::COLLISION_EVENTS)
        .user_data(weapon_tag)
        .build();
    let weapon_collider_handle =
        collider_set.insert_with_parent(weapon_collider, body_handle, rigid_body_set);
    collider_entities.insert(
        weapon_tag,
        ColliderEntity::RunnerWeapon {
            runner_id: id.to_owned(),
        },
    );

    let ult_spec = w.ultimate.clone().unwrap_or_default();
    let (ultimate_name, default_ult_duration) = match ultimate_mode {
        UltimateMode::Classic => (ult_spec.name, ult_spec.duration_ticks),
        UltimateMode::Signature => {
            let sig_kind = SignatureKind::from_archetype(w.archetype);
            (
                sig_kind.display_name().to_owned(),
                sig_kind.total_duration_ticks(),
            )
        }
    };
    let ult_duration_ticks = ov
        .and_then(|o| o.ult_duration_ticks)
        .unwrap_or(default_ult_duration);
    let ult_gain_mult = ov.and_then(|o| o.ult_gain_mult).unwrap_or(1.0);
    let (gauge_per_parry, gauge_per_impact, gauge_per_damage_taken) = if is_exact_one(ult_gain_mult)
    {
        (
            ult_spec.gauge_per_parry,
            ult_spec.gauge_per_impact,
            ult_spec.gauge_per_damage_taken,
        )
    } else {
        (
            ult_spec.gauge_per_parry * ult_gain_mult,
            ult_spec.gauge_per_impact * ult_gain_mult,
            ult_spec.gauge_per_damage_taken * ult_gain_mult,
        )
    };
    let starting_ult_gauge = if ultimate_enabled {
        ov.and_then(|o| o.initial_ult_gauge)
            .map_or(0.0, |v| v.clamp(0.0, 100.0))
    } else {
        0.0
    };

    let damage_mult = ov.and_then(|o| o.damage_mult).unwrap_or(1.0);
    let base_damage = if is_exact_one(damage_mult) {
        w.base_damage
    } else {
        (w.base_damage * damage_mult).clamp(MIN_EFFECTIVE_DAMAGE, MAX_EFFECTIVE_DAMAGE)
    };

    let flat_scale = if ov.and_then(|o| o.flat_effect_hp_scale).unwrap_or(false)
        && !is_exact_one(role_hp_mult)
    {
        role_hp_mult
    } else {
        1.0
    };
    let explicit_bonus_mult = ov.and_then(|o| o.bonus_damage_mult).unwrap_or(1.0);
    let bonus_damage_mult = if is_exact_one(flat_scale) {
        explicit_bonus_mult
    } else {
        explicit_bonus_mult * flat_scale
    };
    let explicit_heal_mult = ov.and_then(|o| o.heal_mult).unwrap_or(1.0);
    let heal_mult = if is_exact_one(flat_scale) {
        explicit_heal_mult
    } else {
        explicit_heal_mult * flat_scale
    };
    let self_damage_mult = flat_scale;

    let max_weapon_scale_override = ov.and_then(|o| o.max_weapon_scale);
    let scale_cap = max_weapon_scale_override.unwrap_or(MAX_WEAPON_SCALE);

    let spin_sign = if init_omega < 0.0 { -1.0 } else { 1.0 };
    let init_spin_mag = init_omega.abs().clamp(0.0, MAX_ANGULAR_SPEED);

    RunnerState {
        body_handle,
        body_collider: body_collider_handle,
        weapon_collider: weapon_collider_handle,
        archetype: w.archetype,
        body_radius,
        body_mass,
        base_weapon_length: weapon_length,
        weapon_thickness: w.weapon_thickness,
        weapon_mass,
        base_damage,
        passive_damage_bonus: 0.0,
        ult_damage_bonus: 0.0,
        passive_scale_bonus: 0.0,
        ult_scale_bonus: 0.0,
        passive_scale_cap: scale_cap,
        total_scale_cap: scale_cap,
        weapon_scale: 1.0,
        current_damage: base_damage,
        stacks: 0,
        damage_dealt: 0.0,
        parry_count: 0,
        hp: starting_hp,
        max_hp,
        weapon_angle: initial_weapon_angle,
        spin_sign,
        passive_spin_mag: init_spin_mag,
        ult_spin_bonus: 0.0,
        passive_spin_cap: MAX_ANGULAR_SPEED,
        total_spin_cap: MAX_ANGULAR_SPEED,
        weapon_angular_velocity: spin_sign * init_spin_mag,
        damage_reduction: 0.0,
        body_thorns: 0.0,
        projectile_damage_bonus: 0.0,
        eliminated: false,
        ultimate_enabled,
        ultimate_name,
        ultimate_duration_ticks: ult_duration_ticks,
        gauge_per_parry,
        gauge_per_impact,
        gauge_per_damage_taken,
        ultimate_gauge: starting_ult_gauge,
        ultimate_active_ticks: 0,
        ultimate_activations: 0,
        team_id: contestant.team_id,
        role: contestant.role,
        min_speed,
        max_speed,
        ov: RunnerOverrideState {
            passive_enabled: ov.and_then(|o| o.passive_enabled).unwrap_or(true),
            passive_scaling_mult: ov.and_then(|o| o.passive_scaling_mult).unwrap_or(1.0),
            damage_mult,
            bonus_damage_mult,
            heal_mult,
            self_damage_mult,
            wall_slam_damage_mult: ov.and_then(|o| o.wall_slam_damage_mult).unwrap_or(1.0),
            thorns_mult: ov.and_then(|o| o.thorns_mult).unwrap_or(1.0),
            max_weapon_scale_override,
            projectile_cap_override: ov.and_then(|o| o.projectile_cap),
            enrage_hp_threshold: ov.and_then(|o| o.enrage_hp_threshold),
            enrage_spin_mult: ov.and_then(|o| o.enrage_spin_mult).unwrap_or(1.0),
            enrage_ult_gain_mult: ov.and_then(|o| o.enrage_ult_gain_mult).unwrap_or(1.0),
            enraged: false,
        },
        signature: None,
        script: compiled_script,
        script_disabled: false,
    }
}

fn escalate_arcane_orb(proj: &mut ProjectileState) {
    if proj.kind != ProjectileKind::ArcaneOrb || proj.bounce_count >= MAX_ARCANE_ESCALATION_BOUNCES
    {
        return;
    }
    let prev_mult = 1.0 + ARCANE_ESCALATION_RADIUS_STEP * f32::from(proj.bounce_count);
    let base_radius = proj.radius / prev_mult;
    proj.bounce_count = proj.bounce_count.saturating_add(1);
    let next_mult = 1.0 + ARCANE_ESCALATION_RADIUS_STEP * f32::from(proj.bounce_count);
    proj.damage = (proj.damage + ARCANE_ESCALATION_DAMAGE_STEP).min(MAX_PROJECTILE_DAMAGE);
    proj.radius = (base_radius * next_mult).min(MAX_PROJECTILE_RADIUS);
}
