//! Sandboxed Rhai scripting engine for deterministic custom weapon behavior.
//!
//! Security & determinism guarantees:
//! - Built with `Engine::new_raw()` + `CorePackage` only (no filesystem, network, env, I/O, or wall-clock `timestamp()`).
//! - `eval` is disabled and `DummyModuleResolver` blocks all module imports.
//! - Hard limits: `5_000` operations, `8` call levels, `(16, 8)` expression depths, `256`-byte strings, `64`-element arrays, `32`-entry maps.
//! - Scripts are compiled once to `AST` during validation/initialization and never re-parsed per tick.
//! - All script-produced numeric values are validated via `sanitize_finite` and clamped before mutating physics state.

use std::sync::{Arc, Mutex};

use rhai::module_resolvers::DummyModuleResolver;
use rhai::packages::{CorePackage, Package};
use rhai::{AST, Dynamic, Engine, Scope};

use crate::error::SimError;
use crate::projectile::{
    MAX_PROJECTILE_BOUNCES, MAX_PROJECTILE_DAMAGE, MAX_PROJECTILE_RADIUS, MAX_PROJECTILE_SPEED,
    MAX_PROJECTILE_TTL_TICKS, MAX_PROJECTILES_PER_RUNNER_PER_TICK, MIN_PROJECTILE_DAMAGE,
    MIN_PROJECTILE_RADIUS, MIN_PROJECTILE_SPEED, MIN_PROJECTILE_TTL_TICKS, ProjectileKind,
    ProjectileSpawnRequest,
};
use crate::units::{MAX_ANGULAR_SPEED, sanitize_finite};

/// Hard operation limit per hook invocation to prevent infinite loops (`loop {}`).
pub const SCRIPT_MAX_OPERATIONS: u64 = 5_000;

/// Maximum call stack depth allowed in weapon scripts.
pub const SCRIPT_MAX_CALL_LEVELS: usize = 8;

/// Maximum global expression nesting depth.
pub const SCRIPT_MAX_EXPR_DEPTH: usize = 16;

/// Maximum function body expression nesting depth.
pub const SCRIPT_MAX_FN_EXPR_DEPTH: usize = 8;

/// Maximum string byte length allowed inside scripts.
pub const SCRIPT_MAX_STRING_SIZE: usize = 256;

/// Maximum array length allowed inside scripts.
pub const SCRIPT_MAX_ARRAY_SIZE: usize = 64;

/// Maximum object map entry count allowed inside scripts.
pub const SCRIPT_MAX_MAP_SIZE: usize = 32;

/// Minimum allowed effective weapon damage after script scaling.
pub const MIN_EFFECTIVE_DAMAGE: f32 = 1.0;

/// Maximum allowed effective weapon damage after script scaling.
pub const MAX_EFFECTIVE_DAMAGE: f32 = 250.0;

/// Minimum allowed dynamic weapon length scale factor.
pub const MIN_WEAPON_SCALE: f32 = 0.5;

/// Maximum allowed dynamic weapon length scale factor.
pub const MAX_WEAPON_SCALE: f32 = 2.5;

/// Maximum bonus knockback impulse a script may request per hook.
pub const MAX_SCRIPT_KNOCKBACK: f32 = 40.0;

/// Maximum self-movement dash impulse a script may request per hook.
pub const MAX_SCRIPT_SELF_IMPULSE: f32 = 35.0;

/// Maximum self-damage a script may inflict per hook.
pub const MAX_SCRIPT_SELF_DAMAGE: f32 = 50.0;

/// Maximum bonus target damage (e.g. Execute / Thorns) a script may inflict per hook.
pub const MAX_SCRIPT_BONUS_DAMAGE: f32 = 25.0;

/// Maximum hit-stop ticks a script may request per hook.
pub const MAX_SCRIPT_HITSTOP_TICKS: u32 = 10;

/// Maximum self-heal HP a script may request per hook.
pub const MAX_SCRIPT_HEAL: f32 = 50.0;

/// Maximum fractional incoming damage reduction (`0.75` = 75% max DR) a script may set.
pub const MAX_SCRIPT_DAMAGE_REDUCTION: f32 = 0.75;

/// Maximum wall-slam priming window in fixed 60 Hz ticks (`2.0 s`).
pub const MAX_WALL_SLAM_PRIME_TICKS: u32 = 120;

/// Maximum body-thorns reflection damage a script may set.
pub const MAX_SCRIPT_BODY_THORNS: f32 = 20.0;

/// Maximum permanent projectile damage scaling bonus a script may accumulate.
pub const MAX_SCRIPT_PROJECTILE_DAMAGE_BONUS: f32 = 20.0;

/// Maximum number of buffered mutations accepted from a single hook invocation.
const MAX_BUFFERED_ACTIONS: usize = 64;

/// Supported optional lifecycle hooks in a weapon Rhai script.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScriptHook {
    /// Called when this runner's weapon strikes an opponent's body.
    OnWeaponImpact,
    /// Called when this runner's weapon clashes with an opponent's weapon.
    OnParry,
    /// Called when this runner's body bounces off an arena wall.
    OnWallBounce,
    /// Called once per simulation tick for active runners.
    OnTick,
    /// Called once when this runner's Ultimate Skill activates at `100.0` gauge.
    OnUltimate,
    /// Called once when this runner's Ultimate Skill expires (or on elimination while active).
    OnUltimateEnd,
    /// Called when a projectile owned by this runner strikes an opponent's body.
    OnProjectileHit,
}

impl ScriptHook {
    /// Returns the Rhai function name for this hook.
    #[must_use]
    pub const fn fn_name(self) -> &'static str {
        match self {
            Self::OnWeaponImpact => "on_weapon_impact",
            Self::OnParry => "on_parry",
            Self::OnWallBounce => "on_wall_bounce",
            Self::OnTick => "on_tick",
            Self::OnUltimate => "on_ultimate",
            Self::OnUltimateEnd => "on_ultimate_end",
            Self::OnProjectileHit => "on_projectile_hit",
        }
    }
}

/// Read-only runner and contact state exposed to a Rhai hook invocation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScriptStateSnapshot {
    /// Runner current HP.
    pub hp: f32,
    /// Runner maximum HP.
    pub max_hp: f32,
    /// Runner current effective weapon damage.
    pub damage: f32,
    /// Runner current dynamic weapon length scale.
    pub weapon_scale: f32,
    /// Runner current effective weapon length in meters (`base_length * weapon_scale`).
    pub weapon_length: f32,
    /// Runner current weapon angular velocity in radians/second.
    pub spin_speed: f32,
    /// Runner current stack counter.
    pub stacks: u32,
    /// Runner current Ultimate Gauge in `0.0..=100.0`.
    pub ultimate_gauge: f32,
    /// Runner remaining active Ultimate Skill ticks (`0` when inactive).
    pub ultimate_active_ticks: u32,
    /// Target (or nearest living opponent) HP ratio in `0.0..=1.0` (`1.0` if none).
    pub target_hp_ratio: f32,
    /// World X coordinate of the triggering contact (or runner position for `on_tick`).
    pub hit_x: f32,
    /// World Y coordinate of the triggering contact (or runner position for `on_tick`).
    pub hit_y: f32,
    /// Normalized contact position along the effective weapon blade (`0.0` = base, `1.0` = tip).
    pub hit_blade_fraction: f32,
    /// Fixed timestep duration in seconds (`FIXED_DT`).
    pub dt: f32,
    /// Current simulation tick index.
    pub tick: u64,
}

#[derive(Debug, Clone)]
enum BufferedAction {
    AddDamage(f64),
    AddSpinSpeed {
        delta: f64,
        cap: Option<f64>,
    },
    AddWeaponScale {
        delta: f64,
        cap: Option<f64>,
    },
    SetWeaponScale(f64),
    AddStacks(i64),
    SelfDamage(f64),
    Heal(f64),
    SetDamageReduction(f64),
    PrimeWallSlam(i64),
    SetBodyThorns(f64),
    AddProjectileDamage {
        delta: f64,
        cap: Option<f64>,
    },
    DealBonusDamage(f64),
    ApplyKnockback(f64),
    AddMoveImpulse(f64),
    AddHitstop(i64),
    SpawnProjectile {
        kind: String,
        speed: Option<f64>,
        damage: Option<f64>,
        radius: Option<f64>,
        ttl_ticks: Option<i64>,
        max_bounces: Option<i64>,
    },
}

#[derive(Debug, Default)]
struct ActionBuffer {
    actions: Vec<BufferedAction>,
    overflowed: bool,
}

impl ActionBuffer {
    fn push(&mut self, action: BufferedAction) {
        if self.actions.len() < MAX_BUFFERED_ACTIONS {
            self.actions.push(action);
        } else {
            self.overflowed = true;
        }
    }
}

/// Sanitized, finite, clamped mutations produced by a single Rhai hook invocation.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SanitizedScriptActions {
    /// Additive change to effective weapon damage.
    pub damage_delta: f32,
    /// Additive change to weapon spin speed (preserving sign direction if non-zero).
    pub spin_speed_delta: f32,
    /// Optional upper cap on spin speed magnitude (`passive_spin_cap` or `total_spin_cap`).
    pub spin_speed_cap: Option<f32>,
    /// Additive change to dynamic weapon scale.
    pub weapon_scale_delta: f32,
    /// Optional upper cap on dynamic weapon scale (`passive_scale_cap` or `total_scale_cap`).
    pub weapon_scale_cap: Option<f32>,
    /// Explicit override for dynamic weapon scale (if set).
    pub weapon_scale_override: Option<f32>,
    /// Additive change to stack counter.
    pub stacks_delta: i32,
    /// Non-negative self-damage to apply to the script owner (clamped to leave `>= 1.0` HP).
    pub self_damage: f32,
    /// Non-negative self-heal HP to apply to the script owner (clamped to `<= max_hp`).
    pub heal_amount: f32,
    /// Optional incoming damage reduction fraction (`0.0..=MAX_SCRIPT_DAMAGE_REDUCTION`).
    pub damage_reduction_override: Option<f32>,
    /// Optional Wall-Slam priming duration in 60 Hz ticks to apply to the struck defender.
    pub wall_slam_prime_ticks: Option<u32>,
    /// Optional Body Thorns reflection damage override (`0.0..=MAX_SCRIPT_BODY_THORNS`).
    pub body_thorns_override: Option<f32>,
    /// Additive permanent bonus damage for spawned projectiles.
    pub projectile_damage_delta: f32,
    /// Optional upper cap on permanent projectile damage bonus.
    pub projectile_damage_cap: Option<f32>,
    /// Non-negative bonus target damage (Execute / Thorns / Riposte / Tipper / Bloodlust).
    pub bonus_target_damage: f32,
    /// Non-negative bonus knockback impulse magnitude.
    pub bonus_knockback: f32,
    /// Signed self-movement impulse magnitude (`+` toward nearest opponent, `-` away / backstep).
    pub self_impulse: f32,
    /// Additional hit-stop ticks requested.
    pub hitstop_ticks: u32,
    /// Sanitized projectile spawn requests capped to `MAX_PROJECTILES_PER_RUNNER_PER_TICK`.
    pub projectile_spawns: Vec<ProjectileSpawnRequest>,
    /// Non-fatal sanitization warnings (e.g., rejected `NaN` or `Inf` values).
    pub warnings: Vec<String>,
}

/// Result of executing a single Rhai hook on a compiled weapon script.
#[derive(Debug, Clone, PartialEq)]
pub enum ScriptRunOutcome {
    /// The script does not define this optional hook; nothing was executed.
    Skipped,
    /// The hook executed cleanly and produced sanitized actions.
    Applied(SanitizedScriptActions),
    /// The hook failed at runtime (e.g., exceeded `SCRIPT_MAX_OPERATIONS`); caller should disable script.
    Faulted {
        /// Structured runtime error description.
        message: String,
    },
}

/// Safe handle passed into Rhai weapon hooks (`fn on_weapon_impact(ctx) { ... }`).
#[derive(Clone)]
struct ScriptContext {
    state: ScriptStateSnapshot,
    buffer: Arc<Mutex<ActionBuffer>>,
}

impl ScriptContext {
    fn new(state: ScriptStateSnapshot) -> Self {
        Self {
            state,
            buffer: Arc::new(Mutex::new(ActionBuffer::default())),
        }
    }

    fn record(&self, action: BufferedAction) {
        if let Ok(mut buf) = self.buffer.lock() {
            buf.push(action);
        }
    }

    fn drain_sanitized(&self) -> SanitizedScriptActions {
        let mut out = SanitizedScriptActions::default();
        let Ok(mut buf) = self.buffer.lock() else {
            out.warnings
                .push("script action buffer lock poisoned".to_owned());
            return out;
        };

        if buf.overflowed {
            out.warnings.push(format!(
                "script exceeded maximum buffered actions ({MAX_BUFFERED_ACTIONS}); excess actions dropped"
            ));
        }

        for action in buf.actions.drain(..) {
            apply_buffered_action(&mut out, action);
        }

        out
    }
}

#[allow(clippy::too_many_lines)]
fn apply_buffered_action(out: &mut SanitizedScriptActions, action: BufferedAction) {
    match action {
        BufferedAction::AddDamage(val) => {
            if let Some(clean) =
                sanitize_f64_to_f32(val, -MAX_EFFECTIVE_DAMAGE, MAX_EFFECTIVE_DAMAGE)
            {
                out.damage_delta =
                    (out.damage_delta + clean).clamp(-MAX_EFFECTIVE_DAMAGE, MAX_EFFECTIVE_DAMAGE);
            } else {
                out.warnings
                    .push(format!("rejected non-finite add_damage({val})"));
            }
        }
        BufferedAction::AddSpinSpeed { delta, cap } => {
            if let Some(clean) = sanitize_f64_to_f32(delta, -MAX_ANGULAR_SPEED, MAX_ANGULAR_SPEED) {
                out.spin_speed_delta =
                    (out.spin_speed_delta + clean).clamp(-MAX_ANGULAR_SPEED, MAX_ANGULAR_SPEED);
            } else {
                out.warnings
                    .push(format!("rejected non-finite add_spin_speed({delta})"));
            }
            if let Some(raw_cap) = cap {
                if let Some(clean_cap) = sanitize_f64_to_f32(raw_cap, 1.0, MAX_ANGULAR_SPEED) {
                    out.spin_speed_cap = Some(clean_cap);
                } else {
                    out.warnings
                        .push(format!("rejected non-finite add_spin_speed cap({raw_cap})"));
                }
            }
        }
        BufferedAction::AddWeaponScale { delta, cap } => {
            if let Some(clean) = sanitize_f64_to_f32(delta, -MAX_WEAPON_SCALE, MAX_WEAPON_SCALE) {
                out.weapon_scale_delta =
                    (out.weapon_scale_delta + clean).clamp(-MAX_WEAPON_SCALE, MAX_WEAPON_SCALE);
            } else {
                out.warnings
                    .push(format!("rejected non-finite add_weapon_scale({delta})"));
            }
            if let Some(raw_cap) = cap {
                if let Some(clean_cap) =
                    sanitize_f64_to_f32(raw_cap, MIN_WEAPON_SCALE, MAX_WEAPON_SCALE)
                {
                    out.weapon_scale_cap = Some(clean_cap);
                } else {
                    out.warnings.push(format!(
                        "rejected non-finite add_weapon_scale cap({raw_cap})"
                    ));
                }
            }
        }
        BufferedAction::SetWeaponScale(val) => {
            if let Some(clean) = sanitize_f64_to_f32(val, MIN_WEAPON_SCALE, MAX_WEAPON_SCALE) {
                out.weapon_scale_override = Some(clean);
            } else {
                out.warnings
                    .push(format!("rejected non-finite set_weapon_scale({val})"));
            }
        }
        BufferedAction::AddStacks(delta) => {
            let clamped = i32::try_from(delta.clamp(-100, 100)).unwrap_or(0);
            out.stacks_delta = out.stacks_delta.saturating_add(clamped).clamp(-100, 100);
        }
        BufferedAction::SelfDamage(val) => {
            if let Some(clean) = sanitize_f64_to_f32(val, 0.0, MAX_SCRIPT_SELF_DAMAGE) {
                out.self_damage = (out.self_damage + clean).clamp(0.0, MAX_SCRIPT_SELF_DAMAGE);
            } else {
                out.warnings
                    .push(format!("rejected non-finite self_damage({val})"));
            }
        }
        BufferedAction::Heal(val) => {
            if let Some(clean) = sanitize_f64_to_f32(val, 0.0, MAX_SCRIPT_HEAL) {
                out.heal_amount = (out.heal_amount + clean).clamp(0.0, MAX_SCRIPT_HEAL);
            } else {
                out.warnings
                    .push(format!("rejected non-finite heal({val})"));
            }
        }
        BufferedAction::SetDamageReduction(val) => {
            if let Some(clean) = sanitize_f64_to_f32(val, 0.0, MAX_SCRIPT_DAMAGE_REDUCTION) {
                out.damage_reduction_override = Some(clean);
            } else {
                out.warnings
                    .push(format!("rejected non-finite set_damage_reduction({val})"));
            }
        }
        BufferedAction::PrimeWallSlam(ticks) => {
            let clamped =
                u32::try_from(ticks.clamp(1, i64::from(MAX_WALL_SLAM_PRIME_TICKS))).unwrap_or(1);
            out.wall_slam_prime_ticks = Some(
                out.wall_slam_prime_ticks
                    .map_or(clamped, |prev| prev.max(clamped)),
            );
        }
        BufferedAction::SetBodyThorns(val) => {
            if let Some(clean) = sanitize_f64_to_f32(val, 0.0, MAX_SCRIPT_BODY_THORNS) {
                out.body_thorns_override = Some(clean);
            } else {
                out.warnings
                    .push(format!("rejected non-finite set_body_thorns({val})"));
            }
        }
        BufferedAction::AddProjectileDamage { delta, cap } => {
            if let Some(clean) = sanitize_f64_to_f32(
                delta,
                -MAX_SCRIPT_PROJECTILE_DAMAGE_BONUS,
                MAX_SCRIPT_PROJECTILE_DAMAGE_BONUS,
            ) {
                out.projectile_damage_delta = (out.projectile_damage_delta + clean).clamp(
                    -MAX_SCRIPT_PROJECTILE_DAMAGE_BONUS,
                    MAX_SCRIPT_PROJECTILE_DAMAGE_BONUS,
                );
            } else {
                out.warnings.push(format!(
                    "rejected non-finite add_projectile_damage({delta})"
                ));
            }
            if let Some(raw_cap) = cap {
                if let Some(clean_cap) =
                    sanitize_f64_to_f32(raw_cap, 0.0, MAX_SCRIPT_PROJECTILE_DAMAGE_BONUS)
                {
                    out.projectile_damage_cap = Some(clean_cap);
                } else {
                    out.warnings.push(format!(
                        "rejected non-finite add_projectile_damage cap({raw_cap})"
                    ));
                }
            }
        }
        BufferedAction::DealBonusDamage(val) => {
            if !val.is_finite() || val <= 0.0 {
                out.warnings
                    .push(format!("rejected invalid deal_bonus_damage({val})"));
            } else if let Some(clean) = sanitize_f64_to_f32(val, 0.0, MAX_SCRIPT_BONUS_DAMAGE) {
                out.bonus_target_damage =
                    (out.bonus_target_damage + clean).clamp(0.0, MAX_SCRIPT_BONUS_DAMAGE);
            } else {
                out.warnings
                    .push(format!("rejected non-finite deal_bonus_damage({val})"));
            }
        }
        BufferedAction::ApplyKnockback(val) => {
            if let Some(clean) = sanitize_f64_to_f32(val, 0.0, MAX_SCRIPT_KNOCKBACK) {
                out.bonus_knockback =
                    (out.bonus_knockback + clean).clamp(0.0, MAX_SCRIPT_KNOCKBACK);
            } else {
                out.warnings
                    .push(format!("rejected non-finite apply_knockback({val})"));
            }
        }
        BufferedAction::AddMoveImpulse(val) => {
            if let Some(clean) =
                sanitize_f64_to_f32(val, -MAX_SCRIPT_SELF_IMPULSE, MAX_SCRIPT_SELF_IMPULSE)
            {
                out.self_impulse = (out.self_impulse + clean)
                    .clamp(-MAX_SCRIPT_SELF_IMPULSE, MAX_SCRIPT_SELF_IMPULSE);
            } else {
                out.warnings
                    .push(format!("rejected non-finite add_move_impulse({val})"));
            }
        }
        BufferedAction::AddHitstop(ticks) => {
            let clamped =
                u32::try_from(ticks.clamp(0, i64::from(MAX_SCRIPT_HITSTOP_TICKS))).unwrap_or(0);
            out.hitstop_ticks = out
                .hitstop_ticks
                .saturating_add(clamped)
                .min(MAX_SCRIPT_HITSTOP_TICKS);
        }
        BufferedAction::SpawnProjectile {
            kind,
            speed,
            damage,
            radius,
            ttl_ticks,
            max_bounces,
        } => sanitize_spawn_projectile(out, &kind, speed, damage, radius, ttl_ticks, max_bounces),
    }
}

fn sanitize_spawn_projectile(
    out: &mut SanitizedScriptActions,
    kind: &str,
    speed: Option<f64>,
    damage: Option<f64>,
    radius: Option<f64>,
    ttl_ticks: Option<i64>,
    max_bounces: Option<i64>,
) {
    let Some(parsed_kind) = ProjectileKind::parse_str(kind) else {
        out.warnings
            .push(format!("rejected unknown projectile kind `{kind}`"));
        return;
    };
    let Some(clean_speed) =
        speed.and_then(|v| sanitize_f64_to_f32(v, MIN_PROJECTILE_SPEED, MAX_PROJECTILE_SPEED))
    else {
        out.warnings.push(format!(
            "rejected non-finite spawn_projectile speed ({speed:?})"
        ));
        return;
    };
    let Some(clean_damage) =
        damage.and_then(|v| sanitize_f64_to_f32(v, MIN_PROJECTILE_DAMAGE, MAX_PROJECTILE_DAMAGE))
    else {
        out.warnings.push(format!(
            "rejected non-finite spawn_projectile damage ({damage:?})"
        ));
        return;
    };
    let Some(clean_radius) =
        radius.and_then(|v| sanitize_f64_to_f32(v, MIN_PROJECTILE_RADIUS, MAX_PROJECTILE_RADIUS))
    else {
        out.warnings.push(format!(
            "rejected non-finite spawn_projectile radius ({radius:?})"
        ));
        return;
    };
    let Some(raw_ttl) = ttl_ticks else {
        out.warnings
            .push("rejected invalid spawn_projectile ttl_ticks".to_owned());
        return;
    };
    let Some(raw_bounces) = max_bounces else {
        out.warnings
            .push("rejected invalid spawn_projectile max_bounces".to_owned());
        return;
    };
    let clean_ttl = u32::try_from(raw_ttl.clamp(
        i64::from(MIN_PROJECTILE_TTL_TICKS),
        i64::from(MAX_PROJECTILE_TTL_TICKS),
    ))
    .unwrap_or(MIN_PROJECTILE_TTL_TICKS);
    let clean_bounces =
        u8::try_from(raw_bounces.clamp(0, i64::from(MAX_PROJECTILE_BOUNCES))).unwrap_or(0);

    let max_per_hook = usize::try_from(MAX_PROJECTILES_PER_RUNNER_PER_TICK).unwrap_or(5);
    if out.projectile_spawns.len() < max_per_hook {
        out.projectile_spawns.push(ProjectileSpawnRequest {
            kind: parsed_kind,
            speed: clean_speed,
            damage: clean_damage,
            radius: clean_radius,
            ttl_ticks: clean_ttl,
            max_bounces: clean_bounces,
        });
    }
}

#[allow(clippy::cast_possible_truncation)]
fn sanitize_f64_to_f32(val: f64, min: f32, max: f32) -> Option<f32> {
    if !val.is_finite() {
        return None;
    }
    // Clamp in f64 before casting to f32 so extreme finite f64 values (e.g. 1e300)
    // clamp cleanly to [min, max] instead of overflowing to f32::INFINITY.
    let clamped_f64 = val.clamp(f64::from(min), f64::from(max));
    sanitize_finite(clamped_f64 as f32, min, max)
}

const HOOK_BIT_IMPACT: u8 = 0b0000_0001;
const HOOK_BIT_PARRY: u8 = 0b0000_0010;
const HOOK_BIT_WALL: u8 = 0b0000_0100;
const HOOK_BIT_TICK: u8 = 0b0000_1000;
const HOOK_BIT_ULTIMATE: u8 = 0b0001_0000;
const HOOK_BIT_ULTIMATE_END: u8 = 0b0010_0000;
const HOOK_BIT_PROJECTILE_HIT: u8 = 0b0100_0000;

/// Precompiled Rhai weapon script `AST` with fast hook presence flags.
#[derive(Debug, Clone)]
pub struct CompiledWeaponScript {
    ast: AST,
    hook_mask: u8,
}

impl CompiledWeaponScript {
    /// Returns `true` if this compiled script defines the requested optional hook.
    #[must_use]
    pub const fn has_hook(&self, hook: ScriptHook) -> bool {
        let bit = match hook {
            ScriptHook::OnWeaponImpact => HOOK_BIT_IMPACT,
            ScriptHook::OnParry => HOOK_BIT_PARRY,
            ScriptHook::OnWallBounce => HOOK_BIT_WALL,
            ScriptHook::OnTick => HOOK_BIT_TICK,
            ScriptHook::OnUltimate => HOOK_BIT_ULTIMATE,
            ScriptHook::OnUltimateEnd => HOOK_BIT_ULTIMATE_END,
            ScriptHook::OnProjectileHit => HOOK_BIT_PROJECTILE_HIT,
        };
        (self.hook_mask & bit) != 0
    }
}

/// Isolated, deterministic, `Send + Sync` Rhai scripting engine for weapon hooks.
pub struct WeaponScriptEngine {
    engine: Engine,
}

impl Default for WeaponScriptEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl WeaponScriptEngine {
    /// Constructs a new sandboxed Rhai engine with strict resource limits and zero I/O access.
    #[must_use]
    pub fn new() -> Self {
        let mut engine = Engine::new_raw();

        // Register only pure core math/logic/collection primitives (no I/O, FS, network, or wall clock).
        let core_pkg = CorePackage::new();
        core_pkg.register_into_engine(&mut engine);

        // Defense-in-depth: block module imports, eval, and console output.
        engine.set_module_resolver(DummyModuleResolver::new());
        engine.disable_symbol("eval");
        engine.on_print(|_| {});
        engine.on_debug(|_, _, _| {});

        // Enforce strict sandbox limits.
        engine.set_max_operations(SCRIPT_MAX_OPERATIONS);
        engine.set_max_call_levels(SCRIPT_MAX_CALL_LEVELS);
        engine.set_max_expr_depths(SCRIPT_MAX_EXPR_DEPTH, SCRIPT_MAX_FN_EXPR_DEPTH);
        engine.set_max_string_size(SCRIPT_MAX_STRING_SIZE);
        engine.set_max_array_size(SCRIPT_MAX_ARRAY_SIZE);
        engine.set_max_map_size(SCRIPT_MAX_MAP_SIZE);

        register_script_context(&mut engine);

        Self { engine }
    }

    /// Compiles a weapon's Rhai script once into a reusable [`CompiledWeaponScript`].
    ///
    /// # Errors
    /// Returns [`SimError::ScriptCompileError`] if the script has syntax errors or violates
    /// compile-time expression-depth limits.
    pub fn compile(&self, weapon_id: &str, source: &str) -> Result<CompiledWeaponScript, SimError> {
        let ast = self
            .engine
            .compile(source)
            .map_err(|err| SimError::ScriptCompileError {
                weapon_id: weapon_id.to_owned(),
                message: err.to_string(),
            })?;

        let mut hook_mask = 0_u8;
        for func in ast.iter_functions() {
            match (func.name, func.params.len()) {
                ("on_weapon_impact", 1) => hook_mask |= HOOK_BIT_IMPACT,
                ("on_parry", 1) => hook_mask |= HOOK_BIT_PARRY,
                ("on_wall_bounce", 1) => hook_mask |= HOOK_BIT_WALL,
                ("on_tick", 1) => hook_mask |= HOOK_BIT_TICK,
                ("on_ultimate", 1) => hook_mask |= HOOK_BIT_ULTIMATE,
                ("on_ultimate_end", 1) => hook_mask |= HOOK_BIT_ULTIMATE_END,
                ("on_projectile_hit", 1) => hook_mask |= HOOK_BIT_PROJECTILE_HIT,
                _ => {}
            }
        }

        Ok(CompiledWeaponScript { ast, hook_mask })
    }

    /// Executes an optional hook on a precompiled script and returns sanitized mutations or a fault.
    #[must_use]
    pub fn run_hook(
        &self,
        script: &CompiledWeaponScript,
        hook: ScriptHook,
        state: ScriptStateSnapshot,
    ) -> ScriptRunOutcome {
        if !script.has_hook(hook) {
            return ScriptRunOutcome::Skipped;
        }

        let ctx = ScriptContext::new(state);
        let ctx_handle = ctx.clone();
        let mut scope = Scope::new();

        match self
            .engine
            .call_fn::<Dynamic>(&mut scope, &script.ast, hook.fn_name(), (ctx,))
        {
            Ok(_) => ScriptRunOutcome::Applied(ctx_handle.drain_sanitized()),
            Err(err) => ScriptRunOutcome::Faulted {
                message: err.to_string(),
            },
        }
    }
}

fn register_script_context(engine: &mut Engine) {
    engine.register_type_with_name::<ScriptContext>("WeaponContext");

    // Read-only state accessors.
    engine.register_fn("hp", |ctx: &mut ScriptContext| f64::from(ctx.state.hp));
    engine.register_fn("max_hp", |ctx: &mut ScriptContext| {
        f64::from(ctx.state.max_hp)
    });
    engine.register_fn("damage", |ctx: &mut ScriptContext| {
        f64::from(ctx.state.damage)
    });
    engine.register_fn("weapon_scale", |ctx: &mut ScriptContext| {
        f64::from(ctx.state.weapon_scale)
    });
    engine.register_fn("weapon_length", |ctx: &mut ScriptContext| {
        f64::from(ctx.state.weapon_length)
    });
    engine.register_fn("spin_speed", |ctx: &mut ScriptContext| {
        f64::from(ctx.state.spin_speed)
    });
    engine.register_fn("stacks", |ctx: &mut ScriptContext| {
        i64::from(ctx.state.stacks)
    });
    engine.register_fn("stacks_f", |ctx: &mut ScriptContext| {
        f64::from(ctx.state.stacks)
    });
    engine.register_fn("hit_blade_fraction", |ctx: &mut ScriptContext| {
        f64::from(ctx.state.hit_blade_fraction)
    });
    engine.register_fn("ultimate_gauge", |ctx: &mut ScriptContext| {
        f64::from(ctx.state.ultimate_gauge)
    });
    engine.register_fn("ultimate_active_ticks", |ctx: &mut ScriptContext| {
        i64::from(ctx.state.ultimate_active_ticks)
    });
    engine.register_fn("is_ultimate_active", |ctx: &mut ScriptContext| {
        ctx.state.ultimate_active_ticks > 0
    });
    engine.register_fn("target_hp_ratio", |ctx: &mut ScriptContext| {
        f64::from(ctx.state.target_hp_ratio)
    });
    engine.register_fn("hit_x", |ctx: &mut ScriptContext| {
        f64::from(ctx.state.hit_x)
    });
    engine.register_fn("hit_y", |ctx: &mut ScriptContext| {
        f64::from(ctx.state.hit_y)
    });
    engine.register_fn("dt", |ctx: &mut ScriptContext| f64::from(ctx.state.dt));
    engine.register_fn("tick", |ctx: &mut ScriptContext| {
        i64::try_from(ctx.state.tick).unwrap_or(i64::MAX)
    });

    register_script_mutators(engine);
}

#[allow(clippy::too_many_lines)]
fn register_script_mutators(engine: &mut Engine) {
    // Bounded mutation recorders (float + integer overloads for ergonomic scripting).
    engine.register_fn("add_damage", |ctx: &mut ScriptContext, delta: f64| {
        ctx.record(BufferedAction::AddDamage(delta));
    });
    engine.register_fn("add_damage", |ctx: &mut ScriptContext, delta: i64| {
        #[allow(clippy::cast_precision_loss)]
        ctx.record(BufferedAction::AddDamage(delta as f64));
    });

    engine.register_fn("add_spin_speed", |ctx: &mut ScriptContext, delta: f64| {
        ctx.record(BufferedAction::AddSpinSpeed { delta, cap: None });
    });
    engine.register_fn("add_spin_speed", |ctx: &mut ScriptContext, delta: i64| {
        #[allow(clippy::cast_precision_loss)]
        ctx.record(BufferedAction::AddSpinSpeed {
            delta: delta as f64,
            cap: None,
        });
    });
    engine.register_fn(
        "add_spin_speed",
        |ctx: &mut ScriptContext, delta: f64, cap: f64| {
            ctx.record(BufferedAction::AddSpinSpeed {
                delta,
                cap: Some(cap),
            });
        },
    );

    engine.register_fn("add_weapon_scale", |ctx: &mut ScriptContext, delta: f64| {
        ctx.record(BufferedAction::AddWeaponScale { delta, cap: None });
    });
    engine.register_fn(
        "add_weapon_scale",
        |ctx: &mut ScriptContext, delta: f64, cap: f64| {
            ctx.record(BufferedAction::AddWeaponScale {
                delta,
                cap: Some(cap),
            });
        },
    );
    engine.register_fn("set_weapon_scale", |ctx: &mut ScriptContext, scale: f64| {
        ctx.record(BufferedAction::SetWeaponScale(scale));
    });

    engine.register_fn("add_stacks", |ctx: &mut ScriptContext, delta: i64| {
        ctx.record(BufferedAction::AddStacks(delta));
    });

    engine.register_fn("self_damage", |ctx: &mut ScriptContext, amount: f64| {
        ctx.record(BufferedAction::SelfDamage(amount));
    });
    engine.register_fn("self_damage", |ctx: &mut ScriptContext, amount: i64| {
        #[allow(clippy::cast_precision_loss)]
        ctx.record(BufferedAction::SelfDamage(amount as f64));
    });

    engine.register_fn("heal", |ctx: &mut ScriptContext, amount: f64| {
        ctx.record(BufferedAction::Heal(amount));
    });
    engine.register_fn("heal", |ctx: &mut ScriptContext, amount: i64| {
        #[allow(clippy::cast_precision_loss)]
        ctx.record(BufferedAction::Heal(amount as f64));
    });

    engine.register_fn(
        "set_damage_reduction",
        |ctx: &mut ScriptContext, frac: f64| {
            ctx.record(BufferedAction::SetDamageReduction(frac));
        },
    );

    engine.register_fn("prime_wall_slam", |ctx: &mut ScriptContext, ticks: i64| {
        ctx.record(BufferedAction::PrimeWallSlam(ticks));
    });

    engine.register_fn("set_body_thorns", |ctx: &mut ScriptContext, amount: f64| {
        ctx.record(BufferedAction::SetBodyThorns(amount));
    });

    engine.register_fn(
        "add_projectile_damage",
        |ctx: &mut ScriptContext, delta: f64, cap: f64| {
            ctx.record(BufferedAction::AddProjectileDamage {
                delta,
                cap: Some(cap),
            });
        },
    );

    engine.register_fn("apply_knockback", |ctx: &mut ScriptContext, force: f64| {
        ctx.record(BufferedAction::ApplyKnockback(force));
    });
    engine.register_fn("apply_knockback", |ctx: &mut ScriptContext, force: i64| {
        #[allow(clippy::cast_precision_loss)]
        ctx.record(BufferedAction::ApplyKnockback(force as f64));
    });

    engine.register_fn("add_move_impulse", |ctx: &mut ScriptContext, force: f64| {
        ctx.record(BufferedAction::AddMoveImpulse(force));
    });
    engine.register_fn("add_move_impulse", |ctx: &mut ScriptContext, force: i64| {
        #[allow(clippy::cast_precision_loss)]
        ctx.record(BufferedAction::AddMoveImpulse(force as f64));
    });

    engine.register_fn("add_hitstop", |ctx: &mut ScriptContext, ticks: i64| {
        ctx.record(BufferedAction::AddHitstop(ticks));
    });

    engine.register_fn(
        "deal_bonus_damage",
        |ctx: &mut ScriptContext, amount: f64| {
            ctx.record(BufferedAction::DealBonusDamage(amount));
        },
    );
    engine.register_fn(
        "deal_bonus_damage",
        |ctx: &mut ScriptContext, amount: i64| {
            #[allow(clippy::cast_precision_loss)]
            ctx.record(BufferedAction::DealBonusDamage(amount as f64));
        },
    );

    engine.register_fn(
        "spawn_projectile",
        |ctx: &mut ScriptContext,
         kind: &str,
         speed: Dynamic,
         damage: Dynamic,
         radius: Dynamic,
         ttl_ticks: Dynamic,
         max_bounces: Dynamic| {
            ctx.record(BufferedAction::SpawnProjectile {
                kind: kind.to_owned(),
                speed: dynamic_to_f64(&speed),
                damage: dynamic_to_f64(&damage),
                radius: dynamic_to_f64(&radius),
                ttl_ticks: dynamic_to_i64(&ttl_ticks),
                max_bounces: dynamic_to_i64(&max_bounces),
            });
        },
    );
}

#[allow(clippy::cast_precision_loss)]
fn dynamic_to_f64(val: &Dynamic) -> Option<f64> {
    if let Ok(f) = val.as_float() {
        Some(f)
    } else if let Ok(i) = val.as_int() {
        Some(i as f64)
    } else {
        None
    }
}

#[allow(clippy::cast_possible_truncation)]
fn dynamic_to_i64(val: &Dynamic) -> Option<i64> {
    if let Ok(i) = val.as_int() {
        Some(i)
    } else if let Ok(f) = val.as_float()
        && f.is_finite()
    {
        Some(f.round().clamp(-1e9, 1e9) as i64)
    } else {
        None
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync + 'static>() {}
    assert_send_sync::<WeaponScriptEngine>();
    assert_send_sync::<CompiledWeaponScript>();
};
