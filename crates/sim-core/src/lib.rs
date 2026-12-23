//! Headless deterministic 2D physics simulation core for Rust 2D Physics AI Studio.

pub mod combat;
pub mod error;
pub mod hunter;
pub mod prefab;
pub mod projectile;
pub mod raid;
pub mod schema;
pub mod script;
pub mod signature;
pub mod snapshot;
pub mod tournament;
pub mod units;
pub mod weapons;
pub mod world;

pub use combat::{
    ColliderEntity, CollisionCollector, DEFAULT_IMPACT_HITSTOP_TICKS, DEFAULT_PARRY_HITSTOP_TICKS,
    HAZARD_COOLDOWN_SUBSTEPS, HIT_INVULN_SUBSTEPS, PARRY_COOLDOWN_SUBSTEPS,
    WALL_BOUNCE_COOLDOWN_SUBSTEPS, canonical_pair, compute_knockback_impulse,
    compute_parry_angular_velocity, normalize_or_fallback,
};
pub use error::SimError;
pub use hunter::{
    CompiledMatch, DEFAULT_HUNT_MAX_DURATION_SECS, DEFAULT_HUNT_MIN_DURATION_SECS,
    DEFAULT_MAX_FIRST_CONTACT_SECS, HuntConfig, HuntReport, ScoreInput, SeedClassification,
    SeedReport, hunt_seeds, hunt_seeds_with_progress, score_and_classify,
};
pub use prefab::{
    CompiledArena, PortSpec, ResolvedPrefab, boundary_inner_vertices, boundary_outer_vertices,
    chamfered_square_half_planes_local, chamfered_square_inner_params, chamfered_square_vertices,
    chamfered_square_world_vertices, prefab_ports, validate_and_compile_arena,
    validate_match_config,
};
pub use projectile::{
    ARCANE_ESCALATION_DAMAGE_STEP, ARCANE_ESCALATION_RADIUS_STEP,
    MAX_ACTIVE_ARCANE_ORBS_PER_RUNNER, MAX_ACTIVE_PROJECTILES, MAX_ARCANE_ESCALATION_BOUNCES,
    MAX_PROJECTILE_BOUNCES, MAX_PROJECTILE_DAMAGE, MAX_PROJECTILE_RADIUS, MAX_PROJECTILE_SPEED,
    MAX_PROJECTILE_TTL_TICKS, MAX_PROJECTILES_PER_RUNNER_PER_TICK, MIN_PROJECTILE_DAMAGE,
    MIN_PROJECTILE_RADIUS, MIN_PROJECTILE_SPEED, MIN_PROJECTILE_TTL_TICKS,
    PROJECTILE_PARRY_GAUGE_BONUS, ProjectileKind, ProjectileSpawnRequest, ProjectileState,
};
pub use raid::{
    BossRaidConfig, BossRaidRun, DEFAULT_BOSS_SIZE_SCALE, DEFAULT_RAID_MAX_ATTEMPTS,
    DEFAULT_RAID_MAX_DURATION_SECS, DEFAULT_RAID_MIN_DURATION_SECS, EvaluatedRaidWave,
    MAX_RAID_WAVES, MAX_RAIDERS_PER_WAVE, MIN_RAID_WAVES, MIN_RAIDERS_PER_WAVE, RaidCarryOverMode,
    RaidProgressEvent, RaidRunStats, RaidWaveConfig, RaidWaveRecord, SurvivalHealMode,
    boss_raid_config_schema, build_raid_wave_match, compute_boss_wave_max_hp,
    default_raider_override_for_squad, default_raider_size_scale, derive_raid_candidate_seed,
    evaluate_raid_wave_seed, run_boss_raid, run_boss_raid_with_max_ticks,
    run_boss_raid_with_progress,
};
pub use schema::{
    ArenaConfig, ArenaPreset, ArenaTheme, BOSS_TEAM_ID, ContestantConfig,
    DEFAULT_CHAMFERED_CHAMFER, DEFAULT_CHAMFERED_HALF_EXTENT, DEFAULT_CHAMFERED_WALL_THICKNESS,
    DEFAULT_GAUGE_PER_DAMAGE_TAKEN, DEFAULT_GAUGE_PER_IMPACT, DEFAULT_GAUGE_PER_PARRY,
    DEFAULT_HP_SIZE_ALPHA, DEFAULT_ULTIMATE_DURATION_TICKS, DEMON_KATANA_SCRIPT,
    DRAGON_GREATSWORD_SCRIPT, FighterOverride, FighterRole, MAX_FIGHTER_SIZE_SCALE,
    MAX_ULTIMATE_DURATION_TICKS, MIN_FIGHTER_SIZE_SCALE, MatchConfig, MatchRules, PassiveSkillSpec,
    PhysicsProfile, PortConnection, PortKind, PrefabKind, PrefabNode, RAIDER_TEAM_ID,
    SCHEMA_VERSION, UltimateMode, UltimateSkillSpec, WeaponArchetype, WeaponConfig,
    arena_config_schema, arena_for_preset, arena_for_raid, arena_for_raid_with_radii,
    default_colosseum_match, default_colosseum_match_with_arena, match_config_schema,
    weapon_config_schema,
};
pub use script::{
    CompiledWeaponScript, MAX_EFFECTIVE_DAMAGE, MAX_SCRIPT_BONUS_DAMAGE, MAX_SCRIPT_HITSTOP_TICKS,
    MAX_SCRIPT_KNOCKBACK, MAX_SCRIPT_SELF_DAMAGE, MAX_SCRIPT_SELF_IMPULSE, MAX_WEAPON_SCALE,
    MIN_EFFECTIVE_DAMAGE, MIN_WEAPON_SCALE, SCRIPT_MAX_ARRAY_SIZE, SCRIPT_MAX_CALL_LEVELS,
    SCRIPT_MAX_EXPR_DEPTH, SCRIPT_MAX_FN_EXPR_DEPTH, SCRIPT_MAX_MAP_SIZE, SCRIPT_MAX_OPERATIONS,
    SCRIPT_MAX_STRING_SIZE, SanitizedScriptActions, ScriptHook, ScriptRunOutcome,
    ScriptStateSnapshot, WeaponScriptEngine,
};
pub use signature::{
    SIGNATURE_MICRO_IFRAME_TICKS, SIGNATURE_MULTI_HIT_DECAY, SignatureEffectSnapshot,
    SignatureKind, SignaturePhase,
};
pub use snapshot::{
    BodySnapshot, MatchStats, PrefabSnapshot, RenderSnapshot, ScriptDiagnostic, SimEvent,
};
pub use tournament::{
    DEFAULT_TOURNAMENT_MAX_ATTEMPTS, DEFAULT_TOURNAMENT_MAX_DURATION_SECS,
    DEFAULT_TOURNAMENT_MIN_DURATION_SECS, GrandFinalFormat, MAX_TOURNAMENT_MATCH_DURATION_SECS,
    MatchRecord, SeedHuntParams, TOURNAMENT_ENTRANT_COUNT, TournamentBracket, TournamentConfig,
    TournamentRound, TournamentStats, derive_candidate_seed, run_tournament,
    run_tournament_with_max_ticks, tournament_config_schema,
};
pub use units::{
    DEFAULT_ARENA_HEIGHT_METERS, DEFAULT_ARENA_WIDTH_METERS, FIXED_DT, MAX_ANGULAR_SPEED,
    MAX_LINEAR_SPEED, PIXELS_PER_METER, SUBSTEP_DT, SUBSTEPS_PER_TICK, sanitize_finite,
};
pub use weapons::{
    AEGIS_SHIELD_SCRIPT, ARCANE_WAND_SCRIPT, COLOSSEUM_GLADIUS_SCRIPT, EXECUTIONER_AXE_SCRIPT,
    PRIMAL_SPEAR_SCRIPT, TITAN_BOW_SCRIPT, build_duel_match, build_duel_match_with_arena,
    starter_weapon_catalog,
};
pub use world::{
    GROUP_ARENA_HAZARD, GROUP_ARENA_WALL, GROUP_RUNNER_BODY, GROUP_WEAPON_BLADE, SimulationWorld,
};
