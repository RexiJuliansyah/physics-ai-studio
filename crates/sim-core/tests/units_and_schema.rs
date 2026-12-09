//! Unit and JSON Schema integration tests for `sim-core`.

use sim_core::{
    FIXED_DT, MatchConfig, PIXELS_PER_METER, SUBSTEP_DT, SUBSTEPS_PER_TICK, arena_config_schema,
    default_colosseum_match, match_config_schema, sanitize_finite, weapon_config_schema,
};

#[test]
fn units_constants_and_sanitization() {
    assert!((PIXELS_PER_METER - 40.0).abs() <= f32::EPSILON);
    assert!((FIXED_DT - (1.0 / 60.0)).abs() <= f32::EPSILON);
    assert_eq!(SUBSTEPS_PER_TICK, 2);
    assert!((SUBSTEP_DT - (1.0 / 120.0)).abs() <= f32::EPSILON);

    assert_eq!(sanitize_finite(f32::NAN, -10.0, 10.0), None);
    assert_eq!(sanitize_finite(f32::INFINITY, -10.0, 10.0), None);
    assert_eq!(sanitize_finite(f32::NEG_INFINITY, -10.0, 10.0), None);
    assert_eq!(sanitize_finite(25.0, -10.0, 10.0), Some(10.0));
    assert_eq!(sanitize_finite(-25.0, -10.0, 10.0), Some(-10.0));
    assert_eq!(sanitize_finite(4.5, -10.0, 10.0), Some(4.5));
}

#[test]
fn schema_roundtrip_and_json_schema_generation() {
    let config = default_colosseum_match(48_209);
    let json = serde_json::to_string_pretty(&config).expect("MatchConfig should serialize");
    let decoded: MatchConfig =
        serde_json::from_str(&json).expect("MatchConfig should deserialize cleanly");
    assert_eq!(decoded, config);

    let arena_schema =
        serde_json::to_string(&arena_config_schema()).expect("arena schema serializes");
    assert!(arena_schema.contains("colosseum_ring"));
    assert!(arena_schema.contains("stone_spawn_pit"));
    assert!(arena_schema.contains("rotating_iron_cog"));

    let weapon_schema =
        serde_json::to_string(&weapon_config_schema()).expect("weapon schema serializes");
    assert!(weapon_schema.contains("WeaponConfig"));
    assert!(weapon_schema.contains("initial_angular_velocity"));

    let match_schema =
        serde_json::to_string(&match_config_schema()).expect("match schema serializes");
    assert!(match_schema.contains("MatchConfig"));
}
