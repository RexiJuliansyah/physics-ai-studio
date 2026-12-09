//! AC-2 Rhai sandbox security, anti-hang, anti-NaN, and syntax validation tests.

use sim_core::{
    MAX_EFFECTIVE_DAMAGE, MAX_WEAPON_SCALE, MIN_WEAPON_SCALE, ScriptDiagnostic, SimError,
    SimulationWorld, default_colosseum_match, validate_match_config,
};

const SANDBOX_TEST_SEED: u64 = 48_209;
const SANDBOX_TEST_TICKS: u64 = 600;

#[test]
fn rhai_infinite_loop_aborts_safely() {
    let mut cfg = default_colosseum_match(SANDBOX_TEST_SEED);
    if let Some(first) = cfg.contestants.first_mut() {
        first.weapon.script_source = Some("fn on_tick(ctx) { loop {} }".to_owned());
    }

    let mut world_a = SimulationWorld::try_new(&cfg).expect("malicious loop script compiles");
    let mut world_b = SimulationWorld::try_new(&cfg).expect("malicious loop script compiles");

    let mut warnings_a: Vec<ScriptDiagnostic> = Vec::new();
    for _ in 0..SANDBOX_TEST_TICKS {
        let snap = world_a.step_tick();
        warnings_a.extend(snap.script_warnings);
        let _ = world_b.step_tick();
    }

    let final_a = world_a.snapshot();
    let final_b = world_b.snapshot();

    assert!(
        !warnings_a.is_empty(),
        "AC-2a: infinite loop must emit a structured ScriptDiagnostic warning"
    );
    assert_eq!(
        warnings_a.len(),
        1,
        "AC-2a: faulted script should be disabled after first fault so it does not spam warnings"
    );
    if let Some(first_warn) = warnings_a.first() {
        assert_eq!(first_warn.hook, "on_tick");
        assert!(
            first_warn.message.to_lowercase().contains("operation"),
            "warning must mention operation limit, got: {}",
            first_warn.message
        );
    }

    assert_eq!(
        final_a.state_hash_sha256(),
        final_b.state_hash_sha256(),
        "AC-2a: simulation must remain 100% deterministic after aborting an infinite loop"
    );

    for body in &final_a.bodies {
        assert!(body.position[0].is_finite() && body.position[1].is_finite());
        assert!(body.velocity[0].is_finite() && body.velocity[1].is_finite());
        assert!(body.hp.is_finite());
    }
}

#[test]
fn rhai_nan_and_extreme_values_sanitized() {
    let exploit_script = "\
fn on_tick(ctx) {
    ctx.add_damage(0.0 / 0.0);
    ctx.add_spin_speed(1.0 / 0.0);
    ctx.set_weapon_scale(-1.0 / 0.0);
    ctx.apply_knockback(1.0 / 0.0);
    ctx.add_damage(1e300);
    ctx.set_weapon_scale(999.0);
    ctx.add_hitstop(99999);
}
fn on_weapon_impact(ctx) {
    ctx.apply_knockback(1.0 / 0.0);
    ctx.add_damage(0.0 / 0.0);
}
";
    let mut cfg = default_colosseum_match(SANDBOX_TEST_SEED);
    if let Some(first) = cfg.contestants.first_mut() {
        first.weapon.script_source = Some(exploit_script.to_owned());
    }

    let mut world = SimulationWorld::try_new(&cfg).expect("exploit script compiles");
    let mut warnings: Vec<ScriptDiagnostic> = Vec::new();
    for _ in 0..SANDBOX_TEST_TICKS {
        let snap = world.step_tick();
        warnings.extend(snap.script_warnings);
        for body in &snap.bodies {
            assert!(body.position[0].is_finite() && body.position[1].is_finite());
            assert!(body.velocity[0].is_finite() && body.velocity[1].is_finite());
            assert!(body.hp.is_finite());
            assert!(body.current_damage.is_finite());
            assert!(
                body.current_damage <= MAX_EFFECTIVE_DAMAGE,
                "damage must be clamped to MAX_EFFECTIVE_DAMAGE"
            );
            assert!(
                (MIN_WEAPON_SCALE..=MAX_WEAPON_SCALE).contains(&body.weapon_scale),
                "weapon_scale must stay within [{MIN_WEAPON_SCALE}, {MAX_WEAPON_SCALE}]"
            );
        }
    }

    assert!(
        warnings
            .iter()
            .any(|w| w.message.contains("rejected non-finite")),
        "AC-2b: NaN/Infinity values from Rhai must emit structured rejection warnings"
    );
}

#[test]
fn rhai_blocks_wall_clock_eval_and_syntax_errors() {
    // 1. Syntax error rejected at validation time.
    let mut bad_syntax = default_colosseum_match(SANDBOX_TEST_SEED);
    if let Some(first) = bad_syntax.contestants.first_mut() {
        first.weapon.script_source = Some("fn on_tick(ctx) { let x = ; }".to_owned());
    }
    let err = validate_match_config(&bad_syntax).expect_err("syntax error must fail validation");
    assert!(
        matches!(err, SimError::ScriptCompileError { .. }),
        "expected ScriptCompileError, got {err:?}"
    );

    // 2. `eval(...)` is disabled at compile time by `engine.disable_symbol("eval")`.
    let mut eval_cfg = default_colosseum_match(SANDBOX_TEST_SEED);
    if let Some(first) = eval_cfg.contestants.first_mut() {
        first.weapon.script_source = Some("fn on_tick(ctx) { eval(\"1 + 1\"); }".to_owned());
    }
    let eval_err =
        validate_match_config(&eval_cfg).expect_err("eval() must be rejected at compile time");
    assert!(
        matches!(eval_err, SimError::ScriptCompileError { .. }),
        "expected ScriptCompileError for eval(), got {eval_err:?}"
    );

    // 3. Non-deterministic wall-clock `timestamp()` must be blocked under `no_time` without panic.
    let mut non_det = default_colosseum_match(SANDBOX_TEST_SEED);
    if let Some(first) = non_det.contestants.first_mut() {
        first.weapon.script_source = Some("fn on_tick(ctx) { let t = timestamp(); }".to_owned());
    }

    let mut world = SimulationWorld::try_new(&non_det).expect("world boots");
    let snap = world.step_tick();
    assert_eq!(
        snap.script_warnings.len(),
        1,
        "timestamp() must be blocked by the sandbox under `no_time`"
    );
}
