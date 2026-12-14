//! Acceptance tests for Milestone 3: Headless Parallel Seed Hunter (AC-3a & AC-3b).

use std::sync::atomic::{AtomicUsize, Ordering};

use sim_core::{
    DEFAULT_HUNT_MAX_DURATION_SECS, DEFAULT_HUNT_MIN_DURATION_SECS, DEFAULT_MAX_FIRST_CONTACT_SECS,
    HuntConfig, ScoreInput, SeedClassification, SimError, SimulationWorld, default_colosseum_match,
    hunt_seeds, hunt_seeds_with_progress, score_and_classify,
};

#[test]
fn parallel_hunt_is_deterministic_and_replay_matches_hash() {
    let config = default_colosseum_match(48_209);
    let hunt = HuntConfig {
        start_seed: 48_200,
        seed_count: 32,
        max_ticks: 3_600,
        top_k: 5,
        ..HuntConfig::default()
    };

    let progress_calls = AtomicUsize::new(0);
    let first_run = hunt_seeds_with_progress(&config, &hunt, |done, total| {
        assert!(done <= total);
        assert_eq!(total, 32);
        progress_calls.fetch_add(1, Ordering::Relaxed);
    })
    .unwrap_or_else(|err| panic!("first parallel hunt failed: {err}"));

    assert_eq!(progress_calls.load(Ordering::Relaxed), 32);

    let second_run = hunt_seeds(&config, &hunt)
        .unwrap_or_else(|err| panic!("second parallel hunt failed: {err}"));

    assert_eq!(
        first_run, second_run,
        "two parallel 32-seed hunts must produce 100% identical SeedReport ordering, scores, and hashes"
    );
    assert_eq!(first_run.reports.len(), 32);
    assert_eq!(first_run.top_reports(5).len(), 5);

    // Verify deterministic sort order and finite ranges across every report.
    for report in &first_run.reports {
        assert!(report.clutch_score.is_finite());
        assert!((0.0..=100.0).contains(&report.clutch_score));
        assert!(report.winner_hp_ratio.is_finite());
        assert!((0.0..=1.0).contains(&report.winner_hp_ratio));
        if report.winner_id.is_none() {
            assert!((report.winner_hp_ratio - 0.0).abs() <= f32::EPSILON);
            assert_eq!(report.classification, SeedClassification::Stale);
        }
        assert_eq!(report.final_state_hash.len(), 64);
        if report.total_impacts > 0 || report.total_parries > 0 {
            let Some(fc) = report.first_contact_secs else {
                panic!("expected first_contact_secs when combat events occurred: {report:?}");
            };
            assert!(fc.is_finite() && fc >= 0.0 && fc <= report.duration_secs);
        }
    }

    for pair in first_run.reports.windows(2) {
        let Some(a) = pair.first() else {
            panic!("missing first element in pair");
        };
        let Some(b) = pair.get(1) else {
            panic!("missing second element in pair");
        };
        let a_ideal = (hunt.min_duration_secs..=hunt.max_duration_secs).contains(&a.duration_secs);
        let b_ideal = (hunt.min_duration_secs..=hunt.max_duration_secs).contains(&b.duration_secs);
        let a_fast = a
            .first_contact_secs
            .is_some_and(|t| t <= DEFAULT_MAX_FIRST_CONTACT_SECS);
        let b_fast = b
            .first_contact_secs
            .is_some_and(|t| t <= DEFAULT_MAX_FIRST_CONTACT_SECS);
        let ordering = b
            .clutch_score
            .total_cmp(&a.clutch_score)
            .then_with(|| b_ideal.cmp(&a_ideal))
            .then_with(|| b_fast.cmp(&a_fast))
            .then_with(|| b.total_parries.cmp(&a.total_parries))
            .then_with(|| a.seed.cmp(&b.seed));
        assert!(
            ordering.is_le(),
            "reports not sorted deterministically: {a:?} before {b:?}"
        );
    }

    // Replay the #1 ranked seed via SimulationWorld::try_new up to finished_tick and verify exact hash.
    let Some(best) = first_run.reports.first() else {
        panic!("expected at least one seed report");
    };
    let mut replay_cfg = config;
    replay_cfg.seed = best.seed;
    let mut world = SimulationWorld::try_new(&replay_cfg)
        .unwrap_or_else(|err| panic!("replay world creation failed: {err}"));

    let mut snap = world.snapshot();
    for _ in 0..best.finished_tick {
        snap = world.step_tick();
    }

    assert_eq!(snap.tick, best.finished_tick);
    assert_eq!(snap.stats.winner_id, best.winner_id);
    assert_eq!(snap.stats.total_parries, best.total_parries);
    assert_eq!(snap.stats.total_impacts, best.total_impacts);
    assert_eq!(
        snap.state_hash_sha256(),
        best.final_state_hash,
        "replaying top seed via SimulationWorld::try_new must match final_state_hash bit-for-bit"
    );
}

#[test]
fn scoring_and_classification_invariants_hold() {
    // 1. Close-HP, high-parry, sweet-spot duel -> BestDramaClutch.
    let (clutch_score, clutch_class) = score_and_classify(&ScoreInput {
        has_winner: true,
        winner_hp_ratio: 0.08,
        duration_secs: 28.0,
        max_duration_secs: 60.0,
        first_contact_secs: Some(0.9),
        total_parries: 10,
        total_impacts: 12,
        script_warning_count: 0,
        ultimate_activations: 0,
        winner_comeback_ultimate: false,
        ..ScoreInput::default()
    });
    assert!(clutch_score.is_finite());
    assert!((70.0..=100.0).contains(&clutch_score));
    assert_eq!(clutch_class, SeedClassification::BestDramaClutch);
    assert_eq!(clutch_class.label(), "BEST DRAMA / CLUTCH");

    // 2. One-sided blowout (high winner HP, quick finish) -> OneSided, lower score than clutch.
    let (onesided_score, onesided_class) = score_and_classify(&ScoreInput {
        has_winner: true,
        winner_hp_ratio: 0.88,
        duration_secs: 9.0,
        max_duration_secs: 60.0,
        first_contact_secs: Some(1.0),
        total_parries: 1,
        total_impacts: 4,
        script_warning_count: 0,
        ultimate_activations: 0,
        winner_comeback_ultimate: false,
        ..ScoreInput::default()
    });
    assert!(onesided_score.is_finite());
    assert!((0.0..=100.0).contains(&onesided_score));
    assert_eq!(onesided_class, SeedClassification::OneSided);
    assert!(clutch_score > onesided_score);

    // 3. Timeout (no winner) -> Stale.
    let (timeout_score, timeout_class) = score_and_classify(&ScoreInput {
        has_winner: false,
        winner_hp_ratio: 0.5,
        duration_secs: 60.0,
        max_duration_secs: 60.0,
        first_contact_secs: Some(1.2),
        total_parries: 4,
        total_impacts: 6,
        script_warning_count: 0,
        ultimate_activations: 0,
        winner_comeback_ultimate: false,
        ..ScoreInput::default()
    });
    assert!(timeout_score.is_finite());
    assert!((0.0..=25.0).contains(&timeout_score));
    assert_eq!(timeout_class, SeedClassification::Stale);
    assert!(onesided_score > timeout_score);

    // 4. Zero impacts -> Stale.
    let (zero_impact_score, zero_impact_class) = score_and_classify(&ScoreInput {
        has_winner: true,
        winner_hp_ratio: 0.20,
        duration_secs: 20.0,
        max_duration_secs: 60.0,
        total_parries: 2,
        total_impacts: 0,
        script_warning_count: 0,
        ultimate_activations: 0,
        winner_comeback_ultimate: false,
        ..ScoreInput::default()
    });
    assert!(zero_impact_score.is_finite());
    assert!((0.0..=20.0).contains(&zero_impact_score));
    assert_eq!(zero_impact_class, SeedClassification::Stale);

    // 5. Script warnings apply penalty without producing NaN/negative score.
    let (warned_score, _) = score_and_classify(&ScoreInput {
        has_winner: true,
        winner_hp_ratio: 0.08,
        duration_secs: 28.0,
        max_duration_secs: 60.0,
        first_contact_secs: Some(0.9),
        total_parries: 10,
        total_impacts: 12,
        script_warning_count: 2,
        ultimate_activations: 0,
        winner_comeback_ultimate: false,
        ..ScoreInput::default()
    });
    assert!(warned_score.is_finite());
    assert!((0.0..=100.0).contains(&warned_score));
    assert!(warned_score < clutch_score);

    // 6. Non-finite inputs are sanitized cleanly into 0..=100.
    let (nan_score, _) = score_and_classify(&ScoreInput {
        has_winner: true,
        winner_hp_ratio: f32::NAN,
        duration_secs: f32::INFINITY,
        max_duration_secs: f32::NEG_INFINITY,
        target_min_duration_secs: f32::NAN,
        target_max_duration_secs: f32::INFINITY,
        first_contact_secs: Some(f32::NAN),
        max_first_contact_secs: Some(f32::INFINITY),
        total_parries: u32::MAX,
        total_impacts: u32::MAX,
        script_warning_count: u32::MAX,
        ultimate_activations: u32::MAX,
        winner_comeback_ultimate: true,
    });
    assert!(nan_score.is_finite());
    assert!((0.0..=100.0).contains(&nan_score));
}

#[test]
fn shorts_pacing_prefers_25_to_30_5_secs_and_penalizes_slow_first_contact() {
    assert!((DEFAULT_HUNT_MIN_DURATION_SECS - 25.0).abs() < f32::EPSILON);
    assert!((DEFAULT_HUNT_MAX_DURATION_SECS - 30.5).abs() < f32::EPSILON);
    assert!((DEFAULT_MAX_FIRST_CONTACT_SECS - 1.5).abs() < f32::EPSILON);

    let base = ScoreInput {
        has_winner: true,
        winner_hp_ratio: 0.30,
        duration_secs: 28.0,
        max_duration_secs: 90.0,
        first_contact_secs: Some(1.0),
        total_parries: 6,
        total_impacts: 8,
        script_warning_count: 0,
        ultimate_activations: 1,
        winner_comeback_ultimate: false,
        ..ScoreInput::default()
    };

    let (ideal_25, _) = score_and_classify(&ScoreInput {
        duration_secs: 25.0,
        ..base
    });
    let (ideal_28, _) = score_and_classify(&base);
    let (ideal_30_5, _) = score_and_classify(&ScoreInput {
        duration_secs: 30.5,
        ..base
    });
    let (short_15, _) = score_and_classify(&ScoreInput {
        duration_secs: 15.0,
        ..base
    });
    let (long_40, _) = score_and_classify(&ScoreInput {
        duration_secs: 40.0,
        ..base
    });

    assert!(
        (ideal_25 - ideal_28).abs() < f32::EPSILON && (ideal_28 - ideal_30_5).abs() < f32::EPSILON,
        "25.0s ({ideal_25}), 28.0s ({ideal_28}), and 30.5s ({ideal_30_5}) must all earn full pacing points"
    );
    assert!(
        ideal_28 > short_15,
        "28.0s Shorts pacing ({ideal_28}) must beat 15.0s ({short_15})"
    );
    assert!(
        ideal_28 > long_40,
        "28.0s Shorts pacing ({ideal_28}) must beat 40.0s ({long_40})"
    );

    // First-contact penalty: <= 1.5s gets zero penalty; > 1.5s drops strictly below.
    let (fast_edge, _) = score_and_classify(&ScoreInput {
        first_contact_secs: Some(1.5),
        ..base
    });
    let (slow_1_8, _) = score_and_classify(&ScoreInput {
        first_contact_secs: Some(1.8),
        ..base
    });
    let (slow_3_5, _) = score_and_classify(&ScoreInput {
        first_contact_secs: Some(3.5),
        ..base
    });
    assert!(
        (fast_edge - ideal_28).abs() < f32::EPSILON,
        "first_contact == 1.5s ({fast_edge}) must not be penalized relative to 1.0s ({ideal_28})"
    );
    assert!(
        slow_1_8 < fast_edge,
        "first_contact 1.8s ({slow_1_8}) must score strictly lower than 1.5s ({fast_edge})"
    );
    assert!(
        slow_3_5 < slow_1_8,
        "first_contact 3.5s ({slow_3_5}) must be penalized more than 1.8s ({slow_1_8})"
    );

    // Even a maxed-out 100-score duel loses to a fast-contact duel if first_contact > 1.5s.
    let maxed_fast = ScoreInput {
        has_winner: true,
        winner_hp_ratio: 0.02,
        duration_secs: 28.0,
        max_duration_secs: 90.0,
        first_contact_secs: Some(1.1),
        total_parries: 20,
        total_impacts: 20,
        ultimate_activations: 4,
        winner_comeback_ultimate: true,
        ..ScoreInput::default()
    };
    let (max_fast_score, _) = score_and_classify(&maxed_fast);
    let (max_slow_score, _) = score_and_classify(&ScoreInput {
        first_contact_secs: Some(2.0),
        ..maxed_fast
    });
    assert!(
        max_slow_score < max_fast_score,
        "maxed duel with slow first contact ({max_slow_score}) must score strictly below fast contact ({max_fast_score})"
    );
}

#[test]
fn hunt_rejects_invalid_config_and_seed_overflow() {
    let config = default_colosseum_match(48_209);

    let zero_seeds = HuntConfig {
        start_seed: 1,
        seed_count: 0,
        max_ticks: 600,
        top_k: 5,
        ..HuntConfig::default()
    };
    assert!(matches!(
        hunt_seeds(&config, &zero_seeds),
        Err(SimError::InvalidHuntConfig {
            field: "seed_count",
            ..
        })
    ));

    let zero_ticks = HuntConfig {
        start_seed: 1,
        seed_count: 4,
        max_ticks: 0,
        top_k: 5,
        ..HuntConfig::default()
    };
    assert!(matches!(
        hunt_seeds(&config, &zero_ticks),
        Err(SimError::InvalidHuntConfig {
            field: "max_ticks",
            ..
        })
    ));

    let overflow_seeds = HuntConfig {
        start_seed: u64::MAX,
        seed_count: 2,
        max_ticks: 600,
        top_k: 5,
        ..HuntConfig::default()
    };
    assert!(matches!(
        hunt_seeds(&config, &overflow_seeds),
        Err(SimError::InvalidHuntConfig {
            field: "start_seed",
            ..
        })
    ));

    let bad_min = HuntConfig {
        min_duration_secs: 0.0,
        ..HuntConfig::default()
    };
    assert!(matches!(
        hunt_seeds(&config, &bad_min),
        Err(SimError::InvalidHuntConfig {
            field: "min_duration_secs",
            ..
        })
    ));

    let inverted_window = HuntConfig {
        min_duration_secs: 35.0,
        max_duration_secs: 25.0,
        ..HuntConfig::default()
    };
    assert!(matches!(
        hunt_seeds(&config, &inverted_window),
        Err(SimError::InvalidHuntConfig {
            field: "max_duration_secs",
            ..
        })
    ));

    // Boundary: u64::MAX with seed_count == 1 does NOT overflow.
    let single_max = HuntConfig {
        start_seed: u64::MAX,
        seed_count: 1,
        max_ticks: 10,
        top_k: 1,
        ..HuntConfig::default()
    };
    assert!(single_max.validate().is_ok());
}
