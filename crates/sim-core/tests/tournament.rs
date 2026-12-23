//! Unit and integration tests for Milestone 5.5 Tournament mode (`sim-core::tournament`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;

use sim_core::{
    ArenaPreset, DEFAULT_TOURNAMENT_MAX_DURATION_SECS, DEFAULT_TOURNAMENT_MIN_DURATION_SECS,
    GrandFinalFormat, PhysicsProfile, ScoreInput, SeedHuntParams, SimError, TournamentConfig,
    TournamentRound, derive_candidate_seed, run_tournament, run_tournament_with_max_ticks,
    score_and_classify, tournament_config_schema,
};

fn valid_entrants() -> Vec<String> {
    vec![
        "demon_katana".to_owned(),
        "dragon_slayer".to_owned(),
        "executioner_axe".to_owned(),
        "primal_spear".to_owned(),
        "aegis_shield".to_owned(),
        "colosseum_gladius".to_owned(),
        "titan_bow".to_owned(),
        "arcane_wand".to_owned(),
    ]
}

#[test]
fn tournament_config_deserializes_with_defaults_and_validates()
-> Result<(), Box<dyn std::error::Error>> {
    let raw = r#"{
        "title": "Season 1 Championship",
        "tournament_seed": 202601,
        "entrants": [
            "demon_katana",
            "dragon_slayer",
            "executioner_axe",
            "primal_spear",
            "aegis_shield",
            "colosseum_gladius",
            "titan_bow",
            "arcane_wand"
        ]
    }"#;

    let cfg: TournamentConfig = serde_json::from_str(raw)?;
    assert_eq!(cfg.title, "Season 1 Championship");
    assert_eq!(cfg.tournament_seed, 202_601);
    assert!(cfg.ultimates, "ultimates must default to true");
    assert_eq!(cfg.grand_final_format, GrandFinalFormat::Bo3);
    assert_eq!(cfg.seed_hunt, SeedHuntParams::default());
    assert!((cfg.seed_hunt.min_duration_secs - 35.0).abs() < f32::EPSILON);
    assert!((cfg.seed_hunt.max_duration_secs - 45.0).abs() < f32::EPSILON);
    assert_eq!(cfg.seed_hunt.max_attempts, 48);
    assert!(cfg.seed_overrides.is_empty());
    cfg.validate()?;

    let hash_a = cfg.canonical_hash_sha256();
    let hash_b = cfg.canonical_hash_sha256();
    assert_eq!(hash_a, hash_b);
    assert_eq!(hash_a.len(), 64);

    let mut with_override = cfg.clone();
    with_override
        .seed_overrides
        .insert("QF1".to_owned(), 49_585);
    assert_ne!(
        hash_a,
        with_override.canonical_hash_sha256(),
        "TournamentConfig hash must include seed_overrides"
    );

    let mut mutated = cfg;
    mutated.tournament_seed += 1;
    assert_ne!(hash_a, mutated.canonical_hash_sha256());

    Ok(())
}

#[test]
fn tournament_config_rejects_invalid_inputs() {
    let base = TournamentConfig {
        title: "Season 1 Championship".to_owned(),
        tournament_seed: 202_601,
        ultimates: true,
        ultimate_mode: sim_core::UltimateMode::Classic,
        grand_final_format: GrandFinalFormat::Bo3,
        physics: PhysicsProfile::default(),
        arena: ArenaPreset::default(),
        entrants: valid_entrants(),
        seed_hunt: SeedHuntParams::default(),
        seed_overrides: BTreeMap::new(),
    };

    // 1. Blank title
    let mut bad_title = base.clone();
    bad_title.title = "   ".to_owned();
    assert!(matches!(
        bad_title.validate(),
        Err(SimError::InvalidTournamentConfig { field: "title", .. })
    ));

    // 2. Wrong entrant count (7 and 9)
    let mut seven = base.clone();
    seven.entrants.pop();
    assert!(matches!(
        seven.validate(),
        Err(SimError::InvalidTournamentConfig {
            field: "entrants",
            ..
        })
    ));

    let mut nine = base.clone();
    nine.entrants.push("demon_katana".to_owned());
    assert!(matches!(
        nine.validate(),
        Err(SimError::InvalidTournamentConfig {
            field: "entrants",
            ..
        })
    ));

    // 3. Duplicate entrant among 8 slots
    let mut dup = base.clone();
    dup.entrants[7] = "demon_katana".to_owned();
    assert!(matches!(
        dup.validate(),
        Err(SimError::InvalidTournamentConfig {
            field: "entrants",
            ..
        })
    ));

    // 4. Unknown weapon ID
    let mut unknown = base.clone();
    unknown.entrants[3] = "laser_plasma_blade".to_owned();
    assert!(matches!(
        unknown.validate(),
        Err(SimError::UnknownWeaponId { .. })
    ));

    // 5. Invalid seed_hunt parameters
    let mut inverted_window = base.clone();
    inverted_window.seed_hunt.min_duration_secs = 50.0;
    inverted_window.seed_hunt.max_duration_secs = 40.0;
    assert!(matches!(
        inverted_window.validate(),
        Err(SimError::InvalidTournamentConfig {
            field: "seed_hunt",
            ..
        })
    ));

    let mut zero_min = base.clone();
    zero_min.seed_hunt.min_duration_secs = 0.0;
    assert!(matches!(
        zero_min.validate(),
        Err(SimError::InvalidTournamentConfig {
            field: "seed_hunt",
            ..
        })
    ));

    let mut nan_max = base.clone();
    nan_max.seed_hunt.max_duration_secs = f32::NAN;
    assert!(matches!(
        nan_max.validate(),
        Err(SimError::InvalidTournamentConfig {
            field: "seed_hunt",
            ..
        })
    ));

    let mut zero_attempts = base;
    zero_attempts.seed_hunt.max_attempts = 0;
    assert!(matches!(
        zero_attempts.validate(),
        Err(SimError::InvalidTournamentConfig {
            field: "seed_hunt",
            ..
        })
    ));
}

#[test]
fn tournament_config_schema_serializes_with_expected_properties()
-> Result<(), Box<dyn std::error::Error>> {
    let schema = tournament_config_schema();
    let json = serde_json::to_string(&schema)?;
    for field in [
        "title",
        "tournament_seed",
        "ultimates",
        "grand_final_format",
        "entrants",
        "seed_hunt",
        "seed_overrides",
    ] {
        assert!(json.contains(field), "schema missing field `{field}`");
    }
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn season2_locked_seed_overrides_replay_the_scouted_hashes()
-> Result<(), Box<dyn std::error::Error>> {
    let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    let raw = fs::read_to_string(workspace_root.join("configs/season2_tournament.json"))?;
    let cfg: TournamentConfig = serde_json::from_str(&raw)?;
    cfg.validate()?;

    assert_eq!(cfg.grand_final_format, GrandFinalFormat::Bo1);
    assert_eq!(cfg.physics, PhysicsProfile::Bouncy);
    assert_eq!(cfg.arena, ArenaPreset::ChamferedSquare);
    assert_eq!(
        cfg.seed_overrides,
        BTreeMap::from([
            ("QF1".to_owned(), 49_585),
            ("QF2".to_owned(), 48_752),
            ("QF3".to_owned(), 50_836),
            ("QF4".to_owned(), 48_271),
            ("SF1".to_owned(), 60_587),
            ("SF2".to_owned(), 62_627),
            ("GF1".to_owned(), 84_663),
        ])
    );

    let bracket = run_tournament(&cfg)?;
    // Runner-up GF seed `85495` (hash `95216dbac1cdfbb2f335888a563bd27863cceba32a8475a2d2234b3e12846729`)
    // remains an unlisted backup, intentionally not stored in `configs/season2_tournament.json`.
    #[allow(clippy::type_complexity)]
    let expected: [(
        &str,
        &str,
        u64,
        f32,
        f32,
        f32,
        u32,
        u32,
        u32,
        u32,
        f32,
        f32,
        &str,
    ); 7] = [
        (
            "QF1",
            "aegis_shield",
            49_585,
            28.1333,
            0.48333,
            3.4,
            15,
            41,
            3,
            4,
            8.0,
            212.0,
            "5d0391867880acc0b167a1992a90a15483e2d74f608eb71683d44315249415c1",
        ),
        (
            "QF2",
            "titan_bow",
            48_752,
            24.9,
            0.3,
            1.7333,
            39,
            44,
            3,
            4,
            7.5,
            182.0,
            "a5f66b85e07eba228389bc29e8510148b87d931c0ad97b72db105b402f50ad5c",
        ),
        (
            "QF3",
            "executioner_axe",
            50_836,
            21.6667,
            0.28333,
            3.45,
            14,
            13,
            3,
            3,
            10.999_989,
            208.0,
            "a80eef9c6ade3fec31f77566cb0a8d1d05bccd792cea9d5a90df4ac86ce4087b",
        ),
        (
            "QF4",
            "primal_spear",
            48_271,
            26.1,
            0.3,
            1.9833,
            63,
            47,
            4,
            4,
            1.299_986,
            198.0,
            "056979c7856f9af36f72873a8aed7ea6bde042c549c6d8235484706098e8a1b7",
        ),
        (
            "SF1",
            "aegis_shield",
            60_587,
            25.0667,
            0.33333,
            1.8,
            33,
            63,
            4,
            4,
            2.700_027,
            212.0,
            "ba91895359a3e47d0e29ebdc482e09c560053ab58b9a3c49e3b68601c132d8d6",
        ),
        (
            "SF2",
            "executioner_axe",
            62_627,
            26.2167,
            0.28333,
            2.4667,
            20,
            17,
            4,
            4,
            31.0,
            208.0,
            "ae3cf42d7ffa9c47952c8e45dda1e6cbd4e76c0a28b5f6ca4639cc2ea68c27b4",
        ),
        (
            "GF",
            "executioner_axe",
            84_663,
            30.85,
            0.41667,
            2.85,
            13,
            35,
            4,
            4,
            8.600_006,
            208.0,
            "e20d8b800911761cf73982906f72ef78da2f7c4492147db547a3bb71bdad094f",
        ),
    ];
    assert_eq!(bracket.matches.len(), expected.len());
    for (record, exp) in bracket.matches.iter().zip(expected) {
        let (
            label,
            winner,
            seed,
            duration,
            first_contact,
            max_gap,
            parries,
            hits,
            ult_left,
            ult_right,
            winner_hp,
            winner_max_hp,
            final_hash,
        ) = exp;
        assert_eq!(record.match_label, label);
        assert_eq!(record.seed, seed, "{label} locked seed drifted");
        assert_eq!(record.winner_id, winner, "{label} winner drifted");
        assert_eq!(record.final_state_hash, final_hash, "{label} hash drifted");
        assert_eq!(
            record.attempts_evaluated, 1,
            "{label} must bypass seed hunting"
        );
        assert!(
            (record.duration_secs - duration).abs() < 1e-3,
            "{label} duration drifted: {}",
            record.duration_secs
        );
        assert!(
            record
                .first_contact_secs
                .is_some_and(|t| (t - first_contact).abs() < 1e-3),
            "{label} first_contact drifted: {:?}",
            record.first_contact_secs
        );
        assert!(
            (record.max_gap_secs - max_gap).abs() < 1e-3,
            "{label} max_gap drifted: {}",
            record.max_gap_secs
        );
        assert_eq!(
            (record.parries, record.hits),
            (parries, hits),
            "{label} combat counts drifted"
        );
        assert_eq!(
            (record.ultimates_left, record.ultimates_right),
            (ult_left, ult_right),
            "{label} ult counts drifted"
        );
        assert!(
            (record.winner_hp - winner_hp).abs() < 1e-3,
            "{label} winner_hp drifted: {}",
            record.winner_hp
        );
        assert!(
            (record.winner_max_hp - winner_max_hp).abs() < 1e-3,
            "{label} winner_max_hp drifted: {}",
            record.winner_max_hp
        );
        assert!(record.is_clutch, "{label} scout result must remain clutch");
    }
    Ok(())
}

#[test]
fn tournament_config_rejects_noncanonical_seed_override_labels() {
    let mut cfg = TournamentConfig {
        title: "Override validation".to_owned(),
        tournament_seed: 1,
        ultimates: true,
        ultimate_mode: sim_core::UltimateMode::Classic,
        grand_final_format: GrandFinalFormat::Bo1,
        physics: PhysicsProfile::Bouncy,
        arena: ArenaPreset::ChamferedSquare,
        entrants: valid_entrants(),
        seed_hunt: SeedHuntParams::default(),
        seed_overrides: BTreeMap::from([("GF".to_owned(), 84_663)]),
    };
    assert!(matches!(
        cfg.validate(),
        Err(SimError::InvalidTournamentConfig {
            field: "seed_overrides",
            ..
        })
    ));
    cfg.seed_overrides = BTreeMap::from([("GF1".to_owned(), 84_663)]);
    assert!(cfg.validate().is_ok());
}

#[test]
fn derive_candidate_seed_is_deterministic_and_unique_across_slots() {
    let mut seen: BTreeSet<u64> = BTreeSet::new();
    for round in 0..3_u32 {
        for match_idx in 0..4_u32 {
            for game in 0..3_u32 {
                for attempt in 0..8_u32 {
                    let s1 = derive_candidate_seed(202_601, round, match_idx, game, attempt);
                    let s2 = derive_candidate_seed(202_601, round, match_idx, game, attempt);
                    assert_eq!(s1, s2);
                    assert!(
                        seen.insert(s1),
                        "collision at ({round}, {match_idx}, {game}, {attempt})"
                    );
                }
            }
        }
    }
}

#[test]
fn tournament_runner_bo3_is_deterministic_and_stops_at_two_wins()
-> Result<(), Box<dyn std::error::Error>> {
    let cfg = TournamentConfig {
        title: "Determinism Cup".to_owned(),
        tournament_seed: 77_701,
        ultimates: true,
        ultimate_mode: sim_core::UltimateMode::Classic,
        grand_final_format: GrandFinalFormat::Bo3,
        physics: PhysicsProfile::default(),
        arena: ArenaPreset::default(),
        entrants: valid_entrants(),
        seed_hunt: SeedHuntParams {
            min_duration_secs: 35.0,
            max_duration_secs: 45.0,
            max_attempts: 3,
        },
        seed_overrides: BTreeMap::new(),
    };

    let cfg_a = cfg.clone();
    let cfg_b = cfg.clone();
    let handle_a = thread::spawn(move || run_tournament_with_max_ticks(&cfg_a, Some(1_800)));
    let handle_b = thread::spawn(move || run_tournament_with_max_ticks(&cfg_b, Some(1_800)));

    let bracket_a = handle_a.join().map_err(|_| "thread A panicked")??;
    let bracket_b = handle_b.join().map_err(|_| "thread B panicked")??;
    assert_eq!(bracket_a, bracket_b);
    assert_eq!(bracket_a.config_hash, cfg.canonical_hash_sha256());

    // Bracket wiring checks: QF1..4 -> SF1..2 -> GF (2 or 3 games).
    let qf: Vec<_> = bracket_a
        .matches
        .iter()
        .filter(|m| m.round == TournamentRound::Quarterfinal)
        .collect();
    let sf: Vec<_> = bracket_a
        .matches
        .iter()
        .filter(|m| m.round == TournamentRound::Semifinal)
        .collect();
    let gf: Vec<_> = bracket_a
        .matches
        .iter()
        .filter(|m| m.round == TournamentRound::GrandFinal)
        .collect();

    assert_eq!(qf.len(), 4);
    assert_eq!(sf.len(), 2);
    assert!((2..=3).contains(&gf.len()), "BO3 GF must play 2 or 3 games");
    assert_eq!(sf[0].left_id, qf[0].winner_id);
    assert_eq!(sf[0].right_id, qf[1].winner_id);
    assert_eq!(sf[1].left_id, qf[2].winner_id);
    assert_eq!(sf[1].right_id, qf[3].winner_id);
    assert_eq!(gf[0].left_id, sf[0].winner_id);
    assert_eq!(gf[0].right_id, sf[1].winner_id);

    let (mut lw, mut rw) = (0_u8, 0_u8);
    for (idx, game) in gf.iter().enumerate() {
        assert_eq!(game.match_label, format!("GF-G{}", idx + 1));
        if game.winner_id == game.left_id {
            lw += 1;
        } else {
            assert_eq!(game.winner_id, game.right_id);
            rw += 1;
        }
        assert_eq!(game.series_score, Some((lw, rw)));
        if idx + 1 < gf.len() {
            assert!(lw < 2 && rw < 2, "BO3 must stop once a fighter hits 2 wins");
        }
    }
    assert!(lw == 2 || rw == 2);
    assert_eq!(bracket_a.grand_final_score, Some((lw, rw)));
    let expected_champ = if lw == 2 {
        &gf[0].left_id
    } else {
        &gf[0].right_id
    };
    assert_eq!(&bracket_a.champion_id, expected_champ);
    assert_ne!(bracket_a.champion_id, bracket_a.runner_up_id);

    // Aggregate stats consistency.
    assert_eq!(
        usize::try_from(bracket_a.stats.total_matches)?,
        bracket_a.matches.len()
    );
    let sum_parries: u32 = bracket_a.matches.iter().map(|m| m.parries).sum();
    let sum_hits: u32 = bracket_a.matches.iter().map(|m| m.hits).sum();
    let sum_ults: u32 = bracket_a.matches.iter().map(|m| m.ultimates).sum();
    assert_eq!(bracket_a.stats.total_parries, sum_parries);
    assert_eq!(bracket_a.stats.total_hits, sum_hits);
    assert_eq!(bracket_a.stats.total_ultimates, sum_ults);

    Ok(())
}

#[test]
fn tournament_runner_bo1_plays_exactly_seven_matches() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = TournamentConfig {
        title: "Quick BO1 Cup".to_owned(),
        tournament_seed: 10_001,
        ultimates: false,
        ultimate_mode: sim_core::UltimateMode::Classic,
        grand_final_format: GrandFinalFormat::Bo1,
        physics: PhysicsProfile::default(),
        arena: ArenaPreset::default(),
        entrants: valid_entrants(),
        seed_hunt: SeedHuntParams {
            min_duration_secs: 35.0,
            max_duration_secs: 45.0,
            max_attempts: 2,
        },
        seed_overrides: BTreeMap::new(),
    };

    let bracket = run_tournament_with_max_ticks(&cfg, Some(1_200))?;
    assert_eq!(bracket.matches.len(), 7);
    assert!(bracket.matches.iter().all(|m| m.series_score.is_none()));
    assert_eq!(bracket.grand_final_score, None);
    assert_eq!(bracket.stats.total_ultimates, 0);
    assert_eq!(
        bracket.matches.last().map(|m| m.match_label.as_str()),
        Some("GF")
    );
    Ok(())
}

#[test]
fn tournament_runner_handles_all_draws_with_deterministic_tiebreak()
-> Result<(), Box<dyn std::error::Error>> {
    let cfg = TournamentConfig {
        title: "Stalemate Tiebreak Cup".to_owned(),
        tournament_seed: 99_999,
        ultimates: true,
        ultimate_mode: sim_core::UltimateMode::Classic,
        grand_final_format: GrandFinalFormat::Bo3,
        physics: PhysicsProfile::default(),
        arena: ArenaPreset::default(),
        entrants: valid_entrants(),
        seed_hunt: SeedHuntParams {
            min_duration_secs: 35.0,
            max_duration_secs: 45.0,
            max_attempts: 2,
        },
        seed_overrides: BTreeMap::new(),
    };

    // 5 ticks (0.08s) guarantees zero KOs across every candidate; tiebreak must remain deterministic.
    let a = run_tournament_with_max_ticks(&cfg, Some(5))?;
    let b = run_tournament_with_max_ticks(&cfg, Some(5))?;
    assert_eq!(a, b);
    assert!(a.matches.len() == 8 || a.matches.len() == 9);
    for m in &a.matches {
        assert!(m.winner_id == m.left_id || m.winner_id == m.right_id);
        assert!(m.winner_hp_pct.is_finite());
        assert!((0.0..=100.0).contains(&m.winner_hp_pct));
    }
    // Verify `run_tournament` symbol is exported and validates bad configs without panicking.
    let mut bad = cfg;
    bad.entrants.pop();
    assert!(run_tournament(&bad).is_err());
    Ok(())
}

#[test]
fn season1_tournament_config_file_is_valid() -> Result<(), Box<dyn std::error::Error>> {
    let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    let path = workspace_root.join("configs/season1_tournament.json");
    let raw = fs::read_to_string(&path)?;
    let cfg: TournamentConfig = serde_json::from_str(&raw)?;
    cfg.validate()?;
    assert_eq!(cfg.grand_final_format, GrandFinalFormat::Bo3);
    assert!(cfg.ultimates);
    assert_eq!(cfg.entrants.len(), 8);
    Ok(())
}

#[test]
fn tournament_default_pacing_window_remains_35_to_45_seconds() {
    let params = SeedHuntParams::default();
    assert!((DEFAULT_TOURNAMENT_MIN_DURATION_SECS - 35.0).abs() < f32::EPSILON);
    assert!((DEFAULT_TOURNAMENT_MAX_DURATION_SECS - 45.0).abs() < f32::EPSILON);
    assert!((params.min_duration_secs - 35.0).abs() < f32::EPSILON);
    assert!((params.max_duration_secs - 45.0).abs() < f32::EPSILON);

    let tournament_base = ScoreInput {
        has_winner: true,
        winner_hp_ratio: 0.30,
        duration_secs: 40.0,
        max_duration_secs: 90.0,
        target_min_duration_secs: params.min_duration_secs,
        target_max_duration_secs: params.max_duration_secs,
        first_contact_secs: Some(2.5),
        max_first_contact_secs: None,
        total_parries: 6,
        total_impacts: 8,
        script_warning_count: 0,
        ultimate_activations: 1,
        winner_comeback_ultimate: false,
    };
    let (at_40, _) = score_and_classify(&tournament_base);
    let (at_28, _) = score_and_classify(&ScoreInput {
        duration_secs: 28.0,
        ..tournament_base
    });
    assert!(
        at_40 > at_28,
        "tournament 35-45s window must still rank 40s ({at_40}) above 28s ({at_28})"
    );
}
