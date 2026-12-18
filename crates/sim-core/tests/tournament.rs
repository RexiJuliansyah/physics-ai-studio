//! Unit and integration tests for Milestone 5.5 Tournament mode (`sim-core::tournament`).

use std::collections::BTreeSet;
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
    cfg.validate()?;

    let hash_a = cfg.canonical_hash_sha256();
    let hash_b = cfg.canonical_hash_sha256();
    assert_eq!(hash_a, hash_b);
    assert_eq!(hash_a.len(), 64);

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
        grand_final_format: GrandFinalFormat::Bo3,
        physics: PhysicsProfile::default(),
        arena: ArenaPreset::default(),
        entrants: valid_entrants(),
        seed_hunt: SeedHuntParams::default(),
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
    ] {
        assert!(json.contains(field), "schema missing field `{field}`");
    }
    Ok(())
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
        grand_final_format: GrandFinalFormat::Bo3,
        physics: PhysicsProfile::default(),
        arena: ArenaPreset::default(),
        entrants: valid_entrants(),
        seed_hunt: SeedHuntParams {
            min_duration_secs: 35.0,
            max_duration_secs: 45.0,
            max_attempts: 3,
        },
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
        grand_final_format: GrandFinalFormat::Bo1,
        physics: PhysicsProfile::default(),
        arena: ArenaPreset::default(),
        entrants: valid_entrants(),
        seed_hunt: SeedHuntParams {
            min_duration_secs: 35.0,
            max_duration_secs: 45.0,
            max_attempts: 2,
        },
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
        grand_final_format: GrandFinalFormat::Bo3,
        physics: PhysicsProfile::default(),
        arena: ArenaPreset::default(),
        entrants: valid_entrants(),
        seed_hunt: SeedHuntParams {
            min_duration_secs: 35.0,
            max_duration_secs: 45.0,
            max_attempts: 2,
        },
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
