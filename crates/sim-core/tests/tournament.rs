//! Unit and integration tests for Milestone 5.5 Tournament mode (`sim-core::tournament`).

use sim_core::{
    GrandFinalFormat, SeedHuntParams, SimError, TournamentConfig, tournament_config_schema,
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
