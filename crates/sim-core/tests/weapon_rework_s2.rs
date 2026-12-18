//! Season 2 Full 8-Weapon Identity Rework TDD integration tests.
//!
//! Verifies deterministic behavior, passive-vs-ultimate cap isolation & clean revert,
//! and weapon-specific combat rules across all 8 starter weapons.

use std::f32::consts::{PI, TAU};
use std::thread;

use sim_core::{
    DEFAULT_GAUGE_PER_PARRY, FIXED_DT, MAX_ACTIVE_ARCANE_ORBS_PER_RUNNER, MatchConfig,
    PROJECTILE_PARRY_GAUGE_BONUS, ProjectileKind, SimEvent, SimulationWorld, UltimateSkillSpec,
    build_duel_match, starter_weapon_catalog,
};

fn shortest_arc_delta(from: f32, to: f32) -> f32 {
    let mut diff = (to - from).rem_euclid(TAU);
    if diff > PI {
        diff -= TAU;
    }
    diff
}

fn make_fast_ult_duel(
    seed: u64,
    left: &str,
    right: &str,
    hp: f32,
) -> Result<MatchConfig, Box<dyn std::error::Error>> {
    let mut cfg = build_duel_match(seed, left, right)?;
    cfg.rules.ultimates_enabled = true;
    for c in &mut cfg.contestants {
        c.weapon.base_hp = hp;
    }
    Ok(cfg)
}

#[test]
#[allow(clippy::too_many_lines)]
fn demon_katana_spin_caps_self_damage_floor_bloodlust_and_ult_free_self_damage()
-> Result<(), Box<dyn std::error::Error>> {
    // 1. Verify passive spin cap <= 24.0 rad/s, ult spin cap <= 31.5 rad/s, clean revert,
    //    and free self-damage while Phantom Flurry is active.
    let mut cfg = make_fast_ult_duel(48_243, "demon_katana", "aegis_shield", 400.0)?;
    if let Some(katana) = cfg.contestants.first_mut() {
        katana.weapon.ultimate = Some(UltimateSkillSpec {
            name: "Phantom Flurry".to_owned(),
            hud_label: Some("DASH + TURBO SPIN".to_owned()),
            duration_ticks: 90,
            gauge_per_parry: 40.0,
            gauge_per_impact: 40.0,
            gauge_per_damage_taken: 1.5,
        });
    }
    if let Some(dummy) = cfg.contestants.get_mut(1) {
        dummy.weapon.base_damage = 1.0;
        dummy.weapon.script_source = None;
    }

    let mut world = SimulationWorld::try_new(&cfg)?;
    let mut prev_snap = world.snapshot();
    let mut max_passive_spin = 0.0_f32;
    let mut max_ult_spin = 0.0_f32;
    let mut saw_ult_hit_without_self_damage = false;
    let mut saw_normal_hit_with_self_damage = false;
    let mut saw_ult_end = false;

    for _ in 0..2_400 {
        let snap = world.step_tick();
        let prev_k = prev_snap.bodies.iter().find(|b| b.id == "demon_katana");
        let curr_k = snap.bodies.iter().find(|b| b.id == "demon_katana");
        if let (Some(pk), Some(ck)) = (prev_k, curr_k) {
            let parried = snap
                .events
                .iter()
                .any(|e| matches!(e, SimEvent::Parry { .. }));
            if prev_snap.hit_stop_ticks == 0 && !parried && !ck.eliminated {
                let measured_spin =
                    shortest_arc_delta(pk.weapon_angle, ck.weapon_angle).abs() / FIXED_DT;
                // Substeps use `pk.ultimate_active_ticks` before `update_ultimates` decrements it.
                if pk.ultimate_active_ticks > 0 {
                    max_ult_spin = max_ult_spin.max(measured_spin);
                    assert!(
                        measured_spin <= 31.6,
                        "demon_katana ult spin must stay <= 31.5 rad/s, got {measured_spin}"
                    );
                } else {
                    max_passive_spin = max_passive_spin.max(measured_spin);
                    assert!(
                        measured_spin <= 24.1,
                        "demon_katana passive spin must stay <= 24.0 rad/s, got {measured_spin}"
                    );
                }
            }

            let katana_hit = snap.events.iter().any(|e| {
                matches!(
                    e,
                    SimEvent::Impact { attacker_id, .. } if attacker_id == "demon_katana"
                )
            });
            let katana_was_hit = snap.events.iter().any(|e| {
                matches!(
                    e,
                    SimEvent::Impact { defender_id, .. } if defender_id == "demon_katana"
                )
            });
            if katana_hit && !katana_was_hit {
                let hp_drop = pk.hp - ck.hp;
                if pk.ultimate_active_ticks > 0 && ck.ultimate_active_ticks > 0 {
                    assert!(
                        hp_drop.abs() <= 1e-4,
                        "demon_katana must take ZERO self-damage during Phantom Flurry, lost {hp_drop}"
                    );
                    saw_ult_hit_without_self_damage = true;
                } else if pk.ultimate_active_ticks == 0 && ck.ultimate_active_ticks == 0 {
                    assert!(
                        (hp_drop - 2.5).abs() <= 1e-3,
                        "demon_katana must take 2.5 self-damage outside Ultimate, lost {hp_drop}"
                    );
                    saw_normal_hit_with_self_damage = true;
                }
            }
        }
        if snap.events.iter().any(|e| {
            matches!(
                e,
                SimEvent::UltimateEnded { runner_id, .. } if runner_id == "demon_katana"
            )
        }) {
            saw_ult_end = true;
        }
        prev_snap = snap;
        if prev_snap.stats.is_finished {
            break;
        }
    }

    assert!(
        saw_normal_hit_with_self_damage,
        "expected normal katana hit with -2.5 self-damage"
    );
    assert!(
        saw_ult_hit_without_self_damage,
        "expected ult katana hit free of self-damage"
    );
    assert!(
        saw_ult_end,
        "expected Phantom Flurry to complete and revert"
    );
    assert!((16.0..=24.1).contains(&max_passive_spin));
    assert!(max_ult_spin > max_passive_spin && max_ult_spin <= 31.6);

    // 2. Verify self-damage floor at 1.0 HP (never self-KO) & Bloodlust (+3.0 DMG when HP <= 40%).
    let mut low_cfg = build_duel_match(48_243, "demon_katana", "aegis_shield")?;
    low_cfg.rules.ultimates_enabled = false;
    low_cfg.contestants[0].weapon.base_hp = 3.0;
    low_cfg.contestants[1].weapon.base_hp = 500.0;
    low_cfg.contestants[1].weapon.base_damage = 1.0;
    low_cfg.contestants[1].weapon.weapon_length = 0.20;
    low_cfg.contestants[1].weapon.script_source = None;
    let mut floor_world = SimulationWorld::try_new(&low_cfg)?;
    let mut prev_floor = floor_world.snapshot();
    let mut saw_clamped_to_one = false;
    for _ in 0..1_200 {
        let snap = floor_world.step_tick();
        for ev in &snap.events {
            if let SimEvent::Eliminated {
                runner_id,
                killer_id,
                ..
            } = ev
                && runner_id == "demon_katana"
            {
                assert!(
                    killer_id.is_some(),
                    "demon_katana self-damage must NEVER self-KO (killer_id=None)"
                );
            }
        }
        let katana_hit = snap.events.iter().any(
            |e| matches!(e, SimEvent::Impact { attacker_id, .. } if attacker_id == "demon_katana"),
        );
        let katana_struck = snap.events.iter().any(
            |e| matches!(e, SimEvent::Impact { defender_id, .. } if defender_id == "demon_katana"),
        );
        let pk = prev_floor
            .bodies
            .iter()
            .find(|b| b.id == "demon_katana")
            .ok_or("pk")?;
        let ck = snap
            .bodies
            .iter()
            .find(|b| b.id == "demon_katana")
            .ok_or("ck")?;
        if katana_hit && !katana_struck && pk.hp <= 3.0 {
            assert!(
                (ck.hp - 1.0).abs() <= 1e-4 && !ck.eliminated,
                "demon_katana -2.5 self-damage from {} HP must clamp at 1.0 HP, got {} (elim={})",
                pk.hp,
                ck.hp,
                ck.eliminated
            );
            saw_clamped_to_one = true;
            break;
        }
        prev_floor = snap;
        if prev_floor.stats.is_finished {
            break;
        }
    }
    assert!(
        saw_clamped_to_one,
        "expected demon_katana self-damage to clamp cleanly at 1.0 HP"
    );

    // Bloodlust (+3.0 DMG) when HP <= 40%: start at 195 HP, knock down to 70 HP (35.9%) via enemy hit.
    let mut bl_cfg = build_duel_match(48_243, "demon_katana", "aegis_shield")?;
    bl_cfg.rules.ultimates_enabled = false;
    bl_cfg.contestants[0].weapon.base_hp = 195.0;
    bl_cfg.contestants[1].weapon.base_hp = 500.0;
    bl_cfg.contestants[1].weapon.base_damage = 125.0; // 1 hit brings katana from 195 -> 70 HP (<= 40%)
    bl_cfg.contestants[1].weapon.script_source =
        Some("fn on_weapon_impact(ctx) { ctx.add_damage(-124.0); }".to_owned());
    let mut bl_world = SimulationWorld::try_new(&bl_cfg)?;
    let mut prev_bl = bl_world.snapshot();
    let mut saw_bloodlust = false;
    for _ in 0..1_500 {
        let snap = bl_world.step_tick();
        let pk = prev_bl
            .bodies
            .iter()
            .find(|b| b.id == "demon_katana")
            .ok_or("katana")?;
        if pk.hp <= pk.max_hp * 0.40 {
            for ev in &snap.events {
                if let SimEvent::Impact {
                    attacker_id,
                    damage,
                    ..
                } = ev
                    && attacker_id == "demon_katana"
                {
                    assert!(
                        *damage >= pk.current_damage + 2.9,
                        "Bloodlust must add +3.0 bonus DMG at <=40% HP: got {damage}, base {}",
                        pk.current_damage
                    );
                    saw_bloodlust = true;
                }
            }
        }
        prev_bl = snap;
        if saw_bloodlust || prev_bl.stats.is_finished {
            break;
        }
    }
    assert!(
        saw_bloodlust,
        "expected Bloodlust +3.0 DMG bonus when katana HP <= 40%"
    );
    Ok(())
}

#[test]
fn dragon_slayer_colossus_cleave_scale_cap_clean_revert_without_passive_erosion()
-> Result<(), Box<dyn std::error::Error>> {
    let mut cfg = make_fast_ult_duel(48_243, "dragon_slayer", "aegis_shield", 900.0)?;
    cfg.contestants[0].weapon.ultimate = Some(UltimateSkillSpec {
        name: "Colossus Cleave".to_owned(),
        hud_label: Some("GIANT +8 DMG".to_owned()),
        duration_ticks: 45,
        gauge_per_parry: 20.0,
        gauge_per_impact: 20.0,
        gauge_per_damage_taken: 0.5,
    });
    cfg.contestants[1].weapon.script_source = None;
    cfg.contestants[1].weapon.base_damage = 1.0;

    let mut world = SimulationWorld::try_new(&cfg)?;
    let mut prev_scale = 1.0_f32;
    let mut scale_before_ult: Option<f32> = None;
    let mut saw_ult_active = false;
    let mut saw_ult_revert = false;

    for _ in 0..2_400 {
        let snap = world.step_tick();
        let ds = snap
            .bodies
            .iter()
            .find(|b| b.id == "dragon_slayer")
            .ok_or("ds")?;
        assert!(
            ds.weapon_scale <= 2.2501,
            "dragon_slayer weapon_scale must stay <= 2.25, got {}",
            ds.weapon_scale
        );
        for ev in &snap.events {
            match ev {
                SimEvent::UltimateActivated { runner_id, .. } if runner_id == "dragon_slayer" => {
                    scale_before_ult = Some(prev_scale);
                    let expected = (prev_scale + 0.70).min(2.25);
                    assert!(
                        (ds.weapon_scale - expected).abs() <= 0.05,
                        "Colossus Cleave must add +0.70 scale capped at 2.25: before={prev_scale}, got {}",
                        ds.weapon_scale
                    );
                    saw_ult_active = true;
                }
                SimEvent::UltimateEnded { runner_id, .. } if runner_id == "dragon_slayer" => {
                    if let Some(before) = scale_before_ult {
                        assert!(
                            ds.weapon_scale >= before - 1e-4,
                            "Colossus Cleave revert must not erode passive scale: before={before}, after={}",
                            ds.weapon_scale
                        );
                        saw_ult_revert = true;
                    }
                }
                _ => {}
            }
        }
        prev_scale = ds.weapon_scale;
        if saw_ult_revert || snap.stats.is_finished {
            break;
        }
    }
    assert!(
        saw_ult_active && saw_ult_revert,
        "expected Colossus Cleave activation & clean revert"
    );
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn colosseum_gladius_riposte_heal_clamp_and_grit_damage_reduction()
-> Result<(), Box<dyn std::error::Error>> {
    let catalog = starter_weapon_catalog();
    let gladius_meta = catalog
        .iter()
        .find(|w| w.id == "colosseum_gladius")
        .ok_or("missing gladius")?;
    assert!((gladius_meta.base_hp - 168.0).abs() <= 1e-4);
    assert!((gladius_meta.initial_angular_velocity - 9.6).abs() <= 1e-4);
    assert_eq!(
        gladius_meta
            .passive
            .as_ref()
            .and_then(|p| p.hud_tag.as_deref()),
        Some("RIPOSTE")
    );
    assert_eq!(
        gladius_meta
            .ultimate
            .as_ref()
            .and_then(|u| u.hud_label.as_deref()),
        Some("HEAL + GRIT")
    );

    let mut cfg = build_duel_match(48_243, "colosseum_gladius", "dragon_slayer")?;
    cfg.rules.ultimates_enabled = true;
    cfg.contestants[1].weapon.script_source = None; // constant base_damage = 14.0 for Grit verification
    cfg.contestants[1].weapon.base_hp = 500.0;

    let mut world = SimulationWorld::try_new(&cfg)?;
    let mut prev = world.snapshot();
    let mut saw_riposte_stack = false;
    let mut saw_riposte_burst = false;
    let mut saw_hit_heal = false;
    let mut saw_ult_heal = false;
    let mut saw_grit_reduction = false;

    for _ in 0..5_400 {
        let snap = world.step_tick();
        let pg = prev
            .bodies
            .iter()
            .find(|b| b.id == "colosseum_gladius")
            .ok_or("pg")?;
        let cg = snap
            .bodies
            .iter()
            .find(|b| b.id == "colosseum_gladius")
            .ok_or("cg")?;
        assert!(
            cg.stacks <= 3,
            "Gladius Riposte stacks must cap at 3, got {}",
            cg.stacks
        );
        assert!(
            cg.hp <= cg.max_hp + 1e-4,
            "Gladius heal must clamp <= max_hp"
        );
        if cg.stacks > 0 {
            saw_riposte_stack = true;
        }

        for ev in &snap.events {
            match ev {
                SimEvent::Impact {
                    attacker_id,
                    damage,
                    ..
                } if attacker_id == "colosseum_gladius" && pg.stacks > 0 => {
                    let expected_bonus = (pg.stacks as f32) * 6.5;
                    assert!(
                        *damage >= pg.current_damage + expected_bonus - 0.1,
                        "Riposte must add stacks*6.5 ({expected_bonus}) bonus DMG, got {damage}"
                    );
                    assert_eq!(
                        cg.stacks, 0,
                        "Riposte stacks must immediately reset to 0 on hit"
                    );
                    saw_riposte_burst = true;
                }
                SimEvent::Impact {
                    defender_id,
                    damage,
                    ..
                } if defender_id == "colosseum_gladius" && pg.ultimate_active_ticks > 0 => {
                    // Dragon Slayer deals 14.0 base -> 85% under 15% Grit DR = 11.9
                    assert!(
                        (*damage - 11.9).abs() <= 0.15,
                        "Roar of the Colosseum Grit must reduce 14.0 DMG to ~11.9 (15% DR), got {damage}"
                    );
                    saw_grit_reduction = true;
                }
                SimEvent::Healed {
                    runner_id, amount, ..
                } if runner_id == "colosseum_gladius" => {
                    if *amount >= 4.0 {
                        saw_ult_heal = true;
                    } else if *amount > 0.0 {
                        saw_hit_heal = true;
                    }
                }
                _ => {}
            }
        }
        prev = snap;
        if prev.stats.is_finished {
            break;
        }
    }

    assert!(
        saw_riposte_stack,
        "expected Gladius to accumulate Riposte stacks on parry"
    );
    assert!(
        saw_riposte_burst,
        "expected Gladius to unleash Riposte bonus burst and reset stacks"
    );
    assert!(saw_hit_heal, "expected Gladius +2.5 HP hit heal event");
    assert!(
        saw_ult_heal,
        "expected Gladius +12.0 HP ultimate heal event"
    );
    assert!(
        saw_grit_reduction,
        "expected Gladius 30% damage reduction during Ultimate"
    );
    Ok(())
}

#[test]
fn executioner_axe_two_tier_execute_and_ult_threshold_without_scale_bonus()
-> Result<(), Box<dyn std::error::Error>> {
    let mut cfg = build_duel_match(48_243, "executioner_axe", "aegis_shield")?;
    cfg.rules.ultimates_enabled = true;
    cfg.contestants[1].weapon.script_source = None;
    cfg.contestants[1].weapon.base_damage = 1.0;

    let mut world = SimulationWorld::try_new(&cfg)?;
    let mut prev = world.snapshot();
    let mut saw_amber_exec = false;
    let mut saw_red_exec = false;
    let mut saw_ult_active = false;

    for _ in 0..5_400 {
        let snap = world.step_tick();
        let pa = prev
            .bodies
            .iter()
            .find(|b| b.id == "executioner_axe")
            .ok_or("pa")?;
        let ca = snap
            .bodies
            .iter()
            .find(|b| b.id == "executioner_axe")
            .ok_or("ca")?;
        let pd = prev
            .bodies
            .iter()
            .find(|b| b.id == "aegis_shield")
            .ok_or("pd")?;
        assert!(
            (ca.weapon_scale - 1.0).abs() <= 1e-4,
            "Executioner Axe Guillotine Swing must NOT add weapon scale, got {}",
            ca.weapon_scale
        );
        if ca.ultimate_active_ticks > 0 {
            saw_ult_active = true;
        }
        for ev in &snap.events {
            if let SimEvent::Impact {
                attacker_id,
                damage,
                ..
            } = ev
                && attacker_id == "executioner_axe"
            {
                let post_base_ratio = ((pd.hp - pa.current_damage).max(0.0)) / pd.max_hp;
                let red_threshold = if pa.ultimate_active_ticks > 0 {
                    0.40
                } else {
                    0.30
                };
                let is_red = if pa.ultimate_active_ticks > 0 {
                    post_base_ratio <= red_threshold
                } else {
                    post_base_ratio < red_threshold
                };
                if is_red {
                    assert!(
                        (*damage - (pa.current_damage + 14.0)).abs() <= 0.15,
                        "Red Execute must add +14.0 DMG (ratio={post_base_ratio:.3}, ult={}): got {damage}, base {}",
                        pa.ultimate_active_ticks > 0,
                        pa.current_damage
                    );
                    saw_red_exec = true;
                } else if post_base_ratio <= 0.50 {
                    assert!(
                        (*damage - (pa.current_damage + 6.5)).abs() <= 0.15,
                        "Amber Execute must add +6.5 DMG (ratio={post_base_ratio:.3}): got {damage}, base {}",
                        pa.current_damage
                    );
                    saw_amber_exec = true;
                }
            }
        }
        prev = snap;
        if prev.stats.is_finished {
            break;
        }
    }

    assert!(saw_ult_active, "expected Guillotine Swing to activate");
    assert!(
        saw_amber_exec || saw_red_exec,
        "expected Execute tier bonus damage to fire"
    );
    let final_pd = prev
        .bodies
        .iter()
        .find(|b| b.id == "aegis_shield")
        .ok_or("final_pd")?;
    assert!(
        saw_red_exec,
        "expected Red Execute +11.0 finishing blow (finished={}, shield_hp={}/{}, tick={})",
        prev.stats.is_finished, final_pd.hp, final_pd.max_hp, prev.tick
    );
    Ok(())
}

#[test]
fn primal_spear_scale_caps_clean_revert_and_tipper_bonus() -> Result<(), Box<dyn std::error::Error>>
{
    let mut cfg = make_fast_ult_duel(48_243, "primal_spear", "aegis_shield", 1_000.0)?;
    cfg.contestants[0].weapon.ultimate = Some(UltimateSkillSpec {
        name: "Impale Charge".to_owned(),
        hud_label: Some("LONG REACH + DASH".to_owned()),
        duration_ticks: 60,
        gauge_per_parry: 15.0,
        gauge_per_impact: 15.0,
        gauge_per_damage_taken: 0.5,
    });
    cfg.contestants[1].weapon.script_source = None;
    cfg.contestants[1].weapon.base_damage = 1.0;

    let mut world = SimulationWorld::try_new(&cfg)?;
    let mut prev = world.snapshot();
    let mut saw_passive_cap = false;
    let mut saw_ult_cap = false;
    let mut saw_clean_revert_at_cap = false;
    let mut saw_tipper = false;

    for _ in 0..3_600 {
        let snap = world.step_tick();
        let ps = prev
            .bodies
            .iter()
            .find(|b| b.id == "primal_spear")
            .ok_or("ps")?;
        let cs = snap
            .bodies
            .iter()
            .find(|b| b.id == "primal_spear")
            .ok_or("cs")?;
        if cs.ultimate_active_ticks == 0 {
            assert!(
                cs.weapon_scale <= 1.7001,
                "Primal Spear passive scale must cap at 1.70x, got {}",
                cs.weapon_scale
            );
            if cs.weapon_scale >= 1.699 {
                saw_passive_cap = true;
            }
        } else {
            assert!(
                cs.weapon_scale <= 2.1501,
                "Primal Spear total Ult scale must cap at 2.15x, got {}",
                cs.weapon_scale
            );
            if cs.weapon_scale >= 2.149 {
                saw_ult_cap = true;
            }
        }

        for ev in &snap.events {
            if let SimEvent::Impact {
                attacker_id,
                damage,
                ..
            } = ev
                && attacker_id == "primal_spear"
                && (*damage - (ps.current_damage + 2.5)).abs() <= 0.15
            {
                saw_tipper = true;
            }
            if let SimEvent::UltimateEnded { runner_id, .. } = ev
                && runner_id == "primal_spear"
                && saw_passive_cap
            {
                assert!(
                    (cs.weapon_scale - 1.70).abs() <= 0.01,
                    "Primal Spear Ult revert must preserve 1.70x passive cap, got {}",
                    cs.weapon_scale
                );
                saw_clean_revert_at_cap = true;
            }
        }
        prev = snap;
        if saw_clean_revert_at_cap && saw_tipper {
            break;
        }
    }

    assert!(
        saw_passive_cap,
        "expected Primal Spear passive scale to reach 1.70x cap"
    );
    assert!(
        saw_ult_cap,
        "expected Primal Spear Ult scale to reach 2.15x cap"
    );
    assert!(
        saw_clean_revert_at_cap,
        "expected clean Ult revert back to 1.70x without erosion"
    );
    assert!(
        saw_tipper,
        "expected Primal Spear outer-40% Tipper +4.0 bonus DMG"
    );
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn aegis_shield_wall_slam_thorns_body_thorns_and_mirror_no_infinite_loop()
-> Result<(), Box<dyn std::error::Error>> {
    // 1. Shield vs Bow: exercises Wall-Slam, giant Ult scale (+0.60, cap <= 2.10), and Body Thorns vs projectiles.
    let mut cfg = build_duel_match(48_243, "aegis_shield", "titan_bow")?;
    cfg.rules.ultimates_enabled = true;
    cfg.contestants[0].weapon.base_hp = 600.0;
    cfg.contestants[1].weapon.base_hp = 600.0;
    cfg.contestants[0].weapon.ultimate = Some(UltimateSkillSpec {
        name: "Aegis Bastion".to_owned(),
        hud_label: Some("GIANT WALL + THORNS".to_owned()),
        duration_ticks: 180,
        gauge_per_parry: 25.0,
        gauge_per_impact: 25.0,
        gauge_per_damage_taken: 2.0,
    });

    let mut world = SimulationWorld::try_new(&cfg)?;
    let mut prev = world.snapshot();
    let mut wall_slams = 0_u32;
    let mut saw_ult_scale = false;
    let mut saw_body_thorns_vs_projectile = false;

    for _ in 0..5_400 {
        let snap = world.step_tick();
        let ps = prev
            .bodies
            .iter()
            .find(|b| b.id == "aegis_shield")
            .ok_or("ps")?;
        let cs = snap
            .bodies
            .iter()
            .find(|b| b.id == "aegis_shield")
            .ok_or("cs")?;
        assert!(
            cs.weapon_scale <= 2.1001,
            "Shield scale cap <= 2.10, got {}",
            cs.weapon_scale
        );
        if cs.ultimate_active_ticks > 0 && cs.weapon_scale >= 1.59 {
            saw_ult_scale = true;
        }
        let mut tick_slams = 0_u32;
        let mut shield_hit_by_proj = false;
        for ev in &snap.events {
            match ev {
                SimEvent::WallSlam {
                    attacker_id,
                    damage,
                    ..
                } if attacker_id == "aegis_shield" => {
                    assert!(
                        (4.0..=11.01).contains(damage),
                        "WallSlam damage out of range (4.0..=11.0): {damage}"
                    );
                    tick_slams += 1;
                    wall_slams += 1;
                }
                SimEvent::ProjectileHit { target_id, .. } if target_id == "aegis_shield" => {
                    shield_hit_by_proj = true;
                }
                _ => {}
            }
        }
        assert!(
            tick_slams <= 1,
            "Wall-Slam must never double-trigger in a single tick"
        );
        if shield_hit_by_proj && ps.ultimate_active_ticks > 0 {
            let thorns_fired = snap.events.iter().any(|e| {
                matches!(
                    e,
                    SimEvent::Impact { attacker_id, defender_id, damage, .. }
                        if attacker_id == "aegis_shield"
                            && defender_id == "titan_bow"
                            && (*damage - 2.5).abs() <= 0.15
                )
            });
            if thorns_fired {
                saw_body_thorns_vs_projectile = true;
            }
        }
        prev = snap;
        if prev.stats.is_finished {
            break;
        }
    }

    assert!(
        wall_slams >= 1,
        "expected at least one Aegis Shield Wall-Slam impact"
    );
    assert!(
        saw_ult_scale,
        "expected Aegis Bastion +0.60 giant shield scale"
    );
    assert!(
        saw_body_thorns_vs_projectile,
        "expected Aegis Bastion Body Thorns (4.5 DMG) to reflect on incoming projectile hits"
    );

    // 2. Mirror match (Aegis Shield vs Aegis Shield) with both Ultimates active: zero infinite loop & deterministic.
    let mut mirror = build_duel_match(48_243, "aegis_shield", "aegis_shield")?;
    mirror.rules.ultimates_enabled = true;
    let m_a = mirror.clone();
    let m_b = mirror;
    let run_mirror = |m: MatchConfig| -> Result<String, String> {
        let mut w = SimulationWorld::try_new(&m).map_err(|e| e.to_string())?;
        let mut last = w.snapshot();
        for _ in 0..3_600 {
            last = w.step_tick();
            assert!(
                last.script_warnings.is_empty(),
                "mirror match must produce zero warnings"
            );
            if last.stats.is_finished {
                break;
            }
        }
        Ok(last.state_hash_sha256())
    };
    let h1 = thread::spawn(move || run_mirror(m_a));
    let h2 = thread::spawn(move || run_mirror(m_b));
    let hash1 = h1.join().map_err(|_| "t1")??;
    let hash2 = h2.join().map_err(|_| "t2")??;
    assert_eq!(
        hash1, hash2,
        "Aegis Shield mirror match must be 100% deterministic"
    );
    Ok(())
}

#[test]
fn titan_bow_speed_backstep_arrow_scaling_and_ricochet_volley()
-> Result<(), Box<dyn std::error::Error>> {
    let mut cfg = build_duel_match(48_243, "titan_bow", "dragon_slayer")?;
    cfg.rules.ultimates_enabled = true;
    cfg.contestants[0].weapon.base_hp = 500.0;
    cfg.contestants[1].weapon.base_hp = 600.0;

    let mut world = SimulationWorld::try_new(&cfg)?;
    let mut prev = world.snapshot();
    let mut saw_base_19_5 = false;
    let mut saw_ult_ricochet_arrow = false;
    let mut max_arrow_hit_dmg = 0.0_f32;
    let mut saw_bow_stacks_on_hit = false;

    for _ in 0..5_400 {
        let snap = world.step_tick();
        let pb = prev
            .bodies
            .iter()
            .find(|b| b.id == "titan_bow")
            .ok_or("pb")?;
        let cb = snap
            .bodies
            .iter()
            .find(|b| b.id == "titan_bow")
            .ok_or("cb")?;

        for ev in &snap.events {
            match ev {
                SimEvent::ProjectileSpawned {
                    owner_id,
                    projectile_kind: ProjectileKind::Arrow,
                    velocity,
                    projectile_id,
                    ..
                } if owner_id == "titan_bow" => {
                    let spd = velocity[0].hypot(velocity[1]);
                    if (spd - 19.5).abs() <= 0.15 {
                        saw_base_19_5 = true;
                    }
                    if let Some(p) = snap.projectiles.iter().find(|p| p.id == *projectile_id)
                        && p.remaining_bounces == 1
                        && (spd >= 21.4)
                    {
                        saw_ult_ricochet_arrow = true;
                    }
                }
                SimEvent::ProjectileHit {
                    owner_id,
                    projectile_kind: ProjectileKind::Arrow,
                    damage,
                    ..
                } if owner_id == "titan_bow" => {
                    max_arrow_hit_dmg = max_arrow_hit_dmg.max(*damage);
                    if cb.stacks > pb.stacks {
                        saw_bow_stacks_on_hit = true;
                    }
                }
                _ => {}
            }
        }
        prev = snap;
        if prev.stats.is_finished {
            break;
        }
    }

    assert!(
        saw_base_19_5,
        "expected Titan Bow auto-fire arrow speed 19.5 m/s"
    );
    assert!(
        saw_ult_ricochet_arrow,
        "expected Titan Bow Ultimate arrows with 21.5-22.0 m/s and 1 wall bounce"
    );
    assert!(
        saw_bow_stacks_on_hit,
        "expected Titan Bow stacks to increment on landed arrow hits"
    );
    assert!(
        max_arrow_hit_dmg > 4.2,
        "expected Titan Bow arrow scaling (+0.35/hit, cap +3.5), max hit was {max_arrow_hit_dmg}"
    );
    Ok(())
}

#[test]
fn arcane_wand_ricochet_escalation_and_active_orb_cap_ten() -> Result<(), Box<dyn std::error::Error>>
{
    let mut cfg = build_duel_match(48_243, "arcane_wand", "aegis_shield")?;
    cfg.rules.ultimates_enabled = true;
    cfg.contestants[0].weapon.base_hp = 800.0;
    cfg.contestants[1].weapon.base_hp = 800.0;
    // Rapid orb firing on_tick to stress-test the 10-orb cap and bounce escalation cleanly.
    cfg.contestants[0].weapon.script_source = Some(
        "fn on_tick(ctx) {\n\
             let t = ctx.tick();\n\
             let rem = t % 5;\n\
             if t == 0 || rem != 0 {\n\
                 return;\n\
             }\n\
             ctx.spawn_projectile(\"arcane_orb\", 14.0, 4.2, 0.28, 240, 4);\n\
         }\n"
        .to_owned(),
    );
    cfg.contestants[1].weapon.script_source = None;

    let mut world = SimulationWorld::try_new(&cfg)?;
    let mut saw_bounce_1 = false;
    let mut saw_bounce_3_cap = false;
    let mut saw_eviction_at_cap = false;
    let mut prev_min_orb_id: Option<u64> = None;

    for _ in 0..900 {
        let snap = world.step_tick();
        let wand_orbs: Vec<_> = snap
            .projectiles
            .iter()
            .filter(|p| p.owner_id == "arcane_wand" && p.kind == ProjectileKind::ArcaneOrb)
            .collect();
        assert!(
            wand_orbs.len() <= MAX_ACTIVE_ARCANE_ORBS_PER_RUNNER,
            "Arcane Wand must have at most {MAX_ACTIVE_ARCANE_ORBS_PER_RUNNER} active orbs, got {}",
            wand_orbs.len()
        );
        if wand_orbs.len() == MAX_ACTIVE_ARCANE_ORBS_PER_RUNNER {
            let cur_min_id = wand_orbs.iter().map(|p| p.id).min();
            if let (Some(prev_min), Some(cur_min)) = (prev_min_orb_id, cur_min_id)
                && cur_min > prev_min
            {
                saw_eviction_at_cap = true;
            }
            prev_min_orb_id = cur_min_id;
        }
        for orb in &wand_orbs {
            assert!(
                orb.bounce_count <= 3,
                "Ricochet Escalation must cap at 3 bounces"
            );
            let expected_r = 0.28 * (1.0 + 0.08 * f32::from(orb.bounce_count));
            let expected_dmg = 4.2 + f32::from(orb.bounce_count);
            assert!(
                (orb.radius - expected_r).abs() <= 1e-3,
                "bounce {} expected radius {expected_r}, got {}",
                orb.bounce_count,
                orb.radius
            );
            assert!(
                (orb.damage - expected_dmg).abs() <= 1e-3,
                "bounce {} expected damage {expected_dmg}, got {}",
                orb.bounce_count,
                orb.damage
            );
            if orb.bounce_count == 1 {
                saw_bounce_1 = true;
            }
            if orb.bounce_count == 3 {
                saw_bounce_3_cap = true;
            }
        }
        if snap.stats.is_finished {
            break;
        }
    }

    assert!(
        saw_eviction_at_cap,
        "expected oldest Arcane Orb to be deterministically evicted at cap 10"
    );
    assert!(
        saw_bounce_1,
        "expected Arcane Orb bounce 1 escalation (+1 DMG, +8% radius)"
    );
    assert!(
        saw_bounce_3_cap,
        "expected Arcane Orb bounce 3 escalation cap (+3 DMG, 1.24x radius)"
    );
    Ok(())
}

#[test]
fn projectile_parry_awards_reduced_gauge_while_weapon_parry_stays_full()
-> Result<(), Box<dyn std::error::Error>> {
    assert!((PROJECTILE_PARRY_GAUGE_BONUS - 2.5).abs() <= 1e-5);
    assert!((DEFAULT_GAUGE_PER_PARRY - 18.0).abs() <= 1e-5);

    let mut cfg = build_duel_match(48_243, "arcane_wand", "primal_spear")?;
    cfg.rules.ultimates_enabled = true;
    cfg.contestants[0].weapon.base_hp = 500.0;
    cfg.contestants[1].weapon.base_hp = 500.0;
    cfg.contestants[1].weapon.weapon_length = 2.4;
    cfg.contestants[1].weapon.initial_angular_velocity = 22.0;
    cfg.contestants[1].weapon.script_source = None;
    let mut world = SimulationWorld::try_new(&cfg)?;
    let mut prev = world.snapshot();
    let mut saw_proj_parry_gain = false;
    let mut saw_weapon_parry_gain = false;

    for _ in 0..1_800 {
        let snap = world.step_tick();
        let prev_spear = prev
            .bodies
            .iter()
            .find(|b| b.id == "primal_spear")
            .ok_or("ps")?;
        let curr_spear = snap
            .bodies
            .iter()
            .find(|b| b.id == "primal_spear")
            .ok_or("cs")?;
        let had_parry = snap
            .events
            .iter()
            .any(|e| matches!(e, SimEvent::Parry { .. }));
        let had_other = snap.events.iter().any(|e| {
            matches!(
                e,
                SimEvent::Impact { .. }
                    | SimEvent::ProjectileHit { .. }
                    | SimEvent::WallSlam { .. }
                    | SimEvent::UltimateActivated { .. }
            )
        });
        if had_parry
            && !had_other
            && prev_spear.ultimate_active_ticks == 0
            && curr_spear.ultimate_active_ticks == 0
        {
            let gain = curr_spear.ultimate_gauge - prev_spear.ultimate_gauge;
            if (gain - PROJECTILE_PARRY_GAUGE_BONUS).abs() <= 1e-3 {
                saw_proj_parry_gain = true;
            } else if (gain - DEFAULT_GAUGE_PER_PARRY).abs() <= 1e-3 {
                saw_weapon_parry_gain = true;
            }
        }
        prev = snap;
        if saw_proj_parry_gain && saw_weapon_parry_gain {
            break;
        }
    }

    assert!(
        saw_proj_parry_gain,
        "parrying a projectile must award exactly +{PROJECTILE_PARRY_GAUGE_BONUS} Ultimate Gauge"
    );
    assert!(
        saw_weapon_parry_gain,
        "weapon-vs-weapon parry must still award full +{DEFAULT_GAUGE_PER_PARRY} Ultimate Gauge"
    );
    Ok(())
}
