//! Starter 8-Weapon Roster catalog and deterministic duel match builder.

use crate::error::SimError;
use crate::schema::{
    ArenaPreset, ContestantConfig, DEFAULT_GAUGE_PER_DAMAGE_TAKEN, DEFAULT_GAUGE_PER_IMPACT,
    DEFAULT_GAUGE_PER_PARRY, DEFAULT_ULTIMATE_DURATION_TICKS, DEMON_KATANA_SCRIPT,
    DRAGON_GREATSWORD_SCRIPT, FighterRole, MatchConfig, MatchRules, PassiveSkillSpec,
    PhysicsProfile, SCHEMA_VERSION, UltimateSkillSpec, WeaponArchetype, WeaponConfig,
    arena_for_preset,
};

/// Starter Rhai script for the Colosseum Gladius (`ChargeParry` archetype).
pub const COLOSSEUM_GLADIUS_SCRIPT: &str = "\
fn on_weapon_impact(ctx) {
    let s = ctx.stacks();
    let sf = ctx.stacks_f();
    let burst = sf * 6.5;
    if burst > 19.5 {
        burst = 19.5;
    }
    ctx.heal(1.5);
    ctx.add_damage(1.8);
    ctx.add_hitstop(1);
    if s <= 0 {
        return;
    }
    ctx.deal_bonus_damage(burst);
    ctx.add_stacks(-s);
}

fn on_parry(ctx) {
    let s = ctx.stacks();
    let inc = 0;
    if s < 3 {
        inc = 1;
    }
    ctx.add_stacks(inc);
    ctx.add_move_impulse(3.5);
    ctx.add_hitstop(1);
}

fn on_ultimate(ctx) {
    ctx.heal(6.0);
    ctx.set_damage_reduction(0.15);
    ctx.add_damage(8.5);
    ctx.add_move_impulse(10.0);
    ctx.add_hitstop(2);
}

fn on_ultimate_end(ctx) {
    ctx.set_damage_reduction(0.0);
    ctx.add_damage(-8.5);
}
";

/// Starter Rhai script for the Executioner Axe (`BattleAxe` archetype).
pub const EXECUTIONER_AXE_SCRIPT: &str = "\
fn on_weapon_impact(ctx) {
    ctx.add_damage(2.0);
    ctx.add_hitstop(1);
    let hp_ratio = ctx.target_hp_ratio();
    let ult = ctx.is_ultimate_active();
    let red = hp_ratio < 0.30;
    if ult {
        red = hp_ratio <= 0.40;
    }
    let bonus = 0.0;
    if red {
        bonus = 14.0;
    } else if hp_ratio <= 0.50 {
        bonus = 6.5;
    }
    if bonus <= 0.0 {
        return;
    }
    ctx.deal_bonus_damage(bonus);
    ctx.add_stacks(1);
    ctx.add_hitstop(2);
}

fn on_parry(ctx) {
    ctx.add_hitstop(1);
}

fn on_ultimate(ctx) {
    ctx.add_move_impulse(17.0);
    ctx.add_damage(9.0);
    ctx.add_spin_speed(2.0);
    ctx.add_hitstop(3);
}

fn on_ultimate_end(ctx) {
    ctx.add_damage(-9.0);
    ctx.add_spin_speed(-2.0);
}
";

/// Starter Rhai script for the Primal Spear (`Spear` archetype).
pub const PRIMAL_SPEAR_SCRIPT: &str = "\
fn on_weapon_impact(ctx) {
    ctx.add_weapon_scale(0.07, 1.70);
    ctx.add_damage(1.0);
    ctx.add_stacks(1);
    ctx.add_hitstop(1);
    let frac = ctx.hit_blade_fraction();
    if frac < 0.60 {
        return;
    }
    ctx.deal_bonus_damage(2.5);
    ctx.add_hitstop(1);
}

fn on_parry(ctx) {
    ctx.add_weapon_scale(0.02, 1.70);
}

fn on_ultimate(ctx) {
    ctx.add_weapon_scale(0.45, 2.15);
    ctx.add_move_impulse(20.0);
    ctx.add_damage(4.0);
    ctx.add_hitstop(2);
}

fn on_ultimate_end(ctx) {
    ctx.add_weapon_scale(-0.45);
    ctx.add_damage(-4.0);
}
";

/// Starter Rhai script for the Aegis Shield (`Shield` archetype).
pub const AEGIS_SHIELD_SCRIPT: &str = "\
fn on_weapon_impact(ctx) {
    ctx.apply_knockback(9.0);
    ctx.prime_wall_slam(24);
    ctx.add_hitstop(1);
}

fn on_parry(ctx) {
    let sf = ctx.stacks_f();
    let thorns = 3.0 + 0.35 * sf;
    if thorns > 6.0 {
        thorns = 6.0;
    }
    let ult = ctx.is_ultimate_active();
    if ult {
        thorns *= 1.5;
    }
    ctx.deal_bonus_damage(thorns);
    ctx.add_stacks(1);
    ctx.add_hitstop(1);
}

fn on_ultimate(ctx) {
    ctx.add_weapon_scale(0.60, 2.10);
    ctx.add_damage(5.0);
    ctx.set_body_thorns(2.5);
    ctx.add_hitstop(2);
}

fn on_ultimate_end(ctx) {
    ctx.add_weapon_scale(-0.60);
    ctx.add_damage(-5.0);
    ctx.set_body_thorns(0.0);
}
";

/// Starter Rhai script for the Titan Bow (`Bow` ranged archetype).
pub const TITAN_BOW_SCRIPT: &str = "\
fn on_tick(ctx) {
    let t = ctx.tick();
    if t == 0 {
        return;
    }
    let ult = ctx.is_ultimate_active();
    let r_ult = t % 45;
    let r_base = t % 58;
    let fire_ult = ult && r_ult == 0;
    let fire_base = !ult && r_base == 0;
    if !fire_ult && !fire_base {
        return;
    }
    let spd = 19.5;
    let dmg = 4.0;
    let ttl = 110;
    let bounces = 0;
    if fire_ult {
        spd = 21.5;
        dmg = 4.2;
        ttl = 115;
        bounces = 1;
    }
    ctx.spawn_projectile(\"arrow\", spd, dmg, 0.22, ttl, bounces);
    if !fire_ult {
        return;
    }
    ctx.spawn_projectile(\"arrow\", spd, dmg, 0.22, ttl, bounces);
}

fn on_parry(ctx) {
    ctx.spawn_projectile(\"arrow\", 21.0, 3.8, 0.20, 95, 0);
    ctx.add_move_impulse(-4.5);
}

fn on_projectile_hit(ctx) {
    ctx.add_projectile_damage(0.25, 2.0);
    ctx.add_stacks(1);
}

fn on_ultimate(ctx) {
    ctx.spawn_projectile(\"arrow\", 22.0, 4.2, 0.24, 120, 1);
    ctx.spawn_projectile(\"arrow\", 22.0, 4.2, 0.24, 120, 1);
    ctx.spawn_projectile(\"arrow\", 22.0, 4.2, 0.24, 120, 1);
    ctx.add_hitstop(2);
}
";

/// Starter Rhai script for the Arcane Wand (`Wand` ranged archetype).
pub const ARCANE_WAND_SCRIPT: &str = "\
fn on_tick(ctx) {
    let t = ctx.tick();
    if t == 0 {
        return;
    }
    let ult = ctx.is_ultimate_active();
    let r_ult = t % 55;
    let r_base = t % 60;
    let fire_ult = ult && r_ult == 0;
    if !fire_ult && r_base != 0 {
        return;
    }
    let spd = 14.0;
    let ttl = 180;
    let bounces = 3;
    if fire_ult {
        spd = 15.0;
        ttl = 200;
        bounces = 4;
    }
    ctx.spawn_projectile(\"arcane_orb\", spd, 4.9, 0.28, ttl, bounces);
    ctx.add_stacks(1);
    if !fire_ult {
        return;
    }
    ctx.spawn_projectile(\"arcane_orb\", spd, 4.9, 0.28, ttl, bounces);
    ctx.add_stacks(1);
}

fn on_parry(ctx) {
    ctx.spawn_projectile(\"arcane_orb\", 14.5, 4.6, 0.26, 150, 2);
    ctx.add_stacks(1);
}

fn on_ultimate(ctx) {
    ctx.spawn_projectile(\"arcane_orb\", 15.5, 5.6, 0.30, 220, 4);
    ctx.spawn_projectile(\"arcane_orb\", 15.5, 5.6, 0.30, 220, 4);
    ctx.spawn_projectile(\"arcane_orb\", 15.5, 5.6, 0.30, 220, 4);
    ctx.spawn_projectile(\"arcane_orb\", 15.5, 5.6, 0.30, 220, 4);
    ctx.add_stacks(4);
    ctx.add_hitstop(2);
}
";

/// Returns the deterministic canonical Starter 8-Weapon Roster (`6` Melee + `2` Ranged).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn starter_weapon_catalog() -> Vec<WeaponConfig> {
    vec![
        WeaponConfig {
            schema_version: SCHEMA_VERSION,
            id: "demon_katana".to_owned(),
            display_name: "Demon Katana".to_owned(),
            archetype: WeaponArchetype::RapidSlash,
            base_hp: 195.0,
            body_radius: 0.55,
            body_mass: 2.1,
            restitution: 0.85,
            weapon_length: 1.6,
            weapon_thickness: 0.16,
            weapon_mass: 1.3,
            base_damage: 9.0,
            initial_angular_velocity: -12.5,
            color_hex: "#3D4F63".to_owned(),
            script_path: None,
            script_source: Some(DEMON_KATANA_SCRIPT.to_owned()),
            passive: Some(PassiveSkillSpec {
                name: "Blood Frenzy".to_owned(),
                hud_tag: Some("SPIN".to_owned()),
            }),
            ultimate: Some(UltimateSkillSpec {
                name: "Phantom Flurry".to_owned(),
                hud_label: Some("DASH + TURBO SPIN".to_owned()),
                duration_ticks: DEFAULT_ULTIMATE_DURATION_TICKS,
                gauge_per_parry: DEFAULT_GAUGE_PER_PARRY,
                gauge_per_impact: DEFAULT_GAUGE_PER_IMPACT,
                gauge_per_damage_taken: DEFAULT_GAUGE_PER_DAMAGE_TAKEN,
            }),
        },
        WeaponConfig {
            schema_version: SCHEMA_VERSION,
            id: "dragon_slayer".to_owned(),
            display_name: "Dragon Slayer".to_owned(),
            archetype: WeaponArchetype::HeavyCrush,
            base_hp: 210.0,
            body_radius: 0.65,
            body_mass: 4.8,
            restitution: 0.65,
            weapon_length: 1.8,
            weapon_thickness: 0.28,
            weapon_mass: 3.2,
            base_damage: 14.0,
            initial_angular_velocity: 5.5,
            color_hex: "#9E3B2E".to_owned(),
            script_path: None,
            script_source: Some(DRAGON_GREATSWORD_SCRIPT.to_owned()),
            passive: Some(PassiveSkillSpec {
                name: "Crushing Momentum".to_owned(),
                hud_tag: Some("DMG".to_owned()),
            }),
            ultimate: Some(UltimateSkillSpec {
                name: "Colossus Cleave".to_owned(),
                hud_label: Some("GIANT +8 DMG".to_owned()),
                duration_ticks: DEFAULT_ULTIMATE_DURATION_TICKS,
                gauge_per_parry: DEFAULT_GAUGE_PER_PARRY,
                gauge_per_impact: DEFAULT_GAUGE_PER_IMPACT,
                gauge_per_damage_taken: DEFAULT_GAUGE_PER_DAMAGE_TAKEN,
            }),
        },
        WeaponConfig {
            schema_version: SCHEMA_VERSION,
            id: "colosseum_gladius".to_owned(),
            display_name: "Colosseum Gladius".to_owned(),
            archetype: WeaponArchetype::ChargeParry,
            base_hp: 168.0,
            body_radius: 0.58,
            body_mass: 2.8,
            restitution: 0.78,
            weapon_length: 1.52,
            weapon_thickness: 0.20,
            weapon_mass: 1.8,
            base_damage: 12.5,
            initial_angular_velocity: 9.6,
            color_hex: "#C48A3E".to_owned(),
            script_path: None,
            script_source: Some(COLOSSEUM_GLADIUS_SCRIPT.to_owned()),
            passive: Some(PassiveSkillSpec {
                name: "Parry Riposte".to_owned(),
                hud_tag: Some("RIPOSTE".to_owned()),
            }),
            ultimate: Some(UltimateSkillSpec {
                name: "Roar of the Colosseum".to_owned(),
                hud_label: Some("HEAL + GRIT".to_owned()),
                duration_ticks: DEFAULT_ULTIMATE_DURATION_TICKS,
                gauge_per_parry: DEFAULT_GAUGE_PER_PARRY,
                gauge_per_impact: DEFAULT_GAUGE_PER_IMPACT,
                gauge_per_damage_taken: DEFAULT_GAUGE_PER_DAMAGE_TAKEN,
            }),
        },
        WeaponConfig {
            schema_version: SCHEMA_VERSION,
            id: "executioner_axe".to_owned(),
            display_name: "Executioner Axe".to_owned(),
            archetype: WeaponArchetype::BattleAxe,
            base_hp: 208.0,
            body_radius: 0.63,
            body_mass: 4.2,
            restitution: 0.68,
            weapon_length: 1.75,
            weapon_thickness: 0.34,
            weapon_mass: 3.0,
            base_damage: 15.0,
            initial_angular_velocity: 7.4,
            color_hex: "#C25B3E".to_owned(),
            script_path: None,
            script_source: Some(EXECUTIONER_AXE_SCRIPT.to_owned()),
            passive: Some(PassiveSkillSpec {
                name: "Execute".to_owned(),
                hud_tag: Some("EXEC".to_owned()),
            }),
            ultimate: Some(UltimateSkillSpec {
                name: "Guillotine Swing".to_owned(),
                hud_label: Some("DASH + EXECUTE".to_owned()),
                duration_ticks: DEFAULT_ULTIMATE_DURATION_TICKS,
                gauge_per_parry: DEFAULT_GAUGE_PER_PARRY,
                gauge_per_impact: DEFAULT_GAUGE_PER_IMPACT,
                gauge_per_damage_taken: DEFAULT_GAUGE_PER_DAMAGE_TAKEN,
            }),
        },
        WeaponConfig {
            schema_version: SCHEMA_VERSION,
            id: "primal_spear".to_owned(),
            display_name: "Primal Spear".to_owned(),
            archetype: WeaponArchetype::Spear,
            base_hp: 198.0,
            body_radius: 0.56,
            body_mass: 2.5,
            restitution: 0.78,
            weapon_length: 1.95,
            weapon_thickness: 0.15,
            weapon_mass: 1.7,
            base_damage: 10.0,
            initial_angular_velocity: 8.8,
            color_hex: "#5E9E6E".to_owned(),
            script_path: None,
            script_source: Some(PRIMAL_SPEAR_SCRIPT.to_owned()),
            passive: Some(PassiveSkillSpec {
                name: "Long Reach".to_owned(),
                hud_tag: Some("REACH".to_owned()),
            }),
            ultimate: Some(UltimateSkillSpec {
                name: "Impale Charge".to_owned(),
                hud_label: Some("LONG REACH + DASH".to_owned()),
                duration_ticks: DEFAULT_ULTIMATE_DURATION_TICKS,
                gauge_per_parry: DEFAULT_GAUGE_PER_PARRY,
                gauge_per_impact: DEFAULT_GAUGE_PER_IMPACT,
                gauge_per_damage_taken: DEFAULT_GAUGE_PER_DAMAGE_TAKEN,
            }),
        },
        WeaponConfig {
            schema_version: SCHEMA_VERSION,
            id: "aegis_shield".to_owned(),
            display_name: "Aegis Shield".to_owned(),
            archetype: WeaponArchetype::Shield,
            base_hp: 212.0,
            body_radius: 0.66,
            body_mass: 5.2,
            restitution: 0.72,
            weapon_length: 1.30,
            weapon_thickness: 0.42,
            weapon_mass: 3.4,
            base_damage: 8.5,
            initial_angular_velocity: -7.5,
            color_hex: "#7A8491".to_owned(),
            script_path: None,
            script_source: Some(AEGIS_SHIELD_SCRIPT.to_owned()),
            passive: Some(PassiveSkillSpec {
                name: "Titan Bulwark".to_owned(),
                hud_tag: Some("SLAM".to_owned()),
            }),
            ultimate: Some(UltimateSkillSpec {
                name: "Aegis Bastion".to_owned(),
                hud_label: Some("GIANT WALL + THORNS".to_owned()),
                duration_ticks: DEFAULT_ULTIMATE_DURATION_TICKS,
                gauge_per_parry: DEFAULT_GAUGE_PER_PARRY,
                gauge_per_impact: DEFAULT_GAUGE_PER_IMPACT,
                gauge_per_damage_taken: DEFAULT_GAUGE_PER_DAMAGE_TAKEN,
            }),
        },
        WeaponConfig {
            schema_version: SCHEMA_VERSION,
            id: "titan_bow".to_owned(),
            display_name: "Titan Bow".to_owned(),
            archetype: WeaponArchetype::Bow,
            base_hp: 182.0,
            body_radius: 0.54,
            body_mass: 2.0,
            restitution: 0.88,
            weapon_length: 1.15,
            weapon_thickness: 0.24,
            weapon_mass: 1.2,
            base_damage: 6.0,
            initial_angular_velocity: 7.5,
            color_hex: "#4A7C6F".to_owned(),
            script_path: None,
            script_source: Some(TITAN_BOW_SCRIPT.to_owned()),
            passive: Some(PassiveSkillSpec {
                name: "Hunter Shot".to_owned(),
                hud_tag: Some("ARROW".to_owned()),
            }),
            ultimate: Some(UltimateSkillSpec {
                name: "Arrow Volley".to_owned(),
                hud_label: Some("RICOCHET VOLLEY".to_owned()),
                duration_ticks: DEFAULT_ULTIMATE_DURATION_TICKS,
                gauge_per_parry: DEFAULT_GAUGE_PER_PARRY,
                gauge_per_impact: DEFAULT_GAUGE_PER_IMPACT,
                gauge_per_damage_taken: DEFAULT_GAUGE_PER_DAMAGE_TAKEN,
            }),
        },
        WeaponConfig {
            schema_version: SCHEMA_VERSION,
            id: "arcane_wand".to_owned(),
            display_name: "Arcane Wand".to_owned(),
            archetype: WeaponArchetype::Wand,
            base_hp: 186.0,
            body_radius: 0.53,
            body_mass: 1.9,
            restitution: 0.88,
            weapon_length: 1.25,
            weapon_thickness: 0.16,
            weapon_mass: 1.0,
            base_damage: 6.0,
            initial_angular_velocity: -8.0,
            color_hex: "#86628E".to_owned(),
            script_path: None,
            script_source: Some(ARCANE_WAND_SCRIPT.to_owned()),
            passive: Some(PassiveSkillSpec {
                name: "Ricochet Orb".to_owned(),
                hud_tag: Some("ORB".to_owned()),
            }),
            ultimate: Some(UltimateSkillSpec {
                name: "Arcane Barrage".to_owned(),
                hud_label: Some("RICOCHET ORBS".to_owned()),
                duration_ticks: DEFAULT_ULTIMATE_DURATION_TICKS,
                gauge_per_parry: DEFAULT_GAUGE_PER_PARRY,
                gauge_per_impact: DEFAULT_GAUGE_PER_IMPACT,
                gauge_per_damage_taken: DEFAULT_GAUGE_PER_DAMAGE_TAKEN,
            }),
        },
    ]
}

/// Builds a ready-to-run Colosseum duel [`MatchConfig`] pairing `left_weapon_id` (west spawn, `x < 0`)
/// against `right_weapon_id` (east spawn, `x > 0`).
///
/// Mirror matchups (`left_weapon_id == right_weapon_id`) receive distinct `_left` / `_right`
/// contestant identifiers automatically.
///
/// # Errors
/// Returns [`SimError::UnknownWeaponId`] if either weapon ID is not present in
/// [`starter_weapon_catalog`].
pub fn build_duel_match(
    seed: u64,
    left_weapon_id: &str,
    right_weapon_id: &str,
) -> Result<MatchConfig, SimError> {
    build_duel_match_with_arena(
        seed,
        left_weapon_id,
        right_weapon_id,
        ArenaPreset::default(),
    )
}

/// Builds a 1v1 deterministic [`MatchConfig`] for two starter weapons on an explicit [`ArenaPreset`].
///
/// # Errors
/// Returns [`SimError::UnknownWeaponId`] if either weapon ID is not present in
/// [`starter_weapon_catalog`].
pub fn build_duel_match_with_arena(
    seed: u64,
    left_weapon_id: &str,
    right_weapon_id: &str,
    arena_preset: ArenaPreset,
) -> Result<MatchConfig, SimError> {
    let catalog = starter_weapon_catalog();
    let available = catalog
        .iter()
        .map(|w| w.id.as_str())
        .collect::<Vec<_>>()
        .join(", ");

    let left_weapon = catalog
        .iter()
        .find(|w| w.id == left_weapon_id)
        .cloned()
        .ok_or_else(|| SimError::UnknownWeaponId {
            id: left_weapon_id.to_owned(),
            available: available.clone(),
        })?;
    let mut right_weapon = catalog
        .iter()
        .find(|w| w.id == right_weapon_id)
        .cloned()
        .ok_or_else(|| SimError::UnknownWeaponId {
            id: right_weapon_id.to_owned(),
            available,
        })?;

    // Ensure opposing initial spin direction on mirror matchups so clashes stay lively.
    if left_weapon_id == right_weapon_id {
        right_weapon.initial_angular_velocity = -left_weapon.initial_angular_velocity;
    }

    let (left_id, right_id) = if left_weapon_id == right_weapon_id {
        (
            format!("{left_weapon_id}_left"),
            format!("{right_weapon_id}_right"),
        )
    } else {
        (left_weapon.id.clone(), right_weapon.id.clone())
    };

    let both_melee = !left_weapon.archetype.is_ranged() && !right_weapon.archetype.is_ranged();
    let arena = arena_for_preset(arena_preset, both_melee);

    Ok(MatchConfig {
        schema_version: SCHEMA_VERSION,
        seed,
        max_duration_secs: 90.0,
        arena,
        contestants: vec![
            ContestantConfig {
                id: left_id,
                spawn_node_id: "spawn_west".to_owned(),
                weapon: left_weapon,
                ultimate_override: None,
                team_id: None,
                role: FighterRole::Normal,
                overrides: None,
            },
            ContestantConfig {
                id: right_id,
                spawn_node_id: "spawn_east".to_owned(),
                weapon: right_weapon,
                ultimate_override: None,
                team_id: None,
                role: FighterRole::Normal,
                overrides: None,
            },
        ],
        rules: MatchRules::default(),
        physics: PhysicsProfile::default(),
    })
}
