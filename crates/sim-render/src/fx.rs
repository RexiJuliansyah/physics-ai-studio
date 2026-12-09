//! Deterministic per-frame visual FX state driven exclusively by `RenderSnapshot.events`.

use std::collections::{BTreeMap, VecDeque};
use std::f32::consts::{PI, TAU};

use sim_core::{ContestantConfig, FIXED_DT, ProjectileKind, RenderSnapshot, SimEvent};

use crate::palette::{LinearColor, PRIMARY, parse_hex_or};

/// Maximum historical weapon samples retained per runner for 2D arc slash trails.
pub const MAX_TRAIL_SAMPLES: usize = 7;
/// Maximum historical positions retained per active projectile for short non-neon trails.
pub const MAX_PROJECTILE_TRAIL_SAMPLES: usize = 5;

/// Per-runner tick-0 baseline and live weapon spin speed tracked deterministically for HUD readouts.
#[derive(Debug, Clone, Copy)]
pub struct RunnerHudBaseline {
    /// Initial weapon damage observed at first snapshot.
    pub initial_damage: f32,
    /// Initial weapon length scale observed at first snapshot.
    pub initial_weapon_scale: f32,
    /// Initial measured weapon spin speed in rad/s (captured once movement begins).
    pub initial_spin_speed: Option<f32>,
    /// Latest measured weapon spin speed in rad/s (derived from `weapon_angle` delta).
    pub live_spin_speed: Option<f32>,
    /// Previous tick's weapon angle for exact `delta / FIXED_DT` spin measurement.
    prev_weapon_angle: f32,
}

/// Recorded weapon pose from a single 60 Hz simulation tick used to build 2D arc slash trails.
#[derive(Debug, Clone, Copy)]
pub struct WeaponTrailSample {
    /// Runner body center `[x, y]` in world meters.
    pub position: [f32; 2],
    /// Weapon blade angle in radians.
    pub weapon_angle: f32,
    /// Active blade scale factor at this tick.
    pub weapon_scale: f32,
}

/// Visual category of a transient particle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParticleKind {
    /// Golden parry clash spark (`#F2B84B` / `#D99B4E`).
    ParrySpark,
    /// Heavy weapon impact flash & stone chip (`#C25B3E` / `#F2B84B`).
    ImpactChip,
    /// Warm wall-bounce dust puff (`#EFE9DC`).
    DustPuff,
    /// Iron hazard spark (`#7B818A` / `#C25B3E`).
    IronSpark,
}

/// Single deterministic visual particle in world meters.
#[derive(Debug, Clone, Copy)]
pub struct Particle {
    /// Current world position `[x, y]` in meters.
    pub pos: [f32; 2],
    /// Current velocity `[vx, vy]` in meters/second.
    pub vel: [f32; 2],
    /// Visual radius in meters.
    pub radius: f32,
    /// Remaining lifetime in ticks.
    pub ttl: u16,
    /// Initial lifetime in ticks (for alpha fade).
    pub max_ttl: u16,
    /// Particle appearance kind.
    pub kind: ParticleKind,
}

/// Persistent crack decal etched onto the stone floor after heavy impacts.
#[derive(Debug, Clone, Copy)]
pub struct FloorCrack {
    /// World center `[x, y]` in meters.
    pub pos: [f32; 2],
    /// Base orientation angle in radians.
    pub angle: f32,
    /// Crack radial scale in meters.
    pub scale: f32,
}

/// Expanding ring burst emitted on parries, impacts, ultimates, and KO eliminations.
#[derive(Debug, Clone, Copy)]
pub struct ShockRing {
    /// World center `[x, y]` in meters.
    pub pos: [f32; 2],
    /// Current radius in meters.
    pub radius: f32,
    /// Expansion speed in meters/second.
    pub expand_speed: f32,
    /// Remaining lifetime in ticks.
    pub ttl: u16,
    /// Initial lifetime in ticks.
    pub max_ttl: u16,
    /// Whether this ring is a golden parry/KO highlight or terracotta impact.
    pub is_gold: bool,
    /// Optional contestant accent color override (used for ultimate activation outer shock rings).
    pub accent_color: Option<LinearColor>,
}

/// Visual style category for floating manga callouts (`PARRY!`, `-18`, `KO!`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalloutKind {
    /// Golden metallic clash banner (`PARRY!`).
    Parry,
    /// Floating damage number (`-18`).
    Damage,
    /// High-priority knockout callout (`KO!`).
    Ko,
}

/// Floating manga-style callout banner (`PARRY!`, `-18`, `KO!`).
#[derive(Debug, Clone)]
pub struct Callout {
    /// Primary text to display.
    pub text: String,
    /// World anchor `[x, y]` in meters (center of the callout bounding box).
    pub pos: [f32; 2],
    /// Deterministic world-meter bounding-box half-extents `[half_w, half_h]` for anti-overlap.
    pub half_extents_m: [f32; 2],
    /// Remaining lifetime in ticks.
    pub ttl: u16,
    /// Initial lifetime in ticks.
    pub max_ttl: u16,
    /// Visual style category.
    pub kind: CalloutKind,
}

/// Complete deterministic FX state updated once per rendered simulation tick.
#[derive(Debug, Default)]
pub struct FxState {
    /// Active transient particles.
    pub particles: Vec<Particle>,
    /// Persistent floor crack decals (capped for bounded GPU cost).
    pub cracks: Vec<FloorCrack>,
    /// Active shockwave rings.
    pub rings: Vec<ShockRing>,
    /// Active floating manga callouts.
    pub callouts: Vec<Callout>,
    /// Per-runner historical weapon poses for semi-transparent 2D arc slash trails (`BTreeMap` for determinism).
    pub weapon_trails: BTreeMap<String, VecDeque<WeaponTrailSample>>,
    /// Per-projectile historical positions for short flat 2D trails (`BTreeMap` for determinism).
    pub projectile_trails: BTreeMap<u64, VecDeque<[f32; 2]>>,
    /// Per-runner initial baselines and live weapon spin speed (`BTreeMap` for determinism).
    pub runner_baselines: BTreeMap<String, RunnerHudBaseline>,
    /// Remaining hit-flash ticks keyed by contestant ID (`BTreeMap` for determinism).
    pub hit_flash_by_runner: BTreeMap<String, u16>,
    /// Current decaying camera shake intensity (`0.0..=1.0`).
    pub shake_intensity: f32,
    /// Persistent KO banner text once a match finishes.
    pub ko_banner: Option<String>,
    /// Last `(tick, world_pos)` where a `PARRY!` callout spawned for spatial/temporal anti-spam.
    last_parry_callout: Option<(u64, [f32; 2])>,
}

const MAX_CRACKS: usize = 48;
const MAX_PARTICLES: usize = 320;
const MAX_CALLOUTS: usize = 8;
const PARRY_CALLOUT_COOLDOWN_TICKS: u64 = 8;
const PARRY_CALLOUT_COOLDOWN_RADIUS_M: f32 = 1.4;
const CALLOUT_BOX_MARGIN_M: f32 = 0.14;

/// Resolves the concise uppercase Ultimate HUD effect label for a contestant,
/// falling back cleanly to `ultimate.name` or `"ULTIMATE"` for legacy configs.
#[must_use]
pub fn resolve_ultimate_hud_label(cfg: Option<&ContestantConfig>) -> String {
    if let Some(ult) = cfg.and_then(|c| c.weapon.ultimate.as_ref()) {
        if let Some(label) = ult.hud_label.as_deref() {
            let trimmed = label.trim();
            if !trimmed.is_empty() {
                return trimmed.to_ascii_uppercase();
            }
        }
        let name = ult.name.trim();
        if !name.is_empty() {
            return name.to_ascii_uppercase();
        }
    }
    String::from("ULTIMATE")
}

/// Resolves the two-line Ultimate banner copy: `(skill headline, effect sub-line)`.
///
/// Row 1 is always the uppercase Ultimate name with exactly one trailing `!`; Row 2 is the
/// concise mechanical `hud_label`, falling back to `"SIGNATURE SKILL"` when a legacy preset
/// has no distinct effect label.
#[must_use]
pub fn format_ultimate_banner_lines(cfg: Option<&ContestantConfig>) -> (String, String) {
    let effect = resolve_ultimate_hud_label(cfg);
    let mut headline = cfg
        .and_then(|c| c.weapon.ultimate.as_ref())
        .map(|ult| ult.name.trim().to_ascii_uppercase())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| String::from("ULTIMATE"));
    if !headline.ends_with('!') {
        headline.push('!');
    }
    let headline_stem = headline.trim_end_matches('!');
    let effect = if effect == headline || effect == headline_stem {
        String::from("SIGNATURE SKILL")
    } else {
        effect
    };
    (headline, effect)
}

/// Formats the Ultimate strip text shown beneath a fighter's HUD card:
/// - Active: `"<ULTIMATE NAME>! - <EFFECT LABEL>"` (e.g., `"PHANTOM FLURRY! - DASH + TURBO SPIN"`).
/// - Charging / Ready: concise `<EFFECT LABEL>` (e.g., `"DASH + TURBO SPIN"`).
#[must_use]
pub fn format_ultimate_strip_text(cfg: Option<&ContestantConfig>, is_active: bool) -> String {
    let effect_label = resolve_ultimate_hud_label(cfg);
    if !is_active {
        return effect_label;
    }
    if let Some(ult) = cfg.and_then(|c| c.weapon.ultimate.as_ref()) {
        let name = ult.name.trim().to_ascii_uppercase();
        if !name.is_empty() && name != effect_label {
            return format!("{name}! - {effect_label}");
        }
    }
    format!("ULTIMATE! - {effect_label}")
}

impl FxState {
    /// Advances all active FX by one 60 Hz tick without contestant color metadata (fallback mode).
    pub fn update(&mut self, snapshot: &RenderSnapshot) {
        self.update_with_contestants(snapshot, &[]);
    }

    /// Advances all active FX by one 60 Hz tick, tagging ultimate callouts and shock rings
    /// with each contestant's accent color and concise effect sub-line.
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    pub fn update_with_contestants(
        &mut self,
        snapshot: &RenderSnapshot,
        contestants: &[ContestantConfig],
    ) {
        // Decay existing particles.
        for p in &mut self.particles {
            p.pos[0] += p.vel[0] * FIXED_DT;
            p.pos[1] += p.vel[1] * FIXED_DT;
            p.vel[0] *= 0.90;
            p.vel[1] *= 0.90;
            p.ttl = p.ttl.saturating_sub(1);
        }
        self.particles.retain(|p| p.ttl > 0);

        // Decay shock rings.
        for ring in &mut self.rings {
            ring.radius += ring.expand_speed * FIXED_DT;
            ring.ttl = ring.ttl.saturating_sub(1);
        }
        self.rings.retain(|r| r.ttl > 0);

        // Decay callouts.
        for callout in &mut self.callouts {
            callout.pos[1] += 0.9 * FIXED_DT;
            callout.ttl = callout.ttl.saturating_sub(1);
        }
        self.callouts.retain(|c| c.ttl > 0);

        // Decay per-runner hit flashes.
        for ticks in self.hit_flash_by_runner.values_mut() {
            *ticks = ticks.saturating_sub(1);
        }
        self.hit_flash_by_runner.retain(|_, ticks| *ticks > 0);

        // Decay camera shake smoothly.
        self.shake_intensity = (self.shake_intensity * 0.84).max(0.0);
        if self.shake_intensity < 0.01 {
            self.shake_intensity = 0.0;
        }

        // Record weapon arc slash trail samples and HUD passive baselines deterministically.
        for body in &snapshot.bodies {
            let parried_this_tick = snapshot.events.iter().any(|ev| {
                matches!(
                    ev,
                    SimEvent::Parry {
                        first_id,
                        second_id,
                        ..
                    } if first_id == &body.id || second_id == &body.id
                )
            });

            if let Some(baseline) = self.runner_baselines.get_mut(&body.id) {
                if !body.eliminated && snapshot.hit_stop_ticks == 0 && !parried_this_tick {
                    let delta =
                        shortest_arc_delta(baseline.prev_weapon_angle, body.weapon_angle).abs();
                    if delta > 1e-4 {
                        let measured_spin = delta / FIXED_DT;
                        if baseline.initial_spin_speed.is_none() {
                            baseline.initial_spin_speed = Some(measured_spin);
                        }
                        baseline.live_spin_speed = Some(measured_spin);
                    }
                }
                baseline.prev_weapon_angle = body.weapon_angle;
            } else {
                self.runner_baselines.insert(
                    body.id.clone(),
                    RunnerHudBaseline {
                        initial_damage: body.current_damage,
                        initial_weapon_scale: body.weapon_scale.max(0.01),
                        initial_spin_speed: None,
                        live_spin_speed: None,
                        prev_weapon_angle: body.weapon_angle,
                    },
                );
            }

            if body.eliminated {
                self.weapon_trails.remove(&body.id);
                continue;
            }
            let trail = self.weapon_trails.entry(body.id.clone()).or_default();
            trail.push_back(WeaponTrailSample {
                position: body.position,
                weapon_angle: body.weapon_angle,
                weapon_scale: body.weapon_scale,
            });
            while trail.len() > MAX_TRAIL_SAMPLES {
                trail.pop_front();
            }
        }

        // Record short deterministic projectile trails and prune despawned projectile IDs.
        let mut active_proj_ids = std::collections::BTreeSet::new();
        for proj in &snapshot.projectiles {
            active_proj_ids.insert(proj.id);
            let trail = self.projectile_trails.entry(proj.id).or_default();
            trail.push_back([proj.x, proj.y]);
            while trail.len() > MAX_PROJECTILE_TRAIL_SAMPLES {
                trail.pop_front();
            }
        }
        self.projectile_trails
            .retain(|id, _| active_proj_ids.contains(id));

        // Ingest new discrete events deterministically.
        for (idx, event) in snapshot.events.iter().enumerate() {
            let seed_phase = (snapshot.tick as f32) * 0.71 + (idx as f32) * 1.37;
            match event {
                SimEvent::Parry { position, .. } => {
                    self.shake_intensity = self.shake_intensity.max(0.45);
                    self.spawn_burst(
                        *position,
                        10,
                        8.5,
                        0.14,
                        18,
                        ParticleKind::ParrySpark,
                        seed_phase,
                    );
                    self.rings.push(ShockRing {
                        pos: *position,
                        radius: 0.35,
                        expand_speed: 6.0,
                        ttl: 12,
                        max_ttl: 12,
                        is_gold: true,
                        accent_color: None,
                    });
                    let suppress_parry = self.last_parry_callout.is_some_and(|(tick, last_pos)| {
                        let dt = snapshot.tick.saturating_sub(tick);
                        let dist = (position[0] - last_pos[0]).hypot(position[1] - last_pos[1]);
                        dt < PARRY_CALLOUT_COOLDOWN_TICKS && dist < PARRY_CALLOUT_COOLDOWN_RADIUS_M
                    });
                    if !suppress_parry {
                        self.last_parry_callout = Some((snapshot.tick, *position));
                        self.push_callout_non_overlapping(
                            String::from("PARRY!"),
                            [position[0], position[1] + 0.85],
                            26,
                            CalloutKind::Parry,
                        );
                    }
                }
                SimEvent::Impact {
                    defender_id,
                    damage,
                    position,
                    ..
                } => {
                    let heavy = (*damage / 25.0).clamp(0.35, 0.90);
                    self.shake_intensity = self.shake_intensity.max(heavy);
                    self.hit_flash_by_runner.insert(defender_id.clone(), 8);
                    self.spawn_burst(
                        *position,
                        12,
                        9.5,
                        0.18,
                        22,
                        ParticleKind::ImpactChip,
                        seed_phase,
                    );
                    self.rings.push(ShockRing {
                        pos: *position,
                        radius: 0.3,
                        expand_speed: 5.5,
                        ttl: 10,
                        max_ttl: 10,
                        is_gold: false,
                        accent_color: None,
                    });
                    if self.cracks.len() < MAX_CRACKS {
                        self.cracks.push(FloorCrack {
                            pos: *position,
                            angle: seed_phase,
                            scale: (0.45 + heavy * 0.65).clamp(0.45, 1.15),
                        });
                    }
                    let dmg_display = damage.round().max(1.0);
                    self.push_callout_non_overlapping(
                        format!("-{dmg_display:.0}"),
                        [position[0], position[1] + 0.70],
                        24,
                        CalloutKind::Damage,
                    );
                }
                SimEvent::WallBounce {
                    position, speed, ..
                } => {
                    if *speed >= 2.0 {
                        self.spawn_burst(
                            *position,
                            6,
                            3.6,
                            0.24,
                            20,
                            ParticleKind::DustPuff,
                            seed_phase,
                        );
                    }
                }
                SimEvent::HazardHit {
                    runner_id,
                    position,
                    ..
                } => {
                    self.shake_intensity = self.shake_intensity.max(0.55);
                    self.hit_flash_by_runner.insert(runner_id.clone(), 6);
                    self.spawn_burst(
                        *position,
                        8,
                        7.5,
                        0.16,
                        16,
                        ParticleKind::IronSpark,
                        seed_phase,
                    );
                }
                SimEvent::Eliminated { position, .. } => {
                    self.shake_intensity = 1.0;
                    self.spawn_burst(
                        *position,
                        22,
                        11.5,
                        0.24,
                        38,
                        ParticleKind::ParrySpark,
                        seed_phase,
                    );
                    self.spawn_burst(
                        *position,
                        14,
                        6.0,
                        0.34,
                        36,
                        ParticleKind::DustPuff,
                        seed_phase + 0.5,
                    );
                    self.rings.push(ShockRing {
                        pos: *position,
                        radius: 0.5,
                        expand_speed: 9.5,
                        ttl: 24,
                        max_ttl: 24,
                        is_gold: true,
                        accent_color: None,
                    });
                    self.ko_banner = Some(String::from("KO!"));
                }
                SimEvent::UltimateActivated {
                    runner_id,
                    position,
                    ..
                } => {
                    // Non-text arena activation FX only (gold + contestant-accent shock rings & sparks);
                    // ultimate name/effect banner is displayed cleanly in the HUD card bottom strip.
                    let cfg = contestants.iter().find(|c| c.id == *runner_id);
                    let accent =
                        cfg.map_or(PRIMARY, |c| parse_hex_or(&c.weapon.color_hex, PRIMARY));

                    self.shake_intensity = self.shake_intensity.max(0.75);
                    self.spawn_burst(
                        *position,
                        16,
                        9.2,
                        0.17,
                        24,
                        ParticleKind::ParrySpark,
                        seed_phase,
                    );
                    self.rings.push(ShockRing {
                        pos: *position,
                        radius: 0.42,
                        expand_speed: 7.5,
                        ttl: 18,
                        max_ttl: 18,
                        is_gold: true,
                        accent_color: None,
                    });
                    self.rings.push(ShockRing {
                        pos: *position,
                        radius: 0.75,
                        expand_speed: 10.5,
                        ttl: 22,
                        max_ttl: 22,
                        is_gold: false,
                        accent_color: Some(accent),
                    });
                }
                SimEvent::UltimateEnded { position, .. } => {
                    self.spawn_burst(
                        *position,
                        6,
                        3.2,
                        0.20,
                        16,
                        ParticleKind::DustPuff,
                        seed_phase,
                    );
                }
                SimEvent::ProjectileSpawned {
                    projectile_kind,
                    position,
                    ..
                } => {
                    let kind = match projectile_kind {
                        ProjectileKind::Arrow => ParticleKind::DustPuff,
                        ProjectileKind::ArcaneOrb => ParticleKind::ParrySpark,
                    };
                    self.spawn_burst(*position, 4, 2.8, 0.11, 10, kind, seed_phase);
                }
                SimEvent::ProjectileHit {
                    target_id,
                    damage,
                    position,
                    ..
                } => {
                    self.shake_intensity = self.shake_intensity.max(0.32);
                    self.hit_flash_by_runner.insert(target_id.clone(), 6);
                    self.spawn_burst(
                        *position,
                        8,
                        7.2,
                        0.15,
                        16,
                        ParticleKind::ImpactChip,
                        seed_phase,
                    );
                    let dmg_display = damage.round().max(1.0);
                    self.push_callout_non_overlapping(
                        format!("-{dmg_display:.0}"),
                        [position[0], position[1] + 0.65],
                        22,
                        CalloutKind::Damage,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
    fn spawn_burst(
        &mut self,
        origin: [f32; 2],
        count: usize,
        speed: f32,
        radius: f32,
        ttl: u16,
        kind: ParticleKind,
        phase: f32,
    ) {
        let available = MAX_PARTICLES.saturating_sub(self.particles.len());
        let to_spawn = count.min(available);
        for i in 0..to_spawn {
            let frac = (i as f32) / (count.max(1) as f32);
            let angle = phase + frac * TAU;
            let spd_var = 0.65 + 0.55 * ((angle * 3.1).sin().abs());
            self.particles.push(Particle {
                pos: origin,
                vel: [angle.cos() * speed * spd_var, angle.sin() * speed * spd_var],
                radius,
                ttl,
                max_ttl: ttl,
                kind,
            });
        }
    }

    /// Deterministically separates newly spawned callouts using AABB bounding-box overlap checks
    /// so concurrent `PARRY!` and `-DMG` labels stack cleanly without overlapping.
    fn push_callout_non_overlapping(
        &mut self,
        text: String,
        base_pos: [f32; 2],
        ttl: u16,
        kind: CalloutKind,
    ) {
        if self.callouts.len() >= MAX_CALLOUTS {
            self.callouts.remove(0);
        }

        let half_extents_m = estimate_callout_half_extents(&text, kind);
        let step_y = (half_extents_m[1] * 2.15).max(0.95);
        let step_x = (half_extents_m[0] * 1.15).max(1.25);

        let offsets: [[f32; 2]; 11] = [
            [0.0, 0.0],
            [0.0, step_y],
            [0.0, -step_y],
            [0.0, step_y * 2.0],
            [0.0, -step_y * 2.0],
            [0.0, step_y * 3.0],
            [0.0, -step_y * 3.0],
            [step_x, step_y * 0.6],
            [-step_x, step_y * 0.6],
            [step_x, -step_y * 0.6],
            [-step_x, -step_y * 0.6],
        ];

        let mut chosen = base_pos;
        for offset in offsets {
            let candidate = [base_pos[0] + offset[0], base_pos[1] + offset[1]];
            let overlaps = self.callouts.iter().any(|existing| {
                aabb_overlaps(
                    existing.pos,
                    existing.half_extents_m,
                    candidate,
                    half_extents_m,
                )
            });
            if !overlaps {
                chosen = candidate;
                break;
            }
            chosen = candidate;
        }

        self.callouts.push(Callout {
            text,
            pos: chosen,
            half_extents_m,
            ttl,
            max_ttl: ttl,
            kind,
        });
    }
}

#[allow(clippy::cast_precision_loss)]
fn estimate_callout_half_extents(text: &str, kind: CalloutKind) -> [f32; 2] {
    let chars = text.chars().count() as f32;
    match kind {
        CalloutKind::Parry => [(chars * 0.15 + 0.25).clamp(1.1, 2.0), 0.44],
        CalloutKind::Damage => [(chars * 0.13 + 0.20).clamp(0.55, 1.3), 0.38],
        CalloutKind::Ko => [1.25, 0.58],
    }
}

fn aabb_overlaps(pos_a: [f32; 2], ext_a: [f32; 2], pos_b: [f32; 2], ext_b: [f32; 2]) -> bool {
    let dx = (pos_a[0] - pos_b[0]).abs();
    let dy = (pos_a[1] - pos_b[1]).abs();
    dx < (ext_a[0] + ext_b[0] + CALLOUT_BOX_MARGIN_M)
        && dy < (ext_a[1] + ext_b[1] + CALLOUT_BOX_MARGIN_M)
}

fn shortest_arc_delta(from_rad: f32, to_rad: f32) -> f32 {
    let mut diff = (to_rad - from_rad) % TAU;
    if diff > PI {
        diff -= TAU;
    } else if diff <= -PI {
        diff += TAU;
    }
    diff
}
