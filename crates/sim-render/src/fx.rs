//! Deterministic per-frame visual FX state driven exclusively by `RenderSnapshot.events`.

use std::collections::{BTreeMap, VecDeque};
use std::f32::consts::{PI, TAU};

use sim_core::{FIXED_DT, RenderSnapshot, SimEvent};

/// Maximum historical weapon samples retained per runner for 2D arc slash trails.
pub const MAX_TRAIL_SAMPLES: usize = 7;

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

/// Expanding ring burst emitted on parries, impacts, and KO eliminations.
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
}

/// Visual style category for floating manga callouts.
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
    /// Text to display.
    pub text: String,
    /// World anchor `[x, y]` in meters.
    pub pos: [f32; 2],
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
const CALLOUT_MIN_SEPARATION_M: f32 = 0.75;

impl FxState {
    /// Advances all active FX by one 60 Hz tick and ingests new events from `snapshot`.
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    pub fn update(&mut self, snapshot: &RenderSnapshot) {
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
                    });
                    self.ko_banner = Some(String::from("KO!"));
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

    /// Deterministically nudges newly spawned callouts so concurrent `PARRY!` and `-DMG` labels
    /// never stack directly on top of each other.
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

        let offsets: [[f32; 2]; 7] = [
            [0.0, 0.0],
            [0.0, 0.85],
            [0.95, 0.45],
            [-0.95, 0.45],
            [0.0, -0.85],
            [1.05, -0.45],
            [-1.05, -0.45],
        ];

        let mut chosen = base_pos;
        for offset in offsets {
            let candidate = [base_pos[0] + offset[0], base_pos[1] + offset[1]];
            let overlaps = self.callouts.iter().any(|existing| {
                (existing.pos[0] - candidate[0]).hypot(existing.pos[1] - candidate[1])
                    < CALLOUT_MIN_SEPARATION_M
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
            ttl,
            max_ttl: ttl,
            kind,
        });
    }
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
