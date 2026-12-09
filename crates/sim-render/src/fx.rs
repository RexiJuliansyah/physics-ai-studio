//! Deterministic per-frame visual FX state driven exclusively by `RenderSnapshot.events`.

use std::collections::BTreeMap;
use std::f32::consts::TAU;

use sim_core::{FIXED_DT, RenderSnapshot, SimEvent};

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

/// Floating manga-style callout banner (`PARRY!`, `KO!`).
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
    /// Whether this is a high-priority KO callout.
    pub is_ko: bool,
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
    /// Remaining hit-flash ticks keyed by contestant ID (`BTreeMap` for determinism).
    pub hit_flash_by_runner: BTreeMap<String, u16>,
    /// Current decaying camera shake intensity (`0.0..=1.0`).
    pub shake_intensity: f32,
    /// Persistent KO banner text once a match finishes.
    pub ko_banner: Option<String>,
}

const MAX_CRACKS: usize = 48;
const MAX_PARTICLES: usize = 320;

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
                    self.callouts.push(Callout {
                        text: String::from("PARRY!"),
                        pos: [position[0], position[1] + 0.85],
                        ttl: 26,
                        max_ttl: 26,
                        is_ko: false,
                    });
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
}
