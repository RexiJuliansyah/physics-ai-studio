//! Immutable per-tick simulation snapshots, combat events, match statistics, and SHA-256 hashing.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::projectile::{ProjectileKind, ProjectileState};
use crate::schema::{FighterRole, UltimateMode};
use crate::signature::SignatureEffectSnapshot;

/// Immutable transform and combat snapshot of a single runner body at a simulation tick.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodySnapshot {
    /// Stable contestant identifier.
    pub id: String,
    /// Center position `[x, y]` in world meters.
    pub position: [f32; 2],
    /// Linear velocity `[vx, vy]` in meters/second.
    pub velocity: [f32; 2],
    /// Body rotation angle in radians.
    pub rotation_rad: f32,
    /// Weapon blade angle in radians.
    pub weapon_angle: f32,
    /// Body angular velocity in radians/second.
    pub angular_velocity: f32,
    /// Dynamic weapon blade length scale factor.
    pub weapon_scale: f32,
    /// Current effective weapon damage (including Rhai scaling).
    pub current_damage: f32,
    /// Current weapon stack counter.
    pub stacks: u32,
    /// Cumulative damage dealt by this contestant during the match.
    pub damage_dealt: f32,
    /// Cumulative parry count for this contestant during the match.
    pub parry_count: u32,
    /// Current health points.
    pub hp: f32,
    /// Maximum health points.
    pub max_hp: f32,
    /// Whether this contestant has been eliminated.
    pub eliminated: bool,
    /// Effective Ultimate Skill enabled flag for this contestant (`override.unwrap_or(global)`).
    #[serde(default)]
    pub ultimate_enabled: bool,
    /// Deterministic Ultimate Gauge in `0.0..=100.0` (`0.0` when disabled or active).
    #[serde(default)]
    pub ultimate_gauge: f32,
    /// Remaining active Ultimate Skill ticks (`0` when inactive).
    #[serde(default)]
    pub ultimate_active_ticks: u32,
    /// Total configured Ultimate Skill duration in ticks (`0` when ultimates disabled for this runner).
    #[serde(default)]
    pub ultimate_duration_ticks: u32,
    /// Cumulative number of Ultimate Skill activations by this contestant.
    #[serde(default)]
    pub ultimate_activations: u32,
    /// Optional team identifier (`None` = FFA / legacy 1v1).
    #[serde(default)]
    pub team_id: Option<u8>,
    /// Combat role (`Normal`, `RaidBoss`, or `Raider`).
    #[serde(default)]
    pub role: FighterRole,
    /// Effective circular body radius in world meters (reflecting `size_scale` overrides).
    #[serde(default)]
    pub body_radius: f32,
    /// Whether this fighter has latched into Phase 2 / Enrage during the current match/wave.
    #[serde(default)]
    pub enraged: bool,
}

/// Immutable transform snapshot of an arena prefab at a simulation tick.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefabSnapshot {
    /// Stable prefab node identifier.
    pub id: String,
    /// Center position `[x, y]` in world meters.
    pub position: [f32; 2],
    /// World rotation angle in radians.
    pub rotation_rad: f32,
}

/// Structured discrete combat or physics event emitted during a simulation tick.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SimEvent {
    /// Weapon blade struck an opponent's body.
    Impact {
        /// Tick index when the impact occurred.
        tick: u64,
        /// Attacking contestant identifier.
        attacker_id: String,
        /// Defending contestant identifier.
        defender_id: String,
        /// Damage dealt to the defender.
        damage: f32,
        /// World contact midpoint `[x, y]` in meters.
        position: [f32; 2],
    },
    /// Two weapon blades clashed (`first_id < second_id` canonically).
    Parry {
        /// Tick index when the parry occurred.
        tick: u64,
        /// Lexicographically smaller contestant identifier.
        first_id: String,
        /// Lexicographically larger contestant identifier.
        second_id: String,
        /// World contact midpoint `[x, y]` in meters.
        position: [f32; 2],
        /// Relative closing/clash speed in meters/second.
        impact_speed: f32,
    },
    /// Runner body bounced off an arena wall.
    WallBounce {
        /// Tick index when the bounce occurred.
        tick: u64,
        /// Contestant identifier.
        runner_id: String,
        /// World position `[x, y]` in meters.
        position: [f32; 2],
        /// Impact speed magnitude in meters/second.
        speed: f32,
    },
    /// Runner body struck an arena hazard (e.g., `RotatingIronCog`).
    HazardHit {
        /// Tick index when the hazard contact occurred.
        tick: u64,
        /// Contestant identifier.
        runner_id: String,
        /// Hazard prefab node identifier.
        prefab_id: String,
        /// Hazard contact damage dealt.
        damage: f32,
        /// World position `[x, y]` in meters.
        position: [f32; 2],
    },
    /// Runner reached `hp <= 0.0` and was eliminated from active combat.
    Eliminated {
        /// Tick index when the elimination occurred.
        tick: u64,
        /// Eliminated contestant identifier.
        runner_id: String,
        /// Attacking contestant identifier if eliminated by a weapon impact.
        killer_id: Option<String>,
        /// World position `[x, y]` in meters at elimination.
        position: [f32; 2],
    },
    /// Contestant reached `100.0` Ultimate Gauge and activated their Ultimate Skill.
    UltimateActivated {
        /// Tick index when the ultimate activated.
        tick: u64,
        /// Contestant identifier activating their ultimate.
        runner_id: String,
        /// Human-readable ultimate skill name.
        ultimate_name: String,
        /// Configured active duration in fixed 60 Hz ticks.
        duration_ticks: u32,
        /// World position `[x, y]` in meters at activation.
        position: [f32; 2],
    },
    /// Contestant's active Ultimate Skill expired or ended due to elimination.
    UltimateEnded {
        /// Tick index when the ultimate ended.
        tick: u64,
        /// Contestant identifier whose ultimate ended.
        runner_id: String,
        /// World position `[x, y]` in meters when the ultimate ended.
        position: [f32; 2],
    },
    /// Ranged weapon spawned a deterministic projectile.
    ProjectileSpawned {
        /// Tick index when the projectile spawned.
        tick: u64,
        /// Monotonic projectile identifier.
        projectile_id: u64,
        /// Contestant identifier that fired the projectile.
        owner_id: String,
        /// Projectile archetype (`Arrow` or `ArcaneOrb`).
        projectile_kind: ProjectileKind,
        /// World spawn position `[x, y]` in meters.
        position: [f32; 2],
        /// Initial linear velocity `[vx, vy]` in meters/second.
        velocity: [f32; 2],
    },
    /// Deterministic projectile struck an opponent's body.
    ProjectileHit {
        /// Tick index when the projectile hit.
        tick: u64,
        /// Monotonic projectile identifier.
        projectile_id: u64,
        /// Contestant identifier that fired the projectile.
        owner_id: String,
        /// Defending contestant identifier struck by the projectile.
        target_id: String,
        /// Projectile archetype (`Arrow` or `ArcaneOrb`).
        projectile_kind: ProjectileKind,
        /// Damage dealt to the target.
        damage: f32,
        /// World contact position `[x, y]` in meters.
        position: [f32; 2],
    },
    /// Contestant recovered HP from a passive or ultimate sustain effect.
    Healed {
        /// Tick index when the heal occurred.
        tick: u64,
        /// Contestant identifier that recovered HP.
        runner_id: String,
        /// Actual HP recovered (clamped to `max_hp`).
        amount: f32,
        /// World position `[x, y]` in meters of the healed fighter.
        position: [f32; 2],
    },
    /// Slam-primed defender slammed into an arena wall (`Aegis Shield` Titan Bulwark).
    WallSlam {
        /// Tick index when the wall-slam occurred.
        tick: u64,
        /// Contestant identifier whose melee strike primed the wall-slam.
        attacker_id: String,
        /// Defending contestant identifier slammed into the arena wall.
        defender_id: String,
        /// Effective wall-slam damage dealt after damage reduction.
        damage: f32,
        /// World wall-contact position `[x, y]` in meters.
        position: [f32; 2],
    },
    /// Raid Boss crossed its Phase 2 / Enrage HP threshold (latched at most once per wave).
    Enraged {
        /// Tick index when Phase 2 / Enrage latched.
        tick: u64,
        /// Contestant identifier entering Phase 2 / Enrage.
        runner_id: String,
        /// Remaining HP ratio (`0.0..=1.0`) when Enrage triggered.
        hp_ratio: f32,
        /// World position `[x, y]` in meters.
        position: [f32; 2],
    },
}

/// Structured non-fatal warning or runtime fault emitted by the sandboxed Rhai engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptDiagnostic {
    /// Tick index when the diagnostic was recorded.
    pub tick: u64,
    /// Contestant identifier owning the weapon script.
    pub runner_id: String,
    /// Hook name where the diagnostic occurred.
    pub hook: String,
    /// Human-readable error or sanitization warning.
    pub message: String,
}

/// Cumulative match statistics tracked deterministically for Seed Hunter and renderer HUDs.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MatchStats {
    /// Total weapon-vs-body impact events recorded.
    pub total_impacts: u32,
    /// Total weapon-vs-weapon parry events recorded.
    pub total_parries: u32,
    /// Total runner-vs-hazard hit events recorded.
    pub total_hazard_hits: u32,
    /// Total Ultimate Skill activation events recorded across all contestants.
    #[serde(default)]
    pub total_ultimate_activations: u32,
    /// Cumulative damage dealt keyed by contestant ID (`BTreeMap` for determinism).
    pub damage_dealt_by_runner: BTreeMap<String, f32>,
    /// Cumulative parry count keyed by contestant ID (`BTreeMap` for determinism).
    pub parries_by_runner: BTreeMap<String, u32>,
    /// Cumulative Ultimate Skill activation count keyed by contestant ID (`BTreeMap` for determinism).
    #[serde(default)]
    pub ultimate_activations_by_runner: BTreeMap<String, u32>,
    /// Winning contestant ID if the match ended with a single survivor (or lead survivor in team mode).
    pub winner_id: Option<String>,
    /// Winning team identifier in team matches (`None` in legacy 1v1/FFA or on draw/timeout).
    #[serde(default)]
    pub winning_team: Option<u8>,
    /// Whether the match has reached its terminal condition (KO or max duration).
    pub is_finished: bool,
}

/// Complete immutable state snapshot emitted by `sim-core` after each simulation tick.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderSnapshot {
    /// Monotonic simulation tick index (0 = initial state before stepping).
    pub tick: u64,
    /// Elapsed simulation time in seconds (`tick * FIXED_DT`).
    pub elapsed_secs: f32,
    /// Remaining hit-stop freeze ticks (`0` = active physics stepping).
    pub hit_stop_ticks: u32,
    /// Runner body snapshots sorted deterministically by `id`.
    pub bodies: Vec<BodySnapshot>,
    /// Arena prefab snapshots sorted deterministically by `id`.
    pub prefabs: Vec<PrefabSnapshot>,
    /// Active deterministic projectiles sorted by monotonic `id`.
    #[serde(default)]
    pub projectiles: Vec<ProjectileState>,
    /// Discrete combat/physics events emitted during this tick in deterministic order.
    pub events: Vec<SimEvent>,
    /// Script warnings/faults recorded during this tick.
    pub script_warnings: Vec<ScriptDiagnostic>,
    /// Cumulative match telemetry and completion state.
    pub stats: MatchStats,
    /// Active Ultimate Skill mode (`Classic` or `Signature`) for idle/active HUD labeling.
    #[serde(default)]
    pub ultimate_mode: UltimateMode,
    /// Active Signature Ultimate visual/combat states (empty in `UltimateMode::Classic`).
    #[serde(default)]
    pub signature_effects: Vec<SignatureEffectSnapshot>,
}

impl RenderSnapshot {
    /// Encodes the snapshot into a canonical, platform-independent little-endian byte stream.
    ///
    /// Negative zero (`-0.0_f32`) is normalized to `+0.0_f32` before encoding IEEE-754 bits.
    #[must_use]
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            128 + self.bodies.len() * 88
                + self.prefabs.len() * 32
                + self.projectiles.len() * 48
                + self.events.len() * 48
                + self.script_warnings.len() * 48,
        );
        out.extend_from_slice(&self.tick.to_le_bytes());
        push_f32(&mut out, self.elapsed_secs);
        out.extend_from_slice(&self.hit_stop_ticks.to_le_bytes());

        encode_bodies(&mut out, &self.bodies);
        encode_prefabs(&mut out, &self.prefabs);
        encode_projectiles(&mut out, &self.projectiles);
        encode_events(&mut out, &self.events);
        encode_diagnostics(&mut out, &self.script_warnings);
        encode_stats(&mut out, &self.stats);

        // Conditional multi-fighter/team extension block: omitted completely for default 1v1
        // so all Season 1 & Season 2 SHA-256 hashes stay 100% bit-identical.
        let has_multi_ext = self.stats.winning_team.is_some()
            || self
                .bodies
                .iter()
                .any(|b| b.team_id.is_some() || b.role != FighterRole::Normal || b.enraged);
        if has_multi_ext {
            encode_multi_ext(&mut out, &self.bodies, &self.stats);
        }

        // Conditional Signature Ultimate extension block: omitted completely when empty
        // (`UltimateMode::Classic`) so all Season 1 & Season 2 hashes stay 100% bit-identical.
        if !self.signature_effects.is_empty() {
            encode_signature_ext(&mut out, &self.signature_effects);
        }

        out
    }

    /// Computes the lowercase 64-character hexadecimal SHA-256 digest of [`Self::canonical_bytes`].
    #[must_use]
    pub fn state_hash_sha256(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(self.canonical_bytes());
        let digest = hasher.finalize();

        let mut hex = String::with_capacity(64);
        for byte in digest {
            let _ = write!(&mut hex, "{byte:02x}");
        }
        hex
    }
}

fn encode_bodies(out: &mut Vec<u8>, bodies: &[BodySnapshot]) {
    push_len(out, bodies.len());
    for body in bodies {
        push_str(out, &body.id);
        push_f32(out, body.position[0]);
        push_f32(out, body.position[1]);
        push_f32(out, body.velocity[0]);
        push_f32(out, body.velocity[1]);
        push_f32(out, body.rotation_rad);
        push_f32(out, body.weapon_angle);
        push_f32(out, body.angular_velocity);
        push_f32(out, body.weapon_scale);
        push_f32(out, body.current_damage);
        out.extend_from_slice(&body.stacks.to_le_bytes());
        push_f32(out, body.damage_dealt);
        out.extend_from_slice(&body.parry_count.to_le_bytes());
        push_f32(out, body.hp);
        push_f32(out, body.max_hp);
        out.push(u8::from(body.eliminated));
        out.push(u8::from(body.ultimate_enabled));
        push_f32(out, body.ultimate_gauge);
        out.extend_from_slice(&body.ultimate_active_ticks.to_le_bytes());
        out.extend_from_slice(&body.ultimate_duration_ticks.to_le_bytes());
        out.extend_from_slice(&body.ultimate_activations.to_le_bytes());
    }
}

fn encode_prefabs(out: &mut Vec<u8>, prefabs: &[PrefabSnapshot]) {
    push_len(out, prefabs.len());
    for prefab in prefabs {
        push_str(out, &prefab.id);
        push_f32(out, prefab.position[0]);
        push_f32(out, prefab.position[1]);
        push_f32(out, prefab.rotation_rad);
    }
}

fn encode_projectiles(out: &mut Vec<u8>, projectiles: &[ProjectileState]) {
    push_len(out, projectiles.len());
    for p in projectiles {
        out.extend_from_slice(&p.id.to_le_bytes());
        push_str(out, &p.owner_id);
        out.push(p.kind.canonical_tag());
        push_f32(out, p.x);
        push_f32(out, p.y);
        push_f32(out, p.vx);
        push_f32(out, p.vy);
        push_f32(out, p.radius);
        push_f32(out, p.damage);
        out.extend_from_slice(&p.ttl_ticks.to_le_bytes());
        out.push(p.remaining_bounces);
        out.push(p.bounce_count);
    }
}

#[allow(clippy::too_many_lines)]
fn encode_events(out: &mut Vec<u8>, events: &[SimEvent]) {
    push_len(out, events.len());
    for event in events {
        match event {
            SimEvent::Impact {
                tick,
                attacker_id,
                defender_id,
                damage,
                position,
            } => {
                out.push(1);
                out.extend_from_slice(&tick.to_le_bytes());
                push_str(out, attacker_id);
                push_str(out, defender_id);
                push_f32(out, *damage);
                push_f32(out, position[0]);
                push_f32(out, position[1]);
            }
            SimEvent::Parry {
                tick,
                first_id,
                second_id,
                position,
                impact_speed,
            } => {
                out.push(2);
                out.extend_from_slice(&tick.to_le_bytes());
                push_str(out, first_id);
                push_str(out, second_id);
                push_f32(out, position[0]);
                push_f32(out, position[1]);
                push_f32(out, *impact_speed);
            }
            SimEvent::WallBounce {
                tick,
                runner_id,
                position,
                speed,
            } => {
                out.push(3);
                out.extend_from_slice(&tick.to_le_bytes());
                push_str(out, runner_id);
                push_f32(out, position[0]);
                push_f32(out, position[1]);
                push_f32(out, *speed);
            }
            SimEvent::HazardHit {
                tick,
                runner_id,
                prefab_id,
                damage,
                position,
            } => {
                out.push(4);
                out.extend_from_slice(&tick.to_le_bytes());
                push_str(out, runner_id);
                push_str(out, prefab_id);
                push_f32(out, *damage);
                push_f32(out, position[0]);
                push_f32(out, position[1]);
            }
            SimEvent::Eliminated {
                tick,
                runner_id,
                killer_id,
                position,
            } => {
                out.push(5);
                out.extend_from_slice(&tick.to_le_bytes());
                push_str(out, runner_id);
                match killer_id {
                    Some(killer) => {
                        out.push(1);
                        push_str(out, killer);
                    }
                    None => out.push(0),
                }
                push_f32(out, position[0]);
                push_f32(out, position[1]);
            }
            SimEvent::UltimateActivated {
                tick,
                runner_id,
                ultimate_name,
                duration_ticks,
                position,
            } => {
                out.push(6);
                out.extend_from_slice(&tick.to_le_bytes());
                push_str(out, runner_id);
                push_str(out, ultimate_name);
                out.extend_from_slice(&duration_ticks.to_le_bytes());
                push_f32(out, position[0]);
                push_f32(out, position[1]);
            }
            SimEvent::UltimateEnded {
                tick,
                runner_id,
                position,
            } => {
                out.push(7);
                out.extend_from_slice(&tick.to_le_bytes());
                push_str(out, runner_id);
                push_f32(out, position[0]);
                push_f32(out, position[1]);
            }
            SimEvent::ProjectileSpawned {
                tick,
                projectile_id,
                owner_id,
                projectile_kind,
                position,
                velocity,
            } => {
                out.push(8);
                out.extend_from_slice(&tick.to_le_bytes());
                out.extend_from_slice(&projectile_id.to_le_bytes());
                push_str(out, owner_id);
                out.push(projectile_kind.canonical_tag());
                push_f32(out, position[0]);
                push_f32(out, position[1]);
                push_f32(out, velocity[0]);
                push_f32(out, velocity[1]);
            }
            SimEvent::ProjectileHit {
                tick,
                projectile_id,
                owner_id,
                target_id,
                projectile_kind,
                damage,
                position,
            } => {
                out.push(9);
                out.extend_from_slice(&tick.to_le_bytes());
                out.extend_from_slice(&projectile_id.to_le_bytes());
                push_str(out, owner_id);
                push_str(out, target_id);
                out.push(projectile_kind.canonical_tag());
                push_f32(out, *damage);
                push_f32(out, position[0]);
                push_f32(out, position[1]);
            }
            SimEvent::Healed {
                tick,
                runner_id,
                amount,
                position,
            } => {
                out.push(10);
                out.extend_from_slice(&tick.to_le_bytes());
                push_str(out, runner_id);
                push_f32(out, *amount);
                push_f32(out, position[0]);
                push_f32(out, position[1]);
            }
            SimEvent::WallSlam {
                tick,
                attacker_id,
                defender_id,
                damage,
                position,
            } => {
                out.push(11);
                out.extend_from_slice(&tick.to_le_bytes());
                push_str(out, attacker_id);
                push_str(out, defender_id);
                push_f32(out, *damage);
                push_f32(out, position[0]);
                push_f32(out, position[1]);
            }
            SimEvent::Enraged {
                tick,
                runner_id,
                hp_ratio,
                position,
            } => {
                out.push(12);
                out.extend_from_slice(&tick.to_le_bytes());
                push_str(out, runner_id);
                push_f32(out, *hp_ratio);
                push_f32(out, position[0]);
                push_f32(out, position[1]);
            }
        }
    }
}

fn encode_diagnostics(out: &mut Vec<u8>, diagnostics: &[ScriptDiagnostic]) {
    push_len(out, diagnostics.len());
    for diag in diagnostics {
        out.extend_from_slice(&diag.tick.to_le_bytes());
        push_str(out, &diag.runner_id);
        push_str(out, &diag.hook);
        push_str(out, &diag.message);
    }
}

fn encode_stats(out: &mut Vec<u8>, stats: &MatchStats) {
    out.extend_from_slice(&stats.total_impacts.to_le_bytes());
    out.extend_from_slice(&stats.total_parries.to_le_bytes());
    out.extend_from_slice(&stats.total_hazard_hits.to_le_bytes());
    out.extend_from_slice(&stats.total_ultimate_activations.to_le_bytes());

    push_len(out, stats.damage_dealt_by_runner.len());
    for (id, dmg) in &stats.damage_dealt_by_runner {
        push_str(out, id);
        push_f32(out, *dmg);
    }

    push_len(out, stats.parries_by_runner.len());
    for (id, count) in &stats.parries_by_runner {
        push_str(out, id);
        out.extend_from_slice(&count.to_le_bytes());
    }

    push_len(out, stats.ultimate_activations_by_runner.len());
    for (id, count) in &stats.ultimate_activations_by_runner {
        push_str(out, id);
        out.extend_from_slice(&count.to_le_bytes());
    }

    match &stats.winner_id {
        Some(winner) => {
            out.push(1);
            push_str(out, winner);
        }
        None => out.push(0),
    }
    out.push(u8::from(stats.is_finished));
}

fn encode_multi_ext(out: &mut Vec<u8>, bodies: &[BodySnapshot], stats: &MatchStats) {
    out.extend_from_slice(b"EXT1");
    match stats.winning_team {
        Some(team) => {
            out.push(1);
            out.push(team);
        }
        None => out.push(0),
    }
    push_len(out, bodies.len());
    for body in bodies {
        match body.team_id {
            Some(team) => {
                out.push(1);
                out.push(team);
            }
            None => out.push(0),
        }
        out.push(body.role.canonical_tag());
        push_f32(out, body.body_radius);
        out.push(u8::from(body.enraged));
    }
}

fn encode_signature_ext(out: &mut Vec<u8>, effects: &[SignatureEffectSnapshot]) {
    out.extend_from_slice(b"EXT2");
    push_len(out, effects.len());
    for eff in effects {
        push_str(out, &eff.runner_id);
        out.push(eff.kind.canonical_tag());
        out.push(eff.phase.canonical_tag());
        push_f32(out, eff.progress);
        push_f32(out, eff.origin[0]);
        push_f32(out, eff.origin[1]);
        push_f32(out, eff.target_pos[0]);
        push_f32(out, eff.target_pos[1]);
        push_f32(out, eff.angle_rad);
        push_f32(out, eff.radius_m);
        out.push(eff.step_index);
        out.push(u8::from(eff.empowered));
    }
}

fn push_f32(buf: &mut Vec<u8>, value: f32) {
    let normalized = if value == 0.0 { 0.0_f32 } else { value };
    buf.extend_from_slice(&normalized.to_le_bytes());
}

fn push_len(buf: &mut Vec<u8>, len: usize) {
    let len_u64 = u64::try_from(len).unwrap_or(u64::MAX);
    buf.extend_from_slice(&len_u64.to_le_bytes());
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    push_len(buf, s.len());
    buf.extend_from_slice(s.as_bytes());
}
