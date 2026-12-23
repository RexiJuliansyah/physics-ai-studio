//! Deterministic per-frame visual FX state driven exclusively by `RenderSnapshot.events`.

use std::collections::{BTreeMap, VecDeque};
use std::f32::consts::{PI, TAU};

use sim_core::{
    ContestantConfig, FIXED_DT, ProjectileKind, RenderSnapshot, SignatureKind, SimEvent,
    UltimateMode, WeaponArchetype,
};

use crate::hitstop::{HEAVY_HIT_DAMAGE, HitstopTier, HitstopTrigger, ImpactFeelConfig};
use crate::palette::{
    ARENA_IMPACT_SPARK, BADGE_ELIM_RED, GOLD_ACCENT, IMPACT_FLASH_IVORY, LinearColor,
    resolve_fighter_orb_palette,
};

/// Maximum historical weapon samples retained per runner for 2D arc slash trails.
pub const MAX_TRAIL_SAMPLES: usize = 7;
/// Maximum historical orb body centers retained per runner for subtle low-opacity motion trails.
pub const MAX_ORB_TRAIL_SAMPLES: usize = 5;
/// Maximum historical positions retained per active projectile for short non-neon trails.
pub const MAX_PROJECTILE_TRAIL_SAMPLES: usize = 5;

/// Deterministic `(along_blow, perp_blow)` oscillation factors for victim micro-jitter during hitstop.
const JITTER_PATTERN: [(f32, f32); 8] = [
    (-1.00, 0.35),
    (1.00, -0.45),
    (-0.88, -0.42),
    (0.92, 0.38),
    (-0.80, 0.50),
    (0.84, -0.32),
    (-0.74, -0.48),
    (0.76, 0.44),
];

/// Deterministic per-entity local impact micro-jitter state in world meters.
///
/// Applied exclusively to orbs directly involved in a `Parry`, `Impact`, `ProjectileHit`,
/// `WallSlam`, `HazardHit`, or `Enraged` event so the arena walls, floor, camera, and
/// uninvolved fighters remain 100% rock-steady at 60 FPS.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbJitterState {
    /// Normalized world-space impulse direction (`[dx, dy]`, `+Y` up).
    pub dir: [f32; 2],
    /// Initial peak jitter amplitude in world meters.
    pub amplitude_m: f32,
    /// Current elapsed frame (`0..total_frames`).
    pub frame: u16,
    /// Total duration in 60 Hz frames (`4..=6`).
    pub total_frames: u16,
}

impl OrbJitterState {
    /// Evaluates the current deterministic world-space offset `[dx_m, dy_m]` (`+Y` up)
    /// with crisp quadratic decay over `0..total_frames`.
    #[must_use]
    pub fn offset_m(self) -> [f32; 2] {
        if self.total_frames == 0 || self.frame >= self.total_frames || self.amplitude_m <= 0.0 {
            return [0.0, 0.0];
        }
        let idx = usize::from(self.frame) % JITTER_PATTERN.len();
        let (along, perp) = JITTER_PATTERN.get(idx).copied().unwrap_or((1.0, 0.0));
        let t = f32::from(self.frame) / f32::from(self.total_frames);
        let decay = (1.0 - t) * (1.0 - t);
        let mag = self.amplitude_m * decay;
        let d = self.dir;
        [
            (d[0] * along - d[1] * perp) * mag,
            (d[1] * along + d[0] * perp) * mag,
        ]
    }

    /// Remaining peak magnitude (used to decide whether a stronger hit overrides an active jitter).
    #[must_use]
    pub fn remaining_amplitude_m(self) -> f32 {
        if self.total_frames == 0 || self.frame >= self.total_frames {
            return 0.0;
        }
        let t = f32::from(self.frame) / f32::from(self.total_frames);
        self.amplitude_m * (1.0 - t) * (1.0 - t)
    }
}

/// Active hitstop freeze FX state tracked across both `extra_holds` and `sim-core`'s paused ticks.
#[derive(Debug, Clone)]
struct ActiveHitstop {
    tier: HitstopTier,
    victim_id: Option<String>,
    impact_dir: [f32; 2],
    frame_index: u32,
    total_frames: u32,
}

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
    /// Sharp elongated streak aligned with its velocity vector (directional hit/parry sparks).
    DirectionalSpark,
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
    /// Visual radius (or half-thickness for `DirectionalSpark`) in meters.
    pub radius: f32,
    /// Remaining lifetime in frames.
    pub ttl: u16,
    /// Initial lifetime in frames (for alpha fade).
    pub max_ttl: u16,
    /// Particle appearance kind.
    pub kind: ParticleKind,
    /// Optional explicit linear color override (used by `DirectionalSpark`).
    pub color: Option<LinearColor>,
}

/// Expanding ring burst emitted on parries, impacts, ultimates, and KO eliminations.
#[derive(Debug, Clone, Copy)]
pub struct ShockRing {
    /// World center `[x, y]` in meters.
    pub pos: [f32; 2],
    /// Current outer radius in meters.
    pub radius: f32,
    /// Ring stroke thickness in meters.
    pub thickness: f32,
    /// Expansion speed in meters/second.
    pub expand_speed: f32,
    /// Remaining lifetime in frames.
    pub ttl: u16,
    /// Initial lifetime in frames.
    pub max_ttl: u16,
    /// Whether this ring is a golden parry/KO highlight or terracotta impact.
    pub is_gold: bool,
    /// Optional contestant accent color override (used for impact/ultimate shock rings).
    pub accent_color: Option<LinearColor>,
}

/// Visual style category for floating manga callouts (`-18`, `+12`, `1 DOWN!`, `PHASE 2!`, `KO!`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalloutKind {
    /// Floating damage number (`-18`).
    Damage,
    /// Floating bright-green HP recovery number (`+3`, `+12`).
    Heal,
    /// Mid-raid Raider elimination callout (`1 DOWN!`, `2 DOWN!`, `3 DOWN!`).
    MiniKo,
    /// One-time Boss Phase 2 enrage transition callout (`PHASE 2!`).
    Enrage,
    /// High-priority knockout callout (`KO!`).
    Ko,
}

/// Floating manga-style callout banner (`-18`, `KO!`).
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

/// Complete deterministic FX state updated once per rendered frame (simulation tick or hitstop hold).
#[derive(Debug)]
pub struct FxState {
    /// Active transient particles.
    pub particles: Vec<Particle>,
    /// Active shockwave rings.
    pub rings: Vec<ShockRing>,
    /// Active floating manga callouts.
    pub callouts: Vec<Callout>,
    /// Per-runner historical weapon poses for semi-transparent 2D arc slash trails (`BTreeMap` for determinism).
    pub weapon_trails: BTreeMap<String, VecDeque<WeaponTrailSample>>,
    /// Per-runner historical orb centers for short, low-opacity body motion trails (`BTreeMap` for determinism).
    pub orb_trails: BTreeMap<String, VecDeque<[f32; 2]>>,
    /// Per-projectile historical positions for short flat 2D trails (`BTreeMap` for determinism).
    pub projectile_trails: BTreeMap<u64, VecDeque<[f32; 2]>>,
    /// Per-runner initial baselines and live weapon spin speed (`BTreeMap` for determinism).
    pub runner_baselines: BTreeMap<String, RunnerHudBaseline>,
    /// Remaining hit-flash ticks keyed by contestant ID (drives diegetic HP micro scale-pop).
    pub hit_flash_by_runner: BTreeMap<String, u16>,
    /// Remaining solid-ivory impact flash frames (`2` Normal, `3` Heavy/KO) keyed by contestant ID.
    pub solid_flash_by_runner: BTreeMap<String, u16>,
    /// Per-entity local impact micro-jitter in world meters (`BTreeMap` for determinism).
    pub orb_jitter: BTreeMap<String, OrbJitterState>,
    /// Centralized impact feel configuration (hitstop durations, local orb jitter, climax shake).
    pub feel: ImpactFeelConfig,
    /// Current decaying camera shake intensity (`0.0..=1.0`, reserved for climax moments).
    pub shake_intensity: f32,
    /// Directional camera punch offset in screen pixels (`+Y` down); pinned during hitstop, snaps back on release.
    pub camera_punch_px: [f32; 2],
    /// Subtle impact micro-zoom multiplier (`1.0` neutral, up to `1.025` on KO).
    pub camera_zoom_mult: f32,
    /// Persistent KO banner text once a match finishes (after KO pre-shatter freeze).
    pub ko_banner: Option<String>,
    /// Running count of mid-raid non-final eliminations (drives `"1 DOWN!"`, `"2 DOWN!"`, ...).
    pub mini_ko_count: u32,
    /// Dynamic particle cap (`360` in 1v1, raised to `540` automatically in Raid multi-fighter).
    particle_cap: usize,
    /// Dynamic callout cap (`8` in 1v1, raised to `14` automatically in Raid multi-fighter).
    callout_cap: usize,
    /// Active hitstop freeze window (drives victim jitter and shake lock).
    hitstop: Option<ActiveHitstop>,
    /// Previous simulation tick's `hit_stop_ticks` (detects `sim-core`'s built-in skipped physics ticks).
    prev_sim_hit_stop_ticks: u32,
    /// Tracks whether a temporary interpolated slow-mo head sample is sitting at the back of trails.
    slowmo_head_pushed: bool,
}

impl Default for FxState {
    fn default() -> Self {
        Self {
            particles: Vec::new(),
            rings: Vec::new(),
            callouts: Vec::new(),
            weapon_trails: BTreeMap::new(),
            orb_trails: BTreeMap::new(),
            projectile_trails: BTreeMap::new(),
            runner_baselines: BTreeMap::new(),
            hit_flash_by_runner: BTreeMap::new(),
            solid_flash_by_runner: BTreeMap::new(),
            orb_jitter: BTreeMap::new(),
            feel: ImpactFeelConfig::default(),
            shake_intensity: 0.0,
            camera_punch_px: [0.0, 0.0],
            camera_zoom_mult: 1.0,
            ko_banner: None,
            mini_ko_count: 0,
            particle_cap: MAX_PARTICLES,
            callout_cap: MAX_CALLOUTS,
            hitstop: None,
            prev_sim_hit_stop_ticks: 0,
            slowmo_head_pushed: false,
        }
    }
}

const MAX_PARTICLES: usize = 360;
const MAX_PARTICLES_RAID: usize = 540;
const MAX_CALLOUTS: usize = 8;
const MAX_CALLOUTS_RAID: usize = 14;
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

/// Resolves the two-line Ultimate banner copy for an explicit [`UltimateMode`].
///
/// - [`UltimateMode::Classic`]: returns the weapon's configured Classic `UltimateSkillSpec` name
///   and `hud_label` (preserving all legacy 1v1 & Tournament HUD banners).
/// - [`UltimateMode::Signature`]: returns the weapon's bespoke [`SignatureKind`] display name
///   (with trailing `!`) and effect sub-label even while idle/charging.
#[must_use]
pub fn format_ultimate_banner_lines_for_mode(
    cfg: Option<&ContestantConfig>,
    mode: UltimateMode,
) -> (String, String) {
    if mode == UltimateMode::Signature
        && let Some(contestant) = cfg
    {
        let kind = SignatureKind::from_archetype(contestant.weapon.archetype);
        return (
            format!("{}!", kind.display_name().to_ascii_uppercase()),
            kind.hud_label().to_owned(),
        );
    }
    format_ultimate_banner_lines(cfg)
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
    /// Returns `true` while a hitstop freeze window is actively holding simulation poses.
    #[must_use]
    pub const fn is_hitstop_active(&self) -> bool {
        self.hitstop.is_some()
    }

    /// Returns the deterministic local world-space jitter offset (`[dx_m, dy_m]`, `+Y` up)
    /// for `runner_id`; orbs not currently recoiling from an impact receive `[0.0, 0.0]`.
    #[must_use]
    pub fn orb_jitter_offset_m(&self, runner_id: &str) -> [f32; 2] {
        self.orb_jitter
            .get(runner_id)
            .copied()
            .map_or([0.0, 0.0], OrbJitterState::offset_m)
    }

    /// Triggers or refreshes per-entity local orb jitter on `runner_id` in world meters.
    pub fn trigger_orb_jitter(
        &mut self,
        runner_id: &str,
        dir: [f32; 2],
        amplitude_m: f32,
        total_frames: u16,
    ) {
        if !amplitude_m.is_finite() || amplitude_m <= 0.0 || total_frames == 0 {
            return;
        }
        let norm_dir = normalize_dir_or(dir, [1.0, 0.0]);
        let next = OrbJitterState {
            dir: norm_dir,
            amplitude_m,
            frame: 0,
            total_frames,
        };
        match self.orb_jitter.get_mut(runner_id) {
            Some(existing) if existing.remaining_amplitude_m() > amplitude_m => {}
            Some(existing) => *existing = next,
            None => {
                self.orb_jitter.insert(runner_id.to_owned(), next);
            }
        }
    }

    /// Returns the deterministic screen-space micro-jitter offset (`[dx, dy]`, `+Y` down) for
    /// `runner_id` during active climax hitstop; non-victims (attacker, arena) always receive `[0.0, 0.0]`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn victim_jitter_px(&self, runner_id: &str) -> [f32; 2] {
        let Some(hs) = &self.hitstop else {
            return [0.0, 0.0];
        };
        if hs.victim_id.as_deref() != Some(runner_id) {
            return [0.0, 0.0];
        }
        let amp = self.feel.jitter_amp_px(hs.tier);
        if amp <= 0.0 {
            return [0.0, 0.0];
        }
        let idx = usize::try_from(hs.frame_index).unwrap_or(0) % JITTER_PATTERN.len();
        let (along, perp) = JITTER_PATTERN.get(idx).copied().unwrap_or((1.0, 0.0));
        let decay = if hs.total_frames >= 8 {
            1.0 - 0.25 * (hs.frame_index as f32 / hs.total_frames.max(1) as f32)
        } else {
            1.0
        };
        let d = hs.impact_dir;
        let wx = (d[0] * along - d[1] * perp) * amp * decay;
        let wy = (d[1] * along + d[0] * perp) * amp * decay;
        [wx, -wy]
    }

    /// Advances all active FX by one 60 Hz tick without contestant color metadata (fallback mode).
    pub fn update(&mut self, snapshot: &RenderSnapshot) {
        self.update_with_contestants(snapshot, &[]);
    }

    /// Advances all active FX by one 60 Hz tick, tagging ultimate shock rings and sparks
    /// with each contestant's resolved orb color.
    pub fn update_with_contestants(
        &mut self,
        snapshot: &RenderSnapshot,
        contestants: &[ContestantConfig],
    ) {
        self.update_with_contestants_and_events(snapshot, &snapshot.events, contestants, None);
    }

    /// Advances all active FX by one 60 Hz tick and activates an explicit coalesced [`HitstopTrigger`].
    pub fn update_with_contestants_and_hitstop(
        &mut self,
        snapshot: &RenderSnapshot,
        contestants: &[ContestantConfig],
        trigger: HitstopTrigger,
    ) {
        let opt = (trigger.tier != HitstopTier::None).then_some(trigger);
        self.update_with_contestants_and_events(snapshot, &snapshot.events, contestants, opt);
    }

    /// Advances sub-frame visual FX during one duplicated hitstop hold frame without duplicating
    /// weapon/projectile trails, drifting callouts, or re-ingesting simulation events.
    pub fn step_hitstop_hold(&mut self) {
        self.decay_particles_and_rings();
        self.decay_flashes();
        self.advance_hitstop_one_frame();
    }

    /// Raises `camera_zoom_mult` monotonically to at least `zoom_mult` during slow-mo lead-in.
    pub fn apply_slowmo_zoom(&mut self, zoom_mult: f32) {
        if zoom_mult.is_finite() {
            self.camera_zoom_mult = self.camera_zoom_mult.max(zoom_mult.clamp(1.0, 1.03));
        }
    }

    /// Advances visual FX cleanly across one interpolated slow-mo subframe (`alpha = 1/3, 2/3`):
    /// moves particles/rings at `1 / slowmo_divisor` speed without re-ingesting events, corrupting
    /// HUD spin baselines, or shrinking weapon/orb/projectile trail lengths.
    #[allow(clippy::cast_precision_loss)]
    pub fn step_slowmo_subframe(
        &mut self,
        snapshot: &RenderSnapshot,
        slowmo_divisor: u32,
        zoom_mult: f32,
    ) {
        let div = slowmo_divisor.max(1) as f32;
        let sub_dt = FIXED_DT / div;
        let spark_drag = 0.86_f32.powf(1.0 / div);
        let default_drag = 0.90_f32.powf(1.0 / div);

        for p in &mut self.particles {
            p.pos[0] += p.vel[0] * sub_dt;
            p.pos[1] += p.vel[1] * sub_dt;
            let drag = if p.kind == ParticleKind::DirectionalSpark {
                spark_drag
            } else {
                default_drag
            };
            p.vel[0] *= drag;
            p.vel[1] *= drag;
        }
        for ring in &mut self.rings {
            ring.radius += ring.expand_speed * sub_dt;
        }
        for callout in &mut self.callouts {
            callout.pos[1] += 0.9 * sub_dt;
        }

        // Keep weapon/orb/projectile trails seamlessly attached to the interpolated tip without
        // popping full-tick historical samples out of the tail.
        let replace_head = self.slowmo_head_pushed;
        for body in &snapshot.bodies {
            if body.eliminated {
                continue;
            }
            let sample = WeaponTrailSample {
                position: body.position,
                weapon_angle: body.weapon_angle,
                weapon_scale: body.weapon_scale,
            };
            let trail = self.weapon_trails.entry(body.id.clone()).or_default();
            if replace_head && let Some(back) = trail.back_mut() {
                *back = sample;
            } else {
                trail.push_back(sample);
            }

            let orb_trail = self.orb_trails.entry(body.id.clone()).or_default();
            if replace_head && let Some(back) = orb_trail.back_mut() {
                *back = body.position;
            } else {
                orb_trail.push_back(body.position);
            }
        }
        for proj in &snapshot.projectiles {
            let trail = self.projectile_trails.entry(proj.id).or_default();
            if replace_head && let Some(back) = trail.back_mut() {
                *back = [proj.x, proj.y];
            } else {
                trail.push_back([proj.x, proj.y]);
            }
        }
        self.slowmo_head_pushed = true;
        self.apply_slowmo_zoom(zoom_mult);
    }

    /// Advances all active FX for a simulation tick using an explicit slice of `events` (used by
    /// `export.rs` to split `Impact` on KO frame 0 from `Eliminated` on the shatter frame).
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    pub fn update_with_contestants_and_events(
        &mut self,
        snapshot: &RenderSnapshot,
        events: &[SimEvent],
        contestants: &[ContestantConfig],
        trigger: Option<HitstopTrigger>,
    ) {
        // Raise particle & callout budgets automatically when rendering multi-fighter Boss Raids
        // while keeping 1v1 budgets completely unchanged.
        if contestants.len() > 2 || snapshot.bodies.len() > 2 {
            self.particle_cap = MAX_PARTICLES_RAID;
            self.callout_cap = MAX_CALLOUTS_RAID;
        }

        // Once the match is finished (`stats.is_finished == true`), `sim-core` leaves its final
        // `hit_stop_ticks` value frozen on every post-KO snapshot; ignore that stale flag so the
        // winner's post-KO follow-through slash trail updates smoothly and fades naturally to rest.
        let was_sim_frozen = self.prev_sim_hit_stop_ticks > 0 && !snapshot.stats.is_finished;

        self.decay_particles_and_rings();
        self.decay_flashes();
        self.advance_hitstop_one_frame();

        // Decay floating callouts, local orb jitter, and climax camera FX when not held by hitstop.
        if !self.is_hitstop_active() {
            for state in self.orb_jitter.values_mut() {
                state.frame = state.frame.saturating_add(1);
            }
            self.orb_jitter
                .retain(|_, state| state.frame < state.total_frames);

            for callout in &mut self.callouts {
                callout.pos[1] += 0.9 * FIXED_DT;
                callout.ttl = callout.ttl.saturating_sub(1);
            }
            self.callouts.retain(|c| c.ttl > 0);

            self.shake_intensity = (self.shake_intensity * 0.84).max(0.0);
            if self.shake_intensity < 0.01 {
                self.shake_intensity = 0.0;
            }
            self.camera_punch_px[0] *= 0.68;
            self.camera_punch_px[1] *= 0.68;
            if self.camera_punch_px[0].hypot(self.camera_punch_px[1]) < 0.15 {
                self.camera_punch_px = [0.0, 0.0];
            }
            self.camera_zoom_mult = 1.0 + (self.camera_zoom_mult - 1.0) * 0.66;
            if (self.camera_zoom_mult - 1.0).abs() < 0.0005 {
                self.camera_zoom_mult = 1.0;
            }
        }

        // If the previous frame was an interpolated slow-mo subframe, discard its temporary tip
        // sample so the incoming real simulation tick replaces it cleanly without shrinking trails.
        if self.slowmo_head_pushed {
            for trail in self.weapon_trails.values_mut() {
                let _ = trail.pop_back();
            }
            for trail in self.orb_trails.values_mut() {
                let _ = trail.pop_back();
            }
            for trail in self.projectile_trails.values_mut() {
                let _ = trail.pop_back();
            }
            self.slowmo_head_pushed = false;
        }

        // Record weapon arc slash trail samples and HUD passive baselines deterministically,
        // skipping duplicate trail samples while physics is frozen by hitstop.
        let freeze_trails = was_sim_frozen || self.is_hitstop_active();
        for body in &snapshot.bodies {
            let parried_this_tick = events.iter().any(|ev| {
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
                if !body.eliminated
                    && !snapshot.stats.is_finished
                    && snapshot.hit_stop_ticks == 0
                    && !was_sim_frozen
                    && !parried_this_tick
                {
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
                self.orb_trails.remove(&body.id);
                self.orb_jitter.remove(&body.id);
                continue;
            }
            let trail = self.weapon_trails.entry(body.id.clone()).or_default();
            if !freeze_trails || trail.is_empty() {
                trail.push_back(WeaponTrailSample {
                    position: body.position,
                    weapon_angle: body.weapon_angle,
                    weapon_scale: body.weapon_scale,
                });
                while trail.len() > MAX_TRAIL_SAMPLES {
                    trail.pop_front();
                }
            }
            let orb_trail = self.orb_trails.entry(body.id.clone()).or_default();
            if !freeze_trails || orb_trail.is_empty() {
                orb_trail.push_back(body.position);
                while orb_trail.len() > MAX_ORB_TRAIL_SAMPLES {
                    orb_trail.pop_front();
                }
            }
        }

        // Record short deterministic projectile trails and prune despawned projectile IDs.
        let mut active_proj_ids = std::collections::BTreeSet::new();
        for proj in &snapshot.projectiles {
            active_proj_ids.insert(proj.id);
            let trail = self.projectile_trails.entry(proj.id).or_default();
            if !freeze_trails || trail.is_empty() {
                trail.push_back([proj.x, proj.y]);
                while trail.len() > MAX_PROJECTILE_TRAIL_SAMPLES {
                    trail.pop_front();
                }
            }
        }
        self.projectile_trails
            .retain(|id, _| active_proj_ids.contains(id));

        let active_tier = trigger.as_ref().map_or(HitstopTier::None, |t| t.tier);
        let trigger_dir = trigger.as_ref().map(|t| t.impact_dir);

        // Ingest discrete events deterministically.
        for (idx, event) in events.iter().enumerate() {
            let seed_phase = (snapshot.tick as f32) * 0.71 + (idx as f32) * 1.37;
            self.ingest_event(
                snapshot,
                event,
                contestants,
                active_tier,
                trigger_dir,
                seed_phase,
            );
        }

        // Activate climax hitstop freeze window, camera punch, micro-zoom, and solid ivory flash.
        if let Some(trig) = trigger
            && trig.tier != HitstopTier::None
        {
            let target_frames = self.feel.target_frames(trig.tier);
            let punch_mag = self.feel.camera_punch_px(trig.tier);
            if punch_mag > 0.0 {
                self.camera_punch_px = [
                    trig.impact_dir[0] * punch_mag,
                    -trig.impact_dir[1] * punch_mag,
                ];
            }
            self.camera_zoom_mult = self
                .camera_zoom_mult
                .max(self.feel.camera_zoom_mult(trig.tier));
            if let Some(ref vid) = trig.victim_id {
                let flash = trig.tier.solid_flash_frames();
                if flash > 0 {
                    self.solid_flash_by_runner
                        .entry(vid.clone())
                        .and_modify(|v| *v = (*v).max(flash))
                        .or_insert(flash);
                }
                let pop_ticks = if trig.tier >= HitstopTier::Heavy {
                    10
                } else {
                    8
                };
                self.hit_flash_by_runner
                    .entry(vid.clone())
                    .and_modify(|v| *v = (*v).max(pop_ticks))
                    .or_insert(pop_ticks);
            }
            if target_frames > 0 {
                self.hitstop = Some(ActiveHitstop {
                    tier: trig.tier,
                    victim_id: trig.victim_id,
                    impact_dir: trig.impact_dir,
                    frame_index: 0,
                    total_frames: target_frames,
                });
            }
        }

        self.prev_sim_hit_stop_ticks = snapshot.hit_stop_ticks;
    }

    fn decay_particles_and_rings(&mut self) {
        for p in &mut self.particles {
            p.pos[0] += p.vel[0] * FIXED_DT;
            p.pos[1] += p.vel[1] * FIXED_DT;
            let drag = if p.kind == ParticleKind::DirectionalSpark {
                0.86
            } else {
                0.90
            };
            p.vel[0] *= drag;
            p.vel[1] *= drag;
            p.ttl = p.ttl.saturating_sub(1);
        }
        self.particles.retain(|p| p.ttl > 0);

        for ring in &mut self.rings {
            ring.radius += ring.expand_speed * FIXED_DT;
            ring.ttl = ring.ttl.saturating_sub(1);
        }
        self.rings.retain(|r| r.ttl > 0);
    }

    fn decay_flashes(&mut self) {
        for ticks in self.hit_flash_by_runner.values_mut() {
            *ticks = ticks.saturating_sub(1);
        }
        self.hit_flash_by_runner.retain(|_, ticks| *ticks > 0);

        for ticks in self.solid_flash_by_runner.values_mut() {
            *ticks = ticks.saturating_sub(1);
        }
        self.solid_flash_by_runner.retain(|_, ticks| *ticks > 0);
    }

    fn advance_hitstop_one_frame(&mut self) {
        if let Some(ref mut hs) = self.hitstop {
            hs.frame_index = hs.frame_index.saturating_add(1);
            if hs.frame_index >= hs.total_frames {
                self.hitstop = None;
            }
        }
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn ingest_event(
        &mut self,
        snapshot: &RenderSnapshot,
        event: &SimEvent,
        contestants: &[ContestantConfig],
        active_tier: HitstopTier,
        trigger_dir: Option<[f32; 2]>,
        seed_phase: f32,
    ) {
        match event {
            SimEvent::Parry {
                first_id,
                second_id,
                position,
                ..
            } => {
                // Zero global camera shake on parry; apply crisp opposing local orb jitter to
                // both parrying fighters so the arena and uninvolved orbs stay 100% steady.
                let clash_dir = trigger_dir
                    .unwrap_or_else(|| body_dir_or(snapshot, first_id, second_id, [1.0, 0.0]));
                self.trigger_orb_jitter(
                    first_id,
                    [-clash_dir[0], -clash_dir[1]],
                    self.feel.parry_orb_jitter_m,
                    self.feel.parry_orb_jitter_frames,
                );
                self.trigger_orb_jitter(
                    second_id,
                    clash_dir,
                    self.feel.parry_orb_jitter_m,
                    self.feel.parry_orb_jitter_frames,
                );
                self.spawn_burst(
                    *position,
                    8,
                    8.0,
                    0.12,
                    16,
                    ParticleKind::ParrySpark,
                    seed_phase,
                );
                let perp = [-clash_dir[1], clash_dir[0]];
                self.spawn_directional_sparks(
                    *position,
                    perp,
                    0.55,
                    5,
                    14.5,
                    0.065,
                    10,
                    ARENA_IMPACT_SPARK,
                    seed_phase,
                );
                self.spawn_directional_sparks(
                    *position,
                    [-perp[0], -perp[1]],
                    0.55,
                    5,
                    14.5,
                    0.065,
                    10,
                    IMPACT_FLASH_IVORY,
                    seed_phase + 0.9,
                );
                self.rings.push(ShockRing {
                    pos: *position,
                    radius: 0.30,
                    thickness: 0.07,
                    expand_speed: 7.2,
                    ttl: 11,
                    max_ttl: 11,
                    is_gold: true,
                    accent_color: None,
                });
            }
            SimEvent::Impact {
                attacker_id,
                defender_id,
                damage,
                position,
                ..
            } => {
                let att_ult = snapshot
                    .bodies
                    .iter()
                    .find(|b| b.id == *attacker_id)
                    .is_some_and(|b| b.ultimate_active_ticks > 0);
                let is_heavy =
                    active_tier >= HitstopTier::Heavy || *damage >= HEAVY_HIT_DAMAGE || att_ult;
                let dir = trigger_dir
                    .unwrap_or_else(|| body_dir_or(snapshot, attacker_id, defender_id, [1.0, 0.0]));

                // Zero global camera shake on weapon impacts; convey blow weight via local victim
                // orb jitter + solid ivory hit-flash + directional sparks + shock rings.
                let (jitter_amp, jitter_frames) = if is_heavy {
                    (
                        self.feel.heavy_hit_orb_jitter_m,
                        self.feel.heavy_hit_orb_jitter_frames,
                    )
                } else {
                    (
                        self.feel.normal_hit_orb_jitter_m,
                        self.feel.normal_hit_orb_jitter_frames,
                    )
                };
                self.trigger_orb_jitter(defender_id, dir, jitter_amp, jitter_frames);
                self.hit_flash_by_runner
                    .insert(defender_id.clone(), if is_heavy { 10 } else { 8 });
                let flash_len = if is_heavy { 3 } else { 2 };
                self.solid_flash_by_runner
                    .entry(defender_id.clone())
                    .and_modify(|v| *v = (*v).max(flash_len))
                    .or_insert(flash_len);

                let att_pal = resolve_fighter_orb_palette(contestants, attacker_id);
                let is_spear_tipper = *damage >= 13.5
                    && contestants
                        .iter()
                        .find(|c| c.id == *attacker_id)
                        .is_some_and(|c| c.weapon.archetype == WeaponArchetype::Spear);

                self.spawn_burst(
                    *position,
                    if is_heavy { 12 } else { 8 },
                    if is_heavy { 10.5 } else { 8.5 },
                    0.15,
                    20,
                    ParticleKind::ImpactChip,
                    seed_phase,
                );
                // Sharp elongated directional sparks spraying in the direction of the blow.
                self.spawn_directional_sparks(
                    *position,
                    dir,
                    if is_spear_tipper { 0.42 } else { 0.66 },
                    if is_heavy || is_spear_tipper { 12 } else { 7 },
                    if is_heavy || is_spear_tipper {
                        18.5
                    } else {
                        14.0
                    },
                    if is_heavy || is_spear_tipper {
                        0.075
                    } else {
                        0.060
                    },
                    if is_heavy || is_spear_tipper { 13 } else { 10 },
                    IMPACT_FLASH_IVORY,
                    seed_phase,
                );
                self.spawn_directional_sparks(
                    *position,
                    dir,
                    0.82,
                    if is_heavy { 6 } else { 4 },
                    if is_heavy { 15.0 } else { 11.5 },
                    0.065,
                    12,
                    att_pal.highlight,
                    seed_phase + 1.1,
                );
                // Fast-expanding thin shockwave ring at the exact point of contact.
                self.rings.push(ShockRing {
                    pos: *position,
                    radius: 0.24,
                    thickness: 0.065,
                    expand_speed: if is_heavy { 10.5 } else { 8.0 },
                    ttl: 10,
                    max_ttl: 10,
                    is_gold: false,
                    accent_color: Some(IMPACT_FLASH_IVORY),
                });
                if is_heavy {
                    self.rings.push(ShockRing {
                        pos: *position,
                        radius: 0.42,
                        thickness: 0.085,
                        expand_speed: 13.0,
                        ttl: 14,
                        max_ttl: 14,
                        is_gold: false,
                        accent_color: Some(att_pal.ring),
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
                let recoil_dir = normalize_dir_or(*position, [1.0, 0.0]);
                self.trigger_orb_jitter(
                    runner_id,
                    recoil_dir,
                    self.feel.projectile_orb_jitter_m,
                    self.feel.projectile_orb_jitter_frames,
                );
                self.hit_flash_by_runner.insert(runner_id.clone(), 6);
                self.solid_flash_by_runner.insert(runner_id.clone(), 1);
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
            SimEvent::Eliminated {
                runner_id,
                position,
                ..
            } => {
                let elim_pal = resolve_fighter_orb_palette(contestants, runner_id);
                if snapshot.stats.is_finished {
                    self.shake_intensity = self.shake_intensity.max(self.feel.ko_camera_shake);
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
                    self.spawn_directional_sparks(
                        *position,
                        [1.0, 0.0],
                        PI,
                        12,
                        19.0,
                        0.08,
                        18,
                        IMPACT_FLASH_IVORY,
                        seed_phase + 0.3,
                    );
                    self.spawn_directional_sparks(
                        *position,
                        [1.0, 0.0],
                        PI,
                        12,
                        16.0,
                        0.09,
                        22,
                        elim_pal.ring,
                        seed_phase + 0.85,
                    );
                    self.spawn_directional_sparks(
                        *position,
                        [1.0, 0.0],
                        PI,
                        6,
                        13.5,
                        0.075,
                        18,
                        elim_pal.highlight,
                        seed_phase + 1.4,
                    );
                    self.rings.push(ShockRing {
                        pos: *position,
                        radius: 0.45,
                        thickness: 0.11,
                        expand_speed: 11.5,
                        ttl: 24,
                        max_ttl: 24,
                        is_gold: true,
                        accent_color: None,
                    });
                    self.rings.push(ShockRing {
                        pos: *position,
                        radius: 0.32,
                        thickness: 0.09,
                        expand_speed: 14.0,
                        ttl: 20,
                        max_ttl: 20,
                        is_gold: false,
                        accent_color: Some(elim_pal.ring),
                    });
                    self.rings.push(ShockRing {
                        pos: *position,
                        radius: 0.25,
                        thickness: 0.075,
                        expand_speed: 16.0,
                        ttl: 16,
                        max_ttl: 16,
                        is_gold: false,
                        accent_color: Some(IMPACT_FLASH_IVORY),
                    });
                    self.ko_banner = Some(String::from("KO!"));
                } else {
                    // Mid-raid Mini-KO: lighter mini-shatter tinted with the eliminated Raider's
                    // uniform squad color + transient `"N DOWN!"` callout without setting `ko_banner`.
                    self.mini_ko_count = self.mini_ko_count.saturating_add(1);
                    self.shake_intensity = self.shake_intensity.max(self.feel.mini_ko_camera_shake);
                    self.spawn_burst(
                        *position,
                        11,
                        10.0,
                        0.20,
                        26,
                        ParticleKind::ParrySpark,
                        seed_phase,
                    );
                    self.spawn_burst(
                        *position,
                        7,
                        5.2,
                        0.28,
                        24,
                        ParticleKind::DustPuff,
                        seed_phase + 0.5,
                    );
                    self.spawn_directional_sparks(
                        *position,
                        [1.0, 0.0],
                        PI,
                        6,
                        15.5,
                        0.07,
                        14,
                        IMPACT_FLASH_IVORY,
                        seed_phase + 0.3,
                    );
                    self.spawn_directional_sparks(
                        *position,
                        [1.0, 0.0],
                        PI,
                        10,
                        14.0,
                        0.085,
                        18,
                        elim_pal.ring,
                        seed_phase + 0.9,
                    );
                    self.spawn_directional_sparks(
                        *position,
                        [1.0, 0.0],
                        PI,
                        4,
                        12.0,
                        0.07,
                        15,
                        elim_pal.highlight,
                        seed_phase + 1.5,
                    );
                    self.rings.push(ShockRing {
                        pos: *position,
                        radius: 0.38,
                        thickness: 0.09,
                        expand_speed: 10.5,
                        ttl: 18,
                        max_ttl: 18,
                        is_gold: true,
                        accent_color: None,
                    });
                    self.rings.push(ShockRing {
                        pos: *position,
                        radius: 0.28,
                        thickness: 0.075,
                        expand_speed: 12.5,
                        ttl: 15,
                        max_ttl: 15,
                        is_gold: false,
                        accent_color: Some(elim_pal.ring),
                    });
                    self.rings.push(ShockRing {
                        pos: *position,
                        radius: 0.22,
                        thickness: 0.06,
                        expand_speed: 14.0,
                        ttl: 12,
                        max_ttl: 12,
                        is_gold: false,
                        accent_color: Some(IMPACT_FLASH_IVORY),
                    });
                    self.push_callout_non_overlapping(
                        format!("{} DOWN!", self.mini_ko_count),
                        [position[0], position[1] + 0.85],
                        46,
                        CalloutKind::MiniKo,
                    );
                }
            }
            SimEvent::UltimateActivated {
                runner_id,
                position,
                ..
            } => {
                let accent = resolve_fighter_orb_palette(contestants, runner_id).ring;
                // Keep arena rock-steady on Ultimate activation; communicate activation via
                // dual shock rings, sparks, aura, and HUD banner.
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
                    thickness: 0.10,
                    expand_speed: 7.5,
                    ttl: 18,
                    max_ttl: 18,
                    is_gold: true,
                    accent_color: None,
                });
                self.rings.push(ShockRing {
                    pos: *position,
                    radius: 0.75,
                    thickness: 0.11,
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
                    ProjectileKind::ArcaneOrb | ProjectileKind::CrescentSlash => {
                        ParticleKind::ParrySpark
                    }
                };
                self.spawn_burst(*position, 4, 2.8, 0.11, 10, kind, seed_phase);
            }
            SimEvent::ProjectileHit {
                owner_id,
                target_id,
                damage,
                position,
                ..
            } => {
                let dir = body_dir_or(snapshot, owner_id, target_id, [1.0, 0.0]);
                let is_heavy_proj = *damage >= HEAVY_HIT_DAMAGE;
                let (jitter_amp, jitter_frames) = if is_heavy_proj {
                    (
                        self.feel.heavy_hit_orb_jitter_m,
                        self.feel.heavy_hit_orb_jitter_frames,
                    )
                } else {
                    (
                        self.feel.projectile_orb_jitter_m,
                        self.feel.projectile_orb_jitter_frames,
                    )
                };
                self.trigger_orb_jitter(target_id, dir, jitter_amp, jitter_frames);
                self.hit_flash_by_runner.insert(target_id.clone(), 6);
                self.solid_flash_by_runner
                    .insert(target_id.clone(), if is_heavy_proj { 2 } else { 1 });
                self.spawn_directional_sparks(
                    *position,
                    dir,
                    0.65,
                    5,
                    12.0,
                    0.055,
                    9,
                    IMPACT_FLASH_IVORY,
                    seed_phase,
                );
                self.spawn_burst(
                    *position,
                    6,
                    7.0,
                    0.14,
                    15,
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
            SimEvent::Healed {
                amount, position, ..
            } => {
                let heal_display = amount.round().max(1.0);
                self.push_callout_non_overlapping(
                    format!("+{heal_display:.0}"),
                    [position[0], position[1] + 0.85],
                    26,
                    CalloutKind::Heal,
                );
            }
            SimEvent::WallSlam {
                attacker_id,
                defender_id,
                damage,
                position,
                ..
            } => {
                let att_ult = snapshot
                    .bodies
                    .iter()
                    .find(|b| b.id == *attacker_id)
                    .is_some_and(|b| b.ultimate_active_ticks > 0);
                let is_heavy = active_tier >= HitstopTier::Heavy || *damage >= 12.0 || att_ult;
                let inward = normalize_dir_or([-position[0], -position[1]], [1.0, 0.0]);
                // Zero global camera shake on wall-slam; deliver firm victim recoil jitter instead.
                self.trigger_orb_jitter(
                    defender_id,
                    inward,
                    self.feel.heavy_hit_orb_jitter_m,
                    self.feel.heavy_hit_orb_jitter_frames,
                );
                self.hit_flash_by_runner
                    .insert(defender_id.clone(), if is_heavy { 10 } else { 8 });
                let flash_len = if is_heavy { 3 } else { 2 };
                self.solid_flash_by_runner
                    .entry(defender_id.clone())
                    .and_modify(|v| *v = (*v).max(flash_len))
                    .or_insert(flash_len);

                let att_pal = resolve_fighter_orb_palette(contestants, attacker_id);
                self.spawn_burst(
                    *position,
                    12,
                    9.0,
                    0.22,
                    22,
                    ParticleKind::DustPuff,
                    seed_phase,
                );
                self.spawn_burst(
                    *position,
                    10,
                    10.0,
                    0.16,
                    20,
                    ParticleKind::ImpactChip,
                    seed_phase + 0.4,
                );
                self.spawn_directional_sparks(
                    *position,
                    inward,
                    0.95,
                    10,
                    16.5,
                    0.070,
                    12,
                    IMPACT_FLASH_IVORY,
                    seed_phase + 0.7,
                );
                self.rings.push(ShockRing {
                    pos: *position,
                    radius: 0.32,
                    thickness: 0.085,
                    expand_speed: 11.5,
                    ttl: 13,
                    max_ttl: 13,
                    is_gold: false,
                    accent_color: Some(att_pal.ring),
                });
                self.rings.push(ShockRing {
                    pos: *position,
                    radius: 0.20,
                    thickness: 0.06,
                    expand_speed: 9.0,
                    ttl: 10,
                    max_ttl: 10,
                    is_gold: false,
                    accent_color: Some(IMPACT_FLASH_IVORY),
                });
                let dmg_display = damage.round().max(1.0);
                self.push_callout_non_overlapping(
                    format!("-{dmg_display:.0}"),
                    [position[0], position[1] + 0.72],
                    24,
                    CalloutKind::Damage,
                );
            }
            SimEvent::Enraged {
                runner_id,
                position,
                ..
            } => {
                self.shake_intensity = self.shake_intensity.max(self.feel.enrage_camera_shake);
                self.trigger_orb_jitter(
                    runner_id,
                    [0.0, 1.0],
                    self.feel.heavy_hit_orb_jitter_m,
                    self.feel.heavy_hit_orb_jitter_frames,
                );
                self.spawn_burst(
                    *position,
                    14,
                    9.5,
                    0.19,
                    26,
                    ParticleKind::ParrySpark,
                    seed_phase,
                );
                self.rings.push(ShockRing {
                    pos: *position,
                    radius: 0.52,
                    thickness: 0.11,
                    expand_speed: 9.5,
                    ttl: 22,
                    max_ttl: 22,
                    is_gold: false,
                    accent_color: Some(BADGE_ELIM_RED),
                });
                self.rings.push(ShockRing {
                    pos: *position,
                    radius: 0.34,
                    thickness: 0.08,
                    expand_speed: 12.0,
                    ttl: 18,
                    max_ttl: 18,
                    is_gold: false,
                    accent_color: Some(GOLD_ACCENT),
                });
                self.push_callout_non_overlapping(
                    String::from("PHASE 2!"),
                    [position[0], position[1] + 1.05],
                    54,
                    CalloutKind::Enrage,
                );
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
        let available = self.particle_cap.saturating_sub(self.particles.len());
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
                color: None,
            });
        }
    }

    #[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
    fn spawn_directional_sparks(
        &mut self,
        origin: [f32; 2],
        dir: [f32; 2],
        half_spread_rad: f32,
        count: usize,
        speed: f32,
        radius: f32,
        ttl: u16,
        color: LinearColor,
        phase: f32,
    ) {
        let available = self.particle_cap.saturating_sub(self.particles.len());
        let to_spawn = count.min(available);
        let base_angle = dir[1].atan2(dir[0]);
        let denom = count.saturating_sub(1).max(1) as f32;
        for i in 0..to_spawn {
            let u = if count <= 1 {
                0.0
            } else {
                (i as f32 / denom) * 2.0 - 1.0
            };
            let jitter = ((phase + i as f32 * 2.17).sin()) * 0.14;
            let angle = base_angle + u * half_spread_rad + jitter;
            let spd_var = 0.68 + 0.58 * ((phase * 1.9 + i as f32 * 1.73).cos().abs());
            self.particles.push(Particle {
                pos: origin,
                vel: [angle.cos() * speed * spd_var, angle.sin() * speed * spd_var],
                radius,
                ttl,
                max_ttl: ttl,
                kind: ParticleKind::DirectionalSpark,
                color: Some(color),
            });
        }
    }

    /// Deterministically separates newly spawned callouts using AABB bounding-box overlap checks
    /// so concurrent `-DMG` and `KO!` labels stack cleanly without overlapping.
    fn push_callout_non_overlapping(
        &mut self,
        text: String,
        base_pos: [f32; 2],
        ttl: u16,
        kind: CalloutKind,
    ) {
        if self.callouts.len() >= self.callout_cap {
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

fn normalize_dir_or(v: [f32; 2], fallback: [f32; 2]) -> [f32; 2] {
    let len = v[0].hypot(v[1]);
    if len.is_finite() && len > 1e-4 {
        [v[0] / len, v[1] / len]
    } else {
        fallback
    }
}

fn body_dir_or(snap: &RenderSnapshot, from_id: &str, to_id: &str, fallback: [f32; 2]) -> [f32; 2] {
    let Some(a) = snap.bodies.iter().find(|b| b.id == from_id) else {
        return fallback;
    };
    let Some(b) = snap.bodies.iter().find(|b| b.id == to_id) else {
        return fallback;
    };
    let dx = b.position[0] - a.position[0];
    let dy = b.position[1] - a.position[1];
    let len = dx.hypot(dy);
    if len.is_finite() && len > 1e-4 {
        [dx / len, dy / len]
    } else {
        fallback
    }
}

#[allow(clippy::cast_precision_loss)]
fn estimate_callout_half_extents(text: &str, kind: CalloutKind) -> [f32; 2] {
    let chars = text.chars().count() as f32;
    match kind {
        CalloutKind::Damage | CalloutKind::Heal => [(chars * 0.13 + 0.20).clamp(0.55, 1.3), 0.38],
        CalloutKind::MiniKo | CalloutKind::Enrage => [(chars * 0.18 + 0.30).clamp(1.15, 2.2), 0.52],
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

#[cfg(test)]
mod tests {
    use super::*;
    use sim_core::{
        ArenaPreset, FighterRole, SimulationWorld, UltimateMode, build_duel_match_with_arena,
        starter_weapon_catalog,
    };

    #[test]
    fn ultimate_banner_lines_respect_classic_vs_signature_mode_even_when_idle() {
        let catalog = starter_weapon_catalog();
        let expected: [(&str, &str, &str); 8] = [
            ("titan_bow", "ARROW VOLLEY!", "CYCLONE VOLLEY!"),
            ("primal_spear", "IMPALE CHARGE!", "TRIPLE SKEWER!"),
            (
                "colosseum_gladius",
                "ROAR OF THE COLOSSEUM!",
                "GLADIATOR CRESCENT!",
            ),
            ("demon_katana", "PHANTOM FLURRY!", "IAIDO FLASH CUT!"),
            ("dragon_slayer", "COLOSSUS CLEAVE!", "SEISMIC CLEAVE!"),
            ("aegis_shield", "AEGIS BASTION!", "AEGIS BASTION NOVA!"),
            ("arcane_wand", "ARCANE BARRAGE!", "STARFALL RICOCHET!"),
            (
                "executioner_axe",
                "GUILLOTINE SWING!",
                "GUILLOTINE RAMPAGE!",
            ),
        ];

        for (weapon_id, classic_head, sig_head) in expected {
            let weapon = catalog
                .iter()
                .find(|w| w.id == weapon_id)
                .cloned()
                .expect("starter weapon exists");
            let cfg = ContestantConfig {
                id: weapon_id.to_owned(),
                spawn_node_id: "spawn_west".to_owned(),
                weapon,
                ultimate_override: None,
                team_id: None,
                role: FighterRole::Normal,
                overrides: None,
            };

            let (c_head, c_sub) =
                format_ultimate_banner_lines_for_mode(Some(&cfg), UltimateMode::Classic);
            assert_eq!(c_head, classic_head, "{weapon_id} classic headline");
            assert_ne!(c_sub, "");

            let (s_head, s_sub) =
                format_ultimate_banner_lines_for_mode(Some(&cfg), UltimateMode::Signature);
            assert_eq!(s_head, sig_head, "{weapon_id} signature headline");
            assert_ne!(s_sub, "");
        }

        // Tick-0 idle snapshot in Signature mode must propagate `ultimate_mode = Signature`.
        let mut duel = build_duel_match_with_arena(
            80_046,
            "titan_bow",
            "primal_spear",
            ArenaPreset::ChamferedSquare,
        )
        .expect("valid duel");
        duel.rules.ultimates_enabled = true;
        duel.rules.ultimate_mode = UltimateMode::Signature;
        let world = SimulationWorld::try_new(&duel).expect("world");
        let snap0 = world.snapshot();
        assert_eq!(snap0.ultimate_mode, UltimateMode::Signature);
        assert_eq!(snap0.signature_effects.len(), 0);
    }
}
