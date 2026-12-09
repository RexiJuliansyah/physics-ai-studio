# FSD.md — Functional Specification Document (Phase 1 MVP)

## 1. Purpose & Scope
This document specifies the exact functional behavior, inputs, outputs, state transitions, error handling, and verifiable acceptance criteria for **Rust 2D Physics AI Studio (Phase 1 MVP)**.

- **In Scope:** Modular prefab arena assembly, deterministic 2D weapon-ball combat (with permanent Passive Skills and toggleable Ultimate Skills), sandboxed Rhai weapon scripting, real-time parameter tuning, headless Seed Hunter ranking, and 16:9 / 9:16 60 FPS FFmpeg MP4 export.
- **Out of Scope (Phase 1):** Freehand polygon drawing, soft-body/fluid physics, cloud rendering, multi-user collaboration, and automated YouTube uploading.

## 2. Actors
- **Creator (Human User):** Prompts arena/weapon configs, tunes physics parameters, inspects Seed Hunter results, and triggers video exports.
- **AI Architect (LLM via Structured Output / MCP):** Produces validated `ArenaConfig` JSON and sandboxed `Rhai` weapon scripts; refines configs based on headless playtest telemetry.

## 3. Functional Modules & User Flows

### Module F1: AI Arena Architect & Modular Prefab Assembly
- **Input:** Natural language prompt (or manual JSON edit) selecting theme, hazards, and weapon roster.
- **Behavior:**
  1. System supplies the auto-generated JSON Schema (`schemars`) of allowed prefabs (`StoneSpawnPit`, `ColosseumRing`, `RotatingIronCog`, `CrumblingPillar`, `SpikePit`, `ChainAnchor`) to the AI.
  2. AI outputs a node graph specifying prefab types, parameters, and port connections (`entry_port` -> `exit_port`).
  3. `sim-core` resolves exact meter coordinates deterministically and runs an overlap/reachability check before spawning bodies.
  4. Left panel renders the resulting **Generated Arena Graph** and highlights any validation warning on the offending node.

### Module F2: Deterministic Weapon-Ball Physics & Combat
- **Input:** Validated `ArenaConfig`, `WeaponRoster`, and integer `seed: u64`.
- **Behavior:**
  1. Simulation steps at a fixed `dt = 1.0 / 60.0` seconds using `rapier2d` (`enhanced-determinism`).
  2. Each Weapon Ball owns a circular body collider and one or more attached weapon colliders rotating at `swing_angular_velocity`.
  3. **Weapon-vs-Weapon Collision (`Parry/Clash`):** Reverses angular velocity direction of both weapons, applies controlled recoil impulse, triggers `on_parry` Rhai hook, increments parry counter, and emits a `Parry` visual/audio event.
  4. **Weapon-vs-Body Collision (`Impact`):** Deducts defender HP, triggers `on_weapon_impact` Rhai hook (enabling infinite scaling such as `+damage`, `+weapon_length`, or `+spin_speed`), triggers hit-stop (1–3 render frames), and emits `Impact` + `ComicText` events.
  5. **Weapon Passive & Toggleable Ultimate Skill System (Milestone 5):**
     - Every weapon has **1 permanent Passive Skill** (always active via Rhai combat/tick hooks, paired with concise display metadata for the Shorts HUD).
     - Each weapon may optionally define **1 Ultimate Skill** controlled by a global match toggle (`MatchRules.ultimates_enabled`, default `false`) and an optional per-contestant override (`ContestantConfig.ultimate_override: Option<bool>`) to support asymmetric **Boss Mode** scenarios. Effective state per contestant is `ultimate_override.unwrap_or(ultimates_enabled)`.
     - **Deterministic Ultimate Gauge (`0.0..=100.0`):** When enabled for a contestant, the gauge charges deterministically from **Parry**, **Impact** (dealt), and **Damage Taken** (no charge accrues while an ultimate is active).
     - **Auto-Trigger & Duration:** Reaching `100.0` immediately consumes the gauge (`0.0`), activates the ultimate for a fixed duration in simulation ticks (`duration_ticks`), emits `SimEvent::UltimateActivated`, and invokes `on_ultimate`. When the tick timer expires (or the contestant is eliminated), the engine emits `SimEvent::UltimateEnded` and invokes `on_ultimate_end`.
  6. **Starter 8-Weapon Roster (`assets/icons/*.svg`):**
     - **Melee (6):** `Demon Katana` (`katana.svg`), `Dragon Slayer` (`piercing-sword.svg`), `Colosseum Gladius` (`gladius.svg`), `Executioner Axe` (`battle-axe.svg`), `Primal Spear` (`stone-spear.svg`), `Aegis Shield` (`rosa-shield.svg`).
     - **Ranged / Projectile (2 — Milestone 5):** `Titan Bow` (`heavy-arrow.svg`), `Arcane Wand` (`crystal-wand.svg`) — supported by lightweight deterministic projectile entities in `sim-core`.
  7. **Elimination:** When `hp <= 0.0`, the entity is marked eliminated, emits debris/dust FX, and is removed from active physics ticks on the next deterministic step.
  8. **Match End:** Ends when `active_runners <= 1` or `elapsed_time >= max_match_seconds` (stalemate).

### Module F3: Sandboxed Rhai Scripting & Parameter Tuning
- **Input:** Rhai script text per weapon preset, skill metadata (1 mandatory Passive Skill + optional Ultimate Skill), match rule toggles (`--ultimates on|off` in CLI; global/per-contestant toggle switch in `sim-studio` Phase 2), and slider adjustments (`mass`, `restitution`, `swing_angular_velocity`, `fx_scale`).
- **Behavior:**
  1. Scripts compile once at match initialization (and re-validate live on edit with syntax diagnostics).
  2. Supported hooks: `on_weapon_impact`, `on_parry`, `on_wall_bounce`, `on_tick`, plus Milestone 5 ultimate hooks `on_ultimate` and `on_ultimate_end`.
  3. All hooks—including `on_ultimate` and `on_ultimate_end`—run under the same strict `5_000`-operation budget and write only to the sanitized `ActionBuffer` (clamped finite values; never direct `rapier2d` handles).
  4. Allowed side-effect API: `spawn_dust(kind, pos)`, `spawn_debris(kind, pos)`, `play_sfx(name)`, `apply_knockback(target, force)`.
  5. Adjusting any slider or toggling ultimates updates the active config and resets preview playback cleanly from tick `0` with the current seed.
  6. All new JSON schema fields (`MatchRules`, `ContestantConfig.ultimate_override`, passive/ultimate metadata) use `#[serde(default)]` to preserve 100% backward compatibility with existing arena and weapon presets.

### Module F4: Fast Headless Auto-Playtester (Seed Hunter)
- **Input:** Current arena + weapon roster, `start_seed: u64`, `batch_count: u32` (default `50`, max `500`), `max_match_seconds: f32`.
- **Behavior:**
  1. Runs `batch_count` headless simulations in parallel across CPU cores via `sim-core` without initializing GPU rendering.
  2. Computes per-seed telemetry: `duration_sec`, `winner_id`, `winner_remaining_hp_pct`, `lead_changes`, `total_parries`, `ultimate_activations`, `stuck_entities`, and `clutch_score` (`0..=100`). When ultimates are enabled, a bounded **comeback ultimate** bonus is awarded to `clutch_score` (still clamped to `0..=100`) if a low-HP contestant triggers an ultimate and swings the match momentum or secures the win.
  3. Classifies each seed with a status label: `BEST DRAMA / CLUTCH`, `Quick Win`, `Early KO`, `Average`, `Stale`, or `Stalemate`.
  4. Populates the bottom **Seed Cards** strip sorted by `clutch_score` descending, updates **Drama Over Time** & **Win Distribution** charts, and loads the selected seed into the main viewport on click.

### Module F5: Offscreen WGPU Render & FFmpeg Export Pipeline
- **Input:** Selected `seed`, format preset (`16:9` 1920x1080 or `9:16` 1080x1920), optional CLI override (`--ultimates on|off`), output directory.
- **Behavior:**
  1. Re-runs `sim-core` deterministically with the selected seed, feeding each tick's `RenderSnapshot` to `sim-render`.
  2. `sim-render` draws cel-shaded arena geometry, drop shadows, persistent crack decals, weapon trails, particles, comic callouts, and diegetic HP/stack/passive overlays into an offscreen `wgpu` texture using the non-neon *Ancient Stone Colosseum* palette defined in `DESIGN.md`.
  3. **Ultimate HUD Visibility Rule:** When ultimate mode is OFF for a contestant (including default `ultimates_enabled = false`), the Ultimate Gauge bar is **completely hidden** (zero visual clutter). When ON, the gauge bar and grounded cel-shaded activation FX (`UltimateActivated` / `UltimateEnded`) render strictly within `DESIGN.md` tokens (Forged Amber `#D99B4E`, Rust Terracotta `#C25B3E`, Impact Spark `#F2B84B`, Ink Outline `#1B1917`—no neon glow).
  4. Streams raw `RGBA8` frame bytes directly to `ffmpeg` stdin at exact 60 FPS and muxes synchronized SFX events into the final `.mp4` (H.264, `yuv420p`).
  5. Displays real-time progress bar (`frame / total_frames`) and final file path (`{arena_slug}_seed_{seed}.mp4`).

## 4. Edge Cases & Fail-Safe Rules
| Failure Scenario | Expected System Behavior |
| :--- | :--- |
| **Rhai Infinite Loop / Heavy Script** | `engine.set_max_operations(5_000)` aborts the hook (including `on_ultimate` / `on_ultimate_end`), logs a warning badge in the editor, disables only that weapon's script for the match, and never panics. |
| **NaN / Infinite Force From Script** | `sim-core` rejects non-finite values and clamps impulses/velocities/gauge deltas via `ActionBuffer` sanitization before applying to `rapier2d`. |
| **Legacy JSON Missing Skill/Rule Fields** | `#[serde(default)]` deserializes missing `MatchRules`, `ultimate_override`, or skill metadata safely (`ultimates_enabled = false`) with zero breaking changes. |
| **Invalid / Overlapping Prefab Graph** | Validator rejects the graph before simulation starts and returns structured error paths to the UI and AI Architect for auto-repair. |
| **Missing `ffmpeg` Binary** | Export button disables gracefully with an actionable inline banner explaining how to install or point to `ffmpeg.exe`. |
| **All Entities Stuck (`velocity < eps` for >5s)** | Headless Seed Hunter flags the seed as `Stale` (score `0`) and reports `bottleneck_prefab_id` in telemetry. |

## 5. Non-Functional Requirements
- **Determinism:** Two runs of the same `ArenaConfig` + `WeaponRoster` + `seed` must yield a bit-identical SHA-256 final state hash across repeated executions on the same machine.
- **Headless Throughput:** Minimum `20x` real-time speed per core for a 6-entity colosseum battle (`>= 50` two-minute seeds evaluated in under 15 seconds on a modern multi-core desktop).
- **Export Quality:** Zero dropped frames; exact `60.00 fps` verified via `ffprobe`.

## 6. Acceptance Criteria (Testable Gates)
- **AC-1 (Determinism):**
  - *Given* a valid colosseum `ArenaConfig` and `seed = 48209`,
  - *When* `sim-core` executes 3,600 ticks twice independently,
  - *Then* the serialized final entity positions, HP values, and state SHA-256 hashes are 100% identical.
- **AC-2 (Rhai Sandbox Safety):**
  - *Given* a weapon script containing `loop {}` or `apply_knockback(target, 1.0 / 0.0)`,
  - *When* the match runs for 600 ticks,
  - *Then* the simulation completes without panicking, logs a structured script error, and keeps all body coordinates finite.
- **AC-3 (Seed Hunter Ranking):**
  - *Given* a batch run of 20 seeds,
  - *When* Seed Hunter finishes,
  - *Then* every seed has a valid `clutch_score` (`0..=100`), a classification tag, and clicking any seed card reproduces the exact match outcome shown on its card.
- **AC-4 (FFmpeg Export Integrity):**
  - *Given* a selected seed and `16:9` (or `9:16`) format,
  - *When* the user triggers Export,
  - *Then* an `.mp4` file is created, and `ffprobe` confirms exact target resolution, `r_frame_rate == 60/1`, and non-zero duration matching the simulated ticks.
- **AC-5 (Passive & Toggleable Ultimate System — Milestone 5):**
  - *Given* a valid `MatchConfig` (including legacy JSON omitting `rules` or `ultimate` fields),
  - *When* run with default settings (`ultimates_enabled = false`),
  - *Then* only permanent Passive Skills execute, no `UltimateActivated` events fire, and `sim-render` completely hides the ultimate gauge bar.
  - *When* run with `--ultimates on` (or `ContestantConfig.ultimate_override = Some(true)` for Boss Mode),
  - *Then* the Ultimate Gauge (`0.0..=100.0`) fills deterministically from Parry, Impact, and Damage Taken, auto-triggers at `100.0` with `SimEvent::UltimateActivated` / `UltimateEnded` across `duration_ticks`, enforces the `5_000`-op & `ActionBuffer` sandbox on `on_ultimate` / `on_ultimate_end`, awards comeback `clutch_score` bonuses in Seed Hunter, and produces bit-identical SHA-256 hashes across independent runs.
