# ARCHITECTURE.md — System Blueprint & Invariants

## 1. Cargo Workspace Dependency DAG
Dependencies strictly flow downward. Cyclic dependencies or upward imports are forbidden.

```text
┌─────────────────────────┐   ┌─────────────────────────┐
│        sim-cli          │   │       sim-studio        │
│ (Phase 1: validate,     │   │ (Phase 2: Dioxus UI,    │
│  schema, hunt, render)  │   │  AI Client, Preview)    │
└───────────┬─────────────┘   └───────────┬─────────────┘
            │ depends on                  │ depends on
            ├──────────────┬──────────────┤
            ▼              ▼              ▼
┌─────────────────────────┐   ┌─────────────────────────┐
│       sim-render        │──▶│        sim-core         │
│ (wgpu, lyon, ffmpeg)    │   │ (rapier2d, rhai, serde) │
└─────────────────────────┘   └─────────────────────────┘
                                           ▲
                    (Phase 3) ┌────────────┴────────────┐
                              │         sim-mcp         │
                              │ (validate/sim/snapshot) │
                              └─────────────────────────┘
```

## 2. Coordinate Space & Unit Invariants
- **Physics World (`sim-core`):** Right-handed Cartesian space in **meters**, `+Y` pointing **up**, gravity configurable (default `0.0` for top-down Colosseum, `-9.81` for vertical drop arenas).
- **Scale Constant:** `PIXELS_PER_METER: f32 = 40.0` (defined once in `sim-core::units`).
- **Render Space (`sim-render` & Canvas):** Screen pixels, `+Y` pointing **down**. Conversion happens exclusively inside `sim-render::camera`—never store pixel coordinates in `sim-core`.

## 3. Determinism Contract (`sim-core`)
1. Enable `rapier2d` feature `enhanced-determinism`.
2. Fixed integration step: `FIXED_DT: f32 = 1.0 / 60.0` (never pass wall-clock delta into physics).
3. All entity registries, prefab maps, and event queues must use `BTreeMap` / `BTreeSet` or sorted `Vec` (zero `HashMap` iteration).
4. All randomness flows through a single seeded PRNG (`rand_chacha::ChaCha8Rng::seed_from_u64(seed)`).

## 4. Data Flow Between Crates
- **Core -> Render/UI:** `sim-core` emits an immutable `RenderSnapshot` per tick containing flat arrays of body transforms, weapon blade poses, HP/stack counters, passive display tags, ultimate gauge/active-tick state (when enabled), active decals, and discrete `SimEvent`s (`Parry`, `Impact`, `Eliminated`, `ComicText`, `PlaySfx`, `UltimateActivated`, `UltimateEnded`).
- **UI Preview vs. Final Export:**
  - *Interactive Preview (Phase 2 target):* The planned workbench will consume lightweight `RenderSnapshot` frames for snappy playback and scrubber seeking.
  - *Final Export:* `sim-render` drives `sim-core` headless offscreen via `wgpu`, reads back aligned `RGBA8` texture rows (stripping `COPY_BYTES_PER_ROW_ALIGNMENT` padding), and pipes raw bytes into `ffmpeg` stdin.
  - *Visual Invariant (`DESIGN.md`):* All HUD elements and skill FX strictly use the non-neon *Ancient Stone Colosseum* palette; when ultimate mode is OFF for a contestant, `sim-render` hides the ultimate gauge bar completely.

### Batch export and replay

The CLI resolves a relative weapon `script_path` beside the match JSON first, then from ancestor directories containing `Cargo.toml` or `assets/`. Tournament and raid presets select built-in weapons by ID. Their BGM and voice-bank paths are CLI arguments.

Before physics starts, the arena validator checks the interior of closed boundaries. Match validation uses each runner's scaled body radius and tests straight paths or a bounded 64 by 64 flood-fill around cog obstacles. It checks clearance along each grid edge as well as at each endpoint.

Tournament and raid exports store versioned SHA-256 fingerprints under `.render-cache/` in the output directory. Long-form scenes and vertical Shorts have separate entries. Resume checks the requested input fingerprint and probes both streams. Missing metadata causes a fresh render. The audio fingerprint covers the BGM bytes and the sorted WAV bank, including clips chosen during combat.

## 5. Rhai Sandbox Model
- Single `rhai::Engine` configured with `set_max_operations(5_000)`, `set_max_call_levels(8)`, and `set_max_expr_depths(16, 8)`.
- Supported weapon lifecycle hooks: `on_weapon_impact`, `on_parry`, `on_wall_bounce`, `on_tick`, plus Milestone 5 ultimate hooks `on_ultimate` and `on_ultimate_end`.
- Scripts mutate a bounded `ActionBuffer` (never direct `rapier2d` handles); `sim-core` validates, clamps finite values, and applies buffered actions in deterministic entity-ID order at the end of the substep.

## 6. Weapon Passive & Toggleable Ultimate Skill System (Milestone 5)

### 6.1 Schema Contracts & Backward Compatibility
All Milestone 5 schema additions use `#[serde(default)]` so existing Phase 1 arena/weapon JSON files remain 100% valid without migration:
- **`MatchRules` (on `MatchConfig`):**
  - `#[serde(default)] pub ultimates_enabled: bool` — global match toggle, defaults to `false`.
- **`ContestantConfig`:**
  - `#[serde(default)] pub ultimate_override: Option<bool>` — per-contestant override for asymmetric **Boss Mode** (e.g., 1 Boss with `Some(true)` vs. challengers with `None`/`Some(false)`). Effective flag: `contestant.ultimate_override.unwrap_or(match_config.rules.ultimates_enabled)`.
- **`WeaponConfig`:**
  - **Passive Skill (Mandatory):** Every weapon defines 1 permanent passive skill (concise display metadata for the Shorts HUD—name + short tag—backed by standard Rhai hooks; `#[serde(default)]` fallback preserves legacy JSON compatibility).
  - **Ultimate Skill (Optional):** `#[serde(default)] pub ultimate: Option<UltimateSkillSpec>` specifying display name, short HUD label, `duration_ticks: u32`, and deterministic gauge parameters, paired with Rhai hooks `on_ultimate` and `on_ultimate_end`.

### 6.2 Deterministic Ultimate Gauge & Lifecycle (`sim-core`)
- **State:** Per-runner `ultimate_gauge: f32` clamped to `0.0..=100.0` and `ultimate_active_ticks: u32`, updated strictly in canonical entity-ID order (zero `HashMap` iteration).
- **Charge Sources:** When a contestant's effective ultimate flag is `true` and `ultimate_active_ticks == 0`, the gauge increases deterministically on **Parry**, **Impact** (dealt), and **Damage Taken**. When `false`, gauge stays `0.0` and ultimate hooks never execute.
- **Trigger & Expiry:**
  1. On `ultimate_gauge >= 100.0`, reset `ultimate_gauge = 0.0`, set `ultimate_active_ticks = duration_ticks`, emit `SimEvent::UltimateActivated`, and invoke Rhai `on_ultimate` (bounded by `5_000` ops + `ActionBuffer` sanitization).
  2. Each fixed tick decrements `ultimate_active_ticks`. On reaching `0` (or upon runner elimination), emit `SimEvent::UltimateEnded` and invoke Rhai `on_ultimate_end` under the same sandbox limits.

### 6.3 Starter 8-Weapon Roster & Deterministic Projectiles
Milestone 5 expands the canonical starter roster to **8 weapons** (mapped 1:1 to `assets/icons/*.svg` for HUD cards and 8-slot tournament brackets):
- **Melee (6):**
  1. `Demon Katana` (`assets/icons/katana.svg`)
  2. `Dragon Slayer` (`assets/icons/piercing-sword.svg`)
  3. `Colosseum Gladius` (`assets/icons/gladius.svg`)
  4. `Executioner Axe` (`assets/icons/battle-axe.svg`)
  5. `Primal Spear` (`assets/icons/stone-spear.svg`)
  6. `Aegis Shield` (`assets/icons/rosa-shield.svg`)
- **Ranged / Projectile (2):**
  7. `Titan Bow` (`assets/icons/heavy-arrow.svg`)
  8. `Arcane Wand` (`assets/icons/crystal-wand.svg`)
- **Projectile Determinism (`sim-core`):** Ranged weapons spawn lightweight, bounded deterministic projectile entities stored in `BTreeMap` by monotonic ID, stepped in canonical ID order at `FIXED_DT`, sanitized against non-finite velocities, and included in `RenderSnapshot` and canonical SHA-256 hashing.

### 6.4 Seed Hunter, CLI & Studio Integration
- **Seed Hunter (`sim-core::hunter`):** Tracks ultimate activations per seed and awards a bounded **comeback ultimate** bonus to `clutch_score` (clamped `0.0..=100.0`) when a low-HP contestant activates an ultimate and swings match momentum or wins.
- **CLI (`sim-cli`):** Adds `--ultimates on|off` to `hunt` and `render` to override `MatchRules.ultimates_enabled` at invocation time.
- **Desktop Studio (`sim-studio`, Phase 2):** Exposes a global Ultimates toggle switch in the workbench controls alongside optional per-contestant Boss Mode overrides in the Weapon Roster panel.

## 7. Delivery Roadmap

| Stage | Status | Delivered scope or target |
| --- | --- | --- |
| M1 through M4 | Shipped in CLI | Prefab validation, deterministic combat, Rhai sandbox, parallel Seed Hunter, offscreen 60 FPS MP4 export with synchronized SFX. |
| M4.5 | Shipped in CLI | Vertical 9:16 Shorts, safe-zone HUD, slash trails, hit-stop and BGM mixing. |
| M5 | Shipped in CLI | Eight starter weapons with passives, ranged projectiles, configurable Classic Ultimates and eight Signature Ultimates. |
| Tournament and Boss Raid | Shipped in CLI | 16:9 tournament bracket and Boss Raid with 1 to 12 waves and 1 to 8 raiders per wave, standalone Shorts, chapters, resumable segments and Kuro-Neko voice-over. |
| Phase 2 | Planned | The current `sim-studio` executable is a placeholder. The target is a Dioxus workbench with live preview, arena and weapon editors, Seed Hunter and export controls. |
| Phase 3 | Planned | MCP server for AI-assisted validation, headless playtesting and snapshot inspection. |
