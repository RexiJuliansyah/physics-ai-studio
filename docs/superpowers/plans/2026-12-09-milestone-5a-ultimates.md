# Milestone 5A — Toggleable Ultimate Skill System, HUD `ULT` Bar, Aura 2D & SFX Ultimate Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the deterministic, toggleable Ultimate Skill system (`MatchRules`, `ultimate_override`, Ultimate Gauge `0..=100`, Rhai `on_ultimate`/`on_ultimate_end`, Seed Hunter comeback bonus), conditional HUD `ULT` bar, flat 2D concentric gold aura, `ULTIMATE!` callout & bronze-gong SFX, and CLI `--ultimates on|off` overrides with full AC-5 verification.

**Architecture:** All simulation state, gauge charging, activation/expiry transitions, and Rhai hooks stay 100% headless and deterministic inside `sim-core` using `BTreeMap`/`BTreeSet` iteration and `#[serde(default)]` schema extensions for full backward compatibility. `sim-render` reads per-body `ultimate_enabled` / `ultimate_gauge` / `ultimate_active_ticks` and `SimEvent::UltimateActivated` / `UltimateEnded` purely from `RenderSnapshot` to conditionally draw the Row 4 `ULT` bar, concentric flat 2D gold aura, clamped callouts, and bronze-gong SFX within `DESIGN.md` non-neon *Ancient Stone Colosseum* tokens. `sim-cli` layers an optional `--ultimates on|off` flag onto `hunt` and `render`.

**Tech Stack:** Rust (Edition 2024), `rapier2d` (`enhanced-determinism`), `rhai` (`sync`, `no_time`), `serde` / `serde_json`, `schemars`, `sha2`, `rayon`, `wgpu`, `hound`, `clap`, `ffmpeg` CLI pipe. Zero new Cargo dependencies.

**Spec:** `docs/FSD.md` (Modules F2, F3, F4, F5 & AC-5), `docs/ARCHITECTURE.md` (Sections 6 & 7), `DESIGN.md` (Export Video Visual Layouts & YAML color tokens), `docs/references/shorts_9x16_target.jpeg`.

## Global Constraints

- Zero new Cargo crates added to root or member `Cargo.toml`.
- `crates/sim-core` remains 100% headless (no GPU, windowing, UI, or disk I/O dependencies).
- Workspace lints enforced: `#![forbid(unsafe_code)]`, `unwrap_used = "deny"`, `expect_used = "deny"`, `panic = "deny"`, `clippy::pedantic = "warn"`.
- Zero `HashMap` / `HashSet` iteration in `sim-core`; use `BTreeMap` / `BTreeSet` exclusively.
- Fixed timestep `FIXED_DT = 1.0 / 60.0`, `PIXELS_PER_METER = 40.0`, Rhai `SCRIPT_MAX_OPERATIONS = 5_000`.
- All new JSON schema fields use `#[serde(default)]` so legacy configs omitting `rules`, `ultimate_override`, `passive`, or `ultimate` deserialize cleanly with `ultimates_enabled = false` and bit-identical SHA-256 hashes when ultimates are OFF.
- Strictly non-neon *Ancient Stone Colosseum* tokens (`DESIGN.md`); `ULT` bar is completely hidden when `ultimate_enabled == false`; 9:16 bottom safe zone (`y >= 1498`) remains 100% unobstructed `#16191E`.

## Review Focus

1. **Legacy JSON with `--ultimates on`:** A legacy JSON file omitting `weapon.ultimate` must still charge and trigger cleanly with default `UltimateSkillSpec` parameters when `--ultimates on` is passed, and gracefully skip missing `on_ultimate`/`on_ultimate_end` hooks without warnings or panics.
2. **Elimination during active ultimate:** If a fighter reaches `hp <= 0.0` while `ultimate_active_ticks > 0`, `SimulationWorld` must clear `ultimate_active_ticks`, emit `SimEvent::UltimateEnded`, and invoke `on_ultimate_end` without infinite recursion into `eliminate_runner`.
3. **Asymmetric Boss Mode (`ultimate_override`):** Setting `rules.ultimates_enabled = false` with one contestant having `ultimate_override = Some(true)` (and the reverse: global `true` with one contestant `Some(false)`) must isolate gauge charging, activation, and HUD `ULT` bar visibility strictly per contestant.
4. **Malicious/faulting `on_ultimate` script & negative-zero hashing:** An infinite loop or `NaN`/`Inf` in `on_ultimate` / `on_ultimate_end` must abort at `5_000` ops, emit a `ScriptDiagnostic`, disable only that fighter's script, keep all coordinates finite, and preserve determinism; `-0.0_f32` in `ultimate_gauge` must normalize to `+0.0_f32` in `canonical_bytes()`.
5. **9:16 Safe-Zone & Row 1 Long Name Spacing:** Active gold aura, `ULTIMATE!` callout, 4-row HUD card (`ULT` bar visible), long names (e.g., `EXECUTIONER AXE`), and `shake_intensity = 1.0` must never overlap Row 1 `DMG` text or leak a single pixel into `y >= 1498` in 9:16 or into the arena in 16:9.

---

## File Map

| File | Responsibility |
| :--- | :--- |
| `crates/sim-core/src/schema.rs` | Add `MatchRules`, `PassiveSkillSpec`, `UltimateSkillSpec`, `ContestantConfig.ultimate_override`, `WeaponConfig.passive`/`ultimate`, helper `effective_ultimate_enabled()`, default constants, and update `DRAGON_GREATSWORD_SCRIPT` (*Colossus Cleave*) & `DEMON_KATANA_SCRIPT` (*Phantom Flurry*) |
| `crates/sim-core/src/prefab.rs` | Validate `UltimateSkillSpec` bounds (`duration_ticks in 1..=3600`, finite gauge rates in `0.0..=100.0`) inside `validate_weapon_for_contestant` |
| `crates/sim-core/src/script.rs` | Add `ScriptHook::OnUltimate` / `OnUltimateEnd`, `add_move_impulse` (`MAX_SCRIPT_SELF_IMPULSE = 35.0`), `ScriptStateSnapshot` ultimate fields & Rhai getters |
| `crates/sim-core/src/snapshot.rs` | Add `BodySnapshot` ultimate fields, `SimEvent::UltimateActivated` / `UltimateEnded`, `MatchStats` ultimate counters, and canonical SHA-256 byte encoding |
| `crates/sim-core/src/world.rs` | Implement deterministic per-runner ultimate state machine, gauge charge on Parry/Impact/Damage Taken, activation/expiry + elimination cleanup, and `self_impulse` execution |
| `crates/sim-core/src/hunter.rs` | Add `SeedReport.ultimate_activations`, `ScoreInput.ultimate_activations` / `winner_comeback_ultimate`, low-HP comeback tracking in `evaluate_seed`, bounded comeback bonus in `score_and_classify` (`0.0..=100.0`) |
| `crates/sim-core/src/lib.rs` | Re-export `MatchRules`, `PassiveSkillSpec`, `UltimateSkillSpec`, `MAX_SCRIPT_SELF_IMPULSE`, and default ultimate constants |
| `assets/arenas/colosseum_mvp.json` | Populate `passive`, `ultimate`, and `on_ultimate` / `on_ultimate_end` in starter scripts while keeping `ultimates_enabled` OFF by default |
| `crates/sim-core/tests/ultimates.rs` | New AC-5 test suite (legacy JSON compat, OFF/ON determinism, Boss Mode overrides, Rhai fail-safe, Seed Hunter comeback bonus, validation) |
| `crates/sim-core/tests/{determinism,combat_telemetry,seed_hunter}.rs` | Update exhaustive struct/enum matches for new fields & `SimEvent` variants |
| `crates/sim-render/src/fx.rs` | Add `CalloutKind::Ultimate`, handle `UltimateActivated` (golden shock rings, spark burst, `ULTIMATE!` non-overlapping callout) & `UltimateEnded` (subtle dust dissipation) |
| `crates/sim-render/src/scene.rs` | Conditional Row 4 `ULT` bar (`#D99B4E` -> `#F2B84B` + `MAX`/`ACTIVE`, hidden when OFF) in 9:16 & 16:9, improved Row 1 spacing for long weapon names, flat 2D concentric gold aura when `ultimate_active_ticks > 0` |
| `crates/sim-render/src/audio.rs` | Synthesize deterministic clip-free warm bronze gong + metallic accent for `SimEvent::UltimateActivated` and handle `UltimateEnded` |
| `crates/sim-render/tests/offscreen_render.rs` | Add tests for conditional `ULT` bar visibility, concentric aura, 9:16 bottom safe zone (`y >= 1498`) in ON/OFF modes, long name fit, and deterministic `UltimateActivated` SFX |
| `crates/sim-cli/src/main.rs` | Add `ToggleArg` (`on`/`off`) and `--ultimates <on|off>` override flag on `sim-cli hunt` and `sim-cli render` |
| `crates/sim-cli/tests/{cli_commands,cli_render}.rs` | Add CLI integration tests for `--ultimates on` and `--ultimates off` on `hunt` and `render` (verified via `ffprobe`) |
| `CHANGELOG.md` | Document Milestone 5A deliverables and verification evidence |

---

### Task 1: Schema Contracts, Validation & Backward Compatibility (`sim-core`)

**Files:**
- Modify: `crates/sim-core/src/schema.rs`
- Modify: `crates/sim-core/src/prefab.rs:562-614`
- Modify: `crates/sim-core/src/lib.rs`
- Modify: `assets/arenas/colosseum_mvp.json`
- Test: `crates/sim-core/tests/ultimates.rs` (new)

**Interfaces:**
- Produces:
  - `MatchRules { pub ultimates_enabled: bool }` (`Default` -> `false`) on `MatchConfig { #[serde(default)] pub rules: MatchRules, .. }`
  - `ContestantConfig { #[serde(default)] pub ultimate_override: Option<bool>, .. }` + `ContestantConfig::effective_ultimate_enabled(&self, rules: &MatchRules) -> bool`
  - `PassiveSkillSpec { pub name: String, #[serde(default)] pub hud_tag: Option<String> }`
  - `UltimateSkillSpec { pub name: String, #[serde(default)] pub hud_label: Option<String>, pub duration_ticks: u32, pub gauge_per_parry: f32, pub gauge_per_impact: f32, pub gauge_per_damage_taken: f32 }` + `Default` (`duration_ticks = 180`, `gauge_per_parry = 18.0`, `gauge_per_impact = 22.0`, `gauge_per_damage_taken = 1.1`)
  - `WeaponConfig { #[serde(default)] pub passive: Option<PassiveSkillSpec>, #[serde(default)] pub ultimate: Option<UltimateSkillSpec>, .. }`

- [ ] **Step 1: Write failing schema & validation tests in `crates/sim-core/tests/ultimates.rs`**
  - Test strict pre-M5 legacy JSON (without `rules`, `ultimate_override`, `passive`, `ultimate`) deserializes cleanly with `rules.ultimates_enabled == false`, `ultimate_override == None`.
  - Test `ContestantConfig::effective_ultimate_enabled` truth table (`None` inherits global; `Some(true|false)` overrides global).
  - Test `validate_match_config` rejects `duration_ticks == 0`, `duration_ticks > 3_600`, negative or `NaN` gauge rates with `SimError::InvalidContestant`.
  - Test `match_config_schema()` and `weapon_config_schema()` serialize cleanly and include `ultimates_enabled` and `ultimate_override`.
- [ ] **Step 2: Run `cargo test -p sim-core --test ultimates` and verify compilation failure**
- [ ] **Step 3: Implement schema structs, starter scripts (`Phantom Flurry` & `Colossus Cleave`), validation, re-exports, and update `assets/arenas/colosseum_mvp.json`**
- [ ] **Step 4: Run `cargo test -p sim-core --test ultimates --test units_and_schema` and verify PASS**

---

### Task 2: Sandboxed Rhai Ultimate Hooks, Deterministic State Machine & Snapshots (`sim-core`)

**Files:**
- Modify: `crates/sim-core/src/script.rs`
- Modify: `crates/sim-core/src/snapshot.rs`
- Modify: `crates/sim-core/src/world.rs`
- Modify: `crates/sim-core/src/lib.rs`
- Modify: `crates/sim-core/tests/determinism.rs`
- Modify: `crates/sim-core/tests/combat_telemetry.rs`
- Modify: `crates/sim-core/tests/ultimates.rs`

**Interfaces:**
- Consumes: Task 1 schema types (`MatchRules`, `UltimateSkillSpec`, `effective_ultimate_enabled`).
- Produces:
  - `ScriptHook::{OnUltimate, OnUltimateEnd}` (`"on_ultimate"`, `"on_ultimate_end"`)
  - `MAX_SCRIPT_SELF_IMPULSE: f32 = 35.0`, `SanitizedScriptActions.self_impulse: f32`, Rhai `ctx.add_move_impulse(force)`, `ctx.ultimate_gauge()`, `ctx.ultimate_active_ticks()`, `ctx.is_ultimate_active()`
  - `BodySnapshot.{ultimate_enabled: bool, ultimate_gauge: f32, ultimate_active_ticks: u32, ultimate_activations: u32}`
  - `SimEvent::UltimateActivated { tick, runner_id, ultimate_name, duration_ticks, position }` (canonical tag `6`)
  - `SimEvent::UltimateEnded { tick, runner_id, position }` (canonical tag `7`)
  - `MatchStats.{total_ultimate_activations: u32, ultimate_activations_by_runner: BTreeMap<String, u32>}`

- [ ] **Step 1: Write failing AC-5 simulation tests in `crates/sim-core/tests/ultimates.rs`**
  - `legacy_json_without_ultimate_fields_deserializes_and_matches_default_off_hash`: 1,800 ticks OFF produces 0 `UltimateActivated`, `ultimate_gauge == 0.0`, and SHA-256 identical to `default_colosseum_match(48_209)`.
  - `ultimates_on_is_deterministic_and_runs_full_activation_expiry_lifecycle`: dual-thread `seed = 48_243` with `ultimates_enabled = true` yields identical SHA-256 hashes, fires `UltimateActivated` and `UltimateEnded`, mutates and restores temporary buffs.
  - `boss_mode_ultimate_override_enables_only_targeted_contestant`: global OFF + `dragon_slayer.ultimate_override = Some(true)` charges/triggers only `dragon_slayer`; global ON + `demon_katana.ultimate_override = Some(false)` disables only `demon_katana`.
  - `ultimate_rhai_hooks_are_failsafe_on_infinite_loop_and_missing_hooks`: `on_ultimate` infinite loop aborts at `5_000` ops with `ScriptDiagnostic`, non-finite `add_move_impulse(1.0 / 0.0)` sanitized, missing hooks skip cleanly, elimination during active ultimate emits `UltimateEnded` without panic/recursion.
- [ ] **Step 2: Run `cargo test -p sim-core --test ultimates` and verify failure**
- [ ] **Step 3: Implement Rhai hooks (`script.rs`), snapshot/hash encoding (`snapshot.rs`), and deterministic state machine (`world.rs`), and update existing tests (`determinism.rs`, `combat_telemetry.rs`)**
  - Deterministic gauge charging in `resolve_parry` (canonical ID order), `resolve_weapon_impact` (attacker impact + surviving defender damage taken), `resolve_hazard_hit` (surviving runner damage taken).
  - Per-tick `update_ultimates()` after physics substeps in canonical `BTreeMap` runner ID order (decrement active ticks -> `UltimateEnded` + `on_ultimate_end`, else if gauge >= 100.0 -> reset to 0.0, set `duration_ticks`, emit `UltimateActivated` + `on_ultimate`).
  - Elimination cleanup in `eliminate_runner()`: mark eliminated first, then if `ultimate_active_ticks > 0` emit `UltimateEnded` and run `on_ultimate_end` safely without recursion.
  - Guard negative `spin_speed_delta` in `apply_sanitized_actions` so reverting an ultimate speed buff preserves spin direction cleanly.
- [ ] **Step 4: Run `cargo test -p sim-core` and verify all tests PASS**

---

### Task 3: Seed Hunter Comeback Ultimate Bonus (`sim-core`)

**Files:**
- Modify: `crates/sim-core/src/hunter.rs`
- Modify: `crates/sim-core/tests/seed_hunter.rs`
- Modify: `crates/sim-core/tests/ultimates.rs`

**Interfaces:**
- Consumes: Task 2 `SimEvent::UltimateActivated`, `MatchStats.total_ultimate_activations`.
- Produces:
  - `SeedReport.ultimate_activations: u32` (`#[serde(default)]`)
  - `ScoreInput.{ultimate_activations: u32, winner_comeback_ultimate: bool}`
  - Bounded comeback bonus in `score_and_classify` (`+8.0` for low-HP `<= 45%` comeback ultimate winner, `+2.0` if winner had ultimate activations without low-HP comeback; final score strictly clamped `0.0..=100.0`; zero change when `ultimate_activations == 0`).

- [ ] **Step 1: Write failing Seed Hunter AC-5 tests in `crates/sim-core/tests/ultimates.rs`**
  - Verify `score_and_classify` awards higher score when `winner_comeback_ultimate == true` and clamps strictly to `0.0..=100.0`.
  - Verify `hunt_seeds` with `ultimates_enabled = true` is deterministic across 2 runs, records `ultimate_activations > 0` in batch, and keeps all `clutch_score` in `0.0..=100.0`.
- [ ] **Step 2: Run `cargo test -p sim-core --test ultimates --test seed_hunter` and verify failure**
- [ ] **Step 3: Implement `hunter.rs` updates and update `ScoreInput` literals in `seed_hunter.rs`**
- [ ] **Step 4: Run `cargo test -p sim-core` and `cargo clippy -p sim-core --all-targets -- -D warnings` and verify PASS**

---

### Task 4: Conditional HUD `ULT` Bar, Row 1 Spacing, Flat 2D Gold Aura & SFX Ultimate (`sim-render`)

**Files:**
- Modify: `crates/sim-render/src/fx.rs`
- Modify: `crates/sim-render/src/scene.rs`
- Modify: `crates/sim-render/src/audio.rs`
- Test: `crates/sim-render/tests/offscreen_render.rs`

**Interfaces:**
- Consumes: Task 2 `BodySnapshot.{ultimate_enabled, ultimate_gauge, ultimate_active_ticks}`, `SimEvent::{UltimateActivated, UltimateEnded}`.
- Produces:
  - `CalloutKind::Ultimate` (`ULTIMATE!` callout with thick `#1B1917` outline, clamped inside arena band)
  - Conditional Row 4 `ULT` bar in `draw_hud_shorts_9x16` and `draw_hud_widescreen_16x9`: hidden completely when `!body.ultimate_enabled`; when enabled, `#D99B4E` fill while charging, `#F2B84B` + `"MAX"` when full, `#F2B84B` + `"ACTIVE"` when `ultimate_active_ticks > 0`.
  - Improved Row 1 name scaling & `>= 22px` (9:16) / `>= 18px` (16:9) breathing gap before `DMG <n>` for long names (`DRAGON SLAYER`, `EXECUTIONER AXE`).
  - Flat 2D concentric gold aura rings (`#D99B4E` + `#F2B84B` + `#1B1917` subtle rim, strictly non-neon) drawn around fighter body when `ultimate_active_ticks > 0`.
  - Deterministic clip-free warm bronze gong + metallic accent SFX in `AudioTrack::mix_frame_events` for `SimEvent::UltimateActivated`.

- [ ] **Step 1: Write failing `sim-render` tests in `crates/sim-render/tests/offscreen_render.rs`**
  - `ultimate_hud_bar_hidden_when_off_visible_when_on_and_safe_zone_stays_clean`: verify OFF hides `ULT` bar, ON renders `ULT` bar + concentric aura + `ULTIMATE!` callout, 9:16 bottom safe zone `y >= 1498` is 100% `#16191E` under max shake (`1.0`), and long name `EXECUTIONER AXE` renders cleanly in both 9:16 and 16:9.
  - `audio_ultimate_activated_is_deterministic_audible_and_clip_free`: verify identical stereo samples across two tracks, audible peak (`> 0.15`), all finite, valid WAV output.
- [ ] **Step 2: Run `cargo test -p sim-render` and verify failure**
- [ ] **Step 3: Implement `fx.rs`, `scene.rs`, and `audio.rs` updates**
- [ ] **Step 4: Run `cargo test -p sim-render` and `cargo clippy -p sim-render --all-targets -- -D warnings` and verify PASS**

---

### Task 5: CLI `--ultimates <on|off>` Flag, Full Workspace Gate, Demo Render & Changelog

**Files:**
- Modify: `crates/sim-cli/src/main.rs`
- Modify: `crates/sim-cli/tests/cli_commands.rs`
- Modify: `crates/sim-cli/tests/cli_render.rs`
- Modify: `CHANGELOG.md`

**Interfaces:**
- Consumes: Task 1–4 across `sim-core` and `sim-render`.
- Produces:
  - `sim-cli hunt ... [--ultimates on|off]`
  - `sim-cli render ... [--ultimates on|off]`
  - Demo MP4: `out/kurok2d_seed_48243_m5a_ult.mp4` (`seed = 48243`, `9:16`, `--ultimates on`).

- [ ] **Step 1: Write failing CLI integration tests in `crates/sim-cli/tests/cli_commands.rs` and `crates/sim-cli/tests/cli_render.rs`**
  - `cli_hunt_supports_ultimates_on_and_off_override`
  - `cli_render_with_ultimates_on_exports_valid_60fps_mp4_verified_by_ffprobe`
- [ ] **Step 2: Run `cargo test -p sim-cli` and verify failure**
- [ ] **Step 3: Implement `ToggleArg` and `--ultimates` flag wiring in `crates/sim-cli/src/main.rs`**
- [ ] **Step 4: Run full workspace gate:**
  - `cargo fmt --all -- --check`
  - `cargo clippy --workspace --all-targets --all-features -- -D warnings`
  - `cargo test --workspace`
- [ ] **Step 5: Render 9:16 demo MP4 with `--ultimates on` and verify via `ffprobe`:**
  - `cargo run --release -p sim-cli -- render --match assets/arenas/colosseum_mvp.json --seed 48243 --aspect 9:16 --ultimates on --out out/kurok2d_seed_48243_m5a_ult.mp4`
  - Verify `ffprobe`: `h264`, `yuv420p`, `60/1`, `1080x1920`, `aac` 48 kHz stereo.
- [ ] **Step 6: Update `CHANGELOG.md` with Milestone 5A summary and verification results**
