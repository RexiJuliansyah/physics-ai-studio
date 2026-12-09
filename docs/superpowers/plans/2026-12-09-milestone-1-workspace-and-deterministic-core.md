# Milestone 1: Workspace Scaffolding & Deterministic Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Establish the Rust Edition 2024 Cargo workspace (`sim-core`, `sim-render`, `sim-studio`, `sim-cli`), implement the headless deterministic physics core (`rapier2d` with `enhanced-determinism`, `BTreeMap`/`BTreeSet`, `ChaCha8Rng`, modular prefab port-snapping validator, JSON Schema export, canonical SHA-256 state hashing), and verify AC-1 determinism over 3,600 ticks at `seed = 48209`.

**Architecture:** Dependencies flow strictly downward (`sim-cli` & `sim-studio` -> `sim-render` -> `sim-core`). `sim-core` stays 100% headless with zero GPU/UI dependencies and zero `HashMap` iteration. Arenas are assembled strictly from validated modular prefabs (`ColosseumRing`, `StoneSpawnPit`, `RotatingIronCog`) resolved through port-snapping before spawning into Rapier2D.

**Tech Stack:** Rust Edition 2024 (workspace MSRV `1.88`, verified toolchain `rustc 1.100.1`), `rapier2d = "0.36"` (`enhanced-determinism`, `serde-serialize`), `serde = "1.0"`, `serde_json = "1.0"`, `schemars = "1.2"`, `rand = "0.10"`, `rand_chacha = "0.10"`, `sha2 = "0.11"`, `thiserror = "2.0"`, `clap = "4.6"`, `anyhow = "1.0"`.

**Spec:** `AGENTS.md`, `docs/FSD.md`, `docs/ARCHITECTURE.md`, `docs/phase1_mvp_tech_spec.md`, `clippy.toml`.

## Global Constraints

- Rust Edition 2024 across all workspace crates; `[workspace.lints.clippy]` must deny `unwrap_used`, `expect_used`, `panic`, and `dbg_macro` in production code (aligned with root `clippy.toml`).
- `crates/sim-core` MUST have zero GPU, windowing, Dioxus, or UI dependencies and never use `.unwrap()` / `.expect()` / panicking indexing in production paths.
- `PIXELS_PER_METER: f32 = 40.0`, `FIXED_DT: f32 = 1.0 / 60.0`, `SUBSTEPS_PER_TICK: u32 = 2` (`SUBSTEP_DT = 1.0 / 120.0`), `MAX_LINEAR_SPEED: f32 = 35.0`, `MAX_ANGULAR_SPEED: f32 = 45.0`.
- Zero `HashMap` / `HashSet` in simulation state or iteration paths; use `BTreeMap` / `BTreeSet` exclusively.
- Single seeded PRNG (`rand_chacha::ChaCha8Rng::seed_from_u64(seed)`) inside `SimulationWorld`.
- All arena/weapon/match config structs derive `Serialize, Deserialize, JsonSchema`.
- Full workspace gate (`cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo test --workspace`) must pass cleanly before completion, and `CHANGELOG.md` must be updated.

## Review Focus

- **Non-finite floats (`NaN`, `±Inf`) or negative zero (`-0.0`)** in config fields or physics readouts: validator must reject non-finite/non-positive config dimensions with `SimError`, and canonical hashing must normalize `-0.0_f32` to `+0.0_f32` before `to_bits()`.
- **Cyclic, disconnected, or mismatched port connections** (`Entry -> Entry`, `Exit -> Exit`, unknown port name, or cycle in `PortConnection`s): validator must return structured `SimError` without infinite recursion or panic.
- **Interior prefabs colliding with `ColosseumRing` walls** or overlapping each other (`StoneSpawnPit` vs `RotatingIronCog`): validator must detect both solid-solid overlap and ring-wall intersection before spawning Rapier bodies.
- **Trivial/vacuous determinism tests** where bodies never move or collide: AC-1 test must verify actual non-zero displacement/rotation over 3,600 ticks across two independent threads and verify that different seeds diverge.
- **Invalid contestant spawn references** (missing `StoneSpawnPit`, contestant body radius exceeding spawn pit radius, duplicate contestant IDs, or zero/negative mass): `validate_match_config` must reject them cleanly before physics initialization.

---

## File Map

| File | Responsibility |
| :--- | :--- |
| `Cargo.toml` | Workspace manifest (Edition 2024, members, `[workspace.dependencies]`, `[workspace.lints]`). |
| `crates/sim-core/Cargo.toml` | Headless core dependencies (`rapier2d`, `serde`, `serde_json`, `schemars`, `rand`, `rand_chacha`, `sha2`, `thiserror`). |
| `crates/sim-core/src/lib.rs` | Crate root documentation, module declarations, curated public re-exports. |
| `crates/sim-core/src/units.rs` | Physics constants (`PIXELS_PER_METER`, `FIXED_DT`, substep & clamp constants) and `sanitize_finite`. |
| `crates/sim-core/src/error.rs` | `SimError` (`thiserror::Error`, `Send + Sync + 'static`). |
| `crates/sim-core/src/schema.rs` | `ArenaConfig`, `WeaponConfig`, `MatchConfig`, `PrefabKind`, `PrefabNode`, `PortConnection`, and `schemars` generators. |
| `crates/sim-core/src/prefab.rs` | Port specifications, topological port-snapping resolver, bounds & overlap validator (`validate_and_compile_arena`, `validate_match_config`). |
| `crates/sim-core/src/snapshot.rs` | `RenderSnapshot`, `BodySnapshot`, `PrefabSnapshot`, canonical little-endian byte serializer, `state_hash_sha256`. |
| `crates/sim-core/src/world.rs` | Deterministic `SimulationWorld` (`rapier2d`, `ChaCha8Rng`, `BTreeMap` registries, substep loop, velocity clamping). |
| `crates/sim-core/tests/determinism.rs` | Integration tests for AC-1 (`determinism_hash_match` at 3,600 ticks, `seed = 48209`), seed divergence, and schema/prefab validation. |
| `crates/sim-render/Cargo.toml` & `src/lib.rs` | Minimal Phase 1 M1 stub crate depending on `sim-core` (`AspectRatio`, `RenderConfig`, `validate_snapshot`). |
| `crates/sim-studio/Cargo.toml` & `src/main.rs` | Minimal Phase 2 placeholder binary depending on `sim-core` & `sim-render`. |
| `crates/sim-cli/Cargo.toml` & `src/main.rs` | CLI with `schema --out <dir>` and `validate --match <path>` subcommands + CLI tests. |
| `assets/arenas/colosseum_mvp.json` | Canonical Colosseum `MatchConfig` fixture for `sim-cli validate` and tests. |
| `CHANGELOG.md` | Append Milestone 1 entry under `[Unreleased]`. |

---

### Task 1: Workspace Manifest & Crate Scaffolding

**Files:**
- Create: `Cargo.toml`
- Create: `crates/sim-core/Cargo.toml`
- Create: `crates/sim-core/src/lib.rs`
- Create: `crates/sim-render/Cargo.toml`
- Create: `crates/sim-render/src/lib.rs`
- Create: `crates/sim-studio/Cargo.toml`
- Create: `crates/sim-studio/src/main.rs`
- Create: `crates/sim-cli/Cargo.toml`
- Create: `crates/sim-cli/src/main.rs`

**Interfaces:**
- Produces: Compilable Cargo workspace with `[workspace.lints.clippy]` denying `unwrap_used`, `expect_used`, `panic`, `dbg_macro`, and warning on `pedantic` + `indexing_slicing`.

- [ ] **Step 1: Create root `Cargo.toml` and minimal crate manifests/entrypoints**
  Pin workspace dependencies (`rapier2d = { version = "0.36", features = ["enhanced-determinism", "serde-serialize"] }`, `serde = { version = "1.0", features = ["derive"] }`, `serde_json = "1.0"`, `schemars = "1.2"`, `rand = "0.10"`, `rand_chacha = "0.10"`, `sha2 = "0.11"`, `thiserror = "2.0"`, `clap = { version = "4.6", features = ["derive"] }`, `anyhow = "1.0"`). Set `[lints] workspace = true` in every member crate.

- [ ] **Step 2: Verify workspace compiles cleanly**
  Run: `cargo check --workspace --all-targets`
  Expected: Exit 0, zero warnings.

---

### Task 2: Units, Error Types, and AI-Ready Schemas (`sim-core`)

**Files:**
- Create: `crates/sim-core/src/units.rs`
- Create: `crates/sim-core/src/error.rs`
- Create: `crates/sim-core/src/schema.rs`
- Modify: `crates/sim-core/src/lib.rs`

**Interfaces:**
- Produces:
  - `units::{PIXELS_PER_METER, FIXED_DT, SUBSTEPS_PER_TICK, SUBSTEP_DT, MAX_LINEAR_SPEED, MAX_ANGULAR_SPEED, sanitize_finite}`
  - `error::SimError`
  - `schema::{ArenaTheme, PortKind, PortConnection, PrefabKind, PrefabNode, ArenaConfig, WeaponArchetype, WeaponConfig, ContestantConfig, MatchConfig, arena_config_schema, weapon_config_schema, match_config_schema, default_colosseum_match}`

- [ ] **Step 1: Write failing unit tests for `units` and `schema`**
  Test cases:
  - `units_constants_and_sanitization`: verifies `PIXELS_PER_METER == 40.0`, `FIXED_DT == 1.0 / 60.0`, `sanitize_finite` rejects `NaN`/`INFINITY`/`NEG_INFINITY` and clamps finite bounds.
  - `schema_roundtrip_and_json_schema_generation`: verifies `MatchConfig` round-trips through `serde_json` and `arena_config_schema()` / `weapon_config_schema()` / `match_config_schema()` emit valid JSON Schema objects containing `colosseum_ring`, `stone_spawn_pit`, and `rotating_iron_cog`.

- [ ] **Step 2: Run tests to verify RED**
  Run: `cargo test -p sim-core`
  Expected: FAIL (missing modules/items).

- [ ] **Step 3: Implement `units.rs`, `error.rs`, and `schema.rs`**
  Follow `rust-best-practices` (rustdoc on public items, `#[must_use]` on pure functions, `thiserror::Error` for `SimError`, zero `unwrap`/`expect`).

- [ ] **Step 4: Run tests to verify GREEN**
  Run: `cargo test -p sim-core`
  Expected: PASS.

---

### Task 3: Modular Prefab Port-Snapping & Overlap Validator (`sim-core::prefab`)

**Files:**
- Create: `crates/sim-core/src/prefab.rs`
- Modify: `crates/sim-core/src/lib.rs`

**Interfaces:**
- Consumes: `schema::{ArenaConfig, MatchConfig, PrefabKind, PrefabNode, PortConnection, PortKind}`, `error::SimError`
- Produces:
  - `prefab::{PortSpec, ResolvedPrefab, CompiledArena, prefab_ports, validate_and_compile_arena, validate_match_config}`

- [ ] **Step 1: Write failing unit tests for prefab resolution and validation**
  Test cases:
  - `prefab_port_snapping_resolves_deterministic_coordinates`: verifies `ColosseumRing` `west_bay`/`east_bay`/`center` ports snap child `StoneSpawnPit` and `RotatingIronCog` nodes to exact expected meter coordinates in `BTreeMap` order.
  - `prefab_validator_rejects_overlapping_prefabs`: verifies two overlapping prefabs fail with `SimError::PrefabOverlap`.
  - `prefab_validator_rejects_ring_wall_intersection`: verifies a prefab intersecting the `ColosseumRing` wall fails with `SimError::PrefabOverlap`.
  - `prefab_validator_rejects_cycles_and_invalid_ports`: verifies `CyclicGraph`, `UnknownPort`, `PortTypeMismatch`, `DuplicateNodeId`, `OutOfArenaBounds`, and `MissingSpawnPit`.
  - `prefab_validator_rejects_non_finite_and_invalid_contestants`: verifies `NaN` dimensions, unknown `spawn_node_id`, oversized contestant body radius, and non-positive mass are rejected with `SimError`.

- [ ] **Step 2: Run tests to verify RED**
  Run: `cargo test -p sim-core`
  Expected: FAIL.

- [ ] **Step 3: Implement `crates/sim-core/src/prefab.rs`**
  Use `BTreeMap` / `BTreeSet` exclusively; perform deterministic topological port resolution, bounds checking, ring-wall clearance checking, and pairwise solid overlap checking.

- [ ] **Step 4: Run tests to verify GREEN**
  Run: `cargo test -p sim-core`
  Expected: PASS.

---

### Task 4: Deterministic Physics Loop, Snapshot Serializer, and AC-1 Test (`sim-core::snapshot` & `sim-core::world`)

**Files:**
- Create: `crates/sim-core/src/snapshot.rs`
- Create: `crates/sim-core/src/world.rs`
- Create: `crates/sim-core/tests/determinism.rs`
- Modify: `crates/sim-core/src/lib.rs`

**Interfaces:**
- Consumes: `units::*`, `schema::MatchConfig`, `prefab::{CompiledArena, ResolvedPrefab, validate_match_config}`, `error::SimError`
- Produces:
  - `snapshot::{BodySnapshot, PrefabSnapshot, RenderSnapshot}` with `canonical_bytes(&self) -> Vec<u8>` and `state_hash_sha256(&self) -> String`
  - `world::{GROUP_ARENA_WALL, GROUP_ARENA_HAZARD, GROUP_RUNNER_BODY, GROUP_WEAPON_BLADE, SimulationWorld}` with `try_new(&MatchConfig) -> Result<Self, SimError>`, `step_tick(&mut self) -> RenderSnapshot`, `step_ticks(&mut self, count: u64) -> RenderSnapshot`, `snapshot(&self) -> RenderSnapshot`, `state_hash_sha256(&self) -> String`

- [ ] **Step 1: Write failing tests in `crates/sim-core/tests/determinism.rs`**
  Test cases:
  - `determinism_hash_match` (**AC-1**): spawns 2 independent OS threads executing `SimulationWorld::try_new(&default_colosseum_match(48_209))` for `3_600` ticks; asserts final snapshots have identical tick (`3_600`), identical bit-exact positions/velocities/rotations/HP (`f32::to_bits`), non-zero movement occurred, all coordinates are finite, and SHA-256 hashes match 100% (64 lowercase hex chars).
  - `different_seeds_diverge`: verifies `seed = 48_209` vs `seed = 48_210` over 600 ticks yield distinct SHA-256 hashes.
  - `snapshot_hash_normalizes_negative_zero`: verifies `-0.0_f32` and `+0.0_f32` hash identically.

- [ ] **Step 2: Run tests to verify RED**
  Run: `cargo test -p sim-core determinism_hash_match -- --exact`
  Expected: FAIL.

- [ ] **Step 3: Implement `snapshot.rs` and `world.rs`**
  - Use `rapier2d::prelude::*` (`PhysicsPipeline::step` with `gravity: Vector`, `SoftBodySet`, `IntegrationParameters { dt: SUBSTEP_DT, .. }`).
  - Build `ColosseumRing` static wall segments (`GROUP_ARENA_WALL`), `RotatingIronCog` kinematic velocity-based compound collider (`GROUP_ARENA_HAZARD`), and dynamic CCD runner balls (`GROUP_RUNNER_BODY`) launched deterministically with `ChaCha8Rng` (`rand::RngExt::random_range`).
  - Store all dynamic entities in `BTreeMap<String, _>` and clamp velocities after every substep.

- [ ] **Step 4: Run tests to verify GREEN**
  Run: `cargo test -p sim-core -- --nocapture`
  Expected: PASS (`determinism_hash_match` passes bit-identically).

---

### Task 5: `sim-render`, `sim-studio`, `sim-cli` (`schema` & `validate`), Sample Fixture, Gate & Changelog

**Files:**
- Modify: `crates/sim-render/src/lib.rs`
- Modify: `crates/sim-studio/src/main.rs`
- Modify: `crates/sim-cli/src/main.rs`
- Create: `assets/arenas/colosseum_mvp.json`
- Modify: `CHANGELOG.md`

**Interfaces:**
- Consumes: `sim_core::{arena_config_schema, weapon_config_schema, match_config_schema, validate_match_config, MatchConfig, RenderSnapshot}`
- Produces:
  - `sim-render`: `AspectRatio`, `RenderConfig`, `validate_snapshot(&RenderSnapshot) -> usize`
  - `sim-cli`: `sim-cli schema --out <dir>` and `sim-cli validate --match <path>`

- [ ] **Step 1: Write failing tests for `sim-render` stub and `sim-cli` (`schema` & `validate`)**
  Test cases:
  - `render_config_aspect_dimensions` in `sim-render` (16:9 -> `1920x1080`, 9:16 -> `1080x1920`).
  - `cli_schema_command_writes_valid_json_schemas` in `sim-cli`.
  - `cli_validate_command_accepts_valid_match_and_rejects_invalid_match` in `sim-cli`.

- [ ] **Step 2: Run tests to verify RED**
  Run: `cargo test -p sim-render; cargo test -p sim-cli`
  Expected: FAIL.

- [ ] **Step 3: Implement `sim-render` stub, `sim-studio` stub, `sim-cli` commands, and `assets/arenas/colosseum_mvp.json`**

- [ ] **Step 4: Update `CHANGELOG.md` and run full workspace verification gate**
  Run:
  ```powershell
  cargo fmt --all -- --check
  cargo clippy --workspace --all-targets --all-features -- -D warnings
  cargo test --workspace
  ```
  Expected: All three commands exit 0 with zero warnings and all tests passing.
