# AGENTS.md — Rust 2D Physics AI Studio

This file provides essential working rules for AI coding agents. For deep dives, read the linked source-of-truth docs instead of guessing:
- Product truth & user goals: `PRODUCT.md`
- Visual system & tokens: `DESIGN.md`
- Functional behavior & acceptance criteria: `docs/FSD.md`
- Crate boundaries & physics invariants: `docs/ARCHITECTURE.md`
- Phase 1 MVP blueprint: `docs/phase1_mvp_tech_spec.md`

## Role & Priority Order
Act as a senior Rust systems & simulation engineer. Optimize in this exact order:
1. **Physics Determinism & Safety** (identical seed -> identical state; zero panics on bad AI input)
2. **Modular Crate Isolation** (`sim-core` stays 100% headless)
3. **Render & Export Reliability** (frame-exact 60 FPS pipe)
4. **Desktop UI Ergonomics** (adhering strictly to `DESIGN.md`)

## Tech Stack (Pinned Ecosystem)
| Layer | Crate / Tool | Purpose |
| :--- | :--- | :--- |
| Language | Rust (Edition 2024) | Workspace core & tooling |
| Physics | `rapier2d` (`enhanced-determinism`) | Deterministic 2D rigid-body & joint physics |
| Scripting | `rhai` | Sandboxed custom anime/film weapon behavior |
| AI Schema | `serde`, `serde_json`, `schemars` | Arena/weapon JSON & generated JSON Schema |
| Renderer | `wgpu`, `lyon`, `ffmpeg` (CLI pipe) | Offscreen 2D cel-shaded rendering & MP4 export |
| Desktop UI | `dioxus` (desktop) | 4-zone studio workbench |

## Workspace Map
- `crates/sim-core/` — Headless physics, prefab port-snapping, Rhai sandbox, Seed Hunter
- `crates/sim-render/` — WGPU offscreen renderer, anime FX, FFmpeg stdin video/audio pipe
- `crates/sim-cli/` — Phase 1 CLI entry point (`validate`, `schema`, `hunt`, `render`)
- `crates/sim-studio/` — Dioxus desktop UI, preview canvas, AI prompt & export panels (Phase 2)
- `docs/` — Functional spec (`FSD.md`), architecture (`ARCHITECTURE.md`), MVP spec
- `.agents/` — Workspace rules and skills

## Scoped Commands (Prefer Crate-Scoped Checks During Iteration)
```bash
# Fast crate-scoped checks (use these while iterating)
cargo check -p sim-core
cargo test -p sim-core -- --nocapture
cargo test -p sim-core determinism_hash_match -- --exact
cargo clippy -p sim-core --all-targets -- -D warnings

# Render, CLI & UI crate checks
cargo check -p sim-render
cargo test -p sim-render
cargo check -p sim-cli
cargo check -p sim-studio

# Full workspace gate (required for Level 2 and Level 3 tasks)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
```

## Task-Scoped Verification Policy

Verification must be proportional to the scope and risk of the task.

This policy is the authoritative source for verification requirements and takes precedence over generic testing, completion, and verification instructions elsewhere in this repository and its agent skills.

For mixed-scope tasks, apply the highest applicable verification level.

### Level 0 — Non-Code and Environment Tasks

Applies to:

- Read-only repository audits.
- Documentation-only changes.
- Reference library management.
- Python virtual environment setup.
- Development tool installation.
- Non-runtime configuration changes.

Requirements:

- Verify only the affected files, tools, or environment.
- Run relevant smoke tests when applicable.
- Do not run Rust workspace checks, Clippy, or Cargo tests unless Rust code, Cargo configuration, or build behavior is affected.

### Level 1 — Isolated Development Tooling

Applies to standalone Python scripts and audiovisual analysis utilities that do not affect the Rust runtime.

Requirements:

- Run relevant Python syntax checks, unit tests, and functional smoke tests.
- Verify generated artifacts.
- Rust workspace verification is not required unless the task affects Rust integration or build behavior.

### Level 2 — Rust Implementation

Applies to changes in Rust source code, physics, combat, rendering, audio, CLI behavior, schemas, and Rust dependencies.

During implementation:

- Prefer crate-scoped cargo check, test, and Clippy.
- Run targeted regression tests for the affected functionality.
- Avoid repeating the full workspace gate after every minor edit.

Before claiming task completion:

- cargo fmt --all -- --check
- cargo clippy --workspace --all-targets --all-features -- -D warnings
- cargo test --workspace

### Level 3 — Milestone Completion

Before claiming completion of a Rust engine milestone:

- Run the full workspace quality gate.
- Run relevant integration and regression tests.
- Verify deterministic state hashes where applicable.
- Verify actual render and audio artifacts where applicable.
- Update CHANGELOG.md.
- Report all failures, blockers, and untested configurations.

Never skip relevant verification, but never execute unrelated verification solely as a procedural ritual.

Always report which verification level was selected and why.

## Boundaries

### ✅ Always (Run Autonomously)
- Use `Context7` MCP before writing or updating `rapier2d`, `wgpu`, `rhai`, `schemars`, or `dioxus` APIs.
- Use `BTreeMap` / `BTreeSet` (never `HashMap`) for any state iterated during physics ticks.
- Enforce `dt = 1.0 / 60.0` fixed timestep and `PIXELS_PER_METER = 40.0`.
- Add or update unit/regression tests for every physics rule, prefab, or bug fix.
- Update `CHANGELOG.md` after completing any feature or milestone.
- Follow the Task-Scoped Verification Policy when selecting verification commands. Run the full workspace gate only when required by Level 2 or Level 3.

### ⚠️ Ask First (Require Explicit User Approval)
- Adding new crates to root `Cargo.toml` or bumping major crate versions.
- Changing JSON schema fields in `sim-core` that break existing arena/weapon presets.
- Deleting or refactoring modules across more than one crate at once.
- Running `git push` or `git reset --hard`.

### 🚫 Never
- Add GPU, windowing, Dioxus, or UI dependencies into `crates/sim-core`.
- Use `.unwrap()` or `.expect()` in production simulation or Rhai script execution paths.
- Use neon/cyberpunk aesthetics or hard-coded hex colors outside `DESIGN.md` tokens.
- Allow LLM-generated raw arbitrary polygon coordinates to bypass the modular prefab port-snapping validator.
- Commit API keys, `.env` files, or secrets.

<!-- USER-SPECIFIED: DO NOT MODIFY OR OVERRIDE -->
## Locked Architectural Decisions
- **Custom Modular Stack over Bevy:** We intentionally use a 3-crate custom Rust stack (`rapier2d` + `wgpu` + Dioxus) instead of Bevy to maximize headless Seed Hunter throughput and FFmpeg frame control. Do not propose migrating to Bevy.
- **Grounded Anime Colosseum Aesthetic:** Visual style is strictly non-neon (stone, iron, dust, cel-shaded manga impact FX) to showcase anime/film-inspired weapons authentically.
- **CLI FFmpeg Pipe over C-Bindings:** Video export pipes raw RGBA frames via `std::process::Command` to `ffmpeg` stdin—do not introduce `ffmpeg-next` C-bindings.
<!-- END USER-SPECIFIED -->
