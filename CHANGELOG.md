# CHANGELOG.md

All notable changes to **Rust 2D Physics AI Studio** are documented here.
AI agents must append an entry under `[Unreleased]` upon completing any feature, bug fix, or schema change.

## [Unreleased]

### Added
- **Milestone 1 — Workspace Scaffolding & Deterministic Core:**
  - Root Cargo Workspace (`Cargo.toml`, Edition 2024, `rust-version = "1.88"`, `[workspace.lints.clippy]` denying `unwrap_used`, `expect_used`, `panic`, `dbg_macro` and synced with `clippy.toml` `msrv = "1.88"`).
  - Headless `crates/sim-core` with unit constants (`PIXELS_PER_METER = 40.0`, `FIXED_DT = 1.0 / 60.0`), `SimError`, AI-ready JSON schemas (`ArenaConfig`, `WeaponConfig`, `MatchConfig` via `serde` + `schemars`), modular prefab port-snapping & overlap validator (`ColosseumRing`, `StoneSpawnPit`, `RotatingIronCog`), deterministic `SimulationWorld` (`rapier2d` `enhanced-determinism`, `BTreeMap`/`BTreeSet`, `ChaCha8Rng`), canonical `RenderSnapshot` + SHA-256 state hasher, and AC-1 multi-thread 3,600-tick determinism test (`seed = 48209`).
  - Minimal stubs for `crates/sim-render`, `crates/sim-studio`, and `crates/sim-cli` (`schema` & `validate` subcommands), plus canonical fixture `assets/arenas/colosseum_mvp.json`.
- Initial project specification and agent context architecture (`AGENTS.md`, `GEMINI.md`, `PRODUCT.md`, `DESIGN.md`, `docs/FSD.md`, `docs/ARCHITECTURE.md`, `.impeccable/surfaces/studio-workbench.md`).
- Antigravity CLI workspace rules, MCP config (`context7`, `playwright`), and local skills (`arena-and-rhai-spec`, `wgpu-ffmpeg-pipeline`).
- Agent skill packages installed via the `skills` CLI and pinned in `skills-lock.json`: `impeccable`, `obra/superpowers`, `anthropics/skills` (`mcp-builder`, `webapp-testing`), `agentskillexchange/skills` (Dioxus), and `morganlinton/BeautifulRust` (`rust-best-practices`, `rust-review`, `rust-port`).
- Phase 1 CLI entry point (`crates/sim-cli`: `validate`, `schema`, `hunt`, `render`) added to the workspace map, scoped checks, and architecture diagram.
- Root `clippy.toml` pre-staged for the upcoming workspace, aligned with the `rust-best-practices` policy and FFmpeg/WGPU/Rhai identifier conventions.

### Changed
- Standardized visual system around grounded *Ancient Stone Colosseum* aesthetic (strictly non-neon) with official `DESIGN.md` YAML tokens.
- MCP servers are now configured globally at `~/.gemini/config/mcp_config.json`; the duplicate repo-local `.agents/mcp_config.json` was removed.

### Verification
- Full workspace gate passed (`cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo test --workspace`), including AC-1 multi-thread 3,600-tick determinism test on `seed = 48209`.
