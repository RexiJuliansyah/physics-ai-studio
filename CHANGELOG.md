# CHANGELOG.md

All notable changes to **Rust 2D Physics AI Studio** are documented here.
AI agents must append an entry under `[Unreleased]` upon completing any feature, bug fix, or schema change.

## [Unreleased]

### Added
- **Milestone 3 — Fast Headless Seed Hunter & CLI:**
  - Added `rayon = "1.12"` to workspace & `crates/sim-core` and introduced pre-compiled `CompiledMatch` (`Send + Sync`) sharing `CompiledArena`, `Arc<WeaponScriptEngine>`, and `Arc<CompiledWeaponScript>` across parallel seed evaluations via `SimulationWorld::from_compiled` (zero per-seed arena re-validation or Rhai re-parsing).
  - Implemented `crates/sim-core/src/hunter.rs` (`HuntConfig` with overflow-checked seed range validation, `SeedClassification`, `SeedReport`, `HuntReport`, `ScoreInput`, `score_and_classify`, `hunt_seeds`, and `hunt_seeds_with_progress`) with early-exit on `is_finished == true`, finite clamped `clutch_score` (`0.0..=100.0`) & `winner_hp_ratio` (`0.0..=1.0`), and 100% deterministic sorting (`clutch_score` desc, `total_parries` desc, `seed` asc).
  - Added `sim-cli hunt` subcommand (`--match`, `--seeds`, `--start-seed`, `--max-ticks`, `--top`, `--out`) sharing `load_match_config` (including external `script_path` hydration) with `sim-cli validate`, printing a formatted Top-K table and optionally writing full `HuntReport` JSON.
  - Added AC-3a (`parallel_hunt_is_deterministic_and_replay_matches_hash`), AC-3b (`scoring_and_classification_invariants_hold`), `hunt_rejects_invalid_config_and_seed_overflow`, and AC-3c (`cli_hunt_generates_top_k_table_and_json_report_and_rejects_invalid_args`).
- **Milestone 2 — Weapon-Ball Combat & Sandboxed Rhai:**
  - Active rotating weapon sensor colliders (`GROUP_WEAPON_BLADE`) attached to runner bodies with dynamic length scaling, deterministic `CollisionCollector` (`EventHandler` + monotonic `u128` tags + sort/dedup), and combat resolution (`crates/sim-core/src/combat.rs`, `world.rs`) covering `Parry` (canonical `(min, max)` pair dedup, spin reversal, recoil, cooldown), `Impact` (`attacker_id != defender_id`, HP deduction, knockback, invulnerability frames), `WallBounce`, `HazardHit`, `Eliminated`, hit-stop pause ticks, and safe/deterministic post-finish stepping.
  - Sandboxed Rhai scripting engine (`crates/sim-core/src/script.rs`, `rhai 1.27` with `sync` + `no_time` features) using `Engine::new_raw()` + `CorePackage`, disabled `eval`, `DummyModuleResolver`, compile-once `AST`, strict resource limits (`max_operations = 5_000`, `max_call_levels = 8`, `max_expr_depths = (16, 8)`, `max_string_size = 256`, `max_array_size = 64`, `max_map_size = 32`), 4 lifecycle hooks (`on_weapon_impact`, `on_parry`, `on_wall_bounce`, `on_tick`), `sanitize_finite` clamping, and fail-safe per-runner script disable on runtime fault.
  - Extended `RenderSnapshot` and canonical SHA-256 hashing with `SimEvent`, `ScriptDiagnostic`, `MatchStats`, `hit_stop_ticks`, and weapon combat telemetry (`weapon_scale`, `current_damage`, `stacks`, `damage_dealt`, `parry_count`).
  - Added backward-compatible `#[serde(default)] script_source: Option<String>` to `WeaponConfig`, updated starter duel (`Dragon Slayer` vs `Demon Katana`) in `default_colosseum_match` & `assets/arenas/colosseum_mvp.json`, and extended `sim-cli validate` to compile-check Rhai scripts (exiting non-zero on invalid syntax).
  - Added AC-2a (`rhai_infinite_loop_aborts_safely`), AC-2b (`rhai_nan_and_extreme_values_sanitized`), sandbox/syntax tests, combat telemetry & hit-stop tests, and AC-1 3,600-tick determinism regression with active Rhai scripts.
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
- Full workspace gate passed (`cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo test --workspace`), including AC-3a (parallel 32-seed hunt determinism + `SimulationWorld::try_new` replay hash match), AC-3b (finite `clutch_score`/`winner_hp_ratio` & classification invariants), AC-3c (`sim-cli hunt` Top-K table, JSON export, and invalid-arg rejection), AC-2a/b Rhai sandbox safety, and AC-1 multi-thread 3,600-tick determinism regression.
