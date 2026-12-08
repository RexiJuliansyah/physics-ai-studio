# CHANGELOG.md

All notable changes to **Rust 2D Physics AI Studio** are documented here.
AI agents must append an entry under `[Unreleased]` upon completing any feature, bug fix, or schema change.

## [Unreleased]

### Added
- Initial project specification and agent context architecture (`AGENTS.md`, `GEMINI.md`, `PRODUCT.md`, `DESIGN.md`, `docs/FSD.md`, `docs/ARCHITECTURE.md`, `.impeccable/surfaces/studio-workbench.md`).
- Antigravity CLI workspace rules, MCP config (`context7`, `playwright`), and local skills (`arena-and-rhai-spec`, `wgpu-ffmpeg-pipeline`).
- Agent skill packages installed via the `skills` CLI and pinned in `skills-lock.json`: `impeccable`, `obra/superpowers`, `anthropics/skills` (`mcp-builder`, `webapp-testing`), `agentskillexchange/skills` (Dioxus), and `morganlinton/BeautifulRust` (`rust-best-practices`, `rust-review`, `rust-port`).
- Phase 1 CLI entry point (`crates/sim-cli`: `validate`, `schema`, `hunt`, `render`) added to the workspace map, scoped checks, and architecture diagram.
- Root `clippy.toml` pre-staged for the upcoming workspace, aligned with the `rust-best-practices` policy and FFmpeg/WGPU/Rhai identifier conventions.

### Changed
- Standardized visual system around grounded *Ancient Stone Colosseum* aesthetic (strictly non-neon) with official `DESIGN.md` YAML tokens.
- MCP servers are now configured globally at `~/.gemini/config/mcp_config.json`; the duplicate repo-local `.agents/mcp_config.json` was removed.

### Verification
- Documentation baseline established; workspace code scaffolding pending Milestone 1.
