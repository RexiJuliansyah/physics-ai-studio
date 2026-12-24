# GEMINI.md — Antigravity CLI Workspace Guide

Read and follow `AGENTS.md` as the primary engineering contract for this repository. Do not duplicate rules here; use this file for Antigravity CLI workflow discipline.

## Antigravity Session Workflow
1. **Explore First:** Before editing code, inspect existing structs, traits, and tests in the target crate (`crates/sim-core`, `crates/sim-render`, or `crates/sim-studio`).
2. **Plan Before Multi-File Edits:** For any task touching >2 files or adding a new prefab/weapon hook, present a concise implementation plan (files to change, test cases to add) and wait for approval.
3. **Verify With Evidence:** Follow the Task-Scoped Verification Policy (`Level 0`–`Level 3`) in `AGENTS.md` proportional to task scope, run the required checks for that level, and always report which verification level was selected and why.
4. **Visual Verification:** For `sim-studio` UI changes, verify layout via Playwright MCP or ask for a screenshot attachment (`Ctrl+V`) when diagnosing rendering/alignment issues.

## Active MCP & Skill Routing
- **MCP Configuration:** MCP servers for Antigravity CLI are configured globally at `~/.gemini/config/mcp_config.json` (do not add a duplicate `.agents/mcp_config.json` in this repo).
- **API Verification:** Always query `context7` MCP for current crate docs (`rapier2d`, `wgpu`, `lyon`, `rhai`, `dioxus`, `schemars`).
- **UI Work (`sim-studio`):** Follow `PRODUCT.md`, `DESIGN.md`, and `.impeccable/surfaces/studio-workbench.md` using the `impeccable` skill.
- **Physics / Rhai Work (`sim-core`):** Follow `.agents/rules/rust-physics.md` and the `arena-and-rhai-spec` skill.
- **Renderer / Export Work (`sim-render`):** Follow the `wgpu-ffmpeg-pipeline` skill.

## Session Hygiene Reminders
- Run `/compact` after finishing each milestone or exploration phase.
- Use `/fork` before testing risky physics solver or shader experiments.
- Use `/rewind` immediately if a multi-file refactor introduces cascading compile errors.
