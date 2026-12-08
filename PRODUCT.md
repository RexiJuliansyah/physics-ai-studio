# PRODUCT.md — Rust 2D Physics AI Studio

## Purpose
Rust 2D Physics AI Studio is a Windows desktop content-production studio for creating, testing, balancing, and rendering deterministic 2D weapon-ball physics battles inspired by anime and film lore—optimized for YouTube Long-form (16:9) and YouTube Shorts (9:16).

## Primary Audience
- **Solo Technical Creator / Physics Channel Producer**
  - **Context:** Works on Windows desktop in rapid creative-engineering sprints (prompting AI for arena/weapon ideas, auditing battle fairness, curating high-drama seeds, and batch-exporting 60 FPS videos).
  - **Core Behaviors:**
    - Iterates rapidly between AI prompts, Rhai weapon scripts, and live physics previews.
    - Scans dozens of headless simulation runs in seconds to spot a single "clutch" match (close final HP, multiple comebacks).
    - Needs immediate numerical visibility into damage stacks, win-rate balance, and export readiness without hunting through nested menus.

## Core Goals (Jobs to Be Done)
1. **Generate playable arenas without physics breakage** using modular prefab graphs instead of manual polygon drawing.
2. **Prototype and balance anime/film-inspired weapons safely** via sandboxed Rhai scripts and real-time physics sliders.
3. **Eliminate boring RNG matches** by running fast headless simulations ("Seed Hunter") and surfacing the highest-drama seeds automatically.
4. **Export crisp, frame-exact 60 FPS videos** in both 16:9 and 9:16 without screen-recording lag.

## Platform & Environment
- **Primary Platform:** Windows 11 Desktop (single-executable Rust + Dioxus Desktop WebView2 workflow).
- **Typical Viewport:** 1920x1080 and 2560x1440 widescreen desktop monitors (minimum usable width: 1280px).
- **Primary Interaction:** Mouse + keyboard shortcuts (Play/Pause, Step Frame, Run Seed Hunter, Export).

## Surface Modes
- **Main Studio Workbench (`sim-studio`):** **Operate** mode — reliability, dense scannable telemetry, predictable toolbars, and low-friction repeated use come first. Reserve delight strictly for earned moments (e.g., Seed Hunter highlighting a 95%+ Clutch Seed or completing a 60 FPS export cleanly).

## Domain Terminology (Use Consistently in UI & Copy)
| Term | Meaning | Do Not Call It |
| :--- | :--- | :--- |
| **Seed Hunter** | Headless batch auto-playtester that scores and ranks battle drama | "Simulator Batch" / "Random Runner" |
| **Clutch Score** | 0–100% drama metric based on final HP closeness and lead reversals | "Fun Score" / "Rating" |
| **Weapon Ball** | Combatant entity carrying an active physical weapon collider | "Player" / "Marble" (unless in marble mode) |
| **Modular Prefab** | Validated parametric arena block snapped via `entry_port`/`exit_port` | "Shape" / "Sprite" |
| **Rhai Hook** | Runtime event callback (`on_weapon_impact`, `on_parry`, `on_tick`) | "Plugin" / "Mod" |
| **Render Pipe** | Offscreen `wgpu` -> `ffmpeg` stdin 60 FPS exporter | "Screen Recorder" |

## Brand Commitments & Constraints
- **Visual World:** Grounded *Ancient Stone Colosseum / Anime Tournament* aesthetic for the simulation viewport; calm, precision-engineered dark slate desktop chrome for the studio UI.
- **Personality (3 Words):** Tactile, Precise, Dramatic.
- **References (Studio UI Ergonomics):** Blender, Linear, VS Code, Godot Inspector (high-density professional tool ergonomics with clean typographic hierarchy).
- **Anti-References (Strictly Forbidden):**
  - Generic "AI-tool" purple/cyan neon glows, glassmorphism blobs, or cyberpunk grids.
  - Toy-like consumer mobile-game buttons with oversized drop shadows.
  - Marketing hero sections or decorative filler inside the workspace.

## Non-Goals (Phase 1 MVP)
- Not a public freehand sandbox editor like Algodoo (no freehand CSG polygon drawing or fluid/optics simulation in Phase 1).
- Not a web SaaS app or mobile app.
- No real-time multiplayer or voice-over/TTS generation.
