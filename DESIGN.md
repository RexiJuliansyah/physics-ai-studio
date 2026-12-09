---
colors:
  primary: "#D99B4E"
  primary-hover: "#E6AD63"
  on-primary: "#181512"
  secondary: "#7A8491"
  tertiary: "#C25B3E"
  neutral: "#2A2E35"
  surface: "#16191E"
  surface-elevated: "#1E2229"
  surface-panel: "#242932"
  border-subtle: "#313742"
  border-strong: "#454D5C"
  on-surface: "#E6E8EC"
  on-surface-muted: "#9AA3B0"
  success: "#5E9E6E"
  warning: "#D99B4E"
  error: "#C94A4A"
  arena:
    stone-light: "#C9B99F"
    stone-base: "#A8977E"
    stone-shadow: "#6E6150"
    iron-base: "#4A4E54"
    iron-highlight: "#7B818A"
    impact-spark: "#F2B84B"
    impact-dust: "#EFE9DC"
    ink-outline: "#1B1917"

typography:
  headline-lg:
    fontFamily: "Inter, Segoe UI, sans-serif"
    fontSize: "18px"
    fontWeight: "600"
    lineHeight: "24px"
    letterSpacing: "-0.01em"
  headline-md:
    fontFamily: "Inter, Segoe UI, sans-serif"
    fontSize: "14px"
    fontWeight: "600"
    lineHeight: "20px"
  body-md:
    fontFamily: "Inter, Segoe UI, sans-serif"
    fontSize: "13px"
    fontWeight: "400"
    lineHeight: "18px"
  body-sm:
    fontFamily: "Inter, Segoe UI, sans-serif"
    fontSize: "12px"
    fontWeight: "400"
    lineHeight: "16px"
  label-md:
    fontFamily: "Inter, Segoe UI, sans-serif"
    fontSize: "11px"
    fontWeight: "600"
    lineHeight: "14px"
    letterSpacing: "0.06em"
  label-sm:
    fontFamily: "JetBrains Mono, Consolas, monospace"
    fontSize: "11px"
    fontWeight: "500"
    lineHeight: "16px"
  code-sm:
    fontFamily: "JetBrains Mono, Consolas, monospace"
    fontSize: "12px"
    fontWeight: "400"
    lineHeight: "18px"

spacing:
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  xl: "24px"

rounded:
  none: "0px"
  sm: "4px"
  md: "6px"
  lg: "8px"
  full: "9999px"

motion:
  state-change:
    duration: "120ms"
    easing: "ease-out"
  surface-enter:
    duration: "160ms"
    easing: "cubic-bezier(0.2, 0, 0, 1)"
  surface-exit:
    duration: "120ms"
    easing: "ease-in"

components:
  button-primary:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.on-primary}"
    typography: "{typography.label-md}"
    rounded: "{rounded.sm}"
    padding: "8px 12px"
    height: "32px"
  button-primary-hover:
    backgroundColor: "{colors.primary-hover}"
    textColor: "{colors.on-primary}"
  button-secondary:
    backgroundColor: "{colors.surface-panel}"
    textColor: "{colors.on-surface}"
    typography: "{typography.body-sm}"
    rounded: "{rounded.sm}"
    padding: "6px 10px"
    height: "28px"
  button-secondary-hover:
    backgroundColor: "{colors.neutral}"
    textColor: "{colors.on-surface}"
  seed-card:
    backgroundColor: "{colors.surface-elevated}"
    textColor: "{colors.on-surface}"
    rounded: "{rounded.md}"
    padding: "8px"
  seed-card-selected:
    backgroundColor: "{colors.surface-panel}"
    textColor: "{colors.on-surface}"
    rounded: "{rounded.md}"
    padding: "8px"
  status-badge:
    backgroundColor: "{colors.surface-panel}"
    textColor: "{colors.on-surface-muted}"
    typography: "{typography.label-sm}"
    rounded: "{rounded.sm}"
    padding: "2px 8px"
    height: "22px"
---

## Overview
Industrial-grade dark desktop workbench framing a warm, tactile, non-neon *Ancient Stone Colosseum* 2D physics stage. The studio chrome recedes into matte charcoal-slate so the weathered stone arena, forged iron hazards, and anime-inspired weapon impacts command 100% of visual attention. Density is intentionally high and scannable for repeated desktop operation.

### Dual-World Separation
- **Studio Chrome (`sim-studio`):** Matte dark slate surfaces (`#16191E` to `#242932`), crisp 1px borders, warm forged-gold primary accent (`#D99B4E`).
- **Simulation Viewport (`sim-render`):** Strictly **flat 2D top-down orthographic procedural vector** arena (no 3D perspective, no angled colosseum stands/tribunes) rendered in warm weathered stone (`#C9B99F`, `#A8977E`, `#6E6150`), forged iron (`#4A4E54`, `#7B818A`), crisp dark ink outlines (`#1B1917`), subtle flat ground shadows, physical dust puffs, stone debris chips, and steel sparks—zero neon glow.

## Colors
- **Primary (`#D99B4E` — Forged Amber):** Primary actions (`Render & Export`, active seed selection border, active format toggle) and high-drama clutch highlights.
- **Secondary (`#7A8491` — Tempered Slate):** Inactive icons, secondary metadata, graph connectors, and axis labels.
- **Tertiary (`#C25B3E` — Rust Terracotta):** Heavy damage numbers, crush alerts, and high-hazard prefab indicators.
- **Surface (`#16191E`), Surface Elevated (`#1E2229`), Surface Panel (`#242932`):** Three-step tonal hierarchy separating the app frame, dock panels, and interactive cards/inputs.
- **On-Surface (`#E6E8EC`) & Muted (`#9AA3B0`):** High-contrast neutral text meeting WCAG AA on all dark surfaces.
- **Semantic Status:** Success (`#5E9E6E` — deterministic check passed, export complete), Warning (`#D99B4E` — stale seed or high Rhai op count), Error (`#C94A4A` — schema invalid, Rhai script halted).
- **Arena World Palette (`colors.arena.*`):** Earthy stone and iron tones strictly reserved for the 2D physics canvas so weapon silhouettes and anime slash arcs read clearly in both 16:9 and 9:16 video crops.

## Typography
- **UI Sans (`Inter, Segoe UI`):** Compact desktop scale (`11px` uppercase section headers with `0.06em` tracking, `13px` body/controls, `14px` panel titles, `18px` top studio title).
- **Monospace (`JetBrains Mono, Consolas`):** Mandatory for Seed IDs (`#48209`), timestamps (`02:14.30`), physics values (`4.8kg`, `14.5 rad/s`), Rhai script editor, and FFmpeg output filenames. Always enable `tabular-nums` on live telemetry counters so numbers never jitter during playback.

## Layout
- **4-Zone Fixed-Viewport Desktop Workbench (100vh, no outer page scroll):**
  - **Top Bar (`40px` height):** App menu on left; live system status badges (`Rapier2D Deterministic`, `FFmpeg Pipe`, `AI Model`) on right.
  - **Left Inspector (`280px` default, resizable `240px–360px`):** AI Arena Architect prompt box, Modular Prefab catalog, and Generated Arena Graph.
  - **Center Viewport (`1fr` flexible):** Simulation live preview canvas with a single thin top telemetry strip (`32px` height).
  - **Right Inspector (`300px` default, resizable `260px–400px`):** Live Rhai Script Editor, Physics Parameter Sliders, and Weapon Roster checklist.
  - **Bottom Dock (`210px` default, resizable `160px–300px`):** Seed Hunter horizontal card strip (left/center), Drama & Win-Distribution mini charts (mid-right), and FFmpeg Export Pipeline controls (far-right).
- **Spacing Scale:** Strict 4px base (`4 / 8 / 12 / 16 / 24px`). Panel internal padding is `12px`; inter-control gap is `8px`.

## Elevation & Depth
- **Studio Chrome:** Flat tonal layering separated by `1px solid {colors.border-subtle}` borders—no heavy drop shadows or frosted-glass blur. Modals or context menus use `1px solid {colors.border-strong}` plus a restrained `0 8px 24px rgba(0, 0, 0, 0.45)` shadow.
- **Simulation Viewport:** Strictly flat 2D top-down orthographic layering (no 3D perspective or arena tribunes): flat directional ground drop shadows under weapon balls and hazards, thin 2D persistent floor crack decals, and crisp ink-outlined stone walls.

## Shapes
- **Architectural Sharpness:** `4px` (`sm`) radius on buttons, inputs, badges, and sliders; `6px` (`md`) on Seed Hunter cards and code editor boxes; `0px` (`none`) on main docking pane dividers.
- **Arena Shapes:** Crisp cel-shaded dark ink strokes (`2px–3px`, `#1B1917`) around stone blocks, iron cogs, weapon blades, and comic impact callouts (`PARRY!`, `CLASH!`, `CRUSH!`).

## Components
- **Primary Button (`button-primary`):** Solid Forged Amber (`#D99B4E`) with dark ink text (`#181512`), `32px` height; reserved for the single main action per zone (`Generate Arena`, `Run Seed Hunter`, `Render & Export MP4`).
- **Physics Slider:** Track height `4px` (`#2A2E35`), active fill `#D99B4E`, circular thumb `12px`, paired with a right-aligned monospace value readout (`tabular-nums`).
- **Seed Hunter Card (`seed-card`):** `160px` width thumbnail preview, single-line metadata (`Seed #48209 · 1m 58s · CLUTCH`), and an amber `2px` border + `BEST DRAMA` tag on the active/winning seed.
- **Live Telemetry Strip:** Single-row monospace bar pinned above the canvas showing `PLAYING SEED`, `TIME`, `RUNNERS`, `CLUTCH SCORE`, and `TARGET FPS`.
- **Rhai Code Editor:** Dark surface (`#16191E`), `12px` monospace, syntax highlighting muted to match the warm-slate palette (no fluorescent neon syntax colors), plus an inline validation status footer.

## Export Video Visual Layouts (Flat 2D Top-Down Orthographic)
All video exports rendered by `sim-render` use a **strictly flat 2D top-down orthographic procedural vector** style adhering 100% to the non-neon *Ancient Stone Colosseum* YAML tokens above (zero 3D perspective, zero stadium stands/tribunes, zero neon glow).

- **Visual Reference Targets:**
  - 9:16 Shorts Target: [`docs/references/shorts_9x16_target.jpeg`](docs/references/shorts_9x16_target.jpeg)
  - 16:9 Tournament Target: [`docs/references/tournament_16x9_target.jpeg`](docs/references/tournament_16x9_target.jpeg)

### YouTube Shorts (9:16 — `1080x1920`)
Vertical layout stacked from top to bottom on the matte dark slate canvas (`#16191E`):
1. **Top Safe Margin (~10–12%):** Clean dark margin reserving space above the title for platform chrome.
2. **Matchup Header:** Bold uppercase matchup title (e.g., `DEMON KATANA VS DRAGON SLAYER`) centered in `#E6E8EC`.
3. **Side-by-Side Contestant HUD Cards (2 cards):** Flat dark-slate (`#1E2229` / `#242932`) cards with `1px` `#313742` border, a vertical left color accent strip per fighter, weapon icon matching `assets/icons/*.svg`, fighter name, compact passive status readout (`DMG` / `SPD` / `PARRY` in monospace `tabular-nums`), HP bar, and an `ULT` gauge bar that is **rendered only when `ultimates_enabled == true`** (completely hidden when `false`).
4. **Center Circular Arena:** Flat 2D top-down circular colosseum ring (`#C9B99F` / `#A8977E` stone floor, `#6E6150` shadow rim, `#1B1917` ink outline) featuring thin 2D persistent floor cracks, 2 recessed `StoneSpawnPit` markers, and the central `RotatingIronCog` (`#4A4E54` / `#7B818A`).
5. **Fighter & Weapon Silhouettes:** Circular fighter bodies featuring sharp white eye silhouettes styled after the `@kurok2d` avatar, high-contrast archetype-specific weapon blades, and semi-transparent 2D procedural *arc slash trails* during swings.
6. **Impact Callouts:** Bold comic callouts (`PARRY!`, `ULTIMATE!`, `KO!`) and floating damage numbers (e.g., `-18`) drawn with thick `#1B1917` ink outlines and deterministic anti-overlap placement.
7. **Compact Stats Pill:** Single dark-slate pill (`TIME | PARRY | HITS` with `tabular-nums`) anchored directly below the arena ring.
8. **Bottom YouTube Shorts UI Safe Zone (~22%):** Unobstructed empty dark margin (`#16191E`) reserved for YouTube Shorts captions, channel handle, and action buttons.

### YouTube Long Video Tournament (16:9 — `1920x1080`)
Two-column flat layout on `#16191E` built for 8-weapon bracket episodes (Milestone 5.5):
- **Left Column (~70% width):**
  - Round title header at top (e.g., `KUROK 2D TOURNAMENT — SEMIFINAL`).
  - 2 flat dark-slate contestant HUD cards positioned with clean vertical clearance above the circular arena rim (same card anatomy as 9:16, including conditional `ULT` bar).
  - Centered flat 2D top-down circular colosseum arena with identical procedural vector rendering, `@kurok2d` eye silhouettes, weapon blades, slash trails, and anti-overlap callouts.
- **Right Column (~30% width — Flat Dark-Slate Sidebar):**
  - **Top Panel — 8-Weapon Tournament Bracket:** Structured single-elimination tree displaying weapon icons (`assets/icons/*.svg`) and names; the active match is highlighted with Forged Amber (`#D99B4E`) border/accent and a crisp `LIVE` badge.
  - **Bottom Panel — Match Telemetry Box:** Monospace (`tabular-nums`) summary block displaying `SEED`, `TIME`, `PARRIES`, `HITS`, and `ULTIMATES: ON/OFF`.

## Do's and Don'ts
- **Do** keep all studio chrome low-saturation so the colosseum viewport remains the visual focal point.
- **Do** use `tabular-nums` for every live timer, HP percentage, stack counter, and slider readout.
- **Do** represent weapon collisions in the renderer with physical manga FX: dust puffs, stone chips, slash arcs, 1–3 frame hit-stop, and directional screen shake.
- **Don't** introduce neon cyan/magenta glows, rainbow gradients, or cyberpunk grid backgrounds anywhere in the UI or arena renderer.
- **Don't** invent ad-hoc hex colors, font sizes, or border radii outside the YAML tokens above.
- **Don't** hide critical error states (Rhai timeout, invalid prefab connection, missing FFmpeg binary) behind silent failures—always surface an inline actionable recovery banner.
