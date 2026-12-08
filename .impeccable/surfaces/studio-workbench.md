# Surface Brief — Studio Workbench (`sim-studio`)

- **Route / Surface:** Main Desktop Window (`/`)
- **Impeccable Mode:** `Operate`
- **Primary Task:** Compose an anime/film weapon-ball battle via AI prompt or prefab graph, hunt for the highest-drama seed, and export a 60 FPS video in 16:9 or 9:16.

## Visual Hierarchy (Priority Order)
1. **Center 2D Physics Viewport** — Largest area; immediately shows the stone colosseum, active weapon clashes, and live telemetry strip.
2. **Bottom Seed Hunter & Export Dock** — Rapid visual comparison of top-ranked drama seeds + one-click MP4 export.
3. **Left AI Arena Architect Panel** — Prompt input, modular prefab list, and node graph preview.
4. **Right Custom Entity & Rhai Panel** — Live script editor, physics sliders, and weapon roster toggles.

## Key States to Design & Verify
- **Empty / New Project:** Pre-loaded with a default 4-weapon Colosseum sample so the canvas is never a blank void.
- **Seed Hunter Running:** Real-time progress counter (`Evaluated 34/50 seeds...`) with cards streaming in as top drama candidates are found.
- **Script / Schema Error:** Inline diagnostic banner inside the Right or Left panel without crashing or clearing the viewport.
- **Exporting MP4:** Deterministic frame progress bar + disabled conflicting controls + clear "Open Output Folder" button on completion.
