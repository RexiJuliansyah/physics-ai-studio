# ARCHITECTURE.md — System Blueprint & Invariants

## 1. Cargo Workspace Dependency DAG
Dependencies strictly flow downward. Cyclic dependencies or upward imports are forbidden.

```text
┌─────────────────────────┐   ┌─────────────────────────┐
│        sim-cli          │   │       sim-studio        │
│ (Phase 1: validate,     │   │ (Phase 2: Dioxus UI,    │
│  schema, hunt, render)  │   │  AI Client, Preview)    │
└───────────┬─────────────┘   └───────────┬─────────────┘
            │ depends on                  │ depends on
            ├──────────────┬──────────────┤
            ▼              ▼              ▼
┌─────────────────────────┐   ┌─────────────────────────┐
│       sim-render        │──▶│        sim-core         │
│ (wgpu, lyon, ffmpeg)    │   │ (rapier2d, rhai, serde) │
└─────────────────────────┘   └─────────────────────────┘
                                           ▲
                    (Phase 3) ┌────────────┴────────────┐
                              │         sim-mcp         │
                              │ (validate/sim/snapshot) │
                              └─────────────────────────┘
```

## 2. Coordinate Space & Unit Invariants
- **Physics World (`sim-core`):** Right-handed Cartesian space in **meters**, `+Y` pointing **up**, gravity configurable (default `0.0` for top-down Colosseum, `-9.81` for vertical drop arenas).
- **Scale Constant:** `PIXELS_PER_METER: f32 = 40.0` (defined once in `sim-core::units`).
- **Render Space (`sim-render` & Canvas):** Screen pixels, `+Y` pointing **down**. Conversion happens exclusively inside `sim-render::camera`—never store pixel coordinates in `sim-core`.

## 3. Determinism Contract (`sim-core`)
1. Enable `rapier2d` feature `enhanced-determinism`.
2. Fixed integration step: `FIXED_DT: f32 = 1.0 / 60.0` (never pass wall-clock delta into physics).
3. All entity registries, prefab maps, and event queues must use `BTreeMap` / `BTreeSet` or sorted `Vec` (zero `HashMap` iteration).
4. All randomness flows through a single seeded PRNG (`rand_chacha::ChaCha8Rng::seed_from_u64(seed)`).

## 4. Data Flow Between Crates
- **Core -> Render/UI:** `sim-core` emits an immutable `RenderSnapshot` per tick containing flat arrays of body transforms, weapon blade poses, HP/stack counters, active decals, and discrete `SimEvent`s (`Parry`, `Impact`, `Eliminated`, `ComicText`, `PlaySfx`).
- **UI Preview vs. Final Export:**
  - *Interactive Preview:* `sim-studio` consumes lightweight `RenderSnapshot` frames for snappy playback and scrubber seeking.
  - *Final Export:* `sim-render` drives `sim-core` headless offscreen via `wgpu`, reads back aligned `RGBA8` texture rows (stripping `COPY_BYTES_PER_ROW_ALIGNMENT` padding), and pipes raw bytes into `ffmpeg` stdin.

## 5. Rhai Sandbox Model
- Single `rhai::Engine` configured with `set_max_operations(5_000)`, `set_max_call_levels(8)`, and `set_max_expr_depths(16, 8)`.
- Scripts mutate a bounded `ActionBuffer` (never direct `rapier2d` handles); `sim-core` validates, clamps, and applies buffered actions in deterministic entity-ID order at the end of the substep.
