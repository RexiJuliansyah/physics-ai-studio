# Milestone 4.5 — Shorts Safe-Zone HUD, Visual/Game-Feel Polish & Audio/BGM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade `sim-render` and `sim-cli` to match the flat 2D top-down 9:16 YouTube Shorts target (`docs/references/shorts_9x16_target.jpeg`) with a 22% unobstructed bottom safe zone, procedural weapon badges, arc slash trails, `@kurok2d` eyes, anti-overlap callouts, polished SFX, and FFmpeg-native `--bgm` mixing with zero new Cargo crates.

**Architecture:** All changes stay strictly inside `crates/sim-render` and `crates/sim-cli` (`crates/sim-core` remains untouched, 100% headless, and `#![forbid(unsafe_code)]`). Procedural 2D vector geometry in `MeshBuilder` draws the weapon icon badges, archetype-specific blades, `@kurok2d` eyes, and semi-transparent slash trails, while `ffmpeg`'s `-filter_complex` handles BGM decoding, looping, volume scaling, trimming, and 1-second fade-out without adding any Rust audio dependencies.

**Tech Stack:** Rust (Edition 2024), `wgpu 31.0`, `hound 3.5`, `clap 4.6`, CLI `ffmpeg` / `ffprobe`.

**Spec:** `DESIGN.md` (Export Video Visual Layouts — 9:16), `docs/FSD.md` (F4), `docs/ARCHITECTURE.md` (Section 7 — M4.5), `docs/references/shorts_9x16_target.jpeg`.

## Global Constraints
- Zero new crates added to root `Cargo.toml` (procedural vector badges in `MeshBuilder`; BGM decoded/looped/mixed via `ffmpeg` `-filter_complex`).
- `#![forbid(unsafe_code)]`, zero `.unwrap()` / `.expect()` / `panic!` in production paths.
- Strictly non-neon *Ancient Stone Colosseum* color tokens from `DESIGN.md` (`palette.rs`).
- `BTreeMap` / `BTreeSet` only for any iterated state (no `HashMap`).
- `Ult` gauge bar is **not** rendered in M4.5 (reserved for M5).
- `sim-core` remains 100% unmodified and headless; AC-1 through AC-4 regression tests must stay green.

## Review Focus
1. **Bottom 22% Shorts Safe Zone purity:** No HUD, stats pill, or arena pixels may intrude into `y >= 1498` (`1920 * 0.78`) on 9:16 renders.
2. **Slash trail edge cases:** 0 samples (tick 0), 1 sample, rapid angle wrap-around across `±π`, and eliminated contestants must never produce giant full-screen triangles or panics.
3. **Short-video BGM fade-out:** When `--max-ticks` produces a video `< 1.0s` (e.g., 30 ticks = 0.5s), `afade` start time `st` must clamp to `>= 0.0` (`fade_dur = duration.min(1.0)`) so `ffmpeg` never fails.
4. **BGM combined with `--no-audio`:** Passing `--bgm <file> --no-audio` must still mux the looped, faded BGM cleanly as 48 kHz stereo AAC without referencing a missing SFX input stream.
5. **Invalid `--bgm` / `--bgm-volume` inputs:** Missing BGM file, directory path, NaN/Inf, `< 0.0`, or `> 1.0` volume must fail fast with structured `RenderError::InvalidConfig` and non-zero CLI exit before spawning WGPU/FFmpeg.

---

## File Map
- Modify: `crates/sim-render/src/camera.rs` — Support vertical screen-center offset (`screen_center_y_px`) so the 9:16 circular arena frames cleanly between the top HUD cards and bottom stats pill with 22% bottom safe zone.
- Modify: `crates/sim-render/src/mesh.rs` — Add procedural quad/arc slash trail primitive, archetype-specific blade & hilt geometry (curved katana + tsuba vs broad greatsword + crossguard), `@kurok2d` sharp eye polygons, procedural HUD weapon icon badges, and thicker 8-direction manga text outline.
- Modify: `crates/sim-render/src/fx.rs` — Add per-runner deterministic weapon angle trail history (`BTreeMap<String, VecDeque<WeaponTrailSample>>`), floating damage callouts (`-18`), and deterministic anti-overlap placement / spatial cooldown for `PARRY!` callouts.
- Modify: `crates/sim-render/src/scene.rs` — Implement 9:16 Shorts Safe-Zone HUD layout (top safe margin, matchup header, 2 flat dark-slate cards with accent strip + weapon badge + compact passive stats + HP bar, compact `TIME | PARRY | HITS` pill, 22% empty bottom), render slash trails, archetype blades, `@kurok2d` eyes, and outlined callouts.
- Modify: `crates/sim-render/src/audio.rs` — Tune `WallBounce` (~40% quieter, dry short stone knock) and upgrade `Parry` with deterministic combo-rising pitch + thin metallic scrape layer.
- Modify: `crates/sim-render/src/export.rs` — Add `bgm_path: Option<PathBuf>` and `bgm_volume: f32` (`DEFAULT_BGM_VOLUME = 0.25`) to `ExportOptions`, validate inputs, and build FFmpeg `-filter_complex` (loop, trim, volume, 1s fade-out, mix with SFX).
- Modify: `crates/sim-render/src/lib.rs` — Re-export `DEFAULT_BGM_VOLUME`.
- Modify: `crates/sim-cli/src/main.rs` — Add `--bgm <path>` and `--bgm-volume <0.0..=1.0>` flags to `sim-cli render`.
- Modify: `crates/sim-render/tests/offscreen_render.rs` — Add unit/integration tests for 9:16 bottom 22% safe zone, slash trail safety (0/many/wrap-around), anti-overlap callouts, and SFX tuning.
- Modify: `crates/sim-cli/tests/cli_render.rs` — Add `--bgm` end-to-end WAV render + `ffprobe` test and invalid `--bgm` / `--bgm-volume` error-exit tests.
- Modify: `CHANGELOG.md` — Record Milestone 4.5 completion.

---

### Task 1: 9:16 Safe-Zone Camera Framing & Shorts HUD Layout

**Files:**
- Modify: `crates/sim-render/src/camera.rs`
- Modify: `crates/sim-render/src/mesh.rs`
- Modify: `crates/sim-render/src/scene.rs`
- Test: `crates/sim-render/tests/offscreen_render.rs`

**Interfaces:**
- `Camera2D::screen_center_px: [f32; 2]` (for `9:16`: `[540.0, 916.0]`; for `16:9`: `[960.0, 540.0]`)
- `MeshBuilder::push_weapon_icon_badge(cam, x, y, size, archetype, accent)`
- 9:16 pixel map (`1080x1920`):
  - `y = 0..=200`: Empty top safe margin (~10.4%)
  - `y = 204..=256`: Matchup header (`<LEFT> VS <RIGHT>`)
  - `y = 286..=436`: 2 flat dark-slate HUD cards (`x = 36`, `w = 492`, `gap = 24`, `h = 150`) with `10px` left accent strip, `56x56` procedural weapon icon badge, name, passive stats (`DMG` + `SPD`/`PARRY`), and HP bar (no `ULT` bar)
  - `y ≈ 476..=1356`: Center circular arena (`diameter ≈ 880px`)
  - `y = 1404..=1476`: Compact stats pill (`TIME | PARRY | HITS`, `w = 720`, `h = 72`, centered)
  - `y = 1498..=1920`: 100% unobstructed `#16191E` bottom safe zone (`422px` = `22.0%`)

- [ ] **Step 1: Write failing test `shorts_9x16_bottom_safe_zone_is_unobstructed` in `crates/sim-render/tests/offscreen_render.rs`**
  Render a 9:16 frame from `default_colosseum_match(48_243)` and assert every pixel in `y >= 1500` (`1920 * 0.78125`) equals the `#16191E` backdrop RGB (`[0x16, 0x19, 0x1E]` within `±1` sRGB tolerance), and verify non-backdrop HUD pixels exist in both the header/card band (`y = 200..440`) and the stats pill band (`y = 1400..1480`).
- [ ] **Step 2: Run test to verify it fails**
  Run: `cargo test -p sim-render shorts_9x16_bottom_safe_zone_is_unobstructed -- --exact`
  Expected: FAIL (current footer strip occupies `y = 1780..1920`).
- [ ] **Step 3: Implement `Camera2D` vertical framing, `push_weapon_icon_badge`, and 9:16 HUD layout in `camera.rs`, `mesh.rs`, and `scene.rs`**
- [ ] **Step 4: Run test to verify it passes**
  Run: `cargo test -p sim-render shorts_9x16_bottom_safe_zone_is_unobstructed -- --exact`
  Expected: PASS.

---

### Task 2: Slash Trails, Archetype Blades, `@kurok2d` Eyes & Anti-Overlap Callouts

**Files:**
- Modify: `crates/sim-render/src/fx.rs`
- Modify: `crates/sim-render/src/mesh.rs`
- Modify: `crates/sim-render/src/scene.rs`
- Test: `crates/sim-render/tests/offscreen_render.rs`

**Interfaces:**
- `fx::WeaponTrailSample { position: [f32; 2], weapon_angle: f32, weapon_scale: f32 }`
- `FxState::weapon_trails: BTreeMap<String, VecDeque<WeaponTrailSample>>` (max `7` samples per active runner; cleared when `eliminated`)
- `fx::CalloutKind { Parry, Damage, Ko }`
- `FxState::update(&mut self, snapshot: &RenderSnapshot)` spawns `-<dmg>` on `SimEvent::Impact`, enforces spatial/temporal cooldown + deterministic anti-overlap offset on callouts (cap `8` active)
- `MeshBuilder::push_world_quad_gradient(cam, pts: [[f32; 2]; 4], colors: [LinearColor; 4])`
- `MeshBuilder::push_world_katana_blade(...)`, `push_world_greatsword_blade(...)`, `push_world_kurok_eyes(...)`

- [ ] **Step 1: Write failing tests in `crates/sim-render/tests/offscreen_render.rs`**
  - `slash_trail_handles_zero_single_and_many_samples_without_panic`: test `FxState` at tick 0 (0 trails), tick 1 (1 sample), and 60+ ticks (capped at 7), plus angle wrap-around across `±π`, rendering through `OffscreenRenderer` cleanly.
  - `callouts_spawn_damage_numbers_and_avoid_overlap`: feed simultaneous `SimEvent::Parry` and `SimEvent::Impact` at identical coordinates into `FxState::update` and assert `-18` damage callout is created and active callouts maintain minimum separation (`>= 0.55m`).
- [ ] **Step 2: Run tests to verify they fail**
  Run: `cargo test -p sim-render slash_trail_handles_zero_single_and_many_samples_without_panic`
  Expected: FAIL (missing trail/callout types).
- [ ] **Step 3: Implement slash trail history, anti-overlap callouts, archetype blades, `@kurok2d` eyes, and thick ink outlines in `fx.rs`, `mesh.rs`, and `scene.rs`**
- [ ] **Step 4: Run tests to verify they pass**
  Run: `cargo test -p sim-render`
  Expected: PASS.

---

### Task 3: SFX Polish (`WallBounce` & Combo-Pitch `Parry`)

**Files:**
- Modify: `crates/sim-render/src/audio.rs`
- Test: `crates/sim-render/tests/offscreen_render.rs`

**Interfaces:**
- `AudioTrack` tracks `last_parry_frame: Option<u64>` and `parry_combo: u32` (increments when consecutive parries are within `120` frames, resets otherwise).
- `mix_wall_tap`: gain scaled down ~40% (`0.06..=0.22`), `38ms` dry stone knock (`190 Hz` + crisp stone transient, `-t * 115.0` decay).
- `mix_parry_clang(start_frame, gain, pan, combo)`: deterministic pitch multiplier `1.0 + (combo.min(8) as f32) * 0.045` + thin metallic scrape layer (`4200–6400 Hz` modulated over `90ms`).

- [ ] **Step 1: Write failing test `audio_wall_bounce_is_subdued_and_parry_pitch_varies_with_combo` in `crates/sim-render/tests/offscreen_render.rs`**
  Compare peak amplitude of a `WallBounce` event (`<= 0.25`) against an `Impact` event, and verify two consecutive `Parry` events produce deterministically distinct waveforms (`samples_parry_1 != samples_parry_2`) while remaining 100% repeatable across runs.
- [ ] **Step 2: Run test to verify it fails**
  Run: `cargo test -p sim-render audio_wall_bounce_is_subdued_and_parry_pitch_varies_with_combo -- --exact`
  Expected: FAIL (identical parry waveforms / louder wall bounce).
- [ ] **Step 3: Update `AudioTrack` in `crates/sim-render/src/audio.rs`**
- [ ] **Step 4: Run test to verify it passes**
  Run: `cargo test -p sim-render audio_wall_bounce_is_subdued_and_parry_pitch_varies_with_combo -- --exact`
  Expected: PASS.

---

### Task 4: `--bgm` & `--bgm-volume` FFmpeg Filtergraph Pipeline (`sim-render` & `sim-cli`)

**Files:**
- Modify: `crates/sim-render/src/export.rs`
- Modify: `crates/sim-render/src/lib.rs`
- Modify: `crates/sim-cli/src/main.rs`
- Test: `crates/sim-cli/tests/cli_render.rs`

**Interfaces:**
- `pub const DEFAULT_BGM_VOLUME: f32 = 0.25;`
- `ExportOptions`: add `pub bgm_path: Option<PathBuf>` and `pub bgm_volume: f32` (default `DEFAULT_BGM_VOLUME` in `ExportOptions::new`).
- `sim-cli render`: add `--bgm <path>` and `--bgm-volume <0.0..=1.0>` (default `0.25`).
- FFmpeg filtergraph: `-stream_loop -1 -i <bgm>`, `aformat=sample_rates=48000:channel_layouts=stereo,atrim=0:<dur>,asetpts=PTS-STARTPTS,volume=<vol>,afade=t=out:st=<fade_start>:d=<fade_dur>`, mixed with SFX via `amix=inputs=2:duration=first:dropout_transition=0:normalize=0,alimiter=limit=0.95` (or solo BGM if `--no-audio`).

- [ ] **Step 1: Write failing tests in `crates/sim-cli/tests/cli_render.rs`**
  - `cli_render_with_bgm_wav_exports_valid_60fps_mp4_verified_by_ffprobe`: generate a short 0.5s temporary 48 kHz WAV file (shorter than the 1.0s / 60-tick render to exercise looping + trimming + fade-out), run `sim-cli render --aspect 9:16 --max-ticks 60 --bgm <tmp.wav> --bgm-volume 0.25`, and verify via `ffprobe`: `h264`, `yuv420p`, `60/1`, `1080x1920`, `aac`, `48000`, `2` channels.
  - `cli_render_rejects_invalid_bgm_path_and_volume`: verify non-zero exit when `--bgm` does not exist, points to a directory, or `--bgm-volume` is `-0.1` or `1.5`.
- [ ] **Step 2: Run tests to verify they fail**
  Run: `cargo test -p sim-cli --test cli_render`
  Expected: FAIL (unrecognized `--bgm` flag).
- [ ] **Step 3: Implement `ExportOptions` BGM fields, validation, FFmpeg filtergraph in `export.rs`, re-export in `lib.rs`, and CLI flags in `crates/sim-cli/src/main.rs`**
- [ ] **Step 4: Run tests to verify they pass**
  Run: `cargo test -p sim-cli --test cli_render`
  Expected: PASS.

---

### Task 5: Full Workspace Gate, Visual Verification Render & Changelog

**Files:**
- Modify: `CHANGELOG.md`
- Output (untracked): `out/kurok2d_seed_48243_m45.mp4`

- [ ] **Step 1: Run full workspace gate**
  - `cargo fmt --all -- --check`
  - `cargo clippy --workspace --all-targets --all-features -- -D warnings`
  - `cargo test --workspace`
- [ ] **Step 2: Render `seed 48243` (9:16) to `out/kurok2d_seed_48243_m45.mp4`** (with `--bgm` as well if any audio file exists in `assets/audio/bgm/`).
- [ ] **Step 3: Update `CHANGELOG.md`** with Milestone 4.5 deliverables.
