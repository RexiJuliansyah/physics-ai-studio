# Signature VFX Preview Lab (`sim-cli vfx-preview`), Schema v1

`sim-cli vfx-preview` produces deterministic visual diagnostic packages for a single observed Signature Ultimate occurrence from an immutable `capture_schema_version: 1` production capture directory.

It reuses the production simulation replay, `ExpandedTimeline`, `FxState`, `Camera2D` (including HUD clearance), full-roster palette/role/thickness resolution, and all eight `draw_sig_*` geometry functions without modifying `sim-core` snapshots or creating a second renderer. Visibility filtering happens strictly at mesh emission (`build_scene_mesh_selected` / `OffscreenRenderer::render_frame_selected`).

## CLI Syntax

```powershell
sim-cli vfx-preview `
  --capture <CAPTURE_DIR> `
  --runner-id <RUNNER_ID> `
  --activation-ordinal <1-BASED-ORDINAL> `
  --view <match|isolated-cast|overlay-only> `
  --out-dir <NEW_EXCLUSIVE_DIR> `
  [--aspect <9:16|16:9>] `
  [--expect-kind <SERIALIZED_SIGNATURE_KIND>] `
  [--expect-tick <SIMULATION_TICK>] `
  [--pre-frames <N>] `
  [--post-frames <N>] `
  [--frames-global <START..END>] `
  [--context <owner-projectiles|global-fx>]... `
  [--context-runner <RUNNER_ID>]
```

### Examples

```powershell
$corpus = 'out/av-lab/m7.0a.4/20261225T003456Z-717ad9c-b383f1'

# 1. Production Match reference clip (portrait 9:16, default aspect from capture)
sim-cli vfx-preview `
  --capture "$corpus/04-executioner_axe-normal/capture" `
  --runner-id executioner_axe --activation-ordinal 1 `
  --expect-kind guillotine_rampage --expect-tick 1 `
  --view match --out-dir out/vfx-preview-demo/m7.0b/04-axe-normal-match-9x16

# 2. Strict Isolated Cast on Boss 2nd activation crossing Mini-KO hold/shatter
sim-cli vfx-preview `
  --capture "$corpus/10-test-raid-w6-1v5/capture" `
  --runner-id boss_executioner_axe --activation-ordinal 2 `
  --expect-kind guillotine_rampage --expect-tick 165 `
  --view isolated-cast --out-dir out/vfx-preview-demo/m7.0b/10-raid-boss-ord2-miniko-9x16

# 3. Isolated Cast + owner-projectiles context + extended post-roll (90 frames) for Arcane Wand tail
sim-cli vfx-preview `
  --capture "$corpus/08-arcane_wand/capture" `
  --runner-id arcane_wand --activation-ordinal 1 `
  --view isolated-cast --context owner-projectiles --post-frames 90 `
  --out-dir out/vfx-preview-demo/m7.0b/08-wand-tail-proj-9x16

# 4. Landscape 16:9 Overlay Only + owner-projectiles on Raider in simultaneous 6-runner raid
sim-cli vfx-preview `
  --capture "$corpus/10-test-raid-w6-1v5/capture" `
  --runner-id raider_4_titan_bow --activation-ordinal 1 `
  --view overlay-only --context owner-projectiles --aspect 16:9 `
  --out-dir out/vfx-preview-demo/m7.0b/11-raid-raider-simul-16x9

# 5. Continuation clip using explicit inclusive global presentation frame range
sim-cli vfx-preview `
  --capture "$corpus/08-arcane_wand/capture" `
  --runner-id arcane_wand --activation-ordinal 1 `
  --view isolated-cast --context owner-projectiles --frames-global 146..220 `
  --out-dir out/vfx-preview-demo/wand-tail-part2
```

## Views, Layer Selection, and Attribution

Full-roster palette resolution (`resolve_scene_orb_palettes`), raid detection (`is_raid_layout`), role thickness multipliers (`1.45x` Raid Boss, `0.75x` Raider, `1.0x` Normal), and production `Camera2D` framing (with HUD clearance and impact shake/punch/zoom) are computed **before** any diagnostic filter runs.

| View | Background | Visible Layers (Default / Strict) | Optional Context Flags |
|---|---|---|---|
| `match` | Production theme (`Colosseum` / `Dark`) | Full production scene (surroundings, floor, shadows, trails, walls/hazards, all fighters, all Signature overlays, all projectiles, HP readouts, FX, HUD) | None (rejected if supplied) |
| `isolated-cast` | Neutral `SURFACE` (`#16191E`) | Selected caster's orb trail, weapon slash trail, fighter body + weapon + Ultimate aura (selected occurrence only), and selected occurrence's Signature overlay | `--context owner-projectiles`, `--context global-fx`, `--context-runner <ID>` |
| `overlay-only` | Neutral `SURFACE` (`#16191E`) | Selected occurrence's Signature overlay geometry only | `--context owner-projectiles`, `--context global-fx` (`--context-runner` rejected) |

### Strict vs. Contextual Attribution Contract

- **Selected Signature overlay & Ultimate aura:** Filtered live on every display snapshot (`base`, `hold`, `pre_shatter_hold`, `shatter`, `interpolated`, and post-KO follow-through) by tracking per-runner `UltimateActivated` ordinals in Pass 2. A later activation by the same runner never leaks into an earlier occurrence.
- **Owner projectiles (`--context owner-projectiles`):** Displays live projectiles whose `owner_id == runner_id` (including pre-existing or post-cast projectiles). Always labeled `"owner_known_cast_unknown"` in `preview-manifest.json` and contact sheets; `projectile_to_cast` remains `null`.
- **Global FX (`--context global-fx`):** Displays the full unattributed `draw_fx_layer` (particles, shock rings, callouts) as `"unattributed_global_context"`.
- **Melee hits:** `melee_impact_to_cast` remains `null` because production `SimEvent::Impact` does not expose `cast_id`. Context combat events are annotated with `"occurrence_attribution": null` and never fabricated as confirmed cast hits.

## Output Package Layout & `preview_schema_version: 1`

Each invocation creates `--out-dir` exclusively (`create_dir`) and refuses to overwrite existing directories or write inside immutable baselines (`out/av-lab/baseline/`, `out/av-lab/m7.0a.4/`) or the source capture.

```text
<out-dir>/
├── preview-manifest.json     # Independent preview_schema_version: 1 contract
├── match.mp4                 # Current-build silent 60 FPS H.264 Match reference clip
├── isolated-cast.mp4         # Present when --view isolated-cast (silent 60 FPS H.264)
├── overlay-only.mp4          # Present when --view overlay-only (silent 60 FPS H.264)
├── contact-sheet.png         # Evidence-aligned phase contact sheet (full frame, no crop)
├── motion-strip.png          # Consecutive 5-frame strip around observed release/impact
├── tiles.json                # Full tile-to-frame/tick/phase/hash & ffprobe validation index
├── frames/*.rgba             # Packed RGBA8 samples (max 16 total across all views)
└── png/*.png                 # Lossless full-resolution PNGs derived from frames/*.rgba
```

### Distinct Provenance Identities in `preview-manifest.json`

`preview-manifest.json` keeps five provenance identities explicitly separate:

1. **`source_capture`:** Source capture directory, `capture_schema_version`, `manifest_sha256`, `configuration_fingerprint`, `seed`, `source_state_hash`, `source_pcm_sha256`, and `checksum_verified`.
2. **`historical_match`:** Source `production.mp4` path, SHA-256 (verified via `checksums.json` when present), aspect, historical adapter/backend, source commit, historical build executable SHA-256, and explicit `matches_current_executable` / `matches_current_aspect` flags. Historical pixels are never silently treated as current-build Match pixels.
3. **`current_renderer`:** Crate version, current `executable` path & `executable_sha256`, `build_source_commit`, runtime git commit/dirty flags, actual WGPU `adapter`/`backend`, and `ffmpeg_version`.
4. **`current_match`:** Current-build `match.mp4` SHA-256, aspect, dimensions, frame range, `effective_configuration_fingerprint`, and raw RGBA sample entries.
5. **`diagnostic`:** `null` for `--view match`, or current-build diagnostic MP4 SHA-256, view name, `SURFACE (#16191E)` background token, and raw RGBA sample entries.

`replay_verification` attests simulation state hash parity across all ticks, event-order parity, presentation timeline parity, and mastered procedural SFX PCM SHA-256 parity against the source capture.

### Follow-Through Metadata, Silent Video, and Unknown Attribution Scope

- **Follow-through metadata scope:** When a preview window extends into or past Final KO, Pass 2 initializes and renders `WinnerFollowThrough` identically to production while enforcing occurrence selection on `shatter` and post-KO `tail_display` snapshots. Because `export_vfx_preview` stops Pass 2 immediately after `last_frame`, `ExportSummary::{follow_through_frames, follow_through_duration_secs, follow_through_arc_deg}` only report non-zero values when the rendered window reaches the KO split frame (otherwise `0` / `0.0`). Neither `capture_schema_version: 1` nor `preview_schema_version: 1` emits a dedicated `"follow_through"` `presentation_kind` or exports `follow_through_*` fields in `preview-manifest.json`; post-KO follow-through frames appear in `presentation.jsonl` and `tiles.json` as `"base"` records immediately following the `"shatter"` frame (`ko_split: true`).
- **Silent diagnostic video:** Both `match.mp4` and any diagnostic clip (`isolated-cast.mp4` / `overlay-only.mp4`) are encoded as silent 60 FPS H.264 streams (`audio: "none"` in `preview-manifest.json`, validated by `ffprobe` to contain a single video stream and no audio streams). Source audio routing (`source_audio_route`) and full-replay mastered procedural SFX PCM SHA-256 parity (`replay_verification.mastered_sfx_pcm_matched`) are verified against the source capture without muxing audio into diagnostic clips.
- **Unknown cast attribution:** Because production `SimEvent` records do not expose `cast_id`, `layers.attributions.melee_impact_to_cast` and `layers.attributions.projectile_to_cast` are always `null`. Enabled `--context owner-projectiles` entries are labeled `"owner_known_cast_unknown"`, `--context global-fx` is labeled `"unattributed_global_context"`, and all `context_events` in `tiles.json` carry `"occurrence_attribution": null`.

## Phase Contact Sheet & Motion Strip (`scripts/vfx_preview_sheet.py`)

`sim-cli vfx-preview` pipes the draft manifest to `scripts/vfx_preview_sheet.py <out-dir> --input -` over stdin (no stray intermediate file is left on disk). The script can also be run standalone against an existing preview directory.

- **Aspect preservation:** Tiles scale cleanly to `270×480` (9:16) or `480×270` (16:9) on `DESIGN.md` slate tokens (`#16191E` / `#1E2229` / `#313742` / `#D99B4E`) with the entire frame visible, zero auto-cropping, and zero color normalization.
- **Pixel provenance:** Uses packed `frames/*.rgba` (`raw_rgba`, checksum-verified) when captured, and decodes exact H.264 frames (`decoded_h264`, referencing MP4 SHA-256) whenever the 16-frame raw RGBA cap is exhausted.
- **Phase anchors:** Prioritizes clip endpoints, pre-activation frame (labeled `pre-act=unavail` when unavailable at frame 0 or trimmed), telegraph start, end of anticipation, release (`active`), step/empowered transitions, detonate, hold/shatter spans (`pre_shatter_hold` + `shatter`), first observed context event, and cast end.
- **Motion strip:** Consecutive output frames centered on observed `release`, falling back to `context_impact`, or `no_observed_release_or_impact` without fabricating transitions.

## Defaults, Resource Bounds, and Failure Handling

| Parameter | Default / Limit |
|---|---|
| `preview_schema_version` | `1` (independent of `capture_schema_version: 1`) |
| Diagnostic audio | Silent (`audio: "none"`) |
| Pre-roll / Post-roll | `15` / `30` output frames (`--pre-frames` / `--post-frames`) |
| Max diagnostic clip length | `300` output frames (`--frames-global` supports continuation) |
| Max raw RGBA samples | `16` total per package (up to 8 per view in 2-view packages) |
| Sidecar storage quota | `256 MiB` excluding `.mp4`, with `1 MiB` manifest reserve |
| Input timeline bounds | `32 MiB` combined, `100,000` records per JSONL stream |

Publication follows the exclusive same-directory staging (`*.part`) + `flush()`/`sync_all()` + `hard_link` contract in `docs/production-capture.md`. Stale `.part` files are never overwritten; post-publication `.part` removal failures preserve the published artifact and record `retained_staging_files`; validation failures exit non-zero before creating `--out-dir`; runtime failures publish a `FAILED`/`PARTIAL` manifest and exit non-zero.
