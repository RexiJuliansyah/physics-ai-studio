# Signature SFX Preview Lab (`sim-cli sfx-preview`), Schema v1

`sim-cli sfx-preview` provides deterministic audio inspection, component isolation, stem decomposition, exact production PCM slicing, and optional audiovisual synchronization using the **actual production DSP, scheduling, cooldown, ducking, and `MasterBus` pipeline** in `sim-render` (zero duplicate DSP engine, zero changes to `sim-core` or production sound recipes).

The existing legacy default 19-cue demo reel (`sim-cli sfx-preview [--out <WAV>] [--seed <SEED>]`) is preserved bit-for-bit, including CLI arguments, stdout contract, and output PCM bytes.

## CLI Syntax

### 1. Legacy 19-Cue Demo Reel (Default)

```powershell
sim-cli sfx-preview [--out <OUT_WAV>] [--seed <U64>]
```

### 2. Standalone Procedural Recipe & 14-Recipe Legacy Catalog Mode

```powershell
sim-cli sfx-preview `
  --recipe <SLUG|all> `
  --out-dir <NEW_EXCLUSIVE_DIR> `
  [--seed <U64>] `
  [--pitch <0.5..=2.0>] `
  [--intensity <0.0..=1.0>] `
  [--gain <0.0<..=4.0>] `
  [--pan <-1.0..=1.0>] `
  [--emit-components] `
  [--emit-mastered-audition]
```

Valid `<SLUG>` values (also accepts `snake_case` or `UpperCamelCase`):
- **Legacy 14-recipe core catalog (`SfxKind::ALL`, enumerated by `--recipe all`):** `parry`, `slash-light`, `hit-heavy`, `pierce-thrust`, `bow-release`, `magic-cast`, `shield-block`, `ultimate-trigger`, `ko-finish`, `mini-ko`, `wall-tap`, `wall-clack`, `hazard-grind`, `impact-punch`.
- **Signature-only recipes (`SfxKind::SIGNATURE_RECIPES`, direct single-recipe access)**
  - `guillotine-rampage` is the Executioner Axe activation (`SfxKind::GuillotineRampage`, 120 ms, 5,760 samples). Its four in-pass components are `iron_edge`, `iron_modes`, `low_mid_weight` and `blade_air`.
  - `iaido-flash-cut` is the Demon Katana activation (`SfxKind::IaidoFlashCut`, 90 ms, 4,320 samples). Its four in-pass components are `unsheathe`, `steel_edge`, `metal_modes` and `air_slice`.
  - `seismic-cleave` is the Dragon Slayer activation (`SfxKind::SeismicCleave`, 160 ms, 7,680 samples). Its three in-pass components are `blade_pressure`, `loaded_air` and `stone_grain`.
  - `starfall-ricochet` is the Arcane Wand activation (`SfxKind::StarfallRicochet`, 105 ms, 5,040 samples). Its three in-pass components are `arcane_chime`, `crystal_sparkle` and `star_shimmer`.
  - `cyclone-volley` is the Titan Bow activation (`SfxKind::CycloneVolley`, 85 ms, 4,080 samples). Its three in-pass components are `string_tension`, `bow_fibers` and `wind_vane`.
  - `aegis-bastion-nova` is the Aegis Shield activation (`SfxKind::AegisBastionNova`, 115 ms, 5,520 samples). Its three in-pass components are `shield_seat`, `bastion_lock` and `plate_air`.
  - `triple-skewer` is the Primal Spear activation (`SfxKind::TripleSkewer`, 70 ms, 3,360 samples). Its three in-pass components are `spear_tension`, `tip_friction` and `shaft_reed`.
  - `gladiator-crescent` is the Colosseum Gladius activation (`SfxKind::GladiatorCrescent`, 85 ms, 4,080 samples). Its three in-pass components are `bronze_modes`, `gladius_edge` and `bronze_air`.

**Legacy catalog compatibility:** `SfxKind::ALL` intentionally retains the original 14 legacy recipes, `--recipe all` intentionally enumerates only those 14 legacy recipes in `CATALOG_COMPONENT_PRIORITY` order (`33` total components under the `32`-file cap, with `HazardGrind.grit` recorded as omitted), and the default legacy 19-cue reel (`sim-cli sfx-preview [--out ...] [--seed ...]`) remains unchanged and bit-identical. Inspect Signature-only recipes and all of their components directly via `--recipe <SLUG> --emit-components` (for example, `--recipe guillotine-rampage --emit-components`).

### 3. Production Occurrence Audio Mode (with Optional M7.0B AV Sync)

```powershell
sim-cli sfx-preview `
  --capture <CAPTURE_DIR> `
  --runner-id <RUNNER_ID> `
  --activation-ordinal <1-BASED-ORDINAL> `
  --out-dir <NEW_EXCLUSIVE_DIR> `
  [--mode <strict|runner-context|match-context>] `
  [--expect-kind <SERIALIZED_SIGNATURE_KIND>] `
  [--expect-tick <SIMULATION_TICK>] `
  [--pre-frames <N>] `
  [--post-frames <N>] `
  [--frames-global <START..END>] `
  [--include-movement-sfx] `
  [--exclude-eliminations] `
  [--emit-voices] `
  [--emit-stems] `
  [--emit-components] `
  [--sync-vfx-dir <VFX_PREVIEW_DIR>]
```

### Examples

```powershell
$corpus = 'out/av-lab/m7.0a.4/20261225T003456Z-717ad9c-b383f1'
$vfx    = 'out/vfx-preview-demo/m7.0b'

# 1. Legacy 19-cue demo reel (bit-identical to M7.0A.2 historical baseline)
sim-cli sfx-preview --out out/sfx-preview-demo/m7.0c/00-legacy-reel.wav --seed 48209

# 2. All 14 procedural recipes + in-pass additive components (32-file cap + 1 documented omission)
sim-cli sfx-preview --recipe all --seed 48209 --emit-components `
  --out-dir out/sfx-preview-demo/m7.0c/01-recipe-catalog-all14

# 3. Reproduce the single omitted catalog component (HazardGrind.grit) solo + diagnostic mastered audition
sim-cli sfx-preview --recipe hazard-grind --seed 48209 --emit-components --emit-mastered-audition `
  --out-dir out/sfx-preview-demo/m7.0c/02-recipe-hazard-grind-solo

# 3b. Audition Signature-only recipe directly with all 4 genuine components + diagnostic mastered audition
sim-cli sfx-preview --recipe guillotine-rampage --seed 48209 --gain 0.9 --emit-components --emit-mastered-audition `
  --out-dir out/sfx-preview-demo/m7.1/guillotine-rampage-solo
sim-cli sfx-preview --recipe iaido-flash-cut --seed 48209 --gain 0.9 --emit-components --emit-mastered-audition `
  --out-dir out/sfx-preview-demo/m7.2/iaido-flash-cut-solo

# 4. Empowered Executioner Axe occurrence (Enraged on Bus::Sfx ducked -6 dB + stems + components)
sim-cli sfx-preview `
  --capture "$corpus/09-executioner_axe-empowered/capture" `
  --runner-id executioner_axe --activation-ordinal 1 `
  --mode runner-context --emit-voices --emit-stems --emit-components `
  --out-dir out/sfx-preview-demo/m7.0c/11-executioner_axe-empowered-ord1

# 5. Pre-window overlapping audio tails & active ducking (global frames 5..70)
sim-cli sfx-preview `
  --capture "$corpus/09-executioner_axe-empowered/capture" `
  --runner-id executioner_axe --activation-ordinal 1 `
  --mode runner-context --frames-global 5..70 --emit-voices --emit-stems `
  --out-dir out/sfx-preview-demo/m7.0c/12-axe-empowered-prewindow-tail

# 6. W6 Boss 2nd activation crossing Mini-KO split + FallbackKoPunch + 9:16 AV sync (-c:v copy)
sim-cli sfx-preview `
  --capture "$corpus/10-test-raid-w6-1v5/capture" `
  --runner-id boss_executioner_axe --activation-ordinal 2 `
  --mode runner-context --emit-voices --emit-stems --emit-components `
  --sync-vfx-dir "$vfx/10-raid-boss-ord2-miniko-9x16" `
  --out-dir out/sfx-preview-demo/m7.0c/14-raid-boss-ord2-runner-sync

# 7. Simultaneous 6x Raid activation (raw peak > 1.0 -> automatic safe audition attenuation) + 16:9 AV sync
sim-cli sfx-preview `
  --capture "$corpus/10-test-raid-w6-1v5/capture" `
  --runner-id raider_4_titan_bow --activation-ordinal 1 `
  --mode match-context --emit-voices --emit-stems `
  --sync-vfx-dir "$vfx/11-raid-raider-simul-16x9" `
  --out-dir out/sfx-preview-demo/m7.0c/16-raid-simul-6x-sync
```

## Six-Boundary Audio Provenance & Observation Matrix

Every WAV emitted by `sim-cli sfx-preview` records its exact observation boundary, sample format, and DSP processing flags in `audio-preview-manifest.json`:

| Boundary | Artifact(s) | Format (48 kHz) | Production Voice Normalization | Gain & Pan | Ducking | Nonlinear Master | Reconstruction Scope |
|---|---|---|---|---|---|---|---|
| **1 — Internal Components** | `components/vNNNN_<slug>_<comp>.wav` / `components/<slug>_<comp>.wav` | Mono `pcm_f32le` | Inherited from parent voice (`finalize` + `output_gain`; no post-observation normalization) | No | No | No | **Component-to-parent-voice:** sum of all components of a voice == parent mono voice (`<= 1e-6`). A single component alone does **not** reconstruct the parent voice or production mix. |
| **2 — Complete Synthesized Voices** | `voices/vNNNN_fFFFF_<slug>.wav`, `recipe_voice.wav`, `recipes/<slug>.wav` | Mono `pcm_f32le` | Yes (production `finalize` + micro-variation + `output_gain`; no post-observation normalization) | No | No | No | **Voice-to-bus input:** bit-identical to `synthesize()`; scaled by stereo `gain`/`pan` into Boundary 4 buses. A single voice alone does **not** reconstruct the full mix. |
| **3 — Post-Gain/Pan Selected Sequence** | `sequence_selected_pre_master.wav` | Stereo `pcm_f32le` | Inherited from voices (no post-observation normalization or clipping) | Yes | Yes (full-match `Ducker` + single Case A tail fade) | No | **Pre-master partition:** independently accumulated `selected + complement == pre_master_mix` (`<= 1e-6`). |
| **4 — Raw Buses** | `stems/sfx_bus_raw.wav`, `stems/ult_bus.wav` | Stereo `pcm_f32le` | Inherited from voices (no post-observation normalization or clipping) | Yes | No (`ult_bus` is never ducked) | No | **Bus-to-pre-master:** `sfx_bus_raw * duck_envelope + ult_bus == pre_master_mix` (`<= 1e-6`). |
| **5 — Ducked / Pre-Master & Complement** | `stems/sfx_bus_ducked.wav`, `stems/pre_master_mix.wav`, `stems/complement_pre_master.wav`, `stems/duck_envelope.wav` (mono) | Stereo/Mono `pcm_f32le` | Inherited from voices (except `duck_envelope`; no post-observation normalization or clipping) | Yes (except `duck_envelope`) | Yes | No | **Pre-master equivalence:** `sfx_bus_ducked + ult_bus == pre_master_mix` and independent `selected + complement == pre_master_mix` (`<= 1e-6`). |
| **6 — Mastered Production PCM / Audition** | `production_context_sfx.wav` (`pcm_s16le`), optional `sequence_selected_audition.wav` (`pcm_s16le`), optional `recipe_audition_mastered.wav` (`pcm_s16le`) | Stereo `pcm_s16le` | Inherited from voices (`sequence_selected_audition` applies recorded linear sample-peak attenuation) | Yes | Yes (`production_context_sfx`, `sequence_selected_audition`) | Yes (`production_context_sfx`, `recipe_audition_mastered`); No (`sequence_selected_audition` is linear attenuation only) | **Full production master equivalence:** `production_context_sfx.wav` matches the exact byte slice of capture `audio/mastered_sfx_pcm.wav`. Audition WAVs are diagnostic rerenders (`reconstructs_production_mix: false`). |

### DSP, Normalization, and Reconstruction Semantics

- **Voice normalization vs. raw diagnostic exports:** Synthesized voices already include production `finalize` peak normalization, deterministic micro-variation, and per-recipe `output_gain` trim. Raw Float32 diagnostic artifacts (components, emitted voices, selected/complement sequences, and bus stems) receive **no** additional normalization, limiting, or clipping after their observation point.
- **Four distinct reconstruction levels:**
  1. *Component-to-parent-voice:* Summing all components of one voice reproduces that voice's mono post-`finalize` buffer within `<= 1e-6`. An individual component does **not** reconstruct the parent voice or the production mix.
  2. *Voice-to-bus:* Emitted mono voices scaled by their equal-power stereo `gain`/`pan` accumulate linearly into `sfx_bus_raw` and `ult_bus`.
  3. *Pre-master reconstruction:* Applying full-match `Ducker` and single Case A tail fade gives `sfx_bus_raw * duck_envelope + ult_bus == pre_master_mix` and independent `selected_pre_master + complement_pre_master == pre_master_mix` within `<= 1e-6` (explicit `max_abs`, `max_rel`, and `rms` errors are recorded in every occurrence manifest). Neither selected nor complement is ever derived by subtraction.
  4. *Full production master equivalence:* Running full-match `MasterBus` (`60 Hz` Butterworth HPF IIR + `tanh(1.3 * x) * 0.89125096` soft clipper) over the complete match pre-master mix and slicing to `[first_frame * 800, (last_frame + 1) * 800)` reproduces `production_context_sfx.wav` byte-for-byte against capture `audio/mastered_sfx_pcm.wav`. Because `MasterBus` is nonlinear, independently mastering stems will never sum to `production_context_sfx.wav`.
- **Manifest `reconstructs_production_mix` flag:** In `audio-preview-manifest.json`, `reconstructs_production_mix: true` marks genuine observational artifacts that participate faithfully in the linear/master reconstruction chain above (as opposed to diagnostic rerenders such as `sequence_selected_audition.wav` or `recipe_audition_mastered.wav`, which set `reconstructs_production_mix: false`); it does not imply that a single component or voice file alone equals the complete production mix.
- **Zero duplicate DSP & full-match history:** `synthesize_with_components` executes the exact same synthesis loop, RNG sequence, micro-variation, anti-click fade, and peak-normalization scale as `synthesize` (`observer ON == observer OFF` bit-identically across all 14 legacy `SfxKind::ALL` recipes / 33 components — including all three `MagicCast` FM carriers — and all `SfxKind::SIGNATURE_RECIPES` recipes such as `GuillotineRampage` / 4 components). Headless replay (`prepare_audio_diagnostic`) executes the complete match before slicing so `EventCooldown`, `ParryCombo`, `Ducker` retroactive ducking, `MasterBus` IIR state, and single Case A tail fade remain intact.
- **Build-profile equivalence:** Byte-exact PCM16 parity verification against a reference capture requires running an equivalent build profile (for example, a `--release` build against the `--release` M7.0A.4 corpus). Under `--debug`, `±1 LSB` PCM16 sample differences were observed on 4 of 10 M7.0A.4 scenarios (also observable on uninstrumented `sim-cli render --capture-dir`); use matching build profiles whenever byte-exact PCM16 equality is required.

## Occurrence Selection, Modes, and Attribution Scope

Full-match replay never restarts the audio scheduler at the selected occurrence and never rewrites event ordinals or seeds.

| Mode | Included in `sequence_selected_pre_master.wav` | Notes |
|---|---|---|
| `strict` (default) | Only the exact selected `UltimateActivated` voice (`occurrence_proven`) matching `(source_index, original_event_ordinal)` | Excludes later activations by the same runner, melee impacts, projectiles, enrage, eliminations, and fallback KO punches |
| `runner-context` | Selected `UltimateActivated` + overlapping voices associated with `runner_id`: `Enraged` (`runner_enrage_state`), attacker `Impact`/`WallSlam` (`runner_actor_cast_unknown`), owner `ProjectileSpawned`/`ProjectileHit` (`runner_owner_projectile_cast_unknown`), participant `Parry` (`runner_participant_cast_unknown`), killer `Eliminated` (`runner_killer_cast_unknown`, disable via `--exclude-eliminations`), and opt-in `WallBounce`/`HazardHit` (`--include-movement-sfx`) | Includes pre-window overlapping tails belonging to the selected runner; excludes other `UltimateActivated` occurrences by the same runner (`other_occurrence_same_runner`) and `FallbackKoPunch` (`unattributed_fallback`) |
| `match-context` | Every voice overlapping the window (`complement_pre_master` is silence) | Useful for full-window pre-master peak and bus inspection (e.g. simultaneous 6-runner raid activations) |

### Attribution Honesty & Observed Production Behaviors

- **`melee_impact_to_cast: null` & `projectile_to_cast: null`:** Production `SimEvent` does not expose `cast_id`. Projectiles record `spawn_source_index` and `spawned_during_cast_window` factually without claiming cast ownership.
- **`Enraged` routing:** Observed faithfully on `Bus::Sfx` (subject to `-6 dB` ducking when overlapping `UltimateActivated`), firing `SfxKind::UltimateTrigger`.
- **Cooldown suppression & non-emitting events:** `audio-events.jsonl` distinguishes `emitted`, `no_recipe` (`UltimateEnded`, `Healed`), `below_threshold` (`WallBounce` with `speed < 1.5`), and `cooldown_suppressed` (recording `sfx_kind`, `source_key`, `cooldown_samples`, `previous_sample`, and `delta_samples`).
- **Fallback KO/Mini-KO punch:** `voices.jsonl` records `origin: "fallback_ko_punch"`, `original_event_ordinal: null`, `ordinal_in_batch: null`, and actual derived seed (`0x4B4F_504E` mask) separately from ordinary event voices.

## Safe Diagnostic Audition

Raw Float32 pre-master waveforms legitimately exceed `1.0` during dense or simultaneous activations (e.g. W6 Raid frame `0` simultaneous 6× `UltimateActivated` peaks at `2.8138`).

- Raw Float32 stems and voices are **never** clipped or normalized after observation.
- Whenever `sequence_selected_pre_master.wav` sample peak (`max(|sample_f32|)`) exceeds `MASTER_CEILING` (`0.89125096` / `-1.0 dBFS` sample-peak ceiling), `sim-cli sfx-preview` automatically emits a separate linear-attenuated 16-bit PCM file `sequence_selected_audition.wav` scaled cleanly to a `-1.0 dBFS` **sample-peak** ceiling, records `audition_safety` (`source_peak_abs_f32`, `target_peak_ceiling_f32`, `attenuation_gain_linear`, `attenuation_gain_db`) in `audio-preview-manifest.json`, and uses that safe WAV when encoding diagnostic AAC in `--sync-vfx-dir` mode. Because no oversampled true-peak meter is executed in M7.0C, `-1.0 dBFS` is a sample-peak ceiling rather than a measured inter-sample true-peak (`dBTP`) guarantee.

## Audiovisual Synchronization (`--sync-vfx-dir`)

When `--sync-vfx-dir <VFX_PREVIEW_DIR>` is provided, `sim-cli sfx-preview`:

1. Verifies the M7.0B package (`preview_schema_version: 1`, `status == "COMPLETE"`, matching `configuration_fingerprint`, `source_state_hash`, `source_pcm_sha256`, occurrence identity, MP4 SHA-256s, silent video stream integrity, exact frame count, and 60 FPS presentation-sorted PTS spacing).
2. Locks the audio sample interval strictly to the VFX package's exact global presentation frame range (`[first_global_frame * 800, (last_global_frame + 1) * 800)` stereo samples at 48 kHz / 60 FPS), preserving Mini-KO/Final KO holds, slow-motion, and pre-contact trims.
3. Muxes via FFmpeg **`-c:v copy`** (zero video re-encoding) + newly encoded AAC (`48 kHz stereo 192 kbps`) audition audio:
   - `sync/sync-match-production-sfx.mp4` (`match.mp4` + `production_context_sfx.wav`). While `production_context_sfx.wav` is an exact byte-for-byte slice of the capture's production mastered PCM16 (`audio/mastered_sfx_pcm.wav`), the muxed AAC track is **newly encoded audition media** rather than a byte-identical copy of the original distribution MP4's AAC stream. `is_final_production_mix` is `true` only when `source_audio_route == "direct_aac"` (indicating the underlying PCM input represents the direct procedural SFX track with no BGM/announcer/automix graph), and `false` when `source_audio_route == "automix_input"` (pre-automix procedural SFX prior to BGM, announcer, sidechain, loudnorm, lowpass, and limiter).
   - `sync/sync-diagnostic-isolated.mp4` (diagnostic VFX MP4 + `sequence_selected_audition.wav` if attenuation was required, otherwise `sequence_selected_pre_master.wav`, `is_final_production_mix: false`).
4. Verifies post-mux raw H.264 bitstream SHA-256 equality (`video_stream_hash_matched: true`), exact video packet count, 48 kHz stereo audio stream format, and reports AAC encoder priming/padding deltas (`aac_priming_or_padding_delta_ms`) while failing on any unexplained timing offset (`unexplained_timing_offset_ms != 0.0`). Synchronized MP4s are audition deliverables and are never used as PCM parity oracles.

## Output Package Layout & `audio_preview_schema_version: 1`

```text
<out-dir>/
├── audio-preview-manifest.json      # Independent audio_preview_schema_version: 1 contract
├── audio-events.jsonl               # Per-event mixer routing & suppression outcomes (occurrence mode)
├── voices.jsonl                     # Per-emitted-voice metadata, seeds, gains, attribution (occurrence mode)
├── production_context_sfx.wav       # Exact production mastered PCM16 slice (verified against capture WAV)
├── sequence_selected_pre_master.wav # Lossless Float32 selected diagnostic pre-master mix
├── sequence_selected_audition.wav   # Optional linear-attenuated PCM16 listening copy when peak > -1.0 dBFS
├── stems/                           # Optional (--emit-stems): sfx_bus_raw, sfx_bus_ducked, ult_bus,
│                                    # pre_master_mix, complement_pre_master, duck_envelope (all pcm_f32le)
├── voices/                          # Optional (--emit-voices): prioritized mono pcm_f32le voices (<= 32)
├── components/                      # Optional (--emit-components): in-pass mono pcm_f32le components (<= 32)
└── sync/                            # Optional (--sync-vfx-dir): -c:v copy + AAC audition MP4s
```

In `--recipe` mode, the package contains `audio-preview-manifest.json`, `recipe_voice.wav` (or `recipes/<slug>.wav` for `--recipe all`), optional `components/*.wav`, and optional `recipe_audition_mastered.wav` (`--emit-mastered-audition`).

## Resource Limits, Path Guards, and Failure Handling

| Parameter | Limit / Default |
|---|---|
| `audio_preview_schema_version` | `1` (independent of `capture_schema_version: 1` and `preview_schema_version: 1`) |
| Pre-roll / Post-roll | `15` / `30` output frames (`--pre-frames` / `--post-frames`) |
| Max window length (audio-only) | `600` output frames (`--frames-global` supports continuation) |
| Max window length (with `--sync-vfx-dir`) | `300` output frames (locked to VFX package) |
| Max emitted voice WAV files | `32` (enforced during observation via deterministic priority retention; Tier-0 activation always retained) |
| Max component WAV files | `32` (enforced during observation; all omissions recorded in `omitted_component_exports`, with reproducible solo commands in catalog mode) |
| Combined JSONL timeline limit | `32 MiB`, `100,000` records per timeline (bounded during observation) |
| Sidecar storage quota | `256 MiB` excluding `.mp4`, with `1 MiB` manifest reserve |

- **Immutable path protection:** `--out-dir` must be newly created (`create_dir`), never overwrites existing paths, and rejects canonicalized paths (including Windows case variations and junctions/symlinks) inside `out/av-lab/baseline/`, `out/av-lab/m7.0a.4/`, `out/vfx-preview-demo/m7.0b/`, `--capture`, or `--sync-vfx-dir`.
- **Atomic publication & failure reporting:** Follows the exclusive same-directory `.part` + `sync_all` + `hard_link` contract from `docs/production-capture.md`. Validation errors fail before creating `--out-dir`; runtime failures publish a `FAILED`/`PARTIAL` manifest with `errors_and_truncation` and exit non-zero.
