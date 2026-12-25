# Audiovisual Comparison & Quality Gate (`scripts/av_lab/compare.py`), Schema v1

`scripts/av_lab/compare.py` is an independent, deterministic, offline Python comparator for KUROK2D audiovisual artifacts. It validates baseline and candidate artifact graphs independently, enforces engineering invariants and authorized change scopes, compares visual and audio metrics on verified observation boundaries, prepares blind human A/B review packages, and seals verifiable comparison reports.

It reuses `.venv-av` (`numpy`, `scipy`, `matplotlib`, `soundfile`, `pillow`), system `ffmpeg`/`ffprobe`, and existing M7.0B/M7.0D Python helpers with zero additional dependencies and zero modifications to Rust crates, `sim-core`, production DSP, or historical corpora.

## Cross-Version Architecture

Each artistic candidate is produced and verified within its own build before offline comparison:

1. Produce a valid production capture (`sim-cli render --capture-dir`) with build provenance and checksum inventory.
2. Generate VFX previews (`sim-cli vfx-preview`) against that candidate capture (preserving full replay parity).
3. Generate SFX previews (`sim-cli sfx-preview`) against that candidate capture (preserving full & sliced PCM parity and optional `--sync-vfx-dir` verification).
4. Run `scripts/av_lab/analyze_audio.py` against the candidate's verified audio artifacts using compatible settings.
5. Compare baseline and candidate artifact graphs offline with `scripts/av_lab/compare.py`.

Cross-version comparisons do **not** require baseline and candidate executable SHA-256 hashes to match. Replay parity safeguards in `vfx-preview` and `sfx-preview` remain completely intact with zero bypass flags.

## CLI Syntax

All four workflows share a single entry point (`scripts/av_lab/compare.py`), runnable via `.\.venv-av\Scripts\python.exe scripts/av_lab/compare.py` or `python -m scripts.av_lab.compare`:

### 1. Single Fixture Comparison (`fixture`)

```powershell
.\.venv-av\Scripts\python.exe scripts/av_lab/compare.py fixture `
  (--case <CASE_DESCRIPTOR_JSON> | --canonical <FIXTURE_ID>) `
  --out-dir <NEW_EXCLUSIVE_DIR> `
  [--output-bytes <BYTES>] `
  [--review-seed <INT>]
```

- `--case` loads a single JSON descriptor (supports either nested `"policy": {...}` or flat top-level `"acceptance_profile"` + `"scope"` fields, rejecting conflicting duplicates).
- `--canonical <FIXTURE_ID>` selects a pinned case or diagnostic entry from `scripts/av_lab/fixtures/comparison-cases.json`.
- `--review-seed <INT>` enables reproducible human A/B review pack generation for the selected case using the specified randomization seed.

### 2. Batch Comparison (`batch`)

```powershell
.\.venv-av\Scripts\python.exe scripts/av_lab/compare.py batch `
  --cases <BATCH_JSON> `
  --out-dir <NEW_EXCLUSIVE_DIR> `
  [--include-diagnostics] `
  [--output-bytes <BYTES>]
```

- Processes 1–256 unique `fixture_id` entries sequentially in declared input order (one active case and one active subprocess at a time).
- Retains every case result even when earlier cases fail or become partial.
- `--include-diagnostics` appends the optional `diagnostics` array (e.g., `duplicate-weapon-raider` and `component-energy-controls` in `comparison-cases.json`).

### 3. Repeatability & Observer Parity (`repeatability`)

```powershell
.\.venv-av\Scripts\python.exe scripts/av_lab/compare.py repeatability `
  --case <REPEATABILITY_DESCRIPTOR_JSON> `
  --out-dir <NEW_EXCLUSIVE_DIR> `
  [--output-bytes <BYTES>]
```

Supports three explicit `mode` values:
- `repeat` — Full independent candidate execution repeatability (`run_a` vs `run_b`, requiring two distinct recorded invocations, distinct output paths, bound original output digests, matching executable/configuration/environment, full capture timelines, PCM, raw RGBA, and full decoded video parity).
- `capture-observer` — Production capture observer ON (`run_a`, with full capture bound to observer summary) vs observer OFF (`run_b`, legitimately lacking capture manifest, per-tick timelines, and pre-AAC PCM sidecars). Validates distinct invocations, equivalent executable/config/provenance, final state hash, exact output frame count, audio routing, stream/PTS grid, and full decoded video/audio parity. Marks unavailable capture-only observations `NOT_EVALUATED` with `required: false`.
- `dsp-observer` — DSP observer ON vs OFF parity on exact shared PCM/voice WAV payload (equal sample format, rate, channels, channel mask/layout, frame count, and matching execution conditions). Marks capture-only observations `NOT_EVALUATED` with `required: false`.

> **Authenticity boundary:** Offline repeatability verifies structural consistency and bindings of operator-supplied invocation metadata. It sets `execution_authenticity_attested: false` and never claims cryptographic proof of execution authenticity from unauthenticated metadata.

### 4. Read-Only Package Verification (`verify`)

```powershell
.\.venv-av\Scripts\python.exe scripts/av_lab/compare.py verify `
  --report-dir <COMPARISON_PACKAGE_DIR> `
  [--manifest-sha256 <EXPECTED_HEX_SHA256>]
```

- Verifies `comparison_schema_version: 1`, strict JSON (no duplicate keys, no `NaN`/`Infinity`), manifest-relative path safety, every indexed artifact's byte size and SHA-256 digest, absence of retained staging files or unindexed files in `COMPLETE` packages, and exact consistency between `engineering-gates.json` (or child batch manifests) and recorded `statuses` / `exit_code`.
- `--manifest-sha256` verifies the package against an externally supplied SHA-256 digest (no signing infrastructure). Note: computing a digest directly from `comparison-manifest.json` immediately before running `verify` only demonstrates **current internal consistency**; proving **historical immutability/identity** requires supplying a previously recorded independent digest stored outside the package.
- Exit `0` means the package is structurally valid and `COMPLETE` — **regardless of whether the stored quality gate passed or failed** (e.g., a complete package recording `exit_code: 1` verifies with exit `0`).
- Exit `3` means the package is readable and valid as a `PARTIAL` or `FAILED` diagnostic package.
- Exit `2` means the package is invalid, corrupted, tampered, or violates path/schema rules.

### Concrete Examples

```powershell
$py = '.\.venv-av\Scripts\python.exe'

# 1. Full canonical 10-fixture + 2 diagnostic self-comparison batch
& $py scripts/av_lab/compare.py batch `
  --cases scripts/av_lab/fixtures/comparison-cases.json `
  --include-diagnostics `
  --out-dir out/av-compare/m7.0f2-canonical-batch-20261225

# 2. Verify the sealed batch package
& $py scripts/av_lab/compare.py verify `
  --report-dir out/av-compare/m7.0f2-canonical-batch-20261225

# 3. Single canonical fixture with visual sheets and blind A/B review pack
& $py scripts/av_lab/compare.py fixture `
  --canonical 10-test-raid-w6-1v5 `
  --review-seed 20261225 `
  --out-dir out/av-compare/m7.0f2-fixture-w6-review-20261225

# 4. Verify single fixture package against a previously recorded external manifest SHA-256
#    (computing the hash immediately before verify checks current consistency only;
#     for historical identity, pass an independently archived digest from publication time)
& $py scripts/av_lab/compare.py verify `
  --report-dir out/av-compare/m7.0f2-fixture-w6-review-20261225 `
  --manifest-sha256 <PREVIOUSLY_RECORDED_MANIFEST_SHA256>
```

## Artifact Graph Validation & Semantic Comparability

`scripts/av_lab/comparison_inputs.py` validates each side's artifact graph independently before any cross-side comparison runs:

- **Capture graph:** `capture_schema_version: 1`, `status: COMPLETE`, empty `errors_and_truncation` and `retained_staging_files`, `configuration_fingerprint` (`version: 1`, `algorithm: sha256`, `path_identity_lossless: true`), `resolved-config.json`, `simulation.jsonl`, `events.jsonl`, `presentation.jsonl`, `production.mp4`, up to 16 tightly packed RGBA8 frames, and exact `48 kHz` stereo `pcm_s16le` `mastered_sfx_pcm.wav` (`800 * output_frames` sample frames when procedural SFX is enabled).
- **Path relocation vs semantic drift:** Recorded provenance paths are matched without opening legacy paths; explicit `relocations` map relocated directories while external assets (`bgm_path`, `voice_bank_dir`, unembedded `script_path`) require verified content hashes/inventories (`external_assets`). The comparator **never** performs generic Python reserialization of Rust configuration fingerprints.
- **VFX & SFX preview binding:** Verifies `source_capture` manifest SHA-256, seed, `configuration_fingerprint`, `source_state_hash`, `source_pcm_sha256`, occurrence runner/weapon/role/tick/ordinal/signature-kind/empowered binding, full replay parity flags, exact capture PCM slice parity, pre-master bus and `selected + complement` linear reconstruction (`<= 1e-6`), and `sync_videos` bindings.
- **Analysis binding:** Verifies `audio_analysis_schema_version: 1`, `source_package.manifest_sha256`, actual analyzed WAV `sha256_file`/`sha256_pcm`/RIFF chunk geometry, observation boundary and processing flags, analyzer identity, and component energy groups against verified SFX WAV payloads.
- **Inventory reporting:** Reports `capture_inventory_complete` (root `checksums.json`) separately from `package_inventories_complete` (VFX/SFX/analysis packages) and preserves manifest `source_capture.checksum_verified` / `historical_match.checksum_verified` flags (e.g., `duplicate-weapon-raider` reports `checksum_verified: false` separately from verified local byte hashes).

## Acceptance Profiles, `legacy_tick1`, and Immutable Engineering Policy

### Acceptance Profiles

| Profile | Minimum Required Evidence |
| --- | --- |
| `diagnostic` | Source graph integrity, semantic comparability, ordered simulation/event/presentation timelines, PCM contract, full media decode, and declared scope checks. `initial_pre_step`, `external_inventory`, repeatability, and control packages remain non-blocking (`required: false`) and explicitly reported. |
| `weapon` | All `diagnostic` gates plus required `external_inventory`, `initial_pre_step` (unless explicit `legacy_tick1` on capture v1), full cue-horizon `sfx_observer_coverage`, valid `scope` roster identity, verified `repeatability` (`repeat`) and `unaffected_control` report bindings (each verified against its external `manifest_sha256`, candidate executable/build profile/target, intended fixture/scope, required comparison mode, and required `PASS` gates in `engineering-gates.json`, rejecting `baseline_self`, unrelated fixtures, and missing engineering checks), and verified audio analysis on both sides for `sfx-only`/`combined`. |
| `integration` | All `weapon` gates plus required `capture_observer`, `dsp_observer`, `classic`, `tournament`, `raid`, `landscape`, `final_ko`, and `automix` verified control report bindings. Whole-roster `w6_power_ratio_provisional` is evaluated as an advisory objective target (`required: false`). |

### Legacy Tick-1 Policy (`initial_state_policy: "legacy_tick1"`)

Historical `capture_schema_version: 1` records start at simulation tick 1 (post-step) and contain no tick-0 pre-step hash:

- Under `initial_state_policy: "legacy_tick1"` on capture v1, the comparator requires equivalent resolved configuration, exact `initial_observed` tick-1 state hash, exact ordered per-tick state hashes through the final tick, exact final state hash, exact event sequence, and exact presentation mapping.
- It always records `initial_pre_step: NOT_EVALUATED`, `legacy_tick1_applied: true`, `full_initialization_state_verified: false`, and the explicit reason tick-0 evidence is unavailable.
- It **never** fabricates tick-0 hashes, **never** ignores missing timeline records, and **never** applies `legacy_tick1` silently to newer capture schema versions.
- Default policy is `require_tick0`, which marks `initial_pre_step` as `required: true` (`NOT_EVALUATED` -> exit `3`) on `weapon` and `integration` profiles unless `legacy_tick1` is explicitly declared.

### Scope Policies & Immutable Rules

Descriptors may declare stricter requirements (e.g., `frame_anchors`, `protected_region_masks`, `control_tags`) but **cannot** weaken mandatory engineering invariants. Policy-weakening keys (`skip_engineering`, `ignore_corruption`, `ignore_missing_records`, `allow_timeline_differences`, `disable_state_comparison`, `allow_duplicate_records`, `ignore_event_order`, `reconstruction_tolerance`, `sample_offset_tolerance`, `optional_mandatory_evidence`, `authorize_shared_changes`, etc.) are rejected with exit `2`.

- `vfx-only`: Protects production PCM (`protected_pcm`) and paired SFX voice metadata/payloads; eligible PCM mutation fails `authorized_change_scope` (exit `1`).
- `sfx-only`: Protects raw RGBA samples (`protected_raw_rgba`) and full decoded video (`protected_decoded_video`); eligible pixel mutation fails `authorized_change_scope` (exit `1`).
- `combined`: Preserves all hard engineering gates and evaluates declared control packages.
- `shared`: Always emits `NEEDS_REVIEW` (`required: true`, exit `3`, `approval_reference_authenticated: false`); comparator never authorizes shared production policy changes.

## Visual & Audio Comparison Contracts

### Visual Comparison (`visual-comparison.json`)

- Compares **raw RGBA8 vs raw RGBA8** and **decoded H.264 vs decoded H.264** on matching global frame/subframe/camera/aspect/layer stages.
- `compare_pixel_stages` treats mixed raw-vs-decoded pairs as `INCOMPARABLE` (`raw_vs_decoded_pixel_provenance_incompatible`).
- Widened arithmetic (`int16` subtraction, `int32` squared delta) prevents uint8 underflow and reports `changed_pixels`, `total_pixels`, `changed_pixel_fraction`, `mae_rgba`, and `rmse_rgba` (never used as an artistic score).
- Reports `required_anchors`, `compared_raw_frames`, `expected_output_frames`, `coverage_fraction`, `missing_raw_anchors`, `decoded_compared_frames`, `decoded_observed_changed_frames`, `render_provenance_status` (`PASS` / `INCOMPARABLE` / `NOT_EVALUATED`), and explicit `decoded_parity_proves_uncompressed_input: false`.
- Validates every MP4 via `ffprobe` packet PTS grid (`pts == i / 60`, `duration == 1 / 60`, exact AAC priming `[-1024, 0]` and padding `[0, 1023]`) and full streaming `ffmpeg -f framehash` decode to EOF. Recognizes MP4's 1000 Hz movie-header `duration_ts` 1/3 ms floor on silent streams with `expected_frames % 3 == 2` while keeping per-packet PTS and decoded frame count exact.
- Optional `render_visuals: true` produces `comparison-sheet.png` (native width at the `motion_center` frame), `comparison-sheet-mobile-360.png` and `comparison-sheet-mobile-420.png` (full phase anchors), `motion-comparison.png` (5-frame consecutive strip, aspect-preserving with zero cropping), and optional grayscale sheets using `DESIGN.md` slate tokens.
- Optional `protected_region_masks` require verified file SHA-256, matching dimensions, and explicit global frame alignment; otherwise `protected_regions` remains `NOT_EVALUATED`.

### Audio Comparison (`audio-comparison.json`)

- Consumes verified M7.0D `metrics.json` and `package-analysis.json` records directly without redefining metrics.
- Preserves all `null` values and `metric_validity` reasons; computes signed `delta = candidate - baseline` only on compatible observation boundaries, formats, analyzer versions, settings, and measurement provenance (`loudness.method`, `loudness.ffmpeg_version`, `ebur128_dualmono`, `true_peak_source`, amplitude/temporal/spectral definitions). Incompatible meter methods or `true_peak_source` values never produce numeric deltas (`delta: null`, target `status: INCOMPARABLE`).
- Distinguishes `native_full` (`duration_ms`, `attack_10_90_ms` on isolated boundary 1/2 voices allowing authorized recipe duration changes) from `identical_window` (RMS, energy, Parseval band power, spectrum). Never truncates mismatched windows or uses correlation alignment.
- **W6 Pre-Master Power Ratio:** Computed on verified W6 `match-context` `stem_pre_master_mix` (`f0..101`, `s[0, 81600)`) from linear Parseval `mean_square_power` (DC excluded):
  $$R = 10 \cdot \left(\log_{10}(E_{60\text{--}250}) - \log_{10}(E_{500\text{--}2000} + E_{2000\text{--}4000})\right)$$
  Returns `null` with explicit reasons (`zero_numerator`, `zero_denominator`, `both_zero`, `invalid_or_unavailable_band:*`, `parseval_partition_unavailable`) rather than epsilon hacks or infinities. Canonical baseline measures `+11.69 dB`. The provisional `<= -6.0 dB` delta target applies only to `integration` with `whole_roster: true`, never as a single-weapon gate.
- **Component Energy:** Preserves complete vs partial coverage and the `1e-6` linear reconstruction tolerance; incomplete or out-of-tolerance sets never report valid coherent interference.

## Human A/B Review Pack

When `policy.review` (or `--review-seed`) is enabled:

- Publishes neutral reviewer-facing files under `review/` (`index.json`, `human-review-template.md`, `human-review-template.csv`, and bounded clips under `review/media/<neutral-id>/`) completely separated from `private/answer-key.json`.
- Uses deterministic seed-based clip IDs and balanced A/B assignment without exposing `baseline`/`candidate` labels, weapon names, or commit paths inside `review/`.
- Generates silent visual clips (native, 360 px, 420 px), unmodified `original-level.wav` PCM16 excerpts, and attenuation-only common-window RMS level-matched diagnostic copies (`listening.wav` and `synchronized.mp4`, with `-1.0 dBFS` shared **sample-peak** safety ceiling — explicitly distinct from a measured ITU-R BS.1770-4 true-peak ceiling, with `true_peak_evaluated: false`, `true_peak_ceiling_dbtp: null`) while explicitly marking silent excerpts `NOT_EVALUATED` (`silent_excerpt`) without publishing bogus level-matched copies.
- Rejects ducking control signals (`measurement_category: "control_signal"` / `duck_envelope`), non-acoustic gain envelopes, non-window-aligned isolated voice boundaries, and incompatible baseline/candidate observation boundaries (`INCOMPARABLE`), never generating listening or synchronized audio copies from control signals.
- Generates both Markdown and CSV templates directly from all 18 dimensions of `docs/SIGNATURE_ULTIMATES_AV.md` §15.
- Never fabricates reviewer responses, medians, identification accuracy, or confusion matrices; `human_artistic_review` stays `NOT_EVALUATED` (`review_pending`).

## Output Contract, Status Model & Exit Codes

`comparison_schema_version: 1` (independent of capture, VFX preview, SFX preview, and audio analysis schemas). All JSON uses strict RFC 8259 serialization (`allow_nan=False`, sorted keys) and strict parsing (rejecting duplicate keys and non-finite numbers).

- **Seven independent status groups:** `artifact_integrity`, `input_comparability`, `engineering_invariants`, `candidate_repeatability`, `authorized_change_scope`, `objective_artistic_targets`, `human_artistic_review`.
- **Check / group statuses:** `PASS`, `FAIL`, `NEEDS_REVIEW`, `NOT_EVALUATED`, `INCOMPARABLE`.
- **Package status (separate):** `COMPLETE`, `PARTIAL`, `FAILED`.
- **Published files per fixture:** `comparison-request.json`, `engineering-gates.json`, `visual-comparison.json`, `audio-comparison.json`, optional visual PNG sheets & `review/` + `private/answer-key.json`, `REPORT.md`, and `comparison-manifest.json` (sealed last).

| Exit Code | Meaning |
| --- | --- |
| `0` | Execution `COMPLETE` and all required applicable checks `PASS` (pending non-required human/objective review allowed). For `verify`: valid sealed `COMPLETE` package regardless of stored quality decision. |
| `1` | Measured regression on an applicable required engineering, scope, or repeatability check. |
| `2` | Invalid input, corrupt/tampered artifact, unsupported schema, policy weakening attempt, or rejected path. |
| `3` | Required evidence unavailable, `INCOMPARABLE`, `NEEDS_REVIEW`, or `PARTIAL` execution (timeout/quota). For `verify`: readable `PARTIAL`/`FAILED` diagnostic package. |

Batch exit-code precedence is `2 > 1 > 3 > 0`, retaining every case report under `cases/NNN-<fixture_id>/`.

## Resource Bounds & Publication Safety

| Resource | Initial Default Limit |
| --- | --- |
| Cases per batch | `256` |
| Aggregate capture timeline data per side | `32 MiB` |
| Records per JSONL stream | `100,000` |
| Single JSONL record | `1 MiB` |
| JSON index file | `16 MiB` |
| WAV file | `256 MiB` |
| MP4 file | `512 MiB` |
| Production frames per stream | `5,400` (`90 s` at `60 FPS`) |
| Paired review frames per view and case | `64` |
| Maximum comparison sheet pixels | `16 MP` (`16,000,000`) |
| Subprocess timeout (streaming-enforced) | `60 s` |
| Captured subprocess metadata/log buffer | `8 MiB` |
| Output quota per invocation | `512 MiB` (override finite `2 MiB..8 GiB`) |
| Manifest reserve | `1 MiB` |

- Rejects `..` traversal, drive-qualified/UNC manifest paths, Windows Alternate Data Streams (`:`), reserved device names (`CON`, `NUL`, `PRN`, `AUX`, `COM*`, `LPT*`), and symlinks/junctions/reparse points.
- Protects all canonical corpora (`out/av-lab/baseline`, `out/av-lab/m7.0a.4`, `out/vfx-preview-demo`, `out/sfx-preview-demo`, `out/audio-analysis-demo`, `out/av-lab/observer`) and all referenced input paths from output overlap or ancestor collisions.
- Publishes exclusively via `.part` staging + `fsync` + `os.link` hard links with zero overwrite fallbacks; manifest publication happens last using the reserved `1 MiB` budget.

## Canonical Registry & Remaining Coverage (Level 3 Gate)

`scripts/av_lab/fixtures/comparison-cases.json` pins all 10 canonical M7.0A.4 production fixtures (`01-demon_katana` through `10-test-raid-w6-1v5`, with paired M7.0B VFX, M7.0C SFX, and M7.0D analysis references) plus 2 diagnostic fixtures (`duplicate-weapon-raider` and `component-energy-controls`).

### Known Coverage Gaps Reserved for Level 3 Integration

Existing M7.0A.4/B/C/D corpora are 9:16 portrait captures with `legacy_tick1` state evidence and self-comparison only. Formal M7.0 closure requires a separately authorized Level 3 integration checkpoint covering:

1. Controlled `--locked --release` build provenance (including GPU driver attestation).
2. True independent execution repeatability (`run_a` vs `run_b` from two fresh invocations).
3. Real `capture-observer` ON/OFF and `dsp-observer` ON/OFF execution pairs.
4. Equivalent immutable `16:9` production reference captures alongside `9:16`.
5. `Classic` mode and non-Signature generic cue controls.
6. Tournament and Boss Raid controls (including Mini-KO and Final KO with slow-mo/trim).
7. Direct AAC and `ffmpeg_automix` delivery routes (with BGM and announcer external asset inventories).
8. Full Rust workspace gate (`cargo fmt`, `cargo clippy`, `cargo test --workspace`) + full Python verification + end-to-end capture/preview/analyzer/comparator verification.
