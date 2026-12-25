# Audio Analysis Pipeline (`scripts/av_lab/analyze_audio.py`), Schema v1

`scripts/av_lab/analyze_audio.py` is a lightweight, deterministic, read-only Python audio analysis pipeline for objectively inspecting KUROK2D procedural sound effects, M7.0C Signature SFX preview packages, and M7.0A.4 production mastered WAV files.

It reuses `.venv-av` (`numpy`, `scipy`, `matplotlib`, `soundfile`, `pillow`) and system `ffmpeg`/`ffprobe` with zero additional dependencies and zero modifications to Rust crates, production DSP, or existing capture/preview schemas.

## CLI Syntax

All three workflows share a single entry point: `scripts/av_lab/analyze_audio.py` (executable directly via `.venv-av\Scripts\python.exe scripts/av_lab/analyze_audio.py` or as `python -m scripts.av_lab.analyze_audio`).

### 1. Standalone WAV Analysis (`wav`)

```powershell
.\.venv-av\Scripts\python.exe scripts/av_lab/analyze_audio.py wav `
  <INPUT_WAV> `
  --out-dir <NEW_EXCLUSIVE_DIR> `
  [--category <auto|production_mastered_pcm|diagnostic_audition|diagnostic_pre_master|control_signal|standalone_unclassified>] `
  [--label <DISPLAY_LABEL>] `
  [--dual-mono] `
  [--relative-spectrum] `
  [--skip-loudness]
```

### 2. M7.0C Audio Preview Package Analysis (`package`)

```powershell
.\.venv-av\Scripts\python.exe scripts/av_lab/analyze_audio.py package `
  <M70C_PACKAGE_DIR> `
  --out-dir <NEW_EXCLUSIVE_DIR> `
  [--no-stems] `
  [--include-voices] `
  [--include-components] `
  [--component-filter <GLOB>]... `
  [--voice-filter <GLOB>]... `
  [--target-filter <GLOB>]... `
  [--dual-mono] `
  [--relative-spectrum]
```

### 3. Batch Corpus Analysis (`batch`)

```powershell
.\.venv-av\Scripts\python.exe scripts/av_lab/analyze_audio.py batch `
  --out-dir <NEW_EXCLUSIVE_DIR> `
  [--packages-root <DIR>] `
  [--package <M70C_DIR>]... `
  [--wav <WAV_PATH>]... `
  [--include-glob <PATTERN>]... `
  [--no-stems] `
  [--include-components-for <SLUG_GLOB>]... `
  [--dual-mono] `
  [--relative-spectrum]
```

### Concrete Examples

```powershell
$py    = '.\.venv-av\Scripts\python.exe'
$cli   = 'scripts/av_lab/analyze_audio.py'
$m70c  = 'out/sfx-preview-demo/m7.0c'
$m70a4 = 'out/av-lab/m7.0a.4/20261225T003456Z-717ad9c-b383f1'

# Standalone production mastered PCM (5.0 s)
& $py $cli wav "$m70a4/01-demon_katana/capture/audio/mastered_sfx_pcm.wav" `
  --category production_mastered_pcm `
  --out-dir out/audio-analysis-demo/standalone-katana

# M7.0C package with targeted component PNGs
& $py $cli package "$m70c/01-recipe-catalog-all14" `
  --component-filter "ultimate-trigger_*" --component-filter "magic-cast_*" `
  --out-dir out/audio-analysis-demo/catalog

# Full M7.0D demonstration batch
$finalRun = "out/audio-analysis-demo/m7.0d-final-$([DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ'))"
& $py $cli batch `
  --packages-root "$m70c" `
  --wav "$m70a4/01-demon_katana/capture/audio/mastered_sfx_pcm.wav" `
  --wav "$m70a4/09-executioner_axe-empowered/capture/audio/mastered_sfx_pcm.wav" `
  --wav "$m70a4/10-test-raid-w6-1v5/capture/audio/mastered_sfx_pcm.wav" `
  --wav "$m70c/00-legacy-reel.wav" `
  --include-components-for "ultimate-trigger_*" `
  --include-components-for "magic-cast_*" `
  --include-components-for "hazard-grind_*" `
  --out-dir $finalRun
```

## Schema & Artifact Contract (`audio_analysis_schema_version: 1`)

Independent versioned schema (`audio_analysis_schema_version: 1`) leaving `capture_schema_version: 1`, `preview_schema_version: 1`, and `audio_preview_schema_version: 1` untouched. All JSON files are serialized strictly with `allow_nan=False`; unavailable, undefined, or non-finite values are always emitted as JSON `null` paired with an explicit `metric_validity` reason.

### Per-Target Acoustic Bundle (`wav` mode & `targets/<slug>/`)

```text
<target-dir>/
├── metrics.json          # Complete quantitative metrics, provenance, settings, validity, and artifact SHA-256s
├── REPORT.md             # Structured Markdown summary
├── waveform.png          # Min/max transient-preserving waveform (separate L/R, +-1.0 guides, over-range shading)
├── transient-zoom.png    # 50 ms exact sample zoom around onset/activation/peak
├── envelope.png          # 1 ms causal peak & 10 ms centered RMS envelopes (+ duck curve & audible voice Gantt)
├── spectrogram.png       # Log-frequency STFT (20 Hz..Nyquist, fixed [-100, 0] dBFS scale, red > 0 dBFS)
├── spectrum.png          # Hann coherent-gain amplitude spectrum + Welch PSD + Parseval 9-band + DC bar chart
└── analysis-sheet.png    # 1920x1280 composite AI-vision summary sheet styled with DESIGN.md slate/amber tokens
```

### Control-Signal Bundle (`measurement_category: "control_signal"`, e.g. `stems/duck_envelope.wav`)

Instead of misleading acoustic spectrograms or loudness measurements, `control_signal` targets generate:

- `metrics.json` (with `control_signal` gain/attenuation interval metrics; loudness, spectral, temporal, and stereo marked `null` with `"not_applicable_control_signal"`, and `skipped_acoustic_plots` documented)
- `REPORT.md`
- `gain-curve.png` (linear gain curve `[0.4..1.05]` with `-6 dB` floor & ducking interval shading)
- `attenuation-db.png` (attenuation in dB with `-6.0 dB` floor)
- `analysis-sheet.png` (1800×960 control-signal dashboard)

### Package & Batch Indices

- `package` mode writes `package-analysis.json`, `REPORT.md`, and `targets/<target-slug>/...` for visual targets (primary artifacts + bus stems by default; `--no-stems` skips stem visual bundles). All present `voices/*.wav` and `components/*.wav` are summarized quantitatively in `voice_summaries` / `component_summaries` (skipping FFmpeg `ebur128` unless visual plotting is enabled for that voice/component) and grouped into `component_energy_groups`.
- `batch` mode writes `batch-summary.json`, `BATCH_REPORT.md`, and `items/<item-slug>/...`.

## Metric Definitions & Validity Rules

### 1. Lossless Loading, Integrity, and Clipping Terminology

- RIFF chunks (`fmt `, `fact`, `LIST`, `JUNK`, `data`, `WAVE_FORMAT_EXTENSIBLE`) are parsed dynamically (`data_chunk_offset` = `44` for standard `PCM_16`, `68` for `hound` `WAVE_FORMAT_EXTENSIBLE` `FLOAT`, `58` for `fmt18+fact`, etc.). `sha256_pcm` hashes the exact `data` chunk payload bytes.
- Source samples are never clipped, normalized, resampled, padded, or downmixed before measurement.
- **`PCM_16` integer full-scale detection:** Counts signed integer samples equal to either rail, `-32768` or `+32767`, by direct comparison. The adjacent value `-32767` contributes zero to both counts and breaks a rail run. No integer absolute value is taken.
- **Clipping terminology:** Reports `full_scale_sample_count`, `max_consecutive_full_scale_run`, `full_scale_run_count` (runs of two or more consecutive samples on the same rail in one channel), `suspected_pcm_clipping` (`max_consecutive_full_scale_run >= 2` for integer PCM, `null` for Float32), and `float32_over_range_sample_count` (`|x| > 1.0` for Float32, `null` for integer PCM). `confirmed_pcm_clipping` is always `null` (`"requires_independent_unclipped_reference_or_saturation_evidence"`) because consecutive full-scale samples alone cannot distinguish hard clipping from legitimate full-scale plateaus.
- **Non-finite Float32 values (`NaN`, `+Inf`, `-Inf`):** Counted explicitly (`non_finite_sample_count`, `nan_count`, `pos_inf_count`, `neg_inf_count`); all dependent metrics become `null` with `"non_finite_samples_present"`.

### 2. Temporal & Envelope Metrics

- **Peak-envelope attack (separated from RMS decay):** Causal right-edge `1.0 ms` sliding peak window (`0.25 ms` hop, timestamp `(end - 1) / sr`, no pre-onset leakage), referenced to aggregate `peak_linear`: `onset_time_ms` (`-40 dB` rel peak), `attack_10_90_ms` (`10% -> 90%` peak), `onset_to_peak_ms`, and audible tail timestamps (`-40 dB` rel, `-60 dB` rel, `-60 dBFS` abs).
- **RMS-envelope decay:** Centered `10.0 ms` sliding RMS block (`2.0 ms` hop, timestamp `(start + end - 1) / (2 * sr)`), referenced to `rms_peak_linear` (the peak of the 10 ms RMS envelope itself): `decay_to_minus6db_ms`, `decay_to_minus20db_ms`, and `decay_to_minus40db_ms` (`null` if the signal does not stay permanently below threshold before clip end).
- **Scope qualification:** `envelope_scope` distinguishes `isolated_recipe_or_voice`, `isolated_component`, `strict_single_occurrence_clip`, `composite_window_aggregate`, `standalone_wav_unclassified`, and `control_signal`. No target claims exact cast-level envelope isolation from mixed or standalone audio.

### 3. Spectral Analysis (Power-Weighted, Stereo Non-Cancelling)

- All spectral energy, PSD, STFT, and descriptors average **per-channel power** $P_{\text{stereo}}(f) = \frac{1}{C}\sum_{c=1}^{C} P_c(f)$ so anti-phase stereo signals never cancel.
- **Exact Parseval 9-band + DC partition:** Computed on unwindowed exact $N$-point `rfft` with direct frequency grid `k * sr / n` (eliminating 1-ULP IEEE-754 Nyquist overshoot in `rfftfreq(n, 1/sr)`). Every FFT bin `0..N//2` is counted **exactly once** across `dc (k=0)` and 9 bands: `< 20 Hz (excl. DC)`, `20-60 Hz`, `60-250 Hz`, `250-500 Hz`, `500 Hz-2 kHz`, `2-4 kHz`, `4-6 kHz`, `6-20 kHz`, and `20 kHz-Nyquist`. Lower sample rates mark clamped bands `partial_nyquist_clamped` and above-Nyquist bands `unavailable_above_nyquist` (`null`).
- **Resolution distinction:** `spectral.resolution` reports both `native_df_hz = sr / N` and `display_fft_df_hz = sr / n_fft_display`.
- **Amplitude spectrum vs. PSD vs. STFT:**
  - Amplitude spectrum: periodic Hann window coherent-gain normalized (`S1 = sum(w)`, interior bins `×2`, unit sine peaks at `0.0 dBFS`). Optional `--relative-spectrum` adds a secondary peak-normalized overlay without replacing absolute `dBFS`.
  - Welch PSD: `scipy.signal.welch` (Hann, `nperseg = min(4096, N)`, 50% overlap, `detrend=False`, `scaling='density'`, units `amplitude^2/Hz` / `dBFS/Hz`).
  - STFT spectrogram: Hann, `nperseg = min(1024, N)`, 75% overlap, `nfft >= 2048`, coherent-gain one-sided spectrum, fixed `[-100, 0] dBFS` colorbar with `#C94A4A` over-range highlight.
  - Descriptors (`spectral_centroid_hz`, `spectral_bandwidth_hz`, `spectral_rolloff_85_hz`, `spectral_rolloff_95_hz`): power-weighted over AC bins (`k >= 1`, DC excluded).

### 4. Loudness & True Peak (`ffmpeg ebur128`)

- Measured with `ffmpeg -filter_complex "ebur128=peak=true+sample:metadata=1[:dualmono=true],ametadata=mode=print:file=-"` (`ebur128_dualmono: false` by default; opt-in `--dual-mono`). No silence padding is ever added.
- FFmpeg's 4× oversampling true-peak estimator operates internally on the filter graph without altering source WAV samples.
- **Distinct validity rules:**
  - **True Peak (`dBTP`):** Valid on any finite, non-empty, non-silent audio file. Cross-checks 10 Hz `lavfi.r128.true_peak` metadata against EOF `Summary: True peak` so both `< 100 ms` clips (`ebur128_summary_short_clip`) and trailing `< 100 ms` partial-window peaks (`ebur128_summary_trailing_window`) are captured accurately. Never inferred from sample peak.
  - **Momentary (`M`):** Complete 400 ms windows (`duration >= 0.4 s`, `idx >= 3` with non-zero source window energy); does not apply integrated `-70 LUFS` gating.
  - **Short-Term (`S`):** Complete 3 s windows (`duration >= 3.0 s`, `idx >= 29` with non-zero source window energy); does not apply integrated gating.
  - **Integrated (`I`):** Requires `duration >= 0.4 s` and at least one 400 ms block above the `-70 LUFS` BS.1770-4 absolute gate. Clips `0.4 s <= dur < 3.0 s` are marked `qualified_short_duration`.
  - **Loudness Range (`LRA`):** Requires `duration >= 3.0 s` and `>= 2` gated 3 s short-term blocks. Clips `3.0 s <= dur < 60.0 s` (including 5 s production captures) are marked `qualified_short_duration` (exploratory only per EBU Tech 3342, never broadcast-stable LRA).

### 5. Stereo Analysis

- Mono (`1 ch`): `stereo_applicable: false`, all stereo metrics `null` (`"mono_input_1_channel"`).
- Stereo (`2 ch`): L/R peak & RMS, `channel_energy_balance_db` (`null` on hard-pan) + bounded `energy_pan_index in [-1, +1]`, Pearson AC `stereo_correlation`, energy-conserving Mid/Side (`M = 0.5*(L+R)`, `S = 0.5*(L-R)`), `mono_downmix_loss_db` (`null` on anti-phase total cancellation), and `mono_compatibility` (`compatible`, `moderate_width_or_hard_pan`, `phase_cancellation_risk`).

### 6. Target-Aware Event Alignment & Cross-Boundary Provenance

- Distinguishes `global_sample`, `clip_local_sample` (`global_sample - window.start_sample_frame`, `800` sample frames per 60 FPS frame at 48 kHz), `voice_local`, and `recipe_local` coordinates.
- Occurrence markers are applied strictly to window-aligned `clip_local` targets and partitioned into `included_voices` (audible in **that** target), `excluded_voices` (not audible in that target), `suppressed_events` (`cooldown_suppressed`, non-audible diagnostic lane only), `pre_window_overlapping_tails`, `fallback_ko_punches`, and `cast_completions`. Unknown attributions (`melee_impact_to_cast: null`, `projectile_to_cast: null`) are always preserved.
- In `component_energy_groups`, `parent_energy` measures the actual parent. Both `sum_component_energy` and `energy_sum_to_parent_ratio` use the available components. Read them with `component_energy_coverage` (`complete` or `partial`). The ratio is an energy comparison and can exceed one. A missing component makes `cross_term_energy` and `linear_sum_max_abs_err` null with `interference_validity: incomplete_component_set`.
- For complete sets, the analyzer checks manifest PCM identities, recipe or voice membership, unique component names, sample rate, frame and channel alignment, and samplewise reconstruction. A reconstruction error above the existing `1e-6` tolerance is reported and invalidates the interference value. For valid sets, `cross_term_energy = parent_energy - sum_component_energy`.
- `compare_cross_boundary_targets` verifies source identity, sample rate, channel layout, window length, and provenance before comparing. `full_pre_master_vs_production_master` requires full `stems/pre_master_mix.wav` (Boundary 5) paired with `production_context_sfx.wav` (Boundary 6) and rejects selected-only comparisons.

## Resource Bounds, Path Guards, and Known Limitations

| Parameter | Bound |
|---|---|
| `max_input_wav_bytes` | `256 MiB` |
| `max_output_bytes_per_run` | `512 MiB` |
| `ffmpeg_timeout_secs` | `60 s` |
| `max_targets_per_package` | `128` visual targets |
| `max_batch_items` | `256` items |

- **Immutable corpus & path safety:** `--out-dir` is created exclusively (`exist_ok=False`), refuses overwrites, and rejects canonicalized paths (including Windows junctions/symlinks and case variations) inside `out/av-lab/baseline/`, `out/av-lab/m7.0a.4/`, `out/vfx-preview-demo/m7.0b/`, `out/sfx-preview-demo/m7.0c/`, or input paths. Manifest-relative paths reject absolute paths, `..` traversal, and symlink/junction escapes.
- **Publication & status:** All files use exclusive same-directory `.part` + `fsync` + `os.link` publication; target failures downgrade status to `PARTIAL`/`FAILED` and exit non-zero. `output_bytes_used` in `batch-summary.json` records bytes published prior to writing `batch-summary.json` itself.
- **Known limitations:**
  - Clips `< 100 ms` rely on FFmpeg `ebur128` EOF `Summary:` (`0.1 dB` rounding) for true peak because 10 Hz metadata emits zero frames below `100 ms`.
  - Very short clips (e.g. `wall-clack` `36 ms`, `df = 27.78 Hz`) have zero discrete native FFT bins in `0 < f < 20 Hz` (`resolution_limited: true`).
  - General baseline-versus-candidate automated regression comparison belongs to M7.0F and is intentionally out of scope here.

## Final M7.0D verification (Level 1)

The 21-item run at `out/audio-analysis-demo/m7.0d-final-20261225T060330Z` covers 17 preview packages, three mastered captures and the legacy reel. It includes all 14 recipes, 33 distinct recipe/component pairs and eight Signature Ultimates.

| Final inventory | Count |
|---|---:|
| Acoustic target metrics | 138 |
| Control-signal target metrics | 15 |
| Visual targets | 153 |
| Package indices / batch summaries | 17 / 1 |
| Strict JSON documents with COMPLETE status | 171 |
| Verified PNG images | 873 |
| Non-JSON artifacts with matching SHA-256 and byte size | 1,044 |
| Total files | 1,215 |

All 138 acoustic partitions counted every FFT bin. The maximum reported Parseval relative error was `1.3877787807814457e-17`. In both HazardGrind packages, parent energy was 468.8814949500285. The catalog had only `fm` (410.24567055813134, partial ratio 0.8749453219557186). The solo package also had `grit` (51.31550845860135), with cross-term energy 7.320315933295831 and maximum absolute reconstruction error 1.043081283569336e-7.

Run the batch command above from the repository root, then verify using the same environment:

```powershell
& $py -m compileall -q -f scripts/av_lab
& $py -c "from scripts.av_lab import analyze_audio, audio_metrics, audio_plots, event_align, loudness, wav_io"
& $py -m unittest discover -s scripts -v
& $py scripts/av_lab/tests/verify_demo.py $finalRun
git diff --check
```

The verifier checks 585 historical baseline digests, 290 capture digests and 397 VFX media digests against their original inventories. All 17 M7.0C packages and the previous demonstration also matched their pre-run file inventories.
