# M8 · Kontrak replay dan handoff ekspor

## Siklus hidup pertandingan

1. `sim-cli render` memilih preset roster atau membaca `MatchConfig`. Untuk JSON, `hydrate_weapon_scripts` memasukkan isi Rhai ketika `script_source` belum ada. CLI lalu menerapkan override arena, physics, ultimate global dan mode. Berkas `resolved-config.json` menyimpan hasil resolusi itu. Seed efektif berasal dari `--seed` dan dapat berbeda dari `MatchConfig.seed` yang tersimpan.
2. `sim-render::export_match_inner` menetapkan horizon, lalu membangun `CompiledMatch` sekali untuk dua pass. `SimulationWorld::from_compiled` menginisialisasi `ChaCha8Rng` dari seed efektif, membuat arena dan runner termasuk kecepatan serta sudut senjata awal yang memakai RNG, dan kembali pada tick 0.
3. Pass 1 membaca `world.snapshot()` melalui akses imutabel. M8 mengirim snapshot itu ke `CaptureObserver::initial_pre_step` sebelum langkah pertama. Snapshot yang sama dipakai sebagai konteks klasifikasi hit-stop dan urutan HUD. `simulation(source_index=0)` tetap menerima hasil langkah pertama pada tick 1. Tick 0 tidak masuk ke timeline maupun mixer. Pass 2 membuat dunia baru untuk merender timeline yang telah ditetapkan.
4. Pass 1 memetakan snapshot post-step ke `ExpandedTimeline`, lalu mengirim event ke mixer pada frame hasil pemetaan. Pada split KO dan Mini-KO, batch blow dan elimination punya anchor terpisah. Satu frame output menempati 800 stereo sample frame pada 48 kHz. `presentation.jsonl` memuat pemetaan, mixer anchor, event yang ditrim, dan frame yang benar-benar ditulis ke encoder.

## Replay yang tersedia

| Kemampuan | Kontrak yang ada |
| --- | --- |
| Re-simulasi otoritatif | Bangun ulang `CompiledMatch` dan dunia dari config teresolusi dan seed efektif. Preview VFX memakai jalur ekspor. Preview SFX memakai `prepare_audio_diagnostic` dari Pass 1 produksi. Keduanya memeriksa hash state observasi, event, timeline, hash hasil, dan PCM jika tersedia. Untuk penerimaan exact lintas proses, bandingkan capture produksi via AV Lab, termasuk mixer anchor dan tick 0 ketika terekam. |
| Playback presentasi | MP4 dapat diputar sebagai media. Capture v1 menyimpan indeks frame, data observasi per tick dan paling banyak 16 frame RGBA. `RenderSnapshot` adalah antarmuka data imutabel bagi konsumen in-process. Snapshot render lengkap untuk setiap tick, pemutar snapshot, dan seek dalam simulasi belum tersedia sebagai kontrak CLI. |
| Restore tengah pertandingan | Belum tersedia. Replay dimulai dengan konstruksi dunia baru. |

### Input minimum dan identitas

- Simpan `resolved-config.json` utuh, `effective_seed`, dan horizon yang dipilih (`export_settings.max_ticks`, atau default dari `max_duration_secs` bila kosong). Config mencakup urutan dan identitas contestant, runner, weapon dan spawn, arena/prefab, physics profile, aturan, role/team, mode Classic/Signature, passive, parameter ultimate, override awal, dan teks Rhai terhidrasi. Untuk recipe bawaan dan perilaku inisialisasi, executable adalah bagian identitas. Snapshot awal hanya dipakai sebagai bukti output inisialisasi.
- Gunakan `configuration_fingerprint` v1 dari manifest untuk identitas config, seed efektif, dan pengaturan ekspor gabungan. Ia mengecualikan path output, tetapi mencakup aspect, setting presentasi, serta path BGM dan voice bank. Saat mengganti aspect atau pengaturan lain, cocokkan config teresolusi, seed efektif dan horizon secara terpisah. Untuk membekukan input config, inventaris SHA-256 pada file yang sama bisa mengikat byte config beserta script yang terhidrasi.
- Simpan SHA-256 executable `sim-cli`, commit/tree sumber build, hash `Cargo.lock`, target dan toolchain di provenance eksternal. Bedakan dari `source_commit/source_dirty` runtime dan `capture_schema_version` yang hanya menentukan format bukti. Pertahankan nilai schema dan fingerprint pada manifest. Versi crate `0.1.0` sendiri kurang spesifik untuk membedakan build.
- Untuk produksi audiovisual yang dapat direproduksi, ikat isi BGM dan direktori voice bank dengan identitas file/inventaris AV Lab. Cache batch juga sudah mengikat isi BGM dan set WAV. Arsipkan pengaturan yang diminta dan yang efektif, versi FFmpeg, GPU/backend dan driver. Aset visual bawaan tercakup oleh executable.
- `result.final_state_hash` adalah hash hasil kanonis yang berlaku di mesin saat ini, dari snapshot combat akhir atau tick KO. `state_hash_sha256` per tick adalah hash proyeksi `RenderSnapshot`. Encoding menormalkan tanda nol dan memakai blok kondisional untuk kompatibilitas hasil lama. RNG, cache broad/narrow phase, joint/solver state, cooldown internal, dan state lain yang dibutuhkan untuk melanjutkan langkah berikutnya tidak seluruhnya tercakup. Batas verifikasi M8 adalah replay observasi pada mesin, toolchain dan executable yang diukur; format byte kanonis sendiri tidak membuktikan determinisme lintas versi atau platform.

### Verifikasi replay produksi

Jalankan dua proses render independen dengan executable, config, seed efektif, horizon, aset, dan pengaturan yang sama. Gunakan path output dan capture yang berbeda. Ikat kedua invokasi dengan descriptor [repeatability AV Lab](av-comparison.md#3-repeatability--observer-parity) dan pilih `initial_state_policy: "require_tick0"`. Jalankan `compare.py repeatability --case <descriptor> --out-dir <direktori-baru>`, lalu `compare.py verify --report-dir <direktori-baru>`. Konfirmasi `initial_pre_step: PASS` secara eksplisit pada laporan diagnostik, bersama ordered simulation, ordered events, ordered presentation dan result hash anchor. `ordered_presentation` mencakup anchor mixer dan offset sample frame, serta pemetaan frame. Exit gate tersimpan dan exit verifier paket mengukur dua hal terpisah. Untuk pembandingan terhadap arsip M7, gunakan kualifikasi `legacy_tick1` yang sudah tercatat.

## Handoff untuk `sim-studio`

Workspace saat ini memiliki executable placeholder `sim-studio`. Frontend yang direncanakan bisa menyimpan path ke config dan seed efektif, bersama hash hasil yang diharapkan, horizon, fingerprint, executable dan provenance. Memilih replay tetap menunjuk ke input yang sama. Argumen `--match` menerima `resolved-config.json` langsung. Biarkan mode, arena, physics, dan override ikut config tersebut. Terapkan kembali `--max-ticks` jika capture memakai horizon eksplisit.

Contoh proses dengan profil landscape dan audio prosedural. Gunakan direktori capture baru dan path output unik untuk setiap pekerjaan.

```powershell
& $simCli render --match $resolvedConfig --seed $effectiveSeed --max-ticks $horizon `
  --aspect '16:9' --theme colosseum --out $mp4 --capture-dir $captureDir
$renderExit = $LASTEXITCODE
```

- Pilih `16:9` (1920×1080) atau `9:16` (1080×1920). Keduanya memakai 60 FPS. `render --help` mencantumkan theme, intro announcer, hook, pre-contact trim, tail KO, BGM, voice bank, gain, dan opsi loudnorm. `--no-audio` mematikan SFX prosedural. Voice bank/BGM masih dapat menghasilkan audio akhir. Pengaturan yang memengaruhi pemetaan presentasi harus sama ketika menuntut paritas timeline/mixer. Resolusi dan encoder berbeda dinilai sesuai profil masing-masing.
- Jalankan `sim-cli` sebagai subprocess dengan array argumen. Tangkap stdout/stderr dan exit code dari proses yang sama. `render` belum mengekspos kemajuan frame berjalan atau event job terstruktur. UI kelak dapat menampilkan status berjalan sampai proses selesai. CLI batch mencetak status tahap/segmen dan ringkasan `TOURNAMENT_COMPLETE` atau `RAID_COMPLETE`. Status tersebut informasional, bersama exit code OS yang sebenarnya.
- Exit `0` dan ringkasan `RENDERED` menandai produksi selesai. Periksa format media jika hasil akan dipublikasikan. Gunakan path `--out` untuk MP4. Tinjau stdout/stderr serta exit nonnol untuk kegagalan. FFmpeg yang gagal dilaporkan dengan status dan stderr di error Rust; CLI meneruskan kegagalan sebagai exit nonnol.
- Capture opsional memiliki status sendiri. `COMPLETE` menandai bukti siap diperiksa, `PARTIAL` menyimpan diagnostik, dan `FAILED` melaporkan kegagalan ketika manifest dapat dipublikasikan. Render bisa sukses walau capture gagal. Setelah proses selesai, baca `manifest.json` untuk status, `result.final_state_hash`, timeline, hasil render dan referensi artefak. Jika manifest absen dan `CAPTURE FAILED` tercatat, tampilkan kegagalan capture tersendiri.
- Preview Lab menghasilkan klip diagnostik terbatas dan dapat mengubah tampilan, window, atau jalur audio. Gunakan input teresolusi yang diikat oleh preview untuk produksi dan lakukan lagi pemeriksaan hasil/timeline. Handoff ini menggunakan pipa yang sama melalui CLI. Antrian persisten, API cancel/resume per `render`, database pekerjaan dan frontend Dioxus belum tersedia. Resume yang ada milik ekspor agregat Tournament/Raid.
