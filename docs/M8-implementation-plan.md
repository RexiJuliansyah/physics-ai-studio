# Rencana implementasi M8

Target M8 adalah replay deterministik dari input yang sudah diresolusi dan kontrak ekspor yang dapat digunakan `sim-studio` kelak. Baseline produksi memakai `a866d275bb7d495eefb6fdd1291838e6a0e85bf7` dan executable tersegel M7.8. Checkpoint awal `94a22abf232b060083c7658cf400fcc5b4b983ac` hanya menambah dokumentasi dibanding engine tersebut.

- [x] **M8.1** Uji RED–GREEN di `cli_render.rs`. Observasi snapshot tick 0 yang sudah dibuat di Pass 1 melalui `CaptureObserver` dan terbitkan sebagai metadata v1 aditif. Pertahankan indeks sumber, hash, frame, dan PCM lama.
- [x] **M8.2** Audit replay diagnostik, config yang sudah memuat Rhai dan seed efektif, fingerprint capture, serta fingerprint aset cache batch. Dokumentasikan input yang harus dipertahankan bersama executable dan batas hash `RenderSnapshot`.
- [x] **M8.3** Gunakan pemeriksaan exact AV Lab untuk dua proses independen. Validasi metadata tick 0 baru dan pertahankan kebijakan `legacy_tick1` pada arsip. Rekam mismatch terawal pada fixture kontrol yang sengaja dimutasi.
- [x] **M8.4** Pakai preview yang tersedia dan ekspor ulang dari input capture. Uji dua aspek, KO dan Mini-KO, direct AAC dan automix. Selidiki exit wrapper secara terpisah dari status proses engine.
- [x] **M8.5** Dokumentasikan kontrak subprocess CLI, pengaturan, status, provenance dan jalur artefak untuk frontend yang direncanakan.
- [x] **M8.6** Review independen, jalankan gate Level 2/3 sesuai identitas source dan executable, verifikasi fixture dan arsip M7 yang berlaku, catat batas bukti dan commit lokal.

Kasus yang diperiksa mencakup capture sebelum `step_tick`, capture versi lama, replay dari config terhidrasi di path baru, mismatch observasi per tick, dan ekspor berhasil dengan capture parsial atau gagal. [Kontrak replay dan handoff](M8-replay-export-handoff.md) · [Penerimaan Level 3](M8.6-replay-export-acceptance.md)
