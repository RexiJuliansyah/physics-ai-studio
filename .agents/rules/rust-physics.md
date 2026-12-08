# Physics & Rhai Guardrails

- Skala dunia wajib menggunakan satuan meter (`PIXELS_PER_METER = 40.0`).
- Semua nilai gaya, impuls, dan kecepatan sudut wajib di-clamp terhadap batas aman dan dicek `.is_finite()` untuk mencegah `NaN`.
- Eksekusi skrip Rhai wajib memasang `engine.set_max_operations(5_000)` dan menangani runtime error secara fail-safe (log error + nonaktifkan entitas terkait, jangan panic).
- Setiap senjata menggunakan collider aktif terpisah sehingga benturan antar-senjata memicu event `Parry` yang membalik arah putaran dan memicu SFX.
- Seluruh iterasi state fisika wajib menggunakan `BTreeMap` / `BTreeSet` (dilarang `HashMap`).
