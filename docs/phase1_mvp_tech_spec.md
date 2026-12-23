# Spesifikasi Teknis Fase 1 MVP: Rust 2D Physics AI Studio

**Versi Dokumen:** 1.0 (Phase 1 MVP)  
**Target Platform:** Windows (x86_64) — Rust Edition 2024  
**Fokus Estetika:** Anime / Film Colosseum (*Grounded, Non-Neon, Cel-Shaded 2D*)  
**Tujuan Utama:** Membangun pipa produksi *end-to-end* yang deterministik dari **JSON Arena & Senjata $\rightarrow$ Simulasi Fisika (`rapier2d`) & Skrip (`rhai`) $\rightarrow$ Headless Seed Hunter $\rightarrow$ Render Offscreen (`wgpu`) $\rightarrow$ Video MP4 60 FPS (`ffmpeg`)**.

---

## 1. Ruang Lingkup Fase 1 MVP

Fase 1 difokuskan untuk memvalidasi inti teknis dan menghasilkan video pertarungan *Weapon Ball* 60 FPS pertama yang siap tayang di YouTube/Shorts tanpa terjebak pada kompleksitas UI editor penuh.

### 1.1 Masuk Ruang Lingkup (*In-Scope*)
* **Cargo Workspace Modular:** Pemisahan ketat antara inti fisika (`sim-core`), *renderer* & *encoder* (`sim-render`), dan antarmuka eksekusi CLI (`sim-cli`).
* **Fisika Deterministik 100%:** Hasil simulasi identik secara *bit-for-bit* antara *headless auto-playtest* dan *final render* untuk *seed* yang sama.
* **Skema Data JSON AI-Ready:** Definisi arena modular (*prefabs*) dan spesifikasi senjata berbasis `serde` + ekspor JSON Schema otomatis via `schemars`.
* **Mekanik Pertarungan Senjata & *Parry*:** Bola dengan senjata aktif (*active collider*), pembalikan arah putaran saat *parry*, sistem HP, *infinite scaling*, dan 3 senjata MVP bertema anime/film.
* **Scripting Sandbox (`rhai`):** Eksekusi perilaku senjata dinamis saat *runtime* lengkap dengan *guardrails* anti *infinite loop* dan anti `NaN`.
* **Headless Seed Hunter:** Simulasi paralel puluhan hingga ratusan *seed* tanpa grafis dengan kalkulasi *Clutch Drama Score*.
* **Pipeline Render & Ekspor MP4 60 FPS:** *Offscreen rendering* bergaya *cel-shaded* (garis luar tegas, bayangan jatuh, percikan benturan, debu, retakan lantai, *hit-stop*, *screen shake*) + pipa `ffmpeg` (16:9 dan 9:16) + sinkronisasi audio SFX.

### 1.2 Di Luar Ruang Lingkup Fase 1 (*Out-of-Scope* — Masuk Fase 2/3)
* Antarmuka editor visual penuh berbasis Dioxus Desktop (hanya disiapkan kerangka *crate* `sim-studio` dan kontrak data *snapshot*).
* Pembuatan/gambar poligon manual ala Algodoo.
* Integrasi langsung ke API LLM / server MCP `sim-mcp` (Fase 1 menyiapkan kontrak JSON Schema agar Fase 3 tinggal menyambungkannya).
* Simulasi fluida/cairan dan *soft-body destruction* kompleks.

---

## 2. Arsitektur Cargo Workspace

### 2.1 Struktur Direktori Proyek
```text
physics-ai-studio/
├── Cargo.toml                  # Workspace manifest
├── rust-toolchain.toml         # Kunci versi Rust stabil
├── .cargo/
│   └── config.toml             # Konfigurasi linker cepat (lld)
├── crates/
│   ├── sim-core/               # ZERO dependensi grafis/UI
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── config.rs       # WorldConfig, SimConstants
│   │       ├── schema/         # Struct JSON + JsonSchema (arena, weapon, prefab)
│   │       ├── prefab.rs       # Compiler graf prefab -> Rapier colliders
│   │       ├── physics.rs      # Wrapper Rapier2D deterministik & collision groups
│   │       ├── combat.rs       # Logika Parry, Hit, HP, Invulnerability frames
│   │       ├── script.rs       # Rhai engine, sandbox limits, Host API proxy
│   │       ├── telemetry.rs    # Drama score, SeedSummary, WinStats
│   │       ├── hunter.rs       # Headless batch runner (rayon)
│   │       └── snapshot.rs     # FrameSnapshot & AudioEvent untuk renderer/UI
│   ├── sim-render/             # Offscreen GPU renderer + Audio mixer + FFmpeg pipe
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── camera.rs       # Konversi meter->piksel, framing 16:9 & 9:16, shake
│   │       ├── gpu.rs          # WGPU headless device, offscreen texture, readback
│   │       ├── tessellate.rs   # Lyon vector/polygon mesh + outline hitam cel-shaded
│   │       ├── fx.rs           # Partikel debu, percikan, slash trail, crack decals, teks komik
│   │       ├── hud.rs          # Render HP ring, stack badge, damage popup
│   │       ├── audio.rs        # Offline WAV mixer dari AudioEvent log
│   │       └── export.rs       # Pipa raw RGBA -> ffmpeg stdin + muxing audio
│   ├── sim-cli/                # Entry point Fase 1 (validate, schema, hunt, render)
│   │   ├── Cargo.toml
│   │   └── src/main.rs
│   └── sim-studio/             # Placeholder crate Dioxus Desktop (Fase 2)
│       ├── Cargo.toml
│       └── src/main.rs
├── assets/
│   ├── arenas/                 # Preset match (colosseum_mvp.json)
│   ├── weapons/                # File JSON & skrip .rhai senjata
│   ├── sfx/                    # Aset WAV (clack_steel.wav, crush_stone.wav, dll.)
│   └── fonts/                  # Font bergaya komik/anime untuk pop-up teks
└── docs/
    └── schemas/                # Output JSON Schema otomatis dari `sim-cli schema`
```

### 2.2 Daftar Crate Kunci per Modul
| Crate / Modul | Dependensi Utama | Fungsi Spesifik |
| :--- | :--- | :--- |
| **`sim-core`** | `rapier2d` (`features = ["enhanced-determinism", "serde-serialize"]`) | Fisika 2D deterministik lintas eksekusi. |
| **`sim-core`** | `serde`, `serde_json`, `schemars` | Serialisasi arena/senjata & generasi JSON Schema untuk AI. |
| **`sim-core`** | `rhai` (`features = ["sync", "no_float_is_nan"]` / *custom guard*) | *Runtime scripting* perilaku senjata dalam *sandbox*. |
| **`sim-core`** | `rand`, `rand_chacha`, `rayon`, `thiserror` | PRNG deterministik (`ChaCha8Rng`) & *Seed Hunter* paralel. |
| **`sim-render`** | `wgpu`, `lyon`, `bytemuck`, `glam` | *Offscreen rendering* 2D/2.5D & *tessellation* bentuk vektor. |
| **`sim-render`** | `ab_glyph` / `fontdue`, `image`, `hound` | Rasterisasi teks HUD/komik, pemrosesan tekstur, ekspor WAV. |
| **`sim-cli`** | `clap` (`derive`), `tracing`, `tracing-subscriber`, `anyhow` | CLI ergonomis dan *structured logging*. |

---

## 3. Konvensi Fisika & Jaminan Determinisme (`sim-core`)

### 3.1 Satuan Dunia & *Fixed Timestep*
* **Fixed Timestep:** Setiap *tick* simulasi menggunakan langkah waktu konstan $\Delta t = \frac{1}{60}\text{ s}$ (`1.0 / 60.0`). Untuk mencegah *tunneling* saat senjata berputar sangat cepat, setiap *frame* video mengeksekusi $N = 2$ *physics sub-step* dengan $\Delta t_{\text{sub}} = \frac{1}{120}\text{ s}$.
* **Skala Fisika:** `PIXELS_PER_METER = 40.0`. Arena standar berukuran $24.0\text{ m} \times 13.5\text{ m}$ (rasio 16:9 setara $960 \times 540$ unit dasar, di-*upscale* tajam secara vektor ke $1920 \times 1080$).
* **Sistem Koordinat:** `sim-core` menggunakan koordinat standar fisika ($+Y$ ke atas, pusat arena di $(0.0, 0.0)$). Konversi ke ruang layar ($+Y$ ke bawah) dilakukan **hanya** di `sim-render::camera`.

### 3.2 Aturan Wajib Determinisme
1. **Dilarang `HashMap` / `HashSet`** pada struktur data yang diiterasi selama pembaruan simulasi; wajib menggunakan `BTreeMap` dan `BTreeSet` agar urutan pemrosesan entitas selalu identik.
2. **Satu Sumber PRNG:** Semua angka acak (sudut *spawn*, variasi arah pantulan mikro) wajib ditarik dari `ChaCha8Rng::seed_from_u64(seed)` yang disimpan di dalam `SimulationWorld`.
3. **Clamping & Anti-`NaN`:** Setiap nilai gaya, impuls, dan kecepatan angular hasil skrip wajib dilewatkan fungsi sanitasi:
   * Maksimal kecepatan linear bola: $v_{\max} = 35.0\text{ m/s}$
   * Maksimal kecepatan angular senjata: $|\omega_{\max}| = 45.0\text{ rad/s}$
   * Jika hasil kalkulasi skrip menghasilkan `NaN` atau tak hingga, nilai dibatalkan dan dicatat sebagai *script warning*.

### 3.3 Mekanik *Weapon Ball*, *Collision Groups*, & *Parry*
Setiap peserta (*Runner*) terdiri atas **Body RigidBody** (lingkaran dinamis dengan `Ccd` aktif) dan **Weapon Collider** (dipasang sebagai *child collider* dengan sudut rotasi $\theta$ yang diperbarui deterministik tiap *sub-step*, atau dihubungkan melalui *revolute motor joint* tergantung arketipe senjata).

* **Collision Group Bitmask:**
  * `GROUP_ARENA_WALL = 0b0001`
  * `GROUP_ARENA_HAZARD = 0b0010`
  * `GROUP_RUNNER_BODY = 0b0100`
  * `GROUP_WEAPON_BLADE = 0b1000`
* **Aturan Interaksi Benturan:**
  1. **Weapon vs Weapon (`PARRY`):**
     * Kedua senjata membalik arah putaran: $\omega_A' = -\omega_A \cdot k_{\text{parry}}$ dan $\omega_B' = -\omega_B \cdot k_{\text{parry}}$ (dengan $k_{\text{parry}} \in [0.95, 1.05]$).
     * Kedua *body* menerima impuls tolak balik sepanjang vektor normal benturan.
     * Memicu `HitStop` selama 2 *frame* dan `SimEvent::Parry`, lalu memanggil *hook* Rhai `on_parry`.
     * *Parry Cooldown:* 4 *sub-step* antar pasangan entitas yang sama agar tidak terjadi *chatter* ganda.
  2. **Weapon vs Enemy Body (`HIT`):**
     * Cek *invulnerability timer* pada target (default 8 *tick* / $\approx 133\text{ ms}$ per penyerang).
     * Kurangi HP target sebesar `attacker.current_damage`.
     * Terapkan *knockback impulse* proporsional terhadap massa senjata (`weapon_mass`) dan kecepatan sudut $|\omega|$.
     * Memicu `SimEvent::WeaponHit`, memanggil *hook* Rhai `on_weapon_impact`, serta mencatat teks pop-up `+{dmg} DMG`.
  3. **Body vs Arena Hazard (`HAZARD_HIT`):**
     * Roda gigi berputar (*Rotating Iron Cog*) atau duri memberikan *damage* lingkungan dan memantulkan bola kembali ke tengah arena untuk mencegah *stalemate*.

---

## 4. Skema Data JSON Modular (`sim-core::schema`)

Seluruh konfigurasi arena dan senjata didefinisikan melalui `struct` Rust dengan `#[derive(Serialize, Deserialize, JsonSchema)]` sehingga *schema* resmi untuk AI dapat dihasilkan ulang kapan saja melalui perintah `sim-cli schema`.

### 4.1 Kontrak Struct Inti (Ringkasan Rust)
```rust
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct MatchBlueprint {
    pub schema_version: u32,
    pub seed: u64,
    pub max_duration_secs: f32,
    pub arena: ArenaBlueprint,
    pub contestants: Vec<ContestantSpawn>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ArenaBlueprint {
    pub id: String,
    pub theme: ArenaTheme, // AncientColosseum | TournamentGround | MysticRuins
    pub width_meters: f32,
    pub height_meters: f32,
    pub gravity: [f32; 2], // [0.0, -9.81] atau [0.0, 0.0] untuk top-down colosseum
    pub prefabs: Vec<PrefabPlacement>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PrefabKind {
    StoneSpawnPit { radius: f32, launch_speed: f32 },
    CrumblingPillar { radius: f32, max_hp: f32 },
    RotatingIronCog { radius: f32, teeth: u8, angular_speed: f32, contact_damage: f32 },
    SpikeWall { length: f32, contact_damage: f32 },
    ArenaLedge { width: f32, height: f32 },
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct WeaponSpec {
    pub id: String,
    pub display_name: String,
    pub archetype: WeaponArchetype, // HeavyCrush | ChargeParry | RapidSlash
    pub base_hp: f32,
    pub body_radius: f32,
    pub body_mass: f32,
    pub restitution: f32,
    pub weapon_length: f32,
    pub weapon_thickness: f32,
    pub weapon_mass: f32,
    pub base_damage: f32,
    pub initial_angular_velocity: f32,
    pub color_hex: String,
    pub script_path: String,
    pub sfx_hit: String,
    pub sfx_parry: String,
}
```

### 4.2 Contoh desain awal arena MVP

Contoh berikut menggambarkan rancangan awal. Untuk format yang diterima CLI saat ini, lihat field `arena` pada [preset match MVP](../assets/arenas/colosseum_mvp.json).
```json
{
  "id": "colosseum_basic",
  "theme": "AncientColosseum",
  "width_meters": 22.0,
  "height_meters": 14.0,
  "gravity": [0.0, -6.5],
  "prefabs": [
    {
      "id": "center_cog",
      "position": [0.0, 0.0],
      "rotation_deg": 0.0,
      "prefab": {
        "kind": "rotating_iron_cog",
        "radius": 2.1,
        "teeth": 10,
        "angular_speed": 1.8,
        "contact_damage": 6.0
      }
    },
    {
      "id": "pillar_nw",
      "position": [-6.0, 3.2],
      "rotation_deg": 0.0,
      "prefab": {
        "kind": "crumbling_pillar",
        "radius": 1.1,
        "max_hp": 120.0
      }
    },
    {
      "id": "spawn_west",
      "position": [-8.5, 0.0],
      "rotation_deg": 0.0,
      "prefab": {
        "kind": "stone_spawn_pit",
        "radius": 1.4,
        "launch_speed": 7.5
      }
    }
  ]
}
```

### 4.3 Daftar 3 Senjata MVP (Inspirasi Anime/Film Non-Neon)
| ID Senjata | Nama Tampilan | Arketipe | Karakteristik Fisika | Mekanik *Scaling* (`rhai`) |
| :--- | :--- | :--- | :--- | :--- |
| `dragon_greatsword` | **Dragon Slayer** | `HeavyCrush` | Massa besar (`4.8 kg`), putaran lambat (`5.5 rad/s`), *restitution* rendah (`0.25`). | Tiap *hit*: `damage += 2.5`, memicu retakan lantai (*crack decal*) dan serpihan batu. |
| `holy_golden_blade` | **Holy Blade** | `ChargeParry` | Seimbang (`2.2 kg`), putaran sedang (`9.0 rad/s`), panjang medium. | Tiap *parry*: `stacks += 1`. Pada stack ke-5, melepaskan *shockwave impulse* dorong area & reset stack. |
| `demon_katana` | **Demon Katana** | `RapidSlash` | Ringan (`1.3 kg`), putaran cepat (`13.5 rad/s`), *restitution* tinggi (`0.85`). | Tiap *hit*: `angular_speed += 1.2 rad/s` dan `damage += 1.0`, tetapi mengurangi HP sendiri sebesar `1.5` (*high-risk snowball*). |

---

## 5. Sistem Custom Behavior & Sandbox (`rhai`)

### 5.1 Pengaturan Sandbox Keamanan
Setiap instance `rhai::Engine` dikonfigurasi secara defensif sebelum menjalankan skrip:
* `engine.set_max_operations(10_000)` — mencegah *infinite loop*.
* `engine.set_max_call_levels(16)` — mencegah *stack overflow* rekursif.
* `engine.set_max_expr_depths(32, 16)` — membatasi kedalaman ekspresi bersarang.
* `engine.set_max_array_size(64)` & `engine.set_max_string_size(256)` — mencegah alokasi memori berlebih.
* **Isolasi Kegagalan:** Jika eksekusi skrip mengembalikan `Err(EvalAltResult)`, error dicatat ke log telemetri dan *hook* entitas terkait dilewati pada *tick* tersebut tanpa menghentikan simulasi.

### 5.2 Host API & Contoh Skrip (`assets/weapons/dragon_greatsword.rhai`)
```rhai
// Hook dipanggil saat senjata mengenai tubuh lawan
fn on_weapon_impact(ctx) {
    ctx.add_damage(2.5);
    ctx.add_stacks(1);
    ctx.set_weapon_length(ctx.weapon_length() + 0.04);

    // Pemicu efek visual & audio anime-grounded
    ctx.spawn_fx("impact_smoke", ctx.hit_x(), ctx.hit_y(), 1.3);
    ctx.spawn_fx("stone_chips", ctx.hit_x(), ctx.hit_y(), 1.2);
    ctx.spawn_decal("floor_crack", ctx.hit_x(), ctx.hit_y(), 1.0);
    ctx.spawn_callout("CRUSH!", ctx.hit_x(), ctx.hit_y());
    ctx.play_sfx("heavy_steel_clack", 1.0);
    ctx.add_hitstop(3);
    ctx.add_screen_shake(0.65);
}

// Hook dipanggil saat senjata beradu dengan senjata lawan
fn on_parry(ctx) {
    ctx.spawn_fx("metal_sparks", ctx.hit_x(), ctx.hit_y(), 1.1);
    ctx.spawn_callout("PARRY!", ctx.hit_x(), ctx.hit_y());
    ctx.play_sfx("steel_parry_heavy", 0.9);
    ctx.add_hitstop(2);
}
```

---

## 6. Headless Auto-Playtester & "Seed Hunter"

`sim-core::hunter` menjalankan simulasi tanpa grafis untuk menyaring pertarungan paling dramatis secara otomatis.

### 6.1 Metrik Telemetri per Seed (`SeedTelemetry`)
* `duration_secs`: Durasi total hingga tersisa 1 pemenang (atau mencapai batas waktu).
* `winner_id` & `winner_hp_ratio`: Rasio sisa HP pemenang $\in [0, 1]$.
* `total_parries`: Total benturan antar-senjata.
* `lead_changes`: Jumlah pergantian peserta dengan HP tertinggi sepanjang ronde.
* `avg_active_velocity`: Rata-rata kecepatan peserta untuk mendeteksi bola tersangkut (*stuck*).
* `classification`: Label otomatis:
  * `EarlyKO` jika $t < 15\text{ s}$
  * `Stalemate` jika melewati `max_duration_secs`
  * `Stale` jika rata-rata kecepatan di bawah ambang batas selama $> 5\text{ s}$
  * `Clutch` jika `winner_hp_ratio` $\le 0.15$ dan `lead_changes` $\ge 2$

### 6.2 Rumus *Clutch Drama Score* ($S_{\text{drama}} \in [0, 100]$)
Setiap kandidat *seed* yang lolos syarat kelayakan (*bukan Stale/Stalemate*) diberi skor otomatis:

$$S_{\text{drama}} = 100 \cdot \left( 0.40 \cdot C_{\text{hp}} + 0.25 \cdot C_{\text{lead}} + 0.20 \cdot C_{\text{parry}} + 0.15 \cdot C_{\text{dur}} \right)$$

dengan komponen ternormalisasi pada rentang $[0, 1]$:
* **Kedekatan HP Akhir:** $C_{\text{hp}} = 1 - \min\left(1, \frac{\text{winner\_hp\_ratio}}{0.40}\right)$ (maksimal jika pemenang tersisa HP sangat tipis).
* **Pembalikan Momentum:** $C_{\text{lead}} = \min\left(1, \frac{\text{lead\_changes}}{4}\right)$.
* **Intensitas Benturan Senjata:** $C_{\text{parry}} = \min\left(1, \frac{\text{total\_parries}}{30}\right)$.
* **Durasi Ideal (Target $35\text{ s} - 90\text{ s}$):** $C_{\text{dur}} = \max\left(0, 1 - \frac{|t - 55|}{45}\right)$.

---

## 7. Pipeline Render Anime-Cinematic & Ekspor Video (`sim-render`)

### 7.1 Kontrak *Frame Snapshot* (`sim-core` $\rightarrow$ `sim-render`)
Untuk menjaga pemisahan bersih (dan siap dipakai ulang oleh Dioxus UI di Fase 2), `sim-core` hanya mengirim *struct* ringkas `FrameSnapshot` pada setiap *tick* (60 Hz):
* Daftar transformasi *Runner* (`id`, posisi, radius, sudut senjata, panjang senjata, rasio HP, jumlah *stack*).
* Daftar transformasi *Prefab* dinamis (sudut roda gigi, status hancur pilar).
* Antrean *event* visual (`FxSpawn`, `DecalSpawn`, `CalloutText`, `DamagePopup`, `HitStopFrames`, `ScreenShakeIntensity`).
* Antrean `AudioEvent` (`frame_index`, `sfx_id`, `gain`, `pan`).

### 7.2 Gaya Visual *Non-Neon Cel-Shaded* (`wgpu` + `lyon`)
Urutan *render pass* per *frame*:
1. **Latar & Lantai Arena:** Tekstur ubin batu kusam bernuansa hangat (*stone/parchment palette*), pencahayaan direksional lembut, tanpa *bloom* neon.
2. **Persistent Floor Decals:** Retakan batu (*floor cracks*) dan goresan tebasan yang tetap membekas di lantai hingga ronde selesai.
3. **Drop Shadows (2.5D Depth):** Bayangan elips lembut bergeser ke kanan-bawah pada semua pilar, roda gigi, bola, dan senjata.
4. **Entitas & Senjata (*Cel-Shaded*):** Bentuk vektor di-*tessellate* oleh `lyon` dengan lapisan *outline* hitam tebal (`2.5px - 3.5px`), *flat shading* 2 tingkat, dan *motion slash trail* (jejak ayunan putih/kuning pucat khas anime).
5. **Partikel & Teks Komik:** Kepulan debu (*impact smoke*), serpihan batu, percikan besi, serta teks pop-up dinamis (`PARRY!`, `CRUSH!`, `+65 DMG`).
6. **Diegetic HUD:** Cincin HP tipis di bawah/sekeliling bola, label nama + `(STK: N)`, serta *overlay* minimal di tepi atas/bawah yang menyesuaikan otomatis mode **16:9** atau **9:16**.

### 7.3 Pipa *Offscreen Readback*, Audio Muxing, & FFmpeg
1. **GPU Readback:** Render ke `wgpu::TextureFormat::Rgba8UnormSrgb` berukuran $1920 \times 1080$ (16:9) atau $1080 \times 1920$ (9:16). Salin ke *staging buffer* dengan *padding* baris sesuai kelipatan `wgpu::COPY_BYTES_PER_ROW_ALIGNMENT` (256 byte), lalu pangkas *padding* sebelum dialirkan ke pipa.
2. **Offline Audio Mixing (`sim-render::audio`):** Selama *loop* render, seluruh `AudioEvent` dikumpulkan dan dicampur secara akurat per sampel (48 kHz stereo PCM) ke file sementara `audio_mix.wav` menggunakan `hound`. Pendekatan ini menjamin suara *clack/parry* 100% sinkron dengan *frame* benturan tanpa *drift*.
3. **Encoding FFmpeg:**
   * **Tahap Video Pipe:** `sim-render` menjalankan proses anak:
     ```bash
     ffmpeg -y -f rawvideo -pix_fmt rgba -s 1920x1080 -r 60 -i - \
            -i temp_audio_mix.wav \
            -c:v libx264 -preset slow -crf 17 -pix_fmt yuv420p \
            -c:a aac -b:a 192k -shortest output_seed_48209.mp4
     ```
   * Mode **9:16 Shorts** menggunakan kamera dinamis (*auto-framing* mengikuti *bounding box* peserta aktif dengan *smooth damping*) dan merender langsung pada resolusi `1080x1920`.

---

## 8. Antarmuka CLI Fase 1 (`sim-cli`)

Untuk mempercepat iterasi dan pengujian otomatis sebelum membangun UI Dioxus di Fase 2, `sim-cli` menyediakan 4 sub-perintah utama:

```bash
# 1. Mengekspor JSON Schema resmi ke docs/schemas/ untuk konsumsi AI
cargo run -p sim-cli -- schema --out docs/schemas

# 2. Memvalidasi blueprint arena + skrip Rhai senjata
cargo run -p sim-cli -- validate --match assets/arenas/colosseum_mvp.json

# 3. Menjalankan Headless Seed Hunter (uji 200 seed paralel, tampilkan 5 terbaik)
cargo run -p sim-cli -- hunt --match assets/arenas/colosseum_mvp.json --start-seed 1000 --seeds 200 --top 5

# 4. Merender seed pilihan ke MP4 60 FPS (format 16:9 atau 9:16)
cargo run -p sim-cli -- render --match assets/arenas/colosseum_mvp.json --seed 1042 --aspect 16:9 --out out/colosseum_1042.mp4
```

---

## 9. Roadmap Implementasi & Kriteria Penerimaan (*Acceptance Criteria*)

### Milestone 1 — Bootstrap Workspace & Determinisme Fisika (Hari 1–4)
* **Deliverable:** Struktur Cargo Workspace lengkap, `sim-core` dasar (`rapier2d`), pemuat JSON arena + prefab dinding & roda gigi, serta *hasher* state simulasi.
* **Kriteria Lulus:**
  * `cargo test -p sim-core` membuktikan eksekusi 3.600 *tick* (60 detik) pada *seed* yang sama di dua *thread* berbeda menghasilkan **hash posisi/rotasi bit-identik 100%**.
  * Zero *warning* pada `cargo clippy --workspace --all-targets`.

### Milestone 2 — Combat, Parry, & Rhai Sandbox (Hari 5–9)
* **Deliverable:** Implementasi *Weapon Collider*, mekanik *Parry* & *Hit*, *sandbox* `rhai` dengan *Host API*, serta 3 senjata MVP (`dragon_greatsword`, `holy_golden_blade`, `demon_katana`).
* **Kriteria Lulus:**
  * Uji unit *sandbox* memastikan skrip *infinite loop* (`loop {}`) terhenti aman oleh batas `max_operations` tanpa `panic!`.
  * Uji unit anti-`NaN` memastikan nilai rusak dari skrip diabaikan dengan aman.
  * `sim-cli schema` menghasilkan file `.json` valid di `docs/schemas/`.

### Milestone 3 — Headless Seed Hunter & Renderer Cel-Shaded (Hari 10–15)
* **Deliverable:** Runner paralel `rayon` + kalkulasi *Clutch Drama Score*, serta `sim-render` (`wgpu` + `lyon`) yang mampu mengekspor *frame* PNG tunggal bergaya *cel-shaded* (outline gelap, bayangan, debu, retakan lantai, teks `PARRY!`).
* **Kriteria Lulus:**
  * `sim-cli hunt --seeds 100` selesai dalam **$< 5\text{ detik}$** pada CPU desktop modern.
  * Inspeksi visual PNG memastikan koordinat Y tidak terbalik, *outline* tajam, dan tidak ada artefak *padding* tekstur GPU.

### Milestone 4 — Pipa Video FFmpeg 60 FPS & Audio Muxing (Hari 16–20)
* **Deliverable:** Integrasi pipa `rawvideo RGBA -> ffmpeg`, *offline audio mixer* WAV, dan dukungan kamera **16:9** serta **9:16**.
* **Kriteria Lulus:**
  * Video hasil `sim-cli render` tervalidasi otomatis lewat `ffprobe`:
    * `codec_name=h264`, `pix_fmt=yuv420p`
    * `r_frame_rate=60/1`
    * Resolusi tepat `1920x1080` (16:9) atau `1080x1920` (9:16)
    * Stream audio AAC aktif dan tersinkronisasi persis pada momen *parry/hit*.
  * Mampu menghasilkan 1 video penuh pertarungan 3 senjata di *Ancient Colosseum* siap unggah tanpa *frame drop*.

---

## 10. Kesiapan Transisi ke Fase 2 (`sim-studio` Dioxus Desktop)

Agar transisi ke aplikasi studio visual berjalan mulus tanpa *refactoring* besar, Fase 1 mengunci 3 batas arsitektur berikut:
1. `sim-core` **tidak pernah** mengakses filesystem secara implisit di dalam *step loop* (semua JSON dan sumber skrip `rhai` disuntikkan melalui `struct` / string memori).
2. `FrameSnapshot` di-derive dengan `Serialize` sehingga pada Fase 2 dapat dikirim langsung sebagai *flat payload* ke kanvas pratinjau Dioxus Desktop maupun diputar oleh *viewport* `sim-render`.
3. `SeedHunter` mendukung *callback* progres (`Fn(usize, usize)`) agar langsung tersambung ke *progress bar* dan *Seed Cards* pada panel bawah *Rust 2D Physics AI Studio*.