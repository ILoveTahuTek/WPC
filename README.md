# SIBI YOLO26-pose — Dari Pengumpulan Dataset sampai Model Juara (Ratchet Autoresearch di Kaggle T4x2)

Repositori ini mendokumentasikan **perjalanan lengkap** membangun model pengenalan
isyarat Bahasa Isyarat Indonesia (SIBI) berbasis **YOLO26m-pose**: dari pengumpulan
dan pembangunan dataset, rantai pretraining, krisis lingkungan pelatihan, migrasi ke
Kaggle, sampai 9 eksperimen ratchet otomatis yang menghasilkan model juara.

> **Model juara: pose mAP50 = 0.8944** (box mAP50 = 0.9098)
> Bobot: [`weights/yolo26m_pose_sibi_exp06b_kpt_gain_best.pt`](weights/yolo26m_pose_sibi_exp06b_kpt_gain_best.pt)
> (50,5 MB · sha256 `073ccf71…b3ea0` · lihat [`weights/MANIFEST.json`](weights/MANIFEST.json))

Versi visual dokumen ini (diagram alur data, pseudo-labeling, ratchet, grafik
eksperimen, dan cara kerja program inferensi) ada di
[`docs/penjelasan_proyek.html`](docs/penjelasan_proyek.html). Buka langsung di browser.

---

## Peta Perjalanan (ringkasan kronologis)

| Tahap | Peristiwa | Hasil |
|---|---|---|
| 1 | Pengumpulan 3 sumber dataset SIBI (Roboflow, Kaggle alvinbintang, Kaggle lemlitbang) lewat 4 jalur unduh | 9.953 gambar mentah |
| 2 | Konversi v2: dedup md5, leak-guard dHash, label keypoint MediaPipe | **7.210 gambar, 49 kelas, 7.627 objek** |
| 3 | Rantai pretraining: COCO-pose → hand-keypoints → SIBI v1 (26 kelas, 1.557 img) | pose mAP50 0.821 |
| 4 | Audit kelemahan v1 → pembangunan dataset v2 (4,6× lebih besar, kata + dua tangan) | baseline molab **0.8338** |
| 5 | Akun GPU pribadi kena restricted permanen → migrasi total ke Kaggle T4x2 | baseline Kaggle **0.8445** |
| 6 | Ratchet 9 eksperimen otomatis (KEEP/REVERT berbasis pose mAP50) | juara **exp06b 0.8944** |
| 7 | Finalisasi: bobot juara, artefak lengkap per eksperimen, panduan inferensi, README | repo ini |

Total perbaikan pose mAP50: **0.821 (v1) → 0.8944 (juara)** = **+0.0734 poin absolut**;
terhadap baseline Kaggle (0.8445) ratchet menambah **+0.0499**.

---

## Bab 1 — Masalah yang Diselesaikan

SIBI (Sistem Isyarat Bahasa Indonesia) mengekspresikan huruf dan kata lewat **bentuk
tangan**: 25 huruf alfabet (A–Z tanpa J, yang isyaratnya berupa gerakan dan bukan pose
statis) serta puluhan kata sehari-hari (Tolong, Maaf, Cinta, angka Satu–Sembilan, dan
lainnya). Karena pembeda antar-kelas terletak pada posisi jari dan telapak — bukan
sekadar "di mana tangan berada" — pendekatan deteksi bounding box saja tidak cukup.
Model harus menghasilkan **21 keypoint tangan** (kpt_shape `[21, 3]`, standar MediaPipe:
4 titik per jari + 1 pergelangan) agar aplikasi downstream dapat membedakan huruf yang
mirip secara bentuk box, misalnya "V" vs "U", atau "Satu" vs "Dua".

Karena itu dipilih **YOLO26m-pose** dari Ultralytics: satu jaringan sekaligus
mendeteksi tangan (box) dan meregresi 21 keypoint, cukup ringan untuk dijalankan
real-time di GPU kelas menengah (T4) dan terbukti kuat untuk transfer learning dari
pretraining hand-keypoints. Target metrik utama yang disepakati dari awal adalah
**pose mAP50 pada split validasi** — satu angka, mudah dibandingkan, tidak boleh
digantikan metrik proxy. Seluruh eksperimen diarahkan untuk menaikkan angka itu saja.

---

## Bab 2 — Pengumpulan dan Pembangunan Dataset (v2)

### 2.1 Tiga sumber data (empat jalur unduh)

Dataset berasal dari **tiga sumber publik**:

| # | Sumber asli | Isi | Lisensi di halaman sumber |
|---|---|---|---|
| 1 | [Roboflow `sibi-detection-nftzq/sibi-bieme` v2](https://universe.roboflow.com/sibi-detection-nftzq/sibi-bieme/dataset/2) | 49 kelas, bbox buatan manusia, split resmi train/valid/test | CC BY 4.0 |
| 2 | [Kaggle `alvinbintang/sibi-dataset`](https://www.kaggle.com/datasets/alvinbintang/sibi-dataset/data) | huruf A–Z, kelas dari nama folder | copyright-authors |
| 3 | [Kaggle `mlanangafkaar/datasets-lemlitbang-sibi-alphabets`](https://www.kaggle.com/datasets/mlanangafkaar/datasets-lemlitbang-sibi-alphabets) | huruf, versi RAW dan V02, diverifikasi LEMLITBANG SIBI | CC BY 4.0 |

Pipeline mengunduhnya lewat **empat jalur**, total **9.953 gambar**. Jalur kedua
adalah [`alfarizy29/combined-sibi-dataset`](https://www.kaggle.com/datasets/alfarizy29/combined-sibi-dataset),
yang menurut deskripsinya gabungan sumber 2 dan folder RAW sumber 3. Sumber 3 lalu
diunduh lagi secara utuh, sehingga isinya terhitung lebih dari sekali:

| Jalur unduh | Jumlah | Catatan |
|---|---|---|
| Roboflow `sibi-bieme` v2 | 5.831 | sumber 1 |
| Kaggle `combined-sibi` | 2.306 | sumber 2 + RAW sumber 3 |
| Kaggle lemlitbang RAW | 525 | sumber 3; foto full-body, duplikat byte-identik di dalam V02 |
| Kaggle lemlitbang V02 | 1.291 | sumber 3; foto HD full-body (2128×4608) |

Tumpang tindih inilah yang dibuang dedup md5 (−2.215, Bab 2.2). Semua jalur diunduh terprogram (Roboflow lewat endpoint `app.roboflow.com/ds/…`
karena portal universitas diblokir Cloudflare), lalu dilewatkan pipeline konversi
tunggal `scripts/convert_sibi_v2.py` (87,5 detik, 12 worker) yang menyeragamkan
semuanya ke format YOLO-pose.

### 2.2 Deduplikasi dan guard kebocoran (leak-guard)

Kualitas dataset lebih ditentukan oleh apa yang **dibuang** daripada apa yang
dimasukkan. Tiga gerbang penyaringan diterapkan berurutan:

1. **Dedup md5** — membuang duplikat **persis** (byte-identik): −2.215 gambar.
   Near-duplicate di dalam train sengaja **dipertahankan** (mereka adalah varian
   augmentasi alami yang memperkaya data), berbeda dari v1 yang membuang ~335 gambar
   unik karena aHash terlalu agresif.
2. **Leak-guard dHash** — membuang 18 gambar Kaggle yang hampir identik dengan
   val/test Roboflow (perceptual hash ≤ 8), agar model tidak "menghafal" soal ujian.
3. **Gerbang MediaPipe** — deteksi keypoint 4 tingkat percobaan untuk Roboflow
   (full-frame conf 0.4 → crop-bbox 0.25 → crop+upscale+CLAHE 0.25 → full 0.1) dan
   2 tingkat untuk Kaggle (full 0.4 → CLAHE 0.25), dengan gerbang geometri yang
   menyaring deteksi hantu (bayangan tangan, hull keluar frame, luas < 0,3%).

Hasil akhir yang resmi dan **dibekukan (FROZEN)**:

| Tahap | Jumlah |
|---|---|
| Ditemukan (3 sumber, 4 jalur unduh) | 9.953 |
| Duplikat md5 dibuang | −2.215 |
| Leak-guard dHash dibuang | −18 |
| MediaPipe berhasil | **7.210** |
| MediaPipe gagal (6,6%) | 510 |
| Gambar multi-tangan (2 objek) | 417 |
| Total objek berlabel | 7.627 |

### 2.3 Split yang bebas bocor

Split mengikuti split resmi Roboflow **verbatim** — tidak ada reshuffle:

- **train: 6.231 gambar** (Roboflow train 4.194 + combined 1.074 + lemlitbang 963)
- **valid: 650 gambar** (Roboflow valid 686 − 36 gagal deteksi)
- **test: 329 gambar** (Roboflow test 343 − 14 gagal; *held-out*, hanya disentuh di
  laporan final, tidak pernah dipakai untuk keputusan apa pun)

Audit source-stem membuktikan 0 kebocoran lintas-split pada data Roboflow (3.430
sumber unik). Varian augmentasi bawaan ekspor Roboflow yang berada di split yang sama
(2.401 sumber punya >1 varian) dianalisis dan dinyatakan aman — itu variasi dalam
split, bukan kebocoran antar-split.

### 2.4 Keputusan labeling penting

- **49 kelas** = 25 huruf + 24 kata (`Bodoh, Cinta, Delapan, Dua, Empat, Enam, Jahat,
  Kamu, Kasih, Lima, Maaf, Makan, Masuk, Minum, Nama, Rumah, Satu, Saya, Sembilan,
  Terima, Tidur, Tiga, Tolong, Tujuh`). Daftar persis ada di `docs/DATASET_V2.md`.
- **Dua tangan**: 417 gambar kata diberi label 2 objek (1 bbox per tangan, kelas sama).
  Kebijakan pencocokan bbox↔keypoint: box ketat (area < 0,2 frame) lewat gerbang
  IoU ≥ 0,2; box besar (gesture dua tangan) lewat gerbang CONTAINMENT ≥ 0,7 +
  union-IoU ≥ 0,25.
- **Bbox**: label Roboflow (buatan manusia) dipakai **verbatim**; bbox Kaggle dihitung
  dari hull 21 keypoint + padding 8%. Koordinat keypoint di-clamp ke [0,1]
  (perbaikan bug data korup era v1).
- **flip_idx = identitas** — keputusan yang kelak menentukan arah eksperimen. Label
  keypoint MediaPipe tidak punya urutan kiri/kanan yang konsisten dengan permutasi
  COCO-WholeHand yang dipakai v1; diverifikasi empiris (flip gambar → deteksi ulang →
  voting bijektif greedy, n=16, konsistensi 0,91) bahwa flip yang benar adalah
  **identitas**. Permutasi lama v1 justru merusak semantik keypoint saat augmentasi
  fliplr aktif.

### 2.5 Dari mana label pose berasal? — Pseudo-labeling MediaPipe

Pertanyaan yang sangat wajar: **tidak ada satu pun dari ketiga sumber yang
menyediakan label keypoint.** Kaggle hanya memberi gambar mentah — bahkan tanpa
file label sama sekali; kelasnya hanya tersirat pada nama folder. Roboflow memberi
label **deteksi objek biasa**: bounding box axis-aligned 4 koordinat buatan manusia
(format klasik YOLO detection — bukan OBB/oriented, bukan segmentation, dan jelas
bukan pose). Lalu bagaimana dataset ini bisa berformat YOLO26-pose dengan
`kpt_shape [21, 3]`?

Jawabannya tegas: **tidak ada label keypoint yang diturunkan dari sumber mana pun —
seluruh 21 keypoint dibuat sendiri oleh pipeline pseudo-labeling otomatis** di
[`scripts/convert_sibi_v2.py`](scripts/convert_sibi_v2.py) yang menjadikan
**MediaPipe HandLandmarker** sebagai "anotator mesin". MediaPipe sendiri pernah
dilatih pada jutaan gambar tangan beranotasi, jadi yang kita lakukan adalah meminjam
pengetahuan anotasi itu, membekukannya menjadi ground truth, lalu melatih YOLO26
untuk mereplikasinya dalam satu jaringan real-time. Ini pola *weak supervision /
pseudo-labeling* yang standar ketika anotasi keypoint manual (mahal dan butuh
keahlian) tidak tersedia.

Satu baris label hasil konversi memuat 68 field: `class cx cy w h` diikuti
21 × `(x, y, visibility)`. Ketiga komponen itu berasal dari jalur berbeda
per sumber:

| Komponen | Roboflow (5.831 img) | Kaggle (combined + lemlitbang) |
|---|---|---|
| Kelas | file label + `data.yaml` (49 kelas) | nama folder induk / pola nama file (`A (4).jpg`) — hanya huruf A–Z |
| Bbox | human-label, dipakai **verbatim** | dihitung mundur: hull 21 keypoint + padding 8% |
| 21 keypoint | MediaPipe, dipandu crop di sekitar bbox | MediaPipe full-frame |
| Objek per gambar | 1–2 (dua tangan utk kelas kata) | 1 (tangan pertama yang terdeteksi) |
| Split | mengikuti split resmi | train saja |

**Jalur Roboflow — bbox manusia memandu, MediaPipe mengisi keypoint.** Bbox
buatan manusia tetap menjadi ground truth box (dipakai verbatim untuk objek satu
tangan), dan sekaligus dipakai sebagai **pemandu deteksi**: MediaPipe dijalankan
bertingkat — full conf 0.4 → crop margin 30% di sekitar bbox conf 0.25 → crop yang
di-upscale ~480px + CLAHE conf 0.25 → full conf 0.1 untuk tangan terkatup. Saat
MediaPipe menemukan lebih dari satu tangan, tangan "yang benar" dipilih lewat
gerbang geometri terhadap bbox label: box ketat (area < 0,2 frame — satu tangan)
memakai **IoU ≥ 0.2**; box besar (gesture dua tangan) memakai **containment ≥ 0.7
+ union-IoU ≥ 0.25**. Deteksi hantu — hull menyentuh tepi frame atau luas < 0,3%
gambar — dibuang. Untuk gambar dua tangan, label multi-objek milik Roboflow
diringkas menjadi bbox terbesar sebagai pemandu, lalu label akhirnya ditulis ulang
menjadi 2 objek dengan bbox per tangan dari hull keypoint masing-masing.

**Jalur Kaggle — kelas dari nama folder, bbox lahir dari keypoint.** Dataset
Kaggle tidak punya anotasi apa pun, sehingga kelas diambil dari **nama folder
induk** (folder `A/` → kelas A) atau, sebagai fallback, pola nama file
(`A (4).jpg`). Konsekuensinya hanya huruf A–Z yang bisa dipetakan — kelas kata
semua berasal dari Roboflow — dan semua gambar Kaggle masuk split train. Tanpa
bbox untuk memandu, MediaPipe dijalankan full-frame (conf 0.4, sekali retry
CLAHE conf 0.25); bila tetap gagal, gambar dibuang. Urutannya di sini **terbalik**
dari jalur Roboflow: keypoint dulu, baru bbox dihitung dari hull 21 titik +
padding 8%.

**Gerbang kualitas: membuang lebih baik daripada melabeli salah.** Label hanya
lahir jika gambar lolos seluruh gerbang; 510 gambar (6,6%) yang tangan-nya tidak
berhasil terdeteksi pada seluruh percobaan **dibuang, bukan dilabeli paksa**.
Koordinat di-clamp ke [0,1], setiap file label diaudit otomatis (harus tepat
68 field, semua koordinat dalam rentang valid), dan sebagian hasil dirender
sebagai preview (bbox + 21 titik + tulang) untuk pemeriksaan visual. Urutan
kiri/kanan (flip_idx) pun tidak diasumsikan: diverifikasi empiris dengan membalik
gambar, mendeteksi ulang, lalu mem-voting pasangan titik (n=16, konsistensi
0,91) — hasilnya identitas, dan itulah yang kelak menjelaskan kenapa exp01
(fliplr) tidak memberi gain.

**Batasan yang diakui terbuka.** Konsekuensi pseudo-labeling: ground truth pose
pada split validasi juga buatan MediaPipe, sehingga **pose mAP50 mengukur
kesepakatan model dengan "gurunya" (MediaPipe), bukan dengan anotasi manusia** —
yang memang tidak tersedia untuk dataset ini. Sebaliknya box mAP50 (0.9098 pada
juara) diukur terhadap bbox Roboflow yang dipakai verbatim (human-label), dan
tetap tinggi. Karena aplikasi downstream memang mengonsumsi konvensi 21 titik
MediaPipe, kesepakatan dengan guru tersebut adalah proxy evaluasi yang tepat —
model yang kita inginkan pada dasarnya adalah "MediaPipe yang cepat dan satu
tahap". Catatan kejujuran terakhir: visibilitas per titik ditulis selalu `2`
(kehadiran tangan dijamin gerbang level-tangan, tetapi jari yang terkatup tetap
mendapat tebakan MediaPipe) — audit kualitas keypoint oleh manusia adalah
pekerjaan rumah yang sah untuk iterasi dataset berikutnya.

Protokol lengkap dibekukan di [`docs/DATASET_V2.md`](docs/DATASET_V2.md). Dataset
FROZEN ini menjadi landasan perbandingan yang adil antar semua eksperimen: satu-satunya
variabel yang boleh berubah adalah hyperparameter training.

---

## Bab 3 — Rantai Pretraining (Transfer Learning)

Model tidak dilatih dari nol. Rantainya:

1. **COCO-pose** (pretrained Ultralytics) → 2. **hand-keypoints** — fine-tune pada
   dataset tangan, hasil box mAP50 0.991 / pose 0.895 dalam 67,6 menit; bobotnya
   disimpan sebagai asuransi di
   [`weights/yolo26m_pose_handkp_best.pt`](weights/yolo26m_pose_handkp_best.pt) —
   3. **SIBI** — fine-tune terakhir pada dataset SIBI.

Era v1 (26 kelas, 1.557 gambar, 60 epoch) menghasilkan box mAP50 0.958 / pose mAP50
**0.821**. Angka 0.821 itulah titik berangkat yang memicu audit: kenapa rendah, dan
apa yang salah pada v1?

---

## Bab 4 — Audit v1 dan Bangun Dataset v2

Audit menemukan tiga akar masalah v1, dan masing-masing diperbaiki di v2:

1. **Volume data**: v1 hanya memakai 1.557 dari 9.953 sumber — dedup aHash terlalu
   agresif dan Roboflow tidak ikut masuk. v2: 7.210 gambar (4,6×).
2. **Cakupan kelas**: v1 hanya 26 huruf. v2 menambah kelas kata (49 kelas) — jauh
   lebih berguna untuk aplikasi nyata.
3. **flip_idx salah**: v1 memakai permutasi COCO-WholeHand untuk label berurutan
   MediaPipe, sehingga augmentasi fliplr secara diam-diam merusak semantik keypoint.
   v2 memakai flip_idx identitas yang terverifikasi empiris.

Dengan dataset v2 + trainer baru (`scripts/train_sibi_v2.py`), baseline dijalankan di
GPU pribadi (molab, RTX PRO 6000 Blackwell, batch 96, 30 epoch, 16 menit):
**pose mAP50 0.8338 / box 0.8814** (`experiments/results.jsonl`, tag
`exp00_baseline_v2`). Infrastruktur ratchet (driver, converter, program.md, GEPA arm)
juga disiapkan pada fase ini.

---

## Bab 5 — Krisis: Akun Restricted, Migrasi ke Kaggle

Di tengah pipeline retraining, akun GPU pribadi kena **restricted permanen** (HTTP
410) — seluruh lingkungan pelatihan hilang seketika. Kaggle dipilih sebagai
pengganti karena menyediakan GPU gratis, tetapi dengan kendala ketat:

- **Hanya satu notebook GPU boleh berjalan** per akun — melanggar berarti kuota
  terbakar atau run saling menendang.
- Kuota GPU mingguan terbatas (±28 jam saat itu, refresh mingguan).
- Disk lokal agent sempit (±395 MB bebas saat itu) — artefak besar tidak bisa
  diunduh sembarangan.

Konsekuensi desainnya (terdokumentasi di
[`docs/SPEC_RATCHET_KAGGLE.md`](docs/SPEC_RATCHET_KAGGLE.md) dan
[`docs/HANDOFF_2026-10-25.md`](docs/HANDOFF_2026-10-25.md)):

1. **Semua training berjalan server-side** sebagai kernel Kaggle T4×2 (script,
   internet aktif, DDP 2 GPU). Lokal hanya menjalankan langkah diskrit yang
   **idempoten**: `push` (kirim kernel) dan `record` (tarik hasil + verdict).
   Proses background lokal terbukti mati antar-sesi, jadi tidak ada yang bergantung
   pada daemon lokal.
2. **Guard satu-notebook** (`ensure_gpu_free`): setiap push dicek dulu — jika masih
   ada kernel RUNNING/QUEUED, push ditolak. Aturan keras user dijamin sistem.
3. **Konversi dataset hanya sekali** di kernel baseline; setiap kernel eksperimen
   me-mount output baseline (`kernel_sources`), menghemat ±25 menit konversi per
   eksperimen dan menjamin **byte-identik** dataset antar eksperimen.
4. **Rantai fallback anti-OOM** dalam satu kernel: m-pose b16 DDP → s-pose b16 DDP →
   m-pose b8 1-GPU → s-pose b8 1-GPU. Attempt pertama yang sukses menjadi winner.
5. **Penarikan output per-file** via kagglesdk (hemat disk), dengan fallback CLI.
6. **Semua keputusan dan artefak di-commit** ke repo ini — satu-satunya sumber
   kebenaran yang selamat dari reset container (yang benar-benar terjadi berkali-kali
   selama proses).

---

## Bab 6 — Metode Ratchet

Pola "ratchet" ala autoresearch (gigi yang hanya bergerak maju):

1. Ada **config juara** saat ini (mulai dari baseline).
2. Eksperimen baru = config juara + **satu delta saja** (satu hipotesis, satu
   perubahan) — sehingga naik/turun metrik bisa diatribusikan bersih ke delta itu.
3. Latih dengan budget tetap, evaluasi **pose mAP50** di split validasi yang sama,
   seed 42, deterministik.
4. Verdict otomatis: **KEEP** hanya jika baru > best + **0.002 (EPS)** — di bawah
   ambang itu dianggap noise dan config juara **tidak berubah (REVERT)**.
5. Gigi maju: config juara baru menjadi dasar eksperimen berikutnya (seluruh delta
   KEEP diwariskan penuh).
6. Semua tercatat di `experiments/results_kaggle.jsonl` (terstruktur) dan
   `experiments/ratchet_journal.md` (naratif audit berbahasa Indonesia), plus satu
   commit per keputusan (`KEEP <tag>: 0.xxxx` / `REVERT <tag>`).

Aturan antisipasi dari awal (dari `program.md`): dataset tidak boleh diubah, test
split tidak boleh disentuh untuk seleksi, delta < 0.002 = noise, dan GPU molab yang
hilang digantikan kernel Kaggle dengan guard.

---

## Bab 7 — Baseline Kaggle (exp00) dan Sembilan Eksperimen Ratchet

### 7.1 Baseline: `exp00_kaggle_m_b16` — pose mAP50 0.8445

Kernel baseline `sibi-yolo26-pose-t4x2` mengerjakan dua hal dalam satu run: (a)
konversi keempat jalur unduh menjadi dataset v2 di `/kaggle/working/sibi_v2_49cls/` (±25
menit), dan (b) melatih yolo26m-pose 30 epoch dengan rantai fallback anti-OOM.
Attempt m-pose batch-16 DDP langsung sukses (tidak perlu fallback): **pose mAP50
0.8445 / box 0.8912** dalam 88,2 menit pada 2× Tesla T4, torch 2.11.0+cu128,
ultralytics 8.4.188. Angka ini sekaligus memvalidasi bahwa migrasi Kaggle setara —
bahkan lebih baik +0.0107 — dibanding baseline molab (0.8338), membuktikan dataset
v2 deterministik dan seed 42 bekerja lintas lingkungan.

Selama fase ini terjadi dua insiden yang membentuk disiplin operasional: run v3
di-cancel eksternal tanpa output (dipulihkan dengan re-push identik sebagai v4 —
output 0 file = cancel, bukan bug script), dan CLI Kaggle ternyata hanya mengunggah
`code_file` sehingga config eksperimen harus **di-embed ke dalam script** via marker.

### 7.2 Delapan eksperimen ratchet, satu per satu

| # | Tag | Delta (satu hipotesis) | pose mAP50 | box mAP50 | Durasi | Verdict |
|---|---|---|---|---|---|---|
| 1 | exp01_aug_flip | fliplr 0.5 (kini legal dengan flip_idx identitas) | 0.8445 | 0.8912 | 89,1 mnt | REVERT |
| 2 | exp02_aug_low | degrees 8, translate 0.15, scale 0.6 | 0.8458 | 0.8923 | 93,4 mnt | REVERT |
| 3 | exp03_mosaic_low | mosaic 1.0→0.3, close_mosaic 10 | **0.8553** | 0.8975 | 92,3 mnt | **KEEP** |
| 4 | exp04_imgsz800 | imgsz 800 (batch turun ke 8 utk muat T4 16GB) | 0.8508 | 0.8894 | 156,0 mnt | REVERT |
| 5 | exp05_lr_cos | lr0 0.004 + cos_lr | **0.8578** | 0.8983 | 91,4 mnt | **KEEP** |
| 6 | exp06_kpt_gain | pose gain 16 + `kpt` gain 3 | — | — | — | GAGAL |
| 7 | exp10_epochs60 | budget 30→60 epoch (cek underfit) | **0.8888** | 0.9136 | 169,5 mnt | **KEEP** |
| 8 | exp06b_kpt_gain | pose gain 16 + **kobj** gain 3 (fix exp06) + warisan exp05+exp10 | **0.8944** | 0.9098 | 176,0 mnt | **KEEP — JUARA** |

**exp01 — flip legal tapi tidak menambah apa-apa (REVERT, 0.8445).** Setelah flip_idx
diperbaiki menjadi identitas, fliplr 0.5 akhirnya boleh diuji. Hasilnya persis sama
dengan baseline (0.8445/0.8912) — tidak merugikan, tapi juga tidak menaikkan. Hipotesis
yang masuk akal: dataset sudah mengandung varian tangan kiri/kanan secara alami
(lemlitbang full-body memotret orang berbeda), jadi flip sintetis tidak menambah
informasi baru. Disiplin ratchet: tidak naik ≥ EPS → config juara tidak berubah.

**exp02 — augmentasi geometri ringan, di bawah ambang (REVERT, 0.8458).** Rotasi ±8°,
translate 0.15, scale 0.6 naik +0.0013 — arah benar tapi di bawah EPS 0.002 sehingga
dianggap noise. Pelajaran pentingnya: gesture SIBI dieksekusi dengan presisi tinggi di
depan kamera; distorsi geometri justru berisiko menggeser bentuk jari yang justru
menjadi pembeda kelas.

**exp03 — mosaic rendah, lompatan pertama (KEEP, 0.8553, +0.0108).** Mosaic default
Ultralytics (1.0) menempelkan 4 gambar jadi satu — masuk akal untuk deteksi objek
umum, tapi destruktif untuk gesture: tangan terpotong dan skala tangan berubah liar.
Menurunkan mosaic ke 0.3 (dan mematikannya di 10 epoch terakhir via close_mosaic)
memberi lompatan terbesar fase awal. Ini mengonfirmasi intuisi dari `program.md`:
"tangan di tengah frame; mosaic bisa terlalu agresif".

**exp04 — resolusi lebih besar tidak membantu di sini (REVERT, 0.8508).** Untuk
memuat imgsz 800 di T4 16GB, batch harus turun 16→8 (adaptasi dicatat jujur di
journal). Hasilnya justru turun ke 0.8508. Penjelasan paling masuk akal: informasi
yang hilang oleh penurunan batch (gradien lebih berisik) lebih besar daripada
tambahan detail dari resolusi +60%; plus dataset sudah di-resize ≤ 1024px sehingga
tangan tidak benar-benar kecil di mayoritas sumber.

**exp05 — learning rate lebih rendah + cosine schedule (KEEP, 0.8578).** lr0 turun
0.01→0.004 dengan cos_lr memberi +0.0025 di atas exp03. Fine-tune halus memang lebih
cocok untuk model yang sudah dekat konvergensi dari pretraining hand-keypoints.

**exp06 — gagal total karena satu nama argumen (ERROR).** Delta mengirim `kpt: 3.0`
— argumen itu **tidak ada** di ultralytics 8.4.188; script mati di validasi config
(SyntaxError `'kpt' is not a valid YOLO argument`) sebelum satu epoch pun jalan.
Kernel menyisakan 4 varian config fallback (m_b8_1gpu, s_b16, s_b8_1gpu) dan lognya —
semua diarsipkan di `experiments/kaggle/exp06_kpt_gain/`. Ini bukan sia-sia: error
eksplisit itulah yang mengarahkan perbaikan.

**exp10 — budget 60 epoch, underfit terkonfirmasi (KEEP, 0.8888).** Dengan warisan
mosaic-rendah + lr-cosine, menggandakan budget 30→60 epoch melompatkan pose mAP50 ke
0.8888 (+0.0310, lompatan terbesar sepanjang ratchet) dan box mAP50 ke 0.9136.
Kesimpulannya jelas: baseline 30 epoch masih underfit.

**exp06b — perbaikan exp06 + gabungan semua temuan = JUARA (0.8944).** Nama argumen
yang benar ternyata `kobj` (keypoint objectness loss gain) — dipasang 3.0 bersama
pose gain 16.0 (bobot loss keypoint diperkuat agar model lebih peduli akurasi
keypoint daripada box), di atas warisan penuh: mosaic 0.3 + close_mosaic 10 + lr0
0.004 + cos_lr + 60 epoch. Hasil: **pose mAP50 0.8944 / box 0.9098** dalam 176 menit.

### 7.3 Insiden di tengah jalan (jujur dan tercatat)

- **Bug silsilah config** — jalur `record` menulis config dari default pemanggil,
  bukan dari SUMMARY.json kernel, sehingga delta KEEP (mis. mosaic 0.3 exp03) bisa
  hilang dari config juara. Ditangkap sebelum exp05 jalan; diperbaiki: config
  otoritatif kini selalu dari SUMMARY.json kernel, dan pewarisan config membawa
  SEMUA delta KEEP (commit `48fea55`).
- **Container lokal reset berkali-kali** — justru memvalidasi desain crash-safe:
  karena training server-side dan langkah lokal idempoten, reset tidak merusak
  apa pun selain waktu.
- **Push duplikat exp05** — sesi lanjutan yang tidak tahu chain sudah selesai
  (worklog lokal terhapus bersama container) terlanjur me-push kernel exp05 v2.
  Kernel dibiarkan selesai, hasilnya **tidak** dicatat ke ledger (aturan 1 baris per
  tag). Efek sampingnya permanen: listing output exp05 di Kaggle kini kosong karena
  ditimpa versi v2 — semua artefak exp05 di repo ini dipulihkan by-name via
  endpoint unduh per-file. Pelajarannya tercatat di journal: *sinkronkan `git fetch`
  + baca ledger sebelum push apa pun*.

---

## Bab 8 — Model Juara: `exp06b_kpt_gain`

**Bobot**: [`weights/yolo26m_pose_sibi_exp06b_kpt_gain_best.pt`](weights/yolo26m_pose_sibi_exp06b_kpt_gain_best.pt)
(50.532.034 byte, sha256 `073ccf71e94bb89425519a746dc0e22a1a04dd826b65c4bb94afa753b0ab3ea0`)

Config lengkap (juga tersimpan sebagai [`configs/current_best_kaggle.yaml`](configs/current_best_kaggle.yaml)):

```yaml
name: exp06b_kpt_gain
epochs: 60
imgsz: 640
batch: 16        # DDP 2x Tesla T4 (device 0,1)
mosaic: 0.3
close_mosaic: 10
lr0: 0.004
cos_lr: true
pose: 16.0       # bobot loss keypoint
kobj: 3.0        # keypoint objectness gain
patience: 30
cache: ram
workers: 4
seed: 42
```

Metrik pada validasi (650 gambar, 49 kelas): **pose mAP50 0.8944**, box mAP50
0.9098. Untuk konteks: versi v1 (26 kelas, 1.557 gambar) berhenti di 0.821 — model
ini +0.0734 lebih baik sekaligus menangani hampir dua kali lipat jumlah kelas dan
4,6× lebih banyak data.

Semua bobot penting tersimpan di `weights/` dengan manifest sha256
(`weights/MANIFEST.json`): handkp baseline (asuransi), baseline Kaggle exp00
(`yolo26m_pose_sibi_t4x2_m_b16_best.pt`), exp03 (best menengah), dan juara exp06b.
Setiap folder eksperimen juga menyimpan salinan bobotnya sendiri — lihat Bab 9.

---

## Bab 9 — Isi Repositori (semua artefak eksperimen, tanpa terkecuali)

Setiap folder di `experiments/kaggle/<tag>/` memuat **seluruh isi output kernel
Kaggle** untuk eksperimen tersebut (51 file standar; exp06 versi error 11 file):

```
experiments/kaggle/<tag>/
├── SUMMARY.json                    # metrik resmi: pose/box mAP50, config, GPU, durasi
├── best_<winner>.pt                # salinan bobot terbaik (persis output kernel)
├── cfg_<winner>.yaml               # config training yang dipakai
├── data_exp.yaml                   # config dataset (path di-patch utk mount read-only)
├── train_<winner>.log              # log pelatihan penuh (±3 MB per eksperimen)
├── train_sibi_v2.py                # snapshot trainer yang benar-benar jalan di kernel
├── weights/yolo26n.pt              # backbone pretrained yang diunduh kernel
├── runs/pose/<winner>_val/         # EVALUASI TERPISAH:
│   ├── BoxF1/PR/P/R_curve.png      #   kurva box
│   ├── PoseF1/PR/P/R_curve.png     #   kurva pose
│   ├── confusion_matrix{,_normalized}.png
│   └── val_batch{0,1,2}_{labels,pred}.jpg   # ground truth vs prediksi
└── runs_v2/<winner>/               # DIREKTORI TRAINING:
    ├── args.yaml                   # argumen Ultralytics final
    ├── results.csv                 # metrik per-epoch (30/60 baris)
    ├── results.png                 # kurva training antar-epoch
    ├── labels.jpg                  # distribusi label
    ├── train_batch{0,1,2}.jpg      # snapshot batch awal (augmentasi aktif)
    ├── train_batch7800..2.jpg      # snapshot akhir (close_mosaic sudah mati)*
    ├── val_batch{0,1,2}_{labels,pred}.jpg
    └── weights/{best,last}.pt      # bobot terbaik & epoch terakhir
```

\* exp10 (60 epoch, dua kali lipat iterasi) menghasilkan snapshot akhir dengan
penomoran berbeda (`train_batch19500..2.jpg`).

Status kelengkapan diverifikasi programatik terhadap listing output kernel Kaggle
(`scripts/verify_kernel_outputs.py`): **9/9 folder LENGKAP**. Dua pengecualian yang
sengaja tidak diunduh dari kernel exp00 (bukan hasil eksperimen):
`sibi_v2_49cls/` (salinan dataset 14.427 file — dataset tersedia sebagai input
kernel via mount, lihat `docs/DATASET_V2.md`) dan `WPC/.git/*` (snapshot repo di
working dir kernel).

Struktur penuh:

```
WPC/
├── README.md                       # dokumen ini
├── CONTEXT.md                      # glosarium istilah (isyarat, label stabil, tahan, ucapan)
├── program.md                      # program riset & antrian proposal ratchet
├── .claude/skills/kaggle-schematics/ # skill Claude Code: gambar skema di Kaggle T4x2 (Bab 13)
├── configs/
│   └── current_best_kaggle.yaml    # config juara (exp06b)
├── weights/
│   ├── CHAMPION.txt                # pointer bobot juara aktif
│   ├── MANIFEST.json               # sha256 & ukuran semua bobot eksperimen
│   └── yolo26m_pose_*.pt           # handkp, exp00, exp03, exp06b (juara)
├── experiments/
│   ├── kaggle/<tag>/               # ARTEFAK LENGKAP 9 eksperimen (lihat di atas)
│   ├── results_kaggle.jsonl        # ledger terstruktur (1 baris per eksperimen)
│   ├── results.jsonl               # ledger era molab (baseline 0.8338)
│   └── ratchet_journal.md          # journal keputusan KEEP/REVERT (audit)
├── scripts/
│   ├── inference_sibi.py           # INFERENSI siap pakai (Bab 10)
│   ├── kaggle_ratchet_driver.py    # driver push/record ratchet
│   ├── kaggle_exp_script_template.py # template kernel eksperimen
│   ├── train_sibi_v2.py            # trainer (dipakai kernel Kaggle)
│   ├── convert_sibi_v2.py          # konversi dataset v2 (dibekukan)
│   ├── verify_kernel_outputs.py    # verifikasi kelengkapan artefak vs Kaggle
│   └── ...                         # orkestrator, finalizer, smoke test
├── kaggle/                         # kernel baseline (konversi + train fallback chain)
├── kaggle_exp/                     # arsip metadata kernel eksperimen
└── docs/
    ├── penjelasan_proyek.html      # penjelasan visual kronologis (satu file, buka di browser)
    ├── INFERENCE.md                # panduan inferensi lengkap + scrcpy + FAQ
    ├── SPEC_RATCHET_KAGGLE.md      # spesifikasi metode ratchet
    ├── DATASET_V2.md               # protokol dataset (dibekukan)
    └── HANDOFF_2026-10-25.md       # serah terima sesi migrasi Kaggle
```

---

## Bab 10 — Cara Inferensi

### 10.1 Instalasi

```bash
pip install ultralytics opencv-python
```

### 10.2 Pemakaian cepat

Bobot juara otomatis terpilih lewat `weights/CHAMPION.txt`:

```bash
# satu foto
python scripts/inference_sibi.py --source foto.jpg

# folder foto + visual + JSON terstruktur
python scripts/inference_sibi.py --source data/uji/ --save-dir hasil/ --json hasil/prediksi.json

# video file
python scripts/inference_sibi.py --source isyarat.mp4

# webcam langsung (Ctrl-C untuk berhenti)
python scripts/inference_sibi.py --source 0

# kustomisasi
python scripts/inference_sibi.py --source foto.jpg \
    --weights weights/yolo26m_pose_sibi_exp06b_kpt_gain_best.pt \
    --conf 0.4 --imgsz 640 --no-kpt

# stream + suara: isyarat ditahan 2 detik lalu diucapkan sekali (pocket-tts di CPU)
python scripts/inference_sibi.py --source 0 --device cuda:0 --show --tts
```

Untuk real-time pakai GPU (`--device cuda:0`) dengan torch build CUDA. Di laptop
pengembang (i7-11370H + RTX 3070) model butuh 267 ms per frame di CPU dan ±18 ms di
GPU. Aturan tahan dan pilihan suara `--tts` dijelaskan di
[`docs/INFERENCE.md`](docs/INFERENCE.md); istilahnya di [`CONTEXT.md`](CONTEXT.md).

Output: media beranotasi (box + 21 keypoint + label SIBI + confidence) di
`--save-dir`, dan dengan `--json` daftar deteksi per frame (kelas, confidence, box
`[x1 y1 x2 y2]`, `keypoints_xy` 21 titik) siap dipakai aplikasi downstream.
Deteksi keypoint inilah nilai utama model ini: pembeda antar-huruf SIBI adalah
geometri jari, sehingga downstream bisa menghitung sudut antar-ruas atau jarak
ujung jari ke telapak untuk klasifikasi halus lebih lanjut.

### 10.3 Sumber dari HP Android via scrcpy

`--source` menerima device v4l2 dan URL stream, jadi kamera HP (kualitas umumnya
jauh di atas webcam) bisa dipakai real-time via
[scrcpy](https://github.com/Genymobile/scrcpy) **tanpa mengubah skrip**:

```bash
# 1) sekali di Linux: kamera virtual
sudo apt install v4l2loopback-dkms
sudo modprobe v4l2loopback devices=1 video_nr=0 max_width=1920 max_height=1920

# 2) scrcpy kirim kamera HP -> /dev/video0 (Android 12+, USB debugging aktif)
scrcpy --video-source=camera --camera-size=1280x720 --camera-fps=30 \
       --no-window --no-audio --no-playback --v4l2-sink=/dev/video0

# 3) inferensi real-time
python scripts/inference_sibi.py --source /dev/video0 --skip 2
```

Tanpa Linux/v4l2? **Jalur 2**: rekam dulu (`scrcpy --record=sibi.mp4
--video-source=camera …`) lalu proses filenya; **Jalur 3**: aplikasi kamera IP
(IP Webcam/DroidCam) → `--source http://IP_HP:8080/video`. Detail tiga jalur +
performa + troubleshooting: [`docs/INFERENCE.md`](docs/INFERENCE.md).

---

## Bab 11 — Cara Reproduce

1. **Baseline**: push kernel dari folder `kaggle/` ke Kaggle (GPU T4 ×2, internet
   aktif). Output = dataset v2 terkonversi + run baseline + bobot.
2. **Eksperimen ratchet**:
   ```bash
   export KAGGLE_API_TOKEN=<token baru Anda>
   python scripts/kaggle_ratchet_driver.py push exp01_aug_flip   # antrikan
   python scripts/kaggle_ratchet_driver.py record exp01_aug_flip # verdict KEEP/REVERT
   ```
   Guard satu-notebook otomatis menolak push saat masih ada kernel berjalan.
3. **Verifikasi artefak**: `python scripts/verify_kernel_outputs.py` membandingkan
   isi repo vs listing output kernel Kaggle.
4. **Inferensi**: Bab 10 di atas.

Prinsip operasional yang wajib dipertahankan: maksimal 1 notebook GPU; dataset
FROZEN; satu eksperimen = satu delta; EPS 0.002; semua keputusan di-commit.

---

## Bab 12 — Keamanan

Selama penyelesaian proyek, token Kaggle (KGAT) dan PAT GitHub pernah terpapar di
percakapan/riwayat git. **Keduanya wajib di-revoke** setelah seluruh pekerjaan
selesai: Kaggle → Settings → API → *Expire Token*; GitHub → Settings → Developer
settings → Personal access tokens → *Revoke*. Ganti token baru hanya via environment
variable (`KAGGLE_API_TOKEN`) — tidak pernah ditulis ke file yang di-commit.

---

## Bab 13 — Skill Gambar Skema di Kaggle T4×2

Figur laporan (alur data, arsitektur, block diagram) bisa dibuat oleh Claude Code
lewat skill proyek [`.claude/skills/kaggle-schematics/`](.claude/skills/kaggle-schematics/SKILL.md).
Skill ini diadaptasi dari `scientific-schematics` milik K-Dense (MIT), tetapi tidak
memakai API berbayar. Gambar dibuat oleh **Qwen-Image-2.1 (NF4)** di GPU Kaggle milik
sendiri, satu pipeline per T4 sehingga dua gambar dikerjakan paralel. Jalur muat NF4
mengikuti notebook validasi Qwen-Image-2.1 2×T4 (FP16 murni tidak muat di satu T4).

```bash
export KAGGLE_API_TOKEN=<token Kaggle milikmu>
python .claude/skills/kaggle-schematics/scripts/run_kaggle.py \
    .claude/skills/kaggle-schematics/assets/example_jobs.json -o figures/contoh
```

Skrip memvalidasi `jobs.json`, menolak push bila masih ada kernel GPU lain yang
berjalan (aturan satu notebook), menunggu kernel selesai, lalu mengunduh PNG dan
`manifest.json` (seed, GPU, durasi, peak VRAM). Claude kemudian membaca setiap gambar
dan mengecek label satu per satu, maksimal dua putaran. Model berlisensi Qwen
Research License: boleh untuk riset dan TA, bukan untuk komersial.

---

## Referensi Dokumen

- [`docs/penjelasan_proyek.html`](docs/penjelasan_proyek.html) — penjelasan visual
  kronologis seluruh projek
- [`docs/DATASET_V2.md`](docs/DATASET_V2.md) — protokol dataset lengkap (angka resmi,
  gerbang dedup/leak-guard, kebijakan bbox & flip_idx)
- [`docs/SPEC_RATCHET_KAGGLE.md`](docs/SPEC_RATCHET_KAGGLE.md) — spesifikasi metode
  ratchet-on-Kaggle (problem statement, keputusan implementasi, kriteria uji)
- [`docs/HANDOFF_2026-10-25.md`](docs/HANDOFF_2026-10-25.md) — kronologi migrasi
  Kaggle + gotcha environment
- [`docs/INFERENCE.md`](docs/INFERENCE.md) — panduan inferensi lengkap
- [`experiments/ratchet_journal.md`](experiments/ratchet_journal.md) — journal audit
  keputusan ratchet
- [`experiments/results_kaggle.jsonl`](experiments/results_kaggle.jsonl) — ledger
  terstruktur 9 eksperimen
- [`weights/MANIFEST.json`](weights/MANIFEST.json) — sha256 semua bobot eksperimen
