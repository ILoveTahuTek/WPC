# SIBI YOLO26-pose — Ratchet Autoresearch (Kaggle T4x2)

Model pengenalan isyarat bahasa isyarat Indonesia (SIBI, satu tangan,
49 kelas) berbasis **YOLO26m-pose** (box + 21 keypoint tangan), dilatih
dan dioptimalkan otomatis lewat pola *ratchet* di Kaggle T4x2.

**Juara saat ini: pose mAP50 = 0.8944 — `exp06b_kpt_gain`**
Bobot: [`weights/yolo26m_pose_sibi_exp06b_kpt_gain_best.pt`](weights/yolo26m_pose_sibi_exp06b_kpt_gain_best.pt)

## Ringkasan

- **Masalah**: akun sandbox GPU pribadi kena restricted permanen di tengah
  pipeline retraining; kuota GPU Kaggle terbatas (maks 1 notebook GPU aktif).
- **Solusi**: siklus eksperimen penuh dipindah ke kernel Kaggle T4x2 dengan
  driver ratchet lokal: guard 1-notebook, konfigurasi baseline + satu delta
  per eksperimen, verdict otomatis KEEP (delta > best + 0.002) / REVERT,
  semua hasil dicatat terstruktur dan di-commit ke repo ini.
- **Hasil**: 9 eksperimen dieksekusi; baseline 0.8445 → juara **0.8944**.

## Skorboard Eksperimen

| Eksperimen | Delta | pose mAP50 | box mAP50 | Durasi | Verdict | Kernel |
|---|---|---|---|---|---|---|
| exp00_kaggle_m_b16 | baseline Kaggle T4x2: konversi v2 + train 30ep (pembanding molab 0.8338) | 0.8445 | 0.8912 | 88 mnt | KEEP | sibi-yolo26-pose-t4x2 |
| exp01_aug_flip | fliplr 0.5 dgn flip_idx identitas (terverifikasi) | 0.8445 | 0.8912 | - | REVERT | rezal69/sibi-exp01-aug-flip |
| exp02_aug_low | aug ringan: degrees 8, translate 0.15, scale 0.6 | 0.8458 | 0.8923 | - | REVERT | rezal69/sibi-exp02-aug-low |
| exp03_mosaic_low | mosaic 1.0 -> 0.3 + close_mosaic 10 | 0.8553 | 0.8975 | - | KEEP | rezal69/sibi-exp03-mosaic-low |
| exp04_imgsz800 | imgsz 800 (batch 8 utk T4 16GB — adaptasi dicatat) | 0.8508 | 0.8894 | - | REVERT | rezal69/sibi-exp04-imgsz800 |
| exp05_lr_cos | lr0 0.004 + cos_lr (fine-tune stabil) | 0.8578 | 0.8983 | - | KEEP | rezal69/sibi-exp05-lr-cos |
| exp06_kpt_gain | pose gain 16, kpt gain 3 (target pose mAP50) | GAGAL | - | - | REVERT | rezal69/sibi-exp06-kpt-gain |
| exp10_epochs60 | budget ganda 60 epoch (cek underfit) | 0.8888 | 0.9136 | - | KEEP | rezal69/sibi-exp10-epochs60 |
| exp06b_kpt_gain | pose gain 16, kobj gain 3 (FIX exp06: kpt bukan arg valid di ultralytics 8.4.188 — yang benar kobj) | 0.8944 | 0.9098 | - | KEEP | rezal69/sibi-exp06b-kpt-gain |

Konfigurasi juara (`configs/current_best_kaggle.yaml`):

```yaml
name: exp06b_kpt_gain
epochs: 60
imgsz: 640
patience: 30
cache: ram
workers: 4
seed: 42
mosaic: 0.3
close_mosaic: 10
lr0: 0.004
cos_lr: true
pose: 16.0
kobj: 3.0
batch: 16
```

## Struktur Repo

```
WPC/
├── README.md                 # dokumen ini
├── configs/                   # config baseline & juara
│   └── current_best_kaggle.yaml
├── weights/                   # bobot juara + manifest
│   ├── CHAMPION.txt           # nama file bobot juara aktif
│   ├── MANIFEST.json          # sha256 & ukuran best.pt tiap eksperimen
│   └── yolo26m_pose_sibi_*_best.pt
├── experiments/
│   ├── kaggle/<tag>/          # ARTEFAK LENGKAP per eksperimen:
│   │   ├── SUMMARY.json       #   metrik ringkas
│   │   ├── cfg_<winner>.yaml  #   config training
│   │   ├── train_<winner>.log #   log pelatihan
│   │   ├── data_exp.yaml      #   config dataset (patched)
│   │   ├── runs/pose/<winner>_val/   # EVAL: kurva PR/F1/P/R, confusion
│   │   │   │                          #      matrix, val batch label vs pred
│   │   └── runs_v2/<winner>/          # RUNS: args.yaml, results.csv,
│   │       │                          #      results.png, train batch,
│   │       └── weights/best.pt         #      bobot terbaik eksperimen
│   ├── results_kaggle.jsonl   # catatan terstruktur semua eksperimen
│   └── ratchet_journal.md     # journal keputusan KEEP/REVERT (audit)
├── scripts/
│   ├── inference_sibi.py      # INFERENSI siap pakai (lihat bawah)
│   ├── kaggle_ratchet_driver.py     # driver push/record ratchet
│   ├── kaggle_exp_script_template.py # template kernel eksperimen
│   ├── train_sibi_v2.py       # trainer (dipakai kernel Kaggle)
│   ├── convert_sibi_v2.py     # konversi dataset (dibekukan)
│   ├── finalize_chain.py      # finalizer artefak+README (audit)
│   └── orchestrator_today.py  # orkestrator antrean (audit)
└── docs/
    ├── INFERENCE.md            # panduan inferensi LENGKAP: scrcpy, RTSP,
    │                           #   performa, integrasi downstream, FAQ
    ├── SPEC_RATCHET_KAGGLE.md # spesifikasi metode ratchet
    ├── DATASET_V2.md          # protokol dataset (dibekukan)
    └── HANDOFF_2026-10-25.md  # serah terima sesi sebelumnya
```

> Catatan: `last.pt` dan salinan `best_<winner>.pt` di root output kernel
> sengaja tidak dimasukkan agar repo tetap ringan; keduanya tetap bisa
> diunduh dari output kernel Kaggle masing-masing.

## Dataset

SIBI v2 — 3 sumber digabung, dedup md5 + leak-guard dHash, split tetap:
**7.210 gambar, 49 kelas** (train/val/test = 6.231/650/329). Protokol
konversi dibekukan di [docs/DATASET_V2.md](docs/DATASET_V2.md) agar
perbandingan antar eksperimen adil. Dataset hasil konversi hidup di output
kernel baseline dan di-mount oleh setiap kernel eksperimen (tanpa
konversi ulang, hemat ±25 menit per eksperimen).

## Metode

Lihat [docs/SPEC_RATCHET_KAGGLE.md](docs/SPEC_RATCHET_KAGGLE.md). Inti:

1. Baseline: yolo26m-pose, 30 epoch, batch 16 DDP 2×T4, seed 42.
2. Rantai fallback anti-OOM dalam 1 kernel: m-pose b16 DDP → s-pose b16
   DDP → m-pose b8 1GPU → s-pose b8 1GPU.
3. Tiap eksperimen = config juara + SATU delta (mosaic, lr, loss-gain,
   epoch budget, ...).
4. KEEP hanya jika pose mAP50 baru > best + 0.002 (EPS); selain itu REVERT
   dan config juara tidak berubah.
5. Semua keputusan tercatat di `experiments/ratchet_journal.md` +
   `experiments/results_kaggle.jsonl` (idempoten, bisa diaudit).

## Cara Inferensi

### Instalasi

```bash
pip install ultralytics opencv-python
```

### Contoh Pemakaian

```bash
# 1 foto (bobot juara otomatis dipilih lewat weights/CHAMPION.txt)
python scripts/inference_sibi.py --source foto.jpg

# folder foto + simpan hasil visual + JSON terstruktur
python scripts/inference_sibi.py --source data/uji/ \
    --save-dir hasil/ --json hasil/prediksi.json

# video file
python scripts/inference_sibi.py --source isyarat.mp4

# webcam langsung (Ctrl-C berhenti)
python scripts/inference_sibi.py --source 0

# kustomisasi
python scripts/inference_sibi.py --source foto.jpg \
    --weights weights/yolo26m_pose_sibi_exp06b_kpt_gain_best.pt --conf 0.4 --imgsz 640 --no-kpt
```

Output:
- gambar/video beranotasi (box + 21 keypoint + label huruf SIBI + skor
  confidence) di `--save-dir`;
- `--json`: daftar deteksi per sumber — kelas, confidence, box `[x1 y1 x2
  y2]`, dan `keypoints_xy` 21 titik — siap dipakai aplikasi downstream
  (mis. penerjemah isyarat real-time).

Deteksi keypoint (bukan hanya box) penting untuk SIBI: banyak huruf dibedakan
bentuk/kedudukan jari, jadi downstream bisa memakai geometri 21 titik
(mis. sudut antar-jari, jarak ujung ke telapak) untuk klasifikasi halus.

### Sumber dari HP Android (scrcpy)

Kamera HP (kualitas umumnya jauh di atas webcam) bisa jadi sumber real-time
via [scrcpy](https://github.com/Genymobile/scrcpy) — tanpa mengubah skrip,
karena `--source` menerima device v4l2 (`/dev/videoN`) dan URL stream:

```bash
# 1) Sekali di Linux: kamera virtual v4l2loopback
sudo apt install v4l2loopback-dkms
sudo modprobe v4l2loopback devices=1 video_nr=0 max_width=1920 max_height=1920

# 2) scrcpy kirim kamera HP -> /dev/video0  (Android 12+; USB debugging aktif)
scrcpy --video-source=camera --camera-size=1280x720 --camera-fps=30 \
       --no-window --no-audio --no-playback --v4l2-sink=/dev/video0

# 3) Inferensi real-time ke kamera virtual tersebut:
python scripts/inference_sibi.py --source /dev/video0 --skip 2
```

Tanpa Linux/v4l2? Rekam dulu lalu proses file (`scrcpy --record=sibi.mp4
--video-source=camera ...` lalu `--source sibi.mp4`), atau pakai app kamera
IP (IP Webcam/DroidCam) lewat `--source http://IP_HP:8080/video`.
Tiga jalur lengkap + troubleshooting: **[docs/INFERENCE.md](docs/INFERENCE.md)**.

## Cara Reproduce

1. **Baseline**: push kernel `kaggle/script.py` (repo `kaggle/`) — konversi
   dataset v2 + pelatihan rantai fallback. Output = dataset + run + bobot.
2. **Eksperimen**: `python scripts/kaggle_ratchet_driver.py push <tag>` —
   kernel eksperimen me-mount output baseline (tanpa konversi ulang), lalu
   `python scripts/kaggle_ratchet_driver.py record <tag>` setelah selesai
   (verdict otomatis KEEP/REVERT + commit).
3. **Antrean**: `python scripts/kaggle_ratchet_driver.py run 3` menjalankan
   3 proposal berikutnya berurutan (guard: maks 1 notebook GPU berjalan).
4. Set token `KAGGLE_API_TOKEN` di lingkungan; **revoke token setelah
   selesai** (token pernah terpapar percakapan).

Aturan operasional: **maksimal 1 notebook GPU** berjalan (guard otomatis
`ensure_gpu_free`), semua perubahan wajib ter-commit ke repo ini (audit),
artefak juara wajib tersimpan di `weights/`.

## Catatan Insiden & Pemulihan (audit)

- *Cancel* eksternal run baseline v3 tanpa output → dipulihkan re-push v4
  (pola pemulihan baku; output 0 file = cancel, bukan script error).
- Bug silsilah config (jalur `record` menulis DEFAULTS tanpa delta pemenang)
  → diperbaiki: config otoritatif kini dari `SUMMARY.json` kernel; warisan
  config membawa SEMUA delta KEEP (insiden exp03 kehilangan mosaic 0.3
  tertangkap sebelum exp05 jalan).
- Container lokal reset beberapa kali → dirancang crash-safe: fase
  push/record diskrit + idempoten, orkestrator bisa dinyalakan ulang tanpa
  push ganda (recover kernel in-flight dari `.last_pushed`).

## Keamanan

Token Kaggle & GitHub pernah terpapar di percakapan — **revoke keduanya**
setelah seluruh pekerjaan selesai (Settings → API token).
