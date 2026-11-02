# Panduan Inferensi — SIBI YOLO26-pose

Model juara: **YOLO26m-pose** hasil ratchet Kaggle T4×2 — 49 kelas
(25 huruf + 24 kata dan angka SIBI), 21 keypoint tangan per deteksi, input
640×640. Skrip inferensi: `scripts/inference_sibi.py` (bobot juara otomatis
dipilih dari `weights/CHAMPION.txt`, saat ini **`exp06b_kpt_gain` — pose
mAP50 0.8944**).

> **Cakupan program: huruf saja.** Dari 49 kelas model, program memakai 24
> huruf statis; prediksi kata dan angka diperlakukan sebagai tidak ada isyarat
> (tidak tampil, tidak diucap). Huruf **J** dan **Z** adalah huruf gerak —
> digambar kapital di udara dengan ujung telunjuk — dan dikenali dari jejak
> gerakannya, bukan dari pose (lihat bagian Suara di bawah).

> **Pertanyaan umum: bisakah sumber videonya dari HP Android via
> [scrcpy](https://github.com/Genymobile/scrcpy)?**
> **Bisa.** scrcpy mengirim video HP (layar *atau* kamera) ke komputer; skrip
> inferensi menerima semua sumber yang bisa dibaca OpenCV: kamera, file video,
> URL stream (`rtsp://`/`http://`), dan device `/dev/videoN`. Ada 3 jalur
> integrasi scrcpy — lihat bagian [Sumber dari HP Android (scrcpy)](#3-sumber-dari-hp-android-scrcpy).

---

## 1. Instalasi

```bash
pip install ultralytics opencv-python   # otomatis menarik torch
```

Bobot terbaik otomatis dipilih lewat `weights/CHAMPION.txt`:

| Bobot (folder `weights/`) | Eksperimen | pose mAP50 (val) |
|---|---|---|
| `yolo26m_pose_sibi_exp06b_kpt_gain_best.pt` | exp06b — **JUARA** | **0.8944** |
| `yolo26m_pose_sibi_exp03_mosaic_low_best.pt` | exp03 | 0.8553 |
| `yolo26m_pose_sibi_t4x2_m_b16_best.pt` | exp00 baseline | 0.8445 |

Pilih manual dengan `--weights <path>` bila perlu membandingkan. Skorboard
lengkap: `experiments/results_kaggle.jsonl` / README.

Perangkat yang didukung: CPU, CUDA (`cuda:0`), Apple Silicon (`mps:0`).
Pada GPU skrip otomatis memakai FP16 (`--half auto`); di CPU tetap FP32.

## 2. Menjalankan — 4 jenis sumber

Semua lewat satu flag `--source`; skrip otomatis mengenali jenisnya:

| Sumber | Contoh `--source` | Keterangan |
|---|---|---|
| Kamera lokal | `0` | index webcam; kamera laptop biasanya `0` |
| File video | `rekaman.mp4` | MP4/MOV/AVI apa pun |
| URL stream | `http://192.168.1.5:8080/video` | RTSP/RTMP/HTTP-MJPEG (mis. app IP Webcam) |
| Device v4l2 | `/dev/video0` | **inilah jalur scrcpy di Linux** — kamera virtual |

```bash
# Webcam laptop:
python3 scripts/inference_sibi.py --source 0

# Gambar / folder gambar (JSON terstruktur utk evaluasi offline):
python3 scripts/inference_sibi.py --source foto.jpg --json prediksi.json
python3 scripts/inference_sibi.py --source data/uji/ --save-dir hasil/

# File video (hasil rekaman apa pun, termasuk rekaman scrcpy):
python3 scripts/inference_sibi.py --source rekaman_sibi.mp4 --save hasil.mp4

# Dump deteksi per frame (JSONL) untuk aplikasi penerjemah:
python3 scripts/inference_sibi.py --source rekaman_sibi.mp4 --jsonl deteksi.jsonl

# Daftar 49 kelas + 24 huruf statis aktif:
python3 scripts/inference_sibi.py --list-classes
```

Keluaran:

- `--save out.mp4` — video beranotasi (box + 21 skeleton keypoint + label kelas);
  untuk mode gambar/folder, hasil visual otomatis masuk `--save-dir`.
- `--json prediksi.json` (mode gambar/folder) — daftar deteksi per sumber:
  kelas, conf, `box_xyxy`, `keypoints_xy` (21 titik).
- `--jsonl deteksi.jsonl` (mode video/stream) — satu baris per frame:
  ```json
  {"frame": 120, "t": 4.3, "detections": [
      {"cls": 12, "name": "Cinta", "conf": 0.87,
       "xyxy": [640.2, 110.5, 890.1, 455.9],
       "kpts": [[700.1, 200.3], [710.4, 190.2], "...21 titik..."]}]
  }
  ```
  `kpts` selalu 21 titik `(x, y)` per deteksi (urutan landmark MediaPipe:
  pergelangan → 4 jempol → 4 telunjuk → 4 tengah → 4 manis → 4 kelingking).
- Label **stabil** di kiri-bawah frame: modus dari `--smooth N` frame terakhir
  (default 12) — menyaring flicker predeksi antar-frame, berguna untuk
  isyarat yang ditahan beberapa detik. Hanya 24 huruf statis yang bisa muncul;
  prediksi kata/angka tampil sebagai `-` dan jejak telunjuk digambar sebagai
  garis emas ketika tangan sedang bergerak.

Opsi penting lain: `--conf` (default 0.35), `--iou` (NMS, default 0.5),
`--imgsz` (default 640, samakan dengan training), `--skip N` (proses 1 dari N
frame — turunkan beban CPU), `--device cpu|cuda:0|mps:0`, `--no-kpt`
(jangan gambar skeleton), `--limit-sec S` (hentikan stream setelah S detik),
`--show` (tampilkan window, tekan `q`/Esc untuk keluar; default *headless*).

### Suara (`--tts`)

Mode video/stream bisa mengucapkan isyarat lewat speaker memakai
[pocket-tts-indonesian](https://huggingface.co/anak10thn/pocket-tts-indonesian)
(varian 6-layer, jalan di CPU, jadi GPU tetap untuk YOLO):

```bash
pip install pocket-tts sounddevice soundfile
python scripts/inference_sibi.py --source http://192.168.100.27:4747/video --device cuda:0 --show --tts
```

- Isyarat diucapkan setelah label stabil **ditahan** `--tts-hold` detik
  (default 2). Selama menunggu, teks kuning `tahan 1.2/2.0s` muncul di atas
  label stabil.
- Satu isyarat cuma diucapkan **sekali**, dan baru bisa diucapkan lagi setelah
  label berganti atau tangan turun (`-`). Ini yang mencegah suara beruntun.
- Huruf dibaca dengan ejaan Indonesia (`B` jadi "be"); kata dan angka tidak
  pernah diucapkan.
- `--tts-voice` mengganti prompt suara (wav/mp3 lokal atau `hf://`). Defaultnya
  `voices/common_voice_id_19961910.mp3` dari repo model (CC0).
- Saat pertama dijalankan, model (~440 MB) diunduh ke cache Hugging Face.
  Butuh ~0.3–0.8 s per kata sebelum suara keluar.

### Huruf gerak J & Z (gambar telunjuk)

Alfabet SIBI punya 2 huruf dinamis: **J** dan **Z** — keduanya digambar
kapital di udara dengan ujung telunjuk (keypoint 8 dari 21). Keduanya tidak
mengandalkan pose model, melainkan jejak ujung telunjuk:

- **Z** = tiga goresan: mendatar, diagonal turun, mendatar lagi. **J** =
  goresan tegak turun dominan lalu kait mendatar pendek. Arah cermin dari
  webcam sama-sama sah.
- Jejak muncul sebagai garis emas; saat pola mulai cocok tampil teks
  `menggambar...`, dan begitu telunjuk diam `--motion-hold` detik (default
  0,5) sebagai konfirmasi, huruf diucap sekali ("je" / "zet") dengan teks
  `{huruf} (gerakan)`.
- Goresan wajib cukup besar (diagonal ≥ 0,5× dan panjang lintasan ≥ 1,2×
  bbox tangan) agar jitter tidak ikut terbaca.
- Setelah diucap ada jeda 1,2 s; tangan harus hilang dari frame (atau jeda
  lewat) sebelum huruf gambar berikutnya bisa terbaca.
- Uji pengenal gerak tanpa kamera: `python3 scripts/test_motion_jz.py`
  (7 kasus sintetis, tanpa torch).

## 3. Sumber dari HP Android (scrcpy)

Kenapa scrcpy? Kamu bisa memakai **kamera HP** (kualitas jauh di atas webcam
laptop) untuk deteksi isyarat SIBI, dengan latensi rendah via USB. Pilih jalur
sesuai OS dan kebutuhan:

### Jalur A — Real-time di Linux (v4l2 loopback) ← **paling direkomendasikan**

scrcpy menulis videonya ke *kamera virtual* `/dev/videoN`, lalu skrip inferensi
membacanya seperti webcam biasa.

```bash
# 1) Sekali: pasang module v4l2loopback
sudo apt install v4l2loopback-dkms linux-headers-$(uname -r)
sudo modprobe v4l2loopback devices=1 video_nr=0 card_label="scrcpy" max_width=1920 max_height=1920

# 2) Jalankan scrcpy — arahkan KAMERA belakang HP ke virtual cam
#    (butuh Android 12+; USB debugging aktif; HP terhubung via ADB)
scrcpy --video-source=camera --camera-id=0 --camera-size=1280x720 \
       --camera-fps=30 --no-window --no-audio --no-playback \
       --v4l2-sink=/dev/video0

# 3) Inferensi real-time:
python3 scripts/inference_sibi.py --source /dev/video0
```

Catatan:

- `--camera-id=0` umumnya kamera belakang; coba `1`/`2` bila salah kamera.
  `scrcpy --list-cameras` menampilkan daftarnya.
- `max_width/max_height` loopback **harus ≥** `--camera-size`, kalau tidak
  frame terpotong/error.
- Tanpa `--video-source=camera` (Android < 12), scrcpy me-mirror **layar** HP —
  cocok kalau isyarat direkam dari layar aplikasi kamera HP (buka app kamera
  di HP, arahkan ke tangan, mirror-nya sama saja).
- Kabel USB memberi latensi terendah (~35–70 ms). Untuk nirkabel:
  `adb tcpip 5555` + `scrcpy --tcpip=IP_HP` (latensi naik, kualitas turun
  sedikit, tapi masih layak).

### Jalur B — Rekaman offline (semua OS: Windows/macOS/Linux)

Tidak butuh v4l2. Rekam dulu, inferensi belakangan — paling sederhana dan
paling toleran terhadap OS versi apa pun:

```bash
# Rekam 60 detik dari kamera HP (Android 12+) tanpa menampilkan window:
scrcpy --video-source=camera --camera-size=1280x720 --time-limit=60 \
       --no-window --no-audio --no-playback --record=sibi.mp4

# Lalu:
python3 scripts/inference_sibi.py --source sibi.mp4 --save hasil.mp4 --json deteksi.jsonl
```

### Jalur C — Real-time tanpa v4l2 (alternatif lintas platform)

Kalau OS-mu bukan Linux (v4l2 loopback tidak ada), dua opsi:

1. **OBS Virtual Camera** (Windows/macOS/Linux): jalankan scrcpy normal
   (window mirror), di OBS tambahkan sumber *Window Capture* → aktifkan
   *Start Virtual Camera* → inferensi ke `--source 0` (pilih device OBS).
2. **App kamera IP di HP** — tanpa kabel, tanpa ADB:
   pasang **IP Webcam** (HTTP-MJPEG) atau **DroidCam**, lalu:
   ```bash
   # IP Webcam (port default 8080; HP dan PC di WiFi yang sama):
   python3 scripts/inference_sibi.py --source http://192.168.1.5:8080/video
   # DroidCam (protokolnya tak didukung OpenCV langsung; pakai opsi
   # "WiFi IP" MJPEG-nya, atau instal driver DroidCam yang muncul sebagai webcam)
   ```
   Latensi lebih besar dari USB (~0.2–0.5 s di WiFi) — masih cukup untuk
   SIBI yang isyaratnya ditahan, kurang ideal untuk percakapan cepat.

### Tips latency untuk semua jalur real-time

- `--skip 2` (proses setengah frame) bila CPU ketinggalan; tampilan jadi 15fps
  dari 30fps tapi deteksi tetap valid karena isyarat SIBI ditahan ≥ 0.5 s.
- Turunkan `--camera-size` ke `960x540`/`640x480` — model tetap resize ke 640.
- Pastikan `--imgsz 640` (bukan 800/1280) — itu ukuran saat training; naik
  ukuran justru sering menurunkan akurasi pose dan memperlambat 2–4×.
- Di laptop: colok charger (mode performa) — throttling CPU bisa memotong fps
  sampai setengah.

## 4. Referensi performa

Angka kasar (CPU modern / GPU entry-level, imgsz 640, 1 deteksi per frame):

| Perangkat | fps tanpa `--skip` | Catatan |
|---|---|---|
| CPU laptop 6-core | ~5–12 | pakai `--skip 2` untuk real-time nyaman |
| CPU desktop 8-core | ~10–20 | |
| GPU GTX 1650/3060 | ~40–90 | FP16 otomatis aktif (`--half auto`) |
| Apple M1/M2 (`mps:0`) | ~25–60 | `--device mps:0` |

Bila butuh angka pasti di mesinmu: jalankan dengan `--limit-sec 20` dan baca
baris `[STAT]`/`[DONE]` (frame/s proses).

### Skor murni 24 huruf (exp11)

Program ini hanya menampilkan 24 huruf statis (+ J/Z lewat gerakan), tetapi
bobot champion 49 kelas dilatih bersama 24 kelas kata/angka — jadi pose mAP50
champion (0.8944) bukan ukuran "kemurnian" membaca huruf. Retrain dengan resep
exp06b yang sama pada 24 huruf murni (kernel Kaggle `sibi-exp11-huruf-murni-24`;
dataset disaring + label di-remap ke 24 kelas) menghasilkan **pose mAP50
0.9580** / mAP50-95 0.7235, box mAP50 0.9942 / mAP50-95 0.8918, pada 333
instance val; di titik operasi conf 0.25, 325/333 (97,6%) huruf terbaca benar.
Kedua angka ini TIDAK dapat dibandingkan langsung dengan 0.8944 (beda jumlah
kelas dan split validasi). Detail: `experiments/kaggle/exp11_huruf24/SUMMARY.json`
dan confusion matrix interaktif `docs/confusion_matrix_24huruf.html`.

## 5. Integrasi aplikasi penerjemah

Pola paling sederhana untuk isyarat → teks: baca JSONL, ambil label stabil
yang bertahan minimal K frame:

```python
import json
from collections import Counter

K, MIN_CONF = 5, 0.5          # butuh 5 frame berurutan utk 1 "huruf"
run, buf = [], []
for line in open("deteksi.jsonl"):
    d = json.loads(line)["detections"]
    top = max(d, key=lambda x: x["conf"]) if d else None
    lbl = top["name"] if top and top["conf"] >= MIN_CONF else None
    if lbl and run and run[-1] == lbl:
        run.append(lbl)
    else:
        if len(run) >= K: buf.append(run[0])
        run = [lbl] if lbl else []
if len(run) >= K: buf.append(run[0])
print("Teks:", " ".join(buf))
```

Kalimat SIBI = rangkaian huruf; keypoint `kpts` juga bisa dipakai untuk
geometri jari (mis. membedakan dua konfigurasi mirip) tanpa model tambahan.

## 6. Troubleshooting

| Gejala | Sebab umum | Perbaikan |
|---|---|---|
| `/dev/video0: Permission denied` | user tak di group `video` | `sudo usermod -aG video $USER` lalu re-login |
| Frame dari scrcpy rusak/terpotong | loopback `max_width/max_height` < resolusi | `modprobe v4l2loopback max_width=1920 max_height=1920` |
| `--video-source=camera` ditolak | Android < 12 | pakai Jalur B, atau mirror layar app kamera |
| Stream HTTP sering putus | WiFi lemah / app tidur | matikan baterai-optimasi utk app kamera; skrip auto-reconnect |
| FPS jauh di bawah tabel | thermal throttling / USB hub | charger + colok USB langsung ke port board |
| Deteksi flicker antar 2 kelas | ambang terlalu rendah | naikkan `--conf 0.4`, atau panjangkan `--smooth 20` |
