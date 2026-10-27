---
name: kaggle-schematics
description: Generate gambar skema/diagram ilmiah (flowchart, alur dataset, arsitektur model, pipeline, block diagram) untuk laporan TA, skripsi, paper, poster, atau slide di GPU Kaggle T4x2 milik user sendiri memakai Qwen-Image-2.1 NF4, lalu review setiap label dengan membaca PNG-nya. Pakai skill ini setiap kali user minta "buatkan gambar/diagram/skema/ilustrasi alur" untuk dokumen, menyebut generate gambar di Kaggle atau server GPU, atau ingin figure tanpa API berbayar (OpenRouter, Gemini, Nano Banana), meskipun kata "schematic" tidak disebut.
license: MIT (diadaptasi dari scientific-schematics, K-Dense Inc.)
compatibility: Python 3.10+, paket kaggle (pip install kaggle), env KAGGLE_API_TOKEN, kuota GPU Kaggle, internet.
---

# Gambar skema di Kaggle T4x2

Gambar dibuat oleh Qwen-Image-2.1 di sesi Kaggle milik user, bukan di API pihak
ketiga. Kernel memuat satu pipeline NF4 (~11 GiB) di setiap T4. Dua T4 tidak berbagi
VRAM, jadi job dibagi round-robin dan dikerjakan paralel. Kamu (agent) yang menulis
prompt, menjalankan skrip, dan menilai hasilnya.

Hasilnya PNG raster. Tidak ada jalur vektor.

## Prasyarat

- `pip install kaggle` (CLI 2.x).
- `KAGGLE_API_TOKEN` di environment. Token milik user. Jangan tulis ke file apa pun,
  jangan cetak, jangan commit. Bila user menempelkan token di chat, pakai sebagai env
  pada perintah saja dan ingatkan bahwa token yang terpapar sebaiknya dirotasi.
- Opsional `KAGGLE_USERNAME`. Tanpa itu username dibaca dari kernel milik user.
- Aturan akun: maksimal satu notebook GPU berjalan. `run_kaggle.py` menolak push bila
  ada kernel milik user yang masih RUNNING/QUEUED. Jangan akali guard ini.

## Alur kerja

1. **Kumpulkan fakta label dari sumber** (README, kode, paper, data user). Setiap
   kotak, angka, dan panah harus berasal dari sumber. Model gambar tidak tahu isi
   penelitian dan akan mengarang bila dibiarkan.
2. **Tulis `jobs.json`.** Format dan contoh ada di `assets/example_jobs.json`; pola
   prompt dan batas jumlah teks ada di `references/prompting.md` (baca sebelum menulis
   prompt pertama).
   ```json
   {"width": 1280, "height": 720, "steps": 30,
    "jobs": [{"name": "alur_dataset", "prompt": "...", "seed": 42}]}
   ```
   `name` jadi nama file (huruf kecil, angka, `_`, `-`). `width`/`height`/`steps`/`seed`
   boleh per job. Seed default `42 + indeks`.
3. **Rakit dulu, lalu jalankan.**
   ```bash
   python scripts/run_kaggle.py jobs.json -o figures/<run> --dry-run
   python scripts/run_kaggle.py jobs.json -o figures/<run>
   ```
   Jalankan perintah kedua di background. Terukur: setup ±6 menit (pip + muat NF4:
   GPU0 ±250 s termasuk unduh, GPU1 ±90 s dari cache), lalu ±110 s per gambar
   1280×720/30 steps di tiap GPU; dua gambar selesai ±10 menit. Skrip mencetak status tiap
   menit, lalu mengunduh `figures/<run>/schematics/*.png` dan `manifest.json`.
   Bila timeout, unduh ulang dengan `--pull`.
4. **Review setiap PNG dengan Read.** Bandingkan dengan spesifikasi memakai checklist
   di `references/prompting.md`: ejaan setiap label, tidak ada teks karangan, jumlah
   dan urutan kotak, arah panah, angka persis. Catat di `figures/<run>/review.md`
   satu baris per gambar: nama, `PASS` atau `ULANG`, masalah yang terlihat.
5. **Maksimal dua putaran.** Putaran kedua hanya untuk job `ULANG`: perbaiki prompt
   (label lebih pendek, kotak lebih sedikit, arah lebih tegas) atau ganti seed. Bila
   masih salah, berhenti dan laporkan ke user. Untuk diagram yang teksnya harus persis,
   tawarkan menggambar SVG langsung; model gambar memang sering salah eja.
6. **Serahkan hasil.** Kirim PNG yang `PASS` ke user, sebut gambar mana yang masih
   bermasalah, dan simpan `jobs.json` + `manifest.json` + `review.md` di samping
   gambar agar bisa direproduksi.

## Yang perlu user tahu

- **Lisensi:** Qwen Research License. Boleh untuk riset, evaluasi, dan TA; bukan
  untuk komersial.
- **Data keluar dari mesin:** prompt dikirim ke Kaggle dan model diunduh dari
  Hugging Face di sesi itu. Jangan masukkan data rahasia atau belum terbit ke prompt.
- **Kuota:** setiap run memakai kuota GPU mingguan Kaggle (setup saja ±6 menit).
  Kumpulkan beberapa gambar dalam satu `jobs.json` daripada banyak run kecil.
- **Review bersifat pendapat:** kamu bisa salah membaca label kecil. Minta user
  memeriksa gambar final sebelum masuk dokumen.

## Troubleshooting

- Setelah mengubah `run_kaggle.py`, jalankan `python scripts/test_run_kaggle.py`
  (tanpa jaringan dan tanpa token) sebelum push.

- `[STOP] kernel lain masih berjalan`: tunggu kernel itu selesai; jangan push paralel.
- Status `ERROR`: unduh log dengan `--pull`, baca `<slug>.log` di folder output.
  `CUDA_OOM` pada satu job berarti resolusi terlalu besar; turunkan ke ≤ 1280×720.
- `manifest.json` berstatus `PARTIAL k/n`: job yang gagal tercatat dengan `error`;
  ulangi job itu saja.
- Teks salah eja berulang: pendekkan label, kurangi jumlah kotak, atau pecah figur.
- Garis vertikal samar berjarak teratur di latar adalah sambungan tile VAE. Tiling
  wajib di T4: tanpa tiling decode 1280×720 OOM, dan OOM di satu thread merusak
  konteks CUDA kedua GPU (`illegal memory access`). Laporkan garis itu ke user;
  untuk figur final, rapikan latar atau gambar ulang sebagai SVG.
- Skrip keluar dengan `[GAGAL]` bila manifest bukan `DONE`: baca `<slug>.log` yang
  ikut terunduh di folder output.
