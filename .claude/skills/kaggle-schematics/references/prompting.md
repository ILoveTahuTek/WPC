# Menulis prompt skema untuk Qwen-Image-2.1

Diadaptasi dari `scientific-schematics` (K-Dense, MIT) untuk model lokal di Kaggle.
Model menggambar apa yang disebut, bukan apa yang dimaksud. Semua label, angka, dan
arah panah harus tertulis di prompt; model tidak tahu isi penelitianmu.

## Pola prompt

```
Clean <jenis diagram> on a pure white background, flat vector style,
<N> rounded rectangular boxes arranged <arah>, connected by thick dark gray arrows
pointing <arah>. Box 1 (<warna>) labeled exactly "<label>" with smaller text "<sub>".
Box 2 ... . Large bold sans-serif text, high contrast, colorblind-friendly
Okabe-Ito colors, generous spacing, no other text, no title, no figure number,
no watermark.
```

- Tulis struktur dalam bahasa Inggris (model paling patuh), tapi label persis dalam
  tanda kutip dengan bahasa dokumen ("Label stabil", "7.210 lolos").
- `labeled exactly "..."` plus `no other text` menekan teks karangan model.
- Satu gambar maksimal ±6 kotak dan label pendek (≤ 3 kata + 1 baris kecil). Diagram
  yang lebih rumit dipecah menjadi beberapa job, atau digambar vektor (SVG) sendiri.
- Sebut arah (left to right / top to bottom) dan bentuk hubungan per panah bila
  bukan rantai lurus: `arrow from "A" to "C" labeled "mount"`.
- Angka ditulis apa adanya dengan pemisah yang dipakai dokumen (`9.953`).
- Minta kotak lebar secara eksplisit: `every box is wide enough that its text fits
  inside with margin and no word is cut or hyphenated`. Tanpa itu model memotong
  label ("9.953 gamba") atau mematahkan token panjang ("YOLO2 / 6m-pose"). Token
  panjang yang tidak boleh patah sebut ulang: `keep the word "YOLO26m-pose" on a single line`.
- Warna disebut per kotak (`Box 2 filled light blue`). Kalimat umum seperti
  "Okabe-Ito colors" saja cenderung menghasilkan kotak putih.
- Jangan minta judul atau "Figure 1" di dalam gambar; caption ditulis di dokumen.

## Contoh

Bagus: lihat `assets/example_jobs.json` (alur dataset, alur inferensi + TTS).

Buruk:
- "Diagram alur dataset SIBI" (model mengarang isi dan teks)
- "Neural network YOLO" (tipe apa? komponen apa? label apa?)
- Daftar 12 tahap dalam satu gambar (teks pasti bertabrakan)

## Resolusi

Lebar/tinggi kelipatan 16, 512 sampai 2048. 1280×720 cocok untuk slide, 1024×768
untuk halaman laporan. Waktu generate naik kira-kira sebanding jumlah piksel × steps.

## Checklist review (dilakukan agent dengan membaca PNG)

- Setiap label dieja persis sama dengan spesifikasi (model gambar sering salah eja).
- Tidak ada teks tambahan, judul, atau watermark.
- Jumlah kotak dan urutannya sesuai; semua panah menyambung ke kotak yang benar.
- Angka sama persis (titik ribuan, tanda minus).
- Kontras cukup; tetap terbaca bila diubah ke grayscale.

Gambar yang lolos tetap raster PNG. Untuk venue yang mewajibkan vektor, gambar ulang
dengan SVG/TikZ dan pakai PNG ini sebagai sketsa.
