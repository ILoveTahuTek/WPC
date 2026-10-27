# Dataset V2 — SIBI YOLO26-pose 49 Kelas

Dibangun oleh `scripts/convert_sibi_v2.py` (87,5 detik di molab, 12 worker).

## Angka Resmi

| Tahap | Jumlah |
|---|---|
| Ditemukan (3 sumber asli, 4 jalur unduh) | 9.953 |
| — Roboflow sibi-bieme v2 | 5.831 |
| — Kaggle combined-sibi (= alvinbintang + lemlitbang RAW) | 2.306 |
| — Kaggle lemlitbang RAW | 525 |
| — Kaggle lemlitbang V02 | 1.291 |
| Duplikat md5 persis dibuang | −2.215 |
| Leak-guard dHash (Kaggle ≈ val/test) | −18 |
| **MediaPipe OK** | **7.210** |
| MediaPipe gagal (6,6%) | 510 |
| Objek multi-tangan (2 objek/img) | 417 |
| Total objek berlabel | 7.627 |

## Sumber Asli

Hanya ada **tiga** sumber asli. Angka "4 jalur unduh" muncul karena pipeline
mengunduh `alfarizy29/combined-sibi-dataset`, yang menurut deskripsinya adalah
gabungan sumber 2 dan folder RAW sumber 3, lalu mengunduh sumber 3 lagi secara
utuh. Duplikat byte-identik dari tumpang tindih itu dibuang oleh dedup md5.

| # | Sumber | Isi | Lisensi (tercatat di halaman sumber) |
|---|---|---|---|
| 1 | [Roboflow `sibi-detection-nftzq/sibi-bieme` v2](https://universe.roboflow.com/sibi-detection-nftzq/sibi-bieme/dataset/2) | 49 kelas, bbox human-label, split resmi | CC BY 4.0 |
| 2 | [Kaggle `alvinbintang/sibi-dataset`](https://www.kaggle.com/datasets/alvinbintang/sibi-dataset/data) | huruf A–Z, kelas dari nama folder | copyright-authors |
| 3 | [Kaggle `mlanangafkaar/datasets-lemlitbang-sibi-alphabets`](https://www.kaggle.com/datasets/mlanangafkaar/datasets-lemlitbang-sibi-alphabets) | huruf, versi RAW (520 foto) dan V02 (1.312 foto), diverifikasi LEMLITBANG SIBI | CC BY 4.0 |

Jalur unduh perantara: [Kaggle `alfarizy29/combined-sibi-dataset`](https://www.kaggle.com/datasets/alfarizy29/combined-sibi-dataset)
(sumber 2 + RAW sumber 3, lisensi tidak dicantumkan).

## Split (FROZEN)

| Split | Gambar | Sumber |
|---|---|---|
| train | 6.231 | Roboflow train 4.194 + combined 1.074 + RAW+V02 963* |
| val | 650 | Roboflow valid (686 − 36 gagal deteksi) |
| test | 329 | Roboflow test (343 − 14 gagal; held-out, jangan disentuh sebelum final) |

*RAW habis sebagai duplikat byte-identik di dalam V02 (md5) — keduanya dihitung
sebagai "v02" pada nama file output.

## Perbaikan vs v1 (audit user terjawab)

1. **Volume**: 1.557 → 7.210 gambar (4,6x). v1 membuang ~335 gambar unik karena
   dedup aHash terlalu agresif; v2 hanya membuang duplikat md5 PERSIS, near-dupe
   di dalam train DIPERTAHANKAN, dan hanya gambar Kaggle yang mirip val/test yang
   dibuang (leak-guard dHash ≤ 8).
2. **Kata**: 26 → 49 kelas (Cinta, Kasih, Rumah, Tolong, Maaf, Satu–Sembilan, dst.)
   — semuanya dari Roboflow sibi-bieme v2 (bbox human-label, CC BY 4.0).
3. **Dua tangan**: 417 gambar kata berlabel 2 objek (1 per tangan, kelas sama).
   Kebijakan seleksi: box label ketat (area < 0,2) → gerbang IoU ≥ 0,2;
   box besar (gesture dua tangan) → gerbang CONTAINMENT ≥ 0,7 + union-IoU ≥ 0,25.
   Deteksi ghost disaring (hull keluar frame / luas < 0,3%).
4. **Attempt MediaPipe** (Roboflow): full conf .4 → crop-bbox conf .25 →
   crop+upscale+CLAHE conf .25 → full conf .1 (gerbang geometri tetap menyaring
   bayangan). Kaggle: full .4 → CLAHE .25.
5. **flip_idx = identitas** — terverifikasi empiris (flip gambar → deteksi ulang →
   voting bijektif greedy, n=16, konsistensi 0,91). flip_idx permutasi v1
   (COCO-WholeHand) TIDAK cocok untuk label urutan MediaPipe → augmentasi fliplr
   v1 merusak semantic keypoint. Diperbaiki.
6. **Val bebas bocor**: split resmi Roboflow dipakai verbatim; audit source-stem
   menunjukkan 0 kebocoran lintas-split pada Roboflow (3.430 sumber unik).
7. **Bbox**: Roboflow dipertahankan verbatim (human-label); Kaggle = hull 21 kpt + pad 8%.
   Clamp kpt [0,1] (fix bug corrupt v1).

## Temuan Lain

- Roboflow diekspor dengan varian augmentasi dalam split yang sama (2.401 source
  punya >1 varian) — aman, bukan bocor.
- 510 kegagalan MediaPipe terkonsentrasi di kelas kata dua tangan yang terkatup
  erat (median ukuran sama dengan yang berhasil → bukan masalah resolusi).
- Foto HD 2128×4608 (IMG2021 V02) di-resize ≤ 1024px sebelum inferensi (bug SIGILL
  XNNPACK v1 tidak terulang).

## data.yaml

```yaml
kpt_shape: [21, 3]
flip_idx: [0, 1, 2, ..., 20]   # identitas
nc: 49
names: [A, B, Bodoh, C, Cinta, D, Delapan, Dua, E, Empat, Enam, F, G, H, I,
        Jahat, K, Kamu, Kasih, L, Lima, M, Maaf, Makan, Masuk, Minum, N, Nama,
        O, P, Q, R, Rumah, S, Satu, Saya, Sembilan, T, Terima, Tidur, Tiga,
        Tolong, Tujuh, U, V, W, X, Y, Z]
```
