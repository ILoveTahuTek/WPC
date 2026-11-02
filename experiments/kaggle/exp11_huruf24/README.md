# exp11_huruf24 — Retrain & Eval Murni 24 Huruf Statis SIBI

Eksperimen untuk mendapat skor **murni** tanpa gangguan label J, Z, kata,
dan angka. Dataset v2 49 kelas dipakai ulang **apa adanya** (read-only);
penyaringan terjadi saat runtime di kernel.

## Dua kernel Kaggle

| Kernel | Fungsi | Status |
| --- | --- | --- |
| [`sibi-exp11-huruf-murni-24`](https://www.kaggle.com/code/rezal69/sibi-exp11-huruf-murni-24) | Training 60 epoch, resep champion exp06b (yolo26m-pose, batch 16, pose 16, kobj 3, mosaic 0.3, lr0 0.004 cos) pada data tersaring | COMPLETE (training sukses; fase eval bawaan gagal — lihat catatan) |
| [`sibi-eval-huruf24`](https://www.kaggle.com/code/rezal69/sibi-eval-huruf-murni-24) | Eval murni `best_exp11_huruf24_m_b16.pt`, dua pass conf (0.001 & 0.25), ekspor CM berangka | COMPLETE |

## Skor murni (val murni 24 huruf — 333 gambar / 333 instansi)

| Metrik | Nilai |
| --- | --- |
| **Pose mAP50** | **0.9580** |
| **Pose mAP50-95** | **0.7235** |
| Box mAP50 | 0.9942 |
| Box mAP50-95 | 0.8918 |

Bandingkan champion 49 kelas (exp06b_kpt_gain): pose mAP50 0.8944,
box mAP50 0.9098. **Jangan dibandingkan langsung** — jumlah kelas beda
(24 vs 49) dan val split beda (333 vs 650 gambar). Angka exp11 murni
menjawab: "seberapa baik model jika hanya huruf statis yang dinilai".

## Isi dataset (jawab ekspektasi "> 3672")

| Split | Asli 49 kelas | Murni 24 huruf (gambar) | Instansi huruf |
| --- | --- | --- | --- |
| train | 6231 | 4054 | 4054 |
| val | 650 | 333 | 333 |
| test | 329 | 167 | 167 |
| **total** | **7210** | **4554** | **4554** |

Gambar tanpa satu pun instance huruf dibuang dari antrian (bukan dipakai
sebagai background) supaya skor benar-benar murni. Total murni 4554 > 3672.

## Hasil confusion matrix (blok 24×24)

- conf ≥ 0.25 (titik operasi inferensi): 325/333 benar (97.6%), 3 miss
  (N, Q, W), 5 FP background, dan hanya **5 kesalahan antar-huruf**:
  M→N, T→S, T→X, U→R, V→K (masing-masing 1 kasus).
- conf ≥ 0.001 (native mAP): pola sama + pasangan N→M; 327/333 TP.
- Pasangan yang tertukar masuk akal untuk SIBI: bentuk tangan M/N, T/S/X,
  U/R/V/K memang mirip.

Dokumen interaktif: [`docs/confusion_matrix_24huruf.html`](../../../docs/confusion_matrix_24huruf.html)
(filter blok, counts/normalized, per kelas, FN/FP, metode).

## Catatan teknis (root cause fase eval exp11 yang gagal)

1. **Confusion matrix kosong** — di ultralytics 8.4.188,
   `ConfusionMatrix.process_batch()` hanya dipanggil `if args.plots`
   (`models/yolo/detect/val.py:266`). Solusi: `plots=True` pada `model.val()`.
2. **Crash `perclass_table`** — `ap_class_index` adalah numpy array;
   `getattr(x, 'ap_class_index', []) or []` melempar
   `ValueError: ambiguous truth value` saat array berisi >1 elemen.
   Solusi: bungkus dengan `np.asarray(...).ravel()` dan cek `None` dulu.
3. **Orientasi matrix** — 8.4.188 menyimpan matrix `[prediksi, aktual]`;
   kernel memverifikasi orientasi terhadap jumlah GT val lalu mentranspos
   sehingga baris = aktual (bukti tersimpan di `SUMMARY.json`).

## Reproduksi

```bash
export KAGGLE_API_TOKEN=KGAT_xxx
kaggle kernels pull rezal69/sibi-exp11-huruf-murni-24 -p exp11
kaggle kernels pull rezal69/sibi-eval-huruf-murni-24   -p eval24
# push ulang dengan kernel-metadata.json yang menautkan:
#   dataset : rezal69/sibi-best-exp11        (best.pt hasil exp11)
#   kernel  : rezal69/sibi-yolo26-pose-t4x2  (dataset asli sibi_v2_49cls)
```

Perangkat: 2× Tesla T4, ultralytics 8.4.188, torch 2.11.0+cu128.
Model hasil: `best_exp11_huruf24_m_b16.pt` (dataset Kaggle
`rezal69/sibi-best-exp11`).
