# Research Program — SIBI YOLO26-pose v2 (49 kelas)

> Ratchet loop ala Karpathy autoresearch: propose → train (budget tetap) → evaluasi
> SATU metrik → keep (git commit) / revert. Semua eksperimen dicatat di
> `experiments/results.jsonl` dan `experiments/ratchet_journal.md`.

## Goal

Maksimalkan **pose mAP50 pada split val** (Roboflow valid, 686 img, 49 kelas) dari model
yolo26m-pose yang di-fine-tune untuk SIBI (26 huruf + 23 kata, 21 keypoint MediaPipe).
Lebih tinggi = lebih baik.

## Current State (baseline v1, 26 kelas — untuk referensi saja)

- Chain: COCO-pose → hand-keypoints (box mAP50 0.991 / pose 0.895, 67,6 min)
  → SIBI 26-cls 60 epoch (box mAP50 0.958 / pose mAP50 **0.821**, 8,3 min) pada 1.557 img.
- Kelemahan v1 yang sudah diperbaiki di dataset v2:
  1. Data hanya 1.557 dari 9.953 sumber (dedup aHash terlalu agresif + Roboflow tak masuk)
  2. flip_idx permutasi COCO-WholeHead dipakai untuk label urutan MediaPipe → augmentasi
     fliplr merusak semantic keypoint. Empiris flip = identitas (konsistensi 0,91, n=16).
  3. Hanya 26 huruf — sekarang 49 kelas (kata: Tolong, Maaf, Cinta, Satu–Sembilan, dst.)

## Dataset v2 (FROZEN — constraint, jangan diubah)

- Sumber: Roboflow sibi-bieme v2 (5.831, bbox human-label, split resmi) + Kaggle
  combined-sibi (2.306) + lemlitbang RAW (525) + lemlitbang V02 (1.291) = 9.953
  (4 jalur unduh dari 3 sumber asli: combined-sibi = alvinbintang/sibi-dataset +
  lemlitbang RAW; detail di docs/DATASET_V2.md)
- md5 dedup: 2.215 duplikat persis dibuang → 7.738; leak-guard dHash membuang ~18
  Kaggle yang mirip val/test Roboflow → MediaPipe multi-attempt → hasil final lihat
  `docs/DATASET_V2.md` (angka pasti dicatat setelah konversi).
- Split: train = Roboflow train + semua Kaggle; **val = Roboflow valid (686)**;
  test = Roboflow test (343) — DILARANG dipakai untuk keputusan apa pun sebelum final.
- kpt_shape [21,3], flip_idx identitas, bbox Roboflow dipertahankan verbatim,
  bbox Kaggle = hull keypoint + pad 8%.

## Directions to Explore (prioritas proposal ratchet)

1. **Augmentasi flip**: fliplr 0.5 (sekarang valid dengan flip_idx identitas) vs 0.0 —
   SIBI umumnya satu tangan; mungkin 0.3 lebih aman.
2. **Augmentasi geometri/hsv**: degrees ±5–10, translate 0.1–0.2, scale range, hsv_h/s/v.
3. **Mosaic/mixup**: default 1.0/0.0 — tangan di tengah frame; mosaic bisa terlalu agresif,
   coba 0.2–0.5; close_mosaic 10.
4. **imgsz**: 640 → 800 (tangan kecil di foto full-body lemlitbang).
5. **LR & schedule**: lr0 0.01 → 0.002–0.005, cos_lr, warmup_epochs 3.
6. **Loss gains**: pose 12.0/kpt 2.0 (default) → naikkan kpt/pose utk pose mAP50.
7. **Epoch budget**: budget loop 30 epoch; champion final diretrain 60–80 epoch.
8. **Per-class recall audit**: huruf vs kata (imbalance) — kalau kata jauh tertinggal,
   pertimbangkan copy_paste augmentation atau re-sampling kelas minor (perlu ubah
   train list, bobot eksperimen terpisah).

## Constraints

- JANGAN ubah: data.yaml, kpt_shape [21,3], nc=49, split train/val/test, file dataset,
  skrip konversi (dataset FROZEN).
- Satu GPU molab (RTX PRO 6000 Blackwell). Satu eksperimen = satu training ≤ 30 menit
  (30 epoch @ imgsz 640 batch 96 pada ~7.5k train img, cache ram).
- Semua perubahan hyperparameter lewat config YAML (`configs/experiments/`).
- Deterministik: seed 42, epochs 30, patience 30 (tanpa early-stop dalam budget).
- Delta pose mAP50 < 0.002 = noise → revert.
- Split test hanya disentuh di laporan final, bukan untuk seleksi.

## Evaluation

`train_sibi_v2.py` menjalankan `model.val(split='val')` setelah training dan mencetak
baris final `POSE_MAP50=<float>` (dari `results_dict['metrics/mAP50(P)']`).
Driver membandingkan dengan `experiments/results.jsonl`; improvement → commit + push,
selain itu revert (config kandidat dibuang, baseline tetap).
