
# Ratchet Journal — mulai 2026-10-25 04:47:28

## exp00_baseline_v2 — 2026-10-25 04:47:28
- baseline v2: ultralytics default 30 epoch (pembanding)
- config: `{"name": "exp00_baseline_v2", "epochs": 30, "imgsz": 640, "batch": 96, "patience": 30, "cache": "ram", "workers": 8, "seed": 42}`
- HASIL: pose mAP50 **0.8338**, box 0.8814 — **KEEP** (baseline baru)

## exp01_aug_flip — 2026-10-25 05:03:32
- fliplr 0.5 dgn flip_idx identitas (terverifikasi empiris) — augmentasi valid
- config: `{"name": "exp01_aug_flip", "epochs": 30, "imgsz": 640, "batch": 96, "patience": 30, "cache": "ram", "workers": 8, "seed": 42, "fliplr": 0.5}`

## exp00_kaggle_m_b16 (baseline) — 2026-10-25 10:53:33
- konversi v2 3 sumber + train yolo26m-pose 30ep T4x2 DDP
- pose mAP50 **0.8445**, box 0.8912, winner m_b16
- durasi 5292.8s | gpu: GPU 0: Tesla T4 (UUID: GPU-f37d0d49-03a1-69e4-1832-a13d583b09e8)
GPU 1: Tesla T4

## exp01_aug_flip — 2026-10-25 10:53:57
- fliplr 0.5 dgn flip_idx identitas (terverifikasi)
- config: `{"name": "exp01_aug_flip", "fliplr": 0.5}`

## exp01_aug_flip — 2026-10-25 10:55:01
- fliplr 0.5 dgn flip_idx identitas (terverifikasi)
- config: `{"name": "exp01_aug_flip", "epochs": 30, "imgsz": 640, "batch": 16, "patience": 30, "cache": "ram", "workers": 4, "seed": 42, "fliplr": 0.5}`

## exp01_aug_flip — 2026-10-25 10:57:04
- fliplr 0.5 dgn flip_idx identitas (terverifikasi)
- config: `{"name": "exp01_aug_flip", "epochs": 30, "imgsz": 640, "batch": 16, "patience": 30, "cache": "ram", "workers": 4, "seed": 42, "fliplr": 0.5}`

## exp01_aug_flip — 2026-10-25 10:59:33
- fliplr 0.5 dgn flip_idx identitas (terverifikasi)
- config: `{"name": "exp01_aug_flip", "epochs": 30, "imgsz": 640, "batch": 16, "patience": 30, "cache": "ram", "workers": 4, "seed": 42, "fliplr": 0.5}`

## exp01_aug_flip — 2026-10-25 11:01:31
- fliplr 0.5 dgn flip_idx identitas (terverifikasi)
- config: `{"name": "exp01_aug_flip", "epochs": 30, "imgsz": 640, "batch": 16, "patience": 30, "cache": "ram", "workers": 4, "seed": 42, "fliplr": 0.5}`
- HASIL: pose mAP50 0.8445, box 0.8912 — REVERT (best 0.8445)

## exp02_aug_low — 2026-10-25 12:32:19
- aug ringan: degrees 8, translate 0.15, scale 0.6
- config: `{"name": "exp02_aug_low", "epochs": 30, "imgsz": 640, "batch": 16, "patience": 30, "cache": "ram", "workers": 4, "seed": 42, "degrees": 8.0, "translate": 0.15, "scale": 0.6}`
- HASIL: pose mAP50 0.8458, box 0.8923 — REVERT (best 0.8445)

## exp03_mosaic_low — 2026-10-25 14:07:12
- mosaic 1.0 -> 0.3 + close_mosaic 10
- config: `{"name": "exp03_mosaic_low", "epochs": 30, "imgsz": 640, "batch": 16, "patience": 30, "cache": "ram", "workers": 4, "seed": 42, "mosaic": 0.3, "close_mosaic": 10}`
- HASIL: pose mAP50 **0.8553**, box 0.8975 — **KEEP** (best 0.8445)

## exp04_imgsz800 — 2026-10-25 21:35:26
- imgsz 800 (batch 8 utk T4 16GB — adaptasi dicatat)
- config: `{"name": "exp04_imgsz800", "epochs": 30, "imgsz": 800, "batch": 8, "patience": 30, "cache": "ram", "workers": 4, "seed": 42}`
- HASIL: pose mAP50 0.8508, box 0.8894 — REVERT (best 0.8553)

## exp06b_kpt_gain — 2026-10-26 05:24:20
- pose gain 16, kobj gain 3 (FIX exp06: kpt bukan arg valid di ultralytics 8.4.188 — yang benar kobj)
- config: `{"name": "exp06b_kpt_gain", "epochs": 60, "imgsz": 640, "patience": 30, "cache": "ram", "workers": 4, "seed": 42, "mosaic": 0.3, "close_mosaic": 10, "lr0": 0.004, "cos_lr": true, "batch": 16, "pose": 16.0, "kobj": 3.0}`
- HASIL: pose mAP50 **0.8944**, box 0.9098 — **KEEP** (best 0.8888)

## Insiden sesi 26 Okt (container reset, 08:45–09:30 UTC)
- Container reset mematikan orkestrator sesi semalam + menghapus worklog lokal;
  sesi lanjutan TIDAK tahu bahwa chain sudah selesai → exp04 di-record ulang
  (verdict identik 0.8508 REVERT, sumber SUMMARY.json kernel sama) dan
  **exp05_lr_cos v2 terlanjur di-push** (08:52 UTC) — duplikat eksperimen
  yang sudah KEEP 0.8578. Tidak bisa di-cancel via API; kernel dibiarkan
  selesai, hasil TIDAK di-record (ledger 1 baris per tag). Pelajaran:
  sebelum push apa pun, sinkronkan dgn `git fetch` + baca ledger terbaru.
