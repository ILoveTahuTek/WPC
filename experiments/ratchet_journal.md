
# Ratchet Journal — mulai 2026-10-25 04:47:28

## exp00_baseline_v2 — 2026-10-25 04:47:28
- baseline v2: ultralytics default 30 epoch (pembanding)
- config: `{"name": "exp00_baseline_v2", "epochs": 30, "imgsz": 640, "batch": 96, "patience": 30, "cache": "ram", "workers": 8, "seed": 42}`
- HASIL: pose mAP50 **0.8338**, box 0.8814 — **KEEP** (baseline baru)

## exp01_aug_flip — 2026-10-25 05:03:32
- fliplr 0.5 dgn flip_idx identitas (terverifikasi empiris) — augmentasi valid
- config: `{"name": "exp01_aug_flip", "epochs": 30, "imgsz": 640, "batch": 96, "patience": 30, "cache": "ram", "workers": 8, "seed": 42, "fliplr": 0.5}`
