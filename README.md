# WPC

Sandbox GLM untuk riset **YOLO26-pose SIBI** — bahasa isyarat Indonesia, 49 kelas
(26 huruf + 23 kata), 21 keypoint MediaPipe.

## Isi repo

- `program.md` — research program ratchet loop (autoresearch ala Karpathy): goal,
  baseline, arah eksplorasi, constraints, evaluasi. **File paling penting.**
- `scripts/train_sibi_v2.py` — trainer: 1 config YAML = 1 eksperimen, cetak
  `POSE_MAP50=<float>`.
- `scripts/ratchet_driver.py` — loop driver: propose → train (molab) → eval → keep/revert.
- `scripts/molab_api.py` — jembatan HTTP ke GPU sandbox molab.
- `scripts/convert_sibi_v2.py` — konversi 4 sumber → 1 dataset YOLO26-pose.
- `configs/baseline.yaml`, `configs/current_best.yaml`, `configs/experiments/` — config.
- `experiments/results.jsonl` — log semua eksperimen (append-only).
- `experiments/ratchet_journal.md` — jurnal manusiawi.
- `docs/` — dokumentasi dataset & hasil.
- `weights/` — artefak model final.

## Alur

```
program.md ──► ratchet_driver ──► molab GPU (train 30 epoch) ──► pose mAP50 (val)
     ▲                                                              │
     └── improvement → git commit + push ──── revert → discard ◄────┘
```

## Status

- Dataset v2: ~7.700 img unik, 49 kelas, val = Roboflow valid (686), test = 343 held-out.
- Baseline v1 (26 kelas): box mAP50 0.958 / pose mAP50 0.821 pada 1.557 img — lihat program.md.
