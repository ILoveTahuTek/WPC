# WPC — Deteksi Isyarat SIBI dengan YOLO26-pose

Riset **deteksi pose bahasa isyarat Indonesia (SIBI)** end-to-end: 49 kelas
(26 huruf + 23 kata), 21 keypoint tangan (layout MediaPipe), training ratchet
di GPU Kaggle T4×2, inferensi real-time dari kamera / file / HP Android.

> **Mulai cepat inferensi:**
> ```bash
> pip install ultralytics opencv-python
> python3 scripts/inference_sibi.py --source 0          # webcam
> ```
> Ingin pakai **kamera HP via scrcpy**? → `docs/INFERENCE.md` bagian 3.

## Hasil eksperimen (ratchet, validasi: Roboflow val 650 img)

| # | Eksperimen | pose mAP50 | box mAP50 | Keputusan |
|---|---|---|---|---|
| exp00 | baseline `m_b16` (30 ep, T4×2, b16) | 0.8445 | 0.8912 | **KEEP** (baseline) |
| exp01 | `fliplr 0.5` + flip_idx | 0.8445 | 0.8912 | REVERT (netral) |
| exp02 | aug ringan (degrees 8, translate .15, scale .6) | 0.8458 | 0.8923 | REVERT (+0.0013 < ε) |
| exp03 | `mosaic 1.0→0.3` + `close_mosaic 10` | **0.8553** | **0.8975** | **KEEP — best** |
| exp04 | `imgsz 800` | 0.8508 | 0.8894 | REVERT |
| exp05+ | lihat `experiments/results_kaggle.jsonl` terbaru | | | |

Metodologi: **ratchet loop** — setiap proposal dilatih penuh, hanya di-KEEP
bila pose mAP50 naik di atas ε; selain itu REVERT. Semua keputusan tercatat
append-only di `experiments/results_kaggle.jsonl` + `experiments/ratchet_journal.md`.

## Isi repo

- `program.md` — research program ratchet loop (autoresearch ala Karpathy):
  goal, baseline, arah eksplorasi, constraints, evaluasi. **Mulai dari sini.**
- `scripts/inference_sibi.py` — **inferensi multi-sumber**: webcam / file /
  RTSP-HTTP / device v4l2 (kamera virtual scrcpy); opsi anotasi MP4 + JSONL
  per-frame + stabilisasi label. Panduan: `docs/INFERENCE.md`.
- `scripts/kaggle_ratchet_driver.py` — driver ratchet di Kaggle
  (`push` / `record` / `status`; guard 1-notebook; idempoten).
- `scripts/kaggle_exp_script_template.py` — template kernel eksperimen
  (marker `___EXP_CONFIG___`, reset-proof).
- `scripts/kaggle_after_v3.py` — orkestrator crash-safe selepas insiden v3.
- `scripts/train_sibi_v2.py` — trainer 1-config-1-eksperimen, cetak
  `POSE_MAP50=<float>`.
- `scripts/convert_sibi_v2.py` — konversi 4 sumber → 1 dataset YOLO26-pose.
- `configs/` — `baseline.yaml`, `current_best.yaml`, `current_best_kaggle.yaml`
  (config best Kaggle saat ini), `experiments/`.
- `experiments/` — ledger hasil (molab + kaggle) dan jurnal.
- `weights/` — bobot final; **best Kaggle** = `best_kaggle.pt`
  (diperbarui tiap KEEP; salinan per-eksperimen: `weights/kaggle/expXX/`).
- `docs/` — `INFERENCE.md` (panduan inferensi + scrcpy), `DATASET_V2.md`,
  `SPEC_RATCHET_KAGGLE.md`, `HANDOFF_2026-10-25.md`.
- `kaggle/`, `kaggle_exp/` — arsip kernel yang dipakai dipush.

## Alur riset

```
program.md ──► kaggle_ratchet_driver ──► Kaggle T4×2 (train 30 ep) ──► pose mAP50
     ▲                                                                    │
     └── KEEP → git commit + push (config best diperbarui) ◄── naik > ε ──┤
     └── REVERT → buang delta (disiplin ratchet)            ◄── else  ────┘
```

## Inferensi (ringkas)

```bash
# Webcam laptop:
python3 scripts/inference_sibi.py --source 0

# HP Android sebagai kamera via scrcpy (Linux; butuh v4l2loopback):
scrcpy --video-source=camera --camera-size=1280x720 --camera-fps=30 \
       --no-window --no-audio --no-playback --v4l2-sink=/dev/video0
python3 scripts/inference_sibi.py --source /dev/video0 --skip 2

# File + dump JSONL untuk aplikasi penerjemah:
python3 scripts/inference_sibi.py --source sibi.mp4 --json deteksi.jsonl
```

Detail (instalasi, 3 jalur scrcpy, performa, integrasi downstream,
troubleshooting): **`docs/INFERENCE.md`**.

## Training ulang / melanjutkan ratchet

```bash
# 1 eksperimen manual:
python3 scripts/kaggle_ratchet_driver.py push exp05_lr_cos   # push + config
python3 scripts/kaggle_ratchet_driver.py record exp05_lr_cos # setelah COMPLETE
# skorboard:
python3 scripts/kaggle_ratchet_driver.py status
```

Rencana antrean & aturan main (batas GPU, guard 1 notebook, deadline) ada di
`docs/SPEC_RATCHET_KAGGLE.md`. Dataset v2 (~7.700 img unik, split 6.231/650/329)
didokumentasikan di `docs/DATASET_V2.md`.

## Status

- Best Kaggle: **exp03_mosaic_low — pose mAP50 0.8553** (baseline 0.8445).
- Baseline historis v1 (26 kelas): box mAP50 0.958 / pose mAP50 0.821 pada
  1.557 img — lihat `program.md`.
