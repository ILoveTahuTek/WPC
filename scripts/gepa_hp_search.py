#!/usr/bin/env python3
"""GEPA optimize_anything — optimasi hyperparameter SIBI v2.

Kandidat = YAML config training (str). Evaluator = satu training penuh di molab
(~20 menit, 30 epoch default) -> skor = pose mAP50 (val Roboflow valid 650).
Mode single-task: satu val set dibagi semua kandidat; max_evals = jumlah training.

Reflection LM = z-ai CLI (bridge subprocess, protocol __call__(prompt) -> str).

Pemakaian:
  python gepa_hp_search.py [max_evals] [--dry-run]
"""
import json
import os
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from molab_api import launch_training, poll_result  # noqa: E402

WPC = "/home/z/my-project/WPC"
BEST_CFG = os.path.join(WPC, "configs", "current_best.yaml")

BANNED_KEYS = {"data", "project", "name", "exist_ok", "model"}


class ZaiLM:
    """Bridge reflection-LM GEPA -> z-ai CLI. Protocol: __call__(prompt) -> str."""

    def __call__(self, prompt):
        if not isinstance(prompt, str):
            try:
                parts = []
                for m in prompt if isinstance(prompt, list) else [prompt]:
                    c = m.get("content", "") if isinstance(m, dict) else str(m)
                    parts.append(c)
                prompt = "\n\n".join(parts)
            except Exception:
                prompt = str(prompt)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            out = tf.name
        try:
            subprocess.run(["z-ai", "chat", "--prompt", prompt, "-o", out],
                           capture_output=True, text=True, timeout=900)
            d = json.load(open(out))
            return d["choices"][0]["message"]["content"]
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"
        finally:
            os.unlink(out)


def evaluate(candidate: str, example=None):
    """Satu evaluasi = satu training molab. Return (pose mAP50, info-feedback)."""
    import yaml
    try:
        cfg = yaml.safe_load(candidate) or {}
    except Exception as e:
        return 0.0, {"error": f"YAML invalid: {e}"}
    if not isinstance(cfg, dict):
        return 0.0, {"error": "kandidat harus mapping YAML"}

    bad = BANNED_KEYS & set(cfg)
    if bad:
        return 0.0, {"error": f"key dilarang (dikelola sistem): {sorted(bad)}"}
    for k in ("epochs", "imgsz", "batch"):
        if k not in cfg:
            return 0.0, {"error": f"key wajib hilang: {k}"}

    tag = "gepa_" + time.strftime("%H%M%S")
    cfg = {"name": tag, **cfg}
    yam = "\n".join(f"{k}: {v}" for k, v in cfg.items()) + "\n"
    t0 = time.time()
    launch_training(tag, yam)
    pose, box, tail = poll_result(tag, 60 * 60)
    dur = time.time() - t0

    if pose is None:
        return 0.0, {"error": "training gagal/timeout",
                     "tail": tail[-400:], "tag": tag}
    print(f"[GEPA EVAL] {tag}: pose mAP50={pose:.4f} box={box} ({dur/60:.0f} menit)",
          flush=True)
    return pose, {"pose_map50": pose, "box_map50": box,
                  "duration_min": round(dur / 60), "config": cfg, "tag": tag}


def main():
    dry = "--dry-run" in sys.argv
    max_evals = 10
    for a in sys.argv[1:]:
        if a.isdigit():
            max_evals = int(a)

    if dry:
        print("DRY RUN evaluator-test:", evaluate(
            "name: dry\nepochs: 2\nimgsz: 640\nbatch: 96\npatience: 2\ncache: ram\nworkers: 8\nseed: 42\n"))
        return

    from gepa.optimize_anything import optimize_anything, OptimizeAnythingConfig

    seed = open(BEST_CFG).read() if os.path.exists(BEST_CFG) else \
        "name: seed\nepochs: 30\nimgsz: 640\nbatch: 96\npatience: 30\ncache: ram\nworkers: 8\nseed: 42\n"

    background = """Kandidat = YAML config training ultralytics YOLO26m-pose (fine-tune dari model hand-keypoints)
untuk dataset SIBI 49 kelas: 6.231 train / 650 val. Metrik = pose mAP50 pada val.

ATURAN KERAS:
- JANGAN sertakan kunci: data, project, name, exist_ok, model (dikelola sistem).
- Wajib ada: epochs (int), imgsz (480/640/800), batch (16..128).
- Boleh diubah: hsv_h (0-.025), hsv_s (0-1), hsv_v (0-1), degrees (0-20),
  translate (0-.3), scale (0-1), shear (0-10), perspective (0-.001),
  flipud (0-1), fliplr (0-1), mosaic (0-1), mixup (0-1), copy_paste (0-1),
  close_mosaic (int), lr0 (.001-.02), lrf (.01-.5), momentum (.8-.98),
  weight_decay (0-.001), warmup_epochs (0-5), warmup_momentum (0-.95),
  warmup_bias_lr (0-.1), cos_lr (true/false), box (1-20), cls (1-8),
  pose (8-25), kpt (1-6), patience (int).
- Tetap: seed 42, cache ram, workers 8.
- Satu evaluasi = satu training penuh ~20 menit GPU. Usulkan perubahan
  BERTAHAP (1-3 hyperparameter) dari kandidat terbaik, bukan lompatan acak.
- Konteks dataset: 417 gambar dua-tangan (kelas kata); keypoint MediaPipe 21,
  flip_idx identitas sehingga fliplr valid; 49 kelas seimbang di Roboflow
  (~119/kelas) + tambahan huruf dari Kaggle; val = Roboflow valid murni.
- Dataset dan arsitektur FROZEN; hanya hyperparameter training.

Output: HANYA YAML (tanpa penjelasan, tanpa code fence)."""

    result = optimize_anything(
        seed_candidate=seed,
        evaluator=evaluate,
        objective=("Maximize pose mAP50 of the SIBI YOLO26-pose model on the "
                   "fixed validation set by tuning training hyperparameters."),
        background=background,
        config=OptimizeAnythingConfig(
            engine="gepa",
            name="sibi_hp_search",
            max_evals=max_evals,
            run_dir=os.path.join(WPC, "experiments", "gepa_run"),
            output_dir=os.path.join(WPC, "experiments", "gepa_out"),
            engine_config={
                "reflection": {"reflection_lm": ZaiLM(),
                               "reflection_minibatch_size": 1},
                "engine": {"max_workers": 1, "seed": 42},
            },
        ),
    )
    print("\n=== GEPA SELESAI ===")
    print("best_score:", result.best_score)
    print(result.best_candidate)
    with open(os.path.join(WPC, "configs", "gepa_best.yaml"), "w") as f:
        f.write(result.best_candidate or "")
    with open(os.path.join(WPC, "experiments", "gepa_summary.json"), "w") as f:
        json.dump({"best_score": result.best_score,
                   "total_evals": result.total_evals,
                   "metadata": {k: v for k, v in (result.metadata or {}).items()
                                if isinstance(v, (str, int, float, type(None)))}},
                  f, indent=2)


if __name__ == "__main__":
    main()
