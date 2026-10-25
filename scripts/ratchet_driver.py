#!/usr/bin/env python3
"""Ratchet loop driver (autoresearch ala Karpathy) — SIBI v2 49 kelas.

Loop: pop proposal dari queue -> train di molab (budget 30 epoch) ->
evaluasi pose mAP50 (val Roboflow valid) -> keep (git commit + push) / revert
(discard config). Metrik & journal: experiments/.

Pemakaian:
  python ratchet_driver.py <n_eksperimen>          # jalankan n proposal pertama
  python ratchet_driver.py --status               # lihat hasil sejauh ini
"""
import datetime
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from molab_api import launch_training, poll_result, put_text, remote_cmd  # noqa: E402

WPC = "/home/z/my-project/WPC"
RESULTS = os.path.join(WPC, "experiments", "results.jsonl")
JOURNAL = os.path.join(WPC, "experiments", "ratchet_journal.md")
BEST_CFG = os.path.join(WPC, "configs", "current_best.yaml")
BEST_PT_REMOTE = "/marimo/artifacts/best_sibi_v2.pt"
EPS = 0.002
TRAIN_TIMEOUT = 60 * 60  # 60 menit hard cap per eksperimen

BASELINE = {
    "name": "exp00_baseline_v2",
    "epochs": 30, "imgsz": 640, "batch": 96,
    "patience": 30, "cache": "ram", "workers": 8, "seed": 42,
}

# Proposal queue — urutan dari program.md "Directions to Explore".
# Setiap proposal: fungsi(prev_config_dict) -> config_dict baru + rasional.
PROPOSALS = [
    ("exp01_aug_flip",
     "fliplr 0.5 dgn flip_idx identitas (terverifikasi empiris) — augmentasi valid",
     lambda c: {**c, "fliplr": 0.5}),
    ("exp02_aug_low",
     "augmentasi ringan: hsv default, degrees 8, translate 0.15, scale 0.6",
     lambda c: {**c, "degrees": 8.0, "translate": 0.15, "scale": 0.6}),
    ("exp03_mosaic_low",
     "mosaic diturunkan 1.0 -> 0.3, close_mosaic 10 (tangan biasanya di tengah frame)",
     lambda c: {**c, "mosaic": 0.3, "close_mosaic": 10}),
    ("exp04_imgsz800",
     "imgsz 640 -> 800 (tangan kecil di foto full-body lemlitbang), batch disesuaikan",
     lambda c: {**c, "imgsz": 800, "batch": 64}),
    ("exp05_lr_cos",
     "lr0 0.01 -> 0.004 + cos_lr true (fine-tune stabil)",
     lambda c: {**c, "lr0": 0.004, "cos_lr": True}),
    ("exp06_kpt_gain",
     "naikkan pose gain 12->16, kpt gain 2->3 (target pose mAP50)",
     lambda c: {**c, "pose": 16.0, "kpt": 3.0}),
    ("exp07_flip00",
     "fliplr 0.0 — cek apakah flip justru merusak (kontrol vs exp01)",
     lambda c: {**c, "fliplr": 0.0}),
    ("exp08_hsv_up",
     "hsv_h .015->.02, hsv_s .7->.85, hsv_v .4->.55",
     lambda c: {**c, "hsv_h": 0.02, "hsv_s": 0.85, "hsv_v": 0.55}),
    ("exp09_mixup_low",
     "mixup 0.1 — variasi pose antar-huruf",
     lambda c: {**c, "mixup": 0.1}),
    ("exp10_epochs60",
     "budget ganda 60 epoch — cek apakah 30 epoch underfit",
     lambda c: {**c, "epochs": 60}),
]


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def read_results():
    rows = []
    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def best_so_far():
    rows = [r for r in read_results() if r.get("pose_map50") is not None and r.get("kept")]
    if not rows:
        return None, None
    b = max(rows, key=lambda r: r["pose_map50"])
    return b["pose_map50"], b


def append_result(row):
    with open(RESULTS, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def journal(line):
    with open(JOURNAL, "a") as f:
        f.write(line + "\n")


def to_yaml(cfg):
    lines = []
    for k, v in cfg.items():
        if isinstance(v, bool):
            v = "true" if v else "false"
        lines.append(f"{k}: {v}")
    return "\n".join(lines) + "\n"


def git_commit(msg):
    subprocess.run(["git", "-C", WPC, "add", "-A"], check=False)
    r = subprocess.run(["git", "-C", WPC, "commit", "-m", msg],
                       capture_output=True, text=True, check=False)
    subprocess.run(["git", "-C", WPC, "push", "origin", "main"],
                  capture_output=True, text=True, check=False)
    return r.stdout + r.stderr


def save_best_pt(tag):
    """Salin best.pt eksperimen juara ke lokasi artefak tetap di molab."""
    return remote_cmd(
        f"cp /marimo/runs_v2/{tag}/weights/best.pt {BEST_PT_REMOTE} && "
        f"cp /marimo/runs_v2/{tag}/args.yaml /marimo/artifacts/best_args.yaml && "
        f"echo SAVED", timeout=120)


def ensure_molab_ready():
    """Pastikan direktori ratchet + trainer ada di molab."""
    remote_cmd("mkdir -p /marimo/ratchet /marimo/artifacts /marimo/runs_v2", timeout=60)
    local_trainer = os.path.join(WPC, "scripts", "train_sibi_v2.py")
    put_text("/marimo/train_sibi_v2.py", open(local_trainer).read())


def run_one(tag, rationale, mutate):
    cur_score, cur_row = best_so_far()
    prev = cur_row["config"] if cur_row else dict(BASELINE)
    prev.pop("name", None)
    cfg = {"name": tag, **mutate(prev)}
    print(f"\n=== {tag}: {rationale}", flush=True)
    print(f"    config: {json.dumps(cfg)}", flush=True)
    journal(f"\n## {tag} — {now()}\n- {rationale}\n- config: `{json.dumps(cfg)}`")

    launch_training(tag, to_yaml(cfg))
    t0 = time.time()
    pose, box, tail = poll_result(tag, TRAIN_TIMEOUT)
    dur = time.time() - t0

    if pose is None:
        print(f"    GAGAL/NA ({dur:.0f}s) — tail:\n{tail[-400:]}", flush=True)
        journal(f"- HASIL: GAGAL — revert.")
        append_result({"tag": tag, "rationale": rationale, "config": cfg,
                       "pose_map50": None, "kept": False, "duration_s": round(dur),
                       "ts": now(), "error": tail[-500:]})
        return False

    base_txt = f"(baseline {cur_score:.4f})" if cur_score is not None else "(baseline baru)"
    improved = cur_score is None or pose > cur_score + EPS
    print(f"    pose mAP50={pose:.4f} box={box:.4f} dalam {dur/60:.1f} menit "
          f"{'-> KEEP' if improved else '-> REVERT'} {base_txt}", flush=True)
    row = {"tag": tag, "rationale": rationale, "config": cfg,
           "pose_map50": pose, "box_map50": box, "kept": improved,
           "duration_s": round(dur), "ts": now()}
    append_result(row)

    if improved:
        with open(BEST_CFG, "w") as f:
            f.write(to_yaml(cfg))
        with open(os.path.join(WPC, "configs", "experiments", f"{tag}.yaml"), "w") as f:
            f.write(to_yaml(cfg))
        save_best_pt(tag)
        git_commit(f"ratchet KEEP {tag}: pose mAP50 {pose:.4f} "
                   f"(prev {cur_score if cur_score is not None else 'NA'}) — {rationale}")
        journal(f"- HASIL: pose mAP50 **{pose:.4f}**, box {box:.4f} — **KEEP** {base_txt}")
    else:
        with open(os.path.join(WPC, "configs", "experiments", f"{tag}.yaml"), "w") as f:
            f.write(to_yaml(cfg))
        git_commit(f"ratchet REVERT {tag}: pose mAP50 {pose:.4f} <= {cur_score} — {rationale}")
        journal(f"- HASIL: pose mAP50 {pose:.4f}, box {box:.4f} — REVERT {base_txt}")
    return improved


def main():
    if "--status" in sys.argv:
        for r in read_results():
            print(f"{'KEEP ' if r.get('kept') else 'RVT  '} {r['tag']:<22} "
                  f"pose mAP50={r.get('pose_map50')} ({r.get('duration_s', '?')}s)")
        s, b = best_so_far()
        print(f"\nBEST: {s} by {b['tag'] if b else '-'}")
        return 0

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    ensure_molab_ready()
    if not read_results():
        # eksperimen 0 = baseline v2 (metrik pembanding)
        journal(f"\n# Ratchet Journal — mulai {now()}")
        run_one(BASELINE["name"], "baseline v2: ultralytics default 30 epoch (pembanding)",
                lambda c: dict(BASELINE))
    done_tags = {r["tag"] for r in read_results()}
    for tag, rationale, mutate in PROPOSALS:
        if len(done_tags) >= 1 + n and tag in done_tags:
            continue
        if n <= 0:
            break
        if tag in done_tags:
            continue
        run_one(tag, rationale, mutate)
        n -= 1
    s, b = best_so_far()
    print(f"\nSELESAI. BEST pose mAP50 = {s} ({b['tag'] if b else '-'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
