#!/usr/bin/env python3
"""SIBI YOLO26-pose retrain — Kaggle T4 x2 (rezal69).

Pipeline (lanjutan ratchet WPC, baseline exp00 molab = POSE mAP50 0.8338):
  1. Attach 2 dataset Kaggle (combined-sibi + lemlitbang, format folder-huruf)
  2. Download Roboflow sibi-bieme v2 (49 kelas, bbox human-label, YOLO26 export)
  3. Clone WPC (converter v2 + trainer v2 + baseline handkp best.pt)
  4. Konversi 3 sumber -> YOLO26-pose 49 kelas (MediaPipe 21 kpt, split frozen)
  5. Train yolo26m-pose fine-tune dari handkp baseline; OOM -> yolo26s-pose;
     DDP 2 GPU T4, fallback 1 GPU; batch 16 -> 8.
  6. Output /kaggle/working: dataset hasil konversi + best.pt + metrik
     (dataset konversi dipakai kernel eksperimen berikutnya via kernel_sources).
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

W = '/kaggle/working'
GHPAT = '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'
RF_URL = 'https://app.roboflow.com/ds/q2ZqNwrvai?key=SP4bAgvhw3'
T0 = time.time()

# baseline exp00 molab (harus identik supaya ratchet apple-to-apple)
EPOCHS = 30
IMGSZ = 640
PATIENCE = 30
SEED = 42


def sh(cmd, check=True):
    print(f'\n$ {cmd}', flush=True)
    rc = subprocess.run(cmd, shell=True, cwd=W).returncode
    if check and rc != 0:
        raise RuntimeError(f'FAILED rc={rc}: {cmd}')
    return rc


def step(msg):
    print(f'\n===== [{time.time() - T0:7.0f}s] {msg} =====', flush=True)


# ---------- 0. env ----------
step('ENV & GPU')
sh('nvidia-smi', check=False)
print(sys.version)
sh('df -h /kaggle/working | tail -1', check=False)
import torch  # noqa: E402
print('torch (preinstall):', torch.__version__, '| cuda?',
      torch.cuda.is_available(), '| ngpu', torch.cuda.device_count())
NGPU = torch.cuda.device_count()
assert NGPU >= 1, 'TIDAK ADA GPU — cek accelerator kernel!'

# ---------- 1. deps ----------
step('pip install ultralytics 8.4.188 (YOLO26) + mediapipe')
sh(f'{sys.executable} -m pip install -q ultralytics==8.4.188 mediapipe', check=False)
import ultralytics  # noqa: E402
print('torch (post-install):', torch.__version__, '| ultralytics',
      ultralytics.__version__)

# ---------- 2. WPC ----------
step('Clone WPC (scripts + baseline handkp)')
sh(f'git clone --depth 1 -q https://{GHPAT}@github.com/ILoveTahuTek/WPC.git {W}/WPC')
BASE_M = f'{W}/WPC/weights/yolo26m_pose_handkp_best.pt'
assert os.path.exists(BASE_M), 'baseline handkp best.pt hilang dari WPC'

# ---------- 3. Roboflow ----------
step('Download Roboflow sibi-bieme v2 (49 kelas)')
sh(f'curl -sSfL -o {W}/roboflow.zip "{RF_URL}"')
sh(f'mkdir -p {W}/roboflow && unzip -q -o {W}/roboflow.zip -d {W}/roboflow '
   f'&& rm {W}/roboflow.zip')
rf = f'{W}/roboflow'
if not os.path.exists(f'{rf}/data.yaml'):
    cands = [d for d in glob.glob(f'{rf}/**', recursive=True)
             if os.path.isdir(d) and os.path.exists(f'{d}/data.yaml')]
    assert cands, 'data.yaml roboflow tidak ditemukan'
    rf = cands[0]
print('RF root:', rf)

# ---------- 4. discovery input Kaggle ----------
step('Discovery dataset Kaggle ter-attach')


def find_input(hint):
    for d in sorted(glob.glob('/kaggle/input/*')):
        if hint in os.path.basename(d).lower():
            return d
    return None


D_COMBINED = find_input('combined-sibi')
D_LEMLIT = find_input('lemlitbang')
if D_COMBINED is None or D_LEMLIT is None:
    step('Input tidak ter-mount — fallback kagglehub download (publik)')
    sh(f'{sys.executable} -m pip install -q kagglehub', check=False)
    import kagglehub  # noqa: E402
    if D_COMBINED is None:
        D_COMBINED = kagglehub.dataset_download(
            'alfarizy29/combined-sibi-dataset')
    if D_LEMLIT is None:
        D_LEMLIT = kagglehub.dataset_download(
            'mlanangafkaar/datasets-lemlitbang-sibi-alphabets')
print('combined:', D_COMBINED)
print('lemlitbang:', D_LEMLIT)
sh(f'find {D_COMBINED} -maxdepth 2 -type d | head -20', check=False)
sh(f'find {D_LEMLIT} -maxdepth 2 -type d | head -20', check=False)

# ---------- 5. konversi ----------
step('Konversi 3 sumber -> YOLO26-pose 49 kelas (MediaPipe multi-attempt)')
DS = f'{W}/sibi_v2_49cls'
if not os.path.exists(f'{DS}/data.yaml'):
    nworker = min(8, os.cpu_count() or 4)
    sh(f'{sys.executable} {W}/WPC/scripts/convert_sibi_v2.py '
       f'--rf {rf} '
       f'--root combined={D_COMBINED} '
       f'--root lemlitbang={D_LEMLIT} '
       f'--out {DS} --workers {nworker} '
       f'--model-path {W}/hand_landmarker.task')
rep = json.load(open(f'{DS}/conversion_report.json'))
print('SPLIT:', rep['split'])
print('mediapipe ok/gagal:', rep['mediapipe_ok'], '/', rep['mediapipe_gagal'])
assert rep['split']['train'] > 5000, 'split train aneh — konversi bermasalah'

# roboflow mentah + model mediapipe tidak perlu dibawa ke output
shutil.rmtree(f'{W}/roboflow', ignore_errors=True)
os.path.exists(f'{W}/hand_landmarker.task') and os.remove(f'{W}/hand_landmarker.task')

# ---------- 6. training + fallback OOM ----------
step('Training yolo26m-pose (OOM -> yolo26s-pose; DDP 2 GPU -> 1 GPU)')
sh(f"sed -i \"s#project='/marimo/runs_v2'#project='{W}/runs_v2'#\" "
   f'{W}/WPC/scripts/train_sibi_v2.py')
# FIX v2 bug: DDP mode model.train() return dict (tanpa save_dir) — deterministik
# pakai path project/name langsung (exist_ok=True menjamin nama run persis)
sh(f"sed -i \"s#best_pt = str(res.save_dir) + '/weights/best.pt'#"
   f"best_pt = f'{W}/runs_v2/' + name + '/weights/best.pt'#\" "
   f'{W}/WPC/scripts/train_sibi_v2.py')

DATA = f'{DS}/data.yaml'
DEV = '0,1' if NGPU >= 2 else '0'


def write_cfg(name, batch, device):
    path = f'{W}/cfg_{name}.yaml'
    open(path, 'w').write(
        f'name: {name}\n'
        f'epochs: {EPOCHS}\n'
        f'imgsz: {IMGSZ}\n'
        f'batch: {batch}\n'
        f'patience: {PATIENCE}\n'
        f'cache: ram\n'
        f'workers: 4\n'
        f'seed: {SEED}\n'
        f"device: '{device}'\n")
    return path


def attempt(name, batch, device, base):
    cfg = write_cfg(name, batch, device)
    print(f'\n>>> ATTEMPT {name}: base={base} batch={batch} device={device}',
          flush=True)
    p = subprocess.run(
        f'{sys.executable} {W}/WPC/scripts/train_sibi_v2.py '
        f'--config {cfg} --base {base} --data {DATA}',
        shell=True, cwd=W, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log = p.stdout or ''
    open(f'{W}/train_{name}.log', 'w').write(log)
    print(f'rc={p.returncode} | tail log {name}:')
    print('\n'.join(log.splitlines()[-30:]), flush=True)
    oom = ('OutOfMemoryError' in log) or ('CUDA out of memory' in log)
    return p.returncode, log, oom


seq = ([('m_b16', 16, DEV, BASE_M),
        ('s_b16', 16, DEV, 'yolo26s-pose.pt'),
        ('m_b8_1gpu', 8, '0', BASE_M),
        ('s_b8_1gpu', 8, '0', 'yolo26s-pose.pt')]
       if NGPU >= 2 else
       [('m_b16', 16, '0', BASE_M),
        ('s_b16', 16, '0', 'yolo26s-pose.pt'),
        ('m_b8_1gpu', 8, '0', BASE_M),
        ('s_b8_1gpu', 8, '0', 'yolo26s-pose.pt')])

won, won_log = None, ''
for name, batch, device, base in seq:
    rc, log, oom = attempt(name, batch, device, base)
    if rc == 0:
        won, won_log = name, log
        break
    print(f'attempt {name} gagal (oom={oom}) — lanjut fallback', flush=True)

assert won, 'SEMUA ATTEMPT TRAINING GAGAL — lihat train_*.log'

# ---------- 7. artefak ----------
step(f'Export artefak (winner: {won})')
best = f'{W}/runs_v2/{won}/weights/best.pt'
assert os.path.exists(best), f'best.pt tidak ada di {best}'
shutil.copy(best, f'{W}/best_{won}.pt')

pose50 = box50 = metrics = None
for line in won_log.splitlines():
    if line.startswith('POSE_MAP50='):
        pose50 = float(line.split('=', 1)[1])
    elif line.startswith('BOX_MAP50='):
        box50 = float(line.split('=', 1)[1])
    elif line.startswith('METRICS_JSON='):
        metrics = line.split('=', 1)[1]

summary = {
    'winner': won, 'pose_map50': pose50, 'box_map50': box50,
    'baseline_molab_exp00_pose_map50': 0.8338,
    'epochs': EPOCHS, 'imgsz': IMGSZ, 'seed': SEED,
    'split': rep['split'], 'gpu': os.popen('nvidia-smi -L').read().strip(),
    'torch': torch.__version__, 'ultralytics': ultralytics.__version__,
    'durasi_detik': round(time.time() - T0, 1),
}
open(f'{W}/SUMMARY.json', 'w').write(json.dumps(summary, indent=2))
print('POSE_MAP50=' + (str(pose50) if pose50 is not None else 'NA'))
print('BOX_MAP50=' + (str(box50) if box50 is not None else 'NA'))
print('SUMMARY=' + json.dumps(summary))
step(f'SELESAI — winner {won} | best_{won}.pt | dataset sibi_v2_49cls/ di output')
