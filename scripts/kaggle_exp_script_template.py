#!/usr/bin/env python3
"""Ratchet experiment kernel (autoresearch SIBI v2, Kaggle T4x2).

Parametrik: konfigurasi eksperimen dari exp_config.yaml yang di-bundle
bersama kernel ini. Input datang dari kernel_sources = output kernel
baseline (sibi_v2_49cls/ + WPC/ + handkp best.pt), jadi TANPA konversi
ulang (~25 menit hemat per eksperimen).

Rantai fallback identik baseline: m@b16 DDP -> s@b16 DDP ->
m@b8 1gpu -> s@b8 1gpu (OOM -> yolo26s-pose sesuai instruksi user).
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

W = '/kaggle/working'
T0 = time.time()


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
import torch  # noqa: E402
NGPU = torch.cuda.device_count()
assert NGPU >= 1, 'TIDAK ADA GPU'

# ---------- 1. deps ----------
step('pip install ultralytics 8.4.188')
sh(f'{sys.executable} -m pip install -q ultralytics==8.4.188', check=False)
import ultralytics  # noqa: E402
print('torch', torch.__version__, '| ultralytics', ultralytics.__version__)

# ---------- 2. locate baseline output ----------
step('Locate dataset (kernel_sources)')


def find_src():
    for d in sorted(glob.glob('/kaggle/input/**', recursive=True)):
        if os.path.isdir(d) and os.path.exists(f'{d}/sibi_v2_49cls/data.yaml'):
            return d
    raise RuntimeError('sibi_v2_49cls tidak ditemukan di input')


SRC = find_src()
DS = f'{SRC}/sibi_v2_49cls'
print('SRC:', SRC)

# FIX: data.yaml hasil konversi punya 'path:' ABSOLUT (/kaggle/working/...)
# yang tidak valid saat dataset di-mount read-only di /kaggle/input/...
# -> tulis yaml patched di /kaggle/working menunjuk DS aktual.
import re as _re  # noqa: E402
_dyt = open(f'{DS}/data.yaml').read()
_dyt = _re.sub(r'(?m)^path:.*$', f'path: {DS}', _dyt)
DATA_PATCHED = f'{W}/data_exp.yaml'
open(DATA_PATCHED, 'w').write(_dyt)
print('data.yaml patched ->', DATA_PATCHED)

# trainer + baseline model dari output baseline (read-only mount)
shutil.copy(f'{SRC}/WPC/scripts/train_sibi_v2.py', f'{W}/train_sibi_v2.py')
sh(f"sed -i \"s#project='/marimo/runs_v2'#project='{W}/runs_v2'#\" "
   f'{W}/train_sibi_v2.py')
# FIX DDP: model.train() return dict (tanpa save_dir) — pakai path deterministik
sh(f"sed -i \"s#best_pt = str(res.save_dir) + '/weights/best.pt'#"
   f"best_pt = f'{W}/runs_v2/' + name + '/weights/best.pt'#\" "
   f'{W}/train_sibi_v2.py')
BASE_M = f'{SRC}/WPC/weights/yolo26m_pose_handkp_best.pt'
assert os.path.exists(BASE_M), 'handkp best.pt tidak ada di SRC'

# ---------- 3. config eksperimen ----------
import yaml  # noqa: E402

# Konfigurasi DI-EMBED oleh driver (kaggle CLI hanya upload code_file,
# file terpisah TIDAK ikut). Marker di-patch saat push; fallback cari file.
EXP_CONFIG_RAW = '''___EXP_CONFIG___'''
if '___EXP_CONFIG___' not in EXP_CONFIG_RAW:
    CFG = yaml.safe_load(EXP_CONFIG_RAW) or {}
else:
    cfg_path = None
    for c in ('/kaggle/src/exp_config.yaml', f'{W}/exp_config.yaml',
              os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'exp_config.yaml'),
              '/kaggle/working/exp_config.yaml'):
        if os.path.exists(c):
            cfg_path = c
            break
    assert cfg_path, 'exp_config.yaml tidak ditemukan di bundle kernel'
    CFG = yaml.safe_load(open(cfg_path))
EXP = CFG.pop('name', 'exp')
print('EXPERIMENT:', EXP)
print('CONFIG:', json.dumps(CFG))
DEFAULTS = dict(epochs=30, imgsz=640, batch=16, patience=30, cache='ram',
                workers=4, seed=42)
FULL = dict(DEFAULTS)
FULL.update(CFG)
BATCH = FULL.pop('batch', 16)

# ---------- 4. train + fallback OOM ----------
step(f'Training {EXP} (m -> s on OOM; DDP -> 1 GPU)')
DATA = DATA_PATCHED
DEV = '0,1' if NGPU >= 2 else '0'


def write_cfg(name, batch, device):
    path = f'{W}/cfg_{name}.yaml'
    lines = [f'name: {name}']
    for k, v in FULL.items():
        if isinstance(v, bool):
            lines.append(f'{k}: {"true" if v else "false"}')
        else:
            lines.append(f'{k}: {v}')
    lines.append(f'batch: {batch}')
    lines.append(f"device: '{device}'")
    open(path, 'w').write('\n'.join(lines) + '\n')
    return path


def attempt(name, batch, device, base):
    cfg = write_cfg(name, batch, device)
    print(f'\n>>> ATTEMPT {name}: base={base} batch={batch} device={device}',
          flush=True)
    p = subprocess.run(
        f'{sys.executable} {W}/train_sibi_v2.py '
        f'--config {cfg} --base {base} --data {DATA}',
        shell=True, cwd=W, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log = p.stdout or ''
    open(f'{W}/train_{name}.log', 'w').write(log)
    print(f'rc={p.returncode} | tail log {name}:')
    print('\n'.join(log.splitlines()[-30:]), flush=True)
    oom = ('OutOfMemoryError' in log) or ('CUDA out of memory' in log)
    return p.returncode, log, oom


seq = ([('m', 16, DEV), ('s', 16, DEV), ('m', 8, '0'), ('s', 8, '0')]
       if BATCH == 16 else
       [('m', BATCH, DEV), ('s', BATCH, DEV), ('m', 8, '0'), ('s', 8, '0')])
won, won_log = None, ''
for scale, batch, device in seq:
    name = f'{EXP}_{scale}_b{batch}' + ('' if device == DEV else '_1gpu')
    base = BASE_M if scale == 'm' else 'yolo26s-pose.pt'
    rc, log, oom = attempt(name, batch, device, base)
    if rc == 0:
        won, won_log = name, log
        break
    print(f'attempt {name} gagal (oom={oom}) — lanjut fallback', flush=True)
assert won, 'SEMUA ATTEMPT GAGAL — cek train_*.log'

# ---------- 5. artefak ----------
step(f'Export artefak (winner: {won})')
best = f'{W}/runs_v2/{won}/weights/best.pt'
assert os.path.exists(best)
shutil.copy(best, f'{W}/best_{won}.pt')

pose50 = box50 = None
for line in won_log.splitlines():
    if line.startswith('POSE_MAP50='):
        pose50 = float(line.split('=', 1)[1])
    elif line.startswith('BOX_MAP50='):
        box50 = float(line.split('=', 1)[1])

summary = {'experiment': EXP, 'winner': won, 'pose_map50': pose50,
           'box_map50': box50,
           'config': {'name': EXP, **FULL, 'batch': BATCH, 'device': DEV},
           'gpu': os.popen('nvidia-smi -L').read().strip(),
           'torch': torch.__version__, 'ultralytics': ultralytics.__version__,
           'durasi_detik': round(time.time() - T0, 1)}
open(f'{W}/SUMMARY.json', 'w').write(json.dumps(summary, indent=2))
print('POSE_MAP50=' + (str(pose50) if pose50 is not None else 'NA'))
print('BOX_MAP50=' + (str(box50) if box50 is not None else 'NA'))
print('SUMMARY=' + json.dumps(summary))
step(f'SELESAI {EXP} — winner {won}')
