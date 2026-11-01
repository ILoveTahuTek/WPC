#!/usr/bin/env python3
"""Kernel exp11_huruf24 — retrain 24 huruf statis SIBI (tanpa J, Z, kata, angka).

Dataset v2 49 kelas dipakai ulang apa adanya (read-only, tidak diubah, tidak
dihapus). Penyaringan terjadi saat runtime:
  - kelas: 25 huruf minus Z (J memang tidak ada di dataset) -> 24 huruf, ID
    di-remap 0..23 sesuai urutan asli;
  - gambar: dibuang bila tidak punya satu pun instance huruf, sehingga
    gesture kata/angka tidak ikut sebagai background — skor benar-benar murni.
Resep training identik champion exp06b_kpt_gain (60 epoch, m@b16, kpt gain).
Pasca-training: val murni pada split val yang tersaring -> mAP50 + mAP50-95
(pose & box), confusion matrix BERANGKA (counts + row-normalized), CSV per
kelas, CSV top-confusion, SUMMARY.json.

Fallback OOM identik template: m@b16 DDP -> s@b16 DDP -> m@b8 1gpu -> s@b8 1gpu.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

W = '/kaggle/working'
T0 = time.time()
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
DROP_LETTERS = ('J', 'Z')   # J tidak ada di dataset; Z dikeluarkan sesuai kebutuhan


def sh(cmd, check=True):
    print(f'\n$ {cmd}', flush=True)
    rc = subprocess.run(cmd, shell=True, cwd=W).returncode
    if check and rc != 0:
        raise RuntimeError(f'FAILED rc={rc}: {cmd}')
    return rc


def step(msg):
    print(f'\n===== [{time.time() - T0:7.0f}s] {msg} =====', flush=True)


def keep_letters(names):
    """Indeks kelas huruf statis: satu karakter alfabet, bukan J/Z."""
    return [i for i, n in enumerate(names)
            if len(n) == 1 and n.isalpha() and n.upper() not in DROP_LETTERS]


def filter_split(ds_root, img_rel, fd_root, old2new, counts):
    """Saring satu split. Symlink gambar yang punya >=1 huruf; label di-remap.
    Image tanpa huruf dibuang (bukan jadi background). counts[new_id] += 1.
    Return (dipakai, dibuang)."""
    src_img = os.path.join(ds_root, img_rel)
    lbl_rel = img_rel.replace('images', 'labels', 1)
    src_lbl = os.path.join(ds_root, lbl_rel)
    assert os.path.isdir(src_img), f'tidak ada {src_img}'
    assert os.path.isdir(src_lbl), f'tidak ada {src_lbl}'
    split = os.path.basename(img_rel.rstrip('/'))
    dst_img, dst_lbl = f'{fd_root}/images/{split}', f'{fd_root}/labels/{split}'
    os.makedirs(dst_img, exist_ok=True)
    os.makedirs(dst_lbl, exist_ok=True)
    files = sorted(f for f in os.listdir(src_img) if f.lower().endswith(IMG_EXTS))

    def one(fn):
        stem = os.path.splitext(fn)[0]
        lp = os.path.join(src_lbl, stem + '.txt')
        rows = []
        if os.path.exists(lp):
            for line in open(lp):
                p = line.split()
                if not p:
                    continue
                c = int(float(p[0]))
                if c in old2new:
                    rows.append([str(old2new[c])] + p[1:])
        return fn, stem, rows

    used = dropped = 0
    with ThreadPoolExecutor(16) as ex:
        for fn, stem, rows in ex.map(one, files):
            if not rows:
                dropped += 1
                continue
            dstp = os.path.join(dst_img, fn)
            if os.path.lexists(dstp):
                os.remove(dstp)
            os.symlink(os.path.abspath(os.path.join(src_img, fn)), dstp)
            with open(os.path.join(dst_lbl, stem + '.txt'), 'w') as f:
                f.write('\n'.join(' '.join(r) for r in rows) + '\n')
            if counts is not None:
                for r in rows:
                    counts[int(r[0])] = counts.get(int(r[0]), 0) + 1
            used += 1
    return used, dropped


def choose_orientation(m, nc, gt_counts):
    """Verifikasi orientasi confusion matrix ultralytics dengan jumlah GT val.
    Baris=aktual => jumlah tiap baris == GT kelas itu (TP+FN+salah baca semua
    ada di barisnya). Kecocokan eksak diutamakan; bila dua-duanya cocok atau
    dua-duanya tidak (kasus ambigu), pakai deviasi relatif terkecil. Return
    (matrix (nc+1)x(nc+1), bukti orientasi)."""
    import numpy as np
    gt = np.asarray([gt_counts.get(i, 0) for i in range(nc)], dtype=float)
    row = m[:nc, :].sum(1)
    col = m[:, :nc].sum(0)
    atol = max(2.0, 0.005 * gt.sum())
    ok_row = bool(np.allclose(row, gt, atol=atol))
    ok_col = bool(np.allclose(col, gt, atol=atol))
    dev_row = float(np.abs(row - gt).sum() / max(gt.sum(), 1.0))
    dev_col = float(np.abs(col - gt).sum() / max(gt.sum(), 1.0))
    ev = {'gt_total': int(gt.sum()), 'dev_baris': round(dev_row, 6),
          'dev_kolom': round(dev_col, 6), 'cocok_eksak_baris': ok_row,
          'cocok_eksak_kolom': ok_col}
    if ok_row and not ok_col:
        ev['orientasi'] = 'baris=aktual'
        return m, ev
    if ok_col and not ok_row:
        ev['orientasi'] = 'kolom=aktual, ditranspos'
        return m.T, ev
    ev['orientasi'] = ('baris=aktual (fallback deviasi; eksak ambigu)'
                       if dev_row <= dev_col else
                       'kolom=aktual, ditranspos (fallback deviasi; eksak ambigu)')
    return (m, ev) if dev_row <= dev_col else (m.T, ev)


def render_cm(mat, labels, path, title, normalize=False, dpi=200):
    """PNG confusion matrix BERANGKA — tiap sel ada angkanya."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    m = np.asarray(mat, dtype=float)
    disp = (m / np.maximum(m.sum(1, keepdims=True), 1e-9)) if normalize else m
    n = len(labels)
    fig, ax = plt.subplots(figsize=(16.5, 15), dpi=dpi, constrained_layout=True)
    vmax = 1.0 if normalize else max(float(m.max()), 1.0)
    im = ax.imshow(disp, cmap='Blues', vmin=0.0, vmax=vmax)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel('Prediksi', fontsize=11)
    ax.set_ylabel('Aktual', fontsize=11)
    ax.set_title(title, fontsize=13, pad=12)
    ax.set_xticks(np.arange(-.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-.5, n, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=0.4)
    ax.tick_params(which='minor', length=0)
    dmax = float(disp.max()) or 1.0
    for i in range(n):
        for j in range(n):
            v = m[i, j]
            txt = f'{v:.2f}' if normalize else str(int(round(v)))
            if float(v) == 0.0:
                color = '#c8c8c8'
            else:
                color = 'white' if disp[i, j] > 0.6 * dmax else '#111111'
            ax.text(j, i, txt, ha='center', va='center', fontsize=5.8, color=color)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.savefig(path)
    plt.close(fig)


def perclass_table(metric_obj):
    """{class_id: (P, R, F1, mAP50, mAP50-95)} satu sisi metrik (pose/box)."""
    out = {}
    idx = list(getattr(metric_obj, 'ap_class_index', []) or [])
    p, r = metric_obj.p, metric_obj.r
    ap50, ap = metric_obj.ap50, metric_obj.ap
    for k, ci in enumerate(idx):
        pv, rv = float(p[k]), float(r[k])
        f1 = 0.0 if (pv + rv) == 0 else 2 * pv * rv / (pv + rv)
        out[int(ci)] = (pv, rv, f1, float(ap50[k]), float(ap[k]))
    return out


def main():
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

    # ---------- 2. locate dataset (kernel_sources) ----------
    step('Locate dataset (kernel_sources)')

    def find_src():
        for d in sorted(glob.glob('/kaggle/input/**', recursive=True)):
            if os.path.isdir(d) and os.path.exists(f'{d}/sibi_v2_49cls/data.yaml'):
                return d
        raise RuntimeError('sibi_v2_49cls tidak ditemukan di input')

    SRC = find_src()
    DS = f'{SRC}/sibi_v2_49cls'
    print('SRC:', SRC)
    shutil.copy(f'{SRC}/WPC/scripts/train_sibi_v2.py', f'{W}/train_sibi_v2.py')
    sh(f"sed -i \"s#project='/marimo/runs_v2'#project='{W}/runs_v2'#\" "
       f'{W}/train_sibi_v2.py')
    sh(f"sed -i \"s#best_pt = str(res.save_dir) + '/weights/best.pt'#"
       f"best_pt = f'{W}/runs_v2/' + name + '/weights/best.pt'#\" "
       f'{W}/train_sibi_v2.py')
    BASE_M = f'{SRC}/WPC/weights/yolo26m_pose_handkp_best.pt'
    assert os.path.exists(BASE_M), 'handkp best.pt tidak ada di SRC'

    # ---------- 3. config eksperimen ----------
    import yaml  # noqa: E402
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

    # ---------- 4. saring dataset -> 24 huruf ----------
    step('Saring dataset v2 (49 kelas) -> 24 huruf murni')
    src_yaml = yaml.safe_load(open(f'{DS}/data.yaml'))
    names = src_yaml['names']
    if isinstance(names, dict):
        names = [names[i] for i in range(len(names))]
    keep_old = keep_letters(names)
    keep_names = [names[i] for i in keep_old]
    assert len(keep_old) == 24, f'harus 24 huruf, dapat {len(keep_old)}: {keep_names}'
    old2new = {o: i for i, o in enumerate(keep_old)}
    print('24 huruf:', ', '.join(keep_names))
    FD = f'{W}/sibi_v2_24huruf'
    if os.path.exists(FD):
        shutil.rmtree(FD)

    split_stats, val_counts = {}, {}
    for split, rel in (('train', src_yaml['train']), ('val', src_yaml['val']),
                       ('test', src_yaml['test'])):
        counts = {} if split == 'val' else None
        used, dropped = filter_split(DS, rel, FD, old2new, counts)
        split_stats[split] = {'used': used, 'dropped': dropped}
        print(f'{split}: dipakai {used}, dibuang {dropped}')
        if split == 'val':
            val_counts = counts or {}

    lines = [f'path: {FD}', 'train: images/train', 'val: images/val',
             'test: images/test', '', f"kpt_shape: {src_yaml['kpt_shape']}",
             'flip_idx: [' + ', '.join(str(x) for x in src_yaml['flip_idx']) + ']',
             '', 'names:']
    lines += [f'  {i}: {n}' for i, n in enumerate(keep_names)]
    with open(f'{FD}/data.yaml', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    DATA_F = f'{FD}/data.yaml'

    # ---------- 5. training + fallback OOM ----------
    step(f'Training {EXP} (m -> s on OOM; DDP -> 1 GPU)')
    DEV = '0,1' if NGPU >= 2 else '0'

    def write_cfg(name, batch, device):
        path = f'{W}/cfg_{name}.yaml'
        ls = [f'name: {name}']
        for k, v in FULL.items():
            if isinstance(v, bool):
                ls.append(f'{k}: {"true" if v else "false"}')
            else:
                ls.append(f'{k}: {v}')
        ls.append(f'batch: {batch}')
        ls.append(f"device: '{device}'")
        open(path, 'w').write('\n'.join(ls) + '\n')
        return path

    def attempt(name, batch, device, base):
        cfg = write_cfg(name, batch, device)
        print(f'\n>>> ATTEMPT {name}: base={base} batch={batch} device={device}',
              flush=True)
        p = subprocess.run(
            f'{sys.executable} {W}/train_sibi_v2.py '
            f'--config {cfg} --base {base} --data {DATA_F}',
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

    # ---------- 6. eval murni + confusion matrix berangka ----------
    step(f'Eval murni 24 huruf (winner: {won})')
    import numpy as np  # noqa: E402
    from ultralytics import YOLO  # noqa: E402
    best = f'{W}/runs_v2/{won}/weights/best.pt'
    assert os.path.exists(best), best
    shutil.copy(best, f'{W}/best_{won}.pt')

    vm = YOLO(best).val(data=DATA_F, split='val',
                        imgsz=int(FULL.get('imgsz', 640)), batch=32,
                        name='eval24', exist_ok=True, plots=False)
    rd = {k: float(v) for k, v in dict(vm.results_dict).items()}

    def pick(suffix):
        for k, v in rd.items():
            if k.endswith(suffix):
                return v
        return None

    pose50 = pick('mAP50(P)')
    pose5095 = pick('mAP50-95(P)')
    box50 = pick('mAP50(B)')
    box5095 = pick('mAP50-95(B)')
    if pose50 is None:
        pose50 = float(vm.pose.map50)
    if pose5095 is None:
        pose5095 = float(vm.pose.map)
    if box50 is None:
        box50 = float(vm.box.map50)
    if box5095 is None:
        box5095 = float(vm.box.map)

    cm_raw = np.asarray(vm.confusion_matrix.matrix, dtype=float)
    cm, orient_ev = choose_orientation(cm_raw, len(keep_names), val_counts)
    labels = keep_names + ['background']

    with open(f'{W}/confusion_matrix.csv', 'w') as f:
        f.write(',' + ','.join(f'pred_{x}' for x in labels) + '\n')
        for i, lab in enumerate(labels):
            f.write(lab + ',' + ','.join(str(int(round(x))) for x in cm[i]) + '\n')

    render_cm(cm, labels, f'{W}/confusion_matrix_counts.png',
              f'Confusion Matrix (jumlah) — {EXP}, val murni 24 huruf')
    render_cm(cm, labels, f'{W}/confusion_matrix_normalized.png',
              f'Confusion Matrix (recall per kelas) — {EXP}, val murni 24 huruf',
              normalize=True)

    pose_tab, box_tab = perclass_table(vm.pose), perclass_table(vm.box)
    with open(f'{W}/per_class_metrics.csv', 'w') as f:
        f.write('kelas,instance_val,pose_P,pose_R,pose_F1,pose_mAP50,pose_mAP50_95,'
                'box_P,box_R,box_F1,box_mAP50,box_mAP50_95\n')
        for i, n in enumerate(keep_names):
            pp, pr, pf, p50, p95 = pose_tab.get(i, (0, 0, 0, 0, 0))
            bp, br, bf, b50, b95 = box_tab.get(i, (0, 0, 0, 0, 0))
            f.write(f'{n},{val_counts.get(i, 0)},{pp:.4f},{pr:.4f},{pf:.4f},'
                    f'{p50:.4f},{p95:.4f},{bp:.4f},{br:.4f},{bf:.4f},'
                    f'{b50:.4f},{b95:.4f}\n')

    ncm = len(keep_names)
    pairs = [(labels[i], labels[j], int(round(cm[i, j])))
             for i in range(ncm + 1) for j in range(ncm + 1)
             if i != j and cm[i, j] > 0]
    pairs.sort(key=lambda x: -x[2])
    with open(f'{W}/top_confusions.csv', 'w') as f:
        f.write('aktual,prediksi,jumlah\n')
        for a, b, c in pairs[:40]:
            f.write(f'{a},{b},{c}\n')

    # ---------- 7. artefak ----------
    step(f'Export artefak (winner: {won})')
    summary = {
        'experiment': EXP, 'winner': won, 'nc': len(keep_names),
        'keep_names': keep_names, 'buang': list(DROP_LETTERS),
        'split_stats': split_stats, 'val_instances': {
            keep_names[k]: v for k, v in sorted(val_counts.items())},
        'pose_map50': pose50, 'pose_map50_95': pose5095,
        'box_map50': box50, 'box_map50_95': box5095,
        'orientasi_cm': orient_ev,
        'config': {'name': EXP, **FULL, 'batch': BATCH, 'device': DEV},
        'gpu': os.popen('nvidia-smi -L').read().strip(),
        'torch': torch.__version__, 'ultralytics': ultralytics.__version__,
        'durasi_detik': round(time.time() - T0, 1)}
    open(f'{W}/SUMMARY.json', 'w').write(json.dumps(summary, indent=2))
    for extra in ('results.csv', 'args.yaml'):
        src = f'{W}/runs_v2/{won}/{extra}'
        if os.path.exists(src):
            shutil.copy(src, f'{W}/{extra}')
    print('POSE_MAP50=' + str(pose50))
    print('POSE_MAP50_95=' + str(pose5095))
    print('BOX_MAP50=' + str(box50))
    print('BOX_MAP50_95=' + str(box5095))
    print('SUMMARY=' + json.dumps(summary))
    step(f'SELESAI {EXP} — winner {won}')


if __name__ == '__main__':
    main()
