#!/usr/bin/env python3
"""Kernel eval_huruf24 — eval murni 24 huruf statis SIBI (best.pt exp11).

Latar: exp11_huruf24 selesai training 60/60 epoch (winner m_b16, dataset
sibi_v2_49cls disaring runtime -> 24 huruf, tanpa J/Z/kata/angka), TAPI
fase eval/ekspornya crash + confusion matrix-nya kosong. Di ultralytics
8.4.188, ConfusionMatrix.process_batch() hanya dipanggil `if args.plots`
(models/yolo/detect/val.py:266) — plots=False membuat matrix nol semua.

Kernel ini TIDAK melatih ulang; ia:
  1. rebuild val split murni (aturan filter identik exp11) di /tmp —
     dataset asli sibi_v2_49cls dipakai apa adanya (read-only);
  2. val pass-A: default (conf 0.001) + plots=True -> mAP resmi +
     confusion matrix native;
  3. val pass-B: conf=0.25 (titik operasi inferensi) -> confusion matrix
     operasional;
  4. ekspor SEMUA artefak berangka (counts + row-normalized, per-kelas,
     top-confusions, SUMMARY.json) — tiap langkah di-try/except supaya
     satu kegagalan tidak menghapus angka yang lain.

Input (kernel_sources / dataset_sources):
  - rezal69/sibi-yolo26-pose-t4x2 (kernel) -> sibi_v2_49cls/ (dataset asli)
  - rezal69/sibi-best-exp11 (dataset)      -> best_exp11_huruf24_m_b16.pt
    (output kernel exp11 tidak bisa dipasang sebagai kernel_sources karena
    statusnya ERROR di Kaggle, jadi best.pt diunggah sebagai dataset.)
"""
import glob
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

W = '/kaggle/working'
T0 = time.time()
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
DROP_LETTERS = ('J', 'Z')   # J memang tidak ada di dataset; Z dikeluarkan


def sh(cmd, check=True):
    print(f'\n$ {cmd}', flush=True)
    rc = os.system(cmd)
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
    """Saring satu split: symlink gambar yang punya >=1 huruf; label
    di-remap. Gambar tanpa huruf dibuang (bukan background). Return
    (dipakai, dibuang)."""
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
            try:
                os.symlink(os.path.abspath(os.path.join(src_img, fn)), dstp)
            except OSError:
                # /tmp tanpa izin symlink -> copy biasa
                shutil.copy(os.path.join(src_img, fn), dstp)
            with open(os.path.join(dst_lbl, stem + '.txt'), 'w') as f:
                f.write('\n'.join(' '.join(r) for r in rows) + '\n')
            if counts is not None:
                for r in rows:
                    counts[int(r[0])] = counts.get(int(r[0]), 0) + 1
            used += 1
    return used, dropped


def choose_orientation(m, nc, gt_counts):
    """Verifikasi orientasi matrix ultralytics (di 8.4.188 matrix tersimpan
    [prediksi, aktual]). Baris=aktual => jumlah tiap baris == GT kelas itu.
    Kecocokan eksak diutamakan; bila ambigu, deviasi relatif terkecil.
    Return (matrix rows=aktual (nc+1)x(nc+1), bukti orientasi)."""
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
    print('PNG ->', path, flush=True)


def perclass_table(metric_obj):
    """{class_id: (P, R, F1, mAP50, mAP50-95)} satu sisi metrik (pose/box).
    CATATAN: ap_class_index itu numpy array — JANGAN pakai `or []` langsung
    (ValueError ambiguous truth value saat array berisi >1 elemen)."""
    import numpy as np
    out = {}
    raw_idx = getattr(metric_obj, 'ap_class_index', None)
    idx = [] if raw_idx is None else list(np.asarray(raw_idx).ravel())
    p, r = metric_obj.p, metric_obj.r
    ap50, ap = metric_obj.ap50, metric_obj.ap
    for k, ci in enumerate(idx):
        pv, rv = float(p[k]), float(r[k])
        f1 = 0.0 if (pv + rv) == 0 else 2 * pv * rv / (pv + rv)
        out[int(ci)] = (pv, rv, f1, float(ap50[k]), float(ap[k]))
    return out


def count_split(ds_root, img_rel, old2new):
    """Hitung cepat satu split tanpa symlink: total gambar, gambar bertahap
    (>=1 instance huruf), dan jumlah instance huruf."""
    src_img = os.path.join(ds_root, img_rel)
    lbl_rel = img_rel.replace('images', 'labels', 1)
    src_lbl = os.path.join(ds_root, lbl_rel)
    assert os.path.isdir(src_img), f'tidak ada {src_img}'
    assert os.path.isdir(src_lbl), f'tidak ada {src_lbl}'
    files = sorted(f for f in os.listdir(src_img) if f.lower().endswith(IMG_EXTS))

    def one(fn):
        lp = os.path.join(src_lbl, os.path.splitext(fn)[0] + '.txt')
        n = 0
        if os.path.exists(lp):
            for line in open(lp):
                p = line.split()
                if p and int(float(p[0])) in old2new:
                    n += 1
        return n

    inst = 0
    with_img = 0
    with ThreadPoolExecutor(16) as ex:
        for n in ex.map(one, files):
            inst += n
            with_img += 1 if n else 0
    return {'gambar_total': len(files), 'gambar_berhuruf': with_img,
            'instance_huruf': inst}


def dump_cm(cm, labels, tag, val_counts, title_prefix):
    """CSV counts + CSV normalized + PNG counts + PNG normalized + top
    confusions + FN/FP untuk satu confusion matrix (rows=aktual)."""
    import numpy as np
    ncm = len(labels) - 1
    with open(f'{W}/cm_{tag}_counts.csv', 'w') as f:
        f.write('aktual\\prediksi,' + ','.join(labels) + '\n')
        for i, lab in enumerate(labels):
            f.write(lab + ',' + ','.join(str(int(round(x))) for x in cm[i]) + '\n')
    rn = cm / np.maximum(cm.sum(1, keepdims=True), 1e-9)
    with open(f'{W}/cm_{tag}_normalized.csv', 'w') as f:
        f.write('aktual\\prediksi,' + ','.join(labels) + '\n')
        for i, lab in enumerate(labels):
            f.write(lab + ',' + ','.join(f'{x:.4f}' for x in rn[i]) + '\n')
    render_cm(cm, labels, f'{W}/cm_{tag}_counts.png',
              f'{title_prefix} — jumlah (baris=aktual, kolom=prediksi)')
    render_cm(cm, labels, f'{W}/cm_{tag}_normalized.png',
              f'{title_prefix} — recall per kelas (dinormalisasi baris)',
              normalize=True)
    # top-k kacau antar huruf (blok 24x24 saja, off-diagonal > 0)
    pairs = [(labels[i], labels[j], int(round(cm[i, j])))
             for i in range(ncm) for j in range(ncm)
             if i != j and cm[i, j] > 0]
    pairs.sort(key=lambda x: -x[2])
    with open(f'{W}/cm_{tag}_top_confusions.csv', 'w') as f:
        f.write('aktual,prediksi,jumlah,recall_aktual\n')
        for a, b, c in pairs[:40]:
            gi = labels.index(a)
            tot = cm[gi, :ncm].sum()
            f.write(f'{a},{b},{c},{(c / tot if tot else 0):.4f}\n')
    # FN & FP per kelas (vs background)
    with open(f'{W}/cm_{tag}_fn_fp.csv', 'w') as f:
        f.write('kelas,gt_val,terdeteksi_tp,missed_fn,false_pos_fp,precision\n')
        for i in range(ncm):
            tp = int(round(cm[i, i]))
            fn = int(round(cm[i, ncm]))
            fp = int(round(cm[ncm, i]))
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            f.write(f'{labels[i]},{val_counts.get(i, 0)},{tp},{fn},{fp},'
                    f'{prec:.4f}\n')


def main():
    # ---------- 0. env ----------
    step('ENV & GPU')
    sh('nvidia-smi', check=False)
    import torch  # noqa: E402
    NGPU = torch.cuda.device_count()
    assert NGPU >= 1, 'TIDAK ADA GPU'
    sh(f'df -h /tmp {W}', check=False)

    # ---------- 1. deps ----------
    step('pip install ultralytics 8.4.188')
    sh(f'{sys.executable} -m pip install -q ultralytics==8.4.188', check=False)
    import ultralytics  # noqa: E402
    print('torch', torch.__version__, '| ultralytics', ultralytics.__version__)

    # ---------- 2. locate inputs ----------
    step('Locate input (dataset asli + best.pt exp11)')

    def find_src():
        # Mount baru (CLI 2.x): /kaggle/input/notebooks/<owner>/<slug>/...
        # Mount lama: /kaggle/input/<slug>/...
        pats = ('/kaggle/input/notebooks/*/*/sibi_v2_49cls/data.yaml',
                '/kaggle/input/*/sibi_v2_49cls/data.yaml',
                '/kaggle/input/*/*/sibi_v2_49cls/data.yaml')
        for p in pats:
            cands = sorted(glob.glob(p))
            if cands:
                return os.path.dirname(os.path.dirname(cands[0]))
        raise RuntimeError('sibi_v2_49cls tidak ditemukan di input')

    SRC = find_src()
    DS = f'{SRC}/sibi_v2_49cls'
    print('SRC dataset:', SRC)
    print('input mounts:', sorted(os.listdir('/kaggle/input')))
    print('isi data.yaml sumber (600 char):')
    print(open(f'{DS}/data.yaml').read()[:600])

    best_cands = (glob.glob('/kaggle/input/datasets/*/*/best_exp11_huruf24*.pt') or
                  glob.glob('/kaggle/input/sibi-best-exp11/best_exp11_huruf24*.pt') or
                  sorted(glob.glob('/kaggle/input/*/*/*/best_exp11_huruf24*.pt')) or
                  sorted(glob.glob('/kaggle/input/*/*/best_exp11_huruf24*.pt')))
    assert best_cands, 'best_exp11_huruf24*.pt tidak ditemukan di input'
    BEST = best_cands[0]
    print('BEST:', BEST)

    # ---------- 3. rebuild val split murni (aturan identik exp11) ----------
    step('Rebuild val murni 24 huruf di /tmp (dataset asli read-only)')
    import yaml  # noqa: E402
    src_yaml = yaml.safe_load(open(f'{DS}/data.yaml'))
    print('kunci yaml:', list(src_yaml.keys()))
    print('val:', repr(src_yaml['val']))
    print('train:', repr(src_yaml['train']))
    names = src_yaml['names']
    if isinstance(names, dict):
        names = [names[i] for i in range(len(names))]
    keep_old = keep_letters(names)
    keep_names = [names[i] for i in keep_old]
    assert len(keep_old) == 24, f'harus 24 huruf, dapat {len(keep_old)}: {keep_names}'
    old2new = {o: i for i, o in enumerate(keep_old)}
    print('24 huruf:', ', '.join(keep_names))
    FD = '/tmp/fd24'
    if os.path.exists(FD):
        shutil.rmtree(FD)
    # hitung SEMUA split (jawab ekspektasi total dataset > 3672)
    dataset_counts = {}
    for sp in ('train', 'val', 'test'):
        try:
            dataset_counts[sp] = count_split(DS, src_yaml[sp], old2new)
            print(f'hitung {sp}:', json.dumps(dataset_counts[sp]))
        except Exception as e:
            dataset_counts[sp] = {'error': str(e)}
            print(f'hitung {sp} GAGAL:', e)
    try:
        rep = json.load(open(f'{DS}/conversion_report.json'))
        print('SPLIT asli 49 kelas:', json.dumps(rep.get("split", {})))
        dataset_counts['asli_49kelas'] = rep.get('split', {})
    except Exception as e:
        print('conversion_report.json tidak terbaca:', e)
    val_counts = {}
    used, dropped = filter_split(DS, src_yaml['val'], FD, old2new, val_counts)
    print(f'val: dipakai {used}, dibuang {dropped}, '
          f'instance {sum(val_counts.values())}')
    lines = [f'path: {FD}', 'train: images/val', 'val: images/val', '',
             f"kpt_shape: {src_yaml['kpt_shape']}",
             'flip_idx: [' + ', '.join(str(x) for x in src_yaml['flip_idx']) + ']',
             '', 'names:']
    lines += [f'  {i}: {n}' for i, n in enumerate(keep_names)]
    with open(f'{FD}/data.yaml', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    DATA_F = f'{FD}/data.yaml'

    # ---------- 4. val pass-A (default conf 0.001, plots=True) ----------
    step('val pass-A: default conf 0.001 + plots=True (CM native terisi)')
    from ultralytics import YOLO  # noqa: E402
    best = BEST

    def run_val(tag, extra):
        kw = dict(data=DATA_F, split='val', imgsz=640, plots=True,
                  name=f'eval24_{tag}', exist_ok=True)
        kw.update(extra)
        for b in (32, 16):
            try:
                return YOLO(best).val(batch=b, **kw)
            except RuntimeError as e:
                if 'out of memory' in str(e).lower() and b > 16:
                    print(f'OOM batch={b}, turun ke 16', flush=True)
                    torch.cuda.empty_cache()
                    continue
                raise
        raise RuntimeError('val gagal di semua batch')

    vmA = run_val('c001', {})
    rd = {k: float(v) for k, v in dict(vmA.results_dict).items()}
    print('results_dict:', json.dumps(rd, indent=2))

    def pick(suffix):
        for k, v in rd.items():
            if k.endswith(suffix):
                return v
        return None

    pose50 = pick('mAP50(P)') if pick('mAP50(P)') is not None else float(vmA.pose.map50)
    pose5095 = (pick('mAP50-95(P)') if pick('mAP50-95(P)') is not None
                else float(vmA.pose.map))
    box50 = pick('mAP50(B)') if pick('mAP50(B)') is not None else float(vmA.box.map50)
    box5095 = (pick('mAP50-95(B)') if pick('mAP50-95(B)') is not None
               else float(vmA.box.map))

    # ---------- 5. CM pass-A + SUMMARY versi awal (anti-hilang) ----------
    step('Ekspor CM pass-A + SUMMARY awal')
    import numpy as np  # noqa: E402
    labels = keep_names + ['background']
    cmA_raw = np.asarray(vmA.confusion_matrix.matrix, dtype=float)
    assert cmA_raw.sum() > 0, 'CM pass-A masih kosong — plots=True gagal?'
    cmA, evA = choose_orientation(cmA_raw, len(keep_names), val_counts)
    print('orientasi pass-A:', json.dumps(evA))
    dump_cm(cmA, labels, 'conf001', val_counts,
            'CM val murni 24 huruf (conf>=0.001, IoU>0.45, native ultralytics)')

    summary = {
        'experiment': 'eval24_murni', 'source_model': os.path.basename(BEST),
        'nc': len(keep_names), 'keep_names': keep_names,
        'buang': list(DROP_LETTERS),
        'dataset_counts': dataset_counts,
        'val_split': {'used': used, 'dropped': dropped,
                      'instances': sum(val_counts.values())},
        'val_instances': {keep_names[k]: v for k, v in sorted(val_counts.items())},
        'pose_map50': pose50, 'pose_map50_95': pose5095,
        'box_map50': box50, 'box_map50_95': box5095,
        'orientasi_cm': evA,
        'gpu': os.popen('nvidia-smi -L').read().strip(),
        'torch': torch.__version__, 'ultralytics': ultralytics.__version__,
        'durasi_detik': round(time.time() - T0, 1)}
    open(f'{W}/SUMMARY.json', 'w').write(json.dumps(summary, indent=2))
    print('POSE_MAP50=' + str(pose50))
    print('POSE_MAP50_95=' + str(pose5095))
    print('BOX_MAP50=' + str(box50))
    print('BOX_MAP50_95=' + str(box5095))

    # ---------- 6. per-kelas ----------
    step('Tabel per-kelas (pass-A)')
    pose_tab, box_tab = perclass_table(vmA.pose), perclass_table(vmA.box)
    with open(f'{W}/per_class_metrics.csv', 'w') as f:
        f.write('kelas,instance_val,pose_P,pose_R,pose_F1,pose_mAP50,'
                'pose_mAP50_95,box_P,box_R,box_F1,box_mAP50,box_mAP50_95\n')
        for i, n in enumerate(keep_names):
            pp, pr, pf, p50, p95 = pose_tab.get(i, (0, 0, 0, 0, 0))
            bp, br, bf, b50, b95 = box_tab.get(i, (0, 0, 0, 0, 0))
            f.write(f'{n},{val_counts.get(i, 0)},{pp:.4f},{pr:.4f},{pf:.4f},'
                    f'{p50:.4f},{p95:.4f},{bp:.4f},{br:.4f},{bf:.4f},'
                    f'{b50:.4f},{b95:.4f}\n')
    print(open(f'{W}/per_class_metrics.csv').read())

    # ---------- 7. val pass-B (conf 0.25 titik operasi) ----------
    step('val pass-B: conf=0.25 (CM titik operasi inferensi)')
    cmB, evB = None, None
    try:
        vmB = run_val('c025', {'conf': 0.25})
        cmB_raw = np.asarray(vmB.confusion_matrix.matrix, dtype=float)
        assert cmB_raw.sum() > 0, 'CM pass-B kosong'
        cmB, evB = choose_orientation(cmB_raw, len(keep_names), val_counts)
        print('orientasi pass-B:', json.dumps(evB))
        dump_cm(cmB, labels, 'conf025', val_counts,
                'CM val murni 24 huruf (conf>=0.25, IoU>0.45, native ultralytics)')
    except Exception:
        import traceback
        traceback.print_exc()
        print('PERINGATAN: pass-B gagal — CM conf0.25 tidak tersedia', flush=True)

    # ---------- 8. SUMMARY final ----------
    step('SUMMARY final')
    summary['conf001'] = {
        'orientasi': evA,
        'cm_counts_25x25': cmA.astype(int).tolist()}
    summary['conf025'] = {
        'tersedia': cmB is not None,
        'orientasi': evB,
        'cm_counts_25x25': (cmB.astype(int).tolist() if cmB is not None else None)}
    summary['durasi_detik'] = round(time.time() - T0, 1)
    open(f'{W}/SUMMARY.json', 'w').write(json.dumps(summary, indent=2))
    sh(f'ls -la {W}', check=False)
    step(f'SELESAI eval24 murni — pose mAP50={pose50:.4f} '
         f'mAP50-95={pose5095:.4f} | box mAP50={box50:.4f} '
         f'mAP50-95={box5095:.4f}')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        tb = traceback.format_exc()
        print(tb, flush=True)
        try:
            open('/kaggle/working/error.txt', 'w').write(tb)
        except Exception:
            pass
        raise
