#!/usr/bin/env python3
"""
Converter v2 — SIBI dataset unified YOLO26-pose, 49 kelas (26 huruf + 23 kata).

Perbaikan vs v1 (menjawab audit):
  1. Roboflow sibi-bieme v2 (5.831 img, 49 kelas, bbox human-label, split resmi) MASUK penuh.
  2. Dedup md5 SAJA yang membuang gambar. dHash 64-bit hanya untuk SPLIT-LEAK GUARD:
     gambar Kaggle yang mirip dengan Roboflow valid/test dibuang (anti-bocor),
     near-dupe di dalam train DIPERTAHANKAN (data > kemurnian, split tetap bersih).
  3. MediaPipe multi-attempt: full conf .4 -> crop-bbox conf .3 -> crop upscale + CLAHE conf .25.
     Roboflow: crop dari bbox label. Pilihan tangan via IoU terhadap bbox.
  4. Split: Roboflow train->train, valid->val, test->test (held-out). Kaggle -> train saja.
  5. flip_idx diverifikasi EMPIRIS (flip gambar -> deteksi ulang -> mapping) --verify-flip.
  6. Laporan: per-sumber, per-kelas x split, alasan gagal, audit leak.

Pemakaian:
  python convert_v2.py --rf <dir_roboflow_extracted> --root tag1=/path [--root tag2=/path ...]
      --out /out/dir [--limit N] [--workers 12] [--model-path hand_landmarker.task]
      [--verify-flip] [--flip-idx 0,1,...,20]
"""
import argparse
import hashlib
import json
import os
import random
import time
import urllib.request
from pathlib import Path

MAX_SIDE = 1024
KPT_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                 "hand_landmarker/float16/1/hand_landmarker.task")
LETTER_IDX_FALLBACK = {chr(ord('A') + i): i for i in range(26)}

_worker = {}


def log(msg):
    print(msg, flush=True)


# ---------- hash ----------
def md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def dhash_bits(path):
    """dHash 64-bit: gradien horizontal 9x8 -> 64 bit. Robust vs aHash."""
    from PIL import Image
    im = Image.open(path).convert('L').resize((9, 8), Image.BILINEAR)
    px = list(im.getdata())
    bits = 0
    for r in range(8):
        for c in range(8):
            if px[r * 9 + c] > px[r * 9 + c + 1]:
                bits |= 1 << (r * 8 + c)
    return bits


def hamming(a, b):
    return bin(a ^ b).count('1')


# ---------- MediaPipe ----------
def _init_worker(model_path):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    _worker['model_path'] = model_path
    _worker['pkg'] = mp

    def _mk(conf):
        return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE, num_hands=2,
            min_hand_detection_confidence=conf,
            min_hand_presence_confidence=conf,
            min_tracking_confidence=conf,
        ))

    _worker['lm_high'] = _mk(0.4)
    _worker['lm_low'] = _mk(0.25)
    _worker['lm_vlow'] = _mk(0.1)


def _detect(arr, level=0):
    """Deteksi tangan. level: 0=conf .4, 1=conf .25, 2=conf .1 (utk tangan terkatup)."""
    mp = _worker['pkg']
    landmarker = (_worker['lm_vlow'], _worker['lm_low'], _worker['lm_high'])[min(level, 2)]
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr)
    res = landmarker.detect(mp_img)
    return [[(lm.x, lm.y) for lm in lms] for lms in res.hand_landmarks]


def _iou_hand_box(kpts, box):
    """IoU bbox-hull(kpts) vs box normalized (x0,y0,x1,y1)."""
    xs = [p[0] for p in kpts]
    ys = [p[1] for p in kpts]
    hx0, hx1, hy0, hy1 = min(xs), max(xs), min(ys), max(ys)
    ix0, iy0 = max(hx0, box[0]), max(hy0, box[1])
    ix1, iy1 = min(hx1, box[2]), min(hy1, box[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    a = (hx1 - hx0) * (hy1 - hy0)
    b = (box[2] - box[0]) * (box[3] - box[1])
    return inter / (a + b - inter + 1e-9)


def _clahe(arr):
    import numpy as np
    import cv2
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def _hull(kpts):
    xs = [p[0] for p in kpts]
    ys = [p[1] for p in kpts]
    return (min(xs), min(ys), max(xs), max(ys))


def _containment(hull, box):
    """Fraksi area hull yang berada di dalam box."""
    ix0, iy0 = max(hull[0], box[0]), max(hull[1], box[1])
    ix1, iy1 = min(hull[2], box[2]), min(hull[3], box[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area = max((hull[2] - hull[0]) * (hull[3] - hull[1]), 1e-9)
    return inter / area


def _select_hands(hands, box):
    """Pilihan tangan utk gambar Roboflow (bbox label).

    Box ketat (area < 0.2, satu tangan): IoU >= 0.2 vs label box.
    Box besar (area >= 0.2, gesture dua tangan / kata): containment >= 0.7 —
    IoU individual mustahil tinggi utk box yang menaungi dua tangan.
    Buang hull sliver/ghost (luas < 0.3% gambar atau keluar frame).

    Return ('multi', [k1, k2]) | ('single', k) | None."""
    if not hands:
        return None
    in_frame = []
    for k in hands:
        hull = _hull(k)
        area = (hull[2] - hull[0]) * (hull[3] - hull[1])
        out = hull[0] < -0.02 or hull[1] < -0.02 or hull[2] > 1.02 or hull[3] > 1.02
        if not out and area >= 0.003:
            in_frame.append(k)
    if not in_frame:
        return None
    box_area = (box[2] - box[0]) * (box[3] - box[1])

    if box_area >= 0.2:
        # gesture skala besar (kata dua tangan): kontainment
        cand = [( _containment(_hull(k), box), k) for k in in_frame]
        cand.sort(key=lambda t: t[0], reverse=True)
        good = [(c, k) for c, k in cand if c >= 0.7]
        if not good:
            return None
        if len(good) >= 2:
            union_pts = [p for k in (good[0][1], good[1][1]) for p in k]
            union = _hull(union_pts)
            if _iou_hand_box_raw(union, box) >= 0.25:
                return ('multi', [good[0][1], good[1][1]])
        return ('single', good[0][1])

    best = max(in_frame, key=lambda k: _iou_hand_box(k, box))
    if _iou_hand_box(best, box) >= 0.2:
        return ('single', best)
    return None


def _iou_hand_box_raw(hull, box):
    hx0, hy0, hx1, hy1 = hull
    ix0, iy0 = max(hx0, box[0]), max(hy0, box[1])
    ix1, iy1 = min(hx1, box[2]), min(hy1, box[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    a = (hx1 - hx0) * (hy1 - hy0)
    b = (box[2] - box[0]) * (box[3] - box[1])
    return inter / (a + b - inter + 1e-9)


def _process_one(job):
    """Semua attempt dijalankan pada gambar RESIZED (<=1024) yang juga akan disimpan.
    Dukung gesture dua tangan (kelas kata): return 'hands' list 1-2 entri."""
    from PIL import Image
    import numpy as np
    out = {**job, 'ok': False, 'reason': '', 'kpts': None, 'hands': None,
           'n_hands': 0}
    tmp = job['tmp']
    try:
        im = Image.open(job['src']).convert('RGB')
        w, h = im.size
        if max(w, h) > MAX_SIDE:
            s = MAX_SIDE / max(w, h)
            im = im.resize((round(w * s), round(h * s)), Image.BILINEAR)
            w, h = im.size
        im.save(tmp, 'JPEG', quality=92)
        arr = np.asarray(im)
        W, H = float(w), float(h)
        box = job.get('box')

        hands = _detect(arr)  # attempt 1: full, conf .4
        sel = _select_hands(hands, box) if box is not None else \
            (('single', hands[0]) if hands else None)

        if sel is None and box is not None:
            # attempt 2: crop sekitar bbox (margin 30%), conf .25
            bx0, by0, bx1, by1 = box
            mx, my = 0.30 * (bx1 - bx0), 0.30 * (by1 - by0)
            cx0 = max(0.0, bx0 - mx); cy0 = max(0.0, by0 - my)
            cx1 = min(1.0, bx1 + mx); cy1 = min(1.0, by1 + my)
            px0, py0 = int(cx0 * (w - 1)), int(cy0 * (h - 1))
            px1, py1 = max(px0 + 8, int(cx1 * (w - 1))), max(py0 + 8, int(cy1 * (h - 1)))
            crop = arr[py0:py1, px0:px1]
            cw, ch = crop.shape[1], crop.shape[0]
            if cw >= 24 and ch >= 24:
                hands2 = _detect(crop, level=1)
                if not hands2:
                    # attempt 3: crop + upscale + CLAHE, conf .25
                    import cv2
                    target = 480
                    scale = max(1.0, target / max(cw, ch))
                    big = cv2.resize(crop, (int(cw * scale), int(ch * scale)),
                                     interpolation=cv2.INTER_CUBIC)
                    hands2 = _detect(_clahe(big), level=1)
                if hands2:
                    def unmap(k):
                        return [((x * (cw - 1) + px0) / W, (y * (ch - 1) + py0) / H)
                                for x, y in k]
                    sel = _select_hands([unmap(k) for k in hands2], box)
                    if sel is None and len(hands2) == 1:
                        sel = ('single', unmap(hands2[0]))
        if sel is None and box is not None:
            # attempt 4: gambar penuh conf 0.1 (tangan terkatup/kata dua tangan;
            # gerbang IoU vs bbox label menyaring deteksi bayangan)
            hands3 = _detect(arr, level=2)
            sel = _select_hands(hands3, box)
        elif sel is None:
            # Kaggle tanpa bbox: retry conf rendah + CLAHE
            hands2 = _detect(_clahe(arr), level=1)
            if hands2:
                sel = ('single', hands2[0])

        if sel is None:
            out['reason'] = 'tangan tidak terdeteksi (4 attempt)'
            return out
        mode, payload = sel
        if mode == 'multi':
            clamp = lambda k: [(min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0))
                               for x, y in k]
            out['hands'] = [clamp(k) for k in payload]
            out['kpts'] = out['hands'][0]
        else:
            out['kpts'] = [(min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0))
                           for x, y in payload]
            out['hands'] = [out['kpts']]
        out['n_hands'] = len(out['hands'])
        out['ok'] = True
    except Exception as e:  # noqa: BLE001
        out['reason'] = f'{type(e).__name__}: {e}'
    return out


# ---------- label ----------
def hull_bbox(kpts, pad=0.08):
    xs = [p[0] for p in kpts]
    ys = [p[1] for p in kpts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    pw, ph = (x1 - x0) * pad, (y1 - y0) * pad
    return (max(0.0, x0 - pw), max(0.0, y0 - ph),
            min(1.0, x1 + pw), min(1.0, y1 + ph))


def write_label(path, objects):
    """objects = list of (cls, box, kpts). Satu baris per objek (dukung 2 tangan)."""
    lines = []
    for cls, box, kpts in objects:
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        bw, bh = x1 - x0, y1 - y0
        parts = [str(cls), f'{cx:.6f}', f'{cy:.6f}', f'{bw:.6f}', f'{bh:.6f}']
        for x, y in kpts:
            parts += [f'{x:.6f}', f'{y:.6f}', '2']
        lines.append(' '.join(parts))
    Path(path).write_text('\n'.join(lines) + '\n')


def draw_preview(img_path, label_path, out_path):
    from PIL import Image, ImageDraw
    im = Image.open(img_path).convert('RGB')
    dr = ImageDraw.Draw(im)
    w, h = im.size
    v = open(label_path).read().split()
    cx, cy, bw, bh = (float(t) for t in v[1:5])
    dr.rectangle([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h],
                 outline=(0, 255, 0), width=3)
    bones = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9),
             (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
             (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
    pts = [(float(v[5 + 3 * i]), float(v[6 + 3 * i])) for i in range(21)]
    for a, b in bones:
        dr.line([pts[a][0] * w, pts[a][1] * h, pts[b][0] * w, pts[b][1] * h],
                fill=(255, 200, 0), width=2)
    for p in pts:
        dr.ellipse([p[0] * w - 3, p[1] * h - 3, p[0] * w + 3, p[1] * h + 3], fill=(255, 0, 0))
    im.save(out_path, 'JPEG', quality=90)


# ---------- discover ----------
def load_rf(rf_dir, limit, limit_per_source=0):
    """Roboflow: kelas dari data.yaml, label txt per image, split resmi."""
    import yaml
    meta = yaml.safe_load(open(Path(rf_dir) / 'data.yaml'))
    names = meta['names']
    if isinstance(names, dict):
        names = [names[i] for i in range(len(names))]
    name2cls = {n: i for i, n in enumerate(names)}
    items = []
    items_multi = [0]  # counter label multi-objek
    for split in ('train', 'valid', 'test'):
        img_d = Path(rf_dir) / split / 'images'
        lbl_d = Path(rf_dir) / split / 'labels'
        if not img_d.is_dir():
            continue
        n = 0
        for fn in sorted(os.listdir(img_d)):
            if not fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            lbl = lbl_d / (os.path.splitext(fn)[0] + '.txt')
            if not lbl.is_file():
                continue
            lines = [l.split() for l in lbl.read_text().strip().splitlines() if l.strip()]
            if not lines:
                continue
            if len(lines) > 1:
                items_multi[0] += 1  # dihitung, ambil bbox terbesar
            best = max(lines, key=lambda v: float(v[3]) * float(v[4]))
            cls = int(float(best[0]))
            bw, bh = float(best[3]), float(best[4])
            cx, cy = float(best[1]), float(best[2])
            box = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
            items.append({'tag': 'roboflow', 'split': split, 'cls': cls,
                         'box': box, 'src': str(img_d / fn)})
            n += 1
            if limit and len(items) >= limit:
                return names, name2cls, items
            if limit_per_source and n >= limit_per_source:
                break
        log(f'  [roboflow/{split}] {n} img')
    return names, name2cls, items


import re
_FNAME_LETTER = re.compile(r'^([A-Z])(?:\s*\(|[\s\-_.]|$)')


def load_kaggle(roots, name2cls, limit_done, limit, limit_per_source=0):
    """Kaggle/lemlitbang: (a) folder induk = huruf A-Z, atau
    (b) file bernama 'A (4).jpg' langsung di folder split (fallback utk lemlitbang test)."""
    items = []
    for tag, root in roots.items():
        n_tag = 0
        for dirpath, _d, filenames in os.walk(root):
            parent = os.path.basename(dirpath)
            letter = None
            if parent.upper() in LETTER_IDX_FALLBACK:
                letter = parent.upper()
            for fn in sorted(filenames):
                if not fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                cur = letter
                if cur is None:
                    m = _FNAME_LETTER.match(fn)
                    if m:
                        cur = m.group(1)
                if cur is None or cur not in name2cls:
                    continue
                items.append({'tag': tag, 'split': 'train', 'cls': name2cls[cur],
                              'box': None, 'src': os.path.join(dirpath, fn)})
                n_tag += 1
                if (limit and (limit_done + len(items)) >= limit) or \
                   (limit_per_source and n_tag >= limit_per_source):
                    log(f'  [{tag}] {n_tag} img (limit)')
                    return items
        log(f'  [{tag}] {n_tag} img (folder-huruf + nama-file-huruf)')
    return items


# ---------- flip verification ----------
def _greedy_bijection(k1, k2):
    """Matching bijektif greedy utk 1 sampel: pair terdekat dulu.
    Return dict i->j (21 pair) atau None bila residual > 0.05."""
    pairs = []
    for i, (x, y) in enumerate(k1):
        for j, (x2, y2) in enumerate(k2):
            d = ((1.0 - x - x2) ** 2 + (y - y2) ** 2) ** 0.5
            pairs.append((d, i, j))
    pairs.sort()
    used_i, used_j, mapping = set(), set(), {}
    for d, i, j in pairs:
        if i in used_i or j in used_j:
            continue
        if d > 0.05:
            break
        used_i.add(i); used_j.add(j); mapping[i] = j
    return mapping if len(mapping) == 21 else None


def verify_flip(model_path, samples, out_dir):
    """Flip N gambar, deteksi ulang, voting mapping bijektif. Return flip_idx, identity.
    PENTING: dipanggil HANYA SETELAH ProcessPoolExecutor ditutup (hindari fork deadlock)."""
    _init_worker(model_path)
    from PIL import Image
    import numpy as np
    votes = {}
    n_used = 0
    for it in samples[:25]:
        try:
            im = Image.open(it['src']).convert('RGB')
            w, h = im.size
            if max(w, h) > MAX_SIDE:
                s = MAX_SIDE / max(w, h)
                im = im.resize((round(w * s), round(h * s)), Image.BILINEAR)
            arr = np.asarray(im)
            arr_fl = arr[:, ::-1, :].copy()
            h1 = _detect(arr)
            h2 = _detect(arr_fl)
            if not h1 or not h2:
                continue
            k1, k2 = h1[0], h2[0]
            m = _greedy_bijection(k1, k2)
            if m is None:
                continue
            n_used += 1
            for i, j in m.items():
                votes.setdefault(i, {}).setdefault(j, 0)
                votes[i][j] += 1
        except Exception as e:  # noqa: BLE001
            log(f'  verify-flip err {it["src"]}: {e}')
    flip_idx = []
    agree = []
    for i in range(21):
        if i in votes and votes[i]:
            j, cnt = max(votes[i].items(), key=lambda kv: kv[1])
            flip_idx.append(j)
            agree.append(cnt / n_used)
        else:
            flip_idx.append(i)
            agree.append(0.0)
    ident = flip_idx == list(range(21))
    cons = sum(agree) / 21
    log(f'FLIP-IDX empiris (n={n_used}): {flip_idx}')
    log(f'identity={ident} konsistensi_rata2={cons:.2f}')
    return flip_idx, ident


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rf', required=True)
    ap.add_argument('--root', action='append', default=[])
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--model-path', default='hand_landmarker.task')
    ap.add_argument('--verify-flip', action='store_true')
    ap.add_argument('--limit-per-source', type=int, default=0,
                    help='uji cepat: maks N gambar PER SUMBER (rf & tiap root)')
    ap.add_argument('--leak-guard', type=int, default=8,
                    help='threshold hamming dHash utk buang Kaggle yg mirip val/test')
    args = ap.parse_args()

    t0 = time.time()
    names, name2cls, rf_items = load_rf(args.rf, args.limit, args.limit_per_source)
    limit_done = len(rf_items)
    kaggle_roots = {}
    for r in args.root:
        tag, path = r.split('=', 1)
        kaggle_roots[tag] = path
    kg_items = load_kaggle(kaggle_roots, name2cls, limit_done, args.limit,
                           args.limit_per_source)
    items = rf_items + kg_items
    log(f'TOTAL ditemukan: {len(items)} (roboflow {len(rf_items)} + kaggle {len(kg_items)})')

    out = Path(args.out)
    tmp_dir = out / '_tmp'
    for split in ('train', 'val', 'test'):
        (out / 'images' / split).mkdir(parents=True, exist_ok=True)
        (out / 'labels' / split).mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    (out / 'preview').mkdir(parents=True, exist_ok=True)

    model_path = args.model_path
    if not os.path.exists(model_path):
        log(f'unduh model MediaPipe -> {model_path}')
        urllib.request.urlretrieve(KPT_MODEL_URL, model_path)

    flip_idx, flip_identity = (list(range(21)), None)

    # ==== dedup md5 (roboflow prioritas) + dHash leak-guard ====
    log('== DEDUP md5 (persis) + leak-guard dHash ==')
    seen_md5 = {}
    uniq = []
    n_dupe = 0
    for it in rf_items + kg_items:
        try:
            m = md5_file(it['src'])
        except Exception as e:  # noqa: BLE001
            log(f'  !! gagal baca {it["src"]}: {e}')
            continue
        if m in seen_md5:
            n_dupe += 1
            continue
        seen_md5[m] = it
        uniq.append(it)
    log(f'md5 unik: {len(uniq)} (duplikat persis dibuang: {n_dupe})')

    guard_hashes = []  # dHash roboflow valid+test
    for it in uniq:
        if it['tag'] == 'roboflow' and it['split'] in ('valid', 'test'):
            try:
                guard_hashes.append((dhash_bits(it['src']), it['split']))
            except Exception:
                pass
    n_leak = 0
    final = []
    for it in uniq:
        if it['tag'] != 'roboflow':
            try:
                dh = dhash_bits(it['src'])
            except Exception:
                final.append(it)
                continue
            leak = any(hamming(dh, gh) <= args.leak_guard for gh, _s in guard_hashes)
            if leak:
                n_leak += 1
                continue
        final.append(it)
    log(f'leak-guard buang {n_leak} gambar Kaggle mirip val/test roboflow; sisa {len(final)}')

    # ==== MediaPipe ====
    log(f'== MEDIAPIPE multi-attempt ({args.workers} worker) ==')
    for i, it in enumerate(final):
        it['tmp'] = str(tmp_dir / f"{it['tag']}_{it['split']}_{i:05d}.jpg")
    from concurrent.futures import ProcessPoolExecutor
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                             initargs=(os.path.abspath(model_path),)) as ex:
        done = 0
        for res in ex.map(_process_one, final, chunksize=4):
            results.append(res)
            done += 1
            if done % 500 == 0:
                log(f'  {done}/{len(final)} ({time.time()-t0:.0f}s)')
    ok = [r for r in results if r['ok']]
    fail = [r for r in results if not r['ok']]
    log(f'deteksi OK: {len(ok)} | gagal: {len(fail)}')

    # ==== tulis split resmi ====
    counts = {'train': 0, 'val': 0, 'test': 0}
    per_cls = {}
    n_objects = 0
    for r in ok:
        split = 'test' if r['split'] == 'test' else ('val' if r['split'] == 'valid' else 'train')
        stem = Path(r['tmp']).stem
        os.replace(r['tmp'], out / 'images' / split / f'{stem}.jpg')
        objects = []
        for kpts in r['hands']:
            if r['box'] is not None and len(r['hands']) == 1:
                box = r['box']            # bbox human-label utk objek satu tangan
            else:
                box = hull_bbox(kpts)     # multi-tangan: bbox per-tangan dari kpt
            objects.append((r['cls'], box, kpts))
        write_label(out / 'labels' / split / f'{stem}.txt', objects)
        counts[split] += 1
        per_cls.setdefault(r['cls'], {'train': 0, 'val': 0, 'test': 0})[split] += 1
        n_objects += len(objects)
    n_multi = sum(1 for r in ok if r.get('n_hands', 1) >= 2)
    for f in tmp_dir.iterdir():
        f.unlink(missing_ok=True)
    tmp_dir.rmdir()

    # ==== verify flip SETELAH pool ditutup (hindari fork-after-mediapipe deadlock) ====
    if args.verify_flip:
        flip_idx, flip_identity = verify_flip(model_path, rf_items[:40], out)

    # ==== data.yaml ====
    yaml = ['path: ' + str(out.resolve()), 'train: images/train', 'val: images/val',
            'test: images/test', '', 'kpt_shape: [21, 3]',
            'flip_idx: [' + ', '.join(str(i) for i in flip_idx) + ']', '', 'names:']
    for i, n in enumerate(names):
        yaml.append(f'  {i}: {n}')
    (out / 'data.yaml').write_text('\n'.join(yaml) + '\n')

    # ==== verifikasi ====
    log('== VERIFIKASI ==')
    bad_field = bad_range = 0
    for split in ('train', 'val', 'test'):
        for lf in (out / 'labels' / split).glob('*.txt'):
            for p_raw in lf.read_text().strip().splitlines():
                p = p_raw.split()
                if len(p) != 68:
                    bad_field += 1
                    continue
                cls = int(p[0])
                if cls < 0 or cls >= len(names):
                    bad_field += 1
                    continue
                cx, cy, bw, bh = (float(t) for t in p[1:5])
                coords = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
                coords += [float(p[5 + 3 * i]) for i in range(21)]
                coords += [float(p[6 + 3 * i]) for i in range(21)]
                if any(c < -0.001 or c > 1.001 for c in coords):
                    bad_range += 1
    log(f'  label bermasalah: field={bad_field} range={bad_range}')

    report = {
        'total_ditemukan': len(items), 'roboflow': len(rf_items), 'kaggle': len(kg_items),
        'duplikat_md5_dibuang': n_dupe, 'leak_guard_dibuang': n_leak,
        'mediapipe_ok': len(ok), 'mediapipe_gagal': len(fail),
        'objek_multi_tangan': n_multi, 'total_objek': n_objects,
        'split': counts, 'flip_idx': flip_idx, 'flip_identity': flip_identity,
        'per_kelas': per_cls, 'nama_kelas': names,
        'gagal_detail': {f"{r['tag']}/{names[r['cls']]}": r['reason'] for r in fail[:100]},
        'durasi_detik': round(time.time() - t0, 1), 'leak_threshold': args.leak_guard,
    }
    (out / 'conversion_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    log(json.dumps({k: report[k] for k in ('total_ditemukan', 'duplikat_md5_dibuang',
                                           'leak_guard_dibuang', 'mediapipe_ok',
                                           'mediapipe_gagal', 'split')}, indent=2))

    for i, s in enumerate(sorted((out / 'images' / 'train').glob('*.jpg'))[:3]):
        draw_preview(str(s), out / 'labels' / 'train' / (s.stem + '.txt'),
                     out / 'preview' / f'preview_{i}.jpg')
    log(f'SELESAI {time.time()-t0:.0f}s -> {out}')


if __name__ == '__main__':
    main()
