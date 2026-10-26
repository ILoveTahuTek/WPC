#!/usr/bin/env python3
"""Inferensi pengenalan isyarat SIBI (49 kelas, 21 keypoint tangan) — YOLO26-pose.

Model juara hasil ratchet Kaggle T4x2 (lihat weights/CHAMPION.txt). Skrip ini
memuat bobot terbaik secara otomatis lalu menjalankan deteksi + keypoint pada:

  - gambar / folder gambar        : --source foto.jpg | folder/
  - video file                    : --source video.mp4
  - webcam                        : --source 0
  - URL stream (RTSP/HTTP-MJPEG)  : --source http://ip:8080/video
  - device v4l2 (kamera virtual)  : --source /dev/video0   ← jalur scrcpy

Dukungan GPU (CUDA / RTX 3070):
  - `--device` kini DEFAULT `auto`: begitu PyTorch mendeteksi CUDA, inferensi
    otomatis jalan di `cuda:0` (tanpa perlu flag apa pun). CPU / Apple MPS
    tetap didukung lewat `--device cpu` / `--device mps:0`.
  - FP16 aktif OTOMATIS di GPU Ampere+ (RTX 30xx/40xx, termasuk 3070) —
    throughput naik ~2-3x vs FP32 dengan akurasi setara.
  - Warmup 3 iterasi saat start (inisialisasi CUDA/cuDNN) supaya frame
    pertama tidak tersendat saat stream realtime.
  - Bila torch dibangun TANPA CUDA tetapi `--device cuda` diminta: pesan
    error jelas + cara instal build CUDA (lihat docs/INFERENCE.md).

Visualisasi labeling REALTIME (mode video/stream — aktif juga untuk --save):
  - skeleton 21 keypoint MediaPipe dengan warna per-jari + titik kepercayaan
    rendah ditandai cincin merah;
  - box + tag kelas per deteksi (warna deterministik per kelas);
  - banner top-1 besar + bar confidence di bawah frame;
  - label stabil (modus N frame, anti-flicker);
  - akumulasi "KALIMAT" isyarat: isyarat yang ditahan >= --commit frame
    dikunci menjadi satu huruf/kata (progress ditampilkan); tekan 'c' pada
    window untuk menghapus kalimat;
  - HUD: nama GPU/CPU + presisi, fps proses, latensi ms;
  - `--plain` mengembalikan overlay bawaan ultralytics (perilaku lama).

Sumber dari HP Android via scrcpy — panduan lengkap di docs/INFERENCE.md:
  scrcpy --video-source=camera --camera-size=1280x720 --camera-fps=30 \
         --no-window --no-audio --no-playback --v4l2-sink=/dev/video0
  python scripts/inference_sibi.py --source /dev/video0

Contoh:
  # webcam, GPU otomatis (RTX 3070 -> cuda:0 + FP16), overlay realtime:
  python scripts/inference_sibi.py --source 0 --show
  # paksa CPU (mis. laptop hemat baterai):
  python scripts/inference_sibi.py --source 0 --show --device cpu
  # 1 foto (bobot juara otomatis):
  python scripts/inference_sibi.py --source foto.jpg
  # folder foto:
  python scripts/inference_sibi.py --source dataset/uji/ --save-dir hasil/
  # video + dump deteksi per-frame (JSONL) + video beranotasi overlay realtime:
  python scripts/inference_sibi.py --source sibi.mp4 --jsonl det.jsonl \
      --save hasil.mp4
  # kalimat isyarat: kunci isyarat yang ditahan >= 20 frame:
  python scripts/inference_sibi.py --source 0 --show --commit 20
  # daftar 49 kelas:
  python scripts/inference_sibi.py --list-classes

Dependensi (GPU NVIDIA, mis. RTX 3070):
  pip install ultralytics opencv-python
  # bila torch bawaan tanpa CUDA, ganti dengan build CUDA:
  pip install torch --index-url https://download.pytorch.org/whl/cu128
"""
import argparse
import collections
import json
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DEFAULT_WEIGHTS_CANDIDATES = [
    # urutan prioritas (juara terbaru dulu); CHAMPION.txt menimpa urutan ini
    'yolo26m_pose_sibi_exp06b_kpt_gain_best.pt',
    'yolo26m_pose_sibi_exp03_mosaic_low_best.pt',
    'yolo26m_pose_sibi_t4x2_m_b16_best.pt',
    'yolo26m_pose_handkp_best.pt',
]
IMG_EXT = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')
VID_EXT = ('.mp4', '.avi', '.mov', '.mkv', '.webm')

# Skeleton tangan MediaPipe (21 titik): pergelangan + 4 titik per jari.
# Indeks: 0 pergelangan | 1-4 jempol | 5-8 telunjuk | 9-12 tengah
#         | 13-16 manis | 17-20 kelingking. Sama dgn bones konversi dataset.
BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # jempol
    (0, 5), (5, 6), (6, 7), (7, 8),          # telunjuk
    (5, 9), (9, 10), (10, 11), (11, 12),     # jari tengah
    (9, 13), (13, 14), (14, 15), (15, 16),   # jari manis
    (13, 17), (17, 18), (18, 19), (19, 20),  # kelingking
    (0, 17),                                 # telapak
]
# Warna per-TITIK (BGR, 21 entri): pergelangan + 4 titik per jari —
# beda jari beda warna agar orientasi tangan terbaca saat realtime.
POINT_COLOR = (
    (255, 255, 255),                                              # 0 pergelangan
    (255, 170, 60), (255, 170, 60), (255, 170, 60), (255, 170, 60),    # 1-4 jempol
    (60, 170, 255), (60, 170, 255), (60, 170, 255), (60, 170, 255),    # 5-8 telunjuk
    (60, 255, 60), (60, 255, 60), (60, 255, 60), (60, 255, 60),        # 9-12 tengah
    (170, 60, 255), (170, 60, 255), (170, 60, 255), (170, 60, 255),    # 13-16 manis
    (60, 60, 255), (60, 60, 255), (60, 60, 255), (60, 60, 255),        # 17-20 kelingking
)
# Palet kelas (BGR) — deterministik: cls % 12 (kontras dgn background umum).
CLS_PALETTE = (
    (60, 200, 60), (60, 60, 230), (230, 60, 60), (60, 230, 230),
    (230, 60, 230), (230, 230, 60), (60, 130, 230), (130, 230, 60),
    (230, 130, 60), (60, 230, 130), (180, 60, 230), (60, 180, 230),
)
LOW_KPT_CONF = 0.5   # di bawah ini titik digambar cincin merah (tebakan)


def pick_weights(explicit):
    if explicit:
        if not os.path.exists(explicit):
            sys.exit(f'[ERROR] bobot tidak ditemukan: {explicit}')
        return explicit
    wdir = os.path.join(REPO_ROOT, 'weights')
    marker = os.path.join(wdir, 'CHAMPION.txt')
    if os.path.exists(marker):
        cand = os.path.join(wdir, open(marker).read().strip())
        if os.path.exists(cand):
            return cand
    for name in DEFAULT_WEIGHTS_CANDIDATES:
        cand = os.path.join(wdir, name)
        if os.path.exists(cand):
            return cand
    sys.exit('[ERROR] tidak menemukan bobot di weights/ — berikan --weights')


def resolve_source(raw):
    """-> (kind, source). kind: 'cam' | 'url' | 'device' | 'dir' | 'video' | 'image'."""
    raw = raw.strip()
    if raw.isdigit() and len(raw) <= 2:
        return 'cam', int(raw)
    low = raw.lower()
    if low.startswith(('rtsp://', 'rtmp://', 'http://', 'https://', 'mms://')):
        return 'url', raw
    if low.startswith('/dev/'):
        return 'device', raw
    if os.path.isdir(raw):
        return 'dir', raw
    if not os.path.isfile(raw):
        sys.exit(f'[ERROR] sumber tidak ditemukan: {raw}')
    if low.endswith(VID_EXT):
        return 'video', raw
    return 'image', raw


def open_capture(source):
    import cv2
    cap = cv2.VideoCapture(source)
    if isinstance(source, int):               # webcam: minimalkan latency
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        sys.exit(f'[ERROR] tak bisa membuka sumber video: {source}')
    return cap


def plot_kw(no_kpt):
    return dict(kpt_line=not no_kpt, kpt_radius=3 if not no_kpt else 0)


# ---------------- GPU (CUDA / RTX 3070) ----------------
def resolve_device(arg):
    """'auto' (default) -> cuda:0 bila CUDA tersedia; validasi --device eksplisit."""
    try:
        import torch
    except ImportError:
        print('[WARN] torch tidak terpasang — device diserahkan ke ultralytics')
        return None
    if arg in (None, '', 'auto'):
        if torch.cuda.is_available():
            return 'cuda:0'
        return None                    # ultralytics memilih (cpu / mps)
    if str(arg).startswith('cuda') and not torch.cuda.is_available():
        sys.exit('[ERROR] --device cuda diminta, tetapi PyTorch dibangun TANPA '
                 'dukungan CUDA.\n'
                 '       Pasang build CUDA lalu ulangi (lihat docs/INFERENCE.md '
                 'bagian 1):\n'
                 '         pip install torch --index-url '
                 'https://download.pytorch.org/whl/cu128')
    return arg


def device_banner(dev):
    """Cetak info device; return teks pendek utk HUD (mis. 'RTX 3070 | FP16')."""
    if dev and str(dev).startswith('cuda'):
        import torch
        idx = int(str(dev).split(':')[1]) if ':' in str(dev) else 0
        p = torch.cuda.get_device_properties(idx)
        fp16_ok = p.major >= 8                # Ampere+ (RTX 30xx ke atas)
        cuda_ver = torch.version.cuda or '?'
        print(f'[INFO] GPU  : {p.name} | VRAM {p.total_memory / 2**30:.1f} GB | '
              f'compute {p.major}.{p.minor} | CUDA {cuda_ver} | '
              f'FP16 {"ON (Ampere+)" if fp16_ok else "OFF"}')
        if '3070' in p.name:
            print('[INFO] RTX 3070: 8 GB VRAM sangat longgar utk YOLO26m-pose '
                  'imgsz 640 — aman berjalan realtime tanpa --skip.')
        short = f'{p.name} | FP16' if fp16_ok else f'{p.name} | FP32'
        return short.replace('NVIDIA GeForce ', '')
    if dev and str(dev).startswith('mps'):
        print('[INFO] device: Apple Silicon (mps)')
        return 'MPS | FP32'
    print('[INFO] device: CPU (FP32) — utk GPU: pasang torch build CUDA, '
          '--device auto akan mendeteksi sendiri.')
    return 'CPU | FP32'


def warmup_gpu(model, kw, dev, imgsz):
    """3 iterasi dummy di GPU: inisialisasi CUDA/cuDNN + autotune, anti-jeda
    pada frame pertama stream realtime. CPU: dilewati (murah)."""
    if not (dev and str(dev).startswith('cuda')):
        return
    import numpy as np
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    t0 = time.time()
    for _ in range(3):
        model(dummy, **kw)
    try:
        import torch
        torch.cuda.synchronize()
    except Exception:
        pass
    print(f'[INFO] warmup CUDA selesai ({time.time() - t0:.1f}s) — frame '
          'pertama siap tanpa jeda')


# ---------------- visualisasi realtime ----------------
def _txt(frame, txt, org, scale, color, thick=1, bg=None, pad=4, align_right=False):
    """putText dgn opsi panel latar (terbaca di background terang) + rata-kanan."""
    import cv2
    (tw, th), bl = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = int(org[0]), int(org[1])
    if align_right:
        x -= tw
    if bg is not None:
        cv2.rectangle(frame, (x - pad, y - th - pad),
                      (x + tw + pad, y + pad + bl // 2), bg, -1)
    cv2.putText(frame, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick,
                cv2.LINE_AA)


def draw_skeleton(frame, kpts, s):
    """21 keypoint MediaPipe: garis per-jari warna + titik; conf rendah = cincin."""
    import cv2
    # garis: underlay gelap dulu biar kontras di background apa pun
    for a, b in BONES:
        xa, ya, ca = kpts[a]
        xb, yb, cb = kpts[b]
        p1, p2 = (int(xa), int(ya)), (int(xb), int(yb))
        cv2.line(frame, p1, p2, (30, 30, 30), max(2, int(3 * s)))
        cv2.line(frame, p1, p2, POINT_COLOR[a], max(1, int(2 * s)))
    for i, (x, y, c) in enumerate(kpts):
        p = (int(x), int(y))
        if c < LOW_KPT_CONF:                      # tebakan (mis. jari terkatup)
            cv2.circle(frame, p, int(5 * s), (0, 0, 255), max(1, int(2 * s)))
        else:
            cv2.circle(frame, p, int(3 * s), POINT_COLOR[i], -1)


def draw_realtime(frame, r, names, hud, no_kpt=False):
    """Overlay labeling realtime: box+skeleton per deteksi, banner top-1,
    label stabil, kalimat isyarat, HUD device/fps/latensi. Return frame BGR."""
    import cv2
    img = frame.copy()
    h_px, w_px = img.shape[:2]
    s = max(0.6, min(1.6, w_px / 1280.0))          # skala UI dari lebar frame
    n_det = len(r.boxes)
    top1 = None

    # ---- per-deteksi: box + tag + skeleton ----
    kdata = getattr(getattr(r, 'keypoints', None), 'data', None)
    for i in range(n_det):
        cls = int(r.boxes.cls[i])
        conf = float(r.boxes.conf[i])
        x0, y0, x1, y1 = (float(v) for v in r.boxes.xyxy[i].tolist())
        color = CLS_PALETTE[cls % len(CLS_PALETTE)]
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), color,
                      max(2, int(3 * s)))
        tag = f'{names.get(cls, cls)} {conf:.2f}'
        _txt(img, tag, (int(x0), max(12, int(y0 - 8 * s))), 0.55 * s,
             (255, 255, 255), max(1, int(1 * s)), bg=(30, 30, 30))
        if not no_kpt and kdata is not None and len(kdata) > i:
            kpts = kdata[i][:, :3].tolist()        # (21, 3): x, y, conf
            draw_skeleton(img, kpts, s)
        if top1 is None or conf > top1[1]:
            top1 = (names.get(cls, cls), conf, cls)

    # ---- HUD kiri-atas: device, fps, latensi ----
    lines = [hud.get('device', '-'),
             f"{hud.get('fps', 0):.0f} fps | model {hud.get('ms', 0):.0f} ms",
             f"frame proses: {hud.get('n_proc', 0)}"]
    y = 14 * s
    for ln in lines:
        y += int(26 * s)
        _txt(img, ln, (int(12 * s), y), 0.5 * s, (250, 250, 250), 1,
             bg=(30, 30, 30))

    # ---- kalimat isyarat kanan-atas ----
    sentence = hud.get('sentence') or []
    run_txt = hud.get('run_txt', '')
    if sentence or run_txt:
        txts = ['KALIMAT: ' + ' '.join(sentence[-14:])] if sentence else []
        if run_txt:
            txts.append(f'bergerak: {run_txt}')
        y = 10 * s
        for ln in txts:
            y += int(26 * s)
            _txt(img, ln, (w_px - int(12 * s), y), 0.5 * s, (250, 250, 250), 1,
                 bg=(30, 30, 30), align_right=True)

    # ---- label stabil kiri-bawah ----
    _txt(img, f"stabil: {hud.get('stable', '-')} x{hud.get('stable_n', 0)}",
         (int(12 * s), h_px - int(14 * s)), 0.6 * s, (60, 255, 60), max(1, int(2 * s)),
         bg=(30, 30, 30))

    # ---- banner top-1 tengah-bawah + bar confidence ----
    if top1:
        name, conf, cls = top1
        bw = int(w_px * 0.34 * conf)               # panjang bar = confidence
        bh = int(10 * s)
        by = h_px - int(12 * s)
        cv2.rectangle(img, (w_px // 2 - int(w_px * 0.17), by - bh),
                      (w_px // 2 + int(w_px * 0.17), by), (30, 30, 30), -1)
        cv2.rectangle(img, (w_px // 2 - int(w_px * 0.17), by - bh),
                      (w_px // 2 - int(w_px * 0.17) + bw, by),
                      CLS_PALETTE[cls % len(CLS_PALETTE)], -1)
        _txt(img, f'{name} {conf * 100:.0f}%',
             (w_px // 2 - int(46 * s), by - int(20 * s)), 0.9 * s,
             (255, 255, 255), max(2, int(2 * s)))
    else:
        _txt(img, 'tidak ada deteksi',
             (w_px // 2 - int(80 * s), h_px - int(26 * s)), 0.6 * s,
             (120, 120, 120), 1, bg=(30, 30, 30))
    return img


def one_record(path, r, names, t=None):
    """Rekor JSON utk gambar (format selaras versi finalisasi sebelumnya)."""
    dets = []
    for b in range(len(r.boxes)):
        det = {
            'kelas': names[int(r.boxes.cls[b])],
            'conf': round(float(r.boxes.conf[b]), 3),
            'box_xyxy': [round(float(v), 1) for v in r.boxes.xyxy[b].tolist()],
        }
        if r.keypoints is not None:
            det['keypoints_xy'] = [[round(float(x), 1), round(float(y), 1)]
                                   for x, y in r.keypoints.xy[b].tolist()]
        dets.append(det)
    dets.sort(key=lambda d: -d['conf'])
    rec = {'sumber': path, 'deteksi': dets}
    if t is not None:
        rec['t'] = round(t, 2)
    return rec


def frame_record(idx, t, r, names):
    """Rekor JSONL per-frame utk video/stream (box + 21 keypoint x,y)."""
    det = []
    for i in range(len(r.boxes)):
        kp = r.keypoints.data[i][:, :2].tolist()   # (21, 2)
        det.append({
            'cls': int(r.boxes.cls[i]), 'name': names.get(int(r.boxes.cls[i])),
            'conf': round(float(r.boxes.conf[i]), 3),
            'xyxy': [round(float(v), 1) for v in r.boxes.xyxy[i].tolist()],
            'kpts': [[round(float(x), 1), round(float(y), 1)] for x, y in kp],
        })
    return {'frame': idx, 't': round(t, 2), 'detections': det}


def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description='Inferensi SIBI YOLO26-pose (box + 21 keypoint + label kelas)',
        epilog=__doc__.split('Dependensi:')[0])
    ap.add_argument('--source', default=None,
                    help='gambar/folder/video, index webcam (mis. 0), URL '
                         'rtsp/http, atau device v4l2 /dev/video0 (scrcpy)')
    ap.add_argument('--list-classes', action='store_true',
                    help='cetak daftar 49 kelas lalu keluar')
    ap.add_argument('--weights', default=None,
                    help='path bobot .pt (default: otomatis via weights/CHAMPION.txt)')
    ap.add_argument('--conf', type=float, default=0.35,
                    help='ambang confidence (default 0.35)')
    ap.add_argument('--iou', type=float, default=0.5, help='ambang IoU NMS')
    ap.add_argument('--imgsz', type=int, default=640,
                    help='ukuran inferensi (default 640 = ukuran training)')
    ap.add_argument('--save-dir', default='hasil_inferensi',
                    help='folder output visual')
    ap.add_argument('--save', default=None,
                    help='path video beranotasi (sumber video/stream)')
    ap.add_argument('--json', dest='json_out', default=None,
                    help='path JSON hasil (mode gambar/folder)')
    ap.add_argument('--jsonl', default=None,
                    help='path JSONL per-frame (mode video/stream)')
    ap.add_argument('--no-kpt', action='store_true', help='jangan gambar keypoint')
    ap.add_argument('--device', default='auto',
                    help='auto (default: cuda:0 bila tersedia) | cpu | cuda:0 | mps:0')
    ap.add_argument('--half', default='auto', help='auto | on | off (default auto)')
    ap.add_argument('--skip', type=int, default=1,
                    help='proses 1 dari N frame — turunkan beban CPU stream')
    ap.add_argument('--smooth', type=int, default=12,
                    help='stabilisasi label: modus N frame terakhir (0=off)')
    ap.add_argument('--show', action='store_true',
                    help='tampilkan window (q/Esc keluar, c hapus kalimat)')
    ap.add_argument('--max-frames', type=int, default=0, help='0 = tanpa batas')
    ap.add_argument('--limit-sec', type=float, default=0,
                    help='batasi durasi stream live (0 = tanpa batas)')
    ap.add_argument('--plain', action='store_true',
                    help='pakai overlay bawaan ultralytics (tanpa HUD/kalimat)')
    ap.add_argument('--commit', type=int, default=15,
                    help='isyarat dikunci ke KALIMAT setelah ditahan >= N frame '
                         'proses (default 15; 0 = off)')
    ap.add_argument('--no-sentence', action='store_true',
                    help='jangan akumulasi kalimat isyarat')
    args = ap.parse_args()

    from ultralytics import YOLO   # import di sini agar --help tetap cepat

    w = pick_weights(args.weights)
    print(f'[INFO] bobot: {w}')
    model = YOLO(w)
    names = model.names
    if args.list_classes:
        for i, n in names.items():
            print(f'{i:>3}  {n}')
        return
    if args.source is None:
        sys.exit('[ERROR] berikan --source (atau --list-classes)')
    print(f'[INFO] {len(names)} kelas: {list(names.values())[:8]} ...')

    # ---- device: auto-detect CUDA (RTX 3070 dsb.), FP16 otomatis di Ampere+ ----
    dev = resolve_device(args.device)
    hud_dev = device_banner(dev)
    kw = dict(conf=args.conf, iou=args.iou, imgsz=args.imgsz, verbose=False,
              half=(True if args.half == 'on' else
                    (False if args.half == 'off' else
                     (True if (dev and str(dev).startswith('cuda')) else False))))
    if dev:
        kw['device'] = dev
    warmup_gpu(model, kw, dev, args.imgsz)

    kind, src = resolve_source(args.source)

    # ---------- mode gambar / folder ----------
    if kind in ('image', 'dir'):
        files = ([os.path.join(src, f) for f in sorted(os.listdir(src))
                  if f.lower().endswith(IMG_EXT)] if kind == 'dir' else [src])
        os.makedirs(args.save_dir, exist_ok=True)
        from PIL import Image
        records = []
        for f in files:
            try:
                rr = model(f, **kw)
                if not rr:
                    raise ValueError('tidak bisa dibaca model/ultralytics')
                r = rr[0]
            except Exception as e:
                print(f'  {os.path.basename(f)} -> LEWATI ({type(e).__name__}: '
                      f'{str(e)[:80]})')
                continue
            im = r.plot(**plot_kw(args.no_kpt))
            out = os.path.join(args.save_dir, os.path.basename(f))
            Image.fromarray(im[:, :, ::-1]).save(out)
            records.append(one_record(f, r, names))
            top = records[-1]['deteksi'][0] if records[-1]['deteksi'] else None
            label = top['kelas'] if top else 'tidak terdeteksi'
            conf = f' ({top["conf"]:.2f})' if top else ''
            print(f'  {os.path.basename(f)} -> {label}{conf}')
        if args.json_out:
            with open(args.json_out, 'w') as f:
                json.dump(records, f, indent=1, ensure_ascii=False)
            print(f'[INFO] JSON: {args.json_out}')
        print('[SELESAI] hasil visual di', args.save_dir)
        return

    # ---------- mode video / webcam / URL / device v4l2 ----------
    import cv2
    is_live = kind in ('cam', 'url', 'device')
    print(f'[INFO] sumber={args.source} (tipe={kind}, live={is_live})')
    cap = open_capture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w_px = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    h_px = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    print(f'[INFO] {w_px}x{h_px} @ {fps:.1f} fps | skip={args.skip} '
          f'smooth={args.smooth} conf={args.conf} | commit={args.commit}')

    writer = None
    if args.save:
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*'mp4v'),
                                 fps, (w_px, h_px))
    jf = open(args.jsonl, 'w') if args.jsonl else None

    n_proc = n_read = 0
    t0 = time.time()
    t_last = t0
    ms_model = 0.0
    recent = collections.deque(maxlen=args.smooth or 1)
    stable, stable_n = '-', 0
    last_frame_t = time.time()
    pk = plot_kw(args.no_kpt)

    # akumulasi kalimat isyarat
    do_sentence = (not args.no_sentence) and args.commit > 0
    run_cls, run_len = None, 0
    sentence = []
    ts_buf = collections.deque(maxlen=30)          # utk fps/latensi HUD
    ms_buf = collections.deque(maxlen=30)

    def flush_run():
        """Kunci isyarat yang selesai ditahan >= --commit frame ke kalimat."""
        if run_cls is not None and run_cls >= 0 and run_len >= args.commit:
            sentence.append(names.get(run_cls, str(run_cls)))
            print(f'[KALIMAT] +{names.get(run_cls, run_cls)} '
                  f'(ditahan {run_len} frame) -> "{" ".join(sentence[-8:])}"')

    def stats():
        nonlocal t_last
        dt = time.time() - t_last
        fps_p = (n_proc - stats.last) / dt if dt > 0 else 0
        stats.last = n_proc
        print(f'[STAT] {time.time()-t0:6.1f}s | baca={n_read} proses={n_proc} '
              f'| {fps_p:5.1f} frame/s | model rata2 '
              f'{ms_model/max(n_proc,1):.0f} ms | label stabil: {stable} '
              f'({stable_n})', flush=True)
    stats.last = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if is_live:
                    if time.time() - last_frame_t > 10:
                        print('[WARN] tidak ada frame 10s — reconnect ...')
                        cap.release()
                        time.sleep(2)
                        try:
                            cap = open_capture(src)
                        except SystemExit:
                            break
                        last_frame_t = time.time()
                    else:
                        time.sleep(0.2)
                    continue
                break                          # EOF file
            n_read += 1
            last_frame_t = time.time()
            if args.limit_sec and time.time() - t0 > args.limit_sec:
                print('[INFO] batas durasi tercapai.'); break
            if args.max_frames and n_read > args.max_frames:
                break
            if args.skip > 1 and (n_read % args.skip):
                continue
            n_proc += 1

            tm = time.time()
            r = model(frame, **kw)[0]
            ms = (time.time() - tm) * 1000
            ms_model += ms
            ts_buf.append(time.time())
            ms_buf.append(ms)

            # label stabil: modus N frame terakhir (anti-flicker)
            if len(r.boxes):
                recent.append(int(r.boxes.cls[int(r.boxes.conf.argmax())]))
            elif args.smooth:
                recent.append(-1)
            ci = -1
            if args.smooth:
                ci, cnt = collections.Counter(recent).most_common(1)[0]
                stable = names.get(ci, '-') if ci >= 0 else '-'
                stable_n = cnt
            elif len(r.boxes):
                ci = int(r.boxes.cls[int(r.boxes.conf.argmax())])
                stable, stable_n = names.get(ci, '-'), 1

            # kalimat isyarat: run kelas top-1; -1 hanya menghentikan sementara
            if do_sentence:
                if ci >= 0 and ci == run_cls:
                    run_len += 1
                elif ci >= 0:
                    flush_run()
                    run_cls, run_len = ci, 1

            # ---- render ----
            if args.plain:
                drawn = r.plot(**pk)
            else:
                if len(ts_buf) >= 2:
                    fps_hud = (len(ts_buf) - 1) / max(ts_buf[-1] - ts_buf[0], 1e-9)
                else:
                    fps_hud = 0.0
                run_txt = (f'{names.get(run_cls, run_cls)} {min(run_len, args.commit)}/'
                           f'{args.commit}'
                           if (do_sentence and run_cls is not None and run_cls >= 0)
                           else '')
                drawn = draw_realtime(frame, r, names, {
                    'device': hud_dev, 'fps': fps_hud,
                    'ms': sum(ms_buf) / len(ms_buf), 'n_proc': n_proc,
                    'stable': stable, 'stable_n': stable_n,
                    'sentence': sentence if do_sentence else [],
                    'run_txt': run_txt,
                }, no_kpt=args.no_kpt)
            if writer:
                writer.write(drawn)
            if jf:
                jf.write(json.dumps(frame_record(
                    n_read, time.time() - t0, r, names)) + '\n')
            if args.show:
                cv2.imshow('SIBI realtime (q=keluar, c=hapus kalimat)', drawn)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), 27):
                    break
                if key == ord('c'):
                    sentence.clear()
                    run_cls, run_len = None, 0
                    print('[KALIMAT] dikosongkan')
            if time.time() - t_last >= 10:
                stats(); t_last = time.time()
    except KeyboardInterrupt:
        print('\n[INFO] dihentikan pengguna')
    finally:
        flush_run()
        cap.release()
        if writer:
            writer.release()
        if jf:
            jf.close()
        if args.show:
            cv2.destroyAllWindows()

    dt = time.time() - t0
    print(f'[DONE] {n_read} frame dibaca, {n_proc} diproses dalam {dt:.1f}s '
          f'({n_proc/max(dt,.001):.1f} frame/s diproses)')
    if do_sentence and sentence:
        print(f'[DONE] KALIMAT ISYARAT: "{" ".join(sentence)}"')
    if writer:
        print(f'[DONE] video beranotasi: {args.save}')
    if jf:
        print(f'[DONE] deteksi per frame: {args.jsonl}')


if __name__ == '__main__':
    main()
