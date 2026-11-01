#!/usr/bin/env python3
"""Inferensi pengenalan isyarat SIBI (49 kelas, 21 keypoint tangan) — YOLO26-pose.

Program berfokus pada 26 huruf SIBI: 24 huruf statis (pose tangan) ditambah
huruf gerak J & Z yang digambar kapital di udara dengan ujung telunjuk.
Prediksi kata/angka dari model 49 kelas tidak pernah ditampilkan ataupun
diucapkan (diperlakukan seperti tidak ada isyarat). J & Z dikenali dari
lintasan gerakan lalu diucapkan setelah --motion-hold detik diam sebagai
konfirmasi.

Model juara hasil ratchet Kaggle T4x2 (lihat weights/CHAMPION.txt). Skrip ini
memuat bobot terbaik secara otomatis lalu menjalankan deteksi + keypoint pada:

  - gambar / folder gambar        : --source foto.jpg | folder/
  - video file                    : --source video.mp4
  - webcam                        : --source 0
  - URL stream (RTSP/HTTP-MJPEG)  : --source http://ip:8080/video
  - device v4l2 (kamera virtual)  : --source /dev/video0   ← jalur scrcpy

Sumber dari HP Android via scrcpy — panduan lengkap di docs/INFERENCE.md:
  scrcpy --video-source=camera --camera-size=1280x720 --camera-fps=30 \
         --no-window --no-audio --no-playback --v4l2-sink=/dev/video0
  python scripts/inference_sibi.py --source /dev/video0

Contoh:
  # 1 foto (bobot juara otomatis):
  python scripts/inference_sibi.py --source foto.jpg
  # folder foto:
  python scripts/inference_sibi.py --source dataset/uji/ --save-dir hasil/
  # webcam:
  python scripts/inference_sibi.py --source 0
  # video + dump deteksi per-frame (JSONL) + video beranotasi:
  python scripts/inference_sibi.py --source sibi.mp4 --jsonl det.jsonl \
      --save hasil.mp4
  # stream + suara: huruf statis ditahan 2 s -> diucap sekali; J/Z digambar
  # di udara -> diucap setelah diam 0.5 s (pocket-tts, CPU):
  python scripts/inference_sibi.py --source 0 --show --tts
  # daftar 49 kelas + 24 huruf statis aktif:
  python scripts/inference_sibi.py --list-classes

Dependensi:
  pip install ultralytics opencv-python
  pip install pocket-tts sounddevice soundfile     # hanya untuk --tts
"""
import argparse
import collections
import json
import math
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
TTS_REPO = 'hf://anak10thn/pocket-tts-indonesian'
# huruf tunggal dibaca dengan ejaan Indonesia; kata dibaca apa adanya
EJAAN = dict(zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ',
                 'a be ce de e ef ge ha i je ka el em en o pe ki er es te u ve we '
                 'eks ye zet'.split()))


def static_letters(names):
    # huruf statis utk program: nama kelas tepat satu huruf, tanpa J/Z
    # (J tak ada di model; Z ada tapi aslinya huruf gerak yang digambar)
    return frozenset(n for n in names
                     if len(n) == 1 and n.isalpha() and n not in ('J', 'Z'))


def map_label(name, letters):
    # kelas di luar huruf statis (kata/angka) -> '-' agar tak tampil/diucap
    return name if name in letters else '-'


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


def tahan(st, label, now, hold):
    """Aturan tahan (CONTEXT.md): label stabil sama >= hold detik -> ucap sekali;
    boleh ucap lagi setelah label berganti / '-'. st = [label, t0, sudah_diucap].
    -> (label yang diucapkan sekarang atau None, lama tahan detik)."""
    if label != st[0]:
        st[:] = [label, now, False]
    dur = now - st[1]
    if label == '-' or st[2] or dur < hold:
        return None, dur
    st[2] = True
    return label, dur


# ---------------- pengenal huruf gerak J & Z ----------------
# Semua ambang jarak relatif thd hand_size (diagonal bbox tangan) sehingga
# invarian thd jarak kamera; hanya satuan detik yang absolut.
MOTION_WINDOW_S = 1.6       # jendela riwayat ujung telunjuk
MOTION_MIN_SPAN_S = 0.35    # rentang minimum buffer sebelum diklasifikasi
MOTION_HOLD_S = 0.5         # diam sebelum huruf gambar diucapkan
MOTION_REFRACTORY_S = 1.2   # jeda pasca-ucapan sebelum boleh menggambar lagi
MOTION_LOST_S = 0.3         # tangan hilang sebentar sebelum buffer dibuang
MOTION_EMA = 0.5            # bobot EMA penenang lintasan
MOTION_GATE_DIAG = 0.5      # gerak sah: diagonal bbox goresan >= 0.5 x tangan
MOTION_GATE_LEN = 1.2       # gerak sah: panjang lintasan >= 1.2 x tangan
MOTION_MOVE = 0.05          # geser per-frame yg dihitung "masih bergerak"
MOTION_CANCEL = 0.35        # akumulasi geser sejak match -> arm batal
MOTION_RDP_EPS = 0.22       # epsilon RDP relatif diagonal bbox goresan
MOTION_TURN_DEG = 25.0      # belok < 25 derajat -> segmen digabung
MOTION_TINY = 0.08          # segmen < 0.08 x tangan = remah, dilebur


def _rdp(pts, eps):
    """Ramer-Douglas-Peucker: poliline -> titik sudut pentingnya."""
    if len(pts) < 3:
        return list(pts)
    ax, ay = pts[0]
    bx, by = pts[-1]
    dx, dy = bx - ax, by - ay
    norm = math.hypot(dx, dy)
    idx, best = -1, 0.0
    for i in range(1, len(pts) - 1):
        px, py = pts[i]
        if norm > 1e-9:                     # jarak ke garis penghubung ujung
            d = abs(dy * (px - ax) - dx * (py - ay)) / norm
        else:                               # ujung bertumpuk
            d = math.hypot(px - ax, py - ay)
        if d > best:
            idx, best = i, d
    if best <= eps:
        return [pts[0], pts[-1]]
    kiri = _rdp(pts[:idx + 1], eps)
    kanan = _rdp(pts[idx:], eps)
    return kiri[:-1] + kanan


def _merge_turn(segs, max_deg):
    """Lebur segmen berurutan yang hampir segaris (belok < max_deg)."""
    out = []
    for dx, dy in segs:
        if out:
            pdx, pdy = out[-1]
            turn = math.degrees(abs(math.atan2(dy, dx) - math.atan2(pdy, pdx)))
            if turn > 180.0:
                turn = 360.0 - turn
            if turn < max_deg:
                out[-1] = (pdx + dx, pdy + dy)    # gabung = jumlah vektor
                continue
        out.append((dx, dy))
    return out


def _merge_tiny(segs, min_len):
    """Lebur segmen remah ke tetangganya hingga tak ada yg < min_len."""
    segs = list(segs)
    while len(segs) > 1:
        for i, (dx, dy) in enumerate(segs):
            if math.hypot(dx, dy) >= min_len:
                continue
            if i > 0:
                px, py = segs[i - 1]
                segs[i - 1] = (px + dx, py + dy)
            else:
                nx, ny = segs[1]
                segs[1] = (nx + dx, ny + dy)
            del segs[i]
            break
        else:
            break                               # tidak ada remah tersisa
    return segs


class MotionJZ:
    """Mesin state huruf gerak J/Z dari lintasan ujung telunjuk (piksel).

    IDLE -> PENDING (pola J/Z cocok) -> FIRED (diam cukup lama, huruf
    diucap sekali) -> refractory -> IDLE. Koordinat gambar: y tumbuh ke
    bawah. Murni python+math agar mudah diuji tanpa torch/cv2.
    """

    def __init__(self, motion_hold=MOTION_HOLD_S):
        self.motion_hold = motion_hold
        self._state = 'IDLE'
        self._buf = []            # (t, x, y) ujung telunjuk ter-EMA
        self._ema = None
        self._last_seen = None    # t terakhir tangan terlihat
        self._last_move_t = 0.0   # t terakhir ujung bergerak signifikan
        self._moved = 0.0         # akumulasi geser sejak match
        self._letter = None       # huruf yang menunggu konfirmasi diam
        self._fired = None
        self._fired_t = -1e9
        self._now = 0.0

    @property
    def pending(self):
        # sedang menggambar dan menunggu konfirmasi diam
        return self._state == 'PENDING'

    @property
    def status(self):
        # huruf yang diucapkan dalam 1.2 s terakhir (teks '{huruf} (gerakan)')
        if self._fired and self._now - self._fired_t < MOTION_REFRACTORY_S:
            return self._fired
        return None

    @property
    def trail(self):
        return [(p[1], p[2]) for p in self._buf]

    def _reset(self):
        # kosongkan buffer & arm; dipakai saat tangan hilang / setelah ucapan
        self._buf = []
        self._ema = None
        self._moved = 0.0
        self._letter = None
        self._state = 'IDLE'

    def update(self, t, tip, hand_size):
        """Satu panggilan per frame; tip=None saat tangan tak terdeteksi.
        -> huruf yang baru saja diucapkan frame ini, atau None."""
        self._now = t
        if tip is None:
            if self._last_seen is not None \
                    and t - self._last_seen > MOTION_LOST_S:
                self._reset()     # tangan hilang: kosongkan dr state mana pun
            return None
        self._last_seen = t
        x, y = float(tip[0]), float(tip[1])
        if not self._buf:
            self._ema = (x, y)
        else:
            ex, ey = self._ema
            self._ema = (MOTION_EMA * x + (1.0 - MOTION_EMA) * ex,
                         MOTION_EMA * y + (1.0 - MOTION_EMA) * ey)
        sx, sy = self._ema

        if self._state == 'FIRED':
            # refractory: tak merekam; kembali IDLE setelah 1.2 s / tangan hilang
            if t - self._fired_t >= MOTION_REFRACTORY_S:
                self._state = 'IDLE'
            return None

        if self._state == 'PENDING' and self._buf:
            step = math.hypot(sx - self._buf[-1][1], sy - self._buf[-1][2])
            if step > MOTION_MOVE * hand_size:
                self._last_move_t = t        # masih bergerak -> diam belum sah
            self._moved += step
            if self._moved > MOTION_CANCEL * hand_size:
                # lanjut menggambar goresan baru: batal, buffer dipertahankan
                self._state = 'IDLE'
                self._moved = 0.0

        self._buf.append((t, sx, sy))
        cutoff = t - MOTION_WINDOW_S
        while self._buf and self._buf[0][0] < cutoff:
            del self._buf[0]

        if self._state == 'IDLE':
            if self._buf and t - self._buf[0][0] >= MOTION_MIN_SPAN_S \
                    and self._gates(self._buf, hand_size):
                letter = self._classify(self._buf, hand_size)
                if letter:
                    self._state = 'PENDING'
                    self._letter = letter
                    self._last_move_t = t    # diam dihitung sejak cocok
                    self._moved = 0.0
            return None

        # PENDING: ucapan bila sudah diam cukup lama
        if t - self._last_move_t >= self.motion_hold:
            letter = self._letter
            self._reset()
            self._state = 'FIRED'
            self._fired, self._fired_t = letter, t
            return letter
        return None

    @staticmethod
    def _gates(buf, hand_size):
        # goresan harus cukup besar relatif tangan agar dianggap sengaja
        xs = [p[1] for p in buf]
        ys = [p[2] for p in buf]
        diag = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        panjang = sum(math.hypot(buf[i][1] - buf[i - 1][1],
                                 buf[i][2] - buf[i - 1][2])
                      for i in range(1, len(buf)))
        return (diag >= MOTION_GATE_DIAG * hand_size
                and panjang >= MOTION_GATE_LEN * hand_size)

    @staticmethod
    def _classify(buf, hand_size):
        """'J' | 'Z' | None dari buffer (t, x, y)."""
        pts = [(p[1], p[2]) for p in buf]
        if len(pts) < 3:
            return None
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        bw, bh = max(xs) - min(xs), max(ys) - min(ys)
        diag = math.hypot(bw, bh)
        if diag < 1e-6:
            return None
        sudut = _rdp(pts, MOTION_RDP_EPS * diag)
        segs = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(sudut, sudut[1:])]
        segs = _merge_tiny(_merge_turn(segs, MOTION_TURN_DEG),
                           MOTION_TINY * hand_size)
        total = sum(math.hypot(dx, dy) for dx, dy in segs)
        if total < 1e-6:
            return None
        return MotionJZ._match_z(segs, total, bw, bh) \
            or MotionJZ._match_j(segs, total)

    @staticmethod
    def _match_z(segs, total, bw, bh):
        """Z: garis atas & bawah mendatar searah, diagonal turun di antaranya.
        Kanan-ke-kiri maupun cerminnya (kiri-ke-kanan) sama-sama sah."""
        if len(segs) != 3 or bw < 1e-6:
            return None
        (a1x, a1y), (a2x, a2y), (a3x, a3y) = segs
        if abs(a1y) > 0.35 * abs(a1x) or abs(a3y) > 0.35 * abs(a3x):
            return None                      # garis atas/bawah wajib mendatar
        if a1x * a3x <= 0:
            return None                      # arah mendatar wajib sama
        l1 = math.hypot(a1x, a1y)
        l2 = math.hypot(a2x, a2y)
        l3 = math.hypot(a3x, a3y)
        if l1 < 0.2 * total or l3 < 0.2 * total or l2 < 0.15 * total:
            return None
        if a2y <= 0 or a2x * a1x > 0:
            return None                      # diagonal turun & berlawanan arah
        if bh < 0.35 * bw:
            return None                      # Z terlalu datar
        return 'Z'

    @staticmethod
    def _match_j(segs, total):
        """J: batang tegak turun dominan lalu kait mendatar ke kiri/kanan."""
        if len(segs) != 2:
            return None
        (a1x, a1y), (a2x, a2y) = segs
        l1 = math.hypot(a1x, a1y)
        l2 = math.hypot(a2x, a2y)
        if a1y <= 0 or abs(a1y) < 1.8 * abs(a1x):
            return None                      # batang utama wajib turun tegak
        if l1 < 0.5 * total:
            return None
        if abs(a2x) < 1.5 * abs(a2y):
            return None                      # kait wajib mendatar
        if not 0.12 * total <= l2 <= 0.5 * total:
            return None
        return 'J'


def start_tts(voice):
    """Muat TTS (CPU) + thread pemutar; kembalikan fungsi antre(teks).
    Antrean FIFO agar loop video tidak menunggu suara selesai."""
    import queue
    import threading
    import sounddevice as sd
    from pocket_tts import TTSModel
    tts = TTSModel.load_model(config=f'{TTS_REPO}/indonesian_6l.yaml',
                              eos_threshold=-6.0)   # -6.0 = rekomendasi model card
    state = tts.get_state_for_audio_prompt(voice)
    q = queue.Queue()

    def run():
        while True:
            text = q.get()
            try:
                sd.play(tts.generate_audio(state, text).numpy(), tts.sample_rate)
                sd.wait()
            except Exception as e:
                print(f'[WARN] TTS gagal untuk "{text}": {e}', flush=True)

    threading.Thread(target=run, daemon=True).start()
    return q.put


def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description='Inferensi SIBI YOLO26-pose (box + 21 keypoint + label kelas)',
        epilog=__doc__.split('Dependensi:')[0])
    ap.add_argument('--source', default=None,
                    help='gambar/folder/video, index webcam (mis. 0), URL '
                         'rtsp/http, atau device v4l2 /dev/video0 (scrcpy)')
    ap.add_argument('--list-classes', action='store_true',
                    help='cetak daftar kelas & huruf aktif lalu keluar')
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
    ap.add_argument('--device', default=None, help='mis. cpu / cuda:0 / mps:0')
    ap.add_argument('--half', default='auto', help='auto | on | off (default auto)')
    ap.add_argument('--skip', type=int, default=1,
                    help='proses 1 dari N frame — turunkan beban CPU stream')
    ap.add_argument('--smooth', type=int, default=12,
                    help='stabilisasi label: modus N frame terakhir (0=off)')
    ap.add_argument('--tts', action='store_true',
                    help='ucapkan isyarat lewat speaker (mode video/stream)')
    ap.add_argument('--tts-hold', type=float, default=2.0,
                    help='detik label stabil harus ditahan sebelum diucapkan')
    ap.add_argument('--motion-hold', type=float, default=0.5,
                    help='detik diam mengakhiri gambar J/Z sebelum diucapkan')
    ap.add_argument('--tts-voice',
                    default=f'{TTS_REPO}/voices/common_voice_id_19961910.mp3',
                    help='prompt suara (wav/mp3, lokal atau hf://)')
    ap.add_argument('--show', action='store_true',
                    help='tampilkan window (tekan q/Esc keluar; default headless)')
    ap.add_argument('--max-frames', type=int, default=0, help='0 = tanpa batas')
    ap.add_argument('--limit-sec', type=float, default=0,
                    help='batasi durasi stream live (0 = tanpa batas)')
    args = ap.parse_args()

    from ultralytics import YOLO   # import di sini agar --help tetap cepat

    w = pick_weights(args.weights)
    print(f'[INFO] bobot: {w}')
    model = YOLO(w)
    names = model.names
    letters = static_letters(names.values())   # 24 huruf statis program
    if args.list_classes:
        for i, n in names.items():
            print(f'{i:>3}  {n}')
        print(f'\nhuruf statis aktif ({len(letters)}): '
              f'{" ".join(sorted(letters))}')
        print('J & Z = huruf gerak: gambar kapital di udara dengan ujung '
              'telunjuk; kata & angka dari 49 kelas diabaikan program.')
        return
    if args.source is None:
        sys.exit('[ERROR] berikan --source (atau --list-classes)')
    print(f'[INFO] {len(names)} kelas: {list(names.values())[:8]} ...')

    # ultralytics >=8.4: `half` deprecated -> `quantize`; FP16 diabaikan otomatis di CPU
    kw = dict(conf=args.conf, iou=args.iou, imgsz=args.imgsz, verbose=False,
              quantize=None if args.half == 'off' else 16)
    if args.device:
        kw['device'] = args.device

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
            if top is None:
                label = 'tidak terdeteksi'
            elif top['kelas'] in letters:
                label = top['kelas']
            else:                # kata/angka: tetap direkam di JSON, tak dilabeli
                label = f'bukan huruf ({top["kelas"]})'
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
    import numpy as np
    is_live = kind in ('cam', 'url', 'device')
    print(f'[INFO] sumber={args.source} (tipe={kind}, live={is_live})')
    speak = None
    if args.tts:              # muat sebelum stream dibuka agar frame tidak basi
        print(f'[INFO] memuat TTS (CPU), suara: {args.tts_voice}')
        speak = start_tts(args.tts_voice)
    cap = open_capture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w_px = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    h_px = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    print(f'[INFO] {w_px}x{h_px} @ {fps:.1f} fps | skip={args.skip} '
          f'smooth={args.smooth} conf={args.conf}')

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
    hold_st = ['-', 0.0, False]
    motion = MotionJZ(motion_hold=args.motion_hold)   # pengenal J/Z gambar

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
            ms_model += (time.time() - tm) * 1000

            drawn = r.plot(**pk)
            # deteksi terbaik frame ini -> ujung telunjuk utk pengenal gerak
            tip, hand_size = None, 0.0
            if len(r.boxes):
                bi = int(r.boxes.conf.argmax())
                bx = r.boxes.xyxy[bi].tolist()
                hand_size = math.hypot(bx[2] - bx[0], bx[3] - bx[1])
                if r.keypoints is not None and hand_size > 1.0:
                    tip = tuple(r.keypoints.data[bi][8][:2].tolist())
            if len(r.boxes):
                recent.append(int(r.boxes.cls[int(r.boxes.conf.argmax())]))
            else:
                recent.append(-1)       # --smooth 0: deque 1 slot = label frame ini
            ci, cnt = collections.Counter(recent).most_common(1)[0]
            stable = map_label(names.get(ci, '-') if ci >= 0 else '-', letters)
            stable_n = cnt
            fired = motion.update(time.time() - t0, tip, hand_size)
            if fired and speak:         # J/Z: konfirmasi diamnya sudah lewat
                speak(EJAAN[fired])
            if args.smooth:
                cv2.putText(drawn, f'{stable} x{cnt}', (12, h_px - 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            if speak:
                said, dur = tahan(hold_st, stable, time.time(), args.tts_hold)
                if said:
                    speak(EJAAN.get(said, said.lower()))
                elif stable != '-' and not hold_st[2]:
                    cv2.putText(drawn, f'tahan {dur:.1f}/{args.tts_hold:.1f}s',
                                (12, h_px - 56), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (0, 255, 255), 2)
            trail = motion.trail
            if trail:                   # jejak emas ujung telunjuk
                pl = np.array(trail[-32:], dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(drawn, [pl], False, (108, 217, 244), 4)
            if motion.pending:
                cv2.putText(drawn, 'menggambar...', (12, h_px - 96),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (108, 217, 244), 2)
            if motion.status:
                cv2.putText(drawn, f'{motion.status} (gerakan)',
                            (12, h_px - 96), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                            (108, 217, 244), 2)
            if writer:
                writer.write(drawn)
            if jf:
                jf.write(json.dumps(frame_record(
                    n_read, time.time() - t0, r, names)) + '\n')
            if args.show:
                cv2.imshow('SIBI', drawn)
                if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                    break
            if time.time() - t_last >= 10:
                stats(); t_last = time.time()
    except KeyboardInterrupt:
        print('\n[INFO] dihentikan pengguna')
    finally:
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
    if writer:
        print(f'[DONE] video beranotasi: {args.save}')
    if jf:
        print(f'[DONE] deteksi per frame: {args.jsonl}')


if __name__ == '__main__':
    main()
