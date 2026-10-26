#!/usr/bin/env python3
"""Inferensi pengenalan isyarat SIBI (49 kelas, 21 keypoint tangan) — YOLO26-pose.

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
  # stream + suara: isyarat ditahan 2 s -> diucapkan sekali (pocket-tts, CPU):
  python scripts/inference_sibi.py --source 0 --show --tts
  # daftar 49 kelas:
  python scripts/inference_sibi.py --list-classes

Dependensi:
  pip install ultralytics opencv-python
  pip install pocket-tts sounddevice soundfile     # hanya untuk --tts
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
TTS_REPO = 'hf://anak10thn/pocket-tts-indonesian'
# huruf tunggal dibaca dengan ejaan Indonesia; kata dibaca apa adanya
EJAAN = dict(zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ',
                 'a be ce de e ef ge ha i je ka el em en o pe ki er es te u ve we '
                 'eks ye zet'.split()))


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
    if args.list_classes:
        for i, n in names.items():
            print(f'{i:>3}  {n}')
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
            if len(r.boxes):
                recent.append(int(r.boxes.cls[int(r.boxes.conf.argmax())]))
            else:
                recent.append(-1)       # --smooth 0: deque 1 slot = label frame ini
            ci, cnt = collections.Counter(recent).most_common(1)[0]
            stable = names.get(ci, '-') if ci >= 0 else '-'
            stable_n = cnt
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
