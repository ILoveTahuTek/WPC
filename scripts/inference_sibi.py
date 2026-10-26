#!/usr/bin/env python3
"""Inferensi SIBI real-time — YOLO26m-pose (49 kelas, 21 keypoints tangan).

Sumber video yang didukung (--source):
  1. Kamera lokal           : --source 0
  2. File video             : --source rekaman_sibi.mp4
  3. URL stream             : --source rtsp://... | http://ip:8080/video (MJPEG)
  4. Device v4l2 loopback   : --source /dev/video0   <-- jalur scrcpy (Linux)
       scrcpy --v4l2-sink=/dev/video0 --video-source=camera --no-window --no-audio
       (butuh module v4l2loopback; --video-source=camera perlu Android 12+.
        Panduan lengkap: docs/INFERENCE.md)

Opsi penting:
  --conf 0.25        threshold confidence
  --imgsz 640        ukuran inferensi (samakan dgn training: 640)
  --skip N           proses 1 dari N frame (turunkan latency utk stream)
  --device auto      cpu | cuda:0 | mps:0
  --half auto        FP16 otomatis di GPU
  --save out.mp4     tulis video beranotasi
  --json out.jsonl   dump deteksi per frame (utk integrasi aplikasi)
  --smooth N         stabilisasi label (mode dari N deteksi terakhir)
  --show             tampilkan window (butuh display; default headless)
  --limit-sec S      batasi durasi stream live (default: tak terbatas)

Contoh cepat:
  # Webcam:
  python3 scripts/inference_sibi.py --source 0
  # HP Android via scrcpy (kamera belakang, real-time, Linux):
  python3 scripts/inference_sibi.py --source /dev/video0 --skip 2
  # File rekaman scrcpy:
  python3 scripts/inference_sibi.py --source sibi.mp4 --save hasil.mp4
"""
import argparse
import collections
import json
import os
import sys
import time

import cv2

DEFAULT_W = os.path.join(os.path.dirname(__file__), '..', 'weights',
                         'yolo26m_pose_sibi_t4x2_m_b16_best.pt')


def resolve_source(raw):
    """-> (source utk cv2.VideoCapture, is_live). Terima: index int, file,
    URL (rtsp/rtmp/http), atau path device /dev/videoN."""
    raw = raw.strip()
    if raw.isdigit() and len(raw) <= 2:          # index kamera: 0, 1, ...
        return int(raw), True
    low = raw.lower()
    if low.startswith(('rtsp://', 'rtmp://', 'http://', 'https://', 'mms://')):
        return raw, True                        # stream jaringan
    if low.startswith('/dev/') or low.startswith('/sys/'):
        return raw, True                        # device v4l2 (scrcpy loopback)
    if not os.path.isfile(raw):
        sys.exit(f'[FATAL] sumber tidak ditemukan: {raw}')
    return raw, False                           # file video


def open_capture(source, is_live):
    cap = cv2.VideoCapture(source)
    if is_live and isinstance(source, int):
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)     # minimalkan latency
    if not cap.isOpened():
        sys.exit(f'[FATAL] tak bisa membuka sumber: {source}')
    return cap


def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__)
    ap.add_argument('--weights', default=os.path.abspath(DEFAULT_W))
    ap.add_argument('--source', default='0')
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--device', default='auto',
                    help='auto | cpu | cuda:0 | mps:0')
    ap.add_argument('--half', default='auto', help='auto | on | off')
    ap.add_argument('--skip', type=int, default=1,
                    help='proses 1 dari N frame (N=skip)')
    ap.add_argument('--save', default=None, help='path video beranotasi (mp4)')
    ap.add_argument('--json', default=None, help='path jsonl deteksi per frame')
    ap.add_argument('--smooth', type=int, default=12,
                    help='stabilisasi label: mode dari N frame terakhir (0=off)')
    ap.add_argument('--show', action='store_true', help='tampilkan window')
    ap.add_argument('--max-frames', type=int, default=0, help='0 = tanpa batas')
    ap.add_argument('--limit-sec', type=float, default=0,
                    help='batasi durasi stream live (0 = tanpa batas)')
    ap.add_argument('--list-classes', action='store_true')
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    if args.list_classes:
        for i, n in model.names.items():
            print(f'{i:>3}  {n}')
        return
    names = model.names
    dev = None if args.device == 'auto' else args.device
    half = True if args.half == 'on' else (
        None if args.half == 'auto' else False)

    src, is_live = resolve_source(args.source)
    cap = open_capture(src, is_live)
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    print(f'[INFO] sumber={args.source} live={is_live} {w}x{h} '
          f'@{fps_src:.1f}fps | device={args.device} half={args.half}')

    writer, jf = None, None
    if args.save:
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*'mp4v'),
                                 fps_src, (w, h))
    if args.json:
        jf = open(args.json, 'w')

    # ---- loop utama ----
    n_proc = n_read = 0
    t0 = time.time()
    t_last_stats = t0
    ms_model = 0.0
    recent = collections.deque(maxlen=args.smooth or 1)
    stable, stable_n = '-', 0
    last_frame_t = time.time()

    def stats_line():
        dt = time.time() - t_last_stats
        fps_p = (n_proc - stats_line.last) / dt if dt > 0 else 0
        stats_line.last = n_proc
        print(f'[STAT] {time.time()-t0:6.1f}s | baca={n_read} proses={n_proc} '
              f'| {fps_p:5.1f} frame/s | model rata2 {ms_model/max(n_proc,1):.0f} ms'
              f' | label stabil: {stable} ({stable_n})', flush=True)
    stats_line.last = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if is_live:                     # stream putus: coba reconnect
                    if time.time() - last_frame_t > 10:
                        print('[WARN] tidak ada frame 10s — reconnect ...')
                        cap.release()
                        time.sleep(2)
                        try:
                            cap = open_capture(src, is_live)
                            last_frame_t = time.time()
                        except SystemExit:
                            break
                    else:
                        time.sleep(0.2)
                    continue
                break                           # file: selesai (EOF)
            n_read += 1
            last_frame_t = time.time()

            if args.limit_sec and (time.time() - t0) > args.limit_sec:
                print('[INFO] batas durasi tercapai.'); break
            if args.max_frames and n_read > args.max_frames:
                break
            if args.skip > 1 and (n_read % args.skip):
                continue                         # lewati frame (latency)
            n_proc += 1

            t_m = time.time()
            res = model(frame, imgsz=args.imgsz, conf=args.conf,
                        device=dev, half=half, verbose=False)[0]
            ms_model += (time.time() - t_m) * 1000

            drawn = res.plot()
            # label stabil (mode N deteksi terakhir) — berguna utk isyarat
            if len(res.boxes):
                top = res.boxes.conf.argmax()
                recent.append(int(res.boxes.cls[int(top)]))
            elif args.smooth:
                recent.append(-1)
            if args.smooth:
                hist = collections.Counter(recent)
                ci, cnt = hist.most_common(1)[0]
                stable = names.get(ci, '-') if ci >= 0 else '-'
                stable_n = cnt
                cv2.putText(drawn, f'{stable} x{cnt}', (12, h - 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            if writer:
                writer.write(drawn)
            if jf:
                rec = {'frame': n_read, 't': round(time.time() - t0, 2),
                       'detections': []}
                for i in range(len(res.boxes)):
                    kp = res.keypoints.data[i][:, :2].tolist()  # (21, 2) xy
                    rec['detections'].append({
                        'cls': int(res.boxes.cls[i]),
                        'name': names.get(int(res.boxes.cls[i])),
                        'conf': round(float(res.boxes.conf[i]), 3),
                        'xyxy': [round(float(v), 1)
                                 for v in res.boxes.xyxy[i].tolist()],
                        'kpts': [[round(float(x), 1) for x in p] for p in kp],
                    })
                jf.write(json.dumps(rec) + '\n')
            if args.show:
                cv2.imshow('SIBI', drawn)
                if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                    break
            if time.time() - t_last_stats >= 10:
                stats_line()
                t_last_stats = time.time()
    except KeyboardInterrupt:
        print('\n[INFO] dihentikan pengguna (Ctrl+C).')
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
          f'({n_proc/max(dt,0.001):.1f} frame/s proses)')
    if args.save:
        print(f'[DONE] video beranotasi: {args.save}')
    if args.json:
        print(f'[DONE] deteksi per frame: {args.json}')


if __name__ == '__main__':
    main()
