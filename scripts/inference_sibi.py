#!/usr/bin/env python3
"""Inferensi pengenalan isyarat SIBI (49 kelas) — YOLO26-pose.

Model juara hasil ratchet Kaggle T4x2. Skrip ini memuat bobot terbaik,
menjalankan deteksi + keypoint (21 titik tangan) pada gambar / folder /
video / webcam, lalu menyimpan hasil visual + JSON.

Pemakaian:
  # 1 foto
  python scripts/inference_sibi.py --source foto.jpg
  # folder foto
  python scripts/inference_sibi.py --source dataset/uji/ --save-dir hasil/
  # video file
  python scripts/inference_sibi.py --source video.mp4
  # webcam (index 0)
  python scripts/inference_sibi.py --source 0
  # bobot eksplisit + tanpa gambar keypoint
  python scripts/inference_sibi.py --source foto.jpg \
      --weights weights/yolo26m_pose_sibi_exp03_mosaic_low_best.pt --no-kpt

Dependensi:
  pip install ultralytics opencv-python
"""
import argparse
import json
import os
import sys

DEFAULT_WEIGHTS_CANDIDATES = [
    # urutan prioritas: juara terbaru dulu (diperbarui finalizer)
    'weights/yolo26m_pose_sibi_exp10_epochs60_best.pt',
    'weights/yolo26m_pose_sibi_exp06_kpt_gain_best.pt',
    'weights/yolo26m_pose_sibi_exp05_lr_cos_best.pt',
    'weights/yolo26m_pose_sibi_exp03_mosaic_low_best.pt',
    'weights/yolo26m_pose_sibi_t4x2_m_b16_best.pt',
]


def pick_weights(explicit):
    if explicit:
        if not os.path.exists(explicit):
            sys.exit(f'[ERROR] bobot tidak ditemukan: {explicit}')
        return explicit
    # bobot juara ditandai finalizer di weights/CHAMPION.txt
    marker = os.path.join('weights', 'CHAMPION.txt')
    if os.path.exists(marker):
        cand = os.path.join('weights', open(marker).read().strip())
        if os.path.exists(cand):
            return cand
    for cand in DEFAULT_WEIGHTS_CANDIDATES:
        if os.path.exists(cand):
            return cand
    sys.exit('[ERROR] tidak menemukan bobot di weights/ — berikan --weights')


def main():
    ap = argparse.ArgumentParser(
        description='Inferensi SIBI YOLO26-pose (box + 21 keypoint + label kelas)')
    ap.add_argument('--source', required=True,
                    help='path gambar/folder/video, atau index webcam (mis. 0)')
    ap.add_argument('--weights', default=None,
                    help='path bobot .pt (default: deteksi otomatis di weights/)')
    ap.add_argument('--conf', type=float, default=0.35, help='ambang confidence (default 0.35)')
    ap.add_argument('--iou', type=float, default=0.5, help='ambang IoU NMS (default 0.5)')
    ap.add_argument('--imgsz', type=int, default=640, help='ukuran inferensi (default 640)')
    ap.add_argument('--save-dir', default='hasil_inferensi', help='folder output visual')
    ap.add_argument('--json', dest='json_out', default=None,
                    help='path file JSON hasil (mis. hasil.json)')
    ap.add_argument('--no-kpt', action='store_true', help='jangan gambar keypoint')
    ap.add_argument('--device', default=None, help='mis. cpu / cuda:0 / 0,1')
    args = ap.parse_args()

    from ultralytics import YOLO  # import di sini agar pesan error --help tetap cepat

    w = pick_weights(args.weights)
    print(f'[INFO] bobot: {w}')
    model = YOLO(w)
    names = model.names
    print(f'[INFO] {len(names)} kelas: {list(names.values())[:8]} ...')

    os.makedirs(args.save_dir, exist_ok=True)
    src = args.source
    is_stream = src.isdigit() and len(src) <= 2  # webcam index
    records = []

    kw = dict(conf=args.conf, iou=args.iou, imgsz=args.imgsz, verbose=False)
    if args.device:
        kw['device'] = args.device

    if os.path.isdir(src):
        files = [os.path.join(src, f) for f in sorted(os.listdir(src))
                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp'))]
        print(f'[INFO] {len(files)} gambar dari folder {src}')
        for f in files:
            r = model(f, **kw)[0]
            out = os.path.join(args.save_dir, os.path.basename(f))
            im = r.plot(kpt_line=not args.no_kpt, kpt_radius=3 if not args.no_kpt else 0)
            from PIL import Image
            Image.fromarray(im[:, :, ::-1]).save(out)
            records.append(one_record(f, r, names))
            top = records[-1]['deteksi'][0] if records[-1]['deteksi'] else None
            label = top['kelas'] if top else 'tidak terdeteksi'
            conf = ' ({:.2f})'.format(top['conf']) if top else ''
            print(f'  {os.path.basename(f)} -> {label}{conf}')
    elif is_stream or os.path.splitext(src)[1].lower() in ('.mp4', '.avi', '.mov', '.mkv'):
        import cv2
        cap = cv2.VideoCapture(int(src) if is_stream else src)
        if not cap.isOpened():
            sys.exit(f'[ERROR] tidak bisa membuka sumber video: {src}')
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w_px = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        h_px = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        out_path = os.path.join(args.save_dir, 'video_hasil.mp4')
        vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'),
                             fps, (w_px, h_px))
        i = 0
        print('[INFO] streaming — Ctrl-C untuk berhenti')
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                r = model(frame, **kw)[0]
                annotated = r.plot(kpt_line=not args.no_kpt,
                                   kpt_radius=3 if not args.no_kpt else 0)
                vw.write(annotated)  # r.plot() sudah BGR, sesuai cv2
                top = r.boxes.conf.argmax().item() if len(r.boxes) else None
                if top is not None:
                    print(f'\r  frame {i}: {names[int(r.boxes.cls[top])]} '
                          f'({r.boxes.conf[top]:.2f})   ', end='')
                i += 1
        except KeyboardInterrupt:
            print('\n[INFO] dihentikan pengguna')
        finally:
            cap.release()
            vw.release()
            print(f'\n[INFO] video tersimpan: {out_path}')
        records.append({'sumber': src, 'file_output': out_path, 'frame': i})
    else:
        if not os.path.exists(src):
            sys.exit(f'[ERROR] sumber tidak ditemukan: {src}')
        r = model(src, **kw)[0]
        out = os.path.join(args.save_dir, 'hasil_' + os.path.basename(src))
        im = r.plot(kpt_line=not args.no_kpt, kpt_radius=3 if not args.no_kpt else 0)
        from PIL import Image
        Image.fromarray(im[:, :, ::-1]).save(out)
        records.append(one_record(src, r, names))
        top = records[-1]['deteksi'][0] if records[-1]['deteksi'] else None
        label = top['kelas'] if top else 'tidak terdeteksi'
        conf = ' ({:.2f})'.format(top['conf']) if top else ''
        print(f'[INFO] {label}{conf} -> {out}')

    if args.json_out:
        with open(args.json_out, 'w') as f:
            json.dump(records, f, indent=1, ensure_ascii=False)
        print(f'[INFO] JSON: {args.json_out}')
    print('[SELESAI] hasil visual di', args.save_dir)


def one_record(path, r, names):
    dets = []
    for b in range(len(r.boxes)):
        det = {
            'kelas': names[int(r.boxes.cls[b])],
            'conf': float(r.boxes.conf[b]),
            'box_xyxy': [round(float(v), 1) for v in r.boxes.xyxy[b].tolist()],
        }
        if r.keypoints is not None:
            det['keypoints_xy'] = [[round(float(x), 1), round(float(y), 1)]
                                    for x, y in r.keypoints.xy[b].tolist()]
        dets.append(det)
    dets.sort(key=lambda d: -d['conf'])
    return {'sumber': path, 'deteksi': dets}


if __name__ == '__main__':
    main()
