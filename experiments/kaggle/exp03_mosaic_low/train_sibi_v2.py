#!/usr/bin/env python3
"""Trainer v2 utk ratchet loop SIBI 49-cls. Satu config YAML = satu eksperimen.
Output final (baris parsable):
  POSE_MAP50=<float>
  BOX_MAP50=<float>
  METRICS_JSON={...}
"""
import argparse
import json
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--base', default='/marimo/yolo26m_pose_handkp_best.pt')
    ap.add_argument('--data', default='/marimo/sibi_v2_49cls/data.yaml')
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(args.config))
    name = cfg.pop('name', 'exp')
    seed = cfg.pop('seed', 42)

    from ultralytics import YOLO
    model = YOLO(args.base)
    res = model.train(project='/kaggle/working/runs_v2', name=name, exist_ok=True,
                      seed=seed, data=args.data, **cfg)
    best_pt = f'/kaggle/working/runs_v2/' + name + '/weights/best.pt'

    vm = YOLO(best_pt).val(data=args.data, split='val',
                           imgsz=cfg.get('imgsz', 640),
                           batch=cfg.get('batch', 96),
                           name=name + '_val', exist_ok=True)

    rd = {}
    try:
        rd = {k: float(v) for k, v in dict(vm.results_dict).items()}
    except Exception as e:  # noqa: BLE001
        print(f'WARN results_dict gagal: {e}')

    pose50 = box50 = None
    for k, v in rd.items():
        if 'mAP50(P)' in k or k.endswith('/mAP50(P)'):
            pose50 = v
        if 'mAP50(B)' in k or k.endswith('/mAP50(B)'):
            box50 = v
    # fallback: parse property objek ultralytics
    if pose50 is None:
        try:
            pose50 = float(vm.pose.map50)
        except Exception:
            pass
    if box50 is None:
        try:
            box50 = float(vm.box.map50)
        except Exception:
            pass
    if pose50 is None:
        try:
            pose50 = float(vm.pose.map)
        except Exception:
            pass

    out = {'name': name, 'best_pt': best_pt, 'pose_map50': pose50,
           'box_map50': box50, 'results_dict': rd}
    print('POSE_MAP50=' + (f'{pose50:.4f}' if pose50 is not None else 'NA'))
    print('BOX_MAP50=' + (f'{box50:.4f}' if box50 is not None else 'NA'))
    print('METRICS_JSON=' + json.dumps(out))
    return 0 if pose50 is not None else 1


if __name__ == '__main__':
    sys.exit(main())
