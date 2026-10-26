#!/usr/bin/env python3
"""Verifikasi final: bandingkan file output kernel (listing asli) vs lokal."""
import os
import json

if not os.environ.get('KAGGLE_API_TOKEN'):
    raise SystemExit('Set KAGGLE_API_TOKEN dulu (env), jangan simpan token di file.')

from kagglesdk.kaggle_http_client import KaggleHttpClient
from kagglesdk.kernels.services.kernels_api_service import (
    ApiListKernelSessionOutputRequest, KernelsApiClient)

OWNER = 'rezal69'
BASE = '/home/z/my-project/WPC/experiments/kaggle'
JOBS = {
    'exp00':            ('sibi-yolo26-pose-t4x2', ('sibi_v2_49cls/', 'WPC/')),
    'exp01_aug_flip':   ('sibi-exp01-aug-flip', ()),
    'exp02_aug_low':    ('sibi-exp02-aug-low', ()),
    'exp03_mosaic_low': ('sibi-exp03-mosaic-low', ()),
    'exp04_imgsz800':   ('sibi-exp04-imgsz800', ()),
    'exp05_lr_cos':     ('sibi-exp05-lr-cos', ()),
    'exp06_kpt_gain':   ('sibi-exp06-kpt-gain', ()),
    'exp06b_kpt_gain':  ('sibi-exp06b-kpt-gain', ()),
    'exp10_epochs60':   ('sibi-exp10-epochs60', ()),
}

c = KernelsApiClient(KaggleHttpClient(api_token=os.environ['KAGGLE_API_TOKEN']))
report = {}
for tag, (slug, skips) in JOBS.items():
    req = ApiListKernelSessionOutputRequest()
    req.user_name, req.kernel_slug, req.page_size = OWNER, slug, 200
    r = c.list_kernel_session_output(req)
    names = sorted((getattr(f, 'file_name', None) or getattr(f, 'name', '') or '')
                   for f in r.files)
    names = [n for n in names if n and not n.startswith(skips)]
    outdir = os.path.join(BASE, tag)
    miss = [n for n in names
            if not os.path.exists(os.path.join(outdir, n))
            or os.path.getsize(os.path.join(outdir, n)) == 0]
    extra_local = len([f for f in os.listdir(outdir) if f == '.artifacts_complete'])
    report[tag] = {'kernel_files': len(names), 'missing': miss}
    status = 'LENGKAP' if not miss else f'KURANG {len(miss)}'
    print(f'{tag:18s} kernel={len(names):3d}  lokal-kernel-miss={len(miss):2d}  {status}')
    for m in miss:
        print(f'    MISS: {m}')
json.dump(report, open('/home/z/my-project/scripts/verify_report.json', 'w'), indent=1)
