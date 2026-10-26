#!/usr/bin/env python3
"""Unduh SEMUA file output kernel Kaggle eksperimen SIBI -> WPC/experiments/kaggle/<tag>/.

- Skip: salinan dataset (sibi_v2_49cls/) & snapshot repo (WPC/) di exp00.
- exp05: listing kosong (v2 duplikat menimpa) -> pakai daftar kanonik 51 file
  pola exp01 dengan substitusi nama; unduh by-name.
- Idempoten: file yang sudah ada (size>0) di-skip.
- Rate-limit: sleep antar file + retry backoff pada 429/5xx.
"""
import os
import sys
import json
import time

if not os.environ.get('KAGGLE_API_TOKEN'):
    raise SystemExit('Set KAGGLE_API_TOKEN dulu (env), jangan simpan token di file.')

import requests
from kagglesdk.kaggle_http_client import KaggleHttpClient
from kagglesdk.kernels.services.kernels_api_service import (
    ApiDownloadKernelOutputRequest, ApiListKernelSessionOutputRequest,
    KernelsApiClient)

OWNER = 'rezal69'
BASE = '/home/z/my-project/WPC/experiments/kaggle'
SKIP_PREFIX = ('sibi_v2_49cls/', 'WPC/')
LISTING = json.load(open('/home/z/my-project/scripts/kernel_files_listing.json'))

# tag -> (kernel_slug, daftar file (None = dari listing))
JOBS = {
    'exp00':            ('sibi-yolo26-pose-t4x2', None),
    'exp01_aug_flip':   ('sibi-exp01-aug-flip', None),
    'exp02_aug_low':    ('sibi-exp02-aug-low', None),
    'exp03_mosaic_low': ('sibi-exp03-mosaic-low', None),
    'exp04_imgsz800':   ('sibi-exp04-imgsz800', None),
    'exp05_lr_cos':     ('sibi-exp05-lr-cos', 'CANON_FROM_EXP01'),
    'exp06_kpt_gain':   ('sibi-exp06-kpt-gain', None),
    'exp06b_kpt_gain':  ('sibi-exp06b-kpt-gain', None),
    'exp10_epochs60':   ('sibi-exp10-epochs60', 'CANON_FROM_EXP01'),
}


def canonical_list(base_tag, new_tag):
    """Bangun daftar file dari pola eksperimen lain (substitusi nama)."""
    names = [x['name'] for x in LISTING[f"sibi-{base_tag}".replace('_', '-')]
             if isinstance(x, dict)]
    return [n.replace(base_tag, new_tag) for n in names]


def canonical_exp05():
    """Bangun daftar 51 file exp05 dari pola exp01 (substitusi nama)."""
    names = [x['name'] for x in LISTING['sibi-exp01-aug-flip']]
    out = []
    for n in names:
        if n.startswith('weights/'):
            out.append(n)  # weights/yolo26n.pt
        else:
            out.append(n.replace('exp01_aug_flip', 'exp05_lr_cos'))
    return out


def list_files(c, slug):
    files, page_token = [], None
    while True:
        req = ApiListKernelSessionOutputRequest()
        req.user_name, req.kernel_slug, req.page_size = OWNER, slug, 200
        if page_token:
            req.page_token = page_token
        r = c.list_kernel_session_output(req)
        batch = list(r.files or [])
        files.extend(batch)
        nxt = getattr(r, 'next_page_token', None)
        if not nxt or not batch:
            break
        page_token = nxt
    names = []
    for f in files:
        n = getattr(f, 'name', None) or getattr(f, 'file_name', '') or ''
        if n:
            names.append(n)
    return names


def download(c, slug, path, dest):
    req = ApiDownloadKernelOutputRequest()
    req.owner_slug, req.kernel_slug, req.file_path = OWNER, slug, path
    for attempt in range(4):
        try:
            red = c.download_kernel_output(req)
            url = getattr(red, 'url', None)
            if not url:
                return False, 'no-url'
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with requests.get(url, stream=True, timeout=900) as r:
                r.raise_for_status()
                tmp = dest + '.part'
                with open(tmp, 'wb') as f:
                    for ch in r.iter_content(1 << 20):
                        f.write(ch)
                os.replace(tmp, dest)
            return True, 'ok'
        except Exception as e:
            wait = [5, 20, 45][min(attempt, 2)]
            msg = f'{type(e).__name__}: {str(e)[:90]}'
            print(f'    retry {attempt+1} dalam {wait}s ({msg})', flush=True)
            time.sleep(wait)
    return False, 'gagal-setelah-retry'


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    c = KernelsApiClient(KaggleHttpClient(api_token=os.environ['KAGGLE_API_TOKEN']))
    manifest = {}
    for tag, (slug, mode) in JOBS.items():
        if only and tag != only:
            continue
        print(f'\n=== {tag}  ({slug})', flush=True)
        if mode == 'CANON_FROM_EXP01':
            names = (canonical_exp05() if tag == 'exp05_lr_cos'
                     else canonical_list('exp01_aug_flip', tag))
        else:
            try:
                names = list_files(c, slug)
            except Exception as e:
                print(f'  listing gagal ({type(e).__name__}), fallback listing cache')
                cached = LISTING.get(slug, [])
                names = [x['name'] for x in cached if isinstance(x, dict) and 'name' in x]
        names = [n for n in names if not n.startswith(SKIP_PREFIX)]
        outdir = os.path.join(BASE, tag)
        os.makedirs(outdir, exist_ok=True)
        stats = {'unduh': 0, 'skip': 0, 'gagal': []}
        for i, n in enumerate(sorted(names), 1):
            dest = os.path.join(outdir, n)
            if os.path.exists(dest) and os.path.getsize(dest) > 0:
                stats['skip'] += 1
                continue
            ok, why = download(c, slug, n, dest)
            if ok:
                stats['unduh'] += 1
                sz = os.path.getsize(dest)
                print(f'  [{i}/{len(names)}] {n} ({sz/1e6:.1f} MB)', flush=True)
            else:
                stats['gagal'].append({'name': n, 'why': why})
                print(f'  [{i}/{len(names)}] GAGAL {n}: {why}', flush=True)
            time.sleep(0.4)
        manifest[tag] = {'slug': slug, **stats}
        print(f'  >> {tag}: unduh={stats["unduh"]} skip={stats["skip"]} '
              f'gagal={len(stats["gagal"])}', flush=True)
    json.dump(manifest, open('/home/z/my-project/scripts/download_manifest.json', 'w'), indent=1)
    print('\nSELESAI. Manifest: scripts/download_manifest.json', flush=True)
    ngagal = sum(len(m['gagal']) for m in manifest.values())
    sys.exit(1 if ngagal else 0)


def _dbg():
    pass


if __name__ == '__main__':
    main()
