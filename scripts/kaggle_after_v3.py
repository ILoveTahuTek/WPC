#!/usr/bin/env python3
"""Orkestrasi pasca-baseline v3 (Kaggle T4x2, aturan user: max 1 notebook).

Alur:
  1. Tunggu kernel rezal69/sibi-yolo26-pose-t4x2 (v3) selesai.
  2. list_kernel_files -> unduh HANYA file kecil+best.pt (per-file via
     download_kernel_output file_path; dataset TIDAK diunduh — disk lokal
     kritis 395MB bebas; dataset tetap aman di output kernel utk kernel_sources).
  3. Catat baseline ke WPC/experiments/results_kaggle.jsonl + journal.
  4. Copy best.pt -> WPC/weights/, SUMMARY/log -> WPC/experiments/kaggle/exp00/.
  5. git commit+push (perubahan repo sesuai instruksi user).
  6. Luncurkan kaggle_ratchet_driver.py run 2 (exp01+exp02) — driver punya
     guard ensure_gpu_free() sehingga aturan 1-notebook tetap terjaga.
"""
import datetime
import json
import os
import shutil
import subprocess
import sys
import time

import requests

os.environ.setdefault('KAGGLE_API_TOKEN',
                      'KGAT_539665e9cb891df7e64c5bcae6a9a455')
from kagglesdk.kaggle_http_client import KaggleHttpClient
from kagglesdk.kernels.services.kernels_api_service import (
    ApiDownloadKernelOutputRequest, ApiListKernelFilesRequest, KernelsApiClient)

OWNER, SLUG = 'rezal69', 'sibi-yolo26-pose-t4x2'
OUT = '/home/z/my-project/exp_out/baseline_v3'
WPC = '/home/z/my-project/WPC'
RESULTS = f'{WPC}/experiments/results_kaggle.jsonl'
JOURNAL = f'{WPC}/experiments/ratchet_journal.md'
LOG = '/home/z/my-project/scripts/after_v3.log'


def now():
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def log(msg):
    line = f'[{now()}] {msg}'
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')


def client():
    return KernelsApiClient(KaggleHttpClient(
        api_token=os.environ['KAGGLE_API_TOKEN']))


def kstatus():
    r = subprocess.run(['/usr/bin/python3', '-m', 'kaggle', 'kernels',
                        'status', f'{OWNER}/{SLUG}'],
                       capture_output=True, text=True, timeout=90,
                       env=os.environ)
    return (r.stdout + r.stderr).strip()


def wait_done(max_s=3.5 * 3600):
    t0 = time.time()
    while time.time() - t0 < max_s:
        st = kstatus()
        log(f'status: {st}')
        if 'RUNNING' not in st and 'QUEUED' not in st \
                and 'ACKNOWLEDG' not in st and 'UNKNOWN' not in st:
            return st
        time.sleep(180)
    return 'TIMEOUT'


def list_files(c):
    req = ApiListKernelFilesRequest()
    req.user_name, req.kernel_slug, req.page_size = OWNER, SLUG, 200
    for attempt in range(1, 7):
        try:
            r = c.list_kernel_files(req)
            break
        except Exception as e:
            wait = 30 * attempt
            log(f'list_files 429/err ({type(e).__name__}) — tunggu {wait}s')
            time.sleep(wait)
    else:
        raise RuntimeError('list_kernel_files gagal setelah 6 percobaan')
    files = [(f.name, f.size) for f in (r.files or [])]
    tok = r.next_page_token
    while tok:
        req.page_token = tok
        r = c.list_kernel_files(req)
        files += [(f.name, f.size) for f in (r.files or [])]
        tok = r.next_page_token
    return files


def fetch(c, path, dest, tries=6):
    for i in range(1, tries + 1):
        try:
            req = ApiDownloadKernelOutputRequest()
            req.owner_slug, req.kernel_slug, req.file_path = OWNER, SLUG, path
            red = c.download_kernel_output(req)
            url = getattr(red, 'url', None)
            if not url:
                raise RuntimeError(f'redirect tanpa url: {red}')
            with requests.get(url, stream=True, timeout=600) as r:
                r.raise_for_status()
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                n = 0
                with open(dest, 'wb') as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        n += len(chunk)
            log(f'  OK {path} -> {dest} ({n:,} B)')
            time.sleep(3)
            return n
        except Exception as e:
            msg = str(e)[:120]
            if '404' in msg or 'Not Found' in msg:
                log(f'  {path}: tidak ada (skip)')
                return 0
            log(f'  retry{i} {path}: {type(e).__name__} {msg}')
            time.sleep(20 * i)
    log(f'  GAGAL total {path}')
    return 0


def pick_files(files):
    """Tidak dipakai lagi (listing 429 utk 7rb+ file dataset) — lihat main."""
    return []


def git_commit(msg):
    for cmd in (['git', '-C', WPC, 'add', '-A'],
                ['git', '-C', WPC, 'commit', '-m', msg],
                ['git', '-C', WPC, 'push']):
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0 and 'nothing to commit' not in (p.stdout or '') \
                and (p.stderr or ''):
            log(f'git: {cmd[-1]} -> {(p.stderr or p.stdout).strip()[:200]}')


def main():
    log('=== MULAI after_v3: tunggu baseline selesai ===')
    # RE-ENTRANCY: kalau baseline sudah terekam, jangan ulangi apa pun
    if os.path.exists(RESULTS):
        for line in open(RESULTS):
            if 'exp00_kaggle_' in line:
                log('baseline sudah terekam di results — exit (idempoten)')
                return 0
    final = wait_done()
    log(f'FINAL: {final}')
    if 'COMPLETE' not in final and 'COMPLETE' not in kstatus().upper():
        log('WARNING: status bukan COMPLETE — lanjut cek output anyway')

    c = client()
    # TANPA list_kernel_files (7rb+ file dataset -> 429). Unduh langsung
    # nama yang diketahui: SUMMARY.json -> winner -> best/log/args.
    os.makedirs(OUT, exist_ok=True)
    sp = os.path.join(OUT, 'SUMMARY.json')
    if fetch(c, 'SUMMARY.json', sp) == 0:
        log('SUMMARY.json tidak terunduh — stop.')
        return 1
    summ = json.load(open(sp))
    log('SUMMARY: ' + json.dumps(summ)[:400])
    won = summ.get('winner', '?')
    pose = summ.get('pose_map50')
    box = summ.get('box_map50')
    got = {'SUMMARY.json': os.path.getsize(sp)}
    targets = [f'best_{won}.pt', f'runs_v2/{won}/results.csv',
               f'runs_v2/{won}/args.yaml']
    for nm in ('m_b16', 's_b16', 'm_b8_1gpu', 's_b8_1gpu'):
        targets.append(f'train_{nm}.log')
    for name in targets:
        dest = os.path.join(OUT, name)
        n = fetch(c, name, dest)
        if n:
            got[name] = n

    # --- record baseline ---
    cfg = summ.get('config', {})
    row = {'tag': 'exp00_kaggle_' + won, 'rationale':
           'baseline Kaggle T4x2: konversi v2 + train 30ep (pembanding molab '
           '0.8338)', 'config': cfg, 'pose_map50': pose, 'box_map50': box,
           'kept': pose is not None, 'ts': now(), 'kernel': SLUG,
           'winner': won, 'gpu': summ.get('gpu'),
           'durasi_detik': summ.get('durasi_detik')}
    with open(RESULTS, 'a') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
    with open(JOURNAL, 'a') as f:
        f.write(f'\n## exp00_kaggle_{won} (baseline) — {now()}\n'
                f'- konversi v2 3 sumber + train yolo26m-pose 30ep T4x2 DDP\n'
                f'- pose mAP50 **{pose}**, box {box}, winner {won}\n'
                f'- durasi {summ.get("durasi_detik")}s | gpu: '
                f'{str(summ.get("gpu"))[:80]}\n')

    # --- artefak ke repo ---
    bp = os.path.join(OUT, f'best_{won}.pt')
    if os.path.exists(bp):
        dst = f'{WPC}/weights/yolo26m_pose_sibi_t4x2_{won}_best.pt'
        shutil.copy(bp, dst)
        log(f'weights: {dst} ({os.path.getsize(dst):,} B)')
    edir = f'{WPC}/experiments/kaggle/exp00'
    os.makedirs(edir, exist_ok=True)
    for name in got:
        if name == 'SUMMARY.json' or name.startswith('train_') \
                or name.startswith('runs_v2/'):
            src = os.path.join(OUT, name)
            if os.path.exists(src) and os.path.getsize(src) > 0:
                d = os.path.join(edir, os.path.basename(name))
                if name.endswith('.pt'):
                    continue
                shutil.copy(src, d)
    # update config best
    with open(f'{WPC}/configs/current_best_kaggle.yaml', 'w') as f:
        for k, v in cfg.items():
            if isinstance(v, bool):
                v = 'true' if v else 'false'
            f.write(f'{k}: {v}\n')

    pose_s = f'{pose:.4f}' if isinstance(pose, float) else str(pose)
    git_commit(f'exp00-kaggle baseline {won}: pose mAP50 {pose_s} — '
               f'weights+summary+log; pembanding molab 0.8338')
    log('repo updated (commit+push).')

    # CATATAN: ratchet exp01+02 TIDAK di-launch dari sini — proses background
    # tidak survive antar-pesan di environment ini. Agent menjalankan driver
    # lewat subcommand diskrit: `kaggle_ratchet_driver.py push exp01_aug_flip`
    # lalu `record exp01_aug_flip` saat kernel selesai (crash-safe).
    log('=== SELESAI after_v3 — baseline terekam; exp01 menunggu push manual ===')
    return 0


if __name__ == '__main__':
    sys.exit(main())
