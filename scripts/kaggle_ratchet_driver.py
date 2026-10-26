#!/usr/bin/env python3
"""Ratchet driver versi KAGGLE (autoresearch SIBI v2 49 kelas) — pengganti
molab_api. Loop identik ratchet_driver.py asli: pop proposal -> train ->
eval pose mAP50 -> keep/revert -> journal + results.jsonl + git push WPC.

Perbedaan vs molab:
  - evaluator = kernel Kaggle T4x2 (kaggle_exp/script.py parametrik)
  - baseline pembanding = m_b16 DDP T4x2 (bukan b96 molab 0.8338)
  - config tersusun dari current_best.yaml + delta proposal
  - output best.pt tidak diunduh lokal (besar); path kernel dicatat

Pemakaian:
  python3 kaggle_ratchet_driver.py status        # ringkasan hasil
  python3 kaggle_ratchet_driver.py run 3         # jalankan 3 proposal berikut
  python3 kaggle_ratchet_driver.py wait           # poll run aktif saja
"""
import datetime
import json
import os
import subprocess
import sys
import time

WPC = '/home/z/my-project/WPC'
KEXP = '/home/z/my-project/kaggle_exp'
RESULTS = f'{WPC}/experiments/results_kaggle.jsonl'
JOURNAL = f'{WPC}/experiments/ratchet_journal.md'
BEST_CFG = f'{WPC}/configs/current_best_kaggle.yaml'
EPS = 0.002
POLL_S = 240
BASE_SLUG = 'rezal69/sibi-yolo26-pose-t4x2'

DEFAULTS = dict(epochs=30, imgsz=640, batch=16, patience=30, cache='ram',
                workers=4, seed=42)

# Delta proposal — di-apply ke current best (bukan baseline), urutan program.md
PROPOSALS = [
    ('exp01_aug_flip', 'fliplr 0.5 dgn flip_idx identitas (terverifikasi)',
     dict(fliplr=0.5)),
    ('exp02_aug_low', 'aug ringan: degrees 8, translate 0.15, scale 0.6',
     dict(degrees=8.0, translate=0.15, scale=0.6)),
    ('exp03_mosaic_low', 'mosaic 1.0 -> 0.3 + close_mosaic 10',
     dict(mosaic=0.3, close_mosaic=10)),
    ('exp04_imgsz800', 'imgsz 800 (batch 8 utk T4 16GB — adaptasi dicatat)',
     dict(imgsz=800, batch=8)),
    ('exp05_lr_cos', 'lr0 0.004 + cos_lr (fine-tune stabil)',
     dict(lr0=0.004, cos_lr=True)),
    ('exp06_kpt_gain', 'pose gain 16, kpt gain 3 (target pose mAP50)',
     dict(pose=16.0, kpt=3.0)),
    ('exp06b_kpt_gain', 'pose gain 16, kobj gain 3 (FIX exp06: kpt bukan '
     'arg valid di ultralytics 8.4.188 — yang benar kobj)',
     dict(pose=16.0, kobj=3.0)),
    ('exp07_flip00', 'fliplr 0.0 (kontrol vs exp01)',
     dict(fliplr=0.0)),
    ('exp08_hsv_up', 'hsv_h .02, hsv_s .85, hsv_v .55',
     dict(hsv_h=0.02, hsv_s=0.85, hsv_v=0.55)),
    ('exp09_mixup_low', 'mixup 0.1',
     dict(mixup=0.1)),
    ('exp10_epochs60', 'budget ganda 60 epoch (cek underfit)',
     dict(epochs=60)),
]


def now():
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


KAGGLE_BIN = [sys.executable, '-m', 'kaggle']


def kaggle(*args, timeout=120):
    env = dict(os.environ)
    if not env.get('KAGGLE_API_TOKEN'):
        raise SystemExit('[FATAL] set env KAGGLE_API_TOKEN (token lama sudah di-revoke)')
    r = subprocess.run([*KAGGLE_BIN, *args], capture_output=True, text=True,
                       timeout=timeout, env=env)
    return r.returncode, (r.stdout or '') + (r.stderr or '')


def any_kernel_running():
    """GUARD aturan user: jangan ada 2+ notebook berjalan bersamaan.

    Cek: (1) kernel baseline, (2) kernel eksperimen terakhir yang kita
    push (tersimpan di .last_pushed), (3) fallback list --mine untuk
    slug tak dikenal lewat status eksplisit.
    Return (running_slug, status_line) atau (None, '').
    """
    cands = [BASE_SLUG]
    lastf = os.path.join(KEXP, '.last_pushed')
    if os.path.exists(lastf):
        s = open(lastf).read().strip()
        if s and s not in cands:
            cands.append(s)
    for slug in cands:
        rc, out = kaggle('kernels', 'status', slug, timeout=60)
        line = (out.strip().splitlines() or [''])[-1]
        if any(x in line for x in ('RUNNING', 'QUEUED', 'ACKNOWLEDG')):
            return slug, line
    return None, ''


def ensure_gpu_free(max_wait_s=4 * 3600):
    """Blokir sampai TIDAK ada kernel berjalan (aturan: max 1 notebook)."""
    t0 = time.time()
    while True:
        slug, line = any_kernel_running()
        if slug is None:
            return True
        print(f'[{now()}] GPU sibuk ({slug}: {line}) — tunggu...', flush=True)
        if time.time() - t0 > max_wait_s:
            print('TIMEOUT menunggu GPU bebas — batal push.')
            return False
        time.sleep(POLL_S)


def read_results():
    rows = []
    if os.path.exists(RESULTS):
        for line in open(RESULTS):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def best_so_far():
    rows = [r for r in read_results() if r.get('pose_map50') is not None
            and r.get('kept')]
    if not rows:
        return None, None
    b = max(rows, key=lambda r: r['pose_map50'])
    return b['pose_map50'], b


def append_result(row):
    with open(RESULTS, 'a') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')


def journal(line):
    with open(JOURNAL, 'a') as f:
        f.write(line + '\n')


def to_yaml(cfg):
    lines = []
    for k, v in cfg.items():
        if isinstance(v, bool):
            v = 'true' if v else 'false'
        lines.append(f'{k}: {v}')
    return '\n'.join(lines) + '\n'


def git_commit(msg):
    for cmd in (['git', '-C', WPC, 'add', '-A'],
                ['git', '-C', WPC, 'commit', '-m', msg],
                ['git', '-C', WPC, 'push']):
        subprocess.run(cmd, capture_output=True, text=True, check=False)


def push_exp(tag, cfg):
    slug = f'sibi-{tag.replace("_", "-").lower()}'[:64]
    meta = {
        'id': f'rezal69/{slug}', 'title': f'SIBI {tag}',
        'code_file': 'script.py', 'language': 'python',
        'kernel_type': 'script', 'is_private': True, 'enable_gpu': True,
        'enable_internet': True, 'machine_shape': 'NvidiaTeslaT4',
        'dataset_sources': [], 'kernel_sources': [BASE_SLUG],
        'competition_sources': [], 'model_sources': [],
    }
    json.dump(meta, open(f'{KEXP}/kernel-metadata.json', 'w'), indent=2)
    open(f'{KEXP}/exp_config.yaml', 'w').write(to_yaml({'name': tag, **cfg}))
    # Kaggle CLI HANYA upload code_file -> config di-embed ke script.py
    # via marker (template: kaggle_exp/script_template.py + repo backup).
    tpl = f'{KEXP}/script_template.py'
    if not os.path.exists(tpl):
        tpl = f'{WPC}/scripts/kaggle_exp_script_template.py'
    src = open(tpl).read()
    marker = "EXP_CONFIG_RAW = '''___EXP_CONFIG___'''"
    assert marker in src, f'marker config tidak ada di {tpl}'
    yml = to_yaml({'name': tag, **cfg})
    src = src.replace(marker, "EXP_CONFIG_RAW = '''\n" + yml + "'''")
    open(f'{KEXP}/script.py', 'w').write(src)
    rc, out = kaggle('kernels', 'push', '-p', KEXP,
                     '--accelerator', 'NvidiaTeslaT4')
    print(out.strip().splitlines()[-1] if out.strip() else f'rc={rc}')
    if rc == 0:
        with open(os.path.join(KEXP, '.last_pushed'), 'w') as f:
            f.write(f'rezal69/{slug}')
    return rc, slug


def wait_kernel(slug, max_s=4 * 3600):
    t0 = time.time()
    while time.time() - t0 < max_s:
        rc, out = kaggle('kernels', 'status', slug, timeout=60)
        line = out.strip().splitlines()[-1] if out.strip() else f'rc={rc}'
        print(f'[{now()}] {line}', flush=True)
        if 'RUNNING' not in line and 'QUEUED' not in line \
                and 'ACKNOWLEDG' not in line and 'UNKNOWN' not in line:
            return line
        time.sleep(POLL_S)
    return 'TIMEOUT'


def pull_summary(slug, outdir):
    os.makedirs(outdir, exist_ok=True)
    owner, kslug = slug.split('/')
    # Jalur 1: per-file via kagglesdk (hemat disk — skip best.pt/dataset)
    try:
        os.environ.setdefault('KAGGLE_API_TOKEN',
                              os.environ.get('KAGGLE_API_TOKEN', ''))
        from kagglesdk.kaggle_http_client import KaggleHttpClient
        from kagglesdk.kernels.services.kernels_api_service import (
            ApiDownloadKernelOutputRequest, KernelsApiClient)
        c = KernelsApiClient(KaggleHttpClient(
            api_token=os.environ['KAGGLE_API_TOKEN']))
        req = ApiDownloadKernelOutputRequest()
        req.owner_slug, req.kernel_slug, req.file_path = \
            owner, kslug, 'SUMMARY.json'
        red = c.download_kernel_output(req)
        url = getattr(red, 'url', None)
        if url:
            import requests as _rq
            with _rq.get(url, stream=True, timeout=600) as r:
                r.raise_for_status()
                p = os.path.join(outdir, 'SUMMARY.json')
                with open(p, 'wb') as f:
                    for ch in r.iter_content(1 << 20):
                        f.write(ch)
            return json.load(open(p))
    except Exception as e:
        print(f'  per-file pull gagal ({type(e).__name__}), fallback CLI')
    # Jalur 2: fallback CLI (unduh semua output)
    rc, out = kaggle('kernels', 'output', slug, '-p', outdir, timeout=600)
    if rc != 0:
        return None
    p = os.path.join(outdir, 'SUMMARY.json')
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def run_one(tag, rationale, delta):
    cur_score, cur_row = best_so_far()
    prev = dict(cur_row['config']) if cur_row else dict(DEFAULTS)
    prev.pop('name', None)
    prev.pop('device', None)
    prev.pop('winner', None)
    # FIX: wariskan SEMUA key dari config best (delta KEEP sebelumnya seperti
    # mosaic/close_mosaic dulunya terbuang oleh filter DEFAULTS).
    cfg = dict(prev)
    cfg.update(delta)
    cfg = {'name': tag, **cfg}
    print(f'\n=== {tag}: {rationale}')
    print(f'    config: {json.dumps(cfg)}')

    rc, slug = push_only(tag, rationale, cfg)
    if rc != 0:
        return False
    final = wait_kernel(f'rezal69/{slug}')
    return record_result(tag, rationale, cfg, slug, final)


def push_only(tag, rationale, cfg):
    """Langkah diskrit 1: guard 1-notebook + push kernel exp."""
    journal(f'\n## {tag} — {now()}\n- {rationale}\n- config: `{json.dumps(cfg)}`')
    # ATURAN USER: maksimal 1 notebook berjalan — tunggu GPU bebas dulu
    if not ensure_gpu_free():
        journal('- PUSH DITUNDA: GPU masih sibuk >4 jam (aturan 1 notebook).')
        print('PUSH DITUNDA (GPU sibuk)')
        return 3, None
    rc, slug = push_exp(tag, {k: v for k, v in cfg.items() if k != 'name'})
    if rc != 0:
        journal(f'- PUSH GAGAL: rc={rc}')
        print('PUSH GAGAL')
    else:
        print(f'PUSHED rezal69/{slug}')
    return rc, slug


def record_result(tag, rationale, cfg, slug, final_status):
    """Langkah diskrit 2: pull summary + verdict KEEP/REVERT + commit.
    Idempoten: tag yang sudah ada di results TIDAK diproses ulang."""
    if tag in {r['tag'] for r in read_results()}:
        print(f'{tag} sudah terekam — skip (idempoten)')
        return False
    full = slug if '/' in slug else f'rezal69/{slug}'
    summ = pull_summary(full, f'/home/z/my-project/exp_out/{tag}')
    pose = summ.get('pose_map50') if summ else None
    box = summ.get('box_map50') if summ else None
    # FIX: config otoritatif = config RUN sebenarnya dari SUMMARY.json kernel,
    # bukan cfg dari pemanggil (jalur CLI `record` hanya tahu DEFAULTS dan
    # kehilangan delta pemenang — insiden exp03 kehilangan mosaic 0.3).
    if summ and isinstance(summ.get('config'), dict):
        real = {k: v for k, v in summ['config'].items() if k != 'device'}
        if real.get('epochs'):
            cfg = {'name': tag, **real}
    if pose is None:
        print(f'GAGAL/NA — final: {final_status}')
        journal(f'- HASIL: GAGAL ({final_status}) — revert.')
        append_result({'tag': tag, 'rationale': rationale, 'config': cfg,
                       'pose_map50': None, 'kept': False, 'ts': now(),
                       'kernel': slug, 'final_status': final_status})
        git_commit(f'ratchet-kaggle REVERT {tag}: GAGAL ({final_status})')
        return False
    cur_score, _ = best_so_far()
    base_txt = (f'(best {cur_score:.4f})' if cur_score is not None
                else '(baseline baru)')
    improved = cur_score is None or pose > cur_score + EPS
    print(f'pose mAP50={pose:.4f} box={box:.4f} -> '
          f'{"KEEP" if improved else "REVERT"} {base_txt}')
    append_result({'tag': tag, 'rationale': rationale, 'config': cfg,
                   'pose_map50': pose, 'box_map50': box, 'kept': improved,
                   'ts': now(), 'kernel': slug, 'winner': summ.get('winner')})
    if improved:
        open(BEST_CFG, 'w').write(to_yaml(cfg))
        git_commit(f'ratchet-kaggle KEEP {tag}: pose mAP50 {pose:.4f} '
                   f'(prev {cur_score}) — {rationale}')
        journal(f'- HASIL: pose mAP50 **{pose:.4f}**, box {box:.4f} — '
                f'**KEEP** {base_txt}')
    else:
        git_commit(f'ratchet-kaggle REVERT {tag}: pose mAP50 {pose:.4f} '
                   f'<= {cur_score} — {rationale}')
        journal(f'- HASIL: pose mAP50 {pose:.4f}, box {box:.4f} — '
                f'REVERT {base_txt}')
    return improved


def find_proposal(tag):
    for t, rationale, delta in PROPOSALS:
        if t == tag:
            return rationale, delta
    return None, None


def main():
    if sys.argv[1:] and sys.argv[1] == 'status':
        for r in read_results():
            print(f'{"KEEP " if r.get("kept") else "RVT  "} {r["tag"]:<22} '
                  f'pose mAP50={r.get("pose_map50")} ({r.get("kernel")})')
        s, b = best_so_far()
        print(f'\nBEST: {s} by {b["tag"] if b else "-"}')
        return 0
    if sys.argv[1:] and sys.argv[1] == 'wait':
        rc, out = kaggle('kernels', 'status', BASE_SLUG)
        print(out)
        return 0
    if sys.argv[1:] and sys.argv[1] == 'push':
        tag = sys.argv[2]
        done = {r['tag'] for r in read_results()}
        if tag in done:
            print(f'{tag} sudah terekam — skip push')
            return 0
        rationale, delta = find_proposal(tag)
        assert rationale, f'{tag} tidak ada di PROPOSALS'
        cur_row = best_so_far()[1]
        prev = dict(cur_row['config']) if cur_row else dict(DEFAULTS)
        for k in ('name', 'device', 'winner'):
            prev.pop(k, None)
        # FIX: wariskan SEMUA key dari config best (bukan hanya DEFAULTS+delta)
        cfg = dict(prev)
        cfg.update(delta)
        cfg = {'name': tag, **cfg}
        print(f'config: {json.dumps(cfg)}')
        rc, _ = push_only(tag, rationale, cfg)
        return 0 if rc == 0 else 1
    if sys.argv[1:] and sys.argv[1] == 'record':
        tag = sys.argv[2]
        rationale, _ = find_proposal(tag)
        assert rationale, f'{tag} tidak ada di PROPOSALS'
        slug = open(os.path.join(KEXP, '.last_pushed')).read().strip()
        final = kaggle('kernels', 'status', slug, timeout=60)[1]
        line = (final.strip().splitlines() or [''])[-1]
        cfg = {'name': tag}
        cfg.update({k: v for k, v in dict(DEFAULTS).items()})
        # config sebenarnya diambil dari SUMMARY.json saat record_result
        return 0 if record_result(tag, rationale, cfg, slug, line) else 1
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    done = {r['tag'] for r in read_results()}
    for tag, rationale, delta in PROPOSALS:
        if n <= 0:
            break
        if tag in done:
            continue
        run_one(tag, rationale, delta)
        n -= 1
    s, b = best_so_far()
    print(f'\nSELESAI. BEST pose mAP50 = {s} ({b["tag"] if b else "-"})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
