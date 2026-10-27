#!/usr/bin/env python3
"""Kirim job gambar skema ke Kaggle (GPU T4 x2), tunggu, lalu unduh hasilnya.

  python run_kaggle.py jobs.json -o figures/run1            # push + tunggu + unduh
  python run_kaggle.py jobs.json -o figures/run1 --dry-run  # rakit kernel saja
  python run_kaggle.py jobs.json -o figures/run1 --pull     # unduh ulang hasil

Butuh env KAGGLE_API_TOKEN (token milik user sendiri; tidak pernah ditulis ke file)
dan paket `kaggle` (pip install kaggle).
"""
import argparse
import base64
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
NAME_RE = re.compile(r'^[a-z0-9][a-z0-9_-]{0,63}$')
BUSY = ('RUNNING', 'QUEUED')
DEFAULTS = {'width': 1024, 'height': 768, 'steps': 30}


def kaggle(*args, timeout=300):
    r = subprocess.run([sys.executable, '-m', 'kaggle', *args], capture_output=True,
                       text=True, timeout=timeout)
    return r.returncode, (r.stdout or '') + (r.stderr or '')


def csv_rows(out):
    """Baris data `kernels list -v`; CLI kaggle 2.x menyisipkan baris kosong."""
    return [line for line in out.splitlines() if line.strip()][1:]


def load_spec(path):
    """Validasi spesifikasi job (batas kepercayaan: file ditulis manusia/agent)."""
    spec = json.load(open(path, encoding='utf-8'))
    jobs = spec.get('jobs')
    if not isinstance(jobs, list) or not 1 <= len(jobs) <= 40:
        sys.exit('[ERROR] "jobs" harus list berisi 1-40 job')
    seen = set()
    for i, job in enumerate(jobs):
        for k, v in DEFAULTS.items():
            job.setdefault(k, spec.get(k, v))
        job.setdefault('seed', spec.get('seed', 42) + i)
        name = job.get('name', '')
        if not NAME_RE.match(name) or name in seen:
            sys.exit(f'[ERROR] job {i}: name "{name}" harus unik, huruf kecil/angka/_/-')
        seen.add(name)
        if not isinstance(job.get('prompt'), str) or len(job['prompt'].strip()) < 20:
            sys.exit(f'[ERROR] job {name}: prompt kosong atau terlalu pendek')
        for k in ('width', 'height'):
            if not (isinstance(job[k], int) and 512 <= job[k] <= 2048 and job[k] % 16 == 0):
                sys.exit(f'[ERROR] job {name}: {k} harus kelipatan 16 dalam 512-2048')
        if not (isinstance(job['steps'], int) and 1 <= job['steps'] <= 60):
            sys.exit(f'[ERROR] job {name}: steps harus 1-60')
    return {'jobs': [{k: j[k] for k in ('name', 'prompt', 'width', 'height', 'steps', 'seed')}
                     for j in jobs]}


def build_kernel(spec, kdir, ref):
    os.makedirs(kdir, exist_ok=True)
    src = open(os.path.join(HERE, 'kernel.py'), encoding='utf-8').read()
    assert "'__JOBS_B64__'" in src, 'marker JOBS hilang dari kernel.py'
    b64 = base64.b64encode(json.dumps(spec, ensure_ascii=False).encode()).decode()
    open(os.path.join(kdir, 'script.py'), 'w', encoding='utf-8').write(
        src.replace("'__JOBS_B64__'", f"'{b64}'"))
    json.dump({'id': ref, 'title': ref.split('/')[1], 'code_file': 'script.py',
               'language': 'python', 'kernel_type': 'script', 'is_private': True,
               'enable_gpu': True, 'enable_internet': True,
               'machine_shape': 'NvidiaTeslaT4', 'dataset_sources': [],
               'kernel_sources': [], 'competition_sources': [], 'model_sources': []},
              open(os.path.join(kdir, 'kernel-metadata.json'), 'w'), indent=2)


def username():
    if os.environ.get('KAGGLE_USERNAME'):
        return os.environ['KAGGLE_USERNAME']
    rc, out = kaggle('kernels', 'list', '--mine', '--page-size', '1', '-v')
    rows = csv_rows(out)
    if rc or not rows or '/' not in rows[0]:
        sys.exit('[ERROR] set env KAGGLE_USERNAME (tidak bisa menebak dari kernel milikmu)')
    return rows[0].split('/')[0]


def status(ref):
    return kaggle('kernels', 'status', ref, timeout=60)[1].strip().splitlines()[-1]


def busy_kernel():
    """Aturan user: maksimal satu notebook GPU berjalan per akun."""
    rc, out = kaggle('kernels', 'list', '--mine', '--sort-by', 'dateRun',
                     '--page-size', '5', '-v')
    for row in csv_rows(out):
        ref = row.split(',')[0]
        line = status(ref)
        if any(b in line for b in BUSY):
            return ref, line
    return None, ''


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('jobs', help='file JSON spesifikasi job')
    ap.add_argument('-o', '--out', required=True, help='folder hasil lokal')
    ap.add_argument('--slug', default='kaggle-schematics', help='slug kernel Kaggle')
    ap.add_argument('--dry-run', action='store_true', help='rakit kernel tanpa push')
    ap.add_argument('--pull', action='store_true', help='hanya unduh hasil kernel')
    ap.add_argument('--timeout-min', type=int, default=150)
    args = ap.parse_args()

    spec = load_spec(args.jobs)
    kdir = os.path.join(args.out, 'kernel')
    if args.dry_run:
        build_kernel(spec, kdir, f'USER/{args.slug}')
        print(f'[OK] {len(spec["jobs"])} job valid; kernel dirakit di {kdir}')
        return
    if not os.environ.get('KAGGLE_API_TOKEN'):
        sys.exit('[ERROR] set env KAGGLE_API_TOKEN dengan token Kaggle milikmu')
    ref = f'{username()}/{args.slug}'

    if not args.pull:
        other, line = busy_kernel()
        if other:
            sys.exit(f'[STOP] kernel lain masih berjalan ({other}: {line}); tunggu selesai')
        build_kernel(spec, kdir, ref)
        rc, out = kaggle('kernels', 'push', '-p', kdir, '--accelerator', 'NvidiaTeslaT4')
        print(out.strip().splitlines()[-1] if out.strip() else f'rc={rc}')
        if rc:
            sys.exit('[ERROR] push gagal')
        t0 = time.time()
        while True:
            time.sleep(60)
            line = status(ref)
            print(f'[{(time.time() - t0) / 60:5.1f} mnt] {line}', flush=True)
            if not any(b in line for b in BUSY):
                break
            if time.time() - t0 > args.timeout_min * 60:
                sys.exit(f'[TIMEOUT] kernel masih jalan; nanti: --pull ({ref})')

    rc, out = kaggle('kernels', 'output', ref, '-p', args.out, timeout=1800)
    if rc:
        sys.exit(f'[ERROR] unduh output gagal: {out[-500:]}')
    mpath = os.path.join(args.out, 'schematics', 'manifest.json')
    if not os.path.exists(mpath):
        sys.exit(f'[ERROR] manifest.json tidak ada; cek log kernel di {args.out}')
    m = json.load(open(mpath, encoding='utf-8'))
    print(f'[{m["status"]}] {m["gpus"]} | muat pipeline: {m["load"]}')
    for j in m['jobs']:
        print(f'  {j["name"]}: {j["status"]} cuda:{j["gpu"]} {j["seconds"]} s '
              f'{j.get("file") or j.get("error", "")}')
    if m['status'] != 'DONE':
        sys.exit(f'[GAGAL] kernel berhenti sebelum semua job selesai; baca {args.out}/'
                 f'{args.slug}.log')


if __name__ == '__main__':
    main()
