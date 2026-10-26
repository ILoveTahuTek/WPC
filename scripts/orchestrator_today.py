#!/usr/bin/env python3
"""Orkestrator ratchet — target selesai HARI INI (26 Okt, zona Jakarta).

Konteks: user minta eksperimen selesai hari ini. Antrean diprioritaskan:
  Fase 0: tunggu exp04_imgsz800 (RUNNING) selesai -> record (idempoten)
  Fase 1: exp05_lr_cos -> exp06_kpt_gain -> exp10_epochs60 (push -> tunggu
          -> record per eksperimen, pakai driver CLI yang sudah diuji)
Guard:
  - Tidak mulai push baru setelah DEADLINE_UTC (agar run terakhir pun
    selesai sebelum tengah malam Jakarta).
  - Push gagal (kemungkinan kuota GPU) -> hentikan antrean, lapor.
  - TIMEOUT tunggu kernel -> JANGAN record (bisa masih selesai nanti),
    lanjut antrean berikutnya.
Log: scripts/orchestrator.log + stdout.
"""
import datetime
import os
import subprocess
import sys
import time

sys.path.insert(0, '/home/z/my-project/WPC/scripts')
if not os.environ.get('KAGGLE_API_TOKEN'):
    raise SystemExit('[FATAL] set env KAGGLE_API_TOKEN (token lama sudah di-revoke)')
import kaggle_ratchet_driver as drv  # noqa: E402

DRIVER = '/usr/bin/python3 /home/z/my-project/WPC/scripts/kaggle_ratchet_driver.py'
LOG = '/home/z/my-project/scripts/orchestrator.log'
LASTPUSHED = '/home/z/my-project/kaggle_exp/.last_pushed'
QUEUE = ['exp05_lr_cos', 'exp06_kpt_gain', 'exp10_epochs60',
         'exp06b_kpt_gain']
# (exp06b: fix delta exp06 — 'kpt' bukan arg valid ultralytics 8.4.188,
#  yang benar 'kobj'; diantre setelah exp10 agar tidak mengganggu jadwal)
# Jangan mulai push baru lewat sini: 10:30 UTC = 17:30 WIB; run terburuk
# (imgsz800 + 60 epoch ~ 6 jam) selesai ~23:30 WIB — masih hari ini.
DEADLINE_UTC = datetime.datetime(2026, 10, 26, 10, 30, tzinfo=datetime.timezone.utc)
MAX_WAIT = {  # detik per kernel (estimasi durasi + buffer)
    'exp04_imgsz800': 5 * 3600,
    'exp05_lr_cos': 4 * 3600,
    'exp06_kpt_gain': 4 * 3600,
    'exp10_epochs60': 7 * 3600,
}
POLL_S = 240


def log(msg):
    ts = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
    line = f'[{ts} UTC] {msg}'
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')


def wait_terminal(slug, max_s):
    """Poll sampai status terminal: COMPLETE / ERROR / CANCEL_*.
    (CANCEL_ACKNOWLEDGED mengandung 'ACKNOWLEDG' — cek CANCEL duluan.)"""
    t0 = time.time()
    while time.time() - t0 < max_s:
        try:
            rc, out = drv.kaggle('kernels', 'status', slug, timeout=60)
        except Exception as e:
            log(f'  poll exception ({type(e).__name__}) — retry')
            time.sleep(60)
            continue
        line = (out.strip().splitlines() or [''])[-1]
        if any(x in line for x in ('COMPLETE', 'ERROR', 'CANCEL')):
            return line
        time.sleep(POLL_S)
    return 'TIMEOUT'


def run_driver(arg, timeout_s):
    cmd = f'{DRIVER} {arg}'
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout_s)
        out = ((r.stdout or '') + (r.stderr or '')).strip()
        rc = r.returncode
    except subprocess.TimeoutExpired:
        out, rc = 'SUBPROCESS TIMEOUT', -9
    log(f'$ {arg}\n    rc={rc} | {out[-600:]}')
    return rc, out


def main():
    log('=== ORKESTRATOR MULAI (target selesai hari ini, Jakarta) ===')

    # ---- Fase -1: pulihkan kernel in-flight (restart-safe, anti push ganda) ----
    # Jika .last_pushed menunjuk eksperimen yang belum terekam, tunggu
    # kernelnya selesai lalu record — jangan push ulang eksperimen yang
    # sebenarnya sudah jalan di Kaggle.
    try:
        last = open(LASTPUSHED).read().strip()
    except FileNotFoundError:
        last = ''
    if last:
        tail = last.split('/', 1)[1]
        if tail.startswith('sibi-'):
            tag0 = tail[len('sibi-'):].replace('-', '_')
            if tag0 not in {r['tag'] for r in drv.read_results()}:
                log(f'recover in-flight {tag0}: tunggu {last} selesai')
                st = wait_terminal(last, MAX_WAIT.get(tag0, 4 * 3600))
                log(f'recover in-flight {tag0}: {st}')
                if st != 'TIMEOUT':
                    run_driver(f'record {tag0}', 3600)

    # ---- Fase 0: exp04_imgsz800 (sedang RUNNING) ----
    if 'exp04_imgsz800' in {r['tag'] for r in drv.read_results()}:
        log('exp04_imgsz800 sudah terekam — skip fase 0')
    else:
        st = wait_terminal('rezal69/sibi-exp04-imgsz800',
                           MAX_WAIT['exp04_imgsz800'])
        log(f'exp04_imgsz800 status akhir: {st}')
        if st == 'TIMEOUT':
            log('exp04 belum selesai saat timeout — TIDAK record (hindari '
                'salah verdict), antrean lanjut saat GPU bebas')
        else:
            # rc=1 berarti REVERT/GAGAL (normal); rc=0 KEEP; -9 kill
            run_driver('record exp04_imgsz800', 3600)

    # ---- Fase 1: antrean prioritas ----
    for tag in QUEUE:
        if tag in {r['tag'] for r in drv.read_results()}:
            log(f'{tag} sudah terekam — skip')
            continue
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        if now_utc >= DEADLINE_UTC:
            log(f'DEADLINE {DEADLINE_UTC:%H:%M UTC} tercapai — {tag} DILEWATI '
                f'agar semua selesai hari ini Jakarta')
            break
        # ANTI PUSH-GANDA: kalau kernel utk tag ini sudah pernah jalan
        # (crash sebelum record), pulihkan — jangan push versi baru.
        slug_guess = 'rezal69/sibi-' + tag.replace('_', '-').lower()
        rc_s, out_s = drv.kaggle('kernels', 'status', slug_guess, timeout=60)
        line_s = (out_s.strip().splitlines() or [''])[-1]
        if rc_s == 0 and any(x in line_s for x in (
                'RUNNING', 'QUEUED', 'ACKNOWLEDG', 'COMPLETE', 'ERROR')) \
                and 'CANCEL' not in line_s:
            log(f'{tag}: kernel sudah ada ({line_s.split()[-1]}) — recover, '
                f'bukan push ulang')
            st = wait_terminal(slug_guess, MAX_WAIT.get(tag, 4 * 3600))
            log(f'{tag} (recover) status akhir: {st}')
            if st != 'TIMEOUT':
                run_driver(f'record {tag}', 3600)
            continue
        rc, _ = run_driver(f'push {tag}', 16200)
        if rc != 0:
            log(f'PUSH {tag} GAGAL — hentikan antrean (cek kuota/status).')
            break
        slug = open(LASTPUSHED).read().strip()
        st = wait_terminal(slug, MAX_WAIT.get(tag, 4 * 3600))
        log(f'{tag} status akhir: {st} ({slug})')
        if st == 'TIMEOUT':
            log(f'{tag} belum selesai saat timeout — TIDAK record; lanjut.')
            continue
        run_driver(f'record {tag}', 3600)

    # ---- Fase 2: finalisasi (unduh artefak + README + push git) ----
    fin = '/home/z/my-project/scripts/finalize_chain.py'
    if os.path.exists(fin):
        log('menjalankan finalizer: unduh artefak + README + push git...')
        try:
            r = subprocess.run(['/usr/bin/python3', fin], capture_output=True,
                               text=True, timeout=3 * 3600)
            out = ((r.stdout or '') + (r.stderr or '')).strip()
            log(f'finalizer rc={r.returncode} | {out[-500:]}')
        except subprocess.TimeoutExpired:
            log('finalizer TIMEOUT 3 jam — jalankan manual finalize_chain.py')
    else:
        log('finalize_chain.py tidak ditemukan — jalankan manual nanti')

    # ---- Ringkasan ----
    log('=== RINGKASAN RATCHET ===')
    for r in drv.read_results():
        log(f'  {"KEEP" if r.get("kept") else "RVT "} {r["tag"]:<22} '
            f'pose mAP50={r.get("pose_map50")}')
    s, b = drv.best_so_far()
    log(f'BEST: {s} ({b["tag"] if b else "-"})')
    log('=== ORKESTRATOR SELESAI ===')


if __name__ == '__main__':
    main()
