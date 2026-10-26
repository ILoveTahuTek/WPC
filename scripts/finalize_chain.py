#!/usr/bin/env python3
"""Finalisasi rantai ratchet SIBI — dipanggil setelah antrean eksperimen selesai.

Tugas (semua idempoten):
  1. Unduh artefak lengkap tiap eksperimen dari output kernel Kaggle ke
     WPC/experiments/kaggle/<tag>/ (runs/eval: kurva PR/F1, confusion matrix,
     val batch; runs_v2: args.yaml, results.csv, train batch, weights/best.pt,
     log, SUMMARY, config) — TANPA last.pt & duplikat root best (hemat repo;
     tetap tersedia di output Kaggle).
  2. exp00 baseline: tarik kurva val via nama terderivasi (listing kernel
     baseline memuat 7rb+ file dataset -> risiko 429).
  3. Salin best.pt JUARA ke WPC/weights/yolo26m_pose_sibi_<tag>_best.pt
     + tulis weights/CHAMPION.txt + MANIFEST sha256.
  4. Generate README.md lengkap (skorboard final + cara inferensi +
     cara reproduce + catatan insiden).
  5. Commit + push per eksperimen, lalu commit final (README/dokumen).
  6. Salin skrip operasional (finalizer, orkestrator) ke WPC/scripts/.

Pemakaian: /usr/bin/python3 finalize_chain.py [--force-tag <tag>]
"""
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, '/home/z/my-project/WPC/scripts')
if not os.environ.get('KAGGLE_API_TOKEN'):
    raise SystemExit('[FATAL] set env KAGGLE_API_TOKEN (token lama sudah di-revoke)')
import kaggle_ratchet_driver as drv  # noqa: E402

WPC = '/home/z/my-project/WPC'
EXPK = f'{WPC}/experiments/kaggle'
WEIGHTS = f'{WPC}/weights'
LOGF = '/home/z/my-project/scripts/finalize.log'
BASE_SLUG = 'rezal69/sibi-yolo26-pose-t4x2'
MAX_BYTES = 120 * 1024 * 1024  # penjaga: blok GitHub 100MB/file
FORCE_TAG = None
if '--force-tag' in sys.argv:
    FORCE_TAG = sys.argv[sys.argv.index('--force-tag') + 1]

_client = None


def log(msg):
    ts = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
    line = f'[{ts} UTC] {msg}'
    print(line, flush=True)
    with open(LOGF, 'a') as f:
        f.write(line + '\n')


def client():
    global _client
    if _client is None:
        from kagglesdk.kaggle_http_client import KaggleHttpClient
        from kagglesdk.kernels.services.kernels_api_service import (
            KernelsApiClient)
        _client = KernelsApiClient(KaggleHttpClient(
            api_token=os.environ['KAGGLE_API_TOKEN']))
    return _client


def list_output(slug):
    """{file_name: url} dari output kernel. Toleran error -> dict kosong."""
    from kagglesdk.kernels.services.kernels_api_service import (
        ApiListKernelSessionOutputRequest)
    out, token, owner, kslug = {}, None, *slug.split('/')
    while True:
        try:
            req = ApiListKernelSessionOutputRequest()
            req.user_name, req.kernel_slug = owner, kslug
            req.page_size, req.page_token = 200, token
            r = client().list_kernel_session_output(req)
            for f in (r.files or []):
                out[f.file_name] = f.url
            token = r.next_page_token or None
            if not token:
                return out
        except Exception as e:
            log(f'  list_output {slug} gagal: {type(e).__name__}: {e}')
            return out


def fetch_url(url, dest, retries=3):
    """Unduh file dari signed URL -> dest. Return ukuran byte atau None.
    Tulis ke .part dulu baru rename — file parsial tak pernah dianggap selesai."""
    import requests
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=(30, 900)) as r:
                r.raise_for_status()
                cl = int(r.headers.get('content-length') or 0)
                if cl > MAX_BYTES:
                    log(f'  SKIP {os.path.basename(dest)} ({cl/1e6:.0f} MB > '
                        f'{MAX_BYTES/1e6:.0f} MB batas GitHub)')
                    return None
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                n = 0
                with open(dest + '.part', 'wb') as f:
                    for ch in r.iter_content(1 << 20):
                        f.write(ch)
                        n += len(ch)
                os.replace(dest + '.part', dest)
                return n
        except Exception as e:
            log(f'  retry {attempt+1}/{retries} {os.path.basename(dest)}: '
                f'{type(e).__name__}')
            time.sleep(5 * (attempt + 1))
    if os.path.exists(dest + '.part'):
        os.remove(dest + '.part')
    return None


def wanted(fn, winner):
    """Filter file output kernel yang masuk repo."""
    if fn in ('SUMMARY.json', 'data_exp.yaml'):
        return True
    if fn == 'train_sibi_v2.py' or fn.startswith('weights/'):
        return False  # trainer duplikat repo; weights/ = base yolo26n stock
    if fn.startswith('runs/pose/'):
        return True  # hasil eval: kurva + confusion matrix + val batch
    if fn.startswith('runs_v2/'):
        return not fn.endswith('weights/last.pt')  # best.pt ikut, last.pt tidak
    if fn == f'best_{winner}.pt':
        return False  # duplikat runs_v2/<winner>/weights/best.pt
    if fn in (f'cfg_{winner}.yaml', f'train_{winner}.log'):
        return True
    return False


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest()


def git(*cmd):
    return subprocess.run(['git', '-C', WPC, *cmd], capture_output=True,
                          text=True)


def commit_push(msg, paths=None):
    paths = paths or ['-A']
    git('add', *paths)
    git('commit', '-m', msg)
    r = git('push')
    if r.returncode != 0:
        log(f'  PUSH GAGAL: {(r.stderr or r.stdout)[-200:]}')
        for i in range(2):
            time.sleep(20)
            if git('push').returncode == 0:
                return True
        return False
    return True


def fetch_experiment(tag, kernel, winner):
    """Unduh artefak 1 eksperimen. Return True jika ada file baru."""
    if not winner:
        log(f'{tag}: tanpa winner (run gagal?) — coba tarik ringan saja')
        winner = f'{tag}_m_b16'
    dstdir = os.path.join(EXPK, tag)
    marker = os.path.join(dstdir, 'runs_v2', winner, 'weights', 'best.pt')
    done_marker = os.path.join(dstdir, '.artifacts_complete')
    if os.path.exists(done_marker) and tag != FORCE_TAG:
        log(f'{tag}: artefak lengkap (marker) — skip')
        return False
    owner, kslug = kernel.split('/')
    files = list_output(kernel)
    if not files:
        # listing gagal -> JANGAN tulis marker (biar dicoba lagi di run
        # finalizer berikutnya); keluar tanpa mengubah state.
        log(f'{tag}: listing kosong/gagal — coba lagi nanti, tanpa marker')
        return False
    n_new = n_skip = 0
    for fn, url in sorted(files.items()):
        if not wanted(fn, winner):
            n_skip += 1
            continue
        dest = os.path.join(dstdir, fn)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            n_skip += 1
            continue
        if fetch_url(url, dest) is not None:
            n_new += 1
            time.sleep(1.5)
        else:
            log(f'  GAGAL unduh {fn}')
    open(done_marker, 'w').write(datetime.datetime.now().isoformat())
    log(f'{tag}: +{n_new} file baru, {n_skip} dilewati -> {dstdir}')
    if n_new:
        ok = commit_push(f'artifacts: {tag} — output kernel Kaggle '
                        f'(runs/eval/weights-best)', [f'experiments/kaggle/{tag}'])
        if not ok:
            log(f'{tag}: commit/push gagal — lanjut (re-run finalizer nanti)')
    return n_new > 0


def fetch_exp00_curves():
    """Baseline: nama file terderivasi (listing kernel baseline = 7rb+ file)."""
    tag, winner, dstdir = 'exp00', 'm_b16', os.path.join(EXPK, 'exp00')
    if os.path.exists(os.path.join(dstdir, '.artifacts_complete')):
        log('exp00: artefak lengkap (marker) — skip')
        return
    names = [f'runs/pose/{winner}_val/{f}' for f in [
        'BoxF1_curve.png', 'BoxPR_curve.png', 'BoxP_curve.png', 'BoxR_curve.png',
        'PoseF1_curve.png', 'PosePR_curve.png', 'PoseP_curve.png',
        'PoseR_curve.png', 'confusion_matrix.png',
        'confusion_matrix_normalized.png', 'val_batch0_labels.jpg',
        'val_batch0_pred.jpg', 'val_batch1_labels.jpg', 'val_batch1_pred.jpg',
        'val_batch2_labels.jpg', 'val_batch2_pred.jpg']]
    names += [f'runs_v2/{winner}/{f}' for f in [
        'results.png', 'labels.jpg', 'BoxF1_curve.png', 'BoxPR_curve.png',
        'BoxP_curve.png', 'BoxR_curve.png', 'PoseF1_curve.png',
        'PosePR_curve.png', 'PoseP_curve.png', 'PoseR_curve.png',
        'confusion_matrix.png', 'confusion_matrix_normalized.png']]
    names += ['cfg_m_b16.yaml']
    from kagglesdk.kernels.services.kernels_api_service import (
        ApiDownloadKernelOutputRequest)
    n_new = 0
    for fn in names:
        dest = os.path.join(dstdir, fn)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            continue
        try:
            req = ApiDownloadKernelOutputRequest()
            req.owner_slug, req.kernel_slug, req.file_path = (
                *BASE_SLUG.split('/'), fn)
            red = client().download_kernel_output(req)
            url = getattr(red, 'url', None)
            if url and fetch_url(url, dest) is not None:
                n_new += 1
            time.sleep(1.5)
        except Exception as e:
            log(f'  exp00 {fn}: {type(e).__name__} (dilewati)')
    open(os.path.join(dstdir, '.artifacts_complete'), 'w').write('ok')
    log(f'exp00: +{n_new} file kurva/eval')
    if n_new:
        commit_push('artifacts: exp00 baseline — kurva val & eval kernel v4',
                   [f'experiments/kaggle/{tag}'])


def champion_copy(rows):
    """Salin best.pt juara ke weights/ + CHAMPION.txt + MANIFEST."""
    score, champ = drv.best_so_far()
    if not champ:
        log('tidak ada juara — lewati salin bobot')
        return None
    tag, winner = champ['tag'], champ.get('winner')
    if tag == 'exp00_kaggle_m_b16' or not winner:
        src = os.path.join(WEIGHTS, 'yolo26m_pose_sibi_t4x2_m_b16_best.pt')
        canonical = 'yolo26m_pose_sibi_t4x2_m_b16_best.pt'
    else:
        src = os.path.join(EXPK, tag, 'runs_v2', winner, 'weights', 'best.pt')
        canonical = f'yolo26m_pose_sibi_{tag}_best.pt'
    dst = os.path.join(WEIGHTS, canonical)
    if os.path.exists(dst):
        log(f'bobot juara sudah ada: {canonical}')
    elif os.path.exists(src):
        import shutil
        os.makedirs(WEIGHTS, exist_ok=True)
        shutil.copy2(src, dst)
        log(f'bobot juara disalin: {canonical} '
            f'({os.path.getsize(dst)/1e6:.1f} MB)')
    else:
        log(f'SUMBER JUARA TIDAK ADA: {src} — unduh manual dari kernel '
            f'{champ.get("kernel")}')
    open(os.path.join(WEIGHTS, 'CHAMPION.txt'), 'w').write(canonical + '\n')
    # MANIFEST sha256 semua best.pt eksperimen + juara
    manifest = {'juara': {'tag': tag, 'pose_map50': score,
                           'file': canonical}, 'eksperimen': {}}
    for r in rows:
        w = r.get('winner')
        if not w:
            continue
        p = (os.path.join(EXPK, r['tag'], 'runs_v2', w, 'weights', 'best.pt')
             if r['tag'] != 'exp00_kaggle_m_b16' else
             os.path.join(WEIGHTS, 'yolo26m_pose_sibi_t4x2_m_b16_best.pt'))
        manifest['eksperimen'][r['tag']] = {
            'pose_map50': r.get('pose_map50'),
            'best_pt': os.path.basename(p) if os.path.exists(p) else None,
            'sha256': sha256(p) if os.path.exists(p) else None,
            'ukuran_bytes': os.path.getsize(p) if os.path.exists(p) else None,
        }
    open(os.path.join(WEIGHTS, 'MANIFEST.json'), 'w').write(
        json.dumps(manifest, indent=1, ensure_ascii=False))
    log(f'MANIFEST.json ditulis ({len(manifest["eksperimen"])} eksperimen)')
    return champ


def gen_readme(rows, champ):
    score = champ.get('pose_map50') if champ else None
    tag = champ.get('tag') if champ else '-'
    champion_file = open(os.path.join(WEIGHTS, 'CHAMPION.txt')).read().strip()
    baris = []
    for r in rows:
        verdict = 'KEEP' if r.get('kept') else 'REVERT'
        pose = r.get('pose_map50')
        pose_s = f"{pose:.4f}" if pose is not None else 'GAGAL'
        box = r.get('box_map50')
        box_s = f"{box:.4f}" if box is not None else '-'
        dur = r.get('durasi_detik')
        dur_s = f"{dur/60:.0f} mnt" if dur else '-'
        baris.append(f"| {r['tag']} | {r.get('rationale','')} | "
                     f"{pose_s} | {box_s} | {dur_s} | {verdict} | "
                     f"{r.get('kernel','')} |")
    tabel = '\n'.join(baris)
    cfg_best = open(f'{WPC}/configs/current_best_kaggle.yaml').read().strip()
    n_exp = len(rows)
    readme = f"""# SIBI YOLO26-pose — Ratchet Autoresearch (Kaggle T4x2)

Model pengenalan isyarat bahasa isyarat Indonesia (SIBI, satu tangan,
49 kelas) berbasis **YOLO26m-pose** (box + 21 keypoint tangan), dilatih
dan dioptimalkan otomatis lewat pola *ratchet* di Kaggle T4x2.

**Juara saat ini: pose mAP50 = {score} — `{tag}`**
Bobot: [`weights/{champion_file}`](weights/{champion_file})

## Ringkasan

- **Masalah**: akun sandbox GPU pribadi kena restricted permanen di tengah
  pipeline retraining; kuota GPU Kaggle terbatas (maks 1 notebook GPU aktif).
- **Solusi**: siklus eksperimen penuh dipindah ke kernel Kaggle T4x2 dengan
  driver ratchet lokal: guard 1-notebook, konfigurasi baseline + satu delta
  per eksperimen, verdict otomatis KEEP (delta > best + 0.002) / REVERT,
  semua hasil dicatat terstruktur dan di-commit ke repo ini.
- **Hasil**: {n_exp} eksperimen dieksekusi; baseline 0.8445 → juara **{score}**.

## Skorboard Eksperimen

| Eksperimen | Delta | pose mAP50 | box mAP50 | Durasi | Verdict | Kernel |
|---|---|---|---|---|---|---|
{tabel}

Konfigurasi juara (`configs/current_best_kaggle.yaml`):

```yaml
{cfg_best}
```

## Struktur Repo

```
WPC/
├── README.md                 # dokumen ini
├── configs/                   # config baseline & juara
│   └── current_best_kaggle.yaml
├── weights/                   # bobot juara + manifest
│   ├── CHAMPION.txt           # nama file bobot juara aktif
│   ├── MANIFEST.json          # sha256 & ukuran best.pt tiap eksperimen
│   └── yolo26m_pose_sibi_*_best.pt
├── experiments/
│   ├── kaggle/<tag>/          # ARTEFAK LENGKAP per eksperimen:
│   │   ├── SUMMARY.json       #   metrik ringkas
│   │   ├── cfg_<winner>.yaml  #   config training
│   │   ├── train_<winner>.log #   log pelatihan
│   │   ├── data_exp.yaml      #   config dataset (patched)
│   │   ├── runs/pose/<winner>_val/   # EVAL: kurva PR/F1/P/R, confusion
│   │   │   │                          #      matrix, val batch label vs pred
│   │   └── runs_v2/<winner>/          # RUNS: args.yaml, results.csv,
│   │       │                          #      results.png, train batch,
│   │       └── weights/best.pt         #      bobot terbaik eksperimen
│   ├── results_kaggle.jsonl   # catatan terstruktur semua eksperimen
│   └── ratchet_journal.md     # journal keputusan KEEP/REVERT (audit)
├── scripts/
│   ├── inference_sibi.py      # INFERENSI siap pakai (lihat bawah)
│   ├── kaggle_ratchet_driver.py     # driver push/record ratchet
│   ├── kaggle_exp_script_template.py # template kernel eksperimen
│   ├── train_sibi_v2.py       # trainer (dipakai kernel Kaggle)
│   ├── convert_sibi_v2.py     # konversi dataset (dibekukan)
│   ├── finalize_chain.py      # finalizer artefak+README (audit)
│   └── orchestrator_today.py  # orkestrator antrean (audit)
└── docs/
    ├── SPEC_RATCHET_KAGGLE.md # spesifikasi metode ratchet
    ├── DATASET_V2.md          # protokol dataset (dibekukan)
    └── HANDOFF_2026-10-25.md  # serah terima sesi sebelumnya
```

> Catatan: `last.pt` dan salinan `best_<winner>.pt` di root output kernel
> sengaja tidak dimasukkan agar repo tetap ringan; keduanya tetap bisa
> diunduh dari output kernel Kaggle masing-masing.

## Dataset

SIBI v2 — 3 sumber digabung, dedup md5 + leak-guard dHash, split tetap:
**7.210 gambar, 49 kelas** (train/val/test = 6.231/650/329). Protokol
konversi dibekukan di [docs/DATASET_V2.md](docs/DATASET_V2.md) agar
perbandingan antar eksperimen adil. Dataset hasil konversi hidup di output
kernel baseline dan di-mount oleh setiap kernel eksperimen (tanpa
konversi ulang, hemat ±25 menit per eksperimen).

## Metode

Lihat [docs/SPEC_RATCHET_KAGGLE.md](docs/SPEC_RATCHET_KAGGLE.md). Inti:

1. Baseline: yolo26m-pose, 30 epoch, batch 16 DDP 2×T4, seed 42.
2. Rantai fallback anti-OOM dalam 1 kernel: m-pose b16 DDP → s-pose b16
   DDP → m-pose b8 1GPU → s-pose b8 1GPU.
3. Tiap eksperimen = config juara + SATU delta (mosaic, lr, loss-gain,
   epoch budget, ...).
4. KEEP hanya jika pose mAP50 baru > best + 0.002 (EPS); selain itu REVERT
   dan config juara tidak berubah.
5. Semua keputusan tercatat di `experiments/ratchet_journal.md` +
   `experiments/results_kaggle.jsonl` (idempoten, bisa diaudit).

## Cara Inferensi

### Instalasi

```bash
pip install ultralytics opencv-python
```

### Contoh Pemakaian

```bash
# 1 foto (bobot juara otomatis dipilih lewat weights/CHAMPION.txt)
python scripts/inference_sibi.py --source foto.jpg

# folder foto + simpan hasil visual + JSON terstruktur
python scripts/inference_sibi.py --source data/uji/ \\
    --save-dir hasil/ --json hasil/prediksi.json

# video file
python scripts/inference_sibi.py --source isyarat.mp4

# webcam langsung (Ctrl-C berhenti)
python scripts/inference_sibi.py --source 0

# kustomisasi
python scripts/inference_sibi.py --source foto.jpg \\
    --weights weights/{champion_file} --conf 0.4 --imgsz 640 --no-kpt
```

Output:
- gambar/video beranotasi (box + 21 keypoint + label huruf SIBI + skor
  confidence) di `--save-dir`;
- `--json`: daftar deteksi per sumber — kelas, confidence, box `[x1 y1 x2
  y2]`, dan `keypoints_xy` 21 titik — siap dipakai aplikasi downstream
  (mis. penerjemah isyarat real-time).

Deteksi keypoint (bukan hanya box) penting untuk SIBI: banyak huruf dibedakan
bentuk/kedudukan jari, jadi downstream bisa memakai geometri 21 titik
(mis. sudut antar-jari, jarak ujung ke telapak) untuk klasifikasi halus.

## Cara Reproduce

1. **Baseline**: push kernel `kaggle/script.py` (repo `kaggle/`) — konversi
   dataset v2 + pelatihan rantai fallback. Output = dataset + run + bobot.
2. **Eksperimen**: `python scripts/kaggle_ratchet_driver.py push <tag>` —
   kernel eksperimen me-mount output baseline (tanpa konversi ulang), lalu
   `python scripts/kaggle_ratchet_driver.py record <tag>` setelah selesai
   (verdict otomatis KEEP/REVERT + commit).
3. **Antrean**: `python scripts/kaggle_ratchet_driver.py run 3` menjalankan
   3 proposal berikutnya berurutan (guard: maks 1 notebook GPU berjalan).
4. Set token `KAGGLE_API_TOKEN` di lingkungan; **revoke token setelah
   selesai** (token pernah terpapar percakapan).

Aturan operasional: **maksimal 1 notebook GPU** berjalan (guard otomatis
`ensure_gpu_free`), semua perubahan wajib ter-commit ke repo ini (audit),
artefak juara wajib tersimpan di `weights/`.

## Catatan Insiden & Pemulihan (audit)

- *Cancel* eksternal run baseline v3 tanpa output → dipulihkan re-push v4
  (pola pemulihan baku; output 0 file = cancel, bukan script error).
- Bug silsilah config (jalur `record` menulis DEFAULTS tanpa delta pemenang)
  → diperbaiki: config otoritatif kini dari `SUMMARY.json` kernel; warisan
  config membawa SEMUA delta KEEP (insiden exp03 kehilangan mosaic 0.3
  tertangkap sebelum exp05 jalan).
- Container lokal reset beberapa kali → dirancang crash-safe: fase
  push/record diskrit + idempoten, orkestrator bisa dinyalakan ulang tanpa
  push ganda (recover kernel in-flight dari `.last_pushed`).

## Keamanan

Token Kaggle & GitHub pernah terpapar di percakapan — **revoke keduanya**
setelah seluruh pekerjaan selesai (Settings → API token).
"""
    open(f'{WPC}/README.md', 'w').write(readme)
    log(f'README.md digenerate ({len(readme)} karakter, {n_exp} eksperimen)')


def main():
    log('=== FINALIZER MULAI ===')
    rows = drv.read_results()
    log(f'{len(rows)} eksperimen tercatat')
    # 1) artefak per eksperimen
    for r in rows:
        tag = r['tag']
        if tag == 'exp00_kaggle_m_b16':
            continue
        fetch_experiment(tag, r.get('kernel', ''), r.get('winner'))
    # 2) kurva baseline
    fetch_exp00_curves()
    # 3) juara + manifest
    champ = champion_copy(rows)
    # 4) README
    gen_readme(rows, champ)
    # 5) salin skrip operasional utk audit
    import shutil
    for s in ('finalize_chain.py', 'orchestrator_today.py'):
        src = f'/home/z/my-project/scripts/{s}'
        if os.path.exists(src):
            shutil.copy2(src, f'{WPC}/scripts/{s}')
    # 6) commit final
    ok = commit_push('finalisasi ratchet: README lengkap + panduan inferensi '
                     '+ bobot juara + manifest artefak', ['-A'])
    log('commit final ' + ('OK' if ok else 'GAGAL — cek git manual'))
    s, b = drv.best_so_far()
    log(f'=== FINALIZER SELESAI — BEST {s} ({b["tag"] if b else "-"}) ===')


if __name__ == '__main__':
    main()
