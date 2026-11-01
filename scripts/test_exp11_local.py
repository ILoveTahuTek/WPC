#!/usr/bin/env python3
"""Uji lokal kernel exp11_huruf24 TANPA GPU: logika filter 49->24 nama,
orientasi confusion matrix, dan renderer PNG berangka."""
import importlib.util
import json
import os
import sys

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'kaggle_exp_huruf24', 'script.py')
OUT = '/tmp/exp11_test'

spec = importlib.util.spec_from_file_location('exp11', KERNEL)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

NAMES49 = ['A', 'B', 'Bodoh', 'C', 'Cinta', 'D', 'Delapan', 'Dua', 'E', 'Empat',
           'Enam', 'F', 'G', 'H', 'I', 'Jahat', 'K', 'Kamu', 'Kasih', 'L', 'Lima',
           'M', 'Maaf', 'Makan', 'Masuk', 'Minum', 'N', 'Nama', 'O', 'P', 'Q', 'R',
           'Rumah', 'S', 'Satu', 'Saya', 'Sembilan', 'T', 'Terima', 'Tidur', 'Tiga',
           'Tolong', 'Tujuh', 'U', 'V', 'W', 'X', 'Y', 'Z']
EXPECT24 = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'O',
            'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y']

idx = m.keep_letters(NAMES49)
got = [NAMES49[i] for i in idx]
assert got == EXPECT24, f'filter salah: {got}'
assert len(idx) == 24 and len(set(idx)) == 24
print(f'OK filter: 24 huruf, urutan asli dipertahankan, tanpa J/Z/kata')

# orientasi: baris=aktual harus terpilih saat jumlah baris == GT
# GT konsisten: tiap instance GT muncul tepat sekali di barisnya
# (TP di diagonal, FN di kolom background, salah-baca di luar diagonal)
import numpy as np
gt = {}
cm = np.zeros((25, 25))
for i in range(24):
    tp, fn = 10 + i, 2
    mis = 4 if i == 3 else 0      # kelas 3 sebagian salah dibaca jadi 7
    cm[i, i] = tp
    cm[i, 24] = fn
    gt[i] = tp + fn + mis
cm[3, 7] = 4                   # D salah dibaca H (sudah dihitung di gt[3])
cm[24, 5] = 3                  # FP background (bukan GT, tidak masuk gt)
out, ev = m.choose_orientation(cm.copy(), 24, gt)
assert ev['orientasi'] == 'baris=aktual', ev
assert abs(out[3, 7] - 4) < 1e-9
out2, ev2 = m.choose_orientation(cm.T.copy(), 24, gt)
assert ev2['orientasi'].startswith('kolom=aktual'), ev2
assert abs(out2[3, 7] - 4) < 1e-9, 'hasil transpos harus sama'
print(f'OK orientasi: {ev} | transpos: {ev2}')

os.makedirs(OUT, exist_ok=True)
labels = EXPECT24 + ['background']
m.render_cm(out, labels, f'{OUT}/cm_counts.png',
            'Uji renderer — Confusion Matrix (jumlah)')
m.render_cm(out, labels, f'{OUT}/cm_norm.png',
            'Uji renderer — Confusion Matrix (recall per kelas)', normalize=True)
for p in (f'{OUT}/cm_counts.png', f'{OUT}/cm_norm.png'):
    sz = os.path.getsize(p)
    assert sz > 50_000, f'{p} terlalu kecil: {sz}'
print('OK renderer:', json.dumps({p: os.path.getsize(p) for p in
                                  (f'{OUT}/cm_counts.png', f'{OUT}/cm_norm.png')}))

# tabel per kelas: struktur kunci harapan
assert list(perc := sorted(gt.keys())) == list(range(24))
print('SEMUA UJI LOKAL LULUS')
sys.exit(0)
