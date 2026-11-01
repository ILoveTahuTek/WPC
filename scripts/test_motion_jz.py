#!/usr/bin/env python3
"""Uji pengenal huruf gerak J/Z + filter huruf statis (tanpa torch/cv2).

Memuat MotionJZ, static_letters, dan map_label dari inference_sibi.py via
importlib — modul berat (torch/ultralytics/cv2) tidak perlu terpasang.
Jalankan: python3 scripts/test_motion_jz.py
"""
import importlib.util
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    'inference_sibi', os.path.join(HERE, 'inference_sibi.py'))
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

MotionJZ = mod.MotionJZ
static_letters = mod.static_letters
map_label = mod.map_label

DT = 0.025          # ~40 titik/detik, mendekati laju stream
HAND = 200.0        # diagonal bbox tangan simulasi (piksel)
Z_TITIK = [(0.0, 0.0), (200.0, 0.0), (0.0, 100.0), (200.0, 100.0)]
Z_MIRROR = [(200.0, 0.0), (0.0, 0.0), (200.0, 100.0), (0.0, 100.0)]
J_KIRI = [(0.0, 0.0), (0.0, 200.0), (-80.0, 200.0)]
J_KANAN = [(0.0, 0.0), (0.0, 200.0), (80.0, 200.0)]


def poliline(titik, total=40, dur=1.0, noise=2.0, rnd=None):
    """total titik berjarak merata di sepanjang poliline + derau kecil."""
    ruas = [math.dist(titik[i], titik[i + 1]) for i in range(len(titik) - 1)]
    L = sum(ruas)
    dt = dur / (total - 1)
    out = []
    for k in range(total):
        d = L * k / (total - 1)
        for i, ln in enumerate(ruas):
            if d <= ln or i == len(ruas) - 1:
                break
            d -= ln
        u = d / ln if ln > 0 else 1.0
        x0, y0 = titik[i]
        x1, y1 = titik[i + 1]
        out.append((k * dt,
                    x0 + (x1 - x0) * u + rnd.uniform(-noise, noise),
                    y0 + (y1 - y0) * u + rnd.uniform(-noise, noise)))
    return out


def diam(pusat, t0, durasi, rnd, noise=1.0, dt=DT):
    """Titik nyaris diam (jitter kecil) selama `durasi` detik sejak t0."""
    n = int(round(durasi / dt))
    return [(t0 + (i + 1) * dt,
             pusat[0] + rnd.uniform(-noise, noise),
             pusat[1] + rnd.uniform(-noise, noise)) for i in range(n)]


def jalankan(m, pts, hand=HAND):
    """Suapi mesin state; kembalikan daftar (t, huruf) yang berhasil diucap."""
    out = []
    for t, x, y in pts:
        hasil = m.update(t, (x, y), hand)
        if hasil:
            out.append((t, hasil))
    return out


def uji_a():
    # a. Z kanonis (kiri-atas -> kanan-atas -> diagonal turun -> kanan-bawah)
    rnd = random.Random(11)
    m = MotionJZ()
    goresan = poliline(Z_TITIK, rnd=rnd)
    api = jalankan(m, goresan)
    assert not api, 'Z belum selesai digambar tidak boleh terbaca'
    api += jalankan(m, diam(goresan[-1][1:], goresan[-1][0], 0.9, rnd))
    assert [h for _, h in api] == ['Z'], 'Z kanan terbaca'


def uji_b():
    # b. Z cermin (mulai kanan-atas ke kiri) tetap terbaca Z
    rnd = random.Random(12)
    m = MotionJZ()
    goresan = poliline(Z_MIRROR, rnd=rnd)
    api = jalankan(m, goresan)
    api += jalankan(m, diam(goresan[-1][1:], goresan[-1][0], 0.9, rnd))
    assert [h for _, h in api] == ['Z'], 'Z cermin (kiri) terbaca'


def uji_c():
    # c. J: turun tegak lalu kait mendatar, kiri maupun kanan
    for seed, titik in ((21, J_KIRI), (22, J_KANAN)):
        rnd = random.Random(seed)
        m = MotionJZ()
        goresan = poliline(titik, rnd=rnd)
        api = jalankan(m, goresan)
        api += jalankan(m, diam(goresan[-1][1:], goresan[-1][0], 0.9, rnd))
        assert [h for _, h in api] == ['J'], 'J dengan kait terbaca'


def uji_d():
    # d. tahan statis: jitter kecil, lintasan < 0.5 x hand -> tak pernah tembus
    rnd = random.Random(31)
    m = MotionJZ()
    pts = [(i / 30.0, 400.0 + rnd.uniform(-1.0, 1.0),
            300.0 + rnd.uniform(-1.0, 1.0)) for i in range(91)]
    assert not jalankan(m, pts), 'tahan statis tidak boleh terbaca sebagai huruf'


def uji_e():
    # e. random walk 3 s: lintasan panjang tapi tak berbentuk J/Z
    rnd = random.Random(41)
    m = MotionJZ()
    x, y = 500.0, 300.0
    pts = []
    for i in range(91):
        sudut = rnd.uniform(0.0, 2.0 * math.pi)
        langkah = rnd.uniform(6.0, 14.0)
        x += math.cos(sudut) * langkah
        y += math.sin(sudut) * langkah
        pts.append((i / 30.0, x, y))
    assert not jalankan(m, pts), 'gerakan acak tak berbentuk tidak boleh terbaca J/Z'


def uji_f():
    # f. filter huruf statis + pemetaan label
    letters = static_letters({'A', 'Bodoh', 'Satu', 'Z', 'J'})
    assert letters == frozenset({'A'}), 'hanya huruf tunggal non-J/Z yang aktif'
    assert map_label('Bodoh', letters) == '-', 'kelas kata dipetakan ke -'
    assert map_label('A', letters) == 'A', 'huruf statis dipetakan ke dirinya'
    assert map_label('Z', letters) == '-', 'Z bukan huruf statis (Z digambar)'


def uji_g():
    # g. refractory: setelah Z diucap, gerak lanjutan tak mengucap lagi
    #    sampai tangan hilang sekali; lalu Z bisa terbaca kembali.
    rnd = random.Random(51)
    m = MotionJZ()
    goresan = poliline(Z_TITIK, rnd=rnd)
    api = jalankan(m, goresan)
    api += jalankan(m, diam(goresan[-1][1:], goresan[-1][0], 0.7, rnd))
    assert [h for _, h in api] == ['Z'], 'Z pertama terbaca'
    t_fire = api[0][0]
    # gerak lanjutan selama refractory: Z kedua digambar cepat + diam singkat
    z2 = [(t + t_fire + 0.2, x, y)
          for t, x, y in poliline(Z_TITIK, dur=0.6, rnd=rnd)]
    api2 = jalankan(m, z2)
    api2 += jalankan(m, diam((z2[-1][1], z2[-1][2]), z2[-1][0], 0.25, rnd))
    assert not api2, 'refractory: belum boleh mengucap sebelum tangan hilang'
    # tangan hilang > 0.3 s -> mesin reset
    for i in range(11):
        t = t_fire + 1.1 + i * 0.05
        assert m.update(t, None, 0.0) is None, 'tanpa tangan tidak mengucap'
    # gambar Z lagi -> terbaca lagi
    z3 = [(t + t_fire + 2.0, x, y) for t, x, y in poliline(Z_TITIK, rnd=rnd)]
    api3 = jalankan(m, z3)
    api3 += jalankan(m, diam((200.0, 100.0), t_fire + 3.0, 0.9, rnd))
    assert [h for _, h in api3] == ['Z'], 'Z terbaca lagi setelah tangan hilang'


KASUS = [
    ('a', uji_a, 'Z kanonis + diam 0.9 s -> terbaca'),
    ('b', uji_b, 'Z cermin -> terbaca'),
    ('c', uji_c, 'J kait kiri & kanan -> terbaca'),
    ('d', uji_d, 'tahan statis -> tidak terbaca'),
    ('e', uji_e, 'random walk 3 s -> tidak J/Z'),
    ('f', uji_f, 'static_letters & map_label'),
    ('g', uji_g, 'refractory pasca-ucapan & pulih setelah tangan hilang'),
]


def main():
    gagal = 0
    for kode, fn, desc in KASUS:
        try:
            fn()
        except AssertionError as e:
            print(f'[GAGAL] kasus {kode}: {e}')
            gagal += 1
        else:
            print(f'[PASS] kasus {kode}: {desc}')
    if gagal:
        sys.exit(1)
    print('SEMUA TES LULUS')


if __name__ == '__main__':
    main()
