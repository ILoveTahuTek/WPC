# SPEC — Ratchet Autoresearch SIBI di Kaggle T4x2 (single-notebook)

Label triage: `ready-for-agent`

## Problem Statement

Pelatih (user) kehilangan lingkungan pelatihan lamanya ketika akun sandbox GPU pribadi kena restricted secara permanen, padahal pipeline retraining model YOLO26-pose untuk pengenalan bahasa isyarat Indonesia (SIBI, 49 kelas) baru mencapai baseline di environment lama. Lingkungan pengganti (Kaggle) punya kendala ketat: kuota GPU mingguan terbatas dan hanya satu sesi notebook GPU yang boleh berjalan. Tanpa disiplin operasional, mudah terjadi dua notebook berjalan bersamaan (memboros kuota atau saling menendang), artefak model hilang saat run ter-cancel, dan hasil eksperimen tidak terlacak sehingga keputusan KEEP/REVERT tidak bisa diaudit.

## Solution

Pindahkan seluruh siklus eksperimen ke kernel Kaggle T4x2 dengan pola ratchet: satu kernel baseline (konversi dataset + pelatihan yolo26m-pose dengan rantai fallback OOM ke yolo26s-pose), lalu satu kernel per eksperimen yang me-mount output baseline sehingga tidak ada konversi ulang. Driver lokal berbasis API bertugas push kernel (dengan guard yang menjamin tidak ada notebook lain berjalan), menunggu secara server-side, menarik hasil per-file (hemat disk), lalu memutuskan KEEP/REVERT berdasar pose mAP50 dan mencatat semuanya ke repo. Repo menjadi sumber kebenaran: konfigurasi terbaik, hasil per eksperimen, journal keputusan, dan bobot model juara.

## User Stories

1. Sebagai pelatih, saya ingin pelatihan berjalan di Kaggle T4x2 tanpa bergantung pada sandbox lama yang restricted, sehingga retraining tetap bisa dilanjutkan.
2. Sebagai pelatih, saya ingin model utama memakai yolo26m-pose dengan fallback otomatis ke yolo26s-pose saat OOM, sehingga run tidak pernah gagal total hanya karena memori.
3. Sebagai pelatih, saya ingin tidak pernah ada dua notebook berjalan bersamaan, sehingga kuota GPU tidak terbuang dan tidak ada run yang saling menendang.
4. Sebagai pelatih, saya ingin guard otomatis menolak push kernel baru selama masih ada notebook RUNNING/QUEUED, sehingga aturan satu-notebook dijamin sistem, bukan disiplin manual.
5. Sebagai pelatih, saya ingin dataset hasil konversi di-mount dari output baseline, sehingga setiap eksperimen tidak mengulang konversi ±25 menit.
6. Sebagai pelatih, saya ingin setiap eksperimen memakai konfigurasi baseline + satu delta saja, sehingga peningkatan/penurunan metrik bisa diatribusikan ke perubahan itu.
7. Sebagai pelatih, saya ingin verdict KEEP/REVERT otomatis dengan ambang toleransi kecil, sehingga konfigurasi terbaik selalu maju (ratchet) tanpa bias manual.
8. Sebagai pelatih, saya ingin hasil (pose mAP50, box mAP50, winner, durasi, GPU) tersimpan sebagai catatan terstruktur, sehingga saya bisa membandingkan eksperimen kapan pun.
9. Sebagai pelatih, saya ingin journal keputusan berbahasa Indonesia di-commit ke repo, sehingga jejak audit ratchet terbaca dari mana saja.
10. Sebagai pelatih, saya ingin bobot model juara tersimpan di repo, sehingga hilangnya satu run tidak menghilangkan model terbaik.
11. Sebagai pelatih, saya ingin penarikan output berjalan per-file, sehingga disk lokal tidak habis oleh dataset besar yang sebenarnya tidak perlu diunduh.
12. Sebagai pelatih, saya ingin langkah-langkah driver bersifat idempoten, sehingga crash atau restart sesi tidak menghasilkan catatan dobel atau push ganda.
13. Sebagai pelatih, saya ingin status kernel bisa dicek kapan pun lewat satu perintah, sehingga saya tidak perlu membuka browser Kaggle.
14. Sebagai pelatih, saya ingin kerusakan eksternal (run di-cancel tanpa output) mudah dipulihkan dengan re-push script yang sama, sehingga insiden tidak mematikan progres.
15. Sebagai pelatih, saya ingin rantai fallback tercatat di ringkasan hasil (attempt mana yang menang), sehingga saya tahu apakah m-pose benar-benar jalan atau turun ke s-pose.
16. Sebagai pelatih, saya ingin dataset tetap deterministik (dedup md5, split tetap, seed tetap), sehingga perbandingan antar-eksperimen adil dan valid.
17. Sebagai pelatih, saya ingin eksperimen berhenti dengan aman saat kuota menipis, sehingga sisa kuota bisa dipakai untuk eksperimen berikutnya secara sadar.
18. Sebagai pelatih, saya ingin pengingat untuk mencabut token yang pernah terpapar, sehingga kredensial tidak bocor setelah pekerjaan selesai.

## Implementation Decisions

- Eksperimen dieksekusi sebagai kernel Kaggle privat bertipe script dengan GPU T4 dan internet aktif; evaluator = pelatihan sungguhan, bukan metrik proxy.
- Guard satu-notebook: sebelum push apa pun, cek status kernel baseline dan kernel eksperimen terakhir (state file), blokir sampai tidak ada RUNNING/QUEUED.
- Rantai fallback dalam satu kernel: m-pose batch-16 DDP → s-pose batch-16 DDP → m-pose batch-8 satu GPU → s-pose batch-8 satu GPU; attempt pertama yang sukses menjadi winner, dengan deteksi OOM dari log.
- Penamaan run deterministik (nama experiment + skala + batch) sehingga path best.pt bisa diprediksi — kompensasi bug DDP ultralytics yang mengembalikan dict tanpa save_dir.
- Kernel eksperimen me-mount output kernel baseline sebagai sumber dataset + trainer + bobot awal (hand-kp baseline); tidak ada konversi ulang di eksperimen.
- Verdict ratchet: KEEP hanya jika pose mAP50 baru > best sebelumnya + 0.002; config terbaik disimpan sebagai YAML; hasil/journal di-commit otomatis.
- Config eksperimen diturunkan dari config best-so-far + satu delta dari queue proposal (augmentasi, mosaic, imgsz, lr, gain keypoint, mixup, budget epoch).
- Penarikan output memakai endpoint per-file SDK (list files + download by path) dengan fallback CLI; dataset konversi tidak pernah diunduh lokal.
- Driver menyimpan slug kernel terakhir yang di-push agar guard bisa mengecek run yang belum selesai.
- Baseline dicatat sebagai baris pertama results (kept=true) dengan config dari ringkasan run, bukan dari asumsi.

## Testing Decisions

- Tes hanya menguji perilaku luar: status API benar-benar RUNNING/berakhir, SUMMARY.json berisi pose_map50 yang bisa di-parse, guard menolak saat ada run aktif, record idempoten pada tag yang sudah terekam.
- Smoke test pelatihan 1–2 epoch per template kernel sebelum run penuh (prior art: smoke test era molab yang memvalidasi parse metrik POSE_MAP50/BOX_MAP50).
- Guard diuji langsung terhadap API saat baseline berjalan (harus mendeteksi RUNNING) — sudah dilakukan sesi ini.
- Dataset tidak diuji ulang per eksperimen: protokol konversi v2 (dedup md5, leak-guard dHash, split tetap) sudah divalidasi dan dibekukan di dokumen dataset; eksperimen hanya mengubah hyperparameter.
- Ketika muncul kegagalan baru (mis. cancel eksternal), reproduksi cukup dari status + daftar file output (0 file = cancel saat run, bukan script error).

## Out of Scope

- Aktivasi GEPA (arm pencarian hyperparameter sudah disiapkan dan tervalidasi, tapi tidak dijalankan dalam lingkup ini).
- Perubahan protokol konversi dataset v2 (dedup, split, leak-guard) — dibekukan agar perbandingan valid.
- Deployment/inferensi model, aplikasi web, atau UI pemantauan.
- Eksperimen arsitektur di luar yolo26m/s-pose (mis. model lain, pretraining sendiri).
- Pembelian kuota atau penggunaan accelerator berbayar.

## Further Notes

- Baseline pembanding lintas-environment: pose mAP50 0.8338 dari era sandbox lama (dataset deterministik + seed sama), jadi angka Kaggle langsung sebanding.
- Kuota GPU ±28 jam (refresh akhir bulan) — ±70 menit per eksperimen penuh; prioritaskan queue proposal sesuai kuota.
- Insiden cancel eksternal pada run sebelumnya (tanpa output) sudah dipulihkan dengan re-push; pola ini adalah pemulihan baku.
- Kredensial pernah terpapar di percakapan — revoke token Kaggle dan GitHub setelah semua pekerjaan selesai.
