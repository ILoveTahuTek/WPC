# Pengenalan Isyarat SIBI

Sistem yang mengenali isyarat SIBI (huruf, angka, kata) dari kamera lalu menyuarakannya.

## Language

### Pengenalan

**Isyarat**:
Satu bentuk tangan SIBI yang dikenali sebagai salah satu dari 49 kelas (huruf, angka, atau kata).
_Avoid_: gesture, pose, kelas (untuk makna isyarat)

**Label stabil**:
Isyarat yang paling sering muncul pada jendela frame terakhir; `-` bila tangan tidak terdeteksi.
_Avoid_: label final, prediksi

### Suara

**Tahan**:
Lama minimal label stabil harus tetap sama sebelum isyarat diucapkan.
_Avoid_: cooldown, dwell, delay

**Ucapan**:
Suara untuk satu isyarat yang lolos tahan; isyarat yang sama tidak diucapkan lagi sebelum label stabil berganti atau menjadi `-`.
_Avoid_: output, spam, kalimat

**Prompt suara**:
Rekaman pendek seorang penutur yang menentukan warna suara ucapan.
_Avoid_: voice, model bawaan, suara bawaan
