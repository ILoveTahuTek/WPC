# Pengenalan Isyarat SIBI

Sistem yang mengenali 26 huruf SIBI dari kamera lalu menyuarakannya: 24 huruf
statis dari pose tangan, plus J dan Z yang digambar kapital dengan telunjuk.

## Language

### Pengenalan

**Isyarat**:
Satu keluaran pengenal: salah satu dari 24 huruf statis, huruf gerak J/Z, atau `-` bila tangan tidak terdeteksi.
_Avoid_: gesture, pose, kelas (untuk makna isyarat)

**Huruf gerak**:
Huruf J dan Z yang diwujudkan dengan menggambar kapitalnya di udara memakai ujung telunjuk; dikenali dari jejak gerakan, diucap setelah diam 0,5 detik.
_Avoid_: gesture dinamis, isyarat bergerak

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
