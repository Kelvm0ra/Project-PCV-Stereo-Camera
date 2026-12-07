# Pengukuran subjek dan objek dengan stereo camera

Program menggunakan OpenCV dan NumPy. Pola pada foto adalah **9 x 6 sudut
internal** (10 x 7 kotak). Ukuran kotak yang dimasukkan adalah **2,5 cm**.

## 1. Pasang dependensi

```powershell
python -m pip install -r requirements.txt
```

## 2. Ambil pasangan gambar kalibrasi

Hubungkan kedua kamera, lalu jalankan:

```powershell
python stereo_measure.py capture-calibration --left-camera 0 --right-camera 1
```

Tekan `C` untuk menyimpan pasangan frame dari kedua kamera hampir bersamaan,
dan `Q` untuk selesai. Tahan papan sejenak saat menekan `C`, lalu gerakkan papan
ke berbagai jarak dan sudut. Pastikan papan terlihat utuh, tajam, dan tidak
melengkung. Ambil setidaknya 15-25 pasangan yang bervariasi. Jika indeks atau
resolusi kamera berbeda, ubah argumennya.
Resolusi kamera untuk kalibrasi harus sama dengan resolusi tiap sisi video ukur.

## 3. Kalibrasi dan rectification

```powershell
python stereo_measure.py calibrate --pairs calibration_pairs --square-cm 2.5
```

Program menampilkan parameter intrinsik, distorsi, rotasi, translasi, baseline,
dan RMS reproyeksi; hasil disimpan di `calibration.npz`. Gambar
`rectification_check.png` menunjukkan pasangan rectified dengan garis horizontal
untuk memeriksa kesejajaran epipolar.

## 4. Rekam video stereo

Gunakan indeks kamera dan resolusi yang sama seperti saat kalibrasi. Contoh
berikut memakai indeks 1 dan 2 untuk dua kamera eksternal:

```powershell
python stereo_measure.py record --left-camera 2 --right-camera 1 `
  --width 1920 --height 1080 --fps 30 --output stereo_video.mp4
```

Tekan `R` pada jendela preview untuk mulai merekam dan `Q` untuk berhenti.
Tekan `Q` sebelum `R` untuk keluar tanpa merekam. Pastikan kamera tidak
dipindahkan setelah kalibrasi.

## 5. Ukur video

Video input harus **satu file side-by-side**: gambar kiri di bagian kiri frame,
gambar kanan di bagian kanan frame, tersinkron, dengan ukuran frame total dua
kali lebar citra kalibrasi. Jalankan:

```powershell
python stereo_measure.py measure --video stereo_video.mp4
```

Tekan `M` pada frame yang ingin diukur. Pada preview kecil, klik lima titik
secara berurutan: puncak kepala, telapak kaki, pojok objek, ujung lebar objek,
lalu ujung tinggi objek. Tekan `Enter` untuk menghitung; `U` membatalkan titik
terakhir, `R` mengulang pilihan, dan `Q` membatalkan frame. Pengukuran memakai
jarak 3D antara titik-titik berdasarkan depth disparity, bukan ukuran kotak ROI.
Tekan `Q` di jendela utama untuk berhenti. Hasil dicatat di `measurements.csv`.

## 6. Evaluasi terhadap ukuran manual

Ukur tinggi badan dan dua sisi objek yang terlihat secara manual, lalu jalankan:

```powershell
python stereo_measure.py evaluate --csv measurements.csv `
  --subject-height-cm 170 --object-width-cm 12 --object-height-cm 8
```

Ganti contoh angka dengan ukuran sebenarnya. Evaluasi menghitung rata-rata
pengukuran dari semua frame di CSV, error absolut (cm), dan error relatif (%).

## Catatan evaluasi dan batasan

Rumus jarak yang digunakan adalah `Z = f x B / d`, dengan focal length `f`,
baseline `B`, dan disparity `d`. Depth di setiap titik diambil dari median
disparity lokal yang konsisten, lalu ukuran dihitung sebagai jarak 3D antar
titik. Pilih titik tepat di batas fisik subjek/objek pada permukaan bertekstur
agar stereo matching menghasilkan disparity valid. Bandingkan hasil dengan
ukuran manual dan laporkan error.

Satu pasangan kamera mengukur koordinat/depth dari permukaan yang terlihat;
ukuran sisi objek yang tertutup atau mengarah ke arah kamera tidak dapat
dipastikan dari bounding box 2-D saja. Hasilnya merupakan estimasi, bukan
pemodelan 3-D penuh. Agar objek berpindah saat video, pilih ROI lagi pada setiap
frame yang ingin dicatat.
