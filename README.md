# YOLOMIN: Aplikasi Klasifikasi Mineral dengan YOLOv8-cls

YOLOMIN adalah aplikasi web berbasis Streamlit yang mengenali jenis mineral dari sebuah foto. Modelnya adalah **YOLOv8-cls** yang dilatih dengan *transfer learning* pada foto tujuh jenis mineral.

Proyek ini dibuat untuk Tugas Besar Deep Learning, Teknik Geofisika, Institut Teknologi Sumatera (ITERA), Kelompok 1.

**Coba langsung (tanpa instalasi):** https://yolomin.streamlit.app

## Mineral yang dikenali

biotite, bornite, chrysocolla, malachite, muscovite, pyrite, dan quartz.

Model hanya dilatih untuk tujuh kelas di atas, sehingga foto mineral lain atau objek non-mineral tidak akan dikenali dengan benar.

## Cara kerja singkat

1. Bobot YOLOv8-cls yang sudah dilatih pada ImageNet dipakai sebagai titik awal (transfer learning).
2. Lapisan klasifikasi akhir disesuaikan menjadi 7 kelas mineral, lalu seluruh model dilatih ulang (fine-tuning) pada foto mineral dengan ukuran input 224 x 224 piksel.
3. Beberapa percobaan dibandingkan, dan model dengan akurasi validation tertinggi dipilih: **YOLOv8s-cls** (percobaan E5).
4. Aplikasi memuat bobot model terpilih dari file `yolov8n_cls_best.pt`, menerima foto yang diunggah pengguna, dan mengeluarkan prediksi jenis mineral. Nama file ini dipertahankan dari tahap awal proyek (saat baseline-nya YOLOv8n) supaya aplikasi tetap berjalan, tetapi isinya adalah model YOLOv8s terpilih.

## Hasil

Data dibagi 70/15/15 secara stratified: 664 gambar train, 142 validation, dan 143 test. Menebak selalu kelas terbanyak (malachite) hanya menghasilkan akurasi 25,2%.

| Percobaan | Akurasi validation | Akurasi test | Macro-F1 test |
|---|---|---|---|
| R1: ResNet18 pretrained (pembanding) | 91,55% | 88,11% | 0,873 |
| E2: YOLOv8n dari nol (tanpa pretraining) | 84,51% | 75,52% | 0,715 |
| E3: YOLOv8n pretrained (baseline) | 92,25% | 86,71% | 0,863 |
| E4: YOLOv8n pretrained, hue tidak digeser | 92,25% | 86,71% | 0,863 |
| **E5: YOLOv8s pretrained (model terpilih)** | **93,66%** | **87,41%** | **0,870** |

- Model pretrained (E3) jauh lebih baik daripada model yang dilatih dari nol (E2), dan waktu latihnya jauh lebih singkat (135 detik dibanding 837 detik).
- Selisih akurasi test antara YOLOv8s, YOLOv8n, dan ResNet18 kecil dan selang kepercayaan 95%-nya saling tumpang tindih, sehingga ketiganya belum bisa dibedakan secara meyakinkan pada 143 gambar test.
- Pada pengulangan dengan tiga seed berbeda, rata-rata akurasi test YOLOv8n pretrained dan ResNet18 sama-sama 88,58%, dengan simpangan baku masing-masing 2,14 dan 0,40 poin persentase.

## Isi repositori

| File | Fungsi |
|---|---|
| `app.py` | Kode aplikasi Streamlit |
| `yolov8n_cls_best.pt` | Bobot model terpilih (YOLOv8s-cls) |
| `requirements.txt` | Daftar library Python yang dibutuhkan |
| `packages.txt` | Paket sistem untuk server Streamlit Cloud |
| `tubes_Deep_Learning_Kelompok_1.ipynb` | Notebook pelatihan dan evaluasi model (Google Colab), lengkap dengan output |

## Langkah instalasi (lokal)

Prasyarat: Python 3.10 atau lebih baru. Git hanya dibutuhkan jika memakai `git clone`.

1. Buka repository YOLOMIN di GitHub.
2. Download atau clone repository:
   ```bash
   git clone https://github.com/sultanhawari16-a11y/YOLOMIN.git
   ```
   Alternatif: klik **Code > Download ZIP**, lalu ekstrak.
3. Buka folder proyek (folder yang berisi `app.py`) di Visual Studio Code melalui **File > Open Folder**.
4. Instal library melalui terminal:
   ```bash
   python -m pip install -r requirements.txt
   ```
   Instalasi pertama bisa memakan waktu cukup lama karena PyTorch ikut terpasang.
5. Jalankan aplikasi dari folder yang berisi `app.py`:
   ```bash
   python -m streamlit run app.py
   ```
   Jika diminta email, tekan Enter untuk melewatinya.
6. Buka aplikasi melalui browser. Biasanya terbuka otomatis; jika tidak, buka http://localhost:8501.

## Pelatihan model

Pelatihan dilakukan di Google Colab dan dijelaskan pada notebook di repositori ini. Tahapannya:

- pemeriksaan dan pembersihan dataset,
- pengecekan gambar duplikat (SHA-256 dan pHash) agar tidak terjadi kebocoran data,
- pembagian data train, validation, dan test (70/15/15) secara stratified,
- perbandingan beberapa model: YOLOv8n pretrained, YOLOv8n dari nol, YOLOv8s, dan ResNet18,
- evaluasi dengan akurasi, macro-F1, dan confusion matrix.

Colab hanya diperlukan saat melatih model. Aplikasi cukup memuat file `yolov8n_cls_best.pt`, sehingga bisa berjalan tanpa Colab.

## Catatan

- Gunakan foto yang jelas dan berisi satu mineral agar hasil prediksi lebih baik.
- Jika aplikasi online tampak "tertidur" karena lama tidak dibuka, buka tautannya dan aktifkan kembali, lalu tunggu beberapa saat.
