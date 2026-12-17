# YOLOMIN: Aplikasi Klasifikasi Mineral dengan YOLOv8

YOLOMIN adalah aplikasi web berbasis Streamlit yang mengenali jenis mineral dari sebuah foto. Modelnya adalah **YOLOv8n-cls** yang dilatih dengan *transfer learning* pada foto tujuh jenis mineral.

Proyek ini dibuat untuk Tugas Besar Deep Learning, Teknik Geofisika, Institut Teknologi Sumatera (ITERA), Kelompok 1.

**Coba langsung (tanpa instalasi):** https://yolomin.streamlit.app

## Mineral yang dikenali

biotite, bornite, chrysocolla, malachite, muscovite, pyrite, dan quartz.

Model hanya dilatih untuk tujuh kelas di atas, sehingga foto mineral lain atau objek non-mineral tidak akan dikenali dengan benar.

## Cara kerja singkat

1. Bobot YOLOv8n-cls yang sudah dilatih pada ImageNet dipakai sebagai titik awal (transfer learning).
2. Lapisan klasifikasi akhir disesuaikan menjadi 7 kelas mineral, lalu seluruh model dilatih ulang (fine-tuning) pada foto mineral dengan ukuran input 224 x 224 piksel.
3. Aplikasi memuat bobot hasil latihan (`yolov8n_cls_best.pt`), menerima foto yang diunggah pengguna, dan mengeluarkan prediksi jenis mineral.

## Isi repositori

| File | Fungsi |
|---|---|
| `app.py` | Kode aplikasi Streamlit |
| `yolov8n_cls_best.pt` | Bobot model hasil pelatihan |
| `requirements.txt` | Daftar library Python yang dibutuhkan |
| `packages.txt` | Paket sistem untuk server Streamlit Cloud |
| `*.ipynb` | Notebook pelatihan dan evaluasi model (Google Colab) |

## Langkah instalasi (lokal)

Prasyarat: Python 3.10 atau lebih baru. Git hanya dibutuhkan jika memakai `git clone`.

1. Buka repository YOLOMIN di GitHub.
2. Download atau clone repository:
   ```bash
   git clone https://github.com/sultanhawari16-a11y/YOLOMIN.git
   ```
   Alternatif: klik **Code > Download ZIP**, lalu ekstrak.
3. Buka folder proyek di Visual Studio Code (atau masuk ke foldernya lewat terminal: `cd YOLOMIN`).
4. Instal library melalui terminal:
   ```bash
   pip install -r requirements.txt
   ```
   Instalasi pertama bisa memakan waktu cukup lama karena PyTorch ikut terpasang.
5. Jalankan aplikasi dari folder yang berisi `app.py`:
   ```bash
   streamlit run app.py
   ```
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
