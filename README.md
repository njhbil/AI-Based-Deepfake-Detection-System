# DeepFake Detection and Prevention - AI-Based Approach

Aplikasi web untuk mendeteksi gambar wajah deepfake. Model klasifikasi berbasis MobileNetV2 (transfer learning, TensorFlow/Keras) dipadukan dengan analisis citra sederhana memakai OpenCV, lalu hasilnya ditampilkan lewat antarmuka Streamlit beserta penjelasannya. Proyek ini untuk edukasi dan penelitian.

## Fitur

- Upload gambar wajah (JPG, JPEG, PNG) dan dapatkan hasil **FAKE** atau **REAL** beserta confidence score.
- Hasil analisis dalam tiga tab:
  - **Kesimpulan**: hasil prediksi dan tingkat kepercayaan (rendah, sedang, tinggi, sangat tinggi).
  - **Analisis Detail**: lima pemeriksaan citra dengan OpenCV, yaitu kepadatan tepi (Canny), variasi warna (HSV), tekstur (Laplacian), pencahayaan, dan deteksi wajah (Haar cascade).
  - **Informasi Teknik**: penjelasan jenis-jenis teknik deepfake (face-swap, GAN, face reenactment, frame video).
- Panel spesifikasi model dan nilai mentah prediksi (skor > 0.5 dibaca sebagai fake oleh aplikasi).
- Script training untuk melatih ulang model dari dataset di repo.

## Tech stack

- Python
- TensorFlow / Keras (MobileNetV2, pre-trained ImageNet)
- Streamlit
- OpenCV (`opencv-python`)
- Pillow, NumPy, Matplotlib

Versi minimum ada di `Code/requirements.txt`.

## Struktur folder

```
ai-based-deepfake-detection-system/
├── Code/
│   ├── app.py                       # Aplikasi Streamlit
│   ├── train.py                     # Script training model
│   ├── requirements.txt             # Dependency Python
│   ├── best_model.h5                # Model dengan val_accuracy terbaik (checkpoint)
│   ├── deepfake_detection_model.h5  # Model akhir setelah training
│   └── training_history.png         # Grafik akurasi dan loss hasil training
├── real_and_fake_face_detection/
│   └── real_and_fake_face/
│       ├── training_fake/           # 960 gambar wajah fake
│       └── training_real/           # 1.081 gambar wajah asli
└── README.md
```

Nama file di `training_fake/` diawali `easy_` (240), `mid_` (480), atau `hard_` (240). Total dataset 2.041 gambar.

## Cara menjalankan

Semua perintah dijalankan dari folder `Code/`, karena `app.py` dan `train.py` memakai path relatif (file model dan dataset dicari relatif terhadap folder ini).

### 1. Install dependency

```bash
cd Code
pip install -r requirements.txt
```

Di Windows dengan Python Launcher, perintah yang dipakai di proyek ini adalah `py -3.11 -m pip install -r requirements.txt`.

### 2. Jalankan aplikasi

```bash
streamlit run app.py
```

atau `py -3.11 -m streamlit run app.py` di Windows. Aplikasi terbuka di `http://localhost:8501`.

`app.py` memuat `best_model.h5` jika ada, dan memakai `deepfake_detection_model.h5` sebagai cadangan. Kedua file sudah ada di repo, jadi training tidak wajib.

### 3. Melatih ulang model (opsional)

```bash
python train.py
```

Ringkasan konfigurasi di `train.py`:

- Input 96×96×3, batch size 16
- Augmentasi data (rotasi, geser, shear, zoom, flip horizontal, brightness)
- 80% data untuk training, 20% untuk validasi (`validation_split=0.2`)
- 100 layer awal MobileNetV2 dibekukan, ditambah `GlobalAveragePooling2D`, `Dropout`, `Dense(128)`, dan output sigmoid
- Optimizer Adam (learning rate 0.0005), maksimal 100 epoch dengan early stopping
- Output: `best_model.h5`, `deepfake_detection_model.h5`, dan `training_history.png`

Menurut catatan proyek, akurasi validasi model saat ini sekitar 62%. Lihat `Code/training_history.png` untuk grafik training.

## Disclaimer

- Sistem ini alat bantu, bukan pendeteksi yang 100% akurat. Akurasi validasi masih sekitar 62%.
- Selalu verifikasi dari sumber lain untuk keputusan penting.
- Gunakan untuk edukasi dan penelitian.
