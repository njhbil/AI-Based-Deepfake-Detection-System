# DeepFake Detection and Prevention - AI-Based Approach

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

Sistem deteksi deepfake berbasis AI dengan penjelasan detail menggunakan Deep Learning dan Computer Vision.

---

## 📋 Table of Contents
* [Introduction](#introduction)
* [Features](#features)
* [Installation](#installation)
* [Usage](#usage)
* [Model Training](#model-training)
* [Technical Details](#technical-details)
* [Project Structure](#project-structure)
* [Screenshots](#screenshots)
* [Contributing](#contributing)

---

## 🎯 Introduction

Sistem deteksi deepfake berbasis AI menggunakan Deep Learning dan Computer Vision untuk mengidentifikasi gambar yang dimanipulasi.

**Fitur Utama:**
- 🤖 AI detection dengan MobileNetV2
- 🔍 Analisis detail (edge, color, texture, lighting)
- 📊 Web interface dengan Streamlit
- ⚡ Hasil deteksi dalam hitungan detik

---

## 🚀 Quick Start

### 1. Install Dependencies

**Download & Install:**
- **Python 3.11+** - [Download here](https://www.python.org/downloads/)
- **Git** (optional) - Untuk clone repository

**Install packages:**
```bash
cd Code
py -3.11 -m pip install -r requirements.txt
```

**Dependencies yang akan ter-install:**
- `tensorflow>=2.13.0` - Deep Learning framework
- `streamlit>=1.28.0` - Web UI
- `opencv-python>=4.8.0` - Computer Vision
- `pillow>=10.0.0` - Image processing
- `numpy>=1.24.0` - Numerical computing
- `matplotlib>=3.7.0` - Plotting (untuk training)

### 2. Run Application

```bash
py -3.11 -m streamlit run app.py
```

Browser otomatis buka di `http://localhost:8501`

### 3. Cara Pakai

1. Upload gambar (JPG/PNG/JPEG)
2. Tunggu hasil deteksi
3. Lihat analisis di 3 tab:
   - **Kesimpulan** → FAKE/REAL + confidence score
   - **Analisis Detail** → Parameter teknis
   - **Informasi Teknik** → Penjelasan deepfake

---

## 🎓 Model Training (Optional)

Untuk melatih ulang model:

```bash
cd Code
py -3.11 train.py
```

**Training Info:**
- Architecture: MobileNetV2
- Dataset: 2,041 images (1,081 real + 960 fake)
- Training time: ~30-60 menit
- Best accuracy: ~62% validation, ~88% training
- Output: `best_model.h5` dan `training_history.png`

---

## 🔬 Technical Details

**Model:** MobileNetV2 (pre-trained on ImageNet)  
**Input:** 96×96×3 images  
**Parameters:** ~3.5M  
**Detection Methods:**
1. Edge artifacts detection
2. Color distribution analysis
3. Texture & skin examination
4. Lighting consistency
5. Face detection validation
6. Neural network features

**Performance:**
- Validation Accuracy: 62.25%
- Training Accuracy: 87.88%
- Inference Time: <1 second

---

## 📁 Project Structure

```
DeepFake-Detection/
├── Code/
│   ├── app.py                      # Aplikasi Streamlit
│   ├── train.py                    # Training script
│   ├── requirements.txt            # Dependencies
│   ├── best_model.h5              # Model terbaik
│   └── deepfake_detection_model.h5 # Model final
├── real_and_fake_face_detection/   # Dataset
└── README.md
```

---

## ⚠️ Disclaimer

- Sistem ini **alat bantu**, bukan solusi 100% akurat
- Accuracy ~62% (masih dalam pengembangan)
- **Selalu verifikasi manual** untuk keputusan penting
- Gunakan untuk **edukasi dan penelitian**

---

## 📞 Support

Issues atau saran? Silakan buat issue di GitHub.

---

**© 2025 DeepFake Detection System** | Built with ❤️ using AI & Computer Vision
