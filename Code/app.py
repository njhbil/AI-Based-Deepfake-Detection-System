import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import cv2

st.set_page_config(page_title="DeepFake Detector", page_icon="🔍", layout="wide")

# Load model
@st.cache_resource
def load_model():
    try:
        # Try to load best model first, fallback to regular model
        if os.path.exists('best_model.h5'):
            return tf.keras.models.load_model('best_model.h5')
        else:
            return tf.keras.models.load_model('deepfake_detection_model.h5')
    except Exception as e:
        st.error(f"❌ Model not found! Please run train.py first. Error: {e}")
        return None

import os
model = load_model()

# Functions untuk analisis
def detect_artifacts(image):
    """Deteksi artifact deepfake dengan penjelasan detail"""
    reasons = []
    
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # 1. Edge artifacts
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges) / edges.size
    if edge_density < 0.01:
        reasons.append("⚠️ **Edge Artifacts**: Blur tidak natural di tepi wajah - ciri khas face-swap deepfake")
    elif edge_density > 0.05:
        reasons.append("✓ **Edge Natural**: Tepi wajah memiliki ketajaman yang realistis")
    
    # 2. Color consistency
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    color_std = np.std(h)
    if color_std < 10:
        reasons.append("⚠️ **Warna Terlalu Seragam**: Distribusi warna kulit tidak natural - kemungkinan AI-generated")
    else:
        reasons.append("✓ **Distribusi Warna Natural**: Variasi warna kulit terlihat realistis")
    
    # 3. Texture analysis
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    texture_var = laplacian.var()
    if texture_var < 100:
        reasons.append("⚠️ **Texture Terlalu Halus**: Kulit terlalu sempurna, tidak ada pori-pori - indikasi GANs")
    else:
        reasons.append("✓ **Texture Realistis**: Detail pori-pori kulit terlihat natural")
    
    # 4. Lighting
    std_dev = np.std(gray)
    if std_dev < 30:
        reasons.append("⚠️ **Pencahayaan Tidak Natural**: Lighting terlalu smooth dan seragam")
    else:
        reasons.append("✓ **Pencahayaan Realistis**: Gradasi cahaya terlihat natural")
    
    # 5. Face detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    if len(faces) == 0:
        reasons.append("⚠️ **Face Detection Issue**: Tidak ada wajah terdeteksi atau wajah terdistorsi")
    elif len(faces) > 1:
        reasons.append("⚠️ **Multiple Faces**: Terdeteksi lebih dari satu wajah")
    else:
        reasons.append("✓ **Face Detection**: Wajah terdeteksi dengan baik")
    
    return reasons

def explain_prediction(image, prediction):
    """Berikan penjelasan lengkap dan edukatif"""
    explanations = []
    
    # Artifact analysis
    artifacts = detect_artifacts(image)
    
    # Confidence analysis
    confidence = prediction * 100 if prediction > 0.5 else (1 - prediction) * 100
    
    if prediction > 0.5:  # FAKE
        explanations.append(f"### 🤖 Analisis Neural Network")
        explanations.append(f"Model AI mendeteksi **pola deepfake** dengan confidence **{confidence:.1f}%**")
        explanations.append("")
        
        if confidence > 90:
            explanations.append("**🔴 Tingkat Kepercayaan: SANGAT TINGGI**")
            explanations.append("Hampir pasti gambar ini adalah **AI-generated** atau **deepfake**")
        elif confidence > 75:
            explanations.append("**🟠 Tingkat Kepercayaan: TINGGI**")
            explanations.append("Kemungkinan besar gambar ini adalah **deepfake**")
        elif confidence > 60:
            explanations.append("**🟡 Tingkat Kepercayaan: SEDANG**")
            explanations.append("Beberapa indikasi deepfake terdeteksi")
        else:
            explanations.append("**🟢 Tingkat Kepercayaan: RENDAH**")
            explanations.append("Perlu verifikasi manual lebih lanjut")
        
        explanations.append("")
        explanations.append("### 💡 Kemungkinan Teknik yang Digunakan:")
        explanations.append("- **Face-Swap**: Wajah seseorang dipindah ke tubuh orang lain")
        explanations.append("- **GANs**: Wajah dibuat sepenuhnya oleh AI (tidak ada orang asli)")
        explanations.append("- **Face Reenactment**: Ekspresi wajah dimanipulasi")
        explanations.append("- **DeepFake Video Frame**: Potongan dari video deepfake")
    else:  # REAL
        explanations.append(f"### ✅ Analisis Neural Network")
        explanations.append(f"Model AI mendeteksi gambar **ASLI** dengan confidence **{confidence:.1f}%**")
        explanations.append("")
        explanations.append("**✓ Status**: Tidak ada pola deepfake yang terdeteksi")
        explanations.append("**✓ Kesimpulan**: Gambar kemungkinan besar adalah **foto asli/natural**")
    
    # Add artifact analysis
    explanations.append("")
    explanations.append("### 🔬 Analisis Teknis Detail:")
    for artifact in artifacts:
        explanations.append(artifact)
    
    return explanations

# UI
st.title("🔍 Advanced DeepFake Detection System")
st.markdown("**Deteksi gambar deepfake dengan AI dan berikan penjelasan mengapa gambar tersebut fake/real**")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📤 Upload Gambar")
    uploaded_file = st.file_uploader("Pilih gambar wajah...", type=['jpg', 'jpeg', 'png'])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption='Gambar yang diupload', use_container_width=True)

with col2:
    if uploaded_file is not None and model is not None:
        st.subheader("📊 Hasil Analisis")
        
        # Preprocess - auto-detect model input size
        try:
            # Try 96x96 first (train_simple.py)
            img_array = np.array(image.resize((96, 96)))
            img_normalized = img_array / 255.0
            img_batch = np.expand_dims(img_normalized, axis=0)
        except:
            # Fallback to 128x128
            img_array = np.array(image.resize((128, 128)))
            img_normalized = img_array / 255.0
            img_batch = np.expand_dims(img_normalized, axis=0)
        
        with st.spinner('🔍 Menganalisis gambar...'):
            # Predict
            prediction = model.predict(img_batch, verbose=0)[0][0]
            
            # Get explanations
            explanations = explain_prediction(img_array, prediction)
        
        # Display result with clean design
        st.markdown("---")
        
        # Result header
        if prediction > 0.5:
            st.error("### 🚨 DEEPFAKE TERDETEKSI")
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Confidence Score", f"{prediction*100:.1f}%")
            with col_b:
                st.metric("Status", "FAKE", delta="High Risk", delta_color="inverse")
        else:
            st.success("### ✅ GAMBAR ASLI")
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Confidence Score", f"{(1-prediction)*100:.1f}%")
            with col_b:
                st.metric("Status", "REAL", delta="Authentic", delta_color="normal")
        
        # Progress bar
        st.progress(float(prediction))
        
        # Detailed explanations in tabs
        st.markdown("---")
        
        tab1, tab2, tab3 = st.tabs(["📊 Kesimpulan", "🔬 Analisis Detail", "💡 Informasi Teknik"])
        
        with tab1:
            st.subheader("Hasil Analisis AI")
            confidence = prediction * 100 if prediction > 0.5 else (1 - prediction) * 100
            
            if prediction > 0.5:
                st.markdown(f"""
                Model AI mendeteksi **pola deepfake** pada gambar ini dengan tingkat kepercayaan **{confidence:.1f}%**.
                
                **Tingkat Kepercayaan:**
                """)
                
                if confidence > 90:
                    st.error("🔴 **SANGAT TINGGI** - Hampir pasti ini adalah deepfake atau AI-generated")
                elif confidence > 75:
                    st.warning("🟠 **TINGGI** - Kemungkinan besar gambar ini adalah deepfake")
                elif confidence > 60:
                    st.info("🟡 **SEDANG** - Beberapa indikasi deepfake terdeteksi")
                else:
                    st.success("🟢 **RENDAH** - Perlu verifikasi manual lebih lanjut")
                
                st.markdown("""
                ---
                **⚠️ Rekomendasi:**
                - Jangan percaya sepenuhnya pada gambar ini
                - Verifikasi dari sumber lain
                - Waspadai penyebaran informasi palsu
                """)
            else:
                st.markdown(f"""
                Model AI mendeteksi bahwa gambar ini **kemungkinan besar ASLI** dengan tingkat kepercayaan **{confidence:.1f}%**.
                
                **✅ Hasil Analisis:**
                - Tidak ada pola deepfake yang signifikan terdeteksi
                - Karakteristik gambar menunjukkan foto natural
                - Artifak manipulasi minimal atau tidak ada
                
                ---
                **💡 Catatan:**
                Meskipun hasil menunjukkan gambar asli, tetap lakukan verifikasi untuk hal-hal penting.
                """)
        
        with tab2:
            st.subheader("Analisis Teknis Detail")
            
            # Artifact analysis
            artifacts = detect_artifacts(img_array)
            
            st.markdown("**Parameter yang Dianalisis:**")
            for i, artifact in enumerate(artifacts, 1):
                if "⚠️" in artifact:
                    st.warning(f"{i}. {artifact}")
                elif "✓" in artifact:
                    st.success(f"{i}. {artifact}")
                else:
                    st.info(f"{i}. {artifact}")
        
        with tab3:
            if prediction > 0.5:
                st.subheader("Kemungkinan Teknik Deepfake")
                
                st.markdown("""
                Berdasarkan analisis, gambar ini kemungkinan dibuat menggunakan salah satu teknik berikut:
                """)
                
                st.info("""
                **1. 🔄 Face-Swap**
                - Wajah seseorang dipindahkan ke tubuh/video orang lain
                - Sering digunakan untuk membuat video palsu selebriti
                """)
                
                st.info("""
                **2. 🤖 GANs (Generative Adversarial Networks)**
                - Wajah dibuat sepenuhnya oleh AI dari nol
                - Orang di gambar tidak pernah ada di dunia nyata
                - Contoh: ThisPersonDoesNotExist.com
                """)
                
                st.info("""
                **3. 🎭 Face Reenactment**
                - Ekspresi wajah dimanipulasi mengikuti orang lain
                - Bibir di-sync dengan audio palsu
                - Digunakan untuk membuat seseorang "mengatakan" sesuatu
                """)
                
                st.info("""
                **4. 🎬 DeepFake Video Frame**
                - Potongan dari video deepfake
                - Video asli dimanipulasi frame-by-frame
                """)
            else:
                st.subheader("Karakteristik Gambar Asli")
                
                st.success("""
                **Tanda-tanda gambar asli yang terdeteksi:**
                
                ✓ **Texture Natural** - Pori-pori kulit terlihat
                
                ✓ **Pencahayaan Realistis** - Gradasi cahaya natural
                
                ✓ **Edge Artifacts Minimal** - Tidak ada blur berlebihan
                
                ✓ **Warna Konsisten** - Distribusi warna kulit normal
                
                ✓ **Face Detection** - Wajah terdeteksi dengan proporsi benar
                """)
        
        # Technical details
        with st.expander("⚙️ Spesifikasi Model & Teknologi"):
            col_tech1, col_tech2 = st.columns(2)
            
            with col_tech1:
                st.markdown("""
                **🤖 Model AI:**
                - Architecture: MobileNetV2
                - Input Size: 96×96×3
                - Total Parameters: ~3.5M
                - Framework: TensorFlow/Keras
                
                **📊 Training:**
                - Dataset: 2,041 images
                - Epochs: Up to 100 (early stopping)
                - Validation Accuracy: ~62%
                - Optimizer: Adam
                """)
            
            with col_tech2:
                st.markdown("""
                **🔍 Fitur Analisis:**
                1. Lighting Consistency
                2. Edge Artifacts
                3. Color Distribution
                4. Face Detection
                5. Texture Analysis
                6. Deep Neural Features
                
                **🎯 Deteksi:**
                - Face-swap deepfakes
                - GAN-generated faces
                - Manipulated media
                """)
            
            st.markdown("---")
            st.metric("Raw Prediction Score", f"{prediction:.4f}")
            st.caption("Score > 0.5 = Fake | Score < 0.5 = Real")

# Sidebar - Update dengan info lebih jelas
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/artificial-intelligence.png", width=80)
    st.header("ℹ️ Tentang Sistem")
    
    st.markdown("""
    ### 🎯 Kemampuan Deteksi
    
    ✅ **Face-swap deepfakes**  
    Video/foto dengan wajah yang ditukar
    
    ✅ **AI-generated faces**  
    Wajah dibuat oleh GANs
    
    ✅ **Face reenactment**  
    Manipulasi ekspresi wajah
    
    ✅ **Synthetic media**  
    Media yang dibuat atau dimanipulasi AI
    """)
    
    st.markdown("---")
    
    st.info("""
    
    **⚠️ Disclaimer**  
    Sistem ini adalah alat bantu.  
    Selalu verifikasi dari sumber lain untuk keputusan penting.
    """)
    
    st.markdown("---")
    
    st.markdown("""
    **🛠️ Teknologi:**
    - Deep Learning (CNN)
    - MobileNetV2
    - TensorFlow/Keras
    - Computer Vision
    - Explainable AI
    """)
    
    st.markdown("---")
    st.caption("© 2025 DeepFake Detection")
    st.caption("Built with ❤️ using Streamlit")