import streamlit as st
import cv2
import numpy as np
import pandas as pd
import joblib

from skimage.feature import graycomatrix
from skimage.feature import graycoprops


# =====================================================
# LOAD MODEL DAN LABEL ENCODER
# =====================================================
# Model Random Forest yang sudah dilatih di Google Colab
model = joblib.load("model_rf.pkl")

# Digunakan untuk mengubah hasil prediksi angka
# menjadi nama kelas asli (mangga, jambu_air, nangka)
encoder = joblib.load("label_encoder.pkl")


# =====================================================
# FUNGSI EKSTRAKSI FITUR GLCM
# =====================================================
def extract_glcm_features(image):

    # Resize agar semua gambar memiliki ukuran yang sama
    image = cv2.resize(image, (256, 256))

    # Konversi RGB/BGR menjadi grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Membentuk matriks GLCM
    glcm = graycomatrix(
        gray,
        distances=[1],
        angles=[0],
        levels=256,
        symmetric=True,
        normed=True
    )

    # Mengambil fitur tekstur dari GLCM
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]

    # Data yang akan dikirim ke Random Forest
    features = np.array([
        contrast,
        correlation,
        energy,
        homogeneity
    ]).reshape(1, -1)

    return (
        features,
        gray,
        contrast,
        correlation,
        energy,
        homogeneity
    )


# =====================================================
# SIDEBAR
# =====================================================
st.sidebar.title("Informasi Model")

st.sidebar.markdown("### Metode")
st.sidebar.write("• Gray Level Co-occurrence Matrix (GLCM)")
st.sidebar.write("• Random Forest")

st.sidebar.markdown("### Dataset")
st.sidebar.write("• Mangga")
st.sidebar.write("• Jambu Air")
st.sidebar.write("• Nangka")

st.sidebar.markdown("### Akurasi Model")
st.sidebar.success("94.67%")


# =====================================================
# HEADER APLIKASI
# =====================================================
st.title(
    "Implementasi Ekstraksi Fitur GLCM untuk Klasifikasi Jenis Daun"
)

st.write(
    """
    Aplikasi ini mengklasifikasikan jenis daun
    menggunakan fitur tekstur GLCM dan algoritma
    Random Forest.
    """
)


# =====================================================
# UPLOAD FILE
# =====================================================
uploaded_file = st.file_uploader(
    "Upload Gambar Daun",
    type=["jpg", "jpeg", "png"]
)


# =====================================================
# JIKA GAMBAR DIUPLOAD
# =====================================================
if uploaded_file is not None:

    file_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    (
        features,
        gray,
        contrast,
        correlation,
        energy,
        homogeneity
    ) = extract_glcm_features(image)

    # ==========================================
    # MENAMPILKAN GAMBAR ASLI DAN GRAYSCALE
    # ==========================================
    st.subheader("Tahapan Pengolahan Citra")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
            caption="Gambar Asli",
            use_container_width=True
        )

    with col2:
        st.image(
            gray,
            caption="Grayscale",
            use_container_width=True
        )

    # ==========================================
    # TOMBOL PREDIKSI
    # ==========================================
    if st.button("Prediksi"):

        prediction = model.predict(features)

        hasil = encoder.inverse_transform(prediction)

        # Probabilitas tiap kelas
        probability = model.predict_proba(features)[0]

        # ==========================================
        # HASIL PREDIKSI
        # ==========================================
        st.subheader("Hasil Prediksi")

        st.success(
            f"Jenis daun terdeteksi: {hasil[0]}"
        )

        # ==========================================
        # TABEL FITUR GLCM
        # ==========================================
        st.subheader("Nilai Fitur GLCM")

        fitur_df = pd.DataFrame({
            "Fitur": [
                "Contrast",
                "Correlation",
                "Energy",
                "Homogeneity"
            ],
            "Nilai": [
                round(contrast, 4),
                round(correlation, 4),
                round(energy, 4),
                round(homogeneity, 4)
            ]
        })

        st.table(fitur_df)

        # ==========================================
        # GRAFIK PROBABILITAS
        # ==========================================
        st.subheader("Probabilitas Prediksi")

        prob_df = pd.DataFrame({
            "Jenis Daun": encoder.classes_,
            "Probabilitas (%)": probability * 100
        })

        st.bar_chart(
            prob_df.set_index("Jenis Daun")
        )

        # ==========================================
        # TABEL PROBABILITAS
        # ==========================================
        st.subheader("Detail Probabilitas")

        st.dataframe(
            prob_df.round(2),
            use_container_width=True
        )