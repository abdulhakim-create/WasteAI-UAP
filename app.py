
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image
from huggingface_hub import hf_hub_download

# ==========================================
# KONFIGURASI
# ==========================================

st.set_page_config(
    page_title="WasteAI Dashboard",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

REPO_ID = "HakimAbdul27/wasteai-models"

with open("class_names.json", "r") as file:
    class_names = json.load(file)


# ==========================================
# DESAIN CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #F4F8F5;
}

[data-testid="stSidebar"] {
    background-color: #123D2A;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    color: #176B45;
    font-size: 36px;
    font-weight: 800;
}

.subtitle {
    color: #64756B;
    font-size: 16px;
}

.stat-card {
    background-color: white;
    padding: 22px;
    border-radius: 15px;
    border-left: 5px solid #219653;
    box-shadow: 0 3px 12px rgba(0,0,0,0.05);
}

.stat-label {
    color: #718078;
    font-size: 14px;
}

.stat-value {
    color: #176B45;
    font-size: 28px;
    font-weight: bold;
}

.section-title {
    color: #176B45;
    font-size: 23px;
    font-weight: 700;
}

div.stButton > button {
    background-color: #218653;
    color: white;
    border-radius: 9px;
    border: none;
    padding: 10px 22px;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #176B45;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_models():

    cnn_path = hf_hub_download(
        repo_id=REPO_ID,
        filename="cnn_model.keras"
    )

    mobilenet_path = hf_hub_download(
        repo_id=REPO_ID,
        filename="mobilenetv2_finetuned.keras"
    )

    cnn = tf.keras.models.load_model(cnn_path)

    custom_objects = {
        "preprocess_input":
            tf.keras.applications.mobilenet_v2.preprocess_input
    }

    mobilenet = tf.keras.models.load_model(
        mobilenet_path,
        custom_objects=custom_objects,
        safe_mode=False,
        compile=False
    )

    return cnn, mobilenet


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("# ♻️ WasteAI")
    st.caption("SMART WASTE CLASSIFICATION")

    st.divider()

    menu = st.radio(
        "MENU NAVIGASI",
        [
            "🏠 Dashboard",
            "🔍 Klasifikasi Sampah",
            "📊 Perbandingan Model",
            "ℹ️ Tentang"
        ]
    )

    st.divider()

    st.markdown("### 🌱 WasteAI Project")
    st.caption("Deep Learning-Based Waste Classification")
    st.caption("UAP Pembelajaran Mesin")


# ==========================================
# DASHBOARD
# ==========================================

if menu == "🏠 Dashboard":

    st.markdown(
        '<div class="main-title">Dashboard WasteAI ♻️</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Sistem klasifikasi sampah menggunakan teknologi Deep Learning.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    # Statistik utama

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">Total Dataset</div>
            <div class="stat-value">25.474</div>
            <div class="stat-label">Gambar sampah</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">Jumlah Kelas</div>
            <div class="stat-value">3</div>
            <div class="stat-label">Kategori sampah</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">Training Data</div>
            <div class="stat-value">22.564</div>
            <div class="stat-label">Gambar pelatihan</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">Testing Data</div>
            <div class="stat-value">2.910</div>
            <div class="stat-label">Gambar pengujian awal</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.divider()

    st.markdown(
        '<div class="section-title">Kategori Sampah</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.success("🗑️ **Non-Recyclable**")
        st.write("Sampah yang tidak dapat didaur ulang.")

    with c2:
        st.success("🌱 **Organic**")
        st.write("Sampah organik seperti sisa makanan dan kulit buah.")

    with c3:
        st.success("♻️ **Recyclable**")
        st.write("Sampah yang dapat didaur ulang seperti plastik, kertas, dan kaca.")

    st.divider()

    st.markdown(
        '<div class="section-title">Performa Model AI</div>',
        unsafe_allow_html=True
    )

    st.write("Perbandingan akurasi dari hasil pengujian model.")

    st.bar_chart({
        "CNN": 68.94,
        "MobileNetV2": 78.16,
        "MobileNetV2 Fine-Tuned": 81.84
    })

    st.caption(
        "MobileNetV2 Fine-Tuned memperoleh akurasi tertinggi sebesar 81,84%."
    )


# ==========================================
# KLASIFIKASI SAMPAH
# ==========================================

elif menu == "🔍 Klasifikasi Sampah":

    st.markdown(
        '<div class="main-title">Klasifikasi Sampah 🔍</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Unggah gambar untuk mengetahui kategori sampah menggunakan AI.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    model_choice = st.selectbox(
        "Pilih Model AI",
        [
            "MobileNetV2 Fine-Tuned",
            "CNN"
        ]
    )

    uploaded_file = st.file_uploader(
        "Unggah gambar sampah",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                image,
                caption="Gambar yang diunggah",
                use_container_width=True
            )

        with col2:

            st.markdown(
                '<div class="section-title">Hasil Prediksi</div>',
                unsafe_allow_html=True
            )

            if st.button("♻️ Klasifikasikan Sampah", type="primary"):

                with st.spinner("AI sedang menganalisis gambar..."):

                    cnn, mobilenet = load_models()

                    selected_model = (
                        mobilenet
                        if model_choice == "MobileNetV2 Fine-Tuned"
                        else cnn
                    )

                    image_resized = image.resize((224, 224))

                    image_array = np.array(image_resized)

                    image_array = np.expand_dims(
                        image_array,
                        axis=0
                    )

                    prediction = selected_model.predict(
                        image_array,
                        verbose=0
                    )

                    predicted_index = int(
                        np.argmax(prediction[0])
                    )

                    predicted_class = class_names[predicted_index]

                    confidence = float(
                        prediction[0][predicted_index] * 100
                    )

                st.success("Klasifikasi berhasil!")

                st.markdown(
                    f"### {predicted_class}"
                )

                st.metric(
                    "Tingkat Kepercayaan",
                    f"{confidence:.2f}%"
                )

                st.progress(
                    min(confidence / 100, 1.0)
                )

                if predicted_class == "Organic":

                    st.info(
                        "🌱 Sampah organik dapat diolah menjadi kompos."
                    )

                elif predicted_class == "Recyclable":

                    st.info(
                        "♻️ Sampah ini dapat dipilah untuk proses daur ulang."
                    )

                else:

                    st.warning(
                        "🗑️ Sampah ini termasuk kategori non-recyclable."
                    )

    else:

        st.info("Silakan unggah gambar sampah terlebih dahulu.")


# ==========================================
# PERBANDINGAN MODEL
# ==========================================

elif menu == "📊 Perbandingan Model":

    st.markdown(
        '<div class="main-title">Perbandingan Model 📊</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Berikut hasil evaluasi model klasifikasi sampah WasteAI."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("CNN", "68,94%")

    with col2:
        st.metric("MobileNetV2", "78,16%")

    with col3:
        st.metric("Fine-Tuned", "81,84%", "+3,68%")

    st.divider()

    st.subheader("Tabel Evaluasi Model")

    st.table({
        "Model": [
            "CNN",
            "MobileNetV2",
            "MobileNetV2 Fine-Tuned"
        ],
        "Accuracy": [
            "68,94%",
            "78,16%",
            "81,84%"
        ],
        "Weighted F1-Score": [
            "0,68",
            "0,77",
            "0,81"
        ]
    })

    st.success(
        "MobileNetV2 Fine-Tuned merupakan model dengan performa terbaik berdasarkan hasil pengujian."
    )


# ==========================================
# TENTANG APLIKASI
# ==========================================

elif menu == "ℹ️ Tentang":

    st.markdown(
        '<div class="main-title">Tentang WasteAI</div>',
        unsafe_allow_html=True
    )

    st.write(
        "WasteAI merupakan aplikasi klasifikasi sampah berbasis gambar "
        "yang menggunakan teknologi Artificial Intelligence dan Deep Learning."
    )

    st.subheader("Tujuan Aplikasi")

    st.write(
        "Membantu pengguna mengenali dan mengelompokkan sampah "
        "berdasarkan gambar ke dalam tiga kategori."
    )

    st.subheader("Teknologi yang Digunakan")

    st.markdown("""
    - Python
    - TensorFlow dan Keras
    - CNN (Convolutional Neural Network)
    - MobileNetV2
    - Streamlit
    - Hugging Face
    - GitHub
    """)

    st.subheader("Kategori Klasifikasi")

    st.write("1. Non-Recyclable")
    st.write("2. Organic")
    st.write("3. Recyclable")

    st.divider()

    st.markdown("**WasteAI | UAP Pembelajaran Mesin 2026**")


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "♻️ WasteAI | Deep Learning-Based Waste Classification Using Digital Images"
)
