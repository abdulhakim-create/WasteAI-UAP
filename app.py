
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import json
from PIL import Image
from huggingface_hub import hf_hub_download

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="WasteAI - Smart Waste Classification",
    page_icon="♻️",
    layout="wide"
)

REPO_ID = "HakimAbdul27/wasteai-models"

# ==========================================
# CSS / DESAIN DASHBOARD
# ==========================================

st.markdown("""
<style>

/* Background utama */
.stApp {
    background-color: #F4F8F5;
}

/* Memperjelas tulisan umum */
.stMarkdown p,
.stMarkdown li,
.stMarkdown span {
    color: #263B30 !important;
}

/* Memperjelas tulisan kecil */
small,
.stCaption {
    color: #52665B !important;
}

/* Judul */
h1, h2, h3, h4 {
    color: #174D32 !important;
    font-weight: 700 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #123D2A;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Menu sidebar */
[data-testid="stSidebar"] .stRadio label {
    color: #FFFFFF !important;
}

/* Kartu statistik */
.stat-card {
    background-color: #FFFFFF;
    padding: 22px;
    border-radius: 14px;
    border-left: 5px solid #269B5B;
    box-shadow: 0 3px 12px rgba(0,0,0,0.06);
    margin-bottom: 12px;
}

.stat-title {
    color: #52665B;
    font-size: 14px;
    font-weight: 600;
}

.stat-value {
    color: #174D32;
    font-size: 30px;
    font-weight: 800;
}

/* Kartu informasi */
.info-card {
    background-color: #FFFFFF;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0 3px 12px rgba(0,0,0,0.05);
    margin-bottom: 15px;
}

.info-card p {
    color: #52665B !important;
}

/* Tombol */
.stButton > button {
    background-color: #218C50;
    color: white !important;
    border-radius: 9px;
    border: none;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #176B3B;
    color: white !important;
}

/* Metric */
[data-testid="stMetricValue"] {
    color: #174D32 !important;
}

[data-testid="stMetricLabel"] {
    color: #52665B !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #FFFFFF;
    border-radius: 12px;
}

/* Tabel */
[data-testid="stDataFrame"] {
    background-color: #FFFFFF;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# MEMUAT NAMA KELAS
# ==========================================

with open("class_names.json", "r") as file:
    class_names = json.load(file)


# ==========================================
# MEMUAT MODEL DARI HUGGING FACE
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

    cnn = tf.keras.models.load_model(
        cnn_path,
        compile=False
    )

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
# FUNGSI PREDIKSI
# ==========================================

def predict_image(image, model, model_type):

    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image).astype("float32")

    # CNN menggunakan normalisasi 0 sampai 1.
    # MobileNetV2 menggunakan preprocessing
    # yang terdapat di dalam model.
    if model_type == "CNN":
        image_array = image_array / 255.0

    image_array = np.expand_dims(image_array, axis=0)

    prediction = model.predict(
        image_array,
        verbose=0
    )

    probabilities = prediction[0]

    predicted_index = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_index]) * 100

    return class_names[predicted_index], confidence


# ==========================================
# HEADER
# ==========================================

st.markdown("""
# ♻️ WasteAI
### Smart Waste Classification Dashboard

Platform klasifikasi sampah berbasis Deep Learning
untuk membantu mengenali jenis sampah secara otomatis.
""")

st.divider()


# ==========================================
# SIDEBAR NAVIGASI
# ==========================================

with st.sidebar:

    st.markdown("# ♻️ WasteAI")
    st.caption("Smart Waste Classification")

    st.divider()

    menu = st.radio(
        "MENU UTAMA",
        [
            "Dashboard",
            "Klasifikasi Sampah",
            "Perbandingan Model",
            "Tentang"
        ]
    )

    st.divider()

    st.caption("WasteAI Project")
    st.caption("Deep Learning Based Classification")


# ==========================================
# HALAMAN DASHBOARD
# ==========================================

if menu == "Dashboard":

    st.title("Dashboard")
    st.write("Ringkasan proyek klasifikasi sampah WasteAI.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-title">Total Dataset</div>
            <div class="stat-value">25.474</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-title">Jumlah Kelas</div>
            <div class="stat-value">3</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-title">Training Images</div>
            <div class="stat-value">22.564</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="stat-card">
        <div class="stat-title">Testing Images</div>
        <div class="stat-value">2.910</div>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Kategori Sampah")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h3>🗑️ Non-Recyclable</h3>
            <p>Sampah yang sulit atau tidak dapat didaur ulang.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h3>🌱 Organic</h3>
            <p>Sampah yang berasal dari bahan alami dan mudah terurai.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <h3>♻️ Recyclable</h3>
            <p>Sampah yang dapat diproses kembali menjadi produk baru.</p>
        </div>
        """, unsafe_allow_html=True)

    st.subheader("Performa Model")

    performance = pd.DataFrame({
        "Model": [
            "CNN",
            "MobileNetV2",
            "MobileNetV2 Fine-Tuned"
        ],
        "Accuracy (%)": [
            68.94,
            78.16,
            81.84
        ]
    })

    st.bar_chart(
        performance.set_index("Model")
    )

    st.caption(
        "Hasil evaluasi model berdasarkan dataset pengujian."
    )


# ==========================================
# HALAMAN KLASIFIKASI SAMPAH
# ==========================================

elif menu == "Klasifikasi Sampah":

    st.title("Klasifikasi Sampah")

    st.write(
        "Unggah gambar sampah untuk mengetahui kategori "
        "sampah menggunakan model Deep Learning."
    )

    uploaded_file = st.file_uploader(
        "Pilih gambar sampah",
        type=["jpg", "jpeg", "png"]
    )

    model_choice = st.selectbox(
        "Pilih Model",
        [
            "CNN",
            "MobileNetV2 Fine-Tuned"
        ]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Gambar yang diunggah",
            width=350
        )

        if st.button("Mulai Klasifikasi"):

            with st.spinner("Model sedang menganalisis gambar..."):

                try:

                    cnn, mobilenet = load_models()

                    if model_choice == "CNN":

                        result, confidence = predict_image(
                            image,
                            cnn,
                            "CNN"
                        )

                    else:

                        result, confidence = predict_image(
                            image,
                            mobilenet,
                            "MobileNetV2"
                        )

                    st.success("Klasifikasi berhasil!")

                    st.subheader("Hasil Prediksi")

                    st.markdown(f"""
                    <div class="stat-card">
                        <div class="stat-title">Kategori Sampah</div>
                        <div class="stat-value">{result}</div>
                    </div>
                    """, unsafe_allow_html=True)

                    st.metric(
                        "Confidence Score",
                        f"{confidence:.2f}%"
                    )

                    st.progress(
                        min(max(confidence / 100, 0.0), 1.0)
                    )

                    st.subheader("Rekomendasi")

                    if result == "Non-Recyclable":

                        st.info(
                            "Sampah ini termasuk kategori "
                            "Non-Recyclable. Buang pada tempat "
                            "sampah residu sesuai aturan setempat."
                        )

                    elif result == "Organic":

                        st.info(
                            "Sampah ini termasuk kategori Organic. "
                            "Sampah organik dapat diolah menjadi "
                            "kompos."
                        )

                    elif result == "Recyclable":

                        st.info(
                            "Sampah ini termasuk kategori Recyclable. "
                            "Pisahkan dan kumpulkan untuk proses daur ulang."
                        )

                    st.caption(
                        "Hasil prediksi merupakan keluaran model "
                        "dan dapat mengalami kesalahan klasifikasi."
                    )

                except Exception as e:

                    st.error(
                        f"Terjadi kesalahan saat memproses gambar: {e}"
                    )


# ==========================================
# HALAMAN PERBANDINGAN MODEL
# ==========================================

elif menu == "Perbandingan Model":

    st.title("Perbandingan Model")

    st.write(
        "Perbandingan performa tiga model yang digunakan "
        "dalam proyek WasteAI."
    )

    results = pd.DataFrame({
        "Model": [
            "CNN",
            "MobileNetV2",
            "MobileNetV2 Fine-Tuned"
        ],
        "Accuracy": [
            "68.94%",
            "78.16%",
            "81.84%"
        ],
        "Weighted F1-Score": [
            "0.68",
            "0.77",
            "0.81"
        ]
    })

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Grafik Accuracy")

    chart_data = pd.DataFrame({
        "Accuracy (%)": [
            68.94,
            78.16,
            81.84
        ]
    }, index=[
        "CNN",
        "MobileNetV2",
        "MobileNetV2 Fine-Tuned"
    ])

    st.bar_chart(chart_data)

    st.markdown("""
    ### Kesimpulan

    - CNN memperoleh accuracy sebesar 68.94%.
    - MobileNetV2 memperoleh accuracy sebesar 78.16%.
    - MobileNetV2 Fine-Tuned memperoleh accuracy sebesar 81.84%.

    MobileNetV2 Fine-Tuned menghasilkan accuracy tertinggi
    dibandingkan dua model lainnya.
    """)


# ==========================================
# HALAMAN TENTANG
# ==========================================

elif menu == "Tentang":

    st.title("Tentang WasteAI")

    st.write("""
    WasteAI merupakan aplikasi klasifikasi sampah berbasis
    Deep Learning yang digunakan untuk mengenali jenis sampah
    berdasarkan gambar.
    """)

    st.subheader("Tujuan Proyek")

    st.write("""
    1. Mengembangkan sistem klasifikasi sampah otomatis.
    2. Menerapkan algoritma Deep Learning.
    3. Membandingkan performa beberapa model.
    4. Membantu proses pemilahan sampah.
    """)

    st.subheader("Teknologi yang Digunakan")

    technologies = [
        "Python",
        "TensorFlow",
        "MobileNetV2",
        "Convolutional Neural Network (CNN)",
        "Streamlit",
        "Hugging Face"
    ]

    for technology in technologies:
        st.write(f"• {technology}")

    st.subheader("Informasi Proyek")

    st.markdown("""
    - **Nama Proyek:** WasteAI
    - **Tema:** Waste Classification
    - **Jenis Data:** Image Classification
    - **Jumlah Kelas:** 3
    - **Model Terbaik:** MobileNetV2 Fine-Tuned
    - **Accuracy:** 81.84%
    """)

    st.divider()

    st.caption(
        "WasteAI - Smart Waste Classification Project"
    )
