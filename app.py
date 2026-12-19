
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image
from huggingface_hub import hf_hub_download

st.set_page_config(
    page_title="WasteAI - Smart Waste Classification",
    page_icon="♻️",
    layout="wide"
)

REPO_ID = "HakimAbdul27/wasteai-models"

with open("class_names.json", "r") as file:
    class_names = json.load(file)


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


st.title("♻️ WasteAI")
st.subheader("Smart Waste Classification Using Deep Learning")

st.write(
    "WasteAI membantu mengidentifikasi jenis sampah "
    "menggunakan teknologi Deep Learning."
)

st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 🗑️ Non-Recyclable")

with col2:
    st.markdown("### 🌱 Organic")

with col3:
    st.markdown("### ♻️ Recyclable")

st.divider()
st.subheader("🔍 Klasifikasi Sampah")

model_choice = st.selectbox(
    "Pilih Model AI",
    ["MobileNetV2", "CNN"]
)

uploaded_file = st.file_uploader(
    "Upload gambar sampah",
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
        st.write("### Hasil Prediksi")

        if st.button("Klasifikasikan Sampah", type="primary"):
            with st.spinner("Sedang menganalisis gambar..."):
                cnn, mobilenet = load_models()

                selected_model = (
                    mobilenet
                    if model_choice == "MobileNetV2"
                    else cnn
                )

                image_resized = image.resize((224, 224))
                image_array = np.array(image_resized)
                image_array = np.expand_dims(image_array, axis=0)

                prediction = selected_model.predict(
                    image_array,
                    verbose=0
                )

                predicted_index = np.argmax(prediction[0])
                predicted_class = class_names[predicted_index]
                confidence = float(
                    prediction[0][predicted_index] * 100
                )

            st.success("Klasifikasi berhasil!")
            st.markdown(f"### {predicted_class}")

            st.metric(
                "Tingkat Kepercayaan",
                f"{confidence:.2f}%"
            )

            st.progress(confidence / 100)

            if predicted_class == "Organic":
                st.info("Sampah organik dapat diolah menjadi kompos.")

            elif predicted_class == "Recyclable":
                st.info(
                    "Sampah ini dapat dipilah untuk proses daur ulang."
                )

            else:
                st.warning(
                    "Sampah ini termasuk kategori non-recyclable."
                )

st.divider()

st.caption(
    "WasteAI | Deep Learning-Based Waste Classification "
    "| UAP Pembelajaran Mesin"
)
