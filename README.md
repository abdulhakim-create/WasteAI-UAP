# WasteAI-UAP

### Deep Learning-Based Waste Classification Using Digital Images

WasteAI is a deep learning-based application designed to classify waste images into three categories: Non-Recyclable, Organic, and Recyclable. The application uses CNN and MobileNetV2 models to predict the category of waste from uploaded images.

## 1. Project Overview

WasteAI aims to help users identify waste categories through image classification and support better waste sorting practices.

The application provides:
- Waste image classification.
- Prediction confidence scores.
- Comparison between deep learning models.
- An interactive dashboard.

## 2. Waste Categories

| Code | Category | Description |
|---|---|---|
| N | Non-Recyclable | Waste that cannot be easily recycled. |
| O | Organic | Biodegradable waste, such as food scraps and leaves. |
| R | Recyclable | Waste that can be recycled, such as plastic, paper, and glass. |

## 3. Dataset

The dataset is organized into three folders:

- TRAIN
- VALIDATION
- TESTING

Dataset distribution:

| Category | Training | Validation | Testing |
|---|---:|---:|---:|
| Non-Recyclable | 2,278 | 569 | 394 |
| Organic | 10,052 | 2,513 | 1,401 |
| Recyclable | 5,722 | 1,430 | 1,112 |
| **Total** | **18,052** | **4,512** | **2,907** |

## 4. Deep Learning Models

Three models were evaluated in this project:

1. **CNN** – A Convolutional Neural Network used as the baseline model.
2. **MobileNetV2** – A transfer learning model using a pre-trained MobileNetV2 architecture.
3. **MobileNetV2 Fine-Tuned** – MobileNetV2 further trained by fine-tuning selected layers to improve classification performance.

## 5. Model Evaluation Results

The evaluation results are:

| Model | Test Accuracy |
|---|---:|
| CNN | 68.94% |
| MobileNetV2 | 78.16% |
| MobileNetV2 Fine-Tuned | **81.84%** |

MobileNetV2 Fine-Tuned achieved the highest test accuracy among the three evaluated models.

## 6. Application Features

- Interactive dashboard.
- Upload an image for waste classification.
- Display predicted waste category.
- Display prediction confidence.
- Compare model performance.
- Information about the WasteAI project.

## 7. Technologies Used

- Python
- TensorFlow / Keras
- CNN
- MobileNetV2
- Streamlit
- NumPy
- Pillow
- Hugging Face

## 8. Application Screenshots

### WasteAI Dashboard

![WasteAI Dashboard](wasteai_dashboard.png)

### WasteAI Classification

![WasteAI Classification](wasteai_classification.png)

The screenshot above shows an example prediction of Organic with a confidence score of 100%. This is an individual prediction result, not the overall model accuracy.

### Model Accuracy Comparison

![WasteAI Model Comparison](wasteai_model_comparison.png)

The graph compares the test accuracy of CNN, MobileNetV2, and MobileNetV2 Fine-Tuned.

## 9. Model Repository

The trained models are available on Hugging Face:

[WasteAI Models - Hugging Face](https://huggingface.co/HakimAbdul27/wasteai-models)

## 10. Live Application

Try the WasteAI application:

[WasteAI - Streamlit App](https://wasteai-uap-nhssbbs9lonpd6znzjmeek.streamlit.app/)

## 11. Conclusion

Based on the evaluation results, MobileNetV2 Fine-Tuned achieved the best performance with 81.84% test accuracy. The model is used in the WasteAI application to classify waste images into Non-Recyclable, Organic, and Recyclable categories.

---

**WasteAI-UAP – Deep Learning-Based Waste Classification Using Digital Images**
