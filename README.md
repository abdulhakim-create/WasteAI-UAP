# WasteAI-UAP

### Deep Learning-Based Waste Classification Using Digital Images

WasteAI is a web-based waste classification application that uses Deep Learning to classify waste images into three categories: Non-Recyclable, Organic, and Recyclable.

## 1. Project Description

WasteAI is developed as a Machine Learning final project (UAP). The application uses image classification to help identify waste categories through uploaded images.

## 2. Project Objectives

- Develop an image-based waste classification system.
- Implement and compare CNN and MobileNetV2 models.
- Build a web application for waste image classification.
- Evaluate model performance using accuracy and F1-score.

## 3. Dataset

Dataset: [Waste Classification Data v2](https://www.kaggle.com/datasets/sapal6/waste-classification-data-v2)

The dataset contains three classes:

| Label | Class |
|---|---|
| N | Non-Recyclable |
| O | Organic |
| R | Recyclable |

Total dataset images: 25,474.

## 4. Deep Learning Models

Three model configurations were evaluated:

- **CNN (Convolutional Neural Network):** Used as the baseline classification model.
- **MobileNetV2:** Used as a transfer learning model with a pretrained base.
- **MobileNetV2 Fine-Tuned:** Further trained by unfreezing selected layers to adapt the model to waste images.

## 5. Model Evaluation Results

| Model | Test Accuracy |
|---|---:|
| CNN | 68.94% |
| MobileNetV2 | 78.16% |
| MobileNetV2 Fine-Tuned | **81.84%** |

### F1-Score Comparison

| Model | Weighted F1-Score | Macro F1-Score |
|---|---:|---:|
| CNN | 0.68 | 0.59 |
| MobileNetV2 | 0.77 | 0.73 |
| MobileNetV2 Fine-Tuned | **0.81** | **0.78** |

MobileNetV2 Fine-Tuned achieved the best performance among the evaluated models.

## 6. Technologies Used

- Python
- TensorFlow / Keras
- CNN
- MobileNetV2
- Google Colab
- Kaggle Notebook
- Streamlit
- Hugging Face
- GitHub

## 7. Web Application

The WasteAI application is deployed using Streamlit.

**Live Demo:**  
https://wasteai-uap-nhssbbs9lonpd6znzjmeek.streamlit.app/

Users can upload a waste image and receive a predicted waste category with its confidence score.

## 8. Application Screenshots

### WasteAI Dashboard

![WasteAI Dashboard](wasteai_dashboard.png)

### WasteAI Classification

![WasteAI Classification](wasteai_classification.png)

The classification screenshot shows an example prediction of Organic with a confidence score of 100%. This is an example result for one uploaded image, not the overall model accuracy.

## 9. Model Repository

The trained models are stored on Hugging Face.

[WasteAI Models - Hugging Face](https://huggingface.co/HakimAbdul27/wasteai-models)

## 10. How to Run Locally

Clone this repository:

```bash
git clone https://github.com/abdulhakim-create/WasteAI-UAP.git
```

Open the project folder:

```bash
cd WasteAI-UAP
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## 11. Project Conclusion

WasteAI demonstrates the use of Deep Learning for image-based waste classification. Based on the evaluation results, MobileNetV2 Fine-Tuned achieved the highest test accuracy of 81.84%.

The application can assist users in identifying waste categories, although predictions may still contain classification errors.
