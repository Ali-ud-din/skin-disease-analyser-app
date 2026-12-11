# Skin Disease.AI - Streamlit Skin Disease Classifier

A Streamlit app that uses a fine-tuned MobileNetV2 TensorFlow Lite model to classify five skin conditions:
Acne, Eczema, Psoriasis, Tinea and Vitiligo.

**Training summary:** 4,531 images, 70/30 split (3,172 train / 1,359 validation), transfer learning with
MobileNetV2 plus fine-tuning, final validation accuracy 70.93%, exported as `model.tflite`.

> Educational use only. Not a medical device and not a diagnosis.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Upload `app.py`, `model.tflite`, `requirements.txt` and `README.md` to the root of a GitHub repository.
2. In Streamlit Community Cloud choose "New app", select the repo, set the main file to `app.py`, and deploy.
