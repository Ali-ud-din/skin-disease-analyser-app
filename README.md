# Skin Disease.AI - Streamlit Skin Lesion Classifier (3-Class)

A Streamlit app that uses a quantized EfficientNetV2-S TensorFlow Lite model (256x256 input, raw 0-255 pixels)
to classify three skin-lesion categories:
- Basal Cell Carcinoma
- Nevus
- Seborrheic Keratosis

Trained on the public PAD-UFES-20 clinical smartphone-photo dataset (1,324 images, patient-level train/test split).
Held-out test accuracy: 84.5% on 265 unseen images (balanced accuracy 78.1%).

> Educational use only. Not a medical device and not a diagnosis.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
Upload `app.py`, `skin_model_3class.tflite`, `requirements.txt` and `README.md` to the root of a GitHub repo,
then create a new app on share.streamlit.io with `app.py` as the main file.
