# Skin Disease.AI - Streamlit Skin Disease Classifier

A Streamlit app that uses a quantized EfficientNetV2-S TensorFlow Lite model (256x256 input) to classify five groups:
- Acne and Rosacea
- Actinic Keratosis, Basal Cell Carcinoma and other Malignant Lesions
- Light Diseases and Disorders of Pigmentation
- Tinea, Ringworm, Candidiasis and other Fungal Infections
- Warts, Molluscum and other Viral Infections

> Educational use only. Not a medical device and not a diagnosis.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
Upload `app.py`, `skin_cancer_model_quant.tflite`, `requirements.txt` and `README.md` to the root of a GitHub repo,
then create a new app on share.streamlit.io with `app.py` as the main file.
