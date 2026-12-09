import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Skin Disease Classifier",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Skin Disease Classification")
st.write("Upload an image of the skin condition to classify it.")

# Load the lightweight model once using caching
@st.cache_resource
def load_tflite_model():
    interpreter = tf.lite.Interpreter(model_path="optimized_model.tflite")
    interpreter.allocate_tensors()
    return interpreter

try:
    interpreter = load_tflite_model()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    model_loaded = True
except Exception as e:
    st.error(f"Failed to load the model. Ensure 'optimized_model.tflite' exists. Error: {e}")
    model_loaded = False

# Target class labels
classes = ['Acne', 'Eczema', 'Psoriasis', 'Tinea', 'Vitiligo']

# Image uploader
uploaded_file = st.file_uploader("Choose a skin image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and model_loaded:
    # Display uploaded image
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption="Uploaded Image", use_container_width=True)
    
    # Preprocess image
    resized_image = image.resize((224, 224))
    input_data = np.expand_dims(np.array(resized_image, dtype=np.float32), axis=0)
    
    # Run inference
    with st.spinner("Analyzing image..."):
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])[0]
        
    # Calculate results
    predicted_idx = np.argmax(output_data)
    confidence = output_data[predicted_idx] * 100
    
    # Display prediction
    st.success(f"**Prediction: {classes[predicted_idx]}** ({confidence:.2f}% Confidence)")
    
    # Display progress bars for all classes
    st.write("### Diagnostic Breakdown")
    for idx, class_name in enumerate(classes):
        st.write(f"{class_name}: {output_data[idx]*100:.1f}%")
        st.progress(float(output_data[idx]))
