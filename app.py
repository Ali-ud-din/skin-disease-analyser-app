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

    # Preprocess image:
    # 1. Resize to target dimension 224x224
    resized_image = image.resize((224, 224))
    
    # 2. Convert to numpy array strictly as float32 in range [0, 255]
    img_array = np.array(resized_image, dtype=np.float32)
    
    # 3. Apply the official EfficientNet preprocessing (scales pixels and shifts according to ImageNet standard)
    preprocessed_img = tf.keras.applications.efficientnet.preprocess_input(img_array)
    
    # 4. Expand dimensions to match batch size format (1, 224, 224, 3)
    input_data = np.expand_dims(preprocessed_img, axis=0)

    # Run inference
    with st.spinner("Analyzing image..."):
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])[0]

    # Check if the outputs are raw logits (un-softmaxed outputs) or probabilities
    # If the max value is greater than 1 or if they don't sum close to 1, we apply softmax manually to represent percentages
    sum_outputs = np.sum(output_data)
    if not (0.95 <= sum_outputs <= 1.05):
        # Apply manual softmax to raw logits
        exp_logits = np.exp(output_data - np.max(output_data)) # subtract max for numerical stability
        probabilities = exp_logits / np.sum(exp_logits)
    else:
        probabilities = output_data

    # Calculate results
    predicted_idx = np.argmax(probabilities)
    confidence = probabilities[predicted_idx] * 100

    # Display prediction
    st.success(f"**Prediction: {classes[predicted_idx]}** ({confidence:.2f}% Confidence)")

    # Display progress bars for all classes
    st.write("### Diagnostic Breakdown")
    for idx, class_name in enumerate(classes):
        prob_val = float(probabilities[idx])
        st.write(f"{class_name}: {prob_val*100:.1f}%")
        st.progress(prob_val)
