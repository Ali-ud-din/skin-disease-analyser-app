# Skin Disease Classification Pipeline

This repository contains a deep learning pipeline designed to classify skin images into 5 disease classes:
- Acne
- Eczema
- Psoriasis
- Tinea
- Vitiligo

## Model Architecture & Optimization
1. **Base Architecture**: EfficientNetB0 (pre-trained on ImageNet).
2. **Optimization**: Float16 post-training quantization has been applied to convert the Keras model to a lightweight, edge-friendly TensorFlow Lite format.
3. **Final File Size**: **8.06 MB** (perfect for mobile, web, or resource-constrained deployments).

## Project Structure
- `optimized_model.tflite` - The optimized 8.06 MB Float16 quantized model.
- `requirements.txt` - Required python libraries for running inference.
- `README.md` - Documentation.

## Getting Started

### 1. Installation
Install the required packages using pip:
```bash
pip install -r requirements.txt
```

### 2. Loading and Running Inference with the TFLite Model
You can load the TFLite model and run predictions on fresh images with the following python snippet:

```python
import numpy as np
import tensorflow as tf
from PIL import Image

# Load TFLite model and allocate tensors
interpreter = tf.lite.Interpreter(model_path="optimized_model.tflite")
interpreter.allocate_tensors()

# Get input and output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Load and preprocess image
img = Image.open("path_to_image.jpg").resize((224, 224))
input_data = np.expand_dims(np.array(img, dtype=np.float32), axis=0)

# Run prediction
interpreter.set_tensor(input_details[0]['index'], input_data)
interpreter.invoke()

# Extract results
output_data = interpreter.get_tensor(output_details[0]['index'])
predicted_class_idx = np.argmax(output_data[0])
classes = ['Acne', 'Eczema', 'Psoriasis', 'Tinea', 'Vitiligo']
print(f"Predicted Class: {classes[predicted_class_idx]}")
```
