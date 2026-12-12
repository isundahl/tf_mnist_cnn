# TensorFlow MNIST                      Ian Sundahl                  8/24/2025

# Train a compact **CNN** for MNIST using **TensorFlow/Keras**. Exports both a SavedModel and **TensorFlow Lite** variants.

## Quickstart
### 1. (Optionally) Create a virtual environment.
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

### 2. Install dependencies. 
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt

### 3. Run directly through python or jupyter notebook. 
jupyter notebook tf_mnist_cnn.ipynb
python train.py

## Files
- `tf_mnist_cnn.ipynb` — step-by-step notebook
- `train.py` — script version
- `requirements.txt` — dependencies
(created after training)
- `saved_model_mnist_cnn/` — TensorFlow SavedModel directory
- `mnist_cnn.keras` — Single-file Keras model
- `mnist_cnn.tflite` — TFLite float model
- `mnist_cnn_int8.tflite` — TFLite model with INT8 weights (dynamic-range quantization)
