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
```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```
Tested with Python 3.13 and TensorFlow 2.22. TensorFlow 2.16 or newer is needed for `model.export`.

### 3. Run directly through python or jupyter notebook.
```bash
python train.py
# or
jupyter notebook tf_mnist_cnn.ipynb
```

### 4. Check the TFLite models.
```bash
python evaluate_tflite.py
```

## Results
One CPU run of `train.py` (EarlyStopping, up to 12 epochs) on the 10,000 MNIST test images:

| Model | Test accuracy | Size |
|---|---|---|
| `mnist_cnn.keras` | 99.18% | 2.7 MB |
| `mnist_cnn.tflite` (float) | 99.18% | 904 KB |
| `mnist_cnn_int8.tflite` (INT8 weights) | 99.17% | 233 KB |

`ConfusionMatrix.png` is a saved confusion matrix plot.

## Files
- `tf_mnist_cnn.ipynb` — step-by-step notebook
- `train.py` — script version
- `evaluate_tflite.py` — checks both TFLite models on the test set
- `requirements.txt` — dependencies

(created after training)
- `saved_model_mnist_cnn/` — TensorFlow SavedModel directory
- `mnist_cnn.keras` — Single-file Keras model
- `mnist_cnn.tflite` — TFLite float model
- `mnist_cnn_int8.tflite` — TFLite model with INT8 weights (dynamic-range quantization)
