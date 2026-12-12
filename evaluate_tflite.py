"""Check the exported TFLite models on the MNIST test set.

Run train.py first, then: python evaluate_tflite.py
"""
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras


def evaluate(path, x, y):
    interpreter = tf.lite.Interpreter(model_path=path)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    correct = 0
    for i in range(len(x)):
        interpreter.set_tensor(inp["index"], x[i:i + 1])
        interpreter.invoke()
        correct += int(interpreter.get_tensor(out["index"]).argmax() == y[i])
    return correct / len(x)


def main():
    (_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_test = np.expand_dims(x_test.astype("float32") / 255.0, -1)
    for path in sys.argv[1:] or ["mnist_cnn.tflite", "mnist_cnn_int8.tflite"]:
        print(f"{path}: test accuracy {evaluate(path, x_test, y_test):.4f}")


if __name__ == "__main__":
    main()
