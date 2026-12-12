import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix

def main():
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = x_train.astype('float32') / 255.0
    x_test  = x_test.astype('float32') / 255.0
    x_train = np.expand_dims(x_train, -1)
    x_test  = np.expand_dims(x_test, -1)

    model = keras.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, (3,3), activation='relu'),
        layers.MaxPooling2D((2,2)),
        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D((2,2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(10, activation='softmax'),
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    early_stop = keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True)
    model.fit(x_train, y_train, validation_split=0.1, epochs=12, batch_size=128, callbacks=[early_stop], verbose=1)

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f'Test accuracy: {test_acc:.4f}')

    y_pred_probs = model.predict(x_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    print(classification_report(y_test, y_pred))
    print('Confusion matrix:\n', confusion_matrix(y_test, y_pred))

    model.save("mnist_cnn.keras")  # single-file Keras model
    print("Saved mnist_cnn.keras")

    save_dir = "saved_model_mnist_cnn"
    model.export(save_dir)  # for TensorFlow SavedModel format
    print("Saved Keras model to:", save_dir)

    converter = tf.lite.TFLiteConverter.from_saved_model(save_dir)
    tflite_model = converter.convert()
    with open("mnist_cnn.tflite", "wb") as f:
        f.write(tflite_model)
    print("Wrote mnist_cnn.tflite")

    converter_opt = tf.lite.TFLiteConverter.from_saved_model(save_dir)
    converter_opt.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_int8 = converter_opt.convert()
    with open("mnist_cnn_int8.tflite", "wb") as f:
        f.write(tflite_int8)
    print("Wrote mnist_cnn_int8.tflite")


if __name__ == '__main__':
    main()
