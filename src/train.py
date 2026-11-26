# # src/train.py
# import os
# from tensorflow.keras.datasets import mnist
# from tensorflow.keras.utils import to_categorical
# from src.model import build_model
# from tensorflow.keras.callbacks import ModelCheckpoint
# import numpy as np

# MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
# os.makedirs(MODEL_DIR, exist_ok=True)
# MODEL_PATH = os.path.join(MODEL_DIR, 'digit_model.h5')

# def load_mnist():
#     (x_train, y_train), (x_test, y_test) = mnist.load_data()
#     # normalize and reshape to (N,28,28,1)
#     x_train = x_train.astype('float32') / 255.0
#     x_test  = x_test.astype('float32')  / 255.0
#     x_train = x_train.reshape((-1,28,28,1))
#     x_test  = x_test.reshape((-1,28,28,1))
#     y_train = to_categorical(y_train, 10)
#     y_test  = to_categorical(y_test, 10)
#     return x_train, y_train, x_test, y_test

# def load_custom_dataset():
#     """
#     If you have custom dataset:
#     - load images from data/ folder
#     - convert to grayscale, resize to 28x28
#     - create X (N,28,28,1) and y (N,) labels
#     Replace the body of this function accordingly.
#     """
#     raise NotImplementedError("Replace load_custom_dataset with your dataset loader.")

# def train():
#     # Replace with load_custom_dataset() if using your own dataset
#     x_train, y_train, x_test, y_test = load_mnist()

#     model = build_model(input_shape=(28,28,1), num_classes=10)
#     checkpoint = ModelCheckpoint(MODEL_PATH, save_best_only=True, monitor='val_accuracy', mode='max')
#     model.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=8, batch_size=128, callbacks=[checkpoint])
#     print("Training complete. Best model saved to:", MODEL_PATH)

# if __name__ == '__main__':
#     train()

















# src/train.py
import os
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from src.model import build_model
from tensorflow.keras.callbacks import ModelCheckpoint
import numpy as np

ROOT = os.path.dirname(os.path.dirname(__file__))
MODEL_DIR = os.path.join(ROOT, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_PATH = os.path.join(MODEL_DIR, 'digit_model.h5')

def load_mnist():
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train = x_train.astype('float32') / 255.0
    x_test  = x_test.astype('float32')  / 255.0
    x_train = x_train.reshape((-1,28,28,1))
    x_test  = x_test.reshape((-1,28,28,1))
    y_train = to_categorical(y_train, 10)
    y_test  = to_categorical(y_test, 10)
    return x_train, y_train, x_test, y_test

def train(epochs=8, batch_size=128):
    x_train, y_train, x_test, y_test = load_mnist()
    model = build_model(input_shape=(28,28,1), num_classes=10)
    checkpoint = ModelCheckpoint(MODEL_PATH, save_best_only=True, monitor='val_accuracy', mode='max', verbose=1)
    model.fit(x_train, y_train, validation_data=(x_test, y_test),
              epochs=epochs, batch_size=batch_size, callbacks=[checkpoint])
    print("Training complete. Best model saved to:", MODEL_PATH)

if __name__ == '__main__':
    train()
