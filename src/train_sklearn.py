# # src/train_sklearn.py
# import os
# import joblib
# import numpy as np
# from sklearn.neural_network import MLPClassifier
# from sklearn import metrics
# from tensorflow.keras.datasets import mnist  # using Keras loader is fine (it's pure python)
# # If tensorflow import fails, you can load MNIST from sklearn or from keras datasets via `keras.datasets` in tf/keras.
# # If tensorflow is not available, use the alternative below (commented out).
# # from sklearn.datasets import fetch_openml
# # X, y = fetch_openml('mnist_784', version=1, return_X_y=True)

# ROOT = os.path.dirname(os.path.dirname(__file__))
# MODEL_DIR = os.path.join(ROOT, "models")
# os.makedirs(MODEL_DIR, exist_ok=True)
# MODEL_PATH = os.path.join(MODEL_DIR, "digit_sklearn.joblib")

# def load_mnist_via_keras():
#     try:
#         from tensorflow.keras.datasets import mnist
#         (x_train, y_train), (x_test, y_test) = mnist.load_data()
#     except Exception as e:
#         # fallback to sklearn's fetch_openml (slower but avoids TF)
#         from sklearn.datasets import fetch_openml
#         X, y = fetch_openml('mnist_784', version=1, return_X_y=True)
#         X = X.astype('float32').reshape(-1,28,28)
#         X = X / 255.0
#         x_train, y_train = X[:60000], y[:60000].astype(int)
#         x_test, y_test = X[60000:], y[60000:].astype(int)
#         return x_train, y_train, x_test, y_test
#     x_train = x_train.astype('float32') / 255.0
#     x_test  = x_test.astype('float32')  / 255.0
#     return x_train, y_train, x_test, y_test

# def train():
#     print("Loading MNIST...")
#     x_train, y_train, x_test, y_test = load_mnist_via_keras()
#     # flatten images for sklearn: (N,784)
#     X_train = x_train.reshape((x_train.shape[0], -1))
#     X_test  = x_test.reshape((x_test.shape[0], -1))

#     print("Training MLPClassifier (this may take a few minutes)...")
#     clf = MLPClassifier(hidden_layer_sizes=(256,128), activation='relu', solver='adam',
#                         batch_size=256, max_iter=20, verbose=True)
#     clf.fit(X_train, y_train)

#     preds = clf.predict(X_test)
#     acc = metrics.accuracy_score(y_test, preds)
#     print(f"Test accuracy: {acc:.4f}")

#     joblib.dump(clf, MODEL_PATH)
#     print("Saved model to:", MODEL_PATH)

# if __name__ == "__main__":
#     train()



















import os
import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn import metrics
from sklearn.datasets import fetch_openml

ROOT = os.path.dirname(os.path.dirname(__file__))
MODEL_DIR = os.path.join(ROOT, "models")
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_PATH = os.path.join(MODEL_DIR, "digit_sklearn.joblib")


def load_mnist():
    print("Downloading MNIST dataset from OpenML (first run only)...")
    X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)
    X = X.astype('float32') / 255.0
    y = y.astype('int64')
    x_train, x_test = X[:60000], X[60000:]
    y_train, y_test = y[:60000], y[60000:]
    return x_train, y_train, x_test, y_test


def train():
    print("Loading MNIST...")
    x_train, y_train, x_test, y_test = load_mnist()

    print("Training MLPClassifier (this may take a few minutes)...")
    clf = MLPClassifier(hidden_layer_sizes=(256, 128),
                        activation='relu',
                        solver='adam',
                        batch_size=256,
                        max_iter=20,
                        verbose=True)

    clf.fit(x_train, y_train)

    preds = clf.predict(x_test)
    acc = metrics.accuracy_score(y_test, preds)
    print(f"✅ Test accuracy: {acc:.4f}")

    joblib.dump(clf, MODEL_PATH)
    print(f"💾 Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train()
