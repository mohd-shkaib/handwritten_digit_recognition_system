# # src/model.py
# import numpy as np
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
# from tensorflow.keras.utils import to_categorical
# from tensorflow.keras.preprocessing.image import img_to_array
# from PIL import Image

# IMG_SIZE = (28, 28)  # standard for MNIST; change if your dataset differs

# def build_model(input_shape=(28,28,1), num_classes=10):
#     model = Sequential([
#         Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
#         MaxPooling2D((2,2)),
#         Conv2D(64, (3,3), activation='relu'),
#         MaxPooling2D((2,2)),
#         Flatten(),
#         Dense(128, activation='relu'),
#         Dropout(0.4),
#         Dense(num_classes, activation='softmax')
#     ])
#     model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
#     return model

# def preprocess_image_pil(pil_img, img_size=IMG_SIZE):
#     """
#     Accepts a PIL image (RGB or L) returns normalized (1, h, w, 1) array
#     - convert to grayscale
#     - resize to img_size
#     - scale to [0,1]
#     - invert if background is black vs white (adjust later)
#     """
#     img = pil_img.convert('L').resize(img_size, Image.ANTIALIAS)
#     arr = img_to_array(img)  # HxWx1
#     arr = arr.astype('float32') / 255.0
#     # Ensure shape (1, h, w, 1)
#     if arr.ndim == 3 and arr.shape[2] == 1:
#         arr = np.expand_dims(arr, axis=0)
#     else:
#         arr = arr.reshape((1, img_size[0], img_size[1], 1))
#     return arr



















# src/model.py
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image

IMG_SIZE = (28, 28)  # MNIST standard

def build_model(input_shape=(28,28,1), num_classes=10):
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2,2)),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D((2,2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.4),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def preprocess_image_pil(pil_img, img_size=IMG_SIZE, invert_if_needed=True):
    """
    Convert a PIL image to model input:
    - convert to grayscale
    - resize to img_size
    - normalize to [0,1]
    - optionally invert if background is dark
    Returns numpy array shaped (1, h, w, 1)
    """
    img = pil_img.convert('L').resize(img_size, Image.ANTIALIAS)
    arr = img_to_array(img).astype('float32') / 255.0  # HxWx1
    # Heuristic: if background is dark (mean pixel < 0.5), invert so digits are white-on-black
    if invert_if_needed and arr.mean() < 0.5:
        arr = 1.0 - arr
    # Ensure shape (1,h,w,1)
    arr = arr.reshape((1, img_size[0], img_size[1], 1))
    return arr
