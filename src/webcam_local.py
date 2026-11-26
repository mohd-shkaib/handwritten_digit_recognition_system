# # src/webcam_local.py
# import cv2
# import numpy as np
# from tensorflow.keras.models import load_model
# from src.model import preprocess_image_pil, IMG_SIZE
# from PIL import Image

# MODEL_PATH = "../models/digit_model.h5"  # run from src/ directory or adjust path

# def preprocess_frame(frame):
#     # frame is BGR from OpenCV; convert to PIL then to model input
#     im = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#     pil = Image.fromarray(im)
#     # Optionally crop the center square where user writes digit or use full frame
#     arr = preprocess_image_pil(pil)
#     return arr

# def main():
#     model = load_model(MODEL_PATH)
#     cap = cv2.VideoCapture(0)
#     print("Press q to quit.")
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break
#         # show a small ROI box so user can place digit in center
#         h, w = frame.shape[:2]
#         # draw rectangle
#         cx, cy, s = w//2, h//2, min(w,h)//2  # center square
#         x1, y1, x2, y2 = cx-s//2, cy-s//2, cx+s//2, cy+s//2
#         roi = frame[y1:y2, x1:x2]
#         arr = preprocess_frame(roi)
#         preds = model.predict(arr)
#         label = int(np.argmax(preds, axis=1)[0])
#         conf = float(np.max(preds))
#         # show rectangle and prediction
#         cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
#         cv2.putText(frame, f"Pred: {label} {conf:.2f}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
#         cv2.imshow("Realtime Digit Recognition", frame)
#         if cv2.waitKey(1) & 0xFF == ord('q'):
#             break
#     cap.release()
#     cv2.destroyAllWindows()

# if __name__ == "__main__":
#     main()

















# src/webcam_local.py
import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from src.model import preprocess_image_pil
from PIL import Image
import sys

# Resolve MODEL_PATH relative to project root
ROOT = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(ROOT, 'models', 'digit_model.h5')

def preprocess_frame_for_model(frame, target_size=(28,28)):
    # frame is BGR from OpenCV
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(img_rgb)
    # You may want to crop/center the region — here we resize entire ROI
    arr = preprocess_image_pil(pil, img_size=target_size)
    return arr

def main():
    if not os.path.exists(MODEL_PATH):
        print("Model not found. Train first (python src/train.py).")
        sys.exit(1)
    model = load_model(MODEL_PATH)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Unable to open camera.")
        sys.exit(1)
    print("Camera opened. Press 'q' to quit. Press 'c' to capture a prediction.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        h, w = frame.shape[:2]
        size = min(h, w) // 2
        cx, cy = w//2, h//2
        x1, y1 = cx - size//2, cy - size//2
        x2, y2 = cx + size//2, cy + size//2
        roi = frame[y1:y2, x1:x2]
        # Draw rectangle and instructions
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
        cv2.putText(frame, "Press 'c' to predict, 'q' to quit", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.imshow("Realtime Digit Recognition", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('c'):
            # Preprocess roi and predict
            arr = preprocess_frame_for_model(roi, target_size=(28,28))
            preds = model.predict(arr)
            label = int(np.argmax(preds, axis=1)[0])
            conf = float(np.max(preds))
            print(f"Prediction: {label} (conf {conf:.3f})")
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
