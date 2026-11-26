# # src/webcam_local_sklearn.py
# import os, sys
# import cv2
# import joblib
# import numpy as np
# from PIL import Image

# ROOT = os.path.dirname(os.path.dirname(__file__))
# MODEL_PATH = os.path.join(ROOT, "models", "digit_sklearn.joblib")

# # def preprocess_frame(frame):
# #     # frame is BGR; convert to RGB PIL then to grayscale resize 28x28 and flatten
# #     rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
# #     pil = Image.fromarray(rgb).convert('L').resize((28,28), Image.ANTIALIAS)
# #     arr = np.asarray(pil).astype('float32') / 255.0
# #     if arr.mean() < 0.5:
# #         arr = 1.0 - arr
# #     return arr.reshape(1, -1)

# # def preprocess_frame(frame):
# #     # frame is BGR; convert to RGB PIL then to grayscale resize 28x28 and flatten
# #     rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
# #     pil = Image.fromarray(rgb).convert('L').resize((28,28), Image.LANCZOS)
# #     arr = np.asarray(pil).astype('float32') / 255.0
# #     # invert if background dark
# #     if arr.mean() < 0.5:
# #         arr = 1.0 - arr
# #     return arr.reshape(1, -1)


# def preprocess_frame(frame):
#     # Convert to RGB and PIL grayscale
#     rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#     pil = Image.fromarray(rgb).convert('L').resize((28,28), Image.LANCZOS)

#     # Convert to numpy and binarize
#     arr = np.asarray(pil).astype('float32')
#     arr = 255 - arr  # invert colors: make digits white, background black
#     arr /= 255.0     # normalize 0-1

#     return arr.reshape(1,-1)



# if __name__ == "__main__":
#     if not os.path.exists(MODEL_PATH):
#         print("Model not found. Run src/train_sklearn.py first.")
#         sys.exit(1)
#     clf = joblib.load(MODEL_PATH)
#     cap = cv2.VideoCapture(0)
#     if not cap.isOpened():
#         print("Cannot open camera")
#         sys.exit(1)
#     print("Press 'c' to capture & predict, 'q' to quit")
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break
#         h,w = frame.shape[:2]
#         size = min(h,w)//2
#         cx,cy = w//2, h//2
#         x1,y1 = cx-size//2, cy-size//2
#         x2,y2 = cx+size//2, cy+size//2
#         roi = frame[y1:y2,x1:x2]
#         cv2.rectangle(frame, (x1,y1),(x2,y2),(0,255,0),2)
#         cv2.imshow("Webcam (press c to predict)", frame)
#         key = cv2.waitKey(1) & 0xFF
#         if key == ord('q'):
#             break
#         if key == ord('c'):
#             vec = preprocess_frame(roi)
#             probs = clf.predict_proba(vec)
#             lbl = int(clf.predict(vec)[0])
#             conf = float(probs.max())
#             print(f"Predicted: {lbl} (conf {conf:.3f})")
#     cap.release()
#     cv2.destroyAllWindows()


























import os
import sys
import cv2
import joblib
import numpy as np
from PIL import Image, ImageOps

ROOT = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(ROOT, "models", "digit_sklearn.joblib")

if not os.path.exists(MODEL_PATH):
    print("Model not found. Run src/train_sklearn.py first.")
    sys.exit(1)

clf = joblib.load(MODEL_PATH)
print("✅ Model loaded successfully.")

def preprocess_frame(frame):
    """
    Preprocess ROI for MNIST prediction:
    - Convert to grayscale
    - Resize to 28x28
    - Invert colors
    - Normalize 0-1
    """
    pil = Image.fromarray(frame).convert('L')        # grayscale
    pil = ImageOps.invert(pil)                       # invert colors
    pil = pil.resize((28,28), Image.LANCZOS)        # resize
    arr = np.asarray(pil).astype('float32') / 255.0 # normalize
    return arr.reshape(1,-1)

# Start webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    sys.exit(1)

print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    size = min(h,w) * 3 // 4           # bigger ROI
    cx, cy = w//2, h//2
    x1, y1 = cx - size//2, cy - size//2
    x2, y2 = cx + size//2, cy + size//2

    roi = frame[y1:y2, x1:x2]

    # Preprocess for model
    roi_resized = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    vec = preprocess_frame(roi_resized)
    pred = int(clf.predict(vec)[0])
    conf = float(clf.predict_proba(vec).max())

    # Draw rectangle & prediction
    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
    cv2.putText(frame, f"Pred: {pred} ({conf*100:.1f}%)",
                (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Digit Recognition (Press 'q' to quit)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
