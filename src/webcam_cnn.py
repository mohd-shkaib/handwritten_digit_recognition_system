# # # import torch
# # # import torch.nn as nn
# # # import cv2
# # # import numpy as np
# # # from PIL import Image, ImageOps
# # # import os

# # # ROOT = os.path.dirname(os.path.dirname(__file__))
# # # MODEL_PATH = os.path.join(ROOT, "models", "digit_cnn.pth")

# # # # Define CNN (same as training)
# # # class CNN(nn.Module):
# # #     def __init__(self):
# # #         super(CNN, self).__init__()
# # #         self.conv1 = nn.Conv2d(1, 32, 3, 1)
# # #         self.conv2 = nn.Conv2d(32, 64, 3, 1)
# # #         self.dropout1 = nn.Dropout2d(0.25)
# # #         self.fc1 = nn.Linear(9216, 128)
# # #         self.dropout2 = nn.Dropout2d(0.5)
# # #         self.fc2 = nn.Linear(128, 10)

# # #     def forward(self, x):
# # #         x = self.conv1(x)
# # #         x = nn.functional.relu(x)
# # #         x = self.conv2(x)
# # #         x = nn.functional.relu(x)
# # #         x = nn.functional.max_pool2d(x, 2)
# # #         x = self.dropout1(x)
# # #         x = torch.flatten(x, 1)
# # #         x = self.fc1(x)
# # #         x = nn.functional.relu(x)
# # #         x = self.dropout2(x)
# # #         x = self.fc2(x)
# # #         return nn.functional.log_softmax(x, dim=1)

# # # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# # # model = CNN().to(device)
# # # model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
# # # model.eval()
# # # print("✅ CNN model loaded.")

# # # def preprocess_roi(roi):
# # #     pil = Image.fromarray(roi).convert('L')
# # #     pil = ImageOps.invert(pil)
# # #     pil = pil.resize((28,28))
# # #     arr = np.array(pil)/255.0
# # #     tensor = torch.tensor(arr, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
# # #     return tensor.to(device)

# # # # Webcam
# # # cap = cv2.VideoCapture(0)
# # # if not cap.isOpened():
# # #     print("Cannot open camera")
# # #     exit()

# # # print("Press 'q' to quit.")
# # # while True:
# # #     ret, frame = cap.read()
# # #     if not ret:
# # #         break

# # #     h, w = frame.shape[:2]
# # #     size = min(h,w)*3//4
# # #     cx, cy = w//2, h//2
# # #     x1, y1 = cx-size//2, cy-size//2
# # #     x2, y2 = cx+size//2, cy+size//2
# # #     roi = frame[y1:y2, x1:x2]
# # #     gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
# # #     tensor = preprocess_roi(gray)

# # #     with torch.no_grad():
# # #         output = model(tensor)
# # #         pred = output.argmax(1).item()
# # #         conf = output.exp().max().item()  # convert log-softmax to probability

# # #     cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
# # #     cv2.putText(frame, f"{pred} ({conf*100:.1f}%)", (x1, y1-10),
# # #                 cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
# # #     cv2.imshow("CNN Digit Recognition", frame)

# # #     if cv2.waitKey(1) & 0xFF == ord('q'):
# # #         break

# # # cap.release()
# # # cv2.destroyAllWindows()
















# # import torch, cv2, numpy as np
# # from PIL import Image, ImageOps
# # import os

# # ROOT = os.path.dirname(os.path.dirname(__file__))
# # MODEL_PATH = os.path.join(ROOT, "models", "digit_cnn.pth")

# # class CNN(torch.nn.Module):
# #     def __init__(self):
# #         super().__init__()
# #         self.conv1 = torch.nn.Conv2d(1,32,3,1)
# #         self.conv2 = torch.nn.Conv2d(32,64,3,1)
# #         self.dropout1 = torch.nn.Dropout2d(0.25)
# #         self.fc1 = torch.nn.Linear(9216,128)
# #         self.dropout2 = torch.nn.Dropout2d(0.5)
# #         self.fc2 = torch.nn.Linear(128,10)
# #     def forward(self,x):
# #         x = torch.nn.functional.relu(self.conv1(x))
# #         x = torch.nn.functional.relu(self.conv2(x))
# #         x = torch.nn.functional.max_pool2d(x,2)
# #         x = self.dropout1(x)
# #         x = torch.flatten(x,1)
# #         x = torch.nn.functional.relu(self.fc1(x))
# #         x = self.dropout2(x)
# #         x = self.fc2(x)
# #         return torch.nn.functional.log_softmax(x, dim=1)

# # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# # model = CNN().to(device)
# # model.load_state_dict(torch.load(MODEL_PATH,map_location=device))
# # model.eval()
# # print("✅ CNN model loaded")

# # def preprocess_roi(roi):
# #     pil = Image.fromarray(roi).convert('L')
# #     pil = ImageOps.invert(pil)
# #     pil = pil.resize((28,28))
# #     arr = np.array(pil)/255.0
# #     tensor = torch.tensor(arr,dtype=torch.float32).unsqueeze(0).unsqueeze(0)
# #     return tensor.to(device)

# # cap = cv2.VideoCapture(0)
# # if not cap.isOpened(): exit()
# # while True:
# #     ret, frame = cap.read()
# #     if not ret: break
# #     h,w = frame.shape[:2]
# #     size = min(h,w)*3//4
# #     cx,cy = w//2,h//2
# #     x1,y1 = cx-size//2,cy-size//2
# #     x2,y2 = cx+size//2,cy+size//2
# #     roi = frame[y1:y2,x1:x2]
# #     gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
# #     tensor = preprocess_roi(gray)
# #     with torch.no_grad():
# #         output = model(tensor)
# #         pred = output.argmax(1).item()
# #         conf = output.exp().max().item()
# #     cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
# #     cv2.putText(frame,f"{pred} ({conf*100:.1f}%)",(x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
# #     cv2.imshow("CNN Digit Recognition",frame)
# #     if cv2.waitKey(1)&0xFF==ord('q'): break
# # cap.release()
# # cv2.destroyAllWindows()






















# import torch, cv2, numpy as np
# from PIL import Image, ImageOps
# import os

# # Paths
# ROOT = os.path.dirname(os.path.dirname(__file__))
# MODEL_PATH = os.path.join(ROOT, "models", "digit_cnn.pth")

# # Stronger CNN (same as training)
# class CNN(torch.nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.conv1 = torch.nn.Conv2d(1,64,3,1)
#         self.conv2 = torch.nn.Conv2d(64,128,3,1)
#         self.dropout1 = torch.nn.Dropout2d(0.25)
#         self.fc1 = torch.nn.Linear(128*5*5,256)
#         self.dropout2 = torch.nn.Dropout2d(0.5)
#         self.fc2 = torch.nn.Linear(256,10)

#     def forward(self,x):
#         x = torch.nn.functional.relu(self.conv1(x))
#         x = torch.nn.functional.relu(self.conv2(x))
#         x = torch.nn.functional.max_pool2d(x,2)
#         x = self.dropout1(x)
#         x = torch.flatten(x,1)
#         x = torch.nn.functional.relu(self.fc1(x))
#         x = self.dropout2(x)
#         x = self.fc2(x)
#         return torch.nn.functional.log_softmax(x, dim=1)

# # Device and model
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = CNN().to(device)
# if not os.path.exists(MODEL_PATH):
#     raise FileNotFoundError(f"Model not found at {MODEL_PATH}, train first.")
# model.load_state_dict(torch.load(MODEL_PATH,map_location=device))
# model.eval()
# print("✅ CNN model loaded")

# # ---------------- Preprocessing function ----------------
# def preprocess_roi(roi):
#     """
#     Convert webcam ROI to MNIST-like input:
#     - grayscale
#     - invert colors
#     - resize with aspect ratio
#     - pad to 28x28
#     """
#     gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
#     gray = cv2.bitwise_not(gray)

#     # Resize while keeping aspect ratio
#     h, w = gray.shape
#     if h > w:
#         new_h = 20
#         new_w = int(w * (20 / h))
#     else:
#         new_w = 20
#         new_h = int(h * (20 / w))
#     resized = cv2.resize(gray, (new_w, new_h))

#     # Pad to 28x28
#     top = (28 - new_h) // 2
#     bottom = 28 - new_h - top
#     left = (28 - new_w) // 2
#     right = 28 - new_w - left
#     padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)

#     arr = np.array(padded)/255.0
#     tensor = torch.tensor(arr,dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
#     return tensor

# # ---------------- Webcam capture ----------------
# cap = cv2.VideoCapture(0)
# if not cap.isOpened():
#     print("Cannot open camera")
#     exit()

# print("Press 'q' to quit")
# while True:
#     ret, frame = cap.read()
#     if not ret: break

#     h, w = frame.shape[:2]
#     # Smaller ROI centered
#     size = min(h, w)//2
#     cx, cy = w//2, h//2
#     x1, y1 = cx-size//2, cy-size//2
#     x2, y2 = cx+size//2, cy+size//2
#     roi = frame[y1:y2, x1:x2]

#     tensor = preprocess_roi(roi)
#     with torch.no_grad():
#         output = model(tensor)
#         pred = output.argmax(1).item()
#         conf = output.exp().max().item()

#     cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
#     cv2.putText(frame,f"{pred} ({conf*100:.1f}%)",(x1,y1-10),
#                 cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
#     cv2.imshow("CNN Digit Recognition",frame)

#     if cv2.waitKey(1)&0xFF==ord('q'): break

# cap.release()
# cv2.destroyAllWindows()















import torch
import cv2
import numpy as np
import os

# ---------------- Paths ----------------
ROOT = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(ROOT, "models", "digit_cnn.pth")

# ---------------- CNN Model (matches training) ----------------
class CNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(1, 64, 3, 1)
        self.conv2 = torch.nn.Conv2d(64, 128, 3, 1)
        self.dropout1 = torch.nn.Dropout2d(0.25)
        self.fc1 = torch.nn.Linear(128*12*12, 256)  # hardcoded to match trained model
        self.dropout2 = torch.nn.Dropout2d(0.5)
        self.fc2 = torch.nn.Linear(256, 10)

    def forward(self, x):
        x = torch.nn.functional.relu(self.conv1(x))
        x = torch.nn.functional.relu(self.conv2(x))
        x = torch.nn.functional.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = torch.nn.functional.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return torch.nn.functional.log_softmax(x, dim=1)

# ---------------- Device ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN().to(device)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}, train first.")

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
print("✅ CNN model loaded")

# ---------------- Preprocessing function ----------------
def preprocess_roi(roi):
    """
    Convert webcam ROI to MNIST-like input:
    - grayscale
    - invert colors
    - resize with aspect ratio
    - pad to 28x28
    """
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.bitwise_not(gray)

    # Resize while keeping aspect ratio
    h, w = gray.shape
    if h > w:
        new_h = 20
        new_w = int(w * (20 / h))
    else:
        new_w = 20
        new_h = int(h * (20 / w))
    resized = cv2.resize(gray, (new_w, new_h))

    # Pad to 28x28
    top = (28 - new_h) // 2
    bottom = 28 - new_h - top
    left = (28 - new_w) // 2
    right = 28 - new_w - left
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)

    arr = np.array(padded) / 255.0
    tensor = torch.tensor(arr, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    return tensor

# ---------------- Webcam capture ----------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

print("Press 'q' to quit")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    # Smaller ROI centered
    size = min(h, w) // 2
    cx, cy = w // 2, h // 2
    x1, y1 = cx - size // 2, cy - size // 2
    x2, y2 = cx + size // 2, cy + size // 2
    roi = frame[y1:y2, x1:x2]

    tensor = preprocess_roi(roi)
    with torch.no_grad():
        output = model(tensor)
        pred = output.argmax(1).item()
        conf = output.exp().max().item()

    # Draw ROI and prediction
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, f"{pred} ({conf*100:.1f}%)", (x1, y1-10),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("CNN Digit Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
