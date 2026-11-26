import torch
import cv2
import numpy as np
import os

ROOT = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(ROOT, "models", "digit_cnn_webcam.pth")

# ---------------- CNN Model ----------------
class CNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(1, 64, 3, 1, padding=1)
        self.bn1 = torch.nn.BatchNorm2d(64)
        self.conv2 = torch.nn.Conv2d(64, 128, 3, 1, padding=1)
        self.bn2 = torch.nn.BatchNorm2d(128)
        self.conv3 = torch.nn.Conv2d(128, 256, 3, 1, padding=1)
        self.bn3 = torch.nn.BatchNorm2d(256)
        self.pool = torch.nn.MaxPool2d(2)
        self.dropout1 = torch.nn.Dropout2d(0.25)
        self.fc1 = torch.nn.Linear(256*3*3, 256)
        self.dropout2 = torch.nn.Dropout2d(0.5)
        self.fc2 = torch.nn.Linear(256, 10)

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = torch.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)
        x = self.dropout1(x)
        x = torch.flatten(x,1)
        x = torch.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return torch.nn.functional.log_softmax(x, dim=1)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN().to(device)
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}, train first.")
model.load_state_dict(torch.load(MODEL_PATH,map_location=device))
model.eval()

print("✅ CNN model loaded")

# ---------------- Preprocessing ----------------
def preprocess_roi(roi):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5,5), 0)
    gray = cv2.bitwise_not(gray)
    _, thresh = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY)

    coords = cv2.findNonZero(thresh)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        digit = thresh[y:y+h, x:x+w]
    else:
        digit = thresh

    # Resize to 20x20 keeping aspect ratio
    h, w = digit.shape
    if h > w:
        new_h = 20
        new_w = max(1, int(w*20/h))
    else:
        new_w = 20
        new_h = max(1, int(h*20/w))
    resized = cv2.resize(digit, (new_w, new_h))

    # Pad to 28x28
    top = (28-new_h)//2
    bottom = 28-new_h-top
    left = (28-new_w)//2
    right = 28-new_w-left
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)

    # Normalize
    arr = np.array(padded)/255.0
    tensor = torch.tensor(arr, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    return tensor

# ---------------- Webcam ----------------
cap = cv2.VideoCapture(0)
if not cap.isOpened(): exit()
print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret: break

    h, w = frame.shape[:2]
    size = min(h,w)//2
    cx, cy = w//2, h//2
    x1, y1 = cx-size//2, cy-size//2
    x2, y2 = cx+size//2, cy+size//2
    roi = frame[y1:y2, x1:x2]

    tensor = preprocess_roi(roi)
    with torch.no_grad():
        output = model(tensor)
        pred = output.argmax(1).item()
        conf = output.exp().max().item()

    cv2.rectangle(frame, (x1,y1),(x2,y2),(0,255,0),2)
    cv2.putText(frame, f"{pred} ({conf*100:.1f}%)", (x1, y1-10),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
    cv2.imshow("CNN Webcam Digit", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
