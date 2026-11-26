# import torch, os, base64, numpy as np
# from fastapi import FastAPI
# from fastapi.middleware.cors import CORSMiddleware
# from pydantic import BaseModel
# from io import BytesIO
# from PIL import Image, ImageOps

# ROOT = os.path.dirname(os.path.dirname(__file__))
# MODEL_PATH = os.path.join(ROOT,"models","digit_cnn.pth")

# class CNN(torch.nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.conv1 = torch.nn.Conv2d(1,32,3,1)
#         self.conv2 = torch.nn.Conv2d(32,64,3,1)
#         self.dropout1 = torch.nn.Dropout2d(0.25)
#         self.fc1 = torch.nn.Linear(9216,128)
#         self.dropout2 = torch.nn.Dropout2d(0.5)
#         self.fc2 = torch.nn.Linear(128,10)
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

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = CNN().to(device)
# model.load_state_dict(torch.load(MODEL_PATH,map_location=device))
# model.eval()

# app = FastAPI()
# app.add_middleware(CORSMiddleware,allow_origins=["*"],allow_methods=["*"],allow_headers=["*"])

# class PredictRequest(BaseModel):
#     image_base64: str

# def preprocess_pil(img):
#     img = img.convert('L')
#     img = ImageOps.invert(img)
#     img = img.resize((28,28))
#     arr = np.array(img)/255.0
#     tensor = torch.tensor(arr,dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
#     return tensor

# @app.post("/predict")
# def predict(req: PredictRequest):
#     b64 = req.image_base64.split(",")[-1]
#     img = Image.open(BytesIO(base64.b64decode(b64)))
#     tensor = preprocess_pil(img)
#     with torch.no_grad():
#         output = model(tensor)
#         pred = int(output.argmax(1).item())
#         conf = float(output.exp().max().item())
#     return {"predicted": pred,"confidence": conf}




















import torch, os, base64, numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from io import BytesIO
from PIL import Image, ImageOps

# ---------------- Paths ----------------
ROOT = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(ROOT, "models", "digit_cnn.pth")

# ---------------- CNN Model ----------------
class CNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(1,64,3,1)
        self.conv2 = torch.nn.Conv2d(64,128,3,1)
        self.dropout1 = torch.nn.Dropout2d(0.25)
        self.fc1 = torch.nn.Linear(128*5*5,256)
        self.dropout2 = torch.nn.Dropout2d(0.5)
        self.fc2 = torch.nn.Linear(256,10)

    def forward(self,x):
        x = torch.nn.functional.relu(self.conv1(x))
        x = torch.nn.functional.relu(self.conv2(x))
        x = torch.nn.functional.max_pool2d(x,2)
        x = self.dropout1(x)
        x = torch.flatten(x,1)
        x = torch.nn.functional.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return torch.nn.functional.log_softmax(x, dim=1)

# ---------------- Device and load model ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN().to(device)
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}, train first.")
model.load_state_dict(torch.load(MODEL_PATH,map_location=device))
model.eval()
print("✅ CNN model loaded")

# ---------------- FastAPI setup ----------------
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ---------------- Request model ----------------
class PredictRequest(BaseModel):
    image_base64: str

# ---------------- Preprocessing function ----------------
def preprocess_pil(img):
    """
    Preprocess PIL image for CNN:
    - convert to grayscale
    - invert colors
    - resize keeping aspect ratio
    - pad to 28x28
    """
    img = img.convert('L')
    img = ImageOps.invert(img)

    w, h = img.size
    if h > w:
        new_h = 20
        new_w = int(w * (20 / h))
    else:
        new_w = 20
        new_h = int(h * (20 / w))
    img = img.resize((new_w, new_h), Image.ANTIALIAS)

    top = (28 - new_h)//2
    bottom = 28 - new_h - top
    left = (28 - new_w)//2
    right = 28 - new_w - left
    img = ImageOps.expand(img, border=(left, top, right, bottom), fill=0)

    arr = np.array(img)/255.0
    tensor = torch.tensor(arr, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    return tensor

# ---------------- API Endpoint ----------------
@app.post("/predict")
def predict(req: PredictRequest):
    b64 = req.image_base64.split(",")[-1]
    img = Image.open(BytesIO(base64.b64decode(b64)))
    tensor = preprocess_pil(img)
    with torch.no_grad():
        output = model(tensor)
        pred = int(output.argmax(1).item())
        conf = float(output.exp().max().item())
    return {"predicted": pred, "confidence": conf}
