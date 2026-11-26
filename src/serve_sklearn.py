# src/serve_sklearn.py
import os
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
from io import BytesIO
from PIL import Image
import base64

ROOT = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(ROOT, "models", "digit_sklearn.joblib")

app = FastAPI(title="Digit Recognition (sklearn)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None

@app.on_event("startup")
def load_model_on_startup():
    global model
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError("Model not found. Run src/train_sklearn.py first.")
    model = joblib.load(MODEL_PATH)
    print("Loaded sklearn model.")

class PredictRequest(BaseModel):
    image_base64: str

def preprocess_pil_to_vector(pil_img):
    # convert to L, resize to 28x28, normalize to 0-1, flatten to (784,)
    img = pil_img.convert('L').resize((28,28), Image.ANTIALIAS)
    arr = np.asarray(img).astype('float32') / 255.0
    # invert if background dark
    if arr.mean() < 0.5:
        arr = 1.0 - arr
    return arr.reshape(1, -1)

def b64_to_pil(b64string):
    if b64string.startswith('data:'):
        b64string = b64string.split(',',1)[1]
    decoded = base64.b64decode(b64string)
    return Image.open(BytesIO(decoded))

@app.post("/predict")
async def predict(req: PredictRequest):
    pil = b64_to_pil(req.image_base64)
    vec = preprocess_pil_to_vector(pil)
    preds = model.predict_proba(vec)
    label = int(model.predict(vec)[0])
    confidence = float(preds.max())
    return {"predicted": label, "confidence": confidence}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.serve_sklearn:app", host="0.0.0.0", port=8000, reload=True)
