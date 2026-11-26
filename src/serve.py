# # src/serve.py
# import os
# from fastapi import FastAPI, UploadFile, File, Form
# from pydantic import BaseModel
# from fastapi.middleware.cors import CORSMiddleware
# from tensorflow.keras.models import load_model
# import numpy as np
# from src.utils import prepare_image_from_base64
# from PIL import Image
# import uvicorn
# import base64

# MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'digit_model.h5')

# app = FastAPI(title="Digit Recognition API")

# # Allow frontend on localhost:8080 or other origins
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],  # set to specific origin in production
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# model = None

# @app.on_event("startup")
# def load_the_model():
#     global model
#     print("Loading model from", MODEL_PATH)
#     model = load_model(MODEL_PATH)
#     print("Model loaded.")

# class PredictRequest(BaseModel):
#     image_base64: str

# @app.post("/predict")
# async def predict_base64(req: PredictRequest):
#     arr = prepare_image_from_base64(req.image_base64)  # shape (1,28,28,1)
#     preds = model.predict(arr)
#     label = int(np.argmax(preds, axis=1)[0])
#     confidence = float(np.max(preds))
#     return {"predicted": label, "confidence": confidence}

# @app.post("/predict_file")
# async def predict_file(file: UploadFile = File(...)):
#     # Accepts raw image file upload
#     contents = await file.read()
#     b64 = base64.b64encode(contents).decode('utf-8')
#     arr = prepare_image_from_base64("data:image/png;base64," + b64)
#     preds = model.predict(arr)
#     label = int(np.argmax(preds, axis=1)[0])
#     confidence = float(np.max(preds))
#     return {"predicted": label, "confidence": confidence}

# if __name__ == "__main__":
#     uvicorn.run("src.serve:app", host="0.0.0.0", port=8000, reload=True)





















# src/serve.py
import os
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.models import load_model
import numpy as np
from src.utils import prepare_image_from_base64
import uvicorn
import base64

ROOT = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(ROOT, 'models', 'digit_model.h5')

app = FastAPI(title="Digit Recognition API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # in production, restrict this
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None

@app.on_event("startup")
def load_the_model():
    global model
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model file not found at {MODEL_PATH}. Train first with `python src/train.py`.")
    print("Loading model from", MODEL_PATH)
    model = load_model(MODEL_PATH)
    print("Model loaded.")

class PredictRequest(BaseModel):
    image_base64: str

@app.post("/predict")
async def predict_base64(req: PredictRequest):
    arr = prepare_image_from_base64(req.image_base64)
    preds = model.predict(arr)
    label = int(np.argmax(preds, axis=1)[0])
    confidence = float(np.max(preds))
    return {"predicted": label, "confidence": confidence}

@app.post("/predict_file")
async def predict_file(file: UploadFile = File(...)):
    contents = await file.read()
    b64 = base64.b64encode(contents).decode('utf-8')
    arr = prepare_image_from_base64("data:image/png;base64," + b64)
    preds = model.predict(arr)
    label = int(np.argmax(preds, axis=1)[0])
    confidence = float(np.max(preds))
    return {"predicted": label, "confidence": confidence}

if __name__ == "__main__":
    uvicorn.run("src.serve:app", host="0.0.0.0", port=8000, reload=True)
