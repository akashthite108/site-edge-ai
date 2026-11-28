import io
import json
import os
from datetime import datetime, timezone
import numpy as np
import onnxruntime as ort
import requests
from fastapi import FastAPI, File, UploadFile
from PIL import Image

IMG_SIZE = 224
WEBHOOK_URL = os.getenv("WEBHOOK_URL", "https://httpbin.org/post")
DEVICE_ID = os.getenv("DEVICE_ID", "local-edge-01")

with open("labels.json") as f:
    LABELS = json.load(f)

SESSION = ort.InferenceSession("retail_classifier.onnx", providers=["CPUExecutionProvider"])
app = FastAPI(title="Retail Edge Classifier + Webhook Alert")

def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)

def preprocess(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1))[np.newaxis, :]

@app.post("/classify-and-alert")
async def classify_and_alert(file: UploadFile = File(...)):
    raw = await file.read()
    inp = preprocess(raw)
    logits = SESSION.run(["logits"], {"input": inp})[0]
    probs = softmax(logits)[0]
    idx = int(np.argmax(probs))

    payload = {
        "device_id": DEVICE_ID,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "predicted_class": LABELS[idx],
        "confidence": round(float(probs[idx]), 4),
        "filename": file.filename,
    }

    webhook_status = None
    webhook_error = None
    try:
        resp = requests.post(WEBHOOK_URL, json=payload, timeout=5)
        webhook_status = resp.status_code
    except Exception as exc:
        webhook_error = str(exc)

    return {
        "prediction": payload,
        "webhook_url": WEBHOOK_URL,
        "webhook_status": webhook_status,
        "webhook_error": webhook_error,
    }
