import io
import json
import os
import time
from collections import deque
from datetime import datetime, timezone
import numpy as np
import onnxruntime as ort
import requests
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

IMG_SIZE = 224
DEFAULT_WEBHOOK = os.getenv("WEBHOOK_URL", "https://httpbin.org/post")
DEVICE_ID = os.getenv("DEVICE_ID", "site-gate-edge-01")
SITE_NAME = os.getenv("SITE_NAME", "Pune Commercial Tower - Gate 2")

with open("site_labels.json", encoding="utf-8") as f:
    LABELS = json.load(f)

SESSION = ort.InferenceSession("site_classifier.onnx", providers=["CPUExecutionProvider"])
HISTORY = deque(maxlen=20)

app = FastAPI(title="SiteEdge AI - Construction Gate Material Verification")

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

@app.get("/")
def serve_ui():
    return FileResponse("index.html")

@app.get("/health")
def health():
    return {"status": "online", "device_id": DEVICE_ID, "site_name": SITE_NAME, "classes": LABELS}

@app.get("/history")
def get_history():
    return list(HISTORY)

@app.post("/classify-and-alert")
async def classify_and_alert(
    file: UploadFile = File(...),
    threshold: float = Form(0.70),
    webhook_url: str = Form(DEFAULT_WEBHOOK),
):
    raw = await file.read()
    t0 = time.perf_counter()
    inp = preprocess(raw)
    logits = SESSION.run(["logits"], {"input": inp})[0]
    probs = softmax(logits)[0]
    inference_ms = round((time.perf_counter() - t0) * 1000, 1)

    idx = int(np.argmax(probs))
    confidence = round(float(probs[idx]), 4)
    predicted_class = LABELS[idx]
    all_scores = {LABELS[i]: round(float(probs[i]), 4) for i in range(len(LABELS))}

    alert_dispatched = False
    webhook_status = None
    webhook_error = None
    gate_status = "AUTO_VERIFIED" if confidence >= threshold else "MANUAL_CHECK_REQUIRED"

    payload = {
        "site_name": SITE_NAME,
        "device_id": DEVICE_ID,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "material_class": predicted_class,
        "confidence": confidence,
        "threshold": threshold,
        "gate_status": gate_status,
        "inference_ms": inference_ms,
        "filename": file.filename,
    }

    if confidence >= threshold and webhook_url.strip():
        try:
            resp = requests.post(webhook_url.strip(), json=payload, timeout=5)
            webhook_status = resp.status_code
            alert_dispatched = 200 <= resp.status_code < 300
        except Exception as exc:
            webhook_error = str(exc)

    result = {
        "prediction": payload,
        "all_scores": all_scores,
        "alert_dispatched": alert_dispatched,
        "webhook_url": webhook_url.strip(),
        "webhook_status": webhook_status,
        "webhook_error": webhook_error,
    }
    HISTORY.appendleft(result)
    return result
