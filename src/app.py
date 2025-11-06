
# src/app.py
## main api file of our project ;;

import os
# set TF logs before importing tensorflow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from fastapi import FastAPI, UploadFile, File, HTTPException
import numpy as np
from io import BytesIO
from PIL import Image
import json
import threading
import time
from datetime import datetime
import uuid
import shutil

app = FastAPI(
    title="Image Classification API",      ##here we are giving the title of our page
    description="Upload an image and get predicted class using trained CNN model",      ## description regarding what it does .
    version="1.0"
)

# -----------------------
# Config paths
# -----------------------

MODEL_PATH = "models/best_model.keras"       ## may be best_model.keras or another name , you can check this after complete training of your model. and check inside the new model folder
LABELS_PATH = "models/labels.json"              ##after completed training , manually create filde inside generated models folder (labels.json);

# New: folders to persist uploads and metadata
UPLOAD_FOLDER = "uploads"       ##upload folder used to store the images
DATA_FOLDER = "saved_data"      ## store the information of all uploaded images till now.
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DATA_FOLDER, exist_ok=True)

# -----------------------
# Lazy model loader (thread-safe)
# -----------------------

_model = None
_model_lock = threading.Lock()
_label_map = []

def load_label_map():
    global _label_map
    if os.path.exists(LABELS_PATH):
        try:
            with open(LABELS_PATH, "r") as f:
                _label_map = json.load(f)
        except Exception:
            _label_map = []
    else:
        _label_map = []

# initial attempt to load labels (no crash if absent)
load_label_map()

def get_model():
    """
    Thread-safe lazy loader. On first call it imports TF and loads the model.
    Subsequent calls return the cached model.
    """
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                try:
                    import tensorflow as tf
                except Exception as e:
                    raise RuntimeError(f"Failed to import TensorFlow: {e}")
                if not os.path.exists(MODEL_PATH):
                    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
                start = time.time()
                print(f"Loading model from {MODEL_PATH} ...")
                _model = tf.keras.models.load_model(MODEL_PATH)
                print(f"Model loaded in {time.time() - start:.2f}s")
    return _model

# -----------------------
# Utility: Preprocessing
# -----------------------

def preprocess_image_bytes(image_bytes, target_size=(32, 32)):
    """Convert uploaded image bytes to model-ready numpy array"""
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    image = image.resize(target_size)
    img_array = np.array(image) / 255.0  # normalize
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# -----------------------
# Helper: persist metadata
# -----------------------

def append_metadata(metadata, meta_filename="uploads_log.json"):
    meta_path = os.path.join(DATA_FOLDER, meta_filename)
    try:
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = []
    except Exception:
        data = []
    data.append(metadata)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

# -----------------------
# Prediction Endpoint
# -----------------------

@app.post("/predict/")
async def predict(file: UploadFile = File(...), top_k: int = 3):             ##  top_k: int = 3(3 is default value you can edit this after uploading an image ) this basically states the top 3 matched labels related to the uploaded image;;
    content = await file.read()

    # Validate file type
    if file.content_type.split('/')[0] != 'image':
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    # Save uploaded file to uploads/ with unique name
    try:
        # create a unique filename to avoid collisions
        ext = os.path.splitext(file.filename)[1] or ".jpg"
        unique_name = f"{datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:8]}{ext}"
        saved_path = os.path.join(UPLOAD_FOLDER, unique_name)
        # write bytes to disk
        with open(saved_path, "wb") as f:
            f.write(content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded file: {e}")

    # Preprocess
    try:
        x = preprocess_image_bytes(content, target_size=(32, 32))
    except Exception as e:
        # if preprocessing fails, delete saved file to avoid orphaned uploads (optional)
        try:
            os.remove(saved_path)
        except Exception:
            pass
        raise HTTPException(status_code=400, detail=f"Image processing error: {e}")

    # Get (or load) model
    try:
        model = get_model()
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model load/import failed: {e}")

    # Predict
    try:
        preds = model.predict(x)[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model prediction failed: {e}")

    # Top-K predictions
    top_idx = preds.argsort()[-top_k:][::-1]
    # reload labels if needed
    if not _label_map:
        load_label_map()
    results = [
        {
            "class_idx": int(i),
            "label": (_label_map[i] if _label_map and i < len(_label_map) else str(i)),
            "confidence": float(preds[i])
        }
        for i in top_idx
    ]

    # Prepare metadata and persist it
    metadata = {
        "original_filename": file.filename,
        "saved_filename": unique_name,
        "saved_path": saved_path,
        "predictions": results,
        "uploaded_at": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        append_metadata(metadata)
    except Exception as e:
        # Don't fail the whole request if logging fails; include warning in the response
        metadata["log_error"] = str(e)

    # Return prediction + metadata
    return {
        "message": "Image uploaded, saved, and analyzed successfully",
        "data": metadata
    }

# -----------------------
# Health & Version Check
# -----------------------
@app.get("/health")               ##check the  server(uvicorn is working or loading successfully or not );
def health():
    return {"status": "ok"}

# -----------------------
# Run (for local testing)
# -----------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.app:app", host="0.0.0.0", port=8000, reload=True)





