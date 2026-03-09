# backend/services/router.py
import tensorflow as tf
import numpy as np
from backend.utils.image_utils import preprocess_for_router

IMAGE_TYPE_MODEL_PATH = "backend/models/image_type_classifier.keras"

print("🧠 Loading Image-Type Classifier...")
image_type_model = tf.keras.models.load_model(IMAGE_TYPE_MODEL_PATH)

# ⚠️ MUST MATCH TRAINING FOLDER ORDER EXACTLY
# Example training folders:
# raw_dataset/
# ├── brain
# └── breast
CLASS_NAMES = ["brain", "breast"]

def detect_image_type(image_path: str):
    img = preprocess_for_router(image_path)

    preds = image_type_model.predict(img)

    # ---- DEBUG (keep for now) ----
    print("🧭 ROUTER RAW PREDICTION:", preds)
    # --------------------------------

    # Case 1: softmax (2 units)
    if preds.shape[-1] == 2:
        class_index = int(np.argmax(preds[0]))
        confidence = float(np.max(preds[0]))

    # Case 2: sigmoid (1 unit)
    else:
        prob = float(preds[0][0])
        class_index = 1 if prob >= 0.5 else 0
        confidence = prob if class_index == 1 else 1 - prob

    return {
        "image_type": CLASS_NAMES[class_index],
        "confidence": confidence
    }
