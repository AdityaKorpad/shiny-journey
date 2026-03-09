# backend/services/predictor.py
import tensorflow as tf
import numpy as np
import os
import cv2

from backend.utils.image_utils import preprocess_for_cancer
from backend.services.gradcam import generate_gradcam
from backend.services.explainability import generate_explanation
from backend.services.router import detect_image_type

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "..", "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

BRAIN_MODEL_PATH = os.path.join(MODELS_DIR, "brain_model.keras")
BREAST_MODEL_PATH = os.path.join(MODELS_DIR, "breast_model.keras")

print("🧠 Loading Brain Model from:", BRAIN_MODEL_PATH)
print("🩺 Loading Breast Model from:", BREAST_MODEL_PATH)

brain_model = tf.keras.models.load_model(BRAIN_MODEL_PATH)
breast_model = tf.keras.models.load_model(BREAST_MODEL_PATH)

# MUST MATCH TRAINING CLASS ORDER
BRAIN_CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]
BREAST_CLASSES = ["benign", "malignant", "normal"]

def predict_cancer(image_path: str):
    # 1️⃣ Detect image type
    routing = detect_image_type(image_path)
    print("ROUTER OUTPUT:", routing)

    if routing["confidence"] < 0.80:
        return {
            "status": "uncertain",
            "message": "Unable to confidently detect image type.",
            "routing": routing
        }

    # 2️⃣ Load raw image for Grad-CAM
    raw_image = cv2.imread(image_path)
    raw_image = cv2.resize(raw_image, (224, 224))

    # 3️⃣ Preprocess for cancer model
    image_array = preprocess_for_cancer(image_path)

    # 4️⃣ Route to correct model
    if routing["image_type"] == "brain":
        model = brain_model
        class_names = BRAIN_CLASSES
        cancer_type = "brain"

    elif routing["image_type"] == "breast":
        model = breast_model
        class_names = BREAST_CLASSES
        cancer_type = "breast"

    else:
        raise ValueError("Unsupported image type")

    # 5️⃣ Prediction
    preds = model.predict(image_array)
    class_index = int(np.argmax(preds[0]))
    prediction = class_names[class_index]
    confidence = float(preds[0][class_index])

    # 6️⃣ Grad-CAM
    gradcam_path = os.path.join(
        OUTPUT_DIR,
        f"gradcam_{cancer_type}_{os.path.basename(image_path)}"
    )

    generate_gradcam(
        model=model,
        image_array=image_array,
        raw_image=raw_image,
        pred_index=class_index,
        output_path=gradcam_path
    )

    # 7️⃣ Explanation
    explanation = generate_explanation(
        cancer_type=cancer_type,
        prediction=prediction,
        confidence=confidence
    )

    return {
        "status": "success",
        "image_type": routing["image_type"],
        "routing_confidence": round(routing["confidence"], 2),
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "gradcam_image": f"http://127.0.0.1:8000/download/gradcam/{os.path.basename(gradcam_path)}",
        "explainability": explanation
    }
