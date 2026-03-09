import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

MODEL_PATH = "cancer_type_classifier.h5"
IMG_SIZE = 224

# FINAL, VERIFIED CLASS MAP
CANCER_TYPES = {
    0: "Brain Cancer",
    1: "Breast Cancer",
    2: "Lung Cancer",
    3: "Normal (No Cancer Detected)",
    4: "Skin Cancer"
}

model = tf.keras.models.load_model(MODEL_PATH)

def predict_and_route(img_path):
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    preds = model.predict(img_array)
    idx = int(np.argmax(preds))
    confidence = float(preds[0][idx])

    cancer_type = CANCER_TYPES[idx]

    print("\n🧠 DETECTION RESULT")
    print("━━━━━━━━━━━━━━━━━━━━")
    print("Detected Type :", cancer_type)
    print("Confidence    :", round(confidence, 2))

    THRESHOLD = 0.5

    print("\n🧠 DETECTION RESULT")
    print("━━━━━━━━━━━━━━━━━━━━")
    print("Detected Type :", cancer_type)
    print("Confidence    :", round(confidence, 2))

    if confidence < THRESHOLD:
        print("⚠ Low confidence prediction")
        print("➡ Sending image for multi-model evaluation / manual review")
    else:
        if idx == 0:
            print("➡ Routing → Brain Tumor Detection Model")
        elif idx == 1:
            print("➡ Routing → Breast Cancer Detection Model")
        elif idx == 2:
            print("➡ Routing → Lung Cancer Detection Model")
        elif idx == 3:
            print("✅ No cancer detected — normal scan")
        elif idx == 4:
            print("➡ Routing → Skin Cancer Classification Model")


if __name__ == "__main__":
    predict_and_route("sample_test_image.png")
