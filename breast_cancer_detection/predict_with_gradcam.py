import tensorflow as tf
import numpy as np
import cv2
import os

from gradcam_utils import make_gradcam_heatmap

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "breast_model.keras")
IMAGE_PATH = os.path.join(BASE_DIR, "..", "test_breast_image.png")

IMG_SIZE = 224
CLASS_NAMES = ["benign", "malignant", "normal"]

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------
model = tf.keras.models.load_model(MODEL_PATH)

# -------------------------------------------------
# LOAD IMAGE
# -------------------------------------------------
img = tf.keras.utils.load_img(IMAGE_PATH, target_size=(IMG_SIZE, IMG_SIZE))
img_array = tf.keras.utils.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)

# -------------------------------------------------
# PREDICTION
# -------------------------------------------------
preds = model.predict(img_array)
pred_index = np.argmax(preds)
confidence = preds[0][pred_index]

print("\n🩺 BREAST CANCER ANALYSIS")
print("━━━━━━━━━━━━━━━━━━━━━━")
print(f"Detected Type : {CLASS_NAMES[pred_index]}")
print(f"Confidence    : {confidence:.2f}")

# -------------------------------------------------
# GRAD-CAM
# -------------------------------------------------
heatmap = make_gradcam_heatmap(img_array, model, pred_index)

# Overlay
original = cv2.imread(IMAGE_PATH)
original = cv2.resize(original, (IMG_SIZE, IMG_SIZE))

heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
heatmap = np.uint8(255 * heatmap)
heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

overlay = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)

out_path = os.path.join(BASE_DIR, "breast_gradcam_result.jpg")
cv2.imwrite(out_path, overlay)

print(f"🩻 Grad-CAM saved → {out_path}")
