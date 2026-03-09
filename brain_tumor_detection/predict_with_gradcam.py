import tensorflow as tf
import numpy as np
import cv2
import os
from gradcam_utils import make_gradcam_heatmap

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "brain_model.keras")
IMAGE_PATH = os.path.join(BASE_DIR, "..", "test_image.jpg")

IMG_SIZE = 224
CLASS_NAMES = ["glioma", "meningioma", "pituitary", "no_tumor"]

# Load model
model = tf.keras.models.load_model(MODEL_PATH)

# Load & preprocess image
img = tf.keras.preprocessing.image.load_img(
    IMAGE_PATH, target_size=(IMG_SIZE, IMG_SIZE)
)
img_array = tf.keras.preprocessing.image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = tf.keras.applications.efficientnet_v2.preprocess_input(img_array)

# Prediction
preds = model.predict(img_array)
pred_index = int(np.argmax(preds[0]))
confidence = float(preds[0][pred_index])

print("\n🧠 BRAIN TUMOR ANALYSIS")
print("━━━━━━━━━━━━━━━━━━━━━━")
print(f"Detected Type : {CLASS_NAMES[pred_index]}")
print(f"Confidence    : {confidence:.2f}")

# Grad-CAM
heatmap = make_gradcam_heatmap(img_array, model, pred_index)

# Overlay
original = cv2.imread(IMAGE_PATH)
original = cv2.resize(original, (IMG_SIZE, IMG_SIZE))

heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
heatmap = np.uint8(255 * heatmap)
heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

overlay = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)

out_path = os.path.join(BASE_DIR, "brain_gradcam_result.jpg")
cv2.imwrite(out_path, overlay)

print(f"🩻 Grad-CAM saved → {out_path}")
