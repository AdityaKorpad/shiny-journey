# backend/utils/image_utils.py
import tensorflow as tf
import numpy as np

IMG_SIZE = 224

def preprocess_for_router(path):
    img = tf.keras.preprocessing.image.load_img(
        path, target_size=(IMG_SIZE, IMG_SIZE)
    )
    img = tf.keras.preprocessing.image.img_to_array(img)
    img = np.expand_dims(img, axis=0)
    return tf.keras.applications.efficientnet_v2.preprocess_input(img)

def preprocess_for_cancer(path):
    img = tf.keras.preprocessing.image.load_img(
        path, target_size=(IMG_SIZE, IMG_SIZE)
    )
    img = tf.keras.preprocessing.image.img_to_array(img)
    img = np.expand_dims(img, axis=0)
    return tf.keras.applications.efficientnet_v2.preprocess_input(img)
