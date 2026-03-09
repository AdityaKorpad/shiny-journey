# backend/services/gradcam.py
import tensorflow as tf
import numpy as np
import cv2
import os


def generate_gradcam(
    model,
    image_array,
    raw_image,
    pred_index,
    output_path
):
    """
    Grad-CAM using the SAME logic as make_gradcam_heatmap()
    """

    # 🔹 Explicit layers (CRITICAL)
    preprocess = model.get_layer("sequential")
    backbone = model.get_layer("efficientnetv2-b0")
    gap = model.get_layer("global_average_pooling2d")
    bn = model.get_layer("batch_normalization")
    dense1 = model.get_layer("dense")
    dropout = model.get_layer("dropout")
    dense2 = model.get_layer("dense_1")

    img_tensor = tf.convert_to_tensor(image_array)

    with tf.GradientTape() as tape:
        x = preprocess(img_tensor, training=False)
        conv_outputs = backbone(x, training=False)
        tape.watch(conv_outputs)

        x = gap(conv_outputs)
        x = bn(x, training=False)
        x = dense1(x)
        x = dropout(x, training=False)
        preds = dense2(x)

        loss = tf.gather(preds, pred_index, axis=1)

    # 🔹 Gradients
    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

    heatmap = tf.maximum(heatmap, 0)
    denom = tf.reduce_max(heatmap)
    heatmap = tf.where(denom == 0, heatmap, heatmap / denom)

    heatmap = heatmap.numpy()

    # 🔹 Overlay
    heatmap = cv2.resize(heatmap, (224, 224))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(raw_image, 0.6, heatmap, 0.4, 0)

    cv2.imwrite(output_path, overlay)
