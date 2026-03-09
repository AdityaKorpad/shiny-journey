import tensorflow as tf
import numpy as np

def make_gradcam_heatmap(img_array, model, pred_index):
    img_tensor = tf.convert_to_tensor(img_array)

    preprocess = model.get_layer("sequential")
    backbone = model.get_layer("efficientnetv2-b0")
    gap = model.get_layer("global_average_pooling2d")
    bn = model.get_layer("batch_normalization")
    dense1 = model.get_layer("dense")
    dropout = model.get_layer("dropout")
    dense2 = model.get_layer("dense_1")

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

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

    heatmap = tf.maximum(heatmap, 0)
    denom = tf.reduce_max(heatmap)
    heatmap = tf.where(denom == 0, heatmap, heatmap / denom)

    return heatmap.numpy()

