#!/usr/bin/env python3
# Copyright 2026 Indonesia Chip Design Collaborative Center (ICDeC)
# Author: Muhammad Faudzan Abdullah
# SPDX-License-Identifier: Apache-2.0

"""
Build a tiny 1D-CNN whose global average pooling sees as many time steps as
channels (8 and 8), then quantize it to INT8. With a square input the shapes
alone do not say which axis is averaged, so this is the model that tells an
importer reading the axis apart from one guessing it. Weights are random.

    python3 make_mean_square.py
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras

L, C = 16, 3

keras.utils.set_random_seed(0)

inp = keras.Input(shape=(L, C))
x = keras.layers.Conv1D(8, 3, strides=2, padding="same", activation="relu")(inp)
x = keras.layers.GlobalAveragePooling1D()(x)          # [1, 8, 8] -> [1, 8]
out = keras.layers.Dense(4)(x)

model = keras.Model(inp, out)

rng = np.random.default_rng(0)


def representative():
    for _ in range(64):
        yield [rng.normal(0, 1, (1, L, C)).astype(np.float32)]


conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = representative
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.int8
conv.inference_output_type = tf.int8

open("mean_square_int8.tflite", "wb").write(conv.convert())
print("wrote mean_square_int8.tflite")
