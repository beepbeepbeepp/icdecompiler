#!/usr/bin/env python3
# Copyright 2026 Indonesia Chip Design Collaborative Center (ICDeC)
# Author: Muhammad Faudzan Abdullah
# SPDX-License-Identifier: Apache-2.0

"""
Build small models around things an importer can get wrong, or has to refuse.
Weights are random; none of these models classifies anything.

INT8:
  pool_same_int8.tflite     max pooling with "same" padding over an odd length
                            (15 -> 8), and layers without a bias
  relu6_int8.tflite         a ReLU6, which is not taken and has to be refused
                            instead of being dropped

float, for the Q8.8 path:
  gap_one_float.tflite      a global average over a length of one
  no_layers_float.tflite    no convolution and no dense layer at all
  saturating_float.tflite   one weight far outside the Q8.8 range

    python3 make_edge_models.py
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras

L, C = 15, 3


def write_int8(model, path):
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
    open(path, "wb").write(conv.convert())
    print("wrote", path)


def write_float(model, path):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    open(path, "wb").write(conv.convert())
    print("wrote", path)


keras.utils.set_random_seed(0)
inp = keras.Input(shape=(L, C))
x = keras.layers.Conv1D(6, 3, padding="same", use_bias=False, activation="relu")(inp)
x = keras.layers.MaxPooling1D(2, padding="same")(x)       # 15 -> 8
x = keras.layers.GlobalAveragePooling1D()(x)
out = keras.layers.Dense(4, use_bias=False)(x)
write_int8(keras.Model(inp, out), "pool_same_int8.tflite")

keras.utils.set_random_seed(1)
inp = keras.Input(shape=(L, C))
x = keras.layers.Conv1D(4, 3, padding="same")(inp)
x = keras.layers.ReLU(max_value=6.0)(x)
x = keras.layers.GlobalAveragePooling1D()(x)
out = keras.layers.Dense(2)(x)
write_int8(keras.Model(inp, out), "relu6_int8.tflite")

keras.utils.set_random_seed(2)
inp = keras.Input(shape=(4, C))
x = keras.layers.Conv1D(4, 4, activation="relu")(inp)     # 4 -> 1
x = keras.layers.GlobalAveragePooling1D()(x)
out = keras.layers.Dense(2)(x)
write_float(keras.Model(inp, out), "gap_one_float.tflite")

inp = keras.Input(shape=(8, C))
out = keras.layers.GlobalAveragePooling1D()(inp)
write_float(keras.Model(inp, out), "no_layers_float.tflite")

keras.utils.set_random_seed(3)
inp = keras.Input(shape=(8, C))
x = keras.layers.Conv1D(4, 3, padding="same", activation="relu")(inp)
x = keras.layers.GlobalAveragePooling1D()(x)
dense = keras.layers.Dense(2)
out = dense(x)
model = keras.Model(inp, out)
w, b = dense.get_weights()
w[0, 0] = 300.0                                            # Q8.8 ends near 128
dense.set_weights([w, b])
write_float(model, "saturating_float.tflite")
