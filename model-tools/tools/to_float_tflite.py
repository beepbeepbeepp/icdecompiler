#!/usr/bin/env python3
# Copyright 2026 Indonesia Chip Design Collaborative Center (ICDeC)
# Author: Muhammad Faudzan Abdullah
# SPDX-License-Identifier: Apache-2.0

"""
Convert a trained float model to a float TFLite file.

The Q8.8 path reads a float .tflite. This is the step that gets there from
what training leaves behind, a SavedModel directory or a .keras file, and it
is the only step of the Q8.8 path that needs TensorFlow. Nothing is quantized
here: the weights stay float32.

Usage:
    python3 to_float_tflite.py savedmodeldir -o model_float.tflite
    python3 to_float_tflite.py model.keras   -o model_float.tflite
"""

import argparse
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="SavedModel directory or .keras file")
    ap.add_argument("-o", "--out", required=True, help="the .tflite to write")
    args = ap.parse_args()

    try:
        import tensorflow as tf
    except ImportError:
        print("error: converting a SavedModel or a .keras file needs "
              "TensorFlow (pip install -r requirements-convert.txt), or "
              "convert the model where it was trained and pass the float "
              ".tflite instead")
        return 1

    if os.path.isdir(args.model):
        converter = tf.lite.TFLiteConverter.from_saved_model(args.model)
    else:
        converter = tf.lite.TFLiteConverter.from_keras_model(
            tf.keras.models.load_model(args.model))

    with open(args.out, "wb") as f:
        f.write(converter.convert())
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
