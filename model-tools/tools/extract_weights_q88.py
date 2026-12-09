#!/usr/bin/env python3
# Copyright 2026 Indonesia Chip Design Collaborative Center (ICDeC)
# Author: Muhammad Faudzan Abdullah
# SPDX-License-Identifier: Apache-2.0

"""
Extract Q8.8 weights from a float TFLite model into C source.

Q8.8 is what the systolic array driver expects: int16 inputs, int32
accumulators. Starting from the float model avoids the double rounding that
converting from an INT8 model would introduce.

BatchNorm does not appear here: the TFLite converter has already folded it
into the preceding convolution.

Weights and activations are Q8.8 (int16). Biases are Q16.16 (int32) so they can
be added straight into the accumulator without a shift. What the model returns
is Q8.8 as well, so final values beyond its range, about -128 to 128, saturate
there.

A weight or a bias that does not fit is clamped, and each layer where that
happens is reported on stderr: such a model no longer computes what the float
model does.

Usage:
    python3 extract_weights_q88.py model_float.tflite -o har_weights --prefix har
"""

import argparse
import os
import sys

import numpy as np
from c_arrays import c_array, dims_of
from float_layers import read_layers, Unsupported


Q88_SCALE = 256          # 2^8
Q1616_SCALE = 65536      # 2^16


def to_q88(x):
    """Round a float array to Q8.8, saturating at the int16 range."""
    q = np.round(np.asarray(x) * Q88_SCALE)
    over = int(np.sum((q > 32767) | (q < -32768)))
    return np.clip(q, -32768, 32767).astype(np.int16), over


def to_q1616(x):
    q = np.round(np.asarray(x) * Q1616_SCALE)
    over = int(np.sum((q > 2**31 - 1) | (q < -2**31)))
    return np.clip(q, -(2**31), 2**31 - 1).astype(np.int32), over


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="float .tflite model")
    ap.add_argument("-o", "--out", required=True, help="output prefix, no extension")
    ap.add_argument("--prefix", default=None, help="C symbol prefix")
    args = ap.parse_args()

    prefix = args.prefix or args.out.replace("-", "_")
    try:
        _, _, model_layers = read_layers(args.model)
    except Unsupported as why:
        print(f"error: {why}")
        return 1

    # conv1, conv2, ... and fc1, fc2, ... in model order; the other layers
    # have no weights
    layers = []
    counts = {"conv1d": 0, "dense": 0}
    for kind, cfg in model_layers:
        if kind in counts:
            counts[kind] += 1
            stem, label = ("conv", "conv") if kind == "conv1d" else ("fc", "dense")
            layers.append((f"{stem}{counts[kind]}", label, cfg["w"], cfg["b"]))

    src = [f"/* Q8.8 weights generated from {args.model}. Do not edit by hand. */",
            "", f'#include "{os.path.basename(args.out)}.h"', ""]
    hdr = [f"/* Q8.8 weights generated from {args.model}. Do not edit by hand. */",
           f"#ifndef {prefix.upper()}_Q88_H", f"#define {prefix.upper()}_Q88_H",
           "#include <stdint.h>", "",
           "/* Weights and activations are Q8.8; biases are Q16.16 so they add",
           "   directly into the accumulator. */", ""]

    total_overflow = 0
    for name, kind, w_out, b in layers:
        # conv weights are [F, 1, K, Cin] and dense weights [1, Cin, Cout],
        # the layouts TOSA conv2d and matmul take
        wq, ow = to_q88(w_out)
        bq, ob = to_q1616(b)
        total_overflow += ow + ob

        src += [c_array("int16_t", f"{prefix}_{name}_w", wq, dims_of(wq.shape), 12), ""]
        src += [c_array("int32_t", f"{prefix}_{name}_b", bq, dims_of(bq.shape), 8), ""]

        hdr += [f"extern const int16_t {prefix}_{name}_w{dims_of(wq.shape)};",
                f"extern const int32_t {prefix}_{name}_b{dims_of(bq.shape)};"]

        flag = f"  ({ow + ob} saturated)" if ow + ob else ""
        if ow + ob:
            print(f"warning: {name}: {ow} weights and {ob} biases are outside "
                  "the Q8.8 range and were clamped", file=sys.stderr)
        print(f"{name:6} {kind:6} w{list(wq.shape)}  "
              f"float [{w_out.min():7.4f}, {w_out.max():7.4f}]  "
              f"q8.8 [{wq.min():6}, {wq.max():6}]{flag}")

    hdr += ["", "#endif"]
    open(args.out + ".c", "w").write("\n".join(src))
    open(args.out + ".h", "w").write("\n".join(hdr))

    print(f"\nwrote {args.out}.c, {args.out}.h")
    if total_overflow:
        print(f"warning: {total_overflow} values were clamped to the Q8.8 "
              "range, so the result will differ from the float model",
              file=sys.stderr)
    else:
        print("no saturation: every weight fits Q8.8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
