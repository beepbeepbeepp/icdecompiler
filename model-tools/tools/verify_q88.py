#!/usr/bin/env python3
# Copyright 2026 Indonesia Chip Design Collaborative Center (ICDeC)
# Author: Muhammad Faudzan Abdullah
# SPDX-License-Identifier: Apache-2.0

"""
Compare a Q8.8 C implementation against the float model it came from.

The float model is run as it is, by the TFLite interpreter, on the same inputs
the C program gets after they are rounded to Q8.8. Nothing of the model is
rebuilt here, so a mistake in the importer cannot be repeated on this side.

The C program must read the Q8.8 input as whitespace-separated integers on
stdin and print the output values the same way. test_host_q88.c does that.

A model that ends in a softmax is compared before it: the generated code stops
one step earlier, since the largest value is the same either way.

The check passes when the class, the largest output, is the same in every
trial. A model whose outputs lie close together can change class on one
rounding step; for such a model give --max-diff, which checks how far the
outputs are from the float model instead.

Usage:
    python3 verify_q88.py model_float.tflite ./har_q88_test --trials 30
"""

import argparse
import subprocess

import numpy as np
import tflite
from ai_edge_litert.interpreter import Interpreter

Q88 = 256


def comparison_tensor(path):
    """Index of the tensor the C output corresponds to: the model output, or
    the input of a softmax that ends the model."""
    with open(path, "rb") as f:
        model = tflite.Model.GetRootAsModel(f.read(), 0)
    graph = model.Subgraphs(0)
    last = graph.Operators(graph.OperatorsLength() - 1)
    code = model.OperatorCodes(last.OpcodeIndex())
    if max(code.BuiltinCode(), code.DeprecatedBuiltinCode()) \
            == tflite.BuiltinOperator.SOFTMAX:
        return last.Inputs(0)
    return graph.Outputs(0)


def synthetic_input(rng, length, channels):
    """A window of slow oscillations with a little noise, one per channel,
    with the mean of each channel removed."""
    t = np.linspace(0, 4 * np.pi * rng.uniform(0.5, 3), length)
    sig = np.stack([
        rng.uniform(0.5, 3) * np.sin(rng.uniform(0.5, 2) * t + rng.uniform(0, 6))
        for _ in range(channels)], axis=-1).astype(np.float32)
    sig += rng.normal(0, 0.1, sig.shape).astype(np.float32)
    return sig - sig.mean(axis=0, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="float .tflite model")
    ap.add_argument("program", help="C test binary reading stdin, printing the output")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--max-diff", type=float, default=None,
                    help="pass on closeness instead of on the class: no output "
                         "may be further than this from the float model, in "
                         "the model's own units")
    args = ap.parse_args()

    # Keeping every tensor is what makes the input of a final softmax readable.
    interp = Interpreter(model_path=args.model,
                         experimental_preserve_all_tensors=True)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    if inp["dtype"] != np.float32:
        print("error: the model is quantized; give the float .tflite the "
              "Q8.8 code was built from")
        return 1
    _, length, channels = (int(d) for d in inp["shape"])
    out_idx = comparison_tensor(args.model)

    rng = np.random.default_rng(args.seed)
    same_class = 0
    worst = 0.0

    for trial in range(args.trials):
        sig = synthetic_input(rng, length, channels)

        # Both sides get the input as Q8.8 holds it, so that the difference
        # measured is that of the model and not of rounding the input.
        xq = np.clip(np.round(sig * Q88), -32768, 32767).astype(np.int16)
        interp.set_tensor(inp["index"], (xq.astype(np.float32) / Q88)[None])
        interp.invoke()
        ref = interp.get_tensor(out_idx).ravel()

        proc = subprocess.run([args.program], input=" ".join(map(str, xq.ravel())),
                              capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"trial {trial}: program failed\n{proc.stderr}")
            return 1
        mine = np.array(list(map(int, proc.stdout.split())), dtype=np.int32)

        if mine.shape != ref.shape:
            print(f"trial {trial}: the program printed {mine.size} values, "
                  f"the model has {ref.size}")
            return 1

        diff = float(np.abs(mine / Q88 - ref).max())
        worst = max(worst, diff)
        same = int(mine.argmax() == ref.argmax())
        same_class += same

        if trial < 3:
            print(f"[{trial}] {'ok  ' if same else 'DIFF'} q8.8 = {mine / Q88}  float = {ref}")

    n = args.trials
    print(f"\nclass agreement : {same_class}/{n}")
    print(f"largest diff    : {worst:.4f}  ({worst * Q88:.1f} steps of Q8.8)")

    if args.max_diff is not None:
        if worst > args.max_diff:
            print(f"FAIL: the largest difference is above {args.max_diff}")
            return 1
        return 0
    return 0 if same_class == n else 1


if __name__ == "__main__":
    raise SystemExit(main())
