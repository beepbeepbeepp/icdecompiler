# Copyright 2026 Indonesia Chip Design Collaborative Center (ICDeC)
# Author: Muhammad Faudzan Abdullah
# SPDX-License-Identifier: Apache-2.0

"""
Read a float TFLite model as a list of layers, for the Q8.8 path.

Both Q8.8 tools start here: extract_weights_q88.py takes the weights and
tflite_to_tosa_q88.py takes the structure, so the two always describe the same
model.

The TFLite converter has done three things already, which is why none of them
appears below: BatchNorm is folded into the convolution before it, a ReLU is
fused into the layer it follows, and a Conv1D is a Conv2D with a kernel of
height one.
"""

import numpy as np
import tflite


class Unsupported(Exception):
    """The model has something the Q8.8 path does not take."""


_OP_NAMES = {getattr(tflite.BuiltinOperator, n): n
             for n in dir(tflite.BuiltinOperator) if not n.startswith("_")}


def _options(op, cls):
    raw = op.BuiltinOptions()
    opts = cls()
    opts.Init(raw.Bytes, raw.Pos)
    return opts


def _fused_relu(code, what):
    if code == tflite.ActivationFunctionType.NONE:
        return False
    if code == tflite.ActivationFunctionType.RELU:
        return True
    raise Unsupported(f"{what} has a fused activation other than ReLU")


def read_layers(path):
    """Return (length, channels, layers) for the model in `path`.

    `layers` is a list of (kind, cfg) in model order. The kinds and what cfg
    holds:

      conv1d     stride, pad ("same" or "valid"), relu, w [F, 1, K, Cin], b [F]
      maxpool1d  pool
      gap        nothing: the average over the whole length
      dense      relu, w [1, Cin, Cout], b [Cout]

    The weights are float32, laid out the way the generated C takes them.
    """
    with open(path, "rb") as f:
        model = tflite.Model.GetRootAsModel(f.read(), 0)
    graph = model.Subgraphs(0)

    def shape(idx):
        t = graph.Tensors(idx)
        return [int(t.Shape(j)) for j in range(t.ShapeLength())]

    def constant(idx):
        t = graph.Tensors(idx)
        raw = model.Buffers(t.Buffer()).DataAsNumpy()
        return np.frombuffer(raw.tobytes(), np.float32).reshape(shape(idx)).copy()

    def bias(op, size):
        if op.InputsLength() > 2 and op.Inputs(2) >= 0:
            return constant(op.Inputs(2))
        return np.zeros(size, np.float32)

    first = graph.Inputs(0)
    if graph.Tensors(first).Type() != tflite.TensorType.FLOAT32:
        raise Unsupported("the model is quantized; the Q8.8 path starts from "
                          "the float model, so that each value is rounded once")
    in_shape = shape(first)
    if len(in_shape) != 3 or in_shape[0] != 1:
        raise Unsupported(f"the input has shape {in_shape}, "
                          "not [1, length, channels]")
    length, channels = in_shape[1], in_shape[2]

    layers = []
    count = graph.OperatorsLength()
    for k in range(count):
        op = graph.Operators(k)
        code = model.OperatorCodes(op.OpcodeIndex())
        kind = _OP_NAMES.get(max(code.BuiltinCode(),
                                 code.DeprecatedBuiltinCode()), "?")
        src, dst = shape(op.Inputs(0)), shape(op.Outputs(0))

        if kind in ("EXPAND_DIMS", "RESHAPE", "SQUEEZE"):
            # Between [1, L, C] and [1, 1, L, C] only dimensions of size one
            # come and go. Anything else moves data around.
            if [d for d in src if d != 1] != [d for d in dst if d != 1]:
                raise Unsupported(f"{kind} from {src} to {dst} rearranges "
                                  "the data")

        elif kind == "CONV_2D":
            opts = _options(op, tflite.Conv2DOptions)
            w = constant(op.Inputs(1))               # [F, KH, KW, Cin]
            if w.shape[1] != 1 or opts.StrideH() != 1:
                raise Unsupported("a convolution has a kernel higher than "
                                  "one; only Conv1D is taken for now")
            if opts.DilationWFactor() != 1:
                raise Unsupported("a convolution has a dilation other than one")
            same = opts.Padding() == tflite.Padding.SAME
            layers.append(("conv1d", dict(
                stride=opts.StrideW(),
                pad="same" if same else "valid",
                relu=_fused_relu(opts.FusedActivationFunction(), "a convolution"),
                w=w, b=bias(op, w.shape[0]))))

        elif kind == "MAX_POOL_2D":
            opts = _options(op, tflite.Pool2DOptions)
            pool = opts.FilterWidth()
            if (opts.FilterHeight() != 1 or opts.StrideW() != pool
                    or dst[-2] != src[-2] // pool):
                raise Unsupported("a max pooling is not along the length with "
                                  "a stride equal to its size")
            layers.append(("maxpool1d", dict(pool=pool)))

        elif kind == "MEAN":
            if [d for d in dst if d != 1] != [d for d in src[-1:] if d != 1]:
                raise Unsupported(f"MEAN from {src} to {dst} is not an "
                                  "average over the whole length")
            layers.append(("gap", dict()))

        elif kind == "FULLY_CONNECTED":
            opts = _options(op, tflite.FullyConnectedOptions)
            w = constant(op.Inputs(1))               # [Cout, Cin]
            layers.append(("dense", dict(
                relu=_fused_relu(opts.FusedActivationFunction(), "a dense layer"),
                w=w.T[None].copy(),                  # [1, Cin, Cout]
                b=bias(op, w.shape[0]))))

        elif kind == "SOFTMAX" and k == count - 1:
            # The class is the largest output with or without it, so the model
            # ends one step earlier.
            pass

        else:
            raise Unsupported(f"operator {kind} is not taken by the Q8.8 path")

    if not any(kind in ("conv1d", "dense") for kind, _ in layers):
        raise Unsupported("the model has no convolution and no dense layer")

    return length, channels, layers
