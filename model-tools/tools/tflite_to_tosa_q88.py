#!/usr/bin/env python3
# Copyright 2026 Indonesia Chip Design Collaborative Center (ICDeC)
# Author: Muhammad Faudzan Abdullah
# SPDX-License-Identifier: Apache-2.0

"""
Generate TOSA MLIR in Q8.8 fixed point from a float TFLite model.

Q8.8 is what the systolic array driver expects: int16 values with eight
fractional bits, accumulated in int32. Starting from float weights keeps the
conversion to a single rounding step.

The layers, their order and their settings (stride, padding, pooling, ReLU)
are read from the model by float_layers.py, the same reader the weight
extractor uses. BatchNorm never appears here: the TFLite converter has folded
it into the preceding convolution.

Adding a layer type means reading it in float_layers.py, then writing one
function here and registering it in HANDLERS.

Usage:
    python3 tflite_to_tosa_q88.py model_float.tflite -o har_q88.mlir --name har_model
"""

import argparse

from float_layers import read_layers, Unsupported


# A Q16.16 accumulator shifted back to Q8.8 is an exact >> 8. TOSA spells that
# as a rescale with multiplier 2^30 and shift 38.
RESCALE_MULT = 1073741824
RESCALE_SHIFT = 38


def mlir_type(shape, dtype):
    return "tensor<" + "x".join(str(d) for d in shape) + f"x{dtype}>"


def same_padding(in_size, k, stride):
    out = (in_size + stride - 1) // stride
    total = max(0, (out - 1) * stride + k - in_size)
    return total // 2, total - total // 2


class Builder:
    def __init__(self):
        self.lines = []
        self.params = []
        self._n = 0

    def fresh(self, hint="v"):
        self._n += 1
        return f"%{hint}{self._n}"

    def emit(self, line):
        self.lines.append("    " + line)

    def param(self, shape, dtype, name):
        """A function parameter. Its name is what the generated header shows,
        and for a weight it is the name of the array in the weights file."""
        n = f"%{name}"
        self.params.append((n, mlir_type(shape, dtype)))
        return n

    def const(self, values, shape, dtype):
        n = self.fresh("c")
        body = f"dense<{values[0]}>" if len(values) == 1 \
            else "dense<[" + ", ".join(str(v) for v in values) + "]>"
        ty = mlir_type(shape, dtype)
        self.emit(f'{n} = "tosa.const"() {{values = {body} : {ty}}} : () -> {ty}')
        return n

    def const_shape(self, shape):
        n = self.fresh("s")
        self.emit(f"{n} = tosa.const_shape {{values = dense<[{', '.join(map(str, shape))}]>"
                  f" : tensor<{len(shape)}xindex>}} : () -> !tosa.shape<{len(shape)}>")
        return n

    def to_q88(self, src, shape):
        """Shift a Q16.16 accumulator back down to Q8.8."""
        n_mul = self.const([RESCALE_MULT], [1], "i32")
        n_shf = self.const([RESCALE_SHIFT], [1], "i8")
        n_izp = self.const([0], [1], "i32")
        n_ozp = self.const([0], [1], "i16")
        n = self.fresh("r")
        self.emit(
            f"{n} = tosa.rescale {src}, {n_mul}, {n_shf}, {n_izp}, {n_ozp} {{"
            f" scale32 = true,"
            f" rounding_mode = #tosa.rounding_mode<SINGLE_ROUND>,"
            f" per_channel = false,"
            f" input_unsigned = false, output_unsigned = false }}"
            f" : ({mlir_type(shape, 'i32')}, tensor<1xi32>, tensor<1xi8>,"
            f" tensor<1xi32>, tensor<1xi16>) -> {mlir_type(shape, 'i16')}")
        return n

    def relu(self, src, shape):
        n = self.fresh("v")
        ty = mlir_type(shape, "i16")
        self.emit(f"{n} = tosa.clamp {src} {{ min_val = 0 : i16,"
                  f" max_val = 32767 : i16 }} : ({ty}) -> {ty}")
        return n


HANDLERS = {}


def handler(kind):
    def wrap(fn):
        HANDLERS[kind] = fn
        return fn
    return wrap

@handler("conv1d")
def _conv1d(b, st, cfg):
    """Conv1D as TOSA conv2d with height 1, then rescale back to Q8.8."""
    F, _, K, Cin = cfg["w"].shape
    L = st["length"]

    if cfg["pad"] == "same":
        pl, pr = same_padding(L, K, cfg["stride"])
    else:
        pl = pr = 0
    Lo = (L + pl + pr - K) // cfg["stride"] + 1

    in_shape = [1, 1, L, Cin]
    w_shape = [F, 1, K, Cin]
    out_shape = [1, 1, Lo, F]

    st["convs"] = st.get("convs", 0) + 1
    layer = f"conv{st['convs']}"
    n_w = b.param(w_shape, "i16", f"{layer}_w")
    n_b = b.param([F], "i32", f"{layer}_b")
    n_izp = b.const([0], [1], "i16")
    n_wzp = b.const([0], [1], "i16")

    n_acc = b.fresh("a")
    b.emit(f"{n_acc} = tosa.conv2d {st['cur']}, {n_w}, {n_b}, {n_izp}, {n_wzp} {{"
           f" acc_type = i32,"
           f" dilation = array<i64: 1, 1>,"
           f" pad = array<i64: 0, 0, {pl}, {pr}>,"
           f" stride = array<i64: 1, {cfg['stride']}> }}"
           f" : ({mlir_type(in_shape, 'i16')}, {mlir_type(w_shape, 'i16')},"
           f" {mlir_type([F], 'i32')}, tensor<1xi16>, tensor<1xi16>)"
           f" -> {mlir_type(out_shape, 'i32')}")

    n = b.to_q88(n_acc, out_shape)
    if cfg.get("relu"):
        n = b.relu(n, out_shape)

    st["cur"] = n
    st["length"] = Lo
    st["channels"] = F


@handler("maxpool1d")
def _maxpool1d(b, st, cfg):
    p = cfg["pool"]
    L, C = st["length"], st["channels"]
    in_shape = [1, 1, L, C]
    out_shape = [1, 1, L // p, C]

    n = b.fresh("v")
    b.emit(f"{n} = tosa.max_pool2d {st['cur']} {{"
           f" kernel = array<i64: 1, {p}>,"
           f" pad = array<i64: 0, 0, 0, 0>,"
           f" stride = array<i64: 1, {p}> }}"
           f" : ({mlir_type(in_shape, 'i16')}) -> {mlir_type(out_shape, 'i16')}")

    st["cur"] = n
    st["length"] = L // p


@handler("gap")
def _gap(b, st, cfg):
    """Average over length. Reshape to 3-D first so the reduction lands
    directly on the shape the dense layers expect."""
    L, C = st["length"], st["channels"]

    # [1,1,L,C] -> [1,L,C] before reducing, so no reshape is needed after
    n_shape3 = b.const_shape([1, L, C])
    n_3d = b.fresh("v")
    b.emit(f"{n_3d} = tosa.reshape {st['cur']}, {n_shape3}"
           f" : ({mlir_type([1, 1, L, C], 'i16')}, !tosa.shape<3>)"
           f" -> {mlir_type([1, L, C], 'i16')}")

    n_wide = b.fresh("v")
    b.emit(f"{n_wide} = tosa.cast {n_3d}"
           f" : ({mlir_type([1, L, C], 'i16')}) -> {mlir_type([1, L, C], 'i32')}")

    n_sum = b.fresh("a")
    b.emit(f"{n_sum} = tosa.reduce_sum {n_wide} {{axis = 1 : i32}}"
           f" : ({mlir_type([1, L, C], 'i32')}) -> {mlir_type([1, 1, C], 'i32')}")

    # Dividing by L is a rescale whose multiplier is 2^31 / L. For a length of
    # one that is 2^31, one more than an int32 holds, so the same factor is
    # written as 2^30 with a shift of 30.
    mult, shift = int(round((1 << 31) / L)), 31
    if L == 1:
        mult, shift = 1 << 30, 30
    n_mul = b.const([mult], [1], "i32")
    n_shf = b.const([shift], [1], "i8")
    n_izp = b.const([0], [1], "i32")
    n_ozp = b.const([0], [1], "i16")
    n = b.fresh("r")
    b.emit(f"{n} = tosa.rescale {n_sum}, {n_mul}, {n_shf}, {n_izp}, {n_ozp} {{"
           f" scale32 = true,"
           f" rounding_mode = #tosa.rounding_mode<SINGLE_ROUND>,"
           f" per_channel = false,"
           f" input_unsigned = false, output_unsigned = false }}"
           f" : ({mlir_type([1, 1, C], 'i32')}, tensor<1xi32>, tensor<1xi8>,"
           f" tensor<1xi32>, tensor<1xi16>) -> {mlir_type([1, 1, C], 'i16')}")

    st["cur"] = n
    st["length"] = 1


@handler("dense")
def _dense(b, st, cfg):
    _, Cin, Cout = cfg["w"].shape

    st["denses"] = st.get("denses", 0) + 1
    layer = f"fc{st['denses']}"
    n_w = b.param([1, Cin, Cout], "i16", f"{layer}_w")
    n_b = b.param([Cout], "i32", f"{layer}_b")
    n_azp = b.const([0], [1], "i16")
    n_bzp = b.const([0], [1], "i16")

    acc_shape = [1, 1, Cout]
    n_mm = b.fresh("a")
    b.emit(f"{n_mm} = tosa.matmul {st['cur']}, {n_w}, {n_azp}, {n_bzp}"
           f" : ({mlir_type([1, 1, Cin], 'i16')}, {mlir_type([1, Cin, Cout], 'i16')},"
           f" tensor<1xi16>, tensor<1xi16>) -> {mlir_type(acc_shape, 'i32')}")

    # bias is Q16.16, matching the accumulator
    n_bshape = b.const_shape([1, 1, Cout])
    n_br = b.fresh("v")
    b.emit(f"{n_br} = tosa.reshape {n_b}, {n_bshape}"
           f" : ({mlir_type([Cout], 'i32')}, !tosa.shape<3>)"
           f" -> {mlir_type(acc_shape, 'i32')}")
    n_add = b.fresh("a")
    b.emit(f"{n_add} = tosa.add {n_mm}, {n_br}"
           f" : ({mlir_type(acc_shape, 'i32')}, {mlir_type(acc_shape, 'i32')})"
           f" -> {mlir_type(acc_shape, 'i32')}")

    n = b.to_q88(n_add, acc_shape)
    if cfg.get("relu"):
        n = b.relu(n, acc_shape)

    st["cur"] = n
    st["channels"] = Cout

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="float .tflite model")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--name", default="model")
    args = ap.parse_args()

    try:
        length, channels, layers = read_layers(args.model)
    except Unsupported as why:
        print(f"error: {why}")
        return 1
    print(f"input length {length}")
    print(f"{sum(k == 'conv1d' for k, _ in layers)} conv layers,"
          f" {sum(k == 'dense' for k, _ in layers)} dense layers")

    b = Builder()
    n_in = b.param([1, 1, length, channels], "i16", "input")

    st = {"cur": n_in, "length": length, "channels": channels}

    # Convolution and pooling work on [1, 1, length, channels]. The global
    # average takes that down to [1, 1, channels], which is what a dense layer
    # reads, so the two groups cannot be mixed.
    pooled = False
    for kind, cfg in layers:
        if kind == "dense" and not pooled:
            print("error: a dense layer comes before the global average "
                  "pooling; Flatten is not taken by the Q8.8 path")
            return 1
        if kind != "dense" and pooled:
            print(f"error: a {kind} layer comes after the global average "
                  "pooling, which the Q8.8 path does not take")
            return 1
        HANDLERS[kind](b, st, cfg)
        pooled = pooled or kind == "gap"

    out_shape = [1, 1, st["channels"]]
    dst = "%out"
    sig = ", ".join(f"{n}: {t}" for n, t in b.params)
    sig += f", {dst}: memref<" + "x".join(map(str, out_shape)) + "xi16>"

    text = ["module {", f"  func.func @{args.name}({sig}) {{"]
    text += b.lines
    text.append(f"    bufferization.materialize_in_destination {st['cur']}"
                f" in restrict writable {dst}"
                f" : ({mlir_type(out_shape, 'i16')},"
                f" memref<" + "x".join(map(str, out_shape)) + "xi16>) -> ()")
    text += ["    return", "  }", "}"]

    open(args.out, "w").write("\n".join(text) + "\n")
    print(f"wrote {args.out}")
    print(f"function parameters: {len(b.params)} (input + weights), plus one output buffer")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())