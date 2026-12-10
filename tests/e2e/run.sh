#!/usr/bin/env bash
# Copyright 2026 Indonesia Chip Design Collaborative Center (ICDeC)
# Author: Muhammad Faudzan Abdullah
# SPDX-License-Identifier: Apache-2.0
#
# One small model through the whole flow, from the trained model to numbers.
#
# tiny-cnn has the layer layout of the HAR model at a fraction of the size,
# with random weights. What the importer makes of it is kept in this directory
# (tiny.mlir and tiny_weights.*), so the compiler half of the flow runs without
# Python:
#
#   tiny.mlir -> C for the CPU and C for the accelerator -> run -> four logits
#
# The importer half, from the float .tflite to those three files, needs numpy
# and the tflite package. A last step runs the float model itself and compares
# the generated code with it, which needs ai-edge-litert as well. Each of the
# two runs when python3 has what it needs, and is reported as skipped when it
# does not.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$(dirname "$HERE")")"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
source "$ROOT/tests/strict-cflags.sh"

# Compile the model one way, run it, and check where the work went.
# Arguments: a short name, the compiler mode, the summary line expected, and
# how to call this path in the messages.
check_path() {
  local id="$1" mode="$2" summary="$3" what="$4"

  if ! "$ROOT/icdecompiler" "$HERE/tiny.mlir" $mode -o "$TMP/tiny_$id.c" \
       > /dev/null 2> "$TMP/tiny_$id.err"; then
    echo "FAIL: tiny-cnn does not compile $what" >&2
    grep -m3 'error:' "$TMP/tiny_$id.err" >&2 || true
    exit 1
  fi
  if grep -q 'warning:' "$TMP/tiny_$id.err"; then
    echo "FAIL: compiling tiny-cnn $what gives a warning" >&2
    grep 'warning:' "$TMP/tiny_$id.err" >&2
    exit 1
  fi
  if ! tr -s ' ' < "$TMP/tiny_$id.err" | grep -qF "$summary"; then
    echo "FAIL: tiny-cnn $what: the summary has no line '$summary'" >&2
    sed -n '/ICDeCompiler summary/,$p' "$TMP/tiny_$id.err" >&2
    exit 1
  fi

  # The accelerator path includes systolic_drv.h; model-tools/testbench/host
  # has the host stand-in for it, which does the same multiply in plain C.
  gcc $STRICT_CFLAGS -O2 -I"$HERE" -I"$ROOT/model-tools/testbench/host" \
      "$TMP/tiny_$id.c" "$HERE/tiny_weights.c" "$HERE/main_tiny.c" \
      -o "$TMP/tiny_$id"
  "$TMP/tiny_$id"
  echo "OK: tiny-cnn $what gives the expected logits"
}

check_path cpu --cpu "on CPU : 3552 (100%)"                     "on the CPU"
check_path acc ""    "on accelerator : 3552 (100%) in 5 calls"  "on the accelerator"

# The importer half. Its output has to be the files kept here, byte for byte,
# or the two halves no longer describe the same model.
if [[ -x "$ROOT/model-tools/.venv/bin/python3" ]]; then
  PATH="$ROOT/model-tools/.venv/bin:$PATH"
fi
if ! python3 -c "import numpy, tflite" > /dev/null 2>&1; then
  echo "SKIP: importer not checked, python3 has no numpy and tflite (see Setup in model-tools/README.md)"
else
  # Run from model-tools with a relative path: the path of the model is written
  # into the first line of the weight files.
  if ! ( cd "$ROOT/model-tools" &&
         ./build_model.sh --q88 examples/tiny-cnn/tiny_cnn_float.tflite tiny -o "$TMP/regen" ) \
       > "$TMP/regen.log" 2>&1; then
    echo "FAIL: build_model.sh does not get through tiny-cnn" >&2
    tail -20 "$TMP/regen.log" >&2
    exit 1
  fi
  for f in tiny.mlir tiny_weights.c tiny_weights.h; do
    if ! cmp -s "$TMP/regen/$f" "$HERE/$f"; then
      echo "FAIL: the importer no longer produces tests/e2e/$f from the float .tflite" >&2
      diff "$HERE/$f" "$TMP/regen/$f" | head -6 >&2 || true
      exit 1
    fi
  done
  echo "OK: the importer produces tiny.mlir and the weights from the float .tflite"

  # build_model.sh also leaves tiny.h: the prototype, and tiny_infer(), which
  # runs the model with its weights filled in. The same program built on that
  # header has to give the same logits.
  gcc $STRICT_CFLAGS -O2 -DUSE_HEADER -I"$TMP/regen" \
      "$TMP/regen/tiny.c" "$TMP/regen/tiny_weights.c" "$HERE/main_tiny.c" \
      -o "$TMP/tiny_header"
  "$TMP/tiny_header"
  echo "OK: tiny_infer() from the generated header gives the expected logits"
fi

# Against the float model itself, run by the TFLite interpreter on thirty
# inputs. The expected logits above only show that nothing has changed; this
# shows that the numbers were right to begin with. tiny-cnn has random weights
# and outputs that lie close together, so it is the size of the difference
# that is checked, not the class: 0.02 is five steps of Q8.8, three times what
# is measured.
if ! python3 -c "import numpy, tflite, ai_edge_litert" > /dev/null 2>&1; then
  echo "SKIP: float model not compared, python3 has no ai-edge-litert (see Setup in model-tools/README.md)"
else
  for id in cpu acc; do
    gcc -O2 -DQ88 -I"$HERE" -I"$ROOT/model-tools/testbench/host" \
        "$ROOT/model-tools/testbench/test_host_tiny.c" \
        "$TMP/tiny_$id.c" "$HERE/tiny_weights.c" -o "$TMP/host_$id"
    if ! python3 "$ROOT/model-tools/tools/verify_q88.py" \
         "$ROOT/model-tools/examples/tiny-cnn/tiny_cnn_float.tflite" \
         "$TMP/host_$id" --max-diff 0.02 > "$TMP/verify_$id.log" 2>&1; then
      echo "FAIL: tiny-cnn ($id) is further than 0.02 from its float model" >&2
      tail -4 "$TMP/verify_$id.log" >&2
      exit 1
    fi
  done
  echo "OK: tiny-cnn stays within 0.02 of its float model on both paths"
fi

# The INT8 path, on models made to catch one mistake each. INT8 code follows
# the TFLite interpreter to within one step, since the two round an average
# slightly differently.
#
#   mean_square  the global average pooling reads a tensor with as many time
#                steps as channels, [1, 8, 8], so the shapes do not say which
#                axis is averaged: the importer has to read that from the model
#   pool_same    a max pooling with "same" padding over an odd length, and
#                layers without a bias
#   dw_residual  a depthwise convolution and a residual add
#
# Arguments: model file without _int8.tflite, name of the generated function,
# input length, host wrapper in model-tools/testbench.
check_int8_model() {
  local model="$1" name="$2" length="$3" host="$4"
  local file="examples/test-models/${model}_int8.tflite"

  if ! ( cd "$ROOT/model-tools" &&
         ./build_model.sh --int8 "$file" "$name" -o "$TMP/$name" ) \
       > "$TMP/$name.log" 2>&1; then
    echo "FAIL: build_model.sh does not get through $model" >&2
    tail -20 "$TMP/$name.log" >&2
    exit 1
  fi
  gcc $STRICT_CFLAGS -O2 -I"$TMP/$name" "$ROOT/model-tools/testbench/$host" \
      "$TMP/$name/$name.c" "$TMP/$name/${name}_weights.c" -o "$TMP/host_$name"
  if ! python3 "$ROOT/model-tools/tools/verify_c.py" "$ROOT/model-tools/$file" \
       "$TMP/host_$name" --input-shape "$length" 3 --max-diff 1 \
       > "$TMP/verify_$name.log" 2>&1; then
    echo "FAIL: $model is further than 1 from the TFLite interpreter" >&2
    tail -4 "$TMP/verify_$name.log" >&2
    exit 1
  fi
  echo "OK: INT8 $model stays within 1 of the TFLite interpreter"
}

if ! python3 -c "import numpy, tflite, ai_edge_litert" > /dev/null 2>&1; then
  echo "SKIP: INT8 importer not checked, python3 has no ai-edge-litert (see Setup in model-tools/README.md)"
else
  check_int8_model mean_square mean_sq   16 test_host_mean.c
  check_int8_model pool_same   pool_same 15 test_host_pool.c
  check_int8_model dw_residual dw        128 test_host_dw.c
fi

# What the importers do not take has to be refused with the reason, and what
# they take only just has to work. Each of these used to end differently: a
# ReLU6 was dropped without a word, a float model given to --int8 ended in a
# Python traceback, a model without layers was "built", an average over a
# length of one needed a multiplier that does not fit 32 bits, and weights
# that do not fit Q8.8 were clamped with a note that scrolled past.
#
# Arguments: number format, model file, text the message must contain.
check_refused() {
  local format="$1" file="$2" message="$3" status=0
  ( cd "$ROOT/model-tools" &&
    ./build_model.sh "$format" "$file" refused -o "$TMP/refused" ) \
    > "$TMP/refused.log" 2>&1 || status=$?
  if [[ $status -eq 0 ]] || ! grep -q "$message" "$TMP/refused.log"; then
    echo "FAIL: $file should be refused with '$message'" >&2
    tail -5 "$TMP/refused.log" >&2
    exit 1
  fi
}

if ! python3 -c "import numpy, tflite" > /dev/null 2>&1; then
  echo "SKIP: importer limits not checked, python3 has no numpy and tflite (see Setup in model-tools/README.md)"
else
  check_refused --int8 examples/test-models/relu6_int8.tflite \
                "fused activation RELU6; only ReLU is taken"
  check_refused --int8 examples/tiny-cnn/tiny_cnn_float.tflite \
                "is not quantized to INT8"
  check_refused --q88  examples/tiny-cnn/tiny_cnn_int8.tflite \
                "the model is quantized"
  check_refused --q88  examples/test-models/no_layers_float.tflite \
                "no convolution and no dense layer"
  echo "OK: models the importers do not take are refused with the reason"

  if ! ( cd "$ROOT/model-tools" &&
         ./build_model.sh --q88 examples/test-models/gap_one_float.tflite gap1 \
             -o "$TMP/gap1" --array ) > "$TMP/gap1.log" 2>&1; then
    echo "FAIL: a model with a global average over a length of one does not build" >&2
    tail -20 "$TMP/gap1.log" >&2
    exit 1
  fi
  gcc $STRICT_CFLAGS -S -I"$ROOT/model-tools/testbench/host" "$TMP/gap1/gap1.c" -o /dev/null
  echo "OK: a global average over a length of one builds"

  ( cd "$ROOT/model-tools" &&
    ./build_model.sh --q88 examples/test-models/saturating_float.tflite sat \
        -o "$TMP/sat" ) > /dev/null 2> "$TMP/sat.err"
  if ! grep -q "warning: fc1: 1 weights and 0 biases are outside the Q8.8 range" "$TMP/sat.err"; then
    echo "FAIL: a weight outside the Q8.8 range is not reported on stderr" >&2
    cat "$TMP/sat.err" >&2
    exit 1
  fi
  echo "OK: a weight outside the Q8.8 range is reported on stderr, by layer"
fi
