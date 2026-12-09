#!/usr/bin/env bash
# Copyright 2026 Indonesia Chip Design Collaborative Center (ICDeC)
# Author: Muhammad Faudzan Abdullah
# SPDX-License-Identifier: Apache-2.0
#
# Verify generated C produces numerically correct results.
# Uses a host-side stub driver that computes the same matmul in plain C.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$(dirname "$HERE")")"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
source "$ROOT/tests/strict-cflags.sh"
source "$ROOT/tests/compiler.sh"

# The host stand-in for the accelerator driver. It lives with model-tools,
# since users need it too, to check an accelerator build on a PC.
HOST="$ROOT/model-tools/testbench/host"

run_case() {
  local mlir="$1"
  local driver="$2"
  local name="$3"
  local mode="${4:-}"

  icdec "$TMP/compile.err" "$mlir" $mode -o "$TMP/body.c"

  {
    echo '#include <stdint.h>'
    echo '#include <stddef.h>'
    echo '#include "systolic_stub.h"'
    cat "$TMP/body.c"
  } > "$TMP/gen.c"

  gcc $STRICT_CFLAGS "$TMP/gen.c" "$HERE/$driver" -I"$HOST" ${CASE_CFLAGS:-} -o "$TMP/test_$name" -lm
  "$TMP/test_$name"
}

run_case "$ROOT/tests/inputs/int_matmul.mlir"       main.c       square
run_case "$ROOT/tests/inputs/int_matmul_rect.mlir"  main_rect.c  rect
run_case "$ROOT/tests/inputs/tosa_matmul_i16.mlir"  main_batch.c batch
run_case "$ROOT/tests/inputs/int_matmul.mlir"       main.c       square_cpu --cpu
run_case "$ROOT/tests/inputs/q88_requant.mlir"      main_q88.c   q88
run_case "$ROOT/tests/inputs/rescale.mlir"          main_rescale.c rescale --cpu
run_case "$ROOT/tests/ops/reduce_max.mlir"         main_reduce_max.c reduce_max --cpu
run_case "$ROOT/tests/ops/exp.mlir"                main_exp.c   exp --cpu
CASE_CFLAGS=-DSIGMOID run_case "$ROOT/tests/ops/sigmoid.mlir" main_exp.c sigmoid --cpu
# second accelerator call times out; the model must stop and return the code
CASE_CFLAGS=-DSYSTOLIC_STUB_FAIL_CALL=2 \
  run_case "$ROOT/tests/inputs/matmul_two_calls.mlir" main_fail.c fail
# a temporary that cannot be removed: its source is read while it is written
run_case "$ROOT/tests/inputs/copy_reads_dest.mlir" main_reverse.c reverse --cpu

# The accelerator path must produce the same numbers as the CPU path, so both
# are compiled into one program and compared element by element.
icdec "$TMP/compile.err" "$ROOT/tests/inputs/conv_accel.mlir" --cpu -o "$TMP/conv_cpu.c"
icdec "$TMP/compile.err" "$ROOT/tests/inputs/conv_accel.mlir"        -o "$TMP/conv_acc.c"

sed 's/conv_accel/conv_cpu/' "$TMP/conv_cpu.c" > "$TMP/cc1.c"
{
  echo '#include "systolic_stub.h"'
  sed 's/conv_accel/conv_acc/' "$TMP/conv_acc.c"
} > "$TMP/cc2.c"

gcc $STRICT_CFLAGS -O2 -I"$HOST" "$TMP/cc1.c" "$TMP/cc2.c" "$HERE/main_conv_accel.c" \
    -o "$TMP/test_conv_accel"
"$TMP/test_conv_accel"


# Soft-float expf for cores without an FPU, checked against the host libm.
gcc -O2 -fno-builtin -Dexpf=icdec_expf -c "$ROOT/runtime/icdec_expf.c" -o "$TMP/icdec_expf.o"
gcc -O2 "$HERE/main_icdec_expf.c" "$TMP/icdec_expf.o" -o "$TMP/test_icdec_expf" -lm
"$TMP/test_icdec_expf" | tail -1