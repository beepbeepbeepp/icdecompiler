#!/usr/bin/env bash
# Copyright 2026 Indonesia Chip Design Collaborative Center (ICDeC)
# Author: Muhammad Faudzan Abdullah
# SPDX-License-Identifier: Apache-2.0
#
# Verify generated C compiles against the real systolic driver header.
# Uses a stub pulp.h so this can run on the host without the PULP SDK.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$(dirname "$HERE")")"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
source "$ROOT/tests/strict-cflags.sh"
source "$ROOT/tests/compiler.sh"

INPUT="${1:-$ROOT/tests/inputs/int_matmul.mlir}"

icdec "$TMP/compile.err" "$INPUT" -o "$TMP/body.c"

{
  echo '#include <stdint.h>'
  echo '#include <stddef.h>'
  echo '#include "systolic_drv.h"'
  cat "$TMP/body.c"
} > "$TMP/full.c"

# Stop before the assembler: the driver has RISC-V instructions (fence) that a
# host assembler rejects. Type and prototype checks all happen before that.
gcc $STRICT_CFLAGS -S "$TMP/full.c" -I"$ROOT" -I"$HERE/stub-include" -o "$TMP/out.s"

echo "OK: generated C compiles against systolic_drv.h"
grep -q 'call.*systolic_multiply_large_hwpe' "$TMP/out.s" \
  || { echo "FAIL: no call to systolic_multiply_large_hwpe in the output" >&2; exit 1; }
echo "OK: generated C calls systolic_multiply_large_hwpe"

# Ops the accelerator cannot take stay on the CPU with a warning that says why,
# and the rest of the model still compiles. No multiply-accumulate may go to
# the CPU in silence. Arguments: input name, accelerator calls expected, text
# the warning must contain.
check_stays_on_cpu() {
  local name="$1" want_calls="$2" warning="$3" calls
  icdec "$TMP/$name.err" "$ROOT/tests/inputs/$name.mlir" -o "$TMP/$name.c"
  calls=$(grep -c systolic_multiply_large "$TMP/$name.c" || true)
  if [[ "$calls" != "$want_calls" ]]; then
    echo "FAIL: $name: $calls accelerator calls, expected $want_calls" >&2
    exit 1
  fi
  if ! grep -q "$warning" "$TMP/$name.err"; then
    echo "FAIL: $name: no warning containing '$warning'" >&2
    exit 1
  fi
  if grep -q 'malloc\|free' "$TMP/$name.c"; then
    echo "FAIL: $name: generated C uses malloc or free" >&2
    exit 1
  fi
  echo "OK: $name stays on the CPU and warns"
}

# K above what the bitstream takes
check_stays_on_cpu matmul_k_limit 1 "exceeds the accelerator limit"
check_stays_on_cpu conv_k_limit   0 "exceeds the accelerator limit"
# element types other than i16 x i16 -> i32
check_stays_on_cpu matmul_i8      0 "matmul is not i16 x i16 -> i32"
check_stays_on_cpu conv_i8        0 "convolution is not i16 x i16 -> i32"
check_stays_on_cpu simple_matmul  0 "matmul is not i16 x i16 -> i32"
# a batch larger than one
check_stays_on_cpu matmul_batch2  0 "matmul has a batch larger than one"
check_stays_on_cpu conv_batch2    0 "convolution has a batch larger than one"

# A linalg.generic that is not a plain signed matmul must not reach the
# accelerator.
check_stays_on_cpu generic_a_transposed   0 "operand stored transposed"
check_stays_on_cpu generic_body_square    0 "not as acc + a \* b on signed values"
check_stays_on_cpu generic_body_unsigned  0 "not as acc + a \* b on signed values"
check_stays_on_cpu generic_body_add_twice 0 "not as acc + a \* b on signed values"

# The named ops have the same two ways out of a plain signed matmul: indexing
# maps that transpose an operand, and a cast that widens it as unsigned.
check_stays_on_cpu matmul_named_transposed       0 "operand stored transposed or broadcast"
check_stays_on_cpu matmul_named_unsigned         0 "matmul multiplies unsigned values"
check_stays_on_cpu batch_matmul_named_transposed 0 "operand stored transposed or broadcast"

# other ops that multiply and accumulate but are not a plain matmul
check_stays_on_cpu matmul_zero_point 0 "matmul has a zero point"
check_stays_on_cpu matvec            0 "linalg.matvec is not a matrix multiply"

# convolutions that im2col does not turn into a matmul the driver can take
check_stays_on_cpu conv_zero_point 0 "convolution has a zero point"
check_stays_on_cpu conv_dilation   0 "convolution has a dilation other than one"
check_stays_on_cpu conv_depthwise  0 "depthwise convolution is one small matmul"
# a convolution written straight in linalg with its kernel laid out as FHWC; a
# model that comes from TOSA always has the HWCF layout
check_stays_on_cpu conv_named_fhwc 0 "conv_2d_nhwc_fhwc is not a convolution the accelerator takes"

# A rewrite that cannot finish must leave nothing behind. Here the second
# operand cannot become a C pointer, which the rewrite used to find out only
# after it had created ops for the first one.
OPT="$ROOT/build/bin/icdec-opt"
[[ -x "$OPT" ]] || OPT="$ROOT/icdec-opt"
left=$("$OPT" "$ROOT/tests/inputs/matmul_late_fail.mlir" \
         --icdec-matmul-to-systolic 2> /dev/null | grep -c 'emitc\.' || true)
if [[ "$left" != 0 ]]; then
  echo "FAIL: matmul_late_fail: a failed rewrite left $left emitc ops behind" >&2
  exit 1
fi
echo "OK: matmul_late_fail leaves the IR untouched"

# An operand that is a slice of a larger buffer is not M x K elements in a
# row, which is what the driver reads. It must stay on the CPU, and the model
# must still compile.
check_stays_on_cpu matmul_slice_offset 0 "operand that is a slice of a larger buffer"
check_stays_on_cpu matmul_slice_stride 0 "operand that is a slice of a larger buffer"
check_stays_on_cpu matmul_subview_cols 0 "operand that is a slice of a larger buffer"
check_stays_on_cpu matmul_subview_rows 0 "operand that is a slice of a larger buffer"

# The other way round: work that does go to the accelerator gets no warning.
# Arguments: input name, accelerator calls expected.
check_offloaded_quietly() {
  local name="$1" want_calls="$2" calls
  icdec "$TMP/$name.err" "$ROOT/tests/inputs/$name.mlir" -o "$TMP/$name.c"
  calls=$(grep -c 'systolic_multiply_large_hwpe(' "$TMP/$name.c" || true)
  if [[ "$calls" != "$want_calls" ]]; then
    echo "FAIL: $name: $calls accelerator calls, expected $want_calls" >&2
    exit 1
  fi
  if grep -q 'warning:' "$TMP/$name.err"; then
    echo "FAIL: $name: warns although everything is offloaded" >&2
    grep 'warning:' "$TMP/$name.err" >&2
    exit 1
  fi
  echo "OK: $name is offloaded without a warning"
}

check_offloaded_quietly int_matmul 1
check_offloaded_quietly conv_accel 1

# Input the compiler does not support is refused up front, with a message that
# says what is wrong. Arguments: input name, text the error must contain.
check_rejected() {
  local name="$1" message="$2"
  if "$ROOT/icdecompiler" "$ROOT/tests/inputs/$name.mlir" -o "$TMP/$name.c" \
       > /dev/null 2> "$TMP/$name.err"; then
    echo "FAIL: $name: compiled, expected an error" >&2
    exit 1
  fi
  if ! grep -q "$message" "$TMP/$name.err"; then
    echo "FAIL: $name: no error containing '$message'" >&2
    exit 1
  fi
  echo "OK: $name is rejected with a clear message"
}

check_rejected reject_dynamic_shape  "has a dynamic shape"
check_rejected reject_unranked       "has no rank"
check_rejected reject_element_type   "element type that is not supported"
check_rejected reject_call           "calls between functions are not supported"
check_rejected reject_rank0_constant "rank-0 constant is not supported"
check_rejected reject_no_function    "no function to compile"
check_rejected reject_branch         "has more than one block"

# A declaration without a body is not code to compile. It used to crash the
# compiler.
if ! "$ROOT/icdecompiler" "$ROOT/tests/inputs/unused_declaration.mlir" --cpu \
     -o "$TMP/unused_declaration.c" > /dev/null 2> "$TMP/unused_declaration.err"; then
  echo "FAIL: unused_declaration: the compiler stopped on a declaration" >&2
  exit 1
fi
echo "OK: unused_declaration compiles past a declaration without a body"

# The C that comes out has to be C a compiler accepts, with every warning
# counted as an error. Arguments: input name, mode.
check_valid_c() {
  local name="$1" mode="${2:-}"
  if ! "$ROOT/icdecompiler" "$ROOT/tests/inputs/$name.mlir" $mode -o "$TMP/$name.c" \
       > /dev/null 2> "$TMP/$name.err"; then
    echo "FAIL: $name: does not compile${mode:+ with $mode}" >&2
    grep -m1 'error:' "$TMP/$name.err" >&2 || true
    exit 1
  fi
  if ! gcc $STRICT_CFLAGS -S "$TMP/$name.c" -I"$ROOT" -I"$HERE/stub-include" \
       -o /dev/null 2> "$TMP/$name.gcc"; then
    echo "FAIL: $name: the generated C is not valid${mode:+ with $mode}" >&2
    grep -m1 'error:' "$TMP/$name.gcc" >&2 || true
    exit 1
  fi
  echo "OK: $name compiles to valid C${mode:+ with $mode}"
}

# A whole model in float, the shape of HAR. Nothing in it fits the accelerator,
# and all of it still has to come out as C on either path.
check_valid_c har_model
check_valid_c har_model --cpu

# A function that returns its result. C cannot return an array, so the result
# becomes one more array parameter, after the inputs.
check_valid_c returns_tensor --cpu
if ! grep -qE 'add_two\(float v[0-9]+\[4\], float v[0-9]+\[4\], float v[0-9]+\[4\]\)' \
     "$TMP/returns_tensor.c"; then
  echo "FAIL: returns_tensor: the result is not an output parameter" >&2
  grep 'add_two' "$TMP/returns_tensor.c" >&2 || true
  exit 1
fi
echo "OK: returns_tensor passes its result through an output parameter"

# The generated C has to declare every function it calls: gcc 14 and later
# refuse a call to an undeclared function. Arguments: input name, mode.
check_declares_calls() {
  local name="$1" mode="${2:-}"
  icdec "$TMP/compile.err" "$ROOT/tests/inputs/$name.mlir" $mode -o "$TMP/$name.c"
  if ! gcc -fsyntax-only -Werror=implicit-function-declaration \
       "$TMP/$name.c" -I"$ROOT" -I"$HERE/stub-include" 2> "$TMP/$name.err"; then
    echo "FAIL: $name: generated C calls a function it does not declare" >&2
    grep 'implicit declaration' "$TMP/$name.err" >&2 || true
    exit 1
  fi
  echo "OK: $name declares every function it calls"
}

# a copy that stays in the output becomes a memcpy
check_declares_calls copy_reads_dest --cpu

# The same input must give the same C every time, byte for byte, or a rebuild
# shows up as a change in the generated file. This input has buffers of two
# element types, so two arenas, whose numbering used to vary between runs.
icdec "$TMP/compile.err" "$ROOT/tests/inputs/conv_q88.mlir" -o "$TMP/same_0.c"
for run in 1 2 3 4 5 6 7 8 9; do
  icdec "$TMP/compile.err" "$ROOT/tests/inputs/conv_q88.mlir" -o "$TMP/same_$run.c"
  if ! cmp -s "$TMP/same_0.c" "$TMP/same_$run.c"; then
    echo "FAIL: conv_q88: two compilations of the same input differ" >&2
    diff "$TMP/same_0.c" "$TMP/same_$run.c" | head -4 >&2
    exit 1
  fi
done
echo "OK: conv_q88 compiles to the same C every time"

# The summary has to agree with the generated code. Arguments: input name,
# mode, a line the summary must contain (runs of spaces count as one).
check_summary() {
  local name="$1" mode="$2" want="$3"
  icdec "$TMP/$name.err" "$ROOT/tests/inputs/$name.mlir" $mode -o "$TMP/$name.c"
  if ! tr -s ' ' < "$TMP/$name.err" | grep -qF "$want"; then
    echo "FAIL: $name: the summary has no line '$want'" >&2
    sed -n '/ICDeCompiler summary/,$p' "$TMP/$name.err" >&2
    exit 1
  fi
  echo "OK: $name summary has '$want'"
}

# the same work is counted the same on either side
check_summary conv_accel ""    "on accelerator : 192 (100%) in 1 calls"
check_summary conv_accel --cpu "on CPU : 192 (100%)"
# a multiply-accumulate counts whatever its width
check_summary matmul_i64 --cpu "MACs total : 24"
# scratch memory is every static buffer: one outside the arena, 4 x int32_t,
# and one of bool, a byte each
check_summary copy_reads_dest --cpu "scratch memory : 16 bytes"
check_summary bool_buffer     --cpu "scratch memory : 4 bytes"

# An element-wise multiply accumulates nothing, so it is not work the
# accelerator could take: nothing is counted and nothing is warned about.
check_summary elementwise_mul "" "MACs total : 0"
if grep -q 'warning:' "$TMP/elementwise_mul.err"; then
  echo "FAIL: elementwise_mul: warns although it has no multiply-accumulate" >&2
  grep 'warning:' "$TMP/elementwise_mul.err" >&2
  exit 1
fi
echo "OK: elementwise_mul gets no warning"

# The command line. A mistake is answered with a message that names it and
# exit code 2, never by compiling something else.
CLI="$ROOT/icdecompiler"
IN="$ROOT/tests/inputs/int_matmul.mlir"

if ! "$CLI" --help > "$TMP/help.txt" 2> /dev/null \
   || ! grep -q '^usage: icdecompiler' "$TMP/help.txt"; then
  echo "FAIL: --help does not print the usage and exit with 0" >&2
  exit 1
fi
if ! "$CLI" --version 2> /dev/null | grep -qE '^icdecompiler [0-9]'; then
  echo "FAIL: --version does not print a version" >&2
  exit 1
fi
echo "OK: --help and --version answer and exit with 0"

"$CLI" "$IN" --cpu -o "$TMP/after.c" > /dev/null 2>&1
if ! "$CLI" --cpu -o "$TMP/before.c" "$IN" > /dev/null 2>&1 \
   || ! cmp -s "$TMP/after.c" "$TMP/before.c"; then
  echo "FAIL: options before the input file do not give the same output" >&2
  exit 1
fi
echo "OK: options are accepted before and after the input file"

# Arguments: text the message must contain, then the command line to try.
check_usage_error() {
  local message="$1" status=0
  shift
  "$CLI" "$@" > /dev/null 2> "$TMP/usage.err" || status=$?
  if [[ $status -ne 2 ]] || ! grep -q -- "$message" "$TMP/usage.err"; then
    echo "FAIL: 'icdecompiler $*' should say '$message' and exit with 2;" \
         "it exited with $status" >&2
    cat "$TMP/usage.err" >&2
    exit 1
  fi
}

check_usage_error "-o needs a file name"   "$IN" -o
check_usage_error "-o needs a file name"   -o --cpu "$IN"
check_usage_error "unknown option: --fast" "$IN" --fast
check_usage_error "no input file"          --cpu
check_usage_error "more than one input"    "$IN" "$IN"
check_usage_error "no such file"           "$TMP/missing.mlir"
echo "OK: a mistake on the command line is named and exits with 2"

# A compilation that fails must leave the previous output alone. It used to
# empty the file first, and the next build step then picked up the empty file.
echo "previous output" > "$TMP/kept.c"
if "$CLI" "$ROOT/tests/inputs/reject_branch.mlir" -o "$TMP/kept.c" > /dev/null 2>&1; then
  echo "FAIL: reject_branch compiled, expected an error" >&2
  exit 1
fi
if [[ "$(cat "$TMP/kept.c")" != "previous output" ]]; then
  echo "FAIL: a failed compilation overwrote the previous output" >&2
  exit 1
fi
if compgen -G "$TMP/kept.c.part.*" > /dev/null; then
  echo "FAIL: a failed compilation left a partial file behind" >&2
  exit 1
fi
echo "OK: a failed compilation leaves the previous output as it was"

# The model name becomes a C function and the prefix of the weight arrays.
# build_model.sh checks it before anything is run, so this needs no Python.
BUILD="$ROOT/model-tools/build_model.sh"
status=0
"$BUILD" --q88 "$ROOT/model-tools/examples/tiny-cnn/tiny_cnn_float.tflite" \
    har-live -o "$TMP/named" > /dev/null 2> "$TMP/named.err" || status=$?
if [[ $status -ne 2 ]] || ! grep -q "cannot be a name in C" "$TMP/named.err"; then
  echo "FAIL: build_model.sh took 'har-live' as a model name" >&2
  cat "$TMP/named.err" >&2
  exit 1
fi
if ! "$BUILD" --help 2> /dev/null | grep -q '^usage: build_model.sh'; then
  echo "FAIL: build_model.sh --help does not print the usage and exit with 0" >&2
  exit 1
fi
echo "OK: build_model.sh refuses a model name that is not a name in C"

# Without its Python packages build_model.sh has to say how to get them. A
# numpy that cannot be imported stands in for one that is not installed.
mkdir -p "$TMP/nopkg/numpy"
echo 'raise ImportError("not installed")' > "$TMP/nopkg/numpy/__init__.py"
status=0
PYTHONPATH="$TMP/nopkg" "$BUILD" --q88 \
    "$ROOT/model-tools/examples/tiny-cnn/tiny_cnn_float.tflite" tiny \
    -o "$TMP/nopkg/out" > /dev/null 2> "$TMP/nopkg.err" || status=$?
if [[ $status -eq 0 ]] || ! grep -q "run setup.sh first" "$TMP/nopkg.err"; then
  echo "FAIL: build_model.sh does not point at setup.sh when numpy is missing" >&2
  cat "$TMP/nopkg.err" >&2
  exit 1
fi
if ! "$ROOT/setup.sh" --help 2> /dev/null | grep -q '^usage: setup.sh'; then
  echo "FAIL: setup.sh --help does not print the usage and exit with 0" >&2
  exit 1
fi
echo "OK: build_model.sh points at setup.sh when its Python packages are missing"

# With -o name.c the compiler writes name.h as well: the prototype, with the
# argument names of the MLIR function. Compiled into one file with the C code,
# the two have to agree.
icdec "$TMP/compile.err" "$IN" -o "$TMP/withheader.c"
if ! grep -q '^#ifndef ICDEC_WITHHEADER_H$' "$TMP/withheader.h" \
   || ! tr '\n' ' ' < "$TMP/withheader.h" | tr -s ' ' \
        | grep -qF 'int32_t matmul_i16(int16_t A[8][8], int16_t B[8][8], int32_t C[8][8]);'; then
  echo "FAIL: the header next to the C file has no guard or not the expected prototype" >&2
  cat "$TMP/withheader.h" >&2 || true
  exit 1
fi
{
  echo '#include "withheader.h"'
  cat "$TMP/withheader.c"
} > "$TMP/both.c"
gcc $STRICT_CFLAGS -S -I"$TMP" -I"$ROOT" -I"$HERE/stub-include" "$TMP/both.c" -o /dev/null
echo "OK: a header with the prototype is written next to the C file"

# The top of the generated C: where it comes from, only the headers it uses,
# and no name that C reserves (two leading underscores).
if ! head -1 "$TMP/withheader.c" \
     | grep -q '^/\* Generated by ICDeCompiler .* from int_matmul.mlir, for the accelerator\.'; then
  echo "FAIL: the generated C does not start by saying where it comes from" >&2
  head -2 "$TMP/withheader.c" >&2
  exit 1
fi
if grep -q 'stdlib.h' "$TMP/withheader.c" "$TMP/same_0.c"; then
  echo "FAIL: the generated C includes stdlib.h, which it does not use" >&2
  exit 1
fi
if ! grep -q 'icdec_arena' "$TMP/same_0.c" || grep -q '__icdec' "$TMP/same_0.c"; then
  echo "FAIL: the static buffers are not named icdec_arena..., without leading underscores" >&2
  exit 1
fi
echo "OK: the generated C says where it comes from and uses no reserved name"
