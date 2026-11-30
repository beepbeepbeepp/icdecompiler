#!/usr/bin/env bash
# Copyright 2026 Indonesia Chip Design Collaborative Center (ICDeC)
# Author: Muhammad Faudzan Abdullah
# SPDX-License-Identifier: Apache-2.0
#
# Turn a trained model into C source ready to compile for the target.
#
#   ./build_model.sh --int8 model_int8.tflite har -o out/
#   ./build_model.sh --q88  model_float.tflite har -o out/ --array
#
# INT8 starts from a quantized .tflite and runs on the CPU.
# Q8.8 starts from a float .tflite and is what the systolic array expects. A
# SavedModel directory or a .keras file is taken as well: it is converted to a
# float .tflite first, which is the one step that needs TensorFlow.
#
# Produces, in the output directory:
#   <name>.mlir          model structure as TOSA
#   <name>.c             inference code
#   <name>_weights.c/.h  weights and quantization parameters

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS="$HERE/tools"
COMPILER="${ICDECOMPILER:-$HERE/../icdecompiler}"

usage() {
    cat >&2 <<'EOF'
usage: build_model.sh --int8|--q88 <model> <name> [-o outdir] [--array] [-v]

  --int8    quantized .tflite input, INT8 weights
  --q88     float .tflite input, Q8.8 weights (a SavedModel directory or a
            .keras file is converted first, which needs TensorFlow)
  --array   offload matmul to the systolic array (default: CPU only)
  -v        show TensorFlow's start-up messages as well
EOF
    exit 1
}

[[ $# -lt 3 ]] && usage

FORMAT="$1"; shift
MODEL="$1"; shift
NAME="$1"; shift
OUTDIR="."
MODE="--cpu"
VERBOSE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        -o)      OUTDIR="$2"; shift 2 ;;
        --array) MODE=""; shift ;;
        -v)      VERBOSE=1; shift ;;
        *)       echo "unknown option: $1" >&2; usage ;;
    esac
done

case "$FORMAT" in
    --int8) EXTRACT="extract_weights.py";     IMPORT="tflite_to_tosa.py" ;;
    --q88)  EXTRACT="extract_weights_q88.py"; IMPORT="tflite_to_tosa_q88.py" ;;
    *)      echo "unknown format: $FORMAT" >&2; usage ;;
esac

[[ -e "$MODEL" ]] || { echo "no such model: $MODEL" >&2; exit 1; }
[[ -x "$COMPILER" ]] || { echo "compiler not found: $COMPILER" >&2; exit 1; }

mkdir -p "$OUTDIR"

# TensorFlow prints start-up notices about GPUs and CPU features on stderr.
# The tools themselves only write to stdout, so stderr is kept in a log and
# shown only when a step fails, or always with -v.
LOG="$OUTDIR/${NAME}.log"
: > "$LOG"
run_python() {
    if [[ $VERBOSE -eq 1 ]]; then
        python3 "$@"
    elif ! python3 "$@" 2>> "$LOG"; then
        cat "$LOG" >&2
        exit 1
    fi
}

if [[ "$FORMAT" == "--q88" && "$MODEL" != *.tflite ]]; then
    echo "==> converting to float TFLite"
    run_python "$TOOLS/to_float_tflite.py" "$MODEL" -o "$OUTDIR/${NAME}_float.tflite"
    MODEL="$OUTDIR/${NAME}_float.tflite"
    echo
fi

echo "==> extracting weights"
run_python "$TOOLS/$EXTRACT" "$MODEL" -o "$OUTDIR/${NAME}_weights" --prefix "$NAME"

echo
echo "==> importing model structure to TOSA"
run_python "$TOOLS/$IMPORT" "$MODEL" -o "$OUTDIR/${NAME}.mlir" --name "$NAME"

echo
echo "==> compiling to C"
"$COMPILER" "$OUTDIR/${NAME}.mlir" $MODE -o "$OUTDIR/${NAME}.c"

echo
echo "done. generated in $OUTDIR:"
ls -1 "$OUTDIR/${NAME}".* "$OUTDIR/${NAME}_weights".* 2>/dev/null | sed 's/^/  /'