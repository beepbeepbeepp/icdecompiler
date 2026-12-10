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
#   <name>.h             its prototype, and <name>_infer(), which runs the
#                        model with the weights below filled in
#   <name>_weights.c/.h  weights and quantization parameters

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS="$HERE/tools"
COMPILER="${ICDECOMPILER:-$HERE/../icdecompiler}"

# Use the environment that setup.sh makes, unless another one is active.
if [[ -z "${VIRTUAL_ENV:-}" && -x "$HERE/.venv/bin/python3" ]]; then
    PATH="$HERE/.venv/bin:$PATH"
fi

usage() {
    cat <<'EOF'
usage: build_model.sh --int8|--q88 [options] <model> <name>

  --int8      quantized .tflite input, INT8 weights
  --q88       float .tflite input, Q8.8 weights (a SavedModel directory or a
              .keras file is converted first, which needs TensorFlow)

  <name>      name of the generated C function and prefix of its symbols

  -o DIR      directory for the generated files (default: the current one)
  --array     offload matmul to the systolic array (default: CPU only)
  -v          show TensorFlow's start-up messages as well
  --version   show the version
  -h, --help  show this help

Options may come in any order, before or after the model and the name.
EOF
}

# A mistake on the command line: say what it is, point at --help, exit 2.
die() {
    echo "build_model.sh: $1" >&2
    echo "try 'build_model.sh --help'" >&2
    exit 2
}

FORMAT=""
MODEL=""
NAME=""
OUTDIR="."
MODE="--cpu"
VERBOSE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage; exit 0 ;;
        --version)
            exec "$COMPILER" --version ;;
        --int8|--q88)
            [[ -z "$FORMAT" ]] || die "both $FORMAT and $1 given; choose one"
            FORMAT="$1"; shift ;;
        -o)
            # A value that starts with a dash is the next option.
            [[ $# -ge 2 && "$2" != -* ]] || die "-o needs a directory"
            OUTDIR="$2"; shift 2 ;;
        --array)
            MODE=""; shift ;;
        -v)
            VERBOSE=1; shift ;;
        -*)
            die "unknown option: $1" ;;
        *)
            if [[ -z "$MODEL" ]]; then
                MODEL="$1"
            elif [[ -z "$NAME" ]]; then
                NAME="$1"
            else
                die "one model and one name are expected; '$1' is one too many"
            fi
            shift ;;
    esac
done

case "$FORMAT" in
    --int8) EXTRACT="extract_weights.py";     IMPORT="tflite_to_tosa.py" ;;
    --q88)  EXTRACT="extract_weights_q88.py"; IMPORT="tflite_to_tosa_q88.py" ;;
    *)      die "choose a number format: --int8 or --q88" ;;
esac

[[ -n "$MODEL" ]] || die "no model given"
[[ -n "$NAME" ]]  || die "no name given for the generated function"

# The name becomes a C function and the prefix of every weight array.
[[ "$NAME" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] \
    || die "'$NAME' cannot be a name in C; use letters, digits and underscores, not starting with a digit"

[[ -e "$MODEL" ]] || die "no such model: $MODEL"
[[ -x "$COMPILER" ]] || { echo "compiler not found: $COMPILER" >&2; exit 1; }

if ! python3 -c "import numpy, tflite" 2> /dev/null; then
    echo "build_model.sh: python3 has no numpy and tflite packages;" \
         "run setup.sh first, it is next to the model-tools directory" >&2
    exit 1
fi

mkdir -p "$OUTDIR"

# TensorFlow prints start-up notices about GPUs and CPU features on stderr.
# Only the conversion step loads it. Its stderr is kept in a log and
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

# The other tools are quiet on stderr unless they have a warning to give, such
# as weights that do not fit Q8.8, and that has to be seen.
echo "==> extracting weights"
python3 "$TOOLS/$EXTRACT" "$MODEL" -o "$OUTDIR/${NAME}_weights" --prefix "$NAME"

echo
echo "==> importing model structure to TOSA"
python3 "$TOOLS/$IMPORT" "$MODEL" -o "$OUTDIR/${NAME}.mlir" --name "$NAME"

echo
echo "==> compiling to C"
"$COMPILER" "$OUTDIR/${NAME}.mlir" $MODE -o "$OUTDIR/${NAME}.c"
python3 "$TOOLS/infer_header.py" "$OUTDIR/${NAME}.h" "$OUTDIR/${NAME}_weights.h" --prefix "$NAME"

echo
echo "done. generated in $OUTDIR:"
ls -1 "$OUTDIR/${NAME}".* "$OUTDIR/${NAME}_weights".* 2>/dev/null | sed 's/^/  /'