#!/usr/bin/env bash
# Copyright 2026 Indonesia Chip Design Collaborative Center (ICDeC)
# Author: Muhammad Faudzan Abdullah
# SPDX-License-Identifier: Apache-2.0
#
# Set up the Python side of ICDeCompiler: a virtual environment in
# model-tools/.venv with the packages that model-tools needs.
#
#   ./setup.sh             what a .tflite model needs, about 150 MB
#   ./setup.sh --convert   plus TensorFlow, to start from a SavedModel or a
#                          .keras file, about 2 GB more
#
# It can be run again at any time: what is already there is kept.
# build_model.sh finds the environment by itself, so nothing has to be
# activated afterwards.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS="$HERE/model-tools"
REQUIREMENTS="requirements.txt"

usage() {
  cat <<'EOF'
usage: setup.sh [--convert]

Create model-tools/.venv and install the Python packages model-tools needs.

  --convert    also install TensorFlow, which is needed only to start from a
               SavedModel or a .keras file instead of a .tflite
  -h, --help   show this help
EOF
}

case "${1:-}" in
  "")          ;;
  --convert)   REQUIREMENTS="requirements-convert.txt" ;;
  -h|--help)   usage; exit 0 ;;
  *)           echo "setup.sh: unknown option: $1" >&2
               echo "try 'setup.sh --help'" >&2
               exit 2 ;;
esac

if ! command -v python3 > /dev/null; then
  echo "setup.sh: python3 is not installed" >&2
  exit 1
fi

if [[ ! -x "$TOOLS/.venv/bin/python3" ]]; then
  echo "==> creating model-tools/.venv"
  if ! python3 -m venv "$TOOLS/.venv"; then
    echo "setup.sh: python3 could not create a virtual environment;" \
         "on Debian and Ubuntu that needs the python3-venv package" >&2
    exit 1
  fi
fi

echo "==> installing the packages in model-tools/$REQUIREMENTS"
"$TOOLS/.venv/bin/python3" -m pip install --quiet -r "$TOOLS/$REQUIREMENTS"

echo
if [[ -x "$HERE/build/bin/icdec-opt" || -x "$HERE/icdec-opt" ]]; then
  echo "ready: $("$HERE/icdecompiler" --version). Try"
else
  echo "The Python side is ready. The compiler itself is not built yet; see"
  echo "\"Building from source\" in README.md. After that, try"
fi
echo "  ./model-tools/build_model.sh --q88 model-tools/examples/tiny-cnn/tiny_cnn_float.tflite tiny -o out/"
