#!/usr/bin/env bash
# Copyright 2026 Indonesia Chip Design Collaborative Center (ICDeC)
# Author: Muhammad Faudzan Abdullah
# SPDX-License-Identifier: Apache-2.0
#
# Package the built compiler and model tools so they can be used without
# building LLVM.
#
#   ./make-release.sh
#
# Produces icdecompiler-bin-<date>.tar.gz. Upload it as a GitHub release.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD="$HERE/build/bin"
STAGE="$(mktemp -d)"
DIST="$STAGE/icdecompiler"
DATE=$(date +%Y%m%d)
OUT="$HERE/icdecompiler-bin-${DATE}.tar.gz"

trap 'rm -rf "$STAGE"' EXIT

for tool in icdec-opt icdec-translate; do
    [[ -x "$BUILD/$tool" ]] || { echo "missing $BUILD/$tool; build first" >&2; exit 1; }
done

mkdir -p "$DIST"

# Stripping drops debug symbols the tools do not need, roughly a quarter of the
# size.
for tool in icdec-opt icdec-translate; do
    cp "$BUILD/$tool" "$DIST/"
    strip "$DIST/$tool"
done

cp "$HERE/icdecompiler" "$DIST/"
cp "$HERE/VERSION" "$DIST/"
cp "$HERE/setup.sh" "$DIST/"
cp "$HERE/systolic_drv.h" "$DIST/"

# Tracked files only: no venv, no caches, no lab models that are gitignored.
# Note this packages the last commit, not uncommitted edits.
git -C "$HERE" archive HEAD model-tools runtime | tar -x -C "$DIST"

cat > "$DIST/README.md" <<'EOF'
# ICDeCompiler, binary release

Compiler and model tools, ready to use without building LLVM.

## Contents

    icdecompiler            compiler driver
    setup.sh                sets up the Python environment of model-tools
    icdec-opt               MLIR pass pipeline
    icdec-translate         MLIR to C
    model-tools/            weight extraction, importers, verification
    runtime/                soft-float expf for cores without an FPU
    systolic_drv.h          HWPE driver for the MatMulFIB accelerator

## Setup

    ./setup.sh

That creates model-tools/.venv with what a model that comes as a .tflite
needs. A SavedModel or a .keras file is converted first, which needs
TensorFlow:

    ./setup.sh --convert

## Use

    ./model-tools/build_model.sh --int8 model.tflite net -o out/
    ./model-tools/build_model.sh --q88  model_float.tflite net -o out/ --array

Produces net.c, net.h, net_weights.c, net_weights.h and net.mlir in out/.
net.h has the prototype and net_infer(input, output), which runs the model
with its weights filled in.

In array mode the generated code includes systolic_drv.h. The copy here is the
HWPE driver for the MatMulFIB accelerator on PULPissimo, K up to 128 per call.
It stages operands in a scratch region at SYSTOLIC_HWPE_TCDM_BASE, 0x1C010000
unless you define it before the include. Nothing else may live there.

Needs a Linux with a glibc not much older than the machine that built this.
EOF

tar czf "$OUT" -C "$STAGE" icdecompiler

echo "wrote $OUT"
ls -lh "$OUT"