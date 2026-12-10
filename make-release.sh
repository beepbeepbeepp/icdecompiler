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
# Produces icdecompiler-bin-<version>.tar.gz. Upload it as a GitHub release.
#
# A package is made from the last commit. So that the package is that commit
# and nothing else, the script refuses to run with uncommitted changes, brings
# the build up to date, and runs the tests before it packs anything.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD="$HERE/build/bin"
STAGE="$(mktemp -d)"
DIST="$STAGE/icdecompiler"
VERSION="$(cat "$HERE/VERSION")"
COMMIT="$(git -C "$HERE" rev-parse --short HEAD)"
OUT="$HERE/icdecompiler-bin-${VERSION}.tar.gz"

trap 'rm -rf "$STAGE"' EXIT

# Part of the package is copied from the files on disk and part is taken from
# the last commit. With uncommitted changes the two would not be the same
# version of the source.
if ! git -C "$HERE" diff --quiet HEAD --; then
    echo "make-release.sh: there are uncommitted changes; commit them first" >&2
    git -C "$HERE" status --short --untracked-files=no >&2
    exit 1
fi

# The programs have to be built from that commit, and that commit has to pass.
if [[ ! -f "$HERE/build/CMakeCache.txt" ]]; then
    echo "make-release.sh: no build directory; see \"Building from source\" in README.md" >&2
    exit 1
fi
echo "==> bringing the build up to date"
cmake --build "$HERE/build"

echo "==> running the tests"
if ! "$HERE/tests/run-all.sh" > "$STAGE/tests.log" 2>&1; then
    echo "make-release.sh: the tests fail; nothing was packaged" >&2
    tail -15 "$STAGE/tests.log" >&2
    exit 1
fi
echo "    $(grep -c '^OK' "$STAGE/tests.log") checks passed," \
     "$(grep -c '^SKIP' "$STAGE/tests.log" || true) skipped"

echo "==> packaging version $VERSION, commit $COMMIT"
mkdir -p "$DIST"

# Stripping drops debug symbols the tools do not need, roughly a quarter of the
# size.
for tool in icdec-opt icdec-translate; do
    cp "$BUILD/$tool" "$DIST/"
    strip "$DIST/$tool"
done

cp "$HERE/icdecompiler" "$DIST/"
cp "$HERE/setup.sh" "$DIST/"
cp "$HERE/systolic_drv.h" "$DIST/"
cp "$HERE/LICENSE" "$DIST/"
cp "$HERE/CHANGELOG.md" "$DIST/"

# The version a package reports names the commit it was made from, so that a
# file generated with it can be traced back to the source.
echo "$VERSION ($COMMIT)" > "$DIST/VERSION"

# Tracked files only: no venv, no caches, no lab models that are gitignored.
git -C "$HERE" archive HEAD model-tools runtime | tar -x -C "$DIST"

# What the programs need from the machine they run on.
{
    echo "ICDeCompiler $VERSION, commit $COMMIT, packaged $(date -u +%Y-%m-%d)"
    echo
    echo "C library of the machine that built it:"
    echo "  $(ldd --version | head -1)"
    echo
    echo "Shared libraries icdec-opt and icdec-translate need:"
    ldd "$DIST/icdec-opt" "$DIST/icdec-translate" | awk '/=>/ { print "  " $1 }' | sort -u
} > "$DIST/BUILD-INFO.txt"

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
    VERSION                 version and the commit it was built from
    CHANGELOG.md            what changed in each version
    BUILD-INFO.txt          what the programs need from the machine
    LICENSE                 Apache License 2.0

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

Needs a Linux with a C library not much older than the one named in
BUILD-INFO.txt.
EOF

tar czf "$OUT" -C "$STAGE" icdecompiler

echo "wrote $OUT"
ls -lh "$OUT"
