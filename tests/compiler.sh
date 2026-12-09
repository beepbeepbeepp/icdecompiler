# Copyright 2026 Indonesia Chip Design Collaborative Center (ICDeC)
# Author: Muhammad Faudzan Abdullah
# SPDX-License-Identifier: Apache-2.0
#
# Shared by the test suites: run the compiler, and stop loudly when it fails.
#
# A test compiles its input before it can check anything. When that first step
# failed, the scripts used to stop without a word, because what the compiler
# had said was thrown away. icdec keeps it and prints it.
#
#   icdec ERRFILE ARGS...    run "icdecompiler ARGS...", its stderr in ERRFILE
icdec() {
  local err="$1"
  shift
  if ! "$ROOT/icdecompiler" "$@" > /dev/null 2> "$err"; then
    echo "FAIL: the compiler stopped with an error. It was run as" >&2
    echo "  icdecompiler $*" >&2
    sed 's/^/  /' "$err" >&2
    exit 1
  fi
}
