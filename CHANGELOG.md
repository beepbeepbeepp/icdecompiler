# Changelog

## 1.0.0

First release.

### Compiler

- Compiles TOSA (or linalg) MLIR to C for RISC-V: one function per model,
  static memory only, no `malloc`.
- Sends convolutions, through im2col, and matrix multiplies to the 8×8 systolic
  array. A layer goes there when it is Q8.8 (16-bit operands, 32-bit result),
  has K up to 128, a batch of one, no zero point and no dilation.
- Every layer with multiply-accumulate work that stays on the CPU gets one
  warning that says why.
- Refuses input it does not support, with a message that names the problem:
  shapes that are not fixed, element types it does not take, calls between
  functions, branches between blocks.
- Prints a summary after each compilation: multiply-accumulates in total, on
  the accelerator and on the CPU, and the scratch memory.
- The generated function returns a status: 0, or the error code of the
  accelerator driver.
- Writes `name.h`, with the prototype, next to `name.c`.
- The same input gives the same C every time.
- `--help`, `--version`, options in any order. A compilation that fails leaves
  the previous output as it was.

### Model tools

- `build_model.sh` goes from a model file to C in one command: `--int8` for a
  quantized `.tflite`, which runs on the CPU, and `--q88` for a float
  `.tflite`, which is what the accelerator takes.
- The Q8.8 path reads the layers from the model. A SavedModel or a `.keras`
  file is converted first; that is the only step that needs TensorFlow.
- `name.h` gets `name_infer(input, output)`, which runs the model with its
  weights filled in.
- `verify_c.py` and `verify_q88.py` compare the generated code with the model
  itself, run by the TFLite interpreter.
- A stand-in for the accelerator driver, to check an accelerator build on a PC.
- `setup.sh` creates the Python environment, with pinned versions.
- What the importers do not take is refused with the reason: an activation
  other than ReLU, a quantized model given to `--q88`, a float model given to
  `--int8`, a model without layers.

### Known limits

- The generated code is correct, not fast: no fusion, no tiling, no
  vectorization.
- INT8 models do not reach the accelerator.
- The Q8.8 importer takes models made of Conv1D, max pooling, global average
  pooling and dense layers, with ReLU.
- A layer with K above 128 stays on the CPU.
- `transpose_conv2d` is not supported.
