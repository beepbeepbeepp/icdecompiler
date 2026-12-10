# model-tools

Turns a trained CNN into C code that runs on RISC-V, with or without a systolic
array. Works alongside ICDeCompiler, which handles the model structure; this
handles weights and quantization.

## Setup

```bash
../setup.sh
```

That creates `.venv` here with what both paths need when the model comes as a
`.tflite`, about 150 MB. `build_model.sh` finds it by itself, so nothing has
to be activated. Starting from a SavedModel or a `.keras` file, or rebuilding
the example models, needs TensorFlow as well, about 2 GB more:

```bash
../setup.sh --convert
```

The packages and their versions are listed in `requirements.txt` and
`requirements-convert.txt`. They are the ones the tests run with, on Python
3.12. The scripts under `tools/` can be run on their own with
`.venv/bin/python3`.

ICDeCompiler must already be built. If it is not at `../icdecompiler`, set
`ICDECOMPILER` to the path of its executable.

## Usage

One command, from model to C:

```bash
# INT8 model, runs on the CPU
./build_model.sh --int8 model_int8.tflite har -o out/

# float model to Q8.8, matmul goes to the systolic array
./build_model.sh --q88 model_float.tflite har -o out/ --array
```

The Q8.8 path reads a float `.tflite`. A SavedModel directory or a `.keras`
file can be given in its place: it is converted first, with
`tools/to_float_tflite.py`, and that is the only step of the Q8.8 path that
needs TensorFlow.

Produces these files in `out/`:

| File | Contents |
|---|---|
| `har.mlir` | model structure as TOSA |
| `har.c` | inference code |
| `har.h` | its prototype, and `har_infer()`, which runs the model with its weights filled in |
| `har_weights.c` `.h` | weights and quantization parameters |

The name `har` sets the symbol prefix in the C code and the name of the
inference function.

## Which one to use

| | INT8 | Q8.8 |
|---|---|---|
| Input | quantized `.tflite` | float `.tflite` |
| Weights | 1 byte per value | 2 bytes per value |
| Quantization | per-channel scale, calibrated | uniform scale |
| Systolic array | needs conversion | direct |

For a CPU-only target, INT8 uses less memory. For the array, Q8.8 is what the
driver takes.

Start Q8.8 from the float model rather than an INT8 `.tflite`, so the values
are rounded once instead of twice.

## Supported layers

| Layer | INT8 | Q8.8 |
|---|---|---|
| Conv1D | yes | yes |
| Conv2D | yes | no |
| DepthwiseConv1D, DepthwiseConv2D | yes | no |
| Dense, with or without bias | yes | yes |
| MaxPooling | yes | 1D |
| GlobalAveragePooling | yes | 1D |
| Add, for residual connections, same-shape inputs only | yes | no |
| Reshape, and Flatten in a model with a fixed batch of one | yes | no |
| ReLU | yes | yes |
| Softmax at the end, skipped since the largest output is the same | yes | yes |

Not yet supported on either path: LSTM, GRU, AveragePooling, Transpose, Add
with broadcasting, and activations other than ReLU.

Flatten needs the fixed batch because the converter otherwise computes the new
shape at run time, with operators the importer does not take. Give the model a
batch size of one before converting: `keras.Input(shape=..., batch_size=1)`.

INT8 models run on the CPU. Their convolutions and dense layers carry zero
points, and the accelerator path only takes Q8.8 for now, so with `--array`
they still fall back to the CPU and stay correct.

A model using an unsupported layer is rejected by name. Adding one means
writing a function in `tools/tflite_to_tosa.py` and registering it in
`HANDLERS`. For Q8.8 the layer is read in `tools/float_layers.py` first, and
the function goes in `tools/tflite_to_tosa_q88.py`.

## Checking the output

Compare the generated C against the model it came from.

This needs a host wrapper that reads the input from stdin and prints the
output. `testbench/` has one for the HAR model.

```bash
# INT8, against the TFLite interpreter
gcc -O2 -Iout testbench/test_host_int8.c out/har.c out/har_weights.c -o har_test
.venv/bin/python3 tools/verify_c.py model_int8.tflite ./har_test \
    --input-shape 512 3 --output-tensor 35

# Q8.8, against the float model
gcc -O2 -Iout testbench/test_host_q88.c out/har.c out/har_weights.c -o har_q88_test
.venv/bin/python3 tools/verify_q88.py model_float.tflite ./har_q88_test
```

Code built with `--array` can be checked the same way. It includes
`systolic_drv.h` and calls the accelerator, and neither exists on a PC, so
`testbench/host/` has a stand-in for the driver that does the same multiply in
plain C. Put it on the include path:

```bash
gcc -O2 -Iout -Itestbench/host testbench/test_host_q88.c out/har.c out/har_weights.c -o har_q88_test
```

Both run the model itself in the TFLite interpreter and feed the C program the
same inputs. The INT8 check reports how often the output matches exactly, how
often the predicted class matches, and the largest difference. The Q8.8 check
reports the class agreement and the largest difference from the float model;
an exact match is not possible there, since the float model does not round.

Matching classes every time is enough to use the model. Exact matches down to
the last digit only matter for publication.

## Layout

```
model-tools/
├── build_model.sh             one command for the whole flow
├── requirements.txt           what a .tflite model needs
├── requirements-convert.txt   plus TensorFlow, for a SavedModel or .keras
├── tools/                     scripts build_model.sh calls
├── testbench/                 host wrappers for verification
│   └── host/                  stand-in for the accelerator driver, for a PC
└── examples/
    ├── har/                   the HAR model as TOSA; the model itself is not here
    ├── tiny-cnn/              a small model with random weights, used by the tests
    └── test-models/           small models made to catch importer mistakes
```

## Things worth knowing

Dense weights in TFLite and Keras are stored transposed from what MLIR needs.
The scripts transpose them, so the C code has to follow the layout they
produce.

For Q8.8, BatchNorm is folded into the preceding convolution. Weights and
activations use `int16_t` with eight fractional bits; biases use `int32_t` in
Q16.16 so they add straight into the accumulator.

Q8.8 only holds values from about −128 to 128. A weight that does not fit is
clamped, and the script reports it on stderr, by layer. Activation ranges are
not checked automatically, and what the model returns is Q8.8 as well: the HAR
model stays well inside the range, but a model with larger values might not.