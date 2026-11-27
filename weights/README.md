# Trained weights

The weights used for every result in this repository, exported by `src/python/train.py` from the best of five cross-validation folds. They are small (376 KB in total), so they are committed.

| File | PyTorch parameter | Shape |
|---|---|---|
| `model_0_weight.bin` | `model.0.weight` (conv1) | 32 × 1 × 3 × 3 |
| `model_0_bias.bin` | `model.0.bias` | 32 |
| `model_3_weight.bin` | `model.3.weight` (conv2) | 64 × 32 × 3 × 3 |
| `model_3_bias.bin` | `model.3.bias` | 64 |
| `model_6_weight.bin` | `model.6.weight` (conv3) | 128 × 64 × 3 × 3 |
| `model_6_bias.bin` | `model.6.bias` | 128 |
| `model_10_weight.bin` | `model.10.weight` (linear) | 10 × 128 |
| `model_10_bias.bin` | `model.10.bias` | 10 |

Each file is the raw little-endian float32 data in C (row-major) order, with no header. `manifest.json` lists every tensor's name, shape, element count and file. The C++ loader checks that each file has exactly `count × 4` bytes.
