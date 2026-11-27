# PyTorch reference

The PyTorch side of the project: the model definition, training with weight export for C++, the verifier that checks every C++ variant, and the single-threaded PyTorch benchmark the C++ code is compared against.

![FLOPs per layer of the network](../../assets/flops_per_layer.png)

## Files

| File | Purpose |
|---|---|
| `model.py` | The `CNN` module, repository paths, and the loaders shared by the other scripts: `load_cpp_weights` (reads `weights/manifest.json` and the raw tensors) and `load_mnist_images` (reads the IDX file and scales to [0, 1], exactly like the C++ loader). |
| `train.py` | 5-fold cross-validation training. Exports the best fold's weights to `weights/`. |
| `verify.py` | Runs PyTorch on all 10,000 test images and compares with every C++ variant listed in `out/cpp_verify_manifest.json`. Exits non-zero if any variant fails. |
| `benchmark.py` | Times PyTorch with one thread and prints it next to the C++ timings from `out/cpp_timing_batch<N>.json`. `--profile` prints the PyTorch build config and a per-operator profile. |
| `check_env.py` | Prints Python, PyTorch and package versions and the PyTorch build config, for the report. |

## Model and training

| Setting | Value |
|---|---|
| Architecture | 3× (Conv 3×3 + ReLU), MaxPool after the first two, global average pool, Linear 128→10 |
| Parameters | 93,962 float32 values (367 KiB) |
| Data | MNIST train and test splits pooled (70,000 images), split into 5 folds with `KFold(shuffle=True, random_state=0)` |
| Optimizer | Adam, learning rate 1e-4, cross-entropy loss |
| Batch size / epochs | 10 / 5 per fold |
| Seed | 0 for PyTorch and NumPy |
| Output | weights of the fold with the best held-out accuracy |

Since the test split is part of the training pool, there is no untouched test set, and the held-out fold accuracy is optimistic. The project only needs a reasonable set of weights that both implementations share, so this is acceptable here. GPU training is not deterministic, so retraining gives slightly different weights.

## Fair comparison settings

`benchmark.py` and `verify.py` load the same raw weights and the same IDX bytes as the C++ code, and run `model.eval()` under `torch.no_grad()`. `benchmark.py` also calls `torch.set_num_threads(1)` and never moves anything to the GPU. It times `--num-runs` forward passes after `--num-warmup-runs` warmup passes and reports the median.

## Running

From the repository root, after `make build`:

```bash
./build/cnn_forward verify && python src/python/verify.py
./build/cnn_forward && python src/python/benchmark.py --num-runs 30 --num-warmup-runs 10 --batch-size 1
python src/python/train.py --device cpu      # overwrites weights/
```

The scripts find `data/`, `weights/` and `out/` relative to the repository, so they also work from other directories.
