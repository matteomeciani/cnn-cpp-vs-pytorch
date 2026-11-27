# CNN inference from scratch: C++ vs PyTorch

Nine hand-written C++ forward passes for a small MNIST CNN, from naive loops to ARM NEON intrinsics, verified against PyTorch and timed on one Arm Neoverse V2 core.

![Median time per inference for each C++ variant, compared with PyTorch](assets/hero.gif)

The question behind the project: how much of a general-purpose framework's speed can a specialized implementation recover, and how much generality and portability does each step cost? We trained a CNN in PyTorch, exported its weights, and rewrote the forward pass in C++ as a ladder of increasingly specialized kernels. Every variant is checked against PyTorch on the full 10,000-image MNIST test set and benchmarked single-threaded on the Santis cluster at CSCS.

This was the final project for *High Performance Computing for Weather and Climate* (HPC4WC) at ETH Zurich, 2026, done in a team of three. The full write-up is in [`report/hpc4wc_cnn_report.pdf`](report/hpc4wc_cnn_report.pdf).

## Results at a glance

Batch size 1, one core of an NVIDIA Grace CPU (Arm Neoverse V2), median of 30 runs after 10 warmup runs.

| | Value |
|---|---|
| Naive C++ baseline | 4.49 ms per image |
| Fastest C++ variant (NEON blocked) | 0.33 ms per image, **13.46× faster than the baseline** |
| PyTorch 2.9.1, one thread | 0.32 ms per image, so the NEON kernel is 1.03× slower |
| Best portable variant (im2col + GEMM) | 0.57 ms, 7.88× faster than the baseline |
| Throughput of the NEON kernel | about 18.7 GFLOP/s, 17.7 % of the core's 105.6 GFLOP/s peak |
| Correctness | 9 of 9 variants match PyTorch on all 10,000 test images (atol 1e-4, identical predicted class) |

Sources: the timings are in [`results/santis/`](results/santis/), and the throughput figures and verification outcome are from the report.

## How the project is organised

```
src/python/     PyTorch model, training, weight export, verifier, PyTorch benchmark
src/cpp/        C++ forward pass: layer kernels, variant table, benchmark/verify/profile driver
weights/        trained weights as raw float32 files (committed, 376 KB)
data/           MNIST goes here (not committed, see data/README.md)
results/santis/ measurements from the Santis runs used in this README and the report
scripts/        Slurm job script and the figure generator
assets/         figures used in the READMEs
report/         project report (PDF)
```

Each part has its own README with more detail: [`src/python/`](src/python/README.md), [`src/cpp/`](src/cpp/README.md), [`data/`](data/README.md), [`weights/`](weights/README.md).

## Part 1: the PyTorch reference model

![FLOPs per layer](assets/flops_per_layer.png)

The network is a conventional three-block classifier. All convolutions are 3×3 with stride 1 and no padding, all max pools are 2×2 with stride 2.

| Layer | Output shape | FLOPs per image |
|---|---|---|
| Conv2d 1→32, ReLU | 32×26×26 | 389,376 |
| MaxPool 2×2 | 32×13×13 | |
| Conv2d 32→64, ReLU | 64×11×11 | 4,460,544 |
| MaxPool 2×2 | 64×5×5 | |
| Conv2d 64→128, ReLU | 128×3×3 | 1,327,104 |
| AdaptiveAvgPool to 1×1 | 128 | |
| Linear 128→10 | 10 | 2,560 |
| **Total** | | **6,179,584 (6.18 MFLOP)** |

The second convolution alone is 72 % of the work and the three convolutions are 99.96 %, so all optimization effort goes into `conv2d`. Parameters (367 KiB) and one image's activations (150 KiB) fit together in the 1 MiB private L2 cache, so at batch size 1 the problem is compute bound.

Training (`src/python/train.py`) uses 5-fold cross-validation over the pooled MNIST train and test splits, Adam with learning rate 1e-4, batch size 10 and 5 epochs per fold, seed 0, on one GPU. The best fold's weights are exported as raw float32 files that both the C++ code and the PyTorch benchmark load, so the two always run with bit-identical weights and inputs. Because the test split is part of the training pool, the model's accuracy is an optimistic estimate, and it is not the point of the project.

## Part 2: nine C++ forward passes

![Speedup over the baseline for each variant, grouped by how much generality it keeps](assets/speedup_ladder.png)

Seven variants form a cumulative ladder where each step keeps the previous one and adds one transformation. Two more are side branches that start again from the baseline. They differ only in the conv2d kernel, apart from the last step, which also replaces max pooling.

| Variant | What changes | Keeps generality? | Cycles (M) | Time (ms) | vs baseline |
|---|---|---|---|---|---|
| Baseline nested loop | 7-deep loop with a bounds check per multiply-add | yes | 14.57 | 4.49 | 1.00× |
| Restructured | kernel bounds solved once per output pixel, no branch in the inner loop | yes | 7.10 | 2.18 | 2.05× |
| Hoisted + `restrict` | manual strength reduction, non-aliasing pointers | yes | 7.09 | 2.17 | 2.06× |
| Reordered | inner loop runs over output columns, so the compiler vectorizes it | yes | 5.30 | 1.63 | 2.75× |
| Specialized | stride 1 and padding 0 baked in, fixed aligned row buffer | no stride/padding | 3.32 | 1.01 | 4.39× |
| NEON blocked | weight packing, register-tiled NEON FMA microkernel | AArch64 only | 1.08 | 0.33 | 13.46× |
| NEON + specialized MaxPool | same, plus a hard-coded 2×2 max pool | AArch64 only | 1.07 | 0.33 | 13.56× |
| *Side branch:* blocked | 4×4 register tile over output channels and columns | yes | 5.96 | 1.83 | 2.44× |
| *Side branch:* im2col + GEMM | convolution recast as a matrix product, `#pragma omp simd` | yes | 1.85 | 0.57 | 7.88× |

The takeaways from the report:

- Everything that keeps full generality is worth 2.75× together. Almost all of it comes from restructuring the loop nest, and hoisting indices and adding `restrict` buys nothing measurable.
- Fixing stride and padding adds 1.6×. Hand-written NEON adds another 3.06×, about 77 % of the 4× that 128-bit vectors could give in theory.
- im2col reaches 7.88× while staying portable and fully general, which is the best ratio of speedup to lost generality in the set.
- The specialized max pool is within run-to-run noise of the kernel it builds on, because pooling does no floating-point work worth measuring.

## Part 3: benchmark against PyTorch, and verification

![Per-image time at batch size 1 and batch size 100](assets/batch_scaling.png)

PyTorch runs with `torch.set_num_threads(1)`, `model.eval()` and `torch.no_grad()`, on the CPU only. The CSCS PyTorch 2.9.1 build links OpenBLAS without oneDNN, and profiling shows every convolution going through ATen's generic `slow_conv2d_forward`. C++ and PyTorch are compared on wall-clock time. Cycle counts come from `perf_event_open` and are used only between C++ variants.

| Batch size 1 | Time per image | Relative to PyTorch |
|---|---|---|
| PyTorch, 1 thread | 0.322 ms | 1.00× |
| NEON + specialized MaxPool | 0.329 ms | 1.02× slower |
| NEON blocked | 0.331 ms | 1.03× slower |
| im2col + GEMM | 0.565 ms | 1.75× slower |
| Baseline nested loop | 4.490 ms | 13.93× slower |

The C++ cost per image is almost the same at batch size 100 (figure above), while PyTorch gains from larger batches: in an exploratory run at batch size 100, the NEON kernel was 1.71× slower than PyTorch. That run's PyTorch timing is only in the report, not in `results/`.

**Verification.** `./build/cnn_forward verify` writes each variant's logits for all 10,000 test images, and `src/python/verify.py` compares them with PyTorch. A variant passes only if every logit is within `np.allclose(atol=1e-4)` and the predicted class agrees on every image. All nine pass. The largest logit difference from PyTorch is 3.6e-5. All nine variants accumulate each output in the same order (bias, then input channel, kernel row, kernel column), and their logit files from the Santis run are byte-identical, so that difference comes from PyTorch's summation order, not from the optimizations.

## What I built and what was provided

This was a three-person team project. Based on the commit history:

- **Me (Matteo Meciani):** the PyTorch training and weight export, the C++ benchmark driver (timing, PMU cycle counts, the variant table, verify and profile modes), the restructured, hoisted, reordered and specialized kernels, the NEON blocked kernel and the specialized max pool, batch-size support, the Makefile and the Slurm jobs. As the report states, the NEON kernel was written with the help of an LLM (Claude), starting from our existing kernels, and went through the same verification and timing as every other variant.
- **Ari Hölscher:** the first C++ forward pass (baseline layers and file loaders), the first Python forward pass and verifier, and the im2col variant.
- **Nicola Rupf:** the blocked baseline, the first version of the blocked tile kernel that the NEON kernel grew from, verification across all variants, the PyTorch profiling and the environment check.

Provided by others:

- The **MNIST** dataset (LeCun, Cortes and Burges). It is not included in this repository.
- **PyTorch, torchvision, NumPy and scikit-learn**, and the CSCS `pytorch/v2.9.1:v2` uenv image.
- The **k-fold training loop** in `train.py` and `reset_weights` in `model.py`, adapted from a tutorial by Christian Versloot.
- Parts of the **C++ timing harness** (`timing.h`, the name filter in `utils.h`), adapted from an earlier ETH Advanced Systems Lab team project.

See [`THIRD_PARTY.md`](THIRD_PARTY.md) for sources and licensing.

## Setup

The C++ code includes `arm_neon.h`, so it needs an AArch64 CPU: Apple Silicon, or an Arm Linux machine such as Santis.

### Local (macOS on Apple Silicon or Linux on Arm)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# MNIST into data/MNIST/raw/ (see data/README.md)
python -c "from torchvision.datasets import MNIST; MNIST('data', download=True); MNIST('data', train=False, download=True)"

make build                 # on macOS: make build CXX=clang++
make verify-local          # run every C++ variant on 10,000 images and compare with PyTorch
make run-local             # benchmark every C++ variant, then PyTorch
make help                  # all targets and options (NUM_RUNS, BATCH_SIZE, DEBUG=1, ...)
```

All `make` targets run from the repository root. Generated logits and timings go to `out/`, and the binary goes to `build/`. On macOS, cycle counts are unavailable, so only wall-clock times are reported.

`make train-local DEVICE=cpu` retrains the model and **overwrites** `weights/`. Training on a GPU is not deterministic, so the committed weights cannot be reproduced bit for bit.

### Santis (CSCS) with Slurm

Once per uenv version:

```bash
uenv start pytorch/v2.9.1:v2 --view=default
unset PYTHONPATH
export PYTHONUSERBASE="$(dirname "$(dirname "$(which python)")")"
python -m venv --system-site-packages ~/venvs/venv
source ~/venvs/venv/bin/activate
pip install -r requirements.txt
deactivate
exit
```

Then, from the repository root:

```bash
make run ACCOUNT=<project>       # build on the compute node, benchmark C++ and PyTorch
make verify ACCOUNT=<project>    # build, write logits, run verify.py
make train ACCOUNT=<project>     # train on one GPU
make logs                        # follow the newest Slurm log
```

All modes go through [`scripts/slurm_job.sh`](scripts/slurm_job.sh). If your venv is not at `~/venvs/venv`, export `VENV` before calling `make`. A different uenv image goes in `UENV_VIEW=...`. `make asm` writes annotated assembly and vectorization reports to `build/`.

`python scripts/make_figures.py` regenerates every figure in `assets/` from `results/santis/`.

## License

The code written for this project is released under the [MIT License](LICENSE). The adapted third-party parts listed in [`THIRD_PARTY.md`](THIRD_PARTY.md) are **not** covered by it. The MNIST dataset is not distributed here.

## References

1. A. Hölscher, M. Meciani, N. Rupf. *Performance Comparison of CNN Inference on MNIST: C++ vs. PyTorch.* HPC4WC project report, ETH Zurich, 2026. [`report/hpc4wc_cnn_report.pdf`](report/hpc4wc_cnn_report.pdf)
2. Y. LeCun, L. Bottou, Y. Bengio, P. Haffner. Gradient-based learning applied to document recognition. *Proc. IEEE* 86(11), 1998.
3. K. Chellapilla, S. Puri, P. Simard. High performance convolutional neural networks for document processing. *IWFHR*, 2006. (im2col)
4. A. Paszke et al. PyTorch: an imperative style, high-performance deep learning library. *NeurIPS*, 2019.
5. Arm Limited. *Arm Neoverse V2 Core Software Optimization Guide*, document 109898, 2022.
6. CSCS. Santis cluster documentation. <https://docs.cscs.ch/clusters/santis/>
7. C. Versloot. How to use K-fold Cross Validation with PyTorch. <https://github.com/christianversloot/machine-learning-articles/blob/main/how-to-use-k-fold-cross-validation-with-pytorch.md>
