# CNN inference from scratch: C++ vs PyTorch

We trained a convolutional neural network on MNIST in PyTorch and implemented its forward pass nine ways in C++. The variants range from direct convolution loops to portable im2col + GEMM and hand-written Arm NEON kernels.

<img src="assets/time_per_variant.png" alt="Median time per inference for each C++ variant, compared with PyTorch" width="90%">

This was the final project for *High Performance Computing for Weather and Climate* (HPC4WC) at ETH Zurich, 2026, done in a team of three. The full write-up is in [`report/hpc4wc_cnn_report.pdf`](report/hpc4wc_cnn_report.pdf).

## Results

At batch size 1 on one NVIDIA Grace CPU core, the fastest C++ variant took 0.329 ms per image, compared with 4.490 ms for the baseline and 0.322 ms for single-threaded PyTorch. The portable im2col variant took 0.565 ms. All nine variants predicted the same class as PyTorch on all 10,000 test images.

## My contribution

I trained the PyTorch model, exported its weights, and built the C++ benchmark driver. I optimized the convolution loops and implemented the NEON kernel with help from Claude.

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

## Credits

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
