# Third-party material

The MIT license in [`LICENSE`](LICENSE) covers the code written for this project by its three authors. The material below comes from elsewhere, is credited here and in the files themselves, and is **excluded** from that license. It remains under its authors' terms.

## Adapted code

| Where | What | Source | License |
|---|---|---|---|
| `src/python/train.py` (`k_fold_cross_validation`, `train_model`, `test_model`, `print_results`), `src/python/model.py` (`reset_weights`) | Structure of the k-fold training loop, `reset_weights`, and several log messages | Christian Versloot, *How to use K-fold Cross Validation with PyTorch*, MachineCurve. <https://github.com/christianversloot/machine-learning-articles/blob/main/how-to-use-k-fold-cross-validation-with-pytorch.md> | **None stated.** The upstream repository has no license file. |
| `src/cpp/include/timing.h` (timer struct, compiler barrier, OS timer, elapsed-time helper) and the `perf_event_open` cycle-counter pattern | Timing harness | Timing code from an ETH Zurich Advanced Systems Lab 2026 team project (private course repository). Those lines were written by Adam Mernissi and Ahmed Tlili. | **None stated.** Private course repository, no license. |
| `src/cpp/include/utils.h` (`contains_substr`, `implementation_matches_filter`), `src/cpp/include/cnn.h` (`CNN_IMPLEMENTATIONS` X-macro pattern) | Variant-name filter and registration pattern | Same Advanced Systems Lab project, filter written by Adam Mernissi | **None stated.** |

## Generated with AI assistance

The NEON blocked convolution (`conv2d_forward_specialized_blocked`, `conv_row_tile`, `pack_weights` in `src/cpp/cnn_internals.cpp`) was written with the help of an LLM (Claude), as stated in Section 4.2.7 of the report.

## Not included

- **MNIST** (Yann LeCun, Corinna Cortes, Christopher J. C. Burges) is not redistributed. See [`data/README.md`](data/README.md).
- **PyTorch, torchvision, NumPy, scikit-learn, matplotlib** are installed from `requirements.txt` under their own licenses.
- No code from the HPC4WC course repository (<https://github.com/ofuhrer/HPC4WC>, GPL-3.0) is included.
