# C++ forward pass

A dependency-free C++17 reimplementation of the CNN's forward pass, with nine interchangeable convolution and pooling kernels and a driver that benchmarks, verifies or profiles them.

![Speedup over the baseline for each variant](../../assets/speedup_ladder.png)

## Files

| File | Purpose |
|---|---|
| `include/cnn_internals.h`, `cnn_internals.cpp` | Layer kernels: every `conv2d` variant, ReLU, both max pools, adaptive average pool, linear. This is where the optimization work is. |
| `include/cnn.h`, `cnn.cpp` | The fixed network as one `cnn_forward(ctx, conv, pool)` function, plus the `CNN_IMPLEMENTATIONS` table that pairs each variant name with its conv and pool kernel. |
| `benchmark.cpp` | Entry point. Loads MNIST and the weights, then benchmarks, verifies or profiles every registered variant. |
| `include/timing.h` | Wall-clock timer (`CLOCK_MONOTONIC_RAW`, or Mach time on macOS) and a user-space cycle counter through `perf_event_open` on Linux. |
| `include/utils.h` | Weight and MNIST loaders, checksum, terminal colors, the variant-name filter. |

Tensors are flat `std::vector<float>` buffers in NCHW order inside a small `Tensor` struct. All buffers are allocated once and reused across runs and variants.

## The variants

Each row only swaps the kernel. Everything else in the network is shared.

| Variant | conv2d kernel | Generality | Time (ms) | vs baseline |
|---|---|---|---|---|
| Baseline Nested-Loop | `conv2d_forward` | any stride/padding | 4.49 | 1.00× |
| Restructured Nested-Loop | `conv2d_forward_restructured` | any stride/padding | 2.18 | 2.05× |
| Hoisted Vars + restrict | `conv2d_forward_hoist_restrict` | any stride/padding | 2.17 | 2.06× |
| Reordered Nested-Loop | `conv2d_forward_reorder` | any stride/padding | 1.63 | 2.75× |
| Specialized Implementation | `conv2d_forward_specialized` | stride 1, padding 0, output width ≤ 64 | 1.01 | 4.39× |
| NEON Blocked Implementation | `conv2d_forward_specialized_blocked` | as above, AArch64 only | 0.33 | 13.46× |
| Specialized MaxPool2D | as above + `maxpool2d_forward_specialized` | as above, 2×2 pool only | 0.33 | 13.56× |
| Baseline w. blocking (side branch) | `conv2d_forward_blocked` | any stride/padding | 1.83 | 2.44× |
| Baseline w. im2col (side branch) | `conv2d_forward_im2col` | any stride/padding | 0.57 | 7.88× |

Times are medians at batch size 1 on one Neoverse V2 core of Santis, compiled with GCC 14.2.0 and `-O3 -march=native -mcpu=native -ftree-vectorize -fopenmp-simd`, without `-ffast-math` ([`results/santis/run_batch1.txt`](../../results/santis/run_batch1.txt)). The speedup column is computed from cycle counts.

Some notes on the kernels:

- **Specialized** has no bounds checks and accumulates one output row in an `alignas(16) float[64]`. It gives wrong answers for wider outputs or other strides, and nothing checks that. The three layers here have widths 26, 11 and 3.
- **NEON blocked** repacks the weights so a tile of output channels is contiguous. It then computes each output row with `vfmaq_n_f32`, keeping the whole tile of partial sums in vector registers. The tile shape is picked from the output width at compile time (14, 12 and 4 accumulator registers for the three layers). The input is padded with a little zeroed slack, because the last vector of a row reads past its end. Writing this kernel involved an LLM, as the project report states.
- **im2col** builds a K×N patch matrix per image and runs a plain GEMM whose inner loop is a contiguous `#pragma omp simd` loop.

## Adding a variant

Write the kernel in `cnn_internals.cpp`, declare it in `cnn_internals.h`, and add one line to `CNN_IMPLEMENTATIONS` in `cnn.h`. A kernel with the general `(input, weight, bias, output, stride, padding)` signature is wrapped as `conv_s1p0<your_kernel>`. The driver then times it, includes it in `verify` mode and lists it in the summary table.

## Running

From the repository root:

```bash
make build                             # build/cnn_forward (macOS: CXX=clang++)
./build/cnn_forward                    # benchmark all variants, writes out/cpp_timing_batch<N>.json
./build/cnn_forward verify             # 10,000 images per variant, writes out/cpp_logits_*.bin
./build/cnn_forward profile            # per-layer cycles of the baseline (cycle counter needs Linux)
CNN_BENCH_FILTER=NEON ./build/cnn_forward   # only variants whose name contains "NEON"
```

Batch size and run counts are compile-time constants: `make build BATCH_SIZE=100 NUM_RUNS=30 NUM_WARMUP_RUNS=10`. `make DEBUG=1 build` builds with AddressSanitizer and UBSan, and `make PRINT_ASCII=1 build` prints the first input digit.
