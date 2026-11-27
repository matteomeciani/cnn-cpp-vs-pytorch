#ifndef CNN_H
#define CNN_H

#include "cnn_internals.h"

struct CNNContext {
        const Tensor& input_batch;
        const Tensor& conv1_weight; const Tensor& conv1_bias; Tensor& conv1_out; Tensor& pool1_out;
        const Tensor& conv2_weight; const Tensor& conv2_bias; Tensor& conv2_out; Tensor& pool2_out;
        const Tensor& conv3_weight; const Tensor& conv3_bias; Tensor& conv3_out; Tensor& avgpool_out;
        const Tensor& fc_weight;    const Tensor& fc_bias;    Tensor& final_logits;
};

/*
 * Every variant runs the same fixed architecture and differs only in which
 * conv2d and maxpool2d kernels are plugged in:
 *   1. Conv1 -> ReLU -> MaxPool
 *   2. Conv2 -> ReLU -> MaxPool
 *   3. Conv3 -> ReLU -> AdaptiveAvgPool
 *   4. Linear -> final logits
 * All convolutions are 3x3, stride 1, no padding; all max pools are 2x2, stride 2.
 */
typedef void (*conv_func)(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& output);
typedef void (*pool_func)(const Tensor& input, Tensor& output);

void cnn_forward(CNNContext& ctx, conv_func conv, pool_func pool);

// Binds a general (stride, padding) convolution kernel to this network's stride 1, padding 0.
template <void (*Conv)(const Tensor&, const Tensor&, const Tensor&, Tensor&, int, int)>
void conv_s1p0(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& output) {
    Conv(input, weight, bias, output, 1, 0);
}

inline void maxpool2d_2x2(const Tensor& input, Tensor& output) {
    maxpool2d_forward(input, output, 2, 2);
}

/*
 * Register variants here to include them in verification and benchmarking.
 * Each entry is (display name, conv2d kernel, maxpool2d kernel).
 */
#define CNN_IMPLEMENTATIONS(APPLY) \
    APPLY("Baseline Nested-Loop",                     conv_s1p0<conv2d_forward>,               maxpool2d_2x2) \
    APPLY("Baseline w. blocking",                     conv_s1p0<conv2d_forward_blocked>,       maxpool2d_2x2) \
    APPLY("Baseline w. im2col matrix multiplication", conv_s1p0<conv2d_forward_im2col>,        maxpool2d_2x2) \
    APPLY("Restructured Nested-Loop",                 conv_s1p0<conv2d_forward_restructured>,  maxpool2d_2x2) \
    APPLY("Hoisted Vars + restrict",                  conv_s1p0<conv2d_forward_hoist_restrict>, maxpool2d_2x2) \
    APPLY("Reordered Nested-Loop",                    conv_s1p0<conv2d_forward_reorder>,       maxpool2d_2x2) \
    APPLY("Specialized Implementation",               conv2d_forward_specialized,              maxpool2d_2x2) \
    APPLY("NEON Blocked Implementation",              conv2d_forward_specialized_blocked,      maxpool2d_2x2) \
    APPLY("Specialized MaxPool2D",                    conv2d_forward_specialized_blocked,      maxpool2d_forward_specialized)

#endif
