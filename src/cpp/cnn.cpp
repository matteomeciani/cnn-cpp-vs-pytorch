#include "include/cnn.h"
#include "include/cnn_internals.h"

void cnn_forward(CNNContext& ctx, conv_func conv, pool_func pool) {
    conv(ctx.input_batch, ctx.conv1_weight, ctx.conv1_bias, ctx.conv1_out);
    relu_forward(ctx.conv1_out);
    pool(ctx.conv1_out, ctx.pool1_out);

    conv(ctx.pool1_out, ctx.conv2_weight, ctx.conv2_bias, ctx.conv2_out);
    relu_forward(ctx.conv2_out);
    pool(ctx.conv2_out, ctx.pool2_out);

    conv(ctx.pool2_out, ctx.conv3_weight, ctx.conv3_bias, ctx.conv3_out);
    relu_forward(ctx.conv3_out);
    adaptive_avgpool2d_forward(ctx.conv3_out, ctx.avgpool_out);

    linear_forward(ctx.avgpool_out, ctx.fc_weight, ctx.fc_bias, ctx.final_logits);
}
