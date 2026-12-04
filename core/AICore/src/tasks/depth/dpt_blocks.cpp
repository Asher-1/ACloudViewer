// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "tasks/depth/dpt_blocks.hpp"

#include "ggml-backend.h"
#include "tasks/depth/winograd.hpp"

namespace aicore {
namespace depth {

// Reshape an [OC] bias to [1,1,OC,1] so it broadcasts over spatial dims of a
// conv output [W,H,OC,N].
static ggml_tensor* bias_chw(ggml_context* ctx, ggml_tensor* b) {
    return ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1);
}

ggml_tensor* conv2d_im2col(ggml_context* ctx,
                           ggml_tensor* w,
                           ggml_tensor* x,
                           int stride,
                           int pad) {
    if (w->type != GGML_TYPE_F32)
        return ggml_conv_2d(ctx, w, x, stride, stride, pad, pad, 1, 1);
    // Generic ggml_conv_2d narrows the input to F16 even with F32 weights.
    // Keep the source model's F32 operands through the patch and DPT paths.
    ggml_tensor* col = ggml_im2col(ctx, w, x, stride, stride, pad, pad, 1, 1,
                                   true, GGML_TYPE_F32);
    ggml_tensor* out = ggml_mul_mat(
            ctx,
            ggml_reshape_2d(ctx, w, w->ne[0] * w->ne[1] * w->ne[2], w->ne[3]),
            ggml_reshape_2d(ctx, col, col->ne[0],
                            col->ne[1] * col->ne[2] * col->ne[3]));
    ggml_mul_mat_set_prec(out, GGML_PREC_F32);
    out = ggml_reshape_4d(ctx, out, w->ne[3], col->ne[1], col->ne[2],
                          col->ne[3]);
    return ggml_cont(ctx, ggml_permute(ctx, out, 2, 0, 1, 3));
}

ggml_tensor* conv2d(ggml_context* ctx,
                    ggml_tensor* w,
                    ggml_tensor* b,
                    ggml_tensor* x,
                    int stride,
                    int pad) {
    // w:[KW,KH,IC,OC] x:[W,H,IC,N] -> [W_out,H_out,OC,N]
    // Direct convolution (no im2col 9x expansion) wins for K>1 kernels — the
    // DPT head's 3x3 convs at full resolution. 1x1 convs are pure GEMM, so keep
    // im2col (llamafile sgemm). The historical DA_CONV override
    // (direct|im2col|winograd) was an A/B scaffold and is removed; the routing
    // below is the auto default that won those experiments.
    const bool kgt1 = (w->ne[0] > 1 || w->ne[1] > 1);
    // Winograd is valid for 3x3 stride-1 F32 convs and is the default for
    // them: it beats ggml's direct conv on the warm DPT head, parity-exact
    // (max|d|~1.4e-5). The default kernel is the BLOCKED F(2x2) GEMM
    // (~193ms vs direct ~242ms @504 BASE/16t; ~490ms vs ~625ms on GIANT).
    // See benchmarks/BENCHMARK.md.
    const bool wino_ok = (w->ne[0] == 3 && w->ne[1] == 3 && stride == 1 &&
                          w->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32);
    // GPU mode: route ALL convs through ggml_conv_2d (im2col + mul_mat). On
    // CUDA the mul_mat kernel (cuBLAS-class) is ~2x faster than the basic
    // ggml_conv_2d_direct CUDA kernel (measured on GB10: head 119ms vs 253ms),
    // and the Winograd custom op is CPU-only (would force GPU<->CPU
    // round-trips). Host-backed weights keep the CPU path unchanged.
    // A process-global GPU flag is incorrect when CPU and accelerator Engine
    // instances coexist. Offloaded model weights carry the authoritative
    // backend buffer, so select the graph path from the actual weight tensor.
    const bool gpu = w != nullptr && w->buffer != nullptr &&
                     !ggml_backend_buffer_is_host(w->buffer);
    const bool use_wino = wino_ok && !gpu;  // winograd: CPU 3x3 only
    const bool direct =
            !gpu &&
            kgt1;  // CPU: direct for K>1 non-winograd; GPU: never (im2col)
    ggml_tensor* y;
    if (use_wino)
        y = winograd_conv3x3(ctx, w, x, pad);
    else if (direct)
        y = ggml_conv_2d_direct(ctx, w, x, stride, stride, pad, pad, 1, 1);
    else
        y = conv2d_im2col(ctx, w, x, stride, pad);
    if (b) y = ggml_add(ctx, y, bias_chw(ctx, b));
    return y;
}

ggml_tensor* conv_transpose2d_p0(ggml_context* ctx,
                                 ggml_tensor* w,
                                 ggml_tensor* b,
                                 ggml_tensor* x,
                                 int stride) {
    // ggml_conv_transpose_2d_p0 expects kernel layout (KW,KH,Cout,Cin) ==
    // [KW,KH,OC,IC], which is exactly the straight dim-reversal of torch
    // ConvTranspose2d (IC,OC,KH,KW). x:[W,H,IC,N] -> [W_out,H_out,OC,N]
    ggml_tensor* y = ggml_conv_transpose_2d_p0(ctx, w, x, stride);
    if (w->type == GGML_TYPE_F32)
        ggml_conv_transpose_2d_p0_set_prec(y, GGML_PREC_F32);
    if (b) y = ggml_add(ctx, y, bias_chw(ctx, b));
    return y;
}

ggml_tensor* interp_bilinear_ac(ggml_context* ctx,
                                ggml_tensor* x,
                                int out_w,
                                int out_h,
                                bool direct_coords) {
    return ggml_interpolate(
            ctx, x, out_w, out_h, x->ne[2], x->ne[3],
            GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS |
                    (direct_coords ? GGML_SCALE_FLAG_DIRECT_COORDS : 0));
}

ggml_tensor* residual_conv_unit(ggml_context* ctx,
                                ggml_tensor* x,
                                ggml_tensor* c1w,
                                ggml_tensor* c1b,
                                ggml_tensor* c2w,
                                ggml_tensor* c2b) {
    // out = relu(x); out = conv1(out); out = relu(out); out = conv2(out);
    // return out + x
    ggml_tensor* out = ggml_relu(ctx, x);
    out = conv2d(ctx, c1w, c1b, out, 1, 1);  // 3x3 pad1 stride1
    out = ggml_relu(ctx, out);
    out = conv2d(ctx, c2w, c2b, out, 1, 1);  // 3x3 pad1 stride1
    return ggml_add(ctx, out, x);
}

ggml_tensor* feature_fusion(ggml_context* ctx,
                            ggml_tensor* top,
                            ggml_tensor* lateral,
                            ggml_tensor* rc1c1w,
                            ggml_tensor* rc1c1b,
                            ggml_tensor* rc1c2w,
                            ggml_tensor* rc1c2b,
                            ggml_tensor* rc2c1w,
                            ggml_tensor* rc2c1b,
                            ggml_tensor* rc2c2w,
                            ggml_tensor* rc2c2b,
                            ggml_tensor* outw,
                            ggml_tensor* outb,
                            int out_w,
                            int out_h,
                            bool direct_coords) {
    ggml_tensor* y = top;
    // Fuse lateral skip connection through resConfUnit1 (only when present).
    if (lateral && rc1c1w) {
        ggml_tensor* res = residual_conv_unit(ctx, lateral, rc1c1w, rc1c1b,
                                              rc1c2w, rc1c2b);
        y = ggml_add(ctx, y, res);
    }
    // resConfUnit2
    y = residual_conv_unit(ctx, y, rc2c1w, rc2c1b, rc2c2w, rc2c2b);
    // interpolate: explicit target size, else scale_factor 2.
    int ow = out_w > 0 ? out_w : (int)(y->ne[0] * 2);
    int oh = out_h > 0 ? out_h : (int)(y->ne[1] * 2);
    y = interp_bilinear_ac(ctx, y, ow, oh, direct_coords);
    // out_conv: 1x1 stride1 pad0 WITH bias
    y = conv2d(ctx, outw, outb, y, 1, 0);
    return y;
}

}  // namespace depth
}  // namespace aicore
