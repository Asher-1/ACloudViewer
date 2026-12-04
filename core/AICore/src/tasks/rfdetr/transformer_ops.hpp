#pragma once

struct ggml_context;
struct ggml_tensor;

namespace rfdetr::ops {

/* Preserve the fused official-export reduction; legacy models retain ggml's
 * two-pass normalization. RF-DETR uses epsilon 1e-6 or 1e-5. */
ggml_tensor* norm(ggml_context* ctx,
                  ggml_tensor* x,
                  float epsilon,
                  bool source_math,
                  bool residual = false);
ggml_tensor* gelu(ggml_context* ctx, ggml_tensor* x, bool source_math);
ggml_tensor* softmax(ggml_context* ctx, ggml_tensor* x, bool source_math);
ggml_tensor* silu(ggml_context* ctx, ggml_tensor* x, bool source_math);
ggml_tensor* mul_mat(ggml_context* ctx,
                     ggml_tensor* weight,
                     ggml_tensor* input,
                     bool source_math,
                     bool packed = true);
ggml_tensor* linear(ggml_context* ctx,
                    ggml_tensor* weight,
                    ggml_tensor* input,
                    ggml_tensor* bias,
                    bool source_math);

/* Preserve F32 inputs for official-export parity. The stock ggml convolution
 * uses F16 im2col even with F32 weights; legacy models retain that behavior. */
ggml_tensor* conv_2d(ggml_context* ctx,
                     ggml_tensor* kernel,
                     ggml_tensor* input,
                     int s0,
                     int s1,
                     int p0,
                     int p1,
                     int d0,
                     int d1,
                     bool full_precision,
                     bool source_math = false);

/* LayerNorm with affine: y = (x - mean) / sqrt(var + eps) * weight + bias.
 * Operates on the last axis (ggml_norm normalizes along ne[0]). eps = 1e-5
 * (PyTorch torch.nn.LayerNorm default). */
ggml_tensor* layer_norm(ggml_context* ctx,
                        ggml_tensor* x,
                        ggml_tensor* weight,
                        ggml_tensor* bias,
                        bool source_math = false,
                        bool residual = false);

}  // namespace rfdetr::ops
