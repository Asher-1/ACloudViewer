// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

namespace aicore::source_math {
// Private source arithmetic shared by GroundingDINO, SAM and RMBG. Array
// layout is contiguous; grid coordinates use align_corners=false and zeros.
// Dynamic-quantized source graphs require these distinct reduction orders.
// Keep their exact fused or unfused arithmetic in this translation unit.
void welford_normalize(const float* input,
                       float* output,
                       int columns,
                       float epsilon);
void centered_normalize(const float* input,
                        float* output,
                        int columns,
                        float epsilon);
void affine_normalize(const float* input,
                      float* output,
                      const float* scale,
                      const float* bias,
                      int columns,
                      float epsilon);
void residual_normalize(const float* input,
                        float* output,
                        int columns,
                        float epsilon);
void reduce_rows(const float* input, float* output, int rows, int columns);
void group_norm(const float* input, float* output, int groups, int columns);
void trig_rows(const float* input, float* output, int count, int cosine);
void grid(const float* image,
          const float* coordinates,
          float* output,
          int width,
          int height,
          int channels,
          int output_width,
          int output_height,
          int batches,
          int first,
          int step,
          bool manual);
void logistic(const float* input, float* output, int count);
// Source full-array Log, including SSE packet heads/tails and cost partitions.
void log_rows(const float* input, float* output, int count, int threads = 1);
float exp(float value);
float erf(float value);
void softmax_rows(const float* input, float* output, int rows, int columns);
void gelu_rows(const float* input, float* output, int64_t count);
}  // namespace aicore::source_math
