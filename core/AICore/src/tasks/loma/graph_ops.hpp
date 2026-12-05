// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
#pragma once

#include "common/ggml_backend_utils.hpp"

namespace aicore::loma {

// DaD and DeDoDe consume F32 activations, including with stored F16 weights.
// Generic GPU im2col and the F16 direct CPU kernel round those activations.
inline ggml_tensor* Conv2d(ggml_context* context,
                           ggml_tensor* weight,
                           ggml_tensor* input,
                           int padding,
                           bool accelerator) {
    if (!accelerator) {
        if (weight->type == GGML_TYPE_F16)
            weight = ggml_cast(context, weight, GGML_TYPE_F32);
        return ggml_conv_2d_direct(context, weight, input, 1, 1, padding,
                                   padding, 1, 1);
    }
    auto* columns = ggml_im2col(context, weight, input, 1, 1, padding, padding,
                                1, 1, true, GGML_TYPE_F32);
    auto* output = ggml_common::mul_mat(
            context,
            ggml_reshape_2d(context, columns, columns->ne[0],
                            columns->ne[3] * columns->ne[2] * columns->ne[1]),
            ggml_reshape_2d(context, weight,
                            weight->ne[0] * weight->ne[1] * weight->ne[2],
                            weight->ne[3]),
            true);
    output = ggml_reshape_4d(context, output, columns->ne[1], columns->ne[2],
                             columns->ne[3], weight->ne[3]);
    return ggml_cont(context, ggml_permute(context, output, 0, 1, 3, 2));
}

}  // namespace aicore::loma
