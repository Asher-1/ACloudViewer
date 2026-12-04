// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include "aicore/ocr_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"
#include "cloudViewer/aicore/ocr/Ocr.h"

namespace cloudViewer {
namespace aicore {

struct OcrSession::Impl {
    std::mutex mutex;
    detail::NativeOwner<aicore_ocr_ctx, aicore_ocr_context_destroy> context{
            nullptr, aicore_ocr_context_destroy};
};

namespace detail {
OcrResult copyOcr(const aicore_ocr_ctx* context,
                  const aicore_ocr_result* output);
}  // namespace detail

}  // namespace aicore
}  // namespace cloudViewer
