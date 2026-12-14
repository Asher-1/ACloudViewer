// SPDX-License-Identifier: MIT
#pragma once

#include "aicore/sam3_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"
#include "cloudViewer/aicore/sam3/Sam.h"

namespace cloudViewer {
namespace aicore {

struct SamSession::Impl {
    std::mutex mutex;
    detail::NativeOwner<aicore_sam3_ctx, aicore_sam3_free> context{
            nullptr, aicore_sam3_free};
    detail::NativeOwner<aicore_sam3_tracker_ctx, aicore_sam3_tracker_free>
            tracker{nullptr, aicore_sam3_tracker_free};
};

}  // namespace aicore
}  // namespace cloudViewer
