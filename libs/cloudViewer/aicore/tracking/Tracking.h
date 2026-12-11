// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once
#include <memory>
#include <vector>

#include "aicore/tracking_capi.h"
#include "cloudViewer/Macro.h"

namespace cloudViewer {
namespace aicore {
struct TrackingResult {
    std::vector<aicore_tracking_box> boxes;
    uint64_t source_id = 0;
    uint64_t generation = 0;
    aicore_pipeline_timings timings{};
};

class CLOUDVIEWER_API TrackingSession {
public:
    explicit TrackingSession(const aicore_tracking_config& config);
    ~TrackingSession();
    TrackingResult Update(const aicore_tracking_input& input);
    void Reset();
    void Cancel();
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace aicore
}  // namespace cloudViewer
