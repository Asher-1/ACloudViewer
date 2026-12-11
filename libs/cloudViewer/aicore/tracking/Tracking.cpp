// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/tracking/Tracking.h"

#include <shared_mutex>

#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {
struct TrackingSession::Impl {
    // Cancel may run during Update, while Close waits for both operations.
    std::shared_mutex lifetime;
    std::mutex update;
    detail::NativeOwner<aicore_tracking_ctx, aicore_tracking_free> context{
            nullptr, aicore_tracking_free};
    aicore_tracking_ctx* require() {
        if (!context) throw std::runtime_error("TrackingSession is closed");
        return context.get();
    }
};
TrackingSession::TrackingSession(const aicore_tracking_config& config)
    : impl_(new Impl) {
    impl_->context.reset(aicore_tracking_create(&config));
    if (!impl_->context)
        throw std::invalid_argument(aicore_tracking_last_error(nullptr));
}
TrackingSession::~TrackingSession() = default;
void TrackingSession::Close() {
    std::unique_lock<std::shared_mutex> lock(impl_->lifetime);
    impl_->context.reset();
}
void TrackingSession::Cancel() {
    std::shared_lock<std::shared_mutex> lock(impl_->lifetime);
    aicore_tracking_cancel(impl_->require());
}
void TrackingSession::Reset() {
    std::shared_lock<std::shared_mutex> lifetime(impl_->lifetime);
    std::lock_guard<std::mutex> serial(impl_->update);
    auto* ctx = impl_->require();
    if (aicore_tracking_reset(ctx))
        throw std::runtime_error(aicore_tracking_last_error(ctx));
}
TrackingResult TrackingSession::Update(const aicore_tracking_input& input) {
    std::shared_lock<std::shared_mutex> lifetime(impl_->lifetime);
    std::lock_guard<std::mutex> serial(impl_->update);
    auto* ctx = impl_->require();
    aicore_tracking_result native{};
    struct Owner {
        aicore_tracking_result* p;
        ~Owner() { aicore_tracking_result_free(p); }
    } owner{&native};
    if (aicore_tracking_update(ctx, &input, &native))
        throw std::runtime_error(aicore_tracking_last_error(ctx));
    TrackingResult result;
    if (native.count)
        result.boxes.assign(native.boxes, native.boxes + native.count);
    result.source_id = native.source_id;
    result.generation = native.generation;
    result.timings = native.timings;
    return result;
}
}  // namespace aicore
}  // namespace cloudViewer
