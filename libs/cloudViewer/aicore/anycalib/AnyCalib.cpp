// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/anycalib/AnyCalib.h"

#include "aicore/anycalib_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct AnyCalibSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_anycalib_ctx, aicore_anycalib_free> context{
            nullptr, aicore_anycalib_free};
};

AnyCalibSession::AnyCalibSession(const std::string& model_path,
                                 const std::string& device,
                                 int threads)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    NativeOwner<aicore_anycalib_options, aicore_anycalib_options_free> options(
            aicore_anycalib_options_new(), aicore_anycalib_options_free);
    if (!options) throw std::bad_alloc();
    aicore_anycalib_options_set_device(options.get(), device.c_str());
    aicore_anycalib_options_set_threads(options.get(), threads);
    impl_->context.reset(
            aicore_anycalib_load_opts(model_path.c_str(), options.get()));
    if (!aicore_anycalib_is_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_anycalib_last_error(impl_->context.get())));
}

AnyCalibSession::~AnyCalibSession() = default;

void AnyCalibSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

CalibrationResult AnyCalibSession::Run(const float* input, size_t count) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("AnyCalibSession is closed");
    if (!input || count != 3 * 322 * 322)
        throw std::invalid_argument(
                "AnyCalib expects float32 RGB CHW (3,322,322)");
    for (size_t i = 0; i < count; ++i)
        if (!std::isfinite(input[i]) || input[i] < 0 || input[i] > 1)
            throw std::invalid_argument(
                    "AnyCalib input must be finite and in [0,1]");
    float *rays = nullptr, *tangent = nullptr;
    int32_t rows = 0;
    const int status = aicore_anycalib_run(impl_->context.get(), input, &rays,
                                           &tangent, &rows);
    std::unique_ptr<void, decltype(&aicore_anycalib_free_buffer)> r(
            rays, aicore_anycalib_free_buffer),
            t(tangent, aicore_anycalib_free_buffer);
    if (status != 0)
        throw std::runtime_error(
                nativeError(aicore_anycalib_last_error(impl_->context.get())));
    if (rows != 322 * 322 || !rays || !tangent)
        throw std::runtime_error("invalid calibration output");
    CalibrationResult result;
    result.rays.assign(rays, rays + static_cast<size_t>(rows) * 3);
    result.tangent.assign(tangent, tangent + static_cast<size_t>(rows) * 2);
    aicore_anycalib_last_pipeline_timings(impl_->context.get(),
                                          &result.timings);
    return result;
}

}  // namespace aicore
}  // namespace cloudViewer
