// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/facedetect/Face.h"

#include "aicore/facedetect_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct FaceSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_facedetect_ctx, aicore_facedetect_free> context{
            nullptr, aicore_facedetect_free};
};

FaceSession::FaceSession(const std::string& model_path,
                         const std::string& device,
                         int threads)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    NativeOwner<aicore_facedetect_options, aicore_facedetect_options_free>
            options(aicore_facedetect_options_new(),
                    aicore_facedetect_options_free);
    if (!options) throw std::bad_alloc();
    aicore_facedetect_options_set_device(options.get(), device.c_str());
    aicore_facedetect_options_set_threads(options.get(), threads);
    impl_->context.reset(
            aicore_facedetect_load_opts(model_path.c_str(), options.get()));
    if (!aicore_facedetect_is_ready(impl_->context.get()))
        throw std::runtime_error(nativeError(
                aicore_facedetect_last_error(impl_->context.get())));
}

FaceSession::~FaceSession() = default;

void FaceSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

Face copyFace(const aicore_facedetect_detection& input) {
    Face face;
    face.box = {input.x1, input.y1, input.x2, input.y2};
    face.score = input.score;
    std::copy_n(input.landmarks_xy10, 10, face.landmarks.begin());
    return face;
}

// namespace

FaceResult FaceSession::Detect(const aicore_image_view& image) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("FaceSession is closed");
    if (aicore_facedetect_detect_image(impl_->context.get(), &image))
        throw std::runtime_error(nativeError(
                aicore_facedetect_last_error(impl_->context.get())));
    FaceResult result;
    for (size_t i = 0;
         i < aicore_facedetect_detection_count(impl_->context.get()); ++i) {
        aicore_facedetect_detection face{};
        if (aicore_facedetect_detection_at(impl_->context.get(), i, &face))
            throw std::runtime_error("invalid face detection");
        result.faces.push_back(copyFace(face));
    }
    aicore_facedetect_last_pipeline_timings(impl_->context.get(),
                                            &result.timings);
    return result;
}

FaceResult FaceSession::Analyze(const aicore_image_view& image,
                                float minimum_score) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("FaceSession is closed");
    if (aicore_facedetect_analyze_image(impl_->context.get(), &image,
                                        minimum_score))
        throw std::runtime_error(nativeError(
                aicore_facedetect_last_error(impl_->context.get())));
    FaceResult result;
    for (size_t i = 0;
         i < aicore_facedetect_analysis_count(impl_->context.get()); ++i) {
        aicore_facedetect_analysis analysis{};
        if (aicore_facedetect_analysis_at(impl_->context.get(), i, &analysis))
            throw std::runtime_error("invalid face analysis");
        Face face = copyFace(analysis.detection);
        face.age = analysis.age;
        face.gender = analysis.gender;
        face.spoof_score = analysis.spoof_score;
        int32_t dim = 0;
        const float* embedding = aicore_facedetect_analysis_embedding(
                impl_->context.get(), i, &dim);
        if (dim < 0 || (dim && !embedding))
            throw std::runtime_error("invalid face embedding");
        if (dim) face.embedding.assign(embedding, embedding + dim);
        result.faces.push_back(std::move(face));
    }
    aicore_facedetect_last_pipeline_timings(impl_->context.get(),
                                            &result.timings);
    return result;
}

FaceResult FaceSession::Landmarks(const aicore_image_view& image,
                                  FaceSession& landmark_model,
                                  float minimum_score) {
    if (this == &landmark_model)
        throw std::invalid_argument(
                "landmark model must have a separate context");
    std::scoped_lock lock(impl_->mutex, landmark_model.impl_->mutex);
    if (!impl_->context || !landmark_model.impl_->context)
        throw std::runtime_error("FaceSession is closed");
    if (aicore_facedetect_dense_landmarks_image(
                impl_->context.get(), landmark_model.impl_->context.get(),
                &image, minimum_score))
        throw std::runtime_error(nativeError(
                aicore_facedetect_last_error(impl_->context.get())));
    FaceResult result;
    for (size_t i = 0;
         i < aicore_facedetect_dense_face_count(impl_->context.get()); ++i) {
        aicore_facedetect_detection detection{};
        if (aicore_facedetect_dense_detection_at(impl_->context.get(), i,
                                                 &detection))
            throw std::runtime_error("invalid dense face");
        Face face = copyFace(detection);
        for (int d = 0; d < 2; ++d) {
            auto& points = d ? face.dense_points_3d : face.dense_points_2d;
            for (size_t p = 0; p < aicore_facedetect_dense_point_count(
                                           impl_->context.get(), i, d);
                 ++p) {
                aicore_facedetect_landmark_point point{};
                if (aicore_facedetect_dense_point_at(impl_->context.get(), i, d,
                                                     p, &point))
                    throw std::runtime_error("invalid dense landmark");
                points.push_back({point.x, point.y, point.z});
            }
        }
        result.faces.push_back(std::move(face));
    }
    aicore_facedetect_last_pipeline_timings(impl_->context.get(),
                                            &result.timings);
    return result;
}

}  // namespace aicore
}  // namespace cloudViewer
