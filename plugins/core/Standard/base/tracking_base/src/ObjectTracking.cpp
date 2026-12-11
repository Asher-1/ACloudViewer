// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "ObjectTracking.h"

#include <cstring>
#include <stdexcept>

#include "aicore/tracking_capi.h"

namespace cloudViewer {
namespace tracking {
namespace {
void import_config(const aicore_tracking_config& source, TrackConfig& out) {
    out.tracker_type = source.tracker_type;
    out.gmc_method = source.gmc_method;
    out.model = source.model;
    out.track_high_thresh = source.track_high_thresh;
    out.track_low_thresh = source.track_low_thresh;
    out.new_track_thresh = source.new_track_thresh;
    out.track_buffer = source.track_buffer;
    out.match_thresh = source.match_thresh;
    out.fuse_score = source.fuse_score;
    out.delta_t = source.delta_t;
    out.inertia = source.inertia;
    out.use_byte = source.use_byte;
    out.proximity_thresh = source.proximity_thresh;
    out.appearance_thresh = source.appearance_thresh;
    out.with_reid = source.with_reid;
    out.alpha_fixed_emb = source.alpha_fixed_emb;
    out.reset_velocity_offset_occ = source.reset_velocity_offset_occ;
    out.reset_pos_offset_occ = source.reset_pos_offset_occ;
    out.enlarge_bbox_occ = source.enlarge_bbox_occ;
    out.dampen_motion_occ = source.dampen_motion_occ;
    out.active_occ_to_lost_thresh = source.active_occ_to_lost_thresh;
    out.occ_cover_thresh = source.occ_cover_thresh;
    out.occ_reappear_window = source.occ_reappear_window;
    out.init_iou_suppress = source.init_iou_suppress;
    out.lost_match_thr = source.lost_match_thr;
    out.penalty_p = source.penalty_p;
    out.penalty_q = source.penalty_q;
    out.reduce_step = source.reduce_step;
    out.iou_weight = source.iou_weight;
    out.reid_weight = source.reid_weight;
    out.conf_weight = source.conf_weight;
    out.angle_weight = source.angle_weight;
    out.tai_thr = source.tai_thr;
    out.min_track_len = source.min_track_len;
}
aicore_tracking_config export_config(const TrackConfig& source) {
    aicore_tracking_config out{};
    if (aicore_tracking_config_init(source.tracker_type.c_str(), &out))
        throw std::invalid_argument(aicore_tracking_last_error(nullptr));
    auto copy = [](auto& dest, const std::string& value) {
        if (value.size() >= sizeof(dest))
            throw std::invalid_argument("tracking config string too long");
        std::memcpy(dest, value.c_str(), value.size() + 1);
    };
    copy(out.gmc_method, source.gmc_method);
    copy(out.model, source.model);
    out.track_high_thresh = source.track_high_thresh;
    out.track_low_thresh = source.track_low_thresh;
    out.new_track_thresh = source.new_track_thresh;
    out.track_buffer = source.track_buffer;
    out.match_thresh = source.match_thresh;
    out.fuse_score = source.fuse_score;
    out.delta_t = source.delta_t;
    out.inertia = source.inertia;
    out.use_byte = source.use_byte;
    out.proximity_thresh = source.proximity_thresh;
    out.appearance_thresh = source.appearance_thresh;
    out.with_reid = source.with_reid;
    out.alpha_fixed_emb = source.alpha_fixed_emb;
    out.reset_velocity_offset_occ = source.reset_velocity_offset_occ;
    out.reset_pos_offset_occ = source.reset_pos_offset_occ;
    out.enlarge_bbox_occ = source.enlarge_bbox_occ;
    out.dampen_motion_occ = source.dampen_motion_occ;
    out.active_occ_to_lost_thresh = source.active_occ_to_lost_thresh;
    out.occ_cover_thresh = source.occ_cover_thresh;
    out.occ_reappear_window = source.occ_reappear_window;
    out.init_iou_suppress = source.init_iou_suppress;
    out.lost_match_thr = source.lost_match_thr;
    out.penalty_p = source.penalty_p;
    out.penalty_q = source.penalty_q;
    out.reduce_step = source.reduce_step;
    out.iou_weight = source.iou_weight;
    out.reid_weight = source.reid_weight;
    out.conf_weight = source.conf_weight;
    out.angle_weight = source.angle_weight;
    out.tai_thr = source.tai_thr;
    out.min_track_len = source.min_track_len;
    return out;
}
class NativeTracker : public Tracker {
public:
    explicit NativeTracker(aicore_tracking_ctx* context) : ctx_(context) {}
    ~NativeTracker() override { aicore_tracking_free(ctx_); }
    void reset() override {
        if (aicore_tracking_reset(ctx_))
            throw std::runtime_error(aicore_tracking_last_error(ctx_));
    }
    std::vector<TrackedBox> update(const FrameInput& in) override {
        auto convert = [](const std::vector<TrackDet>& rows) {
            std::vector<aicore_tracking_detection> out;
            out.reserve(rows.size());
            for (const auto& d : rows)
                out.push_back({d.cx, d.cy, d.w, d.h, d.angle, d.score,
                               d.class_id, d.idx});
            return out;
        };
        const auto detections = convert(in.dets),
                   recoveries = convert(in.dets_del);
        std::vector<float> embeddings;
        size_t dim = 0;
        if (!in.feats.empty()) {
            if (in.feats.size() != in.dets.size())
                throw std::invalid_argument("tracking feature count mismatch");
            dim = in.feats.front().size();
            for (const auto& row : in.feats) {
                if (row.size() != dim)
                    throw std::invalid_argument(
                            "tracking feature dimension mismatch");
                embeddings.insert(embeddings.end(), row.begin(), row.end());
            }
        }
        aicore_image_view view{};
        if (in.frame)
            view = {in.frame->rgb, in.frame->w, in.frame->h,
                    in.frame->row_stride_bytes
                            ? in.frame->row_stride_bytes
                            : static_cast<size_t>(in.frame->w) * 3,
                    AICORE_IMAGE_RGB8};
        aicore_tracking_input input{
                sizeof(input),
                AICORE_TRACKING_ABI_VERSION,
                detections.data(),
                detections.size(),
                recoveries.data(),
                recoveries.size(),
                in.frame ? &view : nullptr,
                embeddings.empty() ? nullptr : embeddings.data(),
                dim,
                dim * sizeof(float),
                0,
                0};
        aicore_tracking_result result{};
        struct Owner {
            aicore_tracking_result* result;
            ~Owner() { aicore_tracking_result_free(result); }
        } owner{&result};
        if (aicore_tracking_update(ctx_, &input, &result))
            throw std::runtime_error(aicore_tracking_last_error(ctx_));
        std::vector<TrackedBox> out;
        out.reserve(result.count);
        for (size_t i = 0; i < result.count; ++i) {
            const auto& d = result.boxes[i].detection;
            out.push_back({{d.cx, d.cy, d.w, d.h, d.angle, d.score, d.class_id,
                            d.idx},
                           result.boxes[i].track_id});
        }
        return out;
    }

private:
    aicore_tracking_ctx* ctx_;
};
}  // namespace
bool default_tracker_config(const std::string& type, TrackConfig& out) {
    aicore_tracking_config config{};
    if (aicore_tracking_config_init(type.c_str(), &config)) return false;
    import_config(config, out);
    return true;
}
bool load_tracker_config_yaml(const std::string& path, TrackConfig& out) {
    aicore_tracking_config config{};
    if (aicore_tracking_config_from_yaml(path.c_str(), &config)) return false;
    import_config(config, out);
    return true;
}
bool resolve_tracker_config(const std::string& spec, TrackConfig& out) {
    const auto suffix = spec.substr(spec.find_last_of('.') == std::string::npos
                                            ? spec.size()
                                            : spec.find_last_of('.'));
    return suffix == ".yaml" || suffix == ".yml"
                   ? load_tracker_config_yaml(spec, out)
                   : default_tracker_config(spec, out);
}
std::unique_ptr<Tracker> create_tracker(const TrackConfig& config) {
    try {
        auto options = export_config(config);
        auto* context = aicore_tracking_create(&options);
        return context ? std::make_unique<NativeTracker>(context) : nullptr;
    } catch (const std::invalid_argument&) {
        return nullptr;
    }
}
}  // namespace tracking
}  // namespace cloudViewer
