// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/tracking/tracking.h"

#include "cloudViewer/aicore/tracking/Tracking.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;
namespace {
using Detections =
        py::array_t<double, py::array::c_style | py::array::forcecast>;
std::vector<aicore_tracking_detection> detections(const Detections& array) {
    if (array.ndim() != 2 || array.shape(1) != 8)
        throw py::value_error(
                "detections must have shape (N,8): "
                "cx,cy,w,h,angle,score,class_id,idx");
    auto rows = array.unchecked<2>();
    std::vector<aicore_tracking_detection> result;
    result.reserve(array.shape(0));
    for (py::ssize_t i = 0; i < array.shape(0); ++i) {
        for (int j = 0; j < 8; ++j)
            if (!std::isfinite(rows(i, j)))
                throw py::value_error("non-finite detection");
        for (int j = 6; j < 8; ++j)
            if (rows(i, j) < INT32_MIN || rows(i, j) > INT32_MAX ||
                std::trunc(rows(i, j)) != rows(i, j))
                throw py::value_error("class_id and idx must be int32 values");
        result.push_back(
                {static_cast<float>(rows(i, 0)), static_cast<float>(rows(i, 1)),
                 static_cast<float>(rows(i, 2)), static_cast<float>(rows(i, 3)),
                 static_cast<float>(rows(i, 4)), static_cast<float>(rows(i, 5)),
                 static_cast<int32_t>(rows(i, 6)),
                 static_cast<int32_t>(rows(i, 7))});
    }
    return result;
}
}  // namespace
void pybind_aicore_tracking_Tracking(py::module& ai) {
    py::class_<aicore_tracking_config> config(ai, "TrackingConfig");
    config.def(py::init([](const std::string& type) {
                   aicore_tracking_config result{};
                   if (aicore_tracking_config_init(type.c_str(), &result))
                       throw py::value_error(
                               aicore_tracking_last_error(nullptr));
                   return result;
               }),
               "tracker_type"_a = "tracktrack")
            .def_static(
                    "from_yaml",
                    [](const std::string& path) {
                        aicore_tracking_config result{};
                        if (aicore_tracking_config_from_yaml(path.c_str(),
                                                             &result))
                            throw py::value_error(
                                    aicore_tracking_last_error(nullptr));
                        return result;
                    },
                    "path"_a);
    auto string_property = [&](const char* name, auto member) {
        config.def_property(
                name,
                [member](const aicore_tracking_config& c) {
                    return std::string(c.*member);
                },
                [member](aicore_tracking_config& c, const std::string& value) {
                    auto& dest = c.*member;
                    if (value.size() >= sizeof(dest) ||
                        value.find('\0') != std::string::npos)
                        throw py::value_error("invalid tracking config string");
                    std::memset(dest, 0, sizeof(dest));
                    std::memcpy(dest, value.data(), value.size());
                });
    };
    string_property("tracker_type", &aicore_tracking_config::tracker_type);
    string_property("gmc_method", &aicore_tracking_config::gmc_method);
    string_property("model", &aicore_tracking_config::model);
    config.def_readwrite("track_high_thresh",
                         &aicore_tracking_config::track_high_thresh);
    config.def_readwrite("track_low_thresh",
                         &aicore_tracking_config::track_low_thresh);
    config.def_readwrite("new_track_thresh",
                         &aicore_tracking_config::new_track_thresh);
    config.def_readwrite("track_buffer", &aicore_tracking_config::track_buffer);
    config.def_readwrite("match_thresh", &aicore_tracking_config::match_thresh);
    config.def_readwrite("fuse_score", &aicore_tracking_config::fuse_score);
    config.def_readwrite("delta_t", &aicore_tracking_config::delta_t);
    config.def_readwrite("inertia", &aicore_tracking_config::inertia);
    config.def_readwrite("use_byte", &aicore_tracking_config::use_byte);
    config.def_readwrite("proximity_thresh",
                         &aicore_tracking_config::proximity_thresh);
    config.def_readwrite("appearance_thresh",
                         &aicore_tracking_config::appearance_thresh);
    config.def_readwrite("with_reid", &aicore_tracking_config::with_reid);
    config.def_readwrite("alpha_fixed_emb",
                         &aicore_tracking_config::alpha_fixed_emb);
    config.def_readwrite("reset_velocity_offset_occ",
                         &aicore_tracking_config::reset_velocity_offset_occ);
    config.def_readwrite("reset_pos_offset_occ",
                         &aicore_tracking_config::reset_pos_offset_occ);
    config.def_readwrite("enlarge_bbox_occ",
                         &aicore_tracking_config::enlarge_bbox_occ);
    config.def_readwrite("dampen_motion_occ",
                         &aicore_tracking_config::dampen_motion_occ);
    config.def_readwrite("active_occ_to_lost_thresh",
                         &aicore_tracking_config::active_occ_to_lost_thresh);
    config.def_readwrite("occ_cover_thresh",
                         &aicore_tracking_config::occ_cover_thresh);
    config.def_readwrite("occ_reappear_window",
                         &aicore_tracking_config::occ_reappear_window);
    config.def_readwrite("init_iou_suppress",
                         &aicore_tracking_config::init_iou_suppress);
    config.def_readwrite("lost_match_thr",
                         &aicore_tracking_config::lost_match_thr);
    config.def_readwrite("penalty_p", &aicore_tracking_config::penalty_p);
    config.def_readwrite("penalty_q", &aicore_tracking_config::penalty_q);
    config.def_readwrite("reduce_step", &aicore_tracking_config::reduce_step);
    config.def_readwrite("iou_weight", &aicore_tracking_config::iou_weight);
    config.def_readwrite("reid_weight", &aicore_tracking_config::reid_weight);
    config.def_readwrite("conf_weight", &aicore_tracking_config::conf_weight);
    config.def_readwrite("angle_weight", &aicore_tracking_config::angle_weight);
    config.def_readwrite("tai_thr", &aicore_tracking_config::tai_thr);
    config.def_readwrite("min_track_len",
                         &aicore_tracking_config::min_track_len);

    py::class_<aicore::TrackingResult>(ai, "TrackingResult")
            .def_readonly("source_id", &aicore::TrackingResult::source_id)
            .def_readonly("generation", &aicore::TrackingResult::generation)
            .def_readonly("timings", &aicore::TrackingResult::timings)
            .def_property_readonly(
                    "boxes",
                    [](const aicore::TrackingResult& r) {
                        py::array_t<double> out(
                                {static_cast<py::ssize_t>(r.boxes.size()),
                                 py::ssize_t(9)});
                        auto a = out.mutable_unchecked<2>();
                        for (size_t i = 0; i < r.boxes.size(); ++i) {
                            const auto& d = r.boxes[i].detection;
                            a(i, 0) = d.cx;
                            a(i, 1) = d.cy;
                            a(i, 2) = d.w;
                            a(i, 3) = d.h;
                            a(i, 4) = d.angle;
                            a(i, 5) = d.score;
                            a(i, 6) = d.class_id;
                            a(i, 7) = d.idx;
                            a(i, 8) = r.boxes[i].track_id;
                        }
                        return out;
                    },
                    "Owned float64 rows "
                    "(cx,cy,w,h,angle,score,class_id,idx,track_id); int32 IDs "
                    "remain exact.");
    py::class_<aicore::TrackingSession> session(
            ai, "TrackingSession",
            "Stateful CPU association/GMC shared with plugins; no OpenCV or "
            "model dependency.");
    session.def(py::init<const aicore_tracking_config&>(), "config"_a,
                py::call_guard<py::gil_scoped_release>(),
                "Create independent CPU association/GMC state from a config "
                "snapshot. No model, download or inference device is needed.")
            .def("reset", &aicore::TrackingSession::Reset,
                 py::call_guard<py::gil_scoped_release>(),
                 "Clear tracks, IDs, GMC history and cancellation for a new "
                 "sequence; wait for an active update to finish.")
            .def("cancel", &aicore::TrackingSession::Cancel,
                 py::call_guard<py::gil_scoped_release>(),
                 "Latch cancellation during an update. Cancelled results are "
                 "suppressed; reset is required before the next update.")
            .def(
                    "update",
                    [](aicore::TrackingSession& session, const Detections& rows,
                       py::object image, py::object embeddings,
                       py::object recoveries, uint64_t source_id,
                       uint64_t generation) {
                        auto dets = detections(rows);
                        std::vector<aicore_tracking_detection> recovered;
                        if (!recoveries.is_none()) {
                            auto array = Detections::ensure(recoveries);
                            if (!array)
                                throw py::type_error(
                                        "recoveries must be a numeric array");
                            recovered = detections(array);
                        }
                        std::unique_ptr<BorrowedImage> frame;
                        if (!image.is_none())
                            frame = std::make_unique<BorrowedImage>(
                                    py::cast<py::array>(image));
                        py::array_t<float,
                                    py::array::c_style | py::array::forcecast>
                                feats;
                        if (!embeddings.is_none()) {
                            feats = decltype(feats)::ensure(embeddings);
                            if (!feats || feats.ndim() != 2 ||
                                feats.shape(0) != rows.shape(0) ||
                                feats.shape(1) <= 0)
                                throw py::value_error(
                                        "embeddings must have shape (N,D), "
                                        "D>0");
                        }
                        aicore_tracking_input input{
                                sizeof(input),
                                AICORE_TRACKING_ABI_VERSION,
                                dets.data(),
                                dets.size(),
                                recovered.data(),
                                recovered.size(),
                                frame ? &frame->view() : nullptr,
                                embeddings.is_none() ? nullptr : feats.data(),
                                embeddings.is_none()
                                        ? 0
                                        : static_cast<size_t>(feats.shape(1)),
                                embeddings.is_none()
                                        ? 0
                                        : static_cast<size_t>(feats.strides(0)),
                                source_id,
                                generation};
                        py::gil_scoped_release release;
                        return session.Update(input);
                    },
                    "detections"_a, "image"_a = py::none(),
                    "embeddings"_a = py::none(), "recoveries"_a = py::none(),
                    "source_id"_a = 0, "generation"_a = 0,
                    "Advance one frame, including empty (0,8) frames. Input "
                    "boxes are center pixel coordinates; "
                    "angle=-10 is axis aligned. image is borrowed uint8 "
                    "gray/RGB/RGBA. "
                    "Embeddings are finite (N,D) appearance features, "
                    "recoveries are (M,8) loose-NMS boxes. "
                    "Invalid input preserves state; cancel resets state and "
                    "requires reset before reuse.");
    bindSessionLifetime(session);
}
}  // namespace cloudViewer
