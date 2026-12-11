// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/sam3/sam.h"

#include "cloudViewer/aicore/sam3/Sam.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_sam3_Sam(pybind11::module& ai) {
    py::class_<aicore::PromptSegmentationResult>(ai, "PromptSegmentationResult")
            .def_readonly("boxes", &aicore::PromptSegmentationResult::boxes)
            .def_property_readonly(
                    "scores",
                    [](const aicore::PromptSegmentationResult& r) {
                        return ScalarList<float>(r.scores);
                    })
            .def_property_readonly(
                    "iou",
                    [](const aicore::PromptSegmentationResult& r) {
                        return ScalarList<float>(r.iou);
                    })
            .def_property_readonly(
                    "instance_ids",
                    [](const aicore::PromptSegmentationResult& r) {
                        return ScalarList<int32_t>(r.instance_ids);
                    })
            .def_readonly("masks", &aicore::PromptSegmentationResult::masks)
            .def_readonly("timings",
                          &aicore::PromptSegmentationResult::timings);

    auto sam = py::class_<aicore::SamSession>(
            ai, "SamSession",
            "Reusable prompt segmentation and stateful tracking session.");

    sam.def(py::init<const std::string&, const std::string&, int, int, int,
                     float, float, float, int, int, int, int, int>(),
            "model_path"_a, "device"_a = "auto", "threads"_a = 0,
            "image_size"_a = 0, "sam2_profile"_a = 0, py::kw_only(),
            "score_threshold"_a = 0.5f, "nms_threshold"_a = 0.1f,
            "assoc_iou_threshold"_a = 0.1f, "hotstart_delay"_a = 15,
            "max_keep_alive"_a = 30, "recondition_every"_a = 16,
            "fill_hole_area"_a = 16, "original_sam_input_height"_a = 684,
            "Load a local model without downloads. image_size=0 keeps its "
            "native encoder resolution. sam2_profile=0 preserves the native "
            "SAM2 preprocessing/attention contract; 1 selects X-AnyLabeling "
            "float Pillow bilinear resizing and F32 matrix operations; "
            "2 selects its camera predictor contract. "
            "score_threshold/nms_threshold initialize both prompt and tracker "
            "defaults. assoc_iou_threshold controls track association; "
            "hotstart_delay, max_keep_alive and recondition_every are frame "
            "counts. fill_hole_area is a mask area in pixels. "
            "original_sam_input_height selects the original SAM affine canvas "
            "height in [1,1024]; 684 preserves the native default and 682 "
            "matches YOLOv5-MobileSAM. A nondefault height requires an "
            "original SAM model; canvas width stays 1024. "
            "device='auto' permits fallback; explicit unavailable devices "
            "raise. threads=0 uses the native default.",
            py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(sam);

    sam.def(
            "segment",
            [](aicore::SamSession& session, py::array image,
               const std::string& text,
               const std::vector<std::array<float, 2>>& positive,
               const std::vector<std::array<float, 2>>& negative,
               const std::vector<std::array<float, 4>>& boxes,
               const std::vector<std::array<float, 4>>& negative_boxes,
               bool multimask, float score_threshold, float nms_threshold) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Segment(input.view(), text, positive, negative,
                                       boxes, negative_boxes, multimask,
                                       score_threshold, nms_threshold);
            },
            "image"_a, "text"_a = "",
            "positive_points"_a = std::vector<std::array<float, 2>>{},
            "negative_points"_a = std::vector<std::array<float, 2>>{},
            "boxes"_a = std::vector<std::array<float, 4>>{},
            "negative_boxes"_a = std::vector<std::array<float, 4>>{},
            "multimask"_a = false, "score_threshold"_a = 0,
            "nms_threshold"_a = 0,
            "Segment a uint8 RGB (H,W,3) image with original-image pixel "
            "points or xyxy boxes. Text/positive/negative exemplar prompts "
            "use the concept path and cannot be combined with point prompts. "
            "A single box without text uses the visual-prompt path. Return "
            "an owned PromptSegmentationResult with masks, scores, boxes "
            "and instance IDs. Prompt support depends on the loaded model.");

    sam.def(
            "track",
            [](aicore::SamSession& session, py::array image,
               const std::string& text, bool propagate) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Track(input.view(), text, propagate);
            },
            "image"_a, "text"_a = "", "propagate"_a = false,
            "Process the next uint8 RGB frame in the session's tracker. "
            "propagate=True selects native propagation; otherwise use the "
            "tracking/detection path. text replaces the tracker's text prompt "
            "on this call. Return an owned PromptSegmentationResult; call "
            "reset_tracker() before an unrelated sequence.");

    sam.def(
            "add_instance",
            [](aicore::SamSession& session,
               const std::vector<std::array<float, 2>>& positive,
               const std::vector<std::array<float, 2>>& negative,
               const ScalarList<float>& box) {
                py::gil_scoped_release release;
                return session.AddInstance(positive, negative, box);
            },
            "positive_points"_a,
            "negative_points"_a = std::vector<std::array<float, 2>>{},
            "box"_a = ScalarList<float>{},
            "Add a prompted instance to the most recently tracked frame and "
            "return its instance ID. Requires track() first. Points and the "
            "optional four-value xyxy box use original-image pixel "
            "coordinates.");

    sam.def("reset_tracker", &aicore::SamSession::ResetTracker,
            "Clear tracking state while retaining the loaded model. Safe "
            "before tracking has started; the session must remain open.",
            py::call_guard<py::gil_scoped_release>());

    sam.def(
            "segment_tracked_frame",
            [](aicore::SamSession& session,
               const std::vector<std::array<float, 2>>& positive,
               const std::vector<std::array<float, 2>>& negative,
               const ScalarList<float>& box, bool multimask) {
                py::gil_scoped_release release;
                return session.SegmentTrackedFrame(positive, negative, box,
                                                   multimask);
            },
            "positive_points"_a = std::vector<std::array<float, 2>>{},
            "negative_points"_a = std::vector<std::array<float, 2>>{},
            "box"_a = ScalarList<float>{}, "multimask"_a = false,
            "Segment the most recently tracked frame without advancing it. "
            "Use original-image pixel points or a four-value xyxy box. "
            "Requires track() first; returns owned masks and timings.");

    sam.def(
            "add_instance_from_mask",
            [](aicore::SamSession& session, py::array mask) {
                BorrowedImage input(std::move(mask));
                py::gil_scoped_release release;
                return session.AddInstanceFromMask(input.view());
            },
            "mask"_a,
            "Add an instance from a uint8 (H,W) binary mask containing "
            "0/255 in the current frame's original dimensions. Padded rows "
            "are supported. Requires track() first; returns the instance ID.");

    sam.def("refine_instance", &aicore::SamSession::RefineInstance,
            "instance_id"_a, "positive_points"_a,
            "negative_points"_a = std::vector<std::array<float, 2>>{},
            "Refine an existing tracked instance with original-image pixel "
            "points on the encoded frame. The native tracker updates its "
            "conditioning frame and propagation position.",
            py::call_guard<py::gil_scoped_release>());

    sam.def_property_readonly(
            "tracker_frame_index", &aicore::SamSession::GetTrackerFrameIndex,
            "Native propagation position; -1 before tracker creation. "
            "Adding or refining prompts may move this position back to the "
            "conditioning frame.");
}

}  // namespace cloudViewer
