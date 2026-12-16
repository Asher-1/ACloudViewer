// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/yolo/yolo.h"

#include "cloudViewer/aicore/yolo/Yolo.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_yolo_Yolo(pybind11::module& ai) {
    auto yolo = py::class_<aicore::YoloSession>(
            ai, "YoloSession",
            "Reusable YOLO session. Select the method matching the loaded "
            "model's task head; unsupported heads raise RuntimeError.");

    yolo.def(py::init(
                     [](const std::string& model_path,
                        const std::string& device, int threads,
                        float confidence, float iou,
                        const std::string& text_model_path,
                        const std::vector<std::string>& classes,
                        const std::vector<std::array<float, 4>>& visual_prompts,
                        bool letterbox_auto, int mask_policy,
                        const std::string& attention_accumulation,
                        uint32_t top_k, const std::array<int, 2>& input_size,
                        py::iterable visual_prompt_classes) {
                         std::vector<int32_t> prompt_classes;
                         for (const auto& value : visual_prompt_classes)
                             prompt_classes.push_back(py::cast<int32_t>(value));
                         py::gil_scoped_release release;
                         return std::unique_ptr<aicore::YoloSession>(
                                 new aicore::YoloSession(
                                         model_path, device, threads,
                                         confidence, iou, text_model_path,
                                         classes, visual_prompts,
                                         letterbox_auto, mask_policy,
                                         attention_accumulation, top_k,
                                         input_size, prompt_classes));
                     }),
             "model_path"_a, "device"_a = "auto", "threads"_a = 0,
             "confidence"_a = 0.25f, "iou"_a = 0.7f, "text_model_path"_a = "",
             "classes"_a = std::vector<std::string>{},
             "visual_prompts"_a = std::vector<std::array<float, 4>>{},
             "letterbox_auto"_a = true, "mask_policy"_a = 0,
             "attention_accumulation"_a = "upstream", py::kw_only(),
             "top_k"_a = 0, "input_size"_a = std::array<int, 2>{0, 0},
             "visual_prompt_classes"_a = py::tuple(),
             "letterbox_auto=False uses the fixed model export canvas. "
             "Mask policies: 0 nearest, 1 bilinear logits, "
             "2 bilinear probabilities, 3 Ultralytics crop/upsample. "
             "attention_accumulation='upstream' "
             "keeps the backend default; 'f32' requests F32 accumulation for "
             "the two PSA matrix products without changing tensor storage. "
             "This does not guarantee identical arithmetic across backends. "
             "top_k=0 preserves the model detection limit; "
             "input_size=(width,height) "
             "overrides the model canvas, with (0,0) retaining metadata. "
             "The selected architecture must support the requested canvas. "
             "visual_prompt_classes assigns contiguous IDs from zero to "
             "visual_prompts; boxes with the same ID form one union mask. "
             "An empty sequence keeps one class per box.")
            .def_property_readonly(
                    "attention_accumulation",
                    &aicore::YoloSession::GetAttentionAccumulation,
                    "Loaded session's accumulation request ('upstream' or "
                    "'f32'). Reading a closed session raises RuntimeError.")
            .def(
                    "detect",
                    [](aicore::YoloSession& session, py::array image) {
                        BorrowedImage input(std::move(image));
                        py::gil_scoped_release release;
                        return session.Detect(input.view());
                    },
                    "image"_a,
                    "Detect objects in a uint8 gray/RGB/RGBA image. Return "
                    "a YoloResult with original-image pixel boxes.");

    yolo.def(
            "segment",
            [](aicore::YoloSession& session, py::array image) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Segment(input.view());
            },
            "image"_a,
            "Run an instance-segmentation model on a uint8 image. Return "
            "a SegmentationResult with original-image boxes and masks.");

    yolo.def(
            "pose",
            [](aicore::YoloSession& session, py::array image) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Pose(input.view());
            },
            "image"_a,
            "Run a pose model on a uint8 image. Return a PoseResult with "
            "detections and model-defined keypoints in original-image pixels.");

    yolo.def(
            "detect_oriented",
            [](aicore::YoloSession& session, py::array image) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.DetectOriented(input.view());
            },
            "image"_a,
            "Run an oriented-box model on a uint8 image. Return an "
            "OrientedDetectionResult with pixel geometry and radian angles.");

    yolo.def(
            "semantic",
            [](aicore::YoloSession& session, py::array image) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Semantic(input.view());
            },
            "image"_a,
            "Run a semantic model on a uint8 image. Return a SemanticResult "
            "containing the label map and model class names.");

    yolo.def(
            "classify",
            [](aicore::YoloSession& session, py::array image) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Classify(input.view());
            },
            "image"_a,
            "Run a classification model on a uint8 image. Return a "
            "ClassificationResult with class scores and labels.");

    yolo.def(
            "depth",
            [](aicore::YoloSession& session, py::array image) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Depth(input.view());
            },
            "image"_a,
            "Run a depth-head model on a uint8 image. Return an owned "
            "DepthResult; consult its metric flag before interpreting units.");

    bindSessionLifetime(yolo);
}

}  // namespace cloudViewer
