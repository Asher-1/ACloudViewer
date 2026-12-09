// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/ocr/ocr.h"

#include "cloudViewer/aicore/ocr/Ocr.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_ocr_Ocr(pybind11::module& ai) {
    py::class_<aicore::TextBox>(ai, "TextBox")
            .def_readonly("quad", &aicore::TextBox::quad)
            .def_readonly("text", &aicore::TextBox::text)
            .def_readonly("language", &aicore::TextBox::language)
            .def_readonly("score", &aicore::TextBox::score)
            .def_readonly("orientation_degrees",
                          &aicore::TextBox::orientation_degrees)
            .def_readonly("orientation_score",
                          &aicore::TextBox::orientation_score);

    py::class_<aicore::TextRegion>(ai, "TextRegion")
            .def_readonly("quad", &aicore::TextRegion::quad)
            .def_readonly("class_id", &aicore::TextRegion::class_id)
            .def_readonly("reading_order", &aicore::TextRegion::reading_order)
            .def_readonly("score", &aicore::TextRegion::score);

    py::class_<aicore::OcrResult>(ai, "OcrResult")
            .def_readonly("boxes", &aicore::OcrResult::boxes)
            .def_readonly("regions", &aicore::OcrResult::regions)
            .def_readonly("labels", &aicore::OcrResult::labels)
            .def_readonly("timings", &aicore::OcrResult::timings);

    auto ocrsession = py::class_<aicore::OcrSession>(
            ai, "OcrSession",
            "Reusable text detection and recognition pipeline.");

    ocrsession.def(py::init<const std::string&, const std::string&,
                            const std::string&, int, const std::string&,
                            const std::string&, int, int, int>(),
                   "detector_path"_a, "recognizer_path"_a, "device"_a = "auto",
                   "threads"_a = 0, "layout_path"_a = "",
                   "classifier_path"_a = "", "maximum_side"_a = 0,
                   "limit_type"_a = 0, "recognition_batch"_a = 0,
                   "Load local detector/recognizer and optional layout and "
                   "orientation classifier weights. Zero sizing and batch "
                   "options retain native defaults; no assets are downloaded.",
                   py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(ocrsession);

    ocrsession.def(
            "infer",
            [](aicore::OcrSession& session, py::array image) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Infer(input.view());
            },
            "image"_a,
            "Recognize text in a uint8 gray/RGB/RGBA image. Return an owned "
            "OcrResult with pixel quadrilaterals, text/confidence, optional "
            "orientation and layout regions, class labels and stage timings.");
}

}  // namespace cloudViewer
