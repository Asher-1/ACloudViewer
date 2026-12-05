// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/vlx_seek/vlx_seek.h"

#include "cloudViewer/aicore/vlx_seek/VlxSeek.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_vlx_seek_VlxSeek(pybind11::module& ai) {
    auto vlx = py::class_<aicore::VlxSeekSession>(
            ai, "VlxSeekSession",
            "Reusable VLX-Seek region retrieval and grounding pipeline.");

    vlx.def(py::init<const std::string&, const std::string&, const std::string&,
                     const std::string&, int, int>(),
            "detector_path"_a, "vision_path"_a, "llm_path"_a,
            "device"_a = "auto", "threads"_a = 0, "maximum_tokens"_a = 2048,
            "Load local detector, vision encoder and language-model files "
            "without downloading. device='auto' permits fallback; explicit "
            "unavailable devices raise. threads=0 uses the native default. "
            "maximum_tokens bounds generated language output.",
            py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(vlx);

    vlx.def(
            "infer",
            [](aicore::VlxSeekSession& session, py::array image,
               const std::string& task, const std::string& text,
               const std::string& language,
               const std::vector<std::array<float, 4>>& boxes,
               const ScalarList<int32_t>& targets) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Infer(input.view(), task, text, language, boxes,
                                     targets);
            },
            "image"_a, "task"_a, "text"_a, "language"_a = "en",
            "boxes"_a = std::vector<std::array<float, 4>>{},
            "targets"_a = ScalarList<int32_t>{},
            "Run the selected native task template on a uint8 image and text "
            "query. language selects the template language; optional boxes "
            "and target indices supply task-specific region constraints. "
            "Return an owned ReferringResult with boxes and generated answer.");
}

}  // namespace cloudViewer
