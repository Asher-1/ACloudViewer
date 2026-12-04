// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/loma/loma.h"

#include "cloudViewer/aicore/common/FeatureResult.h"
#include "cloudViewer/aicore/loma/Loma.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_loma_Loma(pybind11::module& ai) {
    auto lomadetectorsession =
            py::class_<aicore::LomaDetectorSession>(ai, "LomaDetectorSession");

    lomadetectorsession.def(
            py::init<const std::string&, const std::string&, int, int>(),
            "model_path"_a, "device"_a = "auto", "threads"_a = 0,
            "maximum_keypoints"_a = 2048,
            py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(lomadetectorsession);

    auto lomadescriptorsession = py::class_<aicore::LomaDescriptorSession>(
            ai, "LomaDescriptorSession");

    lomadescriptorsession.def(
            py::init<const std::string&, const std::string&, int>(),
            "model_path"_a, "device"_a = "auto", "threads"_a = 0,
            py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(lomadescriptorsession);

    auto lomamatchersession =
            py::class_<aicore::LomaMatcherSession>(ai, "LomaMatcherSession");

    lomamatchersession.def(
            py::init<const std::string&, const std::string&, int, double>(),
            "model_path"_a, "device"_a = "auto", "threads"_a = 0,
            "minimum_score"_a = 0.1, py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(lomamatchersession);

    lomadetectorsession.def(
            "detect",
            [](aicore::LomaDetectorSession& session, py::array image) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Detect(input.view());
            },
            "image"_a);

    lomadescriptorsession.def(
            "describe",
            [](aicore::LomaDescriptorSession& session, py::array image,
               const aicore::FeatureResult& features) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Describe(input.view(), features);
            },
            "image"_a, "features"_a);

    lomamatchersession.def("match", &aicore::LomaMatcherSession::Match,
                           "first"_a, "second"_a,
                           py::call_guard<py::gil_scoped_release>());
}

}  // namespace cloudViewer
