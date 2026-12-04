// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/common/feature_result.h"

#include "cloudViewer/aicore/common/FeatureResult.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_common_FeatureResult(pybind11::module& ai) {
    py::class_<aicore::FeatureResult>(ai, "FeatureResult")
            .def(py::init([](py::array_t<float, py::array::c_style> keypoints,
                             py::array_t<float, py::array::c_style> descriptors,
                             int width, int height) {
                     if (width <= 0 || height <= 0 || keypoints.ndim() != 2 ||
                         keypoints.shape(1) != 4 || descriptors.ndim() != 2 ||
                         descriptors.shape(0) != keypoints.shape(0) ||
                         descriptors.shape(1) <= 0 ||
                         keypoints.shape(0) >
                                 std::numeric_limits<int32_t>::max() ||
                         descriptors.shape(1) >
                                 std::numeric_limits<int32_t>::max())
                         throw py::value_error(
                                 "features require positive image dimensions, "
                                 "Nx4 keypoints and NxD descriptors");
                     for (const auto* array : {&keypoints, &descriptors})
                         for (py::ssize_t i = 0; i < array->size(); ++i)
                             if (!std::isfinite(array->data()[i]))
                                 throw py::value_error(
                                         "features must contain finite values");
                     aicore::FeatureResult result;
                     result.width = width;
                     result.height = height;
                     result.descriptor_dim =
                             static_cast<int>(descriptors.shape(1));
                     result.keypoints.resize(keypoints.shape(0));
                     if (keypoints.size())
                         std::memcpy(result.keypoints.data(), keypoints.data(),
                                     keypoints.size() * sizeof(float));
                     result.descriptors.assign(
                             descriptors.data(),
                             descriptors.data() + descriptors.size());
                     return result;
                 }),
                 "keypoints"_a.noconvert(), "descriptors"_a.noconvert(),
                 "width"_a, "height"_a)
            .def_readonly("width", &aicore::FeatureResult::width)
            .def_readonly("height", &aicore::FeatureResult::height)
            .def_readonly("keypoints", &aicore::FeatureResult::keypoints)
            .def_readonly("timings", &aicore::FeatureResult::timings)
            .def_property_readonly(
                    "descriptors", [](const aicore::FeatureResult& r) {
                        return planeArray(r.descriptors,
                                          static_cast<int>(r.keypoints.size()),
                                          r.descriptor_dim);
                    });

    py::class_<aicore::MatchResult>(ai, "MatchResult")
            .def_readonly("indices", &aicore::MatchResult::indices)
            .def_property_readonly("scores",
                                   [](const aicore::MatchResult& r) {
                                       return ScalarList<float>(r.scores);
                                   })
            .def_readonly("timings", &aicore::MatchResult::timings);
}

}  // namespace cloudViewer
