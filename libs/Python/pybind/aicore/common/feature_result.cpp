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

namespace {
template <typename T, size_t Columns>
py::array_t<T> rowArray(const std::vector<std::array<T, Columns>>& rows) {
    py::array_t<T> result({static_cast<py::ssize_t>(rows.size()),
                           static_cast<py::ssize_t>(Columns)});
    for (size_t i = 0; i < rows.size(); ++i)
        std::memcpy(result.mutable_data(i), rows[i].data(),
                    Columns * sizeof(T));
    return result;
}
}  // namespace

void pybind_aicore_common_FeatureResult(pybind11::module& ai) {
    py::class_<aicore::FeatureResult>(
            ai, "FeatureResult",
            "Owned local features in original-image pixel coordinates. Array "
            "properties return independent NumPy copies and remain valid "
            "after the result or originating session is released.")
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
                 "width"_a, "height"_a,
                 "Copy finite C-contiguous float32 keypoints (N,4) and "
                 "descriptors (N,D). The first two keypoint columns are x/y; "
                 "the remaining columns follow the feature family. Image "
                 "width and height must be positive.")
            .def_readonly("width", &aicore::FeatureResult::width,
                          "Original image width in pixels.")
            .def_readonly("height", &aicore::FeatureResult::height,
                          "Original image height in pixels.")
            .def_property_readonly(
                    "keypoints",
                    [](const aicore::FeatureResult& r) {
                        return rowArray(r.keypoints);
                    },
                    "Copied float32 array (N,4). Columns 0/1 are "
                    "original-image "
                    "x/y pixels. ALIKED/SIFT use scale/orientation for columns "
                    "2/3; LoMa uses detector score/zero.")
            .def_readonly("timings", &aicore::FeatureResult::timings)
            .def_property_readonly(
                    "descriptors",
                    [](const aicore::FeatureResult& r) {
                        if (r.descriptors.empty())
                            return py::array_t<float>(
                                    {py::ssize_t(r.keypoints.size()),
                                     py::ssize_t(r.descriptor_dim)});
                        return planeArray(r.descriptors,
                                          static_cast<int>(r.keypoints.size()),
                                          r.descriptor_dim);
                    },
                    "Copied float32 array (N,D), one descriptor per keypoint.")
            .def("__repr__", [](const aicore::FeatureResult& r) {
                return "FeatureResult with " +
                       std::to_string(r.keypoints.size()) + " keypoints and " +
                       std::to_string(r.descriptor_dim) +
                       "-dimensional descriptors.";
            });

    py::class_<aicore::MatchResult>(
            ai, "MatchResult",
            "Owned feature correspondences. Indices and scores return NumPy "
            "copies independent of the input features and matcher session.")
            .def_property_readonly(
                    "indices",
                    [](const aicore::MatchResult& r) {
                        return rowArray(r.indices);
                    },
                    "Copied int32 array (M,2): keypoint row indices in the "
                    "first and second FeatureResults, respectively.")
            .def_property_readonly(
                    "scores",
                    [](const aicore::MatchResult& r) {
                        py::array_t<float> scores(r.scores.size());
                        if (!r.scores.empty())
                            std::memcpy(scores.mutable_data(), r.scores.data(),
                                        r.scores.size() * sizeof(float));
                        return scores;
                    },
                    "Copied float32 array (M,), one native "
                    "confidence score per correspondence.")
            .def_readonly("timings", &aicore::MatchResult::timings)
            .def("__repr__", [](const aicore::MatchResult& r) {
                return "MatchResult with " + std::to_string(r.indices.size()) +
                       " correspondences.";
            });
}

}  // namespace cloudViewer
