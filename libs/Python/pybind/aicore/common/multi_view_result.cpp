// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/common/multi_view_result.h"

#include "cloudViewer/aicore/common/MultiViewResult.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_common_MultiViewResult(pybind11::module& ai) {
    auto result = py::class_<aicore::MultiViewResult>(ai, "MultiViewResult");
    result.def_readonly("views", &aicore::MultiViewResult::views)
            .def_readonly("width", &aicore::MultiViewResult::width)
            .def_readonly("height", &aicore::MultiViewResult::height)
            .def_readonly("pose_stride", &aicore::MultiViewResult::pose_stride)
            .def_readonly("gaussian_stride",
                          &aicore::MultiViewResult::gaussian_stride)
            .def_readonly("sh_degree", &aicore::MultiViewResult::sh_degree)
            .def_readonly("architecture",
                          &aicore::MultiViewResult::architecture)
            .def_readonly("query_frame", &aicore::MultiViewResult::query_frame)
            .def_readonly("valid_sizes", &aicore::MultiViewResult::valid_sizes)
            .def_property_readonly("scale",
                                   [](const aicore::MultiViewResult& r) {
                                       return ScalarList<float>(r.scale);
                                   })
            .def_property_readonly("embedding",
                                   [](const aicore::MultiViewResult& r) {
                                       return ScalarList<float>(r.embedding);
                                   })
            .def_readonly("timings", &aicore::MultiViewResult::timings)
            .def_property_readonly(
                    "depth",
                    [](const aicore::MultiViewResult& r) {
                        auto a = planeArray(
                                r.depth,
                                static_cast<py::ssize_t>(r.views) * r.height,
                                r.width);
                        if (!r.depth.empty())
                            a.resize({r.views, r.height, r.width});
                        return a;
                    })
            .def_property_readonly(
                    "confidence",
                    [](const aicore::MultiViewResult& r) {
                        auto a = planeArray(
                                r.confidence,
                                static_cast<py::ssize_t>(r.views) * r.height,
                                r.width);
                        if (!r.confidence.empty())
                            a.resize({r.views, r.height, r.width});
                        return a;
                    })
            .def_property_readonly(
                    "mask",
                    [](const aicore::MultiViewResult& r) {
                        auto a = planeArray(
                                r.mask,
                                static_cast<py::ssize_t>(r.views) * r.height,
                                r.width);
                        if (!r.mask.empty())
                            a.resize({r.views, r.height, r.width});
                        return a;
                    })
            .def_property_readonly(
                    "points",
                    [](const aicore::MultiViewResult& r) {
                        auto a = planeArray(
                                r.points,
                                static_cast<py::ssize_t>(r.views) * r.height,
                                static_cast<py::ssize_t>(r.width) * 3);
                        if (!r.points.empty())
                            a.resize({r.views, r.height, r.width, 3});
                        return a;
                    })
            .def_property_readonly(
                    "local_points",
                    [](const aicore::MultiViewResult& r) {
                        auto a = planeArray(
                                r.local_points,
                                static_cast<py::ssize_t>(r.views) * r.height,
                                static_cast<py::ssize_t>(r.width) * 3);
                        if (!r.local_points.empty())
                            a.resize({r.views, r.height, r.width, 3});
                        return a;
                    })
            .def_property_readonly(
                    "normal",
                    [](const aicore::MultiViewResult& r) {
                        auto a = planeArray(
                                r.normal,
                                static_cast<py::ssize_t>(r.views) * r.height,
                                static_cast<py::ssize_t>(r.width) * 3);
                        if (!r.normal.empty())
                            a.resize({r.views, r.height, r.width, 3});
                        return a;
                    })
            .def_property_readonly("pose",
                                   [](const aicore::MultiViewResult& r) {
                                       auto a = planeArray(r.pose, r.views,
                                                           r.pose_stride);
                                       return a;
                                   })
            .def_property_readonly("w2c",
                                   [](const aicore::MultiViewResult& r) {
                                       auto a = planeArray(r.w2c, r.views, 16);
                                       if (!r.w2c.empty())
                                           a.resize({r.views, 4, 4});
                                       return a;
                                   })
            .def_property_readonly("cam2world",
                                   [](const aicore::MultiViewResult& r) {
                                       auto a = planeArray(r.cam2world, r.views,
                                                           16);
                                       if (!r.cam2world.empty())
                                           a.resize({r.views, 4, 4});
                                       return a;
                                   })
            .def_property_readonly("intrinsics",
                                   [](const aicore::MultiViewResult& r) {
                                       auto a = planeArray(r.intrinsics,
                                                           r.views, 4);
                                       return a;
                                   })
            .def_property_readonly(
                    "gaussians", [](const aicore::MultiViewResult& r) {
                        return planeArray(
                                r.gaussians,
                                r.gaussian_stride
                                        ? r.gaussians.size() / r.gaussian_stride
                                        : 0,
                                r.gaussian_stride);
                    });
    using Result = aicore::MultiViewResult;
    struct MotionField {
        const char* name;
        std::vector<float> Result::*member;
        int components;
    };
    for (const auto& field :
         {MotionField{"tracks", &Result::tracks, 2},
          MotionField{"visibility", &Result::visibility, 1},
          MotionField{"track_confidence", &Result::track_confidence, 1},
          MotionField{"dynamic_mask", &Result::dynamic_mask, 1},
          MotionField{"display_confidence", &Result::display_confidence, 1},
          MotionField{"tracks_3d", &Result::tracks_3d, 3}}) {
        result.def_property_readonly(field.name, [field](const Result& r) {
            const auto& values = r.*(field.member);
            auto a = planeArray(
                    values, static_cast<py::ssize_t>(r.views) * r.height,
                    static_cast<py::ssize_t>(r.width) * field.components);
            if (!values.empty()) {
                if (field.components == 1)
                    a.resize({r.views, r.height, r.width});
                else
                    a.resize({r.views, r.height, r.width, field.components});
            }
            return a;
        });
    }
}

}  // namespace cloudViewer
