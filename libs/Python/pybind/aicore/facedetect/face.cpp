// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/facedetect/face.h"

#include "cloudViewer/aicore/facedetect/Face.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_facedetect_Face(pybind11::module& ai) {
    py::class_<aicore::Face>(ai, "Face")
            .def_readonly("box", &aicore::Face::box)
            .def_readonly("score", &aicore::Face::score)
            .def_readonly("landmarks", &aicore::Face::landmarks)
            .def_readonly("age", &aicore::Face::age)
            .def_readonly("gender", &aicore::Face::gender)
            .def_readonly("spoof_score", &aicore::Face::spoof_score)
            .def_property_readonly("embedding",
                                   [](const aicore::Face& r) {
                                       return ScalarList<float>(r.embedding);
                                   })
            .def_readonly("dense_points_2d", &aicore::Face::dense_points_2d)
            .def_readonly("dense_points_3d", &aicore::Face::dense_points_3d);

    py::class_<aicore::FaceResult>(ai, "FaceResult")
            .def_readonly("faces", &aicore::FaceResult::faces)
            .def_readonly("timings", &aicore::FaceResult::timings);

    auto facesession = py::class_<aicore::FaceSession>(ai, "FaceSession");

    facesession.def(py::init<const std::string&, const std::string&, int>(),
                    "model_path"_a, "device"_a = "auto", "threads"_a = 0,
                    py::call_guard<py::gil_scoped_release>());

    bindSessionLifetime(facesession);

    facesession.def(
            "detect",
            [](aicore::FaceSession& session, py::array image) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Detect(input.view());
            },
            "image"_a);

    facesession.def(
            "analyze",
            [](aicore::FaceSession& session, py::array image,
               float minimum_score) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Analyze(input.view(), minimum_score);
            },
            "image"_a, "minimum_score"_a = 0);

    facesession.def(
            "landmarks",
            [](aicore::FaceSession& session, py::array image,
               aicore::FaceSession& landmark_model, float minimum_score) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Landmarks(input.view(), landmark_model,
                                         minimum_score);
            },
            "image"_a, "landmark_model"_a, "minimum_score"_a = 0);
}

}  // namespace cloudViewer
