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

    py::class_<aicore::FaceVerifyResult>(ai, "FaceVerifyResult")
            .def_readonly("distance", &aicore::FaceVerifyResult::distance)
            .def_readonly("threshold", &aicore::FaceVerifyResult::threshold)
            .def_readonly("verified", &aicore::FaceVerifyResult::verified)
            .def_readonly("anti_spoof_passed",
                          &aicore::FaceVerifyResult::anti_spoof_passed)
            .def_readonly("timings", &aicore::FaceVerifyResult::timings);

    auto facesession = py::class_<aicore::FaceSession>(
            ai, "FaceSession",
            "Reusable face detector or analysis model session.");

    facesession.def(py::init<const std::string&, const std::string&, int>(),
                    "model_path"_a, "device"_a = "auto", "threads"_a = 0,
                    "Load a local face detection or analysis GGUF without "
                    "downloading. device='auto' permits fallback; explicit "
                    "unavailable devices raise. threads=0 uses the native "
                    "default. The model determines which analysis heads "
                    "are available.",
                    py::call_guard<py::gil_scoped_release>());

    facesession.def_property_readonly("device",
                                      [](const aicore::FaceSession& s) {
                                          py::gil_scoped_release release;
                                          return s.GetDevice();
                                      });
    facesession.def(
            "verify",
            [](aicore::FaceSession& s, py::array a, py::array b,
               float threshold, bool anti_spoof, float min_detection_score) {
                BorrowedImage image_a(std::move(a)), image_b(std::move(b));
                py::gil_scoped_release release;
                return s.Verify(image_a.view(), image_b.view(), threshold,
                                anti_spoof, min_detection_score);
            },
            "image_a"_a, "image_b"_a, "threshold"_a = 0.0f,
            "anti_spoof"_a = false, "min_detection_score"_a = 0.0f,
            "Compare two images. Zero thresholds select native defaults; "
            "anti_spoof_passed=-1 means the check was not performed.");
    facesession.def("set_detection_thresholds",
                    &aicore::FaceSession::SetDetectionThresholds,
                    "confidence"_a, "iou"_a,
                    "Set face detector confidence and NMS IoU thresholds.",
                    py::call_guard<py::gil_scoped_release>());
    facesession.def(
            "embed",
            [](aicore::FaceSession& s, py::array image,
               float min_detection_score) {
                BorrowedImage input(std::move(image));
                std::vector<float> values;
                {
                    py::gil_scoped_release release;
                    values = s.Embed(input.view(), min_detection_score);
                }
                auto result = planeArray(values, values.size(), 1);
                result.resize({static_cast<py::ssize_t>(values.size())});
                return result;
            },
            "image"_a, "min_detection_score"_a = 0.0f,
            "Return an owned float32 embedding (D,); zero selects the native "
            "detection score threshold.");
    facesession.def(
            "embed_landmarks",
            [](aicore::FaceSession& s, py::array image,
               const std::array<float, 10>& landmarks) {
                BorrowedImage input(std::move(image));
                std::vector<float> values;
                {
                    py::gil_scoped_release release;
                    values = s.EmbedLandmarks(input.view(), landmarks);
                }
                auto result = planeArray(values, values.size(), 1);
                result.resize({static_cast<py::ssize_t>(values.size())});
                return result;
            },
            "image"_a, "landmarks"_a,
            "Return an owned float32 embedding aligned to five pixel landmarks "
            "supplied as flat x0,y0,...,x4,y4 coordinates.");
    facesession.def_static(
            "cosine_distance_matrix",
            [](py::array_t<float, py::array::c_style | py::array::forcecast>
                       queries,
               py::array_t<float, py::array::c_style | py::array::forcecast>
                       gallery) {
                if (queries.ndim() != 2 || gallery.ndim() != 2 ||
                    queries.shape(1) != gallery.shape(1) ||
                    queries.shape(0) > INT32_MAX ||
                    gallery.shape(0) > INT32_MAX ||
                    queries.shape(1) > INT32_MAX)
                    throw py::value_error(
                            "expected (Q,D) queries and (G,D) gallery");
                std::vector<float> q(queries.data(),
                                     queries.data() + queries.size());
                std::vector<float> g(gallery.data(),
                                     gallery.data() + gallery.size());
                std::vector<float> values;
                {
                    py::gil_scoped_release release;
                    values = aicore::FaceSession::CosineDistanceMatrix(
                            q, queries.shape(0), g, gallery.shape(0),
                            queries.shape(1));
                }
                return planeArray(values, queries.shape(0), gallery.shape(0));
            },
            "queries"_a, "gallery"_a,
            "Return owned float32 cosine distances (Q,G) for (Q,D)/(G,D) "
            "embeddings.");
    bindSessionLifetime(facesession);

    facesession.def(
            "detect",
            [](aicore::FaceSession& session, py::array image) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Detect(input.view());
            },
            "image"_a,
            "Detect faces in a uint8 gray/RGB/RGBA image. Return a FaceResult "
            "with pixel-coordinate boxes, five-point landmarks and scores.");

    facesession.def(
            "analyze",
            [](aicore::FaceSession& session, py::array image,
               float minimum_score) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Analyze(input.view(), minimum_score);
            },
            "image"_a, "minimum_score"_a = 0,
            "Run the loaded analysis model on a uint8 image. Return a "
            "FaceResult with the age, gender, spoof or embedding fields "
            "supported by that model; unavailable fields keep native "
            "defaults.");

    facesession.def(
            "landmarks",
            [](aicore::FaceSession& session, py::array image,
               aicore::FaceSession& landmark_model, float minimum_score) {
                BorrowedImage input(std::move(image));
                py::gil_scoped_release release;
                return session.Landmarks(input.view(), landmark_model,
                                         minimum_score);
            },
            "image"_a, "landmark_model"_a, "minimum_score"_a = 0,
            "Detect faces and apply a separate FaceSession loaded with dense "
            "landmark weights. Both sessions must be open and distinct. "
            "Return owned FaceResult entries with dense 2D/3D points.");
}

}  // namespace cloudViewer
