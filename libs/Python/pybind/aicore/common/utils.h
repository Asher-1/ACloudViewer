// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "aicore/image_view.h"
#include "cloudViewer/aicore/common/MeshResult.h"
#include "pybind/cloudViewer_pybind.h"

namespace cloudViewer {
namespace aicore_binding {
namespace py = pybind11;

// Use a distinct binding-only container for Python list values. The module's
// canonical casters make std::vector<int/float/uint8_t> opaque; specializing
// those same types as lists in another translation unit violates the ODR.
template <typename T>
struct ScalarList : std::vector<T> {
    using std::vector<T>::vector;
    ScalarList() = default;
    explicit ScalarList(const std::vector<T>& values)
        : std::vector<T>(values) {}
};

}  // namespace aicore_binding
}  // namespace cloudViewer

namespace pybind11 {
namespace detail {
template <typename T>
struct type_caster<cloudViewer::aicore_binding::ScalarList<T>>
    : list_caster<cloudViewer::aicore_binding::ScalarList<T>, T> {};
}  // namespace detail
}  // namespace pybind11

namespace cloudViewer {
namespace aicore_binding {

// A padded positive row stride is accepted without copying. Incompatible
// column/channel strides are copied explicitly while the GIL is held.
class BorrowedImage {
public:
    explicit BorrowedImage(py::array image) : owner_(std::move(image)) {
        if (!owner_.dtype().is(py::dtype::of<uint8_t>()))
            throw py::type_error("image must have dtype uint8");
        if (owner_.ndim() != 2 && owner_.ndim() != 3)
            throw py::value_error(
                    "image must have shape (H,W), (H,W,3) or (H,W,4)");
        const py::ssize_t channels = owner_.ndim() == 2 ? 1 : owner_.shape(2);
        if (channels != 1 && channels != 3 && channels != 4)
            throw py::value_error("image channels must be 1, 3 or 4");
        if (owner_.shape(0) <= 0 || owner_.shape(1) <= 0 ||
            owner_.shape(0) > std::numeric_limits<int32_t>::max() ||
            owner_.shape(1) > std::numeric_limits<int32_t>::max())
            throw py::value_error(
                    "image dimensions are outside the native range");
        if (owner_.strides(0) < owner_.shape(1) * channels ||
            owner_.strides(1) != channels ||
            (owner_.ndim() == 3 && owner_.strides(2) != 1))
            owner_ = py::array_t<uint8_t, py::array::c_style>::ensure(owner_);
        if (!owner_) throw py::value_error("image cannot be made contiguous");
        view_ = {static_cast<const uint8_t*>(owner_.data()),
                 static_cast<int32_t>(owner_.shape(1)),
                 static_cast<int32_t>(owner_.shape(0)),
                 static_cast<size_t>(owner_.strides(0)),
                 channels == 1   ? AICORE_IMAGE_GRAY8
                 : channels == 3 ? AICORE_IMAGE_RGB8
                                 : AICORE_IMAGE_RGBA8};
    }
    const aicore_image_view& view() const { return view_; }

private:
    py::array owner_;
    aicore_image_view view_{};
};

template <typename T>
py::array_t<T> planeArray(const std::vector<T>& plane,
                          py::ssize_t height,
                          py::ssize_t width) {
    if (plane.empty()) return py::array_t<T>(py::array::ShapeContainer{0, 0});
    if (height < 0 || width < 0 ||
        static_cast<uint64_t>(height) * static_cast<uint64_t>(width) !=
                plane.size())
        throw std::runtime_error("invalid native array shape");
    py::array_t<T> result({height, width});
    std::memcpy(result.mutable_data(), plane.data(), plane.size() * sizeof(T));
    return result;
}

template <typename T>
std::vector<T> matrixVector(py::handle value, int columns, const char* name) {
    auto array =
            py::array_t<T, py::array::c_style | py::array::forcecast>::ensure(
                    value);
    if (!array || array.ndim() != 2 || array.shape(1) != columns ||
        array.shape(0) > INT32_MAX)
        throw py::value_error(std::string(name) +
                              " has an invalid matrix shape");
    return std::vector<T>(array.data(), array.data() + array.size());
}
inline aicore::MeshResult meshInput(py::handle vertices,
                                    py::handle triangles,
                                    py::handle pbr) {
    aicore::MeshResult mesh;
    mesh.vertices = matrixVector<float>(vertices, 3, "vertices");
    mesh.triangles = matrixVector<int32_t>(triangles, 3, "triangles");
    if (!pbr.is_none()) {
        mesh.pbr = matrixVector<float>(pbr, 6, "pbr");
        if (mesh.pbr.size() != mesh.vertices.size() * 2)
            throw py::value_error("pbr must have one row per vertex");
    }
    return mesh;
}
inline py::bytes meshBytes(const std::vector<uint8_t>& bytes) {
    return py::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

template <typename Session>
void bindSessionLifetime(py::class_<Session>& type) {
    type.def("close", &Session::Close,
             "Release this session's native model and state. Repeated calls "
             "are safe. Previously returned results remain valid; inference "
             "on a closed session raises RuntimeError.",
             py::call_guard<py::gil_scoped_release>())
            .def(
                    "__enter__",
                    [](Session& session) -> Session& { return session; },
                    py::return_value_policy::reference_internal)
            .def("__exit__",
                 [](Session& session, py::object, py::object, py::object) {
                     py::gil_scoped_release release;
                     session.Close();
                 });
}

}  // namespace aicore_binding
}  // namespace cloudViewer
