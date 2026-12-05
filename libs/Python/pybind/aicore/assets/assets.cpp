// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/assets/assets.h"

#include "cloudViewer/aicore/assets/Assets.h"
#include "cloudViewer/data/AICoreAssetData.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_assets_Assets(pybind11::module& ai, pybind11::module& m) {
    py::class_<aicore::Asset>(ai, "Asset")
            .def_readonly("task", &aicore::Asset::task)
            .def_readonly("id", &aicore::Asset::id)
            .def_readonly("relative_path", &aicore::Asset::relative_path)
            .def_readonly("url", &aicore::Asset::download_url)
            .def_readonly("sha256", &aicore::Asset::sha256)
            .def_readonly("size_bytes", &aicore::Asset::size_bytes);

    ai.def(
            "model_catalog",
            [](const std::string& task) {
                py::list result;
                for (const aicore::Asset& asset :
                     aicore::GetModelCatalog(task)) {
                    py::dict item;
                    item["task"] = asset.task;
                    item["id"] = asset.id;
                    item["relative_path"] = asset.relative_path;
                    item["url"] = asset.download_url;
                    item["sha256"] = asset.sha256;
                    item["size_bytes"] = asset.size_bytes;
                    item["downloadable"] = asset.sha256.size() == 64 &&
                                           !asset.download_url.empty();
                    result.append(std::move(item));
                }
                return result;
            },
            "task"_a = "",
            "Return copied model metadata from the native AICore catalog.");

    ai.def(
            "example_catalog",
            [] {
                return py::module::import("json").attr("loads")(
                        aicore::GetExampleCatalogJson());
            },
            "Return native recipes without preparing any assets.");

    ai.def("prepare_model", &aicore::PrepareModel, "asset_id"_a,
           "data_root"_a = "", py::call_guard<py::gil_scoped_release>(),
           "Download and verify one explicitly selected model into the shared "
           "cache.");

    ai.def("prepare_task_models", &aicore::PrepareTaskModels, "task"_a,
           "data_root"_a = "", py::call_guard<py::gil_scoped_release>(),
           "Download and verify all catalog entries owned by one task.");

    auto sample_catalog = [](const std::string& task) {
        py::list result;
        for (const auto& sample : data::GetAICoreSamples(task)) {
            py::dict item;
            item["id"] = sample.id;
            item["tasks"] = sample.tasks;
            item["relative_paths"] = sample.relative_paths;
            result.append(std::move(item));
        }
        return result;
    };

    ai.def("sample_catalog", sample_catalog, "task"_a = "",
           "Return copied sample IDs, owning tasks and consumed relative "
           "paths. An empty task selects all registered samples. Enumeration "
           "does not create cache directories or download files.");

    ai.def("prepare_sample", &data::PrepareAICoreSample, "asset_id"_a,
           "data_root"_a = "",
           "Prepare one registered sample asset and return its verified "
           "local file paths. Uses the native download, integrity, lock and "
           "extraction service; an empty data_root uses the shared default.",
           py::call_guard<py::gil_scoped_release>());

    auto data_module = m.attr("data").cast<py::module>();

    data_module.def("aicore_samples", sample_catalog, "task"_a = "",
                    "List the native AICore sample records without downloads; "
                    "equivalent to aicore.sample_catalog(task).");

    data_module.def("prepare_aicore_sample", &data::PrepareAICoreSample,
                    "asset_id"_a, "data_root"_a = "",
                    "Prepare a verified native AICore sample and return its "
                    "local paths; equivalent to aicore.prepare_sample().",
                    py::call_guard<py::gil_scoped_release>());

    py::module data = m.attr("data").cast<py::module>();

    data.def("aicore_model_catalog", &data::GetAICoreModels, "task"_a = "",
             "Return AICore model records through the CloudViewer data "
             "adapter.");

    data.def("prepare_aicore_models", &data::PrepareAICoreModels, "task"_a,
             "data_root"_a = "", py::call_guard<py::gil_scoped_release>(),
             "Prepare all registered AICore models for one task.");
}

}  // namespace cloudViewer
