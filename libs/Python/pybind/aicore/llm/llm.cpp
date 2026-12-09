// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/llm/llm.h"

#include "cloudViewer/aicore/llm/Llm.h"
#include "pybind/aicore/common/utils.h"

namespace cloudViewer {
namespace py = pybind11;
using namespace py::literals;
using namespace aicore_binding;

void pybind_aicore_llm_Llm(pybind11::module& ai) {
    py::class_<aicore::TextResult>(ai, "TextResult")
            .def_readonly("text", &aicore::TextResult::text)
            .def_readonly("finish_reason", &aicore::TextResult::finish_reason)
            .def_readonly("prompt_tokens", &aicore::TextResult::prompt_tokens)
            .def_readonly("generated_tokens",
                          &aicore::TextResult::generated_tokens)
            .def_property_readonly("token_ids",
                                   [](const aicore::TextResult& r) {
                                       return ScalarList<int32_t>(r.token_ids);
                                   })
            .def_readonly("prefill_ms", &aicore::TextResult::prefill_ms)
            .def_readonly("decode_ms", &aicore::TextResult::decode_ms)
            .def_readonly("timings", &aicore::TextResult::timings);

    auto llm = py::class_<aicore::LlmSession>(
            ai, "LlmSession",
            "Reusable local language or vision-language model session.");

    llm.def(py::init<const std::string&, const std::string&, int,
                     const std::string&, uint32_t>(),
            "model_path"_a, "device"_a = "auto", "threads"_a = 0,
            "mmproj_path"_a = "", "context_tokens"_a = 0,
            "Load local language weights and optional image projector. "
            "context_tokens=0 retains the native model default. No downloads.",
            py::call_guard<py::gil_scoped_release>());

    llm.def(
            "generate",
            [](aicore::LlmSession& session,
               const std::vector<std::pair<std::string, std::string>>& messages,
               const std::vector<py::array>& images, uint32_t max_tokens,
               float temperature, float top_p, uint32_t seed,
               const std::vector<std::string>& stops) {
                std::vector<BorrowedImage> owners;
                std::vector<aicore_image_view> views;
                owners.reserve(images.size());
                for (const auto& image : images) owners.emplace_back(image);
                for (const auto& owner : owners) views.push_back(owner.view());
                py::gil_scoped_release release;
                return session.Generate(messages, views, max_tokens,
                                        temperature, top_p, seed, stops);
            },
            "messages"_a, "images"_a = std::vector<py::array>{},
            "max_tokens"_a = 512, "temperature"_a = 0, "top_p"_a = 0.95f,
            "seed"_a = 0, "stop_sequences"_a = std::vector<std::string>{},
            "Generate from a sequence of (role,content) message pairs. "
            "Optional uint8 images require compatible projector weights. "
            "Pass the desired conversation explicitly; temperature=0 selects "
            "greedy generation. Return an owned TextResult with text, token "
            "IDs/counts, finish reason and prefill/decode timings.");

    bindSessionLifetime(llm);
}

}  // namespace cloudViewer
