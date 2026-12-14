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
                     const std::string&, uint32_t, uint32_t, int, int>(),
            "model_path"_a, "device"_a = "auto", "threads"_a = 0,
            "mmproj_path"_a = "", "context_tokens"_a = 0, "batch_tokens"_a = 0,
            "flash_attn"_a = -1, "image_max_tokens"_a = 0,
            "Load local language weights and optional image projector. "
            "Zero context/batch/image token limits and flash_attn=-1 retain "
            "native "
            "defaults. No downloads.",
            py::call_guard<py::gil_scoped_release>());

    llm.def(
            "generate",
            [](aicore::LlmSession& session,
               const std::vector<std::pair<std::string, std::string>>& messages,
               const std::vector<py::array>& images, uint32_t max_tokens,
               float temperature, float top_p, uint32_t seed,
               const std::vector<std::string>& stops, py::object callback) {
                std::vector<BorrowedImage> owners;
                std::vector<aicore_image_view> views;
                owners.reserve(images.size());
                for (const auto& image : images) owners.emplace_back(image);
                for (const auto& owner : owners) views.push_back(owner.view());
                std::function<bool(const std::string&)> stream;
                if (!callback.is_none()) {
                    if (!PyCallable_Check(callback.ptr()))
                        throw py::type_error(
                                "stream_callback must be callable");
                    stream = [&callback](const std::string& chunk) {
                        py::gil_scoped_acquire acquire;
                        py::object value = callback(chunk);
                        return value.is_none() || value.cast<bool>();
                    };
                }
                py::gil_scoped_release release;
                return session.Generate(messages, views, max_tokens,
                                        temperature, top_p, seed, stops,
                                        stream);
            },
            "messages"_a, "images"_a = std::vector<py::array>{},
            "max_tokens"_a = 512, "temperature"_a = 0, "top_p"_a = 0.95f,
            "seed"_a = 0, "stop_sequences"_a = std::vector<std::string>{},
            "stream_callback"_a = py::none(),
            "Generate from a sequence of (role,content) message pairs. "
            "Optional uint8 images require compatible projector weights. "
            "Pass the desired conversation explicitly; temperature=0 selects "
            "greedy generation. Return an owned TextResult with text, token "
            "IDs/counts, finish reason and prefill/decode timings. "
            "stream_callback "
            "receives each text chunk with the GIL held; None/True continues "
            "and False stops. Callback exceptions propagate to the caller.");

    llm.def_property_readonly("device", [](const aicore::LlmSession& s) {
        py::gil_scoped_release release;
        return s.GetDevice();
    });
    llm.def_property_readonly("supports_vision",
                              [](const aicore::LlmSession& s) {
                                  py::gil_scoped_release release;
                                  return s.SupportsVision();
                              });
    llm.def_static("media_marker", &aicore::LlmSession::MediaMarker,
                   "Return the native image media marker used in prompts.");
    llm.def("cancel", &aicore::LlmSession::Cancel,
            "Request cancellation from another thread without waiting for "
            "generation.",
            py::call_guard<py::gil_scoped_release>());
    bindSessionLifetime(llm);
}

}  // namespace cloudViewer
