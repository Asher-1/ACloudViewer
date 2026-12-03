// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "aicore/vision_language_capi.h"
#include "common/image_utils.hpp"

namespace aicore {
namespace florence2 {

// Internal numeric observations use the source model's [tokens, channels]
// contiguous order. They never cross the public C ABI.
using Observations = std::map<std::string, std::vector<float>>;

struct Region {
    uint32_t geometry;
    uint32_t group;
    std::string label;
    std::vector<aicore_vision_language_point> points;
};

struct Prediction {
    std::string text;
    std::vector<Region> regions;
};

class Session {
public:
    Session(const std::string& path, const std::string& device, int threads);
    ~Session();
    std::vector<int32_t> tokenize(const std::string& prompt) const;
    std::string decode(const std::vector<int32_t>& tokens) const;
    std::string prompt(const std::string& task, const std::string& input) const;
    std::vector<float> prepare_image(const img::Image& image) const;
    Prediction postprocess(const std::string& text,
                           const std::string& task,
                           int width,
                           int height) const;
    std::vector<float> encode_image(const std::vector<float>& pixels,
                                    Observations* observations = nullptr);
    std::vector<float> encode_text(const std::vector<float>& image_features,
                                   const std::vector<int32_t>& tokens,
                                   Observations* observations = nullptr);
    std::vector<float> decoder_logits(const std::vector<float>& encoded,
                                      const std::vector<int32_t>& tokens,
                                      Observations* observations = nullptr);
    std::vector<int32_t> generate(const std::vector<float>& encoded,
                                  int max_new_tokens,
                                  int beams,
                                  Observations* observations = nullptr);
    const std::string& device() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace florence2
}  // namespace aicore
