// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace aicore {
namespace grounding {

using Observations = std::map<std::string, std::vector<float>>;

struct Feature {
    int width, height, channels;
    std::vector<float> values;
};

struct Prediction {
    std::vector<float> boxes;
    std::vector<float> logits;
    int token_count = 0;
    std::vector<int32_t> tokens;
};

class Session {
public:
    Session(const std::string& path, const std::string& device, int threads);
    ~Session();
    std::vector<int32_t> tokenize(
            const std::string& caption,
            std::vector<int32_t>* word_ids = nullptr) const;
    std::string decode(const std::vector<int32_t>& tokens) const;
    bool openvision() const;
    const std::string& family() const;
    std::vector<float> encode_text(const std::vector<int32_t>& tokens,
                                   Observations* observations = nullptr);
    std::vector<Feature> encode_image(const std::vector<float>& pixels,
                                      int width,
                                      int height,
                                      Observations* observations = nullptr);
    Prediction detect(const std::vector<float>& pixels,
                      int width,
                      int height,
                      const std::vector<int32_t>& tokens,
                      Observations* observations = nullptr,
                      const std::vector<std::array<float, 4>>& exemplars = {},
                      bool fine_proposals = false);
    const std::string& device() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace grounding
}  // namespace aicore
