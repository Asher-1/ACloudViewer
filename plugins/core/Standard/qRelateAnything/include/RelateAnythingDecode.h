// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once
// Qt-light decision logic shared by every RelateAnything front end (the
// standalone qRelateAnything worker and the qAnyLabeling workspace), so both
// pick objects and edges identically. It mirrors the official
// RelateAnything-GGML deploy/render_video.py and demo_webcam.py: class-agnostic
// dedupe, near-full-frame removal, score calibration, per-stream floors,
// one edge per (object, predicate) and per (subject, object, leading word).
#include <QSize>
#include <QString>
#include <stdexcept>
#include <utility>
#include <vector>

#include "aicore/relation_capi.h"

namespace RelateDecode {

struct Candidate {
    float box[4];
    float score;
    QString name;
    int source;
};

// Adapt Qt object labels to the native detector selection shared with Python.
inline std::vector<Candidate> keepBest(std::vector<Candidate> found,
                                       int maxBoxes,
                                       const QSize& image,
                                       float maxFraction,
                                       float dedupeIou) {
    std::vector<float> boxes, scores;
    for (const auto& c : found) {
        boxes.insert(boxes.end(), c.box, c.box + 4);
        scores.push_back(c.score);
    }
    std::vector<uint32_t> indices(found.size());
    size_t count = 0;
    if (aicore_relation_select_objects(boxes.data(), scores.data(),
                                       found.size(), maxBoxes, image.width(),
                                       image.height(), maxFraction, dedupeIou,
                                       indices.data(), indices.size(), &count))
        throw std::runtime_error("Invalid detector objects");
    std::vector<Candidate> kept;
    for (size_t i = 0; i < count; ++i)
        kept.push_back(std::move(found[indices[i]]));
    return kept;
}

using PickedEdge = aicore_relation_picked_edge;

struct Params {
    float relationThreshold = .45f;  // interaction floor
    float spatialThreshold = .42f;   // spatial floor
    bool boxScoreWeight = true;      // rank by score * conf(sub) * conf(obj)
    int birthTopk = 24;              // hypothesis pool of the decomposed path
    int maxRelations = 8;
    int maxSpatial = 3;
};

// The native owner is shared with Python; keep only the Qt settings adapter.
inline std::vector<PickedEdge> pickEdges(const aicore_relation_result& r,
                                         const Params& s,
                                         bool decomposed,
                                         float calibrationA,
                                         float calibrationB,
                                         const std::vector<float>& confs) {
    auto options = aicore_relation_default_decode_options();
    options.relation_threshold = s.relationThreshold;
    options.spatial_threshold = s.spatialThreshold;
    options.box_score_weight = s.boxScoreWeight;
    options.birth_topk = s.birthTopk;
    options.max_relations = s.maxRelations;
    options.max_spatial = s.maxSpatial;
    size_t count = 0;
    if (aicore_relation_pick_edges(&r, &options, decomposed, calibrationA,
                                   calibrationB, confs.data(), confs.size(),
                                   nullptr, 0, &count))
        throw std::runtime_error("Invalid relation decode inputs");
    std::vector<PickedEdge> picked(count);
    if (count &&
        aicore_relation_pick_edges(&r, &options, decomposed, calibrationA,
                                   calibrationB, confs.data(), confs.size(),
                                   picked.data(), count, &count))
        throw std::runtime_error("Relation decode failed");
    return picked;
}

}  // namespace RelateDecode
