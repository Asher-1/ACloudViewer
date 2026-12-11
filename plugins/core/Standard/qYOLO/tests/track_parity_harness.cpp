// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Track-parity harness: consumes the SAME per-frame detection rows the
// official Python runtime was fed (stdin, one line per frame) and emits the
// tracked rows so the checker can diff field-by-field against the official
// tracker output. Not a ctest — driven by tests/track_parity_check.py.
//
// stdin frame line: <frame> <n>  then n groups of <cx cy w h score cls idx>
// stdin tracker line before the first frame: TRACK <type>
// stdout frame line: F<frame> [x1,y1,w,h,id,score,cls,idx] ...
// TRACK_CONFIG "path.yaml" loads the existing flat tracker configuration.
// OBB <frame> <n> then n groups of <cx cy w h angle score cls idx>.
// OBB_RGB <frame> <n> <width> <height> "path.rgb" adds exact RGB8 pixels.
// OBB output: F<frame> [cx,cy,w,h,angle,id,score,cls,idx] ...

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "ObjectTracking.h"

using namespace cloudViewer::tracking;

int main() {
    TrackConfig cfg;
    std::unique_ptr<Tracker> tracker;
    while (std::cin.peek() != EOF) {
        std::string tag;
        if (!(std::cin >> tag)) break;
        if (tag == "TRACK" || tag == "TRACK_CONFIG") {
            std::string type;
            if (!(std::cin >> std::quoted(type))) return 2;
            tracker.reset();
            cfg = TrackConfig();
            if (!(tag == "TRACK" ? default_tracker_config(type, cfg)
                                 : load_tracker_config_yaml(type, cfg))) {
                std::fprintf(stderr, "invalid tracker configuration %s\n",
                             type.c_str());
                return 2;
            }
            tracker = create_tracker(cfg);
            if (tracker == nullptr) {
                std::fprintf(stderr, "tracker creation failed for %s\n",
                             type.c_str());
                return 2;
            }
            continue;
        }
        const bool obb = tag == "OBB" || tag == "OBB_RGB";
        if ((tag != "F" && !obb) || !tracker) {
            std::fprintf(stderr, "unexpected token %s\n", tag.c_str());
            return 2;
        }
        int frame = 0, n = 0;
        if (!(std::cin >> frame >> n) || frame < 0 || n < 0) return 2;
        FrameInput in;
        RgbFrame image;
        std::vector<std::uint8_t> pixels;
        if (tag == "OBB_RGB") {
            std::string path;
            if (!(std::cin >> image.w >> image.h >> std::quoted(path)) ||
                image.w < 1 || image.h < 1 || image.w > 16384 ||
                image.h > 16384) {
                return 2;
            }
            const size_t bytes = size_t(image.w) * size_t(image.h) * 3;
            if (bytes > 256 * 1024 * 1024) return 2;
            pixels.resize(bytes);
            std::ifstream input(std::filesystem::u8path(path),
                                std::ios::binary);
            if (!input.read(reinterpret_cast<char*>(pixels.data()), bytes) ||
                input.peek() != std::char_traits<char>::eof()) {
                std::fprintf(stderr, "invalid RGB8 frame %s\n", path.c_str());
                return 2;
            }
            image.rgb = pixels.data();
            in.frame = &image;
        }
        for (int k = 0; k < n; ++k) {
            TrackDet d;
            if (!(std::cin >> d.cx >> d.cy >> d.w >> d.h) ||
                (obb && !(std::cin >> d.angle)) ||
                !(std::cin >> d.score >> d.class_id >> d.idx) ||
                !std::isfinite(d.cx) || !std::isfinite(d.cy) ||
                !std::isfinite(d.w) || !std::isfinite(d.h) ||
                !std::isfinite(d.score) || d.w <= 0 || d.h <= 0 ||
                d.score < 0 || d.score > 1 || d.class_id < 0 || d.idx < 0 ||
                (obb && !d.angled())) {
                std::fprintf(stderr, "invalid detection in frame %d\n", frame);
                return 2;
            }
            in.dets.push_back(d);
        }
        std::printf("F%d", frame);
        for (const TrackedBox& t : tracker->update(in)) {
            const TrackDet& d = t.det;
            if (obb) {
                std::printf(" [%.9g,%.9g,%.9g,%.9g,%.9g,%d,%.9g,%d,%d]", d.cx,
                            d.cy, d.w, d.h, d.angle, t.track_id, d.score,
                            d.class_id, d.idx);
                continue;
            }
            const float x1 = d.cx - d.w / 2, y1 = d.cy - d.h / 2;
            std::printf(" [%.4f,%.4f,%.4f,%.4f,%d,%.4f,%d,%d]", x1, y1, d.w,
                        d.h, t.track_id, d.score, d.class_id, d.idx);
        }
        std::printf("\n");
        std::fflush(stdout);
    }
    return 0;
}
