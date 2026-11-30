// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Asset-free contract of the WeVisOne-VL answer parser: every parsed item
// carries the "<ref>" label of its block and its box/point kind. Real-model
// parity of the same grammar is gated by test_wevisone_probe.

#include <gtest/gtest.h>

#include "tasks/wevisone/wevisone_result_parser.h"

namespace wwv {
namespace {

ParsedAnswer parse(const std::string& answer,
                   int32_t w = 1000,
                   int32_t h = 500) {
    return parse_answer(answer + "<|im_end|>", w, h);
}

// Coordinate grammar: <n> tokens in the 0..1000 grid.
TEST(WevisoneResultParser, BoxCarriesPrecedingRefLabel) {
    const ParsedAnswer p =
            parse("<ref>cat</ref><box><100><200><300><400></box>");
    ASSERT_EQ(p.boxes_px.size(), 1u);
    const ResultBox& b = p.boxes_px[0];
    EXPECT_FLOAT_EQ(b.x1, 100.f);
    EXPECT_FLOAT_EQ(b.y1, 100.f);
    EXPECT_FLOAT_EQ(b.x2, 300.f);
    EXPECT_FLOAT_EQ(b.y2, 200.f);
    EXPECT_EQ(b.label, "cat");
    EXPECT_FALSE(b.point);
    ASSERT_EQ(p.has_obj.size(), 1u);
    EXPECT_FALSE(p.has_obj[0]);
}

TEST(WevisoneResultParser, MultiBoxBlockSharesLabelAndTracksObj) {
    const ParsedAnswer p = parse(
            "<ref>dog</ref><box><0><0><10><10><OBJ><20><20><30><30></box>");
    ASSERT_EQ(p.boxes_px.size(), 2u);
    EXPECT_EQ(p.boxes_px[0].label, "dog");
    EXPECT_EQ(p.boxes_px[1].label, "dog");
    EXPECT_FALSE(p.boxes_px[0].point);
    ASSERT_EQ(p.has_obj.size(), 2u);
    EXPECT_TRUE(p.has_obj[0]);
    EXPECT_FALSE(p.has_obj[1]);
}

TEST(WevisoneResultParser, PointItemIsFlaggedAndLabelled) {
    const ParsedAnswer p = parse("<ref>cup</ref><point><500><500></point>");
    ASSERT_EQ(p.boxes_px.size(), 1u);
    const ResultBox& pt = p.boxes_px[0];
    EXPECT_TRUE(pt.point);
    EXPECT_EQ(pt.label, "cup");
    EXPECT_FLOAT_EQ(pt.x1, 500.f);
    EXPECT_FLOAT_EQ(pt.y1, 250.f);
    EXPECT_FLOAT_EQ(pt.x2, pt.x1);
    EXPECT_FLOAT_EQ(pt.y2, pt.y1);
}

TEST(WevisoneResultParser, LabelToleratesWhitespaceOnlyGap) {
    const ParsedAnswer p =
            parse("<ref> car </ref>\n <box><0><0><10><10></box>");
    ASSERT_EQ(p.boxes_px.size(), 1u);
    EXPECT_EQ(p.boxes_px[0].label, "car");
}

TEST(WevisoneResultParser, BoxWithoutAdjacentRefHasNoLabel) {
    // A <ref> separated from its block by other text labels nothing, a second
    // block does not inherit the previous label, and a stray </ref> is not a
    // label.
    const ParsedAnswer p =
            parse("<ref>a</ref> text <box><0><0><10><10></box>"
                  "<ref>b</ref><box><20><20><30><30></box>"
                  "<box><40><40><50><50></box>"
                  "</ref><box><60><60><70><70></box>");
    ASSERT_EQ(p.boxes_px.size(), 4u);
    EXPECT_EQ(p.boxes_px[0].label, "");
    EXPECT_EQ(p.boxes_px[1].label, "b");
    EXPECT_EQ(p.boxes_px[2].label, "");
    EXPECT_EQ(p.boxes_px[3].label, "");
}

TEST(WevisoneResultParser, RejectedBoxStaysRejected) {
    // Degenerate coordinates are still dropped; the label must not rescue them.
    const ParsedAnswer p =
            parse("<ref>cat</ref><box><300><200><100><400></box>");
    EXPECT_TRUE(p.boxes_px.empty());
    EXPECT_TRUE(p.has_obj.empty());
}

}  // namespace
}  // namespace wwv
