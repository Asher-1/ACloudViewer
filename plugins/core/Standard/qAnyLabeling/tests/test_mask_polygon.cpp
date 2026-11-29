// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <vector>

#include "MaskPolygon.h"

TEST(MaskPolygon, SelectsLargestExternalContourWithoutFillingHole) {
    constexpr int width = 12, height = 10, stride = 16;
    std::vector<uint8_t> mask(stride * height);
    for (int y = 1; y < 8; ++y)
        for (int x = 1; x < 9; ++x) mask[y * stride + x] = 1;
    for (int y = 3; y < 6; ++y)
        for (int x = 3; x < 7; ++x) mask[y * stride + x] = 0;
    mask[0] = 1;
    for (int y = 0; y < 2; ++y)
        for (int x = 10; x < 12; ++x) mask[y * stride + x] = 1;
    const auto polygon = largestMaskPolygon(mask.data(), width, height, stride);
    ASSERT_EQ(polygon.size(), 4);
    EXPECT_TRUE(polygon.contains(QPointF(1, 1)));
    EXPECT_TRUE(polygon.contains(QPointF(8, 7)));
}

TEST(MaskPolygon, PreservesAllExternalContours) {
    constexpr int width = 12, height = 10, stride = 16;
    std::vector<uint8_t> mask(stride * height);
    for (int y = 1; y < 8; ++y)
        for (int x = 1; x < 9; ++x) mask[y * stride + x] = 1;
    for (int y = 3; y < 6; ++y)
        for (int x = 3; x < 7; ++x) mask[y * stride + x] = 0;
    mask[0] = 1;
    for (int y = 0; y < 2; ++y)
        for (int x = 10; x < 12; ++x) mask[y * stride + x] = 1;
    EXPECT_EQ(maskPolygons(mask.data(), width, height, stride).size(), 2);
}

TEST(MaskPolygon, RejectsInvalidMaskViews) {
    constexpr int width = 12, height = 10, stride = 16;
    std::vector<uint8_t> mask(stride * height);
    EXPECT_TRUE(largestMaskPolygon(nullptr, width, height, stride).isEmpty());
    EXPECT_TRUE(largestMaskPolygon(mask.data(), width, height, 2).isEmpty());
}

TEST(MaskPolygon, SimplifiesWithinTheFinenessFractionOfThePerimeter) {
    // A square with a 1 px bump on its top edge (closed perimeter 400.11).
    const QVector<QPointF> points{QPointF(0, 0),     QPointF(10, 1),
                                  QPointF(20, 1),    QPointF(100, 0),
                                  QPointF(100, 100), QPointF(0, 100)};
    // Upstream refine_contours: epsilon = factor * arcLength(contour, True).
    EXPECT_EQ(simplifyMaskPolygon(points, 0.0001).size(), points.size());
    EXPECT_EQ(simplifyMaskPolygon(points, 0.01),
              (QVector<QPointF>{QPointF(0, 0), QPointF(100, 0),
                                QPointF(100, 100), QPointF(0, 100)}));
    // The pixel tolerance overload keeps the bump above its tolerance.
    EXPECT_EQ(simplifyPolygon(points, 1.5).size(), 4);
    EXPECT_EQ(simplifyPolygon(points, 0.05).size(), points.size());
    // A non-positive tolerance leaves the contour untouched.
    EXPECT_EQ(simplifyMaskPolygon(points, 0.0), points);
    EXPECT_EQ(simplifyPolygon(points, -1.0), points);
}
