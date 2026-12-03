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
    EXPECT_TRUE(externalMaskContours(nullptr, width, height, stride).isEmpty());
    EXPECT_TRUE(externalMaskContours(mask.data(), width, height, 2).isEmpty());
}

TEST(MaskPolygon, ExternalContoursKeepDiagonalConnectivityAndDiscoveryOrder) {
    constexpr int width = 6, height = 5, stride = 8;
    std::vector<uint8_t> mask(stride * height);
    mask[0] = mask[stride + 1] = 255;
    mask[3 * stride + 4] = 1;
    const auto contours =
            externalMaskContours(mask.data(), width, height, stride);
    ASSERT_EQ(contours.size(), 2);
    EXPECT_EQ(contours[0], (QVector<QPointF>{QPointF(4, 3)}));
    EXPECT_EQ(contours[1], (QVector<QPointF>{QPointF(0, 0), QPointF(1, 1)}));
}

TEST(MaskPolygon, ExternalContoursExcludeAnIslandInsideAHole) {
    constexpr int width = 9, height = 9;
    std::vector<uint8_t> mask(width * height);
    for (int y = 1; y <= 7; ++y)
        for (int x = 1; x <= 7; ++x)
            if (x == 1 || x == 7 || y == 1 || y == 7) mask[y * width + x] = 1;
    mask[4 * width + 4] = 1;
    const auto contours =
            externalMaskContours(mask.data(), width, height, width);
    ASSERT_EQ(contours.size(), 1);
    EXPECT_EQ(contours[0].size(), 24);
    EXPECT_EQ(approximateMaskContour(contours[0], .001),
              (QVector<QPointF>{QPointF(1, 1), QPointF(1, 7), QPointF(7, 7),
                                QPointF(7, 1)}));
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
