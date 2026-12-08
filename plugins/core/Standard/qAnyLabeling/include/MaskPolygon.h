// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QPointF>
#include <QVector>
#include <cstddef>
#include <cstdint>

// Extracts the largest external boundary from a borrowed row-strided binary
// mask.
QVector<QPointF> largestMaskPolygon(const uint8_t* data,
                                    int width,
                                    int height,
                                    size_t rowStride);

QVector<QVector<QPointF>> maskPolygons(const uint8_t* data,
                                       int width,
                                       int height,
                                       size_t rowStride);

// OpenCV RETR_EXTERNAL / CHAIN_APPROX_NONE order and 8-connected pixel
// coordinates, including degenerate contours. OpenVision consumes the first
// contour, so this must not use maskPolygons' area ordering.
QVector<QVector<QPointF>> externalMaskContours(const uint8_t* data,
                                               int width,
                                               int height,
                                               size_t rowStride,
                                               double minimumArea = 0);
// SAM3 selects the largest unapproximated OpenCV contour before refinement.
QVector<QPointF> largestExternalMaskContour(const uint8_t* data,
                                            int width,
                                            int height,
                                            size_t rowStride);
// OpenCV approxPolyDP(closed=true), with epsilon times arcLength.
QVector<QPointF> approximateMaskContour(const QVector<QPointF>& contour,
                                        double epsilonFactor);

// X-AnyLabeling SAM2 post_process: all external contours surviving the
// configured approximation and 20%-of-mean area filter, in source order.
// Polygon closure is implicit, as in upstream Shape.add_point.
QVector<QVector<QPointF>> refinedMaskPolygons(const uint8_t* data,
                                              int width,
                                              int height,
                                              size_t rowStride,
                                              double epsilonFactor);

// X-AnyLabeling masks2segments: approximate external contours in discovery
// order, discard areas <= 20% of the mean when multiple contours exist,
// then return the first surviving contour, closed by repeating its origin.
QVector<QPointF> refinedMaskPolygon(const uint8_t* data,
                                    int width,
                                    int height,
                                    size_t rowStride,
                                    double epsilonFactor);

// Douglas-Peucker simplification with a tolerance in pixels.
QVector<QPointF> simplifyPolygon(const QVector<QPointF>& points,
                                 double epsilon);

// Upstream refine_contours: the tolerance is `epsilonFactor` times the closed
// contour perimeter (the "mask fineness" slider, default 0.001).
QVector<QPointF> simplifyMaskPolygon(const QVector<QPointF>& points,
                                     double epsilonFactor);
