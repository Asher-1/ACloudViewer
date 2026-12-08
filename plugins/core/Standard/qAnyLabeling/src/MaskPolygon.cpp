// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "MaskPolygon.h"

#include <QHash>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {
quint64 vertex(int x, int y) {
    return (quint64(quint32(y)) << 32) | quint32(x);
}

QPointF point(quint64 value) {
    return QPointF(quint32(value), quint32(value >> 32));
}

int direction(quint64 from, quint64 to) {
    const QPointF a = point(from), b = point(to);
    if (b.x() > a.x()) return 0;
    if (b.y() > a.y()) return 1;
    if (b.x() < a.x()) return 2;
    return 3;
}

double signedArea(const QVector<QPointF>& polygon) {
    double twiceArea = 0;
    for (int i = 0; i < polygon.size(); ++i) {
        const QPointF& a = polygon[i];
        const QPointF& b = polygon[(i + 1) % polygon.size()];
        twiceArea += a.x() * b.y() - b.x() * a.y();
    }
    return twiceArea / 2.0;
}

double dot(const QPointF& a, const QPointF& b) {
    return a.x() * b.x() + a.y() * b.y();
}

double pointSegmentDistanceSquared(const QPointF& point,
                                   const QPointF& first,
                                   const QPointF& last) {
    const QPointF segment = last - first;
    const double lengthSquared = dot(segment, segment);
    if (lengthSquared <= std::numeric_limits<double>::epsilon())
        return dot(point - first, point - first);
    const double t =
            std::clamp(dot(point - first, segment) / lengthSquared, 0.0, 1.0);
    const QPointF projection = first + t * segment;
    return dot(point - projection, point - projection);
}

void simplifyRdp(const QVector<QPointF>& points,
                 int first,
                 int last,
                 double epsilonSquared,
                 QVector<bool>& keep) {
    if (last <= first + 1) return;
    double maximum = epsilonSquared;
    int split = -1;
    for (int index = first + 1; index < last; ++index) {
        const double distance = pointSegmentDistanceSquared(
                points[index], points[first], points[last]);
        if (distance > maximum) {
            maximum = distance;
            split = index;
        }
    }
    if (split < 0) return;
    keep[split] = true;
    simplifyRdp(points, first, split, epsilonSquared, keep);
    simplifyRdp(points, split, last, epsilonSquared, keep);
}
}  // namespace

QVector<QVector<QPointF>> externalMaskContours(const uint8_t* data,
                                               int width,
                                               int height,
                                               size_t rowStride,
                                               double minimumArea) {
    if (!data || width <= 0 || height <= 0 || rowStride < size_t(width))
        return {};
    const size_t step = size_t(width) + 2, rows = size_t(height) + 2;
    if (step > std::numeric_limits<size_t>::max() / rows) return {};
    std::vector<uint8_t> pixels(step * rows), visited(step * rows);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            pixels[(size_t(y) + 1) * step + x + 1] =
                    data[size_t(y) * rowStride + x] != 0;
    const int dx[] = {1, 1, 0, -1, -1, -1, 0, 1};
    const int dy[] = {0, -1, -1, -1, 0, 1, 1, 1};
    const auto neighbor = [=](size_t index, int direction) {
        return size_t(ptrdiff_t(index) + dx[direction & 7] +
                      ptrdiff_t(dy[direction & 7]) * ptrdiff_t(step));
    };
    // The exterior background is 4-connected, complementary to 8-connected
    // foreground. This excludes both holes and islands nested inside holes.
    std::vector<size_t> queue{0};
    visited[0] = 1;
    for (size_t i = 0; i < queue.size(); ++i) {
        const size_t index = queue[i], x = index % step, y = index / step;
        for (int direction : {0, 2, 4, 6}) {
            if ((direction == 0 && x + 1 == step) ||
                (direction == 2 && y == 0) || (direction == 4 && x == 0) ||
                (direction == 6 && y + 1 == rows))
                continue;
            const size_t next = neighbor(index, direction);
            if (!pixels[next] && !visited[next]) {
                visited[next] = 1;
                queue.push_back(next);
            }
        }
    }
    QVector<QVector<QPointF>> contours;
    for (int y = 1; y <= height; ++y)
        for (int x = 1; x <= width; ++x) {
            const size_t origin = size_t(y) * step + x;
            if (!pixels[origin] || visited[origin]) continue;
            const bool external = visited[origin - 1] == 1;
            queue.assign(1, origin);
            visited[origin] = 2;
            for (size_t i = 0; i < queue.size(); ++i)
                for (int direction = 0; direction < 8; ++direction) {
                    const size_t next = neighbor(queue[i], direction);
                    if (pixels[next] && !visited[next]) {
                        visited[next] = 2;
                        queue.push_back(next);
                    }
                }
            if (!external) continue;
            QVector<QPointF> contour;
            int direction = 4;
            size_t first;
            do {
                direction = (direction - 1) & 7;
                first = neighbor(origin, direction);
            } while (!pixels[first] && direction != 4);
            if (direction == 4) {
                contour.append(QPointF(x - 1, y - 1));
            } else {
                size_t current = origin;
                for (;;) {
                    size_t next;
                    do {
                        ++direction;
                        next = neighbor(current, direction);
                    } while (!pixels[next]);
                    direction &= 7;
                    contour.append(
                            QPointF(current % step - 1, current / step - 1));
                    if (next == origin && current == first) break;
                    current = next;
                    direction = (direction + 4) & 7;
                }
            }
            contours.append(contour);
        }
    std::reverse(contours.begin(), contours.end());
    contours.erase(std::remove_if(contours.begin(), contours.end(),
                                  [minimumArea](const auto& contour) {
                                      return std::abs(signedArea(contour)) <
                                             minimumArea;
                                  }),
                   contours.end());
    return contours;
}

QVector<QPointF> largestExternalMaskContour(const uint8_t* data,
                                            int width,
                                            int height,
                                            size_t rowStride) {
    const auto contours = externalMaskContours(data, width, height, rowStride);
    const auto largest = std::max_element(contours.cbegin(), contours.cend(),
                                          [](const auto& a, const auto& b) {
                                              return std::abs(signedArea(a)) <
                                                     std::abs(signedArea(b));
                                          });
    return largest == contours.cend() ? QVector<QPointF>{} : *largest;
}

QVector<QPointF> approximateMaskContour(const QVector<QPointF>& contour,
                                        double epsilonFactor) {
    const int count = contour.size();
    if (count == 0) return {};
    double perimeter = 0;
    for (int i = 0; i < count; ++i) {
        const QPointF edge = contour[i] - contour[(i + count - 1) % count];
        const float dx = float(edge.x()), dy = float(edge.y());
        perimeter += std::sqrt(dx * dx + dy * dy);
    }
    const double epsilon = std::pow(epsilonFactor * perimeter, 2);
    struct Slice {
        int first, last;
    } slice{}, right{};
    QVector<Slice> stack;
    QVector<QPointF> output;
    QPointF start, point;
    int position = 0;
    bool small = false;
    auto read = [&](const QVector<QPointF>& source, int size) {
        const QPointF result = source[position];
        position = (position + 1) % size;
        return result;
    };
    // OpenCV's three farthest-point iterations determine the cyclic start.
    for (int iteration = 0; iteration < 3; ++iteration) {
        position = (position + right.first) % count;
        start = read(contour, count);
        double maximum = 0;
        for (int j = 1; j < count; ++j) {
            const QPointF edge = read(contour, count) - start;
            const double distance = dot(edge, edge);
            if (distance > maximum) {
                maximum = distance;
                right.first = j;
            }
        }
        small = maximum <= epsilon;
    }
    if (small) {
        output.append(start);
    } else {
        right.last = slice.first = position % count;
        slice.last = right.first = (right.first + slice.first) % count;
        stack.append(right);
        stack.append(slice);
    }
    while (!stack.isEmpty()) {
        slice = stack.takeLast();
        const QPointF end = contour[slice.last];
        position = slice.first;
        start = read(contour, count);
        double maximum = 0;
        const QPointF edge = end - start;
        while (position != slice.last) {
            point = read(contour, count);
            const QPointF delta = point - start;
            const double distance =
                    std::abs(delta.y() * edge.x() - delta.x() * edge.y());
            if (distance > maximum) {
                maximum = distance;
                right.first = (position + count - 1) % count;
            }
        }
        if (maximum * maximum <= epsilon * dot(edge, edge)) {
            output.append(start);
        } else {
            right.last = slice.last;
            slice.last = right.first;
            stack.append(right);
            stack.append(slice);
        }
    }
    const int original = output.size();
    int remaining = original;
    position = original - 1;
    start = read(output, original);
    int write = position;
    point = read(output, original);
    for (int i = 0; i < original && remaining > 2; ++i) {
        const QPointF end = read(output, original);
        const QPointF edge = end - start, a = point - start, b = end - point;
        const double distance = std::abs(a.x() * edge.y() - a.y() * edge.x());
        if (distance * distance <= 0.5 * epsilon * dot(edge, edge) &&
            edge.x() != 0 && edge.y() != 0 && dot(a, b) >= 0) {
            --remaining;
            output[write] = start = end;
            write = (write + 1) % original;
            point = read(output, original);
            ++i;
            continue;
        }
        output[write] = start = point;
        write = (write + 1) % original;
        point = end;
    }
    output.resize(remaining);
    return output;
}

QVector<QPointF> simplifyPolygon(const QVector<QPointF>& points,
                                 double epsilon) {
    if (points.size() < 4 || epsilon <= 0.0) return points;
    QVector<bool> keep(points.size(), false);
    keep.front() = true;
    keep.back() = true;
    simplifyRdp(points, 0, points.size() - 1, epsilon * epsilon, keep);
    QVector<QPointF> simplified;
    simplified.reserve(points.size());
    for (int index = 0; index < points.size(); ++index)
        if (keep[index]) simplified.append(points[index]);
    return simplified.size() >= 3 ? simplified : points;
}

QVector<QPointF> simplifyMaskPolygon(const QVector<QPointF>& points,
                                     double epsilonFactor) {
    if (points.size() < 4 || epsilonFactor <= 0.0) return points;
    double perimeter = 0.0;
    for (int index = 0; index < points.size(); ++index) {
        const QPointF edge =
                points[(index + 1) % points.size()] - points[index];
        perimeter += std::sqrt(dot(edge, edge));
    }
    return simplifyPolygon(points, epsilonFactor * perimeter);
}

QVector<QVector<QPointF>> maskPolygons(const uint8_t* data,
                                       int width,
                                       int height,
                                       size_t rowStride) {
    if (!data || width <= 0 || height <= 0 || rowStride < size_t(width))
        return {};
    const auto filled = [=](int x, int y) {
        return x >= 0 && y >= 0 && x < width && y < height &&
               data[size_t(y) * rowStride + size_t(x)] != 0;
    };
    QHash<quint64, QVector<quint64>> edges;
    int edgeCount = 0;
    const auto addEdge = [&edges, &edgeCount](int x1, int y1, int x2, int y2) {
        edges[vertex(x1, y1)].append(vertex(x2, y2));
        ++edgeCount;
    };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (!filled(x, y)) continue;
            if (!filled(x, y - 1)) addEdge(x, y, x + 1, y);
            if (!filled(x + 1, y)) addEdge(x + 1, y, x + 1, y + 1);
            if (!filled(x, y + 1)) addEdge(x + 1, y + 1, x, y + 1);
            if (!filled(x - 1, y)) addEdge(x, y + 1, x, y);
        }
    }

    struct Contour {
        double area;
        QVector<QPointF> points;
    };
    QVector<Contour> contours;
    while (!edges.isEmpty()) {
        const quint64 start = edges.constBegin().key();
        quint64 current = start;
        int incoming = -1;
        QVector<QPointF> loop;
        const int maxSteps = edgeCount;
        bool closed = false;
        for (int step = 0; step < maxSteps; ++step) {
            auto it = edges.find(current);
            if (it == edges.end()) break;
            loop.append(point(current));
            int chosen = 0;
            if (incoming >= 0 && it.value().size() > 1) {
                // A right turn keeps diagonal contacts on separate external
                // loops.
                int bestPriority = 4;
                for (int i = 0; i < it.value().size(); ++i) {
                    const int turn =
                            (direction(current, it.value()[i]) - incoming + 4) %
                            4;
                    const int priority = turn == 1   ? 0
                                         : turn == 0 ? 1
                                         : turn == 3 ? 2
                                                     : 3;
                    if (priority < bestPriority) {
                        bestPriority = priority;
                        chosen = i;
                    }
                }
            }
            const quint64 next = it.value().takeAt(chosen);
            if (it.value().isEmpty()) edges.erase(it);
            --edgeCount;
            incoming = direction(current, next);
            current = next;
            if (current == start) {
                closed = true;
                break;
            }
        }
        if (!closed || loop.size() < 3) continue;
        QVector<QPointF> corners;
        corners.reserve(loop.size());
        for (int i = 0; i < loop.size(); ++i) {
            const QPointF& prev = loop[(i + loop.size() - 1) % loop.size()];
            const QPointF& now = loop[i];
            const QPointF& next = loop[(i + 1) % loop.size()];
            const QPointF a = now - prev, b = next - now;
            if (std::abs(a.x() * b.y() - a.y() * b.x()) > 1e-8) {
                QPointF pixel = now;
                if (a.y() > 0 || b.y() > 0) pixel.rx() -= 1;
                if (a.x() < 0 || b.x() < 0) pixel.ry() -= 1;
                corners.append(pixel);
            }
        }
        const double area = signedArea(corners);
        if (area > 0 && corners.size() >= 3) contours.append({area, corners});
    }
    std::sort(
            contours.begin(), contours.end(),
            [](const Contour& a, const Contour& b) { return a.area > b.area; });
    QVector<QVector<QPointF>> polygons;
    for (const Contour& contour : contours) polygons.append(contour.points);
    return polygons;
}

QVector<QVector<QPointF>> refinedMaskPolygons(const uint8_t* data,
                                              int width,
                                              int height,
                                              size_t rowStride,
                                              double epsilonFactor) {
    auto contours = externalMaskContours(data, width, height, rowStride);
    double totalArea = 0;
    for (auto& contour : contours) {
        contour = approximateMaskContour(contour, epsilonFactor);
        totalArea += std::abs(signedArea(contour));
    }
    const double minimum =
            contours.size() > 1 ? .2 * totalArea / contours.size() : -1;
    QVector<QVector<QPointF>> result;
    for (auto& contour : contours) {
        if (!contour.isEmpty() && std::abs(signedArea(contour)) > minimum) {
            result.append(contour);
        }
    }
    return result;
}

QVector<QPointF> refinedMaskPolygon(const uint8_t* data,
                                    int width,
                                    int height,
                                    size_t rowStride,
                                    double epsilonFactor) {
    const auto contours =
            refinedMaskPolygons(data, width, height, rowStride, epsilonFactor);
    if (contours.isEmpty()) return {};
    auto polygon = contours.first();
    polygon.append(polygon.first());
    return polygon;
}

QVector<QPointF> largestMaskPolygon(const uint8_t* data,
                                    int width,
                                    int height,
                                    size_t rowStride) {
    const QVector<QVector<QPointF>> polygons =
            maskPolygons(data, width, height, rowStride);
    return polygons.isEmpty() ? QVector<QPointF>() : polygons.first();
}
