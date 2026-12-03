// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <PointProjectionTools.h>

// local
#include <CVMath.h>
#include <CVPointCloud.h>
#include <Delaunay2dMesh.h>
#include <DistanceComputationTools.h>
#include <GenericProgressCallback.h>
#include <Neighbourhood.h>
#include <ParallelSort.h>
#include <SimpleMesh.h>

// system
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <set>

using namespace cloudViewer;

namespace {
// Preserve the OpenCV 4.10 integer hull and rotating-calipers arithmetic,
// including hull tie order and separate float/double rounding. The sorted
// hull costs O(n log n); rotating calipers visits each hull edge once.
struct Pt2i {
    int x, y;
};
struct Pt2f {
    float x, y;
};

inline int cvSign(long long v) { return (v > 0) - (v < 0); }

// convhull.cpp Sklansky_<int, int64>; `array` holds indices into `pts`.
int sklansky(const Pt2i* pts,
             const int* array,
             int start,
             int end,
             int* stack,
             int nsign,
             int sign2) {
    const int incr = end > start ? 1 : -1;
    int pprev = start, pcur = pprev + incr, pnext = pcur + incr;
    int stacksize = 3;
    if (start == end || (pts[array[start]].x == pts[array[end]].x &&
                         pts[array[start]].y == pts[array[end]].y)) {
        stack[0] = start;
        return 1;
    }
    stack[0] = pprev;
    stack[1] = pcur;
    stack[2] = pnext;
    end += incr;
    while (pnext != end) {
        const int cury = pts[array[pcur]].y;
        const int nexty = pts[array[pnext]].y;
        const int by = nexty - cury;
        if (cvSign(by) != nsign) {
            const int ax = pts[array[pcur]].x - pts[array[pprev]].x;
            const int bx = pts[array[pnext]].x - pts[array[pcur]].x;
            const int ay = cury - pts[array[pprev]].y;
            const long long convexity = (long long)ay * bx - (long long)ax * by;
            if (cvSign(convexity) == sign2 && (ax != 0 || ay != 0)) {
                pprev = pcur;
                pcur = pnext;
                pnext += incr;
                stack[stacksize] = pnext;
                stacksize++;
            } else if (pprev == start) {
                pcur = pnext;
                stack[1] = pcur;
                pnext += incr;
                stack[2] = pnext;
            } else {
                stack[stacksize - 2] = pnext;
                pcur = pprev;
                pprev = stack[stacksize - 4];
                stacksize--;
            }
        } else {
            pnext += incr;
            stack[stacksize - 1] = pnext;
        }
    }
    return --stacksize;
}

// convexHull(points, hull, clockwise=false, returnPoints=true): indices of
// the hull points in output order.
std::vector<int> convexHullIndices(const Pt2i* data0, int total) {
    std::vector<int> pointer(total), stackBuf(total + 2), hullbuf(total);
    int* stack = stackBuf.data();
    int nout = 0, miny_ind = 0, maxy_ind = 0;
    for (int i = 0; i < total; i++) pointer[i] = i;
    // CHullCmpPoints: x, then y, then the element address (= index).
    std::sort(pointer.begin(), pointer.end(), [&](int a, int b) {
        if (data0[a].x != data0[b].x) return data0[a].x < data0[b].x;
        if (data0[a].y != data0[b].y) return data0[a].y < data0[b].y;
        return a < b;
    });
    for (int i = 1; i < total; i++) {
        const int y = data0[pointer[i]].y;
        if (data0[pointer[miny_ind]].y > y) miny_ind = i;
        if (data0[pointer[maxy_ind]].y < y) maxy_ind = i;
    }
    const int* ptr = pointer.data();
    if (data0[ptr[0]].x == data0[ptr[total - 1]].x &&
        data0[ptr[0]].y == data0[ptr[total - 1]].y) {
        hullbuf[nout++] = 0;
    } else {
        int* tl_stack = stack;
        int tl_count = sklansky(data0, ptr, 0, maxy_ind, tl_stack, -1, 1);
        int* tr_stack = stack + tl_count;
        int tr_count =
                sklansky(data0, ptr, total - 1, maxy_ind, tr_stack, -1, -1);
        // clockwise == false
        std::swap(tl_stack, tr_stack);
        std::swap(tl_count, tr_count);
        for (int i = 0; i < tl_count - 1; i++)
            hullbuf[nout++] = ptr[tl_stack[i]];
        for (int i = tr_count - 1; i > 0; i--)
            hullbuf[nout++] = ptr[tr_stack[i]];
        const int stop_idx = tr_count > 2   ? tr_stack[1]
                             : tl_count > 2 ? tl_stack[tl_count - 2]
                                            : -1;
        int* bl_stack = stack;
        int bl_count = sklansky(data0, ptr, 0, miny_ind, bl_stack, 1, -1);
        int* br_stack = stack + bl_count;
        int br_count =
                sklansky(data0, ptr, total - 1, miny_ind, br_stack, 1, 1);
        if (stop_idx >= 0) {
            const int check_idx = bl_count > 2 ? bl_stack[1]
                                  : bl_count + br_count > 2
                                          ? br_stack[2 - bl_count]
                                          : -1;
            if (check_idx == stop_idx ||
                (check_idx >= 0 &&
                 data0[ptr[check_idx]].x == data0[ptr[stop_idx]].x &&
                 data0[ptr[check_idx]].y == data0[ptr[stop_idx]].y)) {
                bl_count = std::min(bl_count, 2);
                br_count = std::min(br_count, 2);
            }
        }
        for (int i = 0; i < bl_count - 1; i++)
            hullbuf[nout++] = ptr[bl_stack[i]];
        for (int i = br_count - 1; i > 0; i--)
            hullbuf[nout++] = ptr[br_stack[i]];
        // Cyclic shift towards an ascending/descending index sequence.
        if (nout >= 3) {
            int min_idx = 0, max_idx = 0, lt = 0;
            for (int i = 1; i < nout; i++) {
                const int idx = hullbuf[i];
                lt += hullbuf[i - 1] < idx;
                if (lt > 1 && lt <= i - 2) break;
                if (idx < hullbuf[min_idx]) min_idx = i;
                if (idx > hullbuf[max_idx]) max_idx = i;
            }
            const int mmdist = std::abs(max_idx - min_idx);
            if ((mmdist == 1 || mmdist == nout - 1) &&
                (lt <= 1 || lt >= nout - 2)) {
                const int ascending = (max_idx + 1) % nout == min_idx;
                const int i0 = ascending ? min_idx : max_idx;
                int j = i0, i = 0;
                if (i0 > 0) {
                    for (i = 0; i < nout; i++) {
                        const int curr_idx = stack[i] = hullbuf[j];
                        const int next_j = j + 1 < nout ? j + 1 : 0;
                        const int next_idx = hullbuf[next_j];
                        if (i < nout - 1 &&
                            (ascending != (curr_idx < next_idx)))
                            break;
                        j = next_j;
                    }
                    if (i == nout)
                        std::memcpy(hullbuf.data(), stack,
                                    nout * sizeof(hullbuf[0]));
                }
            }
        }
    }
    hullbuf.resize(nout);
    return hullbuf;
}

void rotate90CCW(const Pt2f& in, Pt2f& out) { out = {-in.y, in.x}; }
void rotate90CW(const Pt2f& in, Pt2f& out) { out = {in.y, -in.x}; }
void rotate180(const Pt2f& in, Pt2f& out) { out = {-in.x, -in.y}; }
bool firstVecIsRight(const Pt2f& vec1, const Pt2f& vec2) {
    Pt2f tmp;
    rotate90CW(vec1, tmp);
    return tmp.x * vec2.x + tmp.y * vec2.y < 0;
}

// rotcalipers.cpp rotatingCalipers(CALIPERS_MINAREARECT): corner + two
// edge vectors.
void rotatingCalipers(const Pt2f* points, int n, Pt2f out[3]) {
    float minarea = FLT_MAX;
    std::vector<float> inv_vect_length(n);
    std::vector<Pt2f> vect(n);
    int left = 0, bottom = 0, right = 0, top = 0;
    int seq[4] = {-1, -1, -1, -1};
    Pt2f rot_vect[4];
    float orientation = 0;
    float base_a;
    float base_b = 0;
    float left_x, right_x, top_y, bottom_y;
    Pt2f pt0 = points[0];
    left_x = right_x = pt0.x;
    top_y = bottom_y = pt0.y;
    for (int i = 0; i < n; i++) {
        if (pt0.x < left_x) left_x = pt0.x, left = i;
        if (pt0.x > right_x) right_x = pt0.x, right = i;
        if (pt0.y > top_y) top_y = pt0.y, top = i;
        if (pt0.y < bottom_y) bottom_y = pt0.y, bottom = i;
        const Pt2f pt = points[i + 1 < n ? i + 1 : 0];
        // float - float, then widened (upstream's double dx = pt.x - pt0.x)
        const double dx = pt.x - pt0.x;
        const double dy = pt.y - pt0.y;
        vect[i].x = (float)dx;
        vect[i].y = (float)dy;
        inv_vect_length[i] = (float)(1. / std::sqrt(dx * dx + dy * dy));
        pt0 = pt;
    }
    {
        double ax = vect[n - 1].x;
        double ay = vect[n - 1].y;
        for (int i = 0; i < n; i++) {
            const double bx = vect[i].x;
            const double by = vect[i].y;
            const double convexity = ax * by - ay * bx;
            if (convexity != 0) {
                orientation = (convexity > 0) ? 1.f : (-1.f);
                break;
            }
            ax = bx;
            ay = by;
        }
    }
    base_a = orientation;
    seq[0] = bottom;
    seq[1] = right;
    seq[2] = top;
    seq[3] = left;
    int bestLeft = 0, bestBottom = 0;
    float bestA = 0, bestWidth = 0, bestB = 0, bestHeight = 0;
    for (int k = 0; k < n; k++) {
        int main_element = 0;
        rot_vect[0] = vect[seq[0]];
        rotate90CW(vect[seq[1]], rot_vect[1]);
        rotate180(vect[seq[2]], rot_vect[2]);
        rotate90CCW(vect[seq[3]], rot_vect[3]);
        for (int i = 1; i < 4; i++)
            if (firstVecIsRight(rot_vect[i], rot_vect[main_element]))
                main_element = i;
        {
            const int pindex = seq[main_element];
            const float lead_x = vect[pindex].x * inv_vect_length[pindex];
            const float lead_y = vect[pindex].y * inv_vect_length[pindex];
            switch (main_element) {
                case 0:
                    base_a = lead_x;
                    base_b = lead_y;
                    break;
                case 1:
                    base_a = lead_y;
                    base_b = -lead_x;
                    break;
                case 2:
                    base_a = -lead_x;
                    base_b = -lead_y;
                    break;
                default:
                    base_a = -lead_y;
                    base_b = lead_x;
                    break;
            }
        }
        seq[main_element] += 1;
        seq[main_element] = (seq[main_element] == n) ? 0 : seq[main_element];
        float dx = points[seq[1]].x - points[seq[3]].x;
        float dy = points[seq[1]].y - points[seq[3]].y;
        const float width = dx * base_a + dy * base_b;
        dx = points[seq[2]].x - points[seq[0]].x;
        dy = points[seq[2]].y - points[seq[0]].y;
        const float height = -dx * base_b + dy * base_a;
        const float area = width * height;
        if (area <= minarea) {
            minarea = area;
            bestLeft = seq[3];
            bestA = base_a;
            bestWidth = width;
            bestB = base_b;
            bestHeight = height;
            bestBottom = seq[0];
        }
    }
    const float A1 = bestA;
    const float B1 = bestB;
    const float A2 = -bestB;
    const float B2 = bestA;
    const float C1 = A1 * points[bestLeft].x + points[bestLeft].y * B1;
    const float C2 = A2 * points[bestBottom].x + points[bestBottom].y * B2;
    const float idet = 1.f / (A1 * B2 - A2 * B1);
    const float px = (C1 * B2 - C2 * B1) * idet;
    const float py = (A1 * C2 - A2 * C1) * idet;
    out[0] = {px, py};
    out[1] = {A1 * bestWidth, B1 * bestWidth};
    out[2] = {A2 * bestHeight, B2 * bestHeight};
}

constexpr double kPi = 3.1415926535897932384626433832795;  // CV_PI

}  // namespace

void PointProjectionTools::minimumAreaRectangle(const int (*pts)[2],
                                                int count,
                                                float box[4][2],
                                                float* minSide) {
    if (count <= 0) {  // cv::convexHull of no points: an empty RotatedRect
        std::memset(box, 0, sizeof(float) * 8);
        if (minSide) *minSide = 0;
        return;
    }
    std::vector<Pt2i> data(count);
    for (int i = 0; i < count; ++i) data[i] = {pts[i][0], pts[i][1]};
    const std::vector<int> hullIdx = convexHullIndices(data.data(), count);
    std::vector<Pt2f> hull(hullIdx.size());
    for (size_t i = 0; i < hullIdx.size(); ++i)
        hull[i] = {(float)data[hullIdx[i]].x, (float)data[hullIdx[i]].y};
    const int n = static_cast<int>(hull.size());
    // minAreaRect
    Pt2f center{0, 0};
    float sizeW = 0, sizeH = 0, angle = 0;
    if (n > 2) {
        Pt2f out[3];
        rotatingCalipers(hull.data(), n, out);
        center.x = out[0].x + (out[1].x + out[2].x) * 0.5f;
        center.y = out[0].y + (out[1].y + out[2].y) * 0.5f;
        sizeW = (float)std::sqrt((double)out[1].x * out[1].x +
                                 (double)out[1].y * out[1].y);
        sizeH = (float)std::sqrt((double)out[2].x * out[2].x +
                                 (double)out[2].y * out[2].y);
        angle = (float)std::atan2((double)out[1].y, (double)out[1].x);
    } else if (n == 2) {
        center.x = (hull[0].x + hull[1].x) * 0.5f;
        center.y = (hull[0].y + hull[1].y) * 0.5f;
        const double dx = hull[1].x - hull[0].x;
        const double dy = hull[1].y - hull[0].y;
        sizeW = (float)std::sqrt(dx * dx + dy * dy);
        sizeH = 0;
        angle = (float)std::atan2(dy, dx);
    } else if (n == 1) {
        center = hull[0];
    }
    // float * int stays float, then the double division (upstream
    // box.angle*180/CV_PI).
    angle = (float)((angle * 180) / kPi);
    if (minSide) *minSide = std::min(sizeW, sizeH);
    // RotatedRect::points
    const double rad = angle * kPi / 180.;
    const float b = (float)std::cos(rad) * 0.5f;
    const float a = (float)std::sin(rad) * 0.5f;
    Pt2f p[4];
    p[0].x = center.x - a * sizeH - b * sizeW;
    p[0].y = center.y + b * sizeH - a * sizeW;
    p[1].x = center.x + a * sizeH - b * sizeW;
    p[1].y = center.y - b * sizeH - a * sizeW;
    p[2].x = 2 * center.x - p[0].x;
    p[2].y = 2 * center.y - p[0].y;
    p[3].x = 2 * center.x - p[1].x;
    p[3].y = 2 * center.y - p[1].y;
    for (int i = 0; i < 4; ++i) {
        box[i][0] = p[i].x;
        box[i][1] = p[i].y;
    }
}

PointCloud* PointProjectionTools::developCloudOnCylinder(
        GenericCloud* cloud,
        PointCoordinateType radius,
        unsigned char dim,
        CCVector3* center,
        GenericProgressCallback* progressCb) {
    if (!cloud) return nullptr;

    unsigned char dim1 = (dim > 0 ? dim - 1 : 2);
    unsigned char dim2 = (dim < 2 ? dim + 1 : 0);

    unsigned count = cloud->size();

    PointCloud* newCloud = new PointCloud();
    if (!newCloud->reserve(count))  // not enough memory
        return nullptr;

    // we compute cloud bounding box center if no center is specified
    CCVector3 C;
    if (!center) {
        CCVector3 bbMin, bbMax;
        cloud->getBoundingBox(bbMin, bbMax);
        C = (bbMin + bbMax) / 2;
        center = &C;
    }

    NormalizedProgress nprogress(progressCb, count);
    if (progressCb) {
        if (progressCb->textCanBeEdited()) {
            progressCb->setMethodTitle("Develop");
            char buffer[32];
            snprintf(buffer, 32, "Number of points = %u", count);
            progressCb->setInfo(buffer);
        }
        progressCb->update(0);
        progressCb->start();
    }

    const CCVector3* Q = nullptr;
    cloud->placeIteratorAtBeginning();
    while ((Q = cloud->getNextPoint())) {
        CCVector3 P = *Q - *center;
        PointCoordinateType u =
                sqrt(P.u[dim1] * P.u[dim1] + P.u[dim2] * P.u[dim2]);
        PointCoordinateType lon = atan2(P.u[dim1], P.u[dim2]);

        newCloud->addPoint(CCVector3(lon * radius, P.u[dim], u - radius));

        if (progressCb && !nprogress.oneStep()) {
            break;
        }
    }

    if (progressCb) {
        progressCb->stop();
    }

    return newCloud;
}

// deroule la liste sur un cone dont le centre est "center" et d'angle alpha en
// degres
PointCloud* PointProjectionTools::developCloudOnCone(
        GenericCloud* cloud,
        unsigned char dim,
        PointCoordinateType baseRadius,
        float alpha,
        const CCVector3& center,
        GenericProgressCallback* progressCb) {
    if (!cloud) return nullptr;

    unsigned count = cloud->size();

    PointCloud* outCloud = new PointCloud();
    if (!outCloud->reserve(count))  // not enough memory
        return nullptr;

    unsigned char dim1 = (dim > 0 ? dim - 1 : 2);
    unsigned char dim2 = (dim < 2 ? dim + 1 : 0);

    float tan_alpha = tanf(cloudViewer::DegreesToRadians(alpha));
    //    float cos_alpha = cos(cloudViewer::DegreesToRadians(alpha));
    //    float sin_alpha = sin(cloudViewer::DegreesToRadians(alpha));
    float q = 1.0f / (1.0f + tan_alpha * tan_alpha);

    cloud->placeIteratorAtBeginning();

    NormalizedProgress nprogress(progressCb, count);
    if (progressCb) {
        if (progressCb->textCanBeEdited()) {
            progressCb->setMethodTitle("DevelopOnCone");
            char buffer[32];
            snprintf(buffer, 32, "Number of points = %u", count);
            progressCb->setInfo(buffer);
        }
        progressCb->update(0);
        progressCb->start();
    }

    for (unsigned i = 0; i < count; i++) {
        const CCVector3* Q = cloud->getNextPoint();
        CCVector3 P = *Q - center;

        PointCoordinateType u =
                sqrt(P.u[dim1] * P.u[dim1] + P.u[dim2] * P.u[dim2]);
        PointCoordinateType lon = atan2(P.u[dim1], P.u[dim2]);

        // projection sur le cone
        PointCoordinateType z2 = (P.u[dim] + u * tan_alpha) * q;
        PointCoordinateType x2 = z2 * tan_alpha;
// ordonnee
// #define ORTHO_CONIC_PROJECTION
#ifdef ORTHO_CONIC_PROJECTION
        PointCoordinateType lat = sqrt(x2 * x2 + z2 * z2) * cos_alpha;
        if (lat * z2 < 0.0) lat = -lat;
#else
        PointCoordinateType lat = P.u[dim];
#endif
        // altitude
        PointCoordinateType dX = u - x2;
        PointCoordinateType dZ = P.u[dim] - z2;
        PointCoordinateType alt = sqrt(dX * dX + dZ * dZ);
        // on regarde de quel cote de la surface du cone le resultat tombe par
        // p.v.
        if (x2 * P.u[dim] - z2 * u < 0) alt = -alt;

        outCloud->addPoint(CCVector3(lon * baseRadius, lat + center[dim], alt));

        if (progressCb && !nprogress.oneStep()) {
            break;
        }
    }

    if (progressCb) {
        progressCb->stop();
    }

    return outCloud;
}

PointCloud* PointProjectionTools::applyTransformation(
        GenericCloud* cloud,
        Transformation& trans,
        GenericProgressCallback* progressCb) {
    assert(cloud);

    unsigned count = cloud->size();

    PointCloud* transformedCloud = new PointCloud();
    if (!transformedCloud->reserve(count)) return nullptr;  // not enough memory

    NormalizedProgress nprogress(progressCb, count);
    if (progressCb) {
        if (progressCb->textCanBeEdited()) {
            progressCb->setMethodTitle("ApplyTransformation");
            char buffer[32];
            snprintf(buffer, 32, "Number of points = %u", count);
            progressCb->setInfo(buffer);
        }
        progressCb->update(0);
        progressCb->start();
    }

    cloud->placeIteratorAtBeginning();
    const CCVector3* P = cloud->getNextPoint();
    while (P) {
        // P' = s*R.P+T
        CCVector3 newP = trans.apply(*P);

        transformedCloud->addPoint(newP);

        if (progressCb && !nprogress.oneStep()) {
            break;
        }

        P = cloud->getNextPoint();
    }

    if (progressCb) {
        progressCb->stop();
    }

    return transformedCloud;
}

PointCloud* PointProjectionTools::applyTransformation(
        GenericIndexedCloud* cloud,
        Transformation& trans,
        GenericProgressCallback* progressCb) {
    assert(cloud);

    unsigned count = cloud->size();

    PointCloud* transformedCloud = new PointCloud();
    if (!transformedCloud->reserve(count)) {
        // not enough memory
        delete transformedCloud;
        return nullptr;
    }

    bool withNormals = cloud->normalsAvailable();
    if (withNormals) {
        if (!transformedCloud->reserveNormals(count)) {
            // not enough memory
            delete transformedCloud;
            return nullptr;
        }
    }

    NormalizedProgress nprogress(progressCb, count);
    if (progressCb) {
        if (progressCb->textCanBeEdited()) {
            progressCb->setMethodTitle("ApplyTransformation");
            char buffer[32];
            snprintf(buffer, 32, "Number of points = %u", count);
            progressCb->setInfo(buffer);
        }
        progressCb->update(0);
        progressCb->start();
    }

    cloud->placeIteratorAtBeginning();

    for (unsigned i = 0; i < count; ++i) {
        const CCVector3* P = cloud->getPoint(i);

        // P' = s*R.P+T
        CCVector3 newP = trans.apply(*P);
        transformedCloud->addPoint(newP);

        if (withNormals) {
            const CCVector3* N = cloud->getNormal(i);

            // N' = R.N
            CCVector3 newN = (trans.R * (*N)).toPC();
            transformedCloud->addNormal(newN);
        }

        if (progressCb && !nprogress.oneStep()) {
            break;
        }
    }

    if (progressCb) {
        progressCb->stop();
    }

    return transformedCloud;
}

GenericIndexedMesh* PointProjectionTools::computeTriangulation(
        GenericIndexedCloudPersist* cloud,
        TRIANGULATION_TYPES type /*=DELAUNAY_2D_AXIS_ALIGNED*/,
        PointCoordinateType maxEdgeLength /*=0*/,
        unsigned char dim /*=0*/,
        std::string& outputErrorStr) {
    if (!cloud) {
        outputErrorStr = "Invalid input cloud";
        return nullptr;
    }

    switch (type) {
        case DELAUNAY_2D_AXIS_ALIGNED: {
            if (dim > 2) {
                outputErrorStr = "Invalid projection dimension";
                return nullptr;
            }
            const unsigned char Z = static_cast<unsigned char>(dim);
            const unsigned char X = Z == 2 ? 0 : Z + 1;
            const unsigned char Y = X == 2 ? 0 : X + 1;

            unsigned count = cloud->size();
            std::vector<CCVector2> the2DPoints;
            try {
                the2DPoints.resize(count);
            } catch (... /*const std::bad_alloc&*/)  // out of memory
            {
                outputErrorStr = "Not enough memory";
                break;
            }

            cloud->placeIteratorAtBeginning();
            for (unsigned i = 0; i < count; ++i) {
                const CCVector3* P = cloud->getPoint(i);
                the2DPoints[i].x = P->u[X];
                the2DPoints[i].y = P->u[Y];
            }

            Delaunay2dMesh* dm = new Delaunay2dMesh();
            if (!dm->buildMesh(the2DPoints, Delaunay2dMesh::USE_ALL_POINTS,
                               outputErrorStr)) {
                delete dm;
                return nullptr;
            }
            dm->linkMeshWith(cloud, false);

            // remove triangles with too long edges
            if (maxEdgeLength > 0) {
                dm->removeTrianglesWithEdgesLongerThan(maxEdgeLength);
                if (dm->size() == 0) {
                    // no more triangles?
                    outputErrorStr = "No triangle left after pruning";
                    delete dm;
                    return nullptr;
                }
            }

            return static_cast<GenericIndexedMesh*>(dm);
        } break;
        case DELAUNAY_2D_BEST_LS_PLANE: {
            Neighbourhood Yk(cloud);
            GenericIndexedMesh* mesh = Yk.triangulateOnPlane(
                    Neighbourhood::DO_NOT_DUPLICATE_VERTICES, maxEdgeLength,
                    outputErrorStr);
            return mesh;
        } break;
        default:
            // shouldn't happen
            assert(false);
            break;
    }

    return nullptr;
}

// Lexicographic sorting operator
inline bool LexicographicSort(const CCVector2& a, const CCVector2& b) {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

bool PointProjectionTools::extractConvexHull2D(
        std::vector<IndexedCCVector2>& points,
        std::list<IndexedCCVector2*>& hullPoints) {
    std::size_t n = points.size();

    // Sort points lexicographically
    ParallelSort(points.begin(), points.end(), LexicographicSort);

    // Build lower hull
    {
        for (std::size_t i = 0; i < n; i++) {
            while (hullPoints.size() >= 2) {
                std::list<IndexedCCVector2*>::iterator itB = hullPoints.end();
                --itB;
                std::list<IndexedCCVector2*>::iterator itA = itB;
                --itA;
                if ((**itB - **itA).cross(points[i] - **itA) <= 0) {
                    hullPoints.pop_back();
                } else {
                    break;
                }
            }

            try {
                hullPoints.push_back(&points[i]);
            } catch (const std::bad_alloc&) {
                // not enough memory
                return false;
            }
        }
    }

    // Build upper hull
    {
        std::size_t t = hullPoints.size() + 1;
        for (int i = static_cast<int>(n) - 2; i >= 0; i--) {
            while (hullPoints.size() >= t) {
                std::list<IndexedCCVector2*>::iterator itB = hullPoints.end();
                --itB;
                std::list<IndexedCCVector2*>::iterator itA = itB;
                --itA;
                if ((**itB - **itA).cross(points[i] - **itA) <= 0) {
                    hullPoints.pop_back();
                } else {
                    break;
                }
            }

            try {
                hullPoints.push_back(&points[i]);
            } catch (const std::bad_alloc&) {
                // not enough memory
                return false;
            }
        }
    }

    // remove last point if it's the same as the first one
    if (hullPoints.size() > 1 &&
        hullPoints.front()->x == hullPoints.back()->x &&
        hullPoints.front()->y == hullPoints.back()->y) {
        hullPoints.pop_back();
    }

    return true;
}

bool PointProjectionTools::segmentIntersect(const CCVector2& A,
                                            const CCVector2& B,
                                            const CCVector2& C,
                                            const CCVector2& D) {
    CCVector2 AB = B - A;
    CCVector2 AC = C - A;
    CCVector2 AD = D - A;
    PointCoordinateType cross_AB_AC = AB.cross(AC);
    PointCoordinateType cross_AB_AD = AB.cross(AD);

    // both C and D are on the same side of AB?
    if (cross_AB_AC * cross_AB_AD > 0) {
        // no intersection
        return false;
    }

    CCVector2 CD = D - C;
    CCVector2 CB = B - C;
    PointCoordinateType cross_CD_CA = -CD.cross(AC);
    PointCoordinateType cross_CD_CB = CD.cross(CB);

    // both A and B are on the same side of CD?
    if (cross_CD_CA * cross_CD_CB > 0) {
        // no intersection
        return false;
    }

    PointCoordinateType cross_AB_CD = AB.cross(CD);
    if (std::abs(cross_AB_CD) != 0)  // AB and CD are not parallel
    {
        // where do they intersect?
        // PointCoordinateType v = cross_AB_AC/cross_AB_CD;
        // assert(v >= 0 && v <= 1);

        return true;
    } else  // AB and CD are parallel (therefore they are colinear - see above
            // tests)
    {
        PointCoordinateType dAB = AB.norm();

        PointCoordinateType dot_AB_AC = AB.dot(AC);
        if (dot_AB_AC >= 0 && dot_AB_AC < dAB * AC.norm()) {
            // C is between A and B
            return true;
        }

        PointCoordinateType dot_AB_AD = AB.dot(AD);
        if (dot_AB_AD >= 0 && dot_AB_AD < dAB * AD.norm()) {
            // D is between A and B
            return true;
        }

        // otherwise there's an intersection only if B and C are on both sides!
        return (dot_AB_AC * dot_AB_AD < 0);
    }
}

// list of already used point to avoid hull's inner loops
enum HullPointFlags {
    POINT_NOT_USED = 0,
    POINT_USED = 1,
    POINT_IGNORED = 2,
    POINT_FROZEN = 3,
};

using Vertex2D = cloudViewer::PointProjectionTools::IndexedCCVector2;
using VertexIterator = std::list<Vertex2D*>::iterator;
using ConstVertexIterator = std::list<Vertex2D*>::const_iterator;

struct Edge {
    Edge() : nearestPointIndex(0), nearestPointSquareDist(-1.0f) {}

    Edge(const VertexIterator& A,
         unsigned _nearestPointIndex,
         float _nearestPointSquareDist)
        : itA(A),
          nearestPointIndex(_nearestPointIndex),
          nearestPointSquareDist(_nearestPointSquareDist) {}

    // operator
    inline bool operator<(const Edge& e) const {
        return nearestPointSquareDist < e.nearestPointSquareDist;
    }

    VertexIterator itA;
    unsigned nearestPointIndex;
    float nearestPointSquareDist;
};

//! Finds the nearest (available) point to an edge
/** \return The nearest point distance (or -1 if no point was found!)
 **/
static PointCoordinateType FindNearestCandidate(
        unsigned& minIndex,
        const VertexIterator& itA,
        const VertexIterator& itB,
        const std::vector<Vertex2D>& points,
        const std::vector<HullPointFlags>& pointFlags,
        PointCoordinateType minSquareEdgeLength,
        PointCoordinateType maxSquareEdgeLength,
        bool allowLongerChunks = false) {
    // look for the nearest point in the input set
    PointCoordinateType minDist2 = -1;
    CCVector2 AB = **itB - **itA;
    PointCoordinateType squareLengthAB = AB.norm2();
    unsigned pointCount = static_cast<unsigned>(points.size());
    for (unsigned i = 0; i < pointCount; ++i) {
        const Vertex2D& P = points[i];
        if (pointFlags[P.index] != POINT_NOT_USED) continue;

        // skip the edge vertices!
        if (P.index == (*itA)->index || P.index == (*itB)->index) continue;

        // we only consider 'inner' points
        CCVector2 AP = P - **itA;
        if (AB.x * AP.y - AB.y * AP.x < 0) {
            continue;
        }

        PointCoordinateType dot = AB.dot(AP);  // = cos(PAB) * ||AP|| * ||AB||
        if (dot >= 0 && dot <= squareLengthAB) {
            CCVector2 HP = AP - AB * (dot / squareLengthAB);
            PointCoordinateType dist2 = HP.norm2();
            if (minDist2 < 0 || dist2 < minDist2) {
                // the 'nearest' point must also be a valid candidate
                //(i.e. at least one of the created edges is smaller than the
                // original one and we don't create too small edges!)
                PointCoordinateType squareLengthAP = AP.norm2();
                PointCoordinateType squareLengthBP = (P - **itB).norm2();
                if (squareLengthAP >= minSquareEdgeLength &&
                    squareLengthBP >= minSquareEdgeLength &&
                    (allowLongerChunks || (squareLengthAP < squareLengthAB ||
                                           squareLengthBP < squareLengthAB))) {
                    minDist2 = dist2;
                    minIndex = i;
                }
            }
        }
    }
    return (minDist2 < 0 ? minDist2 : minDist2 / squareLengthAB);
}

bool PointProjectionTools::extractConcaveHull2D(
        std::vector<IndexedCCVector2>& points,
        std::list<IndexedCCVector2*>& hullPoints,
        PointCoordinateType maxSquareEdgeLength /*=0*/) {
    // first compute the Convex hull
    if (!extractConvexHull2D(points, hullPoints)) return false;

    // do we really need to compute the concave hull?
    if (hullPoints.size() < 2 || maxSquareEdgeLength <= 0) return true;

    unsigned pointCount = static_cast<unsigned>(points.size());

    std::vector<HullPointFlags> pointFlags;
    try {
        pointFlags.resize(pointCount, POINT_NOT_USED);
    } catch (...) {
        // not enough memory
        return false;
    }

    // hack: compute the theoretical 'minimal' edge length
    PointCoordinateType minSquareEdgeLength = 0;
    {
        CCVector2 minP, maxP;
        for (std::size_t i = 0; i < pointCount; ++i) {
            const IndexedCCVector2& P = points[i];
            if (i) {
                minP.x = std::min(P.x, minP.x);
                minP.y = std::min(P.y, minP.y);
                maxP.x = std::max(P.x, maxP.x);
                maxP.y = std::max(P.y, maxP.y);
            } else {
                minP = maxP = P;
            }
        }
        minSquareEdgeLength =
                (maxP - minP).norm2() /
                static_cast<PointCoordinateType>(
                        1.0e7);  // 10^-7 of the max bounding rectangle side
        minSquareEdgeLength =
                std::min(minSquareEdgeLength, maxSquareEdgeLength / 10);

        // we remove very small edges
        for (std::list<IndexedCCVector2*>::iterator itA = hullPoints.begin();
             itA != hullPoints.end(); ++itA) {
            std::list<IndexedCCVector2*>::iterator itB = itA;
            ++itB;
            if (itB == hullPoints.end()) itB = hullPoints.begin();
            if ((**itB - **itA).norm2() < minSquareEdgeLength) {
                pointFlags[(*itB)->index] = POINT_FROZEN;
                hullPoints.erase(itB);
            }
        }

        if (hullPoints.size() < 2) {
            // no more edges?!
            return false;
        }
    }

    // we repeat the process until nothing changes!
    // Warning: high STL containers usage ahead ;)
    unsigned step = 0;
    bool somethingHasChanged = true;
    while (somethingHasChanged) {
        try {
            somethingHasChanged = false;
            ++step;

            ////reset point flags
            // for (std::size_t i=0; i<pointCount; ++i)
            //{
            //	if (pointFlags[i] != POINT_FROZEN)
            //		pointFlags[i] = POINT_NOT_USED;
            // }

            // build the initial edge list & flag the convex hull points
            std::multiset<Edge> edges;
            {
                for (std::list<IndexedCCVector2*>::iterator itA =
                             hullPoints.begin();
                     itA != hullPoints.end(); ++itA) {
                    std::list<IndexedCCVector2*>::iterator itB = itA;
                    ++itB;
                    if (itB == hullPoints.end()) itB = hullPoints.begin();

                    // we will only process the edges that are longer than the
                    // maximum specified length
                    if ((**itB - **itA).norm2() > maxSquareEdgeLength) {
                        unsigned nearestPointIndex = 0;
                        PointCoordinateType minSquareDist =
                                FindNearestCandidate(
                                        nearestPointIndex, itA, itB, points,
                                        pointFlags, minSquareEdgeLength,
                                        maxSquareEdgeLength, step > 1);

                        if (minSquareDist >= 0) {
                            Edge e(itA, nearestPointIndex, minSquareDist);
                            edges.insert(e);
                        }
                    }

                    pointFlags[(*itA)->index] = POINT_USED;
                }
            }

            while (!edges.empty()) {
                // current edge (AB)
                // this should be the edge with the nearest 'candidate'
                Edge e = *edges.begin();
                edges.erase(edges.begin());

                VertexIterator itA = e.itA;
                VertexIterator itB = itA;
                ++itB;
                if (itB == hullPoints.end()) itB = hullPoints.begin();

                // nearest point
                const Vertex2D& P = points[e.nearestPointIndex];
                if (pointFlags[P.index] != POINT_NOT_USED) {
                    // assert(false); //DGM: in fact it happens!
                    break;
                }

                // check that we don't create too small edges!
                // CCVector2 AP = (P-**itA);
                // CCVector2 PB = (**itB-P);
                // PointCoordinateType squareLengthAP = (P-**itA).norm2();
                // PointCoordinateType squareLengthPB = (**itB-P).norm2();
                ////at least one of the new segments must be smaller than the
                /// initial one!
                // assert( squareLengthAP < e.squareLength || squareLengthPB <
                // e.squareLength ); if (squareLengthAP < minSquareEdgeLength ||
                // squareLengthPB < minSquareEdgeLength)
                //{
                //	pointFlags[P.index] = POINT_IGNORED;
                //	edges.push(e); //retest the edge!
                // }

                // last check: the new segments must not intersect with the
                // actual hull!
                bool intersect = false;
                // if (false)
                {
                    for (VertexIterator itJ = hullPoints.begin(), itI = itJ++;
                         itI != hullPoints.end(); ++itI, ++itJ) {
                        if (itJ == hullPoints.end()) itJ = hullPoints.begin();

                        if (((*itI)->index != (*itA)->index &&
                             (*itJ)->index != (*itA)->index &&
                             cloudViewer::PointProjectionTools::
                                     segmentIntersect(**itI, **itJ, **itA,
                                                      P)) ||
                            ((*itI)->index != (*itB)->index &&
                             (*itJ)->index != (*itB)->index &&
                             cloudViewer::PointProjectionTools::
                                     segmentIntersect(**itI, **itJ, P,
                                                      **itB))) {
                            intersect = true;
                            break;
                        }
                    }
                }

                if (!intersect) {
                    // add point to concave hull
                    VertexIterator itP = hullPoints.insert(
                            itB == hullPoints.begin() ? hullPoints.end() : itB,
                            &points[e.nearestPointIndex]);

                    // we won't use P anymore!
                    pointFlags[P.index] = POINT_USED;

                    somethingHasChanged = true;

                    // update all edges that were having 'P' as their nearest
                    // candidate as well
                    if (!edges.empty()) {
                        std::vector<VertexIterator> removed;
                        std::multiset<Edge>::const_iterator lastValidIt =
                                edges.end();
                        for (std::multiset<Edge>::const_iterator it =
                                     edges.begin();
                             it != edges.end(); ++it) {
                            if ((*it).nearestPointIndex ==
                                e.nearestPointIndex) {
                                // we'll have to put them back afterwards!
                                removed.push_back((*it).itA);

                                edges.erase(it);
                                if (edges.empty()) break;
                                if (lastValidIt != edges.end())
                                    it = lastValidIt;
                                else
                                    it = edges.begin();
                            } else {
                                lastValidIt = it;
                            }
                        }

                        // update the removed edges info and put them back in
                        // the main list
                        for (std::size_t i = 0; i < removed.size(); ++i) {
                            VertexIterator itC = removed[i];
                            VertexIterator itD = itC;
                            ++itD;
                            if (itD == hullPoints.end())
                                itD = hullPoints.begin();

                            unsigned nearestPointIndex = 0;
                            PointCoordinateType minSquareDist =
                                    FindNearestCandidate(
                                            nearestPointIndex, itC, itD, points,
                                            pointFlags, minSquareEdgeLength,
                                            maxSquareEdgeLength);

                            if (minSquareDist >= 0) {
                                Edge e(itC, nearestPointIndex, minSquareDist);
                                edges.insert(e);
                            }
                        }
                    }

                    // we'll inspect the two new segments later (if necessary)
                    if ((P - **itA).norm2() > maxSquareEdgeLength) {
                        unsigned nearestPointIndex = 0;
                        PointCoordinateType minSquareDist =
                                FindNearestCandidate(nearestPointIndex, itA,
                                                     itP, points, pointFlags,
                                                     minSquareEdgeLength,
                                                     maxSquareEdgeLength);

                        if (minSquareDist >= 0) {
                            Edge e(itA, nearestPointIndex, minSquareDist);
                            edges.insert(e);
                        }
                    }

                    if ((**itB - P).norm2() > maxSquareEdgeLength) {
                        unsigned nearestPointIndex = 0;
                        PointCoordinateType minSquareDist =
                                FindNearestCandidate(nearestPointIndex, itP,
                                                     itB, points, pointFlags,
                                                     minSquareEdgeLength,
                                                     maxSquareEdgeLength);

                        if (minSquareDist >= 0) {
                            Edge e(itP, nearestPointIndex, minSquareDist);
                            edges.insert(e);
                        }
                    }
                }
            }
        } catch (...) {
            // not enough memory
            return false;
        }
    }

    return true;
}

void PointProjectionTools::Transformation::apply(
        GenericIndexedCloudPersist& cloud) const {
    for (unsigned i = 0; i < cloud.size(); ++i) {
        CCVector3* P = const_cast<CCVector3*>(cloud.getPoint(i));
        *P = apply(*P);
    }

    if (cloud.normalsAvailable()) {
        for (unsigned i = 0; i < cloud.size(); ++i) {
            CCVector3* N = const_cast<CCVector3*>(cloud.getNormal(i));
            *N = (R * (*N)).toPC();
        }
    }
}
