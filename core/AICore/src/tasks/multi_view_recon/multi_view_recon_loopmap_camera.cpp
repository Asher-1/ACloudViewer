// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "tasks/multi_view_recon/multi_view_recon_loopmap_camera.hpp"

#include <cmath>

#include "tasks/multi_view_recon/multi_view_recon_common.hpp"

namespace multi_view_recon {

namespace {

// loopmap.utils.camera.quat_to_mat: (x, y, z, w), not necessarily normalized.
void quat_to_mat(const float* q, float* R) {
    const float i = q[0], j = q[1], k = q[2], r = q[3];
    const float two_s = 2.0f / (i * i + j * j + k * k + r * r);
    R[0] = 1.0f - two_s * (j * j + k * k);
    R[1] = two_s * (i * j - k * r);
    R[2] = two_s * (i * k + j * r);
    R[3] = two_s * (i * j + k * r);
    R[4] = 1.0f - two_s * (i * i + k * k);
    R[5] = two_s * (j * k - i * r);
    R[6] = two_s * (i * k - j * r);
    R[7] = two_s * (j * k + i * r);
    R[8] = 1.0f - two_s * (i * i + j * j);
}

// loopmap.utils.camera.closed_form_inverse_se3 for a rigid 4x4 (row-major).
void invert_rigid(const float* in, float* out) {
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) out[r * 4 + c] = in[c * 4 + r];
    }
    for (int r = 0; r < 3; r++) {
        out[r * 4 + 3] = -(in[0 * 4 + r] * in[0 * 4 + 3] +
                           in[1 * 4 + r] * in[1 * 4 + 3] +
                           in[2 * 4 + r] * in[2 * 4 + 3]);
    }
    out[12] = 0.0f;
    out[13] = 0.0f;
    out[14] = 0.0f;
    out[15] = 1.0f;
}

void mat4_mul(const float* a, const float* b, float* out) {
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) {
            float acc = 0.0f;
            for (int k = 0; k < 4; k++) acc += a[r * 4 + k] * b[k * 4 + c];
            out[r * 4 + c] = acc;
        }
    }
}

}  // namespace

bool decode_cameras_only(const std::vector<float>& pose_enc,
                         int S,
                         int H,
                         int W,
                         std::vector<float>& camera_to_world,
                         std::vector<float>& intrinsics) {
    if ((int)pose_enc.size() != S * 9) {
        log_error("camera decode: pose size mismatch (%zu, S=%d)",
                  pose_enc.size(), S);
        return false;
    }
    const float kPi = 3.14159265358979323846f;
    std::vector<float> c2w((size_t)S * 16);
    intrinsics.assign((size_t)S * 9, 0.0f);
    for (int s = 0; s < S; s++) {
        const float* p = &pose_enc[(size_t)s * 9];
        for (int i = 0; i < 9; i++) {
            if (!std::isfinite(p[i])) {
                log_error("camera decode: non-finite pose encoding (view %d)",
                          s);
                return false;
            }
        }
        const float nsq = p[3] * p[3] + p[4] * p[4] + p[5] * p[5] + p[6] * p[6];
        if (!(nsq > 0.0f)) {
            log_error("camera decode: zero quaternion (view %d)", s);
            return false;
        }
        const float fov_h = p[7], fov_w = p[8];
        if (!(fov_h > 0.0f && fov_h < kPi && fov_w > 0.0f && fov_w < kPi)) {
            log_error("camera decode: FoV outside (0, pi) (view %d): %g %g", s,
                      (double)fov_h, (double)fov_w);
            return false;
        }
        // extrinsics = [R | t] (camera-from-world); c2w = its rigid inverse
        float ext[16] = {0};
        float R[9];
        quat_to_mat(p + 3, R);
        // R is 3x3 row-major: scatter it into the 4x4 with stride 4 (writing
        // the 9 values contiguously would put R's second row over t).
        ext[0] = R[0];
        ext[1] = R[1];
        ext[2] = R[2];
        ext[3] = p[0];
        ext[4] = R[3];
        ext[5] = R[4];
        ext[6] = R[5];
        ext[7] = p[1];
        ext[8] = R[6];
        ext[9] = R[7];
        ext[10] = R[8];
        ext[11] = p[2];
        ext[15] = 1.0f;
        invert_rigid(ext, &c2w[(size_t)s * 16]);

        float* K = &intrinsics[(size_t)s * 9];
        K[0] = (W / 2.0f) / std::tan(fov_w / 2.0f);  // fx
        K[4] = (H / 2.0f) / std::tan(fov_h / 2.0f);  // fy
        K[2] = W / 2.0f;                             // cx
        K[5] = H / 2.0f;                             // cy
        K[8] = 1.0f;
    }

    // relative_to_first_view: c2w_i <- inv(c2w_0) @ c2w_i for EVERY view
    // (view 0 included: torch multiplies it too, which leaves the ~1e-9
    // rounding residue of the inverse instead of an exact identity).
    float inv0[16];
    invert_rigid(&c2w[0], inv0);
    std::vector<float> rel((size_t)S * 16);
    for (int s = 0; s < S; s++) {
        mat4_mul(inv0, &c2w[(size_t)s * 16], &rel[(size_t)s * 16]);
    }
    c2w.swap(rel);
    camera_to_world = std::move(c2w);
    return true;
}

bool decode_cameras_and_points(const std::vector<float>& pose_enc,
                               int S,
                               int H,
                               int W,
                               const std::vector<float>& depth,
                               std::vector<float>& camera_to_world,
                               std::vector<float>& intrinsics,
                               std::vector<float>& points) {
    if ((int)depth.size() != S * H * W) {
        log_error("camera decode: depth size mismatch (%zu, S=%d H=%d W=%d)",
                  depth.size(), S, H, W);
        return false;
    }
    // loopmap.inference.decode_cameras_and_points validates the depth range
    // first, then encoding_to_camera validates the pose.
    float dmin = depth[0], dmax = depth[0];
    for (float d : depth) {
        if (!std::isfinite(d)) {
            log_error("camera decode: non-finite depth");
            return false;
        }
        dmin = d < dmin ? d : dmin;
        dmax = d > dmax ? d : dmax;
    }
    if (!(dmin > 0.0f)) {
        log_error("camera decode: non-positive depth (%g)", (double)dmin);
        return false;
    }
    if (!decode_cameras_only(pose_enc, S, H, W, camera_to_world, intrinsics)) {
        return false;
    }
    const std::vector<float>& c2w = camera_to_world;

    // world points: R_c2w @ (ray * depth) + t_c2w, pixel centers at integers
    points.assign((size_t)S * H * W * 3, 0.0f);
    for (int s = 0; s < S; s++) {
        const float* M = &c2w[(size_t)s * 16];
        const float* K = &intrinsics[(size_t)s * 9];
        const float fx = K[0], fy = K[4], cx = K[2], cy = K[5];
        for (int h = 0; h < H; h++) {
            const float y = (h - cy) / fy;
            for (int w = 0; w < W; w++) {
                const float x = (w - cx) / fx;
                const float d = depth[((size_t)s * H + h) * W + w];
                const float cp[3] = {x * d, y * d, d};
                float* out = &points[(((size_t)s * H + h) * W + w) * 3];
                for (int r = 0; r < 3; r++) {
                    out[r] = M[r * 4 + 0] * cp[0] + M[r * 4 + 1] * cp[1] +
                             M[r * 4 + 2] * cp[2] + M[r * 4 + 3];
                }
            }
        }
    }
    return true;
}

}  // namespace multi_view_recon
