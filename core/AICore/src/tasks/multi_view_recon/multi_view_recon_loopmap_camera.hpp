// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Host-side camera and point decode for LoopMap, in IEEE float32.
//
// Mirrors loopmap.utils.camera (pixel_rays / quat_to_mat / encoding_to_camera
// / closed_form_inverse_se3) and loopmap.inference.decode_cameras_and_points.
#pragma once

#include <vector>

namespace multi_view_recon {

// pose_enc: {S, 9} = translation(3) + quaternion(4, xyzw) + FoV(2:
// vertical, horizontal). depth: {S, H, W} z-depth.
//
// Writes
//   camera_to_world {S, 4, 4} row-major, RELATIVE TO VIEW 0 (so view 0 is the
//       identity), OpenCV axes (+X right, +Y down, +Z forward)
//   intrinsics {S, 3, 3} row-major, zero skew, principal point (W/2, H/2)
//   points {S, H, W, 3} world points in the same frame as the cameras
bool decode_cameras_and_points(const std::vector<float>& pose_enc,
                               int S,
                               int H,
                               int W,
                               const std::vector<float>& depth,
                               std::vector<float>& camera_to_world,
                               std::vector<float>& intrinsics,
                               std::vector<float>& points);

// The pose half only (camera_to_world + intrinsics).
bool decode_cameras_only(const std::vector<float>& pose_enc,
                         int S,
                         int H,
                         int W,
                         std::vector<float>& camera_to_world,
                         std::vector<float>& intrinsics);

}  // namespace multi_view_recon
