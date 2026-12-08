# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Adapt task-owned geometry to the wheel's existing geometry and viewer APIs."""

import cloudViewer as cv
import numpy as np
from PIL import Image

if __package__ in (None, ""):
    from image_visualization import class_color, color_image, field, scalar_legend
else:
    from .image_visualization import class_color, color_image, field, scalar_legend


def result_geometries(result,
                      images=(),
                      max_points=200000,
                      *,
                      legends=None,
                      box_annotations=None,
                      opacity_threshold=0.05):
    """Build meshes, world points, Gaussian centers and cameras without inference.

    Gaussian centers are a point preview, not a replacement Gaussian renderer.
    Sampling limits display memory only; saved model outputs remain untouched.
    """
    if max_points <= 0:
        raise ValueError("max_points must be positive")
    geometries = []
    vertices = np.asarray(field(result, "vertices", ()))
    triangles = np.asarray(field(result, "triangles", ()))
    if vertices.size and triangles.size:
        mesh = cv.geometry.ccMesh(cv.utility.Vector3dVector(vertices),
                                  cv.utility.Vector3iVector(triangles))
        colors = np.asarray(field(result, "colors", ()))
        if colors.shape != vertices.shape:
            # TRELLIS materials store base RGB, metallic, roughness and alpha.
            pbr = np.asarray(field(result, "pbr", ()))
            if pbr.shape == (len(vertices), 6):
                colors = pbr[:, :3]
        if colors.shape == vertices.shape:
            mesh.set_vertex_colors(
                cv.utility.Vector3dVector(np.clip(colors, 0, 1)))
        uv = np.asarray(field(result, "uv", ()))
        texture = np.asarray(field(result, "texture", ()))
        if len(uv) == len(vertices) and texture.size:
            mesh.triangle_uvs = cv.utility.Vector2dVector(uv[triangles].reshape(
                -1, 2))
            mesh.textures = [cv.geometry.Image(np.ascontiguousarray(texture))]
        mesh.compute_vertex_normals()
        geometries.append(mesh)
    points = np.asarray(field(result, "points", field(result, "centers", ())))
    if not points.size:
        face_points = []
        for face in field(result, "faces", ()):
            dense = np.asarray(field(face, "dense_points_3d", ()))
            if dense.size:
                face_points.append(dense.reshape(-1, 3))
        if face_points:
            points = np.concatenate(face_points)
    colors = np.asarray(field(result, "rgb", ()))
    gaussians = np.asarray(
        field(result, "gaussians", field(result, "values", ())))
    if not points.size and gaussians.size and gaussians.shape[-1] >= 3:
        points = gaussians[..., :3]
    if gaussians.size and field(
            result, "values") is not None and gaussians.shape[-1] >= 16:
        # Gaussian fields carry their own color and opacity even in wheels
        # predating camera recovery. Never display the discarded background.
        points = np.where(gaussians[..., 15:16] > opacity_threshold,
                          gaussians[..., :3], np.nan)
        colors = np.clip(0.5 + 0.28209479177387814 * gaussians[..., 3:6], 0, 1)
    elif gaussians.size and gaussians.shape[-1] >= 14:
        # QuerySplat: XYZ, activated opacity, scale, quaternion, SH color.
        points = np.where(gaussians[..., 3:4] > opacity_threshold,
                          gaussians[..., :3], np.nan)
        colors = np.clip(0.5 + 0.28209479177387814 * gaussians[..., 11:14], 0,
                         1)
    if points.size and not colors.size:
        sh0 = np.asarray(field(result, "sh0", ()))
        if sh0.size == points.size:
            colors = np.clip(0.5 + 0.28209479177387814 * sh0, 0, 1)
        opacity = np.asarray(field(result, 'opacity_logit', ()))
        if opacity.size == points.size // 3:
            alpha = 1 / (1 + np.exp(-np.clip(opacity, -80, 80)))
            points = np.where(
                alpha.reshape(points.shape[:-1] + (1,)) > opacity_threshold,
                points, np.nan)
    if points.size:
        shape = points.shape
        points = points.reshape(-1, 3)
        # Filter and sample before copying into the viewer's double buffers.
        indices = np.flatnonzero(np.isfinite(points).all(axis=1))
        indices = indices[::max(1, (len(indices) + max_points - 1) //
                                max_points)]
        cloud = cv.geometry.ccPointCloud()
        cloud.set_points(cv.utility.Vector3dVector(points[indices]))
        intensity = np.asarray(field(result, "intensity", ())).reshape(-1)
        if intensity.size and intensity.size != len(points):
            raise ValueError("Intensity must contain one value per point")
        if intensity.size and len(indices):
            # Invalid XYZ must not influence the range; sampling must not change it.
            values = np.where(
                np.isfinite(points).all(axis=1), intensity, np.nan)
            colors = color_image(values[:, None])[:, 0] / 255.0
            sf_index = cloud.add_sf("intensity")
            scalar = cloud.get_sf_by_index(sf_index)
            for index, value in enumerate(intensity[indices]):
                scalar.set_value(index, float(value))
            scalar.compute_min_max()
            if legends is not None and np.isfinite(values).any():
                legends.append(("intensity", scalar_legend(values,
                                                           "Intensity")))
        if not colors.size and len(shape) == 4 and len(images) >= shape[0]:
            colors = np.stack([
                np.asarray(Image.fromarray(image).resize((shape[2], shape[1])))
                for image in images[:shape[0]]
            ]) / 255
        if colors.size == len(points) * 3:
            cloud.set_colors(
                cv.utility.Vector3dVector(
                    np.clip(colors.reshape(-1, 3)[indices], 0, 1)))
        else:
            cloud.paint_uniform_color([0.3, 0.7, 0.9])
        if len(indices):
            geometries.append(cloud)
    cameras = np.asarray(field(result, "cam2world", ()))
    if not cameras.size:
        w2c = np.asarray(field(result, "w2c", ()))
        if w2c.size:
            cameras = np.linalg.inv(w2c)
    if cameras.size:
        for transform in cameras:
            frame = cv.geometry.ccMesh.create_coordinate_frame(size=0.1)
            frame.transform(transform)
            geometries.append(frame)
    # OpenPCDet boxes are [x,y,z,dx,dy,dz,heading,score] in the LiDAR frame.
    labels = field(result, "labels", ())
    names = field(result, "class_names", {})
    for index, box in enumerate(field(result, "boxes", ())):
        if not isinstance(box, (list, tuple, np.ndarray)) or len(box) != 8:
            continue
        if not np.isfinite(box).all() or np.any(np.asarray(box[3:6]) <= 0):
            continue
        x, y, z, dx, dy, dz, angle, score = box
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        bound = cv.geometry.ecvOrientedBBox([x, y, z], rotation, [dx, dy, dz])
        wire = cv.geometry.LineSet.create_from_oriented_bounding_box(bound)
        label = labels[index] if index < len(labels) else "unknown"
        name = names.get(str(label), str(label))
        color = class_color(label)
        wire.paint_uniform_color(color)
        # Filament consumes per-line RGB, while PaintUniformColor sets the
        # CloudCompare entity color used by the legacy viewer.
        wire.colors = cv.utility.Vector3dVector(
            np.tile(color, (len(wire.lines), 1)))
        if box_annotations is not None:
            box_annotations.append(
                dict(geometry=len(geometries),
                     index=index,
                     label=name,
                     score=float(score),
                     color=color,
                     position=[x, y, z + dz / 2],
                     center=[x, y, z],
                     size=[dx, dy, dz],
                     heading=float(angle)))
        geometries.append(wire)
    return geometries
