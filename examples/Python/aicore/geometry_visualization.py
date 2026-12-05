# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Adapt task-owned geometry to the wheel's existing geometry and viewer APIs."""

if __package__ in (None, ""):
    from image_visualization import field
else:
    from .image_visualization import field


def result_geometries(result, images=(), max_points=200000):
    """Build meshes, world points, Gaussian centers and cameras without inference.

    Gaussian centers are a point preview, not a replacement Gaussian renderer.
    Sampling limits display memory only; saved model outputs remain untouched.
    """
    import cloudViewer as cv
    import numpy as np
    if max_points <= 0:
        raise ValueError("max_points must be positive")
    geometries = []
    vertices = np.asarray(field(result, "vertices", ()))
    triangles = np.asarray(field(result, "triangles", ()))
    if vertices.size and triangles.size:
        mesh = cv.geometry.ccMesh(cv.utility.Vector3dVector(vertices),
                                  cv.utility.Vector3iVector(triangles))
        colors = np.asarray(field(result, "colors", ()))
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
    if points.size:
        shape = points.shape
        points = points.reshape(-1, 3)
        # Filter and sample before copying into the viewer's double buffers.
        indices = np.flatnonzero(np.isfinite(points).all(axis=1))
        indices = indices[::max(1, (len(indices) + max_points - 1) //
                                max_points)]
        cloud = cv.geometry.ccPointCloud()
        cloud.set_points(cv.utility.Vector3dVector(points[indices]))
        if not colors.size and len(shape) == 4 and len(images) >= shape[0]:
            from PIL import Image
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
    for box in field(result, "boxes", ()):
        if not isinstance(box, (list, tuple, np.ndarray)) or len(box) != 8:
            continue
        x, y, z, dx, dy, dz, angle, score = box
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        bound = cv.geometry.ecvOrientedBBox([x, y, z], rotation, [dx, dy, dz])
        wire = cv.geometry.LineSet.create_from_oriented_bounding_box(bound)
        wire.paint_uniform_color([1, 0.5, 0])
        geometries.append(wire)
    return geometries
