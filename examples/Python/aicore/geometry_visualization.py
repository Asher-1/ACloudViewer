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


def mesh_material(mesh):
    """Keep texture color and alpha in the existing Filament material API."""
    from cloudViewer.visualization import rendering
    material = rendering.MaterialRecord()
    material.shader = 'defaultLit'
    if mesh.textures:
        # ccMesh stores images by value; MaterialRecord requires an owned image.
        material.albedo_img = cv.geometry.Image(np.asarray(mesh.textures[0]))
        rgba = np.asarray(material.albedo_img)
        material.has_alpha = rgba.ndim == 3 and rgba.shape[2] == 4 and bool(
            (rgba[..., 3] < 255).any())
        if material.has_alpha:
            material.shader = 'defaultLitTransparency'
    return material


def result_geometries(result,
                      images=(),
                      max_points=200000,
                      *,
                      legends=None,
                      box_annotations=None,
                      mesh_materials=None,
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
        pbr = np.asarray(field(result, "pbr", ()))
        if colors.shape != vertices.shape:
            # TRELLIS materials store base RGB, metallic, roughness and alpha.
            if pbr.shape == (len(vertices), 6):
                colors = pbr[:, :3]
        if colors.shape == vertices.shape:
            mesh.set_vertex_colors(
                cv.utility.Vector3dVector(np.clip(colors, 0, 1)))
        uv = np.asarray(field(result, "uv", ()))
        texture = np.asarray(field(result, "texture", ()))
        if texture.size:
            if uv.shape == (len(vertices), 2):
                uv = uv[triangles]
            if uv.shape not in ((len(triangles), 3, 2), (3 * len(triangles),
                                                         2)):
                raise ValueError(
                    'A textured mesh requires vertex or triangle UVs')
            if texture.dtype != np.uint8 or texture.ndim != 3 or texture.shape[
                    2] not in (3, 4):
                raise ValueError(
                    'Mesh textures must be RGB or RGBA uint8 images')
            mesh.triangle_uvs = cv.utility.Vector2dVector(uv.reshape(-1, 2))
            mesh.textures = [cv.geometry.Image(np.ascontiguousarray(texture))]
        material = None
        if mesh_materials is not None:
            if pbr.shape == (len(vertices), 6) and not texture.size:
                # Reuse the tensor mesh baker: spatial material properties must
                # not be collapsed to a single average metallic/roughness value.
                print('Preparing PBR preview atlas (1024 x 1024)...',
                      flush=True)
                tensor = cv.t.geometry.TriangleMesh.from_legacy(mesh)
                tensor.compute_uvatlas(size=1024)
                tensor.vertex['pbr'] = cv.core.Tensor(
                    np.ascontiguousarray(np.clip(pbr, 0, 1), dtype=np.float32))
                baked = tensor.bake_vertex_attr_textures(
                    1024, {'pbr'}, update_material=False)['pbr'].numpy()
                mesh.triangle_uvs = cv.utility.Vector2dVector(
                    tensor.triangle.texture_uvs.numpy().reshape(-1, 2))
                rgba = np.concatenate((baked[..., :3], baked[..., 5:6]), axis=2)
                mesh.textures = [
                    cv.geometry.Image(
                        np.ascontiguousarray(np.rint(rgba * 255),
                                             dtype=np.uint8))
                ]
                material = mesh_material(mesh)
                arm = np.stack(
                    (np.ones(baked.shape[:2]), baked[..., 4], baked[..., 3]),
                    axis=2)
                material.ao_rough_metal_img = cv.geometry.Image(
                    np.ascontiguousarray(np.rint(arm * 255), dtype=np.uint8))
                material.base_metallic = 1
                material.base_roughness = 1
                material.has_alpha = bool((pbr[:, 5] < 1).any())
                material.shader = 'defaultLitTransparency' if material.has_alpha else 'defaultLit'
            mesh_materials[len(geometries)] = material or mesh_material(mesh)
        if mesh.textures and mesh_materials is not None:
            # The shader multiplies vertex RGB by albedo. Do not square colors.
            mesh.paint_uniform_color([1, 1, 1])
        normals = np.asarray(field(result, 'normals', ()))
        if normals.shape == vertices.shape:
            mesh.set_vertex_normals(cv.utility.Vector3dVector(normals))
        else:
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


def multi_view_data(result, images=(), resize_mode='balanced'):
    """Prepare display geometry without changing the model's raw outputs.

    Camera matrices are decoded by MultiViewReconSession. Depth is camera Z
    except for MapAnything's ray distance; DUSt3R pointmaps share view 0's
    frame and do not provide camera poses.
    """
    if isinstance(result, (list, tuple)):
        frames = [
            multi_view_data(frame, images[i:i + 1], 'lingbot')
            for i, frame in enumerate(result)
        ]
        if not frames:
            raise ValueError('An empty reconstruction cannot be replayed')
        data = dict(frames[0])
        for key in ('depth', 'confidence', 'points', 'local_points', 'pose',
                    'cam2world', 'w2c', 'intrinsics', 'valid_sizes', 'mask',
                    'world_points', 'display_valid', 'rgb'):
            arrays = [np.asarray(frame.get(key, ())) for frame in frames]
            data[key] = np.concatenate(arrays) if arrays[0].size else arrays[0]
        data['views'] = len(frames)
        data['frame_timings'] = [frame.get('timings') for frame in frames]
        return data
    data = dict(result) if isinstance(result, dict) else {
        key: getattr(result, key)
        for key in ('architecture', 'views', 'height', 'width', 'depth',
                    'confidence', 'points', 'local_points', 'pose',
                    'pose_stride', 'cam2world', 'w2c', 'intrinsics',
                    'valid_sizes', 'mask', 'scale', 'embedding', 'timings',
                    'query_frame', 'tracks', 'visibility', 'track_confidence',
                    'dynamic_mask', 'tracks_3d', 'display_confidence')
        if hasattr(result, key)
    }
    depth = np.asarray(data['depth'])
    n, h, w = depth.shape
    cameras = np.asarray(data.get('cam2world', ()))
    points = np.asarray(data.get('points', ()))
    local = np.asarray(data.get('local_points', ()))
    intrinsics = np.asarray(data.get('intrinsics', ()))
    if np.asarray(data.get('pose', ())).size and not cameras.size:
        raise RuntimeError(
            'This result has encoded poses but no camera matrices. '
            'Rebuild and reinstall the current AICore wheel.')
    if not points.size:
        if data['architecture'] == 'dust3r' and local.size:
            points = local.copy()
        elif local.size and cameras.size:
            points = np.einsum('nij,nhwj->nhwi', cameras[:, :3, :3], local)
            points += cameras[:, None, None, :3, 3]
        elif intrinsics.size and cameras.size:
            y, x = np.indices((h, w))
            k = intrinsics[:, None, None, :]
            local = np.stack(((x - k[..., 2]) / k[..., 0] * depth,
                              (y - k[..., 3]) / k[..., 1] * depth, depth),
                             axis=-1)
            points = np.einsum('nij,nhwj->nhwi', cameras[:, :3, :3], local)
            points += cameras[:, None, None, :3, 3]
        else:
            points = np.full((n, h, w, 3), np.nan, dtype=np.float32)
    valid = np.isfinite(points).all(axis=-1) & np.isfinite(depth) & (depth > 0)
    mask = np.asarray(data.get('mask', ()))
    if mask.size:
        valid &= np.isfinite(mask) & (mask >= .5)
    colors = np.zeros((n, h, w, 3), dtype=np.uint8)
    sizes = data.get('valid_sizes', ())
    if len(sizes) == 0:
        sizes = [(w, h)] * n
    for i, (vw, vh) in enumerate(sizes):
        x0, y0 = (w - vw) // 2, (h - vh) // 2
        content = np.zeros((h, w), dtype=bool)
        content[y0:y0 + vh, x0:x0 + vw] = True
        valid[i] &= content
        if i < len(images):
            image = Image.fromarray(color_image(images[i]))
            # Match the native aspect crop before resizing the content region.
            if resize_mode in ('balanced', 'max_size'):
                iw, ih = image.size
                cw, ch = min(iw, 2 * ih), min(ih, 2 * iw)
                left, top = (iw - cw) // 2, (ih - ch) // 2
                image = image.crop((left, top, left + cw, top + ch))
            if resize_mode == 'lingbot':
                ih = max(
                    14,
                    int(np.floor(image.height * vw / image.width / 14 + .5)) *
                    14)
                image = image.resize((vw, ih), Image.Resampling.BICUBIC)
                if ih > vh:
                    image = image.crop(
                        (0, (ih - vh) // 2, vw, (ih - vh) // 2 + vh))
            colors[i, y0:y0 + vh, x0:x0 + vw] = np.asarray(
                image.resize((vw, vh), Image.Resampling.BILINEAR))
    data.update(
        world_points=points,
        display_valid=valid,
        rgb=colors,
        depth_kind='Ray distance' if data['architecture'] == 'mapanything' else
        'Reference camera Z (view 1)'
        if data['architecture'] == 'dust3r' else 'Camera Z',
        coordinate_system=('View 1 reference frame; arbitrary scale. '
                           if data['architecture'] == 'dust3r' else '') +
        'OpenCV: X right, Y down, Z forward')
    return data


def mulberry32(seed):
    """Use the native studio's uint32 random sequence for display sampling."""
    while True:
        seed = (seed + 0x6D2B79F5) & 0xffffffff
        value = ((seed ^ (seed >> 15)) * (seed | 1)) & 0xffffffff
        value ^= (value + (((value ^ (value >> 7)) *
                            (value | 61)) & 0xffffffff)) & 0xffffffff
        yield ((value ^ (value >> 14)) & 0xffffffff) / 4294967296


def sample_point_budget(total, limit):
    """Match the studio's global inside-out shuffle without replacement."""
    if total <= limit:
        return np.arange(total)
    order = np.zeros(total, dtype=np.int64)
    random = mulberry32(20261114)
    for index in range(total):
        selected = int(next(random) * (index + 1))
        order[index] = order[selected]
        order[selected] = index
    return np.sort(order[:max(0, limit)])


def multi_view_geometries(data, max_points=200000, percentile=20, color='RGB'):
    """Return bounded per-view clouds and independently switchable cameras."""
    points = data['world_points']
    valid = data['display_valid'].copy()
    confidence = np.asarray(data.get('display_confidence', ()))
    if not confidence.size:
        confidence = np.asarray(data.get('confidence', ()))
    if confidence.size:
        population = confidence[valid & np.isfinite(confidence)]
        valid &= np.isfinite(confidence)
        if data['architecture'] == 'pi4':
            valid &= confidence >= data.get('geometry_threshold', .05)
        elif population.size and percentile > 0:
            valid &= confidence >= np.percentile(population, percentile)
    colors = data['rgb'] / 255.0
    if color in ('Depth', 'Confidence'):
        values = data['depth'] if color == 'Depth' else confidence
        if values.size:
            values = np.where(data['display_valid'], values, np.nan)
            colors = color_image(values.reshape(-1, values.shape[-1])).reshape(
                points.shape) / 255.0
    layers, geometries = [], []
    population = np.flatnonzero(data['display_valid'].ravel())
    selected = population[sample_point_budget(len(population), max_points)]
    budget_mask = np.zeros(valid.size, dtype=bool)
    budget_mask[selected] = True
    valid &= budget_mask.reshape(valid.shape)
    for i, (plane, visible) in enumerate(zip(points, valid)):
        indices = np.flatnonzero(visible.ravel())
        rgb = colors[i].reshape(-1, 3)[indices]
        if color == 'View':
            rgb = np.tile(class_color(i), (len(indices), 1))
        dynamic = np.asarray(data.get('dynamic_mask', ()))
        motion = np.zeros((len(visible), visible.shape[-1]), dtype=np.uint8)
        if dynamic.size:
            native = np.isfinite(dynamic[i]) & (dynamic[i] >= .5)
            # C++ Scene: native bit 0; 11x11 zero-padded dilation bit 1.
            from PIL import ImageFilter
            dilated = np.asarray(
                Image.fromarray(native.astype(np.uint8) * 255).filter(
                    ImageFilter.MaxFilter(11))) > 0
            motion = native.astype(np.uint8) | (dilated.astype(np.uint8) << 1)
        flags = motion.ravel()[indices]
        for kind, keep in [('cloud', flags == 0), ('dynamic', flags != 0),
                           ('dynamic_native', (flags & 1) != 0)]:
            if not keep.any():
                continue
            cloud = cv.geometry.ccPointCloud()
            cloud.set_points(
                cv.utility.Vector3dVector(plane.reshape(-1, 3)[indices[keep]]))
            cloud.set_colors(cv.utility.Vector3dVector(rgb[keep]))
            layers.append(dict(kind=kind, view=i, count=int(keep.sum())))
            geometries.append(cloud)
    cameras = np.asarray(data.get('cam2world', ()))
    finite = points[valid]
    extent = np.linalg.norm(
        np.percentile(finite, 95, axis=0) -
        np.percentile(finite, 5, axis=0)) if len(finite) else 1
    size = max(float(extent) * .04, 1e-3)
    intrinsics = np.asarray(data.get('intrinsics', ()))
    h, w = data['depth'].shape[1:]
    for i, camera in enumerate(cameras):
        # This fallback sizes only a camera glyph; it is never calibration.
        k = intrinsics[i] if intrinsics.size else [
            1.25 * h, 1.25 * h, w / 2, h / 2
        ]
        vertices = np.array([[0, 0, 0], [-k[2] / k[0], -k[3] / k[1], 1],
                             [(w - k[2]) / k[0], -k[3] / k[1], 1],
                             [(w - k[2]) / k[0], (h - k[3]) / k[1], 1],
                             [-k[2] / k[0], (h - k[3]) / k[1], 1]]) * size
        wire = cv.geometry.LineSet()
        wire.points = cv.utility.Vector3dVector(vertices @ camera[:3, :3].T +
                                                camera[:3, 3])
        wire.lines = cv.utility.Vector2iVector([[0, 1], [0, 2], [0, 3], [0, 4],
                                                [1, 2], [2, 3], [3, 4], [4, 1]])
        wire.colors = cv.utility.Vector3dVector(
            np.tile(
                [1, 1, 1] if data['architecture'] == 'pi4' else class_color(i),
                (8, 1)))
        layers.append(
            dict(kind='camera',
                 view=i,
                 half_height=float((vertices[4, 1] - vertices[1, 1]) / 2)))
        geometries.append(wire)
        axes = cv.geometry.ccMesh.create_coordinate_frame(size=size * .7)
        axes.transform(camera)
        layers.append(dict(kind='axes', view=i))
        geometries.append(axes)
    for i in range(1, len(cameras)):
        trajectory = cv.geometry.LineSet()
        trajectory.points = cv.utility.Vector3dVector(cameras[i - 1:i + 1, :3,
                                                              3])
        trajectory.lines = cv.utility.Vector2iVector([[0, 1]])
        trajectory.colors = cv.utility.Vector3dVector([[.4, .4, .4]])
        layers.append(dict(kind='trajectory', view=i))
        geometries.append(trajectory)
    return geometries, layers


def export_multi_view(data, directory):
    """Export full valid clouds and calibrated poses only on explicit request."""
    import json
    from pathlib import Path
    directory = Path(directory)
    points, colors = [], []
    for i, valid in enumerate(data['display_valid']):
        xyz, rgb = data['world_points'][i][valid], data['rgb'][i][valid] / 255.0
        if not len(xyz):
            continue
        cloud = cv.geometry.ccPointCloud()
        cloud.set_points(cv.utility.Vector3dVector(xyz))
        cloud.set_colors(cv.utility.Vector3dVector(rgb))
        if not cv.io.write_point_cloud(str(directory / f'view-{i:03d}.ply'),
                                       cloud):
            raise RuntimeError('Cannot export reconstructed point cloud')
        points.append(xyz)
        colors.append(rgb)
    if points:
        cloud.set_points(cv.utility.Vector3dVector(np.concatenate(points)))
        cloud.set_colors(cv.utility.Vector3dVector(np.concatenate(colors)))
        if not cv.io.write_point_cloud(str(directory / 'combined.ply'), cloud):
            raise RuntimeError('Cannot export combined point cloud')
    cameras = {
        key: np.asarray(data.get(key, ())).tolist()
        for key in ('cam2world', 'w2c', 'intrinsics', 'pose')
    }
    cameras.update(
        coordinate_system=data['coordinate_system'],
        intrinsics_order=['fx', 'fy', 'cx', 'cy'],
        depth_kind=data['depth_kind'],
        architecture=data['architecture'],
        image_size=[data['width'], data['height']],
        valid_sizes=np.asarray(data.get('valid_sizes', ())).tolist(),
        note='Empty intrinsics or poses mean the model has no such head.')
    (directory / 'cameras.json').write_text(json.dumps(cameras, indent=2) +
                                            '\n',
                                            encoding='utf-8')
