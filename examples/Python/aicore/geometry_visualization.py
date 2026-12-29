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
    if not points.size:
        points = np.asarray(
            field(result, "means", field(result, "positions", ())))
    colors = np.asarray(field(result, "rgb", field(result, "colors", ())))
    if points.size:
        harmonics = np.asarray(field(result, 'harmonics', ()))
        sh0 = np.asarray(field(result, 'sh0', ()))
        if harmonics.size:
            colors = np.clip(.5 + .28209479177387814 * harmonics[..., 0], 0, 1)
        elif sh0.size == points.size:
            colors = np.clip(.5 + .28209479177387814 * sh0, 0, 1)
        opacities = np.asarray(field(result, 'opacities', ()))
        if opacities.size:
            if opacities.size != points.size // 3:
                raise ValueError('Expected one opacity per Gaussian')
            points = np.where(
                opacities.reshape(points.shape[:-1] + (1,)) > opacity_threshold,
                points, np.nan)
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
    frame and do not provide camera poses. MoGe-2/MoGe-3 are monocular
    metric camera-frame pointmaps with binary validity masks and (MoGe-3)
    normals.
    """
    if isinstance(result, (list, tuple)):
        frames = [
            multi_view_data(frame, images[i:i + 1], 'lingbot')
            for i, frame in enumerate(result)
        ]
        if not frames:
            raise ValueError('An empty reconstruction cannot be replayed')
        data = dict(frames[0])
        for key in ('depth', 'confidence', 'points', 'local_points', 'normal',
                    'pose', 'cam2world', 'w2c', 'intrinsics', 'valid_sizes',
                    'mask', 'world_points', 'display_valid', 'rgb'):
            arrays = [np.asarray(frame.get(key, ())) for frame in frames]
            data[key] = np.concatenate(arrays) if arrays[0].size else arrays[0]
        data['views'] = len(frames)
        data['frame_timings'] = [frame.get('timings') for frame in frames]
        return data
    data = dict(result) if isinstance(result, dict) else {
        key: getattr(result, key)
        for key in ('architecture', 'views', 'height', 'width', 'depth',
                    'confidence', 'points', 'local_points', 'normal', 'pose',
                    'pose_stride', 'cam2world', 'w2c', 'intrinsics',
                    'valid_sizes', 'mask', 'scale', 'embedding', 'timings',
                    'query_frame', 'tracks', 'visibility', 'track_confidence',
                    'dynamic_mask', 'tracks_3d', 'display_confidence',
                    'loop_stop_step', 'loop_stopped', 'loop_executed_steps',
                    'loop_signals', 'loop_pass_steps')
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
        if data['architecture'] in ('dust3r', 'moge2', 'moge3') and local.size:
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
    monocular = data['architecture'] in ('moge2', 'moge3')
    data.update(
        world_points=points,
        display_valid=valid,
        rgb=colors,
        depth_kind='Ray distance' if data['architecture'] == 'mapanything' else
        'Reference camera Z (view 1)' if data['architecture'] == 'dust3r' else
        'Metric camera Z (monocular)' if monocular else 'Camera Z',
        coordinate_system=(
            'View 1 reference frame; arbitrary scale. '
            if data['architecture'] == 'dust3r' else
            'Metric camera frame; monocular view. ' if monocular else '') +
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
        if 'motion_flags' in data:
            motion = np.asarray(data['motion_flags'][i], dtype=np.uint8)
        else:
            dynamic = np.asarray(data.get('dynamic_mask', ()))
            motion = np.zeros((len(visible), visible.shape[-1]), dtype=np.uint8)
        if 'motion_flags' not in data and dynamic.size:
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


def export_sibr_cameras(path, cameras, intrinsics, width, height, names=()):
    """Write calibrated SIBR camera records, using the plugin's c2w convention."""
    import json
    from pathlib import Path
    cameras, intrinsics = np.asarray(cameras), np.asarray(intrinsics)
    if cameras.ndim != 3 or cameras.shape[1:] != (4, 4) or intrinsics.shape != (
            len(cameras), 4):
        raise ValueError(
            'SIBR export requires one c2w matrix and fx,fy,cx,cy per view')
    if not np.isfinite(cameras).all() or not np.isfinite(intrinsics).all() or (
            intrinsics[:, :2] <= 0).any():
        raise ValueError('Invalid calibrated SIBR cameras')
    rows = [
        dict(id=i,
             img_name=Path(names[i]).name if names else f'view{i}.jpg',
             width=int(width),
             height=int(height),
             fx=float(k[0]),
             fy=float(k[1]),
             position=camera[:3, 3].tolist(),
             rotation=camera[:3, :3].tolist())
        for i, (camera, k) in enumerate(zip(cameras, intrinsics))
    ]
    Path(path).write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')


def export_pi4_scene_zip(data, path):
    """Write the plugin's pi4_scene_v1 bundle with owned little-endian arrays.

    Point chunks are a confidence-filterable preview, not dense image grids.
    Intrinsics are deliberately absent: Pi4 does not predict them.
    """
    import io
    import json
    import zipfile
    cameras = np.asarray(data.get('cam2world', ()), dtype='<f4')
    points = np.asarray(data['world_points'], dtype='<f4')
    if cameras.shape != (len(points), 4, 4) or not np.isfinite(cameras).all():
        raise ValueError('Pi4 ZIP export requires finite camera-to-world poses')
    n, h, w = points.shape[:3]
    if n == 0:
        raise ValueError('Cannot export an empty scene')
    rgb = np.asarray(data['rgb'], dtype=np.uint8)
    confidence = np.asarray(data.get('display_confidence',
                                     data.get('confidence', np.ones(
                                         (n, h, w)))),
                            dtype='<f4')
    motion = np.asarray(data.get('motion_flags', np.zeros((n, h, w))),
                        dtype=np.uint8)
    if 'motion_flags' not in data and np.asarray(data.get('dynamic_mask',
                                                          ())).size:
        from PIL import ImageFilter
        for i, mask in enumerate(data['dynamic_mask']):
            native = np.asarray(mask) >= .5
            dilated = np.asarray(
                Image.fromarray(native.astype('uint8') * 255).filter(
                    ImageFilter.MaxFilter(11))) > 0
            motion[i] = native.astype('uint8') | (dilated.astype('uint8') << 1)
    limit = max(1, min(h * w, (40000000 - 4 * ((n + 7) // 8)) // (n * 20)))
    rng = np.random.default_rng(20261114)
    frames, chunks, preview_xyz, preview_rgb = [], [], [], []
    finite_counts, eligible_counts = [], []

    def pack(arrays):
        payload, descriptions = bytearray(), {}
        for key, value in arrays.items():
            array = np.ascontiguousarray(value)
            payload.extend(b'\0' * (-len(payload) % 4))
            descriptions[key] = dict(dtype=array.dtype.str,
                                     shape=list(array.shape),
                                     offset=len(payload),
                                     bytes=array.nbytes)
            payload.extend(array.tobytes())
        return bytes(payload), descriptions

    edge = dict(relative_depth_threshold=.03,
                normal_threshold_degrees=5,
                kernel_size=3)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as archive:
        for first in range(0, n, 8):
            arrays = {
                key: [] for key in ('position', 'color', 'motion', 'confidence')
            }
            start = 0
            for i in range(first, min(n, first + 8)):
                xyz, colors = points[i].reshape(-1, 3), rgb[i].reshape(-1, 3)
                conf = confidence[i].reshape(-1)
                finite = np.flatnonzero(np.isfinite(xyz).all(axis=1))
                eligible = finite[np.isfinite(conf[finite]) &
                                  (conf[finite] >= .05)]
                finite_counts.append(len(finite))
                eligible_counts.append(len(eligible))
                preview_xyz.append(xyz[eligible])
                preview_rgb.append(colors[eligible])
                selected = np.sort(
                    rng.choice(finite, min(limit, len(finite)), replace=False))
                image_name = f'frames/{i:06d}.jpg'
                frames.append(
                    dict(camera_to_world=cameras[i].tolist(),
                         chunk=first // 8,
                         start=start,
                         count=len(selected),
                         finite_points=len(finite),
                         image=image_name))
                start += len(selected)
                for key, value in zip(
                        arrays,
                    (xyz[selected], colors[selected],
                     motion[i].reshape(-1)[selected], conf[selected])):
                    arrays[key].append(value)
                image = data.get('input_images', rgb)[i]
                buffer = io.BytesIO()
                Image.fromarray(color_image(image)).save(buffer,
                                                         'JPEG',
                                                         quality=85)
                archive.writestr(image_name, buffer.getvalue())
            payload, desc = pack({
                key: np.concatenate(value) for key, value in arrays.items()
            })
            name = f'points/{first:06d}.bin'
            archive.writestr(name, payload)
            chunks.append(dict(file=name, bytes=len(payload), arrays=desc))
        xyz, colors = np.concatenate(preview_xyz), np.concatenate(preview_rgb)
        header = (
            'ply\nformat binary_little_endian 1.0\nelement vertex {}\n'
            'property float x\nproperty float y\nproperty float z\n'
            'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'
        )
        budget = max(0,
                     (10000000 - len(header.format(len(xyz)).encode())) // 15)
        if len(xyz) > budget:
            selected = np.sort(
                np.random.default_rng(20261114).choice(len(xyz),
                                                       budget,
                                                       replace=False))
            xyz, colors = xyz[selected], colors[selected]
        records = np.empty(len(xyz),
                           dtype=[('xyz', '<f4', (3,)), ('rgb', 'u1', (3,))])
        records['xyz'], records['rgb'] = xyz, colors
        ply = header.format(len(xyz)).encode() + records.tobytes()
        archive.writestr('pc_preview.ply', ply)
        tracks = None
        track_arrays = data.get('pi4_tracks')
        if track_arrays is not None:
            payload, desc = pack(track_arrays)
            archive.writestr('tracks.bin', payload)
            tracks = dict(file='tracks.bin',
                          bytes=len(payload),
                          arrays=desc,
                          query_frame=int(data.get('query_frame', 0)),
                          query_count=len(track_arrays['query_uv']),
                          visibility_threshold=.5,
                          motion_mask_filter=None)
        elif np.asarray(data.get('tracks_3d', ())).size:
            world = np.asarray(data['tracks_3d'], dtype='<f4').reshape(n, -1, 3)
            xy = np.asarray(data['tracks'], dtype='<f4').reshape(n, -1, 2)
            q = int(data.get('query_frame', 0))
            query_uv = xy[q]
            ij = np.rint(query_uv).astype(int)
            ij[:, 0] = np.clip(ij[:, 0], 0, w - 1)
            ij[:, 1] = np.clip(ij[:, 1], 0, h - 1)
            visibility = np.asarray(data['visibility'],
                                    dtype='<f4').reshape(n, -1)
            conf = np.asarray(data['track_confidence'],
                              dtype='<f4').reshape(n, -1)
            payload, desc = pack(
                dict(query_uv=query_uv,
                     query_rgb=rgb[q, ij[:, 1], ij[:, 0]],
                     world_xyz=world,
                     pixel_xy=xy,
                     visibility=visibility,
                     confidence=conf,
                     valid=(np.isfinite(world).all(axis=-1) &
                            (visibility >= .5)).astype('u1')))
            archive.writestr('tracks.bin', payload)
            tracks = dict(file='tracks.bin',
                          bytes=len(payload),
                          arrays=desc,
                          query_frame=q,
                          query_count=len(query_uv),
                          visibility_threshold=.5,
                          motion_mask_filter=None)
        scale = np.asarray(data.get('scale', 1), dtype=np.float64).reshape(-1)
        metric_scale = float(scale[0]) if scale.size else 1.0
        scene = dict(
            format='pi4_scene_v1',
            coordinates='metric_world',
            camera_convention='camera_to_world',
            image_size=[w, h],
            metric_scale=metric_scale,
            source=dict(
                source=data.get('source', 'uploaded images'),
                source_fps=float(data.get('source_fps', 0)),
                source_timestamps_s=np.asarray(
                    data.get('timestamps',
                             np.arange(n) / 10)).tolist(),
                source_frame_indices=np.asarray(
                    data.get('source_frame_indices', np.arange(n))).tolist(),
                source_files=list(data.get('source_files', [])),
                image_size=[w, h],
                resize='shared first-image aspect ratio; patch-aligned resize'),
            tracks=tracks,
            frames=frames,
            preview=dict(file='pc_preview.ply',
                         points=len(xyz),
                         bytes=len(ply),
                         confidence_threshold=.05,
                         sampling='random_without_replacement_after_filtering',
                         sampling_seed=20261114,
                         max_bytes=10000000,
                         depth_normal_edge=edge,
                         finite_points_per_frame=finite_counts,
                         eligible_points_per_frame=eligible_counts),
            viewer=dict(chunks=chunks,
                        max_points_per_frame=limit,
                        max_bytes=40000000,
                        bytes=sum(c['bytes'] for c in chunks),
                        bytes_per_point=20,
                        points=sum(f['count'] for f in frames),
                        sampling='random_without_replacement',
                        sampling_seed=20261114,
                        chunk_frames=8,
                        pointcloud_mode='confidence_filterable_preview',
                        confidence=dict(source='geometry_confidence',
                                        default_threshold=.05,
                                        depth_normal_edge=dict(
                                            edge, confidence_value=0)),
                        has_motion_mask=bool(motion.any()),
                        motion_mask_threshold=.5 if motion.any() else None,
                        motion_mask_dilation_pixels=5 if motion.any() else None,
                        motion_mask_encoding='native_bit_0_dilated_bit_1'
                        if motion.any() else None))
        archive.writestr('scene.json',
                         json.dumps(scene, indent=2, allow_nan=False) + '\n')


def load_pi4_scene_zip(path):
    """Read plugin or official Pi4 ZIPs without extracting files to disk.

    Points are packed into display rows, not reconstructed as dense pixel maps.
    Array offsets and sizes are checked before making independent owned copies.
    """
    import io
    import json
    import zipfile
    with zipfile.ZipFile(path) as archive:
        scene = json.loads(archive.read('scene.json'))
        if scene.get('format') != 'pi4_scene_v1':
            raise ValueError('Expected a pi4_scene_v1 archive')

        def unpack(record):
            payload = archive.read(record['file'])
            if len(payload) != record['bytes']:
                raise ValueError('Pi4 payload byte count mismatch')
            result = {}
            for key, desc in record['arrays'].items():
                dtype = np.dtype(desc['dtype'])
                shape = tuple(desc['shape'])
                offset, size = int(desc['offset']), int(desc['bytes'])
                if dtype.str not in ('<f4', '|u1') or any(
                        int(d) < 0 for d in shape):
                    raise ValueError('Unsupported Pi4 array layout')
                expected = dtype.itemsize
                for dimension in shape:
                    expected *= int(dimension)
                if offset < 0 or offset % 4 or size != expected or offset + size > len(
                        payload):
                    raise ValueError('Invalid Pi4 array bounds or alignment')
                result[key] = np.frombuffer(
                    payload,
                    dtype=dtype,
                    count=size // dtype.itemsize,
                    offset=offset).reshape(shape).copy()
            return result

        chunks = [unpack(c) for c in scene['viewer']['chunks']]
        frames = scene['frames']
        n = len(frames)
        w, h = map(int, scene['image_size'])
        if n == 0 or min(w, h) <= 0:
            raise ValueError('Invalid Pi4 scene dimensions')
        # Preserve the advertised grid when possible, padding only unused slots.
        if any(f['count'] > w * h for f in frames):
            raise ValueError('Pi4 point count exceeds image grid')
        points = np.full((n, h, w, 3), np.nan, np.float32)
        colors = np.zeros((n, h, w, 3), np.uint8)
        confidence = np.zeros((n, h, w), np.float32)
        motion = np.zeros((n, h, w), np.uint8)
        images, cameras = [], []
        for i, frame in enumerate(frames):
            arrays = chunks[frame['chunk']]
            start, count = int(frame['start']), int(frame['count'])
            if start < 0 or count < 0 or start + count > len(
                    arrays['position']):
                raise ValueError('Invalid Pi4 frame slice')
            for key, target in [('position', points), ('color', colors),
                                ('confidence', confidence), ('motion', motion)]:
                flat = target[i].reshape((-1, 3) if key in ('position',
                                                            'color') else (-1,))
                flat[:count] = arrays[key][start:start + count]
            cameras.append(frame['camera_to_world'])
            with Image.open(io.BytesIO(archive.read(frame['image']))) as image:
                images.append(np.array(image.convert('RGB')))
        cameras = np.asarray(cameras, dtype=np.float32)
        if cameras.shape != (n, 4, 4) or not np.isfinite(cameras).all():
            raise ValueError('Invalid Pi4 camera poses')
        local = np.einsum('nij,nhwj->nhwi',
                          np.linalg.inv(cameras)[:, :3, :3],
                          points - cameras[:, None, None, :3, 3])
        source = scene.get('source', {})
        data = dict(
            architecture='pi4',
            views=n,
            height=h,
            width=w,
            world_points=points,
            points=points.copy(),
            rgb=colors,
            input_images=images,
            display_valid=np.isfinite(points).all(axis=-1),
            confidence=confidence,
            display_confidence=confidence.copy(),
            motion_flags=motion,
            dynamic_mask=(motion & 1).astype(np.float32),
            depth=local[..., 2].copy(),
            cam2world=cameras,
            w2c=np.linalg.inv(cameras).copy(),
            intrinsics=np.empty((0, 4)),
            scale=scene.get('metric_scale', 1),
            depth_kind='Camera Z (sampled points)',
            coordinate_system='OpenCV: X right, Y down, Z forward; metric world',
            timestamps=np.asarray(
                source.get('source_timestamps_s',
                           np.arange(n) / 10)),
            source_frame_indices=np.asarray(
                source.get('source_frame_indices', np.arange(n))),
            source_fps=source.get('source_fps', 0),
            source=source.get('source', 'Pi4 ZIP'),
            pi4_scene=scene)
        if scene.get('tracks'):
            tracks = unpack(scene['tracks'])
            data.update(pi4_tracks=tracks,
                        query_frame=scene['tracks']['query_frame'],
                        tracks=tracks['pixel_xy'],
                        tracks_3d=tracks['world_xyz'],
                        visibility=tracks['visibility'],
                        track_confidence=tracks['confidence'])
        return data
