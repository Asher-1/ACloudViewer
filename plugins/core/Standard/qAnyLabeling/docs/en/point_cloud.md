# 3D Point Cloud Annotation

<p align="center">
  <img src="https://raw.githubusercontent.com/CVHub520/X-AnyLabeling/52017c623014d5c8f23bce90761d9f1df9a8a9e1/assets/resources/pointcloud/pointcloud-3d-seg.png" alt="3D Point Cloud Workspace">
</p>

## Overview

The X-AnyLabeling point cloud workspace supports per-point semantic and instance annotation. Semantic labels identify classes such as vehicles and roads; instance labels distinguish individual objects within a class. You can edit and review frames, use camera images for reference, and save labels that map directly to the original points.

## Prepare your data

The workspace accepts `*.bin`, `*.ply`, and `*.pcd` point clouds.

| File | Requirements |
| --- | --- |
| `.bin` | No header. Each point contains X, Y, Z, and intensity as four little-endian float32 values, totaling 16 bytes. Convert XYZ-only BIN files before importing. |
| `.ply` | PLY 1.0 in ASCII, little-endian binary, or big-endian binary format. The `vertex` element must include `x`, `y`, and `z`; `intensity` is optional. RGB coloring requires `red`, `green`, and `blue` properties, all declared as uchar/uint8. List properties are not supported on vertices. |
| `.pcd` | PCD v0.5/v0.7 with ASCII, binary, or binary-compressed data. `x`, `y`, and `z` are required; `intensity` and packed `rgb`/`rgba` are optional. |
| `.label` | Optional existing labels: one little-endian uint32 value per point. The number and order of labels must match the point cloud. See “Saving and output” below. |

> [!NOTE]
> - Point clouds must not be empty, and coordinates must not contain NaN or infinity.
> - Convert other formats, such as LAS and LAZ, before importing. Intensity and RGB coloring are available only when the corresponding data is present.
> - The workspace requires a working OpenGL display environment. If rendering is unavailable, check your graphics driver and, if applicable, your remote desktop's OpenGL support.

Organize a sequence as shown below. The `labels` and `images` directories and the two JSON files are optional.

```text
dataset/
├── velodyne/
│   ├── 000000.bin  # or 000000.ply, 000000.pcd
│   └── 000001.bin  # or 000001.ply, 000001.pcd
├── labels/
│   ├── 000000.label
│   └── 000001.label
├── images/
│   ├── 000000.png
│   └── 000001.png
├── classes.json
└── calibration.json
```

In the “Point clouds” step of “Create task”, select the directory that contains the BIN/PLY/PCD files. If it contains a `velodyne` subdirectory, that subdirectory is used instead. Files are sorted in natural order (numbers compare by value, so `2.bin` comes before `10.bin`); zero-padded names such as `000000.bin` keep the same order. Other subdirectories are not searched recursively.

Labels are read from the annotation directory chosen in the same step when one is set, otherwise from next to the point cloud, otherwise from the dataset's `labels` directory. Frames without labels start with all label values set to zero. Import a class file with “Load classes” in the first step of “Create task”; placing it next to the data does not load it automatically.

## Quick start

1. Click “Point Cloud” (the coordinate axes icon) in the main window's left toolbar. You do not need to load an image first.
2. Click “Create task”, choose the task type, and add classes with “New class” or import a class file with “Load classes”. Select the directory that contains the point clouds and, optionally, an output directory. To preserve existing labels, choose a different output directory before editing.
3. Add camera image directories and calibration files if you need them, then create the task. In the “Classes” panel, select the class you want to annotate.
4. Select “Assign semantic”. Press B to paint with the brush, or P to draw a polygon and Enter to finish it. Completing a selection applies the annotation immediately.
5. To distinguish individual objects, switch to “Create instance” and select an object you have already assigned to that class. Each completed selection creates a new instance. Use “Add to current instance” to extend an existing one.
6. Wait for autosave and check the status at the bottom of the window. Press A/D to move to the previous/next frame. After reviewing a frame, right-click it in the frame list and choose “Mark as reviewed”.

> [!WARNING]
> Edits are automatically written to the current label file. Back up existing labels or change the output directory before editing if you need to preserve the originals. “Discard” does not undo changes that have already been autosaved.

## Workspace and tools

| Area | Purpose |
| --- | --- |
| Top file toolbar | “Create task”, “Upload” and “Export” annotations, and “Save as” to save a copy of the current frame's annotations. Keyboard shortcuts and help are on the right. |
| Left frame list | Navigate frames and check label file and review status. A check mark indicates that a label file exists; the circular indicator shows review status. Hover over a frame to see its point cloud and label paths. |
| Central viewport and its toolbar | Inspect the point cloud and choose a selection tool, annotation operation, depth selection mode, and coloring mode. |
| Right Classes and Instances panels | Manage classes, select annotation targets, control visibility, and locate or merge instances. Point counts cover the entire frame. |
| Bottom status bar | Check total and visible point counts, save status, and operation feedback. |

Use the buttons in the side panel headers to collapse the panels, or drag the dividers to resize them. Hover over a tool icon to see its name.

| Tool or action | Usage |
| --- | --- |
| Browse — V | Drag with the left or middle mouse button to pan, drag with the right button to rotate, and scroll to zoom. |
| Brush — B | Paint with the left mouse button; releasing it applies the current annotation operation. Ctrl+scroll adjusts the brush radius. |
| Polygon — P | Left-click to add vertices. Press Enter, double-click, or click the starting vertex to close the polygon and apply the operation; Esc cancels. While drawing, use Ctrl+left-drag to pan and scroll to zoom. Rotating cancels an unfinished polygon. |
| Fit all points — F | Fit the entire frame in the viewport. Top, Front, and Side view change the viewing direction; Reset view restores the initial direction and fits the cloud. |
| Undo/Redo | Undo or redo point label edits in the current frame. See “Keyboard shortcuts” at the top right for your platform's bindings. Switching frames clears the frame's undo history. |
| Through selection | When off, select only surface points visible from the current viewpoint. When on, select points at all depths within the selection area. Points hidden by display filters are still excluded. |
| Semantic/Intensity/RGB/Instance | Color points by class, intensity, original color, or instance. These modes affect display only. Instance mode dims points that have no instance. |
| Point size | Set the displayed point size from 1 to 10 pixels. This is separate from the brush radius. |
| A/D or PgUp/PgDown | Move to the previous/next frame. First click the point cloud viewport, frame list, or camera view to give it keyboard focus. |

## Annotate points

Select a class or instance, choose an operation, then select points with the brush or polygon tool. Changing the tool, class, or annotation operation cancels any unfinished selection.

| Operation | Behavior and requirements |
| --- | --- |
| Assign semantic | Assign the current class to the selected points. Changing a point's class clears its instance ID; repainting it with the same class preserves the instance. Class 0 clears both semantic and instance labels. |
| Create instance | Create an instance from selected points that already belong to the current nonzero class. Other classes and unlabeled points are excluded. Transferring points from existing instances requires confirmation. |
| Add to current instance | Select the target in the instance list, then select additional points of the same class. Transferring points from other instances requires confirmation. |
| Remove from current instance | Remove selected points from the current instance while retaining their semantic class. |
| Split current instance | Move part of the current instance into a new instance. The selection must include some, but not all, of its points. |
| Merge into current instance | Use Ctrl/Shift to select multiple instances of the same class, then click Merge into current instance. The current row is the target whose ID is retained. |
| Delete instance | Use the delete button on the instance row to clear the instance ID from all its points, retaining their semantic class. |
| Lock class or instance | Click the lock icon on a class or instance row. Points of a locked class or instance are not painted and cannot be edited or deleted until it is unlocked. Lock all classes in the panel header toggles every class. |

Class definitions are fixed when the task is created; to change them, create the task again. Labels whose class ID has no definition keep their ID and are listed as “Class <ID>” with an automatically assigned color. ID 0 is reserved for unlabeled points. Class definition changes are not part of the point label undo history.

Class checkboxes control class visibility. In the instance list, selecting a row chooses an operation target, while checking a row isolates that instance for display. With the instance visibility switch on, checking one or more instances shows only those instances; clearing all instance checkboxes restores the full view, subject to class visibility. Turning the instance visibility switch off shows only points without an instance. “Locate instance” fits the current instance in the viewport.

Brush and polygon operations exclude hidden points. Deleting an instance or merging instances applies to all affected points in the current frame, including hidden ones. Use polygons for broad regions and a small brush for edges. In dense or occluded scenes, isolate the relevant classes or instances and inspect them from several angles. Use Through selection when you intend to include both front and back layers.

## Saving and output

Edits are autosaved after approximately 350 milliseconds of inactivity. The workspace also attempts to save before switching frames or exiting the application; if saving fails, you can choose Save, Discard, or Cancel. Closing the point cloud window only hides it. Reopening it during the same application session restores its current state.

The annotation output directory is chosen in the “Point clouds” step of “Create task”; when it is left blank, labels are saved next to the point clouds. When a later frame has no label file in the output directory, the workspace loads its existing labels from the original location and then saves to the output directory. “Save as” saves the current frame's labels to another file; when its name differs from the point cloud's, the workspace asks whether to keep that association when reopening.

| Output | Contents |
| --- | --- |
| Per-frame `.label` | No header; one little-endian uint32 per point, or 4 bytes. The lower 16 bits hold the semantic ID and the upper 16 bits hold the instance ID: `label = (instance_id << 16) \| semantic_id`. Semantic ID 0 means unlabeled; instance ID 0 means no instance. Both IDs range from 0 to 65535. |
| Class definitions JSON | Class IDs, names, and colors. Include this file when sharing labels. It contains neither point coordinates nor an instance list. |

Label files always contain labels for every point in the frame, regardless of visibility or filtering. The original point cloud file is not modified. Do not reorder, remove, or insert points after annotation, as this breaks the correspondence with the labels. An instance is identified by its class ID and instance ID together; a matching instance ID does not imply the same object across classes or frames.

Classes are defined in the first step of “Create task”: click “New class” to add one or “Load classes” to import a class file, which replaces all classes of the task. Click “Save labels” to save the current classes as a JSON file. Importing definitions does not remap existing point labels. In the format below, `version` must be 1, IDs must be unique, and colors use `#RRGGBB`. Segmentation classes are stored under `segmentation` and must include ID `0`; detection classes are stored under `detection` and cannot use ID `0`:

```json
{
  "version": 1,
  "segmentation": {
    "classes": [
      {"id": 0, "name": "Unlabeled", "color": "#808080"},
      {"id": 10, "name": "Vehicle", "color": "#6496F5"},
      {"id": 40, "name": "Road", "color": "#FF00FF"}
    ]
  }
}
```

“Reviewed” status is stored locally, not in the `.label` file. Marking the current frame as reviewed saves it first. File changes can invalidate the review status. Neither autosave nor the presence of a label file means a frame has been reviewed.

## Camera image assistance

Add camera images in the “Camera images” step of “Create task”: click “Add camera” and select an image directory. Images are matched to point clouds by filename without the extension: for example, `000000.bin` matches `000000.png`. PNG, JPEG, and other formats supported by your Qt installation can be used. Subdirectories are not searched. Each image base name must be unique within the directory: `000000.png` and `000000.jpg` cannot coexist there. A message appears when a frame has no matching image.

With only an image directory, a reference image appears at the top right. To overlay projected points, also select a calibration JSON file for that camera. Drag with the left mouse button to pan the image and scroll to zoom; double-click or click “Fit image” to fit it to the view. “Projected points” toggles the overlay, which follows the point cloud's colors and visibility filters. The image is for visual reference; you cannot select or edit point labels directly in it.

Calibration uses an X-AnyLabeling-specific JSON format. The same calibration applies to one camera throughout the sequence. All fields below are required; additional fields are rejected.

| Field | Definition |
| --- | --- |
| `schema_version` | Integer `1`. |
| `image_size` | `[width, height]` in pixels. Both values must be positive integers and match the actual image dimensions. |
| `camera_model` | Must be `"pinhole"`. |
| `camera_matrix` | 3×3 intrinsic matrix: `[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`. Focal lengths must be positive; fx, fy, cx, and cy are expressed in pixels. |
| `T_pointcloud_to_camera` | 4×4 rigid transform from point cloud coordinates to the target camera coordinates. The upper block contains rotation R and translation t; the last row is `[0, 0, 0, 1]`. R must be orthogonal with determinant +1. |
| `distortion_model` | `"none"` or `"opencv5"`. |
| `distortion_coefficients` | `[]` for no distortion. For `opencv5`, exactly `[k1, k2, p1, p2, k3]`: three radial and two tangential distortion coefficients. |

Matrices are stored as arrays of rows and applied to column vectors: `X_camera = R × X_pointcloud + t`. Input points use the original coordinates in the point cloud file. In the target camera frame, X points right, Y down, and Z forward. The pixel origin is at the top left, with u increasing to the right and v downward. Translation and point coordinates must use the same length unit. The workspace does not swap axes, convert units, or invert the transform automatically. All matrix entries and distortion coefficients must be finite.

For original, distorted images, supply the corresponding intrinsics, extrinsics, and five distortion coefficients. For undistorted or rectified images, use the intrinsics and camera coordinate frame for the processed images, and set `distortion_model` to `"none"`; do not reapply the original distortion. Projection transforms points into camera coordinates, normalizes them, applies distortion, and maps them to pixels using the intrinsics. Points behind the camera or outside the image are excluded. An image size mismatch disables projection while leaving the reference image visible; intrinsics are not rescaled automatically.

The repository includes a matching [point cloud](https://github.com/CVHub520/X-AnyLabeling/blob/52017c623014d5c8f23bce90761d9f1df9a8a9e1/assets/pointcloud/segmentation/2011_10_03_drive_0042_sync/velodyne/0000000000.bin), [image](https://raw.githubusercontent.com/CVHub520/X-AnyLabeling/52017c623014d5c8f23bce90761d9f1df9a8a9e1/assets/pointcloud/segmentation/2011_10_03_drive_0042_sync/image_02/0000000000.png), and [calibration JSON](https://github.com/CVHub520/X-AnyLabeling/blob/52017c623014d5c8f23bce90761d9f1df9a8a9e1/assets/pointcloud/segmentation/2011_10_03_drive_0042_sync/calibration.json). Create a task on the sample BIN, add `assets/pointcloud` as a camera image directory, and select its `calibration.json` to view the overlay. The calibration below applies only to the camera used for this sample:

```json
{
  "schema_version": 1,
  "image_size": [1241, 376],
  "camera_model": "pinhole",
  "camera_matrix": [
    [718.856, 0.0, 607.1928],
    [0.0, 718.856, 185.2157],
    [0.0, 0.0, 1.0]
  ],
  "T_pointcloud_to_camera": [
    [0.00042768023855836203, -0.9999672484946015, -0.008084491683471012, 0.047953978595318754],
    [-0.007210626507497482, 0.008081198471645075, -0.9999413164503825, -0.0551710332087719],
    [0.9999738645903279, 0.00048594858103900374, -0.007206933692422334, -0.28841710386859104],
    [0.0, 0.0, 0.0, 1.0]
  ],
  "distortion_model": "none",
  "distortion_coefficients": []
}
```

Each configured camera keeps one fixed calibration for the whole sequence; several cameras can be configured and switched with the camera panel. Per-frame extrinsics, fisheye and other distortion models, and direct import of KITTI calibration text files are not supported. You must ensure that images and point clouds correspond to the same frame: matching is by filename, without time synchronization. The overlay is a visual aid and does not determine whether points are occluded by real objects in the image. After restarting the application, add the cameras again when creating the task.

## Camera panel

The `Camera image` view has a panel of its own. Drag with the left mouse button to pan; scroll to zoom around the cursor (×1.2 per step, from 2% to 3200%); double-click or click `Fit image` to fit the image. `Previous camera` / `Next camera` switch between the configured cameras, and the arrow keys do the same when more than one camera is configured.

- **Projected points**: overlays the points through the calibration file. The tooltip reports a missing calibration file or an image size that does not match the calibration.
- **Projected 3D boxes**: overlays the cuboids of the frame.
- **Projection settings**: `Color` (`Depth` near → far ramp or `Point cloud colors`), `Point size` (1–7 px, default 1 px) and `Opacity` (0–100%, default 65%), each with a reset button. The values are stored under `qAnyLabeling/pointcloud/camera_overlay`.

The “Camera images” step of the Create task wizard embeds this configuration form: `Add camera` appends an entry with its image directory and calibration file, the remove button deletes one, and the preview cycles one thumbnail from each configured directory. The wizard validates every entry before the task is created; an error names the failing camera.


## 3D Point Cloud Detection

Detection tasks use 3D bounding boxes to annotate an object's class, position, size, and orientation.

![Point cloud detection workspace](https://raw.githubusercontent.com/CVHub520/X-AnyLabeling/52017c623014d5c8f23bce90761d9f1df9a8a9e1/assets/resources/pointcloud/pointcloud-3d-det.png)

### Sample Data

The repository includes a [minimal KITTI 3D detection sample](https://raw.githubusercontent.com/CVHub520/X-AnyLabeling/52017c623014d5c8f23bce90761d9f1df9a8a9e1/assets/pointcloud/detection/KITTI_3D_det) based on training frame `000008`. It contains 122,555 points, one image from the left color camera, and six Car boxes.

```text
assets/pointcloud/detection/KITTI_3D_det/
├── velodyne/000008.bin           # Original XYZI point cloud
├── labels/000008.cuboids.json    # Boxes in the workspace format
├── image_02/000008.png           # Matching camera image
├── calibration.json             # Calibration for image_02
└── source/
    ├── calib/000008.txt          # Original KITTI calibration
    └── label_2/000008.txt        # Original KITTI labels
```

To load the existing boxes, configure a task as follows:

1. Select **Det** and load the shared [class file](https://raw.githubusercontent.com/CVHub520/X-AnyLabeling/52017c623014d5c8f23bce90761d9f1df9a8a9e1/assets/pointcloud/pointcloud_classes.json). The detection classes are Car, Pedestrian, and Cyclist; this frame contains only Car objects.
2. Set the point cloud directory to `assets/pointcloud/detection/KITTI_3D_det` and the annotation output directory to its `labels` directory.
3. Add a camera with `image_02` as its image directory and `calibration.json` as its calibration file. Create the task to view the overlays.

For additional frames, use the same filename stem for the point cloud, boxes, and image, such as `000009.bin`, `000009.cuboids.json`, and `000009.png`. Camera data is optional if you only need to annotate point clouds.

KITTI detection data provides separate calibration for each frame. Before sharing one calibration file across multiple frames, verify that their camera parameters match; otherwise, configure separate tasks.

**Conversion details**

The point cloud and image are unchanged. The boxes and calibration have been converted to the workspace format:

- Original boxes use the rectified camera coordinate system, with their position at the bottom-face center. Subtract half the box height along the camera Y axis to obtain the box center, then apply the inverse of `R0_rect × Tr_velo_to_cam` to transform it into point cloud coordinates.
- `size` is stored as `[length, width, height]`. Orientation is transformed into point cloud coordinates and stored as XYZ Euler angles in radians.
- Camera intrinsics come from the left 3×3 block of `P2`. Its translation component is incorporated into the extrinsics so that projection remains equivalent to `P2 × R0_rect × Tr_velo_to_cam`.
- `DontCare` regions do not produce 3D boxes. Occlusion values 1 and 2 become `occluded: true`; values 0 and 3 become `false`. The original TXT file retains the full occlusion state, truncation values, and 2D boxes.

**Data sources**

The sample comes from [KITTI 3D Object Detection](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d), by Andreas Geiger, Philip Lenz, and Raquel Urtasun. The associated paper is *Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite* (CVPR 2012). The original files are taken from the official archives:

| Archive | Original file |
| --- | --- |
| [data_object_velodyne.zip](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_velodyne.zip) | `training/velodyne/000008.bin` |
| [data_object_image_2.zip](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_image_2.zip) | `training/image_2/000008.png` |
| [data_object_calib.zip](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_calib.zip) | `training/calib/000008.txt` |
| [data_object_label_2.zip](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_label_2.zip) | `training/label_2/000008.txt` |

The KITTI data and converted annotations are licensed under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). See the [official KITTI copyright notice](https://www.cvlibs.net/datasets/kitti/index.php).

### Creating Objects

1. Select a class in the **Labels** panel on the right.
2. Move the pointer over the 3D canvas, press `N` or click the draw-box button, and position the preview box over the target.
3. **Double-click the left mouse button** to create the object. Alternatively, drag a rectangle in the top, side, or front view below the canvas to create a box, then adjust its dimensions along the remaining axis.
4. Check the box from all three views and adjust it to fit the object. Press `Esc` to cancel an unfinished drawing.

### Editing Objects

Select a box in the 3D canvas or the **Objects** list on the right, then press `G` to focus on it. The three views below the canvas align with the selected box's local axes, making it easier to check its position, size, and orientation.

| Action | Method |
| --- | --- |
| Move | Drag the box in one of the three views, or use the arrow keys for small adjustments. |
| Resize | Drag the square handles along the box edges. |
| Rotate | Drag a rotation handle. Hold `Shift` to rotate in 15° increments. |
| Edit exact values | Right-click in the Objects list and select **Edit object** to set the class, center coordinates, dimensions, rotation angles, and occlusion state. |
| Fit to enclosed points | Right-click and select **Fit to points** to tighten the box around the points currently inside it while preserving its orientation. Make sure the box covers the entire object first. |

The top, side, and front views show the box's local X/Y, X/Z, and Y/Z planes, respectively. Hover over a view to reveal its expand button in the upper-right corner. Click to enlarge the view, and click again to restore it.

By default, points in these views are cropped to the selected box's depth range to reduce interference from points in front of or behind it. Turn off **Crop depth to selected cuboid** to show surrounding points.

### Managing Objects

| Action | Method |
| --- | --- |
| Duplicate an object | Press `Ctrl+D` to create a slightly offset copy, then move it to the target position. |
| Reuse a box in another frame | Press `Ctrl+C`, switch to another frame, and press `Ctrl+V`. Check its position and dimensions afterward. |
| Delete | Select a box and press `Delete`, or click the delete icon in its object row. |
| Lock | Click the lock icon for a class or object to prevent accidental edits. Unlock it before editing. |
| Show or hide | Use the eye icons in class or object rows, or in the panel header, to control visibility for individual objects or an entire class. |
| Undo and redo | Use the toolbar buttons or the corresponding shortcuts. |

Pasting into another frame reuses the box's properties; it does not track the object automatically. Check each frame individually. Object IDs distinguish boxes within the current frame.

### Camera Image Assistance

When camera images are configured for a task, the matching image appears in the upper-right corner. With a calibration file, you can also overlay the point cloud and 3D boxes to check object positions.

Images and point clouds are matched by filename stem: for example, `000000.bin` matches `000000.png`. Configure an image directory and calibration file for each camera, then use the arrows in the camera panel to switch cameras. Scroll to zoom the image; drag the panel's lower-left corner to resize it. Calibration is not required to view images without overlays.

### Importing and Exporting Annotations

The **Upload** and **Export** buttons in the top toolbar support three detection annotation formats, all packaged as ZIP files:

| Format | Annotation structure |
| --- | --- |
| **Datumaro 3D** | `annotations/*.json` uses `cuboid_3d` annotations for box positions, rotations, and dimensions. X-AnyLabeling exports `annotations/default.json`. |
| **Kitti Raw Format** | `tracklet_labels.xml` stores boxes and frame information. X-AnyLabeling also exports `frame_list.txt` and `dataset_meta.json`. |
| **Sly Point Cloud Format** | `meta.json` defines classes, `ds0/ann/*.pcd.json` stores per-frame objects and boxes, and `key_id_map.json` stores key mappings. |

**Import annotations:**

1. Click **Upload**, select an annotation ZIP, and choose its format.
2. Review the frame count, object count, and number of objects to be replaced, then confirm the import.
3. Check the boxes' positions, dimensions, orientations, and classes in each frame.

Imported class names must exist in the current task. If classes are missing, reconfigure the task before importing. Frames are usually matched by filename. Formats that provide only frame indices are matched against the current sequence order, so keep filenames and frame ordering consistent.

> [!IMPORTANT]
> Importing replaces all detection boxes in matched frames, including locked boxes. Unmatched frames and point-level segmentation annotations are left unchanged. Back up your annotation files first if you need to preserve existing results.

**Export annotations:**

1. Click **Export** and choose a ZIP destination and format.
2. Optionally select **Save images** to include point clouds and linked camera images. Point clouds are converted to PCD.
3. Click **OK** to export.

Export includes all frames in the file list on the left. These formats export detection boxes; point-level segmentation results are stored in `.label` files. Kitti Raw export writes each box as a single-frame tracklet and does not create tracking relationships across frames.

### Bounding Box File Format

Annotations are saved automatically to a `.cuboids.json` file with the same filename stem as the point cloud: for example, `000000.bin` uses `000000.cuboids.json`. Click **Save as** in the top toolbar to save a separate copy of the current frame's annotations.

The file uses UTF-8 JSON:

```json
{
  "version": 1,
  "type": "pointcloud-cuboids",
  "point_cloud": "000000.bin",
  "cuboids": [
    {
      "id": 1,
      "class_id": 1,
      "center": [5.0, 2.0, 0.8],
      "size": [4.5, 1.8, 1.6],
      "rotation": [0.0, 0.0, 0.5],
      "occluded": false,
      "locked": false
    }
  ]
}
```

| Field | Definition |
| --- | --- |
| `version` / `type` | Currently `1` / `pointcloud-cuboids`. |
| `point_cloud` | Original point cloud filename, including the extension. Must match the point cloud when loading. |
| `cuboids` | Array of detection boxes for the current frame. Empty if there are no objects. |
| `id` | Object ID, unique within the current frame, in the range 1–65535. |
| `class_id` | Detection class ID in the range 1–65535, corresponding to the class file. |
| `center` | Box center `[x, y, z]` in the original point cloud coordinate system. |
| `size` | Dimensions along the box's local X, Y, and Z axes, in the same units as the point cloud. Each value must be at least 0.01. |
| `rotation` | `[rx, ry, rz]` in radians, with rotation matrix `Rx(rx) × Ry(ry) × Rz(rz)`. The object editor displays and accepts angles in degrees. |
| `occluded` | Boolean indicating whether the object is occluded. |
| `locked` | Boolean indicating whether the object is locked. |

Keep the **original point clouds, per-frame `.cuboids.json` files, and class file** when sharing annotations or continuing your work. Reload the corresponding point clouds and annotation output directory to edit existing annotations.
