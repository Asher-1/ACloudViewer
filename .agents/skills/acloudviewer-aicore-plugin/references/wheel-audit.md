# Wheel option dispositions and open audit items

Read when adding or changing a task's Python options, when a native setter
appears absent from the wheel, or when judging sample-menu and plugin parity.
The normative contract stays in [python-wheel.md](python-wheel.md); this file
holds the per-family dispositions and the still-open audit items so the contract
does not carry a growing inventory.

## Native option audit disposition

A setter absent from the facade is not automatically missing: record its
semantic route or a concrete native-only reason, and keep installed-wheel tests
on the user-facing path.

| Native option family | Wheel disposition |
|---|---|
| D-FINE `class_filter` | Session `set_class_filter()` plus the detection call's class selection. |
| InstantMesh `steps`, `seed`, `guidance`, `grid_res`, `grid_scale`, `texture_res`, `bake_texture` | Per-call `generate()` controls (one mesh run). `capture_dir` stays native-only for parity tensor capture. |
| MultiViewRecon `island_off` | Native-only DUMP-build diagnostic for an island-offset A/B; not a release inference control. |
| QuerySplat `tto_steps`, `tto_snapshot_steps`, `tto_snapshot_dir` | Bound on `QuerySplatSession`; no-argument `run_tto()` uses the configured count. Snapshots need an existing directory and are opt-in. `dump_dir` remains a parity tensor dump. |
| SAM3D strict SS attention, portable Gaussian attention, Philox blocks, MoGe cache disable | Bound via `Sam3DSession`, exposed by `sam3d_inference.py`; use non-default combinations in installed-wheel model tests. `noise_dir`, `conditions_out`, `pbr_frozen_input` stay upstream parity/replay fixtures. |
| VLX Seek `precision` / `models_dir`; WeVisOne `size`, precision fields / `models_dir` | Recipes resolve exact catalog files and pass those paths to the session; directory/precision setters are native path-resolution conveniences. Catalog recipes select published variants so asset identity and digest stay explicit. |
| YOLO `mask_upsample` | Covered by the richer `mask_policy` (nearest, bilinear logits, bilinear probabilities); add no overlapping flag. |
| SAM `original_sam_input_height` | Bound on `SamSession`, exposed by `sam3_inference.py`. Preserve native default and range: it changes affine preprocessing and must reach the native model-family restriction, not be treated as diagnostic-only. |
| Native diagnostic controls | `profile_logging` (Depth), tap/stage/internal dumps (Gaussian, GKD, Lingbot, OpenPCDet, QuerySplat, VLX Seek, WeVisOne), log levels (GKD, MultiViewRecon, QuerySplat, VLX Seek, WeVisOne, YOLO), TRELLIS timing, YOLO op-retention/profiling — native probe/debug only. They capture tensors, timings or backend internals, not inference results; keep them out of the product session API unless a supported Python workflow needs them. |

## Open audit items

- The PP-OCR real-document table bundle has 100 verified selectable pages; the
  FriendsFaces video is selectable by YOLO. FreeSplatter's face capture and
  selection workflow remains open for the Gaussian example.
- Open: ETH3D's full scene menu, LingBot scenes and videos, and Monstree need
  pinned catalog entries and real group/sequence consumers, not extra
  `--list-samples` filenames.
- Oxford and University sky-mask bundles have verified catalog members and the
  LingBot example accepts them, but the wheel's OpenCV linear resize differs
  from the Qt plugin's smooth scaling on sparse mask edges; native preprocessing
  and end-to-end numerical parity still need alignment. Non-Pi4 video consumers
  and replay need real plugin comparisons, distinct from the seven-clip Pi4
  selection and focused CPU/Vulkan mouse/replay checks — neither establishes
  full-clip upstream accuracy.
