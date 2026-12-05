# qAnyLabeling Upstream Parity — TODO Export

Exported from the active Quest todo list on 2026-11-30.
Plan file: `~/.config/Qoder/SharedClientCache/cache/plans/qanyLabeling_全页面布局上游对齐_b60b419e.md`
(state: Executing). Scope: align `plugins/core/Standard/qAnyLabeling` with
upstream X-AnyLabeling-GGML `52017c62` (v4.3.4), Point Cloud area.
Gap map: `plugins/core/Standard/qAnyLabeling/tests/upstream_pointcloud_test_map.json`
(current: 368 rows — 220 covered / 109 adapted / 31 gap / 8 excluded).

## In Progress

### Continuation v668-v680: exact YOLO-NAS reuse and current backend evidence

- The three original YOLO-NAS checkpoints now use **18 existing owners**:
  the D-FINE converter, graph executor, catalog, public API, shared assets,
  formal probe and qAnyLabeling workflow. All **743 original float tensors**
  are retained bitwise. The inventory declares **140/204** checkpoint matches,
  still PARTIAL; this is not complete migration or acceptance.
- The isolated CPU gate passes **54/54 process attempts** for 27 source
  scenarios. The current frozen Qt6 runtime also passes the formal **27/27**
  CPU matrix, two attempts per scenario, with unchanged runtime/source and
  execution identities. Qt5 CPU, both GPU backends and repeated UI acceptance
  remain pending. NAS artifacts remain local because their upstream license
  does not permit unrestricted redistribution.
- The serialized queue completes the exact YOLOv7 **9/9 Vulkan** and **9/9
  CUDA** matrices. The other existing queue entries retain **307 rows per
  backend** in total; a separate NAS gate adds 27 rows per backend only after
  its CPU proof and an idle queue boundary. Running or waiting rows are open.
- Both owning builds select **94 UI/catalog/backend cases**, three repeats.
  Their initial run exposes the obsolete qYOLO assumption that every source
  conversion has an empty download URL. The correction checks the exact pinned
  URL for 122 published recipes and retains six unpublished local recipes;
  it does not change model qualification or accuracy thresholds. The failed
  run remains preserved, and the corrected helper gets a focused dual-Qt check
  before the complete repeated matrix.
- The landed runner passes **186/186** checks and strict plugin boundaries
  pass. RAM/RAM++ source inspection compares original checkpoints with the
  existing GGUF/AICore owner before any implementation change. Cleanup remains
  **128.739 GiB** reclaimed, about **148 GiB** available; both TODO files remain
  necessary until the full migration and remaining acceptance gaps close.
  Evidence under `build_app/Testing/parity-continuation/model-port-inspection/`:
  `yolonas-v668-cpu-matrix/`, `yolonas-v672-integration/`,
  `yolonas-v677-native/qt6-receipt.json`, `gpu-v673-patched/`,
  `regression-v676-nas/`, `publication-v679-helper/`, and `gpu-v680-nas/`.

### Continuation v663-v664: current builds and additional exact-source work

- The combined YOLOX and YOLOv5 classification integration has landed in
  **22 existing owners**. The current pinned inventory declares **137/204**
  checkpoint matches; this remains PARTIAL and does not count as acceptance.
- v654 now selects **91 cases per Qt major**, including the new classifier,
  for three repetitions. The source-identity gate rejected an earlier build
  after two catalog files were formatted and published-asset test expectations
  changed during compilation. Failed attempts are preserved; both owning builds
  are repeated against unchanged current sources. Qt6 has entered testing.
- The current frozen Qt6 runtime passes all **9/9 YOLOX** and **6/6 YOLOv5
  classification** formal CPU scenarios, each with two process attempts and
  unchanged runtime/source identities. Qt5 native CPU now schedules **192 rows**;
  the serialized Vulkan/CUDA queue retains **307 rows per backend** across eight
  explicit source proofs. Queued or running gates are not passes.
- v663 inspects all three original YOLO-NAS exports and prepares an isolated
  existing-owner conversion/runtime candidate. Its BGR input, size-minus-four
  rescale, centered padding and float-NMS-before-integer-xywh semantics come from
  the pinned source adapter. The first probe exposed the missing single-image
  input declaration, fixed in v664; no numerical qualification is claimed yet.
- Cleanup remains **128.739 GiB** reclaimed, with approximately **160 GiB**
  currently available. Active snapshots, reference assets and failure evidence
  remain preserved. Complete migration, remaining accuracy failures, three
  backends and aggregate/UI acceptance remain open; both TODO files are needed.
  Evidence: `regression-v654-yolox/source-change-rebuild.json`,
  `yolox-v657-qt6-source/qt6-receipt.json`, and `yolonas-v663-inspection/`.

### Continuation v659-v662: exact classification and explicit SAM2 queue ownership

- Local grounding v543 completes **23/23** CPU scenarios. The nine later
  SAM2 Tiny/Small/Base-plus prompts remain separate source gates: v661's tiny
  rerun passes **3/3**, with the first closure-copy failure retained. The GPU
  queue now names these four proofs separately and retains all **301 rows per
  backend**; no scenario or accuracy bound is removed.
- The YOLOv5s classification candidate consumes all **66 original parameters**
  through the existing YOLO graph and public classification API. F32 and F16
  each pass six input cases in two processes, checking all 1000 probabilities,
  exact upstream labels/flags, and repeated-forward stability. Ordinary Q8 and
  a final-convolution F16 recipe both flip Zidane's top label and remain
  rejected; their original reports are retained. Only F32/F16 are prepared.
- The existing eight-owner integration adds six formal source rows and one
  existing classification UI registration. Its isolated runner passes
  **186/186** checks. Landing, dual-Qt verification, CUDA/Vulkan qualification
  and model publication remain pending. No extra inference runtime is added.
- Obsolete v634 UI repeats retire only after their active first round finishes,
  preserving its results and runtime. The latest complete UI matrix still
  requires three rounds on each Qt major. Full 204-config migration remains
  open; both TODO files are retained. Cleanup remains **128.739 GiB** reclaimed.
  Evidence: `yolov5-cls-v659-inspection/`, `sam2-v661-tiny-native/`,
  `gpu-v655-patched/grounding-split-review.json`, and `retirement-v658/`.

### Continuation v648-v657: current source qualification and queued integration

- The scoped Qt6 depth gate completes **38/38** CPU source scenarios with two
  process attempts per row and unchanged runtime/source artifacts. This covers
  the exact V1/V2 large checkpoints; CUDA/Vulkan acceptance remains pending.
- v588 completes **177/177** native-owner CPU source scenarios. v652 extends
  the existing runner assertions for YOLOX's nine consumers and passes
  **186/186** checks. The initial isolated runner omitted its native runtime;
  its failed log remains, and the corrected fixture uses the frozen library.
- YOLOX v648 passes **9/9** CPU scenarios, each twice, with explicit zero-object
  handling for two negative images. v649's formal conversion preserves all
  **174 tensors bitwise**. Its reviewed 18-owner change reuses the D-FINE
  public API, graph executor, converter, catalog, shared assets and existing
  UI controls. Main-tree landing waits until both active compiler snapshots
  are frozen; no model publication is claimed.
- v654 prepares **90 cases per Qt major, three repeats**, including the new
  YOLOX workflow. v656 prepares the expanded **186-row** native CPU matrix;
  v657 prepares all nine formal Qt6 source checks. The serial v655 GPU queue
  uses the new frozen runtime for native, depth, YOLOv7, GELAN and grounding
  matrices, with selected-backend graph/coordinate contracts first.
- Complete 204-config qualification and the previously recorded accuracy
  failures remain open. Cleanup remains **128.739 GiB** reclaimed. Both TODO
  files remain required. Evidence is under the existing model-port inspection
  root; queued gates are not reported as passes.

### Continuation v638-v647: scoped coordinates and source-gate failures

- v638 replaces the proposed global align-corners arithmetic change with an
  explicit private Depth Anything V1/V2 request. Unflagged ggml interpolation
  preserves its pinned semantics. All five patch manifests pass pristine
  application, idempotent replay and exact reversal. v639 passes 40/40
  independent CPU bitwise compatibility cases; backend model acceptance and
  final main-tree builds remain pending.
- v644 passes the formal Qt6 CPU YOLOv7 source matrix, **9/9** rows with two
  process attempts each. Earlier missing-fixture, missing-PyYAML and sparse
  checkout failures remain recorded. The successful run uses the complete
  pinned adapter source closure; GPU and final Qt5 acceptance remain open.
- v634 Qt6 passes 88/89 cases and fails the tagged in-flight-change case.
  Its fresh model cache lacks integrity ledgers, so the timer changes the
  generation during model preparation instead of inference. v645 verifies
  the pinned GGUFs before this inference-specific test without changing its
  stale-result assertions. Three independent Qt6 cold-cache repetitions pass;
  Qt5 and the final 89-case repeated dual-Qt matrix remain pending.
- The scoped 38-row depth matrix is still executing. YOLOX v646 reuses the
  native D-FINE executor, retains all 168 original float initializers, and
  fails its first source probe: 295 native detections versus five source
  detections, including impossible scores above one. v647 materializes final
  strided graph outputs before row-major host read-back. This isolated
  candidate is not registered or counted as completed.
- The inventory remains **135/204 exact checkpoint declarations**, PARTIAL.
  Cleanup remains **128.739 GiB** reclaimed. Original checkpoints, active
  runtimes and failed receipts remain preserved. Evidence directories are
  under `build_app/Testing/parity-continuation/model-port-inspection/`.

### Continuation v615-v635: source precision and reproducible backend fixes

- v628 passes all **9/9 YOLOv7 CPU source scenarios** across F32, F16 and
  mixed Q8: normal detections, low-threshold detections and empty images.
  The small-object prediction path retains F16 weights; the explicit mixed
  filename prevents an all-Q8 claim. Original failed Q8 experiments remain.
  v631 registers three local models, the exact checkpoint, nine numeric
  consumers and the existing qYOLO/qAnyLabeling UI test entry.
- v630 passes all **9/9** remaining exact Depth Anything source checks:
  V1 Large, V2 Base and V2 Large on bus, Zidane and Sacre-Coeur. v615-v627
  isolate the large-model error to align-corners inverse-scale rounding;
  product-before-division coordinates pass the unchanged elementwise bound.
  v608 registers these three checkpoints and nine source scenarios only after
  that proof; publication and full backend/UI acceptance remain open.
- Ordered patch `0038-acv-bilinear-align-corners-coordinate.patch` applies the
  coordinate correction at the CPU/CUDA/Vulkan/Metal operator owners. v629
  passes pristine application, idempotent reapplication and exact reversal
  for all five manifests. Runtime acceptance remains in progress; the audit
  includes grounding, RMBG, LingBot, MapAnything, WeVisOne and any YOLO graph
  that requests align-corners. Patch replay alone is not backend acceptance.
- v634 rebuilds and freezes current owners for **89 UI/catalog/contract cases
  per Qt major, repeated three times**; the complete **38-row depth** matrix
  and formal YOLOv7 source matrix follow. Superseded v609 waiters are retained
  as explicitly retired receipts, without starting their stale builds.
- v633 runner checks pass **186/186** and the repository-wide strict plugin
  boundary gate passes. v635 counts **135/204 exact checkpoint declarations**,
  still PARTIAL; declarations do not mean complete source/workflow acceptance.
  Neither TODO document is complete. Cleanup remains **128.739 GiB** reclaimed.
  Evidence: `build_app/Testing/parity-continuation/model-port-inspection/`.

### Continuation v604-v612: exact metrics and continued source migration

- v604 removes only byte-identical completed conversion copies and disposable
  patch-replay trees. Cleanup totals **128.739 GiB** reclaimed; original
  checkpoints, failed receipts and active frozen runtimes remain available.
- v606 passes **9/9 Qt6 CPU source scenarios**, with two attempts per row and
  unchanged artifacts. Exact `json0/` metric paths resolve the duplicate
  stdout/report ambiguity; all numeric thresholds remain unchanged. Earlier
  v599/v601/v603 failures are preserved. v607 runner checks pass **186/186**;
  v605 focused Qt6 catalog/assets/backend contracts pass **3/3**.
- v594 passes three source images each for V1 Large and V2 Base using the
  existing depth engine. V2 Large source verification continues. v609 queues
  the complete 38-row depth matrix on both Qt builds after verified source
  registration, rebuilding current owners before freezing their runtimes.
- YOLOv7's exact original export is downloaded and hashed in v597/v610.
  v611 reproduces the unsupported folded-anchor encoding. v612 extends only
  the existing offline converter and source probe; conversion and all numeric,
  backend, publication and UI acceptance remain pending.
- CUDA ordered patch rebuilding and the retained old Vulkan matrix continue.
  **131/204 checkpoint declarations remain partial**; neither TODO document
  is complete. Evidence is under
  `build_app/Testing/parity-continuation/model-port-inspection/`.

### Continuation v593-v600: exact V1 Base and corrected source fixtures

- v593 declares **131/204 checkpoint matches**, PARTIAL, after adding the
  exact V1 Base source asset and three unchanged source-accuracy scenarios.
  V1 Base passes bus and Sacre-Coeur in v591 and pinned Zidane in v592.
  Its source SHA-256 is
  `72167ed1a01123db200e6f715292e6f0dbb059affde6e88d36a7fab030e0ea4b`.
- v595 reproduces both original Small GGUFs byte-identically after the Base
  recovery fix. Runner checks pass **186/186** in v596. v599 runs the nine
  corrected source rows on Qt6; remaining B/L conversion and numeric checks
  run in v594 as the verified original downloads complete.
- v600 preserves the active old Vulkan matrix, then transfers its serial
  reservation to the patched runtime before further CUDA work. The old CUDA
  failure remains evidence; obsolete unpatched matrices do not certify the
  current implementation. Full 204 workflow and release acceptance stay open.
- Evidence root: `build_app/Testing/parity-continuation/model-port-inspection/`
  (`upstream-52017c-v593-inventory.json`, `depth-v594-remaining-sources`,
  `depth-v595-small-reproduction`, `depth-v599-qt6-source`,
  `gpu-v600-patched-handoff`).

### Continuation v576-v592: relative-depth recovery and CUDA graph ownership

- Cleanup remains **128.505 GiB** reclaimed, with about 192 GiB free. Active
  frozen runtimes, pinned original checkpoints and failed receipts are retained.
- v583 records **130/204 declared checkpoint matches**, still PARTIAL. Exact
  V1/V2 small source models use the existing depth engine. V1 class-position
  recovery and F32 convolution arithmetic resolve the v573 source discrepancies
  without changing numerical gates. Native bus tolerance ratios are 0.00666
  (V1) and 0.02333 (V2), against the unchanged maximum of 1.
- v589 passes four existing relative-depth C ABI cases: V1/V2 small on Qt5
  and Qt6. Both current 26-row CPU matrices continue. A separately diagnosed
  Zidane fixture path was corrected to the shared pinned Ultralytics sample;
  earlier frozen manifests and their results remain intact.
- V1 Base exposes a distinct original export: its class position is an
  independent initializer, while Small uses an Identity alias. The offline
  converter now recovers both. v591 passes bus and Sacre-Coeur source checks;
  its incorrect Zidane fixture path fails explicitly and v592 reruns the
  corrected pinned sample. Base/Large source downloads and complete numeric,
  catalog, publication and UI acceptance remain open.
- v529 completes **175/176 CPU PASS**; the single failure is the old black
  RT-DETR X fixture's incorrect empty expectation. v588 runs the full updated
  **177-row** matrix, preserving that false positive and the prior failure.
- v570 RT fixture checks pass Vulkan 2/2 but fail CUDA 0/2 at an invalid
  nonempty-graph assertion. Ordered patch 0037 removes that assertion from
  the content-hash cache key, whose existing hash supports zero nodes. Both
  CUDA patch chains pass forward, reverse and idempotent replay. A fresh CUDA
  build is running; the six-case Qt6 CPU backend registry, including repeated
  empty/leaf/compute transitions, passes. GPU acceptance remains pending.
- Evidence root: `build_app/Testing/parity-continuation/model-port-inspection/`
  (`depth-v576-class-position`, `depth-v577-f32-native`,
  `upstream-52017c-v583-inventory.json`, `depth-v581-current`,
  `depth-v584-qt6-current`, `depth-v589-typed-contract`,
  `depth-v590-v1-base`, `depth-v591-v1-base`, `depth-v592-base-zidane`,
  `cuda-v586-empty-graph`, `native-v588-current-cpu`, `gpu-v570-current`).
  Neither TODO document is complete; no release or performance claim is made.

### Continuation v562-v575: reclaimed intermediates and source isolation

- Cleanup now totals **128.505 GiB** reclaimed, with approximately 194 GiB
  free. v562 removes only completed, redundant GELAN experiment weights;
  original sources, failed receipts and active frozen runtimes are retained.
- v568 records **128/204 declared checkpoint matches**, PARTIAL. Existing
  SAM2 base-plus implementation and published GGUF pass **3/3 each on CPU,
  Vulkan and CUDA** in v564/v570; no duplicate SAM inference engine is added.
  Tiny/small CPU passes remain separate from their pending GPU acceptance.
- DAMO passes **63/63 each on Vulkan and CUDA**. GELAN v559 completes
  **36/36 CPU PASS** with the explicit mixed quantization and unchanged
  thresholds. Its GPU matrices remain queued in the single v570 runner.
- RT-DETR X source truth distinguishes gray 114 (empty) from black 0
  (one false positive). Both corrected fixtures pass CPU in v569, retaining
  the prior failed matrix and the black detection. Full current regression
  remains required. Updated runner checks pass **186/186** in v571.
- Exact Depth Anything V1/V2 small exports map all 234 inference parameters
  into the existing depth engine. v574 verifies **35/35 input cases exactly**
  against source OpenCV preprocessing. Full inference remains **FAIL** in
  v573 at the unchanged elementwise gate; converted weights are not yet
  registered as accepted migrations. v575 isolates source graph, recovered
  framework and native layers before further production changes.
- Full 204 workflow acceptance, the current Grounding matrix, remaining
  numerical failures and aggregate/UI regressions remain open. Older depth
  20-row passes do not certify the newly changed source-depth implementation.
  Evidence: `build_app/Testing/parity-continuation/model-port-inspection/`
  (`storage-cleanup-v562`, `sam2-v564-base-plus-native`,
  `upstream-52017c-v568-inventory.json`, `gpu-v570-current`,
  `gelan-v559-source`, `rtdetr-v569-fixture-native`,
  `depth-source-v572-conversion`, `depth-v573-build`,
  `depth-v574-preprocess`, `depth-v575-layer-diagnostic`).

### Continuation v531-v561: full depth gates and existing SAM2 reuse

- Cleanup remains **127.982 GiB** reclaimed; about 194 GiB is free. New
  snapshots link unchanged frozen runtime files instead of duplicating them.
- The current depth CPU matrix passes **20/20 on each Qt major**, including
  all ten catalog models at 224 and 504. This establishes numeric stability,
  not independent upstream accuracy or performance. GPU gates remain queued.
- Existing SAM2 tiny/small F16 GGUFs pass six original-framework point, box
  and crop-edge checks with unchanged IoU/score gates. v561 registers those
  scenarios without adding an inference engine. Inventory now records
  **127/204 declared checkpoint matches**, still PARTIAL; declarations do
  not establish complete workflow acceptance.
- GELAN's failing Q8 low-confidence case is addressed in the existing offline
  converter by retaining feature/classification paths in F16 and quantizing
  regression heads only. The explicit mixed filename/catalog replaces the
  unqualified local Q8 slot. Reproduction preserves all tensor payloads;
  both Qt majors pass six contract cases x3. The complete 36-row CPU matrix
  and serialized GPU continuation remain pending; old failures are retained.
- DAMO Vulkan passes **63/63**. Corrected RT-DETR L/X contracts pass 84 x3
  on both Qt majors; R50's 86-case sequences and remaining matrices continue.
  Runner checks pass 186/186 and the strict public-boundary audit passes.
  Both TODO documents remain open. Detailed receipts are indexed in
  `plugins/core/Standard/qAnyLabeling/MODEL_MATRIX.md`.

### Continuation v513-v530: Paddle RT-DETR R50 and current acceptance

- Cleanup remains **127.982 GiB** reclaimed; approximately 198 GiB is free
  at this checkpoint. Source checkpoints, failure receipts and active frozen
  runtimes are retained.
- Inventory `upstream-52017c-v527-inventory.json` records **119/204 declared
  checkpoint matches**, PARTIAL. Full workflow and publication acceptance
  remain separate requirements; both TODO documents remain open.
- v527 registers the exact Paddle R50 checkpoint through the existing D-FINE
  executor, catalog and typed API, with five source-pinned scenarios. The
  original 416 F32 tensors are preserved. Source behavior includes cubic
  RGB input, conditional sigmoid, confidence 0.25, query order, class filtering
  and coordinate lower bound 1. The UI hides the inapplicable IoU control.
- The v512 geometry-only success did not satisfy query order: its low-score
  result swapped adjacent queries. v523/v525 resolve this with explicitly
  ordered cubic arithmetic and pass **5/5 formal CPU scenarios**, including
  all 280 low-threshold detections. Score and box gates remain 0.005 and
  1.5 pixels. The compiled cubic kernel matches source bus/Zidane bytes;
  an odd random image retains 46 one-byte differences, so this is not a
  general bit-exact OpenCV resize claim.
- The shared cubic owner preserves the depth task's previous separate
  arithmetic. v523 verifies **42 format/stride/shape cases byte-identically**
  against the old depth implementation. Full affected depth gates remain
  required. v526 reconverts RT-DETR L/X byte-identically to v503.
- v504 failed a test-side catalog ownership error: D-FINE entries had been
  added to qYOLO's expected counts. v514 restores the unchanged YOLO counts
  (353 total / 123 detection), retaining the original failures. Both corrected
  Qt sequences remain active. v528 builds the R50 version for **86 cases x3**
  per Qt major, followed by loader and original-source sample audits.
- v529 executes the current **176-row** native CPU matrix; v530 queues its
  Vulkan/CUDA matrices after v511. These commands remain pending and are
  not counted as passing evidence. v507/v491 and OCR/aggregate gates continue.
- DocLayout v489 completes **82 cases x3 on both Qt majors**, plus loader
  and original-sample audits. Native v459 completes **140/140 Vulkan PASS**
  and **140/140 CUDA PASS**. YOLOv9 and DAMO continue serially in v483.
- Runner tests pass **186/186** and the strict public plugin-boundary audit
  passes after R50 registration. No RF-DETR or SAM implementation is changed
  by this continuation. Complete 204 migration, remaining numeric failures,
  publication and full platform acceptance remain open.
  Evidence: `build_app/Testing/parity-continuation/model-port-inspection/`
  (`rtdetr-v514-catalog-owner`, `rtdetr-r50-v523-kernel`,
  `rtdetr-r50-v525-focused`, `rtdetr-v526-conversion-regression`,
  `rtdetr-r50-v527-registration`, `rtdetr-r50-v528-build`,
  `rtdetr-r50-v529-source`, `rtdetr-r50-v530-gpu`, `gpu-v483-continuation`).

### Continuation v493-v512: RT-DETR source graph reuse

- Cleanup remains **127.982 GiB** reclaimed; approximately 204 GiB is free.
  Pinned source checkpoints, failed numeric evidence and active frozen
  runtimes remain retained. New runtime snapshots share unchanged files.
- Inventory `upstream-52017c-v503-inventory.json` records **118/204 declared
  checkpoint matches**, PARTIAL. These declarations do not certify complete
  migration or workflow acceptance.
- v503 integrates RT-DETR L/X through the existing D-FINE graph, session,
  catalog and public result API. All original F32 payloads are preserved.
  Source confidence filtering, query order, float32 coordinate restoration,
  class selection and preserve/replace controls are retained. Ten additional
  manifest declarations cover bus, Zidane, empty, low-confidence and class
  filtering. Both entries remain local-only pending publication acceptance.
- Independent v502 source experiments show stable counts/labels and scores
  within the existing D-FINE band. X low-confidence has one one-pixel corner
  difference; its stricter experimental failure is retained. The formal
  gate remains unchanged at 0.005 score and 1.5-pixel box error and additionally
  requires source query order. This is not a bit-exact equivalence claim.
- v504 builds and freezes both Qt majors for 84 registrations repeated 3x,
  loader checks and two original public-checkpoint sample audits. v507 runs
  the complete 171-row current native-owner CPU matrix. v511 queues its
  Vulkan/CUDA matrix behind the serialized v505 continuation. All remain
  pending; queued commands are not acceptance evidence.
- v489 Qt6 completes 82 registrations 3x plus loader and sample audits;
  Qt5 remains active. Native v459 Vulkan completes **140/140 PASS**; CUDA,
  YOLOv9 and DAMO remain serialized in v483. v506 ensures the verified
  reserved GPU parent is resumed if v483 reaches its missing cleanup helper;
  an orchestration failure must remain distinct from numeric row results.
- Paddle RT-DETR R50 is a separate source contract: cubic input resize,
  conditional sigmoid, query order and coordinate lower bound 1. v508
  preserves all 416 F32 tensors during static normalization. The first
  isolated native candidate fails at constant-mask Where; v512 lowers this
  to exact zero/original-row selection through existing GatherND. R50 is
  not registered or counted yet; independent numeric acceptance is pending.
- Full 204 migration, strict numeric failures, OCR and aggregate/UI gates,
  remaining native backend acceptance and model publication stay open.
  Both TODO documents remain until all required work is complete.
  Evidence: `build_app/Testing/parity-continuation/model-port-inspection/`
  (`rtdetr-v503-registration`, `rtdetr-v504-build`, `rtdetr-v507-source`,
  `rtdetr-v511-gpu`, `rtdetr-r50-v508-inspection`,
  `rtdetr-r50-v512-lowering`, `gpu-v483-continuation`).

### Continuation v486-v492: DocLayout source migration

- Cleanup remains **127.982 GiB** reclaimed; approximately 209 GiB remains
  free. Original source checkpoints, failed gates and active frozen binaries
  are retained. This continuation uses shared payload links for new runtimes.
- v488 inventory records **116/204 declared checkpoint matches**, PARTIAL.
  Declaration coverage does not establish complete workflow acceptance.
- Formal DocLayout conversion v486 is byte-identical to the qualified v485
  F32 container: SHA-256 `908bac2484c6282efdd2b1a1decf948fdfc016197c3db3ae5e946fa60128212a`.
  Both official document pages, low confidence and empty input pass CPU
  source truth (4/4); maximum box-center error is 0.0001220703125 pixels.
- v488 extends the existing YOLO converter, graph, catalog, public C ABI,
  shared assets, worker and class dialog. Five pinned manifest declarations
  cover document pages, low/empty results and source class selection.
  End-to-end TopK precedes class filtering; NMS class selection precedes its
  caps. A focused geometry fixture protects this order. The source adapter
  declares multiple output modes but always creates detection rectangles;
  no invented point/polygon conversion is substituted for that behavior.
- v489 builds and freezes both Qt majors for 82 registrations repeated 3x,
  followed by loader and public-sample audits. v491 will run the 161-row
  current native-owner CPU matrix, including the new document scenarios.
  These gates are active; three-backend completion remains pending.
- DAMO v484 completes **63/63 CPU PASS**; v477 Qt6 completes **81 cases x3**
  and loader/sample audits. The Qt5 third round remains active.
- Gold v487 proves the source and native letterbox tensors byte-identical
  across 1,228,800 floats. The remaining Gold-N GPU corner error is therefore
  downstream of input preparation; strict thresholds remain unchanged.
- v492 acquires the three exact RT-DETR upstream checkpoints independently;
  Ultralytics and Paddle adapters have different numeric contracts and are
  not treated as interchangeable. Acquisition is not migration acceptance.
- Runner tests pass **186/186** and strict plugin ABI-boundary audit passes.
  Full 204 migration, OCR/aggregate gates, serialized GPU acceptance and
  remaining strict numeric failures are still open. Both TODOs remain.

### Continuation v473-v485: DAMO ownership and serialized acceptance

- Cleanup remains **127.982 GiB** reclaimed; approximately 209 GiB is free.
  Pinned source assets, failed numeric reports and active frozen runtimes
  remain preserved. New runtime snapshots share unchanged payloads.
- Inventory v478 reports **115/204 declared checkpoint matches**, PARTIAL.
  This is dependency coverage, not complete workflow or release acceptance.
- DEIMv2 v455 completes 73 registrations three times on both Qt majors,
  followed by loader and sample audits. Gold v465 completes 77 registrations
  three times on both majors, loader audits and public-sample comparisons.
- Gold's 12 CPU comparisons pass, while the recorded native GPU matrix is
  22/24. v480 restores original scalar Div nodes in an isolated candidate:
  CPU 3/3, GPU 4/6. The candidate does not resolve Gold-N's collapsed-box
  corner error and has not been integrated. Existing gates are unchanged.
- DAMO v470 passes 24/24 native Vulkan/CUDA source comparisons; v471 passes
  the existing 47-row D-FINE CPU matrix. Formal conversion v473 preserves
  all 947 parameter tensors. v476 registers T/S/M/L through the existing
  D-FINE executor/catalog, pinned assets, probes and manifest: 16 new rows,
  including pre-NMS class filtering, produce a 63-row owner matrix.
- The existing D-FINE context now owns class-filter updates and clearing.
  qAnyLabeling exposes the source's class/preserve controls and removes the
  inherited 300-box cap for this workflow. Source low-threshold results
  contain 493-588 boxes. No application ONNX inference has been introduced.
- DAMO v477 frozen binaries run 81 registrations three times per Qt major,
  plus loader and sample audits. Formal 63-row CPU acceptance v484 and the
  serialized Vulkan/CUDA continuation v483 remain active. Runner fixtures
  now assert the complete 63-row owner matrix; all 186 runner tests pass.
- The corrected native source matrix v459 completes CPU **140/140 PASS**.
  Its first GPU coordinator failed on an already-exited child PID. v483
  records that orchestration failure, reserves the live idle parent, and
  runs the unchanged 140-row Vulkan/CUDA commands before YOLOv9 and DAMO.
  GPU completion is still required; no numerical failure was hidden.
- DocLayout-YOLO v482 pins the selected upstream export and two official
  document pages. v485 converts its real dilated/gated graph using the
  existing YOLO graph owner and ggml sigmoid primitive. Four CPU source
  comparisons are being checked before any catalog registration.
- Full 204-config migration, outstanding strict numerical failures, OCR
  and aggregate/UI acceptance remain open. Both TODO documents remain.

### Source-head migration continuation — 2026-12-04 (v299–v313)

Cleanup v258 recovers 123.6578 GiB with retained-runtime dependency checks.
YOLO11s classification passes 22 registrations 3x per Qt major; the saved
1000 flags match source truth. The missing Zidane input is registered as an
independently pinned shared asset; all nine source rows are rerun without
relaxing checks. YOLOv8s classification, YOLOv8n pose and YOLOv8s OBB reuse
existing owners and pass initial F32 truth, 25 registrations 3x per Qt major,
and actual saved-output comparisons (1000 flags, 3 people / 46 keypoints,
297 ships / 3 harbors). Full three-backend rows remain pending.

Inventory v303 has 59 declared checkpoint dependency matches, not 59 completed
workflows. The 204-config migration, strict quantized failures, full OCR and
aggregate gates remain open. Both TODOs and the publication hold remain.
Detailed receipts, exact errors and the fixture correction are recorded in
`TODOS2.md`, section v299–v313, and
`build_app/Testing/parity-continuation/model-port-inspection/continuation-v314/`.

### Grounding three-backend closure and YOLO continuation — 2026-12-04 (v283–v298)

The retained v161 runtime completes all 23 local Grounding pipeline scenarios
on CPU, Vulkan and CUDA: **23/23 on each backend**, with unchanged execution
artifacts. This includes the existing OpenVision/Grounding and SAM prompt
compositions; it does not qualify a separately unported source checkpoint.
Vendor GroundingDINO service acceptance remains explicitly deferred by the
user. No credential is requested or written by this continuation.

YOLO11s OBB reuses the existing graph and public typed result. All 96 learned
groups and 193 tensors are consumed; three local precisions and twelve source
rows are registered beside the existing YOLO26 OBB rows. Both Qt majors pass
twenty owning registrations 3x without skips; both loader audits cover nine
binaries and preserve the 691 published catalog rows. Four saved F32 outputs
match the pinned source's 300 rotated boxes, ordered corners and direction:
maximum coordinate error 0.00017910728 px, score error 1.01327896e-6 and
direction error 4.8599325e-7 rad. CPU completes **11/24**, with strict quantized
failures retained. The new source's high-threshold fixture returns no source
boxes and fails the positive-reference requirement; this is unresolved.
GPU validation remains in the serialized queue.

YOLO11s classification consumes all 40 learned groups / 80 tensors using the
existing classifier graph. Its first dual-Qt run fails model loading: the
source converter wrote feature-level metadata `nl=0`, while the existing
converter and loader require `nl=1`. v298 regenerates the three assets; the
original conversion and failed v294 gates remain preserved. A separate source
probe omission skipped the pinned constructor's class-dictionary normalization;
the probe now executes that exact constructor statement before comparing all
1000 probabilities and flags. Classification is not yet accepted.

The v293 inventory reports **56 declared checkpoint dependency matches**;
these are not 56 completed workflows. The 204-config complete migration,
remaining accuracy failures, full OCR and aggregate/UI regressions remain
open. Both root TODOs stay in place and publication remains held.

Evidence under `build_app/Testing/parity-continuation/model-port-inspection/`:
`continuation-v297/grounding-readback.json`, `restart-v165/grounding/`,
`yolo11s-obb-v283-registration/ui-source-rotations.json`,
`yolo11s-obb-v286-build/`, `yolo11s-obb-v291-source/`,
`yolo11s-cls-v294-build/`, `yolo11s-cls-v298-diagnosis/`,
`upstream-52017c-v293-inventory.json` and `gpu-queue-v279/`.

### Exact YOLO11s pose continuation — 2026-12-03 (v273–v282, v289)

The existing YOLO graph/converter now consumes all 96 source parameter groups
and 193 tensors of the pinned official YOLO11s pose export. Three local
F32/F16/Q8 recipes, two offline reference assets and six structured scenarios
reuse the task catalog, public typed pose API and shared sample workflow.
The source keypoint decode uses `2 * raw + anchor - 0.5`; existing YOLO26
models keep their original decode. The plugin now follows source visibility,
integer coordinates and the detection-box inclusion filter.

Qt5 and Qt6 each pass eighteen owning registrations three times, zero skips.
Both loader audits cover nine binaries, and all 691 published catalog rows
remain identical. Four public sample warm-cache checks pass. Four saved F32
UI outputs match the pinned source: YOLO11 has four people / 50 visible points,
YOLO26 four people / 49 points, with identical labels and grouping.
Maximum coordinate error is 0.0001220703125 px and score error 7.1525574e-7.
The frozen runtime and execution artifacts remain unchanged.

CPU source accuracy/stability completes **16/18**. All nine YOLO11 rows pass
across F32/F16/Q8 and default/low/empty inputs. Original YOLO26 Q8 default and
low-threshold rows still fail: default loses one reference detection and has
visibility error 0.020044267; low has score error 0.026761986 and visibility
error 0.031427681. Limits remain 0.02 for score/visibility and zero unmatched
detections. The old failed matrices and new failures are retained.

The first Qt6 run exposed a missing old YOLO26 F32 pose fixture; its pinned
canonical file is now explicitly staged. Controller failures before inference
(hard-coded closure size and unfiltered mixed published/local preflight)
remain recorded; v282 uses the verified owner snapshot and six exact model
selectors. GPU rows await the serialized queue. YOLO11 OBB is being verified
separately. A checkpoint binding does not qualify tracking, SAHI or an entire
upstream workflow. The complete 204-config migration and other regressions
remain open, publication stays held, and both root TODO documents remain.

Evidence under `build_app/Testing/parity-continuation/model-port-inspection/`:
`yolo11s-pose-v273-registration/`, `yolo11s-pose-v274-build/`,
`yolo11s-pose-v276-build/`, `yolo11s-pose-v282-source/`,
`upstream-52017c-v278-inventory.json`, `gpu-queue-v279/` and
`continuation-v289/readback.json`.

### Exact YOLO11s segmentation continuation — 2026-12-03 (v259–v272)

The existing source converter now imports the pinned official YOLO11s
segmentation export into the existing AICore GGML graph. All 100 learned
Conv/ConvTranspose groups and 201 tensors are accounted for, with exact
source F32 parameters and a verified fixed DFL projection. Three local
F32/F16/Q8 recipes, two offline-only sample assets and six structured scenarios
are registered. Original YOLO11s detection conversion remains byte-identical
for all three precisions; regenerated duplicates were removed after verification.
No application ONNX/TensorRT runtime or parallel inference implementation is added.

Qt5/Qt6 each pass sixteen owning registrations 3x without skips. Both frozen
loader audits cover nine binaries, reject ONNX Runtime/TensorRT linkage and
retain identical 691-row published metadata. Four public sample warm-cache
preparations pass. Both real saved F32 Run outputs contain five instances with
exact source polygon vertices (maximum score error 1.7881393e-7); Preserve
appends all five. Runtime identities remain unchanged (189 Qt5 / 82 Qt6 files).

Final CPU source accuracy/stability completes **5/9** with unchanged execution
artifacts and 63-file source closure. All F32 rows and all empty inputs pass;
positive default/low F32 masks have IoU 1 and polygon error 0 px. Four quantized
rows retain original failures:

| Input | Precision | Mask IoU | Polygon error (px) | Unmatched polygons |
|---|---|---:|---:|---:|
| bus | f16 | 0.99965695 | 11.81250000 | 0 |
| bus | q8_0 | 0.99001403 | 144.62377106 | 1 |
| low-threshold | f16 | 0.99813953 | 11.81250000 | 1 |
| low-threshold | q8_0 | 0.83850129 | 144.62377106 | 7 |

Offline source-graph substitution confirms that rounded/dequantized weights
alone already violate the original contour gates, with additional native
arithmetic differences. These diagnostics do not replace the original oracle
or qualify failed models; their generated graphs were removed after receipts.
Original 2 px F32 / 5 px quantized limits and zero unmatched polygons remain.

The first v261 Qt6 gate correctly exposed stale 233-total/30-segment test
counts after the three catalog additions. The existing assertions now require
236/33 and verify all six local detection/segmentation recipes. The overlapping
Qt5 build rejected the changed source identity. Both failures and the dependent
v262 rejection remain. The v265/v269 matrices then failed before inference:
unpublished local recipes need the existing local-only declaration and explicit
scenario selection, rather than the published-only model-filter preflight.
The v268 fix changes only that declaration, with an existing runner assertion;
v270 uses the verified v264 compiled owners and retains all numerical gates.

Runner 186/186, inventory 31/31 and strict plugin boundaries pass. Inventory
v263 records 52 checkpoint dependency bindings across 204 configs / 91 adapters;
YOLO11s segmentation BoT-SORT shares the exact source but tracking is not
accepted by this binding. The checker still qualifies zero complete workflows.
YOLO11 pose/OBB source audits retain nine unconsumed head groups each; neither
is claimed migrated by the unextended converter. GPU segmentation rows remain
behind the existing serialized queue; Grounding CUDA, full OCR, the older
57-registration aggregate and other migrations remain open. Publication stays
held, vendor-service acceptance keeps the user's explicit deferral, and both
root TODO documents remain. RF-DETR inference sources are unchanged here.

Evidence under `build_app/Testing/parity-continuation/model-port-inspection/`:
`yolo11s-seg-v259-source/`, `yolo11s-seg-v260-registration/`,
`yolo11s-seg-v264-build/`, `yolo11s-seg-v266-ui/`,
`yolo11s-seg-v268-registration-fix/`, `yolo11s-seg-v270-source/`,
`yolo11s-seg-v271-quantization/`, `upstream-52017c-v263-inventory.json`,
`yolo11-tasks-v267-source-batch/` and `continuation-v272/readback.json`.


### User-authorized storage cleanup — 2026-12-03 (v258)

Removed 229 groups of obsolete generated payloads: the completed,
inactive ASan build outputs, superseded frozen runtime binaries, completed
layer-capture/optimized-graph experiments and abandoned partial downloads.
Configuration, identity manifests, generators, failed/pass receipts and the
current source golden files remain. Historical receipts describe the original
runs; deleted payloads are now listed explicitly in the cleanup inventory and
must be rebuilt before replay. Exact SHA-256 comparison deduplicated
35 copied GGUFs into the existing canonical cache using atomic hard links;
model bytes and paths did not change. Observed free-space increase across the
two operations is 123.66 GiB. Concurrent builds may affect host free-space readings.

All 14 retained runtime identities (1739 files) pass after cleanup.
The running Grounding/OCR gates, queued YOLO gates, current Qt6 source/build,
canonical models/fixtures and concurrent SDK wheel build remain available.
No tracked source or staged content was deleted. This closes the storage
cleanup item only; the complete 204-config migration and remaining acceptance
reports are still required. Both root TODOs remain.

Evidence: `build_app/Testing/parity-continuation/model-port-inspection/`
`storage-cleanup-v258/summary.json`, `cleanup-receipt.json`, per-payload
inventories, `deduplication-receipt.json` and
`retained-runtime-verification.json`.

### Four remaining YOLOv8 segmentation sizes — 2026-12-03 (v241–v257)

Nano, Medium, Large and X reuse their existing published F32/F16/Q8 GGUFs
and AICore graph. The four pinned official exports uniquely identify all
812 tensors in 408 Conv/ConvTranspose groups, including fixed DFL projections,
with no unmatched parameters. Maximum F32 parameter differences range from
4.7683716e-7 to 1.5258789e-5; this is identification with fusion rounding,
not bit-exact weight identity. Four shared offline reference assets bring
the shared sample catalog to 334 records. Twenty-four added structured
scenarios expand to 36 rows per backend, retaining the existing strict gates.
No new inference engine, GGUF, model-catalog or digest-header entry is added;
ONNX remains offline truth only.

Both Qt majors pass fifteen owning registrations three times, zero skips,
unchanged frozen artifacts (189 Qt5 / 82 Qt6 files), verified resolution of
nine native/plugin binaries and identical metadata for 691 published exports.
The loader audit rejects ONNX Runtime and TensorRT linkage. Eight public sample
warm-cache preparation checks pass; cold download is not claimed. The existing
real Run/Preserve fixture now covers all five YOLOv8 segmentation sizes and
YOLO26s. Independent source captures determine the new expected instance
counts: Nano 6 (bus, four people, skateboard), Medium 6 (bus, four people, tie),
Large/X 5 (bus, four people). All eight saved F32 UI outputs have exact source
polygon vertices; maximum score error is 4.7683716e-07.
Preserve appends every instance. Original v247 four-case failures remain:
the fixture main guard rejected its new fifth argument before inference.
The existing guard now accepts it only for segmentation mode. The dependent
v248/v250 gate rejections remain; v252/v253/v254 use the corrected snapshot.

The final v253 CPU matrix completes **22/36**, with unchanged runtime,
source closure and execution artifacts. All twelve F32 rows pass, including
the eight positive default/low cases, with minimum mask IoU 1
and maximum polygon error 0 px.
Remaining failures against the original limits are:

| Family / input / precision | Mask IoU | Polygon error (px) | Unmatched polygons |
|---|---:|---:|---:|
| Nano / default / F16 | 0.99944552 | 1.68750000 | 1 |
| Nano / default / Q8_0 | 0.97001304 | 13.60505995 | 4 |
| Nano / low / F16 | 0.98969072 | 12.85161712 | 1 |
| Nano / low / Q8_0 | 0.52486188 | 16.87500000 | 24 |
| Medium / default / Q8_0 | 0.82823638 | 14.41800632 | 4 |
| Medium / low / F16 | 0.98333333 | 3.77336471 | 2 |
| Medium / low / Q8_0 | 0.40983607 | 14.41800632 | 13 |
| Large / default / Q8_0 | 0.99592710 | 9.83973132 | 1 |
| Large / low / F16 | 0.99892589 | 1.68750000 | 1 |
| Large / low / Q8_0 | 0.91666667 | 9.83973132 | 4 |
| X / default / F16 | 0.99972936 | 5.33634355 | 0 |
| X / default / Q8_0 | 0.98837978 | 99.61968697 | 1 |
| X / low / F16 | 0.99938800 | 5.33634355 | 0 |
| X / low / Q8_0 | 0.95454545 | 99.61968697 | 3 |

The full row report retains detection counts, score/box errors and stability
alongside these mask/polygon metrics. Zero unmatched polygons and the original
2 px F32 / 5 px quantized limits remain mandatory; passing aggregate mask IoU
does not waive topology differences. Eight offline same-weight source-graph
substitutions separate weight effects from additional native arithmetic.
For Nano F16 default, substituted weights alone reproduce the unmatched
polygon; native versus that same-weight source has zero polygon error and
zero unmatched polygons. Low-threshold and Q8 retain additional arithmetic
differences. Diagnostic graphs do not replace the original-source oracle,
change published weights or qualify failed rows.

Runner 186/186, inventory 31/31 and strict plugin boundaries pass. Inventory
v249 records 50 source dependency declarations across 204 configs / 91
adapters, including Medium's ByteTrack config sharing the exact source asset.
That extra binding is not tracking acceptance; the structural checker still
qualifies zero complete workflows. The initial checks readback incorrectly
expected 49 declarations; its failed receipt remains, while the already
passing tests and independently checked five-declaration delta are preserved.
Prior asset records, scenarios, thresholds and concurrent SDK example metadata
are unchanged by this registration. No RF-DETR source changed here.

Grounding CPU and Vulkan each pass the complete 23-scenario source gate;
v255 verifies the Vulkan outputs, golden identities and frozen runtime.
Grounding CUDA, full OCR and the older 57-registration dual-Qt aggregate
still need terminal reports. The new 36-row Vulkan/CUDA matrices stay behind
the existing serialized GPU queue. Publication remains held; vendor-service
acceptance retains the user's explicit deferral. Both root TODOs must remain.

Evidence under `build_app/Testing/parity-continuation/model-port-inspection/`:
`yolov8-seg-v241-source-batch/`, `yolov8-seg-v246-registration/`,
`yolov8-seg-v252-build/`, `yolov8-seg-v253-source/cpu/validation.json`,
`yolov8-seg-v254-ui/ui-source-polygons.json`, `yolov8-seg-v256-quantization/`,
`upstream-52017c-v249-inventory.json`, `continuation-v255/` and
`continuation-v257/readback.json`.
All failed and superseded receipts remain intact.

### Complete Grounding Vulkan source gate — 2026-12-03 (v255)

The frozen v161 runtime now completes the entire pinned Grounding Vulkan
matrix: **23/23 pass**, both process attempts return zero for every row,
no failures, missing assets or incomplete reasons. Runtime identity remains
unchanged across all 141 files; this readback also rechecks the runner's
consumed execution files and every output's golden-reference digest.
All native outputs report Vulkan, including the paired SAM-HQ/SAM2 backend.
Coverage includes Swin-T/Swin-B/fused detection, CountGD, SAM-HQ point/box/
mixed/negative prompts, SAM2 point/box/crop-edge cases and Grounding/OpenVision
compositions. Existing source-specific numerical and repeated-stability gates
remain unchanged. Minimum recorded segmentation IoU is 0.99137338.

CPU already passes 23/23 on this same frozen runtime. The serialized queue
has started the CUDA 23-scenario gate; it still needs a terminal report.
This closes the full Vulkan source-accuracy/stability item for the pinned
matrix, not a controlled performance or release claim. Vendor API acceptance
retains the user's explicit deferral. Full OCR, the older complete dual-Qt
aggregate and remaining upstream workflows remain open; both root TODOs stay.

Evidence: `build_app/Testing/parity-continuation/model-port-inspection/`
`restart-v165/grounding/vulkan/validation-vulkan.json` and
`continuation-v255/grounding-vulkan-readback.json`.

### YOLOv8s segmentation source and real UI checkpoint — 2026-12-03 (v227–v245)

The pinned `yolov8s_seg-r20230620` source reuses the published F32/F16/Q8 GGUFs
and existing AICore inference graph. All 77 Conv/ConvTranspose groups, including
the fixed DFL projection, uniquely match all 153 tensors; maximum F32 parameter
difference is 3.8146973e-6. This is parameter identification with fusion rounding,
not bit-exact weight identity. One shared offline checkpoint and six structured
scenarios expand to nine rows per backend. No new inference engine, GGUF,
model-catalog or digest-header entry was introduced; ONNX stays offline-only.

The pinned non-end-to-end segmentation postprocessor returns canvas-space boxes;
the reference probe now uses the pinned inverse transform before comparing the
native source-image boxes, while retaining the original returned coordinates.
Its first unnormalized diagnostic remains failed. A second probe defect treated
matching empty masks and absent polygons as an unclosed polygon. Matching
absence is now accepted only when both polygons and both masks are empty;
nonempty closure, vertex count, instance, coordinate and mask gates stay strict.
All eleven retained-output controls pass, including one-sided pixel/shape loss
rejection. The original v229 CPU failure and v232 interrupted diagnostic remain.

The final owning runtime's CPU v244 source matrix completes 5/9 with unchanged
runtime, source and execution artifacts. Both positive F32 rows and all three
empty-input rows pass. Default F32 has 6/6 matched instances; low threshold has
21/21, including one matching empty mask. All F32 masks have IoU 1 and nonempty
polygon vertex error 0. Remaining original-limit failures are:

| Scenario / precision | Minimum mask IoU | Maximum polygon error (px) | Unmatched polygons |
|---|---:|---:|---:|
| Default / F16 | 0.99975403 | 9.54594155 | 0 |
| Default / Q8 | 0.98789280 | 19.24046030 | 3 |
| Low threshold / F16 | 0.99472296 | 9.54594155 | 1 |
| Low threshold / Q8 | 0.90705128 | 25.81378629 | 11 |

All detections still match in these four rows; polygon topology and geometry
remain failed against the unchanged 5 px / zero-unmatched requirements, and Q8
low threshold also fails mask IoU 0.98. Offline same-weight substitution already
reproduces F16's 9.54594155 px default polygon error, so native arithmetic alone
cannot remove this failure. Q8 substitution reproduces three default topology
mismatches, while native versus that same-weight framework retains another
polygon mismatch and 19.24046030 px error. Tiny low-confidence masks show further
framework/native differences. These diagnostics do not replace the original
source oracle, alter quantized weights or waive any gate.

Both Qt majors pass eleven owning registrations three times, zero skips, with
frozen loaders, unchanged artifacts (189 Qt5 / 82 Qt6 files) and identical 691-row
published metadata. The existing Run fixture covers both segmentation families.
YOLOv8s real Run saves one bus, four people and one tie, with closed vertex counts
27/23/22/20/15/14; both Qt-major sidecars have exact source vertices and maximum
score error 3.5762787e-7. Preserve appends all six instances. Public sample catalog
and warm-cache preparation pass on both majors; cold download is not claimed.
The v236 Qt5 build was correctly rejected when concurrent SDK example metadata
changed during compilation; v239 repeats against a stable current snapshot.
The 330 asset records themselves remain unchanged by that SDK edit.

Runner 186/186, inventory 31/31 and strict plugin boundaries pass. The manifest
regains HEAD's one-space indentation without changing parsed values, ordering
or any threshold. Inventory v243 still declares 45 checkpoint dependencies across
204 configs / 91 adapters; the structural checker does not qualify any of the
204 complete workflows. The other four YOLOv8 segmentation sources are being
audited separately in v241; source download/parameter identification alone is
not implementation or numerical acceptance. Grounding CPU 23/23 passes; actual
Vulkan, later CUDA, full OCR and the older 57-registration dual-Qt aggregate
still need terminal reports. The new segmentation GPU rows remain serialized
behind the existing queue. Publication stays held and vendor-service acceptance
retains the user's explicit deferral. Both root TODOs must remain. No RF-DETR
source was changed for this checkpoint.

Evidence under `build_app/Testing/parity-continuation/model-port-inspection/`:
`yolov8s-seg-v227-source/`, `yolov8s-seg-v233-controls/`,
`yolov8s-seg-v237-quantization/`, `yolov8s-seg-v239-ui-build/`,
`yolov8s-seg-v240-readback/ui-source-polygons.json`,
`yolov8s-seg-v244-source/cpu/validation.json`,
`upstream-52017c-v243-inventory.json` and `continuation-v245/readback.json`.
All earlier failed and superseded receipts remain intact.

### Segmentation source semantics and retained quantization failures — 2026-12-03 (v210–v226)

YOLO26s segmentation reuses the published F32/F16/Q8 GGUFs and the existing
AICore graph. All 118 learned Conv/ConvTranspose groups (236 tensors) are
uniquely identified against the pinned official source, with no unmatched
parameters. One shared offline truth asset and six structured scenarios expand
to nine rows per backend. ONNX is used only by the offline reference probe.

The existing mask owner now exposes an explicit probability-bilinear policy
and borrowed cropped canvas windows. qAnyLabeling applies the pinned source's
probability interpolation, crop, fragment filtering, first-contour selection,
closed polygon and inverse coordinate mapping. Its old nearest/largest path
was not equivalent. Other consumers retain the legacy nearest/logit behavior,
including the nonzero legacy setter contract. No parallel inference engine,
published model, model-catalog or digest-header change was introduced.

Qt5 and Qt6 each pass ten owning registrations three times with zero skips,
unchanged frozen artifacts (189/82 files), verified library resolution and
identical metadata for all 691 published exports. Real Run saves four closed
F32 bus/person polygons; their 28/25/16/20 vertices agree exactly with the
pinned source on both Qt majors. The public sample API verifies/prepares the
source fixture from a warm cache; this is not cold-download evidence.

CPU v222 completes 7/9 with unchanged execution artifacts. All F32/F16 and
all empty-input rows pass. F32 bus/low-threshold masks have IoU 1 and polygon
error 0. Q8 bus mask IoU is 0.99195854, but polygon error is 103.15857408 px
and one polygon has a different vertex count, failing the unchanged 5 px /
zero-unmatched bounds. Q8 low-threshold returns 14 versus 16 source boxes,
score error 0.05867527, minimum mask IoU 0.82777778 and six unmatched polygons.
The prior v219 empty-reference failure remains; v222 handles the upstream's
None mask only when no detection exists and rejects missing nonempty masks.
Seven retained-output controls accept unchanged/cyclic polygons and reject
open polygons, zero masks, swapped instances, shifted points and missing
vertices. Runner 186/186 passes with strict summary-metric regression checks.

Offline parameter substitution in the official graph reproduces Q8 bus's
103.15857408 px polygon error and vertex-count mismatch. Native versus that
same-weight graph still differs (bus polygon error 84.64456938 px; low input
14 versus 16 boxes). Quantization and native arithmetic remain separate open
causes; neither substitution agreement nor a passing mask IoU waives polygon,
count or score failures. F16's tiny low-confidence masks also differ from the
same-weight framework diagnostic despite passing absolute source limits.
These diagnostic graphs do not replace the original-source acceptance oracle.

Inventory v224 records 44 checkpoint dependency declarations across 204 configs
and 91 adapters; all 204 qualified workflow consumers remain unverified by
that structural checker. Grounding CPU passes 23/23; actual Vulkan is running,
with CUDA queued. Segmentation's Vulkan/CUDA rows follow the existing serial
GPU queue; full OCR and the complete 57-registration dual-Qt aggregate remain
open. Publication remains held, vendor-service acceptance retains the explicit
user deferral, and both root TODOs must remain.

Evidence under `build_app/Testing/parity-continuation/model-port-inspection/`:
`yolo26s-seg-v210-source/parameter-identification-complete.json`,
`yolo26s-seg-v218-build/`, `yolo26s-seg-v217-readback/ui-source-polygons.json`,
`yolo26s-seg-v222-source/cpu/validation.json`,
`yolo26s-seg-v223-controls/receipt.json`, `yolo26s-seg-v225-quantization/`,
`upstream-52017c-v224-inventory.json` and `continuation-v226/readback.json`.
Earlier failed build, fixture and acceptance receipts are retained.

### Pose owner fix and OBB source reuse — 2026-12-03 (v199–v209)

The existing pose inverse transform incorrectly stepped through `(x,y,visibility)`
as pairs. It now uses the loader-validated keypoint dimension, transforms only
coordinates, and clips them to the source image. Two focused regressions cover
2D and 3D keypoints. This changes the existing private owner; it adds no public
ABI or inference engine. The source probe checks all 17 points, including
occluded points, and uses explicit summary metric paths after the retained
v201 ambiguous-metric failure. The original numeric bounds remain unchanged.

Fresh CPU source gates finish with unchanged execution artifacts: pose 7/9
and OBB 6/12. Pose F32/F16 rows and every empty-input row pass; pose Q8 count,
score and visibility failures remain. OBB reuses the published 1024-input
F32/F16/Q8 GGUFs and existing graph. F32 passes all four OBB scenarios. At
confidence 0.9, source/native F32 return 38/38 boxes, F16 38/36 and Q8 38/44;
the default/low-threshold F16/Q8 sets also differ. Independent substitution
of quantized parameters in the official graph demonstrates weight-induced
differences and also leaves native arithmetic differences; neither is waived.

Both owning checkpoints pass five CTest registrations 3x on each Qt major,
zero skips, unchanged frozen files, audited library resolution and identical
metadata for 691 published exports. New offline truth assets pass the public
native sample API from a warm cache; cold-download acceptance is not claimed.
Runner 185/185, inventory 31/31, strict plugin boundaries and retained-output
negative controls pass. No published model/catalog/digest or RF-DETR change
was needed for these pose/OBB checkpoints.

Inventory v209 records 42 checkpoint dependency declarations across the same
204 configs / 91 adapters; all 204 qualified workflow consumers remain open
in that structural audit. Grounding CPU 23/23 passes; actual Vulkan, subsequent
CUDA, full OCR CPU/GPU, complete 57-registration dual-Qt and YOLO GPU gates
still need terminal reports. Publication remains held and vendor-service
acceptance retains the explicit user deferral. Both root TODO documents remain.

Evidence under `build_app/Testing/parity-continuation/model-port-inspection/`:
`yolo26s-pose-v199-source/`, `yolo26s-pose-v200-build/`,
`yolo26s-pose-v202-source/cpu/validation.json`, `yolo26s-pose-v203-controls/`,
`yolo26s-obb-v204-source/`, `yolo26s-obb-v205-build/`,
`yolo26s-obb-v207-controls/`, `yolo26s-obb-v208-source/` and
`upstream-52017c-v209-inventory.json`. Earlier failed receipts remain intact.

### YOLO26 reuse and audited continuation — 2026-12-03 (v194–v198)

The pinned YOLO26s source reuses the existing published F32/F16/Q8 GGUFs and
the existing native graph. All 102 learned convolution groups are uniquely
identified; small BN-fusion rounding differences mean this is not bit-exact
weight identity. The existing source probe now executes the pinned end-to-end
postprocessor. One shared offline source asset and six manifest scenarios
cover nine rows per backend; no inference graph, converter, published model,
model catalog or digest-header change was needed for this family.

Fresh CPU source gates finish with unchanged execution artifacts: YOLOv8
39/45, YOLO11 8/9 and YOLO26 7/9. Every F32/F16 row passes. The retained Q8
failures still fail the original count/score/box limits. For YOLO26, exact
dequantized Q8 parameters in the official graph already produce maximum score
error 0.02786982 against the unchanged 0.02 bound and 16 low-threshold boxes
versus 15 upstream. Changing native arithmetic alone cannot eliminate those
parameter-quantization failures. The generic YOLO default regression still
fails strict preflight because it lacks a structured numeric threshold.

Qt5 and Qt6 each pass the four owning catalog/asset/plugin registrations 3x,
with zero skips, frozen-library loader audits and unchanged artifacts. Both
retain identical metadata for all 691 published export rows; the public native
sample API verifies/prepares the new pinned source fixture from a warm cache.
This does not establish cold-download acceptance. Both Qt majors also finish
the existing 21-registration focused gate 3x, zero skips and unchanged files.
The v190 owning catalog gates and v192 picker repetitions now pass on both Qt
majors, superseding their earlier queued status below.

The new Grounding CPU gate passes all 23 scenarios with an empty failure list
and unchanged execution artifacts. v198 removes an unrelated OCR/full-Qt wait
from the first serialized GPU stage: Grounding Vulkan then CUDA are running;
heavy OCR stages still wait for OCR CPU and the complete Qt aggregate. All
remaining GPU results require terminal reports. OCR CPU and the complete
57-registration dual-Qt aggregate remain open.

The inventory now records 38 source dependency declarations across the same
204 configs / 91 adapters; none is a substitute for a qualified workflow
consumer. Sharing YOLO26 weights does not qualify TrackTrack, SAHI or a
TensorRT-engine configuration. Runner 184/184, inventory 31/31, strict plugin
boundaries and C API coverage (1225/1248, target 95%) pass. Publication remains
held, and vendor-service acceptance remains explicitly deferred. Both root
TODO documents must remain.

Evidence root: `build_app/Testing/parity-continuation/model-port-inspection/`:
`yolo26s-v194-source/{registration-receipt,parameter-identification,quantization-diagnosis}.json`,
`yolo26s-v195-build/`, `yolo26s-v197-source/receipt.json`,
`yolo11s-v190-source/receipt.json`, `yolov8-v191-source/receipt.json`,
`dual-qt-aggregate-v163/qt{5,6}-focused-v182.json`,
`restart-v165/{cpu-receipt,queue-dependency-repair-v198}.json` and
`upstream-52017c-v196-inventory.json`.
The v196 unrelated-model preflight failure is retained separately; v197
selects exactly the three YOLO26s models before inference.

### YOLO11 exact-source conversion and runner repair — 2026-12-03 (v188–v191)

The existing YOLO graph/converter now consumes the pinned YOLO11s export:
87 learned convolution groups and all 175 F32 GGUF tensors are accounted for
and bit-exact. Three local recipes, two offline source assets and six source
scenarios expand to nine rows per backend. Catalog labels say acceptance
pending; download URLs remain empty. No second inference engine or production
ONNX dependency was added. The plugin reads the existing public catalog.

The first CPU gate passes eight of nine rows. Q8 low-threshold count is
28 versus 26 upstream. Exact dequantized weights in the official graph yield
27 boxes; the native F32 graph with those same weights also yields 27, with
maximum score error 5.365e-7 and center error 0.000145 px. This separates
weight quantization from native Q8 arithmetic without qualifying either
source mismatch or relaxing count checks. Failed original reports remain.

The runner's final identity check now reloads both the manifest and its native
sample catalog, fixing a false changed-manifest failure. Its 184 tests and
the inventory's 31 tests pass, including separate manifest/catalog mutations.
Fresh source closures use the repaired runner; the frozen inference libraries
and numeric thresholds are unchanged. Qt6's four owning catalog/plugin tests
pass 3x with zero skips and unchanged artifacts; 691 published rows retain
identical metadata. Qt5 waits for the shared pybind build before its owning
build and fresh YOLO11 CPU gate. Published URL assertions remain strict;
three local recipes require empty URLs and explicit pending labels instead.

YOLOv8's retained initial CPU report has 39/45 numeric passes and six Q8
failures. v191 repeats its complete source matrix with the runner repair.
The default matrix also lacks a structured numeric accuracy threshold; its
strict preflight was not weakened and default acceptance remains open.

The inventory has 35 source dependency declarations across 204 configs / 91
adapters, but 204 qualified consumers remain unverified by that structural
checker. Shared YOLO11 weights do not qualify BoT-SORT or SAHI workflows.
Full dual-Qt, Grounding 23-row, OCR 161-row and serialized CUDA/Vulkan gates
remain open. Publication stays held; vendor-service acceptance retains the
operator's explicit deferral. Both root TODO documents must remain.

Evidence root: `build_app/Testing/parity-continuation/model-port-inspection/`:
`yolo11s-v188-source/durable-converter/`,
`yolo11s-v188-source/native-quantization-isolation.json`,
`yolo11s-v190-build/`, `yolo11s-v190-source/`, `yolov8-v191-source/`,
`yolov8-v186-source/receipt-before-runner-identity-fix-v191.json` and
`upstream-52017c-v190-inventory.json`.

### Published catalog boundary and fresh fixture repair — 2026-12-03 (v185–v188)

The aggregate SDK catalog includes local conversion recipes with empty download
URLs. The validation exporter now omits those recipes at its existing published
asset boundary. Qt5 and Qt6 each export the same 691 pinned published GGUF rows;
their published metadata is unchanged. All 24 local recipes remain available
through the SDK. A published entry without a SHA-256 pin still fails, and the
common runner's 183 tests pass. The frozen inference libraries are unchanged.

The fresh five-scale YOLOv8 source gate selects exactly 15 weights and expands
to 45 rows per backend. CPU inference is running with two process attempts per
row; Q8 failures remain visible. Existing default regression and actual
CUDA/Vulkan runs are still required. Earlier attempts that failed catalog
preflight are retained and establish no inference acceptance.

Qt6's first v182 focused repetition skipped the generic Run path because its
container asset mirror omitted the RAM demo. The failure is retained. All 68
RAM dataset members were verified against the shared sample catalog and copied
to the mirror; the same frozen binaries and assertions are rerunning in v187.
Qt5's focused gate and the complete 57-registration aggregate remain open.
Grounding 23-row and OCR 161-row CPU runs continue; their GPU queue remains
serialized. YOLO11s source acquisition/reuse inspection has started, without
claiming a new executable port or introducing another inference engine.

Evidence root: `build_app/Testing/parity-continuation/model-port-inspection/`:
`catalog-v185/receipt.json`, `yolov8-v186-source/receipt.json`,
`dual-qt-aggregate-v163/qt6-focused-v182-before-fixture-repair-v187.json`,
`dual-qt-aggregate-v163/qt6-fixtures-v187.json`, and `yolo11s-v188-source/`.

### Published YOLOv8 reuse and quantization readback — 2026-12-03 (v178–v184)

The five published YOLOv8 F32 models reuse the exact upstream learnable
weights and biases: 63 convolution groups each for n/s, 83 for m, and 103
each for l/x. Every fixed DFL convolution and every remaining GGUF weight is
accounted for. The missing l/x F32 files were acquired through the existing
native catalog service and verified against their catalog digests. This is
weight identity, not inference qualification.

YOLOv8s passes three original-image F32 CPU smoke scenarios. YOLOv8n's
nine-row CPU source gate passes seven rows over two process attempts each:
all F32/F16 rows and Q8 empty input pass; Q8 bus/low-threshold rows fail.
The Q8 bus center error is 6.13048 px against the unchanged 2.5 px limit.
An independent diagnostic evaluates the exact dequantized GGUF weights in
the pinned source graph: those weights alone already produce 5.79352 px
error and the low-threshold count mismatch. Native-versus-same-weight
comparison remains below 0.8 px, but does not replace independent source
truth. No arithmetic rewrite, threshold relaxation, result reassignment or
published-weight overwrite was made to hide this failure.

Four source checkpoints and 24 additional scenarios are now declared in the
shared sample catalog/common manifest. Together with s, five scales expand
to 45 full source rows per backend. The v183 inventory reports 32 checkpoint
dependency declarations across the unchanged 204 configs / 91 adapters;
none is automatically an accepted executable port. CPU/CUDA/Vulkan source
runs and the existing default YOLO regression still require terminal audited
receipts. ONNX files are offline truth fixtures only; native inference remains
in the existing monolithic AICore GGML owner.

Qt6 v172 passes 13 focused registrations three times with unchanged runtime
hashes. Qt5's cases also pass, but a shared runtime changed during that run,
so its artifact gate fails. The v176 physical-copy attempt additionally
exposed absolute RUNPATH entries that could still load shared build libraries.
The v182 continuation preserves the original 61 CTest commands/properties,
sets the frozen runtime library search path, and audits actual resolved
libraries before 21 focused registrations and the complete 57-registration
aggregate, three times per Qt major. Earlier invalid receipts are retained.
These fresh gates remain open; neither root TODO document is complete.

Evidence root: `build_app/Testing/parity-continuation/model-port-inspection/`:
`yolov8-v173-source/v178-smoke/`, `yolov8n-v175-source/cpu-v179/`,
`yolov8n-v175-source/quantization-diagnosis-v180.json`,
`yolov8{m,l,x}-v177-source/tensor-inspection.json`,
`upstream-52017c-v183-inventory.json`, `yolov8-v183-source/`, and
`dual-qt-aggregate-v163/*v182*`.

### Native cache and YOLO source reuse continuation — 2026-12-03 (v170–v177)

The shared native asset SDK requires a verified content ledger. A local GGUF
with no download URL must therefore be prepared asynchronously through the
existing downloader, even when its bytes are already present. The picker now
checks presence without pretending that it has verified a pinned digest; Run
performs that verification. The Run-path fixtures stage regular model files
and wait through the actual `Preparing` state. The earlier v166/v171 failures
and their fixes remain recorded; unchanged assertions are being rerun.

The new YOLO source audit reuses the existing AICore graph and published
GGUFs. YOLOv8s and YOLOv8n learnable convolution weights and biases are
bit-exact against the pinned upstream release checkpoints; DFL constants are
also verified. YOLOv8s's observed image difference comes from the canvas:
upstream uses fixed square LetterBox padding, while the existing runtime's
default reduces padding modulo stride. An additive context option selects the
source-compatible canvas in qAnyLabeling and preserves existing callers'
default. No second inference implementation or production ONNX runtime was
added. Weight identity and the same-canvas diagnostic do not qualify a port.
Six source scenarios (nine F32/F16/Q8 rows, including low threshold and empty
input) are registered with the existing independent-source numeric limits.

Both Qt majors completed the v172 owning-target builds. Focused repetitions
are still being read back. An unrelated pybind build changed the shared Qt5
`libAICore.so` during that repetition, so that report cannot establish frozen
artifact acceptance even if its cases pass. The v176 continuation copies
physical runtime dependencies and rebases the original CTest commands and
properties. Its 21 focused registrations and the complete 57-registration
aggregate retain three repetitions per Qt major, real assets, and zero skips.
These replacement gates and the YOLO CPU/CUDA/Vulkan numeric runs remain
pending until their receipts are terminal and audited.

The point-cloud mapping checker currently passes all 368 rows: 247 covered,
114 adapted, seven explicitly excluded and zero gaps. This scoped UI mapping
does not close the 204-config / 91-adapter model migration. The refreshed v174
inventory has 28 source dependency declarations; it deliberately does not
infer executable qualification from them. Fresh Grounding 23-row and OCR
161-row CPU gates continue; their Vulkan/CUDA legs remain serialized in the
existing queue. The live vendor API and publication retain their prior status.
Neither root TODO document may be deleted on this partial evidence.

Evidence root: `build_app/Testing/parity-continuation/model-port-inspection/`:
`dual-qt-aggregate-v163/`, `yolov8-v173-source/`,
`yolov8n-v175-source/tensor-inspection.json`,
`upstream-52017c-v174-inventory.json`, `restart-v165/`, and `ocr-full-v161/`.

### IDE restart recovery — 2026-12-03 (v156–v166)

Acceptance is still **incomplete**. The pinned inventory remains 204 configs /
91 adapters; v162 verifies 25 source dependency declarations after checking
that the old PPOCR classifier URL has byte-identical content. This is not 25
qualified ports: all executable consumer/release bindings remain explicit
open work. Neither root TODO document may be deleted on this evidence.

The IDE restart interrupted the v144 Grounding runs and the incomplete v160
OCR closure. Their logs and prior receipt states are preserved in
`build_app/Testing/parity-continuation/model-port-inspection/restart-v165/interrupted-runs.json`;
stale RUNNING states do not establish a completed run. Detached continuation
processes now use the verified, physically copied v161 runtime (141 hashed
files), whose inference library is unchanged from v154. CPU runs cover the
complete 23 Grounding and 161 OCR scenarios. GPU work waits for those CPU
source gates, since OCR can invoke an independent GPU reference, then runs
Grounding Vulkan/CUDA, the selected OCR/SCRFD follow-up, and complete OCR
CUDA/Vulkan in sequence. These are pending gates, not PASS receipts.

The v161 OCR closure includes the previously missing bench/orientation
executables and offline helper scripts. Four representative closure smoke
scenarios pass both attempts with unchanged artifacts. Eight existing
quantization limits were made explicit in structured accuracy checks using
the unchanged values already enforced by their probe arguments; no numerical
limit was relaxed. The common runner's 183 tests, inventory's 31 tests and
strict plugin boundary check pass after the changes.

Two qAnyLabeling tests now consume `aicore_sample_catalog_*` instead of reading
the removed `input_assets` array directly from the validation JSON. Archive,
member, size and SHA-256 assertions are preserved. Complete Qt5/Qt6 builds and
the original 57-registration aggregate are in progress. The Qt6 source copy
was refreshed coherently and CMake regenerated the embedded sample catalog /
private archive dependency; OpenCV is restored to retain all three video/SAM
registrations. Missing targets are not removed from the acceptance selection.

SCRFD diagnosis isolates its low-threshold divergence to the embedded GGML
graph outputs: supplying captured heads to the pinned source postprocessor
reproduces the native typed detections. Temporary F32 convolution/sigmoid
experiments correct some counts but still fail ordered source comparison;
none was promoted to production and the four CPU failures remain open.
RF-DETR retains the scoped ten-file change (117 added / 120 deleted lines);
its five GPU low-threshold failures remain open, without another engine or
broader arithmetic rewrite. Publication and live vendor-service status remain
unchanged.

Evidence root: `build_app/Testing/parity-continuation/model-port-inspection/`:
`upstream-52017c-v162-inventory.json`, `ocr-source-alias-v162/`,
`ocr-full-v161/closure-smoke/validation-cpu.json`, `restart-v165/`,
`dual-qt-aggregate-v163/` and `scrfd-v156-raw/corrected-fixture/raw-comparison.json`.

Current acceptance checkpoint (2026-12-03, v155): **incomplete; retain this
file and TODOS2.md**. The pinned inventory has 204 configs / 91 adapters and
23 checkpoint dependency declarations; declarations do not qualify ports.
D-FINE passes 23 scenarios on each of CPU/CUDA/Vulkan. RF-DETR passes
21/21 CPU, 17/21 CUDA and 20/21 Vulkan; five GPU low-threshold cases remain
open. Custom GGUF import/file-management dual-Qt acceptance is closed within
its recorded scope. Fresh Grounding 23-row backend runs and the corrected
standalone OCR backend-loader regression continue. SCRFD's existing engine
and dual-Qt workflow are reused; its strict source CPU gate passes 4/8 and
the four low-threshold failures remain open. See the v154/v155 continuation
at the end of this file for evidence. No full migration/release PASS or
completion-triggered document deletion is warranted.

## Exact RF-DETR source continuation — 2026-12-03 (v92–v94)

The existing RF-DETR GGML owner now accepts pinned X-AnyLabeling Nano, Small,
Medium, Base and Base-COCO exports through five local F32 catalog entries.
The offline converter verifies source/config/template digests, reconstructs
QKV tensors, omits training groups, and preserves the Base export's fixed
position grid and pruned backbone. Application inference uses the public
typed AICore API and native GGML; ONNX Runtime is limited to the truth probe.

Nano/Small/Medium pass nine CPU scenarios (18 process attempts), including
positive bus images, explicit negative synthetic images and exact ordered
300-result low-threshold comparisons. F32 convolution inputs correct the
source-profile drift caused by the stock F16 im2col operation; the legacy
model path retains its previous numerical choices. Qt5 and Qt6 each pass
the three RF-DETR registrations three times. The expanded five-checkpoint,
15-scenario CPU gate is running; Vulkan/CUDA wait behind the active full
Grounding and OCR gates. Evidence is under
`build_app/Testing/parity-continuation/model-port-inspection/rfdetr-v91`,
`rfdetr-v93` and `rfdetr-v94`.

The current structural inventory binds 15 of 204 configurations across the
91 adapter types. These are dependency declarations, not 204 completed model
ports. Official RF-DETR Large has a 768-channel backbone and two projector
levels (80/20), unlike the existing same-name 384-channel single-level GGUF;
its SHA-pinned topology receipt remains separate from implemented ports.
Publication and live vendor-service acceptance retain their existing status.

### Custom GGUF acceptance update — 2026-12-03 (v88)

The four affected workspace and real Run registrations now pass three times
on **Qt5 5.15.2 and Qt6 6.4.2** (12 executions per major). Both receipts confirm
unchanged runtime artifacts. Coverage includes import/persistence/missing-file
references, reference-only removal, cancelled/confirmed cache-file deletion,
renamed classification and OCR models, and a renamed multi-file VLM with its
companions retained in the shared cache. OCR language now comes from the
existing `ocr.source.name` GGUF metadata instead of the external filename.
The seven selected post-fix OCR CPU numerical scenarios also pass; CUDA and
Vulkan are queued. This closes the scoped custom-import/file-management Qt
gate, not the complete upstream migration or release matrix.

Evidence: `build_app/Testing/parity-continuation/model-port-inspection/custom-gguf-v84/dual-qt-custom-import-v88-closure.json`.

### Continuation checkpoint — 2026-12-03 (v83–v87)

The complete final-runtime 23-scenario Grounding regression is running from a
physically frozen runtime on Vulkan, then CUDA and CPU. Exact upstream D-FINE
S/M/L/X detection checkpoints now pass all eight CPU scenarios; their GPU
matrices are queued. Custom GGUF import/reference persistence and per-file
management are implemented in the existing picker. Real classification and
multi-file VLM import tests pass; the paired OCR test found a filename-derived
language-tag defect, whose owner fix and dual-Qt repeat verification are in
progress. The current evidence paths and unfinished 204-config migration are
recorded in the v83–v87 checkpoint in `TODOS2.md`. No complete 204-model or fresh
23-row three-backend PASS is claimed by this checkpoint.

### Verified continuation checkpoint — 2026-12-02 (v81/v82)

All three OpenVision F32 consumers now pass their unchanged source-truth gates
on CPU/CUDA/Vulkan (9 rows, 18 successful process attempts). The strict F32
operand hint fixes the two Vulkan 2 px bus divergences at their existing GGML
owner; both bus errors are now 0 px. Shared AICore SAM2 inference and published
`Asher-1/sam3-gguf` weights are reused without another implementation.
Evidence: `build_app/Testing/parity-continuation/model-port-inspection/grounding/common-v81-scoped-strict-f32/receipt.json`.
This focused final-source result does not certify a new full 23-row Vulkan run.

The exact-model/cache picker and populated-cache image/region VLM workflow pass
repeated real-GL workspace checks on Qt5 5.15.2 and Qt6 6.4.2. The earlier Qt5
cached-window timeout does not reproduce with xvfb/xcb. Current receipts, the
204-config / 91-adapter inventory pin, remaining migration/UI/release work and
the user-deferred vendor-service boundary are recorded in the v81/v82 checkpoint
at the top of `TODOS2.md`; historical continuation paragraphs below are retained.

### Latest close-out status — 2026-12-02

The gap-free upstream inventory remains 247 covered / 114 adapted / 0 gap /
7 excluded. After isolating both QSettings formats, complete point-cloud UI
CTest runs pass three repetitions on each Qt major. Separately enabled real
KITTI projection/screenshot checks also pass three times per major. Evidence
is retained in `model-port-inspection/grounding/*repeat3-v25.log` under the
existing `build_app/Testing/parity-continuation` root. Final complete dual-Qt
aggregate verdicts remain pending. Native model backend/publication acceptance
is tracked in the latest table in `TODOS2.md`; Florence full CPU/CUDA/Vulkan
each pass 56/56, and the combined grounding CPU report passes all 23 consumers.
The full Grounding Vulkan queue resumed on 2026-12-02: five canonical scenario
reports are verified, while the sixth scenario is being rerun after foreign
facet/view-review GPU contexts interrupted four attempts. Those interrupted
attempts remain excluded from acceptance; see the latest `TODOS2.md` table.

### Current continuation status — 2026-12-01

This table supersedes the historical export rows below. The upstream pin is
`52017c623014d5c8f23bce90761d9f1df9a8a9e1`.

| ID | Current result | Evidence / remaining gate |
|----|----------------|---------------------------|
| s2b4c / s2b4c-rest | All 368 rows dispositioned: 247 covered, 114 adapted, 0 gap, 7 excluded | `check_pointcloud_upstream_map.py --upstream ... --fail-on-gap` passes. Adapted rows retain their exact native API, precision, layout and acceptance differences; this count is not a claim of identical Python interfaces. |
| s2 / s2b | Point Cloud cluster implementation complete within the mapped native scope | Camera animation/axes; packed instance filters; separate GPU attributes and revisions; class configuration persistence and discard; transactional rendering; queued navigation; import cancellation and malformed archives; cuboid controls. |
| s2c | Focused dual-Qt and translation gates passed; aggregate validation in progress | After the shortcut-search lifetime fix, Qt5 5.15.2 and Qt6 6.5.3 each pass 156/156 UI cases three times, including the real upstream KITTI fixture. Qt6 focused CTest 5/5 passed after the revision-order fix. Three translation catalogs are synchronized with no unfinished PointCloud messages and valid placeholders. ASan/UBSan/LSan document tests pass 34/34; importer tests pass 4/4. ASan UI cases pass 156/156 with no invalid-access/UB report, but LSan still exits 1 on glib/fontconfig allocations (62,533 bytes / 1,566 allocations); the product shortcut-search allocation is fixed. Final Qt5 aggregate CTest remains deferred until the isolated OCR GPU matrix finishes. |

Qt6 evidence compiles the actual PointCloud, camera, canvas and import owners
in a focused source build. It does not certify the full Qt6 application/VTK
closure or native Windows/macOS. Existing staged work and unrelated VTK work
remain preserved.

| ID | Item | Status |
|----|------|--------|
| s2b4c | remaining clusters, one at a time: camera_controls / display_updates / cuboid_interaction / … — next: camera_controls | IN PROGRESS — detection_panel cluster closed out (see Completed); camera_controls is next |

## Pending

| ID | Item | Status |
|----|------|--------|
| s2b4c-rest | remaining clusters after detection_panel: camera_controls (8) / display_updates (8) / cuboid_interaction (8) / dialog (5) / … — 52 gap rows in 14 files, one close-out each | PENDING |
| s2 | Phase 2 umbrella | PENDING |
| s2b | Phase 2 non-UI clusters umbrella | PENDING |
| s2c | Phase 2 close-out: final `ctest`, map validator, audit, `.ts` lupdate (the wizard's `This step is optional. You can create the task now.`, and the workspace_controls strings `Select an instance first.` / `Transfer %1 points from their existing instances? …` / `Excluded %1 points belonging to other semantic classes.` / `Mark as reviewed` / `Mark as not reviewed` / `Open this frame before marking it as reviewed.` among the staged strings) | PENDING |

## Completed

### Phase 1 — io layer (8 gaps of `test_io.py`)

| ID | Item |
|----|------|
| io1 | Shared frame discovery (natural order), error-path prefixes, invalid-coordinate indices, warnings channel |
| io2 | PLY integer overflow, dangling label links, hard-link overwrite guard, create parent dir on save |
| io3 | Fixes found by testing: binary PLY vertices skipped wholesale, velodyne label path containing `..`, defects in the test itself |
| s1a | Read upstream `_check_unchanged` / `_atomic_write` and the 8 gap tests verbatim |
| s1b | Port the read-consistency guard (fstat/stat signature) + tri-state label permissions |
| s1c | Re-read source point count on save (split PLY/PCD header parsing) |
| s1d | Class-config validation matches upstream errors (incl. `0.0` literal, anchored matching fix) |
| s1e | Add the 8 gap gtest cases (25/25 green) |
| s1f / verify1 / map1 / audit1 | Rebuild, gtest, ASan, ctest, map + 8 rows (gap 192→184), audit section appended |
| link | Fix test-target link closure (camera/dataset/importer needed `Document.cpp`) |
| docs | Gap map, en/zh_cn docs, `.ts` updated |
| verify | Rebuild, ASan + gtest, `ctest -R qanylabeling`, 9 probes re-run |
| audit | `UPSTREAM_PARITY_AUDIT.md` Point Cloud chapter for that round |

### Phase 2 — clusters by upstream test file

| ID | Item |
|----|------|
| s2a | Inventory the 184 gaps, prioritise per file cluster |
| s2b1 / s2b2 | model cluster (`test_model.py`, 7 gaps): instance-key validation, delete/merge single-step edits; close-out 31/8/2/1/1/9, ASan 0, ctest 50/50, map gap 177 |
| s2b3 / s2b3x | export cluster (`test_export.py`, 4 gaps): implementation + tests, ASan 0, ctest 50/50, map gap 173 |
| s2b3c | `test_export_dialog.py` 3 gaps: map gap 170 |
| s2b4 | Inventory of the remaining 150 gaps: autosave 16 / selection 14 / task_dialog 13 / dialog 12 / viewport 11 … |
| s2b4a / s2b4a1 / s2b4a2 / s2b4v | Data cluster: implementation + 4 cases, 33/16, ASan 0, ctest 50/50, map 165 gaps, audit appended; create-box-from-instance, instance-list dual-task rebuild, save error with path |
| s2b4b / s2b4b-zoom / s2b4b-move / s2b4b-gesture / s2b4b-side / s2b4b-merge | `test_cuboids.py` gaps all dispositioned (0 open): named zoom-limit constants + 2 cases (map 163), `PointCloudView` lifted to its header + `camera()` accessor, 13 gesture gaps → 11 covered + 2 adapted (UI 29 PASS/1 skip, map 150), 4 side-view cases green, merged re-check |
| s2b3b | import / autosave / selection clusters — CANCELLED (merged into s2b4) |
| s2b4c-autosave | autosave cluster: read the upstream tests verbatim and the matching plugin implementation |
| s2b4c-autosave-prod | autosave cluster product code: output-directory session, source fallback, overwrite confirmation, `changeOutputDirectory()`, autosave gating on an active selection |
| s2b4c-autosave-tests / -verify / -map | autosave close-out: the blocking modal was the `QDialog` inside `loadFrame`'s progress path; the probe timer is gone, 16 rows dispositioned, gtest 43/1 skip/0 fail, ASan 0, ctest 51/51, map gap 116, audit section |
| s2b4c-selection | selection cluster (14 gaps of `test_selection.py`): real GL surface-owner fixture + viewport tests, map gap 116, audit section |
| s2b4c-viewport | viewport cluster (11 gaps of `test_viewport.py`): 3 product fixes (control-click pan, orbit view label, empty-finish early return) with a 6/3 A/B, 9 cases, 64/63/1 skip, ASan 0, ctest 51/51, map 148/97/116/7, audit section |
| s2b4c-dialog | dialog cluster (12 gaps of `test_dialog.py`): 1 product fix — the shortcut dialog advertised `Previous/Next frame` keys bound nowhere (`navigateFrame` was dead code); the actions now exist behind upstream's focus guard and `showShortcuts()` reads the bindings back. A/B 5 pass/1 fail → 6/6; 6 new cases, 70/69/1 skip, ASan 0, ctest 51/51, map 150/102/109/7, audit section; `.ts` needs no new entry (`Previous/Next frame` already translated in all three locales) |
| s2b4c-task-dialog | task_dialog cluster (13 gaps of `test_task_dialog.py`): the wizard existed from the concurrent rewrite and came under tests now — 4 product defects fixed (task-switch drafts dead through the `int(bool)` index slip and the wrong Load-classes button text, the task color mode clobbered by its own tab switch, the wizard footer/camera-row right-edge alignment broken three layers deep — fixed size + gutter indent + one embedded sources row + `showEvent` re-activation — and Enter reaching buttons other than Next), plus the upstream output-resolution semantics. A/B 5 pass/7 fail → 12/12, 13 new cases, 83/82/1 skip, ASan 0 (environment stacks only), ctest 51/51, map 162/103/96/7 (validator exit 0), audit section; the wizard's `This step is optional. You can create the task now.` waits for the s2c `lupdate` pass |
| s2b4c-controls | controls cluster (10 gaps of `test_controls.py`, all covered): the toggle_selection press branch + swallowed release on `PointCloudListWidget` (a plain second click on the selected row now clears), the new `PointCloudClassDialog` (inline name/color/ID validation, embedded 22px color preview, locked editing ID, `pickColor` virtual as the color-dialog injection point), and a real product defect — `pointCloudSvgIcon` asked for `pointcloud-upload.svg` while the resource is `upload.svg`, so every upload icon rendered empty; aliased next to the rotate-cw/new precedents. Two A/Bs (toggle branch off → RepeatClick fails; alias off → upload icon `painted=false`). 12 new cases, 95/94/1 skip, ASan 0 (environment stacks only), ctest 51/51, map 172/103/86/7 (validator exit 0), audit section; the dialog's strings join the s2c `lupdate` pass |
| s2b4c-workspace-controls | workspace_controls cluster (`test_workspace_controls.py`, 14 rows dispositioned — 10 gaps → 11 covered + 3 adapted): the confirmed product defect — `applySelection` targeted `currentSemantic()` for add/remove/split instead of the selected instance's class (upstream `_apply_selection` uses `key[0]`), now with the `Select an instance first.` guard, the transferred-points confirm (default No) and the excluded-points message suffix; `setLoading` implemented (6 file/edit actions + central widget + toolbars + navigation-focus restore) with an RAII guard in `loadFrame`, `updateSelectionActions`/`updateInstanceActions` wiring (finish/cancel/locate/merge/operation enabled + checked fallback, instance-row `RemovableRole`), `toggleReviewed` extracted with the review-dot semantics, `confirmSaved` no longer cancels the active polygon (upstream `_leave_decision` only cancels detection), and viewport instance highlight (`setSelectedLabels`, upstream's `color*0.4 + [1,0.85,0.2]*0.6` tint) driven from the instance selection. A/B: target-class row reverted → add modal-blocks on the `requireInstance` reject (qualitative); `setSelectedLabels({})` → SecondClick fails cleanly. 13 new cases, 108 tests = 107 PASS / 1 skip, ASan 0 (environment stacks only), ctest 51/51, map 182/103/76/7 (validator exit 0), audit section; six new strings join the s2c `lupdate` pass |
| s2b4c-integration | integration cluster (`test_integration.py`, 10 rows dispositioned — 8 covered + 1 adapted + 1 excluded): the upstream ordered vetoable workspace close chain in `AnnotationWindow::closeEvent` (image → point cloud leave decision → training → video `isVisible` veto → `closeAfterApproval`), `PointCloudWindow` query/execute split (`confirmSaved` repeatable, `closeAfterApproval` one-shot with `m_closeApproved` + `WA_DeleteOnClose`), minimize-restore via `showNormal`, and a real defect — `VideoAnnotationDialog::confirmSave` folded Cancel into `== Discard \|\| save()` so a no-video trivial save overrode the veto; Cancel now returns false outright. A/B: four product hunks reversed → 5 pass/4 fail (exactly the minimize-restore, point-cloud-cancel, both-approve-order, video-veto cases) → restored 9/9. 9 new real-plugin `QPluginLoader` cases, ctest 52/52, ASan+UBSan 9/9 with 0 reports (environment/AICore-static-init leak stacks only), map 190/104/66/8 (validator exit 0), audit section. Two build-infrastructure owner fixes unblocked ASan: class-level `CV_DB_LIB_API` on `NormsIndexesTableType` (UBSan cross-.so typeinfo link) and a sanitized-GNU<10-only `-fno-sanitize=vptr` guard in the plugin src CMake (GCC 9.4 vptr-instrumentation miscompile of the lambda+PMF pattern in `createActions`) |
| s2b4c-ui-details | ui_details cluster (`test_ui_details.py`, 12 rows dispositioned — 8 gaps → 6 covered + 2 adapted; two of the covered rows needed no product change and were mutation-checked): two latent product defects — `buildListPanel` never added the panel to the page layout (upstream `layout.addWidget(panel, 1)`), so every panel sat unmanaged at (0,0) with its 100 px sizeHint inside a 280 px page and the row control columns (from `visualRect().right()`, ~170 px for a class row) fell outside the ~90 px viewport; and the rotation handle's link line started at the top-center resize handle and painted over its white hover highlight (now the upstream unlinked `rotate-cw` glyph). Plus `setHeaderLayout`/`alignHeader` (upstream `set_header`/`_align_header`, recomputed on viewport `Resize`), the segmentation header lock-all action, the frame-row padding/flush indicator that puts the result checkbox under the panel toggle, extents-only orthographic overlays (the `#id` label stays in the main 3D view), and `DontUseNativeDialog \| DontUseCustomDirectoryIcons` on all seven point cloud choosers. `show()` keeps `ensurePolished` + `layout()->activate()` but the upstream `grab()` was **deleted**: offscreen-rendering a hidden `QOpenGLWidget` initializes GL against a throwaway context and the real show re-runs `initializeGL` with stale function pointers (gdb: SIGSEGV right after `enableAttributeArray(0)`; `grabFramebuffer()` fails identically) — row recorded adapted. The redundant constructor `QPalette::Window` + `setAutoFillBackground` hunk was deleted after a QSS probe proved the stylesheet owns the window background. A/B: six behavioral hunks reversed → 3 pass/5 fail → restored 8/8; the two baseline-passing rows were mutation-killed (control click moves the current row; `draw-cuboid` aliased to the top glyph). 8 new cases + 4 helpers, 116 tests = 115 PASS / 1 skip, ASan+UBSan+LSan 0 reports (glib/fontconfig stacks only), ctest 52/52, map 196/106/58/8 (validator exit 0), audit section |
| s2b4c-detection-panel | detection_panel cluster (`test_detection_panel.py`, 11 rows dispositioned — 6 gaps → 3 covered + 3 adapted; five rows were already correct at HEAD): one latent product defect — `headerAction` routed through `toolButton(parent, nullptr, ...)`, which creates a `QToolButton` on the scroll page with no layout and keeps only the action, while `buildListPanel` builds the real button next to the heading, so each of the four detection header actions left a second unmanaged button at (0,0) (the page reported six tool buttons where upstream has four). `headerAction` now builds the `QAction` only (upstream `_header_action`), and `toolButton` lost its dead `if (layout)` branch. New `PointCloudDetectionPanelTest` fixture mirrors the upstream `panel` fixture (100-point bin, cuboids 1/2 of class 10 and 3 of class 30, detection {10,30} / segmentation {0,10,30}, 1280x800). Undo granularity is observed through the Undo action (`canUndo()` is public, a depth counter is not, and no test-only accessor was added) — those two rows plus the layout row (no properties panel in the plugin page) are adapted. A/B: five product mutations applied together (per-task color mode not restored, `setVisible(detection)` ignoring the remembered three-view state, `setCuboidsLocked` locking every box, class lock applied per id, release hit taken from the press record) → 6/6 fail, each at its own row's assertion → restored 6/6; a sixth mutation isolated undo granularity (class lock applied three times: final flags correct, three history steps) and failed exactly the post-undo `undoEnabled()` expectation. 6 new cases, 122 tests = 121 PASS / 1 skip, ASan+UBSan+LSan 0 reports (glib/fontconfig stacks only, 46165 B / 1565 allocs), ctest 52/52 (the first attempt's only failure was `wevisone_run_path` hitting the GPU headroom guard under external load; green on re-run), map 199/109/52/8 (validator exit 0), audit section |

## Notes For The Next Round

- Upstream `_change_output_directory`, `_choose_label_directory` and
  `_choose_label_file` have no caller in v4.3.4 (dead code, no toolbar entry);
  the plugin therefore exposes `changeOutputDirectory()` as a public method
  instead of adding a UI entry that upstream does not have.
- Upstream `_resolve_label_path` raises a “Choose label source” dialog when a
  sequence has more than one existing candidate; the plugin has none yet
  (belongs to another cluster).
- The two class-config-only autosave tests stay `gap`: they need in-window
  class add/edit/remove, which upstream also does not expose.
- The long-lived `:95` Xvfb fixture (another session's `acvfix`) can run out
  of GLX clients; every plugin test then SEGFAULTs at startup with
  `Maximum number of clients reached` (seen 2026-11-30 across the Annotation
  suites). Wrap the ctest run in `xvfb-run -a` for a throwaway display instead
  of treating it as a regression, and do not restart or reconfigure `:95`.
- Never touch another session's in-flight files (`core/AICore/**`,
  `qAnyLabeling` grounding-dino/annotation-window additions, staged area).
  Work-tree only; no commits.
- `build_asan` real-plugin-loading tests need two owner fixes landed
  2026-11-30: `NormsIndexesTableType` class-level export (UBSan vptr consumers
  in CV_IO_LIB reference its typeinfo across the .so boundary) and the
  plugin's sanitized-GNU<10 `-fno-sanitize=vptr` guard (GCC 9.4 miscompiles
  the vptr instrumentation at -O2 in `AnnotationWindow::createActions`'
  lambda+PMF pattern — captured `this` reads as 0x1 or a `QAction*`). If a
  future sanitized build shows that symptom again, bisect with a single-file
  recompile before suspecting product code.
- The image-dirty fixture must turn off the default-on `Save Automatically`
  action before dragging: autosave saves and clears the dirty flag instantly,
  so the leave decision would never observe an unsaved image.
- Build tree: `cmake --build build_app --target <t> --clean-first` runs the
  Makefile generator's **global** `clean`, wiping every target's outputs; one
  2026-11-30 close-out spent ~1 h rebuilding 2064 targets because of it. A
  `lto1: internal compiler error: resolution sub id ...` while linking
  `pybind` (GCC 9 `-flto`) also reproduced after a from-scratch rebuild and
  then cleared on a plain tree-wide rebuild with no source change — treat it
  as compiler nondeterminism, not as a code defect, and do not chase it with
  per-target cleans.

### Continuation — 2026-12-01

- Closed all 8 camera-controls gaps: command animation and accumulation, text-focus guards, corner layout, hidden controls, fixed world axes, real-GL depth/picking and shortcut documentation.
- Closed 5 display-update gaps: packed semantic/instance visibility keys, multi-instance focus, revision-driven color updates, separate position/color/index GPU buffers, no-op/save upload checks and tool color preservation.
- Closed all 8 image-canvas cuboid gaps. Product correction: control nodes render only for selected shapes. The executed upstream geometry reference passed 120 cases / 4440 steps at `52017c62`.
- Evidence: `build_app/Testing/parity-continuation/qt{5,6}-ui-repeat.log` (134 passed, 1 capability skip per repetition, three repetitions per major); `qt{5,6}-cuboid.log` (9/9, three repetitions); `cuboid-upstream.log`. Qt6 uses the actual owning source files in the focused build, without linking Qt5 application libraries.
- Remaining: 31 gap rows; class-configuration persistence and workspace close semantics are being implemented and have not yet passed their gate. Final translation, aggregate ctest, audit and map closure remain open.

### Model-port continuation — 2026-12-01

- The shared continuation ledger is `TODOS2.md`, section "Florence precision and detector arithmetic continuation". Florence now passes the complete CPU two-image/fourteen-task strict matrix for F16 storage with F32 computation. The corrected real Run workflow passes three repetitions on both Qt majors. GroundingDINO SwinT/SwinB pass both CPU images through the production public ABI with bit-exact raw boxes and active-token logits; both Qt majors pass three real Run repetitions. GPU gates, SAM-HQ, rotation output and final aggregate acceptance remain open. The remote vendor-service regression stays operator-deferred.

### Production detector CPU evidence — 2026-12-02

- SwinT/SwinB now pass all four two-image production CPU cases: all raw boxes and active-token logits are bit-exact, ordered labels/integer boxes are exact, and each case repeats identically. Both Qt majors pass three real Grounding/OpenVision/GroundingSAM2/crop Run repetitions. The final source Log packet-partition fix and complete evidence are recorded in `TODOS2.md`, "GroundingDINO production CPU closure".
- SAM-HQ source assets and the first unchanged upstream point-reference path are verified; native SAM-HQ and rotation remain implementation work. Published assets, common manifest registration, three-backend numeric acceptance, the frozen OCR matrix/clean scenario-115 rerun and aggregate CTest remain open. No complete TODO or release PASS is claimed.

### SAM-HQ continuation — 2026-12-02

- The native SAM-HQ variant, pinned converter and shared SAM decoder are running through the public C ABI. Source-boundary substitution fixed a converter position-matrix layout defect; final mask accuracy remains failing and is not marked complete. The exact first-block localization, retained failing metrics, shared-arithmetic GroundingDINO four-case CPU regression, and CountGD scope limits are recorded in `TODOS2.md` under "SAM-HQ native bring-up and shared arithmetic". SAM-HQ plugin composition, published assets, common manifest and CPU/CUDA/Vulkan acceptance remain open.

- SAM-HQ CPU update (2026-12-02): all 24 encoder blocks and all 602 converted tensors pass independent source checks; five public-ABI point/center/box cases have pixel-exact masks, stable repeat results and score error <= 0.000005961. See `TODOS2.md` and `grounding/samhq-source-native-cpu-matrix-comparison.json`; original floating detector composition, GPU and catalog/manifest acceptance remain open.

- Continuation update (2026-12-02): frozen OCR Vulkan is 161/161 PASS with unchanged artifacts; the overlapped row independently passes with a clean sampled compute audit. SAM-HQ negative-only prompting and all five original floating-detector-to-HQ masks are pixel-exact on CPU. Rotation is implemented and the real CLI cropped-prompt corners/direction match upstream exactly. Details and remaining publication/common-matrix/GPU gates are in `TODOS2.md`, "Frozen OCR Vulkan closure and rotation/SAM-HQ evidence".

- Model-port continuation on 2026-12-02: the eight Florence Vulkan failures now pass the strict F32 replay; full common CPU/CUDA/Vulkan matrices are running from frozen closures. Original GroundingSAM + SAM-HQ catalog/UI integration and eight detector common-gate scenarios are implemented. Detailed evidence and remaining publication/backend gates are appended to `TODOS2.md` and `UPSTREAM_PARITY_AUDIT.md`.

- 2026-12-02 continuation: original GroundingSAM/SAM-HQ real Run passes three repetitions on both Qt majors; independent mask consumers are registered in the common validation manifest. See `TODOS2.md` for the precise full-backend and publication boundaries.

### Aggregate gate continuation — 2026-12-02

The original GroundingSAM CLI is now verified with its fused floating detector
and SAM-HQ catalog dependency. Aggregate close-out includes the test-registration
and QObject-lifetime corrections described in the companion audit's
"Original GroundingSAM CLI and aggregate gate corrections" section. The complete
host Qt5 suite is serialized after the GPU matrices; the CPU-only Qt6 suite is
restarted as an ordinary user so directory-permission cases are exercised.
The gap-free 368-row map remains the scope inventory; final aggregate verdicts
will be appended only after their complete runs finish.


### Full aggregate diagnosis and SAM2 coverage — 2026-12-02

The companion ledger now records all seven SAM2 common-gate consumers (CPU
7/7 PASS), the expanded 23-row grounding matrix, the output-directory isolation
correction and the v2 portable source-truth archive. The ordinary-user Qt6
aggregate is retained as failing while its missing assets and two modal-dialog
causes are repaired. The cold official workspace case passes three times after
restoring the already-declared WebP plugin. The point-cloud UI fixtures now
redirect the NativeFormat used by explicit QSettings; complete dual-Qt UI and
aggregate outcomes are still pending. See TODOS2.md, "Complete SAM2 consumers
and isolated aggregate repairs", for evidence and remaining boundaries.

### Dual-format settings and native projection acceptance — 2026-12-02

The final settings-isolation fix redirects both default IniFormat camera
settings and explicit NativeFormat organization settings. Complete point-cloud
UI CTest repetitions pass three times on Qt5 (63.59/69.93/72.97 seconds) and
Qt6 (134.68/134.14/133.40 seconds). The optional real-data case is separately
enabled and passes three times on each Qt major against the unchanged upstream
KITTI fixture. Logs are `grounding/qt{5,6}-settings-both-ui-repeat3-v25.log`
and `grounding/native-kitti-qt{5,6}-repeat3-v25.log` under the existing
`model-port-inspection` evidence root. The generic Qt6 Run path also passes
three repetitions, including a real first detector download and cache reuse.
The complete aggregate verdicts and model backend reports remain in progress;
these focused passes do not replace those pending gates.

- 2026-12-02 acceptance update: Florence CUDA and Vulkan each pass all 56 common-gate source-truth rows. The Qt6 crop workflow passes; the retained 50/52 aggregate still requires the audited PPOCR source-copy synchronization and WeVisOne signal diagnosis. OpenCV-enabled Qt6 coverage is queued to include the same 55 consumers as Qt5. Current evidence and limits are in `TODOS2.md`, "Florence GPU closure and Qt6 aggregate follow-up".


- Full CPU model-gate update (2026-12-02): the combined Grounding report now
  passes all 23 consumers, with no failures/incomplete reasons and unchanged
  execution artifacts. Host Qt5's plugin and all 43 test executables build;
  Qt6's OpenCV-enabled closure registers all 55 tests without Qt5 linkage.
  Runtime aggregates and the remaining model backend reports stay open in
  TODOS2.md.


- Florence three-backend closure (2026-12-02): full CPU/CUDA/Vulkan reports
  each pass 56/56 consumers with independent source truth, stable repeats,
  empty failure/incomplete lists and unchanged execution artifacts. Exact
  evidence and remaining Grounding GPU/dual-Qt/publication gates are in
  TODOS2.md, "Florence complete three-backend source-truth closure".


- Download/backend continuation (2026-12-02): the current shared preparation
  callback passes the Qt6 real cold/warm Run path three times with identical
  pinned bytes. All 77 changed code files match the independent Qt6 source
  copy. The CUDA detector matrix passes eight rows; a false display-name
  equality check that rejected all composed segmentation before inference is
  removed. Current CPU smoke passes; complete GPU and dual-Qt runtime evidence
  remain in progress in TODOS2.md.

### Filename-focus compatibility correction — 2026-12-02

The Qt6 v49 regular aggregate blocked in the existing point-cloud task-dialog
save-labels case. The visible chooser had the correct directory but no filename.
The independent v51 reproducer confirms that Qt preserves a focused filename
edit in `QFileDialog::selectFile()`; directory-loaded retries alone also fail.
Feature 28 now moves focus to the dialog before selecting the requested path.
Save, open and directory probes pass on both Qt majors, with one completion
callback each. The failed aggregate and screenshot remain retained; no timeout
or assertion is relaxed. Rebuild/three-repeat UI and complete runtime acceptance
now use the Qt6 v52 and host Qt5 v53 queues. The v47 frozen GPU numerical queue
is independent of these Qt artifacts and remains active.

Evidence under `build_app/Testing/parity-continuation/model-port-inspection/grounding/`:
`file-dialog-before-qt6-v51.log`, `file-dialog-focus-qt6-v51.log`,
`file-dialog-after-qt{5,6}-v51-summary.json`,
`qt6-pointcloud-modal-v49.png`, `qt6-pointcloud-blocked-v49-interruption.json`,
and the v52/v53 queue summaries. Final runtime PASS is still required.


The current v52 OpenCV-enabled Qt6 closure now passes `test_qt_compat` and
all seven focused registrations three consecutive times (323.15 seconds):
point-cloud UI, plugin, review status, PPOCR document, video UI, SAM3 frames,
and video dataset. Each point-cloud repetition passes 155 cases; its separate
KITTI capability case remains covered by the explicit v25 native-fixture
repetitions. The Qt5 plugin, all 43 test executables and QtCompat test rebuild
also complete successfully (`grounding/qt5-focus-build-v51-summary.json`).
The v52 regular 54-row aggregate is running; the deferred WeVisOne row,
explicit CPU model scenarios and final Qt5 aggregate remain pending.


The Qt6 v52 regular aggregate now passes all 54 selected registrations in
712.27 seconds, including the real GroundingSAM-HQ Run (286.22 seconds).
`grounding/qt6-regular-closure-v55.json` confirms that all 65 snapshotted runtime
artifacts remain unchanged. The complete 55-registration claim still waits for
the serialized WeVisOne registration, repetitions and explicit common CPU
scenarios after the GPU numerical queue; host Qt5 v53 remains queued.

### Complete CUDA numerical readback — 2026-12-02

The frozen v47 Grounding CUDA full matrix finishes all 23 rows, with two
successful process attempts per row and stable repeated inference. Its verdict
is FAIL: 21 rows pass, while `grounding-samhq-bus-negative` has mask IoU
0.9588487380189534 against the unchanged 0.98 floor, and
`grounding-sam2-street-point` has mask score error 0.00577583909034729 against
the unchanged 0.005 ceiling. Their CPU controls pass (negative-only IoU 1.0;
SAM2 score error 0.0034718215465545654). The report is
`grounding/common-v47/cuda/common-full-cuda-v47.json`; the queue receipt records
7509.077 seconds, unchanged runtime artifacts and no foreign compute contexts.
Vulkan continues independently. The private v58 boundary diagnostic captures
encoder features and replays them through the decoder to separate encoder
arithmetic from decoder precision before choosing a production fix. No
threshold or source reference is changed. Qt6 v52 and Qt5 v53 final acceptance
queues remain pending until the corrected numerical gate passes; the completed
Qt6 54-row regular aggregate remains focused evidence for its recorded build.

### Vulkan interruption correction — 2026-12-02

The v47 Vulkan run was interrupted after three complete detector rows and one
attempt of the fourth. An owned host CPU boundary diagnostic initialized a
102 MiB CUDA context while loading the CUDA-linked AICore, so the exclusive
GPU audit correctly terminated the matrix. This is an execution overlap, not
a Vulkan numerical verdict; no full Vulkan pass is claimed. The frozen files
remain unchanged. `grounding/vulkan-v47-interruption-v58.json` records the
cause and affected PID. Host CPU diagnostics now run before GPU diagnostics,
and a complete Vulkan rerun is required after the numerical correction.

### Attention precision diagnosis — 2026-12-02

Private v58 encoder-feature replay separates the two CUDA failures: replaying
CPU features makes SAM2 score error pass at 0.001348644, while SAM-HQ remains
below its mask IoU floor. F32 accumulation alone does not repair either path.
The isolated v59 manual F32 attention experiment passes the unchanged gates:
SAM-HQ negative-only mask IoU 0.999526995 / score error 0.000062078 and SAM2
street-point IoU 0.998051062 / score error 0.002891928. The subsequent optional
SAM-HQ accumulation experiment was interrupted by an unrelated Qt5 annotation
process initializing a CUDA context; only the owned diagnostic process group
was stopped. These are completed individual experiments, not a complete matrix
PASS. See `grounding/sam-boundary-v59-partial-readback.json` and its retained
compute audit. A scoped encoder/decoder experiment precedes any production
change and complete three-backend revalidation.

### Authorized model publication — 2026-12-02

The operator supplied the Asher-1 Hugging Face account and authorized creating
a model repository. `Asher-1/AnyLabeling-GGUF` has been created and the seven
exact-byte GGUF files, converter snapshots, source notices and portable truth
bundle are uploading. Publication remains unverified until the receipt records
the immutable commit and anonymously verified remote sizes and SHA-256 values.
Receipt: `publication-review/publication-v60-receipt.json`.

### SAM2 reuse audit and continuation hold — 2026-12-02

The user requested a comprehensive reuse review before further implementation
or publication. SAM2 was already integrated: all 31 SAM2/SAM2.1 catalog entries,
URLs and digests remain unchanged, and the consumed large F16 file matches the
existing `Asher-1/sam3-gguf` asset exactly. No second SAM2 engine or converter
was added. New composition/source-reference coverage must not be described as
a new SAM2 port. SAM-HQ is a distinct variant within the existing SAM owner.

The current candidate nevertheless changes every SAM2 Hiera attention call
and the shared SAM translation unit's floating-point compilation policy.
Those broad changes lack complete old-caller regression and controlled A/B.
The latest frozen Vulkan SAM2 source case fails twice (score error
0.007557004690170288 > 0.005); this does not establish a defect in the original
SAM2 implementation. The full SAM glob also routes SAM-HQ to a probe requiring
an unsupported tracker. All three findings block acceptance. See the detailed
[reuse audit](build_app/Testing/parity-continuation/model-port-inspection/reuse-audit-v67/REUSE_AUDIT.md)
and the correction checklist in TODOS2.md. Inference code is retained for
review; no rollback is claimed. Publication is paused, with only
`.gitattributes` visible in the new repository and no committed GGUF files.

### Scoped SAM reuse compatibility implementation — 2026-12-02

Primary-source research and local isolation experiments selected an explicit,
immutable SAM2 execution profile in the existing AICore SAM owner. Native is
the default; qAnyLabeling selects X-AnyLabeling's floating Pillow preprocessing
and source-sensitive F32 matrix operands/accumulation. The existing strict-F32
backend route is reused. No second SAM2 engine, converter, task library or
weight repository was introduced; the original 31 SAM2 URLs/digests remain.

R1's unconditional Hiera precision change is removed from the native path.
R2's shared `sam3.cpp` floating-point compilation override is removed; source
normalization lives in the existing `source_math.cpp` owner with retained ONNX
golden tests. R3's generic tracker probe excludes HQ and a mandatory dedicated
source-mask consumer covers its model. The video model list also excludes HQ,
whose tracker creation continues to reject the unsupported capability.

Qt5/Qt6 affected targets build; C11 public headers, strict plugin boundaries,
177 runner tests, both majors' four focused contracts and a two-forward Qt6
OpenVision worker pass. Frozen v69 Vulkan smoke passes both original gates in
two independent attempts: SAM2 street-point IoU 0.9983237827934355 / score error
0.0032931864261627197; HQ negative IoU 0.9992432739213275 / score error
0.000048220157623291016. Thresholds and independent goldens are unchanged.

Complete 23-scenario CPU/CUDA/Vulkan acceptance, native original/candidate LIGHT
comparison and final Qt5 model paths are still running; this entry is not a
complete acceptance claim. Publication remains paused pending final readback.
Research and reproducible evidence:
`build_app/Testing/parity-continuation/model-port-inspection/reuse-compatibility-v68/RESEARCH.md`
and its `v69/` receipts; full matrix outputs are under
`grounding/common-v69/` (CPU-only Qt6 container outputs under
`build_app/Testing/facet_contour_ab/gpu-native-linux/qt6-noble/sam-reuse-v69-results/`).


### SAM reuse final-source CPU and Qt readback — 2026-12-02

The frozen v69 source-profile CPU matrix passes all 23 scenarios, with two
independent process attempts, one warmup and two measured inferences per
attempt; its failure list is empty. SAM2's minimum mask IoU is
0.9913456405068982 and maximum mask score error is 0.002624034881591797;
SAM-HQ's minimum mask IoU is 1.0. The CPU execution closure's 24 file hashes
remain unchanged. Final Qt6 Grounding/HQ real Run registrations both pass
(347.19 seconds), with the target HQ model and two actual forwards confirmed
in the retained detail log and no missing-resource skips.

The native original/candidate comparison separately passes both declared LIGHT
SAM2 Q8 models on CPU/CUDA/Vulkan: all six mask hashes and numeric metrics are
identical. This is focused regression evidence, not a full 31-model runtime
or controlled performance claim. The CPU and CUDA full matrices pass all 23 scenarios. CUDA has 46 successful
process attempts, no failures and unchanged execution artifacts. Vulkan was
rerun one scenario at a time after an unrelated external GPU process interrupted
the previous aggregate; five of 23 canonical Vulkan reports pass, with two
process attempts each and no numeric failures. The final rerun was stopped
after an extended run during scenario six; its incomplete log and the first interruption
are retained separately. No production code, references or thresholds changed.
The queued Qt5 distinct-frame video and math compile-option checks did not run;
Qt6 passed both video and math-contract checks. Earlier Qt5 real model paths did
pass, but the three-backend final source/runtime readback remains incomplete.

The official HQ-SAM 2 and alternative portable C++ runtimes were also checked.
HQ-SAM 2's distinct Hiera HQ checkpoint cannot substitute for the pinned ViT-L
HQ preset. The existing AICore owner and published SAM2 bytes remain the
selected integration boundary. Reviewable evidence and explicit limits:
`build_app/Testing/parity-continuation/model-port-inspection/reuse-compatibility-v68/v69/FINAL_ACCEPTANCE.md`
and `acceptance-summary.json`. Publication remains paused.


### Final Vulkan and upstream-model parity continuation — 2026-12-02

The full Grounding Vulkan queue now has 23 canonical scenario reports, two
independent process attempts per row, and no uncovered scenarios. CPU and CUDA
pass 23/23; Vulkan passes 21/23. The two repeated numeric failures are
`grounding-countgd-bus` and `grounding-openvision-sam2-exemplar-bus`, both with
2 px box error against the unchanged 1 px limit. The exact evidence and FAIL
verdict are in `build_app/Testing/parity-continuation/model-port-inspection/grounding/common-v69/source-full-matched/vulkan/validation-vulkan-coverage.json`;
no threshold or runtime identity was changed. Qt5/Qt6 source-math checks now
pass 4/4 and the distinct-frame video checks pass on both majors. Qt6's
qAnyLabeling model-picker test passes. The Qt5 heavy plugin test is still
running the cached-model UI integration path; its result remains pending.

Upstream migration is explicitly GGML-only at runtime. The pinned source
inventory is 204 configs / 91 adapter types, not 691 asset rows: ONNX and
TensorRT weights are conversion or reference inputs, and frozen `libAICore.so`
links ggml without ONNX Runtime or TensorRT. OCR/face ONNX-derived graph
interpreters remain known native-builder work. GroundingDINO online-service
acceptance remains pending because you explicitly chose to defer it and
`GROUNDING_DINO_API_TOKEN` is unset; local GroundingDINO backend tests do not
substitute for vendor acceptance. The qAnyLabeling picker is catalog-derived
and exact-GGUF-only; per-model download state and file management remain open.
See the detailed acceptance correction in `TODOS2.md` and the exact migration
ledger in `plugins/core/Standard/qAnyLabeling/MODEL_MATRIX.md`.


### Qt5/Qt6 model-picker verification correction — 2026-12-02

The Qt5 cached-model plugin-window run timed out at 1200 seconds in the real
AI Describe integration and produced no test assertion verdict. Re-running
with an isolated empty CLOUDVIEWER_DATA_ROOT skipped that model-dependent
path and passed the model-picker/window assertions in 1.78 seconds. The same
picker assertions pass on Qt6 6.4.2 in 1.47 seconds. Thus picker navigation
is checked on both Qt majors; cached local-VLM inference under the Qt5
headless window test remains unresolved. The receipt records both outcomes:
build_app/Testing/parity-continuation/model-port-inspection/reuse-compatibility-v68/v69/qanylabeling-picker-tests.json.


### Grounding Vulkan backend readback and strict recheck — 2026-12-02

The Vulkan selection log was checked against the implementation before drawing
any conclusion. The `llama_prepare_model_devices` line that skips `Vulkan0`
comes from the BERT vocabulary-only tokenizer handle (`vocab_only=true`), not
the Grounding inference graph. `Session::load` acquires the requested backend
through `runtime::acquire_backend_lease(device)`, and the graph scheduler is
constructed with that backend lease; the probe reports the resolved context
device as `vulkan`. The SAM2 composition separately reports
`segmenter_backend=Vulkan0`. The warning therefore does not invalidate the
Vulkan inference result.

The corrected two-scenario Vulkan recheck is
`build_app/Testing/parity-continuation/model-port-inspection/grounding/common-v77-focused-vulkan-recheck/validation-vulkan.json`.
Both scenarios completed twice with identical outputs, zero missing/skipped
rows and unchanged artifacts. `grounding-countgd-bus` and
`grounding-openvision-sam2-exemplar-bus` still fail the unchanged `<=1 px`
gate at 2 px; masks, labels and counts pass. No root cause is established and
the tolerance stays unchanged. Earlier graph-trace experiments changed the
scheduler/output and were removed, so they are not accepted as production
diagnostics. Continue with a schedule-preserving backend/operator comparison
before changing inference code.

The full frozen v69 matrix still records CPU 23/23, CUDA 23/23 and Vulkan
21/23 across all 23 canonical rows. The focused rerun reconfirms, rather than
supersedes, those two Vulkan failures.


### Cache picker owner fix and complete dual-Qt check — 2026-12-02

The exact-model picker now reports per-file cache states using each task's
public AICore cache directory. Only directories are reused between catalog
rows; filenames are resolved independently. This fixes a review finding where
all quantizations of a task inherited the first model's full path. The existing
window test creates two isolated same-task cache-display fixtures with distinct
Cached / Invalid cache states; these files never enter inference. The status
view performs cheap cache checks and does not claim to rehash model weights.

The plugin and workspace probe build on Qt5 5.15.2 and Qt6 6.4.2. Both actual
CTest registrations now run the GL workspace through xvfb-run / xcb, and both
pass three consecutive repetitions. Strict plugin/AICore boundary checking
also passes. Receipt and complete logs:
`build_app/Testing/parity-continuation/model-port-inspection/reuse-compatibility-v68/v80-cache-picker/receipt.json`.
These isolated-cache runs exercise model selection, exact quantization, search,
favorites/service rows and cache status; the earlier cached local-VLM timeout
remains unresolved. Custom-model import and downloaded-file management remain
open upstream UI gaps.

Inference scope clarification: the runtime dependency audit confirms GGML
execution without ONNX Runtime or TensorRT. OCR/face graph descriptions are
lowered into GGML operations; their ONNX ancestry is not an ONNX inference
engine. Replacing these GGML builders with fixed architecture-specific builders
is not a prerequisite implied by the GGML-only runtime rule. Exact checkpoint
identity, supported operators and numeric acceptance remain required for every
migrated model; historical fixed-builder backlog prose does not establish an
additional user requirement.


## Exact RF-DETR detection and legacy compatibility checkpoint — 2026-12-03 (v97)

All six official Nano, Small, Medium, Base, Base-COCO and Large detection
exports now have local F32 conversions in the existing RF-DETR GGML task.
Large reuses that owner with its verified 768-channel backbone, P3/P5
projectors and 24-head/two-level/four-point cross-attention. There is no
application ONNX Runtime or TensorRT inference dependency. All 18 selected
CPU source-truth scenarios pass (36 successful process attempts), with
unchanged score/box/rank gates. The three RF-DETR CTest registrations pass
three repetitions on both real Qt5 and Qt6 runtimes. All 44 previously
published models retain bit-exact CPU typed boxes, scores and binary-mask
digests against the preceding frozen runtime, including repeated padded-BGR
inputs. This is scoped numerical/compatibility evidence, not a performance
or full-release claim.

Evidence: `build_app/Testing/parity-continuation/model-port-inspection/rfdetr-v97/cpu-completion-receipt.json`,
`legacy-compatibility-receipt.json` and `gpu-receipt.json` in the same folder.
Vulkan/CUDA use the latest v97 frozen runtime and remain queued after the
full Grounding, D-FINE and OCR gates. Older RF subset GPU queues were
superseded before GPU execution; their completed CPU receipts remain intact.
The structural inventory now binds 16 of 204 configurations, across the
91 upstream adapters; these declarations do not establish 204 completed
ports. RF-DETR Seg-Preview is the next exact export under inspection.
Custom GGUF import/file-management retains the v88 dual-Qt acceptance.
Publication remains paused and real vendor-service verification remains
explicitly deferred by the operator.

## Exact D-FINE segmentation continuation — 2026-12-03 (v130–v131)

All five pinned upstream D-FINE-seg N/S/M/L/X exports now have local F32 GGUF
conversions in the existing D-FINE GGML owner. Source/configuration hashes,
asset digests, public catalog capabilities and 15 numeric manifest scenarios
are registered. There is no ONNX/TensorRT inference dependency in the application.
The public image/mask ABI retains caller-owned buffers and actual row strides.

The complete 23-row CPU matrix passes 46 independent process attempts:
eight detection scenarios plus three segmentation scenarios per model
(positive bus, original gate image, and bus at confidence 0.01). Segmentation
has exact ordered boxes, maximum score error 4.873e-6 and minimum mask IoU
0.99990485; count/classes and repeated padded-BGR detections/masks agree.
The score/box/mask gates remain 0.005 / 1.5 px / 0.99.

The initial N-model discrepancy was in the offline reference: ONNX Runtime
1.28's PadFusion replaced explicit zero padding before MaxPool with implicit
pool padding, changing negative boundary activations. An isolated negative-input
reproducer fails in 1.28 and matches ONNX zero-padding semantics in 1.32.
The segmentation probe requires ORT >=1.32 and records its version. The failed
old-reference metrics and minimal reproduction are retained under
`model-port-inspection/dfine-seg-v128-trace/reference-padding-reproduction.json`;
no GGML arithmetic was changed to emulate that reference defect.

Qt5 and native Qt6 pass the D-FINE public contract and real annotation workflow
three times each: polygon/rectangle selection, source IoU 0.7, mask fineness,
Replace/preserve behavior and detection-only control visibility. The existing
CLI-Anything path advertises `TASK=dfine-segment`; real polygon/mask and rectangle
exports pass, and unsupported rotation output fails explicitly. Shared mask
polygon conversion reuses the RF-DETR path. A catalog-name grouping fix also
makes the non-quantization-suffixed D-FINE variants individually selectable.

Evidence: `build_app/Testing/parity-continuation/model-port-inspection/dfine-seg-v130/`
contains `cpu-completion-receipt.json`, `dual-qt-cli-receipt.json`, the CPU
validation report, CLI receipts and Qt repeat logs. Vulkan/CUDA 23-row runs are
queued after the existing RF GPU matrix with an immutable runtime, probe,
manifest and runner. These queued rows are not PASS. Dataset-level accuracy,
publication and native Windows/macOS acceptance remain open.

The regenerated inventory has 22 exact source-checkpoint declarations out of
204 configurations / 91 adapters. Declarations do not establish completed
consumer/UI/backend/release acceptance: `complete_upstream_parity=false` and
204 missing qualified consumer bindings remain. The two root TODO documents
must therefore remain. Earlier detection-only descriptions of unimplemented
D-FINE segmentation are historical and superseded by this checkpoint.

## RF-DETR scope audit and complete D-FINE backend readback — 2026-12-03 (v140–v144)

RF-DETR's broad source-arithmetic routing was over-scoped: fused reductions
are now restricted to Seg-Preview, and detection restores the accepted Q-only
attention scaling. The 21 official CPU scenarios and bit-exact compatibility
of all 44 existing published GGUFs pass. Qt5/Qt6 relevant checks pass 3x.
CUDA Base low-threshold ordering still fails; no gate was weakened. Full RF
Vulkan/CUDA reports remain pending. The detailed necessity/overreach audit is
in `plugins/core/Standard/qAnyLabeling/UPSTREAM_PARITY_AUDIT.md`, section
"RF-DETR change-scope audit and regression correction".

D-FINE's complete CPU/CUDA/Vulkan matrices now all pass 23/23, including all
five segmentation models (138 successful process attempts total), with
unchanged artifacts and verified actual devices. `dfine-seg-v140/final-acceptance.json`
records the numerical limits and explicitly invalidates v130's CPU-fallback
CUDA report. Allocation ownership and F32 operand fixes are described in the
task README and parity audit.

Grounding's fresh full 23-row acceptance has moved to the fully frozen
`grounding/common-v144/` closure: CPU is running; CUDA/Vulkan and the selected
seven OCR CUDA checks are serially queued after RF. Its probe rejects detector
and SAM backend fallback. The incomplete old v83 CPU leg was superseded with
its logs retained; it is not a completed new-binary regression.

The 204-config / 91-adapter migration and release/consumer bindings are still
incomplete. The inventory's 22 exact checkpoint declarations are not 22
completed qualifications. Custom GGUF import/file-management retains the v88
scoped dual-Qt acceptance. Both root TODO documents must remain until their
remaining requirements have actual acceptance evidence.


### RF-DETR full GPU readback — 2026-12-03 (v142 frozen runtime)

The complete 21-scenario runs have finished: CPU 21/21 PASS, CUDA 17/21
PASS, Vulkan 20/21 PASS. The CUDA failures are Small, Base, Base-COCO and
Large at confidence 0.01; Vulkan fails Medium at that threshold. Actual
devices are CPU / CUDA0 / Vulkan0 and execution artifacts stayed unchanged.
Seg-Preview's three scenarios pass on every requested backend.

Offline same-class box assignment is retained strictly as diagnosis: all
300 CUDA detections can be paired within the existing score/box limits,
but their ordered results differ. Vulkan Medium pairs only 299/300 by
class, so the remaining failure also affects the TopK membership boundary.
No candidate reordering by source outputs, CPU fallback, assertion change
or acceptance through assignment was introduced. Full acceptance remains
FAIL. Receipt: `build_app/Testing/parity-continuation/model-port-inspection/rfdetr-v142/full-backend-readback.json`.

The common v144 Grounding CUDA/Vulkan queue has now started. Its selected
OCR CUDA leg passes the Japanese public-pipeline scenario, while six
standalone legacy probes skip: their embedded inline backend loader anchors
to `bin/aicore_tests` rather than the ggml library directory. The loader
anchor is being corrected at the shared owner; this report is not complete
OCR CUDA acceptance.


### SCRFD reuse and backend-loader continuation — 2026-12-03 (v154/v155)

- Reused the published SCRFD 10G BKPS F32/F16 GGUFs and the existing
  FaceDetect graph. Both carry the exact upstream detector source digest
  `6289de5b582242f5f187afe9d868ef25f627ae5acec740506a913d62a504079c`;
  no second inference implementation or model conversion was introduced.
- The existing context now accepts finite confidence/NMS-IoU updates before
  postprocessing and reports its actual backend through additive C ABI
  functions. Existing callers retain model defaults until they set them.
  The plugin copies the catalog IoU default and emits the source rectangle /
  five-point labels, reversed groups and integer pixel coordinates.
- Five focused CTest registrations pass three times on Qt5 5.15.2 and
  Qt6 6.4.2, including real SCRFD/D-FINE Run paths, the plugin, FaceDetect
  ABI and shared backend registry. The final Qt6 source snapshot includes
  the current workspace's SDK/export dependencies; an earlier incomplete
  copy failed compilation and is not claimed as a product Qt6 defect.
- The strict SCRFD source gate executes all eight F32/F16 CPU scenarios
  twice with padded BGR input, typed results and actual CPU identity.
  Default and empty cases pass (4/8). Low confidence returns 872 detections
  versus 870 upstream; low-IoU counts agree at 618 but the ordered boxes /
  landmarks diverge. All four low-threshold rows remain FAIL. Numeric gates
  and ordering were not relaxed, and no CPU convolution rewrite was added
  to disguise these failures.
- Standalone OCR probes embedded the inline loader in `bin/aicore_tests`,
  making that executable directory the wrong backend-module search root.
  The shared loader now anchors to the ggml runtime library on Unix/Windows.
  Both Qt builds pass; selected OCR CPU/CUDA/Vulkan and SCRFD GPU checks are
  serialized behind the active complete Grounding GPU run. The failed v144
  six-skip OCR CUDA report remains retained; the loader fix alone is not
  numerical CUDA acceptance.
- The aggregate SDK asset catalog includes tokenizer JSON companions.
  `test_catalog_dump_urls --json` preserves the validation model interface's
  GGUF-only contract; other assets remain in the public aggregate catalog /
  plain URL output and the manifest input dependencies. The model runner's
  path validation was not weakened. Its 183 tests and the inventory's 31
  tests pass.
- The refreshed inventory is still PARTIAL: 204 configs / 91 adapters, now
  23 source dependency declarations, with executable qualification still
  unverified by that structural checker. Both TODO documents remain open.
  Publication and vendor-service acceptance retain their prior status.

Evidence: `build_app/Testing/parity-continuation/model-port-inspection/`
contains `scrfd-v154/cpu-and-ui-readback.json`, the strict
`scrfd-v154/cpu/validation-cpu.json`, `upstream-52017c-v155-inventory.json`
and the serialized `common-v154-followup/receipt.json`. Final dual-Qt logs
are recorded in `scrfd-v154/dual-qt-v155-receipt.json`.


The v192/v193 readback additionally runs the existing qAnyLabeling picker
against the updated native catalog: Qt6 passes three repetitions, zero skips,
with a frozen-runtime loader audit and unchanged artifact hashes; Qt5 is
queued. The runner identity regression now executes the complete `main`
path: unchanged input passes, independent manifest/catalog mutations fail,
and restoring the pre-fix predicate in an isolated process makes the same
test fail. The complete 184-test runner suite passes again. Evidence:
`yolo11s-v192-picker/qt6-receipt.json` and
`runner-identity-v193/{regression-proof.json,full-suite.log}` beneath the
continuation evidence root. These checks do not qualify inference accuracy.

### Source-head migration and reproducible fixture continuation — 2026-12-04 (v299–v313)

Cleanup v258 reclaimed **123.6578 GiB** from obsolete experiment groups and
byte-identical redundant model copies. The retained runtime dependency audit
passes; active jobs, source assets, model caches and failure receipts remain.
This is storage recovery, not model acceptance.

The corrected YOLO11s classifier passes 22 owning registrations 3x on both Qt
majors without skips. Actual saved outputs preserve manual geometry/metadata
and match all 1000 pinned-source flags. The selected local-only model preflight
now resolves published obligations at their existing catalog owner instead of
requiring unrelated downloadable rows. The runner's 186 tests pass. CPU v305
passes six rows (bus/zero at F32/F16/Q8); three Zidane rows fail because the
image was absent from the detection archive. The original failures remain.
The missing original image is now a separate shared asset, pinned to official
Ultralytics commit `6e43d1e1e5db72afbf686dee6745669bcb124b0a` with SHA-256
`16d73869e3267a7d4ed00de8e860833bd1657c1b252e94c0c348277adc7b6edb`.
Both owning builds and all nine source rows are rerun by v309/v310; no accuracy
check or skip policy was relaxed. Fixture registration alone is not acceptance.

YOLOv8s classification, YOLOv8n pose and YOLOv8s OBB reuse the existing GGML
graph, typed APIs and UI workers. Exact named source parameters replace the
newer topology checkpoint's weights before serialization; every learned group
is consumed (27 / 72 / 72 groups respectively). Nine local precision recipes,
six offline reference assets and twenty scenarios (thirty expanded rows) are
registered. The three initial F32 truth probes pass. Both Qt majors pass all
25 owning registrations 3x, zero skips, with unchanged execution artifacts;
nine loader binaries per Qt preserve all 691 published catalog rows.

Saved YOLOv8 F32 UI outputs match independent source truth on both Qt majors:
1000 exact classification flags with preserved manual data; three people and
46 visible keypoints with exact labels/groups (49 shapes); and 300 ordered
rotations comprising 297 ships and three harbors. Maximum pose coordinate
error is 0.0001068115234375 px. Maximum OBB corner, score and direction errors
are 0.0001688478504320301 px, 8.344650268554688e-7 and
3.254111744510624e-7 rad. Full CPU/Vulkan/CUDA acceptance remains pending.

The new YOLO11s OBB high-confidence positive fixture uses 0.8, where the
original source has detections; the old 0.9 empty-reference failure remains.
The complete corrected 24-row gate is rerunning. Existing strict quantized
count/score failures remain unresolved. GPU queue v304 waits for the running
v279 batch to finish and takes over idle controllers only; corrected OBB,
classifier and all three YOLOv8 head jobs precede the remaining OCR stages.

Inventory v303 reports **59 declared checkpoint dependency matches** across
204 configurations. These declarations are not completed upstream workflows.
The complete 204-config migration, remaining numeric failures, full OCR and
aggregate/UI gates remain open. Both root TODOs stay, and publication stays
held. YOLO-World source inspection v313 first checks existing assets; no new
World engine or completed-port claim has been introduced.

Evidence under `build_app/Testing/parity-continuation/model-port-inspection/`:
`storage-cleanup-v258/`, `yolo11s-cls-v299-build/`,
`continuation-v302/classifier-ui-source.json`, `yolo11s-cls-v305-source/`,
`classifier-fixture-v308/`, `yolo-source-fixture-v309-build/`,
`yolo11s-cls-v310-source/`, `yolov8-heads-v303-source/`,
`yolov8-heads-v306-build/`, `yolov8-heads-v311-source/`,
`yolov8-heads-v312-ui/ui-source-readback.json`,
`yolo11s-obb-v301-source/`, `upstream-52017c-v303-inventory.json`,
`gpu-queue-v304/` and `continuation-v314/`.


### Continuation v318-v327: World UI closure and remaining source gates (2026-12-04)

- World v2 source conversion now covers the four pinned s/m/l/x checkpoints
  through the existing GGML graph and public typed detection API. The task
  catalog owns twelve local GGUF recipes and eight offline source assets.
  No publication or complete upstream-workflow qualification is claimed.
- The World empty-prompt flow uses the checkpoint vocabulary. Explicit classes
  retain the existing text-encoder path. Qt5 and Qt6 each pass all thirty
  owning registrations three times without skips. Eight actual saved F32
  annotation sidecars match the pinned source labels and rectangle coordinates
  (maximum coordinate error 0.000125885009765625 px); published sample identities
  remain unchanged. Evidence: `yolow-v318-build/qt5-sequence.json`,
  `qt6-sequence.json`, and `saved-world-source-readback.json` beneath
  `build_app/Testing/parity-continuation/model-port-inspection/`.
- The frozen `yolow-v319-source/` controller runs 36 strict rows per backend;
  its complete CPU/CUDA/Vulkan acceptance is still open. Existing GPU jobs
  remain serialized and their failures remain retained.
- YOLOv8 classification/pose/OBB source CPU coverage is 25/30, with five Q8
  failures (`yolov8-heads-v311-source/`). YOLO11 classifier coverage remains
  8/9 (`yolo11s-cls-v310-source/`). Final-head F16 diagnostics do not establish
  a fix: the classifier improves on Zidane but regresses on bus, and World/OBB
  still fail (`yolo-v325-mixed-head/`, `yolo11s-cls-v326-mixed-recipe/`).
- The first five OpenImages source F32 models pass initial independent numeric
  comparison. The remaining OpenImages/P6 conversions, owning catalog/UI
  registration, quantized matrices, and GPU gates are still in progress under
  `yolov8-oiv7-v321-source/`. Acquisition alone is not migration.
- The v323 inventory records 63 declared checkpoint dependency matches and
  204 incomplete workflow coverage rows. Both TODO documents remain required.


### Continuation v328-v345: source recipes and pending strict gates

- Cleanup v258 reclaimed 123.6578 GiB while preserving the retained runtime,
  model and failed-attempt identities. No frozen runtime or active computation
  is a cleanup candidate.
- The classifier converter now preserves the complete attention stage and its
  projection in F16 while retaining 29 Q8 tensors. All three initial CPU
  fixtures pass the unchanged probability gate (`yolo11s-cls-v327-stage-precision/`).
  The explicit `yolo11s-cls-source-attention-f16-q8_0.gguf` recipe replaces the
  active local failing Q8 recipe; old files, frozen consumers and failures are
  retained. Its full nine-row matrix remains pending under
  `yolo11s-cls-v335-source/`.
- All six OpenImages variants and P6 pose pass initial F32 source truth. The
  converter reuses existing operators for the older C2 topology. P6 returns
  four people and 48 visible keypoints; the corresponding UI produces 52
  shapes. Twenty-one GGUF recipes and fourteen offline checkpoint assets are
  registered (`yolov8-oiv7-v329-registration/`). Qt6 passes 37 registrations
  three times without skips (`yolov8-oiv7-v330-build/`); Qt5 and the strict
  63-row CPU/Vulkan/CUDA gates (`yolo-oiv7-v333-source/`) remain pending.
- All six YOLOv10 F32 conversions pass initial source truth using the existing
  end-to-end detection head and native convolution/attention operators
  (`yolov10-v334-conversion/`). Owning catalog, threshold controls, saved UI
  annotations and the complete 54-row/backend acceptance are pending in the
  v339-v341 sequence. Application inference remains GGML; ONNX is an offline
  conversion/reference input only.
- World v319 CPU acceptance is 30/36: six Q8 rows still fail unchanged matching
  or score checks; every F32/F16 and empty row passes. This supersedes the
  preceding pending-CPU observation without qualifying a complete workflow.
- GPU queue v279 preserves its failures. YOLO11 segmentation has only 3/9
  passing rows on both GPUs: positive F32 masks can differ by one pixel and
  their simplified polygons fail the original 2 px gate. An isolated
  attention-precision candidate passes the CPU fixture with exact masks and
  zero polygon distance (`yolo-f32-v343-diagnostic/`); its serialized GPU
  diagnostic and full regression are pending. No threshold is relaxed.
- Inventory v338 records 71 declared checkpoint dependency matches, zero fully
  qualified workflows and 204 open workflow rows. Declaration and an initial
  fixture pass do not complete migration. Both TODO documents remain required.

### Continuation v346-v350: exact compute and selected source outputs

- Reproduction v345 retained the exact eighteen YOLOv10 GGUF payloads through
  verified hard links and recovered another 694,407,168 bytes. Combined with
  v258, cleanup recovered approximately 124.30 GiB; no active or retained
  runtime was removed.
- Both Qt majors now pass all 37 OIV7/P6 registrations three times without
  skips, nine loader checks, fourteen warm sample checks and unchanged
  published catalog identities. All fourteen saved source/UI comparisons pass
  (`yolov8-oiv7-v330-build/saved-oiv7-p6-source-readback.json`). The strict
  63-row/backend inference matrices remain open.
- Mixed-precision classifier acceptance v335 passes all nine CPU rows with
  unchanged probability/flag/stability gates. Vulkan and CUDA remain queued.
- The original F32 segmentation failure is reproduced on both GPUs. A copied
  graph requests F32 attention accumulation, strict F32 Vulkan operands, and
  F32 prototype transposed convolution. The unchanged positive bus fixture
  then passes CPU, Vulkan and CUDA with mask IoU 1 and polygon distance 0
  (`yolo-f32-v346-diagnostic/`). Attention alone fixes Vulkan but still fails
  CUDA; the CUDA transpose path also requires F32. These are isolated runtime
  results, not a landed production fix or a complete model matrix.
- YOLOv9 C/E exports contain two detection outputs; the pinned upstream
  adapter reads the first. Offline conversion therefore selects that output's
  exact raw heads and parameters rather than substituting the converted
  single-head checkpoint. C and E initially pass F32/F16/Q8 CPU comparisons
  (`yolov9-v349-conversion/` and `yolov9-v350-source-converter/converted-e/`).
  Grouped convolutions lower to existing slices/convolutions/concatenations;
  identity Resize is removed. GELAN conversion, owning catalog/UI integration,
  complete source matrices and all GPU rows remain open. Application runtime
  inference stays GGML/GGUF.
- The 204 upstream workflows are not fully qualified. Existing failed gates
  remain failures, and both TODO documents remain required.

### Continuation v351-v360: owning integration and strict residual failures

- YOLOv10 v340 passes all 43 registered CTests three times on both Qt5 and
  Qt6, without skips. Its twelve saved annotation/source comparisons pass;
  six pinned checkpoints, eighteen GGUFs and 54 inference rows per backend
  remain under the separate v341 acceptance controller.
- All four exact YOLOv9/GELAN first-output exports pass their initial
  F32/F16/Q8 CPU comparisons (twelve checks). The existing converter, native
  YOLO graph, catalog, digest, manifest and UI owners now register four offline
  ONNX inputs, twelve GGUFs and 24 scenarios / 36 rows per backend
  (`yolov9-v352-registration/`). The 47-case dual-Qt gate v354 and full source
  acceptance v355 remain pending. No second inference runtime or application
  ONNX dependency is introduced.
- The isolated F32 compute correction v351 completes all nine segmentation
  rows on CPU, Vulkan and CUDA. Each backend passes five rows: F32 positives
  and every empty fixture. Four F16/Q8 positive rows still fail their original
  accuracy gates. Both GPU execution closures remain unchanged. The production
  graph now contains the F32 attention and transpose precision corrections;
  v354 verifies its consumers. This does not qualify the failing quantized
  recipes or a complete segmentation matrix.
- Quantization experiments v356-v358 trace mask dependencies through the
  shared features, mask coefficients, prototypes and detection-box crop.
  Protecting only mask weights still fails one polygon; including box weights
  passes the default, low-threshold and empty CPU fixtures with mask IoU 1 and
  polygon distance 0. The explicit mixed recipe retains nine Q8 tensors but
  stores 39,842,336 bytes; it is diagnostic-only, with GPU checks pending.
  Failed recipes and original numeric thresholds are preserved.
- Inventory v360 records 81 declared checkpoint dependency matches, zero
  fully qualified workflows and 204 open workflow rows. The 186 validation
  runner tests and 104 subtests pass. Declaration counts, initial fixtures and
  UI gates do not establish the complete 204-config migration. Both TODO
  documents remain required.

### Continuation v363-v372: corrected metadata and isolated YOLO12 evidence

- The v354 dual-Qt gate failed its unchanged C API contract because twelve
  newly registered YOLOv9/GELAN catalog entries incorrectly enabled the
  end-to-end flag. The v363 correction sets those entries to classic NMS;
  assertions remain unchanged. The v364 47-case dual-Qt rerun and v365 complete
  36-row source matrices remain pending. Failed v354 artifacts are retained.
- The v358 crop-aware mixed segmentation experiment passes its initial bus
  fixture on CPU, Vulkan and CUDA, with mask IoU 1 and polygon distance 0.
  Its 39,842,336-byte model and mixed-input graph remain isolated diagnostics;
  this single input does not qualify the complete segmentation matrix.
- YOLO12 n/s/m/l/x exact source parameters lower to the existing native YOLO
  graph with area attention and channel scaling. Fourteen of fifteen initial
  CPU precision checks pass; ordinary s Q8 fails at 6.12027 px center error
  against the unchanged 2.5 px bound. Preserving the s detection branches in
  F16 passes the initial default and 0.10 confidence checks (0.64650 px,
  0.002675 score error). The explicit mixed recipe has 85 Q8, 35 F16 and 119
  F32 tensors, 11,160,096 bytes; its main-CLI conversion reproduces all 239
  tensor payloads. Complete low-threshold, empty, GPU and UI matrices are open.
- OpenImages/P6 v333 completes 57/63 CPU rows. Six OpenImages Q8 positive
  rows fail box matching or center bounds; all original metrics and failures
  are retained. Vulkan and CUDA remain under the existing serialized queue.
- Inventory v360 is a declaration scan with qualification consumers omitted.
  Its zero qualified count is not evidence that every previously implemented
  workflow is unverified. Binding all 204 workflows to complete, immutable
  acceptance evidence remains open; neither TODO document is ready to delete.


### Continuation v368-v381: storage and strict source failures

- Verified identical reproduction payloads v368 now use hard links, recovering
  826,905,344 additional bytes. Together with v258 and v345, recorded cleanup
  has recovered approximately 125.07 GiB. Active runtimes, failed receipts and
  source inputs remain available; current free space is approximately 250 GiB.
- YOLO12 initial bus comparisons v370 pass all 30 Vulkan/CUDA checks. The
  smaller runtime candidate v371, containing only area attention and channel
  scaling over the production graph, passes all fifteen CPU checks. These
  are initial fixtures, not complete acceptance.
- The strict 0.01 confidence diagnostic v373 passes three of five selected Q8
  recipes. n misses a weak source target and exceeds the 2.5 px center bound;
  s adds one weak target. The source score of n's missed target is
  0.010007113218307495. An all-F16 n control also misses that target. No
  matching, confidence or numeric bound is relaxed. Head/attention experiments
  v376 do not resolve these failures. The v372 registration waiter is stopped
  before application while replacement recipes are evaluated; v374/v375 stay
  pending.
- YOLOv10 v341 completes 48/54 CPU source rows. Six Q8 positive rows fail;
  every failed artifact is retained and GPU execution remains serialized.
- YOLOv5 v378 acquires the exact official source exports. The existing native
  YOLO operator lowering and postprocessor are extended in an isolated v379
  candidate for anchor-grid decoding and objectness/class probabilities.
  s and n F32/F16 initial CPU comparisons pass; s Q8 fails target matching.
  Remaining variants, ownership registration and full backend/UI acceptance
  are pending. ONNX remains an offline conversion/reference input only.
- Both TODO documents remain required. The 204 workflows, strict residual
  failures and aggregate acceptance are not complete.


### Continuation v382-v398: frozen evidence and native anchor-head preparation

- Both v364 Qt majors pass all 47 CTests three times, nine legacy loader
  checks and four shared-sample checks. Eight saved YOLOv9/GELAN annotation
  comparisons pass, with maximum coordinate error 0.0001220703125 px and
  maximum score error 0.00000065565. The 36-row CPU source matrix v365 runs
  from an immutable source closure. A concurrent SDK sample-metadata edit is
  preserved; the compiled metadata is recovered from its hash-matching Qt6
  mirror. Subsequent build controllers snapshot compiled sources before GUI
  repetitions, at the owner of the build identity.
- Two verified sets of fifteen byte-identical YOLOv5 reproductions each
  recover 1,156,329,120 bytes through hard links (v387 and v393). Combined
  recorded cleanup now recovers approximately 127.23 GiB; source inputs,
  active runtimes and failed numeric receipts remain available.
- The formal n/s YOLO12 recipes reproduce source parameters through the
  offline CLI and pass their complete CPU fixture subsets. The full v385
  run exposes an additional x F16 low-threshold target miss; default checks
  alone did not find it. The v394 x backbone-F32 mixed diagnostic passes
  low-threshold and default inputs. The formal v397 recipe, full three-input
  matrix, Vulkan/CUDA proof and production/dual-Qt registration remain open.
  No matching, confidence, score, center or mask bound is relaxed.
- All five YOLOv5 source exports have native anchor-grid lowering and
  objectness/class decoding in an isolated existing-task candidate. F32/F16
  pass all thirty initial/default, low-threshold and empty CPU comparisons.
  The public offline converter reproduces all fifteen GGUF payloads and
  checks full source-parameter consumption. Ordinary Q8 low-threshold rows
  fail for all five variants; a one-matrix Q8 diagnostic passes four variants
  but still fails s. These experiments do not qualify a Q8 catalog entry.
- v395 combines the anchor-head code with the YOLO12 mixed-input graph in one
  isolated monolithic runtime. v396 prepares ten F32/F16 local model entries,
  five offline source assets and thirty manifest scenarios in existing
  owners. It does not expose failing Q8 recipes. Combined CPU, serialized
  Vulkan/CUDA and both Qt UI gates must pass before complete acceptance.
- The existing GPU coordinator is paused only at a child-completion boundary;
  the active World source validator continues. The v398 insertion resumes
  the coordinator in its finally path. Full 204-workflow qualification and
  previously recorded source-accuracy failures remain open. Both TODO files
  remain required.

### Continuation v399-v416: six native YOLOv6 variants and executor reuse

- Verified identical-model deduplication in v397 and v406 recovers another
  809,194,336 bytes. Combined recorded cleanup is approximately 127.98 GiB;
  failed receipts, pinned source exports and active frozen runtimes remain.
- v398 YOLO12 CPU passes 45/45 rows; serialized Vulkan/CUDA passes 88/90.
  Vulkan x mixed F16 adds one low-threshold detection, and CUDA n mixed Q8
  exceeds the existing center-error bound. These remain acceptance failures.
- v396 registers ten local YOLOv5 F32/F16 recipes with thirty source rows.
  v395 CPU passes 30/30; its serialized GPU matrix is running. Failed Q8
  diagnostics stay outside this declared model set. The stale copied-header
  root cause and corrected dual-Qt gates are recorded in the Qt ledger;
  v407 Qt5 and v412 Qt6 each require all 57 cases three times.
- v406 reproduces all six pinned YOLOv6 exports through the shared offline
  converter, retaining source parameters. v409 F32 CPU passes 18/18 default,
  low-threshold and empty comparisons. v411 declares six F32 recipes and
  eighteen scenarios; v414 requires 63 cases three times on both Qt majors.
  Vulkan/CUDA runs through the existing serialized queue. Failed F16/Q8
  experiments do not qualify additional model entries.
- A clipped zero-width source box has undefined IoU. The existing matching
  owner now requires identical collapsed axes and at most 0.001 px corner
  error for this case, reports null IoU, and preserves ordinary box bounds.
  Adversarial class/count/geometry checks and all 186 runner tests pass.
- v410 RT-DETRv2-S reuses the existing native D-FINE executor. The initial
  bus-image comparison matches eight detections, with maximum score error
  0.00000047684 and coordinate error 0.0001220703125 px. v416 prepares all
  five pinned exports and independently compares normalized graphs with
  original-source outputs. This remains a prototype, not catalog acceptance.
- Complete qualification of all 204 upstream workflows, remaining numeric
  failures and aggregate acceptance remain open. Both TODO files are needed.

### Continuation v417-v446: source precision and native detection reuse

- The recorded obsolete-output cleanup remains 127.98 GiB. The current
  filesystem has approximately 221 GiB available; pinned checkpoints, failed
  numeric receipts and active frozen runtimes remain available.
- YOLOv5 v407/v412 passes all 57 cases three times on each Qt major. YOLOv6
  v414 passes all 63 cases three times on each major, plus frozen-loader and
  upstream-sample checks. Its serialized native source matrix passes 36/36
  Vulkan/CUDA rows.
- v424 repairs the two failed YOLO12 precision recipes without changing
  matching or numeric gates: CPU 6/6 and serialized GPU 12/12 pass. v428
  repairs YOLOv5-S low-threshold precision: CPU 3/3 and GPU 6/6 pass. The
  formal converter v435 reproduces all 784 candidate parameter tensors
  exactly and assigns distinct filenames, preserving earlier failed assets.
- Five RT-DETRv2 exports reuse the existing D-FINE native executor. v429
  passes CPU 15/15 and serialized Vulkan/CUDA 30/30 using original-source
  truth, stretch preprocessing and source-size coordinates. v430 registers
  five local conversions and fifteen scenarios. The new v432 binaries are
  running 70 cases three times on each Qt major; first rounds pass.
- v436 records 104/204 pinned source declarations. A declaration does not
  establish complete migration or release acceptance. The v437 full source
  matrix contains 131 rows; D-FINE segmentation truth requires the isolated
  ORT 1.32 environment, which the initial invocation omitted. Those failed
  attempts remain recorded; v446 repeats the 38 D-FINE/RT-DETRv2 rows with
  ORT 1.32 and unchanged numeric gates. Application inference remains GGML.
- Three pinned DEIMv2 exports reuse the same native executor in v441. CPU
  passes 9/9 default, low-threshold and empty comparisons, with zero integer
  coordinate error. v445 formal conversion reproduces all 1,374 parameter
  tensors exactly. Native Vulkan/CUDA runs await the existing serialized
  queue; production registration and dual-Qt acceptance remain pending.
- Full 204-workflow qualification, previously recorded source-accuracy
  failures and aggregate acceptance remain open. Both TODO files are needed.

### Continuation v447-v459: graph closure and additional native variants

- Cleanup receipts total 127.98 GiB; approximately 215 GiB is currently free.
  Active snapshots, pinned source assets and failed numeric evidence remain.
- v451 inventories 107/204 pinned upstream source declarations. This is a
  declaration count, not complete workflow qualification. Remaining families,
  recorded accuracy failures and aggregate acceptance are still open.
- The DEIMv2 prototype passes CPU 9/9 and serialized Vulkan/CUDA 18/18.
  Production acceptance caught a separate converter defect: removing unit-batch
  Squeeze outputs also removed the renamed QKV Split. v454 fixes that owner,
  adds ONNX graph validation before serialization and verifies graph metadata
  plus all 1,374 parameter tensors against the qualified native prototype.
  S/M digests were corrected; earlier failed artifacts remain available.
- v455 builds corrected frozen binaries and runs 73 cases three times on
  each Qt major, plus loader and upstream-sample checks. v432 completed
  all 70 cases three times on both Qt majors.
- v459 retries the corrected 140-row source matrix after restoring the
  isolated cache's pinned input ZIP. Its initial v456 preflight failure
  executed no inference. ORT 1.32 is used only for independent offline truth;
  application inference stays GGML. v458 owns the serialized GPU continuation.
- Gold-YOLO N/S/M/L native F32 prototypes pass all 12 CPU source comparisons:
  default, low-threshold and empty input, with repeated inference. GPU 24-row
  qualification, production registration and dual-Qt acceptance are pending.
- Correction to the older YOLOv9 receipt: v365 CPU is 35/36, not 36/36.
  GELAN-C Q8 low-threshold accuracy failed and remains unresolved. Its GPU
  diagnostics retain the same gates and do not establish qualification.
- Neither TODO document is complete or ready for removal.

### Continuation v460-v472: native graph ownership and current acceptance

- Cleanup remains 127.982 GiB reclaimed; the filesystem currently has about
  213 GiB available. Frozen runtimes, pinned sources and failed numeric
  receipts remain preserved. New snapshots share unchanged payloads.
- v466 inventory reports **111/204 declared checkpoint matches** and PARTIAL;
  a declaration is not a completed model or workflow qualification.
- Gold-YOLO N/S/M/L are registered as local F32 source conversions in existing
  owners. The formal graphs and all 972 tensors match the native prototypes.
  CPU passes 12/12. Vulkan/CUDA pass 22/24 combined: Gold-N low-threshold
  collapsed boxes exceed the existing 0.001 px corner gate on both backends.
  Separate-QKV diagnostic v462 reproduces the same errors and is rejected.
  No acceptance threshold, CPU fallback or publication claim was added.
- Gold v465 builds frozen binaries and runs 77 registrations three times on
  each Qt major, followed by loader and public-sample audits. These gates are
  still running. Validation-runner unit tests pass 186/186.
- DAMO-YOLO T/S/M/L prototypes reuse the existing D-FINE ggml graph executor
  and public borrowed-image API. v469 fixes positive-stride Slice handling
  and makes declared graph outputs part of segment ownership, preventing an
  unallocated device-only final output. All 12 CPU source comparisons pass,
  including 493-588 low-threshold boxes, integer coordinates and repeats.
  Vulkan/CUDA qualification v470 waits for the active serialized GPU job;
  production registration has not landed. v471 checks the existing 47-row
  D-FINE source matrix against this candidate before integration.
- DEIMv2 v455 Qt6 completes 73 registrations three times, loader and sample
  audits. Qt5 has completed two rounds with its third still running. The
  corrected 140-row CPU source gate v459 remains active; its GPU continuation
  v458 will run through the same serialized coordinator.
- The full 204-config migration, numeric failures, OCR and aggregate/UI
  acceptance remain open. Both TODO documents must remain.

### Continuation v681-v689: restart recovery and current catalog verification

- Retain the interruption receipts from the host restart; an interrupted process
  does not establish a completed matrix. Fresh runs use the preserved source,
  manifest and runtime identities (`model-port-inspection/resume-v681/`).
- Both current Qt builds and all three publication-contract checks per Qt major
  pass. The new 94-case suites are running three repetitions each. The expected
  published catalog now contains 867 task rows, including the eight supplemental
  files; its exact URL, digest and destination comparison remains pending until
  both suites finish (`regression-v682-current/`).
- The current Qt6 YOLO-NAS CPU matrix passes all 27 rows with the original gates
  (`yolonas-v683-native/qt6-receipt.json`). Qt5, Vulkan/CUDA, the 192-row detection
  CPU matrix, the 38-row depth CPU matrix and the 161-row OCR CPU matrix remain
  in progress. Partial raw OCR reports lack retained first-attempt outputs and
  cannot replace the complete repeated-process stability gate.
- Original RAM/RAM++ exports are being downloaded with checked HTTP ranges for
  source identity and numerical comparison against the existing tagging owner.
  ONNX remains an offline reference/conversion input. YOLOv5 segmentation is
  under source-graph inspection; no additional migration is claimed. The source
  declaration count remains 140/204 and complete upstream parity remains false.

### Continuation v690-v700: original exports, class filtering and retained failures

- Cleanup totals 128.739 GiB reclaimed. Frozen runtimes, original checkpoints,
  numeric failures and interruption receipts remain preserved; available space
  is approximately 163 GiB at this checkpoint.
- The original RAM/RAM++ exports are downloaded and SHA-256 verified. All 117
  learned Conv/MatMul/Gemm payloads in each export exactly match the existing
  tagging owner. Vocabulary and threshold identity cover all 4585 tags; no
  product ONNX runtime or duplicate tagging implementation was introduced.
- RAM passes all nine original-export CPU rows on both Qt runtimes
  (`ram-v690-original/`, `qt6-v698-source/ram.log`). RAM++ passes eight of nine
  Qt5 CPU rows: Q8 on bus consistently omits tag index 1197 (11 selected versus
  12 original tags). Both independent attempts fail the unchanged exact-tag
  gate; F32/F16 and the other Q8 inputs pass (`ram-v694-original-plus/`).
  Remaining Qt6 and serialized Vulkan/CUDA results are pending.
- YOLOv5 segmentation F32 passes seven original-export CPU scenes, including
  class filtering, empty output, threshold/NMS controls, masks and polygons
  (`yolov5seg-v691-source/`). Private F16/Q8 candidates fail the existing polygon
  gates and remain unqualified. GPU, Qt6 and publication acceptance remain open.
- Segmentation class selection previously stopped at a second filename gate in
  request preparation. The existing window, worker and C API now forward it.
  The final eight real-window scenes pass three repetitions on each Qt major,
  with no skips and unchanged frozen payloads (`ui-v693-class-filter/`). Keep
  the earlier failing Qt5/Qt6 receipts under `ui-v692-class-filter/`.
- GELAN passes all 36 rows on Vulkan and all 36 on CUDA. The serialized v684
  queue continues GroundingDINO, SAM2, YOLO-NAS, depth and detection work; v700
  follows it with RAM, RAM++ and YOLOv5 segmentation, retaining CPU numerical
  failures while still checking every affected GPU backend. The old waiting
  v695 coordinator was interrupted before any GPU work and retains its receipt.
- The current declaration audit is 143/204 and PARTIAL
  (`ram-v694-original-plus/upstream-inventory.json`). Declarations do not prove
  completed workflows. RiO N is an unpublished reuse experiment in the existing
  D-FINE executor; it has no completed numeric, UI or publication qualification.
  Both TODO documents remain necessary.

### Continuation v701-v719: source truth, RiO reuse and asynchronous UI readiness

- The v682 UI suites pass all 94 scenes three times on each Qt major, without
  skips. Their overall catalog receipts still fail: Qt6 lacked 14 supplemental
  URL rows; Qt5 observes 36 MapAnything URLs moving from `main` to the pinned
  commit. The v710 Qt6 catalog repair reproduces all 867 expected published
  rows. The independent MapAnything pin transition remains a separate catalog
  audit, not an inference or UI pass (`regression-v682-current/`,
  `qt6-v710-catalog/`). Historical failing receipts are retained.
- Original-export CPU acceptance passes all seven YOLOv5 segmentation F32 rows
  on both Qt runtimes. F16/Q8 private candidates remain unqualified. The
  serialized v700 GPU queue still follows v684; no publication is claimed.
- RAM++ Q8 CPU AUTO now reuses the existing weight-only dequantization path.
  The rejected v709 QKV-only attempt remains preserved. On bus, an independent
  pinned PyTorch GGUF-weight reference gives a maximum raw-logit error of
  0.006699 (previously 0.207119), with all 4585 classes checked and the missing
  tag restored. The unchanged probability, explicit-UPSTREAM compatibility and
  stability gates pass (`ram-v708-reference/`, `ram-v712-weight-only/`,
  `ram-v716-raw/gate.json`). Full nine-scene original-export reruns and the
  complete affected tagging gates remain pending; this is not a performance
  claim. The offline CPU reference clears candidate loader preloads so it
  actually loads its own pinned ggml runtime.
- All ten original RiO exports are downloaded and SHA-256 verified. The ten F32
  GGUF candidates preserve every original initializer's dtype and bytes
  (`rio-v715-acceptance/weights-audit.json`). They reuse the existing D-FINE
  executor and additive typed rotated-box result, plus the existing annotation
  geometry path. They have local-only catalog entries and mandatory digests;
  no second inference engine or product ONNX runtime was added.
- Focused RiO N-DOTA original-source CPU probes pass on Qt5 and Qt6, including
  all 300 outputs, labels, scores, angles and corners. L-DIOR and L-DOTA Qt5
  probes also pass. The canonical 50-scene CPU matrix is running; Qt6 and the
  serialized Vulkan/CUDA continuation are queued (`rio-v703-prototype/`,
  `rio-v705-source/`, `rio-v707-qt6/`, `rio-v715-acceptance/`,
  `qt6-v717-source/`, `gpu-v718-current/`). Publication remains pending.
- The new 96-scene UI suite includes two RiO workflows. Qt5 repeat one fails
  83 scenes, including model selection before the deferred model catalog has
  filled and X display connection errors. The diagnostic observes zero model
  choices (`rio-v719-selection/`); a readiness wait is under dual-Qt build and
  verification. Qt6's full repeat suite remains active. No failing assertion
  was removed and no scenario was skipped (`rio-v711-ui/`).
- The fresh native 192-row CPU matrix uses isolated offline ONNX Runtime 1.32
  references rather than the earlier stale binaries/reference package. OCR
  161-row CPU and the serialized GroundingDINO Vulkan/CUDA queue continue.
  The service API acceptance remains explicitly deferred for absent credentials.
- The source declaration audit is now 153/204 and PARTIAL
  (`rio-v715-acceptance/upstream-inventory.json`). A declaration, exact weight
  conversion or focused probe does not establish completed task acceptance.
  Both TODO documents remain necessary.


### Continuation v720-v724: RAM++ source closure and BRIA matting port

- RAM++ original-export CPU source truth passes all nine scenarios on Qt5
  (`ram-v713-acceptance/source-receipt.json`) and Qt6
  (`qt6-v717-source/receipt.json`, `ram-plus` result). The complete raw tagging
  gates and serialized GPU follow-ups remain active; no performance claim is
  established by these source-accuracy receipts.
- Qt6's catalog-readiness regression passes three scenarios three times, with
  unchanged immutable runtime and assets (`rio-v723-qt6-ready/qt6-receipt.json`).
  Qt5's complete 96-scene rerun and Qt6's full suite continue. Failed earlier
  receipts remain preserved.
- RMBG-1.4 extends the existing RMBG graph builder with its residual U-Net;
  228/228 original fused convolution initializers are byte-exact in the local
  F32 GGUF (`rmbg-v724-source/weights-audit.json`). The first original-source
  CPU image comparison passes: maximum RGBA error 1/255, alpha mean error
  0.000014/255, mask IoU 1.0, exact repeated output. This is focused evidence;
  the canonical multi-image, dual-Qt and serialized CUDA/Vulkan gates remain
  pending. The initial converter-header failure is retained.
- The existing annotation worker now returns the source-compatible transparent
  image instead of a foreground polygon. The window reuses its image export
  and thumbnail owners; batch results preserve existing annotations. The
  command-line consumer exports the same typed image as a matting PNG.
  Both Qt builds and new Run/Auto Run acceptance are in progress.
- The full validation runner passes 186 tests, the RMBG Qt5 C ABI contract
  passes, and the strict plugin boundary audit passes. Product inference stays
  GGUF/ggml; ONNX remains an offline conversion and reference dependency.
- The source declaration audit remains PARTIAL. All 204 tasks are not yet
  qualified, and both TODO documents remain required.


### Continuation v725-v734: matting receipts, real custom files and catalog drift

- The first RMBG-1.4 canonical attempt retains a runner-protocol failure: its
  probe repeated metric leaves in stdout and the report. The existing unique
  metric check rejected that ambiguity. The probe now prints metrics only in
  its report; no numeric bound or runner assertion was relaxed. The corrected
  Qt6 original-export matrix passes all three image scenarios, with exact
  repeated output and unchanged execution inputs
  (`rmbg-v729-acceptance/qt6-receipt.json`, `cpu-source` result).
- The original-source comparisons report maximum RGBA delta 1/255 on bus and
  zidane and 0 on black; mask IoU is 1.0 for all three. These are source accuracy
  receipts, not a performance or release qualification.
- The real RMBG Run/AutoRun UI test now imports a renamed, complete GGUF through
  the existing picker, removes the temporary catalog cache, and checks the
  resulting PNG against catalog inference. Removing the reference preserves the
  user's GGUF and clears its saved reference. Existing annotations and review
  flags remain preserved. Qt6's first two four-test repetitions pass with no
  skips (`rmbg-v731-qt6-ui/receipt.json`); the final repetition and Qt5 acceptance
  continue. The RMBG confidence control is hidden to match the pinned source UI.
- Earlier Qt6 depth-worker failures came from an omitted depth-model fixture.
  Their receipts remain failed and preserved. The corrected v731 fixture passes
  the same depth-worker assertion in both completed repetitions. No production
  depth workaround or weakened assertion was added.
- The existing qRMBG helper catalog assertions now distinguish the three
  published RMBG-2.0 files from the local RMBG-1.4 conversion. Qt6 passes all
  13 helper tests; the Qt5 helper build and complete source/UI gate continue.
- A fresh published-catalog audit detects 880 Qt5 rows versus 867 frozen Qt6
  rows: the difference is precisely ten independently published RiO and three
  independently published YOLO-NAS URLs. Their remote/cold-cache receipts live
  under `build_aicore_wheel_cpu/Testing/release-closure-20261204/assets/`.
  The immutable old snapshot and failing comparison remain preserved
  (`catalog-v732-audit/`); Qt6 catalog synchronization is in progress
  (`catalog-v733-sync/`). This updates the earlier unpublished-URL checkpoint;
  backend/model qualification remains a separate requirement.
- Original RMBG-2.0 and quantized-export acquisition/inspection continue in
  `rmbg-v726-source2/` and `rmbg-v734-v20-inspection/`. The existing RMBG graph
  remains the inference owner; no second model engine or product ONNX runtime
  was introduced. Declaration coverage is still 154/204 and PARTIAL. The full
  204-config migration, serialized Vulkan/CUDA queue and complete dual-Qt
  acceptance remain open, so both TODO documents remain necessary.

### Continuation v731-v737: completed Qt6 custom matting and source identity audits

- Qt6's corrected four-test RMBG selection completes all three repetitions:
  12/12 PASS, no skips, unchanged runtime and assets
  (`rmbg-v731-qt6-ui/receipt.json`). This includes real Run/AutoRun, renamed
  complete GGUF import, byte-identical user-file inference, removal of the
  saved reference while preserving the user's file, and the depth worker.
- Published catalog synchronization passes with exactly 880 identical rows on
  Qt5 and Qt6 (`catalog-v733-sync/catalog-receipt.json`). Both Qt majors pass
  the DFine/RMBG/helper contract selection. The first Qt5 contract executable
  was stale; its failed receipt remains, and rebuilding that existing target
  passes the unchanged assertions (`qt5-contracts-rebuilt.log`).
- The original SAM2 tiny video checkpoint matches all 468/468 existing F32
  catalog GGUF tensors byte-for-byte (`sam2-v735-video-source/receipt.json`).
  Existing SAM2/SAM3 inference and tracker APIs remain the implementation
  owners. Weight identity is not video workflow or numerical qualification.
- Both original RMBG-2.0 exports are retained with verified sizes and SHA-256
  (`rmbg-v726-source2/`). The floating export's 380 directly mapped parameters
  differ from the old GGUF beyond a simple FP16 roundtrip. The existing offline
  converter now resolves export transposes, inverted position-bias gathers and
  already-fused normalization in the existing graph's weight slots. Its 729
  mappings cover all 699 required runtime tensors with matching shapes
  (`rmbg-v736-source2/inventory-audit.json`). Original-source CPU comparison
  continues in `rmbg-v737-source2-cpu/`; the initial absent-image-path failure
  remains recorded. Quantized activation semantics and backend gates remain
  open. No product ONNX dependency or second RMBG/SAM inference engine was added.
- Fresh declaration audit with verified source aliases remains 154/204 and
  PARTIAL (`upstream-52017c-v737-inventory.json`). Queued and running CPU,
  CUDA/Vulkan and dual-Qt suites are not complete acceptance. Both TODO
  documents remain necessary.

### Continuation v738-v740: source quantization and Qt5 artifact diagnosis

- RiO original-source CPU qualification completes 50/50 rows with PASS and
  unchanged execution/runtime identities (`rio-v715-acceptance/receipt.json`).
  Its Qt6 and serialized CUDA/Vulkan qualification remain in progress.
- RMBG-1.4 original-source CPU qualification now passes all three rows on
  each Qt build (`rmbg-v729-acceptance/qt5-cpu/validation.json` and the existing
  Qt6 receipt). Qt5's UI selection still fails its unchanged hidden-confidence
  assertion. Visibility tracing and the frozen plugin's disassembly locate a
  stale binary: the current source's RMBG visibility update is absent from that
  executable (`rmbg-v739-qt5-ui/`). The owning source is being rebuilt; the
  original failed UI receipt remains intact. Qt6's final four-test selection
  already passes all three repetitions (12/12).
- The original quantized RMBG-2.0 export uses dynamic activation quantization.
  The existing offline converter preserves its 200 centered integer kernels
  and scales, export transposes and source-fused normalization in 929 GGUF
  tensors (`rmbg-v738-quant/inventory-audit.json`). The first conversion's GGUF
  name-length failure remains recorded; shortened scale names pass the complete
  tensor/shape inventory. This is conversion evidence, not numerical acceptance.
- The existing RMBG graph now reuses the shared dynamic-quantization callbacks
  and runtime scheduler/BackendLease for quantized-source CPU fallback. Ordinary
  models retain the direct allocator path. Qt6 builds and its RMBG contract pass;
  the Qt5 build and serialized original-source comparisons of both variants on
  both Qt runtimes continue (`rmbg-v740-current-source/`). The strict plugin
  boundary check passes. No ONNX product runtime or parallel RMBG engine is added.
- The running Vulkan GroundingDINO selection records a timeout in the second
  fused-bus repetition and continues later scenes. That failed receipt remains
  part of the outstanding acceptance surface; it is not counted as a pass.
- Declaration coverage remains 154/204 and PARTIAL. The 204-config migration,
  remaining workflow implementations, full backend matrix and dual-Qt regression
  are incomplete. Both TODO documents remain necessary.

### Continuation v742: task-local resource rules and preserved partial evidence

- User resource rule for this agent: every subsequent build, CTest/pytest,
  model reference run and other heavy command must use at most six workers or
  threads. Heavy jobs execute sequentially, including CPU versus GPU work.
  Never use bare `-j`, `-j$(nproc)` or overlapping background heavy commands.
  Apply limits to this task's commands only; do not change cgroups, affinity,
  system/user services, global resource limits, containers, desktop programs,
  other agents or existing daemon/agent sessions. Preserve this rule on handoff.
- Overlapping task-owned CPU work and automatic waiting launchers were
  interrupted, with exact process identities and the reason preserved in
  `resource-v742-serial/interruption.json`. Their KeyboardInterrupt receipts
  are incomplete runs, not new model correctness failures. Existing immutable
  reports, binaries and inputs remain preserved. Only the already-running
  v684 Vulkan/CUDA matrix remains admitted as a heavy job. Interrupted queues
  require sequential resumption; terminal interrupted receipts are not proof
  that their dependencies passed.
- Before interruption, the Qt6 RiO source comparison completes 50/50 PASS and
  RAM++ completes its six-row original-model CPU comparison with PASS
  (`qt6-v717-source/receipt.json`, `ram-v720-raw-cpu/receipt.json`). Qt5's rebuilt
  RMBG four-test selection passes its first repetition; later repetitions were
  interrupted and remain unqualified (`rmbg-v739-qt5-ui/receipt.json`).
- Both Qt builds of the RMBG quantized-source graph compile successfully.
  Original floating RMBG-2.0 comparison still fails the unchanged maximum-RGBA
  gate: 250 versus 8, despite mean RGBA 0.07094, mean alpha 0.17337 and mask IoU
  0.99849 (`rmbg-v737-source2-cpu/receipt.json`). Sparse pixel diagnostics are
  added to the existing probe without another inference or a debug ABI;
  the v740 quantized/float matrix was interrupted before a complete report.
- The earlier Qt6 96-scene suite passes its first repetition, then records a
  tagged-run-path timeout in repetition two (`rio-v711-ui/qt6-receipt.json`).
  Preserve that failure. Current 96-scene, three-repeat dual-Qt qualification
  remains pending; the waiting v741 launcher was interrupted for serialization.
- Declaration coverage remains 154/204 and PARTIAL. Both TODO files stay until
  the complete migration, numerical backend matrix and UI acceptance pass.

### Continuation v743: one recovery queue and the actual SAM2 camera reference

- `resource-v742-serial/run.py` is the sole recovery coordinator. It waits for
  the admitted v684 GPU owner to close, then runs 29 existing interrupted or
  pending commands sequentially. Its plan retains all original numeric gates,
  assertions, timeouts and failed receipts. New model commands use two threads,
  CTest uses one worker, and command-local OpenMP caps stay at six. No system
  controls or other agent tasks are changed. `plan-preview.json` records the
  reviewed plan; this preparation does not constitute numerical acceptance.
- Upstream's SAM2 video tutorial installs `CVHub520/segment-anything-2`, and
  `segment_anything_2_video.py` calls its `build_sam2_camera_predictor`.
  The actual camera branch is pinned at
  `9238368a6db458f2e693bd10919f9827a09240cf`; its 29 Python/YAML source files
  have closure SHA-256
  `f5bd7fcbc950eae47d8811e80e56fe3efad2aa9dcf2d144c107496077be48232`
  (`sam2-v743-camera-source/source-identity.json`). A current Meta video
  predictor alone is not evidence for this fork's streaming-memory behavior.
- The existing `core/AICore/scripts/run_sam2_reference.py` now has an offline
  `sam2-video` capture mode. It authenticates the predictor, original upstream
  adapter and JPEG decoder, runs original prompt/tracking methods unchanged,
  and stores per-frame pixels, raw logits, masks, object IDs and replacement
  behavior. Interrupted captures remain INCOMPLETE. The initial scope is one
  confirmed object; multi-object, correction/reset and shape export remain
  separate unmet acceptance requirements. Only syntax/format checks have run;
  the real reference and candidate comparisons must execute sequentially.
- Production tracking stays in the existing AICore SAM3/SAM2 C ABI and shared
  qSAM3 VideoWorker/VideoTab. No additional inference engine, public debug ABI
  or product ONNX runtime is introduced. Declaration coverage stays 154/204
  and PARTIAL; both TODO documents remain open.

### Continuation v744: legacy dispatch replaced before over-budget commands

- The legacy v684 dispatcher still held future NAS/depth commands with two
  row workers and four threads each. Those combinations could exceed the
  user's task-local cap. The waiting v742 launcher and legacy dispatcher were
  interrupted; no other session, daemon or system control was changed.
- Interrupting the legacy launcher also ended its active Grounding Vulkan
  validation child. The intended child adoption failed. This is explicitly
  recorded in `resource-v744-serial/adoption.json`, rather than claiming that
  the child remained running. The existing log completes fourteen scenes and
  one attempt of scene fifteen, retains the fused-bus second-attempt timeout,
  and never produced a complete 23-row report. All those files remain intact.
- `resource-v744-serial/run.py` now owns the sole active heavy queue, replacing
  v742. Its preflight checks 41 sequential commands and 30 identity manifests.
  It runs one row at a time with two inference threads and command-local
  library/OpenMP limits, including the unchanged full Grounding Vulkan/CUDA
  selections, SAM2, NAS and depth selections formerly held by v684. Completed
  GELAN and YOLOv7 backend matrices are retained without rerunning them.
- The queue starts with original-source RMBG-2.0 diagnostics, then proceeds
  through the existing dual-Qt UI/native checks and backend dependencies.
  Every new result has a separate path. No interrupted run, prepared plan or
  syntax check counts as numerical qualification. SAM2 camera capture is
  implemented but has not yet executed. The complete migration remains open.

### Continuation v745: command-local limits include preprocessing pools

- The resource rule applies to every build, test and reference command owned
  by this task: at most six workers/threads, one heavy command at a time, and
  no system-wide limits or changes to another agent, desktop or daemon. It
  also remains a handoff requirement. OpenMP environment settings alone were
  insufficient: shared linear resizing and three OCR preprocessing/decoding
  paths created independent pools from hardware concurrency.
- Those four existing owners now use the repository's `Parallel.h` OpenMP
  directives instead of their hand-written pools. Per-row arithmetic and the
  public ABI are unchanged. This removes independent thread admission rather
  than adding a global machine policy or a task-specific environment switch.
  Old frozen binaries still contain the old pools; they must not resume under
  a claim that command-local OpenMP settings also cap their `std::thread`s.
- The v744 dispatcher was stopped without interrupting its active Qt6 child.
  After that child completed, the dispatcher was closed before any later
  command started. Three original-source reports remain intact: Qt5 quantized
  and Qt6 quantized have the same output hashes, maximum RGBA delta 253 and
  mean alpha delta 0.3298125; Qt5 floating has maximum RGBA delta 250 and mean
  alpha delta 0.1733665. All three fail unchanged numeric gates. See
  `resource-v744-serial/thread-budget-stop-receipt.json`; the older parent
  receipt's RUNNING field is superseded by this explicit closure record.
- The affected Qt5/Qt6 targets are rebuilt sequentially before further model
  admission. Qt5 AICore builds; its white-box PNG target initially exposed an
  incorrect project-relative include path, corrected to the existing header's
  path relative to the test owner. Keep that failed build log and its retry.
  No successful compile, source plan or stable hash closes the remaining
  204-configuration, three-backend or repeated UI acceptance requirements.

### Continuation v746: bounded rebuilds pass; source attribution continues

- Qt5 and Qt6 rebuilt the affected AICore and existing contract targets with
  `-j2`, command-local library/OpenMP caps and autogen parallelism two. The
  existing image-view, PNG, OCR C-API and RMBG C-API selections pass 4/4 on
  each Qt major, sequentially with `ctest -j1`. See
  `resource-v745-threads/completion.json`; the failed first Qt5 build remains
  preserved. These are contract checks, not a full model or release verdict.
- The RMBG source's coordinate clips initially suggested replicated borders.
  Static topology inspection disproves that hypothesis: the source first pads
  the input with zeros and then clips to that padded extent. No border change
  was made. The original floating/quantized failures remain open.
- A transient diagnostic under `rmbg-v746-taps/` retains existing encoder and
  decoder graph tensors and compares them with additional outputs from the
  unchanged original export. It compiles a build-directory copy of the owning
  graph; no product debug ABI, alternate inference engine or weakened gate is
  added. The temporary reference copy is deleted after capture. Only completed
  numeric comparisons can qualify a model. The 204-model migration, remaining
  three-backend matrix, SAM2 video truth and repeated UI checks stay open.

### Continuation v747: original RMBG image-patch channel order identified

- Intermediate capture narrows the first material floating-source divergence
  to the decoder's image-input path: full/half Swin relative L2 errors stay
  around one part per million and the squeeze output remains similarly close,
  while decoder block four rises to about 0.036 relative L2. Adding reference
  outputs leaves the original final alpha bit-identical; see
  `rmbg-v746-taps/comparison.json` and `reference-output-check.json`.
- The original export splits width before height, then concatenates RGB
  patches along the channel axis: `(wg hg c)`. The existing graph consumes
  `(c hg wg)`. The offline converter now permutes only the four first IPT
  convolution weight tensors into the existing graph's layout, including
  centered quantized values. Runtime graphs, public APIs and existing published
  RMBG behavior remain unchanged. The first regenerated floating GGUF changes
  four tensors and leaves 725 tensors byte-identical; see
  `rmbg-v746-taps/conversion-audit.json`.
- Original-export C-API acceptance is running with the corrected floating
  artifact and a frozen library containing the bounded preprocessing changes.
  This note records the causal finding and implementation only; it does not
  declare the pending float/quantized, Qt5/Qt6 or GPU checks successful. The
  original failed artifacts and intermediate diagnostics remain preserved.

### Continuation v748: floating RMBG source acceptance and quantized failure

- The corrected original floating RMBG-2.0 export passes the Qt5 CPU strict
  public image-view probe on `bus.jpg`: maximum RGBA delta 1, mean alpha delta
  0.001588, mask IoU 1.0, unchanged borrowed input and identical repeated
  output hashes. Evidence: `rmbg-v746-taps/qt5-f32/report.json`.
- The quantized source remains unqualified: the corresponding corrected
  GGUF records maximum RGBA delta 254, mean alpha delta 0.353674 and mask
  IoU 0.996797. Evidence: `rmbg-v746-taps/qt5-quant/report.json` and retained
  candidate/reference images. The existing numeric gates are unchanged.
  Intermediate source/candidate attribution continues in
  `rmbg-v749-quant-taps/`; floating acceptance does not qualify quantization.
- Both probes ran serially with two inference threads, an OpenMP thread limit
  of six and single-thread BLAS. No system resource controls were changed.
  Dual-Qt source acceptance, remaining inputs and CPU/CUDA/Vulkan qualification
  remain open; neither TODO document is complete or eligible for deletion.

### Continuation v751: Vulkan floating truth and quantized normalization

- The corrected original RMBG-2.0 floating export also passes Qt6 CPU on
  `bus.jpg`, with the same repeated output hash as Qt5 CPU. Qt5 Vulkan passes
  the unchanged source gate: maximum RGBA delta 1, mean alpha delta 0.001851,
  IoU 0.999994675, stable repeats and unchanged borrowed input. Evidence:
  `qt6-noble/parity-v748-rmbg/cpu/float/report.json` and
  `model-port-inspection/rmbg-v751-normalization/qt5-vulkan-f32/report.json`.
- Qt5 CUDA remains failed at maximum RGBA delta 9 against the existing limit
  8; no threshold was changed. Qt6 Vulkan fails before inference because the
  frozen Qt6 build has CUDA/Vulkan disabled and its current container exposes
  no GPU devices. This is an unfulfilled build/runtime prerequisite, not GPU
  accuracy evidence; retain `parity-v748-rmbg/qt6-vulkan-float.log`.
- Quantized attribution proves identical input quantization and first patch
  convolution. Sparse quantized bytes first diverge after normalization.
  Isolated scalar/vector arithmetic now reproduces all 12,582,912 values of
  each first-block normalization exactly. Packet FMA, reduction order and
  fused affine arithmetic matter; a disposable GGML graph experiment is the
  next check. See `rmbg-v750-first-block/comparison.json` and
  `rmbg-v751-normalization/vector-comparison.json`. This does not qualify the
  full quantized model, remaining inputs or the 204-model migration.
- Every build, test and model-reference command remains capped at six
  workers/threads, with this agent's heavy tasks executed sequentially.
  No cgroup, affinity, service, container resource limit or other session was
  modified. Preserve this command-local rule across continuation/handoff.

### Continuation v763: exact quantized encoder and isolated decoder attribution

- Disposable GGML diagnostics now reproduce all eight original RMBG-2.0
  quantized encoder scale outputs and the complete context concatenation
  bit for bit. The causal fixes preserve normalization reduction/FMA order,
  apply attention scaling after the dot product, reuse the existing source
  softmax/GELU/matmul helpers, and preserve source resize coordinate and
  coefficient arithmetic. Evidence: `model-port-inspection/rmbg-v760-source-resize/comparison.json`.
- Fixed-input extraction proves the original squeeze-block output is unchanged
  by diagnostic capture. Its entry, offset and modulator convolutions match;
  the first remaining divergence is deformable sampling. Padded coordinates,
  sequential corner accumulation and source sigmoid arithmetic reproduce all
  four original deformation branches exactly. The corrected isolated GGML
  squeeze output and every captured quantized activation byte are identical.
  Evidence: `rmbg-v761-sq0/oracle.json`,
  `rmbg-v762-deform-oracle/comparison.json` and
  `rmbg-v763-source-deform/comparison.json` under model-port-inspection.
- These are diagnostic results, not full-model/public-ABI acceptance. The
  complete corrected quantized graph, all input fixtures, both Qt majors and
  CPU/CUDA/Vulkan still require qualification. Qt5 floating CUDA's maximum
  RGBA delta 9 failure and Qt6 GPU build/runtime prerequisites remain open.
  Original references, failure reports and numeric thresholds are preserved;
  no ONNX inference dependency was added to the application.
- Resource limits remain command-local: no more than six build/test/reference
  workers or threads, with this agent's heavy tasks executed sequentially.
  Do not resume the closed v744 plan or old unbounded preprocessing binaries.

### Continuation v765: native quantized RMBG source acceptance

- The complete diagnostic graph now matches all eight original encoder outputs,
  the context concatenation and all five decoder outputs exactly. Final raw
  alpha maximum error is 2.384186e-7. The measured arithmetic fixes were landed
  in the existing RMBG graph owner; no application ONNX dependency was added.
  Evidence: `model-port-inspection/rmbg-v764-source-decoder/comparison.json`
  and `landing.json`.
- The native Qt5 AICore build and `test_rmbg_capi_contract` pass. The frozen
  runtime (AICore SHA-256 `059daebf5dd7bada5af6800f109213e9793a3e9ad866dfa95c213acf31dc1e4a`)
  passes the unchanged original quantized RMBG-2.0 CPU gate on bus.jpg:
  maximum RGBA delta 1, mean alpha delta 0.0037277092, mask IoU 1.0,
  identical repeated outputs and unchanged borrowed BGRA input. Evidence:
  `rmbg-v765-native/qt5-cpu-quant-bus/report.json` and
  `rmbg-v764-source-decoder/qt5-contract.xml` under model-port-inspection.
- Removed 9.763 GiB of superseded diagnostic tensor binaries after recording
  hashes; retained comparison reports, original references, reproducers and
  the latest complete graph outputs. Evidence:
  `rmbg-v764-source-decoder/superseded-output-cleanup.json`.
- CPU success does not qualify remaining fixtures, CUDA/Vulkan, Qt6 or all
  204 configurations. The existing floating CUDA failure remains open.
  GPU timings collected with desktop contexts present are not controlled
  performance evidence. Keep both TODO documents until all acceptance closes.
- Every build, test and reference command uses at most six workers/threads;
  this agent's heavy tasks run sequentially. Limits are command-local only.
  Preserve all system services, resource controls, desktop and agent sessions.

### Continuation v765b: dual-Qt quantized CPU closure and GPU interruptions

- The Qt6 mirror builds and `test_rmbg_capi_contract` passes. Its frozen AICore
  SHA-256 is `bfae6c476eefaede9ed0d9459a74fa5d41c79fd4dedb987b6dfab50b4f9cfc4d`.
  The original quantized bus gate passes with exactly the Qt5 metrics and
  repeated output SHA-256
  `171c553dd6b11745d7eb7e36b2766843b1b83414b75cd685afa3038f74057e1e`.
  Evidence: `model-port-inspection/rmbg-v765-native/qt6-build.json`,
  `qt6-noble/parity-v765-rmbg-qt6-contract.xml`, and
  `qt6-noble/parity-v765-rmbg/cpu-quant-bus/report.json`.
- Two native Vulkan quantized runs ended with SIGTERM (86.58 s and 126.58 s)
  before producing numeric reports. The sender/cause is not established;
  these are unverified rows, not source-accuracy results. Preserve
  `rmbg-v765-native/vulkan-interruptions.json`, both command receipts and logs.
  No termination was ignored and no system controls or other sessions changed.
  Continue the remaining fixture/backend matrix with the same unchanged gates.

### Continuation v766: fix duplicate hybrid-graph allocation at its owner

- CUDA allocation diagnosis exposed a 21,843,042,816-byte request. RMBG alone
  reserved and then allocated the same hybrid graph; the first partition
  rewrites source pointers, while GGML requires a fresh graph after reservation.
  Deleted the redundant reserve call, matching the other AICore owners.
  No fallback, extra option or application ONNX dependency was added.
  Evidence: `model-port-inspection/rmbg-v765-native/cuda-allocation.log` and
  `rmbg-v766-scheduler/cause.json`.
- The rebuilt native library and C ABI contract pass. The corrected runtime
  (SHA-256 `3e3e0cf8771e36946b736ece0320423ddff2645cc0b873372abdad0896a6d0ed`)
  now allocates successfully and passes original quantized RMBG-2.0 on CUDA:
  maximum RGBA delta 1, mean alpha delta 0.0037277092, IoU 1.0, unchanged
  borrowed input and identical repeated outputs. Its output hash matches the
  dual-Qt CPU result. Evidence: `rmbg-v766-scheduler/qt5-cuda-quant-bus/report.json`.
- Vulkan, remaining fixtures, Qt6 rebuild after this allocation fix and the
  floating CUDA accuracy failure remain open. The previous SIGTERM sender is
  still unattributed; allocation failure and interrupted runs are distinct
  evidence. All heavy work stays serial and command-local concurrency <= 6.

### Continuation v766b: Vulkan quantized source gate passes

- The corrected native runtime passes the unchanged original quantized
  RMBG-2.0 gate on Vulkan0 for bus.jpg: maximum RGBA delta 1, mean alpha
  delta 0.0037277092, mask IoU 1.0, stable repeats and unchanged borrowed
  input. Its output hash matches CUDA and the earlier dual-Qt CPU results.
  This run completed normally without a SIGTERM event. Evidence:
  `model-port-inspection/rmbg-v766-scheduler/qt5-vulkan-quant-bus/report.json`
  and its signal/command logs.
- This closes the native GPU bus quantized rows only. Remaining fixtures,
  the Qt6 rebuild after the allocation fix, floating CUDA accuracy and
  complete migration/regression coverage still require their own evidence.

### Continuation v768: strict CUDA attribution and preserved isolated candidate

- The frozen v766 Qt6 build and C ABI contract pass. Its original quantized
  RMBG-2.0 Zidane gate passes with maximum RGBA delta 1, mask IoU 1.0,
  stable repeats and unchanged borrowed input. This complements, but does not
  replace, the previously recorded bus and remaining backend rows.
- v767 attributes the floating CUDA bus failure to fused Swin cuBLAS TF32:
  the same fused graph with process-local TF32 disabled reduces maximum RGBA
  delta from 9 to 1. The unfused strict graph reaches the same rendered hash.
  This is diagnostic attribution, not public-ABI or release acceptance.
- The scoped candidate preserves fusion, tags the existing per-session strict
  profile, and saves/restores cuBLAS math mode around this operator. The
  registered Vulkan patch also honors command-local CMAKE_BUILD_PARALLEL_LEVEL
  for its nested shader compiler. All five ordered patch manifests pass
  pristine application, idempotent replay and exact reverse restoration.
- Shared source files changed externally during the native build: the RMBG
  graph reverted and the source probe/converter disappeared. Stopped only this
  task's exact native build command and descendants; its stopped attempt is
  not a build or numerical pass. Candidate code, exact probe and patch are
  retained under rmbg-v768-strict-cuda/retained-change and scoped-fix.patch.
  Continue independent checks in the isolated Qt6 mirror while the shared
  source disposition is clarified; do not certify it as current main source.
- Evidence lives under model-port-inspection/rmbg-v767-cuda-float-ablation/
  and rmbg-v768-strict-cuda/, including source-drift-identity.json,
  source-drift-stop-confirmed.json and replay-receipt.json. Full 204-config
  migration and remaining backend/UI gates remain open; retain both TODOs.
- Handoff resource invariant: every build/test/reference command has at most
  six workers/compute threads; this agent runs heavy tasks sequentially. Set
  limits only on its commands. Preserve all cgroups, CPU affinity, services,
  global resource settings, desktop, Qoder, Nautilus and daemon/agent sessions.

### Continuation v768b: transient rebase resolved; main candidate restored

- Git reflog identifies the source interruption as a transient pull/rebase,
  completed at 2026-12-04 21:15:10 +0800. The RMBG graph and both modified
  registered patches now exactly match their retained candidate hashes. The
  source probe, converter and model/sample catalog also reappeared. No manual
  restoration of shared files was performed; the clarification is resolved.
- Retired only this task's redundant isolated backend build and resumed the
  existing native source owner, with outer and nested shader concurrency 2.
  Preserve stopped-attempt receipts separately from successful acceptance.
- The isolated Qt6 candidate builds and passes its C ABI contract. Its original
  quantized bus gate passes: max RGBA delta 1, mask IoU 1.0, unchanged borrowed
  input and identical repeated output SHA-256 171c553dd6b11745d7eb7e36b2766843b1b83414b75cd685afa3038f74057e1e.
  Evidence: rmbg-v768-strict-cuda/source-drift-resolved.json,
  isolated-build-retirement.json, qt6-build.json, and
  qt6-noble/parity-v768-rmbg/cpu-quant-bus/report.json. Remaining source,
  backend, publication and complete 204-configuration acceptance stays open.

### Continuation v768c: required branch verified

- User requires all production edits to remain on `users/dahailu/v3.9.5`.
  The current checkout and all eight inspected source owners already match
  commit `32d433e08a2137a7bb33d52f1b19f6805110bc54` on that branch byte for
  byte, including the RMBG graph, both registered backend patches, converter,
  source probe, model catalog, shared manifest and sample catalog. No checkout,
  reset, cherry-pick or manual restoration was needed. The earlier apparent
  deletion was a transient rebase view, not lost branch content.
- Evidence: `rmbg-v768-strict-cuda/required-branch-verification.json` under
  `build_app/Testing/parity-continuation/model-port-inspection`. Validation
  copies remain disposable build artifacts, not a separate production owner.
- Preserve this branch requirement and command-local concurrency <= 6 during
  continuation and handoff; heavy commands from this agent remain sequential.
  Do not change system-wide controls or any other desktop/agent session.

### Continuation v769: source variants registered on the required branch

- The normal v768 native build and RMBG C ABI contract pass. The frozen runtime
  has libAICore SHA-256 9a2c679885bea71c1145b22b2599e7aeaa99113ba501aebd121ba3cd36ac4478.
  Its public-ABI CUDA floating bus regression passes: maximum RGBA delta 1
  (previous failure 9), mean RGBA delta 0.0015092021033379058, mask IoU 1.0,
  identical repeated outputs and unchanged borrowed input. This is source
  accuracy and repeatability evidence, not controlled performance evidence.
- Production edits remain on users/dahailu/v3.9.5. Two original RMBG-2.0 GGUF
  variants are registered in the existing task catalog and digest owner; six
  shared-manifest scenarios retain the original bus/Zidane/black numeric gates
  and pin both original ONNX checkpoints for offline reference only. Download
  URLs stay null until actual publication and attribution review are complete.
- The existing qAnyLabeling RMBG worker selects the public strict math profile.
  Its existing quantization parser recognizes dynamic-u8, and the same Run,
  transparent PNG export, batch, manual-annotation preservation, custom GGUF
  import and remove-reference test is reused for both new source variants.
  Final Qt5/Qt6 builds, contracts and complete numerical/UI matrices are pending;
  the new catalog entries are not a claim that those gates have passed.
- Retired only five stopped validation source/build/object copies, totaling
  319208232 logical bytes. Preserved logs, retained source, patches, provenance,
  baselines and qualified runtimes. Evidence: rmbg-v768-strict-cuda/
  retired-build-cleanup.json and qt5-cuda-float-bus/report.json; final edits and
  verification receipts are under rmbg-v769-catalog-final/.
- Handoff invariants: keep production changes on the required branch; all
  build/test/reference concurrency and compute threads <= 6, with this agent's
  heavy commands sequential. Do not change cgroups, CPU affinity, services,
  global limits, containers or any other desktop/daemon/Agent session. Qt6's
  retained container is CPU-only; native Vulkan and CUDA acceptance is separate.
  Full 204-configuration and new-binary acceptance is still incomplete. Retain
  both TODO documents; remote vendor-service acceptance stays operator-deferred.

### Continuation v769b: final builds pass; quantized black accuracy remains open

- The catalog/plugin candidate builds on both Qt majors; both existing RMBG
  contract selections pass 2/2 without skips. Frozen libAICore SHA-256 values:
  Qt5 830ba8478131fc0c92a4ff355333a51069101e5cf05145ee6e33ff2ae93038ef;
  Qt6 6e36670416462319703ed9ac94b718c9e8e490dcb95a94eec05b49d3c8e15e63.
- The final numerical matrix stops after five passing CUDA rows: dynamic-u8
  black fails the unchanged maximum RGBA/Alpha delta gate 8 with delta 24.
  A sequential CPU reproduction also fails with delta 34. Both retain stable
  repeated output and unchanged input; neither is an accuracy pass. Trace the
  first divergent source stage before changing the owning implementation.
- Evidence: rmbg-v769-catalog-final/{native-build.json,qt6-build.json,
  sequential-matrix.json,qt5-cuda-quant-black/report.json,
  qt5-cpu-quant-black/report.json}. Remaining numerical and GUI rows have not
  passed on this candidate. Keep both TODOs and all previous acceptance gaps.
- Keep production edits on users/dahailu/v3.9.5; validation copies are disposable.
  Every command remains limited to six workers/compute threads, with builds
  using two jobs and this agent's heavy work sequential. No system controls
  or other desktop/daemon/agent sessions are changed.

### Continuation v773: quantized pooling fixed; source numerical matrix passes

- Production owners are present in HEAD 97faf3c8f55540e9571395c831e241e1d4a81f9e
  on users/dahailu/v3.9.5. The 13 retained source pins match this checkout and
  the disposable Qt6 validation mirror. No branch reset or source restoration
  was required; preserve unrelated changes from other sessions.
- Exact source-stage tracing places the first quantized black-image difference
  at GlobalAveragePool, after bit-identical encoder and ASPP branch outputs.
  A 4.76837158203125e-7 reduction difference changes dynamic-quantization bytes.
  The existing RMBG graph now uses the original four-lane reduction order for
  source-quantized ASPP pooling only. An isolated decoder comparison becomes
  bit-identical; floating graphs and public inference contracts are retained.
- Both Qt builds and the existing RMBG/helper contracts pass, 2/2 per Qt major
  with zero skips. The complete scoped numerical selection passes 24/24:
  two source variants x bus/Zidane/black x native CPU/CUDA/Vulkan and Qt6 CPU.
  Across all rows, maximum RGBA delta is 1, minimum mask IoU is
  0.9999946745199746, repeated output is exact and borrowed input is unchanged.
  The original maximum delta 8, mean delta 0.25 and mask IoU 0.995 gates were
  not changed. This is source accuracy/repeatability, not performance evidence.
- Evidence under build_app/Testing/parity-continuation/model-port-inspection:
  rmbg-v770-black-trace/, rmbg-v771-db4-trace/, rmbg-v772-pool-order/ and
  rmbg-v773-pool-final/{native-build.json,qt6-build.json,sequential-matrix.json,
  required-branch-final-candidate.json,source-pins.json}. Frozen AICore hashes:
  Qt5 57b32cc56127033ea537b696071774bcc65b5543775372e74de23200b7dfad8b;
  Qt6 9265391346595e2e89fb14a78357cd082a5a4b508de197c787b9c112239cab26.
- Real plugin workflow repetitions, both-Qt real-GL checks and the shared
  validate_all.py three-backend selection remain pending at this checkpoint.
  Original SAM2 camera video truth is captured for three pinned frames using
  the existing Tiny weights; its existing tracker matches the seed at IoU
  0.987221494102228 but subsequent masks reach 0 and 0.5464199348123225.
  This is a reproduced compatibility gap, not a completed SAM2 video port.
  Evidence: sam2-v775-video-truth/{frames.json,original-camera.json,
  existing-tracker-cpu.json}. Reuse the existing AICore tracker for the fix.
- Retain both TODOs: complete 204-configuration migration, complete new-binary
  regression, model publication and remaining workflow acceptance are open.
  Keep command-local workers/compute threads <= 6, builds at two jobs and this
  agent's heavy commands sequential. Do not alter system controls or other
  desktop/daemon/agent sessions. Remote vendor-service acceptance is deferred
  by the operator; the retained Qt6 container remains CPU-only.

### Continuation v775a: qualify the initial SAM2 video diagnostic

- The first direct-C-API experiment omitted the conditioning-frame replay
  already present in qSAM3 VideoWorker and its existing video contract test.
  Its next-frame IoU values therefore do not establish a defect in the
  production GUI video sequence. Preserve the initial receipt as an incomplete
  diagnostic; rerun both existing SAM2 profiles with the complete worker call
  sequence before selecting any tracker change. No SAM2 production edit was
  made from that initial result, and existing frame-index semantics remain.
- Original camera captures and all existing SAM2 GGUF weights are reused.
  Remaining video accuracy, backend and UI acceptance stays open. Evidence:
  sam2-v775-video-truth/compare_existing_tracker.py (--replay-conditioning),
  qSAM3/src/VideoWorker.cpp and qSAM3/tests/test_sam3_contract.cpp.


### Continuation v777: publish original-export RMBG-2.0 conversions

- Work remains on users/dahailu/v3.9.5. The existing implementation is in
  97faf3c8f; this continuation changes its catalog metadata and existing
  contracts, without adding an inference implementation or application ONNX.
- Existing Qt5/Qt6 workflows pass 18/18, three repetitions of all three source
  variants per Qt major. Existing real-GL workspace checks pass 6/6 under
  xvfb/xcb, three repetitions per major, with zero skips. These supplement the
  retained 24/24 independent original-export numerical comparisons.
- Published Asher-1/RMBG-2.0-GGUF at immutable revision
  c07bef99b3df6209ad84a4af8e0e12953dac07ec. Both GGUF sizes and remote LFS
  SHA-256 values match retained conversion artifacts. The ten-file bundle
  includes exact converter/helper snapshots, original BRIA notices/licenses,
  reproduction commands and sanitized scoped acceptance. Publication reuses
  the current AICore RMBG graph and carries no complete-release or speed claim.
- The task-owned catalog now supplies both immutable download URLs. Existing
  digests/cache ownership are reused; the six source scenarios are no longer
  local_only. Both rebuilt Qt majors pass their two existing RMBG/helper
  contracts, and the repository-wide strict plugin-boundary gate passes.
- The first shared-runner attempt stopped before inference because local-only
  models had no download-catalog rows. Preserve that failed preflight. A fresh
  empty-model-cache run against the now-published catalog, followed by CPU,
  CUDA and Vulkan source scenarios, is pending; do not claim it passed yet.
- Complete SAM2 worker replay now reproduces the accuracy gap with existing
  Tiny weights and original camera frames. Native profile seed/next IoUs:
  0.9990051401094346 / 0.7315630505914926 / 0.7694547379565908; source-image
  profile: 0.987221494102228 / 0.4627123262784994 / 0.3590902863405946.
  No SAM2 production change is made at this checkpoint. Trace and fix the
  existing tracker owner; retain the incomplete omitted-replay experiment.
- Evidence: rmbg-v773-pool-final/{gui-matrix.json,gl-matrix.json},
  rmbg-v776-publication/{bundle-review.json,publication.json,bundle/},
  rmbg-v777-public-catalog/{build-contracts.json,source-pins.json} and
  sam2-v775-video-truth/complete-worker-diagnostic.json under the retained
  model-port-inspection directory. Keep both TODOs while the complete 204
  migrations, remaining new-binary regressions and acceptance gates are open.
- Continue sequential heavy commands with command-local concurrency <= 6;
  builds use two jobs, CTest one job. Preserve all other desktop and agent
  sessions and their unrelated working-tree changes.


### Continuation v777a: public cold-cache source gate passes all three backends

- The shared validate_all.py selection passes 18/18 source scenarios: six
  each on native CPU, CUDA and Vulkan, with zero skips or incomplete rows.
  Each scenario uses two independent processes, one warmup and two measured
  forwards per process, six compute threads and one runner/download job.
- Both public GGUF files were downloaded into an initially empty model cache:
  1,765,763,296 bytes, verified against the existing catalog digests. GPU runs
  reuse and reverify these files. Across all 36 process attempts, maximum
  RGBA delta is 1, minimum mask IoU is 0.9999946745199746 and maximum mean
  alpha delta is 0.0037277091906721535. Existing thresholds are unchanged.
- Execution uses the frozen shared runner/source closure and newly built
  public-catalog runtime. libAICore SHA-256 is
  26509662f3e19e59bc62ceaf28d8d52ffe438feeeff3ef2c1747a5146fd890e2.
  Concurrent unrelated shared-tree changes are recorded separately; the
  execution snapshot remains unchanged. No application ONNX runtime is added.
- Published sanitized acceptance and model-card updates to
  Asher-1/RMBG-2.0-GGUF at eaaa54465dded91f2fcd5f13475f416744a8c8c0;
  both remote document hashes and the unchanged GGUF LFS hashes are verified.
  Catalog download URLs remain pinned to the original model publication.
- Evidence under model-port-inspection/rmbg-v777-public-catalog:
  shared-gate-matrix.json, shared-gates/{cpu,cuda,vulkan}/report.json,
  acceptance-update-review.json and acceptance-publication.json.
- Keep both TODOs. This scoped developer-profile source gate does not close
  release/performance qualification, all 204 upstream configurations, SAM2
  video accuracy or the remaining complete new-binary regression. Reuse the
  existing SAM2 runtime and weights for the next diagnostic. Production work
  stays on users/dahailu/v3.9.5; this agent's heavy work stays sequential with
  command-local compute/worker concurrency <= 6 and no system/session changes.


### Continuation v779: preserve existing SAM decoder logits for seed memory

- Native tracker tracing confirms that converting the selected continuous
  mask to binary and rebuilding +/-6 logits changes the memory-mask input
  by up to 19.95053768157959. The existing PVS result now retains the selected
  low-resolution logits and raw presence logit in private task structures;
  instance seeding consumes them directly. The synthetic reconstruction is
  deleted. Public C ABI and image-result scores are unchanged.
- One complete existing-worker CPU diagnostic retains seed IoU
  0.9990051401094346 and changes the next two IoUs from
  0.7315630505914926 / 0.7694547379565908 to
  0.7372448979591837 / 0.7885659967409017. Accuracy remains open.
- The existing SAM C API contract passes all 11 checks after replacing its
  stale null-URL expectation for the already-published SAM-HQ model with the
  exact current immutable URL. Retain the initial failing test receipt.
- Trace evidence also proves duplicate conditioning-frame memory: the next
  two candidate frames use 8200/12300 tokens versus upstream 4100/8200.
  Correct frame-owned prediction reuse next; preserve the existing public
  frame-index/worker protocol and reuse the existing runtime and weights.
- Evidence: sam2-v778-memory-trace/{receipt.json,attribution.json},
  sam2-v779-raw-logits/{source-pins.json,runtime-qt5/identity.json,cpu.json,
  checkpoint.json,contracts.xml,contracts-published-url.xml}. This is partial
  diagnosis, not SAM2 video or complete 204-task acceptance. Keep both TODOs
  and command-local concurrency <= 6; heavy work remains sequential.


### Continuation v780: reuse frame-owned conditioning output

- The existing tracker now returns its stored conditioning-frame prediction
  when the worker replays that frame. It does not encode a second ordinary
  memory or pointer for the same frame. The public frame-index protocol,
  existing worker and model weights are retained; no second engine is added.
- One complete native CPU worker diagnostic reproduces the prompt mask on
  replay (IoU 0.9990051401094346). Subsequent memory token counts now match
  upstream at 4100/8200. The next two mask IoUs improve to
  0.8124022187455554 / 0.8353060046189377; video accuracy remains open.
- The rebuilt AICore and existing C API contract pass all 11 checks. Frozen
  libAICore SHA-256 is
  160f29f3b72037308fe98b18f2132aaa1d1fb138c561692159d816648de30306.
- A separate attribution-only experiment injects the exact pinned original
  normalized inputs. Native next-frame IoUs remain
  0.8040492708480815 / 0.8409421343413783. Existing strict image-profile
  results are worse. This rules out resizing as the sole cause; injected
  inputs are diagnostic evidence only, never production acceptance.
- Evidence: sam2-v780-conditioning-owner/{source-pins.json,contracts.xml,
  runtime-qt5/identity.json,candidate/existing-worker.json,checkpoint.json}
  and sam2-v781-exact-input/receipt.json. Continue tracing memory attention
  and decoder math. Static image, three-backend, dual-Qt, refinement and
  full-video gates remain open. Keep both TODOs and commit production work
  on users/dahailu/v3.9.5; command-local concurrency stays <= 6 with serial
  heavy commands and no system-wide or other-session changes.


### Continuation v786: retain cached SAM2 graph constants

- The cached Hiera position input was overwritten after compute: unchanged
  production tracing measured maximum deltas up to 2.2699460983276367.
  Propagation src_pos, rope_q, rope_k, sparse and dense inputs were also
  overwritten. INPUT controls upload/allocation order, not persistent
  storage. The existing graph owner now marks the once-uploaded position
  and six propagation constants as retained outputs; no second engine,
  worker protocol change, model replacement or runtime flag is introduced.
- The same new repeated-frame mask assertion fails against the frozen v780
  library and passes against the candidate. Both Qt majors pass 11 C API,
  14 plugin contract and four archive checks each, with no skipped GTests.
  Strict plugin boundaries pass. Initial loader-path and disabled Qt6
  plugin-target failures are retained separately from passing reruns.
- A complete existing-worker replay against the pinned original camera
  source runs in two independent processes on each native backend. Minimum
  mask IoU over the three frames is 0.9969470827679783 on CPU and CUDA, and
  0.9967774762550882 on Vulkan. Repeated-process mask arrays match exactly;
  borrowed inputs remain unchanged. These are scoped numerical results,
  not complete video, all-model, performance or 204-config acceptance.
- Evidence: sam2-v786-constant-retention/{source-pins.json,build-contracts.json,
  qt5-baseline-reproduced.log,qt5-contracts.xml,qt6-contracts.xml,
  runtime-qt5/identity.json,three-backends.json}. Candidate libAICore SHA-256:
  7a03ad28dc8b0e2282ada07bbaa300d464e47eb90ad1a7f04cbf72b24a3943c8.
- Continue with saturated-memory video, static-image upstream truth, shared
  three-backend gates, correction/reset and remaining model/UI coverage.
  Keep both TODOs. Production changes belong on users/dahailu/v3.9.5; heavy
  commands stay sequential with command-local workers/threads <= 6 and no
  system-wide controls or changes to other sessions.

### Continuation v798: preserve SAM2 empty-point padding

- The original SAM2 head supplies one empty point when tracking without
  prompts; PromptEncoder adds another padding point. The existing GGML
  propagation graph supplied only one embedding. The task owner now keeps
  both SAM2 embeddings and uploads the existing learned value to each.
- A nine-frame single-factor counterfactual raises minimum mask IoU from
  0.9651253918495298 to 0.9984285994892949. This is diagnostic evidence;
  production builds, full twenty-frame and repeated backend validation
  follow separately. No arithmetic defaults or accuracy thresholds change.
- The prior twenty-frame CPU/CUDA/Vulkan run is repeat-stable but reaches
  only about 0.958 minimum IoU. GELU, BF16 storage, hole filling, exact
  preprocessing and F32 attention do not independently close that gap.
  F32 convolution unfolding makes the first-frame encoder nearly exact,
  but does not resolve the missing empty-point semantics.
- Evidence: sam2-v787-saturated-memory/three-backends.json,
  sam2-v788-source-arithmetic/receipt.json,
  sam2-v790-decoder-selection/receipt.json and
  sam2-v798-empty-prompt-owner/attribution.json. Preserve both TODOs until
  complete video, static, UI, backend and 204-config acceptance is met.

### Continuation v798-v800: verify empty prompts and isolate camera history

- The committed empty-point correction builds on Qt5 and Qt6. Each major
  passes 11 C API, 14 plugin and four archive GTests without skips; strict
  plugin boundaries pass. Frozen native libAICore SHA-256 is
  65e4f5aae5245bce32d2f1627dafa5297427d150fb2a5be5c0ff75b614cd1975.
- Twenty source-camera frames run in two independent processes per native
  backend. Repeat masks are exact and borrowed inputs remain unchanged.
  First-nine minimum IoUs are CPU 0.9984285994892949, CUDA
  0.9982325216025137 and Vulkan 0.9986277873070326. Later frames still reach
  minima 0.9601091748897753 / 0.9603191266008818 / 0.9601091748897753,
  respectively. This is repeat-stable partial evidence, not video acceptance.
- The pinned camera retains seven non-conditioning frame outputs, while the
  existing pointer bank retains up to sixteen total pointers. A metadata-only
  counterfactual leaves the first nine masks byte-exact and brings 19/20
  frames above IoU 0.9975. One frame remains at 0.964719952162647. The
  unmodified source selects between two masks whose predicted IoUs differ
  by only 0.000008881092071533203 on that frame. BF16 memory storage alone
  does not close the remaining gap. Keep the production pointer change
  pending attribution; do not weaken the mask threshold or alter defaults
  based on diagnostic interventions.
- Evidence: sam2-v798-empty-prompt-owner/{build-contracts.json,
  qt5-complete-gtests.log,qt6-complete-gtests.log,source-identity.json,
  runtime-qt5/identity.json,three-backends.json,checkpoint.json},
  sam2-v799-camera-pointer-window/receipt.json and
  sam2-v800-camera-memory-storage/{receipt.json,cpu.json,source/events.json}.
  Both TODOs remain required. All production work stays committed on
  users/dahailu/v3.9.5; local heavy commands remain serial with workers and
  compute threads <= 6, without system-wide or other-session changes.

### Continuation v804: reuse the existing SAM2 camera engine and verify arithmetic

- Production fixes are committed on users/dahailu/v3.9.5 as a717f7ff6 and
  8e8cfebf6. The existing SAM task, Tiny GGUF and public tracker are reused;
  no second SAM2 engine, model conversion or plugin inference path is added.
  The explicit CAMERA profile preserves the original byte resize, exact GELU,
  F32 convolution/attention and BF16 memory rounding. Native and static
  X-AnyLabeling profiles retain their separate contracts. The existing shared
  VideoWorker selects CAMERA for both qSAM3 and qAnyLabeling video consumers.
- The original camera retains seven non-conditioning pointer outputs separately
  from prompt pointers. The existing tracker now bounds unknown-length SAM2
  camera history accordingly; known-length video keeps its longer window.
  F32 convolution alone leaves IoU 0.96529 on the ambiguous decoder frame;
  matching the original GELU closes that selection difference. Diagnostic
  interposers are not part of the production runtime.
- Qt5 and Qt6 build AICore, qSAM3 and the existing contracts. Each major passes
  11 C API, 14 plugin and four archive GTests with no skips; strict plugin
  boundaries pass. Frozen native libAICore SHA-256 is
  c4712053bd6dd70e872ae3781cf427ede8c0d5f008a425ff2d60b3bcd6cf5915.
- Twenty pinned original-camera frames complete twice in independent processes
  on CPU, CUDA and Vulkan, including the worker's conditioning-frame replay.
  Repeated mask arrays match exactly per backend and borrowed inputs remain
  unchanged. Minimum source-mask IoUs are 0.9975384615384615,
  0.9973333333333333 and 0.9973338802296965, respectively. This qualifies only
  the recorded Tiny camera comparison, not all four source video checkpoints,
  complete video workflows, performance or the 204-configuration migration.
- Evidence under build_app/Testing/parity-continuation/model-port-inspection:
  sam2-v801-camera-source-precision/, sam2-v803-camera-f32-convolution/,
  sam2-v805-camera-exact-gelu/ and sam2-v804-camera-pointer-owner/
  {source-pins.json,build-contracts.json,qt5-complete-gtests.log,
  qt6-complete-gtests.log,runtime-qt5/identity.json,three-backends.json}.
  The current 23-scenario common-runner matrix and repeated real-GL checks
  remain pending. Keep both TODOs. Heavy commands stay sequential, with
  workers/compute threads <= 6, without system or other-session changes.


### Continuation v807: protect branch work and acquire original video weights

- RMBG and SAM2 production changes remain reachable on
  users/dahailu/v3.9.5: 97faf3c8, ddb6ab729, a717f7ff6 and 8e8cfebf6.
  The v804 evidence ledger is committed as 4ebea3001. Other sessions' staged
  and unstaged work is preserved; no reset, restore or history rewrite is used.
- A fresh pinned-source inventory still finds 156/204 declared checkpoint
  matches. This is declaration coverage, not complete inference or workflow
  acceptance. Evidence: sam2-v807-slot-storage/current-source-declarations.json.
- Original upstream SAM2 Small, Base+ and Large video checkpoints are acquired
  from their exact configured URLs and hashed in
  sam2-v807-original-video-checkpoints/acquisition.json. Tiny's original
  checkpoint is retained from v735. Existing published Tiny/Base+/Large GGUFs
  are reused; the original Small variant is absent from the current public
  inventory. Weight identity, Small conversion and four-variant source-video
  comparisons remain pending. Publication stays paused.
- The current frozen production runtime is running the retained 23 original
  scenarios serially on Vulkan, CUDA and CPU with unchanged thresholds,
  two process repeats, one warmup, two measured forwards and six threads.
  grounding-v806-current-23/receipt.json is RUNNING, not a complete PASS.
  Repeated dual-Qt real-GL checks are queued after that matrix.
- Static review identifies tracker tensor buffers retained after memory-slot
  eviction. The slot-ownership candidate under sam2-v807-slot-storage is
  unapplied and unverified; its prepared public-ABI lifetime probe must
  reproduce the issue before any production change or acceptance claim.
  Heavy commands remain serial with workers/compute threads <= 6, using
  command-local controls only. Both TODO documents remain required.


### Continuation v808: retain the current matrix failure and reference profile

- The frozen v804 runtime completes all 23 retained Vulkan scenarios with
  two independent processes per scenario: 22 pass and Swin-B bus fails the
  unchanged exact-source gates. Integer boxes, ordered labels and counts
  match, but score error is 0.0012439489364624023, raw box error is
  0.010475873947143555 and active-logit error is 0.11336421966552734.
  CUDA records the same raw differences; its complete matrix and CPU remain
  running or pending. A finished process is not a passing numeric gate.
- The historical source reference used four threads; this matrix uses six.
  The existing proposal Log deliberately emulates source thread partitions,
  whose logical block changes from 4987 to 3325 for 79788 elements. This is
  a plausible source-profile mismatch, not a confirmed attribution. Prepared
  four-thread common-runner retries and independent original-framework
  four/six-thread counterfactuals remain unexecuted behind the serial queue.
  No threshold, historical reference or production arithmetic is changed.
- The existing GroundingDINO offline reference producer now records its
  intra-op threads, inter-op threads and sequential execution mode in new
  reports, so future exact-output comparisons retain this source condition.
  Syntax and static output-field checks pass; new original-model execution
  remains pending. Offline source execution does not add ONNX product
  inference. Evidence: grounding-v806-current-23/{receipt.json,
  vulkan/report.json,cuda/probes/grounding/grounding-swinb-bus/} and
  grounding-v808-reference-thread-profile/static-attribution.json.
- Owned SAM2 files still match both Qt source trees. Existing repeated real-GL
  checks, four-variant original video truth and slot-lifetime reproduction
  remain queued. Both TODOs remain required; 156/204 is declaration coverage
  only. All owned changes stay committed on users/dahailu/v3.9.5, preserving
  other staged work. Heavy commands remain serial with threads/workers <= 6.

### Continuation v809: verify committed owners and serialize prepared acceptance

- A read-only branch audit confirms users/dahailu/v3.9.5 retains 97faf3c8,
  29090c66d, a717f7ff6, 8e8cfebf6 and de3a31b06. Eight tracked RMBG, SAM2
  and reference owner files match the committed branch contents. RMBG graph
  and catalog also match the latest v777 acceptance source pins; its offline
  source probe remains tracked. Other staged and unstaged work is preserved.
  Evidence: grounding-v808-reference-thread-profile/
  current-branch-restoration-review.json.
- The retained 23-scenario matrix remains RUNNING. A prepared local queue waits
  for the matrix owner process to exit before running any heavy command:
  matched-thread original-framework attribution, existing real-GL workspace
  tests three times per Qt major, four original SAM2 camera variants, and an
  unchanged-runtime 160-frame CUDA lifetime baseline with reset/reuse. The
  video probe hashes raw mask pixels for repeat comparison. Queue receipts
  and prepared scripts are not passing runtime evidence; the slot-ownership
  candidate remains unapplied. Evidence: sam2-v807-slot-storage/
  {run_serial_queue.py,serial-queue.json,probe_tracker_lifetime.py}.
- Three exact upstream YOLOv6Face source models (9,712,409 bytes total) are
  acquired with pinned-config URL checks and recorded SHA-256 values. Static
  protobuf inspection finds Small input [1,3,192,320], Medium/Large
  [1,3,320,320], and 16 output channels: box, five landmarks, objectness and
  one class. Existing square-only source conversion and ordinary box heads
  do not establish this contract. This acquisition performs no model
  inference; GGML conversion, five-point output, UI routing and three-backend
  original-framework numeric acceptance remain pending. Evidence:
  yolov6-face-v809-source/{acquisition.json,graph-inspection.json,source-pins.json}.
- Keep both TODOs: 156/204 remains declaration coverage only. Owned changes
  stay committed on users/dahailu/v3.9.5. Heavy commands remain serial with
  compute threads/workers <= 6, build jobs 2 and CTest jobs 1; no system-wide
  controls, other-session changes or model publication are introduced.

### Continuation v811: lower native YOLO channel-attention operators

- Extend the existing YOLO source converter and graph owner with parameterized
  HardSigmoid and the verified Reshape/Transpose/Reshape channel-shuffle
  triplet. Global average pooling now also serves channel-attention branches;
  elementwise multiplication accepts one-sided NCHW broadcasting and rejects
  unsupported two-sided expansion. No task, backend or inference dependency
  is added. Models and declaration coverage are unchanged.
- Extend the existing YOLO convolution whitebox target with an independent
  analytical RGBRGB-to-RRGGBB attention check, both saturation limits, spatial
  broadcast and three canvas builds. Converter AST and changed-file whitespace
  checks pass. Compilation and CPU/CUDA/Vulkan execution are pending behind
  the retained serial matrix and SAM2 acceptance queue; this is not runtime
  acceptance. Evidence: yolov6-face-v809-source/operator-landing.json.
- The three YOLOv6Face model ports still need their prediction heads, the Small
  rectangular input, original coordinate rounding, five-point labels, pinned
  model catalog/manifest consumers and independent source/UI acceptance.
  Keep both TODOs. Owned work is committed on users/dahailu/v3.9.5; other
  staged work is preserved. Heavy commands remain serial and at most six
  compute threads, with build jobs 2 and CTest jobs 1.

### Continuation v812: preserve original five-point source output in the probe

- Extend the existing YOLO offline reference probe to execute the pinned
  YOLOv6Face postprocess and predict_shapes methods. Only Qt point/shape value
  containers are replaced; source preprocessing, NMS, continuous-padding
  unscale, integer rounding, reverse output order, labels and group IDs remain
  original. Small uses its original 192x320 canvas. Five-point comparison adds
  exact ordered integer geometry; the default COCO-17 validation is unchanged.
- Standard-library comparison checks reproduce seven prior COCO-17 outcomes
  and cover five malformed/valid five-point cases. A separate two-prediction
  analytical adapter check verifies rectangular input, source rounding/order,
  all five literal labels, group IDs and empty/filter paths. Its inference
  function is explicitly stubbed; these checks are not model accuracy evidence.
  Evidence: yolov6-face-v809-source/{reference-comparison-contracts.json,
  source-adapter-contracts.json}.
- Prepare original-model truth capture for three pinned source exports, two
  pinned face images and a zero-image negative. Actual framework execution
  remains pending after the existing serial acceptance queue. Native face
  heads, rectangular pose preprocessing, catalog/manifest and UI consumers,
  and three-backend original-model numeric acceptance remain incomplete.
  Both TODOs stay required; owned changes stay on users/dahailu/v3.9.5, other
  staged work stays intact, and heavy commands remain serial with at most six
  compute threads, build jobs 2 and CTest jobs 1.

### Continuation v813: comprehensive current-source audit

- Fresh pinned-source extraction confirms 204 configs and 91 adapter types:
  156 checkpoint-dependency matches, 48 unmatched declarations in 30 types.
  These are declarations, not counts of completed workflows or missing engines.
  The complete filenames, five mismatch categories, source identities and
  prioritized findings are in qAnyLabeling/UPSTREAM_PARITY_AUDIT.md, v813.
- The retained full 23-scenario grounding selection finishes CUDA and Vulkan
  at 22 PASS / 1 FAIL each; Swin-B bus violates the unchanged raw source gates.
  CPU remains running. Tracker buffers outlive bank eviction; its long-run
  baseline is pending. YOLOv6Face head/canvas/UI-label acceptance is incomplete,
  and the public input-size override does not control YOLO preprocessing.
- Existing custom-GGUF management, Florence-2-large-ft and original-export
  RMBG-2.0 have scoped passing evidence; they are not unstarted features.
  The point-cloud map now passes static validation with 247 covered,
  114 adapted, seven excluded and no gap rows. MM-Grounding-DINO import,
  uncached PDF rendering, formula preview and full current-artifact aggregates
  remain open. Historical failures with later scoped passes are distinguished
  from current failures; stale retired RUNNING receipts are not active jobs.
- Evidence: alignment-v813-audit/{declarations.json,evidence-snapshot.json}
  under the established model-port inspection root. This audit starts no heavy
  workload and preserves the existing serial queues. Both TODOs remain needed;
  vendor live-token acceptance remains operator-deferred. Keep the required
  branch, others' staged changes, serial heavy work and command-local <=6 caps.


### Continuation v814-v819: bounded tracker storage and working file import

- Tracker memory and pointer slots now own their tensor contexts and backend
  buffers. Eviction and pending-object expiry release storage; same-frame
  pointer replacement reuses its allocation. The existing SAM2/SAM3 engine,
  weights, memory selection and inference math are reused.
- Matched 160-frame CUDA before/after runs preserve every output mask exactly.
  Steady GPU samples span 224 MiB before and zero after (1654 MiB throughout
  the candidate window). Candidate CPU/CUDA/Vulkan 160-frame lifetime and
  reset/reuse checks pass; independent-source truth applies only to the first
  20 frames, with minimum IoU 0.997538 / 0.997333 / 0.997334 respectively.
  This is bounded-lifetime evidence, not complete video or release performance.
- Public YOLO input width/height now control all letterbox inference paths.
  A 320x192 analytical case covers fixed and stride-reduced padding. Both Qt
  majors pass five focused CTests; analytical YOLO operators pass all seven
  CUDA cases and six CPU/Vulkan cases each, with exactly the named CUDA-only
  case skipped on those two backends.
- MM-Grounding-DINO annotation-file import is enabled through the existing
  folder importer and safe writer. Category thresholds, cancellation, declined
  replacement, malformed input and successful replacement pass three real-GL
  workspace repetitions per Qt major. All six files match the pinned original
  converter/reset/template annotation fields; writer versions are explicitly
  reported (native 4.2.1, upstream 4.3.4).
- Evidence: sam2-v814-slot-owner/lifetime-ab.json, alignment-v816-gates/receipt.json
  (contracts/operators PASS; initial UI failure loaded an old plugin because
  the queue omitted its build target), and alignment-v819-ui-gates/receipt.json
  (both actual plugin builds and all six UI/original comparisons PASS).
- The prior 23-scenario grounding selection finishes at 22 PASS / 1 FAIL on
  every backend. The fixed four-thread reference profile is now experimentally
  confirmed by grounding-v808-reference-thread-profile/receipt.json; it does
  not replace a complete new-artifact 23-scenario rerun. YOLOv6Face native
  heads, model metadata, five-point UI, catalog and numeric acceptance remain
  open. Both TODOs stay required. Keep users/dahailu/v3.9.5, preserve others'
  staged work, and run heavy commands serially with compute threads <=6,
  build jobs 2 and CTest jobs 1. Live vendor-token acceptance stays deferred.


### Continuation v820-v821: original YOLOv6Face exports through the existing engine

- The Small, Medium and Large original exports now convert to the existing
  AICore YOLO pose engine. No production ONNX or TensorRT runtime is added.
  Preserve the original four strides, the Small 320x192 input canvas, five
  two-coordinate landmarks and original max_det=1000. Task metadata owns
  landmark names and the face annotation style; the public typed result
  exposes them to the existing qAnyLabeling worker and custom GGUF importer.
- Match the original float32 rescaling, round-to-even, clipping and output
  order. Preserve all five points, the original `nost_tip` label and source
  grouping order when saving annotations. Standard COCO pose behavior stays
  on its existing path.
- Final F32 acceptance passes 36/36 original-source comparisons across
  CPU/CUDA/Vulkan: three models, two images, a low-confidence case and a
  zero-output image, with one warmup and two measured forwards per row.
  Ordered boxes and landmarks match exactly; maximum score error is
  3.039836883544922e-06. Existing YOLOv8n COCO pose and YOLO11s detection pass
  six additional original-source rows across all three backends.
- Both Qt majors build the affected runtime/plugin/test targets and pass
  three focused CTests each. Eighteen real-GL custom-model imports and saved
  annotation comparisons pass (three models, two Qt majors, three repeats).
  The existing workspace gate also passes three repeats per Qt major.
  Native CUDA and CPU/Vulkan operator gates pass; the latter retains its
  declared CUDA-only operator skip. The strict qAnyLabeling ABI check passes.
- F16 and Q8_0 remain unqualified: the initial 81-row candidate sweep has
  50 passes and 31 failures, including integer geometry differences and
  Q8_0 score errors. Raw failed receipts are retained. The corrected source
  max_det and final acceptance above qualify only the three local F32 files.
- Evidence below the established model-port-inspection root:
  yolov6-face-v820-native/{gate-receipt.json,landing.json};
  yolov6-face-v821-source-limit/{qualification-summary.json,numeric-receipt.json,
  gate-receipt.json,existing-models.json}. The final numeric/UI receipts pin
  libAICore SHA-256 884eeba6cee1185bf2dcd7a900799242fe728990ab1d6a577d7b887ca0722817.
- These files are local-only. Stable publication URLs, task catalog/digests
  and common-manifest consumers remain pending; the 156 declaration matches
  and 48 unmatched upstream configurations are not changed by this scoped
  result. Full current-binary GroundingDINO 23-scenario acceptance, the SAM3
  shared-owner regression and the remaining workflow aggregates stay open.


### Continuation v817/v822: current-binary complete source selection started

- The frozen runtime and probes are rebuilt after v821 acceptance. All 1,796
  compiled-source identities match the copied execution sources; libAICore
  remains 884eeba6cee1185bf2dcd7a900799242fe728990ab1d6a577d7b887ca0722817.
- The common runner is executing the exact 23 retained original-source
  scenarios in Vulkan, CUDA, CPU order, serially. Match the original capture's
  four-thread profile; preserve every threshold, two process repeats, one
  warmup and two measured forwards. This includes the formerly failing
  Swin-B bus row. A RUNNING receipt is not final passing evidence.
- Evidence: grounding-v817-reference-profile-23/{prepared-build/build-contracts.json,
  freeze-source-consistency.json,receipt.json,vulkan.log,cuda.log,cpu.log}.
  Per-backend logs and reports exist only after that backend starts.
- The existing real-model bench_sam3_backend_acceptance is prepared for the
  next serial step in sam3-v822-slot-owner/run_gate.py. It has not run yet;
  its own guard requires the current 23-scenario queue to finish first.
- A separate static consumer audit finds COCO-17 skeleton edges incorrectly
  applied to five-point face results in qYOLO still/live previews. The
  existing helper regression and a three-file owner candidate are prepared
  under yolov6-face-v823-consumers; no display fix or acceptance is claimed.
  The qAnyLabeling source-compatible import/save gate remains scoped PASS.


### Continuation v824-v828: exact remaining sources and published face assets

- Acquired and SHA-256 pinned the original Hyper-YOLO detection and
  segmentation exports and YOLOv8L-WorldV2-CC3M export from the registered
  upstream configurations. Source protobuf inspection establishes distinct
  learned CC3M weights; ordinary World-L weights cannot substitute for them.
- Native candidates extend the existing YOLO converter, graph and operator
  gate. Hyper-YOLO retains the original distance exponent, threshold,
  hyperedge normalization and residual/BN/SiLU sequence. CC3M retains the
  original frozen guides, divisors, biases and classifier vocabulary. Neither
  candidate adds production ONNX inference or a second inference owner.
- These candidates have not been built or numerically qualified. The serial
  gates under hyper-v825-native and world-cc3m-v826-native follow the retained
  grounding/SAM3/qYOLO queue; they must retain every original-source failure.
- Published the three previously qualified YOLOv6Lite Face F32 files at
  Asher-1/YOLOv6Face-GGUF revision
  cf23001e6d98efd3c715dbb11631086a07f10b5e. All 18 reviewed repository files,
  including 9,606,016 model bytes, passed full anonymous SHA-256 readback.
  The model card includes source/conversion identities, GPL-3.0 provenance,
  scoped source/UI evidence and the unqualified F16/Q8_0 and platform limits.
- Evidence: yolov6-face-v827-publication/{publication.json,bundle-review.json}.
  Six candidate edits in existing catalog/digest/contract/GUI-test owners and
  twelve additive common-runner scenarios are prepared under
  yolov6-face-v828-catalog. Both Qt manifest views pass schema/input ownership
  checks; the proposed accuracy gates accept twelve prior CPU truth receipts.
  The demo fixture URL returns the exact pinned original bytes.
- This is declaration validation only: published-catalog builds, a previously
  absent shared cache, two independent processes per scenario on CPU/CUDA/
  Vulkan, and three catalog GUI repetitions per model and Qt major are queued
  after the existing model work. No additional heavy job is running. The
  queue checks predecessor identities, source hashes and the required branch.
- The current declaration audit remains 156/204 until the owning declarations
  actually land. Those counts never establish complete workflow acceptance.
  Both TODO documents remain necessary; the complete current-binary aggregates,
  other unmatched models/compositions and PDF/formula work remain open.

### Continuation v829: bind the existing Florence-2 source snapshot

- The existing native Florence-2 implementation is reused. Bound the exact
  upstream `microsoft/Florence-2-large-ft` model id to revision
  `4a12a2b54b7016a48a22037fbd62da90cd566f2a`, its original checkpoint,
  configuration, generation settings, tokenizer, processor and model modules.
  All eight local SHA-256 values agree with the existing independent CPU
  captures; public pinned Hugging Face metadata verifies their source identity.
- Eight inputs now belong to the shared sample catalog, and all 56 existing
  Florence scenarios declare the entire snapshot alongside their original
  image fixture. Both native and Qt6 manifest views pass input ownership and
  numeric-contract parsing. The existing inventory checker rejects mutable
  revisions, missing or substituted files, invalid digests, ambiguous snapshots,
  unsafe paths and configuration files substituted for checkpoint weights.
- The lightweight inventory suite passes 33/33. Evidence is retained under
  `florence-v829-source-binding/`: `prepared.json`, `static-binding.json`,
  `public-source-verification.json`, `applied.json` and `unit-inventory.json`.
  No production ONNX runtime, inference owner or numeric threshold changes.
- This closes a source-declaration binding gap, not a new model/runtime gate.
  The fresh declaration audit is 157/204, with 47 unmatched declarations;
  every executable consumer remains unverified by declaration matching alone.
  Historical 56-row source results remain scoped to their recorded artifacts.
  Current-binary aggregates, other ports/compositions, PDF and formula workflows
  and the user-deferred vendor-service token acceptance remain open.


### Continuation v830-v831: reuse the published original SAM2 Small model

- Added the previously missing original SAM2 Small F32 file to the existing
  `Asher-1/sam3-gguf` repository at immutable revision
  `d5db0183b167e6e3df1588c5484c534b59de8ef9`. All ten added/updated files
  passed anonymous full-download SHA-256 verification. The model is
  184,212,864 bytes, SHA-256
  `fdec5a28dae221f4915de587039bc6a555897cbb5385e5f9d31fe114beb4d8a9`.
  Existing model/provenance bytes are unchanged. The publication command's
  initial post-commit assertion rejected the service's automatic single LFS
  rule; the separate readback receipt records and checks that exact delta.
- Extended the existing SAM catalog, digest, catalog contract, reference
  packer and public-ABI acceptance probe on `users/dahailu/v3.9.5`. Reuse
  the current AICore tracker and upstream converter; no second SAM engine
  or production ONNX inference is introduced. PVS seed proposal identity is
  associated with the registered tracker id, as in the existing VideoWorker;
  propagation results must preserve the actual source object identity.
- Sixteen tiny lossless-format and invalid-capture checks pass. The proposed
  common scenarios bind all four exact original checkpoints to twenty
  independent CPU camera masks, IoU >= 0.99, exact count/instance identity,
  unchanged borrowed pixels, reset/reseed equivalence and exact hashes across
  two process repeats. These new common scenarios, dual-Qt builds and native
  CPU/CUDA/Vulkan runs are pending in the existing serial queue. The sampler
  is diagnostic (zero warmups, one forward), never performance evidence.
- Evidence: `sam2-v830-small-publication/{publication.json,readback.json}` and
  `sam2-v831-common-video/{landing.json,pack-checks.json,serial-queue.json}`
  under the retained model-port inspection directory. No new compiled or
  model acceptance is claimed by these code/format results.
- Current v817 Vulkan regression has fourteen passing source scenarios and
  nine VRAM skips while another session retains GPU compute allocations.
  The latter remain unverified; CUDA and CPU continue serially with the
  frozen current runtime. Foreign sessions and desktop processes are retained,
  and the VRAM gate is unchanged. This does not close the complete 23-scene
  three-backend regression, the remaining 204 workflows, PDF/formula support,
  or the user-deferred vendor-service acceptance. Both TODO files remain.

- v831 preparation follow-up: four common camera-source scenarios and four
  exact official checkpoint inputs are now appended in both source views.
  Each scenario also consumes the existing pinned `objects-detection-samples`
  archive, including `people-walking.mp4`; no parallel video asset is added.
  Twenty lossless RGB PNGs are shared by the four pinned source captures.
  Shared-parser/inventory checks pass at 161/204 dependency declarations
  (43 unmatched). See `sam2-v831-common-video/{preparation.json,static-binding.json}`.
  This is source/format evidence; current compiled and workflow gates remain
  pending. Shared-GPU occupancy is recorded for numeric runs; their elapsed
  times are diagnostic, with the common VRAM guard unchanged.


### Continuation v832-v833: complete the retained Grounding and SAM-HQ gates

- Prepared a serial Vulkan supplement for the nine v817 VRAM skips. It retains
  the frozen runtime, exact independent references, source identities, original
  sampling profile and unchanged 8192 MiB guard. The fourteen passing Vulkan
  rows and original skipped/failed receipts remain intact. CUDA and CPU finish
  before the supplement; no complete 23-scene backend verdict is claimed yet.
- The original standalone SAM-HQ configurations require B/L floating encoders
  and an H dynamic-quantized encoder. The isolated candidate generalizes the
  existing SAM graph, decoder and offline converter from validated source
  dimensions; it adds no inference engine, public ABI or production ONNX path.
  The legacy L encoder's 444 tensors and decoder's 158 tensors retain exact
  names, shapes, types and bytes. Eleven source-binding format/rejection checks
  and the sixteen-scenario common-runner declaration dry run pass.
- Original exports are downloading one at a time for offline conversion and
  independent original-adapter CPU masks. The serial v833 gate follows SAM2
  video acceptance: three new variants plus legacy L-quant regression, each
  with point, box, mixed and negative prompts, native CPU/CUDA/Vulkan and Qt6
  CPU, two processes per scenario. Builds use two jobs; compute threads stay
  at most six, including two source sessions with three threads each.
- The three candidate source files remain isolated and uncompiled. Source
  changes land on users/dahailu/v3.9.5 only after older source-pinned gates
  release them. Publication, catalog/GUI integration and numerical acceptance
  remain required. Dependency declarations remain 161/204, with 43 unmatched;
  declaration matching does not establish complete workflow acceptance.
- Evidence under the retained model-port inspection root:
  grounding-v832-vulkan-completion/run_gate.py and
  samhq-v833-source/{preparation.json,existing-encoder-mapping.json,
  existing-decoder-mapping.json,reference-binding.json,manifest-format.json,
  serial-queue.json}. Both root TODO files remain necessary.


### Continuation v834: retain negative-only SAM prompts

- Fixed the existing qAnyLabeling Run/download dispatch and worker guards to
  recognize negative points. Explicit negative prompts also take precedence
  over selected detection boxes, as positive points and drawn boxes already do.
- Extended the existing worker probe with a negative-only mode and the existing
  real-plugin Run test with empty-prompt rejection, negative-only inference,
  manual-shape preservation and identical masks with/without a selected box.
  The new CTest uses the existing virtual-display prefix and xcb environment.
- These source changes are on users/dahailu/v3.9.5; the serial v834 gate follows
  the existing SAM-HQ queue. Two-job builds, three GUI processes on each Qt
  major and CPU/CUDA/Vulkan worker runs remain pending. The strict plugin
  boundary audit passes; source checks do not establish runtime acceptance.
- All original SAM-HQ B/L/H inputs are downloaded. Static mapping passes for
  the L floating encoder (345 tensors), H quantized encoder (588 tensors) and
  H floating decoder (158 tensors). The v833 candidate is still isolated;
  inference, publication and catalog/UI integration remain required.
- Retained evidence: sam-negative-v834-ui/{landing.json,preparation.json,
  queued-face-rebase.json,serial-queue.json}; samhq-v833-source/
  {source-downloads.json,vit-l-weight-mapping.json,vit-h-weight-mapping.json}.
  Declaration coverage remains 161/204, with 43 unmatched; both TODOs remain.

### Continuation v835: expose existing detector and RAM composition

- Ordinary detection hid the existing object-description worker. The shared
  detector controls now expose the same catalog-backed RAM selector and tag
  options as YOLO-World, including shared dependency preparation. The existing
  worker remains the inference owner and uses four compute threads for its
  RAM session; no second model catalog, downloader, or inference graph is added.
- The existing real-plugin Run test now accepts a YOLOv5 source-catalog mode
  with the original person/car filter and thresholds. It retains stale-result,
  per-object description, integer geometry, undo/redo, reload, language/filter
  options, and empty-result checks. The existing worker probe covers the same
  ordinary-detector composition without replacing the YOLO-World path.
- The existing YOLO source-reference probe can compare both original component
  checkpoints on every exactly matched half-open integer crop, with complete
  RAM vocabulary/selected-tag checks and a combined output fingerprint. Any
  crop, count, tag, stability, checkpoint pin, or required-metric error fails.
  Twenty tiny synthetic failure-path checks, Python syntax/HELP, and the strict
  plugin boundary audit pass; these checks do not execute a model.
- Original YOLOv5-RAM preprocessing was reproduced failing uint8 in-place
  division on two input sizes. Original YOLO-World-RAM correctly joins a list
  of labels; the earlier character-join suspicion was disproved. The proposed
  joint reference is explicitly component truth, not repaired original-wrapper
  acceptance. Both original source files remain unchanged.
- The six owned source files are retained on users/dahailu/v3.9.5. Exact
  three-way rebases preserve the waiting face-catalog and negative-point tests;
  their assertions and numerical gates are unchanged. Other staged bytes stay
  identical. Native CPU/CUDA/Vulkan model gates, dual-Qt builds and three real
  UI process repeats per Qt major remain pending in the serial queue.
- Evidence: yolo-ram-v835-source/{source-before.json,landing.json,
  original-preprocess-failure.json,world-original-return-contract.json,
  static-checks.json,candidate-identity.json,queue-before/}. Dependency
  declarations remain 161/204 with 43 unmatched until the joint scenarios are
  actually registered. No complete workflow, release, speed or cross-platform
  acceptance is claimed; both TODOs remain.

### Continuation v836: preserve negative-only camera prompts

- Fixed the existing SAM tracker C ABI empty-prompt predicate: a label-zero
  point is valid input, matching both the native PVS owner and the pinned
  upstream camera adapter. No graph, model, public ABI or plugin is added.
- Extended the existing camera capture packer and backend probe to preserve
  point coordinates and labels. Negative-only source cases can represent an
  empty mask; empty/empty IoU is exact equality, while existing box and
  positive-only non-empty checks remain in force. Mask IoU stays >= 0.99,
  with exact identity, input ownership and reset/reseed checks.
- Twenty-eight tiny transport/original-prompt checks and the strict plugin
  boundary audit pass. The additive SAM-HQ producer rebase retains all
  standalone-source binding checks; old queue metadata is preserved.
- The serial v836 gate follows detector/RAM validation. It will capture
  negative, positive and mixed original Tiny camera prompts on three frames,
  build and run contract checks on both Qt majors, then use the common runner
  on CPU/CUDA/Vulkan and Qt6 CPU with two process repeats and two measured
  forwards. These model gates remain unverified; no complete video UI,
  performance, release or complete 204-config claim is made.
- Evidence: sam-negative-v836-tracker/{source-before.json,landing.json,
  static-checks.json,run_gate.py,serial-queue.json}; later receipts must be
  reviewed before closing this item. Both root TODO documents remain required.

### Continuation v837: exact trained car/bus OBB source variants

- Added two pinned offline variants to the existing YOLO converter. These
  original trackers use custom two-class car/bus weights, not the generic
  fifteen-class OBB checkpoint. Every learned parameter and shared bias must
  match the official export by name, shape and value; the fixed DFL projection
  and complete convolution inventory remain mandatory. Existing GGML graph,
  C ABI and runtime owners are reused. Only F32 is proposed for qualification.
- The existing original-source probe accepts the unchanged tracking adapters
  for detector-component comparison and explicitly reports tracking acceptance
  as false. Twenty-seven tiny parameter rejection/preservation checks pass;
  185 existing conversion routes remain unchanged across pending variants.
- Both official release files and their SHA-256 values are retained. The
  original YOLO11 configuration has a broken filename URL; the actual official
  release attachment was resolved without inventing a replacement model.
- The queued isolated local manifest uses the common validator on native CPU,
  CUDA and Vulkan. It requires a positive original input for each model and
  preserves existing per-box geometry, score and repeatability thresholds.
  Conversion, numerical gates, published catalog entries, tracker ID/GMC and
  actual video/UI integration remain unverified. No complete model or tracking
  migration is claimed. Evidence: obb-track-v837-source/{source-downloads.json,
  trained-pins.json,static-checks.json,route-checks.json,landing.json,
  inputs.json,run_gate.py}. Both TODO documents remain required.

### Continuation v838: recover interrupted serial gates honestly

- An existing SAM2 waiting process exited with SIGTERM (143), leaving a
  nonterminal receipt. Its successors incorrectly treated later failed
  wrappers as permission to start while Grounding was still active. Only
  this session's premature successor tree was stopped; unrelated sessions,
  desktop services and the frozen Grounding gate were preserved. Failed Qt5
  builds and partial original captures remain under interrupted-attempts.
  Overlapping samples are not controlled performance evidence.
- Replaced the remaining chained waiters with one queue owner that waits for
  all five retained earlier owners, verifies terminal completion records,
  checks process identities and remaining child groups, and halts on an
  unexplained process loss. Commands remain serial, model threads <= 6,
  build jobs 2 and CTest jobs 1. No machine-wide controls are used.
- Fixed the existing negative-point UI test's JSON filename value: materialize
  the filename with QFileInfo before QJsonValue construction. QStringBuilder
  plus an implicit QJsonValue conversion caused the Qt5 build failure. All
  existing assertions remain intact. This generic test construction issue is
  recorded here; dual-Qt compilation and real UI repeats remain pending.
- The detector/RAM declaration commit completed before its failed build. The
  retry verifies and reuses that exact ancestor commit rather than appending
  duplicate scenarios. A fresh inventory finds 163/204 dependency declarations
  and 41 unmatched; component declarations do not establish complete wrapper
  or model acceptance. Thirteen static recovery checks pass.
- Evidence: serial-recovery-v838/{repair.json,checks.json,anchors.json,
  run_queue.py,queue.json,interrupted-attempts/}; the exact stopped process
  identities are in obb-track-v837-source/serial-recovery-stop.json. The
  six retained gates restart only after all earlier owners finish. Both TODO
  documents remain required; complete migration and regression are unfinished.

### v838 continuation: Grounding CUDA and the consolidated queue

- The frozen new runtime passes all 23 Grounding CUDA accuracy scenarios,
  each with two process repeats against pinned independent source captures.
  The report SHA-256 is
  `25c171cae8ad44f44c4652fe1ec8b0dd2a3741cee9846ceaf97633cb15de3446`;
  serial-recovery-v838/grounding-cuda-23-review.json verifies backend identity
  and unchanged runtime bytes. This developer-profile result is not controlled
  performance or complete release evidence. CPU is running; Vulkan still has
  14 passing rows and nine VRAM-guard skips awaiting the exact supplement.
- The initial five-owner recovery plan above was further consolidated before
  any waiting successor started. One owner now waits only for Grounding's
  terminal receipt, then runs all 11 retained gates sequentially. The first
  gate includes the unchanged Vulkan supplement. Exact stopped, childless
  waiter identities are in serial-recovery-v838/replace-owned-waiters.json;
  anchors.json and run_queue.py describe the active plan. Compilation, model
  runs and CTest remain serial with at most six compute threads.
- Declaration coverage remains 163/204, with 41 unmatched configurations.
  Both TODO documents remain necessary until model, workflow and UI evidence
  closes the remaining gaps.

### v839: original OBB association validation remains open

- Extended the existing qYOLO tracker harness with OBB rows, original tracker
  configuration and exact RGB8 pixels; retained all six existing comparison
  routes and their numeric tolerances. No tracker algorithm or public ABI was
  added, copied or moved. The pinned original source's RGB/BGR grayscale
  difference remains visible to the new comparison.
- Removed only the detector probe's duplicate early empty-reference rejection.
  All 392 existing scenarios retain their explicit result-count checks and
  unchanged numeric bounds; the two custom car/bus models still require an
  aggregate real positive input for each model. Thirty-eight tiny transport,
  malformed-input, field-difference and AST-preservation checks pass.
- Actual tracker/OBB/GMC comparisons and native/Qt6 builds remain pending in
  the same serial queue, after the exact detector gate. Evidence is under
  tracker-v839-original/{checks.json,landing.json,run_gate.py}. Synthetic
  association checks cannot establish model, real-video or UI acceptance.
  Declaration coverage remains 163/204; both TODO documents remain required.

### v841: remote default timeout aligned; dual-Qt acceptance remains queued

- Corrected the cold-start remote timeout from 30 to the pinned upstream
  configuration's 180 seconds. The existing client Settings owns the default;
  both workspace entry paths and the settings dialog reuse it. Explicit saved
  timeouts remain unchanged.
- Extended the existing cold-workspace probe and upstream comparison with the
  actual dialog's default and saved values. Four positive/negative comparison
  controls and syntax checks pass; compilation, mock transport CTest and three
  Xvfb/xcb GUI runs per Qt major remain pending. Evidence is under
  remote-v841-defaults/{checks.json,landing.json,run_gate.py}.
- The single owned queue now contains 13 sequential gates after Grounding CPU,
  including the exact nine-row Vulkan supplement first. Its previous waiter
  was verified childless before replacement; original identities and queue
  bytes are archived in remote-v841-defaults/queue-before. Compute concurrency
  stays at six threads maximum, with build jobs limited to two.
- The live Asher-1/sam3-gguf inventory contains SAM2/2.1 and SAM3 variants,
  but no original SAM ViT-B/L/H GGUF. Exact original ViT-B source files are
  being collected for offline conversion analysis in sam-v840-owner; this is
  not a new SAM2 implementation or model acceptance. Declaration coverage
  remains 163/204 and both TODO documents remain required.

### v842: reject incomplete retained-gate receipts

- Found that a retained gate could exit zero while its receipt still said
  GAPS_RETAINED. The single serial queue now requires the gate's exact
  successful terminal status, a completion timestamp and exit zero. Missing,
  malformed and unfinished receipts remain failures; dependent gates also
  require their predecessor's successful queue result.
- The Vulkan supplement and its SAM3 parent now propagate retained gaps as
  nonzero exits. The parent's successful result additionally requires the
  supplement's complete 69-row scoped accuracy status. All model inputs,
  numerical thresholds, source comparisons and sampling remain unchanged.
- Seventeen tiny checks of the actual verdict statements pass. No native,
  model or GUI run was launched for this review. The sole childless owned
  waiter was replaced to load the correction; it still waits for Grounding
  CPU before the same thirteen sequential gates. Evidence is under
  gate-verdict-v842/{checks.json,queue-registration.json,before/}.
- Original SAM ViT-B floating and quantized encoder/decoder files are now
  downloaded with exact release asset sizes and recorded SHA-256 values in
  sam-v840-owner/source-downloads.json. Static graph inspection confirms that
  the quantized decoder retains dynamic activation quantization and that
  the original decoder selects a mask using prompt-count-dependent scores.
  Reusing SAM-HQ unchanged would not preserve those behaviors. Conversion,
  native graph support, original-framework masks and backend/UI acceptance
  remain open; downloaded ONNX files are offline source inputs only.

### v843: original SAM reference path added to the existing producer

- Extended run_sam2_reference.py with pinned original ViT-B floating and
  dynamic-quantized source pairs. It executes the unchanged sam_onnx.py class
  and reuses the existing CPU capture and authenticated mask packer; no
  additional inference engine or product ONNX path was added. Reference
  thread arguments are limited to one through six.
- Fourteen source-digest and original-branch AST checks pass, including
  unchanged SAM2 video/capture functions and the prior SAM-HQ paths. Twelve
  tiny capture-pack controls pass, preserving exact synthetic mask bytes and
  rejecting altered source/model/image identities, prompts and arrays.
- Eight real original-source captures (two variants, four prompt forms) are
  appended as gate fourteen after all earlier serial checks. Each reference
  session uses three threads; at most one heavy command runs. These captures
  remain pending and cannot establish native GGUF, backend, model catalog,
  full UI or 204-configuration acceptance.
- Root and Qt6 source copies and the pending SAM-HQ producer were rebased
  additively with prior bytes retained. Evidence is under
  sam-v843-source-reference/{checks.json,pack-checks.json,landing.json,
  queue-registration.json,run_gate.py}. Grounding CPU has completed five
  scenarios with both process repeats returning zero and is running the
  sixth; CUDA remains 23/23 and the nine Vulkan resource skips remain queued.

### v844: original SAM F32 shares the existing ViT and decoder owner

- Added original SAM as an appended model-family value in the existing SAM
  C ABI. Its image encoder, prompt embeddings, two-way transformer, model
  state and backend leases reuse the SAM/SAM-HQ owner. Original exports use
  plain upscaling and raw IoU predictions; prompt count including the padding
  point selects one of four masks, matching the exact source export. Image
  resolution stays 1024 and image-only models reject video tracker creation.
- Extended the existing conversion tool for the exact original ViT-B F32
  source pair; no product ONNX runtime, replacement SAM2 engine, private
  shared library or model download table was added. Dynamic-quantized
  original sources are explicitly rejected until their activation semantics
  are implemented and numerically accepted.
- Seventeen small source/mapping controls pass. The original decoder maps
  133 tensors; the existing SAM-HQ decoder's 158 tensors remain byte-exact
  against the retained converter. Synthetic encoder-prefix/normalization
  controls, unchanged existing prompt/state/video function checks and syntax
  checks pass. Full encoder conversion, compilation and inference have not
  yet run; these controls are not model or backend acceptance.
- The queued native gate uses four independently captured original prompts,
  unchanged common-runner accuracy bounds, two process repeats and all three
  local backends plus Qt6 CPU. Real-context checks cover model identity,
  fixed resolution, video rejection and idempotent shutdown. It is gate fifteen
  after original-source captures, with a required successful predecessor.
- Changes are on users/dahailu/v3.9.5 and mirrored into the existing Qt6 source
  tree. Prior source bytes and pending identity records are retained in
  sam-v844-native/{before,queue-before,checks.json,landing.json,run_gate.py}.
  Grounding CPU's sixth scenario has its first successful process result;
  its second repeat remains active. No extra heavy task was launched.
  Declaration coverage remains 163/204; native source support does not yet
  establish catalog, complete UI/workflow or full migration acceptance.

### v846: original SAM dynamic quantization stays in the existing owner

- Extended the existing original ViT-B converter for its exact upstream
  quantized encoder/decoder pair. The decoder preserves 48 centered integer
  projections and source scales, the source dense positional table, and the
  whole-prompt coordinate quantization range including the padding point.
  The inactive mask-input branch is omitted because this public prompt path
  supplies no mask input. No product ONNX runtime or second SAM engine was
  introduced; MobileSAM and the remaining source variants stay open.
- The existing SAM attention, MLP and prompt owner selects source quantization
  from registered model tensors. Decoder callbacks use the leased CPU
  backend while the existing scheduler routes supported operations to the
  requested backend. Every exit releases the graph's actual allocator.
  Shared quantization formulas were factored for array and graph consumers;
  the existing floating and SAM2 paths retain their projection formulas.
- Sixty-three small source/mapping controls pass: the original floating
  decoder and existing SAM-HQ decoder retain their tensor names and bytes;
  quantized kernels, scales, positional table layout and exact source pairs
  are checked. All 47 quantized decoder linear kernels have worst-case
  centered-u8 dot bounds below 2^24, so integer sums fit exact F32 values.
  This bound does not establish encoder, scaling or end-to-end accuracy.
- Gate sixteen is prepared after the floating original-SAM gate. Four prompt
  forms each compare separately against the exact quantized source and its
  independent floating source, with unchanged accuracy thresholds, two
  process repeats, CPU/CUDA/Vulkan and Qt6 CPU. Full conversion, compilation
  and all real numerical gates remain pending; source parity cannot replace
  the independent floating accuracy rows or complete UI acceptance.
- Source changes remain on users/dahailu/v3.9.5, with the Qt6 mirror and pending
  SAM-HQ source pins rebased after retaining prior bytes. Evidence is under
  sam-v846-quantized-owner/{before,queue-before,checks.json,
  integer-bound-audit.json,landing.json,run_gate.py}. The serial queue still
  waits for the active Grounding owner; no additional heavy command ran.
- The separate v845 source fetch uses one network worker and no inference
  sessions for the remaining four original-SAM configurations (eight files,
  2,302,323,174 bytes planned). Its receipt distinguishes received bytes from
  pending files and pins source configurations, release metadata and digests.
  Downloading source assets does not raise declaration or acceptance coverage.


### Continued exact SAM source alignment (v847/v848)

- Added exact source-pair bindings for the original ViT-L and ViT-H
  dynamic-quantized exports in the existing converter and reference producer.
  The existing 24/32-layer encoder owner already derives these dimensions;
  no new inference engine or projection formula is introduced. MobileSAM
  has its exact TinyViT encoder and original H-decoder reference binding;
  it remains excluded from the ordinary ViT converter and native acceptance.
- Twenty-eight one-thread source/header and small decoder controls pass.
  Source sizes and SHA-256 values, 99/131 encoder projection counts, decoder
  integer values, source scales and F32 integer-dot bounds are checked.
  Existing conversion and reference function ASTs are unchanged. These checks
  do not establish full encoder conversion or end-to-end numerical parity.
- Prepared twelve new original-adapter source captures and eight native
  ViT-L/H prompt scenarios for CPU/CUDA/Vulkan and Qt6 CPU, with two process
  repeats and unchanged donor accuracy bounds. Reference execution, full
  conversion, dual-Qt builds, all model gates, publication and UI remain open.
  Independent floating-H truth is not part of this scoped gate.
- Source changes remain on users/dahailu/v3.9.5. Evidence is retained under
  sam-v847-source-variants/{before,queue-before,source-inputs.json,checks.json,
  landing.json,run_gate.py} and sam-v848-large-native/{landing.json,run_gate.py}.
  Pending SAM-HQ/source pins and the Qt6 source mirror are rebased after
  preserving prior bytes. All heavy work waits in the existing serial queue;
  these additions do not increase completed declaration/acceptance coverage.

### MobileSAM encoder reuse prepared (v849)

- MobileSAM now has a private TinyViT encoder branch in the existing original
  SAM owner. It reuses the same prompt encoder, two-way mask decoder,
  preprocessing/postprocessing, backend leases and context lifecycle. The
  exact upstream TinyViT encoder is paired with its configured original
  floating H decoder; no public ABI or product ONNX runtime is added.
- One hundred thirty one-thread offline controls pass for 190 encoder
  tensors: all 29 convolutions, 40 projections, ten attention biases,
  normalization constants, head layouts and native tensor shapes match the
  source. Existing ordinary ViT and decoder conversion branches retain their
  ASTs; existing floating and quantized H decoder tensor bytes are unchanged.
  These controls do not establish model accuracy or successful compilation.
- Prepared four original-adapter prompt scenarios, two independent process
  repeats, CPU/CUDA/Vulkan and Qt6 CPU, unchanged source accuracy bounds and
  strict context/resolution/video checks. Full conversion, dual-Qt builds,
  numerical gates, publication/catalog and UI/workflow acceptance remain open.
  This work does not increase the completed 204-configuration count.
- Changes stay on users/dahailu/v3.9.5. Evidence is under
  mobile-sam-v849-owner/{before,queue-before,checks.json,landing.json,
  rebase.json,run_gate.py}. Pending source pins and the Qt6 mirror were
  updated after retaining previous bytes. Heavy work remains serial behind
  the active Grounding regression with at most six compute threads.

### Independent ViT-L truth and full fresh aggregate prepared (v851/v852)

- Exact floating ViT-L source bytes are now acquired and SHA-256 pinned in
  the existing original-SAM converter and reference producer. No inference
  arithmetic, public ABI or product ONNX runtime is added. Thirty-two small
  source-binding/AST/scenario controls pass; they do not establish model
  accuracy, complete conversion or successful compilation.
- The retained source gate expands to sixteen prompt captures. The native
  large-SAM gate now includes twelve direct floating/quantized source rows
  and four quantized ViT-L comparisons against independent floating truth.
  Count, label, mask IoU and score limits are unchanged. Independent floating-H
  truth, publication/catalog and complete UI acceptance remain outstanding.
- The current generated qAnyLabeling catalog registers 142 tests, including
  all 96 run-path tests. Gate v851 builds the generated target closure and
  validates the resulting catalog after any CMake regeneration, executes all
  registrations on Qt5 and Qt6, repeats configured graphics checks three
  times, then checks all 23 retained Grounding scenarios on CPU/CUDA/Vulkan
  using fresh binaries and two process repeats. Skips, missing rows, failures
  and source differences retain gaps. This aggregate has not run yet.
- The sole childless waiting queue now contains twenty serial gates behind
  the active Grounding owner. Heavy commands remain sequential, with at most
  six compute threads, two build jobs and one CTest worker. No system,
  service, affinity, desktop or foreign-agent changes were made.
- Four exact upstream YOLOv5 CSL OBB source assets are acquired under v850.
  Their 180 angle bins and source rotated-NMS behavior still require native
  implementation and numeric acceptance; ordinary OBB support is not proof.
  No declaration/acceptance completion count is increased by this work.
- Evidence: sam-v852-independent-large/{before,queue-before,checks.json,
  rebase.json}, aggregate-v851-current/{run_gate.py,controls.json,
  queue-registration.json}, yolov5-obb-v850-source/source-downloads.json.
  Source changes remain on users/dahailu/v3.9.5. Both TODO documents remain
  because complete 204-configuration migration and acceptance are unfinished.


### Exact YOLOv5 CSL OBB owner prepared (v853)

- Four original configured exports (DOTA v1.0/v1.5/v2.0 and DroneVehicle)
  now have pinned offline import routes into the existing YOLO GGML graph.
  Production inference remains GGML. Only F32 is selected for this first
  independent qualification; no converted file is yet a published catalog row.
- The existing postprocess owner decodes the 180 angle bins, retains the
  source adapter's class-agnostic greedy rotated suppression, score-as-angle
  quirk, strict confidence comparison, stable ties, reverse output order,
  fixed canvas and unrounded polygon scaling. The additive public polygon
  accessor preserves ordered vertices and the first-edge direction through
  the existing qAnyLabeling worker. Ordinary OBB vertices retain their prior
  order and precision; no parallel inference engine or plugin model table.
- Tiny synthetic original-method controls: 52 PASS. Pending gate/source-order
  and actual scenario-builder controls: 49 PASS, including a C11 public-header
  check. These controls do not establish native or real-model correctness.
- The v853 serial gate covers 20 configured/alternate-IoU/image scenarios on
  native CPU/CUDA/Vulkan and Qt6 CPU, two process repeats with unchanged
  per-box numeric bounds, exact class/order, ordered vertices and full
  direction. Each model/backend needs a positive original-source capture.
  Both Qt worker exports require two stable forwards matching positive
  original captures at the existing worker default IoU. Native builds,
  model comparisons and worker exports are still pending; full GUI,
  download/import, publication and complete 204-config acceptance remain open.
- The original v817 23-scenario Grounding source gate has now finished:
  CPU 23/23 PASS and CUDA 23/23 PASS. Vulkan retains 14 PASS plus nine
  memory-related skips; the exact supplement and fresh aggregate remain
  required. The vendor-token remote service stays explicitly user-deferred.
- Pending candidates and their executable source pins were rebased with
  archived preimages. Foreign staged changes remain byte-identical.
- Evidence (under build_app/Testing/parity-continuation/model-port-inspection):
  yolov5-obb-v853-native/{source-semantics.json,orchestration-controls.json,
  landing.json,queue-rebase-pass3.json,run_gate.py},
  yolov5-obb-v850-source/source-downloads.json,
  grounding-v817-reference-profile-23/{receipt.json,cpu/report.json,
  cuda/report.json,vulkan/report.json}.

### Qt5 inference-test build failure and strict recovery (v855)

- All four exact CSL source exports converted successfully through the
  existing YOLO owner. The native gate then failed while compiling the
  existing qAnyLabeling test: Qt5 rejects direct brace-list assignment to
  `QStringList`. Explicit value construction fixes the owner expression.
  Minimal one-thread probes reproduce the original Qt5/Qt6 difference and
  pass the replacement on both majors. Full native acceptance is pending.
- The original failed receipt is retained. A strict CSL rerun is required
  before the fresh v851 aggregate; it must still pass all source/backend
  rows and eight real worker comparisons. No threshold or assertion changed.
  The active Grounding Vulkan supplement continues before further builds.
- Exact EdgeSAM source headers confirm a distinct RepViT encoder and
  stability-based mask selection. EfficientViT and MedSAM2D source acquisition
  and topology inspection are in progress; these are not completed ports.
- Evidence: qt5-list-v855-fix/{landing.json,syntax-receipt.json,
  recovery-registration.json}, yolov5-obb-v853-native/{receipt.json,
  resume_gate.py}, sam-cnn-v854-source/source-downloads.json.
  All source changes remain on users/dahailu/v3.9.5. Both TODO documents
  remain until complete 204-configuration migration and acceptance pass.

### EdgeSAM shared-owner candidate and exact source controls (v856)

- The existing SAM owner has a prepared RepViT-m1 encoder candidate, with
  the shared prompt encoder, two-way mask decoder, context and backend lease.
  Exact source behavior requires longest-side resize, no extra dummy point,
  stability-based selection across four masks and original-size restoration.
  No runtime ONNX engine, public task clone or plugin model table is added.
- Offline controls: 287 exact tensor/original-method checks and 37 tiny
  reference-producer/packer checks pass. Two new graph helpers also pass a
  one-compiler syntax check against the installed GGML header. These are
  preparation evidence, not full compilation or real-model numeric evidence.
- The existing serial aggregate now schedules this candidate after the
  retained original-SAM/MobileSAM gates, then the strict CSL recovery and
  fresh aggregate. Candidate source pins must match before a path-scoped
  commit on users/dahailu/v3.9.5; foreign staged changes must remain intact.
  Six independent real-source prompt/image scenarios, native CPU/CUDA/Vulkan,
  Qt6 CPU, two process repeats and both-major context/build gates are pending.
  Numeric donor bounds are unchanged. A failed prerequisite remains a gap
  while independent aggregate checks continue where their builds succeed.
- EdgeSAM is not yet catalog-qualified or published. CLIP-EdgeSAM,
  EfficientViT and MedSAM2D remain distinct unfinished model work. The complete
  204-configuration migration and all acceptance requirements are still open.
- Evidence: edge-sam-v856-owner/{base-identity.json,landing.json,checks.json,
  producer-checks.json,graph-header-checks.json,preparation-checks.json,
  run_gate.py,queue-registration.json}. Active source/model artifacts must be
  retained until their gates finish. Grounding Vulkan supplementation continues.

### Grounding Vulkan completion and MedSAM2D shared-owner candidate (v858)

- The exact v832 Vulkan supplement passed all nine previously skipped rows.
  Combined with the unchanged frozen v817 runtime and retained reference
  profile, CPU, CUDA and Vulkan each pass all 23 Grounding scenarios (69
  backend/scenario rows). This closes that frozen numeric matrix only;
  the fresh-binary aggregate, publication and complete workflow acceptance
  remain separate. The vendor-token live service stays user-deferred.
- All eight exact EdgeSAM, EfficientViT L0/L1 and MedSAM2D source assets are
  acquired with recorded sizes and SHA-256. Acquisition does not qualify
  any model or configuration as migrated.
- A MedSAM2D candidate extends the existing SAM ViT/session/prompt/decoder
  owner with its native 256-pixel grid and twelve channel/spatial adapters.
  No product ONNX runtime or parallel task is introduced. The unchanged
  original adapter normalizes in F64 before linear resize, scales each
  prompt axis directly, supplies no dummy point and restores masks through
  two distinct resizes. Encoder and adapter norms retain epsilon=1e-6.
- Preparation evidence: 10 preprocessing sizes match the original adapter
  element-for-element; 60 mapped-source parameter controls and 45 tiny
  producer/packer controls pass. Three eight-channel synthetic GGML CPU
  adapter cases pass with maximum absolute error below 5e-7. These are
  scoped controls with zero real model sessions, not full model acceptance.
- The delayed MedSAM2D gate is registered after EdgeSAM and before CSL
  recovery and the fresh aggregate in the same sequential heavy queue.
  It requires source-pinned path-scoped landing on users/dahailu/v3.9.5,
  both Qt builds/context contracts, six independent source image/prompt
  scenarios, native CPU/CUDA/Vulkan and Qt6 CPU, two process repeats and
  unchanged donor accuracy bounds. Real conversion, native comparisons,
  catalog/publication and UI acceptance have not run. The 204-config
  completion claim and both TODO removals remain blocked by open work.
- Evidence under build_app/Testing/parity-continuation/model-port-inspection:
  grounding-v832-vulkan-completion/{receipt.json,vulkan/report.json},
  sam-cnn-v854-source/source-downloads.json,
  med-sam-v858-owner/{base-identity.json,landing.json,mapping-checks.json,
  preprocess-checks.json,producer-checks.json,adapter-checks.json,
  preparation-checks.json,run_gate.py,queue-registration.json}.

### EfficientViT source candidate and stale-object recovery (v859-v860)

- Exact EfficientViT L0/L1 exports now have delayed candidates in the existing
  SAM owner. Their traced encoder resizes RGB bytes to 512x384, normalizes and
  pads 128 bottom rows; their prompt decoder separately uses a 1024-pixel
  longest-side canvas. Neither the upstream master recipe nor another SAM
  variant substitutes for those pinned source graphs.
- Lightweight controls pass: 193 mapped-parameter/topology checks, 89 original
  adapter/producer checks, 8 synthetic grouped-projection/linear-attention
  comparisons (maximum error 3.576279e-7), and 47 gate-preparation checks.
  The non-learned source preprocessing prefix matches every element at ten
  input sizes, including single-row/column inputs. A separate FMA-enabled
  caller exposed rounding drift; the interpolation now belongs to the existing
  unfused image-resampling translation unit. These are candidate controls,
  not learned-model or native backend acceptance.
- The two-model, twelve-scenario source gate is registered after MedSAM2D and
  before CSL recovery in the existing serial aggregate parent. It requires
  CPU/CUDA/Vulkan plus Qt6 CPU, two independent process repeats, unchanged
  donor numeric bounds, model-context contracts, and both Qt-major builds.
  Source landing, conversion and real-model execution have not started.
- The YOLOv6-face consumer gate retained a real failed pixel assertion after
  source copies preserved timestamps older than baseline objects. v860 now
  requires fresh source mtimes, both Qt rebuilds and three helper repetitions
  before recovery; the initial failure remains archived. Dependent Hyper,
  YOLO-World and face-catalog gates remain pending that recovery.
- Evidence: efficient-sam-v859-owner/{landing.json,mapping-checks.json,
  producer-checks.json,attention-checks.json,preprocess-checks.json,
  preparation-checks.json,queue-registration.json,run_gate.py},
  landing-v860-recovery/{source-copy-audit.json,registration.json,run_gate.py}.
  All paths are under the retained model-port-inspection evidence directory.
  Declaration coverage remains 163/204. Complete UI/workflow, catalog and
  publication qualification, fresh aggregate regression and the remaining
  configurations are still required; both TODO documents remain open.

### ResNet50 source component continuation (v861/v862)

- The exact configured official ResNet50 export is pinned locally at
  102,155,795 bytes, SHA-256
  `0892020811f9ff566426b4a3e1e77b83619147e6cdaedfdf8d9fd064474e17d0`.
  An initial GitHub metadata API rejection is retained; two existing official
  release inventories agree on the asset identity and size. This is source
  acquisition, not inference acceptance.
- Delayed candidates extend the existing YOLO classifier, converter and
  original-source probe. All 108 learned parameters map unchanged to existing
  operators. Controls pass 223 parameter/topology checks, 100 exact original
  preprocessing comparisons and 44 deterministic producer checks. Preprocessing
  directly resizes the complete crop to 224x224 and normalizes in double
  precision before storing float32; it does not use the other classifiers'
  center-crop profile.
- The strict real F32 conversion and original-source component gate is
  registered after CSL recovery and before the fresh aggregate snapshot in
  the sole serial queue. CPU/CUDA/Vulkan and Qt6 CPU each require three
  scenarios and two independent process attempts with unchanged donor numeric
  checks. Source landing, real conversion and learned-model execution remain
  pending. Build jobs remain two, inference threads at most six, one heavy
  command at a time.
- Evidence: resnet-v861-source/{source-download.json,
  source-download-attempt-1.json,graph.json}; resnet-v862-owner/{landing.json,
  mapping-checks.json,preprocess-checks.json,producer-checks.json,
  queue-registration.json,run_gate.py}, under model-port-inspection.
  The complete YOLOv5 detection/crop/ResNet labeling workflow, its run-only UI,
  catalog/publication and native platform gates remain open. Declaration
  coverage remains 163/204; both TODO documents must be retained.

### Serial recovery and complete ResNet worker continuation (v863/v864)

- SAM2's retained four-variant video gate now reports
  SCOPED_GATES_PASS on CPU/CUDA/Vulkan and Qt6 CPU, with two independent
  process attempts. Its receipt is sam2-v831-common-video/receipt.json,
  SHA-256 c474a3e1fc3cdb05f1ce75cc217e2f4756beeaf8b863695f3489f3b2917b3d1f.
  This is scoped original-video evidence, not full SAM UI or 204-task closure.
- The stale qYOLO objects were rebuilt from exact fresh source copies. Both
  Qt-major builds and three helper repetitions per major pass; the owner fix
  is preserved in commit 72321cd65. v860 subsequently stopped at Hyper-YOLO
  conversion and retains FAIL. Its successful consumer checks do not turn
  that interrupted dependent recovery into a full pass.
- Hyper-YOLO conversion exposed an omitted standalone linear Add bias in
  the parameter inventory. Delayed converter candidates now account for
  those biases in both original and selected inventories, retaining strict
  equality. 892 graph-only controls reproduce both original failures and
  verify exact source values/digests across 208 detection and 234 segmentation
  parameters. The ResNet mapping controls still pass all 223 checks after
  this additive inventory correction. No learned sessions ran in these controls.
- The negative-point UI test requested a catalog display name while the
  existing UI groups weights by file stem. Its delayed one-line correction
  selects sam2.1_hiera_tiny and retains every prompt, annotation and repeat
  assertion. v864 is registered before original SAM reference captures in
  the same serial queue. It archives the failed attempts and requires fresh
  Hyper/CC3M/face-catalog/SAM-HQ/negative-point gates; v860's historical failure
  is preserved. Fresh native and dual-Qt acceptance remain pending.
- The delayed ResNet workflow extends the existing detected-object crop
  owner and existing public YOLO classifier API. The original full prediction
  method supplies the independent oracle. Thirteen synthetic controls cover
  ordered integer boxes, half-open crops, source labels and empty-result
  replacement. The queued worker gate requires exact source geometry/labels
  on bus, portrait and zero inputs, repeated native CPU/CUDA/Vulkan and Qt6
  CPU processes, and both Qt builds. Two reference sessions receive three
  threads each. Actual conversion/inference, run-only UI, catalog/publication,
  full native platforms and complete 204-task acceptance remain open.
- Evidence under model-port-inspection: resnet-v863-workflow/{landing.json,
  producer-checks.json,capture_source.py,run_gate.py,queue-registration.json};
  landing-v864-recovery/{preparation.json,mapping-checks.json,ui-selection.json,
  run_gate.py,queue-registration.json}. Both TODO documents remain required.

### Qualified Hyper/CC3M owners and retained acceptance gaps (v865-v871)

- Hyper-YOLO now passes its original-source gate: 24 scenarios across two
  models, four inputs and CPU/CUDA/Vulkan, plus both Qt-major builds and
  contracts. Commit 171bb7ea7 preserves complete source-parameter accounting
  and the existing strict-F32 Vulkan operand policy. Its scoped receipt is
  hyper-v825-native/receipt.json (SHA-256
  311b5ba0ce790876d71fd6bc1de0b10ce31533ce774397aedb34838831abfae3).
- CC3M now passes twelve original-source scenarios across CPU/CUDA/Vulkan
  and six regular World-L regression scenarios. Commit f23d00b7a accepts the
  original inferred reshape dimension and preserves strict-F32 guide dot
  products on Vulkan. Both Qt builds and operator controls pass; original
  numeric bounds are unchanged. world-cc3m-v826-native/receipt.json has SHA-256
  ac6031a2902ed6c1448c66377e1bc7242c3d2431c938c62f709fee395cdb0679.
- RAM's original description field may be an empty string. Commit 97da4307c
  corrects the worker test to require a string while preserving ordered
  geometry, labels, replacement and repeat assertions. Twelve original-method
  controls pass; the complete component/worker rerun remains pending.
- Face catalog recovery exposed incomplete URL/task assertions for the
  three published five-landmark models, followed by a QStringBuilder test
  compilation error. v871 retains both failures and reruns the unchanged
  cold-cache, numerical and dual-Qt UI gates after materializing each URL
  branch as QString. No fresh face-catalog completion is claimed yet.
- SAM single-point camera captures still fail the original 0.99 mask-IoU
  requirement; the mixed-point capture passes its tested Vulkan case. The
  automatic multimask selection and matching object token need diagnosis.
  The two-class OBB exports also retain original-source numerical failures.
  Neither failure is a backend-parity pass or an accepted limitation.
- Evidence above is under build_app/Testing/parity-continuation/
  model-port-inspection. Fresh aggregate regression, remaining source models,
  real UI workflows and native platform acceptance are still required.
  Historical 163/204 declaration coverage is not a fresh completion count.
  Keep both TODO documents until the complete acceptance surface passes.
- Fresh v873 extraction supersedes the historical declaration count:
  166/204 configurations have complete dependency declarations; 38 remain
  unmatched across 25 adapter types. This is structural coverage only.
  upstream-v873-current/receipt.json pins the current manifest and source
  files. The v872 frozen-runtime diagnostic reproduces positive-point IoU
  0.465096999 for the default mask and 0.999830422 for the highest-scored
  multimask candidate. Original negative-point truth is empty, while current
  candidates retain foreground pixels; the original camera implementation
  explicitly clears masks when the object-presence logit is nonpositive.
  Product correction and complete three-frame/backend regression are pending.

### Qualified face catalog and source-topology diagnosis (v874-v878)

- Commits 737fa6224 and 2afb24d83 qualify the three published YOLOv6Face
  entries and preserve their exact byte counts and SHA-256 values through
  the existing shared asset catalog. The unchanged cold-cache preparation,
  twelve original-source scenarios per CPU/CUDA/Vulkan backend with two
  process repeats, and three actual catalog-UI repetitions per Qt major pass.
  yolov6-face-v828-catalog/receipt.json has SHA-256
  d4eea55436978c13ade694244af8a53c05fb501be100636dbde745309ffadf0b.
- SAM-HQ's B/L floating and H dynamic-quantized original exports have twelve
  independent reference captures. Both Qt builds and C API contracts pass;
  repeated numerical acceptance is running and remains unqualified until
  every selected scenario finishes. The camera point fix is prepared in the
  existing SAM owner; its original 0.99 per-frame IoU gate remains unchanged.
- The v877 static comparison isolates a missing SPPF.cv1 SiLU in both exact
  car/bus OBB conversions. The new topology constructor emits no activation,
  whereas each original ONNX has Conv/Sigmoid/Mul edges. All mapped
  convolution inputs, strides, pads, dilations and groups match. The v878
  candidate restores source activation at the existing parameter mapper;
  controls on 96 and 72 real convolution groups change exactly one activation
  per model and preserve every parameter. This is conversion diagnosis only;
  the candidate is not yet landed or inference-qualified.
- Retain RAM, tracker/remote workflow recovery, remaining source families,
  fresh aggregate regression, actual UI and native platform gaps. Structural
  coverage remains 166/204 dependency declarations, with 38 unmatched rows.
  Neither TODO document is complete or eligible for deletion.
