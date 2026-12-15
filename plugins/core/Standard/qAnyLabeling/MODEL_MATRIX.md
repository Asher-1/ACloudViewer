# qAnyLabeling AICore model matrix

The current 204-configuration acceptance index and workflow backlog are in
the [current open-scope audit](UPSTREAM_PARITY_AUDIT.md#current-open-scope-index--2026-12-10).
There are 185 configurations with declared checkpoint matches, 187 with
verified source-role bindings and seventeen with unbound roles; these are
binding counts, not completed parity counts. The dated continuations below
retain their original candidate and execution scope.

Literal `TODO.md`, `TODOS.md` and `TODOS2.md` references in dated history are
retired-ledger names kept for provenance; those files are no longer present.
Use the linked current audit index and acceptance evidence for live status.

### YOLO11s OBB checkpoint identity — 2026-12-10

The frozen tracker config misspells the release URL filename. Its English and
Chinese model-zoo entries at the same upstream revision list the canonical
`yolov11s_obb_car_bus.onnx` attachment. The shared AICore asset catalog pins
those bytes and the local source-F32 conversion; two independent CPU
comparisons against the frozen ONNX adapter pass on the bus fixture. The
source-role binding and this one detector scenario are verified. Full
detector-plus-BoT-SORT video parity, additional thresholds and inputs,
CUDA/Vulkan, quantization, Qt workflows and host delivery remain open. The
serial state-C-API and three-repeat Qt5 workflow gate is queued because the
previous CTest body passed while `paseo-heavy` returned 125 for an uncollected
Xvfb process; that run is incomplete.

### OpenVision current owner reconciliation — 2026-12-10

`open_vision-r20241010` has a native owner now. The public AICore grounding
catalog binds the upstream FSC147 detector role to
`openvision-countgd-f32.gguf`, the `openvision` pipeline binds the SAM2.1
segmenter role to `sam2.1_hiera_large_f16.gguf`, and qAnyLabeling exposes the
same source controls through its picker, worker and batch command. The source
checkpoint reference is retained in the AICore sample-asset manifest. This
reconciles the stale “confirmed-missing local family” wording; the matrix
entry remains unqualified until original-checkpoint numeric comparison,
backend/quantization coverage and full UI/lifecycle evidence are complete.

### YOLOv5-MobileSAM canvas parity — 2026-12-10

The frozen YOLOv5-MobileSAM preset uses a `682x1024` SAM canvas, while the
standalone original-SAM adapter uses `684x1024`. The shared SAM owner now
accepts this original-SAM-only height as an option; its default remains 684.
Independent ONNX references for point, box, mixed and negative prompts pass
for both canvases on CPU, CUDA and Vulkan: 48 candidate process attempts, all
with minimum mask IoU 1.0, maximum mask-score error `1.02e-6`, and zero box
error. The existing GUI composition preserves the five expected YOLOv5
detections and polygon controls, and passes three repetitions on each actual
Qt5/Qt6 host. This closes the selected MobileSAM geometry and workflow cases;
other SAM variants, images, quantizations, services, and full 204-row parity
remain open. Evidence: `/tmp/opencode/qany-mobile-geometry-20261210/`.

The four 682 prompt rows are also re-run from the checked-in validation
manifest on CPU, CUDA and Vulkan (12/12 rows, two inferences per row). Each
report matches manifest SHA-256
`7cf394c7ecf28808ae084d8239749e829e68319cddb9d538dfe941f07abbfa8e` and the
candidate runtime identity. These remain SAM geometry component rows; the
YOLO detector is not part of their numeric comparison.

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
- The landed runner passes **186/186** checks and strict plugin boundaries pass.
  RAM/RAM++ source inspection compares original checkpoints with the existing
  GGUF/AICore owner before any implementation change. Cleanup remains
  **128.739 GiB** reclaimed, about **148 GiB** available. Evidence under
  `build_app/Testing/parity-continuation/model-port-inspection/`:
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
  backends and aggregate/UI acceptance remain open. Evidence:
  `regression-v654-yolox/source-change-rebuild.json`,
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
  preserving its results and runtime. The latest complete UI matrix still requires
  three rounds on each Qt major. Full 204-config migration remains open. Cleanup
  remains **128.739 GiB** reclaimed. Evidence: `yolov5-cls-v659-inspection/`,
  `sam2-v661-tiny-native/`, `gpu-v655-patched/grounding-split-review.json`, and
  `retirement-v658/`.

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
- Complete 204-config qualification and the previously recorded accuracy failures
  remain open. Cleanup remains **128.739 GiB** reclaimed. Evidence is under the
  existing model-port inspection root; queued gates are not reported as passes.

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
  includes grounding, RMBG, LingBot, MultiViewRecon, WeVisOne and any YOLO graph
  that requests align-corners. Patch replay alone is not backend acceptance.
- v634 rebuilds and freezes current owners for **89 UI/catalog/contract cases
  per Qt major, repeated three times**; the complete **38-row depth** matrix
  and formal YOLOv7 source matrix follow. Superseded v609 waiters are retained
  as explicitly retired receipts, without starting their stale builds.
- v633 runner checks pass **186/186** and the repository-wide strict plugin
  boundary gate passes. v635 counts **135/204 exact checkpoint declarations**,
  still PARTIAL; declarations do not mean complete source/workflow acceptance.
  Cleanup remains **128.739 GiB** reclaimed. Evidence:
  `build_app/Testing/parity-continuation/model-port-inspection/`.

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
  **131/204 checkpoint declarations remain partial**. Evidence is under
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
  `depth-v584-qt6-current`, `depth-v589-typed-contract`, `depth-v590-v1-base`,
  `depth-v591-v1-base`, `depth-v592-base-zidane`, `cuda-v586-empty-graph`,
  `native-v588-current-cpu`, `gpu-v570-current`). No release or performance claim
  is made.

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

### Continuation v531-v561: source bindings and current numeric evidence

Evidence root: `build_app/Testing/parity-continuation/model-port-inspection/`.
Inventory `upstream-52017c-v561-inventory.json` records **127/204 declared
checkpoint matches**, PARTIAL. Declaration coverage is not executable,
workflow, publication or release acceptance. Cleanup remains 127.982 GiB
reclaimed, with about 194 GiB free at this checkpoint.

| Scope | Verified evidence | Remaining acceptance |
|---|---|---|
| Depth, current cubic owner | v538 Qt5 and v541 Qt6: 20/20 CPU each, all ten catalog models at 224 and 504; immutable source/runtime identities | v539 Vulkan/CUDA; independent upstream truth and performance remain separate |
| Grounding source dependencies | v540 registers exact SwinT/SwinB, SAM2 large, SAM-HQ L and OpenVision source checkpoints; v542 dual Qt 5 cases x3 PASS | Current full 23 scenarios in v543/v544 |
| Existing SAM2 tiny/small | v553 tiny 3/3 and v555 small 3/3 original-source point, box and crop-edge masks PASS; v561 registers six scenarios using published F16 GGUFs | Current full matrix and Vulkan/CUDA; base-plus source download/reference remains pending |
| GELAN low-threshold quantization | v551 regression-only Q8 experiment passes original thresholds; v554/v556 reproduce identical tensor data; v557 dual Qt 6 cases x3 PASS | v559 complete 36-row CPU and v560 Vulkan/CUDA; publication remains pending |
| Prior native owners | v459 Vulkan/CUDA 140/140 each; v483 DAMO Vulkan 63/63; v514 RT-DETR L/X dual Qt 84 cases x3 | DAMO CUDA, R50 v528, v529/v530 and other existing failures remain open |

The GELAN mixed model is explicitly named
`gelan-c-source-f16-feature-regression-q8_0.gguf` (50,394,496 bytes,
SHA-256 `95881c903b8aaaf18a27e74ec56fab77ea8a0f82b068d1f37d97a5739afcc4ad`).
It retains F16 feature/classification paths and quantizes only the regression
heads, so its size remains close to F16. No memory or performance improvement
is claimed. Existing F32/F16 payloads remain unchanged; reconversion adds only
the two explicit default `align_corners=0` metadata values. Old failed Q8
receipts and their frozen runtimes remain retained. Runtime math and numeric
thresholds are unchanged. Runner checks pass 186/186; public-boundary audit
passes. Product inference remains GGML-only; original ONNX files execute
solely as offline references/conversion inputs.

### Continuation v513-v530: Paddle RT-DETR R50 and current acceptance

- Cleanup remains **127.982 GiB** reclaimed; approximately 198 GiB is free
  at this checkpoint. Source checkpoints, failure receipts and active frozen
  runtimes are retained.
- Inventory `upstream-52017c-v527-inventory.json` records
  **119/204 declared checkpoint matches**, PARTIAL. Full workflow and publication
  acceptance remain separate requirements.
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
  remaining native backend acceptance and model publication stay open. Evidence:
  `build_app/Testing/parity-continuation/model-port-inspection/`
  (`rtdetr-v503-registration`, `rtdetr-v504-build`, `rtdetr-v507-source`,
  `rtdetr-v511-gpu`, `rtdetr-r50-v508-inspection`, `rtdetr-r50-v512-lowering`,
  `gpu-v483-continuation`).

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
- Runner tests pass **186/186** and strict plugin ABI-boundary audit passes. Full
  204 migration, OCR/aggregate gates, serialized GPU acceptance and remaining
  strict numeric failures are still open.

### Native variant continuation — 2026-12-04 (v473-v485)

The current pinned inventory reports **115/204 declared checkpoint matches**
and PARTIAL. These declarations do not certify complete workflow parity.
Cleanup has reclaimed **127.982 GiB**, with about 209 GiB currently free.

DEIMv2 passes 73 registrations three times on both Qt majors; Gold passes
77 registrations three times on both majors, with loader and sample audits.
The corrected native source matrix completes CPU **140/140 PASS**; unchanged
Vulkan/CUDA commands continue through the repaired serialized v483 queue.

DAMO T/S/M/L pass native CPU 12/12 and Vulkan/CUDA 24/24; the existing 47-row
D-FINE CPU matrix also passes. They are registered through the same executor
and catalog, with pre-NMS class filtering and source-preserving uncapped
outputs. The expanded 63-row source matrix and 81-case repeated dual-Qt
gates remain active. Gold-N low-threshold GPU precision remains unresolved;
the isolated scalar-Div candidate also fails and was not integrated.

DocLayout-YOLO's original dilated/gated graph is being checked against two
pinned official document pages before registration. Application inference
remains GGML/GGUF. Full migration, remaining numerical failures, OCR and
aggregate/UI acceptance remain open; publication stays held.
Evidence: continuation v473-v485 and
`build_app/Testing/parity-continuation/model-port-inspection/`.

### Native variant continuation — 2026-12-04 (v460-v472)

The current pinned inventory has **111/204 declared checkpoint matches** and
remains PARTIAL. It does not certify complete upstream workflow parity.
RT-DETRv2, DEIMv2 and Gold-YOLO extend existing task owners; application
inference stays GGML/GGUF. ONNX/ORT are offline conversion and independent
reference tools only. Existing Grounding 23-scenario three-backend evidence
and the user's vendor-service deferral remain unchanged.

Gold N/S/M/L pass CPU 12/12. Combined Vulkan/CUDA pass 22/24; Gold-N
low-threshold collapsed-box coordinate errors remain unresolved under the
unchanged gate. Gold dual-Qt 77-case repeated gates are active. DEIMv2 Qt6
passes 73 cases three times plus loader/sample audits; Qt5 and the corrected
140-row three-backend source acceptance are not yet complete. DAMO's four
native prototypes pass CPU 12/12 and await serialized GPU qualification and
existing-model regression before production registration.

Cleanup has reclaimed 127.982 GiB. Receipts and remaining failures are in
continuation v460-v472 and its referenced
`build_app/Testing/parity-continuation/model-port-inspection/` artifacts.
The full migration, strict numeric failures and remaining aggregate/UI gates
remain open; publication stays held.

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
aggregate gates remain open. The publication hold remains. Detailed receipts,
exact errors and the fixture correction are recorded in section v299–v313 and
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

The v293 inventory reports **56 declared checkpoint dependency matches**; these
are not 56 completed workflows. The 204-config complete migration, remaining
accuracy failures, full OCR and aggregate/UI regressions remain open.
Publication remains held.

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
(hard-coded closure size and unfiltered mixed published/local preflight) remain
recorded; v282 uses the verified owner snapshot and six exact model selectors.
GPU rows await the serialized queue. YOLO11 OBB is being verified separately. A
checkpoint binding does not qualify tracking, SAHI or an entire upstream
workflow. The complete 204-config migration and other regressions remain open,
publication stays held.

Evidence under `build_app/Testing/parity-continuation/model-port-inspection/`:
`yolo11s-pose-v273-registration/`, `yolo11s-pose-v274-build/`,
`yolo11s-pose-v276-build/`, `yolo11s-pose-v282-source/`,
`upstream-52017c-v278-inventory.json`, `gpu-queue-v279/` and
`continuation-v289/readback.json`.


## Exact YOLO11s segmentation — 2026-12-03 (v259–v272)

The existing converter/graph now consume all official 100 learned groups and 201
tensors; three local GGUF precisions retain exact source F32 parameters. Both Qt
majors pass sixteen registrations 3x, verified frozen loaders/sample preparation
and unchanged 691-row published metadata. Both actual saved F32 UI outputs have
five exact source polygons. CPU finishes 5/9: all F32 and empty rows pass; four
quantized contour/count/score failures retain the strict gates. Same-weight
diagnostics show weight-induced and additional arithmetic drift. GPU rows remain
serialized behind earlier gates. The v263 inventory's 52 source bindings do not
qualify 204 complete workflows. Detailed failures and retained preflight/build
attempts are in `continuation-v272/` under
`build_app/Testing/parity-continuation/model-port-inspection/`.

## Four remaining YOLOv8 segmentation sizes — 2026-12-03 (v241–v257)

The remaining Nano/Medium/Large/X segmentation sizes reuse published GGUFs
and the existing graph; all 812 tensors are identified against pinned source
exports. Four offline-only source assets and 24 scenarios add 36 rows per
backend. Final CPU completes 22/36; all twelve F32 rows pass, including
eight positive cases with minimum mask IoU 1 and maximum
polygon error 0 px. Quantized failures
retain their original mask, polygon, count and score gates. Same-weight
source diagnostics identify both weight-induced and native arithmetic errors.

Qt5/Qt6 each pass fifteen registrations 3x, zero skips, verified frozen loaders
and unchanged 691-row published metadata. All eight real saved F32 UI outputs
have exact source vertices; Run/Preserve and eight warm sample preparations
pass. Inventory v249's 50 source bindings include Medium ByteTrack's shared
weight, not accepted tracking behavior or 204 complete workflows. Grounding
CPU/Vulkan pass 23/23 each; its CUDA, these segmentation GPU rows, full OCR and
aggregate Qt gates remain open. Publication stays held. Detailed failures and
evidence are retained in the v241–v257 checkpoint and
`build_app/Testing/parity-continuation/model-port-inspection/continuation-v257/`.

## Complete Grounding Vulkan source gate — 2026-12-03 (v255)

The complete pinned Grounding Vulkan matrix now passes 23/23 on the
unchanged 141-file frozen v161 runtime. Every row passes both process
attempts, reports the requested Vulkan backend and retains its pinned golden
identity. CPU passes 23/23; final CUDA is running. This closes source accuracy
and stability for the full Vulkan matrix, with no performance/release or
vendor-service claim. Detailed scope and evidence are in the v255 checkpoint
`continuation-v255/grounding-vulkan-readback.json` under
`build_app/Testing/parity-continuation/model-port-inspection/`.

## YOLOv8s segmentation source and UI checkpoint — 2026-12-03 (v227–v245)

YOLOv8s segmentation reuses the published GGUFs and existing AICore graph.
The offline probe normalizes pinned canvas boxes to source-image coordinates
and accepts matching empty-mask/polygon absence without weakening nonempty
checks. The final owning CPU source matrix is 5/9: both positive F32 rows and
all empty-input rows pass with mask IoU 1 and polygon error 0. F16/Q8 retain
four polygon/vertex-count failures; Q8 low-threshold mask IoU is 0.90705128.
Same-weight source-graph diagnostics establish weight-induced and additional
native arithmetic differences; all original thresholds remain unchanged.

Both Qt majors pass eleven registrations 3x without skips. Real Run saves
six F32 instances with exact upstream polygon vertices, and Preserve appends
six. Loader/sample audits and unchanged 691-row published metadata pass.
Inventory v243's 45 checkpoint declarations do not qualify 204 complete
workflows. GPU, full OCR and aggregate Qt gates remain open; publication stays
held and vendor-service acceptance remains explicitly deferred. Details and
retained failures are in the v227–v245 checkpoint
`build_app/Testing/parity-continuation/model-port-inspection/continuation-v245/`.

## Segmentation source checkpoint — 2026-12-03 (v210–v226)

YOLO26s segmentation reuses the published GGUFs and existing AICore graph.
The owning probability/crop policy and qAnyLabeling contour ordering now
match pinned source semantics. Both Qt majors pass ten registrations 3x,
zero skips and unchanged artifacts; actual UI F32 polygons have zero vertex
error against the source. CPU v222 finishes 7/9: F32/F16 and empty inputs
pass; Q8 bus/low-threshold polygon/count/score failures remain. Same-weight
framework substitution identifies weight-induced and additional native
arithmetic differences without replacing the original oracle or thresholds.
Runner 186/186 and retained-output controls pass. Inventory v224's 44 source
dependency declarations do not qualify 204 configs / 91 adapters. Full GPU,
OCR and Qt aggregate gates remain open. Detailed metrics and evidence are in
the v210–v226 checkpoint
`build_app/Testing/parity-continuation/model-port-inspection/yolo26s-seg-v222-source/`.


## Pose and OBB source checkpoint — 2026-12-03 (v199–v209)

YOLO26s pose and OBB reuse the existing published GGUFs and AICore graph.
The private pose inverse transform now respects 2D/3D keypoint strides and
preserves visibility. CPU source gates finish pose 7/9 and OBB 6/12 with
unchanged artifacts. Pose F32/F16 and OBB F32 pass; remaining quantized
count/score/visibility differences still fail unchanged bounds. The OBB
source input is 1024; its high-confidence case returns 38 upstream boxes,
versus 38 native F32, 36 F16 and 44 Q8 boxes.

Both checkpoints pass five owning registrations 3x per Qt major, zero skips,
with frozen-runtime loader audits and unchanged 691-row published metadata.
Runner 185/185 and inventory 31/31 pass. Inventory v209's 42 source dependency
declarations do not qualify 204 configs / 91 adapters. Full GPU, OCR and Qt
aggregate acceptance remains open; publication remains held. Detailed failures
and retained evidence are in the v199–v209 checkpoint
`build_app/Testing/parity-continuation/model-port-inspection/yolo26s-obb-v208-source/`.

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

## Custom GGUF acceptance update — 2026-12-03 (v88)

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

## Continuation checkpoint — 2026-12-03 (v83–v87)

Exact D-FINE S/M/L/X detection exports now have pinned source/config identities,
GGUF conversion and native GGML consumers. CPU passes all eight scenarios,
including a positive bus case for every checkpoint; CUDA/Vulkan are queued.
The 204-config / 91-adapter inventory has ten complete structural dependency
bindings, which are not complete migration/release evidence. Segmentation
checkpoints and the remaining registrations retain their separate backlog.

Custom GGUF import/reference persistence and per-file management are
implemented through the existing catalog picker. A real paired OCR import
test exposed a filename-derived language-tag defect; its owner fix and the
complete dual-Qt repeats are in progress. The fresh frozen v83 complete
23-scenario three-backend regression is also running. Current receipts and
boundaries are recorded for v83–v87; historical passes below do not
substitute for these pending final-runtime gates.

## Current acceptance checkpoint — 2026-12-02 (v81/v82)

The OpenVision F32 precision fix passes every affected manifest consumer on
CPU, CUDA and Vulkan: three scenarios per backend, two independent process
attempts each, unchanged thresholds and execution artifacts. Both previous
Vulkan bus box errors are now 0 px; shared SAM2 implementation/assets are
reused. This is an affected-checkpoint gate, not a fresh complete 23-row Vulkan
matrix. The exact-GGUF/cache picker and populated-cache image/region description
workflow also pass repeated real-GL Qt5/Qt6 workspace checks. Full receipts and
explicit remaining work are in the v81/v82 checkpoint
`build_app/Testing/parity-continuation/model-port-inspection/grounding/common-v81-scoped-strict-f32/`.
The executable source inventory now pins `52017c623014d5c8f23bce90761d9f1df9a8a9e1`
(204 configs / 91 adapters); structural manifest matches do not certify complete
checkpoint migration. Runtime inference remains GGML-only. Historical tables
and rollout notes below remain separate from this current scoped evidence.

The model picker is driven directly by the public AICore catalogs at runtime.
The unpublished attribute (PULC) models are described separately by the public
task-owned recipe; local-file support does not create a download catalog and does
not prove quantization accuracy or release qualification. The OCR catalog
weights are published PP-OCR release assets with the shared automatic cache
(corrected 2026-11-28; see "Current OCR scope").
For supported task roles it exposes every published user-selectable weight and
quantization, plus the paired text/metric dependency when required. Every
backend returned by `aicore_device_count/at` is available. There is no second
plugin model list to drift from AICore. A dependency-only catalog row such as
`depth-anything-nested-metric.gguf` is intentionally not a separate model
family: the nested AnyView workflow resolves and verifies it automatically.

| AICore catalog family | qAnyLabeling workflow | Result | Prompt/dependency |
| --- | --- | --- | --- |
| DA3 depth / nested AnyView | Depth image and metric depth sidecar | Typed depth map | Nested metric GGUF when selected |
| DeepLSD | Wireframe and line proposals | Editable line/rectangle shapes | None |
| ALIKED | Local keypoint proposals | Editable point shapes | None |
| YOLO (detect, segment, semantic, pose, OBB, classify) | Detection, instance/semantic masks, pose, OBB and image flags | Typed boxes, masks, points and flags | None |
| YOLO classify in Image Classifier | Local model Run/AutoRun over document flags | Trained category vocabulary, one active category; preserves existing shapes | Shared classification model/quantization/backend selection |
| YOLO-World | Text prompted detection | Typed boxes | CLIP text encoder |
| YOLO-World + RAM/RAM++ | Per-object tags after integer detection crops | Replaced rectangles with descriptions; preserves image tags | Catalog detector/text encoder and resident tagging model; shared language/filter options |
| YOLOE | Text, prompt-free and SAVPE visual prompts | Typed masks | Text encoder except prompt-free; SAVPE weights for visual mode |
| RF-DETR | Detection and instance segmentation | Typed boxes and masks | None |
| SAM 2.1 / SAM3 | Point, box and text interactive segmentation | Editable masks and polygons | SAM3 text encoder for text mode |
| RMBG-2.0 | Foreground extraction | Editable foreground mask/polygon | None |
| GKD | Text, top-down ROI and one-shot visual keypoints | Grouped editable points | Optional support image/text |
| FaceDetect + landmark | Face boxes and dense landmarks | Grouped boxes and points | Paired landmark GGUF |
| RAM / RAM++ / Tag2Text | Image tags and optional caption | Image-level tags/description | Public tagging catalog; no object-box substitution |
| PP-OCRv4 Chinese/English + CDLA layout | Ordinary Run detects text; upstream Skip Det toggle routes existing supported annotations to recognition for enabled v4/v5/v6 families; explicit optional layout | Text descriptions and real layout classes/reading order | Paired detector; optional catalog layout; optional local direction classifier, enabled by default |
| Source Chinese PP-OCRv4 / Japanese PP-OCRv3 / PP-OCRv5 / PP-OCRv6 Tiny, Small, Medium | Source detector/recognizer recipes with shared 0/180 text classifier | Editable text quads/descriptions; typed orientation results | The public OCR catalog has published F32/F16/Q8_0 families; the original source defaults and embedded dictionaries apply; each file's accuracy gate is recorded separately |
| RelateAnything | Relationships between selected/detected rectangles | Relations referencing existing objects | Public relation catalog and optional catalog-backed detector |
| Local LLM / SmolVLM | `aicore://llm` Chat/VQA provider | Streaming UTF-8 text with independently owned results | Public `llm` catalog; vision models automatically pair their projector |
| PULC person/vehicle (local F32 recipe) | Full-image multi-attribute annotation; prompts for the path when the local cache file is missing | Public `attribute` typed probabilities/attributes -> full-image rectangle, attributes, replace | The owning task's source identity and strict threshold/argmax; no published URL; Q8/release not passed |

The table describes the task roles consumed by qAnyLabeling. It excludes
catalog roles without a matching annotation workflow (for example ReID
embeddings). The following are validation states, not claims that every
published file has passed a real-data accuracy gate:

- **Picker coverage:** supported task roles returned by the catalog APIs are
  enumerated; quantization and backend are selected per entry.
- **Real smoke coverage:** see the integration list in [README.md](README.md);
  it contains two-forward checks for representative CPU, CUDA and Vulkan rows.
  The 2026-10-17 RAM/OCR follow-up also records 90 passing developer-profile
  rows across these three backends: all 12 current OCR catalog weights and
  nine tagging weights, including six RAM/RAM++ OpenCV-resize scenarios.
  This selected scope does not close the full task/dataset release gate.
- **Release gate:** the repository report contains 122 real CUDA catalog rows
  and the qAnyLabeling rows in that report pass. The expanded CPU/Vulkan
  cross-product was started against all 161 candidate rows; completed rows
  returned `rc=0`, but the run was intentionally interrupted while the slow
  SAM3/YOLO rows were still executing, so no `qany_*_matrix.json` is claimed
  as a complete report. The retained per-row probes under
  `build_app/Testing/probes/` are useful for resuming, but are not a release
  verdict. Unavailable backend/model rows must be recorded as unavailable,
  never treated as a silent pass. A source-app latency/memory comparison is
  still required before claiming a speedup.

The 2026-10-17 OCR extension verifies twelve F32 graphs against independent
ONNX Runtime outputs, ten upright/180-degree real word crops per recognizer,
and the actual pinned source TextSystem on one real page. Source output counts
are 74 for Chinese v4, 77 for Japanese v3, 81 for v5 and 73 for each v6 recipe; exact text/quad gates are recorded
by the common runner, separately from graph gates. At that time the F16/Q8
candidates failed their numeric gates and therefore did not enter the six new
recipe selectors; the current catalog/presets now enumerate the published
families, and the complete 48-file / 168-scenario dual-GPU re-verification has
finished with both overall verdicts still FAIL -- see the current receipts below.
This is a historical state change and does not mean the failing accuracy gates
are closed. A one-page
source comparison does not establish dataset accuracy or release performance.
PP-OCR KIE entity/link import/export is an annotation format workflow, rather
than a new inference model; active source model registration contains no SER/RE
pipeline. Selected polygons use source integer/minimum-area normalization,
reading-order batches and input-index ownership, with six independent ten-region
source comparisons in the common manifest. Composite picker configurations and
complete OCR-window visuals stay in TODO.

## AICore catalogs outside this 2D labeling workflow

These AICore catalogs are included in the repository-wide model inventory, but
their result contracts are not image annotations and therefore are not shown in
the qAnyLabeling picker. Their model matrices remain owned by the corresponding
plugin or by a future annotation workflow:

| AICore catalog | Current owner or status | Why it is not a qAnyLabeling model |
| --- | --- | --- |
| LoMa | qAnyLabeling paired-image bridge | Detector/descriptor/matcher correspondences; accepted matches become point annotations |
| LightGlue matcher | qAnyLabeling paired-image bridge | ALIKED proposals are matched through the separate LightGlue worker; SIFT remains intentionally unexposed |
| Gaussian | `qFreeSplatter` | Produces 3D Gaussian scene data |
| LingBot | `qLingbotMap` | Streams RGB-D reconstruction and map state |
| TRELLIS | `qTrellis` | Generates 3D assets and meshes |
| SAM3D | `qSAM3D` | Produces 3D masks/assets from images |

The qAnyLabeling paired-image bridge provides the two-image pairing view,
correspondence review, model/quantization/backend selectors, and explicit
conversion from accepted matches to annotation geometry. LoMa and LightGlue
have separate bridge workers and real fixture tests; both cover CPU/CUDA/Vulkan
where their model contract permits. Its LoMa fixture test is
`test_qanylabeling_loma_bridge`: the pinned shared Sacre-Coeur pair and F16
detector/DeDoDe-G/B-matcher pass on CPU/CUDA/Vulkan, with 578/581/578 matches.
This verifies bridge configuration, not every quantization or an independent
upstream numeric match. The LightGlue test is
`test_qanylabeling_lightglue_bridge`; it verifies the ALIKED-to-LightGlue path,
while SIFT remains intentionally outside the picker.

Remote ChatBot, VQA and arbitrary-category Image Classifier use a shared
user-configured OpenAI-compatible HTTP service. Their models come from that
service's `/models` endpoint or a user-entered ID. A remote provider adds no
local model entries; the shared ChatServiceClient's `aicore://llm` provider
enumerates models from the public `llm` catalog and calls
`aicore_llm_generate` through the worker, with the task owning the model and the
projector. Image Classifier AI Assistant/AutoRun use the source
category prompt and JSON flags, while its Local model menu retains the YOLO
classification path above. The local provider does not supply the source's exact
Florence2 graph and does not establish output equivalence with an arbitrary
remote model. The official `build_app` LLM passes 12/12 developer scenarios on
each of CPU/CUDA/Vulkan, with receipts
`build_app/Testing/llm-production-full-{cpu,cuda,vulkan}.json`. The official
controlled release A/B receipts live in
`build_app/Testing/formal-gates-resume/llm-release-*/report.json`: Vulkan is
12/12 with the overall gate PASS; the CUDA candidate is 12/12, but four frozen
baseline rows mismatch on text and two p95 regressions make the overall gate
FAIL; CPU is finally 12/12 for correctness/stability, but 10 performance items
across 6 scenarios exceed the gate, so it FAILs overall. The two-row controlled
re-verification
`build_app/Testing/llm-cuda-tail-controlled-recheck/report.json` retains the
overall FAIL with Q8 p95 +8.28%, while the original F16 regression did not
reproduce; it does not replace the complete original CUDA failure.
The later `llm-raw-tail-pathfix/report.json` for the same raw consumer PASSes
overall for two CUDA rows under the original 3x2x10 controlled A/B, with all 30
measured samples per model per side retained; it does not withdraw the original
complete CUDA/CPU FAIL and draws no performance causality conclusion. The four
loaderfix Nsight receipts distinguish the main consumer from the reference child,
and the F16 main GEMM routing difference was really measured; the profiles
include load/warmup/recreate/cancel and are not measured-only qualification.
A later NVTX diagnostic fixed a missing pop caused by a negative return value:
the real CPU range count/duration of `llm-nvtx-paired-{current,frozen}-v6/` pass,
the positive/negative cases of the main measured CUDA selector went RED->GREEN,
and after execution resumed the 3 items passed again.
`llm-raw-full-cpu-pathfix/report.json` is 12/12 for correctness/stability on both
sides, with 6 performance items across 5 scenarios above the gate and an overall
FAIL; `llm-raw-full-cuda-pathfix/report.json` has candidate 12/12, but the four
frozen-baseline text mismatches and 500m newspaper F16 e2e p95 +5.71%
(248.876 -> 263.095 ms) make the overall gate FAIL.
The first round of the four measured profiles failed JPEG decoding; after the Qt
plugin path was completed, the insertion was rejected before the task started
because of an external GPU consumer, OCR was restored and there is no new
attribution receipt. `owned-measured-profile-pluginfix-wait/status.json` records
the automatic wait / serial sampling status; it is a narrow task only and does
not trigger an official rebuild. All four probes of that round then succeeded,
while the four routes still FAILed because each range had 0 kernel nodes; this
host's Nsight default graph granularity does not capture graph nodes, and each
range really had 522 same-thread APIs. The node re-sampling of the later
`owned-measured-profile-nodefix-wait/` has completed: the four probes/routes are
8/8 PASS and all 40 measured ranges of 256M have a main consumer kernel /
same-thread API; the real regression `llm-measured-nodefix-resume-v1.log` is 4/4
PASS.
`profiling_only`/`release_qualified=false` are kept; the original FAIL is not
withdrawn and production CUDA Graphs are not disabled.
The corresponding 500M re-sampling has now finished: the four probes/routes of
`owned-measured-500m-nodefix-wait/status.json` are 8/8 PASS and the additional 40
measured ranges pass the same real regression; the first external GPU rejection
is retained and OCR was restored. The 500M F16 main GEMM is h1688/s1688 for
current/frozen; the profile p95 values are 172.421877/183.116541 ms, with no
claim of an uninstrumented release or that the original p95 failure is closed.
SmolVLM is not equivalent to the source Florence2.

The locally unpublished source YOLO11s candidate has completed its F32/F16/Q8_0
conversion: the maximum coordinate/score differences between the source ONNX and
the official checkpoint on fixed inputs are `0.00201416` / `7.39098e-6`.
Both the isolated and the official runtime use the original official per-box
gate, verified by the common runner at 3/3 on each of CPU/CUDA/Vulkan. The
official receipts are
`build_app/Testing/formal-gates-resume/yolo11s-{cpu,cuda,vulkan}/report.json`;
the isolated receipts are retained in
`build_app/Testing/g8-yolo11-exact/local-official-catalog-fixture-*.json`.
This is developer evidence for a single checkpoint/input, not a production
catalog, the complete YOLO11 family or published performance evidence; the
candidate and its SHA live in `source-identity.json` in the same directory.

The exact source ONNX of PULC person/vehicle was downloaded into a build-local
directory and executed with the original source preprocessing/attribute decoding
to obtain independent outputs; the graph contains 32 Conv, 27 BN, HardSigmoid and
a multi-label Sigmoid. The receipt is
`build_app/Testing/g8-pulc-source/source-graphs.json`.
The original source returns a full-image rectangle carrying attributes with
replace=True, not single-class flags.
The OCR test adapter data plane reusing the existing ONNX lowering has run six
rows on each of CPU/CUDA/Vulkan: the original F32/F16 probabilities and attribute
selection pass the candidate gate, while Q8 person/vehicle fail on all three
backends.
The independent same-weight ONNX attribution in
`build_app/Testing/g8-pulc-native-graphs/stored-attribution/report.json` confirms
maximum Q8 weight-quantization errors of 0.02084890/0.04891500 and a native added
error <=1.55e-6; the original 0.02 candidate gate and all failures are retained.
This OCR adapter receipt does not support a public API/catalog, a complete
dataset or a release A/B.
The later isolated Q8 candidate keeps 1 kernel for person and 2 for vehicle in
F16, still leaving 1601536/1568768 Q8 elements respectively; the three-backend
`native-*-q8-candidate/report.json` pass their six candidate-gate rows each, with
maximum Q8 errors of about 0.01444/0.00667. The selection rationale, the complete
single-tensor trials and the candidate SHA are in
`precision-sensitivity/report.json`. It is still a storage candidate for a fixed
single image; it has not replaced the old failures, published assets, or proven
an untouched holdout/release.
After fixing the candidate, `holdout-cpu/report.json` covers 11 real images that
took no part in the selection: F32/F16 pass 44/44 while Q8 passes only 4/22
(48/66 overall, FAIL); the maximum person/vehicle errors are
0.0855134/0.0764870. The original thresholds and candidate SHA are unchanged, and
the same-storage added error and attribute differences are both recorded.
These images have no attribute dataset GT; a single-image mixed candidate cannot
be promoted to a supported/published model.
The public `attribute` task / C ABI was subsequently implemented, the shared graph
interpreter owner was promoted to `common/paddle_graph`, and OCR/table reuse that
owner. The three-backend public output, attributes, stride, independent result
ownership and live-context shutdown of person/vehicle F32/F16 all pass.
`pulc-public-holdout-{cpu,cuda,vulkan}/report.json` are each 48/66 FAIL, with the
original Q8 gate, the candidate SHA and the per-output / attribute mismatches
retained. The public local F32 recipe/cache API is now consumed by the UI picker
and supplies no fabricated download URL; the real basic Run on qAnyLabeling
CPU/CUDA/Vulkan verifies full-image attributes, replace, saving, model switching,
stale rejection and teardown.
The maintained F32 C ABI E2E and the basic table E2E pass on all three backends;
table did not configure a layout page.
The public probe's real negative case for pinned source identity / all attribute
gates went RED->GREEN.
The first six-row common runner CPU receipt was 0/6 FAIL (the json0/json1 dual
source and bare-metric ambiguity) and the original receipt is retained; after the
isolated configuration switched to the complete json0 path,
`attribute-common-runner-{cpu,cuda,vulkan}-pathfix/report.json` are each 4/6:
F32/F16 pass while the original Q8 0.02 gate still FAILs, with no change to
weights or thresholds.
The existing native `ANYLABEL_INFER` command gained an attribute TASK; the public
recipe/cache provides the local list and default models, and DOWNLOAD fails
explicitly for a missing model without a URL. The real isolated plugin's HELP
schema, two models / two images, confidence not altering attributes, and the bad
manifest test all pass on CPU/CUDA/Vulkan; the GPU receipts are
`shared-owner-acceptance/attribute-batch-{cuda,vulkan}-v2/receipt.json`, which is
not an official rebuild or a release. The same command also carries the remote
`classify-vlm` TASK: it has no local model, catalog row or GGUF gate, so it is
covered only by the model-free mock test `test_qanylabeling_classify_batch`
(see ENGINEERING.md).
`shared-owner-acceptance/attribute-ui-lifecycle-{cpu,cuda,vulkan}-v1/` adds real
window acceptance, passing on all three backends for two-image Auto Run,
in-flight cancellation without scheduling the next image, rerun after cancel,
source-image/model stale, invalid-model worker error recovery and destroying the
window during inference. The source/consumer/model SHA values are unchanged before
and after and no production logic was changed; this is not live-frame,
cross-platform installer, official-library or release accuracy/performance
qualification. The original OCR was restored after the GPU idle-slot acceptance.
A published catalog/digest, an independent attribute dataset GT, complete
live/cancel/UI automation and release all remain to be closed. The original Linux
L3 schema 16 PASS/1 FAIL is retained in `automation-l3-schema-resume.log`.
The actual configuration had PLUGIN_STANDARD_QMULTIVIEWRECON=OFF; after the original
official queue finished, that consumer was enabled and built,
the consumer `{configure,build}-v1.log` pair succeeded, and all 17 schemas in
`automation-l3-schema-formal-green-v1.log` PASS with no skips.
This is not cross-platform installer or packaged GUI L4 qualification.
The official 539463680-byte PA100K archive was verified against an independently
pre-recorded MD5, with SHA-256
`65e2ab37519aacf307c8c0ce04c6ab8edac3b4199e0448d4de625cfd60cd5cc0`.
`pulc-pa100k-gt-v1/dataset-identity.json` pins 10000 val and 10000 test images
plus the 26-dimension GT and per-image SHA; the training set was not consumed.
The download, overwrite refusal, GT preparation and path-traversal negative case
regressions pass; the public raw three-quantization two-image GT regression went
RED->GREEN. The CPU val 10000 images across three quantizations in
`pulc-pa100k-val-cpu-v1/report.json` have completed:
F32 is 10000/10000 PASS (max 3.93391e-6); F16 is 9969/10000 with max 0.00992972
not exceeding the probability gate, but 31 images mismatch on attributes so it
still FAILs; Q8 is 2707/10000 with max 0.27434349 and still FAILs.
The source/model/runtime/GT SHA values are unchanged before and after; the
per-image and per-attribute GT counts are retained, and a local count improvement
is not used to mask a regression. The test 10000 images of
`pulc-pa100k-test-cpu-resume-v2/report.json` have finished:
F32 is 10000/10000 PASS with max 4.64916e-6; F16 is 9955/10000 with 45 images
mismatching on attributes; Q8 is 2497/10000 with max 0.34178510 and still FAILs.
The two splits total 20000 images / 60000 rows, all complete and stable; the four
receipt audits went RED->GREEN, the maximum Q8 same-weight execution added error
is 3.40e-6/3.87e-6, and the storage probability failures are 7275/7480 images
respectively. The original models/gates are unchanged, no post-hoc release floor
is introduced, and this is not performance evidence.
The official VeRi process requires an application, the vehicle GT is still
missing, and the access terms were not accepted on the user's behalf.

The public opaque options of YOLO26n gained an upstream/F32 PSA accumulation
request, with upstream still the default.
The isolated ABI / real graph-propagation tests pass.
`build_app/Testing/yolo-attention-official-matrix/` retains the complete 18-row
whole-model receipt across two modes, three backends and three quantizations: the
Vulkan F16 original mode has a maximum score error of 0.0238298 and FAILs, the
F32 accumulation mode passes the original 0.02 gate at 0.0122409; both Q8 modes
still FAIL on all three backends.
This is original-checkpoint correctness evidence from a single process with two
warmups and ten forwards; it does not replace the frozen release performance A/B,
the plugin did not change its default, and the official runtime was not replaced.
The independent CPU weight-injection re-verification receipt
`yolo-quantization-attribution-resume-v2.json` verifies 204 real GGUF/checkpoint
parameter mappings: the F32 export is bit-equal, the F16 weight-quantization score
error is 0.00776911 and the Q8 weight-quantization error is 0.14595002, so the
original Q8 0.02 gate still FAILs; this does not exclude additional error in task
execution and does not authorize replacing the original assets.
`yolo-quantization-execution-cpu-resume-v3.json` further measures, through the
public CPU ABI with an explicit mode 1, a Q8 same-weight execution added score
error of 0.02269834 and a total error of 0.12325168 against the independent
checkpoint, still FAIL.
The per-box errors of all three quantizations, the ten raw samples and the
model/runtime SHA values before and after are all stored; the two maximum errors
are not subtracted for attribution, and same-weight agreement is treated neither
as independent truth nor as a frozen release pass.
The real tests for backend selection / independent error recording went
RED->GREEN and the resumed parameter suite passes 3/3; in the six GPU rows of
`yolo-quantization-execution-{cuda,vulkan}-resume-v4.json` F32/F16 PASS. Q8 CUDA
has a same-weight score error of 0.18532050 and a total error of 0.18347186 with
four boxes missing; Vulkan is 0.00550228/0.15145230 with five boxes matching, and
both original overall gates FAIL, with all ten repetitions stable and the asset
SHA values unchanged. The missing CUDA boxes are not attributed to storage error
alone; in the current sources both GPUs expand Q8 to F16 on the host. The LLM CUDA
arithmetic scope is 11/11 PASS (all 0 changed), which does not replace the
original text/p95 gates; the first optrace assembly exit 77 is retained, and after
recompiling next to the modules both items are 162/162 with 0 null, the first
exceedance being op61 for CPU->CUDA and op149 for Vulkan->CUDA, both rc=1 -- see
`owned-yolo-q8-optrace-resume-v2/`.
The new public ABI RED of `owned-yolo-q8-public-lifecycle-v1/`: CUDA cold Q8 gives
five boxes, after switching through F32/F16 Q8 gives one box, and recreating the
context still gives one; every context is stable over twelve rounds and Vulkan
PASSes. The same test with IGEMM disabled PASSes, localizing the issue to the
cache path; the old plan never consumed the monotonic `plan_owner_id` the task
already writes. The ordered `0020` enters CUDA/combined only, adding the identity
check and stale NHWC handling, and the original official tree passes read-only
`apply --check`.
The four-chain forward/reverse / idempotent replay and single-TU compilation of
`yolo-igemm-owner-candidate-v1/` pass; the original link was missing 80 objects,
so the isolated CUDA backend is being completely rebuilt from the verified
combined replay and the same pinned llama parent.
It inherits the original CUDA ISA/Graphs/arithmetic options and the build
succeeded; the final module SHA is `4b6ad3c8...` with protections unchanged, and
the same binary oracle SHA `900a4a2f...` has been assembled into RED/GREEN.
`owned-yolo-igemm-owner-green-v1/coordinator-3/` has completed the real oracle
RED rc=1 -> GREEN rc=0, and the CUDA/Vulkan public model-switch / context-
recreation lifecycle PASSes.
The later same CPU lifecycle in `owned-llm-flags-attribution-v2/coordinator-1/`
also PASSes, covering all three backends.
The receipts of the first two insertion rejections and the restoration are
retained; in `yolo-quantization-execution-cuda-ownerfix-v5.json` the Q8 five boxes
match and are stable over ten repetitions with a same-weight execution added score
error of 0.0021265149, but the total error against the independent checkpoint,
0.1480765343, still exceeds the original 0.02 gate and FAILs. The asset/runtime
SHA values are unchanged before and after, and a successful orchestration is not
an accuracy PASS.
The isolated module contains 0019 but does not replace the official pool gate, and
no model, original gate, or official/frozen artifact was changed.
None of the transient-memory single-tensor F16 restoration variants in
`yolo-q8-single-tensor-sensitivity-resume-v1.json` passes the original 0.02 gate;
the best, `op.109.w`, still FAILs with a maximum score error of 0.03684449196.
The per-round Q8 baseline restoration and the asset SHA values before and after
pass; no model is written and this is not called native, hold-out or release.
The two real tests for specified tensor restoration / illegal-name rejection went
RED->GREEN; the three `op.109.w` pairings with
`op.110.w/op.107.w/op.20.w` have errors 0.04792762/0.08504459/0.08508769 and all
FAIL, so improvements are not additive. The user chose to use only the original
frozen baseline, whose release veto stands, and no substitute baseline is created.
`yolo-attention-release/{cpu,cuda,vulkan}/report.json` have completed: the
candidate is 2/3 each (F32/F16 PASS, Q8 FAIL), the frozen baseline is 0/3 each,
and the performance comparison is vetoed by the baseline status.
The frozen Vulkan F32 maximum score error of 0.0908023715 exceeds the original
0.005; the overall release verdict is FAIL.
The frozen CPU F32 is stable in all three processes with five matching boxes and
the same maximum score error of 0.1101961732; it was rejected by the original
accuracy gate after normal execution, not because of a missing attention API or a
loader error. The original baseline / numeric gates stand, and candidate stability
or an ABI pass is not written up as a release performance pass.

The original page and the independent SROIE accuracy gates of the conv112 storage
candidate pass on all three backends; with the same SHA, 960 main inputs and the
original 3x2x10 release A/B, CUDA PASSes overall while CPU p95
74.480 -> 85.560 ms (+14.88%) FAILs overall.
In the first Vulkan round the candidate's third process exceeded the source p95
gate; the re-verification `conv112-release-vulkan-tail-recheck/report.json` has
candidate `[0,0,1]` / baseline `[1,0,0]` and FAILs overall: candidate attempt 3
and baseline attempt 1 were rejected by preflight timeouts caused by external GPU
activity, with only 1/2 fixtures each, so this is not a measured source-speed
FAIL; a successful process does not supply their GPU qualification. The baseline
veto, the original first-round performance FAIL and the old receipts are all
retained.
The latest `conv112-release-vulkan-preflight-recheck-v2/report.json` has
candidate/baseline `[1,1,1]` each and FAILs overall. Candidate attempt 1
fixture 0 passed its GPU/source audit with p95 5.31 against 2.105774 ms, above
the original 5% / 3 ms dual gate; the remaining samples had preflight timeouts,
native/source audit failures or incomplete fixtures.
The final single log of 5.35/7.80 against 4.30/5.03 ms does not qualify as a
complete A/B; all failures must not be attributed to contamination.
The `0019` pool AVG isolated 80 cases are GREEN; before the official rebuild, the
independent oracle loading `build_app/bin` directly is CPU 40/40 and Vulkan 80/80
PASS with CUDA 80 cases / 27 FAIL, so the real consumers and release remain open.
The LLM CPU `llm-cpu-attribution-resume-v2.json` audits the original 12 rows / 720
measured runs, the artifact identities and the input/output comparability, and the
six original performance FAILs are retained; six analyzer behavior tests went
RED->GREEN. The Haswell compilation/ISA/OpenMP settings agree; all 232/69
llama/mtmd source files are identical and among the 69 CPU files only the DW bias
branch differs, from which the whole CPU call chain or its performance must not be
asserted identical. The frozen original 3x2x10 A/A single row for 256M Q8 PASSes
and is a diagnosis only;
the complete `llm-cpu-complete-post-aa-resume-v1/report.json` A/B has finished
with both sides 12/12 correct and stable;
500M newspaper Q8/F16 decode p50 at +11.08%/+6.60% and 256M newspaper Q8 e2e p95
at +5.20% are three original performance FAILs.
The 720 measured samples, artifact identities and compilation-parameter audit of
`llm-cpu-complete-post-aa-attribution-v1.json` pass, the three items and the old
six FAILs are retained, this is not yet a CPU release PASS, and the original
baseline is not replaced.
`llm-cpu-complete-flags-closure-v3.json` extends the low-level source audit:
scheduler/alloc/threading are byte-identical; the Haswell/ggml-base flags are the
same, while AICore's AVX2/frounding-math/macros and direct dependency closure
differ. Two new per-module flags negative cases went RED->GREEN with the analyzer
at 8/8; this is not proof of performance causality. Unprivileged CPU sampling was
rejected by this host's perf paranoid=4 and no system setting was adjusted.
The resumed source checks -- 913/913 C ABI, strict plugin boundary,
17 source-owner contracts, 123 runner tests, 197 L1/L2/L5 items and the re-run of
the public attribute error-reference negative case -- all pass;
the attribute inputs are unchanged, with receipt
`shared-owner-acceptance/attribute-probe-resume-v3/`, which does not replace the official consumers or a release.
`llm-flags-{control,frozenopts}-ab-v2/report-cpu.json` has two rounds of three
rows each, bound to the original frozen baseline and the original 3x2x10, for 360
measured runs in total; both sides are correct and stable with artifacts unchanged.
Recompiling the three llm/paddle_graph/attribute TUs under the same current link
closure, changing only CXX_FLAGS and no macros/includes: control retains five
performance FAILs and the frozen flags still have two FAILs,
500M Q8/F16 decode p50 +8.65%/+6.11%; both attribution audits and the 46
before/after protections PASS.
The three assembly / original-baseline protection behaviors went RED->GREEN with
no change to production flags; this is not a complete release or causal closure.
The isolated builder's shell `\$ORIGIN` escaping defect was additionally proven by
a real side-loaded `.so` going RED->GREEN, with 10 analyzer/assembly items and two
baseline protections PASS; `llm-origin-probe-v3/standalone-cpu.json` PASSes real
CPU inference without LD_LIBRARY_PATH, which is independent-loading qualification
only and does not overwrite the original v2 receipts.
The original OCR 168 scenarios on both backends have finished and still FAIL
overall; the Vulkan execution identity is unchanged and the seven failing
scenarios cover tiny Q8 rec/label/XFUND/orientation, tiny F16 label and
public/heldout en Q8.
`passes_source_gt_gate=0` means at least one candidate-source GT metric delta
exceeds 0.005; it is not a quality gate on the source itself. The tiny F16 label
hmean / e2e CER / e2e WER deltas are 0.005540/0.006178/0.009804; tiny Q8 label
WER / e2e WER are 0.009804, XFUND Q8 WER is 0.018738, and public/heldout en Q8
WER are 0.006834/0.006208, all FAIL;
a CER improvement does not offset a WER regression. The historical mistaken
attribution of the four exact-file rows was corrected in the retired
`OCR_RELEASE_GATES.md` ledger (now in git history); the live gate list is the
OCR block of the "Open parity gap ledger" in `UPSTREAM_PARITY_AUDIT.md`, and the gates run as the structured
`validation_manifest.json` OCR rows via `validate_all.py`.
The two orientation failures are in the text assertion, not in the
angle/score/rotation assertions; a wrapper rc=0 does not bypass failures=2. The
four tiny Q8 rec fixtures are complete with stored max_diff=1.317e-5, but the
source benchmark branch still sets rc=1 on the original max_diff/argmax; the
developer source audit=0 does not by itself trigger that veto.
Neither the inconsistency of the quantization diagnosis / benchmark gate nor the
original FAIL was changed. The original CUDA identity-change veto is retained;
the official rebuild / patch replay, the three contracts and the three-backend
attribute e2e/batch/UI, table and pool of `owned-validation-continuum/` are all
rc=0; pool is CPU 40/40 and 80/80 per GPU with zero failures.
The official library SHA is `7b5b28b7...`, the frozen library / standard manifest
protections pass, and the listed complete does not mean release.
The official public lifecycle of `owned-yolo-formal-lifecycle-v1/` PASSes on all
three backends; the official CUDA module owner oracle in
`yolo-owner-formal-oracle-cuda-v1.log` is rc=0.
The same-stored-weight orientation exporter went really RED->GREEN and the OCR
owner suite was 75 PASS before the new native method was added;
`orientation-stored-{cpu,cuda}-v1/` and the native three-backend diagnoses all
localize the inverted word_1:
the independent source is LNIO while Q8 stored/native is LNIOF, so both original
text assertions still FAIL.
Under the .9 gate the native-stored text adds no mismatch and the artifacts are
unchanged; this cannot be used to withdraw the independent text gate, other page
accuracy gates or the original release FAIL. Threshold=1 does not use the .9 text
truth.
The official Vulkan `conv112-release-formal-vulkan-v3/report.json` has finished
and FAILs overall: candidate `[0,0,1]` / original frozen baseline `[0,1,0]`, with
2/2 fixtures per process on both sides and all main-input audits qualified.
Baseline attempt 2 has p95 6.43 against the source's 3.277795 ms; candidate
attempt 3 has p50 5.76 against the source's 2.430157 ms, with absolute differences
of 3.152205 / 3.329843 ms, both above the original 5% / 3 ms dual gate.
This is not a preflight timeout; successful processes and aggregate values do not
offset the failed processes, and the artifact/model/standard manifest protections
pass.
A later real-load forensic confirmed that v3/v4 still used the current backend
modules: the `.so` was imported as the test baseline and the runner also resolved
the probe symlink. The original frozen ggml does not contain the current probe's
DW bias API and must not be mixed in.
The real load REDs for the adjacent module and the resolved path are retained; in
the end only each side's original probe bytes and owner modules were copied, with
no rebuild of the frozen library. The real CPU load of
`conv112-original-consumer-green-v3.log` passes; for v5,
`conv112-release-formal-vulkan-v5-original-owner/report.json` has candidate
`[0,0,0]` / baseline `[0,0,1]` with complete 2/2 fixtures and qualified main-input
audits, and still FAILs overall: the baseline's third process has p95
5.39 against the source's 2.225544 ms, an absolute difference of 3.164456 ms, so
the original dual gate and the baseline veto stand.
v3/v4 are no longer called a qualified original-baseline A/B, and the v5 original
baseline probe SHA `0be29828...` is unchanged.
The official table demo / OCR consumers passing does not cover the optional layout
page combination that the log explicitly reports as not configured.
In the new official three-row LLM CPU `llm-raw-formal-ab-v1/report-cpu.json` both
sides are entirely rc=77 because the independent upstream tools were unavailable,
so there is no measured inference or new performance comparison qualification; the
original performance FAIL is retained.

Source configurations without a matching local AICore contract are intentionally
not added to this table. Their exact families, including local VQA/VLM and
Grounding, are tracked in the "Source models with no matching AICore catalog" map below.

## Upstream ONNX / TensorRT migration scope — 2026-12-02

The active source baseline is the local X-AnyLabeling-GGML checkout at
`52017c623014d5c8f23bce90761d9f1df9a8a9e1` (v4.3.4). Its `models.yaml`
references **204 model configurations and 91 adapter types**. Resolving each
referenced config gives 193 configurations with ONNX weights (including
auxiliary files paired with ONNX), one TensorRT `.engine`, seven PyTorch
weight-only configs (`.pt` / `.pth`), and three configs with no direct
weight-file path. Florence-2's `microsoft/Florence-2-large-ft` Hugging Face
model ID is still a local inference checkpoint and remains a GGUF migration
target; only GroundingDINO API and Remote Server are service entries. The count is pinned to the
[GGML fork's model registry](https://github.com/Asher-1/X-AnyLabeling-GGML/blob/52017c623014d5c8f23bce90761d9f1df9a8a9e1/anylabeling/configs/models.yaml);
the official project's [task overview](https://github.com/CVHub520/X-AnyLabeling/blob/main/README.md)
and [custom model backend guide](https://github.com/CVHub520/X-AnyLabeling/blob/main/docs/en/custom_model.md)
are live references and may advance beyond that pin.

The table below is the exact source-side denominator by adapter `type`, not a
completion table. Each config still needs an identity mapping to its official
checkpoint, GGUF asset, AICore consumer and numeric evidence. Tracking, SAHI,
and composite entries cannot be closed by matching only their detector
backbone, and a different model with the same output shape is not an exact
migration.

<details>
<summary>Pinned source type inventory (91 types, 204 configs)</summary>

| Type | Configs | Type | Configs | Type | Configs |
|---|---:|---|---:|---|---:|
| `clrnet` | 1 | `damo_yolo` | 4 | `deimv2` | 3 |
| `depth_anything` | 3 | `depth_anything_v2` | 3 | `dfine` | 4 |
| `dfine_seg` | 5 | `doclayout_yolo` | 1 | `edge_sam` | 2 |
| `efficientvit_sam` | 2 | `florence2` | 1 | `geco` | 1 |
| `gold_yolo` | 4 | `grounding_dino` | 2 | `grounding_dino_api` | 1 |
| `grounding_sam2` | 1 | `internimage_cls` | 1 | `open_vision` | 1 |
| `ppocr_v4` | 2 | `ppocr_v5` | 1 | `ppocr_v6` | 3 |
| `pulc_attribute` | 2 | `ram` | 2 | `remote_server` | 1 |
| `rfdetr` | 6 | `rfdetr_seg` | 1 | `rio_detr` | 10 |
| `rmbg` | 3 | `rtdetr` | 1 | `rtdetrv2` | 5 |
| `rtmdet_pose` | 1 | `sam_hq` | 4 | `sam_med2d` | 1 |
| `scrfd` | 1 | `segment_anything` | 6 | `segment_anything_2` | 4 |
| `segment_anything_2_video` | 4 | `segment_anything_3` | 1 | `u_rtdetr` | 2 |
| `upn` | 1 | `yolo11` | 1 | `yolo11_cls` | 1 |
| `yolo11_det_track` | 1 | `yolo11_obb` | 1 | `yolo11_obb_track` | 1 |
| `yolo11_pose` | 1 | `yolo11_pose_track` | 1 | `yolo11_sahi` | 1 |
| `yolo11_seg` | 1 | `yolo11_seg_track` | 1 | `yolo12` | 5 |
| `yolo26` | 2 | `yolo26_det_track` | 1 | `yolo26_obb` | 1 |
| `yolo26_obb_track` | 1 | `yolo26_pose` | 1 | `yolo26_pose_track` | 1 |
| `yolo26_sahi` | 1 | `yolo26_seg` | 1 | `yolo26_seg_track` | 1 |
| `yolo_nas` | 3 | `yoloe` | 2 | `yolov10` | 6 |
| `yolov5` | 5 | `yolov5_cls` | 1 | `yolov5_det_track` | 1 |
| `yolov5_obb` | 4 | `yolov5_ram` | 1 | `yolov5_resnet` | 1 |
| `yolov5_sahi` | 1 | `yolov5_sam` | 1 | `yolov5_seg` | 1 |
| `yolov6` | 6 | `yolov6_face` | 3 | `yolov7` | 1 |
| `yolov8` | 12 | `yolov8_cls` | 1 | `yolov8_det_track` | 1 |
| `yolov8_obb` | 1 | `yolov8_obb_track` | 1 | `yolov8_pose` | 2 |
| `yolov8_pose_track` | 1 | `yolov8_sahi` | 1 | `yolov8_sam2` | 1 |
| `yolov8_seg` | 6 | `yolov8_seg_track` | 1 | `yolov9` | 4 |
| `yolow` | 5 | `yolow_ram` | 1 | `yolox` | 1 |
| `yolox_dwpose` | 1 |  |  |  |  |

</details>

The AICore `test_catalog_dump_urls` inventory currently exposes 691 GGUF asset
rows across 29 task owners. This is a count of quantized weights and dependent
assets, not a count of migrated upstream configs. A config is migrated only
when its model architecture and exact source checkpoint have a GGUF catalog
entry, an AICore consumer, and a passing CPU/CUDA/Vulkan source-truth gate.
Sharing a result shape or workflow does not close another checkpoint's row.
Compositions may reuse an already migrated component, but the component
weights and semantics still need their own identity and acceptance.

Production `libAICore.so` in the frozen v69 build links ggml libraries and no
ONNX Runtime or TensorRT library. ONNX files are conversion inputs and
independent-reference formats; TensorRT `.engine` files are not runtime
dependencies. There are, however, custom GGML execution paths that retain
ONNX-derived graph programs in the GGUF/runtime representation: the OCR
`onnxLowered` program in `core/AICore/src/common/paddle_graph.cpp` and the
face model executor in `core/AICore/src/tasks/facedetect/antispoof_graph.*`.
They build and execute ggml operations and do not call ONNX Runtime, but under
the stricter native-architecture requirement they remain migration work: move
the fixed supported model graphs into model-specific GGML builders, retain the
ONNX graph only in offline conversion/reference tooling, then remove the
runtime graph-program interpreter and its ONNX naming. Until that work passes,
do not describe those paths as native fixed-graph ports.

This 2026-12-02 scope supersedes the historical “served by catalog equivalent”
decisions in the matrix below. Those rows may document compatible task
contracts, but they do **not** count as checkpoint migration. In particular,
YOLO versions, DETR families, SAM variants, classification backbones, and lane
models remain open until their own official weights and architecture-specific
heads are migrated or the upstream config is explicitly classified as a
service/algorithm entry. Do not substitute a different architecture and mark
the source model covered.

### UI alignment status

The auto-label panel is embedded in the workbench above the canvas, matching
the upstream placement. The remaining model-selection difference is material:
upstream uses a searchable popup grouped by provider, with favorites, custom
configs, and per-model downloaded-file actions ([upstream selector](https://github.com/CVHub520/X-AnyLabeling/blob/main/anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.py));
the C++ panel currently offers a flat task-family combo plus quantization and
backend selectors. The current
flat combo is catalog-backed and does not load upstream ONNX/TensorRT configs.
Continue the layout port by keeping the AICore catalog authoritative while
adding task grouping, search, favorite state, exact GGUF model names, and
download-state actions from that same catalog. `AnnotationChat.cpp` already
owns a searchable, grouped `ChatModelPopup` with persisted favorites; inspect
whether its row/popup owner can be generalized before creating a second picker.
The auto-label groups must be derived from AICore catalog task/capability data,
not a second plugin model list. An upstream custom-config action may load only a
GGUF configuration validated by its owning AICore task; ONNX and TensorRT
configurations remain conversion/reference inputs, never runtime models. Each
model-specific control must appear only for the selected task, as the existing
Florence, GroundingDINO, OCR, SAM and WeVisOne controls do. Verify the panel and
popup in both Qt majors.

### 2026-12-02 follow-up: catalog picker and popup reuse audit

The catalog browser now groups the existing `m_models` projection by task,
family and exact filename, with search and persisted per-file favorites. It
also exposes the two existing service pseudo-entries (GroundingDINO API and
Remote Server); those entries route through their existing service owners and
do not create model assets. Selecting a local leaf updates the existing family
and quantization controls, while download and digest verification remain in
the task-owned AICore catalog path. The Qt test now exercises Florence
exact-file selection and both service rows.

The existing `ChatModelPopup` was inspected before keeping this separate
hierarchical browser. Its row contract is a provider-specific string model ID
with `vision` metadata and a two-section favorites/provider layout; the
annotation selector needs task → family → exact GGUF filename, task-specific
selection and service pseudo-entries. Generalizing the chat row would either
discard that hierarchy or replace its provider/favorite interaction owner.
The native `QTreeWidget` therefore remains the smaller owner for the
annotation-specific hierarchy. Per-model download-state/manage actions and a
GGUF-only custom configuration flow remain open.

## Historical type disposition (source cd26942a; superseded by strict migration policy)

This historical table was derived mechanically from 206 source YAML files
(100 distinct `type` values) against the then-live AICore catalogs and plugin
workers. Its `wired`, `composite`, and `served-by-equivalent` labels describe
the earlier compatibility audit, not completion under the current exact
checkpoint migration policy. The following reuse decisions were accepted on
2026-11-01 and are retained for provenance; they do not close source models
now:

1. **Historical YOLO reuse**: the published qYOLO catalog (yolo26/yolov8 det, seg,
   pose, obb, semantic, classify, depth, world, YOLOE, reid, mclip bridge;
   77 variants x f16/q8) is the supported YOLO model set. Upstream
   configs naming other YOLO architectures are served by the catalog
   equivalent; no new YOLO conversions are planned.
2. **Historical SAM reuse**: interactive segmentation is served by the SAM3/SAM2.1
   catalog (point, box and text prompts). Upstream SAM variants
   (`sam_hq`, `edge_sam`, `efficientvit_sam`, `sam_med2d`) share the same
   result contract and are served by the catalog equivalent; text-prompted
   segmentation (`grounding_sam`, `grounding_sam2`) maps to SAM3 text
   mode. No new SAM conversions are planned.
3. **Confirmed missing families**: local `grounding_dino`,
   `dfine`/`dfine_seg` and `florence2` are the genuinely missing model
   families. Each requires the full ladder — P0 first-party converter,
   P1 task contract, P2 cpu/cuda/vulkan numeric gates, P3 picker entry —
   because their architectures need operators outside the current ggml
   set (deformable attention for the DETR families; the Florence-2
   DaViT encoder plus its encoder-decoder language head).
   Corrected 2026-11-29: the deformable-attention prerequisite no longer holds
   for `grounding_dino` / `dfine`. The task-private
   `core/AICore/src/tasks/rfdetr/decoder.hpp` already implements the
   multi-scale deformable cross-attention (`MSDeformAttn`) of the DETR
   decoder, so these two families need a task contract, a first-party
   converter and their own numeric gates, not a new ggml operator. A second
   real consumer may then promote that helper into shared AICore code.
   Refined 2026-11-29: the rfdetr operator is task-private and bound to the
   LWDETR layout (post-LN, 16 heads / 2 points, `rfdetr::Model` tensor
   names); it proves the operator exists in ggml terms, but a D-FINE task
   (pre-LN decoder, FGL/GOID distribution heads, HGNetv2 backbone) still
   needs its own graph, and the sampling kernel is promoted to shared code
   only when `dfine` becomes the second consumer.

Historical summary only: **25 wired, 28 composite, 3 remote/policy, 4 confirmed missing
families, 40 served-by-equivalent** (the 2026-11-28 classification is retained
for provenance; `open_vision` is now superseded by the native-owner
reconciliation at the top of this file).

### Wired through public AICore catalogs

| Source type | Landing |
|---|---|
| `ram` | RAM/RAM++/Tag2Text catalog |
| `rfdetr` | RF-DETR detection catalog |
| `rfdetr_seg` | RF-DETR segmentation catalog |
| `rmbg` | RMBG-2.0 catalog |
| `scrfd` | FaceDetect (buffalo/SCRFD) catalog |
| `segment_anything_2` | SAM 2.1 catalog |
| `segment_anything_3` | SAM3 point/box/text catalog |
| `yolo26`, `yolo26_obb`, `yolo26_pose`, `yolo26_seg` | yolo26 family rows in the yolo catalog |
| `yoloe` | YOLOE text / prompt-free / SAVPE rows |
| `yolov8`, `yolov8_seg`, `yolov8_cls` | yolov8 det/seg rows and the yolo26-cls image-classify contract |
| `yolow` | YOLO-World text-prompted detection (world + CLIP towers) |
| `ppocr_v4`, `ppocr_v5`, `ppocr_v6` | OCR recipes (published f32/f16/q8 families) |
| `doclayout_yolo` | CDLA layout row in the OCR catalog |
| `depth_anything`, `depth_anything_v2` | DA3 / nested AnyView depth catalog |
| `pulc_attribute` | PULC attribute recipe (local F32) |
| `segment_anything` | Interactive point/box segmentation served by the SAM3/SAM2.1 catalog |

### Composite / algorithm types (no new model required)

| Source type | Composition status |
|---|---|
| `botsort`, `bytetrack`, `tracktrack` | Tracking algorithms (yolo-track batch command and the video workflows) |
| `grounding_sam`, `grounding_sam2` | Text-prompted segmentation via SAM3 text mode |
| `yolov5_sam`, `yolov8_sam2`, `yolov5_ram`, `yolov5_resnet`, `yolow_ram` | Detection-to-SAM/RAM/classify compositions of published models |
| `yolov5_sahi`, `yolov8_sahi`, `yolo26_sahi`, `yolo11_sahi` | SAHI-style tiled detection (SlicedDetection implemented) |
| `yolov5_det_track`, `yolov8_det_track`, `yolo26_det_track`, `yolo11_det_track` and the obb/pose/seg `_track` variants | Detection + tracking over published models |
| `segment_anything_2_video` | Video mask workflows (VideoSegmentExporter / video annotation); SAM2 video propagation specifics remain partial |

### Remote / service / policy types

| Source type | Status |
|---|---|
| `remote_server` | RemoteServerClient (upstream protocol) |
| `grounding_dino_api` | Remote text-prompted detection API via the remote channel |
| `cuda` | Configuration placeholder, not a model |

### Confirmed missing families (P0 converter, P1 task contract, P2 numeric gates, P3 picker)

| Source type | Gap |
|---|---|
| `grounding_dino`, `groundingdino_swinb_cogcoor`, `groundingdino_swint_ogc` | Local text-prompted detector: BERT text tower plus a deformable-DETR head; the deformable attention is already implemented task-privately in the `rfdetr` decoder (corrected 2026-11-29), so the open items are the first-party converter, task contract and gates |
| `dfine`, `dfine_seg` | D-FINE dense o2o detector; same deformable-attention implementation (already present, corrected 2026-11-29), then the P0-P3 ladder |
| `florence2` | Local VLM: DaViT vision encoder with an encoder-decoder language head; libmtmd does not carry the architecture, so this is a first-party converter plus task contract, gated on the upstream framework checkpoints |
| `open_vision` | Native AICore OpenVision/CountGD owner with the SAM2.1 composition and public qAnyLabeling picker/batch path. Exact original-checkpoint comparison, backend/quantization gates and complete workflow evidence remain open. |

### Served by catalog equivalent (no conversion planned)

> Historical scope decision, superseded by the approved complete-equivalence
> requirement. The alternatives below do not qualify any original checkpoint,
> source preprocessing, specialized output or composition. Use the dated
> **Complete 204-configuration checkpoint — 2026-12-09** for current source-role
> declarations and explicitly scoped execution evidence.

| Source type | Serving catalog row |
|---|---|
| `yolo11`, `yolo11_cls`, `yolo11_obb`, `yolo11_pose`, `yolo11_seg` and their `_track`/`_sahi` composites | yolo catalog equivalents (decision 1) |
| `yolo12`, `yolov5` family (`yolov5`, `_cls`, `_obb`, `_seg`, `_pose`), `yolov6`, `yolov6_face`, `yolov7`, `yolov9`, `yolov10`, `yolox`, `yolox_dwpose`, `damo_yolo`, `gold_yolo`, `yolo_nas` | yolo catalog equivalents (decision 1) |
| `rtdetr`, `rtdetrv2`, `u_rtdetr`, `rtmdet_pose`, `upn`, `rio_detr`, `deimv2` | detector/pose catalog equivalents (decision 1 scope; revisit only if a task needs their specific heads) |
| `edge_sam`, `efficientvit_sam`, `sam_hq`, `sam_med2d` | SAM3/SAM2.1 catalog (decision 2) |
| `internimage_cls`, `geco` | image-level classification contract served by the yolo26-cls catalog |
| `cn_clip`, `bert` | text-encoder role served by the world/CLIP and mclip bridge towers |
| `clrnet` | lane-specific head; served by the line/wireframe (DeepLSD) workflow until a lane task is gated |

Each confirmed-missing row lands through the same gate ladder: P0
first-party converter emitting GGUFs with pinned SHA-256 digests; P1 task
contract (new task only when no existing public C ABI covers the result
shape); P2 f16/q8 quantization plus the cpu/cuda/vulkan matrix through
`validate_all` with task-specific numeric gates; P3 plugin picker entry.
ONNX Runtime is not an AICore backend: ONNX exports are conversion
inputs, not serving engines. There is deliberately no blanket "automatic
PyTorch/ONNX to GGUF" switch — parity claims require per-task numeric
gates against the upstream framework checkpoint.

### Model hosting audit (catalog download URLs, 2026-11-01)

| Host / repo | Catalog rows |
|---|---|
| HF `Asher-1/relateanything-ggml-full` | 24 |
| HF `Asher-1/LoMa_GGUF` | 23 |
| GitHub `Asher-1/cloudViewer_downloads` releases | 15 (incl. the yolo_gguf_models release: 77 yolo variants x 3 quantizations = 230 assets; OCR; depth; SAM3; GKD; DeepLSD; lingbot) |
| HF `Asher-1/RAM_GGUF` | 9 |
| HF `Asher-1/Trellis2-models` | 2 |
| HF `Asher-1/SAM_3D_OBJECTS_GGUF` | 2 |
| HF `Asher-1/InstantMesh-GUFF` | 2 |
| HF `Asher-1/AnyCalib_GGUF` | 1 |
| HF upstream repos (Qwen, ggml-org SmolVLM, maelic relsgg) | 4 |

The cache/download interface is already uniform and repo-agnostic:
every catalog row resolves through one shared downloader
(`ecvModelDownloader` / `ecvAssetIntegrity`) into the task-owned folder
under `CLOUDVIEWER_DATA_ROOT` with SHA-256 digest verification and
`.cvintegrity` receipts; the plugin never sees the hosting backend.
Migrating the GitHub-release assets to a new HuggingFace repo is a
catalog-owner release action (upload + URL flip; digests are
content-addressed, so flipping URLs cannot silently change weights),
not a code change, and requires HF credentials this repository does
not hold.

## Historical source-family backlog (not current status)

This map moved here from the retired `TODO.md` and predates several landed
ports. Its checkboxes, “missing” labels and dated rollout narratives are kept
for provenance, not as current status. Use the current 204-row ledger and
open-scope index in [UPSTREAM_PARITY_AUDIT.md](UPSTREAM_PARITY_AUDIT.md#current-open-scope-index--2026-12-10)
to determine current state; the former `TODOS2.md` was retired with the old
backlog. No historical “wired” or
“served-by-equivalent” row closes an exact source checkpoint without the
per-config evidence required above.

Current OCR scope (2026-10-17): qOCR keeps its merged workflow; the public OCR
task now also supports the optional direction classifier, all six active source
OCR presets as local F32 recipes, and selected arbitrary polygons as described
in the final section. PP-OCR KIE annotation format is implemented. Corrected 2026-11-28: no OCR
weight is unpublished — the classifier, the CDLA/PPLCNet layout families and the
source presets are published PP-OCR release assets in the catalog with the shared
automatic cache; the dataset/release gates stay with the manifest rows, and the
original-source Paddle comparison rows need a reference interpreter. The following dated OCR
port/accuracy narrative records historical experiments and is not current
acceptance evidence.

- [ ] OCR and document understanding: `ppocr_v4`, `ppocr_v5`, `ppocr_v6`,
  `doclayout_yolo`, PPOCR KIE. Research verdict (2026-09): upstream's
  PaddleOCR choice is confirmed best-in-class for this use case — 2026
  benchmarks rank the PaddleOCR family first among efficient open-source
  OCR engines (PaddleOCR-VL 0.9B beats 235B VLMs on OmniDocBench;
  PP-OCR leads handwriting/multilingual accuracy per-parameter), and the
  source adapters consume exactly the PP-OCR det/rec/KIE pipeline that
  this plugin's sidecar stream already imports/exports. No GGUF or ggml
  port of PP-OCR exists (community deployments use ONNX Runtime; ONNX
  conversions are not an AICore backend). The port is therefore a new
  `ocr` AICore task plus a first-party Paddle → GGUF converter
  (DBNet-style det CNN + SVTR/CRNN rec + FCE layout/KIE heads; all map
  onto existing ggml conv/transformer ops plus the RMBG custom-op
  pattern for fusion), NOT a substitution with a different engine.
  Acceptance gate: typed results — per-box `aicore_ocr_box`
  (quadrilateral corners + UTF-8 transcription + float score + script),
  layout regions (region class + reading-order index), KIE relation pairs
  (typed index pairs + role labels) — with CER/edit-distance accuracy
  gates against the PaddlePaddle reference on pinned fixtures, and the
  full f32/f16/q8 x CUDA/Vulkan/CPU ladder proving end-to-end parity
  before the plugin picker gains any OCR entry (the PaddleOCR toolbar
  entry stays disabled with its official name until then).
  Rollout plan (2026-09): P0 first-party converter
  `core/AICore/tools/convert_paddle_ocr_gguf.py` plus pinned fixtures
  with PaddlePaddle reference JSON (G0: op-level reference match);
  P1 task `core/AICore/src/tasks/ocr/` + `AICORE_MODEL_OCR` + public
  `aicore/ocr_capi.h` (opaque context, extensible options, three typed
  result arrays, release, last_error, common timings, runtime_shutdown
  delegation) with f32 CPU end-to-end CER equal to the Paddle
  reference (G1); P2 f16/q8 via the shared `aicore_gguf_quantize`
  tool and the full 3x3 backend/quant matrix through validate_all
  (G2: matrix green and `test_catalog_dump_urls --json` exposes every
  row); P3 plugin worker/model-bar enable flipping
  `AnnotationTODO_open_paddleocr` atomically with the picker (G3:
  plugin regression plus headless real-inference evidence).
  Progress (2026-09-28): P0 data plane COMPLETE — the converter
  (`core/AICore/tools/convert_paddle_ocr_gguf.py` + the dependency-free
  `paddle_ocr_extract.py` binary parser, since the paddle runtime
  bindings crash on the conversion host) emitted nine GGUFs (det-ch /
  rec-ch / rec-en x F32/F16/Q8_0) from the real PP-OCRv4 checkpoints,
  with the 6623/95-entry recognition dictionaries embedded as
  `ocr.dictionary` and conv kernels folded to block-aligned 2D for
  Q8_0 (`ocr.quant.reshaped`). All nine are published at the new PP-OCR
  release, pinned in `asset_digests.h`, and exposed through the
  catalog-only `aicore/ocr_capi.h` with `test_catalog_dump_urls` and
  `test_catalog_remote_assets` passing. Progress continued
  (2026-09-28): the Paddle reference channel was repaired on the
  conversion host (paddle.inference Config with IR optimization and
  ONEDNN disabled — the static-graph loader crashes there), and
  `core/AICore/tools/export_ocr_graph.py` now emits the authoritative op
  topology (rec: 323 ops, det: 312 ops — one shared op vocabulary:
  conv2d/depthwise/batch_norm/elementwise/hard_swish/hard_sigmoid/
  pool2d/matmul_v2/transpose2/slice/layer_norm/softmax) plus parity
  fixtures (fixed-seed input -> paddle output) at
  `core/AICore/tests/fixtures/ocr/{rec,det}_ch_ref.npz`. The topology is
  embedded in the released GGUFs (`ocr.graph.ops`), the digests were
  re-pinned, and the inference contract is declared in
  `aicore/ocr_capi.h` (18 exported functions: options/context/run/typed
  results/timings/error/shutdown). A dedicated Standard plugin `qOCR`
  (`PLUGIN_STANDARD_QOCR`) now carries a full workspace dialog
  (`OCRDialog`): bilingual Chinese/English recognition model
  selection over the shared script-agnostic detector, F32/F16/Q8_0
  tier choice, digest-verified downloads through the unified
  ecvModelDownloader pipeline into the task-owned `ocr_models`
  cache (exposed as `aicore_ocr_model_cache_dir`), a one-click
  "Use test data" button that stages the official PaddleOCR demo
  image for the selected language, and a results table. The Run
  entry inside the dialog stays disabled until the gates pass, so
  the workspace is usable for staging without faking inference.
  Loading-chain fixes (2026-09-29): the qrc now embeds info.json
  (the missing entry made the plugin load as a blank name), the
  icon was redesigned (document + scan frame + detection box +
  OCR lettering), the Use-test-data demo URLs were replaced with
  verified-live official assets (docs/images/00006737.jpg for
  Chinese, tests/test_files/textline.png for English), and the
  full official PaddleOCR test-image set (55 images, MANIFEST
  with per-file SHA-256) is staged at
  ~/cloudViewer_data/download/sources/ppocr_testdata/ with a
  ready-to-upload ppocr_testdata.zip for the shared test-data
  release (60 official images: 9 pytest test_files, 21 street scenes,
  20 release/2.7 imgs, 5 ch words, 5 en words; MANIFEST carries
  per-file SHA-256); ecvTestDataRepository registration follows once
  the upload lands.
  P1 interpreter status (2026-09-29): `ocr_runtime.cpp/hpp` implements
  the topology-driven interpreter — 20 of the 21 op types are wired
  (conv2d, depthwise via per-channel decomposition, batch-norm folding,
  elementwise with Paddle auto-alignment broadcast, hard_swish /
  hard_sigmoid / swish / relu / sigmoid, pool2d avg/max with adaptive,
  matmul_v2, transpose2, slice (tensor views + metadata-constant
  slicing), reshape2/squeeze2/flatten, concat, softmax, layer_norm,
  scale, dropout, shape, fill_constant) and the CTC greedy decoder plus
  the rec preprocessing are in place. P1 G1 CORRECTNESS ANCHOR REACHED
  (2026-09-29): test_ocr_runtime runs the full 323-op rec graph and the
  full 312-op det graph on CPU and matches the Paddle reference fixtures
  bit-near-exactly (rec f32 argmax-match + maxDiff 2e-6; det f32 maxDiff
  0.000000). Root causes fixed on the way: flatten_contiguous_range must
  merge [start_axis, stop_axis] instead of fully flattening (the embedded
  graph JSON was also stale - strides/paddings were None - so all three
  topologies were re-exported with per-tensor ranks + static shapes and
  the GGUFs re-converted; release digests pending re-upload); the
  numpy->ggml permute must be the INVERSE mapping (ggml scatters, numpy
  gathers); matmul_v2 needs transposed B plus a contract-layout transpose
  on the result; elementwise with axis=1 must place a 1-D bias on the
  channel axis (can_repeat silently accepted a W-axis broadcast when 16
  divides the width); squeeze2 collects in numpy order; nearest_interp_v2
  resolves FPN targets from the concat/add alignment scan (non-integer
  8->15 cases) via ggml_interpolate; conv2d_transpose uses the
  (Cin,Cout,kh,kw) kernel spelling; mul/add/conv/softmax/norm materialize
  non-contiguous views. C API RUNTIME LIVE (2026-09-29): ocr_capi.cpp
  implements the full 18-function contract — context (det/rec weights),
  run(image_view) with det preprocess (bilinear limit-side resize + 32
  align + ImageNet NCHW), hand-written DB post-process (threshold 0.3 +
  4-connected BFS + unclip offset = area*ratio/perimeter), per-box
  bilinear crop -> 48xH rec -> CTC, typed box{quad,text,score,language},
  truthful pipeline timings, thread-local last_error. qOCR Run is
  enabled (QtConcurrent worker, lazy context); the qAnyLabeling
  PaddleOCR toolbar entry is live and hands off to the qOCR workspace
  (plugin-to-plugin code coupling is against the AICore boundary).
  GPU MATRIX UNBLOCKED (2026-09-29): the CUDA/Vulkan segfault root cause
  (host-resident weight tensors mixed into a device graph with no
  scheduling) is fixed with the facedetect ModelLoader pattern: the ocr
  weights wrap both host pools (GGUF meta + folded constants) as zero-copy
  CPU backend buffers (OcrWeights::realizeHostBuffers/tagHostLeafs),
  upload the named weights to a device buffer once per context
  (realizeToDevice), and run through ggml_backend_sched across {gpu, cpu}
  with ggml_set_input on the image leaf; CPU keeps the verified gallocr
  fast path. Backend matrix (f32 probe p50, RTX 3060): rec CPU 220.6ms /
  CUDA 205.8ms / Vulkan 217.3ms; det CPU 381.8ms / CUDA 358.5ms / Vulkan
  356.6ms; accuracy is identical across all three backends (rec maxDiff
  2e-6 + argmax-match, det maxDiff 0.000000), and f16/q8_0 on CUDA keep
  argmax parity at their storage-precision diffs. GPU wall time is
  dominated by scheduler split/copy overhead and per-run host constant
  copies (folded constants stay host-side), so a shape-stable graph cache
  plus device-side constant folding is the measured performance follow-up,
  not a correctness gap. The C API context now owns its backend pair for
  the whole session (the previous code re-initialized a backend per run).
  Image toolkit promoted to common (2026-09-29): fd::Image + the view
  wrappers + cv_resize_linear_u8 now live in src/common/image_utils.{hpp,
cpp} (namespace aicore::img); facedetect keeps a using-shim header (its
  13 include sites unchanged), the two duplicated internal resize kernels
  were deleted, and the ocr task no longer borrows a facedetect symbol —
  that extern declaration had left an unresolved cv_resize_linear_u8 in
  libAICore's dynamic table (a live load-time defect the CPU probe never
  hit because it does not link ocr_capi.cpp); nm -D confirms it is gone.
  Still queued: polygon-accurate unclip for the official det-eval round
  and region/KIE graph loading (typed arrays and catalog already reserve
  them).
  IN-WINDOW OCR + FACE DETECTION LIVE (2026-09-30): the PaddleOCR toolbar
  entry (Ctrl+4) now runs PP-OCR inside this window through the AICore ocr
  C API (AnnotationWorker ModelKind::Ocr; the picker lists PP-OCRv4
  (ch/en) rec families with the det partner resolved per quantization
  through the dependency channel, exactly like the face landmark model);
  each recognized region becomes a text annotation whose description
  carries the transcription with score/language in extra, so
  the existing PP-OCR dataset export round-trips. Detection through the
  facedetect task (buffalo packs incl. the SCRFD det_500m/2.5g/10g
  detectors) was already fully wired (ModelKind::FaceDetect + detector/
  landmark catalog enumeration); the source scrfd entry above is closed
  as functionally aligned with only the standalone bnkps checkpoints
  remaining exact-weights-unsupported. The old qOCR-workspace hand-off
  dialog is gone (test_plugin asserts the entry triggers in-window
  inference and that the picker carries the PP-OCR families).
  UPSTREAM OCR INTERACTION PARITY (2026-09-30): the det post-process now
  mirrors the official DB pipeline — component boundary pixels feed a
  convex-hull minimum-area rectangle, the Vatti unclip expands it
  (area × ratio / perimeter), and the ordered corners are emitted as a
  clockwise quad; rotated text yields genuine quads, and the rec crop
  uses the official get_rotate_crop_image perspective warp. The plugin
  adopts the upstream ppocr_v4 semantics verbatim: label is always
  "text" (description carries the transcription), an axis-aligned quad
  becomes a rectangle (rebuilt from corner 0/2 as upstream) while any
  rotated quad stays a quadrilateral, and the rec gate is the model
  drop_score 0.5 (upstream wires no confidence slider for OCR). Verified
  end-to-end on the dense ppocrv4 scene image. The following checklist is a
  historical implementation snapshot from 2026-09-30; the Skip Det interaction
  was subsequently implemented as the upstream persistent toggle (see the
  current qAnyLabeling parity audit dated 2026-12-11). It is retained as
  provenance and is not the current task ledger.
  (a) skip_detection —
      1. DONE: `aicore_ocr_recognize(ctx, view, quads, count)` lands in
         `ocr_capi.h`/`ocr_capi.cpp` (perspective warp -> height-48 ->
         CTC over caller quads, full-image pixel coords, same result
         ownership/timings).
      2. DONE: `AnnotationWorker` Ocr branch now routes non-empty
         `prompt.rois` through recognize() and emits shapes with
         `sourceIndices` (the existing GKD/SAM3 roi channel — no new
         infer signature).
      3. REMAINING: `AnnotationWindow` — add the `Skip Detection`
         button next to Run (visible for the OCR family), collect the
         selected text shapes' rects into `prompt.rois` +
         `roiSourceIndices`, and in the finished handler update those
         shapes' description/score in place instead of appending.
      4. test_inference: selected-rects path with the real rec GGUF.
  (b) cls direction classifier —
      1. Download `ch_ppocr_mobile_v2.0_cls_infer.tar` (paddle format,
         paddleocr dygraph_v2.0 release); convert with
         `convert_paddle_ocr_gguf.py --role cls` (extractor is generic)
         + `export_ocr_graph.py` for the embedded topology (ops: conv/
         bn/relu/pool/linear/softmax — all already in the interpreter).
      2. Catalog: add role "cls" entries (f16/q8_0/f32) + digests +
         manifest scenario (cls probe gate: argmax label 0/180 on two
         rotated crops).
      3. `ocr_capi.h`: extend `aicore_ocr_options` with
         `cls_model_path` (extensible struct: struct_size already gates
         ABI); `run()` passes each crop through cls when loaded, flips
         180-degree crops before rec, mirroring upstream
         `use_angle_cls` + `cls_thresh=0.9`.
  DET F16/Q8 CONTAINER FIX (2026-09-30): the det head BN's frozen
  variance reaches 1e7, beyond the F16 range (65504) — the previous
  det F16/Q8_0 containers stored Inf there, which zeroed the head and
  made every det quantized run output an all-zero probability map (the
  old det fixture reference was itself a near-zero map from a bad
  preprocessing distribution, so the old "bit-exact" det anchor was
  vacuous). Fixes: the converter keeps any tensor whose magnitude
  exceeds the F16 range in F32 inside quantized containers (GGUF types
  are per tensor); OcrWeights::load now fails loudly on non-finite F16
  values; the det fixture pair was regenerated through the
  paddle.inference reference channel with the OFFICIAL PP-OCR det
  preprocessing (release + manifest anchors updated), and the manifest
  ocr scenarios were split per quantization with honest gates (det F32
  0.01 / F16 0.1 / Q8_0 0.5 sigmoid-domain max|diff|, rec argmax==1
  plus per-quant max|diff|). Verified on the new anchors: det F32
  maxDiff 1.9e-5, F16 0.058, Q8_0 0.348; rec unchanged (F32 2e-6,
  F16/Q8_0 argmax-identical); CUDA matches CPU on all six rows.
  Probe harness (2026-09-29): the pinned rec/det
  fixture npy pairs moved OUT of the source tree into the shared asset
  cache (uploaded to the PP-OCR release, downloaded by
  FetchAICoreTestAssets into <asset-root>/ocr_fixtures); the probe emits
  a single-line JSON verdict (task/backend/max_diff/argmax/p50/p95) for
  the manifest's generic parser, and ocr-rec/ocr-det scenarios with
  structured accuracy gates (argmax==1, max_diff<1e-3) are registered in
  validation_manifest.json. Quantization: q8_0 containers keep matmul-Y
  weights in F32 (CPU mul_mat src1 must be F32; quantization lives on A)
  and the loader dequantizes F16/Q8_0 parameters; remaining q8 CPU edge:
  1x1 conv weights stored as native 2-D need a reshape-registry entry
  (GPU matrix round will unify this). Re-audited 2026-10-07:
  DONE — the Vulkan backend rows for ocr (`validate_all --backend vulkan
  --tasks ocr` runs det/rec/layout x f32/f16/q8_0 to verdict PASS after
  the fixture pin chain was re-anchored to the regenerated cache files),
  and the qAnyLabeling auto-label entry flip (the PaddleOCR toolbar entry
  is live as AnnotationOpenPaddleOCR). Remaining: the q8 CPU 1x1-conv
  reshape-registry edge, the det DBPostProcess parity-fixture gate in
  validate_all (the postprocess itself was rewritten to match paddlex
  semantics), and the rec semantic-divergence follow-up (paddle-anchored
  gate exposes a systematic divergence; 79% exact on 98 valid rows).
  Also DONE (2026-10-08): the fixture pin chain is fully closed — the 15
  regenerated ocr_fixtures/*.npy were uploaded to the
  Asher-1/cloudViewer_downloads `ocr-fixtures` release tag (replacing the
  stale first-generation assets the user had partially uploaded) via the
  GitHub API using the machine's own git credential store, and all 15
  manifest URLs were rewired from the dead `PP-OCR` tag to
  `ocr-fixtures`. A fresh-clone simulation (cache directory removed,
  validate_all re-run) auto-downloaded all fixtures from the release and
  reached verdict PASS 9/9 — every machine now self-provisions the
  fixtures for testing.
- [ ] rec semantic-divergence follow-up (re-baselined 2026-10-08): the
  official ground-truth capture is unusable — the only saved official
  dump (.qoder/tmp/real_official_pp.txt) is a corrupted capture (empty/
  garbage texts) and the 550x345 medal-table source image is gone from
  disk, so the remaining divergence cannot be quantified without
  rebuilding the official comparison baseline (pick a dense-text image,
  run paddleocr, save the per-box gold, re-run the matching analysis).
  Current verified state: our output decodes 98/98 boxes with sensible
  table text, two independent runs agree 100%, and the Vulkan build
  agrees 90.8% with the CUDA build (cross-backend numeric noise on a
  handful of boxes).
- [ ] Vision-language captioning, VQA and document grounding: `florence2`,
  the video description/segmentation providers and chatbot models. Research
  verdict (2026-09): the ggml tensor library itself does not carry a VLM
  layer — captioning/VQA lives in llama.cpp's `libmtmd` (multi-modal
  library, April 2025, mmproj projectors; supports Qwen2-VL/2.5-VL and
  other vision LMs). The viable route is a new `vlm` AICore task that
  vendors llama.cpp core+mtmd pinned to a release whose bundled ggml
  matches (or is patched to) our pinned ggml v0.21.0, wired through the
  task-private cmake pattern; the plugin must not call llama.cpp directly.
  Scope note: libmtmd covers local captioning, VQA and chatbot (remote
  toolbar workflows are implemented by the later service follow-up) but does NOT replicate Florence2's grounding head —
  phrase-to-box labeling stays on the catalog-backed YOLO-World (CLIP
  text) / YOLOE (MobileCLIP/SAVPE) paths, which are open-vocabulary
  detectors, not VLMs, and are already wired. Integrating mtmd is
  therefore an additive caption/VQA capability, not a weight-parity port
  of `florence2` (the same distinction as YOLO26 vs YOLOv8 exact
  checkpoints). The contract before any UI work: session from a catalog
  entry, text prompt plus borrowed image view in, typed text result with
  release, cancellation and stale-generation discard, common timing.
  `grounding_dino`, `grounding_dino_api`, `grounding_sam`,
  and `grounding_sam2` do not have their exact grounding model in AICore.
  VQA is question-answer annotation for image/video content (answers,
  rationales and question metadata). Grounding resolves a phrase to a box
  or mask for referring-expression labels; it needs the text result
  contracts and a review UI rather than ordinary detector boxes.
- [x] RAM / RAM++ / Tag2Text image tagging uses the public tagging catalog,
  per-class thresholds, shared downloader, resident worker and typed results.
  The RAM Options popup exposes `tag_mode`, `delete_tags` and `filter_tags`.
  English filtering precedes translation; delete takes precedence over keep.
  All 4585 paired source labels and 16 option combinations match actual source
  methods. Raw Chinese whitespace is preserved in the vocabulary; saved tags
  are trimmed and deduplicated by the source UI contract. Repeating identical
  normalized tags preserves the reviewed flag; changed or empty results replace
  the tag array. Object geometry remains intact in single-image and batch runs.
- [x] RAM/RAM++ explicitly selects X-AnyLabeling's OpenCV uint8 INTER_LINEAR
  preprocessing in AICore. The original Pillow bilinear/antialias mode remains
  the default for qRAM and legacy callers. The original by-value request ABI is
  frozen; `aicore_tagging_request_v2` and the two v2 entry points carry the new
  mode without changing old callers' storage. The common validation manifest
  has independent same-GGUF PyTorch truth with the actual pinned source input.
- [x] Tag2Text captions reach the document description, editor and sidecar;
  a real Q8 Run-button test verifies saving and reloading the caption. Tag2Text
  is an additional local catalog workflow without an exact X-AnyLabeling model.
- [ ] Exact source ONNX checkpoint equality is still unproven. Same-GGUF
  PyTorch accuracy, backend agreement and source preprocessing do not establish
  identical threshold decisions for independently exported source checkpoints.
  Historical loaded-host latency numbers and earlier Pillow/OpenCV tag counts
  are not current performance or full-precision parity evidence.
- [ ] RelateAnything has no counterpart in X-AnyLabeling-GGML (no adapter,
  config or widget there); its reference is the official RelateAnything-GGML
  (`deploy/demo_webcam.py`, `deploy/render_video.py`) and the standalone
  qRelateAnything plugin. In the workspace it supports selected rectangles or
  the detector stage (objects added as real rectangles; detector chosen from
  the standalone plugin's catalog: YOLOE, YOLO-World, YOLO segment, RF-DETR,
  YOLO detect), the two official
  operating points with every threshold and edge cap in an Options popup,
  custom predicates through the model's text student, the shared edge
  selection, a display-only overlay, and a filter table. Covered by
  `test_qanylabeling_run_path` (real relsgg-vits16plus Q8_0 through the Run
  button: detector stage adds rectangles and an edge selects one of them,
  selected-rectangle flow, custom vocabulary restricts the edges, sidecar and
  checked state, Auto Run refusal, overlay cleared on deletion),
  `test_qanylabeling_relate_options` (operating points equal the
  qRelateAnything presets; popup behaviour), `test_qanylabeling_relation_filter`
  and `test_qanylabeling_canvas`. Real runs cover YOLOE, RF-DETR nano and
  YOLOv8s-worldv2 as the detector. Gaps: video smoothing lives only in the
  standalone plugin; the detector list is not filtered by what is cached;
  Auto Run is refused because the official demos have no batch mode; and
  there is no screenshot-level UI comparison.
- [ ] Image tagging and attributes still open: `pulc_attribute`,
  `internimage_cls`; generic YOLO classification is not these models.
  Research verdict (2026-09): the image-level classification RESULT
  contract already exists — `aicore_yolo_classify_result` is an image-
  level softmax with class names and no geometry, so no new C ABI is
  needed; what is missing is the models. yolo-cls checkpoints cannot
  substitute RAM (Recognize Anything is a ViT-L multi-label tagger over
  a fixed 4,574-tag vocabulary; a closed-set yolo-cls head covers only
  its training classes), nor PULC (per-attribute human-attribute
  classifiers). The minimal route per model: first-party GGUF conversion
  (RAM's ViT image encoder maps onto existing ggml ops; PULC heads are
  small CNNs), catalog rows + digests, and probes that gate top-k
  accuracy against the reference on pinned images across f32/f16/q8 and
  CUDA/Vulkan/CPU — consumed through the existing classify ABI, with the
  plugin storing tags/attributes as sidecar-level fields (never object
  boxes). The manual Classifier toolbar workflow is now implemented (2026-10-17);
  its optional YOLO classification assistant uses trained categories and does
  not supply the missing PULC/InternImage or local VLM graphs. The later
  service follow-up adds arbitrary-category remote VLM classification.
  Rollout plan (2026-09): R0 converter
  `core/AICore/tools/convert_ram_gguf.py` (ViT encoder + tag decoder
  onto existing ggml ops, tag vocabulary carried as GGUF metadata) with
  reference top-k JSON (G0); R1 a `ram` architecture branch inside the
  existing `yolo` task (role CLASSIFY, sharing that task's classify
  postprocess — RAM is the second classify consumer, so no new helper
  and no new ABI) + catalog f32/f16/q8 rows + digests + `ram-topk`
  probe + manifest rows (G1: top-k gate, f16/q8 parity, matrix green);
  R2 plugin consumption over the unchanged classify ABI with
  tags/attributes persisted as sidecar fields only (G2: regression
  green plus a test asserting no object-box representation).
  Progress (2026-09-28): R0 data plane COMPLETE — the converter
  (`core/AICore/tools/convert_ram_gguf.py`) converted the real
  `ram_swin_large_14m.pth` checkpoint (Swin-L encoder + tag decoder) into
  F32/F16/Q8_0 GGUFs with the tag vocabulary embedded as `ram.tag_list`,
  all three published at the new RAM release. Remaining: R1 yolo-task ram
  architecture branch + catalog rows/digests/probe, R2 plugin sidecar
  fields. The ram digests join `asset_digests.h` together with their
  catalog rows so no digest is published without a consumer.
  Current correction: the historical assumption that a softmax classification ABI
  can express PULC is false. PULC uses independent Sigmoid attribute groups with
  strict thresholds/group argmax from original YAML. Source returns a full-image
  rectangle carrying attributes (not a detected object box), replace=True;
  neither single-category flags nor sidecars alone may replace this contract.
  Original graphs reused existing ONNX lowering for isolated F32/F16/Q8 conversion
  and native CPU ggml execution. F32/F16 outputs and all attribute selections pass
  candidate gates; Q8 person/vehicle max errors 0.020849/0.048914 exceed the
  predeclared 0.02 candidate gate and remain FAIL even when attributes agree.
  Receipt: `build_app/Testing/g8-pulc-native-graphs/native-cpu/report.json`.
  This historical OCR test-adapter receipt does not qualify public
  task/API/catalog or complete dataset/release. Subsequent CUDA/Vulkan six-row
  runs pass F32/F16 candidate gates while both Q8 rows fail. Independent
  same-stored-weight ONNX attribution in `stored-attribution/report.json` reports
  original Q8 weight errors 0.02084890/0.04891500 and maximum added execution
  error <=1.55e-6 across three backends; original gates and failures stay intact.
  Later isolated `precision-sensitivity/report.json` keeps 1 person and 2 vehicle
  kernels in F16, retaining 1601536/1568768 Q8 elements. Six candidate rows per
  backend pass (Q8 errors about 0.01444/0.00667). This single-image-selected storage
  candidate does not replace original models; untouched holdout, public ABI,
  catalog and release gates remain open. After freezing it, `holdout-cpu/report.json`
  runs 11 real images excluded from selection: F32/F16 44/44, Q8 only 4/22,
  overall 48/66 FAIL; person/vehicle max errors 0.0855134/0.0764870. Original gates
  and weight SHA remain; per-output/attribute/same-storage errors are retained.
  Calibration-image GREEN does not prove generalization; these images have no
  attribute dataset GT either.
  The real public `attribute` task/C ABI subsequently landed with independently
  owned multi-attribute results and complete raw probabilities; strict
  threshold/argmax stays task-owned. Graph execution moved to `common/paddle_graph`
  shared by OCR/table; feed/fetch metadata went RED->GREEN. Person/vehicle F32/F16
  public ABI passes numeric, attribute, stride, result ownership and live-context
  survival after shutdown on CPU/CUDA/Vulkan. Three
  `pulc-public-holdout-{cpu,cuda,vulkan}/` receipts each remain 48/66 FAIL
  (F32/F16 44/44, Q8 4/22), with original gates/candidate SHA/failures unchanged.
  Public local F32 recipe/cache API, qAnyLabeling picker and worker are connected;
  real basic Run full-image attributes, replace, saving, model switching, stale
  rejection and teardown pass on CPU/CUDA/Vulkan. Maintained F32 C ABI E2E and
  basic table E2E pass on all three; table has no configured layout page. Missing
  local models report cache paths without fabricated downloads; detection
  confidence does not affect attribute thresholds. Public probe added pinned
  source identity/all-attribute gates; a numerically passing attribute-mismatch
  negative case went RED->GREEN. Common runner's local-only catalog precondition
  was fixed with 123 tests passing. Initial six-row CPU receipt is 0/6 FAIL from
  json0/json1 dual-source/bare-metric ambiguity; retain old receipt. Complete json0
  path configuration went RED->GREEN. New
  `attribute-common-runner-*-pathfix/report.json` is 4/6 per backend: F32/F16 pass,
  both Q8 rows still FAIL original 0.02 gate; no asset replacement or relaxed gate.
  Existing `ANYLABEL_INFER` supports attribute TASK/schema/local recipe/cache;
  real isolated-plugin two-model/two-image, confidence-independent attributes,
  missing-model/no-download and invalid-manifest checks pass CPU/CUDA/Vulkan.
  GPU receipts: `shared-owner-acceptance/attribute-batch-{cuda,vulkan}-v2/receipt.json`.
  Official module/consumer rebuild still awaited the original full OCR queue;
  isolated batch success is not release.
  New real-window `shared-owner-acceptance/attribute-ui-lifecycle-{cpu,cuda,vulkan}-v1/`
  passes on all three: two-image Auto Run, in-flight cancel/no-next-image,
  rerun after cancel, source/model stale, real invalid-model worker recovery and
  window destruction during inference. Source/consumer/model SHA remain unchanged;
  no production logic change. This is not live-frame, cross-platform installer,
  official-library or release qualification. Published catalog/digests, independent
  attribute dataset GT, complete live/cancel/UI automation and release A/B remain
  absent. Standard manifest/official runtime stayed intact until the original OCR
  queue ended; local integration does not close publication.
  Later conv112 graph same-SHA/960-main-input/original 3x2x10 release A/B:
  CUDA overall PASS; CPU p95 74.480 -> 85.560 ms (+14.88%) overall FAIL; Vulkan
  third candidate source p95 8.16 versus 2.666369 ms retains original dual-gate FAIL.
  Same-protocol Vulkan tail re-test completed candidate `[0,0,1]` / baseline
  `[1,0,0]` overall FAIL. Candidate attempt 3/baseline attempt 1 actually hit
  external-GPU preflight timeouts, each with only 1/2 fixtures, not measured
  source-speed FAILs. Successful processes do not qualify failed processes;
  baseline veto, original first-round performance FAIL and old receipts remain.
  Latest `conv112-release-vulkan-preflight-recheck-v2/report.json`: both sides
  `[1,1,1]`, overall FAIL. Candidate attempt 1 fixture 0 GPU/source audit qualifies,
  p95 5.31 versus 2.105774 ms exceeds original 5%/3 ms; other sampling has
  preflight timeouts, failed GPU/source audits or incomplete fixtures. Final single
  log 5.35/7.80 versus baseline 4.30/5.03 ms is not complete A/B qualification;
  not all FAILs are attributed to contamination.
  Real current/frozen CPU NVTX ranges pass; measured-CUDA main-consumer selection
  positive/negative cases went RED->GREEN, and three resumed regressions pass.
  Complete raw CPU is 12/12 correct/stable per side with five scenarios/six
  performance FAILs. `llm-cpu-attribution-resume-v2.json` audits 12 rows/720 measured
  runs: original artifact identity, comparable inputs/outputs and complete
  per-process samples pass; retain six original failures, six tests RED->GREEN.
  Haswell compilation/ISA/OpenMP agree; 232/69 llama/mtmd sources are identical,
  only DW bias differs among 69 CPU files. This does not prove whole-chain or
  performance equality. Original frozen 3x2x10 single-row 256M Q8 A/A
  `llm-cpu-frozen-aa-resume-v1/` PASS is diagnosis only, not a baseline replacement.
  Complete post-AA CPU A/B finished 12/12 correct/stable per side, retaining three
  performance FAILs: 500M newspaper Q8/F16 decode p50 +11.08%/+6.60%, 256M
  newspaper Q8 e2e p95 +5.20%. `llm-cpu-complete-post-aa-attribution-v1.json`
  audits 720 samples/artifacts/compiler flags successfully; original three and old
  six FAILs remain, not CPU release PASS.
  `llm-cpu-complete-flags-closure-v3.json` extends source audit:
  scheduler/alloc/threading bytes and Haswell/ggml-base flags match; AICore
  AVX2/frounding-math/macros/direct dependency closure differ. Two per-module
  negative cases went RED->GREEN, total 8/8; no performance causality proven.
  Host perf paranoid=4 rejects unprivileged CPU sampling; system permissions were
  not changed. Later `llm-flags-{control,frozenopts}-ab-v2/report-cpu.json` has
  two three-row rounds, original frozen baseline/3x2x10, total 360 measured runs;
  both sides correct/stable, artifacts unchanged. Same-current-link-closure rebuild
  of llm/paddle_graph/attribute TUs changes only CXX_FLAGS, not macros/includes.
  Control retains five performance FAILs; frozen flags retain two 500M Q8/F16
  decode p50 FAILs +8.65%/+6.11%. Both attribution audits and 46 before/after
  protections PASS; three assembly/baseline protection behaviors RED->GREEN.
  Flags changes did not close original gates; production flags stay intact and
  partial diagnosis is not complete release or causal repair. Isolated builder's
  shell `\$ORIGIN` escaping defect separately went really RED->GREEN with a
  side-loaded `.so`; 10 analyzer/assembly and two baseline protections PASS.
  `llm-origin-probe-v3/standalone-cpu.json` passes real CPU inference without
  LD_LIBRARY_PATH, qualifying independent loading only, not replacing v2 receipts.
  Original OCR 168-scenario runs on both backends finished, still FAIL. Vulkan
  execution identity unchanged; seven failures cover tiny Q8
  rec/label/XFUND/orientation, tiny F16 label, public/heldout en Q8.
  `passes_source_gt_gate=0` means candidate-source GT delta exceeds 0.005, not source
  quality veto; CER improvements do not offset WER regressions. Tiny F16 label
  hmean/e2e CER/e2e WER deltas are 0.005540/0.006178/0.009804; tiny Q8 label
  WER/e2e WER 0.009804, XFUND Q8 WER 0.018738, public/heldout en Q8 WER
  0.006834/0.006208; all FAILs remain. Complete metrics and correction of historical
  attribution were in the retired `OCR_RELEASE_GATES.md` ledger (git history); the
  live gates run as the structured `validation_manifest.json` OCR rows. Both orientation failures are text
  equality, not angle/score/rotation; wrapper rc=0 does not bypass failures=2.
  Tiny Q8 rec four fixtures complete, stored max_diff=1.317e-5, but benchmark
  still rejects original source max_diff/argmax; non-release audit=0 alone does not
  explain rc=1. Quantization diagnostic/benchmark gate inconsistency remains
  unchanged with original FAIL. CUDA identity-change veto remains.
  `owned-validation-continuum/` official rebuild, three contracts and three-backend
  attribute e2e/batch/UI, table, pool now all rc=0; pool CPU 40/40, CUDA/Vulkan
  80/80 each, zero failures. Official-library SHA `7b5b28b7...`, frozen-library and
  standard-manifest protection pass; complete=true marks listed steps only,
  all_six_tasks_complete=false. Real table demo/OCR passes do not cover explicitly
  unconfigured optional layout-page composition.
  Official Vulkan `conv112-release-formal-vulkan-v3/report.json` finished overall
  FAIL: candidate `[0,0,1]` / original frozen baseline `[0,1,0]`, 2/2 fixtures per
  process, all main-input audits qualified. Baseline attempt 2 p95 6.43 versus
  source 3.277795 ms; candidate attempt 3 p50 5.76 versus source 2.430157 ms,
  absolute differences 3.152205 / 3.329843 ms, both exceed original 5%/3 ms.
  Not preflight timeouts; successful processes/aggregate fields do not offset
  failures, artifact/model protections pass. Later loader forensics confirm v3/v4
  cross-side loading: current `.so` imported as test baseline and runner symlink
  resolution returned current probe; original frozen ggml lacks current probe's
  DW bias API. Adjacent-module/resolved-path real REDs remain. Finally only original
  probe bytes and owner modules per side are copied;
  `conv112-original-consumer-green-v3.log` passes real CPU loading without frozen
  rebuild/symbol insertion. v5
  `conv112-release-formal-vulkan-v5-original-owner/report.json` has candidate
  `[0,0,0]` / baseline `[0,0,1]`, 2/2 fixtures per process, main audits qualified,
  still overall FAIL: baseline third-process p95 5.39 versus source 2.225544 ms,
  absolute difference 3.164456 ms; original dual gate/baseline veto remain.
  Original baseline probe SHA `0be29828...` unchanged; v3/v4 are not called qualified
  original-baseline A/B.
  The initial `llm-raw-formal-ab-v1/report-cpu.json` remains INCOMPLETE:
  rc=77 because its independent source tools were unavailable. The later
  `llm-raw-formal-cpu-ref-v2/report-cpu.json` completes both sides' 3x2x10
  samples, but 256M Q8 decode p50 97.441397 -> 104.047370 ms still fails
  (+6.7794%, +6.606 ms). Selected CUDA `llm-raw-formal-cuda-ref-v3/report-cuda.json`
  passes three rows at revision `e659cd3b`, not the original full release.
  Independent source tools do not replace the frozen performance baseline.
  Official public lifecycle `owned-yolo-formal-lifecycle-v1/` PASSes all three
  backends; `yolo-owner-formal-oracle-cuda-v1.log` current official CUDA module
  owner oracle rc=0. These passes do not withdraw original independent-checkpoint
  Q8 0.02 gate. Orientation same-stored-weight exporter real negative case went
  RED->GREEN; OCR owner suite was 75 PASS before new native method. Additional
  native original text gates actually FAIL on three backends.
  `orientation-stored-{cpu,cuda}-v1/` and
  `orientation-native-{cpu-red-v2,cuda-red-v1,vulkan-red-v1}.log` localize inverted
  word_1 (index=1): independent source=LNIO, stored Q8/native=LNIOF, two repetitions
  agree, native-stored adds no text mismatch at .9 gate. Unrotated threshold=1 text
  is not compared with .9 truth. This fixture's storage attribution does not prove
  all-page or release acceptance; original text FAIL remains.
  Complete raw CUDA candidate is 12/12, frozen baseline four text rows FAIL, and
  500m newspaper F16 e2e p95 +5.71% makes overall FAIL. Initial four measured
  profiles failed JPEG decoding; after Qt plugin path fix, external GPU load
  rejected insertion before task start and OCR was restored.
  `owned-measured-profile-pluginfix-wait/status.json` automatically waits for idle
  then samples serially without official rebuild. Subsequently four probes succeed,
  four routes still FAIL with 0 kernel nodes per range (522 same-thread APIs each);
  host Nsight default graph granularity does not capture nodes. Later four
  node re-sampling probes/routes in `owned-measured-profile-nodefix-wait/` are
  8/8 PASS, all 40 256M ranges have main-consumer kernel/same-thread API; resumed
  real regression 4/4 PASS in `llm-measured-nodefix-resume-v1.log`. Retain old
  failures and profiling-only boundary, without disabling production Graphs.
  Corresponding 500M re-sampling in `owned-measured-500m-nodefix-wait/` finished:
  four probes/routes 8/8 PASS, another 40 measured ranges pass same real regression.
  Original external-GPU rejection remains and OCR restored. F16 current/frozen
  main GEMM h1688/s1688 is visible; instrumented latency never enters release,
  qualifies other models or withdraws original CPU/CUDA FAILs.
  Isolated 0019 pool AVG 80 GREEN; pre-official-rebuild CPU 40/40 and Vulkan 80/80
  PASS, CUDA 80/27 FAIL. Independent YOLO26 GGUF->checkpoint injection verifies
  204 mappings; Q8 score error remains 0.14595002 above original 0.02. Original
  assets stay; weight-quantization attribution is neither all execution error nor
  release closure. Public CPU mode 1
  `yolo-quantization-execution-cpu-resume-v3.json` retains Q8 same-weight added
  error 0.02269834, independent-checkpoint total 0.12325168, original 0.02 FAIL.
  Backend-selection/independent-error-recording real tests RED->GREEN, three pass.
  Six GPU rows in `yolo-quantization-execution-{cuda,vulkan}-resume-v4.json`
  complete F32/F16 PASS; Q8 CUDA same-weight error 0.18532050, total 0.18347186,
  four missing boxes; Vulkan 0.00550228/0.15145230 with five matching boxes.
  Both original overall gates FAIL, ten repetitions stable, asset SHA unchanged.
  Missing CUDA boxes are not storage-only error. Current sources expand Q8 to F16
  on host for both GPUs. Idle-slot scope receipt
  `owned-yolo-q8-optrace-llm-scope-v1/coordinator-2/llm-cuda-arithmetic-scope.log`
  finished 11/11 PASS, 0 changed elements; not original LLM text/p95 qualification.
  First optrace assembly exit 77 remains; module-adjacent executable
  `owned-yolo-q8-optrace-resume-v2/coordinator-1/` completes two items 162/162,
  0 null, first diagnostic exceedance CPU->CUDA op61, Vulkan->CUDA op149, both
  rc=1, not public-library qualification.
  New public ABI lifecycle `owned-yolo-q8-public-lifecycle-v1/`: CUDA cold Q8 five
  boxes, Q8 one box after F32/F16 switching, still one after context recreation;
  twelve stable rounds per context, Vulkan PASS. Same test with IGEMM disabled
  PASSes, producing cache-path RED. Maintained CUDA plans never consumed task's
  plan_owner_id; ordered `0020-acv-cuda-igemm-plan-owner.patch` adds owner checks
  and NHWC invalidation, CUDA/combined only; original official tree read-only
  apply --check passes. `yolo-igemm-owner-candidate-v1/` four-chain
  forward/reverse/idempotent replay and single-TU compilation pass. Original link
  lacked 80 objects; full isolated CUDA backend rebuild from verified combined
  replay/pinned llama parent inherits original ISA/Graphs/arithmetic. Build succeeds,
  final module SHA `4b6ad3c8...` and unchanged protection verified; same oracle
  SHA `900a4a2f...` assembled RED/GREEN.
  `owned-yolo-igemm-owner-green-v1/coordinator-3/` completes real oracle RED rc=1
  -> GREEN rc=0, CUDA/Vulkan public model-switch/context-recreation PASS; later
  identical CPU lifecycle in `owned-llm-flags-attribution-v2/coordinator-1/` PASSes,
  covering three backends. First two rejected insertions and restoration remain.
  `yolo-quantization-execution-cuda-ownerfix-v5.json`: Q8 five boxes match, ten
  stable repetitions, added same-weight score error 0.0021265149, independent
  checkpoint total 0.1480765343 still exceeds original 0.02, FAIL. Asset/runtime SHA
  unchanged; orchestration success is not accuracy PASS. Isolated module includes
  0019 but never replaces official pool gate; models/original gates/official or
  frozen artifacts untouched, all original failures retained.
  This round's source checks pass 913/913 C ABI, strict plugin boundary,
  17 source-owner contracts, 123 runner tests and 197 L1/L2/L5 items. Public
  attribute incorrect-reference negative re-run PASS, inputs unchanged:
  `shared-owner-acceptance/attribute-probe-resume-v3/`; not official-consumer or
  release qualification. Frozen release CPU F32 three processes have five stable
  matching boxes but score error 0.1101961732 each; original accuracy gate rejects
  normal execution, not loader/missing attention API, and performance veto stands.
  No Q8 single-tensor transient F16 restoration passes original gate; best
  `op.109.w` max score error 0.03684449196 still FAIL.
  `yolo-q8-single-tensor-sensitivity-resume-v1.json` retains per-round Q8 baseline
  restoration/asset SHA; fixed single-image diagnosis writes no model and does not
  replace native/holdout/release. Specified tensor restoration/unknown-name rejection
  two real tests RED->GREEN; three `op.109.w` pairings
  `op.110.w/op.107.w/op.20.w` errors 0.04792762/0.08504459/0.08508769 still FAIL.
  User chose original frozen baseline only; original release veto remains, no new
  substitute baseline. Original Linux L3 schema 16 PASS/1 FAIL remains. Actual
  PLUGIN_STANDARD_QMULTIVIEWRECON=OFF; after original queue completion normal
  enable/build succeeds in the consumer `{configure,build}-v1.log` pair.
  `automation-l3-schema-formal-green-v1.log` now 17/17 PASS, no skips, not
  cross-platform installer/packaged GUI L4. Official PA100K archive SHA pinned:
  `65e2ab37519aacf307c8c0ce04c6ab8edac3b4199e0448d4de625cfd60cd5cc0`.
  `pulc-pa100k-gt-v1/` extracted 10000 val/10000 test images and 26-dimensional GT,
  without training-set consumption. Download/old-path-overwrite rejection/GT
  preparation/path-traversal negative and public CPU two-image raw-three-quantization
  regressions pass. `pulc-pa100k-val-cpu-v1/report.json` completes 10000 val images:
  F32 10000/10000 PASS, max 3.93391e-6; F16 9969/10000, max 0.00992972 passes
  probability gate but 31 attribute-mismatch images still FAIL; Q8 2707/10000,
  max 0.27434349 still FAIL. Source/model/runtime/GT SHA unchanged; per-image/
  per-attribute GT counts remain; individual attribute improvements do not offset
  regressions or alter gates. Independent 10000-image test
  `pulc-pa100k-test-cpu-resume-v2/report.json` also completes: F32 10000/10000 PASS,
  F16 9955/10000 with 45 attribute-mismatch images, Q8 2497/10000 max 0.34178510
  still FAIL. Two splits 20000 images/60000 rows complete/stable; four receipt
  audit tests RED->GREEN. Original Q8 probability failures 7275/7480 images equal
  storage-error failure counts; max added same-weight execution error
  3.40e-6/3.87e-6. All per-attribute GT counts remain, no calibration/training/
  asset replacement/post-hoc gates. First loader failure remains; dataset diagnosis
  is not official/three-backend/release performance qualification. User must apply
  for VeRi access; vehicle dataset GT stays open. RAM is now owned by independent
  `tagging` task, not the old YOLO-branch plan.
- [ ] Other detection/pose/lane architectures: `damo_yolo`, `gold_yolo`,
  `yolo_nas`, `yolov6`, `yolov6_face`, `yolov7`, `yolov9`, `yolov10`,
  `yolo12`, `yolox`, `rtdetr`, `rtdetrv2`, `u_rtdetr`, `dfine`,
  `dfine_seg`, `deimv2`, `rio_detr`, `rtmdet_pose`, `upn`, `clrnet`,
  `yolox_dwpose`, and the source YOLOv5/YOLO11 checkpoint families. This
  includes `yolov5`, `yolov5_cls`, `yolov5_det_track`, `yolov5_obb`,
  `yolov5_ram`, `yolov5_resnet`, `yolov5_sahi`, `yolov5_sam`, `yolov5_seg`,
  `yolo11`, `yolo11_cls`, `yolo11_det_track`, `yolo11_obb`,
  `yolo11_obb_track`, `yolo11_pose`, `yolo11_pose_track`, `yolo11_sahi`,
  `yolo11_seg`, `yolo11_seg_track`. Exact weights unsupported: none of
  these checkpoint families exist in the AICore catalog and none may be
  substituted silently. The task-level semantics (HBB, OBB, pose,
  segmentation, SAHI slicing, tracking) already have catalog-backed
  equivalents through YOLO26/YOLOv8/RF-DETR workflows, so a port of any
  given checkpoint is a catalog addition (new GGUF + digest + manifest
  row + probe) inside the existing `yolo`/`rfdetr` tasks — not a new
  plugin surface. Lane detection (`clrnet`) additionally needs a lane
  point-sequence result type that no AICore contract expresses yet.
  Rollout mapping (2026-09): DETR-family (`rtdetr`, `rtdetrv2`,
  `u_rtdetr`, `dfine`, `dfine_seg`, `deimv2`, `rio_detr`, `upn`) ->
  `rfdetr`/YOLO26 detection roles; CNN detectors (`damo_yolo`,
  `gold_yolo`, `yolo_nas`, `yolov6/7/9/10/12`, `yolox`, YOLOv5/YOLO11
  families) -> YOLOv8/YOLO26 detect/segment/pose/OBB roles;
  `rtmdet_pose`/`yolox_dwpose` -> POSE role (COCO-17 skeletons only —
  whole-body 133-point skeletons stay exact-weights-unsupported);
  `yolov8_obb` -> OBB role; `grounding_*` -> WORLD/YOLOE
  open-vocabulary roles; `yolov8_cls`/`internimage_cls` -> CLASSIFY role
  (RAM covers the multi-label tagging use case). The later public attribute task
  expresses `pulc_attribute` as independent Sigmoid attribute groups; it cannot
  map to single-category CLASSIFY flags.
  Every enabled mapping must cite its catalog row;
  unmatched official entries keep their names disabled with TODOs,
  and `clrnet` stays exact-weights-unsupported until a polyline typed
  result exists.
- [ ] Source YOLOv8 classification, pose, and OBB checkpoints
  (`yolov8_cls`, `yolov8_pose`, `yolov8_obb`) lack matching AICore catalog
  weights. Verified (2026-09-29): the contract side is fully reusable
  already — the `yolo` task implements the pose/obb/classify semantics
  (loader head checks + typed `aicore_yolo_pose/obb/classify_result`),
  and the plugin enumerates those tasks from the live catalog — so this
  TODO is purely a weights-publication round (convert the checkpoints
  with the upstream ultralytics-ggml converter, publish GGUFs, add
  digests + manifest rows + probes); no plugin or task code is missing.
  The YOLO26 equivalents (`yolo26_cls`, `yolo26_pose`,
  `yolo26_obb`) are separate checkpoint families already wired in the
  plugin; exact-weight parity for the YOLOv8 heads remains a catalog
  addition gated on published GGUFs.
- [ ] Source `yolow_ram` exposes one composite YOLO-World + RAM run. The
  underlying chain is now available in the worker: YOLO-World detections can
  be followed by per-box RAM tagging, while standalone RAM and YOLO-World
  runs retain their source-compatible behavior. The real combined-run test
  now covers integer crops, description persistence, undo/redo, stale-result
  rejection and shared `tag_mode`/`delete_tags`/`filter_tags` semantics.
  A dedicated source composite picker/configuration, its default detector/RAM
  pair and exact source checkpoint equality remain open.
- [x] Interactive SAM labeling is functionally covered by AICore SAM3 point,
  box, and text prompts. Exact upstream weights remain future work:
  `segment_anything` (SAM 1), `sam_hq`,
  `sam_med2d`, `mobile_sam`, `edge_sam`, `efficientvit_sam`, `geco`.
  AICore SAM3 does not load these exact weights or preserve their specialized
  preprocessing/output behavior.
- [x] Monocular depth labeling is functionally covered by AICore DA3. It
  replaces the upstream Depth Anything v1/v2 labeling role when a DA3 GGUF is
  selected. Exact `depth_anything`/`depth_anything_v2` checkpoints and their
  source preprocessing remain unsupported until matching AICore GGUF contracts
  exist, so exact-weight parity remains a TODO.
- [x] Source RMBG v1.4 (`rmbg_v14.yaml`) has no matching catalog weight;
  the plugin uses catalog-backed RMBG-2.0 for the corresponding workflow.
  Confirmed status (2026-09): the AICore `rmbg` task owns a BiRefNet-based
  RMBG-2.0 graph with pinned f32/f16/q8 catalog GGUFs
  (`rmbg_f32/f16/q8.gguf` in `asset_digests.h`) and a proven custom-op
  fusion path on every backend, so RMBG-2.0 is the deliberate
  catalog-backed substitute for the v1.4 *workflow* (foreground matte →
  editable polygon), not a weight-parity port. RMBG-2.0 is a different
  architecture (distinct input normalization and output head), so its
  foreground polygons are not pixel-comparable with a v1.4 run; the
  model picker exposes only the catalog-backed RMBG-2.0 entries and a
  v1.4 GGUF stays "exact weights unsupported" until AICore publishes
  one.
- [x] Source `scrfd` configurations are functionally aligned (2026-09-30):
  the facedetect task already publishes every buffalo pack — buffalo_sc
  carries the SCRFD det_500m detector, buffalo_m det_2.5g,
  buffalo_l/antelopev2 det_10g — and the plugin's ModelKind::FaceDetect
  worker path enumerates those packs from the catalog
  (`aicore_facedetect_detector_model_*`), runs
  `aicore_facedetect_detect_image`, and emits face rectangles + 5
  landmarks. Porting the standalone `scrfd_10g_bnkps`-style checkpoints
  (different landmark counts) stays exact-weights-unsupported until
  AICore publishes them.
  bnkps PUBLISHED (2026-09-30): the standalone `scrfd_10g_bnkps` pack
  is now part of the facedetect catalog. `convert_scrfd_onnx_gguf.py`
  (first-party, graph-driven) emits the ONNX topology as the facedetect
  KV graph — node specs keyed by ONNX output names, sanitized to flat
  identifiers, Transpose perms as `pm=`, weights verbatim-F32 — so the
  runtime replays it metadata-driven with ZERO C++ changes (same
  interpreter as buffalo_m/sc). Verified on a real image: 6/6 faces
  match the buffalo_m baseline, 5-point landmarks finite, run-to-run
  stable (test_facedetect_detect_only, ctest `capi;model;validation`).
  Catalog rows + digests + release upload + `facedetect-bnkps` manifest
  scenario landed; the plugin picker lists them automatically through the
  detector catalog enumeration. Renamed to per-tier assets
  `scrfd_10g_bnkps-f32.gguf` / `-f16.gguf` (F32 verified: 6/6 faces, sum
  parity with f16 to 2.5e-5; the F16 container keeps 1-D biases/scales at
  F32 because the CPU binary-op kernels reject f32+f16 operands). A Q8_0
  tier is NOT published: the Q8_0 block quantizer requires 32-aligned
  axes that the SCRFD 1x1 conv weights (e.g. 56x88) do not satisfy, and
  the facedetect conv path has never consumed quantized weights — a
  quantized-conv verification round would be needed first. Landing notes: spec node names must be
  the ONNX OUTPUT names (not node names), gguf-py reverses shapes on
  write (pass ONNX-shaped arrays), and ints arrays land as INT32.
- [ ] `open_vision`: the native AICore owner and picker path are now present;
  `open_vision_fsc147.pth`, the SAM2.1 encoder/decoder roles and the
  `bert-base-uncased` source role are recorded in the source-asset and model
  manifests. The composed owner still needs independent original-checkpoint
  numeric comparison, all declared backend/quantization rows and complete UI
  lifecycle evidence before this configuration can be marked complete. This
  replaces the stale “confirmed-missing local family” conclusion without
  relaxing the acceptance gate.
  (remote_server was previously listed here but is fully landed — see the
  remote-server parity entry below.)
- [x] OCR fixture pin-chain repair (DONE 2026-10-08): the 15 regenerated
  ocr_fixtures/*.npy were uploaded to the `ocr-fixtures` release tag via
  the GitHub API (git credential store credentials), replacing the stale
  first-generation assets, and all manifest URLs were rewired from the
  dead `PP-OCR` tag to `ocr-fixtures`. Fresh-clone simulation (cache
  removed, validate_all re-run) auto-downloaded every fixture and reached
  verdict PASS 9/9 — every machine now self-provisions the fixtures.

### 2026-12-02: Catalog-derived upstream model picker

`AnnotationWindow` now exposes a searchable task → model-family → exact-GGUF
picker alongside the embedded model panel. It projects `m_models`, which is
already populated from public AICore catalogs and task-owned presets; it adds
no plugin-side model inventory. Search covers task, family and filename,
favorites persist in `QSettings`, and choosing a leaf selects its exact GGUF
quantization in the existing panel. The added plugin test exercises a Florence
exact-file search and selection. Formatting, diff-whitespace and translation
XML checks pass; the Qt5 window test and actual Qt6 source compilation remain
pending. Model download and integrity verification still use the existing
task-owned catalog path when inference starts. A per-model download-state or
manage-files action remains open, as does any GGUF-only custom configuration
workflow. ONNX and TensorRT runtime model loading remains out of scope.

### 2026-12-02 picker build and source-boundary checks

This follow-up supersedes the earlier description of a flat-only selector.
The current dialog projects the existing catalog-backed model records into
task → family → exact GGUF rows, with search, persisted favorites and the two
existing service entries. Its Qt test now checks exact Florence selection,
both service routes, task-specific controls, and that every selectable local
row is GGUF with no family/file collision across tasks. Qt6 build and test
pass. Qt5 build passes; the heavy plugin-window test is still running its
cached-model path. The catalog count is deliberately not presented as upstream
checkpoint coverage: the 204-config / 91-type exact migration inventory above
remains open. The previous chained `QStringBuilder` expressions in the picker
also caused a Qt5 compile error and a Qt6 runtime crash; explicit `QString`
appends now build on both majors and the Qt6 picker test passes.





### 2026-12-02 picker validation correction

The updated picker-window assertions now pass on Qt5.15.2 and Qt6.4.2. Qt5
uses a fresh isolated data root, so the catalog, exact Florence GGUF selection,
two service routes and task-control assertions run without loading the local
VLM cache. The separate Qt5 run with a downloaded vision model timed out at
1200 seconds inside AI Describe and returned no assertion verdict; it is not
counted as a picker failure or a pass for the VLM path. Per-model downloaded
state and file-management actions remain open under AICore catalog/cache
ownership. The detailed receipt is
build_app/Testing/parity-continuation/model-port-inspection/reuse-compatibility-v68/v69/qanylabeling-picker-tests.json.


### 2026-12-02 live upstream scope and local-cache picker correction

The live official README lists task categories for classification, detection,
instance and semantic segmentation, pose, face, tracking, rotated detection,
depth, relations, Segment Anything, matting, proposals, tagging, OCR, layout,
document parsing, vision foundation models, VLM, lane detection, counting and
grounding. Its current updates include SAM 3.1 video, RelateAnything,
multi-task attributes, Unlimited-OCR-2 and WeVisOne-VL. See the
[official task matrix](https://github.com/CVHub520/X-AnyLabeling/blob/main/README.md)
and its
[custom model/backend guide](https://github.com/CVHub520/X-AnyLabeling/blob/main/docs/en/custom_model.md).
The pinned fork inventory remains
[52017c6 models.yaml](https://github.com/Asher-1/X-AnyLabeling-GGML/blob/52017c623014d5c8f23bce90761d9f1df9a8a9e1/anylabeling/configs/models.yaml).
Neither the official category list nor AICore's aggregate catalog-row count
proves every source checkpoint has been migrated; exact checkpoint coverage
remains the 204-config / 91-adapter ledger above.

The ACloudViewer picker now includes a `Local cache` column with service,
unavailable, convert-locally, not-cached, cached and invalid-cache states. It
reuses the existing AICore-owned cache path and `ecvAssetIntegrity`; opening the
dialog performs only cheap checks and never hashes a multi-GB weight. Its
tooltip explicitly distinguishes those checks from the pinned SHA-256 digest
verification performed by the shared downloader during fetch. Search,
task/family/exact-GGUF selection and favorites remain backed by the same
catalog-derived records. The official source also offers custom YAML loading
and delete controls, but those are not copied as arbitrary model loading or
plugin-owned cache deletion: an AICore task owner must first define GGUF
conversion, dependency closure and safe deletion ownership.

Verification correction for this exact source revision: Qt5 plugin build and
isolated picker/window test pass. Qt6 syntax-only checks pass, but the available
Qt6 build tree is an isolated parity project without the qAnyLabeling target;
the earlier Qt6 picker test predates the cache column and does not close the
Qt6 integration gate.

The full frozen Grounding Vulkan matrix is still 21/23, with the two stable
`max_box_error_px=2` failures against the unchanged `<=1` limit. A current
focused two-attempt recheck is retained at
`build_app/Testing/parity-continuation/model-port-inspection/grounding/common-v77-focused-vulkan-recheck/validation-vulkan.json`.
The apparent `Vulkan0` skip in tokenizer logs belongs to the vocabulary-only
BERT handle: production Grounding sessions acquire the requested Vulkan lease,
and the SAM2 composition reports `Vulkan0`. No numeric root cause is proven;
keep the two failures open and do not relax the gate.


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

The regenerated inventory has 22 exact source-checkpoint declarations out of 204
configurations / 91 adapters. Declarations do not establish completed
consumer/UI/backend/release acceptance: `complete_upstream_parity=false` and 204
missing qualified consumer bindings remain. Earlier detection-only descriptions
of unimplemented D-FINE segmentation are historical and superseded by this
checkpoint.

## D-FINE complete backend checkpoint — 2026-12-03 (v140)

The fixed runtime now passes the complete 23-scenario matrix on CPU, CUDA
and Vulkan: eight detection scenarios and fifteen segmentation scenarios for
N/S/M/L/X, with 46 successful independent process attempts per backend.
All reports retain the original count/rank/score/box/mask limits, empty
failures and unchanged runtime/probe/manifest/runner artifacts. The resolved
devices are `cpu`, `CUDA0` and `Vulkan0`; minimum segmentation mask IoU is
0.99990485 / 0.99973126 / 0.99982735 respectively (limit 0.99).

Two owner-level fixes were necessary. Folded constant uploads and the
ReduceMax identity tensor now carry `ggml_set_input`, preventing the Vulkan
scheduler from leaving a view's base unallocated. The existing strict-F32
matrix-product hint prevents GPU operand downconversion from changing
low-confidence TopK/NMS membership. No backend skip, numeric-limit change or
application ONNX/TensorRT dependency was introduced.

The earlier v130 CUDA report resolved CPU in all 23 rows and is explicitly
invalid as CUDA evidence. v136 repaired allocation but still failed all five
low-threshold segmentation cases on each GPU; those failed records remain.
The probe now rejects a requested/resolved backend mismatch. The final receipt
is `build_app/Testing/parity-continuation/model-port-inspection/dfine-seg-v140/final-acceptance.json`.
Dataset accuracy, native Windows/macOS, publication and controlled performance
acceptance remain separate open gates.

## YOLO11s local exact-source checkpoint — 2026-12-03 (v188–v191)

Three local `yolo11s-source` F32/F16/Q8 recipes now use the existing YOLO
GGML owner. The offline producer maps all 87 official learned convolution
groups; all 175 F32 tensor readbacks are bit-exact. Two shared source assets
and six manifest scenarios cover nine rows per backend. Download URLs are
empty and labels explicitly say acceptance pending. Published metadata is
unchanged; the application gains no ONNX inference dependency or model table.

The initial CPU source gate passes 8/9. Q8 low-threshold output has 28 boxes
versus 26 upstream; same-weight diagnostics isolate weight-storage and native
Q8 arithmetic effects without qualifying the failure. Fresh CPU/CUDA/Vulkan
runs use the repaired manifest/sample-catalog identity check. Tracking and
SAHI configurations sharing these weights still require separate acceptance.

Evidence: `build_app/Testing/parity-continuation/model-port-inspection/`
contains `yolo11s-v188-source/`, `yolo11s-v190-build/` and
`yolo11s-v190-source/`. See the v188–v191 audit checkpoint for numeric details.

## YOLO26s published-model reuse checkpoint — 2026-12-03 (v194–v198)

The existing published YOLO26s F32/F16/Q8 models and native graph now have
one pinned offline source asset and six common-manifest scenarios, expanding
to nine source rows per backend. All 102 learned convolution groups match
uniquely within BN-fusion rounding; this is not bit-exact weight identity.
No graph, converter, published model, model catalog or digest header changed.

Fresh CPU source results are YOLOv8 39/45, YOLO11 8/9 and YOLO26 7/9, with
unchanged execution artifacts. All F32/F16 rows pass. Original Q8 failures
remain failures: YOLO26's official graph with exact dequantized Q8 parameters
already exceeds the 0.02 score bound (0.02786982) and returns 16 low-threshold
boxes versus 15 upstream. Thresholds and source truth were not changed.

Both Qt majors pass the four owning registrations 3x, zero skips; all 691
published rows retain identical metadata. Public sample preparation is verified
from a warm cache. Existing picker gates and the 21-registration focused
workflow gates also pass 3x on both Qt majors. The fresh Grounding CPU matrix
passes 23/23; its serialized Vulkan/CUDA stages are running. Complete Qt/OCR,
YOLO GPU, TrackTrack/SAHI and publication acceptance remain open. The structural
inventory's 38 dependency declarations do not qualify 204 upstream consumers.

Evidence under `build_app/Testing/parity-continuation/model-port-inspection/`:
`yolo26s-v194-source/`, `yolo26s-v195-build/`, `yolo26s-v197-source/`,
`dual-qt-aggregate-v163/qt{5,6}-focused-v182.json` and
`restart-v165/{cpu-receipt,queue-dependency-repair-v198}.json`.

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

Inventory v303 reports **59 declared checkpoint dependency matches** across 204
configurations. These declarations are not completed upstream workflows. The
complete 204-config migration, remaining numeric failures, full OCR and
aggregate/UI gates remain open. Publication stays held. YOLO-World source
inspection v313 first checks existing assets; no new World engine or
completed-port claim has been introduced.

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
- The v323 inventory records 63 declared checkpoint dependency matches and 204
  incomplete workflow coverage rows.


### Continuation v328-v345 source additions

| Source scope | Declared recipes | Verified evidence | Remaining acceptance |
|---|---:|---|---|
| YOLO11s classification, F16 attention stage with Q8 weights | 1 replacement | Three initial CPU probability fixtures pass; 29 tensors remain Q8 | Full nine-row source matrix on CPU/Vulkan/CUDA and matching UI quantization grouping |
| Six OpenImages detectors plus P6 pose | 21 | Seven initial F32 comparisons; Qt6 37 registrations pass three times | Qt5, 63 strict rows/backend, saved source/UI comparison and publication |
| Six YOLOv10 detectors | 18 staged | All initial F32 comparisons pass | Owning catalog/UI registration and 54 strict rows/backend |

The v338 inventory has 71 declared checkpoint dependency matches and 204 open
workflow coverage rows. Local source recipes have no invented download URL;
publication and full workflow qualification remain separate unmet gates.

### Continuation v346-v350 verified deltas

| Scope | Verified evidence | Remaining acceptance |
|---|---|---|
| OIV7/P6, 21 GGUF recipes | Qt5 and Qt6 each pass 37 registrations three times; fourteen saved source/UI comparisons pass | Full 63-row/backend inference matrices and publication |
| Mixed attention F16/Q8 classifier | All nine CPU source rows pass | Vulkan/CUDA and publication |
| F32 segmentation precision repair | Isolated CPU/Vulkan/CUDA bus comparison has mask IoU 1 and polygon distance 0 | Production landing, both Qt gates and full affected backend matrices |
| YOLOv9 C/E first source outputs | Six initial CPU comparisons pass across F32/F16/Q8 | GELAN, source catalog/UI registration, complete strict matrices and publication |


### Continuation v351-v360 evidence delta

| Scope | Current evidence | Remaining acceptance |
|---|---|---|
| YOLOv10 six exports | 43 CTests x 3 on both Qt majors; twelve saved annotation/source comparisons PASS | 54 full source rows per backend in v341 |
| YOLOv9 C/E and GELAN C/E | Twelve initial CPU precision checks PASS; owning catalog/converter/UI integration v352 | 47 dual-Qt cases x 3 and 36 full source rows per backend |
| F32 segmentation precision | Isolated CPU/Vulkan/CUDA full matrices each 5/9; all F32 and empty rows PASS | Four F16/Q8 positive failures on each backend remain failures |
| Full upstream inventory | 81 declared checkpoint dependency matches; 186 runner tests and 104 subtests PASS | Zero fully qualified workflows; 204 workflow rows remain open |


### Continuation v363-v381 evidence delta

| Scope | Verified evidence | Remaining acceptance |
|---|---|---|
| YOLOv9/GELAN catalog | End-to-end metadata corrected; Qt6 47 CTests x 3 pass | Qt5 remaining repeats, loader/sample gates, 36 source rows per backend |
| YOLO12 n/s/m/l/x | Isolated fifteen CPU and thirty GPU bus checks pass | n/s strict low-threshold recipes, production registration, full source and dual-Qt gates |
| OpenImages/P6 | CPU 57/63 | Six OpenImages Q8 positive failures; Vulkan/CUDA |
| YOLOv10 | CPU 48/54 | Six Q8 positive failures; Vulkan/CUDA |
| YOLOv5 anchor heads | Isolated s/n F32/F16 initial CPU checks pass | s Q8 target mismatch, remaining variants, ownership and complete matrices |

Inventory v360 omits qualification consumers during declaration scanning; its
zero qualified count does not prove all existing implementations unverified.
Complete immutable acceptance bindings for all 204 configurations remain open.


### Continuation v382-v398 evidence delta

| Scope | Verified evidence | Remaining acceptance |
|---|---|---|
| YOLOv9/GELAN | Both Qt majors: 47 CTests x 3, nine legacy loaders, four sample checks; eight saved-source comparisons PASS | Complete 36-row numeric matrices per backend |
| YOLO12 | Formal n/s CPU fixture subsets PASS; x backbone-F32 diagnostic default/low inputs PASS | x formal mixed recipe, full CPU/Vulkan/CUDA and production dual-Qt gates |
| YOLOv5 five anchor-head exports | F32/F16 initial CPU: 30/30; all 15 GGUF payloads reproduced by the public offline converter | Combined runtime, serialized GPU, ten-model registration and dual-Qt gates; Q8 strict failures remain diagnostic |
| Storage | Approximately 127.23 GiB recovered with receipts, including two byte-identical YOLOv5 reproduction sets | Active runs and failed numeric artifacts preserved |

The v385 x F16 low-threshold miss remains a failed receipt. The proposed mixed
recipe changes weight precision; confidence and source-comparison gates stay
unchanged. Prepared model entries and diagnostic passes do not establish the
complete 204-workflow migration or release qualification.


Continuation v399-v421 records stricter per-source progress:

| Existing owner | Current evidence | Required remaining evidence |
|---|---|---|
| YOLO12 | v398 CPU 45/45; Vulkan/CUDA 88/90; Qt6 v374 52 cases x 3 PASS | Two GPU accuracy failures, Qt5 and formal source matrices |
| YOLOv5 | Ten F32/F16 local recipes declared; CPU 30/30; serialized GPU running | Corrected Qt5 v407 / Qt6 v412: 57 cases x 3, source closure and saved annotations |
| YOLOv6 | Six F32 local recipes declared; CPU 18/18; runner 186 tests PASS | Vulkan/CUDA and Qt5/Qt6 v414: 63 cases x 3; failed F16/Q8 remain diagnostics |
| RT-DETRv2 | S prototype reuses D-FINE; eight bus detections match source within 0.000123 px | Five original-source matrices, catalog, both Qt majors and GPU acceptance |
| Storage | Approximately 127.98 GiB recovered with identity receipts | Preserve active dependencies and failed evidence |

All 204 workflows are not yet qualified. Offline ONNX exports remain conversion
and reference assets; application inference uses the native monolithic AICore.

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

### Continuation v810: exact source identity overrides family aliases

| Scope | Existing owner and verified evidence | Remaining acceptance |
|---|---|---|
| RMBG-2.0 | Graph, published catalog and offline source probe are retained on `users/dahailu/v3.9.5`; graph/catalog match the v777 accepted source pins | Keep the original numeric/publication receipts bound to their runtime and source identities |
| Original SAM2 camera video | Reuse the existing SAM AICore implementation and published weights where exact checkpoint identity matches; Tiny has six independent 20-frame CPU/CUDA/Vulkan comparisons with minimum mask IoU above 0.997 | Small/Base+/Large source-weight identity and camera comparisons, correction/multiple-object workflows, lifetime/reset acceptance and complete workflow registration |
| YOLOv6Face S/M/L | Exact original exports acquired; existing YOLO GGML and typed pose results are the reuse owners | Source conversion, missing operator semantics, rectangular input, five named landmarks, original-framework numeric gates on three backends, both Qt majors and catalog/manifest consumers |
| Retained 23-scenario grounding matrix | Current frozen runtime completed Vulkan: 22 passing scenarios and one retained SwinB-bus numerical failure; CUDA/CPU remain in progress | Complete both backends and the matched-thread original-framework attribution without changing thresholds |

The earlier broad YOLO-family alias rows do not qualify YOLOv6Face. Its Small
export takes `[1,3,192,320]`; Medium/Large take `[1,3,320,320]`. Selected graphs
contain 154 learned convolutions, 114 parameterized HardSigmoid operations, 14
squeeze/excitation pools and ten channel shuffles. The source rounds boxes and
all five landmarks after continuous-padding unscale and emits the exact landmark
name `nost_tip`. Ordinary square detection or COCO-17 pose routing does not
establish those semantics. Static evidence is under
`model-port-inspection/yolov6-face-v809-source/owner-compatibility.json` and is
explicitly not conversion, inference or release qualification. Complete
acceptance of all 204 configurations is still open.


### Continuation v820-v821: qualified local YOLOv6Face F32 variants

The original Small/Medium/Large exports now use the existing YOLO pose engine.
This closes the scoped conversion, rectangular-canvas, five-landmark and saved
annotation gaps described in v809; it does not add a second inference engine.
The original source spelling `nost_tip`, max_det=1000, continuous float32
padding/rescale, round-to-even and annotation group order are preserved.

| Evidence scope | Result | Receipt below model-port-inspection |
|---|---|---|
| Three F32 models, four source cases, CPU/CUDA/Vulkan | 36/36 PASS; exact ordered geometry; maximum score error 3.039836883544922e-06 | yolov6-face-v821-source-limit/numeric-receipt.json |
| Real custom GGUF import and annotation save, both Qt majors, three repeats | 18/18 PASS against original source labels, geometry and groups | yolov6-face-v821-source-limit/gate-receipt.json |
| Existing YOLOv8n COCO pose and YOLO11s detection, all three backends | 6/6 PASS against original source | yolov6-face-v821-source-limit/existing-models.json |
| Affected targets, contracts, operators and existing workspace | Scoped dual-Qt gates PASS; workspace repeated three times per Qt major | yolov6-face-v820-native/gate-receipt.json |
| F16/Q8_0 candidate sweep | Unqualified; the initial 81 rows retain 31 failed geometry/score gates | yolov6-face-v820-native/ |

Final F32 identities and checkpoint/configuration hashes are in
`yolov6-face-v821-source-limit/qualification-summary.json`. Only local custom
import is qualified. Publication, catalog/digest registration and common-runner
consumers remain pending. The 156/204 declaration count is unchanged. The full
23-scenario new-binary gate and real SAM3 shared-tracker-owner regression are
running or queued separately.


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
- Current v817 Vulkan regression has fourteen passing source scenarios and nine
  VRAM skips while another session retains GPU compute allocations. The latter
  remain unverified; CUDA and CPU continue serially with the frozen current
  runtime. Foreign sessions and desktop processes are retained, and the VRAM gate
  is unchanged. This does not close the complete 23-scene three-backend
  regression, the remaining 204 workflows, PDF/formula support, or the
  user-deferred vendor-service acceptance.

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

### qAnyLabeling live SAM2 workflow continuation — 2026-12-06

Baseline: official X-AnyLabeling `main` and release `v4.3.4`, SHA
`52017c623014d5c8f23bce90761d9f1df9a8a9e1`.

| Acceptance layer | Current observation | State |
|---|---|---|
| Configuration inventory | 204 model configurations; exact dependency declarations match 166/204 | Partial; 38 configurations have no exact declared dependency match |
| Native SAM2 component | Current Qt5 plugin accepts a negative point using `sam2.1_hiera_tiny_q8_0.gguf` on CPU; model, image and loaded-plugin hashes are in the evidence report | Passed for this selected operation only |
| Contour-to-annotation conversion | Fixed-mask output has two accepted external contours with exact upstream order and vertices; no duplicate closing vertex | Passed; Qt5 and isolated Qt6 helper tests each cover seven cases |
| Interactive behavior | Empty prompts rejected, negative point accepted, manual rectangle preserved, repeated output stable | Passed for the tested workflow |
| Official numerical alignment | Q8 mask IoU `0.359088` against available ONNX output; source checkpoint identity is not established | Unqualified diagnostic; not a numeric pass |
| Qt compatibility | Qt5 affected build and CTest pass 2/2; isolated current-source Qt6 helper passes seven cases | Full Qt6 plugin/UI remains unverified |
| Canvas attributes | Six attribute-overlay render cases fail unchanged Qt5-vs-Qt6 tolerance; 39/45 total cases pass | Failed; threshold unchanged |
| Official workflow coverage | 1,158 behavior-test identities and point-cloud status map are inventory/structure, not executed workflow coverage | Incomplete |

Exact candidate/source/model/input identities, reproduction commands, retained
failures and acceptance criteria are recorded in
`build_app/Testing/qany-upstream-alignment-20261206/continuation-03/report.json`
and `acceptance-matrix.json`; raw comparison and test receipts are under
`continuation-02/`. This row does not qualify other SAM checkpoints, model
families, adapted point-cloud interactions or complete workflows.


### 2026-12-06: current official inventory and wheel qualification

The frozen baseline is official `main`
`52017c623014d5c8f23bce90761d9f1df9a8a9e1` / release `v4.3.4`.
The fresh `upstream_inventory.py` output remains PARTIAL: 166/204 dependency
matches, with 38 unmatched configurations. Historical completion counts are
not current runtime qualification.

| Evidence layer | Current observation | Outstanding acceptance |
|---|---|---|
| Configuration/dependency declaration | 204 exact source configurations; 166 declared matches | 38 exact checkpoint/composition gaps remain |
| Native component | Existing task owners and scenario declarations are mapped | Run each current component with verified model/input identities |
| Complete official workflow | 1,158 upstream test identities are inventoried; existing point-cloud map is structurally valid | Current equivalent user outcomes, including adapted host interactions |
| Official numerical alignment | Original scenario IDs and thresholds are retained | Current same-input, same-checkpoint, same-options independent comparisons |
| Python exposure | The formal wheel imports 32 AICore tasks; the four SAM tracker methods are present. The installed SAM API suite reports 194 passed and one skipped native SAM3 Q4 inference case; that exact case subsequently passed in a focused run from the same installed wheel. An installed Q8 SAM2 session and public example also run. | The original aggregate report is retained as INCOMPLETE; remaining task/operation gaps and full-suite rerun remain open. |
| Installed wheel/platform | Linux CPU cp311 `manylinux_2_31_x86_64` formal wheel was built and installed in an isolated venv; bundled `libAICore`, pybind and Qt libraries were observed from that installation. Q8 SAM2 inference and a two-frame example pass. | CUDA/Vulkan inference, Qt6, macOS/Windows wheels and native runs, and exact-head remote CI remain unverified. |

Per-configuration identities, source roles and all five acceptance fields are in
`build_aicore_wheel_cpu/Testing/anylabeling-upstream-wheel-20261206/model-coverage-matrix.json`.
`UPSTREAM_PARITY_AUDIT.md` records the current commands, test scope and retained
failures. Native components that happen to share a family name do not qualify an
unmatched official checkpoint. GUI DB insertion and annotation widgets stay with
qAnyLabeling; reusable headless inference stays in the existing AICore owners
and typed public bindings.

#### Formal Linux CPU wheel continuation

The current artifact is
`build_aicore_wheel_cpu/Testing/anylabeling-upstream-wheel-20261206/cpu-r21-formal-wheel/frozen-wheel/cloudviewer_cpu-3.9.5-cp311-cp311-manylinux_2_31_x86_64.whl`
(SHA-256 `f525dd0a0fbb12a72c9d2d5c3e69571af958e32b6b454a7efe87be6f061731dc`,
142,159,945 bytes). It was built from candidate HEAD
`4f32d609607455a028ae3c94d0b612d4d7d7d45f`; the pre/post build workspace
identity hashes match. The wheel's `libAICore.so` SHA-256 is
`1a6357aa9fb98a80e93ada37af12ec1e433d0c3f440728364f60bbfd0e77c284`.

In an isolated Python 3.11 environment, the installed package imported with 32
AICore tasks and CPU/Vulkan device enumeration. The targeted Python suite
reported 194 passed and one skipped (`test_recipe_inference[sam3/sam3-q4_0.gguf]`).
That exact parameterized recipe then passed a focused real-inference rerun from
the same installed wheel (`1 passed in 134.01 s`, CPU, four threads; report and
log retained). The original aggregate report remains unchanged and marked
INCOMPLETE; the supplement closes only that case, not the full test suite.
Separate real CPU runs through the installed wheel passed SAM2 Tiny Q8 tracker
operations and a two-frame run of the public
`sam3_prompt_segmentation.py` example. The cached model is 42,579,392 bytes,
SHA-256 `f2817c85bc5ef01e56767908ef72eb8305a4bdd9f5da76759e7d1ddd67b700fb`;
the tracker source frame hash is
`6748d99129e40c2bc897d3cec320b5bd8f58691b6f0ae3b69bb5b39b77e20797`.
The tracker and example peaked at about 1.44 GiB and 1.17 GiB RSS respectively.
Runtime maps confirm the pybind extension, AICore, GGML-Vulkan and bundled Qt5
libraries loaded from the wheel's isolated `site-packages`; `uv pip check`
accepted all 50 installed packages. Three focused Qt5 CTests and the strict
plugin/AICore boundary check pass. This smoke validates wheel loading, cache
resolution, typed operations and one example; it does not establish official
SAM numerical parity, full workflow coverage, GPU inference, or cross-platform
wheel support. Evidence and exact commands are in
`build_aicore_wheel_cpu/Testing/anylabeling-upstream-wheel-20261206/cpu-r21-formal-wheel/installed-checks/`.


#### Wheel CI contract-test update — 2026-12-06

The macOS wheel test job now runs installed AICore Python contract tests after
its package smoke check (`python/test/aicore -m "not aicore_model"`). The
workflow source parses and the same selection passes on the isolated Linux
wheel (459 passed, 96 skipped, 186 deselected); this does not establish native
macOS execution. Linux/Windows full Python test declarations were confirmed
from their current workflow sources, but current-head Actions results and
native Windows/macOS installation remain unverified. See the platform CI
inventory under `build_aicore_wheel_cpu/Testing/anylabeling-upstream-wheel-20261206/`.


#### qAny-only PPOCR PDF workflow supplement — 2026-12-06

Against frozen X-AnyLabeling v4.3.4/main
`52017c623014d5c8f23bce90761d9f1df9a8a9e1`, the existing document owner now
renders uncached PDFs through optional QtPdf for preview and remote per-page
parsing. The current Qt6 document/UI test covers first import, pagination,
reopen, stale-cache refresh and preservation on failed refresh; the Qt5
plugin build and six focused tests pass without the optional renderer. Two
fractional-size vector pages match the frozen official renderer exactly.
The remote protocol fixture validates requests, not Paddle inference.

This supplement does not add or reclassify model checkpoints. Qt5 PDF runtime,
full current-source Qt6 plugin/application, native Windows/macOS, real remote
OCR, arbitrary PDF corpus rendering, LaTeX editing/formula cards and the full
official numerical/workflow matrix remain open. Source/binary identities,
commands, input digest and per-criterion evidence are in
`build_app/Testing/qany-upstream-alignment-20261206/continuation-08/`.
Wheel work stays with its separate workspace; qAny status remains
`PARTIAL_QANY_ONLY`.


#### qAny-only formula/editor and current declaration audit — 2026-12-06

Official baseline was refreshed and remains v4.3.4/main
`52017c623014d5c8f23bce90761d9f1df9a8a9e1`. This supplement adds no model
checkpoint or inference qualification. The re-run source inventory matches
166/204 official configurations after verifying the existing OCR classifier
alias digest; 38 have no source match. All 204 still lack a qualified inference
consumer in that inventory output. A metadata match is not model availability,
composed-workflow correctness or numerical acceptance.

The existing PPOCR document owner now supports validated inline LaTeX editing,
formula cards and inline math in text cards. The exact official formula suite
passes 11/11, and 42 renderer comparisons pass in a controlled identical
Matplotlib/font environment. Current Qt5/Qt6 plugin targets build; four focused
PPOCR CTests each pass three consecutive runs, including multiline visible
regions, cancellation, unchanged raw source/metadata persistence and stale-source
rejection. The final optional-PDF Qt6 document test also passes. This completes
that tested formula-editor implementation range; it does not qualify Paddle
recognition accuracy. A vertical splitter and optional available-Python
Matplotlib/Pillow runtime are documented host adaptations.

The controlled Qt6 canvas comparison now passes 50/50 under both Qt6.4.2 and
6.9.2 after matching the official fontconfig hinting rules and Arial file,
without production rendering changes or relaxed gates. The nine retained Qt5
cross-major render failures remain separate. Current point-cloud test mapping
is 247 covered / 114 adapted / seven excluded declarations, with zero declared
gaps; mapping is not execution evidence for all adapted user outcomes.

Commands, source/binary digests, final reports and retained failures are in
`build_app/Testing/qany-upstream-alignment-20261206/continuation-09/`.
Complete official checkpoint/workflow numerical acceptance, actual remote
Paddle service, a full fresh application and native Windows/macOS runs remain
open. Wheel work is outside this continuation; status: `PARTIAL_QANY_ONLY`.

Current point-cloud Qt5 execution passes all seven CTest entries. The original
aggregate has 219 inner passes and one optional native-fixture skip; the full
156-case UI suite then passes three times without skips when given the frozen
official KITTI fixture and a composited screenshot output. These are host
workflow results only. The explicit same-fontconfig Qt5 canvas experiment
still fails nine cross-major cases; it remains separate from the controlled
50/50 Qt6 result. Logs, fixture/binary hashes and the screenshot are retained
in continuation-09.

#### qAny-only current Qt canvas/workflow supplement — 2026-12-07

The official baseline remains main/v4.3.4
`52017c623014d5c8f23bce90761d9f1df9a8a9e1`. This supplement adds no model
checkpoint qualification. The shared Qt compatibility owner now aligns Qt5
scalable-font vertical metrics with Qt6; the actual current plugin/probe
passes all 50 frozen official canvas comparisons on each Qt major without
changing numeric gates. All 39 selected current CTests pass three repetitions
on both Qt5.15.2 and Qt6.4.2. The complete 156-case official-KITTI point-cloud
UI suite also passes three times on each major, without skips.

These results supersede the unresolved Qt5 canvas status above for that tested
range. They establish current Linux host-workflow/rendering evidence, not
official inference accuracy, all adapted outcomes or native platform coverage.
Commands, source/binary identities, final JUnit and retained negative reports
are in `build_app/Testing/qany-upstream-alignment-20261206/continuation-09/`.
Status remains `PARTIAL_QANY_ONLY`; wheel work stays in its separate workspace.


#### qAny-only SAM2 prompt and operator supplement — 2026-12-07

- Official baseline: `52017c623014d5c8f23bce90761d9f1df9a8a9e1` / v4.3.4.
  The existing SAM2 plugin route now requests multimasks with the public
  X-AnyLabeling profile and exports its highest-IoU candidate. Hiera MLP uses
  official erf-GELU for that profile; NATIVE/CAMERA behavior is unchanged.
- Actual F32/F16 tiny negative-point CPU masks pass the existing official gate
  (IoU above 0.9975). Q8 negative-point mask IoU 0.777268094 still fails the
  0.98 gate. No catalog registration, quantization label or threshold changes
  convert that failure to a pass.
- Three existing tiny-F16 official point/box/edge-crop scenarios pass on each
  of CPU, Vulkan0 and CUDA0 with repeated inference and process stability.
  Both Qt majors pass the actual Q8 prompt UI and public-contract regression
  three times. This is scoped execution evidence, not all-model qualification.
- Commands, digests, original selection/activation failures, current masks,
  backend reports and cache/runtime diagnostics: `continuation-09` under
  `build_app/Testing/qany-upstream-alignment-20261206/`. Full checkpoint and
  composed-workflow coverage remains partial; wheel work is excluded.

- Negative-point backend supplement: the same F16 fixture also passes on
  CUDA0 (IoU 0.997583374) and Vulkan0 (0.995334620). Q8 remains below the
  unchanged gate on all three backends: CPU 0.777268094, CUDA0 0.777636917,
  Vulkan0 0.812376823. The report preserves per-backend masks, scores, model
  and loaded-library hashes in `sam2-current-negative-acceptance.json`;
  backend agreement does not replace official numerical accuracy.


#### qAny-only SAM2 automatic-mask/crop supplement — 2026-12-07

The official baseline remains main/v4.3.4
`52017c623014d5c8f23bce90761d9f1df9a8a9e1`. The existing SAM2/SAM3 owner now
provides public typed AMG and shared crop paths; Grounding and qAnyLabeling
reuse them. Tiny-F16 automatic masks pass the canonical CPU/Vulkan/CUDA gates
for 4x4 and official-default 32x32 grids, with exactly 21 ordered default-grid
masks (minimum IoU 0.999503968, unchanged >=0.98 gate). Independent references
use the official default batch of 64; batch-1 output equivalence was checked.
The three prompt scenarios and four direct official crop comparisons per
backend pass. Qt5/Qt6 current plugin builds and seven focused CTests per major
pass three repetitions, including registered-Q8 AMG cancellation and save/reopen.

This qualifies the tested tiny-F16 numerical subset and Q8 UI workflow only.
The existing Q8 negative-point numerical failure remains open. The fresh
inventory is still 166/204 source matches, 38 unmatched; those are declaration
counts, not complete model/workflow acceptance. Full checkpoint identity,
remaining variants/compositions, native platforms and current-candidate remote
CI remain unqualified. Commands, input/model/reference and actual binary
digests, retained failures and reports are under `build_app/Testing/qany-upstream-alignment-20261207/continuation-12/`.
See `UPSTREAM_PARITY_AUDIT.md` at the matching checkpoint for current open work.
Status remains `PARTIAL_QANY_ONLY`; wheel delivery is outside this workspace.


Q8 negative-point attribution for the current binary: the three native backends still fail the >=0.98
mask-IoU gate (about 0.778). Exact decoded Q8 weights with floating operators
improve to about 0.901 but remain failing; isolated encoder-only and
decoder-only quantized-weight experiments also fail. The F16 controls pass.
All 149 published Q8 tensors re-encode exactly from F16 and the other 322 are
unchanged, so storage provenance is accounted for without qualifying Q8
accuracy. See `UPSTREAM_PARITY_AUDIT.md` and the continuation-12
`negative-attribution-summary.json`; no threshold/default/catalog change.


#### qAny-only SAM2 Q8 precision-repair candidate — 2026-12-07

The fresh official baseline remains main/v4.3.4
`52017c623014d5c8f23bce90761d9f1df9a8a9e1`. The existing SAM3 quantizer and
loader now support a SAM2 mixed-precision Q8 policy retaining sensitive
high-resolution stages and the prompt decoder; official source-profile
matmul also avoids extra activation quantization. A local conversion from
the pinned F16 source has SHA-256
`41d254573dd87e7a36e6fdaa3589a40ab180a85622b52b965548d537d3840495`.
It passes the original negative-point mask-IoU >= 0.98 gate on actual CPU,
CUDA0 and Vulkan0 (minimum 0.986332208), with unchanged score tolerance.
All retained floating bytes and quantized blocks have been checked against
their source values. This qualifies that regenerated tiny candidate and
prompt, not every SAM2 quantization or checkpoint.

The published Q8 asset remains unchanged and still fails the same gate even
with the corrected compute path. A verified replacement still needs release
and catalog registration; local conversion does not establish downloaded-model
acceptance. Continuation-12 diagnostics requested as `vulkan:0` actually used
CUDA0; their retained actual-device fields govern attribution. Fresh actual
Vulkan0 checks are in continuation-13. See the matching audit section and
`build_app/Testing/qany-upstream-alignment-20261207/continuation-13/` for exact
model/input/source/binary identities, commands and original failures. Overall
status remains `PARTIAL_QANY_ONLY`; the other recorded gaps remain open.


The continuation-13 local candidate validation is now complete for the 18
selected CPU/CUDA/Vulkan point/box/crop/AMG rows, including the official
default 32x32 grid and two independent processes per row. Final-build
negative gates, F16 controls and unchanged NATIVE-profile controls pass on
all three backends. The public quantizer reproduces the recorded mixed-Q8
artifact byte-for-byte. Absolute official error, added quantization error,
backend consistency and process stability have separate evidence in
`continuation-13/report.json` and `continuation-13/final/`.

The published legacy Q8 still fails the permanent negative gate; replacement
publication/catalog registration remain open. Local GGUF import and the
existing negative-point/output/crop/save/reopen UI pass on Qt5 and Qt6. Full upstream alignment remains `PARTIAL_QANY_ONLY`; this local result
does not close other variants, workflows, native platforms or remote CI.

#### SAM2 Small score-rounding supplement — 2026-12-07

Continuation-14 rechecks official main/v4.3.4 at
`52017c623014d5c8f23bce90761d9f1df9a8a9e1`. Small F16 and mixed-Q8 exposed
an independent saturated-score selection mismatch. The existing ONNX
`source_math::logistic` now supplies scores for the SAM2 XANYLABELING path;
the direct 24-value operator comparison is bit-exact. Both Small candidates
pass the official negative-point CPU gate at IoU 0.987288136 and zero score
error. The published Small Q8 still fails at IoU 0.9625. Four permanent
Small/Base+ F16/Q8 negative scenarios pin the real published weights and
official references; local replacement artifacts remain explicit candidate
overrides. The 14 selected Tiny/Small/Base+ CPU prompt/control rows pass, but
these observations do not qualify all quantizations, video or release delivery.
See the matching audit section and `continuation-14/` for identities,
unmodified failures and subsequent backend/UI results.

#### Current original-SAM conversion and workflow checkpoint

`implementation-current/` under the same evidence root retains current
identities, raw logs, independent comparisons and unsuccessful attempts;
see the matching `UPSTREAM_PARITY_AUDIT.md` section. Overall alignment
remains `PARTIAL_QANY_ONLY`.

| Surface | Checked result | Remaining acceptance |
| --- | --- | --- |
| Theme selection and restart behavior | Frozen-handler geometry/styles and real config/Chat/plugin probes pass three times on Qt5 and Qt6 | All other UI/workflow surfaces and installed-platform checks |
| Training checkpoint resume | Real stop, retained checkpoint, restore and TorchScript export pass three times on each Qt major | Complete exposed format matrix, services and GPU training |
| SAM2 Small/Large local candidates | Real GGUF import and the existing negative/crop/output/save/reopen GUI path pass three times per Qt major | Public candidate publication/catalog replacement and full variants/backends |
| MobileSAM original source | Correct source crop/resize gives IoU 1 for four selected prompts, two processes each on Qt5 CPU/CUDA/Vulkan and Qt6 CPU | Complete input, workflow and delivery coverage |
| Original SAM B/L floating | Four selected prompt scenarios pass on Qt6 CPU | Complete backend, input and delivery coverage |
| Original SAM B/L quantized conversion | All existing weights retain exact source values, with positional-layout restoration; all 24/48 folded position tables are exact | Fresh complete inference gates; conversion identity is not accuracy |
| Original SAM H quantized | Point/box/mixed selected CPU rows pass; negative-point IoU about 0.803 fails | Numerical correction and complete qualification |
| SAM-HQ H | Current point/negative gates fail on CPU and Vulkan; independent source-layer attribution retained | Numerical correction and complete qualification |

The published legacy SAM2 Q8 artifacts remain unchanged. None of these local
conversion or import receipts substitutes for a qualified public catalog
entry. Missing assets, unsupported workflows and platform delivery remain
explicit gaps.

### 204-configuration evidence checkpoint — 2026-12-09

The pinned source remains `52017c623014d5c8f23bce90761d9f1df9a8a9e1`.
All 204 registered configurations and 91 adapter classes are listed below.
The custom-only `grounding_sam` and `yolov5_car_plate` loaders remain in scope
outside this registered count; their custom-asset and complete workflow
acceptance is not established by this configuration declaration audit.
The current declaration audit matches complete source-role dependencies for
173 configurations; 31 remain unbound, including two real-service workflows.
This checkpoint adds six bindings relative to its initial 167: original
PPOCR v4/Japanese classifier URLs, Hyper-YOLO detection/segmentation, CC3M and MobileSAM.
Declarations are not executed-model or full parity acceptance. Every row still
has unfinished full-input, composition, automation or delivery acceptance.
`Declared` means all roles occur together in a manifest scenario; it does not
mean every source file or model was executed. The current-evidence column
lists only this checkpoint's added model evidence; `—` retains earlier receipts
without promoting them to a complete current-candidate result. A service row
requires a real endpoint workflow, regardless of hermetic protocol tests.
Integration targets in unbound rows identify responsibility only; they do not
claim that the named runtime implements or qualifies that original model.

| Source configuration | Adapter | Source dependency declaration | Task / integration owner | Current evidence added |
| --- | --- | --- | --- | --- |
| `ch_chinese_cht_en_japan_ppocr_v5-r20250912` | `ppocr_v5` | Declared | ocr | — |
| `ch_chinese_cht_en_japan_ppocr_v6_medium-r20260619` | `ppocr_v6` | Declared | ocr | — |
| `ch_chinese_cht_en_japan_ppocr_v6_small-r20260619` | `ppocr_v6` | Declared | ocr | — |
| `ch_chinese_cht_en_japan_ppocr_v6_tiny-r20260619` | `ppocr_v6` | Declared | ocr | — |
| `ch_ppocr_v4-r20230915` | `ppocr_v4` | Declared | ocr | CPU original OCR pipeline pass; CUDA original OCR pipeline pass; VULKAN original OCR pipeline pass |
| `clrnet_tusimple_r18-r20230901` | `clrnet` | Unbound: model_path | AICore lane result contract required | — |
| `damo_yolo_l-r20231001` | `damo_yolo` | Declared | dfine | — |
| `damo_yolo_m-r20231001` | `damo_yolo` | Declared | dfine | — |
| `damo_yolo_s-r20231001` | `damo_yolo` | Declared | dfine | — |
| `damo_yolo_t-r20231001` | `damo_yolo` | Declared | dfine | — |
| `deimv2_dinov3_m_coco-r20251001` | `deimv2` | Declared | dfine | — |
| `deimv2_dinov3_s_coco-r20251001` | `deimv2` | Declared | dfine | — |
| `deimv2_hgnetv2_n_coco-r20251001` | `deimv2` | Declared | dfine | — |
| `depth_anything_v2_vit_b-r20240721` | `depth_anything_v2` | Declared | depth | — |
| `depth_anything_v2_vit_l-r20240721` | `depth_anything_v2` | Declared | depth | — |
| `depth_anything_v2_vit_s-r20240721` | `depth_anything_v2` | Declared | depth | — |
| `depth_anything_vit_b-r20240124` | `depth_anything` | Declared | depth | — |
| `depth_anything_vit_l-r20240124` | `depth_anything` | Declared | depth | — |
| `depth_anything_vit_s-r20240124` | `depth_anything` | Declared | depth | — |
| `dfine_l_obj2coco-r20250514` | `dfine` | Declared | dfine | — |
| `dfine_m_obj2coco-r20250514` | `dfine` | Declared | dfine | — |
| `dfine_s_obj2coco-r20250514` | `dfine` | Declared | dfine | — |
| `dfine_seg_l_coco-r20260812` | `dfine_seg` | Declared | dfine | — |
| `dfine_seg_m_coco-r20260812` | `dfine_seg` | Declared | dfine | — |
| `dfine_seg_n_coco-r20260812` | `dfine_seg` | Declared | dfine | — |
| `dfine_seg_s_coco-r20260812` | `dfine_seg` | Declared | dfine | — |
| `dfine_seg_x_coco-r20260812` | `dfine_seg` | Declared | dfine | — |
| `dfine_x_obj2coco-r20250514` | `dfine` | Declared | dfine | — |
| `doclayout_yolo-r20241024` | `doclayout_yolo` | Declared | yolo | — |
| `edge_sam-r20231213` | `edge_sam` | Unbound: decoder_model_path, encoder_model_path | sam3 (integration target; source roles unbound) | — |
| `edge_sam_with_chinese_clip-r20240131` | `edge_sam` | Unbound: decoder_model_path, encoder_model_path, img_extra_path, img_model_path, txt_extra_path, txt_model_path | sam3 (integration target; source roles unbound) | — |
| `efficientvit_sam_l0_vit_h-r20230920` | `efficientvit_sam` | Unbound: decoder_model_path, encoder_model_path | sam3 (integration target; source roles unbound) | — |
| `efficientvit_sam_l1_vit_h-r20230920` | `efficientvit_sam` | Unbound: decoder_model_path, encoder_model_path | sam3 (integration target; source roles unbound) | — |
| `florence2_large_ft` | `florence2` | Declared | florence2 | — |
| `geco_sam_hq_vit_h-r20250330` | `geco` | Unbound: decoder_model_path, encoder_data_path, encoder_model_path | sam3 (integration target; source roles unbound) | — |
| `gold_yolo_l-r20231001` | `gold_yolo` | Declared | yolo | — |
| `gold_yolo_m-r20231001` | `gold_yolo` | Declared | yolo | — |
| `gold_yolo_n-r20231001` | `gold_yolo` | Declared | yolo | — |
| `gold_yolo_s-r20231001` | `gold_yolo` | Declared | yolo | — |
| `grounding_dino_api-r20250415` | `grounding_dino_api` | Protocol mock 9/9; real service unverified | qAnyLabeling/GroundingDinoApiClient | — |
| `groundingdino_swinb_cogcoor_quant-r20231024` | `grounding_dino` | Declared | grounding | — |
| `groundingdino_swint_ogc_quant-r20231024` | `grounding_dino` | Declared | grounding | — |
| `groundingdino_swint_sam2_large-r20240806` | `grounding_sam2` | Declared | grounding | — |
| `hyper_yolos-r20241216` | `yolov8` | Declared | yolo | CPU 4/4; CUDA 4/4; VULKAN 4/4; Qt5 UI 3/3; Qt6 UI 3/3; Qt5/Qt6 CLI original comparison pass |
| `hyper_yolos_seg-r20241216` | `yolov8_seg` | Declared | yolo | CPU 4/4; CUDA 4/4; VULKAN 4/4; Qt5 UI 3/3; Qt6 UI 3/3; Qt5/Qt6 CLI original comparison pass |
| `internimage_l_22kto1k_384-r20230520` | `internimage_cls` | Unbound: model_path | yolo (integration target; source roles unbound) | — |
| `japan_ppocr-r20240803` | `ppocr_v4` | Declared | ocr | CPU original OCR pipeline pass; CUDA original OCR pipeline pass; VULKAN original OCR pipeline pass |
| `mobile_sam_vit_h-r20230810` | `segment_anything` | Declared | sam3 | CPU original MobileSAM 4/4; CUDA original MobileSAM 4/4; VULKAN original MobileSAM 4/4; Qt5 UI 3/3; Qt6 UI 3/3; Qt5/Qt6 CLI original mask comparison pass |
| `open_vision-r20241010` | `open_vision` | Native owner; exact original-role binding recorded | grounding | Picker/cache path and default rectangle/keyword controls in `test_run_path.cpp`; numeric, backend and full lifecycle acceptance open |
| `pulc_person_attribute-r20231111` | `pulc_attribute` | Declared | attribute | — |
| `pulc_vehicle_attribute-r20231111` | `pulc_attribute` | Declared | attribute | — |
| `ram_plus_swin_large_14m-r20240728` | `ram` | Declared | tagging, yolo | — |
| `ram_swin_large_14m-r20231024` | `ram` | Declared | tagging, yolo | — |
| `remote_server-r20251101` | `remote_server` | Protocol mock 12/12; real service unverified | qAnyLabeling/RemoteServerClient | — |
| `rfdetr_base-r20250426` | `rfdetr` | Declared | rfdetr | — |
| `rfdetr_base_coco-r20250426` | `rfdetr` | Declared | rfdetr | — |
| `rfdetr_large-r20250426` | `rfdetr` | Declared | rfdetr | — |
| `rfdetr_medium-r20250814` | `rfdetr` | Declared | rfdetr | — |
| `rfdetr_nano-r20250814` | `rfdetr` | Declared | rfdetr | — |
| `rfdetr_seg_preview-r20251104` | `rfdetr_seg` | Declared | rfdetr | — |
| `rfdetr_small-r20250814` | `rfdetr` | Declared | rfdetr | — |
| `rio_detr_l_diorr-r20260808` | `rio_detr` | Declared | dfine | — |
| `rio_detr_l_dota_1_ss-r20260808` | `rio_detr` | Declared | dfine | — |
| `rio_detr_m_diorr-r20260808` | `rio_detr` | Declared | dfine | — |
| `rio_detr_m_dota_1_ss-r20260808` | `rio_detr` | Declared | dfine | — |
| `rio_detr_n_diorr-r20260808` | `rio_detr` | Declared | dfine | — |
| `rio_detr_n_dota_1_ss-r20260808` | `rio_detr` | Declared | dfine | — |
| `rio_detr_s_diorr-r20260808` | `rio_detr` | Declared | dfine | — |
| `rio_detr_s_dota_1_ss-r20260808` | `rio_detr` | Declared | dfine | — |
| `rio_detr_x_diorr-r20260808` | `rio_detr` | Declared | dfine | — |
| `rio_detr_x_dota_1_ss-r20260808` | `rio_detr` | Declared | dfine | — |
| `rmbg_v14-r20240908` | `rmbg` | Declared | rmbg | — |
| `rmbg_v20-r20250530` | `rmbg` | Declared | rmbg | — |
| `rmbg_v20_quant-r20250530` | `rmbg` | Declared | rmbg | — |
| `rtdetr_l-r20250517` | `u_rtdetr` | Declared | dfine | — |
| `rtdetr_r50-r20230520` | `rtdetr` | Declared | dfine | — |
| `rtdetr_x-r20250517` | `u_rtdetr` | Declared | dfine | — |
| `rtdetrv2l-r20240730` | `rtdetrv2` | Declared | dfine | — |
| `rtdetrv2m-r20240730` | `rtdetrv2` | Declared | dfine | — |
| `rtdetrv2m7x-r20240730` | `rtdetrv2` | Declared | dfine | — |
| `rtdetrv2s-r20240730` | `rtdetrv2` | Declared | dfine | — |
| `rtdetrv2x-r20240730` | `rtdetrv2` | Declared | dfine | — |
| `rtmdet_m_coco_person_rtmo_m-r20240112` | `rtmdet_pose` | Unbound: det_model_path, pose_model_path | yolo (integration target; source roles unbound) | — |
| `sam2_hiera_base-r20240801` | `segment_anything_2` | Declared | grounding, yolo | — |
| `sam2_hiera_base_video-r20240901` | `segment_anything_2_video` | Declared | sam3 | — |
| `sam2_hiera_large-r20240801` | `segment_anything_2` | Declared | grounding | — |
| `sam2_hiera_large_video-r20240901` | `segment_anything_2_video` | Declared | sam3 | — |
| `sam2_hiera_small-r20240801` | `segment_anything_2` | Declared | grounding | — |
| `sam2_hiera_small_video-r20240901` | `segment_anything_2_video` | Declared | sam3 | — |
| `sam2_hiera_tiny-r20240801` | `segment_anything_2` | Declared | grounding | — |
| `sam2_hiera_tiny_video-r20240901` | `segment_anything_2_video` | Declared | sam3 | — |
| `sam3_vit_h-r20260426` | `segment_anything_3` | Unbound: decoder_model_data_path, decoder_model_path, encoder_model_data_path, encoder_model_path, language_encoder_data_path, language_encoder_path | sam3 (integration target; source roles unbound) | — |
| `sam_hq_vit_b-r20231111` | `sam_hq` | Unbound: decoder_model_path, encoder_model_path | sam3 (integration target; source roles unbound) | — |
| `sam_hq_vit_h_quant-r20231111` | `sam_hq` | Unbound: decoder_model_path, encoder_model_path | sam3 (integration target; source roles unbound) | — |
| `sam_hq_vit_l-r20231111` | `sam_hq` | Unbound: encoder_model_path | sam3 (integration target; source roles unbound) | — |
| `sam_hq_vit_l_quant-r20231111` | `sam_hq` | Declared | grounding | — |
| `sam_med2d_vit_b-r20230901` | `sam_med2d` | Unbound: decoder_model_path, encoder_model_path | sam3 (integration target; source roles unbound) | — |
| `scrfd_10g_bnkps` | `scrfd` | Declared | facedetect | — |
| `segment_anything_vit_b-r20230810` | `segment_anything` | Unbound: decoder_model_path, encoder_model_path | sam3 (integration target; source roles unbound) | — |
| `segment_anything_vit_b_quant-r20230810` | `segment_anything` | Unbound: decoder_model_path, encoder_model_path | sam3 (integration target; source roles unbound) | — |
| `segment_anything_vit_h_quant-r20230810` | `segment_anything` | Unbound: decoder_model_path, encoder_model_path | sam3 (integration target; source roles unbound) | — |
| `segment_anything_vit_l-r20230810` | `segment_anything` | Unbound: decoder_model_path, encoder_model_path | sam3 (integration target; source roles unbound) | — |
| `segment_anything_vit_l_quant-r20230810` | `segment_anything` | Unbound: decoder_model_path, encoder_model_path | sam3 (integration target; source roles unbound) | — |
| `upn-r20241128` | `upn` | Unbound: model_path | grounding (integration target; source roles unbound) | — |
| `yolo11s-r20240930` | `yolo11` | Declared | yolo | — |
| `yolo11s_cls-r20240930` | `yolo11_cls` | Declared | reid, yolo | — |
| `yolo11s_det_botsort-r20240930` | `yolo11_det_track` | Declared | yolo | — |
| `yolo11s_obb-r20240930` | `yolo11_obb` | Declared | yolo | — |
| `yolo11s_obb_botsort-r20240930` | `yolo11_obb_track` | Source role verified; selected CPU comparison only | yolo | `yolo11s-car-bus-obb-source-bus-f32` |
| `yolo11s_pose-r20240930` | `yolo11_pose` | Declared | yolo | — |
| `yolo11s_pose_botsort-r20240930` | `yolo11_pose_track` | Declared | yolo | — |
| `yolo11s_sahi-r20260418` | `yolo11_sahi` | Declared | yolo | — |
| `yolo11s_seg-r20240930` | `yolo11_seg` | Declared | yolo | — |
| `yolo11s_seg_botsort-r20240930` | `yolo11_seg_track` | Declared | yolo | — |
| `yolo12l-r20250514` | `yolo12` | Declared | yolo | — |
| `yolo12m-r20250514` | `yolo12` | Declared | yolo | — |
| `yolo12n-r20250514` | `yolo12` | Declared | yolo | — |
| `yolo12s-r20250514` | `yolo12` | Declared | yolo | — |
| `yolo12x-r20250514` | `yolo12` | Declared | yolo | — |
| `yolo26s-obb-r20260127` | `yolo26_obb` | Declared | yolo | — |
| `yolo26s-pose-r20260127` | `yolo26_pose` | Declared | yolo | — |
| `yolo26s-r20260127` | `yolo26` | Declared | yolo | — |
| `yolo26s-seg-r20260127` | `yolo26_seg` | Declared | yolo | — |
| `yolo26s_trt-r20260419` | `yolo26` | Unbound: model_path | yolo (integration target; source roles unbound) | — |
| `yolo26s_det_tracktrack-r20260620` | `yolo26_det_track` | Declared | yolo | — |
| `yolo26s_obb_tracktrack-r20260620` | `yolo26_obb_track` | Declared | yolo | — |
| `yolo26s_pose_tracktrack-r20260620` | `yolo26_pose_track` | Declared | yolo | — |
| `yolo26s_sahi-r20260418` | `yolo26_sahi` | Declared | yolo | — |
| `yolo26s_seg_tracktrack-r20260620` | `yolo26_seg_track` | Declared | yolo | — |
| `yolo_nas_l-r20230615` | `yolo_nas` | Declared | dfine | — |
| `yolo_nas_m-r20230615` | `yolo_nas` | Declared | dfine | — |
| `yolo_nas_s-r20230615` | `yolo_nas` | Declared | dfine | — |
| `yoloe_11s-r20250524` | `yoloe` | Unbound: embedding_model_path, model_path, model_pf_path | yolo (integration target; source roles unbound) | — |
| `yoloe_v8l-r20250524` | `yoloe` | Unbound: embedding_model_path, model_path, model_pf_path | yolo (integration target; source roles unbound) | — |
| `yolov10b-r20240525` | `yolov10` | Declared | yolo | — |
| `yolov10l-r20240525` | `yolov10` | Declared | yolo | — |
| `yolov10m-r20240525` | `yolov10` | Declared | yolo | — |
| `yolov10n-r20240525` | `yolov10` | Declared | yolo | — |
| `yolov10s-r20240525` | `yolov10` | Declared | yolo | — |
| `yolov10x-r20240525` | `yolov10` | Declared | yolo | — |
| `yolov5l-r20230520` | `yolov5` | Declared | yolo | — |
| `yolov5m-r20230520` | `yolov5` | Declared | yolo | — |
| `yolov5m_obb_csl_dotav15-r20231024` | `yolov5_obb` | Unbound: model_path | yolo (integration target; source roles unbound) | — |
| `yolov5m_obb_csl_dotav20-r20231024` | `yolov5_obb` | Unbound: model_path | yolo (integration target; source roles unbound) | — |
| `yolov5m_ram-r20231101` | `yolov5_ram` | Declared | yolo | — |
| `yolov5n-r20230520` | `yolov5` | Declared | yolo | — |
| `yolov5n_obb_drone_vehicle-r20231024` | `yolov5_obb` | Unbound: model_path | yolo (integration target; source roles unbound) | — |
| `yolov5s-r20230520` | `yolov5` | Declared | yolo | — |
| `yolov5s_cls-r20231220` | `yolov5_cls` | Declared | reid, yolo | — |
| `yolov5s_det_botsort-r20240816` | `yolov5_det_track` | Declared | yolo | — |
| `yolov5s_mobile_sam_vit_h-r20230920` | `yolov5_sam` | Detector, encoder and decoder roles map to pinned upstream assets; no complete detector-to-mask composition scenario is declared | qAnyLabeling worker (YOLO detect -> SAM box prompt) | 682 geometry passes CPU/CUDA/Vulkan; Qt5/Qt6 GUI passes three repetitions each; independent original composite comparison still open |
| `yolov5s_obb_csl_dotav10-r20231024` | `yolov5_obb` | Unbound: model_path | yolo (integration target; source roles unbound) | — |
| `yolov5s_resnet50-r20230520` | `yolov5_resnet` | Declared | yolo | — |
| `yolov5s_sahi-r20241118` | `yolov5_sahi` | Declared | yolo | — |
| `yolov5s_seg-r20231027` | `yolov5_seg` | Declared | yolo | — |
| `yolov5x-r20230520` | `yolov5` | Declared | yolo | — |
| `yolov6l_mbla-r20230520` | `yolov6` | Declared | yolo | — |
| `yolov6lite_l_face-r20230520` | `yolov6_face` | Declared | yolo | — |
| `yolov6lite_m_face-r20230520` | `yolov6_face` | Declared | yolo | — |
| `yolov6lite_s_face-r20230520` | `yolov6_face` | Declared | yolo | — |
| `yolov6m_mbla-r20230520` | `yolov6` | Declared | yolo | — |
| `yolov6s-r20230520` | `yolov6` | Declared | yolo | — |
| `yolov6s6-r20230520` | `yolov6` | Declared | yolo | — |
| `yolov6s_mbla-r20230520` | `yolov6` | Declared | yolo | — |
| `yolov6x_mbla-r20230520` | `yolov6` | Declared | yolo | — |
| `yolov7-r20230520` | `yolov7` | Declared | yolo | — |
| `yolov8l-r20230520` | `yolov8` | Declared | yolo | — |
| `yolov8l_oiv7-r20240529` | `yolov8` | Declared | yolo | — |
| `yolov8l_seg-r20230620` | `yolov8_seg` | Declared | yolo | — |
| `yolov8l_worldv2-r20240529` | `yolow` | Declared | yolo | — |
| `yolov8l_worldv2_cc3m-r20240529` | `yolow` | Declared | yolo | CPU 4/4; CUDA 4/4; VULKAN 4/4; Qt5 UI 3/3; Qt6 UI 3/3; Qt5/Qt6 CLI original comparison pass |
| `yolov8m-r20230520` | `yolov8` | Declared | yolo | — |
| `yolov8m_oiv7-r20240529` | `yolov8` | Declared | yolo | — |
| `yolov8m_seg-r20230620` | `yolov8_seg` | Declared | yolo | — |
| `yolov8m_seg_bytetrack-r20240816` | `yolov8_seg_track` | Declared | yolo | — |
| `yolov8m_worldv2-r20240529` | `yolow` | Declared | yolo | — |
| `yolov8n-r20230520` | `yolov8` | Declared | yolo | — |
| `yolov8n_obb_botsort-r20240816` | `yolov8_obb_track` | Declared | yolo | — |
| `yolov8n_oiv7-r20240529` | `yolov8` | Declared | yolo | — |
| `yolov8n_pose-r20231103` | `yolov8_pose` | Declared | yolo | — |
| `yolov8n_seg-r20230620` | `yolov8_seg` | Declared | yolo | — |
| `yolov8s-r20230520` | `yolov8` | Declared | yolo | — |
| `yolov8s_cls-r20231220` | `yolov8_cls` | Declared | reid, yolo | — |
| `yolov8s_det_botsort-r20240816` | `yolov8_det_track` | Declared | yolo | — |
| `yolov8s_obb-r20240111` | `yolov8_obb` | Declared | yolo | — |
| `yolov8s_oiv7-r20240529` | `yolov8` | Declared | yolo | — |
| `yolov8s_sahi-r20231008` | `yolov8_sahi` | Declared | yolo | — |
| `yolov8s_sam2_hiera_base-r20250218` | `yolov8_sam2` | Declared | yolo | — |
| `yolov8s_seg-r20230620` | `yolov8_seg` | Declared | yolo | — |
| `yolov8s_worldv2-r20240529` | `yolow` | Declared | yolo | — |
| `yolov8s_worldv2_ram_plus-r20240529` | `yolow_ram` | Declared | yolo | — |
| `yolov8x-r20230520` | `yolov8` | Declared | yolo | — |
| `yolov8x6_oiv7-r20240529` | `yolov8` | Declared | yolo | — |
| `yolov8x_oiv7-r20240529` | `yolov8` | Declared | yolo | — |
| `yolov8x_pose_p6-r20231103` | `yolov8_pose` | Declared | yolo | — |
| `yolov8x_pose_p6_botsort-r20240816` | `yolov8_pose_track` | Declared | yolo | — |
| `yolov8x_seg-r20230620` | `yolov8_seg` | Declared | yolo | — |
| `yolov8x_worldv2-r20240529` | `yolow` | Declared | yolo | — |
| `yolov9_gelan_c-r20240224` | `yolov9` | Declared | yolo | — |
| `yolov9_gelan_e-r20240224` | `yolov9` | Declared | yolo | — |
| `yolov9c-r20240224` | `yolov9` | Declared | yolo | — |
| `yolov9e-r20240224` | `yolov9` | Declared | yolo | — |
| `yolox_l_dwpose_ucoco-r20230820` | `yolox_dwpose` | Unbound: det_model_path, pose_model_path | yolo (integration target; source roles unbound) | — |
| `yolox_s-r20230520` | `yolox` | Declared | dfine | — |

### Current MobileSAM checkpoint — 2026-12-09

This continues the complete 204-row checkpoint above: 173 original-role
configuration declarations now match, with 31 still unbound. The change is
`mobile_sam_vit_h-r20230810`, bound to its exact original v0.2.0 encoder and
decoder, a reproducible local F32 GGUF and four independent original-mask
scenarios. All 12 CPU/CUDA/Vulkan scenario rows pass unchanged numeric gates.
Its actual plugin path passes three times on each Qt major; both host CLI
point masks also match the independent source exactly. The full selected
44-test suite passes 264 executions after both actual host rebuilds.

The standalone result does not qualify `yolov5s_mobile_sam_vit_h-r20230920`:
its complete detector/segmenter composition remains unbound. Other SAM/HQ
historical failures and later selected passes retain their original scope;
current complete variant acceptance requires matching/recreated receipts.
The current unrestricted full gate has 54 preflight accuracy-contract failures;
the complete source-bound inventory task selection has 13. Both are failures,
not executed full matrices. Native three-platform installation and real-service
acceptance remain unfinished. Overall parity remains incomplete.

Current per-configuration receipts and explicit open gaps:
`/tmp/opencode/qany-full-closure-20261209/configuration-acceptance-mobile.json`.
MobileSAM raw source, conversion, numeric and GUI evidence is in its `sam/`
subdirectory; see the corresponding engineering continuation for commands.

Final current-candidate numeric requalification also passes all 42 earlier
Hyper-YOLO/CC3M/PPOCR scenario/backend rows. Combined with MobileSAM, this is 54
selected original-source rows, not a complete model matrix. Their current
receipts are `sam/requalified/{hyper,ocr}/` and
`sam/all-selected-numeric-tests.json` under the evidence root above. After the
shared video selector change, its four affected tests pass three times on each
Qt major (24 executions); the preceding 264-test receipt keeps its earlier
scope. The shared video picker excludes original SAM/HQ, which have no video
memory tracker. All current open per-configuration gaps remain explicit in
the machine-readable acceptance report.

### Current source and acceptance delta — 2026-12-09

The regenerated upstream inventory remains 204 configurations / 91 adapters;
178 configurations have declared local bindings and 26 remain unbound. The
per-configuration ledger is `/tmp/opencode/qany-original-sam-20261209/configuration-acceptance.json`.
It is the current acceptance state, not a claim that the declaration count is
feature completion.

The five original SAM variants (`vit-b-quant`, `vit-b`, `vit-l-quant`, `vit-l`,
`vit-h-quant`) have exact source encoder/decoder declarations, local
source-preserving GGUF conversions, independent goldens and current Qt5/Qt6
CLI comparisons. Four prompt scenarios per variant are selected for CPU,
CUDA and Vulkan validation. The original SAM and SAM-HQ families remain
excluded from the video-memory selector because they do not provide the
required video tracker. Standalone MobileSAM acceptance does not qualify the
unbound YOLOv5 MobileSAM detector/segmenter composition.

The selected rows do not close the complete matrix. Current full preflight
failures, remaining source roles, native Windows/macOS installation, real
service endpoints, all input/quantization combinations and upgrade evidence
remain explicit open requirements.


### Original CSL OBB continuation — 2026-12-09

The current manifest declares 182 of the 204 frozen configurations; the 22
remaining source bindings and all incomplete acceptance surfaces remain open.
This is a declaration count, not a completed-function count. Four original
YOLOv5 CSL checkpoints now have pinned source assets, source-preserving F32
conversions, local catalog identities and twelve independent source scenarios:
DOTA 1.5 medium, DOTA 2.0 medium, DroneVehicle nano and DOTA 1.0 small. Their
source confidence/IoU defaults are 0.25/0.2. The installed Python recipe uses
the existing `YoloSession.detect_oriented` owner with those defaults and the
pinned harbor fixture; no additional inference runtime is introduced.

All twelve CPU diagnostic cases pass against the frozen X-AnyLabeling ONNX
adapters: normal, zero-image and confidence 0.8 for each checkpoint. Normal
counts are 648, 628, 247 and 513, with maximum ordered vertex error below
0.00014 pixels. These explicit-path probes use the immutable pre-catalog
runtime; they do not qualify a subsequently rebuilt delivery artifact. Logs,
commands, source/conversion identities and reports are under
`/tmp/opencode/qany-original-sam-20261209/csl/`, with execution receipts in
`csl-numeric-cpu-execution.json` and `csl-extended-cpu-execution.json`.

The existing plugin workflow test now covers catalog defaults, ordered
replacement, reopening, source control visibility, confidence changes,
empty-image save and image restoration for these four entries. The source
YOLOv5OBB adapter does not expose a Classes control; the plugin must retain
that hidden state. Dual-Qt rebuilt workflows,
CUDA/Vulkan numerical rows, installed-wheel execution, published conversions
and native installation acceptance remain unqualified at this checkpoint.

### SAM-HQ catalog and current declaration checkpoint — 2026-12-09

The latest inventory declares 185 of the frozen 204 configurations, leaving
19 without complete source-role bindings. This supersedes the earlier 178
and 182 declaration checkpoints; none of these counts measures complete
behavioral acceptance. The regenerated per-configuration ledger remains
`/tmp/opencode/qany-original-sam-20261209/configuration-acceptance.json`.

The standalone SAM-HQ source entries are
`sam-hq-vit-b-source-f32.gguf`, `sam-hq-vit-l-source-f32.gguf`,
`sam-hq-vit-l-source-q8-f32.gguf` and
`sam-hq-vit-h-source-q8-f32.gguf`. Source `q8` denotes the original ONNX
dynamic activation quantization retained by the F32 container; it does not
qualify native Q8_0 or other quantization levels. Sixteen independent prompt
scenarios and four real plugin workflow selections are registered. Initial
ViT-H negative-only accuracy fails the unchanged 0.98 IoU / 0.005 score
contract; registration and successful process exit cannot close that row.

Published model preparation, installed-wheel and visualization acceptance,
complete backend matrices and native three-platform host delivery remain
separate open requirements. See the engineering continuation for exact
candidate identities, passing focused receipts and retained failed attempts.

### Stuck acceptance follow-up — 2026-12-10

For the frozen upstream revision `52017c623014d5c8f23bce90761d9f1df9a8a9e1`,
the corrected native Qt5 runner now passes the four selected SAM-HQ plugin
workflows three times (12/12 executions, actual outer exit 0); the frozen Qt6
candidate independently passes the same 12/12 selection. The Qt5 receipt
records 12 waited-for Xvfb children and unchanged runtime, plugin and test
binary identities. The earlier native launcher exit 125 remains INCOMPLETE.
See [the current parity audit](UPSTREAM_PARITY_AUDIT.md) and its
receipt-regression evidence.

The current generated ledger still has 204/204 configurations incomplete:
185 configurations have declared checkpoint matches, 187 have verified
source-role bindings, seventeen retain unbound roles, and none has full
current-candidate acceptance. The frozen YOLOv5s/MobileSAM source composition
now passes one independent ONNX comparison on each current Qt candidate: five
ordered labels match and all five mask IoUs are 1.0 against the 0.98 minimum;
the native plugin workflow passes three repetitions per Qt major. Eight
selected GUI receipts also qualify four SAM-HQ configurations across Qt5 and
Qt6. These scoped receipts do not establish complete visual, lifecycle,
model-matrix or native-host delivery parity. The current release declaration
preflight also reports ten unmet independent numeric contracts per CPU, CUDA
and Vulkan selection. These are metadata findings, not executed model results.

Paddle export dependency detection now enforces the inspected Ultralytics
8.4.135 x86-64 requirement `paddlepaddle>=3.0.0,<3.3.0`. The installed 3.3.1
environment is correctly rejected by the metadata check; real training,
export and output comparison remain unqualified. A standalone regression test
is registered in the qAnyLabeling CTest definitions and directly passed with
mocked package metadata for the compatible and out-of-range versions. CTest
discovery was regenerated in the Qt5 `build_app` tree and the test passed;
Qt6 CTest discovery and real model export remain unverified.
The frozen upstream application checks presence only; this candidate adds the
version constraint as an early check derived from its installed exporter.


### Published PULC projection and Qt5 acceptance scope — 2026-12-11

The older local-only PULC rows are superseded by the owning public attribute
catalog's pinned F32 download URLs and GGUF digests. qAnyLabeling now projects
those fields in GUI and batch paths, using the shared downloader and cache.
This is an implementation correction; the repaired Qt5 full gate and cold
person/vehicle download checks are pending. No additional configuration is
marked fully accepted. Local Qt6 gates are excluded from this continuation
at the user's request; the user owns Qt6 acceptance elsewhere, and wheel
work remains assigned to another workspace.

The repaired Qt5 focused run subsequently passed the PULC person/vehicle cold
download, checksum and attribute batch checks, together with OCR, FFmpeg and
sample-data checks. Its fifth entry, the original YOLOv8n car/bus OBB workflow,
failed before inference because its exact GGUF had not been prepared. The
attempt remains incomplete; the corrected serial retry and full Qt5 selection
have not yet supplied a complete receipt. Evidence is retained in
`/tmp/opencode/qany-qt5-full-20261211/qt5-verified/`.

### Frozen configuration identifier review — 2026-12-11

Eight table identifiers were corrected against the frozen upstream inventory:
Florence2 large FT, Remote Server, quantized SAM ViT-B, and five YOLO26s rows.
The table now has 204 unique identifiers with no missing or additional entries
relative to upstream `52017c623014d5c8f23bce90761d9f1df9a8a9e1`.
This review changes configuration identity only; model, numeric, workflow,
service and visual acceptance states are unchanged. The exact corrections and
set comparison are recorded in
`/tmp/opencode/qany-qt5-full-20261211/matrix-id-review-corrected.json`.

### Current Qt5 registered-gate result — 2026-12-11

The rebuilt Qt5 `build_app` candidate passed all 176 registered qAnyLabeling
CTest entries with zero failures or skips. Its exact car/bus OBB F32 CPU source
comparison passed four scenarios. The 36-step receipt also records the
selected upstream workflow comparisons, including three zero-pixel-difference
point-cloud geometry renders. The outer gate remains `INCOMPLETE`, not a full
model-matrix pass: after build, another workspace added only progress logging
to the unrelated multi-view reconstruction source, so the strict source guard
rejected whole-tree identity. The candidate binaries remained byte-identical
before and after the tests. See the current gate section in
`UPSTREAM_PARITY_AUDIT.md` and
`/tmp/opencode/qany-qt5-full-20261211/qt5-current/qt5-full-gate-adjudication.json`.
No additional configuration is fully accepted; all-204 source, accuracy,
quantization, backend, workflow, service and delivery requirements remain
open. A later slot-guarded Qt5 follow-up rebuilt `QANYLABELING_PLUGIN` and
`test_qyolo_tracker`, then passed both `test_qanylabeling_plugin` and
`test_qyolo_tracker` serially with zero skips and outer exit 0. This separately
verifies the edited translation resources and shared tracker test; it does not
alter the full-gate source identity result above. See
`/tmp/opencode/qany-qt5-full-20261211/qt5-followup/attempt-2/receipt.json`.
Qt6 and wheel work remain outside this local gate.

## Current unbound upstream configuration roles — 2026-12-11

At this checkpoint, 17 of 204 frozen configurations still lack at least one verified original source role. These rows are implementation/asset blockers, not accepted equivalents. The current snapshot is derived from `configuration-acceptance.json` (SHA-256 `bbfdf8d3ba275e7734a4e899e9be54259074f134c16fc16a43a9fcfe40c04754`) at upstream revision `52017c623014d5c8f23bce90761d9f1df9a8a9e1`; its complete machine-readable evidence remains in `/tmp/opencode/qany-original-sam-20261209/`.

| Configuration | Adapter | Unbound original roles | Current owner / blocker |
|---|---|---|---|
| `clrnet_tusimple_r18-r20230901` | `clrnet` | `model_path` | AICore lane result contract required: Native lane output and original CLRNet graph are not bound. |
| `edge_sam-r20231213` | `edge_sam` | `encoder_model_path`, `decoder_model_path` | sam3 (integration target; source roles unbound): Original EdgeSAM graph/decoder and optional Chinese-CLIP composition are not bound. |
| `edge_sam_with_chinese_clip-r20240131` | `edge_sam` | `encoder_model_path`, `decoder_model_path`, `txt_model_path`, `img_model_path`, `txt_extra_path`, `img_extra_path` | sam3 (integration target; source roles unbound): Original EdgeSAM graph/decoder and optional Chinese-CLIP composition are not bound. |
| `efficientvit_sam_l0_vit_h-r20230920` | `efficientvit_sam` | `encoder_model_path`, `decoder_model_path` | sam3 (integration target; source roles unbound): Original EfficientViT L0/L1 encoders and shared decoder are not bound. |
| `efficientvit_sam_l1_vit_h-r20230920` | `efficientvit_sam` | `encoder_model_path`, `decoder_model_path` | sam3 (integration target; source roles unbound): Original EfficientViT L0/L1 encoders and shared decoder are not bound. |
| `geco_sam_hq_vit_h-r20250330` | `geco` | `encoder_data_path`, `encoder_model_path`, `decoder_model_path` | sam3 (integration target; source roles unbound): Original counting decoder and SAM-HQ counting composition are not bound; ordinary SAM does not implement GeCo. |
| `grounding_dino_api-r20250415` | `grounding_dino_api` | service workflow | qAnyLabeling/GroundingDinoApiClient: The real DeepDataSpace service workflow remains unqualified by this candidate checkpoint. |
| `internimage_l_22kto1k_384-r20230520` | `internimage_cls` | `model_path` | yolo (integration target; source roles unbound): Original InternImage/DCNv3 graph is not bound. |
| `remote_server-r20251101` | `remote_server` | service workflow | qAnyLabeling/RemoteServerClient: The real upstream server workflow remains unqualified by this candidate checkpoint; mock protocol receipts have separate scope. |
| `rtmdet_m_coco_person_rtmo_m-r20240112` | `rtmdet_pose` | `det_model_path`, `pose_model_path` | yolo (integration target; source roles unbound): Original RTMDet plus RTMO pose composition is not bound. |
| `sam3_vit_h-r20260426` | `segment_anything_3` | `encoder_model_path`, `encoder_model_data_path`, `decoder_model_path`, `decoder_model_data_path`, `language_encoder_path`, `language_encoder_data_path` | sam3 (integration target; source roles unbound): The six original ONNX source roles are not bound; a different native SAM3 checkpoint does not qualify them. |
| `sam_med2d_vit_b-r20230901` | `sam_med2d` | `encoder_model_path`, `decoder_model_path` | sam3 (integration target; source roles unbound): Original Med2D adapter and distorted 256-pixel preprocessing are not bound; 1024-pixel original SAM is a different contract. |
| `upn-r20241128` | `upn` | `model_path` | grounding (integration target; source roles unbound): Original UPN proposal output and inference graph are not bound. |
| `yolo26s_trt-r20260419` | `yolo26` | `model_path` | yolo (integration target; source roles unbound): The original TensorRT engine is not bound; another model or backend is not source-checkpoint proof. |
| `yoloe_11s-r20250524` | `yoloe` | `model_path`, `model_pf_path`, `embedding_model_path` | yolo (integration target; source roles unbound): Original detector PT, text encoder and mobile-CLIP source roles are not completely identity-bound. |
| `yoloe_v8l-r20250524` | `yoloe` | `model_path`, `model_pf_path`, `embedding_model_path` | yolo (integration target; source roles unbound): Original detector PT, text encoder and mobile-CLIP source roles are not completely identity-bound. |
| `yolox_l_dwpose_ucoco-r20230820` | `yolox_dwpose` | `det_model_path`, `pose_model_path` | yolo (integration target; source roles unbound): Original YOLOX-L and whole-body RTMPose SimCC composition is not bound; an available YOLOX-S checkpoint is a different source. |

Zero configurations are fully accepted at this snapshot. Closing a row requires exact source-role identity plus its numeric, workflow, interaction, lifecycle, automation and applicable delivery evidence; neither a similar model nor the Qt5 registered suite closes it.


## Phase 3 porting readiness — 2026-12-11

This is a **read-only readiness and execution plan**, not model acceptance.
It reconciles all 17 entries in the frozen
`/tmp/opencode/qany-original-sam-20261209/unbound-configuration-reasons.json`
against local upstream `52017c623014d5c8f23bce90761d9f1df9a8a9e1`.
All 17 recipe SHA-256 values still match that snapshot. The baseline phrase
“11 missing families” denotes **11 configurations across nine adapter families**;
the other six configurations are unverified bindings (two services, SAM3,
a TensorRT recipe and two older YOLOE variants). None is closed by this plan.

### Cache and source limits

An exact-basename inventory of `/home/ludahai/cloudViewer_data`,
`/home/ludahai/.cache`, `/tmp/opencode` and the upstream checkout found **zero
candidates for the 34 distinct active asset URLs** below. This is a bounded
cache search, not proof that no mounted filesystem contains a differently
named copy. Directories `.git`, `node_modules`, `__pycache__` and virtualenvs
were excluded. Every URL below is copied from the frozen recipe, not guessed
from a newer release. No new assets were downloaded and no checkpoint was
executed for this readiness audit. Remote URL availability and exact ONNX
opsets, custom domains, tensor shapes and external-data checksums therefore
remain unverified. Required operator work below is an audit checklist,
not a fabricated graph-node inventory.

Related cached weights are not substitutes: native SAM2.1 Tiny q8_0 supports
the Wave 3 real AMD test; native SAM3, YOLO26s and YOLOE26 normal/PF GGUFs,
and a YOLOX-S ONNX reference also exist. Those files do not establish identity
with the SAM3 six-role export, YOLO26 TensorRT engine, YOLOE-11s/v8l checkpoints
or YOLOX-L/DWPose sources. Services have no local asset cache obligation.
Machine-readable exact URLs/cache roots/config hashes and per-config planning
fields are saved in `/tmp/opencode/wave3/phase3-readiness.json` and
`exact-asset-cache.json`.

### Reuse boundaries checked in current AICore

Read `tools/convert_dfine_onnx_gguf.py`, `src/tasks/dfine/model.cpp`,
`graph.cpp`, `session.cpp`, `src/tasks/sam3/sam3.cpp`, the SAM C API/cache
owner and public YOLO pose result accessors before choosing owners.
Paths in this subsection are relative to `core/AICore/`.

The D-FINE graph executor is useful shared internal machinery, **not an
arbitrary ONNX loader**. Its converter still validates a D-FINE decoder,
640-square geometry and integral/head metadata. The loader accepts only
`detect`, `segment`, `obb`, validates preprocessing/output enums, and binds
known graph inputs. Current session profiles already include YOLOX raw-pixel
top-left letterbox/grid decode, normalized boxes and other audited variants.
Reuse those paths instead of inventing another executor. Extend the existing
converter/task schema explicitly for non-square inputs, classification,
pose/SimCC, learned prompt inputs and lane outputs as each original graph
requires; never rename an unrelated graph to `dfine` to bypass validation.

Existing GGML lowering covers Conv/ConvTranspose, MatMul/Gemm, normalization,
GridSample, pooling/resize, reductions and tensor arithmetic/layout operations;
the host evaluator covers TopK, GatherND/GatherElements, shape/control plumbing
and data-dependent selectors. Support depends on ranks/layouts/attributes, not
just an op name: GGML has four tensor dimensions with limited batch folding.
DCNv3, exported lane ROI kernels, Swin/deformable-attention and embedded NMS
need an exact graph inventory before implementation or reuse is promised.

The SAM owner already owns encoder/decoder sessions, image-content/dimension/
neck cache identity, cancellation and public last timings. Add architecture
metadata and exact source conversion there. The public YOLO pose result has
model-defined keypoint counts/names/visibility; a new pose model need not
break the 17-point ABI. A lane/polyline result or multiple exemplar prompts
may need **additive** typed APIs; existing ABI layouts remain unchanged.

### Configuration-to-execution matrix

All asset-backed entries have zero exact-basename cache candidates in the
searched roots. “3Q” is source/service qualification of an existing owner,
not a new network port. Stage ordering is conditional on asset/operator audit.

| Configuration | Adapter | Stage | Native owner / execution dependency | Active asset roles |
|---|---|---|---|---|
| `clrnet_tusimple_r18-r20230901` | `clrnet` | 3C.1 | dfine internal graph executor + lane task owner | 1 |
| `edge_sam-r20231213` | `edge_sam` | 3A.1 | sam3 | 2 |
| `edge_sam_with_chinese_clip-r20240131` | `edge_sam` | 3A.1 | sam3 | 6 |
| `efficientvit_sam_l0_vit_h-r20230920` | `efficientvit_sam` | 3A.3 | sam3 | 2 |
| `efficientvit_sam_l1_vit_h-r20230920` | `efficientvit_sam` | 3A.3 | sam3 | 2 |
| `geco_sam_hq_vit_h-r20250330` | `geco` | 3D.2 | sam3 encoder + grounding/counting result owner | 3 |
| `grounding_dino_api-r20250415` | `grounding_dino_api` | 3Q service | existing GroundingDinoApiClient (remote service) | service; no weights |
| `internimage_l_22kto1k_384-r20230520` | `internimage_cls` | 3D.1 | dfine internal graph executor + classification result owner | 1 |
| `remote_server-r20251101` | `remote_server` | 3Q service | existing RemoteAutoLabelingClient (remote service) | service; no weights |
| `rtmdet_m_coco_person_rtmo_m-r20240112` | `rtmdet_pose` | 3B.2 | dfine graph executor + yolo pose result owner | 2 |
| `sam3_vit_h-r20260426` | `segment_anything_3` | 3Q SAM3 identity | existing sam3 | 6 |
| `sam_med2d_vit_b-r20230901` | `sam_med2d` | 3A.2 | sam3 | 2 |
| `upn-r20241128` | `upn` | 3C.2 | grounding task + dfine internal graph executor candidate | 1 |
| `yolo26s_trt-r20260419` | `yolo26` | 3Q TRT identity | existing yolo YOLO26 | 1 |
| `yoloe_11s-r20250524` | `yoloe` | 3D.3 YOLOE legacy | existing yolo + prompt/text encoder owner | 3 |
| `yoloe_v8l-r20250524` | `yoloe` | 3D.3 YOLOE legacy | existing yolo + prompt/text encoder owner | 3 |
| `yolox_l_dwpose_ucoco-r20230820` | `yolox_dwpose` | 3B.1 | dfine graph executor + yolo pose result owner | 2 |

### Per-configuration contracts and original URLs

Architecture details below distinguish the frozen adapter contract from
uninspected original graph internals. EdgeSAM's RepViT-M1/two-way decoder is
corroborated by its [official builder](https://github.com/chongzhou96/EdgeSAM/blob/master/edge_sam/build_sam.py).
SAM-Med2D ViT-B/adapters are corroborated by its
[official builder](https://github.com/OpenGVLab/SAM-Med2D/blob/main/segment_anything/build_sam.py).
EfficientViT here is the MIT multi-scale linear-attention SAM encoder, not the
similarly named Microsoft cascaded-attention classifier; see the
[EfficientViT-SAM paper](https://arxiv.org/abs/2402.05008).
These architecture references do not prove identity with the pinned ONNX files.

#### 1. `clrnet_tusimple_r18-r20230901`

Recipe: `configs/auto_labeling/clrnet_tusimple_r18.yaml`; SHA-256 `cf027f719e799464550ff35f74774eb81c5503961b4f0493a3221839bb506e3d`.

Architecture: CLRNet ResNet-18 TuSimple lane-prior refinement; 72 sample offsets / 71 strips. Exact exported lane ROI/custom operators are not inspectable until the ONNX is acquired.

Preprocessing and output: Original frame 1280x720; remove top 160, cubic resize 800x320, BGR /255 NCHW. Binary positive softmax, confidence 0.4, lane-distance NMS threshold 50, max 5 lanes; spline interpolate and restore source coordinates. Frozen adapter emits a line with two endpoints per lane, not a full polygon.

Missing work / operator audit: New non-square/cropped preprocessing and lane-prior/offset tensor schema. Audit Gather/GridSample or custom lane ROI export, implement exact lane-distance NMS and spline/clipping; existing dfine box decoder cannot be reused as-is.

Owner and ABI: No native typed lane result owner exists in the reviewed boundary. Plan an additive lane/polyline result/options API; never reinterpret lane tensors as detections or alter existing C struct layouts.

Original active assets (none found by exact basename in the searched roots):

- `model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v0.2.0/clrnet_tusimple_r18.onnx>

#### 2. `edge_sam-r20231213`

Recipe: `configs/auto_labeling/edge_sam.yaml`; SHA-256 `a847f66926123257efc3329fbf0379821136af279df8ae131ae6acf4712341c7`.

Architecture: EdgeSAM RepViT-M1 fused CNN image encoder plus 256-channel SAM prompt encoder/two-way mask decoder (2 layers, 8 heads); exported tensor inventory still requires the exact ONNX pair.

Preprocessing and output: RGB uint8 NCHW; resize longest side to 1024 with round-half-up. Encoder graph owns normalization/padding. Decoder takes image_embeddings/point_coords/point_labels. Choose mask by stability intersection(mask>1)/union(mask>-1), not the returned IoU score; resize to 1024 square, crop padded image extent, restore original size, threshold 0.

Missing work / operator audit: Implement RepViT depthwise/grouped Conv, fused branches, squeeze/excitation and resize semantics from the pinned graph; reuse SAM decoder operations only after name/shape/weight verification. Optional Chinese-CLIP needs its own ViT-B/16 image tower, Chinese text tokenizer/tower, external data and crop-to-class softmax/argmax.

Owner and ABI: Existing stride-aware SAM segmentation result and points/box prompt contracts suffice for plain EdgeSAM. Chinese-CLIP composition additionally needs owned text/image sessions and plugin cache_label propagation, not a fake SAM variant.

Original active assets (none found by exact basename in the searched roots):

- `encoder_model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v2.2.0/edge_sam_encoder.onnx>
- `decoder_model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v2.2.0/edge_sam_decoder.onnx>

#### 3. `edge_sam_with_chinese_clip-r20240131`

Recipe: `configs/auto_labeling/edge_sam_with_chinese_clip.yaml`; SHA-256 `bdebbf23ad55459cedcd240a82915d906b126a0f18c28dcfa0fb3bd07f63fca8`.

Architecture: EdgeSAM RepViT-M1 fused CNN image encoder plus 256-channel SAM prompt encoder/two-way mask decoder (2 layers, 8 heads); exported tensor inventory still requires the exact ONNX pair.

Preprocessing and output: RGB uint8 NCHW; resize longest side to 1024 with round-half-up. Encoder graph owns normalization/padding. Decoder takes image_embeddings/point_coords/point_labels. Choose mask by stability intersection(mask>1)/union(mask>-1), not the returned IoU score; resize to 1024 square, crop padded image extent, restore original size, threshold 0.

Missing work / operator audit: Implement RepViT depthwise/grouped Conv, fused branches, squeeze/excitation and resize semantics from the pinned graph; reuse SAM decoder operations only after name/shape/weight verification. Optional Chinese-CLIP needs its own ViT-B/16 image tower, Chinese text tokenizer/tower, external data and crop-to-class softmax/argmax.

Owner and ABI: Existing stride-aware SAM segmentation result and points/box prompt contracts suffice for plain EdgeSAM. Chinese-CLIP composition additionally needs owned text/image sessions and plugin cache_label propagation, not a fake SAM variant.

Original active assets (none found by exact basename in the searched roots):

- `encoder_model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v2.2.0/edge_sam_encoder.onnx>
- `decoder_model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v2.2.0/edge_sam_decoder.onnx>
- `txt_model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v2.3.1/vit-b-16.txt.fp16.onnx>
- `img_model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v2.3.1/vit-b-16.img.fp16.onnx>
- `txt_extra_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v2.3.1/vit-b-16.txt.fp16.onnx.extra_file>
- `img_extra_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v2.3.1/vit-b-16.img.fp16.onnx.extra_file>

#### 4. `efficientvit_sam_l0_vit_h-r20230920`

Recipe: `configs/auto_labeling/efficientvit_sam_l0_vit_h.yaml`; SHA-256 `78ca7e5f5dac5603c043fa588721bf6899bc5dbd916740d854dc6fd3cc9a7773`.

Architecture: MIT EfficientViT-SAM L0/L1 encoder with multi-scale linear attention and convolution/MBConv stages, connected to a SAM-H-style 256-channel prompt/mask decoder. L0 and L1 are separate encoder assets; decoder weight equality is not established.

Preprocessing and output: The frozen adapter sends raw HWC RGB directly to the ONNX encoder (SamEncoder._extract_feature); preprocessing therefore belongs inside that export. Do not add speculative NCHW normalization. Decoder expects 1x256x64x64 embedding, 1024 prompt coordinates, mask_input/has_mask_input/orig_im_size; restore original-size mask and apply shared polygon/box postprocessing.

Missing work / operator audit: Inspect exact encoder graph input layout/dynamic shape, internal resize/normalization, LiteMLA reductions and grouped convolutions. Add only unsupported kernels actually found. Preserve SAM decoder geometry and graph-owned preprocessing.

Owner and ABI: Existing SAM segmentation ABI is sufficient; add validated encoder architecture metadata and cache identity, not another public runtime.

Original active assets (none found by exact basename in the searched roots):

- `encoder_model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v0.2.4/efficientvit_sam_l0_vit_h.encoder.onnx>
- `decoder_model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v0.2.4/efficientvit_sam_l0_vit_h.decoder.onnx>

#### 5. `efficientvit_sam_l1_vit_h-r20230920`

Recipe: `configs/auto_labeling/efficientvit_sam_l1_vit_h.yaml`; SHA-256 `8635a0edac5630406c2670776707b059997d19b1e288447c8d8474ab5ba72c0b`.

Architecture: MIT EfficientViT-SAM L0/L1 encoder with multi-scale linear attention and convolution/MBConv stages, connected to a SAM-H-style 256-channel prompt/mask decoder. L0 and L1 are separate encoder assets; decoder weight equality is not established.

Preprocessing and output: The frozen adapter sends raw HWC RGB directly to the ONNX encoder (SamEncoder._extract_feature); preprocessing therefore belongs inside that export. Do not add speculative NCHW normalization. Decoder expects 1x256x64x64 embedding, 1024 prompt coordinates, mask_input/has_mask_input/orig_im_size; restore original-size mask and apply shared polygon/box postprocessing.

Missing work / operator audit: Inspect exact encoder graph input layout/dynamic shape, internal resize/normalization, LiteMLA reductions and grouped convolutions. Add only unsupported kernels actually found. Preserve SAM decoder geometry and graph-owned preprocessing.

Owner and ABI: Existing SAM segmentation ABI is sufficient; add validated encoder architecture metadata and cache identity, not another public runtime.

Original active assets (none found by exact basename in the searched roots):

- `encoder_model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v0.2.4/efficientvit_sam_l1_vit_h.encoder.onnx>
- `decoder_model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v0.2.4/efficientvit_sam_l1_vit_h.decoder.onnx>

#### 6. `geco_sam_hq_vit_h-r20250330`

Recipe: `configs/auto_labeling/geco_sam_hq_vit_h.yaml`; SHA-256 `0f1677e7201dedddb2ba669f9af0071310fc8b7c974c6f967ebc9286562ce2d3`.

Architecture: GeCo uses SAM-HQ ViT-H encoder with image_embeddings and hq_features plus a distinct exemplar-conditioned counting decoder; not the ordinary HQ segmentation decoder. Encoder has ONNX external data.

Preprocessing and output: Uniform longest-side scale to 1024 with floor, bottom/right zero pad, RGB /255 NCHW. Exemplar boxes scale by the same ratio. Decoder outputs normalized pred_bboxes + box_v; keep >max(box_v)/4, OpenCV XYWH NMS 0.5, clip [0,1], restore pixels via 1024/ratio.

Missing work / operator audit: Convert encoder and external weights, audit HQ intermediate features, multi-exemplar decoder attention/outputs and data-dependent filtering. Cache exact encoder outputs and exemplar state. Distinct learned decoder remains a port, not a catalog alias.

Owner and ABI: Segmentation ABI alone cannot express exemplar-conditioned box counting. Grounding typed boxes fit results; add an additive array-of-exemplars option/entry point with caller-owned input lifetime. Keep all sessions under one libAICore.

Original active assets (none found by exact basename in the searched roots):

- `encoder_data_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v3.0.0/GeCo_encoder_data.bin>
- `encoder_model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v3.0.0/GeCo_encoder.onnx>
- `decoder_model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v3.0.0/GeCo_decoder.onnx>

#### 7. `grounding_dino_api-r20250415`

Recipe: `configs/auto_labeling/grounding_dino_api.yaml`; SHA-256 `654aa8c989146d6e110e863491f0045f5390f689f244471727d811bcdaaa7f4a`.

Architecture: GroundingDINO detection service; architecture/weights are owned by the endpoint, not a local GGUF task.

Preprocessing and output: Configured iou_threshold 0.8/conf_threshold 0.25; submit authenticated detection task, poll status, decode returned boxes with exact service coordinate convention.

Missing work / operator audit: Live credential-authorized qualification of https://api.deepdataspace.com/v2/task/grounding_dino/detection and /v2/task_status/{task_uuid}; record protocol/version/errors/cancellation. No local ONNX operator port is appropriate.

Owner and ABI: No AICore ABI needed for remote transport. Mock protocol tests do not qualify the live service.

Original active assets: none; service endpoint/model is configured at runtime.

#### 8. `internimage_l_22kto1k_384-r20230520`

Recipe: `configs/auto_labeling/internimage_l_22kto1k_384.yaml`; SHA-256 `95cb2911508312d4c99280475a2f21bbdd3a13fea8bc48912aa09426a273dd8b`.

Architecture: InternImage-L, 22k pretraining to 1k classification, 384 input; DCNv3 hierarchical backbone. YAML pins 1000 class names; exact custom-op domain/group/offset layout needs the original ONNX.

Preprocessing and output: RGB square resize 384, /255, ImageNet mean 0.485/0.456/0.406 and std 0.229/0.224/0.225, NCHW. Softmax/argmax gives one-hot image flags; no annotation shapes, replace=false.

Missing work / operator audit: DCNv3 is not ordinary convolution. Inspect export for custom operator or decomposed bilinear sampling/grouped reductions; implement exact offsets/masks/LayerNorm layout, then a classification graph/session contract.

Owner and ABI: Existing classification scores/class-name result can carry output; internal dfine loader only accepts detect/segment/obb today, so add explicit classification ownership rather than pretending these logits are detection boxes.

Original active assets (none found by exact basename in the searched roots):

- `model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v2.1.0/internimage_l_22kto1k_384.onnx>

#### 9. `remote_server-r20251101`

Recipe: `configs/auto_labeling/remote_server.yaml`; SHA-256 `7e1e7a3da38c1e9ecb48ec7d3704cc2c287d7bf06da8b24ccb46ab0d377f08fd`.

Architecture: Runtime-selected Remote Server model; YAML has no weights or fixed endpoint.

Preprocessing and output: Negotiate model widgets/geometry, request/poll/image or video batch behavior and cancellation against a real configured server. timeout=180.

Missing work / operator audit: Live server URL/version/model identity and authorized credentials if required; no inference asset exists in this recipe. Snapshot id says r20251101 while YAML name is r20251104; preserve config SHA and expose identity discrepancy.

Owner and ABI: No native model port/ABI field required; qualify transport and server model provenance separately.

Original active assets: none; service endpoint/model is configured at runtime.

#### 10. `rtmdet_m_coco_person_rtmo_m-r20240112`

Recipe: `configs/auto_labeling/rtmdet_m_coco_person_rtmo_m.yaml`; SHA-256 `b189fb115fc100d7f298923c3334bff3f3a702c4941289b40df28b770f09cd57`.

Architecture: RTMDet-M COCO-person detector plus RTMO-M top-down-per-crop adapter. Both exact graphs are required; RTMO must not be substituted with RTMPose or YOLO pose.

Preprocessing and output: Detector uses top-left 114 pad and configured channel means 103.53/116.28/123.675, std 57.375/57.12/58.395; preserve actual channel order from adapter. Score threshold 0.45. Integer detector crop feeds RTMO with top-left 114 pad and no external normalization by default; use the first returned pose per crop, map 17 COCO names with confidence >=0.3 and add crop offsets/group IDs; optional person boxes.

Missing work / operator audit: Add RTMDet normalization profile and RTMO multi-output det/pose contract; verify exported NonMaxSuppression/dynamic selectors and decode boundary before choosing host-vs-GGML implementation.

Owner and ABI: Existing pose boxes/keypoints/names/visibility can express this result; add an internal two-model session/pipeline and truthful timing fields, not a YOLO architecture alias.

Original active assets (none found by exact basename in the searched roots):

- `det_model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v2.3.0/rtmdet_m_640-8xb32_coco-person.onnx>
- `pose_model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v2.3.0/rtmo_m.onnx>

#### 11. `sam3_vit_h-r20260426`

Recipe: `configs/auto_labeling/sam3_vit_h.yaml`; SHA-256 `82e6a426e97437f1edd003796973cccef88e5522c2e1d43fd71a96ff2e1c2f37`.

Architecture: SAM3 image encoder, language encoder and decoder, each with ONNX external data (six roles). Recipe vit_h name is not proof of a SAM1 ViT-H architecture.

Preprocessing and output: The frozen SAM3 wrapper linearly stretches RGB to graph H/W (fallback 1008), transposes HWC to CHW, and for float input applies ((pixel/255)-0.5)/0.5; uint8 stays uint8. It does not insert a batch axis, even when reading H/W from a four-dimensional input declaration: verify the actual export rank. osam CLIP tokenization uses context length 32. Image outputs are three positional encodings plus three FPN features; language outputs are mask/features/embeddings. Decoder receives original height/width int64 scalars and the first mark as normalized cxcywh (a point becomes a 0.01-square box), int64 labels and bool padding masks. Decoder outputs are reordered [2] masks, [1] scores, [0] boxes and filtered with strict score > confidence. Audit exact BPE/vocabulary and source tensor identities against all six roles.

Missing work / operator audit: Native SAM3 GGUF is cached, but exact six ONNX roles are absent. Map every original tensor/source revision, external data hash and tokenizer to native converter/runtime; capture independent numeric references. Architecture/runtime already exists; source identity remains unverified.

Owner and ABI: Use existing SAM3 text/segmentation contracts if exact comparison agrees. Add no alias until original-source/variant evidence exists.

Original active assets (none found by exact basename in the searched roots):

- `encoder_model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v3.0.0/sam3_image_encoder.onnx>
- `encoder_model_data_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v3.0.0/sam3_image_encoder.onnx.data>
- `decoder_model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v3.0.0/sam3_decoder.onnx>
- `decoder_model_data_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v3.0.0/sam3_decoder.onnx.data>
- `language_encoder_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v3.0.0/sam3_language_encoder.onnx>
- `language_encoder_data_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v3.0.0/sam3_language_encoder.onnx.data>

#### 12. `sam_med2d_vit_b-r20230901`

Recipe: `configs/auto_labeling/sam_med2d_vit_b.yaml`; SHA-256 `4e6a60be5c86bdae67ba216d79e691365ff68c92b62ce90a9e63d86193d0c3c9`.

Architecture: SAM-Med2D ViT-B: width 768, depth 12, 12 heads, global blocks 2/5/8/11, patch 16, per-block medical adapters; config input_size 256. Exact adapter tensor/op inventory awaits the original encoder.

Preprocessing and output: Normalize RGB with mean 123.675/116.28/103.53 and std 58.395/57.12/57.375 before square resize; NCHW float. Important: upstream passes INTER_NEAREST as the third positional resize argument (dst), so the locally checked OpenCV executes default LINEAR, not explicit NEAREST. Scale point x/y independently; derive embedding/mask extents from encoder input; preserve original-size decoder output and contour filtering.

Missing work / operator audit: Add medical adapter projections, 256 positional/relative-position shapes and exact prompt/mask dimensions to the existing SAM owner. Reuse ViT-B and mask decoder primitives, never alias the original 1024 SAM weights.

Owner and ABI: Existing SAM points/box/mask typed contracts suffice. Architecture metadata and preprocessing selection must be explicit and loader-validated.

Original active assets (none found by exact basename in the searched roots):

- `encoder_model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v0.2.0/sam-med2d_b.encoder.onnx>
- `decoder_model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v0.2.0/sam-med2d_b.decoder.onnx>

#### 13. `upn-r20241128`

Recipe: `configs/auto_labeling/upn.yaml`; SHA-256 `31c5d1b5b4781b67230b040800714687dc659185e6ea81c3f6419f717749e59e`.

Architecture: UPN large checkpoint: Swin-L 384/22k backbone, 5 feature levels, 900 queries, d_model 256, 8 heads, 6 encoder and 6 decoder layers, FFN 2048, deformable transformer; coarse/fine learned prompt modes. Source is PTH, not an ONNX export.

Preprocessing and output: RandomResize 800/max1333, RGB tensor + ImageNet mean/std. Decode normalized cxcywh and sigmoid logits to original xyxy; min-score and NMS. Constructor swaps conf/iou config keys (initial score=0.45, NMS=0.25); subsequent UI setters own actual values. Preserve this source behavior in its reference fixture.

Missing work / operator audit: First produce a deterministic export from the exact checkpoint with pinned code/config; audit Swin window partition/roll/masks, deformable attention sampling and prompt embeddings. Reuse existing GGML/host graph machinery only after defining multi-input prompt and proposal outputs.

Owner and ABI: Grounding-style typed boxes fit output. Coarse/fine mode needs an additive validated option or model metadata; no existing API may silently reinterpret text as a learned prompt.

Original active assets (none found by exact basename in the searched roots):

- `model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v2.5.0/upn_large.pth>

#### 14. `yolo26s_trt-r20260419`

Recipe: `configs/auto_labeling/yolo26s_trt.yaml`; SHA-256 `9b5e82e821d0a2cb3ac760666f72a2217fb8bbcb0edec3f42bf86a272d13b02d`.

Architecture: YOLO26s TensorRT .engine recipe; engine profile, precision and source export are opaque without the original asset/provenance.

Preprocessing and output: Qualify exact engine preprocessing, head decode/end-to-end output shape, confidence/NMS conventions versus native YOLO26s.

Missing work / operator audit: Native YOLO26s GGUF and related ONNX are cached, not the exact engine. Acquire engine and its source PT/ONNX+export revision; engine cannot be directly treated as GGUF. Compare TensorRT oracle to native across fixtures and verify plugin-free/embedded NMS contracts.

Owner and ABI: No new ABI assumed. Do not use backend equivalence or matching basename as source/weight equivalence.

Original active assets (none found by exact basename in the searched roots):

- `model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v3.0.0/yolo26s.engine>

#### 15. `yoloe_11s-r20250524`

Recipe: `configs/auto_labeling/yoloe_11s.yaml`; SHA-256 `c8138a6d649377bf72c5ae8fbc2d925c0b661e026959d36661a813d3980d8d02`.

Architecture: YOLOE-11s or YOLOE-v8l segmentation with normal and prompt-free checkpoints plus shared MobileCLIP-BLT. Existing YOLOE26 is a different source architecture/version.

Preprocessing and output: Audit exact normal/PF branch, text MobileCLIP tokenizer/embeddings, visual exemplars, label prompt normalization, boxes/prototype masks, NMS and mask restore against each recipe.

Missing work / operator audit: Acquire both segmentation checkpoints and MobileCLIP; export exact source version, inventory older backbone/head channel layouts and prompt contracts. Extend native YOLO architecture dispatch only for audited tensor schema; convert/check normal and PF independently.

Owner and ABI: Existing typed segmentation/class labels and prompt contracts may suffice after audit; explicit legacy variant metadata and owned text/visual prompt sessions are mandatory. No substitution of YOLOE26 weights.

Original active assets (none found by exact basename in the searched roots):

- `model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v3.0.0/yoloe-11s-seg.pt>
- `model_pf_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v3.0.0/yoloe-11s-seg-pf.pt>
- `embedding_model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v3.0.0/mobileclip_blt.pt>

#### 16. `yoloe_v8l-r20250524`

Recipe: `configs/auto_labeling/yoloe_v8l.yaml`; SHA-256 `5493a4a7225dd5d3a147ac4d3cf6083c3c3af8e98024f3e43d567307518e69f3`.

Architecture: YOLOE-11s or YOLOE-v8l segmentation with normal and prompt-free checkpoints plus shared MobileCLIP-BLT. Existing YOLOE26 is a different source architecture/version.

Preprocessing and output: Audit exact normal/PF branch, text MobileCLIP tokenizer/embeddings, visual exemplars, label prompt normalization, boxes/prototype masks, NMS and mask restore against each recipe.

Missing work / operator audit: Acquire both segmentation checkpoints and MobileCLIP; export exact source version, inventory older backbone/head channel layouts and prompt contracts. Extend native YOLO architecture dispatch only for audited tensor schema; convert/check normal and PF independently.

Owner and ABI: Existing typed segmentation/class labels and prompt contracts may suffice after audit; explicit legacy variant metadata and owned text/visual prompt sessions are mandatory. No substitution of YOLOE26 weights.

Original active assets (none found by exact basename in the searched roots):

- `model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v3.0.0/yoloe-v8l-seg.pt>
- `model_pf_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v3.0.0/yoloe-v8l-seg-pf.pt>
- `embedding_model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v3.0.0/mobileclip_blt.pt>

#### 17. `yolox_l_dwpose_ucoco-r20230820`

Recipe: `configs/auto_labeling/yolox_l_dwpose_ucoco.yaml`; SHA-256 `2d514abd8c8d5cdd454d184463b497274672bd4b3aa454ee5a4349e9ff50c900`.

Architecture: YOLOX-L person detector followed by DWPose RTMPose-L whole-body UCoco SimCC model (dw-ll_ucoco_384.onnx). Detector source is L, not the cached S export.

Preprocessing and output: Detector: top-left 114 pad, 640 RGB raw floats, strides 8/16/32, grid xy/exp wh, objectness*class score >0.3, class 0, class-agnostic NMS 0.45 with inclusive +1 area. Pose: per-person ROI, aspect-preserving affine with 1.25 padding, 288x384 input from the frozen RTMPose config, channel-wise mean/std, SimCC argmax/2 and inverse affine. Insert neck into 133 points and reorder MMPose/OpenPose indices; upstream labels are numeric strings and threshold is strictly >0.3.

Missing work / operator audit: YOLOX forward/decode already has native dfine-hosted ownership; convert the exact L source and prove preprocessing first. Add RTMPose graph output contract and SimCC/affine postprocess; inventory actual graph operators and dynamic ROI handling.

Owner and ABI: Existing pose result has model-defined kpt count/names and visibility, without a public 17-point cap. Extend internal ownership and annotation convention for 134 reordered points; no breaking ABI needed.

Original active assets (none found by exact basename in the searched roots):

- `det_model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v0.2.0/yolox_l.onnx>
- `pose_model_path`: <https://github.com/CVHub520/X-AnyLabeling/releases/download/v0.2.0/dw-ll_ucoco_384.onnx>

### Dispatchable execution order and acceptance dependencies

**Phase 3A starts with source acquisition and EdgeSAM, then SAM-Med2D and
EfficientViT L0/L1.** These share SAM prompt/mask infrastructure, exercise
encoder extensibility, and avoid designing a new public result contract.
Keep Chinese-CLIP labeling behind its own verified composition step after
plain EdgeSAM works. Exact ONNX inventory may reorder 3A.1 and 3A.2; do not
choose by guessed op counts.

| Stage | Concrete deliverable | Dependency / exit condition |
|---|---|---|
| 3A.0 | Acquire the exact EdgeSAM and Med2D pairs first; pin SHA-256, upstream export revision, license, ONNX opset/domains, external data, input/output shapes and all operator attributes | Use shared asset catalog/cache and one heavy slot. Produce CPU ONNX reference masks/scores for point, negative, box, mixed prompts, non-square/stride-aware images and two images/cache reset. No binding before original assets validate |
| 3A.1 | EdgeSAM RepViT encoder conversion/lowering in the SAM owner, exact stability selection and crop/resize postprocess | Compare f32 original ONNX embedding/decoder tensors and final masks independently; CPU first, then CUDA/Vulkan. Test cache reuse, cancellation, reload and plugin geometry |
| 3A.2 | Med2D ViT-B adapters/256 geometry and exact OpenCV preprocessing; reuse verified SAM decoder operations | Require original encoder/decoder tensor and mask fixtures. Do not “correct” the positional OpenCV resize call to explicit nearest without a separate upstream behavior decision |
| 3A.3 | EfficientViT L0 then L1; graph-owned HWC preprocessing and each decoder pair | Validate encoder layout/dynamic resize before kernels. Compare both original variants, not one renamed asset |
| 3B.1–2 | Exact YOLOX-L + DWPose, then RTMDet-M + RTMO; extend existing graph/task profiles and model-defined pose results | Preserve ROI affine, SimCC, neck/reordering, threshold boundary and multi-person/group semantics. Ground each detector and pose stage independently before full composition |
| 3C.1–2 | CLRNet typed lane owner and UPN learned-prompt proposals | Lane graph/line-result contract before catalog entry; checkpoint-to-ONNX export and deformable-attention inventory before UPN runtime work |
| 3D.1–3 | InternImage DCNv3, GeCo exemplar decoder, legacy YOLOE + optional Chinese-CLIP composition | Highest custom-op/source-composition risk. Audit exact DCNv3/export domains, exemplars and old YOLOE source architectures; never equate them with ordinary Conv/HQ-SAM/YOLOE26 |
| 3Q (independent qualification) | SAM3 six-role source mapping, YOLO26 engine/source provenance, two real remote services | Existing implementations remain unverified until original-source numeric or authorized live-service receipts pass; a new executor is not the missing deliverable |

For **every** new native family/variant, the Phase 3 implementation must update
the single AICore task catalog, stable asset destination and digests,
`test_catalog_dump_urls --json`, original-framework reference/probe,
`validation_manifest.json`, coverage/runner tests and plugin binding only after
that source identity exists. Keep one libAICore and public borrowed image views;
Qt/STL/ggml/private classes never cross the C ABI. Add contracts rather than
breaking existing structs/functions. Benchmark registration belongs to the
existing benchmark owner once Phase 3 scope permits changes outside this plugin.

Acceptance is original-framework numerical agreement for each task (embedding/
logits plus masks/boxes/lanes/keypoints and threshold/NMS boundaries), repeated
stable output, truthful common timing fields, cache/lifecycle/cancellation,
CPU/CUDA/Vulkan rows and supported quantizations, then plugin integration.
Use the task's strict numerical gates, not backend parity as upstream truth.
Performance claims require a separate controlled baseline build; the local
resource-capped Wave 3 run provides no performance claim. Native Qt6/platform
and installed-wheel delivery remain separate acceptance surfaces.


### Phase 3A execution receipt — 2026-12-11

This execution follows the authorized SAM-Med2D-first order, superseding only
this run's ordering in the earlier readiness plan. Frozen upstream remains
`52017c623014d5c8f23bce90761d9f1df9a8a9e1`. SAM-Med2D is verified locally as
F32 on CPU/CUDA and through the loaded Qt 5.15.2 plugin; this is not full
configuration/backend/quantization/visual acceptance. EdgeSAM has complete
original-source inventory and independent CPU references, with no partial
native implementation introduced.

| Configuration | Achieved in this execution | Remaining boundary |
|---|---|---|
| `sam_med2d_vit_b` | Exact original ONNX pair; lossless 382-tensor F32 GGUF; native 256-pixel ViT-B medical adapters and decoder in existing `libAICore`; seven independent CPU/CUDA numeric cases; cache/content reset, cancellation/reload; Qt5 point/box polygon geometry | Vulkan, other quantizations, complete visual/gesture corpus, Qt6/platform/wheel delivery and benchmark-owned full matrix remain unverified |
| `edge_sam` | Both exact ONNX exports and complete op/attribute/initializer/input/output inventories; seven frozen-class CPU ONNX embedding/logit/mask/score fixtures | Native RepViT converter/runtime, stability selection and plugin qualification are Phase 3A.2 |

#### Exact source and local artifact identity

| Exact source asset | Bytes | SHA-256 |
|---|---|---|
| `sam-med2d_b.encoder.onnx` | 1069013559 | `b54683b12dec94a6e538de906fbf12d43f6249bf29d8b595b63d0b3d617e0919` |
| `sam-med2d_b.decoder.onnx` | 16354178 | `7fa224f484c9fdcb2b8cbbfa82553e0d2e211da64553d54c503f6aef0ce18ef4` |
| `edge_sam_encoder.onnx` | 22036245 | `8d35ad4c6618f8a0ee9bade08920e266759e3f33fe15cb2d2b3655359e3fad26` |
| `edge_sam_decoder.onnx` | 18641271 | `bb4eb4f915ad63ef48a5903a1f0db3019bc7055c17076feffe857f5e17bc59b6` |

The Med2D files are the recipe's `v0.2.0` release assets and EdgeSAM files the
recipe's `v2.2.0` assets under
`https://github.com/CVHub520/X-AnyLabeling/releases/download/`; no replacement
weights or invented download endpoints were used. Exact full URLs are in
`/tmp/opencode/phase3a/acquisition.json`. Full ONNX inventories, including
all domains/opsets, node attributes, initializer shapes/dtypes/checksums and
I/O contracts, are in `/tmp/opencode/phase3a/inventory.json`.
Med2D uses default-domain opset 12; EdgeSAM uses default-domain opset 16.

`~/cloudViewer_data/extract/sam3_models/sam-med2d-vit-b-source-f32.gguf`:
1,084,999,584 bytes, SHA-256
`0508a518ebde46f090c5323ab6ee8e2659add9aff57165f4aea95669a93df05a`.
Its adjacent `.source.json` verifies all 382 F32 tensor shapes/counts/checksums
on a GGUF round trip. The task catalog uses family `sam-med2d` and an empty
URL (the existing C catalog accessor returns NULL for unpublished assets).
No automatic public download or published-model gate coverage is claimed.

#### Independent numeric and plugin evidence

| Backend | Minimum mask IoU | Minimum embedding cosine | Maximum embedding absolute error | Maximum decoder-logit absolute error | Maximum score absolute error |
|---|---|---|---|---|---|
| CPU F32 | 0.999967266775777 | 0.999999999998623 | 2.78279185295105e-06 | 0.000400543212890625 | 1.96695327758789e-06 |
| CUDA F32 | 0.999967266775777 | 0.999999999999524 | 2.19885259866714e-06 | 0.00037384033203125 | 4.17232513427734e-07 |

The seven cases are positive point, positive plus negative point, box, mixed
box/point, non-square padded-stride RGB, second image, and return to the first
image. CPU ONNX Runtime executes the unchanged frozen source class extracted
from upstream, with CPU sessions fixed to four intra-op threads and one
inter-op thread; it is independent of native ggml. Reference manifests pin
source/class/input/output hashes and library versions under
`/tmp/opencode/phase3a/references/{sam_med2d,edge_sam}/`.

Native preprocessing matches reference tensors exactly (maximum absolute
error 0). Repeated prompts on identical content/dimensions have
`preprocess_ms == 0`; changed content and the two-image sequence re-encode.
Cancellation before inference returns no result; free/load/encode succeeds.
The point case differs at one boundary pixel (30,550 versus 30,549 foreground
pixels), so this is near-exact numerical agreement, not bitwise mask identity.
Loaded Qt5 plugin point and box polygon raster IoUs are both 1.0 against the
frozen OpenCV contour geometry. All eight focused CTests pass with zero
failures/skips and outer exit 0; owned Xvfb/test children are reaped.

Receipts: `/tmp/opencode/phase3a/sam_med2d_numeric_receipt.json`,
`sam_med2d_cuda_numeric_receipt.json`, `production_numeric_receipt.json`,
`production_cuda_numeric_receipt.json`, `ctest-qt5.xml` and
`final-gates-v3.log`. Timing values are resource-capped diagnostic measurements,
not controlled performance evidence. Qt6 SDK/build trees are unavailable on
this host, so the mandatory cross-Qt gate remains incomplete. No benchmark or
CMake source was changed; the new test case was executed by an external CTest
overlay, and durable CTest/benchmark-matrix registration is still required
when those owning files can be changed and regenerated.

### Phase 3A.2 EdgeSAM execution receipt — 2026-12-11

This receipt advances plain `edge_sam-r20231213` beyond the preceding 3A.1
handoff. Frozen upstream is still
`52017c623014d5c8f23bce90761d9f1df9a8a9e1`; Chinese-CLIP composition is separate
and is not implemented or qualified by this receipt. Native inference stays in
`libAICore` ggml; ONNX is used only for offline conversion and independent
reference execution. Both enum owners append EdgeSAM value 6 without changing
previous values, C struct layouts, or function signatures.

Exact original release inputs (the already acquired `v2.2.0` recipe pair):

| Asset | Bytes | SHA-256 |
|---|---|---|
| `edge_sam_encoder.onnx` | 22036245 | `8d35ad4c6618f8a0ee9bade08920e266759e3f33fe15cb2d2b3655359e3fad26` |
| `edge_sam_decoder.onnx` | 18641271 | `bb4eb4f915ad63ef48a5903a1f0db3019bc7055c17076feffe857f5e17bc59b6` |
| `edge-sam-source-f32.gguf` | 38247808 | `d6109b200bd3cd35446d3e78050f6f6714e8a72f6d60a5da8ae1dabf736642bd` |

The converter's `--family edge_sam` rejects any source digest override and
validates the built-in pins before writing. The local GGUF has architecture
`edge_sam`, 387 losslessly preserved F32 tensors, and verified round-trip
counts/shapes/tensor SHA-256 values in its adjacent `.source.json`. It lives in
`~/cloudViewer_data/extract/sam3_models/`; its catalog family is `edge-sam`,
with NULL download URL until formal publication. No alternate weights or
fabricated public GGUF URL were introduced.

| Backend | Minimum mask IoU | Minimum embedding cosine | Maximum embedding absolute error | Maximum all-candidate logit absolute error | Maximum raw IoU-head absolute error | Maximum stability absolute error |
|---|---|---|---|---|---|---|
| CPU F32 | 1.0 | 0.9999999999976039 | 3.5762786865234375e-06 | 9.72747802734375e-05 | 5.960464477539062e-07 | 0.0 |
| CUDA F32 | 1.0 | 0.9999999999971668 | 4.0531158447265625e-06 | 9.822845458984375e-05 | 5.960464477539062e-07 | 0.0 |

All seven independent CPU ORT fixtures pass on both native backends: positive
point, positive plus negative point, box, mixed box/point, non-square image with
padded RGB row stride, second image, and return to the first image. References
remain `/tmp/opencode/phase3a/references/edge_sam/manifest.json`; the complete
opset/domain/op/attribute/initializer/shape inventory remains
`/tmp/opencode/phase3a/inventory.json`. Preprocessing tensor error is 0 for all
cases on both backends. All four decoder logits and raw IoU-head values are
compared independently, while selection uses the frozen stability ratio
`count(logits > 1) / count(logits > -1)`, not the raw IoU head. Selected mask
indices are `2,2,3,0,3,3,2`; stability ratios match exactly. The public F32
stability score differs from the double reference by at most
`2.8923688222270982e-08`.

The native graph implements the RepViT-M1 depthwise/branch/SE/FPN/neck encoder,
shared prompt/two-way decoder, longest-side 1024 round-half-up uint8 RGB resize,
encoder normalization/zero padding, independent rounded x/y prompt scaling,
256-to-1024 logit resize, crop to resized extent, original-size restoration and
threshold 0. The original graph's two FPN projections are bias-free.

Production `build_app/bin/libAICore.so` separately passes all seven final mask
and score comparisons on CPU and resolved `CUDA0`, cache hits with
`preprocess_ms == 0`, same-size content invalidation, two-image reset,
pre-request and in-flight cancellation returning no stale result, and clean
reload. CUDA runs explicitly load `/usr/local/cuda-11.8/lib64`, assert the
resolved CUDA backend, and audit no foreign compute process before and no
remaining compute process after execution. CPU fallback is not counted as CUDA.

The loaded Qt 5.15.2 plugin uses the single catalog picker, `edge_sam` YAML
mapping, `sam3-pvs`, embedded point/box prompts and existing contour handling.
Real point and box polygon raster IoUs are both 1.0 against independent ORT/
OpenCV geometry. Nine focused CTests pass (including Med2D, SAM2.1, original
SAM, SAM-HQ, CAPI and plugin regressions), zero failures/skips, outer exit 0;
owned test/Xvfb children are reaped. Builds use `-j4`, CTest `-j1`, inference
threads <=4, and every heavy step runs serially through `paseo-heavy`.

Receipts are under `/tmp/opencode/phase3a2/`: `report.json`,
`edge_sam_numeric_receipt.json`, `edge_sam_cuda_numeric_receipt.json`,
`production_numeric_receipt.json`, `production_cuda_numeric_receipt.json`,
`final-gates.json`, `final-gates.log`, `ctest-qt5.xml`, `source-checks.json` and
`preservation.json`. Temporary diagnostic exports stay outside the production
ABI. Earlier failed conversion/loader attempts remain in their original logs;
only completed successful reruns count as passing evidence.

This closes the requested local CPU F32 / CUDA F32 / Qt5 point-box scope,
not complete configuration acceptance. Qt6/platform gates, Vulkan/Metal,
additional quantizations, the full visual/gesture corpus, installed wheels,
publication and durable CTest/benchmark matrix registration remain unverified.
The external CTest overlay avoids editing/regenerating unrelated benchmark or
CMake files. Timings are resource-capped diagnostics, not performance claims.


### Phase 3A.3 EfficientViT-SAM L0/L1 execution receipt — 2026-12-11

Frozen upstream remains `52017c623014d5c8f23bce90761d9f1df9a8a9e1`.
This receipt covers `efficientvit_sam_l0_vit_h-r20230920` and
`efficientvit_sam_l1_vit_h-r20230920` as separate original exports. Enum value 7
is additive in both SAM owners; values 0–6, public C struct layouts and function
signatures are unchanged. All production inference remains in one `libAICore`
ggml runtime; ONNX Runtime is used only for independent offline references.

| Asset | Bytes | SHA-256 |
|---|---|---|
| `efficientvit_sam_l0_vit_h.encoder.onnx` | 122945733 | `9372e9883a4f14463c76d5cfe1b033dceffa88dc1b53b0abefa22d69c6590f92` |
| `efficientvit_sam_l0_vit_h.decoder.onnx` | 16391002 | `6337adb34eeee99e57e09d56164f5a05be7c567983e969586b1f9c66059b1ecb` |
| `efficientvit_sam_l1_vit_h.encoder.onnx` | 174388803 | `bfd8fe3c157a6971c83981987f5e899c7872137a79a788f24818c1eb872f2dab` |
| `efficientvit_sam_l1_vit_h.decoder.onnx` | 16391194 | `eff88fbe7ed23c15e1d028c8b94140f2579c2fa7ce8b17a0634801c9ed84c45e` |
| `efficientvit-sam-l0-vit-h-source-f32.gguf` | 139149248 | `00603b125425f3ce4c5f22403f63281f19fb58de9a890bc2454ce4bc7ecda995` |
| `efficientvit-sam-l1-vit-h-source-f32.gguf` | 190564224 | `0f37c33d61dd75067e668f119818d56acff7801677446ce705749723e3ac3b48` |

The offline `--family efficientvit_sam --variant l0|l1` converter rejects
source digest overrides, validates the exact built-in source pair before
writing, stores explicit architecture `efficientvit_sam`, variant/stage/resize/
crop hparams, and round-trips every F32 tensor's shape and SHA-256. Adjacent
`.source.json` receipts record tensor inventories and checksums. Both files
live in `~/cloudViewer_data/extract/sam3_models/`; the single public catalog
family is `efficientvit-sam` and both download URLs stay NULL until published.
Converted tensor counts: L0 261, L1 311.

The pinned graphs, rather than assumed dynamic preprocessing, define this
port: uint8 RGB HWC input is transposed/cast, resized to **fixed 384x512** with
the exported `pytorch_half_pixel` arithmetic, rounded to even, cast to uint8,
normalized with ImageNet mean/std and zero-padded at the bottom to 512x512.
The coordinate calculation divides by the rounded F32 resize scale. This
distinction changes 37 input values in the non-square reference if replaced by
multiplication with a reciprocal. Native preprocessing matches all reference
tensor values exactly. Prompts still use the frozen Python longest-side 1024
round-half-up, independent x/y scaling. Decoder normalization epsilon is 1e-6.
The first of four mask scores receives `(point_count - 2.5) * 1000` before
argmax; selected low logits resize to 1024 square, crop to **fixed 768x1024**,
restore the original image size, and threshold at zero. These fixed export
semantics are deliberately preserved for non-square inputs.

Native encoder lowering includes fused/MBConv/depthwise/grouped convolutions,
export-order tanh GELU, multi-scale LiteMLA linear attention, bicubic FPN and
neck normalization. L0 and L1 have distinct 4/6 attention/stage depths and 4/8
neck depths. Each source encoder and decoder is independently pinned; their
decoder file digests differ and no decoder or model alias is assumed.

Each variant has seven independent CPU ORT fixtures: positive point,
positive/negative point, box, mixed box/point, non-square RGB with padded row
stride, second same-sized image, and return to the first image. The original
unmodified frozen encoder/decoder classes execute in CPU ORT (four intra-op,
one inter-op thread); graph output taps separately capture preprocessing and
all four decoder logits/scores. Full original ONNX opset/domain/operator/
attribute/initializer/tensor inventories are in
`/tmp/opencode/phase3a3/inventory.json`; references and hashes are in
`/tmp/opencode/phase3a3/references/{l0,l1}/manifest.json`.

| Variant / backend | Minimum mask IoU | Minimum embedding cosine | Maximum embedding absolute error | Maximum all-candidate logits absolute error | Maximum raw score absolute error |
|---|---|---|---|---|---|
| L0 / CPU F32 | 1.0 | 0.9999999999683008 | 1.214444637298584e-05 | 0.00167083740234375 | 1.4573335647583008e-05 |
| L0 / CUDA0 F32 | 0.9999829030603522 | 0.9999999999541795 | 2.0019710063934326e-05 | 0.00296783447265625 | 2.804398536682129e-05 |
| L1 / CPU F32 | 0.9999860633004892 | 0.9999999998791717 | 2.250075340270996e-05 | 0.0045680999755859375 | 2.9921531677246094e-05 |
| L1 / CUDA0 F32 | 1.0 | 0.9999999998297938 | 3.159046173095703e-05 | 0.0009050369262695312 | 3.2782554626464844e-06 |


Production `build_app/bin/libAICore.so` independently passes all fourteen mask/
score comparisons on CPU and explicit `cuda:0` resolved as `CUDA0`, plus cache
hits (`preprocess_ms == 0`), dimension and same-dimension content invalidation,
two-image reset, pre-request and in-flight cancellation returning no stale
result, and reload. CUDA uses `/usr/local/cuda-11.8/lib64`; before/after GPU
audits contain no compute processes and no foreign PID is touched. CUDA
fallback is not counted as a pass. The encoder's existing scheduler can place
custom normalization on its CPU support backend; this receipt does not claim
every operation executes on GPU. Diagnostic tensor exports exist only in the
temporary diagnostic library; they do not extend the production C ABI.

Loaded Qt 5.15.2 plugin point/box polygon IoUs against independent ORT/OpenCV
contours are L0 1.0/1.0 and L1
1.0/1.0. Eleven focused CTests pass,
zero failures/skips, outer exit 0, with owned test/Xvfb descendants reaped.
The selection includes SAM2.1 negative prompting, original SAM, SAM-HQ,
SAM-Med2D, EdgeSAM, CAPI, canvas, polygon and loaded-plugin regressions.

`AnnotationWindow.cpp` selects both local entries from the existing catalog,
maps `efficientvit_sam` recipes to `sam3-pvs`, and identifies exactly one L0/L1
variant from recipe name/model_path. Existing embedded SAM prompt controls are
reused. `AnnotationWorker.cpp` routes enum 7 through the existing refined mask
contour owner. The shared source-SAM loaded-plugin test accepts
`--efficientvit-sam l0|l1 manifest.json`; both catalog rows have focused CAPI
contract checks (family, size, digest, NULL URL). No parallel model table,
task library or public diagnostic interface was added.

Machine-readable handoff: `/tmp/opencode/phase3a3/report.json`. Supporting
evidence includes `acquisition.json`, `inventory.json`, `numeric/{l0,l1}/
{cpu,cuda:0}/{diagnostic,production}/receipt.json`, CUDA pre/postflight audits,
`production-qt5-final.log`, `ctest-qt5.xml`, `source-checks.json`,
`preservation.json`, `modified-files.json` and `phase3a3.patch`. Formatting
dry-run, scoped staged/unstaged `git diff --check`, and converter `py_compile`
pass. The original staged patch is byte-identical; existing Wave 1–3, Med2D
and EdgeSAM code is extended in place. Unrelated concurrent edits are retained;
their current byte equality is not asserted. No unrelated benchmark/CMake,
wheel, workflow or depth file was edited by this task.

Acceptance is limited to these local CPU F32 / CUDA0 F32 / Qt5 point-box
checks. Qt6 production trees (6.4/6.10), native Windows/macOS, Vulkan/Metal,
additional quantizations, full visual/gesture corpus, installed-wheel
qualification and public GGUF publication remain unverified. The available
`build_app_qt6` is an isolated temporary Qt 6.5 harness, not a production
qAnyLabeling tree; it is not counted as the cross-Qt gate. New model CTests use
an external overlay because benchmark/CMake changes were explicitly excluded;
durable registration is deferred. Resource-capped timings establish no
performance claim. Earlier failed development probes remain in their logs and
are excluded from final pass receipts.


## Phase 3B.0 / 3B.1 — exact YOLOX-L + DWPose (strict acceptance incomplete)

Frozen source: `X-AnyLabeling-GGML@52017c623014d5c8f23bce90761d9f1df9a8a9e1`.
Step 3B.0 acquisition, inventories and independent CPU ORT references are
available for both recipes. Step 3B.1 is implemented and builds, but **has not
passed strict decoded-keypoint/composition or loaded Qt5 plugin parity**.
Do not count this entry as a completed upstream-parity row or release evidence.

The exact frozen YAML SHA-256 values are
`2d514abd8c8d5cdd454d184463b497274672bd4b3aa454ee5a4349e9ff50c900`
(YOLOX-L/DWPose) and
`b189fb115fc100d7f298923c3334bff3f3a702c4941289b40df28b770f09cd57`
(RTMDet-M/RTMO-M). Original release URLs, source-module hashes and complete
ONNX opset/domain/operator/attribute/tensor inventories are recorded in
**unavailable historical receipt group** ([absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)).

| Exact original asset | Bytes | SHA-256 |
|---|---|---|
| `yolox_l.onnx` | 216746733 | `7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411` |
| `dw-ll_ucoco_384.onnx` | 134399116 | `724f4ff2439ed61afb86fb8a1951ec39c6220682803b4a8bd4f598cd913b1843` |
| `rtmdet_m_640-8xb32_coco-person.onnx` | 109314529 | `a97c18335d99de33662cab14f865af7732c38548b264f7083cef9a8e9538d111` |
| `rtmo_m.onnx` | 89269977 | `750d872151ff4652f02c738efc3a547e112ce9b688fe920bc17f948e8c3afdac` |

Independent frozen-source CPU ORT fixtures live in
**unavailable historical receipt group** ([absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)).
They cover the pinned bus image, single-person non-square crop, empty negative,
and padded row-stride input, with per-stage raw outputs, crop/affine metadata,
ordered points and final shapes. `threshold-boundaries.json` captures float32
values below/equal/above the recipe thresholds: YOLOX/DWPose strict `>0.3`,
RTMDet strict `>0.45`, and RTMO's frozen `>=0.3` visibility behavior. RTMDet
references were regenerated with the exact YAML detector threshold `0.45`;
the superseded `0.3` reference is retained under
`reference-threshold-correction/` and is not current evidence.
The requested negative contract is zero people (the frozen YOLOX wrapper has
an empty-detection undefined-local/fallback defect). Requested per-person
`group_id`s are added to frozen numeric point labels; the frozen point-shape
constructor itself omitted group IDs. The original DWPose wrapper uses OpenCV
DNN; these independent references intentionally use requested CPU ORT.

Both local conversions preserve F32 initializer bytes with round-trip SHA
checks; DWPose batch specialization/shape normalization is validated against
original ONNX CPU ORT. Cache: `~/cloudViewer_data/extract/dfine_models/`.
`yolox_l-source-f32.gguf` SHA-256:
`821e8c0ba4874a27116f4ef34fed75baef50306aae43abc1331de2c57b7597a0`.
`dwpose_ll_ucoco_384-source-f32.gguf` SHA-256:
`174252e9e42253e4405817c0d2be928ac98216019fa726dbdbe3f6092d6d67a1`.
Both catalog URLs remain NULL; no YOLOX-S or YOLO-pose substitution is used.

The existing compiled dfine owners now support non-square 384x288 DWPose,
audited GlobalAveragePool/HardSigmoid/broadcast lowering, BGR per-channel
normalization, 1.25 affine crop padding, SimCC argmax/split-ratio decoding,
neck insertion and 133-to-134 MMPose/OpenPose reordering. Public C ABI additions
provide pipeline/catalog queries, typed keypoints, raw SimCC access and actual
stage-backend queries; no existing layout, field order, signature or enum value
was changed. The catalog-driven plugin picker and `yolox_dwpose` YAML mapping
use this public pipeline; the worker emits numeric `point` labels with strict
`>0.3` visibility and per-person group IDs. No CMake or benchmark owner was
changed and no new compiled C++ file was added.

Latest strict numerical receipts: `cpu-final.json` (exit 1), `cuda-full.json`
(exit 1), summarized in `yolox_dwpose_numeric_receipt.json`. Thresholds are
boxes 0.01 px, detector score 1e-4, raw SimCC 1e-3, points 0.01 px and point
score 1e-3, with exact visibility/order. Maximum absolute errors:

| Backend | Stage 1 box px | Stage 1 score | Stage 2 raw SimCC | Stage 2 decoded point px | Composition point px | Verdict |
|---|---|---|---|---|---|---|
| CPU F32 | 9.1552734375e-05 | 1.78813934326e-07 | 3.36766242981e-06 | 0.788153092066 | 0.788137833277 | FAIL |
| CUDA0 F32 | 0.000152587890625 | 3.57627868652e-07 | 8.24779272079e-06 | 0.788153092066 | 0.788137833277 | FAIL |

Stage 1 boxes/scores and Stage 2 logits pass their numeric limits, but decoded
points fail. In the single-person fixture, original SimCC point 56 y bins
138/139 differ by only `8.940696716308594e-8` in the reference, and both native
backends choose the neighboring bin (reordered point 57; visible score about
0.470008). Independent ORT with optimizations disabled also chooses that bin;
this diagnostic is not a replacement reference. Small detector-box differences
also change quantized affine samples and can flip composition keypoints.
`composition-diagnosis.json` isolates native-box ORT inference; additional
crop diagnosis is in `native-crop-diagnosis.json`. The final owner-local fix
reproduces the frozen three-point double LU affine solve and fixed-point warp
sampling, rather than the algebraically equivalent analytic inverse. This fixes
the CPU multi-person/stride composition error (0.762798 px before the fix;
9.473165e-05 px maximum after it). `affine-matrix-diagnosis.json` verifies zero
sample differences for the LU formulation on all ten tested native boxes.
Latest per-case results: CPU multi-person, negative and stride pass; CPU single
fails. CUDA negative passes; CUDA single fails decoded parity and CUDA multi/
stride fail composition (0.735881 px). In the CUDA person-2 diagnostic, frozen
ORT on the native detector box reproduces the 0.735879 px shift, with native
pose versus that independent ORT within 3.016e-05 px. Superseded receipts are
preserved in `before-lu-affine-fix/`. No tolerance, argmax bias, reference
optimization or fixture selection was changed to hide these failures.

Negative zero detections, padded-stride equivalence, repeated determinism,
error clearing, reload, and timing valid-fields checks pass in both probes.
CUDA explicitly loads `/usr/local/cuda-11.8/lib64`, requests `cuda:0`, resolves
both stages as `CUDA0`, and rejects unsupported operations/CPU graph fallback.
GPU compute audits before/after are empty. Stage timings are reported with
valid_fields 23; resource-capped runs establish no performance claim.

Production `libAICore.so`, `QANYLABELING_PLUGIN`, dfine contract and loaded-plugin
test targets build successfully (`build-lu-affine.log`, build exit 0).
Focused Qt 5.15.2 CTest has **1 pass, 1 failure, 0 skips**, exit 8:
`phase3b_dfine_contract` passes all six cases; `phase3b_qt5_dwpose` fails strict
point geometry. Loaded-plugin captures retain 458/132/0/458 shapes for the four
fixtures, matching numeric labels, person group IDs and visibility counts;
these partial checks do not override the geometry failure. Evidence:
`ctest-qt5.xml`, `ctest-qt5.log`, `plugin-captures/`, `gpu-qt-exits.json`.
The final build/CPU/CUDA/Qt driver (`affine-fix-exits.json`) exits 1;
CPU and CUDA probes exit 1, and CTest exits 8; owned Xvfb is reaped and remaining
owned children are zero. The requested outer-exit-0/zero-failure gate is unmet.

Step 3B.2 is ready for a separate runtime dispatch: exact RTMDet-M/RTMO-M assets,
complete inventories and four-case references are present; no partial native
RTMDet/RTMO runtime was added. RTMDet exports dynamic post-NMS detections/labels
(including NonMaxSuppression, TopK, Where, Expand/Tile); RTMO exports dynamic
pose detections/keypoints (including Erf, Gemm, ReduceMean, Pow, Cos/Sin, Range
and NonMaxSuppression). Preserve frozen integer crop, first returned pose and
point-coordinate conventions; do not substitute YOLO pose.

Handoff: **unavailable receipt E008** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)); scoped delta and preservation
receipt: `phase3b.patch`, `preservation.json`, `modified-files.json`.
Formatting dry-run, scoped staged/unstaged diff checks, converter/probe
`py_compile` and additive-header diff checks are recorded in `source-checks.json`.
The original staged patch remains byte-identical; concurrent edits are retained,
not attributed to this task. Preexisting untracked-file bytes were not fully
snapshotted, so their byte equality is not asserted. No reset/stash/staging or
unrelated CMake/benchmark/wheel/workflow/depth edit was performed by this task.

Remaining acceptance: resolve near-tied raw SimCC argmax and composition crop
sensitivity without weakening the frozen reference, then rerun CPU/CUDA0 and
loaded-plugin gates. Full existing dfine/YOLOX-S regression selection, dedicated
custom-YAML execution, Qt6 production 6.4/6.10, Windows/macOS, Vulkan/Metal,
other quantizations, installed-wheel and public artifact qualification are
unverified. `tested-binaries.json` records hashes captured immediately after
the final run; there was no independent before/after binary-identity audit of
the shared build tree, so they do not guarantee identity after concurrent builds. External CTest overlay registration is
local evidence only; durable registration remains outside the permitted CMake
scope. Numerical backend accumulation research may require a separately scoped
ggml kernel/ordered-patch change; this phase does not modify those owners.


## Phase 3B.2 — RTMDet-M + RTMO-M native F32 acceptance (2026-12-12)

This section records the separate `rtmdet_m_coco_person_rtmo_m-r20240112`
pipeline against frozen X-AnyLabeling-GGML
`52017c623014d5c8f23bce90761d9f1df9a8a9e1`. It does not change the
preceding Phase 3B.1 DWPose tie/discontinuity verdict. Evidence root:
`/tmp/opencode/phase3b2/`; final handoff: `report.json`; combined machine-readable
numerical receipt: `rtmdet_pose_numeric_receipt.json`.

Pinned artifacts (SHA-256; local GGUF catalog URLs remain `NULL`):

- `rtmdet_m_640-8xb32_coco-person.onnx`: `a97c18335d99de33662cab14f865af7732c38548b264f7083cef9a8e9538d111`
- `rtmo_m.onnx`: `750d872151ff4652f02c738efc3a547e112ce9b688fe920bc17f948e8c3afdac`
- `rtmdet_m_coco_person-source-f32.gguf`: `3717eeeb1af9a125a43080e9c743e8fca220f48c06be294b155b3a97639cf174`
- `rtmo_m-source-f32.gguf`: `63a563d573daef13034e038e50719f553f8f63d3e7ff011823aaafb57249e874`

Independent frozen CPU ORT references, with maximum absolute errors below.
The negative fixture returns zero people (zero entries below mean no outputs).
All thresholds remain unchanged: boxes/raw/decoded keypoints <= 0.01 px, detector
scores <= 1e-4, keypoint scores <= 1e-3, exact COCO-17 names and visibility >= 0.3.

| Backend | Fixture | Box px | Det score | Raw pose px | Decoded px | Pose score | Composition px |
|---|---|---:|---:|---:|---:|---:|---:|
| cpu | multi_person | 0.00039672852 | 1.1920929e-07 | 0.0010375977 | 0.00024032593 | 1.0728836e-06 | 0.00024032593 |
| cpu | single_person_nonsquare | 6.1035156e-05 | 5.364418e-07 | 0.00042724609 | 7.6293945e-05 | 5.9604645e-07 | 7.6293945e-05 |
| cpu | negative | 0 | 0 | 0 | 0 | 0 | 0 |
| cpu | stride_aware | 0.00039672852 | 1.1920929e-07 | 0.0010375977 | 0.00024032593 | 1.0728836e-06 | 0.00024032593 |
| CUDA0 | multi_person | 0.00039672852 | 2.3841858e-07 | 0.00071716309 | 0.00020217896 | 1.7285347e-06 | 0.00020217896 |
| CUDA0 | single_person_nonsquare | 4.5776367e-05 | 8.3446503e-07 | 0.00054931641 | 0.0001373291 | 1.3113022e-06 | 0.0001373291 |
| CUDA0 | negative | 0 | 0 | 0 | 0 | 0 | 0 |
| CUDA0 | stride_aware | 0.00039672852 | 2.3841858e-07 | 0.00071716309 | 0.00020217896 | 1.7285347e-06 | 0.00020217896 |

Production Qt 5.15.2 build of `AICore`, `QANYLABELING_PLUGIN`,
`test_dfine_capi_contract` and `test_qanylabeling_run_path` passes
(`build-final.log`). CPU and explicit `cuda:0` probes each pass all four
fixtures (`cpu-final.json`, `cuda-full.json`). Both physical stage backends
are asserted CPU or CUDA0 as requested; GPU graph operations reject CPU
fallback. CPU selector/shape boundaries are explicit. CUDA uses
`/usr/local/cuda-11.8/lib64` first in `LD_LIBRARY_PATH`; GPU compute audits
before/after are empty. Timing valid_fields is 23; repeat, error clearing and
reload checks pass. These capped runs establish no performance claim.

Loaded Qt5 plugin CTest and the seven-case dfine C ABI contract each pass three
consecutive runs, 0 failures, 0 skips (`ctest-qt5.xml`, `ctest-qt5.log`).
Real RGBA plugin sidecars contain 42/7/0/42 ordered shapes for multi-person,
single non-square, empty negative and padded-stride fixtures, including exact
labels, group IDs, integer rectangle corners and point geometry. Captures:
`qt5-shapes/`. The final serial `paseo-heavy` driver exits 0; owned Xvfb is
reaped and remaining owned children are zero (`gpu-qt-exits.json`). Binary
hashes are identical before/after verification (`tested-binaries-*.json`).

Remaining boundaries: Qt6 production 6.4/6.10 acceptance is unverified: the
local Qt6 cache points to deleted `/tmp/acv-parity-qt6-src`, and the available
Qt6 6.5.3 setup is not either required production tree. No Windows/macOS,
Vulkan/Metal, quantized variants, installed-wheel, published-asset or complete
existing D-FINE/YOLOX-S regression matrix is claimed. Custom YAML mapping is
implemented; dedicated custom-YAML execution was not run. The external CTest
overlay is local registration because CMake changes are outside this scope.
The earlier DWPose raw SimCC tie remains an independent unresolved boundary.


## Phase 3C.0 / 3C.1 — exact CLRNet native lane port and UPN readiness (2026-12-12)

Frozen source: X-AnyLabeling-GGML `52017c623014d5c8f23bce90761d9f1df9a8a9e1`.
Evidence root: `/tmp/opencode/phase3c/`; final handoff: `report.json`;
combined numeric receipt: `clrnet_numeric_receipt.json`. This selected CLRNet
acceptance supersedes earlier unbound/DeepLSD-substitution rows for
`clrnet_tusimple_r18-r20230901`; DeepLSD is not used by this lane path.

The exact original ONNX is 61,906,660 bytes, SHA-256
`a21ef1eed82f4f5787dafea8430f6fb49cd253f5b90a223ffc515ddf1f438ea1`.
`inventory.json` records all 473 nodes, their attributes, 156 initializers,
opset 11, F32 `[1,3,320,800]` input and `[1,192,78]` lane output. Lossless
initializer round-trip verification passes. The local F32 GGUF is
`~/cloudViewer_data/extract/dfine_models/clrnet_tusimple_r18-source-f32.gguf`,
SHA-256 `8511bd0aabcf9ff1be29455e424d814be0689d3b84b84b4de09245ee0539fe5c`;
its catalog URL remains `NULL`.

| Verified surface | Result / evidence |
|---|---|
| CPU F32 vs independent frozen CPU ORT | Four fixtures pass; raw max 3.8146973e-6, spline max 0.000191460 px |
| Physical CUDA0 F32 vs independent frozen CPU ORT | Four fixtures pass; raw max 1.0251999e-5, spline max 0.000556380 px; zero device-compute CPU fallback |
| Restored lanes and emitted endpoints | Exact integer coordinates, lane counts 3/3/0/3 for canonical/non-square/blank/padded stride |
| Loaded Qt 5.15.2 plugin | Real RGBA sidecars match frozen `line`, `lane1...`, endpoints, group/flags and unset score; three consecutive passes |
| C ABI and RTMDet regression | Eight C ABI cases, RTMDet numeric CUDA0 and loaded Qt5 RTMDet checks pass; CTests repeat three times, 0 failures / 0 skips |
| Serial wrapper / ownership | Final outer exit 0; clean GPU compute audits; Xvfb reaped; zero remaining owned children |

The numeric thresholds remain raw <= 1e-3, scores <= 1e-4, spline and restored
coordinates <= 0.01 px. No discrete NMS exception was needed. Repeated runs,
reload, padded stride and failed-call result/error clearing pass; timing mask
is 23. This is resource-capped correctness evidence, not a performance result.

UPN readiness (Phase 3C.2 handoff only): original `upn_large.pth` acquired,
874,752,378 bytes, SHA-256
`e0714728a94b471d5e3a6794860f300c5ff53afe9035c8c012543f12eaf41864`.
`upn_inventory.json` records all 701 state entries with individual shapes and
dtypes, frozen source/config hashes, Swin-L / 900-query / 6+6-layer architecture
and exact import errors. Independent coarse/fine CPU references are blocked:
external `chatrex` and `mmengine` are missing and the frozen service hardcodes
CUDA. `references/upn/manifest.json` records the blocker, with no fabricated
fixtures. No UPN native runtime was added.

Required production Qt6 6.4/6.10 acceptance remains unverified: those trees are
absent and the available Qt6 cache points to deleted temporary source/prefix
paths. Thus the complete cross-Qt compatibility gate is incomplete. Windows,
macOS, Vulkan/Metal, quantized variants, installed wheels, full D-FINE/YOLOX
regression matrix and dedicated custom-YAML execution are not covered here.

### Phase 3D.1 execution receipt — 2026-12-12 (incomplete)

Frozen upstream is `52017c623014d5c8f23bce90761d9f1df9a8a9e1`. Exact InternImage-L ONNX was acquired (894,600,412 bytes; SHA-256 `2c249a28e75f623cf72a608bc6c4fbdbb92045d9436bec858f66e3f79fe98ea4`). The complete operator/attribute/initializer inventory is **unavailable receipt E011** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) (SHA-256 `f0df1b8008de44d99d4076883d68d409a4f1ea4577841449ef070f1021c35a68`): opset 16, default ONNX domain only, 37 standard `GridSample` nodes, and no custom-domain operators. CPU ONNX Runtime loads the graph. Frozen-source CPU references cover two distinct natural images, non-square input and padded stride; manifest: **unavailable receipt E013** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)).

Native implementation is present in the existing D-FINE owner with a separate typed classification ABI and image-level flags path. Acceptance is **failed/incomplete**: CPU comparison reports max logit absolute error 13.7780323, cosine 0.999813864 and max probability error 0.198199868, failing numeric parity. Explicit CUDA0 resolves to physical `CUDA0`, but inference stops with `GPU stage does not support: CONV_2D`; no CUDA result or zero-fallback acceptance is claimed. Full plugin and CTest acceptance was not established. Machine-readable handoff and receipts are under **unavailable receipt E014** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) and **unavailable historical receipt group** ([absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)).

Phase 3D.2 Chinese-CLIP readiness inventory is **unavailable receipt E009** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)); CPU ORT references are **unavailable receipt E012** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)). All four Chinese-CLIP graph/external-data assets and frozen helper/tokenizer/config sources were acquired and inventoried. Chinese-CLIP execution was not selected because the InternImage graph has no unexecutable custom ONNX domain.


### Phase 3D.1 verification update — 2026-12-12

The completed rebuild of `AICore`, `QANYLABELING_PLUGIN`, `test_dfine_capi_contract` and `test_qanylabeling_run_path` exited 0 (`/tmp/opencode/phase3d1/build-acceptance-20261212.log`). The current production library passed all four frozen CPU ORT fixtures: worst max-absolute logit error `1.7166138e-5`, minimum cosine `0.9999999324`, worst softmax error `1.4305115e-6`; timing `valid_fields=23`, padded-stride equivalence, determinism, error clearing, reload and typed-result checks passed (**unavailable receipt E010** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json))).

The C ABI contract and loaded Qt5 run-path CTests passed serially, 2/2, zero failures and zero skips. Formatting, staged/unstaged `git diff --check` and Python compilation passed. `graph.cpp` now materializes convolution views, uses the contiguous depthwise initializer layout, gates strict `SUM_ROWS` to 256-wide rows and uses folded 3D axis handling; temporary `AICORE_DFINE_DEBUG_*` hooks are absent.

CUDA0 acceptance remains incomplete. The required preflight found external GPU compute clients before inference, so no new CUDA probe was launched; an earlier attempt ended in a generic ggml CUDA error inside `CONV_2D`, without a numerical result. We did not terminate external processes. CLRNet/RTMDet/RTMO regression reruns, loaded Qt5 `--internimage` sidecar inference, and owned Xvfb/child cleanup receipts are also not established. Production Qt6 6.4/6.10 remains unavailable. Chinese-CLIP inventory and independent ORT fixtures remain ready for Phase 3D.2. Machine-readable current evidence is in **unavailable receipt E014** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)).


### Phase 3D.1 final CPU / CUDA0 / Qt5 receipt — 2026-12-12

This receipt supersedes the incomplete Phase 3D.1 entries above; their failed logs and receipts remain archived under `/tmp/opencode/phase3d1/before-fix/`. Frozen upstream remains `52017c623014d5c8f23bce90761d9f1df9a8a9e1`. InternImage-L uses standard ONNX opset 16 with 37 `GridSample` nodes. The exact local source-F32 GGUF keeps its catalog URL NULL. All 854 original initializer payloads (835 F32 and 19 int64) match their source SHA-256; all 1000 class names and classification metadata match the frozen YAML.

Production `libAICore.so` SHA-256 `1b40aeb7a854224b987c91fc6844703b306aa0478deec98ba079c5e522265f84` passes all four independent CPU ORT fixtures on both CPU F32 and physical CUDA0 F32. CPU worst logit error is `1.71661377e-05`, minimum cosine `0.9999999324`, and worst probability error `1.430511475e-06`. CUDA0 values are `1.525878906e-05`, `0.9999999271`, and `1.25169754e-06` respectively. The unchanged gates are 0.001 / 0.999999 / 0.0001. Exact top-1/top-5 IDs and names, one-hot flags, zero generated shapes, replace=false, padded stride, determinism, error clearing, reload and timing valid_fields=23 pass. Every executable device graph node is pinned to and checked against CUDA0; device-compute CPU fallback is rejected.

All four production/plugin/test targets rebuild with -j4. CLRNet and RTMDet/RTMO each pass four fixtures on CPU and CUDA0. The final five CTests pass serially with zero failures and zero skips: the C ABI contract, general loaded-plugin run path, and real Qt5 InternImage, CLRNet and RTMDet/RTMO inference. InternImage sidecars contain exactly 1000 one-hot flags, preserve seeded manual shapes and metadata, and remain deterministic on repeat. All heavy steps run serially through paseo-heavy with at most four inference threads and CTest --parallel 1. CUDA explicitly selects `/usr/local/cuda-11.8/lib64`; before/after compute-process audits are empty. Owned Xvfb is terminated and waited for. Commands, exit codes, numeric receipts, sidecars, JUnit, source checks and preservation audit are linked from **unavailable receipt E014** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)).

Qt6 6.4/6.10 production trees remain unavailable; cross-Qt-major acceptance is unverified. Chinese-CLIP assets, inventories and independent CPU ORT text/image/crop plus EdgeSAM composition fixtures are ready for Phase 3D.2; no native Chinese-CLIP completion is claimed. No benchmark, CMake, ggml patch, quantized-model, wheel, Vulkan/Metal or performance result is added by this receipt.

InternImage-L classification is locally accepted on CPU F32, CUDA0 F32 and the loaded Qt5 plugin. The public result remains typed classification, never a detection box.

Final source checks pass: `clang-format --dry-run --Werror`, staged and unstaged scoped `git diff --check`, and `py_compile`. The preservation audit checked 17449 tracked files and confirms the staged index is byte-identical; unrelated work is preserved. The final outer runner exits 0, and its observed owned descendants leave zero leaked processes (`owned_children_final.json`).

### Phase 3D.2 — `edge_sam_with_chinese_clip` receipt (2026-12-12)

This entry supersedes the Chinese-CLIP inventory-only status above. The exact
frozen ViT-B/16 image/text sources now have native GGUF roles in the existing
D-FINE catalog, with NULL release URLs until publication. Image GGUF SHA-256:
`7e1d3bf0c3804e76910cfd54e1860eb0b1a140dadda144663112e25291154b9c`;
text GGUF SHA-256:
`d41fef580203df3138f7c33ee7a14a0d8450e1d8384676e77dc9bb9d49539330`.
Both are source-F16 weights promoted exactly to F32 storage, retaining F16
activation boundaries and the pinned ORT optimized normalization semantics;
they are not a claim of an all-F32 source model.

Physical CUDA0 and Vulkan0 pass the unchanged independent frozen-reference
gates: raw embedding max-absolute error <= 0.001, cosine >= 0.999999,
normalized embedding and probability error <= 0.0001. Coverage includes six
Chinese/English text prompts, two natural images, positive/negative EdgeSAM
crops, padded stride, determinism, reload, cached classes and cleared errors.
New runs use GPU inference only. The actual loaded Qt5 plugin passes all six
point/negative by rectangle/rotation/polygon scenarios, imported YAML,
`cache_label` and finish/sidecar behavior, while preserving a seeded manual
shape. Three rounds also pass the InternImage/CLRNet/RTMDet plugin regressions.

Detailed asset, conversion, numeric and plugin receipts are linked from
**unavailable receipt E015** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)). Qt6 is statically reviewed only. Other
backends/quantized variants, installed wheels, persistent fixture registration
and the full visual/model matrix remain separate acceptance work.

### Phase 3Q — `grounding_dino_api` and `remote_server` local protocol receipt (2026-12-12)

The two service adapters have frozen-source review and three rounds of the
four registered local mock/control/mark CTests, all passing with zero skips.
The receipt covers Grounding PNG channel order and bounded polling, remote
original-byte/MIME transport, prompt normalization, prevalidated cutout
artifacts and SSE EOF delivery. Existing local mocks also exercise the
associated controls and prompt marks. Evidence:
**unavailable receipt E022** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)). This satisfies the revised
local protocol scope; live external service behavior is not validated.

### Original YOLOE text tower and SAM3 text preprocessing (2026-12-13)

The original MobileCLIP-B(LT) F32 text tower passes ten independent original
PyTorch CUDA-reference cases on both native CUDA0 and Vulkan0. Token IDs are
exact; string encoding, repeat and reload are exact; both graphs report 485
GPU nodes and zero CPU nodes. Maximum embedding errors are 1.1921e-7 (CUDA)
and 2.5053e-7 (Vulkan). The verified GGUF SHA-256 is
`9240b2e54f8681ece782091ad9cb10853d018e86309d63b734b8c55240d0c97b`.
Evidence: **unavailable receipt E021** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)). This does not
establish acceptance of the four original YOLOE detector/visual-prompt modes.

SAM3 preprocessing matches all 26 frozen-source text cases, including Unicode,
double HTML unescape and context overflow rejection. Evidence:
[preserved phase3q-original-assets-01/tokenizer-comparison-01.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/846c8208d402198573a94284df4337bea3770f2eb86d871e94023a12d134aa51.json).
This is a tokenizer receipt; six-role image/language/decoder numerical parity,
PPOCR editor regression and installed-wheel delivery are separate gates.


### Phase 3D.3 — original GeCo GPU acceptance (2026-12-13)

`geco_sam_hq_vit_h` now has original-reference F32 acceptance on physical
CUDA0 and Vulkan0, with zero CPU graph fallback. The 2,569,442,848-byte GGUF
SHA-256 is
`9007b74ba30c03e335cd5624cc1cdc87deb4fbd05b40b7f2d440200d90d628d5`.
All three single/multiple-exemplar and blank cases preserve exact filtered
counts. Maximum encoder feature errors are 3.4333e-5 (CUDA) and 4.1485e-5
(Vulkan); maximum final box errors are 8.7739e-5 and 4.3107e-4 pixels.
Clear/reload/cancel, padded image input, encoder caching, typed result/timing,
Python calls and three rounds of five real Qt5 plugin scenarios pass with
zero skips. Evidence: **unavailable receipt E018** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)).

The persistent `sam3-geco-original-gpu` gate also passes on both backends
with two stability repetitions each, pinned original references and clean
GPU/process cleanup: **unavailable receipt E019** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)).
This receipt covers the F32 GeCo family and registered scenario. Quantized
variants, the complete visual matrix and installed-wheel delivery still need
their own acceptance; Qt6 and Metal remain static-only scope.

The shared SAM3/PPOCR HTML decoder regression passes 5,284 differential
fixtures and three real table-editor/upstream-comparison rounds with no
failures/skips: **unavailable receipt E017** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)).
This supersedes the preceding pending editor regression entry only.

### Backend and wheel continuation audit (2026-12-13)

The current GRID_SAMPLE patch rebuild and dual-GPU regression are still
pending; historical family receipts do not certify the rebuilt runtime.
Qt6 source review and three event-position compatibility replacements are
recorded in **unavailable receipt E023** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)), with Qt5 regression
pending. Metal has no GRID_SAMPLE support in the pinned source and ordered
patches (**unavailable receipt E007** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json))). D-FINE's wheel
facade lacks the new pose, lane, classification and Chinese-CLIP routes, and
its generic detector recipe selects six unsupported stage assets
(**unavailable receipt E030** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json))). These are explicit open
delivery items; none of these static receipts establishes runtime acceptance.

### Rebuilt GRID_SAMPLE operator validation (2026-12-13)

The rebuilt CUDA0/Vulkan0 runtime passes all eight independent GRID_SAMPLE
comparisons: four boundary, batched, DCNv3-shaped and singleton cases on
each physical GPU backend. Maximum absolute and RMS errors are zero against
the pinned PyTorch CUDA reference. Offset views, exact repetition and
noncontiguous-input rejection pass, with no CPU fallback and unchanged
runtime hashes. Build and execution receipts are
[preserved opencode/operator66.foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/735da0d452f65c9a8035f9cc0caef3c692eac4a22d162b21fab2324f9cdf386d.json),
[preserved opencode/operator59.foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/44ad66746bf796bb1bf3555c73bcbd28833118ae58c4f81f1e0a05618a4c898c.json) and
**unavailable receipt E004** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)). This closes the operator gate;
fresh InternImage, CLRNet and RTMDet/RTMO model gates and permanent operator
test registration are still in progress.

### Metal GRID_SAMPLE implementation and static receipt (2026-12-13)

The previously missing Metal GRID_SAMPLE path now has an ordered source
patch, `0068-acv-metal-grid-sample.patch`, in `metal-manifest.yaml`.
All 27 patches pass clean forward, idempotent, reverse and reapplication
checks; restored archive files and repeated patched files match exactly
(**unavailable receipt E006** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json))). The existing Metal shader
package includes the new contiguous-F32 bilinear/zeros/align_corners=false
kernel, with tensor offsets and scoped floating-point controls. This closes
the source-implementation gap, not the runtime cell: macOS compilation,
compiler-version compatibility and actual Metal numerical execution remain
unverified. CUDA0/Vulkan0 operator evidence and pending model regression
retain their separate scopes.

### Rebuilt runtime: original-reference GPU regression (2026-12-13)

InternImage-L, CLRNet and RTMDet/RTMO pass their registered original-reference
F32 scenarios on CUDA0 and Vulkan0 in
**unavailable receipt E002** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)): six scenario/backend rows,
two successful independent probe invocations per row and four fixtures per
invocation, with unchanged thresholds and zero CPU graph fallback. Maximum
InternImage logit errors are 1.5259e-5 and 3.0518e-5; CLRNet integer points
and endpoints are exact, and its maximum spline error is 5.5638e-4 pixels.
RTMDet/RTMO maximum box error is 3.9673e-4 pixels on either backend.

Library, probe, manifest and reference hashes are stable; GPU audits and
worker cleanup pass, and [preserved opencode/operator63.foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/78ca99021543b40e61dd511f6ab657e48fb08fee045f94d5c87bd61d18a2cd7f.json) exits
zero. This supersedes the pending three-family regression for this rebuilt
runtime only. Permanent operator tests, installed-wheel acceptance, other
model families and the full visual matrix remain separate acceptance items.
No performance or Metal runtime acceptance is claimed.

### UPN saved-trace diagnostic; acceptance remains open (2026-12-13)

The UPN graph in the current grounding owner supersedes the historical
inventory-only implementation state. Saved source/native CUDA trace analysis
selects the same 900 proposals but finds two near-tied pairs in reversed rank
order. Proposal-aligned initial-box error is 3.8147e-6, compared with 0.3672174
when compared by rank. Evidence: **unavailable receipt E029** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)).

This is a diagnostic comparison of existing arrays, not a new model run or
runtime pass. No reference, threshold or native ranking is changed. The
coarse/fine CUDA and Vulkan model cells remain unaccepted pending correction
and complete end-to-end evidence.

### SAM3 PCS execution coverage correction (2026-12-13)

The PCS geometry path still performs learned projections and normalization
on the host in `sam3_precompute_geom_input()`, including a final projection
for the no-box case. A GPU-only graph receipt therefore does not yet cover
the complete model path. Static evidence and the original ONNX geometry
topology are retained in [preserved opencode/sam3-geometry-audit-113.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/486a155727d52c56edb3a7d3dcb4da4e93159518529cbeae28c04a24699eb4a2.json) and
[preserved opencode/sam3-geometry-topology-114.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/944376407e4bf7de6cf892aa5f6c6a0366244599107014cec2de325f4832a3bb.json). This records an open runtime
coverage gap; it does not add a model acceptance pass. The fix must move the
learned computation into the existing geometry graph and pass independent
original-reference checks on each supported GPU backend.

### GPU operator contract and UPN diagnostic (2026-12-13)

The `test_grid_sample` physical CUDA and Vulkan cases both pass with zero skips
(**unavailable receipt E005** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json))), exercising zero-padding
bilinear sampling, singleton inputs, batches/channels, strided storage, and
non-finite coordinates. This is a registered operator test, not model-matrix
coverage; Metal has not been run.

UPN same-input projection analysis (**unavailable receipt E028** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)))
confirms byte-exact checkpoint-to-GGUF weight and bias mapping for the five
examined projections. Layout/bias placement alone does not account for later
source convolution differences (up to 1.4038e-3). No acceptance threshold or
reference changed, and coarse/fine end-to-end CUDA/Vulkan model rows remain open.

### Strict F32 GPU arithmetic gate (2026-12-13)

The explicit strict-F32 square root, division and broadcast-division cases pass
on physical CUDA0 and Vulkan0, with 8,192 reference values per case and zero CPU
compute nodes. All default-path outputs remain byte-identical to the frozen
pre-patch runtime. Patch replay, build and wrapper receipts are in
[preserved opencode/operator96.foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/0f82231c603b4121ebf4247e23b25d7b443f5b006cf7a39598281d3e3441b3d6.json); numerical and artifact evidence is
in **unavailable receipt E026** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)). NaN payloads are checked
by classification. These results accept the arithmetic change only; they do
not extend model, wheel, Metal or performance acceptance.

### Focused GPU regression and YOLOE diagnostic update (2026-12-13)

InternImage-L, CLRNet and RTMDet/RTMO each pass the unchanged original-reference
scenario twice independently on CUDA and Vulkan. Runtime and artifact identity,
process cleanup and empty GPU compute audits are preserved in
**unavailable receipt E003** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) and the successful outer receipt
[preserved opencode/operator103.foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/ac71cacfeae7b67f4bbdb207923dd845af596f9f95e6e1718d41cb3f11842e7d.json). This is the focused post-arithmetic
regression only; installed-wheel, full-matrix, visual and performance acceptance
remain separate.

The first-C2f causal report **unavailable receipt E001** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) closes
the examined parameter mapping for fused-text and unfused-visual YOLOE-v8l:
48 parameter tensors per model match checkpoint, GGUF and loaded storage on both
GPUs. CUDA first diverges at a same-input 3x3 bottleneck convolution after exact
cv1 and channel slices. The diagnostic does not pass the whole-model accuracy
gate or exclude later defects. YOLOE remains unaccepted with its frozen
reference and original bounds intact.

### SAM3 geometry GPU implementation prepared; acceptance pending (2026-12-13)

The geometry prefix now belongs to the existing GGML graph: learned projections,
ROI feature pooling and normalization no longer run in host loops. Positive
label index 1 and the original unaligned ROI minimum extent are restored. The
retained-boundary diagnostic is prepared in
[preserved sam3-geometry-123/preparation.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/abff3777898685f901fbf98e2264754233b981f1b37181e108f866404bd5c00c.json); no compilation or numerical
pass is claimed. SAM3 source-reference and complete PCS GPU cells remain open.
The preceding immutable wheel117 snapshot does not contain this change.

### Permanent fixtures and Qt5 receipt reconciliation (2026-12-13)

The current source and configured build register all eleven source-model
plugin modes permanently. The missing DWPose and GeCo fixture JSONs have now
been staged through `tests/prepare_run_path_fixtures.py`; all eleven configured
fixture paths are present. GeCo prompts and boxes match the hashed independent
CUDA reference. DWPose retains its historical original reference and its open
discrete-boundary failures. Staging does not establish inference acceptance or
a clean-configuration pass. Evidence is retained in
**unavailable receipt E024** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) and
**unavailable receipt E025** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)).

The existing operator69 receipt and three JUnit files confirm the focused Qt5
PPOCR document, table and rich-text regression passed all three rounds, with
zero failures or skips. All 140 recorded source/build-shim hashes still match
the preceding audit, including 138 production files. This reconciles existing
runtime evidence; no new model, Qt6 build or Qt6 test was executed.

### YOLOE full parameter mapping audit (2026-12-13)

The independent source-to-GGUF audit now covers all 2,708 parameter tensors:
660 for `yoloe-11s-seg`, 598 for its PF variant, 756 for `yoloe-v8l-seg`,
and 694 for its PF variant. All reconstructed F32 parameter bytes and graph
metadata match. Twelve CUDA0/Vulkan0 text/visual loading plans also return
identical bytes for their allocated tensors; unused tensors are reported
explicitly. The audit runs no model forward pass and does not close any YOLOE
numerical or end-to-end cell. Derived BN/exponential constants follow the
frozen exporter arithmetic contract. Evidence:
**unavailable receipt E032** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) and the successful outer
receipt [preserved opencode/operator136.foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/e2a8c4c6e3da85296d3653da4139af4c1c4147609ec5350aa8055a9e0a071be0.json).

### Translation resource cleanup, static scope (2026-12-13)

One duplicate `AnnotationWindow` / `Image Classifier` entry is removed from
each Chinese, Japanese and Korean resource, preserving the located entry and
all other payloads. **unavailable receipt E027** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json))
records 1,717 active messages per language, matching placeholders/source keys
and no duplicate, unfinished or empty entries. This changes no model coverage;
Qt5 compilation and plugin/visual checks remain separate acceptance steps.

### Qt5 translation runtime lookup (2026-12-13)

[preserved translation-qt5-156/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/d59f898a63368581ee101de47112860a1b49c1d75e075ff57746a845d82a9908.json) records successful resource
compilation and all 5,151 original context/source/comment lookups across the
three languages. Both direct `QTranslator` and installed application queries
return the expected text, including the disambiguated object-label format.
The earlier literal TS roundtrip failure remains preserved: QM omits that
comment when converted back to TS, without breaking the tested lookup.
The foreground wrapper exits zero with no remaining children. Loaded-plugin,
visual and Qt6 runtime acceptance are outside this focused check.

### Installed D-FINE wheel functional scope (2026-12-13)

Wheel161 includes the WebP/BMP Python adapter correction while preserving all
282 native members from wheel141. The isolated-wheel follow-up in
[preserved wheel-dfine-162/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/c983e7e201d54f2c16e581e35c0e1d0a74575b408308237ab59fd5f0ba9bfe9c.json) passes 27 functional cases on each
of CUDA0 and Vulkan0, 10 image-adapter cases and 18 asset-contract cases. All
nine selected recipe paths resolve to the requested physical GPU stages.
The wrapper exit is independently confirmed as zero by `outer-exit-audit.json`;
GPU and child-process cleanup are clean. These functional checks do not close
original numerical, full-matrix, visual or publication cells. The earlier
failed157 evidence remains intact.


### Installed-wheel selected original numerical scope (2026-12-13)

Wheel161 now also passes the unchanged original F32 InternImage-L, CLRNet,
RTMDet/RTMO and Chinese-CLIP probes on CUDA0 and Vulkan0. Two independent
processes per family/backend pass all 16 rows, with verified installed-library
origins, unchanged artifacts and inputs, empty GPU compute audits and outer
exit 0. Evidence: [preserved wheel-dfine-numeric-163/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/8e5968779ef67902178dfa60eaf44f097edb8be659a4a7dacfdd99cdae211b14.json), its
JUnit and `outer-exit-audit.json`. This is selected numerical coverage, not
full-matrix, quantized, visual, publication or remaining-model acceptance.


### SAM3 original CUDA reference and retained diagnostics (2026-12-13)

Operator189 completes the original-reference chain with all six decoder cases
(text, box, point, nonsquare, blank and absent-class inputs) repeating exactly.
The independent CUDA profiles contain 25,212 decoder node executions with no
non-CUDA nodes; the authenticated image and language captures contribute
12,840 and 17,514 CUDA executions respectively. Concrete input-shape
specialization, caller-owned image dimensions and the audited schema
partitions preserve the original learned nodes and initializer bytes. Evidence:
[preserved sam3-decoder-189/manifest.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/ce53257533ed9e7b7e0d3e5e46bcf0fe862b3ebbe3ba09defa50741500af5167.json) and
[preserved opencode/operator189.foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/16be769da48bc91fa5e9af27ae3ea7d314b346978ddea5c55379aefbd7669c2e.json) (exit 0, clean child teardown and
empty post-exit GPU audit). Earlier failed reference attempts remain preserved.

These references do not establish native SAM3 acceptance. Operator178 captures
the full three-layer geometry diagnostic on CUDA0 and Vulkan0 using 70
byte-exact uploaded original parameters; all 3,050 reference node executions
use CUDA. Operator187 captures three native encoder inputs on both GPUs with
exact repeats, but compares native F16 storage against original F32 ONNX:
feature maximum absolute differences reach 1.000485 on CUDA and 1.673331 on
Vulkan. Both wrappers exit 0 with clean GPU teardown; their reports explicitly
remain diagnostics, not full-model accuracy passes. Evidence is retained in
[preserved sam3-geometry-178/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/d3d890e5a93f9af5aee6f3dd9f523deef57aa566023898a425f85fc191467a2a.json) and
[preserved sam3-encoder-187/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/dac3f4019876b3b32052aa35578a2ca6b43a06bed3ed63ab5af5385628621940.json). Original-F32 storage isolation,
native language/decoder alignment and complete PCS acceptance remain open.


### SAM3 production CUDA ViT alignment (2026-12-13)

The original-F32 production ViT now matches all 35 frozen CUDA boundaries
bit-for-bit, including the patch convolution, position addition, entry
LayerNorm and 32 transformer blocks. Two forwards execute 3,022 GPU graph
nodes each with zero CPU nodes, finite outputs and identical repeated bytes.
The focused C API contract also passes. The foreground wrapper exits zero,
with no remaining children and empty before/after GPU compute audits.
Evidence: [preserved sam3-production-252/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/446a65137ab105aa385b58364c1e82994d72523194be2cfa8eabd3e469016967.json), `foreground.json`
and `capi.xml`; the production build receipt is under
[preserved sam3-production-251/build-foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/817182dc6820565f04e44cb6ed4dd6df70b18eb7ff6faba42dd0c91d5d2d8401.json).

The first production discrepancy was caused by in-place LayerNorm affine
nodes preventing CUDA norm/multiply/add fusion. Same-input replay in
[preserved sam3-norm-graph-250/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/34f923db9415921ac4d02ddc4d66ab97c66c3af9f73108970c2b9e238d33c3ea.json) reproduces the old discrepancy
(maximum absolute difference 1.9073486328125e-6), while non-in-place affine
nodes match exactly. The existing `sam3_layer_norm` owner now preserves
fusion for its ONNX-F32 path. Reference bytes and thresholds are unchanged;
the failed production245 receipt remains retained. These results qualify
only the observed production ViT boundaries and C API contract. Full encoder
neck, native language/decoder, Vulkan, plugin and complete model acceptance
remain open.


### Alignment evidence retention after cleanup (2026-12-13)

A user-requested cleanup reclaimed 61.649 GiB from superseded SAM3 tensor
outputs and four obsolete wheel build/staging/dependency directories.
Original model assets, frozen numerical references, scripts, failure logs,
the final wheel and its installed validation environment were retained.
The cleanup does not change any model's acceptance status. Regenerate
removed raw outputs or rebuild deleted intermediate directories before
reusing scripts that depend on them. The per-path manifest and completed
receipt are in `/tmp/opencode/alignment-cleanup-20261213/`.

### SAM3 raw-image CUDA F32 diagnostic scope (2026-12-13)

The production-source raw-image path now matches frozen normalized input
bytes on bus, nonsquare and blank images. Diagnostic268 uses two fresh states
per image on physical CUDA0: 3,306 GPU nodes per forward, zero CPU graph nodes,
exact repeats, unchanged artifacts and clean GPU teardown. The finest neck
feature matches exactly on all three images; bus ViT is also exact. Remaining
neck feature maxima are 1.9073486328125e-5 and 9.298324584960938e-6. All 13
internal C API contract cases pass (one CTest, zero skips); the outer wrapper
exits zero. Evidence: `/tmp/opencode/sam3-raw-production-268/`.
The diagnostic static library shares production source but does not qualify
public C API model inference, plugin execution, text/geometry/mask decoding,
Vulkan or full-model accuracy. No acceptance threshold was added or relaxed.

### SAM3 text diagnostic scope (2026-12-13)

[preserved sam3-text-norm-270/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/faaa84571f9457574f8b6620b0707579b7e060506e063d3bedb13739ee942063.json) records nine text cases for
each of two CUDA0 source-clone variants. Tokenization and repeatability pass;
the candidate's first LayerNorm matches the frozen reference exactly. QKV
projection and downstream text features still differ. Text production code
is unchanged by this experiment. Full-model, Vulkan and plugin acceptance
remain open; the zero wrapper exit denotes completed diagnostics only.

### SAM3 text QKV evidence boundary (2026-12-13)

The CUDA0 source-clone candidate in experiment271 matches first-layer
LayerNorm and QKV for all nine texts. Actual loaded QKV parameter bytes
match the frozen ONNX source. Attention and downstream features still
differ, and production text code is unchanged. This result does not close
full-model, Vulkan or plugin acceptance. See
[preserved sam3-text-qkv-271/summary.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/cb700cb3a6cbcd8b94496a8cd1fb3cfeb783c06f1598f7787477fde858f0b7df.json) and `weight-audit.json`.

### SAM3 text output projection evidence boundary (2026-12-13)

Experiment 272 ([preserved sam3-text-outproj-272/summary.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/23e8f41ae55963d2a5f3240d37ef71ad9d519c2cf822c5271bc02126090eb80d.json)) completed
nine CUDA0 text cases with exact repeats and no CPU model execution. Applying
the existing ONNX F32 hint only to the output projection preserves exact QKV
but leaves attention output and final feature differences. The final feature
maximum is 1.722574234008789e-5. This source-clone diagnostic does not advance
production, Vulkan, mask, plugin, or complete-model acceptance.

### SAM3 text attention evidence boundary (2026-12-13)

The source-clone scale and masked-softmax isolations (experiments273/274)
preserve the frozen reference and existing thresholds. Experiment274 matches
first-layer attention probabilities, value products, output projection,
residual and second LayerNorm for all nine texts on CUDA0. MLP FC1 is now the
first captured differing boundary. Repeated output is exact, CPU model nodes
are absent, GPU cleanup succeeds and the wrapper exits zero. This does not
close production text, Vulkan or full-model acceptance. Evidence:
[preserved sam3-text-softmax-274/summary.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/388db4b05e994ec104a652cbe38a8c65d73600d5cec7db07c422bf9b70663db8.json).

### Configuration qualification and retained evidence (2026-12-14)

The inventory's 185 complete input-dependency matches out of 204 upstream
registrations are source declarations, not 185 accepted configurations.
Each inventory row now records source binding separately from production
consumption, GPU numerical accuracy, plugin execution, installed-wheel
execution and release qualification. The static inventory establishes none
of those execution or delivery stages. Family-level or selected-F32 receipts
cannot be inherited by other configurations or quantization variants.

The durable evidence index is
`~/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/index.json`.
It retains 120 existing compact artifacts by SHA-256 and explicitly excludes
32 unavailable historical receipts from current acceptance. Earlier missing
paths remain historical citations, not independently verifiable passes.
The current SAM3 production candidate, full workflow/visual/training matrix
and complete installed-wheel matrix still require their own final receipts.

### Causal follow-up qualification (2026-12-14)

The [follow-up 03 archive](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings-followup-03/index.json)
retains 103 compact artifacts, with completed diagnostics and unexecuted inputs
explicitly distinguished. It does not recover the 32 unavailable historical
receipts or expand any model's accepted scope.

Identical-input CUDA isolation now locates original YOLOE's first difference
at the first C2f 3x3 convolution after exact cv1/slices and verified parameter
bytes. UPN's projection convolution differs while identical-input GroupNorm
and production affine output are exact. The SAM3 geometry candidate reduces
the isolated box-prompt error using existing ONNX F32 operator paths. These
are bounded causal results; full YOLOE normal/PF, UPN coarse/fine and SAM3
production acceptance remain open. DWPose's corrected batch-1 ORT diagnostic,
workflow/visual retries and Chinese-CLIP composition checks are pending.
Official EdgeSAM assets recovered at their original conversion hashes establish
source availability only. No reference, threshold or proposal ordering changed.

### Current bounded follow-up results (2026-12-14)

The [follow-up 04 archive](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings-followup-04/index.json) distinguishes
executed diagnostics from pending source/build inputs. UPN's five projected
levels and encoder inputs are byte-exact in safe single-output prefixes with
all 725 uploaded parameter payloads verified. The first encoder layer remains
different, so complete coarse/fine raw-output acceptance stays open. The
selected Qt5 workflow run completes 59 test executions across three rounds
without failures or skips; official/native workspace captures still require
visual review. Pending video-theme and VQA-preview corrections, a captured
screenshot and a source dependency match add no accepted model configuration.

### GPU sampling and workspace qualification follow-up (2026-12-14)

The [follow-up 07 archive](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings-followup-07/index.json)
retains executed results and failed precursors without recovering missing
historical receipts. Production CUDA UPN preserves typed integer boxes and
rounded scores in six retained coarse/fine cases, padded input and repeats;
its raw logits still differ by up to 0.0030007362365722656. Isolated Vulkan
sampling becomes byte-exact after explicit source-order FMA corrections;
complete production verification is queued. Neither result closes the full
raw gate or adds an accepted configuration. Metal remains static-only.

The palette candidate passes nine focused Qt5 test executions across three
fresh rounds. The 52 official/native frames are reviewed with open visual
differences. Two CUDA training epochs, dialog export and exported-artifact
inference pass on an earlier candidate's six-image fixture. These results
remain separate from complete workflow/visual/training, installed-wheel and
release qualification. Original YOLOE, SAM3 and historical DWPose numerical
acceptance remains open. Native Qt6 review is static-only per requested scope.
