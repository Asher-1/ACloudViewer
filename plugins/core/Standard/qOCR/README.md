# qOCR — PP-OCR Text Recognition

![Plugin icon](images/qOCR.svg)

PP-OCRv4 text detection and recognition over the AICore `ocr` task, built on
the first-party Paddle inference → GGUF conversion
(`core/AICore/tools/convert_paddle_ocr_gguf.py`).

![OCR text mode — boarding pass](images/ocr_test1.jpg)

*Text mode — the PP-OCRv4 (ch) recipe reads the official boarding-pass sample
(`00006737.jpg`): 32 text regions are drawn as red numbered boxes over the
render view, each mapped to its `# / Text / Score / Language / Box / Layout`
row in the workspace table.*

![OCR text mode — storefront sign](images/ocr_test2.jpg)

*Text mode — a single decorative storefront region (`word_1.jpg`) is
recognized as 韩国小馆 with score 1.000; the numbered overlay and the result
row stay in sync.*

![OCR tables mode — Japanese document](images/table_test1.jpg)

*Tables mode — a real-document Japanese validation page (`ja_val_0.jpg`):
100 text regions, one layout `Table` region decoded as a 15x4 grid (24 cells,
decode confidence 0.99). The PP-Structure style overlay layers translucent
per-class layout regions (green `Text`, pink `Table`, purple `Figure`) under
the blue reconstructed cell polygons and the red numbered text boxes.*

![OCR tables mode — Chinese document](images/table_test2.jpg)

*Tables mode — a Chinese document page: 73 text regions, one layout `Table`
region decoded as a 14x7 grid (71 cells, decode confidence 1.00).*

![OCR tables mode — dense mindmap page](images/table_test3.jpg)

*Tables mode — the PaddleOCR `ppocrv4` mindmap page: 109 text regions over
two layout regions, one `Table` region decoded as a 19x7 grid (23 cells,
decode confidence 0.92).*

## Workspace

The **OCR Workspace** action opens the plugin dialog (a pure view in the
shared AICore plugin shape, same split as qRMBG):

- **Recognition model / Quantization** — one model combo over the published
  catalog recipes (det is shared and script-agnostic), each entry labeled
  with its script family derived from the rec stem (`English`, `Japanese`,
  or `Chinese + English (auto)`); one quantization tier applies to every
  enabled stage (det/rec/layout/table), the same uniform tier the table GT
  gate measures. The former separate language combo is retired: it encoded
  the same decision a second time and only ever filtered the sample-data
  fill, so a UI claiming one script while the run used another model could
  be expressed — impossible with a single control. Per-image script
  auto-switching is deliberately absent: the ch/v5/v6 dictionaries already
  cover Chinese + English, so the auto family IS the superset model; real
  per-image routing would require a script-classifier model contract or
  double rec loads for a marginal gain.
- **Layout regions / Tables (SLANet_plus)** — opt-in stages. Tables runs the
  AICore `table` task after OCR: with layout enabled, one table per layout
  `table` region; without it, the whole image is one table. Table mode uses
  the official table-recognition text detection (`limit_type=max`, 960).
  When both are enabled the stages compose (tables consume the layout
  regions), they do not conflict; if layout finds no `table` region the
  table stage produces no tables. The DB overlay layers the three results
  PP-Structure style: translucent per-class layout regions with class tags
  underneath, blue reconstructed cell polygons, red numbered text boxes on
  top.
- **Device / Threads** — the shared runtime row. Device entries come from
  `aicore_device_count()` ("auto" follows the platform order: CUDA → Vulkan →
  CPU on Linux/Windows, Metal → CPU on macOS); the request is passed through
  `aicore_ocr_options.device` and resolved by the AICore runtime lease
  registry. GPU-unavailable requests fall back to CPU with a console note.
- **Image list** — a checkable list; **Run OCR** processes every checked
  image in list order with one model load (one worker, one context), one
  result and one DB overlay per image. A failed image is logged and skipped;
  Cancel stops between images. **Add images…** appends any files (duplicates
  are skipped), **Remove** drops the selected rows, **Check all / Uncheck
  all** toggle the whole list. The list and its check state persist.
  Clicking a row (or keyboard navigation) previews its image in the shared
  `ecvClickableImageLabel` beside the list; clicking the preview opens the
  full-resolution wheel-zoom / drag-pan view — the same widget the other
  AICore dialogs embed. Images can also be **dragged and dropped** anywhere
  onto the workspace (appended checked; image suffixes only), and **Delete**
  removes the selected rows like the Remove button.
- **Try sample data** — lists every image of the current mode's official
  test bundle (shared `ecvTestDataRepository`: tables mode fills from the
  dedicated real-document table pages bundle Dataset::PpocrTables for the
  zh/ja families and from the PaddleOCR demo bundle Dataset::Ppocr for the
  en family — its dictionaries cannot read the zh/ja pages; downloaded and
  digest-verified through `ensureDatasetReady` when a recommended file is
  missing) and checks only the ones recommended for the current
  **mode + recognition family**; clicking again after a mode or model
  change re-applies the checks and **retires the previous
  recommendations** (unchecked) so stale suggestions never accumulate.
  Your own images and your own checks stay untouched.

  | Mode | Family | Bundle | Checked by default (all measured, see below) |
  |---|---|---|---|
  | Tables | zh | `ocr_tables_data` | `zh_val_10.jpg`, `zh_val_22.jpg` |
  | Tables | en | `ppocr_testdata` | `test_files/medal_table.png`, `tables/ppstructure_table.jpg` |
  | Tables | ja | `ocr_tables_data` | `ja_val_10.jpg`, `ja_val_0.jpg` |
  | Layout | all | `ppocr_testdata` | `layout/table_page_layout.jpg`, `layout/table_page_1.png` |
  | Text | zh | `ppocr_testdata` | `scenes/ppocrv4.png`, `imgs/00006737.jpg`, `imgs_words_ch/word_1.jpg` |
  | Text | en | `ppocr_testdata` | `scenes/ppocrv4_en.jpg`, `scenes/en_1.png`, `words_en/word_1.png` |
  | Text | ja | `ppocr_testdata` | `scenes/japan_2.jpg`, `imgs/japan_2.jpg`, `imgs/japan_1.jpg` |

  **Why these (measured, not guessed)** — benchmarked with the product
  pipeline (`bench_ocr`, `bench_table --layout-regions`, cuda): f16 across
  **every published recipe** (v4-ch, v4-en, v5, v6-small, v6-tiny,
  v4-source, and the japan recognizer over its product source-det pairing),
  plus f32/q8_0 spot checks. Every recommendation above reproduces on every
  recipe of its family (v5 table rows: `zh_val_10` 13x6 s=0.99/57 filled,
  `medal_table` 16x6 s=1.00/96 filled).

  - The former defaults fail measurably: `zh_val_0.jpg` decodes a
    degenerate **25x2** grid on every recipe; `imgs_words_ch/word_4.jpg`
    detects **zero boxes** on v4-ch f16 (word images sit on the det
    drop-score edge); `test_files/textline.png` scores **0.00** with the en
    recognizer (Chinese content); `scenes/ppocrv4.png` averages **0.70**
    under the en recognizer — good for zh, wrong for en.
  - `zh_val_10.jpg` is the strongest real-document page (13x6, structure
    score 0.99, 57/70 cells filled); `zh_val_22.jpg` 11x5 0.99.
  - `medal_table.png` is near-perfect for every family (16x6, score 1.00,
    95/96 cells filled; 92/96 under the en recognizer).
  - `scenes/japan_2.jpg` jumps from 0.62 (ch recognizer) to **0.98** with
    the japan recipe's own dictionary — the recipe-specific measurement is
    exactly why per-family recommendations exist.
  - Full raw numbers: `bench_ocr <image> <det.gguf> <rec.gguf> cuda 0 0 1`
    and the `bench_table` JSON line per image.

  The tables bundle is the official PP-OCR table-recognition validation set:
  100 whole-page real-document tables (50 Chinese + 50 Japanese) that
  exercise the full detection → structure → recognition chain; all 100 stay
  listed unchecked behind the two deterministic demo pages. Synthetic demo
  images of the PaddleOCR bundle are listed as `[test, synthetic]` and never
  checked: `test_files/table.jpg` (PaddleOCR's own demo table, generated
  cell text), the `table_rec/` PaddleX GT crops (labelled synthetic tables;
  they drive the TEDS gate, not the demo) and `layout_doc_test.png` (an
  AICore probe page). `MANIFEST.txt` in the demo bundle records every
  file's upstream URL and SHA-256.
- **Download missing models** — the unified `ecvModelDownloader` pipeline with
  pinned SHA-256 verification and the shared progress bar.
- **Run OCR / Cancel** — the run executes on an `OCRWorker` thread: the
  device task queue is acquired first (serialized against every other AICore
  task), the contexts are created and destroyed on the worker thread while the
  device lock is held, and cooperative cancellation is bound for the run.
  Progress is stage-based with the busy (indeterminate) bar — the aligned
  fallback for backends without per-node progress — plus a 10 s heartbeat in
  the console.
- **Add result to DB** — the single materialization choice. It adds a
  source-size numbered overlay to the DB tree and attaches it to the active
  render view when one exists; when unchecked, results remain only in the
  workspace table. The overlay's number maps directly to the scrollable
  `# / Text / Score / Language / Box / Layout` result row, avoiding the former
  unbounded horizontal text panel. DB metadata retains the transcription list,
  det/rec models, device, stage timings and source path; names go through
  `ecvPluginDbNaming` so repeated runs stay separable and lead with the
  sanitized source-file stem (`<file>_OCR_<rec-model>_<device>[_n]`): the
  source file is the primary identity, the recognizer (with its
  quantization tier) and the resolved device follow.

All log output goes through the shared application console
(`aicore_inference_log` → `CVLog`); the plugin embeds no private log widget.

## Table reconstruction

The **Result** selector lists the processed images of the last run
(`n. name — x text, y table(s)`), with a summary line (regions, layout
regions, stage timings) for the selected image; **Save all tables…** writes
`<stem>_table<i>.html` / `.csv` for every table of every image into one
folder (the batch naming below; a repeated stem gets `_2`, `_3`).
Switching the selector also selects the matching exported overlay in the
DB tree (the plugin resolves the entity by its unique DB name; an
un-exported or deleted result is a silent no-op).
The results area has **Text** and **Tables** tabs. Tables shows one entry
per reconstructed table (`rows x cols`, cell count, plus the decode
confidence — the mean max structure-token probability, which is not a
structural sanity check); the
grid places every cell at its top-left slot with `setSpan`, so rowspan /
colspan render as merged cells. A full-page table crop is resized to the
model's 488 px input, so page-scale structures decode coarse grids;
reconstructing a cropped table image gives the most faithful grid.
The Text tab carries the clipboard-first interaction of commercial OCR
tools: a substring filter over the recognized rows, **Copy all** /
**Save text…** (`<image>_ocr.txt`, one line per box, same shape as the
batch command), a context menu (copy selected / copy all / save), and rows
below the 0.5 overlay drop score greyed out so the table and the DB
overlay agree on what is probably noise.
**Save HTML** writes the task's
`<table>` document; **Save CSV** writes RFC 4180 CSV with a UTF-8 BOM (a
spanned cell's text sits in its top-left slot). The overlay draws cell
polygons in blue over the red text boxes, and DB metadata carries
`OCR/TableModel`, `TableCount`, `TableHTML`, `TableCSV` and `Table (ms)`.

Cell texts of multi-box cells join stacked-line-aware
(`aicore_table_run_options::cell_join_mode = 1`, the plugin's default via
`OCRWorker::Settings::tableCellJoinMode`): vertically stacked continuation
lines of one string join without a separator, so a wrapped fragment pair
reconstructs as `gftiec@gftiec.com` instead of the upstream space join's
`gftiec@gftiec.c om` (measured A/B and the upstream rule:
[`core/AICore/src/tasks/table/README.md`](../../../../core/AICore/src/tasks/table/README.md)).
Labels that stack two unrelated lines keep their separator.

Headless batch (`-OCR_RECOGNIZE`) exposes the same chain:

```bash
ACloudViewer -SILENT -OCR_RECOGNIZE IMAGE page.png OUT_DIR out \
  LAYOUT 1 TABLE 1 QUANT f16 DEVICE cuda
```

writing `<stem>_table<i>.html` / `.csv` per table and a `tables` array
(box, layout region, rows/cols, structure score, HTML, cells) in
`<stem>_ocr.json`; `TABLE_MODEL` overrides the catalog GGUF. Measured on
the PaddleOCR samples: `table_page_1.png` → 2 tables (16×5, 80 cells and
17×6, 98 cells), `table.jpg` → 4×4 with 13 cells (colspan-4 header).

Accuracy evidence (graph parity, labelled TEDS / TEDS-S against the
official PaddleX pipeline, composed layout → table pages) lives in the task
README: [`core/AICore/src/tasks/table/README.md`](../../../../core/AICore/src/tasks/table/README.md).

Cache paths: models in `~/cloudViewer_data/extract/ocr_models/`
(`ppocr-*`, `pplcnet-layout-*`, `slanet-plus-table-*`), probe fixtures in
`~/cloudViewer_data/extract/ocr_fixtures/` (the official Paddle layout assets
are published in the `ocr-fixtures` release and verified by an empty-cache
validation run), test data in
`~/cloudViewer_data/extract/ppocr_testdata/` (archive:
`~/cloudViewer_data/download/ppocr_testdata.zip`, SHA-256
`9618131e12a52f9f25a793cc22d1a6773f233fea489bf946bc52353ab716b484`; adds
`layout/table_page_1.png`, `layout/table_page_layout.jpg`, the real-document
table crops `tables/ppstructure_table.jpg` and `tables/table_recognition_v2.jpg`,
and the `table_rec/` labelled GT), and the tables-mode validation pages in
`~/cloudViewer_data/extract/ocr_tables_data/` (archive:
`~/cloudViewer_data/download/ocr_tables_data.zip`, SHA-256
`1a8f9208ea84c8d3bc68a950ac963fa4dabee7b7c55c9f55537943c8885c5d49`; the
official table-recognition validation set — 100 real-document zh/ja whole-page
tables, pinned as `ppocr-tables-data` in the common validation manifest).

## Models

Published at the [PP-OCR release](https://github.com/Asher-1/cloudViewer_downloads/releases/tag/PP-OCR)
and pinned in `core/AICore/include/aicore/asset_digests.h`; every entry is
exposed by `test_catalog_dump_urls --json` for the shared download/cache
pipeline. The table structure GGUFs (`slanet-plus-table-{f32,f16,q8_0}`)
come from the AICore `table` catalog and share the `ocr_models` cache. Recognition dictionaries are embedded in the rec GGUFs
(`ocr.dictionary`), so a model file is self-contained.

## October 2026 End-to-End Baseline (Current Record)

The reproducible matrices, visualizations, difference classification, and rejected optimization experiments are documented in [`core/AICore/src/tasks/ocr/README.md`](../../../../core/AICore/src/tasks/ocr/README.md). Historical performance notes below remain as diagnostic context. If they conflict with this section or the task README, use the current records.

Measurements used the same RTX 4090 and PNG, PaddleOCR 3.0.1 / paddlepaddle-gpu 3.0.0, three warmups, and ten timed runs. The scope covers all nine combinations of detector `{f32,f16,q8_0}` and recognizer `{f32,f16,q8_0}`. The current developer matrix on that host is:

| Image | Paddle GPU p50 / p95 | CUDA p50 (p95 range) | Vulkan p50 (p95 range) |
|---|---:|---:|---:|
| ppocrv4, 2566×1312 | 164.96 / 165.82 ms | 64.42–66.51 (64.85–71.96) ms | 79.05–83.31 (81.60–88.40) ms |
| medal_table | 66.71 / 67.88 ms | 26.78–27.15 (26.99–27.54) ms | 43.93–46.73 (46.63–49.75) ms |
| layout_doc_test | 103.64 / 107.86 ms | 66.80–67.60 (67.40–68.53) ms | 107.15–115.64 (113.52–123.84) ms |

The old claim that "all 54/54 cases are faster than Paddle" is invalid: Vulkan is slower than Paddle in all nine `layout_doc_test` combinations, with a median speedup of `0.952x`. These measurements do not meet the release profile or controlled-governor requirements. They validate the current implementation only and must not be presented as release performance claims.

Exact Paddle string-match rate on unlabeled images is not an accuracy metric. The F32 tensor/probability/argmax gate checks conversion and execution, while end-to-end differences also include boxes, crops, and CTC decisions in both OCR pipelines. Paddle itself misses trailing punctuation and tokenizes some layout samples incorrectly; AICore also has confirmed recognition errors. Therefore, these match rates do not prove Paddle parity or semantic accuracy. CER/WER requires per-region ground-truth labels.

The release matrix with official ground truth is run by
[`run_ocr_gt_matrix.py`](../../../../core/AICore/scripts/run_ocr_gt_matrix.py) and
[`ocr_gt_eval.py`](../../../../core/AICore/scripts/ocr_gt_eval.py). It pins the ground-truth SHA-256 and dataset revision, and covers Chinese and English recognizers across the 3x3 quantization matrix on CUDA and Vulkan. The official ICDAR2015 download requires registration. This gate remains open until a licensed ground-truth archive is available in the test asset cache. Vulkan performance runs may require the `performance` governor; the test records or rejects host state and never changes system power policy.

## Runtime notes

The entries below are chronological diagnostics. They may describe withdrawn candidates or intermediate states superseded by the current record above. Use the linked task README, validation manifest, and latest full report for current accuracy, performance, and backend conclusions.

- **CUDA conv-kernel study (CORRECTED adjudication, <100 ms reached)** —
  the previous session's "direct conv breaks transcription parity" verdict
  was an artifact: every 67-88/98 measurement was taken while the
  experimental "balanced" 48/50 chunking was still in the tree, and that
  chunking alone (two cached builds with different N) made the decodes
  non-deterministic and wrong. Per-pixel det-map comparison shows the
  direct conv (naive AND TF32-WMMA igemm) produces a det map bitwise
  identical to im2col+GEMM on the production geometry. Subsequently the
  REAL root cause of every historical flaky measurement was found and
  fixed: `aicore_ocr_result::textStorage` was a `std::vector<std::string>`
  whose push_back reallocations dangled every previously handed-out
  `box.text` c_str pointer (SSO bodies move with the vector); it is now a
  `std::deque`, which never invalidates element pointers. With that fix
  the threaded per-row CTC decode (previously "racing", 85-95/98) and the
  TF32 combination (98<->97 single-box flap) are BOTH deterministic, and
  the mixed-N cached builds are bit-stable too. Final measured stack
  (`AICORE_OCR_CONV_DIRECT=1` + `GGML_CUDA_IGEMM_F32_TF32=1`): det forward
  60 -> 14.6 ms, rec chunk 68 -> ~15 ms (dw via the direct depthwise op +
  the igemm plan-shape fix), parallel CTC, and a fold-pool device mirror
  (`OcrWeights::realizeFoldPoolToDevice`) that uploads each build's folded
  constants ONCE instead of letting the sched re-copy ~11 MB per compute
  (measured ~12 ms per rec chunk, more than all rec kernels combined) —
  **e2e 98.4-99.4 ms** (p95 ~102, idle GPU; 100.1 ms at 34% util) vs the
  im2col+GEMM default at ~245 ms, with 98/98 valid decodes whose text set
  is bit-identical to the long-standing baseline hash. The igemm plan
  cache was also hardened: plans are validated by the full
  (input, dst, kernel) geometry instead of byte sizes, and the
  `op_params[8..9]` owner_id read (a constant 0 for constructors that
  never write it) was dropped from the reuse/chained decisions.
  `runGraphCached` now takes a pointer+count so the chunk upload reads
  each chunk's contiguous row range directly out of one pad-complete batch
  buffer (unique slot per box; no per-chunk staging copy).
- **Vulkan single-backend route (`AICORE_OCR_VK_SINGLE=1`, this session)** —
  the VK session's default is still the CPU fallback below, but an
  opt-in single-backend route now runs the WHOLE graph on the Vulkan
  device through a plain gallocr (no sched, no CPU secondary, no
  mixed-backend buffers), which sidesteps the sched subbuffer fault
  entirely instead of waiting on a pin-side fix. Three VK-specific
  hazards were diagnosed and fixed on the way: (1) the fold-pool device
  mirror needed per-tensor ALIGNED slots (the raw pool copy kept ggml's
  16-byte alignment, below minStorageBufferOffsetAlignment, and the
  misaligned weight bindings faulted the VK conv2d dispatch);
  (2) views created during the build captured the fold tensors' HOST
  data pointers and had to be re-derived after the mirror (the sched
  path re-inits views at sched_alloc_graph, the plain gallocr does not);
  (3) the graph's named weight leafs are bound to the HOST originals
  (BN folding needs host dereference) and must be repointed at their
  device copies (`OcrWeights::retargetGraphToDevice`, a full src-chain
  walk — the weight leafs live in the meta pool, not the graph ctx).
  Measured (medal_table, idle GPU): **e2e 183-186 ms** — a 17x cut from
  the CPU fallback's 3118 ms — with 98/98 valid decodes, run-to-run
  deterministic, and text IDENTICAL to the CUDA route on all 89 shared
  box coordinates. The conv router keeps VK det graphs on im2col+GEMM
  (the pin's direct conv_2d dispatch segfaults in the NVIDIA driver at
  the 736x1184 production geometry; rec's 320x48 shapes run clean on the
  direct route).

- **Vulkan follow-up (latest session): 120 ms e2e** — three further
  findings cut the single-backend route from 295 ms to **119.8-120.9 ms
  (inf 54.3: det 10.5 + rec 44; post 57)**:
  1. **Batched rec un-blocked for VK.** The batch gate excluded Vulkan by
     name with a stale justification ("a VK batch would execute on the
     CPU secondary anyway") that predates the single-backend route; the
     expiry condition fired and VK sessions now run the chunked batch.
     The chunk cap is per backend: CUDA keeps 48 (im2col VRAM cliff),
     Vulkan keeps 112 — the direct-conv route has no im2col
     materialization, so its workspace scales linearly with N and one
     chunk covers a dense image (3 computes -> 1; the per-chunk fixed
     cost is amortized away).
  2. **NV_coopmat2 is a 3x NEGATIVE optimization for this workload** —
     `GGML_VK_DISABLE_COOPMAT2=1` drops the rec 104-row chunk from
     181.5 ms to 60.3 ms of pure GPU time AND makes the outputs an order
     of magnitude closer to the numpy reference (max_diff 0.00354 ->
     0.000384). nsys shows host-side submit cost is negligible
     (~1630 vkCmdBindPipeline per frame, 0.11 ms total; GPU time is all
     in vkWaitForFences), so the gap is kernel quality, not dispatch
     count — the coopmat2 f32 conv/matmul shaders lose to the cm1/naive
     paths on this driver. llama.cpp tracks similar Vulkan/coopmat2
     regressions upstream. The env is pin-official; making the pin
     default cm2-off needs a cross-task impact sweep first, so it stays
     an explicit opt-out in the deployment notes for now.
  3. **The probe's backend selector was mislabeled** — init_by_name
     matches device names ("Vulkan0") exactly, so every "backend=Vulkan
     device=CUDA0" probe row ever printed measured CUDA. The probe now
     resolves through `ggml_common::find_gpu_backend` (with an explicit
     CPU bypass); true-VK numbers above supersede the old probe rows.
  The recognize-phase chunk upload also had a latent out-of-bounds read
  (global-crop offset over a single-chunk buffer from the second chunk
  on) — fixed alongside the per-backend cap. VK vs CUDA text is
  unchanged-in-content: every box differs by at most 1 px of quad
  geometry (threshold-edge connected-component jitter), no text drift.
  Remaining gap to CUDA's 88 ms is the rec attention/linear section
  (~25 ms over the conv share) and the post stage (~57 ms CTC+crop).

- **Post-stage measurement (current instrumentation)** —
  `aicore_ocr_post_timings()` now reports DB boxes, crop/resize/pack, CTC
  decode, result assembly, and graph input/output transfers without changing
  the common pipeline-timing ABI. On the 98-box `medal_table` F32 run
  (RTX 4090, Vulkan single-backend, coopmat2 disabled, 2 warmups/5 samples),
  p50 was 114.81 ms e2e / 48.12 ms post: DB 2.64 ms, crop 3.31 ms, CTC
  2.82 ms, output readback 10.30 ms, input upload 2.71 ms. These stages do
  not yet sum to the common post wall time; the remainder is explicitly left
  unclaimed pending a graph-call orchestration breakdown. The same protocol
  measured CUDA at 91.00 ms e2e / 36.24 ms post (F32 direct+TF32 opt-ins),
  with 98 boxes in both runs. This is a diagnostic baseline, not a Paddle
  comparison or a justification to change global coopmat2 defaults.

- **Vulkan session routing (this session)** — with the sched_gpu_tagging
  gate closed, a VK session runs every node on the CPU secondary, so its
  graphs are built with the CPU conv paths (winograd/island/batched GEMM)
  and computed with plain `graph_compute` on the CPU lease: 2.49 s vs the
  2.46 s plain-CPU session (the old mixed sched allocation crashed with
  SIGBUS because activations landed in VK memory the CPU compute could
  not read, and the sched itself added ~1.7 s of split overhead to a
  single-backend graph). VK GPU routing stays blocked on the subbuffer
  fault diagnosed earlier.
- **Fixed-48 chunking is load-bearing** — a "balanced" 48/50 chunking
  experiment (two cached builds with different N) made the end-to-end
  decodes non-deterministic (94/92/94 valid across identical runs) while
  every fixture gate stayed green; the fixed cap keeps ONE cached build
  per geometry and the decodes are bit-stable. Reverted to the fixed cap.

- **Official-alignment status (measured against paddlepaddle-gpu 3.0.0 +
  paddleocr 3.0.1 on the same host/image, medal_table.png)** — CLOSED for
  practical purposes: with the official det preprocessing ("min" 736/4000
  round-half-even 32), the official-semantics DB post-process (8-connected
  components, hull min-area rect, box_score_fast over the raw rect region,
  min_size 3, Clipper-equivalent unclip 1.5), the official rec crop
  pipeline (image-space quads, black... rather NORMALIZED-ZERO rec pad per
  paddlex resize_norm_img, BGR order, row-interleaved fixed-320 packing),
  the end-to-end text comparison is **98/98 valid decodes, 77/98 (79%)
  string-identical to the official** with a near-1:1 box set (98 vs 93).
  Most residual diffs are punctuation-width variants (（USA） vs (USA))
  or cases where OUR decode is the sensible one (the rank column 3..14
  decodes correctly here while the official rec returns garbage on those
  tiny crops). The historical 2/86 "common text" disaster was rooted in
  TWO compounding bugs, both fixed: (1) the rec input packer appended the
  width-pad AFTER a (3,h,recW) pack, so any recW<320 crop re-read as
  (3,48,320) interleaved channels/rows into garbage — the pack now writes
  the (3,48,320) layout directly with the pad inside every row; (2) an
  earlier "black pad" misread of resize_norm_img (np.zeros is in the
  NORMALIZED domain = gray 127.5) had put an out-of-distribution -1 fill
  into every short crop. The fixture probes could not see either bug (the
  numpy replay mirrors this runtime, a self-consistency gate); the
  paddle-truth per-op bisect was prepared (PIR backward-chain fetch) but
  became unnecessary once the paddle-cross-check on our own intermediates
  isolated the input pipeline.
- **Same-image speed** (98-box frame, shared GPU): CUDA e2e ~238 ms
  (pre 8 + det+rec inference ~170 at the 4.4x-larger official resolution +
  post ~56) vs the official pipeline's 71.8 ms; CPU ~2447 ms (the big det
  is FLOP-bound on CPU). The remaining GPU gap is structural: ggml runs
  every conv as im2col+F32 GEMM with per-op dispatch, while paddle uses
  cuDNN-style direct convs; the convergence path is a direct-conv CUDA
  kernel (GGML_OP_CONV_2D_DIRECT is declared but unimplemented in this
  pin) or per-op fusion, tracked separately.


- **Text decoding** — the CTC decoder handles both published container
  conventions: vocab = dict+2 (raw `ppocr_keys_v1` vocabulary, trailing space
  class appended at export) and vocab = dict+1 (the table already carries its
  own trailing space entry). The trailing space class is real recognized
  text and is decoded, not skipped.
- **Accuracy fixtures (corrected)** — det/rec/layout release gates come from
  an independent upstream Paddle predictor, never from a numpy replay of the
  same GGUF. `gen_ocr_fixtures.py` now keeps only `--fetch-at` diagnostics;
  `export_ocr_fixture.py` owns predictor export. The official layout assets
  are published in `ocr-fixtures`; an isolated empty-cache run downloaded all
  nine arrays, verified their pinned SHA-256 values, and passed the CPU graph
  and decoded-region gates twice per scenario.
- **Export visualization** — the annotated image follows the official
  PaddleOCR `draw_ocr` style: red 2-px closed polygon outlines (boxes below
  `drop_score` 0.5 are skipped), the image resized to a 600-px long side,
  and a white right-hand text panel ("index: text score", CJK-capable font,
  wrapping and horizontal panel continuation exactly as `text_visual`).
- **CPU blocked island** — on AVX-512 hosts all three graphs (rec/det/
  layout) route their conv/affine/hard_swish/SE chains through the shared
  blocked-layout island (`core/AICore/src/common/blocked_conv.{hpp,cpp}`);
  fixture max|diff| rec 3e-4 / det 3.6e-3 / layout 6.3e-3 (stock: 6.5e-3 /
  3.6e-3 / 1.2e-2). The island consumes each op's OWN input var, so the
  branched FPN topology is handled correctly.
- **Stage timings** — `aicore_ocr_run` reports the common timing struct with
  `valid_fields` set: inference covers det + rec + layout graph compute,
  postprocess excludes it, so the dialog's ms numbers are truthful.
- **GPU dispatch-root-cause fix (WEIGHTS buffer tagging)** — every task
  loader that allocated weights with `ggml_backend_alloc_ctx_tensors*()`
  never called `ggml_backend_buffer_set_usage(..., WEIGHTS)`. The sched's
  pass-1 weight-following / offload routing requires that usage tag, so
  with an "active" CUDA backend every node was silently routed to the CPU
  secondary (nsys proof: zero CUDA kernels, only host copies) and the GPU
  numbers were CPU numbers plus copy overhead. Tagging the buffers
  (OCR, facedetect, yolo, rmbg, gaussian, lightglue, sam3, multi_view_recon,
  depth, trellis, gkd, lingbot, loma, rfdetr — sam3d's loader already had
  it) plus the OCR folded-constant pools routes weight-consuming ops to
  the GPU. Measured single-forward on the idle GPU: rec 40.5 -> 5.3 ms,
  det 204 -> 24 ms, layout 233 -> 18 ms (5-13x). CUDA graphs are also now
  compiled in (`GGML_CUDA_GRAPHS=ON` with the custom-op-exclusion patch
  `patches/cuda_graphs/0001`, which keeps sam3d host-orchestrated ops
  out of capture). Dense-image e2e on an idle GPU: ~2.7 s -> ~0.18 s (batched rec);
  numbers measured while another GPU process saturates the card are
  contention-dominated and much worse.
  Vulkan keeps the legacy all-CPU routing for now. The vk subbuffer fault
  is fully diagnosed: with tagging on, the sched's offload threshold
  (batch < 32) parks the small SE-block ADD on the CPU secondary, the
  downstream CLAMP has no weights so the sched picks Vulkan, and its
  view input inherits the CPU buffer through gallocr's
  `ggml_backend_view_init` — `ggml_vk_tensor_subbuffer` then treats the
  host pool as device memory and faults (SIGBUS; nsys/backtrace
  verified). `GGML_OP_OFFLOAD_MIN_BATCH=1` removes the CPU island and
  the run completes cleanly (1.20 s, 3x over the all-CPU VK path), which
  confirms the mechanism; a durable fix (per-backend min-batch default,
  or dropping the host-buffered view at the AICore build site) is
  tracked separately before the tagging gate opens for VK.
- **Benchmark vs official** — same-host A/B against the official PaddleOCR
  pipeline (tools in `benchmarks/aicore/tasks/ocr/bench_ocr.cpp` +
  `benchmarks/aicore/tasks/ocr/bench_paddle_official.py`, protocol 3 warmups + 10
  timed end-to-end runs, PP-OCRv4 mobile, dense 74-box image):

  | pipeline | device | e2e p50 |
  |---|---|---|
  | official PaddleOCR | GPU (CUDA) | 112 ms |
  | official PaddleOCR | CPU (paddle, no mkldnn) | 6461 ms |
  | AICore ocr | CPU | 3117 ms (**2.1x faster than official CPU**) |
  | AICore ocr | CUDA (official min/736 det) | ~238-292 ms |
  | AICore ocr | CUDA (GPU shared with a saturating process) | ~3.0 s |

  **Controlled re-measurement (supersedes the table for a current winner
  claim):** on the same RTX 4090 and `medal_table.png`, with F32 models,
  3 warmups and 10 timed end-to-end calls, official PaddleOCR GPU measured
  **68.63 ms p50 / 74.63 ms p95** (93 text rows). AICore CUDA with the
  direct+TF32 candidate measured **105.72 ms p50 / 115.43 ms p95** (98
  boxes); AICore Vulkan single-backend/direct-conv with coopmat2 disabled
  measured **107.87 ms p50 / 111.11 ms p95** (98 boxes). Neither AICore
  backend is presently faster than Paddle under this controlled timing
  protocol. The 93-vs-98 output count also means this is not yet a text and
  spatial parity proof; no "faster than Paddle" release claim is permitted
  until a per-box semantic gate and a repeated same-protocol A/B pass.

  Remaining CUDA gap vs official: (1) the rec per-crop loop still issues
  74 sequential graph computes (batching blocked on the 4-D attention
  re-encode below), (2) box postprocess is single-threaded (~110 ms),
  (3) det/activation node count could shrink via graph fusion. Our
  F16/Q8_0 GGUF source tensors stay in the host-readable GGUF metadata, but
  `OcrWeights::load()` materializes F32 compute tensors because the current
  graph uses F32-only binary/im2col/mul_mat operands. Therefore these files
  are not native low-precision inference and must not be claimed as a
  quantized speedup. A native F16 dispatch requires an official text/space
  accuracy gate and a same-protocol p50 improvement before it can replace
  F32. Batched rec is the next leverage point, but it is BLOCKED on a
  structural constraint: the rec
  graph is batch-safe in Paddle semantics (numpy replay: N=2 output
  halves match N=1 within 1.7e-6), yet the SVTR attention head reshape
  (N,T,3,heads,dim) is rank-5 while ggml tensors are 4-D — N=1 folds the
  size-1 batch axis away, N>1 cannot (mul_mat aborts at build). Batched
  rec requires re-encoding the attention head in 4D first (e.g. fold
  (3,heads) -> one axis with per-(n,head) slice views, or a ggml 5-D
  patch).
- **Batched rec (automatic on CUDA sessions)** — the 4-D attention
  re-encode in buildGraph: each of the rec graph's TWO serial attention
  blocks bypasses its rank-5 reshape chain with strided (d,t,h,n) views
  of the qkv projection (materialized contiguous before mul_mat — the
  CUDA kernel does not preserve strided src0/src1 element order the way
  the CPU kernel does) + batched mul_mat (the llama.cpp attention
  layout), and matmul_v2 places the weight on src0 so ggml's batch
  broadcast rules hold for N>1. Depthwise convs run as one batched GEMM
  for ANY N: the contiguous {W,H,C,N} input reshapes to {W,H,1,C*N}
  (i = c + n*C), and the per-channel filters are ggml_repeat-tiled to
  the full C*N batch — ggml's mul_mat broadcast maps src0's batch as
  i12/r2 (c slowest), which scrambles the c-fastest reshape order, so
  the tiny filter tensor is tiled instead of relying on broadcast (also
  kills the ~30k-node per-channel expansion whose non-contiguous views
  the CUDA IM2COL rejects, and the N=1 channel-0 weight view that did
  the same). Crop collection is parallel (phase A); phase B runs fixed
  48-row chunks (tail pad-filled; the cache key never varies). 48 is
  the measured linear-scaling cap: 10/30/84 ms per forward at
  N=4/16/48 on an idle RTX 4090, collapsing at N=96 (15.5 s) when the
  im2col workspace pushes the allocator against VRAM. Numeric evidence:
  per-slab bitwise self-consistency at every measured N, and the
  N=4/16/48/96 CUDA outputs match the N=1 fixture reference within the
  stock-vs-fixture noise (max diff ~6e-3, p50 ~1e-8, argmax identical).
  Dense-image e2e on the shared GPU: ~2.7 s (per-crop) → ~0.18 s
  (batched). CPU sessions keep per-crop N=1 (the island wins there);
  Vulkan sessions keep per-crop until the vk subbuffer fault that keeps
  sched_gpu_tagging off is fixed.
