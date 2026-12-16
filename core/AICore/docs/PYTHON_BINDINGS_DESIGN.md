# AICore Python bindings and wheel integration design

Status: proposed architecture; implementation and model acceptance are pending.
Research date: 2026-12-03. This document records a design investigation, not a
claim that the proposed Python interfaces already exist.

Implementation update (2026-12-04): the facade, bindings, native asset adapter
and recipe tools now exist. The historical proposal below is retained for
design provenance; current usage is documented in the
[examples guide](../../../examples/Python/aicore/README.md) and current
acceptance commands in the [Python tests guide](../../../python/test/aicore/README.md).
Implementation presence does not close the full numerical, QuerySplat TTO or
release acceptance gates.

## Revision R: authoritative ownership and feasibility review

This revision records the clarified requirement that **CloudViewer may depend
on and wrap AICore; AICore must never depend on CloudViewer**. It supersedes the
ownership, facade placement, asset migration, and API sketches in the initial
proposal retained in sections 1-13. In particular, the original CVCoreLib asset
promotion and `aicore/cpp/` facade are withdrawn. The complete task inventory,
buffer/lifecycle contracts, numerical gates, and wheel acceptance requirements
remain applicable. No production bindings or asset migration are implemented
by this document.

### R1. Dependency direction and responsibility

Arrows mean "depends on". Boxes within CloudViewer and AICore denote source
modules, not additional shared libraries.

```mermaid
flowchart TD
    P[cloudViewer Python package] --> B[Existing selected pybind extension]
    B --> D[CloudViewer data: AI asset adapters]
    B --> F[CloudViewer aicore: C++ sessions and results]
    D --> A[AICore public C ABI]
    F --> A
    Q[Qt plugins and their AI adapters] --> A
    A --> R[One libAICore: tasks, runtime, assets]
    R --> C[Existing CVCoreLib primitives]
    R --> T[Existing private third-party dependencies]
```

The CloudViewer target aggregates its `data` and proposed `aicore` OBJECT
modules, following the local Open3D-derived module pattern. Its existing
DB/reconstruction dependencies remain outside the simplified diagram. No
CloudViewer, CV_DB_LIB, CV_IO_LIB, CVPluginAPI, plugin, or app target is allowed
in AICore's direct or transitive dependency closure. A namespace named
`cloudViewer` in existing CVCoreLib utilities is not itself that target edge.

| Responsibility | Authoritative owner | Consumer contract |
|---|---|---|
| Model files, URLs, digest/size, defaults and component roles | Existing AICore task catalogs | Enumerate/select through additive public C queries |
| Selected operation's component closure and runtime sample recipes | Owning AICore task/pipeline | Named roles and ordered input groups; no frontend dependency solver |
| AI download, integrity, locks, resume and extraction | AICore `assets` source submodule | Public C preparation API returning owned receipts/paths |
| Sessions, typed inference and result allocation | Existing AICore tasks/runtime | Existing opaque handles, allocators and timing contracts |
| C++ session/result conveniences and geometry adaptation | `libs/cloudViewer/aicore/` | Calls only public AICore headers; uses upper types where useful |
| C++ model/sample preparation conveniences | `libs/cloudViewer/data/` | Thin native-asset adapters; no second catalog or HTTP engine |
| Python registration and batch/export convenience | Existing pybind and Python package | Typed conversions, lazy jobs, output receipts |
| GUI progress, application singleton and DB insertion | Existing Qt/plugin owners | Adapt the shared AI service from their workers |

Do not build both a full `core/AICore/include/aicore/cpp/` SDK and a second
CloudViewer facade. Reuse existing `runtime_raii.h` where applicable. Keep C ABI
ownership and task math below; the single new public C++ facade belongs above.
STL, exceptions and CloudViewer geometry can exist in that upper facade, but
never cross the AICore C ABI.

### R2. Why assets belong in AICore rather than CVCoreLib

Sharing consumers does not determine ownership. These assets are prepared for
AICore tasks; their content identity, selected dependencies and compatibility
are observed there. AICore can own generic transfer mechanics underneath its
asset API without depending on a frontend.

| Candidate | Assessment |
|---|---|
| CVCoreLib | Technically possible, but unnecessarily expands the point-cloud core's public responsibilities; an existing data-root primitive alone is not sufficient justification |
| AICore `assets` | Chosen for AI models and runtime samples; both wheel and plugins already consume AICore |
| CloudViewer `data` | Appropriate public convenience layer; making it the native asset owner would force plugins/AICore upward |
| CVPluginAPI or Python | Cannot be the common AI owner without violating isolation or duplicating preparation |

Implement this as sources in the existing monolithic AICore target, for example
`core/AICore/src/assets/` and an additive, versioned
`core/AICore/include/aicore/assets_capi.h`. It is a separately maintained source
submodule, **not** a separately shipped `libAICoreAssets` or per-task library.
New generic filesystem code in CVCoreLib is not required. Continue calling its
existing data-root/filesystem primitives where appropriate.

Migration must reuse and relocate existing behavior, rather than add another
independent downloader:

1. Move the AI integrity/lock/resume/consumed-member contract out of its current
   CVPluginAPI consumers into AICore assets. Preserve exact request identity,
   `.part` handling, destination recheck under lock, cancellation and ledger
   compatibility. Distinguish hash-verified data from existing size-only rows.
2. Adapt the existing curl/minizip dependencies for a synchronous, headless
   native service. Remove the upper `cloudViewer/data/Dataset.h` include from
   any reused transfer implementation. Do not copy disabled TLS verification
   or unchecked archive paths. A caller need not create QApplication or a
   Qt event loop to prepare assets.
3. Keep model catalogs in their task owners. Move shared AI sample descriptors
   from frontend tables once; validation-only goldens/thresholds stay with the
   existing validation owner. Native runtime imports never read a source-tree
   manifest or execute a test probe to discover models.
4. Make GUI AI consumers and new CloudViewer data adapters delegate to this
   owner, deleting the superseded AI preparation paths. Retain UI signals,
   translations and application-singleton behavior at the frontend.

There is an important scope boundary: existing non-AI point-cloud Dataset and
CVPluginAPI sample users must remain usable with `AICore_ENABLED=OFF`. Do not
redirect all legacy Dataset downloads into the inference library or make all
of CVPluginAPI unconditionally link it. Existing non-AI transport can remain
at its existing owner; this proposal adds no third AI transport. Unifying
every non-AI transfer too would be a different requirement, potentially
justifying an independent generic leaf. It cannot simultaneously require
all transfers inside libAICore and preserve AICore-free non-AI builds.

### R3. Thin registration in cloudViewer/data is feasible and recommended

Use proposed generic `cloudViewer::data::AICoreModel` and
`cloudViewer::data::AICoreSampleData` adapters rather than one model table/class
per task. They accept task/preset/operation and explicit data-root/offline
options, delegate preparation to the native owner, and expose a copied or
owned receipt with component-role paths. Multi-component models can span
several existing cache folders: shared RMBG stays in `rmbg_models`, and optional
TRELLIS positional slots remain correct. Sample data exposes named inputs and
ordered groups, rather than assuming every task consumes one image.

Composition is preferable to inheriting existing `DownloadDataset` unchanged:
its `DataDescriptor` stores MD5, and `Dataset.cpp` skips extraction when the
destination directory already exists. It does not provide the required
SHA-256, component resolution, or verification of consumed archive members.
Reusing its public "prepare cached assets, return paths" convention is sound;
routing AI through those weaker checks is not. Reuse `Dataset` path accessors
only where their one-prefix layout accurately describes the prepared asset.

| Existing entry point | Required integration |
|---|---|
| `libs/cloudViewer/data/CMakeLists.txt` | Add the AI adapter sources only when AICore is enabled |
| `libs/cloudViewer/CMakeLists.txt` | Aggregate the new facade OBJECT sources and explicitly link the final CloudViewer target to AICore |
| `CloudViewer.h.in` and existing header installation | Export appropriate optional facade/data headers; do not edit the generated umbrella instead |
| `libs/Python/pybind/data/dataset.cpp` | Explicitly register the two thin classes and their owned receipt accessors |
| `libs/Python/pybind/cloudViewer_pybind.cpp` | Register the aicore submodule after the types its methods use have been declared |
| Existing package staging and loader | Expose the same data/aicore API from the selected CPU/CUDA binding variant |

Adding a file to `data/` does **not** automatically create a Python binding.
The benefit is reusing the existing native-module, pybind-registration and
wheel-packaging path; explicit registration and source/loader updates remain
necessary. A newly compiled AI dataset constructor can prepare its cache
automatically, while importing the package must not download models.

For CMake, `$<TARGET_OBJECTS:data>` supplies object files, not their complete
link interface. Explicit final-library linkage is required. Use PUBLIC AICore
usage requirements if public facade headers expose its C types; keep private
implementation dependencies private and verify static consumer exports. Only
add a direct pybind-to-AICore link if binding source actually calls its API.
There are two definitions of `cloudViewer_link_3rdparty_libraries`: the one
redefined in `libs/CMakeLists.txt` attaches DB/I/O dependencies, while the
earlier lower-level helper does not. Never use that upper helper in AICore.

### R4. Verification performed for the registration path

The revised source audit observed HEAD
`7f6b1c6b81c8ecb007a732bfc8f06452a5aa3edb` plus the concurrent dirty worktree.
The manifest then contained 32 task IDs, 485 scenario definitions and 304 input
assets; the older counts in section 3 describe its earlier snapshot.

An isolated experiment outside the checkout used real public OCR/Attribute
headers and the existing `build_app/bin/libAICore.so`. A tiny
`cloudViewer::data` catalog wrapper was compiled as a `data OBJECT` module,
assembled into an upper native library, and bound with pybind. It copied
borrowed catalog strings rather than retaining pointers invalidated by the
next enumeration call.

| Experiment | Result |
|---|---|
| Aggregate OBJECT sources without final AICore link | Expected undefined-reference failure; proves the missing-link hazard |
| STATIC upper library, native executable and Python extension | Passed; 45 OCR download rows and two local Attribute recipes |
| SHARED upper library, native executable and Python extension | Passed with the same catalog data |
| Import from `/tmp` without DISPLAY; repeat enumeration; invalid task | Passed; copied metadata remained valid and invalid input became ValueError |
| Existing AICore binary's resolved dependency closure | No CloudViewer/DB/I/O/CVPluginAPI/plugin target library found; no unresolved library with the audited runtime paths |

The local experiment used Python 3.11.14 and installed pybind11 3.0.1; the
repository pin is 3.0.0. Evidence is in
`/tmp/acv-aicore-data-probe-ix8ysbn0/results.json` with sources/build logs next
to it; temporary paths are audit evidence, never production configuration.
This proves the assembly and metadata-binding path on this Linux host. It
does not prove downloads, extraction, inference, release-wheel installation,
Qt5/Qt6 compatibility after migration, or other platforms. The existing binary
may predate source edits; no clean candidate wheel was built.

### R5. Attribute and the actual three gaps

`attribute` is the **PULC person/vehicle attribute-recognition task**, not a
generic object property or a name for all downloadable assets. Its two current
F32 recipes describe `pulc-person-f32.gguf` and `pulc-vehicle-f32.gguf`:
person attributes include clothing/age/direction; vehicle attributes include
color and type. The public preset struct explicitly says "local conversion
recipe" and identifies `source_sha256` as the original ONNX hash. It has no
GGUF download URL/digest fields. qAnyLabeling correspondingly offers "Convert
locally" when that model is absent.

This finding must not be generalized to other tasks or to the whole internet:

- The [PP-OCR release assets](https://github.com/Asher-1/cloudViewer_downloads/releases/expanded_assets/PP-OCR)
  contain downloadable GGUF variants and sample archives. The isolated native
  OCR enumeration returned 45 rows with HTTPS URLs.
- The [X-AnyLabeling upstream release](https://github.com/CVHub520/X-AnyLabeling/releases/expanded_assets/v2.0.0)
  contains both PULC ONNX source models. Downloadable ONNX is not an integrity
  descriptor for the converted GGUF that AICore executes.
- The source catalogs and `test_catalog_dump_urls` already supply many other
  published GGUF families. The missing interface is an installed production
  aggregate API, not a need to recreate or republish those catalogs.

The precise unresolved statement is: **the current Attribute-owned catalog
does not register a qualified downloadable GGUF artifact**. This audit does
not establish that no such artifact is hosted anywhere. An unauthenticated
GitHub API inventory hit a rate limit; positive release-page evidence above
is not an exhaustive search of every repository or host.

| Gap | Correct interpretation and action |
|---|---|
| Production discovery/preparation | Aggregate existing native catalogs and selected component closures; provide AICore assets plus the thin data registrations. Reuse published URLs/digests and caches |
| Plugin-only reusable behavior | Move only missing headless algorithms/compositions, such as tracking and LingBot pose/window operations, to their existing task owners before binding equivalent Python capabilities |
| Specific incomplete artifact contracts | For Attribute and any comparable local-only row, first look for an existing matching GGUF and verify URL, exact hash/size, format and numerical consumer. Register it if qualified; publish only genuinely missing artifacts. Audit sample rows lacking exact digests too |

Do not infer automatic readiness from a filename, source ONNX hash, a cache
directory's existence, or another task's successful download. Conversely, do
not label all tasks unavailable because one task lacks published GGUF metadata.

### R6. Revised Python surface

Names are proposed, not executable current APIs. `data` prepares assets;
`aicore` owns typed sessions/results and batch convenience. Neither facade
owns another copy of model facts.

```python
import cloudViewer as cv

model = cv.data.AICoreModel(
    task="yolo", model="default", operation="detect",
    data_root="/data/cloudViewer_data", offline=False)
samples = cv.data.AICoreSampleData(
    task="yolo", recipe="default", data_root="/data/cloudViewer_data")

with cv.aicore.YoloSession(model=model, device="auto") as session:
    for path in samples.paths["images"]:
        image = cv.io.read_image(path)
        result = session.detect(image)
        cv.aicore.write_result(result, "outputs")

with cv.aicore.run_examples(
        tasks="all", models="default", data_root="/data/cloudViewer_data",
        device="auto", output_dir="outputs", errors="continue") as batch:
    for record in batch:
        print(record.task, record.model, record.status, record.output_paths)
```

The image overload is an upper CloudViewer adapter to the public native image
view, with the same stride/ownership rules as NumPy. Output writing must assign
collision-free per-input identities; the sketch's directory is not a fixed
filename. A local-path session constructor remains network-free. Any
`from_pretrained` or `prepare_samples` convenience delegates to the same data/
native preparation owner; an additional Cache policy object is unnecessary.
The native preparation API accepts root/offline/cancel/progress explicitly.

The one-call runner uses task-owned input recipes and a bounded lazy iterator.
`models="all"` expands runnable variants and selected dependency combinations,
not every component as a standalone model and not every mathematical Cartesian
product. All 32 task rows remain required; local-only assets and unsupported
backend/operation combinations appear explicitly in the result. A default
example run does not count as exhaustive release validation.

### R7. Architecture review and implementation gates

| Review point | Decision / required evidence |
|---|---|
| Direction and isolation | Source/public-header, direct/transitive CMake, exported-target and installed-binary audits must reject upward edges and wheel plugin dependencies |
| Optional builds | Non-AI data still works when AICore is OFF; AI facade sources and bindings are conditional on the existing option, with explicit feature availability |
| Single ownership | One libAICore; existing task catalog, runtime, timing and native gates retained; one AI preparation path shared by plugin/data/batch consumers |
| Cache correctness | Exact identities, SHA-256/size, resume validation, atomic publication, offline reuse, concurrent writers, consumed members, safe extraction and UTF-8 roots verified on isolated caches |
| Compositions | Conditional SAM/RMBG/texture dependencies, tokenizer/projector roles and ordered multimodal inputs resolved below frontends; no duplicated model table |
| Lifetime and execution | Copy borrowed catalog strings as needed; keep input owners across GIL release; independently own results; serialize mutable session work and respect native callback/thread constraints |
| Capability truth | Extend the current incomplete native task/device query; no Python platform whitelist, invented quantization support or silent backend fallback |
| Numerical acceptance | Existing native all-backend gates plus installed-Python boundary consumers for every affected task/model/operation; upstream truth remains distinct from binding parity |
| Packaging and size | Reuse existing Open3D-derived build/staging; inspect actual wheel bytes and clean installation. Bindings improve utility but do not themselves shrink CUDA/VTK or the existing extension |
| Qt migration | Moving existing Qt-consuming preparation requires both Qt-major gates; the isolated metadata experiment is not that acceptance |

A prepared model is not automatically inference-validated on every backend.
Downloadability, successful native load, and numerical acceptance must remain
separate observations. Asset preparation must not take inference device locks
or eagerly initialize a GPU. Follow the existing release gates in section 12;
do not create a second Python accuracy framework or claim release completion
from the feasibility experiment.

### R8. Industry comparison and bounded conclusion

The local Open3D checkout and its
[Dataset](https://www.open3d.org/docs/latest/python_api/open3d.data.Dataset.html)/
[DownloadDataset](https://www.open3d.org/docs/latest/python_api/open3d.data.DownloadDataset.html)
APIs support the native-data-adapter and explicit pybind route. That is a
structural reference, not evidence that its MD5/cache behavior satisfies
AICore's stronger artifact contract.
[Hugging Face file downloads](https://huggingface.co/docs/huggingface_hub/en/package_reference/file_download)
provide relevant pinned-revision, selected-file and offline-cache semantics;
[PyTorch Hub](https://docs.pytorch.org/docs/stable/hub.html) likewise separates
cached model acquisition from model execution. These precedents justify API
semantics, not adding their frameworks as AICore dependencies.

Session/result ownership and bounded execution can follow the cited ONNX
Runtime/pybind/OpenVINO contracts without replacing AICore. A separate Python
runtime, plugin forwarding, a new inference framework, a second model catalog,
and a packaging-backend migration all add obligations without solving a
requirement here. A separately installable AICore wheel might justify a
different extension boundary in another project; this request explicitly
keeps the existing CloudViewer wheel.

The revised recommendation is therefore the **best-supported fit for the
stated repository constraints among the evaluated alternatives**, with
ownership and registration feasibility demonstrated. There is no defensible
proof of a universally optimal architecture across the internet. Maintenance,
correctness and performance still require the implementation and acceptance
evidence above; no speedup, size reduction or all-model success is claimed.

## Initial proposal retained for research history

Sections 1-13 below preserve the initial investigation. Apply Revision R above
where placement, ownership, asset migration or API sketches differ.

## 1. Decision and requirements

Add `cloudViewer.aicore` through the existing pybind target and wheel pipeline.
Place the reusable C++ interface in `core/AICore/include/aicore/cpp/`, above the
existing C ABI. Keep one `libAICore`, its task implementations, and its runtime.
Promote shared asset mechanics from their existing consumers into `CVCoreLib`;
keep model meaning and dependency resolution in AICore. Plugins and Python
consume these lower owners independently.

The acceptance surface is every current AICore task, every supported operation,
every published model variant and its selected dependencies, sample-data
preparation, typed inference output, and reproducible batch export. Supporting
all tasks does not mean loading all models simultaneously or claiming that every
model supports every backend.

The following constraints are fixed:

1. `AICore` never links `CloudViewer`, `CV_DB_LIB`, `CV_IO_LIB`, `CVPluginAPI`,
   plugin targets, or application targets. Its C++ headers never include them.
2. The Python inference path never calls a plugin, plugin command, application
   binary, JSON-RPC endpoint, or private ggml interface.
3. The C ABI remains the binary boundary. C++ conveniences are inline adapters;
   STL, exceptions, Python, Qt, and cloudViewer geometry types do not cross it.
4. Existing runtime, catalogs, digests, data-root behavior, cache layout, task
   preprocessing, timing, cancellation, and numerical gates retain one owner.
5. Keep the current Open3D-derived CMake/pybind/package flow. A packaging-backend
   migration, a separate pip distribution, and per-task shared libraries are
   unnecessary for this request.

The name `cloudViewer.aicore` is a Python namespace, not a reverse C++ dependency.
Importing it still imports the enclosing cloudViewer package. This proposal
does not promise an independently installable, Qt-free Python distribution.

## 2. First Principles Analysis

### Deconstruction

The irreducible operation is:

```text
verified model components + decoded input + explicit request
    -> persistent native session -> owned typed result
```

A short Python loop can resolve a model, load it once, read each input, invoke
inference, and save each result. Roughly 20-40 lines can express that sequence
for one simple task using existing primitives; this is a complexity estimate,
not an implementation measurement. It cannot define the native primitives,
prove buffer lifetime, resolve multi-model pipelines, or establish accuracy.

Assumptions rejected by source inspection:

- A wheel containing AICore does not imply a complete public Python API.
- A plugin is an existing consumer, not the owner of reusable inference.
- A single `run(dict) -> JSON` function cannot preserve all image, point-cloud,
  multi-view, streaming, prompt, tracking, and generative contracts efficiently.
- Holding a session alive does not preserve buffers overwritten on the next run.
- Model quantization does not determine activation precision or memory use.
- Adding bindings does not by itself reduce native runtime size.
- `PRIVATE` linkage does not remove a required shared library at runtime.

### Reconstruction and tradeoffs

| Dimension | Chosen design | Plugin forwarding / duplicated Python engine | Reason |
|---|---|---|---|
| Code | Thin task adapters; move shared mechanisms once | Repeated task, catalog, download, and export logic | Existing inference already owns the semantics |
| Dependencies | Existing pybind11/NumPy and native dependencies | Plugin/app runtime or a second inference framework | Neither solves a missing numerical operation |
| Memory | Borrow compatible inputs; own outputs; bounded iteration | File round trips or accumulating all outputs | Resident memory follows in-flight work |
| Complexity | Conversion/export O(input + output bytes); task algorithm unchanged | Additional serialization, decoding, and reloads | Avoid work unrelated to inference |
| Readability | Named task options, operations, and result types | Untyped universal option dictionaries | Validate errors before expensive work |
| Extension | Add a task binding and its acceptance rows | Repeat integration in each frontend | Stable contracts carry existing behavior |
| Safety boundary | Existing C ABI and native runtime ownership | Cross-system lifetimes and plugin dependencies | Consumers can evolve independently |
| Choice | **Existing extension + inline C++ facade + lower shared asset owner** | Rejected | Additional services are justified only by concrete shared responsibilities |

### Implementation constraints

Keep arrays borrowed only for the documented call duration. Centralize cache
mutations. Stream batch inputs and outputs; default to one active session.
Preserve the owning algorithm's complexity; do not claim all inference is O(n).
Do not create another scheduler or arbitrary pipeline graph framework.

## 3. Verified local evidence

Source inspection used ACloudViewer HEAD
`e30ffefbbf5e002405719049e0d9e50392cd89a2` plus the pre-existing staged and
unstaged working tree. That working tree includes new Florence2/Grounding
contracts. Open3D reference HEAD was
`2ce4f7e0270a53694e2be651496313256e453c89`. Neither checkout was reset.

These are dated findings. Headers, CMake, and the manifest override the counts
and examples below as the repository evolves.

| Finding | Source and design consequence |
|---|---|
| Manifest contains 32 task IDs, 478 scenario definitions, and 301 input-asset entries | [`validation_manifest.json`](../../../benchmarks/aicore/gates/validation_manifest.json); these are definitions, not expanded model/backend rows or passing evidence |
| 23 Standard plugin directories directly include public AICore headers | `plugins/core/Standard/`; include scanning finds consumers, not proof of operation completeness |
| No unified `pybind_aicore` registration exists | [`cloudViewer_pybind.cpp`](../../../libs/Python/pybind/cloudViewer_pybind.cpp); existing reconstruction bindings expose some AICore-backed behavior and backend helpers |
| pybind links `CloudViewer::CloudViewer` | [`libs/Python/pybind/CMakeLists.txt`](../../../libs/Python/pybind/CMakeLists.txt); a binding can link AICore independently without making AICore depend on CloudViewer |
| `CV_DB_LIB` privately links AICore; COLMAP publicly links it | [`CV_db/CMakeLists.txt`](../../../libs/CV_db/CMakeLists.txt), [`Reconstruction/src/CMakeLists.txt`](../../../libs/Reconstruction/src/CMakeLists.txt); deleting the packaging copy is insufficient to remove the runtime requirement |
| AICore links CVCoreLib and Qt; its public build interface currently propagates Qt | [`AICore/CMakeLists.txt`](../CMakeLists.txt); distinguish Qt-free public facade from a Qt-free native runtime |
| Generic catalog API covers only depth, DeepLSD, LightGlue, Gaussian, ALIKED | [`model_catalog_capi.h`](../include/aicore/model_catalog_capi.h); aggregate other task catalogs without duplicating their rows |
| Catalog dump already aggregates heterogeneous catalogs | [`catalog_dump_urls.cpp`](../tests/catalog_dump_urls.cpp); move this enumeration responsibility into production AICore and retain the probe as its consumer |
| Data-root ownership is already below AICore | [`data_root_util.cpp`](../src/common/data_root_util.cpp), [`FileSystem.cpp`](../../src/FileSystem.cpp); preserve `CLOUDVIEWER_DATA_ROOT` and `~/cloudViewer_data` |
| Shared GUI assets live in CVPluginAPI | [`ecvModelDownloader.cpp`](../../../libs/CVPluginAPI/src/ecvModelDownloader.cpp), [`ecvAssetIntegrity.cpp`](../../../libs/CVPluginAPI/src/ecvAssetIntegrity.cpp), [`ecvTestDataRepository.cpp`](../../../libs/CVPluginAPI/src/ecvTestDataRepository.cpp); these cannot be the wheel's library dependency |
| A second download/extract path exists inside CloudViewer | [`Download.cpp`](../../../libs/cloudViewer/utility/Download.cpp), [`ExtractZIP.cpp`](../../../libs/cloudViewer/utility/ExtractZIP.cpp); it cannot be called upward from AICore |
| Validation has Python download and fixture handling | [`validate_all.py`](../../../benchmarks/aicore/gates/validate_all.py); reuse its manifest/gates, and converge shared transfer mechanics rather than shipping the validator as the runtime SDK |
| Some reusable algorithms still live in plugins | AICore now owns tracking through `tracking_capi.h`; remaining examples include LingBot `decodePoseC2w`/window stitching; a header binding alone cannot expose equivalent capabilities |
| Attribute presets describe local conversions, not published GGUF downloads | [`attribute_capi.h`](../include/aicore/attribute_capi.h); original ONNX hashes are not GGUF integrity anchors |

Read-only ELF inspection also found the following existing build artifacts:

| Artifact | Uncompressed file size |
|---|---:|
| `build_app/bin/libAICore.so` | 19.7 MiB |
| `build_app/bin/libggml-cuda.so` | 494.8 MiB |
| `build_app/bin/libggml-vulkan.so` | 40.8 MiB |
| `build_app/lib/Release/Python/cuda/pybind.cpython-311-x86_64-linux-gnu.so` | 756.8 MiB |

The inspected extension declares `libAICore.so` in `DT_NEEDED`. The inspected
AICore binary needs CVCoreLib, Qt, OpenCV, VTK, ggml/llama/mtmd, CUDA libraries,
and the existing CuMesh helper. These files may predate the inspected source;
their sizes are not compressed wheel sizes, an incremental size attribution,
or evidence of a current clean build. Symlink aliases must not be counted as
independent runtime payloads.

## 4. External research and applicability

The following primary sources were consulted. The final architecture is a
deduction from the local dependency and data-flow constraints, not a claim
that one external project supplies a ready-made solution for all tasks.

| Source | Relevant fact | Application / limit |
|---|---|---|
| [Open3D build documentation](https://www.open3d.org/docs/latest/compilation.html) and local `cpp/open3d/CMakeLists.txt`, `cpp/pybind/CMakeLists.txt` | Native modules are assembled under a core library; pybind and Python package targets are coordinated by CMake | Reuse module registration and packaging ownership; do not introduce an independent build pipeline |
| [Open3D Dataset API](https://www.open3d.org/docs/latest/python_api/open3d.data.Dataset.html) and local `cpp/open3d/data/Dataset.h` | Datasets prepare a cache and expose paths | Separate asset preparation from inference; retain ACloudViewer's stronger SHA-256/consumed-member checks |
| Local Open3D `cpp/pybind/open3d_pybind.cpp` | Type declarations precede definitions | Register common result/options types before methods using them; avoid import-order-dependent defaults |
| [pybind11 NumPy](https://pybind11.readthedocs.io/en/stable/advanced/pycpp/numpy.html) | Buffer metadata includes shape, dtype, and byte strides | Validate actual layouts and borrow compatible arrays |
| [pybind11 call/return policies](https://pybind11.readthedocs.io/en/stable/advanced/functions.html) | Return policy and lifetime policies control native ownership | Explicit result owners and array bases; lifetime policies alone do not prevent mutation |
| [pybind11 GIL](https://pybind11.readthedocs.io/en/stable/advanced/misc.html) | Native calls do not release the GIL automatically | Release around native work and reacquire before Python access |
| [ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html), [I/O binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html) | Sessions retain loaded state; device placement/copies require explicit contracts | Reuse native sessions; do not advertise device zero-copy through a host-image C ABI |
| [OpenVINO AsyncInferQueue](https://docs.openvino.ai/2025/api/ie_python_api/_autosummary/openvino.AsyncInferQueue.html) | Request pools bound outstanding inference and expose completion | Borrow bounded-work semantics, not its queue implementation; AICore already owns scheduling |
| [Hugging Face downloads](https://huggingface.co/docs/huggingface_hub/guides/download) | Downloads can be version-pinned and file-filtered | Resolve exact selected components; an HF-only cache cannot replace existing GitHub/HF shared paths |
| [CMake linking](https://cmake.org/cmake/help/latest/command/target_link_libraries.html) | Usage requirements and link dependencies have distinct propagation rules | Audit exported interfaces and runtime closure separately, including static consumers |
| [Wheel format](https://packaging.python.org/en/latest/specifications/binary-distribution-format/) | Wheels carry platform-tagged installed files and file records | Inspect the built archive and installed runtime, not source build outputs alone |
| [scikit-build-core](https://scikit-build-core.readthedocs.io/en/stable/guide/getting_started.html) | CMake can drive Python package builds through another frontend | Evaluated; changing the existing frontend does not provide missing task contracts |
| [Google C++ guide](https://google.github.io/styleguide/cppguide) | Headers should be self-contained and include directly used declarations | Enforce facade self-containment; the dependency DAG is a project requirement, not a blanket quote from Google |
| [libcurl certificate verification](https://curl.se/libcurl/c/CURLOPT_SSL_VERIFYPEER.html) | Disabling peer verification skips certificate authentication | Do not copy current disabled-TLS settings when consolidating transports; preserve verified HTTPS with platform trust stores |
| [Python multiprocessing](https://docs.python.org/3/library/multiprocessing.html#contexts-and-start-methods) | Process start methods have different state-inheritance behavior | Sessions are process-local; recreate them in explicitly spawned workers |

The local Open3D revision uses one main pybind extension linked to its native
library. Current ACloudViewer packaging still supports CPU/CUDA pybind staging
and CPU fallback. Reuse Open3D's ownership pattern while preserving that existing
behavior; collapsing the two-pass build is a separate measured packaging change.

## 5. Dependency and ownership architecture

Arrows below mean "depends on". The diagram describes the proposed production
boundaries, not current completed migration.

```mermaid
flowchart TD
    P[cloudViewer.aicore Python helpers] --> B[Existing selected pybind extension]
    B --> F[aicore C++ inline facade]
    B --> C[CloudViewer library]
    F --> A[AICore public C ABI]
    Q[Qt plugins] --> A
    Q --> U[CVPluginAPI Qt adapters]
    C --> D[Existing DB / reconstruction consumers]
    D --> A
    A --> T[One libAICore: tasks and runtime]
    T --> G[Private ggml / llama / backend dependencies]
    T --> S[CVCoreLib: generic asset mechanics]
    U --> S
    C --> S
```

No arrow goes from AICore/CVCoreLib to a Python, CloudViewer, plugin, or app
target. Existing lower-library namespaces containing `cloudViewer` do not mean
linkage to the `CloudViewer` library target; inspect actual target ownership.

| Responsibility | Sole owner | Frontend behavior |
|---|---|---|
| Model identity, URL, exact digest/size, role, default preset | Owning AICore task catalog | Enumerate and select; never duplicate URL tables |
| Selected pipeline dependency closure | AICore task/pipeline | Prepare only required components |
| Root paths, atomic files, locks, HTTP transfer, integrity ledger, safe extraction | CVCoreLib asset implementation | Supply descriptors and observe progress |
| Shared sample dataset descriptors | Lower shared data catalog, relocated from ecvTestDataRepository | Qt and AICore project the same descriptors |
| Runtime demo recipe: operation, input roles, prompts, component selection | Owning AICore task/pipeline metadata | Python runs the recipe; GUI may project it |
| Validation-only references and numerical thresholds | Existing validation manifest/probes | Never expose the test runner as production inference |
| Contexts, graphs, device leases, cancellation, timings | Existing AICore task/runtime | Thin ownership adapters |
| Native result allocation/release | Existing task result contract | RAII/capsules preserve that allocation |
| Python iteration, paths, output naming, optional geometry conversion | Python package / binding boundary | No model math or scheduler |
| UI events, DB insertion, camera capture, dialogs | Existing plugin/app owners | Remain GUI responsibilities |

### CMake consequences

Add `libs/Python/pybind/aicore/` with `target_sources(pybind PRIVATE ...)`, and
link `pybind PRIVATE AICore` explicitly when enabled. A packaging dependency
created with `add_dependencies` or a custom target does not provide linkage.

The new public facade uses only public C headers and standard C++17 headers.
Do not call the CloudViewer-specific global dependency-linking helper on it:
that helper also attaches DB/I/O libraries. No facade shared library or separate
per-task target is needed. Keep backend libraries private to AICore.

Remove unneeded public Qt usage requirements from AICore only after checking
the existing `depth_image.h` convenience API and every static/shared consumer.
Those Qt consumers must explicitly link what they use. Changing `PUBLIC` to
`PRIVATE` does not remove Qt/OpenCV/VTK from the runtime implementation.

Enforce the forbidden dependency edges in both direct and transitive CMake
graphs, in exported targets, and in installed binaries. Generic asset code must
not include AICore model headers: AICore depends on CVCoreLib, so the reverse
edge would create a cycle.

## 6. C++ facade and Python module layout

Mirror CloudViewer/Open3D's concern-based source organization without putting
the new C++ implementation under `libs/cloudViewer/`:

```text
core/AICore/include/aicore/
  <existing task>_capi.h      existing binary contracts remain authoritative
  model_catalog_capi.h       additive aggregate catalog descriptors/queries
  assets_capi.h              proposed asset preparation operations
  runtime_raii.h             existing guards; reuse, do not clone
  cpp/
    AICore.h                 optional C++ umbrella; keep C umbrella unchanged
    Depth.h                  representative inline typed task adapter
    Yolo.h                   other tasks follow the same scoped layout
    ...                      one task file only when it has a real binding
core/AICore/src/
  common/                    aggregate metadata and shared ABI adapters
  tasks/<task>/              task-owned operations and headless compositions
core/include/assets/         promoted generic asset contracts
core/src/assets/             promoted transfer/integrity/extraction mechanics
libs/Python/pybind/aicore/
  aicore.cpp                 submodule + common type registration
  image.cpp                  validated NumPy/image_view conversion
  <task>.cpp                 task options, session, result and operation binding
python/cloudViewer/aicore/
  __init__.py                public typed API from selected native extension
  batch.py                   lazy iteration, output writing, error policy
  conversion.py              optional cloudViewer geometry adapters
python/test/aicore/           boundary and installed-wheel acceptance
```

This is a responsibility map, not an instruction to pre-create empty files.
The asset directory is justified by existing independent GUI, CloudViewer data,
and AICore consumers; generic asset work cannot remain in any one of those
upper consumers. Keep implementation-only declarations private.

Each concrete `*Session` owns the existing opaque task context through
`std::unique_ptr` and its exact C deleter. Result wrappers similarly use the
task's allocation/release contract. Construction checks readiness, preserves
load errors, and translates failure into a specific Python exception. Inline
C++ adapters may throw; exported C entry points continue to contain exceptions.
Sessions and result owners are move-only, with non-throwing destruction. New
extensible C structs validate `struct_size` and `abi_version`; do not enlarge
an existing public struct in place. Capture native error text immediately
after a failed call, before another operation can overwrite its storage.

There is no universal virtual `BaseModel`, no second tensor class, and no
generic C++ pipeline DSL. Repeated task-specific code is preferable to a
template framework that obscures different ownership and operation contracts.
Use an existing C struct/default-options function instead of copying defaults.

The public Python namespace combines typed sessions/results with a small
convenience dispatcher. Task dispatch maps stable task IDs to bindings; it is
not a second model catalog. Common type declarations precede method definitions.
Reuse the parent package's already-selected CPU/CUDA extension. Do not import
both extensions to find AICore, which risks duplicate native type registration.

## 7. Assets: converge existing implementations

### Catalog and dependency resolution

Extend the existing catalog owner additively with a versioned, read-only view
of all task catalogs. Preserve current enums, entry layouts, and task APIs.
Do not parse private model files from Python or execute the catalog-dump test
binary from a wheel. The dump probe becomes a client of the aggregate API.

An aggregate descriptor needs task/model identity, role, source URL, cache
relative path, digest, optional known size, quantization/storage information,
and publication status. Reuse existing values; do not infer capabilities from
filenames. Multi-file configurations expose a preset and named components.
Shared tokenizers/projectors remain real dependencies even if legacy catalog
dump logic previously embedded or omitted them.

Task-owned resolution maps `(preset, operation, request)` to component roles.
Examples: OCR detect/recognize/layout/table, LightGlue extractor plus matcher,
LLM weights plus optional mmproj, VLX-Seek auxiliary detector/OCR, WeVisOne
optional mask decoder, QuerySplat TTO inputs, and image-to-3D pipelines.

SAM3D supplied masks bypass SAM preparation. Texture-disabled TRELLIS omits
texture weights while preserving positional empty slots in the existing ABI.
RMBG weights stay under `rmbg_models`, rather than being copied into another
pipeline's model directory. Resolution is linear in selected components and
dependency edges, with cycles rejected before any download.

### Shared mechanics and migration

Do not add a third independent downloader. Promote generic mechanisms into
CVCoreLib, where the current data-root owner already lives:

1. Extract the integrity-ledger and archive checks from CVPluginAPI; retain
   request identity, streamed hashes, and consumed-member verification.
2. Adapt the existing libcurl transport below CloudViewer. Its current include
   of `cloudViewer/data/Dataset.h` must disappear; resolved descriptors come
   from callers. Use the already-resolved `3rdparty_curl` and minizip/zlib
   dependencies, with no new networking package.
3. Preserve the downloader's retry, timeout, `.part`, Range, cancellation, and
   destination-lock behavior in the shared implementation. This combines
   existing policies and transport; it is not a mechanical file move.
4. Make ecvModelDownloader/ecvAssetIntegrity/ecvTestDataRepository Qt adapters
   delegate to that owner. Keep signals, translations, and GUI-thread delivery
   there. Remove superseded mechanics in the same migration.
5. Delegate CloudViewer Download/Extract through the lower owner while retaining
   its public Dataset behavior and legacy MD5 descriptors.
6. Move shared dataset descriptors once; GUI enum values and existing physical
   folders remain stable. AICore passes model descriptors down, never upward.
7. Make validation shared-asset preparation use this service after bootstrap;
   retain manifest orchestration and independent reference checks. Test-only
   reference downloads need not become public runtime SDK assets.

Both current transport implementations explicitly disable TLS verification in
places. Consolidation must use verified HTTPS and platform/explicit CA trust,
with a tested proxy path; copying those settings is not acceptable reuse.

The lower synchronous service must work in ordinary Python without creating a
QApplication, requiring Qt signals, or installing a global Qt event loop. It
may reuse non-event-driven QtCore facilities already used by CVCoreLib. Qt
adapters execute blocking work in their existing workers and marshal progress
to the GUI. Do not retain two HTTP state machines indefinitely.

### Cache behavior

Root precedence is explicit per-request `data_root`, existing
`CLOUDVIEWER_DATA_ROOT`, then `~/cloudViewer_data`. Explicit roots are passed
through descriptors/path resolution, never installed into process environment
variables by individual sessions. Keep `download/`, `extract/<task>_models/`,
existing sample folders, UTF-8 Windows paths, and compatible integrity ledgers.

A cache hit means the exact requested content identity has been verified;
existence alone is insufficient. Stream to a partial file, validate size/hash
and format where applicable, then atomically publish. Recheck after acquiring
a destination lock. Handle servers ignoring Range, reject mismatched partial
content, and publish extraction only after required members verify. Reject
archive paths escaping the destination, including links and Windows paths.

`offline=True` performs no network operation and reports missing/corrupt asset
IDs and paths. Valid offline caches work. Downloads have independent bounded
concurrency and do not hold inference device locks. Preparation returns an
asset receipt with identities, paths, cache/download status, and provenance.

Shared runtime samples reference the lower data catalog. Validation entries
for the same artifact resolve that identity instead of repeating URLs/digests.
Golden arrays and upstream-reference fixtures remain validation-owned. Runtime
imports never read the source-tree validation manifest or download all its data.
Model weights and sample archives remain external cached assets, not wheel
payloads.

## 8. Input, output, lifetime, and execution

### Array contracts

- Images accept uint8 HW/HWC NumPy storage with explicit GRAY/RGB/RGBA/BGR/BGRA
  meaning. Preserve supported row padding and crop strides.
- An image_view has a row stride, not arbitrary per-channel/pixel strides.
  Negative strides, channel-reversed views, transposes, and non-interleaved
  layouts require explicit packing or a clear error; never reinterpret them.
- Keep Python input owners alive while native work executes. Release the GIL
  only after validation and owner retention. Borrowed inputs must not be
  concurrently mutated by another Python thread during the call.
- Point clouds, feature matrices, camera arrays, masks, and prompt arrays use
  their exact task shapes/dtypes/coordinate conventions. Avoid automatic
  float64-to-float32 or host/device transfers hidden by force-casting.
- Path-based convenience decodes once at the I/O boundary using existing native
  decoding semantics; no temporary JPEG/PNG/JSON between inference stages.
- Native host buffers support host NumPy views. DLPack/CUDA array interface
  support requires a separate public native device-buffer ownership contract;
  it is not promised by this design.

### Results

Use existing result handles as array base owners/capsules only when that result
allocation is stable. Mark borrowed native outputs read-only. If the contract
is context scratch storage or callback-only, detach once before the next native
operation. In particular, LingBot frame buffers cannot safely escape its
callback without copying or a new independently owned native result contract.

A Python reference keeping a session alive cannot prevent the next inference
from overwriting scratch buffers. Verify array validity after session close,
next inference, stream advance, and garbage collection. Zero-copy is a
per-buffer property, not a blanket API claim.

Return task-specific arrays and structures: boxes, classes, masks, embeddings,
text regions, attributes, relations, cameras, depth, meshes, Gaussian attributes,
and token events. Coordinates, units, masks' frame of reference, quaternion/SH
conventions, and confidence semantics must match the owning task contract.
Do not relabel LingBot's legacy matrix field as trustworthy camera-to-world;
promote and validate the existing pose decoding where fusion requires it.

Each result snapshots truthful common timings and their validity mask; missing
stages become unavailable values rather than zero-duration claims. Download,
decode, Python conversion, and output-write timings are separate outer fields.

### Concurrency, cancellation, errors

One session admits one active mutable inference operation. Serialize close/run
correctly, and release the GIL while waiting for its native mutex as well as
during inference. Otherwise a waiting Python thread can prevent the completing
thread from reacquiring the GIL. The existing resolved-device queue and
BackendLease continue to coordinate different sessions. Audit which C entry
points already lock: never nest runtime DeviceTaskLock guards.

Default batch execution is sequential and lazy. Optional input decoding may
prefetch a bounded number of items; do not create an unbounded executor or
model cache. A true model batch operation is exposed only where implemented;
looping independent requests is not renamed tensor batching. Multi-view sets,
tracking sequences, and stateful streams are single semantic jobs, not shuffled
lists of unrelated frames.

Use existing caller-owned cancel tokens and cancel scopes. Context close is
idempotent and does not shut down the process runtime. Explicit runtime shutdown
retains its existing live-context semantics. Python callbacks reacquire the GIL,
copy exceptions into a safe error channel, request cancellation, and rethrow
after native unwind. No Python exception crosses C frames. If an operation lacks
interruptible cancellation, report that capability accurately; cancel the queue
wait or next step without pretending to preempt the kernel.

Map invalid requests, unsupported capabilities, asset failures, cancellation,
and inference failures to distinct exceptions. Preserve native errors plus
task/model/device/input identity. Batch defaults to fail-fast; an explicit
continue policy yields an error record per failed job, never an empty success.

Do not globally replace the shared runtime logger with one Python callback.
Prefer caller-scoped callbacks where supported and retain existing native
logging otherwise. Avoid callbacks under locks that Python might reenter.
Sessions are process-local and cannot be pickled; spawned workers create their
own sessions. Do not change multiprocessing policy globally.

## 9. Complete task and operation coverage

Every row below is required implementation scope, not a statement of completed
Python support. Bind substantive typed operations and options rather than every
legacy JSON/path alias. Source headers determine exact operation names.
`florence2` is the manifest task ID; its public header is `vision_language_capi.h`.

| Task ID | Native contract | Current consumer/reference | Required Python capabilities |
|---|---|---|---|
| `aliked` | `aliked_capi.h` | qLightGlue, qAnyLabeling | Keypoints, scores, descriptors; extractor variants |
| `anycalib` | `anycalib_capi.h` | Reconstruction calibration | Camera calibration/intrinsics and typed numerical output |
| `deeplsd` | `deeplsd_capi.h` | qDeepLSD, qAnyLabeling | Lines/segments and native extraction options |
| `depth` | `depth_capi.h` | qDA3, reconstruction, ecvImage | Single/multi-view depth, confidence where supplied, poses/intrinsics, nested metric models, reconstruction/export |
| `dfine` | `dfine_capi.h` | qAnyLabeling | Typed detections, source class mapping and model variants |
| `facedetect` | `facedetect_capi.h` | qFaceDetect, qFreeSplatter, qAnyLabeling | Detection, dense landmarks, analysis, embeddings, image verification/distance |
| `gaussian` | `gaussian_capi.h` | qFreeSplatter | Scene/object/face multi-view generation, camera and Gaussian outputs, refinement and PLY export |
| `gkd` | `gkd_capi.h` | qGKD, qAnyLabeling | Text, visual-support and multi-prompt keypoint requests |
| `lightglue` | `lightglue_capi.h` | qLightGlue, reconstruction | Matching and extractor/matcher component preparation; explicit feature inputs |
| `loma` | `loma_capi.h` | Reconstruction, qAnyLabeling | Detection, description, matching and triplet configurations |
| `openpcdet` | `openpcdet_capi.h` | qOpenPCDet | LiDAR arrays and calibrated scene inputs; KITTI/nuScenes, image-fusion heads, 3D boxes and labels |
| `rfdetr` | `rfdetr_capi.h` | qRFDetr, qAnyLabeling, qRelateAnything | Detection and instance masks, source image coordinates |
| `rmbg` | `rmbg_capi.h` | qRMBG, 3D pipelines | Alpha matting and RGBA composition; reusable dependency |
| `sam3` | `sam3_capi.h` | qSAM3, qSAM3D, qAnyLabeling | Image encoding, point/box/text/visual prompts, refinement, instance tracking/reset; supported SAM-family variants |
| `sam3d` | `sam3d_capi.h` | qSAM3D | Mask/prompt-conditioned generation, multi-object composition, Gaussian/mesh/PBR results and supported exports |
| `trellis` | `trellis_capi.h` | qTrellis, qSAM3D | Exact preset components, geometry generation, texture/bake operations and preview where supported |
| `yolo` | `yolo_capi.h` | qYOLO, qAnyLabeling, qGKD | Detection, segmentation, pose, OBB, classification, text classes/features, tracking recipe metadata; stateful association is exposed separately by `tracking_capi.h` |
| `multi_view_recon` | `multi_view_recon_capi.h` | qMultiViewRecon, qQuerySplat | Multi-image/frames reconstruction, depth/confidence, camera and geometric outputs; supported model families |
| `lingbot` | `lingbot_capi.h` | qLingbotMap | Ordered streaming, reset, sky masks, correct pose conversion and shared window stitching |
| `tracking` | `tracking_capi.h` | qYOLO, qAnyLabeling, wheel | Model-free stateful association, six tracker types, native sparse-flow/ORB/SIFT/ECC GMC, caller embeddings/recoveries, reset/cancel and owned results; CPU association can consume detector/ReID results from their supported backends |
| `reid` | `reid_capi.h` | qYOLO | Embeddings and selected tracking dependency; preserve embedding normalization |
| `ocr` | `ocr_capi.h` | qOCR, qAnyLabeling, qVLXSeek | Detection, recognition, orientation/layout and their supported combinations; reserved KIE must remain unsupported |
| `table` | `table_capi.h` | qOCR | Structure output and composed page/table/OCR result with cells and text |
| `tagging` | `tagging_capi.h` | qRAM, qAnyLabeling | RAM/RAM++ tags, thresholds, Tag2Text captions and typed v2 output |
| `relation` | `relation_capi.h` | qRelateAnything, qYOLO, qAnyLabeling | Text encoding, image/object relations and detector/segmenter compositions |
| `llm` | `llm_capi.h` | qAnyLabeling | Chat/VQA, optional image projector, stop sequences, streaming and cancellation |
| `instantmesh` | `instantmesh_capi.h` | qInstantMesh | Selected generation components, geometry, texture, GLB bake/export |
| `querysplat` | `querysplat_capi.h` | qQuerySplat | Multi-view 3DGS, cameras/depth, rendering, TTO, native exports |
| `vlx_seek` | `vlx_seek_capi.h` | qVLXSeek | Visual grounding/detection, prompt modes and selected auxiliary components |
| `wevisone` | `wevisone_capi.h` | qWeVisOne, qAnyLabeling | Detection/referring, point/count, OCR/grounding, segmentation/matting, visual prompts/freeform and native batch/mask decoder |
| `attribute` | `attribute_capi.h` | qAnyLabeling | Person/vehicle attributes and raw probabilities from explicit local F32 model paths; publication prerequisite below |
| `florence2` | `vision_language_capi.h` | qAnyLabeling | Enumerated caption, detection, region, grounding, segmentation and OCR requests with typed results |
| `grounding` | `grounding_capi.h` | qAnyLabeling | Grounding/counting detection, prompt segmentation, and published GroundingSAM compositions |

The Qt-free `MultiViewReconGeometry` algorithms live in CVCoreLib and serve both
the plugin and wheel; Pi4 display confidence does not duplicate the plugin's
geometry filter in Python. Lingbot results expose the native world-to-camera
matrix as `w2c` and its inverse as `cam2world`, with sky keep masks when supplied.
Result viewers embed the existing Python scene/material settings editor and
export only after an explicit action. Saved raw arrays and viewer settings can
be reopened without model preparation or inference. Renderer-specific trajectory
alpha and material appearance remain separate from numerical model acceptance.

Pi4 results also carry owned query-frame tracks, visibility, track confidence,
dynamic masks and 3D tracks. Raw confidence remains separate from the filtered
display confidence.

Plugin-only reusable algorithms must move to their task owners, not into
pybind or Python. Concrete migrations include YOLO's existing tracking
implementations and LingBot pose/window operations. Audit relation detector
composition, OCR/table composition, and 3D preparation similarly. Prefer an
existing typed pipeline operation where present. Only add an AICore pipeline
ABI for a missing reusable headless composition. Preserve existing parity tests
and algorithm semantics during relocation.

GUI DB insertion, camera controls, interactive annotation editing, and rendering
widgets are frontend features, not inference tasks to copy into the wheel.
Optional conversion to `cloudViewer.geometry` or `cloudViewer.t.geometry`
happens above AICore, with explicit copy/device semantics.

### Honest capability and publication reporting

The current model/device enum does not cover all 32 tasks. Extend its owning
runtime contract as needed; Python must not fill gaps with a platform whitelist.
Report unsupported/unknown capability explicitly and retain allocation errors.
The API exposes requested and resolved device IDs; explicit device requests
must not silently switch backend or quantization.

Attribute has no published GGUF download descriptor. Bind its local-model API,
but report `local_recipe` separately from `downloadable`. To satisfy complete
automatic preparation, publish validated model artifacts with stable URLs,
exact GGUF hashes/sizes, task-catalog rows, and manifest consumers. Do not reuse
the original ONNX SHA as a GGUF hash or invent a download URL. Any other local
recipe or unavailable model receives the same honest treatment.

## 10. Proposed public Python usage

All names below are proposed API sketches, not runnable current examples.
Task IDs and explicit model filenames are resolved against the native catalogs.
`default` is a task-owned preset, not the first file found in a local directory.

```python
from cloudViewer import aicore as ai

print(ai.tasks())
print(ai.models(task="yolo"))
print(ai.devices())

cache = ai.Cache(data_root="/data/cloudViewer_data", offline=False)
samples = ai.prepare_samples(task="yolo", cache=cache)

with ai.YoloSession.from_pretrained(
        model="default", device="auto", cache=cache) as session:
    for sample in samples:
        result = session.detect(sample.read_image())
        ai.write_result(result, "outputs/" + sample.id)
```

The session has a separate explicit local-path constructor, which does not
consult the network. Advanced callers pass typed options and per-operation
requests, masks, features, prompts, cameras, or multimodal scene inputs.

For one-call preparation, inference, and incremental output across all tasks:

```python
with ai.run_examples(
        tasks="all", models="default", device="auto",
        cache=cache, output_dir="outputs", errors="continue") as batch:
    for record in batch:
        print(record.task, record.model, record.status, record.output_paths)
```

This executes task-owned demo recipes with their proper input kinds. It must
not send one arbitrary image to all tasks. The iterator reports missing local
recipes, unsupported devices, missing assets, and errors per job. Consumption
of the iterator performs work. Exhaustion, explicit `close()`, or context-manager
exit cancels pending work and releases owned sessions. Breaking a retained
iterator does not implicitly close it; the context manager makes early exit
deterministic. A partial run is not an all-task success.

`models="all"` explicitly expands every registered runnable preset and model
variant, including shared dependency deduplication; it reports local-only rows
requiring supplied paths. It can require very large downloads and long runs.
Each variant must belong to a valid operation recipe; a component weight is
not falsely treated as a standalone end-to-end model. Default examples select
representative task-owned presets and never imply exhaustive validation.

For user batches, `run_batch(task=..., inputs=..., model=..., request=...)`
reuses one prepared session and yields typed results/error records lazily,
with the same explicit close/context-manager contract.
Each job carries the task's own input schema. Frame sequences preserve order
and stream identity; output directories avoid collisions for equal basenames.
Export uses native exporters where available, and arrays plus metadata for
remaining outputs. JSON is an artifact manifest, not inference transport.

Receipts record task/operation/model components and SHA-256, input identity,
request/options, requested/resolved backend, seed, runtime/build version,
timing validity, output files, and failure status. For stable reproducibility,
save effective preset/component identities rather than only `model="default"`.

## 11. Wheel and loader behavior

Use existing `python-package`/`pip-package`, build configuration generation,
platform bundlers, and `CopyGgmlBackends.cmake`. Copy the pure-Python aicore
package through the existing staging owner; verify its installed content.
When AICore is disabled, report its build availability explicitly; do not ship
an apparently working placeholder implementation or stale native libraries.

All shipped CPU/CUDA binding variants expose the same task API and use the
same packaged AICore runtime. A CPU-selected cloudViewer extension does not
imply an AICore CPU-only build: `BUILD_CUDA_MODULE` and AICore backend support
are independent. Capability selection belongs to AICore.

Bundle one consistent runtime closure per wheel: AICore, ggml core, llama/mtmd,
required private helpers, selected backend modules, and their required platform
libraries. The current helper libraries do not justify adding per-task facade
libraries. Dynamic modules need explicit inclusion even if ordinary dependency
scanners cannot discover them. Audit CPU/CUDA staging for duplicate runtimes
and verify all supported architectures/ISA variants still load.

Use existing loader-relative paths and persistent Windows DLL-directory
handles. No new ctypes-preload chain, machine-specific search path, import-time
download, eager model load, GPU warmup, or inference-triggered QApplication.
In a monolithic extension, importing cloudViewer can still load its existing
shared-library closure; avoiding eager backend initialization is not the same
as avoiding native library loading.

Do not delete dependencies merely because the new binding does not call them:
DB/reconstruction and existing tasks may require them. Quantify compressed
wheel bytes, installed unique files, runtime closure, and import/first-run
memory separately. Evaluate size-only reductions against a matched baseline.
No numerical size reduction or performance gain is claimed by this design.

## 12. Implementation sequence and acceptance

These phases sequence delivery; none removes tasks from the final scope.

| Phase | Concrete work | Exit evidence |
|---|---|---|
| 0. Freeze inventory | Enumerate current tasks, all public operations/catalog rows, plugin-only algorithms, and shared assets; preserve dirty work | Coverage ledger keyed by task/operation/model, publication status, backend and fixture |
| 1. Shared foundations | Promote asset mechanics/descriptors; aggregate catalog and dependency queries; preserve GUI/Data/validator clients | Cold/warm/offline caches, corrupt bytes, resume, cancellation, concurrent writers, UTF-8 roots and native Qt5/Qt6 gates pass |
| 2. Binding spine | Register submodule, common types, NumPy ownership and lifecycle; exercise simple detection and multi-view depth | Installed-wheel inference, stride and lifetime checks; no plugin/app edge; no new runtime owner |
| 3. All stateless tasks | Bind every remaining image/text/point/feature operation and exact model variant | Each inventory row has a Python consumer and correct typed output, including invalid-input/load cases |
| 4. Stateful/composed tasks | Promote missing tracker/stream/composition logic; bind interactive SAM, LingBot, generation, TTO and token streams | Ordered streaming, reset/cancel/close, conditional asset preparation and original native parity evidence |
| 5. One-call batches | Shared sample recipes, batch iterator, exports/receipts, exhaustive model selection | All-task cold run, warm offline rerun, error records, full model/operation coverage with no silent exclusions |
| 6. Release wheel | Native build and clean installation on the supported OS/Python/backend matrix | No source/build-tree access; complete native validation plus Python boundary evidence; matched baseline for performance claims |

Tests are added only for uncovered high-risk boundaries. Reuse native probes,
existing algorithm tests, numerical references, and the root `tests` owner.
Do not introduce a parallel Python numerical-validation policy.

Required evidence includes:

- Dependency checks: AICore public-header self-containment and forbidden direct/
  transitive target edges, exported interfaces, wheel archive contents, native
  dependency closure, and no plugin binaries needed in a clean environment.
- Catalog coverage: every published model/component participates in a valid
  Python operation recipe; all manifest task IDs have registered typed support.
  Local-only recipes remain visible and cannot be counted as downloaded.
- Buffers: padded/cropped rows, BGR/RGBA/GRAY, unsupported negative/channel
  strides, shape/type errors, repeated calls, session destruction, callback
  lifetimes, and exception/cancellation paths.
- Native lifecycle: two forwards, context recreation, close during queued/run
  work, independent contexts, callback exceptions, and continued process use.
- Cache preparation: separate isolated cold root, verified warm root with
  network disabled, corruption recovery, partial downloads, shared dependencies,
  required archive members, and explicit root independence.
- Numerical correctness: feed matching model/input/request identities through
  Python and native probes; retain existing upstream/golden absolute gates.
  Native/Python agreement alone proves the binding boundary, not model truth.
- Backend validity: CPU and every supported CUDA/Vulkan/Metal configuration
  admitted by each selected model/operation; unsupported combinations have
  explicit evidence rather than blanket fallback. Never enable Vulkan on macOS.
- Native Qt migration gates: both Qt majors, affected targets and focused tests,
  real GL context for relevant GUI checks, and no weakened assertions.
- Installed-wheel examples run with the checkout/build tree inaccessible and
  no DISPLAY or application process; test imports, discovery, preparation,
  representative inference, batch export, and failure propagation.

Use the existing runner for every affected backend, then its full release
profile with a matched baseline for release/complete-regression claims:

```bash
python3 benchmarks/aicore/gates/validate_all.py \
  --build <candidate-build> --backend <backend> \
  --output <candidate-build>/Testing/aicore-python-native.json

python3 benchmarks/aicore/gates/validate_all.py \
  --profile release --full --build <candidate-build> \
  --baseline-build <before-build> --backend <backend> \
  --output <candidate-build>/Testing/aicore-python-release.json
```

These commands are future implementation acceptance, not checks run during
this documentation-only investigation. Add installed-Python boundary probes
to the existing test/manifest orchestration as appropriate; retain one source
of thresholds, fixtures, tier expansion and report verdicts.

## 13. Remaining prerequisites and limits

The task catalog aggregation, asset-service migration, complete model-device
coverage, plugin-only algorithm promotion, and publication of local-only models
are actual implementation work. A pybind registration function cannot replace
them. No subset of detection/depth examples closes the all-task requirement.

This investigation performed source/catalog/manifest inspection, official-source
research, and read-only binary dependency/size inspection. It did not build a
new wheel, run inference, perform cross-platform acceptance, or measure a
performance/size improvement. The existing dirty worktree and its acceptance
status remain independent of this proposed design.
