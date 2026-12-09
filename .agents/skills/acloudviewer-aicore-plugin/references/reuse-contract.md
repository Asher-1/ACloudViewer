# AICore Reuse and Ownership Contract

## The Reuse Test

Before adding a helper, name the two consumers and the invariant they share.
Promote code only when the consumers have the same input ownership, error
semantics, lifecycle, and compatibility requirements. A wrapper with one
caller is not an abstraction requirement.

| Responsibility | Owner | Plugin may do |
|---|---|---|
| Device discovery, leases, queues, cancellation, shutdown | AICore runtime/common | Request a lease and release it through the public API |
| Device-combo UI projection (fill, id extraction, persisted restore) | `ecvAICoreDeviceUiHelper.h` (`ecvAICoreUi`) | Call the three helpers; never hardcode a device list or branch on platform macros |
| Image storage, stride, channel order | `aicore_image_view` and task adapter | Borrow caller-owned decoded storage |
| Graph, preprocess, postprocess, model session/cache | `src/tasks/<task>` | Pass options and consume typed results |
| Model URL, digest, cache folder, role | task catalog/cache API + digest header | Read exported catalog/cache entries |
| Download transport/integrity/data root | AICore catalog + shared plugin services | Use `ecvModelDownloader` / `ecvAssetIntegrity`; do not implement transport |
| UI, source selection, DB entities, rendering/export | Qt plugin | Adapt typed results to application objects |
| Accuracy/stability/performance | probe + validation manifest | Add rows and consume report evidence |
| Batch grammar/schema/manifest | `ecvAICoreBatchCommand.h` + native command | Supply task options and serialize typed results |
| Stable task identity | native keyword + JSON-RPC whitelist + Python AI registry | Keep identities synchronized; read options from binary HELP |

Do not create a plugin model source of truth, private downloader implementation,
cache root, device lock, backend registry, JSON/file inference transport, or
private validation runner. A thin Qt projection of public catalog rows and
orchestration of `ecvModelDownloader` are allowed. A device combo must come
from `ecvAICoreDeviceUiHelper.h` (the runtime registry projection); a hardcoded
`auto/cpu/cuda/vulkan` list is the static-knowledge defect this contract exists
to prevent. Do not put model mathematics
into `src/common/` merely because two task files look similar.

A sparse quantization lineup can be an upstream accuracy decision, not a
missing integration: upstream may retire tiers that fail its numeric gates or
save no size (multi-view-recon pi4/vggt-1b stop at q8_0 because their non-Linear
parameters stay F32 in every tier, so q6_K/q5_K were measured, failed, and
retired upstream). Answer "why only these checkpoints" from the owning catalog
plus the upstream measurement record, surface the rationale in the UI (combo
tooltip) and plugin docs, and never widen the list by adding an ungated file
to the catalog.

## Static Boundary Check

Run this for every AICore-dependent plugin touched by a change:

```bash
python3 core/AICore/tests/check_plugin_aicore_boundaries.py \
  --root . --strict
```

The check rejects private ggml/task headers, environment-controlled production
behavior, developer absolute paths, direct digest-table use, private Qt network
transport, and hard-coded model-release URLs. Catalog adapters that only copy
public AICore rows and shared integrity/download helpers are permitted. The
repository-wide strict form must pass before merge.

## C ABI and Data Flow

Public headers under `core/AICore/include/aicore/` expose opaque contexts,
explicit options, typed result accessors, release functions, `last_error`,
readiness, and common timing. Do not expose Qt, STL, OpenCV, exceptions, or
ggml types. Extensible structs validate `struct_size` and `abi_version`.

The hot path is:

```text
caller-owned decoded image -> borrowed image_view -> task session
  -> typed result -> plugin rendering/export
```

Use actual `bytesPerLine()` and channel format. JSON, encoded images, paths,
and temporary files are compatibility/export boundaries only. A context owns
its session/cache state; the plugin worker owns the context thread and carries
source identity plus generation through every result.

## Review Signals

- One public task contract is reused instead of a product-name task clone.
- One owner exists for every model, cache, device, timing, and error fact.
- Still and live paths share image/result ownership rules.
- Cancellation, stale-generation suppression, and teardown are tested.
- A typed result reaches render, metadata, and export consumers without a
  placeholder label or a second semantic mapping.
- Agent automation reuses the native command; JSON-RPC, Click, and MCP do not
  implement model loading, preprocessing, or task option defaults.
