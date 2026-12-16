# qRMBG Model Card

## Model

| Field       | Value                                                                 |
|-------------|-----------------------------------------------------------------------|
| Architecture | BiRefNet-Swin-L (bilateral reference network, Swin-L encoder) |
| Task | Background removal (alpha matte) |
| Input | RGB image resized to 1024×1024 |
| Output | RGBA composite at the original image resolution |
| License | Release weights: MIT, [ZhengPeng7/BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet). BRIA source conversions: CC BY-NC 4.0; see each original model card. |
| Source | [RMBG-2.0-GGML](https://github.com/Asher-1/RMBG-2.0-GGML) → `trellis2-ggml` release |

## Files

The supported deployable variants published in the `trellis2-ggml` release are:

| Filename | Size (approx.) | Format | Notes |
|---|---:|---|---|
| `rmbg_q8_corrected.gguf` | 368,469,600 B | GGUF, Q8 + Q4 residual | Shared default; see correction details below |
| `rmbg_f32.gguf` | ~840 MB | GGUF | Full-precision diagnostic/reference weights |
| `rmbg_f16.gguf` | ~420 MB | GGUF | Half precision; optional |

The original, uncorrected upstream Q8 artifact is excluded: its pinned BiRefNet CPU comparison has
maximum alpha error 105 (limit 8), despite passing mean error and mask IoU.
It is not listed as a supported model.

## Weight attribution

The historical `rmbg_f16.gguf` and `rmbg_f32.gguf` release files were
previously described as RMBG-2.0. A tensor-by-tensor comparison against
`ZhengPeng7/BiRefNet` revision `e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4`
(checkpoint SHA-256 `9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154`)
found that all 699 mapped inference tensors in each file match the checkpoint
after conversion to the file's floating-point storage type, with zero maximum
absolute difference. The remaining 43 checkpoint entries are unmapped training
`num_batches_tracked` counters. The compared file SHA-256 values are:

| File | SHA-256 |
|---|---|
| `rmbg_f16.gguf` | `50aaf0c7570df97b3767909394d9a63c93effe9f01dc863b17fa69d5f76eb8e3` |
| `rmbg_f32.gguf` | `73fa93582743128e392b6e5b6be821e5b67361dcd5a5c0deca0ae4077e4c0ddd` |
| Original `rmbg_q8.gguf` | `a2f432614d91057614c59745d40a1770b1a84455f5f853174629b05fc7c8e079` |

For the original Q8 file, 600 mapped F16 tensors match exactly; the 99
quantized tensors differ by at most 0.0128936767578125 from the corresponding
checkpoint values after dequantization. These measurements establish the
comparison for these particular artifacts, not every similarly named file.
BRIA describes RMBG-2.0 as using the BiRefNet architecture, so architecture
alone cannot identify the checkpoint. The original conversion invocation and
a direct tensor comparison with BRIA's gated checkpoint were not available;
the cause of the historical label mismatch is therefore unconfirmed.

The additional source-conversion entries in the AICore catalog are:

| Filename | Source | License | Availability |
|---|---|---|---|
| `bria-rmbg-1.4-source-f32.gguf` | BRIA RMBG-1.4 | BRIA model-card terms | Local file; no download URL |
| `bria-rmbg-2.0-source-f32.gguf` | BRIA RMBG-2.0 | CC BY-NC 4.0 | Pinned Hugging Face revision |
| `bria-rmbg-2.0-source-dynamic-u8.gguf` | BRIA RMBG-2.0 | CC BY-NC 4.0 | Pinned Hugging Face revision |

## Download

Mirror hosted by ACloudViewer (`trellis2-ggml` release):

`https://github.com/Asher-1/cloudViewer_downloads/releases/download/trellis2-ggml/rmbg_<f32|f16>.gguf`

The corrected shared default is available as
[`rmbg_q8_corrected.gguf`](https://github.com/Asher-1/cloudViewer_downloads/releases/download/trellis2-ggml/rmbg_q8_corrected.gguf).
`rmbg_q8_0.gguf` / `rmbg_q4_K.gguf` are **not** published upstream.

The catalog also exposes source-accurate conversions for BRIA RMBG-1.4 and
BRIA RMBG-2.0. Those rows have separate CC BY-NC licensing; the local RMBG-1.4
conversion has no automatic download URL.

The model cache directory is `rmbg_models/` (see `aicore_rmbg_model_cache_dir`).

## Backends

- CUDA (custom `rmbg-deform-im2col` / `rmbg-conv2d` / `rmbg-swin` kernels)
- Vulkan (7 custom shaders)
- CPU / Metal (vanilla ggml operator fallback)

Device selection follows AICore's `auto` order (CUDA → Vulkan → CPU on
Linux/Windows, Metal → CPU on macOS) and can be overridden in the dialog.

## Corrected Q8 artifact

`rmbg_q8_corrected.gguf` is the shared default. It stores the
original 99 Q8_0 matrices with Q4_0 residuals relative to the authenticated F16
export. The other 600 F16 tensors are retained. The RMBG loader combines each
pair once before any CPU/GPU upload. The independent oracle continues to use
the original ZhengPeng7/BiRefNet checkpoint, without candidate weights or
relaxed thresholds. The filename prevents a cached, uncorrected Q8 file from
being mistaken for this artifact.

| Property | Value |
|---|---|
| Format | `q8_0+q4_0-residual-v1` (mixed precision, not plain Q8_0) |
| Bytes | 368,469,600 |
| SHA-256 | `5560f8e7d91fde4936be1b388b3f04ffc1a9394b0ecb3f841c02bb450f192bbe` |
| F16 bytes | 441,451,648 |
| Original Q8 bytes | 258,974,848 |
| Availability | Published in `trellis2-ggml` on 2026-12-10; GitHub digest matches the pinned SHA-256 |

Reproduce with Python, NumPy and the pinned ggml checkout's `gguf` package:

```bash
python core/AICore/tools/quantize_rmbg_gguf.py \
  --q8 /path/to/original/rmbg_q8.gguf \
  --f16 /path/to/rmbg_f16.gguf \
  --output /path/to/new/rmbg_q8_corrected.gguf
```

The converter rejects source digest/inventory changes and existing outputs;
its JSON receipt records both source hashes and the resulting artifact hash.

Independent checkpoint checks use revision
`e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4`, maximum alpha error <= 8,
mean alpha error <= 0.25, mask IoU >= 0.995, unchanged borrowed input and two
identical outputs. Optimized-profile maximum alpha errors are:

| Input | CPU | CUDA | Vulkan |
|---|---:|---:|---:|
| Original failing `bus.jpg` | 6 | 4 | 6 |
| Default `2007_007524.jpg` | 1 | 1 | 1 |
| `bulldog.png` | 1 | 1 | 1 |
| `plant.jpg` | 2 | 2 | 2 |

Strict-profile checks on the original failing image also pass on all three
backends. The installed CPU/Vulkan wheel passes the same optimized upstream
gate. These are focused numerical receipts, not complete platform or release
performance acceptance.

The publication receipt is under
`/tmp/opencode/rmbg-q8-repair-20261210/publication-receipt.json`. The new asset
was added without replacing or removing any of the 15 existing assets. Release
qualification still requires native platform acceptance; local backend
receipts do not establish Windows or macOS acceptance.

The final focused acceptance run passes four selected RMBG scenarios with two
repeats on each of CPU, CUDA and Vulkan, including the unchanged independent
checkpoint gate. Both Qt5 and Qt6 pass nine affected loader/plugin tests with
three repetitions. The installed CPU/Vulkan wheel passes four model tests per
backend and the independent checkpoint gate. The final outer `paseo-heavy`
runner exits 0; earlier failed or interrupted attempts remain preserved and
are not relabeled as passing. The aggregate receipt is
`/tmp/opencode/rmbg-q8-repair-20261210/completion-receipt.json`. These runs use
the verified local candidate cache.

After publication, the installed wheel's default RMBG example passed with a
previously absent data root, without model, input or device overrides. The
shared downloader fetched this release asset and the pinned default sample;
the exact file size and SHA-256 matched. A second run preserved model, sample
and archive hashes and modification times. Neither run exported predictions.
The downloaded model passed the independent Vulkan checkpoint gate with
maximum alpha error 1 (limit 8), mean error 0.00135736 (limit 0.25), mask IoU
0.99998013 (minimum 0.995), unchanged input and two identical outputs. The
outer serial runner exited 0. Evidence is recorded in
`/tmp/opencode/rmbg-q8-repair-20261210/published-completion.json`; the initial
preflight failure from assuming a populated optional catalog size remains
preserved separately. This focused download/inference check does not include
GUI interaction, native Windows/macOS or controlled performance acceptance.
