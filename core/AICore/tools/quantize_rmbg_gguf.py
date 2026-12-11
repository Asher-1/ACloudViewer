#!/usr/bin/env python3
"""Correct the published BiRefNet Q8 weights with compact Q4 residuals.

This is an offline GGUF transformation, separate from the BRIA ONNX source
converter. It retains all primary Q8 blocks and stores their error relative
to the authenticated F16 export. The RMBG loader reconstructs matrices once;
the original framework checkpoint remains the independent accuracy oracle.
"""

import argparse
import json
from pathlib import Path
import sys

import gguf
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from digest_utils import sha256_file

SOURCE_DIGESTS = {
    "q8": "a2f432614d91057614c59745d40a1770b1a84455f5f853174629b05fc7c8e079",
    "f16": "50aaf0c7570df97b3767909394d9a63c93effe9f01dc863b17fa69d5f76eb8e3",
}
FORMAT = "q8_0+q4_0-residual-v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q8", type=Path, required=True)
    parser.add_argument("--f16", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for kind in SOURCE_DIGESTS:
        if sha256_file(getattr(args, kind)) != SOURCE_DIGESTS[kind]:
            parser.error("input is not the pinned published " + kind +
                         " export")
    if args.output.exists():
        parser.error("output already exists; preserve previous artifacts")
    source = gguf.GGUFReader(str(args.q8))
    reference = {t.name: t for t in gguf.GGUFReader(str(args.f16)).tensors}
    if set(reference) != {t.name for t in source.tensors}:
        parser.error("source tensor inventories differ")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(args.output), "rmbg", use_temp_file=True)
    for key, field in source.fields.items():
        if key.startswith("GGUF.") or key in ("general.architecture",
                                              "rmbg.weight_format"):
            continue
        writer.add_key_value(key, field.contents(), field.types[0],
                             field.types[1] if len(field.types) > 1 else None)
    writer.add_string("rmbg.weight_format", FORMAT)
    # Do not use rmbg.source_sha256: that key identifies BRIA preprocessing.
    for kind, value in SOURCE_DIGESTS.items():
        writer.add_string("rmbg.quantization." + kind + "_sha256", value)
    corrected = []
    for tensor in source.tensors:
        writer.add_tensor(tensor.name,
                          tensor.data,
                          raw_dtype=tensor.tensor_type)
        if tensor.tensor_type != gguf.GGMLQuantizationType.Q8_0:
            continue
        base = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
        target = reference[tensor.name]
        if target.tensor_type != gguf.GGMLQuantizationType.F16:
            raise ValueError("residual reference must be F16: " + tensor.name)
        value = target.data.astype(np.float32)
        if value.shape != base.shape:
            raise ValueError("residual shape differs: " + tensor.name)
        residual = gguf.quants.quantize(value - base,
                                        gguf.GGMLQuantizationType.Q4_0)
        writer.add_tensor(tensor.name + ".residual",
                          residual,
                          raw_dtype=gguf.GGMLQuantizationType.Q4_0)
        corrected.append(tensor.name)
    if len(corrected) != 99:
        raise ValueError("published Q8 matrix inventory changed")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    receipt = dict(format=FORMAT,
                   source_sha256=SOURCE_DIGESTS,
                   model_sha256=sha256_file(args.output),
                   model_bytes=args.output.stat().st_size,
                   corrected_matrices=corrected,
                   release_qualified=False)
    args.output.with_suffix(".conversion.json").write_text(
        json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
