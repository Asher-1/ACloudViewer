#!/usr/bin/env python3
"""Prepare the existing CTest fixture set through the shared asset service.

Only fixture selection belongs here. The native catalogs supply identities;
the validation runner and AICore own verification, transfer and extraction.
This runs only when an asset-dependent CTest explicitly requests preparation.
"""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(
    0, str(Path(__file__).resolve().parents[3] / "benchmarks/aicore/gates"))
import validate_all as validation

MODEL_PATHS = {
    "da3_models/depth-anything-base-q4_k.gguf",
    "freesplatter_models/freesplatter-scene-q8_0.gguf",
    "lightglue_models/aliked-n16rot-q8_0.gguf",
    "lightglue_models/aliked-lightglue-q8_0.gguf",
    "deeplsd_models/deeplsd_md-q8_0.gguf",
    "gkd_models/gkd_fullset-q4_K.gguf",
    "facedetect_models/buffalo_l.gguf",
    "ocr_models/ppocr-rec-ch-f32.gguf",
    "ocr_models/ppocr-det-ch-f32.gguf",
    "ocr_models/pplcnet-layout-f32.gguf",
    "ocr_models/slanet-plus-table-f32.gguf",
}
SAMPLE_IDS = {
    "sacre-coeur-1", "sacre-coeur-2", "friends-faces",
    "objects-detection-samples", "ppocr-testdata"
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--catalog-binary", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    os.environ["AICORE_LIBRARY"] = str(args.build.resolve())
    output = validation.read_catalog_stdout(args)
    tasks = {
        json.loads(line)["task"]
        for line in output.splitlines()
        if line.strip()
    }
    models = [
        asset for asset in validation.parse_catalog_output(output, tasks)
        if str(asset.relative_path) in MODEL_PATHS
    ]
    missing = MODEL_PATHS - {str(asset.relative_path) for asset in models}
    if missing:
        raise ValueError("CTest models missing from native catalog: " +
                         ", ".join(sorted(missing)))
    catalog = json.loads((Path(__file__).resolve().parents[1] /
                          "data/sample_assets.json").read_text())
    rows = [
        row for row in catalog["assets"] if row["id"] in SAMPLE_IDS or
        Path(row["relative_path"]).parent.as_posix() == "ocr_fixtures"
    ]
    missing = SAMPLE_IDS - {row["id"] for row in rows}
    if missing:
        raise ValueError("CTest samples missing from native catalog: " +
                         ", ".join(sorted(missing)))
    samples = validation.parse_input_assets(
        {
            "scenarios": [],
            "input_assets": rows
        }, {task for row in rows for task in row["tasks"]})
    options = dict(offline=args.offline, timeout=300, retries=3, jobs=1)
    _, failures = validation.ensure_model_assets(models, args.assets, **options)
    _, input_failures = validation.ensure_input_assets(samples, args.assets,
                                                       **options)
    for failure in failures + input_failures:
        print(failure, file=sys.stderr)
    return int(bool(failures or input_failures))


if __name__ == "__main__":
    sys.exit(main())
