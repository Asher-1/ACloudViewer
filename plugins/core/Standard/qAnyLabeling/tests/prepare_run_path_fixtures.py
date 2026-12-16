"""Stage independent reference fixtures for the source-model CTest entries.

This copies test inputs and expected annotations only. It never runs a model
or derives expected results from the native implementation under test.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

MODES = ("sam-med2d", "edge-sam", "efficientvit-sam-l0", "efficientvit-sam-l1",
         "dwpose", "rtmdet-pose", "clrnet", "internimage", "edge-sam-clip",
         "geco", "upn")


def resolve_file(value, source):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = source.parent / path
    path = path.resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Fixture input is not a file: {path}")
    return path


def stage_fixture(mode, source, output):
    fixture = json.loads(source.read_text(encoding="utf-8"))
    directory = output / ("qanylabeling_" + mode)
    directory.mkdir(parents=True, exist_ok=True)
    inputs = []

    def copy_input(value):
        path = resolve_file(value, source)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        target = directory / (digest[:16] + "-" + path.name)
        shutil.copyfile(path, target)
        inputs.append(dict(path=str(path), sha256=digest, staged=str(target)))
        return str(target)

    if mode == "geco":
        fixture["image"] = copy_input(fixture["image"])
        if not fixture.get("prompts") or "boxes" not in fixture:
            raise ValueError(
                "GeCo needs independent exemplar prompts and boxes")
        fixture["capture"] = str(directory / "plugin-capture.png")
    else:
        cases = fixture["cases"]
        if not cases:
            raise ValueError("Reference fixture has no cases")
        image_key = ("image" if mode in MODES[:4] or mode == "edge-sam-clip"
                     else "image_path")
        for case in cases:
            case[image_key] = copy_input(case[image_key])
        fixture["capture_dir"] = str(directory)
    if "weights" in fixture:
        fixture["weights"] = {
            name: str(resolve_file(value, source))
            for name, value in fixture["weights"].items()
        }
    if mode in ("edge-sam-clip", "upn"):
        import yaml
        recipe_key = "clip_recipe" if mode == "edge-sam-clip" else "recipe"
        recipe_path = resolve_file(fixture[recipe_key], source)
        recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
        model_keys = (("model_path", "img_model_path", "txt_model_path")
                      if mode == "edge-sam-clip" else ("model_path",))
        for key in model_keys:
            recipe[key] = str(resolve_file(recipe[key], recipe_path))
        target = directory / ("edge_sam_with_chinese_clip.yaml"
                              if mode == "edge-sam-clip" else "upn.yaml")
        target.write_text(yaml.safe_dump(recipe, allow_unicode=True),
                          encoding="utf-8")
        fixture[recipe_key] = str(target)
        inputs.append(
            dict(path=str(recipe_path),
                 sha256=hashlib.sha256(recipe_path.read_bytes()).hexdigest(),
                 staged=str(target)))
    target = output / ("qanylabeling_" + mode + ".json")
    target.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")
    return dict(mode=mode,
                reference=str(source),
                reference_sha256=hashlib.sha256(
                    source.read_bytes()).hexdigest(),
                fixture=str(target),
                fixture_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                inputs=inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",
                        type=Path,
                        required=True,
                        help="The configured build's Testing directory")
    parser.add_argument("--fixture",
                        action="append",
                        required=True,
                        metavar="MODE=JSON",
                        help="Independent plugin reference fixture")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    prepared = []
    seen = set()
    for item in args.fixture:
        mode, separator, value = item.partition("=")
        if not separator or mode not in MODES or mode in seen or not value:
            parser.error("--fixture requires a unique mode from: " +
                         ", ".join(MODES))
        seen.add(mode)
        source = Path(value).expanduser().resolve(strict=True)
        prepared.append(stage_fixture(mode, source, output))
    receipt = dict(
        scope="Fixture staging only; model inference remains untested",
        fixtures=prepared)
    (output / "qanylabeling_fixture_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
