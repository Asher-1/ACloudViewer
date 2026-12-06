"""Compare native OCR discovery/page normalization with pinned upstream methods.

Consumes fixtures emitted by test_ppocr_document. No remote service, inference
or GUI acceptance is inferred from this protocol comparison.
"""
import argparse
import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--upstream", type=Path, required=True)
parser.add_argument("--artifacts", type=Path, required=True)
parser.add_argument("--upstream-ref",
                    help="Read official source from this Git ref")
args = parser.parse_args()


def official_source(path):
    if args.upstream_ref:
        return subprocess.check_output([
            "git", "-C",
            str(args.upstream), "show",
            f"{args.upstream_ref}:{path.relative_to(args.upstream)}"
        ]).decode("utf-8")
    return path.read_text()


source = args.upstream / "anylabeling/views/labeling/ppocr/pipeline.py"
render = args.upstream / "anylabeling/views/labeling/ppocr/render.py"
fixture = args.artifacts / "remote-pipeline-contract.json"
data = json.loads(fixture.read_text())
methods = {
    "_is_ppocr_pipeline_model",
    "_model_display_name",
    "_collect_pipeline_models",
    "_select_pipeline_model",
    "_normalize_page_result",
    "_extract_prediction_page",
    "_normalize_block_data",
    "_normalize_points",
    "_sanitize_bbox",
    "_points_to_bbox",
}
source_text = official_source(source)
render_text = official_source(render)
tree = ast.parse(source_text)
cls = next(n for n in tree.body
           if isinstance(n, ast.ClassDef) and n.name == "PPOCRPipeline")
selected = [
    n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods
]
assert len(selected) == len(methods)
namespace = {
    "PPOCR_PIPELINE_CAPABILITY_KEY": "ppocr_pipeline",
    "PPOCRPipelineModel": lambda **kw: SimpleNamespace(**kw)
}
render_tree = ast.parse(render_text)
normalize = next(
    n for n in render_tree.body
    if isinstance(n, ast.FunctionDef) and n.name == "normalize_block_label")
namespace["re"] = re
exec(
    compile(
        ast.fix_missing_locations(
            ast.Module(body=[
                ast.ImportFrom(module="__future__",
                               names=[ast.alias(name="annotations")],
                               level=0), normalize
            ],
                       type_ignores=[])), str(render), "exec"), namespace)
# Execute the actual upstream implementations; unrelated imports/UI are omitted.
selected_cls = ast.ClassDef(name="Pipeline",
                            bases=[],
                            keywords=[],
                            body=selected,
                            decorator_list=[])
module = ast.Module(body=[
    ast.ImportFrom(module="__future__",
                   names=[ast.alias(name="annotations")],
                   level=0), selected_cls
],
                    type_ignores=[])
exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
pipeline = namespace["Pipeline"]()
pipeline.pipeline_model = "a-last"
pipeline._current_result_pipeline_model = lambda: "a-last"
pipeline.data_manager = SimpleNamespace(root_dir=Path("/fixture"))
models_data = json.loads(data["models_response"])["data"]
models = pipeline._collect_pipeline_models(models_data)
# The upstream discovery method stores document capability outside the model
# dataclass. Execute its actual set expression before comparing native metadata.
probe = next(n for n in cls.body
             if isinstance(n, ast.FunctionDef) and n.name == "probe_service")
document_models = next(n.value for n in ast.walk(probe)
                      if isinstance(n, ast.Assign) and
                      isinstance(n.value, ast.SetComp) and
                      any(isinstance(t, ast.Attribute) and
                          t.attr == "document_models" for t in n.targets))
document_ids = eval(compile(ast.Expression(document_models), str(source), "eval"),
                    dict(pipeline_models=models, models_data=models_data))
actual_models = [{
    "model_id": m.model_id,
    "display_name": m.display_name,
    "document_inference": m.model_id in document_ids
} for m in models]
assert actual_models == data["models"], (actual_models, data["models"])
page = pipeline._normalize_page_result(data["raw_result"],
                                       Path("/fixture/files/transparent.png"),
                                       100, 120)
blocks = page["prunedResult"]["parsing_res_list"]
page["markdown"]["text"] = "\n\n".join(
    b.get("block_content", "") for b in blocks if b.get("block_content"))
# The native transport also crops image-only blocks. Compare that map separately
# in its Qt test; normalization here precedes upstream _collect_block_image_paths.
actual = data["document"]["layoutParsingResults"][0]
actual["markdown"].pop("images", None)
assert page == actual, (page, actual)
assert pipeline._select_pipeline_model(models) == "a-last"
pipeline.pipeline_model = "missing"
assert pipeline._select_pipeline_model(models) == "z-first"
receipt = {
    "verdict":
        "PASS",
    "comparisons": [
        "ordered_capability_models", "preferred_model", "fallback_model",
        "page_and_block_normalization"
    ],
    "upstream_pipeline_sha256":
        hashlib.sha256(source_text.encode()).hexdigest(),
    "upstream_render_sha256":
        hashlib.sha256(render_text.encode()).hexdigest(),
    "native_fixture_sha256":
        hashlib.sha256(fixture.read_bytes()).hexdigest(),
}
pdf = args.artifacts / "cold.pdf"
if pdf.exists():
    import shutil
    from PyQt6.QtCore import QSize, QT_VERSION_STR, qVersion
    from PyQt6.QtGui import QGuiApplication, QImage
    from PyQt6.QtPdf import QPdfDocument

    application = QGuiApplication.instance() or QGuiApplication([])
    manager_path = args.upstream / "anylabeling/views/labeling/ppocr/data_manager.py"
    manager_source = official_source(manager_path)
    manager_class = next(
        n for n in ast.parse(manager_source).body
        if isinstance(n, ast.ClassDef) and n.name == "PPOCRDataManager")
    methods = [
        n for n in manager_class.body if isinstance(n, ast.FunctionDef) and
        n.name in {"get_pdf_pages_dir", "ensure_pdf_pages"}
    ]
    assert len(methods) == 2
    namespace = dict(Path=Path,
                     QSize=QSize,
                     QPdfDocument=QPdfDocument,
                     shutil=shutil,
                     PPOCR_PDF_DIR_PREFIX="__PDF_")
    module = ast.Module(body=[
        ast.ImportFrom(module="__future__",
                       names=[ast.alias(name="annotations")],
                       level=0),
        ast.ClassDef(name="Manager",
                     bases=[],
                     keywords=[],
                     body=methods,
                     decorator_list=[])
    ],
                        type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(manager_path), "exec"),
         namespace)
    manager = namespace["Manager"]()
    manager.files_dir = args.artifacts / "official-pdf"
    manager.files_dir.mkdir(exist_ok=True)
    pages = manager.ensure_pdf_pages(SimpleNamespace(filename=pdf.name,
                                                     source_path=pdf),
                                     force=True)
    comparisons = []
    assert len(pages) == 2
    for index, reference_path in enumerate(pages):
        candidate = QImage(str(args.artifacts / f"cold-page-{index+1}.png"))
        reference = QImage(str(reference_path))
        assert not candidate.isNull() and not reference.isNull()
        assert candidate.size() == reference.size()
        differences = sum(
            candidate.pixel(x, y) != reference.pixel(x, y)
            for y in range(reference.height())
            for x in range(reference.width()))
        comparisons.append(
            dict(page=index + 1,
                 width=reference.width(),
                 height=reference.height(),
                 different_pixels=differences))
        assert differences == 0, comparisons[-1]
    receipt["pdf"] = dict(reference_qt=qVersion(),
                          reference_compiled_qt=QT_VERSION_STR,
                          pages=comparisons,
                          upstream_source_sha256=hashlib.sha256(
                              manager_source.encode()).hexdigest(),
                          input_sha256=hashlib.sha256(
                              pdf.read_bytes()).hexdigest())
    receipt["comparisons"].append("cold_pdf_pages_exact_pixels")
if args.upstream_ref:
    receipt["upstream_sha"] = subprocess.check_output(
        ["git", "-C",
         str(args.upstream), "rev-parse", args.upstream_ref]).decode().strip()
(args.artifacts / "remote-pipeline-upstream-comparison.json"
).write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt))
