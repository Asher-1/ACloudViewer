#!/usr/bin/env python3
"""Convert the pinned Florence-2-large-ft checkpoint without executing model code.

The container retains source tensor names, the processor's task prompts and the
complete byte-level BPE vocabulary. In particular, tokenizer.json alone is not
the model vocabulary: Florence2Processor appends 1,024 special tokens in a fixed
order. Source files are verified before any output is created. Conversion uses
a temporary tensor spool, so resident conversion data is bounded by the largest
source tensor and its converted copy rather than by the whole model.
"""

import argparse
import ast
import json
from pathlib import Path
import sys

import gguf
import numpy as np
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from digest_utils import sha256_file as sha256

SOURCE_REPOSITORY = "microsoft/Florence-2-large-ft"
SOURCE_REVISION = "4a12a2b54b7016a48a22037fbd62da90cd566f2a"
SOURCE_DIGESTS = {
    "model.safetensors":
        "8b4e610c952eef90a836c56cda0f398a672a3a6ca7b4d96b0e09a86dee42e2c3",
    "config.json":
        "fa081841369aa9c6e42faf5c52368d673b561e2c5f8fa03d1256e7408cb4130e",
    "preprocessor_config.json":
        "2f5921bbc53c7cc04251e1027b45b1cec726276be6db23d1bb40641bfbe2cf29",
    "generation_config.json":
        "30e9865458ecc8ee931eeeb43f44f1d169c5ab95be39e0072142a7a6b8f31990",
    "tokenizer.json":
        "847bbeab6174d66a88898f729d52fa8d355fafe1bea101cf960dd404581df70e",
    "processing_florence2.py":
        "4bd7158536cbf1c7891fc8efd94437d79fd09f07f539c7398fab8a885d7d8bca",
}


def processor_tables(path):
    """Read literal prompt/answer tables; never import remote Python modules."""
    names = ("task_prompts_without_inputs", "task_prompts_with_input",
             "tasks_answer_post_processing_type")
    tables = {}
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if (isinstance(target, ast.Attribute) and
                    isinstance(target.value, ast.Name) and
                    target.value.id == "self" and target.attr in names):
                if target.attr in tables:
                    raise ValueError(
                        f"duplicate processor table: {target.attr}")
                tables[target.attr] = ast.literal_eval(node.value)
    if set(tables) != set(names):
        raise ValueError("the pinned processor is missing task tables")
    return tables


def vocabulary(tokenizer, expected_size):
    """Reproduce the pinned processor's add_special_tokens order exactly."""
    from tokenizers import AddedToken, Tokenizer

    tokenizer = Tokenizer.from_str(json.dumps(tokenizer))
    additional = (["<od>", "</od>", "<ocr>", "</ocr>"] +
                  [f"<loc_{index}>" for index in range(1000)] + [
                      "<cap>", "</cap>", "<ncap>", "</ncap>", "<dcap>",
                      "</dcap>", "<grounding>", "</grounding>", "<seg>",
                      "</seg>", "<sep>", "<region_cap>", "</region_cap>",
                      "<region_to_desciption>", "</region_to_desciption>",
                      "<proposal>", "</proposal>", "<poly>", "</poly>", "<and>"
                  ])
    tokenizer.add_special_tokens([
        AddedToken(token, normalized=False, special=True)
        for token in additional
    ])
    state = json.loads(tokenizer.to_str())
    tokens = [tokenizer.id_to_token(index) for index in range(expected_size)]
    if (tokenizer.get_vocab_size() != expected_size or
            any(token is None for token in tokens)):
        raise ValueError(
            "processor vocabulary does not match the language head")
    types = [int(gguf.TokenType.NORMAL)] * len(tokens)
    for token in state["added_tokens"]:
        if token["special"]:
            types[token["id"]] = int(gguf.TokenType.CONTROL)
    return state, tokens, types


def convert(source, output, quantization):
    for name, expected in SOURCE_DIGESTS.items():
        actual = sha256(source / name)
        if actual != expected:
            raise ValueError(f"source SHA-256 mismatch: {name}: {actual}")
    read_json = lambda name: json.loads(
        (source / name).read_text(encoding="utf-8"))
    config = read_json("config.json")
    processor = read_json("preprocessor_config.json")
    generation = read_json("generation_config.json")
    tokenizer, tokens, types = vocabulary(read_json("tokenizer.json"),
                                          config["text_config"]["vocab_size"])
    tables = processor_tables(source / "processing_florence2.py")
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(output), "florence2", use_temp_file=True)
    writer.add_name("Florence-2-large-ft")
    writer.add_string("florence2.source.repository", SOURCE_REPOSITORY)
    writer.add_string("florence2.source.revision", SOURCE_REVISION)
    writer.add_string("florence2.quantization", quantization)
    writer.add_array("florence2.source.files", [
        json.dumps({
            "name": name,
            "sha256": digest
        }, sort_keys=True) for name, digest in SOURCE_DIGESTS.items()
    ])
    for name, value in (("config", config), ("processor", processor),
                        ("generation", generation), ("tasks", tables),
                        ("tokenizer", tokenizer)):
        writer.add_string("florence2." + name,
                          json.dumps(value, ensure_ascii=False, sort_keys=True))
    # These keys allow reuse of the existing llama byte-level BPE tokenizer.
    # Native Florence inference reads its architecture/config independently.
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("gpt-2")
    writer.add_token_list(tokens)
    writer.add_token_types(types)
    writer.add_token_merges([
        merge if isinstance(merge, str) else " ".join(merge)
        for merge in tokenizer["model"]["merges"]
    ])
    writer.add_bos_token_id(0)
    writer.add_eos_token_id(2)
    writer.add_pad_token_id(1)
    writer.add_unk_token_id(3)
    writer.add_add_bos_token(True)
    writer.add_add_eos_token(True)
    dtype = np.float32 if quantization == "f32" else np.float16
    with safe_open(source / "model.safetensors", framework="np") as weights:
        names = list(weights.keys())
        for name in names:
            tensor = weights.get_tensor(name)
            if not np.issubdtype(tensor.dtype, np.floating):
                raise ValueError(f"unexpected source tensor type: {name}")
            if tensor.ndim > 4:
                raise ValueError(f"unsupported source tensor rank: {name}")
            writer.add_tensor(name, tensor.astype(dtype))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    result = {
        "path": str(output),
        "sha256": sha256(output),
        "size_bytes": output.stat().st_size,
        "tensor_count": len(names),
        "source_revision": SOURCE_REVISION,
        "quantization": quantization,
        "vocabulary_size": len(tokens)
    }
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--quantization", choices=("f32", "f16"), default="f16")
    args = parser.parse_args()
    convert(args.source, args.output, args.quantization)


if __name__ == "__main__":
    main()
