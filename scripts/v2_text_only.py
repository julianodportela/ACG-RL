"""Convert a multimodal Qwen3.5 checkpoint into a plain text-only causal-LM checkpoint.

Keeps the language model (renamed model.language_model.* -> model.*), drops the vision tower
and the multi-token-prediction head, and writes the text config with the text-only
architecture, so transformers and vLLM both load it as Qwen3_5ForCausalLM and LoRA module
names agree between the trainer and the sampler. Tokenizer files are copied unchanged.
"""

import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

TEXT_ARCH = {"qwen3_5": ("Qwen3_5ForCausalLM", "qwen3_5_text")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard-gb", type=float, default=4.0)
    args = p.parse_args()
    src = Path(
        snapshot_download(
            args.model,
            revision=args.revision,
            local_files_only=True,
            allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"],
        )
    )
    config = json.loads((src / "config.json").read_text())
    arch, model_type = TEXT_ARCH[config["model_type"]]
    text = dict(config["text_config"])
    text.update(architectures=[arch], model_type=model_type)
    text.setdefault("tie_word_embeddings", config.get("tie_word_embeddings", False))
    text["torch_dtype"] = text.get("torch_dtype", config.get("torch_dtype", "bfloat16"))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(text, indent=2) + "\n")
    for name in src.iterdir():
        if name.suffix in (".json", ".jinja", ".txt") and name.name not in (
            "config.json",
            "model.safetensors.index.json",
        ):
            shutil.copyfile(name, args.out / name.name)

    tensors, shards, weight_map, size = {}, [], {}, 0

    def flush():
        nonlocal tensors, size
        if tensors:
            shards.append(dict(tensors))
            tensors, size = {}, 0

    for path in sorted(src.glob("*.safetensors")):
        with safe_open(path, framework="pt") as handle:
            for key in handle.keys():
                if not key.startswith("model.language_model."):
                    if key.startswith("lm_head.") and not text["tie_word_embeddings"]:
                        new = key
                    else:
                        continue  # vision tower, MTP head (and a tied lm_head copy)
                else:
                    new = "model." + key[len("model.language_model.") :]
                tensor = handle.get_tensor(key)
                tensors[new] = tensor
                size += tensor.numel() * tensor.element_size()
                if size > args.shard_gb * 2**30:
                    flush()
    flush()
    for i, shard in enumerate(shards):
        name = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file(shard, str(args.out / name), metadata={"format": "pt"})
        weight_map.update({key: name for key in shard})
    total = sum(t.numel() * t.element_size() for s in shards for t in s.values())
    (args.out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2)
    )
    (args.out / "SOURCE.txt").write_text(f"{args.model}@{args.revision}\n")
    print(f"wrote {len(weight_map)} tensors ({total / 2**30:.2f} GiB) to {args.out}")


if __name__ == "__main__":
    main()
