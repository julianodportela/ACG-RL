"""Prompt features from the frozen base model: last-prompt-token hidden states at two depths.

One forward pass over prompts only (no generation). Output: <out>.npy float16 [N, 2, H] in
the row order of the data file, plus <out>.json with ids and layer indices.
"""

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--revision")
    p.add_argument("--data", type=Path, nargs="+", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--thinking", type=int, default=0)
    p.add_argument("--batch-tokens", type=int, default=16000)
    args = p.parse_args()
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from acg_rl.real.data import load, pool_name, render

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16)
    model.to("cuda").eval()
    n_layers = model.config.num_hidden_layers
    layers = [n_layers // 2, (3 * n_layers) // 4]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for path in args.data:
        out = args.out_dir / f"{pool_name(path)}.npy"
        if out.exists():
            continue
        rows = load(path)
        prompts = [render(r, tok, args.thinking) for r in rows]
        ids = [tok(pr, add_special_tokens=False)["input_ids"] for pr in prompts]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        feats = np.zeros((len(rows), len(layers), model.config.hidden_size), dtype=np.float16)
        i = 0
        with torch.no_grad():
            while i < len(order):
                width = len(ids[order[i]])
                j = i
                while j < len(order) and (j - i + 1) * len(ids[order[j]]) <= args.batch_tokens:
                    j += 1
                j = max(j, i + 1)
                batch = order[i:j]
                width = max(len(ids[k]) for k in batch)
                pad = tok.pad_token_id if tok.pad_token_id is not None else 0
                x = torch.full((len(batch), width), pad, dtype=torch.long)
                mask = torch.zeros((len(batch), width), dtype=torch.long)
                for r, k in enumerate(batch):
                    x[r, width - len(ids[k]) :] = torch.tensor(ids[k])
                    mask[r, width - len(ids[k]) :] = 1
                hs = model.model(input_ids=x.cuda(), attention_mask=mask.cuda(), output_hidden_states=True).hidden_states
                for li, layer in enumerate(layers):
                    feats[batch, li] = hs[layer][:, -1].float().cpu().numpy().astype(np.float16)
                i = j
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, feats)
        tmp.rename(out)
        out.with_suffix(".json").write_text(json.dumps(dict(
            ids=[r["id"] for r in rows], layers=layers, model=args.model, revision=args.revision,
            thinking=args.thinking, prompt_tokens=[len(x) for x in ids])))
        print(f"features {out} {feats.shape}", flush=True)


if __name__ == "__main__":
    main()
