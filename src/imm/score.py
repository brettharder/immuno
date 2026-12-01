"""Score examples with a trained model: probabilities from the logits of the first answer token.

One forward pass per example scores every assistant turn (teacher-forced), so a
visit chain yields all its conditional probabilities at once. Answer types with
no single-token decision (MULTI, RANK, GEN) are generated greedily.

Usage:  python -m imm.score --config configs/train_smoke.yaml --split test --name smoke
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
import yaml

from .modeling import IM_END, SparseHead, encode, first_token_ids, load, read_jsonl, render_chatml


def prior_correct(p_yes: float, keep_rate: float) -> float:
    """Undo negative downsampling: logit(p_true) = logit(p_model) + ln r."""
    if keep_rate >= 1.0:
        return p_yes
    p = min(max(p_yes, 1e-6), 1 - 1e-6)
    z = math.log(p / (1 - p)) + math.log(keep_rate)
    return 1 / (1 + math.exp(-z))


@torch.no_grad()
def generate(net: SparseHead, tok, messages: list[dict], max_new: int, max_len: int, device) -> str:
    text, _ = render_chatml(messages[:-1])
    ids = tok(text + "<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
    if len(ids) + max_new > max_len:
        return ""
    end = tok.convert_tokens_to_ids(IM_END)
    x = torch.tensor([ids], device=device)
    out = []
    for _ in range(max_new):
        nxt = int(net(net.hidden(x)[0, -1]).argmax())
        if nxt == end:
            break
        out.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]], device=device)], dim=1)
    return tok.decode(out).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--name", default="model")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-generate", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    data_dir = Path(cfg["data_dir"])
    model, tok = load(cfg, checkpoint=str(Path(cfg["out_dir"]) / "checkpoint"))
    model.eval()
    net = SparseHead(model)
    device = next(model.parameters()).device
    keep = {k: v["keep_rate"] for k, v in json.loads((data_dir / "build_report.json").read_text())["alloc"].items()}
    examples = read_jsonl(data_dir / f"{a.split}.jsonl")
    if a.limit and a.limit < len(examples):
        examples = random.Random(0).sample(examples, a.limit)      # the file is grouped by task, so sample at random
    (data_dir / "preds").mkdir(exist_ok=True)
    n = skipped = 0
    with open(data_dir / "preds" / f"{a.split}.{a.name}.jsonl", "w") as f:
        for ex in examples:
            enc = encode(tok, ex["messages"], cfg["max_len"])
            if enc is None:
                skipped += 1
                continue
            with torch.no_grad():
                hidden = net.hidden(torch.tensor([enc["input_ids"]], device=device))[0]
            for i, turn in enumerate(ex["turns"]):
                row = dict(id=ex["id"], turn=i)
                if turn["candidates"]:
                    cand = first_token_ids(tok, turn["candidates"])
                    with torch.no_grad():
                        logits = net(hidden[enc["answer_starts"][i] - 1]).float()
                    probs = torch.softmax(logits[cand], dim=-1).tolist()
                    if turn["answer_type"] == "BIN":
                        key = f"{turn['task']}@{turn['horizon']}" if turn["horizon"] else turn["task"]
                        p = prior_correct(probs[0], keep.get(key, 1.0))
                        row["raw_p_yes"], probs = probs[0], [p, 1 - p]
                    row["probs"] = probs
                elif not a.no_generate and i == len(ex["turns"]) - 1:
                    row["text"] = generate(net, tok, ex["messages"], cfg.get("max_new_tokens", 96), cfg["max_len"], device)
                else:
                    continue
                f.write(json.dumps(row) + "\n")
                n += 1
    print(f"{a.name}: {n} turn predictions from {len(examples) - skipped} examples ({skipped} over max_len skipped)")


if __name__ == "__main__":
    main()
