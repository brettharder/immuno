"""Fine-tune on the built examples with the loss on answer tokens only.

Usage:  python -m imm.train --config configs/train_smoke.yaml     (tiny model, CPU, minutes)
        python -m imm.train --config configs/train_pilot.yaml     (Qwen3.5 4B with LoRA, needs a GPU)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from .modeling import SparseHead, encode, load, read_jsonl, render_chatml

SUPPORT = {"H", "I", "J"}


def curriculum_order(examples: list[dict], rng: random.Random, warm_frac: float, support_share: float) -> list[int]:
    """Warm-up: the first `warm_frac` of the epoch draws `support_share` of its examples from families H, I, J."""
    support = [i for i, e in enumerate(examples) if e["family"] in SUPPORT]
    other = [i for i, e in enumerate(examples) if e["family"] not in SUPPORT]
    rng.shuffle(support); rng.shuffle(other)
    order, n_warm = [], int(len(examples) * warm_frac)
    while len(order) < n_warm and (support or other):
        pool = support if (support and (rng.random() < support_share or not other)) else other
        order.append(pool.pop())
    rest = support + other
    rng.shuffle(rest)
    return order + rest


def batches(order: list[int], lengths: list[int], batch_size: int, window: int = 32) -> list[list[int]]:
    """Batches of similar length, formed inside windows so the curriculum order is kept."""
    out = []
    for w in range(0, len(order), batch_size * window):
        chunk = sorted(order[w: w + batch_size * window], key=lambda i: lengths[i])
        groups = [chunk[i: i + batch_size] for i in range(0, len(chunk), batch_size)]
        random.Random(w).shuffle(groups)
        out += groups
    return out


def collate(items: list[dict], pad_id: int, device) -> dict:
    n = max(len(x["input_ids"]) for x in items)
    ids = torch.full((len(items), n), pad_id, dtype=torch.long)
    w = torch.zeros((len(items), n))
    mask = torch.zeros((len(items), n), dtype=torch.long)
    for i, x in enumerate(items):
        k = len(x["input_ids"])
        ids[i, :k] = torch.tensor(x["input_ids"]); w[i, :k] = torch.tensor(x["weights"]); mask[i, :k] = 1
    return dict(input_ids=ids.to(device), weights=w.to(device), attention_mask=mask.to(device))


def weighted_loss(net: SparseHead, batch: dict) -> torch.Tensor:
    """Next-token cross-entropy, weighted per target token (1 on answers, the context weight elsewhere).

    Logits are computed only for target positions with non-zero weight.
    """
    ids, w = batch["input_ids"], batch["weights"][:, 1:]
    hidden = net.hidden(ids, batch["attention_mask"])[:, :-1]
    sel = w > 0
    ce = F.cross_entropy(net(hidden[sel]).float(), ids[:, 1:][sel], reduction="none")
    return (ce * w[sel]).sum() / w[sel].sum().clamp(min=1.0)


@torch.no_grad()
def eval_loss(net: SparseHead, data: list[dict], pad_id: int, device, batch_size: int) -> float:
    model = net.model
    model.eval()
    tot, n = 0.0, 0
    order = sorted(range(len(data)), key=lambda i: len(data[i]["input_ids"]))
    for i in range(0, len(order), batch_size):
        b = collate([data[j] for j in order[i: i + batch_size]], pad_id, device)
        tot += weighted_loss(net, b).item(); n += 1
    model.train()
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    out = Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(cfg.get("seed", 0)); torch.manual_seed(cfg.get("seed", 0))
    train_ex = read_jsonl(Path(cfg["data_dir"]) / "train.jsonl", cfg.get("limit_train"))
    val_ex = read_jsonl(Path(cfg["data_dir"]) / "val.jsonl", cfg.get("limit_val", 300))
    texts = [render_chatml(e["messages"])[0] for e in train_ex] if cfg["model"]["name"] == "smoke" else None
    model, tok = load(cfg, texts)
    device = next(model.parameters()).device if cfg["model"]["name"] != "smoke" else torch.device("cpu")

    def prep(examples):
        keep, enc = [], []
        for e in examples:
            x = encode(tok, e["messages"], cfg["max_len"], cfg.get("context_lm_weight", 0.0))
            if x is not None:
                keep.append(e); enc.append(x)
        return keep, enc

    train_ex, train = prep(train_ex)
    _, val = prep(val_ex)
    lengths = [len(x["input_ids"]) for x in train]
    print(f"train examples {len(train)} | mean tokens {sum(lengths) / len(lengths):.0f} | max {max(lengths)} | val {len(val)}")

    net = SparseHead(model)
    params = [p for p in list(model.parameters()) + list(net.head.parameters()) if p.requires_grad]
    params = list({id(p): p for p in params}.values())          # the output layer is usually tied to the embedding
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))
    bs, accum = cfg["batch_size"], cfg.get("grad_accum", 1)
    steps_per_epoch = math.ceil(len(train) / bs / accum)
    total = cfg.get("max_steps") or steps_per_epoch * cfg.get("epochs", 1)
    warm = max(1, int(total * cfg.get("lr_warmup", 0.03)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    log = open(out / "train_log.jsonl", "w")
    step, t0, running = 0, time.time(), []
    model.train()
    done = False
    for epoch in range(cfg.get("epochs", 1)):
        order = curriculum_order(train_ex, rng, cfg["curriculum"]["warm_frac"] if epoch == 0 else 0.0,
                                 cfg["curriculum"]["support_share"])
        for n, idx in enumerate(batches(order, lengths, bs)):
            loss = weighted_loss(net, collate([train[i] for i in idx], tok.pad_token_id, device))
            (loss / accum).backward()
            running.append(loss.item())
            if (n + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(params, cfg.get("clip", 1.0))
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % cfg["log_every"] == 0 or step == total:
                    row = dict(step=step, loss=sum(running) / len(running), lr=sched.get_last_lr()[0],
                               seconds=round(time.time() - t0, 1))
                    if step % cfg["eval_every"] == 0 or step == total:
                        row["val_loss"] = eval_loss(net, val, tok.pad_token_id, device, bs)
                    running = []
                    log.write(json.dumps(row) + "\n"); log.flush()
                    print(row)
                if step >= total:
                    done = True
                    break
        if done:
            break
    net.restore()
    model.save_pretrained(out / "checkpoint")
    tok.save_pretrained(out / "checkpoint")
    print(f"saved {out / 'checkpoint'} after {step} steps, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
