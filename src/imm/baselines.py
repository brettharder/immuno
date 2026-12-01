"""Simple baselines, written in the same prediction format as the model scorer.

Each baseline sees only training turns (labels plus the metadata stored at build
time) and predicts a probability vector over the candidates of each test turn.
A baseline returns None for turns it does not apply to.

Usage:  python -m imm.baselines --config configs/dummy.yaml --split test
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml


def load_turns(path: Path) -> list[dict]:
    rows = []
    for line in open(path):
        ex = json.loads(line)
        for n, t in enumerate(ex["turns"]):
            rows.append(dict(t, id=ex["id"], turn=n, split=ex["split"], hcp=ex["anchor"]["hcp"],
                             patient=ex["anchor"]["patient"], view=ex["view"], flags=ex.get("flags", {}),
                             key=f"{t['task']}@{t['horizon']}" if t["horizon"] else t["task"],
                             chain=t["in_chain"]))
    return rows


def label_text(t: dict) -> str | None:
    if t["answer_type"] == "BIN":
        return t["answer"]
    if t["options"] and t["y_index"] is not None:
        return t["options"][t["y_index"]]
    return None


class Fit:
    """Counts from the training turns, with the negative keep rate undone so rates are at natural prevalence."""

    def __init__(self, train: list[dict]):
        self.overall = defaultdict(Counter)     # key -> label -> weight
        self.stratum = defaultdict(Counter)     # (key, stratum) -> label -> weight
        self.hcp = defaultdict(Counter)         # (key, hcp) -> label -> weight
        for t in train:
            lab = label_text(t)
            if lab is None:
                continue
            w = t["weight"]
            if t["answer_type"] == "BIN" and lab == "No":
                w /= max(t["keep_rate"], 1e-6)
            k = (t["key"], t["chain"])
            self.overall[k][lab] += w
            self.stratum[(k, t["stratum"])][lab] += w
            self.hcp[(k, t["hcp"])][lab] += w

    @staticmethod
    def dist(counter: Counter, cands: list, prior: list | None = None, strength: float = 0.0) -> list:
        raw = [counter.get(c, 0.0) for c in cands]
        if prior is not None:
            raw = [r + strength * p for r, p in zip(raw, prior)]
        else:
            raw = [r + 0.5 for r in raw]
        s = sum(raw)
        return [r / s for r in raw]


def texts(t: dict) -> list:
    return ["Yes", "No"] if t["answer_type"] == "BIN" else t["options"]


def b_prevalence(fit: Fit, t: dict):
    return fit.dist(fit.overall[(t["key"], t["chain"])], texts(t))


def b_stratum(fit: Fit, t: dict):
    k = (t["key"], t["chain"])
    return fit.dist(fit.stratum[(k, t["stratum"])], texts(t), prior=b_prevalence(fit, t), strength=20)


def b_hcp_shrunk(fit: Fit, t: dict):
    """The HCP's own rate on this task in training, shrunk toward the stratum rate."""
    if not t["hcp"]:
        return None
    k = (t["key"], t["chain"])
    return fit.dist(fit.hcp[(k, t["hcp"])], texts(t), prior=b_stratum(fit, t), strength=10)


def b_history(fit: Fit, t: dict):
    """Task-specific simple rules that use the as-of history stored at build time."""
    base, cands = t["base"], texts(t)
    prior = b_prevalence(fit, t)
    if "hcp_rate" in base:                       # B5, B6: the HCP's past share of that product or class
        p = min(max(0.7 * base["hcp_rate"] + 0.3 * prior[0], 0.01), 0.99)
        return [p, 1 - p]
    if "own_rate" in base:                       # D9, K4: the patient's own recent rate
        p = min(max(0.5 * base["own_rate"] + 0.5 * prior[0], 0.01), 0.99)
        return [p, 1 - p]
    if base.get("plan_paid") is not None and cands[:1] == ["PAID"]:      # C1: the plan's paid rate for the product
        p = min(max(base["plan_paid"], 0.05), 0.95)
        rest = [prior[1], prior[2]]
        return [p] + [(1 - p) * r / sum(rest) for r in rest]
    if "hcp_top" in base and base["hcp_top"]:    # B4, E3: the HCP's past distribution over products or classes
        return fit.dist(Counter(base["hcp_top"]), cands, prior=prior, strength=2)
    if "last_bucket" in base and base["last_bucket"] is not None:        # counts and shares: last period repeats
        i = min(base["last_bucket"], len(cands) - 1)
        return [0.5 * (j == i) + 0.5 * p for j, p in enumerate(prior)]
    if base.get("last_gap") is not None:         # D7: the patient's own last interval
        g = base["last_gap"]
        i = 0 if g <= 30 else 1 if g <= 60 else 2 if g <= 90 else 3 if g <= 180 else 4
        return [0.5 * (j == i) + 0.5 * p for j, p in enumerate(prior)]
    if "prior_argmax" in base:                   # G7: the HCP that led last quarter
        i = base["prior_argmax"]
        return [0.55 if j == i else 0.15 for j in range(len(cands))]
    return None


BASELINES = {"prevalence": b_prevalence, "stratum": b_stratum, "hcp_shrunk": b_hcp_shrunk, "history": b_history}


def most_common_answer(train: list[dict]) -> dict:
    """For free-form answers (MULTI, RANK, GEN) the only cheap baseline is the most frequent answer string."""
    out = defaultdict(Counter)
    for t in train:
        if t["candidates"] is None:
            out[(t["key"], t["chain"])][t["answer"]] += 1
    return {k: c.most_common(1)[0][0] for k, c in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dummy.yaml")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    out = Path(yaml.safe_load(Path(a.config).read_text())["out_dir"])
    train, test = load_turns(out / "train.jsonl"), load_turns(out / f"{a.split}.jsonl")
    fit = Fit(train)
    common = most_common_answer(train)
    (out / "preds").mkdir(exist_ok=True)
    for name, fn in BASELINES.items():
        n = 0
        with open(out / "preds" / f"{a.split}.{name}.jsonl", "w") as f:
            for t in test:
                if t["candidates"] is None:
                    if name != "prevalence":
                        continue
                    row = dict(text=common.get((t["key"], t["chain"]), ""))
                else:
                    probs = fn(fit, t)
                    if probs is None:
                        continue
                    row = dict(probs=probs)
                f.write(json.dumps(dict(id=t["id"], turn=t["turn"], **row)) + "\n")
                n += 1
        print(f"{name}: {n} predictions")


if __name__ == "__main__":
    main()
