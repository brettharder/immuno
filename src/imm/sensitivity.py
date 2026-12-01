"""HCP sensitivity: does the prediction change when the HCP changes?

`build` re-renders visit-anchored test examples with the [HCP] and [HCP_VISITS] blocks
of a random same-specialty HCP, leaving the patient and the labels untouched.
`compare` reports the rise in log loss between the true-HCP and shuffled-HCP predictions.
A model that ignores the HCP block scores about zero.

Usage:  python -m imm.sensitivity build   --config configs/dummy.yaml
        python -m imm.score --config <train config> --split test_shuffled --name <name>
        python -m imm.sensitivity compare --config configs/dummy.yaml --name <name>
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import yaml

from . import serialize as S
from .store import Store


def build(cfg: dict):
    out = Path(cfg["out_dir"])
    store = Store(cfg["data_dir"])
    rng = random.Random(cfg.get("seed", 0))
    by_spec = defaultdict(list)
    for h in sorted(store.in_scope):
        by_spec[store.hcp[h]["specialty"]].append(h)
    n = 0
    with open(out / "test_shuffled.jsonl", "w") as f:
        for line in open(out / "test.jsonl"):
            ex = json.loads(line)
            ca, a = ex["context_args"], ex["anchor"]
            if a["kind"] != "visit" or ca["custom"] or ca["view"] == "patient_only":
                continue
            pool = [h for h in by_spec[store.hcp[a["hcp"]]["specialty"]]
                    if h != a["hcp"] and len(store.hcp_window(h, a["day"])) >= cfg["cohort"]["min_hcp_visits_12m"]]
            if not pool:
                continue
            other = rng.choice(pool)
            view = S.View(name=ca["view"], lag=ca["lag"], k=ca["k"], seed=ca["seed"], show_state=ca["show_state"])
            text, _ = S.build_context(store, a["day"], view, hid=a["hcp"], pid=a["patient"], k=ca["k"],
                                      hcp_block_hid=other, **ca["ctx"])
            question = ex["messages"][1]["content"].rsplit("\n\n[QUESTION]", 1)[1]
            ex["messages"][1]["content"] = text + "\n\n[QUESTION]" + question
            ex["shuffled_hcp"] = other
            f.write(json.dumps(ex) + "\n")
            n += 1
    print(f"wrote {n} shuffled-HCP examples to {out / 'test_shuffled.jsonl'}")


def compare(cfg: dict, name: str):
    out = Path(cfg["out_dir"])
    gold = {}
    for line in open(out / "test_shuffled.jsonl"):
        ex = json.loads(line)
        for i, t in enumerate(ex["turns"]):
            if t["y_index"] is not None:
                gold[(ex["id"], i)] = (t["task"], t["y_index"])
    load = lambda split: {(r["id"], r["turn"]): r["probs"] for r in map(json.loads, open(out / "preds" / f"{split}.{name}.jsonl"))
                          if "probs" in r}
    true, shuf = load("test"), load("test_shuffled")
    agg = defaultdict(lambda: [0.0, 0.0, 0, 0.0])
    for key, (task, y) in gold.items():
        if key in true and key in shuf:
            a = agg[task]
            a[0] -= math.log(true[key][y] + 1e-6); a[1] -= math.log(shuf[key][y] + 1e-6); a[2] += 1
            a[3] += abs(true[key][y] - shuf[key][y])
    rows = []
    for task, (lt, ls, n, shift) in sorted(agg.items()):
        rows.append(dict(task=task, n=n, logloss_true_hcp=round(lt / n, 4), logloss_shuffled_hcp=round(ls / n, 4),
                         relative_rise=round((ls - lt) / max(lt, 1e-9), 4), mean_abs_prob_shift=round(shift / n, 4)))
    (out / f"sensitivity_{name}.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "compare"])
    ap.add_argument("--config", default="configs/dummy.yaml")
    ap.add_argument("--name", default="model")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    build(cfg) if a.cmd == "build" else compare(cfg, a.name)


if __name__ == "__main__":
    main()
