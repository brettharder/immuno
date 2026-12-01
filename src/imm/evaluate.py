"""Score prediction files against a split and write one results row per task.

Every row carries the prevalence, the best simple baseline and a skill score, so
tasks with different base rates can be compared.

Usage:  python -m imm.evaluate --config configs/dummy.yaml --split test [--model smoke] [--ci]
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score

from .baselines import BASELINES, load_turns

EPS = 1e-6
ORDERED = ("ORD", "COUNT", "TIME")


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def binary_metrics(p: np.ndarray, y: np.ndarray) -> dict:
    out = dict(n=len(y), prevalence=float(y.mean()), brier=float(((p - y) ** 2).mean()),
               logloss=float(-(y * np.log(p + EPS) + (1 - y) * np.log(1 - p + EPS)).mean()), ece=ece(p, y))
    if 0 < y.sum() < len(y):
        out["auroc"] = float(roc_auc_score(y, p))
        out["auprc"] = float(average_precision_score(y, p))
        out["lift"] = out["auprc"] / out["prevalence"]
        top = np.argsort(-p)[: max(1, len(y) // 10)]
        out["precision_top_decile"] = float(y[top].mean())
    return out


def choice_metrics(P: list, y: list, ordered: bool) -> dict:
    top1 = [int(np.argmax(p) == yi) for p, yi in zip(P, y)]
    out = dict(n=len(y), top1=float(np.mean(top1)),
               logloss=float(np.mean([-math.log(p[yi] + EPS) for p, yi in zip(P, y)])))
    counts = np.bincount(y)
    out["majority_share"] = float(counts.max() / counts.sum())
    if not ordered and min(len(p) for p in P) >= 4:
        out["top3"] = float(np.mean([yi in np.argsort(-np.array(p))[:3] for p, yi in zip(P, y)]))
    if ordered:
        pred = [int(np.argmax(p)) for p in P]
        out["mae_bucket"] = float(np.mean([abs(a - b) for a, b in zip(pred, y)]))
        out["qwk"] = float(cohen_kappa_score(y, pred, weights="quadratic")) if len(set(y)) > 1 and len(set(pred)) > 1 else 0.0
    return out


def text_metrics(pred: list, gold: list, kind: str) -> dict:
    out = dict(n=len(gold), exact=float(np.mean([p.strip() == g.strip() for p, g in zip(pred, gold)])))
    if kind in ("MULTI", "RANK"):
        sets = lambda s: {x.strip() for x in s.split(",") if x.strip() and x.strip() != "None"}
        j = []
        for p, g in zip(pred, gold):
            a, b = sets(p), sets(g)
            j.append(1.0 if not a and not b else len(a & b) / max(len(a | b), 1))
        out["jaccard"] = float(np.mean(j))
    else:
        f = []
        for p, g in zip(pred, gold):
            a, b = p.split(), g.split()
            common = sum(min(a.count(w), b.count(w)) for w in set(a))
            pr, rc = common / max(len(a), 1), common / max(len(b), 1)
            f.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
        out["token_f1"] = float(np.mean(f))
    return out


def headline(kind: str, m: dict) -> tuple[str, float | None]:
    if kind == "BIN":
        return "auroc", m.get("auroc")
    if kind in ("MULTI", "RANK"):
        return "jaccard", m.get("jaccard")
    if kind == "GEN":
        return "token_f1", m.get("token_f1")
    return "top1", m.get("top1")


def score_rows(kind: str, rows: list) -> dict:
    if kind == "BIN":
        return binary_metrics(np.array([r["probs"][0] for r in rows]), np.array([1.0 if r["y_index"] == 0 else 0.0 for r in rows]))
    if rows[0].get("probs") is not None:
        return choice_metrics([r["probs"] for r in rows], [r["y_index"] for r in rows], kind in ORDERED)
    return text_metrics([r["text"] for r in rows], [r["answer"] for r in rows], kind)


def hcp_bootstrap(kind: str, rows: list, metric: str, b: int = 200, seed: int = 0) -> tuple | None:
    """Confidence interval that resamples HCPs, not rows, because visits within an HCP are correlated."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["hcp"] or r["id"]].append(r)
    keys, rng, vals = list(groups), np.random.default_rng(seed), []
    for _ in range(b):
        sample = [r for k in rng.choice(len(keys), len(keys)) for r in groups[keys[k]]]
        v = score_rows(kind, sample).get(metric)
        if v is not None:
            vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) > b // 2 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dummy.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", action="append", default=[], help="name of a model prediction file in preds/")
    ap.add_argument("--ci", action="store_true")
    a = ap.parse_args()
    out = Path(yaml.safe_load(Path(a.config).read_text())["out_dir"])
    turns = {(t["id"], t["turn"]): t for t in load_turns(out / f"{a.split}.jsonl")}
    names = list(BASELINES) + a.model
    preds = {}
    for name in names:
        path = out / "preds" / f"{a.split}.{name}.jsonl"
        if path.exists():
            preds[name] = {(r["id"], r["turn"]): r for r in map(json.loads, open(path))}
    groups = defaultdict(list)
    for key, t in turns.items():
        groups[(t["key"], t["chain"], t["answer_type"])].append(key)
    results = []
    for (task, chain, kind), keys in sorted(groups.items()):
        row = dict(task=task + (" (chain)" if chain else ""), answer=kind, n=len(keys))
        # when a model scored only part of the split, compare every predictor on the rows the model scored
        for name in a.model:
            scored = [k for k in keys if k in preds.get(name, {})]
            if len(scored) >= 20:
                keys = scored
                break
        row["n"] = len(keys)
        ys = [turns[k]["y_index"] for k in keys]
        if kind == "BIN":
            row["prevalence"] = round(float(np.mean([y == 0 for y in ys])), 4)
        best_name, best_val = None, None
        for name, table in preds.items():
            rows = [dict(turns[k], **table[k]) for k in keys if k in table]
            if len(rows) < max(10, 0.8 * len(keys)):
                continue
            m = score_rows(kind, rows)
            metric, val = headline(kind, m)
            row["metric"] = metric
            for kk, vv in m.items():
                if kk in (metric, "brier", "logloss", "ece", "precision_top_decile", "lift", "qwk", "mae_bucket", "exact"):
                    row[f"{name}.{kk}"] = round(vv, 4) if vv is not None else None
            if a.ci and name in a.model and val is not None:
                ci = hcp_bootstrap(kind, rows, metric)
                row[f"{name}.ci"] = f"{ci[0]:.3f}-{ci[1]:.3f}" if ci else None
            if name in BASELINES and val is not None and (best_val is None or val > best_val):
                best_name, best_val = name, val
        row["best_baseline"], row["best_baseline_value"] = best_name, None if best_val is None else round(best_val, 4)
        for name in a.model:
            if name in preds and best_name and f"{name}.logloss" in row and f"{best_name}.logloss" in row:
                row[f"{name}.skill_logloss"] = round(1 - row[f"{name}.logloss"] / row[f"{best_name}.logloss"], 4)
            if kind == "BIN" and best_name and f"{name}.brier" in row:
                row[f"{name}.skill_brier"] = round(1 - row[f"{name}.brier"] / row[f"{best_name}.brier"], 4)
        results.append(row)
    df = pd.DataFrame(results)
    df.to_csv(out / f"results_{a.split}.csv", index=False)
    cols = ["task", "answer", "n", "prevalence", "metric", "best_baseline", "best_baseline_value"] + \
           [c for c in df.columns if any(c == f"{m}.{x}" for m in a.model for x in ("auroc", "top1", "jaccard", "token_f1", "skill_logloss"))]
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(df[[c for c in cols if c in df.columns]].to_string(index=False))
    print(f"\nwrote {out / f'results_{a.split}.csv'}")


if __name__ == "__main__":
    main()
