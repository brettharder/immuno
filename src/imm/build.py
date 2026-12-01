"""Build the training and evaluation sets.

Three phases, as in the methods doc:
  1. Label every eligible anchor for every task (cheap, no rendering) and write task cards.
  2. Freeze evaluation sets at natural prevalence, then allocate and sample training examples.
  3. Render the sampled examples to chat-format JSONL.

Usage:  python -m imm.build --config configs/dummy.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import zlib
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import reference as R
from . import serialize as S
from .store import Store, as_date
from .tasks import definitions as D
from .tasks.base import REGISTRY, SYSTEM, Anchor, Env, Spec, bucket_index, bucket_labels, render_question

VARIANTS = {"B5": 4, "B13": 4, "B6": 2, "E2": 2, "L1": 3, "L2": 3}      # questions per anchor
RICH = ("START-ADV", "SWITCH-ADV", "START-CONV", "DOSE-CHANGE")


def seed_of(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode())


def bucket_of(key: str, mod: int) -> bool:
    return mod > 0 and int(hashlib.md5(key.encode()).hexdigest(), 16) % mod == 0


class Builder:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.store = Store(cfg["data_dir"])
        self.env = Env(self.store, cfg, index_start=date.fromisoformat(str(cfg["index_start"])).toordinal())
        self.train_end = date.fromisoformat(str(cfg["splits"]["train_end"])).toordinal()
        self.val_end = date.fromisoformat(str(cfg["splits"]["val_end"])).toordinal()
        self.seed = cfg.get("seed", 0)
        self.anchors = self._enumerate_anchors()

    # ---- anchors -----------------------------------------------------------------
    def _enumerate_anchors(self) -> dict:
        s, cfg, rng = self.store, self.cfg, random.Random(self.seed)
        min_v = cfg["cohort"]["min_hcp_visits_12m"]
        active = {}

        def hcp_active(hid, t):
            key = (hid, t // 30)
            if key not in active:
                active[key] = len(s.hcp_window(hid, t)) >= min_v
            return active[key]

        out = dict(visit=[], patient=[], hcp=[], none=[])
        for p in s.patients.values():
            for v in p.visits:
                if v.day < self.env.index_start or (v.rx_only and not cfg["cohort"]["include_rx_only"]):
                    continue
                if not hcp_active(v.hid, v.day):
                    continue
                out["visit"].append(Anchor("visit", v.day, v.hid, p.pid, v))
                out["patient"].append(Anchor("patient", v.day + 1, v.hid, p.pid))      # the day after a visit
            # one random index day per patient per year, attributed to the HCP seen most in the prior 12 months
            for year in range(as_date(self.env.index_start).year, as_date(s.data_end).year + 1):
                t = date(year, 1, 1).toordinal() + rng.randrange(365)
                if not (self.env.index_start <= t <= s.data_end and p.first_claim < t - 90):
                    continue
                seen = Counter(v.hid for v in p.visits if t - 365 <= v.day < t)
                if seen:
                    hid = seen.most_common(1)[0][0]
                    if hcp_active(hid, t):
                        out["patient"].append(Anchor("patient", t, hid, p.pid, extra=dict(random_day=True)))
        t = as_date(self.env.index_start).replace(day=1)
        while t.toordinal() <= s.data_end:
            for hid in sorted(s.in_scope):
                if hcp_active(hid, t.toordinal()):
                    out["hcp"].append(Anchor("hcp", t.toordinal(), hid))
            t = date(t.year + (t.month == 12), t.month % 12 + 1, 1)
        out["none"] = [Anchor("none", extra=dict(n=i)) for i in range(cfg["budget"].get("knowledge_per_task", 150))]
        return out

    def split_of(self, a: Anchor, h: int) -> tuple[str | None, dict]:
        """An example belongs to a split only if its whole label window ends inside that split's dates."""
        if a.kind == "none":
            return ("test" if a.extra["n"] % 10 == 0 else "train"), {}
        end = a.day + h
        if end <= self.train_end:
            split = "train"
        elif a.day > self.train_end and end <= self.val_end:
            split = "val"
        elif a.day > self.val_end and end <= self.store.data_end:
            split = "test"
        else:
            return None, {}
        flags = dict(hcp_holdout=bool(a.hid and bucket_of(a.hid, self.cfg["holdout"]["hcp_mod"])),
                     patient_holdout=bool(a.pid and bucket_of(a.pid, self.cfg["holdout"]["patient_mod"])))
        if split == "train" and (flags["hcp_holdout"] or flags["patient_holdout"]):
            return None, {}
        return split, flags

    def call(self, tid: str, a: Anchor, h: int, k: int) -> Spec | None:
        a.extra["h"], a.extra["k"] = h, k
        rng = random.Random(seed_of(self.seed, tid, a.kind, a.hid, a.pid, a.day, a.extra.get("n", ""), h, k))
        return REGISTRY[tid].fn(self.env, a, rng)

    # ---- phase 1: label everything, write task cards ---------------------------------
    def label_all(self):
        self.cands = defaultdict(list)       # (task, h) -> [(anchor, k, split, flags, positive, ylab, stratum)]
        raws = defaultdict(list)
        for tid, t in REGISTRY.items():
            if t.tier == "chain":
                continue
            for h in t.horizons:
                for a in self.anchors[t.anchor]:
                    split, flags = self.split_of(a, h)
                    if split is None:
                        continue
                    for k in range(VARIANTS.get(tid, 1)):
                        spec = self.call(tid, a, h, k)
                        if spec is None:
                            continue
                        if spec.raw is not None:
                            raws[(tid, h, spec.stratum.split("|")[0])].append((split, spec.raw))
                        ylab = spec.raw if spec.raw is not None else (spec.y if isinstance(spec.y, (str, bool, int)) else None)
                        self.cands[(tid, h)].append((a, k, split, flags, spec.positive, ylab, spec.stratum))
        # bucket edges for count tasks: quantiles within specialty, fitted on the training split only
        for (tid, h, spec), rows in raws.items():
            train = [v for s, v in rows if s == "train"] or [v for _, v in rows]
            qs = sorted({int(q) for q in np.quantile(train, [0.2, 0.4, 0.6, 0.8])})
            self.env.edges[f"{tid}|{h}|{spec}"] = qs if len(qs) > 1 or qs[0] < max(train) else qs[:1]
        self.write_cards()

    def card_rows(self) -> list[dict]:
        rows = []
        gate = self.cfg["gate"]
        for (tid, h), cs in sorted(self.cands.items()):
            t = REGISTRY[tid]
            row = dict(task=tid, horizon=h, family=t.family, name=t.name, answer=t.answer, tier=t.tier)
            for split in ("train", "val", "test"):
                sub = [c for c in cs if c[2] == split]
                pos = [c[4] for c in sub if c[4] is not None]
                row[f"n_{split}"] = len(sub)
                row[f"pos_{split}"] = int(sum(pos)) if pos else None
                row[f"prev_{split}"] = round(sum(pos) / len(pos), 4) if pos else None
            by_spec = defaultdict(list)
            for c in cs:
                if c[4] is not None and c[2] == "train":
                    by_spec[c[6].split("|")[0]].append(c[4])
            for spec in R.IN_SCOPE_SPECIALTIES:
                v = by_spec.get(spec)
                row[f"prev_{spec[:5].lower()}"] = round(sum(v) / len(v), 4) if v else None
            labels = Counter(c[5] for c in cs if c[2] == "train" and isinstance(c[5], str))
            row["top_label"] = labels.most_common(1)[0][0] if labels else None
            row["top_label_share"] = round(labels.most_common(1)[0][1] / sum(labels.values()), 3) if labels else None
            gated = (t.answer == "BIN" and t.anchor != "none" and ((row["pos_train"] or 0) < gate["train_positives"]
                                           or (row["pos_test"] or 0) < gate["test_positives"]))
            row["status"] = "eval only (below gate)" if gated else "train"
            rows.append(row)
        return rows

    def write_cards(self):
        self.cards = self.card_rows()
        out = Path(self.cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.cards).to_csv(out / "task_cards.csv", index=False)
        (out / "edges.json").write_text(json.dumps(self.env.edges, indent=1))

    # ---- phase 2: evaluation sets first, then training allocation ----------------------
    def sample(self):
        cfg, rng = self.cfg, random.Random(self.seed + 1)
        b = cfg["budget"]
        self.picked = defaultdict(list)       # split -> [(tid, h, cand, keep_rate, weight)]
        status = {(c["task"], c["horizon"]): c["status"] for c in self.cards}
        for key, cs in self.cands.items():
            for split in ("val", "test"):
                sub = [c for c in cs if c[2] == split]
                rng.shuffle(sub)
                self.picked[split] += [(key[0], key[1], c, 1.0, 1.0) for c in sub[: b["eval_per_task"]]]
        # training: examples per task proportional to family weight x sqrt(eligible anchors)
        fam = defaultdict(list)
        for key, cs in self.cands.items():
            n = sum(1 for c in cs if c[2] == "train")
            if n and status[key] == "train":
                fam[REGISTRY[key[0]].family].append((key, n))
        total_w = sum(cfg["family_weights"][f] for f in fam)
        chain_budget = int(b["train_examples"] * cfg["family_weights"]["A"] / total_w * cfg["chain"]["share_of_family_A"])
        used, seen_pair = Counter(), set()
        self.alloc = {}
        order = sorted(fam, key=lambda f: {"1": 0, "2": 1}.get(REGISTRY[fam[f][0][0][0]].tier, 2))
        for f in order:
            budget = b["train_examples"] * cfg["family_weights"][f] / total_w
            if f == "A":
                budget -= chain_budget
            denom = sum(math.sqrt(n) for _, n in fam[f])
            for key, n in fam[f]:
                target = int(min(n, max(b["floor"], budget * math.sqrt(n) / denom)))
                sub = [c for c in self.cands[key] if c[2] == "train"]
                rng.shuffle(sub)
                pos = [c for c in sub if c[4]]
                prev = len(pos) / len(sub) if REGISTRY[key[0]].answer == "BIN" else 1.0
                keep = 1.0
                if REGISTRY[key[0]].answer == "BIN" and prev < b["rare_threshold"] and pos:
                    neg = [c for c in sub if not c[4]]
                    n_neg = min(len(neg), 9 * len(pos))
                    keep = n_neg / len(neg)                    # negative keep rate relative to positives
                    sub = pos + neg[:n_neg]
                    rng.shuffle(sub)
                chosen = []
                for c in sub:
                    if len(chosen) >= target:
                        break
                    akey = (c[0].pid, c[0].day - (c[0].kind == "patient" and not c[0].extra.get("random_day")))
                    if c[0].pid and (akey, key) not in seen_pair:          # variants of one task count once
                        if used[akey] >= b["max_renderings_per_visit"]:
                            continue
                        used[akey] += 1
                        seen_pair.add((akey, key))
                    chosen.append((key[0], key[1], c, keep, 1.0))
                self.picked["train"] += chosen
                self.alloc[key] = dict(target=target, sampled=len(chosen), keep_rate=round(keep, 4))
        # visit chains: decision-rich visits oversampled, importance weight stored
        visits = [a for a in self.anchors["visit"]]
        w = [cfg["chain"]["oversample_decision_rich"] if a.visit.action in RICH else 1 for a in visits]
        for split, n in (("train", chain_budget), ("val", b["eval_per_task"]), ("test", b["eval_per_task"])):
            pool = [(a, wi) for a, wi in zip(visits, w) if self.split_of(a, 30)[0] == split]
            if not pool:
                continue
            if split == "train":
                idx = rng.choices(range(len(pool)), weights=[x[1] for x in pool], k=min(n, len(pool)))
                idx = list(dict.fromkeys(idx))
            else:
                idx = rng.sample(range(len(pool)), k=min(n, len(pool)))
            for i in idx:
                a, wi = pool[i]
                flags = self.split_of(a, 30)[1]
                self.picked[split].append(("CHAIN", 0, (a, 0, split, flags, None, None, D.stratum_visit(self.env, a)),
                                           1.0, 1.0 / wi if split == "train" else 1.0))
            self.alloc[("CHAIN", 0)] = dict(target=chain_budget, sampled=len([x for x in self.picked["train"] if x[0] == "CHAIN"]),
                                            keep_rate=1.0)

    # ---- phase 3: render ---------------------------------------------------------------
    def pick_view(self, tid: str, spec: Spec, rng: random.Random, split: str) -> S.View:
        cfg = self.cfg
        allowed = REGISTRY[tid].views if tid != "CHAIN" else REGISTRY["A1"].views
        if spec.view:
            name = spec.view
        elif allowed == ("none",):
            name = "full"
        else:
            names = [v for v in allowed if v in cfg["views"]]
            name = rng.choices(names, weights=[cfg["views"][v] for v in names])[0]
        lag = 0
        if rng.random() < cfg["data_lag"]["share"]:
            lag = rng.randint(cfg["data_lag"]["min_days"], cfg["data_lag"]["max_days"])
        return S.View(name=name, lag=lag, k=spec.ctx.get("k", cfg["exemplars_k"]), seed=rng.randrange(1 << 30),
                      show_state=spec.ctx.get("show_state", True))

    def finish_spec(self, tid: str, h: int, spec: Spec):
        """Bucket raw counts with the train-fitted edges."""
        if spec.raw is not None:
            edges = self.env.edges[f"{tid}|{h}|{spec.stratum.split('|')[0]}"]
            spec.options = bucket_labels(edges)
            spec.y = bucket_index(spec.raw, edges)
            if "last" in spec.base:
                spec.base["last_bucket"] = bucket_index(spec.base["last"], edges)
        return spec

    def render(self, tid: str, h: int, cand, keep: float, weight: float) -> dict | None:
        a, k, split, flags, _, _, stratum = cand
        rng = random.Random(seed_of(self.seed, "render", tid, a.kind, a.hid, a.pid, a.day, a.extra.get("n", ""), h, k))
        if tid == "CHAIN":
            a.extra["h"], a.extra["k"] = 0, 0
            specs = D.chain_specs(self.env, a, rng)
        else:
            specs = [(tid, self.finish_spec(tid, h, self.call(tid, a, h, k)))]
        first = specs[0][1]
        view = self.pick_view(tid, first, rng, split)
        ctx = {kk: vv for kk, vv in first.ctx.items() if kk not in ("show_state", "k")}
        if first.context is not None:
            context = first.context(view)
        else:
            context, _ = S.build_context(self.store, a.day, view, hid=a.hid, pid=a.pid, k=view.k, **ctx)
        # everything needed to re-render the context from a truncated store (tests/test_leakage.py)
        context_args = dict(custom=first.context is not None, view=view.name, lag=view.lag, k=view.k, seed=view.seed,
                            show_state=view.show_state, ctx=ctx)
        messages = [dict(role="system", content=SYSTEM)]
        turns = []
        for n, (sub, spec) in enumerate(specs):
            t = REGISTRY[sub]
            held = split != "train" and rng.random() < 0.5
            tmpl = len(t.templates) - 1 if held else rng.randrange(len(t.templates) - 1)
            q = render_question(t, spec, rng, tmpl)
            body = f"[QUESTION] {q['question']}"
            if n == 0:
                body = "\n\n".join(x for x in (context, first.extra_block, body) if x)
            messages += [dict(role="user", content=body), dict(role="assistant", content=q["answer"])]
            turns.append(dict(task=sub, horizon=h, answer_type=t.answer, answer=q["answer"], options=q["options"],
                              candidates=q["candidates"], y_index=q["y_index"], stratum=spec.stratum,
                              base={kk: vv for kk, vv in spec.base.items() if isinstance(vv, (int, float, str, type(None), dict))},
                              template=tmpl, heldout_template=held, in_chain=tid == "CHAIN",
                              keep_rate=keep, weight=weight))
        return dict(id=f"{tid}@{h}|{a.kind}|{a.hid}|{a.pid}|{a.day}|{a.extra.get('n', k)}|{view.name}",
                    task=tid, family=REGISTRY[specs[0][0]].family if tid != "CHAIN" else "A", split=split,
                    anchor=dict(kind=a.kind, hcp=a.hid, patient=a.pid, day=a.day,
                                date=as_date(a.day).isoformat() if a.day else None),
                    view=view.name, lag=view.lag, flags=flags, context_args=context_args, messages=messages, turns=turns)

    def write(self):
        out = Path(self.cfg["out_dir"])
        report = dict(counts={}, chars={}, by_task=defaultdict(dict))
        for split, items in self.picked.items():
            n, chars = 0, []
            with open(out / f"{split}.jsonl", "w") as f:
                for (tid, h, cand, keep, weight) in items:
                    ex = self.render(tid, h, cand, keep, weight)
                    if ex is None:
                        continue
                    f.write(json.dumps(ex) + "\n")
                    n += 1
                    chars.append(sum(len(m["content"]) for m in ex["messages"]))
                    key = f"{tid}@{h}" if h else tid
                    report["by_task"][key][split] = report["by_task"][key].get(split, 0) + 1
            report["counts"][split] = n
            report["chars"][split] = dict(mean=int(np.mean(chars)), p95=int(np.percentile(chars, 95)), max=int(max(chars)))
        # one example per task, small enough to keep in version control
        seen = set()
        with open(out / "sample_examples.jsonl", "w") as f:
            for line in open(out / "train.jsonl"):
                key = line[8: line.index("|")]
                if key not in seen:
                    seen.add(key); f.write(line)
        report["alloc"] = {f"{k[0]}@{k[1]}" if k[1] else k[0]: v for k, v in self.alloc.items()}
        report["anchors"] = {k: len(v) for k, v in self.anchors.items()}
        report["data"] = dict(patients=len(self.store.patients), in_scope_hcps=len(self.store.in_scope),
                              decision_visits=sum(len(p.visits) for p in self.store.patients.values()),
                              start=as_date(self.store.data_start).isoformat(), end=as_date(self.store.data_end).isoformat())
        (out / "build_report.json").write_text(json.dumps(report, indent=1))
        return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dummy.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    b = Builder(cfg)
    print("anchors:", {k: len(v) for k, v in b.anchors.items()})
    b.label_all()
    print(f"labelled {sum(len(v) for v in b.cands.values()):,} candidate examples across {len(b.cands)} task variants")
    b.sample()
    rep = b.write()
    print("written:", rep["counts"], "| mean chars per example:", {k: v["mean"] for k, v in rep["chars"].items()})


if __name__ == "__main__":
    main()
