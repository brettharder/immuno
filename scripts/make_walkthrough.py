"""Fill docs/walkthrough.template.html with real output from the dummy run -> docs/walkthrough.html.

Usage:  PYTHONPATH=src python scripts/make_walkthrough.py
"""
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

from imm import serialize as S
from imm.modeling import encode, read_jsonl
from imm.store import ACTIONS, Store
from imm.tasks.base import REGISTRY
from imm.tasks.catalog import coverage

cfg = yaml.safe_load(Path("configs/dummy.yaml").read_text())
tcfg = yaml.safe_load(Path("configs/train_smoke.yaml").read_text())
out = Path(cfg["out_dir"])
store = Store(cfg["data_dir"])
report = json.loads((out / "build_report.json").read_text())
cards = json.loads(pd.read_csv(out / "task_cards.csv").to_json(orient="records"))
cards.sort(key=lambda c: ("ABCDKELGFHIJ".index(c["family"]), int(c["task"][1:]), c["horizon"]))
train = read_jsonl(out / "train.jsonl")
test = read_jsonl(out / "test.jsonl")
D = dict(generated=date.today().isoformat(), counts=report["counts"], chars=report["chars"], cards=cards,
         candidates=sum((c["n_train"] or 0) + (c["n_val"] or 0) + (c["n_test"] or 0) for c in cards), variants=len(cards))

# data volumes
rx = pd.read_csv(Path(cfg["data_dir"]) / "rx_claims.csv", keep_default_na=False)
dx = pd.read_csv(Path(cfg["data_dir"]) / "dx_claims.csv", keep_default_na=False)
D["data"] = dict(report["data"], rx_rows=len(rx), dx_rows=len(dx))

# raw rows for one patient with a rejected-then-paid first fill
rej = rx[(rx.status == "REJECTED") & (rx.fill_nbr == 0)]
paid = set(rx[(rx.status == "PAID") & (rx.fill_nbr == 0)].rx_id)
pid = rej[rej.rx_id.isin(paid)].patient_id.iloc[3]
first = rej[(rej.patient_id == pid) & rej.rx_id.isin(paid)].service_dt.iloc[0]
prx = rx[(rx.patient_id == pid) & (rx["product"].isin(set(rx[(rx.patient_id == pid) & (rx.service_dt == first)]["product"])))]
D["raw_rx"] = json.loads(prx[prx.service_dt >= first].head(6)[["rx_id", "rx_written_dt", "service_dt", "product", "fill_nbr", "status", "plan_id"]].to_json(orient="records"))
pdx = dx[dx.patient_id == pid]
D["raw_dx"] = json.loads(pdx[pdx.service_dt <= first].tail(6)[["service_dt", "hcp_id", "pos", "dx_codes", "px_codes"]].to_json(orient="records"))

# actions and events per visit
visits = [v for p in store.patients.values() for v in p.visits if not v.rx_only]
act = Counter(v.action for v in visits)
D["actions"] = [dict(action=a, n=act[a]) for a in sorted(ACTIONS, key=lambda a: -act[a])]
def dist(fn):
    c = Counter(min(fn(v), 2) for v in visits)
    return {f"c{k}": f"{100 * c[k] / len(visits):.1f}%" for k in (0, 1, 2)}
D["multi"] = [dict(what="Diagnosis codes", **dist(lambda v: len(v.dx))),
              dict(what="Procedure codes", **dist(lambda v: len(v.px))),
              dict(what="I&I treatments (advanced or conventional)", **dist(lambda v: len(v.tx_items()))),
              dict(what="Advanced therapies", **dist(lambda v: len(v.adv_items())))]

# one chain example and the same anchor in other views
chain = next(e for e in train if e["task"] == "CHAIN" and len(e["turns"]) >= 5 and e["view"] == "full" and e["lag"] == 0
             and 3500 < len(e["messages"][1]["content"]) < 5200 and "REJECTED" in e["messages"][1]["content"])
D["chain"] = dict(id=chain["id"], messages=chain["messages"])
a, ca = chain["anchor"], chain["context_args"]
views = {}
for key, name, lag in (("full", "full", 0), ("no_exemplars", "no_exemplars", 0), ("patient_only", "patient_only", 0),
                       ("summary_dropout", "summary_dropout", 0), ("name_dropout", "name_dropout", 0), ("lagged", "full", 21)):
    views[key], _ = S.build_context(store, a["day"], S.View(name=name, lag=lag, k=ca["k"], seed=ca["seed"]), hid=a["hcp"], pid=a["patient"], k=ca["k"])
D["views"] = views

# coverage and allocation by family
cov = coverage()
D["coverage"] = dict(implemented=sum(r["implemented"] for r in cov), total=len(cov))
fam = defaultdict(lambda: dict(tasks=0, eligible=0, sampled=0, min_keep=1.0))
for c in cards:
    key = f"{c['task']}@{c['horizon']}" if c["horizon"] else c["task"]
    al = report["alloc"].get(key)
    if al:
        f = fam[c["family"]]
        f["tasks"] += 1; f["eligible"] += c["n_train"]; f["sampled"] += al["sampled"]; f["min_keep"] = min(f["min_keep"], al["keep_rate"])
fam["chain"] = dict(tasks=1, eligible=next(c["n_train"] for c in cards if c["task"] == "A1"),
                    sampled=report["alloc"]["CHAIN"]["sampled"], min_keep=1.0)
total = sum(f["sampled"] for f in fam.values())
order = ["A", "chain", "B", "C", "D", "K", "E", "L", "G", "F", "H", "I", "J"]
D["alloc"] = [dict(family=k, share=100 * fam[k]["sampled"] / total, **fam[k]) for k in order if k in fam]
D["leak"] = json.loads((out / "leakage.json").read_text())

# smoke run
from transformers import AutoTokenizer, GPT2LMHeadModel
ck = Path(tcfg["out_dir"]) / "checkpoint"
tok = AutoTokenizer.from_pretrained(ck)
model = GPT2LMHeadModel.from_pretrained(ck)
log = [json.loads(l) for l in open(Path(tcfg["out_dir"]) / "train_log.jsonl")]
n_fit = sum(1 for e in train[: tcfg["limit_train"]] if encode(tok, e["messages"], tcfg["max_len"]) is not None)
preds = {(r["id"], r["turn"]): r for r in map(json.loads, open(out / "preds" / "test.smoke.jsonl"))}
D["log"] = log
D["smoke"] = dict(params=sum(p.numel() for p in model.parameters()), layers=tcfg["model"]["layers"], vocab=len(tok),
                  train_examples=n_fit, max_len=tcfg["max_len"], steps=log[-1]["step"], batch=tcfg["batch_size"],
                  seconds=log[-1]["seconds"], scored=len(preds))
ex = next(e for e in train if e["task"] == "J2")
enc = encode(tok, ex["messages"], tcfg["max_len"])
D["mask"] = dict(tokens=[tok.decode([i]).replace("\n", "↵ ") for i in enc["input_ids"]], weights=[int(w) for w in enc["weights"]])

# a scored test chain
def scored(e):
    turns = []
    for i, t in enumerate(e["turns"]):
        p = preds.get((e["id"], i))
        if not p or "probs" not in p:
            return None
        q = e["messages"][1 + 2 * i]["content"].rsplit("[QUESTION] ", 1)[1].split("\n")[0].replace(" Answer with one letter.", "").replace(" Answer Yes or No.", "")
        turns.append(dict(task=t["task"], question=q, labels=["Yes", "No"] if t["answer_type"] == "BIN" else t["options"],
                          probs=p["probs"], y_index=t["y_index"]))
    return turns
best = max((e for e in test if e["task"] == "CHAIN" and scored(e)), key=lambda e: len(e["turns"]))
D["scored"] = dict(id=best["id"], turns=scored(best))

# results and sensitivity
res = json.loads(pd.read_csv(out / "results_test.csv").to_json(orient="records"))
for r in res:
    r["model_value"] = r.get(f"smoke.{r.get('metric')}") if r.get("metric") else None
    r["skill"] = r.get("smoke.skill_logloss")
D["results"] = [dict(task=r["task"], answer=r["answer"], n=r["n"], prevalence=r.get("prevalence"), metric=r.get("metric"),
                     best_baseline=r.get("best_baseline"), best_baseline_value=r.get("best_baseline_value"),
                     model_value=r["model_value"], skill=r["skill"]) for r in res]
D["sensitivity"] = json.loads((out / "sensitivity_smoke.json").read_text())
D["sens_n"] = sum(1 for _ in open(out / "test_shuffled.jsonl"))

html = Path("docs/walkthrough.template.html").read_text().replace("/*DATA*/", json.dumps(D).replace("</", "<\\/"))
Path("docs/walkthrough.html").write_text(html)
print(f"wrote docs/walkthrough.html ({len(html) / 1024:.0f} KB)")
