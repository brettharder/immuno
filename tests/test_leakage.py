"""Leakage test: a prompt must be reproducible from data that stops at its cutoff date.

For a sample of built examples, reload the claims with every row dated on or after
the example's cutoff removed, re-render the context, and require a byte-for-byte match.
Run:  PYTHONPATH=src python tests/test_leakage.py [config] [n_cutoffs]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import yaml

from imm import serialize as S
from imm.store import Store


def run(config="configs/dummy.yaml", n_cutoffs=8):
    cfg = yaml.safe_load(Path(config).read_text())
    by_cutoff = defaultdict(list)
    for split in ("train", "test"):
        for line in open(Path(cfg["out_dir"]) / f"{split}.jsonl"):
            ex = json.loads(line)
            if ex["context_args"]["custom"] or ex["anchor"]["kind"] == "none":
                continue
            by_cutoff[ex["anchor"]["day"] - ex["lag"]].append(ex)
    cutoffs = sorted(by_cutoff, key=lambda c: -len(by_cutoff[c]))[:n_cutoffs]
    checked = failed = 0
    for cutoff in cutoffs:
        store = Store(cfg["data_dir"], cutoff=cutoff)
        for ex in by_cutoff[cutoff]:
            ca, a = ex["context_args"], ex["anchor"]
            view = S.View(name=ca["view"], lag=ca["lag"], k=ca["k"], seed=ca["seed"], show_state=ca["show_state"])
            text, _ = S.build_context(store, a["day"], view, hid=a["hcp"], pid=a["patient"], k=ca["k"], **ca["ctx"])
            shown = ex["messages"][1]["content"].rsplit("\n\n[QUESTION]", 1)[0]
            checked += 1
            if text != shown:
                failed += 1
                if failed <= 3:
                    for x, y in zip(text.split("\n"), shown.split("\n")):
                        if x != y:
                            print(f"MISMATCH {ex['id']}\n  truncated: {x}\n  built:     {y}")
                            break
    print(f"leakage test: {checked} contexts re-rendered from truncated data at {len(cutoffs)} cutoff dates, {failed} mismatches")
    (Path(cfg["out_dir"]) / "leakage.json").write_text(json.dumps(dict(checked=checked, failed=failed, cutoffs=len(cutoffs))))
    return failed


def test_no_leakage():
    assert run() == 0


if __name__ == "__main__":
    sys.exit(1 if run(*sys.argv[1:2], *(int(x) for x in sys.argv[2:3])) else 0)
