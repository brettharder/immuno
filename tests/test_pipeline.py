"""Unit checks on rendering, label masking and bucketing. Run: PYTHONPATH=src python -m pytest -q tests"""
import json
from pathlib import Path

import pytest
import yaml

from imm.modeling import IM_END, render_chatml
from imm.tasks.base import LETTERS, bucket_index, bucket_labels
from imm.tasks.catalog import CATALOG, coverage

CFG = yaml.safe_load(Path("configs/dummy.yaml").read_text())
OUT = Path(CFG["out_dir"])


def examples(split="train", limit=3000):
    rows = []
    for line in open(OUT / f"{split}.jsonl"):
        rows.append(json.loads(line))
        if len(rows) >= limit:
            break
    return rows


def test_catalog_has_129_tasks_and_unique_ids():
    ids = [c[0] for c in CATALOG]
    assert len(ids) == 129 and len(set(ids)) == 129
    assert sum(r["implemented"] for r in coverage()) >= 40


def test_buckets_round_trip():
    edges = [0, 2, 5]
    assert bucket_labels(edges) == ["0", "1-2", "3-5", "6 or more"]
    assert [bucket_index(v, edges) for v in (0, 1, 2, 3, 5, 6, 99)] == [0, 1, 1, 2, 2, 3, 3]


def test_answer_spans_cover_exactly_the_answers():
    for ex in examples(limit=300):
        text, spans = render_chatml(ex["messages"])
        answers = [m["content"] for m in ex["messages"] if m["role"] == "assistant"]
        assert [text[a:b] for a, b in spans] == [x + IM_END for x in answers]


def test_answers_match_their_type():
    for ex in examples():
        assert len(ex["turns"]) == sum(m["role"] == "assistant" for m in ex["messages"])
        for t in ex["turns"]:
            if t["answer_type"] == "BIN":
                assert t["answer"] in ("Yes", "No")
            elif t["candidates"]:
                assert t["answer"] == LETTERS[t["y_index"]] and len(t["candidates"]) == len(t["options"])


def test_train_split_respects_dates_and_holdouts():
    from datetime import date
    train_end = date.fromisoformat(str(CFG["splits"]["train_end"])).toordinal()
    for ex in examples():
        if ex["anchor"]["kind"] == "none":
            continue
        horizon = max(t["horizon"] for t in ex["turns"])
        assert ex["anchor"]["day"] + horizon <= train_end          # the whole label window sits inside train
        assert not ex["flags"].get("hcp_holdout") and not ex["flags"].get("patient_holdout")


def test_name_dropout_hides_every_advanced_name():
    from imm import reference as R
    molecules = {R.PRODUCTS[p].molecule for p in R.ADVANCED}
    seen = 0
    for ex in examples():
        if ex["view"] != "name_dropout":
            continue
        context = ex["messages"][1]["content"].rsplit("[QUESTION]", 1)[0]
        assert not any(name in context for name in R.ADVANCED), ex["id"]
        assert not any(m in context for m in molecules), ex["id"]
        seen += 1
    assert seen > 50


def test_patient_only_view_has_no_hcp_block():
    for ex in examples():
        if ex["view"] == "patient_only" and not ex["context_args"]["custom"]:
            body = ex["messages"][1]["content"]
            assert "[HCP]" not in body and "[HCP_VISITS]" not in body and "this-HCP" not in body


def test_sparse_head_matches_full_logits():
    """Logits computed only at answer positions must equal the same rows of the full logits."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from imm.modeling import SparseHead
    from imm.train import weighted_loss
    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(vocab_size=97, n_positions=32, n_embd=16, n_layer=2, n_head=2,
                                                                 bos_token_id=None, eos_token_id=None)).eval()
    ids = torch.randint(0, 97, (3, 20))
    weights = torch.zeros(3, 20); weights[:, 12:15] = 1.0; weights[1, 5] = 1.0
    with torch.no_grad():
        full = model(input_ids=ids).logits
        ce = torch.nn.functional.cross_entropy(full[:, :-1].reshape(-1, 97), ids[:, 1:].reshape(-1), reduction="none")
        w = weights[:, 1:].reshape(-1)
        dense = (ce * w).sum() / w.sum()
        net = SparseHead(model)
        sparse = weighted_loss(net, dict(input_ids=ids, weights=weights, attention_mask=torch.ones_like(ids)))
        rows = net(net.hidden(ids)[0, 11])
        net.restore()
        assert torch.allclose(dense, sparse, atol=1e-5)
        assert torch.allclose(rows, full[0, 11], atol=1e-5)
        assert torch.allclose(model(input_ids=ids).logits, full, atol=1e-6)      # restore() puts the head back
