# Immunology HCP and patient model: task pipeline

Code for building, training and evaluating the task suite described in the methods doc
"Immunology HCP Model v1: Task Suite and Input Methodology (Qwen3.5 4B)". It runs end to end
on synthetic claims that ship with the repo.

`docs/walkthrough.html` explains the pipeline step by step with real output from the dummy run.

## What has and has not been run

| Piece | Status |
| --- | --- |
| Synthetic data generator | Run. 150 in-scope HCPs, 4,000 patients, about 68K Dx claims and 123K Rx claim rows. |
| Event derivation, serialization, 48 task label functions, sampling, JSONL export | Run on the dummy data. |
| Leakage test (re-render from truncated data, byte-for-byte) | Run and passing. It found three real leaks during development; see the walkthrough. |
| Baselines and evaluation | Run on the dummy test split. |
| Training loop, answer-only loss, logit scoring, prior correction, HCP-shuffle test | Run with a tiny random-weight model on CPU (`configs/train_smoke.yaml`). This checks the code path only. |
| `scripts/run_dummy.sh` from a clean copy of the repo | Run end to end; that run produced the shipped `outputs/` and `docs/walkthrough.html`. |
| Qwen3.5 4B fine-tuning (`configs/train_pilot.yaml`, `configs/train_main.yaml`) | **Not run.** No GPU or model weights were available where this was built. See "Before the first Qwen run". |
| The other 81 tasks of the 129 in the methods doc | Not implemented. `python -m imm.tasks.catalog` lists which. |

Nothing in the dummy results says anything about real-world performance. The data is invented,
and the smoke model is a few hundred thousand parameters trained for minutes.

## Quick start

```bash
pip install -e ".[train,dev]"       # or: pip install numpy pandas pyyaml scikit-learn torch transformers peft tokenizers
./scripts/run_dummy.sh              # everything, about 15 minutes on 2 CPU cores (set PYTHON=... to choose the interpreter)
./scripts/run_dummy.sh --no-train   # data, build, tests and baselines only, about 2 minutes
```

Step by step:

```bash
export PYTHONPATH=src
python -m imm.synth.generate --out data/dummy            # 1. synthetic claims
python -m imm.build --config configs/dummy.yaml          # 2. label, sample, render -> outputs/dummy/*.jsonl
python tests/test_leakage.py                             # 3. prompts reproducible from truncated data
python -m pytest -q tests/test_pipeline.py               #    unit checks
python -m imm.baselines --config configs/dummy.yaml      # 4. simple baselines
python -m imm.train --config configs/train_smoke.yaml    # 5. train (tiny model)
python -m imm.score --config configs/train_smoke.yaml --split test --name smoke
python -m imm.evaluate --config configs/dummy.yaml --split test --model smoke --ci
python -m imm.sensitivity build --config configs/dummy.yaml          # 6. HCP-shuffle test
python -m imm.score --config configs/train_smoke.yaml --split test_shuffled --name smoke --no-generate
python -m imm.sensitivity compare --config configs/dummy.yaml --name smoke
```

## Layout

```
configs/            dummy.yaml (build), train_smoke.yaml, train_pilot.yaml (LoRA), train_main.yaml (full fine-tune)
data/dummy/         synthetic tables; _truth/ holds the simulator's hidden parameters and is never read by the pipeline
src/imm/
  reference.py      products, diagnoses, procedures (illustrative; replace with the market definition)
  synth/generate.py synthetic claims generator
  store.py          load claims; derive scripts, exposures, decision visits, history-only action tags, as-of state
  serialize.py      prompt blocks ([CONTEXT] [HCP] [HCP_VISITS] [PATIENT] [PLAN]) and context views
  tasks/base.py     Anchor, Spec, registry, question rendering for the eight answer types
  tasks/definitions.py   48 task label functions and the visit chain
  tasks/catalog.py  all 129 tasks with implemented / to-do status
  build.py          task cards, bucket edges, eval sets, training allocation, rendering
  baselines.py      prevalence, stratum, shrunken HCP rate, history rules
  modeling.py       ChatML rendering, answer-span labels, model loading
  train.py          fine-tuning with loss on answer tokens only, warm-up curriculum
  score.py          probabilities from first-answer-token logits; prior correction; greedy generation
  evaluate.py       metrics by answer type, skill scores, HCP-clustered bootstrap
  sensitivity.py    HCP-shuffle test
tests/              leakage test and unit checks
outputs/dummy/      built examples, task cards, predictions and results from the dummy run
docs/walkthrough.html
```

## Input tables

The pipeline reads six CSVs. To run on real data, write these from LAAD and OneKey and point
`data_dir` at them.

| File | Columns |
| --- | --- |
| `hcp.csv` | hcp_id, specialty, credential, grad_decade, setting, group_size, health_system, state, urbanicity |
| `patient.csv` | patient_id, sex, birth_year, state |
| `plan.csv` | plan_id, payer_type, pbm |
| `dx_claims.csv` | claim_id, patient_id, hcp_id, service_dt, pos, dx_codes (`;`-joined), px_codes (`;`-joined), plan_id |
| `rx_claims.csv` | claim_id, rx_id, patient_id, hcp_id, rx_written_dt, service_dt, product, ndc, fill_nbr, auth_fill_nbr, days_supply, qty, status, plan_id, pay_typ_cd, channel |
| `products.csv` | written for reference only; the pipeline reads `reference.py` |

Each row of `rx_claims.csv` is one claim attempt, so a rejected first fill followed by a paid one
is two rows with the same `rx_id`. `product` is the normalized brand or generic name: map NDCs to
names before this step. Drugs billed under the medical benefit appear as HCPCS codes in `px_codes`.

## How an example is built

1. **Derive.** `store.py` turns claims into prescriptions, exposures and decision visits. Each
   visit item gets a history-only tag (START, SWITCH, RENEW, DOSE-UP, ADMIN, START-CONV, BURST).
2. **Label.** Every task function is called on every eligible anchor. This is cheap because
   nothing is rendered. The output is `task_cards.csv`: eligible anchors, positives and prevalence
   by split and specialty, and whether the task clears the gate.
3. **Sample.** Evaluation sets are frozen first at natural prevalence. Training examples per task
   are proportional to family weight times the square root of eligible anchors. Yes/no tasks under
   5% prevalence keep every positive and nine negatives per positive; the keep rate is stored.
4. **Render.** A view is drawn (full, no example visits, patient only, summary dropout, name
   dropout) and optionally a data lag, then the context and question are written as chat messages.

One example in `train.jsonl`:

```json
{"id": "D1@90|patient|H0012|P000345|739200|0|full", "task": "D1", "family": "D", "split": "train",
 "anchor": {"kind": "patient", "hcp": "H0012", "patient": "P000345", "day": 739200, "date": "2024-10-27"},
 "view": "full", "lag": 0, "flags": {"hcp_holdout": false, "patient_holdout": false},
 "context_args": {"...": "what the leakage test needs to re-render the context"},
 "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "[CONTEXT] ... [QUESTION] ..."},
              {"role": "assistant", "content": "No"}],
 "turns": [{"task": "D1", "horizon": 90, "answer_type": "BIN", "answer": "No", "candidates": ["Yes", "No"],
            "y_index": 1, "stratum": "Rheumatology|RA|naive", "keep_rate": 1.0, "weight": 1.0, "base": {}}]}
```

A visit chain is one example with several user and assistant turns and one `turns` entry per answer.

The full `train.jsonl`, `val.jsonl` and `test.jsonl` (about 150 MB) are not shipped. `outputs/dummy/sample_examples.jsonl`
holds one example per task, and `python -m imm.build` regenerates the rest in about a minute. The build is
deterministic for a given seed.

## Before the first Qwen run

These are the things I could not verify without the model.

- **Prompt format.** `modeling.py` renders ChatML itself (`<|im_start|>role ... <|im_end|>`) and
  does not use the tokenizer's chat template, so training and scoring prefixes are identical and no
  thinking block is ever produced. `load()` raises if those two markers are not single tokens in the
  tokenizer. Serve the fine-tuned model with the same raw format, not the stock chat template.
- **Model class.** The model card lists Qwen3.5-4B as image-text-to-text. `load()` tries
  `AutoModelForCausalLM` and falls back to `AutoModelForImageTextToText`. Check which loads and
  whether the vision tower can be left out.
- **Single-token answers.** `score.py` raises if two candidates share a first token. Confirm
  `Yes`, `No` and the letters `A` to `L` each start with a distinct token in the Qwen tokenizer.
- **Output layer.** `SparseHead` in `modeling.py` swaps the output layer for an identity and applies
  the real one only at answer positions, so full logits over a 248K vocabulary are never built. It is
  tested against full logits on a small GPT-2. Confirm `get_output_embeddings()` and
  `set_output_embeddings()` behave the same on the Qwen class that loads, and that LoRA's
  `all-linear` leaves the output layer alone.
- **Sequence length and memory.** `max_len` is 12,000 tokens in the pilot config. Dummy examples
  average about 3,000 characters; measure real token counts before choosing batch size.
- **LoRA targets.** The pilot uses `target_modules: all-linear`. Check that this covers the Gated
  DeltaNet layers as intended.
- **Multi-GPU.** `train.py` is a single-process loop. For the main run, wrap it with Accelerate or
  move the loss function into your own trainer; the dataset, masking and curriculum code carry over.

## Where the code simplifies the methods doc

- **Steroid bursts** are tracked by A10 and D9 and do not count as an I&I treatment in A1, A2 or A12.
  The doc lists steroids under conventional therapy; decide which reading you want.
- **ADD** is not derived as a separate action. A new advanced therapy while another is active is
  tagged SWITCH; a new conventional agent is START-CONV.
- **Treatment-experience segments** (H11) are untreated, conventional only, first, second, and
  third-or-later advanced, which is simpler than the doc's TNF-experienced split.
- **Plan snapshot** uses 12 months and at least 3 claims per product. The doc proposes 6 months and
  5; the dummy data is too sparse for that.
- **Reuse cap** is 8 renderings per visit in `configs/dummy.yaml` (doc: 4), because decision visits
  are scarce in 4,000 synthetic patients. Gates and floors are scaled down for the same reason.
- **Rx-only events** (a prescription with no matching Dx claim) are excluded from visit anchors by
  default (`cohort.include_rx_only`).
- **Decision-rich oversampling** is applied to visit chains only, with the importance weight stored
  per example. Standalone yes/no tasks use natural prevalence or the rare-event rule.
- **Custom-context tasks** (G1, G7) are not covered by the automated leakage test.

## Adding a task

Add a function to `tasks/definitions.py`. Return `None` when the anchor is not eligible.

```python
@task("D10", "D", "I&I-related ER visit or admission within H", "patient", "BIN",
      ["Will this patient have an I&I-related ER visit within the next {h}?",
       "I&I-related ER visit within {h}?",
       "Does this patient end up in the ER for their I&I condition in the next {h}?"],   # last template is held out
      horizons=(90, 180))
def d10(env, a, rng):
    st, h = state(env, a), a.extra["h"]
    if not observable(env, a.pid, a.day, h):
        return None
    y = any(a.day <= dy < a.day + h and pos == "ER" for (dy, hid, pos, dx, px, plan) in env.store.patients[a.pid].dx)
    return Spec(y=y, positive=y, params=dict(h=horizon_text(h)), stratum=stratum_state(env, a, st))
```

Rebuild, and the task appears in `task_cards.csv` with its prevalence and gate status.
