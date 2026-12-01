#!/usr/bin/env bash
# End-to-end run on synthetic data: generate, build, test, baselines, smoke-train, score, evaluate.
# Takes roughly 15 minutes on a 2-core CPU; almost all of it is the smoke training and scoring.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=${PYTHON:-python3}

"$PY" -m imm.synth.generate --out data/dummy --hcps 150 --patients 4000 --seed 7
"$PY" -m imm.build --config configs/dummy.yaml
"$PY" tests/test_leakage.py configs/dummy.yaml 12
"$PY" -m pytest -q tests/test_pipeline.py
"$PY" -m imm.baselines --config configs/dummy.yaml --split test

if [[ "${1:-}" != "--no-train" ]]; then
  "$PY" -m imm.train --config configs/train_smoke.yaml
  "$PY" -m imm.score --config configs/train_smoke.yaml --split test --name smoke --limit 3000
  "$PY" -m imm.sensitivity build --config configs/dummy.yaml
  "$PY" -m imm.score --config configs/train_smoke.yaml --split test_shuffled --name smoke --no-generate
  "$PY" -m imm.sensitivity compare --config configs/dummy.yaml --name smoke
  "$PY" -m imm.evaluate --config configs/dummy.yaml --split test --model smoke --ci
  "$PY" scripts/make_walkthrough.py
else
  "$PY" -m imm.evaluate --config configs/dummy.yaml --split test
fi
