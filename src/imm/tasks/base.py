"""Task framework: anchors, label specs, the registry, and question rendering.

A task is a function `(env, anchor, rng) -> Spec | None`. It computes the label
and says how to ask the question; it never renders the context. Returning None
means the anchor is not eligible, and the builder skips it.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable

from ..store import Store, Visit

SYSTEM = ("You answer questions about immunology HCP and patient claims data. "
          "Reply with the requested answer format only.")
LETTERS = "ABCDEFGHIJKL"
ANSWER_TYPES = ["BIN", "MC", "MULTI", "RANK", "ORD", "COUNT", "TIME", "GEN"]


@dataclass
class Anchor:
    kind: str                    # visit | patient | hcp | none
    day: int = 0
    hid: str | None = None
    pid: str | None = None
    visit: Visit | None = None
    extra: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.kind}|{self.hid}|{self.pid}|{self.day}|{self.extra.get('k', '')}"


@dataclass
class Spec:
    """What a task returns for one anchor."""
    y: Any                                   # canonical label: bool, option text, list of texts, bucket index, str
    params: dict = field(default_factory=dict)       # filled into the question template
    options: list | None = None              # option texts (unshuffled); ordered types keep this order
    positive: bool | None = None             # for prevalence and rare-event sampling (BIN tasks)
    stratum: str = ""                        # specialty|indication|stage, for baselines and reporting
    raw: float | None = None                 # numeric value to bucket with train-fitted edges (COUNT tasks)
    ctx: dict = field(default_factory=dict)  # overrides for build_context (hide lines, show_state, ...)
    view: str | None = None                  # force a view
    extra_block: str = ""                    # text placed between the context and the question
    context: str | None = None               # fully custom context (pair tasks, knowledge tasks)
    base: dict = field(default_factory=dict)  # extra fields for baselines (e.g. hcp prior)
    question: str | None = None              # replaces the template (used inside the visit chain)


@dataclass
class Task:
    id: str
    family: str
    name: str
    anchor: str
    answer: str
    fn: Callable
    templates: list
    horizons: tuple = (0,)       # label windows in days; 0 = this visit
    views: tuple = ("full", "no_exemplars", "patient_only", "summary_dropout", "name_dropout")
    shuffle: bool = True         # shuffle MC options
    tier: str = "1"


REGISTRY: dict[str, Task] = {}


def task(id: str, family: str, name: str, anchor: str, answer: str, templates: list, **kw):
    def deco(fn):
        REGISTRY[id] = Task(id, family, name, anchor, answer, fn, templates, **kw)
        return fn
    return deco


@dataclass
class Env:
    store: Store
    cfg: dict
    index_start: int = 0
    edges: dict = field(default_factory=dict)        # (task, horizon, specialty) -> bucket edges


# ---- question rendering ----------------------------------------------------------
def horizon_text(h: int) -> str:
    return {30: "30 days", 90: "90 days", 180: "180 days", 365: "12 months"}.get(h, f"{h} days")


def bucket_labels(edges: list) -> list[str]:
    """edges are inclusive upper bounds; last bucket is open."""
    out, lo = [], 0
    for e in edges:
        out.append(str(lo) if e == lo else f"{lo}-{e}")
        lo = e + 1
    out.append(f"{lo} or more")
    return out


def bucket_index(value: float, edges: list) -> int:
    for i, e in enumerate(edges):
        if value <= e:
            return i
    return len(edges)


def render_question(t: Task, spec: Spec, rng: random.Random, template_idx: int) -> dict:
    """Returns dict(question, answer, options, candidates, y_index)."""
    text = spec.question or t.templates[template_idx % len(t.templates)].format(**spec.params)
    if t.answer == "BIN":
        return dict(question=f"{text} Answer Yes or No.", answer="Yes" if spec.y else "No", options=None,
                    candidates=["Yes", "No"], y_index=0 if spec.y else 1)
    if t.answer in ("MC", "ORD", "COUNT", "TIME"):
        opts = list(spec.options)
        truth = spec.y if isinstance(spec.y, str) else opts[spec.y]
        if t.answer == "MC" and t.shuffle:
            rng.shuffle(opts)
        idx = opts.index(truth)
        lines = "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(opts))
        return dict(question=f"{text} Answer with one letter.\n{lines}", answer=LETTERS[idx], options=opts,
                    candidates=list(LETTERS[: len(opts)]), y_index=idx)
    if t.answer == "MULTI":
        opts = list(spec.options)
        picked = [LETTERS[i] for i, o in enumerate(opts) if o in spec.y]
        lines = "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(opts))
        return dict(question=f"{text} Answer with the letters that apply in order, or None.\n{lines}",
                    answer=", ".join(picked) if picked else "None", options=opts, candidates=None, y_index=None)
    if t.answer == "RANK":
        opts = list(spec.options)
        rng.shuffle(opts)
        picked = [LETTERS[opts.index(o)] for o in spec.y]
        lines = "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(opts))
        return dict(question=f"{text} Answer with up to {len(spec.y)} letters, largest first.\n{lines}",
                    answer=", ".join(picked), options=opts, candidates=None, y_index=None)
    if t.answer == "GEN":
        return dict(question=text, answer=spec.y, options=None, candidates=None, y_index=None)
    raise ValueError(t.answer)
