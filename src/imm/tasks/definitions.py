"""Task definitions. 48 of the 129 tasks in the methods doc, covering every family and answer type.

Each function returns a Spec (label + how to ask) or None when the anchor is not
eligible. Label code may look forward in time; nothing it returns is ever placed
in the context except through `extra_block`, which is used only where the task
definition reveals an outcome on purpose (G1).
"""
from __future__ import annotations

import bisect
import random

from .. import reference as R
from .. import serialize as S
from ..store import ACTIONS, GRACE, as_date
from .base import Anchor, Env, Spec, bucket_labels, horizon_text, task

HCP_VIEWS = ("full", "no_exemplars", "summary_dropout", "name_dropout")
SHARE_BUCKETS = ["0%", "1-20%", "21-40%", "41-60%", "over 60%"]
TIME_BUCKETS = ["within 30 days", "31-60 days", "61-90 days", "91-180 days", "none within 180 days"]


# ---- helpers ---------------------------------------------------------------------
def spec_of(env: Env, hid: str | None) -> str:
    return env.store.hcp[hid]["specialty"] if hid else "none"


def stratum_visit(env: Env, a: Anchor) -> str:
    return f"{spec_of(env, a.hid)}|{a.visit.indication}|{a.visit.stage}"


def stratum_state(env: Env, a: Anchor, st: dict) -> str:
    return f"{spec_of(env, a.hid)}|{st['indication']}|{st['stage']}"


def state(env: Env, a: Anchor) -> dict:
    if "st" not in a.extra:
        a.extra["st"] = env.store.patient_state(a.pid, a.day, a.hid, light=True)
    return a.extra["st"]


def window_ok(env: Env, t: int, h: int) -> bool:
    return t + h <= env.store.data_end


def observable(env: Env, pid: str, t: int, h: int) -> bool:
    """A negative label needs evidence the patient is still captured after the window."""
    return window_ok(env, t, h) and env.store.patients[pid].last_claim >= t + h


def adv_new(env: Env, pid: str, lo: int, hi: int, tags=("START", "SWITCH")) -> list:
    return [(v, i) for v in env.store.patients[pid].visits if lo <= v.day < hi
            for i in v.adv_items() if i.tag in tags]


def new_item(a: Anchor):
    """The single new advanced item of a visit, or None if there is not exactly one."""
    items = [i for i in a.visit.adv_items() if i.tag in ("START", "SWITCH")]
    return items[0] if len(items) == 1 and len(a.visit.adv_items()) == 1 else None


def visit_indication(a: Anchor) -> str:
    return a.visit.indication if a.visit.indication != "unknown" else a.visit.ind_obs


def share_bucket(n: int, d: int) -> int:
    pct = 100 * n / d
    return 0 if n == 0 else 1 if pct <= 20 else 2 if pct <= 40 else 3 if pct <= 60 else 4


def time_bucket(days: int | None) -> int:
    if days is None or days > 180:
        return 4
    return 0 if days <= 30 else 1 if days <= 60 else 2 if days <= 90 else 3


def forward_episode_end(env: Env, pid: str, molecule: str, t: int) -> int | None:
    """End of supply of the episode that is live at t, following fills after t while gaps stay within grace."""
    fills = [(dy, ds) for (dy, product, ds, _) in env.store.patients[pid].expo
             if R.PRODUCTS[product].molecule == molecule]
    before = [f for f in fills if f[0] < t]
    if not before:
        return None
    end = before[-1][0] + before[-1][1]
    for (dy, ds) in fills[len(before):]:
        if dy - end > GRACE:
            break
        end = max(end, dy + ds)
    return end


def hcp_window_new(env: Env, hid: str, lo: int, hi: int, tags=("START", "SWITCH")) -> list:
    days = env.store.hcp_days.get(hid, [])
    vs = env.store.hcp_visits[hid][bisect.bisect_left(days, lo):bisect.bisect_left(days, hi)]
    return [i for v in vs for i in v.adv_items() if i.tag in tags]


def hcp_history(env: Env, a: Anchor) -> dict:
    if "hs" not in a.extra:
        a.extra["hs"] = S.hcp_summary(env.store, a.hid, a.day)["stats"]
    return a.extra["hs"]


def visit_record(v, with_rx: bool = True) -> str:
    """The visit as one line in the input serialization, items in canonical order."""
    px = "; ".join(f"{c} {R.px_desc(c)}" for c in v.px) or "none"
    parts = [f"Dx {S.dx_text(v.dx)}" if v.dx else "Dx none", f"Px {px}"]
    if with_rx:
        items = sorted(v.items, key=lambda i: (i.kind != "advanced", R.PRODUCTS[i.product].molecule))
        rx = [f"{S.TAG_TEXT[i.tag]} {i.product}".strip() for i in items]
        parts.append("Rx " + ("; ".join(rx) if rx else "none"))
    return " | ".join(parts)


# ---- A. Visit outcome --------------------------------------------------------------
@task("A1", "A", "Action type of the visit", "visit", "MC",
      ["What is the main treatment action at the index visit?",
       "Index visit: main treatment action?",
       "Which action best describes what is done about treatment at the index visit?"])
def a1(env, a, rng):
    return Spec(y=a.visit.action, options=list(ACTIONS), stratum=stratum_visit(env, a),
                positive=a.visit.action in ("START-ADV", "SWITCH-ADV"))


@task("A2", "A", "Any I&I treatment written or administered", "visit", "BIN",
      ["At the index visit, is any I&I treatment written or administered?",
       "Index visit: any I&I prescription or administration?",
       "Does the index visit include an I&I treatment, written or given in the office?"])
def a2(env, a, rng):
    y = bool(a.visit.tx_items())
    return Spec(y=y, positive=y, stratum=stratum_visit(env, a))


@task("A3", "A", "Any advanced therapy written or administered", "visit", "BIN",
      ["At the index visit, is an advanced therapy written or administered?",
       "Index visit: any advanced therapy?",
       "Is a biologic or targeted synthetic agent prescribed or given at the index visit?"])
def a3(env, a, rng):
    y = bool(a.visit.adv_items())
    return Spec(y=y, positive=y, stratum=stratum_visit(env, a))


@task("A4", "A", "A therapy new to this patient is written", "visit", "BIN",
      ["At the index visit, is a therapy that is new to this patient written?",
       "Index visit: any new-to-patient therapy?",
       "Does the patient leave the index visit with a treatment they have not been on in the past year?"])
def a4(env, a, rng):
    y = any(i.tag in ("START", "SWITCH", "START-CONV") for i in a.visit.items)
    return Spec(y=y, positive=y, stratum=stratum_visit(env, a))


@task("A6", "A", "Diagnosis categories coded", "visit", "MULTI",
      ["Which diagnosis categories are coded at the index visit?",
       "Index visit: diagnosis categories coded?",
       "Select every category of diagnosis recorded at the index visit."])
def a6(env, a, rng):
    if a.visit.rx_only:
        return None
    cats = {R.DX.get(c, ("", None, "other"))[2] for c in a.visit.dx}
    return Spec(y=[c for c in R.DX_CATEGORIES if c in cats], options=list(R.DX_CATEGORIES),
                stratum=stratum_visit(env, a))


@task("A8", "A", "Procedure categories billed", "visit", "MULTI",
      ["Which procedure categories are billed at the index visit?",
       "Index visit: procedure categories billed?",
       "Select every kind of procedure billed at the index visit."])
def a8(env, a, rng):
    if a.visit.rx_only:
        return None
    cats = set()
    for c in a.visit.px:
        cat = "drug administration" if c in R.HCPCS_TO_PRODUCT else R.PX.get(c, ("", "other"))[1]
        if cat not in ("office visit", "lab", "other"):
            cats.add(cat)
    y = [c for c in R.PX_CATEGORIES if c in cats] or ["office visit only"]
    return Spec(y=y, options=list(R.PX_CATEGORIES), stratum=stratum_visit(env, a))


@task("A10", "A", "Systemic steroid prescribed", "visit", "BIN",
      ["At the index visit, is a systemic steroid burst prescribed?",
       "Index visit: systemic steroid burst?",
       "Does the HCP prescribe a short course of oral steroids at the index visit?"])
def a10(env, a, rng):
    y = any(i.tag == "BURST" for i in a.visit.items)
    return Spec(y=y, positive=y, stratum=stratum_visit(env, a))


@task("A11", "A", "Full visit record", "visit", "GEN",
      ["Write the record of the index visit in the timeline format: Dx | Px | Rx.",
       "Index visit record (Dx | Px | Rx):",
       "Give the diagnoses, procedures and prescriptions of the index visit in the timeline format."])
def a11(env, a, rng):
    if a.visit.rx_only:
        return None
    return Spec(y=visit_record(a.visit), stratum=stratum_visit(env, a))


@task("A12", "A", "Number of I&I prescriptions written", "visit", "COUNT",
      ["How many I&I treatments are written or administered at the index visit?",
       "Index visit: number of I&I treatments?",
       "Count the I&I treatments prescribed or given at the index visit."])
def a12(env, a, rng):
    n = len(a.visit.tx_items())
    return Spec(y=min(n, 3), options=["0", "1", "2", "3 or more"], stratum=stratum_visit(env, a), positive=n >= 2)


# ---- B. Treatment choice -------------------------------------------------------------
def class_options(ind: str, day: int) -> list:
    return sorted({R.PRODUCTS[p].cls for p in R.advanced_for(ind, on=as_date(day))})


@task("B1", "B", "Class of the advanced therapy started or switched to", "visit", "MC",
      ["An advanced therapy is started or changed at the index visit. Which class?",
       "Index visit, new advanced therapy: class?",
       "The patient gets a new advanced therapy at the index visit. What is its mechanism class?"])
def b1(env, a, rng):
    it = new_item(a)
    if it is None:
        return None
    opts = class_options(visit_indication(a), a.day)
    cls = R.PRODUCTS[it.product].cls
    if cls not in opts or len(opts) < 2:
        return None
    return Spec(y=cls, options=opts, stratum=stratum_visit(env, a), base=dict(hcp_top=hcp_history(env, a)["new_cls"]))


@task("B2", "B", "Molecule within the class", "visit", "MC",
      ["Which molecule?", "Molecule?", "Which molecule in that class?"], tier="chain")
def b2(env, a, rng):
    it = new_item(a)
    if it is None:
        return None
    prod = R.PRODUCTS[it.product]
    mols = sorted({R.PRODUCTS[p].molecule for p in R.advanced_for(visit_indication(a), on=as_date(a.day))
                   if R.PRODUCTS[p].cls == prod.cls})
    if prod.molecule not in mols or len(mols) < 2:
        return None
    return Spec(y=prod.molecule, options=mols, stratum=stratum_visit(env, a))


@task("B3", "B", "Product: originator or a specific biosimilar", "visit", "MC",
      ["Which product?", "Product?", "Which product of that molecule?"], tier="chain")
def b3(env, a, rng):
    it = new_item(a)
    if it is None:
        return None
    mol = R.PRODUCTS[it.product].molecule
    prods = sorted(p for p in R.advanced_for(visit_indication(a), on=as_date(a.day)) if R.PRODUCTS[p].molecule == mol)
    if it.product not in prods or len(prods) < 2:
        return None
    return Spec(y=it.product, options=prods, stratum=stratum_visit(env, a))


def product_candidates(env, a, truth: str | None, rng, n: int = 8) -> list:
    """Truth, then the HCP's most used products, then other indicated products."""
    ind = visit_indication(a)
    market = R.advanced_for(ind, on=as_date(a.day))
    top = [p for p in sorted(hcp_history(env, a)["top"], key=lambda k: -hcp_history(env, a)["top"][k]) if p in market]
    rest = [p for p in market if p not in top]
    rng.shuffle(rest)
    out = ([truth] if truth else []) + [p for p in top + rest if p != truth]
    return out[:n]


@task("B4", "B", "Product chosen, open candidate set", "visit", "MC",
      ["An advanced therapy is started or changed at the index visit. Which product?",
       "Index visit, new advanced therapy: product?",
       "Which of these products does the patient start at the index visit?"])
def b4(env, a, rng):
    it = new_item(a)
    if it is None:
        return None
    opts = product_candidates(env, a, it.product, rng)
    if len(opts) < 3:
        return None
    return Spec(y=it.product, options=opts, stratum=stratum_visit(env, a),
                base=dict(hcp_top=hcp_history(env, a)["top"]))


def pointwise_product(env, a, rng):
    """One positive (k=0) and up to three negatives per eligible visit, as in section 6 of the methods doc."""
    it = new_item(a)
    if it is None:
        return None, None
    k = a.extra.get("k", 0)
    if k == 0:
        return it.product, True
    ind = visit_indication(a)
    market = [p for p in R.advanced_for(ind, on=as_date(a.day)) if p != it.product]
    top = [p for p in hcp_history(env, a)["top"] if p in market]
    rare = [p for p in market if p not in top]
    off = [p for p in R.ADVANCED if ind not in R.PRODUCTS[p].indications]
    u = rng.random()
    pool = top if (u < 0.5 and top) else rare if (u < 0.85 and rare) else off
    if not pool:
        return None, None
    return rng.choice(pool), False


@task("B5", "B", "Will {product} be prescribed at this visit", "visit", "BIN",
      ["An advanced therapy is started or changed at the index visit. Is it {product}?",
       "Index visit, new advanced therapy: is it {product}?",
       "The patient gets a new advanced therapy at the index visit. Is {product} the one chosen?"])
def b5(env, a, rng):
    product, y = pointwise_product(env, a, rng)
    if product is None:
        return None
    top = hcp_history(env, a)["top"]
    return Spec(y=y, positive=y, params=dict(product=R.PRODUCTS[product].descriptor), stratum=stratum_visit(env, a),
                base=dict(hcp_rate=top.get(product, 0) / max(sum(top.values()), 1)))


@task("B6", "B", "Will a {class} be prescribed at this visit", "visit", "BIN",
      ["An advanced therapy is started or changed at the index visit. Is it a {cls} agent?",
       "Index visit, new advanced therapy: is it a {cls} agent?",
       "Does the new advanced therapy chosen at the index visit belong to the {cls} class?"])
def b6(env, a, rng):
    it = new_item(a)
    if it is None:
        return None
    opts = class_options(visit_indication(a), a.day)
    truth = R.PRODUCTS[it.product].cls
    others = [c for c in opts if c != truth]
    if a.extra.get("k", 0) == 0 or not others:
        cls, y = truth, True
    else:
        cls, y = rng.choice(others), False
    hs = hcp_history(env, a)["new_cls"]
    return Spec(y=y, positive=y, params=dict(cls=cls), stratum=stratum_visit(env, a),
                base=dict(hcp_rate=hs.get(cls, 0) / max(sum(hs.values()), 1)))


@task("B13", "B", "Will a drug described only by attributes be prescribed", "visit", "BIN",
      ["An advanced therapy is started or changed at the index visit. Is it this drug: {attrs}?",
       "Index visit, new advanced therapy: is it {attrs}?",
       "A drug is described as {attrs}. Is it the new advanced therapy chosen at the index visit?"],
      views=("name_dropout",))
def b13(env, a, rng):
    product, y = pointwise_product(env, a, rng)
    if product is None:
        return None
    prod = R.PRODUCTS[product]
    months = max(1, (a.day - prod.launch.toordinal()) // 30)
    age = f"{months} months" if months < 24 else f"{months // 12} years"
    attrs = (f"{prod.attributes}{'' if prod.originator else ', biosimilar'}; indicated for "
             f"{', '.join(prod.indications)}; on the market {age}")
    return Spec(y=y, positive=y, params=dict(attrs=attrs), stratum=stratum_visit(env, a), view="name_dropout")


# ---- C. Access and fulfilment -----------------------------------------------------------
def pharmacy_item(a: Anchor):
    it = new_item(a)
    return it if it is not None and it.status is not None else None


@task("C1", "C", "First claim status", "visit", "MC",
      ["{product} is written at the index visit. What is the status of the first pharmacy claim?",
       "Index visit, {product} written: first claim status?",
       "A prescription for {product} is written at the index visit. How does the first claim come back?"],
      shuffle=False)
def c1(env, a, rng):
    it = pharmacy_item(a)
    if it is None:
        return None
    rates = env.store.plan_paid_rates(a.visit.plan, a.day, visit_indication(a))
    return Spec(y=it.status, options=["PAID", "REJECTED", "REVERSED"], stratum=stratum_visit(env, a),
                params=dict(product=R.PRODUCTS[it.product].descriptor), positive=it.status != "PAID",
                base=dict(plan_paid=rates.get(it.product, (None, 0))[0]))


@task("C3", "C", "Time from written date to first paid fill", "visit", "TIME",
      ["{product} is written at the index visit. How long until the first paid fill?",
       "Index visit, {product} written: days to first paid fill?",
       "After {product} is prescribed at the index visit, when does the patient first get it filled and paid?"])
def c3(env, a, rng):
    it = pharmacy_item(a)
    if it is None or not window_ok(env, a.day, 90):
        return None
    gap = None if it.paid is None else it.paid - a.day
    idx = 4 if gap is None or gap > 90 else 0 if gap <= 3 else 1 if gap <= 14 else 2 if gap <= 30 else 3
    return Spec(y=idx, options=["0-3 days", "4-14 days", "15-30 days", "31-90 days", "none within 90 days"],
                params=dict(product=R.PRODUCTS[it.product].descriptor), stratum=stratum_visit(env, a))


@task("C4", "C", "Abandonment", "visit", "BIN",
      ["{product} is written at the index visit. Does it go unfilled, with no paid fill within 30 days?",
       "Index visit, {product} written: abandoned within 30 days?",
       "Is the {product} prescription from the index visit still without a paid fill 30 days later?"])
def c4(env, a, rng):
    it = pharmacy_item(a)
    if it is None or not window_ok(env, a.day, 30):
        return None
    y = it.paid is None or it.paid - a.day > 30
    return Spec(y=y, positive=y, params=dict(product=R.PRODUCTS[it.product].descriptor), stratum=stratum_visit(env, a))


# ---- D. Patient forward-looking -----------------------------------------------------------
PATIENT_H = (30, 90, 180)


@task("D1", "D", "Starts a first advanced therapy within H", "patient", "BIN",
      ["Will this patient start a first advanced therapy within the next {h}?",
       "First advanced therapy within {h}?",
       "Looking ahead {h}, does this advanced-naive patient begin an advanced therapy?"], horizons=PATIENT_H)
def d1(env, a, rng):
    st, h = state(env, a), a.extra["h"]
    if st["stage"] != "naive" or not observable(env, a.pid, a.day, h):
        return None
    y = bool(adv_new(env, a.pid, a.day, a.day + h))
    return Spec(y=y, positive=y, params=dict(h=horizon_text(h)), stratum=stratum_state(env, a, st))


@task("D2", "D", "Switches advanced therapy within H", "patient", "BIN",
      ["Will this patient switch to a different advanced therapy within the next {h}?",
       "Advanced therapy switch within {h}?",
       "Over the next {h}, does this patient change from the current advanced therapy to another one?"],
      horizons=PATIENT_H)
def d2(env, a, rng):
    st, h = state(env, a), a.extra["h"]
    if st["stage"] != "on_adv" or not observable(env, a.pid, a.day, h):
        return None
    y = bool(adv_new(env, a.pid, a.day, a.day + h, tags=("SWITCH",)))
    return Spec(y=y, positive=y, params=dict(h=horizon_text(h)), stratum=stratum_state(env, a, st))


@task("D3", "D", "Discontinues the current advanced therapy within H", "patient", "BIN",
      ["Will this patient stop the current advanced therapy within the next {h} without switching?",
       "Discontinuation without switch within {h}?",
       "Does the current advanced therapy lapse in the next {h}, with no replacement started?"], horizons=PATIENT_H)
def d3(env, a, rng):
    st, h = state(env, a), a.extra["h"]
    if st["stage"] != "on_adv" or not observable(env, a.pid, a.day, h + GRACE):
        return None
    end = forward_episode_end(env, a.pid, st["current"]["molecule"], a.day)
    stopped = end is not None and end < a.day + h
    y = stopped and not adv_new(env, a.pid, a.day, end + GRACE)
    return Spec(y=y, positive=y, params=dict(h=horizon_text(h)), stratum=stratum_state(env, a, st))


def next_visit_gap(env, a, same_hcp: bool) -> int | None:
    for v in env.store.patients[a.pid].visits:
        if v.day >= a.day and not v.rx_only and (not same_hcp or v.hid == a.hid):
            return v.day - a.day
    return None


@task("D7", "D", "Time to next visit with this HCP", "patient", "TIME",
      ["When is this patient's next visit with this HCP?",
       "Next visit with this HCP?",
       "How long until this patient is next seen by the same HCP?"], horizons=(180,))
def d7(env, a, rng):
    if not a.hid or not window_ok(env, a.day, 180):
        return None
    gap = next_visit_gap(env, a, same_hcp=True)
    if (gap is None or gap > 180) and not observable(env, a.pid, a.day, 180):
        return None
    st = state(env, a)
    prior = [v.day for v in env.store.patients[a.pid].visits if v.day < a.day and v.hid == a.hid and not v.rx_only]
    last_gap = prior[-1] - prior[-2] if len(prior) >= 2 else None
    return Spec(y=time_bucket(gap), options=list(TIME_BUCKETS), stratum=stratum_state(env, a, st),
                base=dict(last_gap=last_gap), positive=(gap is None or gap > 180))


@task("D9", "D", "Systemic steroid burst within H", "patient", "BIN",
      ["Will this patient fill a systemic steroid burst within the next {h}?",
       "Steroid burst within {h}?",
       "In the next {h}, does this patient need a short course of oral steroids?"], horizons=PATIENT_H)
def d9(env, a, rng):
    st, h = state(env, a), a.extra["h"]
    if not observable(env, a.pid, a.day, h):
        return None
    y = any(a.day <= dy < a.day + h and R.PRODUCTS[p].kind == "steroid"
            for (dy, p, ds, _) in env.store.patients[a.pid].expo)
    return Spec(y=y, positive=y, params=dict(h=horizon_text(h)), stratum=stratum_state(env, a, st),
                base=dict(own_rate=min(st["bursts"], 4) / 4))


# ---- K. Patient journey and operations -------------------------------------------------------
@task("K1", "K", "Time to next I&I visit with any specialist", "patient", "TIME",
      ["When is this patient's next I&I specialist visit, with any specialist?",
       "Next I&I specialist visit?",
       "How long until this patient is next seen by any I&I specialist?"], horizons=(180,))
def k1(env, a, rng):
    if not window_ok(env, a.day, 180):
        return None
    gap = next_visit_gap(env, a, same_hcp=False)
    if (gap is None or gap > 180) and not observable(env, a.pid, a.day, 180):
        return None
    st = state(env, a)
    return Spec(y=time_bucket(gap), options=list(TIME_BUCKETS), stratum=stratum_state(env, a, st),
                positive=(gap is None or gap > 180))


@task("K4", "K", "Next refill is late", "patient", "BIN",
      ["Will this patient's next fill of the current advanced therapy be more than 14 days late?",
       "Next advanced-therapy fill more than 14 days late?",
       "Does the patient go more than two weeks past the end of supply before the next fill?"], horizons=(90,))
def k4(env, a, rng):
    st = state(env, a)
    cur = st["current"]
    if not cur or R.PRODUCTS[cur["product"]].route == "IV":
        return None
    due = cur["end"]
    if not (a.day <= due <= a.day + 60) or not observable(env, a.pid, a.day, 90):
        return None
    if adv_new(env, a.pid, a.day, due + 15):
        return None                                        # switched before the refill was due
    nxt = next((dy for (dy, p, ds, _) in env.store.patients[a.pid].expo
                if dy >= a.day and R.PRODUCTS[p].molecule == cur["molecule"]), None)
    y = nxt is None or nxt > due + 14
    return Spec(y=y, positive=y, stratum=stratum_state(env, a, st), base=dict(own_rate=1 - cur["pdc"]))


@task("K7", "K", "Persistent on a newly started therapy", "patient", "BIN",
      ["This patient recently started an advanced therapy. Will they still be on it 180 days from now?",
       "Recent advanced start: persistent at 180 days?",
       "Six months from now, is this patient still taking the advanced therapy they just began?"], horizons=(180,))
def k7(env, a, rng):
    st = state(env, a)
    cur = st["current"]
    if not cur or a.day - cur["since"] > 45 or not observable(env, a.pid, a.day, 180):
        return None
    end = forward_episode_end(env, a.pid, cur["molecule"], a.day)
    y = end is not None and end + GRACE >= a.day + 180
    return Spec(y=y, positive=not y, stratum=stratum_state(env, a, st))


# ---- E. HCP forward-looking --------------------------------------------------------------------
HCP_H = (30, 90, 180)


def hcp_stratum(env, a) -> str:
    return f"{spec_of(env, a.hid)}|hcp|"


@task("E1", "E", "Number of advanced-therapy starts in H", "hcp", "COUNT",
      ["How many patients will this HCP start on a first advanced therapy in the next {h}?",
       "Advanced-therapy starts in the next {h}?",
       "Over the next {h}, how many advanced-naive patients does this HCP start on advanced therapy?"],
      horizons=HCP_H, views=HCP_VIEWS, tier="2")
def e1(env, a, rng):
    h = a.extra["h"]
    if not window_ok(env, a.day, h):
        return None
    n = len(hcp_window_new(env, a.hid, a.day, a.day + h, tags=("START",)))
    last = len(hcp_window_new(env, a.hid, a.day - h, a.day, tags=("START",)))
    return Spec(y=None, raw=n, params=dict(h=horizon_text(h)), stratum=hcp_stratum(env, a), base=dict(last=last))


@task("E2", "E", "Share of {class} among new advanced prescriptions in H", "hcp", "ORD",
      ["What share of this HCP's new advanced prescriptions in the next {h} will be {cls} agents?",
       "{cls} share of new advanced prescriptions, next {h}?",
       "Of the advanced therapies this HCP starts or switches patients to in the next {h}, how much is {cls}?"],
      horizons=(90, 180), views=HCP_VIEWS, tier="2")
def e2(env, a, rng):
    h = a.extra["h"]
    if not window_ok(env, a.day, h):
        return None
    new = hcp_window_new(env, a.hid, a.day, a.day + h)
    if len(new) < 3:
        return None
    hist = hcp_history(env, a)["new_cls"]
    classes = sorted({R.PRODUCTS[p].cls for ind in R.SPECIALTY_INDICATIONS[spec_of(env, a.hid)] for p in R.advanced_for(ind)})
    cls = max(hist, key=hist.get) if (a.extra.get("k", 0) == 0 and hist) else rng.choice(classes)
    n = sum(1 for i in new if R.PRODUCTS[i.product].cls == cls)
    prior = share_bucket(hist.get(cls, 0), sum(hist.values())) if hist else 0
    return Spec(y=share_bucket(n, len(new)), options=list(SHARE_BUCKETS), params=dict(h=horizon_text(h), cls=cls),
                stratum=hcp_stratum(env, a), base=dict(last_bucket=prior))


@task("E3", "E", "Top class among new advanced prescriptions in H", "hcp", "MC",
      ["Which class will this HCP use most for new advanced prescriptions in the next {h}?",
       "Top class for new advanced prescriptions, next {h}?",
       "In the next {h}, which mechanism class leads this HCP's starts and switches?"],
      horizons=(90, 180), views=HCP_VIEWS, tier="2")
def e3(env, a, rng):
    h = a.extra["h"]
    if not window_ok(env, a.day, h):
        return None
    new = hcp_window_new(env, a.hid, a.day, a.day + h)
    counts = {}
    for i in new:
        counts[R.PRODUCTS[i.product].cls] = counts.get(R.PRODUCTS[i.product].cls, 0) + 1
    ranked = sorted(counts.items(), key=lambda x: -x[1])
    if len(new) < 3 or (len(ranked) > 1 and ranked[0][1] == ranked[1][1]):
        return None
    classes = sorted({R.PRODUCTS[p].cls for ind in R.SPECIALTY_INDICATIONS[spec_of(env, a.hid)] for p in R.advanced_for(ind)})
    hist = hcp_history(env, a)["new_cls"]
    return Spec(y=ranked[0][0], options=classes, params=dict(h=horizon_text(h)), stratum=hcp_stratum(env, a),
                base=dict(hcp_top=hist))


@task("E4", "E", "First ever prescription of {product} within H", "hcp", "BIN",
      ["This HCP has never prescribed {product}. Will they write a first prescription within the next {h}?",
       "Never prescribed {product}: first prescription within {h}?",
       "Does this HCP adopt {product}, writing it for the first time, in the next {h}?"],
      horizons=(90, 180), views=HCP_VIEWS, tier="2")
def e4(env, a, rng):
    h = a.extra["h"]
    if not window_ok(env, a.day, h):
        return None
    inds = set(R.SPECIALTY_INDICATIONS[spec_of(env, a.hid)])
    written = {i.product for v in env.store.hcp_visits[a.hid] if v.day < a.day for i in v.items}
    cands = [p for p in R.ADVANCED if set(R.PRODUCTS[p].indications) & inds and p not in written
             and 0 <= a.day - R.PRODUCTS[p].launch.toordinal() <= 900 and R.PRODUCTS[p].launch.toordinal() > env.store.data_start]
    if not cands:
        return None
    product = rng.choice(cands)
    y = any(i.product == product for v in env.store.hcp_visits[a.hid] if a.day <= v.day < a.day + h for i in v.items)
    months = (a.day - R.PRODUCTS[product].launch.toordinal()) // 30
    return Spec(y=y, positive=y, params=dict(product=R.PRODUCTS[product].descriptor, h=horizon_text(h)),
                stratum=hcp_stratum(env, a), base=dict(months_since_launch=months))


@task("E11", "E", "Top three products among new advanced prescriptions in H", "hcp", "RANK",
      ["Rank the top three products for this HCP's new advanced prescriptions in the next {h}.",
       "Top three products, new advanced prescriptions, next {h}?",
       "Which three products will this HCP start or switch patients to most in the next {h}?"],
      horizons=(180,), views=HCP_VIEWS, tier="2")
def e11(env, a, rng):
    h = a.extra["h"]
    if not window_ok(env, a.day, h):
        return None
    new = hcp_window_new(env, a.hid, a.day, a.day + h)
    counts = {}
    for i in new:
        counts[i.product] = counts.get(i.product, 0) + 1
    if len(new) < 6 or len(counts) < 3:
        return None
    top3 = [p for p, _ in sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:3]]
    hist = hcp_history(env, a)["top"]
    extra = [p for p in sorted(hist, key=lambda k: -hist[k]) if p not in top3][:5]
    return Spec(y=top3, options=top3 + extra, params=dict(h=horizon_text(h)), stratum=hcp_stratum(env, a))


# ---- L. Commercial and field operations ------------------------------------------------------------
def hcp_product(env, a, rng) -> str | None:
    top = hcp_history(env, a)["top"]
    ranked = sorted(top, key=lambda k: -top[k])
    k = a.extra.get("k", 0)
    return ranked[k] if k < len(ranked) else None


@task("L1", "L", "New-to-brand prescriptions of {product} in H", "hcp", "COUNT",
      ["How many new-to-brand prescriptions of {product} will this HCP write in the next {h}?",
       "{product} new-to-brand prescriptions, next {h}?",
       "Counting starts and switches, how many patients does this HCP put on {product} in the next {h}?"],
      horizons=(90,), views=HCP_VIEWS, tier="2")
def l1(env, a, rng):
    h, product = a.extra["h"], hcp_product(env, a, rng)
    if product is None or not window_ok(env, a.day, h):
        return None
    n = sum(1 for i in hcp_window_new(env, a.hid, a.day, a.day + h) if i.product == product)
    last = sum(1 for i in hcp_window_new(env, a.hid, a.day - h, a.day) if i.product == product)
    return Spec(y=None, raw=n, params=dict(product=R.PRODUCTS[product].descriptor, h=horizon_text(h)),
                stratum=hcp_stratum(env, a), base=dict(last=last))


@task("L2", "L", "Total prescriptions of {product} in H", "hcp", "COUNT",
      ["How many paid fills of {product}, first fills and refills, will this HCP's prescriptions generate in the next {h}?",
       "{product} total prescriptions, next {h}?",
       "What is this HCP's total prescription volume for {product} over the next {h}, counting refills?"],
      horizons=(90,), views=HCP_VIEWS, tier="2")
def l2(env, a, rng):
    h, product = a.extra["h"], hcp_product(env, a, rng)
    if product is None or not window_ok(env, a.day, h) or R.PRODUCTS[product].route == "IV":
        return None
    rows = env.store.hcp_paid.get(a.hid, [])
    count = lambda lo, hi: sum(1 for (dy, p) in rows[bisect.bisect_left(rows, (lo,)):bisect.bisect_left(rows, (hi,))] if p == product)
    return Spec(y=None, raw=count(a.day, a.day + h), stratum=hcp_stratum(env, a),
                params=dict(product=R.PRODUCTS[product].descriptor, h=horizon_text(h)),
                base=dict(last=count(a.day - h, a.day)))


@task("L6", "L", "Number of patients switching advanced therapy in H", "hcp", "COUNT",
      ["How many of this HCP's patients will switch advanced therapy in the next {h}?",
       "Advanced-therapy switches, next {h}?",
       "Over the next {h}, how many switches from one advanced therapy to another does this HCP make?"],
      horizons=(90, 180), views=HCP_VIEWS, tier="2")
def l6(env, a, rng):
    h = a.extra["h"]
    if not window_ok(env, a.day, h):
        return None
    n = len(hcp_window_new(env, a.hid, a.day, a.day + h, tags=("SWITCH",)))
    last = len(hcp_window_new(env, a.hid, a.day - h, a.day, tags=("SWITCH",)))
    return Spec(y=None, raw=n, params=dict(h=horizon_text(h)), stratum=hcp_stratum(env, a), base=dict(last=last))


# ---- F. HCP characterization ----------------------------------------------------------------------
@task("F1", "F", "Specialty", "hcp", "MC",
      ["The HCP's profile fields are hidden. Which specialty is this HCP?",
       "Hidden profile: specialty?",
       "From the prescribing and panel summary alone, what is this HCP's specialty?"],
      views=("full", "no_exemplars", "summary_dropout"), tier="support")
def f1(env, a, rng):
    return Spec(y=spec_of(env, a.hid), options=list(R.IN_SCOPE_SPECIALTIES), stratum=hcp_stratum(env, a),
                ctx=dict(hide_head=True, hide_scope=True))


@task("F2", "F", "Hidden class-share line", "hcp", "ORD",
      ["The class breakdown lines are hidden. What share of this HCP's new advanced prescriptions in the last 12 months were {cls} agents?",
       "Hidden class lines: {cls} share of new advanced prescriptions, last 12 months?",
       "Using the remaining summary and the example visits, estimate the {cls} share of this HCP's starts and switches over the past year."],
      views=("full",), tier="support")
def f2(env, a, rng):
    hist = hcp_history(env, a)["new_cls"]
    total = sum(hist.values())
    if total < 5:
        return None
    classes = sorted({R.PRODUCTS[p].cls for ind in R.SPECIALTY_INDICATIONS[spec_of(env, a.hid)] for p in R.advanced_for(ind)})
    cls = rng.choice(sorted(hist)) if rng.random() < 0.7 else rng.choice(classes)
    return Spec(y=share_bucket(hist.get(cls, 0), total), options=list(SHARE_BUCKETS), params=dict(cls=cls),
                stratum=hcp_stratum(env, a),
                ctx=dict(hide_hcp_lines=("STARTS by class", "SWITCHES to class", "TOP PRODUCTS (starts + switches)",
                                         "TREND last 3m vs prior 9m", "ROUTE", "BIOSIMILAR"), k=24))


# ---- G. Comparative ------------------------------------------------------------------------------------
def peers(env, hid: str, t: int, n: int, rng, min_visits: int = 15) -> list:
    spec, state_ = spec_of(env, hid), env.store.hcp[hid]["state"]
    cands = [h for h in sorted(env.store.in_scope) if h != hid and spec_of(env, h) == spec
             and len(env.store.hcp_window(h, t)) >= min_visits]
    rng.shuffle(cands)
    cands.sort(key=lambda h: env.store.hcp[h]["state"] != state_)
    return cands[:n]


@task("G1", "G", "Which of two HCPs wrote this visit", "visit", "MC",
      ["One of the two HCPs above saw this patient at the index visit, with the outcome shown. Which one?",
       "Which HCP wrote the index visit?",
       "The index visit shown was handled by one of these two HCPs. Identify which."],
      views=("full",), shuffle=False, tier="2")
def g1(env, a, rng):
    it = new_item(a)
    if it is None:
        return None
    other = peers(env, a.hid, a.day, 1, rng)
    if not other:
        return None
    true_first = rng.random() < 0.5
    pair = [a.hid, other[0]] if true_first else [other[0], a.hid]
    v = a.visit

    def context(view: S.View) -> str:
        cutoff = a.day - view.lag
        namer = S.Namer()
        blocks = [S.render_context(env.store, a.day, view, spec_of(env, a.hid), namer)]
        for label, h in zip(("HCP A", "HCP B"), pair):
            summ = S.hcp_summary(env.store, h, a.day, cutoff)
            blocks.append(S.render_hcp(summ, namer, view, label=label).replace(f"[{label}] {h}", f"[{label}] (id hidden)"))
        text, _ = S.render_patient(env.store, a.pid, a.day, cutoff, None, namer, view)
        blocks.append(text)
        blocks.append("[VISIT] index | " + visit_record(v))
        return "\n\n".join(blocks)

    return Spec(y=0 if true_first else 1, options=["HCP A", "HCP B"], stratum=stratum_visit(env, a), context=context)


@task("G7", "G", "Which of four HCPs has the most new advanced prescriptions next quarter", "hcp", "MC",
      ["Which of these four HCPs will write the most new advanced prescriptions in the next 90 days?",
       "Most new advanced prescriptions, next 90 days: which HCP?",
       "Rank is not needed: just pick the HCP with the highest count of starts and switches over the next 90 days."],
      horizons=(90,), views=("full",), shuffle=False, tier="2")
def g7(env, a, rng):
    if not window_ok(env, a.day, 90):
        return None
    group = [a.hid] + peers(env, a.hid, a.day, 3, rng)
    if len(group) < 4:
        return None
    rng.shuffle(group)
    counts = [len(hcp_window_new(env, h, a.day, a.day + 90)) for h in group]
    best = max(counts)
    if counts.count(best) != 1 or best < 2:
        return None
    prior = [len(hcp_window_new(env, h, a.day - 90, a.day)) for h in group]

    def context(view: S.View) -> str:
        cutoff = a.day - view.lag
        namer = S.Namer()
        blocks = [S.render_context(env.store, a.day, view, spec_of(env, a.hid), namer)]
        for label, h in zip("ABCD", group):
            summ = S.hcp_summary(env.store, h, a.day, cutoff)
            blocks.append(S.render_hcp(summ, namer, view, label=f"HCP {label}").replace(f"] {h}", "] (id hidden)"))
        return "\n\n".join(blocks)

    return Spec(y=counts.index(best), options=[f"HCP {x}" for x in "ABCD"], stratum=hcp_stratum(env, a),
                context=context, base=dict(prior_argmax=prior.index(max(prior))))


# ---- H. Timeline comprehension (state line hidden) -----------------------------------------------------
NO_STATE = dict(show_state=False)


@task("H1", "H", "Current advanced therapy at index", "patient", "MC",
      ["Which advanced therapy is this patient on at the index date?",
       "Current advanced therapy at index?",
       "Reading the timeline, what advanced therapy is the patient currently taking?"], tier="support")
def h1(env, a, rng):
    st = state(env, a)
    truth = st["current"]["product"] if st["current"] else "none"
    market = [p for p in R.advanced_for(st["indication"], on=as_date(a.day)) if p != truth] if st["indication"] != "unknown" else list(R.ADVANCED[:6])
    rng.shuffle(market)
    opts = sorted(set([truth] + market[:4] + ["none"]))
    return Spec(y=truth, options=opts, stratum=stratum_state(env, a, st), ctx=NO_STATE, positive=truth != "none")


@task("H2", "H", "Number of advanced molecules tried", "patient", "COUNT",
      ["How many different advanced molecules has this patient been on, including any current one?",
       "Advanced molecules tried to date?",
       "Count the distinct advanced therapies in this patient's history."], tier="support")
def h2(env, a, rng):
    st = state(env, a)
    return Spec(y=min(st["n_adv"], 3), options=["0", "1", "2", "3 or more"], stratum=stratum_state(env, a, st),
                ctx=NO_STATE, positive=st["n_adv"] >= 2)


@task("H4", "H", "Ever exposed to {class}", "patient", "BIN",
      ["Has this patient ever had a paid fill or administration of a {cls} agent?",
       "Any prior {cls} exposure?",
       "Does the timeline show this patient receiving a {cls} agent at any point?"], tier="support")
def h4(env, a, rng):
    st = state(env, a)
    had = {R.PRODUCTS[m["product"]].cls for m in st["molecules"].values() if m["adv"]}
    if had and rng.random() < 0.5:
        cls = rng.choice(sorted(had))
    else:
        cls = rng.choice(R.CLASSES)
    return Spec(y=cls in had, positive=cls in had, params=dict(cls=cls), stratum=stratum_state(env, a, st), ctx=NO_STATE)


@task("H8", "H", "New or established patient for this HCP", "visit", "BIN",
      ["Has this patient had a visit with this HCP before the index date?",
       "Established patient of this HCP?",
       "Is the index visit a return visit to this HCP, as opposed to a first visit?"],
      views=("full", "no_exemplars", "summary_dropout"), tier="support")
def h8(env, a, rng):
    y = any(v.day < a.day and v.hid == a.hid and not v.rx_only for v in env.store.patients[a.pid].visits)
    return Spec(y=y, positive=not y, stratum=stratum_visit(env, a), ctx=NO_STATE)


SEGMENTS = ["untreated", "conventional only", "first advanced", "second advanced", "third or later advanced"]


@task("H11", "H", "Treatment-experience segment at index", "patient", "MC",
      ["Which treatment-experience segment is this patient in at the index date?",
       "Treatment-experience segment?",
       "Classify this patient by how much I&I treatment they have been through so far."],
      shuffle=False, tier="support")
def h11(env, a, rng):
    st = state(env, a)
    return Spec(y=st["segment"], options=list(SEGMENTS), stratum=stratum_state(env, a, st), ctx=NO_STATE)


# ---- I. Sequence continuation ----------------------------------------------------------------------------
@task("I1", "I", "Continue the patient timeline", "patient", "GEN",
      ["Write the next line of this patient's timeline, starting with the number of days after index.",
       "Next timeline line:",
       "Continue the timeline with the patient's next encounter."], views=("patient_only",), tier="support")
def i1(env, a, rng):
    p = env.store.patients[a.pid]
    nxt = next((c for c in p.dx if c[0] >= a.day), None)
    if nxt is None:
        return None
    dy, hid, pos, dx, px, plan = nxt
    role = S.role_of(env.store, hid, None, pos)        # patient-only view: no HCP is singled out
    if pos == "lab":
        line = f"+{dy - a.day}d {role} | " + "; ".join(R.px_desc(c) for c in px)
    else:
        v = next((v for v in p.visits if v.day == dy and v.hid == hid), None)
        line = f"+{dy - a.day}d {role} | " + (visit_record(v) if v else
                                              f"Dx {S.dx_text(dx)} | Px " + "; ".join(f"{c} {R.px_desc(c)}" for c in px))
    return Spec(y=line, stratum=stratum_state(env, a, state(env, a)))


# ---- J. Domain knowledge (no patient data) -------------------------------------------------------------------
@task("J2", "J", "Product to class", "none", "MC",
      ["Which mechanism class does {product} belong to?", "{product}: class?",
       "What kind of agent is {product}?"], views=("none",), tier="support")
def j2(env, a, rng):
    p = rng.choice(R.ADVANCED)
    cls = R.PRODUCTS[p].cls
    others = [c for c in R.CLASSES if c != cls]
    rng.shuffle(others)
    return Spec(y=cls, options=sorted([cls] + others[:5]), params=dict(product=p), context=lambda view: "")


@task("J3", "J", "Is {product} indicated for {indication}", "none", "BIN",
      ["Is {product} indicated for {ind}?", "{product} for {ind}: indicated?",
       "Would {ind} be an approved use of {product}?"], views=("none",), tier="support")
def j3(env, a, rng):
    p, ind = rng.choice(R.ADVANCED), rng.choice(R.ALL_INDICATIONS)
    y = ind in R.PRODUCTS[p].indications
    return Spec(y=y, positive=y, params=dict(product=p, ind=ind), context=lambda view: "")


@task("J4", "J", "Biosimilar to reference product", "none", "MC",
      ["Which product is the reference for the biosimilar {product}?", "{product}: reference product?",
       "{product} is a biosimilar of which originator?"], views=("none",), tier="support")
def j4(env, a, rng):
    bios = [p for p in R.ADVANCED if R.PRODUCTS[p].reference]
    p = rng.choice(bios)
    ref = R.PRODUCTS[p].reference
    others = [x for x in R.ADVANCED if R.PRODUCTS[x].originator and x != ref]
    rng.shuffle(others)
    return Spec(y=ref, options=sorted([ref] + others[:4]), params=dict(product=p), context=lambda view: "")


# ---- the visit chain -------------------------------------------------------------------------------------------
CHAIN = ["A2", "A1", "B1", "B2", "B3", "C1"]


def chain_specs(env: Env, a: Anchor, rng: random.Random) -> list:
    """The visit outcome as a sequence of questions, each seeing the true answers before it."""
    from .base import REGISTRY
    out = [("A2", REGISTRY["A2"].fn(env, a, rng))]
    if not a.visit.tx_items():
        return out
    out.append(("A1", REGISTRY["A1"].fn(env, a, rng)))
    if new_item(a) is None:
        return out
    for tid in ("B1", "B2", "B3", "C1"):
        spec = REGISTRY[tid].fn(env, a, rng)
        if spec is not None:
            if tid == "C1":
                spec.question = "What is the status of the first pharmacy claim for this prescription?"
            out.append((tid, spec))
    return out
