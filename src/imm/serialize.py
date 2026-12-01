"""Render the prompt blocks: [CONTEXT], [HCP], [HCP_VISITS], [PATIENT], [PLAN].

Every function takes an index day `t` and a `cutoff` (t minus any data lag) and
reads only claims dated before the cutoff. Nothing here knows about tasks.
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import median

from . import reference as R
from .store import Store, Visit, age_band, as_date, month_label

VIEWS = ["full", "no_exemplars", "patient_only", "summary_dropout", "name_dropout"]
TAG_TEXT = {"START": "NEW", "SWITCH": "SWITCH", "RENEW": "RENEW", "DOSE-UP": "DOSE-UP", "ADMIN": "ADMIN",
            "START-CONV": "NEW", "BURST": ""}


@dataclass
class View:
    name: str = "full"
    lag: int = 0                 # days of missing recent data
    k: int = 8                   # example visits
    seed: int = 0
    show_state: bool = True      # family H hides the state line

    @property
    def show_hcp(self):
        return self.name != "patient_only"

    @property
    def show_exemplars(self):
        return self.name not in ("patient_only", "no_exemplars") and self.k > 0


class Namer:
    """Brand (molecule; class; route) on first mention, brand alone after; attributes under name dropout."""

    def __init__(self, dropout: bool = False):
        self.dropout, self.seen = dropout, set()

    def __call__(self, product: str) -> str:
        prod = R.PRODUCTS[product]
        if prod.kind != "advanced":
            return product
        if self.dropout:
            return f"[{prod.attributes}{'' if prod.originator else ', biosimilar'}]"
        if product in self.seen:
            return product
        self.seen.add(product)
        return prod.descriptor


def pct(n, d):
    return f"{round(100 * n / d)}%" if d else "0%"


def share_line(counter: Counter, top: int = 7) -> str:
    total = sum(counter.values())
    items = counter.most_common()
    head, tail = items[:top], sum(c for _, c in items[top:])
    parts = [f"{k} {pct(c, total)}" for k, c in head]
    if tail:
        parts.append(f"other {pct(tail, total)}")
    return " | ".join(parts) if parts else "none"


# ---- HCP ----------------------------------------------------------------------
def hcp_summary(store: Store, hid: str, t: int, cutoff: int | None = None) -> dict:
    """Aggregate the HCP's decision visits in the 12 months before t. Returns named lines plus raw stats."""
    cutoff = t if cutoff is None else cutoff
    visits = [v for v in store.hcp_window(hid, t) if v.seen < cutoff]
    row = store.hcp[hid]
    pts = {}
    for v in visits:
        pts.setdefault(v.pid, v)
    ind_mix = Counter(v.ind_obs for v in pts.values())
    ages = Counter()
    for pid in pts:
        age = as_date(t).year - store.patients[pid].birth_year
        ages["<40" if age < 40 else "40-64" if age < 65 else "65+"] += 1
    payers = Counter(store.plan[v.plan]["payer_type"] for v in pts.values())
    starts = [i for v in visits for i in v.adv_items() if i.tag == "START" and i.seen < cutoff]
    switches = [i for v in visits for i in v.adv_items() if i.tag == "SWITCH" and i.seen < cutoff]
    new = starts + switches
    by_pt = defaultdict(list)
    for v in visits:
        by_pt[v.pid].append(v.day)
    gaps = [b - a for ds in by_pt.values() for a, b in zip(ds, ds[1:])]
    cls = lambda items: Counter(R.PRODUCTS[i.product].cls for i in items)
    start_cls, switch_cls = cls(starts), cls(switches)
    top = Counter(i.product for i in new)
    ada = [i for i in new if R.PRODUCTS[i.product].molecule == "adalimumab"]
    route = Counter({"SC": "self-injected", "oral": "oral", "IV": "in-office infusion"}[R.PRODUCTS[i.product].route]
                    for i in new)
    conv_starts = Counter(i.product for v in visits for i in v.items if i.tag == "START-CONV" and i.seen < cutoff)
    on_adv = len({pid for pid, v in pts.items() if v.stage == "on_adv"} | {v.pid for v in visits for i in v.adv_items()
                 if i.tag in ("START", "SWITCH") and i.seen < cutoff})
    attempts = [i for i in new if i.status and i.attempt < cutoff]
    rej = sum(1 for i in attempts if i.status == "REJECTED")
    by_payer = defaultdict(lambda: [0, 0])
    for v in visits:
        for i in v.adv_items():
            if i.tag in ("START", "SWITCH") and i.status and i.attempt < cutoff:
                b = by_payer[store.plan[v.plan]["payer_type"]]
                b[0] += i.status == "REJECTED"; b[1] += 1
    # adoption of products launched inside the data window: first prescription ever, before the cutoff
    inds = R.SPECIALTY_INDICATIONS[row["specialty"]]
    adopt = []
    all_before = store.hcp_visits[hid]
    for name in R.ADVANCED:
        prod = R.PRODUCTS[name]
        if prod.launch.toordinal() <= store.data_start or prod.launch.toordinal() >= cutoff:
            continue
        if not set(prod.indications) & set(inds):
            continue
        first = next((v.day for v in all_before if v.seen < cutoff
                      and any(i.product == name and i.seen < cutoff for i in v.items)), None)
        adopt.append((name, first))
    recent = [i for v in visits if v.day >= t - 90 for i in v.adv_items() if i.tag in ("START", "SWITCH") and i.seen < cutoff]
    earlier = [i for v in visits if v.day < t - 90 for i in v.adv_items() if i.tag in ("START", "SWITCH") and i.seen < cutoff]
    trend = []
    rc, ec = cls(recent), cls(earlier)
    for c, _ in (start_cls + switch_cls).most_common(2):
        delta = round(100 * rc[c] / max(len(recent), 1)) - round(100 * ec[c] / max(len(earlier), 1))
        trend.append(f"{c} share {delta:+d} pts")
    trend.append(f"new advanced Rx per month {len(recent) / 3:.1f} vs {len(earlier) / 9:.1f}")

    head = (f"{hid} | {row['specialty']} | {row['credential']} | graduated {row['grad_decade']} | {row['setting']}"
            f"{', ' + row['group_size'] + ' HCPs' if row['group_size'] not in ('', '1') else ''}"
            f"{' | health-system affiliated' if row['health_system'] in (True, 'True') else ''}"
            f" | {row['state']}, {row['urbanicity']}")
    lines = {
        "PANEL 12m": f"{len(pts)} I&I patients | {share_line(ind_mix)} | age {share_line(ages)} | {share_line(payers)}",
        "ACTIVITY 12m": (f"{len(visits)} decision visits | {len(starts)} advanced starts | {len(switches)} advanced switches"
                         f" | median return {int(median(gaps))}d" if gaps else f"{len(visits)} decision visits"),
        "STARTS by class": share_line(start_cls),
        "SWITCHES to class": share_line(switch_cls),
        "TOP PRODUCTS (starts + switches)": " | ".join(f"{k} {c}" for k, c in top.most_common(5)) or "none",
        "BIOSIMILAR": (f"{pct(sum(1 for i in ada if not R.PRODUCTS[i.product].originator), len(ada))} of adalimumab starts"
                       if ada else "no adalimumab starts"),
        "ROUTE": share_line(route),
        "CONVENTIONAL": (f"most used {conv_starts.most_common(1)[0][0]} "
                         f"({pct(conv_starts.most_common(1)[0][1], sum(conv_starts.values()))} of conventional starts)"
                         if conv_starts else "no conventional starts"),
        "ADVANCED SHARE": f"{pct(min(on_adv, len(pts)), len(pts))} of panel on advanced therapy",
        "ACCESS": (f"first claim rejected {pct(rej, len(attempts))}"
                   + (" (" + ", ".join(f"{k} {pct(a, n)}" for k, (a, n) in sorted(by_payer.items()) if n >= 5) + ")"
                      if any(n >= 5 for _, n in by_payer.values()) else "")) if attempts else "no new advanced claims",
        "ADOPTION": " | ".join(f"{n} first Rx {month_label(f)}" if f else f"{n} never" for n, f in adopt) or "no recent launches in scope",
        "TREND last 3m vs prior 9m": " | ".join(trend),
    }
    stats = dict(n_visits=len(visits), n_patients=len(pts), n_starts=len(starts), n_switches=len(switches),
                 start_cls=dict(start_cls), switch_cls=dict(switch_cls), new_cls=dict(cls(new)), top=dict(top),
                 adopt=dict(adopt), specialty=row["specialty"], new_products=dict(top),
                 adv_share=min(on_adv, len(pts)) / max(len(pts), 1), rej_rate=rej / max(len(attempts), 1))
    return dict(head=head, lines=lines, stats=stats, visits=visits)


def render_hcp(summary: dict, namer: Namer, view: View, hide: tuple = (), label: str = "HCP",
               hide_head: bool = False) -> str:
    rng = random.Random(view.seed)
    keys = [k for k in summary["lines"] if k not in hide]
    if view.name == "summary_dropout":
        drop = set(rng.sample(keys, k=int(len(keys) * rng.uniform(0.3, 0.5))))
        keys = [k for k in keys if k not in drop]
    head = summary["head"]
    if hide_head:
        head = head.split(" | ")[0] + " | (profile fields hidden)"
    out = [f"[{label}] {head}"]
    for k in keys:
        text = summary["lines"][k]
        if view.name == "name_dropout":
            for name in R.ADVANCED:
                if name in text:
                    text = text.replace(name, namer(name))
        out.append(f"{k}: {text}")
    return "\n".join(out)


ACTION_WORD = {"START": "START-ADV", "SWITCH": "SWITCH-ADV", "RENEW": "RENEW", "DOSE-UP": "DOSE-CHANGE",
               "ADMIN": "ADMIN", "START-CONV": "START-CONV"}


def exemplar_line(v: Visit, t: int, cutoff: int, namer: Namer) -> str:
    acts = []
    for i in v.items:
        if i.seen >= cutoff or i.tag == "BURST":
            continue
        s = f"{ACTION_WORD[i.tag]} {namer(i.product)}"
        if i.status and i.attempt < cutoff and i.kind == "advanced":
            s += f" | {i.status}"
        acts.append(s)
    burst = any(i.tag == "BURST" and i.seen < cutoff for i in v.items)
    return f"-{t - v.day}d | {v.sketch} -> {'; '.join(acts) if acts else 'NONE'}{' + steroid burst' if burst else ''}"


def render_exemplars(store: Store, summary: dict, t: int, cutoff: int, namer: Namer, view: View,
                     exclude_pid: str | None = None, like: tuple | None = None, k: int | None = None) -> str:
    """K example decision visits: half most recent, half most similar (same indication and stage)."""
    k = view.k if k is None else k
    pool = [v for v in summary["visits"] if v.pid != exclude_pid and v.seen < cutoff]
    recent = pool[-(k // 2 if like else k):][::-1]
    chosen = list(recent)
    if like:
        sim = [v for v in reversed(pool) if (v.ind_obs, v.stage) == like and v not in recent]
        informative = [v for v in sim if any(i.seen < cutoff and i.tag in ("START", "SWITCH", "START-CONV", "DOSE-UP")
                                             for i in v.items)]
        chosen += (informative + [v for v in sim if v not in informative])[: k - len(recent)]
    chosen.sort(key=lambda v: -v.day)
    head = f"[HCP_VISITS] {len(chosen)} of {len(pool)} decision visits in last 12m"
    return "\n".join([head] + [exemplar_line(v, t, cutoff, namer) for v in chosen])


# ---- patient ------------------------------------------------------------------
def role_of(store: Store, hid: str, this_hid: str | None, pos: str) -> str:
    if pos == "lab":
        return "LAB"
    if pos == "ER":
        return "VISIT ER"
    if this_hid and hid == this_hid:
        return "VISIT this-HCP"
    spec = store.hcp.get(hid, {}).get("specialty", "other")
    if spec in R.IN_SCOPE_SPECIALTIES:
        return f"VISIT {'other ' if this_hid else ''}{spec}"
    return "VISIT primary care" if spec == "Primary care" else "VISIT other"


def dx_text(codes: list) -> str:
    keep = [c for c in codes if R.DX.get(c, ("", None, "other"))[2] != "other"][:4] or codes[:2]
    return "; ".join(f"{c} {R.DX.get(c, (c,))[0]}" for c in keep)


def render_patient(store: Store, pid: str, t: int, cutoff: int, hid: str | None, namer: Namer, view: View,
                   max_lines: int = 110) -> tuple[str, dict]:
    p = store.patients[pid]
    st = store.patient_state(pid, t, hid, cutoff)
    events = []     # (day, order, is_ii, text)
    visit_idx = {(v.day, v.hid): v for v in p.visits}
    for (dy, h, pos, dx, px, plan) in p.dx:
        if dy >= cutoff:
            break
        role = role_of(store, h, hid, pos)
        v = visit_idx.get((dy, h))
        if pos == "lab":
            text = f"{role} | " + "; ".join(R.px_desc(c) for c in px)
            events.append((dy, 1, bool(R.SCREEN_PX & set(px)), text)); continue
        parts = [role, "Dx " + dx_text(dx), "Px " + "; ".join(f"{c} {R.px_desc(c)}" for c in px)]
        if v is not None:
            rx = [f"{TAG_TEXT[i.tag]} {namer(i.product)}".strip() for i in v.items if i.seen < cutoff]
            parts.append("Rx " + ("; ".join(rx) if rx else "none"))
        is_ii = v is not None or any(c in R.DX_TO_INDICATION for c in dx)
        events.append((dy, 0, is_ii, " | ".join(parts)))
    for v in p.visits:          # prescriptions written with no matching Dx claim
        if v.rx_only and v.seen < cutoff:
            rx = [f"{TAG_TEXT[i.tag]} {namer(i.product)}".strip() for i in v.items if i.seen < cutoff]
            if rx:
                who = "this-HCP" if v.hid == hid else store.hcp[v.hid]["specialty"]
                events.append((v.day, 0, True, f"RX {who} | Rx " + "; ".join(rx)))
    # fills: one line per run of paid fills, plus a line for each rejected or reversed claim
    runs: dict = {}
    for r in p.rx:
        if r["day"] >= cutoff:
            break
        prod = R.PRODUCTS[r["product"]]
        if r["status"] != "PAID":
            if prod.kind == "advanced":
                events.append((r["day"], 2, True, f"CLAIM {namer(r['product'])} | {r['status']}"))
            continue
        run = runs.get(r["product"])
        if run and r["day"] - run["last"] <= r["ds"] + 60:
            run["gap"] = max(run["gap"], r["day"] - (run["last"] + run["ds"])); run["last"] = r["day"]; run["n"] += 1
        else:
            if run:
                events.append(_run_event(run, namer, t))
            runs[r["product"]] = dict(product=r["product"], first=r["day"], last=r["day"], n=1, gap=0, ds=r["ds"],
                                      kind=prod.kind)
    events += [_run_event(run, namer, t) for run in runs.values()]
    # truncation: non-I&I events older than 12 months roll up into one line; then a hard cap on lines
    old = [e for e in events if not e[2] and e[0] < t - 365]
    events = [e for e in events if e[2] or e[0] >= t - 365]
    events.sort(key=lambda e: (e[0], e[1]))
    omitted = 0
    if len(events) > max_lines:
        non_ii = [e for e in events if not e[2]]
        drop = set(map(id, non_ii[: len(events) - max_lines]))
        events = [e for e in events if id(e) not in drop]
        omitted = max(0, len(events) - max_lines)
        events = events[-max_lines:]
    seen = f"first seen -{t - p.first_claim}d" if 0 < p.first_claim < cutoff else "no claims before index"
    head = f"[PATIENT] {pid} | {p.sex} | {age_band(p.birth_year, t)} | {p.state} | {seen}"
    out = [head, "TIMELINE (days before index, oldest first)"]
    if omitted:
        out.append(f"({omitted} earlier lines omitted)")
    if old:
        out.append(f"COMORBID HISTORY: {len(old)} non-I&I events more than 12 months ago")
    out += [f"-{t - dy}d {text}" for (dy, _, _, text) in events]
    if view.show_state:
        out.append(state_line(st, t, hid, namer))
    return "\n".join(out), st


def _run_event(run: dict, namer: Namer, t: int):
    text = f"FILLS {namer(run['product'])} x{run['n']}"
    if run["n"] > 1:
        text += f", last -{t - run['last']}d, longest gap {max(run['gap'], 0)}d"
    return (run["first"], 2, run["kind"] != "other", text)


def state_line(st: dict, t: int, hid: str | None, namer: Namer) -> str:
    cur = st["current"]
    parts = [f"{st['indication']}, first Dx -{t - min(st['first_dx'].values())}d" if st["first_dx"] else "no I&I Dx yet"]
    if len(st["indications"]) > 1:
        parts[0] += f" (also {', '.join(st['indications'][1:])})"
    if cur:
        parts.append(f"on {namer(cur['product'])} since -{t - cur['since']}d, {cur['n_fills']} fills, "
                     f"last -{t - cur['last']}d, PDC-180d {cur['pdc']:.2f}")
    else:
        parts.append("no current advanced therapy")
    parts.append("prior advanced: " + (", ".join(st["prior"]) if st["prior"] else "none"))
    parts.append("conventional: " + (", ".join(st["conv"]) if st["conv"] else "none"))
    parts.append(f"steroid bursts 12m: {st['bursts']}")
    if st.get("last_screen"):
        parts.append(f"TB/hepatitis screen -{t - st['last_screen']}d")
    if hid:
        parts.append(f"this HCP: {st['hcp_visits']} prior visits" +
                     (f", last -{t - st['hcp_last']}d" if st["hcp_last"] else ""))
    parts.append("other I&I HCPs: " + (", ".join(st["other_hcps"]) if st.get("other_hcps") else "none"))
    return "STATE at index: " + " | ".join(parts)


# ---- plan and context -----------------------------------------------------------
def render_plan(store: Store, plan_id: str | None, t: int, cutoff: int, indication: str, namer: Namer) -> str:
    if not plan_id:
        return "[PLAN] unknown"
    row = store.plan[plan_id]
    rates = store.plan_paid_rates(plan_id, cutoff, indication)
    head = f"[PLAN] {plan_id} | {row['payer_type']} | {row['pbm']} | first-claim paid rate, last 12m, {indication} advanced therapies"
    if not rates:
        return head + "\ninsufficient claim history for this plan"
    body = " | ".join(f"{namer(k)} {round(100 * r)}%" for k, (r, n) in sorted(rates.items(), key=lambda x: -x[1][1]))
    return head + "\n" + body


def render_context(store: Store, t: int, view: View, specialty: str | None, namer: Namer) -> str:
    complete = "index-1d" if view.lag == 0 else f"index-{view.lag}d"
    line = f"[CONTEXT]\nindex: {month_label(t)} | data complete through: {complete}"
    if specialty:
        line += f" | scope: {specialty}"
        inds = set(R.SPECIALTY_INDICATIONS[specialty])
        recent = [n for n in R.ADVANCED if 0 <= t - R.PRODUCTS[n].launch.toordinal() <= 365
                  and set(R.PRODUCTS[n].indications) & inds]
        if recent:
            line += "\nlaunched in last 12 months: " + ", ".join(namer(n) for n in recent)
    return line


# ---- assembled context ----------------------------------------------------------
def build_context(store: Store, t: int, view: View, hid: str | None = None, pid: str | None = None,
                  hide_hcp_lines: tuple = (), hide_head: bool = False, k: int | None = None,
                  hide_scope: bool = False, hcp_block_hid: str | None = None) -> tuple[str, dict]:
    """Assemble the blocks for one anchor. Returns (text, info) where info carries state for label code."""
    cutoff = t - view.lag
    namer = Namer(dropout=view.name == "name_dropout")
    blocks, info = [], {}
    spec = store.hcp[hid]["specialty"] if hid else None
    blocks.append(render_context(store, t, view, None if hide_scope else spec, namer))
    summary = None
    if hid:
        # hcp_block_hid swaps in another HCP's blocks while the patient timeline keeps its true roles
        summary = hcp_summary(store, hcp_block_hid or hid, t, cutoff)
        info["hcp"] = summary["stats"]
    st = store.patient_state(pid, t, hid, cutoff) if pid else None
    if hid and view.show_hcp:
        blocks.append(render_hcp(summary, namer, view, hide=hide_hcp_lines, hide_head=hide_head))
        if view.show_exemplars:
            like = (st["indication"], st["stage"]) if st else None
            blocks.append(render_exemplars(store, summary, t, cutoff, namer, view, exclude_pid=pid, like=like, k=k))
    if pid:
        text, st = render_patient(store, pid, t, cutoff, hid if view.show_hcp else None, namer, view)
        blocks.append(text)
        blocks.append(render_plan(store, st["plan"], t, cutoff, st["indication"], namer))
        info["state"] = st
    info["namer"] = namer
    text = "\n\n".join(blocks)
    if namer.dropout:
        text = mask_names(text)
    return text, info


def mask_names(text: str) -> str:
    """Name dropout: no advanced brand or molecule name survives anywhere in the context."""
    for name in sorted(R.ADVANCED, key=len, reverse=True):
        prod = R.PRODUCTS[name]
        text = text.replace(name, f"[{prod.attributes}{'' if prod.originator else ', biosimilar'}]")
    for mol, cls in {R.PRODUCTS[n].molecule: R.PRODUCTS[n].cls for n in R.ADVANCED}.items():
        text = text.replace(mol, f"[{cls} molecule]")
    return text
