"""Load the raw claims tables and derive the units every task is built from.

Raw rows  ->  scripts (one per rx_id)  ->  exposures  ->  decision visits with
history-only action tags. Everything attached to a visit here uses data dated on
or before that visit, so it is safe to show in any prompt whose index date is later.
Forward-looking labels live in `labels.py`, never here.
"""
from __future__ import annotations

import bisect
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd

from . import reference as R

GRACE = 60          # days after supply runs out before an episode is treated as ended
ACTIONS = ["NONE", "RENEW", "START-CONV", "START-ADV", "SWITCH-ADV", "DOSE-CHANGE", "ADMIN"]
PRECEDENCE = ["SWITCH-ADV", "START-ADV", "START-CONV", "DOSE-CHANGE", "ADMIN", "RENEW", "NONE"]


def day(x) -> int:
    return pd.Timestamp(x).date().toordinal() if not isinstance(x, date) else x.toordinal()


def as_date(n: int) -> date:
    return date.fromordinal(n)


def month_label(n: int) -> str:
    dt = as_date(n)
    return f"{dt.year}-{dt.month:02d}"


def age_band(birth_year: int, n: int) -> str:
    age = as_date(n).year - birth_year
    if age < 20:
        return "18-19"
    lo = (age // 5) * 5
    return f"{lo}-{lo + 4}" if age < 85 else "85+"


@dataclass
class Script:
    """One prescription (rx_id). `seen` is the first day any claim for it exists."""
    rx_id: str
    pid: str
    hid: str
    written: int
    product: str
    min_fill: int
    attempt: int             # service day of the first claim row
    status: str              # status of that first row
    paid: int | None         # first PAID day of the original fill, if any
    ratio: float             # qty per day, used to detect dose changes
    plan: str

    @property
    def seen(self) -> int:
        return self.attempt


@dataclass
class Item:
    """One treatment action inside a decision visit."""
    product: str
    kind: str
    tag: str                 # START | SWITCH | RENEW | DOSE-UP | ADMIN | START-CONV | BURST
    seen: int                # first day this item is visible in claims
    status: str | None = None
    attempt: int | None = None
    paid: int | None = None
    biosim_conv: bool = False
    rx_id: str | None = None


@dataclass
class Visit:
    pid: str
    hid: str
    day: int
    dx: list
    px: list
    plan: str
    rx_only: bool
    items: list = field(default_factory=list)
    action: str = "NONE"
    sketch: str = ""         # one-line patient description as of this visit (history only)
    indication: str = ""
    stage: str = ""          # naive | on_adv | lapsed
    ind_obs: str = ""        # indication including this visit's own diagnoses (for display of past visits only)
    new_dx: bool = False

    @property
    def seen(self) -> int:
        """First day the visit exists in claims. A prescription with no Dx claim appears with its first Rx claim."""
        return self.day if not self.rx_only else min((i.seen for i in self.items), default=self.day)

    def adv_items(self):
        return [i for i in self.items if i.kind == "advanced"]

    def tx_items(self):
        return [i for i in self.items if i.kind in ("advanced", "conventional")]


@dataclass
class PatientData:
    pid: str
    sex: str
    birth_year: int
    state: str
    dx: list = field(default_factory=list)        # (day, hid, pos, [dx], [px], plan)
    rx: list = field(default_factory=list)        # raw rows as dicts, by service day
    scripts: dict = field(default_factory=dict)
    expo: list = field(default_factory=list)      # (day, product, days_supply, ratio) paid fills + admins
    visits: list = field(default_factory=list)    # decision visits with in-scope HCPs
    last_claim: int = 0
    first_claim: int = 0


class Store:
    def __init__(self, data_dir: str | Path, cutoff: int | None = None):
        """`cutoff` drops every claim dated on or after that day; the leakage test uses it."""
        self.cutoff = cutoff
        d = Path(data_dir)
        hcp = pd.read_csv(d / "hcp.csv", keep_default_na=False)
        self.hcp = {r.hcp_id: r._asdict() for r in hcp.itertuples(index=False)}
        self.in_scope = {h for h, r in self.hcp.items() if r["specialty"] in R.IN_SCOPE_SPECIALTIES}
        self.plan = {r.plan_id: r._asdict() for r in pd.read_csv(d / "plan.csv").itertuples(index=False)}
        self.patients: dict[str, PatientData] = {
            r.patient_id: PatientData(r.patient_id, r.sex, int(r.birth_year), r.state)
            for r in pd.read_csv(d / "patient.csv").itertuples(index=False)}
        self._load_claims(d)
        self._derive()

    # ---- loading ---------------------------------------------------------------
    def _load_claims(self, d: Path):
        dx = pd.read_csv(d / "dx_claims.csv", keep_default_na=False)
        dx["day"] = pd.to_datetime(dx.service_dt).map(lambda x: x.date().toordinal())
        self.data_start = int(dx.day.min())
        if self.cutoff is not None:
            dx = dx[dx.day < self.cutoff]
        for r in dx.sort_values(["patient_id", "day"]).itertuples(index=False):
            self.patients[r.patient_id].dx.append(
                (r.day, r.hcp_id, r.pos, [c for c in r.dx_codes.split(";") if c],
                 [c for c in r.px_codes.split(";") if c], r.plan_id))
        rx = pd.read_csv(d / "rx_claims.csv", keep_default_na=False)
        rx["day"] = pd.to_datetime(rx.service_dt).map(lambda x: x.date().toordinal())
        rx["wday"] = pd.to_datetime(rx.rx_written_dt).map(lambda x: x.date().toordinal())
        self.data_start = min(self.data_start, int(rx.day.min()))
        if self.cutoff is not None:
            rx = rx[rx.day < self.cutoff]
        for r in rx.sort_values(["patient_id", "day", "claim_id"]).itertuples(index=False):
            self.patients[r.patient_id].rx.append(dict(
                day=r.day, written=r.wday, hid=r.hcp_id, product=r.product, fill=int(r.fill_nbr), status=r.status,
                ds=int(r.days_supply), qty=float(r.qty), rx_id=r.rx_id, plan=r.plan_id, channel=r.channel))
        self.data_end = int(max(dx.day.max(), rx.day.max()))

    # ---- derivation ------------------------------------------------------------
    def _derive(self):
        self.hcp_visits: dict[str, list[Visit]] = defaultdict(list)
        self.plan_attempts: dict[str, list] = defaultdict(list)   # plan -> (attempt day, product, status)
        for p in self.patients.values():
            self._derive_patient(p)
        for v in self.hcp_visits.values():
            v.sort(key=lambda x: x.day)
        self.hcp_days = {h: [v.day for v in vs] for h, vs in self.hcp_visits.items()}
        self.hcp_paid: dict[str, list] = defaultdict(list)          # hid -> (day, product) for every paid fill
        for p in self.patients.values():
            for r in p.rx:
                if r["status"] == "PAID" and r["hid"] in self.in_scope:
                    self.hcp_paid[r["hid"]].append((r["day"], r["product"]))
        for a in self.hcp_paid.values():
            a.sort()
        for a in self.plan_attempts.values():
            a.sort()

    def _derive_patient(self, p: PatientData):
        days = [x[0] for x in p.dx] + [r["day"] for r in p.rx]
        if not days:
            return
        p.first_claim, p.last_claim = min(days), max(days)
        # scripts
        by_rx = defaultdict(list)
        for r in p.rx:
            by_rx[r["rx_id"]].append(r)
        for rx_id, rows in by_rx.items():
            first = rows[0]
            mf = min(r["fill"] for r in rows)
            paid0 = [r["day"] for r in rows if r["status"] == "PAID" and r["fill"] == mf]
            p.scripts[rx_id] = Script(rx_id, p.pid, first["hid"], first["written"], first["product"], mf,
                                      first["day"], first["status"], paid0[0] if paid0 else None,
                                      first["qty"] / max(first["ds"], 1), first["plan"])
        # exposures: paid fills plus medical-benefit administrations
        for r in p.rx:
            if r["status"] == "PAID":
                p.expo.append((r["day"], r["product"], r["ds"], r["qty"] / max(r["ds"], 1)))
        for (dy, hid, pos, dx, px, plan) in p.dx:
            for c in px:
                if c in R.HCPCS_TO_PRODUCT:
                    prod = R.HCPCS_TO_PRODUCT[c]
                    p.expo.append((dy, prod, R.PRODUCTS[prod].days_supply, 1.0))
        p.expo.sort()
        # decision visits: Dx claims with an in-scope HCP, plus prescriptions written that day
        slots: dict[tuple, Visit] = {}
        for (dy, hid, pos, dx, px, plan) in p.dx:
            if hid in self.in_scope:
                v = slots.setdefault((dy, hid), Visit(p.pid, hid, dy, [], [], plan, rx_only=False))
                v.dx += [c for c in dx if c not in v.dx]
                v.px += [c for c in px if c not in v.px]
        new_scripts = defaultdict(list)
        for s in p.scripts.values():
            if s.min_fill == 0 and s.hid in self.in_scope and s.written >= self.data_start:
                new_scripts[(s.written, s.hid)].append(s)
        for key, scripts in new_scripts.items():
            if key not in slots:
                slots[key] = Visit(p.pid, key[1], key[0], [], [], scripts[0].plan, rx_only=True)
        seen_dx3: set = set()
        dx_ptr = 0
        all_dx = sorted(p.dx)
        for key in sorted(slots):
            v = slots[key]
            t = v.day
            while dx_ptr < len(all_dx) and all_dx[dx_ptr][0] < t:
                seen_dx3.update(c[:3] for c in all_dx[dx_ptr][3]); dx_ptr += 1
            v.new_dx = any(c[:3] not in seen_dx3 for c in v.dx)
            mol = self.exposure_by_molecule(p, t)
            for c in v.px:                                   # administrations
                if c in R.HCPCS_TO_PRODUCT:
                    v.items.append(self._tag(R.HCPCS_TO_PRODUCT[c], mol, t, admin=True))
            for s in sorted(new_scripts.get(key, []), key=lambda s: s.rx_id):
                it = self._tag(s.product, mol, t, admin=False, ratio=s.ratio)
                if it is None:
                    continue
                it.seen, it.status, it.attempt, it.paid, it.rx_id = s.seen, s.status, s.attempt, s.paid, s.rx_id
                v.items.append(it)
                prod = R.PRODUCTS[s.product]
                if prod.kind == "advanced" and it.tag in ("START", "SWITCH"):
                    self.plan_attempts[s.plan].append((s.attempt, s.product, s.status))
            v.items = [i for i in v.items if i is not None]
            v.action = self._main_action(v)
            st = self.patient_state(p.pid, t, v.hid, light=True)
            v.indication, v.stage, v.sketch = st["indication"], st["stage"], st["sketch"]
            v.ind_obs = v.indication
            if v.indication == "unknown":
                v.ind_obs = next((R.DX_TO_INDICATION[c] for c in v.dx if c in R.DX_TO_INDICATION), "unknown")
                v.sketch = v.sketch.replace(", unknown,", f", {v.ind_obs},", 1)
            v.sketch = v.sketch.replace("unknown payer", self.plan[v.plan]["payer_type"])   # the visit's own plan
            p.visits.append(v)
            self.hcp_visits[v.hid].append(v)

    def _tag(self, product: str, mol: dict, t: int, admin: bool, ratio: float = 1.0) -> Item | None:
        prod = R.PRODUCTS[product]
        if prod.kind == "other":
            return None
        if prod.kind == "steroid":
            return Item(product, "steroid", "BURST", t)
        m = mol.get(prod.molecule)
        recent = m is not None and m["last"] >= t - 365
        if prod.kind == "conventional":
            return Item(product, "conventional", "RENEW" if recent else "START-CONV", t)
        if recent:
            tag = "ADMIN" if admin else ("DOSE-UP" if ratio > m["ratio"] * 1.2 else "RENEW")
            return Item(product, "advanced", tag, t, biosim_conv=(m["product"] != product))
        others = [k for k, x in mol.items() if k != prod.molecule and x["adv"] and x["end"] >= t - 90]
        return Item(product, "advanced", "SWITCH" if others else "START", t)

    @staticmethod
    def _main_action(v: Visit) -> str:
        found = set()
        for i in v.items:
            if i.kind == "advanced":
                found.add({"START": "START-ADV", "SWITCH": "SWITCH-ADV", "DOSE-UP": "DOSE-CHANGE",
                           "ADMIN": "ADMIN", "RENEW": "RENEW"}[i.tag])
            elif i.kind == "conventional":
                found.add("START-CONV" if i.tag == "START-CONV" else "RENEW")
        for a in PRECEDENCE:
            if a in found:
                return a
        return "NONE"

    # ---- as-of lookups (strictly before t) -------------------------------------
    @staticmethod
    def exposure_by_molecule(p: PatientData, t: int, cutoff: int | None = None) -> dict:
        """molecule -> summary of exposure dated before t."""
        cutoff = t if cutoff is None else cutoff
        out: dict = {}
        for (dy, product, ds, ratio) in p.expo:
            if dy >= cutoff:
                break
            prod = R.PRODUCTS[product]
            if prod.kind == "other":
                continue
            m = out.setdefault(prod.molecule, dict(first=dy, fills=[], adv=prod.kind == "advanced", kind=prod.kind))
            m["fills"].append((dy, ds))
            m.update(last=dy, end=dy + ds, product=product, ratio=ratio)
        return out

    def patient_state(self, pid: str, t: int, hid: str | None = None, cutoff: int | None = None,
                      light: bool = False) -> dict:
        """Deterministic patient state from claims dated before `cutoff` (default t)."""
        p = self.patients[pid]
        cutoff = t if cutoff is None else cutoff
        mol = self.exposure_by_molecule(p, t, cutoff)
        inds, first_dx = [], {}
        for (dy, h, pos, dx, px, plan) in p.dx:
            if dy >= cutoff:
                break
            for c in dx:
                ind = R.DX_TO_INDICATION.get(c)
                if ind and ind not in first_dx:
                    first_dx[ind] = dy; inds.append(ind)
        adv = {k: v for k, v in mol.items() if v["adv"]}
        current = None
        live = [(v["last"], k) for k, v in adv.items() if v["end"] + GRACE >= t]
        if live:
            k = max(live)[1]
            m = adv[k]
            fills = m["fills"]
            start_i = len(fills) - 1
            while start_i > 0 and fills[start_i][0] - (fills[start_i - 1][0] + fills[start_i - 1][1]) <= GRACE:
                start_i -= 1
            epi = fills[start_i:]
            win0 = max(t - 180, epi[0][0])
            covered, upto = 0, win0
            for (dy, ds) in epi:
                a, b = max(dy, upto), min(dy + ds, t)
                if b > a:
                    covered += b - a; upto = b
            current = dict(molecule=k, product=m["product"], since=epi[0][0], n_fills=len(epi), last=m["last"],
                           end=m["end"], pdc=round(covered / max(t - win0, 1), 2), cls=R.PRODUCTS[m["product"]].cls)
        prior = [k for k in adv if not current or k != current["molecule"]]
        conv = [v["product"] for k, v in mol.items() if v["kind"] == "conventional" and v["end"] + GRACE >= t]
        bursts = sum(1 for (dy, product, ds, _) in p.expo
                     if t - 365 <= dy < cutoff and R.PRODUCTS[product].kind == "steroid")
        n_adv = len(adv)
        segment = ("untreated" if not mol else "conventional only") if n_adv == 0 else \
            {1: "first advanced", 2: "second advanced"}.get(n_adv, "third or later advanced")
        stage = "on_adv" if current else ("lapsed" if prior else "naive")
        indication = inds[0] if inds else "unknown"
        sex_age = f"{p.sex} {age_band(p.birth_year, t)}"
        if current:
            mo = max(1, (t - current["since"]) // 30)
            stage_txt = f"on {current['product']} {mo} mo"
        elif prior:
            stage_txt = f"off advanced therapy, {len(prior)} prior"
        else:
            stage_txt = "advanced-naive" + (f", on {conv[0]}" if conv else "")
        payer = self.plan_asof(p, cutoff)
        sketch = f"{sex_age}, {indication}, {self.plan[payer]['payer_type'] if payer else 'unknown payer'}, {stage_txt}"
        st = dict(indication=indication, indications=inds, first_dx=first_dx, current=current, prior=prior,
                  conv=conv, bursts=bursts, segment=segment, stage=stage, sketch=sketch, plan=payer,
                  n_adv=n_adv, molecules=mol)
        if light:
            return st
        screens = [dy for (dy, h, pos, dx, px, plan) in p.dx if dy < cutoff and R.SCREEN_PX & set(px)]
        st["last_screen"] = screens[-1] if screens and screens[-1] >= t - 365 else None
        mine = [v for v in p.visits if v.seen < cutoff and v.hid == hid] if hid else []
        st["hcp_visits"] = len(mine)
        st["hcp_last"] = mine[-1].day if mine else None
        others = {v.hid for v in p.visits if t - 365 <= v.day and v.seen < cutoff and v.hid != hid}
        st["other_hcps"] = sorted({self.hcp[h]["specialty"] for h in others})
        return st

    def plan_asof(self, p: PatientData, cutoff: int) -> str | None:
        best = None
        for (dy, h, pos, dx, px, plan) in p.dx:
            if dy >= cutoff:
                break
            best = plan
        return best

    def hcp_window(self, hid: str, t: int, lookback: int = 365) -> list[Visit]:
        days = self.hcp_days.get(hid, [])
        lo, hi = bisect.bisect_left(days, t - lookback), bisect.bisect_left(days, t)
        return self.hcp_visits[hid][lo:hi]

    def plan_paid_rates(self, plan: str, t: int, indication: str, lookback: int = 365, min_n: int = 3) -> dict:
        """First-claim paid rate by product for one plan. The methods doc proposes 180 days and n >= 5 on real data."""
        rows = self.plan_attempts.get(plan, [])
        lo, hi = bisect.bisect_left(rows, (t - lookback,)), bisect.bisect_left(rows, (t,))
        agg = defaultdict(lambda: [0, 0])
        for (dy, product, status) in rows[lo:hi]:
            if indication in R.PRODUCTS[product].indications:
                agg[product][0] += status == "PAID"; agg[product][1] += 1
        return {k: (a / n, n) for k, (a, n) in agg.items() if n >= min_n}
