"""Synthetic LAAD-style claims generator.

Everything written here is invented. The simulator gives each HCP hidden
preferences (how readily they start advanced therapy, which classes they favour,
how fast they adopt launches) and each plan a hidden formulary, so that the
downstream tasks contain real HCP and payer signal to learn.

Usage:  python -m imm.synth.generate --out data/dummy --hcps 150 --patients 4000
"""
from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .. import reference as R

START = date(2023, 1, 1)
END = date(2026, 9, 30)
STATES = ["PA", "NJ", "NY", "OH", "TX", "FL", "CA", "IL"]
CLASS_BASE = {"TNFi": 3.0, "IL-17": 2.0, "IL-23": 2.0, "IL-12/23": 1.0, "IL-6": 1.0, "JAK": 1.5,
              "T-cell costim": 0.7, "IL-4/13": 3.0, "IL-13": 1.0, "Integrin": 1.5, "S1P": 0.6,
              "TYK2": 0.8, "PDE4": 1.2}
IND_WEIGHTS = {"Rheumatology": [0.6, 0.25, 0.15], "Dermatology": [0.45, 0.4, 0.15],
               "Gastroenterology": [0.5, 0.5]}


def d(days: float) -> timedelta:
    return timedelta(days=int(round(days)))


def ndc_for(product: str) -> str:
    return str(int(hashlib.md5(product.encode()).hexdigest()[:12], 16))[:11].zfill(11)


@dataclass
class Hcp:
    hcp_id: str
    specialty: str
    row: dict
    aggr: float = 0.5
    switchy: float = 0.4
    biosim: float = 0.5
    adopt_lag: float = 200.0
    return_days: float = 85.0
    volume: float = 1.0
    class_pref: dict = field(default_factory=dict)   # indication -> {class: weight}
    prod_pref: dict = field(default_factory=dict)    # product -> weight


@dataclass
class Plan:
    plan_id: str
    payer_type: str
    pbm: str
    paid: dict   # product -> probability the first claim is paid


class Sim:
    def __init__(self, n_hcp: int, n_patients: int, seed: int):
        self.rng = np.random.default_rng(seed)
        self.n_hcp, self.n_patients = n_hcp, n_patients
        self.dx_rows: list[dict] = []
        self.rx_rows: list[dict] = []
        self._claim = 0
        self._rx = 0

    # ---- entities --------------------------------------------------------------
    def make_hcps(self):
        rng = self.rng
        self.hcps: list[Hcp] = []
        specs = rng.choice(R.IN_SCOPE_SPECIALTIES, size=self.n_hcp, p=[0.35, 0.35, 0.30])
        for i, spec in enumerate(specs):
            setting = rng.choice(["private group", "academic", "hospital", "solo"], p=[0.55, 0.15, 0.2, 0.1])
            row = dict(
                hcp_id=f"H{i + 1:04d}", specialty=spec,
                credential=rng.choice(["MD", "NP", "PA"], p=[0.8, 0.12, 0.08]),
                grad_decade=rng.choice(["1980s", "1990s", "2000s", "2010s"], p=[0.1, 0.25, 0.35, 0.3]),
                setting=setting,
                group_size="1" if setting == "solo" else rng.choice(["2-5", "6-10", "11+"]),
                health_system=bool(setting in ("academic", "hospital") or rng.random() < 0.3),
                state=rng.choice(STATES), urbanicity=rng.choice(["large metro", "small metro", "rural"], p=[0.6, 0.3, 0.1]),
            )
            aggr = float(rng.beta(2.5, 2.5))
            h = Hcp(row["hcp_id"], spec, row, aggr=aggr, switchy=float(rng.beta(2, 3)),
                    biosim=float(np.clip(rng.beta(2, 2) + (0.15 if setting in ("academic", "hospital") else 0), 0.02, 0.98)),
                    adopt_lag=float(np.exp(rng.normal(np.log(260) - 1.2 * (aggr - 0.5), 0.8))),
                    return_days=float(np.clip(rng.normal(85, 15), 45, 130)),
                    volume=float(np.exp(rng.normal(0, 0.6))))
            for ind in R.SPECIALTY_INDICATIONS[spec]:
                classes = sorted({R.PRODUCTS[p].cls for p in R.advanced_for(ind)})
                base = np.array([CLASS_BASE[c] for c in classes])
                w = rng.dirichlet(4.0 * base / base.sum())
                h.class_pref[ind] = dict(zip(classes, w))
            for p in R.ADVANCED:
                h.prod_pref[p] = float(rng.gamma(2.0, 0.5))
            self.hcps.append(h)
        # out-of-scope providers that appear only as context
        self.other_rows = []
        for i in range(40):
            self.other_rows.append(dict(hcp_id=f"PCP{i + 1:03d}", specialty="Primary care", credential="MD",
                                        grad_decade="2000s", setting="private group", group_size="2-5",
                                        health_system=False, state=rng.choice(STATES), urbanicity="large metro"))
        for hid, spec in (("LAB001", "Laboratory"), ("ER001", "Emergency medicine")):
            self.other_rows.append(dict(hcp_id=hid, specialty=spec, credential="", grad_decade="", setting="hospital",
                                        group_size="", health_system=True, state="PA", urbanicity="large metro"))

    def make_plans(self, n: int = 12):
        rng = self.rng
        self.plans: list[Plan] = []
        for i in range(n):
            payer = rng.choice(["Commercial", "Medicare", "Medicaid"], p=[0.55, 0.3, 0.15])
            biosim_first = rng.random() < 0.4
            paid = {}
            for p in R.ADVANCED:
                tier = rng.choice([0.9, 0.55, 0.15], p=[0.45, 0.4, 0.15])
                prod = R.PRODUCTS[p]
                if prod.molecule in ("adalimumab", "ustekinumab"):
                    if biosim_first:
                        tier = 0.12 if prod.originator else 0.92
                    else:
                        tier = 0.85 if prod.originator else 0.6
                paid[p] = float(tier)
            self.plans.append(Plan(f"PLN{i + 1:02d}", payer, f"PBM_{rng.choice(list('ABCD'))}", paid))

    # ---- claim writers ---------------------------------------------------------
    def dx_claim(self, pid, hid, when, pos, dx, px, plan):
        if not (START <= when <= END):
            return
        self._claim += 1
        self.dx_rows.append(dict(claim_id=f"D{self._claim:08d}", patient_id=pid, hcp_id=hid, service_dt=when,
                                 pos=pos, dx_codes=";".join(dx), px_codes=";".join(px), plan_id=plan.plan_id))

    def rx_row(self, rx_id, pid, hid, written, service, product, fill, auth, qty_mult, status, plan):
        if not (START <= service <= END):
            return
        prod = R.PRODUCTS[product]
        self._claim += 1
        self.rx_rows.append(dict(
            claim_id=f"R{self._claim:08d}", rx_id=rx_id, patient_id=pid, hcp_id=hid, rx_written_dt=written,
            service_dt=service, product=product, ndc=ndc_for(product), fill_nbr=fill, auth_fill_nbr=auth,
            days_supply=prod.days_supply, qty=prod.days_supply * qty_mult, status=status, plan_id=plan.plan_id,
            pay_typ_cd=plan.payer_type[:3].upper(),
            channel="specialty" if prod.kind == "advanced" else "retail"))

    def fills(self, pid, hid, written, product, plan, adherence, first_paid: date, first_fill: int = 0,
              qty_mult: int = 1, rx_id: str | None = None) -> list[dict]:
        """Schedule the paid fills of one prescription. Returns pending fill dicts (not yet written)."""
        rng = self.rng
        prod = R.PRODUCTS[product]
        auth = {28: 5, 30: 5, 56: 3, 84: 2}.get(prod.days_supply, 0 if prod.kind == "steroid" else 2)
        if prod.kind in ("steroid",) or product == "azithromycin":
            auth = 0
        if rx_id is None:
            self._rx += 1
            rx_id = f"X{self._rx:08d}"
        out, when = [], first_paid
        for k in range(first_fill, auth + 1):
            out.append(dict(rx_id=rx_id, pid=pid, hid=hid, written=written, service=when, product=product,
                            fill=k, auth=auth, qty_mult=qty_mult, plan=plan))
            stop_p = (1 - adherence) * (0.10 if prod.kind == "advanced" else 0.05)
            if rng.random() < stop_p:
                break
            late = 0 if rng.random() < adherence else rng.integers(3, 35)
            when = when + d(prod.days_supply + late)
        return out

    def flush(self, pending: list[dict], until: date | None = None):
        """Write pending fills up to `until`; a January fill on a restricted plan may be rejected first."""
        keep = []
        for f in pending:
            if until is not None and f["service"] > until:
                continue
            keep.append(f)
        seen_jan = set()
        for f in keep:
            plan, product = f["plan"], f["product"]
            tier = plan.paid.get(product, 0.97)
            key = (f["pid"], product, f["service"].year)
            if f["service"].month == 1 and f["fill"] > 0 and key not in seen_jan and tier < 0.8:
                seen_jan.add(key)
                if self.rng.random() < 0.35:
                    self.rx_row(f["rx_id"], f["pid"], f["hid"], f["written"], f["service"], product, f["fill"],
                                f["auth"], f["qty_mult"], "REJECTED", plan)
                    f = dict(f, service=f["service"] + d(self.rng.integers(2, 11)))
            self.rx_row(f["rx_id"], f["pid"], f["hid"], f["written"], f["service"], product, f["fill"], f["auth"],
                        f["qty_mult"], "PAID", plan)

    # ---- choices ---------------------------------------------------------------
    def available(self, h: Hcp, ind: str, when: date) -> list[str]:
        out = []
        for p in R.advanced_for(ind, on=when):
            prod = R.PRODUCTS[p]
            if prod.launch > START and when < prod.launch + d(h.adopt_lag * (0.5 if not prod.originator else 1.0)):
                continue   # not yet adopted by this HCP
            out.append(p)
        return out

    def choose_adv(self, h: Hcp, ind: str, when: date, plan: Plan, age: int, tried: set, current_cls: str | None):
        cands = [p for p in self.available(h, ind, when) if R.PRODUCTS[p].molecule not in tried]
        if not cands:
            return None
        w = []
        for p in cands:
            prod = R.PRODUCTS[p]
            x = h.class_pref[ind].get(prod.cls, 0.01) * h.prod_pref[p]
            has_biosim = prod.molecule in ("adalimumab", "ustekinumab")
            if has_biosim:
                x *= (1 - h.biosim) if prod.originator else h.biosim
            x *= 0.4 + plan.paid[p]
            if prod.cls == "JAK" and age >= 65:
                x *= 0.4
            if current_cls and prod.cls == current_cls:
                x *= 0.4
            w.append(x)
        w = np.array(w)
        return str(self.rng.choice(cands, p=w / w.sum()))

    # ---- one patient -----------------------------------------------------------
    def simulate_patient(self, pid: str, h: Hcp, plan: Plan, ind: str, age0: int, severity: float,
                         adherence: float, first_visit: date, prevalent: bool, primary_dx: str):
        rng = self.rng
        indications = [ind]
        adv = None            # dict(product, pending fills, last_end)
        conv = None
        tried: set = set()
        pending_start = False
        last_screen = None
        seen_hcps = set()
        pcp = f"PCP{rng.integers(1, 41):03d}"

        def supply_end(therapy):
            if therapy is None:
                return None
            if therapy.get("iv"):
                return therapy["last_admin"] + d(56)
            fl = therapy["fills"]
            return fl[-1]["service"] + d(R.PRODUCTS[therapy["product"]].days_supply) if fl else None

        def start_rx(product, when, hid, new: bool):
            """Write a prescription; returns (therapy dict or None, outcome)."""
            prod = R.PRODUCTS[product]
            if prod.route == "IV":
                return dict(product=product, iv=True, last_admin=when, fills=[]), "ADMIN"
            p_paid = plan.paid.get(product, 0.97) if new else 0.97
            self._rx += 1
            rx_id = f"X{self._rx:08d}"
            attempt = when + d(rng.integers(0, 5))
            u = rng.random()
            auth = {28: 5, 30: 5, 56: 3, 84: 2}.get(prod.days_supply, 2)
            if u < p_paid:
                first_paid, outcome = attempt, "PAID"
            elif u < p_paid + 0.04:
                self.rx_row(rx_id, pid, hid, when, attempt, product, 0, auth, 1, "REVERSED", plan)
                first_paid, outcome = (attempt + d(rng.integers(2, 9)), "PAID") if rng.random() < 0.5 else (None, "LOST")
            else:
                self.rx_row(rx_id, pid, hid, when, attempt, product, 0, auth, 1, "REJECTED", plan)
                v = rng.random()
                if v < 0.55:
                    first_paid, outcome = attempt + d(rng.integers(3, 22)), "PAID"
                elif v < 0.80:
                    first_paid, outcome = None, "ALTERNATIVE"
                else:
                    first_paid, outcome = None, "LOST"
            if first_paid is None:
                return None, outcome
            fl = self.fills(pid, hid, when, product, plan, adherence, first_paid, rx_id=rx_id)
            return dict(product=product, fills=fl), outcome

        # prevalent patients arrive already on therapy; only their refills are observed
        t = first_visit
        if prevalent:
            if rng.random() < 0.25 + 0.4 * severity:
                p0 = self.choose_adv(h, ind, START - d(30), plan, age0, set(), None)
                if p0 and R.PRODUCTS[p0].route != "IV":
                    written = START - d(rng.integers(20, 150))
                    fl = self.fills(pid, h.hcp_id, written, p0, plan, adherence,
                                    START + d(rng.integers(0, 25)), first_fill=int(rng.integers(1, 4)))
                    adv = dict(product=p0, fills=fl)
                elif p0:
                    adv = dict(product=p0, iv=True, last_admin=t, fills=[])
            cands = R.conventional_for(ind)
            if cands and rng.random() < 0.6:
                c0 = str(rng.choice(cands))
                fl = self.fills(pid, h.hcp_id, START - d(60), c0, plan, adherence, START + d(rng.integers(0, 25)),
                                first_fill=1)
                conv = dict(product=c0, fills=fl)

        while t <= END:
            hid = h.hcp_id
            age = age0 + (t.year - START.year)
            # therapies that lapsed before today are closed out
            for name in ("adv", "conv"):
                th = adv if name == "adv" else conv
                end = supply_end(th)
                if th is not None and end is not None and end + d(60) < t:
                    self.flush(th["fills"])
                    if name == "adv":
                        tried.add(R.PRODUCTS[th["product"]].molecule)
                        adv = None
                    else:
                        conv = None
            on_adv = adv is not None
            flare_p = (0.04 + 0.12 * severity) if on_adv else ((0.08 + 0.25 * severity) if conv else (0.10 + 0.35 * severity))
            flare = rng.random() < flare_p
            dx = [primary_dx]
            for extra in indications[1:]:
                dx.append(R.PRIMARY_DX[extra][0])
            if flare:
                dx.append(R.FLARE_DX[ind])
            if (on_adv or conv) and rng.random() < 0.6:
                dx.append("Z79.899")
            if ind == "PsO" and "PsA" not in indications and rng.random() < 0.012:
                indications.append("PsA"); dx.append("L40.50")
            if ind == "axSpA" and rng.random() < 0.005:
                dx.append("H20.9")
            if on_adv and R.PRODUCTS[adv["product"]].cls == "JAK" and rng.random() < 0.01:
                dx.append("B02.9")
            if rng.random() < 0.05:
                dx.append("I10")

            px, acted, wrote = [], False, []
            first_with_h = hid not in seen_hcps
            seen_hcps.add(hid)

            def switch_to(new_product, current):
                nonlocal adv
                th, outcome = start_rx(new_product, t, hid, new=True)
                wrote.append(new_product)
                if th is not None:
                    if current is not None:
                        self.flush(current["fills"], until=t)
                        tried.add(R.PRODUCTS[current["product"]].molecule)
                    adv = th
                elif outcome == "ALTERNATIVE":
                    alt_t = t + d(rng.integers(10, 26))
                    cands = [p for p in self.available(h, ind, alt_t)
                             if R.PRODUCTS[p].molecule not in tried and p != new_product and R.PRODUCTS[p].route != "IV"]
                    if cands and alt_t <= END:
                        alt = max(cands, key=lambda p: plan.paid[p] * (0.5 + h.prod_pref[p]))
                        fl = self.fills(pid, hid, alt_t, alt, plan, adherence, alt_t + d(rng.integers(0, 4)))
                        if current is not None:
                            self.flush(current["fills"], until=alt_t)
                            tried.add(R.PRODUCTS[current["product"]].molecule)
                        adv = dict(product=alt, fills=fl)

            if on_adv:
                cur = R.PRODUCTS[adv["product"]]
                end = supply_end(adv)
                if flare and rng.random() < 0.25 + 0.5 * h.switchy:
                    new = self.choose_adv(h, ind, t, plan, age, tried | {cur.molecule}, cur.cls)
                    if new:
                        switch_to(new, adv); acted = True
                if not acted and adv.get("iv"):
                    adv["last_admin"] = t
                    px += ["96413", cur.hcpcs]
                elif not acted:
                    biosims = [p for p in self.available(h, ind, t)
                               if R.PRODUCTS[p].reference == cur.name]
                    conv_p = 0.12 * h.biosim + (0.35 if plan.paid[cur.name] < 0.3 else 0)
                    if cur.originator and biosims and rng.random() < conv_p:
                        b = str(rng.choice(biosims))
                        self.flush(adv["fills"], until=t)
                        fl = self.fills(pid, hid, t, b, plan, adherence, t + d(rng.integers(0, 4)))
                        adv = dict(product=b, fills=fl); wrote.append(b); acted = True
                    elif end is not None and end < t + d(100):
                        nxt = max(end, t)
                        mult = 2 if (flare and rng.random() < 0.3) else adv["fills"][-1]["qty_mult"] if adv["fills"] else 1
                        self.flush(adv["fills"], until=t + d(400))
                        fl = self.fills(pid, hid, t, cur.name, plan, adherence, nxt, qty_mult=mult)
                        adv = dict(product=cur.name, fills=fl); wrote.append(cur.name); acted = True
            else:
                conv_days = (t - conv["fills"][0]["service"]).days if conv and conv["fills"] else 0
                eligible = conv_days >= 90 or bool(tried) or ind in ("AD", "HS") and conv is not None
                p_start = min(0.9, h.aggr * (0.15 + 0.6 * severity) * (1.8 if flare else 0.7)) if eligible else 0.0
                if tried:
                    p_start = max(p_start, 0.45)
                if pending_start:
                    p_start = 0.85
                if rng.random() < p_start:
                    recent_screen = last_screen is not None and (t - last_screen).days < 365
                    if not recent_screen and not pending_start and rng.random() < 0.5:
                        pending_start = True          # work-up first, start at the next visit
                        last_screen = t + d(rng.integers(1, 8))
                        self.dx_claim(pid, "LAB001", last_screen, "lab", ["Z11.1"], ["86480", "87340"], plan)
                    else:
                        new = self.choose_adv(h, ind, t, plan, age, tried, None)
                        if new:
                            if not recent_screen:
                                last_screen = t + d(rng.integers(1, 8))
                                self.dx_claim(pid, "LAB001", last_screen, "lab", ["Z11.1"], ["86480", "87340"], plan)
                            if R.PRODUCTS[new].route == "IV":
                                px += ["96413", R.PRODUCTS[new].hcpcs]
                            switch_to(new, None); acted = True
                            pending_start = False
                            if conv is not None and rng.random() < 0.5:
                                self.flush(conv["fills"], until=t); conv = None
            # conventional therapy
            if conv is None and adv is None and not acted:
                cands = R.conventional_for(ind)
                if cands and rng.random() < 0.75:
                    c = "methotrexate" if ("methotrexate" in cands and rng.random() < 0.6) else str(rng.choice(cands))
                    fl = self.fills(pid, hid, t, c, plan, adherence, t + d(rng.integers(0, 4)))
                    conv = dict(product=c, fills=fl); wrote.append(c); acted = True
            elif conv is not None:
                end = supply_end(conv)
                if end is not None and end < t + d(100):
                    self.flush(conv["fills"], until=t + d(400))
                    fl = self.fills(pid, hid, t, conv["product"], plan, adherence, max(end, t))
                    conv = dict(product=conv["product"], fills=fl); wrote.append(conv["product"])
            if flare and rng.random() < 0.45:
                fl = self.fills(pid, hid, t, "prednisone", plan, 1.0, t + d(rng.integers(0, 3)))
                self.flush(fl); wrote.append("prednisone")

            # procedures
            em = "99204" if first_with_h else ("99214" if (flare or acted) else "99213")
            px.insert(0, em)
            if h.specialty == "Dermatology":
                if rng.random() < (0.2 if first_with_h else 0.05):
                    px.append("11102")
                if ind == "PsO" and rng.random() < 0.03:
                    px.append("96910")
            elif h.specialty == "Gastroenterology":
                if rng.random() < (0.3 if flare else 0.08):
                    px.append(str(rng.choice(["45378", "45380"])))
            else:
                if flare and ind in ("RA", "PsA") and rng.random() < 0.25:
                    px.append("20610")
                if rng.random() < 0.05:
                    px.append("73560")
            self.dx_claim(pid, hid, t, "office", dx, px, plan)

            # monitoring labs, primary care and ER noise
            mon = (conv and conv["product"] == "methotrexate") or (adv and R.PRODUCTS[adv["product"]].cls == "JAK")
            if mon and rng.random() < 0.5:
                self.dx_claim(pid, "LAB001", t + d(rng.integers(0, 6)), "lab", ["Z79.899"], ["85025", "80053"], plan)
            if rng.random() < 0.3:
                when = t + d(rng.integers(5, 40))
                code = str(rng.choice(["I10", "E11.9", "J06.9"]))
                self.dx_claim(pid, pcp, when, "office", [code], ["99213"], plan)
                med = {"I10": "lisinopril", "E11.9": "metformin", "J06.9": "azithromycin"}[code]
                if rng.random() < 0.5:
                    self.flush(self.fills(pid, pcp, when, med, plan, 0.9, when)[:2])
            if flare and rng.random() < 0.04 + 0.08 * severity:
                self.dx_claim(pid, "ER001", t + d(rng.integers(3, 25)), "ER", [primary_dx, R.FLARE_DX[ind]], ["99283"], plan)

            # next visit
            if adv is not None and adv.get("iv"):
                gap = 56 + rng.integers(-5, 6)
            elif acted or flare or pending_start:
                gap = rng.integers(21, 60) if pending_start else rng.integers(30, 61)
            else:
                gap = float(np.clip(h.return_days * np.exp(rng.normal(0, 0.25)), 28, 200))
            u = rng.random()
            if u < 0.03:
                break                                   # lost to follow-up
            if u < 0.05:
                same = [x for x in self.hcps if x.specialty == h.specialty and x.hcp_id != h.hcp_id]
                if same:
                    h = same[rng.integers(len(same))]   # patient changes HCP
            t = t + d(gap)
            if t.month == 1 and t.day < 20 and rng.random() < 0.04:
                plan = self.plans[rng.integers(len(self.plans))]
        for th in (adv, conv):
            if th is not None:
                self.flush(th["fills"])

    # ---- run -------------------------------------------------------------------
    def run(self):
        rng = self.rng
        self.make_hcps()
        self.make_plans()
        vol = np.array([h.volume for h in self.hcps])
        patients = []
        for i in range(self.n_patients):
            h = self.hcps[rng.choice(len(self.hcps), p=vol / vol.sum())]
            inds = R.SPECIALTY_INDICATIONS[h.specialty]
            ind = str(rng.choice(inds, p=IND_WEIGHTS[h.specialty]))
            plan = self.plans[rng.integers(len(self.plans))]
            base_age = {"RA": 58, "PsA": 50, "axSpA": 42, "PsO": 48, "AD": 36, "HS": 34, "UC": 44, "CD": 40}[ind]
            age = int(np.clip(rng.normal(base_age, 13), 18, 88))
            if plan.payer_type == "Medicare":
                age = max(age, 65)
            prevalent = rng.random() < 0.35
            first = START + d(rng.integers(0, 90)) if prevalent else date(2023, 4, 1) + d(rng.integers(0, 1090))
            pid = f"P{i + 1:06d}"
            sex = str(rng.choice(["F", "M"], p=[0.7, 0.3] if ind == "RA" else [0.5, 0.5]))
            patients.append(dict(patient_id=pid, sex=sex, birth_year=START.year - age, state=h.row["state"]))
            self.simulate_patient(pid, h, plan, ind, age, float(rng.beta(2, 3)), float(rng.beta(6, 2)), first,
                                  prevalent, str(rng.choice(R.PRIMARY_DX[ind])))
        self.patients = pd.DataFrame(patients)

    def write(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        (out / "_truth").mkdir(exist_ok=True)
        pd.DataFrame([h.row for h in self.hcps] + self.other_rows).to_csv(out / "hcp.csv", index=False)
        self.patients.to_csv(out / "patient.csv", index=False)
        pd.DataFrame([dict(plan_id=p.plan_id, payer_type=p.payer_type, pbm=p.pbm) for p in self.plans]).to_csv(
            out / "plan.csv", index=False)
        dx = pd.DataFrame(self.dx_rows).sort_values(["patient_id", "service_dt", "claim_id"])
        rx = pd.DataFrame(self.rx_rows).sort_values(["patient_id", "service_dt", "claim_id"])
        dx.to_csv(out / "dx_claims.csv", index=False)
        rx.to_csv(out / "rx_claims.csv", index=False)
        pd.DataFrame([dict(product=p.name, molecule=p.molecule, cls=p.cls, route=p.route, freq=p.freq, kind=p.kind,
                           originator=p.originator, reference=p.reference, launch=p.launch, hcpcs=p.hcpcs,
                           indications=";".join(p.indications), ndc=ndc_for(p.name))
                      for p in R.PRODUCTS.values()]).to_csv(out / "products.csv", index=False)
        # hidden simulator parameters: for debugging only, never read by the pipeline
        pd.DataFrame([dict(hcp_id=h.hcp_id, aggr=h.aggr, switchy=h.switchy, biosim=h.biosim, adopt_lag=h.adopt_lag,
                           return_days=h.return_days) for h in self.hcps]).to_csv(out / "_truth/hcp_latents.csv", index=False)
        pd.DataFrame([dict(plan_id=p.plan_id, product=k, paid_prob=v) for p in self.plans for k, v in p.paid.items()]
                     ).to_csv(out / "_truth/plan_formulary.csv", index=False)
        return dx, rx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/dummy")
    ap.add_argument("--hcps", type=int, default=150)
    ap.add_argument("--patients", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    sim = Sim(a.hcps, a.patients, a.seed)
    sim.run()
    dx, rx = sim.write(Path(a.out))
    print(f"wrote {a.out}: {len(sim.hcps)} in-scope HCPs, {len(sim.patients)} patients, "
          f"{len(dx):,} Dx claims, {len(rx):,} Rx claim rows")


if __name__ == "__main__":
    main()
