"""All 129 tasks of the methods doc, and which of them this repo implements.

Usage:  python -m imm.tasks.catalog
"""
from __future__ import annotations

CATALOG = [
    # id, name, answer type
    ("A1", "Action type of the visit", "MC"), ("A2", "Any I&I treatment written or administered", "BIN"),
    ("A3", "Any advanced therapy written or administered", "BIN"), ("A4", "A therapy new to this patient is written", "BIN"),
    ("A5", "Primary I&I indication coded", "MC"), ("A6", "Diagnosis categories coded", "MULTI"),
    ("A7", "A diagnosis new to this patient is coded", "BIN"), ("A8", "Procedure categories billed", "MULTI"),
    ("A9", "Pre-biologic screening follows the visit", "BIN"), ("A10", "Systemic steroid prescribed", "BIN"),
    ("A11", "Full visit record", "GEN"), ("A12", "Number of I&I prescriptions written", "COUNT"),
    ("A13", "Is another I&I prescription written", "BIN"),
    ("B1", "Class of the advanced therapy started or switched to", "MC"), ("B2", "Molecule within the class", "MC"),
    ("B3", "Product: originator or a specific biosimilar", "MC"), ("B4", "Product chosen, open candidate set", "MC"),
    ("B5", "Will {product} be prescribed at this visit", "BIN"), ("B6", "Will a {class} be prescribed at this visit", "BIN"),
    ("B7", "Switch type", "MC"), ("B8", "Route and benefit channel", "MC"), ("B9", "Regimen on renewal", "MC"),
    ("B10", "Originator-to-biosimilar conversion at this visit", "BIN"), ("B11", "Conventional agent chosen", "MC"),
    ("B12", "Advanced therapy written with a concomitant conventional agent", "BIN"),
    ("B13", "Will a drug described only by attributes be prescribed", "BIN"),
    ("C1", "First claim status", "MC"), ("C2", "Outcome within 30 days of a rejection", "MC"),
    ("C3", "Time from written date to first paid fill", "TIME"), ("C4", "Abandonment", "BIN"),
    ("C5", "If {product} is written, is the first claim paid", "BIN"), ("C6", "Dispensing channel of the first paid fill", "MC"),
    ("D1", "Starts a first advanced therapy within H", "BIN"), ("D2", "Switches advanced therapy within H", "BIN"),
    ("D3", "Discontinues the current advanced therapy within H", "BIN"), ("D4", "Adherent over the next 180 days", "BIN"),
    ("D5", "Next advanced class within H", "MC"), ("D6", "On {product} within H", "BIN"),
    ("D7", "Time to next visit with this HCP", "TIME"), ("D8", "Number of visits with this HCP within H", "COUNT"),
    ("D9", "Systemic steroid burst within H", "BIN"), ("D10", "I&I-related ER visit or admission within H", "BIN"),
    ("D11", "New I&I-related diagnosis within H", "MC"), ("D12", "I&I-related surgery within H", "BIN"),
    ("D13", "Seen by a different I&I specialist within H", "BIN"), ("D14", "Dose escalation within H", "BIN"),
    ("D15", "Time to next treatment change", "TIME"), ("D16", "Serious infection or zoster diagnosis within H", "BIN"),
    ("E1", "Number of advanced-therapy starts in H", "COUNT"), ("E2", "Share of {class} among new advanced prescriptions in H", "ORD"),
    ("E3", "Top class among new advanced prescriptions in H", "MC"), ("E4", "First ever prescription of {product} within H", "BIN"),
    ("E5", "Time to first prescription of a recently launched {product}", "TIME"), ("E6", "Biosimilar share of {molecule} in H", "ORD"),
    ("E7", "I&I decision-visit volume next quarter versus last", "MC"), ("E8", "Direction of {product} share among starts", "MC"),
    ("E9", "Number of switches away from {product} in H", "COUNT"), ("E10", "Number of new I&I patients in H", "COUNT"),
    ("E11", "Top three products among new advanced prescriptions in H", "RANK"), ("E12", "First-claim rejection rate in H", "ORD"),
    ("E13", "Adoption of a drug described only by attributes", "BIN"),
    ("F1", "Specialty", "MC"), ("F2", "Hidden class-share line", "ORD"), ("F3", "Class ranking for {indication} starts", "RANK"),
    ("F4", "Prescriber segment", "MC"), ("F5", "Practice setting", "MC"), ("F6", "Predominant indication of the panel", "MC"),
    ("F7", "Advanced-therapy share, from example visits alone", "ORD"),
    ("G1", "Which of two HCPs wrote this visit", "MC"), ("G2", "Which of two patients received {product} from this HCP", "MC"),
    ("G3", "Which of two matched visits ended in an advanced start", "MC"), ("G4", "Which of two first claims was rejected", "MC"),
    ("G5", "First action of the new HCP for a patient who changed HCP", "MC"), ("G6", "Is this HCP's {class} share above the peer median", "BIN"),
    ("G7", "Which of four HCPs has the most new advanced prescriptions next quarter", "MC"),
    ("H1", "Current advanced therapy at index", "MC"), ("H2", "Number of advanced molecules tried", "COUNT"),
    ("H3", "Time since the last visit with this HCP", "TIME"), ("H4", "Ever exposed to {class}", "BIN"),
    ("H5", "I&I indications in history", "MULTI"), ("H6", "Product of the most recent rejected I&I claim", "MC"),
    ("H7", "The HCP's top class over the last 12 months", "MC"), ("H8", "New or established patient for this HCP", "BIN"),
    ("H9", "Adherence on current therapy over the last 180 days", "ORD"), ("H10", "Another I&I specialist is treating the patient", "BIN"),
    ("H11", "Treatment-experience segment at index", "MC"),
    ("I1", "Continue the patient timeline", "GEN"), ("I2", "Complete the next example visit", "GEN"), ("I3", "Fill a masked timeline line", "MC"),
    ("J1", "Code to description and back", "MC"), ("J2", "Product to class", "MC"), ("J3", "Is {product} indicated for {indication}", "BIN"),
    ("J4", "Biosimilar to reference product", "MC"), ("J5", "Was {product} on the market at {date}", "BIN"), ("J6", "HCPCS drug code to product", "MC"),
    ("K1", "Time to next I&I visit with any specialist", "TIME"), ("K2", "Setting of the next I&I encounter", "MC"),
    ("K3", "Specialty of the next I&I specialist seen", "MC"), ("K4", "Next refill is late", "BIN"), ("K5", "Time to next fill", "TIME"),
    ("K6", "Next infusion is on schedule", "BIN"), ("K7", "Persistent on a newly started therapy", "BIN"),
    ("K8", "Completes induction and reaches maintenance", "BIN"), ("K9", "Restarts advanced therapy within H after discontinuing", "BIN"),
    ("K10", "Lost to follow-up", "BIN"), ("K11", "Time from first I&I diagnosis to first advanced therapy", "TIME"),
    ("K12", "Plan or payer type changes within H", "BIN"), ("K13", "First fill of the new plan year is rejected", "BIN"),
    ("K14", "Monitoring labs performed within H", "BIN"), ("K15", "Advanced molecules tried by 12 months from now", "COUNT"),
    ("K16", "Next class, given that the patient switches within H", "MC"), ("K17", "Steroid dependence over the next 12 months", "BIN"),
    ("L1", "New-to-brand prescriptions of {product} in H", "COUNT"), ("L2", "Total prescriptions of {product} in H", "COUNT"),
    ("L3", "Share of {product} within its class in H", "ORD"), ("L4", "Main source of {product} starts in H", "MC"),
    ("L5", "Volume decile next quarter versus this quarter", "MC"), ("L6", "Number of patients switching advanced therapy in H", "COUNT"),
    ("L7", "Visits from treatment-change candidates in the next 30 days", "COUNT"), ("L8", "Share of the top product among advanced starts in H", "ORD"),
    ("L9", "Number of distinct advanced products started in H", "COUNT"), ("L10", "Patients started on {product} in the 6 months after the first prescription", "COUNT"),
    ("L11", "Uses {product} in a newly approved indication within H", "BIN"), ("L12", "Abandonment rate for {product} in H", "ORD"),
    ("L13", "Share of rejected {product} prescriptions that end on a different product", "ORD"),
    ("L14", "Six-month persistence of this HCP's recent {product} starts", "ORD"), ("L15", "An advanced-naive patient is started by a different HCP", "BIN"),
    ("L16", "Rank eight panel patients by likelihood to start an advanced therapy in 90 days", "RANK"), ("L17", "In-office administrations in H", "COUNT"),
]


def coverage() -> list[dict]:
    from . import definitions  # noqa: F401  (registers the implemented tasks)
    from .base import REGISTRY
    return [dict(id=i, family=i[0], name=n, answer=a, implemented=i in REGISTRY) for i, n, a in CATALOG]


if __name__ == "__main__":
    rows = coverage()
    fams = sorted({r["family"] for r in rows})
    print(f"{sum(r['implemented'] for r in rows)} of {len(rows)} tasks implemented")
    for f in fams:
        sub = [r for r in rows if r["family"] == f]
        done = [r["id"] for r in sub if r["implemented"]]
        todo = [r["id"] for r in sub if not r["implemented"]]
        print(f"  {f}: {len(done)}/{len(sub)} | done {' '.join(done)} | to do {' '.join(todo)}")
