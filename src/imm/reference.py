"""Reference tables: products, diagnoses, procedures.

ILLUSTRATIVE ONLY. Product attributes, indications and launch dates here are
approximate and exist so the dummy pipeline has something realistic to chew on.
Replace this module with the IQVIA market definition before any real run.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

SPECIALTY_INDICATIONS = {
    "Rheumatology": ["RA", "PsA", "axSpA"],
    "Dermatology": ["PsO", "AD", "HS"],
    "Gastroenterology": ["UC", "CD"],
}
IN_SCOPE_SPECIALTIES = list(SPECIALTY_INDICATIONS)
ALL_INDICATIONS = [i for v in SPECIALTY_INDICATIONS.values() for i in v]


@dataclass(frozen=True)
class Product:
    name: str
    molecule: str
    cls: str               # mechanism class, e.g. "TNFi"
    route: str             # "SC", "oral", "IV", "topical"
    freq: str              # human-readable dosing frequency
    kind: str              # "advanced" | "conventional" | "steroid" | "other"
    indications: tuple
    originator: bool = True
    reference: str | None = None      # reference product for a biosimilar
    launch: date = date(2015, 1, 1)
    hcpcs: str | None = None          # drug code when billed under the medical benefit
    days_supply: int = 28

    @property
    def descriptor(self) -> str:
        """Brand (molecule; class; route freq) -- first-mention form."""
        mol = self.molecule + ("" if self.originator else " biosimilar")
        return f"{self.name} ({mol}; {self.cls}; {self.route} {self.freq})".replace("  ", " ")

    @property
    def attributes(self) -> str:
        """Name-free description used by the name-dropout view."""
        art = "an" if self.cls[0] in "AEIO" else "a"
        return f"{art} {self.cls} agent, {self.route} {self.freq}"


def _p(name, molecule, cls, route, freq, inds, **kw):
    return Product(name, molecule, cls, route, freq, "advanced", tuple(inds), **kw)


_ADVANCED = [
    _p("Humira", "adalimumab", "TNFi", "SC", "q2w", ["RA", "PsA", "axSpA", "PsO", "HS", "UC", "CD"]),
    _p("Hadlima", "adalimumab", "TNFi", "SC", "q2w", ["RA", "PsA", "axSpA", "PsO", "HS", "UC", "CD"],
       originator=False, reference="Humira", launch=date(2023, 7, 1)),
    _p("Hyrimoz", "adalimumab", "TNFi", "SC", "q2w", ["RA", "PsA", "axSpA", "PsO", "HS", "UC", "CD"],
       originator=False, reference="Humira", launch=date(2023, 7, 1)),
    _p("Enbrel", "etanercept", "TNFi", "SC", "weekly", ["RA", "PsA", "axSpA", "PsO"]),
    _p("Remicade", "infliximab", "TNFi", "IV", "q8w", ["RA", "PsA", "axSpA", "PsO", "UC", "CD"],
       hcpcs="J1745", days_supply=56),
    _p("Cosentyx", "secukinumab", "IL-17", "SC", "q4w", ["PsO", "PsA", "axSpA", "HS"]),
    _p("Taltz", "ixekizumab", "IL-17", "SC", "q4w", ["PsO", "PsA", "axSpA"]),
    _p("Bimzelx", "bimekizumab", "IL-17", "SC", "q8w", ["PsO", "PsA", "axSpA", "HS"],
       launch=date(2023, 11, 1), days_supply=56),
    _p("Skyrizi", "risankizumab", "IL-23", "SC", "q12w", ["PsO", "PsA", "CD", "UC"], days_supply=84),
    _p("Tremfya", "guselkumab", "IL-23", "SC", "q8w", ["PsO", "PsA", "UC", "CD"], days_supply=56),
    _p("Omvoh", "mirikizumab", "IL-23", "SC", "q4w", ["UC", "CD"], launch=date(2023, 11, 1)),
    _p("Stelara", "ustekinumab", "IL-12/23", "SC", "q8w", ["PsO", "PsA", "CD", "UC"], days_supply=56),
    _p("Wezlana", "ustekinumab", "IL-12/23", "SC", "q8w", ["PsO", "PsA", "CD", "UC"],
       originator=False, reference="Stelara", launch=date(2025, 1, 15), days_supply=56),
    _p("Actemra", "tocilizumab", "IL-6", "SC", "weekly", ["RA"]),
    _p("Kevzara", "sarilumab", "IL-6", "SC", "q2w", ["RA"]),
    _p("Rinvoq", "upadacitinib", "JAK", "oral", "daily", ["RA", "PsA", "axSpA", "AD", "UC", "CD"], days_supply=30),
    _p("Xeljanz", "tofacitinib", "JAK", "oral", "twice daily", ["RA", "PsA", "axSpA", "UC"], days_supply=30),
    _p("Olumiant", "baricitinib", "JAK", "oral", "daily", ["RA"], days_supply=30),
    _p("Orencia", "abatacept", "T-cell costim", "SC", "weekly", ["RA", "PsA"]),
    _p("Dupixent", "dupilumab", "IL-4/13", "SC", "q2w", ["AD"]),
    _p("Adbry", "tralokinumab", "IL-13", "SC", "q2w", ["AD"]),
    _p("Ebglyss", "lebrikizumab", "IL-13", "SC", "q4w", ["AD"], launch=date(2024, 10, 1)),
    _p("Entyvio", "vedolizumab", "Integrin", "IV", "q8w", ["UC", "CD"], hcpcs="J3380", days_supply=56),
    _p("Zeposia", "ozanimod", "S1P", "oral", "daily", ["UC"], days_supply=30),
    _p("Velsipity", "etrasimod", "S1P", "oral", "daily", ["UC"], launch=date(2023, 11, 1), days_supply=30),
    _p("Sotyktu", "deucravacitinib", "TYK2", "oral", "daily", ["PsO"], days_supply=30),
    _p("Otezla", "apremilast", "PDE4", "oral", "twice daily", ["PsO", "PsA"], days_supply=30),
]


def _c(name, cls, route, inds, kind="conventional", days=30):
    return Product(name, name, cls, route, "", kind, tuple(inds), days_supply=days)


_CONVENTIONAL = [
    _c("methotrexate", "csDMARD", "oral", ["RA", "PsA", "PsO", "CD"]),
    _c("hydroxychloroquine", "csDMARD", "oral", ["RA"]),
    _c("sulfasalazine", "csDMARD", "oral", ["RA", "axSpA", "UC"]),
    _c("leflunomide", "csDMARD", "oral", ["RA", "PsA"]),
    _c("azathioprine", "immunomodulator", "oral", ["UC", "CD"]),
    _c("mesalamine", "5-ASA", "oral", ["UC"]),
    _c("budesonide", "GI steroid", "oral", ["CD", "UC"]),
    _c("naproxen", "NSAID", "oral", ["axSpA"]),
    _c("clobetasol", "topical steroid", "topical", ["PsO", "AD", "HS"]),
    _c("tacrolimus ointment", "topical calcineurin inhibitor", "topical", ["AD"]),
    _c("doxycycline", "oral antibiotic", "oral", ["HS"]),
    _c("prednisone", "systemic steroid", "oral", ALL_INDICATIONS, kind="steroid", days=14),
]

_OTHER = [
    _c("atorvastatin", "statin", "oral", [], kind="other"),
    _c("lisinopril", "ACE inhibitor", "oral", [], kind="other"),
    _c("metformin", "antidiabetic", "oral", [], kind="other"),
    _c("azithromycin", "antibiotic", "oral", [], kind="other", days=5),
]

PRODUCTS: dict[str, Product] = {p.name: p for p in _ADVANCED + _CONVENTIONAL + _OTHER}
ADVANCED = [p.name for p in _ADVANCED]
CONVENTIONAL = [p.name for p in _CONVENTIONAL if p.kind == "conventional"]
HCPCS_TO_PRODUCT = {p.hcpcs: p.name for p in _ADVANCED if p.hcpcs}
CLASSES = sorted({p.cls for p in _ADVANCED})


def advanced_for(indication: str, on: date | None = None) -> list[str]:
    """Advanced products indicated for `indication` and launched by `on`."""
    return [p.name for p in _ADVANCED
            if indication in p.indications and (on is None or p.launch <= on)]


def conventional_for(indication: str) -> list[str]:
    return [p.name for p in _CONVENTIONAL if p.kind == "conventional" and indication in p.indications]


# ---- diagnoses ---------------------------------------------------------------
# code -> (short description, indication or None, category)
DX = {
    "M05.79": ("RA with RF, multiple sites", "RA", "I&I primary"),
    "M06.9": ("rheumatoid arthritis, unspecified", "RA", "I&I primary"),
    "L40.50": ("psoriatic arthropathy", "PsA", "I&I primary"),
    "M45.9": ("ankylosing spondylitis", "axSpA", "I&I primary"),
    "L40.0": ("plaque psoriasis", "PsO", "I&I primary"),
    "L20.9": ("atopic dermatitis", "AD", "I&I primary"),
    "L73.2": ("hidradenitis suppurativa", "HS", "I&I primary"),
    "K51.90": ("ulcerative colitis", "UC", "I&I primary"),
    "K50.90": ("Crohn's disease", "CD", "I&I primary"),
    "H20.9": ("uveitis", None, "I&I-related comorbidity"),
    "Z79.899": ("long-term drug therapy", None, "drug monitoring"),
    "Z11.1": ("TB screening", None, "drug monitoring"),
    "M25.561": ("right knee pain", None, "symptom"),
    "M54.50": ("low back pain", None, "symptom"),
    "R21": ("rash", None, "symptom"),
    "R19.7": ("diarrhea", None, "symptom"),
    "K62.5": ("rectal bleeding", None, "symptom"),
    "B02.9": ("zoster", None, "infection"),
    "L08.9": ("skin infection", None, "infection"),
    "J06.9": ("upper respiratory infection", None, "infection"),
    "I10": ("hypertension", None, "other"),
    "E11.9": ("type 2 diabetes", None, "other"),
}
PRIMARY_DX = {"RA": ["M05.79", "M06.9"], "PsA": ["L40.50"], "axSpA": ["M45.9"], "PsO": ["L40.0"],
              "AD": ["L20.9"], "HS": ["L73.2"], "UC": ["K51.90"], "CD": ["K50.90"]}
DX_TO_INDICATION = {c: v[1] for c, v in DX.items() if v[1]}
FLARE_DX = {"RA": "M25.561", "PsA": "M25.561", "axSpA": "M54.50", "PsO": "R21", "AD": "R21",
            "HS": "L08.9", "UC": "K62.5", "CD": "R19.7"}
DX_CATEGORIES = ["I&I primary", "I&I-related comorbidity", "infection", "symptom", "drug monitoring", "other"]

# ---- procedures --------------------------------------------------------------
# code -> (short description, category)
PX = {
    "99204": ("office visit, new patient", "office visit"),
    "99213": ("office visit", "office visit"),
    "99214": ("office visit, moderate", "office visit"),
    "99283": ("ER visit", "office visit"),
    "96372": ("injection given", "drug administration"),
    "96413": ("infusion given", "drug administration"),
    "20610": ("joint injection", "joint injection"),
    "11102": ("skin biopsy", "biopsy"),
    "45378": ("colonoscopy", "endoscopy"),
    "45380": ("colonoscopy with biopsy", "endoscopy"),
    "96910": ("phototherapy", "phototherapy"),
    "73560": ("knee X-ray", "imaging"),
    "86480": ("TB screen", "lab"),
    "87340": ("hepatitis B test", "lab"),
    "85025": ("CBC", "lab"),
    "80053": ("metabolic panel", "lab"),
}
PX_CATEGORIES = ["office visit only", "drug administration", "biopsy", "endoscopy", "imaging",
                 "joint injection", "phototherapy"]
SCREEN_PX = {"86480", "87340"}


def px_desc(code: str) -> str:
    if code in HCPCS_TO_PRODUCT:
        return f"{HCPCS_TO_PRODUCT[code]} drug code"
    return PX.get(code, (code, "other"))[0]
