"""Synthetic Synthea-style discharge cohort with gold labels for PHI and risk factors.

The generator is the reason this repo can be evaluated honestly: because the
notes are assembled programmatically, every run emits

* ``encounters.parquet`` - structured warehouse-style features
* ``notes.jsonl``        - free-text discharge summaries
* gold character spans for every PHI identifier written into each note
* gold booleans for every social/clinical risk factor expressed in each note

No real patient data is used anywhere in this project.
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from chartsense.config import RAW_DIR, GenConfig
from chartsense.data.vocab import FACTORS, FACTOR_KEYS

# --------------------------------------------------------------------------- #
# fake identity pools (obviously fictional; 555 phone block, example.com email)
# --------------------------------------------------------------------------- #
FIRST_F = ["Maria", "Angela", "Doris", "Yolanda", "Priya", "Ruth", "Linh", "Beatriz", "Carol", "Ida"]
FIRST_M = ["Marcus", "Hector", "Walter", "Deshawn", "Arun", "Tomas", "Leon", "Curtis", "Silas", "Omar"]
LAST = ["Alvarez", "Okonkwo", "Whitfield", "Nguyen", "Delgado", "Barrera", "Stroud", "Hollis",
        "Ferreira", "Kaur", "Abbott", "Mensah", "Ivanov", "Castellanos", "Doyle"]
PROVIDERS = ["Dr. Elaine Ruiz", "Dr. Samuel Okafor", "Dr. Priya Raman", "Dr. Nathan Coyle",
             "Dr. Hana Beck", "Dr. Miguel Santoro", "Dr. Wendy Loh"]
HOSPITALS = ["Lakeshore Regional Medical Center", "St. Auber Community Hospital",
             "Grandview Memorial Hospital", "Pinecrest Valley Medical Center"]
STREETS = ["Bellflower Ave", "W 47th St", "Ridgeline Dr", "Camino Robles", "Halstead Pkwy",
           "Sycamore Ct", "Delancey Rd"]
CITIES = [("Long Beach", "CA", "90804"), ("Cypress Park", "CA", "90065"), ("Torrance", "CA", "90503"),
          ("Inglewood", "CA", "90302"), ("El Sereno", "CA", "90032")]

DIAGNOSES = [
    ("Acute decompensated heart failure", "I50.21", 0.30),
    ("COPD exacerbation", "J44.1", 0.22),
    ("Community-acquired pneumonia", "J18.9", 0.18),
    ("Sepsis, unspecified organism", "A41.9", 0.12),
    ("Acute kidney injury", "N17.9", 0.10),
    ("Diabetic ketoacidosis", "E11.10", 0.08),
]
DISPOSITIONS = ["Home", "Home with home health", "Skilled nursing facility", "Against medical advice"]
INSURANCE = ["Medicare", "Medicaid", "Commercial", "Dual eligible", "Uninsured"]
RACE = ["Hispanic or Latino", "Non-Hispanic White", "Black or African American",
        "Asian", "Other / declined"]

_ALT = re.compile(r"\{([^{}]*)\}")


def expand(template: str, rng: np.random.Generator) -> str:
    """Resolve ``{a|b|c}`` alternation slots in a phrasing template."""
    while True:
        m = _ALT.search(template)
        if m is None:
            return template
        choice = str(rng.choice(m.group(1).split("|")))
        template = template[: m.start()] + choice + template[m.end():]


class NoteBuilder:
    """Assembles note text while recording gold character spans for PHI."""

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._len = 0
        self.spans: list[dict[str, Any]] = []

    def add(self, text: str) -> "NoteBuilder":
        self._parts.append(text)
        self._len += len(text)
        return self

    def phi(self, text: str, kind: str) -> "NoteBuilder":
        start = self._len
        self.add(text)
        self.spans.append({"start": start, "end": self._len, "type": kind, "text": text})
        return self

    @property
    def text(self) -> str:
        return "".join(self._parts)


@dataclass
class Encounter:
    encounter_id: str
    split: str
    age: int
    sex: str
    race_ethnicity: str
    insurance: str
    primary_dx: str
    dx_code: str
    length_of_stay: int
    prior_admissions_12mo: int
    ed_visits_6mo: int
    n_medications: int
    n_chronic_conditions: int
    charlson_index: int
    disposition: str
    admit_source_ed: int
    creatinine: float
    hemoglobin: float
    sodium: float
    albumin: float
    bnp_log: float
    systolic_bp_discharge: int
    heart_rate_discharge: int
    readmit_30d: int = 0
    risk_logit: float = 0.0
    factors: dict[str, int] = field(default_factory=dict)


def _draw_structured(rng: np.random.Generator, split: str, idx: int) -> Encounter:
    age = int(np.clip(rng.normal(71, 13), 22, 98))
    sex = str(rng.choice(["F", "M"]))
    race = str(rng.choice(RACE, p=[0.31, 0.34, 0.17, 0.12, 0.06]))
    insurance = str(rng.choice(INSURANCE, p=[0.46, 0.21, 0.19, 0.10, 0.04]))
    dx, code, _ = DIAGNOSES[int(rng.choice(len(DIAGNOSES), p=[d[2] for d in DIAGNOSES]))]
    los = int(np.clip(rng.gamma(2.2, 2.0) + 1, 1, 30))
    prior = int(rng.poisson(0.6 + 0.02 * max(age - 60, 0)))
    ed = int(rng.poisson(0.8))
    meds = int(np.clip(rng.normal(9 + 0.06 * (age - 65), 3.4), 1, 28))
    chronic = int(np.clip(rng.poisson(2.6 + 0.02 * (age - 65)), 0, 12))
    charlson = int(np.clip(rng.poisson(1.8) + (chronic > 4), 0, 12))
    disposition = str(rng.choice(DISPOSITIONS, p=[0.52, 0.24, 0.20, 0.04]))
    return Encounter(
        encounter_id=f"ENC{idx:06d}",
        split=split,
        age=age,
        sex=sex,
        race_ethnicity=race,
        insurance=insurance,
        primary_dx=dx,
        dx_code=code,
        length_of_stay=los,
        prior_admissions_12mo=prior,
        ed_visits_6mo=ed,
        n_medications=meds,
        n_chronic_conditions=chronic,
        charlson_index=charlson,
        disposition=disposition,
        admit_source_ed=int(rng.random() < 0.71),
        creatinine=float(np.round(np.clip(rng.lognormal(0.02, 0.42), 0.4, 9.0), 2)),
        hemoglobin=float(np.round(np.clip(rng.normal(11.6, 1.9), 5.5, 18.0), 1)),
        sodium=float(np.round(np.clip(rng.normal(137.5, 4.2), 118, 155), 0)),
        albumin=float(np.round(np.clip(rng.normal(3.4, 0.55), 1.4, 5.2), 1)),
        bnp_log=float(np.round(np.clip(rng.normal(6.4, 1.3), 2.0, 10.5), 2)),
        systolic_bp_discharge=int(np.clip(rng.normal(126, 18), 78, 205)),
        heart_rate_discharge=int(np.clip(rng.normal(80, 14), 42, 148)),
    )


def _draw_factors(enc: Encounter, rng: np.random.Generator) -> dict[str, int]:
    """Latent factors, mildly conditioned on the structured record."""
    out: dict[str, int] = {}
    for f in FACTORS:
        p = f.base_rate
        if f.key == "lives_alone":
            p += 0.12 * (enc.age > 78)
        if f.key == "food_insecurity":
            p += 0.14 * (enc.insurance in ("Medicaid", "Uninsured", "Dual eligible"))
        if f.key == "transportation_barrier":
            p += 0.10 * (enc.insurance in ("Medicaid", "Uninsured"))
        if f.key == "recent_falls":
            p += 0.10 * (enc.age > 80)
        if f.key == "substance_use":
            p += 0.10 * (enc.age < 60)
        if f.key == "caregiver_support":
            p -= 0.10 * (enc.age > 82)
        if f.key == "palliative_referral":
            p += 0.09 * (enc.charlson_index >= 4)
        if f.key == "low_health_literacy":
            p += 0.08 * (enc.n_medications > 12)
        out[f.key] = int(rng.random() < float(np.clip(p, 0.01, 0.95)))
    return out


def _structured_logit(e: Encounter) -> float:
    return (
        0.021 * (e.age - 70)
        + 0.34 * e.prior_admissions_12mo
        + 0.19 * e.ed_visits_6mo
        + 0.052 * (e.length_of_stay - 4)
        + 0.038 * (e.n_medications - 9)
        + 0.17 * e.charlson_index
        + 0.11 * e.n_chronic_conditions
        + 0.28 * (e.disposition == "Skilled nursing facility")
        + 0.66 * (e.disposition == "Against medical advice")
        + 0.30 * (e.creatinine > 1.8)
        + 0.26 * (e.hemoglobin < 10.0)
        + 0.24 * (abs(e.sodium - 138) > 6)
        + 0.42 * (e.albumin < 3.0)
        + 0.12 * (e.bnp_log - 6.4)
    )


def _social_history(enc: Encounter, rng: np.random.Generator, use_rare: bool) -> list[str]:
    """One sentence per factor that is present (or explicitly denied)."""
    lines: list[str] = []
    for f in FACTORS:
        if enc.factors[f.key]:
            pool = list(f.rare) if (use_rare and f.rare) else list(f.common)
            lines.append(expand(str(rng.choice(pool)), rng))
        elif f.negated and rng.random() < 0.34:
            lines.append(expand(str(rng.choice(list(f.negated))), rng))
    rng.shuffle(lines)
    return lines


def _build_note(enc: Encounter, rng: np.random.Generator, use_rare: bool) -> dict[str, Any]:
    b = NoteBuilder()
    first = str(rng.choice(FIRST_F if enc.sex == "F" else FIRST_M))
    last = str(rng.choice(LAST))
    name = f"{first} {last}"
    mrn = f"{int(rng.integers(1000000, 9999999))}"
    member_id = f"{str(rng.choice(list('ABCDEFGH')))}{int(rng.integers(10_000_000, 99_999_999))}"
    provider = str(rng.choice(PROVIDERS))
    hospital = str(rng.choice(HOSPITALS))
    street = f"{int(rng.integers(100, 9999))} {rng.choice(STREETS)}"
    city, state, zipc = CITIES[int(rng.integers(0, len(CITIES)))]
    phone = f"(213) 555-{int(rng.integers(100, 999)):04d}"
    clinic_phone = f"(310) 555-{int(rng.integers(100, 999)):04d}"
    email = f"{first[0].lower()}.{last.lower()}{int(rng.integers(10, 99))}@example.com"
    dob = date(2026 - enc.age, int(rng.integers(1, 13)), int(rng.integers(1, 29)))
    disch = date(2025, int(rng.integers(1, 13)), int(rng.integers(1, 28)))
    admit = disch - timedelta(days=enc.length_of_stay)

    b.phi(hospital, "HOSPITAL").add("\nDISCHARGE SUMMARY\n\n")
    b.add("Patient: ").phi(name, "NAME").add("    MRN: ").phi(mrn, "MRN").add("\n")
    b.add("DOB: ").phi(dob.strftime("%m/%d/%Y"), "DATE").add("    Age/Sex: ")
    if enc.age > 89:
        b.phi(str(enc.age), "AGE_90_PLUS")
    else:
        b.add(str(enc.age))
    b.add(f" {enc.sex}\n")
    b.add("Admit: ").phi(admit.strftime("%m/%d/%Y"), "DATE")
    b.add("    Discharge: ").phi(disch.strftime("%m/%d/%Y"), "DATE").add("\n")
    b.add("Attending: ").phi(provider, "PROVIDER").add("    Callback: ").phi(phone, "PHONE").add("\n")
    b.add("Address: ").phi(f"{street}, {city}, {state} {zipc}", "ADDRESS").add("\n")
    b.add("Member ID: ").phi(member_id, "MEMBER_ID").add("    Portal: ").phi(email, "EMAIL").add("\n")
    if rng.random() < 0.22:
        b.add("SSN: ").phi(f"{int(rng.integers(100, 899))}-{int(rng.integers(10, 99))}-"
                           f"{int(rng.integers(1000, 9999))}", "SSN").add("\n")
    if rng.random() < 0.18:
        b.add("Records: ").phi(f"https://portal.{hospital.split()[0].lower()}.org/rec/{mrn}", "URL").add("\n")

    b.add(f"\nPRINCIPAL DIAGNOSIS: {enc.primary_dx} ({enc.dx_code})\n\n")
    b.add("HOSPITAL COURSE:\n")
    b.phi(first, "NAME")
    b.add(
        f" was admitted through the {'emergency department' if enc.admit_source_ed else 'clinic'} "
        f"with {enc.primary_dx.lower()} and treated over a {enc.length_of_stay}-day stay. "
        f"Discharge labs: creatinine {enc.creatinine} mg/dL, hemoglobin {enc.hemoglobin} g/dL, "
        f"sodium {enc.sodium:.0f} mmol/L, albumin {enc.albumin} g/dL. "
        f"Vitals at discharge were {enc.systolic_bp_discharge}/{int(enc.systolic_bp_discharge*0.58)} mmHg, "
        f"HR {enc.heart_rate_discharge}. Care was reviewed with ")
    b.phi(provider, "PROVIDER").add(" prior to discharge.\n\n")

    b.add("SOCIAL HISTORY AND DISCHARGE PLANNING:\n")
    for line in _social_history(enc, rng, use_rare):
        b.add(f"- {line}\n")

    b.add(f"\nDISCHARGE MEDICATIONS: {enc.n_medications} medications reconciled at discharge.\n")
    b.add(f"DISPOSITION: {enc.disposition}.\n\n")
    b.add("FOLLOW-UP:\n")
    b.add(f"Clinic follow-up in {int(rng.integers(3, 15))} days. Patient may call ")
    b.phi(clinic_phone, "PHONE").add(" with questions. Summary routed to ")
    b.phi(provider, "PROVIDER").add(".\n")

    return {"text": b.text, "phi_spans": b.spans}


def generate(cfg: GenConfig) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    rng = np.random.default_rng(cfg.seed)
    encounters: list[Encounter] = []
    notes: list[dict[str, Any]] = []

    for i in range(cfg.n_patients):
        split = "test" if rng.random() < cfg.test_size else "train"
        enc = _draw_structured(rng, split, i)
        enc.factors = _draw_factors(enc, rng)
        logit = _structured_logit(enc) + sum(
            f.weight * enc.factors[f.key] for f in FACTORS
        ) + float(rng.normal(0, 0.55))
        enc.risk_logit = logit
        # rare (unseen) phrasings appear only in the evaluation split
        use_rare = split == "test" and rng.random() < cfg.rare_phrasing_rate
        note = _build_note(enc, rng, use_rare)
        note.update(
            encounter_id=enc.encounter_id,
            split=split,
            uses_rare_phrasing=bool(use_rare),
            gold_factors=enc.factors,
        )
        encounters.append(enc)
        notes.append(note)

    logits = np.array([e.risk_logit for e in encounters])
    # shift the intercept so the cohort hits the target readmission rate
    lo, hi = -12.0, 12.0
    for _ in range(80):
        mid = (lo + hi) / 2
        rate = float(np.mean(1 / (1 + np.exp(-(logits + mid)))))
        if rate > cfg.target_readmission_rate:
            hi = mid
        else:
            lo = mid
    intercept = (lo + hi) / 2
    probs = 1 / (1 + np.exp(-(logits + intercept)))
    draws = rng.random(len(probs))
    for enc, p, d in zip(encounters, probs, draws):
        enc.risk_logit = float(enc.risk_logit + intercept)
        enc.readmit_30d = int(d < p)

    rows = []
    for e in encounters:
        row = asdict(e)
        row.pop("factors")
        rows.append(row)
    return pd.DataFrame(rows), notes


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the synthetic ChartSense cohort.")
    ap.add_argument("--n", type=int, default=GenConfig.n_patients)
    ap.add_argument("--seed", type=int, default=GenConfig.seed)
    args = ap.parse_args()

    cfg = GenConfig(n_patients=args.n, seed=args.seed)
    df, notes = generate(cfg)
    df.to_csv(RAW_DIR / "encounters.csv", index=False)
    with (RAW_DIR / "notes.jsonl").open("w") as fh:
        for n in notes:
            fh.write(json.dumps(n) + "\n")

    print(f"encounters : {len(df):,}  (train {int((df.split=='train').sum()):,} / "
          f"test {int((df.split=='test').sum()):,})")
    print(f"readmit_30d: {df.readmit_30d.mean():.1%}")
    print(f"phi spans  : {sum(len(n['phi_spans']) for n in notes):,}")
    print(f"rare-phrasing notes in test split: "
          f"{sum(n['uses_rare_phrasing'] for n in notes):,}")
    print("factor prevalence:")
    for k in FACTOR_KEYS:
        print(f"  {k:26s} {np.mean([n['gold_factors'][k] for n in notes]):.1%}")


if __name__ == "__main__":
    main()
