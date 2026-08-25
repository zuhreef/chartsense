"""Adversarial de-identification test set.

The main cohort is templated, so a scrubber written against those templates will
score near-perfectly on it - a number that means very little. This module emits
a second, deliberately hostile corpus that varies everything a real EHR varies:
field labels, date and phone formats, signature blocks, nicknames, honorific-only
references and identifiers that appear *only* in narrative text.

It is generated from a different seed and is never used to tune anything except
via the ``--dev`` slice, so the reported adversarial recall is a held-out number.
"""
from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from typing import Any

import numpy as np

from chartsense.config import RAW_DIR, SEED
from chartsense.data.generate import (CITIES, FIRST_F, FIRST_M, HOSPITALS, LAST,
                                      PROVIDERS, STREETS, NoteBuilder)

NAME_LABELS = ["Patient:", "PATIENT NAME:", "Pt Name -", "Name/MRN:", "Patient Name .."]
MRN_LABELS = ["MRN:", "MR#", "mrn", "Medical Record No.:", "MRN #"]
NICKNAMES = {"Beatriz": "Bea", "Marcus": "Marc", "Angela": "Angie", "Walter": "Walt",
             "Yolanda": "Yoli", "Curtis": "Curt", "Doris": "Dot", "Hector": "Tito"}


def _date_str(d: date, style: int) -> str:
    """Five date renderings a chart might use.

    Day and month are un-padded by hand rather than with ``%-d`` / ``%-m``:
    those are a glibc extension and raise ``ValueError`` on Windows.
    """
    return [
        d.strftime("%m/%d/%Y"),
        f"{d.strftime('%B')} {d.day}, {d.year}",
        d.strftime("%Y-%m-%d"),
        f"{d.month}-{d.day}-{d.strftime('%y')}",
        d.strftime("%d %b %Y"),
    ][style]


def _phone_str(rng: np.random.Generator, style: int) -> str:
    a, b = int(rng.integers(200, 999)), int(rng.integers(1000, 9999))
    return [
        f"(213) 555-{b:04d}",
        f"213.555.{b:04d}",
        f"213-555-{b:04d}",
        f"+1 213 555 {b:04d}",
        f"555-{b:04d} (ext {a})",
    ][style]


def build_note(rng: np.random.Generator) -> dict[str, Any]:
    b = NoteBuilder()
    sex = str(rng.choice(["F", "M"]))
    first = str(rng.choice(FIRST_F if sex == "F" else FIRST_M))
    last = str(rng.choice(LAST))
    honorific = "Ms." if sex == "F" else "Mr."
    provider = str(rng.choice(PROVIDERS))
    prov_last = provider.split()[-1]
    hospital = str(rng.choice(HOSPITALS))
    _w = hospital.split()
    hosp_short = " ".join(_w[:2]) if _w[0] == "St." else _w[0]
    mrn = f"{int(rng.integers(100000, 99999999))}"
    city, state, zipc = CITIES[int(rng.integers(0, len(CITIES)))]
    d_style = int(rng.integers(0, 5))
    p_style = int(rng.integers(0, 5))
    disch = date(2025, int(rng.integers(1, 13)), int(rng.integers(1, 28)))
    admit = disch - timedelta(days=int(rng.integers(1, 12)))

    b.add(f"{rng.choice(['PROGRESS NOTE', 'DISCHARGE NOTE', 'TRANSFER SUMMARY'])} | ")
    b.phi(hospital if rng.random() < 0.5 else f"{hosp_short} ED", "HOSPITAL").add("\n")
    b.add(f"{rng.choice(NAME_LABELS)} ")
    b.phi(f"{last}, {first}" if rng.random() < 0.5 else f"{first} {last}", "NAME")
    b.add(f"  {rng.choice(MRN_LABELS)} ").phi(mrn, "MRN").add("\n")
    b.add("Dates of service: ").phi(_date_str(admit, d_style), "DATE")
    b.add(" to ").phi(_date_str(disch, d_style), "DATE").add("\n")
    if rng.random() < 0.5:
        b.add("Home address: ").phi(
            f"PO Box {int(rng.integers(100, 999))}, {city} {state} {zipc}"
            if rng.random() < 0.4
            else f"{int(rng.integers(100, 9999))} {rng.choice(STREETS)}, {city}, {state} {zipc}",
            "ADDRESS").add("\n")
    b.add("\n")

    # identifiers that appear only in narrative
    b.add(f"{honorific} ").phi(last, "NAME").add(" was evaluated on the floor by ")
    b.phi(provider, "PROVIDER").add(
        f". The team discussed the plan with the patient and family.\n")
    if first in NICKNAMES and rng.random() < 0.7:
        b.add("The patient prefers to be called ").phi(NICKNAMES[first], "NAME").add(".\n")
    if rng.random() < 0.6:
        b.add("Contact number on file is ").phi(_phone_str(rng, p_style), "PHONE").add(".\n")
    if rng.random() < 0.4:
        b.add("Prior records requested from ").phi(
            f"{rng.choice(['Sunview', 'Harbor Point', 'Calder'])} "
            f"{rng.choice(['Hospital', 'Medical Center'])}", "HOSPITAL").add(".\n")
    if rng.random() < 0.35:
        b.add("Follow-up scheduled ").phi(_date_str(disch + timedelta(days=9), d_style),
                                          "DATE").add(".\n")
    if rng.random() < 0.3:
        b.add("Secure message sent to ").phi(
            f"{first.lower()}{last.lower()}@mail.example.net", "EMAIL").add(".\n")
    b.add("\nSigned: ").phi(f"{provider.split()[1][0]}. {prov_last}, MD", "PROVIDER").add("\n")
    return {"text": b.text, "phi_spans": b.spans}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--seed", type=int, default=SEED + 77)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    notes = [build_note(rng) for _ in range(args.n)]
    # first 25% is a dev slice the scrubber may be tuned on; the rest is held out
    cut = args.n // 4
    with (RAW_DIR / "notes_adversarial.jsonl").open("w") as fh:
        for i, n in enumerate(notes):
            n["slice"] = "dev" if i < cut else "heldout"
            fh.write(json.dumps(n) + "\n")
    print(f"adversarial notes: {len(notes):,} (dev {cut}, held-out {len(notes)-cut})")
    print(f"gold identifiers : {sum(len(n['phi_spans']) for n in notes):,}")


if __name__ == "__main__":
    main()
