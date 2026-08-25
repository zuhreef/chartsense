"""Assemble the modelling matrix.

Three feature sets, so the note-derived signal can be priced honestly:

``structured``  what a warehouse already has (demographics, utilisation, labs)
``extracted``   structured + factors the extraction tier pulled out of the notes
``oracle``      structured + the gold factor labels - the ceiling extraction
                could reach if it were perfect
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from chartsense.config import INTERIM_DIR, RAW_DIR
from chartsense.data.vocab import FACTOR_KEYS

NUMERIC = ["age", "length_of_stay", "prior_admissions_12mo", "ed_visits_6mo",
           "n_medications", "n_chronic_conditions", "charlson_index", "admit_source_ed",
           "creatinine", "hemoglobin", "sodium", "albumin", "bnp_log",
           "systolic_bp_discharge", "heart_rate_discharge"]
CATEGORICAL = ["sex", "race_ethnicity", "insurance", "disposition", "primary_dx"]


def load_encounters() -> pd.DataFrame:
    df = pd.read_csv(RAW_DIR / "encounters.csv")
    df["age_band"] = pd.cut(df.age, [0, 55, 65, 75, 85, 200],
                            labels=["<55", "55-64", "65-74", "75-84", "85+"])
    return df


def load_findings(provider: str) -> pd.DataFrame:
    path = INTERIM_DIR / f"findings_{provider}.jsonl"
    rows = []
    with path.open() as fh:
        for line in fh:
            r = json.loads(line)
            row = {"encounter_id": r["encounter_id"]}
            row.update({f"note__{k}": v for k, v in r["predicted"].items()})
            row.update({f"gold__{k}": v for k, v in r["gold"].items()})
            rows.append(row)
    return pd.DataFrame(rows)


def build(provider: str = "rules") -> tuple[pd.DataFrame, dict[str, list[str]]]:
    df = load_encounters().merge(load_findings(provider), on="encounter_id", how="inner")
    dummies = pd.get_dummies(df[CATEGORICAL], prefix=CATEGORICAL, drop_first=True).astype(float)
    df = pd.concat([df, dummies], axis=1)
    sets = {
        "structured": NUMERIC + list(dummies.columns),
        "extracted": NUMERIC + list(dummies.columns) + [f"note__{k}" for k in FACTOR_KEYS],
        "oracle": NUMERIC + list(dummies.columns) + [f"gold__{k}" for k in FACTOR_KEYS],
    }
    for cols in sets.values():
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    df[list({c for cols in sets.values() for c in cols})] = df[
        list({c for cols in sets.values() for c in cols})].fillna(0.0)
    return df, sets


def matrices(provider: str = "rules"):
    df, sets = build(provider)
    train = df[df.split == "train"].reset_index(drop=True)
    test = df[df.split == "test"].reset_index(drop=True)
    y_train = train.readmit_30d.to_numpy()
    y_test = test.readmit_30d.to_numpy()
    return train, test, y_train, y_test, sets


if __name__ == "__main__":
    tr, te, ytr, yte, sets = matrices()
    print(f"train {len(tr):,} | test {len(te):,} | readmit {np.mean(yte):.1%}")
    for k, v in sets.items():
        print(f"  {k:<11} {len(v)} features")
