"""Central configuration: paths, seeds, and pipeline constants."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

for _d in (RAW_DIR, INTERIM_DIR, REPORTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 20260825


@dataclass(frozen=True)
class GenConfig:
    """Knobs for the synthetic cohort generator."""

    n_patients: int = 12000
    seed: int = SEED
    test_size: float = 0.30
    #: share of encounters whose note uses a phrasing held out of the training split
    rare_phrasing_rate: float = 0.30
    target_readmission_rate: float = 0.17


@dataclass(frozen=True)
class ModelConfig:
    seed: int = SEED
    n_splits: int = 5
    calibration_method: str = "isotonic"
    #: operating point used for the operational capture metrics
    review_capacity: float = 0.10
    fairness_slices: tuple = field(
        default=("age_band", "sex", "race_ethnicity", "insurance")
    )


PHI_TYPES = (
    "NAME",
    "PROVIDER",
    "MRN",
    "SSN",
    "DATE",
    "PHONE",
    "EMAIL",
    "ADDRESS",
    "HOSPITAL",
    "AGE_90_PLUS",
    "MEMBER_ID",
    "URL",
)
