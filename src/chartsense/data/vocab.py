"""Clinical/social risk factors, their note phrasings, and rule patterns.

Every factor is expressed *only* in free text, never in the structured tables.
That is the point of the project: the note carries signal the warehouse does not.

Each factor supplies three phrasing pools:

``common``  paraphrases the extractor may see at training time
``rare``    paraphrases held out for the evaluation split, so we can measure
            generalisation to wording the system has never seen
``negated`` explicit denials, which exist to punish naive keyword matching
            ("Denies tobacco, alcohol, and illicit drug use.")
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence


@dataclass(frozen=True)
class Factor:
    key: str
    label: str
    #: log-odds contribution to 30-day readmission (negative = protective)
    weight: float
    base_rate: float
    common: Sequence[str]
    rare: Sequence[str]
    negated: Sequence[str] = field(default_factory=tuple)


FACTORS: tuple[Factor, ...] = (
    Factor(
        key="lives_alone",
        label="Lives alone",
        weight=0.651,
        base_rate=0.31,
        common=(
            "Patient {lives|resides} alone in a {second-floor walk-up|one-bedroom apartment|small house}.",
            "{Lives|Resides} by {himself|herself}; no family in the area.",
            "Social work notes patient {lives|is living} alone without in-home support.",
        ),
        rare=(
            "Household of one per intake screening.",
            "No one else at the residence to assist after discharge.",
            "Returns to an empty home; neighbors check in occasionally.",
        ),
        negated=(
            "Lives at home with {spouse|partner|daughter}, who is present at bedside.",
            "Resides with family who assist with {ADLs|daily activities}.",
        ),
    ),
    Factor(
        key="transportation_barrier",
        label="Transportation barrier",
        weight=0.744,
        base_rate=0.22,
        common=(
            "Reports {no reliable|limited} transportation to {appointments|clinic visits}.",
            "Transportation {barriers|difficulties} noted by case management.",
            "Relies on {neighbors|friends} for rides to the clinic.",
        ),
        rare=(
            "Missed two prior appointments because she could not get a ride.",
            "Bus route to the clinic requires two transfers, which the patient cannot manage.",
            "Declined the follow-up slot given the distance and lack of a car.",
        ),
        negated=(
            "Has reliable transportation to clinic visits.",
            "Family will {drive|transport} the patient to all follow-up appointments.",
        ),
    ),
    Factor(
        key="medication_nonadherence",
        label="Medication non-adherence",
        weight=0.946,
        base_rate=0.27,
        common=(
            "{Admits to|Reports} {missing|skipping} doses of {his|her} {diuretic|blood pressure medication|inhaler}.",
            "Nonadherent to the prescribed regimen per pharmacy fill history.",
            "Reports difficulty affording medications and has {skipped|stretched} doses.",
        ),
        rare=(
            "Pill count on admission was inconsistent with the prescribed schedule.",
            "States she takes the water pill 'only when the swelling gets bad'.",
            "Last refill was filled 40 days ago for a 30-day supply.",
        ),
        negated=(
            "Reports full adherence to home medications.",
            "Medication reconciliation confirmed the patient is taking all medications as prescribed.",
        ),
    ),
    Factor(
        key="food_insecurity",
        label="Food insecurity",
        weight=0.512,
        base_rate=0.18,
        common=(
            "Endorses food insecurity; {skips meals|eats less} at the end of the month.",
            "Reports difficulty affording {groceries|food}.",
        ),
        rare=(
            "Relies on the church pantry for most meals.",
            "Positive on the two-item hunger vital sign screen.",
        ),
        negated=("Denies food insecurity.",),
    ),
    Factor(
        key="substance_use",
        label="Active substance use",
        weight=0.589,
        base_rate=0.21,
        common=(
            "Continues to smoke {one pack|half a pack} per day.",
            "{Ongoing|Continued} daily alcohol use.",
            "Active tobacco use; declined cessation counseling.",
        ),
        rare=(
            "Reports six to eight beers most evenings.",
            "Still using despite prior counseling; not interested in a quit date.",
        ),
        negated=(
            "Denies tobacco, alcohol, and illicit drug use.",
            "No history of {tobacco|alcohol} use.",
        ),
    ),
    Factor(
        key="recent_falls",
        label="Recent falls",
        weight=0.48,
        base_rate=0.16,
        common=(
            "{Two|Three} mechanical falls in the past month.",
            "Reports a fall at home {last week|two weeks ago} without injury.",
        ),
        rare=(
            "Found on the floor by a neighbor prior to arrival.",
            "Unsteady gait with a near-miss on the stairs last Thursday.",
        ),
        negated=("No falls reported in the past year.",),
    ),
    Factor(
        key="low_health_literacy",
        label="Low health literacy",
        weight=0.682,
        base_rate=0.19,
        common=(
            "Teach-back demonstrated poor understanding of the discharge plan.",
            "Limited health literacy; required repeated instruction.",
        ),
        rare=(
            "Could not name any of his medications or their purpose.",
            "Needed the discharge instructions read aloud twice and still asked for clarification.",
        ),
        negated=("Teach-back completed successfully on the first attempt.",),
    ),
    Factor(
        key="caregiver_support",
        label="Caregiver support (protective)",
        weight=-0.713,
        base_rate=0.34,
        common=(
            "{Daughter|Son|Spouse} is actively involved and will manage the {medication box|pill organizer}.",
            "Strong caregiver support at home.",
        ),
        rare=(
            "A home health aide visits four days a week and will supervise the new regimen.",
            "Niece has taken leave from work to stay with the patient for two weeks.",
        ),
        negated=("No caregiver available at discharge.",),
    ),
    Factor(
        key="palliative_referral",
        label="Palliative care referral (protective)",
        weight=-1.116,
        base_rate=0.09,
        common=(
            "Palliative care consulted; goals-of-care discussion completed.",
            "Transitioned to a comfort-focused plan with hospice follow-up.",
        ),
        rare=("Family meeting held; the patient elected not to pursue further rehospitalization.",),
        negated=(),
    ),
)

FACTOR_KEYS = tuple(f.key for f in FACTORS)
FACTOR_BY_KEY = {f.key: f for f in FACTORS}
