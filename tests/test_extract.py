import pytest
from pydantic import ValidationError

from chartsense.data.vocab import FACTOR_KEYS
from chartsense.extract import rules
from chartsense.extract.schema import FactorFinding, NoteFindings


def test_every_factor_is_reported():
    out = rules.extract("Nothing notable documented.", "E1")
    assert set(out.as_dict()) == set(FACTOR_KEYS)
    assert not any(out.as_dict().values())


@pytest.mark.parametrize("text,key", [
    ("Patient lives alone in a small house.", "lives_alone"),
    ("Reports no reliable transportation to appointments.", "transportation_barrier"),
    ("Admits to missing doses of her diuretic.", "medication_nonadherence"),
    ("Endorses food insecurity; skips meals at the end of the month.", "food_insecurity"),
    ("Continues to smoke one pack per day.", "substance_use"),
    ("Two mechanical falls in the past month.", "recent_falls"),
    ("Teach-back demonstrated poor understanding of the discharge plan.", "low_health_literacy"),
    ("Palliative care consulted; goals-of-care discussion completed.", "palliative_referral"),
])
def test_positive_cues_fire(text, key):
    assert rules.extract(text).as_dict()[key] == 1


@pytest.mark.parametrize("text,key", [
    ("Denies tobacco, alcohol, and illicit drug use.", "substance_use"),
    ("No falls reported in the past year.", "recent_falls"),
    ("Denies food insecurity.", "food_insecurity"),
    ("Reports full adherence to home medications.", "medication_nonadherence"),
    ("Lives at home with spouse, who is present at bedside.", "lives_alone"),
])
def test_negations_do_not_fire(text, key):
    assert rules.extract(text).as_dict()[key] == 0


def test_evidence_is_a_substring_of_the_note():
    text = "- Continues to smoke one pack per day.\n- No falls reported in the past year.\n"
    out = rules.extract(text)
    assert out.evidence_for("substance_use") in text


def test_schema_rejects_duplicate_factors():
    dup = [FactorFinding(factor="lives_alone", present=True),
           FactorFinding(factor="lives_alone", present=False)]
    with pytest.raises(ValidationError):
        NoteFindings(encounter_id="E1", findings=dup)


def test_schema_rejects_unknown_factor():
    with pytest.raises(ValidationError):
        FactorFinding(factor="astrology_sign", present=True)
