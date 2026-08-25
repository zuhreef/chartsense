import json

import pytest

from chartsense.config import RAW_DIR, GenConfig
from chartsense.data.generate import generate
from chartsense.deid.scrub import assert_clean, detect, scrub


@pytest.fixture(scope="module")
def notes():
    """Notes to scrub: the generated corpus if present, otherwise a fresh sample.

    The suite must pass on a clean clone, where data/raw/ does not exist yet
    because it is generated rather than committed.
    """
    path = RAW_DIR / "notes.jsonl"
    if path.exists():
        with path.open() as fh:
            return [json.loads(line) for line, _ in zip(fh, range(25))]
    return generate(GenConfig(n_patients=25, seed=101))[1]


def test_gold_spans_are_consistent_with_text(notes):
    for note in notes:
        for s in note["phi_spans"]:
            assert note["text"][s["start"]:s["end"]] == s["text"]


def test_no_identifier_survives_scrubbing(notes):
    for note in notes:
        result = scrub(note["text"])
        assert_clean(result.text, result.mapping)
        for span in note["phi_spans"]:
            if len(span["text"]) > 3:
                assert span["text"] not in result.text


def test_age_over_89_is_treated_as_phi():
    old = "Patient: Ida Stroud    MRN: 1234567\nDOB: 01/01/1930    Age/Sex: 94 F\n"
    young = old.replace("94 F", "74 F")
    assert any(s.type == "AGE_90_PLUS" for s in detect(old))
    assert not any(s.type == "AGE_90_PLUS" for s in detect(young))


def test_name_is_masked_in_narrative_not_just_the_header():
    text = ("Patient: Marcus Whitfield    MRN: 4820193\n"
            "Marcus was admitted overnight and Mr. Whitfield improved by day two.\n")
    out = scrub(text).text
    assert "Marcus" not in out and "Whitfield" not in out


def test_surrogates_are_stable_within_a_note():
    text = "Attending: Dr. Elaine Ruiz\nCare discussed with Dr. Elaine Ruiz today.\n"
    out = scrub(text).text
    assert out.count("[PROVIDER_1]") == 2


def test_assert_clean_raises_on_leak():
    with pytest.raises(ValueError):
        assert_clean("contact Elaine Ruiz", {"[PROVIDER_1]": "Elaine Ruiz"})
