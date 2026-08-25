"""End-to-end smoke test on a small generated cohort."""
from __future__ import annotations

import numpy as np

from chartsense.config import GenConfig
from chartsense.data.adversarial import build_note as build_adversarial_note
from chartsense.data.generate import generate
from chartsense.deid.scrub import assert_clean, detect, scrub
from chartsense.extract import rules
from chartsense.evaluate.extract_eval import score


def test_generated_cohort_is_well_formed():
    df, notes = generate(GenConfig(n_patients=120, seed=7))
    assert len(df) == len(notes) == 120
    assert set(df.split) == {"train", "test"}
    assert 0.05 < df.readmit_30d.mean() < 0.35
    assert all(len(n["phi_spans"]) >= 10 for n in notes)


def test_rare_phrasings_only_appear_in_the_test_split():
    _, notes = generate(GenConfig(n_patients=200, seed=11))
    assert all(n["split"] == "test" for n in notes if n["uses_rare_phrasing"])


def test_full_note_round_trip_scrub_then_extract():
    _, notes = generate(GenConfig(n_patients=40, seed=3))
    rows = []
    for n in notes:
        res = scrub(n["text"])
        assert_clean(res.text, res.mapping)
        found = rules.extract(res.text, n["encounter_id"])
        rows.append({"gold": n["gold_factors"], "predicted": found.as_dict(),
                     "split": n["split"], "uses_rare_phrasing": n["uses_rare_phrasing"]})
    result = score(rows)
    assert result["macro_f1"] > 0.6  # sanity floor, not a target


def test_adversarial_notes_are_fully_scrubbed():
    rng = np.random.default_rng(5)
    for _ in range(40):
        note = build_adversarial_note(rng)
        covered = set()
        for s in detect(note["text"]):
            covered.update(range(s.start, s.end))
        for gold in note["phi_spans"]:
            assert set(range(gold["start"], gold["end"])) & covered, (
                f"missed {gold['type']}: {gold['text']!r}")
