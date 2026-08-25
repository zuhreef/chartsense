"""Tier 2: a learned multi-label extractor (TF-IDF -> one-vs-rest logistic).

Trained on de-identified note text with the gold factor labels, so it never
sees PHI. It exists to answer the obvious question about tier 1 - "could you
just learn the patterns instead of writing them?" - and to show where a bag of
n-grams stops working: phrasings held out of training.

Evidence is recovered by scoring each sentence of the note with the same model
and returning the highest-scoring one, which keeps the output auditable.
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from chartsense.config import INTERIM_DIR, SEED
from chartsense.data.vocab import FACTOR_KEYS
from chartsense.extract.schema import FactorFinding, NoteFindings

MODEL_PATH = INTERIM_DIR / "extractor_tfidf.pkl"
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def _make_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                                  strip_accents="unicode", lowercase=True)),
        ("clf", LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced",
                                   random_state=SEED)),
    ])


class LearnedExtractor:
    def __init__(self, models: dict[str, Pipeline] | None = None) -> None:
        self.models: dict[str, Pipeline] = models or {}

    # ------------------------------------------------------------------ #
    def fit(self, texts: list[str], labels: list[dict[str, int]]) -> "LearnedExtractor":
        for key in FACTOR_KEYS:
            y = np.array([lab[key] for lab in labels])
            pipe = _make_pipeline()
            pipe.fit(texts, y)
            self.models[key] = pipe
        return self

    def save(self, path: Path = MODEL_PATH) -> Path:
        path.write_bytes(pickle.dumps(self.models))
        return path

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "LearnedExtractor":
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found - run `python -m chartsense.extract.learned --train` first")
        return cls(pickle.loads(path.read_bytes()))

    # ------------------------------------------------------------------ #
    def _evidence(self, key: str, text: str) -> str:
        sents = [s.strip() for s in SENT_SPLIT.split(text) if len(s.strip()) > 12]
        if not sents:
            return ""
        scores = self.models[key].decision_function(sents)
        return sents[int(np.argmax(scores))][:400]

    def extract(self, text: str, encounter_id: str = "") -> NoteFindings:
        findings = []
        for key in FACTOR_KEYS:
            p = float(self.models[key].predict_proba([text])[0, 1])
            present = p >= 0.5
            findings.append(FactorFinding(
                factor=key, present=present,
                evidence=self._evidence(key, text) if present else "",
                confidence=round(p if present else 1 - p, 3)))
        return NoteFindings(encounter_id=encounter_id, findings=findings, provider="learned")


def main() -> None:
    import argparse
    import json

    from chartsense.config import RAW_DIR
    from chartsense.deid.scrub import scrub

    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.parse_args()

    texts, labels = [], []
    with (RAW_DIR / "notes.jsonl").open() as fh:
        for line in fh:
            n = json.loads(line)
            if n["split"] != "train":
                continue
            texts.append(scrub(n["text"]).text)
            labels.append(n["gold_factors"])
    ex = LearnedExtractor().fit(texts, labels)
    ex.save()
    print(f"trained {len(FACTOR_KEYS)} one-vs-rest extractors on {len(texts):,} "
          f"de-identified training notes -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
