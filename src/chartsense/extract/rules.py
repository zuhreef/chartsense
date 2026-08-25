"""Tier 1: negation-aware regex extractor.

This is the baseline every clinical NLP project should have to beat, and it is
also the fallback when no model provider is configured, so the repo runs
end-to-end with no API key.

The interesting part is negation. A keyword matcher that fires on "tobacco"
will mark "Denies tobacco, alcohol, and illicit drug use." as active substance
use, which is exactly the failure mode that makes clinicians distrust NLP
output. Cues are matched per sentence and suppressed when a negation trigger
precedes them within the same clause.
"""
from __future__ import annotations

import re

from chartsense.extract.schema import FactorFinding, NoteFindings

NEGATION = re.compile(
    r"\b(?:denies|denied|no|not|without|negative for|never|declines|free of|"
    r"reports no|has no|none)\b", re.I)
NEG_TERMINATOR = re.compile(r"\b(?:but|however|although|though)\b", re.I)
SENTENCE = re.compile(r"(?<=[.!?\n])\s+")

CUES: dict[str, list[re.Pattern]] = {
    "lives_alone": [
        re.compile(r"\b(?:lives|living|resides|residing)\s+(?:alone|by (?:him|her)self)", re.I),
        re.compile(r"\balone (?:at home|in (?:a|an|the))", re.I),
        re.compile(r"\bwithout in-home support\b", re.I),
    ],
    "transportation_barrier": [
        re.compile(r"\b(?:no|limited|lack(?:s|ing)? (?:of )?|unreliable)\s+\w{0,12}\s?transportation", re.I),
        re.compile(r"\btransportation (?:barrier|barriers|difficulties|issues|problems)\b", re.I),
        re.compile(r"\brelies on (?:neighbors|friends|others) for rides\b", re.I),
        re.compile(r"\bcould not get a ride\b", re.I),
    ],
    "medication_nonadherence": [
        re.compile(r"\bnon-?adheren(?:t|ce)\b", re.I),
        re.compile(r"\b(?:missing|missed|skipping|skipped|stretched)\s+\w{0,10}\s?doses?\b", re.I),
        re.compile(r"\bdifficulty affording medications?\b", re.I),
        re.compile(r"\bnot taking (?:his|her|their) medications?\b", re.I),
    ],
    "food_insecurity": [
        re.compile(r"\bfood insecur(?:e|ity)\b", re.I),
        re.compile(r"\bdifficulty affording (?:groceries|food)\b", re.I),
        re.compile(r"\bskips? meals\b", re.I),
    ],
    "substance_use": [
        re.compile(r"\b(?:continues|continue|still|ongoing|active|current)\b[^.]{0,40}"
                   r"\b(?:smok\w+|drink\w+|alcohol|tobacco|using)\b", re.I),
        re.compile(r"\b(?:daily|heavy) (?:alcohol|drinking|tobacco) use\b", re.I),
        re.compile(r"\bactive (?:tobacco|alcohol|substance) use\b", re.I),
    ],
    "recent_falls": [
        re.compile(r"\b(?:fall|falls)\b[^.]{0,40}\b(?:past month|last week|two weeks ago|"
                   r"recent|at home)\b", re.I),
        re.compile(r"\b(?:two|three|several|multiple|\d+)\s+\w{0,12}\s?falls?\b", re.I),
        re.compile(r"\bmechanical fall\b", re.I),
    ],
    "low_health_literacy": [
        re.compile(r"\bteach-?back\b[^.]{0,40}\b(?:poor|limited|unable|did not)\b", re.I),
        re.compile(r"\b(?:limited|low|poor) health literacy\b", re.I),
        re.compile(r"\brequired repeated instruction\b", re.I),
    ],
    "caregiver_support": [
        re.compile(r"\b(?:caregiver|family|daughter|son|spouse|niece|nephew)\b[^.]{0,60}"
                   r"\b(?:support|actively involved|will manage|assists?|supervis\w+)\b", re.I),
        re.compile(r"\bhome health aide\b", re.I),
    ],
    "palliative_referral": [
        re.compile(r"\bpalliative (?:care )?(?:consult\w*|referral)\b", re.I),
        re.compile(r"\bgoals[- ]of[- ]care discussion\b", re.I),
        re.compile(r"\bhospice\b", re.I),
        re.compile(r"\bcomfort[- ]focused\b", re.I),
    ],
}


def _negated(sentence: str, cue_start: int) -> bool:
    """True if a negation trigger governs the cue at ``cue_start``."""
    prefix = sentence[:cue_start]
    last_term = None
    for m in NEG_TERMINATOR.finditer(prefix):
        last_term = m.end()
    if last_term is not None:
        prefix = prefix[last_term:]
    return NEGATION.search(prefix) is not None


def extract(text: str, encounter_id: str = "") -> NoteFindings:
    findings: list[FactorFinding] = []
    sentences = SENTENCE.split(text)
    for key, patterns in CUES.items():
        present, evidence = False, ""
        for sent in sentences:
            for rx in patterns:
                m = rx.search(sent)
                if m and not _negated(sent, m.start()):
                    present, evidence = True, sent.strip()[:400]
                    break
            if present:
                break
        findings.append(FactorFinding(factor=key, present=present, evidence=evidence,
                                      confidence=0.9 if present else 0.6))
    return NoteFindings(encounter_id=encounter_id, findings=findings, provider="rules")
