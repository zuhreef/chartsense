"""PHI de-identification gate.

Nothing in this project sends note text to a model before it passes through
``scrub()``. The scrubber targets the HIPAA Safe Harbor identifier set that
appears in these notes and works in two passes:

1. **Anchored pass** - identifiers are read out of labelled header fields
   (``Patient:``, ``MRN:``, ``Attending:`` ...). These are high precision and,
   critically, they teach the scrubber the patient and provider names.
2. **Propagation pass** - every literal harvested in pass 1 (plus each of its
   name parts) is masked everywhere else it appears, which is what catches the
   free-text mentions ("Arun was admitted through the emergency department")
   that pattern-only scrubbers miss.

A ``ScrubResult`` keeps the surrogate -> original mapping so a downstream
prediction can be re-linked to a patient *inside* the trust boundary. The
mapping is never passed to a model provider.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

# --------------------------------------------------------------------------- #
# pattern detectors
# --------------------------------------------------------------------------- #
MONTHS = (r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
          r"(?:uary|ruary|ch|il|e|y|ust|ember|ober|tember)?\.?")

#: labelled header fields. Written tolerantly on purpose: real charts vary the
#: label ("MRN:", "MR#", "Medical Record No.:") far more than they vary the value.
LABELLED = [
    ("NAME", re.compile(
        r"(?im)^(?:patient(?:\s*name)?|pt\.?\s*name|name/mrn)\s*[-:.]{0,3}\s*"
        r"([A-Z][\w'-]+(?:,\s*|\s+)[A-Z][\w'-]+)")),
    ("MRN", re.compile(
        r"(?i)\b(?:mrn|mr\s*#|medical\s+record\s*(?:no|number|#)?)[\s#:.]*"
        r"([A-Z]?\d{5,10})\b")),
    ("MEMBER_ID", re.compile(r"(?i)(?<=member id: )([A-Z]?\d{6,12})")),
    ("PROVIDER", re.compile(r"(?im)^(?:attending|signed|provider)\s*[-:]\s*(.+?)(?=\s{2,}|$)")),
    ("ADDRESS", re.compile(r"(?im)^(?:home\s+)?address\s*[-:]\s*(.+?)$")),
]

PATTERNS = [
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    # (213) 555-0142 | 213.555.0142 | 213-555-0142 | +1 213 555 0142 | 555-0142 (ext 12)
    ("PHONE", re.compile(r"(?:\+1[ .-]?)?\(?\b\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b")),
    ("PHONE", re.compile(r"\b\d{3}[.-]\d{4}\b(?:\s*\(ext[^)]*\))?")),
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[A-Za-z]{2,}\b")),
    ("URL", re.compile(r"https?://\S+")),
    ("DATE", re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")),
    ("DATE", re.compile(r"\b\d{4}-\d{2}-\d{2}\b")),
    ("DATE", re.compile(rf"\b{MONTHS}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b")),
    ("DATE", re.compile(rf"\b\d{{1,2}}\s+{MONTHS}\s+\d{{4}}\b")),
    # clinician references, including initial-plus-surname signature blocks
    ("PROVIDER", re.compile(r"\bDr\.\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?")),
    ("PROVIDER", re.compile(r"\b[A-Z]\.\s*[A-Z][a-z]+,\s*(?:MD|DO|NP|PA-?C?|RN)\b")),
    ("PROVIDER", re.compile(r"\b[A-Z][a-z]+\s+[A-Z][a-z]+,\s*(?:MD|DO|NP|PA-?C?|RN)\b")),
    # honorific + surname, and the "goes by" alias pattern
    ("NAME", re.compile(r"\b(?:Mr|Ms|Mrs|Miss)\.?\s+([A-Z][a-z]+)")),
    ("NAME", re.compile(
        r"(?i)(?:prefers to be called|goes by|also known as|aka)\s+([A-Z][a-z]+)")),
    ("HOSPITAL", re.compile(
        r"\b(?:[A-Z][\w.'-]+\s){1,4}"
        r"(?:Hospital|Medical Center|Health System|Clinic|Medical Group)\b")),
    # informal site references: "Lakeshore ED", "Grandview ICU"
    ("HOSPITAL", re.compile(r"\b[A-Z][\w.'-]+(?:\s[A-Z][\w.'-]+)?\s(?:ED|ER|ICU|NICU)\b")),
    ("ADDRESS", re.compile(r"\b\d{1,5}\s+(?:[A-Z][\w.'-]*\s){1,3}"
                           r"(?:Ave|St|Dr|Rd|Blvd|Ct|Pkwy|Ln|Way|Camino)\b\.?")),
    ("ADDRESS", re.compile(r"\bP\.?O\.? Box\s+\d{1,6}\b")),
    ("ZIP", re.compile(r"\b\d{5}(?:-\d{4})?\b")),
]

AGE_FIELD = re.compile(r"(?<=Age/Sex: )(\d{2,3})")
STOPWORD_TOKENS = {"the", "and", "of", "at", "in", "dr", "mr", "mrs", "ms"}


@dataclass(frozen=True)
class PhiSpan:
    start: int
    end: int
    type: str
    text: str


@dataclass
class ScrubResult:
    text: str
    spans: list[PhiSpan]
    mapping: dict[str, str] = field(default_factory=dict)

    @property
    def n_redacted(self) -> int:
        return len(self.spans)


def _merge(spans: Iterable[PhiSpan]) -> list[PhiSpan]:
    """Resolve overlaps, preferring the longer span (then the earlier start)."""
    ordered = sorted(spans, key=lambda s: (s.start, -(s.end - s.start)))
    out: list[PhiSpan] = []
    for sp in ordered:
        if out and sp.start < out[-1].end:
            if (sp.end - sp.start) > (out[-1].end - out[-1].start):
                out[-1] = sp
            continue
        out.append(sp)
    return out


def detect(text: str) -> list[PhiSpan]:
    """Return every PHI span the scrubber can find, overlaps resolved."""
    found: list[PhiSpan] = []
    literals: list[tuple[str, str]] = []  # (literal, type)

    for kind, rx in LABELLED:
        for m in rx.finditer(text):
            g = 1 if rx.groups else 0
            value = m.group(g).strip()
            if not value:
                continue
            start = m.start(g)
            found.append(PhiSpan(start, start + len(value), kind, value))
            literals.append((value, kind))

    for kind, rx in PATTERNS:
        for m in rx.finditer(text):
            g = 1 if rx.groups else 0
            value = m.group(g)
            k = "ADDRESS" if kind == "ZIP" else kind
            found.append(PhiSpan(m.start(g), m.end(g), k, value))
            if kind in ("PROVIDER", "HOSPITAL", "NAME"):
                literals.append((value, kind))

    m = AGE_FIELD.search(text)
    if m and int(m.group(0)) > 89:  # Safe Harbor: ages over 89 are identifiers
        found.append(PhiSpan(m.start(), m.end(), "AGE_90_PLUS", m.group(0)))

    # propagation pass - mask harvested literals and their parts anywhere else
    parts: set[tuple[str, str]] = set()
    for value, kind in literals:
        parts.add((value, kind))
        if kind in ("NAME", "PROVIDER", "HOSPITAL"):
            for tok in re.split(r"[\s,]+", value):
                tok = tok.strip(".'")
                if len(tok) > 2 and tok.lower() not in STOPWORD_TOKENS and tok[0].isupper():
                    parts.add((tok, kind))
    for value, kind in parts:
        for m2 in re.finditer(rf"\b{re.escape(value)}\b", text):
            found.append(PhiSpan(m2.start(), m2.end(), kind, m2.group(0)))

    return _merge(found)


def scrub(text: str, spans: list[PhiSpan] | None = None) -> ScrubResult:
    """Replace detected PHI with typed surrogates such as ``[NAME_1]``."""
    spans = detect(text) if spans is None else _merge(spans)
    counters: dict[str, int] = {}
    seen: dict[str, str] = {}
    mapping: dict[str, str] = {}
    out: list[str] = []
    cursor = 0
    for sp in spans:
        key = f"{sp.type}::{sp.text.lower()}"
        if key not in seen:
            counters[sp.type] = counters.get(sp.type, 0) + 1
            token = f"[{sp.type}_{counters[sp.type]}]"
            seen[key] = token
            mapping[token] = sp.text
        out.append(text[cursor:sp.start])
        out.append(seen[key])
        cursor = sp.end
    out.append(text[cursor:])
    return ScrubResult("".join(out), spans, mapping)


def assert_clean(scrubbed: str, mapping: dict[str, str]) -> None:
    """Fail closed: raise if any redacted literal survived into the output."""
    for token, original in mapping.items():
        if len(original) > 3 and re.search(rf"\b{re.escape(original)}\b", scrubbed):
            raise ValueError(f"PHI leak: {token} value still present after scrub")
