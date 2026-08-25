"""Run an extraction tier over the note corpus.

Usage::

    python -m chartsense.extract.pipeline --provider rules
    python -m chartsense.extract.pipeline --provider learned
    python -m chartsense.extract.pipeline --provider llm --limit 200 --workers 8

Every provider receives *de-identified* text; scrubbing happens here, once, so
no tier can accidentally be handed raw PHI.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from chartsense.config import INTERIM_DIR, RAW_DIR
from chartsense.deid.scrub import assert_clean, scrub
from chartsense.extract import rules
from chartsense.extract.schema import NoteFindings

Provider = Callable[[str, str], NoteFindings]


def _load_notes(split: str | None, limit: int | None) -> list[dict]:
    out = []
    with (RAW_DIR / "notes.jsonl").open() as fh:
        for line in fh:
            n = json.loads(line)
            if split and n["split"] != split:
                continue
            out.append(n)
            if limit and len(out) >= limit:
                break
    return out


def get_provider(name: str, model: str | None = None) -> tuple[Provider, object | None]:
    if name == "rules":
        return (lambda text, eid: rules.extract(text, eid)), None
    if name == "learned":
        from chartsense.extract.learned import LearnedExtractor
        ex = LearnedExtractor.load()
        return (lambda text, eid: ex.extract(text, eid)), ex
    if name == "llm":
        from chartsense.extract.llm import DEFAULT_MODEL, LLMExtractor
        ex = LLMExtractor(model=model or DEFAULT_MODEL)
        return (lambda text, eid: ex.extract(text, eid, pre_scrubbed=True)), ex
    raise ValueError(f"unknown provider: {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="rules", choices=["rules", "learned", "llm"])
    ap.add_argument("--split", default=None, help="train | test | omit for all")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    notes = _load_notes(args.split, args.limit)
    fn, holder = get_provider(args.provider, args.model)

    def run(note: dict) -> dict:
        res = scrub(note["text"])
        assert_clean(res.text, res.mapping)
        findings = fn(res.text, note["encounter_id"])
        return {
            "encounter_id": note["encounter_id"],
            "split": note["split"],
            "uses_rare_phrasing": note["uses_rare_phrasing"],
            "provider": findings.provider,
            "predicted": findings.as_dict(),
            "gold": note["gold_factors"],
            "evidence": {f.factor: f.evidence for f in findings.findings if f.present},
            "n_redactions": res.n_redacted,
        }

    if args.workers > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(run, notes))
    else:
        rows = [run(n) for n in notes]

    out = INTERIM_DIR / (args.out or f"findings_{args.provider}.jsonl")
    with out.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"{args.provider}: {len(rows):,} notes -> {out}")
    if holder is not None and hasattr(holder, "usage"):
        print("usage:", json.dumps(holder.usage.as_dict()))


if __name__ == "__main__":
    main()
