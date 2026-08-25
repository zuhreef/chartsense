"""Score the de-identification gate against gold PHI spans.

Reports the two metrics that matter for a privacy gate:

* **relaxed entity recall** - share of gold identifiers touched by at least one
  redaction (the i2b2 de-identification convention)
* **note-level leakage** - share of notes where any identifier survived intact,
  which is the number a compliance reviewer actually asks about
"""
from __future__ import annotations

import json
from collections import defaultdict

from chartsense.config import RAW_DIR, REPORTS_DIR
from chartsense.deid.scrub import detect


def _char_set(spans) -> set[int]:
    out: set[int] = set()
    for s in spans:
        start = s["start"] if isinstance(s, dict) else s.start
        end = s["end"] if isinstance(s, dict) else s.end
        out.update(range(start, end))
    return out


def evaluate(corpus: str = "notes.jsonl", limit: int | None = None,
             slice_filter: str | None = None) -> dict:
    tp = fp = fn = 0
    ent_total = defaultdict(int)
    ent_hit = defaultdict(int)
    leaked_notes = 0
    n_notes = 0

    with (RAW_DIR / corpus).open() as fh:
        for i, line in enumerate(fh):
            if limit is not None and i >= limit:
                break
            note = json.loads(line)
            if slice_filter and note.get("slice") != slice_filter:
                continue
            gold = note["phi_spans"]
            pred = detect(note["text"])
            gold_chars, pred_chars = _char_set(gold), _char_set(pred)
            tp += len(gold_chars & pred_chars)
            fp += len(pred_chars - gold_chars)
            fn += len(gold_chars - pred_chars)

            leaked = False
            for g in gold:
                ent_total[g["type"]] += 1
                covered = set(range(g["start"], g["end"])) & pred_chars
                if covered:
                    ent_hit[g["type"]] += 1
                else:
                    leaked = True
            leaked_notes += leaked
            n_notes += 1

    char_recall = tp / max(tp + fn, 1)
    char_precision = tp / max(tp + fp, 1)
    total_ent = sum(ent_total.values())
    relaxed_recall = sum(ent_hit.values()) / max(total_ent, 1)
    return {
        "n_notes": n_notes,
        "n_gold_identifiers": total_ent,
        "char_recall": round(char_recall, 4),
        "char_precision": round(char_precision, 4),
        "relaxed_entity_recall": round(relaxed_recall, 4),
        "note_leakage_rate": round(leaked_notes / max(n_notes, 1), 4),
        "per_type_recall": {
            k: round(ent_hit[k] / ent_total[k], 4) for k in sorted(ent_total)
        },
        "per_type_support": dict(sorted(ent_total.items())),
    }


def _show(title: str, res: dict) -> None:
    print(f"\n== {title} ==")
    print(f"notes                 : {res['n_notes']:,}")
    print(f"gold identifiers      : {res['n_gold_identifiers']:,}")
    print(f"relaxed entity recall : {res['relaxed_entity_recall']:.4f}")
    print(f"char recall/precision : {res['char_recall']:.4f} / {res['char_precision']:.4f}")
    print(f"note leakage rate     : {res['note_leakage_rate']:.4f}")
    for k, v in res["per_type_recall"].items():
        print(f"  {k:14s} {v:.4f}  (n={res['per_type_support'][k]:,})")


def main() -> None:
    out = {"templated": evaluate("notes.jsonl")}
    _show("templated cohort", out["templated"])
    adv = RAW_DIR / "notes_adversarial.jsonl"
    if adv.exists():
        out["adversarial_dev"] = evaluate(adv.name, slice_filter="dev")
        out["adversarial_heldout"] = evaluate(adv.name, slice_filter="heldout")
        _show("adversarial (dev)", out["adversarial_dev"])
        _show("adversarial (held out)", out["adversarial_heldout"])
    (REPORTS_DIR / "deid_eval.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
