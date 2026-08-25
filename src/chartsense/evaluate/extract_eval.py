"""Score extraction tiers against gold factor labels.

The headline table is deliberately split by phrasing:

* **seen phrasing** - wording that also appears in the training split
* **unseen phrasing** - paraphrases held out of training entirely

That split is the whole argument for spending money on an LLM tier: pattern
and n-gram methods do fine on wording they have seen and fall over on wording
they have not.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from chartsense.config import INTERIM_DIR, REPORTS_DIR
from chartsense.data.vocab import FACTOR_KEYS


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f = 2 * p * r / max(p + r, 1e-9)
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "tp": tp, "fp": fp, "fn": fn}


def score(rows: list[dict]) -> dict:
    per_factor = {}
    micro = [0, 0, 0]
    for k in FACTOR_KEYS:
        tp = fp = fn = 0
        for r in rows:
            g, p = r["gold"][k], r["predicted"][k]
            tp += g == 1 and p == 1
            fp += g == 0 and p == 1
            fn += g == 1 and p == 0
        per_factor[k] = _prf(tp, fp, fn)
        micro[0] += tp
        micro[1] += fp
        micro[2] += fn
    macro_f1 = sum(v["f1"] for v in per_factor.values()) / len(per_factor)
    exact = sum(all(r["gold"][k] == r["predicted"][k] for k in FACTOR_KEYS) for r in rows)
    return {
        "n_notes": len(rows),
        "macro_f1": round(macro_f1, 4),
        "micro": _prf(*micro),
        "exact_note_match": round(exact / max(len(rows), 1), 4),
        "per_factor": per_factor,
    }


def evaluate(path: Path) -> dict:
    rows = [json.loads(l) for l in path.open()]
    test = [r for r in rows if r["split"] == "test"] or rows
    seen = [r for r in test if not r["uses_rare_phrasing"]]
    unseen = [r for r in test if r["uses_rare_phrasing"]]
    out = {"provider": rows[0]["provider"], "overall": score(test)}
    if seen:
        out["seen_phrasing"] = score(seen)
    if unseen:
        out["unseen_phrasing"] = score(unseen)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--providers", nargs="*", default=["rules", "learned", "llm"])
    args = ap.parse_args()

    report = {}
    for prov in args.providers:
        path = INTERIM_DIR / f"findings_{prov}.jsonl"
        if not path.exists():
            print(f"[skip] {prov}: {path.name} not found")
            continue
        report[prov] = evaluate(path)

    (REPORTS_DIR / "extract_eval.json").write_text(json.dumps(report, indent=2))
    hdr = f"{'provider':<10}{'n':>7}{'macro F1':>10}{'seen':>9}{'unseen':>9}{'exact':>8}"
    print(hdr)
    print("-" * len(hdr))
    for prov, res in report.items():
        print(f"{prov:<10}{res['overall']['n_notes']:>7,}"
              f"{res['overall']['macro_f1']:>10.3f}"
              f"{res.get('seen_phrasing', {}).get('macro_f1', float('nan')):>9.3f}"
              f"{res.get('unseen_phrasing', {}).get('macro_f1', float('nan')):>9.3f}"
              f"{res['overall']['exact_note_match']:>8.3f}")


if __name__ == "__main__":
    main()
