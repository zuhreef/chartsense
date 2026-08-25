"""Threshold policy analysis.

A single global cut-point is the default way these models get deployed and it
is also where they quietly become inequitable: because older patients score
higher on average, a global threshold sends most of the outreach capacity to
them and almost none to younger patients who are readmitted at a lower but
non-trivial rate.

This module compares two policies at the same total review capacity:

``global``     one cut-point across the cohort
``per_group``  the same capacity allocated proportionally within each group

and reports what each costs in overall recall - the trade-off a care-management
director has to make explicitly rather than inherit by accident.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from chartsense.config import REPORTS_DIR, ModelConfig

CFG = ModelConfig()


def _policy_metrics(y: np.ndarray, flagged: np.ndarray) -> dict:
    return {
        "n_flagged": int(flagged.sum()),
        "recall": round(float(flagged[y == 1].mean()), 4),
        "precision": round(float(y[flagged].mean()) if flagged.sum() else 0.0, 4),
    }


def analyse(score_col: str = "p_extracted") -> dict:
    df = pd.read_csv(REPORTS_DIR / "test_predictions.csv")
    y = df["y"].to_numpy()
    p = df[score_col].to_numpy()
    k = int(round(len(df) * CFG.review_capacity))

    global_flag = np.zeros(len(df), dtype=bool)
    global_flag[np.argsort(-p)[:k]] = True

    out = {"score": score_col, "capacity": CFG.review_capacity,
           "policies": {"global": _policy_metrics(y, global_flag)}, "by_slice": {}}

    for col in CFG.fairness_slices:
        group_flag = np.zeros(len(df), dtype=bool)
        for value, g in df.groupby(col, observed=True):
            idx = g.index.to_numpy()
            kk = max(int(round(len(idx) * CFG.review_capacity)), 1)
            group_flag[idx[np.argsort(-p[idx])[:kk]]] = True
        rows = []
        for value, g in df.groupby(col, observed=True):
            idx = g.index.to_numpy()
            if len(idx) < 60:
                continue
            rows.append({
                "group": str(value),
                "n": int(len(idx)),
                "event_rate": round(float(y[idx].mean()), 4),
                "global_flag_rate": round(float(global_flag[idx].mean()), 4),
                "global_sensitivity": round(float(global_flag[idx][y[idx] == 1].mean()), 4),
                "pergroup_sensitivity": round(float(group_flag[idx][y[idx] == 1].mean()), 4),
            })
        out["by_slice"][col] = {
            "groups": rows,
            "global_sensitivity_spread": round(
                max(r["global_sensitivity"] for r in rows)
                - min(r["global_sensitivity"] for r in rows), 4),
            "pergroup_sensitivity_spread": round(
                max(r["pergroup_sensitivity"] for r in rows)
                - min(r["pergroup_sensitivity"] for r in rows), 4),
            "pergroup_overall": _policy_metrics(y, group_flag),
        }
    return out


def main() -> None:
    res = analyse()
    (REPORTS_DIR / "equity_eval.json").write_text(json.dumps(res, indent=2))
    g = res["policies"]["global"]
    print(f"global threshold @ {res['capacity']:.0%} capacity: "
          f"recall {g['recall']:.3f}, precision {g['precision']:.3f}")
    for col, blk in res["by_slice"].items():
        pg = blk["pergroup_overall"]
        print(f"\n{col}: sensitivity spread {blk['global_sensitivity_spread']:.3f} (global) "
              f"-> {blk['pergroup_sensitivity_spread']:.3f} (per-group), "
              f"overall recall {g['recall']:.3f} -> {pg['recall']:.3f}")
        for r in blk["groups"]:
            print(f"   {r['group']:<28} n={r['n']:<6} event={r['event_rate']:.3f} "
                  f"sens {r['global_sensitivity']:.3f} -> {r['pergroup_sensitivity']:.3f}")


if __name__ == "__main__":
    main()
