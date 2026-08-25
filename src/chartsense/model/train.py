"""Train and evaluate the 30-day readmission models.

Runs the same protocol over three feature sets (structured / extracted /
oracle) so the contribution of the note pipeline is measured rather than
asserted, and reports the metrics a care-management team would actually act on:

* discrimination (AUROC, AUPRC) with bootstrap confidence intervals
* calibration (Brier score, calibration-in-the-large, slope)
* the operating point - if the team can review 10% of discharges a day, what
  share of true readmissions do they see, and at what precision
* subgroup performance, because a model that only works for the majority group
  is not deployable
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from chartsense.config import REPORTS_DIR, ModelConfig
from chartsense.features.build import matrices

warnings.filterwarnings("ignore", category=UserWarning)
CFG = ModelConfig()
RNG = np.random.default_rng(CFG.seed)


def _candidates() -> dict[str, object]:
    return {
        "logistic": Pipeline([("scale", StandardScaler()),
                              ("clf", LogisticRegression(max_iter=3000, C=0.5,
                                                         random_state=CFG.seed))]),
        "hist_gbm": HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.06, max_iter=400,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
            random_state=CFG.seed),
    }


def _bootstrap_auc(y: np.ndarray, p: np.ndarray, n: int = 1000) -> tuple[float, float]:
    idx = np.arange(len(y))
    stats = []
    for _ in range(n):
        s = RNG.choice(idx, size=len(idx), replace=True)
        if len(np.unique(y[s])) < 2:
            continue
        stats.append(roc_auc_score(y[s], p[s]))
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def _bootstrap_delta(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray,
                     n: int = 1000) -> dict:
    """Paired bootstrap of AUROC(b) - AUROC(a) on the same test rows."""
    idx = np.arange(len(y))
    deltas = []
    for _ in range(n):
        s = RNG.choice(idx, size=len(idx), replace=True)
        if len(np.unique(y[s])) < 2:
            continue
        deltas.append(roc_auc_score(y[s], p_b[s]) - roc_auc_score(y[s], p_a[s]))
    deltas = np.array(deltas)
    return {
        "delta_auroc": round(float(np.mean(deltas)), 4),
        "ci95": [round(float(np.percentile(deltas, 2.5)), 4),
                 round(float(np.percentile(deltas, 97.5)), 4)],
        "p_gt_zero": round(float(np.mean(deltas > 0)), 4),
    }


def _calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges = np.unique(edges)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p <= hi)
        if m.sum() < 10:
            continue
        rows.append({"predicted": round(float(p[m].mean()), 4),
                     "observed": round(float(y[m].mean()), 4),
                     "n": int(m.sum())})
    # calibration slope: logistic regression of outcome on the logit of p
    eps = 1e-6
    logit = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    lr = LogisticRegression(max_iter=1000).fit(logit.reshape(-1, 1), y)
    return {"bins": rows,
            "slope": round(float(lr.coef_[0][0]), 4),
            "intercept": round(float(lr.intercept_[0]), 4),
            "mean_predicted": round(float(p.mean()), 4),
            "observed_rate": round(float(y.mean()), 4)}


def _operating_point(y: np.ndarray, p: np.ndarray, capacity: float) -> dict:
    k = max(int(round(len(p) * capacity)), 1)
    order = np.argsort(-p)
    flagged = order[:k]
    caught = int(y[flagged].sum())
    total = int(y.sum())
    return {
        "capacity": capacity,
        "n_flagged": k,
        "recall_at_capacity": round(caught / max(total, 1), 4),
        "precision_at_capacity": round(caught / k, 4),
        "lift_vs_random": round((caught / k) / max(y.mean(), 1e-9), 3),
        "threshold": round(float(p[order[k - 1]]), 4),
    }


def _subgroups(test: pd.DataFrame, y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    out = {}
    for col in CFG.fairness_slices:
        rows = []
        for value, g in test.groupby(col, observed=True):
            m = g.index.to_numpy()
            yg, pg = y[m], p[m]
            if len(yg) < 60 or len(np.unique(yg)) < 2:
                continue
            flagged = pg >= thr
            rows.append({
                "group": str(value),
                "n": int(len(yg)),
                "event_rate": round(float(yg.mean()), 4),
                "auroc": round(float(roc_auc_score(yg, pg)), 4),
                "flag_rate": round(float(flagged.mean()), 4),
                "sensitivity_at_thr": round(float(flagged[yg == 1].mean()), 4),
                "fpr_at_thr": round(float(flagged[yg == 0].mean()), 4),
            })
        if rows:
            aurocs = [r["auroc"] for r in rows]
            sens = [r["sensitivity_at_thr"] for r in rows]
            out[col] = {"groups": rows,
                        "auroc_spread": round(max(aurocs) - min(aurocs), 4),
                        "sensitivity_spread": round(max(sens) - min(sens), 4)}
    return out


def run(provider: str = "rules") -> dict:
    train, test, y_train, y_test, sets = matrices(provider)
    cv = StratifiedKFold(n_splits=CFG.n_splits, shuffle=True, random_state=CFG.seed)
    results: dict[str, dict] = {}
    probs: dict[str, np.ndarray] = {}

    for name, cols in sets.items():
        X_tr, X_te = train[cols].to_numpy(), test[cols].to_numpy()
        scored = {}
        for cand, est in _candidates().items():
            scored[cand] = float(np.mean(cross_val_score(
                est, X_tr, y_train, cv=cv, scoring="roc_auc")))
        best = max(scored, key=scored.get)
        model = CalibratedClassifierCV(_candidates()[best], method=CFG.calibration_method, cv=5)
        model.fit(X_tr, y_train)
        p = model.predict_proba(X_te)[:, 1]
        probs[name] = p

        lo, hi = _bootstrap_auc(y_test, p)
        op = _operating_point(y_test, p, CFG.review_capacity)
        results[name] = {
            "n_features": len(cols),
            "cv_auroc_by_model": {k: round(v, 4) for k, v in scored.items()},
            "selected_model": best,
            "auroc": round(float(roc_auc_score(y_test, p)), 4),
            "auroc_ci95": [round(lo, 4), round(hi, 4)],
            "auprc": round(float(average_precision_score(y_test, p)), 4),
            "brier": round(float(brier_score_loss(y_test, p)), 4),
            "calibration": _calibration(y_test, p),
            "operating_point": op,
            "subgroups": _subgroups(test, y_test, p, op["threshold"]),
        }

        fpr, tpr, _ = roc_curve(y_test, p)
        step = max(len(fpr) // 200, 1)
        results[name]["roc_curve"] = {"fpr": [round(float(v), 4) for v in fpr[::step]],
                                      "tpr": [round(float(v), 4) for v in tpr[::step]]}

    results["comparisons"] = {
        "extracted_vs_structured": _bootstrap_delta(y_test, probs["structured"], probs["extracted"]),
        "oracle_vs_structured": _bootstrap_delta(y_test, probs["structured"], probs["oracle"]),
        "oracle_vs_extracted": _bootstrap_delta(y_test, probs["extracted"], probs["oracle"]),
    }

    # permutation importance on the extracted model, reported on the test split
    cols = sets["extracted"]
    est = CalibratedClassifierCV(_candidates()[results["extracted"]["selected_model"]],
                                 method=CFG.calibration_method, cv=5)
    est.fit(train[cols].to_numpy(), y_train)
    imp = permutation_importance(est, test[cols].to_numpy(), y_test, n_repeats=8,
                                 random_state=CFG.seed, scoring="roc_auc")
    order = np.argsort(-imp.importances_mean)[:18]
    results["permutation_importance"] = [
        {"feature": cols[i],
         "drop_in_auroc": round(float(imp.importances_mean[i]), 5),
         "std": round(float(imp.importances_std[i]), 5),
         "from_notes": cols[i].startswith("note__")}
        for i in order]
    preds = pd.DataFrame({
        "encounter_id": test.encounter_id,
        "y": y_test,
        **{f"p_{k}": probs[k] for k in ("structured", "extracted", "oracle")},
    })
    for col in CFG.fairness_slices:
        preds[col] = test[col].astype(str).to_numpy()
    preds.to_csv(REPORTS_DIR / "test_predictions.csv", index=False)

    results["meta"] = {
        "extraction_provider": provider,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "test_event_rate": round(float(y_test.mean()), 4),
    }
    return results


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="rules")
    args = ap.parse_args()

    res = run(args.provider)
    (REPORTS_DIR / "model_eval.json").write_text(json.dumps(res, indent=2))

    print(f"{'feature set':<12}{'model':>10}{'AUROC':>8}{'95% CI':>18}"
          f"{'AUPRC':>8}{'Brier':>8}{'recall@10%':>12}")
    print("-" * 76)
    for k in ("structured", "extracted", "oracle"):
        r = res[k]
        ci = f"[{r['auroc_ci95'][0]:.3f}, {r['auroc_ci95'][1]:.3f}]"
        print(f"{k:<12}{r['selected_model']:>10}{r['auroc']:>8.3f}{ci:>18}"
              f"{r['auprc']:>8.3f}{r['brier']:>8.4f}"
              f"{r['operating_point']['recall_at_capacity']:>12.3f}")
    c = res["comparisons"]["extracted_vs_structured"]
    print(f"\nnote features add {c['delta_auroc']:+.4f} AUROC "
          f"(95% CI {c['ci95'][0]:+.4f} to {c['ci95'][1]:+.4f})")
    print("top permutation-importance features:")
    for row in res["permutation_importance"][:8]:
        tag = "note" if row["from_notes"] else "structured"
        print(f"  {row['feature']:<32}{row['drop_in_auroc']:>8.4f}  [{tag}]")


if __name__ == "__main__":
    main()
