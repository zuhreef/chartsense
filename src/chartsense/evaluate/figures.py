"""Render the report figures used in the README."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from chartsense.config import FIGURES_DIR, REPORTS_DIR  # noqa: E402

INK = "#1f2933"
BLUE = "#2f6f9f"
TEAL = "#2a9d8f"
SAND = "#c8862c"
GREY = "#9aa5b1"
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.edgecolor": GREY,
                     "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def _model() -> dict:
    return json.loads((REPORTS_DIR / "model_eval.json").read_text())


def roc() -> None:
    m = _model()
    fig, ax = plt.subplots(figsize=(4.4, 4))
    for name, color in (("structured", GREY), ("extracted", BLUE), ("oracle", TEAL)):
        c = m[name]["roc_curve"]
        ax.plot(c["fpr"], c["tpr"], color=color, lw=2,
                label=f"{name} · AUROC {m[name]['auroc']:.3f}")
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls=":")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("30-day readmission · test split")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc.png")
    plt.close(fig)


def calibration() -> None:
    m = _model()
    fig, ax = plt.subplots(figsize=(4.4, 4))
    ax.plot([0, 0.6], [0, 0.6], color=GREY, lw=0.8, ls=":")
    for name, color in (("structured", GREY), ("extracted", BLUE)):
        b = m[name]["calibration"]["bins"]
        ax.plot([r["predicted"] for r in b], [r["observed"] for r in b],
                "o-", color=color, lw=1.6, ms=4,
                label=f"{name} · Brier {m[name]['brier']:.4f}")
    ax.set_xlabel("predicted risk")
    ax.set_ylabel("observed rate")
    ax.set_title("Calibration (decile bins)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "calibration.png")
    plt.close(fig)


def importance() -> None:
    m = _model()
    rows = m["permutation_importance"][:12][::-1]
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.barh([r["feature"].replace("note__", "") for r in rows],
            [r["drop_in_auroc"] for r in rows],
            color=[BLUE if r["from_notes"] else GREY for r in rows])
    ax.set_xlabel("drop in test AUROC when permuted")
    ax.set_title("Permutation importance · blue = extracted from notes")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "importance.png")
    plt.close(fig)


def extraction() -> None:
    ex = json.loads((REPORTS_DIR / "extract_eval.json").read_text())
    provs = list(ex)
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    width = 0.35
    xs = range(len(provs))
    ax.bar([x - width / 2 for x in xs],
           [ex[p].get("seen_phrasing", {}).get("macro_f1", 0) for p in provs],
           width, color=BLUE, label="phrasing seen in training")
    ax.bar([x + width / 2 for x in xs],
           [ex[p].get("unseen_phrasing", {}).get("macro_f1", 0) for p in provs],
           width, color=SAND, label="held-out phrasing")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(provs)
    ax.set_ylabel("macro F1")
    ax.set_ylim(0, 1.05)
    ax.set_title("Extraction generalisation")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "extraction.png")
    plt.close(fig)


def main() -> None:
    roc()
    calibration()
    importance()
    extraction()
    print(f"figures -> {FIGURES_DIR}")


if __name__ == "__main__":
    main()
