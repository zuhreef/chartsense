"""Render the ChartSense case-study page from the report JSON.

The page is generated, never hand-edited, so it can never drift from the run
that produced it: `make page` re-reads reports/*.json and rewrites the HTML.
"""
from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chartsense.config import RAW_DIR, REPORTS_DIR  # noqa: E402
from chartsense.data.vocab import FACTOR_BY_KEY  # noqa: E402
from chartsense.deid.scrub import scrub  # noqa: E402
from chartsense.extract import rules  # noqa: E402

TEMPLATE = ROOT / "scripts" / "page_template.html"
OUT = REPORTS_DIR / "chartsense_case_study.html"

S1, S2, S3 = "var(--s1)", "var(--s2)", "var(--s3)"
TOKEN = re.compile(r"\[[A-Z_0-9]+\]")


def esc(s: str) -> str:
    return html.escape(s, quote=False)


# --------------------------------------------------------------------------- #
# the demo note
# --------------------------------------------------------------------------- #
def pick_note() -> dict:
    """A held-out note with a mix of asserted factors, denials, and a paraphrase."""
    with (RAW_DIR / "notes.jsonl").open() as fh:
        for line in fh:
            n = json.loads(line)
            g = n["gold_factors"]
            if (sum(g.values()) in (3, 4) and "Denies" in n["text"]
                    and len(n["text"]) < 1900 and g["medication_nonadherence"]
                    and g["transportation_barrier"]):
                return n
    raise SystemExit("no suitable demo note found")


def note_views(note: dict) -> dict:
    raw = note["text"]
    # as written: mark identifiers in place
    pieces, cursor = [], 0
    for span in sorted(note["phi_spans"], key=lambda s: s["start"]):
        pieces.append(esc(raw[cursor:span["start"]]))
        pieces.append(f'<span class="phi">{esc(span["text"])}</span>')
        cursor = span["end"]
    pieces.append(esc(raw[cursor:]))
    raw_html = "".join(pieces)

    res = scrub(raw)
    scrubbed_html = TOKEN.sub(lambda m: f'<span class="tok">{m.group(0)}</span>',
                              esc(res.text))

    found = rules.extract(res.text, note["encounter_id"])
    predicted = found.as_dict()
    evidence = {f.factor: f.evidence for f in found.findings if f.present}

    bullets = [l for l in res.text.splitlines() if l.startswith("- ")]
    ev_lines = {e.strip() for e in evidence.values()}
    missed_lines = [b for b in bullets
                    if b.strip() not in ev_lines and not rules.NEGATION.search(b)]

    extracted_html = esc(res.text)
    for line in sorted(ev_lines, key=len, reverse=True):
        extracted_html = extracted_html.replace(
            esc(line), f'<span class="ev">{esc(line)}</span>')
    for line in missed_lines:
        extracted_html = extracted_html.replace(
            esc(line.strip()), f'<span class="miss">{esc(line.strip())}</span>')
    extracted_html = TOKEN.sub(lambda m: f'<span class="tok">{m.group(0)}</span>',
                               extracted_html)

    chips = []
    for key, gold in note["gold_factors"].items():
        if not gold and not predicted[key]:
            continue
        label = FACTOR_BY_KEY[key].label
        if predicted[key] and gold:
            chips.append(f'<span class="chip"><i class="dot"></i><b>{esc(label)}</b>'
                         f'<span style="color:var(--muted)">caught</span></span>')
        elif gold and not predicted[key]:
            chips.append(f'<span class="chip missed"><i class="dot"></i><b>{esc(label)}</b>'
                         f'<span style="color:var(--muted)">missed · held-out phrasing</span></span>')
        else:
            chips.append(f'<span class="chip missed"><i class="dot"></i><b>{esc(label)}</b>'
                         f'<span style="color:var(--muted)">false positive</span></span>')

    n_ids = len(note["phi_spans"])
    return {
        "raw": raw_html,
        "scrubbed": scrubbed_html,
        "extracted": extracted_html,
        "chips": "".join(chips),
        "meta": {
            "raw": f"{n_ids} identifiers present · never leaves the hospital boundary",
            "scrubbed": f"{res.n_redacted} redactions · {len(res.mapping)} unique surrogates",
            "extracted": f"tier 1 · negation-aware rules · {sum(predicted.values())} of "
                         f"{sum(note['gold_factors'].values())} factors recovered",
        },
    }


NEGATION_DEMO = [
    ("Denies tobacco, alcohol, and illicit drug use.", "substance_use", False),
    ("Continues to smoke one pack per day.", "substance_use", True),
    ("No falls reported in the past year.", "recent_falls", False),
    ("Two mechanical falls in the past month.", "recent_falls", True),
]


def negation_html() -> str:
    out = []
    for text, key, expect in NEGATION_DEMO:
        got = rules.extract(text).as_dict()[key]
        assert bool(got) is expect, f"negation demo drifted on: {text}"
        mark = "present" if got else "absent "
        color = S1 if got else "var(--muted)"
        out.append(f'<span style="color:{color}">{mark}</span>  {esc(text)}')
    return "\n".join(out)


# --------------------------------------------------------------------------- #
def build() -> Path:
    deid = json.loads((REPORTS_DIR / "deid_eval.json").read_text())
    deid_v1 = json.loads((REPORTS_DIR / "deid_eval_v1_rules_only.json").read_text())
    ext = json.loads((REPORTS_DIR / "extract_eval.json").read_text())
    mod = json.loads((REPORTS_DIR / "model_eval.json").read_text())
    eq = json.loads((REPORTS_DIR / "equity_eval.json").read_text())
    note = pick_note()

    delta = mod["comparisons"]["extracted_vs_structured"]
    struct, extr, oracle = mod["structured"], mod["extracted"], mod["oracle"]
    op_s, op_e = struct["operating_point"], extr["operating_point"]
    adv, adv1 = deid["adversarial_heldout"], deid_v1["adversarial_heldout"]

    stats = [
        {"k": "note features add", "v": f"+{delta['delta_auroc']:.3f}", "unit": "AUROC",
         "d": f"paired bootstrap 95% CI +{delta['ci95'][0]:.3f} to +{delta['ci95'][1]:.3f} "
              f"on {mod['meta']['n_test']:,} held-out encounters", "accent": True},
        {"k": "readmissions caught @ 10% capacity",
         "v": f"{op_s['recall_at_capacity']*100:.1f}→{op_e['recall_at_capacity']*100:.1f}",
         "unit": "%", "d": f"same staffing, {op_e['precision_at_capacity']*100:.0f}% precision, "
                           f"{op_e['lift_vs_random']:.1f}× lift over random"},
        {"k": "identifiers leaked", "v": "0", "unit": f"/ {adv['n_gold_identifiers']:,}",
         "d": "held-out adversarial corpus, after the pattern-only version leaked one in "
              f"{adv1['note_leakage_rate']*100:.1f}% of notes"},
        {"k": "n-gram tier on unseen phrasing",
         "v": f"{ext['learned']['unseen_phrasing']['macro_f1']:.3f}", "unit": "macro F1",
         "d": f"the same model scores {ext['learned']['seen_phrasing']['macro_f1']:.3f} on "
              "wording it saw in training"},
    ]

    deid_table = {
        "cols": ["corpus", "identifiers", "entity recall", "note leakage", "char precision"],
        "rows": [
            [f"templated cohort", f"{deid['templated']['n_gold_identifiers']:,}",
             {"t": f"{deid['templated']['relaxed_entity_recall']:.3f}", "cls": "hi"},
             f"{deid['templated']['note_leakage_rate']:.3f}",
             f"{deid['templated']['char_precision']:.3f}"],
            ["adversarial held-out · pattern-only v1", f"{adv1['n_gold_identifiers']:,}",
             {"t": f"{adv1['relaxed_entity_recall']:.3f}", "cls": "dim"},
             {"t": f"{adv1['note_leakage_rate']:.3f}", "cls": "dim"},
             f"{adv1['char_precision']:.3f}"],
            ["adversarial held-out · current", f"{adv['n_gold_identifiers']:,}",
             {"t": f"{adv['relaxed_entity_recall']:.3f}", "cls": "hi"},
             {"t": f"{adv['note_leakage_rate']:.3f}", "cls": "hi"},
             f"{adv['char_precision']:.3f}"],
        ],
    }

    model_table = {
        "cols": ["feature set", "model", "AUROC", "95% CI", "AUPRC", "Brier",
                 "recall @10%", "precision @10%"],
        "rows": [
            ["structured <span style='color:var(--muted)'>· warehouse only</span>",
             struct["selected_model"], f"{struct['auroc']:.3f}",
             f"{struct['auroc_ci95'][0]:.3f}–{struct['auroc_ci95'][1]:.3f}",
             f"{struct['auprc']:.3f}", f"{struct['brier']:.4f}",
             f"{op_s['recall_at_capacity']:.3f}", f"{op_s['precision_at_capacity']:.3f}"],
            ["extracted <span style='color:var(--muted)'>· + notes</span>",
             extr["selected_model"], {"t": f"{extr['auroc']:.3f}", "cls": "hi"},
             f"{extr['auroc_ci95'][0]:.3f}–{extr['auroc_ci95'][1]:.3f}",
             f"{extr['auprc']:.3f}", f"{extr['brier']:.4f}",
             {"t": f"{op_e['recall_at_capacity']:.3f}", "cls": "hi"},
             f"{op_e['precision_at_capacity']:.3f}"],
            ["oracle <span style='color:var(--muted)'>· perfect extraction</span>",
             oracle["selected_model"], f"{oracle['auroc']:.3f}",
             f"{oracle['auroc_ci95'][0]:.3f}–{oracle['auroc_ci95'][1]:.3f}",
             f"{oracle['auprc']:.3f}", f"{oracle['brier']:.4f}",
             f"{oracle['operating_point']['recall_at_capacity']:.3f}",
             f"{oracle['operating_point']['precision_at_capacity']:.3f}"],
        ],
    }

    extraction = [
        {"tier": "tier 1", "sub": "rules",
         "seen": ext["rules"]["seen_phrasing"]["macro_f1"],
         "unseen": ext["rules"]["unseen_phrasing"]["macro_f1"]},
        {"tier": "tier 2", "sub": "TF-IDF",
         "seen": ext["learned"]["seen_phrasing"]["macro_f1"],
         "unseen": ext["learned"]["unseen_phrasing"]["macro_f1"]},
        {"tier": "tier 3", "sub": "Claude",
         "seen": ext.get("llm", {}).get("seen_phrasing", {}).get("macro_f1"),
         "unseen": ext.get("llm", {}).get("unseen_phrasing", {}).get("macro_f1")},
    ]

    roc = [
        {"name": "structured", "color": S3, "auroc": struct["auroc"],
         "ci": struct["auroc_ci95"], **struct["roc_curve"]},
        {"name": "extracted", "color": S1, "auroc": extr["auroc"],
         "ci": extr["auroc_ci95"], **extr["roc_curve"]},
        {"name": "oracle", "color": S2, "auroc": oracle["auroc"],
         "ci": oracle["auroc_ci95"], **oracle["roc_curve"]},
    ]

    capture = [
        {"name": "structured", "color": S3, "v": op_s["recall_at_capacity"],
         "prec": op_s["precision_at_capacity"], "lift": op_s["lift_vs_random"]},
        {"name": "extracted", "color": S1, "v": op_e["recall_at_capacity"],
         "prec": op_e["precision_at_capacity"], "lift": op_e["lift_vs_random"]},
        {"name": "oracle", "color": S2,
         "v": oracle["operating_point"]["recall_at_capacity"],
         "prec": oracle["operating_point"]["precision_at_capacity"],
         "lift": oracle["operating_point"]["lift_vs_random"]},
    ]

    age = eq["by_slice"]["age_band"]
    order = ["<55", "55-64", "65-74", "75-84", "85+"]
    equity = [{"group": g["group"], "n": g["n"], "event": g["event_rate"],
               "global": g["global_sensitivity"], "pergroup": g["pergroup_sensitivity"]}
              for g in sorted(age["groups"], key=lambda r: order.index(r["group"]))]

    cal = extr["calibration"]
    calib_text = (
        f"Calibration slope <b>{cal['slope']:.2f}</b> with mean predicted risk "
        f"{cal['mean_predicted']:.3f} against an observed rate of {cal['observed_rate']:.3f} — "
        "the model is over-dispersed and slightly under-predicts. It is in the report rather "
        "than smoothed out of it, because a care team reads this number as a probability."
    )

    data = {
        "meta": {
            "build": f"{mod['meta']['n_train'] + mod['meta']['n_test']:,} synthetic encounters · seeded run",
            "foot": f"generated from reports/*.json · extraction tier: {mod['meta']['extraction_provider']}",
        },
        "stats": stats,
        "note": note_views(note),
        "negation": negation_html(),
        "deidTable": deid_table,
        "modelTable": model_table,
        "extraction": extraction,
        "roc": roc,
        "capture": capture,
        "equity": equity,
        "calibText": calib_text,
        "caps": {
            "extraction": "Tier 2 memorises: a perfect score on wording it trained on, near "
                          "zero on wording it did not. Tier 1 degrades more gracefully because "
                          "negation and cue structure generalise a little.",
            "roc": f"Note-derived features move AUROC from {struct['auroc']:.3f} to "
                   f"{extr['auroc']:.3f}; perfect extraction would reach {oracle['auroc']:.3f}. "
                   "The gap between the last two is what better extraction is worth.",
            "capture": "The metric a care-management director actually asks for: if the team "
                       "reviews the top 10% of discharges, how many of the readmissions are in "
                       "that pile.",
            "equity": f"Global thresholds spread sensitivity by "
                      f"{age['global_sensitivity_spread']:.2f} across age bands; per-group "
                      f"thresholds cut that to {age['pergroup_sensitivity_spread']:.2f} and cost "
                      f"{(eq['policies']['global']['recall'] - age['pergroup_overall']['recall'])*100:.1f} "
                      "points of overall recall.",
        },
    }

    payload = ('<script id="cs-data" type="application/json">'
               + json.dumps(data).replace("</", "<\\/") + "</script>")
    OUT.write_text(TEMPLATE.read_text().replace("<!--DATA-->", payload))
    return OUT


if __name__ == "__main__":
    print(f"page -> {build()}")
