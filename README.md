# ChartSense

**De-identified clinical note intelligence for 30-day readmission risk.**

📊 **[Read the case study →](https://claude.ai/code/artifact/747481f1-8e14-46ce-bc89-5c75bb66e90f)** — every figure on that page is generated from `reports/*.json` by `make page`.

Hospital data warehouses are good at what was *coded* and blind to what was
*written down*. The reasons a patient comes back in thirty days — nobody at home,
no ride to the follow-up appointment, doses being skipped because of cost — are
almost always in the discharge note and almost never in a structured field.

ChartSense is an end-to-end pipeline that gets that signal out of the notes
without ever letting PHI leave the trust boundary, and then measures what it is
actually worth:

| feature set | what the model sees | test AUROC | recall @ 10% review capacity |
|---|---|---|---|
| `structured` | warehouse only — demographics, utilisation, labs, disposition | **0.668** [0.644, 0.690] | 0.201 |
| `extracted` | structured **+ factors pulled out of the notes** | **0.717** [0.693, 0.739] | **0.263** |
| `oracle` | structured + gold factor labels (extraction ceiling) | **0.766** [0.747, 0.785] | 0.279 |

Note-derived features add **+0.049 AUROC** (paired bootstrap 95% CI +0.028 to
+0.070, n = 3,623 held-out encounters) and lift the share of true readmissions
caught by a care-management team reviewing 10% of discharges from **20.1% to
26.3%** — a 31% relative increase in caught readmissions at unchanged staffing.

> **All data here is synthetic.** No real patient record was used, and the
> project ships its own Synthea-style generator. See
> [Honest limitations](#honest-limitations) — the effect size is a property of
> the simulation; the pipeline, the privacy gate and the evaluation protocol are
> the parts meant to transfer.

---

## Architecture

```mermaid
flowchart LR
    A[Synthetic EHR generator<br/>structured + free-text notes<br/>gold PHI spans + gold factors] --> B
    B[De-identification gate<br/>HIPAA Safe Harbor, fail-closed] --> C
    C{Extraction tier} --> C1[tier 1 · negation-aware rules]
    C --> C2[tier 2 · TF-IDF one-vs-rest]
    C --> C3[tier 3 · Claude, tool-schema constrained]
    C1 & C2 & C3 --> D[Validated NoteFindings contract<br/>9 risk factors + evidence spans]
    D --> E[Feature join<br/>structured / extracted / oracle]
    E --> F[Calibrated risk model<br/>AUROC · Brier · capacity metrics]
    F --> G[Subgroup + threshold-policy analysis]
```

Every tier returns the same validated pydantic object, which is what makes the
ablation table meaningful and lets the LLM tier be swapped in without touching
anything downstream.

---

## 1. The privacy gate

Nothing reaches a model provider before `scrub()`. The scrubber covers the HIPAA
Safe Harbor identifiers that appear in these notes — names, MRNs, member IDs,
SSNs, dates, phones, emails, URLs, addresses, facility names, and **ages over 89**,
which Safe Harbor treats as identifiers in their own right. It works in two passes:
labelled header fields first (high precision, and they *teach* it the patient and
provider names), then propagation of those literals through the narrative, which
is what catches `Marcus was admitted overnight` and `Mr. Whitfield improved by day two`.

`LLMExtractor` calls `assert_clean()` before serialising a request, so a scrub
failure raises instead of leaking.

Scoring a de-identifier on the same templates it was written against proves
nothing, so the repo generates a second **adversarial corpus** from a different
seed: varied field labels (`MR#`, `Medical Record No.:`), five date formats, five
phone formats, `Last, First` ordering, signature blocks (`H. Beck, MD`),
honorific-only references, nicknames (`prefers to be called Bea`) and identifiers
that appear *only* in narrative text. A quarter of it is a dev slice; the rest is
held out.

| corpus | relaxed entity recall | note leakage rate | char precision |
|---|---|---|---|
| templated cohort (185,617 identifiers) | 1.000 | 0.000 | 0.998 |
| adversarial held-out — *pattern-only v1* | 0.531 | 0.995 | 0.994 |
| adversarial held-out — **current** | **1.000** | **0.000** | 0.997 |

The v1 row is kept in `reports/deid_eval_v1_rules_only.json` on purpose: the
first version passed the templated corpus perfectly and leaked an identifier in
**99.5% of adversarial notes**. That gap — not the final number — is the reason
the adversarial set exists.

## 2. Extraction, and where n-grams fall over

Nine discharge-planning factors are extracted per note (`lives_alone`,
`transportation_barrier`, `medication_nonadherence`, `food_insecurity`,
`substance_use`, `recent_falls`, `low_health_literacy`, `caregiver_support`,
`palliative_referral`), each with a verbatim evidence span.

The evaluation is split by phrasing. 30% of test notes are written with
paraphrases **held out of training entirely** — `Missed two prior appointments
because she could not get a ride.` instead of `Reports no reliable transportation.`

| tier | macro F1 (all test) | seen phrasing | held-out phrasing | exact note match |
|---|---|---|---|---|
| 1 · negation-aware rules | 0.837 | 0.989 | **0.196** | 0.674 |
| 2 · TF-IDF one-vs-rest | 0.818 | **1.000** | **0.007** | 0.715 |
| 3 · Claude, tool-constrained | run `make llm-eval` | — | — | — |

The tier-2 row is the useful one. A bag of n-grams scores a **perfect 1.000** on
wording it saw in training and **0.007** on wording it did not — it memorised the
templates rather than learning the concept. Tier 1 degrades more gracefully
because negation and cue structure generalise a little, but it still loses 80
points of F1. This is the case for the LLM tier stated as a measurement instead
of a vibe.

Tier 3 is implemented and unit-tested against a fake client (no API key needed
for the test suite): the factor list is passed as a **tool input schema** so the
model returns a typed object, output is validated with the same contract,
malformed responses are retried once and then **degraded to tier 1 rather than
dropped**, and responses are cached on disk by `(model, prompt-hash)` so
re-running an evaluation is free. Run it yourself:

```bash
pip install -e ".[llm]" && export ANTHROPIC_API_KEY=sk-...
make llm-eval          # 300 test notes, 8-way concurrency, writes into the same report
```

Negation is handled explicitly, because the failure that destroys clinical trust
in NLP output is marking `Denies tobacco, alcohol, and illicit drug use.` as
active substance use. `tests/test_extract.py` pins five of those.

## 3. The risk model

`HistGradientBoosting` and penalised logistic regression are both cross-validated
on the training split and the winner is isotonically calibrated — calibration
matters more than a fractional AUROC here, since the output is read as
"how likely is this patient to come back", not as a ranking.

Reported per feature set: AUROC with bootstrap CI, AUPRC, Brier, calibration
slope and decile bins, and the metric a care-management director actually asks
for — **at 10% review capacity, what share of readmissions do we catch and at
what precision** (0.263 recall at 0.448 precision, 2.6× lift over random).

Honest read of the calibration: slope **0.74** with mean predicted risk 0.149
against an observed 0.170 — the model is over-dispersed and slightly
under-predicts. That is in the report rather than smoothed out of it.

## 4. Subgroups and threshold policy

A single global cut-point is how these models usually ship, and it is where they
quietly become inequitable. At a fixed 10% capacity the model's sensitivity runs
from **0.038 for patients under 55 to 0.431 for patients 85+** — a 0.39 spread —
because older patients score higher on average and absorb the outreach capacity.

Allocating the *same* total capacity proportionally within each age band:

| policy | age sensitivity spread | overall recall |
|---|---|---|
| global threshold | 0.393 | 0.263 |
| per-group thresholds | **0.117** | 0.248 |

Three quarters of the disparity for 1.5 points of overall recall. `equity.py`
does not pick for you; it makes the trade-off explicit instead of letting a team
inherit it by accident.

---

## Run it

```bash
git clone https://github.com/zuhreef/chartsense && cd chartsense
pip install -e ".[dev]"
make all      # generate → de-identify → extract → model → equity → figures
make test     # 32 tests, no API key required
```

Roughly ten minutes end to end on a laptop. Everything is seeded; the numbers in
this README are reproduced by `make all` and written to `reports/`. (The tier-2
extractor moves in the fourth decimal across BLAS thread counts — 0.8183 vs
0.8184 — which is the only non-determinism left in the run.)

`make page` regenerates the case-study HTML from those same JSON files, so the
write-up can never drift from the run that produced it.

```
src/chartsense/
  data/       generator + adversarial corpus + factor vocabulary
  deid/       de-identification gate
  extract/    schema · rules · learned · llm · pipeline
  features/   structured / extracted / oracle feature sets
  model/      training, calibration, equity + threshold policy
  evaluate/   de-id, extraction, and figure reporting
reports/      every metric in this README, as JSON
```

## Honest limitations

- **The data is synthetic.** The generator injects the note-derived signal, so
  `+0.049 AUROC` measures that the pipeline recovers signal that was put there —
  not that social determinants are worth 0.049 AUROC in your hospital. Absolute
  discrimination (0.67–0.72) is in the range published readmission models report,
  but that is a coincidence of tuning, not evidence.
- **The de-identifier is validated against notes this repo wrote.** A real
  deployment would be scored against annotated clinical text (i2b2 2014 or
  equivalent) and would not score 1.000. Ship it with human review over a sampled
  audit queue.
- **Tier 3 numbers are not filled in.** They will appear when someone with an API
  key runs `make llm-eval`; fabricating them would defeat the purpose of the
  ablation.
- **No temporal validation.** A single random split flatters any readmission
  model; a real one is validated forward in time and re-checked for drift.
- **This is not a clinical decision tool.** It ranks discharges for human
  outreach, and it is evaluated as a triage aid, not as a diagnosis.

## License

MIT
