# ChartSense — resume, LinkedIn, and interview prep

## Resume block (drop-in, matches your existing Projects formatting)

**ChartSense — Clinical Note Intelligence for Readmission Risk** *[github.com/zuhreef/chartsense]*

- Built an end-to-end clinical NLP pipeline extracting 9 discharge-planning risk factors from
  free-text notes behind a HIPAA Safe Harbor de-identification gate, raising 30-day readmission
  AUROC from 0.668 to 0.717 (paired bootstrap 95% CI +0.028 to +0.070) on 3,623 held-out encounters.
- Increased readmissions caught at a fixed 10% review capacity from 20.1% to 26.3% (+31% relative,
  2.6× lift over random) with a calibrated risk model, quantifying the staffing return on
  note-derived features rather than reporting AUROC alone.
- Reduced PHI leakage on an adversarial de-identification corpus from 99.5% of notes to 0%
  (100% entity recall, 0.997 precision) via two-pass literal propagation; benchmarked three
  extraction tiers (regex, TF-IDF, LLM tool-use schema) and showed the n-gram tier collapses from
  1.000 to 0.007 macro F1 on held-out phrasings.

### Two-bullet version (if space is tight)

- Built a HIPAA-conscious clinical NLP pipeline (de-identification gate → schema-constrained
  extraction → calibrated risk model) that lifted 30-day readmission AUROC from 0.668 to 0.717
  and raised readmissions caught at 10% review capacity from 20.1% to 26.3% on 3,623 held-out
  encounters.
- Drove adversarial PHI leakage from 99.5% of notes to 0% and benchmarked regex vs. TF-IDF vs.
  LLM extraction, exposing a 1.000 → 0.007 macro-F1 collapse on unseen phrasings that motivated
  the LLM tier.

### One-liner (for the summary at the top of the resume)

> Data Analyst with 2+ years turning healthcare operational and clinical data into reporting and
> insights **— now extending into clinical NLP and applied LLM work (de-identification,
> schema-constrained extraction, calibrated risk modelling).**

---

## Notes on how to talk about it

**Say "synthetic" once, early, and move on.** The pipeline, the privacy gate and the evaluation
protocol are the transferable parts; the effect size is a property of the simulation. Saying so
first makes you look rigorous. Getting caught not saying it makes you look otherwise.

**Lead with the capacity metric, not AUROC.** "20.1% → 26.3% of readmissions caught at unchanged
staffing" is a sentence a hiring manager in healthcare analytics can repeat to their director.
AUROC is the supporting evidence.

**The strongest single story is the de-identification failure.** v1 passed the templated corpus
with a perfect score and leaked an identifier in 99.5% of adversarially formatted notes. You built
the adversarial corpus *because* you did not trust your own passing grade. That is the instinct
teams actually hire for.

---

## Likely interview questions, and the honest answers

**"The data is synthetic — doesn't that make the result meaningless?"**
The effect size, yes. Everything else, no. The generator exists so there are gold labels for both
PHI spans and note findings, which is what makes the de-identification recall, the extraction F1,
and the oracle ceiling measurable at all. On real data none of those three numbers can be computed
without an annotation budget. The design that transfers is the ablation: baseline, extracted,
oracle — you always know both what you gained and what perfect extraction would still be worth.

**"Why did the TF-IDF model score 1.000 and then 0.007?"**
It learned the templates, not the concept. 30% of test notes use paraphrases held out of training
entirely; an n-gram model has no representation that connects "skipped doses" to "pill count on
admission was inconsistent with the prescribed schedule". That gap is exactly what a language model
is for, and it is why the LLM tier exists in the repo instead of being asserted as a good idea.

**"Why constrain the LLM with a tool schema instead of asking for JSON?"**
Because a typed contract is enforceable. The factor list is the tool's input schema, the response
is validated with the same pydantic model every other tier returns, a malformed response is retried
once and then degraded to the rule tier rather than dropped, and responses are cached by
(model, prompt-hash) so a re-run of an evaluation is free. Failure modes are handled at the
boundary instead of being discovered downstream.

**"Calibration slope 0.74 — what does that mean and why leave it in?"**
The predictions are over-dispersed: the model spreads risk wider than the outcomes justify, and
mean predicted risk (0.149) sits below the observed rate (0.170). It matters because a care team
reads the output as a probability, not a rank. Leaving it in the report is the point — the fix is
recalibration on more recent data, and hiding it would make the model look better than it is.

**"How would you deploy this?"**
De-identification stays inside the hospital boundary and fails closed. The surrogate → original
mapping never leaves that boundary, so a flagged patient can be re-linked locally. The model output
is a ranked worklist for human outreach, not a decision, with a sampled audit queue over the
de-identification and a monthly recalibration check. Temporal validation, not a random split.

**"What would you do next?"**
Three things, in order: run the LLM tier and fill in the third row of the ablation; replace the
random split with a forward-in-time split and measure drift; and validate the de-identifier against
annotated clinical text (i2b2 2014) instead of notes this repo wrote, which is the one number in
the project that is currently graded on its own homework.

---

## LinkedIn post draft

> I kept running into the same thing in healthcare analytics: the warehouse knows what was *coded*,
> and the reasons a patient comes back in 30 days — nobody at home, no ride to the follow-up,
> doses being skipped to make the month — are in the discharge note and nowhere else.
>
> So I built ChartSense: a de-identification gate, a schema-constrained extraction layer, and a
> calibrated readmission model, measured against both a structured-only baseline and a
> perfect-extraction ceiling.
>
> On 3,623 held-out (synthetic) encounters, note-derived features moved AUROC from 0.668 to 0.717
> and raised the share of readmissions caught at a fixed 10% review capacity from 20.1% to 26.3% —
> same staffing, a third more readmissions surfaced.
>
> The part I did not expect: my first de-identifier scored a perfect 1.000 on the notes it was
> written against, and leaked an identifier in 99.5% of notes once I wrote an adversarial corpus
> with different date formats, label styles, and names buried in prose. Grading yourself on your own
> homework is the easiest way to ship something unsafe.
>
> Code and full write-up: github.com/zuhreef/chartsense
