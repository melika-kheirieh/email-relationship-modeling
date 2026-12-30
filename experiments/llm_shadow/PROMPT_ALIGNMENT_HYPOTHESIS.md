# Frozen Prompt/Rubric Alignment Hypothesis

Status: FROZEN BEFORE THE REVISED PROMPT IS RUN

## Experimental question

Did the frozen Terra/Sol challengers underperform partly because the prompt/rubric
left important classification boundaries underspecified, rather than because of
model capability alone?

## H1 — Act-boundary ambiguity (high confidence)

Both frozen challengers had perfect act recall on the exact-act subset but lower
precision than the deterministic baseline. This is a false-positive-heavy error
pattern. The current prompt also leaves some boundary tension around:
- substantive APOLOGY vs discourse-management courtesy;
- multi-label clause-local acts, especially FYI coexisting with REQUEST;
- evaluator/schema-directed prompt-injection text vs recipient-directed email acts.

Prediction: a recipient-directed, clause-local act protocol with explicit exclusions
will improve act precision without reducing recall.

## H2 — Adjacent tone-scale calibration (medium confidence)

The frozen experiment record explicitly identifies directness and warmth calibration
as an open question. Terra and Sol had the same aggregate tone MAE despite different
model strength, which is compatible with a shared rubric-interpretation ceiling.

Prediction: contrastive adjacent-anchor instructions will reduce off-by-one style
miscalibration without changing the underlying five-axis rubric.

## H3 — Capability remains a live alternative

If one principled alignment revision does not materially improve the same frozen
development benchmark, the evidence will favor a capability/fit limitation of the
current LLM approach rather than prompt ambiguity.

## Predeclared revision rule

Exactly one coherent revision is allowed:
"recipient-directed, contrastive, clause-local interpretation."

No case IDs, expected labels, public reference labels, or benchmark-specific lexical
patches may enter the prompt.

## Decision rule

KEEP only if the revised challenger shows generalizable improvement with limited
regressions, preserved schema/evidence validity, no prompt-injection invariant
failure, and no evidence of benchmark-specific wording dependence.

Otherwise REJECT or INCONCLUSIVE.
