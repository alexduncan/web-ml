# Upstream request: Cost-sensitive metrics and subgroup (fairness) metrics for classifiers

**Status:** planned | **Requested:** 2026-11-23T09:06:34Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** — (supports `samata-ml/specification/FUTURE.md` "Richer classification results" and `samata-ml/specification/TODO.md` TODO-43)
**Upstream plan:** [`cost-sensitive-and-subgroup-metrics.md`](../plans/cost-sensitive-and-subgroup-metrics.md)

<!-- The upstream create-plan session sets Status to `planned` (and links the plan) or `declined` (with a reason). Nobody else edits this file after creation. -->

## Capability needed

The metrics index (`dist/src/metrics/index.d.ts`) has no cost-sensitive metric, no `sampleWeight` parameter and no subgroup or fairness metric. Requested:

### 1. Expected cost

- `expectedCost(yTrue, yPred, { costMatrix, labels, priors? })`: average misclassification cost from a `K × K` cost matrix on the declared label axis.
- `normalizedExpectedCost(...)`: expected cost divided by the cost of the best trivial classifier (the one that always predicts the class minimising expected cost under the empirical or supplied priors). A value of 1 means "no better than a trivial classifier" (Ferrer 2022, "Analysis and comparison of classification metrics").
- A binary convenience form taking a cost ratio, and a sweep over thresholds that returns expected cost per threshold, aligned with `binaryThresholdSweep`.

### 2. Subgroup metrics

- `subgroupClassificationReport(yTrue, yPred, groups, { labels, positiveLabel?, probabilities? })`: per group value, the support, accuracy, balanced accuracy, true- and false-positive rates (binary), per-class recall (multiclass) and selection rate.
- Summary gaps: demographic parity difference (selection rates), equalised-odds difference (maximum of the TPR and FPR gaps), and the largest and smallest group balanced accuracy. Each is reported with the groups that produce it.
- Groups with fewer rows than a documented minimum are reported, but flagged rather than dropped.

### 3. Optional: sample weights in metrics

`sampleWeight` on the core classification metrics would make §1 and reweighting analyses straightforward. Training weights stay out of scope (`current-limitations.md` L103).

## Why it is generally useful

Accuracy treats all errors as equal. Expected cost makes the trade-off explicit for any application where false positives and false negatives differ in cost. Disaggregated error rates are the baseline of any fairness audit, and are increasingly expected in model reports. Both need only predictions, so they apply to every classifier and to the per-row outputs the library already returns.

## Consumer context

samata-ml plans a cost-ratio slider that shows normalised expected cost, and a fairness view that compares error rates across a learner-chosen sensitive attribute. It has per-row predictions and probabilities from `crossValidate` outputs and can pass the group column for the same rows.

## Suggested acceptance

- `normalizedExpectedCost` equals 1 for the best trivial classifier and 0 for a perfect one on fixtures. Binary and `K × K` forms agree for `K = 2`.
- Subgroup metrics on a fixture match hand-computed values. The gaps identify the correct pair of groups.
- Labels and groups follow explicit axes. Unseen groups or labels raise typed errors.

## Constraints and open questions

- **Pooling:** group metrics from cross-validation can be computed on pooled out-of-fold rows or per fold. Recommend one and document it.
- **Intersections:** intersectional groups (several attributes) can be left to callers combining columns. Please confirm.
