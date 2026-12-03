# Upstream request: Training scores per tuning trial, and trial reports when a class is absent from a fold

**Status:** planned | **Requested:** 2026-11-23T09:06:34Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** `samata-ml/specification/plans/web-ml-phase-7-hyperparameter-tuning.md`
**Upstream plan:** [`tuning-trial-training-scores.md`](../plans/tuning-trial-training-scores.md)

<!-- The upstream create-plan session sets Status to `planned` (and links the plan) or `declined` (with a reason). Nobody else edits this file after creation. -->

## Capability needed

### 1. Training-partition score per trial

`TuningTrialSummary` (`dist/src/training/types.d.ts:468-508`) records the validation `score` and per-fold `foldScores`, but no score on the rows each candidate was fitted on. Add an opt-in, for example `trialMetrics: { trainingScores: true }`, that also records:

- `trainingScore`: the mean training-partition score for the selection scorer;
- `trainingFoldScores`: one score per inner fold, aligned with `foldScores`.

The same fields should appear on nested-CV trials (`includeTrials`, `cross-validation.d.ts:75`) and refit trials. Off by default, with no change to existing results.

### 2. Trial reports when a declared class is absent from one fold

Since the previous request (`2026-11-21-nested-tuning-trials-fitted-model-hook-and-robust-trial-reports.md` §4), `current-limitations.md` no longer lists the multiclass SVC `trialMetrics` failure. `metrics.md` (L232-241) documents pooling on the declared class axis and per-metric unavailability. Neither the prose nor the declarations state what happens when a **training** fold observes only a subset of the declared classes. The original reproduction was three declared classes, two observed per inner training fold, one-vs-one SVC, `trialMetrics: {}`.

Requested:

- A sentence in `metrics.md` or `current-limitations.md` stating the guarantee for this case: the score is kept, counts stay on the declared axis, and each unavailable metric carries its reason.
- A public regression test or fixture for the original reproduction, so consumers can rely on it.

## Why it is generally useful

Training and validation scores plotted against a hyperparameter form the standard validation curve. It is the usual way to diagnose underfitting and overfitting (scikit-learn's `validation_curve` and `return_train_score` in its search classes). Small and imbalanced multiclass datasets routinely produce folds that miss a class, so the guarantee for that case is worth stating explicitly.

## Consumer context

samata-ml's tuning results plot each trial's validation score against a tuned value (for example the k sweep for KNN or tree depth), with training scores as hollow markers, so learners can see the gap widen as models overfit. It tunes all eight classifiers, including multiclass SVC, on small teaching datasets.

## Suggested acceptance

- With the option on, each completed trial has `trainingFoldScores.length === foldScores.length`, and `trainingScore` is their mean. Pruned and failed trials omit the fields or mark them unavailable.
- Training scores use the same scorer, class axis and preprocessing as validation scores.
- With the option off, results are identical to today's.
- The documented reproduction returns a finite score with and without `trialMetrics`, and its report marks only the unavailable metrics.

## Constraints and open questions

- **Cost:** scoring training rows adds one prediction pass per fold per trial. Hyperband rungs may report training scores only for completed rungs; please document this.
- **Memory:** only scalar scores are requested, not per-row training outputs.
