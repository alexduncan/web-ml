# Upstream request: Nested tuning trial histories, a fitted-model inspection hook and robust multiclass trial reports

**Status:** planned | **Requested:** 2026-11-21T08:09:01Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** `samata-ml/specification/plans/web-ml-phase-6-model-specific-results.md`, `samata-ml/specification/plans/web-ml-phase-7-hyperparameter-tuning.md`
**Upstream plan:** [`specification/plans/nested-tuning-trials-refit-and-fitted-model-hook.md`](../plans/archive/nested-tuning-trials-refit-and-fitted-model-hook.md); held-out evaluation hook: [`specification/plans/holdout-fitted-model-hook.md`](../plans/archive/holdout-fitted-model-hook.md)

<!-- The upstream create-plan session sets Status to `planned` (and links the plan) or `declined` (with a reason). Nobody else edits this file after creation. -->

## Capability needed

This request covers two entries in `specification/public-api/current-limitations.md`:

- "Nested CV retains reports, not fitted fold models or full trial histories" (L358–361).
- "Keep multiclass SVC accuracy tuning usable with trial reports" (L30–37).

It does not repeat the per-row outputs, per-partition and pooled reports, resubstitution reports, dummy baselines or curve functions already requested in `2026-11-21-classifier-evaluation-outputs-baselines-and-curves.md`. Where this request mentions reports, it assumes that request's report shape.

### 1. Inner trial histories from nested cross-validation

`nestedCrossValidate` already returns `bestParams` and `innerScore` for each outer fold (`NestedCVFoldResult`). It discards the inner search's trials. Each outer fold result should also return its inner search's trials, using the same summary type as `createTuner().search()` (`TuningTrialSummary`: `trialId`, `params`, `score`, `status`, `resource`, `error`, `durationMs`). Each trial should also carry its per-inner-fold validation scores, in inner-fold order, so callers can show the variability behind each trial's mean score.

- Trials appear in execution order. Pruned and failed trials are included with their status and error, not dropped.
- The trial that produced `bestParams` is identifiable (for example a `bestTrialId` on the fold result).
- Retention is opt-in or always on, at the maintainer's choice. If it is opt-in, the default must not change existing results.

### 2. Nested refit

An optional `refit` on `nestedCrossValidate`, matching `crossValidate`'s `refit`. When set, after the outer folds the library runs the same inner search on all eligible rows and fits the winning parameters on all rows. It returns the fitted model, its `bestParams`, its trials (as in §1) and its duration. This is the usual way to produce a deployable model from a nested protocol whose outer folds only estimate performance.

### 3. Fitted-model inspection hook

An optional callback, for example `onModel(model, context)`, accepted by held-out evaluation, `crossValidate` and `nestedCrossValidate`. The library calls it once for each fitted model it is about to dispose (each fold model, the One-Shot model and the refit model) and awaits it on the calling thread before disposal. The model is the same public fitted-model type that `train` returns, so callers read public fitted attributes and call `predict`/`predictProba` without another fit.

`context` describes where the model came from:

- `kind`: `'one-shot' | 'fold' | 'refit'`, and `foldIndex` (outer fold) for folds.
- `trainingIndices` and `validationIndices` (ascending source-row indices; validation absent for `refit`).
- When a preprocessing pipeline is in use: `featureNamesOut`, and the transformed training and validation features (row-major `Float64Array`s with their shapes) that the model was fitted on and scored with.

Failure behaviour: if the callback throws or rejects, the run fails with a typed error that names the hook. Cancellation via `signal` is honoured while a callback is pending. The model stays valid only during the callback; callers must copy anything they keep.

Nested cross-validation calls the hook for outer fold models and the refit model, not for the models inside the inner search.

### 4. Robust multiclass trial reports

Requesting trial reports (`trialMetrics`) must never change or fail the selection score. Today, the limitation's reproduction (three declared classes, two observed per training fold, multiclass SVC, `C: 1`) scores `0.5` without reports and fails with `numerical-failure` when `trialMetrics: {}` is set. The pooled three-class report receives binary pairwise margins from two-class one-vs-one models.

- Pooled trial reports count labels on the declared `classLabels` axis, whatever classes each fold observed.
- Each metric that cannot be computed (missing probabilities, a class absent from a fold, pairwise decision values that are not per-class scores) is marked unavailable on its own, with a reason. The rest of the report and the trial's score are kept.
- This holds for every classifier whose fold models can observe a subset of the declared classes, not only SVC.

## Why it is generally useful

Nested cross-validation is the recommended way to estimate the performance of a tuned model. Its main diagnostic is the stability of selected hyperparameters and inner scores across outer folds, which needs the trial histories. Without them, callers can't check whether one outer fold chose a very different configuration or whether the search budget was too small. A refit closes the protocol with a usable model.

The inspection hook lets callers compute fold-level model internals without the library retaining fold models or the caller refitting them. Examples are coefficient variability, tree structure per fold and permutation importance on the exact validation rows. This keeps memory bounded and avoids duplicate fits. scikit-learn exposes the same information through `cross_validate(return_estimator=True, return_indices=True)` and `GridSearchCV.cv_results_`.

Robust trial reports make `trialMetrics` safe to enable by default for any multiclass dataset with small or rare classes, which is common.

## Consumer context

samata-ml is a browser app that teaches non-technical learners to train and evaluate classifiers. Its tuning results show the selected parameters for each outer fold, the trial history and score-versus-parameter curves. Its model-results views show fitted internals (coefficients, tree structure, Naive Bayes parameters, loss curves) with their variability across folds.

It uses `crossValidate` (with `refit`, `classLabels`, `randomState`, `validationIndices`), `createTuner().search()` (holdout and fold-aware), `nestedCrossValidate` and fitted-model attributes from `train`.

## Suggested acceptance

- With nested cross-validation over `K_out` outer and `K_in` inner folds and `n` trials, each of the `K_out` fold results includes `n` trial summaries, each with `K_in` per-inner-fold scores (or a status explaining why not), and identifies the best trial. Its `params` equal the fold's `bestParams`.
- With `refit: true`, the nested result includes a fitted model, its `bestParams` and its trials. Its predictions equal those of `train` called with those parameters on all eligible rows and the same `randomState`.
- The hook is called exactly `K` times for `crossValidate` without refit, `K + 1` with refit, `K_out` (+1 with refit) for nested cross-validation, and once for held-out evaluation. Each call's `trainingIndices`/`validationIndices` match the fold's reported partitions.
- A hook that throws fails the run with a typed error; a hook that is still pending when `signal` aborts ends the run as cancelled. No fitted model leaks after the run settles.
- The reproduction in `current-limitations.md` L30–37 scores `0.5` with and without `trialMetrics: {}`. Its pooled report has three-class label counts on the declared axis, with unavailable metrics marked individually.
- Omitting every new option leaves existing results unchanged.

## Constraints and open questions

- **Memory:** retained trials scale with `K_out × n × K_in`. The hook transfers ownership of no buffers; transformed feature arrays may be views valid only during the callback.
- **Workers:** the hook runs on the calling thread. If fold fitting happens in workers, the model must be available there (or transferred) before disposal. The maintainer chooses the mechanism; the public contract is only "awaited before disposal".
- **Scorer:** the consumer's selection metric is balanced accuracy (macro recall). If `NestedCVScoring` and `TuningScoring` do not already accept it (the shipped declarations list `'accuracy' | 'f1'` for nested classification), please add it here or in the evaluation request.
- **Related, optional:** an opt-in training-partition score per trial, for bias–variance curves, would fit the same trial summary. Bundle it here or decline it separately.
- **Prose and declarations differ:** `metrics.md` documents nested per-fold and pooled reports, `completeMetrics`, nested `validationIndices`, `preprocessing`/`featureNamesOut` and `evaluateClassifier`. The built declarations in `dist/` (`NestedCVFoldResult`, `NestedCrossValidationRequest`) lack them, and `trialMetrics` appears in no declaration. Please confirm which is current so the consumer can pin signatures against a matching build.

## Request dispositions

```json
{
	"schema": 1,
	"owners": [
		"nested-tuning-trials-refit-and-fitted-model-hook",
		"holdout-fitted-model-hook",
		"tuning-trial-training-scores"
	],
	"items": [
		{
			"item": "Q1",
			"passage": "### 1. Inner trial histories from nested cross-validation",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/TuningClient.test.ts#L886",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/cross-validation.test.ts#L1507",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/cross-validation.test.ts#L1561"
			]
		},
		{
			"item": "Q2",
			"passage": "### 2. Nested refit",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/cross-validation.test.ts#L1631",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/cross-validation.test.ts#L1700",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/cross-validation.test.ts#L1811"
			]
		},
		{
			"item": "Q3",
			"passage": "An optional callback, for example `onModel(model, context)`, accepted by held-out evaluation, `crossValidate` and `nestedCrossValidate`.",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/cross-validate.test.ts#L1448",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/cross-validate.test.ts#L1581",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/cross-validation.test.ts#L2570",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/cross-validation.test.ts#L2662",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/holdout-validate.test.ts#L838"
			]
		},
		{
			"item": "Q4",
			"passage": "### 4. Robust multiclass trial reports",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/TuningClient.test.ts#L648",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/TuningClient.test.ts#L703",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/TuningClient.test.ts#L744",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/TuningClient.test.ts#L772"
			]
		},
		{
			"item": "Q5",
			"passage": "**Scorer:** the consumer's selection metric is balanced accuracy (macro recall).",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/types.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/cross-validation.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/public-api/metrics.md"
			]
		},
		{
			"item": "Q6",
			"passage": "**Related, optional:** an opt-in training-partition score per trial",
			"state": "planned",
			"owners": [
				"tuning-trial-training-scores"
			]
		},
		{
			"item": "Q7",
			"passage": "Please confirm which is current so the consumer can pin signatures against a matching build.",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/verify-public-package.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/cross-validation.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/types.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/public-api/metrics.md"
			]
		}
	],
	"attestation": {
		"complete": true,
		"reviewer": "Codex (gpt-6.2-astra)",
		"utc": "2026-11-25T11:51:12Z",
		"body_sha256": "fffa24b3472ab54c6080831f96125e2a0f884b83747d3da021bb6f0e02974968",
		"inventory_sha256": "331eeed1cc29985d7fca776164f3dc5232c906fc0506a7113eb19c4ef5db7978"
	}
}
```
