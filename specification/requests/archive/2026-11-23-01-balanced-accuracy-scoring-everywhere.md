# Upstream request: Balanced accuracy as a scorer for fixed cross-validation, permutation importance and threshold tuning

**Status:** planned | **Requested:** 2026-11-23T09:06:34Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** `samata-ml/specification/plans/web-ml-phase-7-hyperparameter-tuning.md`, `samata-ml/specification/plans/web-ml-phase-6-model-specific-results.md`
**Upstream plan:** [`specification/plans/balanced-accuracy-scorer-vocabulary.md`](../../plans/archive/balanced-accuracy-scorer-vocabulary.md)

<!-- The upstream create-plan session sets Status to `planned` (and links the plan) or `declined` (with a reason). Nobody else edits this file after creation. -->

## Capability needed

The tuning scorer catalogue (`TuningScoring`, `dist/src/training/types.d.ts:231`) already includes `recall-macro`, which is balanced accuracy for single-label classification. Other entry points that select or rank on a score accept a narrower set:

| Entry point                                                          | Accepted classification scorers today |
| -------------------------------------------------------------------- | ------------------------------------- |
| `crossValidate` (`CrossValidationScoring`, `cross-validate.d.ts:24`) | `'accuracy' \| 'f1'`                  |
| `permutationImportance` (`inspection/permutation-importance.d.ts:6`) | `'accuracy' \| 'f1'`                  |
| Threshold tuning (`core/classification-threshold.d.ts:9`)            | `'accuracy' \| 'f1'`                  |

Requested:

1. These three entry points accept the classification scorers in the tuning catalogue that apply to them, at least `recall-macro`, `f1-macro` and `matthews-correlation`, with the same task, probability and direction checks the tuner applies. For threshold tuning, only threshold-dependent scorers apply.
2. A documented alias `balanced-accuracy` for `recall-macro` in every scorer union, so the name matches the field `balancedAccuracy` in `ClassificationPartitionCounts` (`training/classifier-evaluation.d.ts:12`) and common usage.
3. A standalone `balancedAccuracyScore(yTrue, yPred, { labels? })` alongside `accuracyScore`, so callers can compute it from per-row outputs.
4. Confirmation in the declarations that `NestedCVScoring` for classifiers equals the tuning classification catalogue (`ClassificationScoring` is an unexported alias at `cross-validation.d.ts:11-13`).

## Why it is generally useful

Plain accuracy rewards predicting the majority class on imbalanced data. Balanced accuracy and MCC are the usual corrections, so a library that reports them should also let callers select and explain models with them. One consistent scorer vocabulary across tuning, cross-validation, importance and thresholds avoids surprises where a scorer works in one entry point and is rejected in another.

## Consumer context

samata-ml teaches classification with balanced accuracy as its headline metric. It runs fixed-option `crossValidate` for manual models, `createTuner().search()` and `nestedCrossValidate` for tuned models, and `permutationImportance` for model internals. All three should rank on the same metric the learner sees.

## Suggested acceptance

- `crossValidate`, `permutationImportance` and threshold tuning accept `recall-macro` (and the alias `balanced-accuracy`). They return the same values as `evaluateClassification` on the same rows, within 1e-12.
- `balanced-accuracy` and `recall-macro` give identical results everywhere.
- `balancedAccuracyScore` matches the report field on fixtures, including a class absent from the predictions.
- Existing `'accuracy' | 'f1'` calls are unchanged.

## Constraints and open questions

- **Multi-label:** should macro recall be defined for multi-label Logistic Regression, or rejected as it is elsewhere?
- **Absent classes:** decide how a class with zero support in a fold contributes to macro recall (excluded, or reported as unavailable). Document the choice on the declared class axis.

## Request dispositions

```json
{
	"schema": 1,
	"owners": [
		"balanced-accuracy-scorer-vocabulary"
	],
	"items": [
		{
			"item": "Q1",
			"passage": "These three entry points accept the classification scorers in the tuning catalogue that apply to them, at least `recall-macro`, `f1-macro` and `matthews-correlation`, with the same task, probability and direction checks the tuner applies. For threshold tuning, only threshold-dependent scorers apply.",
			"state": "delivered",
			"evidence": [
				"web-ml@216d45c5bd6efd2952ae8e9823387b9964ffddf8:src/training/cross-validate.test.ts#L163",
				"web-ml@216d45c5bd6efd2952ae8e9823387b9964ffddf8:src/inspection/permutation-importance.test.ts#L114",
				"web-ml@216d45c5bd6efd2952ae8e9823387b9964ffddf8:src/core/classification-threshold.test.ts#L7",
				"web-ml@216d45c5bd6efd2952ae8e9823387b9964ffddf8:src/training/cross-validation.test.ts#L34"
			]
		},
		{
			"item": "Q2",
			"passage": "A documented alias `balanced-accuracy` for `recall-macro` in every scorer union, so the name matches the field `balancedAccuracy` in `ClassificationPartitionCounts` (`training/classifier-evaluation.d.ts:12`) and common usage.",
			"state": "delivered",
			"evidence": [
				"web-ml@216d45c5bd6efd2952ae8e9823387b9964ffddf8:src/metrics/scorers.ts#L82",
				"web-ml@216d45c5bd6efd2952ae8e9823387b9964ffddf8:src/training/TuningClient.test.ts#L84",
				"web-ml@216d45c5bd6efd2952ae8e9823387b9964ffddf8:src/training/Tuner.test.ts#L62",
				"web-ml@216d45c5bd6efd2952ae8e9823387b9964ffddf8:src/training/cross-validation.test.ts#L69",
				"web-ml@216d45c5bd6efd2952ae8e9823387b9964ffddf8:specification/public-api/metrics.md#L200"
			]
		},
		{
			"item": "Q3",
			"passage": "A standalone `balancedAccuracyScore(yTrue, yPred, { labels? })` alongside `accuracyScore`, so callers can compute it from per-row outputs.",
			"state": "delivered",
			"evidence": [
				"web-ml@216d45c5bd6efd2952ae8e9823387b9964ffddf8:src/metrics/classification.ts#L81",
				"web-ml@216d45c5bd6efd2952ae8e9823387b9964ffddf8:src/metrics/classification.test.ts#L5",
				"web-ml@216d45c5bd6efd2952ae8e9823387b9964ffddf8:scripts/verify-public-package.ts#L50"
			]
		},
		{
			"item": "Q4",
			"passage": "Confirmation in the declarations that `NestedCVScoring` for classifiers equals the tuning classification catalogue (`ClassificationScoring` is an unexported alias at `cross-validation.d.ts:11-13`).",
			"state": "delivered",
			"evidence": [
				"web-ml@216d45c5bd6efd2952ae8e9823387b9964ffddf8:src/training/cross-validation.ts#L107",
				"web-ml@216d45c5bd6efd2952ae8e9823387b9964ffddf8:src/training/tuning-types.test.ts#L48",
				"web-ml@216d45c5bd6efd2952ae8e9823387b9964ffddf8:src/training/index.ts"
			]
		},
		{
			"item": "Q5",
			"passage": "should macro recall be defined for multi-label Logistic Regression, or rejected as it is elsewhere?",
			"state": "delivered",
			"evidence": [
				"web-ml@216d45c5bd6efd2952ae8e9823387b9964ffddf8:src/training/Tuner.ts#L1142",
				"web-ml@216d45c5bd6efd2952ae8e9823387b9964ffddf8:src/training/cross-validation.test.ts#L106",
				"web-ml@216d45c5bd6efd2952ae8e9823387b9964ffddf8:specification/public-api/metrics.md#L212"
			]
		},
		{
			"item": "Q6",
			"passage": "decide how a class with zero support in a fold contributes to macro recall (excluded, or reported as unavailable). Document the choice on the declared class axis.",
			"state": "delivered",
			"evidence": [
				"web-ml@216d45c5bd6efd2952ae8e9823387b9964ffddf8:src/metrics/scorers.test.ts#L5",
				"web-ml@216d45c5bd6efd2952ae8e9823387b9964ffddf8:src/metrics/classification.test.ts#L13",
				"web-ml@216d45c5bd6efd2952ae8e9823387b9964ffddf8:specification/public-api/metrics.md#L382"
			]
		}
	],
	"attestation": {
		"complete": true,
		"reviewer": "Codex (GPT-6.2 Astra)",
		"utc": "2026-11-27T13:45:57Z",
		"body_sha256": "b08062031973c8e07c3e7a58f9e9c94718dcffc5c2bd002760424926c75de29d",
		"inventory_sha256": "2e771d8446eb9e437409535d8ac83259c9ed46aa21b29c44d1b3ea1a3a81ec27"
	}
}
```
