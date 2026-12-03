# Upstream request: Multinomial (softmax) Logistic Regression

**Status:** planned | **Requested:** 2026-11-23T09:06:34Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** — (supports `samata-ml/specification/plans/web-ml-phase-6-model-specific-results.md` Logistic Regression internals)
**Upstream plan:** [`multinomial-logistic-regression.md`](../../plans/archive/multinomial-logistic-regression.md)

<!-- The upstream create-plan session sets Status to `planned` (and links the plan) or `declined` (with a reason). Nobody else edits this file after creation. -->

## Capability needed

`LogisticRegressionMultiClass` is `'ovr'` only (`dist/src/models/linear/logistic-regression.d.ts:3, 12-13`). `current-limitations.md` says the model "uses independent sigmoid outputs, not joint softmax probabilities" (L41-45). It also says these outputs "can sum to a value other than one", which `evaluateClassifier` normalises for scoring (L264-266). Penalties `l1`, `l2` and `elasticnet` and the solvers `lbfgs` and `coordinate_descent` already exist. Requested:

- `multiClass: 'multinomial'`: one joint softmax model over `K` classes with cross-entropy loss, supported by at least L-BFGS with `none`/`l2`, and preferably by the solver that supports `l1`/`elasticnet`.
- `coef_` shaped `K × p` and `intercept_` of length `K`. `decisionFunction` returns the `K` logits, `predictProba` returns probabilities that sum to 1, and `featureContributions` decomposes the logits.
- The model-specification JSON lists the option, its default and its dependencies, so consumers can generate controls.

## Why it is generally useful

Multinomial logistic regression is the standard multiclass linear classifier and the default in comparable libraries. It gives calibrated, coherent class probabilities, which one-vs-rest does not, so log loss, Brier score and calibration curves describe the model directly rather than a normalised approximation. It is also the bridge to softmax output layers in neural networks.

## Consumer context

samata-ml teaches Logistic Regression with coefficient plots, a linear-score-to-probability view and calibration diagrams. For multiclass targets it currently has to explain why one-vs-rest probabilities need renormalising.

## Suggested acceptance

- On a fixture with `K ≥ 3`, coefficients and probabilities match a reference multinomial implementation (for example scikit-learn `LogisticRegression` with the same penalty and `C`) within a documented tolerance.
- Probabilities sum to 1 within 1e-12 without normalisation by `evaluateClassifier`.
- Contributions plus the base term equal the logits. The argmax of the logits equals `predict`.
- The default remains `'ovr'` unless the maintainer decides otherwise and documents the change.

## Constraints and open questions

- **Identifiability:** the softmax is over-parameterised without a penalty. Document how `penalty: 'none'` is handled (for example a reference class, or the minimum-norm solution).
- **Class weights:** apply `classWeight` consistently in the multinomial loss.
- **Multi-label:** multi-label mode stays independent-sigmoid. Document that `multinomial` and `multiLabel` are mutually exclusive.

## Request dispositions

```json
{
	"schema": 1,
	"owners": [
		"multinomial-logistic-regression"
	],
	"items": [
		{
			"item": "Q1",
			"passage": "one joint softmax model over `K` classes with cross-entropy loss",
			"state": "delivered",
			"evidence": [
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:src/training/training-engine.test.ts",
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:src/training/worker-compute.test.ts",
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:specification/public-api/hyperparameters.md"
			]
		},
		{
			"item": "Q2",
			"passage": "`coef_` shaped `K × p` and `intercept_` of length `K`",
			"state": "delivered",
			"evidence": [
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:src/models/linear/logistic-regression.test.ts",
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:src/training/training-engine.test.ts",
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:src/inspection/feature-contributions.test.ts",
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:specification/public-api/model-inspection.md"
			]
		},
		{
			"item": "Q3",
			"passage": "The model-specification JSON lists the option, its default and its dependencies",
			"state": "delivered",
			"evidence": [
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:specification/public-api/model-specifications/models/logistic-regression.json",
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:scripts/validate-model-specifications.test.ts"
			]
		},
		{
			"item": "Q4",
			"passage": "coefficients and probabilities match a reference multinomial implementation",
			"state": "delivered",
			"evidence": [
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:scripts/sklearn-reference/classifier-cases.ts",
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:scripts/sklearn-reference/compare.test.ts",
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:specification/internals/testing/differential-testing.md"
			]
		},
		{
			"item": "Q5",
			"passage": "Probabilities sum to 1 within 1e-12 without normalisation by `evaluateClassifier`.",
			"state": "delivered",
			"evidence": [
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:src/models/linear/logistic-regression.test.ts",
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:src/training/model-evaluation.test.ts",
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:specification/public-api/metrics.md"
			]
		},
		{
			"item": "Q6",
			"passage": "Contributions plus the base term equal the logits. The argmax of the logits equals `predict`.",
			"state": "delivered",
			"evidence": [
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:src/inspection/feature-contributions.test.ts",
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:src/models/linear/logistic-regression.test.ts",
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:specification/public-api/model-inspection.md"
			]
		},
		{
			"item": "Q7",
			"passage": "The default remains `'ovr'`",
			"state": "delivered",
			"evidence": [
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:src/models/linear/logistic-regression.test.ts",
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:specification/public-api/model-specifications/models/logistic-regression.json",
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:specification/public-api/hyperparameters.md"
			]
		},
		{
			"item": "Q8",
			"passage": "**Identifiability:** the softmax is over-parameterised without a penalty.",
			"state": "delivered",
			"evidence": [
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:src/training/training-engine.test.ts",
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:specification/public-api/hyperparameters.md",
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:user-guide/models/logistic-regression.md"
			]
		},
		{
			"item": "Q9",
			"passage": "**Class weights:** apply `classWeight` consistently in the multinomial loss.",
			"state": "delivered",
			"evidence": [
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:src/training/training-engine.test.ts",
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:specification/public-api/hyperparameters.md"
			]
		},
		{
			"item": "Q10",
			"passage": "**Multi-label:** multi-label mode stays independent-sigmoid.",
			"state": "delivered",
			"evidence": [
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:src/models/linear/logistic-regression.test.ts",
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:src/training/Tuner.test.ts",
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:src/training/TuningClient.test.ts",
				"web-ml@330ee107901ffa79a1dbd1468a22f9131db1b57f:specification/public-api/hyperparameters.md"
			]
		}
	],
	"attestation": {
		"complete": true,
		"reviewer": "Claude Code (claude-opus-5-5)",
		"utc": "2026-12-03T09:55:55Z",
		"body_sha256": "71dfda385d6b1fc29f358819012dac6199dcb791aefc8fa52585112148f375b7",
		"inventory_sha256": "13c020c9df83d9a59d8e9ca3855c38d68f5c4e9ab4ac576ccd94d190e673370c"
	}
}
```
