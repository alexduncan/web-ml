# Upstream request: Validation early stopping with best-weight restoration, and L2 weight decay, for MLPs

**Status:** planned | **Requested:** 2026-11-23T09:06:34Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** `samata-ml/specification/plans/web-ml-phase-6-model-specific-results.md`
**Upstream plan:** [`mlp-early-stopping-and-weight-decay.md`](../../plans/archive/mlp-early-stopping-and-weight-decay.md)

<!-- The upstream create-plan session sets Status to `planned` (and links the plan) or `declined` (with a reason). Nobody else edits this file after creation. -->

## Capability needed

`MLPClassifier` and `MLPRegressor` now accept `validationFraction` and report `validationLossCurve_` and `bestEpoch_` (`dist/src/models/neural-networks/_base.d.ts:37, 65, 79`). `current-limitations.md` (L188-199) says the model "keeps its final weights (there is no best-weight restoration or patience)". It also lists no L2 `alpha`. Requested:

### 1. Validation early stopping

- `earlyStopping?: boolean` (default `false`) and `nIterNoChange?: number` (patience, default 10). These require `validationFraction`; combining `earlyStopping: true` with `validationFraction: null` is a typed validation error.
- Training stops when validation loss has not improved by more than `tol` for `nIterNoChange` consecutive epochs.
- On stopping, the model restores the weights from `bestEpoch_`, or offers `restoreBestWeights?: boolean` with a documented default.
- A public way to tell why training ended, for example `stopReason_: 'max-iter' | 'tol' | 'early-stopping'`.

### 2. L2 weight decay

- `alpha?: number` (default `0` to keep current behaviour, or the maintainer's chosen default), adding `alpha/2 · ‖W‖²` over weight matrices (not biases) to the training objective, for both SGD and Adam.
- Reported in the model specification JSON with its domain and a log scale, so consumers can generate controls.

### 3. Clarify `tol`

The `tol` TSDoc says "zero disables early stopping", but early stopping on validation loss does not exist yet (`_base.d.ts:22` against `current-limitations.md`). Once §1 lands, please separate "training-objective tolerance" from "validation early stopping" in both places.

## Why it is generally useful

Early stopping and weight decay are the two standard regularisers for small feed-forward networks, and both are defaults in comparable libraries (scikit-learn `early_stopping`, `n_iter_no_change`, `alpha`). Without them, users can see overfitting in `validationLossCurve_` but can't act on it, and long `maxIter` runs waste compute in the browser.

## Consumer context

samata-ml shows MLP training against validation loss and the best epoch. It plans to teach regularisation (weight decay) alongside Logistic Regression's `C` and SVC's `C`. It configures models from the public model-specification JSON.

## Suggested acceptance

- With `earlyStopping: true`, training ends no later than `bestEpoch_ + nIterNoChange + 1` epochs. Predictions equal those of a model trained for exactly `bestEpoch_ + 1` epochs with the same seed, when best-weight restoration applies.
- `stopReason_` reflects the actual cause in each of the three cases.
- With `alpha > 0` on a fixed seed, the weight norm is lower than with `alpha = 0`, and the loss curve includes the penalty term (documented).
- Omitting every new option reproduces current results exactly.

## Constraints and open questions

- **Stratification:** should early-stopping validation splits be stratified for classifiers? This matters for small multiclass data.
- **Memory:** best-weight restoration needs one copy of the weights. Please confirm this is acceptable for the largest supported layer sizes.

## Request dispositions

```json
{
	"schema": 1,
	"owners": [
		"mlp-early-stopping-and-weight-decay"
	],
	"items": [
		{
			"item": "Q1",
			"passage": "`earlyStopping?: boolean` (default `false`) and `nIterNoChange?: number` (patience, default 10).",
			"state": "delivered",
			"evidence": [
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:src/models/neural-networks/mlp-regressor.test.ts",
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:src/models/neural-networks/mlp-classifier.test.ts",
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:specification/public-api/hyperparameters.md"
			]
		},
		{
			"item": "Q2",
			"passage": "Training stops when validation loss has not improved by more than `tol` for `nIterNoChange` consecutive epochs.",
			"state": "delivered",
			"evidence": [
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:src/models/neural-networks/mlp-regressor.test.ts",
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:src/models/neural-networks/mlp-classifier.test.ts",
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:specification/public-api/model-inspection.md"
			]
		},
		{
			"item": "Q3",
			"passage": "On stopping, the model restores the weights from `bestEpoch_`, or offers `restoreBestWeights?: boolean` with a documented default.",
			"state": "delivered",
			"evidence": [
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:src/models/neural-networks/mlp-regressor.test.ts",
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:src/models/neural-networks/mlp-classifier.test.ts",
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:specification/public-api/model-inspection.md"
			]
		},
		{
			"item": "Q4",
			"passage": "A public way to tell why training ended",
			"state": "delivered",
			"evidence": [
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:src/models/neural-networks/mlp-regressor.test.ts",
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:src/models/neural-networks/mlp-classifier.test.ts",
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:specification/public-api/model-inspection.md"
			]
		},
		{
			"item": "Q5",
			"passage": "over weight matrices (not biases) to the training objective, for both SGD and Adam.",
			"state": "delivered",
			"evidence": [
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:src/models/neural-networks/mlp-regressor.test.ts",
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:src/training/training-engine.test.ts",
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:specification/public-api/hyperparameters.md"
			]
		},
		{
			"item": "Q6",
			"passage": "Reported in the model specification JSON with its domain and a log scale",
			"state": "delivered",
			"evidence": [
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:specification/public-api/model-specifications/models/mlp-classifier.json",
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:specification/public-api/model-specifications/models/mlp-regressor.json",
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:scripts/validate-model-specifications.test.ts"
			]
		},
		{
			"item": "Q7",
			"passage": "### 3. Clarify `tol`",
			"state": "delivered",
			"evidence": [
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:src/models/neural-networks/_base.ts",
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:specification/public-api/hyperparameters.md"
			]
		},
		{
			"item": "Q8",
			"passage": "**Stratification:** should early-stopping validation splits be stratified for classifiers?",
			"state": "delivered",
			"evidence": [
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:specification/public-api/model-inspection.md"
			]
		},
		{
			"item": "Q9",
			"passage": "**Memory:** best-weight restoration needs one copy of the weights.",
			"state": "delivered",
			"evidence": [
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:specification/public-api/model-inspection.md"
			]
		}
	],
	"attestation": {
		"complete": true,
		"reviewer": "Claude Code (claude-opus-5-5)",
		"utc": "2026-12-03T08:45:26Z",
		"body_sha256": "2d97d17903cf7bcd03585a6436701e4d8ca5ff86bf9b93f5ca387d05709912f3",
		"inventory_sha256": "868fef7c6277e25e655a3571b14c18af39784adf4bcf90e85e1612fceaaeef6a"
	}
}
```
