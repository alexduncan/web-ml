# Upstream request: Correct Naive Bayes probabilities for zero likelihoods and zero priors

**Status:** planned | **Requested:** 2026-11-23T09:06:34Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** — (affects calibration, log-loss and evidence views from `samata-ml/specification/plans/web-ml-phase-6-model-specific-results.md`)
**Upstream plan:** [`naive-bayes-probability-edge-cases.md`](../../plans/archive/naive-bayes-probability-edge-cases.md)

<!-- The upstream create-plan session sets Status to `planned` (and links the plan) or `declined` (with a reason). Nobody else edits this file after creation. -->

## Capability needed

`current-limitations.md` records two Naive Bayes behaviours that give misleading probabilities (L227-239):

1. **Zero likelihood gives uniform probabilities.** When a row's likelihood is zero (possible with `alpha = 0` and `forceAlpha`, and plausibly with Gaussian densities that underflow in linear space), `predictProba` returns a uniform distribution. The public prose does not say whether this also happens when log-likelihoods are finite but underflow, or when only some classes are impossible. Please confirm which cases are affected.
2. **A zero prior can still win.** Priors are floored at 1e-15, so a class given prior 0 can be predicted (for example Gaussian NB with priors `[1, 0]` predicts the second class on some rows).

Requested:

- Compute class posteriors in log space with log-sum-exp throughout, so finite log-likelihoods never underflow to a uniform distribution.
- When every class is impossible for a row (`-Infinity` joint log-likelihood), choose one documented behaviour: return a typed per-row "undefined" marker, or fall back to the priors. Either way, report it (for example a count on the prediction result, or a public `isDegenerate(X)`).
- A class with prior exactly 0 has posterior exactly 0 and is never predicted. Document this. If a floor is kept for numerical reasons, apply it only where the user did not explicitly set 0.
- Expose `predictJointLogProba(X)` (or reuse `featureContributions`) so callers can see the unnormalised log scores that produced each decision.

Also, please resolve a related documentation conflict: `current-limitations.md` (L228-229) says Gaussian NB adds a variance floor even with `varSmoothing: 0`, but the `varSmoothing` TSDoc (`dist/src/models/bayesian/types.d.ts:27`) describes only an added proportion of the largest variance. Document the floor's value in the declaration.

## Why it is generally useful

Uniform probabilities and impossible classes winning are both silent errors. They corrupt log loss, Brier score and calibration curves, and they mislead anyone explaining a prediction. Log-space posteriors are the standard implementation (scikit-learn's `predict_log_proba`), and they make behaviour at `alpha = 0` well defined.

## Consumer context

samata-ml lets learners set `alpha` down to 0 with `forceAlpha`, to show why smoothing matters, and turn off learnt priors. It shows calibration curves, log loss and additive evidence waterfalls for Naive Bayes, all of which depend on these probabilities.

## Suggested acceptance

- On a fixture whose likelihoods underflow in linear space but are finite in log space, probabilities match a log-space reference within 1e-12 and are not uniform.
- With priors `[1, 0]`, the second class is never predicted and its probability is exactly 0.
- The all-impossible case follows the documented behaviour and is reported.
- Ordinary cases are unchanged within floating-point tolerance.

## Constraints and open questions

- **JSON round trip:** the separate `-Infinity` JSON round-trip limitation (L9-19) interacts with exact zeros. Please make sure serialised models preserve them.

## Request dispositions

```json
{
	"schema": 1,
	"owners": [
		"naive-bayes-probability-edge-cases"
	],
	"items": [
		{
			"item": "Q1",
			"passage": "Compute class posteriors in log space with log-sum-exp throughout, so finite log-likelihoods never underflow to a uniform distribution.",
			"state": "delivered",
			"evidence": [
				"src/models/bayesian/posterior.ts#L32",
				"src/models/bayesian/posterior.test.ts#L56",
				"src/models/bayesian/posterior.test.ts#L77",
				"src/models/bayesian/posterior.test.ts#L215",
				"specification/public-api/model-inspection.md#naive-bayes"
			]
		},
		{
			"item": "Q2",
			"passage": "fall back to the priors. Either way, report it",
			"state": "delivered",
			"evidence": [
				"src/models/bayesian/posterior.ts#L67",
				"src/models/bayesian/posterior.test.ts#L77",
				"src/models/bayesian/posterior.test.ts#L120",
				"specification/public-api/model-inspection.md#naive-bayes"
			]
		},
		{
			"item": "Q3",
			"passage": "A class with prior exactly 0 has posterior exactly 0",
			"state": "delivered",
			"evidence": [
				"src/models/bayesian/posterior.test.ts#L95",
				"src/models/bayesian/posterior.test.ts#L144",
				"specification/public-api/hyperparameters.md#class-label-options",
				"specification/public-api/model-inspection.md#naive-bayes"
			]
		},
		{
			"item": "Q4",
			"passage": "and is never predicted.",
			"state": "withdrawn",
			"reason": "Maintainer Alex Duncan preserved the inclusive stored binary cutoff. At threshold 0 the cutoff can select a positive class with posterior 0. Default argmax excludes classes with zero prior.",
			"evidence": [
				"web-ml@09ec3275a17771092ffbb682cb425e1634efdc3a:specification/plans/naive-bayes-probability-edge-cases.md#L168"
			]
		},
		{
			"item": "Q5",
			"passage": "Expose `predictJointLogProba(X)` (or reuse `featureContributions`)",
			"state": "delivered",
			"evidence": [
				"specification/public-api/model-inspection.md#naive-bayes",
				"specification/public-api/model-inspection.md#feature-contributions",
				"src/inspection/feature-contributions.test.ts#L176"
			]
		},
		{
			"item": "Q6",
			"passage": "Document the floor's value in the declaration.",
			"state": "delivered",
			"evidence": [
				"src/models/bayesian/types.ts#L39",
				"specification/public-api/hyperparameters.md#gaussiannb",
				"specification/public-api/model-specifications/models/gaussian-nb.json#L98"
			]
		},
		{
			"item": "Q7",
			"passage": "Please make sure serialised models preserve them.",
			"state": "delivered",
			"evidence": [
				"src/models/bayesian/posterior.test.ts#L95",
				"src/models/bayesian/posterior.test.ts#L144",
				"scripts/evaluation/robustness.test.ts",
				"specification/public-api/current-limitations.md#model-persistence-limits"
			]
		}
	],
	"attestation": {
		"complete": true,
		"reviewer": "Codex (GPT-6)",
		"utc": "2026-12-01T18:35:30Z",
		"body_sha256": "8b3d1105101fa291723adc263dcc3289b374d5de536a156d6174ed8445b12429",
		"inventory_sha256": "50392d8d982ab4557b37e975dfede6058351b7ae2e2c9ab3563fa96fffbb0613"
	}
}
```
