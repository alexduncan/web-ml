# Upstream request: Bayesian correlated t-test for comparing two cross-validated models

**Status:** planned | **Requested:** 2026-11-21T08:23:10Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** `samata-ml/specification/plans/web-ml-phase-5-model-comparison.md`
**Upstream plan:** [`specification/plans/cross-validated-model-comparison.md`](../../plans/archive/cross-validated-model-comparison.md)

<!-- The upstream create-plan session sets Status to `planned` (and links the plan) or `declined` (with a reason). Nobody else edits this file after creation. -->

## Capability needed

A pure, synchronous function that compares two models evaluated on the **same** cross-validation partitions. It returns the posterior probability that the first model is practically worse, practically equivalent, or practically better than the second. It follows the Bayesian correlated t-test (Corani & Benavoli 2015, _Machine Learning_ 100; Benavoli et al. 2017, _JMLR_ 18(77)).

The public contract has no statistical comparison function today (no Bayesian, corrected resampled or paired test).

Suggested shape (names are the maintainer's choice):

```ts
bayesianCorrelatedTTest(
	scoresA: ArrayLike<number>,
	scoresB: ArrayLike<number>,
	options: { rope: number; testFraction: number }
): {
	pLeft: number; // P(mean(A − B) < −rope)
	pRope: number; // P(−rope ≤ mean(A − B) ≤ rope)
	pRight: number; // P(mean(A − B) > rope)
	mean: number; // posterior location: mean of the differences
	scale: number; // posterior scale
	degreesOfFreedom: number; // n − 1
};
```

- **Inputs:** `scoresA[i]` and `scoresB[i]` are the two models' scores on partition `i`, in the same order, for one or more repetitions of k-fold cross-validation flattened in order. `rope` is the half-width of the region of practical equivalence, in score units (`rope ≥ 0`). `testFraction` is the test-set share of each partition, `n_test / (n_train + n_test)`, in `(0, 1)`. It sets the correlation correction `ρ`.
- **Method:** differences `d = A − B` over `n` partitions; posterior Student-t with `n − 1` degrees of freedom, location `mean(d)` and scale `sqrt((1/n + ρ/(1 − ρ)) · var(d))`, where `var` is the sample variance (`n − 1`). The three probabilities come from the Student-t CDF and sum to 1 within floating-point tolerance.
- **Failure behaviour:** a typed error for unequal lengths, `n < 2`, non-finite scores, `rope < 0` or `testFraction` outside `(0, 1)`.
- **Zero variance:** when every difference is equal, the posterior collapses to a point mass at `mean(d)`. The function should return that, not `NaN`: probability 1 for the region containing `mean(d)`, with `scale` 0. The maintainer may choose the boundary rule.

The function must be usable from a module worker with no training-worker or lock dependency, because it is cheap and runs separately from training.

## Why it is generally useful

Comparing two models' mean cross-validation scores without a test overstates differences. The usual frequentist paired t-test is overconfident because cross-validation folds share training rows (Nadeau & Bengio 2003). The Bayesian correlated t-test corrects for that correlation. Its region of practical equivalence answers the question practitioners actually ask: "are these two models different enough to matter?" Any library user comparing algorithms or hyperparameter settings benefits. It pairs naturally with the existing deterministic partitions (equal `randomState` and folds give equal partitions across algorithms).

An optional companion, the Nadeau–Bengio corrected resampled t-test (returning a statistic and p-value), would serve users who need a frequentist result. Accept or decline it separately.

## Consumer context

samata-ml is a browser app that teaches non-technical learners to train and compare classifiers. Its comparison view shows, for a chosen pair of models cross-validated on identical folds, the probability that one is better, equivalent or worse, using a learner-adjustable equivalence margin. It calls `crossValidate` with the same `folds`, `randomState` and `classLabels` for every model, and reads per-fold scores.

## Suggested acceptance

- Matches a reference implementation (for example the `baycomp` Python package's `CorrelatedTTest`) to 1e-9 on published or fixed examples, including one with `rope = 0`.
- `pLeft + pRope + pRight = 1` within 1e-12; swapping `A` and `B` swaps `pLeft` and `pRight` and negates `mean`.
- Larger `testFraction` (stronger correlation) widens `scale` for the same differences.
- Each invalid input listed above raises the documented typed error; zero variance returns finite values.
- Importable from the package root and callable in a module worker without starting a training client.

## Constraints and open questions

- **Score orientation:** the function treats higher scores as better. Should it accept a `higherIsBetter` flag for losses, or leave callers to negate?
- **Repeated CV:** should the function take `runs` and `folds` explicitly, to validate `n` and document the correlation assumption, or accept a flat array?
- **Hierarchical extension:** comparison across several datasets (Benavoli et al. 2017 hierarchical model) is out of scope here.

## Request dispositions

```json
{
	"schema": 1,
	"owners": [
		"cross-validated-model-comparison"
	],
	"items": [
		{
			"item": "Q1",
			"passage": "A pure, synchronous function that compares two models evaluated on the **same** cross-validation partitions.",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/metrics/model-comparison.ts#L213",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/metrics/model-comparison.test.ts#L205",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/metrics/model-comparison.test.ts#L295",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/metrics/model-comparison.test.ts#L421",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/metrics/model-comparison.test.ts#L547",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/public-api/model-comparison.md"
			]
		},
		{
			"item": "Q2",
			"passage": "An optional companion, the Nadeau–Bengio corrected resampled t-test",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/metrics/model-comparison.ts#L283",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/metrics/model-comparison.test.ts#L249",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/public-api/model-comparison.md#L120"
			]
		}
	],
	"attestation": {
		"complete": true,
		"reviewer": "Codex (gpt-6.2-astra)",
		"utc": "2026-11-25T11:51:11Z",
		"body_sha256": "4d46ba885cbf8621f4087d38a79451b276dfbf3056496edeaa578cf6b0e18d21",
		"inventory_sha256": "ec682a12598f02f11c98e1f521ac65e4800898c7380b15a2cd6f2d035afed93c"
	}
}
```
