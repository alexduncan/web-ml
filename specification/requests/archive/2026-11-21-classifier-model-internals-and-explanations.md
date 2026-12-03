# Upstream request: Public model internals, per-feature contributions and permutation importance for classifiers

**Status:** planned | **Requested:** 2026-11-21T08:23:10Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** `samata-ml/specification/plans/web-ml-phase-6-model-specific-results.md`
**Upstream plan:** [`classifier-model-internals-and-explanations.md`](../../plans/archive/classifier-model-internals-and-explanations.md)

<!-- The upstream create-plan session sets Status to `planned` (and links the plan) or `declined` (with a reason). Nobody else edits this file after creation. -->

## Capability needed

Read-only access to what fitted classifiers learned, plus two model-agnostic explanation functions. Everything already public stays as it is. That includes Gaussian NB `theta_`, `var_` and `classPrior_`; Multinomial NB `classCount_`, `featureCount_` and `featureLogProb_`; Bernoulli NB `classCount_` and `featureCount_`; Logistic Regression `coef_` and `intercept_`; MLP `lossCurve_`, `nIter_`, `coefs_` and `intercepts_`; KNN `kneighbors`; and SVC `supportVectors_`, `dualCoef_`, `nSupport_` and `decisionFunction`. Items below are absent from the current public declarations.

The fitted-model hook that delivers fold and refit models to callers is requested separately (`2026-11-21-nested-tuning-trials-fitted-model-hook-and-robust-trial-reports.md` §3). This request covers what callers can read from a fitted model.

### 1. Decision tree structure

`DecisionTreeClassifier` keeps its nodes private (`nodes`, `root`). It exposes only `maxDepth_`, `nodeCount_`, `nFeaturesIn_` and `classes_`. Add:

- A read-only tree structure in breadth-first or depth-first node order, as parallel typed arrays or one array of frozen records. Each node gives: the feature index (or a leaf marker), the threshold, the left and right child indices, class counts on the declared `classes_` axis, impurity under the fitted `criterion`, and the number of training samples.
- `nLeaves_` and the fitted depth. Please confirm whether `maxDepth_` is the realised depth or the configured limit.
- `decisionPath(X)`: for each row, the node indices it visits from root to leaf, in order (for example CSR `indptr`/`indices`).
- `apply(X)`: the leaf index for each row.

Optional: `featureImportances_` (mean decrease in impurity).

### 2. MLP validation loss

`current-limitations.md` (L209–215) records that the MLP has no validation early stopping. `tol` monitors the training objective only. Add:

- A `validationFraction` option in `(0, 1)`. For classifiers it holds out a stratified, `randomState`-seeded share of the fitting rows before training.
- `validationLossCurve_`: validation loss per epoch, aligned with `lossCurve_`.
- `bestEpoch_`: the epoch with the lowest validation loss.

Optional, in the same change: `earlyStopping` with `nIterNoChange`, restoring or reporting the best-epoch weights. Also optional: an L2 `alpha`, listed in the same limitation.

### 3. Naive Bayes parameters

- `classLogPrior_` (or a public `classPrior_`) on `BernoulliNB` and `MultinomialNB`, reflecting `fitPrior` and `classPrior`.
- A public `featureLogProb_` on `BernoulliNB` (private today). This is the log probability of presence for each class and feature, after smoothing.

### 4. Per-feature contributions

`featureContributions(model, X)` for `GaussianNB`, `MultinomialNB`, `BernoulliNB` and `LogisticRegression`. For each row and class it returns a base term plus one term per input feature. The terms sum to the model's score for that class within floating-point tolerance:

- **Naive Bayes:** the joint log-likelihood `log P(c) + Σ_j log P(x_j | c)`. The base term is `log P(c)`. For Bernoulli NB, each feature's term includes the absence case when `x_j` binarises to 0.
- **Logistic Regression:** the linear score `intercept_c + Σ_j coef_cj · x_j` for each one-vs-rest class (or the single binary score).

Output shape: row-major `rows × K × (1 + p)` with `K` on the `classes_` axis, or an equivalent documented layout.

A `predictJointLogProba(X)` on the Naive Bayes models (the sum of the contribution terms) would be a natural primitive alongside this.

### 5. Logistic Regression scores

- `decisionFunction(X)`: the linear score for each row (binary: one column; one-vs-rest: `K` columns on the `classes_` axis).
- Optional: `predictLogProba(X)`.

### 6. Permutation importance

`permutationImportance(model, data, { scoring, nRepeats, randomState, classLabels, signal? })` for any fitted classifier. `data` holds the features in the model's input space (after any preprocessing) and the targets.

- **Returns:** the baseline score; for each feature, the mean and standard deviation of the score drop; and the raw drops (`p × nRepeats`).
- **Scorers:** the same as `crossValidate`.
- **Behaviour:** deterministic for a given `randomState`. It may be asynchronous and must honour `signal`.

## Why it is generally useful

Inspecting a fitted model is basic to debugging, teaching and model auditing. scikit-learn users expect `tree_`, `decision_path`, `apply`, `validation_fraction`/`validation_scores_`, `class_log_prior_`, `feature_log_prob_`, `decision_function` and `sklearn.inspection.permutation_importance`. Exact additive contributions for Naive Bayes and linear models are cheap, exact and model-faithful explanations that need no approximation such as SHAP. Without them, callers either re-implement each model's likelihood, which duplicates library logic and drifts from it, or can't explain predictions at all.

## Consumer context

samata-ml is a browser app that teaches non-technical learners to train classifiers. After training, it shows each model's internals:

- the tree's splits, with a learner's example row traced through them;
- Naive Bayes priors and feature rates;
- additive evidence for one prediction;
- MLP training against validation loss;
- permutation importance with variability across folds.

It reads fitted models from `train` and `crossValidate` refits, and today uses the public attributes listed above.

## Suggested acceptance

- **Tree:** summing leaf class counts gives the training class counts. Every non-leaf node's children's sample counts sum to its own. `decisionPath(X)` ends at `apply(X)` for every row, and the path's thresholds reproduce `predict(X)`.
- **MLP:** with `validationFraction` set, `validationLossCurve_.length === lossCurve_.length` and `bestEpoch_` indexes its minimum. Without it, both are absent or null and training is unchanged.
- **Naive Bayes:** `exp(classLogPrior_)` sums to 1. Bernoulli NB `featureLogProb_` matches the smoothing formula on a small fixture.
- **Contributions:** for each supported model and row, base plus feature terms equal the joint log-likelihood or linear score within 1e-9 relative tolerance. `argmax` over classes equals `predict`.
- **Logistic Regression:** `decisionFunction` equals the summed contributions and is consistent with `predictProba`.
- **Permutation importance:** identical results for equal `randomState`. A feature with no effect on the model has mean importance 0 (for example a constant column, or a tree that never splits on it). Aborting `signal` rejects with the library's cancellation error.

## Constraints and open questions

- **Stability:** these become public API. Please mark any part experimental if its layout may change.
- **Memory:** `decisionPath` and contributions scale with `rows × depth` and `rows × K × p`. Callers request bounded row counts, but a documented layout lets them pre-size.
- **Multiclass SVC:** `decisionFunction` stays pairwise one-vs-one (`current-limitations.md`). Contributions are not requested for SVC, KNN or MLP.
- **Encoded features:** contributions and importances are per input column of the model. Mapping one-hot columns back to source columns relies on `featureNamesOut`, if the preprocessing pipeline provides it.

## Request dispositions

```json
{
	"schema": 1,
	"owners": [
		"classifier-model-internals-and-explanations",
		"mlp-early-stopping-and-weight-decay"
	],
	"items": [
		{
			"item": "Q1",
			"passage": "### 1. Decision tree structure",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/models/trees/decision-tree-classifier.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/public-api/model-inspection.md"
			]
		},
		{
			"item": "Q2",
			"passage": "### 2. MLP validation loss",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/models/neural-networks/mlp-classifier.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/models/neural-networks/mlp-regressor.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/public-api/model-inspection.md"
			]
		},
		{
			"item": "Q3",
			"passage": "Optional, in the same change: `earlyStopping` with `nIterNoChange`, restoring or reporting the best-epoch weights.",
			"state": "delivered",
			"evidence": [
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:src/models/neural-networks/mlp-classifier.test.ts",
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:src/models/neural-networks/mlp-regressor.test.ts",
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:specification/public-api/model-inspection.md"
			]
		},
		{
			"item": "Q4",
			"passage": "Also optional: an L2 `alpha`, listed in the same limitation.",
			"state": "delivered",
			"evidence": [
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:src/models/neural-networks/mlp-regressor.test.ts",
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:src/training/training-engine.test.ts",
				"web-ml@76469c3b5e9eecc5b746f576974c2fa4c9f7009d:specification/public-api/hyperparameters.md"
			]
		},
		{
			"item": "Q5",
			"passage": "### 3. Naive Bayes parameters",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/models/bayesian/bernoulli-nb.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/models/bayesian/multinomial-nb.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/public-api/model-inspection.md"
			]
		},
		{
			"item": "Q6",
			"passage": "### 4. Per-feature contributions",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/inspection/feature-contributions.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/models/bayesian/gaussian-nb.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/public-api/model-inspection.md"
			]
		},
		{
			"item": "Q7",
			"passage": "- `decisionFunction(X)`: the linear score for each row",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/models/linear/logistic-regression.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/inspection/feature-contributions.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/public-api/model-inspection.md"
			]
		},
		{
			"item": "Q8",
			"passage": "- Optional: `predictLogProba(X)`.",
			"state": "deferred",
			"key": "logistic-regression-log-probability",
			"reason": "The inspection plan explicitly left this standalone logistic API optional. Callers currently take logarithms of predictProba values and must account for independent one-vs-rest outputs.",
			"source": "web-ml:request/2026-11-21-classifier-model-internals-and-explanations#Q8"
		},
		{
			"item": "Q9",
			"passage": "### 6. Permutation importance",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/inspection/permutation-importance.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/public-api/model-inspection.md"
			]
		},
		{
			"item": "Q10",
			"passage": "Optional: `featureImportances_` (mean decrease in impurity).",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/public-api/model-inspection.md#L47",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/models/trees/decision-tree-classifier.test.ts"
			]
		},
		{
			"item": "Q11",
			"passage": "A `predictJointLogProba(X)` on the Naive Bayes models (the sum of the contribution terms) would be a natural primitive alongside this.",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/public-api/model-inspection.md#L79",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/models/bayesian/gaussian-nb.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/models/bayesian/bernoulli-nb.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/models/bayesian/multinomial-nb.test.ts"
			]
		}
	],
	"attestation": {
		"complete": true,
		"reviewer": "Claude Code (claude-opus-5-5)",
		"utc": "2026-12-03T08:44:00Z",
		"body_sha256": "d2ed75abc188286ff2da5ddbf68c76490929a975905c6eb44c2d0f005521d6b6",
		"inventory_sha256": "d8c527a3d09a61c1ede33df33e3a133b8db91c7a7b95b02ad3a41e57469e3ce1"
	}
}
```
