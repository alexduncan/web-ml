# Upstream request: Pruning, leaf limits, class weights and native categorical splits for decision trees

**Status:** planned | **Requested:** 2026-11-23T09:06:34Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** — (supports `samata-ml/specification/notes/user-experience-decisions.md` §4 and §7)
**Upstream plan:** [`decision-tree-pruning-leaf-budget-and-class-weights.md`](../../plans/archive/decision-tree-pruning-leaf-budget-and-class-weights.md) (items 1–4), [`decision-tree-categorical-splits.md`](../../plans/archive/decision-tree-categorical-splits.md) (item 5); missing-value routing is not bundled

<!-- The upstream create-plan session sets Status to `planned` (and links the plan) or `declined` (with a reason). Nobody else edits this file after creation. -->

## Capability needed

Decision-tree options are `maxDepth`, `minSamplesSplit`, `minSamplesLeaf`, `minImpurityDecrease` and `criterion` (`dist/src/models/trees/types.d.ts:6-20`). `current-limitations.md` (L200-204) lists no categorical splits, missing-value routing, `maxFeatures`, `maxLeafNodes`, cost-complexity pruning (`ccpAlpha`) or class weighting. Requested, in priority order:

1. **Cost-complexity pruning:** `ccpAlpha?: number` (default 0), plus a function returning the pruning path (the effective alphas and total leaf impurities, like scikit-learn's `cost_complexity_pruning_path`) so callers can sweep it.
2. **`maxLeafNodes?: number | null`:** best-first growth up to a leaf budget.
3. **Fractional minimums:** `minSamplesSplit` and `minSamplesLeaf` may be fractions in `(0, 1)` of the training rows. The prose says these are integers only, but neither the declarations nor the JSON say so; please state the rule in both.
4. **`classWeight`** on `DecisionTreeClassifier`, using the same label-keyed semantics as Logistic Regression and SVC (`hyperparameters.md` L30-39), including `'balanced'`.
5. **Native categorical splits:** for a column declared categorical, a split sends a subset of its levels left. For binary targets, use the optimal ordering by class proportion; for multiclass, use a documented heuristic with a cap on the number of levels. The public tree structure (`tree_`) represents these splits (for example a level set in place of a threshold), and `decisionPath`/`apply` follow them.

## Why it is generally useful

Unpruned trees overfit, and `maxDepth` is a blunt control. Pruning and leaf budgets are the standard remedies and the usual teaching example of the bias–variance trade-off. Class weighting matters for imbalanced data across every classifier, not only linear models. Native categorical splits give smaller, more interpretable trees than one-hot dummies, which fragment high-cardinality columns.

## Consumer context

samata-ml shows learners a tree's structure and flags overfitting when training accuracy far exceeds held-out balanced accuracy, offering a remedy to try. It currently one-hot encodes categorical columns, so tree outlines show dummy columns rather than the categories learners recognise. Its guidance proposes letting learners compare native splits with one-hot.

## Suggested acceptance

- **Pruning:** `ccpAlpha` monotonically reduces leaf count on a fixture, and matches the pruning path's subtree at each effective alpha.
- **Leaf budget:** `maxLeafNodes: n` gives at most `n` leaves.
- **Fractional minimums:** a fractional value resolves to `ceil(fraction × n)` rows, documented.
- **Class weights:** with `'balanced'` weights on an imbalanced fixture, minority recall increases relative to unweighted training.
- **Categorical splits:** a categorical split partitions the levels exactly. Unseen levels at prediction follow a documented default branch. Predictions match a one-hot tree when only one level is split off.
- Omitting every new option reproduces current trees exactly.

## Constraints and open questions

- **Missing values:** missing-value routing in trees (as opposed to imputation) is related but optional. Please say whether it would be bundled.
- **WASM backend:** categorical splits change the node layout. If the native backend can't support them, a TypeScript path with a documented performance difference is acceptable.

## Request dispositions

```json
{
	"schema": 1,
	"owners": [
		"decision-tree-pruning-leaf-budget-and-class-weights",
		"decision-tree-categorical-splits"
	],
	"items": [
		{
			"item": "Q1",
			"passage": "plus a function returning the pruning path",
			"state": "delivered",
			"evidence": [
				"src/models/trees/cost-complexity-pruning.test.ts",
				"specification/plans/archive/decision-tree-pruning-leaf-budget-and-class-weights.md"
			]
		},
		{
			"item": "Q2",
			"passage": "best-first growth up to a leaf budget",
			"state": "delivered",
			"evidence": [
				"src/models/trees/best-first-frontier.test.ts",
				"specification/plans/archive/decision-tree-pruning-leaf-budget-and-class-weights.md"
			]
		},
		{
			"item": "Q3",
			"passage": "may be fractions in `(0, 1)` of the training rows",
			"state": "delivered",
			"evidence": [
				"specification/public-api/hyperparameters.md",
				"src/models/trees/decision-tree-golden.test.ts",
				"specification/plans/archive/decision-tree-pruning-leaf-budget-and-class-weights.md"
			]
		},
		{
			"item": "Q4",
			"passage": "using the same label-keyed semantics as Logistic Regression and SVC",
			"state": "delivered",
			"evidence": [
				"src/models/trees/class-weighted-counts.test.ts",
				"specification/plans/archive/decision-tree-pruning-leaf-budget-and-class-weights.md"
			]
		},
		{
			"item": "Q5",
			"passage": "a split sends a subset of its levels left",
			"state": "delivered",
			"evidence": [
				"src/models/trees/categorical-split.test.ts",
				"src/models/trees/decision-tree-classifier.test.ts",
				"src/training/worker-compute.test.ts",
				"specification/plans/archive/decision-tree-categorical-splits.md"
			]
		},
		{
			"item": "Q6",
			"passage": "missing-value routing in trees (as opposed to imputation) is related but optional",
			"state": "deferred",
			"key": "tree-missing-value-routing",
			"source": "web-ml:request/2026-11-23-05-decision-tree-pruning-and-categorical-splits#Q6",
			"reason": "The archived tree plans leave native missing-value routing out of scope. Fitted preprocessing provides imputation and optional missing indicators."
		}
	],
	"attestation": {
		"complete": true,
		"reviewer": "Codex (GPT-6)",
		"utc": "2026-11-26T09:09:44Z",
		"body_sha256": "f10bcc3fb8a12dc8dace82986b85eb72de525bf9b3f0d965ec3bf2253092500a",
		"inventory_sha256": "46e6e41e56c7799bb6535e43b20f5abcf1af027661aab4572a704e585b2c926c"
	}
}
```
