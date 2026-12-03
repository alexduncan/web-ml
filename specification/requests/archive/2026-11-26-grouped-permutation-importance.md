# Upstream request: grouped permutation importance

<!-- request-body-format: 2 -->

**Status:** planned | **Requested:** 2026-11-26T13:24:47Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** samata-ml `specification/plans/compare-feature-importance.md`
**Upstream plan:** [grouped-permutation-importance](../../plans/archive/grouped-permutation-importance.md)
**Decision session:** `refs/heads/worktree-grouped-permutation-importance-plan`

## Capability needed

`permutationImportance(model, data, options)` should be able to shuffle several model-input columns together as one unit and report one importance per unit.

- **Input:** an optional `featureGroups` option: an array of non-empty, pairwise disjoint arrays of integer column indices into the model input (`data.features` columns). Each group is one unit. Columns outside every group are left unshuffled.
- **Behaviour:** for each repeat and each group, draw one row permutation and apply it to every column in the group, so values within a row stay together. Score as for ungrouped columns, with the same seeded determinism (`randomState`), `scoring`, `classLabels` and `signal` behaviour.
- **Keyed streams:** an optional `groupKeys` option (one unsigned 32-bit integer per group) seeds each group's permutation stream from `randomState` and that key instead of the group's position. The permutation for a given (`randomState`, key, repeat, row count) is then the same whatever other groups are present and whichever model is scored. Without `groupKeys`, the key is the group index, matching today's per-column stream (`model-inspection.md` L243-248).
- **Output:** the result's `importancesMean`, `importancesStd` and `importances` are indexed by group in input order (`importances[g * nRepeats + r]`), with a group count field alongside `featureCount`.
- **Failure:** an empty group, a repeated or overlapping index, a non-integer index, or an index outside `[0, featureCount)` rejects with `RangeError` before any prediction.
- **Equivalent alternative:** if the library prefers, accept a fitted preprocessing transform plus raw input columns and shuffle each raw column before transforming. For a row-wise fitted transform (one-hot encoding, imputation with fitted statistics, scaling) this gives the same result as shuffling that column's output group, so either API meets the need.

## Why it is generally useful

One-hot encoding, indicator columns for missing values and expansions such as date parts (request `2026-11-23-11`) turn one source column into several model inputs. Shuffling one indicator column alone creates impossible rows (two categories active, or none) and splits one source column's importance across several bars. Adding the per-column importances afterwards is not the same as shuffling the group, because the score drop is not additive. Grouped or raw-column permutation is the standard remedy (for example the grouped permutation in ELI5 and rfpimp, and scikit-learn users shuffling raw columns through a `Pipeline`). It also lets callers measure the joint importance of a set of strongly correlated features.

## Consumer context

samata-ml computes held-out permutation importance inside the `onModel` hook for every cross-validation fold and the One-Shot holdout, using `validationFeatures` and the fold model. It wants one importance per source column. It derives column groups from `featureNamesOut` (`JSON.parse(name)[0]` is the source column, per `tabular-preprocessing.md` L86-89). It also needs the balanced-accuracy scorer requested in `2026-11-23-01-balanced-accuracy-scoring-everywhere.md`. Models compared side by side may use different column sets, so it needs the same shuffle for the same source column, fold and repeat in every model (paired comparison); it would key each group by a stable hash of the source column name.

## Suggested acceptance

- **Q1:** With `featureGroups`, each repeat applies one shared row permutation to all columns of a group, and the result arrays have one entry (or `nRepeats` entries) per group, in input order.
- **Q2:** Without `featureGroups`, results are identical to 0.2.0 for the same inputs and `randomState`.
- **Q3:** Invalid groups (empty, overlapping, repeated, non-integer or out-of-range indices) reject with `RangeError` before any prediction.
- **Q4:** The prediction count is `1 + groupCount × nRepeats`, and `signal` aborts between predictions.
- **Q5:** Grouping works with every classification scorer `permutationImportance` accepts, including the balanced-accuracy scorer of request `2026-11-23-01`, and with the `validationFeatures` tensor that `onModel` supplies.
- **Q6:** With `groupKeys`, two calls that share `randomState`, a key, `nRepeats` and the row count apply identical row permutations to that group, even when the models, the other groups or the group order differ. The documentation states this guarantee.

## Constraints and open questions

- Must run in a Web Worker and accept `MatrixLike` tensors without extra copies beyond today's.
- Should groups be required to cover every column, or may columns be left out (proposed: may be left out)?
- Should the library offer a helper that builds groups from `featureNamesOut` by source column, or from the structured source mapping asked for in `2026-11-23-04-configurable-tabular-preprocessing.md`?
- Should results carry optional group names, or stay index-only (proposed: index-only)?

## Request dispositions

```json
{
	"schema": 1,
	"owners": [
		"grouped-permutation-importance"
	],
	"items": [
		{
			"item": "Q1",
			"passage": "With `featureGroups`, each repeat applies one shared row permutation to all columns of a group, and the result arrays have one entry (or `nRepeats` entries) per group, in input order.",
			"state": "delivered",
			"evidence": [
				"web-ml@5d1f1c8203a2924d4967ce553533af451c463e67:src/inspection/permutation-importance.test.ts#L603",
				"web-ml@5d1f1c8203a2924d4967ce553533af451c463e67:src/inspection/permutation-importance.ts#L367"
			]
		},
		{
			"item": "Q2",
			"passage": "Without `featureGroups`, results are identical to 0.2.0 for the same inputs and `randomState`.",
			"state": "delivered",
			"evidence": [
				"web-ml@5d1f1c8203a2924d4967ce553533af451c463e67:src/inspection/permutation-importance.test.ts#L313",
				"web-ml@5d1f1c8203a2924d4967ce553533af451c463e67:src/inspection/permutation-importance.test.ts#L659"
			]
		},
		{
			"item": "Q3",
			"passage": "Invalid groups (empty, overlapping, repeated, non-integer or out-of-range indices) reject with `RangeError` before any prediction.",
			"state": "delivered",
			"evidence": [
				"web-ml@5d1f1c8203a2924d4967ce553533af451c463e67:src/inspection/permutation-importance.test.ts#L779",
				"web-ml@5d1f1c8203a2924d4967ce553533af451c463e67:src/inspection/permutation-importance.ts#L230"
			]
		},
		{
			"item": "Q4",
			"passage": "The prediction count is `1 + groupCount × nRepeats`, and `signal` aborts between predictions.",
			"state": "delivered",
			"evidence": [
				"web-ml@5d1f1c8203a2924d4967ce553533af451c463e67:src/inspection/permutation-importance.test.ts#L603",
				"web-ml@5d1f1c8203a2924d4967ce553533af451c463e67:src/inspection/permutation-importance.test.ts#L827"
			]
		},
		{
			"item": "Q5",
			"passage": "Grouping works with every classification scorer `permutationImportance` accepts, including the balanced-accuracy scorer of request `2026-11-23-01`, and with the `validationFeatures` tensor that `onModel` supplies.",
			"state": "delivered",
			"evidence": [
				"web-ml@5d1f1c8203a2924d4967ce553533af451c463e67:src/inspection/permutation-importance.test.ts#L866",
				"web-ml@5d1f1c8203a2924d4967ce553533af451c463e67:src/inspection/permutation-importance.ts#L283"
			]
		},
		{
			"item": "Q6",
			"passage": "With `groupKeys`, two calls that share `randomState`, a key, `nRepeats` and the row count apply identical row permutations to that group, even when the models, the other groups or the group order differ. The documentation states this guarantee.",
			"state": "delivered",
			"evidence": [
				"web-ml@5d1f1c8203a2924d4967ce553533af451c463e67:src/inspection/permutation-importance.test.ts#L729",
				"web-ml@5d1f1c8203a2924d4967ce553533af451c463e67:specification/public-api/model-inspection.md#L351"
			]
		}
	],
	"attestation": {
		"complete": true,
		"reviewer": "Codex (GPT-6.2 Astra)",
		"utc": "2026-11-27T14:31:19Z",
		"body_sha256": "8573f61deb26fc16fc39b42c4b092006b3105c9d9585f6d3fbac76e0bdd9ee0b",
		"inventory_sha256": "93326d74cb56d7f73fcb3da3a73b6c2589ece41d7d9081b8bb2d279e822a3937"
	}
}
```
