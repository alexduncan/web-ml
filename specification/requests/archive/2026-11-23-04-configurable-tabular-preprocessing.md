# Upstream request: Configurable tabular preprocessing (imputation, encoding and scaling per column)

**Status:** planned | **Requested:** 2026-11-23T09:06:34Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** — (supports `samata-ml/specification/notes/user-experience-decisions.md` §7 and §10, and `samata-ml/specification/FUTURE.md` "Learner-decided missing values" and "More Training Setup options")
**Upstream plan:** [`configurable-tabular-preprocessing.md`](../../plans/archive/configurable-tabular-preprocessing.md)

<!-- The upstream create-plan session sets Status to `planned` (and links the plan) or `declined` (with a reason). Nobody else edits this file after creation. -->

## Capability needed

`TabularPreprocessingOptions` (`dist/src/training/tabular-preprocessing.d.ts:23-28`) takes `columns` (numeric, or categorical with categories) and a single `standardize` flag. Imputation is fixed (mean for numeric, mode for categorical; `tabular-preprocessing.md` L71-78), and categorical columns are always one-hot encoded. `current-limitations.md` (L108-114) describes this as the only built-in preprocessing.

Requested: per-column choices, still fitted inside each training partition only:

1. **Imputation:** `mean | median | most-frequent | constant` (with `fillValue`) for numeric columns, and `most-frequent | constant` for categorical columns. Plus an opt-in **missing-value indicator** column for each imputed column.
2. **Categorical encoding:** `one-hot` (current) or `ordinal` (with a declared category order for ordered categories). One-hot gains options for **rare-level grouping** (`minFrequency` or `maxCategories`, grouping the rest into one "other" level) and a choice for **unseen categories** (all-zero, the current behaviour, or a typed error).
3. **Scaling:** per-column `none | standard | min-max`, replacing or extending the global `standardize` flag.
4. **Mapping back to source columns:** `featureNamesOut` plus a structured mapping from each output column to its source column and level (or "missing indicator"), so callers can aggregate coefficients or importances per source column.

Also, please reconcile the second, older vocabulary in the public types: `PreprocessingStep = ImputeStep | OneHotStep` with `ImputeStep.strategy: 'mean' | 'median' | 'constant'` (`training/preprocessing.d.ts:1-12`, re-exported at `training/index.d.ts:22`, used only by `IndexedDBDatasetProvider`). Either fold it into the tabular options or document how the two relate.

## Why it is generally useful

These are the standard knobs of a tabular pipeline (scikit-learn `SimpleImputer(add_indicator=True)`, `OneHotEncoder(min_frequency, handle_unknown)`, `OrdinalEncoder`, `MinMaxScaler`). Fitting them inside each fold is what prevents leakage, which is the reason this belongs in the library, not in callers. Without per-column choices, users must either accept mean imputation and one-hot everywhere or preprocess outside the folds and leak.

## Consumer context

samata-ml lets non-technical learners train on their own CSVs. Its guidance calls for visible, explained encoding choices (nominal against ordinal; one-hot shown as "1 column → K binary columns, fitted inside each training fold"), learner-controlled missing-value handling, and standardisation for regularised and distance-based models. It passes column kinds and categories to `preprocessing` today.

## Suggested acceptance

- Each imputation strategy and the indicator produce the documented values on a fixture, and are fitted on training rows only: a validation-only value never changes the fitted statistics.
- Ordinal encoding respects the declared order. Rare-level grouping merges levels below the threshold into one output column. Unseen-category handling follows the chosen mode.
- The output-column mapping covers every `featureNamesOut` entry exactly once.
- The default options reproduce current outputs exactly.

## Constraints and open questions

- **Search:** searching over preprocessing choices stays out of scope (`current-limitations.md` says there is none). Say whether a later request would be welcome.
- **Target encoding:** learnt target encodings remain out of scope.
- **Missing categories:** a "missing" level for categorical columns, as an alternative to imputation, may be simpler than indicators. Please choose one consistent approach.

## Request dispositions

```json
{
	"schema": 1,
	"owners": [
		"configurable-tabular-preprocessing"
	],
	"items": [
		{
			"item": "Q1",
			"passage": "1. **Imputation:**",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/tabular-preprocessing.test.ts#L73",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/tabular-preprocessing.test.ts#L100",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/tabular-preprocessing.test.ts#L362"
			]
		},
		{
			"item": "Q2",
			"passage": "2. **Categorical encoding:**",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/tabular-preprocessing.test.ts#L121",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/tabular-preprocessing.test.ts#L200",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/tabular-preprocessing.test.ts#L362"
			]
		},
		{
			"item": "Q3",
			"passage": "3. **Scaling:**",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/tabular-preprocessing.test.ts#L100",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/tabular-preprocessing.test.ts#L200",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/tabular-preprocessing.test.ts#L716"
			]
		},
		{
			"item": "Q4",
			"passage": "4. **Mapping back to source columns:**",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/tabular-preprocessing.test.ts#L121",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/tabular-preprocessing.test.ts#L628",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/public-api/tabular-preprocessing.md#L158"
			]
		},
		{
			"item": "Q5",
			"passage": "Say whether a later request would be welcome.",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/plans/archive/configurable-tabular-preprocessing.md#L362"
			]
		},
		{
			"item": "Q6",
			"passage": "Please choose one consistent approach.",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/tabular-preprocessing.test.ts#L100",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/tabular-preprocessing.test.ts#L200",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/public-api/tabular-preprocessing.md"
			]
		},
		{
			"item": "Q7",
			"passage": "Also, please reconcile the second, older vocabulary in the public types",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/public-api/tabular-preprocessing.md#L480",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/preprocessing.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/IndexedDBDatasetProvider.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/plans/archive/configurable-tabular-preprocessing.md#L384"
			]
		}
	],
	"attestation": {
		"complete": true,
		"reviewer": "Codex (gpt-6.2-astra)",
		"utc": "2026-11-25T11:51:12Z",
		"body_sha256": "6104d77a293da2b0ad1f9dfeb353002536eddab5be74fa40e333020d52d987e6",
		"inventory_sha256": "fea2defd95a4052a9e28c9600a4f8960f846a078c906addf40d5c6130973c8a6"
	}
}
```
