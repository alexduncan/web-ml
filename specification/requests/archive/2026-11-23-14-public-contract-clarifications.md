# Upstream request: Public contract clarifications (timing, dataset row order, label-keyed priors, preprocessing vocabulary)

**Status:** planned — §1–§2 in [plan](../../plans/archive/duration-definitions-and-combined-dataset-order.md); §3 and §5 in [naive-bayes-probability-edge-cases](../../plans/archive/naive-bayes-probability-edge-cases.md), §4 in [configurable-tabular-preprocessing](../../plans/archive/configurable-tabular-preprocessing.md), §6 in [decision-tree-pruning-leaf-budget-and-class-weights](../../plans/archive/decision-tree-pruning-leaf-budget-and-class-weights.md) | **Requested:** 2026-11-23T09:06:34Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** — (recorded in `samata-ml/specification/HUMAN.md` "Report web-ml public documentation conflicts")
**Upstream plan:** [duration-definitions-and-combined-dataset-order](../../plans/archive/duration-definitions-and-combined-dataset-order.md)

<!-- The upstream create-plan session sets Status to `planned` (and links the plan) or `declined` (with a reason). Nobody else edits this file after creation. -->

## Capability needed

Each item below is a place where public prose and declarations disagree, or where a public behaviour is undocumented. Each needs a decision and matching text in both places, plus a behaviour change only where the maintainer chooses one.

### 1. What `durationMs` measures

- **Start point:** `timing.md` L44 says orchestrator runs "start when `executeRun` begins". `TrainingMetrics.durationMs` (`dist/src/training/types.d.ts:328-344`) says it runs "from the start of request validation until the portable result is ready".
- **Waits and hydration:** `timing.md` L6 says fixed cross-validation includes "worker waits and hydration". The `TrainingMetrics` TSDoc (L336-337) excludes lock or queue waits, result transfer and page-side hydration.
- **Tuning trials:** `timing.md` L58 says trial time is "strictly to fit and score … excluding worker pool startup". `TuningTrialSummary.durationMs` (L498-503) also excludes row selection and IndexedDB checkpoint I/O, and includes compute-slot waits.
- **Undocumented fields:** `CrossValidationFoldResult.durationMs` (`cross-validate.d.ts:50`) and `CrossValidationRefit.durationMs` (`:59`) have no TSDoc.

Requested: one definition per field, stated identically in `timing.md` and the TSDoc.

### 2. `CombinedDatasetProvider` row order

`CombinedDatasetProvider` (`training/DatasetProvider.d.ts:19-26`) has no TSDoc and no prose. Document the row order of the combined provider (concatenation order of the inputs), whether `validationIndices` and per-row outputs refer to that combined order, and its batch boundaries.

### 3. Label-keyed class priors

`classWeight` is keyed by `String(label)` (`types.d.ts:161`; `hyperparameters.md` L30-39). Naive Bayes priors are positional: `classPrior` on Multinomial and Bernoulli NB (`bayesian/types.d.ts:65`, `hyperparameters.md` L47-54) and `priors` on Gaussian NB (L22). Positional arrays depend on a class order that callers must infer. Requested:

- Accept a label-keyed record for `classPrior`/`priors` (as `classWeight` does), keeping arrays for compatibility with their order documented as `classLabels` order.
- Use one option name across the three Naive Bayes models, or document why they differ.

### 4. Two preprocessing vocabularies

`training/preprocessing.d.ts:1-12` defines `PreprocessingStep = ImputeStep | OneHotStep`, with `ImputeStep.strategy: 'mean' | 'median' | 'constant'`. It is re-exported publicly (`training/index.d.ts:22`), but only `IndexedDBDatasetProvider` uses it. The tabular training path documents mean and mode imputation only. State which applies where, or retire one. (A capability request for configurable preprocessing is `2026-11-23-04-configurable-tabular-preprocessing.md`.)

### 5. Gaussian NB variance floor

`current-limitations.md` (L228-229) says a variance floor applies even with `varSmoothing: 0`. The `varSmoothing` TSDoc (`bayesian/types.d.ts:27`) does not mention it. Document the floor in the declaration. (Also noted in `2026-11-23-10-naive-bayes-probability-edge-cases.md`.)

### 6. Integer minimum sample counts for trees

The prose says `minSamplesSplit` and `minSamplesLeaf` are integers, not fractions (L200-204). Neither the declarations nor the model-specification JSON say so. State the domain in both. (A capability request for fractions is in `2026-11-23-05-decision-tree-pruning-and-categorical-splits.md`.)

## Why it is generally useful

Consumers rely on these definitions to label timings, align per-row outputs with source rows and pass class-specific options safely. Disagreements between prose and declarations force consumers to guess or avoid features.

## Consumer context

samata-ml displays fit times, maps per-row outputs back to the learner's rows, and plans per-class prior entry for Naive Bayes. It currently avoids each affected path.

## Suggested acceptance

- `timing.md` and every `durationMs` TSDoc agree word for word on start, end, inclusions and exclusions.
- `CombinedDatasetProvider` has TSDoc and prose covering row order and index semantics.
- Label-keyed priors produce the same model as the equivalent ordered array. Unknown or missing labels raise typed errors.
- The two preprocessing vocabularies, the variance floor and the tree minimum-count domains are each documented in exactly one consistent way.

## Request dispositions

```json
{
	"schema": 1,
	"owners": [
		"duration-definitions-and-combined-dataset-order",
		"naive-bayes-probability-edge-cases",
		"configurable-tabular-preprocessing",
		"decision-tree-pruning-leaf-budget-and-class-weights"
	],
	"items": [
		{
			"item": "Q1",
			"passage": "Requested: one definition per field, stated identically in `timing.md` and the TSDoc.",
			"state": "delivered",
			"evidence": [
				"specification/plans/archive/duration-definitions-and-combined-dataset-order.md#L124",
				"specification/public-api/timing.md#duration-definitions",
				"scripts/duration-definitions.test.ts"
			]
		},
		{
			"item": "Q2",
			"passage": "Document the row order of the combined provider (concatenation order of the inputs), whether `validationIndices` and per-row outputs refer to that combined order, and its batch boundaries.",
			"state": "delivered",
			"evidence": [
				"src/training/DatasetProvider.ts#L140",
				"src/training/DatasetProvider.test.ts",
				"specification/public-api/metrics.md"
			]
		},
		{
			"item": "Q3",
			"passage": "Accept a label-keyed record for `classPrior`/`priors` (as `classWeight` does), keeping arrays for compatibility",
			"state": "delivered",
			"evidence": [
				"specification/public-api/hyperparameters.md#class-label-options",
				"src/models/bayesian/class-prior.test.ts#L12",
				"src/training/class-label-options.test.ts"
			]
		},
		{
			"item": "Q4",
			"passage": "with their order documented as `classLabels` order.",
			"state": "withdrawn",
			"reason": "The approved upstream plan retained observed portable array order because `classLabels` order can silently reassign existing priors. The archived duration owner confirmed this decision for request §3. The label-keyed record supplies order-independent input.",
			"evidence": [
				"web-ml@bfce949fd46e1f2fbbff1f7875bfb40b825ebb25:specification/plans/naive-bayes-probability-edge-cases.md#L103",
				"web-ml@a6ac458cda2c6daf29c4bac831a6b499cb176837:specification/plans/naive-bayes-probability-edge-cases.md#L112",
				"web-ml@426fa4eadaccc10a11689fbac05c6765440507aa:specification/plans/archive/duration-definitions-and-combined-dataset-order.md#L29"
			]
		},
		{
			"item": "Q5",
			"passage": "Use one option name across the three Naive Bayes models, or document why they differ.",
			"state": "delivered",
			"evidence": [
				"src/models/bayesian/types.ts",
				"src/models/bayesian/gaussian-nb.test.ts#L116",
				"specification/public-api/hyperparameters.md#class-label-options"
			]
		},
		{
			"item": "Q6",
			"passage": "State which applies where, or retire one.",
			"state": "delivered",
			"evidence": [
				"specification/plans/archive/configurable-tabular-preprocessing.md",
				"src/training/preprocessing.ts",
				"specification/internals/dataset-provider.md",
				"specification/public-api/tabular-preprocessing.md"
			]
		},
		{
			"item": "Q7",
			"passage": "Document the floor in the declaration.",
			"state": "delivered",
			"evidence": [
				"src/models/bayesian/types.ts#L39",
				"specification/public-api/hyperparameters.md#gaussiannb",
				"user-guide/models/gaussian-nb.md"
			]
		},
		{
			"item": "Q8",
			"passage": "State the domain in both.",
			"state": "delivered",
			"evidence": [
				"specification/plans/archive/decision-tree-pruning-leaf-budget-and-class-weights.md",
				"src/models/trees/types.ts#L32",
				"specification/public-api/model-specifications/models/decision-tree-classifier.json#L76",
				"specification/public-api/model-specifications/models/decision-tree-regressor.json#L77"
			]
		}
	],
	"attestation": {
		"complete": true,
		"reviewer": "Codex (GPT-6)",
		"utc": "2026-12-01T18:17:40Z",
		"body_sha256": "cd854466cd67abcf716d1f05de89a9c25bce0fabb21600949b762e2785b557e9",
		"inventory_sha256": "aac01ead5fab49eb27e959fd64775f1376c8ebf7e57e46877da846c94ce917af"
	}
}
```
