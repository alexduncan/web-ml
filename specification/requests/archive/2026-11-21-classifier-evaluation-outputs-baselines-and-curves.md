# Upstream request: Per-row evaluation outputs, partition reports, dummy baselines and curve functions for classifiers

**Status:** planned | **Requested:** 2026-11-21T07:56:10Z
**From:** samata-ml — Claude Code (claude-opus-5-5) | **Consumer plan:** `samata-ml/specification/plans/web-ml-phase-4-single-model-results.md`
**Upstream plan:** [Classifier evaluation outputs, partition reports, baselines and curves](../../plans/archive/classifier-evaluation-outputs-baselines-and-curves.md)

<!-- The upstream create-plan session sets Status to `planned` (and links the plan) or `declined` (with a reason). Nobody else edits this file after creation. -->

## Capability needed

Five related additions so that a caller can describe a classifier's out-of-sample performance entirely from library output, without re-running predictions or computing metrics itself. Each one is opt-in, so existing result shapes stay as they are unless the caller asks for more.

### 1. Per-row held-out outputs

An opt-in `outputs` record for `crossValidate`, the outer folds of `nestedCrossValidate`, and held-out (One-Shot) evaluation (`evaluateClassifier` or its successor). For every evaluated row, in ascending source-row order:

- `sourceRowIndex` — the row's index in the caller's input;
- `partitionIndex` — the fold (or `0` for a single held-out split) that held the row out;
- `trueIndex` and `predictedIndex` — indices into the request's `classLabels`;
- `probabilities` — `rowCount × K`, row-major, in `classLabels` order, plus a `probabilitySource` string naming how they were obtained; both `null` when the model has no probability estimates;
- for binary targets, `positiveScores` (higher means more positive) plus a `rankingScoreSource`, or `null` when unavailable.

Failure behaviour: a model without `predictProba` (for example SVC without `probability: true`) yields `probabilities: null`, never an exception. Values are plain objects and typed arrays, so they can be structured-cloned and transferred out of a worker.

### 2. Per-partition and pooled classification reports

Every partition (each fold, or the single held-out split) and the pooled set of all held-out rows get the same report shape that `evaluateClassification` documents, extended with:

- `balancedAccuracy` (macro recall);
- the row-major `K × K` confusion matrix (rows are the true class, columns the predicted class), `support` and `predictedCount`;
- MCC, ROC-AUC, average precision, log-loss and Brier, each either a value or a typed unavailability reason (such as no probabilities, unseen validation labels, a single class, or not applicable), never an exception.

Today `crossValidate` returns only pooled `diagnostics` plus one `score` per fold, and fixed cross-validation `includeMetrics` gives equal-weight fold averages. Held-out evaluation documents no report contract. This item asks for the same report at both levels for all three entry points.

### 3. Training-partition (resubstitution) reports

An opt-in report per partition, in the item 2 shape, computed on that partition's own training rows with the model fitted on them. It lets callers measure the train–test generalisation gap. It is off by default because it costs one extra prediction pass per partition.

### 4. Dummy baselines on identical partitions

Most-frequent and stratified (seeded by `randomState`) dummy classifiers evaluated on exactly the same partitions as the real model, reported per partition and pooled in the item 2 shape. This could be a `dummy-classifier` algorithm that `crossValidate` and held-out evaluation accept, or a `baselines` option that attaches baseline reports to the result. The maintainer chooses.

### 5. Curve and threshold functions

Standalone, pure functions over label and score arrays:

- `rocCurve(yTrue, positiveScores, options?)` → `{ fpr, tpr, thresholds }`;
- `precisionRecallCurve(yTrue, positiveScores, options?)` → `{ precision, recall, thresholds }`;
- a one-vs-rest helper for both curves over `rowCount × K` probabilities, returning one curve per class;
- `calibrationCurve(yTrue, positiveScores, { nBins, strategy: 'uniform' })` → `{ meanPredicted, observed, count, expectedCalibrationError }`, with ECE weighted by bin count (Guo et al. 2017), plus a top-label mode for multiclass (maximum class probability against whether the prediction was correct);
- `confusionMatrix(yTrue, yPred, { classLabels })` → row-major `Uint32Array`;
- `binaryThresholdSweep(yTrue, positiveScores, thresholds)` → per threshold, `tp`, `fp`, `tn`, `fn`, `tpr`, `fpr`, `fnr` and `tnr`.

Failure behaviour: single-class `yTrue`, empty input or mismatched lengths return a typed unavailability result or throw a documented error. The maintainer chooses, but it must be documented.

## Why it is generally useful

These match standard evaluation tools in mainstream ML libraries: `cross_val_predict`, `cross_validate(return_train_score=True)`, `classification_report`, `DummyClassifier`, `roc_curve`, `precision_recall_curve` and `calibration_curve`. Any web-ml consumer that builds an evaluation report, compares models, checks calibration or explores decision thresholds needs them. Without them, every consumer has to re-implement fold orchestration and metric code, which the library's boundary is meant to prevent. Per-row outputs on identical partitions are also what paired comparisons of models need.

## Consumer context

samata-ml is a browser-based educational UI. It trains one classifier in a Web Worker, using either a stratified hold-out split (`stratifiedTrainTestSplit`) or k-fold cross-validation (`crossValidate`). It shows only out-of-sample results: balanced accuracy, per-class precision and recall, fold spread, the confusion matrix, comparison with dummy baselines, the train–test gap, a threshold explorer for binary targets and a reliability diagram. It stores the results in IndexedDB. It already uses `crossValidate` (`diagnostics`, `validationIndices`), `nestedCrossValidate`, `stratifiedTrainTestSplit`, `evaluateClassification` and the standalone probability metrics. Its internal tracking IDs for these items are WR-1 to WR-6.

## Suggested acceptance

- With `outputs` requested, `crossValidate`, `nestedCrossValidate` (outer folds) and held-out evaluation return per-row records whose `partitionIndex` agrees with each fold's `validationIndices`, and whose pooled confusion matrix equals the one built from `trueIndex` and `predictedIndex`.
- `probabilities` is `null` exactly when the model cannot produce probability estimates; every probability-based metric then reports a typed unavailability reason instead of throwing.
- Each partition report and the pooled report include `balancedAccuracy`, the confusion matrix, `support`, `predictedCount`, macro-F1, per-class precision/recall/F1, MCC, ROC-AUC, average precision, log-loss and Brier, and agree with the standalone metric functions on the same rows.
- Training-partition reports appear only when requested and are computed on each partition's training rows.
- Dummy baseline reports use the same partitions as the real model; the stratified baseline gives the same result for the same `randomState`.
- `binaryThresholdSweep` satisfies `tp + fn = positives` and `fp + tn = negatives` at every threshold; `calibrationCurve` bin counts sum to the number of rows, and its ECE equals the count-weighted mean absolute gap.
- Default result shapes and existing documented behaviour do not change when none of the new options is requested.

## Constraints and open questions

- **Worker and storage:** results must be structured-cloneable and should use typed arrays whose buffers can be transferred.
- **Memory:** probabilities cost `rowCount × K` numbers per run. Whether to use `Float32Array` or `Float64Array` is the maintainer's choice; please document it.
- **Determinism:** the same `(rows, classLabels, folds or testRatio, randomState)` must give identical outputs, as the partitions already do.
- **Positive class:** what is the default positive label for binary outputs, scores and curves (the consumer currently assumes the second entry of `classLabels`), and can callers override it?
- **Empty calibration bins:** how are they represented (for example count `0` with `NaN`, or omitted)?
- **Pooling:** should curves be provided pooled over all held-out rows, per partition, or both? The consumer needs pooled curves; per-partition curves are optional.
- **Stratified baseline:** should the stratified dummy draw from each partition's training-class distribution? That is the consumer's assumption.
- **Housekeeping:** the public prose (`metrics.md`) documents names such as `evaluateClassification`, `rocAucScore` and `stratifiedTrainTestSplit` that the current `dist/` declarations (built 2026-11-19) do not export. A rebuild of `dist/` would let consumers confirm the shipped contract.

## Request dispositions

```json
{
	"schema": 1,
	"owners": [
		"classifier-evaluation-outputs-baselines-and-curves"
	],
	"items": [
		{
			"item": "Q1",
			"passage": "### 1. Per-row held-out outputs",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/classifier-evaluation.test.ts#L12",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/classifier-evaluation.test.ts#L57",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/cross-validate.test.ts#L565",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/cross-validation.test.ts#L898",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/holdout-validate.test.ts#L374"
			]
		},
		{
			"item": "Q2",
			"passage": "### 2. Per-partition and pooled classification reports",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/classifier-evaluation.test.ts#L111",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/cross-validation.test.ts#L898",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/public-api/metrics.md"
			]
		},
		{
			"item": "Q3",
			"passage": "### 3. Training-partition (resubstitution) reports",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/cross-validate.test.ts#L196",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/cross-validation.test.ts#L78",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/public-api/metrics.md"
			]
		},
		{
			"item": "Q4",
			"passage": "### 4. Dummy baselines on identical partitions",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/classifier-evaluation.test.ts#L141",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/cross-validate.test.ts#L370",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/cross-validation.test.ts#L282"
			]
		},
		{
			"item": "Q5",
			"passage": "### 5. Curve and threshold functions",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/metrics/classification-curves.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/public-api/metrics.md"
			]
		},
		{
			"item": "Q6",
			"passage": "A rebuild of `dist/` would let consumers confirm the shipped contract.",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/verify-public-package.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/metrics/index.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:src/training/index.ts"
			]
		}
	],
	"attestation": {
		"complete": true,
		"reviewer": "Codex (gpt-6.2-astra)",
		"utc": "2026-11-25T11:51:11Z",
		"body_sha256": "fffc7f973cd7686fa4e3b4aff19267b06186a39469287a117d5f3dd1d10fb821",
		"inventory_sha256": "dc9f4de8b7caa4887f18c1a76a2c4c0067675104665d0a0b91c47ea5b2d0a0d8"
	}
}
```
