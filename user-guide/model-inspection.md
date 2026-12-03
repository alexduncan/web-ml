# Model inspection

Fitted models expose what they learned. Decision trees give their full structure and the path
each row takes, Naive Bayes and logistic regression decompose their scores exactly into one term
per input column, MLPs can report a held-out loss per epoch, and `permutationImportance` measures
how much any fitted classifier or regressor relies on each column or group of columns.

Everything on this page runs on the calling thread, never starts a training worker, and returns
freshly allocated typed arrays you own. The exact layouts, formulas and errors are in the
[model inspection specification](../specification/public-api/model-inspection.md).

Contributions and tree `featureImportances_` are per **model input column** and can be summed by
source using `outputColumns`. Permutation importances are per unit and are not summed: group
columns by `outputColumns[i].sourceIndex` and pass them as `featureGroups`, as shown in
[Grouped permutation importance](#grouped-permutation-importance).

## Decision tree structure

`tree_` returns parallel typed arrays with one entry per node in pre-order (root 0, left child
first). `apply` gives the leaf of each row, `decisionPath` the root-to-leaf node indices, and
`featureImportances_` the normalised mean decrease in impurity. `maxDepth_` is the realised depth
with the root at 0, not the configured `maxDepth`.

```typescript
import { ArrayDatasetProvider, createTrainingClient } from 'web-ml';

const run = createTrainingClient().train({
	algorithm: 'decision-tree-classifier',
	classLabels: ['low', 'high'],
	options: { maxDepth: 3 },
	data: new ArrayDatasetProvider(
		6,
		2,
		1,
		new Float64Array([0, 5, 1, 5, 2, 5, 7, 5, 8, 5, 9, 5]),
		new Float64Array([0, 0, 0, 1, 1, 1])
	)
});
const { model } = await run.result;

const tree = model.tree_;
console.log(tree.nodeCount, model.nLeaves_, model.maxDepth_);
console.log(tree.feature, tree.threshold, tree.nodeSamples);

const rows = [
	[1, 5],
	[8, 5]
];
console.log(model.apply(rows)); // leaf node index per row
const { indptr, indices } = model.decisionPath(rows);
console.log(indices.subarray(indptr[0], indptr[1])); // nodes visited by row 0
console.log(model.featureImportances_); // the constant second column gets 0
```

A row goes left when `x[feature] <= threshold` and right otherwise, including `NaN`. A tree
state saved before node statistics were recorded still predicts and supports `apply`, but `tree_`
and `featureImportances_` ask for a refit.

The classifier's `tree_` also exposes `weightedNodeSamples` and
`weightedClassCounts`; with no class weights these match its row counts. Both tree
models expose `nLeaves_` and `costComplexityPruningPath()`, whose freshly owned
arrays describe pruning from the returned tree to a stump. A pruned fit's path
starts from that fit, not from its original unpruned tree. Legacy states without
node statistics still predict but need refitting to report the pruning path.

## Feature contributions

`featureContributions` splits a Naive Bayes joint log-likelihood or a logistic-regression linear
score exactly into a base term (class log prior or intercept) plus one term per input column. With
`C` score columns and `T = featureCount + 1`, `values[(row * C + c) * T]` is the base term and
`values[(row * C + c) * T + 1 + j]` the term for column `j`. Summing a block left to right
reproduces `predictJointLogProba` or `decisionFunction` bit for bit.

```typescript
import { ArrayDatasetProvider, createTrainingClient, featureContributions } from 'web-ml';

const run = createTrainingClient().train({
	algorithm: 'logistic-regression',
	classLabels: ['no', 'yes'],
	options: { solver: 'sgd', learningRate: 0.1, maxIter: 300 },
	data: new ArrayDatasetProvider(
		6,
		2,
		1,
		new Float64Array([0, 0, 0, 1, 1, 0, 1, 1, 2, 1, 2, 2]),
		new Float64Array([0, 0, 0, 1, 1, 1])
	)
});
const { model } = await run.result;

const rows = [
	[1, 1],
	[2, 2]
];
const contributions = featureContributions(model, rows);
console.log(contributions.score, contributions.columnLabels); // 'decision-function', ['yes']

const width = contributions.featureCount + 1;
for (let row = 0; row < contributions.rowCount; row += 1) {
	const block = contributions.values.subarray(row * width, (row + 1) * width);
	console.log('intercept', block[0], 'per column', block.subarray(1));
}
console.log(model.decisionFunction(rows)); // the same scores, shape [2, 1]
```

All three Naive Bayes models implement `predictJointLogProba(X)` for the raw joint scores
and `predictLogProba(X)` for the normalised log probabilities. A zero prior contributes
`-Infinity` to the joint score and gives probability 0. `unsupportedRows(X)` flags rows
whose joint scores provide no support for any class. Those rows use the normalised class
priors as their posterior. Without a decision threshold, the largest log prior determines
an unsupported row's predicted class, and the largest contribution sum determines a supported
row's predicted class. A stored binary threshold applies to the reported probabilities. At
threshold 0, the positive class can be selected even when its probability is 0. Use
`predictLogProba(X)` to inspect log posteriors when very small probabilities round to 0.

MultinomialNB and BernoulliNB also expose `classLogPrior_`, and BernoulliNB exposes
`featureLogProb_`. Multiclass and multi-label logistic regression give one score column per class; for a multinomial model the columns are logits whose softmax is `predictProba`.

## MLP validation loss

Set `validationFraction` to hold out a share of the fit rows and record the data loss on them each
epoch (never including the `alpha` penalty). The held-out rows are not trained on. Unless
`earlyStopping` or `restoreBestWeights` applies, the fitted model keeps its final weights, `tol`
monitors the training loss and `bestEpoch_` is informational.

```typescript
import { ArrayDatasetProvider, createTrainingClient } from 'web-ml';

const features = new Float64Array(80);
const targets = new Float64Array(40);
for (let row = 0; row < 40; row += 1) {
	features[row * 2] = row / 10;
	features[row * 2 + 1] = (row * 7) % 5;
	targets[row] = row % 2;
}

const run = createTrainingClient().train({
	algorithm: 'mlp-classifier',
	classLabels: ['even', 'odd'],
	options: {
		hiddenLayerSizes: [4],
		maxIter: 50,
		tol: 0,
		randomState: 1,
		validationFraction: 0.25
	},
	data: new ArrayDatasetProvider(40, 2, 1, features, targets)
});
const { model } = await run.result;

console.log(model.lossCurve_.length, model.validationLossCurve_?.length);
console.log('lowest validation loss at epoch', model.bestEpoch_);
```

Classifiers split stratified by class, regressors with a seeded shuffle, both seeded from
`randomState` (0 when omitted). The split is taken after any tabular preprocessing; callers who
need a strictly unseen holdout use the [evaluation](evaluation.md) entry points. Worker curves are
repeatable on one machine but can differ across machines with different worker counts.

## MLP early stopping and weight decay

With `earlyStopping: true` (which requires `validationFraction`), training stops once the validation
loss has failed to improve by more than `tol` for `nIterNoChange` consecutive epochs, so the curves
have at most `bestEpoch_ + nIterNoChange + 1` entries. The fitted parameters are those of
`bestEpoch_` unless `restoreBestWeights: false`, and `stopReason_` says why training ended
(`'max-iter'`, `'tol'` or `'early-stopping'`). `tol` also keeps its role as the training-objective
stop rule, so use `tol: 0` to stop on the validation loss alone. `alpha` adds an L2 penalty on the
weights (not the biases) to the training objective; `lossCurve_` includes it and
`validationLossCurve_` does not. Restoration keeps one extra copy of the parameters in memory.

```typescript
import { ArrayDatasetProvider, createTrainingClient } from 'web-ml';

const features = new Float64Array(120);
const targets = new Float64Array(60);
for (let row = 0; row < 60; row += 1) {
	features[row * 2] = row / 10;
	features[row * 2 + 1] = (row * 7) % 5;
	targets[row] = row % 3 === 0 ? 1 : 0;
}

const run = createTrainingClient().train({
	algorithm: 'mlp-classifier',
	classLabels: ['no', 'yes'],
	options: {
		hiddenLayerSizes: [16],
		solver: 'sgd',
		learningRate: 0.1,
		maxIter: 500,
		tol: 0,
		randomState: 1,
		validationFraction: 0.25,
		earlyStopping: true,
		nIterNoChange: 5,
		alpha: 0.001
	},
	data: new ArrayDatasetProvider(60, 2, 1, features, targets)
});
const { model } = await run.result;

console.log(model.stopReason_, 'after', model.nIter_, 'epochs');
console.log('weights restored from epoch', model.bestEpoch_);
```

## Permutation importance

`permutationImportance` shuffles one column, or one group of columns, at a time and reports how much a score falls. It works
for any fitted classifier using `ClassificationScoring` or single-output regressor using
`RegressionScoring`, the supervised tuning catalogue. It runs on the calling thread, yielding to the event loop between
evaluations. A shuffle has exactly zero importance when the outputs used by its scorer stay
the same. A probability scorer can detect a change in confidence even if every predicted label stays the same.

```typescript
import { ArrayDatasetProvider, createTrainingClient, permutationImportance } from 'web-ml';

const rows = [
	[0, 5],
	[1, 5],
	[2, 5],
	[3, 5],
	[6, 5],
	[7, 5],
	[8, 5],
	[9, 5]
];
const labels = ['a', 'a', 'a', 'a', 'b', 'b', 'b', 'b'];

const run = createTrainingClient().train({
	algorithm: 'decision-tree-classifier',
	classLabels: ['a', 'b'],
	data: new ArrayDatasetProvider(
		8,
		2,
		1,
		Float64Array.from(rows.flat()),
		Float64Array.from(labels, (label) => (label === 'a' ? 0 : 1))
	)
});
const { model } = await run.result;

const controller = new AbortController();
const result = await permutationImportance(
	model,
	{ features: rows, targets: labels },
	{ scoring: 'accuracy', nRepeats: 10, randomState: 1, signal: controller.signal }
);
console.log(result.baselineScore);
console.log(result.importancesMean, result.importancesStd);
```

Binary scorers use entry 1 of `classLabels` (default `model.classes_`) as the positive label.
Probability scorers require probabilities and align columns to that axis; binary uncalibrated SVC
ranking uses decision margins. Lower-is-better scorers reverse the score difference so positive
importance means a helpful feature. A regressor
must predict one value per row; a multi-output regressor is rejected with a `RangeError` after a
single `predict` call. An aborted `signal` rejects with an `AbortError`.

## Grouped permutation importance

Group one-hot columns, missing indicators and datetime expansions to keep each source's outputs
together during a shuffle. Score drops are not additive, so grouping measures the source as a
whole. Prefer held-out rows for inspection. `groupCount` reports the number of permutation units.
`groupKeys` let paired comparisons use the same row permutations across models with different
input columns; a stable hash of each source name is one way to choose keys.

```typescript
import { ArrayDatasetProvider, createTrainingClient, encodeTabularFeatures, permutationImportance } from 'web-ml';

const rows = [[20, 'blue'], [30, 'red'], [25, 'green'], [40, 'blue'], [50, 'red'], [60, 'green']];
const labels = ['no', 'no', 'no', 'yes', 'yes', 'yes'];
const packed = encodeTabularFeatures(rows, [
	{ name: 'age', kind: 'numeric' },
	{ name: 'colour', kind: 'categorical' }
]);
const { model, preprocessor, outputColumns } = await createTrainingClient().train({
	algorithm: 'decision-tree-classifier',
	classLabels: ['no', 'yes'],
	data: new ArrayDatasetProvider(rows.length, 2, 1, packed.features, Float64Array.from([0, 0, 0, 1, 1, 1])),
	preprocessing: { columns: packed.columns }
}).result;
if (preprocessor === undefined || outputColumns === undefined) throw new Error('tabular preprocessing was not applied');
const bySource = new Map<number, number[]>();
outputColumns.forEach((column, index) => {
	const group = bySource.get(column.sourceIndex);
	if (group === undefined) bySource.set(column.sourceIndex, [index]);
	else group.push(index);
});
const featureGroups = [...bySource.values()];
const groupKeys = featureGroups.map((group) => {
	const source = outputColumns[group[0]!]!.source;
	let hash = 2166136261;
	for (let i = 0; i < source.length; i += 1) hash = Math.imul(hash ^ source.charCodeAt(i), 16777619) >>> 0;
	return hash;
});
const features = preprocessor.transform(rows);
try {
	const result = await permutationImportance(model, { features, targets: labels }, {
		scoring: 'accuracy', featureGroups, groupKeys
	});
	console.log(result.groupCount, result.importancesMean);
} finally {
	features.dispose();
}
```

## Native categorical tree inspection

For a classifier, `tree_.categorical` identifies categorical nodes and
`leftCategoriesIndptr` selects each node's slice of `leftCategories`. Numeric
thresholds remain in `tree_.threshold`; categorical nodes and leaves have `NaN` there.
`categoricalFeatures_` returns the fitted model-input indices.
