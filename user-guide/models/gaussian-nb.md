# Gaussian Naive Bayes

**Algorithm ID:** `gaussian-nb`

Gaussian Naive Bayes (GNB) is a classification algorithm that assumes the continuous values associated with each class are distributed normally (Gaussian distribution). It is a variant of Naive Bayes that applies maximum a posteriori (MAP) estimation to continuous data.

Under the hood, `web-ml` fits Gaussian Naive Bayes by computing the mean and variance of the features for each class.

## When to Use It

- **Continuous Data**: Datasets where features represent continuous measurements rather than discrete counts or booleans.
- **Fast Training**: Naive Bayes models train extremely quickly and are computationally lightweight.
- **Multiclass Classification**: Predicting one outcome from many mutually exclusive classes.

## Quick Example

```typescript
import { ArrayDatasetProvider, createTrainingClient } from 'web-ml';

const client = createTrainingClient();
const myDatasetProvider = new ArrayDatasetProvider(
	8,
	2,
	1,
	new Float64Array([0, 2, 1, 3, 2, 4, 3, 0, 4, 1, 0, 2, 1, 3, 2, 4]),
	new Float64Array([0, 0, 0, 0, 1, 1, 1, 1])
);

const run = client.train({
	algorithm: 'gaussian-nb',
	classLabels: ['indoor', 'outdoor'],
	options: {
		varSmoothing: 1e-9
	},
	data: myDatasetProvider
});

const { model } = await run.result;

// Predict the most likely class label
const prediction = model.predict([[1.1, 2.0]]);

// Predict probabilities for each class
const probabilities = model.predictProba([[1.1, 2.0]]);
```

## Class priors

Set `classPrior` with one finite, non-negative value for every observed class. A record uses
one `String(label)` key per class. For example, `{ '2': 0.8, '10': 0.2 }` gives label `2`
the prior `0.8` for either request label order.

An array follows the distinct observed labels in portable order: booleans (`false`, `true`),
then finite numbers ascending, then case-sensitive strings by UTF-16 code units. For
labels `10` and `2`, `[0.8, 0.2]` is equivalent to the record above. Supplied priors are
used as given in the joint scores. GaussianNB uses `priors` as an alias when `classPrior` is omitted or null.
Restored models keep their stored class order. When refitting a model trained with locale
collation, check the positions in any prior array against the portable order above.

```typescript
import { ArrayDatasetProvider, createTrainingClient } from 'web-ml';

const client = createTrainingClient();
const run = client.train({
	algorithm: 'gaussian-nb',
	classLabels: [10, 2],
	options: { classPrior: { '2': 0.8, '10': 0.2 } },
	data: new ArrayDatasetProvider(
		6,
		2,
		1,
		new Float64Array([0, 1, 1, 0, 0, 2, 5, 4, 6, 5, 4, 6]),
		new Float64Array([0, 0, 0, 1, 1, 1])
	)
});

const { model } = await run.result;
model.classes_; // [2, 10]
model.predict([[1, 1]]);
```

At least one observed prior must be positive. If an all-zero prior previously gave you
uniform priors, supply equal positive values.
A zero prior has posterior probability 0. Invalid priors fail with `invalid-request`
before fitting, including in search and cross-validation. See the
[class-label options](../../specification/public-api/hyperparameters.md#class-label-options)
for valid records and how their keys are checked.

## Inspecting the fitted model

`model.predictJointLogProba(X)` returns the unnormalised joint log-likelihood per class, and `featureContributions(model, X)` splits it exactly into the class log prior plus one term per input column. See [Model inspection](../model-inspection.md#feature-contributions).

`model.predictLogProba(X)` returns the normalised log probabilities. If every class has an
impossible joint score, the posterior uses the normalised class priors and
`model.unsupportedRows(X)` flags that row with 1.

## Hyperparameters

You can configure the model's behavior by passing these properties into the `options` object.

| Option         | Default | Description                                                                                                                                               |
| :------------- | :------ | :-------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `classPrior`   | `null`  | Finite non-negative values by observed class, in a dense array or label-keyed record.                                                                     |
| `priors`       | `null`  | Alias used when `classPrior` is omitted or null.                                                                                                          |
| `varSmoothing` | `1e-9`  | Effective variance is `max(classVariance + varSmoothing * s, Number.EPSILON * s)`, where `s` is the largest global feature variance or 1 when it is zero. |

## Tune a binary decision threshold

For binary classification, the tuner can select a cutoff from GaussianNB's
validation probabilities.

```typescript
import { createTuner } from 'web-ml';

const search = createTuner().search({
	algorithm: 'gaussian-nb',
	trainingData,
	validationData,
	classLabels: ['negative', 'positive'],
	searchSpace: { varSmoothing: { kind: 'log-uniform', min: 1e-10, max: 1e-6 } },
	scoring: 'f1',
	thresholdTuning: { positiveLabel: 'positive' },
	strategy: { kind: 'random-search', nTrials: 12, randomState: 4 }
});
const result = await search.result;
const predictions = result.bestModel.predict([[1.1, 2.0]]);
console.log(result.bestDecisionThreshold, predictions);
```
