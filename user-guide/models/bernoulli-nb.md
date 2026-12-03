# Bernoulli Naive Bayes

**Algorithm ID:** `bernoulli-nb`

Bernoulli Naive Bayes (BNB) is a classification algorithm for multivariate Bernoulli models. Like Multinomial Naive Bayes, this classifier is suitable for discrete data. The difference is that while MultinomialNB works with occurrence counts, BernoulliNB is designed for binary/boolean features.

Under the hood, `web-ml` fits Bernoulli Naive Bayes by calculating the empirical log probability of features given each class.

## When to Use It

- **Binary/Boolean Features**: Text classification with 'word occurrence' vectors (rather than word count vectors), or any dataset where features are independently distributed booleans.
- **Fast Training**: Naive Bayes models train extremely quickly and are computationally lightweight.
- **Multiclass Classification**: Predicting one outcome from many mutually exclusive classes.

## Quick Example

```typescript
import { ArrayDatasetProvider, createTrainingClient } from 'web-ml';

const client = createTrainingClient();
const myDatasetProvider = new ArrayDatasetProvider(
	8,
	3,
	1,
	new Float64Array([0, 2, 4, 1, 3, 0, 2, 4, 1, 3, 0, 2, 4, 1, 3, 0, 2, 4, 1, 3, 0, 2, 4, 1]),
	new Float64Array([0, 0, 0, 0, 1, 1, 1, 1])
);

const run = client.train({
	algorithm: 'bernoulli-nb',
	classLabels: ['ham', 'spam'],
	options: {
		alpha: 1.0,
		binarize: 0.0
	},
	data: myDatasetProvider
});

const { model } = await run.result;

// Predict the most likely class label
const prediction = model.predict([[1, 0, 0]]);

// Predict probabilities for each class
const probabilities = model.predictProba([[1, 0, 0]]);
```

## Class priors

Set `classPrior` with one finite, non-negative value for every observed class. A record uses
one `String(label)` key per class. For example, `{ '2': 0.8, '10': 0.2 }` gives label `2`
the prior `0.8` for either request label order.

An array follows the distinct observed labels in portable order: booleans (`false`, `true`),
then finite numbers ascending, then case-sensitive strings by UTF-16 code units. For
labels `10` and `2`, `[0.8, 0.2]` is equivalent to the record above. Supplied priors are
used as given in the joint scores. Explicit priors override `fitPrior`.
Restored models keep their stored class order. When refitting a model trained with locale
collation, check the positions in any prior array against the portable order above.

```typescript
import { ArrayDatasetProvider, createTrainingClient } from 'web-ml';

const client = createTrainingClient();
const run = client.train({
	algorithm: 'bernoulli-nb',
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
uniform priors, supply equal positive values or use `fitPrior: false`.
A zero prior has posterior probability 0. Invalid priors fail with `invalid-request`
before fitting, including in search and cross-validation. See the
[class-label options](../../specification/public-api/hyperparameters.md#class-label-options)
for valid records and how their keys are checked.

## Inspecting the fitted model

`model.classLogPrior_` holds each class's log prior, `model.featureLogProb_` the log probability that each binarised feature is present per class, and `model.predictJointLogProba(X)` the unnormalised joint log-likelihood. `featureContributions(model, X)` splits that score exactly; an absent feature contributes its stored negative log probability. See [Model inspection](../model-inspection.md#feature-contributions).

`model.predictLogProba(X)` returns the normalised log probabilities. If every class has an
impossible joint score, the posterior uses the normalised class priors and
`model.unsupportedRows(X)` flags that row with 1. JSON text round trips preserve impossible log probabilities, including with `alpha: 0`.

## Hyperparameters

You can configure the model's behavior by passing these properties into the `options` object.

| Option       | Default | Description                                                                                                                           |
| :----------- | :------ | :------------------------------------------------------------------------------------------------------------------------------------ |
| `alpha`      | `1.0`   | Additive (Laplace/Lidstone) smoothing parameter (0 for no smoothing).                                                                 |
| `forceAlpha` | `true`  | If false and alpha is very close to zero, alpha will be set to 1e-10.                                                                 |
| `binarize`   | `0.0`   | Threshold for binarizing (mapping to booleans) of sample features. If `null`, input is presumed to already consist of binary vectors. |
| `fitPrior`   | `true`  | Whether to learn class prior probabilities or not.                                                                                    |
| `classPrior` | `null`  | Finite non-negative values by observed class, in a dense array or label-keyed record. Overrides `fitPrior`.                           |

## Tune a binary decision threshold

For binary classification, the tuner can select a cutoff from BernoulliNB's
validation probabilities.

```typescript
import { createTuner } from 'web-ml';

const search = createTuner().search({
	algorithm: 'bernoulli-nb',
	trainingData,
	validationData,
	classLabels: ['negative', 'positive'],
	searchSpace: { alpha: { kind: 'uniform', min: 0.1, max: 2 } },
	scoring: 'f1',
	thresholdTuning: { positiveLabel: 'positive' },
	strategy: { kind: 'random-search', nTrials: 12, randomState: 4 }
});
const result = await search.result;
const predictions = result.bestModel.predict([[1, 0, 0]]);
console.log(result.bestDecisionThreshold, predictions);
```
