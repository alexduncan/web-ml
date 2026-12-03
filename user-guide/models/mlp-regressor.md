# Multi-layer Perceptron Regressor

**Algorithm ID:** `mlp-regressor`

The Multi-layer Perceptron (MLP) Regressor is a feedforward artificial neural network used for regression tasks. It optimizes the mean squared error (MSE) loss function using gradient descent.

MLPRegressor defaults to full-batch Adam and also supports full-batch SGD.

## When to Use It

- **Continuous Regression**: Predicting continuous numeric values (e.g., predicting house prices, temperature, etc.).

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
	algorithm: 'mlp-regressor',
	options: {
		hiddenLayerSizes: [5, 2],
		activation: 'relu',
		learningRate: 0.001,
		maxIter: 1000
	},
	data: myDatasetProvider
});

const { model } = await run.result;

// Predict continuous numeric values
const predictions = model.predict([
	[2, 2],
	[-1, -2]
]);
```

## Validation loss and early stopping

Set `validationFraction` (strictly between 0 and 1) to hold out a seeded random share of the fit rows and record the mean squared error (without any `alpha` penalty) on them every epoch. `model.validationLossCurve_` lines up with `model.lossCurve_` and `model.bestEpoch_` is the first minimum; both are `null` without the option. The held-out rows are not trained on and the validation loss is always the unpenalised data loss.

Add `earlyStopping: true` to stop once the validation loss has failed to improve by more than `tol` for `nIterNoChange` epochs. The fitted weights are then those of `bestEpoch_` (`restoreBestWeights`, on by default with early stopping), and `model.stopReason_` reports `'max-iter'`, `'tol'` or `'early-stopping'`. `tol` serves two roles: it also stops training when the training objective changes by at most `tol` between epochs, so set `tol: 0` to stop on the validation loss alone. `alpha` adds an L2 penalty on the weights (not the biases); `lossCurve_` and progress `loss` then include the penalty. See [Model inspection](../model-inspection.md#mlp-validation-loss) and [MLP early stopping and weight decay](../model-inspection.md#mlp-early-stopping-and-weight-decay).

## Hyperparameters

You can configure the model's behavior by passing these properties into the `options` object.

| Option               | Default                   | Description                                                                                                                                                                                                                                       |
| :------------------- | :------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `hiddenLayerSizes`   | `[100]`                   | An array where the i-th element represents the number of neurons in the i-th hidden layer. Can also be a single number for one layer.                                                                                                             |
| `activation`         | `'relu'`                  | Activation function for the hidden layers. Options: `'identity'`, `'logistic'`, `'tanh'`, or `'relu'`.                                                                                                                                            |
| `solver`             | `'adam'`                  | Choose `'adam'` or `'sgd'`. Adam is the default and uses fixed settings.                                                                                                                                                                          |
| `learningRate`       | `0.001`                   | SGD step size. Adam uses the fixed rate `0.001`.                                                                                                                                                                                                  |
| `maxIter`            | `200`                     | Maximum number of passes over the training data.                                                                                                                                                                                                  |
| `tol`                | `1e-6`                    | Stops training when the absolute change of the training objective between successive epochs is at most this value (`0` disables this rule). With `earlyStopping`, also the minimum decrease of the validation loss that counts as an improvement. |
| `randomState`        | `undefined`               | Determines random number generation for weights and bias initialization. Set to an integer for reproducible results.                                                                                                                              |
| `validationFraction` | `null`                    | Fraction of the fit rows, strictly between 0 and 1, held out to report `validationLossCurve_` and `bestEpoch_`.                                                                                                                                   |
| `alpha`              | `0`                       | L2 penalty on weight matrices (never biases): adds `alpha / (2 * nTrain) * sum(W^2)` to the training objective. `0` disables it.                                                                                                                  |
| `earlyStopping`      | `false`                   | Stop when the validation loss has not improved by more than `tol` for `nIterNoChange` epochs. Requires `validationFraction`.                                                                                                                      |
| `nIterNoChange`      | `10`                      | Patience for `earlyStopping`, an integer of at least 1. Ignored without `earlyStopping`.                                                                                                                                                          |
| `restoreBestWeights` | effective `earlyStopping` | Restore the parameters of `bestEpoch_` when training ends. Requires `validationFraction` when `true`.                                                                                                                                             |

Adam uses β₁ `0.9`, β₂ `0.999`, and ε `1e-8`. To tune the learning rate, select
`solver: 'sgd'`.
