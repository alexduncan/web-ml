import { accuracyScore, logLoss, type ClassificationLabel } from '../../metrics';
import type { Classifier, FitOptions, MatrixLike, VectorLike } from '../../types';
import {
	BaseMultilayerPerceptron,
	type BaseMultilayerPerceptronOptions,
	type Matrix
} from './_base';
import { array } from 'numpy-ts/core';
import {
	add,
	argmax,
	clip,
	concatenate,
	divide,
	log,
	multiply,
	negative,
	subtract,
	sum,
	type NDArrayCore
} from 'numpy-ts/core';
import { extractLabels, to2DArray } from '../../core/array-inputs';
import { splitMlpValidationRows } from './validation-split';
import {
	decisionThresholdState,
	restoreDecisionThreshold,
	thresholdedPrediction
} from '../../core/classification-threshold';

/**
 * Configuration options for the MLP Classifier.
 */
export interface MLPClassifierOptions extends BaseMultilayerPerceptronOptions {}

/**
 * Multi-layer Perceptron Classifier (MLP).
 *
 * This model optimizes the log-loss function using gradient descent.
 * $$ L_{\log}(Y, P) = - \log \operatorname{Pr}(Y|P) $$
 *
 * Binary classification uses a single sigmoid output, while multiclass classification uses softmax:
 * $$ \sigma(z) = \frac{1}{1 + e^{-z}} $$
 * $$ \text{Softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=1}^K e^{z_j}} $$
 *
 * @example
 * ```ts
 * import { createTrainingClient } from 'web-ml';
 *
 * const X = [[0, 0], [1, 1]];
 * const run = createTrainingClient().train({
 *   algorithm: 'mlp-classifier', options: { hiddenLayerSizes: [5, 2], maxIter: 1000 },
 *   classLabels: ['class-0', 'class-1'],
 *   data: { sampleCount: 2, featureCount: 2, targetCount: 1, batches: (async function* () {
 *     yield { rowCount: 2, features: new Float64Array([0, 0, 1, 1]), targets: new Float64Array([0, 1]) };
 *   })() }
 * });
 * const { model } = await run.result;
 * const predictions = model.predict([[2, 2], [-1, -2]]);
 * console.log('Accuracy:', model.score(X, y));
 * ```
 */
export class MLPClassifier
	extends BaseMultilayerPerceptron
	implements Classifier<MLPClassifierOptions>
{
	protected get outputActivation(): 'logistic' | 'softmax' {
		const outputCount = this.coefs_[this.coefs_.length - 1]?.shape[1];
		return this.classes_.length === 2 && (outputCount === undefined || outputCount === 1)
			? 'logistic'
			: 'softmax';
	}

	classes_: ClassificationLabel[] = [];
	decisionThreshold?: number;
	decisionThresholdPositiveLabel?: ClassificationLabel;

	/**
	 * Initialize an MLPClassifier.
	 *
	 * @param options - Topology, activation, optimizer, and training settings.
	 */
	constructor(options: MLPClassifierOptions = {}) {
		super(options);
	}

	/**
	 * Fit the model to data matrix X and targets y.
	 *
	 * @param X - The input data matrix with shape `[nSamples, nFeatures]`.
	 * @param y - The target values (class labels) with length `nSamples`.
	 * @param options - Fit options including sample weights and abort signal.
	 * @returns The fitted model instance.
	 * @throws {Error} If `y` contains fewer than two distinct classes.
	 
	 * @internal
*/
	fitInternal(
		X: MatrixLike,
		y: readonly ClassificationLabel[] | VectorLike,
		options?: FitOptions
	): this {
		const rawLabels = extractLabels(y);
		if (rawLabels.length === 0) {
			throw new Error('y must contain at least one class label.');
		}

		this.classes_ = sortedUniqueLabels(rawLabels);
		if (this.classes_.length < 2) {
			throw new Error('MLPClassifier requires at least two distinct classes.');
		}

		const xMatrix = to2DArray(X);
		if (this.validationFraction === null)
			return this.fitMatrix(xMatrix, this.encodeLabels(rawLabels));
		const classIndex = new Map(this.classes_.map((label, index) => [label, index]));
		const split = splitMlpValidationRows({
			task: 'classification',
			rowCount: rawLabels.length,
			targetCodes: Float64Array.from(rawLabels, (label) => classIndex.get(label)!),
			validationFraction: this.validationFraction,
			randomState: this.randomState
		});
		const rows = xMatrix.toArray() as number[][];
		const pick = (indices: Uint32Array) => ({
			X: this.gatherRows(rows, indices),
			labels: Array.from(indices, (index) => rawLabels[index]!)
		});
		const training = pick(split.trainIndices);
		const held = pick(split.validationIndices);
		return this.fitMatrix(training.X, this.encodeLabels(training.labels), {
			X: held.X,
			y: this.encodeLabels(held.labels)
		});
	}

	/**
	 * Probability estimates for query samples in `X`.
	 *
	 * @param X - The input data matrix with shape `[nSamples, nFeatures]`.
	 * @returns The probability of the sample for each class in the model with shape `[nSamples, nClasses]`.
	 */
	predictProba(X: MatrixLike): Matrix {
		const output = this.predictMatrix(to2DArray(X));
		if (this.classes_.length !== 2 || output.shape[1] !== 1) return output;
		return concatenate(
			[
				add(negative(output as NDArrayCore) as NDArrayCore, 1) as NDArrayCore,
				output as NDArrayCore
			],
			1
		) as NDArrayCore;
	}

	/**
	 * Predict class labels using the multi-layer perceptron classifier.
	 *
	 * @param X - The input data matrix.
	 * @returns The predicted class labels matching training label types.
	 */
	public predict(X: MatrixLike): ClassificationLabel[] {
		const probabilities = this.predictProba(X);
		if (this.decisionThreshold !== undefined)
			return thresholdedPrediction(this, probabilities)!;
		const classIndices = argmax(probabilities as NDArrayCore, 1) as NDArrayCore;
		const predictions: ClassificationLabel[] = [];

		for (let i = 0; i < classIndices.size; i++) {
			const classIndex = Number(classIndices.iget(i));
			const predictedClass = this.classes_[classIndex];
			if (predictedClass === undefined) {
				throw new Error('Predicted an unknown class index.');
			}
			predictions.push(predictedClass);
		}

		return predictions;
	}

	/**
	 * Return the mean accuracy on the given test data and labels.
	 *
	 * @param X - The test data matrix.
	 * @param y - The true labels for X.
	 * @returns Mean accuracy of `this.predict(X)` wrt. `y`.
	 */
	score(X: MatrixLike, y: readonly ClassificationLabel[] | VectorLike): number {
		const predictions = this.predict(X);
		const trueLabels = extractLabels(y);
		return accuracyScore(trueLabels, predictions);
	}

	/**
	 * Reconstruct an MLPClassifier from serialized state.
	 *
	 * @param state - Serialized JSON state produced by `toJSON()`.
	 * @returns Rehydrated MLPClassifier instance.
	 */
	static fromJSON(state: Record<string, unknown>): MLPClassifier {
		const params = (state.params ?? {}) as MLPClassifierOptions;
		const model = new MLPClassifier(params);
		if (Array.isArray(state.classes)) {
			model.classes_ = state.classes as ClassificationLabel[];
		}
		if (Array.isArray(state.coefs)) {
			model.coefs_ = (state.coefs as number[][][]).map((c) => array(c));
		}
		if (Array.isArray(state.intercepts)) {
			model.intercepts_ = (state.intercepts as number[][][]).map((i) => array(i));
		}
		if (Array.isArray(state.lossCurve)) {
			model.lossCurve_ = state.lossCurve as number[];
		}
		if (Array.isArray(state.validationLossCurve)) {
			model.validationLossCurve_ = state.validationLossCurve as number[];
		}
		if (typeof state.nIter === 'number') {
			model.nIter_ = state.nIter;
		}
		model.stopReason_ =
			state.stopReason === 'max-iter' ||
			state.stopReason === 'tol' ||
			state.stopReason === 'early-stopping'
				? state.stopReason
				: null;
		restoreDecisionThreshold(model, state);
		return model;
	}

	/**
	 * Export model state and hyperparameters to JSON.
	 */
	override toJSON(): Record<string, unknown> {
		return {
			...super.toJSON(),
			classes: this.classes_,
			...decisionThresholdState(this)
		};
	}

	/**
	 * The cross-entropy loss function.
	 *
	 * @param yTrue - Binary indicators or one-hot encoded labels.
	 * @param yPred - The predicted sigmoid or softmax probabilities from the model.
	 * @returns The cross-entropy loss.
	 */
	protected loss(yTrue: Matrix, yPred: Matrix): number {
		if (yTrue.shape[1] === 1 && yPred.shape[1] === 1) {
			const negativeTarget = add(
				negative(yTrue as NDArrayCore) as NDArrayCore,
				1
			) as NDArrayCore;
			const positiveLoss = multiply(
				yTrue as NDArrayCore,
				log(clip(yPred as NDArrayCore, 1e-15, 1 - 1e-15) as NDArrayCore) as NDArrayCore
			) as NDArrayCore;
			const negativeLoss = multiply(
				negativeTarget,
				log(
					clip(
						add(negative(yPred as NDArrayCore) as NDArrayCore, 1) as NDArrayCore,
						1e-15,
						1 - 1e-15
					) as NDArrayCore
				) as NDArrayCore
			) as NDArrayCore;
			const totalLoss = sum(add(positiveLoss, negativeLoss) as NDArrayCore);
			const lossValue =
				typeof totalLoss === 'number'
					? totalLoss
					: Number((totalLoss as NDArrayCore).iget(0));
			return -lossValue / yTrue.shape[0]!;
		}
		return logLoss(yTrue, yPred);
	}

	/**
	 * Compute the error delta for the output layer.
	 *
	 * For softmax with cross-entropy, the gradient simplifies to:
	 * $$ \delta = \hat{y} - y $$
	 *
	 * @param yTrue - Binary indicators or one-hot encoded targets.
	 * @param yPred - Predicted probabilities from sigmoid or softmax.
	 * @returns The gradient matrix for the output layer.
	 */
	protected outputDelta(yTrue: Matrix, yPred: Matrix): Matrix {
		return divide(
			subtract(yPred as NDArrayCore, yTrue as NDArrayCore) as NDArrayCore,
			yTrue.shape[0] ?? 1
		) as Matrix;
	}

	/**
	 * One-hot encode the given array of labels.
	 *
	 * @param y - The array of labels to encode.
	 * @returns The encoded array of labels.
	 */
	private encodeLabels(y: readonly ClassificationLabel[]): Matrix {
		const classToIndex = new Map<ClassificationLabel, number>(
			this.classes_.map((label, index) => [label, index])
		);

		if (this.classes_.length === 2) {
			return array(
				y.map((label) => {
					const index = classToIndex.get(label);
					if (index === undefined) {
						throw new Error(`Unknown class label: ${String(label)}.`);
					}
					return [index];
				})
			);
		}

		return array(
			y.map((label) => {
				const index = classToIndex.get(label);
				if (index === undefined) {
					throw new Error(`Unknown class label: ${String(label)}.`);
				}
				const row = Array(this.classes_.length).fill(0);
				row[index] = 1;
				return row;
			})
		);
	}
}

/**
 * Sort the unique labels.
 *
 * @param labels - The array of labels to sort.
 * @returns The sorted array of unique labels.
 */
function sortedUniqueLabels(labels: readonly ClassificationLabel[]): ClassificationLabel[] {
	const unique = [...new Set(labels)];
	const allNumeric = unique.every((label) => typeof label === 'number');

	return unique.sort((a, b) => {
		if (allNumeric) {
			return Number(a) - Number(b);
		}

		return String(a).localeCompare(String(b));
	});
}
