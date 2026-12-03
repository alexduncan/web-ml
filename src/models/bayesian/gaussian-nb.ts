import { compareClassificationLabels } from '../../metrics/labels';
import { array, type NDArrayCore } from 'numpy-ts/core';
import type { NumericTensor } from '../../types';
import type {
	ClassPrior,
	Classifier,
	ClassificationLabel,
	FitOptions,
	MatrixLike,
	VectorLike
} from '../../types';
import { extractLabels, to2DArray } from '../../core/array-inputs';
import {
	decisionThresholdState,
	restoreDecisionThreshold,
	thresholdedPrediction
} from '../../core/classification-threshold';
import { effectivePriorOption, resolveClassPrior } from './class-prior';
import {
	exponentiateLogPosteriors,
	featureTermWithLogPrior,
	isUnsupportedLogRow,
	logClassPriors,
	logPosteriorTensor,
	predictedClassIndex
} from './posterior';
import type { GaussianNBOptions } from './types';

/**
 * Gaussian Naive Bayes (GNB) classification.
 *
 * Implements the Gaussian Naive Bayes algorithm for classification, assuming
 * that continuous values associated with each class are distributed normally:
 *
 * $$ P(x_i \mid y) = \frac{1}{\sqrt{2\pi \sigma_y^2}} \exp\left(-\frac{(x_i - \mu_y)^2}{2\sigma_y^2}\right) $$
 *
 * Class prediction applies maximum a posteriori (MAP) estimation:
 * $$ \hat{y} = \arg\max_y \left[ \log P(y) + \sum_{i=1}^d \log P(x_i \mid y) \right] $$
 *
 * @example
 * ```ts
 * import { createTrainingClient } from 'web-ml';
 *
 * const X = [[1.0, 2.1], [1.2, 1.9], [5.2, 8.1], [5.8, 7.9]];
 * const y = ['indoor', 'indoor', 'outdoor', 'outdoor'];
 * const run = createTrainingClient().train({
 *   algorithm: 'gaussian-nb', options: { varSmoothing: 1e-9 }, classLabels: ['indoor', 'outdoor'],
 *   data: { sampleCount: 4, featureCount: 2, targetCount: 1, batches: (async function* () {
 *     yield { rowCount: 4, features: new Float64Array([1, 2.1, 1.2, 1.9, 5.2, 8.1, 5.8, 7.9]), targets: new Float64Array([0, 0, 1, 1]) };
 *   })() }
 * });
 * const { model: gnb } = await run.result;
 *
 * const prediction = gnb.predict([[1.1, 2.0]]);
 * console.log('Predicted class:', prediction[0]);
 * console.log('Accuracy:', gnb.score(X, y));
 * ```
 */
export class GaussianNB implements Classifier<GaussianNBOptions> {
	decisionThreshold?: number;
	decisionThresholdPositiveLabel?: ClassificationLabel;
	readonly classPrior: ClassPrior;
	readonly priors: ClassPrior;
	readonly varSmoothing: number;

	private classes: ClassificationLabel[] = [];
	private theta: number[][] = []; // mean of each feature per class [nClasses, nFeatures]
	private variance: number[][] = []; // variance of each feature per class [nClasses, nFeatures]
	private classPriors: number[] = [];
	private nFeatures = 0;

	/**
	 * Construct a GaussianNB instance.
	 *
	 * @param options - Configuration for class priors and variance smoothing.
	 * @throws {Error} If `varSmoothing` is negative.
	 */
	constructor(options: GaussianNBOptions = {}) {
		this.classPrior = options.classPrior ?? null;
		this.priors = options.priors ?? null;
		this.varSmoothing = options.varSmoothing ?? 1e-9;

		if (this.varSmoothing < 0) {
			throw new Error('varSmoothing must be non-negative.');
		}
	}

	/**
	 * Sorted unique class labels.
	 */
	get classes_(): readonly ClassificationLabel[] {
		return [...this.classes];
	}

	/**
	 * Mean of each feature per class with shape `[nClasses, nFeatures]`.
	 */
	get theta_(): NumericTensor | null {
		return this.theta.length > 0 ? array(this.theta) : null;
	}

	/**
	 * Variance of each feature per class with shape `[nClasses, nFeatures]`.
	 */
	get var_(): NumericTensor | null {
		return this.variance.length > 0 ? array(this.variance) : null;
	}

	/**
	 * Probability of each class.
	 */
	get classPrior_(): NumericTensor | null {
		return this.classPriors.length > 0 ? array(this.classPriors) : null;
	}

	/**
	 * Fit Gaussian Naive Bayes according to `X, y`.
	 *
	 * @param X - Training vectors with shape `[nSamples, nFeatures]`.
	 * @param y - Target values with length `nSamples`.
	 * @param options - Fit options including optional sample weights.
	 * @returns The fitted GaussianNB instance for chaining.
	 * @throws {Error} If inputs are empty or have fewer than 2 classes.
	 
	 * @internal
*/
	fitInternal(
		X: MatrixLike,
		y: readonly ClassificationLabel[] | VectorLike,
		options?: FitOptions
	): this {
		const xNd = to2DArray(X);
		const nSamples = xNd.shape[0];
		const nFeatures = xNd.shape[1];
		if (
			nSamples === undefined ||
			nFeatures === undefined ||
			nSamples === 0 ||
			nFeatures === 0
		) {
			throw new Error('X must be a non-empty 2D array.');
		}

		const rawLabels = extractLabels(y);
		if (rawLabels.length !== nSamples) {
			throw new Error('X and y must have the same number of samples.');
		}

		const classes = Array.from(new Set(rawLabels)).sort(compareClassificationLabels);

		if (classes.length < 2) {
			throw new Error('GaussianNB requires at least 2 distinct classes.');
		}
		const { name, value } = effectivePriorOption('gaussian-nb', this);
		const resolvedPrior = resolveClassPrior(value, name, classes, classes);
		this.nFeatures = nFeatures;
		this.classes = classes;

		// Calculate global feature max variance for smoothing
		let maxVar = 0;
		for (let j = 0; j < nFeatures; j++) {
			let sumVal = 0;
			for (let i = 0; i < nSamples; i++) sumVal += Number(xNd.get([i, j]));
			const meanVal = sumVal / nSamples;
			let varVal = 0;
			for (let i = 0; i < nSamples; i++) {
				const diff = Number(xNd.get([i, j])) - meanVal;
				varVal += diff * diff;
			}
			varVal /= nSamples;
			if (varVal > maxVar) maxVar = varVal;
		}
		const epsilon = this.varSmoothing * (maxVar > 0 ? maxVar : 1.0);
		const varianceFloor = Number.EPSILON * (maxVar > 0 ? maxVar : 1);

		this.theta = [];
		this.variance = [];
		this.classPriors = [];

		for (let c = 0; c < this.classes.length; c++) {
			const targetClass = this.classes[c]!;
			const classIndices: number[] = [];
			for (let i = 0; i < nSamples; i++) {
				if (rawLabels[i] === targetClass) classIndices.push(i);
			}

			const nClassSamples = classIndices.length;
			const prior = resolvedPrior?.[c] ?? nClassSamples / nSamples;
			this.classPriors.push(prior);

			const classTheta: number[] = [];
			const classVar: number[] = [];

			for (let j = 0; j < nFeatures; j++) {
				let sumVal = 0;
				for (const idx of classIndices) {
					sumVal += Number(xNd.get([idx, j]));
				}
				const meanVal = nClassSamples > 0 ? sumVal / nClassSamples : 0;
				classTheta.push(meanVal);

				let sumSq = 0;
				for (const idx of classIndices) {
					const diff = Number(xNd.get([idx, j])) - meanVal;
					sumSq += diff * diff;
				}
				const varVal = Math.max(
					(nClassSamples > 0 ? sumSq / nClassSamples : 0) + epsilon,
					varianceFloor
				);
				classVar.push(varVal);
			}

			this.theta.push(classTheta);
			this.variance.push(classVar);
		}

		return this;
	}

	/**
	 * Perform classification on an array of test vectors `X`.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns Array of predicted class labels.
	 * @throws {Error} If called before worker-backed training completes.
	 */
	predict(X: MatrixLike): ClassificationLabel[] {
		if (this.decisionThreshold !== undefined)
			return thresholdedPrediction(this, this.predictProba(X))!;
		const xNd = this.validatedInput(X);
		const logPrior = logClassPriors(this.classPriors);
		const predictions: ClassificationLabel[] = [];
		for (let i = 0; i < xNd.shape[0]!; i++) {
			const best = predictedClassIndex(this.computeLogPosteriors(xNd, i, logPrior), logPrior);
			predictions.push(this.classes[best]!);
		}
		return predictions;
	}

	/**
	 * Return probability estimates for each row in `classes_` order.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns Tensor with shape `[nSamples, nClasses]`.
	 * @throws {Error} If the model is not fitted or the input features are invalid.
	 * @example
	 * ```ts
	 * const model = GaussianNB.fromJSON({
	 *   classes: ['a', 'b'], nFeatures: 1, theta: [[0], [1]], variance: [[1], [1]], classPriors: [0.2, 0.8]
	 * });
	 * console.log(model.predictProba([[0]]).toString());
	 * ```
	 */
	predictProba(X: MatrixLike): NumericTensor {
		return exponentiateLogPosteriors(this.predictLogProba(X));
	}

	/**
	 * Return normalised log probabilities, using the class priors for unsupported rows.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns Tensor with shape `[nSamples, nClasses]` in `classes_` order.
	 * @throws {Error} If the model is not fitted or the input features are invalid.
	 * @example
	 * ```ts
	 * const model = GaussianNB.fromJSON({
	 *   classes: ['a', 'b'], nFeatures: 1, theta: [[0], [1]], variance: [[1], [1]], classPriors: [0.2, 0.8]
	 * });
	 * console.log(model.predictLogProba([[0]]).toString());
	 * ```
	 */
	predictLogProba(X: MatrixLike): NumericTensor {
		const xNd = this.validatedInput(X);
		const logPrior = logClassPriors(this.classPriors);
		return logPosteriorTensor(xNd.shape[0]!, logPrior, (row) =>
			this.computeLogPosteriors(xNd, row, logPrior)
		);
	}

	/**
	 * Identify rows with no class supported by the joint log-likelihood.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns Fresh row mask, with 1 for an unsupported row and 0 otherwise.
	 * @throws {Error} If the model is not fitted or the input features are invalid.
	 * @example
	 * ```ts
	 * const model = GaussianNB.fromJSON({
	 *   classes: ['a', 'b'], nFeatures: 1, theta: [[0], [1]], variance: [[1], [1]], classPriors: [0.2, 0.8]
	 * });
	 * console.log(model.unsupportedRows([[0]]).toString());
	 * ```
	 */
	unsupportedRows(X: MatrixLike): Uint8Array {
		const xNd = this.validatedInput(X);
		const logPrior = logClassPriors(this.classPriors);
		return Uint8Array.from({ length: xNd.shape[0]! }, (_, row) =>
			Number(isUnsupportedLogRow(this.computeLogPosteriors(xNd, row, logPrior)))
		);
	}

	/**
	 * Mean classification accuracy on test features and labels.
	 *
	 * @param X - Test samples.
	 * @param y - True labels.
	 * @returns Mean accuracy score.
	 */
	score(X: MatrixLike, y: readonly ClassificationLabel[] | VectorLike): number {
		const predictions = this.predict(X);
		const trueLabels = extractLabels(y);

		if (predictions.length !== trueLabels.length || trueLabels.length === 0) {
			throw new Error('X and y must have the same non-zero number of samples.');
		}

		let correct = 0;
		for (let i = 0; i < predictions.length; i++) {
			if (predictions[i] === trueLabels[i]) correct++;
		}
		return correct / trueLabels.length;
	}

	/**
	 * Return hyperparameters for this estimator.
	 */
	getParams(): Record<string, unknown> {
		return {
			classPrior: this.classPrior,
			priors: this.priors,
			varSmoothing: this.varSmoothing
		};
	}

	/**
	 * Export the fitted model state and hyperparameters to JSON.
	 */
	toJSON(): Record<string, unknown> {
		return {
			params: this.getParams(),
			classes: this.classes,
			theta: this.theta,
			variance: this.variance,
			classPriors: this.classPriors,
			nFeatures: this.nFeatures,
			...decisionThresholdState(this)
		};
	}

	/**
	 * Reconstruct a GaussianNB instance from JSON.
	 */
	static fromJSON(state: Record<string, unknown>): GaussianNB {
		const params = (state.params ?? {}) as GaussianNBOptions;
		const model = new GaussianNB(params);
		if (Array.isArray(state.classes)) {
			model.classes = state.classes as ClassificationLabel[];
		}
		if (Array.isArray(state.theta)) {
			model.theta = state.theta as number[][];
		}
		if (Array.isArray(state.variance)) {
			model.variance = state.variance as number[][];
		}
		if (Array.isArray(state.classPriors)) {
			model.classPriors = state.classPriors as number[];
		}
		model.nFeatures = (state.nFeatures as number) ?? 0;
		restoreDecisionThreshold(model, state);
		return model;
	}

	/**
	 * Return the unnormalised joint log-likelihood of each class for each row.
	 *
	 * For class `c` the value is
	 * `log(classPrior_[c]) + sum_j(-0.5 * log(2 * pi * var_cj) - (x_j - theta_cj)^2 / (2 * var_cj))`.
	 *
	 * A zero prior gives a joint log-likelihood of `-Infinity`.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns Tensor with shape `[nSamples, nClasses]` in `classes_` order.
	 * @throws {Error} If the model is not fitted or `X` has the wrong number of columns.
	 * @example
	 * ```ts
	 * const jll = gnb.predictJointLogProba([[1.1, 2.0]]);
	 * console.log(jll.shape); // [1, nClasses]
	 * ```
	 */
	predictJointLogProba(X: MatrixLike): NumericTensor {
		const xNd = this.validatedInput(X);
		const nSamples = xNd.shape[0]!;
		const logPrior = logClassPriors(this.classPriors);
		const rows: number[][] = [];
		for (let i = 0; i < nSamples; i++) rows.push(this.computeLogPosteriors(xNd, i, logPrior));
		return array(rows);
	}

	/**
	 * Return the additive terms of the joint log-likelihood.
	 *
	 * Layout: `out[(row * nClasses + c) * (nFeatures + 1)]` is the base term and
	 * `out[(row * nClasses + c) * (nFeatures + 1) + 1 + j]` the term for column `j`.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns Freshly allocated terms array.
	 * @throws {Error} If the model is not fitted or `X` has the wrong number of columns.
	 * @throws {RangeError} If the layout exceeds `2 ** 31 - 1` elements.
	 * @example
	 * ```ts
	 * const terms = gnb.additiveScoreTerms([[1.1, 2.0]]);
	 * ```
	 * @internal
	 */
	additiveScoreTerms(X: MatrixLike): Float64Array {
		const xNd = this.validatedInput(X);
		const nSamples = xNd.shape[0]!;
		const nClasses = this.classes.length;
		const width = this.nFeatures + 1;
		const size = nSamples * nClasses * width;
		if (!Number.isSafeInteger(size) || size > 2 ** 31 - 1) {
			throw new RangeError(
				'Feature contribution layout of rows x classes x (features + 1) exceeds 2147483647 elements.'
			);
		}
		const out = new Float64Array(size);
		const logPrior = logClassPriors(this.classPriors);
		for (let i = 0; i < nSamples; i++) {
			for (let c = 0; c < nClasses; c++) {
				const offset = (i * nClasses + c) * width;
				out[offset] = logPrior[c]!;
				for (let j = 0; j < this.nFeatures; j++) {
					out[offset + 1 + j] = this.featureTerm(
						c,
						j,
						Number(xNd.get([i, j])),
						logPrior[c]!
					);
				}
			}
		}
		return out;
	}

	private validatedInput(X: MatrixLike): NDArrayCore {
		if (this.theta.length === 0) {
			throw new Error(
				'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
			);
		}
		const xNd = to2DArray(X);
		if (xNd.shape[1] !== this.nFeatures) {
			throw new Error(
				`X has ${xNd.shape[1]} features, but GaussianNB is expecting ${this.nFeatures} features.`
			);
		}
		return xNd;
	}

	private featureTerm(c: number, j: number, x: number, logPrior: number): number {
		const mu = this.theta[c]![j]!;
		const v = this.variance[c]![j]!;
		// -0.5 * log(2 * pi * v) - (x - mu)^2 / (2 * v)
		const term = -0.5 * Math.log(2 * Math.PI * v) - ((x - mu) * (x - mu)) / (2 * v);
		return featureTermWithLogPrior(term, logPrior);
	}

	private computeLogPosteriors(
		X: NDArrayCore,
		sampleIdx: number,
		logPrior: Float64Array
	): number[] {
		const logPosteriors: number[] = [];
		for (let c = 0; c < this.classes.length; c++) {
			let logProb = logPrior[c]!;
			for (let j = 0; j < this.nFeatures; j++) {
				logProb += this.featureTerm(c, j, Number(X.get([sampleIdx, j])), logPrior[c]!);
			}
			logPosteriors.push(logProb);
		}
		return logPosteriors;
	}
}
