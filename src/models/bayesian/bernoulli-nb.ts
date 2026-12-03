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
	decodeLogProbabilityRow,
	exponentiateLogPosteriors,
	featureTermWithLogPrior,
	isUnsupportedLogRow,
	logPosteriorTensor,
	predictedClassIndex
} from './posterior';
import type { BernoulliNBOptions } from './types';

/**
 * Bernoulli Naive Bayes (BNB) classifier for multivariate Bernoulli models.
 *
 * Like MultinomialNB, this classifier is suitable for discrete data. The
 * difference is that while MultinomialNB works with occurrence counts,
 * BernoulliNB is designed for binary/boolean features.
 *
 * Decision rule:
 * $$ P(x_i \mid y) = P(i \mid y) x_i + (1 - P(i \mid y))(1 - x_i) $$
 *
 * Log-likelihood:
 * $$ \log P(X \mid y) = \sum_{i=1}^n \left[ x_i \log P(i \mid y) + (1 - x_i) \log (1 - P(i \mid y)) \right] $$
 *
 * @example
 * ```ts
 * import { createTrainingClient } from 'web-ml';
 *
 * const X = [[1, 0, 1], [1, 1, 0], [0, 1, 1], [0, 0, 1]];
 * const y = ['ham', 'ham', 'spam', 'spam'];
 * const run = createTrainingClient().train({
 *   algorithm: 'bernoulli-nb', options: { alpha: 1.0, binarize: 0.0 }, classLabels: ['ham', 'spam'],
 *   data: { sampleCount: 4, featureCount: 3, targetCount: 1, batches: (async function* () {
 *     yield { rowCount: 4, features: new Float64Array([1, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1]), targets: new Float64Array([0, 0, 1, 1]) };
 *   })() }
 * });
 * const { model: bnb } = await run.result;
 *
 * const pred = bnb.predict([[1, 0, 0]]);
 * console.log('Predicted label:', pred[0]);
 * console.log('Accuracy:', bnb.score(X, y));
 * ```
 */
export class BernoulliNB implements Classifier<BernoulliNBOptions> {
	decisionThreshold?: number;
	decisionThresholdPositiveLabel?: ClassificationLabel;
	readonly alpha: number;
	readonly forceAlpha: boolean;
	readonly binarize: number | null;
	readonly fitPrior: boolean;
	readonly classPrior: ClassPrior;

	private classes: ClassificationLabel[] = [];
	private featureCounts: number[][] = [];
	private featureLogProb: number[][] = [];
	private negFeatureLogProb: number[][] = [];
	private classLogPrior: number[] = [];
	private classCounts: number[] = [];
	private nFeatures = 0;

	/**
	 * Construct a BernoulliNB instance.
	 *
	 * @param options - Smoothing, binarize threshold, and prior settings.
	 * @throws {Error} If `alpha` is negative.
	 */
	constructor(options: BernoulliNBOptions = {}) {
		this.alpha = options.alpha ?? 1.0;
		this.forceAlpha = options.forceAlpha ?? true;
		this.binarize = options.binarize ?? 0.0;
		this.fitPrior = options.fitPrior ?? true;
		this.classPrior = options.classPrior ?? null;

		if (this.alpha < 0) {
			throw new Error('alpha must be non-negative.');
		}
	}

	/**
	 * Sorted unique class labels.
	 */
	get classes_(): readonly ClassificationLabel[] {
		return [...this.classes];
	}

	/**
	 * Number of samples encountered for each class during fitting.
	 */
	get classCount_(): NumericTensor | null {
		return this.classCounts.length > 0 ? array(this.classCounts) : null;
	}

	/**
	 * Number of times each binary feature was present for each class.
	 */
	get featureCount_(): NumericTensor | null {
		return this.featureCounts.length > 0 ? array(this.featureCounts) : null;
	}

	/**
	 * Log prior of each class with shape `[nClasses]` in `classes_` order.
	 *
	 * Each entry is the `log(prior)` term that prediction adds, where `prior`
	 * follows `classPrior`, otherwise `fitPrior` (empirical) or the uniform `1 / nClasses`.
	 * A zero prior has log prior `-Infinity`.
	 * Mutating the returned tensor does not change the model.
	 *
	 * @returns A fresh `[nClasses]` tensor, or `null` before the model is fitted.
	 * @throws Never; an unfitted model returns `null`.
	 * @example
	 * ```ts
	 * const priors = model.classLogPrior_; // NumericTensor with shape [nClasses]
	 * ```
	 */
	get classLogPrior_(): NumericTensor | null {
		return this.classLogPrior.length > 0 ? array(this.classLogPrior) : null;
	}

	/**
	 * Log probability that each binarised feature is present given a class, with shape
	 * `[nClasses, nFeatures]`: `log((N_cj + alpha) / (N_c + 2 * alpha))`.
	 * Mutating the returned tensor does not change the model.
	 *
	 * @returns A fresh `[nClasses, nFeatures]` tensor, or `null` before the model is fitted.
	 * @throws Never; an unfitted model returns `null`.
	 * @example
	 * ```ts
	 * const presence = model.featureLogProb_; // NumericTensor with shape [nClasses, nFeatures]
	 * ```
	 */
	get featureLogProb_(): NumericTensor | null {
		return this.featureLogProb.length > 0 ? array(this.featureLogProb) : null;
	}

	/**
	 * Fit Bernoulli Naive Bayes classifier according to `X, y`.
	 *
	 * @param X - Training vectors with shape `[nSamples, nFeatures]`.
	 * @param y - Target class labels with length `nSamples`.
	 * @param options - Fit options.
	 * @returns The fitted BernoulliNB instance.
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
			throw new Error('BernoulliNB requires at least 2 distinct classes.');
		}
		const { name, value } = effectivePriorOption('bernoulli-nb', this);
		const resolvedPrior = resolveClassPrior(value, name, classes, classes);
		this.nFeatures = nFeatures;
		this.classes = classes;

		const effectiveAlpha = Math.max(this.alpha, this.forceAlpha ? 0 : 1e-10);

		this.featureCounts = [];
		this.featureLogProb = [];
		this.negFeatureLogProb = [];
		this.classCounts = [];
		this.classLogPrior = [];

		for (let c = 0; c < this.classes.length; c++) {
			const targetClass = this.classes[c]!;
			const classIndices: number[] = [];
			for (let i = 0; i < nSamples; i++) {
				if (rawLabels[i] === targetClass) classIndices.push(i);
			}

			const nClassSamples = classIndices.length;
			this.classCounts.push(nClassSamples);

			const prior =
				resolvedPrior?.[c] ??
				(this.fitPrior ? nClassSamples / nSamples : 1 / this.classes.length);
			this.classLogPrior.push(Math.log(prior));

			const countsForClass: number[] = new Array(nFeatures).fill(0);
			for (const idx of classIndices) {
				for (let j = 0; j < nFeatures; j++) {
					const val = Number(xNd.get([idx, j]));
					const isOne = this.binarize !== null ? val > this.binarize : val > 0;
					if (isOne) {
						countsForClass[j] = (countsForClass[j] ?? 0) + 1;
					}
				}
			}

			this.featureCounts.push(countsForClass);

			// Smoothed probabilities with binary trials: (N_yi + alpha) / (N_y + 2 * alpha)
			const smoothedDenominator = nClassSamples + 2 * effectiveAlpha;
			const logProbs: number[] = [];
			const negLogProbs: number[] = [];

			for (let j = 0; j < nFeatures; j++) {
				const prob = (countsForClass[j]! + effectiveAlpha) / smoothedDenominator;
				logProbs.push(Math.log(prob));
				negLogProbs.push(Math.log(1 - prob));
			}

			this.featureLogProb.push(logProbs);
			this.negFeatureLogProb.push(negLogProbs);
		}

		return this;
	}

	/**
	 * Perform classification on an array of test vectors `X`.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns Array of predicted class labels.
	 */
	predict(X: MatrixLike): ClassificationLabel[] {
		if (this.decisionThreshold !== undefined)
			return thresholdedPrediction(this, this.predictProba(X))!;
		const xNd = this.validatedInput(X);
		const logPrior = this.classLogPrior;
		const predictions: ClassificationLabel[] = [];
		for (let i = 0; i < xNd.shape[0]!; i++) {
			const best = predictedClassIndex(this.computeLogPosteriors(xNd, i), logPrior);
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
	 * const model = BernoulliNB.fromJSON({
	 *   classes: ['a', 'b'], nFeatures: 1, featureLogProb: [[-Infinity], [0]], negFeatureLogProb: [[0], [-Infinity]],
	 *   classLogPrior: [Math.log(0.2), Math.log(0.8)]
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
	 * const model = BernoulliNB.fromJSON({
	 *   classes: ['a', 'b'], nFeatures: 1, featureLogProb: [[-Infinity], [0]], negFeatureLogProb: [[0], [-Infinity]],
	 *   classLogPrior: [Math.log(0.2), Math.log(0.8)]
	 * });
	 * console.log(model.predictLogProba([[0]]).toString());
	 * ```
	 */
	predictLogProba(X: MatrixLike): NumericTensor {
		const xNd = this.validatedInput(X);
		const logPrior = this.classLogPrior;
		return logPosteriorTensor(xNd.shape[0]!, logPrior, (row) =>
			this.computeLogPosteriors(xNd, row)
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
	 * const model = BernoulliNB.fromJSON({
	 *   classes: ['a', 'b'], nFeatures: 1, featureLogProb: [[-Infinity], [0]], negFeatureLogProb: [[0], [-Infinity]],
	 *   classLogPrior: [Math.log(0.2), Math.log(0.8)]
	 * });
	 * console.log(model.unsupportedRows([[0]]).toString());
	 * ```
	 */
	unsupportedRows(X: MatrixLike): Uint8Array {
		const xNd = this.validatedInput(X);
		return Uint8Array.from({ length: xNd.shape[0]! }, (_, row) =>
			Number(isUnsupportedLogRow(this.computeLogPosteriors(xNd, row)))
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
	 * Return estimator hyperparameters.
	 */
	getParams(): Record<string, unknown> {
		return {
			alpha: this.alpha,
			forceAlpha: this.forceAlpha,
			binarize: this.binarize,
			fitPrior: this.fitPrior,
			classPrior: this.classPrior
		};
	}

	/**
	 * Export the fitted model state to JSON.
	 */
	toJSON(): Record<string, unknown> {
		return {
			params: this.getParams(),
			classes: this.classes,
			featureCounts: this.featureCounts,
			featureLogProb: this.featureLogProb,
			negFeatureLogProb: this.negFeatureLogProb,
			classLogPrior: this.classLogPrior,
			classCounts: this.classCounts,
			nFeatures: this.nFeatures,
			...decisionThresholdState(this)
		};
	}

	/**
	 * Reconstruct a BernoulliNB instance from JSON.
	 */
	static fromJSON(state: Record<string, unknown>): BernoulliNB {
		const params = (state.params ?? {}) as BernoulliNBOptions;
		const model = new BernoulliNB(params);
		if (Array.isArray(state.classes)) {
			model.classes = state.classes as ClassificationLabel[];
		}
		if (Array.isArray(state.featureCounts)) {
			model.featureCounts = state.featureCounts as number[][];
		}
		if (Array.isArray(state.featureLogProb)) {
			model.featureLogProb = Array.from(state.featureLogProb as readonly unknown[], (row) =>
				decodeLogProbabilityRow(row, 'BernoulliNB', 'featureLogProb')
			);
		}
		if (Array.isArray(state.negFeatureLogProb)) {
			model.negFeatureLogProb = Array.from(
				state.negFeatureLogProb as readonly unknown[],
				(row) => decodeLogProbabilityRow(row, 'BernoulliNB', 'negFeatureLogProb')
			);
		}
		if (Array.isArray(state.classLogPrior)) {
			model.classLogPrior = decodeLogProbabilityRow(
				state.classLogPrior,
				'BernoulliNB',
				'classLogPrior'
			);
		}
		if (Array.isArray(state.classCounts)) {
			model.classCounts = state.classCounts as number[];
		}
		model.nFeatures = (state.nFeatures as number) ?? 0;
		restoreDecisionThreshold(model, state);
		return model;
	}

	/**
	 * Return the unnormalised joint log-likelihood of each class for each row.
	 * A zero prior gives a joint log-likelihood of `-Infinity`.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns Tensor with shape `[nSamples, nClasses]` in `classes_` order.
	 * @throws {Error} If the model is not fitted or `X` has the wrong number of columns.
	 * @example
	 * ```ts
	 * const jll = model.predictJointLogProba([[1, 0, 2]]);
	 * console.log(jll.shape); // [1, nClasses]
	 * ```
	 */
	predictJointLogProba(X: MatrixLike): NumericTensor {
		const xNd = this.validatedInput(X);
		const nSamples = xNd.shape[0]!;
		const rows: number[][] = [];
		for (let i = 0; i < nSamples; i++) rows.push(this.computeLogPosteriors(xNd, i));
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
	 * const terms = model.additiveScoreTerms([[1, 0, 2]]);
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
		for (let i = 0; i < nSamples; i++) {
			for (let c = 0; c < nClasses; c++) {
				const offset = (i * nClasses + c) * width;
				out[offset] = this.classLogPrior[c]!;
				for (let j = 0; j < this.nFeatures; j++) {
					out[offset + 1 + j] = this.featureTerm(c, j, Number(xNd.get([i, j])));
				}
			}
		}
		return out;
	}

	private validatedInput(X: MatrixLike): NDArrayCore {
		if (this.featureLogProb.length === 0) {
			throw new Error(
				'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
			);
		}
		const xNd = to2DArray(X);
		if (xNd.shape[1] !== this.nFeatures) {
			throw new Error(
				`X has ${xNd.shape[1]} features, but BernoulliNB is expecting ${this.nFeatures} features.`
			);
		}
		return xNd;
	}

	private featureTerm(c: number, j: number, x: number): number {
		const isOne = this.binarize !== null ? x > this.binarize : x > 0;
		const term = isOne ? this.featureLogProb[c]![j]! : this.negFeatureLogProb[c]![j]!;
		return featureTermWithLogPrior(term, this.classLogPrior[c]!);
	}

	private computeLogPosteriors(X: NDArrayCore, sampleIdx: number): number[] {
		const logPosteriors: number[] = [];
		for (let c = 0; c < this.classes.length; c++) {
			let logProb = this.classLogPrior[c]!;
			for (let j = 0; j < this.nFeatures; j++) {
				logProb += this.featureTerm(c, j, Number(X.get([sampleIdx, j])));
			}
			logPosteriors.push(logProb);
		}
		return logPosteriors;
	}
}
