import {
	add,
	array,
	clip,
	Complex,
	exp,
	log,
	matmul,
	matvec,
	mean,
	multiply,
	type NDArrayCore,
	negative,
	reciprocal,
	subtract,
	sum,
	transpose,
	zeros
} from 'numpy-ts/core';
import type {
	Classifier,
	ClassificationLabel,
	ClassWeight,
	FitOptions,
	MatrixLike,
	NumericTensor,
	VectorLike
} from '../../types';
import { extractLabels, to2DArray } from '../../core/array-inputs';
import {
	decisionThresholdState,
	restoreDecisionThreshold,
	thresholdedPrediction
} from '../../core/classification-threshold';
import { predictLogisticRegressionWasm } from './logistic-regression-wasm';

/**
 * Multi-class strategy for single-label logistic regression.
 *
 * `'ovr'` fits one sigmoid head per class. `'multinomial'` fits one softmax over all classes
 * with a cross-entropy objective. With two classes both values fit the binary model.
 * `'multinomial'` cannot be combined with `multiLabel: true`.
 */
export type LogisticRegressionMultiClass = 'ovr' | 'multinomial';

/** Regularization penalty norm for logistic regression. */
export type LogisticRegressionPenalty = 'l1' | 'l2' | 'elasticnet' | 'none';

/** Optimization solver for logistic regression. */
export type LogisticRegressionSolver = 'sgd' | 'adam' | 'lbfgs' | 'coordinate_descent';

/**
 * Configuration options for the Logistic Regression model.
 */
export interface LogisticRegressionOptions {
	/**
	 * `'ovr'` fits one sigmoid head per class; `'multinomial'` fits one softmax over all classes
	 * (cross-entropy objective). With two classes both fit the binary model. `'multinomial'`
	 * cannot be combined with `multiLabel: true`. Default: `'ovr'`.
	 */
	multiClass?: LogisticRegressionMultiClass;
	/** Regularization penalty. Default: `'none'`. */
	penalty?: LogisticRegressionPenalty;
	/** Inverse regularization strength $C = 1 / \lambda$. Must be positive. Default: `1.0`. */
	C?: number;
	/** L1 fraction for the elastic-net penalty. Default: `0.5`. */
	l1Ratio?: number;
	/** Class balancing weights. In multi-label mode, weights apply to positive labels. Default: `null`. */
	classWeight?: ClassWeight;
	/** Fit independent binary outputs against indicator-matrix targets. Default: `false`. */
	multiLabel?: boolean;
	/** Solver. Adam is the default; L-BFGS accepts only none/L2 penalties. */
	solver?: LogisticRegressionSolver;
	/** Whether to learn an intercept bias term. Default: `true`. */
	fitIntercept?: boolean;
	/** SGD step size (default `0.01`); Adam uses fixed `0.001`, and L-BFGS/coordinate descent reject this option. */
	learningRate?: number;
	/** Maximum number of training iterations. Default: `1000`. */
	maxIter?: number;
	/** Alias for `maxIter`. Default: `1000`. */
	nIterations?: number;
	/** Solver-specific convergence tolerance. Default: `1e-6` for SGD/Adam and `1e-4` for L-BFGS/coordinate descent; zero disables early stopping. */
	tol?: number;
	/** The probability boundary [0.0, 1.0] for classifying a positive label. Default: `0.5`. */
	threshold?: number;
}

/**
 * Represents a single iteration of training progress, recording the loss.
 */
export type TrainingHistoryItem = {
	/** The training iteration number (e.g., 0, 1, 2, ...). */
	iteration: number;
	/** The calculated loss value for this iteration. Lower values indicate better model fit. */
	loss: number;
};

/**
 * Logistic Regression (LogReg) classifier.
 *
 * This model optimizes binary cross-entropy with optional coefficient regularization:
 * $$ J = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log(\hat{p}_i) + (1 - y_i) \log(1 - \hat{p}_i) \right] + \frac{1}{C}\left(l1Ratio\|w\|_1 + \frac{1-l1Ratio}{2}\|w\|_2^2\right) $$
 *
 * Predictions are converted from linear scores into probabilities using the sigmoid function:
 * $$ \sigma(z) = \frac{1}{1 + e^{-z}} $$
 *
 * Multi-output predictions use independent sigmoid probabilities. L1, L2, and elastic-net penalties
 * regularize coefficients while leaving the intercept unpenalized.
 *
 * @example
 * ```ts
 * import { createTrainingClient } from 'web-ml';
 *
 * const X = [[0, 0], [2, 1], [2, 0], [0, 1]];
 * const run = createTrainingClient().train({
 *   algorithm: 'logistic-regression', options: { solver: 'sgd', learningRate: 0.1, nIterations: 1000, threshold: 0.5 },
 *   classLabels: ['no', 'yes'],
 *   data: { sampleCount: 4, featureCount: 2, targetCount: 1, batches: (async function* () {
 *     yield { rowCount: 4, features: new Float64Array([0, 0, 2, 1, 2, 0, 0, 1]), targets: new Float64Array([1, 1, 1, 0]) };
 *   })() }
 * });
 * const { model } = await run.result;
 * console.log('Accuracy:', model.score(X, ['yes', 'yes', 'yes', 'no']));
 * const probs = model.predictProbability(X);
 * ```
 */
export class LogisticRegression implements Classifier<LogisticRegressionOptions> {
	readonly multiClass: LogisticRegressionMultiClass;
	readonly penalty: LogisticRegressionPenalty;
	readonly C: number;
	readonly l1Ratio: number;
	readonly classWeight: ClassWeight;
	readonly multiLabel: boolean;
	readonly solver: LogisticRegressionSolver;
	readonly fitIntercept: boolean;
	readonly learningRate: number;
	readonly maxIter: number;
	readonly nIterations: number;
	readonly tol: number;
	readonly threshold: number;
	decisionThreshold?: number;
	decisionThresholdPositiveLabel?: ClassificationLabel;

	private classes: ClassificationLabel[] = [];
	private weights: NDArrayCore | null = null;
	private biases: Float64Array = new Float64Array();
	private trainingHistory: TrainingHistoryItem[] = [];

	/**
	 * Initializes the Logistic Regression model.
	 *
	 * @param options - Hyperparameters controlling regularization, solver, and training.
	 * @throws {Error} If hyperparameters are out of range.
	 */
	constructor(options: LogisticRegressionOptions = {}) {
		this.multiClass = options.multiClass ?? 'ovr';
		this.penalty = options.penalty ?? 'none';
		this.C = options.C ?? 1.0;
		this.l1Ratio = options.l1Ratio ?? 0.5;
		this.classWeight = options.classWeight ?? null;
		this.multiLabel = options.multiLabel ?? false;
		this.solver = options.solver ?? 'adam';
		this.fitIntercept = options.fitIntercept ?? true;
		this.learningRate = options.learningRate ?? (this.solver === 'adam' ? 0.001 : 0.01);
		this.nIterations = options.nIterations ?? options.maxIter ?? 1000;
		this.maxIter = this.nIterations;
		this.tol = options.tol ?? (this.solver === 'sgd' || this.solver === 'adam' ? 1e-6 : 1e-4);
		this.threshold = options.threshold ?? 0.5;
		if (this.multiClass !== 'ovr' && this.multiClass !== 'multinomial')
			throw new Error("multiClass must be 'ovr' or 'multinomial'.");
		if (this.multiClass === 'multinomial' && this.multiLabel)
			throw new Error(
				"multiClass 'multinomial' cannot be combined with multiLabel: multi-label targets use independent sigmoid outputs."
			);
		if (!['l1', 'l2', 'elasticnet', 'none'].includes(this.penalty))
			throw new Error(`Unsupported penalty: ${String(this.penalty)}.`);
		if (!['sgd', 'adam', 'lbfgs', 'coordinate_descent'].includes(this.solver))
			throw new Error(`Unsupported solver: ${String(this.solver)}.`);
		if (this.solver === 'lbfgs' && this.penalty !== 'none' && this.penalty !== 'l2')
			throw new Error('L-BFGS supports only none and l2 penalties.');
		if (
			this.solver === 'adam' &&
			options.learningRate !== undefined &&
			options.learningRate !== 0.001
		)
			throw new Error('Adam uses the fixed learningRate 0.001.');
		if (
			(this.solver === 'lbfgs' || this.solver === 'coordinate_descent') &&
			options.learningRate !== undefined
		)
			throw new Error(`${this.solver} does not accept learningRate.`);

		if (!Number.isFinite(this.C) || this.C <= 0) {
			throw new Error('C must be a positive number.');
		}
		if (!Number.isFinite(this.l1Ratio) || this.l1Ratio < 0 || this.l1Ratio > 1)
			throw new Error('l1Ratio must be between zero and one.');
		if (
			this.classWeight !== null &&
			this.classWeight !== 'balanced' &&
			Object.values(this.classWeight).some((weight) => !Number.isFinite(weight) || weight < 0)
		)
			throw new Error('classWeight values must be finite non-negative numbers.');
		if (!Number.isFinite(this.learningRate) || this.learningRate <= 0) {
			throw new Error('learningRate must be a positive number.');
		}
		if (!Number.isInteger(this.maxIter) || this.maxIter < 1) {
			throw new Error('maxIter must be an integer >= 1.');
		}
		if (!Number.isFinite(this.tol) || this.tol < 0)
			throw new Error('tol must be non-negative.');
		if (!Number.isFinite(this.threshold) || this.threshold < 0 || this.threshold > 1)
			throw new Error('threshold must be between zero and one.');
	}

	/**
	 * Unique sorted class labels known to the classifier.
	 */
	get classes_(): readonly ClassificationLabel[] {
		return [...this.classes];
	}

	/**
	 * Fitted coefficients array, or null if unfitted.
	 */
	get coef_(): NumericTensor | null {
		return this.weights ? this.weights.copy() : null;
	}

	/**
	 * Fitted intercept bias, or null if unfitted.
	 */
	get intercept_(): NumericTensor | null {
		return this.weights ? array(Array.from(this.biases)) : null;
	}

	/**
	 * Fit the binary model using the internal non-worker path.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @param y - Binary target labels with shape `[nSamples]`.
	 * @param options - Fit options including optional sample weights.
	 * @returns The fitted model instance for chaining.
	 * @throws {Error} If `X` or `y` are empty or incompatible, or if a worker-only mode is selected.
	 * @example
	 * ```ts
	 * const model = new LogisticRegression({ solver: 'adam' });
	 * model.fitInternal([[0], [1]], [0, 1]);
	 * ```
	 * @internal
	 */
	fitInternal(
		X: MatrixLike,
		y: readonly ClassificationLabel[] | VectorLike,
		options?: FitOptions
	): this {
		if (this.multiLabel)
			throw new Error('Multi-label LogisticRegression training is worker-only.');
		if (this.penalty === 'l1' || this.penalty === 'elasticnet' || this.classWeight !== null)
			throw new Error(
				'L1, elastic-net, and class-weighted LogisticRegression training is worker-only.'
			);
		const xNd = to2DArray(X);
		const nSamples = xNd.shape[0];
		const nFeatures = xNd.shape[1];
		if (
			nSamples === undefined ||
			nFeatures === undefined ||
			nSamples === 0 ||
			nFeatures === 0
		) {
			throw new Error('X must be a 2D array with shape [nSamples, nFeatures].');
		}

		const rawLabels = extractLabels(y);
		if (rawLabels.length !== nSamples) {
			throw new Error('y must contain one label per sample in X.');
		}

		this.classes = Array.from(new Set(rawLabels)).sort((a, b) => {
			if (typeof a === 'number' && typeof b === 'number') return a - b;
			return String(a).localeCompare(String(b));
		});

		if (this.classes.length < 2) {
			throw new Error('LogisticRegression requires at least two distinct classes.');
		}
		if (this.classes.length !== 2) {
			throw new Error('LogisticRegression currently supports exactly two classes.');
		}

		// Binary encoded vector: class[1] is 1, class[0] is 0
		const encodedY = rawLabels.map((l) => (l === this.classes[1] ? 1 : 0));
		const yNd = array(encodedY);

		this.weights = zeros([nFeatures]);
		this.biases = new Float64Array([0]);
		this.trainingHistory = [];

		let previousLoss = Number.POSITIVE_INFINITY;
		if (this.solver === 'lbfgs' || this.solver === 'coordinate_descent')
			throw new Error(
				`${this.solver} training is available through createTrainingClient().train(...).`
			);
		const firstMoment = zeros([nFeatures]);
		const secondMoment = zeros([nFeatures]);
		let biasFirstMoment = 0;
		let biasSecondMoment = 0;

		for (let i = 0; i < this.maxIter; i++) {
			if (options?.signal?.aborted) {
				throw new Error('Training was aborted.');
			}

			const linearScores = add(matvec(xNd, this.weights), this.biases[0]!);
			const yPredicted = this.sigmoid(linearScores);
			const errors = subtract(yPredicted, yNd);
			const loss = this.binaryCrossEntropyLoss(yNd, yPredicted);

			this.trainingHistory.push({ iteration: i, loss });

			let dw = multiply(matvec(transpose(xNd), errors), 1 / nSamples);

			if (this.penalty === 'l2' && this.C > 0) {
				const l2Grad = multiply(this.weights, 1 / this.C);
				dw = add(dw, l2Grad);
			}

			const db = this.toNumber(sum(errors)) / nSamples;

			if (this.solver === 'adam') {
				const step = i + 1;
				for (let index = 0; index < nFeatures; index += 1) {
					const gradient = Number(dw.iget(index));
					const m = 0.9 * Number(firstMoment.iget(index)) + 0.1 * gradient;
					const v =
						0.999 * Number(secondMoment.iget(index)) + 0.001 * gradient * gradient;
					firstMoment.iset(index, m);
					secondMoment.iset(index, v);
					const update =
						m / (1 - 0.9 ** step) / (Math.sqrt(v / (1 - 0.999 ** step)) + 1e-8);
					this.weights.iset(index, Number(this.weights.iget(index)) - 0.001 * update);
				}
				if (this.fitIntercept) {
					biasFirstMoment = 0.9 * biasFirstMoment + 0.1 * db;
					biasSecondMoment = 0.999 * biasSecondMoment + 0.001 * db * db;
					this.biases[0] =
						this.biases[0]! -
						(0.001 * (biasFirstMoment / (1 - 0.9 ** step))) /
							(Math.sqrt(biasSecondMoment / (1 - 0.999 ** step)) + 1e-8);
				}
			} else {
				this.weights = subtract(this.weights, multiply(dw, this.learningRate));
				if (this.fitIntercept) this.biases[0] = this.biases[0]! - this.learningRate * db;
			}

			if (this.tol > 0 && Math.abs(previousLoss - loss) <= this.tol) {
				break;
			}
			previousLoss = loss;
		}

		return this;
	}

	/**
	 * Calculates the average binary cross-entropy loss.
	 *
	 * $$ L = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right] $$
	 */
	private binaryCrossEntropyLoss(yTrue: NDArrayCore, yPredicted: NDArrayCore): number {
		const epsilon = 1e-15;
		const clippedPredictions = clip(yPredicted, epsilon, 1 - epsilon);
		const positiveClassLoss = multiply(yTrue, log(clippedPredictions));
		const oneMinusYTrue = add(negative(yTrue), 1);
		const oneMinusPredictions = add(negative(clippedPredictions), 1);
		const negativeClassLoss = multiply(oneMinusYTrue, log(oneMinusPredictions));

		const avgLoss = mean(add(positiveClassLoss, negativeClassLoss));
		return -this.toNumber(avgLoss);
	}

	private sigmoid(z: NDArrayCore): NDArrayCore {
		return reciprocal(add(exp(negative(z)), 1));
	}

	/**
	 * Predicts the probability that each example belongs to class 1.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns A 1D array of probabilities for class 1.
	 * @throws {Error} If called before worker-backed training completes.
	 */
	predictProbability(X: MatrixLike): NumericTensor {
		if (this.multiLabel || this.classes.length > 2)
			throw new Error('predictProbability() is available only for binary classification.');
		return this.predictProbabilities(X);
	}

	/**
	 * Predicts 2D class probabilities with shape `[nSamples, nClasses]`.
	 *
	 * For a fitted `multiClass: 'multinomial'` model with three or more classes the rows are the
	 * softmax of {@link LogisticRegression.decisionFunction} and sum to 1.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns Numeric tensor with probabilities per class.
	 * @throws {Error} If called before worker-backed training completes.
	 * @example
	 * ```ts
	 * const probabilities = model.predictProba([[0.5, 1.5]]);
	 * // multinomial, three classes: shape [1, 3], each row sums to 1
	 * ```
	 */
	predictProba(X: MatrixLike): NumericTensor {
		if (this.multiLabel || this.classes.length > 2) return this.predictProbabilities(X);
		const prob1 = this.predictProbability(X);
		const nSamples = prob1.shape[0]!;
		const probs2D: number[][] = [];
		for (let i = 0; i < nSamples; i++) {
			const p1 = Number(prob1.iget(i));
			probs2D.push([1 - p1, p1]);
		}
		return array(probs2D);
	}

	/**
	 * Predict independent sigmoid probabilities for each configured class.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns Probability tensor with shape `[nSamples, nClasses]`.
	 * @throws {Error} If called before worker-backed training completes.
	 * @example
	 * ```ts
	 * const probabilities = model.predictProbabilities(X);
	 * ```
	 */
	predictProbabilities(X: MatrixLike): NumericTensor {
		if (this.isMultinomial()) return this.softmaxProbabilities(this.decisionFunction(X));
		const { weights, xNd } = this.validatedInput(X);
		const outputs = this.multiLabel || this.classes.length > 2 ? this.classes.length : 1;
		const wasmOutput = predictLogisticRegressionWasm(
			Float64Array.from({ length: xNd.size }, (_, index) => Number(xNd.iget(index))),
			Float64Array.from({ length: weights.size }, (_, index) => Number(weights.iget(index))),
			this.biases,
			xNd.shape[0]!,
			xNd.shape[1]!,
			outputs
		);
		if (wasmOutput) {
			if (outputs === 1) return array(wasmOutput);
			return array(
				Array.from({ length: xNd.shape[0]! }, (_, row) =>
					Array.from(wasmOutput.subarray(row * outputs, (row + 1) * outputs))
				)
			);
		}
		if (weights.ndim === 1) return this.sigmoid(add(matvec(xNd, weights), this.biases[0]!));
		const scores = add(matmul(xNd, transpose(weights)), array(Array.from(this.biases)));
		return this.sigmoid(scores);
	}

	/**
	 * Linear decision function `intercept_k + sum_j coef_kj * x_j` for each row.
	 *
	 * Sums start from the intercept and add columns in ascending order in Float64. The
	 * configured or tuned decision threshold is not applied.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns Tensor with shape `[nSamples, 1]` for binary models (the score for `classes_[1]`),
	 * otherwise `[nSamples, nClasses]` in `classes_` order. For a multinomial model these are the
	 * softmax logits.
	 * @throws {Error} If the model is not fitted or `X` has the wrong number of columns.
	 * @example
	 * ```ts
	 * const scores = model.decisionFunction([[0.5, 1.5]]);
	 * console.log(scores.shape); // [1, 1] for a binary model
	 * // A multinomial model with three classes returns shape [1, 3] logits.
	 * ```
	 */
	decisionFunction(X: MatrixLike): NumericTensor {
		const { weights, xNd } = this.validatedInput(X);
		const nSamples = xNd.shape[0]!;
		const nFeatures = xNd.shape[1]!;
		const outputs = weights.ndim === 1 ? 1 : weights.shape[0]!;
		const coefficients = this.flatCoefficients(weights);
		const rows: number[][] = [];
		for (let i = 0; i < nSamples; i++) {
			const row: number[] = [];
			for (let k = 0; k < outputs; k++) {
				let score = this.biases[k] ?? 0;
				for (let j = 0; j < nFeatures; j++) {
					score += coefficients[k * nFeatures + j]! * Number(xNd.get([i, j]));
				}
				row.push(score);
			}
			rows.push(row);
		}
		return array(rows);
	}

	/**
	 * Return the additive terms of the decision function.
	 *
	 * Layout: `out[(row * C + c) * (nFeatures + 1)]` is the intercept and
	 * `out[(row * C + c) * (nFeatures + 1) + 1 + j]` is `coef_cj * x_j`, where `C` is 1 for
	 * binary models and `nClasses` otherwise.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns Freshly allocated terms array.
	 * @throws {Error} If the model is not fitted or `X` has the wrong number of columns.
	 * @throws {RangeError} If the layout exceeds `2 ** 31 - 1` elements.
	 * @example
	 * ```ts
	 * const terms = model.additiveScoreTerms([[0.5, 1.5]]);
	 * ```
	 * @internal
	 */
	additiveScoreTerms(X: MatrixLike): Float64Array {
		const { weights, xNd } = this.validatedInput(X);
		const nSamples = xNd.shape[0]!;
		const nFeatures = xNd.shape[1]!;
		const outputs = weights.ndim === 1 ? 1 : weights.shape[0]!;
		const width = nFeatures + 1;
		const size = nSamples * outputs * width;
		if (!Number.isSafeInteger(size) || size > 2 ** 31 - 1) {
			throw new RangeError(
				'Feature contribution layout of rows x outputs x (features + 1) exceeds 2147483647 elements.'
			);
		}
		const coefficients = this.flatCoefficients(weights);
		const out = new Float64Array(size);
		for (let i = 0; i < nSamples; i++) {
			for (let k = 0; k < outputs; k++) {
				const offset = (i * outputs + k) * width;
				out[offset] = this.biases[k] ?? 0;
				for (let j = 0; j < nFeatures; j++) {
					out[offset + 1 + j] =
						coefficients[k * nFeatures + j]! * Number(xNd.get([i, j]));
				}
			}
		}
		return out;
	}

	/**
	 * Predicts discrete class labels for input samples `X`.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns Array of predicted single labels matching training label types.
	 * @throws {Error} If called before worker-backed training completes or when multi-label mode is enabled.
	 */
	predict(X: MatrixLike): ClassificationLabel[] {
		if (this.multiLabel)
			throw new Error('Use predictMultiLabel() for a multi-label LogisticRegression model.');
		if (this.decisionThreshold !== undefined)
			return thresholdedPrediction(this, this.predictProba(X))!;
		if (this.isMultinomial()) {
			const logits = this.decisionFunction(X);
			const predictions: ClassificationLabel[] = [];
			for (let row = 0; row < logits.shape[0]!; row += 1) {
				let bestClass = 0;
				for (let column = 1; column < this.classes.length; column += 1)
					if (Number(logits.get([row, column])) > Number(logits.get([row, bestClass])))
						bestClass = column;
				predictions.push(this.classes[bestClass]!);
			}
			return predictions;
		}
		if (this.classes.length > 2) {
			const probabilities = this.predictProbabilities(X);
			const predictions: ClassificationLabel[] = [];
			for (let row = 0; row < probabilities.shape[0]!; row += 1) {
				let bestClass = 0;
				for (let column = 1; column < this.classes.length; column += 1)
					if (
						Number(probabilities.get([row, column])) >
						Number(probabilities.get([row, bestClass]))
					)
						bestClass = column;
				predictions.push(this.classes[bestClass]!);
			}
			return predictions;
		}
		const probabilities = this.predictProbability(X);
		const nSamples = probabilities.shape[0]!;
		const predictions: ClassificationLabel[] = [];

		const posClass = this.classes.length > 1 ? this.classes[1]! : 1;
		const negClass = this.classes.length > 0 ? this.classes[0]! : 0;

		for (let i = 0; i < nSamples; i++) {
			const p = Number(probabilities.iget(i));
			predictions.push(p >= this.threshold ? posClass : negClass);
		}

		return predictions;
	}

	/**
	 * Predict label sets using the configured per-class threshold.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns One array of predicted labels per sample.
	 * @throws {Error} If the model is not configured for multi-label prediction or is unfitted.
	 * @example
	 * ```ts
	 * const labels = model.predictMultiLabel(X);
	 * ```
	 */
	predictMultiLabel(X: MatrixLike): ClassificationLabel[][] {
		if (!this.multiLabel) throw new Error('predictMultiLabel() requires multiLabel: true.');
		const probabilities = this.predictProbabilities(X);
		return Array.from({ length: probabilities.shape[0]! }, (_, row) => {
			const labels: ClassificationLabel[] = [];
			for (let column = 0; column < this.classes.length; column += 1)
				if (Number(probabilities.get([row, column])) >= this.threshold)
					labels.push(this.classes[column]!);
			return labels;
		});
	}

	/**
	 * Evaluates classification accuracy on test features and labels.
	 *
	 * @param X - Test feature matrix.
	 * @param y - True labels.
	 * @returns Mean accuracy score between 0.0 and 1.0.
	 * @throws {Error} If called before worker-backed training completes.
	 */
	score(X: MatrixLike, y: readonly ClassificationLabel[] | VectorLike): number {
		if (this.multiLabel)
			throw new Error('Use scoreMultiLabel() for a multi-label LogisticRegression model.');
		const predictions = this.predict(X);
		const trueLabels = extractLabels(y);

		if (predictions.length !== trueLabels.length || trueLabels.length === 0) {
			throw new Error('X and y must have the same non-zero number of samples.');
		}

		let correct = 0;
		for (let i = 0; i < predictions.length; i++) {
			if (predictions[i] === trueLabels[i]) {
				correct++;
			}
		}

		return correct / trueLabels.length;
	}

	/** Score multi-label predictions by exact-set accuracy.
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @param y - Binary indicator matrix with shape `[nSamples, nClasses]`.
	 * @returns Fraction of samples whose complete predicted label set matches.
	 * @throws {Error} If dimensions do not match the fitted classes.
	 * @example
	 * ```ts
	 * const accuracy = model.scoreMultiLabel(X, indicatorTargets);
	 * ```
	 */
	scoreMultiLabel(X: MatrixLike, y: MatrixLike): number {
		const targets = to2DArray(y);
		const predictions = this.predictMultiLabel(X);
		if (targets.shape[0] !== predictions.length || targets.shape[1] !== this.classes.length)
			throw new Error('X and y must have matching sample and class dimensions.');
		let correct = 0;
		for (let row = 0; row < predictions.length; row += 1) {
			const expected: ClassificationLabel[] = [];
			for (let column = 0; column < this.classes.length; column += 1) {
				const value = Number(targets.get([row, column]));
				if (value !== 0 && value !== 1)
					throw new Error('Multi-label targets must be binary.');
				if (value === 1) expected.push(this.classes[column]!);
			}
			if (
				expected.length === predictions[row]!.length &&
				expected.every((label) => predictions[row]!.includes(label))
			)
				correct += 1;
		}
		return predictions.length === 0 ? 0 : correct / predictions.length;
	}

	/**
	 * Returns the training loss curve history.
	 *
	 * @returns Training history items.
	 * @throws {Error} If called before worker-backed training completes.
	 */
	getTrainingHistory(): TrainingHistoryItem[] {
		this.requireWeights();
		return this.trainingHistory.map((item) => ({ ...item }));
	}

	/**
	 * Returns the learned feature weights.
	 *
	 * @returns A 1D coefficient vector for binary models or a `[nClasses, nFeatures]` matrix.
	 * @throws {Error} If called before worker-backed training completes.
	 */
	getWeights(): NumericTensor {
		return this.requireWeights().copy();
	}

	/**
	 * Returns the learned bias value (intercept).
	 *
	 * @returns The binary model's bias term.
	 * @throws {Error} If called before training or on a multi-output model.
	 */
	getBias(): number {
		this.requireWeights();
		if (this.biases.length !== 1)
			throw new Error('getBias() is available only for a binary LogisticRegression model.');
		return this.biases[0]!;
	}

	/**
	 * Hyperparameters configured for this estimator.
	 */
	getParams(): Record<string, unknown> {
		return {
			multiClass: this.multiClass,
			multiLabel: this.multiLabel,
			penalty: this.penalty,
			C: this.C,
			l1Ratio: this.l1Ratio,
			classWeight: this.classWeight,
			solver: this.solver,
			fitIntercept: this.fitIntercept,
			...(this.solver === 'sgd' ? { learningRate: this.learningRate } : {}),
			maxIter: this.maxIter,
			nIterations: this.nIterations,
			tol: this.tol,
			threshold: this.threshold
		};
	}

	/**
	 * Export the fitted model state and hyperparameters to JSON.
	 */
	toJSON(): Record<string, unknown> {
		return {
			params: this.getParams(),
			classes: this.classes,
			weights: this.weights ? tensorToJSON(this.weights) : null,
			bias: this.biases[0] ?? 0,
			biases: Array.from(this.biases),
			trainingHistory: this.trainingHistory,
			...decisionThresholdState(this)
		};
	}

	/**
	 * Rehydrate a LogisticRegression instance from JSON.
	 */
	static fromJSON(state: Record<string, unknown>): LogisticRegression {
		const params = (state.params ?? {}) as LogisticRegressionOptions;
		const model = new LogisticRegression(params);
		if (Array.isArray(state.classes)) {
			model.classes = state.classes as ClassificationLabel[];
		}
		if (Array.isArray(state.weights))
			model.weights = array(state.weights as number[] | number[][]);
		if (Array.isArray(state.biases)) model.biases = Float64Array.from(state.biases as number[]);
		else if (typeof state.bias === 'number') model.biases = new Float64Array([state.bias]);
		if (Array.isArray(state.trainingHistory)) {
			model.trainingHistory = state.trainingHistory as TrainingHistoryItem[];
		}
		restoreDecisionThreshold(model, state);
		return model;
	}

	private isMultinomial(): boolean {
		return this.multiClass === 'multinomial' && this.classes.length >= 3 && !this.multiLabel;
	}

	/** Row softmax with the row-maximum shift, in Float64 with ascending-class sums. */
	private softmaxProbabilities(logits: NumericTensor): NumericTensor {
		const rows = logits.shape[0]!;
		const classes = logits.shape[1]!;
		const out: number[][] = [];
		for (let i = 0; i < rows; i++) {
			let max = -Infinity;
			for (let k = 0; k < classes; k++) max = Math.max(max, Number(logits.get([i, k])));
			const exps = new Array<number>(classes);
			let total = 0;
			for (let k = 0; k < classes; k++) {
				exps[k] = Math.exp(Number(logits.get([i, k])) - max);
				total += exps[k]!;
			}
			out.push(exps.map((value) => value / total));
		}
		return array(out);
	}

	private validatedInput(X: MatrixLike): { weights: NDArrayCore; xNd: NDArrayCore } {
		const weights = this.requireWeights();
		const xNd = to2DArray(X);
		const expected = weights.shape[weights.ndim - 1]!;
		const received = xNd.shape[1]!;
		if (received !== expected) {
			throw new Error(
				`X has ${received} features, but LogisticRegression is expecting ${expected} features.`
			);
		}
		return { weights, xNd };
	}

	private flatCoefficients(weights: NDArrayCore): Float64Array {
		return Float64Array.from({ length: weights.size }, (_, index) =>
			Number(weights.iget(index))
		);
	}

	private requireWeights(): NDArrayCore {
		if (this.weights === null) {
			throw new Error(
				'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
			);
		}
		return this.weights;
	}

	private toNumber(value: NDArrayCore | number | bigint | Complex): number {
		if (typeof value === 'number') return value;
		if (typeof value === 'bigint') return Number(value);
		if (value instanceof Complex) {
			if (value.im !== 0) throw new Error('Expected a real scalar, got a complex value.');
			return value.re;
		}
		const scalar = value.item();
		if (typeof scalar === 'number') return scalar;
		if (typeof scalar === 'bigint') return Number(scalar);
		throw new Error('Expected a real numeric scalar value.');
	}
}

function tensorToJSON(tensor: NDArrayCore): number[] | number[][] {
	const flat = Array.from(tensor.toArray() as number[]);
	if (tensor.ndim === 1) return flat;
	const rows = tensor.shape[0]!;
	const columns = tensor.shape[1]!;
	return Array.from({ length: rows }, (_, row) => flat.slice(row * columns, (row + 1) * columns));
}
