import {
	add,
	array,
	dot,
	eye,
	linalg,
	matmul,
	matvec,
	mean,
	multiply,
	type NDArrayCore,
	square,
	subtract,
	transpose,
	zeros
} from 'numpy-ts/core';
import type { FitOptions, MatrixLike, NumericTensor, Regressor, VectorLike } from '../../types';
import { r2Score } from '../../metrics/regression';
import { to1DArray, to2DArray } from '../../core/array-inputs';
import { predictLinearRegressionWasm } from './linear-regression-wasm';

/** Regression loss function for linear regression. */
export type LinearRegressionLoss = 'squared_error';

/** Regularization penalty norm for linear regression. */
export type LinearRegressionPenalty = 'none' | 'l2';

/** Optimization solver for linear regression. */
export type LinearRegressionSolver = 'ols' | 'sgd' | 'adam';

/** Configuration options for gradient-descent and penalized linear regression. */
export interface LinearRegressionOptions {
	/** Loss function to minimize. Default: `'squared_error'`. */
	loss?: LinearRegressionLoss;
	/** Regularization penalty. Default: `'none'`. */
	penalty?: LinearRegressionPenalty;
	/** Regularization strength parameter. Must be non-negative. Default: `1.0`. */
	alpha?: number;
	/** Optimization solver algorithm. Default: `'ols'`; Adam uses fixed settings. */
	solver?: LinearRegressionSolver;
	/** SGD step size. Adam uses its documented fixed learning rate of `0.001`. Default: `0.01`. */
	learningRate?: number;
	/** Maximum number of gradient updates. Default: `1000`. */
	maxIter?: number;
	/** Alias for `maxIter`. Default: `1000`. */
	maxIterations?: number;
	/** Stop when the change in loss is no greater than this value. Default: `1e-6`. */
	tol?: number;
	/** Alias for `tol`. Default: `1e-6`. */
	tolerance?: number;
	/** Whether to learn an intercept. Default: `true`. */
	fitIntercept?: boolean;
	/** @internal Feature indices whose coefficients are excluded from L2 regularization. */
	unregularizedFeatures?: readonly number[];
}

/** One loss observation produced while fitting linear regression. */
export interface LinearRegressionHistoryItem {
	/** Zero-based training iteration. */
	iteration: number;
	/** Mean squared error observed before the parameter update. */
	loss: number;
}

/**
 * Linear Regression (LinReg) with optional L2 regularization.
 *
 * Mathematical model:
 * $$ \hat{y} = Xw + b $$
 *
 * Optimization objective (Ordinary Least Squares with MSE):
 * $$ L = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2 $$
 *
 * General regularized objective; the public implementation supports the L2 case (`rho = 0`):
 * $$ L_{\text{reg}} = L + \alpha \left( (1 - \rho)\frac{1}{2}\|w\|_2^2 + \rho \|w\|_1 \right) $$
 * Here $\rho$ selects the L1 fraction; L1 and ElasticNet modes are not exposed.
 *
 * @example
 * ```ts
 * import { createTrainingClient } from 'web-ml';
 *
 * const run = createTrainingClient().train({
 *   algorithm: 'linear-regression', options: { learningRate: 0.05, solver: 'sgd' },
 *   data: { sampleCount: 3, featureCount: 1, targetCount: 1, batches: (async function* () {
 *     yield { rowCount: 3, features: new Float64Array([0, 1, 2]), targets: new Float64Array([1, 3, 5]) };
 *   })() }
 * });
 * const { model } = await run.result;
 * const yPred = model.predict([[3]]);
 * console.log(model.score([[0], [1], [2]], [1, 3, 5]));
 * ```
 */
export class LinearRegression implements Regressor<LinearRegressionOptions> {
	readonly loss: LinearRegressionLoss;
	readonly penalty: LinearRegressionPenalty;
	readonly alpha: number;
	readonly solver: LinearRegressionSolver;
	readonly learningRate: number;
	readonly maxIter: number;
	readonly tol: number;
	readonly fitIntercept: boolean;
	/** @internal */
	readonly unregularizedFeatures: readonly number[];

	private weights: NDArrayCore | null = null;
	private bias = 0;
	private history: LinearRegressionHistoryItem[] = [];

	/**
	 * Create a linear regression estimator.
	 *
	 * @param options - Solver, regularization, and gradient-descent settings.
	 * @returns A new unfitted estimator.
	 * @throws {Error} If an option is outside its valid range.
	 * @example
	 * ```ts
	 * const model = new LinearRegression({ maxIter: 500, solver: 'sgd', penalty: 'l2', alpha: 0.1 });
	 * ```
	 */
	constructor(options: LinearRegressionOptions = {}) {
		this.loss = options.loss ?? 'squared_error';
		this.penalty = options.penalty ?? 'none';
		this.alpha = options.alpha ?? 1.0;
		this.solver = options.solver ?? 'ols';
		this.learningRate = options.learningRate ?? (this.solver === 'adam' ? 0.001 : 0.01);
		this.maxIter = options.maxIter ?? options.maxIterations ?? 1000;
		this.tol = options.tol ?? options.tolerance ?? 1e-6;
		this.fitIntercept = options.fitIntercept ?? true;
		this.unregularizedFeatures = [...(options.unregularizedFeatures ?? [])];

		if (!Number.isFinite(this.learningRate) || this.learningRate <= 0)
			throw new Error('learningRate must be a positive finite number.');
		if (!Number.isInteger(this.maxIter) || this.maxIter < 1)
			throw new Error('maxIter must be a positive integer.');
		if (!Number.isFinite(this.tol) || this.tol < 0)
			throw new Error('tol must be a non-negative finite number.');
		if (!Number.isFinite(this.alpha) || this.alpha < 0)
			throw new Error('alpha must be a non-negative finite number.');
		if (
			this.unregularizedFeatures.some((index) => !Number.isInteger(index) || index < 0) ||
			new Set(this.unregularizedFeatures).size !== this.unregularizedFeatures.length
		)
			throw new Error(
				'unregularizedFeatures must contain unique non-negative integer indices.'
			);
		if (this.loss !== 'squared_error')
			throw new Error(`Unsupported loss: ${String(this.loss)}.`);
		if (this.penalty !== 'none' && this.penalty !== 'l2')
			throw new Error(`Unsupported penalty: ${String(this.penalty)}.`);
		if (this.solver !== 'ols' && this.solver !== 'sgd' && this.solver !== 'adam')
			throw new Error(`Unsupported solver: ${String(this.solver)}.`);
		if (
			this.solver === 'adam' &&
			options.learningRate !== undefined &&
			options.learningRate !== 0.001
		)
			throw new Error('Adam uses the fixed learningRate 0.001.');
	}

	/**
	 * Fitted regression coefficients vector, or null if unfitted.
	 */
	get coef_(): NumericTensor | null {
		return this.weights ? this.weights.copy() : null;
	}

	/**
	 * Fitted intercept bias scalar.
	 */
	get intercept_(): number {
		return this.bias;
	}

	/**
	 * Fit the model to a feature matrix and target vector.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @param y - Target vector with shape `[nSamples]`.
	 * @param options - Fit-time options including optional sample weights.
	 * @returns The fitted model.
	 * @throws {Error} If the inputs are empty or have incompatible dimensions.
	 * @example
	 * ```ts
	 * const { model } = await createTrainingClient().train(request).result;
	 * ```
	 
	 * @internal
*/
	fitInternal(X: MatrixLike, y: VectorLike, options?: FitOptions): this {
		const xNd = to2DArray(X);
		const yNd = to1DArray(y);
		const { nSamples, nFeatures } = validateRegressionInput(xNd, yNd);
		if (this.unregularizedFeatures.some((index) => index >= nFeatures))
			throw new Error('unregularizedFeatures contains an index outside the feature matrix.');

		if (options?.sampleWeight) {
			const swNd = to1DArray(options.sampleWeight);
			if (swNd.shape[0] !== nSamples) {
				throw new Error('sampleWeight must match the number of samples in X.');
			}
		}

		if (options?.signal?.aborted) {
			throw new Error('Training was aborted.');
		}

		if (this.solver === 'ols') {
			const regAlpha = this.penalty === 'l2' ? this.alpha : 0;
			// A vector right-hand side lets the solver fall back to JavaScript after a native allocation failure.
			if (this.fitIntercept) {
				const xMean = mean(xNd, 0) as NDArrayCore;
				const yMean = scalar(mean(yNd) as NDArrayCore);
				const Xc = subtract(xNd, xMean) as NDArrayCore;
				const yc = subtract(yNd, yMean) as NDArrayCore;
				const Xt = transpose(Xc) as NDArrayCore;
				const XtX = matmul(Xt, Xc) as NDArrayCore;
				const reg = add(
					XtX,
					regularizationMatrix(
						nFeatures,
						this.unregularizedFeatures,
						(nSamples * regAlpha) / 2 + 1e-12
					)
				) as NDArrayCore;
				const Xty = matvec(Xt, yc) as NDArrayCore;
				this.weights = linalg.solve(reg, Xty) as NDArrayCore;
				this.bias = yMean - Number(dot(xMean, this.weights));
			} else {
				const Xt = transpose(xNd) as NDArrayCore;
				const XtX = matmul(Xt, xNd) as NDArrayCore;
				const reg = add(
					XtX,
					regularizationMatrix(
						nFeatures,
						this.unregularizedFeatures,
						(nSamples * regAlpha) / 2 + 1e-12
					)
				) as NDArrayCore;
				const Xty = matvec(Xt, yNd) as NDArrayCore;
				this.weights = linalg.solve(reg, Xty) as NDArrayCore;
				this.bias = 0;
			}

			const prediction = add(matvec(xNd, this.weights), this.bias) as NDArrayCore;
			const error = subtract(prediction, yNd) as NDArrayCore;
			const loss = scalar(mean(square(error) as NDArrayCore) as NDArrayCore);
			this.history = [{ iteration: 0, loss }];
			return this;
		}

		this.weights = zeros([nFeatures], 'float64');
		this.bias = 0;
		this.history = [];
		let previousLoss = Number.POSITIVE_INFINITY;
		const firstMoment = new Float64Array(nFeatures);
		const secondMoment = new Float64Array(nFeatures);
		let biasFirstMoment = 0;
		let biasSecondMoment = 0;

		for (let iteration = 0; iteration < this.maxIter; iteration += 1) {
			if (options?.signal?.aborted) {
				throw new Error('Training was aborted.');
			}

			const prediction = add(matvec(xNd, this.weights), this.bias) as NDArrayCore;
			const error = subtract(prediction, yNd) as NDArrayCore;
			const loss = scalar(mean(square(error) as NDArrayCore) as NDArrayCore);
			this.history.push({ iteration, loss });

			let gradient = multiply(
				matvec(transpose(xNd) as NDArrayCore, error),
				2 / nSamples
			) as NDArrayCore;

			// Add the L2 gradient term when the supported penalty is enabled.
			if (this.penalty === 'l2' && this.alpha > 0) {
				const regularizedWeights = this.weights.copy();
				for (const index of this.unregularizedFeatures) regularizedWeights.iset(index, 0);
				const l2Grad = multiply(regularizedWeights, this.alpha) as NDArrayCore;
				gradient = add(gradient, l2Grad) as NDArrayCore;
			}

			if (this.solver === 'adam') {
				const step = iteration + 1;
				for (let index = 0; index < nFeatures; index += 1) {
					const value = Number(gradient.iget(index));
					firstMoment[index] = 0.9 * firstMoment[index]! + 0.1 * value;
					secondMoment[index] = 0.999 * secondMoment[index]! + 0.001 * value * value;
					const update =
						firstMoment[index]! /
						(1 - 0.9 ** step) /
						(Math.sqrt(secondMoment[index]! / (1 - 0.999 ** step)) + 1e-8);
					this.weights.iset(index, Number(this.weights.iget(index)) - 0.001 * update);
				}
				if (this.fitIntercept) {
					const value = 2 * scalar(mean(error) as NDArrayCore);
					biasFirstMoment = 0.9 * biasFirstMoment + 0.1 * value;
					biasSecondMoment = 0.999 * biasSecondMoment + 0.001 * value * value;
					this.bias -=
						(0.001 * (biasFirstMoment / (1 - 0.9 ** step))) /
						(Math.sqrt(biasSecondMoment / (1 - 0.999 ** step)) + 1e-8);
				}
			} else {
				this.weights = subtract(
					this.weights,
					multiply(gradient, this.learningRate) as NDArrayCore
				) as NDArrayCore;
				if (this.fitIntercept)
					this.bias -= this.learningRate * 2 * scalar(mean(error) as NDArrayCore);
			}

			if (this.tol > 0 && Math.abs(previousLoss - loss) <= this.tol) break;
			previousLoss = loss;
		}
		return this;
	}

	/**
	 * Predict continuous target values for input features `X`.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns A one-dimensional prediction array.
	 * @throws {Error} If the estimator is unfitted or dimensions do not match.
	 * @example
	 * ```ts
	 * const prediction = model.predict(array([[3]]));
	 * ```
	 */
	predict(X: MatrixLike): NumericTensor {
		if (!this.weights)
			throw new Error(
				'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
			);
		const xNd = to2DArray(X);
		if (xNd.ndim !== 2 || xNd.shape[1] !== this.weights.size)
			throw new Error('X must be a 2D array with the fitted number of features.');
		const wasmPrediction = predictLinearRegressionWasm(
			Float64Array.from({ length: xNd.size }, (_, index) => Number(xNd.iget(index))),
			Float64Array.from({ length: this.weights.size }, (_, index) =>
				Number(this.weights!.iget(index))
			),
			xNd.shape[0]!,
			xNd.shape[1]!,
			this.bias
		);
		if (wasmPrediction) return array(wasmPrediction) as NDArrayCore;
		return add(matvec(xNd, this.weights), this.bias) as NDArrayCore;
	}

	/**
	 * Return the coefficient of determination $R^2$ of the prediction.
	 *
	 * $$ R^2(y, \hat{y}) = 1 - \frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{\sum_{i=1}^n (y_i - \bar{y})^2} $$
	 *
	 * @param X - Test samples with shape `[nSamples, nFeatures]`.
	 * @param y - True values for `X`.
	 * @returns The $R^2$ score.
	 * @throws {Error} If the estimator has not been fitted.
	 * @example
	 * ```ts
	 * const score = model.score(XTest, yTest);
	 * ```
	 */
	score(X: MatrixLike, y: VectorLike): number {
		const yPred = this.predict(X);
		return r2Score(to1DArray(y), yPred);
	}

	/**
	 * Return a defensive copy of the training loss curve.
	 *
	 * @returns Loss observations from the most recent fit.
	 * @throws {Error} If the estimator has not been fitted.
	 * @example
	 * ```ts
	 * console.log(model.getTrainingHistory());
	 * ```
	 */
	getTrainingHistory(): LinearRegressionHistoryItem[] {
		if (!this.weights)
			throw new Error(
				'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
			);
		return this.history.map((item) => ({ ...item }));
	}

	/**
	 * Return fitted coefficients.
	 *
	 * @returns A copy of the coefficient vector.
	 * @throws {Error} If the estimator has not been fitted.
	 * @example
	 * ```ts
	 * const coefficients = model.getCoefficients();
	 * ```
	 */
	getCoefficients(): NumericTensor {
		if (!this.weights)
			throw new Error(
				'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
			);
		return this.weights.copy();
	}

	/**
	 * Return the fitted intercept.
	 *
	 * @returns The fitted intercept.
	 * @throws {Error} If the estimator has not been fitted.
	 * @example
	 * ```ts
	 * console.log(model.getIntercept());
	 * ```
	 */
	getIntercept(): number {
		if (!this.weights)
			throw new Error(
				'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
			);
		return this.bias;
	}

	/**
	 * Returns hyperparameters for this estimator.
	 *
	 * @returns Object with configured hyperparameters.
	 */
	getParams(): Record<string, unknown> {
		return {
			loss: this.loss,
			penalty: this.penalty,
			alpha: this.alpha,
			solver: this.solver,
			...(this.solver === 'sgd' ? { learningRate: this.learningRate } : {}),
			maxIter: this.maxIter,
			tol: this.tol,
			fitIntercept: this.fitIntercept,
			unregularizedFeatures: [...this.unregularizedFeatures]
		};
	}

	/**
	 * Export the fitted model state and hyperparameters to JSON.
	 *
	 * @returns Plain JSON-serializable representation.
	 */
	toJSON(): Record<string, unknown> {
		return {
			params: this.getParams(),
			weights: this.weights ? Array.from(this.weights.toArray() as number[]) : null,
			bias: this.bias,
			history: this.history
		};
	}

	/**
	 * Reconstruct a LinearRegression instance from a serialized JSON state.
	 *
	 * @param state - Serialized JSON state produced by `toJSON()`.
	 * @returns A rehydrated LinearRegression instance.
	 */
	static fromJSON(state: Record<string, unknown>): LinearRegression {
		const params = (state.params ?? {}) as LinearRegressionOptions;
		const model = new LinearRegression(params);
		if (state.weights && Array.isArray(state.weights)) {
			model.weights = array(state.weights as number[]);
		}
		if (typeof state.bias === 'number') {
			model.bias = state.bias;
		}
		if (Array.isArray(state.history)) {
			model.history = state.history as LinearRegressionHistoryItem[];
		}
		return model;
	}
}

function validateRegressionInput(
	X: NDArrayCore,
	y: NDArrayCore
): { nSamples: number; nFeatures: number } {
	if (X.ndim !== 2 || X.shape[0] === 0 || X.shape[1] === 0)
		throw new Error('X must be a non-empty 2D array.');
	if (y.ndim !== 1 || y.shape[0] !== X.shape[0])
		throw new Error('y must be a 1D array with one target per sample.');
	return { nSamples: X.shape[0]!, nFeatures: X.shape[1]! };
}

function scalar(value: NDArrayCore | number | bigint): number {
	return typeof value === 'number' || typeof value === 'bigint'
		? Number(value)
		: Number(value.item());
}

function regularizationMatrix(
	nFeatures: number,
	unregularizedFeatures: readonly number[],
	strength: number
): NDArrayCore {
	const diagonal = eye(nFeatures) as NDArrayCore;
	for (const index of unregularizedFeatures) diagonal.iset(index * nFeatures + index, 0);
	return multiply(diagonal, strength) as NDArrayCore;
}
