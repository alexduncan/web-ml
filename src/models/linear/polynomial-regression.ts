import type { NDArrayCore } from 'numpy-ts/core';
import type { FitOptions, MatrixLike, NumericTensor, Regressor, VectorLike } from '../../types';
import { LinearRegression, type LinearRegressionOptions } from './linear-regression';
import { to2DArray } from '../../core/array-inputs';
import { expandPolynomialFeatures } from './polynomial-features';

/**
 * Configuration options for polynomial regression.
 */
export interface PolynomialRegressionOptions extends LinearRegressionOptions {
	/**
	 * Maximum polynomial degree.
	 * Default: `2`.
	 */
	degree?: number;

	/**
	 * If true, only interaction features are produced: features that are products of
	 * at most `degree` distinct input features (so no $x_1^2, x_1^3$, etc.).
	 * Default: `false`.
	 */
	interactionOnly?: boolean;

	/**
	 * If true, include a bias column of all ones in the polynomial expansion.
	 * Default: `false`.
	 */
	includeBias?: boolean;
}

/**
 * Polynomial Regression (PR) estimator.
 *
 * Expands input feature matrix $X$ using polynomial basis expansion $\phi(X)$
 * of degree $d$, and subsequently fits an ordinary or regularized linear model.
 *
 * Mathematical transformation:
 * $$ \phi(x) = [x_1, x_2, \dots, x_1^2, x_1 x_2, x_2^2, \dots] $$
 * $$ \hat{y} = \phi(X)w + b $$
 *
 * Regularized objective function:
 * $$ L = \frac{1}{n} \sum_{i=1}^n (y_i - \hat{y}_i)^2 + \alpha \mathcal{R}(w) $$
 * For L2 regularization, $\mathcal{R}(w) = \frac{1}{2}\sum_{j \notin B} w_j^2$, where $B$ contains
 * the constant feature when `includeBias` is enabled.
 *
 * @example
 * ```ts
 * import { createTrainingClient } from 'web-ml';
 *
 * const X = [[1], [2], [3], [4]];
 * const y = [1, 4, 9, 16];
 * const run = createTrainingClient().train({
 *   algorithm: 'polynomial-regression', options: { degree: 2 },
 *   data: { sampleCount: 4, featureCount: 1, targetCount: 1, batches: (async function* () {
 *     yield { rowCount: 4, features: new Float64Array([1, 2, 3, 4]), targets: new Float64Array(y) };
 *   })() }
 * });
 * const { model } = await run.result;
 * const prediction = model.predict([[5]]);
 * console.log('R^2 Score:', model.score(X, y));
 * ```
 */
export class PolynomialRegression implements Regressor<PolynomialRegressionOptions> {
	readonly degree: number;
	readonly interactionOnly: boolean;
	readonly includeBias: boolean;

	private readonly linearModel: LinearRegression;
	private inputFeatures = 0;
	private outputFeatures = 0;

	/**
	 * Create a polynomial regression estimator.
	 *
	 * @param options - Polynomial degree, solver, and regularization options.
	 * @returns A new unfitted PolynomialRegression instance.
	 * @throws {Error} If `degree` is not an integer >= 1.
	 * @example
	 * ```ts
	 * const poly = new PolynomialRegression({ degree: 3, solver: 'ols', penalty: 'l2', alpha: 0.05 });
	 * ```
	 */
	constructor(options: PolynomialRegressionOptions = {}) {
		this.degree = options.degree ?? 2;
		this.interactionOnly = options.interactionOnly ?? false;
		this.includeBias = options.includeBias ?? false;

		if (!Number.isInteger(this.degree) || this.degree < 1) {
			throw new Error('degree must be an integer greater than or equal to 1.');
		}

		this.linearModel = new LinearRegression({
			...options,
			fitIntercept: options.fitIntercept ?? !this.includeBias,
			unregularizedFeatures: this.includeBias ? [0] : []
		});
	}

	/**
	 * Fitted linear coefficients vector for the expanded polynomial features, or null if unfitted.
	 */
	get coef_(): NumericTensor | null {
		return this.linearModel.coef_;
	}

	/**
	 * Fitted intercept bias scalar.
	 */
	get intercept_(): number {
		return this.linearModel.intercept_;
	}

	/**
	 * Number of input features observed during worker-backed training.
	 */
	get nInputFeatures_(): number {
		return this.inputFeatures;
	}

	/**
	 * Number of output features generated after polynomial basis expansion.
	 */
	get nOutputFeatures_(): number {
		return this.outputFeatures;
	}

	/**
	 * Fit the polynomial regression model to features `X` and targets `y`.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @param y - Target vector with shape `[nSamples]`.
	 * @param options - Fit-time options including optional sample weights.
	 * @returns The fitted model instance for chaining.
	 * @throws {Error} If the inputs are empty or dimensions mismatch.
	 * @example
	 * ```ts
	 * const { model } = await client.train(request).result;
	 * ```
	 
	 * @internal
*/
	fitInternal(X: MatrixLike, y: VectorLike, options?: FitOptions): this {
		const rawX = to2DArray(X);
		if (rawX.ndim !== 2 || rawX.shape[0] === 0 || rawX.shape[1] === 0) {
			throw new Error('X must be a non-empty 2D array.');
		}
		this.inputFeatures = rawX.shape[1]!;

		const polyX = this.transformFeatures(rawX);
		this.outputFeatures = polyX.shape[1]!;

		this.linearModel.fitInternal(polyX, y, options);
		return this;
	}

	/**
	 * Predict continuous values for feature matrix `X`.
	 *
	 * @param X - Input features matrix with shape `[nSamples, nInputFeatures]`.
	 * @returns Vector of predicted continuous values with shape `[nSamples]`.
	 * @throws {Error} If the estimator is unfitted or dimensions do not match.
	 * @example
	 * ```ts
	 * const yPred = model.predict([[3]]);
	 * ```
	 */
	predict(X: MatrixLike): NumericTensor {
		if (this.inputFeatures === 0) {
			throw new Error(
				'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
			);
		}
		const rawX = to2DArray(X);
		if (rawX.ndim !== 2 || rawX.shape[1] !== this.inputFeatures) {
			throw new Error(`X must have ${this.inputFeatures} features matching training data.`);
		}
		const polyX = this.transformFeatures(rawX);
		return this.linearModel.predict(polyX);
	}

	/**
	 * Return the coefficient of determination $R^2$ of the prediction.
	 *
	 * @param X - Test samples with shape `[nSamples, nFeatures]`.
	 * @param y - True values for `X`.
	 * @returns The $R^2$ score.
	 * @throws {Error} If the estimator is unfitted.
	 * @example
	 * ```ts
	 * const score = model.score(XTest, yTest);
	 * ```
	 */
	score(X: MatrixLike, y: VectorLike): number {
		if (this.inputFeatures === 0) {
			throw new Error(
				'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
			);
		}
		const polyX = this.transformFeatures(to2DArray(X));
		return this.linearModel.score(polyX, y);
	}

	/**
	 * Return hyperparameters for this estimator.
	 *
	 * @returns Object with configured hyperparameters.
	 */
	getParams(): Record<string, unknown> {
		return {
			...this.linearModel.getParams(),
			degree: this.degree,
			interactionOnly: this.interactionOnly,
			includeBias: this.includeBias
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
			inputFeatures: this.inputFeatures,
			outputFeatures: this.outputFeatures,
			linearState: this.linearModel.toJSON()
		};
	}

	/**
	 * Reconstruct a PolynomialRegression instance from a serialized JSON state.
	 *
	 * @param state - Serialized JSON state produced by `toJSON()`.
	 * @returns A rehydrated PolynomialRegression instance.
	 */
	static fromJSON(state: Record<string, unknown>): PolynomialRegression {
		const params = (state.params ?? {}) as PolynomialRegressionOptions;
		const model = new PolynomialRegression(params);
		model.inputFeatures = (state.inputFeatures as number) ?? 0;
		model.outputFeatures = (state.outputFeatures as number) ?? 0;
		if (state.linearState) {
			const restoredLinear = LinearRegression.fromJSON(
				state.linearState as Record<string, unknown>
			);
			Object.assign(model.linearModel, restoredLinear);
		}
		return model;
	}

	/**
	 * Generate polynomial combinations of features up to specified degree.
	 */
	private transformFeatures(X: NDArrayCore): NDArrayCore {
		return expandPolynomialFeatures(X, this);
	}
}
