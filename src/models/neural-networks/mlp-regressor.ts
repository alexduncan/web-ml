import { meanSquaredError, r2Score } from '../../metrics';
import type { FitOptions, MatrixLike, Regressor, VectorLike } from '../../types';
import {
	BaseMultilayerPerceptron,
	type BaseMultilayerPerceptronOptions,
	type Matrix
} from './_base';
import { array } from 'numpy-ts/core';
import { multiply, subtract, type NDArrayCore } from 'numpy-ts/core';
import { to2DArray } from '../../core/array-inputs';
import { splitMlpValidationRows } from './validation-split';

/**
 * Configuration options for the MLP Regressor.
 */
export interface MLPRegressorOptions extends BaseMultilayerPerceptronOptions {}

/**
 * Multi-layer Perceptron Regressor (MLP).
 *
 * This model optimizes the squared-error using gradient descent.
 * $$ \text{MSE}(y, \hat{y}) = \frac{1}{n_{\text{samples}}} \sum_{i=0}^{n_{\text{samples}}-1} (y_i - \hat{y}_i)^2 $$
 *
 * @example
 * ```ts
 * import { createTrainingClient } from 'web-ml';
 *
 * const X = [[0, 0], [1, 1]];
 * const y = [0, 1];
 * const run = createTrainingClient().train({
 *   algorithm: 'mlp-regressor', options: { hiddenLayerSizes: [5, 2], maxIter: 1000 },
 *   data: { sampleCount: 2, featureCount: 2, targetCount: 1, batches: (async function* () {
 *     yield { rowCount: 2, features: new Float64Array([0, 0, 1, 1]), targets: new Float64Array(y) };
 *   })() }
 * });
 * const { model } = await run.result;
 * const predictions = model.predict([[2, 2], [-1, -2]]);
 * console.log('R^2 Score:', model.score(X, y));
 * ```
 */
export class MLPRegressor
	extends BaseMultilayerPerceptron
	implements Regressor<MLPRegressorOptions>
{
	protected get outputActivation(): 'identity' {
		return 'identity';
	}

	private singleOutput_ = true;

	constructor(options: MLPRegressorOptions = {}) {
		super(options);
	}

	/**
	 * Fit the model to data matrix X and targets y.
	 *
	 * @param X - The input data matrix with shape `[nSamples, nFeatures]`.
	 * @param y - The target values (real numbers) with shape `[nSamples]`.
	 * @param options - Fit options including optional sample weights.
	 * @returns The fitted model instance.
	 
	 * @internal
*/
	fitInternal(X: MatrixLike, y: VectorLike, options?: FitOptions): this {
		const xMatrix = to2DArray(X);
		const yMatrix = targetToMatrix(y);
		this.singleOutput_ = !('shape' in y);
		if (this.validationFraction === null) return this.fitMatrix(xMatrix, yMatrix);
		const xRows = xMatrix.toArray() as number[][];
		const yRows = yMatrix.toArray() as number[][];
		const split = splitMlpValidationRows({
			task: 'regression',
			rowCount: xRows.length,
			validationFraction: this.validationFraction,
			randomState: this.randomState,
			createError: (message) => new Error(message)
		});
		return this.fitMatrix(
			this.gatherRows(xRows, split.trainIndices),
			this.gatherRows(yRows, split.trainIndices),
			{
				X: this.gatherRows(xRows, split.validationIndices),
				y: this.gatherRows(yRows, split.validationIndices)
			}
		);
	}

	/**
	 * Predict continuous values using the multi-layer perceptron regressor.
	 *
	 * @param X - The input data matrix.
	 * @returns Vector of continuous predicted targets.
	 */
	predict(X: MatrixLike): Matrix {
		return this.predictMatrix(to2DArray(X));
	}

	/**
	 * Return the coefficient of determination $R^2$ of the prediction.
	 *
	 * $$ R^2 = 1 - \frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{\sum_{i=1}^n (y_i - \bar{y})^2} $$
	 *
	 * @param X - The test data matrix.
	 * @param y - The true values for X.
	 * @returns The $R^2$ score.
	 */
	score(X: MatrixLike, y: VectorLike): number {
		const yPred = this.predict(X);
		const yTrue = targetToMatrix(y);
		return r2Score(yTrue, yPred);
	}

	/**
	 * Reconstruct an MLPRegressor from serialized state.
	 *
	 * @param state - Serialized JSON state produced by `toJSON()`.
	 * @returns Rehydrated MLPRegressor instance.
	 */
	static fromJSON(state: Record<string, unknown>): MLPRegressor {
		const params = (state.params ?? {}) as MLPRegressorOptions;
		const model = new MLPRegressor(params);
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
		return model;
	}

	protected override loss(yTrue: Matrix, yPred: Matrix): number {
		return meanSquaredError(yTrue, yPred);
	}

	protected override outputDelta(yTrue: Matrix, yPred: Matrix): Matrix {
		const nSamples = yTrue.shape[0] ?? 1;
		const nOutputs = yTrue.shape[1] ?? 1;
		const scale = 2 / (nSamples * nOutputs);

		return multiply(
			subtract(yPred as NDArrayCore, yTrue as NDArrayCore) as NDArrayCore,
			scale
		) as NDArrayCore;
	}
}

/**
 * Converts a 1D target array to a 2D matrix structure.
 *
 * @param y - The input targets.
 * @returns A numeric tensor representation of the targets.
 */
function targetToMatrix(y: VectorLike): Matrix {
	if (y && typeof y === 'object' && 'shape' in y) {
		return y as Matrix;
	}
	if (y instanceof Float64Array) {
		return array(Array.from(y).map((v) => [v]));
	}
	return array((y as readonly number[]).map((value) => [value]));
}
