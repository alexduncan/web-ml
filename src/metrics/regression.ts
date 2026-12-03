import type { NumericTensorInput } from '../types';
import { evaluateRegressionInternal } from './regression-report';
import type { RegressionMetrics } from './types';

/**
 * Calculates the mean squared error regression loss.
 *
 * $$ \text{MSE}(y, \hat{y}) = \frac{1}{n_{\text{samples}}} \sum_{i=0}^{n_{\text{samples}}-1} (y_i - \hat{y}_i)^2 $$
 *
 * @param yTrue - Ground truth (correct) target values.
 * @param yPred - Estimated target values.
 * @returns A non-negative floating point value (the best value is 0.0).
 * @throws {Error} If `yTrue` and `yPred` have different shapes.
 *
 * @example
 * ```ts
 * const yTrue = [3, -0.5, 2, 7];
 * const yPred = [2.5, 0.0, 2, 8];
 * const mse = meanSquaredError(yTrue, yPred); // 0.375
 * ```
 */
export function meanSquaredError(
	yTrue: readonly number[] | readonly number[][] | NumericTensorInput,
	yPred: readonly number[] | readonly number[][] | NumericTensorInput
): number {
	return report(yTrue, yPred).meanSquaredError;
}

/**
 * Calculates the mean absolute error regression loss.
 *
 * $$ \text{MAE}(y, \hat{y}) = \frac{1}{n_{\text{samples}}} \sum_{i=0}^{n_{\text{samples}}-1} \left| y_i - \hat{y}_i \right| $$
 *
 * @param yTrue - Ground truth (correct) target values.
 * @param yPred - Estimated target values.
 * @returns A non-negative floating point value (the best value is 0.0).
 * @throws {Error} If `yTrue` and `yPred` have different shapes.
 *
 * @example
 * ```ts
 * const yTrue = [3, -0.5, 2, 7];
 * const yPred = [2.5, 0.0, 2, 8];
 * const mae = meanAbsoluteError(yTrue, yPred); // 0.5
 * ```
 */
export function meanAbsoluteError(
	yTrue: readonly number[] | readonly number[][] | NumericTensorInput,
	yPred: readonly number[] | readonly number[][] | NumericTensorInput
): number {
	return report(yTrue, yPred).meanAbsoluteError;
}

/**
 * Calculates the R^2 (coefficient of determination) regression score function.
 *
 * Best possible score is 1.0 and it can be negative (because the model can be arbitrarily worse).
 * For multiple outputs, the score is the uniform mean of each output's R^2 value:
 * $$ R^2_j = 1 - \frac{\sum_{i=1}^{n} (y_{ij} - \hat{y}_{ij})^2}{\sum_{i=1}^{n} (y_{ij} - \bar{y}_j)^2}, \qquad R^2 = \frac{1}{m}\sum_{j=1}^{m} R^2_j $$
 * A constant target column scores 1 when predictions match exactly and 0 otherwise.
 *
 * @param yTrue - Ground truth (correct) target values.
 * @param yPred - Estimated target values.
 * @returns The R^2 score.
 * @throws {Error} If `yTrue` and `yPred` have different shapes.
 *
 * @example
 * ```ts
 * const yTrue = [3, -0.5, 2, 7];
 * const yPred = [2.5, 0.0, 2, 8];
 * const r2 = r2Score(yTrue, yPred); // 0.948...
 * ```
 */
export function r2Score(
	yTrue: readonly number[] | readonly number[][] | NumericTensorInput,
	yPred: readonly number[] | readonly number[][] | NumericTensorInput
): number {
	return report(yTrue, yPred).r2;
}

type MetricArray = readonly number[] | readonly number[][] | NumericTensorInput;
interface MatrixInput {
	values: Float64Array;
	rows: number;
	columns: number;
}
function matrix(input: MetricArray): MatrixInput {
	if ('shape' in input) {
		if (
			(input.ndim !== 1 && input.ndim !== 2) ||
			input.shape.length !== input.ndim ||
			input.shape.some((v) => !Number.isSafeInteger(v) || v <= 0)
		)
			throw new Error('Invalid tensor dimensions.');
		const rows = input.shape[0]!,
			columns = input.ndim === 1 ? 1 : input.shape[1]!;
		if (!Number.isSafeInteger(rows * columns) || input.size !== rows * columns)
			throw new Error('Inconsistent tensor size.');
		const values = new Float64Array(input.size);
		for (let i = 0; i < values.length; i++) {
			const value = input.iget(i);
			if (typeof value !== 'number' && typeof value !== 'bigint')
				throw new Error('Complex values are unsupported.');
			values[i] = Number(value);
		}
		return { values, rows, columns };
	}
	if (!input.length) throw new Error('Inputs must be nonempty.');
	if (Array.isArray(input[0])) {
		const data = input as readonly number[][],
			columns = data[0]!.length;
		if (!columns || data.some((row) => !Array.isArray(row) || row.length !== columns))
			throw new Error('Invalid matrix shape.');
		const values = new Float64Array(data.length * columns);
		for (let row = 0; row < data.length; row++)
			for (let column = 0; column < columns; column++)
				values[row * columns + column] = data[row]![column]!;
		return { values, rows: data.length, columns };
	}
	return {
		values: Float64Array.from(input as readonly number[]),
		rows: input.length,
		columns: 1
	};
}

function report(
	yTrue: MetricArray,
	yPred: MetricArray,
	completeMetrics = false,
	featureCount?: number
): RegressionMetrics {
	const truth = matrix(yTrue),
		pred = matrix(yPred);
	if (truth.rows !== pred.rows || truth.columns !== pred.columns)
		throw new Error('Input shapes must match.');
	return evaluateRegressionInternal({
		yTrue: truth.values,
		yPred: pred.values,
		sampleCount: truth.rows,
		outputCount: truth.columns,
		completeMetrics,
		adjustedR2FeatureCount: featureCount
	});
}

function value(
	metric: { available: true; value: number } | { available: false; reason: string }
): number {
	if (!metric.available) throw new Error(`Metric unavailable: ${metric.reason}.`);
	return metric.value;
}

/** Compute the uniform mean of per-output root mean squared errors.
 *
 * $$ RMSE = m^{-1}\sum_{j=1}^m \sqrt{n^{-1}\sum_{i=1}^n (y_{ij}-\hat y_{ij})^2} $$
 *
 * @param yTrue - Ground-truth values.
 * @param yPred - Predicted values.
 * @returns The root mean squared error.
 * @throws {Error} If the inputs are invalid.
 * @example
 * ```ts
 * rootMeanSquaredError([1, 2], [1, 3]);
 * ```
 */
export function rootMeanSquaredError(yTrue: MetricArray, yPred: MetricArray): number {
	return report(yTrue, yPred).rootMeanSquaredError;
}

/** Compute mean absolute percentage error, skipping zero targets.
 *
 * $$ MAPE = |J|^{-1}\sum_{j\in J}|I_j|^{-1}\sum_{i\in I_j}|(y_{ij}-\hat y_{ij})/y_{ij}| $$
 *
 * Here I_j contains rows with nonzero targets for output j, and J contains outputs with at least one such row.
 * @param yTrue - Ground-truth values.
 * @param yPred - Predicted values.
 * @returns The mean absolute percentage error as a fraction.
 * @throws {Error} If the inputs are invalid or all targets are zero.
 * @example
 * ```ts
 * meanAbsolutePercentageError([1, 2], [1, 3]);
 * ```
 */
export function meanAbsolutePercentageError(yTrue: MetricArray, yPred: MetricArray): number {
	return value(report(yTrue, yPred).meanAbsolutePercentageError);
}

/** Compute median absolute error per output and average uniformly.
 *
 * $$ MedAE = m^{-1}\sum_{j=1}^m \operatorname{median}_i |y_{ij}-\hat y_{ij}| $$
 *
 * @param yTrue - Ground-truth values.
 * @param yPred - Predicted values.
 * @returns The median absolute error.
 * @throws {Error} If the inputs are invalid.
 * @example
 * ```ts
 * medianAbsoluteError([1, 2], [1, 3]);
 * ```
 */
export function medianAbsoluteError(yTrue: MetricArray, yPred: MetricArray): number {
	return value(report(yTrue, yPred, true).medianAbsoluteError);
}

/** Compute explained variance averaged across outputs.
 *
 * $$ EV = m^{-1}\sum_{j=1}^m(1-\operatorname{Var}(y_j-\hat y_j)/\operatorname{Var}(y_j)) $$
 *
 * @param yTrue - Ground-truth values.
 * @param yPred - Predicted values.
 * @returns The explained variance score.
 * @throws {Error} If the inputs are invalid.
 * @example
 * ```ts
 * explainedVarianceScore([1, 2], [1, 3]);
 * ```
 */
export function explainedVarianceScore(yTrue: MetricArray, yPred: MetricArray): number {
	return report(yTrue, yPred).explainedVariance;
}

/** Compute maximum absolute error per output and average uniformly.
 *
 * $$ ME = m^{-1}\sum_{j=1}^m\max_i |y_{ij}-\hat y_{ij}| $$
 *
 * @param yTrue - Ground-truth values.
 * @param yPred - Predicted values.
 * @returns The maximum error.
 * @throws {Error} If the inputs are invalid.
 * @example
 * ```ts
 * maxError([1, 2], [1, 3]);
 * ```
 */
export function maxError(yTrue: MetricArray, yPred: MetricArray): number {
	return report(yTrue, yPred).maxError;
}

/** Compute mean squared logarithmic error, clipping negative predictions to zero.
 *
 * $$ MSLE = m^{-1}\sum_{j=1}^m n^{-1}\sum_{i=1}^n [\log(1+y_{ij})-\log(1+\max(0,\hat y_{ij}))]^2 $$
 *
 * @param yTrue - Non-negative ground-truth values.
 * @param yPred - Predicted values.
 * @returns The mean squared logarithmic error.
 * @throws {Error} If the inputs are invalid or targets are negative.
 * @example
 * ```ts
 * meanSquaredLogarithmicError([1, 2], [1, 3]);
 * ```
 */
export function meanSquaredLogarithmicError(yTrue: MetricArray, yPred: MetricArray): number {
	return value(report(yTrue, yPred).meanSquaredLogarithmicError);
}

/** Compute the uniform mean of per-output root mean squared logarithmic errors.
 *
 * $$ RMSLE = m^{-1}\sum_{j=1}^m \sqrt{n^{-1}\sum_{i=1}^n [\log(1+y_{ij})-\log(1+\max(0,\hat y_{ij}))]^2} $$
 *
 * @param yTrue - Non-negative ground-truth values.
 * @param yPred - Predicted values.
 * @returns The root mean squared logarithmic error.
 * @throws {Error} If the inputs are invalid or targets are negative.
 * @example
 * ```ts
 * rootMeanSquaredLogarithmicError([1, 2], [1, 3]);
 * ```
 */
export function rootMeanSquaredLogarithmicError(yTrue: MetricArray, yPred: MetricArray): number {
	return value(report(yTrue, yPred).rootMeanSquaredLogarithmicError);
}

/** Compute adjusted R² for a single-output model with an intercept.
 *
 * $$ R^2_{adj} = 1-(1-R^2)(n-1)/(n-p-1) $$
 *
 * @param yTrue - Ground-truth values.
 * @param yPred - Predicted values.
 * @param featureCount - Number of predictors `p`, excluding the intercept, as supplied by the caller.
 * @returns The adjusted R² score.
 * @throws {Error} If inputs are invalid or degrees of freedom are insufficient.
 * @example
 * ```ts
 * adjustedR2Score([1, 2, 3], [1, 2, 3], 1);
 * ```
 */
export function adjustedR2Score(
	yTrue: MetricArray,
	yPred: MetricArray,
	featureCount: number
): number {
	return value(report(yTrue, yPred, false, featureCount).adjustedR2);
}
