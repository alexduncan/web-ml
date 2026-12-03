import { array } from 'numpy-ts/core';
import { absolute, square, subtract, type NDArrayCore } from 'numpy-ts/core';
import type {
	MetricValue,
	RegressionEvaluationInput,
	RegressionMetrics,
	RegressionPerOutputMetrics
} from './types';

const available = <T>(value: T): MetricValue<T> => ({ available: true, value });
const unavailable = <T>(
	reason:
		| 'not-requested'
		| 'all-targets-zero'
		| 'negative-targets'
		| 'not-applicable'
		| 'insufficient-degrees-of-freedom'
): MetricValue<T> => ({ available: false, reason });

/**
 * Evaluate row-major regression predictions.
 * @param input - Targets, predictions, dimensions and optional report settings.
 * @returns Uniformly averaged metrics and per-output values where applicable.
 * @throws {Error} If the dimensions, values or feature count are invalid.
 * @example
 * ```ts
 * const result = evaluateRegression({ yTrue: new Float64Array([1, 2]), yPred: new Float64Array([1, 3]), sampleCount: 2, outputCount: 1 });
 * console.log(result.meanSquaredError); // 0.5
 * ```
 */
export function evaluateRegression(input: RegressionEvaluationInput): RegressionMetrics {
	return evaluateRegressionInternal(input);
}

/** @internal */
export function evaluateRegressionInternal(
	input: RegressionEvaluationInput,
	requireMedian = false
): RegressionMetrics {
	const { yTrue, yPred, sampleCount: n, outputCount: m, adjustedR2FeatureCount: p } = input;
	if (
		!Number.isSafeInteger(n) ||
		n < 1 ||
		!Number.isSafeInteger(m) ||
		m < 1 ||
		!Number.isSafeInteger(n * m) ||
		yTrue.length !== n * m ||
		yPred.length !== n * m
	)
		throw new Error('Invalid regression input shape.');
	if (p !== undefined && (!Number.isSafeInteger(p) || p < 0))
		throw new Error('Invalid feature count.');
	for (let i = 0; i < yTrue.length; i++)
		if (!Number.isFinite(yTrue[i]) || !Number.isFinite(yPred[i]))
			throw new Error('Regression inputs must be finite.');
	const mse = new Float64Array(m),
		rmse = new Float64Array(m),
		mae = new Float64Array(m),
		r2 = new Float64Array(m),
		ev = new Float64Array(m),
		max = new Float64Array(m),
		mape = new Float64Array(m),
		msle = new Float64Array(m),
		rmsle = new Float64Array(m),
		median = new Float64Array(m),
		excluded = new Uint32Array(m);
	let anyNegative = false,
		definedMape = 0,
		excludedTotal = 0;
	for (let col = 0; col < m; col++) {
		const firstTruth = yTrue[col]!;
		let mean = 0,
			meanResidual = 0,
			percentage = 0,
			logSquared = 0,
			exact = true,
			constant = true;
		for (let row = 0; row < n; row++) {
			const t = yTrue[row * m + col]!,
				v = yPred[row * m + col]!;
			mean += t;
			meanResidual += t - v;
			if (t !== firstTruth) constant = false;
			if (t !== v) exact = false;
			if (t === 0) excluded[col]!++;
			else percentage += Math.abs((t - v) / t);
			if (t < 0) anyNegative = true;
			else logSquared += (Math.log1p(t) - Math.log1p(Math.max(0, v))) ** 2;
		}
		mean /= n;
		meanResidual /= n;
		excludedTotal += excluded[col]!;
		let sumSquared = 0,
			sumAbsolute = 0,
			targetVariance = 0,
			residualVariance = 0;
		const sorted = input.completeMetrics || requireMedian ? new Float64Array(n) : undefined;
		// Bound element-wise temporaries independently of sample count; only MedAE retains row values.
		for (let start = 0; start < n; start += 256) {
			const count = Math.min(256, n - start),
				truthChunk = new Float64Array(count),
				predChunk = new Float64Array(count);
			for (let i = 0; i < count; i++) {
				truthChunk[i] = yTrue[(start + i) * m + col]!;
				predChunk[i] = yPred[(start + i) * m + col]!;
			}
			const truthArray = array(truthChunk),
				predArray = array(predChunk);
			let residual: NDArrayCore | undefined,
				squared: NDArrayCore | undefined,
				absoluteResidual: NDArrayCore | undefined;
			try {
				residual = subtract(truthArray, predArray) as NDArrayCore;
				squared = square(residual) as NDArrayCore;
				absoluteResidual = absolute(residual) as NDArrayCore;
				for (let i = 0; i < count; i++) {
					const residualValue = Number(residual.iget(i)),
						absoluteValue = Number(absoluteResidual.iget(i));
					sumSquared += Number(squared.iget(i));
					sumAbsolute += absoluteValue;
					targetVariance += (truthChunk[i]! - mean) ** 2;
					residualVariance += (residualValue - meanResidual) ** 2;
					max[col] = Math.max(max[col]!, absoluteValue);
					if (sorted) sorted[start + i] = absoluteValue;
				}
			} finally {
				squared?.dispose();
				absoluteResidual?.dispose();
				residual?.dispose();
				truthArray.dispose();
				predArray.dispose();
			}
		}
		mse[col] = sumSquared / n;
		rmse[col] = Math.sqrt(mse[col]!);
		mae[col] = sumAbsolute / n;
		r2[col] =
			constant || targetVariance === 0 ? (exact ? 1 : 0) : 1 - sumSquared / targetVariance;
		ev[col] =
			constant || targetVariance === 0
				? exact
					? 1
					: 0
				: 1 - residualVariance / targetVariance;
		if (excluded[col] === n) mape[col] = NaN;
		else {
			mape[col] = percentage / (n - excluded[col]!);
			definedMape++;
		}
		msle[col] = logSquared / n;
		rmsle[col] = Math.sqrt(msle[col]!);
		if (sorted) {
			sorted.sort();
			const middle = Math.floor(n / 2);
			median[col] = n % 2 ? sorted[middle]! : (sorted[middle - 1]! + sorted[middle]!) / 2;
		}
	}
	const avg = (values: Float64Array): number => values.reduce((sum, value) => sum + value, 0) / m;
	const float = (values: Float64Array): Float32Array => Float32Array.from(values);
	const meanAbsolutePercentageError = definedMape
		? available(
				mape.reduce((sum, value) => sum + (Number.isNaN(value) ? 0 : value), 0) /
					definedMape
			)
		: unavailable<number>('all-targets-zero');
	const meanSquaredLogarithmicError = anyNegative
		? unavailable<number>('negative-targets')
		: available(avg(msle));
	const rootMeanSquaredLogarithmicError = anyNegative
		? unavailable<number>('negative-targets')
		: available(avg(rmsle));
	const medianAbsoluteError =
		input.completeMetrics || requireMedian
			? available(avg(median))
			: unavailable<number>('not-requested');
	const adjustedR2 =
		p === undefined || m > 1
			? unavailable<number>('not-applicable')
			: n - p - 1 <= 0
				? unavailable<number>('insufficient-degrees-of-freedom')
				: available(1 - ((1 - r2[0]!) * (n - 1)) / (n - p - 1));
	const perOutput: RegressionPerOutputMetrics | undefined =
		m === 1
			? undefined
			: {
					meanSquaredError: float(mse),
					rootMeanSquaredError: float(rmse),
					meanAbsoluteError: float(mae),
					r2: float(r2),
					explainedVariance: float(ev),
					maxError: float(max),
					mapeExcludedCount: excluded,
					...(definedMape ? { meanAbsolutePercentageError: float(mape) } : {}),
					...(!anyNegative
						? {
								meanSquaredLogarithmicError: float(msle),
								rootMeanSquaredLogarithmicError: float(rmsle)
							}
						: {}),
					...(medianAbsoluteError.available ? { medianAbsoluteError: float(median) } : {})
				};
	return {
		task: 'regression',
		sampleCount: n,
		outputCount: m,
		meanSquaredError: avg(mse),
		rootMeanSquaredError: avg(rmse),
		meanAbsoluteError: avg(mae),
		r2: avg(r2),
		explainedVariance: avg(ev),
		maxError: avg(max),
		meanAbsolutePercentageError,
		mapeExcludedCount: excludedTotal,
		meanSquaredLogarithmicError,
		rootMeanSquaredLogarithmicError,
		medianAbsoluteError,
		adjustedR2,
		...(perOutput ? { perOutput } : {})
	};
}
