import { describe, expect, test } from 'bun:test';
import { evaluateRegression } from './regression-report';
import { regressionDiagnostics } from './diagnostics';
import {
	adjustedR2Score,
	explainedVarianceScore,
	maxError,
	meanAbsoluteError,
	meanAbsolutePercentageError,
	meanSquaredError,
	meanSquaredLogarithmicError,
	medianAbsoluteError,
	r2Score,
	rootMeanSquaredError,
	rootMeanSquaredLogarithmicError
} from './regression';

describe('regression reports', () => {
	test('shares reductions and signed residuals with diagnostics', () => {
		const truth = new Float64Array([1, 2, 3]),
			pred = new Float64Array([2, 2, 1]);
		const result = evaluateRegression({
			yTrue: truth,
			yPred: pred,
			sampleCount: 3,
			outputCount: 1
		});
		const diagnostics = regressionDiagnostics(truth, pred);
		expect(result.meanSquaredError).toBe(diagnostics.meanSquaredError);
		expect(result.rootMeanSquaredError).toBe(diagnostics.rootMeanSquaredError);
		expect(result.meanAbsoluteError).toBe(diagnostics.meanAbsoluteError);
		expect(result.maxError).toBe(diagnostics.maxAbsoluteError);
		expect(result.r2).toBe(diagnostics.r2);
		expect([...diagnostics.residuals]).toEqual([-1, 0, 2]);
		expect(diagnostics.meanResidual).toBeCloseTo(1 / 3, 12);
		expect(result.perOutput).toBeUndefined();
	});
	test('takes square roots before averaging outputs', () => {
		const truth = new Float64Array([0, Math.expm1(2), 0, Math.expm1(2)]),
			pred = new Float64Array([0, 0, 0, 0]);
		const result = evaluateRegression({
			yTrue: truth,
			yPred: pred,
			sampleCount: 2,
			outputCount: 2,
			completeMetrics: true
		});
		expect(
			result.meanSquaredLogarithmicError.available && result.meanSquaredLogarithmicError.value
		).toBeCloseTo(2, 12);
		expect(
			result.rootMeanSquaredLogarithmicError.available &&
				result.rootMeanSquaredLogarithmicError.value
		).toBeCloseTo(1, 12);
		expect([...result.perOutput!.meanSquaredLogarithmicError!]).toEqual([0, 4]);
		expect([...result.perOutput!.rootMeanSquaredLogarithmicError!]).toEqual([0, 2]);
		const rows = [
				[0, Math.expm1(2)],
				[0, Math.expm1(2)]
			],
			zeros = [
				[0, 0],
				[0, 0]
			];
		expect(meanSquaredLogarithmicError(rows, zeros)).toBeCloseTo(2, 12);
		expect(rootMeanSquaredLogarithmicError(rows, zeros)).toBeCloseTo(1, 12);
		const linear = evaluateRegression({
			yTrue: new Float64Array([0, 2, 0, 2]),
			yPred: pred,
			sampleCount: 2,
			outputCount: 2
		});
		expect(linear.meanSquaredError).toBe(2);
		expect(linear.rootMeanSquaredError).toBe(1);
		expect(
			rootMeanSquaredError(
				[
					[0, 2],
					[0, 2]
				],
				zeros
			)
		).toBe(1);
	});
	test('skips zero targets and exposes unavailable domains', () => {
		const rows = [
				[0, 2],
				[0, 4]
			],
			predictions = [
				[1, 1],
				[0, 4]
			];
		const result = evaluateRegression({
			yTrue: new Float64Array([0, 2, 0, 4]),
			yPred: new Float64Array([1, 1, 0, 4]),
			sampleCount: 2,
			outputCount: 2
		});
		expect(result.meanAbsolutePercentageError).toEqual({ available: true, value: 0.25 });
		expect(result.mapeExcludedCount).toBe(2);
		expect([...result.perOutput!.mapeExcludedCount]).toEqual([2, 0]);
		expect([...result.perOutput!.meanAbsolutePercentageError!]).toEqual([NaN, 0.25]);
		expect(meanAbsolutePercentageError(rows, predictions)).toBe(0.25);
		const zero = evaluateRegression({
			yTrue: new Float64Array([0, 0]),
			yPred: new Float64Array([1, -1]),
			sampleCount: 2,
			outputCount: 1
		});
		expect(zero.meanAbsolutePercentageError).toEqual({
			available: false,
			reason: 'all-targets-zero'
		});
		expect(() => meanAbsolutePercentageError([0, 0], [1, 1])).toThrow();
		const negative = evaluateRegression({
			yTrue: new Float64Array([-1, 1]),
			yPred: new Float64Array([0, -1]),
			sampleCount: 2,
			outputCount: 1
		});
		expect(negative.meanSquaredLogarithmicError).toEqual({
			available: false,
			reason: 'negative-targets'
		});
		expect(() => meanSquaredLogarithmicError([-1], [0])).toThrow();
		expect(meanSquaredLogarithmicError([0], [-1])).toBe(0);
	});
	test('detects exact constants and adjusted degrees of freedom', () => {
		const truth = [0.1, 0.1, 0.1],
			zeros = [0, 0, 0];
		expect(r2Score(truth, zeros)).toBe(0);
		expect(r2Score(truth, truth)).toBe(1);
		expect(regressionDiagnostics(truth, zeros).r2).toBe(0);
		expect(regressionDiagnostics(truth, truth).r2).toBe(1);
		expect(
			evaluateRegression({
				yTrue: new Float64Array(truth),
				yPred: new Float64Array(truth),
				sampleCount: 3,
				outputCount: 1
			}).r2
		).toBe(1);
		const result = evaluateRegression({
			yTrue: new Float64Array(truth),
			yPred: new Float64Array(zeros),
			sampleCount: 3,
			outputCount: 1,
			adjustedR2FeatureCount: 2
		});
		expect(result.r2).toBe(0);
		expect(result.explainedVariance).toBe(0);
		expect(result.adjustedR2).toEqual({
			available: false,
			reason: 'insufficient-degrees-of-freedom'
		});
		expect(explainedVarianceScore(truth, truth)).toBe(1);
		expect(r2Score([0.1, 0.1, 0.10000000000000002], zeros)).toBeLessThan(0);
		expect(() => adjustedR2Score(truth, zeros, 2)).toThrow();
	});
	test('supports structural tensors and rejects malformed shapes', () => {
		const tensor = (shape: number[], values: number[]) => ({
			shape,
			ndim: shape.length,
			size: values.length,
			iget: (i: number) => values[i]!
		});
		const truths = [
				[1, 2],
				[3, 4]
			],
			predictions = [
				[2, 2],
				[1, 4]
			],
			t = tensor([2, 2], truths.flat()),
			p = tensor([2, 2], predictions.flat());
		expect(meanSquaredError(t, p)).toBe(1.25);
		expect(rootMeanSquaredError(t, p)).toBeCloseTo(Math.sqrt(2.5) / 2, 12);
		for (const fn of [
			meanSquaredError,
			meanAbsoluteError,
			rootMeanSquaredError,
			meanAbsolutePercentageError,
			medianAbsoluteError,
			explainedVarianceScore,
			maxError,
			meanSquaredLogarithmicError,
			rootMeanSquaredLogarithmicError,
			r2Score
		])
			expect(fn(t, p)).toBeCloseTo(fn(truths, predictions), 12);
		const a = tensor([3], [1, 2, 3]),
			b = tensor([3], [1, 1, 3]);
		expect(adjustedR2Score(a, b, 1)).toBe(adjustedR2Score([1, 2, 3], [1, 1, 3], 1));
		expect(() => meanSquaredError(tensor([2, 2], [1, 2]), p)).toThrow();
		expect(() => meanSquaredError([], [])).toThrow();
		expect(() => meanAbsoluteError([1], [1, 2])).toThrow();
	});
});
