import { describe, expect, test } from 'bun:test';
import {
	buildNaiveBayesScoring,
	mergeGaussianStatistics,
	scoreNaiveBayesRow
} from './sufficient-statistics';
import { executeWorkerTask } from '../../training/worker-compute';

describe('Gaussian sufficient statistics', () => {
	test('merges Welford shards with empty-side identity and agrees with a stable reference', () => {
		const rows = 151;
		const values = Float64Array.from(
			{ length: rows },
			(_, index) => 1e9 + (((index * 37) % 101) - 50) * 1e-5
		);
		const targets = Float64Array.from({ length: rows }, (_, index) => index % 2);
		const shard = (start: number, end: number) =>
			executeWorkerTask({
				kind: 'naive-bayes-stats',
				algorithm: 'gaussian-nb',
				features: values.slice(start, end),
				targets: targets.slice(start, end),
				rows: end - start,
				columns: 1,
				classCount: 2,
				classOrder: new Uint32Array([0, 1]),
				binarize: null
			});
		const empty = new Float64Array(8);
		const first = shard(0, 47),
			second = shard(47, rows);
		expect(mergeGaussianStatistics(empty, first, 2, 1, 0, 47)).toEqual(first);
		expect(mergeGaussianStatistics(first, empty, 2, 1, 47, 0)).toEqual(first);
		const merged = mergeGaussianStatistics(first, second, 2, 1, 47, rows - 47);
		for (let cls = 0; cls < 2; cls++) {
			const subset = Array.from(values).filter((_value, index) => index % 2 === cls);
			const origin = subset[0]!;
			const mean =
				origin + subset.reduce((sum, value) => sum + (value - origin), 0) / subset.length;
			const variance =
				subset.reduce((sum, value) => sum + (value - mean) ** 2, 0) / subset.length;
			expect(Math.abs(merged[2 + cls]! - mean)).toBeLessThan(3e-7);
			expect(Math.abs(merged[4 + cls]! / subset.length - variance) / variance).toBeLessThan(
				5e-4
			);
		}
	});
});

describe('prequential discrete scores', () => {
	test('handles one active class, zero counts and a zero posterior', () => {
		const oneClass = buildNaiveBayesScoring(
			'multinomial-nb',
			new Float64Array([2, 0, 0, 0, 0, 0]),
			2,
			2,
			2,
			{ alpha: 0 }
		);
		expect(scoreNaiveBayesRow(oneClass, new Float64Array([0, 0]), 0, 2, 0, null)).toBe(0);
		const separate = buildNaiveBayesScoring(
			'multinomial-nb',
			new Float64Array([1, 1, 1, 0, 0, 1]),
			2,
			2,
			2,
			{ alpha: 0 }
		);
		expect(scoreNaiveBayesRow(separate, new Float64Array([0, 1]), 0, 2, 0, null)).toBe(
			Infinity
		);
	});
	test('handles zero smoothing, impossible outcomes and unseen classes', () => {
		const totals = new Float64Array([2, 0, 2, 0]);
		const scoring = buildNaiveBayesScoring('bernoulli-nb', totals, 2, 1, 2, {
			alpha: 0,
			forceAlpha: true
		});
		expect(scoreNaiveBayesRow(scoring, new Float64Array([0]), 0, 1, 0, 0)).toBe(-Infinity);
		expect(scoreNaiveBayesRow(scoring, new Float64Array([1]), 0, 1, 1, 0)).toBeUndefined();
		const smoothed = buildNaiveBayesScoring('bernoulli-nb', totals, 2, 1, 2, {
			alpha: 0,
			forceAlpha: false
		});
		expect(
			Number.isFinite(scoreNaiveBayesRow(smoothed, new Float64Array([0]), 0, 1, 0, 0))
		).toBe(true);
	});
	test('uses uniform active-class fallback for all impossible likelihoods and zero priors', () => {
		const totals = new Float64Array([1, 1, 1, 0, 1, 0]);
		for (const classPrior of [
			[0, 0],
			[2, 4]
		]) {
			const scoring = buildNaiveBayesScoring('multinomial-nb', totals, 2, 2, 2, {
				alpha: 0,
				forceAlpha: true,
				classPrior
			});
			expect(
				scoreNaiveBayesRow(scoring, new Float64Array([0, 1]), 0, 2, 0, null)
			).toBeCloseTo(Math.log(2), 12);
		}
		const scoring = buildNaiveBayesScoring('multinomial-nb', totals, 2, 2, 2, {
			alpha: 0,
			fitPrior: false
		});
		expect(scoreNaiveBayesRow(scoring, new Float64Array([0, 0]), 0, 2, 0, null)).toBeCloseTo(
			Math.log(2),
			12
		);
	});
	test('uses earlier active classes and fitted-state alpha and prior formulas', () => {
		const totals = new Float64Array([2, 1, 2, 0, 0, 2]);
		const scoring = buildNaiveBayesScoring('multinomial-nb', totals, 2, 2, 3, {
			alpha: 1,
			classPrior: [0, 4]
		});
		const score = scoreNaiveBayesRow(scoring, new Float64Array([1, 0]), 0, 2, 0, null)!;
		const trueJll = Math.log(1e-15) + Math.log(3 / 4),
			other = Math.log(4 + 1e-15) + Math.log(1 / 4);
		expect(score).toBeCloseTo(Math.log(Math.exp(trueJll) + Math.exp(other)) - trueJll, 12);
	});
	test('scores a resolved Float64 prior exactly like its array equivalent', () => {
		const totals = Float64Array.of(2, 1, 2, 0, 0, 2);
		const arrayScore = buildNaiveBayesScoring('multinomial-nb', totals, 2, 2, 3, {
			classPrior: [0.2, 0.8]
		});
		const resolvedScore = buildNaiveBayesScoring('multinomial-nb', totals, 2, 2, 3, {
			classPrior: Float64Array.of(0.2, 0.8)
		});
		expect(resolvedScore).toEqual(arrayScore);
		expect(scoreNaiveBayesRow(resolvedScore, Float64Array.of(1, 0), 0, 2, 0, null)).toBe(
			scoreNaiveBayesRow(arrayScore, Float64Array.of(1, 0), 0, 2, 0, null)
		);
	});
});
