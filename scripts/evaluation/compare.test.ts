import { describe, expect, test } from 'bun:test';
import {
	accuracyScore,
	balancedAccuracyScore,
	f1Score,
	logLoss,
	rocAucScore,
	majorityBaseline,
	meanAbsoluteError,
	meanBaseline,
	pairedSummary,
	predictionAgreement,
	probabilityDistance,
	groupWarnings,
	r2Score,
	rootMeanSquaredError,
	subgroupMetrics
} from './compare';
describe('evaluation metrics', () => {
	test('matches hand-derived classification, regression and baseline values', () => {
		const y = [0, 0, 1, 1],
			pred = [0, 1, 1, 1];
		expect(accuracyScore(y, pred)).toBeCloseTo(0.75, 12);
		expect(balancedAccuracyScore(y, pred)).toBeCloseTo(0.75, 12);
		expect(f1Score(y, pred, { average: 'macro' })).toBeCloseTo((2 / 3 + 4 / 5) / 2, 12);
		expect(meanAbsoluteError([1, 2], [2, 4])).toBeCloseTo(1.5, 12);
		expect(rootMeanSquaredError([1, 2], [2, 4])).toBeCloseTo(Math.sqrt(2.5), 12);
		expect(r2Score([1, 2, 3], [1, 2, 3])).toBeCloseTo(1, 12);
		expect(majorityBaseline([1, 1, 0], 2)).toEqual([1, 1]);
		expect(Array.from(meanBaseline([1, 2, 3], 2))).toEqual([2, 2]);
	});
	test('keeps signed paired differences, infinity and incomplete evidence', () => {
		const pairs = [
			{ id: 'a', web: 2, sklearn: 1, n_train: 8, n_test: 2, status: 'pass' },
			{ id: 'b', web: 3, sklearn: 2, n_train: 6, n_test: 4, status: 'warn' }
		];
		const s = pairedSummary(pairs, 0.05);
		expect(s.mean).toBe(1);
		expect(s.corrected?.statistic).toBe('positive-infinity');
		expect(s.test_fraction).toBeCloseTo(0.3, 12);
		expect(s.test_fraction_approximation).toBe(true);
		const partial = pairedSummary([...pairs, { ...pairs[0]!, id: 'c', status: 'error' }], 0.05);
		expect(partial.status).toBe('incomplete');
		expect(partial.corrected).toBeNull();
		expect(partial.bayesian).toBeNull();
		expect(partial.excluded_case_ids).toEqual(['c']);
	});
	test('computes subgroup rates and explicit zero denominators', () => {
		const [a, b] = subgroupMetrics(
			'group',
			['a', 'a', 'a', 'a', 'b'],
			[1, 1, 0, 0, 0],
			[1, 0, 1, 0, 0],
			1,
			'web-ml',
			0.5
		);
		expect(a?.ppr).toBeCloseTo(0.5, 12);
		expect(a?.tpr).toBeCloseTo(0.5, 12);
		expect(a?.fpr).toBeCloseTo(0.5, 12);
		expect(b?.tpr).toBeNull();
		expect(b?.reason).toBe('Zero denominator');
	});
	test('checks probability metrics and group diagnostics', () => {
		expect(logLoss([0, 1], [0.25, 0.75])).toBeCloseTo(-Math.log(0.75), 12);
		expect(rocAucScore([0, 1], new Float64Array([0.25, 0.75]), { labels: [0, 1] })).toBeCloseTo(
			1,
			12
		);
		expect(predictionAgreement([0, 1], [0, 0])).toBe(0.5);
		expect(probabilityDistance([0.2, 0.8], [0.3, 0.7]).mean).toBeCloseTo(0.1, 12);
		const summary = pairedSummary(
			[
				{ id: 'a', web: 0.9, sklearn: 0.8, n_train: 8, n_test: 2, status: 'pass' },
				{ id: 'b', web: 0.9, sklearn: 0.8, n_train: 8, n_test: 2, status: 'pass' }
			],
			0.02
		);
		expect(groupWarnings('accuracy', summary, 0.9, 0.1)).toHaveLength(3);
	});
});
