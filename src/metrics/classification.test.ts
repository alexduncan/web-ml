import { describe, expect, test } from 'bun:test';
import { balancedAccuracyScore, logLoss, recallScore } from './classification';
import { classificationDiagnosticsFromIndices } from './diagnostics';

describe('balancedAccuracyScore', () => {
	test('averages binary sensitivity and specificity', () => {
		expect(balancedAccuracyScore([0, 0, 1, 1], [0, 1, 1, 1])).toBe(0.75);
	});
	test('uses the declared axis including zero-support classes', () => {
		const truth = Object.freeze(['a', 'a', 'b', 'b']);
		const predicted = Object.freeze(['a', 'c', 'a', 'a']);
		const labels = Object.freeze(['a', 'b', 'c']);
		const score = balancedAccuracyScore(truth, predicted, { labels });
		expect(score).toBeCloseTo(
			recallScore(truth, predicted, { average: 'macro', labels: [...labels] }),
			12
		);
		expect(score).toBeCloseTo(
			classificationDiagnosticsFromIndices(
				new Uint32Array([0, 0, 1, 1]),
				new Uint32Array([0, 2, 0, 0]),
				labels
			).recall,
			12
		);
		expect(balancedAccuracyScore(['a', 'b'], ['a', 'b'], { labels })).toBe(2 / 3);
		expect(balancedAccuracyScore(['a', 'a', 'b', 'b'], ['a', 'c', 'b', 'b'])).toBe(0.75);
	});
	test('rejects invalid shapes and axes with plain errors', () => {
		for (const [call, message] of [
			[
				() => balancedAccuracyScore([], []),
				'balancedAccuracyScore requires at least one sample.'
			],
			[
				() => balancedAccuracyScore(['a'], []),
				'yTrue and yPred must contain the same number of samples.'
			],
			[
				() => balancedAccuracyScore(['a'], ['a'], { labels: [] }),
				'Labels must be unique and nonempty.'
			],
			[
				() => balancedAccuracyScore(['a'], ['a'], { labels: ['a', 'a'] }),
				'Labels must be unique and nonempty.'
			]
		] as const) {
			try {
				call();
				throw new Error('expected an error');
			} catch (error) {
				expect(error).toBeInstanceOf(Error);
				expect(error).not.toBeInstanceOf(RangeError);
				expect((error as Error).message).toBe(message);
			}
		}
		expect(() => balancedAccuracyScore([NaN], [0])).toThrow(
			'Numeric class labels must be finite.'
		);
	});
});

describe('logLoss', () => {
	test('normalizes each predicted probability row before scoring', () => {
		const loss = logLoss(
			[0, 1],
			[
				[9, 9],
				[1, 1]
			]
		);
		expect(loss).toBeCloseTo(Math.log(2), 12);
	});

	test('rejects negative, non-finite, and all-zero probability rows', () => {
		expect(() => logLoss([0], [[-1, 2]])).toThrow('finite and non-negative');
		expect(() => logLoss([0], [[0, 0]])).toThrow('positive sum');
		expect(() => logLoss([0], [[Number.POSITIVE_INFINITY, 1]])).toThrow(
			'finite and non-negative'
		);
	});
});
