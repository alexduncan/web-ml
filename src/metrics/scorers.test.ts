import { describe, expect, it } from 'bun:test';
import { selectSingleLabelScore, SCORER_DEFINITIONS } from './scorers';

describe('classification selection', () => {
	it('treats balanced accuracy as macro recall including zero-support classes', () => {
		const input = { classes: ['A', 'B', 'C'], truth: ['A', 'B'], predicted: ['A', 'B'] };
		const canonical = selectSingleLabelScore({ ...input, scoring: 'recall-macro' });
		expect(canonical).toBe(2 / 3);
		expect(selectSingleLabelScore({ ...input, scoring: 'balanced-accuracy' })).toBe(canonical);
	});
	it('reduces configured binary counts without a confusion matrix', () => {
		const input = {
			classes: ['A', 'B'],
			truth: ['A', 'A', 'B', 'B'],
			predicted: ['A', 'B', 'A', 'B']
		};
		for (const scoring of [
			'accuracy',
			'f1',
			'precision',
			'recall',
			'true-negative-rate',
			'false-positive-rate',
			'false-negative-rate',
			'f1-macro',
			'precision-macro',
			'recall-macro'
		] as const)
			expect(selectSingleLabelScore({ ...input, scoring })).toBeCloseTo(0.5);
		expect(selectSingleLabelScore({ ...input, scoring: 'matthews-correlation' })).toBe(0);
	});
	it('scores loss, Brier and ranking using the configured probability axis', () => {
		const input = {
			classes: ['A', 'B'],
			truth: ['A', 'A', 'B', 'B'],
			predicted: ['A', 'B', 'B', 'B'],
			probabilities: new Float64Array([0.9, 0.1, 0.3, 0.7, 0.4, 0.6, 0.1, 0.9])
		};
		expect(selectSingleLabelScore({ ...input, scoring: 'log-loss' })).toBeCloseTo(
			-(Math.log(0.9) + Math.log(0.3) + Math.log(0.6) + Math.log(0.9)) / 4
		);
		expect(selectSingleLabelScore({ ...input, scoring: 'brier-score' })).toBeCloseTo(
			(0.01 + 0.49 + 0.16 + 0.01) / 4
		);
		expect(selectSingleLabelScore({ ...input, scoring: 'roc-auc' })).toBeCloseTo(0.75);
		expect(selectSingleLabelScore({ ...input, scoring: 'average-precision' })).toBeCloseTo(
			5 / 6
		);
		expect(SCORER_DEFINITIONS['false-positive-rate'].direction).toBe('min');
	});
});
