import { describe, expect, it } from 'bun:test';
import { selectSingleLabelScore } from '../metrics/scorers';
import { binaryThresholdScore, selectBinaryDecisionThreshold } from './classification-threshold';
import type { ThresholdTuningScoring } from '../training/types';

describe('binary threshold scoring', () => {
	it('matches the general scorer at every cutoff and under class swaps', () => {
		let seed = 123;
		const random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32;
		const scorers: ThresholdTuningScoring[] = [
			'accuracy',
			'balanced-accuracy',
			'recall-macro',
			'f1',
			'f1-macro',
			'precision-macro',
			'matthews-correlation'
		];
		for (const rare of [false, true]) {
			const truth = Array.from({ length: 50 }, (_, i) =>
				i === 0 || (i > 1 && random() < (rare ? 0.08 : 0.5)) ? 1 : 0
			);
			const probabilities = truth.map(() => Math.floor(random() * 5) / 4);
			for (const cutoff of [0, 0.5, ...probabilities.map((p) => p + Number.EPSILON), 2]) {
				const predicted = probabilities.map((p) => Number(p >= cutoff));
				let tp = 0,
					fp = 0,
					fn = 0;
				for (let i = 0; i < truth.length; i++) {
					if (truth[i] && predicted[i]) tp++;
					else if (predicted[i]) fp++;
					else if (truth[i]) fn++;
				}
				const tn = truth.length - tp - fp - fn;
				for (const scoring of scorers) {
					const score = binaryThresholdScore(scoring, tp, fp, fn, truth.length);
					expect(score).toBeCloseTo(
						selectSingleLabelScore({
							scoring,
							classes: [0, 1],
							truth,
							predicted,
							positiveLabel: 1
						}),
						12
					);
					if (scoring !== 'f1') {
						expect(score).toBeCloseTo(
							binaryThresholdScore(scoring, tn, fn, fp, truth.length),
							12
						);
						expect(score).toBeCloseTo(
							selectSingleLabelScore({
								scoring,
								classes: [0, 1],
								truth,
								predicted,
								positiveLabel: 0
							}),
							12
						);
					}
				}
			}
		}
	});
	it('selects different accuracy and balanced accuracy optima', () => {
		const samples = {
			probabilities: new Float64Array([0.1, 0.2, 0.3, 0.4, 0.35]),
			positiveTargets: new Uint8Array([0, 0, 0, 0, 1])
		};
		const accuracy = selectBinaryDecisionThreshold(samples, 'accuracy');
		const balanced = selectBinaryDecisionThreshold(samples, 'balanced-accuracy');
		expect(balanced.threshold).not.toBe(accuracy.threshold);
		expect(balanced).toEqual(selectBinaryDecisionThreshold(samples, 'recall-macro'));
	});
});
