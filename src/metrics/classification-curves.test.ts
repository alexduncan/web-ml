import { describe, expect, test } from 'bun:test';
import { averagePrecisionScore, rocAucScore } from './ranking';
import {
	rocCurve,
	precisionRecallCurve,
	oneVsRestCurves,
	calibrationCurve,
	confusionMatrix,
	binaryThresholdSweep
} from './classification-curves';

describe('classification curves', () => {
	test('ties, reversed positive labels and scalar parity', () => {
		const y = [0, 1, 0, 1],
			s = new Float64Array([0.2, 0.8, 0.8, 0.8]);
		const roc = rocCurve(y, s);
		const pr = precisionRecallCurve(y, s);
		if ('available' in roc || 'available' in pr) throw new Error('unavailable');
		expect([...roc.thresholds]).toEqual([Infinity, 0.8, 0.2]);
		expect([...roc.tpr]).toEqual([0, 1, 1]);
		expect([...roc.fpr]).toEqual([0, 0.5, 1]);
		expect([...pr.thresholds]).toEqual([0.2, 0.8]);
		expect([...pr.precision]).toEqual([0.5, 2 / 3, 1]);
		expect([...pr.recall]).toEqual([1, 1, 0]);
		const area =
			((roc.fpr[1]! - roc.fpr[0]!) * (roc.tpr[1]! + roc.tpr[0]!)) / 2 +
			((roc.fpr[2]! - roc.fpr[1]!) * (roc.tpr[2]! + roc.tpr[1]!)) / 2;
		expect(area).toBeCloseTo(rocAucScore(y, s, { labels: [0, 1] }));
		expect(pr.precision[1]).toBeCloseTo(averagePrecisionScore(y, s, { labels: [0, 1] }));
		const reversed = rocCurve(y, s, { positiveLabel: 0 });
		if ('available' in reversed) throw new Error('unavailable');
		expect([...reversed.tpr]).toEqual([0, 0.5, 1]);
		expect([...s]).toEqual([0.2, 0.8, 0.8, 0.8]);
	});
	test('one versus rest and calibration', () => {
		const curves = oneVsRestCurves(['a', 'b'], new Float64Array([0.5, 0.5, 0, 0.1, 0.9, 0]), {
			classLabels: ['a', 'b', 'c']
		});
		expect(curves.map((x) => x.label)).toEqual(['a', 'b', 'c']);
		expect(curves[2]!.roc).toEqual({ available: false, reason: 'single-class' });
		const result = calibrationCurve(['a', 'b'], new Float64Array([0.5, 0.5, 0, 0.1, 0.9, 0]), {
			mode: 'top-label',
			classLabels: ['a', 'b', 'c'],
			nBins: 2,
			strategy: 'uniform'
		});
		expect([...result.count]).toEqual([0, 2]);
		expect(Number.isNaN(result.observed[0])).toBe(true);
		expect(result.expectedCalibrationError).toBeCloseTo(0.3);
		expect(calibrationCurve([1, 1], [0, 1], { nBins: 2, strategy: 'uniform' })).toEqual({
			available: false,
			reason: 'single-class'
		});
		for (const [positive, expected] of [
			[1, 1],
			[0, 0]
		] as const) {
			const c = calibrationCurve([1, 1], [0, 1], {
				nBins: 2,
				strategy: 'uniform',
				positiveLabel: positive
			});
			if ('available' in c) throw new Error('unavailable');
			expect([...c.observed]).toEqual([expected, expected]);
		}
		const c = calibrationCurve([1], [1], {
			nBins: 2,
			strategy: 'uniform',
			classLabels: [0, 1]
		});
		if ('available' in c) throw new Error('unavailable');
		expect([...c.count]).toEqual([0, 1]);
		expect(precisionRecallCurve([1, 1], [0, 1], { classLabels: [0, 1] })).toEqual({
			available: false,
			reason: 'single-class'
		});
		expect(averagePrecisionScore([1, 1], new Float64Array([0, 1]), { labels: [0, 1] })).toBe(1);
	});
	test('uses half-open bins at representable boundaries', () => {
		const boundary = 29 / 100;
		const bits = new BigUint64Array(new Float64Array([boundary]).buffer);
		const previous = new Float64Array(new BigUint64Array([bits[0]! - 1n]).buffer)[0]!;
		const next = new Float64Array(new BigUint64Array([bits[0]! + 1n]).buffer)[0]!;
		const result = calibrationCurve([0, 1, 0, 1], [previous, boundary, next, 1], {
			nBins: 100,
			strategy: 'uniform'
		});
		if ('available' in result) throw new Error('unavailable');
		expect(result.count[28]).toBe(1);
		expect(result.count[29]).toBe(2);
		expect(result.count[99]).toBe(1);
	});
	test('thresholds and confusion counts', () => {
		const x = binaryThresholdSweep(
			[0, 1, 0, 1],
			[0.2, 0.8, 0.8, 0.8],
			[Infinity, 0.8, 0.8, -Infinity]
		);
		if ('available' in x) throw new Error('unavailable');
		expect([...x.tp]).toEqual([0, 2, 2, 2]);
		expect([...x.fp]).toEqual([0, 1, 1, 2]);
		expect([...x.tn]).toEqual([2, 1, 1, 0]);
		expect([...x.fn]).toEqual([2, 0, 0, 0]);
		expect([...x.tpr]).toEqual([0, 1, 1, 1]);
		expect([...x.fpr]).toEqual([0, 0.5, 0.5, 1]);
		expect([
			...confusionMatrix([false, 1, '1'], [1, 1, '1'], { classLabels: [false, 1, '1'] })
		]).toEqual([0, 1, 0, 0, 1, 0, 0, 0, 1]);
	});
	test('rejects malformed inputs before unavailability', () => {
		expect(() => rocCurve([], [])).toThrow(RangeError);
		expect(() => rocCurve([1], [NaN])).toThrow(RangeError);
		expect(() => rocCurve([0, 1], [0, Infinity])).toThrow(RangeError);
		expect(() => rocCurve([0, 1], [0])).toThrow(RangeError);
		expect(() => rocCurve([0, 1], [0, 1], { classLabels: [0, 0] })).toThrow(RangeError);
		expect(() => binaryThresholdSweep([1], [0], [NaN])).toThrow(RangeError);
		for (const invalid of [new Uint32Array([1]), { 0: 1, length: 1 }, [1n], new Array(1)]) {
			expect(() => binaryThresholdSweep([1], [0], invalid as unknown as number[])).toThrow(
				RangeError
			);
		}
		expect(() => rocCurve([1], [0], { classLabels: [0, ...new Array(1)] })).toThrow(RangeError);
		const sparseAxis = new Array<number>(2);
		sparseAxis[0] = 1;
		expect(() => rocCurve([1], [0], { classLabels: sparseAxis })).toThrow(RangeError);
		expect(() => calibrationCurve([1], [2], { nBins: 2, strategy: 'uniform' })).toThrow(
			RangeError
		);
		expect(() =>
			calibrationCurve([0, 1], new Float64Array([0.2, 0.2, 0.1, 0.9]), {
				mode: 'top-label',
				classLabels: [0, 1],
				nBins: 2,
				strategy: 'uniform'
			})
		).toThrow(RangeError);
		expect(() => confusionMatrix([0], [2], { classLabels: [0, 1] })).toThrow(RangeError);
	});
	test('preserves threshold order and validates edge cases', () => {
		const result = binaryThresholdSweep([0, 1], [0.5, 0.5], [0.5, Infinity, -Infinity, 0.5]);
		if ('available' in result) throw new Error('unavailable');
		expect([...result.thresholds]).toEqual([0.5, Infinity, -Infinity, 0.5]);
		expect([...result.fnr]).toEqual([0, 1, 0, 0]);
		expect([...result.tnr]).toEqual([0, 1, 0, 0]);
		for (let i = 0; i < result.tp.length; i++) {
			expect(result.tp[i]! + result.fn[i]!).toBe(1);
			expect(result.fp[i]! + result.tn[i]!).toBe(1);
		}
		const empty = binaryThresholdSweep([0, 1], [0, 1], []);
		if ('available' in empty) throw new Error('unavailable');
		expect(empty.thresholds.length).toBe(0);
		expect(() => calibrationCurve([0, 1], [0, 1], { nBins: 0, strategy: 'uniform' })).toThrow(
			RangeError
		);
		expect(() => rocCurve([0, 1, 2], [0, 1, 2])).toThrow(RangeError);
		expect(() => confusionMatrix([0], [0], { classLabels: [] })).toThrow(RangeError);
	});
});
