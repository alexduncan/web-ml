import { describe, expect, test } from 'bun:test';
import {
	classificationDiagnostics,
	regressionDiagnostics,
	MAX_DIAGNOSTIC_CLASSES
} from './diagnostics';

describe('classification diagnostics', () => {
	test('counts binary labels in the supplied order', () => {
		const d = classificationDiagnostics(['z', 'z', 'a', 'a'], ['z', 'a', 'a', 'a'], ['z', 'a']);
		expect([...d.confusionMatrix]).toEqual([1, 1, 0, 2]);
		expect([...d.support]).toEqual([2, 2]);
		expect([...d.predictedCount]).toEqual([1, 3]);
		expect(d.accuracy).toBe(0.75);
		expect(d.precision).toBeCloseTo(5 / 6, 9);
		expect(d.recall).toBeCloseTo(0.75, 9);
		expect(d.f1).toBeCloseTo((2 / 3 + 4 / 5) / 2, 9);
		expect(d.precisionPerClass[1]).toBeCloseTo(2 / 3, 6);
		expect(d.recallPerClass[0]).toBeCloseTo(0.5, 6);
		expect(d.f1PerClass[1]).toBeCloseTo(0.8, 6);
		expect(d.precisionPerClass[0]).toBeCloseTo(1, 6);
		expect(d.recallPerClass[1]).toBeCloseTo(1, 6);
		expect(d.f1PerClass[0]).toBeCloseTo(2 / 3, 6);
		for (let i = 0; i < 2; i++) {
			expect(d.confusionMatrix[i * 2]! + d.confusionMatrix[i * 2 + 1]!).toBe(d.support[i]!);
			expect(d.confusionMatrix[i]! + d.confusionMatrix[2 + i]!).toBe(d.predictedCount[i]!);
		}
		expect(structuredClone(d)).toEqual(d);
	});
	test('handles three classes, unpredicted and absent classes', () => {
		const d = classificationDiagnostics([0, 0, 1], [0, 0, 0], [0, 1, 2]);
		expect([...d.confusionMatrix]).toEqual([2, 0, 0, 1, 0, 0, 0, 0, 0]);
		expect([...d.support]).toEqual([2, 1, 0]);
		expect([...d.predictedCount]).toEqual([3, 0, 0]);
		expect(d.accuracy).toBeCloseTo(2 / 3, 9);
		expect(d.precision).toBeCloseTo(2 / 9, 9);
		expect(d.recall).toBeCloseTo(1 / 3, 9);
		expect(d.f1).toBeCloseTo(0.8 / 3, 9);
		expect([...d.precisionPerClass].slice(1)).toEqual([0, 0]);
		expect([...d.recallPerClass].slice(1)).toEqual([0, 0]);
		expect([...d.f1PerClass].slice(1)).toEqual([0, 0]);
		expect(d.precisionPerClass[0]).toBeCloseTo(2 / 3, 6);
		expect(d.recallPerClass[0]).toBeCloseTo(1, 6);
		expect(d.f1PerClass[0]).toBeCloseTo(0.8, 6);
		for (let i = 0; i < 3; i++) {
			let row = 0,
				column = 0;
			for (let j = 0; j < 3; j++) {
				row += d.confusionMatrix[i * 3 + j]!;
				column += d.confusionMatrix[j * 3 + i]!;
			}
			expect(row).toBe(d.support[i]!);
			expect(column).toBe(d.predictedCount[i]!);
		}
	});
	test('rejects invalid input before matrix allocation', () => {
		expect(() => classificationDiagnostics([], [], [])).toThrow();
		expect(() => classificationDiagnostics([0], [], [0])).toThrow();
		expect(() => classificationDiagnostics([0], [0], [0, 0])).toThrow();
		expect(() => classificationDiagnostics([0], [1], [0])).toThrow();
		expect(() => classificationDiagnostics([0], [0], [0, NaN])).toThrow();
		expect(() =>
			classificationDiagnostics(
				[0],
				[0],
				Array.from({ length: MAX_DIAGNOSTIC_CLASSES + 1 }, (_, i) => i)
			)
		).toThrow(RangeError);
	});
});

describe('regression diagnostics', () => {
	test('returns residuals and aggregate scores', () => {
		const d = regressionDiagnostics([1, 2, 3], [2, 2, 1]);
		expect([...d.residuals]).toEqual([-1, 0, 2]);
		expect(d.meanResidual).toBeCloseTo(1 / 3, 9);
		expect(d.meanSquaredError).toBeCloseTo(5 / 3, 9);
		expect(d.rootMeanSquaredError).toBeCloseTo(Math.sqrt(5 / 3), 9);
		expect(d.meanAbsoluteError).toBe(1);
		expect(d.maxAbsoluteError).toBe(2);
		expect(d.r2).toBe(-1.5);
		expect(structuredClone(d)).toEqual(d);
	});
	test('applies constant-target rule and validates inputs', () => {
		expect(regressionDiagnostics([2, 2], [2, 2]).r2).toBe(1);
		expect(regressionDiagnostics([2, 2], [2, 1]).r2).toBe(0);
		const fractionalTargets = [0.1, 0.1, 0.1];
		expect(regressionDiagnostics(fractionalTargets, fractionalTargets).r2).toBe(1);
		expect(regressionDiagnostics(fractionalTargets, [0.2, 0.2, 0.2]).r2).toBe(0);
		expect(regressionDiagnostics([0, 0], [Number.MIN_VALUE, 0]).r2).toBe(0);
		expect(() => regressionDiagnostics([], [])).toThrow();
		expect(() => regressionDiagnostics([1], [])).toThrow();
		expect(() => regressionDiagnostics([NaN], [1])).toThrow();
		expect(() => regressionDiagnostics([1], [Infinity])).toThrow();
	});
});
