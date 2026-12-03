import { describe, expect, test } from 'bun:test';
import {
	buildClassifierLevelTable,
	buildRegressorLevelTable,
	classCountSums,
	decodeCategoryBitset,
	encodeCategoryBitset,
	enumerateCategoricalCandidates,
	leftChildClassCounts,
	leftChildRegressionSums,
	leftCodeSet,
	referenceCategoricalGain,
	routeCategorical,
	validateCategoricalCodes
} from './categorical-split';

describe('categorical tree split kernels', () => {
	test('ordered binary and regression searches match exhaustive candidates for seeded tables', () => {
		let seed = 42;
		const next = () => {
			seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
			return seed;
		};
		for (let levels = 2; levels <= 10; levels++) {
			const codes: number[] = [],
				classes: number[] = [],
				targets: number[] = [];
			for (let code = 0; code < levels; code++)
				for (let row = 0, n = 1 + (next() % 6); row < n; row++) {
					codes.push(code);
					classes.push(next() % 2);
					targets.push((next() % 1000) / 17);
				}
			const classifier = buildClassifierLevelTable(codes, classes, [1, 1], 2);
			const regression = buildRegressorLevelTable(codes, targets);
			for (const criterion of ['gini', 'entropy'] as const) {
				const best = (mode: 'ordered' | 'exhaustive') =>
					Math.max(
						...Array.from(enumerateCategoricalCandidates(classifier, mode, 2), (mask) =>
							referenceCategoricalGain(classifier, mask, 2, criterion)
						)
					);
				expect(best('ordered')).toBeCloseTo(best('exhaustive'), 12);
			}
			const best = (mode: 'ordered' | 'exhaustive') =>
				Math.max(
					...Array.from(enumerateCategoricalCandidates(regression, mode, 0), (mask) =>
						referenceCategoricalGain(
							regression,
							mask,
							0,
							'squared_error',
							codes,
							targets
						)
					)
				);
			expect(best('ordered')).toBeCloseTo(best('exhaustive'), 10);
		}
	});

	test('multiclass enumerates canonical exhaustive and one-versus-rest partitions deterministically', () => {
		const values = Array.from({ length: 24 }, (_, i) => i % 8);
		const classes = Array.from({ length: 24 }, (_, i) => Math.floor(i / 8));
		const table = buildClassifierLevelTable(values, classes, [1, 2, 3], 3);
		const masks = Array.from(enumerateCategoricalCandidates(table, 'exhaustive', 3));
		expect(masks.length).toBe(127);
		expect(Array.from(masks[0]!)).toEqual([1, 0, 0, 0, 0, 0, 0, 0]);
		expect(masks.every((m) => m[0] === 1 && m.some((v) => v === 0))).toBe(true);
		for (let bits = 0; bits < 127; bits++) {
			const expected = [1, ...Array.from({ length: 7 }, (_, i) => (bits >>> i) & 1)];
			expect(Array.from(masks[bits]!)).toEqual(expected);
		}
		const tied = Array.from(enumerateCategoricalCandidates(table, 'one-vs-rest', 3));
		expect(Array.from(tied[0]!)).toEqual([1, 0, 0, 0, 0, 0, 0, 0]);
		const twelve = buildClassifierLevelTable(
			Array.from({ length: 36 }, (_, i) => i % 12),
			Array.from({ length: 36 }, (_, i) => Math.floor(i / 12)),
			[1, 1, 1],
			3
		);
		const twelveCandidates = Array.from(
			enumerateCategoricalCandidates(twelve, 'one-vs-rest', 3)
		);
		expect(twelveCandidates).toHaveLength(33);
		for (let c = 0; c < 3; c++)
			for (let n = 1; n < 12; n++)
				expect(Array.from(twelveCandidates[c * 11 + n - 1]!)).toEqual(
					Array.from({ length: 12 }, (_, i) => (i < n ? 1 : 0))
				);
		const varyingCodes: number[] = [];
		const varyingClasses: number[] = [];
		const independentCounts = Array.from({ length: 12 }, (_, level) => [
			1 + (level % 3),
			1 + ((level * 2) % 5),
			1 + ((level * 3) % 7)
		]);
		for (let level = 0; level < 12; level++)
			for (let k = 0; k < 3; k++)
				for (let row = 0; row < independentCounts[level]![k]!; row++) {
					varyingCodes.push(level);
					varyingClasses.push(k);
				}
		const weights = [1, 2, 3];
		const varying = buildClassifierLevelTable(varyingCodes, varyingClasses, weights, 3);
		const candidates = Array.from(enumerateCategoricalCandidates(varying, 'one-vs-rest', 3));
		for (let k = 0; k < 3; k++) {
			const proportion = (level: number) =>
				(independentCounts[level]![k]! * weights[k]!) /
				independentCounts[level]!.reduce((sum, count, c) => sum + count * weights[c]!, 0);
			const order = Array.from({ length: 12 }, (_, i) => i).sort(
				(a, b) => proportion(a) - proportion(b) || a - b
			);
			for (let n = 1; n < 12; n++) {
				const expected = order.slice(0, n).sort((a, b) => a - b);
				expect(Array.from(leftCodeSet(varying, candidates[k * 11 + n - 1]!))).toEqual(
					expected
				);
			}
		}
		const twoPresent = buildClassifierLevelTable(
			values,
			classes.map((v) => (v === 2 ? 1 : v)),
			[1, 1, 1],
			3
		);
		const binary = buildClassifierLevelTable(
			values,
			classes.map((v) => (v === 2 ? 1 : v)),
			[1, 1],
			2
		);
		const best = (t: typeof table, mode: 'ordered' | 'exhaustive', k: number) =>
			Math.max(
				...Array.from(enumerateCategoricalCandidates(t, mode, k), (mask) =>
					referenceCategoricalGain(t, mask, k, 'gini')
				)
			);
		expect(best(twoPresent, 'exhaustive', 3)).toBeCloseTo(best(binary, 'ordered', 2), 12);
	});

	test('validates training codes and routes unknown values right', () => {
		for (const value of [-1, 1.5, 256, NaN]) {
			expect(() => validateCategoricalCodes([0, value], 7)).toThrow('column 7');
			expect(routeCategorical(value, [0, 31, 255])).toBe(false);
		}
		expect(routeCategorical(1, [0, 31, 255])).toBe(false);
		expect(routeCategorical(31, [0, 31, 255])).toBe(true);
	});

	test('level tables and child statistics follow row and class order', () => {
		const values = [3, 1, 3, 2, 1, 2],
			classes = [0, 1, 1, 2, 0, 1];
		const table = buildClassifierLevelTable(values, classes, [1, 2, 4], 3);
		expect(table).toEqual(buildClassifierLevelTable(values, classes, [1, 2, 4], 3));
		expect(Array.from(table.codes)).toEqual([1, 2, 3]);
		expect(Array.from(table.weightedClassCounts!)).toEqual([1, 2, 0, 0, 2, 4, 1, 2, 0]);
		const left = leftChildClassCounts(table, new Uint8Array([1, 0, 1]), 3);
		const right = leftChildClassCounts(table, new Uint8Array([0, 1, 0]), 3);
		expect(Array.from(left, (v, i) => v + right[i]!)).toEqual([2, 3, 1]);
		const counts = [13, 3, 9, 1];
		let entropyTerms = 0;
		for (const c of counts) entropyTerms += c * Math.log2(c);
		expect(classCountSums(counts).entropyTerms).toBe(entropyTerms);
		const reg = buildRegressorLevelTable(values, [1e-4, 2, 3, 4, 5, 6]);
		const mask = new Uint8Array([1, 0, 1]);
		let count = 0,
			sum = 0,
			squareSum = 0,
			yLogYSum = 0;
		for (let i = 0; i < reg.codes.length; i++)
			if (mask[i]) {
				count += reg.rowCounts[i]!;
				sum += reg.targetSums![i]!;
				squareSum += reg.targetSquareSums![i]!;
				yLogYSum += reg.targetYLogYSums![i]!;
			}
		expect(leftChildRegressionSums(reg, mask)).toEqual({ count, sum, squareSum, yLogYSum });
		expect(Array.from(leftCodeSet(reg, mask))).toEqual([1, 3]);
	});

	test('bitsets round trip without changing surrounding words', () => {
		for (const codes of [
			[],
			[0],
			[31, 32],
			[0, 63, 64, 255],
			Array.from({ length: 256 }, (_, i) => i)
		]) {
			const words = new Float64Array(12).fill(-1);
			encodeCategoryBitset(codes, words, 2);
			expect(Array.from(decodeCategoryBitset(words, 2))).toEqual(codes);
			expect(Array.from(words.slice(0, 2))).toEqual([-1, -1]);
			expect(Array.from(words.slice(10))).toEqual([-1, -1]);
			for (const word of words.slice(2, 10))
				expect(Number.isInteger(word) && word >= 0 && word < 2 ** 32).toBe(true);
		}
	});
});
