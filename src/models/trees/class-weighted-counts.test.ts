import { expect, test } from 'bun:test';
import {
	classWeightedCounts,
	resolveTreeClassWeights,
	weightedClassifierGain
} from './class-weighted-counts';
import { nodeImpurity } from './node-impurity';

test('resolves balanced and explicit weights on the declared class axis', () => {
	expect(Array.from(resolveTreeClassWeights('balanced', ['a', 'b', 'c'], [6, 0, 2], 8))).toEqual([
		8 / 12,
		1,
		2
	]);
	expect(Array.from(resolveTreeClassWeights('balanced', ['a', 'b'], [6, 2], 8))).toEqual([
		0.6666666666666666, 2
	]);
	expect(Array.from(resolveTreeClassWeights({ b: 3 }, ['a', 'b', 'c'], [6, 0, 2], 8))).toEqual([
		1, 3, 1
	]);
	expect(Array.from(resolveTreeClassWeights(null, ['a', 'b'], [6, 2], 8))).toEqual([1, 1]);
});

test('weighted gains match hand arithmetic and count representations', () => {
	const weights = new Float64Array([0.5, 1, 2]);
	const parent = [6, 0, 2],
		left = [5, 0, 0];
	const gini =
		1 - (3 / 7) ** 2 - (4 / 7) ** 2 - (4.5 / 7) * (1 - (0.5 / 4.5) ** 2 - (4 / 4.5) ** 2);
	const ent = (p: number) => -p * Math.log2(p) - (1 - p) * Math.log2(1 - p);
	const entropy = ent(3 / 7) - (4.5 / 7) * ent(0.5 / 4.5);
	for (const criterion of ['gini', 'entropy', 'log_loss'] as const) {
		const gain = weightedClassifierGain(parent, left, weights, criterion);
		expect(gain).toBeCloseTo(criterion === 'gini' ? gini : entropy, 14);
		expect(
			weightedClassifierGain(
				new Uint32Array(parent),
				new Uint32Array(left),
				weights,
				criterion
			)
		).toBe(gain);
		expect(
			weightedClassifierGain(
				new Float64Array(parent),
				new Float64Array(left),
				weights,
				criterion
			)
		).toBe(gain);
		const unitGain =
			nodeImpurity(parent, 8, criterion) -
			(5 / 8) * nodeImpurity([5, 0, 0], 5, criterion) -
			(3 / 8) * nodeImpurity([1, 0, 2], 3, criterion);
		expect(weightedClassifierGain(parent, left, new Float64Array([1, 1, 1]), criterion)).toBe(
			unitGain
		);
	}
});

test('rejects overflow and retains finite results for extremes and absent classes', () => {
	expect(() => classWeightedCounts([2], new Float64Array([1e308]))).toThrow(
		expect.objectContaining({ code: 'numerical-failure' })
	);
	expect(() => classWeightedCounts([1, 1], new Float64Array([1e308, 1e308]))).toThrow(
		expect.objectContaining({ code: 'numerical-failure' })
	);
	expect(Array.from(classWeightedCounts([1, 0], new Float64Array([1, 1e308])))).toEqual([1, 0]);
	for (const criterion of ['gini', 'entropy', 'log_loss'] as const) {
		expect(
			Number.isFinite(
				weightedClassifierGain(
					[1, 1],
					[1, 0],
					new Float64Array([Number.MIN_VALUE, 1e308]),
					criterion
				)
			)
		).toBe(true);
		expect(
			Number.isFinite(
				weightedClassifierGain(
					[1, 1, 1, 1],
					[1, 1, 0, 0],
					new Float64Array([4e307, 4e307, 4e307, 4e307]),
					criterion
				)
			)
		).toBe(true);
	}
});
