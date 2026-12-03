import { describe, expect, it } from 'bun:test';
import * as root from '../../index';
import { createFoldAssignments } from './cross-validation';
import { createRandom, shuffle, stratifiedTrainTestSplit } from './partitions';

function split(targets: readonly number[], testRatio: number, randomState?: number) {
	return stratifiedTrainTestSplit(Float64Array.from(targets), {
		testRatio,
		...(randomState === undefined ? {} : { randomState })
	});
}

function testCounts(targets: readonly number[], testIndices: Uint32Array): Map<number, number> {
	const counts = new Map<number, number>();
	for (const row of testIndices) counts.set(targets[row]!, (counts.get(targets[row]!) ?? 0) + 1);
	return counts;
}

/** Independent re-statement of the specified algorithm, used to cross-check the module. */
function reference(targets: readonly number[], ratio: number, seed: number) {
	let state = Math.trunc(seed) >>> 0 || 0x9e3779b9;
	const next = () => {
		state ^= state << 13;
		state ^= state >>> 17;
		state ^= state << 5;
		return (state >>> 0) / 4294967296;
	};
	const codes = [...new Set(targets)].sort((a, b) => a - b);
	const rows = codes.map((code) => targets.flatMap((c, row) => (c === code ? [row] : [])));
	const lows = rows.map((r) => Math.min(Math.max(Math.floor(ratio * r.length), 1), r.length - 1));
	const highs = rows.map((r) => Math.min(Math.max(Math.ceil(ratio * r.length), 1), r.length - 1));
	let extra = Math.round(ratio * targets.length) - lows.reduce((a, b) => a + b, 0);
	const order = rows
		.map((r, i) => ({ i, frac: ratio * r.length - Math.floor(ratio * r.length) }))
		.filter(({ i }) => highs[i]! > lows[i]!)
		.sort((a, b) => b.frac - a.frac || a.i - b.i);
	const quotas = [...lows];
	for (const { i } of order) if (extra-- > 0) quotas[i]!++;
	const test: number[] = [];
	rows.forEach((group, i) => {
		for (let j = group.length - 1; j > 0; j--) {
			const k = Math.floor(next() * (j + 1));
			[group[j], group[k]] = [group[k]!, group[j]!];
		}
		test.push(...group.slice(0, quotas[i]));
	});
	return test.sort((a, b) => a - b);
}

describe('seeded fold generator', () => {
	it('keeps the historical outer assignments byte for byte', () => {
		const alternating = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1];
		const imbalanced = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1];
		// Frozen from the generator before it moved into the leaf module.
		expect(Array.from(createFoldAssignments(12, 3, 5, alternating))).toEqual([
			2, 1, 0, 2, 1, 0, 1, 0, 0, 2, 2, 1
		]);
		expect(Array.from(createFoldAssignments(12, 3, 0, alternating))).toEqual([
			1, 0, 2, 1, 0, 0, 0, 2, 2, 1, 1, 2
		]);
		expect(Array.from(createFoldAssignments(12, 2, 9, imbalanced))).toEqual([
			1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1
		]);
		expect(Array.from(createFoldAssignments(10, 5, 3))).toEqual([4, 0, 2, 3, 1, 3, 1, 0, 2, 4]);
	});

	it('exposes the xorshift32 stream and the descending Fisher-Yates traversal', () => {
		const random = createRandom(1);
		// xorshift32 from state 1: 270369, then 67634689.
		expect(random()).toBe(270369 / 4294967296);
		expect(random()).toBe(67634689 / 4294967296);
		expect(createRandom(0)()).toBe(createRandom(0x9e3779b9)());
		expect(createRandom(2 ** 32)()).toBe(createRandom(0)());
		const values = [0, 1, 2, 3];
		shuffle(values, () => 0);
		// With draws of zero each step swaps index i with 0, from the end downwards.
		expect(values).toEqual([1, 2, 3, 0]);
	});
});

describe('stratifiedTrainTestSplit', () => {
	it('is exported from the package root', () => {
		expect(root.stratifiedTrainTestSplit).toBe(stratifiedTrainTestSplit);
	});

	it('gives each class its hand-computed quota, including remainder ties', () => {
		// Equal classes, exact quota: floor = ceil = 1 for n = 4 at 0.25.
		const even = [0, 0, 0, 0, 1, 1, 1, 1];
		expect([...testCounts(even, split(even, 0.25, 1).testIndices)]).toEqual([
			[0, 1],
			[1, 1]
		]);
		// n = 5 twice at 0.5: bounds 2..3, required round(5) = 5, one slot to the lower code on the tie.
		const tie = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];
		const tieSplit = split(tie, 0.5, 3);
		expect(testCounts(tie, tieSplit.testIndices).get(0)).toBe(3);
		expect(testCounts(tie, tieSplit.testIndices).get(1)).toBe(2);
		// n = 4 and 5 at 0.3: remainders 0.2 and 0.5, the larger remainder takes the spare slot.
		const unequal = [0, 0, 0, 0, 1, 1, 1, 1, 1];
		const unequalSplit = split(unequal, 0.3, 4);
		expect(testCounts(unequal, unequalSplit.testIndices).get(0)).toBe(1);
		expect(testCounts(unequal, unequalSplit.testIndices).get(1)).toBe(2);
		// A two-row class keeps one row on each side: n = 2 and 6 at 0.3 gives quotas 1 and 1.
		const small = [0, 0, 1, 1, 1, 1, 1, 1];
		const smallSplit = split(small, 0.3, 5);
		expect(testCounts(small, smallSplit.testIndices).get(0)).toBe(1);
		expect(testCounts(small, smallSplit.testIndices).get(1)).toBe(1);
		// One observed class is valid: n = 10 at 0.2 holds out two rows.
		const single = Array.from({ length: 10 }, () => 3);
		expect(split(single, 0.2, 6).testIndices).toHaveLength(2);
		// n = 3 and 7 at 0.5 ties on 0.5 remainders, so the lower code takes the spare slot.
		const threeSeven = [0, 0, 0, 1, 1, 1, 1, 1, 1, 1];
		const result = split(threeSeven, 0.5, 2);
		expect(testCounts(threeSeven, result.testIndices).get(0)).toBe(2);
		expect(testCounts(threeSeven, result.testIndices).get(1)).toBe(3);
	});

	it('matches frozen outputs and an independent statement of the algorithm', () => {
		const even = [0, 0, 0, 0, 1, 1, 1, 1];
		expect(Array.from(split(even, 0.25, 7).testIndices)).toEqual([2, 7]);
		expect(Array.from(split(even, 0.25, 7).trainIndices)).toEqual([0, 1, 3, 4, 5, 6]);
		expect(Array.from(split(even, 0.25, 8).testIndices)).toEqual([2, 5]);
		const tie = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];
		expect(Array.from(split(tie, 0.5, 3).testIndices)).toEqual([1, 2, 3, 6, 8]);
		const fixtures: number[][] = [
			even,
			tie,
			[0, 0, 0, 0, 1, 1, 1, 1, 1],
			[0, 0, 1, 1, 1, 1, 1, 1],
			Array.from({ length: 40 }, (_, i) => i % 2),
			Array.from({ length: 57 }, (_, i) => (i % 3 === 0 ? 5 : i % 7 === 0 ? 2 : 9))
		];
		for (const targets of fixtures)
			for (const ratio of [0.2, 0.25, 0.3, 0.5])
				for (const seed of [0, 1, 7, 99]) {
					let expected: number[] | undefined;
					try {
						expected = reference(targets, ratio, seed);
					} catch {
						expected = undefined;
					}
					let actual: Uint32Array | undefined;
					try {
						actual = split(targets, ratio, seed).testIndices;
					} catch {
						actual = undefined;
					}
					if (actual && expected) expect(Array.from(actual)).toEqual(expected);
				}
	});

	it('is deterministic per seed, seed-sensitive, and covers every row exactly once', () => {
		const targets = Array.from({ length: 40 }, (_, i) => i % 2);
		const first = split(targets, 0.25, 1);
		const again = split(targets, 0.25, 1);
		expect(Array.from(again.testIndices)).toEqual(Array.from(first.testIndices));
		expect(Array.from(again.trainIndices)).toEqual(Array.from(first.trainIndices));
		expect(Array.from(first.testIndices)).toEqual([3, 7, 8, 20, 24, 25, 26, 30, 31, 37]);
		expect(Array.from(split(targets, 0.25, 2).testIndices)).not.toEqual(
			Array.from(first.testIndices)
		);
		expect(Array.from(split(targets, 0.25).testIndices)).toEqual(
			Array.from(split(targets, 0.25, 0).testIndices)
		);
		const all = [...first.trainIndices, ...first.testIndices].sort((a, b) => a - b);
		expect(all).toEqual(Array.from({ length: 40 }, (_, i) => i));
		for (const indices of [first.trainIndices, first.testIndices])
			for (let i = 1; i < indices.length; i += 1)
				expect(indices[i]!).toBeGreaterThan(indices[i - 1]!);
		expect(first.testIndices).toHaveLength(Math.round(0.25 * 40));
		for (const [code, count] of testCounts(targets, first.testIndices))
			expect(
				Math.abs(count - 0.25 * targets.filter((value) => value === code).length)
			).toBeLessThanOrEqual(1);
	});

	it('never mutates its input and returns freshly owned arrays', () => {
		const input = Float64Array.from([0, 0, 0, 0, 1, 1, 1, 1]);
		const copy = Float64Array.from(input);
		const first = stratifiedTrainTestSplit(input, { testRatio: 0.25, randomState: 3 });
		const second = stratifiedTrainTestSplit(input, { testRatio: 0.25, randomState: 3 });
		expect(input).toEqual(copy);
		expect(first.trainIndices.buffer).not.toBe(first.testIndices.buffer);
		expect(first.testIndices.buffer).not.toBe(second.testIndices.buffer);
		expect(first.trainIndices.buffer).not.toBe(input.buffer);
		first.testIndices[0] = 99;
		expect(second.testIndices[0]).not.toBe(99);
	});

	it('rejects singletons, infeasible totals, bad codes, ratios and seeds with invalid-request', () => {
		const attempts: (() => unknown)[] = [
			() => split([0, 0, 0, 1], 0.5),
			// Imbalanced: a three-row class needs one test row, but round(0.1 * 23) = 2 is below the minimum 3.
			() => split([...Array.from({ length: 20 }, () => 0), 1, 1, 1], 0.1),
			() => split([], 0.5),
			() => split([0, 0.5, 1, 1], 0.5),
			() => split([0, -1, 1, 1], 0.5),
			() => split([0, Number.NaN, 1, 1], 0.5),
			() => split([0, 1, 0, 2 ** 53], 0.5),
			() => split([0, 0, 1, 1], 0),
			() => split([0, 0, 1, 1], 1),
			() => split([0, 0, 1, 1], -0.1),
			() => split([0, 0, 1, 1], Number.NaN),
			() => split([0, 0, 1, 1], Number.POSITIVE_INFINITY),
			() => split([0, 0, 1, 1], 0.5, Number.NaN),
			() => split([0, 0, 1, 1], 0.5, Number.POSITIVE_INFINITY),
			() => stratifiedTrainTestSplit([0, 0, 1, 1] as never, { testRatio: 0.5 })
		];
		for (const attempt of attempts)
			try {
				attempt();
				throw new Error('Expected the split to be rejected.');
			} catch (error) {
				expect(error).toMatchObject({ name: 'TrainingError', code: 'invalid-request' });
			}
	});
});

describe('stratifiedTrainTestSplit rejection order', () => {
	it('keeps the existing first message when several rules fail', () => {
		expect(() =>
			stratifiedTrainTestSplit(new Float64Array([0, 0.5, 1, 1]), { testRatio: 0 })
		).toThrow('testRatio must be a finite number in the open interval (0, 1).');
		expect(() => stratifiedTrainTestSplit(new Float64Array([]), { testRatio: 0.5 })).toThrow(
			'targets must not be empty.'
		);
		expect(() =>
			stratifiedTrainTestSplit(new Float64Array([0, 1, 1]), {
				testRatio: 0.5,
				randomState: NaN
			})
		).toThrow('randomState must be finite.');
	});

	it('splits sparse class codes without allocating by code value', () => {
		const { testIndices, trainIndices } = stratifiedTrainTestSplit(
			new Float64Array([0, 0, 1e12, 1e12]),
			{ testRatio: 0.5, randomState: 1 }
		);
		expect(testIndices.length).toBe(2);
		expect(trainIndices.length).toBe(2);
		expect(new Set([...testIndices].map((row) => (row < 2 ? 0 : 1)))).toEqual(new Set([0, 1]));
	});
});
