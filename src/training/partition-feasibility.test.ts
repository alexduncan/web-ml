import { describe, expect, test } from 'bun:test';
import { TrainingError } from './errors';
import { stratifiedTrainTestSplit } from './partitions';
import {
	checkStratifiedPartition,
	firstClassBelow,
	firstOuterTrainingShortfall,
	foldCountIssue,
	type StratifiedPartitionFeasibility
} from './partition-feasibility';

type Verdict = {
	code?: string;
	parameter?: string;
	classIndex?: number;
	outerFold?: number;
};

const block = (n: number, k: number, f: number) =>
	Math.floor(((f + 1) * n) / k) - Math.floor((f * n) / k);

/** Literal replay of the fixed-CV check sequence (combined condition, then per-group guard). */
function referenceKFold(counts: number[], folds: number): Verdict {
	const rows = counts.reduce((a, b) => a + b, 0);
	if (rows === 0) return { code: 'no-rows' };
	if (!Number.isSafeInteger(folds) || folds < 2)
		return { code: 'invalid-fold-count', parameter: 'folds' };
	if (rows < folds) return { code: 'too-many-folds', parameter: 'folds' };
	for (let c = 0; c < counts.length; c += 1)
		if (counts[c]! > 0 && counts[c]! < folds)
			return { code: 'class-smaller-than-folds', parameter: 'folds', classIndex: c };
	return {};
}

/** Literal replay of the nested check sequence with a fold-block tally. */
function referenceNested(counts: number[], outer: number, inner: number): Verdict {
	const rows = counts.reduce((a, b) => a + b, 0);
	if (rows === 0) return { code: 'no-rows' };
	for (const [name, value] of [
		['outerFolds', outer],
		['innerFolds', inner]
	] as const)
		if (!Number.isSafeInteger(value) || value < 1)
			return { code: 'invalid-fold-count', parameter: name };
	if (outer < 2 || outer > rows)
		return {
			code: outer < 2 ? 'invalid-fold-count' : 'too-many-folds',
			parameter: 'outerFolds'
		};
	if (inner < 2 || inner >= rows)
		return {
			code: inner < 2 ? 'invalid-fold-count' : 'too-many-folds',
			parameter: 'innerFolds'
		};
	for (let c = 0; c < counts.length; c += 1)
		if (counts[c]! < outer)
			return { code: 'class-smaller-than-folds', parameter: 'outerFolds', classIndex: c };
	for (let f = 0; f < outer; f += 1)
		for (let c = 0; c < counts.length; c += 1)
			if (counts[c]! - block(counts[c]!, outer, f) < inner)
				return {
					code: 'class-short-in-outer-training',
					parameter: 'innerFolds',
					classIndex: c,
					outerFold: f
				};
	return {};
}

function verdictOf(result: StratifiedPartitionFeasibility): Verdict {
	if (result.feasible) return {};
	const { code, parameter, classIndex, outerFold } = result.issue;
	const out: Verdict = { code };
	if (parameter !== undefined) out.parameter = parameter;
	if (classIndex !== undefined) out.classIndex = classIndex;
	if (outerFold !== undefined) out.outerFold = outerFold;
	return out;
}

function vectors(maxClasses: number, maxCount: number): number[][] {
	const out: number[][] = [[]];
	let layer: number[][] = [[]];
	for (let length = 1; length <= maxClasses; length += 1) {
		const next: number[][] = [];
		for (const prefix of layer)
			for (let n = 0; n <= maxCount; n += 1) next.push([...prefix, n]);
		out.push(...next);
		layer = next;
	}
	return out;
}

const FOLD_VALUES = [...Array.from({ length: 16 }, (_, i) => i - 1), 2.5, NaN, Infinity];

describe('checkStratifiedPartition worked examples', () => {
	test('k-fold limits and class shortfall for [5, 3]', () => {
		const ok = checkStratifiedPartition([5, 3], { kind: 'k-fold', folds: 3 });
		expect(ok).toEqual({ feasible: true, limits: { kind: 'k-fold', maxFolds: 3 } });
		const bad = checkStratifiedPartition([5, 3], { kind: 'k-fold', folds: 4 });
		expect(bad.feasible).toBe(false);
		if (!bad.feasible) {
			expect(bad.issue).toMatchObject({
				code: 'class-smaller-than-folds',
				parameter: 'folds',
				classIndex: 1
			});
			expect(bad.limits).toEqual({ kind: 'k-fold', maxFolds: 3 });
		}
	});

	test('nested limits for [5, 3] and [6, 6]', () => {
		const a = checkStratifiedPartition([5, 3], {
			kind: 'nested',
			outerFolds: 3,
			innerFolds: 2
		});
		expect(a.limits).toEqual({
			kind: 'nested',
			maxOuterFolds: 3,
			maxInnerFolds: 2,
			maxEqualFolds: null
		});
		expect(a.feasible).toBe(true);
		const b = checkStratifiedPartition([6, 6], {
			kind: 'nested',
			outerFolds: 4,
			innerFolds: 4
		});
		expect(b.feasible).toBe(true);
		expect(b.limits).toMatchObject({ maxEqualFolds: 4 });
		const c = checkStratifiedPartition([6, 6], {
			kind: 'nested',
			outerFolds: 5,
			innerFolds: 5
		});
		expect(verdictOf(c)).toMatchObject({ code: 'class-short-in-outer-training' });
	});

	test('zero-count classes: ignored by k-fold, rejected by nested', () => {
		expect(checkStratifiedPartition([0, 4, 4], { kind: 'k-fold', folds: 4 }).feasible).toBe(
			true
		);
		const nested = checkStratifiedPartition([0, 4, 4], {
			kind: 'nested',
			outerFolds: 2,
			innerFolds: 2
		});
		expect(verdictOf(nested)).toEqual({
			code: 'class-smaller-than-folds',
			parameter: 'outerFolds',
			classIndex: 0
		});
	});

	test('nested outerFolds 1 / innerFolds 0 reports innerFolds first', () => {
		const result = checkStratifiedPartition([6, 6], {
			kind: 'nested',
			outerFolds: 1,
			innerFolds: 0
		});
		expect(verdictOf(result)).toEqual({ code: 'invalid-fold-count', parameter: 'innerFolds' });
	});
});

describe('exhaustive equivalence with the replayed entry-point sequence', () => {
	const all = vectors(3, 12);

	test('k-fold', () => {
		for (const counts of all)
			for (const folds of FOLD_VALUES) {
				const actual = checkStratifiedPartition(counts, { kind: 'k-fold', folds });
				expect(verdictOf(actual)).toEqual(referenceKFold(counts, folds));
				const observed = counts.filter((n) => n > 0);
				const min = observed.length ? Math.min(...observed) : 0;
				expect(actual.limits).toEqual({ kind: 'k-fold', maxFolds: min >= 2 ? min : null });
			}
	});

	test('nested', () => {
		for (const counts of all) {
			const rows = counts.reduce((a, b) => a + b, 0);
			const min = counts.length ? Math.min(...counts) : 0;
			let equal: number | null = null;
			for (let k = 2; k <= rows + 1; k += 1)
				if (!referenceNested(counts, k, k).code) equal = k;
			for (const outer of FOLD_VALUES) {
				let maxInner: number | null = null;
				const outerOk =
					rows > 0 &&
					Number.isSafeInteger(outer) &&
					outer >= 2 &&
					outer <= rows &&
					counts.every((n) => n >= outer);
				if (outerOk)
					for (let i = 2; i <= rows; i += 1)
						if (!referenceNested(counts, outer, i).code) maxInner = i;
				for (const inner of FOLD_VALUES) {
					const actual = checkStratifiedPartition(counts, {
						kind: 'nested',
						outerFolds: outer,
						innerFolds: inner
					});
					expect(verdictOf(actual)).toEqual(referenceNested(counts, outer, inner));
					const empty = rows === 0;
					expect(actual.limits).toEqual({
						kind: 'nested',
						maxOuterFolds: !empty && min >= 2 ? min : null,
						maxInnerFolds: maxInner,
						maxEqualFolds: empty ? null : equal
					});
				}
			}
		}
	}, 120_000);
});

describe('firstOuterTrainingShortfall', () => {
	const reference = (sizes: number[], K: number, I: number) => {
		for (let f = 0; f < K; f += 1)
			for (let c = 0; c < sizes.length; c += 1)
				if (sizes[c]! - block(sizes[c]!, K, f) < I) return { classIndex: c, outerFold: f };
		return undefined;
	};
	const list = (sizes: number[]) => sizes.map((count, classIndex) => ({ classIndex, count }));

	test('matches the fold-by-fold reference', () => {
		for (let n = 0; n <= 60; n += 1)
			for (let K = 2; K <= 30; K += 1)
				for (let I = 2; I <= 62; I += 1)
					expect(firstOuterTrainingShortfall(list([n]), K, I)).toEqual(
						reference([n], K, I)
					);
		for (let a = 0; a <= 30; a += 1)
			for (let b = 0; b <= 30; b += 1)
				for (let K = 2; K <= 30; K += 1)
					for (let I = 2; I <= 62; I += 1)
						expect(firstOuterTrainingShortfall(list([a, b]), K, I)).toEqual(
							reference([a, b], K, I)
						);
	}, 120_000);

	test('ties in one fold report the smaller class index', () => {
		expect(firstOuterTrainingShortfall(list([5, 5]), 2, 5)).toEqual({
			classIndex: 0,
			outerFold: 0
		});
	});
});

describe('cost bound', () => {
	const P = (counts: number[], k: number) => counts.every((n) => n - Math.ceil(n / k) >= k);

	test('huge counts return promptly and maxEqualFolds is exact', () => {
		const counts = [2 ** 31, 2 ** 31 - 1];
		for (const folds of [2 ** 15, 2]) {
			const result = checkStratifiedPartition(counts, {
				kind: 'nested',
				outerFolds: folds,
				innerFolds: folds
			});
			if (result.limits.kind !== 'nested') throw new Error('unreachable');
			const k = result.limits.maxEqualFolds!;
			expect(P(counts, k)).toBe(true);
			expect(P(counts, k + 1)).toBe(false);
		}
	});
});

describe('foldCountIssue', () => {
	test('classifies invalid and oversized fold counts', () => {
		for (const value of [2.5, NaN, Infinity, 1, 0, -1])
			expect(foldCountIssue(value, 10)).toBe('invalid-fold-count');
		expect(foldCountIssue(11, 10)).toBe('too-many-folds');
		expect(foldCountIssue(10, 10)).toBeUndefined();
		expect(foldCountIssue(1, 0)).toBe('invalid-fold-count');
		expect(foldCountIssue(5, NaN)).toBeUndefined();
	});

	test('firstClassBelow returns the first offending index', () => {
		expect(firstClassBelow([{ classIndex: 3, count: 1 }], 2)).toBe(3);
		expect(firstClassBelow([{ classIndex: 3, count: 2 }], 2)).toBeUndefined();
	});
});

describe('input validation and purity', () => {
	test('empty and all-zero counts give no-rows with null limits', () => {
		for (const counts of [[], [0, 0]]) {
			expect(
				verdictOf(checkStratifiedPartition(counts, { kind: 'k-fold', folds: 2 }))
			).toEqual({
				code: 'no-rows'
			});
			expect(checkStratifiedPartition(counts, { kind: 'k-fold', folds: 2 }).limits).toEqual({
				kind: 'k-fold',
				maxFolds: null
			});
			expect(
				checkStratifiedPartition(counts, { kind: 'nested', outerFolds: 2, innerFolds: 2 })
					.limits
			).toEqual({
				kind: 'nested',
				maxOuterFolds: null,
				maxInnerFolds: null,
				maxEqualFolds: null
			});
		}
	});

	test('malformed input throws invalid-request', () => {
		const request = { kind: 'k-fold', folds: 2 } as const;
		const bad: unknown[] = [
			[-1],
			[1.5],
			[NaN],
			[2 ** 53],
			[2 ** 31, 2 ** 31],
			'x',
			null,
			{ length: 1 }
		];
		for (const counts of bad) {
			let caught: unknown;
			try {
				checkStratifiedPartition(counts as number[], request);
			} catch (error) {
				caught = error;
			}
			expect(caught).toBeInstanceOf(TrainingError);
			expect((caught as TrainingError).code).toBe('invalid-request');
		}
		for (const badRequest of [null, 3, { kind: 'bogus' }, {}]) {
			expect(() => checkStratifiedPartition([2, 2], badRequest as never)).toThrow(
				TrainingError
			);
		}
	});

	test('does not mutate input and is deterministic', () => {
		const counts = Object.freeze([6, 6, 3]) as readonly number[];
		const request = { kind: 'nested', outerFolds: 3, innerFolds: 2 } as const;
		const first = checkStratifiedPartition(counts, request);
		expect(checkStratifiedPartition(counts, request)).toEqual(first);
		expect([...counts]).toEqual([6, 6, 3]);
	});

	test('runs without Worker and imports only errors at runtime', async () => {
		const original = globalThis.Worker;
		// @ts-expect-error Worker is removed to prove the check needs no worker.
		globalThis.Worker = undefined;
		try {
			expect(globalThis.Worker).toBeUndefined();
			expect(checkStratifiedPartition([4, 4], { kind: 'k-fold', folds: 4 }).feasible).toBe(
				true
			);
		} finally {
			globalThis.Worker = original;
		}
		const source = await Bun.file(
			new URL('./partition-feasibility.ts', import.meta.url)
		).text();
		const imports = [...source.matchAll(/^import\s+(?!type\b)[^;]*from\s+'([^']+)'/gm)].map(
			(match) => match[1]
		);
		expect(imports).toEqual(['./errors']);
	});
});

describe('holdout requests', () => {
	const holdout = (counts: number[], testRatio: number) =>
		checkStratifiedPartition(counts, { kind: 'holdout', testRatio });

	test('worked examples', () => {
		const infeasible = holdout([2, 2], 0.2);
		expect(infeasible.feasible).toBe(false);
		if (!infeasible.feasible) expect(infeasible.issue.code).toBe('test-count-infeasible');
		expect(infeasible.limits).toEqual({
			kind: 'holdout',
			requiredTestCount: 1,
			minTestCount: 2,
			maxTestCount: 2
		});
		expect(verdictOf(holdout([1, 5], 0.3))).toEqual({ code: 'singleton-class', classIndex: 0 });
		expect(holdout([0, 3, 3], 0.5).feasible).toBe(true);
		expect(holdout([10], 0.3)).toEqual({
			feasible: true,
			limits: { kind: 'holdout', requiredTestCount: 3, minTestCount: 3, maxTestCount: 3 }
		});
		for (const ratio of [0, 1, NaN, Infinity, -0.1])
			expect(verdictOf(holdout([10, 10], ratio))).toEqual({
				code: 'invalid-test-ratio',
				parameter: 'testRatio'
			});
	});

	test('empty counts give no-rows with null limits', () => {
		for (const counts of [[], [0, 0]]) {
			expect(verdictOf(holdout(counts, 0.5))).toEqual({ code: 'no-rows' });
			expect(holdout(counts, 0.5).limits).toEqual({
				kind: 'holdout',
				requiredTestCount: null,
				minTestCount: null,
				maxTestCount: null
			});
		}
	});

	test('agrees with stratifiedTrainTestSplit for every small counts vector and ratio', () => {
		const ratios = Array.from({ length: 19 }, (_, i) => (i + 1) * 0.05);
		for (const counts of vectors(3, 10))
			for (const ratio of ratios) {
				const rows = counts.reduce((a, b) => a + b, 0);
				const targets = Float64Array.from(
					counts.flatMap((n, c) => Array<number>(n).fill(c))
				);
				const verdict = holdout(counts, ratio);
				let thrown: unknown;
				let split: ReturnType<typeof stratifiedTrainTestSplit> | undefined;
				try {
					split = stratifiedTrainTestSplit(targets, { testRatio: ratio, randomState: 3 });
				} catch (error) {
					thrown = error;
				}
				if (verdict.feasible) {
					expect(thrown).toBeUndefined();
					if (verdict.limits.kind !== 'holdout') throw new Error('unreachable');
					expect(split!.testIndices.length).toBe(verdict.limits.requiredTestCount!);
					continue;
				}
				expect(thrown).toBeInstanceOf(TrainingError);
				const { issue, limits } = verdict;
				if (limits.kind !== 'holdout') throw new Error('unreachable');
				const expected =
					issue.code === 'no-rows'
						? 'targets must not be empty.'
						: issue.code === 'singleton-class'
							? `Class ${issue.classIndex} has a single row, so it cannot appear on both sides of a split.`
							: `testRatio ${ratio} needs ${limits.requiredTestCount} test rows, but per-class bounds allow only ${limits.minTestCount} to ${limits.maxTestCount}.`;
				expect((thrown as TrainingError).message).toBe(expected);
				expect(rows === 0).toBe(issue.code === 'no-rows');
			}
	}, 120_000);
});
