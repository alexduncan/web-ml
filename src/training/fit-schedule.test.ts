import { describe, expect, test } from 'bun:test';
import { createFoldAssignments, deriveSeed } from './fold-assignments';
import {
	foldSizes,
	holdoutSizes,
	nestedSearchShapes,
	tuningFitCount,
	tuningPlannerFields
} from './fit-schedule';
import { nestedInnerStep, nestedOuterStep, nestedRefitStep } from './partition-plan';
import { stratifiedTrainTestSplit } from './partitions';
import { hyperbandBrackets, plannedTuningEvaluations } from './tuning-schedule';

function mulberry32(seed: number): () => number {
	let state = seed >>> 0;
	return () => {
		state = (state + 0x6d2b79f5) >>> 0;
		let t = state;
		t = Math.imul(t ^ (t >>> 15), t | 1);
		t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

function tally(assignments: Uint32Array, folds: number): number[] {
	const sizes = new Array<number>(folds).fill(0);
	for (const fold of assignments) sizes[fold]!++;
	return sizes;
}

function labelsFor(counts: readonly number[]): number[] {
	return counts.flatMap((count, label) => new Array<number>(count).fill(label));
}

describe('foldSizes', () => {
	test('applies the chunk rule to literal cases', () => {
		expect(foldSizes([10], 3)).toEqual([3, 3, 4]);
		expect(foldSizes([30, 30], 3)).toEqual([20, 20, 20]);
		// 7 rows split 3 + 4 and 5 rows split 2 + 3.
		expect(foldSizes([7, 5], 2)).toEqual([5, 7]);
		expect(foldSizes([0, 4], 2)).toEqual([2, 2]);
	});

	test('equals the per-fold counts of createFoldAssignments for random class counts', () => {
		const random = mulberry32(11);
		for (let round = 0; round < 200; round += 1) {
			const folds = ([2, 3, 5] as const)[round % 3]!;
			const classes = 1 + Math.floor(random() * 6);
			const counts = Array.from(
				{ length: classes },
				() => folds + Math.floor(random() * (61 - folds))
			);
			const labels = labelsFor(counts);
			const expected = foldSizes(counts, folds);
			for (const seed of [0, 7, 123])
				expect(
					tally(createFoldAssignments(labels.length, folds, seed, labels), folds)
				).toEqual(expected);
		}
	});

	test('regression sizes are floor or ceil of n / k and match the generator', () => {
		const random = mulberry32(5);
		for (let round = 0; round < 60; round += 1) {
			const folds = ([2, 3, 5] as const)[round % 3]!;
			const rows = folds + Math.floor(random() * 100);
			const sizes = foldSizes([rows], folds);
			for (const size of sizes)
				expect([Math.floor(rows / folds), Math.ceil(rows / folds)]).toContain(size);
			expect(sizes.reduce((sum, value) => sum + value, 0)).toBe(rows);
			for (const seed of [0, 9, 31])
				expect(tally(createFoldAssignments(rows, folds, seed), folds)).toEqual(sizes);
		}
	});
});

describe('nestedSearchShapes', () => {
	test('literal regression and classifier shapes', () => {
		const regression = nestedSearchShapes(12, 2, 3, true, [12]);
		expect(regression.outer).toEqual([
			{ sampleCount: 6, innerFoldSizes: [2, 2, 2] },
			{ sampleCount: 6, innerFoldSizes: [2, 2, 2] }
		]);
		expect(regression.refit).toEqual({ sampleCount: 12, innerFoldSizes: [4, 4, 4] });
		expect(nestedSearchShapes(12, 2, 3, false, [12]).refit).toBeUndefined();
		const classifier = nestedSearchShapes(40, 2, 2, false, [30, 10]);
		// Outer folds hold 15 + 5 rows each; complements 15 + 5; inner folds split 15 as 7 + 8 and 5 as 2 + 3.
		expect(classifier.outer[0]).toEqual({ sampleCount: 20, innerFoldSizes: [9, 11] });
	});

	test('unknown class sizes give a monotone bound', () => {
		const shapes = nestedSearchShapes(100, 3, 4, true, 'unknown');
		for (const shape of [...shapes.outer, shapes.refit!]) {
			expect(shape.sampleCount).toBe(100);
			expect(shape.innerFoldSizes).toEqual([97, 1, 1, 1]);
		}
	});

	test('equals the tallies of the nested runner steps for random class counts', () => {
		const random = mulberry32(99);
		for (let round = 0; round < 40; round += 1) {
			const classification = round % 2 === 0;
			const outerFolds = 3;
			const innerFolds = round % 4 < 2 ? 2 : 3;
			const classes = classification ? 2 + Math.floor(random() * 3) : 1;
			const counts = Array.from({ length: classes }, () => 24 + Math.floor(random() * 30));
			const rows = counts.reduce((sum, value) => sum + value, 0);
			const targets = Float64Array.from(
				classification ? labelsFor(counts) : Array.from({ length: rows }, () => random())
			);
			const task = classification ? 'classification' : 'regression';
			const shapes = nestedSearchShapes(
				rows,
				outerFolds,
				innerFolds,
				true,
				classification ? counts : [rows]
			);
			for (const seed of [0, 4, 21]) {
				const outer = nestedOuterStep(targets, 1, outerFolds, seed, task);
				for (let fold = 0; fold < outerFolds; fold += 1) {
					const inner = nestedInnerStep(targets, 1, outer, fold, innerFolds, seed, task);
					expect(shapes.outer[fold]!.sampleCount).toBe(inner.length);
					expect(shapes.outer[fold]!.innerFoldSizes).toEqual(tally(inner, innerFolds));
				}
				const refit = nestedRefitStep(targets, 1, outerFolds, innerFolds, seed, task);
				expect(shapes.refit!.sampleCount).toBe(refit.length);
				expect(shapes.refit!.innerFoldSizes).toEqual(tally(refit, innerFolds));
				expect(deriveSeed(seed, outerFolds + 1)).toBe(deriveSeed(seed, outerFolds + 1));
			}
		}
	});
});

describe('holdoutSizes', () => {
	test('literal rounding', () => {
		expect(holdoutSizes(50, 0.3)).toEqual({ trainRows: 35, testRows: 15 });
		expect(holdoutSizes(10, 0.25)).toEqual({ trainRows: 7, testRows: 3 });
		expect(holdoutSizes(7, 0.5)).toEqual({ trainRows: 3, testRows: 4 });
	});

	test('equals the partition sizes of stratifiedTrainTestSplit for feasible vectors', () => {
		const random = mulberry32(2026);
		let feasible = 0;
		while (feasible < 100) {
			const classes = 1 + Math.floor(random() * 5);
			const counts = Array.from({ length: classes }, () => 10 + Math.floor(random() * 40));
			const ratio = 0.15 + random() * 0.35;
			const targets = Float64Array.from(labelsFor(counts));
			let split: ReturnType<typeof stratifiedTrainTestSplit>;
			try {
				split = stratifiedTrainTestSplit(targets, {
					testRatio: ratio,
					randomState: feasible
				});
			} catch {
				continue;
			}
			feasible += 1;
			const sizes = holdoutSizes(targets.length, ratio);
			expect(split.testIndices.length).toBe(sizes.testRows);
			expect(split.trainIndices.length).toBe(sizes.trainRows);
		}
	});
});

describe('tuning fit counts', () => {
	test('Hyperband evaluations equal the rung sizes of hyperbandBrackets', () => {
		expect(plannedTuningEvaluations({ kind: 'hyperband', maxResource: 9, eta: 3 })).toBe(23);
		expect(tuningFitCount({ kind: 'hyperband', maxResource: 9, eta: 3 }, 2)).toBe(23 * 2 + 1);
		expect(tuningFitCount({ kind: 'hyperband', maxResource: 9, eta: 3 }, null)).toBe(23);
		expect(tuningFitCount({ kind: 'random-search', nTrials: 3 }, 3)).toBe(10);
		expect(tuningFitCount({ kind: 'random-search', nTrials: 3 }, null)).toBe(3);
		// maxResource 81, eta 3: brackets 5, 4, 3, 2, 1 with initial 81, 34, 15, 8, 5 trials.
		expect(
			hyperbandBrackets({ kind: 'hyperband', maxResource: 81, eta: 3 }).map(
				(b) => b.initialTrials
			)
		).toEqual([81, 34, 15, 8, 5]);
		// 81+27+9+3+1 + 34+12+4+2 + 15+5+2 + 8+3 + 5 = 121 + 52 + 22 + 11 + 5.
		expect(plannedTuningEvaluations({ kind: 'hyperband', maxResource: 81, eta: 3 })).toBe(211);
		// maxResource 27, minResource 3, eta 2: totalBudget 4 * 27 and brackets 3..0 start with
		// ceil(4 * 2^b / (b + 1)) = 8, 6, 4, 4 trials. Rungs halve with ceil: 8+4+2+1 = 15,
		// 6+3+2 = 11, 4+2 = 6 and 4, so 15 + 11 + 6 + 4 = 36.
		expect(
			plannedTuningEvaluations({ kind: 'hyperband', maxResource: 27, minResource: 3, eta: 2 })
		).toBe(36);
	});

	test('tuningPlannerFields reads counts and folds without rows', () => {
		const rows = { sampleCount: 6 };
		const assignments = new Uint32Array([0, 1, 0, 1, 0, 1]);
		expect(
			tuningPlannerFields({ trainingData: rows, validationData: { sampleCount: 2 } })
		).toEqual({
			crossValidated: false,
			trainingSampleCount: 6,
			validationSampleCount: 2,
			innerFoldAssignments: undefined,
			innerFoldCount: undefined
		});
		expect(
			tuningPlannerFields({
				trainingData: rows,
				innerFoldAssignments: assignments,
				innerFoldCount: 2
			})
		).toEqual({
			crossValidated: true,
			trainingSampleCount: 6,
			validationSampleCount: 0,
			innerFoldAssignments: assignments,
			innerFoldCount: 2
		});
		expect(tuningPlannerFields({ trainingData: rows }).validationSampleCount).toBeUndefined();
	});
});
