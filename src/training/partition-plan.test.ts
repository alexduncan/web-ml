import { describe, expect, test } from 'bun:test';
import { fileURLToPath } from 'node:url';
import { transitiveRuntimeImports } from '../../test/module-imports';
import {
	createFoldAssignments,
	createMultiLabelFoldAssignments,
	deriveSeed,
	indicesForFold
} from './fold-assignments';
import { stratifiedTrainTestSplit } from './partitions';
import {
	createPartitionPlan,
	loadPartitionTargets,
	partitionPlanFromAssignments,
	targetDigest,
	validatePartitionPlan,
	type CreatePartitionPlanInput,
	type PartitionAssignmentsInput,
	type PartitionTask
} from './partition-plan';
import type { DatasetProvider } from './types';

function referenceHash(bytes: Iterable<number>): string {
	let hash = 0xcbf29ce484222325n;
	for (const byte of bytes) hash = BigInt.asUintN(64, (hash ^ BigInt(byte)) * 0x100000001b3n);
	return hash.toString(16).padStart(16, '0');
}

function referenceDigest(targets: Float64Array): string {
	const bytes = new Uint8Array(targets.length * 8);
	const view = new DataView(bytes.buffer);
	targets.forEach((value, i) => {
		if (Number.isNaN(value)) view.setBigUint64(i * 8, 0x7ff8000000000000n, true);
		else view.setFloat64(i * 8, value === 0 ? 0 : value, true);
	});
	return `fnv1a64:${referenceHash(bytes)}`;
}

const classTargets = Float64Array.from({ length: 24 }, (_, row) => row % 2);
const regTargets = Float64Array.from({ length: 48 }, (_, index) => index / 4);
const labelTargets = Float64Array.from(
	{ length: 72 },
	(_, index) => (Math.floor(index / 3) >> (index % 3)) & 1
);
const fixtures: readonly { task: PartitionTask; targets: Float64Array; targetCount: number }[] = [
	{ task: 'classification', targets: classTargets, targetCount: 1 },
	{ task: 'regression', targets: regTargets, targetCount: 2 },
	{ task: 'multi-label', targets: labelTargets, targetCount: 3 }
];
const randomState = 42;
const kFold = {
	kind: 'k-fold',
	task: 'classification',
	targets: classTargets,
	folds: 3,
	randomState
} as const;
const nested = {
	kind: 'nested',
	task: 'classification',
	targets: classTargets,
	outerFolds: 3,
	innerFolds: 2,
	randomState
} as const;
const caller = {
	kind: 'k-fold',
	targets: Float64Array.of(0, 0, 1, 1),
	folds: 2,
	assignments: Uint32Array.of(0, 1, 0, 1)
} as const;
const customHoldout = {
	kind: 'holdout',
	targets: caller.targets,
	validationIndices: Uint32Array.of(1, 2)
} as const;

describe('canonical target binding', () => {
	test('matches independent FNV-1a vectors and normalizes signed zero and NaN payloads', () => {
		expect(targetDigest(new Float64Array())).toBe('fnv1a64:cbf29ce484222325');
		const payloads = new Float64Array(2);
		const view = new DataView(payloads.buffer);
		view.setBigUint64(0, 0x7ff8000000000001n, true);
		view.setBigUint64(8, 0x7ff8000000005678n, true);
		expect(Number.isNaN(payloads[0])).toBe(true);
		expect(Number.isNaN(payloads[1])).toBe(true);
		for (const targets of [
			Float64Array.of(0),
			Float64Array.of(-0),
			Float64Array.of(1, 2),
			payloads
		])
			expect(targetDigest(targets)).toBe(referenceDigest(targets));
		expect(targetDigest(Float64Array.of(-0))).toBe(targetDigest(Float64Array.of(0)));
		expect(targetDigest(payloads.subarray(0, 1))).toBe(targetDigest(payloads.subarray(1, 2)));
	});

	test('hashes the version-one key stream in field order', () => {
		const plan = partitionPlanFromAssignments(caller);
		const bytes = new Uint8Array(6 + 4 + 8 + 8 + 4 + 4 * caller.assignments.length);
		bytes.set(new TextEncoder().encode('k-fold'));
		const view = new DataView(bytes.buffer);
		view.setUint32(6, 4, true);
		view.setBigUint64(10, 1n, true);
		view.setBigUint64(18, BigInt(`0x${referenceDigest(caller.targets).slice(8)}`), true);
		view.setUint32(26, 2, true);
		caller.assignments.forEach((assignment, i) => view.setUint32(30 + i * 4, assignment, true));
		expect(plan.partitionKey).toBe(`wmlpk1:${referenceHash(bytes)}`);
	});
});

describe('seeded partition plans', () => {
	for (const fixture of fixtures)
		test(`matches the generators for ${fixture.task}`, () => {
			const { targets, targetCount: width, task } = fixture;
			const sampleCount = targets.length / width;
			const direct = (count: number, seed: number, selected?: Uint32Array) => {
				if (task === 'multi-label') {
					const local = selected
						? Float64Array.from(
								Array.from(selected).flatMap((row) =>
									Array.from(targets.subarray(row * width, (row + 1) * width))
								)
							)
						: targets;
					return createMultiLabelFoldAssignments(local, width, count, seed);
				}
				const labels =
					task === 'classification'
						? selected
							? Array.from(selected, (row) => targets[row]!)
							: Array.from(targets)
						: undefined;
				return createFoldAssignments(selected?.length ?? sampleCount, count, seed, labels);
			};
			const simple = createPartitionPlan({
				...fixture,
				kind: 'k-fold',
				folds: 3,
				randomState
			});
			expect(simple.assignments).toEqual(direct(3, randomState));
			const plan = createPartitionPlan({ ...nested, ...fixture });
			const outer = direct(3, randomState);
			expect(plan.outerAssignments).toEqual(outer);
			for (let fold = 0; fold < plan.outerFolds; fold++)
				expect(plan.innerAssignments[fold]).toEqual(
					direct(
						plan.innerFolds,
						deriveSeed(randomState, fold + 1),
						indicesForFold(outer, fold, false)
					)
				);
			expect(plan.refitAssignments).toEqual(
				direct(plan.innerFolds, deriveSeed(randomState, 4))
			);
			expect(validatePartitionPlan(plan)).toEqual(plan);
		});

	test('uses the stratified holdout test indices', () => {
		const options = { testRatio: 0.25, randomState };
		const plan = createPartitionPlan({ kind: 'holdout', targets: classTargets, ...options });
		expect(plan.validationIndices).toEqual(
			stratifiedTrainTestSplit(classTargets, options).testIndices
		);
		expect(validatePartitionPlan(plan)).toEqual(plan);
	});

	test('keys identify target bindings and score-bearing assignments independently of provenance', () => {
		const plan = createPartitionPlan(nested);
		expect(createPartitionPlan(nested)).toEqual(plan);
		const withoutRefit = createPartitionPlan({ ...nested, refit: false });
		expect(withoutRefit.partitionKey).toBe(plan.partitionKey);
		expect(withoutRefit).not.toHaveProperty('refitAssignments');
		expect(withoutRefit).not.toHaveProperty('refitKey');
		expect(plan.refitAssignments).toBeInstanceOf(Uint32Array);
		expect(plan.refitKey).toMatch(/^wmlpk1:[0-9a-f]{16}$/);
		const fromCaller = partitionPlanFromAssignments({
			...plan,
			targets: classTargets,
			datasetKey: 'example'
		});
		expect(fromCaller.provenance.source).toBe('caller');
		expect(fromCaller.partitionKey).toBe(plan.partitionKey);
		expect(fromCaller).toHaveProperty('refitKey', plan.refitKey);
		const original = createPartitionPlan(kFold);
		const altered = classTargets.slice();
		altered[0] = 1;
		const changed = createPartitionPlan({ ...kFold, targets: altered });
		expect(changed.targets.digest).not.toBe(original.targets.digest);
		expect(changed.partitionKey).not.toBe(original.partitionKey);
		expect(createPartitionPlan({ ...kFold, randomState: 43 }).partitionKey).not.toBe(
			original.partitionKey
		);
	});
});

describe('partition plan validation and ownership', () => {
	const invalidCreate = [
		[{ ...kFold, kind: 'other' }, 'kind must be k-fold, nested or holdout.'],
		[{ ...kFold, task: 'other' }, 'task must be classification, regression or multi-label.'],
		[{ ...kFold, targetCount: 0 }, 'targetCount must be a positive integer.'],
		[{ ...kFold, targetCount: 2 }, 'targetCount must be 1 for classification or holdout.'],
		[
			{ ...kFold, targets: new Uint32Array([0, 1, 0, 1]) },
			'targets must be a Float64Array whose length is a positive multiple of targetCount.'
		],
		[
			{ ...kFold, targets: Float64Array.of(0, 1, 2), task: 'regression', targetCount: 2 },
			'targets must be a Float64Array whose length is a positive multiple of targetCount.'
		],
		[
			{ ...kFold, targets: Float64Array.of(1) },
			'sampleCount must be an integer between 2 and 4294967295.'
		],
		[
			{
				...kFold,
				targets: Object.defineProperty(Float64Array.of(0, 1), 'length', {
					value: 0x1_0000_0000
				})
			},
			'sampleCount must be an integer between 2 and 4294967295.'
		],
		[
			{ ...kFold, targets: Float64Array.of(0, 0.5, 1, 1) },
			'target at row 1 must be a non-negative integer below 2^32.'
		],
		[{ ...kFold, folds: 2.5 }, 'folds must be an integer between 2 and 24.'],
		[{ ...nested, outerFolds: 25 }, 'outerFolds must be an integer between 2 and 24.'],
		[{ ...nested, innerFolds: 1 }, 'innerFolds must be an integer between 2 and 23.'],
		[
			{
				...nested,
				targets: Float64Array.of(0, 1, 2, 3),
				task: 'regression',
				outerFolds: 2,
				innerFolds: 3
			},
			'outer fold 0 leaves 2 training rows, fewer than 3 inner folds.'
		],
		[{ ...nested, datasetKey: '' }, 'datasetKey must contain between 1 and 256 characters.'],
		[
			{ ...nested, datasetKey: 'x'.repeat(257) },
			'datasetKey must contain between 1 and 256 characters.'
		]
	] as const;
	for (const [index, [input, reason]] of invalidCreate.entries())
		test(`rejects invalid seeded input ${index + 1}: ${reason}`, () => {
			expect(() => createPartitionPlan(input as unknown as CreatePartitionPlanInput)).toThrow(
				`createPartitionPlan: ${reason}`
			);
		});

	const seeded = createPartitionPlan(nested);
	const customNested = { ...seeded, targets: classTargets };
	const invalidAssignments = [
		[{ ...caller, kind: 'other' }, 'kind must be k-fold, nested or holdout.'],
		[{ ...caller, assignments: Uint32Array.of(0, 1) }, 'assignments must have 4 entries.'],
		[{ ...caller, assignments: Uint32Array.of(0, 2, 0, 1) }, 'fold id out of range at row 1.'],
		[{ ...caller, assignments: Uint32Array.of(0, 0, 0, 0) }, 'fold 1 is empty.'],
		[{ ...customNested, innerAssignments: [] }, 'innerAssignments must have 3 arrays.'],
		[
			{
				...customNested,
				innerAssignments: [Uint32Array.of(0, 1), ...seeded.innerAssignments.slice(1)]
			},
			'innerAssignments[0] must have 16 entries.'
		],
		[{ ...customNested, refitAssignments: new Uint32Array(24) }, 'fold 1 is empty.'],
		[
			{ ...customHoldout, validationIndices: Uint32Array.of(2, 1) },
			'validationIndices must be strictly ascending.'
		],
		[
			{ ...customHoldout, validationIndices: Uint32Array.of(1, 4) },
			'validation index 4 is out of range.'
		],
		[
			{ ...customHoldout, validationIndices: new Uint32Array() },
			'validationIndices must select at least one row and leave at least one training row.'
		],
		[
			{ ...customHoldout, validationIndices: Uint32Array.of(0, 1, 2, 3) },
			'validationIndices must select at least one row and leave at least one training row.'
		]
	] as const;
	for (const [index, [input, reason]] of invalidAssignments.entries())
		test(`rejects invalid caller assignments ${index + 1}: ${reason}`, () => {
			expect(() =>
				partitionPlanFromAssignments(input as unknown as PartitionAssignmentsInput)
			).toThrow(`partitionPlanFromAssignments: ${reason}`);
		});

	test('retains the original stratification errors', () => {
		expect(() =>
			createPartitionPlan({ ...kFold, targets: Float64Array.of(0, 1, 1, 1) })
		).toThrow('Class 0 needs at least 3 rows for stratified folds.');
		expect(() =>
			createPartitionPlan({
				...kFold,
				targets: Float64Array.of(0, 0, 0, 1),
				task: 'multi-label'
			})
		).toThrow('Label 0 needs at least 3 positive and negative rows.');
		expect(() =>
			createPartitionPlan({
				kind: 'holdout',
				targets: Float64Array.of(0, 1, 1),
				testRatio: 0.5
			})
		).toThrow('Class 0 has a single row, so it cannot appear on both sides of a split.');
	});

	test('snapshots input arrays and freezes the plan containers', () => {
		const source = createPartitionPlan(nested);
		const copy = partitionPlanFromAssignments({ ...source, targets: classTargets });
		expect(copy.kind).toBe('nested');
		if (copy.kind !== 'nested') throw new Error('expected nested plan');
		expect(Object.isFrozen(copy)).toBe(true);
		expect(Object.isFrozen(copy.targets)).toBe(true);
		expect(Object.isFrozen(copy.provenance)).toBe(true);
		expect(Object.isFrozen(copy.innerAssignments)).toBe(true);
		source.outerAssignments.fill(0);
		source.innerAssignments[0]!.fill(0);
		source.refitAssignments!.fill(0);
		expect(validatePartitionPlan(copy)).toEqual(copy);
	});

	test.each(['outer', 'inner', 'refit'] as const)(
		'rejects key tampering of the %s assignment',
		(part) => {
			const plan = createPartitionPlan(nested);
			const arrays = {
				outer: plan.outerAssignments,
				inner: plan.innerAssignments[0]!,
				refit: plan.refitAssignments!
			};
			const array = arrays[part];
			const other = array.findIndex((value) => value !== array[0]);
			[array[0], array[other]] = [array[other]!, array[0]!];
			const key = part === 'refit' ? 'refitKey' : 'partitionKey';
			expect(() => validatePartitionPlan(plan)).toThrow(
				`Invalid partition plan: ${key} does not match its contents.`
			);
		}
	);

	test('keeps the partition-plan module graph page-safe', () => {
		const entry = new URL('./partition-plan.ts', import.meta.url);
		const allowed = new Set(
			[
				'partition-plan',
				'fold-assignments',
				'partitions',
				'partition-feasibility',
				'errors'
			].map((name) => fileURLToPath(new URL(`./${name}.ts`, import.meta.url)))
		);
		const dependencies = transitiveRuntimeImports(entry);
		expect(dependencies).toContain(
			fileURLToPath(new URL('./fold-assignments.ts', import.meta.url))
		);
		expect(dependencies.filter((dependency) => !allowed.has(dependency))).toEqual([]);
	});
});

test('loads provider targets in row order and forwards the signal', async () => {
	const controller = new AbortController();
	const provider: DatasetProvider = {
		sampleCount: 3,
		featureCount: 2,
		targetCount: 2,
		async load(features, targets, signal) {
			expect(features).toHaveLength(6);
			expect(targets).toHaveLength(6);
			expect(signal).toBe(controller.signal);
			targets!.set([0, 1, 1, 0, 1, 1]);
		}
	};
	expect(await loadPartitionTargets(provider, { signal: controller.signal })).toEqual(
		Float64Array.of(0, 1, 1, 0, 1, 1)
	);
	controller.abort();
	await expect(
		loadPartitionTargets(provider, { signal: controller.signal })
	).rejects.toMatchObject({
		name: 'AbortError'
	});
});
