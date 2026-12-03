import { TrainingError } from './errors';
import {
	createFoldAssignments,
	createMultiLabelFoldAssignments,
	deriveSeed,
	indicesForFold
} from './fold-assignments';
import { stratifiedTrainTestSplit } from './partitions';
import type { DatasetProvider } from './types';

const FORMAT = 'web-ml/partition-plan';
const GENERATOR = 'xorshift32-fisher-yates/1';
const MAX_ROWS = 0xffff_ffff;
const DIGEST_PATTERN = /^fnv1a64:[0-9a-f]{16}$/;

/** Shape of a reusable validation partition. */
export type PartitionPlanKind = 'k-fold' | 'nested' | 'holdout';

/** Task used to generate seeded folds. */
export type PartitionTask = 'classification' | 'regression' | 'multi-label';

/** Target width and canonical digest, measured in source-row order. */
export interface PartitionTargetBinding {
	readonly width: number;
	readonly digest: string;
}

/** How the partition assignments were obtained. */
export type PartitionProvenance =
	| {
			readonly source: 'seeded';
			readonly generator: typeof GENERATOR;
			readonly randomState: number;
			readonly task: PartitionTask;
			readonly stratification: 'class' | 'multi-label-iterative' | 'none';
			readonly testRatio?: number;
	  }
	| { readonly source: 'caller' };

/** Fields common to all reusable partition plans. */
export interface PartitionPlanBase {
	readonly format: typeof FORMAT;
	readonly version: 1;
	readonly kind: PartitionPlanKind;
	readonly sampleCount: number;
	readonly targets: PartitionTargetBinding;
	readonly provenance: PartitionProvenance;
	readonly datasetKey?: string;
	readonly partitionKey: string;
}

type Binding = Pick<PartitionPlanBase, 'sampleCount' | 'targets' | 'datasetKey'>;

type KFoldArrays = {
	readonly folds: number;
	readonly assignments: Uint32Array;
};

type NestedArrays = {
	readonly outerFolds: number;
	readonly innerFolds: number;
	readonly outerAssignments: Uint32Array;
	readonly innerAssignments: readonly Uint32Array[];
	readonly refitAssignments?: Uint32Array;
};

type HoldoutArrays = {
	readonly validationIndices: Uint32Array;
};

type PartitionArrays =
	| ({ readonly kind: 'k-fold' } & KFoldArrays)
	| ({ readonly kind: 'nested' } & NestedArrays)
	| ({ readonly kind: 'holdout' } & HoldoutArrays);

/** One validation fold ID per source row. Treat the owned assignments as read-only. */
export interface KFoldPartitionPlan extends PartitionPlanBase, KFoldArrays {
	readonly kind: 'k-fold';
}

/** Outer folds and inner assignments over each ascending outer-training complement. */
export interface NestedPartitionPlan extends PartitionPlanBase, NestedArrays {
	readonly kind: 'nested';
	readonly refitKey?: string;
}

/** One ascending array of held-out source rows. */
export interface HoldoutPartitionPlan extends PartitionPlanBase, HoldoutArrays {
	readonly kind: 'holdout';
}

/** A reusable partition bound to the source dataset's targets. */
export type PartitionPlan = KFoldPartitionPlan | NestedPartitionPlan | HoldoutPartitionPlan;

/** Targets in source-row order, with an optional label for the dataset. */
export interface PartitionTargetsInput {
	readonly targets: Float64Array;
	readonly targetCount?: number;
	readonly datasetKey?: string;
}

/** Options for generating a seeded partition plan. */
export type CreatePartitionPlanInput = PartitionTargetsInput &
	(
		| {
				readonly kind: 'k-fold';
				readonly task: PartitionTask;
				readonly folds: number;
				readonly randomState?: number;
		  }
		| {
				readonly kind: 'nested';
				readonly task: PartitionTask;
				readonly outerFolds: number;
				readonly innerFolds: number;
				readonly refit?: boolean;
				readonly randomState?: number;
		  }
		| {
				readonly kind: 'holdout';
				readonly testRatio: number;
				readonly randomState?: number;
		  }
	);

/** Explicit partition assignments with the targets to which they apply. */
export type PartitionAssignmentsInput = PartitionTargetsInput & PartitionArrays;

type Reject = (reason: string) => never;

function rejectWith(prefix: string): Reject {
	return (reason) => {
		throw new TrainingError('invalid-request', `${prefix}: ${reason}`);
	};
}

const invalidPlan = rejectWith('Invalid partition plan');

function isRecord(value: unknown): value is Record<string, unknown> {
	return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function isKind(value: unknown): value is PartitionPlanKind {
	return value === 'k-fold' || value === 'nested' || value === 'holdout';
}

function isTask(value: unknown): value is PartitionTask {
	return value === 'classification' || value === 'regression' || value === 'multi-label';
}

function stratification(task: PartitionTask): 'class' | 'multi-label-iterative' | 'none' {
	switch (task) {
		case 'classification':
			return 'class';
		case 'multi-label':
			return 'multi-label-iterative';
		case 'regression':
			return 'none';
	}
}

function checkedDatasetKey(value: unknown, reject: Reject): string | undefined {
	if (value === undefined) return undefined;
	if (typeof value !== 'string' || value.length < 1 || value.length > 256)
		return reject('datasetKey must contain between 1 and 256 characters.');
	return value;
}

function checkedSampleCount(value: unknown, reject: Reject): number {
	if (typeof value !== 'number' || !Number.isInteger(value) || value < 2 || value > MAX_ROWS)
		return reject(`sampleCount must be an integer between 2 and ${MAX_ROWS}.`);
	return value;
}

function checkedWidth(value: unknown, singleTarget: boolean, reject: Reject): number {
	if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 1)
		return reject('targetCount must be a positive integer.');
	if (singleTarget && value !== 1)
		return reject('targetCount must be 1 for classification or holdout.');
	return value;
}

function checkedFoldCount(value: unknown, name: string, maximum: number, reject: Reject): number {
	if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 2 || value > maximum)
		return reject(`${name} must be an integer between 2 and ${maximum}.`);
	return value;
}

function bindInput(input: PartitionTargetsInput, singleTarget: boolean, reject: Reject): Binding {
	const width = checkedWidth(
		input.targetCount === undefined ? 1 : input.targetCount,
		singleTarget,
		reject
	);
	const { targets } = input;
	if (!(targets instanceof Float64Array) || targets.length === 0 || targets.length % width !== 0)
		return reject(
			'targets must be a Float64Array whose length is a positive multiple of targetCount.'
		);
	const sampleCount = checkedSampleCount(targets.length / width, reject);
	if (singleTarget)
		for (let row = 0; row < targets.length; row++) {
			const target = targets[row]!;
			if (!Number.isInteger(target) || target < 0 || target > MAX_ROWS)
				return reject(`target at row ${row} must be a non-negative integer below 2^32.`);
		}
	const datasetKey = checkedDatasetKey(input.datasetKey, reject);
	return {
		sampleCount,
		targets: { width, digest: targetDigest(targets) },
		...(datasetKey === undefined ? {} : { datasetKey })
	};
}

/** @internal */
export function kFoldStep(
	targets: Float64Array,
	width: number,
	folds: number,
	seed: number,
	task: PartitionTask
): Uint32Array {
	return task === 'multi-label'
		? createMultiLabelFoldAssignments(targets, width, folds, seed)
		: createFoldAssignments(
				targets.length / width,
				folds,
				seed,
				task === 'classification' ? Array.from(targets) : undefined
			);
}

/** @internal */
export function nestedOuterStep(
	targets: Float64Array,
	width: number,
	outerFolds: number,
	seed: number,
	task: PartitionTask
): Uint32Array {
	return kFoldStep(targets, width, outerFolds, seed, task);
}

/**
 * Copy selected row-major targets in the order of the supplied indices.
 * @internal
 */
export function gatherPartitionTargets(
	source: Float64Array,
	width: number,
	rows: Uint32Array
): Float64Array {
	const targets = new Float64Array(rows.length * width);
	for (let i = 0; i < rows.length; i++)
		for (let column = 0; column < width; column++)
			targets[i * width + column] = source[rows[i]! * width + column]!;
	return targets;
}

/** @internal */
export function nestedInnerStep(
	targets: Float64Array,
	width: number,
	outer: Uint32Array,
	fold: number,
	innerFolds: number,
	seed: number,
	task: PartitionTask
): Uint32Array {
	const rows = indicesForFold(outer, fold, false);
	const innerSeed = deriveSeed(seed, fold + 1);
	return task === 'multi-label'
		? createMultiLabelFoldAssignments(
				gatherPartitionTargets(targets, width, rows),
				width,
				innerFolds,
				innerSeed
			)
		: createFoldAssignments(
				rows.length,
				innerFolds,
				innerSeed,
				task === 'classification'
					? Array.from(rows, (row) => targets[row * width]!)
					: undefined
			);
}

/** @internal */
export function nestedRefitStep(
	targets: Float64Array,
	width: number,
	outerFolds: number,
	innerFolds: number,
	seed: number,
	task: PartitionTask
): Uint32Array {
	const refitSeed = deriveSeed(seed, outerFolds + 1);
	const rows = targets.length / width;
	return task === 'multi-label'
		? createMultiLabelFoldAssignments(targets, width, innerFolds, refitSeed)
		: createFoldAssignments(
				rows,
				innerFolds,
				refitSeed,
				task === 'classification'
					? Array.from({ length: rows }, (_, row) => targets[row * width]!)
					: undefined
			);
}

/** @internal */
export function holdoutStep(targets: Float64Array, testRatio: number, randomState: number) {
	return stratifiedTrainTestSplit(targets, { testRatio, randomState });
}

class Fnv1a64 {
	private low = 0x8422_2325;
	private high = 0xcbf2_9ce4;

	byte(byte: number): void {
		const low = (this.low ^ byte) >>> 0;
		// Prime = 0x100000001b3. The lower limb's product and carry are exact doubles.
		const product = low * 0x1b3;
		this.low = product >>> 0;
		this.high =
			(Math.imul(this.high, 0x1b3) +
				Math.imul(low, 0x100) +
				Math.floor(product / 0x1_0000_0000)) >>>
			0;
	}

	uint32(value: number): void {
		this.byte(value & 0xff);
		this.byte((value >>> 8) & 0xff);
		this.byte((value >>> 16) & 0xff);
		this.byte(value >>> 24);
	}

	uint32Array(values: Uint32Array): void {
		for (const value of values) this.uint32(value);
	}

	hex(): string {
		return this.high.toString(16).padStart(8, '0') + this.low.toString(16).padStart(8, '0');
	}
}

/**
 * Compute the canonical target digest over little-endian Float64 bytes.
 * @internal
 */
export function targetDigest(targets: Float64Array): string {
	const hash = new Fnv1a64();
	const view = new DataView(new ArrayBuffer(8));
	for (const target of targets) {
		if (Number.isNaN(target)) {
			hash.uint32(0);
			hash.uint32(0x7ff8_0000);
		} else {
			view.setFloat64(0, target === 0 ? 0 : target, true);
			hash.uint32(view.getUint32(0, true));
			hash.uint32(view.getUint32(4, true));
		}
	}
	return `fnv1a64:${hash.hex()}`;
}

function keyHash(tag: PartitionPlanKind | 'refit', binding: Binding): Fnv1a64 {
	const hash = new Fnv1a64();
	for (let i = 0; i < tag.length; i++) hash.byte(tag.charCodeAt(i));
	hash.uint32(binding.sampleCount);
	// Target widths are positive safe integers, so encode both limbs.
	hash.uint32(binding.targets.width);
	hash.uint32(Math.floor(binding.targets.width / 0x1_0000_0000));
	const hex = binding.targets.digest.slice('fnv1a64:'.length);
	hash.uint32(Number.parseInt(hex.slice(8), 16));
	hash.uint32(Number.parseInt(hex.slice(0, 8), 16));
	return hash;
}

/**
 * Hash each inner assignment in outer-fold order without keeping its array.
 * @internal
 */
export function createNestedPartitionKeyHasher(
	binding: Binding,
	outerFolds: number,
	innerFolds: number,
	outerAssignments: Uint32Array
): { appendInnerAssignments: (assignments: Uint32Array) => void; finish: () => string } {
	const hash = keyHash('nested', binding);
	hash.uint32(outerFolds);
	hash.uint32(innerFolds);
	hash.uint32Array(outerAssignments);
	return {
		appendInnerAssignments: (assignments) => hash.uint32Array(assignments),
		finish: () => `wmlpk1:${hash.hex()}`
	};
}

/** @internal */
export function computePartitionKey(binding: Binding, arrays: PartitionArrays): string {
	if (arrays.kind === 'nested') {
		const hasher = createNestedPartitionKeyHasher(
			binding,
			arrays.outerFolds,
			arrays.innerFolds,
			arrays.outerAssignments
		);
		for (const inner of arrays.innerAssignments) hasher.appendInnerAssignments(inner);
		return hasher.finish();
	}
	const hash = keyHash(arrays.kind, binding);
	if (arrays.kind === 'k-fold') {
		hash.uint32(arrays.folds);
		hash.uint32Array(arrays.assignments);
	} else hash.uint32Array(arrays.validationIndices);
	return `wmlpk1:${hash.hex()}`;
}

/** @internal */
export function computeRefitKey(
	binding: Binding,
	innerFolds: number,
	refitAssignments: Uint32Array
): string {
	const hash = keyHash('refit', binding);
	hash.uint32(innerFolds);
	hash.uint32Array(refitAssignments);
	return `wmlpk1:${hash.hex()}`;
}

function assignmentArray(value: unknown, name: string, reject: Reject): Uint32Array {
	if (!(value instanceof Uint32Array)) return reject(`${name} must be a Uint32Array.`);
	try {
		return new Uint32Array(value);
	} catch (error) {
		if (!(error instanceof TypeError)) throw error;
		return reject(`${name} must have an attached buffer.`);
	}
}

function foldSizes(
	assignments: Uint32Array,
	folds: number,
	rowCount: number,
	name: string,
	reject: Reject
): Uint32Array {
	if (assignments.length !== rowCount) return reject(`${name} must have ${rowCount} entries.`);
	const sizes = new Uint32Array(folds);
	for (let row = 0; row < rowCount; row++) {
		const fold = assignments[row]!;
		if (fold >= folds) return reject(`fold id out of range at row ${row}.`);
		sizes[fold]!++;
	}
	for (let fold = 0; fold < folds; fold++)
		if (sizes[fold] === 0) return reject(`fold ${fold} is empty.`);
	return sizes;
}

function checkedArrays(
	kind: PartitionPlanKind,
	value: Record<string, unknown>,
	rows: number,
	reject: Reject
): PartitionArrays {
	switch (kind) {
		case 'k-fold': {
			const folds = checkedFoldCount(value.folds, 'folds', rows, reject);
			const assignments = assignmentArray(value.assignments, 'assignments', reject);
			foldSizes(assignments, folds, rows, 'assignments', reject);
			return { kind, folds, assignments };
		}
		case 'nested': {
			const outerFolds = checkedFoldCount(value.outerFolds, 'outerFolds', rows, reject);
			const outerAssignments = assignmentArray(
				value.outerAssignments,
				'outerAssignments',
				reject
			);
			const sizes = foldSizes(outerAssignments, outerFolds, rows, 'outerAssignments', reject);
			let smallestComplement = rows;
			for (const size of sizes)
				smallestComplement = Math.min(smallestComplement, rows - size);
			const innerFolds = checkedFoldCount(
				value.innerFolds,
				'innerFolds',
				smallestComplement,
				reject
			);
			if (
				!Array.isArray(value.innerAssignments) ||
				value.innerAssignments.length !== outerFolds
			)
				return reject(`innerAssignments must have ${outerFolds} arrays.`);
			const nested = value.innerAssignments;
			const innerAssignments = Array.from(sizes, (size, fold) => {
				const name = `innerAssignments[${fold}]`;
				const inner = assignmentArray(nested[fold], name, reject);
				foldSizes(inner, innerFolds, rows - size, name, reject);
				return inner;
			});
			const refitAssignments =
				value.refitAssignments === undefined
					? undefined
					: assignmentArray(value.refitAssignments, 'refitAssignments', reject);
			if (refitAssignments)
				foldSizes(refitAssignments, innerFolds, rows, 'refitAssignments', reject);
			return {
				kind,
				outerFolds,
				innerFolds,
				outerAssignments,
				innerAssignments: Object.freeze(innerAssignments),
				...(refitAssignments === undefined ? {} : { refitAssignments })
			};
		}
		case 'holdout': {
			const validationIndices = assignmentArray(
				value.validationIndices,
				'validationIndices',
				reject
			);
			if (validationIndices.length === 0 || validationIndices.length >= rows)
				return reject(
					'validationIndices must select at least one row and leave at least one training row.'
				);
			let previous = -1;
			for (const row of validationIndices) {
				if (row >= rows) return reject(`validation index ${row} is out of range.`);
				if (row <= previous) return reject('validationIndices must be strictly ascending.');
				previous = row;
			}
			return { kind, validationIndices };
		}
	}
}

function freezePlan(
	binding: Binding,
	provenance: PartitionProvenance,
	arrays: PartitionArrays
): PartitionPlan {
	const base = {
		...binding,
		targets: Object.freeze({ ...binding.targets }),
		provenance: Object.freeze({ ...provenance }),
		format: FORMAT,
		version: 1 as const,
		partitionKey: computePartitionKey(binding, arrays)
	} satisfies Omit<PartitionPlanBase, 'kind'>;
	if (arrays.kind === 'nested' && arrays.refitAssignments)
		return Object.freeze({
			...base,
			...arrays,
			refitKey: computeRefitKey(binding, arrays.innerFolds, arrays.refitAssignments)
		});
	return Object.freeze({ ...base, ...arrays });
}

/**
 * Build a frozen plan with owned assignment arrays.
 * @internal
 */
export function assemblePartitionPlan(
	kind: PartitionPlanKind,
	binding: Binding,
	provenance: PartitionProvenance,
	arrays: KFoldArrays | NestedArrays | HoldoutArrays
): PartitionPlan {
	return freezePlan(
		binding,
		provenance,
		checkedArrays(kind, { ...arrays }, binding.sampleCount, invalidPlan)
	);
}

function checkedProvenance(
	value: unknown,
	kind: PartitionPlanKind,
	width: number
): PartitionProvenance {
	if (!isRecord(value)) return invalidPlan('provenance must be an object.');
	if (value.source === 'caller') return { source: 'caller' };
	if (
		value.source !== 'seeded' ||
		value.generator !== GENERATOR ||
		typeof value.randomState !== 'number' ||
		!Number.isFinite(value.randomState) ||
		!isTask(value.task) ||
		value.stratification !== stratification(value.task)
	)
		return invalidPlan('seeded provenance is invalid.');
	const { task, randomState, testRatio } = value;
	checkedWidth(width, task === 'classification' || kind === 'holdout', invalidPlan);
	const seeded = {
		source: 'seeded',
		generator: GENERATOR,
		task,
		randomState: randomState === 0 ? 0 : randomState,
		stratification: stratification(task)
	} satisfies PartitionProvenance;
	if (kind === 'holdout') {
		if (
			task !== 'classification' ||
			typeof testRatio !== 'number' ||
			!(testRatio > 0 && testRatio < 1)
		)
			return invalidPlan(
				'holdout provenance requires classification and a testRatio between 0 and 1.'
			);
		return { ...seeded, testRatio };
	}
	if (testRatio !== undefined)
		return invalidPlan('testRatio is only valid for holdout provenance.');
	return seeded;
}

/**
 * Validate structure and both keys, returning a frozen snapshot with owned arrays.
 * @internal
 */
export function validatePartitionPlan(value: unknown): PartitionPlan {
	if (!isRecord(value)) return invalidPlan('expected an object.');
	if (value.format !== FORMAT) return invalidPlan('format must be web-ml/partition-plan.');
	if (value.version !== 1) return invalidPlan('version must be 1.');
	if (!isKind(value.kind)) return invalidPlan('kind must be k-fold, nested or holdout.');
	const { kind } = value;
	const sampleCount = checkedSampleCount(value.sampleCount, invalidPlan);
	if (!isRecord(value.targets)) return invalidPlan('targets must be an object.');
	const width = checkedWidth(value.targets.width, kind === 'holdout', invalidPlan);
	const { digest } = value.targets;
	if (typeof digest !== 'string' || digest.length !== 24 || !DIGEST_PATTERN.test(digest))
		return invalidPlan('targets.digest must be an FNV-1a 64 digest.');
	const datasetKey = checkedDatasetKey(value.datasetKey, invalidPlan);
	const binding = {
		sampleCount,
		targets: { width, digest },
		...(datasetKey === undefined ? {} : { datasetKey })
	};
	const provenance = checkedProvenance(value.provenance, kind, width);
	const arrays = checkedArrays(kind, value, sampleCount, invalidPlan);
	const plan = freezePlan(binding, provenance, arrays);
	if (value.partitionKey !== plan.partitionKey)
		return invalidPlan('partitionKey does not match its contents.');
	if (plan.kind === 'nested') {
		if ((value.refitKey !== undefined) !== (plan.refitAssignments !== undefined))
			return invalidPlan('refitAssignments and refitKey must be supplied together.');
		if (value.refitKey !== plan.refitKey)
			return invalidPlan('refitKey does not match its contents.');
	} else if (value.refitAssignments !== undefined || value.refitKey !== undefined) {
		return invalidPlan('refit fields are only valid for nested plans.');
	}
	return plan;
}

/**
 * Snapshot a requested plan and check the kind and seed before reading the data.
 * @internal
 */
export function partitionPlanForRequest<K extends PartitionPlanKind>(
	value: unknown,
	kind: K,
	randomState: number | undefined
): Extract<PartitionPlan, { readonly kind: K }> | undefined {
	if (value === undefined) return undefined;
	const plan = validatePartitionPlan(value);
	if (plan.kind !== kind)
		throw new TrainingError('invalid-request', `partitions must be a ${kind} partition plan.`);
	if (randomState !== undefined)
		throw new TrainingError(
			'invalid-request',
			'partitions cannot be combined with randomState.'
		);
	return plan as Extract<PartitionPlan, { readonly kind: K }>;
}

/** @internal */
export function assertPartitionRows(plan: PartitionPlan, sampleCount: number): void {
	if (plan.sampleCount !== sampleCount)
		throw new TrainingError(
			'invalid-request',
			`The partition plan expects ${plan.sampleCount} rows, but the data has ${sampleCount}.`
		);
}

/** @internal */
export function assertPartitionTargets(
	plan: PartitionPlan,
	targets: Float64Array,
	width: number
): void {
	if (plan.targets.width !== width || plan.targets.digest !== targetDigest(targets))
		throw new TrainingError(
			'invalid-request',
			'The partition plan does not match the dataset targets.'
		);
}

/**
 * Generate a reproducible partition plan from the source targets.
 *
 * @param input - Targets, kind, counts and optional seed. Nested plans include refit by default.
 * @returns A frozen plan with owned typed arrays. Treat those arrays as read-only.
 * @throws {TrainingError} For invalid inputs or infeasible seeded stratification.
 * @example
 * ```ts
 * import { createPartitionPlan } from 'web-ml';
 * const plan = createPartitionPlan({
 *   kind: 'k-fold', task: 'classification', targets: Float64Array.of(0, 0, 1, 1), folds: 2
 * });
 * ```
 */
export function createPartitionPlan(
	input: Extract<CreatePartitionPlanInput, { kind: 'k-fold' }>
): KFoldPartitionPlan;
export function createPartitionPlan(
	input: Extract<CreatePartitionPlanInput, { kind: 'nested' }>
): NestedPartitionPlan;
export function createPartitionPlan(
	input: Extract<CreatePartitionPlanInput, { kind: 'holdout' }>
): HoldoutPartitionPlan;
export function createPartitionPlan(input: CreatePartitionPlanInput): PartitionPlan;
export function createPartitionPlan(input: CreatePartitionPlanInput): PartitionPlan {
	const reject: Reject = rejectWith('createPartitionPlan');
	if (!input || !isKind(input.kind)) return reject('kind must be k-fold, nested or holdout.');
	const task = input.kind === 'holdout' ? 'classification' : input.task;
	if (!isTask(task)) return reject('task must be classification, regression or multi-label.');
	const binding = bindInput(input, task === 'classification', reject);
	const {
		sampleCount,
		targets: { width }
	} = binding;
	const { targets, kind } = input;
	const seed = input.randomState ?? 0;
	const randomState = seed === 0 ? 0 : seed;
	if (!Number.isFinite(randomState)) return reject('randomState must be finite.');
	const provenance = {
		source: 'seeded',
		generator: GENERATOR,
		task,
		randomState,
		stratification: stratification(task)
	} satisfies PartitionProvenance;
	switch (kind) {
		case 'k-fold': {
			const folds = checkedFoldCount(input.folds, 'folds', sampleCount, reject);
			return assemblePartitionPlan(kind, binding, provenance, {
				folds,
				assignments: kFoldStep(targets, width, folds, randomState, task)
			});
		}
		case 'nested': {
			const outerFolds = checkedFoldCount(
				input.outerFolds,
				'outerFolds',
				sampleCount,
				reject
			);
			const innerFolds = checkedFoldCount(
				input.innerFolds,
				'innerFolds',
				sampleCount - 1,
				reject
			);
			if (input.refit !== undefined && typeof input.refit !== 'boolean')
				return reject('refit must be a boolean.');
			const outerAssignments = nestedOuterStep(targets, width, outerFolds, randomState, task);
			const sizes = foldSizes(
				outerAssignments,
				outerFolds,
				sampleCount,
				'outerAssignments',
				reject
			);
			const innerAssignments = Array.from(sizes, (size, fold) => {
				const count = sampleCount - size;
				if (count < innerFolds)
					return reject(
						`outer fold ${fold} leaves ${count} training rows, fewer than ${innerFolds} inner folds.`
					);
				return nestedInnerStep(
					targets,
					width,
					outerAssignments,
					fold,
					innerFolds,
					randomState,
					task
				);
			});
			const refit =
				input.refit === false
					? {}
					: {
							refitAssignments: nestedRefitStep(
								targets,
								width,
								outerFolds,
								innerFolds,
								randomState,
								task
							)
						};
			return assemblePartitionPlan(kind, binding, provenance, {
				outerFolds,
				innerFolds,
				outerAssignments,
				innerAssignments,
				...refit
			});
		}
		case 'holdout':
			return assemblePartitionPlan(
				kind,
				binding,
				{ ...provenance, testRatio: input.testRatio },
				{
					validationIndices: holdoutStep(targets, input.testRatio, randomState)
						.testIndices
				}
			);
	}
}

/**
 * Bind and validate caller-defined partition assignments.
 *
 * @param input - Source-order targets and explicit assignments or validation indices.
 * @returns A frozen plan with owned copies of the input assignments.
 * @throws {TrainingError} With `invalid-request` for invalid targets or assignments.
 * @example
 * ```ts
 * import { partitionPlanFromAssignments } from 'web-ml';
 * const plan = partitionPlanFromAssignments({
 *   kind: 'holdout', targets: Float64Array.of(0, 1, 0, 1), validationIndices: Uint32Array.of(1, 2)
 * });
 * ```
 */
export function partitionPlanFromAssignments(input: PartitionAssignmentsInput): PartitionPlan {
	const reject: Reject = rejectWith('partitionPlanFromAssignments');
	if (!input || !isKind(input.kind)) return reject('kind must be k-fold, nested or holdout.');
	const binding = bindInput(input, input.kind === 'holdout', reject);
	const arrays = checkedArrays(input.kind, { ...input }, binding.sampleCount, reject);
	return freezePlan(binding, { source: 'caller' }, arrays);
}

/**
 * Read the targets a provider writes in source-row order.
 *
 * @param data - Provider whose `load` method will fill the same buffers as an evaluation run.
 * @param options - An optional cancellation signal forwarded to the provider.
 * @returns An owned Float64Array of targets in source-row order.
 * @throws If allocation or loading fails, or the signal is aborted.
 * @example
 * ```ts
 * import { ArrayDatasetProvider, loadPartitionTargets } from 'web-ml';
 * const provider = new ArrayDatasetProvider(2, 1, 1, Float64Array.of(10, 20), Float64Array.of(0, 1));
 * const targets = await loadPartitionTargets(provider);
 * ```
 */
export async function loadPartitionTargets(
	data: DatasetProvider,
	options?: { readonly signal?: AbortSignal }
): Promise<Float64Array> {
	const signal = options?.signal;
	signal?.throwIfAborted();
	const { sampleCount, featureCount, targetCount } = data;
	const features = new Float64Array(sampleCount * featureCount);
	const targets = new Float64Array(sampleCount * targetCount);
	await data.load(features, targetCount > 0 ? targets : undefined, signal);
	signal?.throwIfAborted();
	return targets;
}
