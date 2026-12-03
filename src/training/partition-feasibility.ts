import { TrainingError } from './errors';

/**
 * A stratified partition request whose capacity can be checked before training.
 *
 * - `k-fold`: fixed cross-validation (`crossValidate`).
 * - `nested`: nested cross-validation (`nestedCrossValidate`, single-label classification).
 * - `holdout`: a stratified holdout (`stratifiedTrainTestSplit`).
 */
export type StratifiedPartitionRequest =
	| { readonly kind: 'k-fold'; readonly folds: number }
	| { readonly kind: 'nested'; readonly outerFolds: number; readonly innerFolds: number }
	| { readonly kind: 'holdout'; readonly testRatio: number };

/**
 * Stable issue codes reported by {@link checkStratifiedPartition}.
 *
 * Codes are stable across patch releases. New codes require a minor release and existing codes
 * are never repurposed.
 */
export type StratifiedPartitionIssueCode =
	| 'no-rows'
	| 'invalid-fold-count'
	| 'too-many-folds'
	| 'class-smaller-than-folds'
	| 'class-short-in-outer-training'
	| 'invalid-test-ratio'
	| 'singleton-class'
	| 'test-count-infeasible';

/** The first rule a partition request fails. */
export interface StratifiedPartitionIssue {
	/** Stable machine-readable rule identifier. */
	readonly code: StratifiedPartitionIssueCode;
	/** Informative English sentence. Callers should branch on `code`, not on this text. */
	readonly message: string;
	/** Request field the caller can correct. */
	readonly parameter?: 'folds' | 'outerFolds' | 'innerFolds' | 'testRatio';
	/** Encoded class index (position in `classCounts`) that fails the rule. */
	readonly classIndex?: number;
	/** Outer fold in which the class leaves too few training rows. */
	readonly outerFold?: number;
}

/**
 * Exact limits the class counts allow. Every limit is an integer, or `null` when no value is
 * feasible or its prerequisite is invalid.
 */
export type StratifiedPartitionLimits =
	| { readonly kind: 'k-fold'; readonly maxFolds: number | null }
	| {
			readonly kind: 'nested';
			readonly maxOuterFolds: number | null;
			readonly maxInnerFolds: number | null;
			readonly maxEqualFolds: number | null;
	  }
	| {
			readonly kind: 'holdout';
			readonly requiredTestCount: number | null;
			readonly minTestCount: number | null;
			readonly maxTestCount: number | null;
	  };

/** Verdict of {@link checkStratifiedPartition}. */
export type StratifiedPartitionFeasibility =
	| { readonly feasible: true; readonly limits: StratifiedPartitionLimits }
	| {
			readonly feasible: false;
			readonly issue: StratifiedPartitionIssue;
			readonly limits: StratifiedPartitionLimits;
	  };

/**
 * A class and its row count. Lists of these are ascending by `classIndex`.
 *
 * @internal
 */
export interface ClassCount {
	readonly classIndex: number;
	readonly count: number;
}

const MAX_ROWS = 2 ** 32 - 1;

function invalid(message: string): never {
	throw new TrainingError('invalid-request', message);
}

/**
 * Classify a fold count against a maximum.
 *
 * @internal
 * @param folds - Requested fold count.
 * @param maxFolds - Largest accepted fold count.
 * @returns `invalid-fold-count` when `folds` is not a safe integer or is below 2,
 * `too-many-folds` when it exceeds `maxFolds` (never when `maxFolds` is `NaN`), else `undefined`.
 * @throws This function does not throw.
 * @example
 * ```ts
 * foldCountIssue(5, 4); // 'too-many-folds'
 * ```
 */
export function foldCountIssue(
	folds: number,
	maxFolds: number
): 'invalid-fold-count' | 'too-many-folds' | undefined {
	if (!Number.isSafeInteger(folds) || folds < 2) return 'invalid-fold-count';
	if (folds > maxFolds) return 'too-many-folds';
	return undefined;
}

/**
 * Find the first class whose row count is below a minimum.
 *
 * @internal
 * @param classes - Classes in ascending `classIndex`.
 * @param minimum - Smallest acceptable count.
 * @returns The first offending `classIndex`, or `undefined`.
 * @throws This function does not throw.
 * @example
 * ```ts
 * firstClassBelow([{ classIndex: 0, count: 5 }, { classIndex: 1, count: 1 }], 2); // 1
 * ```
 */
export function firstClassBelow(
	classes: readonly ClassCount[],
	minimum: number
): number | undefined {
	for (const entry of classes) if (entry.count < minimum) return entry.classIndex;
	return undefined;
}

/**
 * Find the first outer fold and class that leave too few training rows for the inner folds.
 *
 * A class of size `n` puts `floor((f + 1) * n / K) - floor(f * n / K)` rows in outer fold `f`,
 * which is `q` or `q + 1` for `q = floor(n / K)`. Computed in O(classes) without iterating folds.
 *
 * @internal
 * @param classes - Classes in ascending `classIndex`.
 * @param outerFolds - Outer fold count `K`, at least 2.
 * @param innerFolds - Inner fold count `I`, at least 2.
 * @returns The first fold in ascending order and, within it, the first class whose training
 * complement is smaller than `innerFolds`; `undefined` when none is.
 * @throws This function does not throw.
 * @example
 * ```ts
 * firstOuterTrainingShortfall([{ classIndex: 0, count: 3 }], 3, 3); // { classIndex: 0, outerFold: 0 }
 * ```
 */
export function firstOuterTrainingShortfall(
	classes: readonly ClassCount[],
	outerFolds: number,
	innerFolds: number
): { classIndex: number; outerFold: number } | undefined {
	let best: { classIndex: number; outerFold: number } | undefined;
	for (const { classIndex, count: n } of classes) {
		const q = Math.floor(n / outerFolds);
		const r = n % outerFolds;
		let fold: number | undefined;
		if (n - q < innerFolds) fold = 0;
		else if (r > 0 && n - q - 1 < innerFolds) fold = Math.ceil(outerFolds / r) - 1;
		if (fold !== undefined && (best === undefined || fold < best.outerFold))
			best = { classIndex, outerFold: fold };
	}
	return best;
}

/**
 * Test whether a holdout ratio is a finite number strictly between 0 and 1.
 *
 * @internal
 * @param ratio - Candidate ratio.
 * @returns `true` for a finite number in the open interval (0, 1).
 * @throws This function does not throw.
 * @example
 * ```ts
 * isValidTestRatio(0.25); // true
 * ```
 */
export function isValidTestRatio(ratio: unknown): boolean {
	return typeof ratio === 'number' && Number.isFinite(ratio) && ratio > 0 && ratio < 1;
}

/**
 * Compute per-class holdout test-count bounds and the required total.
 *
 * @internal
 * @param classes - Classes with count of at least 2, in ascending `classIndex`.
 * @param ratio - Valid test ratio.
 * @param rowCount - Total row count.
 * @returns Per-class bounds in list order, their totals and `Math.round(ratio * rowCount)`.
 * @throws This function does not throw.
 * @example
 * ```ts
 * holdoutQuotaBounds([{ classIndex: 0, count: 10 }], 0.3, 10).required; // 3
 * ```
 */
export function holdoutQuotaBounds(
	classes: readonly ClassCount[],
	ratio: number,
	rowCount: number
): {
	lower: Uint32Array;
	upper: Uint32Array;
	lowerTotal: number;
	upperTotal: number;
	required: number;
} {
	const lower = new Uint32Array(classes.length);
	const upper = new Uint32Array(classes.length);
	let lowerTotal = 0;
	let upperTotal = 0;
	classes.forEach(({ count: size }, index) => {
		const clamp = (value: number) => Math.min(Math.max(value, 1), size - 1);
		const low = clamp(Math.floor(ratio * size));
		const high = clamp(Math.ceil(ratio * size));
		lower[index] = low;
		upper[index] = high;
		lowerTotal += low;
		upperTotal += high;
	});
	return { lower, upper, lowerTotal, upperTotal, required: Math.round(ratio * rowCount) };
}

/** `P(k)`: every class keeps at least `k` rows after its largest outer block is removed. */
function equalFoldsHold(classes: readonly ClassCount[], k: number): boolean {
	for (const { count: n } of classes) if (n - Math.ceil(n / k) < k) return false;
	return true;
}

function validateInputs(classCounts: unknown, request: unknown): number {
	if (!Array.isArray(classCounts)) invalid('classCounts must be an array.');
	let total = 0;
	for (const value of classCounts as unknown[]) {
		if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0)
			invalid('classCounts must contain non-negative safe integers.');
		total += value;
	}
	if (total > MAX_ROWS) invalid(`classCounts must sum to at most ${MAX_ROWS}.`);
	if (!request || typeof request !== 'object') invalid('request must be an object.');
	const kind = (request as { kind?: unknown }).kind;
	if (kind !== 'k-fold' && kind !== 'nested' && kind !== 'holdout')
		invalid("request.kind must be 'k-fold', 'nested' or 'holdout'.");
	return total;
}

function foldIssue(
	code: 'invalid-fold-count' | 'too-many-folds',
	parameter: 'folds' | 'outerFolds' | 'innerFolds',
	value: number,
	maximum: number
): StratifiedPartitionIssue {
	return {
		code,
		parameter,
		message:
			code === 'invalid-fold-count'
				? `${parameter} (${String(value)}) must be a safe integer of at least 2.`
				: `${parameter} (${value}) exceeds the ${maximum} the row count allows.`
	};
}

function classIssue(
	classIndex: number,
	count: number,
	parameter: 'folds' | 'outerFolds',
	folds: number
): StratifiedPartitionIssue {
	return {
		code: 'class-smaller-than-folds',
		parameter,
		classIndex,
		message: `Class ${classIndex} has ${count} rows, fewer than ${parameter} (${folds}).`
	};
}

function result(
	limits: StratifiedPartitionLimits,
	issue?: StratifiedPartitionIssue
): StratifiedPartitionFeasibility {
	return issue ? { feasible: false, issue, limits } : { feasible: true, limits };
}

const NO_ROWS: StratifiedPartitionIssue = {
	code: 'no-rows',
	message: 'classCounts contains no rows.'
};

function checkKFold(
	observed: readonly ClassCount[],
	total: number,
	folds: number
): StratifiedPartitionFeasibility {
	let smallest = Infinity;
	for (const entry of observed) smallest = Math.min(smallest, entry.count);
	const maxFolds = total > 0 && smallest >= 2 ? smallest : null;
	const limits: StratifiedPartitionLimits = { kind: 'k-fold', maxFolds };
	if (total === 0) return result(limits, NO_ROWS);
	const code = foldCountIssue(folds, total);
	if (code) return result(limits, foldIssue(code, 'folds', folds, total));
	const below = firstClassBelow(observed, folds);
	if (below !== undefined)
		return result(
			limits,
			classIssue(
				below,
				observed.find((entry) => entry.classIndex === below)!.count,
				'folds',
				folds
			)
		);
	return result(limits);
}

function checkNested(
	axis: readonly ClassCount[],
	total: number,
	outerFolds: number,
	innerFolds: number
): StratifiedPartitionFeasibility {
	if (total === 0)
		return result(
			{ kind: 'nested', maxOuterFolds: null, maxInnerFolds: null, maxEqualFolds: null },
			NO_ROWS
		);
	let smallest = Infinity;
	for (const entry of axis) smallest = Math.min(smallest, entry.count);
	const maxOuterFolds = smallest >= 2 ? smallest : null;

	let maxEqualFolds: number | null = null;
	if (maxOuterFolds !== null && equalFoldsHold(axis, 2)) {
		let low = 2;
		let high = maxOuterFolds;
		while (low < high) {
			const middle = Math.floor((low + high + 1) / 2);
			if (equalFoldsHold(axis, middle)) low = middle;
			else high = middle - 1;
		}
		maxEqualFolds = low;
	}

	const outerPositive = Number.isSafeInteger(outerFolds) && outerFolds >= 1;
	const innerPositive = Number.isSafeInteger(innerFolds) && innerFolds >= 1;
	const outerCode = outerPositive ? foldCountIssue(outerFolds, total) : 'invalid-fold-count';
	const belowOuter =
		outerPositive && outerCode === undefined ? firstClassBelow(axis, outerFolds) : undefined;
	let maxInnerFolds: number | null = null;
	if (outerPositive && outerCode === undefined && belowOuter === undefined) {
		let bound = total - 1;
		for (const { count: n } of axis) bound = Math.min(bound, n - Math.ceil(n / outerFolds));
		maxInnerFolds = bound >= 2 ? bound : null;
	}
	const limits: StratifiedPartitionLimits = {
		kind: 'nested',
		maxOuterFolds,
		maxInnerFolds,
		maxEqualFolds
	};

	if (!outerPositive)
		return result(limits, foldIssue('invalid-fold-count', 'outerFolds', outerFolds, total));
	if (!innerPositive)
		return result(limits, foldIssue('invalid-fold-count', 'innerFolds', innerFolds, total - 1));
	if (outerCode) return result(limits, foldIssue(outerCode, 'outerFolds', outerFolds, total));
	const innerCode = foldCountIssue(innerFolds, total - 1);
	if (innerCode) return result(limits, foldIssue(innerCode, 'innerFolds', innerFolds, total - 1));
	if (belowOuter !== undefined)
		return result(
			limits,
			classIssue(
				belowOuter,
				axis.find((entry) => entry.classIndex === belowOuter)!.count,
				'outerFolds',
				outerFolds
			)
		);
	const shortfall = firstOuterTrainingShortfall(axis, outerFolds, innerFolds);
	if (shortfall)
		return result(limits, {
			code: 'class-short-in-outer-training',
			parameter: 'innerFolds',
			classIndex: shortfall.classIndex,
			outerFold: shortfall.outerFold,
			message: `Class ${shortfall.classIndex} leaves too few training rows in outer fold ${shortfall.outerFold} for ${innerFolds} inner folds.`
		});
	return result(limits);
}

function checkHoldout(
	observed: readonly ClassCount[],
	total: number,
	ratio: number
): StratifiedPartitionFeasibility {
	const unknown: StratifiedPartitionLimits = {
		kind: 'holdout',
		requiredTestCount: null,
		minTestCount: null,
		maxTestCount: null
	};
	if (total === 0) return result(unknown, NO_ROWS);
	if (!isValidTestRatio(ratio))
		return result(unknown, {
			code: 'invalid-test-ratio',
			parameter: 'testRatio',
			message: `testRatio (${String(ratio)}) must be a finite number in the open interval (0, 1).`
		});
	const single = firstClassBelow(observed, 2);
	if (single !== undefined)
		return result(unknown, {
			code: 'singleton-class',
			classIndex: single,
			message: `Class ${single} has a single row, so it cannot appear on both sides of a split.`
		});
	const { lowerTotal, upperTotal, required } = holdoutQuotaBounds(observed, ratio, total);
	const limits: StratifiedPartitionLimits = {
		kind: 'holdout',
		requiredTestCount: required,
		minTestCount: lowerTotal,
		maxTestCount: upperTotal
	};
	if (required < lowerTotal || required > upperTotal)
		return result(limits, {
			code: 'test-count-infeasible',
			parameter: 'testRatio',
			message: `testRatio ${ratio} needs ${required} test rows, but per-class bounds allow only ${lowerTotal} to ${upperTotal}.`
		});
	return result(limits);
}

/**
 * Check, before training, whether stratified single-target classification class counts can
 * satisfy a partition request.
 *
 * The check is synchronous and pure. It never reads a seed because stratified fold sizes and
 * holdout quotas do not depend on one. It runs in O(C log N) time and O(C) memory for `C` classes
 * and `N` rows, so it is safe to call on every form edit. Fixed k-fold and holdout ignore classes
 * with zero rows; nested cross-validation rejects any class on its label axis with fewer than
 * `outerFolds` rows, zero included.
 *
 * @param classCounts - `classCounts[c]` is the number of rows whose encoded class is `c`.
 * @param request - The partition request to check.
 * @returns A feasible verdict or the first failing rule, always with the exact limits the counts allow.
 * @throws {TrainingError} With code `invalid-request` when `classCounts` is not an array of
 * non-negative safe integers summing to at most 2^32 - 1, or `request` is not an object with a known kind.
 * @example
 * ```ts
 * const verdict = checkStratifiedPartition([5, 3], { kind: 'k-fold', folds: 4 });
 * // verdict.feasible === false; verdict.limits.maxFolds === 3
 * ```
 */
export function checkStratifiedPartition(
	classCounts: readonly number[],
	request: StratifiedPartitionRequest
): StratifiedPartitionFeasibility {
	const total = validateInputs(classCounts, request);
	const axis: ClassCount[] = classCounts.map((count, classIndex) => ({ classIndex, count }));
	if (request.kind === 'k-fold')
		return checkKFold(
			axis.filter((entry) => entry.count > 0),
			total,
			request.folds
		);
	if (request.kind === 'nested')
		return checkNested(axis, total, request.outerFolds, request.innerFolds);
	return checkHoldout(
		axis.filter((entry) => entry.count > 0),
		total,
		request.testRatio
	);
}
