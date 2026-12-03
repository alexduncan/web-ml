import { plannedTuningEvaluations } from './tuning-schedule';
import type { HyperbandStrategy, RandomSearchStrategy } from './types';

/**
 * Page-safe fit-schedule helpers shared by the training client and `estimateTrainingCost`. They
 * depend only on counts, never on rows, and must not import orchestrator code.
 */

/** Rows of each fold when every class group is split by the chunk rule.
 * Fold `f` of a group of `g` rows holds `floor((f + 1)·g / k) − floor(f·g / k)` rows, the rule
 * `createFoldAssignments` applies to each shuffled group; the seed never changes a size.
 * @param groupSizes - Rows per stratification group (one group for regression).
 * @param folds - Number of folds, at least one.
 * @returns One row count per fold, summed over groups.
 * @throws This helper does not throw for non-negative integer inputs.
 * @example
 * ```ts
 * foldSizes([10], 3); // [3, 3, 4]
 * ```
 * @internal
 */
export function foldSizes(groupSizes: readonly number[], folds: number): number[] {
	const sizes = new Array<number>(folds).fill(0);
	for (const group of groupSizes)
		for (let fold = 0; fold < folds; fold += 1)
			sizes[fold]! +=
				Math.floor(((fold + 1) * group) / folds) - Math.floor((fold * group) / folds);
	return sizes;
}

/** Training and test rows of a stratified holdout split.
 * @param rows - Total rows.
 * @param testRatio - Fraction held out, in `(0, 1)`.
 * @returns `testRows = round(testRatio · rows)` and the remaining `trainRows`.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * holdoutSizes(50, 0.3); // { trainRows: 35, testRows: 15 }
 * ```
 * @internal
 */
export function holdoutSizes(
	rows: number,
	testRatio: number
): { readonly trainRows: number; readonly testRows: number } {
	const testRows = Math.round(testRatio * rows);
	return { trainRows: rows - testRows, testRows };
}

/** Rows and inner fold sizes of one tuning search inside a nested run. */
export interface NestedSearchShape {
	/** Rows the search's inner folds partition (the outer training complement, or every row). */
	readonly sampleCount: number;
	/** Rows of each inner fold; with unknown class sizes, a monotone bound (see below). */
	readonly innerFoldSizes: readonly number[];
}

/** Shapes of the searches a nested run performs, from sizes alone.
 * With class groups the sizes follow the chunk rule exactly: outer fold `f` holds
 * `size_c(f)` rows of class `c`, its training complement `g_c − size_c(f)`, and inner folds split
 * those counts again. With `'unknown'` groups (stratified classifier without counts, or
 * multi-label) every search is bounded: `sampleCount = n`, the largest inner fold is
 * `n − (innerFolds − 1)` (every other fold holds at least one row) and the others hold one row.
 * @param rows - Total rows `n`.
 * @param outerFolds - Number of outer folds.
 * @param innerFolds - Number of inner folds.
 * @param refit - Whether a final search over all rows follows.
 * @param groups - Rows per stratification group (`[n]` for regression), or `'unknown'`.
 * @returns One shape per outer fold, and the refit search's shape when `refit` is set.
 * @throws This helper does not throw for non-negative integer inputs.
 * @example
 * ```ts
 * nestedSearchShapes(12, 2, 3, false, [12]).outer[0]; // { sampleCount: 6, innerFoldSizes: [2, 2, 2] }
 * ```
 * @internal
 */
export function nestedSearchShapes(
	rows: number,
	outerFolds: number,
	innerFolds: number,
	refit: boolean,
	groups: readonly number[] | 'unknown'
): { readonly outer: readonly NestedSearchShape[]; readonly refit?: NestedSearchShape } {
	if (groups === 'unknown') {
		const bound: NestedSearchShape = {
			sampleCount: rows,
			innerFoldSizes: [
				Math.max(0, rows - (innerFolds - 1)),
				...new Array<number>(Math.max(0, innerFolds - 1)).fill(1)
			]
		};
		return {
			outer: Array.from({ length: outerFolds }, () => bound),
			...(refit ? { refit: bound } : {})
		};
	}
	const outerSizes = groups.map((group) => foldSizes([group], outerFolds));
	const outer = Array.from({ length: outerFolds }, (_, fold) => {
		const complement = groups.map((group, index) => group - outerSizes[index]![fold]!);
		return {
			sampleCount: complement.reduce((sum, value) => sum + value, 0),
			innerFoldSizes: foldSizes(complement, innerFolds)
		};
	});
	return {
		outer,
		...(refit
			? { refit: { sampleCount: rows, innerFoldSizes: foldSizes(groups, innerFolds) } }
			: {})
	};
}

/** Scheduled model fits of one tuning search when no fit fails.
 * @param strategy - Random search or Hyperband settings.
 * @param innerFoldCount - Inner folds of a fold search, or `null` for an explicit holdout search.
 * @returns `E × F + 1` for a fold search (the winner is refitted once) and `E` for a holdout
 * search (the champion is reused), where `E` is the planned evaluation count.
 * @throws {TrainingError} If a Hyperband resource range or reduction factor is invalid.
 * @example
 * ```ts
 * tuningFitCount({ kind: 'random-search', nTrials: 3 }, 3); // 10
 * ```
 * @internal
 */
export function tuningFitCount(
	strategy: RandomSearchStrategy | HyperbandStrategy,
	innerFoldCount: number | null
): number {
	const evaluations = plannedTuningEvaluations(strategy);
	return innerFoldCount === null ? evaluations : evaluations * innerFoldCount + 1;
}

/** Metadata the client derives from a public search request for the orchestrator command. */
export interface TuningPlannerFields {
	/** Whether the search uses caller-supplied inner folds. */
	readonly crossValidated: boolean;
	readonly trainingSampleCount: number;
	/** `0` for a fold search; the validation rows of a holdout search; `undefined` when missing. */
	readonly validationSampleCount: number | undefined;
	readonly innerFoldAssignments: Uint32Array | undefined;
	readonly innerFoldCount: number | undefined;
}

/** Read the row counts and fold fields of a public search request without touching its rows.
 * @param request - Training data, optional validation data and optional inner folds.
 * @returns The planner fields the orchestrator command carries.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const fields = tuningPlannerFields({ trainingData, validationData });
 * ```
 * @internal
 */
export function tuningPlannerFields(request: {
	readonly trainingData: { readonly sampleCount: number };
	readonly validationData?: { readonly sampleCount: number };
	readonly innerFoldAssignments?: Uint32Array;
	readonly innerFoldCount?: number;
}): TuningPlannerFields {
	const crossValidated = request.innerFoldAssignments !== undefined;
	return {
		crossValidated,
		trainingSampleCount: request.trainingData.sampleCount,
		validationSampleCount: crossValidated ? 0 : request.validationData?.sampleCount,
		innerFoldAssignments: request.innerFoldAssignments,
		innerFoldCount: request.innerFoldCount
	};
}
