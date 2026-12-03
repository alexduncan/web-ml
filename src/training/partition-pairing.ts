import { TrainingError } from './errors';
import type { CrossValidationAlgorithm, CrossValidationResult } from './cross-validate';
import type { NestedCVAlgorithm, NestedCrossValidationResult } from './cross-validation';

/** Fixed or nested cross-validation results containing a score for every fold. */
export type PairablePartitionResult =
	| CrossValidationResult<CrossValidationAlgorithm>
	| NestedCrossValidationResult<NestedCVAlgorithm>;

/** Owned score arrays in fold order, with the shared partition key and validation share. */
export interface PairedPartitionScores {
	readonly scoresA: Float64Array;
	readonly scoresB: Float64Array;
	readonly testFraction: number;
	readonly partitionKey: string;
}

function orderedScores(
	folds: readonly { readonly foldIndex: number; readonly score: number }[]
): Float64Array {
	return Float64Array.from(
		[...folds].sort((a, b) => a.foldIndex - b.foldIndex),
		(fold) => fold.score
	);
}

/**
 * Align scores from two runs on the same partitions with the same scoring metric.
 * Higher scores are worse when the metric is a loss.
 *
 * @param a - The first fixed or nested cross-validation result.
 * @param b - The second result, evaluated on the same partition plan with the same metric.
 * @returns Owned score arrays sorted by fold index and the mean validation fraction.
 * @throws {TrainingError} With `invalid-request` for different keys, different scorers, or fewer than two folds.
 * @example
 * ```ts
 * import { ArrayDatasetProvider, createPartitionPlan, crossValidate, pairedPartitionScores } from 'web-ml';
 * const targets = Float64Array.of(0, 0, 1, 1);
 * const data = new ArrayDatasetProvider(4, 1, 1, Float64Array.of(1, 2, 3, 4), targets);
 * const partitions = createPartitionPlan({ kind: 'k-fold', task: 'classification', targets, folds: 2 });
 * const a = await crossValidate({ algorithm: 'decision-tree-classifier', data, scoring: 'accuracy', partitions }).result;
 * const b = await crossValidate({ algorithm: 'gaussian-nb', data, scoring: 'accuracy', partitions }).result;
 * const scores = pairedPartitionScores(a, b);
 * ```
 */
export function pairedPartitionScores(
	a: PairablePartitionResult,
	b: PairablePartitionResult
): PairedPartitionScores {
	if (a.partitionKey !== b.partitionKey)
		throw new TrainingError(
			'invalid-request',
			'pairedPartitionScores requires results from the same partition plan.'
		);
	if (a.scoring !== b.scoring)
		throw new TrainingError('invalid-request', 'pairedPartitionScores requires equal scoring.');
	if (a.folds.length < 2 || b.folds.length < 2)
		throw new TrainingError(
			'invalid-request',
			'pairedPartitionScores requires at least two folds.'
		);
	return {
		scoresA: orderedScores(a.folds),
		scoresB: orderedScores(b.folds),
		testFraction: 1 / a.folds.length,
		partitionKey: a.partitionKey
	};
}
