import { createRandom, shuffle, stratifiedTrainTestSplit } from '../../training/partitions';
import { TrainingError } from '../../training/errors';

/** Inputs of the MLP validation split. */
export interface MlpValidationSplitInput {
	/** `'classification'` splits stratified by class, `'regression'` by a seeded shuffle. */
	readonly task: 'classification' | 'regression';
	/** Number of fit rows. */
	readonly rowCount: number;
	/** Encoded class of each row; required for classification. */
	readonly targetCodes?: Float64Array;
	/** Fraction of rows held out, strictly between 0 and 1. */
	readonly validationFraction: number;
	/** Seed shared with weight initialisation; `0` when absent. */
	readonly randomState?: number;
	/** Builds the error thrown for an infeasible regression split. Default: `invalid-request`. */
	readonly createError?: (message: string) => Error;
}

/** Disjoint ascending row indices of an internal MLP validation split. */
export interface MlpValidationSplit {
	/** Rows used for training, ascending. */
	readonly trainIndices: Uint32Array;
	/** Rows held out for validation loss, ascending. */
	readonly validationIndices: Uint32Array;
}

/**
 * Split a fit's rows into training and validation rows for per-epoch validation loss.
 *
 * Classifiers use {@link stratifiedTrainTestSplit} seeded with `randomState ?? 0`, so its
 * `TrainingError`s (such as a class with one row) propagate. Regressors take
 * `nVal = ceil(validationFraction * rowCount)` rows from a seeded Fisher-Yates shuffle and
 * require `1 <= nVal <= rowCount - 1`. Both index sets are ascending.
 *
 * @param input - Task, rows, optional class codes, fraction and seed.
 * @returns Ascending training and validation indices covering every row once.
 * @throws {TrainingError} With `invalid-request` for an infeasible split, unless `createError`
 * supplies another error type for the regression case.
 * @example
 * ```ts
 * const { trainIndices, validationIndices } = splitMlpValidationRows({
 *   task: 'regression',
 *   rowCount: 10,
 *   validationFraction: 0.2,
 *   randomState: 3
 * });
 * ```
 * @internal
 */
export function splitMlpValidationRows(input: MlpValidationSplitInput): MlpValidationSplit {
	const seed = input.randomState ?? 0;
	if (input.task === 'classification') {
		if (!input.targetCodes)
			throw new TrainingError('invalid-request', 'targetCodes are required.');
		const split = stratifiedTrainTestSplit(input.targetCodes, {
			testRatio: input.validationFraction,
			randomState: seed
		});
		return { trainIndices: split.trainIndices, validationIndices: split.testIndices };
	}
	const rows = input.rowCount;
	const validationCount = Math.ceil(input.validationFraction * rows);
	if (validationCount < 1 || validationCount > rows - 1) {
		const message = `validationFraction ${input.validationFraction} leaves ${validationCount} validation rows of ${rows}; both sets need at least one row.`;
		throw input.createError
			? input.createError(message)
			: new TrainingError('invalid-request', message);
	}
	const indices = Array.from({ length: rows }, (_, index) => index);
	shuffle(indices, createRandom(seed | 0));
	const validation = Uint32Array.from(indices.slice(0, validationCount)).sort();
	const train = Uint32Array.from(indices.slice(validationCount)).sort();
	return { trainIndices: train, validationIndices: validation };
}
