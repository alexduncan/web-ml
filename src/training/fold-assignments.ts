import { TrainingError } from './errors';
import { createRandom, shuffle } from './partitions';

/** Assign indicator rows with seeded iterative stratification.
 * @param targets - Row-major binary indicator values.
 * @param width - Number of labels per row.
 * @param foldCount - Number of nonempty partitions.
 * @param seed - Deterministic shuffle seed.
 * @returns One fold ID per source row.
 * @throws {TrainingError} If dimensions, values or label coverage are invalid.
 * @example
 * ```ts
 * createMultiLabelFoldAssignments(new Float64Array([0, 0, 1, 1]), 1, 2, 0);
 * ```
 * @internal
 */
export function createMultiLabelFoldAssignments(
	targets: Float64Array,
	width: number,
	foldCount: number,
	seed: number
): Uint32Array {
	const n = targets.length / width;
	if (
		!Number.isSafeInteger(width) ||
		width < 1 ||
		!Number.isInteger(n) ||
		!Number.isSafeInteger(foldCount) ||
		foldCount < 2 ||
		foldCount > n ||
		!Number.isFinite(seed)
	)
		throw new TrainingError('invalid-request', 'Invalid multi-label fold dimensions.');
	const totals = new Uint32Array(width);
	for (let row = 0; row < n; row++)
		for (let c = 0; c < width; c++) {
			const value = targets[row * width + c]!;
			if (value !== 0 && value !== 1)
				throw new TrainingError(
					'invalid-request',
					'Multi-label targets must contain only zero or one.'
				);
			totals[c]! += value;
		}
	for (let c = 0; c < width; c++)
		if (totals[c]! < foldCount || n - totals[c]! < foldCount)
			throw new TrainingError(
				'invalid-request',
				`Label ${c} needs at least ${foldCount} positive and negative rows.`
			);
	const desiredSizes = new Float64Array(foldCount).fill(n / foldCount),
		remainingPositive = totals.slice();
	const desiredLabels = Array.from({ length: foldCount }, () =>
		Float64Array.from(totals, (count) => count / foldCount)
	);
	const assignments = new Uint32Array(n).fill(0xffffffff),
		random = createRandom(seed);
	let remaining = n;
	const choose = (label?: number): number => {
		let best = -1,
			bestLabel = Number.NEGATIVE_INFINITY,
			bestSize = Number.NEGATIVE_INFINITY,
			ties = 0;
		for (let fold = 0; fold < foldCount; fold++) {
			const need = label === undefined ? 0 : desiredLabels[fold]![label]!,
				size = desiredSizes[fold]!;
			if (need > bestLabel || (need === bestLabel && size > bestSize)) {
				best = fold;
				bestLabel = need;
				bestSize = size;
				ties = 1;
			} else if (need === bestLabel && size === bestSize && random() < 1 / ++ties)
				best = fold;
		}
		return best;
	};
	const assign = (row: number, fold: number): void => {
		assignments[row] = fold;
		remaining--;
		desiredSizes[fold]!--;
		for (let c = 0; c < width; c++)
			if (targets[row * width + c] === 1) {
				desiredLabels[fold]![c]!--;
				remainingPositive[c]!--;
			}
	};
	while (remaining) {
		let label = -1,
			rarest = Number.POSITIVE_INFINITY;
		for (let c = 0; c < width; c++) {
			const count = remainingPositive[c]!;
			if (count > 0 && count < rarest) {
				rarest = count;
				label = c;
			}
		}
		const candidates: number[] = [];
		for (let row = 0; row < n; row++)
			if (
				assignments[row] === 0xffffffff &&
				(label < 0 || targets[row * width + label] === 1)
			)
				candidates.push(row);
		shuffle(candidates, random);
		for (const row of candidates) assign(row, choose(label < 0 ? undefined : label));
	}
	validateMultiLabelAssignments(targets, width, assignments, foldCount);
	return assignments;
}

/** Build reproducible, balanced fold assignments, optionally stratified by encoded class.
 * @param rowCount - Number of rows to assign.
 * @param foldCount - Number of folds.
 * @param seed - Deterministic pseudorandom seed.
 * @param labels - Optional discrete class value for each row.
 * @returns Fold ID for every row.
 * @throws {TrainingError} If the fold count exceeds a class group's row count.
 * @example
 * ```ts
 * const folds = createFoldAssignments(12, 3, 7, labels);
 * ```
 * @internal
 */
export function createFoldAssignments(
	rowCount: number,
	foldCount: number,
	seed: number,
	labels?: readonly number[]
): Uint32Array {
	if (
		!Number.isSafeInteger(rowCount) ||
		rowCount < 1 ||
		!Number.isSafeInteger(foldCount) ||
		foldCount < 2 ||
		foldCount > rowCount ||
		!Number.isFinite(seed) ||
		(labels !== undefined && labels.length !== rowCount)
	)
		throw new TrainingError(
			'invalid-request',
			'Fold assignment dimensions, labels, or seed are invalid.'
		);
	const groups = new Map<number, number[]>();
	if (labels) {
		for (let row = 0; row < rowCount; row += 1) {
			const label = labels[row]!;
			const group = groups.get(label) ?? [];
			group.push(row);
			groups.set(label, group);
		}
	} else {
		groups.set(
			0,
			Array.from({ length: rowCount }, (_, index) => index)
		);
	}
	const assignments = new Uint32Array(rowCount);
	const random = createRandom(seed);
	for (const label of [...groups.keys()].sort((left, right) => left - right)) {
		const group = groups.get(label)!;
		if (group.length < foldCount)
			throw new TrainingError(
				'invalid-request',
				`Class ${label} needs at least ${foldCount} rows for stratified folds.`
			);
		shuffle(group, random);
		for (let fold = 0; fold < foldCount; fold += 1) {
			const start = Math.floor((fold * group.length) / foldCount);
			const end = Math.floor(((fold + 1) * group.length) / foldCount);
			for (let index = start; index < end; index += 1) assignments[group[index]!] = fold;
		}
	}
	return assignments;
}

/** Return original row indices belonging to one side of a fold assignment.
 * @param assignments - Fold ID for each source row.
 * @param foldIndex - Selected held-out fold.
 * @param validation - Whether to return held-out rows or all remaining rows.
 * @returns Ordered source-row indices for the reqed side.
 * @throws This helper does not throw for valid fold assignments.
 * @example
 * ```ts
 * const heldOut = indicesForFold(assignments, 2, true);
 * ```
 * @internal
 */
export function indicesForFold(
	assignments: Uint32Array,
	foldIndex: number,
	validation: boolean
): Uint32Array {
	const indices = new Uint32Array(assignments.length);
	let count = 0;
	for (let row = 0; row < assignments.length; row += 1)
		if ((assignments[row] === foldIndex) === validation) indices[count++] = row;
	return indices.slice(0, count);
}

/** Derive independent deterministic seeds for each nested split.
 * @param seed - Root caller seed.
 * @param partition - Stable outer-fold ordinal.
 * @returns Unsigned 32-bit child seed.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const childSeed = deriveSeed(7, 2);
 * ```
 * @internal
 */
export function deriveSeed(seed: number, partition: number): number {
	let value = (Math.trunc(seed) ^ Math.imul(partition, 0x9e3779b1)) >>> 0;
	value ^= value >>> 16;
	value = Math.imul(value, 0x7feb352d);
	value ^= value >>> 15;
	return value >>> 0;
}

/** Validate indicator coverage in every held-out fold and its complement.
 * @param targets - Row-major binary indicator values.
 * @param width - Number of indicator columns.
 * @param assignments - Caller-provided fold ID for each row.
 * @param folds - Number of represented folds.
 * @returns Nothing when every split has both values for every label.
 * @throws {TrainingError} If dimensions, indicators or coverage are invalid.
 * @example
 * ```ts
 * validateMultiLabelAssignments(new Float64Array([0, 1, 0, 1]), 1, new Uint32Array([0, 0, 1, 1]), 2);
 * ```
 * @internal
 */
export function validateMultiLabelAssignments(
	targets: Float64Array,
	width: number,
	assignments: Uint32Array,
	folds: number
): void {
	const rows = assignments.length;
	if (
		!Number.isSafeInteger(width) ||
		width < 1 ||
		targets.length !== rows * width ||
		!Number.isSafeInteger(folds) ||
		folds < 2
	)
		throw new TrainingError('invalid-request', 'Invalid multi-label fold dimensions.');
	const sizes = new Uint32Array(folds),
		totals = new Uint32Array(width),
		positives = Array.from({ length: folds }, () => new Uint32Array(width));
	for (let row = 0; row < rows; row++) {
		const fold = assignments[row]!;
		if (fold >= folds)
			throw new TrainingError('invalid-request', 'Multi-label fold ID is out of range.');
		sizes[fold]!++;
		for (let c = 0; c < width; c++) {
			const value = targets[row * width + c]!;
			if (value !== 0 && value !== 1)
				throw new TrainingError(
					'invalid-request',
					'Multi-label targets must contain only zero or one.'
				);
			totals[c]! += value;
			positives[fold]![c]! += value;
		}
	}
	for (let c = 0; c < width; c++)
		if (totals[c]! < folds || rows - totals[c]! < folds)
			throw new TrainingError(
				'invalid-request',
				`Label ${c} needs at least ${folds} positive and negative rows.`
			);
	for (let fold = 0; fold < folds; fold++)
		for (let c = 0; c < width; c++) {
			const p = positives[fold]![c]!,
				complement = totals[c]! - p;
			if (
				!sizes[fold] ||
				p === 0 ||
				p === sizes[fold] ||
				complement === 0 ||
				complement === rows - sizes[fold]!
			)
				throw new TrainingError(
					'invalid-request',
					`Label ${c} lacks positive or negative coverage in fold ${fold}.`
				);
		}
}
