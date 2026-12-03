import {
	copyRuntimeNeighborIndex,
	parseCompactNeighborIndex,
	type CompactNeighborIndexState,
	type RuntimeNeighborIndexState
} from './neighbor-index';
import type { NeighborAlgorithm } from './types';

/** Internal call-site provenance, never read from model payloads. @internal */
export type NeighborHydrationOrigin = 'worker-result' | 'untrusted-state';
interface NeighborModelState {
	readonly points: Float64Array;
	readonly compact?: CompactNeighborIndexState;
	readonly runtime?: RuntimeNeighborIndexState;
	readonly certified: boolean;
}
const states = new WeakMap<object, NeighborModelState>();

/** Install copied model rows and optionally a structurally checked worker index.
 * @param model - Owning fitted estimator.
 * @param rows - Retained nested training rows.
 * @param columns - Feature count.
 * @param algorithm - Configured algorithm.
 * @param leafSize - Configured leaf size.
 * @param compact - Untrusted compact JSON metadata.
 * @param runtime - Optional runtime-shaped arrays.
 * @param origin - Internal caller-selected provenance.
 * @returns Nothing; installs private owned state.
 * @throws {Error} If rows or index structure are invalid.
 * @example
 * ```ts
 * installNeighborModelState(model, rows, 2, 'brute', 30);
 * ```
 * @internal
 */
export function installNeighborModelState(
	model: object,
	rows: readonly unknown[],
	columns: number,
	algorithm: NeighborAlgorithm,
	leafSize: number,
	compact?: unknown,
	runtime?: unknown,
	origin: NeighborHydrationOrigin = 'untrusted-state'
): void {
	if (
		!Number.isSafeInteger(columns) ||
		columns < 0 ||
		!Number.isSafeInteger(rows.length * columns * 8)
	)
		throw new Error('Invalid neighbour model dimensions.');
	const points = new Float64Array(rows.length * columns);
	for (let row = 0; row < rows.length; row++) {
		const values = rows[row];
		if (
			!Array.isArray(values) ||
			values.length !== columns ||
			!values.every((value) => typeof value === 'number' && Number.isFinite(value))
		)
			throw new Error('Invalid neighbour training rows.');
		points.set(values, row * columns);
	}
	if (algorithm === 'brute') {
		if (compact !== undefined || runtime !== undefined)
			throw new Error('Brute neighbour state cannot contain an index.');
		states.set(model, { points, certified: false });
		return;
	}
	const metadata = parseCompactNeighborIndex(compact, rows.length, columns, algorithm, leafSize);
	const checked =
		runtime === undefined
			? undefined
			: copyRuntimeNeighborIndex(runtime, rows.length, columns, algorithm, leafSize);
	if (origin === 'worker-result' && !checked)
		throw new Error('Worker neighbour result is missing runtime index arrays.');
	if (
		origin === 'worker-result' &&
		checked &&
		!checked.permutation.every((value, index) => value === metadata.permutation[index])
	)
		throw new Error('Worker neighbour index metadata does not match runtime arrays.');
	states.set(model, {
		points,
		compact: metadata,
		...(origin === 'worker-result' && checked ? { runtime: checked } : {}),
		certified: origin === 'worker-result'
	});
}

/** Retrieve private neighbour query state.
 * @param model - Owning fitted estimator.
 * @returns Its installed state, or undefined before fitting.
 * @throws This function does not throw.
 * @example
 * ```ts
 * getNeighborModelState(model);
 * ```
 * @internal
 */
export function getNeighborModelState(model: object): NeighborModelState | undefined {
	return states.get(model);
}
