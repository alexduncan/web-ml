import type { DistanceMetric } from './types';
import type { RuntimeNeighborIndexState } from './neighbor-index';

let testDistanceCounter: { count: number } | undefined;

/** Install an internal operation counter for tests.
 * @param counter - Counter to increment, or undefined to disable it.
 * @returns Nothing.
 * @throws This function does not throw.
 * @example
 * ```ts
 * setNeighborDistanceCounter({ count: 0 });
 * ```
 * @internal
 */
export function setNeighborDistanceCounter(counter?: { count: number }): void {
	testDistanceCounter = counter;
}

/** A neighbour's original row index and unchanged point distance. @internal */
export interface Neighbor {
	readonly index: number;
	readonly distance: number;
}

/** Compute the existing KNN point distance in dimension order.
 * @param left - Query coordinates.
 * @param right - Point coordinates.
 * @param metric - Configured distance metric.
 * @param p - Minkowski exponent.
 * @returns The distance, including legacy non-finite arithmetic.
 * @throws This function does not throw for equal-length inputs.
 * @example
 * ```ts
 * minkowskiDistance(new Float64Array([0]), new Float64Array([2]), 'euclidean', 2);
 * ```
 * @internal
 */
export function minkowskiDistance(
	left: ArrayLike<number>,
	right: ArrayLike<number>,
	metric: DistanceMetric,
	p: number
): number {
	if (metric === 'manhattan' || (metric === 'minkowski' && p === 1)) {
		let sum = 0;
		for (let i = 0; i < left.length; i++) sum += Math.abs(left[i]! - right[i]!);
		return sum;
	}
	if (metric === 'euclidean' || (metric === 'minkowski' && p === 2)) {
		let sum = 0;
		for (let i = 0; i < left.length; i++) {
			const diff = left[i]! - right[i]!;
			sum += diff * diff;
		}
		return Math.sqrt(sum);
	}
	let sum = 0;
	for (let i = 0; i < left.length; i++) sum += Math.pow(Math.abs(left[i]! - right[i]!), p);
	return Math.pow(sum, 1 / p);
}

function compare(a: Neighbor, b: Neighbor): number {
	return a.distance === b.distance ? a.index - b.index : a.distance - b.distance;
}

/** Find exact neighbours using certified boxes or an exhaustive fallback.
 * @param points - Owned row-major training coordinates.
 * @param rows - Number of training rows.
 * @param columns - Features per row.
 * @param query - Query coordinates.
 * @param k - Requested neighbour count, including legacy unusual overrides.
 * @param metric - Configured metric.
 * @param p - Minkowski exponent.
 * @param index - Optional structurally validated index.
 * @param certified - Internal origin decision allowing worker-certified boxes to prune.
 * @param counter - Optional test counter incremented for each point distance.
 * @returns Neighbours in the legacy stable distance/index order.
 * @throws {RangeError} If point or query dimensions do not match.
 * @example
 * ```ts
 * queryNeighbors(new Float64Array([0, 2]), 2, 1, new Float64Array([1]), 1, 'euclidean', 2);
 * ```
 * @internal
 */
export function queryNeighbors(
	points: Float64Array,
	rows: number,
	columns: number,
	query: ArrayLike<number>,
	k: number,
	metric: DistanceMetric,
	p: number,
	index?: RuntimeNeighborIndexState,
	certified = false,
	counter?: { count: number }
): Neighbor[] {
	if (points.length !== rows * columns || query.length !== columns)
		throw new RangeError('Neighbour dimensions do not match.');
	const distance = (row: number) => {
		if (counter) counter.count++;
		if (testDistanceCounter) testDistanceCounter.count++;
		return minkowskiDistance(
			query,
			points.subarray(row * columns, (row + 1) * columns),
			metric,
			p
		);
	};
	const finite = Array.from(query).every(Number.isFinite);
	const ordinaryK = Number.isInteger(k) && k >= 1 && k <= rows;
	if (!index || !certified || !finite || !ordinaryK) {
		const all = Array.from({ length: rows }, (_, row) => ({
			index: row,
			distance: distance(row)
		}));
		// NaN comparisons preserve the old stable sort for non-finite queries.
		all.sort(!finite || !ordinaryK ? (a, b) => a.distance - b.distance : compare);
		return all.slice(0, k);
	}
	const heap: Neighbor[] = [];
	const offer = (candidate: Neighbor) => {
		if (heap.length < k) {
			heap.push(candidate);
			let child = heap.length - 1;
			while (child > 0) {
				const parent = Math.floor((child - 1) / 2);
				if (compare(heap[parent]!, heap[child]!) >= 0) break;
				[heap[parent], heap[child]] = [heap[child]!, heap[parent]!];
				child = parent;
			}
		} else if (compare(candidate, heap[0]!) < 0) {
			heap[0] = candidate;
			let parent = 0;
			for (;;) {
				const left = 2 * parent + 1,
					right = left + 1;
				if (left >= heap.length) break;
				const child =
					right < heap.length && compare(heap[right]!, heap[left]!) > 0 ? right : left;
				if (compare(heap[parent]!, heap[child]!) >= 0) break;
				[heap[parent], heap[child]] = [heap[child]!, heap[parent]!];
				parent = child;
			}
		}
	};
	// Each box gap is no greater than the corresponding point-coordinate difference.
	// Squaring, nonnegative addition in the same order, and sqrt are monotone in IEEE-754,
	// including zeros, underflow and overflow. Strict comparison preserves equal-distance ties.
	const canPrune = metric === 'euclidean' || metric === 'manhattan';
	const bound = (node: number) => {
		let sum = 0;
		for (let col = 0; col < columns; col++) {
			const value = query[col]!,
				low = index.lower[node * columns + col]!,
				high = index.upper[node * columns + col]!;
			const gap =
				value < low ? Math.abs(value - low) : value > high ? Math.abs(value - high) : 0;
			sum += metric === 'euclidean' ? gap * gap : gap;
		}
		return metric === 'euclidean' ? Math.sqrt(sum) : sum;
	};
	const leafStart = 2 ** (index.levels - 1) - 1;
	const stack = [{ node: 0, start: 0, end: rows }];
	while (stack.length) {
		const current = stack.pop()!;
		const lower = canPrune ? bound(current.node) : 0;
		if (canPrune && heap.length === k && !Number.isNaN(lower) && lower > heap[0]!.distance)
			continue;
		if (current.node >= leafStart) {
			for (let i = current.start; i < current.end; i++) {
				const row = index.permutation[i]!;
				offer({ index: row, distance: distance(row) });
			}
		} else {
			const mid = current.start + Math.floor((current.end - current.start) / 2),
				left = 2 * current.node + 1,
				right = left + 1;
			const leftNode = { node: left, start: current.start, end: mid },
				rightNode = { node: right, start: mid, end: current.end };
			if (canPrune && bound(right) < bound(left)) stack.push(leftNode, rightNode);
			else stack.push(rightNode, leftNode);
		}
	}
	return heap.sort(compare);
}
