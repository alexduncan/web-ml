import type { DistanceMetric } from './types';
import { minkowskiDistance } from './neighbor-search';

/** Internal index algorithm; brute force has no index. @internal */
export type TreeNeighborAlgorithm = 'kd_tree' | 'ball_tree';
/** Worker-built numeric index; semantic arrays are trusted only for fresh worker results. @internal */
export interface RuntimeNeighborIndexState {
	readonly version: 1;
	readonly algorithm: TreeNeighborAlgorithm;
	readonly leafSize: number;
	readonly levels: number;
	readonly permutation: Uint32Array;
	readonly lower: Float64Array;
	readonly upper: Float64Array;
	readonly centroids?: Float64Array;
	readonly radii?: Float64Array;
}
/** JSON-safe index metadata with no derived arrays. @internal */
export interface CompactNeighborIndexState {
	readonly version: 1;
	readonly algorithm: TreeNeighborAlgorithm;
	readonly leafSize: number;
	readonly levels: number;
	readonly permutation: number[];
}
/** One worker index-build snapshot. @internal */
export interface NeighborBuildProgress {
	readonly completed: number;
	readonly total: number;
	readonly indexDepth: number;
	readonly indexNodes: number;
	readonly indexLeaves: number;
}

let testOperations: { builds: number; certifications: number; geometries: number } | undefined;

/** Enable internal index operation counters for tests.
 * @param counters - Mutable counters, or undefined to disable counting.
 * @returns Nothing.
 * @throws This function does not throw.
 * @example
 * ```ts
 * setNeighborIndexCounters({ builds: 0, certifications: 0, geometries: 0 });
 * ```
 * @internal
 */
export function setNeighborIndexCounters(counters?: {
	builds: number;
	certifications: number;
	geometries: number;
}): void {
	testOperations = counters;
}

/** Resolve checked complete-tree dimensions and packed output size.
 * @param rows - Number of fitting rows.
 * @param columns - Number of features.
 * @param leafSize - Minimum leaf-size option.
 * @param algorithm - Index family.
 * @returns Tree levels, node count and packed Float64 element count.
 * @throws {RangeError} If sizes are invalid or unsafe to allocate.
 * @example
 * ```ts
 * neighborIndexLayout(10, 2, 2, 'kd_tree');
 * ```
 * @internal
 */
export function neighborIndexLayout(
	rows: number,
	columns: number,
	leafSize: number,
	algorithm: TreeNeighborAlgorithm
): { levels: number; nodes: number; length: number } {
	if (
		!Number.isSafeInteger(rows) ||
		rows < 1 ||
		rows > 0xffffffff ||
		!Number.isSafeInteger(columns) ||
		columns < 1 ||
		!Number.isSafeInteger(leafSize) ||
		leafSize < 1 ||
		(algorithm !== 'kd_tree' && algorithm !== 'ball_tree')
	)
		throw new RangeError('Invalid neighbour index dimensions.');
	const levels = 1 + Math.floor(Math.log2(Math.max(1, (rows - 1) / leafSize)));
	const nodes = 2 ** levels - 1;
	const length =
		rows + (algorithm === 'kd_tree' ? 2 * nodes * columns : 3 * nodes * columns + nodes);
	if (
		!Number.isSafeInteger(nodes) ||
		!Number.isSafeInteger(rows * columns * 8) ||
		rows * columns > 0xffffffff ||
		!Number.isSafeInteger(length) ||
		length > 0xffffffff ||
		!Number.isSafeInteger(length * 8)
	)
		throw new RangeError('Neighbour index allocation is too large.');
	return { levels, nodes, length };
}

function validatePermutation(permutation: Uint32Array, rows: number): void {
	if (permutation.length !== rows) throw new RangeError('Invalid neighbour permutation length.');
	const seen = new Uint8Array(rows);
	for (const row of permutation) {
		if (row >= rows || seen[row]) throw new RangeError('Invalid neighbour permutation.');
		seen[row] = 1;
	}
}

/** Validate compact JSON metadata and take owned copies without reconstructing bounds.
 * @param value - Untrusted JSON value.
 * @param rows - Retained training-row count.
 * @param columns - Retained feature count.
 * @param algorithm - Configured tree algorithm.
 * @param leafSize - Configured leaf size.
 * @returns Owned compact metadata.
 * @throws {Error} If fields, layout or permutation are invalid.
 * @example
 * ```ts
 * parseCompactNeighborIndex(json.index, 10, 2, 'kd_tree', 2);
 * ```
 * @internal
 */
export function parseCompactNeighborIndex(
	value: unknown,
	rows: number,
	columns: number,
	algorithm: TreeNeighborAlgorithm,
	leafSize: number
): CompactNeighborIndexState {
	if (!value || typeof value !== 'object' || Array.isArray(value))
		throw new Error('Invalid compact neighbour index.');
	const record = value as Record<string, unknown>;
	const keys = Object.keys(record).sort();
	if (
		keys.join(',') !== 'algorithm,leafSize,levels,permutation,version' ||
		record.version !== 1 ||
		record.algorithm !== algorithm ||
		record.leafSize !== leafSize ||
		record.levels !== neighborIndexLayout(rows, columns, leafSize, algorithm).levels ||
		!Array.isArray(record.permutation) ||
		record.permutation.length !== rows ||
		!record.permutation.every(
			(value: unknown) =>
				typeof value === 'number' &&
				Number.isSafeInteger(value) &&
				value >= 0 &&
				value < rows
		)
	)
		throw new Error('Invalid compact neighbour index.');
	const permutation = Uint32Array.from(record.permutation);
	validatePermutation(permutation, rows);
	return {
		version: 1,
		algorithm,
		leafSize,
		levels: record.levels,
		permutation: Array.from(permutation)
	};
}

/** Convert a runtime index to JSON-safe metadata.
 * @param index - Validated runtime index.
 * @returns An owned compact state with no derived arrays.
 * @throws This function does not throw for a validated index.
 * @example
 * ```ts
 * compactNeighborIndex(index);
 * ```
 * @internal
 */
export function compactNeighborIndex(index: RuntimeNeighborIndexState): CompactNeighborIndexState {
	return {
		version: 1,
		algorithm: index.algorithm,
		leafSize: index.leafSize,
		levels: index.levels,
		permutation: Array.from(index.permutation)
	};
}

/** Validate runtime shape and copy arrays without any numerical index construction.
 * @param value - Runtime-shaped index from a worker or cache.
 * @param rows - Retained training-row count.
 * @param columns - Retained feature count.
 * @param algorithm - Configured tree algorithm.
 * @param leafSize - Configured leaf size.
 * @returns An owned structurally validated state.
 * @throws {Error} If metadata, arrays or permutation are invalid.
 * @example
 * ```ts
 * copyRuntimeNeighborIndex(payload, 10, 2, 'kd_tree', 2);
 * ```
 * @internal
 */
export function copyRuntimeNeighborIndex(
	value: unknown,
	rows: number,
	columns: number,
	algorithm: TreeNeighborAlgorithm,
	leafSize: number
): RuntimeNeighborIndexState {
	if (!value || typeof value !== 'object') throw new Error('Invalid runtime neighbour index.');
	const state = value as Partial<RuntimeNeighborIndexState>;
	const { levels, nodes } = neighborIndexLayout(rows, columns, leafSize, algorithm);
	if (
		state.version !== 1 ||
		state.algorithm !== algorithm ||
		state.leafSize !== leafSize ||
		state.levels !== levels ||
		!(state.permutation instanceof Uint32Array) ||
		!(state.lower instanceof Float64Array) ||
		!(state.upper instanceof Float64Array) ||
		state.lower.length !== nodes * columns ||
		state.upper.length !== nodes * columns ||
		!state.lower.every(Number.isFinite) ||
		!state.upper.every(Number.isFinite)
	)
		throw new Error('Invalid runtime neighbour index.');
	validatePermutation(state.permutation, rows);
	for (let i = 0; i < state.lower.length; i++)
		if (state.lower[i]! > state.upper[i]!) throw new Error('Invalid neighbour bounds.');
	if (
		algorithm === 'ball_tree' &&
		(!(state.centroids instanceof Float64Array) ||
			!(state.radii instanceof Float64Array) ||
			state.centroids.length !== nodes * columns ||
			state.radii.length !== nodes ||
			!state.centroids.every(Number.isFinite) ||
			!state.radii.every((value) => value >= 0 && !Number.isNaN(value)))
	)
		throw new Error('Invalid ball index arrays.');
	if (algorithm === 'kd_tree' && (state.centroids !== undefined || state.radii !== undefined))
		throw new Error('Unexpected ball index arrays.');
	return {
		version: 1,
		algorithm,
		leafSize,
		levels,
		permutation: state.permutation.slice(),
		lower: state.lower.slice(),
		upper: state.upper.slice(),
		...(state.centroids && state.radii
			? { centroids: state.centroids.slice(), radii: state.radii.slice() }
			: {})
	};
}

/** Pack worker-built arrays in their version-1 wire order.
 * @param index - Runtime index.
 * @returns Owned packed Float64 values.
 * @throws This function does not throw for a validated index.
 * @example
 * ```ts
 * packNeighborIndex(index);
 * ```
 * @internal
 */
export function packNeighborIndex(index: RuntimeNeighborIndexState): Float64Array {
	const arrays: ArrayLike<number>[] =
		index.algorithm === 'kd_tree'
			? [index.permutation, index.lower, index.upper]
			: [index.permutation, index.centroids!, index.radii!, index.lower, index.upper];
	const output = new Float64Array(arrays.reduce((sum, array) => sum + array.length, 0));
	let offset = 0;
	for (const array of arrays) {
		output.set(array, offset);
		offset += array.length;
	}
	return output;
}

/** Unpack and structurally validate a worker result.
 * @param packed - Packed worker values.
 * @param rows - Training rows.
 * @param columns - Feature count.
 * @param algorithm - Index family.
 * @param leafSize - Leaf size.
 * @returns Owned runtime arrays.
 * @throws {Error} If lengths or structural fields are invalid.
 * @example
 * ```ts
 * unpackNeighborIndex(packed, 10, 2, 'kd_tree', 2);
 * ```
 * @internal
 */
export function unpackNeighborIndex(
	packed: Float64Array,
	rows: number,
	columns: number,
	algorithm: TreeNeighborAlgorithm,
	leafSize: number
): RuntimeNeighborIndexState {
	const { levels, nodes, length } = neighborIndexLayout(rows, columns, leafSize, algorithm);
	if (packed.length !== length) throw new Error('Invalid packed neighbour index length.');
	const rawPermutation = packed.subarray(0, rows);
	if (!rawPermutation.every((value) => Number.isSafeInteger(value) && value >= 0 && value < rows))
		throw new Error('Invalid packed permutation.');
	let offset = rows;
	const take = (size: number) => {
		const result = packed.slice(offset, offset + size);
		offset += size;
		return result;
	};
	const permutation = Uint32Array.from(rawPermutation);
	const centroids = algorithm === 'ball_tree' ? take(nodes * columns) : undefined;
	const radii = algorithm === 'ball_tree' ? take(nodes) : undefined;
	const lower = take(nodes * columns),
		upper = take(nodes * columns);
	return copyRuntimeNeighborIndex(
		{ version: 1, algorithm, leafSize, levels, permutation, lower, upper, centroids, radii },
		rows,
		columns,
		algorithm,
		leafSize
	);
}

interface NodeRange {
	readonly node: number;
	readonly start: number;
	readonly end: number;
	readonly depth: number;
}

function cancelIfRequested(isCancelled: () => boolean): void {
	if (isCancelled()) throw new Error('__WEB_ML_CANCELLED__');
}

function nodeGeometry(
	points: Float64Array,
	columns: number,
	permutation: Uint32Array,
	start: number,
	end: number,
	algorithm: TreeNeighborAlgorithm,
	metric: DistanceMetric,
	p: number
): { lower: Float64Array; upper: Float64Array; centroid?: Float64Array; radius?: number } {
	if (testOperations) testOperations.geometries++;
	const lower = new Float64Array(columns).fill(Infinity),
		upper = new Float64Array(columns).fill(-Infinity);
	for (let position = start; position < end; position++)
		for (let col = 0; col < columns; col++) {
			const value = points[permutation[position]! * columns + col]!;
			lower[col] = Math.min(lower[col]!, value);
			upper[col] = Math.max(upper[col]!, value);
		}
	if (algorithm === 'kd_tree') return { lower, upper };
	const centroid = new Float64Array(columns);
	for (let col = 0; col < columns; col++) {
		const scale = Math.max(Math.abs(lower[col]!), Math.abs(upper[col]!));
		if (scale === 0) continue;
		let sum = 0;
		for (let position = start; position < end; position++)
			sum += points[permutation[position]! * columns + col]! / scale;
		const normalized = Math.max(-1, Math.min(1, sum / (end - start)));
		centroid[col] = Math.max(lower[col]!, Math.min(upper[col]!, normalized * scale));
	}
	let radius = 0;
	for (let position = start; position < end; position++) {
		const row = permutation[position]!;
		radius = Math.max(
			radius,
			minkowskiDistance(
				centroid,
				points.subarray(row * columns, (row + 1) * columns),
				metric,
				p
			)
		);
	}
	return { lower, upper, centroid, radius };
}

/** Build a deterministic complete KD/Ball index in a compute worker.
 * @param points - Finite row-major fitting coordinates.
 * @param rows - Number of rows.
 * @param columns - Feature count.
 * @param algorithm - Tree family.
 * @param leafSize - Minimum configured leaf size.
 * @param metric - Configured point metric used for ball radii.
 * @param p - Minkowski exponent.
 * @param isCancelled - Cooperative cancellation check.
 * @param report - Optional build snapshot callback.
 * @returns A worker-certified runtime index with owned arrays.
 * @throws {Error} If dimensions/data are invalid or cancellation is requested.
 * @example
 * ```ts
 * buildNeighborIndex(points, rows, columns, 'kd_tree', 30, 'euclidean', 2);
 * ```
 * @internal
 */
export function buildNeighborIndex(
	points: Float64Array,
	rows: number,
	columns: number,
	algorithm: TreeNeighborAlgorithm,
	leafSize: number,
	metric: DistanceMetric,
	p: number,
	isCancelled: () => boolean = () => false,
	report?: (update: NeighborBuildProgress) => void
): RuntimeNeighborIndexState {
	if (testOperations) testOperations.builds++;
	const { levels, nodes } = neighborIndexLayout(rows, columns, leafSize, algorithm);
	if (points.length !== rows * columns || !points.every(Number.isFinite))
		throw new Error('Invalid neighbour fitting coordinates.');
	const permutation = Uint32Array.from({ length: rows }, (_, index) => index);
	const lower = new Float64Array(nodes * columns),
		upper = new Float64Array(nodes * columns);
	const centroids = algorithm === 'ball_tree' ? new Float64Array(nodes * columns) : undefined;
	const radii = algorithm === 'ball_tree' ? new Float64Array(nodes) : undefined;
	let completed = 0,
		built = 0,
		leaves = 0,
		deepest = 0,
		partitionSteps = 0;
	const stack: NodeRange[] = [{ node: 0, start: 0, end: rows, depth: 0 }];
	const leafStart = 2 ** (levels - 1) - 1;
	const compareRows = (left: number, right: number, column: number) => {
		if ((++partitionSteps & 4095) === 0) cancelIfRequested(isCancelled);
		const a = points[left * columns + column]!,
			b = points[right * columns + column]!;
		return a < b ? -1 : a > b ? 1 : left - right;
	};
	while (stack.length) {
		cancelIfRequested(isCancelled);
		const current = stack.pop()!;
		const geometry = nodeGeometry(
			points,
			columns,
			permutation,
			current.start,
			current.end,
			algorithm,
			metric,
			p
		);
		lower.set(geometry.lower, current.node * columns);
		upper.set(geometry.upper, current.node * columns);
		if (centroids && radii) {
			centroids.set(geometry.centroid!, current.node * columns);
			radii[current.node] = geometry.radius!;
		}
		built++;
		deepest = Math.max(deepest, current.depth);
		if (current.node >= leafStart) {
			leaves++;
			completed += current.end - current.start;
			report?.({
				completed,
				total: rows,
				indexDepth: deepest,
				indexNodes: built,
				indexLeaves: leaves
			});
			continue;
		}
		let dimension = 0,
			spread = geometry.upper[0]! - geometry.lower[0]!;
		for (let col = 1; col < columns; col++) {
			const next = geometry.upper[col]! - geometry.lower[col]!;
			if (next > spread) {
				spread = next;
				dimension = col;
			}
		}
		const middle = current.start + Math.floor((current.end - current.start) / 2);
		let lo = current.start,
			hi = current.end - 1,
			depth = 0;
		const maxDepth = 2 * Math.ceil(Math.log2(current.end - current.start));
		while (lo < hi) {
			if (++depth > maxDepth) {
				const sorted = Array.from(permutation.subarray(lo, hi + 1)).sort((a, b) =>
					compareRows(a, b, dimension)
				);
				permutation.set(sorted, lo);
				break;
			}
			const pivotCandidates = [
				permutation[lo]!,
				permutation[Math.floor((lo + hi) / 2)]!,
				permutation[hi]!
			].sort((a, b) => compareRows(a, b, dimension));
			const pivot = pivotCandidates[1]!;
			let left = lo,
				right = hi;
			while (left <= right) {
				while (compareRows(permutation[left]!, pivot, dimension) < 0) left++;
				while (compareRows(permutation[right]!, pivot, dimension) > 0) right--;
				if (left <= right) {
					const value = permutation[left]!;
					permutation[left] = permutation[right]!;
					permutation[right] = value;
					left++;
					right--;
				}
				if ((++partitionSteps & 4095) === 0) cancelIfRequested(isCancelled);
			}
			if (middle <= right) hi = right;
			else if (middle >= left) lo = left;
			else break;
		}
		stack.push(
			{
				node: 2 * current.node + 2,
				start: middle,
				end: current.end,
				depth: current.depth + 1
			},
			{
				node: 2 * current.node + 1,
				start: current.start,
				end: middle,
				depth: current.depth + 1
			}
		);
	}
	// Descendant partitioning changes permutation order. Recompute ball means in the final
	// order so their floating-point sums are reproducible on certification.
	if (centroids && radii) {
		const pending: NodeRange[] = [{ node: 0, start: 0, end: rows, depth: 0 }];
		while (pending.length) {
			cancelIfRequested(isCancelled);
			const current = pending.pop()!;
			const geometry = nodeGeometry(
				points,
				columns,
				permutation,
				current.start,
				current.end,
				algorithm,
				metric,
				p
			);
			centroids.set(geometry.centroid!, current.node * columns);
			radii[current.node] = geometry.radius!;
			if (current.node < leafStart) {
				const middle = current.start + Math.floor((current.end - current.start) / 2);
				pending.push(
					{
						node: 2 * current.node + 2,
						start: middle,
						end: current.end,
						depth: current.depth + 1
					},
					{
						node: 2 * current.node + 1,
						start: current.start,
						end: middle,
						depth: current.depth + 1
					}
				);
			}
		}
	}
	const index: RuntimeNeighborIndexState = {
		version: 1,
		algorithm,
		leafSize,
		levels,
		permutation,
		lower,
		upper,
		...(centroids && radii ? { centroids, radii } : {})
	};
	certifyNeighborIndex(index, points, rows, columns, metric, p, isCancelled);
	return index;
}

/** Certify worker-built semantic arrays against fitting rows before export.
 * @param index - Structurally valid worker index.
 * @param points - Finite fitting coordinates.
 * @param rows - Training-row count.
 * @param columns - Feature count.
 * @param metric - Radius metric.
 * @param p - Minkowski exponent.
 * @param isCancelled - Cooperative cancellation check.
 * @returns Nothing after successful certification.
 * @throws {Error} If a bound, centre, radius or permutation is invalid, or on cancellation.
 * @example
 * ```ts
 * certifyNeighborIndex(index, points, rows, columns, 'euclidean', 2);
 * ```
 * @internal
 */
export function certifyNeighborIndex(
	index: RuntimeNeighborIndexState,
	points: Float64Array,
	rows: number,
	columns: number,
	metric: DistanceMetric,
	p: number,
	isCancelled: () => boolean = () => false
): void {
	if (testOperations) testOperations.certifications++;
	copyRuntimeNeighborIndex(index, rows, columns, index.algorithm, index.leafSize);
	if (points.length !== rows * columns || !points.every(Number.isFinite))
		throw new Error('Invalid neighbour fitting coordinates.');
	const leafStart = 2 ** (index.levels - 1) - 1;
	const stack: NodeRange[] = [{ node: 0, start: 0, end: rows, depth: 0 }];
	while (stack.length) {
		cancelIfRequested(isCancelled);
		const current = stack.pop()!;
		const geometry = nodeGeometry(
			points,
			columns,
			index.permutation,
			current.start,
			current.end,
			index.algorithm,
			metric,
			p
		);
		for (let col = 0; col < columns; col++) {
			const offset = current.node * columns + col;
			if (
				index.lower[offset] !== geometry.lower[col] ||
				index.upper[offset] !== geometry.upper[col] ||
				(index.centroids && index.centroids[offset] !== geometry.centroid![col])
			)
				throw new Error('Neighbour index failed semantic certification.');
		}
		if (index.radii && index.radii[current.node] !== geometry.radius)
			throw new Error('Neighbour radius failed semantic certification.');
		if (current.node < leafStart) {
			const middle = current.start + Math.floor((current.end - current.start) / 2);
			stack.push(
				{
					node: 2 * current.node + 2,
					start: middle,
					end: current.end,
					depth: current.depth + 1
				},
				{
					node: 2 * current.node + 1,
					start: current.start,
					end: middle,
					depth: current.depth + 1
				}
			);
		}
	}
}
