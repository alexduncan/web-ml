import type { NDArrayCore } from 'numpy-ts/core';

/** @internal Preferred row-dependent element budget (2 MiB of float64). */
export const KERNEL_CHUNK_ELEMENTS = 262_144;

/** @internal Collects numpy-ts temporaries for deterministic cleanup. */
export class TemporaryScope {
	private readonly values = new Set<NDArrayCore>();

	/**
	 * Register an array for disposal.
	 * @param value - Array to track.
	 * @returns The same array.
	 * @throws Never.
	 * @example
	 * ```ts
	 * const scope = new TemporaryScope();
	 * scope.dispose();
	 * ```
	 */
	track<T extends NDArrayCore>(value: T): T {
		this.values.add(value);
		return value;
	}

	/**
	 * Dispose tracked arrays in reverse order, ignoring individual errors.
	 * @returns Nothing.
	 * @throws Never.
	 * @example
	 * ```ts
	 * new TemporaryScope().dispose();
	 * ```
	 */
	dispose(): void {
		for (const value of Array.from(this.values).reverse()) {
			try {
				value.dispose();
			} catch {
				/* Continue cleanup. */
			}
		}
		this.values.clear();
	}
}

/**
 * Produce ascending half-open row ranges.
 * @param rows - Total rows.
 * @param widthPerRow - Elements per row.
 * @param budget - Maximum preferred elements per chunk.
 * @returns Row ranges covering the input.
 * @throws RangeError if an argument is invalid.
 * @example
 * ```ts
 * rowChunks(3, 2, 4); // [{ start: 0, end: 2 }, { start: 2, end: 3 }]
 * ```
 * @internal
 */
export function rowChunks(
	rows: number,
	widthPerRow: number,
	budget = KERNEL_CHUNK_ELEMENTS
): Array<{ start: number; end: number }> {
	if (
		![rows, widthPerRow, budget].every((v) => Number.isSafeInteger(v) && v >= 0) ||
		budget === 0
	)
		throw new RangeError('Invalid row chunk dimensions');
	const size = Math.max(1, Math.floor(budget / Math.max(1, widthPerRow)));
	const chunks: Array<{ start: number; end: number }> = [];
	for (let start = 0; start < rows;) {
		const end = Math.min(start + size, rows);
		chunks.push({ start, end });
		start = end;
	}
	return chunks;
}
