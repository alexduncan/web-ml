import { ArrayStorage, NDArrayCore, add, multiply, subtract } from 'numpy-ts/core';

/** Computes a finite Euclidean norm using scaled accumulation.
 * @param values - Owned or borrowed numeric values to read.
 * @returns The norm, or undefined for a non-finite input or result.
 * @throws This function does not throw.
 * @example
 * ```ts
 * finiteNorm(new Float64Array([3, 4])); // 5
 * ```
 * @internal
 */
export function finiteNorm(values: Float64Array): number | undefined {
	let scale = 0;
	let sum = 1;
	for (const value of values) {
		const magnitude = Math.abs(value);
		if (!Number.isFinite(magnitude)) return undefined;
		if (magnitude === 0) continue;
		if (scale < magnitude) {
			sum = 1 + sum * (scale / magnitude) ** 2;
			scale = magnitude;
		} else sum += (magnitude / scale) ** 2;
	}
	const result = scale === 0 ? 0 : scale * Math.sqrt(sum);
	return Number.isFinite(result) ? result : undefined;
}

/** Adds equally sized partial vectors in their supplied deterministic order.
 * @param partials - Partial vectors to reduce.
 * @returns An owned sum, or undefined if a value or result is non-finite.
 * @throws {RangeError} If vector lengths differ.
 * @example
 * ```ts
 * sumFiniteVectors([new Float64Array([1]), new Float64Array([2])]);
 * ```
 * @internal
 */
export function sumFiniteVectors(partials: readonly Float64Array[]): Float64Array | undefined {
	const length = partials[0]?.length ?? 0;
	let result = new Float64Array(length);
	for (const partial of partials) {
		if (partial.length !== length) throw new RangeError('Vector lengths must match.');
		if (!partial.every(Number.isFinite)) return undefined;
		const vector = (values: Float64Array) =>
			NDArrayCore.fromStorage(new ArrayStorage(values, [length], [1], 0, 'float64'));
		const sum = add(vector(result), vector(partial)) as NDArrayCore;
		result = Float64Array.from(sum.copy().data as ArrayLike<number>, Number);
		if (!result.every(Number.isFinite)) return undefined;
	}
	return result;
}

/** Computes the uniform mean of per-output R² values from sums of squares.
 * @param sse - Residual sums of squares.
 * @param sst - Total sums of squares.
 * @returns A finite score, or undefined for invalid inputs or results.
 * @throws {RangeError} If vector lengths differ.
 * @example
 * ```ts
 * finiteR2(new Float64Array([0]), new Float64Array([0])); // 1
 * ```
 * @internal
 */
export function finiteR2(sse: Float64Array, sst: Float64Array): number | undefined {
	if (sse.length !== sst.length) throw new RangeError('Vector lengths must match.');
	if (sse.length === 0) return undefined;
	let sum = 0;
	for (let i = 0; i < sse.length; i++) {
		const residual = sse[i]!;
		const total = sst[i]!;
		if (!Number.isFinite(residual) || !Number.isFinite(total) || residual < 0 || total < 0)
			return undefined;
		sum += total === 0 ? (residual === 0 ? 1 : 0) : 1 - residual / total;
	}
	const result = sum / sse.length;
	return Number.isFinite(result) ? result : undefined;
}

/** Computes the norm of a full parameter change.
 * @param next - Updated parameters.
 * @param previous - Parameters before the update.
 * @returns The finite norm, or undefined.
 * @throws {RangeError} If dimensions differ.
 * @example
 * ```ts
 * finiteParameterChange(new Float64Array([2]), new Float64Array([1]));
 * ```
 * @internal
 */
export function finiteParameterChange(
	next: Float64Array,
	previous: Float64Array
): number | undefined {
	if (next.length !== previous.length) throw new RangeError('Vector lengths must match.');
	const vector = (values: Float64Array) =>
		NDArrayCore.fromStorage(new ArrayStorage(values, [values.length], [1], 0, 'float64'));
	const difference = subtract(vector(next), vector(previous)) as NDArrayCore;
	return finiteNorm(Float64Array.from(difference.copy().data as ArrayLike<number>, Number));
}

/** Computes the norm of a regularized smooth gradient.
 * @param gradient - Unregularized summed gradient.
 * @param parameters - Pre-update parameters.
 * @param mask - One for regularized parameters and zero otherwise.
 * @param rate - L2 regularization rate.
 * @returns The finite norm, or undefined.
 * @throws {RangeError} If dimensions differ.
 * @example
 * ```ts
 * finiteRegularizedGradient(new Float64Array([1]), new Float64Array([2]), new Float64Array([1]), 0.5);
 * ```
 * @internal
 */
export function finiteRegularizedGradient(
	gradient: Float64Array,
	parameters: Float64Array,
	mask: Float64Array,
	rate: number
): number | undefined {
	if (gradient.length !== parameters.length || gradient.length !== mask.length)
		throw new RangeError('Vector lengths must match.');
	const vector = (values: Float64Array) =>
		NDArrayCore.fromStorage(new ArrayStorage(values, [values.length], [1], 0, 'float64'));
	const value = add(
		vector(gradient),
		multiply(multiply(vector(parameters), vector(mask)) as NDArrayCore, rate) as NDArrayCore
	) as NDArrayCore;
	return finiteNorm(Float64Array.from(value.copy().data as ArrayLike<number>, Number));
}
