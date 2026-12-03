import { array, NDArrayCore, reshape } from 'numpy-ts/core';
import type {
	ClassificationLabel,
	MatrixLike,
	NumericMatrixRow,
	NumericTensorInput,
	VectorLike
} from '../types';

/**
 * Convert a matrix-like input to a NumPy array, preserving existing NumPy arrays.
 *
 * @param input - A NumPy array or nested numeric rows.
 * @returns The input array or a NumPy array created from the rows.
 * @throws {Error} If the nested values cannot be converted to a NumPy array.
 * @example
 * ```ts
 * const X = to2DArray([[1, 2], [3, 4]]);
 * console.log(X.shape);
 * ```
 * @internal
 */
export function to2DArray(input: MatrixLike): NDArrayCore {
	if (isNumericTensorInput(input)) {
		return input instanceof NDArrayCore ? input : copyTensorInput(input);
	}
	const rows = input as readonly NumericMatrixRow[];
	return array(rows.map((row) => Array.from(row)));
}

/**
 * Convert a vector-like input to a NumPy array, preserving existing NumPy arrays and their shape.
 *
 * @param input - A NumPy array, numeric array, or `Float64Array`.
 * @returns The input array or a NumPy array created from the values.
 * @throws {Error} If the values cannot be converted to a NumPy array.
 * @example
 * ```ts
 * const y = to1DArray(new Float64Array([1, 2, 3]));
 * console.log(y.shape);
 * ```
 * @internal
 */
export function to1DArray(input: VectorLike): NDArrayCore {
	if (isNumericTensorInput(input)) {
		return input instanceof NDArrayCore ? input : copyTensorInput(input);
	}
	if (ArrayBuffer.isView(input)) return array(Array.from(input as ArrayLike<number>));
	return array(input as number[]);
}

/**
 * Convert a vector-like input to a plain numeric array in storage order.
 *
 * @param input - A NumPy array, numeric array, or `Float64Array`.
 * @returns A plain array of numeric values, or an empty array for an unsupported runtime value.
 * @throws {Error} If reading a malformed NumPy-like input fails.
 * @example
 * ```ts
 * const values = toNumbers(new Float64Array([1, 2, 3]));
 * console.log(values);
 * ```
 * @internal
 */
export function toNumbers(input: VectorLike): number[] {
	if (Array.isArray(input)) return [...input];
	if (ArrayBuffer.isView(input)) return Array.from(input as ArrayLike<number>);
	if (isNumericTensorInput(input)) {
		const nd = input as NDArrayCore;
		const result: number[] = [];
		for (let i = 0; i < nd.size; i++) result.push(Number(nd.iget(i)));
		return result;
	}
	return [];
}

/**
 * Convert class labels or numeric label vectors to a plain label array.
 *
 * Array inputs retain their original string, number, and boolean labels. Typed and NumPy numeric
 * vectors are converted to numeric labels.
 *
 * @param input - Categorical labels or a numeric vector.
 * @returns A new array of labels.
 * @throws {Error} If reading a malformed NumPy-like input fails.
 * @example
 * ```ts
 * const labels = extractLabels(['cat', 'dog']);
 * console.log(labels);
 * ```
 * @internal
 */
export function extractLabels(
	input: readonly ClassificationLabel[] | VectorLike
): ClassificationLabel[] {
	if (Array.isArray(input)) return [...input];
	return toNumbers(input as VectorLike);
}

/**
 * Check whether a value exposes the structural tensor members consumed at the API boundary.
 *
 * @param value - Unknown runtime input value.
 * @returns True when the value has tensor shape metadata and flat indexed access.
 * @throws This function does not throw.
 * @example
 * ```ts
 * const compatible = isNumericTensorInput({ shape: [2], ndim: 1, size: 2, iget: () => 1 });
 * console.log(compatible);
 * ```
 */
function isNumericTensorInput(value: unknown): value is NumericTensorInput {
	return (
		value !== null &&
		typeof value === 'object' &&
		'shape' in value &&
		'ndim' in value &&
		'size' in value &&
		typeof (value as { readonly iget?: unknown }).iget === 'function'
	);
}

/**
 * Copy a structural tensor input into the current TypeScript numerical backend.
 *
 * @param input - A numeric tensor exposing shape metadata and flat indexed access.
 * @returns A Float64 NumPy array with the same dimensions and values.
 * @throws {Error} If a tensor value cannot be read or its shape cannot be represented.
 * @example
 * ```ts
 * const copied = copyTensorInput({ shape: [2], ndim: 1, size: 2, iget: (i) => i + 1 });
 * console.log(copied.shape);
 * ```
 * @internal
 */
function copyTensorInput(input: NumericTensorInput): NDArrayCore {
	const values = Float64Array.from({ length: input.size }, (_, index) =>
		Number(input.iget(index))
	);
	return reshape(array(values), Array.from(input.shape)) as NDArrayCore;
}
