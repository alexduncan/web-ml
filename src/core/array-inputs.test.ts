import { describe, expect, test } from 'bun:test';
import { array } from 'numpy-ts/core';
import { extractLabels, to1DArray, to2DArray, toNumbers } from './array-inputs';
import type { MatrixLike, NumericTensor, NumericTensorInput, VectorLike } from '../types';

describe('shared array input conversions', () => {
	test('converts nested rows and preserves an existing NumPy matrix', () => {
		const converted = to2DArray([
			[1, 2],
			[3, 4]
		]);
		const existing = array([
			[1, 2],
			[3, 4]
		]);
		const publicMatrixInput: MatrixLike = existing;
		const publicTensorResult: NumericTensor = existing;

		expect(converted.shape).toEqual([2, 2]);
		expect(Number(converted.get([1, 0]))).toBeCloseTo(3, 12);
		expect(to2DArray(publicMatrixInput)).toBe(publicTensorResult);
	});

	test('accepts structural tensor inputs and rows backed by typed arrays', () => {
		const structuralTensor: NumericTensorInput = {
			shape: [2, 2],
			ndim: 2,
			size: 4,
			iget: (index) => index + 1
		};
		const convertedTensor = to2DArray(structuralTensor);
		const typedRows: MatrixLike = [new Float32Array([1, 2]), new Float32Array([3, 4])];
		const convertedRows = to2DArray(typedRows);
		const typedVector: VectorLike = new Float32Array([5, 6]);
		const convertedVector = to1DArray(typedVector);

		expect(convertedTensor.shape).toEqual([2, 2]);
		expect(Number(convertedTensor.get([1, 0]))).toBeCloseTo(3, 12);
		expect(convertedRows.shape).toEqual([2, 2]);
		expect(Number(convertedRows.get([1, 1]))).toBeCloseTo(4, 12);
		expect(Number(convertedVector.iget(1))).toBeCloseTo(6, 12);
	});

	test('converts numeric arrays and typed arrays to vectors and preserves NumPy arrays', () => {
		const fromArray = to1DArray([1, 2, 3]);
		const fromTypedArray = to1DArray(new Float64Array([4, 5, 6]));
		const existing = array([7, 8, 9]);
		const existingMatrix = array([[7, 8, 9]]);

		expect(fromArray.shape).toEqual([3]);
		expect(Number(fromArray.iget(2))).toBeCloseTo(3, 12);
		expect(Number(fromTypedArray.iget(1))).toBeCloseTo(5, 12);
		expect(to1DArray(existing)).toBe(existing);
		expect(to1DArray(existingMatrix)).toBe(existingMatrix);
		expect(to1DArray(existingMatrix).shape).toEqual([1, 3]);
	});

	test('preserves categorical labels and extracts numeric labels from typed and NumPy arrays', () => {
		const labels: (string | number | boolean)[] = ['cat', 2, false];
		const copied = extractLabels(labels);

		expect(copied).toHaveLength(3);
		expect(copied[0]).toBe('cat');
		expect(copied[1]).toBeCloseTo(2, 12);
		expect(copied[2]).toBe(false);
		expect(copied).not.toBe(labels);
		const typedLabels = extractLabels(new Float64Array([0, 1]));
		expect(typedLabels[0]).toBeCloseTo(0, 12);
		expect(typedLabels[1]).toBeCloseTo(1, 12);
		const numpyLabels = extractLabels(
			array([
				[2, 3],
				[4, 5]
			])
		);
		for (let index = 0; index < 4; index += 1)
			expect(numpyLabels[index]).toBeCloseTo(index + 2, 12);
	});

	test('converts numeric vector-like inputs to flat arrays in storage order', () => {
		const plain = toNumbers([1, 2]);
		const typed = toNumbers(new Float64Array([3, 4]));
		const numpy = toNumbers(
			array([
				[5, 6],
				[7, 8]
			])
		);
		for (let index = 0; index < 2; index += 1) {
			expect(plain[index]).toBeCloseTo(index + 1, 12);
			expect(typed[index]).toBeCloseTo(index + 3, 12);
		}
		for (let index = 0; index < 4; index += 1) expect(numpy[index]).toBeCloseTo(index + 5, 12);
	});
});
