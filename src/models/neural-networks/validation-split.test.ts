import { describe, expect, test } from 'bun:test';
import { TrainingError } from '../../training/errors';
import { splitMlpValidationRows } from './validation-split';

function expectPartition(
	split: { trainIndices: Uint32Array; validationIndices: Uint32Array },
	rows: number
): void {
	const all = [...split.trainIndices, ...split.validationIndices].sort((a, b) => a - b);
	expect(all).toEqual(Array.from({ length: rows }, (_, index) => index));
	for (const indices of [split.trainIndices, split.validationIndices]) {
		expect(Array.from(indices)).toEqual([...indices].sort((a, b) => a - b));
	}
}

describe('splitMlpValidationRows', () => {
	test('classification splits are stratified, ascending and reproducible', () => {
		const targetCodes = Float64Array.from([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2]);
		const input = {
			task: 'classification' as const,
			rowCount: 12,
			targetCodes,
			validationFraction: 0.25,
			randomState: 3
		};
		const first = splitMlpValidationRows(input);
		const second = splitMlpValidationRows(input);
		expect(Array.from(first.validationIndices)).toEqual(Array.from(second.validationIndices));
		expectPartition(first, 12);
		const held = new Set(Array.from(first.validationIndices, (index) => targetCodes[index]));
		expect(held).toEqual(new Set([0, 1, 2]));
	});

	test('classification propagates the splitter error for a single-row class', () => {
		expect(() =>
			splitMlpValidationRows({
				task: 'classification',
				rowCount: 5,
				targetCodes: Float64Array.from([0, 0, 0, 0, 1]),
				validationFraction: 0.2
			})
		).toThrow(TrainingError);
	});

	test('regression takes ceil(fraction * rows) validation rows from a seeded shuffle', () => {
		const input = {
			task: 'regression' as const,
			rowCount: 10,
			validationFraction: 0.25,
			randomState: 9
		};
		const split = splitMlpValidationRows(input);
		expect(split.validationIndices.length).toBe(3);
		expectPartition(split, 10);
		expect(Array.from(splitMlpValidationRows(input).validationIndices)).toEqual(
			Array.from(split.validationIndices)
		);
		const other = splitMlpValidationRows({ ...input, randomState: 10 });
		expect(Array.from(other.validationIndices)).not.toEqual(
			Array.from(split.validationIndices)
		);
		// randomState defaults to 0
		expect(
			Array.from(
				splitMlpValidationRows({ ...input, randomState: undefined }).validationIndices
			)
		).toEqual(
			Array.from(splitMlpValidationRows({ ...input, randomState: 0 }).validationIndices)
		);
	});

	test('regression rejects a split that leaves either side empty', () => {
		expect(() =>
			splitMlpValidationRows({ task: 'regression', rowCount: 2, validationFraction: 0.99 })
		).toThrow(TrainingError);
		expect(() =>
			splitMlpValidationRows({
				task: 'regression',
				rowCount: 2,
				validationFraction: 0.99,
				createError: (message) => new Error(message)
			})
		).toThrow(/validationFraction/);
		try {
			splitMlpValidationRows({ task: 'regression', rowCount: 1, validationFraction: 0.5 });
			throw new Error('expected a rejection');
		} catch (error) {
			expect(error).toBeInstanceOf(TrainingError);
			expect((error as TrainingError).code).toBe('invalid-request');
		}
	});
});
