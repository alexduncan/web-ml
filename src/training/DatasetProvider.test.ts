import { describe, test, expect, beforeEach } from 'bun:test';
import { ArrayDatasetProvider, CombinedDatasetProvider } from './DatasetProvider';
import type { DatasetProvider } from './types';
import { diagnosticsTracker } from '../diagnostics/tracker';

describe('ArrayDatasetProvider', () => {
	beforeEach(() => {
		diagnosticsTracker.resetForTesting();
	});

	test('tracks buffer allocations with diagnosticsTracker', () => {
		const features = new Float64Array(100);
		const targets = new Float64Array(10);

		expect(diagnosticsTracker.getManagedBytes()).toBe(0);

		const provider = new ArrayDatasetProvider(10, 10, 1, features, targets);

		const expectedBytes = features.byteLength + targets.byteLength;
		expect(diagnosticsTracker.getManagedBytes()).toBe(expectedBytes);
	});
});

describe('CombinedDatasetProvider', () => {
	test('concatenates exact child views sequentially, skipping empty children and weighting progress', async () => {
		const calls: string[] = [];
		const progress: number[] = [];
		let active = false;
		const views: Array<{ features: Float64Array; targets?: Float64Array }> = [];
		const child = (
			id: string,
			rows: number,
			base: number,
			fraction?: number
		): DatasetProvider => ({
			sampleCount: rows,
			featureCount: 2,
			targetCount: 1,
			async load(features, targets, _signal, onProgress) {
				expect(active).toBe(false);
				active = true;
				calls.push(id + ':start');
				views.push({ features, targets });
				expect(features.length).toBe(rows * 2);
				expect(targets?.length).toBe(rows);
				await Promise.resolve();
				for (let i = 0; i < features.length; i++) features[i] = base + i;
				for (let i = 0; i < rows; i++) targets![i] = base + 100 + i;
				if (fraction !== undefined) onProgress?.(fraction);
				calls.push(id + ':end');
				active = false;
			}
		});
		const first = child('first', 2, 0, 0.5);
		const empty = child('empty', 0, 50, 1);
		const last = child('last', 3, 10, 0.5);
		const combined = new CombinedDatasetProvider([first, empty, last]);
		expect([combined.sampleCount, combined.featureCount, combined.targetCount]).toEqual([
			5, 2, 1
		]);
		const features = new Float64Array(10);
		const targets = new Float64Array(5);
		await combined.load(features, targets, undefined, (value) => progress.push(value));
		expect(
			views.map((v) => [
				v.features.buffer,
				v.features.byteOffset,
				v.targets?.buffer,
				v.targets?.byteOffset
			])
		).toEqual([
			[features.buffer, features.byteOffset, targets.buffer, targets.byteOffset],
			[
				features.buffer,
				features.byteOffset + 4 * 8,
				targets.buffer,
				targets.byteOffset + 2 * 8
			]
		]);
		expect([...features]).toEqual([0, 1, 2, 3, 10, 11, 12, 13, 14, 15]);
		expect([...targets]).toEqual([100, 101, 110, 111, 112]);
		expect(calls).toEqual(['first:start', 'first:end', 'last:start', 'last:end']);
		expect(progress).toHaveLength(2);
		expect(progress[0]).toBeCloseTo(0.2);
		expect(progress[1]).toBeCloseTo(0.7);
		const completed: number[] = [];
		await new CombinedDatasetProvider([
			child('silent', 2, 0),
			empty,
			child('last', 3, 10, 1)
		]).load(features, targets, undefined, (value) => completed.push(value));
		expect(completed).toHaveLength(1);
		expect(completed[0]).toBeCloseTo(1);
	});
	test('rejects empty and mismatched providers and supports target-free loading', async () => {
		const a = new ArrayDatasetProvider(1, 1, 0, new Float64Array([7]));
		const featureMismatch = new ArrayDatasetProvider(1, 2, 0, new Float64Array([1, 2]));
		const targetMismatch = new ArrayDatasetProvider(
			1,
			1,
			1,
			new Float64Array([1]),
			new Float64Array([2])
		);
		try {
			new CombinedDatasetProvider([]);
			throw new Error('Expected failure');
		} catch (error) {
			expect(error).toBeInstanceOf(Error);
			expect((error as Error).constructor).toBe(Error);
			expect((error as Error).message).toBe('At least one dataset provider is required');
		}
		for (const other of [featureMismatch, targetMismatch]) {
			try {
				new CombinedDatasetProvider([a, other]);
				throw new Error('Expected failure');
			} catch (error) {
				expect(error).toBeInstanceOf(Error);
				expect((error as Error).constructor).toBe(Error);
				expect((error as Error).message).toBe(
					'All providers must have the same featureCount and targetCount'
				);
			}
		}
		const features = new Float64Array(1);
		await new CombinedDatasetProvider([a]).load(features);
		expect([...features]).toEqual([7]);
	});
});
