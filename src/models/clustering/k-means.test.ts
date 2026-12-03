import { describe, expect, test } from 'bun:test';
import { array, ArrayStorage, NDArrayCore } from 'numpy-ts/core';
import { initializeKMeansPlusPlus, KMeans } from './k-means';

describe('KMeans', () => {
	test('separates two deterministic clusters', () => {
		const model = new KMeans({ nClusters: 2, randomState: 0 });
		model.fitInternal(array([[0], [1], [10], [11]]));
		expect(model.inertia_).toBeCloseTo(1, 8);
		expect(model.labels_?.tolist()).toEqual([0, 0, 1, 1]);
	});

	test('reinitializes empty clusters to farthest samples', () => {
		const model = new KMeans({ nClusters: 3, randomState: 0, maxIterations: 5 });
		model.fitInternal(array([[0], [0], [10], [10]]));
		expect(model.clusterCenters_?.shape).toEqual([3, 1]);
		expect(Number.isFinite(model.inertia_)).toBe(true);
		expect(new Set(model.labels_?.tolist() as number[]).size).toBeGreaterThanOrEqual(2);
	});

	test('rejects empty input and too many clusters', () => {
		expect(() => new KMeans({ nClusters: 1 }).fitInternal(array([]))).toThrow();
		expect(() => new KMeans({ nClusters: 3 }).fitInternal(array([[1], [2]]))).toThrow();
	});
});

test('k-means++ reads logical values from an offset strided view', () => {
	const view = NDArrayCore.fromStorage(
		new ArrayStorage(
			new Float64Array([99, 1, 99, 2, 99, 3, 99, 4, 99, 5, 99, 6, 99]),
			[3, 2],
			[4, 2],
			1,
			'float64'
		)
	);
	const dense = array([
		[1, 2],
		[3, 4],
		[5, 6]
	]);
	const actual = initializeKMeansPlusPlus(view, 2, 7);
	const expected = initializeKMeansPlusPlus(dense, 2, 7);
	try {
		expect(actual.centers.tolist()).toEqual(expected.centers.tolist());
		expect(actual.toleranceScale).toBe(expected.toleranceScale);
	} finally {
		(actual.centers as NDArrayCore).dispose();
		(expected.centers as NDArrayCore).dispose();
		dense.dispose();
		view.dispose();
	}
});
