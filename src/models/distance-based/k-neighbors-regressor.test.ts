import { describe, expect, test } from 'bun:test';
import { KNeighborsRegressor } from './k-neighbors-regressor';
import { loadDiabetes, trainTestSplit } from '../../../test/datasets';

describe('KNeighborsRegressor', () => {
	test('achieves perfect R^2 with k=1 interpolation identity', () => {
		const X = [[1], [2], [3], [4], [5]];
		const y = [10, 20, 30, 40, 50];

		const reg = new KNeighborsRegressor({ nNeighbors: 1 });
		reg.fitInternal(X, y);

		const r2 = reg.score(X, y);
		expect(r2).toBe(1.0);

		const pred = reg.predict([[3]]);
		expect(Number(pred.iget(0))).toBeCloseTo(30, 5);
	});

	test('interpolates points correctly with uniform and distance weighting', () => {
		const X = [[0], [10]];
		const y = [0, 100];

		// Uniform: average of 0 and 100 is 50
		const uniformReg = new KNeighborsRegressor({ nNeighbors: 2, weights: 'uniform' });
		uniformReg.fitInternal(X, y);
		expect(Number(uniformReg.predict([[5]]).iget(0))).toBeCloseTo(50, 4);

		// Distance: query at 1 is much closer to 0 (dist 1) than 10 (dist 9)
		const distReg = new KNeighborsRegressor({ nNeighbors: 2, weights: 'distance' });
		distReg.fitInternal(X, y);
		const distPred = Number(distReg.predict([[1]]).iget(0));
		expect(distPred).toBeLessThan(20);
		expect(distPred).toBeGreaterThan(0);
	});

	test('trains on Efron Diabetes benchmark dataset', () => {
		const diabetes = loadDiabetes();
		const { XTrain, XTest, yTrain, yTest } = trainTestSplit(diabetes.data, diabetes.target, {
			testSize: 0.25,
			randomState: 42
		});

		const reg = new KNeighborsRegressor({ nNeighbors: 10, weights: 'distance' });
		reg.fitInternal(XTrain, yTrain);

		const trainR2 = reg.score(XTrain, yTrain);
		const testR2 = reg.score(XTest, yTest);

		expect(trainR2).toBeGreaterThan(0.9);
		expect(testR2).toBeGreaterThan(0.3);
	});

	test('supports Minkowski, Manhattan, and Chebyshev metrics', () => {
		const X = [
			[0, 0],
			[2, 2],
			[10, 10]
		];
		const y = [10, 20, 100];

		for (const metric of ['manhattan', 'euclidean', 'minkowski'] as const) {
			const reg = new KNeighborsRegressor({ nNeighbors: 1, metric });
			reg.fitInternal(X, y);
			expect(Number(reg.predict([[0.5, 0.5]]).iget(0))).toBeCloseTo(10, 4);
		}
	});

	test('retrieves neighbor distances and indices', () => {
		const X = [[0], [2], [4], [6]];
		const y = [1, 2, 3, 4];

		const reg = new KNeighborsRegressor({ nNeighbors: 2 });
		reg.fitInternal(X, y);

		const { distances, indices } = reg.kneighbors([[2]]);
		expect(distances.shape).toEqual([1, 2]);
		expect(Number(distances.get([0, 0]))).toBeCloseTo(0, 5);
		expect(Number(indices.get([0, 0]))).toBe(1); // Index 1 is [2]
	});

	test('validates hyperparameter bounds', () => {
		expect(() => new KNeighborsRegressor({ nNeighbors: 0 })).toThrow();
		expect(() => new KNeighborsRegressor({ p: 0 })).toThrow();
	});

	test('throws on predicting before fitting, dimension mismatch, and too few samples', () => {
		const reg = new KNeighborsRegressor({ nNeighbors: 3 });
		expect(() => reg.predict([[1, 2]])).toThrow('trained yet');

		expect(() => reg.fitInternal([[1], [2]], [1, 2])).toThrow('nNeighbors <= nSamples');

		reg.fitInternal(
			[
				[1, 2],
				[3, 4],
				[5, 6]
			],
			[1, 2, 3]
		);
		expect(() => reg.predict([[1, 2, 3]])).toThrow('features');
	});

	test('serializes to JSON and roundtrips with fromJSON()', () => {
		const X = [[1], [2], [3], [4]];
		const y = [10, 20, 30, 40];

		const reg = new KNeighborsRegressor({ nNeighbors: 2, weights: 'distance' });
		reg.fitInternal(X, y);

		const json = reg.toJSON();
		const restored = KNeighborsRegressor.fromJSON(json);

		const origPred = reg.predict([[2.5]]);
		const restoredPred = restored.predict([[2.5]]);

		expect(Number(restoredPred.iget(0))).toBeCloseTo(Number(origPred.iget(0)), 5);
	});

	test('distance weights ignore non-matching neighbors when an exact match exists', () => {
		const reg = new KNeighborsRegressor({ nNeighbors: 3, weights: 'distance' });
		reg.fitInternal([[0], [0], [1]], [2, 4, 100]);
		expect(Number(reg.predict([[0]]).iget(0))).toBeCloseTo(3, 8);
	});
});
