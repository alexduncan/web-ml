import { describe, expect, test } from 'bun:test';
import { array } from 'numpy-ts/core';
import { PolynomialRegression } from './polynomial-regression';
import { createTrainingClient } from '../../training';
import { loadDiabetes, numericTrainingData, trainTestSplit } from '../../../test/datasets';

describe('PolynomialRegression', () => {
	test('defaults to OLS and supports Adam with none and L2 penalties', async () => {
		expect(new PolynomialRegression().getParams().solver).toBe('ols');
		expect(() => new PolynomialRegression({ solver: 'adam', learningRate: 0.01 })).toThrow(
			'fixed learningRate'
		);
		const features = array([[0], [1], [2], [3], [4]]);
		const targets = array([1, 2, 5, 10, 17]);
		for (const penalty of ['none', 'l2'] as const) {
			const model = (
				await createTrainingClient().train({
					algorithm: 'polynomial-regression',
					options: { degree: 2, solver: 'adam', penalty, maxIter: 12, tol: 0 },
					data: numericTrainingData(features, targets)
				}).result
			).model;
			expect(model.getParams().solver).toBe('adam');
			expect(model.predict([[2.5]]).data.every(Number.isFinite)).toBe(true);
		}
	});

	test('fits a quadratic curve y = 2x^2 - 3x + 1 with high precision', () => {
		const X = array([[-2], [-1], [0], [1], [2], [3], [4]]);
		// y = 2x^2 - 3x + 1
		// x = -2 => 2(4) - 3(-2) + 1 = 8 + 6 + 1 = 15
		// x = -1 => 2(1) - 3(-1) + 1 = 6
		// x = 0  => 1
		// x = 1  => 0
		// x = 2  => 2(4) - 6 + 1 = 3
		// x = 3  => 2(9) - 9 + 1 = 10
		// x = 4  => 2(16) - 12 + 1 = 21
		const y = array([15, 6, 1, 0, 3, 10, 21]);

		const model = new PolynomialRegression({ degree: 2, solver: 'ols' });
		model.fitInternal(X, y);

		const r2 = model.score(X, y);
		expect(r2).toBeGreaterThan(0.999);

		const pred = model.predict(array([[5]]));
		// Expected at x = 5: 2(25) - 15 + 1 = 36
		expect(Number(pred.iget(0))).toBeCloseTo(36, 1);
	});

	test('expands interaction-only features correctly', () => {
		// 2 features: x1, x2
		const X = array([
			[1, 2],
			[2, 3],
			[3, 1],
			[4, 2]
		]);
		// y = 5 * x1 * x2
		const y = array([10, 30, 15, 40]);

		const model = new PolynomialRegression({
			degree: 2,
			interactionOnly: true,
			solver: 'ols'
		});
		model.fitInternal(X, y);

		const r2 = model.score(X, y);
		expect(r2).toBeGreaterThan(0.99);

		const testPred = model.predict(array([[2, 4]]));
		// Expected: 5 * 2 * 4 = 40
		expect(Number(testPred.iget(0))).toBeCloseTo(40, 0);
	});

	test('trains on Efron Diabetes benchmark dataset', () => {
		const diabetes = loadDiabetes();
		const { XTrain, XTest, yTrain, yTest } = trainTestSplit(diabetes.data, diabetes.target, {
			testSize: 0.25,
			randomState: 42
		});

		// Use degree 1 with Ridge shrinkage on all 10 features to avoid explosive polynomial expansion
		const model = new PolynomialRegression({
			degree: 1,
			solver: 'ols',
			penalty: 'l2',
			alpha: 1.0
		});
		model.fitInternal(XTrain, yTrain);

		const trainR2 = model.score(XTrain, yTrain);
		const testR2 = model.score(XTest, yTest);

		expect(trainR2).toBeGreaterThan(0.4);
		expect(testR2).toBeGreaterThan(0.35);
	});

	test('does not apply the L2 penalty to the optional bias feature', async () => {
		const X = array([[0], [1], [2], [3]]);
		const y = array([5, 5, 5, 5]);
		const model = (
			await createTrainingClient().train({
				algorithm: 'polynomial-regression',
				options: { degree: 1, includeBias: true, penalty: 'l2', alpha: 100 },
				data: numericTrainingData(X, y)
			}).result
		).model;

		expect(Number(model.coef_?.iget(0))).toBeCloseTo(5, 8);
	});

	test('validates constructor parameters', () => {
		expect(() => new PolynomialRegression({ degree: 0 })).toThrow();
		expect(() => new PolynomialRegression({ degree: -1 })).toThrow();
		expect(() => new PolynomialRegression({ degree: 1.5 })).toThrow();
	});

	test('throws when predicting before fitting', () => {
		const model = new PolynomialRegression({ degree: 2 });
		expect(() => model.predict(array([[1]]))).toThrow('not been trained yet');
	});

	test('throws when input dimension does not match training dimension', () => {
		const model = new PolynomialRegression({ degree: 2, solver: 'ols' });
		model.fitInternal(
			array([
				[1, 2],
				[3, 4]
			]),
			array([1, 2])
		);
		expect(() => model.predict(array([[1]]))).toThrow();
	});

	test('serializes to JSON and roundtrips with fromJSON()', () => {
		const X = array([[1], [2], [3], [4]]);
		const y = array([2, 5, 10, 17]); // y = x^2 + 1

		const model = new PolynomialRegression({ degree: 2, solver: 'ols' });
		model.fitInternal(X, y);

		const json = model.toJSON();
		const restored = PolynomialRegression.fromJSON(json);

		const origPred = model.predict(array([[5]]));
		const restoredPred = restored.predict(array([[5]]));

		expect(Number(restoredPred.iget(0))).toBeCloseTo(Number(origPred.iget(0)), 5);
	});
});
