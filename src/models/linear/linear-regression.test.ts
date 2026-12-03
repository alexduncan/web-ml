import { describe, expect, spyOn, test } from 'bun:test';
import { array, linalg } from 'numpy-ts/core';
import { LinearRegression } from './linear-regression';
import { createTrainingClient } from '../../training';
import { loadDiabetes, numericTrainingData, trainTestSplit } from '../../../test/datasets';

describe('LinearRegression', () => {
	test('defaults to OLS and accepts the documented fixed-rate Adam solver', async () => {
		expect(new LinearRegression().getParams().solver).toBe('ols');
		expect(() => new LinearRegression({ solver: 'adam', learningRate: 0.01 })).toThrow(
			'fixed learningRate'
		);
		const features = array([[0], [1], [2], [3]]);
		const targets = array([1, 3, 5, 7]);
		for (const penalty of ['none', 'l2'] as const) {
			const model = (
				await createTrainingClient().train({
					algorithm: 'linear-regression',
					options: { solver: 'adam', penalty, maxIter: 12, tol: 0 },
					data: numericTrainingData(features, targets)
				}).result
			).model;
			expect(model.getParams().solver).toBe('adam');
			expect(model.getTrainingHistory()).toHaveLength(12);
			expect(model.predict([[1.5]]).data.every(Number.isFinite)).toBe(true);
		}
	});

	test('fits a line with tolerance-aware assertions', () => {
		const model = new LinearRegression({ learningRate: 0.05, maxIterations: 2000 });
		model.fitInternal(array([[0], [1], [2], [3]]), array([1, 3, 5, 7]));
		expect(Number(model.getCoefficients().iget(0))).toBeCloseTo(2, 2);
		expect(model.getIntercept()).toBeCloseTo(1, 1);
	});

	test('uses the single-target solve that can fall back when native allocation fails', () => {
		const solve = spyOn(linalg, 'solve');
		try {
			for (const fitIntercept of [true, false]) {
				const model = new LinearRegression({ fitIntercept });
				model.fitInternal(
					[
						[1, 0],
						[0, 1],
						[1, 1],
						[2, 1]
					],
					[2, -3, -1, 1]
				);
				const coefficients = model.getCoefficients();
				expect(Number(coefficients.iget(0))).toBeCloseTo(2, 10);
				expect(Number(coefficients.iget(1))).toBeCloseTo(-3, 10);
			}
			expect(solve.mock.calls.map(([, targets]) => targets.shape)).toEqual([[2], [2]]);
		} finally {
			solve.mockRestore();
		}
	});

	test('trains asynchronously through the worker client on the Diabetes dataset', async () => {
		const diabetes = loadDiabetes();
		const bmi = array(
			Array.from({ length: diabetes.data.shape[0]! }, (_, row) => [
				Number(diabetes.data.get([row, 2]))
			])
		);
		const split = trainTestSplit(bmi, diabetes.target, { testSize: 0.2, randomState: 42 });
		const model = (
			await createTrainingClient().train({
				algorithm: 'linear-regression',
				options: { solver: 'ols' },
				data: numericTrainingData(split.XTrain, split.yTrain)
			}).result
		).model;

		expect(model).toBeInstanceOf(LinearRegression);
		expect(model.predict(split.XTest).shape[0]).toBe(split.XTest.shape[0]);
		expect(Number.isFinite(Number(model.coef_?.iget(0)))).toBe(true);

		const arrayPrediction = model.predict([[0.5]]);
		const typedArrayPrediction = model.predict([new Float64Array([0.5])]);
		const numpyPrediction = model.predict(array([[0.5]]));
		expect(arrayPrediction.shape).toEqual([1]);
		expect(typedArrayPrediction.shape).toEqual([1]);
		expect(numpyPrediction.shape).toEqual([1]);
		expect(Number(arrayPrediction.iget(0))).toBeCloseTo(
			Number(typedArrayPrediction.iget(0)),
			12
		);
		expect(Number(arrayPrediction.iget(0))).toBeCloseTo(Number(numpyPrediction.iget(0)), 12);
		const restored = LinearRegression.fromJSON(model.toJSON());
		expect(restored.predict([[0.5]]).shape).toEqual([1]);
	});

	test('keeps L2 strength consistent between OLS and worker SGD without an intercept', async () => {
		const X = array([[-2], [-1], [0], [1], [2]]);
		const y = array([-6, -3, 0, 3, 6]);
		const data = numericTrainingData(X, y);
		const options = { penalty: 'l2' as const, alpha: 0.5, fitIntercept: false };
		const ols = (
			await createTrainingClient().train({
				algorithm: 'linear-regression',
				options: { ...options, solver: 'ols' },
				data
			}).result
		).model;
		const sgd = (
			await createTrainingClient().train({
				algorithm: 'linear-regression',
				options: {
					...options,
					solver: 'sgd',
					learningRate: 0.05,
					maxIter: 4000,
					tol: 1e-10
				},
				data: numericTrainingData(X, y)
			}).result
		).model;

		expect(Number(ols.coef_?.iget(0))).toBeCloseTo(2.6667, 3);
		expect(Number(sgd.coef_?.iget(0))).toBeCloseTo(Number(ols.coef_?.iget(0)), 3);
		expect(ols.intercept_).toBeCloseTo(0, 12);
		expect(sgd.intercept_).toBeCloseTo(0, 12);
	});

	test('rejects empty and mismatched matrices', () => {
		const model = new LinearRegression();
		expect(() => model.fitInternal(array([]), array([]))).toThrow();
		expect(() => model.fitInternal(array([[1], [2]]), array([1]))).toThrow();
	});

	test('propagates NaN through the fitted parameters', () => {
		const model = new LinearRegression({ maxIterations: 1 });
		model.fitInternal(array([[Number.NaN]]), array([1]));
		expect(Number.isNaN(Number(model.getCoefficients().iget(0)))).toBe(true);
	});
});
