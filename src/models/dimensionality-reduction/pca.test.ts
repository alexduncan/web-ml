import { describe, expect, test } from 'bun:test';
import { dot, sum } from 'numpy-ts/core';
import { principalComponentAnalysis } from './pca';
import { loadIris } from '../../../test/datasets';

describe('Principal Component Analysis (PCA)', () => {
	test('captures collinear variance in a single component', () => {
		// Perfectly collinear points: y = 2x
		const X = [
			[1, 2],
			[2, 4],
			[3, 6],
			[4, 8],
			[5, 10]
		];

		const result = principalComponentAnalysis(X, { nComponents: 1 });
		expect(result.components_.shape).toEqual([1, 2]);
		expect(result.transformed.shape).toEqual([5, 1]);

		// First component explains ~100% of variance
		const evr = Number(result.explained_variance_ratio_.iget(0));
		expect(evr).toBeCloseTo(1.0, 3);
		expect(Number(result.components_.get([0, 1]))).toBeGreaterThan(0);
	});

	test('projects Fisher Iris dataset onto 2 orthogonal principal components', () => {
		const iris = loadIris();
		const result = principalComponentAnalysis(iris.data, { nComponents: 2 });

		expect(result.transformed.shape).toEqual([150, 2]);
		expect(result.components_.shape).toEqual([2, 4]);

		// Check orthogonality of principal axes: v0 . v1 = 0
		const v0 = result.components_.slice('0');
		const v1 = result.components_.slice('1');
		const innerProduct = Number(dot(v0, v1));
		expect(innerProduct).toBeCloseTo(0.0, 5);

		// First 2 components explain most (>95%) of Iris variance
		const evr0 = Number(result.explained_variance_ratio_.iget(0));
		const evr1 = Number(result.explained_variance_ratio_.iget(1));
		expect(evr0 + evr1).toBeGreaterThan(0.95);
	});

	test('explained variance ratio sums to 1.0 when retaining all components', () => {
		const iris = loadIris();
		const result = principalComponentAnalysis(iris.data, { nComponents: 4 });

		let totalRatio = 0;
		for (let i = 0; i < 4; i++) {
			totalRatio += Number(result.explained_variance_ratio_.iget(i));
		}
		expect(totalRatio).toBeCloseTo(1.0, 5);
	});

	test('supports centering and unit-variance scaling options', () => {
		const X = [
			[10, 100],
			[20, 200],
			[30, 300]
		];
		const result = principalComponentAnalysis(X, { center: true, scale: true, nComponents: 2 });
		expect(result.transformed.shape).toEqual([3, 2]);
	});

	test('validates hyperparameter bounds and throws informative errors', () => {
		const X = [
			[1, 2],
			[3, 4]
		];
		expect(() => principalComponentAnalysis(X, { nComponents: 0 })).toThrow('positive');
		expect(() => principalComponentAnalysis(X, { nComponents: 5 })).toThrow(
			'min(nSamples, nFeatures)'
		);
		expect(() => principalComponentAnalysis(X, { scale: true, center: false })).toThrow(
			'requires centering'
		);
	});

	test('rejects empty matrices and non-finite values', () => {
		expect(() => principalComponentAnalysis([])).toThrow();
		expect(() => principalComponentAnalysis([[Number.NaN, 1]])).toThrow();
	});
});
