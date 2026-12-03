import { beforeAll, describe, expect, test } from 'bun:test';
import { SVR } from './support-vector-regressor';
import { initializeSvmWasm } from './libsvm-wasm';
import { loadDiabetes } from '../../../test/datasets';

describe('SVR', () => {
	beforeAll(async () => initializeSvmWasm());

	test('fits a linear regression function with high accuracy', () => {
		const X = [[0], [1], [2], [3], [4], [5]];
		const y = [1, 3, 5, 7, 9, 11]; // y = 2x + 1

		const svr = new SVR({ kernel: 'linear', C: 10.0, epsilon: 0.1 });
		svr.fitInternal(X, y);

		const r2 = svr.score(X, y);
		expect(r2).toBeGreaterThan(0.9);

		const pred = svr.predict([[6]]);
		expect(Number(pred.iget(0))).toBeCloseTo(13, 0);
	});

	test('fits a non-linear curve with RBF kernel', () => {
		const X = [[-2], [-1.5], [-1], [-0.5], [0], [0.5], [1], [1.5], [2]];
		// y = x^2
		const y = [4, 2.25, 1, 0.25, 0, 0.25, 1, 2.25, 4];

		const svr = new SVR({ kernel: 'rbf', gamma: 0.5, C: 20.0, epsilon: 0.1 });
		svr.fitInternal(X, y);

		const r2 = svr.score(X, y);
		expect(r2).toBeGreaterThan(0.85);
	});

	test('fits epsilon-insensitive tube on a subset of Diabetes dataset', () => {
		const diabetes = loadDiabetes();
		// Use first 50 samples for fast SVR optimization
		const sampleData = diabetes.data.slice('0:50');
		const sampleTarget = diabetes.target.slice('0:50');

		const svr = new SVR({ kernel: 'rbf', C: 10.0, epsilon: 5.0 });
		svr.fitInternal(sampleData, sampleTarget);

		const preds = svr.predict(sampleData);
		expect(preds.shape).toEqual([50]);
		expect(svr.supportVectors_).not.toBeNull();
		expect(svr.dualCoef_).not.toBeNull();
	});

	test('validates hyperparameter bounds', () => {
		expect(() => new SVR({ C: 0 })).toThrow();
		expect(() => new SVR({ C: -2 })).toThrow();
		expect(() => new SVR({ epsilon: -0.1 })).toThrow();
		expect(() => new SVR({ tol: 0 })).toThrow();
		expect(() => new SVR({ solver: 'sgd' } as never)).toThrow('not supported by LIBSVM');
	});

	test('throws descriptive errors on unfitted prediction and dimension mismatch', () => {
		const svr = new SVR();
		expect(() => svr.predict([[1, 2]])).toThrow('trained yet');

		svr.fitInternal(
			[
				[1, 2],
				[3, 4]
			],
			[10, 20]
		);
		expect(() => svr.predict([[1, 2, 3]])).toThrow('features');
	});

	test('serializes to JSON and roundtrips with fromJSON()', () => {
		const X = [[1], [2], [3], [4]];
		const y = [2, 4, 6, 8];

		const svr = new SVR({ kernel: 'linear', C: 5.0 });
		svr.fitInternal(X, y);

		const json = svr.toJSON();
		const restored = SVR.fromJSON(json);

		const origPred = svr.predict([[5]]);
		const restoredPred = restored.predict([[5]]);

		expect(Number(restoredPred.iget(0))).toBeCloseTo(Number(origPred.iget(0)), 5);
		svr.dispose();
		restored.dispose();
	});

	test('rejects mismatched, non-finite, and weighted targets', () => {
		const svr = new SVR();
		expect(() => svr.fitInternal([[0], [1]], [0])).toThrow('same number of samples');
		expect(() => svr.fitInternal([[0], [Number.POSITIVE_INFINITY]], [0, 1])).toThrow(
			'NaN or infinity'
		);
		expect(() => svr.fitInternal([[0], [1]], [0, Number.NaN])).toThrow('NaN or infinity');
		expect(() => svr.fitInternal([[0], [1]], [0, 1], { sampleWeight: [1, 2] })).toThrow(
			'sampleWeight'
		);
	});
});
