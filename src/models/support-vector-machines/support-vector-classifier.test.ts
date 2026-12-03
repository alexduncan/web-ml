import { beforeAll, describe, expect, test } from 'bun:test';
import { array } from 'numpy-ts/core';
import { SVC } from './support-vector-classifier';
import { initializeSvmWasm } from './libsvm-wasm';
import { loadIris, trainTestSplit } from '../../../test/datasets';

describe('SVC', () => {
	beforeAll(async () => initializeSvmWasm());

	test('classifies linearly separable points with linear kernel', () => {
		const X = [
			[-2, -2],
			[-1, -2],
			[-2, -1],
			[2, 2],
			[1, 2],
			[2, 1]
		];
		const y = ['negative', 'negative', 'negative', 'positive', 'positive', 'positive'];

		const clf = new SVC({ kernel: 'linear', C: 1.0 });
		clf.fitInternal(X, y);

		const score = clf.score(X, y);
		expect(score).toBe(1.0);

		const preds = clf.predict([
			[-3, -3],
			[3, 3]
		]);
		expect(preds).toEqual(['negative', 'positive']);
	});

	test('classifies non-linearly separable concentric circles with RBF kernel', () => {
		// Inner circle (radius < 1) vs outer ring (radius ~ 3)
		const X = [
			[0, 0],
			[0.5, 0],
			[0, 0.5],
			[-0.5, 0],
			[0, -0.5],
			[3, 0],
			[-3, 0],
			[0, 3],
			[0, -3],
			[2.1, 2.1],
			[-2.1, -2.1]
		];
		const y = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1];

		const clf = new SVC({ kernel: 'rbf', gamma: 0.5, C: 10.0 });
		clf.fitInternal(X, y);

		const score = clf.score(X, y);
		expect(score).toBe(1.0);

		const testPreds = clf.predict([
			[0.1, 0.1],
			[2.5, 2.5]
		]);
		expect(testPreds).toEqual([0, 1]);
		clf.dispose();
	});

	test('supports polynomial and sigmoid kernels', () => {
		for (const options of [
			{ kernel: 'poly' as const, degree: 2, gamma: 0.5, coef0: 1, C: 10 },
			{ kernel: 'sigmoid' as const, gamma: 0.1, C: 10 }
		]) {
			const clf = new SVC(options);
			clf.fitInternal([[-2], [-1], [1], [2]], [0, 0, 1, 1]);
			expect(clf.predict([[-1.5], [1.5]])).toEqual([0, 1]);
			clf.dispose();
		}
	});

	test('matches fixed LIBSVM linear decision values', () => {
		const clf = new SVC({ kernel: 'linear', C: 1, gamma: 0.5 });
		clf.fitInternal([[-2], [-1], [1], [2]], [0, 0, 1, 1]);
		const decisions = clf.decisionFunction([[-2], [-1], [1], [2]]);
		const values = Array.from({ length: decisions.size }, (_, index) =>
			Number(decisions.iget(index))
		);
		for (const [index, expected] of [2, 1, -1, -2].entries())
			expect(values[index]).toBeCloseTo(expected, 8);
		for (const [index, expected] of [-1, 1].entries())
			expect(Number(clf.supportVectors_!.iget(index))).toBeCloseTo(expected, 8);
		clf.dispose();
	});

	test('trains on Fisher Iris benchmark with calibrated probabilities', () => {
		const iris = loadIris();
		// Binary classification: setosa vs non-setosa
		const binaryLabels = iris.targetLabels.map((l) => (l === 'setosa' ? 'setosa' : 'other'));
		const { XTrain, XTest, yTrain, yTest } = trainTestSplit(iris.data, binaryLabels, {
			testSize: 0.2,
			randomState: 42
		});

		const clf = new SVC({ kernel: 'rbf', C: 2.0, probability: true });
		clf.fitInternal(XTrain, yTrain);

		const testAcc = clf.score(XTest, yTest);
		expect(testAcc).toBeGreaterThanOrEqual(0.95);

		const proba = clf.predictProba(XTest);
		const nSamples = XTest.shape[0]!;
		const nClasses = clf.classes_.length;

		expect(proba.shape).toEqual([nSamples, nClasses]);

		for (let i = 0; i < nSamples; i++) {
			let rowSum = 0;
			for (let c = 0; c < nClasses; c++) {
				const p = Number(proba.get([i, c]));
				expect(p).toBeGreaterThanOrEqual(0);
				expect(p).toBeLessThanOrEqual(1);
				rowSum += p;
			}
			expect(rowSum).toBeCloseTo(1.0, 4);
		}
		const restored = SVC.fromModelState(clf.toJSON());
		const restoredProbabilities = restored.predictProba(XTest);
		for (let classIndex = 0; classIndex < nClasses; classIndex++)
			expect(Number(restoredProbabilities.get([0, classIndex]))).toBeCloseTo(
				Number(proba.get([0, classIndex])),
				8
			);
		restored.dispose();
		clf.dispose();
	});

	test('exposes support vectors and dual coefficients', () => {
		const X = [
			[0, 0],
			[1, 1],
			[0, 1],
			[1, 0]
		];
		const y = [0, 1, 0, 1];

		const clf = new SVC({ kernel: 'linear' });
		clf.fitInternal(X, y);

		expect(clf.supportVectors_).not.toBeNull();
		expect(clf.supportVectors_!.shape[1]).toBe(2);
		expect(clf.dualCoef_).not.toBeNull();
		expect(clf.intercept_).not.toBeNull();
		expect(clf.dualCoef_!.shape[0]).toBe(1);
		expect(clf.nSupport_.length).toBe(2);
	});

	test('handles multiclass OVO output and maps model labels back to source labels', () => {
		const clf = new SVC({ kernel: 'linear' });
		clf.fitInternal(
			[
				[-3, 0],
				[-2, 0],
				[0, 3],
				[0, 2],
				[3, 0],
				[2, 0]
			],
			['west', 'west', 'north', 'north', 'east', 'east']
		);

		expect(clf.classes_.length).toBe(3);
		expect(clf.nSupport_.length).toBe(3);
		expect(clf.intercept_!.shape).toEqual([3]);
		expect(clf.decisionFunction([[2.5, 0]]).shape).toEqual([1, 3]);
		expect(
			clf.predict([
				[2.5, 0],
				[0, 2.5],
				[-2.5, 0]
			])
		).toEqual(['east', 'north', 'west']);
	});

	test('validates hyperparameters', () => {
		expect(() => new SVC({ C: 0 })).toThrow();
		expect(() => new SVC({ C: -1 })).toThrow();
		expect(() => new SVC({ tol: 0 })).toThrow();
		expect(() => new SVC({ gamma: Number.NaN })).toThrow();
		expect(() => new SVC({ gamma: 'invalid' } as never)).toThrow('gamma must be');
		expect(() => new SVC({ maxIter: 100 } as never)).toThrow('not supported by LIBSVM');
	});

	test('throws when predicting before fitting and on dimension mismatch', () => {
		const clf = new SVC();
		expect(() => clf.predict([[1, 2]])).toThrow();
		expect(() => clf.predictProba([[1, 2]])).toThrow();

		clf.fitInternal(
			[
				[1, 2],
				[3, 4]
			],
			['A', 'B']
		);
		expect(() => clf.predict([[1, 2, 3]])).toThrow();
	});

	test('serializes to JSON and roundtrips with fromJSON()', () => {
		const X = [
			[-1, -1],
			[-2, -1],
			[1, 1],
			[2, 1]
		];
		const y = ['neg', 'neg', 'pos', 'pos'];

		const clf = new SVC({ kernel: 'linear', C: 1.0 });
		clf.fitInternal(X, y);

		const json = clf.toJSON();
		const restored = SVC.fromJSON(json);

		const origPred = clf.predict([[1.5, 1.5]]);
		const restoredPred = restored.predict([[1.5, 1.5]]);
		expect(restoredPred).toEqual(origPred);
		clf.dispose();
		restored.dispose();
	});

	test('rejects per-sample weights and non-finite features', () => {
		const clf = new SVC();
		expect(() => clf.fitInternal([[0], [1]], ['a', 'b'], { sampleWeight: [1, 2] })).toThrow(
			'sampleWeight'
		);
		expect(() => clf.fitInternal([[0], [Number.NaN]], ['a', 'b'])).toThrow('NaN or infinity');
	});

	test('rejects empty, ragged, mismatched, and single-class data', () => {
		const clf = new SVC();
		expect(() => clf.fitInternal([], [])).toThrow('non-empty');
		expect(() => clf.fitInternal([[0], [1, 2]], ['a', 'b'])).toThrow('rectangular');
		expect(() => clf.fitInternal([[0], [1]], ['a'])).toThrow('same number of samples');
		expect(() => clf.fitInternal([[0], [1]], ['a', 'a'])).toThrow(
			'at least two distinct classes'
		);
	});

	test('rejects malformed serialized model arrays', () => {
		const clf = new SVC({ kernel: 'linear' });
		clf.fitInternal([[-1], [1]], ['left', 'right']);
		const state = clf.toJSON();
		expect(() => SVC.fromJSON({ ...state, rho: [] })).toThrow('malformed');
		clf.dispose();
	});
});
