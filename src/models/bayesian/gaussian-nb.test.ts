import { describe, expect, test } from 'bun:test';
import { array } from 'numpy-ts/core';
import { GaussianNB } from './gaussian-nb';
import { createTrainingClient } from '../../training';
import { categoricalTrainingData, loadIris, trainTestSplit } from '../../../test/datasets';

describe('GaussianNB', () => {
	test('recovers empirical means on bivariate Gaussian clusters', () => {
		const X = [
			[-1.1, -0.9],
			[-0.9, -1.1],
			[-1.0, -1.0],
			[4.9, 5.1],
			[5.1, 4.9],
			[5.0, 5.0]
		];
		const y = ['clusterA', 'clusterA', 'clusterA', 'clusterB', 'clusterB', 'clusterB'];

		const gnb = new GaussianNB();
		gnb.fitInternal(X, y);

		expect(gnb.score(X, y)).toBe(1.0);

		// Cluster A mean should be close to [-1, -1]
		expect(Number(gnb.theta_!.get([0, 0]))).toBeCloseTo(-1.0, 1);
		expect(Number(gnb.theta_!.get([0, 1]))).toBeCloseTo(-1.0, 1);

		// Cluster B mean should be close to [5, 5]
		expect(Number(gnb.theta_!.get([1, 0]))).toBeCloseTo(5.0, 1);
		expect(Number(gnb.theta_!.get([1, 1]))).toBeCloseTo(5.0, 1);
	});

	test('trains on Fisher Iris benchmark with high test accuracy', () => {
		const iris = loadIris();
		const { XTrain, XTest, yTrain, yTest } = trainTestSplit(iris.data, iris.targetLabels, {
			testSize: 0.2,
			randomState: 42
		});

		const gnb = new GaussianNB();
		gnb.fitInternal(XTrain, yTrain);

		const trainAcc = gnb.score(XTrain, yTrain);
		const testAcc = gnb.score(XTest, yTest);

		expect(trainAcc).toBeGreaterThan(0.9);
		expect(testAcc).toBeGreaterThan(0.9);
	});

	test('predictProba row sums equal 1.0 across classes', () => {
		const iris = loadIris();
		const gnb = new GaussianNB();
		gnb.fitInternal(iris.data, iris.targetLabels);

		const proba = gnb.predictProba(iris.data);
		const nSamples = iris.data.shape[0]!;
		const nClasses = gnb.classes_.length;

		expect(proba.shape).toEqual([nSamples, nClasses]);

		for (let i = 0; i < nSamples; i++) {
			let rowSum = 0;
			for (let c = 0; c < nClasses; c++) {
				const p = Number(proba.get([i, c]));
				expect(p).toBeGreaterThanOrEqual(0);
				expect(p).toBeLessThanOrEqual(1);
				rowSum += p;
			}
			expect(rowSum).toBeCloseTo(1.0, 5);
		}
	});

	test('handles constant zero-variance features safely with varSmoothing', () => {
		// Second feature is constant (variance = 0)
		const X = [
			[1, 5],
			[2, 5],
			[8, 5],
			[9, 5]
		];
		const y = ['low', 'low', 'high', 'high'];

		const gnb = new GaussianNB({ varSmoothing: 1e-5 });
		gnb.fitInternal(X, y);

		const preds = gnb.predict([
			[1.5, 5],
			[8.5, 5]
		]);
		expect(preds).toEqual(['low', 'high']);
	});

	test('keeps worker predictions finite when varSmoothing is zero', async () => {
		const packed = categoricalTrainingData(array([[1], [1], [1], [1]]), ['a', 'a', 'b', 'b']);
		const model = (
			await createTrainingClient().train({
				algorithm: 'gaussian-nb',
				classLabels: packed.classLabels,
				data: packed.data,
				options: { varSmoothing: 0 }
			}).result
		).model;
		const probabilities = model.predictProba([[1]]);

		expect(
			Array.from({ length: probabilities.size }, (_, index) =>
				Number(probabilities.iget(index))
			).every(Number.isFinite)
		).toBe(true);
	});

	test('validates constructor parameters', () => {
		expect(() => new GaussianNB({ varSmoothing: -1 })).toThrow();
	});

	test('uses an explicit primary prior and preserves the Gaussian alias through restoration', () => {
		const X = [[0], [1], [100], [101]];
		const y = ['a', 'a', 'b', 'b'];
		const primary = new GaussianNB({ classPrior: [0.3, 0.7], priors: [0.9, 0.1] });
		const alias = new GaussianNB({ classPrior: null, priors: [0.9, 0.1] });
		expect(primary.fitInternal(X, y).classPrior_!.toArray()).toEqual([0.3, 0.7]);
		expect(alias.fitInternal(X, y).classPrior_!.toArray()).toEqual([0.9, 0.1]);
		const zero = new GaussianNB({ classPrior: [1, 0] }).fitInternal(X, y);
		expect(zero.predict([[100]])).toEqual(['a']);
		expect(zero.predictProba([[100]]).toArray()).toEqual([[1, 0]]);
		expect(zero.predictLogProba([[100]]).iget(1)).toBe(-Infinity);
		expect(zero.unsupportedRows([[100]])).toEqual(Uint8Array.of(0));
		const record = new GaussianNB({ classPrior: { b: 0, a: 1 } }).fitInternal(X, y);
		const states = [
			structuredClone(record.toJSON()),
			JSON.parse(JSON.stringify(record)) as Record<string, unknown>
		];
		for (const state of states) {
			const restored = GaussianNB.fromJSON(state);
			expect(restored.getParams()).toEqual({
				classPrior: { b: 0, a: 1 },
				priors: null,
				varSmoothing: 1e-9
			});
			expect(restored.predictProba([[100]]).toArray()).toEqual([[1, 0]]);
		}
		const legacy = GaussianNB.fromJSON({ ...alias.toJSON(), params: { priors: [0.9, 0.1] } });
		expect(legacy.getParams()).toMatchObject({ classPrior: null, priors: [0.9, 0.1] });
	});

	test('rejects a prior vector that does not match the observed class count', () => {
		const model = new GaussianNB({ priors: [1] });
		expect(() => model.fitInternal([[0], [1]], ['a', 'b'])).toThrow(
			new Error('priors must contain at least two values.')
		);
		expect(() =>
			new GaussianNB({ priors: [0.2, 0.3, 0.5] }).fitInternal([[0], [1]], ['a', 'b'])
		).toThrow(new Error('priors must contain one value for each of the 2 observed classes.'));
	});

	test('throws on predicting before fitting, dimension mismatch, and single class', () => {
		const gnb = new GaussianNB();
		expect(() => gnb.predict([[1, 2]])).toThrow('trained yet');

		expect(() =>
			gnb.fitInternal(
				[
					[1, 2],
					[3, 4]
				],
				['same', 'same']
			)
		).toThrow('at least 2');

		gnb.fitInternal(
			[
				[1, 2],
				[3, 4]
			],
			['A', 'B']
		);
		expect(() => gnb.predict([[1, 2, 3]])).toThrow('features');
	});

	test('serializes to JSON and roundtrips with fromJSON()', () => {
		const iris = loadIris();
		const gnb = new GaussianNB();
		gnb.fitInternal(iris.data, iris.targetLabels);

		const json = gnb.toJSON();
		const restored = GaussianNB.fromJSON(json);

		const sample = iris.data.slice('0:10');
		const origPreds = gnb.predict(sample);
		const restoredPreds = restored.predict(sample);

		expect(restoredPreds).toEqual(origPreds);
	});

	describe('joint log-likelihood and additive terms', () => {
		const X = [
			[1, 2],
			[1.2, 1.8],
			[0.8, 2.2],
			[4, 5],
			[4.2, 5.1],
			[3.9, 4.8]
		];
		const y = ['a', 'a', 'a', 'b', 'b', 'b'];
		const fit = () => {
			const model = new GaussianNB();
			model.fitInternal(X, y);
			return model;
		};
		const probe = [
			[1.1, 2.0],
			[3.5, 4.0]
		];

		test('additive terms sum left to right to predictJointLogProba exactly', () => {
			const model = fit();
			const jll = model.predictJointLogProba(probe).toArray() as number[][];
			const terms = model.additiveScoreTerms(probe);
			const K = model.classes_.length;
			const T = X[0]!.length + 1;
			expect(terms.length).toBe(probe.length * K * T);
			for (let i = 0; i < probe.length; i++) {
				for (let c = 0; c < K; c++) {
					let sum = terms[(i * K + c) * T]!;
					for (let j = 1; j < T; j++) sum += terms[(i * K + c) * T + j]!;
					expect(sum).toBe(jll[i]![c]!);
				}
			}
		});

		test('softmax of the joint log-likelihood equals predictProba', () => {
			const model = fit();
			const jll = model.predictJointLogProba(probe).toArray() as number[][];
			const proba = model.predictProba(probe).toArray() as number[][];
			for (let i = 0; i < jll.length; i++) {
				const m = Math.max(...jll[i]!);
				const e = jll[i]!.map((v) => Math.exp(v - m));
				const total = e.reduce((a, b) => a + b, 0);
				e.forEach((v, c) =>
					expect(Math.abs(v / total - proba[i]![c]!)).toBeLessThan(1e-12)
				);
			}
		});

		test('predict still picks the joint log-likelihood argmax', () => {
			const model = fit();
			const jll = model.predictJointLogProba(X).toArray() as number[][];
			const labels = model.predict(X);
			jll.forEach((row, i) => {
				expect(labels[i]).toBe(model.classes_[row.indexOf(Math.max(...row))]);
			});
		});

		test('wrong column counts throw the existing message on every method', () => {
			const model = fit();
			const p = X[0]!.length;
			for (const q of [p - 1, p + 1]) {
				const bad = [Array.from({ length: q }, () => 1)];
				const message = `X has ${q} features, but GaussianNB is expecting ${p} features.`;
				expect(() => model.predict(bad)).toThrow(message);
				expect(() => model.predictProba(bad)).toThrow(message);
				expect(() => model.predictJointLogProba(bad)).toThrow(message);
				expect(() => model.additiveScoreTerms(bad)).toThrow(message);
			}
		});

		test('unfitted models throw the existing error', () => {
			const model = new GaussianNB();
			const message =
				'Model has not been trained yet. Train with createTrainingClient().train(...) first.';
			expect(() => model.predictJointLogProba(probe)).toThrow(message);
			expect(() => model.additiveScoreTerms(probe)).toThrow(message);
		});
	});

	test('GaussianNB predictJointLogProba matches the hand-computed formula', () => {
		const model = new GaussianNB();
		model.fitInternal([[1], [3], [10], [14]], ['a', 'a', 'b', 'b']);
		const theta = model.theta_!.toArray() as number[][];
		const variance = model.var_!.toArray() as number[][];
		const prior = model.classPrior_!.toArray() as number[];
		const x = 2.5;
		const jll = model.predictJointLogProba([[x]]).toArray() as number[][];
		for (let c = 0; c < 2; c++) {
			const mu = theta[c]![0]!;
			const v = variance[c]![0]!;
			const expected =
				Math.log(prior[c]!) - 0.5 * Math.log(2 * Math.PI * v) - (x - mu) ** 2 / (2 * v);
			expect(Math.abs(jll[0]![c]! - expected)).toBeLessThan(1e-12 * Math.abs(expected));
		}
	});
});
