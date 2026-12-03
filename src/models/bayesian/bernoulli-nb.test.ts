import { describe, expect, test } from 'bun:test';
import { array } from 'numpy-ts/core';
import { BernoulliNB } from './bernoulli-nb';
import { createTrainingClient } from '../../training';
import { categoricalTrainingData, loadIris, trainTestSplit } from '../../../test/datasets';

describe('BernoulliNB', () => {
	test('trains asynchronously through the worker client on binarized Iris data', async () => {
		const iris = loadIris();
		const binaryFeatures = iris.data.slice('0:100');
		const split = trainTestSplit(binaryFeatures, iris.targetLabels.slice(0, 100), {
			testSize: 0.2,
			randomState: 42
		});
		const packed = categoricalTrainingData(split.XTrain, split.yTrain);
		const model = (
			await createTrainingClient().train({
				algorithm: 'bernoulli-nb',
				classLabels: packed.classLabels,
				data: packed.data,
				options: { alpha: 1, binarize: 2.5 }
			}).result
		).model;

		expect(model).toBeInstanceOf(BernoulliNB);
		expect(model.score(split.XTest, split.yTest)).toBeGreaterThan(0.9);
	});

	test('classifies binary presence/absence feature vectors', () => {
		// Features: [has_mention, has_link, has_bad_words]
		const X = [
			[1, 1, 1], // spam
			[0, 1, 1], // spam
			[1, 1, 1], // spam
			[0, 0, 0], // ham
			[1, 0, 0], // ham
			[0, 1, 0] // ham
		];
		const y = ['spam', 'spam', 'spam', 'ham', 'ham', 'ham'];

		const bnb = new BernoulliNB({ alpha: 1.0 });
		bnb.fitInternal(X, y);

		expect(bnb.score(X, y)).toBe(1.0);

		// Message with bad words and link -> spam
		expect(bnb.predict([[0, 1, 1]])).toEqual(['spam']);

		// Clean message with no bad words -> ham
		expect(bnb.predict([[0, 0, 0]])).toEqual(['ham']);
	});

	test('applies binarize threshold on continuous values', () => {
		// Continuous values with threshold at 0.5
		const X = [
			[0.2, 0.8],
			[0.1, 0.9],
			[0.7, 0.3],
			[0.8, 0.1]
		];
		const y = ['class1', 'class1', 'class2', 'class2'];

		const bnb = new BernoulliNB({ binarize: 0.5 });
		bnb.fitInternal(X, y);

		expect(bnb.score(X, y)).toBe(1.0);
		expect(bnb.predict([[0.05, 0.95]])).toEqual(['class1']);
		expect(bnb.predict([[0.95, 0.05]])).toEqual(['class2']);
	});

	test('predictProba rows sum to 1.0', () => {
		const X = [
			[1, 0],
			[0, 1]
		];
		const y = ['A', 'B'];

		const bnb = new BernoulliNB({ alpha: 1.0 });
		bnb.fitInternal(X, y);

		const proba = bnb.predictProba([
			[1, 1],
			[0, 0]
		]);
		expect(proba.shape).toEqual([2, 2]);

		for (let i = 0; i < 2; i++) {
			const p0 = Number(proba.get([i, 0]));
			const p1 = Number(proba.get([i, 1]));
			expect(p0).toBeGreaterThanOrEqual(0);
			expect(p1).toBeGreaterThanOrEqual(0);
			expect(p0 + p1).toBeCloseTo(1.0, 5);
		}
	});

	test('handles unsmoothed zero and one feature probabilities in worker predictions', async () => {
		const packed = categoricalTrainingData(array([[0], [0], [1], [1]]), ['A', 'A', 'B', 'B']);
		const model = (
			await createTrainingClient().train({
				algorithm: 'bernoulli-nb',
				classLabels: packed.classLabels,
				data: packed.data,
				options: { alpha: 0, forceAlpha: true }
			}).result
		).model;
		const probabilities = model.predictProba([[0], [1]]);

		expect(probabilities.shape).toEqual([2, 2]);
		for (let row = 0; row < 2; row += 1) {
			const p0 = Number(probabilities.get([row, 0]));
			const p1 = Number(probabilities.get([row, 1]));
			expect(Number.isFinite(p0)).toBe(true);
			expect(Number.isFinite(p1)).toBe(true);
			expect(p0 + p1).toBeCloseTo(1, 12);
		}
	});

	test('validates hyperparameter bounds', () => {
		expect(() => new BernoulliNB({ alpha: -1 })).toThrow();
	});

	test('rejects a class prior vector that does not match the observed classes', () => {
		const model = new BernoulliNB({ classPrior: [1] });
		expect(() => model.fitInternal([[0], [1]], ['a', 'b'])).toThrow(
			new Error('classPrior must contain at least two values.')
		);
		expect(() =>
			new BernoulliNB({ classPrior: [0.2, 0.3, 0.5] }).fitInternal([[0], [1]], ['a', 'b'])
		).toThrow(
			new Error('classPrior must contain one value for each of the 2 observed classes.')
		);
	});

	test('throws on predicting before fitting and dimension mismatch', () => {
		const bnb = new BernoulliNB();
		expect(() => bnb.predict([[1, 0]])).toThrow('trained yet');

		bnb.fitInternal(
			[
				[1, 0],
				[0, 1]
			],
			['A', 'B']
		);
		expect(() => bnb.predict([[1, 0, 1]])).toThrow('features');
	});

	test('serializes to JSON and roundtrips with fromJSON()', () => {
		const X = [
			[1, 0],
			[0, 1]
		];
		const y = ['yes', 'no'];

		const bnb = new BernoulliNB({ alpha: 1.0 });
		bnb.fitInternal(X, y);

		const json = bnb.toJSON();
		const restored = BernoulliNB.fromJSON(json);

		const origPred = bnb.predict([[1, 0]]);
		const restoredPred = restored.predict([[1, 0]]);

		expect(restoredPred).toEqual(origPred);
	});

	describe('joint log-likelihood and additive terms', () => {
		const X = [
			[1, 1, 1],
			[0, 1, 1],
			[1, 1, 1],
			[0, 0, 0],
			[1, 0, 0],
			[0, 1, 0]
		];
		const y = ['spam', 'spam', 'spam', 'ham', 'ham', 'ham'];
		const fit = () => {
			const model = new BernoulliNB({ alpha: 1 });
			model.fitInternal(X, y);
			return model;
		};
		const probe = [
			[1, 0, 1],
			[0, 0, 0]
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
				const message = `X has ${q} features, but BernoulliNB is expecting ${p} features.`;
				expect(() => model.predict(bad)).toThrow(message);
				expect(() => model.predictProba(bad)).toThrow(message);
				expect(() => model.predictJointLogProba(bad)).toThrow(message);
				expect(() => model.additiveScoreTerms(bad)).toThrow(message);
			}
		});

		test('unfitted models throw the existing error', () => {
			const model = new BernoulliNB({ alpha: 1 });
			const message =
				'Model has not been trained yet. Train with createTrainingClient().train(...) first.';
			expect(() => model.predictJointLogProba(probe)).toThrow(message);
			expect(() => model.additiveScoreTerms(probe)).toThrow(message);
		});
	});

	test('BernoulliNB exposes presence log probabilities and priors', () => {
		const X = [
			[1, 0],
			[1, 1],
			[0, 0],
			[0, 1],
			[0, 0]
		];
		const y = ['a', 'a', 'b', 'b', 'b'];
		const model = new BernoulliNB({ alpha: 1 });
		model.fitInternal(X, y);
		const flp = model.featureLogProb_!.toArray() as number[][];
		// class a: N_c = 2, N_c0 = 2, N_c1 = 1; class b: N_c = 3, N_c0 = 0, N_c1 = 1
		expect(flp[0]![0]).toBeCloseTo(Math.log((2 + 1) / (2 + 2)), 12);
		expect(flp[0]![1]).toBeCloseTo(Math.log((1 + 1) / (2 + 2)), 12);
		expect(flp[1]![0]).toBeCloseTo(Math.log((0 + 1) / (3 + 2)), 12);
		expect(flp[1]![1]).toBeCloseTo(Math.log((1 + 1) / (3 + 2)), 12);

		const prior = model.classLogPrior_!.toArray() as number[];
		expect(prior.reduce((a, v) => a + Math.exp(v), 0)).toBeCloseTo(1, 12);
		const uniform = new BernoulliNB({ fitPrior: false });
		uniform.fitInternal(X, y);
		const uniformPrior = uniform.classLogPrior_!.toArray() as number[];
		expect(uniformPrior.reduce((a, v) => a + Math.exp(v), 0)).toBeCloseTo(1, 12);
		const supplied = new BernoulliNB({ classPrior: [0.3, 0.7] });
		supplied.fitInternal(X, y);
		expect((supplied.classLogPrior_!.toArray() as number[])[1]).toBe(Math.log(0.7));

		// absent feature uses log(1 - p)
		const jll = model.predictJointLogProba([[1, 0]]).toArray() as number[][];
		const expectedA = prior[0]! + flp[0]![0]! + Math.log(1 - Math.exp(flp[0]![1]!));
		expect(Math.abs(jll[0]![0]! - expectedA)).toBeLessThan(1e-12 * Math.abs(expectedA));

		const tensor = model.featureLogProb_!;
		const before = JSON.stringify(tensor.toArray());
		tensor.set([0, 0], 42);
		expect(JSON.stringify(model.featureLogProb_!.toArray())).toBe(before);
	});
});
