import { describe, expect, test } from 'bun:test';
import { array } from 'numpy-ts/core';
import { MultinomialNB } from './multinomial-nb';
import { createTrainingClient } from '../../training';
import { categoricalTrainingData, loadIris, trainTestSplit } from '../../../test/datasets';

describe('MultinomialNB', () => {
	test('trains asynchronously through the worker client on Iris feature counts', async () => {
		const iris = loadIris();
		const split = trainTestSplit(iris.data, iris.targetLabels, {
			testSize: 0.2,
			randomState: 42
		});
		const packed = categoricalTrainingData(split.XTrain, split.yTrain);
		const model = (
			await createTrainingClient().train({
				algorithm: 'multinomial-nb',
				classLabels: packed.classLabels,
				data: packed.data,
				options: { alpha: 1 }
			}).result
		).model;

		expect(model).toBeInstanceOf(MultinomialNB);
		expect(model.score(split.XTest, split.yTest)).toBeGreaterThan(0.5);
	});

	test('classifies text token count vectors accurately', () => {
		// Features: [goal, match, code, bug]
		const X = [
			[3, 2, 0, 0], // sports
			[2, 1, 0, 0], // sports
			[4, 3, 0, 0], // sports
			[0, 0, 5, 3], // tech
			[0, 0, 2, 4], // tech
			[0, 0, 3, 2] // tech
		];
		const y = ['sports', 'sports', 'sports', 'tech', 'tech', 'tech'];

		const mnb = new MultinomialNB({ alpha: 1.0 });
		mnb.fitInternal(X, y);

		expect(mnb.score(X, y)).toBe(1.0);

		// Query sports document: [2, 1, 0, 0]
		expect(mnb.predict([[2, 1, 0, 0]])).toEqual(['sports']);

		// Query tech document: [0, 0, 4, 1]
		expect(mnb.predict([[0, 0, 4, 1]])).toEqual(['tech']);
	});

	test('applies Laplace smoothing so zero-count words do not zero out probabilities', () => {
		const X = [
			[2, 0],
			[0, 2]
		];
		const y = ['A', 'B'];

		const mnb = new MultinomialNB({ alpha: 1.0 });
		mnb.fitInternal(X, y);

		// Query with word not seen in class B: [1, 0]
		const proba = mnb.predictProba([[1, 0]]);
		expect(proba.shape).toEqual([1, 2]);

		const pA = Number(proba.get([0, 0]));
		const pB = Number(proba.get([0, 1]));

		expect(pA).toBeGreaterThan(pB);
		expect(pB).toBeGreaterThan(0); // Not zero thanks to smoothing
		expect(pA + pB).toBeCloseTo(1.0, 5);
	});

	test('handles zero-count classes with alpha zero and rejects negative predictions', async () => {
		const packed = categoricalTrainingData(array([[0], [0], [0], [0]]), ['A', 'A', 'B', 'B']);
		const model = (
			await createTrainingClient().train({
				algorithm: 'multinomial-nb',
				classLabels: packed.classLabels,
				data: packed.data,
				options: { alpha: 0, forceAlpha: true }
			}).result
		).model;
		const probabilities = model.predictProba([[0]]);

		expect(
			Array.from({ length: probabilities.size }, (_, index) =>
				Number(probabilities.iget(index))
			).every(Number.isFinite)
		).toBe(true);
		expect(() => model.predict([[-1]])).toThrow('non-negative');
	});

	test('rejects negative count feature values', () => {
		const mnb = new MultinomialNB();
		expect(() =>
			mnb.fitInternal(
				[
					[-1, 2],
					[1, 2]
				],
				['A', 'B']
			)
		).toThrow('non-negative');
	});

	test('validates hyperparameter bounds', () => {
		expect(() => new MultinomialNB({ alpha: -0.5 })).toThrow();
	});

	test('uses label-keyed priors for an unsupported row', () => {
		const model = new MultinomialNB({ alpha: 0, classPrior: { b: 0.8, a: 0.2 } });
		model.fitInternal(
			[
				[1, 0],
				[0, 1]
			],
			['a', 'b']
		);
		const input = [[1, 1]];
		const probabilities = model.predictProba(input);
		expect(model.unsupportedRows(input)).toEqual(Uint8Array.of(1));
		expect(model.predict(input)).toEqual(['b']);
		expect(Number(probabilities.iget(0))).toBeCloseTo(0.2, 14);
		expect(Number(probabilities.iget(1))).toBeCloseTo(0.8, 14);
	});

	test('rejects a class prior vector that does not match the observed classes', () => {
		const model = new MultinomialNB({ classPrior: [1] });
		expect(() => model.fitInternal([[1], [1]], ['a', 'b'])).toThrow(
			new Error('classPrior must contain at least two values.')
		);
		expect(() =>
			new MultinomialNB({ classPrior: [0.2, 0.3, 0.5] }).fitInternal([[1], [1]], ['a', 'b'])
		).toThrow(
			new Error('classPrior must contain one value for each of the 2 observed classes.')
		);
	});

	test('throws on predicting before fitting and dimension mismatch', () => {
		const mnb = new MultinomialNB();
		expect(() => mnb.predict([[1, 2]])).toThrow('trained yet');

		mnb.fitInternal(
			[
				[1, 2],
				[3, 4]
			],
			['A', 'B']
		);
		expect(() => mnb.predict([[1, 2, 3]])).toThrow('features');
	});

	test('serializes to JSON and roundtrips with fromJSON()', () => {
		const X = [
			[3, 1],
			[1, 4]
		];
		const y = ['cat', 'dog'];

		const mnb = new MultinomialNB({ alpha: 0.5 });
		mnb.fitInternal(X, y);

		const json = mnb.toJSON();
		const restored = MultinomialNB.fromJSON(json);

		const origPred = mnb.predict([[2, 2]]);
		const restoredPred = restored.predict([[2, 2]]);

		expect(restoredPred).toEqual(origPred);
	});

	describe('joint log-likelihood and additive terms', () => {
		const X = [
			[3, 0, 1],
			[2, 1, 0],
			[4, 0, 0],
			[0, 3, 2],
			[1, 4, 1],
			[0, 2, 5]
		];
		const y = ['a', 'a', 'a', 'b', 'b', 'b'];
		const fit = () => {
			const model = new MultinomialNB({ alpha: 1 });
			model.fitInternal(X, y);
			return model;
		};
		const probe = [
			[1, 0, 2],
			[0, 3, 0]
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
				const message = `X has ${q} features, but MultinomialNB is expecting ${p} features.`;
				expect(() => model.predict(bad)).toThrow(message);
				expect(() => model.predictProba(bad)).toThrow(message);
				expect(() => model.predictJointLogProba(bad)).toThrow(message);
				expect(() => model.additiveScoreTerms(bad)).toThrow(message);
			}
		});

		test('unfitted models throw the existing error', () => {
			const model = new MultinomialNB({ alpha: 1 });
			const message =
				'Model has not been trained yet. Train with createTrainingClient().train(...) first.';
			expect(() => model.predictJointLogProba(probe)).toThrow(message);
			expect(() => model.additiveScoreTerms(probe)).toThrow(message);
		});
	});

	test('MultinomialNB log priors and joint log-likelihood follow the formulas', () => {
		const X = [
			[2, 0],
			[1, 1],
			[0, 3],
			[0, 2]
		];
		const y = ['a', 'a', 'a', 'b'];
		const empirical = new MultinomialNB({ alpha: 1 });
		empirical.fitInternal(X, y);
		const logPrior = empirical.classLogPrior_!.toArray() as number[];
		expect(logPrior[0]).toBe(Math.log(0.75));
		expect(logPrior[1]).toBe(Math.log(0.25));
		expect(logPrior.reduce((a, v) => a + Math.exp(v), 0)).toBeCloseTo(1, 12);

		const uniform = new MultinomialNB({ alpha: 1, fitPrior: false });
		uniform.fitInternal(X, y);
		const uniformPrior = uniform.classLogPrior_!.toArray() as number[];
		expect(uniformPrior.reduce((a, v) => a + Math.exp(v), 0)).toBeCloseTo(1, 12);
		expect(uniformPrior[0]).toBe(Math.log(0.5));

		const supplied = new MultinomialNB({ alpha: 1, classPrior: [0.2, 0.8] });
		supplied.fitInternal(X, y);
		const suppliedPrior = supplied.classLogPrior_!.toArray() as number[];
		expect(suppliedPrior[0]).toBe(Math.log(0.2));
		expect(suppliedPrior[1]).toBe(Math.log(0.8));

		const flp = empirical.featureLogProb_!.toArray() as number[][];
		const jll = empirical.predictJointLogProba([[2, 1]]).toArray() as number[][];
		for (let c = 0; c < 2; c++) {
			const expected = logPrior[c]! + 2 * flp[c]![0]! + 1 * flp[c]![1]!;
			expect(Math.abs(jll[0]![c]! - expected)).toBeLessThan(1e-12 * Math.abs(expected));
		}
	});

	test('MultinomialNB rejects negative input and copies its prior tensor', () => {
		const model = new MultinomialNB();
		model.fitInternal(
			[
				[1, 0],
				[0, 1]
			],
			['a', 'b']
		);
		expect(() => model.predictJointLogProba([[-1, 0]])).toThrow();
		expect(() => model.additiveScoreTerms([[-1, 0]])).toThrow();
		const prior = model.classLogPrior_!;
		const before = (prior.toArray() as number[]).slice();
		prior.set([0], 42);
		expect(model.classLogPrior_!.toArray()).toEqual(before);
	});
});
