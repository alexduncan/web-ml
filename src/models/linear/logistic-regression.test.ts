// logistic-regression.test.ts
import { beforeEach, describe, expect, test } from 'bun:test';
import { array } from 'numpy-ts/core';
import { LogisticRegression } from './logistic-regression';
import { createTrainingClient } from '../../training';
import { categoricalTrainingData, loadIris, trainTestSplit } from '../../../test/datasets';

describe('Logistic Regression', () => {
	let model: LogisticRegression;

	// A linearly separable dataset (similar to an AND gate)
	const X_train = array([
		[0, 0],
		[0, 1],
		[1, 0],
		[1, 1]
	]);
	const y_train = array([0, 0, 0, 1]);

	beforeEach(() => {
		// Initialize a fresh model before each test
		model = new LogisticRegression({
			solver: 'sgd',
			learningRate: 0.1,
			nIterations: 1000,
			threshold: 0.5
		});
	});

	test('defaults to Adam and validates solver-specific penalty and learning-rate rules', () => {
		expect(new LogisticRegression().getParams().solver).toBe('adam');
		expect(() => new LogisticRegression({ learningRate: 0.01 })).toThrow('fixed learningRate');
		expect(() => new LogisticRegression({ solver: 'lbfgs', penalty: 'l1' })).toThrow(
			'only none and l2'
		);
		expect(
			() => new LogisticRegression({ solver: 'coordinate_descent', learningRate: 0.01 })
		).toThrow('does not accept learningRate');
	});

	test('Adam and coordinate descent accept every LogisticRegression penalty', async () => {
		const features = array([[-2], [-1], [1], [2]]);
		const labels = [0, 0, 1, 1] as const;
		for (const solver of ['adam', 'coordinate_descent'] as const) {
			for (const penalty of ['none', 'l1', 'l2', 'elasticnet'] as const) {
				const trained = (
					await createTrainingClient().train({
						algorithm: 'logistic-regression',
						classLabels: [0, 1],
						options: { solver, penalty, maxIter: 2, tol: 0 },
						data: categoricalTrainingData(features, labels).data
					}).result
				).model;
				expect(trained.getTrainingHistory()).toHaveLength(2);
				expect(trained.predictProbability(features).data.every(Number.isFinite)).toBe(true);
			}
		}
	});

	test('L-BFGS accepts none and L2 penalties and rejects L1 and elastic-net', async () => {
		const features = array([[-2], [-1], [1], [2]]);
		const labels = [0, 0, 1, 1] as const;
		for (const penalty of ['none', 'l2'] as const) {
			const trained = (
				await createTrainingClient().train({
					algorithm: 'logistic-regression',
					classLabels: [0, 1],
					options: { solver: 'lbfgs', penalty, maxIter: 2, tol: 0 },
					data: categoricalTrainingData(features, labels).data
				}).result
			).model;
			expect(trained.getTrainingHistory()).toHaveLength(2);
		}
		for (const penalty of ['l1', 'elasticnet'] as const) {
			const invalidRun = createTrainingClient().train({
				algorithm: 'logistic-regression',
				classLabels: [0, 1],
				options: { solver: 'lbfgs', penalty, maxIter: 2 },
				data: categoricalTrainingData(features, labels).data
			});
			await expect(invalidRun.result).rejects.toMatchObject({ code: 'invalid-request' });
		}
	});

	test('all LogisticRegression solvers support OVR and independent multi-label outputs', async () => {
		const solvers = ['sgd', 'adam', 'lbfgs', 'coordinate_descent'] as const;
		for (const solver of solvers) {
			const options = {
				solver,
				penalty: solver === 'adam' ? 'elasticnet' : 'l2',
				maxIter: 2,
				tol: 0
			} as const;
			const ovr = (
				await createTrainingClient().train({
					algorithm: 'logistic-regression',
					classLabels: ['low', 'middle', 'high'],
					options,
					data: {
						sampleCount: 6,
						featureCount: 1,
						targetCount: 1,
						batches: (async function* () {
							yield {
								rowCount: 6,
								features: new Float64Array([-3, -2, -1, 1, 2, 3]),
								targets: new Float64Array([0, 0, 1, 1, 2, 2])
							};
						})()
					}
				}).result
			).model;
			expect(ovr.coef_?.shape).toEqual([3, 1]);
			expect(ovr.getTrainingHistory()).toHaveLength(2);

			const multiLabel = (
				await createTrainingClient().train({
					algorithm: 'logistic-regression',
					classLabels: ['left', 'right'],
					options: { ...options, multiLabel: true },
					data: {
						sampleCount: 4,
						featureCount: 1,
						targetCount: 2,
						batches: (async function* () {
							yield {
								rowCount: 4,
								features: new Float64Array([-2, -1, 1, 2]),
								targets: new Float64Array([1, 0, 1, 1, 0, 1, 0, 0])
							};
						})()
					}
				}).result
			).model;
			expect(multiLabel.coef_?.shape).toEqual([2, 1]);
			expect(multiLabel.predictProba(array([[-2], [-1], [1], [2]])).shape).toEqual([4, 2]);
			expect(multiLabel.getTrainingHistory()).toHaveLength(2);
		}
	});

	test('uses objective change for SGD and Adam and KKT or gradient norms for second-order solvers', async () => {
		const features = array([[-2], [-1], [1], [2]]);
		const labels = [0, 0, 1, 1] as const;
		for (const solver of ['sgd', 'adam', 'lbfgs', 'coordinate_descent'] as const) {
			const trained = (
				await createTrainingClient().train({
					algorithm: 'logistic-regression',
					classLabels: [0, 1],
					options: {
						solver,
						penalty: 'l2',
						maxIter: 8,
						tol: 1e9,
						...(solver === 'sgd' ? { learningRate: 0.01 } : {})
					},
					data: categoricalTrainingData(features, labels).data
				}).result
			).model;
			expect(trained.getTrainingHistory()).toHaveLength(
				solver === 'sgd' || solver === 'adam' ? 2 : 1
			);
		}
	});

	test('Example usage executes correctly', () => {
		const X = array([
			[0, 0],
			[2, 1],
			[2, 0],
			[0, 1]
		]);
		const y = array([1, 1, 1, 0]);
		model.fitInternal(X, y);
		expect(model.score(X, y)).toBeGreaterThan(0.5);
	});

	test('trains asynchronously through the worker client on binary Iris data', async () => {
		const iris = loadIris();
		const binaryFeatures = iris.data.slice('0:100');
		const split = trainTestSplit(binaryFeatures, iris.targetLabels.slice(0, 100), {
			testSize: 0.2,
			randomState: 42
		});
		const packed = categoricalTrainingData(split.XTrain, split.yTrain);
		const trained = (
			await createTrainingClient().train({
				algorithm: 'logistic-regression',
				classLabels: [packed.classLabels[0]!, packed.classLabels[1]!] as const,
				data: packed.data,
				options: { solver: 'sgd', learningRate: 0.1, maxIter: 1000 }
			}).result
		).model;

		expect(trained).toBeInstanceOf(LogisticRegression);
		expect(trained.score(split.XTest, split.yTest)).toBeGreaterThan(0.9);
		const restored = LogisticRegression.fromJSON(trained.toJSON());
		expect(restored.predict(split.XTest)).toEqual(trained.predict(split.XTest));
		const probabilities = trained.predictProba(split.XTest);
		expect(probabilities.shape).toEqual([split.XTest.shape[0]!, 2]);
		for (let row = 0; row < probabilities.shape[0]!; row += 1) {
			const rowSum =
				Number(probabilities.get([row, 0])) + Number(probabilities.get([row, 1]));
			expect(rowSum).toBeCloseTo(1, 12);
		}
	});

	test('L2 regularization shrinks worker-trained coefficients', async () => {
		const features = array([[0], [1], [2], [3], [4], [5]]);
		const labels = [0, 0, 0, 1, 1, 1] as const;
		const packed = categoricalTrainingData(features, labels);
		const common = {
			algorithm: 'logistic-regression' as const,
			classLabels: packed.classLabels as readonly [number, number],
			options: { solver: 'sgd', learningRate: 0.05, maxIter: 800 },
			data: packed.data
		};
		const unregularized = (await createTrainingClient().train(common).result).model;
		const regularized = (
			await createTrainingClient().train({
				...common,
				options: { ...common.options, penalty: 'l2', C: 0.05 },
				data: categoricalTrainingData(features, labels).data
			}).result
		).model;

		expect(Math.abs(Number(regularized.coef_?.iget(0)))).toBeLessThan(
			Math.abs(Number(unregularized.coef_?.iget(0)))
		);
	});

	test('balanced class weights alter an imbalanced worker fit', async () => {
		const features = array([[0], [0], [0], [0], [0], [0], [0], [0]]);
		const labels = [0, 0, 0, 0, 0, 0, 0, 1] as const;
		const train = (classWeight: 'balanced' | null) =>
			createTrainingClient()
				.train({
					algorithm: 'logistic-regression',
					classLabels: [0, 1],
					options: { solver: 'sgd', classWeight, maxIter: 1, learningRate: 0.1 },
					data: categoricalTrainingData(features, labels).data
				})
				.result.then(({ model }) => model);
		const unweighted = await train(null);
		const balanced = await train('balanced');
		expect(Number(balanced.intercept_?.iget(0))).toBeCloseTo(0, 12);
		expect(Number(unweighted.intercept_?.iget(0))).toBeLessThan(0);
	});

	test('trains one-vs-rest multiclass outputs and hydrates matrix coefficients', async () => {
		const features = array([[-3], [-2], [-1], [1], [2], [3]]);
		const request = {
			algorithm: 'logistic-regression' as const,
			classLabels: ['low', 'middle', 'high'],
			options: {
				solver: 'sgd',
				maxIter: 150,
				learningRate: 0.1,
				penalty: 'l2' as const,
				C: 2
			},
			data: {
				sampleCount: 6,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {
					yield {
						rowCount: 6,
						features: new Float64Array([-3, -2, -1, 1, 2, 3]),
						targets: new Float64Array([0, 0, 1, 1, 2, 2])
					};
				})()
			}
		};
		const trained = (await createTrainingClient().train(request).result).model;
		expect(trained.coef_?.shape).toEqual([3, 1]);
		expect(trained.intercept_?.shape).toEqual([3]);
		expect(trained.predictProba(features).shape).toEqual([6, 3]);
		expect(trained.predict(features)).toHaveLength(6);
	});

	test('trains indicator-matrix multi-label output with class weighting and elastic net', async () => {
		const features = array([[-2], [-1], [1], [2]]);
		const targets = new Float64Array([1, 0, 1, 1, 0, 1, 0, 0]);
		const trained = (
			await createTrainingClient().train({
				algorithm: 'logistic-regression',
				classLabels: ['left', 'right'],
				options: {
					multiLabel: true,
					classWeight: 'balanced',
					penalty: 'elasticnet',
					l1Ratio: 0.35,
					solver: 'adam',
					maxIter: 100
				},
				data: {
					sampleCount: 4,
					featureCount: 1,
					targetCount: 2,
					batches: (async function* () {
						yield {
							rowCount: 4,
							features: new Float64Array([-2, -1, 1, 2]),
							targets
						};
					})()
				}
			}).result
		).model;
		expect(trained.multiLabel).toBe(true);
		expect(trained.predictProba(features).shape).toEqual([4, 2]);
		expect(trained.predictMultiLabel(features)).toHaveLength(4);
		expect(() => trained.predict(features)).toThrow('Use predictMultiLabel()');
		expect(
			trained.scoreMultiLabel(
				features,
				array([
					[1, 0],
					[1, 1],
					[0, 1],
					[0, 0]
				])
			)
		).toBeGreaterThanOrEqual(0);
	});

	test('throws error if predicting before fitting', () => {
		expect(() => model.predictProbability(X_train)).toThrow(
			'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
		);
	});

	test('successfully trains and achieves high accuracy on separable data', () => {
		model.fitInternal(X_train, y_train);

		const accuracy = model.score(X_train, y_train);
		expect(accuracy).toBe(1.0); // Should perfectly separate this simple dataset
	});

	test('predictProbability returns values bounded between 0 and 1', () => {
		model.fitInternal(X_train, y_train);
		const probs = model.predictProbability(X_train);

		// numpy-ts arrays usually have a way to extract raw data or iterate
		const rawProbs = probs.data as Float64Array;

		for (let i = 0; i < rawProbs.length; i++) {
			expect(rawProbs[i]).toBeGreaterThanOrEqual(0);
			expect(rawProbs[i]).toBeLessThanOrEqual(1);
		}
	});

	test('loss strictly decreases over training iterations', () => {
		model.fitInternal(X_train, y_train);
		const history = model.getTrainingHistory();

		expect(history.length).toBe(1000);

		// Check that the final loss is lower than the initial loss
		const initialLoss = history[0]!.loss;
		const finalLoss = history[history.length - 1]!.loss;

		expect(finalLoss).toBeLessThan(initialLoss);
	});

	describe('decision function and additive terms', () => {
		const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));
		const unfitted =
			'Model has not been trained yet. Train with createTrainingClient().train(...) first.';

		const trainWorker = async (
			classLabels: string[],
			features: number[],
			targets: number[],
			featureCount: number,
			targetCount: number,
			options: Record<string, unknown>
		) =>
			(
				await createTrainingClient().train({
					algorithm: 'logistic-regression',
					classLabels,
					options: { solver: 'sgd', maxIter: 200, learningRate: 0.1, ...options },
					data: {
						sampleCount: features.length / featureCount,
						featureCount,
						targetCount,
						batches: (async function* () {
							yield {
								rowCount: features.length / featureCount,
								features: new Float64Array(features),
								targets: new Float64Array(targets)
							};
						})()
					}
				}).result
			).model;

		const expectTermsSumExactly = (m: LogisticRegression, X: number[][]) => {
			const scores = m.decisionFunction(X);
			const terms = m.additiveScoreTerms(X);
			const C = scores.shape[1]!;
			const T = X[0]!.length + 1;
			expect(terms.length).toBe(X.length * C * T);
			for (let i = 0; i < X.length; i++) {
				for (let c = 0; c < C; c++) {
					let sum = terms[(i * C + c) * T]!;
					for (let j = 1; j < T; j++) sum += terms[(i * C + c) * T + j]!;
					expect(sum).toBe(Number(scores.get([i, c])));
				}
			}
		};

		test('binary scores have shape [n, 1], ignore thresholds and match predictProba', () => {
			model.fitInternal(X_train, y_train);
			const rows = [
				[0, 0],
				[0.3, 0.9],
				[1, 1]
			];
			const scores = model.decisionFunction(rows);
			expect(scores.shape).toEqual([3, 1]);
			const proba = model.predictProba(rows);
			for (let i = 0; i < 3; i++) {
				expect(
					Math.abs(sigmoid(Number(scores.get([i, 0]))) - Number(proba.get([i, 1])))
				).toBeLessThan(1e-7);
			}
			const coef = model.coef_!.toArray() as number[];
			const intercept = Number((model.intercept_!.toArray() as number[])[0]);
			expect(
				Math.abs(Number(scores.get([2, 0])) - (intercept + coef[0]! + coef[1]!))
			).toBeLessThan(1e-12);
			const strict = new LogisticRegression({
				solver: 'sgd',
				learningRate: 0.1,
				nIterations: 1000,
				threshold: 0.99
			});
			strict.fitInternal(X_train, y_train);
			expect(strict.decisionFunction(rows).toArray()).toEqual(scores.toArray());
			expectTermsSumExactly(model, rows);
		});

		test('multiclass scores are [n, K], argmax equals predict and terms sum exactly', async () => {
			const trained = await trainWorker(
				['low', 'middle', 'high'],
				[-3, 1, -2, 0.5, -1, -1, 1, 1, 2, 2, 3, 0],
				[0, 0, 1, 1, 2, 2],
				2,
				1,
				{ maxIter: 300 }
			);
			const rows = [
				[-3, 1],
				[0, 0],
				[3, 0],
				[1, 1]
			];
			const scores = trained.decisionFunction(rows);
			expect(scores.shape).toEqual([4, 3]);
			const labels = trained.predict(rows);
			const proba = trained.predictProba(rows);
			for (let i = 0; i < rows.length; i++) {
				const row = [0, 1, 2].map((c) => Number(scores.get([i, c])));
				expect(labels[i]).toBe(trained.classes_[row.indexOf(Math.max(...row))]);
				row.forEach((z, c) =>
					expect(Math.abs(sigmoid(z) - Number(proba.get([i, c])))).toBeLessThan(1e-7)
				);
			}
			expectTermsSumExactly(trained, rows);
		});

		test('multi-label scores are [n, K] in classes_ order', async () => {
			const trained = await trainWorker(
				['left', 'right'],
				[-2, -1, 1, 2],
				[1, 0, 1, 1, 0, 1, 0, 0],
				1,
				2,
				{ multiLabel: true }
			);
			const rows = [[-2], [0], [2]];
			const scores = trained.decisionFunction(rows);
			expect(scores.shape).toEqual([3, 2]);
			const proba = trained.predictProba(rows);
			for (let i = 0; i < 3; i++) {
				for (let c = 0; c < 2; c++) {
					expect(
						Math.abs(sigmoid(Number(scores.get([i, c]))) - Number(proba.get([i, c])))
					).toBeLessThan(1e-7);
				}
			}
			expectTermsSumExactly(trained, rows);
		});

		test('wrong column counts throw the explicit message on every method', async () => {
			model.fitInternal(X_train, y_train);
			const multiclass = await trainWorker(
				['a', 'b', 'c'],
				[-3, -2, -1, 1, 2, 3],
				[0, 0, 1, 1, 2, 2],
				1,
				1,
				{}
			);
			for (const [m, p] of [
				[model, 2],
				[multiclass, 1]
			] as const) {
				for (const q of [p - 1, p + 1]) {
					const bad = [Array.from({ length: q }, () => 1)];
					const message = `X has ${q} features, but LogisticRegression is expecting ${p} features.`;
					expect(() => m.predict(bad)).toThrow(message);
					expect(() => m.predictProba(bad)).toThrow(message);
					expect(() => m.decisionFunction(bad)).toThrow(message);
					expect(() => m.additiveScoreTerms(bad)).toThrow(message);
				}
			}
		});

		test('unfitted models throw the existing error on every method', () => {
			const fresh = new LogisticRegression();
			expect(() => fresh.predict([[1, 2]])).toThrow(unfitted);
			expect(() => fresh.predictProba([[1, 2]])).toThrow(unfitted);
			expect(() => fresh.decisionFunction([[1, 2]])).toThrow(unfitted);
			expect(() => fresh.additiveScoreTerms([[1, 2]])).toThrow(unfitted);
		});
	});

	describe('multinomial multiClass', () => {
		const weights = [
			[1, -1],
			[-0.5, 2],
			[0.25, 0.25]
		];
		const biases = [0.1, -0.2, 0.3];
		const state = (multiClass: string, extra: Record<string, unknown> = {}) => ({
			params: { multiClass, ...extra },
			classes: ['a', 'b', 'c'],
			weights,
			biases
		});
		const rowsOf = (tensor: { shape: number[]; get(index: number[]): unknown }) =>
			Array.from({ length: tensor.shape[0]! }, (_, row) =>
				Array.from({ length: tensor.shape[1]! }, (_, column) =>
					Number(tensor.get([row, column]))
				)
			);

		test('validates the option and the multi-label exclusion', () => {
			expect(new LogisticRegression({ multiClass: 'multinomial' }).multiClass).toBe(
				'multinomial'
			);
			expect(() => new LogisticRegression({ multiClass: 'ovo' as never })).toThrow(
				"multiClass must be 'ovr' or 'multinomial'."
			);
			const exclusion =
				"multiClass 'multinomial' cannot be combined with multiLabel: multi-label targets use independent sigmoid outputs.";
			expect(
				() => new LogisticRegression({ multiClass: 'multinomial', multiLabel: true })
			).toThrow(exclusion);
			expect(() =>
				LogisticRegression.fromJSON(state('multinomial', { multiLabel: true }))
			).toThrow(exclusion);
			expect(() => LogisticRegression.fromJSON(state('ovo'))).toThrow(
				"multiClass must be 'ovr' or 'multinomial'."
			);
		});

		test('predictProba is the softmax of decisionFunction and predict is the logit argmax', () => {
			const model = LogisticRegression.fromJSON(state('multinomial'));
			const X = [
				[0.5, 1.5],
				[-2, 0.3],
				[3, -1]
			];
			const logits = rowsOf(model.decisionFunction(X));
			const probabilities = rowsOf(model.predictProba(X));
			logits.forEach((row, i) => {
				const exps = row.map((value) => Math.exp(value - Math.max(...row)));
				const total = exps.reduce((sum, value) => sum + value, 0);
				row.forEach((_, k) =>
					expect(Math.abs(probabilities[i]![k]! - exps[k]! / total)).toBeLessThan(1e-15)
				);
				expect(
					Math.abs(probabilities[i]!.reduce((sum, value) => sum + value, 0) - 1)
				).toBeLessThan(1e-12);
			});
			expect(model.predict(X)).toEqual(
				logits.map((row) => ['a', 'b', 'c'][row.indexOf(Math.max(...row))])
			);
		});

		test('resolves exact logit ties to the lowest class index', () => {
			const model = LogisticRegression.fromJSON({
				params: { multiClass: 'multinomial' },
				classes: ['a', 'b', 'c'],
				weights: [[0], [0], [0]],
				biases: [1, 1, 0]
			});
			expect(model.predict([[5]])).toEqual(['a']);
		});

		test('stays finite for extreme logits', () => {
			const model = LogisticRegression.fromJSON({
				params: { multiClass: 'multinomial' },
				classes: [0, 1, 2],
				weights: [[1e300], [-1e300], [0]],
				biases: [0, 0, 0]
			});
			for (const x of [1, -1, 0]) {
				const row = rowsOf(model.predictProba([[x]]))[0]!;
				for (const value of row) {
					expect(Number.isNaN(value)).toBe(false);
					expect(value).toBeGreaterThanOrEqual(0);
					expect(value).toBeLessThanOrEqual(1);
				}
				expect(Math.abs(row.reduce((sum, value) => sum + value, 0) - 1)).toBeLessThan(
					1e-12
				);
			}
		});

		test('ovr keeps raw sigmoids and two-class multinomial matches ovr', () => {
			const ovr = LogisticRegression.fromJSON(state('ovr'));
			const probabilities = rowsOf(ovr.predictProba([[0.5, 1.5]]))[0]!;
			const logits = rowsOf(ovr.decisionFunction([[0.5, 1.5]]))[0]!;
			logits.forEach((z, k) =>
				expect(probabilities[k]).toBeCloseTo(1 / (1 + Math.exp(-z)), 12)
			);

			const binary = (multiClass: string) =>
				LogisticRegression.fromJSON({
					params: { multiClass, threshold: 0.3 },
					classes: ['n', 'p'],
					weights: [0.7, -0.4],
					biases: [0.2]
				});
			const X = [
				[1, 2],
				[-1, 0.5],
				[0.2, 1]
			];
			expect(rowsOf(binary('multinomial').predictProba(X))).toEqual(
				rowsOf(binary('ovr').predictProba(X))
			);
			expect(binary('multinomial').predict(X)).toEqual(binary('ovr').predict(X));
		});

		test('round-trips through JSON and defaults missing multiClass to ovr', () => {
			const model = LogisticRegression.fromJSON(state('multinomial'));
			const restored = LogisticRegression.fromJSON(model.toJSON());
			const X = [[0.5, 1.5]];
			expect(restored.multiClass).toBe('multinomial');
			expect(rowsOf(restored.predictProba(X))).toEqual(rowsOf(model.predictProba(X)));
			expect(rowsOf(restored.decisionFunction(X))).toEqual(rowsOf(model.decisionFunction(X)));
			const legacy = state('ovr');
			delete (legacy.params as Record<string, unknown>).multiClass;
			expect(LogisticRegression.fromJSON(legacy).multiClass).toBe('ovr');
		});
	});
});
