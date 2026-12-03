import { describe, expect, test } from 'bun:test';
import { array } from 'numpy-ts/core';
import { categoricalTrainingData, loadIris } from '../../test/datasets';
import { ArrayDatasetProvider } from './DatasetProvider';
import { createTrainingClient } from './training-client';
import { diagnoseModel } from './model-diagnostics';
import {
	adjustedR2FeatureCount,
	createClassificationExtraction,
	createRegressionExtraction,
	extractRegressionStep,
	evaluateClassifier,
	evaluateRegressor,
	extractClassificationStep
} from './model-evaluation';
import type { Classifier } from '../types';
import { SVC } from '../models/support-vector-machines/support-vector-classifier';

describe('model evaluation', () => {
	test('evaluates every classifier family for binary and multiclass Iris', async () => {
		const iris = loadIris(),
			client = createTrainingClient();
		for (const count of [100, 150]) {
			const features = count === 100 ? iris.data.slice('0:100') : iris.data;
			const labels = iris.targetLabels.slice(0, count);
			const common = () => categoricalTrainingData(features, labels);
			const models: Array<[Classifier, string | undefined]> = [
				[
					(await client.train({ ...common(), algorithm: 'bernoulli-nb' }).result).model,
					'native'
				],
				[
					(await client.train({ ...common(), algorithm: 'gaussian-nb' }).result).model,
					'native'
				],
				[
					(await client.train({ ...common(), algorithm: 'multinomial-nb' }).result).model,
					'native'
				],
				[
					(
						await client.train({ ...common(), algorithm: 'decision-tree-classifier' })
							.result
					).model,
					'leaf-frequency'
				],
				[
					(
						await client.train({ ...common(), algorithm: 'k-neighbors-classifier' })
							.result
					).model,
					'neighbor-vote'
				],
				[
					(
						await client.train({
							...common(),
							algorithm: 'logistic-regression',
							options: { maxIter: 20 }
						}).result
					).model,
					'native'
				],
				[
					(
						await client.train({
							...common(),
							algorithm: 'mlp-classifier',
							options: { maxIter: 20 }
						}).result
					).model,
					'network-output'
				],
				[
					(
						await client.train({
							...common(),
							algorithm: 'support-vector-classifier',
							options: { probability: false }
						}).result
					).model,
					undefined
				],
				[
					(
						await client.train({
							...common(),
							algorithm: 'support-vector-classifier',
							options: { probability: true }
						}).result
					).model,
					'platt'
				]
			];
			for (const [model, source] of models) {
				try {
					const report = evaluateClassifier(
						model as Parameters<typeof evaluateClassifier>[0],
						features,
						labels,
						{ completeMetrics: true }
					);
					expect(report.task).toBe(count === 100 ? 'binary' : 'multiclass');
					expect(typeof report.accuracy).toBe('number');
					expect(typeof report.precision).toBe('number');
					expect(typeof report.recall).toBe('number');
					expect(typeof report.f1).toBe('number');
					expect(typeof report.matthewsCorrelation).toBe('number');
					expect(report.probabilitySource).toBe(source);
					for (const metric of [report.logLoss, report.brierScore]) {
						expect(metric.available).toBe(source !== undefined);
						if (metric.available) expect(typeof metric.value).toBe('number');
					}
					const ranked = source !== undefined || count === 100;
					for (const metric of [report.rocAuc, report.averagePrecision]) {
						expect(metric.available).toBe(ranked);
						if (metric.available) expect(typeof metric.value).toBe('number');
					}
					if (count === 150 && model instanceof SVC)
						expect(() =>
							model.binaryDecisionScores([[1, 2, 3, 4]], labels[0]!)
						).toThrow();
					expect(report.rankingScoreSource).toBe(
						count === 100 && model.constructor.name === 'SVC'
							? 'decision-function'
							: source
								? 'probability'
								: undefined
					);
					if (report.task === 'binary') {
						for (const rate of [
							report.truePositiveRate,
							report.trueNegativeRate,
							report.falsePositiveRate,
							report.falseNegativeRate
						])
							expect(typeof rate).toBe('number');
					} else if (report.task === 'multiclass') {
						for (const rate of [
							report.truePositiveRate,
							report.trueNegativeRate,
							report.falsePositiveRate,
							report.falseNegativeRate
						])
							expect(rate).toBeInstanceOf(Float32Array);
					}
				} finally {
					if ('dispose' in model && typeof model.dispose === 'function') model.dispose();
				}
			}
		}
	}, 120000);

	test('preserves dataset label order for diagnostics and orients SVC margins', async () => {
		const client = createTrainingClient(),
			labels = ['z', 'a'];
		const provider = (values: number[], targets: number[]) =>
			new ArrayDatasetProvider(
				targets.length,
				1,
				1,
				new Float64Array(values),
				new Float64Array(targets)
			);
		const first = (
			await client.train({
				algorithm: 'support-vector-classifier',
				classLabels: labels,
				options: { kernel: 'linear' },
				data: provider([-2, -1, 1, 2], [0, 0, 1, 1])
			}).result
		).model;
		const second = (
			await client.train({
				algorithm: 'support-vector-classifier',
				classLabels: labels,
				options: { kernel: 'linear' },
				data: provider([1, 2, -2, -1], [1, 1, 0, 0])
			}).result
		).model;
		try {
			expect(() => first.binaryDecisionScores([[0]], 'missing')).toThrow();
			const features = [[-2], [1], [2], [-1], [-1], [1]],
				truth = ['z', 'z', 'a', 'a', 'a', 'a'];
			const a = evaluateClassifier(first, features, truth, {
				positiveLabel: 'a',
				completeMetrics: true
			});
			const b = evaluateClassifier(second, features, truth, {
				positiveLabel: 'a',
				completeMetrics: true
			});
			expect(a.rocAuc.available && b.rocAuc.available && a.rocAuc.value).toBeCloseTo(
				b.rocAuc.available ? b.rocAuc.value : NaN,
				12
			);
			expect(a.logLoss).toEqual({ available: false, reason: 'probabilities-unavailable' });
			const d = await diagnoseModel(
				first,
				provider([-2, 1, 2, -1, -1, 1], [0, 0, 1, 1, 1, 1]),
				{ classLabels: labels }
			);
			expect(a.accuracy).toBe(d.accuracy);
			if (a.task === 'multi-label') throw new Error('Expected single-label report');
			for (let row = 0; row < labels.length; row++)
				for (let column = 0; column < labels.length; column++)
					expect(
						a.confusionMatrix[
							a.labels.indexOf(labels[row]!) * 2 + a.labels.indexOf(labels[column]!)
						]
					).toBe(d.confusionMatrix[row * 2 + column]);
		} finally {
			first.dispose();
			second.dispose();
		}
	});

	test('evaluates a regressor and checks adjusted R² eligibility', async () => {
		const data = new ArrayDatasetProvider(
			4,
			1,
			1,
			new Float64Array([0, 1, 2, 3]),
			new Float64Array([1, 3, 5, 7])
		);
		const model = (
			await createTrainingClient().train({
				algorithm: 'linear-regression',
				options: { solver: 'ols' },
				data
			}).result
		).model;
		const report = evaluateRegressor(model, [[4], [5], [6], [7]], [9, 10, 14, 15]);
		expect(report.adjustedR2.available).toBe(true);
		if (report.adjustedR2.available)
			expect(report.adjustedR2.value).toBeCloseTo(1 - ((1 - report.r2) * 3) / 2, 12);
		expect(() => evaluateClassifier(model as never, [[0]], [0])).toThrow();
		model.predict = () => array([NaN]);
		expect(() => evaluateRegressor(model, [[0]], [0])).toThrow(
			expect.objectContaining({ code: 'numerical-failure' })
		);
	});

	test('rejects non-finite classifier probabilities', async () => {
		const data = new ArrayDatasetProvider(
			4,
			1,
			1,
			new Float64Array([0, 1, 2, 3]),
			new Float64Array([0, 0, 1, 1])
		);
		const model = (
			await createTrainingClient().train({
				algorithm: 'decision-tree-classifier',
				classLabels: ['A', 'B'],
				data
			}).result
		).model;
		model.predictProba = () =>
			array([
				[NaN, 1],
				[1, 0]
			]);
		expect(() => evaluateClassifier(model, [[0], [1]], ['A', 'A'])).toThrow(
			expect.objectContaining({ code: 'numerical-failure' })
		);
	});

	test('normalizes multiclass logistic probabilities and evaluates multi-label output', async () => {
		const iris = loadIris(),
			packed = categoricalTrainingData(iris.data, iris.targetLabels);
		const model = (
			await createTrainingClient().train({
				algorithm: 'logistic-regression',
				classLabels: packed.classLabels,
				data: packed.data,
				options: { maxIter: 20 }
			}).result
		).model;
		const features = Float64Array.from({ length: iris.data.size }, (_, i) =>
			Number(iris.data.iget(i))
		);
		const state = createClassificationExtraction(model, {
			values: features,
			rows: 150,
			columns: 4
		});
		extractClassificationStep(state, 0);
		for (let row = 0; row < 150; row++)
			expect(
				state.probabilities!.slice(row * 3, row * 3 + 3).reduce((a, b) => a + b, 0)
			).toBeCloseTo(1, 12);
		const multi = (
			await createTrainingClient().train({
				algorithm: 'logistic-regression',
				classLabels: ['left', 'right'],
				options: { multiLabel: true, maxIter: 5 },
				data: new ArrayDatasetProvider(
					4,
					1,
					2,
					new Float64Array([-2, -1, 1, 2]),
					new Float64Array([1, 0, 1, 1, 0, 1, 0, 0])
				)
			}).result
		).model;
		const report = evaluateClassifier(
			multi,
			[[-2], [-1], [1], [2]],
			new Uint8Array([1, 0, 1, 1, 0, 1, 0, 0]),
			{ completeMetrics: true }
		);
		expect(report.task).toBe('multi-label');
		if (report.task === 'multi-label') {
			expect(report.labelAccuracy).toBeGreaterThanOrEqual(0);
			expect(report.accuracy).toBeGreaterThanOrEqual(0);
		}
	});

	test('evaluates matching PCA pipelines and rejects the other family', async () => {
		const data = (targets: number[]) =>
			new ArrayDatasetProvider(
				4,
				2,
				1,
				new Float64Array([-2, -2, -1, -1, 1, 1, 2, 2]),
				new Float64Array(targets)
			);
		const classifier = (
			await createTrainingClient().train({
				algorithm: 'pca-pipeline',
				pcaOptions: { nComponents: 1 },
				estimator: { algorithm: 'decision-tree-classifier', classLabels: ['A', 'B'] },
				data: data([0, 0, 1, 1])
			}).result
		).model;
		const regressor = (
			await createTrainingClient().train({
				algorithm: 'pca-pipeline',
				pcaOptions: { nComponents: 1 },
				estimator: { algorithm: 'linear-regression', options: { solver: 'ols' } },
				data: data([-3, -1, 3, 5])
			}).result
		).model;
		expect(
			evaluateClassifier(
				classifier,
				[
					[-2, -2],
					[2, 2]
				],
				['A', 'B']
			).accuracy
		).toBe(1);
		const report = evaluateRegressor(
			regressor,
			[
				[-3, -3],
				[-1, -1],
				[1, 1],
				[3, 3]
			],
			[-5, -1, 3, 7]
		);
		expect(report.adjustedR2.available).toBe(true);
		if (report.adjustedR2.available)
			expect(report.adjustedR2.value).toBeCloseTo(1 - ((1 - report.r2) * 3) / 2, 12);
		expect(() => evaluateRegressor(classifier, [[0, 0]], [0])).toThrow();
		expect(() => evaluateClassifier(regressor, [[0, 0]], ['A'])).toThrow();
	});

	test('accounts for polynomial intercept and bias columns', async () => {
		const data = () =>
			new ArrayDatasetProvider(
				5,
				1,
				1,
				new Float64Array([0, 1, 2, 3, 4]),
				new Float64Array([1, 2, 5, 10, 17])
			);
		for (const options of [
			{ degree: 2, solver: 'ols' as const, includeBias: false, fitIntercept: true },
			{ degree: 2, solver: 'ols' as const, includeBias: true },
			{ degree: 2, solver: 'ols' as const, includeBias: true, fitIntercept: true }
		]) {
			const model = (
				await createTrainingClient().train({
					algorithm: 'polynomial-regression',
					options,
					data: data()
				}).result
			).model;
			const report = evaluateRegressor(model, [[0], [1], [2], [3], [4]], [1, 2, 5, 10, 18]);
			expect(report.adjustedR2.available).toBe(true);
			if (report.adjustedR2.available)
				expect(report.adjustedR2.value).toBeCloseTo(1 - ((1 - report.r2) * 4) / 2, 12);
		}
		const noIntercept = (
			await createTrainingClient().train({
				algorithm: 'linear-regression',
				options: { solver: 'ols', fitIntercept: false },
				data: data()
			}).result
		).model;
		expect(evaluateRegressor(noIntercept, [[1], [2]], [2, 5]).adjustedR2).toEqual({
			available: false,
			reason: 'not-applicable'
		});
		for (const options of [
			{ solver: 'ols' as const, penalty: 'l2' as const },
			{ solver: 'sgd' as const, maxIter: 2 }
		]) {
			const model = (
				await createTrainingClient().train({
					algorithm: 'linear-regression',
					options,
					data: data()
				}).result
			).model;
			expect(evaluateRegressor(model, [[1], [2]], [2, 5]).adjustedR2).toEqual({
				available: false,
				reason: 'not-applicable'
			});
		}
		const tree = (
			await createTrainingClient().train({
				algorithm: 'decision-tree-regressor',
				data: data()
			}).result
		).model;
		expect(evaluateRegressor(tree, [[1], [2]], [2, 5]).adjustedR2).toEqual({
			available: false,
			reason: 'not-applicable'
		});
	});

	test('evaluates one-class tree truths and chunked predictions', async () => {
		const data = new ArrayDatasetProvider(
			2,
			1,
			1,
			new Float64Array([0, 1]),
			new Float64Array([0, 0])
		);
		const model = (
			await createTrainingClient().train({
				algorithm: 'decision-tree-classifier',
				classLabels: ['only'],
				data
			}).result
		).model;
		const known = evaluateClassifier(model, [[2], [3]], ['only', 'only'], {
			completeMetrics: true
		});
		if (known.task !== 'binary') throw new Error('Expected binary report');
		expect(known.positiveLabel).toBe('only');
		expect(known.averagePrecision).toEqual({ available: true, value: 1 });
		const unseen = evaluateClassifier(model, [[2], [3]], ['only', 'new'], {
			completeMetrics: true
		});
		expect(unseen.logLoss).toEqual({ available: false, reason: 'unseen-validation-labels' });
		const values = new Float64Array(4097),
			truth = Array.from({ length: 4097 }, () => 'only');
		expect(
			evaluateClassifier(
				model,
				{ shape: [4097, 1], ndim: 2, size: 4097, iget: (i) => values[i]! },
				truth
			).accuracy
		).toBe(1);
	});
});

describe('fitted predictor counts for adjusted R-squared', () => {
	const rows = 12;
	const features = Float64Array.from(
		{ length: rows * 3 },
		(_, index) => ((index * 7) % 11) + (index % 3)
	);
	const targets = Float64Array.from({ length: rows }, (_, row) => row * 0.5 + (row % 3));
	const data = () => ({
		sampleCount: rows,
		featureCount: 3,
		targetCount: 1,
		batches: (async function* () {
			yield {
				rowCount: rows,
				features: Float64Array.from(features),
				targets: Float64Array.from(targets)
			};
		})()
	});
	const countFor = (model: unknown, width: number) => {
		const state = createRegressionExtraction(
			model as never,
			{ values: Float64Array.from(features), rows, columns: 3 },
			1
		);
		for (let offset = 0; offset < rows;) offset = extractRegressionStep(state, offset);
		void width;
		return adjustedR2FeatureCount(state);
	};

	test('counts every column delivered to unpenalised linear OLS, after PCA the retained components', async () => {
		const client = createTrainingClient();
		const linear = (
			await client.train({
				algorithm: 'linear-regression',
				options: { solver: 'ols', penalty: 'none' },
				data: data()
			}).result
		).model;
		expect(countFor(linear, 3)).toBe(3);
		const pipeline = (
			await client.train({
				algorithm: 'pca-pipeline',
				pcaOptions: { nComponents: 2 },
				estimator: {
					algorithm: 'linear-regression',
					options: { solver: 'ols', penalty: 'none' }
				},
				data: data()
			}).result
		).model;
		expect(countFor(pipeline, 2)).toBe(2);
	});

	test('subtracts the polynomial bias from the expanded width and rejects ineligible solvers', async () => {
		const client = createTrainingClient();
		for (const includeBias of [true, false]) {
			const polynomial = (
				await client.train({
					algorithm: 'polynomial-regression',
					options: { degree: 2, solver: 'ols', penalty: 'none', includeBias },
					data: data()
				}).result
			).model;
			expect(countFor(polynomial, 3)).toBe(polynomial.nOutputFeatures_ - Number(includeBias));
		}
		for (const options of [
			{ solver: 'sgd', penalty: 'none' },
			{ solver: 'ols', penalty: 'l2' }
		] as const) {
			const model = (
				await client.train({
					algorithm: 'linear-regression',
					options: { ...options, maxIter: 3 },
					data: data()
				}).result
			).model;
			expect(countFor(model, 3)).toBeUndefined();
		}
	});

	test('multinomial log loss equals log loss computed from predictProba', async () => {
		const iris = loadIris();
		const packed = categoricalTrainingData(iris.data, iris.targetLabels);
		const model = (
			await createTrainingClient().train({
				...packed,
				algorithm: 'logistic-regression',
				options: {
					multiClass: 'multinomial',
					solver: 'lbfgs',
					penalty: 'l2',
					C: 10,
					maxIter: 200
				}
			}).result
		).model;
		const report = evaluateClassifier(model, iris.data, iris.targetLabels, {
			completeMetrics: true
		});
		if (report.task !== 'multiclass' || !report.logLoss.available)
			throw new Error('Expected a multiclass report with log loss.');
		const probabilities = model.predictProba(iris.data);
		const classes = model.classes_;
		let total = 0;
		for (let row = 0; row < iris.targetLabels.length; row++)
			total -= Math.log(
				Number(probabilities.get([row, classes.indexOf(iris.targetLabels[row]!)]))
			);
		expect(Math.abs(report.logLoss.value - total / iris.targetLabels.length)).toBeLessThan(
			1e-12
		);
	}, 60_000);
});
