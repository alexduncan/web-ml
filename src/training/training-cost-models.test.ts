import { describe, expect, test } from 'bun:test';
import {
	TRAINING_COST_MODELS,
	fitsPerEstimatorFit,
	lookupCostModel,
	subModelsPerFit,
	type CostShape,
	type TrainingCostModel
} from './training-cost-models';

const shape: CostShape = { rows: 100, width: 4, targetCount: 1, classCount: 3 };
const lookup = lookupCostModel;
const fit = (
	algorithm: keyof typeof TRAINING_COST_MODELS,
	options = {},
	over: Partial<CostShape> = {}
) => lookup(algorithm).fitWork({ ...shape, ...over }, options, lookup);
const predict = (
	algorithm: keyof typeof TRAINING_COST_MODELS,
	options = {},
	over: Partial<CostShape> = {}
) => lookup(algorithm).predictWorkPerRow({ ...shape, ...over }, options, lookup);

describe('work-cost table', () => {
	test('has an entry and a family for every algorithm', () => {
		const families: Record<string, string> = {
			'linear-regression': 'linear',
			'logistic-regression': 'linear',
			'polynomial-regression': 'linear',
			'mlp-regressor': 'neural-networks',
			'mlp-classifier': 'neural-networks',
			'k-means': 'clustering',
			pca: 'dimensionality-reduction',
			'pca-pipeline': 'dimensionality-reduction',
			'decision-tree-classifier': 'trees',
			'decision-tree-regressor': 'trees',
			'k-neighbors-classifier': 'distance-based',
			'k-neighbors-regressor': 'distance-based',
			'gaussian-nb': 'bayesian',
			'multinomial-nb': 'bayesian',
			'bernoulli-nb': 'bayesian',
			'support-vector-classifier': 'support-vector-machines',
			'support-vector-regressor': 'support-vector-machines'
		};
		expect(Object.keys(TRAINING_COST_MODELS).sort()).toEqual(Object.keys(families).sort());
		for (const [algorithm, family] of Object.entries(families))
			expect(lookup(algorithm).family).toBe(family);
		expect(() => lookup('unknown')).toThrow('No training cost model');
	});

	test('pins the engine iteration defaults and the cluster default', () => {
		// linear 1000: iterative n·p·I with n = 100, p = 4.
		expect(fit('linear-regression', { solver: 'sgd' })).toBe(100 * 4 * 1000);
		// logistic 1000: binary M = 1.
		expect(fit('logistic-regression', {}, { classCount: 2 })).toBe(100 * 4 * 1000);
		// MLP 200: P = 4·100 + 100 + 100·1 + 1 = 601 for a regressor.
		expect(fit('mlp-regressor')).toBe(100 * 601 * 200);
		// k-means 300 iterations and 8 clusters.
		expect(fit('k-means')).toBe(100 * 4 * 8 * 300);
	});

	test('linear and polynomial regression', () => {
		expect(fit('linear-regression')).toBe(100 * 16 + 64); // OLS n·p² + p³ = 1664
		expect(fit('linear-regression', { solver: 'adam', maxIter: 10 })).toBe(100 * 4 * 10);
		expect(fit('linear-regression', { solver: 'sgd', maxIterations: 20 })).toBe(100 * 4 * 20);
		expect(predict('linear-regression')).toBe(4);
		// p' = C(4 + 2, 2) − 1 = 14 for degree 2 without bias, 15 with it.
		expect(fit('polynomial-regression')).toBe(100 * 14 * 14 + 14 ** 3);
		expect(predict('polynomial-regression')).toBe(14);
		expect(predict('polynomial-regression', { includeBias: true })).toBe(15);
		// Interaction only, degree 2 over 4 features: C(4,1) + C(4,2) = 10.
		expect(predict('polynomial-regression', { interactionOnly: true })).toBe(10);
	});

	test('logistic regression sub-models and solvers', () => {
		const model = lookup('logistic-regression');
		expect(subModelsPerFit(model, {}, { ...shape, classCount: 2 })).toBe(1);
		expect(subModelsPerFit(model, {}, shape)).toBe(3);
		expect(subModelsPerFit(model, { multiLabel: true }, { ...shape, targetCount: 4 })).toBe(4);
		expect(fit('logistic-regression', {}, { classCount: 2 })).toBe(400000);
		expect(fit('logistic-regression')).toBe(100 * 4 * 3 * 1000); // OvR M = K = 3
		expect(fit('logistic-regression', { multiClass: 'multinomial', nIterations: 100 })).toBe(
			100 * 4 * 3 * 100
		);
		// L-BFGS spends up to 20 objective evaluations per iteration.
		expect(fit('logistic-regression', { solver: 'lbfgs', maxIter: 10 })).toBe(
			100 * 4 * 3 * 10 * 20
		);
		// Multinomial coordinate descent: n·K²·p per sweep.
		expect(
			fit('logistic-regression', {
				solver: 'coordinate_descent',
				multiClass: 'multinomial',
				maxIter: 5
			})
		).toBe(100 * 9 * 4 * 5);
		expect(fit('logistic-regression', { solver: 'coordinate_descent', maxIter: 5 })).toBe(
			100 * 4 * 3 * 5
		);
		expect(predict('logistic-regression')).toBe(4 * 3);
		expect(predict('logistic-regression', {}, { classCount: 2 })).toBe(4);
	});

	test('MLPs count parameters of the default hidden layer', () => {
		// Classifier with K = 3: 4·100 + 100 + 100·3 + 3 = 803; binary uses one output: 601.
		expect(fit('mlp-classifier')).toBe(100 * 803 * 200);
		expect(predict('mlp-classifier')).toBe(803);
		expect(fit('mlp-classifier', {}, { classCount: 2 })).toBe(100 * 601 * 200);
		expect(predict('mlp-regressor')).toBe(601);
		// Two hidden layers: 4·5 + 5 + 5·2 + 2 + 2·1 + 1 = 40; early stopping keeps maxIter as the bound.
		expect(
			fit('mlp-regressor', { hiddenLayerSizes: [5, 2], maxIter: 7, earlyStopping: true })
		).toBe(100 * 40 * 7);
		expect(predict('mlp-regressor', { hiddenLayerSizes: 8 })).toBe(4 * 8 + 8 + 8 + 1);
	});

	test('support vector machines, neighbours and Bayes', () => {
		expect(fit('support-vector-classifier')).toBe(100 * 100 * 4);
		expect(predict('support-vector-regressor')).toBe(100 * 4);
		expect(fit('k-neighbors-classifier')).toBe(400);
		expect(fit('k-neighbors-regressor', { algorithm: 'kd_tree' })).toBe(400 * 7); // ceil(log2 101) = 7
		expect(predict('k-neighbors-classifier')).toBe(400);
		for (const algorithm of ['gaussian-nb', 'multinomial-nb', 'bernoulli-nb'] as const) {
			expect(fit(algorithm)).toBe(100 * 4 * 3);
			expect(predict(algorithm)).toBe(12);
		}
	});

	test('decision trees: depth, leaf budget, pruning and categorical splits', () => {
		expect(fit('decision-tree-classifier')).toBe(100 * 4 * 7 * 7); // D = ceil(log2 101) = 7
		expect(predict('decision-tree-classifier')).toBe(7);
		expect(fit('decision-tree-regressor', { maxDepth: 3 })).toBe(100 * 4 * 7 * 3);
		// A leaf budget caps the depth at maxLeafNodes − 1 = 3 and the node count at 2·4 − 1 = 7.
		expect(fit('decision-tree-classifier', { maxLeafNodes: 4 })).toBe(100 * 4 * 7 * 3);
		expect(predict('decision-tree-classifier', { maxLeafNodes: 4 })).toBe(3);
		expect(fit('decision-tree-classifier', { maxLeafNodes: 4, ccpAlpha: 0.1 })).toBe(8400 + 7);
		// Two categorical features: 199 nodes (min(2·100 − 1, 2^8 − 1)) × 2 × 256 levels × log2 256.
		expect(fit('decision-tree-classifier', { categoricalFeatures: [0, 1] })).toBe(
			19600 + 199 * 2 * 256 * 8
		);
		expect(
			fit('decision-tree-classifier', { categoricalFeatures: { sourceColumns: ['a'] } })
		).toBe(19600 + 199 * 1 * 256 * 8);
	});

	test('k-means, PCA and the pipeline', () => {
		expect(fit('k-means', { nClusters: 3, maxIterations: 10 })).toBe(100 * 4 * 3 * 10);
		expect(predict('k-means')).toBe(4 * 8);
		expect(fit('pca')).toBe(100 * 16 + 64);
		expect(predict('pca')).toBe(4 * 4); // c = min(100, 4)
		expect(predict('pca', { nComponents: 2 })).toBe(8);
		const options = {
			pcaOptions: { nComponents: 2 },
			estimatorAlgorithm: 'linear-regression'
		};
		// PCA 1664, then OLS at width 2: 100·4 + 8 = 408.
		expect(fit('pca-pipeline', options)).toBe(1664 + 408);
		expect(predict('pca-pipeline', options)).toBe(8 + 2);
		expect(fit('pca-pipeline', { estimatorAlgorithm: 'linear-regression' })).toBe(1664 + 1664);
	});

	test('meta-estimators compose base entries through lookup', () => {
		const composite: TrainingCostModel = {
			family: 'linear',
			fitWork: (_shape, _options, look) =>
				look('linear-regression').fitWork({ ...shape, rows: 30 }, {}, look) +
				look('linear-regression').fitWork({ ...shape, rows: 70 }, {}, look),
			predictWorkPerRow: (innerShape, _options, look) =>
				2 * look('linear-regression').predictWorkPerRow(innerShape, {}, look),
			fitsPerEstimatorFit: () => 3,
			subModelsPerFit: () => 2
		};
		const withComposite = (algorithm: string) =>
			algorithm === 'composite' ? composite : lookupCostModel(algorithm);
		expect(composite.fitWork(shape, {}, withComposite)).toBe(30 * 16 + 64 + (70 * 16 + 64));
		expect(composite.predictWorkPerRow(shape, {}, withComposite)).toBe(8);
		expect(fitsPerEstimatorFit(composite, {})).toBe(3);
		expect(subModelsPerFit(composite, {}, shape)).toBe(2);
		for (const algorithm of Object.keys(TRAINING_COST_MODELS)) {
			expect(fitsPerEstimatorFit(lookupCostModel(algorithm), {})).toBe(1);
			if (algorithm !== 'logistic-regression')
				expect(subModelsPerFit(lookupCostModel(algorithm), {}, shape)).toBe(1);
		}
	});

	test('work is finite, non-negative and non-decreasing in rows, width and iterations', () => {
		const optionsFor: Record<string, Record<string, unknown>> = {
			'linear-regression': { solver: 'sgd' },
			'pca-pipeline': {
				estimatorAlgorithm: 'linear-regression',
				pcaOptions: { nComponents: 2 }
			}
		};
		for (const algorithm of Object.keys(
			TRAINING_COST_MODELS
		) as (keyof typeof TRAINING_COST_MODELS)[]) {
			const options = optionsFor[algorithm] ?? {};
			let previous = 0;
			for (const rows of [10, 100, 1000]) {
				const value = fit(algorithm, options, { rows });
				expect(Number.isFinite(value)).toBe(true);
				expect(value).toBeGreaterThanOrEqual(previous);
				previous = value;
			}
			previous = 0;
			for (const width of [2, 4, 40]) {
				const value = fit(algorithm, options, { width });
				expect(Number.isFinite(value)).toBe(true);
				expect(value).toBeGreaterThanOrEqual(previous);
				previous = value;
			}
		}
		for (const [algorithm, key] of [
			['linear-regression', 'maxIter'],
			['logistic-regression', 'maxIter'],
			['mlp-classifier', 'maxIter'],
			['k-means', 'maxIterations']
		] as const) {
			let previous = 0;
			for (const iterations of [1, 10, 500]) {
				const value = fit(algorithm, { solver: 'sgd', [key]: iterations });
				expect(value).toBeGreaterThanOrEqual(previous);
				previous = value;
			}
		}
	});
});
