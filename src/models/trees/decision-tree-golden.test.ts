import { expect, test } from 'bun:test';
import { createTrainingClient } from '../../training';
import { DecisionTreeClassifier } from './decision-tree-classifier';
import { DecisionTreeRegressor } from './decision-tree-regressor';
import {
	CLASSIFIER_GINI_ROOT,
	CLASSIFIER_ENTROPY_ROOT,
	REGRESSOR_MEAN_ROOT,
	REGRESSOR_MEDIAN_ROOT
} from '../../../test/decision-tree-golden-fixtures';
import { resolveTreeMinimums } from './tree-minimums';

test('validates constructor domains and resolves fit-local minimums', () => {
	for (const Tree of [DecisionTreeClassifier, DecisionTreeRegressor]) {
		for (const options of [
			{ minSamplesSplit: 2 },
			{ minSamplesSplit: 0.5 },
			{ minSamplesSplit: 1e-9 },
			{ minSamplesLeaf: 1 },
			{ minSamplesLeaf: 0.25 },
			{ ccpAlpha: 0 },
			{ ccpAlpha: 0.01 },
			{ maxLeafNodes: 2 },
			{ maxLeafNodes: null }
		])
			expect(() => new Tree(options)).not.toThrow();
		for (const options of [
			{ minSamplesSplit: 1 },
			{ minSamplesSplit: 0 },
			{ minSamplesSplit: 1.5 },
			{ minSamplesSplit: -0.5 },
			{ minSamplesSplit: NaN },
			{ minSamplesLeaf: 0 },
			{ minSamplesLeaf: 1.5 },
			{ minSamplesLeaf: Infinity },
			{ ccpAlpha: -1 },
			{ ccpAlpha: NaN },
			{ ccpAlpha: Infinity },
			{ maxLeafNodes: 1 },
			{ maxLeafNodes: 2.5 }
		])
			expect(() => new Tree(options)).toThrow();
	}
	for (const classWeight of ['balanced', { a: 2 }, null] as const)
		expect(() => new DecisionTreeClassifier({ classWeight })).not.toThrow();
	for (const classWeight of [[], new Map(), { a: 0 }, { a: -1 }, { a: NaN }, { a: Infinity }])
		expect(() => new DecisionTreeClassifier({ classWeight: classWeight as never })).toThrow();
	expect(resolveTreeMinimums({ minSamplesLeaf: 0.1 }, 30).minSamplesLeaf).toBe(3);
	expect(resolveTreeMinimums({ minSamplesLeaf: 0.07 }, 100).minSamplesLeaf).toBe(8);
	expect(resolveTreeMinimums({ minSamplesSplit: 0.01 }, 50).minSamplesSplit).toBe(2);
	expect(resolveTreeMinimums({ minSamplesLeaf: 0.5 }, 3).minSamplesLeaf).toBe(2);
	expect(resolveTreeMinimums({ minSamplesSplit: 3, minSamplesLeaf: 2 }, 10)).toEqual({
		minSamplesSplit: 3,
		minSamplesLeaf: 2
	});
});

test('rejects invalid tree request options before reading data', async () => {
	for (const algorithm of ['decision-tree-classifier', 'decision-tree-regressor'] as const) {
		for (const options of [
			{ minSamplesSplit: 1 },
			{ minSamplesSplit: 0 },
			{ minSamplesSplit: 1.5 },
			{ minSamplesSplit: -0.5 },
			{ minSamplesSplit: NaN },
			{ minSamplesLeaf: 0 },
			{ minSamplesLeaf: 1.5 },
			{ minSamplesLeaf: Infinity },
			{ ccpAlpha: -1 },
			{ ccpAlpha: NaN },
			{ ccpAlpha: Infinity },
			{ maxLeafNodes: 1 },
			{ maxLeafNodes: 2.5 }
		]) {
			let reads = 0;
			const data = {
				sampleCount: 2,
				featureCount: 1,
				targetCount: 1,
				get batches() {
					reads++;
					return (async function* () {})();
				}
			};
			const result = createTrainingClient().train({
				algorithm,
				options,
				classLabels: ['a', 'b'],
				data
			} as never).result;
			await expect(result).rejects.toMatchObject({ code: 'invalid-request' });
			expect(reads).toBe(0);
		}
	}
	for (const classWeight of [
		[],
		new Map(),
		{ a: 0 },
		{ a: -1 },
		{ a: NaN },
		{ a: Infinity },
		{ missing: 2 }
	]) {
		let reads = 0;
		const data = {
			sampleCount: 2,
			featureCount: 1,
			targetCount: 1,
			get batches() {
				reads++;
				return (async function* () {})();
			}
		};
		await expect(
			createTrainingClient().train({
				algorithm: 'decision-tree-classifier',
				classLabels: ['a', 'b'],
				options: { classWeight },
				data
			} as never).result
		).rejects.toMatchObject({ code: 'invalid-request' });
		expect(reads).toBe(0);
	}
	for (const [algorithm, classLabels] of [
		['decision-tree-regressor', undefined],
		['decision-tree-classifier', [1, '1']]
	] as const) {
		let reads = 0;
		const data = {
			sampleCount: 2,
			featureCount: 1,
			targetCount: 1,
			get batches() {
				reads++;
				return (async function* () {})();
			}
		};
		const classWeight = algorithm === 'decision-tree-regressor' ? { a: 2 } : { '1': 2 };
		await expect(
			createTrainingClient().train({
				algorithm,
				classLabels,
				options: { classWeight },
				data
			} as never).result
		).rejects.toMatchObject({ code: 'invalid-request' });
		expect(reads).toBe(0);
	}
});

test('accepts the supported tree request option domains', async () => {
	const valid = [
		{ minSamplesSplit: 2 },
		{ minSamplesSplit: 0.5 },
		{ minSamplesSplit: 1e-9 },
		{ minSamplesLeaf: 1 },
		{ minSamplesLeaf: 0.25 },
		{ ccpAlpha: 0 },
		{ ccpAlpha: 0.01 },
		{ maxLeafNodes: 2 },
		{ maxLeafNodes: null }
	];
	for (const options of valid) {
		for (const algorithm of ['decision-tree-classifier', 'decision-tree-regressor'] as const) {
			const data = {
				sampleCount: 2,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {
					yield {
						rowCount: 2,
						features: new Float64Array([0, 1]),
						targets: new Float64Array([0, 1])
					};
				})()
			};
			const result = await createTrainingClient().train({
				algorithm,
				options,
				classLabels: ['a', 'b'],
				data
			} as never).result;
			expect(result.model).toBeDefined();
		}
	}
	for (const classWeight of ['balanced', { a: 2 }, null] as const) {
		const data = {
			sampleCount: 2,
			featureCount: 1,
			targetCount: 1,
			batches: (async function* () {
				yield {
					rowCount: 2,
					features: new Float64Array([0, 1]),
					targets: new Float64Array([0, 1])
				};
			})()
		};
		const result = await createTrainingClient().train({
			algorithm: 'decision-tree-classifier',
			options: { classWeight },
			classLabels: ['a', 'b'],
			data
		}).result;
		expect(result.model).toBeDefined();
	}
});

test('preserves pre-change tree nodes for every criterion and fit path', async () => {
	// The fixed fixture has near-separable classes and non-negative regression targets.
	const X = [
		[4, 0],
		[0, 1],
		[5, 1],
		[2, 0],
		[3, 1],
		[1, 0]
	];
	const yc = [2, 0, 2, 1, 1, 0];
	const yr = [4, 1, 5, 2, 3, 1];
	// A fixed seed makes the row order reproducible without assuming input order.
	let randomState = 17;
	const order = X.map((_, index) => index);
	for (let i = order.length - 1; i > 0; i--) {
		randomState = (Math.imul(randomState, 1664525) + 1013904223) >>> 0;
		const j = randomState % (i + 1);
		[order[i], order[j]] = [order[j]!, order[i]!];
	}
	const rows = order.map((i) => X[i]!);
	const cls = order.map((i) => yc[i]!);
	const reg = order.map((i) => yr[i]!);
	const data = (targets: number[]) => ({
		sampleCount: X.length,
		featureCount: 2,
		targetCount: 1,
		batches: (async function* () {
			yield {
				rowCount: X.length,
				features: Float64Array.from(rows.flat()),
				targets: Float64Array.from(targets)
			};
		})()
	});
	interface GoldenNode {
		isLeaf: boolean;
		samples?: number;
		classCounts?: number[];
		impurity?: number;
		featureIndex?: number;
		threshold?: number;
		prediction?: number;
		probabilities?: number[];
		left?: GoldenNode;
		right?: GoldenNode;
	}
	const project = (node: GoldenNode, classifier: boolean): object => ({
		isLeaf: node.isLeaf,
		...(classifier
			? { samples: node.samples, classCounts: node.classCounts, impurity: node.impurity }
			: {}),
		...(!node.isLeaf ? { featureIndex: node.featureIndex, threshold: node.threshold } : {}),
		prediction: node.prediction,
		...(classifier ? { probabilities: node.probabilities } : {}),
		...(!node.isLeaf
			? { left: project(node.left!, classifier), right: project(node.right!, classifier) }
			: {})
	});
	const root = (model: { toJSON(): Record<string, unknown> }, classifier: boolean) =>
		project(model.toJSON().root as GoldenNode, classifier);
	for (const depth of [null, 3] as const) {
		for (const criterion of ['gini', 'entropy', 'log_loss'] as const) {
			const direct = new DecisionTreeClassifier({ maxDepth: depth, criterion }).fitInternal(
				rows,
				cls
			);
			const worker = (
				await createTrainingClient().train({
					algorithm: 'decision-tree-classifier',
					options: { maxDepth: depth, criterion },
					classLabels: [0, 1, 2],
					data: data(cls)
				}).result
			).model;
			const expected = criterion === 'gini' ? CLASSIFIER_GINI_ROOT : CLASSIFIER_ENTROPY_ROOT;
			expect(root(direct, true)).toEqual(expected);
			expect(root(worker, true)).toEqual(expected);
		}
		for (const criterion of [
			'squared_error',
			'friedman_mse',
			'absolute_error',
			'poisson'
		] as const) {
			const direct = new DecisionTreeRegressor({ maxDepth: depth, criterion }).fitInternal(
				rows,
				reg
			);
			const worker = (
				await createTrainingClient().train({
					algorithm: 'decision-tree-regressor',
					options: { maxDepth: depth, criterion },
					data: data(reg)
				}).result
			).model;
			const expected =
				criterion === 'absolute_error' ? REGRESSOR_MEDIAN_ROOT : REGRESSOR_MEAN_ROOT;
			expect(root(direct, false)).toEqual(expected);
			expect(root(worker, false)).toEqual(expected);
		}
	}
});
