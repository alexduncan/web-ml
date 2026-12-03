import { describe, expect, test } from 'bun:test';
import { DecisionTreeRegressor } from './decision-tree-regressor';
import { createTrainingClient } from '../../training';
import { loadDiabetes, trainTestSplit } from '../../../test/datasets';
import {
	buildRegressorLevelTable,
	enumerateCategoricalCandidates,
	leftCodeSet,
	routeCategorical
} from './categorical-split';

describe('direct native categorical regressor splits', () => {
	test('worker categorical fits match direct partitions, statistics and pruning', async () => {
		const codes = Array.from({ length: 24 }, (_, i) => i % 12),
			X = codes.map((v) => [v, 0, 1]),
			y = codes.map((v) => (v < 4 ? 0 : v < 8 ? 10 : 25));
		const data = () => ({
			sampleCount: X.length,
			featureCount: 3,
			targetCount: 1,
			batches: (async function* () {
				yield {
					rowCount: X.length,
					features: Float64Array.from(X.flat()),
					targets: Float64Array.from(y)
				};
			})()
		});
		const compare = (a: unknown, b: unknown): void => {
			const left = a as Record<string, unknown>,
				right = b as Record<string, unknown>;
			for (const key of [
				'isLeaf',
				'samples',
				'impurity',
				'featureIndex',
				'threshold',
				'leftCategories'
			])
				expect(left[key]).toEqual(right[key]);
			expect(
				Math.abs(Number(left.prediction) - Number(right.prediction))
			).toBeLessThanOrEqual(1e-12 * Math.max(1, Math.abs(Number(right.prediction))));
			if (!left.isLeaf) {
				compare(left.left, right.left);
				compare(left.right, right.right);
			}
		};
		for (const options of [
			{ categoricalFeatures: [0] },
			{ categoricalFeatures: [0], maxLeafNodes: 2 },
			{ categoricalFeatures: [0], ccpAlpha: 1 }
		]) {
			const direct = new DecisionTreeRegressor(options).fitInternal(X, y);
			const worker = (
				await createTrainingClient().train({
					algorithm: 'decision-tree-regressor',
					options,
					data: data()
				}).result
			).model;
			compare(worker.toJSON().root, direct.toJSON().root);
			expect(worker.costComplexityPruningPath()).toEqual(direct.costComplexityPruningPath());
			expect(Array.from(worker.categoricalFeatures_)).toEqual([0]);
		}
	});

	test('worker pruning removes collapsed category sets and retains fitted indices', async () => {
		const X = [[0], [1], [2], [3], [4], [5]],
			y = [0, 1, 0, 1, 0, 1];
		const data = {
			sampleCount: 6,
			featureCount: 1,
			targetCount: 1,
			batches: (async function* () {
				yield {
					rowCount: 6,
					features: Float64Array.from(X.flat()),
					targets: Float64Array.from(y)
				};
			})()
		};
		const worker = (
			await createTrainingClient().train({
				algorithm: 'decision-tree-regressor',
				options: { categoricalFeatures: [0], ccpAlpha: 1 },
				data
			}).result
		).model;
		const root = worker.toJSON().root as Record<string, unknown>;
		expect(root.isLeaf).toBe(true);
		expect(root.leftCategories).toBeUndefined();
		expect(root.threshold).toBeUndefined();
		expect(Array.from(worker.categoricalFeatures_)).toEqual([0]);
	});
	test('scores ordered candidates with original-row target slices', () => {
		const codes = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4];
		const targets = [1, 9, 4, 14, 8, 2, 10, 6, 13, 7, 1, 8, 5, 15, 9];
		for (const criterion of ['squared_error', 'absolute_error'] as const) {
			const tree = new DecisionTreeRegressor({
				categoricalFeatures: [0],
				criterion,
				maxDepth: 1
			}).fitInternal(
				codes.map((v) => [v]),
				targets
			);
			const table = buildRegressorLevelTable(codes, targets);
			const impurity = (v: number[]) => {
				const ordered = [...v].sort((a, b) => a - b);
				const center =
					criterion === 'absolute_error'
						? (ordered[Math.floor((v.length - 1) / 2)]! +
								ordered[Math.floor(v.length / 2)]!) /
							2
						: v.reduce((s, n) => s + n, 0) / v.length;
				return (
					v.reduce(
						(s, n) =>
							s +
							(criterion === 'absolute_error'
								? Math.abs(n - center)
								: (n - center) ** 2),
						0
					) / v.length
				);
			};
			let best = -Infinity;
			let bestCodes: number[] = [];
			for (const mask of enumerateCategoricalCandidates(table, 'ordered', 0)) {
				const leftCodes = leftCodeSet(table, mask);
				const left: number[] = [],
					right: number[] = [];
				for (let i = 0; i < codes.length; i++)
					(routeCategorical(codes[i]!, leftCodes) ? left : right).push(targets[i]!);
				const gain =
					impurity(targets) -
					(left.length / targets.length) * impurity(left) -
					(right.length / targets.length) * impurity(right);
				if (gain > best) {
					best = gain;
					bestCodes = Array.from(leftCodes);
				}
			}
			expect((tree.toJSON().root as { leftCategories: number[] }).leftCategories).toEqual(
				bestCodes
			);
		}
	});

	test('round trips, routes unknowns right, validates codes and retains legacy behavior', () => {
		const X = [[0], [1], [2], [3], [4], [5]],
			y = [0, 5, 0, 5, 0, 5];
		const tree = new DecisionTreeRegressor({
			categoricalFeatures: [0],
			maxLeafNodes: 3
		}).fitInternal(X, y);
		const state = tree.toJSON(),
			root = state.root as Record<string, unknown>;
		expect(JSON.stringify(state)).not.toContain('"threshold":null');
		const restored = DecisionTreeRegressor.fromJSON(JSON.parse(JSON.stringify(state)));
		expect(restored.predict([...X, [-1], [NaN]]).data).toEqual(
			tree.predict([...X, [-1], [NaN]]).data
		);
		expect(Array.from(restored.categoricalFeatures_)).toEqual([0]);
		for (const value of [NaN, 256, -1, 1.5])
			expect(() =>
				new DecisionTreeRegressor({ categoricalFeatures: [0] }).fitInternal(
					[[0], [value]],
					[1, 1]
				)
			).toThrow('column 0');
		for (const codes of [[1, 1], [2, 1], [-1], [256]])
			expect(() =>
				DecisionTreeRegressor.fromJSON({
					...state,
					root: { ...root, leftCategories: codes }
				})
			).toThrow();
		expect(() =>
			DecisionTreeRegressor.fromJSON({ ...state, root: { ...root, threshold: 1 } })
		).toThrow('node 0');
		expect(() =>
			DecisionTreeRegressor.fromJSON({ ...state, categoricalFeatures: [0, 0] })
		).toThrow();
		expect(() =>
			DecisionTreeRegressor.fromJSON({ ...state, categoricalFeatures: [] })
		).toThrow();
		const old = new DecisionTreeRegressor().fitInternal([[0], [1]], [1, 2]).toJSON();
		delete old.categoricalFeatures;
		delete (old.params as Record<string, unknown>).categoricalFeatures;
		expect(Array.from(DecisionTreeRegressor.fromJSON(old).categoricalFeatures_)).toEqual([]);
		expect(
			Array.from(
				DecisionTreeRegressor.fromJSON({
					...old,
					root: { isLeaf: false, featureIndex: 0, prediction: 7 }
				}).predict([[0]]).data
			)
		).toEqual([7]);
	});

	test('native partitions are compact and match one-hot for unique single-level split', () => {
		const codes = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5];
		const X = codes.map((v) => [v]);
		const hotX = codes.map((v) => Array.from({ length: 6 }, (_, k) => Number(v === k)));
		const y = codes.map((v) => v % 2);
		const native = new DecisionTreeRegressor({ categoricalFeatures: [0] }).fitInternal(X, y),
			hot = new DecisionTreeRegressor().fitInternal(hotX, y);
		expect(Array.from(native.predict(X).data)).toEqual(y);
		expect(Array.from(hot.predict(hotX).data)).toEqual(y);
		expect(native.nLeaves_).toBeLessThan(hot.nLeaves_);
		const isolated = codes.map((v) => Number(v === 3));
		const n1 = new DecisionTreeRegressor({ categoricalFeatures: [0], maxDepth: 1 }).fitInternal(
				X,
				isolated
			),
			h1 = new DecisionTreeRegressor({ maxDepth: 1 }).fitInternal(hotX, isolated);
		expect(Array.from(n1.predict(X).data)).toEqual(Array.from(h1.predict(hotX).data));
		const path = native.costComplexityPruningPath();
		for (const alpha of path.ccpAlphas) {
			const pruned = new DecisionTreeRegressor({
				categoricalFeatures: [0],
				ccpAlpha: alpha
			}).fitInternal(X, y);
			let last = 0;
			if (alpha > 0)
				for (let i = 0; i < path.ccpAlphas.length; i++)
					if (path.ccpAlphas[i]! <= alpha) last = i;
			expect(pruned.nLeaves_).toBe(path.nLeaves[last]!);
			expect(pruned.costComplexityPruningPath().impurities[0]).toBe(path.impurities[last]);
			if (pruned.nLeaves_ === 1)
				expect(
					(pruned.toJSON().root as Record<string, unknown>).leftCategories
				).toBeUndefined();
		}
	});
});

describe('DecisionTreeRegressor', () => {
	test('worker and direct trees preserve gain-separated structure and statistics', async () => {
		const X = [[0], [1], [2], [3], [4], [5], [6], [7]];
		const y = [1, 1, 1, 1, 10, 10, 10, 10];
		const compare = (a: unknown, b: unknown): void => {
			const left = a as Record<string, unknown>,
				right = b as Record<string, unknown>;
			for (const key of ['isLeaf', 'samples', 'impurity', 'featureIndex', 'threshold'])
				expect(left[key]).toBe(right[key]);
			expect(
				Math.abs(Number(left.prediction) - Number(right.prediction))
			).toBeLessThanOrEqual(1e-12 * Math.max(1, Math.abs(Number(right.prediction))));
			if (!left.isLeaf) {
				compare(left.left, right.left);
				compare(left.right, right.right);
			}
		};
		for (const criterion of [
			'squared_error',
			'friedman_mse',
			'absolute_error',
			'poisson'
		] as const) {
			for (const options of [
				{ criterion },
				{ criterion, ccpAlpha: 0.1 },
				{ criterion, maxLeafNodes: 2 },
				{ criterion, minSamplesSplit: 0.25, minSamplesLeaf: 0.125 }
			]) {
				const direct = new DecisionTreeRegressor(options).fitInternal(X, y);
				const data = {
					sampleCount: X.length,
					featureCount: 1,
					targetCount: 1,
					batches: (async function* () {
						yield {
							rowCount: X.length,
							features: new Float64Array(X.map((row) => row[0]!)),
							targets: new Float64Array(y)
						};
					})()
				};
				const worker = (
					await createTrainingClient().train({
						algorithm: 'decision-tree-regressor',
						options,
						data
					}).result
				).model;
				compare(worker.toJSON().root, direct.toJSON().root);
				expect(worker.costComplexityPruningPath()).toEqual(
					direct.costComplexityPruningPath()
				);
			}
		}
	});
	test('a zero-gain split survives zero alpha and is removed by positive alpha', () => {
		const X = [
			[0, 0],
			[0, 1],
			[1, 0],
			[1, 1]
		];
		const y = [0, 1, 1, 0];
		const base = new DecisionTreeRegressor({ maxDepth: 1 }).fitInternal(X, y);
		const zero = new DecisionTreeRegressor({ maxDepth: 1, ccpAlpha: 0 }).fitInternal(X, y);
		expect(zero.toJSON().root).toEqual(base.toJSON().root);
		expect(Array.from(zero.costComplexityPruningPath().ccpAlphas).slice(0, 2)).toEqual([0, 0]);
		expect(
			new DecisionTreeRegressor({ maxDepth: 1, ccpAlpha: Number.MIN_VALUE }).fitInternal(X, y)
				.nLeaves_
		).toBeLessThan(zero.nLeaves_);
	});
	test('direct pruning paths, leaf budgets and fractional minima match stored structure', () => {
		const X = Array.from({ length: 30 }, (_, i) => [i, (i * 7) % 11]);
		const y = X.map(([x, z]) => (x! + z!) % 7);
		const base = new DecisionTreeRegressor().fitInternal(X, y);
		const path = base.costComplexityPruningPath();
		for (const alpha of path.ccpAlphas) {
			if (!(alpha > 0)) continue;
			const last = Array.from(path.ccpAlphas).findLastIndex((value) => value <= alpha);
			const fitted = new DecisionTreeRegressor({ ccpAlpha: alpha }).fitInternal(X, y);
			expect(fitted.nLeaves_).toBe(path.nLeaves[last]);
			const suffix = fitted.costComplexityPruningPath();
			expect(Array.from(suffix.nLeaves)).toEqual(Array.from(path.nLeaves.slice(last)));
			expect(suffix.impurities[0]).toBe(path.impurities[last]);
		}
		let previous = base.nLeaves_;
		for (const alpha of [Number.MIN_VALUE, 0.01, 0.1, 10]) {
			const current = new DecisionTreeRegressor({ ccpAlpha: alpha }).fitInternal(
				X,
				y
			).nLeaves_;
			expect(current).toBeLessThanOrEqual(previous);
			previous = current;
		}
		for (let budget = 2; budget <= 6; budget++)
			expect(
				new DecisionTreeRegressor({ maxLeafNodes: budget }).fitInternal(X, y).nLeaves_
			).toBeLessThanOrEqual(budget);
		expect(
			new DecisionTreeRegressor({ maxLeafNodes: base.nLeaves_ }).fitInternal(X, y).toJSON()
				.root
		).toEqual(base.toJSON().root);
		expect(
			new DecisionTreeRegressor({ minSamplesLeaf: 0.1 }).fitInternal(X, y).toJSON().root
		).toEqual(new DecisionTreeRegressor({ minSamplesLeaf: 3 }).fitInternal(X, y).toJSON().root);
		const restored = DecisionTreeRegressor.fromJSON(base.toJSON());
		expect(restored.costComplexityPruningPath()).toEqual(path);
		expect(restored.predict(X).toArray()).toEqual(base.predict(X).toArray());
	});

	test('legacy and unfitted states report exact pruning errors', () => {
		const unfitted = new DecisionTreeRegressor();
		expect(() => unfitted.costComplexityPruningPath()).toThrow(
			'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
		);
		const tree = new DecisionTreeRegressor().fitInternal([[0], [1], [2]], [0, 2, 3]);
		const state = JSON.parse(JSON.stringify(tree.toJSON())) as {
			root: Record<string, unknown>;
		};
		const strip = (node: Record<string, unknown>): void => {
			delete node.samples;
			delete node.impurity;
			if (node.left) strip(node.left as Record<string, unknown>);
			if (node.right) strip(node.right as Record<string, unknown>);
		};
		strip(state.root);
		const restored = DecisionTreeRegressor.fromJSON(state);
		expect(restored.nLeaves_).toBe(tree.nLeaves_);
		expect(restored.predict([[1]]).toArray()).toEqual(tree.predict([[1]]).toArray());
		expect(() => restored.costComplexityPruningPath()).toThrow(
			'This DecisionTreeRegressor state lacks node statistics (it was saved before they were recorded). Refit the model to use costComplexityPruningPath().'
		);
	});
	test('fits a step function with perfect R^2 score', () => {
		const X = [[0], [1], [2], [3], [4], [5]];
		const y = [0, 0, 0, 10, 10, 10];

		const tree = new DecisionTreeRegressor({ maxDepth: 2, criterion: 'squared_error' });
		tree.fitInternal(X, y);

		const r2 = tree.score(X, y);
		expect(r2).toBe(1.0);

		const predLeft = tree.predict([[1.5]]);
		const predRight = tree.predict([[4.5]]);
		expect(Number(predLeft.iget(0))).toBe(0);
		expect(Number(predRight.iget(0))).toBe(10);
	});

	test('stops immediately for a constant target node', () => {
		const tree = new DecisionTreeRegressor();
		tree.fitInternal([[0], [1], [2], [3]], [0.1, 0.1, 0.1, 0.1]);

		expect(tree.nodeCount_).toBe(1);
		expect(Number(tree.predict([[0], [3]]).iget(0))).toBeCloseTo(0.1, 15);
	});

	test('trains on Efron Diabetes benchmark dataset', () => {
		const diabetes = loadDiabetes();
		const { XTrain, XTest, yTrain, yTest } = trainTestSplit(diabetes.data, diabetes.target, {
			testSize: 0.25,
			randomState: 42
		});

		const tree = new DecisionTreeRegressor({
			criterion: 'squared_error',
			maxDepth: 4,
			minSamplesLeaf: 5
		});
		tree.fitInternal(XTrain, yTrain);

		const trainR2 = tree.score(XTrain, yTrain);
		const testR2 = tree.score(XTest, yTest);

		expect(trainR2).toBeGreaterThan(0.5);
		expect(testR2).toBeGreaterThan(0.2);
	});

	test('rejects unsupported split criteria at runtime', () => {
		expect(() => new DecisionTreeRegressor({ criterion: 'mse' as never })).toThrow(
			'Unsupported criterion'
		);
	});

	test('uses criterion-specific leaves and roundtrips each regression criterion', () => {
		const criteria = ['squared_error', 'friedman_mse', 'absolute_error', 'poisson'] as const;
		for (const criterion of criteria) {
			const tree = new DecisionTreeRegressor({
				criterion,
				maxDepth: 1,
				minImpurityDecrease: 1_000_000_000
			});
			tree.fitInternal([[0], [1], [2], [3], [4]], [0, 0, 0, 10, 100]);
			const expected = criterion === 'absolute_error' ? 0 : 22;
			expect(Number(tree.predict([[2]]).iget(0))).toBeCloseTo(expected, 12);
			const restored = DecisionTreeRegressor.fromJSON(tree.toJSON());
			expect(Number(restored.predict([[2]]).iget(0))).toBeCloseTo(expected, 12);
		}
	});

	test('trains all regression criteria through workers and rejects negative Poisson targets', async () => {
		const features = [0, 1, 2, 3, 4];
		const targets = [0, 0, 0, 10, 100];
		const makeData = (values: number[]) => ({
			sampleCount: features.length,
			featureCount: 1,
			targetCount: 1,
			batches: (async function* () {
				yield {
					rowCount: features.length,
					features: new Float64Array(features),
					targets: new Float64Array(values)
				};
			})()
		});
		for (const criterion of [
			'squared_error',
			'friedman_mse',
			'absolute_error',
			'poisson'
		] as const) {
			const model = (
				await createTrainingClient().train({
					algorithm: 'decision-tree-regressor',
					options: { criterion, maxDepth: 1, minSamplesLeaf: 1 },
					data: makeData(targets)
				}).result
			).model;
			const leftPrediction = criterion === 'absolute_error' ? 0 : 2.5;
			expect(Number(model.predict([[1]]).iget(0))).toBeCloseTo(leftPrediction, 12);
			expect(Number(model.predict([[4]]).iget(0))).toBeCloseTo(100, 12);
			expect(DecisionTreeRegressor.fromJSON(model.toJSON()).criterion).toBe(criterion);
		}
		const absoluteThreshold = (
			await createTrainingClient().train({
				algorithm: 'decision-tree-regressor',
				options: {
					criterion: 'absolute_error',
					maxDepth: 1,
					minImpurityDecrease: 25
				},
				data: makeData(targets)
			}).result
		).model;
		const squaredThreshold = (
			await createTrainingClient().train({
				algorithm: 'decision-tree-regressor',
				options: { criterion: 'squared_error', maxDepth: 1, minImpurityDecrease: 25 },
				data: makeData(targets)
			}).result
		).model;
		expect(Number(absoluteThreshold.predict([[4]]).iget(0))).toBeCloseTo(0, 12);
		expect(Number(squaredThreshold.predict([[4]]).iget(0))).toBeCloseTo(100, 12);
		const invalid = createTrainingClient().train({
			algorithm: 'decision-tree-regressor',
			options: { criterion: 'poisson' },
			data: makeData([-1, 0, 0, 10, 100])
		});
		await expect(invalid.result).rejects.toMatchObject({ code: 'invalid-request' });
	});

	test('handles zero Poisson targets and rejects negative Poisson targets', () => {
		const tree = new DecisionTreeRegressor({ criterion: 'poisson' });
		tree.fitInternal([[0], [1], [2]], [0, 0, 0]);
		expect(Number(tree.predict([[1.5]]).iget(0))).toBe(0);
		expect(() => tree.fitInternal([[0], [1]], [-1, 0])).toThrow(
			'Poisson tree targets must be non-negative'
		);
	});

	test('uses deterministic feature and threshold ordering when split gains tie', () => {
		const X = [
			[0, 0],
			[1, 1],
			[2, 2],
			[3, 3]
		];
		const y = [0, 0, 10, 10];
		const first = new DecisionTreeRegressor({ maxDepth: 1 }).fitInternal(X, y);
		const second = new DecisionTreeRegressor({ maxDepth: 1 }).fitInternal(X, y);
		expect(Number(first.predict([[0.5, 0.5]]).iget(0))).toBe(
			Number(second.predict([[0.5, 0.5]]).iget(0))
		);
	});

	test('validates hyperparameter ranges', () => {
		expect(() => new DecisionTreeRegressor({ maxDepth: 0 })).toThrow();
		expect(() => new DecisionTreeRegressor({ minSamplesSplit: 1 })).toThrow();
		expect(() => new DecisionTreeRegressor({ minSamplesLeaf: 0 })).toThrow();
		expect(() => new DecisionTreeRegressor({ minImpurityDecrease: -1 })).toThrow();
	});

	test('throws on predicting before fitting and dimension mismatch', () => {
		const tree = new DecisionTreeRegressor();
		expect(() => tree.predict([[1, 2]])).toThrow('trained yet');

		tree.fitInternal(
			[
				[1, 2],
				[3, 4]
			],
			[10, 20]
		);
		expect(() => tree.predict([[1, 2, 3]])).toThrow('features');
	});

	test('serializes to JSON and roundtrips with fromJSON()', () => {
		const diabetes = loadDiabetes();
		const sampleData = diabetes.data.slice('0:30');
		const sampleTarget = diabetes.target.slice('0:30');

		const tree = new DecisionTreeRegressor({ maxDepth: 3 });
		tree.fitInternal(sampleData, sampleTarget);

		const json = tree.toJSON();
		const restored = DecisionTreeRegressor.fromJSON(json);

		const origPred = tree.predict(sampleData);
		const restoredPred = restored.predict(sampleData);

		for (let i = 0; i < 30; i++) {
			expect(Number(restoredPred.iget(i))).toBeCloseTo(Number(origPred.iget(i)), 5);
		}
	});
});
