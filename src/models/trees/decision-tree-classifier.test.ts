import { describe, expect, test } from 'bun:test';
import type { NDArrayCore } from 'numpy-ts/core';
import { createTrainingClient } from '../../training';
import type { ClassificationLabel, MatrixLike } from '../../types';
import {
	DecisionTreeClassifier,
	classifierImpurityFromStats,
	type DecisionTreeStructure
} from './decision-tree-classifier';
import {
	buildClassifierLevelTable,
	classCountSums,
	enumerateCategoricalCandidates,
	leftChildClassCounts,
	leftCodeSet
} from './categorical-split';
import { loadIris, trainTestSplit } from '../../../test/datasets';
import { rawSource } from '../../../test/tabular-fixtures';

const trainingClient = createTrainingClient();

describe('direct native categorical classifier splits', () => {
	test('worker accepts an index in one-hot encoded width and returns the fitted index', async () => {
		const source = rawSource(
			[
				['a', 1],
				['b', 2],
				['c', 3],
				['a', 4]
			],
			[
				{ name: 'c', kind: 'categorical' },
				{ name: 'x', kind: 'numeric' }
			],
			[0, 0, 1, 1]
		);
		const result = await trainingClient.train({
			algorithm: 'decision-tree-classifier',
			classLabels: [0, 1],
			options: { categoricalFeatures: [2] },
			preprocessing: { columns: source.columns },
			data: source.make()
		}).result;
		expect(Array.from(result.model.categoricalFeatures_)).toEqual([2]);
	});
	test('worker categorical fits match direct trees on gain-separated fixtures and compose with pruning', async () => {
		for (const [classes, levels] of [
			[2, 6],
			[3, 6],
			[3, 12]
		] as const) {
			const X = Array.from({ length: levels * 3 }, (_, i) => [i % levels, 0, 1]);
			const y = X.map(([code]) => Math.floor((code! * classes) / levels));
			for (const options of [
				{ categoricalFeatures: [0] },
				{ categoricalFeatures: [0], maxLeafNodes: 2 },
				{ categoricalFeatures: [0], classWeight: classes === 2 ? { '1': 2 } : { '2': 2 } },
				{ categoricalFeatures: [0], ccpAlpha: 0.1 }
			]) {
				const direct = new DecisionTreeClassifier(options).fitInternal(X, y);
				const worker = await trainClassifier(X, y, options);
				expect(worker.toJSON().root).toEqual(direct.toJSON().root);
				expectSameStructure(worker.tree_, direct.tree_);
				expect(worker.costComplexityPruningPath()).toEqual(
					direct.costComplexityPruningPath()
				);
				expect(Array.from(worker.categoricalFeatures_)).toEqual([0]);
			}
		}
	});

	test('best-first worker keeps each deferred categorical split membership', async () => {
		const X: number[][] = [],
			y: number[] = [];
		for (const [group, category, positive] of [
			[0, 0, 1],
			[0, 1, 3],
			[1, 0, 5],
			[1, 1, 1]
		] as const)
			for (let row = 0; row < 5; row++) {
				X.push([group, category]);
				y.push(Number(row < positive));
			}
		const options = { categoricalFeatures: [1], maxLeafNodes: 3 };
		const three = await trainClassifier(X, y, options),
			t = three.tree_;
		expect(t.feature[0]).toBe(0);
		expect(t.feature[t.childrenLeft[0]!]).toBe(-1);
		expect(t.categorical[t.childrenRight[0]!]).toBe(1);
		const fourOptions = { ...options, maxLeafNodes: 4 };
		const worker = await trainClassifier(X, y, fourOptions),
			direct = new DecisionTreeClassifier(fourOptions).fitInternal(X, y);
		expectSameStructure(worker.tree_, direct.tree_);
		expect(worker.toJSON().root).toEqual(direct.toJSON().root);
		const f = worker.tree_,
			left = f.childrenLeft[0]!,
			right = f.childrenRight[0]!;
		expect(f.categorical[left]).toBe(1);
		expect(f.categorical[right]).toBe(1);
		for (let row = 0; row < X.length; row++) {
			const parent = X[row]![0] === 0 ? left : right,
				codes = f.leftCategories.slice(
					f.leftCategoriesIndptr[parent],
					f.leftCategoriesIndptr[parent + 1]
				);
			const expected = codes.includes(X[row]![1]!)
				? f.childrenLeft[parent]!
				: f.childrenRight[parent]!;
			expect(worker.apply([X[row]!])[0]).toBe(expected);
		}
	});

	test('worker pruning removes categorical split state but retains fitted indices', async () => {
		const X = [[0], [1], [2], [3], [4], [5]],
			y = [0, 1, 0, 1, 0, 1];
		const worker = await trainClassifier(X, y, { categoricalFeatures: [0], ccpAlpha: 1 });
		const root = worker.toJSON().root as Record<string, unknown>;
		expect(root.isLeaf).toBe(true);
		expect(root.leftCategories).toBeUndefined();
		expect(root.threshold).toBeUndefined();
		expect(worker.tree_.categorical[0]).toBe(0);
		expect(Array.from(worker.tree_.leftCategoriesIndptr)).toEqual([0, 0]);
		expect(Array.from(worker.categoricalFeatures_)).toEqual([0]);
	});

	test('worker validates codes before one-class purity and retains declared class axis', async () => {
		const fit = async (values: number[], labels: number[], classes: number[]) => {
			const run = trainingClient.train({
				algorithm: 'decision-tree-classifier',
				classLabels: classes,
				options: { categoricalFeatures: [0] },
				data: {
					sampleCount: values.length,
					featureCount: 1,
					targetCount: 1,
					batches: (async function* () {
						yield {
							rowCount: values.length,
							features: Float64Array.from(values),
							targets: Float64Array.from(labels)
						};
					})()
				}
			});
			return run.result;
		};
		const one = (await fit([0, 1, 2], [0, 0, 0], [0])).model;
		expect(one.nLeaves_).toBe(1);
		expect(Array.from(one.categoricalFeatures_)).toEqual([0]);
		expect(one.predict([[1]])).toEqual([0]);
		for (const bad of [NaN, 256, -1, 1.5]) {
			const [outcome] = await Promise.allSettled([fit([0, bad], [0, 0], [0])]);
			expect(outcome.status).toBe('rejected');
			if (outcome.status === 'rejected')
				expect(outcome.reason).toMatchObject({
					code: 'invalid-request',
					message: expect.stringContaining('column 0')
				});
		}
		const absent = (await fit([0, 1, 2, 3], [0, 1, 0, 1], [0, 1, 2])).model;
		expect(absent.classes_).toEqual([0, 1, 2]);
		expect(
			Array.from(absent.tree_.leftCategories.slice(0, absent.tree_.leftCategoriesIndptr[1]))
		).toContain(0);
		expect(Array.from(absent.tree_.impurity).every(Number.isFinite)).toBe(true);
	});
	test('validates codes before the one-class pure-node short circuit', () => {
		const tree = new DecisionTreeClassifier({ categoricalFeatures: [0] }).fitInternal(
			[[0], [1], [255]],
			['a', 'a', 'a']
		);
		expect(tree.nLeaves_).toBe(1);
		expect(Array.from(tree.categoricalFeatures_)).toEqual([0]);
		expect(tree.predict([[3]])).toEqual(['a']);
		for (const value of [NaN, 256, -1, 1.5])
			expect(() =>
				new DecisionTreeClassifier({ categoricalFeatures: [0] }).fitInternal(
					[[0], [value]],
					['a', 'a']
				)
			).toThrow('column 0');
	});

	test('root matches CS2 candidate gains and routes unknowns right', () => {
		for (const classes of [2, 3]) {
			const codes = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4];
			const y =
				classes === 2
					? [0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1]
					: [0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 2, 2, 1, 1, 2];
			const tree = new DecisionTreeClassifier({
				categoricalFeatures: [0],
				maxDepth: 1
			}).fitInternal(
				codes.map((v) => [v]),
				y
			);
			const table = buildClassifierLevelTable(
				codes,
				y,
				new Float64Array(classes).fill(1),
				classes
			);
			const counts = Array.from(
				{ length: classes },
				(_, k) => y.filter((v) => v === k).length
			);
			const parent = classCountSums(counts);
			const parentImpurity = 1 - counts.reduce((sum, n) => sum + (n / y.length) ** 2, 0);
			let best = -Infinity;
			let bestCodes: number[] = [];
			for (const mask of enumerateCategoricalCandidates(
				table,
				classes === 2 ? 'ordered' : 'exhaustive',
				classes
			)) {
				const left = leftChildClassCounts(table, mask, classes),
					right = Float64Array.from(left, (n, k) => counts[k]! - n);
				const ls = classCountSums(left),
					rs = classCountSums(right);
				const gain =
					parentImpurity -
					(ls.total / parent.total) *
						classifierImpurityFromStats(
							ls.total,
							ls.sumSquares,
							ls.entropyTerms,
							'gini'
						) -
					(rs.total / parent.total) *
						classifierImpurityFromStats(
							rs.total,
							rs.sumSquares,
							rs.entropyTerms,
							'gini'
						);
				if (gain > best) {
					best = gain;
					bestCodes = Array.from(leftCodeSet(table, mask));
				}
			}
			const structure = tree.tree_;
			expect(structure.categorical[0]).toBe(1);
			expect(
				Array.from(structure.leftCategories.slice(0, structure.leftCategoriesIndptr[1]))
			).toEqual(bestCodes);
			const leaves = tree.apply([[999], [-1], [NaN], [1.5]]);
			for (const leaf of leaves) expect(leaf).toBe(structure.childrenRight[0]!);
			for (const code of codes) {
				const leaf = tree.apply([[code]])[0]!;
				const path = tree.decisionPath([[code]]);
				expect(path.indices[path.indices.length - 1]).toBe(leaf);
				const counts = Array.from(
					structure.classCounts.slice(leaf * classes, (leaf + 1) * classes)
				);
				expect(tree.predict([[code]])[0]).toBe(
					tree.classes_[counts.indexOf(Math.max(...counts))]
				);
			}
		}
	});

	test('round trips routing, retains legacy state and rejects malformed categorical state', () => {
		const X = [[0], [1], [2], [3], [4], [5]];
		const y = [0, 1, 0, 1, 0, 1];
		const tree = new DecisionTreeClassifier({
			categoricalFeatures: [0],
			maxLeafNodes: 3,
			classWeight: { '1': 2 }
		}).fitInternal(X, y);
		const state = tree.toJSON();
		expect(JSON.stringify(state)).not.toContain('"threshold":null');
		const restored = DecisionTreeClassifier.fromJSON(JSON.parse(JSON.stringify(state)));
		expect(restored.predict([...X, [-1], [NaN]])).toEqual(tree.predict([...X, [-1], [NaN]]));
		expect(Array.from(restored.categoricalFeatures_)).toEqual([0]);
		const root = state.root as Record<string, unknown>;
		for (const codes of [[1, 1], [2, 1], [-1], [256]])
			expect(() =>
				DecisionTreeClassifier.fromJSON({
					...state,
					root: { ...root, leftCategories: codes }
				})
			).toThrow();
		expect(() =>
			DecisionTreeClassifier.fromJSON({ ...state, root: { ...root, threshold: 1 } })
		).toThrow('node 0');
		expect(() =>
			DecisionTreeClassifier.fromJSON({ ...state, categoricalFeatures: [0, 0] })
		).toThrow();
		expect(() =>
			DecisionTreeClassifier.fromJSON({ ...state, categoricalFeatures: [] })
		).toThrow();
		const legacy = new DecisionTreeClassifier().fitInternal([[0], [1]], [0, 1]);
		const oldState = legacy.toJSON();
		delete oldState.categoricalFeatures;
		delete (oldState.params as Record<string, unknown>).categoricalFeatures;
		expect(Array.from(DecisionTreeClassifier.fromJSON(oldState).categoricalFeatures_)).toEqual(
			[]
		);
		const missingThreshold = {
			...oldState,
			root: { isLeaf: false, featureIndex: 0, prediction: 1 }
		};
		expect(DecisionTreeClassifier.fromJSON(missingThreshold).predict([[3]])).toEqual([1]);
	});

	test('native partitions are compact and agree with one-hot for a unique single-level split', () => {
		const codes = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5];
		const X = codes.map((v) => [v]);
		const dummy = codes.map((v) => Array.from({ length: 6 }, (_, k) => Number(v === k)));
		const y = codes.map((v) => v % 2);
		const native = new DecisionTreeClassifier({ categoricalFeatures: [0] }).fitInternal(X, y);
		const hot = new DecisionTreeClassifier().fitInternal(dummy, y);
		expect(native.predict(X)).toEqual(y);
		expect(hot.predict(dummy)).toEqual(y);
		expect(native.nLeaves_).toBeLessThan(hot.nLeaves_);
		const labels = codes.map((v) => Number(v === 3));
		const n1 = new DecisionTreeClassifier({
			categoricalFeatures: [0],
			maxDepth: 1
		}).fitInternal(X, labels);
		const h1 = new DecisionTreeClassifier({ maxDepth: 1 }).fitInternal(dummy, labels);
		expect(n1.predict(X)).toEqual(h1.predict(dummy));
		const weightedOptions = {
			categoricalFeatures: [0],
			classWeight: { '1': 2 },
			maxLeafNodes: 4
		};
		const weighted = new DecisionTreeClassifier(weightedOptions).fitInternal(X, y);
		const path = weighted.costComplexityPruningPath();
		for (const alpha of path.ccpAlphas) {
			const pruned = new DecisionTreeClassifier({
				...weightedOptions,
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

function expectSameStructure(actual: DecisionTreeStructure, expected: DecisionTreeStructure): void {
	const normalise = (tree: DecisionTreeStructure) => ({
		...tree,
		threshold: Array.from(tree.threshold, (value) => (Number.isNaN(value) ? null : value))
	});
	expect(normalise(actual)).toEqual(normalise(expected));
}

async function trainClassifier(
	X: MatrixLike,
	y: readonly ClassificationLabel[],
	options: ConstructorParameters<typeof DecisionTreeClassifier>[0] = {}
): Promise<DecisionTreeClassifier> {
	const rowsFromArray = Array.isArray(X) ? (X as readonly (readonly number[])[]) : undefined;
	const ndarray = rowsFromArray ? undefined : (X as NDArrayCore);
	const rows = rowsFromArray?.length ?? ndarray!.shape[0]!;
	const columns = rowsFromArray?.[0]?.length ?? ndarray!.shape[1]!;
	const features = rowsFromArray
		? Float64Array.from(rowsFromArray.flatMap((row) => [...row]))
		: Float64Array.from({ length: ndarray!.size }, (_, index) => Number(ndarray!.data[index]));
	const classLabels = [...new Set(y)].sort((left, right) =>
		typeof left === 'number' && typeof right === 'number'
			? left - right
			: String(left).localeCompare(String(right))
	);
	const labelIndices = new Map(classLabels.map((label, index) => [label, index]));
	const run = trainingClient.train({
		algorithm: 'decision-tree-classifier',
		options,
		classLabels,
		data: {
			sampleCount: rows,
			featureCount: columns,
			targetCount: 1,
			batches: (async function* () {
				yield {
					rowCount: rows,
					features,
					targets: Float64Array.from(y, (label) => labelIndices.get(label)!)
				};
			})()
		}
	});
	return (await run.result).model;
}

describe('DecisionTreeClassifier', () => {
	test('worker reports numerical failure on a weighted count overflow', async () => {
		const data = {
			sampleCount: 2,
			featureCount: 1,
			targetCount: 1,
			batches: (async function* () {
				yield {
					rowCount: 2,
					features: new Float64Array([0, 1]),
					targets: new Float64Array([0, 0])
				};
			})()
		};
		const run = createTrainingClient().train({
			algorithm: 'decision-tree-classifier',
			classLabels: ['a'],
			options: { classWeight: { a: 1e308 } },
			data
		});
		await expect(run.result).rejects.toMatchObject({ code: 'numerical-failure' });
		await expect(
			trainClassifier([[0], [1]], ['a', 'b'], { classWeight: { a: 1e308, b: 1e308 } })
		).rejects.toMatchObject({ code: 'numerical-failure' });
	});
	test('a successful fit can be followed by an overflowing fit on the same client', async () => {
		await trainClassifier([[0], [1]], ['a', 'b']);
		const failure = await trainClassifier([[0], [1]], ['a', 'b'], {
			classWeight: { a: 1e308, b: 1e308 }
		}).then(
			() => undefined,
			(error: unknown) => error
		);
		expect(failure).toMatchObject({ code: 'numerical-failure' });
	});
	test('worker and direct trees agree on gain-separated weighted and structural options', async () => {
		const rows = [
			[5, 7, 2],
			[6, 6, 1],
			[2, 2, 0],
			[9, 5, 1],
			[6, 1, 1],
			[9, 0, 0],
			[9, 4, 1],
			[5, 2, 0],
			[4, 8, 2],
			[6, 8, 1],
			[4, 5, 0],
			[5, 1, 2]
		];
		const X = rows.map(([a, b]) => [a!, b!]),
			y = rows.map(([, , label]) => label!);
		for (const criterion of ['gini', 'entropy', 'log_loss'] as const) {
			for (const options of [
				{ criterion },
				{ criterion, ccpAlpha: 0.02 },
				{ criterion, maxLeafNodes: 3 },
				{ criterion, minSamplesSplit: 0.2, minSamplesLeaf: 0.1 },
				{ criterion, classWeight: { 0: 2, 2: 3 } }
			]) {
				const direct = new DecisionTreeClassifier(options).fitInternal(X, y);
				const worker = await trainClassifier(X, y, options);
				expectSameStructure(worker.tree_, direct.tree_);
				expect(worker.costComplexityPruningPath()).toEqual(
					direct.costComplexityPruningPath()
				);
			}
		}
	});

	test('worker fits preserve class-axis weights and reject overflow', async () => {
		const X = [[0], [1], [2], [3]],
			y = ['a', 'a', 'a', 'b'];
		const data = {
			sampleCount: 4,
			featureCount: 1,
			targetCount: 1,
			batches: (async function* () {
				yield {
					rowCount: 4,
					features: new Float64Array([0, 1, 2, 3]),
					targets: new Float64Array([0, 0, 0, 1])
				};
			})()
		};
		const worker = (
			await createTrainingClient().train({
				algorithm: 'decision-tree-classifier',
				classLabels: ['a', 'b', 'c'],
				options: { classWeight: 'balanced' },
				data
			}).result
		).model;
		const state = worker.toJSON();
		expect(state.classWeights).toEqual([4 / 6, 2, 1]);
		expect(Array.from(worker.tree_.weightedClassCounts).every(Number.isFinite)).toBe(true);
		const direct = new DecisionTreeClassifier({ classWeight: 'balanced' }).fitInternal(X, y);
		expect(direct.toJSON().classWeights as number[]).toEqual([4 / 6, 2]);
		const withAbsent = (
			await createTrainingClient().train({
				algorithm: 'decision-tree-classifier',
				classLabels: ['a', 'b', 'c'],
				options: { classWeight: { c: 3 } },
				data: {
					...data,
					batches: (async function* () {
						yield {
							rowCount: 4,
							features: new Float64Array([0, 1, 2, 3]),
							targets: new Float64Array([0, 0, 0, 1])
						};
					})()
				}
			}).result
		).model;
		expect(withAbsent.classes_).toEqual(['a', 'b', 'c']);
		for (const criterion of ['gini', 'entropy', 'log_loss'] as const) {
			const ratios = await trainClassifier([[0], [1]], ['a', 'b'], {
				criterion,
				classWeight: { a: Number.MIN_VALUE, b: 1e308 }
			});
			const directRatio = new DecisionTreeClassifier({
				criterion,
				classWeight: { a: Number.MIN_VALUE, b: 1e308 }
			}).fitInternal([[0], [1]], ['a', 'b']);
			expectSameStructure(ratios.tree_, directRatio.tree_);
			expect(ratios.costComplexityPruningPath()).toEqual(
				directRatio.costComplexityPruningPath()
			);
			expect(Array.from(ratios.tree_.weightedNodeSamples).every(Number.isFinite)).toBe(true);
			expect(
				Array.from(ratios.predictProba([[0], [1]]).data as ArrayLike<number>).every(
					Number.isFinite
				)
			).toBe(true);
			expect(
				Array.from(ratios.costComplexityPruningPath().impurities).every(Number.isFinite)
			).toBe(true);
		}
		const four = await trainClassifier(
			[
				[0, 0],
				[0, 1],
				[1, 0],
				[1, 1]
			],
			['a', 'b', 'c', 'd'],
			{ criterion: 'entropy', classWeight: { a: 4e307, b: 4e307, c: 4e307, d: 4e307 } }
		);
		expect(Array.from(four.featureImportances_)).toEqual([0.5, 0.5]);
		expect(
			Array.from(DecisionTreeClassifier.fromJSON(four.toJSON()).featureImportances_)
		).toEqual([0.5, 0.5]);
		const stump = await trainClassifier(
			[
				[0, 0],
				[0, 1],
				[1, 0],
				[1, 1]
			],
			['a', 'b', 'c', 'd'],
			{
				criterion: 'entropy',
				maxDepth: 1,
				minImpurityDecrease: 10,
				classWeight: { a: 4e307, b: 4e307, c: 4e307, d: 4e307 }
			}
		);
		expect(Array.from(stump.featureImportances_)).toEqual([0, 0]);
		const plain = await trainClassifier(X, y);
		const unit = await trainClassifier(X, y, { classWeight: { a: 1 } });
		expect(Array.from(unit.featureImportances_)).toEqual(Array.from(plain.featureImportances_));
	});
	test('direct paths expose exact pruning sequences and leaf budgets', () => {
		const X = Array.from({ length: 30 }, (_, i) => [i, (i * 7) % 11]);
		const y = X.map(([x, z]) => ((x! + z!) % 7 < 3 ? 'a' : 'b'));
		const base = new DecisionTreeClassifier().fitInternal(X, y);
		const path = base.costComplexityPruningPath();
		for (const alpha of path.ccpAlphas) {
			if (!(alpha > 0)) continue;
			const last = Array.from(path.ccpAlphas).findLastIndex((value) => value <= alpha);
			const fitted = new DecisionTreeClassifier({ ccpAlpha: alpha }).fitInternal(X, y);
			expect(fitted.nLeaves_).toBe(path.nLeaves[last]);
			const suffix = fitted.costComplexityPruningPath();
			expect(Array.from(suffix.nLeaves)).toEqual(Array.from(path.nLeaves.slice(last)));
			expect(suffix.impurities[0]).toBe(path.impurities[last]);
		}
		let previous = base.nLeaves_;
		for (const alpha of [Number.MIN_VALUE, 0.01, 0.1, 1]) {
			const current = new DecisionTreeClassifier({ ccpAlpha: alpha }).fitInternal(
				X,
				y
			).nLeaves_;
			expect(current).toBeLessThanOrEqual(previous);
			previous = current;
		}
		for (let budget = 2; budget <= 6; budget++) {
			const fitted = new DecisionTreeClassifier({ maxLeafNodes: budget }).fitInternal(X, y);
			expect(fitted.nLeaves_).toBeLessThanOrEqual(budget);
			const tree = fitted.tree_;
			for (let node = 0; node < tree.nodeCount; node++)
				if (tree.feature[node]! >= 0) {
					expect(tree.childrenLeft[node]).toBeGreaterThan(node);
					expect(tree.childrenRight[node]).toBeGreaterThan(tree.childrenLeft[node]!);
					expect(tree.depth[tree.childrenLeft[node]!]!).toBe(tree.depth[node]! + 1);
				}
			const traversals = fitted.decisionPath(X);
			expect(traversals.indptr.length).toBe(X.length + 1);
		}
		const all = new DecisionTreeClassifier({ maxLeafNodes: base.nLeaves_ }).fitInternal(X, y);
		expectSameStructure(all.tree_, base.tree_);
		expectSameStructure(
			new DecisionTreeClassifier({ minSamplesLeaf: 0.1 }).fitInternal(X, y).tree_,
			new DecisionTreeClassifier({ minSamplesLeaf: 3 }).fitInternal(X, y).tree_
		);
	});

	test('zero-gain splits survive zero alpha but not a positive alpha', () => {
		const X = [
			[0, 0],
			[0, 1],
			[1, 0],
			[1, 1]
		];
		const y = ['a', 'b', 'b', 'a'];
		const plain = new DecisionTreeClassifier({ maxDepth: 1 }).fitInternal(X, y);
		const zero = new DecisionTreeClassifier({ maxDepth: 1, ccpAlpha: 0 }).fitInternal(X, y);
		expectSameStructure(zero.tree_, plain.tree_);
		expect(Array.from(zero.costComplexityPruningPath().ccpAlphas).slice(0, 2)).toEqual([0, 0]);
		expect(
			new DecisionTreeClassifier({ maxDepth: 1, ccpAlpha: Number.MIN_VALUE }).fitInternal(
				X,
				y
			).nLeaves_
		).toBeLessThan(zero.nLeaves_);
	});

	test('balanced weights improve minority recall and weighted statistics round-trip', () => {
		let seed = 19;
		const rand = () => {
			seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
			return seed / 4294967296;
		};
		const X: number[][] = [],
			y: string[] = [];
		for (let i = 0; i < 100; i++) {
			const minority = i >= 90;
			X.push([rand() * 2 + (minority ? 0.8 : 0), rand() * 2 + (minority ? 0.8 : 0)]);
			y.push(minority ? 'minority' : 'majority');
		}
		const holdout = Array.from({ length: 60 }, () => [rand() * 2 + 0.8, rand() * 2 + 0.8]);
		const options = { maxDepth: 2, minSamplesLeaf: 5 };
		const plain = new DecisionTreeClassifier(options).fitInternal(X, y);
		const weighted = new DecisionTreeClassifier({
			...options,
			classWeight: 'balanced'
		}).fitInternal(X, y);
		const recall = (tree: DecisionTreeClassifier) =>
			tree.predict(holdout).filter((label) => label === 'minority').length / holdout.length;
		expect(recall(plain)).toBeLessThan(1);
		expect(recall(weighted)).toBeGreaterThan(recall(plain));
		const unit = new DecisionTreeClassifier({
			...options,
			classWeight: { majority: 1 }
		}).fitInternal(X, y);
		expectSameStructure(unit.tree_, plain.tree_);
		expect(Array.from(unit.featureImportances_)).toEqual(Array.from(plain.featureImportances_));
		const stats = weighted.tree_;
		for (let node = 0; node < stats.nodeCount; node++) {
			expect(stats.weightedClassCounts[node * 2]).toBe(
				stats.classCounts[node * 2]! * (100 / 180)
			);
			expect(stats.weightedClassCounts[node * 2 + 1]).toBe(
				stats.classCounts[node * 2 + 1]! * 5
			);
		}
		const restored = DecisionTreeClassifier.fromJSON(weighted.toJSON());
		expectSameStructure(restored.tree_, weighted.tree_);
		expect(restored.predict(holdout)).toEqual(weighted.predict(holdout));
		expect(restored.costComplexityPruningPath()).toEqual(weighted.costComplexityPruningPath());
		const leaves = weighted.apply(holdout);
		const proba = weighted.predictProba(holdout);
		for (let row = 0; row < holdout.length; row++) {
			const node = leaves[row]!;
			for (let c = 0; c < 2; c++)
				expect(Number(proba.get([row, c]))).toBe(
					stats.weightedClassCounts[node * 2 + c]! / stats.weightedNodeSamples[node]!
				);
		}
		expect(() =>
			new DecisionTreeClassifier({ classWeight: { missing: 2 } }).fitInternal(X, y)
		).toThrow('unknown class label');
	});

	test('legacy classifier state derives unit weights and reports missing pruning statistics', () => {
		const tree = new DecisionTreeClassifier().fitInternal([[0], [1], [2]], ['a', 'b', 'b']);
		expect(() => new DecisionTreeClassifier().costComplexityPruningPath()).toThrow(
			'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
		);
		const state = JSON.parse(JSON.stringify(tree.toJSON())) as {
			root: Record<string, unknown>;
		};
		const legacy = DecisionTreeClassifier.fromJSON(state);
		expect(Array.from(legacy.tree_.weightedNodeSamples)).toEqual(
			Array.from(legacy.tree_.nodeSamples)
		);
		const strip = (node: Record<string, unknown>): void => {
			delete node.samples;
			delete node.classCounts;
			delete node.impurity;
			if (node.left) strip(node.left as Record<string, unknown>);
			if (node.right) strip(node.right as Record<string, unknown>);
		};
		strip(state.root);
		const missing = DecisionTreeClassifier.fromJSON(state);
		expect(() => missing.costComplexityPruningPath()).toThrow(
			'This DecisionTreeClassifier state lacks node statistics (it was saved before they were recorded). Refit the model to use costComplexityPruningPath().'
		);
		expect(() => missing.tree_).toThrow(
			'This DecisionTreeClassifier state lacks node statistics (it was saved before they were recorded). Refit the model to use tree_ and featureImportances_.'
		);
	});

	test('extreme weighted fits and hydration preserve finite statistics or fail safely', () => {
		for (const [X, y, weights] of [
			[[[0], [1]], ['a', 'a'], { a: 1e308 }],
			[[[0], [1]], ['a', 'b'], { a: 1e308, b: 1e308 }]
		] as const)
			expect(() =>
				new DecisionTreeClassifier({ classWeight: weights }).fitInternal(X, y)
			).toThrow(expect.objectContaining({ code: 'numerical-failure' }));
		const X = [
				[0, 0],
				[0, 1],
				[1, 0],
				[1, 1]
			],
			y = ['a', 'b', 'c', 'd'];
		const options = {
			criterion: 'entropy' as const,
			classWeight: { a: 4e307, b: 4e307, c: 4e307, d: 4e307 }
		};
		const tree = new DecisionTreeClassifier(options).fitInternal(X, y);
		expect(tree.tree_.weightedNodeSamples[0]).toBe(1.6e308);
		expect(Array.from(tree.featureImportances_)).toEqual([0.5, 0.5]);
		const restored = DecisionTreeClassifier.fromJSON(tree.toJSON());
		expect(Array.from(restored.featureImportances_)).toEqual([0.5, 0.5]);
		expect(
			Array.from(
				new DecisionTreeClassifier({
					...options,
					maxDepth: 1,
					minImpurityDecrease: 10
				}).fitInternal(X, y).featureImportances_
			)
		).toEqual([0, 0]);
		const ratios = new DecisionTreeClassifier({
			classWeight: { a: Number.MIN_VALUE, b: 1e308 }
		}).fitInternal([[0], [1]], ['a', 'b']);
		expect(
			Array.from(
				ratios
					.predictProba([[0], [1]])
					.toArray()
					.flat() as number[]
			).every(Number.isFinite)
		).toBe(true);
		expect(
			Array.from(ratios.costComplexityPruningPath().impurities).every(Number.isFinite)
		).toBe(true);
		const restoredRatios = DecisionTreeClassifier.fromJSON(ratios.toJSON());
		expect(restoredRatios.predictProba([[0], [1]]).toArray()).toEqual(
			ratios.predictProba([[0], [1]]).toArray()
		);
		expect(restoredRatios.costComplexityPruningPath()).toEqual(
			ratios.costComplexityPruningPath()
		);
		const state = tree.toJSON();
		for (const classWeights of [
			[0, 1, 1, 1],
			[NaN, 1, 1, 1],
			[1e308, 1e308, 1, 1]
		]) {
			expect(() => DecisionTreeClassifier.fromJSON({ ...state, classWeights })).toThrow(
				expect.objectContaining({ code: 'invalid-request' })
			);
		}
	});
	test('classifies non-linear XOR dataset with 100% accuracy', async () => {
		const X = [
			[0, 0],
			[0, 1],
			[1, 0],
			[1, 1]
		];
		const y = ['zero', 'one', 'one', 'zero'];

		const clf = await trainClassifier(X, y, { maxDepth: 2, criterion: 'gini' });

		const preds = clf.predict(X);
		expect(preds).toEqual(y);
		expect(clf.score(X, y)).toBe(1.0);
	});

	test('trains on Fisher Iris benchmark with high test accuracy', async () => {
		const iris = loadIris();
		const { XTrain, XTest, yTrain, yTest } = trainTestSplit(iris.data, iris.targetLabels, {
			testSize: 0.2,
			randomState: 42
		});

		const clf = await trainClassifier(XTrain, yTrain, { criterion: 'entropy', maxDepth: 5 });

		const trainAcc = clf.score(XTrain, yTrain);
		const testAcc = clf.score(XTest, yTest);

		expect(trainAcc).toBeGreaterThan(0.95);
		expect(testAcc).toBeGreaterThan(0.9);
	});

	test('predictProba returns valid probability distributions', async () => {
		const iris = loadIris();
		const clf = await trainClassifier(iris.data, iris.targetLabels, { maxDepth: 3 });

		const proba = clf.predictProba(iris.data);
		const nSamples = iris.data.shape[0]!;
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
			expect(rowSum).toBeCloseTo(1.0, 5);
		}
	});

	test('respects maxDepth constraint (decision stump)', async () => {
		const iris = loadIris();
		const stump = await trainClassifier(iris.data, iris.targetLabels, { maxDepth: 1 });

		expect(stump.maxDepth_).toBeLessThanOrEqual(1);
	});

	test('fits a one-class dataset as a prediction stump', async () => {
		const stump = await trainClassifier([[0], [1], [2]], ['only', 'only', 'only']);

		expect(stump.nodeCount_).toBe(1);
		expect(stump.predict([[3], [4]])).toEqual(['only', 'only']);
		expect(Number(stump.predictProba([[3]]).get([0, 0]))).toBeCloseTo(1, 12);
	});

	test('validates hyperparameter boundaries', () => {
		expect(() => new DecisionTreeClassifier({ maxDepth: 0 })).toThrow();
		expect(() => new DecisionTreeClassifier({ minSamplesSplit: 1 })).toThrow();
		expect(() => new DecisionTreeClassifier({ minSamplesLeaf: 0 })).toThrow();
		expect(() => new DecisionTreeClassifier({ minImpurityDecrease: -0.1 })).toThrow();
	});

	test('throws descriptive errors on unfitted prediction and dimension mismatch', async () => {
		const clf = new DecisionTreeClassifier();
		expect(() => clf.predict([[1, 2]])).toThrow();
		expect(() => clf.predictProba([[1, 2]])).toThrow();

		const fitted = await trainClassifier(
			[
				[1, 2],
				[3, 4]
			],
			['A', 'B']
		);
		expect(() => fitted.predict([[1, 2, 3]])).toThrow();
	});

	test('serializes to JSON and roundtrips with fromJSON()', async () => {
		const iris = loadIris();
		const clf = await trainClassifier(iris.data, iris.targetLabels, { maxDepth: 3 });

		const json = clf.toJSON();
		const restored = DecisionTreeClassifier.fromJSON(json);

		const sample = iris.data.slice('0:10');
		const origPreds = clf.predict(sample);
		const restoredPreds = restored.predict(sample);

		expect(restoredPreds).toEqual(origPreds);

		const origProba = clf.predictProba(sample);
		const restoredProba = restored.predictProba(sample);

		for (let i = 0; i < 10; i++) {
			for (let c = 0; c < clf.classes_.length; c++) {
				expect(Number(restoredProba.get([i, c]))).toBeCloseTo(
					Number(origProba.get([i, c])),
					5
				);
			}
		}
	});

	describe('node statistics', () => {
		interface StatNode {
			isLeaf: boolean;
			samples?: number;
			classCounts?: number[];
			impurity?: number;
			featureIndex?: number;
			threshold?: number;
			probabilities?: number[];
			left?: StatNode;
			right?: StatNode;
		}
		const rootOf = (model: DecisionTreeClassifier): StatNode =>
			(model.toJSON() as { root: StatNode }).root;

		// Small-integer fixture: every midpoint threshold is exact. A python enumeration of every
		// candidate split at every internal node (gini and base-2 entropy, which log_loss shares)
		// gave a gap of at least 0.15 between the best gain and the runner-up, far above rounding.
		// Best split, gain and gap to the runner-up per internal node (pre-order):
		//   gini:    root x0<=5.5 0.2639 gap 0.1667; left x1<=6 0.2500 gap 0.1500;
		//            left-left x1<=1.5 0.3750 gap 0.2500; right x1<=0.5 0.2778 gap 0.1667.
		//   entropy: root x0<=5.5 0.7296 gap 0.4454; left x1<=6 0.4591 gap 0.2683;
		//            left-left x1<=1.5 0.8113 gap 0.5000; right x1<=0.5 0.6500 gap 0.3333.
		const rows: Array<[number, number, number]> = [
			[5, 7, 2],
			[6, 6, 1],
			[2, 2, 0],
			[9, 5, 1],
			[6, 1, 1],
			[9, 0, 0],
			[9, 4, 1],
			[5, 2, 0],
			[4, 8, 2],
			[6, 8, 1],
			[4, 5, 0],
			[5, 1, 2]
		];
		const X = rows.map(([a, b]) => [a, b]);
		const y = rows.map(([, , label]) => label);

		function expectSameTree(a: StatNode, b: StatNode): void {
			expect(a.isLeaf).toBe(b.isLeaf);
			expect(a.samples).toBe(b.samples);
			expect(a.classCounts).toEqual(b.classCounts!);
			expect(a.impurity === b.impurity).toBe(true);
			expect(a.featureIndex).toBe(b.featureIndex);
			expect(a.threshold === b.threshold).toBe(true);
			if (!a.isLeaf) {
				expectSameTree(a.left!, b.left!);
				expectSameTree(a.right!, b.right!);
			}
		}

		function walk(node: StatNode, visit: (node: StatNode) => void): void {
			visit(node);
			if (!node.isLeaf) {
				walk(node.left!, visit);
				walk(node.right!, visit);
			}
		}

		function walkCount(root: StatNode): number {
			let count = 0;
			walk(root, () => (count += 1));
			return count;
		}

		for (const criterion of ['gini', 'entropy', 'log_loss'] as const) {
			test(`worker and direct fits record identical statistics for ${criterion}`, async () => {
				const worker = await trainClassifier(X, y, { criterion });
				const direct = new DecisionTreeClassifier({ criterion }).fitInternal(X, y);
				expectSameTree(rootOf(worker), rootOf(direct));
				expect(worker.nodeCount_).toBe(direct.nodeCount_);
				expect(worker.maxDepth_).toBe(direct.maxDepth_);
			});
		}

		test('root counts, child sums and leaf probabilities are consistent', async () => {
			const iris = loadIris();
			const split = trainTestSplit(iris.data, iris.targetLabels, {
				testSize: 0.2,
				randomState: 42
			});
			const worker = await trainClassifier(split.XTrain, split.yTrain);
			const direct = new DecisionTreeClassifier().fitInternal(split.XTrain, split.yTrain);
			for (const model of [worker, direct]) {
				const root = rootOf(model);
				const expected = model.classes_.map(
					(label) => split.yTrain.filter((value) => value === label).length
				);
				expect(root.classCounts).toEqual(expected);
				expect(root.samples).toBe(split.yTrain.length);
				walk(root, (node) => {
					expect(node.classCounts!.reduce((a, b) => a + b, 0)).toBe(node.samples!);
					if (node.isLeaf) {
						node.classCounts!.forEach((count, c) =>
							expect(count / node.samples!).toBe(node.probabilities![c]!)
						);
					} else {
						expect(node.left!.samples! + node.right!.samples!).toBe(node.samples!);
						node.classCounts!.forEach((count, c) =>
							expect(node.left!.classCounts![c]! + node.right!.classCounts![c]!).toBe(
								count
							)
						);
					}
				});
			}
		});

		test('node counts and predictions are unchanged by recording statistics', async () => {
			const worker = await trainClassifier(X, y);
			const direct = new DecisionTreeClassifier().fitInternal(X, y);
			expect(worker.predict(X)).toEqual(y);
			expect(direct.predict(X)).toEqual(y);
			expect(worker.nodeCount_).toBe(walkCount(rootOf(worker)));
			expect(direct.nodeCount_).toBe(walkCount(rootOf(direct)));
		});

		test('a state without node statistics still hydrates and predicts', async () => {
			const fitted = await trainClassifier(X, y);
			const state = JSON.parse(JSON.stringify(fitted.toJSON())) as { root: StatNode };
			walk(state.root, (node) => {
				delete node.samples;
				delete node.classCounts;
				delete node.impurity;
			});
			const legacy = DecisionTreeClassifier.fromJSON(
				state as unknown as Record<string, unknown>
			);
			expect(legacy.predict(X)).toEqual(fitted.predict(X));
			expect(legacy.predictProba(X).toArray()).toEqual(fitted.predictProba(X).toArray());
		});
	});

	describe('inspection API', () => {
		const NOT_FITTED = 'Model has not been trained yet.';

		async function irisTree(): Promise<{
			model: DecisionTreeClassifier;
			X: number[][];
			y: ClassificationLabel[];
		}> {
			const iris = loadIris();
			const split = trainTestSplit(iris.data, iris.targetLabels, {
				testSize: 0.2,
				randomState: 42
			});
			const X = split.XTrain.toArray() as number[][];
			const y = [...split.yTrain];
			return { model: await trainClassifier(X, y), X, y };
		}

		test('structure arrays are consistent with training counts', async () => {
			const { model, y } = await irisTree();
			const tree = model.tree_;
			const K = tree.classes.length;
			expect(tree.nodeCount).toBe(model.nodeCount_);
			expect(tree.childrenLeft.length).toBe(tree.nodeCount);
			expect(tree.classCounts.length).toBe(tree.nodeCount * K);
			let leaves = 0;
			const leafTotals = new Array<number>(K).fill(0);
			for (let node = 0; node < tree.nodeCount; node++) {
				let rowTotal = 0;
				for (let c = 0; c < K; c++) rowTotal += tree.classCounts[node * K + c]!;
				expect(rowTotal).toBe(tree.nodeSamples[node]!);
				if (tree.feature[node] === -1) {
					leaves += 1;
					expect(tree.childrenLeft[node]).toBe(-1);
					expect(tree.childrenRight[node]).toBe(-1);
					expect(Number.isNaN(tree.threshold[node]!)).toBe(true);
					for (let c = 0; c < K; c++) leafTotals[c]! += tree.classCounts[node * K + c]!;
				} else {
					const left = tree.childrenLeft[node]!;
					const right = tree.childrenRight[node]!;
					expect(left).toBeGreaterThan(node);
					expect(right).toBeGreaterThan(left);
					expect(tree.nodeSamples[node]).toBe(
						tree.nodeSamples[left]! + tree.nodeSamples[right]!
					);
					expect(tree.depth[left]).toBe(tree.depth[node]! + 1);
				}
			}
			expect(model.nLeaves_).toBe(leaves);
			expect(tree.nodeCount - model.nLeaves_).toBe(
				Array.from(tree.feature).filter((f) => f >= 0).length
			);
			expect(leafTotals).toEqual(
				model.classes_.map((label) => y.filter((value) => value === label).length)
			);
			expect(Math.max(...tree.depth)).toBe(model.maxDepth_);
		});

		test('apply and decisionPath follow thresholds and agree with prediction', async () => {
			const { model, X } = await irisTree();
			const tree = model.tree_;
			const K = tree.classes.length;
			const rows = [...X.slice(0, 20), [Number.NaN, 3, 1.5, 0.3]];
			const leaves = model.apply(rows);
			const { indptr, indices } = model.decisionPath(rows);
			const labels = model.predict(rows);
			const proba = model.predictProba(rows);
			expect(indptr.length).toBe(rows.length + 1);
			expect(indptr[0]).toBe(0);
			rows.forEach((row, i) => {
				const path = Array.from(indices.subarray(indptr[i]!, indptr[i + 1]!));
				expect(path[0]).toBe(0);
				expect(path[path.length - 1]).toBe(leaves[i]!);
				expect(path.length).toBe(tree.depth[leaves[i]!]! + 1);
				for (let k = 1; k < path.length; k++)
					expect(path[k]!).toBeGreaterThan(path[k - 1]!);
				let node = 0;
				const walked = [0];
				while (tree.feature[node]! >= 0) {
					node =
						row[tree.feature[node]!]! <= tree.threshold[node]!
							? tree.childrenLeft[node]!
							: tree.childrenRight[node]!;
					walked.push(node);
				}
				expect(walked).toEqual(path);
				const counts = Array.from(
					tree.classCounts.subarray(leaves[i]! * K, leaves[i]! * K + K)
				);
				const total = counts.reduce((a, b) => a + b, 0);
				counts.forEach((count, c) => expect(Number(proba.get([i, c]))).toBe(count / total));
				expect(labels[i]).toBe(tree.classes[counts.indexOf(Math.max(...counts))]);
			});
		});

		test('feature importances match a hand-computed fixture', async () => {
			// Root counts [3, 1, 2], gini 22/36. Split on feature 0 gives children [3,0,0] and [0,1,2]
			// (gini 0 and 4/9); the second node splits on feature 1 into pure children.
			// Feature 0: (6 * 22/36 - 0 - 3 * 4/9) / 6 = 7/18. Feature 1: (3 * 4/9) / 6 = 2/9 = 4/18.
			// Normalised: 7/11 and 4/11.
			const X = [
				[0, 0],
				[0, 0],
				[0, 0],
				[5, 0],
				[5, 9],
				[5, 9]
			];
			const y = [0, 0, 0, 1, 2, 2];
			for (const model of [
				await trainClassifier(X, y),
				new DecisionTreeClassifier().fitInternal(X, y)
			]) {
				const importances = model.featureImportances_;
				expect(importances.length).toBe(2);
				expect(Math.abs(importances[0]! - 7 / 11)).toBeLessThan(1e-12);
				expect(Math.abs(importances[1]! - 4 / 11)).toBeLessThan(1e-12);
				expect(Math.abs(importances[0]! + importances[1]! - 1)).toBeLessThan(1e-12);
			}
		});

		test('an unused feature has zero importance and a single-leaf tree returns zeros', async () => {
			const model = await trainClassifier(
				[
					[0, 5],
					[1, 5],
					[2, 5],
					[3, 5]
				],
				[0, 0, 1, 1]
			);
			expect(Array.from(model.featureImportances_)).toEqual([1, 0]);
			const stump = await trainClassifier([[1], [2], [3]], ['a', 'a', 'a']);
			expect(model.nLeaves_).toBe(2);
			expect(stump.nLeaves_).toBe(1);
			expect(Array.from(stump.featureImportances_)).toEqual([0]);
			const noSplit = await trainClassifier(
				[
					[0, 5],
					[1, 5],
					[2, 5],
					[3, 5]
				],
				[0, 0, 1, 1],
				{ minImpurityDecrease: 10 }
			);
			expect(Array.from(noSplit.featureImportances_)).toEqual([0, 0]);
		});

		test('getters return independent copies and errors follow prediction', async () => {
			const { model, X } = await irisTree();
			const first = model.tree_;
			first.nodeSamples[0] = 0;
			first.childrenLeft[0] = 99;
			expect(model.tree_.nodeSamples[0]).toBe(X.length);
			const importances = model.featureImportances_;
			importances[0] = 42;
			expect(model.featureImportances_[0]).not.toBe(42);

			expect(() => model.apply([[1, 2]])).toThrow(
				`X has 2 features, but DecisionTreeClassifier is expecting 4 features.`
			);
			expect(() => model.decisionPath([[1, 2]])).toThrow(
				`X has 2 features, but DecisionTreeClassifier is expecting 4 features.`
			);
			const unfitted = new DecisionTreeClassifier();
			expect(() => unfitted.apply([[1]])).toThrow(NOT_FITTED);
			expect(() => unfitted.tree_).toThrow(NOT_FITTED);
			expect(() => unfitted.featureImportances_).toThrow(NOT_FITTED);
			expect(() => unfitted.nLeaves_).toThrow(NOT_FITTED);
		});

		test('a legacy state supports apply but not tree_ or feature importances', async () => {
			const { model, X } = await irisTree();
			const state = JSON.parse(JSON.stringify(model.toJSON())) as {
				root: Record<string, unknown>;
			};
			const strip = (node: Record<string, unknown>): void => {
				delete node.samples;
				delete node.classCounts;
				delete node.impurity;
				if (node.left) strip(node.left as Record<string, unknown>);
				if (node.right) strip(node.right as Record<string, unknown>);
			};
			strip(state.root);
			const legacy = DecisionTreeClassifier.fromJSON(
				state as unknown as Record<string, unknown>
			);
			expect(Array.from(legacy.apply(X))).toEqual(Array.from(model.apply(X)));
			expect(legacy.nLeaves_).toBe(model.nLeaves_);
			expect(() => legacy.tree_).toThrow('lacks node statistics');
			expect(() => legacy.featureImportances_).toThrow('lacks node statistics');
		});
	});
});
