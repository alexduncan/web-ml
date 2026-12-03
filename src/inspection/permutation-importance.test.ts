import 'fake-indexeddb/auto';
import { describe, expect, spyOn, test } from 'bun:test';
import { array } from 'numpy-ts/core';
import { permutationImportance } from './permutation-importance';
import { MLPRegressor } from '../models/neural-networks/mlp-regressor';
import { DecisionTreeClassifier } from '../models/trees/decision-tree-classifier';
import { DecisionTreeRegressor } from '../models/trees/decision-tree-regressor';
import { GaussianNB } from '../models/bayesian/gaussian-nb';
import { SVC } from '../models/support-vector-machines/support-vector-classifier';
import { balancedAccuracyScore, logLoss } from '../metrics/classification';
import { rocAucScore } from '../metrics/ranking';
import { selectSingleLabelScore } from '../metrics/scorers';
import { createTrainingClient } from '../training/training-client';
import { ArrayDatasetProvider } from '../training/DatasetProvider';
import { createRandom, shuffle } from '../training/partitions';
import { encodeTabularFeatures, fitTabularPreprocessor } from '../training/tabular-preprocessing';
import type { MatrixLike, NumericTensor, Regressor } from '../types';

function lcg(seed: number): () => number {
	let state = seed;
	return () => {
		state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
		return state / 0x1_0000_0000;
	};
}

/** Column 0 decides the label; column 1 is constant; column 2 is unrelated noise. */
function classificationData(count = 40) {
	const random = lcg(5);
	const features: number[][] = [];
	const targets: string[] = [];
	for (let i = 0; i < count; i += 1) {
		const informative = i < count / 2 ? random() : 2 + random();
		features.push([informative, 7, random()]);
		targets.push(i < count / 2 ? 'a' : 'b');
	}
	return { features, targets };
}

function regressionData(count = 40) {
	const random = lcg(9);
	const features: number[][] = [];
	const targets: number[] = [];
	for (let i = 0; i < count; i += 1) {
		const x = random() * 4;
		features.push([x, 3, random()]);
		targets.push(2 * x);
	}
	return { features, targets };
}

function fitTree() {
	const { features, targets } = classificationData();
	return {
		model: new DecisionTreeClassifier().fitInternal(features, targets),
		features,
		targets
	};
}

/** A regressor whose prediction is column 1, used to observe the permutations applied. */
function columnRegressor(seen: number[][] = []): Regressor {
	return {
		predict: (X: MatrixLike) => {
			const rows = X as readonly (readonly number[])[];
			seen.push(rows.map((row) => row[1]!));
			return array(rows.map((row) => row[1]!)) as unknown as NumericTensor;
		},
		score: () => 0,
		toJSON: () => ({}),
		getParams: () => ({})
	};
}

describe('permutationImportance', () => {
	test('disposes every probability tensor, including after a read failure', async () => {
		const features = [[0], [1], [2], [3]],
			targets = ['a', 'a', 'b', 'b'];
		const model = new GaussianNB().fitInternal(features, targets);
		const original = model.predictProba;
		const disposals: ReturnType<typeof spyOn>[] = [];
		let fail = false;
		const predict = spyOn(model, 'predictProba').mockImplementation(function (x) {
			const tensor = original.call(this, x);
			const raw = (tensor as unknown as { _raw: typeof tensor })._raw ?? tensor;
			disposals.push(spyOn(raw, 'dispose'));
			if (fail)
				spyOn(raw, 'iget').mockImplementation(() => {
					throw new Error('read failed');
				});
			return tensor;
		});
		try {
			await permutationImportance(
				model,
				{ features, targets },
				{ scoring: 'log-loss', nRepeats: 2 }
			);
			expect(disposals).toHaveLength(3);
			for (const dispose of disposals) expect(dispose).toHaveBeenCalledTimes(1);
			fail = true;
			await expect(
				permutationImportance(
					model,
					{ features, targets },
					{ scoring: 'log-loss', nRepeats: 2 }
				)
			).rejects.toThrow("Scoring 'log-loss' is unavailable: read failed.");
			expect(disposals).toHaveLength(4);
			expect(disposals[3]).toHaveBeenCalledTimes(1);
		} finally {
			predict.mockRestore();
		}
	});
	test('scores balanced accuracy and log loss with direction-aware importances', async () => {
		const source = classificationData();
		const features = [...source.features.slice(0, 20), ...source.features.slice(20, 25)];
		const targets = [...source.targets.slice(0, 20), ...source.targets.slice(20, 25)];
		const model = new DecisionTreeClassifier().fitInternal(features, targets);
		const data = { features, targets };
		const alias = await permutationImportance(model, data, {
			scoring: 'balanced-accuracy',
			randomState: 7,
			nRepeats: 3
		});
		const canonical = await permutationImportance(model, data, {
			scoring: 'recall-macro',
			randomState: 7,
			nRepeats: 3
		});
		expect(alias.baselineScore).toBeCloseTo(
			balancedAccuracyScore(targets, model.predict(features)),
			12
		);
		expect(alias.importances).toEqual(canonical.importances);
		const loss = await permutationImportance(model, data, {
			scoring: 'log-loss',
			randomState: 7,
			nRepeats: 3
		});
		expect(loss.importancesMean[0]!).toBeGreaterThanOrEqual(0);
		expect(loss.importancesMean[1]).toBe(0);
	});
	test('aligns fitted probability columns and rejects incomplete axes before prediction', async () => {
		const features = [[0], [0.3], [3], [3.4], [7], [7.5]];
		const targets = ['c', 'c', 'a', 'a', 'b', 'b'];
		const model = new GaussianNB().fitInternal(features, targets);
		expect(model.classes_).toEqual(['a', 'b', 'c']);
		const p = model.predictProba(features);
		try {
			const values = Float64Array.from({ length: p.size }, (_, i) => Number(p.iget(i)));
			const rows = features.map((_, i) =>
				Array.from({ length: 3 }, (_, j) => values[i * 3 + j]!)
			);
			const options = { classLabels: ['c', 'a', 'b', 'd'], nRepeats: 1 };
			const loss = await permutationImportance(
				model,
				{ features, targets },
				{ ...options, scoring: 'log-loss' }
			);
			const auc = await permutationImportance(
				model,
				{ features, targets },
				{ ...options, scoring: 'roc-auc' }
			);
			expect(loss.baselineScore).toBeCloseTo(
				logLoss(targets, rows, { labels: [...model.classes_] }),
				12
			);
			expect(auc.baselineScore).toBeCloseTo(
				rocAucScore(targets, values, { labels: [...model.classes_] }),
				12
			);
		} finally {
			p.dispose();
		}
		const predict = spyOn(model, 'predict');
		try {
			await expect(
				permutationImportance(
					model,
					{ features, targets },
					{ scoring: 'log-loss', classLabels: ['a', 'b'] }
				)
			).rejects.toThrow("classLabels must contain every fitted class; 'c' is missing.");
			await expect(
				permutationImportance(
					model,
					{ features, targets: ['e', ...targets.slice(1)] },
					{ scoring: 'balanced-accuracy', classLabels: ['c', 'a', 'b', 'd'] }
				)
			).rejects.toThrow("Target label 'e' is not in the class axis.");
			await expect(
				permutationImportance(
					model,
					{ features, targets },
					{ scoring: 'precision', classLabels: ['a', 'b', 'c'] }
				)
			).rejects.toBeInstanceOf(RangeError);
			expect(predict).not.toHaveBeenCalled();
		} finally {
			predict.mockRestore();
		}
	});
	test('uses correctly oriented SVC margins and rejects unavailable probabilities before prediction', async () => {
		const features = Float64Array.from([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]);
		const encoded = Float64Array.from([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]);
		const model = (
			await createTrainingClient().train({
				algorithm: 'support-vector-classifier',
				data: new ArrayDatasetProvider(12, 1, 1, features, encoded),
				classLabels: ['neg', 'pos'],
				options: { kernel: 'linear' }
			}).result
		).model;
		const rows = Array.from(features, (value) => [value]);
		const targets = Array.from(encoded, (value) => (value ? 'pos' : 'neg'));
		try {
			const proba = spyOn(SVC.prototype, 'predictProba');
			const predict = spyOn(model, 'predict');
			try {
				for (const scoring of ['log-loss', 'brier-score'] as const)
					await expect(
						permutationImportance(model, { features: rows, targets }, { scoring })
					).rejects.toThrow(
						`Scoring '${scoring}' requires class probabilities, which this model does not provide.`
					);
				await expect(
					permutationImportance(
						model,
						{ features: rows, targets },
						{ scoring: 'roc-auc', classLabels: ['neg', 'pos', 'other'] }
					)
				).rejects.toThrow(
					"Scoring 'roc-auc' requires class probabilities, which this model does not provide."
				);
				expect(predict).not.toHaveBeenCalled();
				const result = await permutationImportance(
					model,
					{ features: rows, targets },
					{ scoring: 'roc-auc', classLabels: ['neg', 'pos'], nRepeats: 1 }
				);
				const expected = selectSingleLabelScore({
					scoring: 'roc-auc',
					classes: ['neg', 'pos'],
					truth: targets,
					predicted: model.predict(rows),
					scores: model.binaryDecisionScores(rows, 'pos'),
					positiveLabel: 'pos'
				});
				expect(result.baselineScore).toBeGreaterThan(0.9);
				expect(result.baselineScore).toBeCloseTo(expected, 12);
				expect(proba).not.toHaveBeenCalled();
			} finally {
				predict.mockRestore();
				proba.mockRestore();
			}
		} finally {
			model.dispose();
		}
	});
	test('uses regression direction and reports unavailable scores', async () => {
		const { features, targets } = regressionData();
		const model = new DecisionTreeRegressor().fitInternal(features, targets);
		const mse = await permutationImportance(
			model,
			{ features, targets },
			{ scoring: 'mean-squared-error', nRepeats: 2, randomState: 1 }
		);
		const mae = await permutationImportance(
			model,
			{ features, targets },
			{ scoring: 'mean-absolute-error', nRepeats: 2, randomState: 1 }
		);
		expect(mse.importancesMean[0]!).toBeGreaterThan(0);
		expect(mae.importancesMean[0]!).toBeGreaterThan(0);
		expect(mae.importancesMean[1]).toBe(0);
		await expect(
			permutationImportance(
				model,
				{ features, targets: targets.map(() => -1) },
				{ scoring: 'mean-squared-log-error' }
			)
		).rejects.toThrow("Scoring 'mean-squared-log-error' requires non-negative targets.");
		await expect(
			permutationImportance(
				model,
				{ features, targets: targets.map(() => 0) },
				{ scoring: 'mean-absolute-percentage-error' }
			)
		).rejects.toThrow(
			"Scoring 'mean-absolute-percentage-error' is unavailable: all-targets-zero."
		);
	});
	test('equal inputs and randomState give identical results', async () => {
		const { model, features, targets } = fitTree();
		const options = { scoring: 'accuracy', nRepeats: 4, randomState: 3 } as const;
		const first = await permutationImportance(model, { features, targets }, options);
		const second = await permutationImportance(model, { features, targets }, options);
		expect(Array.from(second.importances)).toEqual(Array.from(first.importances));
		expect(second.baselineScore).toBe(first.baselineScore);
		const other = await permutationImportance(
			model,
			{ features, targets },
			{
				...options,
				randomState: 4
			}
		);
		expect(Array.from(other.importances)).not.toEqual(Array.from(first.importances));
	});

	test('each column draws from its own seeded stream independent of other columns', async () => {
		const features = [
			[0, 1, 5],
			[0, 2, 6],
			[0, 3, 7],
			[0, 4, 8],
			[0, 5, 9]
		];
		const targets = [1, 2, 3, 4, 5];
		const seen: number[][] = [];
		const nRepeats = 3;
		const randomState = 11;
		const result = await permutationImportance(
			columnRegressor(seen),
			{ features, targets },
			{ scoring: 'mean-squared-error', nRepeats, randomState }
		);
		// call 0 is the baseline, then 3 columns x 3 repeats in ascending column order
		expect(seen.length).toBe(1 + 3 * nRepeats);
		for (let repeat = 0; repeat < nRepeats; repeat += 1) {
			const random = createRandom(((randomState | 0) ^ Math.imul(1 + 1, 0x9e3779b9)) | 0);
			let expectedOrder: number[] = [];
			for (let r = 0; r <= repeat; r += 1) {
				expectedOrder = [0, 1, 2, 3, 4];
				shuffle(expectedOrder, random);
			}
			const column = 1;
			const call = 1 + column * nRepeats + repeat;
			expect(seen[call]).toEqual(expectedOrder.map((row) => features[row]![1]!));
		}
		// importance = permuted - baseline for MSE; only column 1 influences predictions
		expect(result.baselineScore).toBe(0);
		for (const column of [0, 2]) {
			for (let r = 0; r < nRepeats; r += 1)
				expect(result.importances[column * nRepeats + r]).toBe(0);
		}
		expect(result.importancesMean[1]!).toBeGreaterThan(0);
	});

	test('a constant column and an unused column have importance exactly 0; the informative one is positive', async () => {
		const { model, features, targets } = fitTree();
		expect(Array.from(model.featureImportances_)[2]).toBe(0);
		for (const scoring of ['accuracy', 'f1'] as const) {
			const result = await permutationImportance(
				model,
				{ features, targets },
				{
					scoring,
					nRepeats: 6,
					randomState: 2
				}
			);
			for (let r = 0; r < 6; r += 1) {
				expect(result.importances[1 * 6 + r]).toBe(0);
				expect(result.importances[2 * 6 + r]).toBe(0);
			}
			expect(result.importancesMean[0]!).toBeGreaterThan(0);
		}
		const regression = regressionData();
		const tree = new DecisionTreeRegressor().fitInternal(
			regression.features,
			regression.targets
		);
		for (const scoring of ['r2', 'mean-squared-error'] as const) {
			const result = await permutationImportance(tree, regression, {
				scoring,
				nRepeats: 4,
				randomState: 1
			});
			expect(result.importancesMean[0]!).toBeGreaterThan(0);
			expect(result.importancesMean[1]).toBe(0);
		}
	});

	test('mean and population standard deviation match the raw drops', async () => {
		const { model, features, targets } = fitTree();
		const nRepeats = 5;
		const result = await permutationImportance(
			model,
			{ features, targets },
			{
				scoring: 'accuracy',
				nRepeats,
				randomState: 8
			}
		);
		expect(result.featureCount).toBe(3);
		expect(result.importances.length).toBe(3 * nRepeats);
		for (let column = 0; column < 3; column += 1) {
			const values = Array.from(
				result.importances.subarray(column * nRepeats, (column + 1) * nRepeats)
			);
			const mean = values.reduce((a, b) => a + b, 0) / nRepeats;
			const std = Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / nRepeats);
			expect(Math.abs(result.importancesMean[column]! - mean)).toBeLessThan(1e-15);
			expect(Math.abs(result.importancesStd[column]! - std)).toBeLessThan(1e-15);
		}
	});

	test('invalid scorers, lengths and values reject with RangeError', async () => {
		const { model, features, targets } = fitTree();
		const threeClass = new DecisionTreeClassifier().fitInternal(
			[[0], [1], [2], [3], [4], [5]],
			['a', 'a', 'b', 'b', 'c', 'c']
		);
		await expect(
			permutationImportance(
				threeClass,
				{ features: [[0], [3], [5]], targets: ['a', 'b', 'c'] },
				{ scoring: 'f1' }
			)
		).rejects.toThrow(RangeError);
		await expect(
			permutationImportance(model, { features, targets }, { scoring: 'r2' })
		).rejects.toThrow(RangeError);
		const regression = regressionData();
		const tree = new DecisionTreeRegressor().fitInternal(
			regression.features,
			regression.targets
		);
		await expect(
			permutationImportance(tree, regression, { scoring: 'accuracy' })
		).rejects.toThrow(RangeError);
		await expect(
			permutationImportance(
				model,
				{ features, targets: targets.slice(1) },
				{ scoring: 'accuracy' }
			)
		).rejects.toThrow(RangeError);
		const bad = features.map((row) => [...row]);
		bad[3]![2] = Number.NaN;
		await expect(
			permutationImportance(model, { features: bad, targets }, { scoring: 'accuracy' })
		).rejects.toThrow(RangeError);
		await expect(
			permutationImportance(
				model,
				{ features, targets },
				{ scoring: 'accuracy', nRepeats: 0 }
			)
		).rejects.toThrow(RangeError);
	});

	test('a multi-output regressor rejects after one predict call and a single-output one is accepted', async () => {
		const rows = Array.from({ length: 12 }, (_, i) => [i / 4, (i % 3) / 2]);
		const twoTargets = array(rows.map(([a, b]) => [a! + b!, a! - b!]));
		const multi = new MLPRegressor({
			hiddenLayerSizes: [3],
			maxIter: 5,
			randomState: 1
		}).fitInternal(rows, twoTargets);
		let calls = 0;
		const spy = new Proxy(multi, {
			get(target, property, receiver) {
				const value = Reflect.get(target, property, receiver);
				if (property === 'predict')
					return (X: MatrixLike) => {
						calls += 1;
						return target.predict(X);
					};
				return typeof value === 'function' ? value.bind(target) : value;
			}
		});
		expect(multi.predict(rows).shape).toEqual([12, 2]);
		for (const scoring of ['r2', 'mean-squared-error'] as const) {
			calls = 0;
			await expect(
				permutationImportance(
					spy,
					{ features: rows, targets: rows.map(([a, b]) => a! + b!) },
					{ scoring }
				)
			).rejects.toThrow(RangeError);
			expect(calls).toBe(1);
		}

		const single = new MLPRegressor({
			hiddenLayerSizes: [3],
			maxIter: 20,
			randomState: 1
		}).fitInternal(
			rows,
			rows.map(([a, b]) => a! + b!)
		);
		expect(single.predict(rows).shape).toEqual([12, 1]);
		const result = await permutationImportance(
			single,
			{ features: rows, targets: rows.map(([a, b]) => a! + b!) },
			{ scoring: 'mean-squared-error', nRepeats: 2 }
		);
		expect(result.featureCount).toBe(2);
	});

	test("'f1' uses classes_[1] as the positive label by default", async () => {
		const { features, targets } = classificationData();
		const model = new DecisionTreeClassifier().fitInternal(features, targets);
		const result = await permutationImportance(
			model,
			{ features, targets },
			{
				scoring: 'f1',
				nRepeats: 1
			}
		);
		expect(result.baselineScore).toBe(1);
		// Positive label 'a' (axis override) gives the same perfect baseline but a different axis.
		const swapped = await permutationImportance(
			model,
			{ features, targets },
			{
				scoring: 'f1',
				nRepeats: 1,
				classLabels: ['b', 'a']
			}
		);
		expect(swapped.baselineScore).toBe(1);
		const numericLabels = new DecisionTreeClassifier().fitInternal(
			[[0], [1], [2], [3]],
			[0, 0, 1, 1]
		);
		const explicit = await permutationImportance(
			numericLabels,
			{ features: [[0], [1], [2], [3]], targets: [0, 0, 1, 1] },
			{ scoring: 'f1', nRepeats: 1, classLabels: [0, 1] }
		);
		expect(explicit.baselineScore).toBe(1);
	});

	test('a pre-aborted signal rejects with AbortError without predicting', async () => {
		const { model, features, targets } = fitTree();
		let calls = 0;
		const original = model.predict.bind(model);
		model.predict = ((X: MatrixLike) => {
			calls += 1;
			return original(X);
		}) as typeof model.predict;
		const controller = new AbortController();
		controller.abort();
		await expect(
			permutationImportance(
				model,
				{ features, targets },
				{ scoring: 'accuracy', signal: controller.signal }
			)
		).rejects.toMatchObject({ name: 'AbortError' });
		expect(calls).toBe(0);
	});

	test('aborting mid-run stops further predictions and leaves inputs unchanged', async () => {
		const { model, features, targets } = fitTree();
		const snapshot = JSON.stringify({ features, targets });
		const controller = new AbortController();
		let calls = 0;
		const original = model.predict.bind(model);
		model.predict = ((X: MatrixLike) => {
			calls += 1;
			if (calls === 4) controller.abort();
			return original(X);
		}) as typeof model.predict;
		await expect(
			permutationImportance(
				model,
				{ features, targets },
				{ scoring: 'accuracy', nRepeats: 5, signal: controller.signal }
			)
		).rejects.toMatchObject({ name: 'AbortError' });
		expect(calls).toBe(4);
		expect(JSON.stringify({ features, targets })).toBe(snapshot);
	});
});

describe('permutationImportance feature groups', () => {
	const features = Array.from({ length: 7 }, (_, i) => [i, 100 + i, 200 + i, 300 + i]);
	const targets = features.map((row) => row[1]!);
	const data = { features, targets };
	const options = { scoring: 'mean-squared-error', nRepeats: 3, randomState: 11 } as const;
	function recorder(seen: number[][][], column = 1, onCall?: () => void): Regressor {
		return {
			predict: (input: MatrixLike) => {
				const rows = input as readonly (readonly number[])[];
				seen.push(rows.map((row) => [...row]));
				onCall?.();
				return array(rows.map((row) => row[column]!)) as unknown as NumericTensor;
			},
			score: () => 0,
			toJSON: () => ({}),
			getParams: () => ({})
		};
	}
	test('shares each seeded permutation across a unit and preserves excluded columns', async () => {
		const seen: number[][][] = [];
		const informative = recorder(seen);
		informative.predict = (input: MatrixLike) => {
			const rows = input as readonly (readonly number[])[];
			seen.push(rows.map((row) => [...row]));
			return array(rows.map((row) => row[0]! + 2 * row[3]!)) as unknown as NumericTensor;
		};
		const expectedTargets = features.map((row) => row[0]! + 2 * row[3]!);
		const result = await permutationImportance(
			informative,
			{ features, targets: expectedTargets },
			{
				...options,
				featureGroups: [[0, 2], [3]]
			}
		);
		expect(seen).toHaveLength(7);
		expect([
			result.featureCount,
			result.groupCount,
			result.importancesMean.length,
			result.importancesStd.length,
			result.importances.length
		]).toEqual([4, 2, 2, 2, 6]);
		for (const [g, unit] of [
			[0, [0, 2]],
			[1, [3]]
		] as const) {
			const random = createRandom((11 ^ Math.imul(g + 1, 0x9e3779b9)) | 0);
			const drops: number[] = [];
			for (let r = 0; r < 3; r += 1) {
				const order = features.map((_, i) => i);
				shuffle(order, random);
				for (let c = 0; c < 4; c += 1)
					expect(seen[1 + g * 3 + r]!.map((row) => row[c])).toEqual(
						features.map((row, i) =>
							unit.includes(c as never) ? features[order[i]!]![c] : row[c]
						)
					);
				const drop =
					features.reduce((sum, row, i) => {
						const prediction =
							(g === 0 ? features[order[i]!]![0]! : row[0]!) +
							2 * (g === 1 ? features[order[i]!]![3]! : row[3]!);
						return sum + (prediction - expectedTargets[i]!) ** 2;
					}, 0) / features.length;
				drops.push(drop);
				expect(result.importances[g * 3 + r]).toBeCloseTo(drop, 12);
			}
			const mean = drops.reduce((sum, value) => sum + value, 0) / 3;
			const std = Math.sqrt(drops.reduce((sum, value) => sum + (value - mean) ** 2, 0) / 3);
			expect(result.importancesMean[g]).toBeCloseTo(mean, 12);
			expect(result.importancesStd[g]).toBeCloseTo(std, 12);
		}
	});
	test('preserves ungrouped results and selects streams by key', async () => {
		const fixture = {
			features: [
				[0, 1, 5],
				[0, 2, 6],
				[0, 3, 7],
				[0, 4, 8],
				[0, 5, 9]
			],
			targets: [1, 2, 3, 4, 5]
		};
		const originalMatrices: number[][][] = [],
			groupedMatrices: number[][][] = [];
		const original = await permutationImportance(recorder(originalMatrices), fixture, options);
		const grouped = await permutationImportance(recorder(groupedMatrices), fixture, {
			...options,
			featureGroups: [[0], [1], [2]]
		});
		const selected = await permutationImportance(columnRegressor(), fixture, {
			...options,
			featureGroups: [[1]],
			groupKeys: [1]
		});
		const selectedMatrices: number[][][] = [];
		await permutationImportance(recorder(selectedMatrices), fixture, {
			...options,
			featureGroups: [[1]]
		});
		expect(grouped).toEqual(original);
		expect(groupedMatrices).toEqual(originalMatrices);
		expect(selected.importances).toEqual(original.importances.slice(3, 6));
		const keyZero = createRandom((11 ^ Math.imul(1, 0x9e3779b9)) | 0);
		for (let r = 0; r < 3; r += 1) {
			const order = fixture.targets.map((_, i) => i);
			shuffle(order, keyZero);
			expect(selectedMatrices[1 + r]!.map((row) => row[1])).toEqual(
				order.map((i) => fixture.features[i]![1])
			);
		}
		const a: number[][][] = [],
			b: number[][][] = [];
		const plain = await permutationImportance(recorder(a), data, options);
		const singles = await permutationImportance(recorder(b), data, {
			...options,
			featureGroups: [[0], [1], [2], [3]]
		});
		expect(plain.groupCount).toBe(plain.featureCount);
		expect(b).toEqual(a);
		expect(singles).toEqual(plain);
		const keyed = await permutationImportance(recorder([]), data, {
			...options,
			featureGroups: [[1]],
			groupKeys: [1]
		});
		expect(keyed.importances).toEqual(plain.importances.slice(3, 6));
		const unkeyed: number[][][] = [];
		await permutationImportance(recorder(unkeyed), data, { ...options, featureGroups: [[1]] });
		expect(unkeyed.slice(1).map((m) => m.map((r) => r[1]! - 100))).toEqual(
			a.slice(1, 4).map((m) => m.map((r) => r[0]))
		);
		const first = await permutationImportance(recorder([]), data, {
			...options,
			featureGroups: [[0, 1]]
		});
		const reversed = await permutationImportance(recorder([]), data, {
			...options,
			featureGroups: [[1, 0]]
		});
		expect(first).toEqual(reversed);
	});
	test('keys provide matching streams independently of units, model and scorer', async () => {
		const a: number[][][] = [],
			b: number[][][] = [],
			duplicates: number[][][] = [],
			zero: number[][][] = [],
			max: number[][][] = [];
		await permutationImportance(recorder(a), data, {
			...options,
			featureGroups: [[0, 1], [2]],
			groupKeys: [7, 42]
		});
		await permutationImportance(recorder(b, 2), data, {
			...options,
			scoring: 'r2',
			featureGroups: [[3], [2], [1, 0]],
			groupKeys: [42, 99, 7]
		});
		await permutationImportance(recorder(duplicates), data, {
			...options,
			featureGroups: [[0], [2]],
			groupKeys: [7, 7]
		});
		await permutationImportance(recorder(zero), data, {
			...options,
			randomState: 0,
			featureGroups: [[0], [1]],
			groupKeys: [0, 4294967295]
		});
		await permutationImportance(recorder(max), data, {
			...options,
			featureGroups: [[0]],
			groupKeys: [4294967295]
		});
		const order = (seen: number[][][], call: number, c: number) =>
			seen[call]!.map((row) => row[c]! - 100 * c);
		const random = createRandom(11);
		for (let r = 0; r < 3; r += 1) {
			expect(order(a, 1 + r, 0)).toEqual(order(b, 7 + r, 0));
			expect(order(a, 1 + r, 1)).toEqual(order(b, 7 + r, 1));
			expect(order(a, 4 + r, 2)).toEqual(order(b, 1 + r, 3));
			expect(order(duplicates, 1 + r, 0)).toEqual(order(duplicates, 4 + r, 2));
			expect(order(zero, 1 + r, 0)).toEqual(order(zero, 4 + r, 1));
			const expected = features.map((_, i) => i);
			shuffle(expected, random);
			expect(order(max, 1 + r, 0)).toEqual(expected);
		}
		const x = createRandom(Math.imul(1, 0x9e3779b9)),
			y = createRandom(Math.imul(2, 0x9e3779b9));
		expect(Array.from({ length: 10 }, x)).not.toEqual(Array.from({ length: 10 }, y));
	});
	test('validates groups and keys before prediction or abort', async () => {
		const seen: number[][][] = [];
		const invalid: [unknown, unknown, string][] = [
			[[], undefined, 'featureGroups must be a non-empty array of column groups.'],
			[null, undefined, 'featureGroups must be a non-empty array of column groups.'],
			[[[]], undefined, 'featureGroups[0] must be a non-empty array of column indices.'],
			[[42], undefined, 'featureGroups[0] must be a non-empty array of column indices.'],
			...[
				[[0, 0]],
				[[0], [0]],
				[
					[0, 1],
					[1, 2]
				]
			].map((g): [unknown, unknown, string] => [
				g,
				undefined,
				`Column ${g[0]!.length === 2 && g.length === 2 ? 1 : 0} appears in more than one place in featureGroups.`
			]),
			...[1.5, NaN, -1, 4].map((c): [unknown, unknown, string] => [
				[[c]],
				undefined,
				'featureGroups[0][0] must be an integer column index in [0, 4).'
			]),
			[undefined, [], 'groupKeys must have one entry per permutation unit (4).'],
			[undefined, null, 'groupKeys must have one entry per permutation unit (4).'],
			...[-1, 0.5, 4294967296, NaN].map((k): [unknown, unknown, string] => [
				[[0]],
				[k],
				'groupKeys[0] must be an integer in [0, 4294967295].'
			])
		];
		const controller = new AbortController();
		controller.abort();
		for (const [groups, keys, message] of invalid) {
			const rejection = permutationImportance(recorder(seen), data, {
				...options,
				featureGroups: groups as readonly (readonly number[])[] | undefined,
				groupKeys: keys as readonly number[] | undefined,
				signal: controller.signal
			});
			await expect(rejection).rejects.toBeInstanceOf(RangeError);
			await expect(rejection).rejects.toMatchObject({ message });
			expect(seen).toHaveLength(0);
		}
		expect(seen).toHaveLength(0);
		await permutationImportance(recorder(seen), data, { ...options, groupKeys: [0, 1, 2, 3] });
	});
	test('snapshots options and aborts without mutating features', async () => {
		const groups = [[0, 2], [3]],
			keys = [7, 42],
			observed: number[][][] = [],
			expected: number[][][] = [];
		const reference = await permutationImportance(recorder(expected), data, {
			...options,
			featureGroups: groups,
			groupKeys: keys
		});
		const result = await permutationImportance(
			recorder(observed, 1, () => {
				if (observed.length === 2) {
					groups[1]![0] = 1;
					keys[1] = 99;
				}
			}),
			data,
			{ ...options, featureGroups: groups, groupKeys: keys }
		);
		expect(result).toEqual(reference);
		expect(observed).toEqual(expected);
		expect(groups).toEqual([[0, 2], [1]]);
		expect(keys).toEqual([7, 99]);
		const controller = new AbortController(),
			seen: number[][][] = [],
			snapshot = JSON.stringify(features);
		const aborted = permutationImportance(
			recorder(seen, 1, () => {
				if (seen.length === 4) controller.abort();
			}),
			data,
			{ ...options, featureGroups: [[0, 2], [3]], signal: controller.signal }
		);
		await expect(aborted).rejects.toBeInstanceOf(DOMException);
		await expect(aborted).rejects.toMatchObject({ name: 'AbortError' });
		expect(seen).toHaveLength(4);
		expect(JSON.stringify(features)).toBe(snapshot);
	});
	test('groups one-hot tensor columns for all scorer paths', async () => {
		const rows = [
			[1, 'a'],
			[2, 'b'],
			[3, 'c'],
			[4, 'a'],
			[5, 'b'],
			[6, 'c']
		] as const;
		const packed = encodeTabularFeatures(rows, [
			{ name: 'n', kind: 'numeric' },
			{ name: 'c', kind: 'categorical' }
		]);
		const fitted = fitTabularPreprocessor(packed.features, rows.length, {
			columns: packed.columns
		});
		const tensor = fitted.transform(rows);
		try {
			const matrix = rows.map((_, i) =>
				Array.from({ length: fitted.outputColumns.length }, (_, j) =>
					Number(tensor.iget(i * fitted.outputColumns.length + j))
				)
			);
			const labels = ['a', 'a', 'b', 'b', 'a', 'b'];
			const model = new DecisionTreeClassifier().fitInternal(matrix, labels);
			const bySource = new Map<number, number[]>();
			fitted.outputColumns.forEach((column, index) => {
				const group = bySource.get(column.sourceIndex);
				if (group) group.push(index);
				else bySource.set(column.sourceIndex, [index]);
			});
			const featureGroups = [...bySource.values()];
			const recorded: number[][][] = [];
			const predict = model.predict.bind(model),
				proba = model.predictProba.bind(model);
			model.predict = ((x: MatrixLike) => {
				recorded.push((x as readonly (readonly number[])[]).map((row) => [...row]));
				return predict(x);
			}) as typeof model.predict;
			model.predictProba = ((x: MatrixLike) => {
				recorded.push((x as readonly (readonly number[])[]).map((row) => [...row]));
				return proba(x);
			}) as typeof model.predictProba;
			for (const scoring of ['accuracy', 'f1', 'balanced-accuracy', 'log-loss'] as const) {
				recorded.length = 0;
				const tensorResult = await permutationImportance(
					model,
					{ features: tensor, targets: labels },
					{ scoring, nRepeats: 3, featureGroups }
				);
				expect(recorded.length).toBe(scoring === 'log-loss' ? 14 : 7);
				for (const observed of recorded)
					for (const row of observed)
						expect(featureGroups[1]!.reduce((sum, c) => sum + row[c]!, 0)).toBe(1);
				const arrayResult = await permutationImportance(
					model,
					{ features: matrix, targets: labels },
					{ scoring, nRepeats: 3, featureGroups }
				);
				expect(tensorResult).toEqual(arrayResult);
				expect(tensorResult.groupCount).toBe(2);
			}
		} finally {
			tensor.dispose();
		}
		for (const scoring of ['r2', 'mean-squared-error'] as const) {
			const result = await permutationImportance(recorder([]), data, {
				scoring,
				featureGroups: [[0, 2, 3]],
				nRepeats: 3
			});
			expect([...result.importances]).toEqual([0, 0, 0]);
			const informative = await permutationImportance(recorder([]), data, {
				scoring,
				featureGroups: [[0, 1]],
				nRepeats: 3
			});
			expect(informative.importancesMean[0]!).toBeGreaterThan(0);
		}
	});
});
