import { describe, expect, spyOn, test } from 'bun:test';
import { ArrayStorage, NDArrayCore, linalg } from 'numpy-ts/core';
import * as np from 'numpy-ts/core';
import { expectNoWasmLeak } from '../../test/wasm-heap';
import { setNeighborIndexCounters } from '../models/distance-based/neighbor-index';
import { weightedClassifierGain } from '../models/trees/class-weighted-counts';
import {
	buildClassifierLevelTable,
	buildRegressorLevelTable,
	classCountSums,
	decodeCategoryBitset,
	leftChildClassCounts,
	leftChildRegressionSums
} from '../models/trees/categorical-split';
import {
	executeNaiveBayesWorkerTask,
	executeNeighborsWorkerTask,
	executePcaWorkerTask,
	executeTreeWorkerTask,
	classImpurity,
	classImpurityFromStats,
	regressionImpurityFromStats,
	absoluteErrorImpurity,
	executeWorkerTask,
	executeLinearTypeScriptTask,
	executeLogisticWorkerTask,
	logisticObjectiveGradient,
	softmaxObjectiveGradient,
	lbfgsTrialAcceptable
} from './worker-compute';

describe('worker numerical tasks', () => {
	test('categorical worker results have fixed layout for categorical, numeric and unsplittable shards', () => {
		const base = {
			kind: 'tree-split-candidates' as const,
			mode: 'classification' as const,
			features: new Float64Array([0, 0, 1, 1, 2, 2, 3, 3]),
			targets: new Float64Array([0, 0, 1, 1]),
			rows: 4,
			columns: 2,
			featureStart: 0,
			featureEnd: 1,
			classCount: 2,
			criterion: 'gini' as const,
			minSamplesLeaf: 1
		};
		const category = executeWorkerTask({ ...base, categoricalMask: new Uint8Array([1, 0]) });
		expect(category.length).toBe(16);
		expect(category[5]).toBe(0);
		expect(Number.isNaN(category[6])).toBe(true);
		expect(Array.from(decodeCategoryBitset(category, 8))).toEqual([0, 1]);
		const numeric = executeWorkerTask({
			...base,
			featureStart: 1,
			featureEnd: 2,
			categoricalMask: new Uint8Array([1, 0])
		});
		const defaultResult = executeWorkerTask({ ...base, featureStart: 1, featureEnd: 2 });
		expect(defaultResult.length).toBe(8);
		expect(numeric.length).toBe(16);
		expect(Array.from(numeric.slice(0, 8))).toEqual(Array.from(defaultResult));
		expect(Number.isFinite(numeric[6])).toBe(true);
		expect(Array.from(numeric.slice(8))).toEqual(new Array(8).fill(0));
		const noSplit = executeWorkerTask({
			...base,
			minSamplesLeaf: 3,
			categoricalMask: new Uint8Array([1, 0])
		});
		expect(noSplit[5]).toBe(-1);
		expect(noSplit[6]).toBe(0);
		expect(Array.from(noSplit.slice(8))).toEqual(new Array(8).fill(0));
	});

	test('categorical worker gains follow CS3, CS4 and CS5 bit for bit', () => {
		const values = new Float64Array([0, 1, 2, 3, 0, 1, 2, 3]);
		const labels = new Float64Array([0, 0, 1, 1, 0, 0, 1, 1]);
		const base = {
			kind: 'tree-split-candidates' as const,
			mode: 'classification' as const,
			features: values,
			targets: labels,
			rows: 8,
			columns: 1,
			featureStart: 0,
			featureEnd: 1,
			classCount: 2,
			criterion: 'gini' as const,
			minSamplesLeaf: 1,
			categoricalMask: new Uint8Array([1])
		};
		const scored = executeWorkerTask(base);
		const table = buildClassifierLevelTable(values, labels, [1, 1], 2);
		const chosen = decodeCategoryBitset(scored, 8);
		const mask = Uint8Array.from(table.codes, (v) => Number(chosen.includes(v)));
		const left = leftChildClassCounts(table, mask, 2),
			right = Float64Array.from(left, (v) => 4 - v);
		const ls = classCountSums(left),
			rs = classCountSums(right),
			parent = classImpurity(new Float64Array([4, 4]), 8, 'gini');
		const child =
			(ls.total / 8) *
				classImpurityFromStats(ls.total, ls.sumSquares, ls.entropyTerms, 'gini') +
			(rs.total / 8) *
				classImpurityFromStats(rs.total, rs.sumSquares, rs.entropyTerms, 'gini');
		expect(scored[4]).toBe(parent - child);
		const weights = new Float64Array([1, 3]);
		const weighted = executeWorkerTask({ ...base, classWeights: weights });
		const wm = Uint8Array.from(table.codes, (v) =>
			Number(decodeCategoryBitset(weighted, 8).includes(v))
		);
		expect(weighted[4]).toBe(
			weightedClassifierGain([4, 4], leftChildClassCounts(table, wm, 2), weights, 'gini')
		);
		const targets = new Float64Array([1, 2, 9, 10, 2, 3, 8, 11]);
		for (const criterion of ['squared_error', 'poisson', 'absolute_error'] as const) {
			const result = executeWorkerTask({
				...base,
				mode: 'regression',
				classCount: 0,
				targets,
				criterion
			});
			const rt = buildRegressorLevelTable(values, targets),
				codes = decodeCategoryBitset(result, 6),
				rm = Uint8Array.from(rt.codes, (v) => Number(codes.includes(v))),
				sums = leftChildRegressionSums(rt, rm);
			let sum = 0,
				sq = 0,
				log = 0;
			for (const y of targets) {
				sum += y;
				sq += y * y;
				if (y > 0) log += y * Math.log(y);
			}
			let expected: number;
			if (criterion === 'absolute_error') {
				const unique = Array.from(new Set(targets)).sort((a, b) => a - b),
					make = (select: (i: number) => boolean) => {
						const c = new Float64Array(unique.length + 1),
							s = new Float64Array(unique.length + 1);
						for (let i = 0; i < targets.length; i++)
							if (select(i)) {
								const y = targets[i]!,
									rank = unique.indexOf(y);
								for (let j = rank + 1; j < c.length; j += j & -j) {
									c[j]!++;
									s[j]! += y;
								}
							}
						return absoluteErrorImpurity(c, s, unique);
					};
				const isLeft = (i: number) => codes.includes(values[i]!);
				expected =
					make(() => true) -
					((sums.count / 8) * make(isLeft) +
						((8 - sums.count) / 8) * make((i) => !isLeft(i)));
			} else
				expected =
					regressionImpurityFromStats(8, sum, sq, log, criterion) -
					((sums.count / 8) *
						regressionImpurityFromStats(
							sums.count,
							sums.sum,
							sums.squareSum,
							sums.yLogYSum,
							criterion
						) +
						((8 - sums.count) / 8) *
							regressionImpurityFromStats(
								8 - sums.count,
								sum - sums.sum,
								sq - sums.squareSum,
								log - sums.yLogYSum,
								criterion
							));
			expect(result[2]).toBe(expected);
		}
	});
	test('weighted tree candidate gain uses the shared classifier kernel bit for bit', () => {
		const classWeights = new Float64Array([0.5, 1, 2]);
		const result = executeWorkerTask({
			kind: 'tree-split-candidates',
			mode: 'classification',
			features: new Float64Array([0, 1, 2, 3, 4, 5, 6, 7]),
			targets: new Float64Array([0, 0, 0, 0, 0, 0, 2, 2]),
			rows: 8,
			columns: 1,
			featureStart: 0,
			featureEnd: 1,
			classCount: 3,
			criterion: 'entropy',
			minSamplesLeaf: 1,
			classWeights
		});
		expect(result[5]).toBe(
			weightedClassifierGain([6, 0, 2], [6, 0, 0], classWeights, 'entropy')
		);
	});
	test('profile executors accept warmup and reject unrelated task families', () => {
		expect(executePcaWorkerTask({ kind: 'warmup' })).toEqual(new Float64Array([2]));
		expect(() =>
			executePcaWorkerTask({
				kind: 'naive-bayes-stats',
				algorithm: 'gaussian-nb',
				features: new Float64Array([1]),
				targets: new Float64Array([0]),
				rows: 1,
				columns: 1,
				classCount: 1,
				classOrder: new Uint32Array([0]),
				binarize: null
			})
		).toThrow('Worker profile "pca" does not support task "naive-bayes-stats".');
		expect(() =>
			executeNaiveBayesWorkerTask({
				kind: 'pca-moments',
				features: new Float64Array([1]),
				rows: 1,
				columns: 1
			})
		).toThrow('Worker profile "naive-bayes" does not support task "pca-moments".');
	});

	test('reduces two linear shards in deterministic order', () => {
		const weights = new Float64Array(2);
		const left = executeWorkerTask({
			kind: 'linear-gradient',
			features: new Float64Array([0, 1]),
			targets: new Float64Array([1, 3]),
			rows: 2,
			columns: 1,
			totalRows: 4,
			weights: weights.subarray(0, 1),
			bias: 0
		});
		const right = executeWorkerTask({
			kind: 'linear-gradient',
			features: new Float64Array([2, 3]),
			targets: new Float64Array([5, 7]),
			rows: 2,
			columns: 1,
			totalRows: 4,
			weights: weights.subarray(0, 1),
			bias: 0
		});
		const reduced = executeWorkerTask({
			kind: 'optimizer-update',
			state: weights,
			partials: [left, right],
			parameterCount: 2,
			learningRate: 0.1,
			lossDivisor: 4,
			l1Rate: 0,
			l2Rate: 0
		});
		expect(reduced[0]).toBeCloseTo(1.7, 10);
		expect(reduced[1]).toBeCloseTo(0.8, 10);
		expect(reduced[2]).toBeCloseTo(21, 10);
	});

	test('calculates finite MLP, k-means, and PCA task outputs', () => {
		const features = new Float64Array([0, 0, 0, 1, 1, 0, 1, 1]);
		const targets = new Float64Array([0, 1, 1, 0]);
		const layerSizes = [2, 3, 2];
		const state = executeWorkerTask({ kind: 'mlp-initialize', layerSizes, randomState: 4 });
		const gradient = executeWorkerTask({
			kind: 'mlp-gradient',
			mode: 'classification',
			binaryClassification: false,
			activation: 'relu',
			features,
			targets,
			rows: 4,
			columns: 2,
			targetCount: 2,
			totalRows: 4,
			state: { layerSizes, parameters: state }
		});
		expect(gradient.every(Number.isFinite)).toBe(true);
		const binaryLayerSizes = [2, 3, 1];
		const binaryState = executeWorkerTask({
			kind: 'mlp-initialize',
			layerSizes: binaryLayerSizes,
			randomState: 4
		});
		const binaryGradient = executeWorkerTask({
			kind: 'mlp-gradient',
			mode: 'classification',
			binaryClassification: true,
			activation: 'relu',
			features,
			targets,
			rows: 4,
			columns: 2,
			targetCount: 1,
			totalRows: 4,
			state: { layerSizes: binaryLayerSizes, parameters: binaryState }
		});
		expect(binaryGradient.every(Number.isFinite)).toBe(true);

		const assignment = executeWorkerTask({
			kind: 'kmeans-assign',
			features,
			rows: 4,
			rowOffset: 0,
			includeCandidates: false,
			columns: 2,
			centers: new Float64Array([0, 0, 1, 1]),
			clusters: 2
		});
		expect(assignment.every(Number.isFinite)).toBe(true);

		const moments = executeWorkerTask({ kind: 'pca-moments', features, rows: 4, columns: 2 });
		const prepared = executeWorkerTask({
			kind: 'pca-prepare',
			partials: [moments],
			rows: 4,
			columns: 2,
			scale: true
		});
		expect(prepared.every(Number.isFinite)).toBe(true);
	});

	test('scores decision-tree split candidates for a feature shard', () => {
		const scored = executeWorkerTask({
			kind: 'tree-split-candidates',
			mode: 'classification',
			features: new Float64Array([0, 0, 1, 1, 2, 0, 3, 1]),
			targets: new Float64Array([0, 0, 1, 1]),
			rows: 4,
			columns: 2,
			featureStart: 0,
			featureEnd: 2,
			classCount: 2,
			criterion: 'gini',
			minSamplesLeaf: 1
		});
		expect(Array.from(scored.subarray(0, 2))).toEqual([2, 2]);
		expect(scored[4]).toBeCloseTo(0.5, 12);
		expect(scored[5]).toBe(0);
		expect(scored[6]).toBeCloseTo(1.5, 12);
		expect(scored).toHaveLength(8);
		expect(scored[7]).toBeCloseTo(0.5, 12);
	});

	test('scores regression split candidates using each supported criterion', () => {
		for (const criterion of [
			'squared_error',
			'friedman_mse',
			'absolute_error',
			'poisson'
		] as const) {
			const result = executeTreeWorkerTask({
				kind: 'tree-split-candidates',
				mode: 'regression',
				features: new Float64Array([0, 1, 2, 3]),
				targets: new Float64Array([0, 0, 10, 10]),
				rows: 4,
				columns: 1,
				featureStart: 0,
				featureEnd: 1,
				classCount: 0,
				criterion,
				minSamplesLeaf: 1
			});
			expect(result[2]).toBeGreaterThan(0);
			expect(result[3]).toBe(0);
			expect(result[4]).toBeCloseTo(1.5, 12);
		}
	});

	test('uses absolute-error impurity for both split gains and the parent threshold', () => {
		const result = executeTreeWorkerTask({
			kind: 'tree-split-candidates',
			mode: 'regression',
			features: new Float64Array([0, 1, 2, 3, 4]),
			targets: new Float64Array([0, 0, 0, 10, 100]),
			rows: 5,
			columns: 1,
			featureStart: 0,
			featureEnd: 1,
			classCount: 0,
			criterion: 'absolute_error',
			minSamplesLeaf: 1
		});
		expect(result[2]).toBeCloseTo(20, 12);
	});

	test('prepares ordered neighbor shards and reduces multinomial sufficient statistics', () => {
		const prepared = executeWorkerTask({
			kind: 'knn-prepare',
			features: new Float64Array([1, 2, 3, 4]),
			targets: new Float64Array([7, 8]),
			rows: 2,
			columns: 2
		});
		expect(Array.from(prepared)).toEqual([1, 2, 3, 4, 7, 8]);
		const stats = executeWorkerTask({
			kind: 'naive-bayes-stats',
			algorithm: 'multinomial-nb',
			features: new Float64Array([1, 2, 0, 3]),
			targets: new Float64Array([0, 1]),
			rows: 2,
			columns: 2,
			classCount: 2,
			classOrder: new Uint32Array([0, 1]),
			binarize: null
		});
		expect(Array.from(stats)).toEqual([1, 1, 1, 2, 0, 3]);
	});

	test('reinitializes an empty k-means cluster to the farthest assigned sample', () => {
		const features = new Float64Array([0, 1, 10]);
		const centers = new Float64Array([0, 0, 10]);
		const assignments = executeWorkerTask({
			kind: 'kmeans-assign',
			features,
			rows: 3,
			rowOffset: 0,
			includeCandidates: true,
			columns: 1,
			centers,
			clusters: 3
		});
		const reduced = executeWorkerTask({
			kind: 'kmeans-reduce',
			partials: [assignments],
			shardRows: new Uint32Array([3]),
			centers,
			clusters: 3,
			columns: 1
		});

		expect(reduced[1]).toBeCloseTo(1, 12);
		expect(reduced[0]).toBeCloseTo(0.5, 12);
		expect(reduced[2]).toBeCloseTo(10, 12);
	});
});

describe('rectangular QR spectrum', () => {
	test('drops structural padding for a one-row wide design and retains rank deficiency', () => {
		const partial = new Float64Array([1, 0, 0, 0, 0, 0, 0]);
		const condition = (fitRows: number) =>
			executeWorkerTask({
				kind: 'linear-condition-number',
				partials: [partial],
				fitRows,
				designColumns: 2
			})[0];
		expect(condition(1)).toBe(1);
		expect(condition(2)).toBe(Infinity);
	});
	test('computes a known spectrum from uneven shard factors and ignores response values', () => {
		const a = new Float64Array([3, 0, 0, 0, 99, 88, 77]);
		const b = new Float64Array([0, 0, 0, 4, -20, 3, 1]);
		const result = executeWorkerTask({
			kind: 'linear-condition-number',
			partials: [a, b],
			fitRows: 3,
			designColumns: 2
		});
		expect(result[0]).toBeCloseTo(4 / 3, 10);
	});
	test('keeps a very small positive singular value rather than applying a rank tolerance', () => {
		const partial = new Float64Array([1, 0, 0, 1e-13, 0, 0, 0]);
		const result = executeWorkerTask({
			kind: 'linear-condition-number',
			partials: [partial],
			fitRows: 2,
			designColumns: 2
		});
		expect(Number.isFinite(result[0])).toBe(true);
		expect(result[0]! / 1e13).toBeCloseTo(1, 10);
	});
	test('matches direct thin SVD for tall, square and wide matrices over uneven shards', () => {
		for (const fixture of [
			{ rows: 4, cols: 2, values: [1, 2, 2, 1, 3, 2, 4, 5] },
			{ rows: 2, cols: 2, values: [1, 2, 3, 5] },
			{ rows: 2, cols: 3, values: [1, 0, 1, 0, 1, 2] }
		]) {
			for (const fitIntercept of [false, true]) {
				const p = fixture.cols + Number(fitIntercept);
				const values = new Float64Array(fixture.values);
				const design = new Float64Array(fixture.rows * p);
				for (let row = 0; row < fixture.rows; row++) {
					design.set(
						values.subarray(row * fixture.cols, (row + 1) * fixture.cols),
						row * p
					);
					if (fitIntercept) design[row * p + fixture.cols] = 1;
				}
				const matrix = NDArrayCore.fromStorage(
					new ArrayStorage(design, [fixture.rows, p], [p, 1], 0, 'float64')
				);
				const spectrum = Array.from(
					(linalg.svdvals(matrix) as NDArrayCore).data as ArrayLike<number>,
					Number
				).sort((a, b) => b - a);
				const expected = spectrum[0]! / spectrum[Math.min(fixture.rows, p) - 1]!;
				for (const split of [fixture.rows, 1]) {
					const partials: Float64Array[] = [];
					for (let row = 0; row < fixture.rows; row += split) {
						const rows = Math.min(split, fixture.rows - row);
						partials.push(
							executeWorkerTask({
								kind: 'linear-qr-partial',
								features: values.slice(
									row * fixture.cols,
									(row + rows) * fixture.cols
								),
								targets: new Float64Array(rows),
								rows,
								columns: fixture.cols,
								fitIntercept
							})
						);
					}
					const actual = executeWorkerTask({
						kind: 'linear-condition-number',
						partials,
						fitRows: fixture.rows,
						designColumns: p
					})[0]!;
					expect(Math.abs(actual - expected) / expected).toBeLessThan(1e-8);
				}
			}
		}
	});
});

describe('MLP live scoring', () => {
	test('uses first-class ties for binary and multiclass and preserves gradient outputs', () => {
		for (const binary of [true, false]) {
			const outputs = binary ? 1 : 3;
			const task = {
				kind: 'mlp-gradient' as const,
				mode: 'classification' as const,
				binaryClassification: binary,
				activation: 'identity' as const,
				features: new Float64Array([0, 0, 0]),
				targets: new Float64Array([0, 1, binary ? 1 : 2]),
				rows: 3,
				columns: 1,
				targetCount: outputs,
				totalRows: 3,
				state: { layerSizes: [1, outputs], parameters: new Float64Array(2 * outputs) }
			};
			const off = executeWorkerTask(task);
			const on = executeWorkerTask({ ...task, liveStatistics: true });
			expect(on.slice(0, off.length)).toEqual(off);
			expect(on[off.length]).toBe(1);
		}
	});
	test('appends one squared-error sum per regression output', () => {
		const task = {
			kind: 'mlp-gradient' as const,
			mode: 'regression' as const,
			binaryClassification: false,
			activation: 'identity' as const,
			features: new Float64Array([0, 0]),
			targets: new Float64Array([1, 2, 3, 2]),
			rows: 2,
			columns: 1,
			targetCount: 2,
			totalRows: 2,
			state: { layerSizes: [1, 2], parameters: new Float64Array(4) }
		};
		const off = executeWorkerTask(task),
			on = executeWorkerTask({ ...task, liveStatistics: true });
		expect(on.slice(0, off.length)).toEqual(off);
		expect(on.slice(off.length)).toEqual(new Float64Array([10, 8]));
	});
});

test('neighbour worker executor builds and certifies one index', () => {
	const counters = { builds: 0, certifications: 0, geometries: 0 };
	setNeighborIndexCounters(counters);
	try {
		executeNeighborsWorkerTask({
			kind: 'knn-build-index',
			features: new Float64Array([0, 1, 2, 3]),
			rows: 4,
			columns: 1,
			algorithm: 'kd_tree',
			leafSize: 1,
			metric: 'euclidean',
			p: 2,
			liveMetrics: true
		});
		expect(counters.builds).toBe(1);
		expect(counters.certifications).toBe(1);
	} finally {
		setNeighborIndexCounters();
	}
});

describe('MLP bounded temporaries', () => {
	const cases = [
		{
			mode: 'classification',
			binaryClassification: true,
			activation: 'relu',
			targetCount: 1,
			liveStatistics: false
		},
		{
			mode: 'classification',
			binaryClassification: false,
			activation: 'relu',
			targetCount: 3,
			liveStatistics: true
		},
		{
			mode: 'regression',
			binaryClassification: false,
			activation: 'relu',
			targetCount: 2,
			liveStatistics: true
		},
		{
			mode: 'classification',
			binaryClassification: true,
			activation: 'tanh',
			targetCount: 1,
			liveStatistics: false
		},
		{
			mode: 'classification',
			binaryClassification: true,
			activation: 'logistic',
			targetCount: 1,
			liveStatistics: false
		}
	] as const;
	for (const config of cases) {
		const sizes = [8, 100, 50, config.targetCount];
		const count = 8 * 100 + 100 + 100 * 50 + 50 + 50 * config.targetCount + config.targetCount;
		const features = Float64Array.from({ length: 3000 * 8 }, (_, i) => ((i % 17) - 8) / 17);
		const targets = Float64Array.from(
			{ length: 3000 * (config.mode === 'regression' ? config.targetCount : 1) },
			(_, i) =>
				config.mode === 'regression'
					? (i % 7) / 7
					: i % (config.binaryClassification ? 2 : 3)
		);
		const task = {
			kind: 'mlp-gradient' as const,
			...config,
			features,
			targets,
			rows: 3000,
			columns: 8,
			totalRows: 3000,
			state: {
				layerSizes: sizes,
				parameters: Float64Array.from({ length: count }, (_, i) => ((i % 11) - 5) / 100)
			}
		};
		test(`${config.mode} ${config.targetCount} ${config.activation} releases all temporaries`, () => {
			expectNoWasmLeak(() => executeWorkerTask(task));
		}, 30_000);
		test(`${config.mode} ${config.targetCount} ${config.activation} processes bounded chunks and matches sub-shards`, () => {
			const observed: number[] = [];
			const original = np.matmul;
			const spy = spyOn(np, 'matmul').mockImplementation((a, b) => {
				const result = original(a, b);
				if (
					a instanceof NDArrayCore &&
					b instanceof NDArrayCore &&
					a.shape[1] === 8 &&
					b.shape[0] === 8 &&
					b.shape[1] === 100
				) {
					observed.push(a.shape[0]!);
					expect(result.shape[0]).toBe(a.shape[0]);
				}
				return result;
			});
			let full: Float64Array;
			try {
				full = executeWorkerTask(task);
			} finally {
				spy.mockRestore();
			}
			expect(observed).toEqual([2621, 379]);
			const sum = new Float64Array(full.length);
			for (let start = 0; start < 3000; start += 1000) {
				const stride = config.mode === 'regression' ? config.targetCount : 1;
				const partial = executeWorkerTask({
					...task,
					rows: 1000,
					features: features.subarray(start * 8, (start + 1000) * 8),
					targets: targets.subarray(start * stride, (start + 1000) * stride)
				});
				for (let i = 0; i < sum.length; i++) sum[i] = sum[i]! + partial[i]!;
			}
			for (let i = 0; i < full.length; i++)
				expect(Math.abs(full[i]! - sum[i]!)).toBeLessThanOrEqual(
					1e-12 * Math.max(1, Math.abs(sum[i]!))
				);
		}, 30_000);
	}
	test('cancelled gradient cleans live allocations', () => {
		const task = {
			kind: 'mlp-gradient' as const,
			mode: 'classification' as const,
			binaryClassification: true,
			activation: 'relu' as const,
			targetCount: 1,
			features: new Float64Array(3000 * 8),
			targets: new Float64Array(3000),
			rows: 3000,
			columns: 8,
			totalRows: 3000,
			state: {
				layerSizes: [8, 100, 50, 1],
				parameters: new Float64Array(8 * 100 + 100 + 100 * 50 + 50 + 50 + 1)
			}
		};
		let observed = false;
		expectNoWasmLeak(() => {
			const before = np.wasmFreeBytes();
			expect(() =>
				executeWorkerTask(task, () => {
					if (np.wasmFreeBytes() < before) {
						observed = true;
						return true;
					}
					return false;
				})
			).toThrow();
		});
		expect(observed).toBe(true);
	}, 30_000);
	for (const l1Rate of [0, 0.1])
		test(`optimizer cleans temporaries with l1Rate ${l1Rate}`, () => {
			expectNoWasmLeak(() =>
				executeWorkerTask({
					kind: 'optimizer-update',
					state: new Float64Array([1, -2, 3]),
					partials: [
						new Float64Array([1, 2, 3, 4]),
						new Float64Array([2, 3, 4, 5]),
						new Float64Array([3, 4, 5, 6])
					],
					parameterCount: 3,
					learningRate: 0.1,
					lossDivisor: 3,
					l1Rate,
					l2Rate: 0.2
				})
			);
		}, 30_000);
});

describe('k-means bounded temporaries', () => {
	const features = Float64Array.from({ length: 3000 * 16 }, (_, i) => ((i * 13) % 97) / 13);
	const centers = Float64Array.from({ length: 12 * 16 }, (_, i) => ((i * 7) % 89) / 13);
	for (const includeCandidates of [false, true]) {
		const task = {
			kind: 'kmeans-assign' as const,
			features,
			centers,
			rows: 3000,
			rowOffset: 0,
			columns: 16,
			clusters: 12,
			includeCandidates
		};
		test(`assignment releases temporaries, candidates ${includeCandidates}`, () => {
			expectNoWasmLeak(() => executeWorkerTask(task));
		}, 30_000);
		test(`assignment chunks and agrees with sub-shards, candidates ${includeCandidates}`, () => {
			const observed: number[] = [];
			const original = np.square;
			const spy = spyOn(np, 'square').mockImplementation((input, ...rest) => {
				const result = original(input, ...rest);
				if (input instanceof NDArrayCore && input.ndim === 3) {
					observed.push(input.shape[0]!);
					expect(result.shape).toEqual(input.shape);
					expect(input.size).toBe(input.shape[0]! * 192);
				}
				return result;
			});
			let full: Float64Array;
			try {
				full = executeWorkerTask(task);
			} finally {
				spy.mockRestore();
			}
			expect(observed).toEqual([1365, 1365, 270]);
			const partials: Float64Array[] = [];
			for (let start = 0; start < 3000; start += 1000)
				partials.push(
					executeWorkerTask({
						...task,
						rows: 1000,
						rowOffset: start,
						features: features.subarray(start * 16, (start + 1000) * 16)
					})
				);
			const summaryLength = 12 * 16 + 12 + 1;
			for (let i = 0; i < summaryLength; i++) {
				const total = partials.reduce((sum, part) => sum + part[i]!, 0);
				if (i >= 12 * 16 && i < 12 * 16 + 12) expect(full[i]).toBe(total);
				else
					expect(Math.abs(full[i]! - total)).toBeLessThanOrEqual(
						1e-12 * Math.max(1, Math.abs(total))
					);
			}
			for (let part = 0; part < 3; part++)
				expect(
					full.slice(summaryLength + part * 1000, summaryLength + (part + 1) * 1000)
				).toEqual(partials[part]!.slice(summaryLength, summaryLength + 1000));
			if (includeCandidates) {
				const candidates: number[][] = [];
				for (const partial of partials)
					for (let i = summaryLength + 1000; i < partial.length; i += 18)
						candidates.push(Array.from(partial.slice(i, i + 18)));
				candidates.sort((a, b) => b[0]! - a[0]! || a[1]! - b[1]!);
				expect(Array.from(full.slice(summaryLength + 3000))).toEqual(
					candidates.slice(0, 12).flat()
				);
			}
		}, 30_000);
	}
	test('initialization and reduction release temporaries', () => {
		const initial = {
			kind: 'kmeans-initialize' as const,
			features: features.subarray(0, 2000 * 8),
			rows: 2000,
			columns: 8,
			clusters: 6,
			randomState: 17
		};
		expectNoWasmLeak(() => executeWorkerTask(initial));
		const assign = executeWorkerTask({
			kind: 'kmeans-assign',
			features,
			centers,
			rows: 3000,
			rowOffset: 0,
			columns: 16,
			clusters: 12,
			includeCandidates: true
		});
		expectNoWasmLeak(() =>
			executeWorkerTask({
				kind: 'kmeans-reduce',
				partials: [assign],
				shardRows: new Uint32Array([3000]),
				centers,
				clusters: 12,
				columns: 16
			})
		);
	}, 30_000);
});

describe('logistic bounded temporaries', () => {
	for (const outputs of [1, 3]) {
		const rows = 5000,
			columns = 64;
		const features = Float64Array.from(
			{ length: rows * columns },
			(_, i) => (((i * 7) % 101) - 50) / 101
		);
		const targets = Float64Array.from({ length: rows * outputs }, (_, i) =>
			i % 5 === 0 ? 1 : 0
		);
		const sampleWeights = new Float64Array(rows * outputs).fill(1);
		const normalizers = new Float64Array(outputs).fill(rows);
		const state = Float64Array.from(
			{ length: outputs * (columns + 1) },
			(_, i) => ((i % 9) - 4) / 100
		);
		const objective = {
			rows,
			columns,
			outputs,
			features,
			targets,
			sampleWeights,
			normalizers,
			fitIntercept: true
		};
		for (const l2Rate of [0, 0.1])
			test(`L-BFGS ${outputs} outputs l2 ${l2Rate} releases temporaries`, () => {
				expectNoWasmLeak(() =>
					executeWorkerTask({
						kind: 'logistic-lbfgs-step',
						...objective,
						state,
						l2Rate,
						historyS: new Float64Array(10 * state.length),
						historyY: new Float64Array(10 * state.length),
						historyRho: new Float64Array(10),
						historyCount: 0
					})
				);
			}, 30_000);
		test(`objective ${outputs} outputs chunks and preserves regularization`, () => {
			const observed: number[] = [];
			const original = np.matvec;
			const spy = spyOn(np, 'matvec').mockImplementation((a, b) => {
				const result = original(a, b);
				if (a instanceof NDArrayCore && a.shape[1] === 64) {
					observed.push(a.shape[0]!);
					expect(result.shape[0]).toBe(a.shape[0]);
				}
				return result;
			});
			let full: ReturnType<typeof logisticObjectiveGradient>;
			try {
				full = logisticObjectiveGradient(objective, state, 0, 0);
			} finally {
				spy.mockRestore();
			}
			expect(observed).toEqual(Array.from({ length: outputs }, () => [4096, 904]).flat());
			const total = new Float64Array(state.length);
			let loss = 0;
			for (let start = 0; start < rows; start += 1000) {
				const partial = logisticObjectiveGradient(
					{
						...objective,
						rows: 1000,
						features: features.subarray(start * columns, (start + 1000) * columns),
						targets: targets.subarray(start * outputs, (start + 1000) * outputs),
						sampleWeights: sampleWeights.subarray(
							start * outputs,
							(start + 1000) * outputs
						)
					},
					state,
					0,
					0
				);
				loss += partial.loss;
				for (let i = 0; i < total.length; i++) total[i] = total[i]! + partial.gradient[i]!;
			}
			expect(Math.abs(full.loss - loss)).toBeLessThanOrEqual(
				1e-12 * Math.max(1, Math.abs(loss))
			);
			for (let i = 0; i < total.length; i++)
				expect(Math.abs(full.gradient[i]! - total[i]!)).toBeLessThanOrEqual(
					1e-12 * Math.max(1, Math.abs(total[i]!))
				);
			const regularized = logisticObjectiveGradient(objective, state, 0.1, 0.05);
			let penalty = 0;
			for (let output = 0; output < outputs; output++)
				for (let column = 0; column < columns; column++) {
					const w = state[output * (columns + 1) + column]!;
					penalty += 0.05 * w * w + 0.05 * Math.abs(w);
				}
			expect(Math.abs(regularized.loss - full.loss - penalty)).toBeLessThanOrEqual(1e-12);
			for (let i = 0; i < state.length; i++)
				expect(
					Math.abs(
						regularized.gradient[i]! -
							full.gradient[i]! -
							(i % (columns + 1) === columns ? 0 : 0.1 * state[i]!)
					)
				).toBeLessThanOrEqual(1e-12);
		}, 30_000);
	}
	test('coordinate sweep releases temporaries', () => {
		const rows = 2000,
			columns = 16;
		expectNoWasmLeak(() =>
			executeWorkerTask({
				kind: 'logistic-coordinate-sweep',
				rows,
				columns,
				outputs: 1,
				features: Float64Array.from({ length: rows * columns }, (_, i) => (i % 23) / 23),
				targets: Float64Array.from({ length: rows }, (_, i) => i % 2),
				sampleWeights: new Float64Array(rows).fill(1),
				normalizers: new Float64Array([rows]),
				state: new Float64Array(columns + 1),
				fitIntercept: true,
				l1Rate: 0.05,
				l2Rate: 0.1
			})
		);
	}, 30_000);
});

describe('one-off kernel ownership', () => {
	const rows = 4000,
		columns = 16;
	const features = Float64Array.from({ length: rows * columns }, (_, i) => ((i * 7) % 101) / 101);
	const targets = Float64Array.from({ length: rows }, (_, i) => (i % 13) / 13);
	test('linear TypeScript gradient, statistics and QR partial release temporaries', () => {
		expectNoWasmLeak(() =>
			executeLinearTypeScriptTask({
				kind: 'linear-gradient',
				features,
				targets,
				rows,
				columns,
				totalRows: rows,
				weights: new Float64Array(columns),
				bias: 0
			})
		);
		expectNoWasmLeak(() =>
			executeLinearTypeScriptTask({
				kind: 'linear-ols-statistics',
				features,
				targets,
				rows,
				columns
			})
		);
		expectNoWasmLeak(() =>
			executeLinearTypeScriptTask({
				kind: 'linear-qr-partial',
				features,
				targets,
				rows,
				columns,
				fitIntercept: true
			})
		);
		const statistics = executeLinearTypeScriptTask({
			kind: 'linear-ols-statistics',
			features,
			targets,
			rows,
			columns
		});
		expectNoWasmLeak(() =>
			executeLinearTypeScriptTask({
				kind: 'linear-ols-solve',
				statistics,
				rows,
				columns,
				fitIntercept: true,
				regularization: 0.1
			})
		);
		const partial = executeLinearTypeScriptTask({
			kind: 'linear-qr-partial',
			features,
			targets,
			rows,
			columns,
			fitIntercept: true
		});
		expectNoWasmLeak(() =>
			executeLinearTypeScriptTask({
				kind: 'linear-condition-number',
				partials: [partial],
				fitRows: rows,
				designColumns: columns + 1
			})
		);
	}, 30_000);
	for (const regularization of [0, 0.1])
		test(`QR solve releases all results at regularization ${regularization}`, () => {
			const task = {
				kind: 'linear-qr-solve' as const,
				partials: [new Float64Array([3, 0, 0, 4, 6, 20, 436]), new Float64Array(7)],
				rows: 4,
				columns: 1,
				fitIntercept: true,
				rankTolerance: 1e-12,
				regularization
			};
			expectNoWasmLeak(() => executeLinearTypeScriptTask(task));
			if (!regularization) {
				const result = executeLinearTypeScriptTask(task);
				for (const [index, expected] of [2, 5, 0, 2].entries())
					expect(Math.abs(result[index]! - expected)).toBeLessThanOrEqual(1e-12);
			}
		}, 30_000);
	test('PCA kernels release temporaries', () => {
		const mean = new Float64Array(columns).fill(0.5),
			standardDeviation = new Float64Array(columns).fill(2);
		const components = new Float64Array(2 * columns);
		components[0] = 1;
		components[columns + 1] = 1;
		expectNoWasmLeak(() => executeWorkerTask({ kind: 'pca-moments', features, rows, columns }));
		expectNoWasmLeak(() =>
			executeWorkerTask({
				kind: 'pca-prepare',
				partials: [new Float64Array([2, 4, 4, 10]), new Float64Array([1, 3, 1, 5])],
				rows: 4,
				columns: 2,
				scale: true
			})
		);
		expectNoWasmLeak(() =>
			executeWorkerTask({
				kind: 'pca-covariance',
				features,
				rows,
				columns,
				mean,
				standardDeviation,
				center: true,
				scale: true
			})
		);
		expectNoWasmLeak(() =>
			executeWorkerTask({
				kind: 'pca-decompose',
				partials: [new Float64Array([4, 1, 1, 3])],
				rows: 4,
				columns: 2,
				components: 2,
				mean: new Float64Array(2),
				center: true
			})
		);
		expectNoWasmLeak(() =>
			executeWorkerTask({
				kind: 'pca-transform',
				features,
				rows,
				columns,
				components,
				componentCount: 2,
				mean,
				standardDeviation,
				center: true,
				scale: true
			})
		);
	}, 30_000);
	for (const includeBias of [false, true])
		test(`polynomial worker releases temporaries, bias ${includeBias}`, () => {
			expectNoWasmLeak(() =>
				executeWorkerTask({
					kind: 'polynomial-expand',
					features: features.subarray(0, 2000 * 6),
					rows: 2000,
					columns: 6,
					options: { degree: 3, includeBias, interactionOnly: true }
				})
			);
		}, 30_000);
});

describe('multinomial softmax tasks', () => {
	const K = 4;
	const C = 3;
	const n = 40;
	const P = K * (C + 1);
	const random = (() => {
		let seed = 12345;
		return () => {
			seed = (seed + 0x6d2b79f5) | 0;
			let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
			t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
			return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
		};
	})();
	const labels = Array.from({ length: n }, (_, i) => (i * 7 + (i >> 2)) % K);
	const classWeights = [0.5, 1, 2, 3];
	const buildFixture = (
		featureOf: (i: number, j: number) => number
	): Parameters<typeof softmaxObjectiveGradient>[0] => {
		const features = new Float64Array(n * C);
		for (let i = 0; i < n; i++)
			for (let j = 0; j < C; j++) features[i * C + j] = featureOf(i, j);
		const targets = new Float64Array(n * K);
		const sampleWeights = new Float64Array(n * K);
		let total = 0;
		for (let i = 0; i < n; i++) {
			targets[i * K + labels[i]!] = 1;
			sampleWeights.fill(classWeights[labels[i]!]!, i * K, (i + 1) * K);
			total += classWeights[labels[i]!]!;
		}
		return {
			rows: n,
			columns: C,
			outputs: K,
			features,
			targets,
			sampleWeights,
			normalizers: new Float64Array(K).fill(total),
			fitIntercept: true
		};
	};
	const base = buildFixture((i, j) => (random() - 0.5) * 2 + (labels[i]! === j ? 1.5 : 0));
	const randomState = () => Float64Array.from({ length: P }, () => (random() - 0.5) * 0.8);
	const sumOverHeads = (gradient: Float64Array, offset: number, stride: number) => {
		let total = 0;
		for (let k = 0; k < K; k++) total += gradient[k * stride + offset]!;
		return total;
	};

	for (const fitIntercept of [true, false])
		test(`gradient matches central finite differences (fitIntercept ${fitIntercept})`, () => {
			const task = { ...base, fitIntercept };
			const state = randomState();
			if (!fitIntercept) for (let k = 0; k < K; k++) state[k * (C + 1) + C] = 0;
			const { gradient } = softmaxObjectiveGradient(task, state, 0.3, 0);
			for (let index = 0; index < P; index++) {
				if (!fitIntercept && index % (C + 1) === C) {
					expect(gradient[index]).toBe(0);
					continue;
				}
				const up = state.slice();
				const down = state.slice();
				up[index] += 1e-6;
				down[index] -= 1e-6;
				const numeric =
					(softmaxObjectiveGradient(task, up, 0.3, 0).loss -
						softmaxObjectiveGradient(task, down, 0.3, 0).loss) /
					2e-6;
				expect(Math.abs(numeric - gradient[index]!)).toBeLessThanOrEqual(
					1e-6 * Math.max(1, Math.abs(gradient[index]!))
				);
			}
		});

	test('L1 adds exactly l1Rate times the weight 1-norm to the loss and leaves the gradient', () => {
		const state = randomState();
		const plain = softmaxObjectiveGradient(base, state, 0.2, 0);
		const l1 = softmaxObjectiveGradient(base, state, 0.2, 0.07);
		let norm = 0;
		for (let k = 0; k < K; k++)
			for (let j = 0; j < C; j++) norm += Math.abs(state[k * (C + 1) + j]!);
		expect(Math.abs(l1.loss - plain.loss - 0.07 * norm)).toBeLessThanOrEqual(1e-12);
		expect(Array.from(l1.gradient)).toEqual(Array.from(plain.gradient));
	});

	test('softmax-gradient shards sum to the data-term gradient with loss in the head 0 slot', () => {
		const state = randomState();
		const weights = new Float64Array(K * C);
		const biases = new Float64Array(K);
		for (let k = 0; k < K; k++) {
			weights.set(state.subarray(k * (C + 1), k * (C + 1) + C), k * C);
			biases[k] = state[k * (C + 1) + C]!;
		}
		const shard = (start: number, end: number) => ({
			kind: 'softmax-gradient' as const,
			features: base.features.slice(start * C, end * C),
			targets: base.targets.slice(start * K, end * K),
			sampleWeights: base.sampleWeights.slice(start * K, end * K),
			normalizers: base.normalizers,
			rows: end - start,
			columns: C,
			outputs: K,
			weights,
			biases
		});
		const whole = executeWorkerTask(shard(0, n));
		const logisticShape = { ...shard(0, n), kind: 'logistic-gradient' as const };
		expect(Object.keys(logisticShape).sort()).toEqual(Object.keys(shard(0, n)).sort());
		const first = executeLogisticWorkerTask(shard(0, 17));
		const second = executeLogisticWorkerTask(shard(17, n));
		expect(whole.length).toBe(K * (C + 2));
		const reference = softmaxObjectiveGradient(base, state, 0, 0);
		for (let k = 0; k < K; k++)
			for (let j = 0; j <= C; j++) {
				const index = k * (C + 2) + j;
				expect(
					Math.abs(first[index]! + second[index]! - whole[index]!)
				).toBeLessThanOrEqual(1e-12);
				expect(
					Math.abs(whole[index]! - reference.gradient[k * (C + 1) + j]!)
				).toBeLessThanOrEqual(1e-12);
			}
		for (let k = 0; k < K; k++) {
			const lossSlot = k * (C + 2) + C + 1;
			if (k === 0)
				expect(Math.abs(whole[lossSlot]! - reference.loss)).toBeLessThanOrEqual(1e-12);
			else expect(whole[lossSlot]).toBe(0);
		}
		const empty = executeWorkerTask(shard(0, 0));
		expect(Array.from(empty)).toEqual(new Array(K * (C + 2)).fill(0));
	});

	test('data-term gradient columns sum to zero across heads; penalised columns sum to l2Rate times the weights', () => {
		const state = randomState();
		const data = softmaxObjectiveGradient(base, state, 0, 0).gradient;
		const penalised = softmaxObjectiveGradient(base, state, 0.4, 0).gradient;
		for (let j = 0; j <= C; j++) {
			expect(Math.abs(sumOverHeads(data, j, C + 1))).toBeLessThanOrEqual(1e-12);
			let weightSum = 0;
			for (let k = 0; k < K; k++) weightSum += state[k * (C + 1) + j]!;
			const expected = j === C ? 0 : 0.4 * weightSum;
			expect(Math.abs(sumOverHeads(penalised, j, C + 1) - expected)).toBeLessThanOrEqual(
				1e-12
			);
		}
	});

	test('rejects invalid encodings and dimensions', () => {
		const state = new Float64Array(P);
		const gradientTask = (overrides: Record<string, unknown> = {}) => ({
			kind: 'softmax-gradient' as const,
			features: base.features,
			targets: base.targets.slice(),
			sampleWeights: base.sampleWeights.slice(),
			normalizers: base.normalizers.slice(),
			rows: n,
			columns: C,
			outputs: K,
			weights: new Float64Array(K * C),
			biases: new Float64Array(K),
			...overrides
		});
		const lbfgsTask = (overrides: Record<string, unknown>) => ({
			kind: 'logistic-lbfgs-step' as const,
			...base,
			state,
			historyS: new Float64Array(10 * P),
			historyY: new Float64Array(10 * P),
			historyRho: new Float64Array(10),
			historyCount: 0,
			l2Rate: 0.1,
			objective: 'multinomial' as const,
			...overrides
		});
		const sweepTask = (overrides: Record<string, unknown>) => ({
			kind: 'logistic-coordinate-sweep' as const,
			...base,
			state,
			l1Rate: 0.01,
			l2Rate: 0.1,
			objective: 'multinomial' as const,
			...overrides
		});
		const twoOnes = base.targets.slice();
		twoOnes[(labels[0]! + 1) % K] = 1;
		const noOnes = base.targets.slice();
		noOnes[labels[0]!] = 0;
		const unequalWeights = base.sampleWeights.slice();
		unequalWeights[1] = 99;
		const unequalNormalizers = base.normalizers.slice();
		unequalNormalizers[2] = unequalNormalizers[2]! + 1;
		const shortNormalizers = new Float64Array(K - 1).fill(base.normalizers[0]!);
		const bad = [
			{ targets: twoOnes },
			{ targets: noOnes },
			{ sampleWeights: unequalWeights },
			{ normalizers: unequalNormalizers },
			{ normalizers: shortNormalizers }
		];
		for (const overrides of bad) {
			const message = 'Multinomial logistic task encoding is invalid.';
			expect(() => executeWorkerTask(gradientTask(overrides))).toThrow(message);
			expect(() => executeWorkerTask(lbfgsTask(overrides))).toThrow(message);
			expect(() => executeWorkerTask(sweepTask(overrides))).toThrow(message);
		}
		expect(() =>
			executeWorkerTask(gradientTask({ weights: new Float64Array(K * C + 1) }))
		).toThrow('Softmax gradient task dimensions are invalid.');
	});

	test('multinomial L-BFGS with L2 reaches a tight gradient norm', () => {
		let state: Float64Array = new Float64Array(P);
		let historyS: Float64Array = new Float64Array(10 * P);
		let historyY: Float64Array = new Float64Array(10 * P);
		let historyRho: Float64Array = new Float64Array(10);
		let historyCount = 0;
		let gradientNorm = Infinity;
		for (let iteration = 0; iteration < 500 && gradientNorm > 1e-10; iteration++) {
			const output = executeWorkerTask({
				kind: 'logistic-lbfgs-step',
				...base,
				state,
				historyS,
				historyY,
				historyRho,
				historyCount,
				l2Rate: 0.1,
				objective: 'multinomial'
			});
			expect(output.length).toBe(22 * P + 14);
			state = output.slice(0, P);
			gradientNorm = output[P + 1]!;
			historyCount = output[P + 2]!;
			let offset = P + 3 + P;
			historyS = output.slice(offset, (offset += 10 * P));
			historyY = output.slice(offset, (offset += 10 * P));
			historyRho = output.slice(offset, offset + 10);
		}
		expect(gradientNorm).toBeLessThanOrEqual(1e-8);
		const check = softmaxObjectiveGradient(base, state, 0.1, 0);
		expect(Math.max(...Array.from(check.gradient, Math.abs))).toBeLessThanOrEqual(1e-8);
	});

	test('multinomial coordinate descent decreases the loss and satisfies KKT with L1', () => {
		const noisy = buildFixture((i, j) =>
			j === C - 1
				? (random() - 0.5) * 0.002
				: (random() - 0.5) * 2 + (labels[i]! === j ? 2 : 0)
		);
		const atZero = softmaxObjectiveGradient(noisy, new Float64Array(P), 0, 0).gradient;
		let largest = 0;
		let irrelevant = 0;
		for (let k = 0; k < K; k++)
			for (let j = 0; j < C; j++) {
				const value = Math.abs(atZero[k * (C + 1) + j]!);
				if (j === C - 1) irrelevant = Math.max(irrelevant, value);
				else largest = Math.max(largest, value);
			}
		const l1Rate = 0.5 * largest;
		expect(l1Rate).toBeLessThan(largest);
		expect(irrelevant).toBeLessThan(l1Rate);
		let state: Float64Array = new Float64Array(P);
		let previous = Infinity;
		let maxKkt = Infinity;
		for (let sweep = 0; sweep < 400 && maxKkt > 1e-8; sweep++) {
			const output = executeWorkerTask({
				kind: 'logistic-coordinate-sweep',
				...noisy,
				state,
				l1Rate,
				l2Rate: 0.05,
				objective: 'multinomial'
			});
			expect(output.length).toBe(P + 2);
			state = output.slice(0, P);
			expect(output[P]!).toBeLessThanOrEqual(previous + 1e-12);
			previous = output[P]!;
			maxKkt = output[P + 1]!;
		}
		expect(maxKkt).toBeLessThanOrEqual(1e-6);
		for (let k = 0; k < K; k++) expect(Math.abs(state[k * (C + 1) + C - 1]!)).toBe(0);
		const magnitudes = Array.from({ length: K * C }, (_, index) =>
			Math.abs(state[Math.floor(index / C) * (C + 1) + (index % C)]!)
		);
		expect(Math.max(...magnitudes)).toBeGreaterThanOrEqual(0.05);
	});
});

describe('L-BFGS trial acceptance', () => {
	const exactBound = (f0: number, slope: number, rate: number) => f0 + 1e-4 * rate * slope;

	test('accepts an exact Armijo pass', () => {
		expect(lbfgsTrialAcceptable(1, -1, 1, 1 - 1e-3, 10)).toBe(true);
	});

	test('accepts a rounding-level change that the exact test rejects', () => {
		const f0 = 0.9895636767145367;
		const slope = -1.0977401976328456e-16;
		const candidate = f0 + 1.1102230246251565e-16;
		expect(candidate).toBeGreaterThan(exactBound(f0, slope, 1));
		expect(lbfgsTrialAcceptable(f0, slope, 1, candidate, -6.672382391740675e-17)).toBe(true);
	});

	test('rejects an overshooting slope inside the loss allowance', () => {
		const candidate = 1 + Number.EPSILON;
		expect(candidate).toBeGreaterThan(exactBound(1, -1e-16, 1));
		expect(lbfgsTrialAcceptable(1, -1e-16, 1, candidate, 1e-15)).toBe(false);
	});

	test('rejects a loss beyond the allowance', () => {
		expect(lbfgsTrialAcceptable(1, -1e-16, 1, 1 + 2e-10, -1e-16)).toBe(false);
	});

	test('scales the allowance with the magnitude of the loss', () => {
		expect(1e6 + 5e-5).toBeGreaterThan(exactBound(1e6, -1e-20, 1));
		expect(1e6 + 2e-4).toBeGreaterThan(exactBound(1e6, -1e-20, 1));
		expect(lbfgsTrialAcceptable(1e6, -1e-20, 1, 1e6 + 5e-5, 0)).toBe(true);
		expect(lbfgsTrialAcceptable(1e6, -1e-20, 1, 1e6 + 2e-4, 0)).toBe(false);
	});

	test('rejects NaN candidates', () => {
		expect(lbfgsTrialAcceptable(1, -1e-16, 1, Number.NaN, -1e-16)).toBe(false);
		expect(lbfgsTrialAcceptable(1, -1e-16, 1, 1 + Number.EPSILON, Number.NaN)).toBe(false);
	});
});
