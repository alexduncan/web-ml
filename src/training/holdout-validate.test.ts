import 'fake-indexeddb/auto';
import { TrainingError } from './errors';
import { describe, expect, spyOn, test } from 'bun:test';
import { array, reshape, type NDArrayCore } from 'numpy-ts/core';
import { SVC } from '../models/support-vector-machines/support-vector-classifier';
import { LogisticRegression } from '../models/linear/logistic-regression';
import { DecisionTreeClassifier } from '../models/trees/decision-tree-classifier';
import { ArrayDatasetProvider } from './DatasetProvider';
import {
	holdoutValidate,
	type HoldoutValidationRequest,
	type HoldoutValidationResult
} from './holdout-validate';
import { crossValidate } from './cross-validate';
import { encodeTabularFeatures, FittedTabularPreprocessor } from './tabular-preprocessing';
import type { FittedModelContext } from './fitted-model-hook';
import type { NumericTensor } from '../types';
import { createTrainingClient } from './training-client';
import type { TrainingClient } from './types';
import { stratifiedTrainTestSplit } from './partitions';
import { createPartitionPlan, partitionPlanFromAssignments } from './partition-plan';
import { rawSource } from '../../test/tabular-fixtures';
const targets = new Float64Array([0, 0, 0, 0, 1, 1, 1, 1]);
const data = () =>
	new ArrayDatasetProvider(8, 1, 1, new Float64Array([0, 1, 2, 3, 4, 5, 6, 7]), targets);
async function collect<T>(events: AsyncIterable<T>): Promise<T[]> {
	const out: T[] = [];
	for await (const e of events) out.push(e);
	return out;
}
describe('holdoutValidate', () => {
	describe('reusable partition plans', () => {
		const algorithm = 'decision-tree-classifier' as const;
		const split = { testRatio: 0.5, randomState: 7 };
		const plan = createPartitionPlan({ kind: 'holdout', targets, ...split });

		test('matches the seeded split and key with and without preprocessing', async () => {
			const preprocessing = {
				columns: [{ name: 'x', kind: 'numeric' }],
				standardize: true
			} as const;
			for (const transform of [undefined, preprocessing]) {
				const seeded = await holdoutValidate({
					algorithm,
					data: data(),
					...split,
					preprocessing: transform
				}).result;
				const planned = await holdoutValidate({
					algorithm,
					data: data(),
					partitions: plan,
					preprocessing: transform
				}).result;
				expect(seeded.partitionKey).toBe(plan.partitionKey);
				expect(planned.partitionKey).toBe(plan.partitionKey);
				expect(planned.validationIndices).toEqual(plan.validationIndices);
				expect(seeded.validationIndices).toEqual(plan.validationIndices);
				expect(planned.trainIndices).toEqual(seeded.trainIndices);
				expect(planned.diagnostics).toEqual(seeded.diagnostics);
				expect(planned.validationIndices).not.toBe(plan.validationIndices);
			}
		});

		test('reports plan and binding errors before the fit starts', async () => {
			const request = { algorithm, data: data(), partitions: plan };
			const changed = new ArrayDatasetProvider(
				8,
				1,
				1,
				Float64Array.of(0, 1, 2, 3, 4, 5, 6, 7),
				Float64Array.of(1, 0, 0, 0, 1, 1, 1, 1)
			);
			const kFold = createPartitionPlan({
				kind: 'k-fold',
				task: 'classification',
				folds: 2,
				targets
			});
			const cases: readonly [unknown, string][] = [
				[{ ...request, partitions: kFold }, 'partitions must be a holdout partition plan.'],
				[{ ...request, randomState: 0 }, 'partitions cannot be combined with randomState.'],
				[{ ...request, testRatio: 0.5 }, 'partitions cannot be combined with testRatio.'],
				[
					{
						...request,
						data: {
							sampleCount: 7,
							featureCount: 1,
							targetCount: 1,
							async load() {
								throw new Error('row checks must precede data loading');
							}
						}
					},
					'The partition plan expects 8 rows, but the data has 7.'
				],
				[
					{ ...request, data: changed },
					'The partition plan does not match the dataset targets.'
				]
			];
			for (const [invalidRequest, message] of cases) {
				const run = holdoutValidate(invalidRequest as HoldoutValidationRequest);
				const error = { code: 'invalid-request', message };
				await expect(run.result).rejects.toMatchObject(error);
				expect(await collect(run.events)).toEqual([{ type: 'failed', error }]);
			}
		});

		test('checks priors on the actual training complement before fold-start', async () => {
			const partitions = partitionPlanFromAssignments({
				kind: 'holdout',
				targets,
				validationIndices: Uint32Array.of(4, 5, 6, 7)
			});
			if (partitions.kind !== 'holdout') throw new Error('expected holdout plan');
			const run = holdoutValidate({
				algorithm: 'gaussian-nb',
				data: data(),
				classLabels: ['no', 'yes'],
				options: { priors: [0.5, 0.5] },
				partitions
			});
			const error = {
				code: 'invalid-request',
				message:
					'gaussian-nb requires at least two observed classes in the holdout training partition.'
			};
			await expect(run.result).rejects.toMatchObject(error);
			expect(await collect(run.events)).toEqual([{ type: 'failed', error }]);
		});
	});

	test('exposes a fitted datetime transform and hook mapping', async () => {
		const schema = [
			{ name: 'x', kind: 'numeric' },
			{ name: 'c', kind: 'categorical' },
			{ name: 'when', kind: 'datetime' }
		] as const;
		const labels = Array.from({ length: 12 }, (_, i) => i % 2);
		const source = rawSource(
			labels.map((_, i) => [
				i,
				i % 2 ? 'a' : 'b',
				i === 0 ? null : 1704067200000 + i * 86400000
			]),
			schema,
			labels
		);
		let hookColumns: unknown;
		const result = await holdoutValidate(
			{
				algorithm: 'logistic-regression',
				options: { solver: 'sgd', maxIter: 3 },
				data: source.make('provider') as ArrayDatasetProvider,
				testRatio: 0.25,
				randomState: 5,
				returnFit: true,
				preprocessing: { columns: source.columns }
			},
			{
				onModel: (model, context) => {
					const p = context.preprocessing!;
					hookColumns = p.outputColumns;
					expect(
						p.outputColumns.filter((column) => column.role === 'datetime')
					).toHaveLength(5);
					expect(p.featureNamesOut.length).toBe(model.coef_!.shape.at(-1));
				}
			}
		).result;
		expect(result.outputColumns).toEqual(hookColumns);
		expect(result.fit!.outputColumns).toEqual(result.outputColumns);
		expect(result.fit!.featureNamesOut).toEqual(result.featureNamesOut);
		expect(result.featureNamesOut!.length).toBe(
			(result.fit!.model as LogisticRegression).coef_!.shape.at(-1)
		);
	});
	test('releases extraction views on success, failure and cancellation', async () => {
		for (const mode of ['success', 'failure', 'cancel'] as const) {
			const controller = new AbortController();
			const views: ReturnType<typeof spyOn>[] = [];
			const predict = spyOn(DecisionTreeClassifier.prototype, 'predict').mockImplementation(
				(x) => {
					if ((new Error().stack ?? '').includes('extractClassificationStep'))
						views.push(
							spyOn((x as unknown as { _raw: NDArrayCore })._raw ?? x, 'dispose')
						);
					if (mode === 'failure') throw new Error('prediction failed');
					if (mode === 'cancel') controller.abort();
					return Array.from({ length: x.shape[0]! }, () => 0);
				}
			);
			try {
				const run = holdoutValidate(
					{
						algorithm: 'decision-tree-classifier',
						data: data(),
						testRatio: 0.5,
						evaluation: { outputs: true }
					},
					{ signal: controller.signal }
				);
				const [result] = await Promise.allSettled([run.result, run.trainingMetrics]);
				expect(result.status).toBe(mode === 'success' ? 'fulfilled' : 'rejected');
				expect(views.length).toBeGreaterThan(0);
				for (const view of views) expect(view).toHaveBeenCalledTimes(1);
			} finally {
				predict.mockRestore();
			}
		}
	});
	test('maps inferred axis, prior gather and indexed batch allocation failures', async () => {
		for (const site of ['axis', 'prior', 'batch'] as const) {
			const source = data();
			const originalFrom = Array.from;
			const originalIntFrom = Int32Array.from;
			let injected = false;
			const arrayFrom = spyOn(Array, 'from').mockImplementation(((
				input: ArrayLike<unknown>,
				map?: (value: unknown, index: number) => unknown
			) => {
				const stack = new Error().stack ?? '';
				if (
					(site === 'axis' &&
						!(input instanceof Uint32Array) &&
						input.length === 2 &&
						stack.includes('runHoldout')) ||
					(site === 'prior' &&
						input instanceof Uint32Array &&
						stack.includes('runHoldout'))
				) {
					injected = true;
					throw new RangeError('allocation failed');
				}
				return map ? originalFrom(input, map) : originalFrom(input);
			}) as typeof Array.from);
			const intFrom = spyOn(Int32Array, 'from').mockImplementation(((
				input: ArrayLike<number>
			) => {
				if (site === 'batch' && (new Error().stack ?? '').includes('cross-validation.ts')) {
					injected = true;
					throw new RangeError('allocation failed');
				}
				return originalIntFrom.call(Int32Array, input);
			}) as typeof Int32Array.from);
			const train = spyOn(
				Object.getPrototypeOf(createTrainingClient()) as TrainingClient,
				'train'
			);
			try {
				const run = holdoutValidate({
					algorithm: 'decision-tree-classifier',
					data: source,
					testRatio: 0.5
				});
				const events = collect(run.events);
				const [a, b] = await Promise.allSettled([run.result, run.trainingMetrics]);
				expect([site, injected]).toEqual([site, true]);
				expect(a).toMatchObject({
					status: 'rejected',
					reason: { code: 'wasm-out-of-memory' }
				});
				if (a.status !== 'rejected' || b.status !== 'rejected')
					throw new Error('Expected rejection');
				expect(a.reason).toBe(b.reason);
				expect(a.reason).toBeInstanceOf(TrainingError);
				const terminal = (await events).filter((event) =>
					['failed', 'completed', 'cancelled'].includes(event.type)
				);
				expect(terminal).toHaveLength(1);
				expect(terminal[0]).toMatchObject({
					type: 'failed',
					error: { code: 'wasm-out-of-memory' }
				});
				expect(injected).toBe(true);
				if (site !== 'batch') expect(train).not.toHaveBeenCalled();
			} finally {
				arrayFrom.mockRestore();
				intFrom.mockRestore();
				train.mockRestore();
			}
		}
	});
	test('maps scoring remap and batch allocation failures and disposes the fit', async () => {
		for (const site of ['offsets', 'widths', 'batch', 'lookup', 'table'] as const) {
			const client = Object.getPrototypeOf(createTrainingClient()) as TrainingClient;
			const originalTrain = client.train;
			const OriginalInt32 = globalThis.Int32Array;
			const OriginalFloat64 = globalThis.Float64Array;
			const OriginalMap = globalThis.Map;
			const originalMap = Array.prototype.map;
			let arrayMap: ReturnType<typeof spyOn> | undefined;
			let arrays = 0;

			let injected = false;
			const train = spyOn(client, 'train').mockImplementation(function (...args) {
				const run = originalTrain.apply(this, args);
				return {
					...run,
					result: run.result.then((fit) => {
						if (site === 'offsets' || site === 'widths')
							globalThis.Int32Array = new Proxy(OriginalInt32, {
								construct(target, args, newTarget) {
									if (
										(new Error().stack ?? '').includes('transformCoded') &&
										++arrays === (site === 'offsets' ? 1 : 2)
									) {
										injected = true;
										throw new RangeError('allocation failed');
									}
									return Reflect.construct(target, args, newTarget);
								}
							});
						else if (site === 'lookup')
							globalThis.Map = new Proxy(OriginalMap, {
								construct(target, args, newTarget) {
									if ((new Error().stack ?? '').includes('transformCoded')) {
										injected = true;
										throw new RangeError('allocation failed');
									}
									return Reflect.construct(target, args, newTarget);
								}
							});
						else if (site === 'table')
							arrayMap = spyOn(Array.prototype, 'map').mockImplementation(function (
								...args
							) {
								if ((new Error().stack ?? '').includes('transformCoded')) {
									injected = true;
									throw new RangeError('allocation failed');
								}
								return originalMap.apply(this, args);
							});
						else
							globalThis.Float64Array = new Proxy(OriginalFloat64, {
								construct(target, args, newTarget) {
									if (
										(new Error().stack ?? '').includes(
											'extractClassificationStep'
										)
									) {
										injected = true;
										throw new RangeError('allocation failed');
									}
									return Reflect.construct(target, args, newTarget);
								}
							});
						return fit;
					})
				} as typeof run;
			});
			const dispose = spyOn(SVC.prototype, 'dispose');
			try {
				const run = holdoutValidate({
					algorithm: 'support-vector-classifier',
					data: new ArrayDatasetProvider(
						8,
						1,
						1,
						new Float64Array([0, 1, 0, 1, 0, 1, 0, 1]),
						targets
					),
					testRatio: 0.5,
					options: { kernel: 'linear', probability: true },
					preprocessing: {
						columns: [{ name: 'x', kind: 'categorical', categories: ['a', 'b'] }]
					},
					evaluation: { outputs: true }
				});
				const events = collect(run.events);
				const [a, b] = await Promise.allSettled([run.result, run.trainingMetrics]);
				expect([site, injected]).toEqual([site, true]);
				expect(a).toMatchObject({
					status: 'rejected',
					reason: { code: 'wasm-out-of-memory' }
				});
				if (a.status !== 'rejected' || b.status !== 'rejected')
					throw new Error('Expected rejection');
				expect(a.reason).toBe(b.reason);
				expect(a.reason).toBeInstanceOf(TrainingError);
				const terminal = (await events).filter((event) =>
					['failed', 'completed', 'cancelled'].includes(event.type)
				);
				expect(terminal).toHaveLength(1);
				expect(terminal[0]).toMatchObject({
					type: 'failed',
					error: { code: 'wasm-out-of-memory' }
				});
				expect(dispose).toHaveBeenCalledTimes(1);
			} finally {
				globalThis.Float64Array = OriginalFloat64;
				globalThis.Map = OriginalMap;
				arrayMap?.mockRestore();
				globalThis.Int32Array = OriginalInt32;
				train.mockRestore();
				dispose.mockRestore();
			}
		}
	});
	test('preserves RangeErrors from a caller provider and estimator', async () => {
		for (const site of ['provider', 'estimator'] as const) {
			const failure = new RangeError(site);
			const source = data();
			const load =
				site === 'provider'
					? spyOn(source, 'load').mockImplementation(async () => {
							throw failure;
						})
					: undefined;
			const predict =
				site === 'estimator'
					? spyOn(SVC.prototype, 'predict').mockImplementation(() => {
							throw failure;
						})
					: undefined;
			const dispose = spyOn(SVC.prototype, 'dispose');
			try {
				const run = holdoutValidate({
					algorithm: 'support-vector-classifier',
					data: source,
					testRatio: 0.5,
					options: { kernel: 'linear', probability: true },
					evaluation: { outputs: true }
				});
				const events = collect(run.events);
				const [a, b] = await Promise.allSettled([run.result, run.trainingMetrics]);
				if (a.status !== 'rejected' || b.status !== 'rejected')
					throw new Error('Expected rejection');
				expect(a.reason).toBe(failure);
				expect(b.reason).toBe(failure);
				expect((await events).at(-1)).toMatchObject({
					type: 'failed',
					error: { code: 'numerical-failure' }
				});
				expect(dispose).toHaveBeenCalledTimes(site === 'estimator' ? 1 : 0);
			} finally {
				load?.mockRestore();
				predict?.mockRestore();
				dispose.mockRestore();
			}
		}
	});
	test('preserves unrelated splitter errors', async () => {
		const source = data();
		const original = globalThis.Uint8Array;
		const failure = new Error('unrelated failure');
		globalThis.Uint8Array = new Proxy(original, {
			construct(target, args, newTarget) {
				if (args[0] === 8) throw failure;
				return Reflect.construct(target, args, newTarget);
			}
		});
		try {
			const run = holdoutValidate({
				algorithm: 'decision-tree-classifier',
				data: source,
				testRatio: 0.5
			});
			const events = collect(run.events);
			const [a, b] = await Promise.allSettled([run.result, run.trainingMetrics]);
			if (a.status !== 'rejected' || b.status !== 'rejected')
				throw new Error('Expected rejection');
			expect(a.reason).toBe(failure);
			expect(b.reason).toBe(failure);
			expect((await events).at(-1)).toMatchObject({
				type: 'failed',
				error: { code: 'numerical-failure' }
			});
		} finally {
			globalThis.Uint8Array = original;
		}
	});

	test('maps splitter allocation failures before dispatch', async () => {
		for (const kind of ['mask', 'train', 'test'] as const) {
			const source = data();
			const client = Object.getPrototypeOf(createTrainingClient()) as TrainingClient;
			const train = spyOn(client, 'train');
			const OriginalUint8 = globalThis.Uint8Array;
			const OriginalUint32 = globalThis.Uint32Array;
			let count = 0;
			globalThis.Uint8Array = new Proxy(OriginalUint8, {
				construct(target, args, newTarget) {
					if (kind === 'mask' && args[0] === 8) throw new RangeError('allocation failed');
					return Reflect.construct(target, args, newTarget);
				}
			});
			globalThis.Uint32Array = new Proxy(OriginalUint32, {
				construct(target, args, newTarget) {
					if (
						args[0] === 4 &&
						++count === (kind === 'train' ? 1 : kind === 'test' ? 2 : -1)
					)
						throw new RangeError('allocation failed');
					return Reflect.construct(target, args, newTarget);
				}
			});
			try {
				const run = holdoutValidate({
					algorithm: 'decision-tree-classifier',
					data: source,
					testRatio: 0.5
				});
				const events = collect(run.events);
				const [a, b] = await Promise.allSettled([run.result, run.trainingMetrics]);
				expect(a).toMatchObject({
					status: 'rejected',
					reason: { code: 'wasm-out-of-memory' }
				});
				if (a.status !== 'rejected' || b.status !== 'rejected')
					throw new Error('Expected rejection');
				expect(a.reason).toBe(b.reason);
				expect((await events).at(-1)).toMatchObject({
					type: 'failed',
					error: { code: 'wasm-out-of-memory' }
				});
				expect(train).not.toHaveBeenCalled();
			} finally {
				globalThis.Uint8Array = OriginalUint8;
				globalThis.Uint32Array = OriginalUint32;
				train.mockRestore();
			}
		}
	});

	test('uses the splitter, emits events and returns reports and baselines', async () => {
		const request = {
			algorithm: 'decision-tree-classifier',
			data: data(),
			testRatio: 0.5,
			randomState: 7,
			classLabels: ['a', 'b'],
			evaluation: {
				outputs: true,
				reports: true,
				trainingReports: true,
				baselines: ['most-frequent', 'stratified']
			}
		} as const;
		const run = holdoutValidate(request),
			events = collect(run.events);
		const [result, timing] = await Promise.all([run.result, run.trainingMetrics]);
		const split = stratifiedTrainTestSplit(targets, { testRatio: 0.5, randomState: 7 });
		expect(result.trainIndices).toEqual(split.trainIndices);
		expect(result.validationIndices).toEqual(split.testIndices);
		expect(result.evaluation!.outputs!.sourceRowIndex).toEqual(split.testIndices);
		expect(result.evaluation!.reports!.partitions[0]).toEqual(
			result.evaluation!.reports!.pooled
		);
		expect(result.evaluation!.trainingReports).toHaveLength(1);
		expect(result.evaluation!.baselines).toHaveLength(2);
		expect(Object.keys(timing)).toEqual(['durationMs']);
		const e = await events;
		expect(e[0]).toEqual({ type: 'fold-start', foldIndex: 0, foldCount: 1 });
		expect(e.at(-2)).toEqual({
			type: 'fold-complete',
			foldIndex: 0,
			score: result.diagnostics.accuracy,
			meanScore: result.diagnostics.accuracy
		});
		expect(e.at(-1)).toEqual({ type: 'completed' });
	});
	test('rejects off-axis predictions as numerical failures', async () => {
		const prediction = spyOn(DecisionTreeClassifier.prototype, 'predict').mockImplementation(
			(x) => Array.from({ length: x.shape[0]! }, () => 'outside')
		);
		try {
			const run = holdoutValidate({
				algorithm: 'decision-tree-classifier',
				data: data(),
				testRatio: 0.5,
				evaluation: { outputs: true }
			});
			const events = collect(run.events);
			await expect(run.result).rejects.toMatchObject({ code: 'numerical-failure' });
			expect((await events).at(-1)).toMatchObject({
				type: 'failed',
				error: { code: 'numerical-failure' }
			});
		} finally {
			prediction.mockRestore();
		}
	});
	test('reports unsafe source extents before loading', async () => {
		let loaded = false;
		const source = {
			sampleCount: Number.MAX_SAFE_INTEGER,
			featureCount: 2,
			targetCount: 1,
			load: async () => {
				loaded = true;
			}
		};
		const run = holdoutValidate({
			algorithm: 'decision-tree-classifier',
			data: source,
			testRatio: 0.5,
			evaluation: { outputs: true }
		});
		const events = collect(run.events);
		const [a, b] = await Promise.allSettled([run.result, run.trainingMetrics]);
		expect(a).toMatchObject({ status: 'rejected', reason: { code: 'wasm-out-of-memory' } });
		if (a.status !== 'rejected' || b.status !== 'rejected')
			throw new Error('Expected rejection');
		expect(a.reason).toBe(b.reason);
		expect((await events).at(-1)).toMatchObject({
			type: 'failed',
			error: { code: 'wasm-out-of-memory' }
		});
		expect(loaded).toBe(false);
	});
	test('maps output-copy allocation failure and disposes the fit', async () => {
		const original = SVC.prototype.predictProba;
		let slice: ReturnType<typeof spyOn> | undefined;
		const probabilities = spyOn(SVC.prototype, 'predictProba').mockImplementation(function (
			...args
		) {
			const result = original.apply(this, args);
			slice = spyOn(Uint32Array.prototype, 'slice').mockImplementation(() => {
				throw new RangeError('allocation failed');
			});
			return result;
		});
		const dispose = spyOn(SVC.prototype, 'dispose');
		try {
			const run = holdoutValidate({
				algorithm: 'support-vector-classifier',
				data: data(),
				testRatio: 0.5,
				options: { kernel: 'linear', probability: true },
				evaluation: { outputs: true }
			});
			const events = collect(run.events);
			const [a, b] = await Promise.allSettled([run.result, run.trainingMetrics]);
			expect(a).toMatchObject({ status: 'rejected', reason: { code: 'wasm-out-of-memory' } });
			if (a.status !== 'rejected' || b.status !== 'rejected')
				throw new Error('Expected rejection');
			expect(a.reason).toBe(b.reason);
			expect((await events).at(-1)).toMatchObject({
				type: 'failed',
				error: { code: 'wasm-out-of-memory' }
			});
			expect(dispose).toHaveBeenCalledTimes(1);
		} finally {
			slice?.mockRestore();
			probabilities.mockRestore();
			dispose.mockRestore();
		}
	});
	test('maps pooled output allocation failure and disposes the fit', async () => {
		const original = SVC.prototype.predictProba;
		let allocation: ReturnType<typeof spyOn> | undefined;
		const probabilities = spyOn(SVC.prototype, 'predictProba').mockImplementation(function (
			...args
		) {
			const result = original.apply(this, args);
			allocation = spyOn(Uint32Array, 'from').mockImplementation(() => {
				throw new RangeError('allocation failed');
			});
			return result;
		});
		const dispose = spyOn(SVC.prototype, 'dispose');
		try {
			const run = holdoutValidate({
				algorithm: 'support-vector-classifier',
				data: data(),
				testRatio: 0.5,
				options: { kernel: 'linear', probability: true },
				evaluation: { outputs: true }
			});
			const events = collect(run.events);
			const [a, b] = await Promise.allSettled([run.result, run.trainingMetrics]);
			expect(a).toMatchObject({ status: 'rejected', reason: { code: 'wasm-out-of-memory' } });
			if (a.status !== 'rejected' || b.status !== 'rejected')
				throw new Error('Expected rejection');
			expect(a.reason).toBe(b.reason);
			expect((await events).at(-1)).toMatchObject({
				type: 'failed',
				error: { code: 'wasm-out-of-memory' }
			});
			expect(dispose).toHaveBeenCalledTimes(1);
		} finally {
			allocation?.mockRestore();
			probabilities.mockRestore();
			dispose.mockRestore();
		}
	});
	test('maps extraction-buffer allocation failure and disposes the fit', async () => {
		const proto = Object.getPrototypeOf(createTrainingClient()) as TrainingClient;
		const originalTrain = proto.train;
		const OriginalFloat64Array = globalThis.Float64Array;
		const train = spyOn(proto, 'train').mockImplementation(function (...args) {
			const run = originalTrain.apply(this, args);
			return {
				...run,
				result: run.result.then((fit) => {
					globalThis.Float64Array = new Proxy(OriginalFloat64Array, {
						construct(target, args, newTarget) {
							if (args[0] === 8) throw new RangeError('allocation failed');
							return Reflect.construct(target, args, newTarget);
						}
					});
					return fit;
				})
			} as typeof run;
		});
		const dispose = spyOn(SVC.prototype, 'dispose');
		try {
			const run = holdoutValidate({
				algorithm: 'support-vector-classifier',
				data: data(),
				testRatio: 0.5,
				options: { kernel: 'linear', probability: true },
				evaluation: { outputs: true }
			});
			const events = collect(run.events);
			const [a, b] = await Promise.allSettled([run.result, run.trainingMetrics]);
			expect(a).toMatchObject({ status: 'rejected', reason: { code: 'wasm-out-of-memory' } });
			if (a.status !== 'rejected' || b.status !== 'rejected')
				throw new Error('Expected rejection');
			expect(a.reason).toBe(b.reason);
			expect((await events).at(-1)).toMatchObject({
				type: 'failed',
				error: { code: 'wasm-out-of-memory' }
			});
			expect(dispose).toHaveBeenCalledTimes(1);
		} finally {
			globalThis.Float64Array = OriginalFloat64Array;
			train.mockRestore();
			dispose.mockRestore();
		}
	});
	test('dispatches the splitter training rows in one fit', async () => {
		const client = Object.getPrototypeOf(createTrainingClient()) as TrainingClient;
		const original = client.train;
		const x: number[] = [],
			y: number[] = [];
		const train = spyOn(client, 'train').mockImplementation(function (request, options) {
			const batches = request.data.batches;
			const captured = (async function* () {
				for await (const batch of batches) {
					x.push(...batch.features);
					y.push(...batch.targets!);
					yield batch;
				}
			})();
			return original.call(
				this,
				{ ...request, data: { ...request.data, batches: captured } } as typeof request,
				options
			);
		});
		try {
			const result = await holdoutValidate({
				algorithm: 'decision-tree-classifier',
				data: data(),
				testRatio: 0.5,
				randomState: 7
			}).result;
			const split = stratifiedTrainTestSplit(targets, { testRatio: 0.5, randomState: 7 });
			expect(train).toHaveBeenCalledTimes(1);
			expect(result.trainIndices).toEqual(split.trainIndices);
			expect(x).toEqual(Array.from(split.trainIndices));
			expect(y).toEqual(Array.from(split.trainIndices, (row) => targets[row]!));
		} finally {
			train.mockRestore();
		}
	});
	test('duration includes loading and model cleanup', async () => {
		let ticks = 0;
		const now = spyOn(performance, 'now').mockImplementation(() => ++ticks);
		const originalDispose = SVC.prototype.dispose;
		const dispose = spyOn(SVC.prototype, 'dispose').mockImplementation(function () {
			ticks += 20;
			return originalDispose.call(this);
		});
		const client = Object.getPrototypeOf(createTrainingClient()) as TrainingClient;
		const originalTrain = client.train;
		const train = spyOn(client, 'train').mockImplementation(function (request, options) {
			const run = originalTrain.call(this, request, options);
			return {
				...run,
				result: run.result.then((value) => {
					ticks += 20;
					return value;
				})
			} as typeof run;
		});
		const originalPredict = SVC.prototype.predict;
		const predict = spyOn(SVC.prototype, 'predict').mockImplementation(function (...args) {
			ticks += 30;
			return originalPredict.apply(this, args);
		});
		const source = data();
		const originalLoad = source.load.bind(source);
		const load = spyOn(source, 'load').mockImplementation(async (...args) => {
			ticks += 10;
			return originalLoad(...args);
		});
		try {
			const run = holdoutValidate({
				algorithm: 'support-vector-classifier',
				data: source,
				testRatio: 0.5,
				options: { kernel: 'linear' }
			});
			const timing = await run.trainingMetrics;
			await run.result;
			expect(timing.durationMs).toBeGreaterThanOrEqual(80);
			expect(dispose).toHaveBeenCalledTimes(1);
		} finally {
			load.mockRestore();
			train.mockRestore();
			predict.mockRestore();
			dispose.mockRestore();
			now.mockRestore();
		}
	});
	test('uses the same frozen transform for validation and training reports', async () => {
		const states: string[] = [];
		const original = FittedTabularPreprocessor.prototype.transformCoded;
		const transform = spyOn(
			FittedTabularPreprocessor.prototype,
			'transformCoded'
		).mockImplementation(function (...args) {
			states.push(JSON.stringify(this.toJSON()));
			return original.apply(this, args);
		});
		try {
			const result = await holdoutValidate({
				algorithm: 'decision-tree-classifier',
				data: data(),
				testRatio: 0.5,
				preprocessing: { columns: [{ name: 'x', kind: 'numeric' }], standardize: true },
				evaluation: { reports: true, trainingReports: true }
			}).result;
			expect(result.featureNamesOut).toEqual(['["x"]']);
			expect(states.length).toBeGreaterThanOrEqual(2);
			expect(states.at(-2)).toBe(states.at(-1));
		} finally {
			transform.mockRestore();
		}
	});
	test('cancellation during scoring disposes the fit', async () => {
		const controller = new AbortController();
		const original = SVC.prototype.predict;
		const prediction = spyOn(SVC.prototype, 'predict').mockImplementation(function (...args) {
			const result = original.apply(this, args);
			controller.abort();
			return result;
		});
		const dispose = spyOn(SVC.prototype, 'dispose');
		try {
			const run = holdoutValidate(
				{
					algorithm: 'support-vector-classifier',
					data: data(),
					testRatio: 0.5,
					options: { kernel: 'linear' },
					evaluation: { outputs: true }
				},
				{ signal: controller.signal }
			);
			const events = collect(run.events);
			const [a, b] = await Promise.allSettled([run.result, run.trainingMetrics]);
			expect(a.status).toBe('rejected');
			expect(b.status).toBe('rejected');
			if (a.status === 'rejected' && b.status === 'rejected') expect(a.reason).toBe(b.reason);
			expect((await events).at(-1)).toEqual({ type: 'cancelled' });
			expect(dispose).toHaveBeenCalledTimes(1);
		} finally {
			prediction.mockRestore();
			dispose.mockRestore();
		}
	});
	test('skips probability and training-report work when not requested', async () => {
		const probabilities = spyOn(DecisionTreeClassifier.prototype, 'predictProba');
		try {
			const result = await holdoutValidate({
				algorithm: 'decision-tree-classifier',
				data: data(),
				testRatio: 0.5,
				evaluation: {}
			}).result;
			expect(probabilities).not.toHaveBeenCalled();
			expect(result.evaluation).toEqual({ classLabels: [0, 1], positiveLabel: 1 });
		} finally {
			probabilities.mockRestore();
		}
	});
	test('supports one-class decision trees', async () => {
		const one = new ArrayDatasetProvider(
			4,
			1,
			1,
			new Float64Array([0, 1, 2, 3]),
			new Float64Array([0, 0, 0, 0])
		);
		const result = await holdoutValidate({
			algorithm: 'decision-tree-classifier',
			data: one,
			classLabels: ['only'],
			testRatio: 0.5,
			evaluation: { outputs: true, reports: true }
		}).result;
		const report = result.evaluation!.reports!.pooled;
		expect(report.brierScore).toEqual({ available: true, value: 0 });
		expect(report.logLoss.available).toBe(true);
		expect(result.evaluation!.outputs!.positiveScores).toBeNull();
		expect(report.rocAuc).toEqual({
			available: false,
			reason: 'undefined-for-validation-classes'
		});
		expect(report.averagePrecision).toEqual(report.rocAuc);
		await expect(
			crossValidate({
				algorithm: 'decision-tree-classifier',
				data: one,
				folds: 2,
				scoring: 'accuracy',
				classLabels: ['only']
			}).result
		).rejects.toMatchObject({ code: 'invalid-request' });
	});
	test('rejects infeasible split and pre-abort with matching promises and terminal events', async () => {
		const bad = holdoutValidate({
			algorithm: 'decision-tree-classifier',
			data: data(),
			testRatio: 0.01
		});
		const e = collect(bad.events);
		const results = await Promise.allSettled([bad.result, bad.trainingMetrics]);
		expect(results[0]!.status).toBe('rejected');
		expect(results[1]!.status).toBe('rejected');
		if (results[0]!.status === 'rejected' && results[1]!.status === 'rejected')
			expect(results[0]!.reason).toBe(results[1]!.reason);
		expect((await e).at(-1)).toMatchObject({ type: 'failed' });
		const c = new AbortController();
		c.abort();
		const run = holdoutValidate(
			{ algorithm: 'decision-tree-classifier', data: data(), testRatio: 0.5 },
			{ signal: c.signal }
		);
		const events = collect(run.events);
		const rejected = await Promise.allSettled([run.result, run.trainingMetrics]);
		expect(rejected[0]).toMatchObject({ status: 'rejected', reason: { name: 'AbortError' } });
		expect((await events).at(-1)).toEqual({ type: 'cancelled' });
	});
});
describe('holdoutValidate onModel hook', () => {
	const wait = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));
	const rawRows = Array.from({ length: 16 }, (_, i) => [
		i * 1.5 + (i % 3),
		['a', 'b', 'c'][i % 3]!
	]);
	const tabularTargets = Float64Array.from({ length: 16 }, (_, i) => (i % 4 < 2 ? 0 : 1));
	const encoded = encodeTabularFeatures(rawRows, [
		{ name: 'x', kind: 'numeric' },
		{ name: 'c', kind: 'categorical' }
	]);
	const tabular = () => new ArrayDatasetProvider(16, 2, 1, encoded.features, tabularTargets);
	const unhandled = () => {
		const reasons: unknown[] = [];
		const listener = (reason: unknown) => reasons.push(reason);
		process.on('unhandledRejection', listener);
		return { reasons, stop: () => process.off('unhandledRejection', listener) };
	};
	const svc = {
		algorithm: 'support-vector-classifier' as const,
		testRatio: 0.5,
		options: { kernel: 'linear' as const }
	};
	const tensorProto = Object.getPrototypeOf(reshape(array([0]), [1, 1])) as {
		dispose(this: unknown): void;
	};
	/** Records every tensor disposal with the caller-controlled `settled` flag at that moment. */
	const trackTensorDisposals = () => {
		const calls: Array<{ target: unknown; settled: boolean }> = [];
		const state = { settled: false };
		const original = tensorProto.dispose;
		const spy = spyOn(tensorProto, 'dispose').mockImplementation(function (this: unknown) {
			calls.push({ target: this, settled: state.settled });
			return original.call(this);
		});
		return { calls, state, restore: () => spy.mockRestore() };
	};
	const trainSpy = () =>
		spyOn(Object.getPrototypeOf(createTrainingClient()) as TrainingClient, 'train');

	test('calls the hook once with fresh indices before fold-complete', async () => {
		let calls = 0;
		let context: FittedModelContext | undefined;
		const order: string[] = [];
		const run = holdoutValidate(
			{ algorithm: 'decision-tree-classifier', data: data(), testRatio: 0.5, randomState: 3 },
			{
				onModel: async (_model, c) => {
					calls += 1;
					context = c;
					await wait(5);
					order.push('hook-returned');
				}
			}
		);
		const events = (async () => {
			for await (const event of run.events) order.push(event.type);
		})();
		const result = await run.result;
		await events;
		expect(calls).toBe(1);
		if (context?.kind !== 'holdout') throw new Error('Expected holdout context');
		expect(context.preprocessing).toBeUndefined();
		expect(context.trainingIndices).toEqual(result.trainIndices);
		expect(context.validationIndices).toEqual(result.validationIndices);
		expect(context.trainingIndices.buffer).not.toBe(result.trainIndices.buffer);
		expect(context.validationIndices.buffer).not.toBe(result.validationIndices.buffer);
		const before = Array.from(result.trainIndices);
		context.trainingIndices.fill(99);
		expect(Array.from(result.trainIndices)).toEqual(before);
		expect(order.indexOf('hook-returned')).toBeLessThan(order.indexOf('fold-complete'));
	});

	test('hands over preprocessing matrices and the model reproduces the score', async () => {
		const seen: FittedTabularPreprocessor[] = [];
		const original = FittedTabularPreprocessor.prototype.transformCoded;
		const transform = spyOn(
			FittedTabularPreprocessor.prototype,
			'transformCoded'
		).mockImplementation(function (...args) {
			seen.push(this);
			return original.apply(this, args);
		});
		const tracker = trackTensorDisposals();
		let accuracy = Number.NaN;
		let snapshot:
			| { names: readonly string[]; training: NumericTensor; validation: NumericTensor }
			| undefined;
		try {
			const run = holdoutValidate(
				{
					algorithm: 'logistic-regression',
					data: tabular(),
					testRatio: 0.5,
					randomState: 5,
					preprocessing: { columns: encoded.columns, standardize: true }
				},
				{
					onModel: (model, context) => {
						if (context.kind !== 'holdout') throw new Error('Expected holdout');
						const p = context.preprocessing!;
						const training = p.trainingFeatures;
						const validation = p.validationFeatures!;
						snapshot = { names: p.featureNamesOut, training, validation };
						const predicted = model.predict(validation) as unknown[];
						const truth = Array.from(
							context.validationIndices,
							(row) => tabularTargets[row]!
						);
						accuracy =
							predicted.filter((value, i) => Number(value) === truth[i]).length /
							truth.length;
						return Promise.resolve().then(() => {
							tracker.state.settled = true;
						});
					}
				}
			);
			const result = await run.result;
			const snap = snapshot!;
			expect(snap.names).toEqual(result.featureNamesOut!);
			expect(snap.training.dtype).toBe('float64');
			expect(snap.validation.dtype).toBe('float64');
			expect(snap.training.shape).toEqual([result.trainIndices.length, snap.names.length]);
			expect(snap.validation.shape).toEqual([
				result.validationIndices.length,
				snap.names.length
			]);
			const expected = seen
				.at(-1)!
				.transform(Array.from(result.trainIndices, (row) => rawRows[row]!));
			expect(Array.from(snap.training.data)).toEqual(Array.from(expected.data));
			expect(accuracy).toBeCloseTo(result.diagnostics.accuracy, 12);
			for (const tensor of [snap.training, snap.validation]) {
				const own = tracker.calls.filter((call) => call.target === tensor);
				expect(own).toHaveLength(1);
				expect(own[0]!.settled).toBe(true);
			}
		} finally {
			tracker.restore();
			transform.mockRestore();
		}
	});

	test('without preprocessing, predictions on the caller rows reproduce the score', async () => {
		let accuracy = Number.NaN;
		const result = await holdoutValidate(
			{ algorithm: 'decision-tree-classifier', data: data(), testRatio: 0.5, randomState: 1 },
			{
				onModel: (model, context) => {
					if (context.kind !== 'holdout') throw new Error('Expected holdout');
					const rows = Array.from(context.validationIndices);
					const predicted = model.predict(rows.map((row) => [row]));
					accuracy =
						rows.filter((row, i) => predicted[i] === targets[row]).length / rows.length;
				}
			}
		).result;
		expect(accuracy).toBeCloseTo(result.diagnostics.accuracy, 12);
	});

	test('maps a throwing and a rejecting hook to callback-failed and disposes the fit once', async () => {
		for (const mode of ['throw', 'reject'] as const) {
			const cause = new Error(`boom ${mode}`);
			const dispose = spyOn(SVC.prototype, 'dispose');
			try {
				const run = holdoutValidate(
					{ ...svc, data: data() },
					{
						onModel: () => {
							if (mode === 'throw') throw cause;
							return Promise.reject(cause);
						}
					}
				);
				const events = collect(run.events);
				const [a, b] = await Promise.allSettled([run.result, run.trainingMetrics]);
				expect(a).toMatchObject({
					status: 'rejected',
					reason: { code: 'callback-failed' }
				});
				if (a.status !== 'rejected' || b.status !== 'rejected')
					throw new Error('Expected rejection');
				expect(a.reason).toBe(b.reason);
				expect(a.reason.message.startsWith('onModel hook failed:')).toBe(true);
				expect(a.reason.cause).toBe(cause);
				const terminal = (await events).filter((e) =>
					['failed', 'completed', 'cancelled'].includes(e.type)
				);
				expect(terminal.map((e) => e.type)).toEqual(['failed']);
				expect(dispose).toHaveBeenCalledTimes(1);
			} finally {
				dispose.mockRestore();
			}
		}
	});

	test('cancels while the hook is pending without waiting and disposes everything once', async () => {
		for (const how of ['signal', 'cancel'] as const) {
			const guard = unhandled();
			const controller = new AbortController();
			const dispose = spyOn(SVC.prototype, 'dispose');
			const tracker = trackTensorDisposals();
			const hookTensors: unknown[] = [];
			let release: (() => void) | undefined;
			let started!: () => void;
			const hookStarted = new Promise<void>((resolve) => (started = resolve));
			try {
				const run = holdoutValidate(
					{ ...svc, data: tabular(), preprocessing: { columns: encoded.columns } },
					{
						signal: controller.signal,
						onModel: (_model, context) => {
							hookTensors.push(
								context.preprocessing!.trainingFeatures,
								context.preprocessing!.validationFeatures!
							);
							started();
							return new Promise<void>((_, reject) => {
								release = () => reject(new Error('late failure'));
							});
						}
					}
				);
				const events = collect(run.events);
				await hookStarted;
				if (how === 'signal') controller.abort();
				else run.cancel();
				const [a, b] = await Promise.allSettled([run.result, run.trainingMetrics]);
				expect(a).toMatchObject({ status: 'rejected', reason: { name: 'AbortError' } });
				if (a.status === 'rejected' && b.status === 'rejected')
					expect(a.reason).toBe(b.reason);
				expect((await events).at(-1)).toEqual({ type: 'cancelled' });
				release?.();
				await wait(5);
				expect(dispose).toHaveBeenCalledTimes(1);
				expect(hookTensors).toHaveLength(2);
				for (const tensor of hookTensors)
					expect(tracker.calls.filter((call) => call.target === tensor)).toHaveLength(1);
				expect(guard.reasons).toEqual([]);
			} finally {
				tracker.restore();
				guard.stop();
				dispose.mockRestore();
			}
		}
	});

	test('makes no hook or train call for a pre-aborted run and rejects non-function hooks', async () => {
		const train = trainSpy();
		try {
			let called = false;
			const controller = new AbortController();
			controller.abort();
			const aborted = holdoutValidate(
				{ ...svc, data: data() },
				{ signal: controller.signal, onModel: () => void (called = true) }
			);
			await expect(aborted.result).rejects.toMatchObject({ name: 'AbortError' });
			await aborted.trainingMetrics.catch(() => undefined);
			expect(called).toBe(false);
			expect(train).not.toHaveBeenCalled();
			for (const bad of ['no', 1, {}]) {
				const run = holdoutValidate(
					{ ...svc, data: data() },
					{ onModel: bad as unknown as () => void }
				);
				await expect(run.result).rejects.toMatchObject({
					code: 'invalid-request',
					message: 'onModel must be a function.'
				});
				await run.trainingMetrics.catch(() => undefined);
			}
			expect(train).not.toHaveBeenCalled();
		} finally {
			train.mockRestore();
		}
	});

	test('counts hook time in end-to-end duration and never sends onModel to the worker', async () => {
		const train = trainSpy();
		try {
			const run = holdoutValidate({ ...svc, data: data() }, { onModel: () => wait(50) });
			const [metrics] = await Promise.all([run.trainingMetrics, run.result]);
			expect(metrics.durationMs).toBeGreaterThanOrEqual(45);
			expect(train).toHaveBeenCalledTimes(1);
			expect('onModel' in (train.mock.calls[0]![0] as object)).toBe(false);
		} finally {
			train.mockRestore();
		}
	});
});
describe('holdoutValidate returnFit', () => {
	const wait = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));
	const count = 20;
	const fitTargets = Float64Array.from({ length: count }, (_, i) => i % 2);
	const split = stratifiedTrainTestSplit(fitTargets, { testRatio: 0.4, randomState: 11 });
	const heldOut = new Set(split.testIndices);
	// Held-out rows carry a numeric outlier, a missing value and a category unseen in training.
	const fitRows = Array.from({ length: count }, (_, i) => {
		const x = heldOut.has(i) ? (i === split.testIndices[0] ? 1000 : i) : i * 0.5 + 1;
		const category = heldOut.has(i)
			? i === split.testIndices[1]
				? 'z'
				: 'a'
			: ['a', 'b'][i % 2]!;
		return [i === split.testIndices[2] ? null : x, category];
	});
	const fitEncoded = encodeTabularFeatures(fitRows, [
		{ name: 'x', kind: 'numeric' },
		{ name: 'c', kind: 'categorical' }
	]);
	const fitData = () => new ArrayDatasetProvider(count, 2, 1, fitEncoded.features, fitTargets);
	test('propagates unseen holdout categories or ignores them as configured', async () => {
		for (const unknown of ['error', 'ignore'] as const) {
			const run = holdoutValidate({
				algorithm: 'decision-tree-classifier',
				data: fitData(),
				testRatio: 0.4,
				randomState: 11,
				returnFit: true,
				preprocessing: {
					columns: fitEncoded.columns,
					categorical: { encoding: { kind: 'one-hot', unknown } }
				}
			});
			const [outcome] = await Promise.allSettled([run.result, run.trainingMetrics]);
			if (unknown === 'ignore') {
				expect(outcome.status).toBe('fulfilled');
				if (outcome.status === 'fulfilled')
					expect(outcome.value.fit!.outputColumns).toEqual(outcome.value.outputColumns!);
			} else {
				expect(outcome.status).toBe('rejected');
				if (outcome.status === 'rejected') {
					expect(outcome.reason.code).toBe('invalid-request');
					expect(outcome.reason.message).toContain('c');
					expect(outcome.reason.message).toContain('holdout');
				}
			}
		}
	});
	const svc = {
		algorithm: 'support-vector-classifier' as const,
		testRatio: 0.5,
		options: { kernel: 'linear' as const }
	};
	const trainSpy = () =>
		spyOn(Object.getPrototypeOf(createTrainingClient()) as TrainingClient, 'train');
	const unhandled = () => {
		const reasons: unknown[] = [];
		const listener = (reason: unknown) => reasons.push(reason);
		process.on('unhandledRejection', listener);
		return { reasons, stop: () => process.off('unhandledRejection', listener) };
	};

	test('omits fit by default and when false, and keeps the fit alive when requested', async () => {
		for (const returnFit of [undefined, false] as const) {
			const dispose = spyOn(SVC.prototype, 'dispose');
			try {
				const run = holdoutValidate({
					...svc,
					data: data(),
					...(returnFit === undefined ? {} : { returnFit })
				});
				const events = await collect(run.events);
				const result = await run.result;
				expect('fit' in result).toBe(false);
				expect(Object.keys(await run.trainingMetrics)).toEqual(['durationMs']);
				expect(events.map((e) => e.type).filter((e) => e !== 'fold-progress')).toEqual([
					'fold-start',
					'fold-complete',
					'completed'
				]);
				expect(dispose).toHaveBeenCalledTimes(1);
			} finally {
				dispose.mockRestore();
			}
		}
		const dispose = spyOn(SVC.prototype, 'dispose');
		try {
			const result = await holdoutValidate({ ...svc, data: data(), returnFit: true }).result;
			const fit = result.fit!;
			expect(fit.sampleCount).toBe(result.trainIndices.length);
			expect(fit.preprocessor).toBeUndefined();
			expect(fit.featureNamesOut).toBeUndefined();
			expect(dispose).toHaveBeenCalledTimes(0);
			expect(fit.model.predict([[0], [7]])).toHaveLength(2);
			fit.model.dispose();
			expect(dispose).toHaveBeenCalledTimes(1);
		} finally {
			dispose.mockRestore();
		}
	});

	test('restores the evaluated fit from public serialisation and reproduces the predictions', async () => {
		const classLabels = ['pos', 'neg'];
		const result = await holdoutValidate({
			algorithm: 'logistic-regression',
			data: fitData(),
			testRatio: 0.4,
			randomState: 11,
			classLabels,
			preprocessing: { columns: fitEncoded.columns, standardize: true },
			evaluation: { outputs: true },
			returnFit: true
		}).result;
		const fit = result.fit!;
		const outputs = result.evaluation!.outputs!;
		const model = LogisticRegression.fromJSON(structuredClone(fit.model.toJSON()));
		const preprocessor = FittedTabularPreprocessor.fromJSON(
			JSON.parse(JSON.stringify(fit.preprocessor!.toJSON()))
		);
		const rows = Array.from(result.validationIndices, (row) => fitRows[row]!);
		const predicted = model.predict(preprocessor.transform(rows)) as string[];
		expect(predicted.map((label) => result.evaluation!.classLabels.indexOf(label))).toEqual(
			Array.from(outputs.predictedIndex)
		);
		expect(Array.from(outputs.sourceRowIndex)).toEqual(Array.from(result.validationIndices));
		expect(fit.featureNamesOut).toEqual(result.featureNamesOut!);
		expect(fit.outputColumns).toEqual(result.outputColumns!);
		expect(result.evaluation!.classLabels).toEqual(classLabels);
		for (const algorithm of [
			'decision-tree-classifier',
			'support-vector-classifier'
		] as const) {
			const plain = await holdoutValidate({
				algorithm,
				data: data(),
				testRatio: 0.5,
				randomState: 2,
				evaluation: { outputs: true },
				returnFit: true,
				...(algorithm === 'support-vector-classifier'
					? { options: { kernel: 'linear' } }
					: {})
			} as HoldoutValidationRequest).result;
			const state = structuredClone(plain.fit!.model.toJSON());
			const restored =
				algorithm === 'decision-tree-classifier'
					? DecisionTreeClassifier.fromJSON(state)
					: SVC.fromJSON(state);
			const caller = Array.from(plain.validationIndices, (row) => [row]);
			const labels = plain.evaluation!.classLabels;
			expect(restored.predict(caller).map((label) => labels.indexOf(label))).toEqual(
				Array.from(plain.evaluation!.outputs!.predictedIndex)
			);
			if (restored instanceof SVC) restored.dispose();
			if (plain.fit!.model instanceof SVC) plain.fit!.model.dispose();
		}
	});

	test('fits preprocessing on the training rows only', async () => {
		const result = await holdoutValidate({
			algorithm: 'decision-tree-classifier',
			data: fitData(),
			testRatio: 0.4,
			randomState: 11,
			preprocessing: { columns: fitEncoded.columns, standardize: true },
			returnFit: true
		}).result;
		const fit = result.fit!;
		expect(Array.from(result.trainIndices)).toEqual(Array.from(split.trainIndices));
		const state = fit.preprocessor!.toJSON();
		const numeric = state.columns[0]!;
		if (numeric.kind !== 'numeric') throw new Error('Expected numeric column');
		const train = Array.from(split.trainIndices, (row) => fitRows[row]![0] as number);
		const all = fitRows.map((row) => row[0]).filter((v): v is number => v !== null);
		const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
		const scale = (v: number[]) => {
			const m = mean(v);
			return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length);
		};
		expect(Math.abs(numeric.imputation.value - mean(train))).toBeLessThan(1e-12);
		expect(Math.abs(numeric.scale - scale(train))).toBeLessThan(1e-12);
		expect(Math.abs(numeric.imputation.value - mean(all))).toBeGreaterThan(1e-3);
		const categorical = state.columns[1]!;
		if (categorical.kind !== 'categorical') throw new Error('Expected categorical column');
		if (categorical.encoding.kind !== 'one-hot') throw new Error('Expected one-hot encoding');
		expect(categorical.encoding.categories).not.toContain('z');
		expect(fit.featureNamesOut).toEqual(result.featureNamesOut!);
		expect(fit.outputColumns).toEqual(result.outputColumns!);
	});

	test('returns no result and disposes the fit once on failure and cancellation', async () => {
		for (const mode of [
			'score',
			'hook',
			'fit-abort',
			'hook-abort',
			'fold-complete-abort'
		] as const) {
			const guard = unhandled();
			const controller = new AbortController();
			const dispose = spyOn(SVC.prototype, 'dispose');
			const predict =
				mode === 'score'
					? spyOn(SVC.prototype, 'predict').mockImplementation(function (x) {
							return Array.from({ length: x.shape[0]! }, () => 99);
						})
					: undefined;
			const client = Object.getPrototypeOf(createTrainingClient()) as TrainingClient;
			const originalTrain = client.train;
			const train = spyOn(client, 'train').mockImplementation(function (request, options) {
				const started = originalTrain.call(this, request, options);
				if (mode !== 'fit-abort') return started;
				// Abort once the fit has been hydrated, before scoring begins.
				return {
					...started,
					result: started.result.then((value) => {
						controller.abort();
						return value;
					})
				} as typeof started;
			});
			try {
				const run = holdoutValidate(
					{ ...svc, data: data(), returnFit: true },
					{
						signal: controller.signal,
						onModel:
							mode === 'hook'
								? () => {
										throw new Error('hook broke');
									}
								: mode === 'hook-abort'
									? () =>
											new Promise<void>(
												() => void setTimeout(() => controller.abort(), 5)
											)
									: undefined
					}
				);
				const events: string[] = [];
				const consumer = (async () => {
					for await (const event of run.events) {
						events.push(event.type);
						if (mode === 'fold-complete-abort' && event.type === 'fold-complete')
							controller.abort();
					}
				})();
				const [a, b] = await Promise.allSettled([run.result, run.trainingMetrics]);
				await consumer;
				expect(a.status).toBe('rejected');
				expect(b.status).toBe('rejected');
				if (a.status === 'rejected' && b.status === 'rejected')
					expect(a.reason).toBe(b.reason);
				const terminal = events.filter((e) =>
					['failed', 'completed', 'cancelled'].includes(e)
				);
				expect(terminal).toEqual([
					mode === 'score' || mode === 'hook' ? 'failed' : 'cancelled'
				]);
				expect(dispose).toHaveBeenCalledTimes(1);
				expect(guard.reasons).toEqual([]);
			} finally {
				guard.stop();
				train.mockRestore();
				predict?.mockRestore();
				dispose.mockRestore();
			}
		}
		const dispose = spyOn(SVC.prototype, 'dispose');
		try {
			const run = holdoutValidate({ ...svc, data: data(), returnFit: true });
			const result = await run.result;
			run.cancel();
			await wait(5);
			expect(dispose).toHaveBeenCalledTimes(0);
			result.fit!.model.dispose();
		} finally {
			dispose.mockRestore();
		}
	});

	test('hands the hook the returned instance and times only the fit', async () => {
		const train = trainSpy();
		let hooked: unknown;
		try {
			const run = holdoutValidate(
				{ ...svc, data: data(), returnFit: true },
				{
					onModel: async (model) => {
						hooked = model;
						await wait(60);
					}
				}
			);
			const [result, metrics] = await Promise.all([run.result, run.trainingMetrics]);
			const fit = result.fit!;
			expect(hooked).toBe(fit.model);
			expect(fit.model.predict([[0]])).toHaveLength(1);
			expect(Number.isFinite(fit.durationMs)).toBe(true);
			expect(fit.durationMs).toBeGreaterThanOrEqual(0);
			expect(fit.durationMs).toBeLessThanOrEqual(metrics.durationMs);
			expect(fit.durationMs).toBeLessThan(metrics.durationMs - 55);
			expect('returnFit' in (train.mock.calls[0]![0] as object)).toBe(false);
			fit.model.dispose();
		} finally {
			train.mockRestore();
		}
	});

	test('rejects a non-boolean returnFit before any fit', async () => {
		const train = trainSpy();
		try {
			for (const bad of ['yes', 1]) {
				const run = holdoutValidate({
					...svc,
					data: data(),
					returnFit: bad as unknown as boolean
				});
				await expect(run.result).rejects.toMatchObject({
					code: 'invalid-request',
					message: 'returnFit must be a boolean.'
				});
				await run.trainingMetrics.catch(() => undefined);
			}
			expect(train).not.toHaveBeenCalled();
		} finally {
			train.mockRestore();
		}
	});

	test('types the returned model by algorithm and keeps the result type usable unparameterised', () => {
		const typed = async () => {
			const result = await holdoutValidate({
				...svc,
				data: data(),
				returnFit: true
			}).result;
			const model: SVC | undefined = result.fit?.model;
			const plain: HoldoutValidationResult = await holdoutValidate({
				algorithm: 'decision-tree-classifier',
				data: data(),
				testRatio: 0.5
			}).result;
			return [model, plain];
		};
		expect(typeof typed).toBe('function');
	});
});
const valid: HoldoutValidationRequest = {
	algorithm: 'decision-tree-classifier',
	data: data(),
	testRatio: 0.5,
	options: { maxDepth: 2 }
};
void valid;
