import 'fake-indexeddb/auto';
import { TrainingError } from './errors';
import { describe, expect, it, spyOn } from 'bun:test';
import * as numpyCore from 'numpy-ts/core';
import type { NDArrayCore } from 'numpy-ts/core';
import { SVC } from '../models/support-vector-machines/support-vector-classifier';
import { KNeighborsClassifier } from '../models/distance-based/k-neighbors-classifier';
import type { TrainingClient } from './types';
import { SVR } from '../models/support-vector-machines/support-vector-regressor';
import { evaluateClassification } from '../metrics/classification-report';
import { createTrainingClient } from './training-client';
import * as TuningClientModule from './TuningClient';
import { LogisticRegression } from '../models/linear';
import { crossValidate } from './cross-validate';
import { ArrayDatasetProvider } from './DatasetProvider';
import * as modelEvaluation from './model-evaluation';
import { checkStratifiedPartition, firstOuterTrainingShortfall } from './partition-feasibility';
import {
	createPartitionPlan,
	partitionPlanFromAssignments,
	type NestedPartitionPlan
} from './partition-plan';
import type { FittedTabularPreprocessor } from './tabular-preprocessing';
import {
	createFoldAssignments,
	createMultiLabelFoldAssignments,
	indexedTrainingData,
	indicesForFold,
	deriveSeed,
	nestedCrossValidate,
	pooledOuterMetrics,
	type NestedCrossValidationRequest,
	type NestedCVEvent
} from './cross-validation';

async function collect(events: AsyncIterable<NestedCVEvent>): Promise<NestedCVEvent[]> {
	const output: NestedCVEvent[] = [];
	for await (const event of events) output.push(event);
	return output;
}

describe('nested cross-validation', () => {
	it('scores MCC at each selected nested threshold and rejects ineligible objectives', async () => {
		const request = {
			algorithm: 'k-neighbors-classifier',
			features: new Float64Array([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]),
			targets: new Float64Array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]),
			sampleCount: 12,
			featureCount: 1,
			targetCount: 1,
			outerFolds: 3,
			innerFolds: 2,
			classLabels: ['A', 'B'],
			searchSpace: { nNeighbors: { kind: 'categorical', values: [1] } },
			thresholdTuning: {},
			evaluation: { reports: true },
			strategy: { kind: 'random-search', nTrials: 1 },
			randomState: 9
		} as const;
		const result = await nestedCrossValidate({ ...request, scoring: 'matthews-correlation' })
			.result;
		for (const fold of result.folds) {
			expect(fold.bestDecisionThreshold).toBeDefined();
			expect(fold.score).toBeCloseTo(
				result.evaluation!.reports!.partitions[fold.foldIndex]!.matthewsCorrelation.value!,
				12
			);
		}
		for (const scoring of ['recall', 'false-positive-rate', 'log-loss', 'roc-auc'] as const)
			await expect(nestedCrossValidate({ ...request, scoring }).result).rejects.toMatchObject(
				{
					code: 'invalid-request',
					message:
						'Threshold tuning requires one of these scorers: accuracy, balanced-accuracy, recall-macro, f1, f1-macro, precision-macro, matthews-correlation.'
				}
			);
	}, 30000);
	it('preserves the balanced accuracy alias and scores it as macro recall', async () => {
		const run = (scoring: 'balanced-accuracy' | 'recall-macro') =>
			nestedCrossValidate({
				algorithm: 'decision-tree-classifier',
				features: Float64Array.from({ length: 27 }, (_, i) => i),
				targets: Float64Array.from({ length: 27 }, (_, i) => i % 3),
				sampleCount: 27,
				featureCount: 1,
				targetCount: 1,
				outerFolds: 3,
				innerFolds: 3,
				classLabels: ['A', 'B', 'C'],
				searchSpace: { maxDepth: { kind: 'categorical', values: [2, 3] } },
				scoring,
				includeTrials: true,
				strategy: { kind: 'random-search', nTrials: 2, randomState: 42 },
				randomState: 42
			}).result;
		const alias = await run('balanced-accuracy');
		const canonical = await run('recall-macro');
		expect(alias.scoring).toBe('balanced-accuracy');
		expect(alias.folds.map((fold) => fold.score)).toEqual(
			canonical.folds.map((fold) => fold.score)
		);
		for (let i = 0; i < alias.folds.length; i++) {
			const a = alias.folds[i]!;
			const b = canonical.folds[i]!;
			expect([a.bestParams, a.innerScore, a.bestTrialId]).toEqual([
				b.bestParams,
				b.innerScore,
				b.bestTrialId
			]);
			expect(a.trials?.map((trial) => trial.foldScores && [...trial.foldScores])).toEqual(
				b.trials?.map((trial) => trial.foldScores && [...trial.foldScores])
			);
		}
	}, 30000);
	it('rejects the balanced accuracy alias for multi-label targets', async () => {
		const request = {
			algorithm: 'logistic-regression',
			features: new Float64Array(24),
			targets: Float64Array.from(
				{ length: 72 },
				(_, i) => (Math.floor(i / 3) >> (i % 3)) & 1
			),
			sampleCount: 24,
			featureCount: 1,
			targetCount: 3,
			outerFolds: 3,
			innerFolds: 2,
			classLabels: ['A', 'B', 'C'],
			searchSpace: { multiLabel: { kind: 'categorical', values: [true] } },
			baseOptions: { solver: 'sgd', maxIter: 3 },
			strategy: { kind: 'random-search', nTrials: 1 }
		} as const;
		const run = nestedCrossValidate({ ...request, scoring: 'balanced-accuracy' });
		await expect(run.result).rejects.toMatchObject({
			code: 'invalid-request',
			message:
				"'balanced-accuracy' is defined for single-label classification; use 'recall-macro' for the per-label macro recall."
		});
		const accepted = await nestedCrossValidate({ ...request, scoring: 'recall-macro' }).result;
		expect(accepted.scoring).toBe('recall-macro');
	});
	it('releases partial gather tensors when setup fails', async () => {
		for (const failure of ['reshape', 'indices'] as const) {
			const originalArray = numpyCore.array;
			const originalReshape = numpyCore.reshape;
			const disposals: ReturnType<typeof spyOn>[] = [];
			let calls = 0;
			const arraySpy = spyOn(numpyCore, 'array').mockImplementation(((
				...args: Parameters<typeof numpyCore.array>
			) => {
				if (++calls === 2 && failure === 'indices') throw new RangeError('indices');
				const result = originalArray(...args) as NDArrayCore;
				disposals.push(
					spyOn((result as unknown as { _raw: NDArrayCore })._raw ?? result, 'dispose')
				);
				return result;
			}) as typeof numpyCore.array);
			const reshapeSpy = spyOn(numpyCore, 'reshape').mockImplementation(((
				...args: Parameters<typeof numpyCore.reshape>
			) => {
				if (failure === 'reshape') throw new RangeError('reshape');
				const result = originalReshape(...args) as NDArrayCore;
				disposals.push(
					spyOn((result as unknown as { _raw: NDArrayCore })._raw ?? result, 'dispose')
				);
				return result;
			}) as typeof numpyCore.reshape);
			try {
				const data = indexedTrainingData(
					new Float64Array([1, 2]),
					new Float64Array([0, 1]),
					2,
					1,
					1,
					new Uint32Array([0])
				);
				await expect(data.batches![Symbol.asyncIterator]().next()).rejects.toThrow(failure);
				expect(disposals).toHaveLength(failure === 'reshape' ? 1 : 2);
				for (const dispose of disposals) expect(dispose).toHaveBeenCalledTimes(1);
			} finally {
				arraySpy.mockRestore();
				reshapeSpy.mockRestore();
			}
		}
	});
	it('maps resubstitution truth allocation failure and disposes the winner', async () => {
		const client = Object.getPrototypeOf(createTrainingClient()) as TrainingClient;
		const original = client.train;
		const from = Array.from;
		let allocation: ReturnType<typeof spyOn> | undefined;
		let dispose: ReturnType<typeof spyOn> | undefined;
		const train = spyOn(client, 'train').mockImplementation(function (request, options) {
			const run = original.call(this, request, options);
			if (request.algorithm !== 'hyperparameter-tuning') return run;
			return {
				...run,
				result: run.result.then((value) => {
					const model = (value as { bestModel: SVC }).bestModel;
					dispose = spyOn(model, 'dispose');
					const predict = model.predictProba.bind(model);
					let calls = 0;
					model.predictProba = (...args) => {
						const result = predict(...args);
						if (++calls === 2)
							allocation = spyOn(Array, 'from').mockImplementation(((
								input: ArrayLike<unknown>,
								map?: (value: unknown, index: number) => unknown
							) => {
								if (input instanceof Uint32Array && map)
									throw new RangeError('allocation failed');
								return map ? from(input, map) : from(input);
							}) as typeof Array.from);
						return result;
					};
					return value;
				})
			} as typeof run;
		});
		try {
			const run = nestedCrossValidate({
				algorithm: 'support-vector-classifier',
				features: new Float64Array([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]),
				targets: new Float64Array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]),
				sampleCount: 12,
				featureCount: 1,
				targetCount: 1,
				outerFolds: 3,
				innerFolds: 2,
				classLabels: ['A', 'B'],
				searchSpace: { C: { kind: 'categorical', values: [1] } },
				baseOptions: { kernel: 'linear', probability: true },
				scoring: 'accuracy',
				strategy: { kind: 'random-search', nTrials: 1 },
				evaluation: { trainingReports: true }
			});
			const events = collect(run.events);
			const [a, b] = await Promise.allSettled([run.result, run.trainingMetrics]);
			expect(a).toMatchObject({ status: 'rejected', reason: { code: 'wasm-out-of-memory' } });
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
			allocation?.mockRestore();
			train.mockRestore();
			dispose?.mockRestore();
		}
	});
	it('maps resubstitution remap and batch and outer probability alignment failures', async () => {
		for (const site of ['remap', 'widths', 'batch', 'alignment', 'table'] as const) {
			const client = Object.getPrototypeOf(createTrainingClient()) as TrainingClient;
			const originalTrain = client.train;
			const sampleCount = 12;
			const outerFolds = 3;
			const trainingRows = sampleCount - sampleCount / outerFolds;
			let allocationSpy: ReturnType<typeof spyOn> | undefined;
			let dispose: ReturnType<typeof spyOn> | undefined;
			let injected = false;
			const failAllocation = () => {
				injected = true;
				throw new RangeError('allocation failed');
			};
			const train = spyOn(client, 'train').mockImplementation(function (request, options) {
				const run = originalTrain.call(this, request, options);
				if (request.algorithm !== 'hyperparameter-tuning') return run;
				return {
					...run,
					result: run.result.then((value) => {
						const { bestModel: model, preprocessor } = value as {
							bestModel: SVC;
							preprocessor: FittedTabularPreprocessor;
						};
						dispose = spyOn(model, 'dispose');
						if (site === 'remap' || site === 'widths' || site === 'table') {
							const transform = preprocessor.transformCoded.bind(preprocessor);
							const failAt = { remap: 1, widths: 2, table: 3 }[site];
							allocationSpy = spyOn(
								preprocessor,
								'transformCoded'
							).mockImplementation(
								(values, rows, columns, output, context, allocation) => {
									if (!context?.endsWith(' training') || !allocation)
										return transform(
											values,
											rows,
											columns,
											output,
											context,
											allocation
										);

									let allocations = 0;
									transform(values, rows, columns, output, context, (allocate) =>
										allocation(() =>
											++allocations === failAt ? failAllocation() : allocate()
										)
									);
								}
							);
						} else if (site === 'batch') {
							const extract = modelEvaluation.extractClassificationStep;
							allocationSpy = spyOn(
								modelEvaluation,
								'extractClassificationStep'
							).mockImplementation((state, start, skipPredictions, allocation) =>
								extract(
									state,
									start,
									skipPredictions,
									state.features.rows === trainingRows && allocation
										? () => allocation(failAllocation)
										: allocation
								)
							);
						} else {
							allocationSpy = spyOn(
								modelEvaluation,
								'alignProbabilityColumns'
							).mockImplementation(failAllocation);
						}
						return value;
					})
				} as typeof run;
			});
			try {
				const run = nestedCrossValidate({
					algorithm: 'support-vector-classifier',
					features: new Float64Array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]),
					targets: new Float64Array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]),
					sampleCount,
					featureCount: 1,
					targetCount: 1,
					outerFolds,
					innerFolds: 2,
					classLabels: ['A', 'B'],
					searchSpace: { C: { kind: 'categorical', values: [1] } },
					baseOptions: { kernel: 'linear', probability: true },
					scoring: 'accuracy',
					strategy: { kind: 'random-search', nTrials: 1 },
					preprocessing: {
						columns: [{ name: 'x', kind: 'categorical', categories: ['a', 'b'] }]
					},
					evaluation: { trainingReports: true }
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
				allocationSpy?.mockRestore();
				train.mockRestore();
				dispose?.mockRestore();
			}
		}
	});
	it('maps both outer baseline gather allocation failures and disposes the winner', async () => {
		for (const failAt of [1, 2]) {
			const client = Object.getPrototypeOf(createTrainingClient()) as TrainingClient;
			const original = client.train;
			const from = Uint32Array.from;
			let allocation: ReturnType<typeof spyOn> | undefined;
			let dispose: ReturnType<typeof spyOn> | undefined;
			let calls = 0;
			const train = spyOn(client, 'train').mockImplementation(function (request, options) {
				const run = original.call(this, request, options);
				if (request.algorithm !== 'hyperparameter-tuning') return run;
				return {
					...run,
					result: run.result.then((value) => {
						const model = (value as { bestModel: SVC }).bestModel;
						dispose = spyOn(model, 'dispose');
						const predict = model.predictProba.bind(model);
						model.predictProba = (...args) => {
							const result = predict(...args);
							allocation = spyOn(Uint32Array, 'from').mockImplementation(((
								source: ArrayLike<number>,
								map?: (value: number, index: number) => number
							) => {
								if (source instanceof Uint32Array && map && ++calls === failAt)
									throw new RangeError('allocation failed');
								return map
									? from.call(Uint32Array, source, map)
									: from.call(Uint32Array, source);
							}) as typeof Uint32Array.from);
							return result;
						};
						return value;
					})
				} as typeof run;
			});
			try {
				const run = nestedCrossValidate({
					algorithm: 'support-vector-classifier',
					features: new Float64Array([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]),
					targets: new Float64Array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]),
					sampleCount: 12,
					featureCount: 1,
					targetCount: 1,
					outerFolds: 3,
					innerFolds: 2,
					classLabels: ['A', 'B'],
					searchSpace: { C: { kind: 'categorical', values: [1] } },
					baseOptions: { kernel: 'linear', probability: true },
					scoring: 'accuracy',
					strategy: { kind: 'random-search', nTrials: 1 },
					evaluation: { baselines: ['most-frequent'] }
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
				expect(calls).toBe(failAt);
				expect(dispose).toHaveBeenCalledTimes(1);
			} finally {
				allocation?.mockRestore();
				train.mockRestore();
				dispose?.mockRestore();
			}
		}
	});

	it('pre-abort skips loading and fitting', async () => {
		const source = new ArrayDatasetProvider(
			12,
			1,
			1,
			new Float64Array(12),
			new Float64Array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
		);
		const load = spyOn(source, 'load');
		const train = spyOn(
			Object.getPrototypeOf(createTrainingClient()) as TrainingClient,
			'train'
		);
		const controller = new AbortController();
		controller.abort();
		try {
			const run = nestedCrossValidate(
				{
					algorithm: 'decision-tree-classifier',
					data: source,
					outerFolds: 3,
					innerFolds: 2,
					searchSpace: { maxDepth: { kind: 'categorical', values: [1] } },
					scoring: 'accuracy',
					strategy: { kind: 'random-search', nTrials: 1 },
					evaluation: { outputs: true }
				},
				{ signal: controller.signal }
			);
			const events = collect(run.events);
			const [a, b] = await Promise.allSettled([run.result, run.trainingMetrics]);
			if (a.status !== 'rejected' || b.status !== 'rejected')
				throw new Error('Expected rejection');
			expect(a.reason).toBe(b.reason);
			expect(a.reason.name).toBe('AbortError');
			expect((await events).map((e) => e.type)).toEqual(['cancelled']);
			expect(load).not.toHaveBeenCalled();
			expect(train).not.toHaveBeenCalled();
		} finally {
			load.mockRestore();
			train.mockRestore();
		}
	});
	it('cancels after the final outer-fold event', async () => {
		const controller = new AbortController();
		const run = nestedCrossValidate(
			{
				algorithm: 'decision-tree-classifier',
				features: new Float64Array([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]),
				targets: new Float64Array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]),
				sampleCount: 12,
				featureCount: 1,
				targetCount: 1,
				outerFolds: 3,
				innerFolds: 2,
				searchSpace: { maxDepth: { kind: 'categorical', values: [1] } },
				scoring: 'accuracy',
				strategy: { kind: 'random-search', nTrials: 1 },
				evaluation: { outputs: true }
			},
			{ signal: controller.signal }
		);
		const events = (async () => {
			const result: NestedCVEvent[] = [];
			for await (const e of run.events) {
				result.push(e);
				if (e.type === 'outer-fold-complete' && e.foldIndex === 2) controller.abort();
			}
			return result;
		})();
		const [a, b] = await Promise.allSettled([run.result, run.trainingMetrics]);
		if (a.status !== 'rejected' || b.status !== 'rejected')
			throw new Error('Expected cancellation');
		expect(a.reason).toBe(b.reason);
		expect(a.reason.name).toBe('AbortError');
		const types = (await events).map((e) => e.type);
		expect(types.filter((t) => t === 'cancelled')).toHaveLength(1);
		expect(types).not.toContain('completed');
	});
	it('treats an all-false mode domain as single-label even with a true base option', async () => {
		const result = await nestedCrossValidate({
			algorithm: 'logistic-regression',
			features: new Float64Array([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]),
			targets: new Float64Array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]),
			sampleCount: 12,
			featureCount: 1,
			targetCount: 1,
			outerFolds: 3,
			innerFolds: 2,
			classLabels: ['A', 'B'],
			searchSpace: { multiLabel: { kind: 'categorical', values: [false] } },
			baseOptions: { multiLabel: true, solver: 'sgd', maxIter: 3 },
			scoring: 'accuracy',
			includeMetrics: true,
			strategy: { kind: 'random-search', nTrials: 1 },
			randomState: 0
		}).result;
		expect(result.metrics?.task).toBe('binary');
	});
	it('stratifies multi-label indicators deterministically with coverage in every fold', () => {
		const targets = new Float64Array(24 * 3);
		for (let row = 0; row < 24; row++)
			for (let c = 0; c < 3; c++) targets[row * 3 + c] = ((row % 8) >> c) & 1;
		const assignments = createMultiLabelFoldAssignments(targets, 3, 3, 0);
		expect(assignments).toEqual(createMultiLabelFoldAssignments(targets, 3, 3, 0));
		for (let fold = 0; fold < 3; fold++) {
			const counts = [0, 0, 0];
			let rows = 0;
			for (let row = 0; row < 24; row++)
				if (assignments[row] === fold) {
					rows++;
					for (let c = 0; c < 3; c++) counts[c]! += targets[row * 3 + c]!;
				}
			expect(rows).toBe(8);
			for (const count of counts) {
				expect(count).toBeGreaterThan(0);
				expect(count).toBeLessThan(rows);
				expect(Math.abs(count - 4)).toBeLessThanOrEqual(1);
			}
		}
		expect(() =>
			createMultiLabelFoldAssignments(new Float64Array([1, 1, 0, 0]), 1, 3, 1)
		).toThrow();
		expect(() =>
			createMultiLabelFoldAssignments(new Float64Array([1, 0, 0, 0]), 1, 2, 1)
		).toThrow();
		expect(() =>
			createMultiLabelFoldAssignments(new Float64Array([1, 1, 1, 0]), 1, 2, 1)
		).toThrow();
	});
	it('fits nested multi-label runs on full indicator rows', async () => {
		const targets = new Float64Array(24 * 3),
			features = new Float64Array(24);
		for (let row = 0; row < 24; row++) {
			features[row] = row;
			for (let c = 0; c < 3; c++) targets[row * 3 + c] = ((row % 8) >> c) & 1;
		}
		const result = await nestedCrossValidate({
			algorithm: 'logistic-regression',
			features,
			targets,
			sampleCount: 24,
			featureCount: 1,
			targetCount: 3,
			outerFolds: 3,
			innerFolds: 2,
			classLabels: ['A', 'B', 'C'],
			searchSpace: { multiLabel: { kind: 'categorical', values: [true] } },
			baseOptions: { solver: 'sgd', maxIter: 3 },
			scoring: 'accuracy',
			includeMetrics: true,
			strategy: { kind: 'random-search', nTrials: 1 },
			randomState: 42
		}).result;
		expect(result.metrics?.task).toBe('multi-label');
		if (result.metrics?.task === 'multi-label') {
			expect(result.metrics.sampleCount).toBe(24);
			expect([...result.metrics.support]).toEqual([12, 12, 12]);
		}
		for (const fold of result.folds) {
			expect(fold.metrics?.task).toBe('multi-label');
			if (fold.metrics?.task === 'multi-label')
				expect(fold.score).toBe(fold.metrics.accuracy);
		}
		const providerResult = await nestedCrossValidate({
			algorithm: 'logistic-regression',
			data: new ArrayDatasetProvider(24, 1, 3, features, targets),
			outerFolds: 3,
			innerFolds: 2,
			classLabels: ['A', 'B', 'C'],
			searchSpace: { learningRate: { kind: 'categorical', values: [0.01] } },
			baseOptions: { multiLabel: true, solver: 'sgd', maxIter: 3 },
			scoring: 'accuracy',
			includeMetrics: true,
			strategy: { kind: 'random-search', nTrials: 1 },
			randomState: 42
		}).result;
		expect(providerResult.metrics?.task).toBe('multi-label');
		if (providerResult.metrics?.task === 'multi-label')
			expect([...providerResult.metrics.support]).toEqual([12, 12, 12]);
	}, 30000);
	it('uses new scorers consistently with per-fold and pooled reports', async () => {
		const features = Float64Array.from({ length: 12 }, (_, i) => i),
			labels = Float64Array.from(features, (x) => Number(x >= 6));
		const classification = await nestedCrossValidate({
			algorithm: 'decision-tree-classifier',
			features,
			targets: labels,
			sampleCount: 12,
			featureCount: 1,
			targetCount: 1,
			outerFolds: 3,
			innerFolds: 2,
			classLabels: ['A', 'B'],
			searchSpace: { maxDepth: { kind: 'categorical', values: [1] } },
			scoring: 'matthews-correlation',
			includeMetrics: true,
			strategy: { kind: 'random-search', nTrials: 1 },
			randomState: 3
		}).result;
		const pooled = classification.metrics;
		if (!pooled || pooled.task !== 'binary') throw new Error('Expected binary report.');
		const counts = new Uint32Array(4);
		for (const fold of classification.folds) {
			const metrics = fold.metrics;
			if (!metrics || metrics.task !== 'binary') throw new Error('Expected fold report.');
			expect(fold.score).toBeCloseTo(metrics.matthewsCorrelation);
			metrics.confusionMatrix.forEach((v, i) => (counts[i]! += v));
		}
		expect([...pooled.confusionMatrix]).toEqual([...counts]);
		expect(pooled.sampleCount).toBe(12);
		// Refit each chosen outer model independently and scatter its held-out
		// predictions and probabilities back to their original source rows.
		const assignments = createFoldAssignments(12, 3, 3, Array.from(labels));
		const predictions = Array<string>(12);
		const probabilities = new Float64Array(24);
		const visited = new Uint8Array(12);
		for (let fold = 0; fold < 3; fold++) {
			const trainRows = Array.from({ length: 12 }, (_, i) => i).filter(
				(i) => assignments[i] !== fold
			);
			const heldRows = Array.from({ length: 12 }, (_, i) => i).filter(
				(i) => assignments[i] === fold
			);
			const { model } = await createTrainingClient().train({
				algorithm: 'decision-tree-classifier',
				classLabels: ['A', 'B'],
				options: { maxDepth: 1 },
				data: new ArrayDatasetProvider(
					trainRows.length,
					1,
					1,
					Float64Array.from(trainRows, (i) => features[i]!),
					Float64Array.from(trainRows, (i) => labels[i]!)
				)
			}).result;
			const input = heldRows.map((i) => [features[i]!]);
			const predicted = model.predict(input);
			const proba = model.predictProba(input);
			for (let j = 0; j < heldRows.length; j++) {
				const row = heldRows[j]!;
				expect(visited[row]).toBe(0);
				visited[row] = 1;
				predictions[row] = String(predicted[j]);
				for (let col = 0; col < model.classes_.length; col++) {
					const destination = ['A', 'B'].indexOf(String(model.classes_[col]));
					probabilities[row * 2 + destination] = Number(
						proba.iget(j * model.classes_.length + col)
					);
				}
			}
			proba.dispose();
		}
		expect([...visited]).toEqual(Array(12).fill(1));
		const oracle = evaluateClassification({
			task: 'single-label',
			classes: ['A', 'B'],
			yTrue: Array.from(labels, (label) => (label === 0 ? 'A' : 'B')),
			yPred: predictions,
			probabilities,
			probabilitySource: 'leaf-frequency'
		});
		expect(pooled).toEqual(oracle);
		const regression = await nestedCrossValidate({
			algorithm: 'k-neighbors-regressor',
			features,
			targets: Float64Array.from(features, (x) => x * x + 1),
			sampleCount: 12,
			featureCount: 1,
			targetCount: 1,
			outerFolds: 3,
			innerFolds: 2,
			searchSpace: { nNeighbors: { kind: 'categorical', values: [1] } },
			scoring: 'mean-absolute-error',
			includeMetrics: true,
			strategy: { kind: 'random-search', nTrials: 1 },
			randomState: 3
		}).result;
		for (const fold of regression.folds) {
			expect(fold.metrics?.task).toBe('regression');
			if (fold.metrics?.task === 'regression')
				expect(fold.score).toBeCloseTo(fold.metrics.meanAbsoluteError);
		}
	});
	it('matches independently applied selected thresholds on each outer winner', async () => {
		const features = new Float64Array([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]);
		const targets = new Float64Array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]);
		const assignments = createFoldAssignments(12, 3, 9, Array.from(targets));
		const expected = new Uint32Array(12),
			matrix = new Uint32Array(4);
		const client = Object.getPrototypeOf(createTrainingClient()) as TrainingClient;
		const original = client.train;
		let fold = 0;
		const train = spyOn(client, 'train').mockImplementation(function (request, options) {
			const run = original.call(this, request, options);
			if (request.algorithm !== 'hyperparameter-tuning') return run;
			const current = fold++;
			return {
				...run,
				result: run.result.then((value) => {
					const winner = value as {
						bestModel: KNeighborsClassifier;
						bestDecisionThreshold?: number;
					};
					if (winner.bestDecisionThreshold === undefined)
						throw new Error('Missing threshold');
					const rows = Array.from({ length: 12 }, (_, i) => i).filter(
						(i) => assignments[i] === current
					);
					const probabilities = winner.bestModel.predictProba(
						rows.map((i) => [features[i]!])
					);
					const column = winner.bestModel.classes_.indexOf('A');
					for (let j = 0; j < rows.length; j++) {
						const row = rows[j]!;
						const p = Number(probabilities.iget(j * 2 + column));
						expected[row] = p >= winner.bestDecisionThreshold ? 0 : 1;
						matrix[targets[row]! * 2 + expected[row]!]!++;
					}
					probabilities.dispose();
					return value;
				})
			} as typeof run;
		});
		try {
			const result = await nestedCrossValidate({
				algorithm: 'k-neighbors-classifier',
				features,
				targets,
				sampleCount: 12,
				featureCount: 1,
				targetCount: 1,
				outerFolds: 3,
				innerFolds: 2,
				classLabels: ['A', 'B'],
				searchSpace: { nNeighbors: { kind: 'categorical', values: [1] } },
				scoring: 'f1',
				thresholdTuning: { positiveLabel: 'A' },
				evaluation: { outputs: true, reports: true, positiveLabel: 'B' },
				strategy: { kind: 'random-search', nTrials: 1 },
				randomState: 9
			}).result;
			expect(result.evaluation!.outputs!.predictedIndex).toEqual(expected);
			expect(result.evaluation!.reports!.pooled.confusionMatrix).toEqual(matrix);
		} finally {
			train.mockRestore();
		}
	});
	it('carries an explicit first positive class through outer and pooled threshold reports', async () => {
		const result = await nestedCrossValidate({
			algorithm: 'k-neighbors-classifier',
			features: new Float64Array([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]),
			targets: new Float64Array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]),
			sampleCount: 12,
			featureCount: 1,
			targetCount: 1,
			outerFolds: 3,
			innerFolds: 2,
			classLabels: ['A', 'B'],
			searchSpace: { nNeighbors: { kind: 'categorical', values: [1] } },
			scoring: 'f1',
			thresholdTuning: { positiveLabel: 'A' },
			includeMetrics: true,
			completeMetrics: true,
			evaluation: {
				outputs: true,
				reports: true,
				trainingReports: true,
				baselines: ['most-frequent'],
				positiveLabel: 'B'
			},
			strategy: { kind: 'random-search', nTrials: 1 },
			randomState: 9
		}).result;
		for (const fold of result.folds) {
			const metrics = fold.metrics;
			if (!metrics || metrics.task !== 'binary') throw new Error('Expected binary fold.');
			expect(metrics.positiveLabel).toBe('A');
			expect(fold.score).toBeCloseTo(metrics.f1);
		}
		const evaluation = result.evaluation!;
		expect(evaluation.positiveLabel).toBe('B');
		expect(evaluation.trainingReports).toHaveLength(3);
		expect(evaluation.baselines).toHaveLength(1);
		for (let foldIndex = 0; foldIndex < 3; foldIndex++) {
			const out = evaluation.outputs!;
			const matrix = new Uint32Array(4);
			for (let row = 0; row < out.sourceRowIndex.length; row++)
				if (out.partitionIndex[row] === foldIndex)
					matrix[out.trueIndex[row]! * 2 + out.predictedIndex[row]!]!++;
			expect(matrix).toEqual(evaluation.reports!.partitions[foldIndex]!.confusionMatrix);
			expect(
				[...out.sourceRowIndex].filter((_, row) => out.partitionIndex[row] === foldIndex)
			).toEqual([...result.folds[foldIndex]!.validationIndices]);
		}
		expect(result.metrics?.task).toBe('binary');
		if (result.metrics?.task === 'binary') expect(result.metrics.positiveLabel).toBe('A');
	});
	it('orients threshold-selected SVC outer and pooled margins to the first class', async () => {
		const result = await nestedCrossValidate({
			algorithm: 'support-vector-classifier',
			features: new Float64Array([-5, -4, -3, -2, -1, 2, -1.5, 1, 2, 3, 4, 5]),
			targets: new Float64Array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]),
			sampleCount: 12,
			featureCount: 1,
			targetCount: 1,
			outerFolds: 3,
			innerFolds: 2,
			classLabels: ['A', 'B'],
			searchSpace: { C: { kind: 'categorical', values: [1] } },
			baseOptions: { kernel: 'linear', probability: true },
			scoring: 'f1',
			thresholdTuning: { positiveLabel: 'A' },
			includeMetrics: true,
			completeMetrics: true,
			strategy: { kind: 'random-search', nTrials: 1 },
			randomState: 9
		}).result;
		let asymmetric = false;
		for (const fold of result.folds) {
			const metrics = fold.metrics;
			if (!metrics || metrics.task !== 'binary') throw new Error('Expected binary fold.');
			expect(metrics.positiveLabel).toBe('A');
			expect(metrics.rankingScoreSource).toBe('decision-function');
			expect(fold.score).toBeCloseTo(metrics.f1);
			const [aa, ab, ba, bb] = metrics.confusionMatrix;
			const f1b = (2 * bb!) / (2 * bb! + ab! + ba! || 1);
			asymmetric ||= Math.abs(metrics.f1 - f1b) > 1e-9;
		}
		expect(asymmetric).toBe(true);
		const pooled = result.metrics;
		if (!pooled || pooled.task !== 'binary') throw new Error('Expected binary pool.');
		expect(pooled.positiveLabel).toBe('A');
		expect(pooled.rankingScoreSource).toBe('decision-function');
		expect(pooled.rocAuc.available).toBe(true);
	});
	it('preserves evaluation allocation errors during outer scoring', async () => {
		const client = Object.getPrototypeOf(createTrainingClient()) as TrainingClient;
		const original = client.train;
		let slice: ReturnType<typeof spyOn> | undefined;
		let dispose: ReturnType<typeof spyOn> | undefined;
		const train = spyOn(client, 'train').mockImplementation(function (request, options) {
			const run = original.call(this, request, options);
			if (request.algorithm !== 'hyperparameter-tuning') return run;
			return {
				...run,
				result: run.result.then((value) => {
					const model = (value as { bestModel: SVC }).bestModel;
					dispose = spyOn(model, 'dispose');
					const predict = model.predictProba.bind(model);
					model.predictProba = (...args) => {
						const probabilities = predict(...args);
						slice = spyOn(Uint32Array.prototype, 'slice').mockImplementation(() => {
							throw new RangeError('allocation failed');
						});
						return probabilities;
					};
					return value;
				})
			} as typeof run;
		});
		try {
			const run = nestedCrossValidate({
				algorithm: 'support-vector-classifier',
				features: new Float64Array([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]),
				targets: new Float64Array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]),
				sampleCount: 12,
				featureCount: 1,
				targetCount: 1,
				outerFolds: 3,
				innerFolds: 2,
				classLabels: ['A', 'B'],
				searchSpace: { C: { kind: 'categorical', values: [1] } },
				baseOptions: { kernel: 'linear', probability: true },
				scoring: 'accuracy',
				strategy: { kind: 'random-search', nTrials: 1 },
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
			train.mockRestore();
			dispose?.mockRestore();
		}
	});
	it('retains legacy outer scoring error mapping without evaluation', async () => {
		const client = Object.getPrototypeOf(createTrainingClient()) as TrainingClient;
		const original = client.train;
		const train = spyOn(client, 'train').mockImplementation(function (request, options) {
			const run = original.call(this, request, options);
			if (request.algorithm !== 'hyperparameter-tuning') return run;
			return {
				...run,
				result: run.result.then((value) => {
					(value as { bestModel: SVC }).bestModel.predict = () => {
						throw new TrainingError('wasm-out-of-memory', 'injected');
					};
					return value;
				})
			} as typeof run;
		});
		try {
			const run = nestedCrossValidate({
				algorithm: 'support-vector-classifier',
				features: new Float64Array([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]),
				targets: new Float64Array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]),
				sampleCount: 12,
				featureCount: 1,
				targetCount: 1,
				outerFolds: 3,
				innerFolds: 2,
				classLabels: ['A', 'B'],
				searchSpace: { C: { kind: 'categorical', values: [1] } },
				baseOptions: { kernel: 'linear' },
				scoring: 'accuracy',
				strategy: { kind: 'random-search', nTrials: 1 }
			});
			const events = collect(run.events);
			const [a, b] = await Promise.allSettled([run.result, run.trainingMetrics]);
			if (a.status !== 'rejected' || b.status !== 'rejected')
				throw new Error('Expected rejection');
			expect(a.reason).toBe(b.reason);
			expect(a.reason).toMatchObject({ code: 'numerical-failure' });
			expect((await events).at(-1)).toMatchObject({
				type: 'failed',
				error: { code: 'numerical-failure' }
			});
		} finally {
			train.mockRestore();
		}
	});
	it('reports mixed SVC winner capabilities without losing margins', async () => {
		const client = Object.getPrototypeOf(createTrainingClient()) as TrainingClient;
		const original = client.train;
		let fold = 0;
		const x = [-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6];
		const classes = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1];
		const assignments = createFoldAssignments(12, 3, 7, classes);
		const expectedMargins = new Float64Array(12);
		const train = spyOn(client, 'train').mockImplementation(function (request, options) {
			const run = original.call(this, request, options);
			if (request.algorithm !== 'hyperparameter-tuning') return run;
			const index = fold++;
			return {
				...run,
				result: run.result.then((value) => {
					const tuned = value as { bestModel: SVC };
					const rows = x.map((_, i) => i).filter((i) => assignments[i] === index);
					const margins = tuned.bestModel.binaryDecisionScores(
						rows.map((i) => [x[i]!]),
						'A'
					);
					rows.forEach((row, i) => {
						expectedMargins[row] = margins[i]!;
					});
					if (index === 1)
						Object.defineProperty(tuned.bestModel, 'probability', {
							value: false,
							configurable: true
						});
					return value;
				})
			} as typeof run;
		});
		try {
			const result = await nestedCrossValidate({
				algorithm: 'support-vector-classifier',
				features: new Float64Array([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]),
				targets: new Float64Array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]),
				sampleCount: 12,
				featureCount: 1,
				targetCount: 1,
				outerFolds: 3,
				innerFolds: 2,
				classLabels: ['A', 'B'],
				searchSpace: { C: { kind: 'categorical', values: [1] } },
				baseOptions: { kernel: 'linear', probability: true },
				scoring: 'accuracy',
				strategy: { kind: 'random-search', nTrials: 1 },
				randomState: 7,
				evaluation: { outputs: true, reports: true, positiveLabel: 'A' }
			}).result;
			const evaluation = result.evaluation!;
			const output = evaluation.outputs!;
			expect(output.probabilities).toBeNull();
			expect(output.probabilitySource).toBeNull();
			expect(output.rankingScoreSource).toBe('decision-function');
			expect(output.positiveScores).toHaveLength(12);
			for (let i = 0; i < 12; i++)
				expect(output.positiveScores![i]).toBeCloseTo(expectedMargins[i]!, 12);
			expect(expectedMargins.some((x) => x < 0)).toBe(true);
			expect(expectedMargins.some((x) => x > 0)).toBe(true);
			const [calibrated, uncalibrated] = evaluation.reports!.partitions;
			expect(calibrated!.probabilitySource).toBe('platt');
			expect(calibrated!.logLoss.available).toBe(true);
			expect(calibrated!.brierScore.available).toBe(true);
			for (const report of [uncalibrated!, evaluation.reports!.pooled]) {
				expect(report.probabilitySource).toBeUndefined();
				expect(report.logLoss).toEqual({
					available: false,
					reason: 'probabilities-unavailable'
				});
				expect(report.brierScore).toEqual({
					available: false,
					reason: 'probabilities-unavailable'
				});
			}
			for (const report of [...evaluation.reports!.partitions, evaluation.reports!.pooled]) {
				expect(report.rankingScoreSource).toBe('decision-function');
				expect(report.rocAuc.available).toBe(true);
				expect(report.averagePrecision.available).toBe(true);
			}
		} finally {
			train.mockRestore();
		}
	});
	it('evaluates PCA classifier winners with frozen tabular preprocessing', async () => {
		const features = new Float64Array(24);
		for (let i = 0; i < 12; i++) {
			features[i * 2] = i;
			features[i * 2 + 1] = i * 2;
		}
		const result = await nestedCrossValidate({
			algorithm: 'pca-pipeline',
			pipelineEstimator: { algorithm: 'decision-tree-classifier' },
			features,
			targets: new Float64Array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]),
			sampleCount: 12,
			featureCount: 2,
			targetCount: 1,
			outerFolds: 3,
			innerFolds: 2,
			classLabels: [true, '1'],
			searchSpace: {
				'pca.nComponents': { kind: 'categorical', values: [1] },
				'estimator.maxDepth': { kind: 'categorical', values: [2] }
			},
			scoring: 'accuracy',
			strategy: { kind: 'random-search', nTrials: 1 },
			preprocessing: {
				columns: [
					{ name: 'x', kind: 'numeric' },
					{ name: 'y', kind: 'numeric' }
				],
				standardize: true
			},
			evaluation: { outputs: true, reports: true, trainingReports: true },
			randomState: 4
		}).result;
		expect(result.evaluation!.classLabels).toEqual([true, '1']);
		expect(result.evaluation!.trainingReports).toHaveLength(3);
		for (const report of result.evaluation!.trainingReports!)
			expect([...report.confusionMatrix]).toEqual([4, 0, 0, 4]);
		expect(result.evaluation!.reports!.pooled.sampleCount).toBe(12);
		expect(result.folds.every((fold) => fold.featureNamesOut?.length === 2)).toBe(true);
	}, 30000);
	it('rejects evaluation on regression and multi-label before fitting', async () => {
		const client = Object.getPrototypeOf(createTrainingClient()) as TrainingClient;
		const train = spyOn(client, 'train');
		try {
			const common = {
				features: new Float64Array([1, 2, 3, 4, 5, 6, 7, 8]),
				targets: new Float64Array([0, 0, 0, 0, 1, 1, 1, 1]),
				sampleCount: 8,
				featureCount: 1,
				targetCount: 1,
				outerFolds: 2,
				innerFolds: 2,
				strategy: { kind: 'random-search', nTrials: 1 },
				evaluation: { outputs: true }
			} as const;
			const regression = nestedCrossValidate({
				...common,
				algorithm: 'linear-regression',
				searchSpace: { alpha: { kind: 'categorical', values: [0.1] } },
				scoring: 'r2'
			} as never);
			await expect(regression.result).rejects.toMatchObject({ code: 'invalid-request' });
			const multi = nestedCrossValidate({
				...common,
				algorithm: 'logistic-regression',
				targetCount: 2,
				targets: new Float64Array([1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1]),
				baseOptions: { multiLabel: true },
				searchSpace: { learningRate: { kind: 'categorical', values: [0.1] } },
				scoring: 'accuracy'
			} as never);
			await expect(multi.result).rejects.toMatchObject({ code: 'invalid-request' });
			expect(train).not.toHaveBeenCalled();
		} finally {
			train.mockRestore();
		}
	});
	it('disposes a nested winner when evaluation scoring is aborted', async () => {
		const controller = new AbortController();
		const original = SVC.prototype.predict;
		const prediction = spyOn(SVC.prototype, 'predict').mockImplementation(function (...args) {
			const result = original.apply(this, args);
			controller.abort();
			return result;
		});
		const dispose = spyOn(SVC.prototype, 'dispose');
		try {
			const run = nestedCrossValidate(
				{
					algorithm: 'support-vector-classifier',
					features: new Float64Array([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]),
					targets: new Float64Array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]),
					sampleCount: 12,
					featureCount: 1,
					targetCount: 1,
					outerFolds: 3,
					innerFolds: 2,
					classLabels: ['A', 'B'],
					searchSpace: { C: { kind: 'categorical', values: [1] } },
					baseOptions: { kernel: 'linear' },
					scoring: 'accuracy',
					strategy: { kind: 'random-search', nTrials: 1 },
					evaluation: { outputs: true }
				},
				{ signal: controller.signal }
			);
			const events = collect(run.events);
			const [result, timing] = await Promise.allSettled([run.result, run.trainingMetrics]);
			expect(result).toMatchObject({ status: 'rejected', reason: { name: 'AbortError' } });
			expect(timing.status).toBe('rejected');
			expect((await events).at(-1)).toEqual({ type: 'cancelled' });
			expect(dispose).toHaveBeenCalled();
		} finally {
			prediction.mockRestore();
			dispose.mockRestore();
		}
	});
	it('scores multi-output RMSLE by averaging output-wise roots', async () => {
		const features = Float64Array.from({ length: 12 }, (_, i) => i + 1),
			targets = new Float64Array(24);
		for (let i = 0; i < 12; i++) {
			targets[i * 2] = i + 1;
			targets[i * 2 + 1] = 4 * i + 2;
		}
		const result = await nestedCrossValidate({
			algorithm: 'mlp-regressor',
			features,
			targets,
			sampleCount: 12,
			featureCount: 1,
			targetCount: 2,
			outerFolds: 3,
			innerFolds: 2,
			searchSpace: { learningRate: { kind: 'categorical', values: [0.01] } },
			baseOptions: { hiddenLayerSizes: [2], solver: 'sgd', maxIter: 3, randomState: 4 },
			scoring: 'root-mean-squared-log-error',
			includeMetrics: true,
			strategy: { kind: 'random-search', nTrials: 1 },
			randomState: 7
		}).result;
		for (const fold of result.folds) {
			const metrics = fold.metrics;
			if (
				!metrics ||
				metrics.task !== 'regression' ||
				!metrics.rootMeanSquaredLogarithmicError.available ||
				!metrics.perOutput?.rootMeanSquaredLogarithmicError
			)
				throw new Error('Expected multi-output report.');
			const values = metrics.perOutput.rootMeanSquaredLogarithmicError;
			expect(fold.score).toBeCloseTo((values[0]! + values[1]!) / 2, 6);
			expect(metrics.rootMeanSquaredLogarithmicError.value).toBeCloseTo(fold.score, 10);
		}
		const pooled = result.metrics;
		if (
			!pooled ||
			pooled.task !== 'regression' ||
			!pooled.rootMeanSquaredLogarithmicError.available ||
			!pooled.meanSquaredLogarithmicError.available ||
			!pooled.perOutput?.rootMeanSquaredLogarithmicError
		)
			throw new Error('Expected pooled report.');
		const values = pooled.perOutput.rootMeanSquaredLogarithmicError;
		expect(pooled.rootMeanSquaredLogarithmicError.value).toBeCloseTo(
			(values[0]! + values[1]!) / 2,
			6
		);
		expect(
			Math.abs(
				pooled.rootMeanSquaredLogarithmicError.value -
					Math.sqrt(pooled.meanSquaredLogarithmicError.value)
			)
		).toBeGreaterThan(1e-5);
	}, 30000);
	it('retains binary margins when pooled SVC folds have mixed calibration', () => {
		const report = pooledOuterMetrics(
			{ sampleCount: 4, completeMetrics: true } as never,
			[
				{
					indices: new Uint32Array([0, 2]),
					rows: {
						task: 'classification',
						truth: ['A', 'B'],
						predicted: ['A', 'B'],
						probabilities: new Float64Array([0.9, 0.1, 0.2, 0.8]),
						decisionScores: new Float64Array([-2, 2]),
						probabilitySource: 'platt',
						unseenTruth: false
					}
				},
				{
					indices: new Uint32Array([1, 3]),
					rows: {
						task: 'classification',
						truth: ['A', 'B'],
						predicted: ['A', 'B'],
						decisionScores: new Float64Array([-1, 1]),
						unseenTruth: false
					}
				}
			],
			['A', 'B']
		);
		expect(report.task).toBe('binary');
		if (report.task !== 'binary') throw new Error('Expected binary report.');
		expect(report.logLoss).toEqual({ available: false, reason: 'probabilities-unavailable' });
		expect(report.rocAuc).toEqual({ available: true, value: 1 });
		expect([...report.confusionMatrix]).toEqual([2, 0, 0, 2]);
	});
	it('marks pooled multiclass ranking unavailable when any fold lacks probabilities', () => {
		const folds = [
			{
				indices: new Uint32Array([0, 1]),
				rows: {
					task: 'classification',
					truth: ['A', 'B'],
					predicted: ['A', 'B'],
					probabilities: new Float64Array([0.8, 0.1, 0.1, 0.1, 0.8, 0.1]),
					probabilitySource: 'platt',
					unseenTruth: false
				}
			},
			{
				indices: new Uint32Array([2]),
				rows: { task: 'classification', truth: ['C'], predicted: ['C'], unseenTruth: false }
			}
		] as const;
		const report = pooledOuterMetrics(
			{ sampleCount: 3, completeMetrics: true } as never,
			folds as never,
			['A', 'B', 'C']
		);
		expect(report.task).toBe('multiclass');
		if (report.task === 'multiclass') {
			expect(report.rocAuc).toEqual({
				available: false,
				reason: 'probabilities-unavailable'
			});
			expect([...report.support]).toEqual([1, 1, 1]);
		}
		expect(() =>
			pooledOuterMetrics({ sampleCount: 4, completeMetrics: true } as never, folds as never, [
				'A',
				'B',
				'C'
			])
		).toThrow('Missing pooled validation rows');
	});
	it('repeats nested reports with the same random seed', async () => {
		const request = {
			algorithm: 'decision-tree-classifier',
			features: new Float64Array([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]),
			targets: new Float64Array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]),
			sampleCount: 12,
			featureCount: 1,
			targetCount: 1,
			outerFolds: 3,
			innerFolds: 2,
			classLabels: ['A', 'B'],
			searchSpace: { maxDepth: { kind: 'categorical', values: [1, 2] } },
			scoring: 'accuracy',
			includeMetrics: true,
			strategy: { kind: 'random-search', nTrials: 2 },
			randomState: 19
		} as const;
		const first = await nestedCrossValidate(request).result,
			second = await nestedCrossValidate(request).result;
		expect(first.meanScore).toBe(second.meanScore);
		expect(first.metrics).toEqual(second.metrics);
		expect(first.folds.map((fold) => fold.score)).toEqual(
			second.folds.map((fold) => fold.score)
		);
	});
	it('keeps pooled adjusted R² only for matching eligible fold dimensions', () => {
		const folds = [
			{
				indices: new Uint32Array([0, 2]),
				rows: {
					task: 'regression',
					truth: new Float64Array([1, 3]),
					predicted: new Float64Array([1, 3]),
					outputCount: 1,
					adjustedR2FeatureCount: 1
				}
			},
			{
				indices: new Uint32Array([1, 3]),
				rows: {
					task: 'regression',
					truth: new Float64Array([2, 4]),
					predicted: new Float64Array([2, 4]),
					outputCount: 1,
					adjustedR2FeatureCount: 1
				}
			}
		] as const;
		const common = pooledOuterMetrics({ sampleCount: 4 } as never, folds as never);
		expect(common.task === 'regression' && common.adjustedR2).toEqual({
			available: true,
			value: 1
		});
		const mixed = pooledOuterMetrics(
			{ sampleCount: 4 } as never,
			[
				folds[0],
				{ ...folds[1], rows: { ...folds[1].rows, adjustedR2FeatureCount: 2 } }
			] as never
		);
		expect(mixed.task === 'regression' && mixed.adjustedR2).toEqual({
			available: false,
			reason: 'not-applicable'
		});
	});
	it('returns fold and pooled metrics without SVC calibration', async () => {
		const result = await nestedCrossValidate({
			algorithm: 'support-vector-classifier',
			features: new Float64Array([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]),
			targets: new Float64Array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]),
			sampleCount: 12,
			featureCount: 1,
			targetCount: 1,
			outerFolds: 3,
			innerFolds: 2,
			classLabels: ['A', 'B'],
			searchSpace: { C: { kind: 'categorical', values: [1] } },
			baseOptions: { kernel: 'linear' },
			scoring: 'accuracy',
			includeMetrics: true,
			completeMetrics: true,
			strategy: { kind: 'random-search', nTrials: 1 },
			randomState: 8
		}).result;
		expect(
			result.folds.every(
				(fold) => fold.metrics?.task === 'binary' && !fold.metrics.logLoss.available
			)
		).toBe(true);
		const metrics = result.metrics;
		expect(metrics?.task).toBe('binary');
		if (metrics?.task === 'binary') {
			expect(metrics.logLoss).toEqual({
				available: false,
				reason: 'probabilities-unavailable'
			});
			expect(metrics.rocAuc.available).toBe(true);
			expect(metrics.sampleCount).toBe(12);
		}
	});
	it('fails an unavailable outer selection score once and settles both promises', async () => {
		const assignments = createFoldAssignments(6, 3, 7),
			targets = Float64Array.from(assignments, (fold) => (fold === 0 ? 0 : 1));
		for (const includeMetrics of [false, true]) {
			const dispose = spyOn(SVR.prototype, 'dispose');
			try {
				const run = nestedCrossValidate({
					algorithm: 'support-vector-regressor',
					features: new Float64Array([0, 1, 2, 3, 4, 5]),
					targets,
					sampleCount: 6,
					featureCount: 1,
					targetCount: 1,
					outerFolds: 3,
					innerFolds: 2,
					searchSpace: { C: { kind: 'categorical', values: [1] } },
					baseOptions: { kernel: 'linear' },
					scoring: 'mean-absolute-percentage-error',
					includeMetrics,
					strategy: { kind: 'random-search', nTrials: 1 },
					randomState: 7
				});
				const events = collect(run.events),
					[result, timing] = await Promise.allSettled([run.result, run.trainingMetrics]);
				expect(result).toMatchObject({
					status: 'rejected',
					reason: { code: 'numerical-failure' }
				});
				expect(timing.status).toBe('rejected');
				if (result.status === 'rejected' && timing.status === 'rejected') {
					expect(result.reason).toBe(timing.reason);
					expect(result.reason.message).toContain('mean-absolute-percentage-error');
					expect(result.reason.message).toContain('all-targets-zero');
				}
				const observed = await events;
				expect(observed.filter((event) => event.type === 'failed')).toHaveLength(1);
				expect(observed.filter((event) => event.type === 'outer-fold-start')).toHaveLength(
					1
				);
				expect(dispose).toHaveBeenCalled();
			} finally {
				dispose.mockRestore();
			}
		}
	});
	it('fits PCA independently inside each nested training fold', async () => {
		const sampleCount = 18;
		const features = new Float64Array(sampleCount * 2);
		const targets = new Float64Array(sampleCount);
		for (let row = 0; row < sampleCount; row += 1) {
			features[row * 2] = row;
			features[row * 2 + 1] = row * 2;
			targets[row] = row * 3 + 1;
		}
		const run = nestedCrossValidate({
			algorithm: 'pca-pipeline',
			pipelineEstimator: {
				algorithm: 'linear-regression',
				options: { solver: 'ols', penalty: 'l2' }
			},
			features,
			targets,
			sampleCount,
			featureCount: 2,
			targetCount: 1,
			outerFolds: 3,
			innerFolds: 2,
			searchSpace: {
				'pca.nComponents': { kind: 'categorical', values: [1] },
				'estimator.alpha': { kind: 'categorical', values: [0.01] }
			},
			baseOptions: {
				pcaOptions: { center: true },
				estimatorOptions: { solver: 'ols', penalty: 'l2' }
			},
			scoring: 'r2',
			strategy: { kind: 'random-search', nTrials: 1, randomState: 7 },
			randomState: 11
		});
		const result = await run.result;
		expect(result.algorithm).toBe('pca-pipeline');
		expect(result.folds).toHaveLength(3);
		expect(result.meanScore).toBeGreaterThan(0.99);
	});

	it('builds deterministic balanced shuffled folds and stratifies every class', () => {
		const first = createFoldAssignments(17, 4, 81);
		const second = createFoldAssignments(17, 4, 81);
		expect(first).toEqual(second);
		const regressionSizes = new Uint32Array(4);
		for (const fold of first) regressionSizes[fold] = regressionSizes[fold]! + 1;
		expect(Math.max(...regressionSizes) - Math.min(...regressionSizes)).toBeLessThanOrEqual(1);

		const labels = [...Array(9).fill(0), ...Array(8).fill(1)];
		const stratified = createFoldAssignments(labels.length, 4, 9, labels);
		const classCounts = Array.from({ length: 4 }, () => [0, 0]);
		for (let row = 0; row < labels.length; row += 1)
			classCounts[stratified[row]!]![labels[row]!] += 1;
		for (const counts of classCounts)
			expect(Math.abs(counts[0]! - counts[1]!)).toBeLessThanOrEqual(1);
	});

	it('tunes inner folds, refits each winner on the full outer training fold, and reports outer scores', async () => {
		const sampleCount = 15;
		const features = Float64Array.from({ length: sampleCount }, (_, index) => index + 1);
		const targets = Float64Array.from(features, (value) => 2 * value + 1);
		const originalFeatures = features.slice();
		const originalTargets = targets.slice();
		const run = nestedCrossValidate({
			algorithm: 'linear-regression',
			features,
			targets,
			sampleCount,
			featureCount: 1,
			targetCount: 1,
			outerFolds: 3,
			innerFolds: 2,
			searchSpace: { alpha: { kind: 'categorical', values: [0.1] } },
			scoring: 'r2',
			includeMetrics: true,
			strategy: { kind: 'random-search', nTrials: 1, randomState: 13 },
			randomState: 21
		});
		const eventsPromise = collect(run.events);
		const result = await run.result;
		const events = await eventsPromise;
		expect(result.folds).toHaveLength(3);
		expect(result.meanScore).toBeCloseTo(1, 10);
		expect(result.standardDeviation).toBeCloseTo(0, 10);
		expect(result.metrics?.r2).toBeCloseTo(1, 10);
		expect(result.metrics?.meanAbsoluteError).toBeLessThan(1e-8);
		expect(result.metrics?.meanSquaredError).toBeLessThan(1e-8);
		expect(result.metrics?.rootMeanSquaredLogarithmicError.available).toBe(true);
		expect(result.folds.every((fold) => fold.innerScore > 0.99)).toBe(true);
		expect(events.filter((event) => event.type === 'outer-fold-start')).toHaveLength(3);
		expect(events.filter((event) => event.type === 'outer-fold-complete')).toHaveLength(3);
		expect(events.some((event) => event.type === 'inner-progress')).toBe(true);
		expect(events.at(-1)?.type).toBe('completed');
		expect(features).toEqual(originalFeatures);
		expect(targets).toEqual(originalTargets);
	});

	it('runs fold-aware Hyperband and refits the selected iteration budget per outer fold', async () => {
		const values = [-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6];
		const features = Float64Array.from(values);
		const targets = Float64Array.from(values, (value) => (value < 0 ? 0 : 1));
		const run = nestedCrossValidate({
			algorithm: 'logistic-regression',
			features,
			targets,
			sampleCount: values.length,
			featureCount: 1,
			targetCount: 1,
			outerFolds: 3,
			innerFolds: 2,
			classLabels: ['negative', 'positive'],
			searchSpace: { learningRate: { kind: 'categorical', values: [0.04] } },
			baseOptions: { solver: 'sgd', maxIter: 3, tol: 0 },
			scoring: 'accuracy',
			strategy: {
				kind: 'hyperband',
				minResource: 1,
				maxResource: 3,
				eta: 3,
				randomState: 11,
				cooldownMs: 0
			},
			randomState: 5,
			maxWorkers: 1
		});
		const result = await run.result;
		expect(result.folds).toHaveLength(3);
		expect(result.folds.every((fold) => fold.bestParams.maxIter === 3)).toBe(true);
		expect(result.folds.every((fold) => Number.isFinite(fold.score))).toBe(true);
	});

	it('returns each outer fold inner trial history only when includeTrials is set', async () => {
		const sampleCount = 15;
		const features = Float64Array.from({ length: sampleCount }, (_, index) => index + 1);
		const targets = Float64Array.from(features, (value) => 2 * value + 1);
		const base = {
			algorithm: 'linear-regression' as const,
			features,
			targets,
			sampleCount,
			featureCount: 1,
			targetCount: 1,
			outerFolds: 3,
			innerFolds: 2,
			baseOptions: { solver: 'sgd' as const, maxIter: 5 },
			searchSpace: {
				learningRate: { kind: 'categorical' as const, values: [1e200, 0.0005, 0.001] }
			},
			scoring: 'r2' as const,
			strategy: { kind: 'random-search' as const, nTrials: 6, randomState: 13 },
			randomState: 21
		};
		const plain = await nestedCrossValidate(base).result;
		const explicitFalse = await nestedCrossValidate({ ...base, includeTrials: false }).result;
		const withTrials = await nestedCrossValidate({ ...base, includeTrials: true }).result;
		for (const fold of [...plain.folds, ...explicitFalse.folds]) {
			expect('trials' in fold).toBe(false);
			expect('bestTrialId' in fold).toBe(false);
		}
		expect(explicitFalse.folds.map(({ durationMs: _d, ...rest }) => rest)).toEqual(
			plain.folds.map(({ durationMs: _d, ...rest }) => rest)
		);
		expect(withTrials.meanScore).toBe(plain.meanScore);
		let failed = 0;
		for (const fold of withTrials.folds) {
			expect(fold.trials).toHaveLength(6);
			const winner = fold.trials!.find((trial) => trial.trialId === fold.bestTrialId)!;
			expect(winner.status).toBe('completed');
			expect(winner.params).toEqual(fold.bestParams);
			expect(winner.score).toBe(fold.innerScore);
			for (const trial of fold.trials!) {
				expect('metrics' in trial).toBe(false);
				if (trial.status === 'failed') {
					failed += 1;
					expect(trial.error).toBeDefined();
					expect('foldScores' in trial).toBe(false);
				} else {
					expect(trial.status).toBe('completed');
					expect(trial.foldScores!.length).toBe(2);
				}
			}
		}
		expect(failed).toBeGreaterThan(0);
	});

	it('returns Hyperband inner histories whose winner sits at the maximum resource', async () => {
		const sampleCount = 15;
		const features = Float64Array.from({ length: sampleCount }, (_, index) => index + 1);
		const targets = Float64Array.from(features, (value) => 2 * value + 1);
		const result = await nestedCrossValidate({
			algorithm: 'linear-regression',
			features,
			targets,
			sampleCount,
			featureCount: 1,
			targetCount: 1,
			outerFolds: 3,
			innerFolds: 2,
			baseOptions: { solver: 'sgd' },
			searchSpace: { learningRate: { kind: 'log-uniform', min: 0.0005, max: 0.002 } },
			scoring: 'r2',
			includeTrials: true,
			strategy: { kind: 'hyperband', maxResource: 3, eta: 3, cooldownMs: 0, randomState: 2 },
			randomState: 21
		}).result;
		for (const fold of result.folds) {
			const winner = fold.trials!.find(
				(trial) => trial.trialId === fold.bestTrialId && trial.resource === 3
			)!;
			expect(winner.status).toBe('completed');
			expect(winner.score).toBe(fold.innerScore);
			expect(fold.bestParams).toEqual({ ...winner.params, maxIter: 3 });
		}
	});

	describe('refit', () => {
		const rows = 24;
		const features = Float64Array.from(
			{ length: rows },
			(_, row) => (row % 2 ? 1 : -1) * (1 + (row % 5) * 0.3) + row * 0.01
		);
		const targets = Float64Array.from({ length: rows }, (_, row) => row % 2);
		const base = {
			algorithm: 'gaussian-nb' as const,
			features,
			targets,
			sampleCount: rows,
			featureCount: 1,
			targetCount: 1,
			outerFolds: 3,
			innerFolds: 2,
			classLabels: ['neg', 'pos'],
			baseOptions: {},
			searchSpace: { varSmoothing: { kind: 'categorical' as const, values: [1e-9, 1e-3] } },
			scoring: 'accuracy' as const,
			strategy: { kind: 'random-search' as const, nTrials: 2, randomState: 3 },
			randomState: 17
		};
		const strip = <T extends { durationMs: number }>(folds: readonly T[]) =>
			folds.map(({ durationMs: _d, ...rest }) => rest);
		const spyOnSearches = () => {
			const requests: Array<{ innerFoldAssignments?: Uint32Array; trainingData: unknown }> =
				[];
			const original = TuningClientModule.createTuner;
			const spy = spyOn(TuningClientModule, 'createTuner').mockImplementation(() => {
				const tuner = original();
				return {
					search: (request, options) => {
						requests.push(request as never);
						return tuner.search(request, options);
					}
				};
			});
			return { requests, restore: () => spy.mockRestore() };
		};
		it('returns the seeded plan keys for all three tasks with and without refit', async () => {
			const refitOptions = {
				outerFolds: 3,
				innerFolds: 2,
				randomState: 42,
				strategy: { kind: 'random-search', nTrials: 1 }
			} as const;
			const labelTargets = Float64Array.from(
				{ length: 72 },
				(_, index) => (Math.floor(index / 3) >> (index % 3)) & 1
			);
			const labelFeatures = Float64Array.from({ length: 24 }, (_, row) => row);
			for (const refit of [false, true]) {
				const settings = { ...refitOptions, refit };
				const classification = await nestedCrossValidate({ ...base, ...settings }).result;
				const regression = await nestedCrossValidate({
					...settings,
					algorithm: 'k-neighbors-regressor',
					scoring: 'mean-absolute-error',
					data: new ArrayDatasetProvider(rows, 1, 1, features, features),
					searchSpace: { nNeighbors: { kind: 'categorical', values: [1] } }
				}).result;
				const multiLabel = await nestedCrossValidate({
					...settings,
					algorithm: 'logistic-regression',
					scoring: 'accuracy',
					data: new ArrayDatasetProvider(24, 1, 3, labelFeatures, labelTargets),
					classLabels: ['A', 'B', 'C'],
					searchSpace: { multiLabel: { kind: 'categorical', values: [true] } },
					baseOptions: { solver: 'lbfgs' },
					preprocessing: { columns: [{ name: 'x', kind: 'numeric' }], standardize: true }
				}).result;
				const plans = [
					createPartitionPlan({
						...settings,
						kind: 'nested',
						task: 'classification',
						targets
					}),
					createPartitionPlan({
						...settings,
						kind: 'nested',
						task: 'regression',
						targets: features
					}),
					createPartitionPlan({
						...settings,
						kind: 'nested',
						task: 'multi-label',
						targets: labelTargets,
						targetCount: 3
					})
				];
				for (const [index, result] of [classification, regression, multiLabel].entries()) {
					expect(result.partitionKey).toBe(plans[index]!.partitionKey);
					if (refit) expect(result.refitKey).toBe(plans[index]!.refitKey);
					else expect(result).not.toHaveProperty('refitKey');
				}
			}
		}, 60000);

		it('matches materialized partition keys for uneven seeded outer folds', async () => {
			const sampleCount = rows - 1;
			const unevenFeatures = features.subarray(0, sampleCount);
			const unevenTargets = targets.subarray(0, sampleCount);
			const { outerFolds, innerFolds, randomState, strategy } = base;
			const settings = { outerFolds, innerFolds, randomState, refit: false };
			const classification = await nestedCrossValidate({
				...base,
				...settings,
				sampleCount,
				features: unevenFeatures,
				targets: unevenTargets
			}).result;
			const regression = await nestedCrossValidate({
				...settings,
				strategy,
				algorithm: 'k-neighbors-regressor',
				scoring: 'mean-absolute-error',
				data: new ArrayDatasetProvider(sampleCount, 1, 1, unevenFeatures, unevenFeatures),
				searchSpace: { nNeighbors: { kind: 'categorical', values: [1] } }
			}).result;
			for (const [result, task, planTargets] of [
				[classification, 'classification', unevenTargets],
				[regression, 'regression', unevenFeatures]
			] as const) {
				const plan = createPartitionPlan({
					...settings,
					kind: 'nested',
					task,
					targets: planTargets
				});
				const foldSizes = result.folds.map((fold) => fold.validationIndices.length);
				expect(foldSizes.sort((a, b) => a - b)).toEqual([7, 8, 8]);
				expect(result.partitionKey).toBe(plan.partitionKey);
			}
		});

		it('shares planned outer folds and the specified inner and refit searches across algorithms', async () => {
			const seeded = createPartitionPlan({
				kind: 'nested',
				task: 'classification',
				targets,
				outerFolds: 3,
				innerFolds: 2,
				randomState: 29
			});
			const partitions = partitionPlanFromAssignments({ ...seeded, targets });
			if (partitions.kind !== 'nested') throw new Error('expected nested plan');
			const request = Object.freeze({
				data: new ArrayDatasetProvider(rows, 1, 1, features, targets),
				classLabels: base.classLabels,
				scoring: 'accuracy',
				strategy: { kind: 'random-search', nTrials: 1 },
				includeTrials: true,
				partitions
			} as const);
			const spy = spyOnSearches();
			try {
				const gaussian = await nestedCrossValidate({
					...request,
					algorithm: 'gaussian-nb',
					searchSpace: base.searchSpace,
					refit: true
				}).result;
				expect(spy.requests.map((item) => item.innerFoldAssignments)).toEqual([
					...partitions.innerAssignments,
					partitions.refitAssignments
				]);
				expect(gaussian.refitKey).toBe(partitions.refitKey);
				spy.requests.length = 0;
				const tree = await nestedCrossValidate({
					...request,
					algorithm: 'decision-tree-classifier',
					searchSpace: { maxDepth: { kind: 'categorical', values: [3] } }
				}).result;
				expect(spy.requests.map((item) => item.innerFoldAssignments)).toEqual(
					partitions.innerAssignments
				);
				expect(tree).not.toHaveProperty('refitKey');
				expect(tree.folds).toHaveLength(partitions.outerFolds);
				expect(tree.folds.map((fold) => fold.validationIndices)).toEqual(
					gaussian.folds.map((fold) => fold.validationIndices)
				);
				for (const result of [tree, gaussian]) {
					expect(result.partitionKey).toBe(partitions.partitionKey);
					for (const fold of result.folds)
						expect(fold.trials![0]!.foldScores).toHaveLength(partitions.innerFolds);
				}
				expect(request).not.toHaveProperty('outerFolds');
				expect(request).not.toHaveProperty('innerFolds');
			} finally {
				spy.restore();
			}
		}, 60000);

		it('rejects invalid planned requests before outer events, for providers and arrays', async () => {
			const plan = createPartitionPlan({
				kind: 'nested',
				task: 'classification',
				targets,
				outerFolds: 3,
				innerFolds: 2,
				refit: false
			});
			const five = createPartitionPlan({
				kind: 'nested',
				task: 'regression',
				targets,
				outerFolds: 5,
				innerFolds: 2,
				refit: false
			});
			const kFold = createPartitionPlan({
				kind: 'k-fold',
				task: 'classification',
				targets,
				folds: 3
			});
			const common = {
				algorithm: 'gaussian-nb',
				classLabels: base.classLabels,
				searchSpace: base.searchSpace,
				scoring: base.scoring,
				strategy: base.strategy,
				partitions: plan
			} as const;
			const changed = targets.slice();
			changed[0] = 1 - changed[0]!;
			const badClass = targets.slice();
			badClass[0] = 2;
			const larger = Float64Array.from({ length: rows + 1 }, (_, row) => row % 2);
			const small = Float64Array.of(0, 1, 0);
			const cases: readonly [unknown, Float64Array, string][] = [
				[
					{ ...common, partitions: kFold },
					targets,
					'partitions must be a nested partition plan.'
				],
				[
					{ ...common, randomState: 0 },
					targets,
					'partitions cannot be combined with randomState.'
				],
				[
					{ ...common, outerFolds: 2 },
					targets,
					'outerFolds does not match the partition plan.'
				],
				[
					{ ...common, innerFolds: 3 },
					targets,
					'innerFolds does not match the partition plan.'
				],
				[
					{ ...common, refit: true },
					targets,
					'The partition plan has no refitAssignments, which refit requires.'
				],
				[
					{ ...common, partitions: { ...plan, partitionKey: '' }, randomState: 0 },
					targets,
					'Invalid partition plan: partitionKey does not match its contents.'
				],
				[
					{ ...common, partitions: five },
					small,
					'outerFolds must be between two and sampleCount.'
				],
				[
					common,
					larger,
					`The partition plan expects ${rows} rows, but the data has ${rows + 1}.`
				],
				[common, changed, 'The partition plan does not match the dataset targets.'],
				[
					common,
					badClass,
					'Target values must be zero-based integer indices into classLabels.'
				]
			];
			const spy = spyOnSearches();
			try {
				for (const [options, sourceTargets, message] of cases) {
					const request = options as NestedCrossValidationRequest<'gaussian-nb'>;
					const sampleCount = sourceTargets.length;
					const input = Float64Array.from({ length: sampleCount }, (_, row) => row);
					for (const data of [
						{ data: new ArrayDatasetProvider(sampleCount, 1, 1, input, sourceTargets) },
						{
							sampleCount,
							featureCount: 1,
							targetCount: 1,
							features: input,
							targets: sourceTargets
						}
					]) {
						const run = nestedCrossValidate({ ...request, ...data });
						const error = { code: 'invalid-request', message };
						await expect(run.result).rejects.toMatchObject(error);
						const events = await collect(run.events);
						expect(events).toHaveLength(1);
						expect(events[0]).toMatchObject({ type: 'failed', error });
					}
				}
				expect(spy.requests).toHaveLength(0);
			} finally {
				spy.restore();
			}
		});

		it('checks caller multi-label coverage in outer, inner and refit assignments before searching', async () => {
			const sampleCount = 24;
			const featureValues = Float64Array.from({ length: sampleCount }, (_, row) => row);
			const indicators = Float64Array.from(
				{ length: sampleCount * 3 },
				(_, index) => (Math.floor(index / 3) >> (index % 3)) & 1
			);
			const outerAssignments = Uint32Array.from({ length: sampleCount }, (_, row) =>
				Number(row >= sampleCount / 2)
			);
			const validInner = Uint32Array.from({ length: sampleCount / 2 }, (_, row) =>
				Number(row >= sampleCount / 4)
			);
			const good = {
				kind: 'nested',
				outerFolds: 2,
				innerFolds: 2,
				outerAssignments,
				innerAssignments: [validInner, validInner],
				refitAssignments: outerAssignments
			} as const;
			const badOuter = Uint32Array.from({ length: sampleCount }, (_, row) => row % 2);
			const balancedInner = Uint32Array.from(
				{ length: sampleCount / 2 },
				(_, row) => row % 2
			);
			const badInner = Uint32Array.from(
				indicesForFold(good.outerAssignments, 0, false),
				(row) => row % 2
			);
			const sources = [
				{ data: new ArrayDatasetProvider(sampleCount, 1, 3, featureValues, indicators) },
				{
					sampleCount,
					featureCount: 1,
					targetCount: 3,
					features: featureValues,
					targets: indicators
				}
			];
			const spy = spyOnSearches();
			try {
				for (const arrays of [
					{
						...good,
						outerAssignments: badOuter,
						innerAssignments: [balancedInner, balancedInner]
					},
					{ ...good, innerAssignments: [badInner, good.innerAssignments[1]!] },
					{ ...good, refitAssignments: badOuter }
				]) {
					const partitions = partitionPlanFromAssignments({
						...arrays,
						targets: indicators,
						targetCount: 3
					});
					if (partitions.kind !== 'nested') throw new Error('expected nested plan');
					for (const source of sources) {
						const run = nestedCrossValidate({
							...source,
							algorithm: 'logistic-regression',
							classLabels: ['A', 'B', 'C'],
							searchSpace: { multiLabel: { kind: 'categorical', values: [true] } },
							scoring: 'accuracy',
							strategy: { kind: 'random-search', nTrials: 1 },
							partitions,
							refit: true
						});
						const error = {
							code: 'invalid-request',
							message: 'Label 0 lacks positive or negative coverage in fold 0.'
						};
						await expect(run.result).rejects.toMatchObject(error);
						expect(await collect(run.events)).toEqual([{ type: 'failed', error }]);
					}
				}
				expect(spy.requests).toHaveLength(0);
			} finally {
				spy.restore();
			}
		});

		it('bypasses seeded capacity for custom folds and still checks priors', async () => {
			const rare = Float64Array.of(0, 0, 0, 0, 0, 1);
			const data = new ArrayDatasetProvider(6, 1, 1, Float64Array.of(0, 1, 2, 3, 4, 5), rare);
			const partitions = partitionPlanFromAssignments({
				kind: 'nested',
				targets: rare,
				outerFolds: 2,
				innerFolds: 2,
				outerAssignments: Uint32Array.of(0, 0, 0, 1, 1, 1),
				innerAssignments: [Uint32Array.of(0, 1, 0), Uint32Array.of(0, 1, 0)]
			});
			if (partitions.kind !== 'nested') throw new Error('expected nested plan');
			const common = {
				data,
				classLabels: ['no', 'yes'],
				scoring: 'accuracy',
				strategy: base.strategy
			} as const;
			const decisionTree = {
				algorithm: 'decision-tree-classifier',
				searchSpace: { maxDepth: { kind: 'categorical', values: [3] } }
			} as const;
			const seeded = nestedCrossValidate({
				...common,
				...decisionTree,
				outerFolds: 2,
				innerFolds: 2
			});
			await expect(seeded.result).rejects.toMatchObject({
				code: 'invalid-request',
				message: 'Class 1 needs at least outerFolds (2) rows for stratification.'
			});
			expect((await collect(seeded.events)).map((event) => event.type)).toEqual(['failed']);
			const custom = await nestedCrossValidate({ ...common, ...decisionTree, partitions })
				.result;
			expect(custom.partitionKey).toBe(partitions.partitionKey);
			const priors = nestedCrossValidate({
				...common,
				partitions,
				algorithm: 'gaussian-nb',
				searchSpace: base.searchSpace,
				baseOptions: { priors: [0.5, 0.5] }
			});
			await expect(priors.result).rejects.toMatchObject({
				code: 'invalid-request',
				message:
					'gaussian-nb requires at least two observed classes in the training complement of outer fold 1.'
			});
			expect((await collect(priors.events)).map((event) => event.type)).toEqual(['failed']);
		}, 60000);

		it('creates the same inner and refit assignments the seeded searches receive', async () => {
			const spy = spyOnSearches();
			const expectAssignments = (plan: NestedPartitionPlan) => {
				expect(spy.requests.map((request) => request.innerFoldAssignments)).toEqual([
					...plan.innerAssignments,
					plan.refitAssignments
				]);
				spy.requests.length = 0;
			};
			try {
				const structure = {
					kind: 'nested',
					outerFolds: base.outerFolds,
					innerFolds: base.innerFolds,
					randomState: base.randomState,
					refit: true
				} as const;
				await nestedCrossValidate({ ...base, refit: true }).result;
				expectAssignments(
					createPartitionPlan({ ...structure, task: 'classification', targets })
				);

				const regressionTargets = Float64Array.from(features, (value) => value * value);
				const singleTrial = { kind: 'random-search', nTrials: 1 } as const;
				await nestedCrossValidate({
					algorithm: 'k-neighbors-regressor',
					data: new ArrayDatasetProvider(rows, 1, 1, features, regressionTargets),
					outerFolds: structure.outerFolds,
					innerFolds: structure.innerFolds,
					randomState: structure.randomState,
					refit: true,
					searchSpace: { nNeighbors: { kind: 'categorical', values: [1] } },
					scoring: 'mean-absolute-error',
					strategy: singleTrial
				}).result;
				expectAssignments(
					createPartitionPlan({
						...structure,
						task: 'regression',
						targets: regressionTargets
					})
				);

				const multiLabelTargets = Float64Array.from(
					{ length: 72 },
					(_, index) => (Math.floor(index / 3) >> (index % 3)) & 1
				);
				const multiLabelFeatures = Float64Array.from({ length: 24 }, (_, row) => row);
				await nestedCrossValidate({
					algorithm: 'logistic-regression',
					data: new ArrayDatasetProvider(24, 1, 3, multiLabelFeatures, multiLabelTargets),
					outerFolds: structure.outerFolds,
					innerFolds: structure.innerFolds,
					randomState: 42,
					refit: true,
					classLabels: ['A', 'B', 'C'],
					searchSpace: { multiLabel: { kind: 'categorical', values: [true] } },
					baseOptions: { solver: 'lbfgs' },
					scoring: 'accuracy',
					strategy: singleTrial
				}).result;
				expectAssignments(
					createPartitionPlan({
						...structure,
						task: 'multi-label',
						randomState: 42,
						targets: multiLabelTargets,
						targetCount: 3
					})
				);
			} finally {
				spy.restore();
			}
		}, 60000);
		it('refits the winner on all rows and leaves the outer folds unchanged', async () => {
			const plain = await nestedCrossValidate(base).result;
			const run = nestedCrossValidate({ ...base, refit: true });
			const events = collect(run.events);
			const result = await run.result;
			expect(strip(result.folds)).toEqual(strip(plain.folds));
			expect(result.meanScore).toBe(plain.meanScore);
			expect(result.standardDeviation).toBe(plain.standardDeviation);
			const types = (await events).map((event) => event.type);
			const start = types.indexOf('refit-start');
			expect(types.slice(0, start).at(-1)).toBe('outer-fold-complete');
			expect(types.slice(start + 1, -2).every((type) => type === 'refit-progress')).toBe(
				true
			);
			expect(types.slice(-2)).toEqual(['refit-complete', 'completed']);
			const refit = result.refit!;
			expect(refit.sampleCount).toBe(rows);
			expect('trials' in refit).toBe(false);
			expect('bestTrialId' in refit).toBe(false);
			const direct = (
				await createTrainingClient().train({
					algorithm: 'gaussian-nb',
					options: { ...base.baseOptions, ...refit.bestParams },
					classLabels: base.classLabels,
					data: new ArrayDatasetProvider(rows, 1, 1, features, targets)
				}).result
			).model;
			const matrix = Array.from(features, (value) => [value]);
			expect(refit.model.predict(matrix)).toEqual(direct.predict(matrix));
			const withTrials = await nestedCrossValidate({
				...base,
				refit: true,
				includeTrials: true
			}).result;
			expect(withTrials.refit!.trials).toHaveLength(2);
			expect(
				withTrials.refit!.trials!.some((t) => t.trialId === withTrials.refit!.bestTrialId)
			).toBe(true);
			const without = await nestedCrossValidate({ ...base, refit: false }).result;
			expect('refit' in without).toBe(false);
			expect('refit' in plain).toBe(false);
		}, 60000);
		it('applies the refit threshold like a direct fit', async () => {
			const request = {
				...base,
				algorithm: 'logistic-regression' as const,
				baseOptions: { solver: 'lbfgs' as const },
				searchSpace: { C: { kind: 'categorical' as const, values: [1] } },
				thresholdTuning: {},
				strategy: { kind: 'random-search' as const, nTrials: 1 },
				refit: true
			};
			const result = await nestedCrossValidate(request).result;
			const refit = result.refit!;
			expect(refit.bestDecisionThreshold).toBeDefined();
			const direct = (
				await createTrainingClient().train({
					algorithm: 'logistic-regression',
					options: { ...request.baseOptions, ...refit.bestParams },
					classLabels: base.classLabels,
					data: new ArrayDatasetProvider(rows, 1, 1, features, targets)
				}).result
			).model;
			direct.decisionThreshold = refit.bestDecisionThreshold;
			direct.decisionThresholdPositiveLabel = refit.decisionThresholdPositiveLabel;
			const matrix = Array.from(features, (value) => [value]);
			expect(refit.model).toBeInstanceOf(LogisticRegression);
			expect(refit.model.predict(matrix)).toEqual(direct.predict(matrix));
		}, 60000);
		it('searches over all rows with the stratified assignment seeded outerFolds + 1', async () => {
			const spy = spyOnSearches();
			try {
				const result = await nestedCrossValidate({ ...base, refit: true }).result;
				expect(spy.requests).toHaveLength(base.outerFolds + 1);
				const refitRequest = spy.requests.at(-1)!;
				const expected = createFoldAssignments(
					rows,
					base.innerFolds,
					deriveSeed(base.randomState, base.outerFolds + 1),
					Array.from(targets)
				);
				expect(refitRequest.innerFoldAssignments).toEqual(expected);
				expect(result.refit).toBeDefined();
			} finally {
				spy.restore();
			}
		}, 60000);
		it('uses iterative stratification for a multi-label refit and matches a direct fit', async () => {
			const n = 24;
			const x = Float64Array.from({ length: n }, (_, row) => row);
			const y = new Float64Array(n * 3);
			for (let row = 0; row < n; row++)
				for (let c = 0; c < 3; c++) y[row * 3 + c] = ((row % 8) >> c) & 1;
			const request = {
				algorithm: 'logistic-regression' as const,
				features: x,
				targets: y,
				sampleCount: n,
				featureCount: 1,
				targetCount: 3,
				outerFolds: 3,
				innerFolds: 2,
				classLabels: ['A', 'B', 'C'],
				searchSpace: { multiLabel: { kind: 'categorical' as const, values: [true] } },
				baseOptions: { solver: 'lbfgs' as const },
				scoring: 'accuracy' as const,
				strategy: { kind: 'random-search' as const, nTrials: 1 },
				randomState: 42,
				refit: true
			};
			const spy = spyOnSearches();
			try {
				const result = await nestedCrossValidate(request).result;
				expect(spy.requests.at(-1)!.innerFoldAssignments).toEqual(
					createMultiLabelFoldAssignments(y, 3, 2, deriveSeed(42, 4))
				);
				const direct = (
					await createTrainingClient().train({
						algorithm: 'logistic-regression',
						options: { ...request.baseOptions, ...result.refit!.bestParams },
						classLabels: request.classLabels,
						data: new ArrayDatasetProvider(n, 1, 3, x, y)
					}).result
				).model;
				const matrix = Array.from(x, (value) => [value]);
				expect(result.refit!.model.predictMultiLabel(matrix)).toEqual(
					direct.predictMultiLabel(matrix)
				);
			} finally {
				spy.restore();
			}
		}, 60000);
		it('still rejects an infeasible multi-label dataset before any fit', async () => {
			const n = 24;
			const y = new Float64Array(n * 2);
			for (let row = 0; row < n; row++) {
				y[row * 2] = row % 2;
				y[row * 2 + 1] = row < 2 ? 1 : 0;
			}
			const spy = spyOnSearches();
			try {
				for (const refit of [false, true]) {
					const run = nestedCrossValidate({
						algorithm: 'logistic-regression',
						features: Float64Array.from({ length: n }, (_, row) => row),
						targets: y,
						sampleCount: n,
						featureCount: 1,
						targetCount: 2,
						outerFolds: 3,
						innerFolds: 3,
						classLabels: ['A', 'B'],
						searchSpace: { multiLabel: { kind: 'categorical', values: [true] } },
						scoring: 'accuracy',
						strategy: { kind: 'random-search', nTrials: 1 },
						refit
					});
					await expect(run.result).rejects.toMatchObject({ code: 'invalid-request' });
				}
				expect(spy.requests).toHaveLength(0);
			} finally {
				spy.restore();
			}
		});
		const svcRequest = {
			algorithm: 'support-vector-classifier' as const,
			features,
			targets,
			sampleCount: rows,
			featureCount: 1,
			targetCount: 1,
			outerFolds: 2,
			innerFolds: 2,
			classLabels: ['neg', 'pos'],
			baseOptions: { kernel: 'linear' as const },
			searchSpace: { C: { kind: 'categorical' as const, values: [1] } },
			scoring: 'accuracy' as const,
			strategy: { kind: 'random-search' as const, nTrials: 1 },
			refit: true
		};
		it('disposes the hydrated refit model when the run is aborted after hydration', async () => {
			const controller = new AbortController();
			const disposed: SVC[] = [];
			const original = TuningClientModule.createTuner;
			let calls = 0;
			const spy = spyOn(TuningClientModule, 'createTuner').mockImplementation(() => {
				const tuner = original();
				return {
					search: (request, options) => {
						calls += 1;
						const run = tuner.search(request, options);
						if (calls <= svcRequest.outerFolds) return run;
						return {
							...run,
							result: run.result.then((value) => {
								const model = value.bestModel as unknown as SVC;
								const dispose = model.dispose.bind(model);
								model.dispose = () => {
									disposed.push(model);
									dispose();
								};
								controller.abort();
								return value;
							})
						};
					}
				};
			});
			try {
				const run = nestedCrossValidate(svcRequest, { signal: controller.signal });
				const events = collect(run.events);
				await expect(run.result).rejects.toMatchObject({ name: 'AbortError' });
				expect((await events).at(-1)?.type).toBe('cancelled');
				expect(disposed).toHaveLength(1);
			} finally {
				spy.mockRestore();
			}
		}, 60000);
		it('fails with the original error and no refit model when the refit search fails', async () => {
			const original = TuningClientModule.createTuner;
			let calls = 0;
			const failure = new Error('refit search exploded');
			const spy = spyOn(TuningClientModule, 'createTuner').mockImplementation(() => {
				const tuner = original();
				return {
					search: (request, options) => {
						calls += 1;
						const run = tuner.search(request, options);
						if (calls <= svcRequest.outerFolds) return run;
						void run.result.then((value) =>
							(value.bestModel as unknown as SVC).dispose()
						);
						return { ...run, result: run.result.then(() => Promise.reject(failure)) };
					}
				};
			});
			try {
				const run = nestedCrossValidate(svcRequest);
				const events = collect(run.events);
				await expect(run.result).rejects.toBe(failure);
				const types = (await events).map((event) => event.type);
				expect(types.at(-1)).toBe('failed');
				expect(types).not.toContain('refit-complete');
			} finally {
				spy.mockRestore();
			}
		}, 60000);
	});

	it('rejects a non-boolean includeTrials before any fit', async () => {
		const run = nestedCrossValidate({
			algorithm: 'linear-regression',
			features: Float64Array.from({ length: 12 }, (_, i) => i),
			targets: Float64Array.from({ length: 12 }, (_, i) => i),
			sampleCount: 12,
			featureCount: 1,
			targetCount: 1,
			outerFolds: 2,
			innerFolds: 2,
			searchSpace: { alpha: { kind: 'categorical', values: [0.1] } },
			scoring: 'r2',
			includeTrials: 'yes' as unknown as boolean,
			strategy: { kind: 'random-search', nTrials: 1 }
		});
		const events = collect(run.events);
		await expect(run.result).rejects.toMatchObject({ code: 'invalid-request' });
		expect((await events).some((event) => event.type === 'inner-progress')).toBe(false);
	});

	it('scores SVC and SVR outer folds with tensor-shaped prediction inputs', async () => {
		const values = Float64Array.from({ length: 12 }, (_, index) =>
			index < 6 ? index - 6 : index - 5
		);
		const labels = Float64Array.from(values, (value) => (value < 0 ? 0 : 1));
		const svc = nestedCrossValidate({
			algorithm: 'support-vector-classifier',
			features: values,
			targets: labels,
			sampleCount: values.length,
			featureCount: 1,
			targetCount: 1,
			outerFolds: 3,
			innerFolds: 2,
			classLabels: ['negative', 'positive'],
			searchSpace: { C: { kind: 'categorical', values: [1] } },
			scoring: 'accuracy',
			baseOptions: { kernel: 'linear', probability: true },
			strategy: { kind: 'random-search', nTrials: 1, randomState: 3 },
			randomState: 5,
			maxWorkers: 1,
			includeMetrics: true
		});
		const svcResult = await svc.result;
		expect(svcResult.meanScore).toBeCloseTo(1, 10);
		expect(svcResult.metrics?.accuracy).toBeCloseTo(1, 10);
		expect(Number.isFinite(svcResult.metrics?.precision)).toBe(true);
		expect(Number.isFinite(svcResult.metrics?.recall)).toBe(true);
		expect(Number.isFinite(svcResult.metrics?.f1)).toBe(true);
		expect(svcResult.metrics?.logLoss.available).toBe(true);

		const targets = Float64Array.from(values, (value) => 2 * value + 1);
		const svr = nestedCrossValidate({
			algorithm: 'support-vector-regressor',
			features: values,
			targets,
			sampleCount: values.length,
			featureCount: 1,
			targetCount: 1,
			outerFolds: 3,
			innerFolds: 2,
			searchSpace: { C: { kind: 'categorical', values: [1] } },
			scoring: 'r2',
			baseOptions: { kernel: 'linear' },
			strategy: { kind: 'random-search', nTrials: 1, randomState: 7 },
			randomState: 9,
			maxWorkers: 1
		});
		const svrResult = await svr.result;
		expect(svrResult.meanScore).toBeGreaterThan(0.99);
	});

	it('rejects invalid source dimensions before starting workers', async () => {
		const run = nestedCrossValidate({
			algorithm: 'linear-regression',
			features: new Float64Array([0, 1]),
			targets: new Float64Array([1, 2, 3, 4]),
			sampleCount: 4,
			featureCount: 2,
			targetCount: 1,
			outerFolds: 2,
			innerFolds: 2,
			searchSpace: { alpha: { kind: 'uniform', min: 0, max: 1 } },
			scoring: 'r2',
			strategy: { kind: 'random-search', nTrials: 1 }
		});
		await expect(run.result).rejects.toThrow(
			'features must have sampleCount * featureCount values'
		);
	});

	it('marks RMSLE unavailable for negative targets while retaining other metrics', async () => {
		const run = nestedCrossValidate({
			algorithm: 'linear-regression',
			features: new Float64Array([1, 2, 3, 4]),
			targets: new Float64Array([-1, 1, 2, 3]),
			sampleCount: 4,
			featureCount: 1,
			targetCount: 1,
			outerFolds: 2,
			innerFolds: 2,
			searchSpace: { alpha: { kind: 'categorical', values: [0.1] } },
			scoring: 'r2',
			strategy: { kind: 'random-search', nTrials: 1 },
			includeMetrics: true
		});
		const result = await run.result;
		expect(result.metrics?.rootMeanSquaredLogarithmicError).toEqual({
			available: false,
			reason: 'negative-targets'
		});
	});

	it('rejects invalid fold counts and class capacities before dispatch', async () => {
		const invalidFoldCount = nestedCrossValidate({
			algorithm: 'linear-regression',
			features: new Float64Array([0, 1, 2, 3]),
			targets: new Float64Array([1, 3, 5, 7]),
			sampleCount: 4,
			featureCount: 1,
			targetCount: 1,
			outerFolds: 1,
			innerFolds: 2,
			searchSpace: { alpha: { kind: 'uniform', min: 0, max: 1 } },
			scoring: 'r2',
			strategy: { kind: 'random-search', nTrials: 1 }
		});
		await expect(invalidFoldCount.result).rejects.toThrow('outerFolds must be between two');

		const run = nestedCrossValidate({
			algorithm: 'logistic-regression',
			features: new Float64Array([0, 1, 2, 3, 4, 5, 6, 7]),
			targets: new Float64Array([0, 0, 1, 1, 1, 1, 1, 1]),
			sampleCount: 8,
			featureCount: 1,
			targetCount: 1,
			outerFolds: 2,
			innerFolds: 2,
			classLabels: ['negative', 'positive'],
			searchSpace: { learningRate: { kind: 'uniform', min: 0.01, max: 0.1 } },
			baseOptions: { solver: 'sgd' },
			scoring: 'accuracy',
			strategy: { kind: 'random-search', nTrials: 1 }
		});
		const eventsPromise = collect(run.events);
		await expect(run.result).rejects.toThrow('leaves too few training rows');
		expect((await eventsPromise).at(-1)?.type).toBe('failed');
	});

	it('reports pre-dispatch cancellation through both the result and event stream', async () => {
		const controller = new AbortController();
		controller.abort();
		const run = nestedCrossValidate(
			{
				algorithm: 'linear-regression',
				features: new Float64Array([0, 1, 2, 3]),
				targets: new Float64Array([1, 3, 5, 7]),
				sampleCount: 4,
				featureCount: 1,
				targetCount: 1,
				outerFolds: 2,
				innerFolds: 2,
				searchSpace: { alpha: { kind: 'uniform', min: 0, max: 1 } },
				scoring: 'r2',
				strategy: { kind: 'random-search', nTrials: 1 }
			},
			{ signal: controller.signal }
		);
		const eventsPromise = collect(run.events);
		await expect(run.result).rejects.toMatchObject({ name: 'AbortError' });
		expect((await eventsPromise).at(-1)?.type).toBe('cancelled');
	});
});

describe('outer partition identity', () => {
	const rowCount = 12;
	const classTargets = Float64Array.from({ length: rowCount }, (_, row) => row % 2);
	const classFeatures = Float64Array.from(
		{ length: rowCount },
		(_, row) => (row % 2) * 6 + (row >> 1) * 0.5
	);
	// Frozen from the generator before the partition helpers moved: outer holdouts for seed 5.
	const frozen = [
		[2, 5, 7, 8],
		[1, 4, 6, 11],
		[0, 3, 9, 10]
	];

	function isPartition(folds: readonly { readonly validationIndices: Uint32Array }[]): void {
		const seen = new Set<number>();
		for (const fold of folds) {
			for (let i = 0; i < fold.validationIndices.length; i += 1) {
				const row = fold.validationIndices[i]!;
				if (i > 0) expect(row).toBeGreaterThan(fold.validationIndices[i - 1]!);
				expect(seen.has(row)).toBe(false);
				seen.add(row);
			}
		}
		expect(seen.size).toBe(rowCount);
	}
	const bytes = (folds: readonly { readonly validationIndices: Uint32Array }[]) =>
		folds.map((fold) => Array.from(new Uint8Array(fold.validationIndices.slice().buffer)));

	it('returns byte-identical outer holdouts from both APIs for compatible classifiers', async () => {
		const outcomes: { readonly validationIndices: Uint32Array }[][] = [];
		for (const includeMetrics of [false, true])
			for (const algorithm of ['gaussian-nb', 'logistic-regression'] as const) {
				const options =
					algorithm === 'logistic-regression'
						? { solver: 'sgd' as const, maxIter: 3 }
						: {};
				const fixed = await crossValidate({
					algorithm,
					data: new ArrayDatasetProvider(rowCount, 1, 1, classFeatures, classTargets),
					folds: 3,
					scoring: 'accuracy',
					classLabels: ['even', 'odd'],
					options,
					includeMetrics: includeMetrics && algorithm === 'logistic-regression',
					randomState: 5
				}).result;
				const nested = await nestedCrossValidate({
					algorithm,
					data: new ArrayDatasetProvider(rowCount, 1, 1, classFeatures, classTargets),
					outerFolds: 3,
					innerFolds: 2,
					classLabels: ['even', 'odd'],
					searchSpace:
						algorithm === 'gaussian-nb'
							? { varSmoothing: { kind: 'categorical', values: [1e-9] } }
							: { learningRate: { kind: 'categorical', values: [0.05] } },
					baseOptions: options,
					scoring: 'accuracy',
					includeMetrics,
					strategy: { kind: 'random-search', nTrials: 1, randomState: 1 },
					randomState: 5
				}).result;
				expect(fixed.folds.map((fold) => Array.from(fold.validationIndices))).toEqual(
					frozen
				);
				expect(nested.folds.map((fold) => Array.from(fold.validationIndices))).toEqual(
					frozen
				);
				isPartition(fixed.folds);
				isPartition(nested.folds);
				outcomes.push([...fixed.folds], [...nested.folds]);
			}
		const first = bytes(outcomes[0]!);
		for (const outcome of outcomes) expect(bytes(outcome)).toEqual(first);
		// Returned arrays are owned: mutating one result cannot reach another.
		outcomes[0]![0]!.validationIndices[0] = 999;
		expect(outcomes[1]![0]!.validationIndices[0]).toBe(2);
	}, 60000);

	it('keeps regression unstratified and equal across both APIs', async () => {
		const features = Float64Array.from({ length: rowCount }, (_, row) => row);
		const targets = Float64Array.from({ length: rowCount }, (_, row) => row * 2 + 1);
		const expected = createFoldAssignments(rowCount, 3, 5);
		const reference = [0, 1, 2].map((fold) =>
			Array.from(expected.entries())
				.filter(([, assignment]) => assignment === fold)
				.map(([row]) => row)
		);
		const fixed = await crossValidate({
			algorithm: 'k-neighbors-regressor',
			data: new ArrayDatasetProvider(rowCount, 1, 1, features, targets),
			folds: 3,
			scoring: 'r2',
			options: { nNeighbors: 1 },
			randomState: 5
		}).result;
		const nested = await nestedCrossValidate({
			algorithm: 'k-neighbors-regressor',
			data: new ArrayDatasetProvider(rowCount, 1, 1, features, targets),
			outerFolds: 3,
			innerFolds: 2,
			searchSpace: { nNeighbors: { kind: 'categorical', values: [1] } },
			scoring: 'r2',
			strategy: { kind: 'random-search', nTrials: 1 },
			randomState: 5
		}).result;
		expect(fixed.folds.map((fold) => Array.from(fold.validationIndices))).toEqual(reference);
		expect(nested.folds.map((fold) => Array.from(fold.validationIndices))).toEqual(reference);
		isPartition(fixed.folds);
		isPartition(nested.folds);
	}, 60000);

	it('reports ascending, disjoint outer rows for nested multi-label folds', async () => {
		const features = new Float64Array(24),
			targets = new Float64Array(72);
		for (let row = 0; row < 24; row += 1) {
			features[row] = row;
			for (let c = 0; c < 3; c += 1) targets[row * 3 + c] = ((row % 8) >> c) & 1;
		}
		const result = await nestedCrossValidate({
			algorithm: 'logistic-regression',
			features,
			targets,
			sampleCount: 24,
			featureCount: 1,
			targetCount: 3,
			outerFolds: 3,
			innerFolds: 2,
			classLabels: ['A', 'B', 'C'],
			searchSpace: { multiLabel: { kind: 'categorical', values: [true] } },
			baseOptions: { solver: 'sgd', maxIter: 3 },
			scoring: 'accuracy',
			strategy: { kind: 'random-search', nTrials: 1 },
			randomState: 42
		}).result;
		const assignments = createMultiLabelFoldAssignments(targets, 3, 3, 42);
		expect(result.folds.map((fold) => Array.from(fold.validationIndices))).toEqual(
			[0, 1, 2].map((fold) =>
				Array.from(assignments.entries())
					.filter(([, assignment]) => assignment === fold)
					.map(([row]) => row)
			)
		);
		const seen = new Set<number>();
		for (const fold of result.folds)
			for (const row of fold.validationIndices) {
				expect(seen.has(row)).toBe(false);
				seen.add(row);
			}
		expect(seen.size).toBe(24);
	}, 60000);
});

describe('stratified partition capacity equivalence', () => {
	// Outer validationIndices of the accepted boundary fixtures, captured at base commit 4c42782
	// (before the entry points called the shared predicates). They must never be regenerated.
	const FROZEN: Record<string, Uint32Array[]> = {
		'k-5-3-f3': [Uint32Array.of(4, 5), Uint32Array.of(1, 2, 6), Uint32Array.of(0, 3, 7)],
		'k-4-4-3-f3': [
			Uint32Array.of(3, 7, 8),
			Uint32Array.of(1, 5, 6),
			Uint32Array.of(0, 2, 4, 9, 10)
		],
		'k-5-5-0-declared-f5': [
			Uint32Array.of(4, 5),
			Uint32Array.of(2, 7),
			Uint32Array.of(1, 6),
			Uint32Array.of(8, 9),
			Uint32Array.of(0, 3)
		],
		'n-6-6-i4': [
			Uint32Array.of(1, 2, 6, 9),
			Uint32Array.of(4, 5, 7, 8),
			Uint32Array.of(0, 3, 10, 11)
		],
		'n-6-5-6-i3': [
			Uint32Array.of(2, 3, 9, 10, 14),
			Uint32Array.of(5, 6, 7, 8, 12, 13),
			Uint32Array.of(0, 1, 4, 11, 15, 16)
		]
	};

	function fixture(counts: readonly number[]) {
		const classes: number[] = [];
		const longest = Math.max(...counts);
		for (let index = 0; index < longest; index += 1)
			counts.forEach((count, label) => {
				if (index < count) classes.push(label);
			});
		const targets = Float64Array.from(classes);
		const features = Float64Array.from(classes, (label, row) => label * 5 + (row % 7) * 0.1);
		return { targets, features, rows: classes.length };
	}
	function runFixed(counts: readonly number[], folds: number, classLabels?: readonly string[]) {
		const { targets, features, rows } = fixture(counts);
		return crossValidate({
			algorithm: 'gaussian-nb',
			data: new ArrayDatasetProvider(rows, 1, 1, features, targets),
			folds,
			scoring: 'accuracy',
			classLabels,
			randomState: 11
		}).result;
	}
	function runNested(
		counts: readonly number[],
		outerFolds: number,
		innerFolds: number,
		classLabels?: readonly string[]
	) {
		const { targets, features, rows } = fixture(counts);
		return nestedCrossValidate({
			algorithm: 'gaussian-nb',
			data: new ArrayDatasetProvider(rows, 1, 1, features, targets),
			outerFolds,
			innerFolds,
			classLabels,
			searchSpace: { varSmoothing: { kind: 'categorical', values: [1e-9] } },
			scoring: 'accuracy',
			strategy: { kind: 'random-search', nTrials: 1, randomState: 1 },
			randomState: 11
		}).result;
	}
	function expectFrozen(name: string, folds: readonly { validationIndices: Uint32Array }[]) {
		const actual = folds.map((fold) => Array.from(fold.validationIndices));
		expect(actual).toEqual(FROZEN[name]!.map((fold) => Array.from(fold)));
	}
	const labels3 = ['a', 'b', 'c'];

	it('fixed CV matches the check at every boundary', async () => {
		const cases: [string, number[], string[] | undefined][] = [
			['k-5-3', [5, 3], undefined],
			['k-4-4-3', [4, 4, 3], undefined],
			['k-5-5-0-declared', [5, 5, 0], labels3]
		];
		for (const [name, counts, declared] of cases) {
			const verdict = checkStratifiedPartition(counts, { kind: 'k-fold', folds: 3 });
			expect(verdict.limits).toMatchObject({ kind: 'k-fold' });
			const maxFolds = (verdict.limits as { maxFolds: number }).maxFolds;
			expect(
				checkStratifiedPartition(counts, { kind: 'k-fold', folds: maxFolds }).feasible
			).toBe(true);
			const accepted = await runFixed(counts, maxFolds, declared);
			expectFrozen(`${name}-f${maxFolds}`, accepted.folds);
			const over = checkStratifiedPartition(counts, { kind: 'k-fold', folds: maxFolds + 1 });
			expect(over.feasible).toBe(false);
			if (over.feasible || over.issue.classIndex === undefined)
				throw new Error('unreachable');
			await expect(runFixed(counts, maxFolds + 1, declared)).rejects.toMatchObject({
				code: 'invalid-request',
				message: `Class ${over.issue.classIndex} needs at least ${maxFolds + 1} rows for stratified folds.`
			});
		}
	}, 60000);

	it('nested CV matches the check at every inner boundary', async () => {
		for (const [name, counts] of [
			['n-6-6', [6, 6]],
			['n-6-5-6', [6, 5, 6]]
		] as const) {
			const probe = checkStratifiedPartition(counts, {
				kind: 'nested',
				outerFolds: 3,
				innerFolds: 2
			});
			const maxInner = (probe.limits as { maxInnerFolds: number }).maxInnerFolds;
			const accepted = await runNested(counts, 3, maxInner);
			expectFrozen(`${name}-i${maxInner}`, accepted.folds);
			const over = checkStratifiedPartition(counts, {
				kind: 'nested',
				outerFolds: 3,
				innerFolds: maxInner + 1
			});
			expect(over.feasible).toBe(false);
			if (over.feasible || over.issue.code !== 'class-short-in-outer-training')
				throw new Error('unreachable');
			await expect(runNested(counts, 3, maxInner + 1)).rejects.toMatchObject({
				code: 'invalid-request',
				message: `Class ${over.issue.classIndex} leaves too few training rows in outer fold ${over.issue.outerFold} for ${maxInner + 1} inner folds.`
			});
		}
	}, 120000);

	it('nested CV rejects zero-row axis classes, declared or inferred', async () => {
		const declared = checkStratifiedPartition([6, 6, 0], {
			kind: 'nested',
			outerFolds: 3,
			innerFolds: 2
		});
		expect(declared).toMatchObject({ feasible: false, issue: { classIndex: 2 } });
		await expect(runNested([6, 6, 0], 3, 2, labels3)).rejects.toMatchObject({
			message: 'Class 2 needs at least outerFolds (3) rows for stratification.'
		});
		// An inferred axis with a gap: targets use codes 0 and 2, so class 1 has no rows.
		const { rows } = fixture([6, 6]);
		const gapTargets = Float64Array.from({ length: rows }, (_, row) => (row % 2) * 2);
		const gapFeatures = Float64Array.from({ length: rows }, (_, row) => row);
		const gap = checkStratifiedPartition([6, 0, 6], {
			kind: 'nested',
			outerFolds: 3,
			innerFolds: 2
		});
		expect(gap).toMatchObject({ feasible: false, issue: { classIndex: 1 } });
		await expect(
			nestedCrossValidate({
				algorithm: 'gaussian-nb',
				data: new ArrayDatasetProvider(rows, 1, 1, gapFeatures, gapTargets),
				outerFolds: 3,
				innerFolds: 2,
				searchSpace: { varSmoothing: { kind: 'categorical', values: [1e-9] } },
				scoring: 'accuracy',
				strategy: { kind: 'random-search', nTrials: 1 }
			}).result
		).rejects.toMatchObject({
			message: 'Class 1 needs at least outerFolds (3) rows for stratification.'
		});
	}, 60000);

	it('keeps the first message for multi-fault nested requests', async () => {
		const base = {
			algorithm: 'gaussian-nb',
			features: new Float64Array([0, 1, 2, 3]),
			targets: new Float64Array([0, 0, 0, 0]),
			sampleCount: 4,
			featureCount: 1,
			targetCount: 1,
			searchSpace: { varSmoothing: { kind: 'categorical', values: [1e-9] } },
			scoring: 'accuracy',
			strategy: { kind: 'random-search', nTrials: 1 }
		} as const;
		const cases: [object, string][] = [
			[{ outerFolds: 1, innerFolds: 0 }, 'innerFolds must be a positive safe integer.'],
			[
				{ outerFolds: 5, innerFolds: 2, classLabels: ['only'] },
				'outerFolds must be between two and sampleCount.'
			],
			[
				{ outerFolds: 2, innerFolds: 2, classLabels: ['only'] },
				'Classification requires at least two classes.'
			]
		];
		for (const [extra, message] of cases)
			await expect(
				nestedCrossValidate({ ...base, ...extra } as never).result
			).rejects.toMatchObject({ code: 'invalid-request', message });
	});

	// Outside the equivalence guarantee: current behaviour is asserted, not promised.
	it('rejects featureCount 0 with the feature message even though the check reports feasible', async () => {
		const request = {
			algorithm: 'gaussian-nb',
			features: new Float64Array(0),
			targets: Float64Array.from([0, 0, 0, 0, 1, 1, 1, 1]),
			sampleCount: 8,
			featureCount: 0,
			targetCount: 1,
			innerFolds: 2,
			searchSpace: { varSmoothing: { kind: 'categorical', values: [1e-9] } },
			scoring: 'accuracy',
			strategy: { kind: 'random-search', nTrials: 1 }
		} as const;
		expect(
			checkStratifiedPartition([4, 4], { kind: 'nested', outerFolds: 2, innerFolds: 2 })
				.feasible
		).toBe(true);
		await expect(
			nestedCrossValidate({ ...request, outerFolds: 2 }).result
		).rejects.toMatchObject({
			message: 'featureCount must be a positive safe integer.'
		});
		expect(
			checkStratifiedPartition([4, 4], { kind: 'nested', outerFolds: 0, innerFolds: 2 })
		).toMatchObject({
			feasible: false,
			issue: { code: 'invalid-fold-count', parameter: 'outerFolds' }
		});
		await expect(
			nestedCrossValidate({ ...request, outerFolds: 0 }).result
		).rejects.toMatchObject({
			message: 'featureCount must be a positive safe integer.'
		});
	});
});

describe('stratified fold block formula', () => {
	const block = (n: number, k: number, f: number) =>
		Math.floor(((f + 1) * n) / k) - Math.floor((f * n) / k);
	function tally(sizes: readonly number[], k: number, seed: number): number[][] {
		const labels: number[] = [];
		sizes.forEach((size, label) => {
			for (let i = 0; i < size; i += 1) labels.push(label);
		});
		const assignments = createFoldAssignments(labels.length, k, seed, labels);
		const counts = Array.from({ length: k }, () => new Array<number>(sizes.length).fill(0));
		labels.forEach((label, row) => (counts[assignments[row]!]![label]! += 1));
		return counts;
	}

	it('equals the assignment tally and the shortfall predicate agrees with it', () => {
		for (let n = 0; n <= 20; n += 1)
			for (let k = 2; k <= 12; k += 1) {
				if (n > 0 && n < k) {
					const labels = [
						...Array.from({ length: n }, () => 0),
						...Array.from({ length: 20 }, () => 1)
					];
					expect(() => createFoldAssignments(labels.length, k, 0, labels)).toThrow(
						`Class 0 needs at least ${k} rows for stratified folds.`
					);
					continue;
				}
				if (n === 0) {
					expect(() => createFoldAssignments(0, k, 0, [])).toThrow(
						'Fold assignment dimensions, labels, or seed are invalid.'
					);
					continue;
				}
				for (const seed of [0, 7, 123])
					tally([n], k, seed).forEach((row, f) => expect(row[0]).toBe(block(n, k, f)));
			}
		for (let k = 2; k <= 12; k += 1) {
			const sizes = Array.from({ length: 21 }, (_, n) => n).filter((n) => n === 0 || n >= k);
			for (const a of sizes)
				for (const b of sizes)
					for (const c of sizes) {
						const combo = [a, b, c];
						if (a + b + c === 0) continue;
						const counts = tally(combo, k, 7);
						// Zero-size classes never appear in the assignment, so compare observed rows only.
						for (const inner of [2, 3, 5, 8, 13]) {
							let expected: { classIndex: number; outerFold: number } | undefined;
							search: for (let f = 0; f < k; f += 1)
								for (let label = 0; label < 3; label += 1)
									if (
										combo[label]! > 0 &&
										combo[label]! - counts[f]![label]! < inner
									) {
										expected = { classIndex: label, outerFold: f };
										break search;
									}
							const actual = firstOuterTrainingShortfall(
								combo
									.map((count, classIndex) => ({ classIndex, count }))
									.filter((entry) => entry.count > 0),
								k,
								inner
							);
							expect(actual).toEqual(expected);
						}
					}
		}
	}, 120000);
});

describe('nested cross-validation onModel hook', () => {
	const wait = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));
	const rows = 24;
	const features = Float64Array.from(
		{ length: rows },
		(_, row) => (row % 2 ? 1 : -1) * (1 + (row % 5) * 0.3) + row * 0.01
	);
	const targets = Float64Array.from({ length: rows }, (_, row) => row % 2);
	const base = {
		algorithm: 'gaussian-nb' as const,
		features,
		targets,
		sampleCount: rows,
		featureCount: 1,
		targetCount: 1,
		outerFolds: 3,
		innerFolds: 2,
		classLabels: ['neg', 'pos'],
		searchSpace: { varSmoothing: { kind: 'categorical' as const, values: [1e-9, 1e-3] } },
		scoring: 'accuracy' as const,
		strategy: { kind: 'random-search' as const, nTrials: 2, randomState: 3 },
		randomState: 17
	};
	const svc = {
		...base,
		algorithm: 'support-vector-classifier' as const,
		outerFolds: 2,
		baseOptions: { kernel: 'linear' as const },
		searchSpace: { C: { kind: 'categorical' as const, values: [1] } }
	};

	/** Count disposals of the winners the nested run hydrates, ignoring models inside the searches. */
	const trackWinners = (onDispose?: () => void) => {
		const original = TuningClientModule.createTuner;
		const winners: SVC[] = [];
		let disposals = 0;
		const spy = spyOn(TuningClientModule, 'createTuner').mockImplementation(() => {
			const tuner = original();
			return {
				search: (request, options) => {
					const run = tuner.search(request, options);
					return {
						...run,
						result: run.result.then((value) => {
							const model = value.bestModel as unknown as SVC;
							const dispose = model.dispose.bind(model);
							model.dispose = () => {
								disposals += 1;
								dispose();
								onDispose?.();
							};
							winners.push(model);
							return value;
						})
					};
				}
			};
		});
		return { disposals: () => disposals, winners, restore: () => spy.mockRestore() };
	};

	it('calls the hook per outer fold and for the refit, never for inner models', async () => {
		for (const refit of [false, true]) {
			const kinds: string[] = [];
			const seen: Array<{
				foldIndex: number;
				training: number[];
				validation: number[];
				accuracy: number;
			}> = [];
			let refitTraining: number[] = [];
			let active = 0;
			const result = await nestedCrossValidate(
				{ ...base, refit },
				{
					onModel: async (model, context) => {
						active += 1;
						expect(active).toBe(1);
						kinds.push(context.kind);
						await wait(1);
						if (context.kind === 'fold') {
							const indices = Array.from(context.validationIndices);
							const predicted = (
								model as { predict(x: number[][]): unknown[] }
							).predict(indices.map((row) => [features[row]!]));
							seen.push({
								foldIndex: context.foldIndex,
								training: Array.from(context.trainingIndices),
								validation: indices,
								accuracy:
									predicted.filter(
										(value, i) =>
											value === base.classLabels[targets[indices[i]!]!]
									).length / indices.length
							});
							expect(context.preprocessing).toBeUndefined();
						} else if (context.kind === 'refit') {
							refitTraining = Array.from(context.trainingIndices);
						}
						active -= 1;
					}
				}
			).result;
			expect(kinds).toEqual(
				refit ? ['fold', 'fold', 'fold', 'refit'] : ['fold', 'fold', 'fold']
			);
			result.folds.forEach((fold, index) => {
				const entry = seen[index]!;
				expect(entry.foldIndex).toBe(index);
				expect(entry.validation).toEqual(Array.from(fold.validationIndices));
				expect(entry.training).toEqual(
					Array.from({ length: rows }, (_, row) => row).filter(
						(row) => !fold.validationIndices.includes(row)
					)
				);
				expect(entry.accuracy).toBeCloseTo(fold.score, 12);
			});
			if (refit) expect(refitTraining).toEqual(Array.from({ length: rows }, (_, row) => row));
		}
	}, 60000);

	it('fails with callback-failed and disposes the outer model', async () => {
		for (const hook of [
			() => {
				throw new Error('boom');
			},
			() => Promise.reject(new Error('boom'))
		]) {
			const tracker = trackWinners();
			try {
				const run = nestedCrossValidate(svc, { onModel: hook });
				const events = collect(run.events);
				const [result, timing] = await Promise.allSettled([
					run.result,
					run.trainingMetrics
				]);
				if (result.status !== 'rejected' || timing.status !== 'rejected')
					throw new Error('Expected rejections.');
				expect(result.reason.code).toBe('callback-failed');
				expect(result.reason.message.startsWith('onModel hook failed:')).toBe(true);
				expect(result.reason.cause).toBeInstanceOf(Error);
				expect(timing.reason).toBe(result.reason);
				expect((await events).at(-1)).toMatchObject({
					type: 'failed',
					error: { code: 'callback-failed' }
				});
				expect(tracker.disposals()).toBe(1);
			} finally {
				tracker.restore();
			}
		}
	}, 60000);

	it('settles as cancelled without waiting for a pending hook and disposes the model', async () => {
		const tracker = trackWinners();
		const reasons: unknown[] = [];
		const listener = (reason: unknown) => reasons.push(reason);
		process.on('unhandledRejection', listener);
		try {
			const controller = new AbortController();
			let started!: () => void;
			const entered = new Promise<void>((resolve) => {
				started = resolve;
			});
			let rejectHook!: (error: Error) => void;
			const run = nestedCrossValidate(svc, {
				signal: controller.signal,
				onModel: () => {
					started();
					return new Promise<void>((_, reject) => {
						rejectHook = reject;
					});
				}
			});
			const events = collect(run.events);
			await entered;
			controller.abort();
			await expect(run.result).rejects.toMatchObject({ name: 'AbortError' });
			expect((await events).at(-1)?.type).toBe('cancelled');
			expect(tracker.disposals()).toBe(1);
			rejectHook(new Error('late'));
			await wait(10);
			expect(reasons).toEqual([]);
		} finally {
			process.off('unhandledRejection', listener);
			tracker.restore();
		}
	}, 60000);

	it('never calls the hook for a pre-aborted run and rejects a non-function hook before any fit', async () => {
		const controller = new AbortController();
		controller.abort();
		let calls = 0;
		await expect(
			nestedCrossValidate(base, {
				signal: controller.signal,
				onModel: () => {
					calls += 1;
				}
			}).result
		).rejects.toMatchObject({ name: 'AbortError' });
		expect(calls).toBe(0);
		const run = nestedCrossValidate(base, { onModel: 5 as never });
		const events = collect(run.events);
		await expect(run.result).rejects.toMatchObject({ code: 'invalid-request' });
		expect((await events).some((event) => event.type === 'outer-fold-start')).toBe(false);
	});

	it('includes provider loading in run duration but excludes it from fold and refit durations', async () => {
		let offset = 0;
		const realNow = performance.now.bind(performance);
		const clock = spyOn(performance, 'now').mockImplementation(() => realNow() + offset);
		const provider = new ArrayDatasetProvider(rows, 1, 1, features, targets);
		const data = {
			sampleCount: rows,
			featureCount: 1,
			targetCount: 1,
			load: async (...args: Parameters<typeof provider.load>) => {
				offset += 5000;
				await provider.load(...args);
			}
		};
		try {
			const run = nestedCrossValidate({ ...base, data, refit: true });
			const events = collect(run.events);
			const result = await run.result;
			expect((await run.trainingMetrics).durationMs).toBeGreaterThanOrEqual(5000);
			for (const fold of result.folds) expect(fold.durationMs).toBeLessThan(5000);
			expect(result.refit!.durationMs).toBeLessThan(5000);
			const refit = (await events).find((event) => event.type === 'refit-complete');
			expect(refit?.durationMs).toBe(result.refit!.durationMs);
			const invalid = nestedCrossValidate({ ...base, outerFolds: 0 });
			const [resultFailure, metricsFailure] = await Promise.allSettled([
				invalid.result,
				invalid.trainingMetrics
			]);
			expect(resultFailure.status).toBe('rejected');
			if (resultFailure.status !== 'rejected' || metricsFailure.status !== 'rejected')
				throw new Error('Expected validation failure');
			expect(metricsFailure.reason).toBe(resultFailure.reason);
		} finally {
			clock.mockRestore();
		}
	}, 60000);

	it('excludes hook time and disposal from fold and refit durations, and disposes only the fold models', async () => {
		const hookMs = 50;
		const run = nestedCrossValidate({ ...base, refit: true }, { onModel: () => wait(hookMs) });
		const result = await run.result;
		const total = (await run.trainingMetrics).durationMs;
		const hooks = base.outerFolds + 1;
		expect(total).toBeGreaterThanOrEqual(hookMs * hooks - 5);
		for (const fold of result.folds)
			expect(fold.durationMs).toBeLessThanOrEqual(total - hookMs * hooks + 5);
		expect(result.refit!.durationMs).toBeLessThanOrEqual(total - hookMs * hooks + 5);

		let offset = 0;
		const realNow = performance.now.bind(performance);
		const clock = spyOn(performance, 'now').mockImplementation(() => realNow() + offset);
		const tracker = trackWinners(() => {
			offset += 5000;
		});
		try {
			const plain = await nestedCrossValidate({ ...svc, refit: true }).result;
			expect(tracker.disposals()).toBe(svc.outerFolds);
			for (const fold of plain.folds) expect(fold.durationMs).toBeLessThan(5000);
			plain.refit!.model.dispose();
			expect(tracker.disposals()).toBe(svc.outerFolds + 1);
		} finally {
			tracker.restore();
			clock.mockRestore();
		}
	}, 60000);

	it('disposes the refit model when its hook fails', async () => {
		const tracker = trackWinners();
		try {
			const run = nestedCrossValidate(
				{ ...svc, refit: true },
				{
					onModel: (_model, context) => {
						if (context.kind === 'refit') throw new Error('refit hook');
					}
				}
			);
			await expect(run.result).rejects.toMatchObject({ code: 'callback-failed' });
			expect(tracker.disposals()).toBe(svc.outerFolds + 1);
		} finally {
			tracker.restore();
		}
	}, 60000);
});
