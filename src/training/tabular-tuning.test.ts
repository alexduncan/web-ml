import 'fake-indexeddb/auto';
import { describe, expect, spyOn, test } from 'bun:test';
import { PCA, PCAPipeline } from '../models/dimensionality-reduction';
import { SVC } from '../models/support-vector-machines';
import { LinearRegression, LogisticRegression } from '../models/linear';
import {
	rawSource,
	referenceEncoding,
	recordComputeDispatch,
	recordComputeWorkerLifecycle,
	recordTrainCalls,
	trackComputeDispatch
} from '../../test/tabular-fixtures';
import { selectBinaryDecisionThreshold } from '../core/classification-threshold';
import { BatchDatasetProvider, CombinedDatasetProvider } from './DatasetProvider';
import { createTrainingClient } from './training-client';
import { createTuner } from './TuningClient';
import { hydrateTrainingResult } from './hydrate';
import { TrainingStateCache } from './TrainingStateCache';
import { WeightCache } from './WeightCache';
import { FittedTabularPreprocessor, type TabularRows } from './tabular-preprocessing';
import type { TrainingData, TrainingEvent, TuningResult } from './types';

const columns = [
	{ name: 'age', kind: 'numeric' as const },
	{
		name: 'colour',
		kind: 'categorical' as const,
		categories: ['green', 'unused', 'blue', 'red', 'purple']
	}
];
const trainRows: TabularRows = [
	[21, 'blue'],
	[35, 'red'],
	[null, 'blue'],
	[48, 'green'],
	[52, 'red'],
	[29, null],
	[44, 'green'],
	[61, 'red'],
	[33, 'blue'],
	[57, 'green'],
	[26, 'blue'],
	[40, 'red']
];
const trainTargets = [0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1];
const benignHold: TabularRows = [
	[30, 'blue'],
	[50, 'red'],
	[58, 'green'],
	[27, 'blue']
];
const hostileHold: TabularRows = [
	[1e300, 'blue'],
	[50, 'purple'],
	[58, 'green'],
	[-1e300, 'blue']
];
const holdTargets = [0, 1, 1, 0];
const search = {
	searchSpace: { learningRate: { kind: 'categorical' as const, values: [0.05] } },
	baseOptions: { solver: 'sgd' as const, maxIter: 60, tol: 0 },
	classLabels: ['neg', 'pos'],
	scoring: 'accuracy' as const,
	strategy: { kind: 'random-search' as const, nTrials: 1, randomState: 3 }
};

test('threshold scoring validation and alias memory planning agree through both training routes', async () => {
	const input = () => dense([[0], [1], [2], [3], [4], [5]], [0, 0, 0, 1, 1, 1]);
	const message =
		'Threshold tuning requires one of these scorers: accuracy, balanced-accuracy, recall-macro, f1, f1-macro, precision-macro, matthews-correlation.';
	for (const scoring of ['recall', 'false-positive-rate', 'log-loss', 'roc-auc'] as const) {
		const direct = createTuner().search({
			algorithm: 'logistic-regression',
			trainingData: input(),
			validationData: input(),
			...search,
			scoring,
			thresholdTuning: {}
		});
		const facade = createTrainingClient().train({
			algorithm: 'hyperparameter-tuning',
			targetAlgorithm: 'logistic-regression',
			data: input(),
			trainingSampleCount: 4,
			validationSampleCount: 2,
			...search,
			scoring,
			thresholdTuning: {}
		});
		const results = await Promise.allSettled([direct.result, facade.result]);
		for (const result of results)
			expect(result).toMatchObject({
				status: 'rejected',
				reason: { code: 'invalid-request', message }
			});
	}
	const run = (scoring: 'balanced-accuracy' | 'recall-macro') =>
		createTuner().search({
			algorithm: 'logistic-regression',
			trainingData: input(),
			validationData: input(),
			...search,
			scoring,
			thresholdTuning: {},
			memoryBudgetBytes: 1
		}).result;
	const results = await Promise.allSettled([run('balanced-accuracy'), run('recall-macro')]);
	for (const result of results)
		expect(result).toMatchObject({
			status: 'rejected',
			reason: { code: 'wasm-out-of-memory' }
		});
	if (results[0]!.status === 'rejected' && results[1]!.status === 'rejected')
		expect(results[0]!.reason.message).toBe(results[1]!.reason.message);
});

function dense(matrix: number[][], labels: number[]): TrainingData {
	return {
		sampleCount: matrix.length,
		featureCount: matrix[0]!.length,
		targetCount: 1,
		batches: (async function* () {
			yield {
				rowCount: matrix.length,
				features: Float64Array.from(matrix.flat()),
				targets: Float64Array.from(labels)
			};
		})()
	};
}

async function collect(events: AsyncIterable<TrainingEvent>): Promise<TrainingEvent[]> {
	const found: TrainingEvent[] = [];
	for await (const event of events) found.push(event);
	return found;
}

async function rejection(promise: Promise<unknown>): Promise<unknown> {
	const [outcome] = await Promise.allSettled([promise]);
	if (outcome.status === 'fulfilled') throw new Error('Expected a rejection.');
	return outcome.reason;
}

const codeOf = (error: unknown) => (error as { code?: unknown }).code;
const coefficients = (model: LogisticRegression) => [
	...(model.coef_!.toArray() as number[]),
	Number(model.intercept_!.get([0]))
];

/** Direct client request equivalent to the facade, with the two sources combined by the caller. */
function directRequest(
	training: ReturnType<typeof rawSource>,
	holdout: ReturnType<typeof rawSource>,
	extra: Record<string, unknown> = {}
) {
	return {
		algorithm: 'hyperparameter-tuning' as const,
		targetAlgorithm: 'logistic-regression' as const,
		...search,
		trainingSampleCount: training.rows,
		validationSampleCount: holdout.rows,
		preprocessing: { columns: training.columns },
		data: new CombinedDatasetProvider([
			new BatchDatasetProvider(training.make('batches') as TrainingData),
			new BatchDatasetProvider(holdout.make('batches') as TrainingData)
		]),
		...extra
	};
}

describe('explicit-holdout tuning with tabular preprocessing', () => {
	test('shares and cleans up the stage pool across concurrent random trials', async () => {
		const lifecycle = recordComputeWorkerLifecycle();
		try {
			const request = directRequest(
				rawSource(trainRows, columns, trainTargets),
				rawSource(benignHold, columns, holdTargets),
				{
					searchSpace: {
						learningRate: { kind: 'categorical', values: [0.01, 0.02, 0.05, 0.1] }
					},
					strategy: { kind: 'random-search', nTrials: 4, randomState: 3 },
					maxWorkers: 4
				}
			);
			const result = (await createTrainingClient().train(request as never)
				.result) as unknown as TuningResult<'logistic-regression'>;
			expect(result.trials).toHaveLength(4);
			expect(lifecycle.log.constructed).toBeGreaterThanOrEqual(1);
			expect(lifecycle.log).toEqual({
				constructed: lifecycle.log.constructed,
				terminated: lifecycle.log.constructed,
				peakLive: 1
			});
		} finally {
			lifecycle.restore();
		}
	});
	test('returns mixed datetime mappings for explicit and inner-fold searches', async () => {
		const schema = [
			{ name: 'x', kind: 'numeric' },
			{ name: 'c', kind: 'categorical' },
			{ name: 'when', kind: 'datetime' }
		] as const;
		const cells: TabularRows = trainTargets.map((_, i) => [
			i,
			i % 2 ? 'a' : 'b',
			i === 0 ? null : 1704067200000 + i * 86400000
		]);
		for (const mode of ['holdout', 'inner'] as const) {
			const source = rawSource(cells, schema, trainTargets);
			const held = rawSource(cells.slice(0, 4), source.columns, trainTargets.slice(0, 4));
			const common = {
				algorithm: 'logistic-regression' as const,
				trainingData: source.make() as TrainingData,
				preprocessing: { columns: source.columns },
				...search
			};
			const outcome =
				mode === 'holdout'
					? await createTuner().search({
							...common,
							validationData: held.make() as TrainingData
						}).result
					: await createTuner().search({
							...common,
							innerFoldAssignments: Uint32Array.from(trainTargets, (_, i) => i % 3),
							innerFoldCount: 3
						} as never).result;
			expect(
				outcome
					.outputColumns!.filter((column) => column.role === 'datetime')
					.map((column) => column.role === 'datetime' && column.output)
			).toEqual([
				'month-sin',
				'month-cos',
				'day-of-week-sin',
				'day-of-week-cos',
				'elapsed-days'
			]);
			outcome.outputColumns!.forEach((column, index) => {
				if (column.role === 'datetime')
					expect(outcome.featureNamesOut![index]).toBe(
						JSON.stringify([column.source, { datetime: column.output }])
					);
			});
			expect(outcome.featureNamesOut!.length).toBe(
				(outcome.bestModel as LogisticRegression).coef_!.shape.at(-1)
			);
		}
	});
	test('validates PCA search domains against datetime-expanded width', async () => {
		const schema = [{ name: 'when', kind: 'datetime' }] as const;
		const cells = trainTargets.map((_, i) => [Date.UTC(2020 + (i % 3), 0, i + 1)]);
		for (const nComponents of [2, 3]) {
			const source = rawSource(cells, schema, trainTargets);
			const held = rawSource(cells.slice(0, 4), source.columns, trainTargets.slice(0, 4));
			const run = createTuner().search({
				algorithm: 'pca-pipeline',
				pipelineEstimator: {
					algorithm: 'logistic-regression',
					options: { solver: 'sgd', maxIter: 3 }
				},
				trainingData: source.make() as TrainingData,
				validationData: held.make() as TrainingData,
				preprocessing: {
					columns: source.columns,
					datetime: { features: ['year', 'elapsed-days'] }
				},
				scoring: 'accuracy',
				strategy: { kind: 'random-search', nTrials: 1 },
				searchSpace: { 'pca.nComponents': { kind: 'categorical', values: [nComponents] } }
			} as never);
			if (nComponents === 2) expect((await run.result).featureNamesOut).toHaveLength(2);
			else expect(codeOf(await rejection(run.result))).toBe('invalid-request');
		}
	});
	test('checks unseen categories before dispatching holdout candidates', async () => {
		for (const unknown of ['error', 'ignore'] as const) {
			const training = rawSource(trainRows, columns, trainTargets);
			const validation = rawSource(
				[
					[30, 'purple'],
					[50, 'red']
				],
				columns,
				[0, 1]
			);
			const dispatch = recordComputeDispatch();
			try {
				const run = createTuner().search({
					algorithm: 'logistic-regression',
					trainingData: training.make() as TrainingData,
					validationData: validation.make() as TrainingData,
					...search,
					preprocessing: {
						columns: training.columns,
						categorical: { encoding: { kind: 'one-hot', unknown } }
					}
				});
				if (unknown === 'ignore') expect((await run.result).outputColumns).toBeDefined();
				else {
					const error = await rejection(run.result);
					expect(codeOf(error)).toBe('invalid-request');
					expect((error as Error).message).toContain('colour');
					expect((error as Error).message).toContain('holdout');
					expect(dispatch.log.executes).toBe(0);
				}
			} finally {
				dispatch.restore();
			}
		}
	});
	test('matches a seeded training-only reference through both entry points', async () => {
		const reference = referenceEncoding(trainRows, benignHold, columns);
		const trainMatrix = referenceEncoding(trainRows, trainRows, columns).matrix;
		const dense1 = await createTuner().search({
			algorithm: 'logistic-regression',
			trainingData: dense(trainMatrix, trainTargets),
			validationData: dense(reference.matrix, holdTargets),
			thresholdTuning: {},
			...search
		}).result;
		const outcomes: TuningResult<'logistic-regression'>[] = [];
		const states: string[] = [];
		for (const route of ['facade', 'direct'] as const)
			for (const [hold, reads] of [
				[benignHold, 1],
				[hostileHold, 1]
			] as const) {
				const training = rawSource(trainRows, columns, trainTargets);
				const holdout = rawSource(hold, columns, holdTargets);
				const outcome =
					route === 'facade'
						? await createTuner().search({
								algorithm: 'logistic-regression',
								trainingData: training.make() as TrainingData,
								validationData: holdout.make() as TrainingData,
								preprocessing: { columns: training.columns },
								thresholdTuning: {},
								...search
							}).result
						: ((await createTrainingClient().train(
								directRequest(training, holdout, { thresholdTuning: {} }) as never
							).result) as unknown as TuningResult<'logistic-regression'>);
				expect([training.reads.count, holdout.reads.count]).toEqual([reads, reads]);
				outcomes.push(outcome);
				states.push(JSON.stringify(outcome.preprocessor!.toJSON()));
			}
		// An extreme held-out value, a held-out-only category and a reordered dictionary change nothing.
		for (const state of states) expect(state).toBe(states[0]!);
		const benign = outcomes[0]!;
		for (const outcome of outcomes) {
			expect(outcome.featureNamesOut).toEqual(reference.names);
			expect(outcome.outputColumns).toEqual(outcome.preprocessor!.outputColumns);
			expect(outcome.bestModel).toBeInstanceOf(LogisticRegression);
			expect(outcome.decisionThresholdPositiveLabel).toBe('pos');
		}
		for (const outcome of [outcomes[0]!, outcomes[2]!]) {
			expect(outcome.bestScore).toBeCloseTo(dense1.bestScore, 12);
			expect(outcome.bestDecisionThreshold).toBeCloseTo(dense1.bestDecisionThreshold!, 12);
			const actual = coefficients(outcome.bestModel);
			coefficients(dense1.bestModel).forEach((value, index) =>
				expect(actual[index]!).toBeCloseTo(value, 9)
			);
			expect(outcome.bestModel.predict(reference.matrix)).toEqual(
				dense1.bestModel.predict(reference.matrix)
			);
		}
		// The hostile holdout is scored with the training-only transform, which zeroes 'purple'.
		const hostileManual = referenceEncoding(trainRows, hostileHold, columns);
		expect(hostileManual.matrix[1]!.slice(1)).toEqual([0, 0, 0]);
		expect(outcomes[1]!.bestModel.predict(hostileManual.matrix)).toEqual(
			benign.bestModel.predict(hostileManual.matrix)
		);
	});

	test('keeps the winner snapshot only on bestResult and restores it from a completed lookup', async () => {
		const key = `tuning-cache-${crypto.randomUUID()}`;
		const training = rawSource(trainRows, columns, trainTargets);
		const holdout = rawSource(hostileHold, columns, holdTargets);
		const request = directRequest(training, holdout, { thresholdTuning: {} });
		const live = (await createTrainingClient().train(request as never, { cacheKey: key })
			.result) as unknown as TuningResult<'logistic-regression'>;
		const reads = [training.reads.count, holdout.reads.count];
		const state = await createTrainingClient().checkTrainingState(key);
		if (state === false || state.status !== 'completed')
			throw new Error('Expected completion.');
		expect([training.reads.count, holdout.reads.count]).toEqual(reads);
		if (state.result.algorithm !== 'hyperparameter-tuning') throw new Error('Expected tuning.');
		expect('preprocessorState' in state.result).toBe(false);
		const snapshot = state.result.bestResult.preprocessorState;
		expect(snapshot).toBeDefined();
		const fromState = FittedTabularPreprocessor.fromJSON(snapshot);
		const probe: TabularRows = [
			[null, 'blue'],
			[40, 'purple'],
			[33, 'never-seen'],
			[50, null]
		];
		const expected = live.bestModel.predict(live.preprocessor!.transform(probe));
		expect(state.featureNamesOut).toEqual(live.featureNamesOut!);
		expect(state.outputColumns).toEqual(live.outputColumns!);
		expect(fromState.featureNamesOut).toEqual(live.featureNamesOut!);
		expect(state.preprocessor!.transform(probe).data).toEqual(
			live.preprocessor!.transform(probe).data
		);
		const hydrated = (await hydrateTrainingResult(
			{ ...request, data: request.data } as never,
			state.result
		)) as unknown as TuningResult<'logistic-regression'>;
		expect(hydrated.featureNamesOut).toEqual(live.featureNamesOut!);
		const restored = state.model as unknown as TuningResult<'logistic-regression'>;
		for (const winner of [restored.bestModel, hydrated.bestModel])
			expect(winner.predict(fromState.transform(probe))).toEqual(expected);
		expect(live.bestDecisionThreshold).toBeDefined();
		expect(restored.bestDecisionThreshold).toBe(live.bestDecisionThreshold!);
		// The record keeps the whole transport dictionary; the snapshot only what was learnt.
		const record = await new TrainingStateCache().get(key);
		if (record?.status !== 'completed') throw new Error('Expected a stored record.');
		const stored = record.request.preprocessing!.columns[1]!;
		expect(stored.kind === 'categorical' && stored.categories).toEqual(columns[1]!.categories);
		const learnt = snapshot!.columns[1]!;
		expect(
			learnt.kind === 'categorical' &&
				'encoding' in learnt &&
				learnt.encoding.kind === 'one-hot' &&
				learnt.encoding.categories
		).toEqual(['blue', 'green', 'red']);
		// A dense winner and its restored lookup omit the new fields.
		const denseKey = `${key}-dense`;
		const denseRun = await createTuner().search({
			algorithm: 'logistic-regression',
			trainingData: dense(
				referenceEncoding(trainRows, trainRows, columns).matrix,
				trainTargets
			),
			validationData: dense(
				referenceEncoding(trainRows, benignHold, columns).matrix,
				holdTargets
			),
			...search
		}).result;
		expect('preprocessor' in denseRun).toBe(false);
		await createTrainingClient().train(
			{
				algorithm: 'hyperparameter-tuning',
				targetAlgorithm: 'logistic-regression',
				...search,
				trainingSampleCount: 12,
				validationSampleCount: 4,
				data: new CombinedDatasetProvider([
					new BatchDatasetProvider(
						dense(referenceEncoding(trainRows, trainRows, columns).matrix, trainTargets)
					),
					new BatchDatasetProvider(
						dense(referenceEncoding(trainRows, benignHold, columns).matrix, holdTargets)
					)
				])
			} as never,
			{ cacheKey: denseKey }
		).result;
		const denseState = await createTrainingClient().checkTrainingState(denseKey);
		if (denseState === false || denseState.status !== 'completed')
			throw new Error('Expected completion.');
		expect('preprocessor' in denseState).toBe(false);
		expect('featureNamesOut' in denseState).toBe(false);
		expect('outputColumns' in denseState).toBe(false);
	});
});

describe('hydrating a stored tuning result', () => {
	test('validates the snapshot before building any native winner', async () => {
		const key = `svc-snapshot-${crypto.randomUUID()}`;
		const training = rawSource(trainRows, columns, trainTargets);
		const holdout = rawSource(benignHold, columns, holdTargets);
		const request = directRequest(training, holdout, {
			targetAlgorithm: 'support-vector-classifier',
			baseOptions: { kernel: 'linear' },
			searchSpace: { C: { kind: 'categorical', values: [1] } }
		});
		await createTrainingClient().train(request as never, { cacheKey: key }).result;
		const state = await createTrainingClient().checkTrainingState(key);
		if (state === false || state.status !== 'completed')
			throw new Error('Expected completion.');
		if (state.result.algorithm !== 'hyperparameter-tuning') throw new Error('Expected tuning.');
		const good = state.result;
		expect(good.bestResult.preprocessorState).toBeDefined();
		const malformed = (mutate: (snapshot: Record<string, unknown>) => void) => {
			const snapshot = structuredClone(
				good.bestResult.preprocessorState
			) as unknown as Record<string, unknown>;
			mutate(snapshot);
			return {
				...good,
				bestResult: { ...good.bestResult, preprocessorState: snapshot }
			} as never;
		};
		const construct = spyOn(SVC, 'fromModelState');
		try {
			for (const broken of [
				malformed((snapshot) => (snapshot.version = 3)),
				malformed((snapshot) => (snapshot.columns = []))
			]) {
				const error = await rejection(hydrateTrainingResult(request as never, broken));
				expect(codeOf(error)).toBe('invalid-request');
			}
			expect(construct).not.toHaveBeenCalled();
			// The unmodified lookup still hydrates and builds the winner exactly once.
			const hydrated = (await hydrateTrainingResult(
				request as never,
				good
			)) as unknown as TuningResult<'support-vector-classifier'>;
			expect(hydrated.bestModel).toBeInstanceOf(SVC);
			expect(construct).toHaveBeenCalledTimes(1);
			hydrated.bestModel.dispose();
		} finally {
			construct.mockRestore();
		}
	}, 30000);
});

describe('opt-in holdout failures are delivered through the run', () => {
	const unit = [{ name: 'x', kind: 'numeric' as const }];
	const base = (
		training: TrainingData,
		holdout: TrainingData,
		preprocessing = { columns: unit.map((c) => c) }
	) =>
		({
			algorithm: 'logistic-regression',
			trainingData: training,
			validationData: holdout,
			preprocessing,
			...search
		}) as never;
	function source(featureCount: number, targetCount: number) {
		const state = { reads: 0 };
		const data: TrainingData = {
			sampleCount: 2,
			featureCount,
			targetCount,
			get batches() {
				state.reads += 1;
				return (async function* () {})();
			}
		};
		return { data, state };
	}

	test('reports feature, target and schema mismatches before reading either source', async () => {
		const recorder = recordTrainCalls();
		try {
			await facadeMismatches();
			expect(recorder.calls.train).toBe(0);
			// Control: the recorder does see a request that passes the dimension checks.
			const good = rawSource(trainRows, columns, trainTargets);
			const held = rawSource(benignHold, columns, holdTargets);
			await createTuner().search({
				algorithm: 'logistic-regression',
				trainingData: good.make() as TrainingData,
				validationData: held.make() as TrainingData,
				preprocessing: { columns: good.columns },
				...search
			} as never).result;
			expect(recorder.calls.train).toBe(1);
		} finally {
			recorder.restore();
		}
	});

	async function facadeMismatches() {
		const cases: [string, number, number, number, number][] = [
			['feature widths', 1, 1, 2, 1],
			['target widths', 1, 1, 1, 2],
			['source columns', 2, 1, 2, 1]
		];
		for (const [name, trainFeatures, trainTargets_, holdFeatures, holdTargets_] of cases) {
			const training = source(trainFeatures, trainTargets_);
			const holdout = source(holdFeatures, holdTargets_);
			const run = createTuner().search(base(training.data, holdout.data));
			const events = collect(run.events);
			const result = await rejection(run.result);
			const timing = await rejection(run.trainingMetrics);
			expect([name, codeOf(result)]).toEqual([name, 'invalid-request']);
			expect(timing).toBe(result);
			expect((await events).map((event) => event.type)).toEqual(['phase', 'failed']);
			expect([training.state.reads, holdout.state.reads]).toEqual([0, 0]);
		}
		const missing = createTuner().search({
			...(base(source(1, 1).data, source(1, 1).data) as object),
			validationData: undefined
		} as never);
		expect(codeOf(await rejection(missing.result))).toBe('invalid-request');
	}

	test('opt-in direct tuning rejects descriptor, split-count and short-batch mismatches', async () => {
		const dispatch = recordComputeDispatch();
		try {
			const rows: TabularRows = Array.from({ length: 8 }, (_, row) => [row, 'a']);
			const targets = rows.map((_, row) => row % 2);
			const sourceFor = () => rawSource(rows, columns, targets);
			const command = (
				source: ReturnType<typeof rawSource>,
				extra: Record<string, unknown>
			) => ({
				algorithm: 'hyperparameter-tuning' as const,
				targetAlgorithm: 'logistic-regression' as const,
				...search,
				trainingSampleCount: 6,
				validationSampleCount: 2,
				preprocessing: { columns: source.columns },
				data: source.make('provider'),
				...extra
			});
			const cases: [string, ReturnType<typeof sourceFor>, Record<string, unknown>][] = [
				// Three descriptors describe a source that has two feature columns.
				[
					'descriptor count',
					sourceFor(),
					{ preprocessing: { columns: [...columns, { name: 'extra', kind: 'numeric' }] } }
				],
				['train and holdout counts', sourceFor(), { trainingSampleCount: 5 }],
				['holdout count above the rows', sourceFor(), { validationSampleCount: 5 }]
			];
			for (const [name, source, extra] of cases) {
				const run = createTrainingClient().train(command(source, extra) as never);
				const events = collect(run.events);
				const error = await rejection(run.result);
				expect([name, codeOf(error)]).toEqual([name, 'invalid-request']);
				expect((await events).some((event) => event.type === 'tuning-progress')).toBe(
					false
				);
			}
			// A source that delivers fewer rows than it declares fails before any candidate.
			const complete = sourceFor();
			const shortSource: TrainingData = {
				sampleCount: 8,
				featureCount: 2,
				targetCount: 1,
				batches: (async function* () {
					yield {
						rowCount: 5,
						features: complete.features.slice(0, 10),
						targets: Float64Array.from(targets.slice(0, 5))
					};
				})()
			};
			const missing = createTrainingClient().train({
				...command(complete, {}),
				data: shortSource
			} as never);
			const missingEvents = collect(missing.events);
			expect(codeOf(await rejection(missing.result))).toBe('invalid-request');
			expect((await missingEvents).some((event) => event.type === 'tuning-progress')).toBe(
				false
			);
			expect(dispatch.log).toEqual({ workers: 0, executes: 0 });
		} finally {
			dispatch.restore();
		}
	});

	test('honours a pre-aborted signal first and runs normally when the dimensions agree', async () => {
		const controller = new AbortController();
		controller.abort();
		const training = source(1, 1);
		const holdout = source(2, 1);
		const run = createTuner().search(base(training.data, holdout.data), {
			signal: controller.signal
		});
		const events = await collect(run.events);
		expect(events.map((event) => event.type)).toEqual(['phase', 'cancelled']);
		expect(((await rejection(run.result)) as Error).name).toBe('AbortError');
		await rejection(run.trainingMetrics);
		expect([training.state.reads, holdout.state.reads]).toEqual([0, 0]);
		const good = rawSource(trainRows, columns, trainTargets);
		const held = rawSource(benignHold, columns, holdTargets);
		const ok = await createTuner().search({
			algorithm: 'logistic-regression',
			trainingData: good.make() as TrainingData,
			validationData: held.make() as TrainingData,
			preprocessing: { columns: good.columns },
			...search
		}).result;
		expect(ok.bestModel).toBeInstanceOf(LogisticRegression);
		// Dense searches keep their documented synchronous error.
		expect(() =>
			createTuner().search({
				algorithm: 'logistic-regression',
				trainingData: source(1, 1).data,
				validationData: source(2, 1).data,
				...search
			} as never)
		).toThrow();
	});
});

// Two fits with different observed vocabularies: fold 0 holds out every 'b' row.
const foldColumns = [
	{ name: 'x', kind: 'numeric' as const },
	{ name: 'c', kind: 'categorical' as const, categories: ['a', 'b'] }
];
const foldRows: TabularRows = [
	[0.5, 'a'],
	[1.5, 'a'],
	[2.5, 'a'],
	[3.5, 'a'],
	[4.5, 'b'],
	[5.5, 'b'],
	[6.5, 'b'],
	[7.5, 'b']
];
const foldTargets = [0, 1, 0, 1, 0, 1, 0, 1];
const foldAssignments = Uint32Array.from([1, 1, 2, 2, 0, 0, 0, 0]);

function foldSearch(extra: Record<string, unknown>) {
	const source = rawSource(foldRows, foldColumns, foldTargets);
	return {
		source,
		run: createTuner().search({
			trainingData: source.make() as TrainingData,
			innerFoldAssignments: foldAssignments,
			innerFoldCount: 3,
			preprocessing: { columns: source.columns },
			...extra
		} as never)
	};
}

const pipelineBase = {
	algorithm: 'pca-pipeline' as const,
	pipelineEstimator: {
		algorithm: 'logistic-regression' as const,
		options: { solver: 'sgd' as const, learningRate: 0.1, maxIter: 20, tol: 0 }
	},
	scoring: 'accuracy' as const,
	strategy: { kind: 'random-search' as const, nTrials: 1, randomState: 2 }
};

describe('fold-dependent PCA component domains', () => {
	const dispatched = trackComputeDispatch();
	test('uses grouped and indicator output width for PCA domain checks', async () => {
		const { run } = foldSearch({
			...pipelineBase,
			searchSpace: { 'pca.nComponents': { kind: 'categorical', values: [4] } },
			preprocessing: {
				columns: foldColumns,
				numeric: { missingIndicator: true },
				categorical: { encoding: { kind: 'one-hot', maxCategories: 2 } }
			}
		});
		const error = await rejection(run.result);
		expect(codeOf(error)).toBe('invalid-request');
		expect(dispatched()).toEqual({ workers: 0, executes: 0 });
	});
	test('rejects the whole opt-in search when any admissible count cannot fit any fold', async () => {
		for (const values of [[2, 3], [3]]) {
			const { source, run } = foldSearch({
				...pipelineBase,
				searchSpace: { 'pca.nComponents': { kind: 'categorical', values } }
			});
			const events = collect(run.events);
			const error = await rejection(run.result);
			expect([values, codeOf(error)]).toEqual([values, 'invalid-request']);
			expect(String((error as Error).message)).toContain('inner fold 0');
			expect(String((error as Error).message)).toContain('PCA nComponents 3');
			expect((await events).some((event) => event.type === 'tuning-progress')).toBe(false);
			expect(source.reads.count).toBe(1);
			// Rejected before the first candidate or PCA stage was dispatched to any worker.
			expect(dispatched()).toEqual({ workers: 0, executes: 0 });
		}
		const integerRange = foldSearch({
			...pipelineBase,
			searchSpace: { 'pca.nComponents': { kind: 'integer', min: 1, max: 3 } }
		});
		expect(codeOf(await rejection(integerRange.run.result))).toBe('invalid-request');
		const uniformMax = foldSearch({
			...pipelineBase,
			searchSpace: { 'pca.nComponents': { kind: 'uniform', min: 1, max: 3 } }
		});
		expect(codeOf(await rejection(uniformMax.run.result))).toBe('invalid-request');
		const fixed = foldSearch({
			...pipelineBase,
			searchSpace: { 'estimator.learningRate': { kind: 'categorical', values: [0.1] } },
			baseOptions: { pcaOptions: { nComponents: 3 } }
		});
		expect(codeOf(await rejection(fixed.run.result))).toBe('invalid-request');
		expect(dispatched()).toEqual({ workers: 0, executes: 0 });
	});

	test('a feasible domain succeeds and matches manually encoded fold scores', async () => {
		const { run } = foldSearch({
			...pipelineBase,
			searchSpace: { 'pca.nComponents': { kind: 'categorical', values: [2] } }
		});
		const tuned = await run.result;
		const scores: number[] = [];
		for (let fold = 0; fold < 3; fold += 1) {
			const fit = foldRows.filter((_, row) => foldAssignments[row] !== fold);
			const hold = foldRows.filter((_, row) => foldAssignments[row] === fold);
			const labels = foldTargets.filter((_, row) => foldAssignments[row] !== fold);
			const expected = foldTargets.filter((_, row) => foldAssignments[row] === fold);
			const train = referenceEncoding(fit, fit, foldColumns).matrix;
			const held = referenceEncoding(fit, hold, foldColumns).matrix;
			const model = (
				await createTrainingClient().train({
					...pipelineBase,
					algorithm: 'pca-pipeline',
					pcaOptions: { nComponents: 2 },
					estimator: pipelineBase.pipelineEstimator,
					data: dense(train, labels)
				} as never).result
			).model as PCAPipeline;
			const predicted = model.predict(held) as number[];
			scores.push(
				predicted.filter((value, index) => value === expected[index]).length /
					expected.length
			);
		}
		// Control: the recorder sees the dispatch that the infeasible cases never reach.
		expect(dispatched().executes).toBeGreaterThan(0);
		expect(tuned.bestScore).toBeCloseTo(scores.reduce((a, b) => a + b, 0) / 3, 12);
		expect(tuned.bestModel).toBeInstanceOf(PCAPipeline);
		expect(tuned.preprocessor).toBeInstanceOf(FittedTabularPreprocessor);
	});

	test('resolves an omitted count separately for each fit, including the final refit', async () => {
		const { run } = foldSearch({
			...pipelineBase,
			searchSpace: { 'estimator.learningRate': { kind: 'categorical', values: [0.1] } }
		});
		const tuned = await run.result;
		// The final refit sees both categories (width 3) and 8 rows, so its default is min(8, 3) = 3.
		expect(tuned.featureNamesOut).toEqual(['["x"]', '["c","a"]', '["c","b"]']);
		expect((tuned.bestModel as PCAPipeline).pca.toJSON().components).toHaveLength(3);
	});

	test('rejects an infeasible explicit-holdout pipeline count on both routes, naming the partition', async () => {
		const training = () =>
			rawSource(foldRows.slice(0, 4), foldColumns, foldTargets.slice(0, 4));
		const holdout = () => rawSource(foldRows.slice(4), foldColumns, foldTargets.slice(4));
		for (const values of [[2, 3], [3]]) {
			const spaces = { 'pca.nComponents': { kind: 'categorical' as const, values } };
			const first = training();
			const facade = createTuner().search({
				...pipelineBase,
				trainingData: first.make() as TrainingData,
				validationData: holdout().make() as TrainingData,
				preprocessing: { columns: first.columns },
				searchSpace: spaces
			} as never);
			const facadeEvents = collect(facade.events);
			const facadeError = await rejection(facade.result);
			const second = training();
			const directError = await rejection(
				createTrainingClient().train({
					algorithm: 'hyperparameter-tuning',
					targetAlgorithm: 'pca-pipeline',
					pipelineEstimator: pipelineBase.pipelineEstimator,
					scoring: 'accuracy',
					strategy: pipelineBase.strategy,
					searchSpace: spaces,
					trainingSampleCount: 4,
					validationSampleCount: 4,
					preprocessing: { columns: second.columns },
					data: new CombinedDatasetProvider([
						new BatchDatasetProvider(second.make() as TrainingData),
						new BatchDatasetProvider(holdout().make() as TrainingData)
					])
				} as never).result
			);
			for (const error of [facadeError, directError]) {
				expect(codeOf(error)).toBe('invalid-request');
				expect(String((error as Error).message)).toContain(
					'explicit-holdout training partition'
				);
			}
			expect((await facadeEvents).some((event) => event.type === 'tuning-progress')).toBe(
				false
			);
			expect(dispatched()).toEqual({ workers: 0, executes: 0 });
		}
	});
});

describe('standalone PCA search', () => {
	const dispatched = trackComputeDispatch();
	const category = [{ name: 'c', kind: 'categorical' as const, categories: ['A', 'B', 'C'] }];
	const pcaSearch = (
		training: TabularRows,
		holdout: TabularRows,
		searchSpace: Record<string, unknown>,
		route: 'facade' | 'direct' = 'facade'
	) => {
		const fit = rawSource(training, category);
		const held = rawSource(holdout, category);
		const shared = {
			scoring: 'reconstruction-error',
			strategy: { kind: 'random-search', nTrials: 1, randomState: 1 },
			baseOptions: { center: false },
			searchSpace
		};
		const result =
			route === 'facade'
				? createTuner().search({
						algorithm: 'pca',
						trainingData: fit.make() as TrainingData,
						validationData: held.make() as TrainingData,
						preprocessing: { columns: fit.columns },
						...shared
					} as never)
				: createTrainingClient().train({
						algorithm: 'hyperparameter-tuning',
						targetAlgorithm: 'pca',
						trainingSampleCount: training.length,
						validationSampleCount: holdout.length,
						preprocessing: { columns: fit.columns },
						data: new CombinedDatasetProvider([
							new BatchDatasetProvider(fit.make() as TrainingData),
							new BatchDatasetProvider(held.make() as TrainingData)
						]),
						...shared
					} as never);
		return result;
	};
	const allA: TabularRows = [['A'], ['A'], ['A'], ['A']];
	const holdB: TabularRows = [['B'], ['B']];

	test('width-one partition rejects every infeasible domain before any dispatch', async () => {
		for (const route of ['facade', 'direct'] as const)
			for (const searchSpace of [
				{ nComponents: { kind: 'categorical', values: [1, 2] } },
				{ nComponents: { kind: 'integer', min: 1, max: 2 } },
				{ nComponents: { kind: 'categorical', values: [2] } }
			]) {
				const run = pcaSearch(allA, holdB, searchSpace, route);
				const events = collect(run.events);
				const error = await rejection(run.result);
				expect([route, codeOf(error)]).toEqual([route, 'invalid-request']);
				const message = String((error as Error).message);
				expect(message).toContain('explicit-holdout training partition');
				expect(message).toContain('PCA nComponents 2');
				expect(message).toContain('1..1');
				expect((await events).some((event) => event.type === 'tuning-progress')).toBe(
					false
				);
				expect([route, dispatched()]).toEqual([route, { workers: 0, executes: 0 }]);
			}
	});

	test('a feasible count matches a manual encode-then-PCA reference through both routes', async () => {
		const reference = await createTuner().search({
			algorithm: 'pca',
			trainingData: {
				sampleCount: 4,
				featureCount: 1,
				targetCount: 0,
				batches: (async function* () {
					yield { rowCount: 4, features: Float64Array.from([1, 1, 1, 1]) };
				})()
			},
			validationData: {
				sampleCount: 2,
				featureCount: 1,
				targetCount: 0,
				batches: (async function* () {
					yield { rowCount: 2, features: Float64Array.from([0, 0]) };
				})()
			},
			scoring: 'reconstruction-error',
			strategy: { kind: 'random-search', nTrials: 1, randomState: 1 },
			baseOptions: { center: false },
			searchSpace: { nComponents: { kind: 'categorical', values: [1] } }
		}).result;
		for (const route of ['facade', 'direct'] as const) {
			const run = pcaSearch(
				allA,
				holdB,
				{ nComponents: { kind: 'categorical', values: [1] } },
				route
			);
			const tuned = (await run.result) as unknown as TuningResult<'pca'>;
			expect(tuned.bestScore).toBeCloseTo(reference.bestScore, 12);
			expect(tuned.featureNamesOut).toEqual(['["c","A"]']);
		}
	});

	test('an encoded width above the raw width passes, defaults per fit and never refits', async () => {
		const training: TabularRows = [['A'], ['B'], ['A'], ['B']];
		const holdout: TabularRows = [['C'], ['C']];
		const outcomes: TuningResult<'pca'>[] = [];
		for (const route of ['facade', 'direct'] as const) {
			const mixed = await pcaSearch(
				training,
				holdout,
				{ nComponents: { kind: 'categorical', values: [1, 2] } },
				route
			).result;
			expect((mixed as unknown as TuningResult<'pca'>).trials).toHaveLength(1);
			const defaulted = (await pcaSearch(
				training,
				holdout,
				{ center: { kind: 'categorical', values: [false] } },
				route
			).result) as unknown as TuningResult<'pca'>;
			outcomes.push(defaulted);
			expect(defaulted.bestModel).toBeInstanceOf(PCA);
			expect((defaulted.bestModel as PCA).toJSON().components).toHaveLength(2);
			expect(defaulted.featureNamesOut).toEqual(['["c","A"]', '["c","B"]']);
		}
		expect(JSON.stringify(outcomes[0]!.preprocessor!.toJSON())).toBe(
			JSON.stringify(outcomes[1]!.preprocessor!.toJSON())
		);
	});

	test('a dense control keeps the metadata-time rejection at raw width', async () => {
		const dense1 = (values: number[]) =>
			createTuner().search({
				algorithm: 'pca',
				trainingData: {
					sampleCount: 4,
					featureCount: 1,
					targetCount: 0,
					batches: (async function* () {
						yield { rowCount: 4, features: Float64Array.from([1, 2, 3, 4]) };
					})()
				},
				validationData: {
					sampleCount: 2,
					featureCount: 1,
					targetCount: 0,
					batches: (async function* () {
						yield { rowCount: 2, features: Float64Array.from([1, 2]) };
					})()
				},
				scoring: 'reconstruction-error',
				strategy: { kind: 'random-search', nTrials: 1 },
				searchSpace: { nComponents: { kind: 'categorical', values } }
			});
		expect(codeOf(await rejection(dense1([1, 2]).result))).toBe('invalid-request');
		expect((await dense1([1]).result).bestModel).toBeInstanceOf(PCA);
	});
});

describe('inner folds, promotions and the final refit', () => {
	const logistic = {
		algorithm: 'logistic-regression' as const,
		searchSpace: { learningRate: { kind: 'categorical' as const, values: [0.1] } },
		baseOptions: { solver: 'sgd' as const, maxIter: 30, tol: 0 },
		classLabels: ['neg', 'pos'],
		scoring: 'accuracy' as const,
		strategy: { kind: 'random-search' as const, nTrials: 1, randomState: 4 }
	};

	test('reproduces manual fold scores, the pooled threshold and a full-width refit', async () => {
		const { run } = foldSearch({ ...logistic, thresholdTuning: {} });
		const tuned = await run.result;
		const probabilities: number[] = [];
		const positives: number[] = [];
		const accuracies: number[] = [];
		for (let fold = 0; fold < 3; fold += 1) {
			const fit = foldRows.filter((_, row) => foldAssignments[row] !== fold);
			const hold = foldRows.filter((_, row) => foldAssignments[row] === fold);
			const labels = foldTargets.filter((_, row) => foldAssignments[row] !== fold);
			const expected = foldTargets.filter((_, row) => foldAssignments[row] === fold);
			const model = (
				await createTrainingClient().train({
					algorithm: 'logistic-regression',
					classLabels: logistic.classLabels,
					options: { ...logistic.baseOptions, learningRate: 0.1 },
					data: dense(referenceEncoding(fit, fit, foldColumns).matrix, labels)
				}).result
			).model;
			const held = referenceEncoding(fit, hold, foldColumns).matrix;
			const p = model.predictProbability(held).toArray() as number[];
			probabilities.push(...p);
			positives.push(...expected);
			accuracies.push(
				expected.filter((t, i) => (p[i]! >= 0.5 ? 1 : 0) === t).length / expected.length
			);
		}
		const selected = selectBinaryDecisionThreshold(
			{
				probabilities: Float64Array.from(probabilities),
				positiveTargets: Uint8Array.from(positives)
			},
			'accuracy'
		);
		expect(tuned.bestDecisionThreshold).toBeCloseTo(selected.threshold, 12);
		expect(tuned.bestScore).toBeCloseTo(selected.score, 12);
		expect(tuned.decisionThresholdPositiveLabel).toBe('pos');
		// The winner is refitted on every search-training row, so it may learn categories a fold lacked.
		expect(tuned.featureNamesOut).toEqual(['["x"]', '["c","a"]', '["c","b"]']);
		const all = referenceEncoding(foldRows, foldRows, foldColumns).matrix;
		const refit = (
			await createTrainingClient().train({
				algorithm: 'logistic-regression',
				classLabels: logistic.classLabels,
				options: { ...logistic.baseOptions, learningRate: 0.1 },
				data: dense(all, foldTargets)
			}).result
		).model;
		const actual = coefficients(tuned.bestModel as LogisticRegression);
		coefficients(refit).forEach((value, index) => expect(actual[index]!).toBeCloseTo(value, 9));
		expect(accuracies).toHaveLength(3);
	});

	test('a resumed Hyperband rung equals an uninterrupted fit on the same transform', async () => {
		const training = rawSource(trainRows, columns, trainTargets);
		const holdout = rawSource(benignHold, columns, holdTargets);
		const tuned = await createTuner().search({
			algorithm: 'logistic-regression',
			trainingData: training.make() as TrainingData,
			validationData: holdout.make() as TrainingData,
			preprocessing: { columns: training.columns },
			searchSpace: { solver: { kind: 'categorical', values: ['adam'] } },
			baseOptions: { maxIter: 2, tol: 0 },
			classLabels: ['neg', 'pos'],
			scoring: 'accuracy',
			strategy: { kind: 'hyperband', maxResource: 9, eta: 3, cooldownMs: 0 },
			maxWorkers: 2
		}).result;
		const matrix = referenceEncoding(trainRows, trainRows, columns).matrix;
		const direct = (
			await createTrainingClient().train({
				algorithm: 'logistic-regression',
				classLabels: ['neg', 'pos'],
				options: { solver: 'adam', maxIter: 9, nIterations: 9, tol: 0 },
				data: dense(matrix, trainTargets)
			}).result
		).model;
		const probe = referenceEncoding(trainRows, benignHold, columns).matrix;
		const resumed = tuned.bestModel.predictProbability(probe).toArray() as number[];
		const expected = direct.predictProbability(probe).toArray() as number[];
		resumed.forEach((value, index) => expect(value).toBeCloseTo(expected[index]!, 10));
		expect(tuned.featureNamesOut).toHaveLength(4);
		expect(tuned.outputColumns).toHaveLength(4);
		// The champion is the lowest-numbered trial that reached the top resource at the best
		// score, and it got there by promotion: the same trial was evaluated at every lower rung.
		const atTop = tuned.trials.filter(
			(trial) => trial.resource === 9 && trial.score === tuned.bestScore
		);
		expect(atTop.length).toBeGreaterThan(1);
		const winner = Math.min(...atTop.map((trial) => trial.trialId));
		const history = tuned.trials.filter((trial) => trial.trialId === winner);
		expect(history.map((trial) => trial.resource)).toEqual([1, 3, 9]);
		expect(history.map((trial) => trial.status)).toEqual([
			'completed',
			'completed',
			'completed'
		]);
		// Trials that started at the top resource trained from scratch, so they are not the winner.
		expect(tuned.trials.some((trial) => trial.resource === 9 && trial.trialId > winner)).toBe(
			true
		);
	});

	test('a checkpoint stored under a different transform is refused instead of resumed', async () => {
		const original = WeightCache.prototype.get;
		let tampered = 0;
		const spy = spyOn(WeightCache.prototype, 'get').mockImplementation(async function (
			this: WeightCache,
			runId,
			trialId,
			rung,
			foldIndex
		) {
			const checkpoint = await original.call(this, runId, trialId, rung, foldIndex);
			const state = checkpoint?.result.preprocessorState;
			if (!checkpoint || trialId === 0 || !state) return checkpoint;
			tampered += 1;
			const [first, ...rest] = state.columns;
			const shifted =
				first?.kind !== 'numeric'
					? first!
					: state.version === 1 && 'mean' in first
						? { ...first, mean: first.mean + 1 }
						: 'imputation' in first
							? {
									...first,
									imputation: {
										...first.imputation,
										value: first.imputation.value + 1
									}
								}
							: first;
			return {
				...checkpoint,
				result: {
					...checkpoint.result,
					preprocessorState: { ...state, columns: [shifted, ...rest] }
				}
			};
		});
		try {
			const training = rawSource(trainRows, columns, trainTargets);
			const holdout = rawSource(benignHold, columns, holdTargets);
			const outcome = await createTuner()
				.search({
					algorithm: 'logistic-regression',
					trainingData: training.make() as TrainingData,
					validationData: holdout.make() as TrainingData,
					preprocessing: { columns: training.columns },
					searchSpace: { solver: { kind: 'categorical', values: ['adam'] } },
					baseOptions: { maxIter: 2, tol: 0 },
					classLabels: ['neg', 'pos'],
					scoring: 'accuracy',
					strategy: { kind: 'hyperband', maxResource: 9, eta: 3, cooldownMs: 0 },
					maxWorkers: 2
				})
				.result.then(
					(value) => ({ value }),
					(error: unknown) => ({ error })
				);
			expect(tampered).toBeGreaterThan(0);
			const messages =
				'error' in outcome
					? [String((outcome.error as Error).message)]
					: outcome.value.trials.flatMap((trial) =>
							trial.error === undefined ? [] : [String(trial.error)]
						);
			expect(messages.length).toBeGreaterThan(0);
			for (const message of messages) expect(message).toContain('fitted transform');
			if ('error' in outcome) expect(codeOf(outcome.error)).toBe('numerical-failure');
			else
				// The refused promotion is recorded on the trial, which never completes a higher rung.
				expect(
					outcome.value.trials.some(
						(trial) => trial.trialId === 1 && trial.resource === 9
					)
				).toBe(false);
		} finally {
			spy.mockRestore();
		}
	});
});

describe('finite transformed features before any candidate starts', () => {
	const unit = [{ name: 'x', kind: 'numeric' as const }];

	test('a standardised holdout overflow fails both routes with numerical-failure', async () => {
		for (const route of ['facade', 'direct'] as const) {
			const training = rawSource([[0], [1]], unit, [0, 1]);
			const holdout = rawSource([[Number.MAX_VALUE]], unit, [1]);
			const common = {
				...search,
				preprocessing: { columns: training.columns, standardize: true }
			};
			const run =
				route === 'facade'
					? createTuner().search({
							algorithm: 'logistic-regression',
							trainingData: training.make() as TrainingData,
							validationData: holdout.make() as TrainingData,
							...common
						} as never)
					: createTrainingClient().train({
							algorithm: 'hyperparameter-tuning',
							targetAlgorithm: 'logistic-regression',
							trainingSampleCount: 2,
							validationSampleCount: 1,
							data: new CombinedDatasetProvider([
								new BatchDatasetProvider(training.make() as TrainingData),
								new BatchDatasetProvider(holdout.make() as TrainingData)
							]),
							...common
						} as never);
			const events = collect(run.events);
			expect([route, codeOf(await rejection(run.result))]).toEqual([
				route,
				'numerical-failure'
			]);
			expect((await events).some((event) => event.type === 'tuning-progress')).toBe(false);
		}
		const ok = rawSource([[0], [1]], unit, [0, 1]);
		const held = rawSource([[1]], unit, [1]);
		const control = await createTuner().search({
			algorithm: 'logistic-regression',
			trainingData: ok.make() as TrainingData,
			validationData: held.make() as TrainingData,
			preprocessing: { columns: ok.columns, standardize: true },
			...search
		}).result;
		expect(control.featureNamesOut).toEqual(['["x"]']);
	});

	test('an inner-fold overflow fails, and the finite control passes', async () => {
		const values = (extreme: number): TabularRows => [
			[0],
			[1],
			[0],
			[1],
			[0],
			[1],
			[0],
			[extreme]
		];
		const targets6 = [0, 1, 0, 1, 0, 1, 0, 1];
		const assignments = Uint32Array.from([1, 1, 1, 1, 1, 1, 0, 0]);
		const attempt = (extreme: number) => {
			const source = rawSource(values(extreme), unit, targets6);
			return createTuner().search({
				algorithm: 'logistic-regression',
				trainingData: source.make() as TrainingData,
				innerFoldAssignments: assignments,
				innerFoldCount: 2,
				preprocessing: { columns: source.columns, standardize: true },
				...search
			} as never);
		};
		expect(codeOf(await rejection(attempt(Number.MAX_VALUE).result))).toBe('numerical-failure');
		expect((await attempt(1).result).bestModel).toBeInstanceOf(LogisticRegression);
	});

	test('rejects an embedded schema on either route before consuming any source', async () => {
		for (const route of ['facade', 'direct'] as const) {
			const source = rawSource(foldRows, foldColumns, foldTargets);
			const embedded = {
				algorithm: 'logistic-regression' as const,
				preprocessing: { columns: source.columns }
			};
			const pipeline = {
				...pipelineBase,
				pipelineEstimator: embedded,
				searchSpace: { 'pca.nComponents': { kind: 'categorical' as const, values: [1] } }
			};
			const run =
				route === 'facade'
					? createTuner().search({
							...pipeline,
							trainingData: source.make() as TrainingData,
							innerFoldAssignments: foldAssignments,
							innerFoldCount: 3
						} as never)
					: createTrainingClient().train({
							...pipeline,
							algorithm: 'hyperparameter-tuning',
							targetAlgorithm: 'pca-pipeline',
							trainingSampleCount: 8,
							validationSampleCount: 0,
							innerFoldAssignments: foldAssignments,
							innerFoldCount: 3,
							data: source.make('provider')
						} as never);
			expect([route, codeOf(await rejection(run.result))]).toEqual([
				route,
				'invalid-request'
			]);
			expect(source.reads.count).toBe(0);
		}
	});

	test('pooled adjusted R-squared needs one fitted predictor count in every fold', async () => {
		const regression = (assignments: Uint32Array) => {
			const source = rawSource(
				foldRows,
				foldColumns,
				foldRows.map(
					(row, index) => (row[0] as number) * 2 + index * 0.1 + (index % 3) * 0.37
				)
			);
			return createTuner().search({
				algorithm: 'linear-regression',
				trainingData: source.make() as TrainingData,
				innerFoldAssignments: assignments,
				innerFoldCount: 3,
				preprocessing: { columns: source.columns },
				searchSpace: { fitIntercept: { kind: 'categorical', values: [true] } },
				baseOptions: { solver: 'ols', penalty: 'none' },
				scoring: 'r2',
				trialMetrics: {},
				strategy: { kind: 'random-search', nTrials: 1 }
			} as never).result as Promise<TuningResult<'linear-regression'>>;
		};
		// Fold 0 lacks category 'b' (width 2); the other folds see both (width 3).
		const unequal = await regression(foldAssignments);
		const unequalReport = unequal.trials[0]!.metrics;
		if (unequalReport?.task !== 'regression') throw new Error('Expected a regression report.');
		expect(unequalReport.adjustedR2).toEqual({ available: false, reason: 'not-applicable' });
		// Every complement observes both categories, so all three fits have three columns.
		const equal = await regression(Uint32Array.from([0, 1, 2, 0, 1, 2, 0, 1]));
		const equalReport = equal.trials[0]!.metrics;
		if (equalReport?.task !== 'regression') throw new Error('Expected a regression report.');
		const expected = 1 - ((1 - equalReport.r2) * (8 - 1)) / (8 - 3 - 1);
		expect(equalReport.adjustedR2.available).toBe(true);
		if (equalReport.adjustedR2.available)
			expect(equalReport.adjustedR2.value).toBeCloseTo(expected, 10);
		expect(equal.bestModel).toBeInstanceOf(LinearRegression);
	});
});

describe('memory accounting at the encoded width', () => {
	test('fails before PCA dispatch when covariance scratch, not the matrix, exceeds the budget', async () => {
		const categories = Array.from({ length: 16 }, (_, index) => `v${index}`);
		const wide = Array.from({ length: 64 }, (_, index) => ({
			name: `c${index}`,
			kind: 'categorical' as const,
			categories
		}));
		const rows: TabularRows = Array.from({ length: 17 }, (_, row) =>
			Array.from({ length: 64 }, () => categories[Math.min(row, 15)]!)
		);
		for (const route of ['facade', 'direct'] as const) {
			const fit = rawSource(rows.slice(0, 16), wide);
			const held = rawSource(rows.slice(16), wide);
			const run =
				route === 'facade'
					? createTuner().search({
							algorithm: 'pca',
							trainingData: fit.make() as TrainingData,
							validationData: held.make() as TrainingData,
							preprocessing: { columns: fit.columns },
							searchSpace: { nComponents: { kind: 'categorical', values: [1] } },
							scoring: 'reconstruction-error',
							strategy: { kind: 'random-search', nTrials: 1 },
							maxWorkers: 1,
							memoryBudgetBytes: 3 * 1024 * 1024
						} as never)
					: createTrainingClient().train({
							algorithm: 'hyperparameter-tuning',
							targetAlgorithm: 'pca',
							trainingSampleCount: 16,
							validationSampleCount: 1,
							preprocessing: { columns: fit.columns },
							searchSpace: { nComponents: { kind: 'categorical', values: [1] } },
							scoring: 'reconstruction-error',
							strategy: { kind: 'random-search', nTrials: 1 },
							maxWorkers: 1,
							memoryBudgetBytes: 3 * 1024 * 1024,
							data: new CombinedDatasetProvider([
								new BatchDatasetProvider(fit.make() as TrainingData),
								new BatchDatasetProvider(held.make() as TrainingData)
							])
						} as never);
			const events = collect(run.events);
			const error = await rejection(run.result);
			expect([route, codeOf(error)]).toEqual([route, 'wasm-out-of-memory']);
			expect(String((error as Error).message)).toContain('memoryBudgetBytes');
			expect((await events).some((event) => event.type === 'tuning-progress')).toBe(false);
		}
	});

	/** One-hot rows: 190 fitting rows and 10 holdout rows of a single 200-category column. */
	function expandedSources() {
		const categories = Array.from({ length: 200 }, (_, index) => `v${index}`);
		const wide = [{ name: 'c', kind: 'categorical' as const, categories }];
		const rows: TabularRows = Array.from({ length: 200 }, (_, row) => [categories[row]!]);
		const labels = (part: TabularRows) => part.map((_, i) => i % 2);
		return {
			fit: rawSource(rows.slice(0, 190), wide, labels(rows.slice(0, 190))),
			held: rawSource(rows.slice(190), wide, labels(rows.slice(190)))
		};
	}

	function expandedSearch(
		sources: ReturnType<typeof expandedSources>,
		extra: Record<string, unknown>
	) {
		return createTuner().search({
			algorithm: 'logistic-regression',
			trainingData: sources.fit.make() as TrainingData,
			validationData: sources.held.make() as TrainingData,
			searchSpace: {
				learningRate: { kind: 'categorical', values: [0.02, 0.04, 0.06, 0.08] }
			},
			baseOptions: { solver: 'sgd', maxIter: 2, tol: 0 },
			classLabels: ['a', 'b'],
			scoring: 'accuracy',
			strategy: { kind: 'random-search', nTrials: 4, randomState: 1 },
			maxWorkers: 4,
			...extra
		} as never);
	}

	test('an expanded matrix over budget fails even when the raw data fits', async () => {
		// Above the raw-width per-candidate floor, so a dense run of the same rows passes.
		const memoryBudgetBytes = 1_500_000;
		const dense = expandedSources();
		const denseRun = expandedSearch(dense, { memoryBudgetBytes });
		const denseEvents = collect(denseRun.events);
		await denseRun.result;
		expect((await denseEvents).some((event) => event.type === 'tuning-progress')).toBe(true);
		const sources = expandedSources();
		const run = expandedSearch(sources, {
			preprocessing: { columns: sources.fit.columns },
			memoryBudgetBytes
		});
		const events = collect(run.events);
		const error = await rejection(run.result);
		expect(codeOf(error)).toBe('wasm-out-of-memory');
		expect(String((error as Error).message)).toContain('memoryBudgetBytes');
		expect(sources.fit.reads.count).toBe(1);
		expect(sources.held.reads.count).toBe(1);
		expect((await events).some((event) => event.type === 'tuning-progress')).toBe(false);
	});

	test('concurrent explicit-holdout evaluations each budget their own encoded copy', async () => {
		const peak = async (preprocessing: boolean) => {
			const sources = expandedSources();
			const run = expandedSearch(sources, {
				...(preprocessing ? { preprocessing: { columns: sources.fit.columns } } : {}),
				memoryBudgetBytes: 4_000_000
			});
			const events = collect(run.events);
			await run.result;
			return Math.max(
				...(await events)
					.filter((event) => event.type === 'tuning-progress')
					.map((event) => (event.type === 'tuning-progress' ? event.activeTrials : 0))
			);
		};
		// The dense control keeps no encoded copy and runs at least three at once; each opt-in evaluation also
		// holds a fresh encoded training matrix and holdout, so only two fit the same budget.
		expect(await peak(false)).toBeGreaterThanOrEqual(3);
		expect(await peak(true)).toBe(2);
	});

	test('a failed scan allocation reports wasm-out-of-memory before any candidate', async () => {
		const fitRows = trainRows;
		const holdRows = benignHold.slice(0, 3);
		const width = referenceEncoding(fitRows, holdRows, columns).names.length;
		const original = globalThis.Float64Array;
		const guarded = new Proxy(original, {
			construct(target, args, newTarget) {
				if (args[0] === fitRows.length * width)
					throw new RangeError('Array buffer allocation failed');
				return Reflect.construct(target, args, newTarget);
			}
		});
		const training = rawSource(fitRows, columns, trainTargets);
		const holdout = rawSource(holdRows, columns, holdTargets.slice(0, 3));
		globalThis.Float64Array = guarded;
		let error: unknown;
		let events: Promise<TrainingEvent[]> | undefined;
		try {
			const run = createTuner().search({
				algorithm: 'logistic-regression',
				trainingData: training.make() as TrainingData,
				validationData: holdout.make() as TrainingData,
				preprocessing: { columns: training.columns },
				...search
			} as never);
			events = collect(run.events);
			error = await rejection(run.result);
		} finally {
			globalThis.Float64Array = original;
		}
		expect(codeOf(error)).toBe('wasm-out-of-memory');
		expect((await events!).some((event) => event.type === 'tuning-progress')).toBe(false);
	});
});

describe('transport order, class options and cancellation in opt-in searches', () => {
	test('a reordered transport dictionary cannot change the fitted state', async () => {
		const states: string[] = [];
		for (const categories of [
			['green', 'unused', 'blue', 'red', 'purple'],
			['purple', 'red', 'blue', 'unused', 'green']
		]) {
			const shuffled = [columns[0]!, { ...columns[1]!, categories }];
			const training = rawSource(trainRows, shuffled, trainTargets);
			const holdout = rawSource(hostileHold, shuffled, holdTargets);
			const run = await createTuner().search({
				algorithm: 'logistic-regression',
				trainingData: training.make() as TrainingData,
				validationData: holdout.make() as TrainingData,
				preprocessing: { columns: training.columns, standardize: true },
				...search
			}).result;
			states.push(JSON.stringify(run.preprocessor!.toJSON()));
		}
		expect(states[1]).toBe(states[0]!);
	});

	test('rejects per-fold class-prior mismatches before dispatching any candidate', async () => {
		const three = [{ name: 'x', kind: 'numeric' as const }];
		const rows: TabularRows = Array.from({ length: 15 }, (_, row) => [row]);
		const targets = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2];
		const source = rawSource(rows, three, targets);
		const cases = [
			[
				'priors',
				[1 / 3, 1 / 3, 1 / 3],
				'priors must contain one value for each of the 2 observed classes'
			],
			[
				'classPrior',
				{ a: 0, b: 0, c: 1 },
				'classPrior must contain at least one positive value for the observed classes'
			],
			['priors', { a: 1, c: 1 }, 'priors has no entry for class label "b"']
		] as const;
		for (const [key, value, message] of cases) {
			const run = createTuner().search({
				algorithm: 'gaussian-nb',
				trainingData: source.make() as TrainingData,
				innerFoldAssignments: Uint32Array.from(targets, (code, row) =>
					code === 2 || row % 2 === 0 ? 0 : 1
				),
				innerFoldCount: 2,
				preprocessing: { columns: source.columns },
				classLabels: ['a', 'b', 'c'],
				searchSpace: { [key]: { kind: 'categorical', values: [value] } },
				scoring: 'accuracy',
				strategy: { kind: 'random-search', nTrials: 1 }
			});
			const events = collect(run.events);
			expect(await rejection(run.result)).toMatchObject({
				code: 'invalid-request',
				message: `${message} in the training complement of inner fold 0.`
			});
			expect((await events).some((event) => event.type === 'tuning-progress')).toBe(false);
		}
	});

	test('cancels a running opt-in search, cleans up and lets the next search run', async () => {
		const controller = new AbortController();
		const source = rawSource(trainRows, columns, trainTargets);
		const held = rawSource(benignHold, columns, holdTargets);
		const run = createTuner().search(
			{
				algorithm: 'logistic-regression',
				trainingData: source.make() as TrainingData,
				validationData: held.make() as TrainingData,
				preprocessing: { columns: source.columns },
				searchSpace: { C: { kind: 'categorical', values: [1, 2] } },
				baseOptions: { solver: 'adam', maxIter: 5000, tol: 0 },
				classLabels: ['neg', 'pos'],
				scoring: 'accuracy',
				strategy: { kind: 'random-search', nTrials: 4, randomState: 1 },
				maxWorkers: 2
			},
			{ signal: controller.signal }
		);
		const watching = (async () => {
			for await (const event of run.events)
				if (event.type === 'tuning-progress' && !controller.signal.aborted)
					controller.abort();
		})();
		expect(((await rejection(run.result)) as Error).name).toBe('AbortError');
		await watching;
		const again = rawSource(trainRows, columns, trainTargets);
		const next = rawSource(benignHold, columns, holdTargets);
		const ok = await createTuner().search({
			algorithm: 'logistic-regression',
			trainingData: again.make() as TrainingData,
			validationData: next.make() as TrainingData,
			preprocessing: { columns: again.columns },
			...search
		}).result;
		expect(ok.preprocessor).toBeDefined();
	});
});

describe('Hyperband promotions across inner folds', () => {
	test('rejects unknown categories across inner folds for random search and Hyperband', async () => {
		for (const strategy of [
			{ kind: 'random-search', nTrials: 1, randomState: 2 },
			{ kind: 'hyperband', maxResource: 3, eta: 3, cooldownMs: 0 }
		] as const)
			for (const unknown of ['error', 'ignore'] as const) {
				const source = rawSource(foldRows, foldColumns, foldTargets);
				const run = createTuner().search({
					algorithm: 'logistic-regression',
					trainingData: source.make() as TrainingData,
					innerFoldAssignments: foldAssignments,
					innerFoldCount: 3,
					searchSpace: { solver: { kind: 'categorical', values: ['adam'] } },
					baseOptions: { maxIter: 3, tol: 0 },
					classLabels: ['neg', 'pos'],
					scoring: 'accuracy',
					strategy,
					preprocessing: {
						columns: source.columns,
						categorical: { encoding: { kind: 'one-hot', unknown } }
					}
				} as never);
				if (unknown === 'ignore') expect((await run.result).outputColumns).toBeDefined();
				else {
					const error = await rejection(run.result);
					expect(codeOf(error)).toBe('invalid-request');
					expect((error as Error).message).toContain('c');
					expect((error as Error).message).toContain('fold');
				}
			}
	}, 30000);
	test('resumes each fold with its own transform and finishes with a full-width refit', async () => {
		const { run } = foldSearch({
			algorithm: 'logistic-regression',
			searchSpace: { solver: { kind: 'categorical', values: ['adam'] } },
			baseOptions: { maxIter: 2, tol: 0 },
			classLabels: ['neg', 'pos'],
			scoring: 'accuracy',
			strategy: { kind: 'hyperband', maxResource: 9, eta: 3, cooldownMs: 0 },
			maxWorkers: 2
		});
		const tuned = await run.result;
		expect(tuned.featureNamesOut).toEqual(['["x"]', '["c","a"]', '["c","b"]']);
		expect(tuned.trials.some((trial) => trial.status === 'completed')).toBe(true);
		const matrix = referenceEncoding(foldRows, foldRows, foldColumns).matrix;
		const direct = (
			await createTrainingClient().train({
				algorithm: 'logistic-regression',
				classLabels: ['neg', 'pos'],
				options: { solver: 'adam', maxIter: 9, nIterations: 9, tol: 0 },
				data: dense(matrix, foldTargets)
			}).result
		).model;
		const actual = coefficients(tuned.bestModel as LogisticRegression);
		coefficients(direct).forEach((value, index) =>
			expect(actual[index]!).toBeCloseTo(value, 9)
		);
	});
});
