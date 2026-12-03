import 'fake-indexeddb/auto';
import { TrainingError } from './errors';
import { describe, expect, spyOn, test } from 'bun:test';
import { array, reshape, type NDArrayCore } from 'numpy-ts/core';
import * as numpyCore from 'numpy-ts/core';
import { DecisionTreeClassifier } from '../models/trees/decision-tree-classifier';
import { GaussianNB } from '../models/bayesian/gaussian-nb';
import { LogisticRegression } from '../models/linear';
import { logLoss } from '../metrics/classification';
import { rocAucScore } from '../metrics/ranking';
import { meanAbsoluteError } from '../metrics/regression';
import { createClassificationExtraction, extractClassificationStep } from './model-evaluation';
import { SVC } from '../models/support-vector-machines/support-vector-classifier';
import { SVR } from '../models/support-vector-machines/support-vector-regressor';
import { createTrainingClient } from './training-client';
import { holdoutValidate } from './holdout-validate';
import type { ClassificationBaseline } from './classifier-evaluation';
import { checkStratifiedPartition } from './partition-feasibility';
import { createPartitionPlan, partitionPlanFromAssignments } from './partition-plan';
import { encodePartitionPlan } from './partition-plan-codec';
import { classificationDiagnostics } from '../metrics/diagnostics';
import { diagnoseModel } from './model-diagnostics';
import { ArrayDatasetProvider } from './DatasetProvider';
import {
	crossValidate,
	scoreCrossValidationFold,
	CrossValidationEventStream,
	type CrossValidationAlgorithm,
	type CrossValidationEvent,
	type CrossValidationRequest
} from './cross-validate';
import {
	createFoldAssignments,
	indicesForFold,
	nestedCrossValidate,
	NestedCVEventStream,
	type NestedCVEvent
} from './cross-validation';
import type { TrainingClient, TrainingEvent } from './types';
import { fakeLockManager } from '../../test/training-harness';
import { createTuner } from './TuningClient';
import { TrainingEventStream } from './event-stream';

function classificationMetrics(
	actual: string[],
	predicted: string[],
	probabilities: NDArrayCore,
	classes: readonly string[]
) {
	const diagnostics = classificationDiagnostics(actual, predicted, classes);
	let loss = 0;
	for (let row = 0; row < actual.length; row++) {
		let sum = 0;
		for (let c = 0; c < classes.length; c++)
			sum += Number(probabilities.iget(row * classes.length + c));
		const p =
			Number(probabilities.iget(row * classes.length + classes.indexOf(actual[row]!))) / sum;
		loss -= Math.log(Math.max(1e-15, Math.min(1 - 1e-15, p)));
	}
	return {
		accuracy: diagnostics.accuracy,
		precision: diagnostics.precision,
		recall: diagnostics.recall,
		f1: diagnostics.f1,
		logLoss: loss / actual.length
	};
}
function regressionMetrics(actual: NDArrayCore, predicted: NDArrayCore, n: number) {
	let mean = 0,
		sumAbsolute = 0,
		sumSquared = 0,
		sumLog = 0;
	for (let i = 0; i < n; i++) mean += Number(actual.iget(i)) / n;
	let variance = 0;
	for (let i = 0; i < n; i++) {
		const y = Number(actual.iget(i)),
			p = Number(predicted.iget(i));
		sumAbsolute += Math.abs(y - p);
		sumSquared += (y - p) ** 2;
		sumLog += (Math.log1p(y) - Math.log1p(Math.max(0, p))) ** 2;
		variance += (y - mean) ** 2;
	}
	return {
		r2: variance ? 1 - sumSquared / variance : Number(sumSquared === 0),
		meanAbsoluteError: sumAbsolute / n,
		meanSquaredError: sumSquared / n,
		rootMeanSquaredError: Math.sqrt(sumSquared / n),
		rootMeanSquaredLogarithmicError: Math.sqrt(sumLog / n)
	};
}
function averageNestedMetrics<A extends string>(values: readonly object[]): Record<string, number> {
	void (undefined as A | undefined);
	const result: Record<string, number> = {};
	for (const key of Object.keys(values[0]!))
		result[key] =
			values.reduce((sum, value) => sum + Number((value as Record<string, number>)[key]), 0) /
			values.length;
	return result;
}

const labels = ['z', 'a'];
const features = Float64Array.from([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
const classTargets = Float64Array.from([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]);
const regressionTargets = Float64Array.from(features, (x) => 2 * x + 1);
function provider(targets: Float64Array = classTargets): ArrayDatasetProvider {
	return new ArrayDatasetProvider(12, 1, 1, features, targets);
}
async function collect<T>(events: AsyncIterable<T>): Promise<T[]> {
	const output: T[] = [];
	for await (const event of events) output.push(event);
	return output;
}

async function holdTrainingLock(): Promise<() => void> {
	return new Promise((resolve) => {
		void fakeLockManager
			.view('queue-composition-test')
			.request(
				'web-ml:training',
				{ mode: 'exclusive', signal: new AbortController().signal },
				async () => {
					await new Promise<void>((release) => resolve(release));
				}
			);
	});
}
function waitBounded(promise: Promise<void>): Promise<void> {
	return Promise.race([
		promise,
		new Promise<never>((_, reject) =>
			setTimeout(() => reject(new Error('waiting event timeout')), 5000)
		)
	]);
}
function assertQueueSequence(events: readonly TrainingEvent[]): void {
	const waiting = events.findIndex((e) => e.type === 'queue' && e.state === 'waiting');
	const started = events.findIndex((e) => e.type === 'queue' && e.state === 'started');
	const loading = events.findIndex((e) => e.type === 'phase' && e.phase === 'loading-data');
	expect(waiting).toBeGreaterThanOrEqual(0);
	expect(started).toBeGreaterThan(waiting);
	expect(loading).toBeGreaterThan(started);
	expect(events.filter((e) => e.type === 'queue' && e.state === 'started')).toHaveLength(1);
}

describe('crossValidate', () => {
	describe('reusable partition plans', () => {
		const classifier = { algorithm: 'decision-tree-classifier', scoring: 'accuracy' } as const;
		const seed = { folds: 3, randomState: 7 };
		const plan = createPartitionPlan({
			kind: 'k-fold',
			task: 'classification',
			targets: classTargets,
			...seed
		});
		const providerWithoutLoad = (sampleCount: number) => ({
			sampleCount,
			featureCount: 1,
			targetCount: 1,
			async load() {
				throw new Error('row checks must precede data loading');
			}
		});

		test('matches seeded classification and regression assignments and keys', async () => {
			const preprocessing = {
				columns: [{ name: 'x', kind: 'numeric' }],
				standardize: true
			} as const;
			for (const transform of [undefined, preprocessing]) {
				const result = await crossValidate({
					...classifier,
					...seed,
					data: provider(),
					preprocessing: transform
				}).result;
				const planned = await crossValidate({
					...classifier,
					data: provider(),
					partitions: plan,
					preprocessing: transform
				}).result;
				expect(result.partitionKey).toBe(plan.partitionKey);
				expect(planned.partitionKey).toBe(plan.partitionKey);
				expect(planned.folds.map((fold) => fold.score)).toEqual(
					result.folds.map((fold) => fold.score)
				);
				expect(result.folds.map((fold) => fold.validationIndices)).toEqual(
					Array.from({ length: plan.folds }, (_, fold) =>
						indicesForFold(plan.assignments, fold, true)
					)
				);
			}
			const regressionPlan = createPartitionPlan({
				kind: 'k-fold',
				task: 'regression',
				targets: regressionTargets,
				...seed
			});
			const regression = await crossValidate({
				algorithm: 'k-neighbors-regressor',
				scoring: 'mean-absolute-error',
				data: provider(regressionTargets),
				options: { nNeighbors: 1 },
				...seed
			}).result;
			expect(regression.partitionKey).toBe(regressionPlan.partitionKey);
			expect(regression.folds.map((fold) => fold.validationIndices)).toEqual(
				Array.from({ length: regressionPlan.folds }, (_, fold) =>
					indicesForFold(regressionPlan.assignments, fold, true)
				)
			);
		});

		test('shares folds across estimators and label types and preserves seeded scores', async () => {
			const stringLabels = ['no', 'yes'];
			const request = Object.freeze({
				...classifier,
				data: provider(),
				partitions: plan,
				classLabels: stringLabels
			});
			const planned = await crossValidate(request).result;
			const seeded = await crossValidate({
				...classifier,
				data: provider(),
				...seed,
				classLabels: stringLabels
			}).result;
			const other = await crossValidate({
				...classifier,
				algorithm: 'gaussian-nb',
				data: provider(),
				partitions: plan,
				classLabels: [false, true]
			}).result;
			expect(request).not.toHaveProperty('folds');
			expect(planned.folds).toHaveLength(plan.folds);
			expect(planned.folds.map((fold) => fold.score)).toEqual(
				seeded.folds.map((fold) => fold.score)
			);
			expect(planned.folds.map((fold) => fold.validationIndices)).toEqual(
				other.folds.map((fold) => fold.validationIndices)
			);
			expect([planned.partitionKey, seeded.partitionKey, other.partitionKey]).toEqual([
				plan.partitionKey,
				plan.partitionKey,
				plan.partitionKey
			]);
		});

		test('rejects invalid plans before starting any fold and keeps validation precedence', async () => {
			const request = { ...classifier, data: provider(), partitions: plan };
			const changed = classTargets.slice();
			changed[0] = 1;
			const invalidClass = classTargets.slice();
			invalidClass[0] = 2;
			const holdout = createPartitionPlan({
				kind: 'holdout',
				targets: classTargets,
				testRatio: 0.5
			});
			const tampered = { ...plan, partitionKey: 'wmlpk1:0000000000000000' };
			const cases: readonly [unknown, string][] = [
				[
					{ ...request, partitions: holdout },
					'partitions must be a k-fold partition plan.'
				],
				[{ ...request, randomState: 0 }, 'partitions cannot be combined with randomState.'],
				[{ ...request, folds: 2 }, 'folds does not match the partition plan.'],
				[
					{ ...request, data: providerWithoutLoad(2) },
					'Invalid data dimensions or fold count.'
				],
				[
					{ ...request, data: providerWithoutLoad(13) },
					'The partition plan expects 12 rows, but the data has 13.'
				],
				[
					{ ...request, data: provider(changed) },
					'The partition plan does not match the dataset targets.'
				],
				[
					{ ...request, partitions: tampered, randomState: 0 },
					'Invalid partition plan: partitionKey does not match its contents.'
				],
				[
					{ ...request, data: provider(invalidClass), classLabels: ['no', 'yes'] },
					'Invalid classLabels or target indices.'
				]
			];
			for (const [invalidRequest, message] of cases) {
				const run = crossValidate(invalidRequest as CrossValidationRequest);
				const error = { code: 'invalid-request', message };
				await expect(run.result).rejects.toMatchObject(error);
				expect(await collect(run.events)).toEqual([{ type: 'failed', error }]);
			}
		});

		test('reports a detached partition assignment as an invalid request', async () => {
			const detached = structuredClone(plan);
			const buffer = detached.assignments.buffer;
			structuredClone(buffer, { transfer: [buffer] });
			const error = {
				code: 'invalid-request',
				message: 'Invalid partition plan: assignments must have an attached buffer.'
			};
			expect(() => encodePartitionPlan(detached)).toThrow(expect.objectContaining(error));
			const run = crossValidate({ ...classifier, data: provider(), partitions: detached });
			await expect(run.result).rejects.toMatchObject(error);
			expect(await collect(run.events)).toEqual([{ type: 'failed', error }]);
		});

		test('uses caller folds even when a class is too small to stratify', async () => {
			const rare = Float64Array.of(0, 0, 0, 0, 0, 0, 1, 1);
			const data = new ArrayDatasetProvider(8, 1, 1, features.subarray(0, 8), rare);
			const sparse = partitionPlanFromAssignments({
				kind: 'k-fold',
				targets: rare,
				folds: 3,
				assignments: Uint32Array.of(1, 1, 1, 2, 2, 0, 0, 0)
			});
			if (sparse.kind !== 'k-fold') throw new Error('expected k-fold plan');
			await expect(
				crossValidate({ ...classifier, data, folds: 3 }).result
			).rejects.toMatchObject({
				code: 'invalid-request',
				message: 'Class 1 needs at least 3 rows for stratified folds.'
			});
			const result = await crossValidate({
				...classifier,
				data,
				partitions: sparse,
				classLabels: ['no', 'yes'],
				evaluation: { outputs: true }
			}).result;
			const output = result.evaluation!.outputs!;
			expect(result.folds[0]!.validationIndices).toEqual(Uint32Array.of(5, 6, 7));
			const rows = Array.from(output.partitionIndex.entries())
				.filter(([, fold]) => fold === 0)
				.map(([row]) => row);
			expect(
				rows.map((row) => [
					output.probabilities![row * 2],
					output.probabilities![row * 2 + 1]
				])
			).toEqual([
				[1, 0],
				[1, 0],
				[1, 0]
			]);
		});
	});

	test('checks MultinomialNB prior keys against the inferred or declared axis before a fold', async () => {
		const request = {
			algorithm: 'multinomial-nb' as const,
			data: provider(Float64Array.from({ length: 12 }, (_, row) => row % 2)),
			scoring: 'accuracy' as const,
			folds: 3,
			options: { classPrior: { '0': 1, '1': 1, '7': 1 } }
		};
		const rejected = crossValidate(request);
		await expect(rejected.result).rejects.toMatchObject({
			code: 'invalid-request',
			message: 'classPrior key "7" does not match a class label.'
		});
		expect((await collect(rejected.events)).some((event) => event.type === 'fold-start')).toBe(
			false
		);
		const accepted = await crossValidate({ ...request, classLabels: [0, 1, 7] }).result;
		expect(accepted.folds).toHaveLength(3);
	});

	test('another page is granted between fold requests', async () => {
		let requested = false,
			granted = false,
			secondFoldSawGrant = false;
		let pageRequest: Promise<unknown> | undefined;
		const original = CrossValidationEventStream.prototype.push;
		const observer = spyOn(CrossValidationEventStream.prototype, 'push').mockImplementation(
			function (event) {
				original.call(this, event);
				if (
					!requested &&
					event.type === 'fold-progress' &&
					event.foldIndex === 0 &&
					event.event.type === 'phase' &&
					event.event.phase === 'loading-data'
				) {
					requested = true;
					pageRequest = fakeLockManager
						.view('interleaving-page')
						.request(
							'web-ml:training',
							{ mode: 'exclusive', signal: new AbortController().signal },
							() => {
								granted = true;
							}
						);
				}
				if (event.type === 'fold-start' && event.foldIndex === 1)
					secondFoldSawGrant = granted;
			}
		);
		try {
			const run = crossValidate({
				algorithm: 'decision-tree-classifier',
				data: provider(),
				folds: 2,
				scoring: 'accuracy',
				classLabels: labels
			});
			await run.result;
			await pageRequest;
			expect(requested).toBe(true);
			expect(secondFoldSawGrant).toBe(true);
		} finally {
			observer.mockRestore();
		}
	});
	test('forwards waiting through holdout, nested search and direct tuner to unread consumers', async () => {
		for (const kind of ['holdout', 'nested', 'tuner'] as const) {
			const release = await holdTrainingLock();
			let seen!: () => void;
			const waiting = new Promise<void>((resolve) => {
				seen = resolve;
			});
			let secondSeen!: () => void;
			const secondWaiting = new Promise<void>((resolve) => {
				secondSeen = resolve;
			});
			let releaseSecond = () => {};
			const cvPush = CrossValidationEventStream.prototype.push;
			const nestedPush = NestedCVEventStream.prototype.push;
			const trainingPush = TrainingEventStream.prototype.push;
			const cvObserver = spyOn(
				CrossValidationEventStream.prototype,
				'push'
			).mockImplementation(function (event) {
				cvPush.call(this, event);
				if (
					kind === 'holdout' &&
					event.type === 'fold-progress' &&
					event.event.type === 'queue' &&
					event.event.state === 'waiting'
				)
					seen();
			});
			const nestedObserver = spyOn(NestedCVEventStream.prototype, 'push').mockImplementation(
				function (event) {
					nestedPush.call(this, event);
					if (
						kind === 'nested' &&
						event.type === 'inner-progress' &&
						event.event.type === 'queue' &&
						event.event.state === 'waiting'
					) {
						if (event.foldIndex === 0) seen();
						else if (event.foldIndex === 1) secondSeen();
					}
				}
			);
			const trainingObserver = spyOn(
				TrainingEventStream.prototype,
				'push'
			).mockImplementation(function (event) {
				trainingPush.call(this, event);
				if (kind === 'tuner' && event.type === 'queue' && event.state === 'waiting') seen();
			});
			try {
				if (kind === 'holdout') {
					const run = holdoutValidate({
						algorithm: 'decision-tree-classifier',
						data: provider(),
						testRatio: 0.5,
						classLabels: labels
					});
					await waitBounded(waiting);
					release();
					await run.result;
					assertQueueSequence(
						(await collect(run.events)).flatMap((e) =>
							e.type === 'fold-progress' ? [e.event] : []
						)
					);
				} else if (kind === 'nested') {
					const run = nestedCrossValidate(
						{
							algorithm: 'decision-tree-classifier',
							features,
							targets: classTargets,
							sampleCount: 12,
							featureCount: 1,
							targetCount: 1,
							outerFolds: 2,
							innerFolds: 2,
							classLabels: labels,
							searchSpace: { maxDepth: { kind: 'categorical', values: [2] } },
							scoring: 'accuracy',
							strategy: { kind: 'random-search', nTrials: 1 },
							randomState: 7
						},
						{
							onModel: async (_model, context) => {
								if (context.kind === 'fold' && context.foldIndex === 0)
									releaseSecond = await holdTrainingLock();
							}
						}
					);
					await waitBounded(waiting);
					release();
					await waitBounded(secondWaiting);
					releaseSecond();
					await run.result;
					const events = await collect(run.events);
					for (const fold of [0, 1])
						assertQueueSequence(
							events.flatMap((e) =>
								e.type === 'inner-progress' && e.foldIndex === fold ? [e.event] : []
							)
						);
				} else {
					const data = () => ({
						sampleCount: 12,
						featureCount: 1,
						targetCount: 1,
						batches: (async function* () {
							yield {
								rowCount: 12,
								features: features.slice(),
								targets: classTargets.slice()
							};
						})()
					});
					const run = createTuner().search({
						algorithm: 'decision-tree-classifier',
						trainingData: data(),
						validationData: data(),
						classLabels: labels,
						searchSpace: { maxDepth: { kind: 'categorical', values: [2] } },
						scoring: 'accuracy',
						strategy: { kind: 'random-search', nTrials: 1 }
					});
					await waitBounded(waiting);
					release();
					await run.result;
					assertQueueSequence(await collect(run.events));
				}
			} finally {
				release();
				releaseSecond();
				cvObserver.mockRestore();
				nestedObserver.mockRestore();
				trainingObserver.mockRestore();
			}
		}
	}, 20000);
	test('retains a queued fold and refit for an unread consumer', async () => {
		let releaseLock = () => {};
		const lock = () =>
			new Promise<void>((resolve) => {
				void fakeLockManager
					.view('composition-blocker')
					.request(
						'web-ml:training',
						{ mode: 'exclusive', signal: new AbortController().signal },
						async () => {
							resolve();
							await new Promise<void>((release) => {
								releaseLock = release;
							});
						}
					);
			});
		await lock();
		let foldWaiting!: () => void;
		let refitWaiting!: () => void;
		const foldSeen = new Promise<void>((resolve) => {
			foldWaiting = resolve;
		});
		const refitSeen = new Promise<void>((resolve) => {
			refitWaiting = resolve;
		});
		const original = CrossValidationEventStream.prototype.push;
		const observer = spyOn(CrossValidationEventStream.prototype, 'push').mockImplementation(
			function (event) {
				original.call(this, event);
				if (
					event.type === 'fold-progress' &&
					event.foldIndex === 0 &&
					event.event.type === 'queue' &&
					event.event.state === 'waiting'
				)
					foldWaiting();
				if (
					event.type === 'refit-progress' &&
					event.event.type === 'queue' &&
					event.event.state === 'waiting'
				)
					refitWaiting();
			}
		);
		const bounded = (promise: Promise<void>) =>
			Promise.race([
				promise,
				new Promise<never>((_, reject) =>
					setTimeout(() => reject(new Error('waiting event timeout')), 5000)
				)
			]);
		try {
			const run = crossValidate(
				{
					algorithm: 'decision-tree-classifier',
					data: provider(),
					folds: 2,
					scoring: 'accuracy',
					classLabels: labels,
					refit: true
				},
				{
					onModel: async (_model, context) => {
						if (context.kind === 'fold' && context.foldIndex === 1) await lock();
					}
				}
			);
			await bounded(foldSeen);
			releaseLock();
			await bounded(refitSeen);
			releaseLock();
			await run.result;
			const events = await collect(run.events);
			for (const kind of ['fold-progress', 'refit-progress'] as const) {
				const inner = events
					.filter((e) =>
						kind === 'fold-progress'
							? e.type === kind && e.foldIndex === 0
							: e.type === kind
					)
					.map((e) => ('event' in e ? e.event : undefined));
				const waiting = inner.findIndex(
					(e) => e?.type === 'queue' && e.state === 'waiting'
				);
				const started = inner.findIndex(
					(e) => e?.type === 'queue' && e.state === 'started'
				);
				const loading = inner.findIndex(
					(e) => e?.type === 'phase' && e.phase === 'loading-data'
				);
				expect(waiting).toBeGreaterThanOrEqual(0);
				expect(started).toBeGreaterThan(waiting);
				expect(loading).toBeGreaterThan(started);
				expect(
					inner.filter((e) => e?.type === 'queue' && e.state === 'started')
				).toHaveLength(1);
			}
		} finally {
			releaseLock();
			observer.mockRestore();
		}
	}, 15000);
	test('shares probability extraction between log loss and metrics', async () => {
		const predict = spyOn(DecisionTreeClassifier.prototype, 'predictProba');
		try {
			const result = await crossValidate({
				algorithm: 'decision-tree-classifier',
				data: provider(),
				folds: 3,
				scoring: 'log-loss',
				classLabels: labels,
				includeMetrics: true,
				randomState: 7
			}).result;
			expect(predict).toHaveBeenCalledTimes(3);
			expect(result.meanScore).toBeCloseTo(result.metrics!.logLoss, 12);
		} finally {
			predict.mockRestore();
		}
	});
	test('reuses bounded predictions for balanced accuracy and reports', async () => {
		const count = 8200;
		const data = new ArrayDatasetProvider(
			count,
			1,
			1,
			Float64Array.from({ length: count }, (_, i) => i),
			Float64Array.from({ length: count }, (_, i) => i % 2)
		);
		const client = Object.getPrototypeOf(createTrainingClient()) as TrainingClient;
		const original = client.train;
		const train = spyOn(client, 'train').mockImplementation(function (request, options) {
			return original.call(this, { ...request, data: provider() } as typeof request, options);
		});
		const predict = spyOn(DecisionTreeClassifier.prototype, 'predict');
		try {
			const result = await crossValidate({
				algorithm: 'decision-tree-classifier',
				data,
				folds: 2,
				scoring: 'balanced-accuracy',
				classLabels: labels,
				evaluation: { reports: true }
			}).result;
			expect(predict.mock.calls.map(([x]) => x.shape[0])).toEqual([4096, 4, 4096, 4]);
			for (const fold of result.folds)
				expect(fold.score).toBeCloseTo(
					result.evaluation!.reports!.partitions[fold.foldIndex]!.balancedAccuracy,
					12
				);
		} finally {
			train.mockRestore();
			predict.mockRestore();
		}
	});
	test('aligns new scorers with partition reports and echoes the alias', async () => {
		const xs = Float64Array.from({ length: 27 }, (_, i) => i);
		const ys = Float64Array.from(xs, (_, i) => i % 3);
		const run = (
			scoring: 'balanced-accuracy' | 'recall-macro' | 'f1-macro' | 'matthews-correlation'
		) =>
			crossValidate({
				algorithm: 'decision-tree-classifier',
				data: new ArrayDatasetProvider(27, 1, 1, xs, ys),
				folds: 3,
				classLabels: ['c', 'a', 'b'],
				scoring,
				evaluation: { reports: true },
				randomState: 7
			}).result;
		const alias = await run('balanced-accuracy'),
			canonical = await run('recall-macro');
		expect(alias.scoring).toBe('balanced-accuracy');
		expect(alias.folds.map((fold) => fold.score)).toEqual(
			canonical.folds.map((fold) => fold.score)
		);
		for (const [scoring, field] of [
			['balanced-accuracy', 'balancedAccuracy'],
			['recall-macro', 'balancedAccuracy'],
			['f1-macro', 'macroF1'],
			['matthews-correlation', 'matthewsCorrelation']
		] as const) {
			const result = await run(scoring);
			for (const fold of result.folds) {
				const value = result.evaluation!.reports!.partitions[fold.foldIndex]![field];
				expect(fold.score).toBeCloseTo(
					typeof value === 'number' ? value : value.value!,
					12
				);
			}
		}
	});
	test('aligns GaussianNB probability columns to the scored axis', () => {
		const model = new GaussianNB().fitInternal(
			[[0], [0.3], [3], [3.4], [7], [7.5]],
			['c', 'c', 'a', 'a', 'b', 'b']
		);
		expect(model.classes_).toEqual(['a', 'b', 'c']);
		const rows = [[0.2], [3.1], [7.2]];
		const probabilities = model.predictProba(rows);
		try {
			const values = Float64Array.from({ length: probabilities.size }, (_, i) =>
				Number(probabilities.iget(i))
			);
			const matrix = rows.map((_, row) =>
				Array.from({ length: 3 }, (_, col) => values[row * 3 + col]!)
			);
			const input = {
				model,
				features: { values: new Float64Array([0.2, 3.1, 7.2]), rows: 3, columns: 1 },
				targets: new Float64Array([0, 1, 2]),
				labels: ['c', 'a', 'b', 'd'],
				foldIndex: 0
			} as const;
			expect(scoreCrossValidationFold({ ...input, scoring: 'log-loss' })).toBeCloseTo(
				logLoss(['c', 'a', 'b'], matrix, { labels: [...model.classes_] }),
				12
			);
			expect(scoreCrossValidationFold({ ...input, scoring: 'roc-auc' })).toBeCloseTo(
				rocAucScore(['c', 'a', 'b'], values, { labels: [...model.classes_] }),
				12
			);
		} finally {
			probabilities.dispose();
		}
	});
	test('aligns GaussianNB fold probabilities with reports', async () => {
		const xs = Float64Array.from(
			{ length: 27 },
			(_, i) => (i % 3) * 4 + Math.floor(i / 3) / 10
		);
		const ys = Float64Array.from(xs, (_, i) => i % 3);
		for (const scoring of ['log-loss', 'roc-auc'] as const) {
			const result = await crossValidate({
				algorithm: 'gaussian-nb',
				data: new ArrayDatasetProvider(27, 1, 1, xs, ys),
				folds: 3,
				classLabels: ['c', 'a', 'b', 'd'],
				scoring,
				evaluation: { reports: true },
				randomState: 2
			}).result;
			for (const fold of result.folds) {
				const report = result.evaluation!.reports!.partitions[fold.foldIndex]!;
				expect(fold.score).toBeCloseTo(
					(scoring === 'log-loss' ? report.logLoss : report.rocAuc).value!,
					9
				);
			}
		}
	});
	test('orients SVC ranking margins independently of evaluation positive label', async () => {
		const spy = spyOn(SVC.prototype, 'predictProba');
		const axis = ['neg', 'pos'];
		try {
			for (const scoring of ['roc-auc', 'average-precision'] as const) {
				const run = (evaluation?: { reports: true; positiveLabel?: string }) =>
					crossValidate({
						algorithm: 'support-vector-classifier',
						data: provider(),
						folds: 3,
						classLabels: axis,
						scoring,
						options: { kernel: 'linear' },
						evaluation,
						randomState: 4
					}).result;
				const plain = await run(),
					first = await run({ reports: true, positiveLabel: axis[0] }),
					second = await run({ reports: true });
				expect(first.folds.map((f) => f.score)).toEqual(plain.folds.map((f) => f.score));
				expect(second.folds.map((f) => f.score)).toEqual(plain.folds.map((f) => f.score));
				for (const fold of plain.folds) {
					expect(Number.isFinite(fold.score)).toBe(true);
					expect(fold.score).toBeGreaterThanOrEqual(0);
					expect(fold.score).toBeLessThanOrEqual(1);
				}
				if (scoring === 'roc-auc')
					for (const fold of plain.folds)
						expect(Math.abs(fold.score - 0.5)).toBeGreaterThan(1e-6);
			}
			expect(spy).not.toHaveBeenCalled();
		} finally {
			spy.mockRestore();
		}
	});
	test('keeps reused margin buffers unchanged and maps undefined scores', async () => {
		const trained = await createTrainingClient().train({
			algorithm: 'support-vector-classifier',
			data: provider(),
			classLabels: labels,
			options: { kernel: 'linear' }
		}).result;
		const model = trained.model;
		try {
			const features = { values: new Float64Array([1, 3, 9, 11]), rows: 4, columns: 1 };
			const extraction = createClassificationExtraction(model, features, labels[0]);
			for (let i = 0; i < features.rows;) i = extractClassificationStep(extraction, i);
			const before = extraction.decisionScores!.slice();
			scoreCrossValidationFold({
				model,
				features,
				targets: new Float64Array([0, 0, 1, 1]),
				labels,
				scoring: 'roc-auc',
				foldIndex: 0,
				extraction
			});
			expect(extraction.decisionScores).toEqual(before);
		} finally {
			model.dispose();
		}
		const logistic = new LogisticRegression({ solver: 'adam', maxIter: 20 }).fitInternal(
			[[0], [1], [4], [5]],
			[0, 0, 1, 1]
		);
		try {
			scoreCrossValidationFold({
				model: logistic,
				features: { values: new Float64Array([0, 1]), rows: 2, columns: 1 },
				targets: new Float64Array([0, 0]),
				labels: [0, 1],
				scoring: 'roc-auc',
				foldIndex: 0
			});
			throw new Error('expected failure');
		} catch (error) {
			expect(error).toMatchObject({
				code: 'numerical-failure',
				message: 'Fold 0 scorer roc-auc: undefined-for-validation-classes'
			});
		}
		const original = new TrainingError('wasm-out-of-memory', 'sentinel');
		const stub = {
			predict: () => {
				throw original;
			}
		};
		try {
			scoreCrossValidationFold({
				model: stub as never,
				features: { values: new Float64Array([0]), rows: 1, columns: 1 },
				targets: new Float64Array([0]),
				labels: [0, 1],
				scoring: 'balanced-accuracy',
				foldIndex: 0
			});
			throw new Error('expected failure');
		} catch (error) {
			expect(error).toBe(original);
		}
	});
	test('uses probabilities for binary logistic ranking and resolves the implicit class axis', async () => {
		const result = await crossValidate({
			algorithm: 'logistic-regression',
			data: provider(),
			folds: 3,
			scoring: 'roc-auc',
			options: { solver: 'sgd', maxIter: 20 },
			evaluation: { reports: true },
			randomState: 5
		}).result;
		for (const fold of result.folds)
			expect(fold.score).toBeCloseTo(
				result.evaluation!.reports!.partitions[fold.foldIndex]!.rocAuc.value!,
				9
			);
		const run = (classLabels?: number[]) =>
			crossValidate({
				algorithm: 'decision-tree-classifier',
				data: provider(),
				folds: 3,
				scoring: 'balanced-accuracy',
				classLabels,
				randomState: 5
			}).result;
		expect((await run()).folds.map((fold) => fold.score)).toEqual(
			(await run([0, 1])).folds.map((fold) => fold.score)
		);
	});
	test('supports regression scorers and reports unscorable folds', async () => {
		const scores: number[] = [];
		const result = await crossValidate(
			{
				algorithm: 'linear-regression',
				data: provider(regressionTargets),
				folds: 3,
				scoring: 'mean-absolute-error',
				options: { solver: 'ols' },
				randomState: 3
			},
			{
				onModel: (model, context) => {
					if (context.kind !== 'fold') return;
					const rows = Array.from(context.validationIndices);
					const prediction = model.predict(rows.map((row) => [features[row]!]));
					try {
						scores.push(
							meanAbsoluteError(
								rows.map((row) => regressionTargets[row]!),
								Array.from({ length: prediction.size }, (_, i) =>
									Number(prediction.iget(i))
								)
							)
						);
					} finally {
						prediction.dispose();
					}
				}
			}
		).result;
		for (const fold of result.folds)
			expect(fold.score).toBeCloseTo(scores[fold.foldIndex]!, 12);
		const median = await crossValidate({
			algorithm: 'linear-regression',
			data: provider(regressionTargets),
			folds: 3,
			scoring: 'median-absolute-error',
			options: { solver: 'ols' },
			randomState: 3
		}).result;
		for (const fold of median.folds) expect(fold.score).toBeCloseTo(0, 10);
		const run = crossValidate({
			algorithm: 'linear-regression',
			data: provider(new Float64Array(12)),
			folds: 3,
			scoring: 'mean-absolute-percentage-error',
			options: { solver: 'ols' }
		});
		const events = collect(run.events);
		await expect(run.result).rejects.toMatchObject({
			code: 'numerical-failure',
			message: 'Fold 0 scorer mean-absolute-percentage-error: all-targets-zero'
		});
		const observed = await events;
		expect(observed.at(-1)).toMatchObject({
			type: 'failed',
			error: {
				code: 'numerical-failure',
				message: 'Fold 0 scorer mean-absolute-percentage-error: all-targets-zero'
			}
		});
		expect(
			observed.some((event) => event.type === 'fold-complete' && event.foldIndex === 0)
		).toBe(false);
	});
	test('rejects invalid scorer domains before folds start', async () => {
		const cases = [
			{
				algorithm: 'support-vector-classifier',
				data: provider(),
				folds: 3,
				classLabels: labels,
				scoring: 'log-loss'
			},
			{
				algorithm: 'decision-tree-classifier',
				data: provider(),
				folds: 3,
				classLabels: ['a', 'b', 'c'],
				scoring: 'precision'
			},
			{
				algorithm: 'decision-tree-classifier',
				data: provider(),
				folds: 3,
				scoring: 'validation-inertia'
			},
			{
				algorithm: 'linear-regression',
				data: provider(regressionTargets),
				folds: 3,
				scoring: 'validation-inertia'
			},
			{
				algorithm: 'linear-regression',
				data: provider(Float64Array.from(regressionTargets, (v) => -v)),
				folds: 3,
				scoring: 'mean-squared-log-error'
			}
		];
		for (const request of cases) {
			const run = crossValidate(request as never);
			const events = collect(run.events);
			await expect(run.result).rejects.toMatchObject({ code: 'invalid-request' });
			expect((await events).some((event) => event.type === 'fold-start')).toBe(false);
		}
	});
	test('resolves fractional tree minimum on each 20-row training fold', async () => {
		const xs = Float64Array.from({ length: 30 }, (_, i) => i);
		const ys = Float64Array.from(xs, (x) => (x < 15 ? 0 : 1));
		const roots = async (minSamplesLeaf: number) => {
			const values: unknown[] = [];
			await crossValidate(
				{
					algorithm: 'decision-tree-classifier',
					classLabels: ['a', 'b'],
					data: new ArrayDatasetProvider(30, 1, 1, xs, ys),
					folds: 3,
					randomState: 4,
					scoring: 'accuracy',
					options: { minSamplesLeaf }
				},
				{
					onModel: (model, context) => {
						if (context.kind === 'fold') values.push(model.toJSON().root);
					}
				}
			).result;
			return values;
		};
		expect(await roots(0.2)).toEqual(await roots(4));
	});
	test('fails a tree fold or refit when its own weighted count overflows', async () => {
		const xs = Float64Array.from({ length: 6 }, (_, i) => i);
		const ys = Float64Array.from([0, 0, 0, 0, 1, 1]);
		let emitted = 0;
		const run = crossValidate(
			{
				algorithm: 'decision-tree-classifier',
				classLabels: ['a', 'b'],
				data: new ArrayDatasetProvider(6, 1, 1, xs, ys),
				folds: 2,
				randomState: 4,
				scoring: 'accuracy',
				options: { classWeight: { a: 1e308 } },
				refit: true
			},
			{
				onModel: () => {
					emitted++;
				}
			}
		);
		const error = await run.result.then(
			() => undefined,
			(reason: unknown) => reason
		);
		expect(error).toMatchObject({ code: 'numerical-failure' });
		expect(emitted).toBe(0);
	});
	test('omits unused full-fold tensor and maps its allocation failure when metrics need it', async () => {
		const client = Object.getPrototypeOf(createTrainingClient()) as TrainingClient;
		const originalTrain = client.train;
		const originalArray = numpyCore.array;
		let allocation: ReturnType<typeof spyOn> | undefined;
		let fullCalls = 0;
		let fail = false;
		const train = spyOn(client, 'train').mockImplementation(function (...args) {
			const run = originalTrain.apply(this, args);
			return {
				...run,
				result: run.result.then((fit) => {
					if (!allocation)
						allocation = spyOn(numpyCore, 'array').mockImplementation(((
							...args: Parameters<typeof numpyCore.array>
						) => {
							const stack = new Error().stack ?? '';
							if (
								stack.includes('runCrossValidation') &&
								!stack.includes('extractClassificationStep')
							) {
								fullCalls++;
								if (fail) throw new RangeError('allocation failed');
							}
							return originalArray(...args);
						}) as typeof numpyCore.array);
					return fit;
				})
			} as typeof run;
		});
		const dispose = spyOn(SVC.prototype, 'dispose');
		try {
			const request = {
				algorithm: 'support-vector-classifier',
				data: provider(),
				folds: 2,
				scoring: 'accuracy',
				options: { kernel: 'linear', probability: true },
				evaluation: {}
			} as const;
			const plain = crossValidate(request);
			await Promise.all([plain.result, plain.trainingMetrics]);
			const boundedCalls = fullCalls;
			expect(boundedCalls).toBe(2);
			fail = true;
			const run = crossValidate({ ...request, includeMetrics: true });
			const events = collect(run.events);
			const [a, b] = await Promise.allSettled([run.result, run.trainingMetrics]);
			if (a.status !== 'rejected' || b.status !== 'rejected')
				throw new Error('Expected rejection');
			expect(a.reason).toBe(b.reason);
			expect(a.reason).toMatchObject({ code: 'wasm-out-of-memory' });
			expect(
				(await events).filter((event) =>
					['failed', 'completed', 'cancelled'].includes(event.type)
				)
			).toMatchObject([{ type: 'failed', error: { code: 'wasm-out-of-memory' } }]);
			expect(dispose).toHaveBeenCalledTimes(3);
		} finally {
			allocation?.mockRestore();
			train.mockRestore();
			dispose.mockRestore();
		}
	});
	test('releases bounded prediction views on success and prediction failure', async () => {
		for (const fail of [false, true]) {
			const views: ReturnType<typeof spyOn>[] = [];
			const prediction = spyOn(
				DecisionTreeClassifier.prototype,
				'predict'
			).mockImplementation((x) => {
				views.push(spyOn((x as unknown as { _raw: NDArrayCore })._raw ?? x, 'dispose'));
				if (fail) throw new Error('prediction failed');
				return Array.from({ length: x.shape[0]! }, () => 'z');
			});
			try {
				const run = crossValidate({
					algorithm: 'decision-tree-classifier',
					data: provider(),
					folds: 2,
					scoring: 'accuracy',
					classLabels: labels,
					evaluation: {}
				});
				const [result] = await Promise.allSettled([run.result, run.trainingMetrics]);
				expect(result.status).toBe(fail ? 'rejected' : 'fulfilled');
				expect(views.length).toBeGreaterThan(0);
				for (const view of views) expect(view).toHaveBeenCalledTimes(1);
			} finally {
				prediction.mockRestore();
			}
		}
	});
	test('maps resubstitution truth allocation failure and disposes the fit', async () => {
		const original = SVC.prototype.predictProba;
		const from = Array.from;
		let allocation: ReturnType<typeof spyOn> | undefined;
		let calls = 0;
		const predict = spyOn(SVC.prototype, 'predictProba').mockImplementation(function (...args) {
			const value = original.apply(this, args);
			if (++calls === 1)
				allocation = spyOn(Array, 'from').mockImplementation(((
					input: ArrayLike<unknown>,
					map?: (value: unknown, index: number) => unknown
				) => {
					if (input instanceof Uint32Array && map)
						throw new RangeError('allocation failed');
					return map ? from(input, map) : from(input);
				}) as typeof Array.from);
			return value;
		});
		const dispose = spyOn(SVC.prototype, 'dispose');
		try {
			const run = crossValidate({
				algorithm: 'support-vector-classifier',
				data: provider(),
				folds: 2,
				scoring: 'accuracy',
				options: { kernel: 'linear', probability: true },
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
			predict.mockRestore();
			dispose.mockRestore();
		}
	});
	test('maps bounded prediction and resubstitution remap allocation failures', async () => {
		for (const site of ['batch', 'remap', 'table', 'widths', 'predicted', 'legacy'] as const) {
			const client = Object.getPrototypeOf(createTrainingClient()) as TrainingClient;
			const originalTrain = client.train;
			const OriginalInt32 = globalThis.Int32Array;
			const OriginalFloat64 = globalThis.Float64Array;
			const originalArrayFrom = Array.from;
			const originalMap = Array.prototype.map;
			let arrayFrom: ReturnType<typeof spyOn> | undefined;
			let arrayMap: ReturnType<typeof spyOn> | undefined;
			let arrays = 0;

			let remaps = 0,
				injected = false;
			const train = spyOn(client, 'train').mockImplementation(function (...args) {
				const run = originalTrain.apply(this, args);
				return {
					...run,
					result: run.result.then((fit) => {
						if (site === 'remap' || site === 'widths' || site === 'legacy')
							globalThis.Int32Array = new Proxy(OriginalInt32, {
								construct(target, args, newTarget) {
									if (
										(new Error().stack ?? '').includes('transformCoded') &&
										++remaps ===
											(site === 'legacy' ? 1 : site === 'remap' ? 3 : 4)
									) {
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
								if (
									(new Error().stack ?? '').includes('transformCoded') &&
									++arrays === 2
								) {
									injected = true;
									throw new RangeError('allocation failed');
								}
								return originalMap.apply(this, args);
							});
						else if (site === 'predicted')
							arrayFrom = spyOn(Array, 'from').mockImplementation(((
								...args: Parameters<typeof Array.from>
							) => {
								const stack = new Error().stack ?? '';
								const transform = stack.includes('transformCoded');
								if (
									!transform &&
									stack.includes('runCrossValidation') &&
									++arrays === 2
								) {
									injected = true;
									throw new RangeError('allocation failed');
								}
								return originalArrayFrom.apply(Array, args);
							}) as typeof Array.from);
						else
							globalThis.Float64Array = new Proxy(OriginalFloat64, {
								construct(target, args, newTarget) {
									const stack = new Error().stack ?? '';
									if (
										stack.includes('evaluationAllocation') &&
										stack.includes('runCrossValidation')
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
				const run = crossValidate({
					algorithm: 'support-vector-classifier',
					data: new ArrayDatasetProvider(
						12,
						1,
						1,
						new Float64Array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]),
						classTargets
					),
					folds: 2,
					scoring: 'accuracy',
					options: { kernel: 'linear', probability: true },
					preprocessing: {
						columns: [{ name: 'x', kind: 'categorical', categories: ['a', 'b'] }]
					},
					evaluation: site === 'legacy' ? undefined : { trainingReports: true }
				});
				const events = collect(run.events);
				const [a, b] = await Promise.allSettled([run.result, run.trainingMetrics]);
				expect([site, injected]).toEqual([site, true]);
				expect(a.status).toBe('rejected');
				if (a.status !== 'rejected' || b.status !== 'rejected')
					throw new Error('Expected rejection');
				expect(a.reason).toBe(b.reason);
				if (site === 'legacy') expect(a.reason).toBeInstanceOf(RangeError);
				else expect(a.reason).toMatchObject({ code: 'wasm-out-of-memory' });
				const terminal = (await events).filter((event) =>
					['failed', 'completed', 'cancelled'].includes(event.type)
				);
				expect(terminal).toHaveLength(1);
				expect(terminal[0]).toMatchObject({
					type: 'failed',
					error: { code: site === 'legacy' ? 'numerical-failure' : 'wasm-out-of-memory' }
				});
				expect(dispose).toHaveBeenCalledTimes(1);
			} finally {
				globalThis.Float64Array = OriginalFloat64;
				arrayFrom?.mockRestore();
				arrayMap?.mockRestore();
				globalThis.Int32Array = OriginalInt32;
				train.mockRestore();
				dispose.mockRestore();
			}
		}
	});
	test('maps both baseline gather allocation failures and disposes the fit', async () => {
		for (const failAt of [1, 2]) {
			const original = SVC.prototype.predictProba;
			const from = Uint32Array.from;
			let allocation: ReturnType<typeof spyOn> | undefined;
			let calls = 0;
			const predict = spyOn(SVC.prototype, 'predictProba').mockImplementation(function (
				...args
			) {
				const result = original.apply(this, args);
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
			});
			const dispose = spyOn(SVC.prototype, 'dispose');
			try {
				const run = crossValidate({
					algorithm: 'support-vector-classifier',
					data: new ArrayDatasetProvider(
						8,
						1,
						1,
						new Float64Array([-4, -3, -2, -1, 1, 2, 3, 4]),
						new Float64Array([0, 0, 0, 0, 1, 1, 1, 1])
					),
					folds: 2,
					scoring: 'accuracy',
					options: { kernel: 'linear', probability: true },
					evaluation: { outputs: true, baselines: ['most-frequent'] }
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
				predict.mockRestore();
				dispose.mockRestore();
			}
		}
	});

	test('rejects sparse and oversized baseline strategies before fitting in all partitioned entry points', async () => {
		for (const baselines of [
			new Array<ClassificationBaseline>(1),
			new Array<ClassificationBaseline>(3)
		]) {
			const prototype = Object.getPrototypeOf(createTrainingClient()) as TrainingClient;
			const train = spyOn(prototype, 'train');
			try {
				const runs = [
					crossValidate({
						algorithm: 'decision-tree-classifier',
						data: provider(),
						folds: 3,
						scoring: 'accuracy',
						classLabels: labels,
						evaluation: { baselines }
					}),
					holdoutValidate({
						algorithm: 'decision-tree-classifier',
						data: provider(),
						testRatio: 0.5,
						classLabels: labels,
						evaluation: { baselines }
					}),
					nestedCrossValidate({
						algorithm: 'decision-tree-classifier',
						data: provider(),
						outerFolds: 3,
						innerFolds: 2,
						scoring: 'accuracy',
						classLabels: labels,
						searchSpace: { maxDepth: { kind: 'categorical', values: [1] } },
						strategy: { kind: 'random-search', nTrials: 1 },
						evaluation: { baselines }
					})
				];
				const results = await Promise.allSettled(runs.map((run) => run.result));
				for (const result of results)
					expect(result).toMatchObject({
						status: 'rejected',
						reason: { code: 'invalid-request' }
					});
				expect(train).not.toHaveBeenCalled();
			} finally {
				train.mockRestore();
			}
		}
	});
	test('cancels between bounded held-out prediction batches and disposes the fit', async () => {
		const count = 8200;
		const input = new ArrayDatasetProvider(
			count,
			1,
			1,
			Float64Array.from({ length: count }, (_, i) => i),
			Float64Array.from({ length: count }, (_, i) => i % 2)
		);
		const client = Object.getPrototypeOf(createTrainingClient()) as TrainingClient;
		const original = client.train;
		const train = spyOn(client, 'train').mockImplementation(function (request, options) {
			return original.call(this, { ...request, data: provider() } as typeof request, options);
		});
		const controller = new AbortController();
		let viewDispose: ReturnType<typeof spyOn> | undefined;
		const prediction = spyOn(SVC.prototype, 'predict').mockImplementation((x) => {
			viewDispose = spyOn((x as unknown as { _raw: NDArrayCore })._raw ?? x, 'dispose');
			controller.abort();
			return Array.from({ length: x.shape[0]! }, () => 'z');
		});
		const dispose = spyOn(SVC.prototype, 'dispose');
		try {
			const run = crossValidate(
				{
					algorithm: 'support-vector-classifier',
					data: input,
					folds: 2,
					scoring: 'accuracy',
					classLabels: labels,
					options: { kernel: 'linear' },
					evaluation: { outputs: true }
				},
				{ signal: controller.signal }
			);
			const events = collect(run.events);
			const [a, b] = await Promise.allSettled([run.result, run.trainingMetrics]);
			if (a.status !== 'rejected' || b.status !== 'rejected')
				throw new Error('Expected cancellation');
			expect(a.reason).toBe(b.reason);
			expect(a.reason.name).toBe('AbortError');
			expect(prediction).toHaveBeenCalledTimes(1);
			expect(prediction.mock.calls[0]![0].shape[0]).toBe(4096);
			expect(viewDispose).toHaveBeenCalledTimes(1);
			expect(dispose).toHaveBeenCalledTimes(1);
			expect((await events).at(-1)?.type).toBe('cancelled');
		} finally {
			train.mockRestore();
			prediction.mockRestore();
			dispose.mockRestore();
		}
	});
	test('preserves off-axis prediction failure precedence', async () => {
		const prediction = spyOn(DecisionTreeClassifier.prototype, 'predict').mockImplementation(
			(x) => Array.from({ length: x.shape[0]! }, () => 'outside')
		);
		try {
			for (const extra of [
				{},
				{ includeMetrics: true, evaluation: { outputs: true } }
			] as const) {
				const run = crossValidate({
					algorithm: 'decision-tree-classifier',
					data: provider(),
					folds: 3,
					scoring: 'accuracy',
					classLabels: labels,
					...extra
				});
				const events = collect(run.events);
				await expect(run.result).rejects.toMatchObject({
					code: 'invalid-request',
					message: 'Predicted label absent from classLabels.'
				});
				expect((await events).at(-1)).toMatchObject({
					type: 'failed',
					error: {
						code: 'invalid-request',
						message: 'Predicted label absent from classLabels.'
					}
				});
			}
		} finally {
			prediction.mockRestore();
		}
	});
	test('returns opt-in evaluation with uncalibrated SVC margins', async () => {
		const result = await crossValidate({
			algorithm: 'support-vector-classifier',
			data: provider(),
			folds: 3,
			scoring: 'accuracy',
			classLabels: labels,
			randomState: 7,
			options: { kernel: 'linear' },
			evaluation: {
				outputs: true,
				reports: true,
				trainingReports: true,
				baselines: ['stratified', 'most-frequent'],
				positiveLabel: 'z'
			}
		}).result;
		const evaluation = result.evaluation!;
		expect([...evaluation.outputs!.sourceRowIndex]).toEqual(
			Array.from({ length: 12 }, (_, i) => i)
		);
		expect(evaluation.outputs!.probabilities).toBeNull();
		expect(evaluation.outputs!.rankingScoreSource).toBe('decision-function');
		expect(evaluation.outputs!.positiveScores).toHaveLength(12);
		expect(evaluation.reports!.partitions).toHaveLength(3);
		expect(evaluation.reports!.pooled.confusionMatrix).toEqual(
			result.diagnostics.confusionMatrix
		);
		expect(evaluation.trainingReports).toHaveLength(3);
		expect(evaluation.baselines!.map((b) => b.strategy)).toEqual([
			'stratified',
			'most-frequent'
		]);
	});
	test('retains diagnostics for uncalibrated SVC and negative regression targets when summaries are off', async () => {
		const classifier = {
			algorithm: 'support-vector-classifier',
			data: provider(),
			folds: 3,
			scoring: 'accuracy',
			options: { kernel: 'linear' },
			classLabels: labels,
			randomState: 7
		} as const;
		const classification = await crossValidate(classifier).result;
		expect('metrics' in classification).toBe(false);
		expect(classification.diagnostics.sampleCount).toBe(12);
		const negative = Float64Array.from(features, (value) => value - 7);
		const regression = {
			algorithm: 'linear-regression',
			data: provider(negative),
			folds: 3,
			scoring: 'r2',
			options: { solver: 'ols' },
			randomState: 7
		} as const;
		const fitted = await crossValidate(regression).result;
		expect('metrics' in fitted).toBe(false);
		expect(fitted.diagnostics.sampleCount).toBe(12);
		for (const request of [
			{ ...classifier, includeMetrics: true },
			{ ...regression, includeMetrics: true }
		]) {
			const [result] = await Promise.allSettled([crossValidate(request).result]);
			expect(result).toMatchObject({
				status: 'rejected',
				reason: { code: 'invalid-request' }
			});
		}
	});
	test('preserves unequal-fold diagnostics and summaries when refitting', async () => {
		const x = features.subarray(0, 11),
			y = classTargets.subarray(0, 11);
		const request = {
			algorithm: 'decision-tree-classifier',
			data: new ArrayDatasetProvider(11, 1, 1, x, y),
			folds: 3,
			scoring: 'accuracy',
			classLabels: labels,
			includeMetrics: true,
			randomState: 5
		} as const;
		const plain = await crossValidate(request).result,
			refit = await crossValidate({ ...request, refit: true }).result;
		expect(new Set(plain.folds.map((fold) => fold.validationSampleCount)).size).toBeGreaterThan(
			1
		);
		expect(refit.diagnostics).toEqual(plain.diagnostics);
		expect(refit.metrics).toEqual(plain.metrics);
		expect(refit.folds.map((fold) => fold.score)).toEqual(
			plain.folds.map((fold) => fold.score)
		);
	});
	test('refits all rows with identical fold results and caller-owned predictions', async () => {
		const request = {
			algorithm: 'linear-regression',
			data: provider(regressionTargets),
			folds: 3,
			scoring: 'r2',
			randomState: 7,
			options: { solver: 'ols' }
		} as const;
		const prototype = Object.getPrototypeOf(createTrainingClient()) as TrainingClient,
			train = spyOn(prototype, 'train');
		try {
			const noRefit = crossValidate(request);
			const noEvents = collect(noRefit.events),
				baseline = await noRefit.result;
			expect('refit' in baseline).toBe(false);
			expect((await noEvents).some((event) => event.type.startsWith('refit-'))).toBe(false);
			expect(train).toHaveBeenCalledTimes(3);
			const falseRun = crossValidate({ ...request, refit: false });
			const falseEvents = collect(falseRun.events);
			expect('refit' in (await falseRun.result)).toBe(false);
			expect((await falseEvents).some((event) => event.type.startsWith('refit-'))).toBe(
				false
			);
			expect(train).toHaveBeenCalledTimes(6);
			const run = crossValidate({ ...request, refit: true });
			const events = collect(run.events),
				result = await run.result;
			expect(train).toHaveBeenCalledTimes(10);
			expect(result.refit?.sampleCount).toBe(12);
			expect(result.refit?.durationMs).toBeGreaterThanOrEqual(0);
			expect(result.meanScore).toBeCloseTo(baseline.meanScore, 12);
			expect(result.standardDeviation).toBeCloseTo(baseline.standardDeviation, 12);
			expect(result.diagnostics).toEqual(baseline.diagnostics);
			for (let i = 0; i < 3; i++) {
				const a = result.folds[i]!,
					b = baseline.folds[i]!;
				expect(a.foldIndex).toBe(b.foldIndex);
				expect(a.score).toBeCloseTo(b.score, 12);
				expect(a.validationIndices).toEqual(b.validationIndices);
				expect(a.validationSampleCount).toBe(b.validationSampleCount);
				expect(Number.isFinite(a.durationMs)).toBe(true);
				expect(a.durationMs).toBeGreaterThanOrEqual(0);
			}
			const direct = (
				await createTrainingClient().train({
					algorithm: 'linear-regression',
					data: provider(regressionTargets),
					options: { solver: 'ols' }
				}).result
			).model;
			const a = result.refit!.model.predict([[2], [7]]),
				b = direct.predict([[2], [7]]);
			for (let i = 0; i < 2; i++) expect(Number(a.iget(i))).toBeCloseTo(Number(b.iget(i)), 9);
			a.dispose();
			b.dispose();
			const sequence = (await events).map((event) => event.type),
				start = sequence.indexOf('refit-start'),
				end = sequence.indexOf('refit-complete');
			expect(start).toBeGreaterThan(sequence.lastIndexOf('fold-complete'));
			expect(end).toBeGreaterThan(start);
			expect(sequence.at(-1)).toBe('completed');
		} finally {
			train.mockRestore();
		}
	});
	test('returns an SVC refit for caller use and disposal', async () => {
		const result = await crossValidate({
			algorithm: 'support-vector-classifier',
			data: provider(),
			folds: 3,
			scoring: 'accuracy',
			classLabels: labels,
			refit: true
		}).result;
		expect(result.refit!.model.predict([[1]])).toEqual(['z']);
		expect(() => result.refit!.model.dispose()).not.toThrow();
	});
	test('cancels refit during fit and during native hydration', async () => {
		const run = crossValidate({
			algorithm: 'logistic-regression',
			data: provider(),
			folds: 3,
			scoring: 'accuracy',
			classLabels: labels,
			refit: true,
			options: { maxIter: 100 }
		});
		const observed: CrossValidationEvent[] = [];
		const events = (async () => {
			for await (const event of run.events) {
				observed.push(event);
				if (event.type === 'refit-start') run.cancel();
			}
		})();
		const [result, metrics] = await Promise.allSettled([run.result, run.trainingMetrics]);
		await events;
		if (result.status !== 'rejected' || metrics.status !== 'rejected')
			throw new Error('Expected cancellation');
		expect(result.reason).toBe(metrics.reason);
		expect(result.reason.name).toBe('AbortError');
		expect(observed.filter((event) => event.type === 'cancelled')).toHaveLength(1);
		const controller = new AbortController(),
			original = SVC.fromModelState,
			dispose = spyOn(SVC.prototype, 'dispose');
		let hydrated = 0;
		const hydrate = spyOn(SVC, 'fromModelState').mockImplementation((state) => {
			const model = original.call(SVC, state);
			if (++hydrated === 4) controller.abort();
			return model;
		});
		try {
			const native = crossValidate(
				{
					algorithm: 'support-vector-classifier',
					data: provider(),
					folds: 3,
					scoring: 'accuracy',
					classLabels: labels,
					refit: true
				},
				{ signal: controller.signal }
			);
			const nativeEvents = collect(native.events),
				[outcome, timing] = await Promise.allSettled([
					native.result,
					native.trainingMetrics
				]);
			if (outcome.status !== 'rejected' || timing.status !== 'rejected')
				throw new Error('Expected cancellation');
			expect(outcome.reason).toBe(timing.reason);
			expect(outcome.reason.name).toBe('AbortError');
			expect((await nativeEvents).filter((event) => event.type === 'cancelled')).toHaveLength(
				1
			);
			await new Promise<void>((resolve) => setTimeout(resolve, 0));
			expect(dispose).toHaveBeenCalledTimes(4);
		} finally {
			hydrate.mockRestore();
			dispose.mockRestore();
		}
	});
	test('coalesces refit progress without crossing lifecycle boundaries', async () => {
		const stream = new CrossValidationEventStream(),
			event: TrainingEvent = {
				type: 'progress',
				phase: 'training',
				fraction: 0.1,
				completed: 1,
				total: 10
			};
		stream.push({ type: 'refit-start', sampleCount: 1 });
		stream.push({ type: 'refit-progress', event });
		stream.push({ type: 'refit-progress', event });
		stream.push({ type: 'refit-complete', durationMs: 1 });
		stream.push({ type: 'refit-progress', event });
		stream.close();
		expect((await collect(stream)).map((value) => value.type)).toEqual([
			'refit-start',
			'refit-progress',
			'refit-complete',
			'refit-progress'
		]);
	});
	test('reports refit hydration failures through both promises and one failed event', async () => {
		const original = SVC.fromModelState;
		let hydrated = 0;
		const hydrate = spyOn(SVC, 'fromModelState').mockImplementation((state) => {
			if (++hydrated === 4) throw new Error('refit hydration failed');
			return original.call(SVC, state);
		});
		try {
			const run = crossValidate({
				algorithm: 'support-vector-classifier',
				data: provider(),
				folds: 3,
				scoring: 'accuracy',
				classLabels: labels,
				refit: true
			});
			const events = collect(run.events),
				[result, metrics] = await Promise.allSettled([run.result, run.trainingMetrics]);
			if (result.status !== 'rejected' || metrics.status !== 'rejected')
				throw new Error('Expected refit failure');
			expect(result.reason).toBe(metrics.reason);
			expect(result.reason.message).toContain('refit hydration failed');
			const sequence = await events;
			expect(sequence.filter((event) => event.type === 'failed')).toHaveLength(1);
			expect(sequence.at(-1)?.type).toBe('failed');
		} finally {
			hydrate.mockRestore();
		}
	});
	test('disposes refit if cancelled on completion before settlement', async () => {
		const dispose = spyOn(SVC.prototype, 'dispose');
		try {
			const run = crossValidate({
				algorithm: 'support-vector-classifier',
				data: provider(),
				folds: 3,
				scoring: 'accuracy',
				classLabels: labels,
				refit: true
			});
			const consume = (async () => {
				for await (const event of run.events)
					if (event.type === 'refit-complete') run.cancel();
			})();
			const [result, metrics] = await Promise.allSettled([run.result, run.trainingMetrics]);
			await consume;
			if (result.status !== 'rejected' || metrics.status !== 'rejected')
				throw new Error('Expected cancellation');
			expect(result.reason).toBe(metrics.reason);
			expect(result.reason.name).toBe('AbortError');
			expect(dispose).toHaveBeenCalledTimes(4);
		} finally {
			dispose.mockRestore();
		}
	});
	test('runs all supported classifier and regressor families with fixed options', async () => {
		const classifiers = [
			'logistic-regression',
			'mlp-classifier',
			'decision-tree-classifier',
			'k-neighbors-classifier',
			'gaussian-nb',
			'multinomial-nb',
			'bernoulli-nb',
			'support-vector-classifier'
		] as const;
		const regressors = [
			'linear-regression',
			'polynomial-regression',
			'mlp-regressor',
			'decision-tree-regressor',
			'k-neighbors-regressor',
			'support-vector-regressor'
		] as const;
		for (const algorithm of [...classifiers, ...regressors]) {
			const classifier = (classifiers as readonly string[]).includes(algorithm);
			const options =
				algorithm === 'mlp-classifier' || algorithm === 'mlp-regressor'
					? { hiddenLayerSizes: [2], maxIter: 2, randomState: 9 }
					: algorithm === 'k-neighbors-classifier' ||
						  algorithm === 'k-neighbors-regressor'
						? { nNeighbors: 2 }
						: {};
			const result = await crossValidate({
				algorithm,
				data: provider(classifier ? classTargets : regressionTargets),
				folds: 3,
				options,
				scoring: classifier ? 'accuracy' : 'mean-squared-error',
				...(classifier ? { classLabels: labels } : {}),
				randomState: 7
			} as CrossValidationRequest<CrossValidationAlgorithm>).result;
			expect(result.folds).toHaveLength(3);
			expect(result.meanScore).toBeCloseTo(
				result.folds.reduce((sum, fold) => sum + fold.score, 0) / 3,
				12
			);
			expect(result.standardDeviation).toBeCloseTo(
				Math.sqrt(
					result.folds.reduce(
						(sum, fold) => sum + (fold.score - result.meanScore) ** 2,
						0
					) / 3
				),
				12
			);
			expect(result.diagnostics.task).toBe(classifier ? 'classification' : 'regression');
		}
	});
	test('preserves partition identity, pooling, and events', async () => {
		const run = crossValidate({
			algorithm: 'decision-tree-classifier',
			data: provider(),
			folds: 3,
			scoring: 'accuracy',
			classLabels: labels,
			randomState: 7
		});
		const events = collect(run.events),
			result = await run.result,
			observed = await events;
		const assignments = createFoldAssignments(12, 3, 7, Array.from(classTargets));
		expect(
			result.folds.flatMap((fold) => [...fold.validationIndices]).sort((a, b) => a - b)
		).toEqual(Array.from({ length: 12 }, (_, i) => i));
		for (const fold of result.folds)
			expect(fold.validationIndices).toEqual(
				indicesForFold(assignments, fold.foldIndex, true)
			);
		expect([...result.diagnostics.support]).toEqual([6, 6]);
		expect(result.diagnostics.confusionMatrix.reduce((a, b) => a + b, 0)).toBe(12);
		expect(result.diagnostics.accuracy).toBeCloseTo(
			result.folds.reduce((sum, fold) => sum + fold.score * fold.validationSampleCount, 0) /
				12,
			12
		);
		expect(result.metrics).toBeUndefined();
		expect(
			observed.filter((event) => event.type === 'fold-start').map((event) => event.foldIndex)
		).toEqual([0, 1, 2]);
		const completed: Extract<CrossValidationEvent, { type: 'completed' }> = {
			type: 'completed'
		};
		expect(observed.at(-1)).toEqual(completed);
		expect(
			observed.filter(
				(event) =>
					event.type === 'completed' ||
					event.type === 'cancelled' ||
					event.type === 'failed'
			)
		).toHaveLength(1);
		for (let i = 0; i < 3; i++) {
			const start = observed.findIndex(
				(event) => event.type === 'fold-start' && event.foldIndex === i
			);
			const end = observed.findIndex(
				(event) => event.type === 'fold-complete' && event.foldIndex === i
			);
			expect(end).toBeGreaterThan(start);
			expect(
				observed
					.slice(start + 1, end)
					.some((event) => event.type === 'fold-progress' && event.foldIndex === i)
			).toBe(true);
		}
		const completions = observed.filter((event) => event.type === 'fold-complete');
		for (const [i, event] of completions.entries())
			if (event.type === 'fold-complete')
				expect(event.meanScore).toBeCloseTo(
					result.folds.slice(0, i + 1).reduce((sum, fold) => sum + fold.score, 0) /
						(i + 1),
					12
				);
	});
	test('matches nested CV scores on single-point searches', async () => {
		const fixed = await crossValidate({
			algorithm: 'linear-regression',
			data: provider(regressionTargets),
			folds: 3,
			scoring: 'r2',
			randomState: 7,
			options: { solver: 'ols' }
		}).result;
		const nested = await nestedCrossValidate({
			algorithm: 'linear-regression',
			data: provider(regressionTargets),
			outerFolds: 3,
			innerFolds: 2,
			scoring: 'r2',
			randomState: 7,
			baseOptions: { solver: 'ols' },
			searchSpace: { solver: { kind: 'categorical', values: ['ols'] } },
			strategy: { kind: 'random-search', nTrials: 1, randomState: 3 }
		}).result;
		for (let i = 0; i < 3; i++)
			expect(fixed.folds[i]!.score).toBeCloseTo(nested.folds[i]!.score, 12);
		expect(fixed.meanScore).toBeCloseTo(nested.meanScore, 12);
		expect(fixed.standardDeviation).toBeCloseTo(nested.standardDeviation, 12);
		const fixedClassifier = await crossValidate({
			algorithm: 'decision-tree-classifier',
			data: provider(),
			folds: 3,
			scoring: 'accuracy',
			classLabels: labels,
			randomState: 7,
			options: { maxDepth: 2 }
		}).result;
		const nestedClassifier = await nestedCrossValidate({
			algorithm: 'decision-tree-classifier',
			data: provider(),
			outerFolds: 3,
			innerFolds: 2,
			scoring: 'accuracy',
			classLabels: labels,
			randomState: 7,
			baseOptions: { maxDepth: 2 },
			searchSpace: { maxDepth: { kind: 'categorical', values: [2] } },
			strategy: { kind: 'random-search', nTrials: 1, randomState: 3 }
		}).result;
		for (let i = 0; i < 3; i++)
			expect(fixedClassifier.folds[i]!.score).toBeCloseTo(
				nestedClassifier.folds[i]!.score,
				12
			);
		expect(fixedClassifier.meanScore).toBeCloseTo(nestedClassifier.meanScore, 12);
		expect(fixedClassifier.standardDeviation).toBeCloseTo(
			nestedClassifier.standardDeviation,
			12
		);
	});
	test('disposes every native fold model', async () => {
		const svcDispose = spyOn(SVC.prototype, 'dispose'),
			svrDispose = spyOn(SVR.prototype, 'dispose');
		try {
			await crossValidate({
				algorithm: 'support-vector-classifier',
				data: provider(),
				folds: 3,
				scoring: 'accuracy',
				classLabels: labels
			}).result;
			await crossValidate({
				algorithm: 'support-vector-regressor',
				data: provider(regressionTargets),
				folds: 3,
				scoring: 'r2'
			}).result;
			expect(svcDispose).toHaveBeenCalledTimes(3);
			expect(svrDispose).toHaveBeenCalledTimes(3);
		} finally {
			svcDispose.mockRestore();
			svrDispose.mockRestore();
		}
	});
	test('stratifies a rare class and pools reversed labels in source order', async () => {
		const rare = Float64Array.from([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1]);
		const result = await crossValidate({
			algorithm: 'k-neighbors-classifier',
			data: provider(rare),
			folds: 3,
			scoring: 'accuracy',
			classLabels: labels,
			options: { nNeighbors: 1 },
			randomState: 7
		}).result;
		for (const fold of result.folds)
			expect([...fold.validationIndices].filter((row) => rare[row] === 1)).toHaveLength(1);
		expect([...result.diagnostics.confusionMatrix]).toEqual([9, 0, 1, 2]);
	});
	test('run.cancel aborts an active fold and rejects both promises with one error', async () => {
		const run = crossValidate({
			algorithm: 'logistic-regression',
			data: provider(),
			folds: 3,
			scoring: 'accuracy',
			classLabels: labels,
			options: { maxIter: 5000 }
		});
		const events: CrossValidationEvent[] = [];
		const observed = (async () => {
			for await (const event of run.events) {
				events.push(event);
				if (event.type === 'fold-start') run.cancel();
			}
		})();
		const [result, metrics] = await Promise.allSettled([run.result, run.trainingMetrics]);
		await observed;
		if (result.status !== 'rejected' || metrics.status !== 'rejected')
			throw new Error('Expected cancellation');
		expect(result.reason).toBe(metrics.reason);
		expect(result.reason.name).toBe('AbortError');
		const cancelled: Extract<CrossValidationEvent, { type: 'cancelled' }> = {
			type: 'cancelled'
		};
		expect(events.at(-1)).toEqual(cancelled);
		expect(events.filter((event) => event.type === 'cancelled')).toHaveLength(1);
	});
	test('cancels during native model hydration and disposes the late model', async () => {
		const controller = new AbortController();
		const original = SVC.fromModelState,
			dispose = spyOn(SVC.prototype, 'dispose');
		const hydrate = spyOn(SVC, 'fromModelState').mockImplementation((state) => {
			const model = original.call(SVC, state);
			controller.abort();
			return model;
		});
		try {
			const run = crossValidate(
				{
					algorithm: 'support-vector-classifier',
					data: provider(),
					folds: 3,
					scoring: 'accuracy',
					classLabels: labels
				},
				{ signal: controller.signal }
			);
			const events = collect(run.events),
				[result, metrics] = await Promise.allSettled([run.result, run.trainingMetrics]);
			if (result.status !== 'rejected' || metrics.status !== 'rejected')
				throw new Error('Expected cancellation');
			expect(result.reason).toBe(metrics.reason);
			expect(result.reason.name).toBe('AbortError');
			expect((await events).at(-1)?.type).toBe('cancelled');
			await new Promise<void>((resolve) => setTimeout(resolve, 0));
			expect(dispose).toHaveBeenCalledTimes(1);
		} finally {
			hydrate.mockRestore();
			dispose.mockRestore();
		}
	});
	test('returns averaged optional metrics and source-ordered regression residuals', async () => {
		const result = await crossValidate({
			algorithm: 'linear-regression',
			data: provider(regressionTargets),
			folds: 3,
			scoring: 'r2',
			options: { solver: 'ols' },
			includeMetrics: true,
			randomState: 7
		}).result;
		expect(result.metrics?.r2).toBeCloseTo(1, 9);
		expect(result.diagnostics.residuals).toHaveLength(12);
		for (const residual of result.diagnostics.residuals) expect(residual).toBeCloseTo(0, 9);
		const classifier = await crossValidate({
			algorithm: 'decision-tree-classifier',
			data: provider(),
			folds: 3,
			scoring: 'accuracy',
			classLabels: labels,
			includeMetrics: true
		}).result;
		expect(classifier.metrics?.accuracy).toBeCloseTo(classifier.meanScore, 12);
	});
	test('uses consistent R² scores on fractional constant holdouts', async () => {
		const data = new ArrayDatasetProvider(
			6,
			1,
			1,
			Float64Array.of(0, 1, 2, 3, 4, 5),
			Float64Array.of(0.1, 1, 0.1, 0.1, 1, 1)
		);
		const request = {
			algorithm: 'k-neighbors-regressor',
			data,
			folds: 2,
			scoring: 'r2',
			options: { nNeighbors: 1 },
			randomState: 0
		} as const;
		const basic = await crossValidate(request).result;
		const detailed = await crossValidate({ ...request, includeMetrics: true }).result;
		expect(basic.folds.map((fold) => fold.score)).toEqual([0, 0]);
		expect(basic.meanScore).toBe(0);
		expect(detailed.folds.map((fold) => fold.score)).toEqual([0, 0]);
		expect(detailed.meanScore).toBe(0);
		expect(detailed.metrics?.r2).toBe(0);
	});
	test('averages the same per-fold classification metrics as held-out diagnostics', async () => {
		const result = await crossValidate({
			algorithm: 'decision-tree-classifier',
			data: provider(),
			folds: 3,
			scoring: 'accuracy',
			classLabels: labels,
			includeMetrics: true,
			randomState: 7
		}).result;
		const foldMetrics = [];
		for (const fold of result.folds) {
			const held = new Set(fold.validationIndices);
			const trainingRows = Array.from({ length: 12 }, (_, i) => i).filter(
				(row) => !held.has(row)
			);
			const training = new ArrayDatasetProvider(
				trainingRows.length,
				1,
				1,
				Float64Array.from(trainingRows, (row) => features[row]!),
				Float64Array.from(trainingRows, (row) => classTargets[row]!)
			);
			const model = (
				await createTrainingClient().train({
					algorithm: 'decision-tree-classifier',
					data: training,
					classLabels: labels
				}).result
			).model;
			const rows = [...fold.validationIndices],
				input = rows.map((row) => [features[row]!]),
				truth = rows.map((row) => labels[classTargets[row]!]!);
			const predicted = model.predict(input),
				probabilities = model.predictProba(input);
			const metric = classificationMetrics(truth, predicted, probabilities, model.classes_);
			const heldOut = new ArrayDatasetProvider(
				rows.length,
				1,
				1,
				Float64Array.from(rows, (row) => features[row]!),
				Float64Array.from(rows, (row) => classTargets[row]!)
			);
			const diagnostics = await diagnoseModel(model, heldOut, { classLabels: labels });
			expect(diagnostics.accuracy).toBeCloseTo(metric.accuracy, 6);
			expect(diagnostics.precision).toBeCloseTo(metric.precision, 6);
			expect(diagnostics.recall).toBeCloseTo(metric.recall, 6);
			expect(diagnostics.f1).toBeCloseTo(metric.f1, 6);
			foldMetrics.push(metric);
			probabilities.dispose();
		}
		expect(result.metrics).toEqual(
			averageNestedMetrics<'decision-tree-classifier'>(foldMetrics)
		);
	});
	test('pools nonzero regression residuals at their source row indices', async () => {
		const targets = Float64Array.from(features, (x) => x * x);
		const result = await crossValidate({
			algorithm: 'linear-regression',
			data: provider(targets),
			folds: 3,
			scoring: 'mean-squared-error',
			options: { solver: 'ols' },
			randomState: 7,
			includeMetrics: true
		}).result;
		const metrics = [];
		for (const fold of result.folds) {
			const held = new Set(fold.validationIndices);
			const trainingRows = Array.from({ length: 12 }, (_, i) => i).filter(
				(row) => !held.has(row)
			);
			const training = new ArrayDatasetProvider(
				trainingRows.length,
				1,
				1,
				Float64Array.from(trainingRows, (row) => features[row]!),
				Float64Array.from(trainingRows, (row) => targets[row]!)
			);
			const model = (
				await createTrainingClient().train({
					algorithm: 'linear-regression',
					data: training,
					options: { solver: 'ols' }
				}).result
			).model;
			const prediction = model.predict(
				[...fold.validationIndices].map((row) => [features[row]!])
			);
			const actualSource = array(
				Float64Array.from(fold.validationIndices, (row) => targets[row]!)
			) as NDArrayCore;
			const actual = reshape(actualSource, [fold.validationIndices.length, 1]) as NDArrayCore;
			metrics.push(regressionMetrics(actual, prediction, fold.validationIndices.length));
			for (const [i, row] of [...fold.validationIndices].entries())
				expect(result.diagnostics.residuals[row]).toBeCloseTo(
					targets[row]! - Number(prediction.iget(i)),
					9
				);
			prediction.dispose();
			actualSource.dispose();
		}
		expect(result.metrics).toEqual(averageNestedMetrics<'linear-regression'>(metrics));
	});
	test('rejects invalid requests before fitting and cancellation settles both promises', async () => {
		const base = {
			algorithm: 'decision-tree-classifier',
			data: provider(),
			folds: 3,
			scoring: 'accuracy',
			classLabels: labels
		} as const;
		const invalid: unknown[] = [
			{ ...base, folds: 1 },
			{ ...base, folds: 2.5 },
			{ ...base, includeMetrics: 1 },
			{ ...base, refit: 'yes' },
			{ ...base, maxWorkers: 2 },
			{ ...base, memoryBudgetBytes: 100 },
			{ ...base, algorithm: 'pca-pipeline' },
			{ ...base, data: new ArrayDatasetProvider(12, 1, 0, features) },
			{ ...base, algorithm: 'support-vector-classifier', includeMetrics: true },
			{ ...base, algorithm: 'logistic-regression', options: { multiLabel: true } },
			{ ...base, scoring: 'f1', classLabels: ['z', 'a', 'b'] },
			{ ...base, data: provider(Float64Array.from([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1])) },
			{
				algorithm: 'linear-regression',
				data: provider(Float64Array.from(regressionTargets, (x) => -x)),
				folds: 3,
				scoring: 'r2',
				includeMetrics: true
			}
		];
		const prototype = Object.getPrototypeOf(createTrainingClient()) as TrainingClient;
		const train = spyOn(prototype, 'train');
		try {
			for (const request of invalid)
				await expect(crossValidate(request as typeof base).result).rejects.toMatchObject({
					code: 'invalid-request'
				});
			expect(train).not.toHaveBeenCalled();
		} finally {
			train.mockRestore();
		}
		const controller = new AbortController();
		controller.abort();
		const run = crossValidate(base, { signal: controller.signal });
		const events = collect(run.events);
		const [result, metrics] = await Promise.allSettled([run.result, run.trainingMetrics]);
		if (result.status !== 'rejected' || metrics.status !== 'rejected')
			throw new Error('Expected cancellation');
		expect(result.reason).toBe(metrics.reason);
		expect(result.reason.name).toBe('AbortError');
		expect((await events).at(-1)?.type).toBe('cancelled');
	});
	test('coalesces only trailing same-fold progress and preserves nested behavior', async () => {
		const event: TrainingEvent = {
			type: 'progress',
			phase: 'training',
			fraction: 0.1,
			completed: 1,
			total: 10
		};
		const stream = new CrossValidationEventStream();
		stream.push({ type: 'fold-progress', foldIndex: 0, event });
		stream.push({ type: 'fold-complete', foldIndex: 0, score: 1, meanScore: 1 });
		stream.push({ type: 'fold-progress', foldIndex: 1, event });
		stream.push({ type: 'fold-progress', foldIndex: 1, event });
		stream.close();
		expect((await collect<CrossValidationEvent>(stream)).map((value) => value.type)).toEqual([
			'fold-progress',
			'fold-complete',
			'fold-progress'
		]);
		const nested = new NestedCVEventStream();
		const progress: Extract<NestedCVEvent, { type: 'inner-progress' }> = {
			type: 'inner-progress',
			foldIndex: 0,
			event
		};
		nested.push(progress);
		nested.push({ type: 'outer-fold-start', foldIndex: 1, foldCount: 2 });
		nested.push({ ...progress, foldIndex: 1 });
		nested.close();
		const values = await collect(nested);
		expect(values).toHaveLength(2);
		expect(values[1]).toMatchObject({ type: 'inner-progress', foldIndex: 1 });
	});
	test('retains unread lifecycle events and each nested fold waiting snapshot', async () => {
		const nested = new NestedCVEventStream();
		const waiting = (foldIndex: number, runsAhead: number) =>
			nested.push({
				type: 'inner-progress',
				foldIndex,
				event: { type: 'queue', state: 'waiting', runsAhead }
			});
		waiting(0, 3);
		nested.push({
			type: 'inner-progress',
			foldIndex: 0,
			event: { type: 'queue', state: 'started', waitedMs: 5 }
		});
		nested.push({
			type: 'inner-progress',
			foldIndex: 0,
			event: { type: 'phase', phase: 'loading-data' }
		});
		waiting(1, 2);
		waiting(0, 1);
		nested.push({
			type: 'inner-progress',
			foldIndex: 1,
			event: { type: 'queue', state: 'started', waitedMs: 7 }
		});
		nested.push({
			type: 'inner-progress',
			foldIndex: 1,
			event: { type: 'phase', phase: 'loading-data' }
		});
		waiting(1, 0);
		nested.push({ type: 'inner-progress', foldIndex: 1, event: { type: 'cancelled' } });
		nested.close();
		const events = await collect(nested);
		expect(events).toHaveLength(7);
		expect(
			events.filter(
				(e) =>
					e.type === 'inner-progress' &&
					e.event.type === 'queue' &&
					e.event.state === 'waiting'
			)
		).toEqual([
			{
				type: 'inner-progress',
				foldIndex: 0,
				event: { type: 'queue', state: 'waiting', runsAhead: 1 }
			},
			{
				type: 'inner-progress',
				foldIndex: 1,
				event: { type: 'queue', state: 'waiting', runsAhead: 0 }
			}
		]);
		expect(events[0]).toMatchObject({
			foldIndex: 0,
			event: { type: 'queue', state: 'started' }
		});
		expect(events.at(-1)).toMatchObject({ event: { type: 'cancelled' } });
	});
	test('coalesces tuning progress by type and preserves wrapped terminal events', async () => {
		const stream = new NestedCVEventStream();
		const progress = {
			type: 'tuning-progress',
			trialsCompleted: 0,
			totalTrials: 2,
			activeTrials: 1,
			rung: 0
		} as const;
		stream.push({ type: 'inner-progress', foldIndex: 0, event: progress });
		stream.push({ type: 'inner-progress', foldIndex: 0, event: { type: 'cancelled' } });
		stream.push({
			type: 'inner-progress',
			foldIndex: 1,
			event: { ...progress, trialsCompleted: 1 }
		});
		stream.push({ type: 'inner-progress', foldIndex: 1, event: { type: 'completed' } });
		stream.close();
		expect(await collect(stream)).toEqual([
			{ type: 'inner-progress', foldIndex: 0, event: { type: 'cancelled' } },
			{ type: 'inner-progress', foldIndex: 1, event: { ...progress, trialsCompleted: 1 } },
			{ type: 'inner-progress', foldIndex: 1, event: { type: 'completed' } }
		]);
	});
});

describe('crossValidate partition capacity messages', () => {
	const threeLabels = ['a', 'b', 'c'];
	const threeTargets = Float64Array.from([0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2]);
	const base = {
		algorithm: 'decision-tree-classifier',
		data: provider(threeTargets),
		folds: 3,
		scoring: 'accuracy',
		classLabels: threeLabels
	} as const;

	test('keeps the first message when several rules fail', async () => {
		expect(checkStratifiedPartition([5, 4, 3], { kind: 'k-fold', folds: 4 }).feasible).toBe(
			false
		);
		await expect(
			crossValidate({ ...base, folds: 4, scoring: 'f1' }).result
		).rejects.toMatchObject({
			code: 'invalid-request',
			message: 'F1 scoring requires two classes.'
		});
		await expect(crossValidate({ ...base, folds: 4 }).result).rejects.toMatchObject({
			code: 'invalid-request',
			message: 'Class 2 needs at least 4 rows for stratified folds.'
		});
		for (const folds of [0, NaN, 13])
			await expect(crossValidate({ ...base, folds }).result).rejects.toMatchObject({
				code: 'invalid-request',
				message: 'Invalid data dimensions or fold count.'
			});
	});

	// Outside the equivalence guarantee: the check reports feasible, the entry point still rejects.
	test('rejects featureCount 0 and targetCount 2 with the dimensions message', async () => {
		expect(checkStratifiedPartition([5, 4, 3], { kind: 'k-fold', folds: 3 }).feasible).toBe(
			true
		);
		const emptyFeatures = new ArrayDatasetProvider(12, 0, 1, new Float64Array(0), threeTargets);
		const twoTargets = new ArrayDatasetProvider(
			12,
			1,
			2,
			features,
			Float64Array.from({ length: 24 }, (_, i) => threeTargets[i >> 1]!)
		);
		for (const data of [emptyFeatures, twoTargets])
			await expect(crossValidate({ ...base, data }).result).rejects.toMatchObject({
				code: 'invalid-request',
				message: 'Invalid data dimensions or fold count.'
			});
	});
});

describe('crossValidate onModel hook', () => {
	const wait = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));
	const base = {
		algorithm: 'decision-tree-classifier' as const,
		folds: 3,
		scoring: 'accuracy' as const,
		classLabels: labels,
		randomState: 4
	};
	const unhandled = () => {
		const reasons: unknown[] = [];
		const listener = (reason: unknown) => reasons.push(reason);
		process.on('unhandledRejection', listener);
		return { reasons, stop: () => process.off('unhandledRejection', listener) };
	};

	test('calls the hook once per fold and once for the refit, in order, with exact indices', async () => {
		for (const refit of [false, true]) {
			const calls: string[] = [];
			const folds: Array<{
				foldIndex: number;
				training: number[];
				validation: number[];
				accuracy: number;
				hasPreprocessing: boolean;
			}> = [];
			let refitTraining: number[] = [];
			let active = 0;
			const result = await crossValidate(
				{ ...base, data: provider(), refit },
				{
					onModel: async (model, context) => {
						active += 1;
						expect(active).toBe(1);
						calls.push(context.kind);
						await wait(1);
						if (context.kind === 'fold') {
							const rows = Array.from(context.validationIndices);
							const predicted = model.predict(rows.map((row) => [features[row]!]));
							const actual = rows.map((row) => labels[classTargets[row]!]!);
							folds.push({
								foldIndex: context.foldIndex,
								training: Array.from(context.trainingIndices),
								validation: rows,
								accuracy:
									predicted.filter((value, i) => value === actual[i]).length /
									rows.length,
								hasPreprocessing: context.preprocessing !== undefined
							});
						} else if (context.kind === 'refit') {
							refitTraining = Array.from(context.trainingIndices);
							expect(context.preprocessing).toBeUndefined();
						}
						active -= 1;
					}
				}
			).result;
			expect(calls).toEqual(
				refit ? ['fold', 'fold', 'fold', 'refit'] : ['fold', 'fold', 'fold']
			);
			expect(folds.map((fold) => fold.foldIndex)).toEqual([0, 1, 2]);
			result.folds.forEach((fold, index) => {
				const seen = folds[index]!;
				expect(seen.validation).toEqual(Array.from(fold.validationIndices));
				expect(seen.training).toEqual(
					Array.from({ length: 12 }, (_, row) => row).filter(
						(row) => !fold.validationIndices.includes(row)
					)
				);
				expect(seen.accuracy).toBeCloseTo(fold.score, 12);
				expect(seen.hasPreprocessing).toBe(false);
			});
			if (refit) expect(refitTraining).toEqual(Array.from({ length: 12 }, (_, row) => row));
		}
	});

	test('reproduces regressor fold scores from the hook model', async () => {
		let checked = 0;
		const scores: number[] = [];
		const result = await crossValidate(
			{
				algorithm: 'linear-regression',
				data: provider(regressionTargets),
				folds: 3,
				scoring: 'r2',
				options: { solver: 'ols' },
				randomState: 2
			},
			{
				onModel: (model, context) => {
					if (context.kind !== 'fold') return;
					const rows = Array.from(context.validationIndices);
					const predicted = Array.from(
						model.predict(rows.map((row) => [features[row]!])).toArray() as number[]
					);
					const truth = rows.map((row) => regressionTargets[row]!);
					const mean = truth.reduce((a, b) => a + b, 0) / truth.length;
					const residual = truth.reduce((s, v, i) => s + (v - predicted[i]!) ** 2, 0);
					const total = truth.reduce((s, v) => s + (v - mean) ** 2, 0);
					scores.push(1 - residual / total);
					checked += 1;
				}
			}
		).result;
		expect(checked).toBe(3);
		scores.forEach((score, index) => expect(score).toBeCloseTo(result.folds[index]!.score, 9));
	});

	test('fails with callback-failed, disposes the model and emits failed', async () => {
		for (const hook of [
			() => {
				throw new Error('boom');
			},
			() => Promise.reject(new Error('boom'))
		]) {
			const dispose = spyOn(SVC.prototype, 'dispose');
			try {
				const run = crossValidate(
					{
						algorithm: 'support-vector-classifier',
						data: provider(),
						folds: 3,
						scoring: 'accuracy',
						classLabels: labels
					},
					{ onModel: hook }
				);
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
				expect(dispose).toHaveBeenCalledTimes(1);
			} finally {
				dispose.mockRestore();
			}
		}
	});

	test('settles as cancelled without waiting for a pending hook', async () => {
		for (const mode of ['signal', 'cancel'] as const) {
			const dispose = spyOn(SVC.prototype, 'dispose');
			const guard = unhandled();
			try {
				const controller = new AbortController();
				let started!: () => void;
				const entered = new Promise<void>((resolve) => {
					started = resolve;
				});
				let rejectHook!: (error: Error) => void;
				const run = crossValidate(
					{
						algorithm: 'support-vector-classifier',
						data: provider(),
						folds: 3,
						scoring: 'accuracy',
						classLabels: labels
					},
					{
						signal: controller.signal,
						onModel: () => {
							started();
							return new Promise<void>((_, reject) => {
								rejectHook = reject;
							});
						}
					}
				);
				const events = collect(run.events);
				await entered;
				if (mode === 'signal') controller.abort();
				else run.cancel();
				const [result] = await Promise.allSettled([run.result]);
				expect(result).toMatchObject({
					status: 'rejected',
					reason: { name: 'AbortError' }
				});
				expect((await events).at(-1)?.type).toBe('cancelled');
				expect(dispose).toHaveBeenCalledTimes(1);
				rejectHook(new Error('late rejection'));
				await wait(10);
				expect(guard.reasons).toEqual([]);
			} finally {
				guard.stop();
				dispose.mockRestore();
			}
		}
	});

	test('never calls the hook for a pre-aborted run', async () => {
		const controller = new AbortController();
		controller.abort();
		let calls = 0;
		const run = crossValidate(
			{ ...base, data: provider() },
			{
				signal: controller.signal,
				onModel: () => {
					calls += 1;
				}
			}
		);
		await expect(run.result).rejects.toMatchObject({ name: 'AbortError' });
		expect(calls).toBe(0);
	});

	test('rejects a non-function onModel before any fit', async () => {
		const run = crossValidate({ ...base, data: provider() }, { onModel: 'nope' as never });
		const events = collect(run.events);
		await expect(run.result).rejects.toMatchObject({ code: 'invalid-request' });
		expect((await events).some((event) => event.type === 'fold-start')).toBe(false);
	});

	test('excludes hook time and disposal from fold and refit durations', async () => {
		const hookMs = 50;
		const run = crossValidate(
			{ ...base, data: provider(), refit: true },
			{ onModel: () => wait(hookMs) }
		);
		const result = await run.result;
		const total = (await run.trainingMetrics).durationMs;
		expect(total).toBeGreaterThanOrEqual(hookMs * 4 - 5);
		for (const fold of result.folds)
			expect(fold.durationMs).toBeLessThanOrEqual(total - hookMs * 4 + 5);
		expect(result.refit!.durationMs).toBeLessThanOrEqual(total - hookMs * 4 + 5);

		let offset = 0;
		const realNow = performance.now.bind(performance);
		const clock = spyOn(performance, 'now').mockImplementation(() => realNow() + offset);
		const original = SVC.prototype.dispose;
		const dispose = spyOn(SVC.prototype, 'dispose').mockImplementation(function (this: SVC) {
			original.call(this);
			offset += 5000;
		});
		try {
			const plain = await crossValidate({
				algorithm: 'support-vector-classifier',
				data: provider(),
				folds: 3,
				scoring: 'accuracy',
				classLabels: labels
			}).result;
			for (const fold of plain.folds) expect(fold.durationMs).toBeLessThan(5000);
		} finally {
			dispose.mockRestore();
			clock.mockRestore();
		}
	});

	test('disposes every fold model once after success and keeps the refit model live', async () => {
		const dispose = spyOn(SVC.prototype, 'dispose');
		try {
			const result = await crossValidate(
				{
					algorithm: 'support-vector-classifier',
					data: provider(),
					folds: 3,
					scoring: 'accuracy',
					classLabels: labels,
					refit: true
				},
				{ onModel: () => undefined }
			).result;
			expect(dispose).toHaveBeenCalledTimes(3);
			result.refit!.model.dispose();
			expect(dispose).toHaveBeenCalledTimes(4);
		} finally {
			dispose.mockRestore();
		}
	});

	test('fails a refit hook with callback-failed and disposes the refit model', async () => {
		const dispose = spyOn(SVC.prototype, 'dispose');
		try {
			const run = crossValidate(
				{
					algorithm: 'support-vector-classifier',
					data: provider(),
					folds: 3,
					scoring: 'accuracy',
					classLabels: labels,
					refit: true
				},
				{
					onModel: (_model, context) => {
						if (context.kind === 'refit') throw new Error('refit hook');
					}
				}
			);
			await expect(run.result).rejects.toMatchObject({ code: 'callback-failed' });
			expect(dispose).toHaveBeenCalledTimes(4);
		} finally {
			dispose.mockRestore();
		}
	});

	describe('multinomial LogisticRegression', () => {
		const rows = 30;
		const threeClassFeatures = Float64Array.from({ length: rows * 2 }, (_, i) => {
			const row = Math.floor(i / 2),
				label = row % 3;
			return (
				(i % 2 === 0 ? [2, -1, -1][label]! : [0, 1.7, -1.7][label]!) +
				(((row * 7) % 5) - 2) * 0.3
			);
		});
		const threeClassTargets = Float64Array.from({ length: rows }, (_, row) => row % 3);
		const threeClass = () =>
			new ArrayDatasetProvider(rows, 2, 1, threeClassFeatures, threeClassTargets);
		const classLabels = ['A', 'B', 'C'];
		const options = { multiClass: 'multinomial', solver: 'lbfgs', penalty: 'l2' } as const;

		test('crossValidate fits and hydrates multinomial fold models', async () => {
			const seen: string[] = [];
			const result = await crossValidate(
				{
					algorithm: 'logistic-regression',
					data: threeClass(),
					folds: 3,
					scoring: 'accuracy',
					classLabels,
					options,
					randomState: 5
				},
				{
					onModel: (model) => {
						expect(model).toBeInstanceOf(LogisticRegression);
						seen.push((model as LogisticRegression).getParams().multiClass as string);
					}
				}
			).result;
			expect(result.folds).toHaveLength(3);
			expect(seen).toEqual(['multinomial', 'multinomial', 'multinomial']);
		}, 60_000);

		test('holdoutValidate returns a multinomial fit', async () => {
			const result = await holdoutValidate({
				algorithm: 'logistic-regression',
				data: threeClass(),
				testRatio: 0.3,
				classLabels,
				options,
				randomState: 5,
				returnFit: true
			}).result;
			const model = result.fit!.model as LogisticRegression;
			expect(model.getParams().multiClass).toBe('multinomial');
			expect(model.coef_?.shape).toEqual([3, 2]);
		}, 60_000);

		test('a fold missing a configured class fails with the absent-class message', async () => {
			const run = crossValidate({
				algorithm: 'logistic-regression',
				data: threeClass(),
				folds: 3,
				scoring: 'accuracy',
				classLabels: ['A', 'B', 'C', 'D'],
				options,
				randomState: 5
			});
			await expect(run.result).rejects.toThrow(
				'LogisticRegression requires every configured class to appear in the data.'
			);
		}, 60_000);
	});
});
