import 'fake-indexeddb/auto';
import { describe, expect, it, test, spyOn } from 'bun:test';
import { executeWorkerTask } from './worker-compute';
import { TrainingEventStream } from './event-stream';
import { hydrateTrainingResult } from './hydrate';
import { createTrainingClient } from './training-client';
import type { TrainingData, TuningSearchSpace } from './types';
import type { ClassPrior } from '../types';
import { splitMlpValidationRows } from '../models/neural-networks/validation-split';
import { disposeTree } from './training-engine';
import { TrainingError } from './errors';
import { createTuner } from './TuningClient';

describe('training resource teardown', () => {
	it('frees aliased worker-backed values exactly once', () => {
		let frees = 0;
		const allocation = { free: () => (frees += 1) };
		disposeTree({ weights: allocation, bias: allocation });
		expect(frees).toBe(1);
	});
});

import {
	createTrainingEngine,
	setFitObserverTestSeam,
	setTimingTestSeam,
	validateMetadata,
	WorkerPool,
	WorkerSlot
} from './training-engine';
import type { WorkerRequestMessage, WorkerResponseMessage } from './worker-protocol';
import { rawSource } from '../../test/tabular-fixtures';

describe('categorical tree option request validation', () => {
	const data = {
		sampleCount: 4,
		featureCount: 2,
		targetCount: 1,
		batches: (async function* () {})()
	};
	const base = { algorithm: 'decision-tree-classifier' as const, classLabels: [0, 1], data };
	test('checks index form, PCA exclusion and tuning search keys', () => {
		expect(() =>
			validateMetadata({
				...base,
				options: { categoricalFeatures: { sourceColumns: ['unresolved'] } }
			})
		).toThrow('preprocessing');
		for (const indices of [[0, 0], [-1], [1.5], [2], Array<number>(1)])
			expect(() =>
				validateMetadata({ ...base, options: { categoricalFeatures: indices } })
			).toThrow();
		expect(() =>
			validateMetadata({ ...base, options: { categoricalFeatures: [0, 1] } })
		).not.toThrow();
		expect(() =>
			validateMetadata({
				algorithm: 'pca-pipeline',
				data,
				estimator: {
					algorithm: 'decision-tree-classifier',
					classLabels: [0, 1],
					options: { categoricalFeatures: [0] }
				}
			})
		).toThrow('categoricalFeatures');
		for (const key of ['categoricalFeatures', 'estimator.categoricalFeatures']) {
			const request = {
				algorithm: 'hyperparameter-tuning',
				targetAlgorithm: 'decision-tree-classifier',
				data,
				trainingSampleCount: 3,
				validationSampleCount: 1,
				classLabels: [0, 1],
				searchSpace: { [key]: { kind: 'categorical', values: [[0]] } },
				scoring: 'accuracy',
				strategy: { kind: 'random-search', nTrials: 1 }
			};
			expect(() =>
				validateMetadata(request as unknown as Parameters<typeof validateMetadata>[0])
			).toThrow('categoricalFeatures');
		}
	});

	test('checks encoded width per fit rather than raw source width before dispatch', async () => {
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
		const make = (index: number) => ({
			algorithm: 'decision-tree-classifier' as const,
			classLabels: [0, 1],
			options: { categoricalFeatures: [index] },
			preprocessing: { columns: source.columns },
			data: source.make()
		});
		for (const index of [2, 4]) expect(() => validateMetadata(make(index))).not.toThrow();
		for (const index of [-1, 1.5])
			expect(() => validateMetadata(make(index))).toThrow('categoricalFeatures');
		await createTrainingEngine().train(make(2)).result;
		const spy = spyOn(WorkerPool.prototype, 'map');
		try {
			const [outcome] = await Promise.allSettled([
				createTrainingEngine().train(make(4)).result
			]);
			expect(outcome.status).toBe('rejected');
			if (outcome.status === 'rejected')
				expect(outcome.reason).toMatchObject({ code: 'invalid-request' });
			expect(
				spy.mock.calls
					.flatMap((call) => call[1])
					.some((task) => task.kind === 'tree-split-candidates')
			).toBe(false);
		} finally {
			spy.mockRestore();
		}
	});
});

describe('TrainingEngine Diagnostics', () => {
	it('returns initial zeroed diagnostics', () => {
		const engine = createTrainingEngine();
		expect(engine.getDiagnostics()).toEqual({ activeComputeWorkers: 0, queuedJobs: 0 });
	});
});

test('reports native startup errors and retries a ready worker', async () => {
	const original = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
	let instances = 0;
	let terminated = 0;
	let second: 'opaque' | 'detailed' | 'ready' = 'opaque';
	class FakeWorker {
		readonly index = instances++;
		message?: (event: MessageEvent<WorkerResponseMessage>) => void;
		error?: (event: { message?: string }) => void;
		addEventListener(type: string, listener: (event: never) => void) {
			if (type === 'message') this.message = listener;
			if (type === 'error') this.error = listener;
		}
		postMessage(command: WorkerRequestMessage) {
			if (command.type !== 'initialize') return;
			queueMicrotask(() => {
				if (this.index === 1 && second === 'ready')
					this.message?.({
						data: { type: 'ready', version: 2 }
					} as MessageEvent<WorkerResponseMessage>);
				else
					this.error?.(
						this.index === 1 && second === 'detailed'
							? { message: 'module exception' }
							: {}
					);
			});
		}
		terminate() {
			terminated++;
		}
	}
	Object.defineProperty(globalThis, 'Worker', { configurable: true, value: FakeWorker });
	try {
		for (second of ['opaque', 'detailed', 'ready'] as const) {
			instances = 0;
			terminated = 0;
			const pool = new WorkerPool(1, false, 'linear', 'test');
			if (second === 'ready') {
				await pool.initialize();
				expect(terminated).toBe(1);
			} else {
				const detail =
					second === 'opaque'
						? 'The browser provided no error details. Check the browser’s Network and Console panels for the worker script and its dependencies.'
						: 'module exception';
				await expect(pool.initialize()).rejects.toMatchObject({
					code: 'worker-startup-failed',
					message: `Compute worker training-worker-linear.ts failed before it became ready. ${detail}`
				});
				expect(terminated).toBe(2);
			}
			expect(instances).toBe(2);
			pool.terminate();
		}
		instances = 0;
		second = 'opaque';
		const run = createTrainingEngine().train({
			algorithm: 'linear-regression',
			data: {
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
			}
		});
		const events = (async () => {
			const collected = [];
			for await (const event of run.events) collected.push(event);
			return collected;
		})();
		await expect(run.result).rejects.toMatchObject({ code: 'worker-startup-failed' });
		expect((await events).at(-1)).toMatchObject({
			type: 'failed',
			error: {
				code: 'worker-startup-failed',
				message: expect.stringContaining(
					'Compute worker training-worker-linear.ts failed before it became ready.'
				)
			}
		});
	} finally {
		if (original) Object.defineProperty(globalThis, 'Worker', original);
		else Reflect.deleteProperty(globalThis, 'Worker');
	}
});

test('unit and balanced tree weights preserve worker payload and golden states', async () => {
	const map = spyOn(WorkerPool.prototype, 'map');
	const fit = async (
		criterion: 'gini' | 'entropy' | 'log_loss',
		classWeight: null | 'balanced' | Record<string, number>
	) => {
		const data = {
			sampleCount: 4,
			featureCount: 1,
			targetCount: 1,
			batches: (async function* () {
				yield {
					rowCount: 4,
					features: new Float64Array([0, 1, 2, 3]),
					targets: new Float64Array([0, 0, 1, 1])
				};
			})()
		};
		const result = await createTrainingEngine().train({
			algorithm: 'decision-tree-classifier',
			classLabels: ['a', 'b'],
			options: { criterion, classWeight },
			data
		}).result;
		if (result.algorithm !== 'decision-tree-classifier') throw new Error('Unexpected model');
		return result.modelState.root;
	};
	try {
		for (const criterion of ['gini', 'entropy', 'log_loss'] as const) {
			const baseline = await fit(criterion, null);
			expect(await fit(criterion, { a: 1 })).toEqual(baseline);
			expect(await fit(criterion, 'balanced')).toEqual(baseline);
		}
		const tasks = map.mock.calls
			.flatMap((call) => call[1])
			.filter((task) => task.kind === 'tree-split-candidates');
		expect(tasks.length).toBeGreaterThan(0);
		for (const task of tasks) {
			expect('classWeights' in task).toBe(false);
			expect('categoricalMask' in task).toBe(false);
		}
		for (const call of map.mock.calls)
			if (call[1].some((task) => task.kind === 'tree-split-candidates'))
				expect(call[2]).toBe(8);
	} finally {
		map.mockRestore();
	}
});

describe('worker reply routing', () => {
	it('ignores stale and invalid updates, routes matching progress and settles only on a terminal reply', async () => {
		let receive: ((event: MessageEvent<WorkerResponseMessage>) => void) | undefined;
		const worker = {
			addEventListener(
				type: string,
				callback: (event: MessageEvent<WorkerResponseMessage>) => void
			) {
				if (type === 'message') receive = callback;
			},
			postMessage() {},
			terminate() {}
		};
		const slot = new WorkerSlot(worker as unknown as Worker, 'training-worker-linear.ts');
		const snapshots: import('./worker-protocol').WorkerProgressUpdate[] = [];
		let settled = false;
		const result = slot.execute(
			1,
			2,
			3,
			4,
			{ kind: 'warmup' },
			1,
			false,
			undefined,
			false,
			(update) => snapshots.push(update)
		);
		void result.then(() => {
			settled = true;
		});
		const send = (data: unknown) => receive?.({ data } as MessageEvent<WorkerResponseMessage>);
		const base = {
			type: 'progress',
			version: 2,
			runId: 1,
			taskId: 2,
			iteration: 4,
			attempt: 3,
			completed: 1,
			total: 2
		};
		send({ ...base, version: 1 });
		send({ ...base, attempt: 2 });
		send({ ...base, type: 'result', attempt: 2, values: new Float64Array([9]) });
		send({ ...base, completed: NaN });
		send({ ...base, metrics: { invalid: Infinity } });
		send({ ...base, force: true });
		await Promise.resolve();
		expect(snapshots).toMatchObject([{ completed: 1, total: 2, force: true }]);
		expect(settled).toBe(false);
		send({ ...base, type: 'result', values: new Float64Array([5]) });
		expect(await result).toEqual({ kind: 'numeric', values: new Float64Array([5]) });
	});
	it('rejects a matching cancelled reply as AbortError', async () => {
		let receive: ((event: MessageEvent<WorkerResponseMessage>) => void) | undefined;
		const worker = {
			addEventListener(type: string, callback: typeof receive) {
				if (type === 'message') receive = callback;
			},
			postMessage() {},
			terminate() {}
		};
		const slot = new WorkerSlot(worker as unknown as Worker, 'training-worker-linear.ts');
		const result = slot.execute(1, 2, 0, 0, { kind: 'warmup' }, 1, false);
		receive?.({
			data: { type: 'cancelled', version: 2, runId: 1, taskId: 2, iteration: 0, attempt: 0 }
		} as MessageEvent<WorkerResponseMessage>);
		await expect(result).rejects.toMatchObject({ name: 'AbortError' });
	});
	it('ends cancellation grace on acknowledgement and terminates when none arrives', async () => {
		for (const acknowledge of [true, false]) {
			let terminated = 0;
			class FakeWorker {
				listener?: (event: MessageEvent<WorkerResponseMessage>) => void;
				command?: Extract<WorkerRequestMessage, { type: 'execute' }>;
				addEventListener(
					type: string,
					listener: (event: MessageEvent<WorkerResponseMessage>) => void
				) {
					if (type === 'message') this.listener = listener;
				}
				postMessage(message: WorkerRequestMessage) {
					if (message.type === 'initialize')
						queueMicrotask(() =>
							this.listener?.({
								data: { type: 'ready', version: 2 }
							} as MessageEvent<WorkerResponseMessage>)
						);
					if (message.type === 'execute') this.command = message;
					if (message.type === 'cancel' && acknowledge && this.command) {
						const { runId, taskId, iteration, attempt } = this.command;
						queueMicrotask(() =>
							this.listener?.({
								data: {
									type: 'cancelled',
									version: 2,
									runId,
									taskId,
									iteration,
									attempt
								}
							} as MessageEvent<WorkerResponseMessage>)
						);
					}
				}
				terminate() {
					terminated++;
				}
			}
			const original = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
			Object.defineProperty(globalThis, 'Worker', { configurable: true, value: FakeWorker });
			const pool = new WorkerPool(1, false, 'svm', 'test');
			try {
				const controller = new AbortController();
				pool.beginRun(() => {}, controller.signal);
				await pool.initialize();
				const execution = pool.executeModel(1, {
					kind: 'svr-train',
					features: new Float64Array([1]),
					targets: new Float64Array([1]),
					rows: 1,
					columns: 1,
					options: {}
				});
				await Promise.resolve();
				pool.cancel(1);
				controller.abort();
				await expect(execution).rejects.toMatchObject({ name: 'AbortError' });
				await pool.waitForCancellationGrace();
				expect(terminated).toBe(acknowledge ? 0 : 1);
			} finally {
				pool.terminate();
				if (original) Object.defineProperty(globalThis, 'Worker', original);
				else Reflect.deleteProperty(globalThis, 'Worker');
			}
		}
	});
	it('isolates a retried attempt from stale replies', async () => {
		let instances = 0;
		class FakeWorker {
			readonly index = instances++;
			message?: (event: MessageEvent<WorkerResponseMessage>) => void;
			error?: (event: { message: string }) => void;
			addEventListener(type: string, listener: (event: never) => void) {
				if (type === 'message') this.message = listener;
				if (type === 'error') this.error = listener;
			}
			postMessage(command: WorkerRequestMessage) {
				if (command.type === 'initialize')
					queueMicrotask(() =>
						this.message?.({
							data: { type: 'ready', version: 2 }
						} as MessageEvent<WorkerResponseMessage>)
					);
				if (command.type !== 'execute') return;
				if (this.index === 0) {
					queueMicrotask(() => this.error?.({ message: 'crash' }));
					return;
				}
				const identity = {
					version: 2 as const,
					runId: command.runId,
					taskId: command.taskId,
					iteration: command.iteration,
					attempt: command.attempt
				};
				queueMicrotask(() => {
					this.message?.({
						data: {
							...identity,
							attempt: 0,
							type: 'result',
							values: new Float64Array([99])
						}
					} as MessageEvent<WorkerResponseMessage>);
					this.message?.({
						data: { ...identity, type: 'progress', completed: 1, total: 1, force: true }
					} as MessageEvent<WorkerResponseMessage>);
					this.message?.({
						data: { ...identity, type: 'result', values: new Float64Array([7]) }
					} as MessageEvent<WorkerResponseMessage>);
				});
			}
			terminate() {}
		}
		const original = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
		Object.defineProperty(globalThis, 'Worker', { configurable: true, value: FakeWorker });
		const pool = new WorkerPool(1, false, 'linear', 'test');
		try {
			const warnings: string[] = [];
			pool.beginRun((event) => {
				if (event.type === 'warning') warnings.push(event.code);
			});
			await pool.initialize();
			const updates: number[] = [];
			expect(
				await pool.execute(1, { kind: 'warmup' }, 1, 0, (update) =>
					updates.push(update.completed)
				)
			).toEqual(new Float64Array([7]));
			expect(updates).toEqual([1]);
			expect(warnings).toEqual(['worker-retried']);
		} finally {
			pool.terminate();
			if (original) Object.defineProperty(globalThis, 'Worker', original);
			else Reflect.deleteProperty(globalThis, 'Worker');
		}
	});
});

describe('live solver diagnostics', () => {
	const input = () => ({
		sampleCount: 2,
		featureCount: 1,
		targetCount: 1,
		batches: (async function* () {
			yield {
				rowCount: 2,
				features: new Float64Array([-1, 1]),
				targets: new Float64Array([-2, 2])
			};
		})()
	});
	test('reports the pre-update linear gradient and post-update weight', async () => {
		const run = createTrainingEngine().train({
			algorithm: 'linear-regression',
			data: input(),
			options: { solver: 'sgd', maxIter: 1, learningRate: 0.01 },
			liveMetrics: true
		});
		const events: import('./types').TrainingEvent[] = [];
		const collecting = (async () => {
			for await (const event of run.events) events.push(event);
		})();
		await run.result;
		await collecting;
		const snapshot = events.find(
			(event) => event.type === 'progress' && event.metrics && 'gradientNorm' in event.metrics
		);
		expect(snapshot?.type).toBe('progress');
		if (
			snapshot?.type !== 'progress' ||
			!snapshot.metrics ||
			!('gradientNorm' in snapshot.metrics)
		)
			throw Error('Missing linear diagnostic');
		expect(snapshot.metrics.gradientNorm).toBeCloseTo(4, 10);
		expect(snapshot.metrics.weightNorm).toBeCloseTo(0.04, 10);
		expect(snapshot.metrics.convergence).toBeUndefined();
	});
	test('reports an unregularized OLS condition and rank', async () => {
		const run = createTrainingEngine().train({
			algorithm: 'linear-regression',
			data: input(),
			options: { solver: 'ols', fitIntercept: false, penalty: 'l2', alpha: 2 },
			liveMetrics: true
		});
		const events: import('./types').TrainingEvent[] = [];
		const collecting = (async () => {
			for await (const event of run.events) events.push(event);
		})();
		await run.result;
		await collecting;
		const snapshot = events.find(
			(event) =>
				event.type === 'progress' && event.metrics && 'conditionNumber' in event.metrics
		);
		if (
			snapshot?.type !== 'progress' ||
			!snapshot.metrics ||
			!('conditionNumber' in snapshot.metrics)
		)
			throw Error('Missing OLS diagnostic');
		expect(snapshot.metrics.conditionNumber).toBeCloseTo(1, 10);
		expect(snapshot.metrics.rank).toBe(1);
	});
	test('reports logistic parameter changes and solver convergence without changing fits', async () => {
		for (const solver of ['sgd', 'adam', 'lbfgs', 'coordinate_descent'] as const) {
			const fit = async (liveMetrics: boolean) => {
				const source = {
					sampleCount: 2,
					featureCount: 1,
					targetCount: 1,
					batches: (async function* () {
						yield {
							rowCount: 2,
							features: new Float64Array([-1, 1]),
							targets: new Float64Array([0, 1])
						};
					})()
				};
				const run = createTrainingEngine().train({
					algorithm: 'logistic-regression',
					data: source,
					options: { solver, maxIter: 1 },
					liveMetrics
				});
				const events: import('./types').TrainingEvent[] = [];
				const collecting = (async () => {
					for await (const event of run.events) events.push(event);
				})();
				const result = await run.result;
				await collecting;
				return { result, events };
			};
			const on = await fit(true),
				off = await fit(false);
			expect(on.result).toEqual(off.result);
			if (on.result.algorithm !== 'logistic-regression') throw Error('Unexpected result');
			const snapshot = on.events.find(
				(event) =>
					event.type === 'progress' && event.metrics && 'parameterChange' in event.metrics
			);
			if (
				snapshot?.type !== 'progress' ||
				!snapshot.metrics ||
				!('parameterChange' in snapshot.metrics)
			)
				throw Error('Missing logistic diagnostic');
			expect(snapshot.metrics.parameterChange).toBeCloseTo(
				Math.hypot(...on.result.coefficients.data, on.result.intercept),
				9
			);
			if (solver === 'sgd' || solver === 'adam')
				expect(snapshot.metrics.convergence).toBeUndefined();
			else expect(Number.isFinite(snapshot.metrics.convergence)).toBe(true);
		}
	});

	test('uses the pre-update regularized gradient and keeps linear state unchanged', async () => {
		const fit = async (liveMetrics: boolean) => {
			const run = createTrainingEngine().train({
				algorithm: 'linear-regression',
				data: input(),
				options: {
					solver: 'sgd',
					maxIter: 2,
					learningRate: 0.01,
					penalty: 'l2',
					alpha: 2,
					tol: 0
				},
				liveMetrics
			});
			const events: import('./types').TrainingEvent[] = [];
			const collecting = (async () => {
				for await (const event of run.events) events.push(event);
			})();
			const result = await run.result;
			await collecting;
			return { result, events };
		};
		const on = await fit(true),
			off = await fit(false);
		expect(on.result).toEqual(off.result);
		const snapshot = on.events.findLast(
			(event) => event.type === 'progress' && event.metrics && 'gradientNorm' in event.metrics
		);
		if (
			snapshot?.type !== 'progress' ||
			!snapshot.metrics ||
			!('gradientNorm' in snapshot.metrics)
		)
			throw Error('Missing gradient');
		expect(snapshot.metrics.gradientNorm).toBeCloseTo(3.84, 9);
		expect(snapshot.metrics.weightNorm).toBeCloseTo(0.0784, 9);
		expect(snapshot.metrics.convergence).toBeCloseTo(0.1584, 9);
		expect(
			off.events.every(
				(event) =>
					event.type !== 'progress' ||
					!event.metrics ||
					!('gradientNorm' in event.metrics)
			)
		).toBe(true);
	});
	test('dispatches the condition task only when enabled', async () => {
		const execute = spyOn(WorkerPool.prototype, 'execute');
		try {
			for (const liveMetrics of [false, true]) {
				execute.mockClear();
				const run = createTrainingEngine().train({
					algorithm: 'linear-regression',
					data: input(),
					liveMetrics
				});
				await run.result;
				expect(
					execute.mock.calls.filter((call) => call[1].kind === 'linear-condition-number')
				).toHaveLength(liveMetrics ? 1 : 0);
			}
		} finally {
			execute.mockRestore();
		}
	});
	test('reports the exact seeded K-means centre shift without changing state', async () => {
		const features = new Float64Array([0, 1, 9, 10]);
		const initial = executeWorkerTask({
			kind: 'kmeans-initialize',
			features,
			rows: 4,
			columns: 1,
			clusters: 2,
			randomState: 5
		});
		const fit = async (liveMetrics: boolean) => {
			const data = {
				sampleCount: 4,
				featureCount: 1,
				targetCount: 0,
				batches: (async function* () {
					yield { rowCount: 4, features: features.slice() };
				})()
			};
			const run = createTrainingEngine().train({
				algorithm: 'k-means',
				data,
				options: { nClusters: 2, randomState: 5, maxIterations: 1 },
				liveMetrics
			});
			const events: import('./types').TrainingEvent[] = [];
			const collecting = (async () => {
				for await (const event of run.events) events.push(event);
			})();
			const result = await run.result;
			await collecting;
			return { result, events };
		};
		const on = await fit(true),
			off = await fit(false);
		expect(on.result).toEqual(off.result);
		if (on.result.algorithm !== 'k-means') throw Error('Unexpected result');
		const snapshot = on.events.find(
			(event) =>
				event.type === 'progress' && event.metrics && 'centroidShift' in event.metrics
		);
		if (
			snapshot?.type !== 'progress' ||
			!snapshot.metrics ||
			!('centroidShift' in snapshot.metrics)
		)
			throw Error('Missing shift');
		expect(snapshot.metrics.centroidShift).toBeCloseTo(
			Math.hypot(
				on.result.clusterCenters.data[0]! - initial[0]!,
				on.result.clusterCenters.data[1]! - initial[1]!
			),
			10
		);
	});
	test('reports the stopping quantity at early convergence for every logistic solver', async () => {
		for (const solver of ['sgd', 'adam', 'lbfgs', 'coordinate_descent'] as const) {
			const data = {
				sampleCount: 2,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {
					yield {
						rowCount: 2,
						features: new Float64Array([-1, 1]),
						targets: new Float64Array([0, 1])
					};
				})()
			};
			const run = createTrainingEngine().train({
				algorithm: 'logistic-regression',
				data,
				options: { solver, maxIter: 5, tol: 10 },
				liveMetrics: true
			});
			const events: import('./types').TrainingEvent[] = [];
			const collecting = (async () => {
				for await (const event of run.events) events.push(event);
			})();
			const result = await run.result;
			await collecting;
			if (result.algorithm !== 'logistic-regression') throw Error('Unexpected result');
			expect(result.iterations).toBeLessThan(5);
			const snapshot = events.findLast(
				(event) =>
					event.type === 'progress' && event.metrics && 'convergence' in event.metrics
			);
			if (
				snapshot?.type !== 'progress' ||
				!snapshot.metrics ||
				!('convergence' in snapshot.metrics)
			)
				throw Error('Missing convergence');
			let expected: number;
			if (solver === 'sgd' || solver === 'adam')
				expected = Math.abs(result.history.at(-1)!.loss - result.history.at(-2)!.loss);
			else {
				const w = result.coefficients.data[0]!,
					b = result.intercept;
				const low = 1 / (1 + Math.exp(-(-w + b))),
					high = 1 / (1 + Math.exp(-(w + b)));
				expected = Math.max(
					Math.abs((-low + high - 1) / 2),
					Math.abs((low + high - 1) / 2)
				);
			}
			expect(snapshot.metrics.convergence).toBeCloseTo(expected, 9);
		}
	});
	test('preserves linear and polynomial states across all solvers', async () => {
		for (const solver of ['ols', 'sgd', 'adam'] as const)
			for (const polynomial of [false, true]) {
				const fit = async (liveMetrics: boolean) => {
					const request = polynomial
						? {
								algorithm: 'polynomial-regression' as const,
								data: input(),
								options: { solver, degree: 2, includeBias: true, maxIter: 2 },
								liveMetrics
							}
						: {
								algorithm: 'linear-regression' as const,
								data: input(),
								options: { solver, maxIter: 2 },
								liveMetrics
							};
					return createTrainingEngine().train(request).result;
				};
				expect(await fit(true)).toEqual(await fit(false));
			}
	});
});

describe('MLP and tree diagnostics', () => {
	test('scores exactly the fit subset at pre-update parameters, retaining state on and off', async () => {
		const features = new Float64Array([-3, -2, -1, 0, 1, 2, 3, 4]);
		for (const classifier of [false, true])
			for (const fraction of [null, 0.25])
				for (const solver of ['sgd', 'adam'] as const) {
					const targets = classifier
						? new Float64Array([0, 0, 0, 0, 1, 1, 1, 1])
						: new Float64Array([0, 2, 1, 2, 4, 2, 9, 2, 16, 2, 25, 2, 36, 2, 49, 2]);
					const targetCount = classifier ? 1 : 2,
						outputs = classifier ? 1 : 2;
					const parameters = executeWorkerTask({
						kind: 'mlp-initialize',
						layerSizes: [1, 2, outputs],
						randomState: 7
					});
					const indices =
						fraction === null
							? Uint32Array.from({ length: 8 }, (_, index) => index)
							: splitMlpValidationRows({
									task: classifier ? 'classification' : 'regression',
									rowCount: 8,
									targetCodes: classifier ? targets : undefined,
									validationFraction: fraction,
									randomState: 7
								}).trainIndices;
					const predict = (row: number, output: number) => {
						const h0 = features[row]! * parameters[0]! + parameters[2]!;
						const h1 = features[row]! * parameters[1]! + parameters[3]!;
						return (
							h0 * parameters[4 + output]! +
							h1 * parameters[4 + outputs + output]! +
							parameters[4 + 2 * outputs + output]!
						);
					};
					const gradient = new Float64Array(parameters.length);
					for (const row of indices) {
						const h0 = features[row]! * parameters[0]! + parameters[2]!;
						const h1 = features[row]! * parameters[1]! + parameters[3]!;
						let hidden0 = 0,
							hidden1 = 0;
						for (let col = 0; col < outputs; col++) {
							const prediction = predict(row, col);
							const delta = classifier
								? (1 / (1 + Math.exp(-prediction)) - targets[row]!) / indices.length
								: (2 * (prediction - targets[row * 2 + col]!)) /
									(indices.length * 2);
							gradient[4 + col] = gradient[4 + col]! + h0 * delta;
							gradient[4 + outputs + col] = gradient[4 + outputs + col]! + h1 * delta;
							gradient[4 + 2 * outputs + col] =
								gradient[4 + 2 * outputs + col]! + delta;
							hidden0 += parameters[4 + col]! * delta;
							hidden1 += parameters[4 + outputs + col]! * delta;
						}
						gradient[0] = gradient[0]! + features[row]! * hidden0;
						gradient[1] = gradient[1]! + features[row]! * hidden1;
						gradient[2] = gradient[2]! + hidden0;
						gradient[3] = gradient[3]! + hidden1;
					}
					let expected: number;
					if (classifier)
						expected =
							Array.from(indices).filter(
								(row) => (predict(row, 0) > 0 ? 1 : 0) === targets[row]
							).length / indices.length;
					else {
						let sum = 0;
						for (let col = 0; col < 2; col++) {
							const values = Array.from(indices, (row) => targets[row * 2 + col]!);
							const mean = values.reduce((a, b) => a + b, 0) / values.length;
							let sse = 0,
								sst = 0;
							for (const row of indices) {
								sse += (predict(row, col) - targets[row * 2 + col]!) ** 2;
								sst += (targets[row * 2 + col]! - mean) ** 2;
							}
							sum += sst === 0 ? (sse === 0 ? 1 : 0) : 1 - sse / sst;
						}
						expected = sum / 2;
					}
					const fit = async (liveMetrics: boolean) => {
						const data = {
							sampleCount: 8,
							featureCount: 1,
							targetCount,
							batches: (async function* () {
								yield {
									rowCount: 8,
									features: features.slice(),
									targets: targets.slice()
								};
							})()
						};
						const options = {
							hiddenLayerSizes: [2],
							activation: 'identity' as const,
							maxIter: 1,
							solver,
							randomState: 7,
							validationFraction: fraction
						};
						const request = classifier
							? {
									algorithm: 'mlp-classifier' as const,
									classLabels: [0, 1],
									data,
									options,
									liveMetrics
								}
							: { algorithm: 'mlp-regressor' as const, data, options, liveMetrics };
						const run = createTrainingEngine().train(request);
						const events: import('./types').TrainingEvent[] = [];
						const collecting = (async () => {
							for await (const event of run.events) events.push(event);
						})();
						const result = await run.result;
						await collecting;
						return { result, events };
					};
					const on = await fit(true),
						off = await fit(false);
					expect(on.result).toEqual(off.result);
					const snapshot = on.events.find(
						(event) =>
							event.type === 'progress' &&
							event.metrics &&
							(classifier
								? 'trainingAccuracy' in event.metrics
								: 'trainingR2' in event.metrics)
					);
					if (snapshot?.type !== 'progress' || !snapshot.metrics)
						throw Error('Missing MLP score');
					const score =
						classifier && 'trainingAccuracy' in snapshot.metrics
							? snapshot.metrics.trainingAccuracy
							: 'trainingR2' in snapshot.metrics
								? snapshot.metrics.trainingR2
								: undefined;
					expect(score).toBeCloseTo(expected, 9);
					if (!('gradientNorm' in snapshot.metrics)) throw Error('Missing gradient norm');
					expect(snapshot.metrics.gradientNorm).toBeCloseTo(Math.hypot(...gradient), 9);
				}
	});
	test('tracks tree nodes, leaves, depth and current frontier before coalescing', async () => {
		const push = spyOn(TrainingEventStream.prototype, 'push');
		let clock = 0;
		const now = spyOn(performance, 'now').mockImplementation(() => (clock += 100));
		try {
			const data = {
				sampleCount: 4,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {
					yield {
						rowCount: 4,
						features: new Float64Array([0, 1, 2, 3]),
						targets: new Float64Array([0, 0, 1, 1])
					};
				})()
			};
			const run = createTrainingEngine().train({
				algorithm: 'decision-tree-classifier',
				classLabels: [0, 1],
				data,
				liveMetrics: true
			});
			const result = await run.result;
			if (result.algorithm !== 'decision-tree-classifier') throw Error('Unexpected result');
			const events = push.mock.calls
				.map((call) => call[0])
				.filter(
					(event) =>
						event.type === 'progress' &&
						event.metrics &&
						'weightedImpurity' in event.metrics
				);
			expect(events.length).toBeGreaterThan(1);
			const last = events.at(-1);
			if (last?.type !== 'progress' || !last.metrics || !('nodeCount' in last.metrics))
				throw Error('Missing tree metrics');
			expect(last.metrics.nodeCount).toBe(result.modelState.nodes);
			expect(last.metrics.treeDepth).toBe(result.modelState.depth);
			expect(last.metrics.leafCount).toBe(2);
			expect(last.metrics.weightedImpurity! + last.metrics.impurityDecrease!).toBeCloseTo(
				0.5,
				12
			);
			const series = events.map((event) =>
				event.type === 'progress' && event.metrics && 'impurityDecrease' in event.metrics
					? event.metrics.impurityDecrease!
					: 0
			);
			expect(series.every((value, index) => index === 0 || value >= series[index - 1]!)).toBe(
				true
			);
		} finally {
			push.mockRestore();
			now.mockRestore();
		}
	});
	test('never requests live statistics from validation shards', async () => {
		const map = spyOn(WorkerPool.prototype, 'map');
		try {
			const data = {
				sampleCount: 4,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {
					yield {
						rowCount: 4,
						features: new Float64Array([0, 1, 2, 3]),
						targets: new Float64Array([0, 1, 2, 3])
					};
				})()
			};
			await createTrainingEngine().train({
				algorithm: 'mlp-regressor',
				data,
				liveMetrics: true,
				options: {
					hiddenLayerSizes: [2],
					maxIter: 1,
					randomState: 7,
					validationFraction: 0.25
				}
			}).result;
			const tasks = map.mock.calls
				.flatMap((call) => call[1])
				.filter((task) => task.kind === 'mlp-gradient');
			expect(
				tasks.some((task) => task.kind === 'mlp-gradient' && task.liveStatistics === true)
			).toBe(true);
			expect(
				tasks.some(
					(task) => task.kind === 'mlp-gradient' && task.liveStatistics === undefined
				)
			).toBe(true);
		} finally {
			map.mockRestore();
		}
	});

	test('sends the L2 rate and bias indices to update tasks only when alpha is positive', async () => {
		const n = 6;
		const fitWith = async (options: Record<string, unknown>) => {
			const execute = spyOn(WorkerPool.prototype, 'execute');
			try {
				for (const solver of ['sgd', 'adam'] as const)
					await createTrainingEngine().train({
						algorithm: 'mlp-regressor',
						data: {
							sampleCount: n,
							featureCount: 1,
							targetCount: 1,
							batches: (async function* () {
								yield {
									rowCount: n,
									features: new Float64Array([0, 1, 2, 3, 4, 5]),
									targets: new Float64Array([0, 1, 2, 3, 4, 5])
								};
							})()
						},
						options: {
							hiddenLayerSizes: [2],
							maxIter: 2,
							tol: 0,
							randomState: 3,
							solver,
							...options
						}
					}).result;
				return execute.mock.calls
					.map((call) => call[1] as unknown as Record<string, unknown>)
					.filter(
						(task) => task.kind === 'adam-update' || task.kind === 'optimizer-update'
					);
			} finally {
				execute.mockRestore();
			}
		};
		const plain = await fitWith({});
		expect(plain.length).toBe(4);
		for (const task of plain) {
			expect(task.l1Rate).toBe(0);
			expect(task.l2Rate).toBe(0);
			expect('unregularizedParameters' in task).toBe(false);
		}
		const decayed = await fitWith({ alpha: 0.5 });
		expect(decayed.length).toBe(4);
		for (const task of decayed) {
			expect(task.l2Rate).toBe(0.5 / n);
			expect(Array.from(task.unregularizedParameters as Uint32Array)).toEqual([2, 3, 6]);
		}
	});

	test('keeps canonical training accuracy separate from a post-fit decision threshold', async () => {
		const data = {
			sampleCount: 4,
			featureCount: 1,
			targetCount: 1,
			batches: (async function* () {
				yield {
					rowCount: 4,
					features: new Float64Array([-1, 0, 1, 2]),
					targets: new Float64Array([0, 0, 1, 1])
				};
			})()
		};
		const request = {
			algorithm: 'mlp-classifier' as const,
			classLabels: [0, 1],
			data,
			liveMetrics: true,
			options: { hiddenLayerSizes: [2], maxIter: 1, randomState: 7 }
		};
		const run = createTrainingEngine().train(request);
		const events: import('./types').TrainingEvent[] = [];
		const collecting = (async () => {
			for await (const event of run.events) events.push(event);
		})();
		const result = await run.result;
		await collecting;
		const snapshot = events.find(
			(event) =>
				event.type === 'progress' && event.metrics && 'trainingAccuracy' in event.metrics
		);
		if (
			snapshot?.type !== 'progress' ||
			!snapshot.metrics ||
			!('trainingAccuracy' in snapshot.metrics)
		)
			throw Error('Missing score');
		const score = snapshot.metrics.trainingAccuracy;
		const model = await hydrateTrainingResult(request, result);
		model.decisionThresholdPositiveLabel = 1;
		model.decisionThreshold = 0.01;
		const low = model.predict([[0]]);
		model.decisionThreshold = 0.99;
		const high = model.predict([[0]]);
		expect(low).not.toEqual(high);
		expect(snapshot.metrics.trainingAccuracy).toBe(score);
	});
	test('keeps tree states unchanged with diagnostics enabled', async () => {
		for (const classifier of [true, false]) {
			const fit = (liveMetrics: boolean) => {
				const data = {
					sampleCount: 4,
					featureCount: 1,
					targetCount: 1,
					batches: (async function* () {
						yield {
							rowCount: 4,
							features: new Float64Array([0, 1, 2, 3]),
							targets: new Float64Array([0, 0, 1, 1])
						};
					})()
				};
				return createTrainingEngine().train(
					classifier
						? {
								algorithm: 'decision-tree-classifier',
								classLabels: [0, 1],
								data,
								liveMetrics
							}
						: { algorithm: 'decision-tree-regressor', data, liveMetrics }
				).result;
			};
			expect(await fit(true)).toEqual(await fit(false));
		}
	});
});

describe('chunked Naive Bayes', () => {
	const input = (rows: number) => ({
		sampleCount: rows,
		featureCount: 2,
		targetCount: 1,
		batches: (async function* () {
			yield {
				rowCount: rows,
				features: Float64Array.from({ length: rows * 2 }, (_, index) => (index % 11) / 10),
				targets: Float64Array.from({ length: rows }, (_, index) => index % 2)
			};
		})()
	});
	test('uses ordered bounded chunks and preserves state with live on and off', async () => {
		for (const algorithm of ['gaussian-nb', 'multinomial-nb', 'bernoulli-nb'] as const)
			for (const rows of [64, 150]) {
				const fit = async (liveMetrics: boolean) => {
					const push = spyOn(TrainingEventStream.prototype, 'push');
					let clock = 0;
					const now = spyOn(performance, 'now').mockImplementation(() => (clock += 100));
					try {
						const run = createTrainingEngine().train({
							algorithm,
							classLabels: [0, 1],
							data: input(rows),
							liveMetrics
						});
						const result = await run.result;
						const completed = push.mock.calls
							.map((call) => call[0])
							.filter(
								(event) => event.type === 'progress' && event.phase === 'training'
							)
							.map((event) => (event.type === 'progress' ? event.completed : 0));
						return { result, completed };
					} finally {
						push.mockRestore();
						now.mockRestore();
					}
				};
				const off = await fit(false),
					on = await fit(true);
				expect(on.result).toEqual(off.result);
				expect(on.completed).toEqual(rows === 150 ? [64, 128, 150] : [64]);
			}
	});
	test('cancels between chunks before dispatching later work', async () => {
		const controller = new AbortController();
		const original = TrainingEventStream.prototype.push;
		const push = spyOn(TrainingEventStream.prototype, 'push').mockImplementation(
			function (event) {
				original.call(this, event);
				if (
					event.type === 'progress' &&
					event.phase === 'training' &&
					event.completed === 64
				)
					controller.abort();
			}
		);
		const map = spyOn(WorkerPool.prototype, 'map');
		let clock = 0;
		const now = spyOn(performance, 'now').mockImplementation(() => (clock += 100));
		try {
			const run = createTrainingEngine().train(
				{ algorithm: 'gaussian-nb', classLabels: [0, 1], data: input(150) },
				{ signal: controller.signal }
			);
			await expect(run.result).rejects.toMatchObject({ name: 'AbortError' });
			expect(
				map.mock.calls.filter((call) =>
					call[1].some((task) => task.kind === 'naive-bayes-stats')
				)
			).toHaveLength(1);
		} finally {
			push.mockRestore();
			map.mockRestore();
			now.mockRestore();
		}
	});
	test('retains prediction under a large translation with stable Gaussian variances', async () => {
		const offset = 1e9;
		const data = {
			sampleCount: 4,
			featureCount: 1,
			targetCount: 1,
			batches: (async function* () {
				yield {
					rowCount: 4,
					features: new Float64Array([offset - 2, offset + 2, offset - 1, offset + 1]),
					targets: new Float64Array([0, 0, 1, 1])
				};
			})()
		};
		const request = {
			algorithm: 'gaussian-nb' as const,
			classLabels: [0, 1],
			data,
			options: { varSmoothing: 0 }
		};
		const result = await createTrainingEngine().train(request).result;
		if (result.algorithm !== 'gaussian-nb') throw Error('Unexpected result');
		const variances = result.modelState.variance as number[][];
		expect(variances[0]![0]).toBeCloseTo(4, 12);
		expect(variances[1]![0]).toBeCloseTo(1, 12);
		const model = await hydrateTrainingResult(request, result);
		expect(model.predict([[offset]])).toEqual([1]);
	});
	test('matches unchunked discrete sufficient statistics and uneven shard counts', async () => {
		for (const algorithm of ['bernoulli-nb', 'multinomial-nb'] as const) {
			const rows = 150,
				features = Float64Array.from({ length: rows * 2 }, (_, index) => (index % 11) / 10),
				targets = Float64Array.from({ length: rows }, (_, index) => index % 2);
			const reference = executeWorkerTask({
				kind: 'naive-bayes-stats',
				algorithm,
				features,
				targets,
				rows,
				columns: 2,
				classCount: 2,
				classOrder: new Uint32Array([0, 1]),
				binarize: algorithm === 'bernoulli-nb' ? 0 : null
			});
			const result = await createTrainingEngine().train({
				algorithm,
				classLabels: [0, 1],
				data: input(rows)
			}).result;
			if (result.algorithm !== algorithm) throw Error('Unexpected result');
			const counts = result.modelState.featureCounts as number[][];
			const logs = result.modelState.featureLogProb as number[][];
			for (let cls = 0; cls < 2; cls++)
				for (let col = 0; col < 2; col++) {
					const count = reference[2 + cls * 2 + col]!;
					if (algorithm === 'bernoulli-nb') expect(counts[cls]![col]).toBe(count);
					else expect(Math.abs(counts[cls]![col]! - count)).toBeLessThan(1e-12);
					const denominator =
						algorithm === 'bernoulli-nb'
							? reference[cls]! + 2
							: reference[2 + cls * 2]! + reference[3 + cls * 2]! + 2;
					expect(
						Math.abs(logs[cls]![col]! - Math.log((count + 1) / denominator))
					).toBeLessThan(1e-12);
				}
		}
		const map = spyOn(WorkerPool.prototype, 'map');
		try {
			await createTrainingEngine().train({
				algorithm: 'gaussian-nb',
				classLabels: [0, 1],
				data: input(33001)
			}).result;
			const rounds = map.mock.calls
				.map((call) => call[1])
				.filter((tasks) => tasks.some((task) => task.kind === 'naive-bayes-stats'));
			expect(rounds.length).toBe(32);
			expect(rounds[0]!.length).toBeGreaterThan(1);
			expect(
				rounds
					.at(-1)!
					.reduce(
						(sum, task) => sum + (task.kind === 'naive-bayes-stats' ? task.rows : 0),
						0
					)
			).toBe(1009);
		} finally {
			map.mockRestore();
		}
	});
});

describe('prequential Naive Bayes diagnostics', () => {
	const fit = async (
		algorithm: 'gaussian-nb' | 'bernoulli-nb' | 'multinomial-nb',
		features: Float64Array,
		targets: Float64Array,
		columns: number,
		options: { alpha?: number; forceAlpha?: boolean; classPrior?: ClassPrior } = {},
		classLabels: readonly (string | number)[] = [0, 1, 2]
	) => {
		const push = spyOn(TrainingEventStream.prototype, 'push');
		let clock = 0;
		const now = spyOn(performance, 'now').mockImplementation(() => (clock += 100));
		try {
			const data = {
				sampleCount: targets.length,
				featureCount: columns,
				targetCount: 1,
				batches: (async function* () {
					yield { rowCount: targets.length, features, targets };
				})()
			};
			const request =
				algorithm === 'gaussian-nb'
					? { algorithm, classLabels, data, liveMetrics: true }
					: { algorithm, classLabels, data, liveMetrics: true, options };
			const result = await createTrainingEngine().train(request).result;
			const events = push.mock.calls
				.map((call) => call[0])
				.filter((event) => event.type === 'progress' && event.phase === 'training');
			return { result, events };
		} finally {
			push.mockRestore();
			now.mockRestore();
		}
	};

	test('uses a resolved label-keyed prior for each prequential score', async () => {
		const targets = Float64Array.from({ length: 192 }, (_, row) => row % 2);
		const features = Float64Array.from({ length: 192 * 2 }, (_, index) =>
			Number(index % 2 === targets[Math.floor(index / 2)])
		);
		const metrics = async (classPrior?: ClassPrior) => {
			const { events } = await fit(
				'multinomial-nb',
				features.slice(),
				targets.slice(),
				2,
				classPrior === undefined ? {} : { classPrior },
				['a', 'b']
			);
			return events.flatMap((event) =>
				event.type === 'progress' &&
				event.metrics &&
				'prequentialCrossEntropy' in event.metrics
					? [event.metrics.prequentialCrossEntropy]
					: []
			);
		};
		const array = await metrics([0.2, 0.8]);
		expect(array.length).toBeGreaterThan(0);
		expect(await metrics({ b: 0.8, a: 0.2 })).toEqual(array);
		expect(await metrics()).not.toEqual(array);
	});
	test('matches hand-derived three-chunk Bernoulli and Multinomial scores', async () => {
		const targets = Float64Array.from({ length: 192 }, (_, row) => row % 2);
		for (const algorithm of ['bernoulli-nb', 'multinomial-nb'] as const) {
			const columns = algorithm === 'bernoulli-nb' ? 1 : 2;
			const features = Float64Array.from({ length: 192 * columns }, (_, index) =>
				columns === 1
					? targets[index]!
					: Number(index % 2 === targets[Math.floor(index / 2)])
			);
			const { result, events } = await fit(algorithm, features, targets, columns, {
				alpha: 1
			});
			if (result.algorithm !== algorithm) throw Error('Unexpected result');
			expect(result.modelState.classes).toEqual([0, 1]);
			const final = events.at(-1);
			if (final?.type !== 'progress' || !final.metrics || !('scoredSamples' in final.metrics))
				throw Error('Missing score');
			expect(final.metrics.scoredSamples).toBe(128);
			const expected = (Math.log(33 / 34) + Math.log(65 / 66)) / 2;
			if (algorithm === 'bernoulli-nb' && 'prequentialLogLikelihood' in final.metrics)
				expect(final.metrics.prequentialLogLikelihood).toBeCloseTo(expected, 12);
			else if ('prequentialCrossEntropy' in final.metrics)
				expect(final.metrics.prequentialCrossEntropy).toBeCloseTo(-expected, 12);
			else throw Error('Missing mean');
			const first = events[0];
			expect(
				first?.type === 'progress' && first.metrics && 'scoredSamples' in first.metrics
			).toBeFalsy();
		}
	});
	test('excludes newly observed classes, then counts them once eligible', async () => {
		const targets = Float64Array.from({ length: 192 }, (_, row) => (row < 64 ? 0 : 1));
		const { events } = await fit('bernoulli-nb', new Float64Array(192).fill(1), targets, 1);
		const second = events.find((event) => event.type === 'progress' && event.completed === 128);
		const final = events.at(-1);
		if (
			second?.type !== 'progress' ||
			!second.metrics ||
			!('scoredSamples' in second.metrics) ||
			final?.type !== 'progress' ||
			!final.metrics ||
			!('scoredSamples' in final.metrics)
		)
			throw Error('Missing counts');
		expect(second.metrics.scoredSamples).toBe(0);
		expect(final.metrics.scoredSamples).toBe(64);
	});
	test('keeps eligible count but omits an impossible cumulative mean', async () => {
		const targets = Float64Array.from({ length: 192 }, (_, row) => row % 2);
		const features = Float64Array.from({ length: 192 }, (_, row) =>
			row < 64 ? targets[row]! : 1 - targets[row]!
		);
		const { events } = await fit('bernoulli-nb', features, targets, 1, {
			alpha: 0,
			forceAlpha: true
		});
		const final = events.at(-1);
		if (final?.type !== 'progress' || !final.metrics || !('scoredSamples' in final.metrics))
			throw Error('Missing count');
		expect(final.metrics.scoredSamples).toBe(128);
		expect('prequentialLogLikelihood' in final.metrics).toBe(false);
	});
	test('reports Gaussian constant variance and excludes a first-chunk change', async () => {
		const targets = Float64Array.from({ length: 150 }, (_, row) => row % 2);
		const { events } = await fit('gaussian-nb', new Float64Array(150).fill(7), targets, 1);
		const first = events[0],
			final = events.at(-1);
		if (
			first?.type !== 'progress' ||
			!first.metrics ||
			!('zeroVarianceCount' in first.metrics) ||
			final?.type !== 'progress' ||
			!final.metrics ||
			!('varianceChange' in final.metrics)
		)
			throw Error('Missing variance diagnostic');
		expect(first.metrics.zeroVarianceCount).toBe(2);
		expect('varianceChange' in first.metrics).toBe(false);
		expect(final.metrics.varianceChange).toBe(0);
	});
	test('measures Gaussian variance change against the previous chunk', async () => {
		const targets = Float64Array.from({ length: 128 }, (_, row) => row % 2);
		const features = Float64Array.from({ length: 128 }, (_, row) =>
			row < 64 ? 0 : 2 * (Math.floor(row / 2) % 2)
		);
		const { events } = await fit('gaussian-nb', features, targets, 1);
		const final = events.at(-1);
		if (final?.type !== 'progress' || !final.metrics || !('varianceChange' in final.metrics))
			throw Error('Missing change');
		expect(final.metrics.varianceChange).toBeCloseTo(Math.SQRT2 * 0.75, 12);
		expect(final.metrics.zeroVarianceCount).toBe(0);
	});
	test('never sends scoring payloads when disabled and emits no prequential keys for one chunk', async () => {
		const map = spyOn(WorkerPool.prototype, 'map');
		try {
			for (const liveMetrics of [false, true]) {
				map.mockClear();
				const targets = Float64Array.from({ length: 64 }, (_, row) => row % 2);
				const data = {
					sampleCount: 64,
					featureCount: 1,
					targetCount: 1,
					batches: (async function* () {
						yield { rowCount: 64, features: new Float64Array(64), targets };
					})()
				};
				const run = createTrainingEngine().train({
					algorithm: 'bernoulli-nb',
					classLabels: [0, 1],
					data,
					liveMetrics
				});
				const events: import('./types').TrainingEvent[] = [];
				const collecting = (async () => {
					for await (const event of run.events) events.push(event);
				})();
				await run.result;
				await collecting;
				const tasks = map.mock.calls
					.flatMap((call) => call[1])
					.filter((task) => task.kind === 'naive-bayes-stats');
				expect(
					tasks.every(
						(task) => task.kind === 'naive-bayes-stats' && task.scoring === undefined
					)
				).toBe(true);
				expect(
					events.every(
						(event) =>
							event.type !== 'progress' ||
							!event.metrics ||
							!('scoredSamples' in event.metrics)
					)
				).toBe(true);
			}
		} finally {
			map.mockRestore();
		}
	});
	test('preserves discrete state and predictions over zero-smoothing and prior settings', async () => {
		const rows = 130;
		const targets = Float64Array.from({ length: rows }, (_, row) => row % 2);
		const features = Float64Array.from({ length: rows * 2 }, (_, index) =>
			Number(index % 5 === 0)
		);
		for (const algorithm of ['bernoulli-nb', 'multinomial-nb'] as const)
			for (const options of [
				{ alpha: 0, forceAlpha: true },
				{ alpha: 0, forceAlpha: false, fitPrior: false },
				{ alpha: 1, classPrior: [1, 0] },
				{ alpha: 1, classPrior: [2, 4] }
			]) {
				const fit = async (liveMetrics: boolean) => {
					const data = {
						sampleCount: rows,
						featureCount: 2,
						targetCount: 1,
						batches: (async function* () {
							yield {
								rowCount: rows,
								features: features.slice(),
								targets: targets.slice()
							};
						})()
					};
					const request = { algorithm, classLabels: [0, 1], data, options, liveMetrics };
					const result = await createTrainingEngine().train(request).result;
					const model = await hydrateTrainingResult(request, result);
					return {
						result,
						prediction: model.predict([
							[0, 0],
							[1, 0]
						])
					};
				};
				expect(await fit(true)).toEqual(await fit(false));
			}
	});

	test('rejects all-zero discrete priors before reading training data', async () => {
		const rows = 130;
		const targets = Float64Array.from({ length: rows }, (_, row) => row % 2);
		const features = Float64Array.from({ length: rows * 2 }, (_, index) =>
			Number(index % 5 === 0)
		);
		let reads = 0;
		for (const algorithm of ['bernoulli-nb', 'multinomial-nb'] as const) {
			const data = {
				sampleCount: rows,
				featureCount: 2,
				targetCount: 1,
				batches: (async function* () {
					reads += 1;
					yield { rowCount: rows, features, targets };
				})()
			};
			await expect(
				createTrainingEngine().train({
					algorithm,
					classLabels: [0, 1],
					data,
					options: { alpha: 1, classPrior: [0, 0] }
				}).result
			).rejects.toMatchObject({
				name: 'TrainingError',
				code: 'invalid-request',
				message:
					'classPrior must contain at least one positive value for the observed classes.'
			});
		}
		expect(reads).toBe(0);
	});
});

describe('Naive Bayes fit prior options', () => {
	function dataFor(features: Float64Array, targets: Float64Array, columns = 1): TrainingData {
		return {
			sampleCount: targets.length,
			featureCount: columns,
			targetCount: 1,
			batches: (async function* () {
				yield { rowCount: targets.length, features, targets };
			})()
		};
	}

	test('fits the same Gaussian worker state from the primary record and positional alias', async () => {
		const request = {
			algorithm: 'gaussian-nb' as const,
			classLabels: ['a', 'b'],
			data: dataFor(Float64Array.of(0, 1, 100, 101), Float64Array.of(0, 0, 1, 1))
		};
		const primary = { ...request, options: { classPrior: { a: 1, b: 0 } } };
		const priorResult = await createTrainingEngine().train(primary).result;
		const aliasResult = await createTrainingEngine().train({
			...request,
			data: dataFor(Float64Array.of(0, 1, 100, 101), Float64Array.of(0, 0, 1, 1)),
			options: { priors: [1, 0] }
		}).result;
		if (priorResult.algorithm !== 'gaussian-nb' || aliasResult.algorithm !== 'gaussian-nb')
			throw new Error('Expected Gaussian worker results.');
		const { params: primaryParams, ...primaryState } = priorResult.modelState;
		const { params: aliasParams, ...aliasState } = aliasResult.modelState;
		expect(primaryState).toEqual(aliasState);
		expect(primaryState.classPriors).toEqual([1, 0]);
		expect(primaryParams).toEqual(primary.options);
		expect(aliasParams).toEqual({ priors: [1, 0] });
		const fitted = await hydrateTrainingResult(primary, priorResult);
		expect(fitted.predict([[100]])).toEqual(['a']);
		expect(fitted.predictProba([[100]]).toArray()).toEqual([[1, 0]]);
		expect(fitted.predictLogProba([[100]]).iget(1)).toBe(-Infinity);
		expect(fitted.unsupportedRows([[100]])).toEqual(Uint8Array.of(0));
	});

	test('stores exact zero log priors from arrays and records in MultinomialNB', async () => {
		for (const classPrior of [[1, 0], { b: 0, a: 1 }, null]) {
			const { model } = await createTrainingClient().train({
				algorithm: 'multinomial-nb',
				classLabels: ['a', 'b'],
				data: dataFor(Float64Array.of(1, 2, 1, 3), Float64Array.of(0, 1, 0, 1)),
				options: { classPrior }
			}).result;
			const priors = model.classLogPrior_!;
			if (classPrior === null)
				expect(
					Math.exp(Number(priors.iget(0))) + Math.exp(Number(priors.iget(1)))
				).toBeCloseTo(1, 12);
			else expect(priors.toArray()).toEqual([0, -Infinity]);
		}
	});

	test('reports invalid prior keys and values before a public train call reads data', async () => {
		let reads = 0;
		const invalidOptions = [
			[
				'multinomial-nb',
				{ classPrior: { '0': 1, '1': 1, '7': 1 } },
				'classPrior key "7" does not match a class label.'
			],
			[
				'gaussian-nb',
				{ priors: [0, 0] },
				'priors must contain at least one positive value for the observed classes.'
			],
			[
				'gaussian-nb',
				{ classPrior: [-1, 2] },
				'classPrior must contain only finite non-negative numbers.'
			]
		] as const;
		for (const [algorithm, options, message] of invalidOptions) {
			const data: TrainingData = {
				sampleCount: 4,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {
					reads++;
					yield {
						rowCount: 4,
						features: Float64Array.of(1, 2, 1, 3),
						targets: Float64Array.of(0, 1, 0, 1)
					};
				})()
			};
			await expect(
				createTrainingClient().train({ algorithm, classLabels: [0, 1], data, options })
					.result
			).rejects.toMatchObject({ name: 'TrainingError', code: 'invalid-request', message });
		}
		expect(reads).toBe(0);
	});

	test('accepts both typed Gaussian prior domains and keeps the estimator option key whitelist', () => {
		const prior = { kind: 'categorical', values: [{ a: 0.5, b: 0.5 }, [0.9, 0.1]] } as const;
		const gaussian: TuningSearchSpace<'gaussian-nb'> = { classPrior: prior, priors: prior };
		const multinomial: TuningSearchSpace<'multinomial-nb'> = { classPrior: prior };
		expect(gaussian.classPrior).toEqual(multinomial.classPrior);
		const request = {
			algorithm: 'gaussian-nb' as const,
			classLabels: ['a', 'b'],
			data: dataFor(Float64Array.of(0, 1), Float64Array.of(0, 1))
		};
		expect(() =>
			validateMetadata({ ...request, options: { classPrior: { a: 1, b: 0 } } })
		).not.toThrow();
		expect(() =>
			validateMetadata({ ...request, options: { unknownPrior: [1, 0] } as never })
		).toThrow('unknownPrior');
	});
});

(Bun.env.WEB_ML_NB_BENCHMARK === '1' ? test : test.skip)(
	'measures a seeded 200000 by 50 Gaussian worker fit',
	async () => {
		const rows = 200000,
			columns = 50;
		let seed = 12345;
		const features = new Float64Array(rows * columns);
		for (let i = 0; i < features.length; i++) {
			seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
			features[i] = seed / 4294967296;
		}
		const targets = Float64Array.from({ length: rows }, (_, row) => row % 2);
		const data = {
			sampleCount: rows,
			featureCount: columns,
			targetCount: 1,
			batches: (async function* () {
				yield { rowCount: rows, features, targets };
			})()
		};
		const started = performance.now();
		const result = await createTrainingEngine().train({
			algorithm: 'gaussian-nb',
			classLabels: [0, 1],
			data
		}).result;
		console.log('Seeded Gaussian 200000x50 end-to-end ms:', performance.now() - started);
		expect(result.algorithm).toBe('gaussian-nb');
	},
	120000
);

describe('worker neighbour index integration', () => {
	test('emits final index counts and preserves on/off fitted state', async () => {
		const rows = 40,
			features = Float64Array.from({ length: rows }, (_, row) => row * 2),
			targets = Float64Array.from({ length: rows }, (_, row) => row);
		const fit = async (liveMetrics: boolean, algorithm: 'brute' | 'kd_tree') => {
			const data = {
				sampleCount: rows,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {
					yield { rowCount: rows, features: features.slice(), targets: targets.slice() };
				})()
			};
			const push = spyOn(TrainingEventStream.prototype, 'push');
			try {
				const result = await createTrainingEngine().train({
					algorithm: 'k-neighbors-regressor',
					data,
					liveMetrics,
					options: { algorithm, leafSize: 2, nNeighbors: 1, metric: 'euclidean' }
				}).result;
				return { result, events: push.mock.calls.map((call) => call[0]) };
			} finally {
				push.mockRestore();
			}
		};
		const on = await fit(true, 'kd_tree'),
			off = await fit(false, 'kd_tree'),
			brute = await fit(true, 'brute');
		expect(on.result).toEqual(off.result);
		const final = on.events.findLast(
			(event) => event.type === 'progress' && event.metrics && 'indexNodes' in event.metrics
		);
		if (final?.type !== 'progress' || !final.metrics || !('indexNodes' in final.metrics))
			throw Error('Missing index progress');
		expect(final.completed).toBe(rows);
		expect(final.total).toBe(rows);
		expect(final.metrics.indexDepth).toBe(4);
		expect(final.metrics.indexNodes).toBe(31);
		expect(final.metrics.indexLeaves).toBe(16);
		expect(
			off.events.every(
				(event) =>
					event.type !== 'progress' || !event.metrics || !('indexNodes' in event.metrics)
			)
		).toBe(true);
		expect(
			brute.events.every(
				(event) =>
					event.type !== 'progress' || !event.metrics || !('indexNodes' in event.metrics)
			)
		).toBe(true);
	});
	test('cancels an active index build through the worker path', async () => {
		const rows = 100000,
			controller = new AbortController();
		const data = {
			sampleCount: rows,
			featureCount: 1,
			targetCount: 1,
			batches: (async function* () {
				yield {
					rowCount: rows,
					features: Float64Array.from({ length: rows }, (_, row) => row),
					targets: new Float64Array(rows)
				};
			})()
		};
		const original = TrainingEventStream.prototype.push;
		const spy = spyOn(TrainingEventStream.prototype, 'push').mockImplementation(
			function (event) {
				original.call(this, event);
				if (
					event.type === 'progress' &&
					event.phase === 'training' &&
					event.metrics &&
					'indexNodes' in event.metrics
				)
					controller.abort();
			}
		);
		try {
			const run = createTrainingEngine().train(
				{
					algorithm: 'k-neighbors-regressor',
					data,
					liveMetrics: true,
					options: { algorithm: 'kd_tree', leafSize: 1, nNeighbors: 1 }
				},
				{ signal: controller.signal }
			);
			await expect(run.result).rejects.toMatchObject({ name: 'AbortError' });
		} finally {
			spy.mockRestore();
		}
	}, 15000);
	test('rejects invalid index options and unsafe sizes before allocation', () => {
		const data = {
			sampleCount: 10,
			featureCount: 1,
			targetCount: 1,
			batches: (async function* () {})()
		};
		for (const leafSize of [0, 2.5, Infinity, NaN])
			expect(() =>
				validateMetadata({
					algorithm: 'k-neighbors-regressor',
					data,
					options: { nNeighbors: 1, leafSize }
				})
			).toThrow();
		expect(() =>
			validateMetadata({
				algorithm: 'k-neighbors-regressor',
				data,
				options: { nNeighbors: 1, algorithm: 'auto' }
			} as unknown as import('./types').TrainingRequest)
		).toThrow();
		expect(() =>
			validateMetadata({
				algorithm: 'k-neighbors-regressor',
				data: { ...data, sampleCount: 0xffffffff, featureCount: 100000000 },
				options: { nNeighbors: 1, algorithm: 'ball_tree', leafSize: 1 }
			})
		).toThrow();
	});
	test('accounts for tree scratch in tuning admission before consuming data', async () => {
		let consumed = false;
		const data = {
			sampleCount: 10000,
			featureCount: 3,
			targetCount: 1,
			batches: (async function* () {
				consumed = true;
				yield {
					rowCount: 10000,
					features: new Float64Array(30000),
					targets: new Float64Array(10000)
				};
			})()
		};
		const run = createTrainingEngine().train({
			algorithm: 'hyperparameter-tuning',
			targetAlgorithm: 'k-neighbors-regressor',
			data,
			trainingSampleCount: 9000,
			validationSampleCount: 1000,
			memoryBudgetBytes: 2000000,
			baseOptions: { nNeighbors: 1, algorithm: 'ball_tree', leafSize: 1 },
			searchSpace: { leafSize: { kind: 'categorical', values: [1] } },
			scoring: 'r2',
			strategy: { kind: 'random-search', nTrials: 1 }
		});
		await expect(run.result).rejects.toMatchObject({ code: 'wasm-out-of-memory' });
		expect(consumed).toBe(false);
	});
});

describe('worker LIBSVM diagnostics', () => {
	test('reports observed-class pair totals and no live keys when disabled', async () => {
		const rows = 90;
		const features = Float64Array.from({ length: rows }, (_, i) => Math.sin(i * 1.7));
		const targets = Float64Array.from({ length: rows }, (_, i) => i % 3);
		const fit = async (liveMetrics: boolean) => {
			const data = {
				sampleCount: rows,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {
					yield { rowCount: rows, features: features.slice(), targets: targets.slice() };
				})()
			};
			const push = spyOn(TrainingEventStream.prototype, 'push');
			try {
				const result = await createTrainingEngine().train({
					algorithm: 'support-vector-classifier',
					classLabels: [0, 1, 2, 3],
					data,
					options: { kernel: 'rbf', probability: true },
					liveMetrics
				}).result;
				return { result, events: push.mock.calls.map((call) => call[0]) };
			} finally {
				push.mockRestore();
			}
		};
		const on = await fit(true);
		const snapshots = on.events.filter(
			(event) =>
				event.type === 'progress' && event.metrics && 'solverIterations' in event.metrics
		);
		expect(
			snapshots.some(
				(event) =>
					event.type === 'progress' &&
					event.metrics &&
					'calibrating' in event.metrics &&
					event.metrics.calibrating === 1
			)
		).toBe(true);
		expect(
			snapshots
				.filter(
					(event) =>
						event.type === 'progress' &&
						event.metrics &&
						'calibrating' in event.metrics &&
						event.metrics.calibrating === 0
				)
				.map((event) => event.type === 'progress' && event.completed)
		).toEqual([1, 2, 3]);
		expect(snapshots.every((event) => event.type === 'progress' && event.total === 3)).toBe(
			true
		);
		const off = await fit(false);
		expect(off.events.every((event) => event.type !== 'progress' || !event.metrics)).toBe(true);
	});
});

describe('fit timing boundaries', () => {
	it('excludes setup and validation while including MLP preparation', async () => {
		let clock = 0;
		setTimingTestSeam({
			now: () => clock,
			stage: (name) => {
				clock +=
					(
						{
							ingestion: 100,
							'initial-pool': 200,
							'dispatch-preparation': 3,
							'mlp-preparation': 5,
							finalization: 400,
							validation: 500
						} as Record<string, number>
					)[name] ?? 0;
			}
		});
		try {
			const batches = async function* () {
				yield {
					rowCount: 4,
					features: new Float64Array([0, 1, 2, 3]),
					targets: new Float64Array([0, 1, 2, 3])
				};
			};
			const run = createTrainingEngine().train({
				algorithm: 'mlp-regressor',
				options: { hiddenLayerSizes: [2], maxIter: 1, randomState: 1 },
				data: { sampleCount: 4, featureCount: 1, targetCount: 1, batches: batches() },
				validation: {
					data: { sampleCount: 4, featureCount: 1, targetCount: 1, batches: batches() }
				}
			});
			const metrics = await run.trainingMetrics;
			expect(metrics.fitDurationMs).toBe(8);
			expect(metrics.durationMs).toBe(1208);
		} finally {
			setTimingTestSeam();
		}
	});

	it('sums PCA and estimator calls while excluding interstage work', async () => {
		let clock = 0;
		setTimingTestSeam({
			now: () => clock,
			stage: (name) => {
				clock +=
					(
						{
							ingestion: 100,
							'pca-pool-and-shards': 200,
							'pca-fit': 2,
							'pca-transform': 3,
							'pca-assembly': 5,
							'estimator-metadata-and-shards': 400,
							'estimator-pool': 800,
							'projection-handoff': 1600,
							'estimator-fit': 7
						} as Record<string, number>
					)[name] ?? 0;
			}
		});
		try {
			const batches = async function* () {
				yield {
					rowCount: 4,
					features: new Float64Array([0, 0, 1, 1, 2, 2, 3, 3]),
					targets: new Float64Array([0, 1, 2, 3])
				};
			};
			const run = createTrainingEngine().train({
				algorithm: 'pca-pipeline',
				pcaOptions: { nComponents: 1 },
				estimator: { algorithm: 'linear-regression' },
				data: { sampleCount: 4, featureCount: 2, targetCount: 1, batches: batches() }
			});
			const metrics = await run.trainingMetrics;
			expect(metrics.fitDurationMs).toBe(17);
			expect(metrics.durationMs).toBe(3117);
		} finally {
			setTimingTestSeam();
		}
	});
});

describe('multinomial logistic worker fits', () => {
	const classLabels = ['a', 'b', 'c'] as const;
	const columns = 2;
	const centres = [
		[2, 0],
		[-1, 1.7],
		[-1, -1.7]
	] as const;
	const random = (() => {
		let seed = 987654;
		return () => {
			seed = (seed + 0x6d2b79f5) | 0;
			let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
			t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
			return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
		};
	})();
	const gaussian = () =>
		Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
	const rowsTotal = 90;
	const fixtureLabels = Array.from({ length: rowsTotal }, (_, row) => row % 3);
	const fixtureFeatures = fixtureLabels.flatMap((label) => [
		centres[label]![0] + 1.4 * gaussian(),
		centres[label]![1] + 1.4 * gaussian()
	]);
	type Fixture = { features: number[]; labels: number[] };
	const fixture: Fixture = { features: fixtureFeatures, labels: fixtureLabels };

	const dataOf = (source: Fixture, onConsume?: () => void): TrainingData => ({
		sampleCount: source.labels.length,
		featureCount: columns,
		targetCount: 1,
		batches: (async function* () {
			onConsume?.();
			yield {
				rowCount: source.labels.length,
				features: new Float64Array(source.features),
				targets: new Float64Array(source.labels)
			};
		})()
	});
	/** Seeded Gaussian blobs: label `row % centres.length`, isotropic `spread`. */
	const gaussianClassFixture = (
		seed: number,
		rows: number,
		blobCentres: readonly (readonly [number, number])[],
		spread: number
	): Fixture => {
		let state = seed;
		const uniform = () => {
			state = (state + 0x6d2b79f5) | 0;
			let t = Math.imul(state ^ (state >>> 15), 1 | state);
			t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
			return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
		};
		const normal = () =>
			Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform());
		const labels = Array.from({ length: rows }, (_, row) => row % blobCentres.length);
		const features = labels.flatMap((label) => [
			blobCentres[label]![0] + spread * normal(),
			blobCentres[label]![1] + spread * normal()
		]);
		return { features, labels };
	};
	const fit = async (
		options: Record<string, unknown>,
		source: Fixture = fixture,
		extra: Record<string, unknown> = {}
	) => {
		const run = createTrainingEngine().train({
			algorithm: 'logistic-regression',
			classLabels,
			data: dataOf(source),
			options,
			...extra
		} as never);
		const events: import('./types').TrainingEvent[] = [];
		const collecting = (async () => {
			for await (const event of run.events) events.push(event);
		})();
		const result = await run.result;
		await collecting;
		if (result.algorithm !== 'logistic-regression') throw new Error('Unexpected result');
		return {
			events,
			history: result.history,
			coefficients: Array.from(result.coefficients.data),
			shape: [...result.coefficients.shape],
			intercepts: result.intercepts ? Array.from(result.intercepts.data) : [],
			result
		};
	};
	describe('L-BFGS tight tolerance', () => {
		const maxDifference = (left: number[], right: number[]) =>
			Math.max(...left.map((value, index) => Math.abs(value - right[index]!)));
		for (const multiClass of ['ovr', 'multinomial'] as const) {
			test(`converges with penalty none at tight tol (${multiClass})`, async () => {
				const base = { solver: 'lbfgs', penalty: 'none', maxIter: 1000, multiClass };
				const loose = await fit({ ...base, tol: 1e-8 });
				for (const tol of [1e-12, 1e-9]) {
					const tight = await fit({ ...base, tol });
					expect(tight.history.length).toBeLessThanOrEqual(200);
					expect(maxDifference(tight.coefficients, loose.coefficients)).toBeLessThan(
						1e-6
					);
					expect(maxDifference(tight.intercepts, loose.intercepts)).toBeLessThan(1e-6);
				}
			});
			test(`converges with penalty l2 at tol 1e-9 (${multiClass})`, async () => {
				const source = gaussianClassFixture(
					31337,
					300,
					[
						[2, 0],
						[-1, 1.7],
						[-1, -1.7]
					],
					2.0
				);
				const tight = await fit(
					{ solver: 'lbfgs', penalty: 'l2', C: 1, tol: 1e-9, maxIter: 1000, multiClass },
					source
				);
				expect(tight.history.length).toBeLessThanOrEqual(200);
			});
		}
		test('converges on a binary l2 fit at tol 1e-12', async () => {
			const source = gaussianClassFixture(
				777,
				400,
				[
					[1, 0],
					[-1, 0.5]
				],
				2.5
			);
			const tight = await fit(
				{ solver: 'lbfgs', penalty: 'l2', C: 1, tol: 1e-12, maxIter: 1000 },
				source,
				{ classLabels: ['a', 'b'] }
			);
			expect(tight.history.length).toBeLessThanOrEqual(200);
		});
	});

	/** Independent objective `J` for unweighted data. */
	const objective = (
		fitted: { coefficients: number[]; intercepts: number[] },
		source: Fixture,
		l2Rate: number,
		l1Rate: number,
		weightOf: (label: number) => number = () => 1
	) => {
		let total = 0;
		let loss = 0;
		for (let row = 0; row < source.labels.length; row++) {
			const logits = [0, 1, 2].map(
				(k) =>
					fitted.intercepts[k]! +
					fitted.coefficients[k * columns]! * source.features[row * columns]! +
					fitted.coefficients[k * columns + 1]! * source.features[row * columns + 1]!
			);
			const peak = Math.max(...logits);
			const logSum = peak + Math.log(logits.reduce((sum, z) => sum + Math.exp(z - peak), 0));
			const weight = weightOf(source.labels[row]!);
			total += weight;
			loss += weight * (logSum - logits[source.labels[row]!]!);
		}
		let squares = 0;
		let magnitudes = 0;
		for (const value of fitted.coefficients) {
			squares += value * value;
			magnitudes += Math.abs(value);
		}
		return loss / total + 0.5 * l2Rate * squares + l1Rate * magnitudes;
	};
	const sumColumns = (coefficients: number[]) =>
		Array.from({ length: columns }, (_, j) =>
			[0, 1, 2].reduce((sum, k) => sum + coefficients[k * columns + j]!, 0)
		);
	const maxDifference = (left: number[], right: number[]) =>
		Math.max(...left.map((value, index) => Math.abs(value - right[index]!)));

	const solverPenalties = [
		...(['sgd', 'adam', 'coordinate_descent'] as const).flatMap((solver) =>
			(['none', 'l1', 'l2', 'elasticnet'] as const).map(
				(penalty) => [solver, penalty] as const
			)
		),
		['lbfgs', 'none'] as const,
		['lbfgs', 'l2'] as const
	];
	for (const [solver, penalty] of solverPenalties)
		test(`fits K = 3 with ${solver} and ${penalty} in canonical form`, async () => {
			const learningRate = solver === 'sgd' ? { learningRate: 0.05 } : {};
			const fitted = await fit({
				multiClass: 'multinomial',
				solver,
				penalty,
				C: 2,
				maxIter: 60,
				...learningRate
			});
			expect(fitted.shape).toEqual([3, columns]);
			expect(fitted.intercepts).toHaveLength(3);
			expect(Math.abs(fitted.intercepts.reduce((sum, value) => sum + value, 0))).toBeLessThan(
				1e-12
			);
			if (penalty === 'none' || penalty === 'l2')
				for (const value of sumColumns(fitted.coefficients))
					expect(Math.abs(value)).toBeLessThan(1e-12);
			const model = hydrateTrainingResult(
				{
					algorithm: 'logistic-regression',
					classLabels,
					data: dataOf(fixture),
					options: { multiClass: 'multinomial', solver, penalty }
				} as never,
				fitted.result
			);
			const probabilities = (await model).predictProba(
				Array.from({ length: 5 }, (_, row) => [
					fixture.features[row * 2]!,
					fixture.features[row * 2 + 1]!
				])
			);
			for (let row = 0; row < 5; row++) {
				let total = 0;
				for (let k = 0; k < 3; k++) total += Number(probabilities.get([row, k]));
				expect(Math.abs(total - 1)).toBeLessThan(1e-12);
			}
		}, 60_000);

	test('does not centre L1 coefficients', async () => {
		const skewed: Fixture = {
			features: fixture.features.map((value, index) => (index % 2 === 0 ? value + 1 : value)),
			labels: fixture.labels
		};
		const fitted = await fit(
			{
				multiClass: 'multinomial',
				solver: 'coordinate_descent',
				penalty: 'l1',
				C: 5,
				tol: 1e-9,
				maxIter: 400
			},
			skewed
		);
		expect(Math.max(...sumColumns(fitted.coefficients).map(Math.abs))).toBeGreaterThan(1e-3);
		expect(Math.abs(fitted.intercepts.reduce((sum, value) => sum + value, 0))).toBeLessThan(
			1e-12
		);
	}, 60_000);

	test('L-BFGS, coordinate descent and Adam agree on an L2 fit', async () => {
		const common = { multiClass: 'multinomial', penalty: 'l2', C: 1 };
		const lbfgs = await fit({ ...common, solver: 'lbfgs', tol: 1e-9, maxIter: 500 });
		const sweeps = await fit({
			...common,
			solver: 'coordinate_descent',
			tol: 1e-12,
			maxIter: 3000
		});
		expect(Math.max(...lbfgs.coefficients.map(Math.abs))).toBeGreaterThanOrEqual(0.1);
		expect(maxDifference(lbfgs.coefficients, sweeps.coefficients)).toBeLessThan(1e-5);
		expect(maxDifference(lbfgs.intercepts, sweeps.intercepts)).toBeLessThan(1e-5);
		const adam = await fit({ ...common, solver: 'adam', tol: 0, maxIter: 20000 });
		expect(maxDifference(lbfgs.coefficients, adam.coefficients)).toBeLessThan(1e-2);
	}, 240_000);

	test('class weights act like duplicated rows and balanced uses n / (K * count)', async () => {
		const options = {
			multiClass: 'multinomial',
			solver: 'lbfgs',
			penalty: 'l2',
			C: 1,
			tol: 1e-9,
			maxIter: 800
		};
		const plain = await fit(options);
		const weighted = await fit({ ...options, classWeight: { b: 2 } });
		const duplicated: Fixture = {
			features: [...fixture.features],
			labels: [...fixture.labels]
		};
		fixture.labels.forEach((label, row) => {
			if (label !== 1) return;
			duplicated.features.push(fixture.features[row * 2]!, fixture.features[row * 2 + 1]!);
			duplicated.labels.push(label);
		});
		const repeated = await fit(options, duplicated);
		expect(maxDifference(weighted.coefficients, repeated.coefficients)).toBeLessThan(1e-8);
		expect(maxDifference(weighted.intercepts, repeated.intercepts)).toBeLessThan(1e-8);
		expect(maxDifference(weighted.coefficients, plain.coefficients)).toBeGreaterThan(1e-3);

		const skewed: Fixture = { features: [], labels: [] };
		fixture.labels.forEach((label, row) => {
			if (label === 2 && row % 2 === 0) return;
			skewed.features.push(fixture.features[row * 2]!, fixture.features[row * 2 + 1]!);
			skewed.labels.push(label);
		});
		const counts = [0, 1, 2].map((k) => skewed.labels.filter((label) => label === k).length);
		const unweighted = await fit(options, skewed);
		const balanced = await fit({ ...options, classWeight: 'balanced' }, skewed);
		const explicit = await fit(
			{
				...options,
				classWeight: Object.fromEntries(
					classLabels.map((label, k) => [label, skewed.labels.length / (3 * counts[k]!)])
				)
			},
			skewed
		);
		expect(maxDifference(balanced.coefficients, unweighted.coefficients)).toBeGreaterThan(1e-3);
		expect(maxDifference(balanced.coefficients, explicit.coefficients)).toBeLessThan(1e-8);
	}, 120_000);

	test('reports J as the history and progress loss for L-BFGS', async () => {
		const fitted = await fit(
			{
				multiClass: 'multinomial',
				solver: 'lbfgs',
				penalty: 'none',
				maxIter: 200,
				tol: 1e-8
			},
			fixture,
			{ liveMetrics: true }
		);
		const losses = fitted.history.map((item) => item.loss);
		for (let index = 1; index < losses.length; index++)
			expect(losses[index]!).toBeLessThanOrEqual(losses[index - 1]! + 1e-12);
		expect(Math.abs(losses.at(-1)! - objective(fitted, fixture, 0, 0))).toBeLessThan(1e-10);
		const progress = fitted.events.filter((event) => event.type === 'progress');
		expect(progress.length).toBeGreaterThan(0);
		const withMetrics = progress.filter((event) => event.type === 'progress' && event.metrics);
		const last = withMetrics.at(-1);
		if (last?.type !== 'progress' || !last.metrics) throw new Error('Missing live metrics');
		expect(losses).toContain(last.metrics.loss as number);
		expect('parameterChange' in last.metrics).toBe(true);
		expect('convergence' in last.metrics).toBe(true);

		const regularized = await fit({
			multiClass: 'multinomial',
			solver: 'lbfgs',
			penalty: 'l2',
			C: 1,
			maxIter: 500,
			tol: 1e-9
		});
		expect(
			Math.abs(regularized.history.at(-1)!.loss - objective(regularized, fixture, 1, 0))
		).toBeLessThan(1e-8);
	}, 60_000);

	for (const solver of ['sgd', 'adam'] as const)
		test(`${solver} history loss is J at the pre-update parameters`, async () => {
			const penaltyC = 50;
			const options = (maxIter: number) => ({
				multiClass: 'multinomial',
				solver,
				penalty: 'l1',
				C: penaltyC,
				tol: 0,
				maxIter,
				...(solver === 'sgd' ? { learningRate: 0.2 } : {})
			});
			const l1Rate = 1 / penaltyC;
			const first = await fit(options(1));
			expect(Math.abs(first.history[0]!.loss - Math.log(3))).toBeLessThan(1e-12);
			expect(first.coefficients.some((value) => value !== 0)).toBe(true);
			for (const m of [1, 2]) {
				const longer = await fit(options(m + 1));
				const shorter = await fit(options(m));
				const expected = objective(shorter, fixture, 0, l1Rate);
				expect(Math.abs(longer.history[m]!.loss - expected)).toBeLessThan(1e-10);
				if (m === 1)
					expect(Math.abs(longer.history[1]!.loss - Math.log(3))).toBeGreaterThan(1e-6);
			}
		}, 60_000);

	test('fitIntercept false keeps multinomial intercepts at zero for every solver', async () => {
		for (const solver of ['sgd', 'adam', 'lbfgs', 'coordinate_descent'] as const) {
			const fitted = await fit({
				multiClass: 'multinomial',
				solver,
				penalty: 'l2',
				C: 1,
				maxIter: 40,
				fitIntercept: false,
				...(solver === 'sgd' ? { learningRate: 0.05 } : {})
			});
			expect(fitted.intercepts).toEqual([0, 0, 0]);
			expect(fitted.coefficients.some((value) => value !== 0)).toBe(true);
		}
	}, 60_000);

	test('fitIntercept false keeps one-vs-rest Adam intercepts at zero', async () => {
		for (const regularisation of [{ penalty: 'none' }, { penalty: 'l2', C: 1 }]) {
			const fitted = await fit({
				multiClass: 'ovr',
				solver: 'adam',
				fitIntercept: false,
				maxIter: 200,
				tol: 0,
				...regularisation
			});
			expect(fitted.intercepts).toEqual([0, 0, 0]);
			expect(fitted.coefficients.some((value) => value !== 0)).toBe(true);
		}
	}, 60_000);

	test('two-class fits ignore multiClass', async () => {
		const pair: Fixture = { features: [], labels: [] };
		fixture.labels.forEach((label, row) => {
			if (label === 2) return;
			pair.features.push(fixture.features[row * 2]!, fixture.features[row * 2 + 1]!);
			pair.labels.push(label);
		});
		for (const solver of ['sgd', 'lbfgs'] as const) {
			const fitPair = async (multiClass: string) => {
				const run = createTrainingEngine().train({
					algorithm: 'logistic-regression',
					classLabels: ['a', 'b'],
					data: dataOf(pair),
					options: { multiClass, solver, maxIter: 25, penalty: 'l2' }
				} as never);
				return run.result;
			};
			expect(await fitPair('multinomial')).toEqual(await fitPair('ovr'));
		}
	}, 60_000);

	test('rejects invalid configurations before consuming data', async () => {
		const attempts: Array<Record<string, unknown>> = [
			{ multiClass: 'ovo' },
			{ multiClass: 'multinomial', multiLabel: true },
			{ multiClass: 'multinomial', solver: 'lbfgs', penalty: 'l1' }
		];
		for (const options of attempts) {
			let consumed = false;
			const run = createTrainingEngine().train({
				algorithm: 'logistic-regression',
				classLabels,
				data: dataOf(fixture, () => (consumed = true)),
				options
			} as never);
			await expect(run.result).rejects.toMatchObject({ code: 'invalid-request' });
			expect(consumed).toBe(false);
		}
		const run = createTrainingEngine().train({
			algorithm: 'logistic-regression',
			classLabels,
			data: {
				sampleCount: 2,
				featureCount: 1,
				targetCount: 3,
				batches: (async function* () {
					yield {
						rowCount: 2,
						features: new Float64Array([0, 1]),
						targets: new Float64Array([1, 0, 0, 0, 1, 1])
					};
				})()
			},
			options: { multiClass: 'multinomial', multiLabel: true }
		} as never);
		await expect(run.result).rejects.toThrow(
			"multiClass 'multinomial' cannot be combined with multiLabel: multi-label targets use independent sigmoid outputs."
		);
	});
});

describe('fit observer test seam', () => {
	const rows = 12;
	const source = () => ({
		sampleCount: rows,
		featureCount: 1,
		targetCount: 1,
		batches: (async function* () {
			yield {
				rowCount: rows,
				features: Float64Array.from({ length: rows }, (_, row) => row),
				targets: Float64Array.from({ length: rows }, (_, row) => 2 * row + 1)
			};
		})()
	});
	const pairData = () => ({
		sampleCount: 4,
		featureCount: 2,
		targetCount: 1,
		batches: (async function* () {
			yield {
				rowCount: 4,
				features: new Float64Array([0, 0, 1, 1, 2, 2, 3, 3]),
				targets: new Float64Array([1, 3, 5, 7])
			};
		})()
	});
	const tuningRequest = () => ({
		algorithm: 'hyperparameter-tuning' as const,
		targetAlgorithm: 'linear-regression' as const,
		data: source(),
		trainingSampleCount: rows,
		validationSampleCount: 0,
		innerFoldAssignments: Uint32Array.from({ length: rows }, (_, row) => row % 2),
		innerFoldCount: 2,
		searchSpace: { alpha: { kind: 'categorical' as const, values: [0.01, 0.1] } },
		baseOptions: { penalty: 'l2' as const, solver: 'ols' as const },
		scoring: 'r2' as const,
		strategy: { kind: 'random-search' as const, nTrials: 2, randomState: 3 },
		maxWorkers: 1
	});
	const observe = () => {
		const seen: string[] = [];
		setFitObserverTestSeam((fit) => seen.push(`${fit.kind}:${fit.algorithm}`));
		return seen;
	};

	test('counts plain, pipeline and tuning fits, and records nothing once removed', async () => {
		try {
			let seen = observe();
			await createTrainingClient().train({ algorithm: 'linear-regression', data: source() })
				.result;
			expect(seen).toEqual(['request:linear-regression']);
			seen = observe();
			await createTrainingClient().train({
				algorithm: 'pca-pipeline',
				pcaOptions: { nComponents: 1 },
				estimator: { algorithm: 'linear-regression' },
				data: pairData()
			}).result;
			expect(seen).toEqual(['request:pca-pipeline']);
			seen = observe();
			await createTrainingClient().train(tuningRequest()).result;
			// Two trials over two inner folds, then exactly one refit of the winner.
			expect(seen.filter((fit) => fit.startsWith('candidate:'))).toHaveLength(4);
			expect(seen.filter((fit) => fit.startsWith('refit:'))).toHaveLength(1);
			expect(seen).toHaveLength(5);
			setFitObserverTestSeam(null);
			await createTrainingClient().train({ algorithm: 'linear-regression', data: source() })
				.result;
			expect(seen).toHaveLength(5);
		} finally {
			setFitObserverTestSeam(null);
		}
	}, 30000);

	test('an observer error at a candidate fit fails that trial and the search continues', async () => {
		try {
			const seen: string[] = [];
			let calls = 0;
			setFitObserverTestSeam((fit) => {
				seen.push(fit.kind);
				calls += 1;
				if (calls === 1)
					throw new TrainingError('numerical-failure', 'simulated fit failure');
			});
			const result = await createTuner().search({
				algorithm: 'linear-regression',
				trainingData: source(),
				innerFoldAssignments: Uint32Array.from({ length: rows }, (_, row) => row % 2),
				innerFoldCount: 2,
				searchSpace: { alpha: { kind: 'categorical', values: [0.01, 0.1] } },
				baseOptions: { penalty: 'l2', solver: 'ols' },
				scoring: 'r2',
				strategy: { kind: 'random-search', nTrials: 2, randomState: 3 },
				maxWorkers: 1
			}).result;
			expect(result.trials.map((trial) => trial.status).sort()).toEqual([
				'completed',
				'failed'
			]);
			// The failed trial skipped its second fold: 1 + 2 candidate fits and 1 refit.
			expect(seen).toEqual(['candidate', 'candidate', 'candidate', 'refit']);
		} finally {
			setFitObserverTestSeam(null);
		}
	}, 30000);

	test('an observer error at a plain request fit rejects the run', async () => {
		try {
			setFitObserverTestSeam(() => {
				throw new TrainingError('numerical-failure', 'simulated request failure');
			});
			await expect(
				createTrainingClient().train({ algorithm: 'linear-regression', data: source() })
					.result
			).rejects.toMatchObject({
				code: 'numerical-failure',
				message: 'simulated request failure'
			});
		} finally {
			setFitObserverTestSeam(null);
		}
	}, 30000);
});

describe('one-vs-rest Adam fitIntercept', () => {
	const fitFive = async (
		targetCount: number,
		targets: number[],
		options: Record<string, unknown>
	) => {
		const data: TrainingData = {
			sampleCount: 5,
			featureCount: 1,
			targetCount,
			batches: (async function* () {
				yield {
					rowCount: 5,
					features: new Float64Array([-2, -1, 0.5, 1, 2]),
					targets: new Float64Array(targets)
				};
			})()
		};
		const run = createTrainingEngine().train({
			algorithm: 'logistic-regression',
			classLabels: [0, 1],
			data,
			options
		} as never);
		const result = await run.result;
		if (result.algorithm !== 'logistic-regression') throw new Error('Unexpected result');
		return result;
	};
	const base = {
		solver: 'adam',
		penalty: 'l2',
		C: 2,
		fitIntercept: false,
		maxIter: 20,
		tol: 1e-5
	};

	test('binary fit keeps the intercept at zero', async () => {
		const result = await fitFive(1, [0, 0, 0, 1, 1], base);
		expect(result.intercept).toBe(0);
		expect(result.coefficients.data[0]).not.toBe(0);
	});

	test('multi-label fit keeps every intercept at zero', async () => {
		const result = await fitFive(2, [0, 1, 0, 1, 0, 0, 1, 1, 1, 1], {
			...base,
			multiLabel: true
		});
		expect(Array.from(result.intercepts!.data)).toEqual([0, 0]);
	});

	test('fitIntercept true still fits a non-zero intercept', async () => {
		const result = await fitFive(1, [0, 0, 0, 1, 1], { ...base, fitIntercept: true });
		expect(result.intercept).not.toBe(0);
	});
});
