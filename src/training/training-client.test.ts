import { getNeighborModelState } from '../models/distance-based/neighbor-model-state';
import { setNeighborDistanceCounter } from '../models/distance-based/neighbor-search';
import { setNeighborIndexCounters } from '../models/distance-based/neighbor-index';
import { WorkerPool } from './training-engine';
import 'fake-indexeddb/auto';
import { beforeAll, describe, expect, spyOn, test } from 'bun:test';
import { createTrainingClient, createTrainingClientWithEnvironment } from './training-client';
import type { LockManagerLike } from './training-orchestrator-runtime';
import { ORCHESTRATOR_PROTOCOL_VERSION } from './orchestrator-protocol';
import { ArrayDatasetProvider, BatchDatasetProvider } from './DatasetProvider';
import { TrainingStateCache } from './TrainingStateCache';
import type {
	FittedModelFor,
	TrainingAlgorithm,
	TrainingData,
	TrainingEvent,
	TuningResult
} from './types';
import { initializeSvmWasm } from '../models/support-vector-machines/libsvm-wasm';
import { SVC } from '../models/support-vector-machines/support-vector-classifier';
import { SVR } from '../models/support-vector-machines/support-vector-regressor';
import { LinearRegression } from '../models/linear/linear-regression';
import { KMeans } from '../models/clustering/k-means';
import { PCA, PCAPipeline } from '../models/dimensionality-reduction';
import {
	fakeLockManager,
	getDedicatedWorkerCountForTests,
	simulatePageLoss
} from '../../test/training-harness';

function data(
	features: number[],
	targets: number[] | undefined,
	featureCount: number,
	targetCount: number
): TrainingData {
	return {
		sampleCount: features.length / featureCount,
		featureCount,
		targetCount,
		batches: (async function* () {
			yield {
				rowCount: features.length / featureCount,
				features: new Float64Array(features),
				...(targets ? { targets: new Float64Array(targets) } : {})
			};
		})()
	};
}

async function collect<A extends TrainingAlgorithm>(
	events: AsyncIterable<TrainingEvent<A>>
): Promise<TrainingEvent<A>[]> {
	const result: TrainingEvent<A>[] = [];
	for await (const event of events) result.push(event);
	return result;
}

describe('TrainingClient', () => {
	test('rejects a malformed Gaussian alias domain before posting a run to the worker', async () => {
		const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'SharedWorker');
		let runStarts = 0;
		Object.defineProperty(globalThis, 'SharedWorker', {
			configurable: true,
			value: class extends EventTarget {
				readonly port = Object.assign(new EventTarget(), {
					close: () => {},
					start: () => {},
					postMessage: (request: { type: string }) => {
						if (request.type === 'run-start') {
							runStarts++;
							throw new Error('Invalid prior should have failed before posting.');
						}
					}
				});
				constructor() {
					super();
					queueMicrotask(() =>
						this.port.dispatchEvent(
							new MessageEvent('message', {
								data: { type: 'ready', version: ORCHESTRATOR_PROTOCOL_VERSION }
							})
						)
					);
				}
			}
		});
		try {
			for (const pipeline of [false, true]) {
				const prefix = pipeline ? 'estimator.' : '';
				const run = createTrainingClient().train({
					algorithm: 'hyperparameter-tuning',
					targetAlgorithm: pipeline ? 'pca-pipeline' : 'gaussian-nb',
					...(pipeline
						? {
								pipelineEstimator: {
									algorithm: 'gaussian-nb',
									classLabels: ['a', 'b']
								}
							}
						: { classLabels: ['a', 'b'] }),
					data: data([0, 1, 0, 1, 0, 1], [0, 1, 0, 1, 0, 1], 1, 1),
					trainingSampleCount: 4,
					validationSampleCount: 2,
					scoring: 'accuracy',
					strategy: { kind: 'random-search', nTrials: 1 },
					searchSpace: {
						[`${prefix}classPrior`]: { kind: 'categorical', values: [{ a: 1, b: 0 }] },
						[`${prefix}priors`]: { kind: 'categorical', values: [new Map([['a', 1]])] }
					}
				} as never);
				await expect(run.result).rejects.toMatchObject({
					code: 'invalid-request',
					message: 'priors must be an array of numbers, a plain record or null.'
				});
			}
			expect(runStarts).toBe(0);
		} finally {
			if (descriptor) Object.defineProperty(globalThis, 'SharedWorker', descriptor);
			else Reflect.deleteProperty(globalThis, 'SharedWorker');
		}
	});

	test('relays compute startup diagnostics to both promises and the failed event', async () => {
		const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'SharedWorker');
		const message =
			'Compute worker training-worker-linear.js failed before it became ready. The browser provided no error details. Check the browser’s Network and Console panels for the worker script and its dependencies.';
		Object.defineProperty(globalThis, 'SharedWorker', {
			configurable: true,
			value: class extends EventTarget {
				readonly port = Object.assign(new EventTarget(), {
					close: () => {},
					start: () => {},
					postMessage: (request: { type: string; runId: number }) => {
						if (request.type === 'run-start')
							queueMicrotask(() => {
								this.port.dispatchEvent(
									new MessageEvent('message', {
										data: {
											type: 'failure',
											version: ORCHESTRATOR_PROTOCOL_VERSION,
											runId: request.runId,
											code: 'worker-startup-failed',
											message
										}
									})
								);
							});
					}
				});
				constructor() {
					super();
					queueMicrotask(() =>
						this.port.dispatchEvent(
							new MessageEvent('message', {
								data: {
									type: 'ready',
									version: ORCHESTRATOR_PROTOCOL_VERSION
								}
							})
						)
					);
				}
			}
		});
		try {
			const run = createTrainingClient().train({
				algorithm: 'linear-regression',
				data: data([0, 1], [0, 1], 1, 1)
			});
			const events = collect(run.events);
			const [result, metrics] = await Promise.allSettled([run.result, run.trainingMetrics]);
			for (const outcome of [result, metrics])
				expect(outcome).toMatchObject({
					status: 'rejected',
					reason: { code: 'worker-startup-failed', message }
				});
			expect((await events).at(-1)).toMatchObject({
				type: 'failed',
				error: { code: 'worker-startup-failed', message }
			});
		} finally {
			if (descriptor) Object.defineProperty(globalThis, 'SharedWorker', descriptor);
			else Reflect.deleteProperty(globalThis, 'SharedWorker');
		}
	});
	test('constructs the client and handles a pre-aborted run without Web Crypto', async () => {
		const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'crypto');
		const controller = new AbortController();
		controller.abort();
		let result!: Promise<unknown>;
		let unavailable!: Promise<PromiseSettledResult<unknown>[]>;
		try {
			Object.defineProperty(globalThis, 'crypto', { configurable: true, value: undefined });
			const client = createTrainingClient();
			result = client.train(
				{ algorithm: 'linear-regression', data: data([0, 1], [1, 3], 1, 1) },
				{ signal: controller.signal }
			).result;
			result.catch(() => undefined);
			unavailable = Promise.allSettled([
				client.train({ algorithm: 'linear-regression', data: data([0, 1], [1, 3], 1, 1) })
					.result
			]);
			expect((await unavailable)[0]).toMatchObject({
				status: 'rejected',
				reason: { code: 'environment-not-supported' }
			});
		} finally {
			if (descriptor) Object.defineProperty(globalThis, 'crypto', descriptor);
			else Reflect.deleteProperty(globalThis, 'crypto');
		}
		expect((await Promise.allSettled([result]))[0]).toMatchObject({
			status: 'rejected',
			reason: { name: 'AbortError' }
		});
	});

	test('cancellation during metadata construction does not strand the page lock', async () => {
		const controller = new AbortController();
		const client = createTrainingClientWithEnvironment({
			locks: () => fakeLockManager.view('metadata-cancel-page')
		});
		const request = {
			get algorithm() {
				controller.abort();
				return 'linear-regression' as const;
			},
			data: data([0, 1], [1, 3], 1, 1)
		};
		const run = client.train(request, { signal: controller.signal });
		expect((await Promise.allSettled([run.result]))[0]).toMatchObject({
			status: 'rejected',
			reason: { name: 'AbortError' }
		});
		const deadline = Date.now() + 1000;
		while (true) {
			const snapshot = await fakeLockManager.query();
			if (
				![...snapshot.held, ...snapshot.pending].some(
					(entry) => entry.clientId === 'metadata-cancel-page'
				)
			)
				break;
			if (Date.now() > deadline)
				throw new Error('Page lock remained after metadata cancellation');
			await new Promise<void>((resolve) => setTimeout(resolve, 2));
		}
	});
	test('rejects an orchestrator handshake from a different protocol version', async () => {
		const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'SharedWorker');
		const channels: MessageChannel[] = [];
		Object.defineProperty(globalThis, 'SharedWorker', {
			configurable: true,
			value: class extends EventTarget {
				readonly port: MessagePort;
				constructor() {
					super();
					const channel = new MessageChannel();
					channels.push(channel);
					this.port = channel.port1;
					queueMicrotask(() =>
						channel.port2.postMessage({
							type: 'ready',
							version: ORCHESTRATOR_PROTOCOL_VERSION - 1
						})
					);
				}
			}
		});
		try {
			const run = createTrainingClient().train({
				algorithm: 'linear-regression',
				data: data([0, 1], [1, 3], 1, 1)
			});
			expect((await Promise.allSettled([run.result]))[0]).toMatchObject({
				status: 'rejected',
				reason: { code: 'worker-protocol-error' }
			});
		} finally {
			for (const channel of channels) {
				channel.port1.close();
				channel.port2.close();
			}
			if (descriptor) Object.defineProperty(globalThis, 'SharedWorker', descriptor);
			else Reflect.deleteProperty(globalThis, 'SharedWorker');
		}
	});
	test('shared and dedicated clients leave no page or worker locks while idle', async () => {
		const sharedDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'SharedWorker');
		for (const dedicated of [false, true]) {
			if (dedicated) Reflect.deleteProperty(globalThis, 'SharedWorker');
			const pageId = dedicated ? 'idle-dedicated-page' : 'idle-shared-page';
			const client = createTrainingClientWithEnvironment({
				locks: () => fakeLockManager.view(pageId)
			});
			let releaseBlocker!: () => void;
			const blocker = fakeLockManager.view(`idle-blocker-${pageId}`).request(
				'web-ml:training',
				{ mode: 'exclusive', signal: new AbortController().signal },
				() =>
					new Promise<void>((resolve) => {
						releaseBlocker = resolve;
					})
			);
			await Promise.resolve();
			try {
				const first = client.train({
					algorithm: 'linear-regression',
					data: data([0, 1], [1, 3], 1, 1)
				});
				const deadline = Date.now() + 2000;
				while (
					!(await fakeLockManager.query()).pending.some(
						(entry) => entry.name === 'web-ml:training'
					)
				) {
					if (Date.now() > deadline)
						throw new Error('Training lock request was not registered');
					await new Promise<void>((resolve) => setTimeout(resolve, 2));
				}
				const dedicatedCount = getDedicatedWorkerCountForTests();
				const workerId = dedicated ? `dedicated-${dedicatedCount}` : 'default';
				releaseBlocker();
				await blocker;
				await first.result;
				const controller = new AbortController();
				let markInput!: () => void;
				let releaseInput!: () => void;
				const inputStarted = new Promise<void>((resolve) => {
					markInput = resolve;
				});
				const inputGate = new Promise<void>((resolve) => {
					releaseInput = resolve;
				});
				const second = client.train(
					{
						algorithm: 'linear-regression',
						data: {
							sampleCount: 2,
							featureCount: 1,
							targetCount: 1,
							batches: (async function* () {
								markInput();
								await inputGate;
								yield {
									rowCount: 2,
									features: new Float64Array([0, 1]),
									targets: new Float64Array([1, 3])
								};
							})()
						}
					},
					{ signal: controller.signal }
				);
				const secondSettled = Promise.allSettled([second.result, second.trainingMetrics]);
				await inputStarted;
				controller.abort();
				await secondSettled;
				releaseInput();
				while (true) {
					const snapshot = await fakeLockManager.query();
					if (
						![...snapshot.held, ...snapshot.pending].some(
							(entry) =>
								[pageId, workerId].includes(entry.clientId) &&
								entry.name.startsWith('web-ml:')
						)
					)
						break;
					if (Date.now() > deadline)
						throw new Error(`Locks remain for ${pageId}: ${JSON.stringify(snapshot)}`);
					await new Promise<void>((resolve) => setTimeout(resolve, 2));
				}
				await client.train({
					algorithm: 'linear-regression',
					data: data([0, 1], [1, 3], 1, 1)
				}).result;
				if (dedicated) expect(getDedicatedWorkerCountForTests()).toBe(dedicatedCount);
			} finally {
				releaseBlocker();
				await blocker;
				if (sharedDescriptor)
					Object.defineProperty(globalThis, 'SharedWorker', sharedDescriptor);
			}
		}
	});
	test('pagehide during the page-lock grant ends the period and permits a new worker', async () => {
		const callbacks: Array<(event: { persisted?: boolean }) => void> = [];
		const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'addEventListener');
		Object.defineProperty(globalThis, 'addEventListener', {
			configurable: true,
			value: (type: string, callback: (event: { persisted?: boolean }) => void) => {
				if (type === 'pagehide') callbacks.push(callback);
			}
		});
		const grant = fakeLockManager.holdGrants('web-ml:client:');
		const controller = new AbortController();
		const client = createTrainingClientWithEnvironment({
			locks: () => fakeLockManager.view('pagehide-grant')
		});
		try {
			const run = client.train(
				{ algorithm: 'linear-regression', data: data([0, 1], [1, 3], 1, 1) },
				{ signal: controller.signal }
			);
			run.result.catch(() => undefined);
			const deadline = Date.now() + 2000;
			while (
				!(await fakeLockManager.query()).pending.some(
					(entry) =>
						entry.clientId === 'pagehide-grant' &&
						entry.name.startsWith('web-ml:client:')
				)
			) {
				if (Date.now() > deadline) throw new Error('Page lock request was not registered');
				await new Promise<void>((resolve) => setTimeout(resolve, 2));
			}
			expect(callbacks.length).toBeGreaterThan(0);
			callbacks.at(-1)!({ persisted: false });
			grant.release();
			const next = client.train({
				algorithm: 'linear-regression',
				data: data([0, 1], [1, 3], 1, 1)
			});
			expect((await next.result).model).toBeInstanceOf(LinearRegression);
			await new Promise<void>((resolve) => setTimeout(resolve, 10));
			const snapshot = await fakeLockManager.query();
			expect(
				[...snapshot.held, ...snapshot.pending].some(
					(entry) => entry.clientId === 'pagehide-grant'
				)
			).toBe(false);
		} finally {
			grant.release();
			controller.abort();
			if (descriptor) Object.defineProperty(globalThis, 'addEventListener', descriptor);
			else Reflect.deleteProperty(globalThis, 'addEventListener');
		}
	});
	test('aborting one of two runs waiting for the same page lock preserves the other', async () => {
		const grant = fakeLockManager.holdGrants('web-ml:client:');
		const client = createTrainingClientWithEnvironment({
			locks: () => fakeLockManager.view('shared-grant-page')
		});
		const controller = new AbortController();
		try {
			const first = client.train(
				{ algorithm: 'linear-regression', data: data([0, 1], [1, 3], 1, 1) },
				{ signal: controller.signal }
			);
			const firstResult = Promise.allSettled([first.result, first.trainingMetrics]);
			const second = client.train({
				algorithm: 'linear-regression',
				data: data([0, 1], [2, 4], 1, 1)
			});
			const deadline = Date.now() + 2000;
			while (
				!(await fakeLockManager.query()).pending.some(
					(entry) =>
						entry.clientId === 'shared-grant-page' &&
						entry.name.startsWith('web-ml:client:')
				)
			) {
				if (Date.now() > deadline) throw new Error('Page lock request was not registered');
				await new Promise<void>((resolve) => setTimeout(resolve, 2));
			}
			controller.abort();
			expect((await firstResult)[0]).toMatchObject({
				status: 'rejected',
				reason: { name: 'AbortError' }
			});
			grant.release();
			expect((await second.result).model).toBeInstanceOf(LinearRegression);
			await new Promise<void>((resolve) => setTimeout(resolve, 10));
			const snapshot = await fakeLockManager.query();
			expect(
				[...snapshot.held, ...snapshot.pending].some(
					(entry) => entry.clientId === 'shared-grant-page'
				)
			).toBe(false);
		} finally {
			grant.release();
			controller.abort();
		}
	});

	test('a lock manager disappearing after worker startup fails the next run asynchronously', async () => {
		let available = true;
		const client = createTrainingClientWithEnvironment({
			locks: () => (available ? fakeLockManager.view('vanishing-locks') : undefined)
		});
		await client.train({ algorithm: 'linear-regression', data: data([0, 1], [1, 3], 1, 1) })
			.result;
		available = false;
		const run = client.train({
			algorithm: 'linear-regression',
			data: data([0, 1], [1, 3], 1, 1)
		});
		expect((await Promise.allSettled([run.result]))[0]).toMatchObject({
			status: 'rejected',
			reason: { code: 'environment-not-supported' }
		});
	});
	test('aborting while the page lock grant is pending never requests training', async () => {
		const grant = fakeLockManager.holdGrants('web-ml:client:');
		const client = createTrainingClientWithEnvironment({
			locks: () => fakeLockManager.view('grant-wait-page')
		});
		const controller = new AbortController();
		try {
			const run = client.train(
				{ algorithm: 'linear-regression', data: data([0, 1], [1, 3], 1, 1) },
				{ signal: controller.signal }
			);
			const settled = Promise.allSettled([run.result, run.trainingMetrics]);
			const deadline = Date.now() + 2000;
			while (
				!(await fakeLockManager.query()).pending.some(
					(entry) =>
						entry.clientId === 'grant-wait-page' &&
						entry.name.startsWith('web-ml:client:')
				)
			) {
				if (Date.now() > deadline) throw new Error('Page lock request was not registered');
				await new Promise<void>((resolve) => setTimeout(resolve, 2));
			}
			controller.abort();
			expect((await settled)[0]).toMatchObject({
				status: 'rejected',
				reason: { name: 'AbortError' }
			});
			grant.release();
			await new Promise<void>((resolve) => setTimeout(resolve, 10));
			const snapshot = await fakeLockManager.query();
			expect(
				[...snapshot.held, ...snapshot.pending].some(
					(entry) => entry.clientId === 'grant-wait-page'
				)
			).toBe(false);
			expect(snapshot.held.some((entry) => entry.name === 'web-ml:training')).toBe(false);
			const next = createTrainingClientWithEnvironment({
				locks: () => fakeLockManager.view('grant-next-page')
			}).train({ algorithm: 'linear-regression', data: data([0, 1], [1, 3], 1, 1) });
			expect((await next.result).model).toBeInstanceOf(LinearRegression);
		} finally {
			grant.release();
			controller.abort();
		}
	});
	test('page loss releases active and pending runs so another page can train', async () => {
		const pageA = createTrainingClientWithEnvironment({
			locks: () => fakeLockManager.view('loss-page-a')
		});
		const pageB = createTrainingClientWithEnvironment({
			locks: () => fakeLockManager.view('loss-page-b')
		});
		let releaseInput!: () => void;
		let markStarted!: () => void;
		const gate = new Promise<void>((resolve) => {
			releaseInput = resolve;
		});
		const started = new Promise<void>((resolve) => {
			markStarted = resolve;
		});
		const abortA = new AbortController();
		const active = pageA.train(
			{
				algorithm: 'linear-regression',
				data: {
					sampleCount: 2,
					featureCount: 1,
					targetCount: 1,
					batches: (async function* () {
						markStarted();
						await gate;
						yield {
							rowCount: 2,
							features: new Float64Array([0, 1]),
							targets: new Float64Array([1, 3])
						};
					})()
				}
			},
			{ signal: abortA.signal, cacheKey: 'page-loss-incomplete-test' }
		);
		active.result.catch(() => undefined);
		try {
			await started;
			const pending = pageA.train(
				{ algorithm: 'linear-regression', data: data([0, 1], [1, 3], 1, 1) },
				{ signal: abortA.signal }
			);
			pending.result.catch(() => undefined);
			const next = pageB.train({
				algorithm: 'linear-regression',
				data: data([0, 1], [1, 3], 1, 1)
			});
			const deadline = Date.now() + 2000;
			while (
				(await fakeLockManager.query()).pending.filter(
					(entry) => entry.name === 'web-ml:training'
				).length < 2
			) {
				if (Date.now() > deadline) throw new Error('Pending runs were not registered');
				await new Promise<void>((resolve) => setTimeout(resolve, 2));
			}
			simulatePageLoss('loss-page-a');
			expect((await next.result).model).toBeInstanceOf(LinearRegression);
			const cached = await pageB.checkTrainingState('page-loss-incomplete-test');
			expect(cached && cached.status).toBe('incomplete');
			if (cached) await cached.clear();
			const snapshot = await fakeLockManager.query();
			expect(snapshot.held.some((entry) => entry.clientId === 'loss-page-a')).toBe(false);
		} finally {
			abortA.abort();
			releaseInput();
		}
	});
	test('internal environment controls lock availability independently of the global manager', async () => {
		expect(typeof navigator.locks.request).toBe('function');
		let checks = 0;
		const client = createTrainingClientWithEnvironment({
			locks: () => {
				checks++;
				return {} as LockManagerLike;
			}
		});
		const run = client.train({
			algorithm: 'decision-tree-classifier',
			classLabels: ['A', 'B'],
			data: data([-1, 1], [0, 1], 1, 1)
		});
		const [result, timing] = await Promise.allSettled([run.result, run.trainingMetrics]);
		expect(result).toMatchObject({
			status: 'rejected',
			reason: { code: 'environment-not-supported' }
		});
		expect(timing.status).toBe('rejected');
		expect(checks).toBeGreaterThan(0);
		expect(typeof navigator.locks.request).toBe('function');
	});
	test('one consumed validation source rejects on direct run', async () => {
		const client = createTrainingClient();
		const request = {
			algorithm: 'decision-tree-classifier' as const,
			classLabels: ['A', 'B'],
			data: data([-1, 1], [0, 1], 1, 1),
			validation: { data: data([-1, 1], [0, 1], 1, 1) }
		};
		for await (const _ of request.data.batches) {
			/* Exhaust the source. */
		}
		const key = `stale-direct-${crypto.randomUUID()}`;
		await new TrainingStateCache().markIncomplete(key);
		await client.checkTrainingState(key);
		const run = client.train(request, { cacheKey: key });
		const [result, timing] = await Promise.allSettled([run.result, run.trainingMetrics]);
		expect(result).toMatchObject({ status: 'rejected', reason: { code: 'invalid-request' } });
		expect(timing.status).toBe('rejected');
		if (result.status === 'rejected' && timing.status === 'rejected')
			expect(result.reason).toBe(timing.reason);
	});

	test('two sequential validation runs share a client', async () => {
		const client = createTrainingClient();
		for (let i = 0; i < 2; i++) {
			const result = await client.train({
				algorithm: 'decision-tree-classifier',
				classLabels: ['A', 'B'],
				data: data([-1, 1], [0, 1], 1, 1),
				validation: { data: data([-1, 1], [0, 1], 1, 1) }
			}).result;
			expect(result.metrics?.task).toBe('binary');
		}
	});
	test('scores validation across provider and batch partitions without changing training rows', async () => {
		for (const trainingProvider of [false, true])
			for (const validationProvider of [false, true]) {
				const sources = [
					new Float64Array([-2, -1, 1, 2]),
					new Float64Array([0, 0, 1, 1]),
					new Float64Array([-1.5, 1.5]),
					new Float64Array([0, 1])
				];
				const loans: Float64Array[] = [],
					sent: Float64Array[] = [];
				let loads = 0;
				const partition = (index: number, useProvider: boolean) => {
					const rows = sources[index]!.length;
					if (useProvider)
						return {
							sampleCount: rows,
							featureCount: 1,
							targetCount: 1,
							async load(features: Float64Array, targets?: Float64Array) {
								loads++;
								expect(features.byteLength).toBe(rows * 8);
								expect(features.buffer.byteLength).toBe(rows * 8);
								expect(targets?.byteLength).toBe(rows * 8);
								expect(targets?.buffer.byteLength).toBe(rows * 8);
								loans.push(features, targets!);
								features.set(sources[index]!);
								targets!.set(sources[index + 1]!);
							}
						};
					return {
						sampleCount: rows,
						featureCount: 1,
						targetCount: 1,
						batches: (async function* () {
							const features = sources[index]!.slice(),
								targets = sources[index + 1]!.slice();
							sent.push(features, targets);
							yield { rowCount: rows, features, targets };
						})()
					};
				};
				const run = createTrainingClient().train({
					algorithm: 'decision-tree-classifier',
					classLabels: ['A', 'B'],
					data: partition(0, trainingProvider),
					validation: { data: partition(2, validationProvider), completeMetrics: true }
				});
				const eventsPromise = collect(run.events);
				const { model, metrics } = await run.result,
					timing = await run.trainingMetrics,
					events = await eventsPromise;
				expect(metrics?.task).toBe('binary');
				expect(metrics?.accuracy).toBe(1);
				expect(model.predict([[-1], [1]])).toEqual(['A', 'B']);
				expect(timing.evaluationDurationMs).toBeLessThanOrEqual(timing.durationMs);
				expect(Number.isFinite(timing.fitDurationMs)).toBe(true);
				expect(timing.fitDurationMs!).toBeGreaterThanOrEqual(0);
				expect(timing.fitDurationMs!).toBeLessThanOrEqual(timing.durationMs);
				expect(
					events.some((event) => event.type === 'phase' && event.phase === 'evaluating')
				).toBe(true);
				const progress = events.filter(
					(event) => event.type === 'progress' && event.phase === 'evaluating'
				);
				expect(progress.at(-1)).toMatchObject({ fraction: 0.99, completed: 2, total: 2 });
				expect(
					events.findIndex(
						(event) => event.type === 'phase' && event.phase === 'finalizing'
					)
				).toBeGreaterThan(
					events.findIndex(
						(event) => event.type === 'phase' && event.phase === 'evaluating'
					)
				);
				expect(loads).toBe(Number(trainingProvider) + Number(validationProvider));
				for (const loan of loans) expect(loan.byteLength).toBe(0);
				for (const batch of sent) expect(batch.byteLength).toBe(0);
				expect([...sources[0]!]).toEqual([-2, -1, 1, 2]);
			}
	});

	test('validates held-out data and preserves fitted parameters', async () => {
		const trainData = () => data([-2, -1, 1, 2], [0, 0, 1, 1], 1, 1);
		const request = { algorithm: 'decision-tree-classifier' as const, classLabels: ['A', 'B'] };
		const ordinary = await createTrainingClient().train({ ...request, data: trainData() })
			.result;
		const validated = await createTrainingClient().train({
			...request,
			data: trainData(),
			validation: { data: data([-1, 1], [0, 1], 1, 1) }
		}).result;
		expect(Object.keys(ordinary)).toEqual(['model']);
		expect(validated.model.toJSON()).toEqual(ordinary.model.toJSON());
		let loads = 0;
		const provider = {
			sampleCount: 2,
			featureCount: 2,
			targetCount: 1,
			async load() {
				loads++;
			}
		};
		await expect(
			createTrainingClient().train({
				...request,
				data: trainData(),
				validation: { data: provider }
			}).result
		).rejects.toMatchObject({ code: 'invalid-request' });
		expect(loads).toBe(0);
		await expect(
			createTrainingClient().train({
				...request,
				data: trainData(),
				validation: { data: data([NaN, 1], [0, 1], 1, 1) }
			}).result
		).rejects.toMatchObject({ code: 'invalid-request' });
		await expect(
			createTrainingClient().train({
				...request,
				data: trainData(),
				validation: { data: data([0, 1], [0, 2], 1, 1) }
			}).result
		).rejects.toMatchObject({ code: 'invalid-request' });
		await expect(
			createTrainingClient().train({
				...request,
				data: data([-2, -1], [0, 0], 1, 1),
				validation: { data: data([0, 1], [0, 1], 1, 1), positiveLabel: 'B' }
			}).result
		).rejects.toMatchObject({ code: 'invalid-request' });
		await expect(
			createTrainingClient().train({
				algorithm: 'k-means',
				options: { nClusters: 2 },
				data: data([0, 1], undefined, 1, 0),
				validation: { data: data([0, 1], undefined, 1, 0) }
			} as never).result
		).rejects.toMatchObject({ code: 'invalid-request' });
		await expect(
			createTrainingClient().train({
				algorithm: 'pca',
				data: data([0, 1], undefined, 1, 0),
				validation: { data: data([0, 1], undefined, 1, 0) }
			} as never).result
		).rejects.toMatchObject({ code: 'invalid-request' });
		await expect(
			createTrainingClient().train({
				algorithm: 'hyperparameter-tuning',
				targetAlgorithm: 'linear-regression',
				data: trainData(),
				trainingSampleCount: 2,
				validationSampleCount: 2,
				strategy: { kind: 'random-search', nTrials: 1 },
				searchSpace: {},
				scoring: 'r2',
				validation: { data: data([0], [0], 1, 1) }
			} as never).result
		).rejects.toMatchObject({ code: 'invalid-request' });
		const malformed = new BatchDatasetProvider({
			sampleCount: 2,
			featureCount: 1,
			targetCount: 1,
			batches: (async function* () {
				yield {
					rowCount: 2,
					features: new Float64Array([0, 1]),
					targets: new Float64Array([0])
				};
			})()
		});
		await expect(
			createTrainingClient().train({
				...request,
				data: trainData(),
				validation: { data: malformed }
			}).result
		).rejects.toMatchObject({ code: 'invalid-request' });
	});

	test('resumes incomplete validation runs with fresh sources and rejects consumed iterators', async () => {
		const key = `validation-resume-${crypto.randomUUID()}`,
			staleKey = `validation-stale-${crypto.randomUUID()}`,
			cache = new TrainingStateCache(),
			client = createTrainingClient();
		const fresh = () => ({
			algorithm: 'decision-tree-classifier' as const,
			classLabels: ['A', 'B'],
			data: data([-2, -1, 1, 2], [0, 0, 1, 1], 1, 1),
			validation: { data: data([-1, 1], [0, 1], 1, 1) }
		});
		await cache.markIncomplete(key);
		const state = await client.checkTrainingState(key);
		if (!state || state.status !== 'incomplete') throw new Error('Expected incomplete state.');
		const result = await state.resume(fresh()).result;
		expect(result.metrics?.task).toBe('binary');
		const stale = fresh();
		for await (const _ of stale.data.batches) {
			/* Consume the one-shot input. */
		}
		await cache.markIncomplete(staleKey);
		const secondClient = createTrainingClient();
		const restarted = await secondClient.checkTrainingState(staleKey);
		if (!restarted || restarted.status !== 'incomplete')
			throw new Error('Expected incomplete state.');
		const retry = restarted.resume(stale);
		const [retryResult, retryTiming] = await Promise.allSettled([
			retry.result,
			retry.trainingMetrics
		]);
		expect(retryResult).toMatchObject({
			status: 'rejected',
			reason: { code: 'invalid-request' }
		});
		expect(retryTiming.status).toBe('rejected');
		if (retryResult.status === 'rejected' && retryTiming.status === 'rejected')
			expect(retryResult.reason).toBe(retryTiming.reason);
		await restarted.clear();
		await state.clear();
		expect(await secondClient.checkTrainingState(staleKey)).toBe(false);
	});

	test('validates pipeline and multi-label targets before fitting', async () => {
		const features = new Float64Array([-2, -2, -1, -1, 1, 1, 2, 2]);
		for (const invalidTarget of [0.5, 2]) {
			const run = createTrainingClient().train({
				algorithm: 'pca-pipeline',
				pcaOptions: { nComponents: 1 },
				estimator: { algorithm: 'decision-tree-classifier', classLabels: ['A', 'B'] },
				data: new ArrayDatasetProvider(4, 2, 1, features, new Float64Array([0, 0, 1, 1])),
				validation: {
					data: new ArrayDatasetProvider(
						2,
						2,
						1,
						new Float64Array([-1, -1, 1, 1]),
						new Float64Array([0, invalidTarget])
					)
				}
			});
			await expect(run.result).rejects.toMatchObject({ code: 'invalid-request' });
		}
		const run = createTrainingClient().train({
			algorithm: 'logistic-regression',
			classLabels: ['A', 'B'],
			options: { multiLabel: true, maxIter: 2 },
			data: new ArrayDatasetProvider(
				4,
				1,
				2,
				new Float64Array([-2, -1, 1, 2]),
				new Float64Array([1, 0, 1, 1, 0, 1, 0, 0])
			),
			validation: {
				data: new ArrayDatasetProvider(
					1,
					1,
					2,
					new Float64Array([0]),
					new Float64Array([0, 2])
				)
			}
		});
		await expect(run.result).rejects.toMatchObject({ code: 'invalid-request' });
	});

	test('persists and restores validation metrics with a cached result', async () => {
		const key = `validation-${crypto.randomUUID()}`,
			client = createTrainingClient();
		const run = client.train(
			{
				algorithm: 'decision-tree-classifier',
				classLabels: ['A', 'B'],
				data: data([-2, -1, 1, 2], [0, 0, 1, 1], 1, 1),
				validation: { data: data([-1, 1], [0, 1], 1, 1), completeMetrics: true }
			},
			{ cacheKey: key }
		);
		const result = await run.result,
			cached = await client.checkTrainingState(key);
		if (!cached || cached.status !== 'completed') throw new Error('Expected cached result.');
		expect(cached.metrics).toEqual(result.metrics);
		expect(
			cached.metrics && 'confusionMatrix' in cached.metrics && cached.metrics.confusionMatrix
		).toBeInstanceOf(Uint32Array);
		await cached.clear();
	});

	test('validates each supervised classifier family, regression, multi-label and PCA pipeline', async () => {
		const client = createTrainingClient();
		const trainData = () => data([0, 1, 3, 4], [0, 0, 1, 1], 1, 1);
		const validation = () => ({ data: data([0.5, 3.5], [0, 1], 1, 1), completeMetrics: true });
		const labels = ['A', 'B'];
		const runs = [
			client.train({
				algorithm: 'bernoulli-nb',
				classLabels: labels,
				data: trainData(),
				validation: validation()
			}),
			client.train({
				algorithm: 'gaussian-nb',
				classLabels: labels,
				data: trainData(),
				validation: validation()
			}),
			client.train({
				algorithm: 'multinomial-nb',
				classLabels: labels,
				data: trainData(),
				validation: validation()
			}),
			client.train({
				algorithm: 'decision-tree-classifier',
				classLabels: labels,
				data: trainData(),
				validation: validation()
			}),
			client.train({
				algorithm: 'k-neighbors-classifier',
				options: { nNeighbors: 1 },
				classLabels: labels,
				data: trainData(),
				validation: validation()
			}),
			client.train({
				algorithm: 'logistic-regression',
				options: { maxIter: 3 },
				classLabels: labels,
				data: trainData(),
				validation: validation()
			}),
			client.train({
				algorithm: 'mlp-classifier',
				options: { maxIter: 3 },
				classLabels: labels,
				data: trainData(),
				validation: validation()
			}),
			client.train({
				algorithm: 'support-vector-classifier',
				classLabels: labels,
				data: trainData(),
				validation: validation()
			})
		];
		for (const run of runs) {
			const result = await run.result;
			expect(result.metrics?.task).toBe('binary');
			if ('dispose' in result.model && typeof result.model.dispose === 'function')
				result.model.dispose();
		}
		const regression = await client.train({
			algorithm: 'linear-regression',
			options: { solver: 'ols' },
			data: data([0, 1, 2, 3], [1, 3, 5, 7], 1, 1),
			validation: { data: data([4, 5, 6], [9, 11, 13], 1, 1), completeMetrics: true }
		}).result;
		expect(regression.metrics?.task).toBe('regression');
		const multi = await client.train({
			algorithm: 'logistic-regression',
			classLabels: labels,
			options: { multiLabel: true, maxIter: 2 },
			data: new ArrayDatasetProvider(
				4,
				1,
				2,
				new Float64Array([-2, -1, 1, 2]),
				new Float64Array([1, 0, 1, 1, 0, 1, 0, 0])
			),
			validation: {
				data: new ArrayDatasetProvider(
					2,
					1,
					2,
					new Float64Array([-1, 1]),
					new Float64Array([1, 0, 0, 1])
				),
				completeMetrics: true
			}
		}).result;
		expect(multi.metrics?.task).toBe('multi-label');
		const pipeline = await client.train({
			algorithm: 'pca-pipeline',
			pcaOptions: { nComponents: 1 },
			estimator: { algorithm: 'decision-tree-classifier', classLabels: labels },
			data: new ArrayDatasetProvider(
				4,
				2,
				1,
				new Float64Array([-2, -2, -1, -1, 1, 1, 2, 2]),
				new Float64Array([0, 0, 1, 1])
			),
			validation: {
				data: new ArrayDatasetProvider(
					2,
					2,
					1,
					new Float64Array([-1, -1, 1, 1]),
					new Float64Array([0, 1])
				)
			}
		}).result;
		expect(pipeline.metrics?.task).toBe('binary');
		const oneClass = async (truth: number[]) =>
			client.train({
				algorithm: 'k-neighbors-classifier',
				classLabels: labels,
				options: { nNeighbors: 1 },
				data: data([0, 1], [0, 0], 1, 1),
				validation: { data: data([0, 1], truth, 1, 1), completeMetrics: true }
			}).result;
		const known = await oneClass([0, 0]),
			unseen = await oneClass([0, 1]);
		if (known.metrics?.task !== 'binary' || unseen.metrics?.task !== 'binary')
			throw new Error('Expected binary reports.');
		expect(known.metrics.positiveLabel).toBe('A');
		expect(known.metrics.averagePrecision).toEqual({ available: true, value: 1 });
		expect(unseen.metrics.logLoss).toEqual({
			available: false,
			reason: 'unseen-validation-labels'
		});
	}, 120000);

	test('cancels after a validation scoring chunk without completing the cache', async () => {
		const key = `validation-cancel-${crypto.randomUUID()}`,
			controller = new AbortController(),
			count = 9000;
		const dispose = spyOn(SVC.prototype, 'dispose');
		try {
			const client = createTrainingClient();
			const run = client.train(
				{
					algorithm: 'support-vector-classifier',
					options: { kernel: 'linear' },
					classLabels: ['A', 'B'],
					data: data([-2, -1, 1, 2], [0, 0, 1, 1], 1, 1),
					validation: {
						data: new ArrayDatasetProvider(
							count,
							1,
							1,
							new Float64Array(count).fill(1),
							new Float64Array(count).fill(1)
						),
						completeMetrics: true
					}
				},
				{ signal: controller.signal, cacheKey: key }
			);
			const events = (async () => {
				const all: TrainingEvent[] = [];
				for await (const event of run.events) {
					all.push(event);
					if (event.type === 'progress' && event.phase === 'evaluating')
						controller.abort();
				}
				return all;
			})();
			const [result, timing] = await Promise.allSettled([run.result, run.trainingMetrics]);
			expect(result.status).toBe('rejected');
			expect(timing.status).toBe('rejected');
			if (result.status === 'rejected' && timing.status === 'rejected')
				expect(result.reason).toBe(timing.reason);
			const observed = await events;
			expect(observed.filter((event) => event.type === 'cancelled')).toHaveLength(1);
			await client.train({ algorithm: 'linear-regression', data: data([0, 1], [0, 1], 1, 1) })
				.result;
			expect(dispose).toHaveBeenCalledTimes(1);
			const cached = await client.checkTrainingState(key);
			expect(!cached || cached.status !== 'completed').toBe(true);
			if (cached) await cached.clear();
		} finally {
			dispose.mockRestore();
		}
	});

	test('cancellation during cache completion removes the completed entry', async () => {
		const key = `validation-cache-race-${crypto.randomUUID()}`,
			controller = new AbortController();
		let release!: () => void, entered!: () => void;
		const gate = new Promise<void>((resolve) => {
				release = resolve;
			}),
			started = new Promise<void>((resolve) => {
				entered = resolve;
			});
		const original = TrainingStateCache.prototype.markCompleted;
		const write = spyOn(TrainingStateCache.prototype, 'markCompleted').mockImplementation(
			async function (this: TrainingStateCache, ...args) {
				entered();
				await gate;
				return original.apply(this, args);
			}
		);
		try {
			const client = createTrainingClient();
			const run = client.train(
				{
					algorithm: 'decision-tree-classifier',
					classLabels: ['A', 'B'],
					data: data([-2, -1, 1, 2], [0, 0, 1, 1], 1, 1),
					validation: { data: data([-1, 1], [0, 1], 1, 1) }
				},
				{ signal: controller.signal, cacheKey: key }
			);
			await started;
			controller.abort();
			release();
			const [result, timing] = await Promise.allSettled([run.result, run.trainingMetrics]);
			expect(result.status).toBe('rejected');
			expect(timing.status).toBe('rejected');
			if (result.status === 'rejected' && timing.status === 'rejected')
				expect(result.reason).toBe(timing.reason);
			await client.train({ algorithm: 'linear-regression', data: data([0, 1], [0, 1], 1, 1) })
				.result;
			const cached = await client.checkTrainingState(key);
			expect(cached).toBe(false);
		} finally {
			release();
			write.mockRestore();
		}
	});

	test('posts bounded partition buffers and acknowledges each input before advancing', async () => {
		const trace: Array<{
			type: string;
			partition?: string;
			sequence?: number;
			bytes?: number[];
			metadata?: unknown;
		}> = [];
		const original = MessagePort.prototype.postMessage;
		const posted = spyOn(MessagePort.prototype, 'postMessage').mockImplementation(function (
			this: MessagePort,
			message: unknown,
			transfer?: Transferable[]
		) {
			if (message && typeof message === 'object' && 'type' in message) {
				const m = message as {
					type: string;
					partition?: string;
					sequence?: number;
					request?: unknown;
					batch?: { features: Float64Array; targets?: Float64Array };
					features?: Float64Array;
					targets?: Float64Array;
				};
				if (
					[
						'run-start',
						'run-batch',
						'batch-ack',
						'run-partition-end',
						'provider-destination',
						'run-provider-filled',
						'provider-ack'
					].includes(m.type)
				)
					trace.push({
						type: m.type,
						partition: m.partition,
						sequence: m.sequence,
						bytes: transfer?.map((buffer) => (buffer as ArrayBuffer).byteLength),
						metadata: m.request
					});
			}
			return original.call(this, message, transfer ?? []);
		});
		try {
			const training: TrainingData = {
				sampleCount: 4,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {
					yield {
						rowCount: 2,
						features: new Float64Array([-2, -1]),
						targets: new Float64Array([0, 0])
					};
					yield {
						rowCount: 2,
						features: new Float64Array([1, 2]),
						targets: new Float64Array([1, 1])
					};
				})()
			};
			const validation = new ArrayDatasetProvider(
				2,
				1,
				1,
				new Float64Array([-1, 1]),
				new Float64Array([0, 1])
			);
			await createTrainingClient().train({
				algorithm: 'decision-tree-classifier',
				classLabels: ['A', 'B'],
				data: training,
				validation: { data: validation }
			}).result;
			const messages = trace.filter((item) => item.type !== 'run-start');
			expect(messages.map((item) => `${item.type}:${item.partition}`)).toEqual([
				'run-batch:training',
				'batch-ack:training',
				'run-batch:training',
				'batch-ack:training',
				'run-partition-end:training',
				'provider-destination:validation',
				'run-provider-filled:validation',
				'provider-ack:validation',
				'run-partition-end:validation'
			]);
			for (const item of messages.filter((item) =>
				['run-batch', 'provider-destination', 'run-provider-filled'].includes(item.type)
			))
				expect(item.bytes).toEqual([16, 16]);
			expect(
				messages.filter((item) => item.type === 'run-batch').map((item) => item.sequence)
			).toEqual([0, 1]);
			const metadata = trace.find((item) => item.type === 'run-start')!.metadata as {
				data: object;
				validation: object;
			};
			expect('batches' in metadata.data).toBe(false);
			expect('load' in metadata.data).toBe(false);
			expect('data' in metadata.validation).toBe(false);
			expect('load' in metadata.validation).toBe(false);
		} finally {
			posted.mockRestore();
		}
	});
	beforeAll(async () => initializeSvmWasm());

	test('disposes a model hydrated after cancellation', async () => {
		const controller = new AbortController();
		const original = SVC.fromModelState;
		const dispose = spyOn(SVC.prototype, 'dispose');
		const hydrate = spyOn(SVC, 'fromModelState').mockImplementation((state) => {
			const model = original.call(SVC, state);
			controller.abort();
			return model;
		});
		try {
			const run = createTrainingClientWithEnvironment({
				locks: () => fakeLockManager.view('hydration-cancel-page')
			}).train(
				{
					algorithm: 'support-vector-classifier',
					classLabels: [0, 1],
					data: data([0, 1, 2, 3], [0, 0, 1, 1], 1, 1)
				},
				{ signal: controller.signal }
			);
			const [result, metrics] = await Promise.allSettled([run.result, run.trainingMetrics]);
			expect(result.status).toBe('rejected');
			expect(metrics.status).toBe('rejected');
			if (result.status !== 'rejected' || metrics.status !== 'rejected')
				throw new Error('Expected cancellation');
			expect(result.reason).toBe(metrics.reason);
			expect(result.reason.name).toBe('AbortError');
			await new Promise<void>((resolve) => setTimeout(resolve, 0));
			expect(dispose).toHaveBeenCalledTimes(1);
			const deadline = Date.now() + 1000;
			while (
				[
					...(await fakeLockManager.query()).held,
					...(await fakeLockManager.query()).pending
				].some(
					(entry) =>
						entry.clientId === 'hydration-cancel-page' &&
						entry.name.startsWith('web-ml:')
				)
			) {
				if (Date.now() > deadline)
					throw new Error('Page lock remained after cancellation during hydration');
				await new Promise<void>((resolve) => setTimeout(resolve, 2));
			}
		} finally {
			hydrate.mockRestore();
			dispose.mockRestore();
		}
	});

	test('rejects worker startup failures without falling back to main-thread training', async () => {
		const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
		const sharedWorkerDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'SharedWorker');
		Object.defineProperty(globalThis, 'SharedWorker', {
			configurable: true,
			value: undefined
		});
		Object.defineProperty(globalThis, 'Worker', {
			configurable: true,
			value: class {
				constructor() {
					throw new Error('worker construction failed');
				}
			}
		});
		try {
			const run = createTrainingClient().train({
				algorithm: 'linear-regression',
				data: data([0, 1], [1, 3], 1, 1)
			});
			await expect(run.result).rejects.toMatchObject({ code: 'worker-startup-failed' });
			expect((await collect(run.events)).at(-1)?.type).toBe('failed');
		} finally {
			if (descriptor) Object.defineProperty(globalThis, 'Worker', descriptor);
			else Reflect.deleteProperty(globalThis, 'Worker');
			if (sharedWorkerDescriptor)
				Object.defineProperty(globalThis, 'SharedWorker', sharedWorkerDescriptor);
			else Reflect.deleteProperty(globalThis, 'SharedWorker');
		}
	});

	test('runs linear regression in a worker and emits ordered terminal events', async () => {
		const run = createTrainingClient().train({
			algorithm: 'linear-regression',
			data: data([0, 1, 2, 3], [1, 3, 5, 7], 1, 1),
			options: { learningRate: 0.05, maxIterations: 500 }
		});
		const eventsPromise = collect(run.events);
		const wrapped = await run.result;
		const timing = await run.trainingMetrics;
		expect(Number.isFinite(timing.fitDurationMs)).toBe(true);
		expect(timing.fitDurationMs!).toBeGreaterThanOrEqual(0);
		expect(timing.fitDurationMs!).toBeLessThanOrEqual(timing.durationMs);
		expect(Object.keys(wrapped)).toEqual(['model']);
		const result = wrapped.model;
		const events = await eventsPromise;
		expect(result).toBeInstanceOf(LinearRegression);
		expect(Number(result.coef_?.iget(0))).toBeCloseTo(2, 2);
		expect(events[0]).toEqual({ type: 'phase', phase: 'queued' });
		expect(events.at(-1)).toEqual({ type: 'completed' });
		const fractions = events
			.filter(
				(event): event is Extract<TrainingEvent, { type: 'progress' }> =>
					event.type === 'progress'
			)
			.map((event) => event.fraction);
		expect(
			fractions.every((fraction, index) => index === 0 || fraction >= fractions[index - 1]!)
		).toBe(true);
		expect(fractions.at(-1)).toBe(1);
		expect(
			events.find((event) => event.type === 'progress' && event.phase === 'initializing')
		).toMatchObject({ total: 1 });
	});

	test('checks, resumes, reloads, and clears cached training state', async () => {
		const client = createTrainingClient();
		const cacheKey = `training-client-state-${crypto.randomUUID()}`;
		const makeRequest = () => ({
			algorithm: 'linear-regression' as const,
			options: { learningRate: 0.05, maxIterations: 100 },
			data: data([0, 1, 2], [1, 3, 5], 1, 1)
		});

		expect(await client.checkTrainingState(cacheKey)).toBe(false);
		const directKey = `${cacheKey}-direct`;
		expect(await client.checkTrainingState(directKey)).toBe(false);
		const direct = client.train(makeRequest(), { cacheKey: directKey });
		expect((await direct.result).model).toBeInstanceOf(LinearRegression);
		const directState = await client.checkTrainingState(directKey);
		expect(directState).toMatchObject({ status: 'completed' });
		if (directState) await directState.clear();

		const failed = createTrainingClient().train(
			{
				algorithm: 'linear-regression',
				options: { maxIterations: 2 },
				data: {
					sampleCount: 3,
					featureCount: 1,
					targetCount: 1,
					batches: (async function* () {
						yield {
							rowCount: 2,
							features: new Float64Array([0, 1]),
							targets: new Float64Array([1, 3])
						};
					})()
				}
			},
			{ cacheKey }
		);
		await expect(failed.result).rejects.toBeDefined();

		const interrupted = await client.checkTrainingState(cacheKey);
		expect(interrupted).toMatchObject({ status: 'incomplete' });
		if (!interrupted || interrupted.status !== 'incomplete')
			throw new Error('Expected incomplete state.');
		const resumed = interrupted.resume(makeRequest());
		const model = (await resumed.result).model;
		expect(model).toBeInstanceOf(LinearRegression);

		const completed = await client.checkTrainingState(cacheKey);
		expect(completed).toMatchObject({
			status: 'completed',
			result: { algorithm: 'linear-regression' }
		});
		if (!completed || completed.status !== 'completed')
			throw new Error('Expected completed state.');
		expect(completed.model).toBeInstanceOf(LinearRegression);
		expect('metrics' in completed).toBe(false);
		await completed.clear();
		expect(await client.checkTrainingState(cacheKey)).toBe(false);
	});

	test('continues training when IndexedDB result writes fail', async () => {
		const descriptor = Object.getOwnPropertyDescriptor(IDBObjectStore.prototype, 'put');
		Object.defineProperty(IDBObjectStore.prototype, 'put', {
			configurable: true,
			value: () => {
				throw new DOMException('Storage quota exceeded.', 'QuotaExceededError');
			}
		});
		try {
			const run = createTrainingClient().train(
				{ algorithm: 'linear-regression', data: data([0, 1], [1, 3], 1, 1) },
				{ cacheKey: `cache-write-failure-${crypto.randomUUID()}` }
			);
			expect((await run.result).model).toBeInstanceOf(LinearRegression);
		} finally {
			if (descriptor) Object.defineProperty(IDBObjectStore.prototype, 'put', descriptor);
			else Reflect.deleteProperty(IDBObjectStore.prototype, 'put');
		}
	});

	test('uses a dedicated orchestrator when SharedWorker cannot spawn nested workers', async () => {
		const previousCount = getDedicatedWorkerCountForTests();
		const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'SharedWorker');
		let inputConsumed = false;
		Object.defineProperty(globalThis, 'SharedWorker', {
			configurable: true,
			value: class extends EventTarget {
				readonly port: MessagePort;
				private readonly peer: MessagePort;

				constructor() {
					super();
					const channel = new MessageChannel();
					this.port = channel.port1;
					this.peer = channel.port2;
					this.peer.start();
					queueMicrotask(() =>
						this.peer.postMessage({
							type: 'ready',
							version: ORCHESTRATOR_PROTOCOL_VERSION,
							workerMode: 'fallback-required'
						})
					);
				}
			}
		});
		try {
			const run = createTrainingClient().train({
				algorithm: 'linear-regression',
				data: {
					sampleCount: 4,
					featureCount: 1,
					targetCount: 1,
					batches: (async function* () {
						inputConsumed = true;
						yield {
							rowCount: 4,
							features: new Float64Array([0, 1, 2, 3]),
							targets: new Float64Array([1, 3, 5, 7])
						};
					})()
				}
			});
			expect(inputConsumed).toBe(false);
			const result = (await run.result).model;
			expect(inputConsumed).toBe(true);
			expect(result).toBeInstanceOf(LinearRegression);
			expect(Number(result.coef_?.iget(0))).toBeCloseTo(2, 2);
			expect(getDedicatedWorkerCountForTests()).toBe(previousCount + 1);
			expect((await collect(run.events)).at(-1)?.type).toBe('completed');
		} finally {
			if (descriptor) Object.defineProperty(globalThis, 'SharedWorker', descriptor);
		}
	});

	test('uses a dedicated orchestrator when SharedWorker is unavailable', async () => {
		const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'SharedWorker');
		const previousCount = getDedicatedWorkerCountForTests();
		Reflect.deleteProperty(globalThis, 'SharedWorker');
		try {
			const run = createTrainingClient().train({
				algorithm: 'linear-regression',
				data: data([0, 1, 2], [1, 3, 5], 1, 1)
			});
			const result = (await run.result).model;
			expect(result).toBeInstanceOf(LinearRegression);
			expect(getDedicatedWorkerCountForTests()).toBe(previousCount + 1);
		} finally {
			if (descriptor) Object.defineProperty(globalThis, 'SharedWorker', descriptor);
		}
	});

	test('fails clearly when neither shared nor dedicated workers are available', async () => {
		const sharedDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'SharedWorker');
		const workerDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
		Reflect.deleteProperty(globalThis, 'SharedWorker');
		Reflect.deleteProperty(globalThis, 'Worker');
		try {
			const run = createTrainingClient().train({
				algorithm: 'linear-regression',
				data: data([0, 1], [1, 3], 1, 1)
			});
			await expect(run.result).rejects.toMatchObject({
				code: 'environment-not-supported',
				message: expect.stringContaining('dedicated workers')
			});
		} finally {
			if (sharedDescriptor)
				Object.defineProperty(globalThis, 'SharedWorker', sharedDescriptor);
			if (workerDescriptor) Object.defineProperty(globalThis, 'Worker', workerDescriptor);
		}
	});

	test('serializes dedicated orchestrators and releases the origin lock after cancellation', async () => {
		let releaseFirst!: () => void;
		let firstInputPaused!: () => void;
		const firstPaused = new Promise<void>((resolve) => (firstInputPaused = resolve));
		const firstGate = new Promise<void>((resolve) => (releaseFirst = resolve));
		let secondInputStarted = false;
		const controller = new AbortController();
		const sharedWorkerDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'SharedWorker');
		Reflect.deleteProperty(globalThis, 'SharedWorker');
		try {
			const first = createTrainingClient().train(
				{
					algorithm: 'linear-regression',
					data: {
						sampleCount: 2,
						featureCount: 1,
						targetCount: 1,
						batches: (async function* () {
							yield {
								rowCount: 2,
								features: new Float64Array([0, 1]),
								targets: new Float64Array([1, 3])
							};
							firstInputPaused();
							await firstGate;
						})()
					}
				},
				{ signal: controller.signal }
			);
			const second = createTrainingClient().train({
				algorithm: 'linear-regression',
				data: {
					sampleCount: 2,
					featureCount: 1,
					targetCount: 1,
					batches: (async function* () {
						secondInputStarted = true;
						yield {
							rowCount: 2,
							features: new Float64Array([0, 1]),
							targets: new Float64Array([1, 3])
						};
					})()
				}
			});
			await firstPaused;
			await Promise.resolve();
			expect(secondInputStarted).toBe(false);
			controller.abort();
			await expect(first.result).rejects.toMatchObject({ name: 'AbortError' });
			(await second.result).model;
			expect(secondInputStarted).toBe(true);
		} finally {
			if (sharedWorkerDescriptor)
				Object.defineProperty(globalThis, 'SharedWorker', sharedWorkerDescriptor);
			releaseFirst();
		}
	});

	test('reports the missing Web Locks requirement clearly', async () => {
		const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
		Object.defineProperty(globalThis, 'navigator', {
			configurable: true,
			value: {}
		});
		try {
			const run = createTrainingClient().train({
				algorithm: 'linear-regression',
				data: data([0, 1], [1, 3], 1, 1)
			});
			await expect(run.result).rejects.toMatchObject({
				code: 'environment-not-supported',
				message: expect.stringContaining('Web Locks API is required')
			});
		} finally {
			if (descriptor) Object.defineProperty(globalThis, 'navigator', descriptor);
		}
	});

	test('forwards an orchestrator crash as a failed run', async () => {
		const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'SharedWorker');
		Object.defineProperty(globalThis, 'SharedWorker', {
			configurable: true,
			value: class extends EventTarget {
				readonly port: EventTarget & {
					close: () => void;
					start: () => void;
					postMessage: (message: { readonly type: string }) => void;
				};

				constructor() {
					super();
					const port = new EventTarget() as EventTarget & {
						close: () => void;
						start: () => void;
						postMessage: (message: { readonly type: string }) => void;
					};
					port.close = () => {};
					port.start = () => {};
					port.postMessage = (message) => {
						if (message.type === 'run-start')
							queueMicrotask(() =>
								this.dispatchEvent(
									Object.assign(new Event('error'), {
										message: 'simulated crash'
									})
								)
							);
					};
					this.port = port;
					queueMicrotask(() => {
						port.dispatchEvent(
							new MessageEvent('message', {
								data: { type: 'ready', version: ORCHESTRATOR_PROTOCOL_VERSION }
							})
						);
					});
				}
			}
		});
		try {
			const run = createTrainingClient().train({
				algorithm: 'linear-regression',
				data: data([0, 1], [1, 3], 1, 1)
			});
			await expect(run.result).rejects.toMatchObject({ code: 'worker-crashed' });
			expect((await collect(run.events)).at(-1)?.type).toBe('failed');
		} finally {
			if (descriptor) Object.defineProperty(globalThis, 'SharedWorker', descriptor);
			else Reflect.deleteProperty(globalThis, 'SharedWorker');
		}
	});

	test('trains SVC in a worker and returns state that can be hydrated in the main realm', async () => {
		const cacheKey = `cached-svc-${crypto.randomUUID()}`;
		const run = createTrainingClient().train(
			{
				algorithm: 'support-vector-classifier',
				data: data([-2, -1, 1, 2], [0, 0, 1, 1], 1, 1),
				classLabels: ['negative', 'positive'],
				options: { kernel: 'linear', C: 2 }
			},
			{ cacheKey }
		);
		const result = (await run.result).model;
		const events = await collect(run.events);
		expect(result).toBeInstanceOf(SVC);
		expect(result.predict([[-3], [3]])).toEqual(['negative', 'positive']);
		const cached = await createTrainingClient().checkTrainingState(cacheKey);
		expect(cached).toMatchObject({ status: 'completed' });
		if (!cached || cached.status !== 'completed')
			throw new Error('Expected cached SVC result.');
		expect(cached.model).toBeInstanceOf(SVC);
		await cached.clear();
		result.dispose();
		if (cached && cached.status === 'completed' && cached.model instanceof SVC)
			cached.model.dispose();
		expect(events.at(-1)?.type).toBe('completed');
	});

	test('trains SVR with batches and returns portable model state', async () => {
		const run = createTrainingClient().train({
			algorithm: 'support-vector-regressor',
			data: {
				sampleCount: 4,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {
					yield {
						rowCount: 2,
						features: new Float64Array([0, 1]),
						targets: new Float64Array([1, 3])
					};
					yield {
						rowCount: 2,
						features: new Float64Array([2, 3]),
						targets: new Float64Array([5, 7])
					};
				})()
			},
			options: { kernel: 'linear', C: 10, epsilon: 0.01 }
		});
		const result = (await run.result).model;
		expect(result).toBeInstanceOf(SVR);
		expect(Number(result.predict([[4]]).iget(0))).toBeCloseTo(9, 0);
		result.dispose();
	});

	test('fails with environment-not-supported in a non-isolated worker realm', async () => {
		const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'crossOriginIsolated');
		Object.defineProperty(globalThis, 'crossOriginIsolated', {
			configurable: true,
			value: false
		});
		try {
			const run = createTrainingClient().train({
				algorithm: 'support-vector-classifier',
				data: data([-2, -1, 1, 2], [0, 0, 1, 1], 1, 1),
				classLabels: ['negative', 'positive'],
				options: { kernel: 'linear' }
			});
			await expect(run.result).rejects.toMatchObject({
				code: 'environment-not-supported'
			});
		} finally {
			if (descriptor) Object.defineProperty(globalThis, 'crossOriginIsolated', descriptor);
			else Reflect.deleteProperty(globalThis, 'crossOriginIsolated');
		}
	});

	test('switches worker runtimes across queued SVM and numerical jobs', async () => {
		const client = createTrainingClient();
		const classifierRun = client.train({
			algorithm: 'support-vector-classifier',
			data: data([-2, -1, 1, 2], [0, 0, 1, 1], 1, 1),
			classLabels: ['positive', 'negative', 'unused'],
			options: { kernel: 'linear' }
		});
		const numericalRun = client.train({
			algorithm: 'linear-regression',
			data: data([0, 1, 2], [1, 3, 5], 1, 1),
			options: { maxIterations: 200 }
		});
		const regressorRun = client.train({
			algorithm: 'support-vector-regressor',
			data: data([0, 1, 2, 3], [1, 3, 5, 7], 1, 1),
			options: { kernel: 'linear', C: 10 }
		});

		const classifierResult = (await classifierRun.result).model;
		expect(classifierResult.predict([[-3], [3]])).toEqual(['positive', 'negative']);
		classifierResult.dispose();
		expect((await numericalRun.result).model).toBeInstanceOf(LinearRegression);
		const regressorResult = (await regressorRun.result).model;
		expect(regressorResult).toBeInstanceOf(SVR);
	});

	test('rejects invalid dimensions and non-finite input', async () => {
		const invalidDimensions = createTrainingClient().train({
			algorithm: 'linear-regression',
			data: data([1], [1], 1, 2)
		});
		await expect(invalidDimensions.result).rejects.toMatchObject({
			code: 'invalid-request'
		});
		const invalidNumber = createTrainingClient().train({
			algorithm: 'pca',
			data: data([1, Number.NaN, 2, 3], undefined, 2, 0)
		});
		await expect(invalidNumber.result).rejects.toMatchObject({
			code: 'invalid-request'
		});
	});

	test('rejects missing targets, invalid class indices, and incomplete streams', async () => {
		const missingTargets = createTrainingClient().train({
			algorithm: 'linear-regression',
			data: data([1], undefined, 1, 1)
		});
		await expect(missingTargets.result).rejects.toMatchObject({
			code: 'invalid-request'
		});

		const invalidClass = createTrainingClient().train({
			algorithm: 'logistic-regression',
			data: data([1], [2], 1, 1)
		});
		await expect(invalidClass.result).rejects.toMatchObject({
			code: 'invalid-request'
		});

		const singleClassSvm = createTrainingClient().train({
			algorithm: 'support-vector-classifier',
			data: data([1, 2], [0, 0], 1, 1),
			classLabels: ['only', 'unused']
		});
		await expect(singleClassSvm.result).rejects.toMatchObject({
			code: 'invalid-request'
		});

		const incomplete = createTrainingClient().train({
			algorithm: 'pca',
			data: {
				sampleCount: 3,
				featureCount: 1,
				targetCount: 0,
				batches: (async function* () {
					yield { rowCount: 2, features: new Float64Array([1, 2]) };
				})()
			}
		});
		await expect(incomplete.result).rejects.toMatchObject({
			code: 'invalid-request'
		});
	});

	test('cancels a pre-aborted run without creating workers', async () => {
		const controller = new AbortController();
		controller.abort();
		const run = createTrainingClient().train(
			{ algorithm: 'linear-regression', data: data([1], [1], 1, 1) },
			{ signal: controller.signal }
		);
		await expect(run.result).rejects.toMatchObject({ name: 'AbortError' });
		const events = await collect(run.events);
		expect(events.at(-1)).toEqual({ type: 'cancelled' });
	});

	test('cancels a running LinearRegression fit using the worker cancellation path', async () => {
		const sampleCount = 4096;
		const features = new Float64Array(sampleCount * 2);
		const targets = new Float64Array(sampleCount);
		for (let row = 0; row < sampleCount; row += 1) {
			features[row * 2] = row / sampleCount;
			features[row * 2 + 1] = (row % 17) / 17;
			targets[row] = 2 * features[row * 2]! - features[row * 2 + 1]!;
		}
		const controller = new AbortController();
		const client = createTrainingClient();
		const cacheKey = `cancelled-cache-${crypto.randomUUID()}`;
		const run = client.train(
			{
				algorithm: 'linear-regression',
				options: { solver: 'sgd', maxIter: 1000, tol: 0 },
				data: {
					sampleCount,
					featureCount: 2,
					targetCount: 1,
					batches: (async function* () {
						yield { rowCount: sampleCount, features, targets };
					})()
				}
			},
			{ signal: controller.signal, cacheKey }
		);
		const eventsPromise = (async () => {
			const events: TrainingEvent[] = [];
			for await (const event of run.events) {
				events.push(event);
				if (event.type === 'progress' && event.phase === 'training') controller.abort();
			}
			return events;
		})();

		await expect(run.result).rejects.toMatchObject({ name: 'AbortError' });
		expect((await eventsPromise).at(-1)).toEqual({ type: 'cancelled' });
		let state: Awaited<ReturnType<typeof client.checkTrainingState>> | undefined;
		for (let attempt = 0; attempt < 50; attempt += 1) {
			state = await client.checkTrainingState(cacheKey);
			if (state === false) break;
			await new Promise((resolve) => setTimeout(resolve, 10));
		}
		expect(state).toBe(false);
	});

	test('removes an aborted queued command without interrupting the active command', async () => {
		let release!: () => void;
		const gate = new Promise<void>((resolve) => {
			release = resolve;
		});
		const client = createTrainingClient();
		const active = client.train({
			algorithm: 'linear-regression',
			data: {
				sampleCount: 2,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {
					await gate;
					yield {
						rowCount: 2,
						features: new Float64Array([0, 1]),
						targets: new Float64Array([1, 3])
					};
				})()
			},
			options: { maxIterations: 2 }
		});
		const controller = new AbortController();
		const queued = client.train(
			{ algorithm: 'pca', data: data([1, 2, 3, 4], undefined, 2, 0) },
			{ signal: controller.signal }
		);
		controller.abort();
		await expect(queued.result).rejects.toMatchObject({ name: 'AbortError' });
		const queuedEvents = await collect(queued.events);
		expect(queuedEvents).toEqual([{ type: 'phase', phase: 'queued' }, { type: 'cancelled' }]);
		release();
		expect((await active.result).model).toBeInstanceOf(LinearRegression);
	});

	test('processes training runs in FIFO order', async () => {
		let releaseFirst!: () => void;
		let markFirstStarted!: () => void;
		let markSecondStarted!: () => void;
		const firstGate = new Promise<void>((resolve) => (releaseFirst = resolve));
		const firstStarted = new Promise<void>((resolve) => (markFirstStarted = resolve));
		const secondStarted = new Promise<void>((resolve) => (markSecondStarted = resolve));
		const client = createTrainingClient();
		const first = client.train({
			algorithm: 'linear-regression',
			data: {
				sampleCount: 2,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {
					markFirstStarted();
					await firstGate;
					yield {
						rowCount: 2,
						features: new Float64Array([0, 1]),
						targets: new Float64Array([1, 3])
					};
				})()
			}
		});
		await firstStarted;
		const second = client.train({
			algorithm: 'linear-regression',
			data: {
				sampleCount: 2,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {
					markSecondStarted();
					yield {
						rowCount: 2,
						features: new Float64Array([0, 1]),
						targets: new Float64Array([2, 4])
					};
				})()
			}
		});
		const timeline: string[] = [];
		const observe = async (name: string, events: AsyncIterable<TrainingEvent>) => {
			for await (const event of events) {
				if (event.type === 'phase' && event.phase === 'loading-data')
					timeline.push(`${name}:loading`);
				if (event.type === 'completed') timeline.push(`${name}:completed`);
			}
		};
		const firstEvents = observe('first', first.events);
		const secondEvents = observe('second', second.events);
		await new Promise((resolve) => setTimeout(resolve, 20));
		expect(timeline).not.toContain('second:loading');
		releaseFirst();
		await Promise.all([first.result, second.result, firstEvents, secondEvents]);
		await secondStarted;
		expect(timeline.indexOf('first:completed')).toBeLessThan(
			timeline.indexOf('second:loading')
		);
	});

	test('queue wait is reported separately from orchestrator training duration', async () => {
		let releaseFirst!: () => void;
		let markFirstStarted!: () => void;
		const gate = new Promise<void>((resolve) => {
			releaseFirst = resolve;
		});
		const firstStarted = new Promise<void>((resolve) => {
			markFirstStarted = resolve;
		});
		const client = createTrainingClient();
		const first = client.train({
			algorithm: 'linear-regression',
			data: {
				sampleCount: 2,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {
					markFirstStarted();
					await gate;
					yield {
						rowCount: 2,
						features: new Float64Array([0, 1]),
						targets: new Float64Array([1, 3])
					};
				})()
			}
		});
		try {
			await firstStarted;
			const second = client.train({
				algorithm: 'linear-regression',
				data: data([0, 1], [1, 3], 1, 1)
			});
			const observed = (async () => {
				const events: TrainingEvent[] = [];
				for await (const event of second.events) events.push(event);
				return events;
			})();
			await new Promise<void>((resolve) => setTimeout(resolve, 300));
			releaseFirst();
			const [, , metrics, events, firstEvents] = await Promise.all([
				first.result,
				second.result,
				second.trainingMetrics,
				observed,
				collect(first.events)
			]);
			expect(
				firstEvents.filter((event) => event.type === 'queue' && event.state === 'waiting')
			).toHaveLength(0);
			expect(
				firstEvents.filter((event) => event.type === 'queue' && event.state === 'started')
			).toHaveLength(1);
			expect(
				firstEvents.filter((event) => event.type === 'phase' && event.phase === 'queued')
			).toHaveLength(1);
			const started = events.find(
				(event) => event.type === 'queue' && event.state === 'started'
			);
			expect(started?.type === 'queue' && started.state === 'started').toBe(true);
			if (started?.type !== 'queue' || started.state !== 'started')
				throw new Error('Missing queue start');
			expect(started.waitedMs).toBeGreaterThanOrEqual(250);
			expect(metrics.durationMs).toBeLessThan(started.waitedMs);
			expect(
				events.filter((event) => event.type === 'phase' && event.phase === 'queued')
			).toHaveLength(1);
			expect(
				events.findIndex((event) => event.type === 'queue' && event.state === 'started')
			).toBeLessThan(
				events.findIndex(
					(event) => event.type === 'phase' && event.phase === 'loading-data'
				)
			);
		} finally {
			releaseFirst();
		}
	});

	test('cancels a running SVC fit and emits a terminal cancellation event', async () => {
		const sampleCount = 3000;
		const features = new Float64Array(sampleCount);
		const targets = new Float64Array(sampleCount);
		for (let index = 0; index < sampleCount; index++) {
			features[index] = index - sampleCount / 2;
			targets[index] = features[index]! < 0 ? 0 : 1;
		}
		const controller = new AbortController();
		const run = createTrainingClient().train(
			{
				algorithm: 'support-vector-classifier',
				classLabels: [0, 1],
				options: { kernel: 'rbf', gamma: 0.01 },
				data: {
					sampleCount,
					featureCount: 1,
					targetCount: 1,
					batches: (async function* () {
						yield { rowCount: sampleCount, features, targets };
					})()
				}
			},
			{ signal: controller.signal }
		);
		const eventsPromise = (async () => {
			const events: TrainingEvent[] = [];
			for await (const event of run.events) {
				events.push(event);
				if (
					event.type === 'progress' &&
					event.phase === 'training' &&
					!controller.signal.aborted
				)
					controller.abort();
			}
			return events;
		})();

		await expect(run.result).rejects.toMatchObject({ name: 'AbortError' });
		const events = await eventsPromise;
		expect(events.at(-1)).toEqual({ type: 'cancelled' });
	});

	test('serializes MLP, k-means, and PCA commands through the same client', async () => {
		const client = createTrainingClient();
		const classifier = client.train({
			algorithm: 'mlp-classifier',
			data: data([0, 0, 0, 1, 1, 0, 1, 1], [0, 1, 1, 0], 2, 1),
			classLabels: ['negative', 'positive'],
			options: { hiddenLayerSizes: [3], maxIter: 2, randomState: 5 }
		});
		const regressor = client.train({
			algorithm: 'mlp-regressor',
			data: data([0, 0, 1, 1, 2, 2], [0, 1, 2], 2, 1),
			options: { hiddenLayerSizes: [2], maxIter: 2, randomState: 5 }
		});
		const clustering = client.train({
			algorithm: 'k-means',
			data: data([0, 0, 1, 0, 10, 10, 11, 10], undefined, 2, 0),
			options: { nClusters: 2, maxIterations: 10 }
		});
		const pca = client.train({
			algorithm: 'pca',
			data: data([1, 5, 2, 5, 3, 5], undefined, 2, 0),
			options: { nComponents: 1, scale: true }
		});

		expect((await classifier.result).model.predict([[0, 0]])).toHaveLength(1);
		expect((await regressor.result).model.predict([[0, 0]]).shape[0]).toBe(1);
		const clusteringResult = (await clustering.result).model;
		expect(clusteringResult).toBeInstanceOf(KMeans);
		expect(clusteringResult.labels_?.size).toBe(4);
		const pcaResult = (await pca.result).model;
		expect(pcaResult).toBeInstanceOf(PCA);
		const principal = pcaResult;
		if (principal.transformed === null) throw new Error('Missing transformed data');
		expect(principal.transformed.shape).toEqual([3, 1]);
		expect(Array.from(principal.transformed.data as Float64Array).every(Number.isFinite)).toBe(
			true
		);
		expect(principal.transform([[4, 5]]).shape).toEqual([1, 1]);
		const restoredPCA = PCA.fromJSON(JSON.parse(JSON.stringify(principal)));
		expect(restoredPCA.transform([[4, 5]]).shape).toEqual([1, 1]);
	});

	test('fits and hydrates a PCA regression pipeline with reusable transform state', async () => {
		const run = createTrainingClient().train({
			algorithm: 'pca-pipeline',
			pcaOptions: { nComponents: 1 },
			estimator: { algorithm: 'linear-regression' },
			data: data([0, 0, 1, 1, 2, 2, 3, 3], [1, 3, 5, 7], 2, 1)
		});
		const pipeline = (await run.result).model;
		const events: TrainingEvent[] = [];
		for await (const event of run.events) events.push(event);
		expect(
			events.filter((event) => event.type === 'queue' && event.state === 'started')
		).toHaveLength(1);
		const timing = await run.trainingMetrics;
		expect(Number.isFinite(timing.fitDurationMs)).toBe(true);
		expect(timing.fitDurationMs!).toBeGreaterThanOrEqual(0);
		expect(timing.fitDurationMs!).toBeLessThanOrEqual(timing.durationMs);
		expect(pipeline).toBeInstanceOf(PCAPipeline);
		expect((pipeline.predict([[4, 4]]) as { shape: readonly number[] }).shape).toEqual([1]);
		const restored = await PCAPipeline.fromJSON(JSON.parse(JSON.stringify(pipeline)));
		expect(
			Number((restored.predict([[4, 4]]) as { iget(index: number): unknown }).iget(0))
		).toBeCloseTo(
			Number((pipeline.predict([[4, 4]]) as { iget(index: number): unknown }).iget(0)),
			8
		);
	});

	test('tunes and hydrates a PCA pipeline without exposing fit timing on tuning', async () => {
		const client = createTrainingClient();
		const key = `pca-tuning-timing-${crypto.randomUUID()}`;
		const run = client.train(
			{
				algorithm: 'hyperparameter-tuning',
				targetAlgorithm: 'pca-pipeline',
				pipelineEstimator: { algorithm: 'linear-regression' },
				data: data(
					[0, 1, 1, 0, 2, 1, 3, 0, 4, 1, 5, 0, 6, 1, 7, 0],
					[0, 1, 2, 3, 4, 5, 6, 7],
					2,
					1
				),
				trainingSampleCount: 6,
				validationSampleCount: 2,
				searchSpace: {
					'pca.nComponents': { kind: 'categorical', values: [1, 2] },
					'estimator.alpha': { kind: 'categorical', values: [0, 0.1] }
				},
				scoring: 'r2',
				strategy: { kind: 'random-search', nTrials: 2, randomState: 4 }
			},
			{ cacheKey: key }
		);
		const result = await run.result;
		const events: TrainingEvent[] = [];
		for await (const event of run.events) events.push(event);
		expect(
			events.filter((event) => event.type === 'queue' && event.state === 'started')
		).toHaveLength(1);
		expect((await run.trainingMetrics).fitDurationMs).toBeUndefined();
		expect(result.bestModel).toBeInstanceOf(PCAPipeline);
		const predictions = result.bestModel.predict([
			[6, 1],
			[7, 0]
		]);
		expect(predictions.shape).toEqual([2]);
		expect(Number.isFinite(Number(predictions.iget(0)))).toBe(true);
		expect(Number.isFinite(Number(predictions.iget(1)))).toBe(true);
		expect(result.trials).toHaveLength(2);
		for (const trial of result.trials) {
			expect(trial.status).toBe('completed');
			expect(Number.isFinite(trial.durationMs)).toBe(true);
			expect(Number.isFinite(trial.score)).toBe(true);
		}
		const stored = await client.checkTrainingState(key);
		if (
			!stored ||
			stored.status !== 'completed' ||
			stored.result.algorithm !== 'hyperparameter-tuning'
		)
			throw new Error('Expected portable tuning result');
		expect(stored.result.bestResult.algorithm).toBe('pca-pipeline');
		await stored.clear();
	});

	test('PCA transforms and inversely reconstructs new full-rank rows and validates imported state', async () => {
		const pca = (
			await createTrainingClient().train({
				algorithm: 'pca',
				options: { nComponents: 2, scale: true },
				data: data([0, 2, 1, 4, 2, 7, 3, 9], undefined, 2, 0)
			}).result
		).model;
		const input = [[4, 12]];
		const reconstructed = pca.inverseTransform(pca.transform(input));
		expect(Number(reconstructed.iget(0))).toBeCloseTo(input[0]![0]!, 9);
		expect(Number(reconstructed.iget(1))).toBeCloseTo(input[0]![1]!, 9);
		const state = pca.toJSON();
		expect(() => PCA.fromJSON({ ...state, standardDeviation: [0, 1] })).toThrow('dimensions');
	});

	test('rejects a PCA pipeline with an incompatible MultinomialNB estimator', async () => {
		const run = createTrainingClient().train({
			algorithm: 'pca-pipeline',
			pcaOptions: { nComponents: 1 },
			estimator: { algorithm: 'multinomial-nb' },
			data: data([0, 0, 1, 1, 2, 2], [0, 1, 1], 2, 1)
		} as never);
		await expect(run.result).rejects.toMatchObject({ code: 'invalid-request' });
	});

	test('trains and hydrates every added estimator family in compute workers', async () => {
		const client = createTrainingClient();
		const regressionData = () => data([0, 1, 2, 3], [0, 1, 4, 9], 1, 1);
		const classificationData = () => data([0, 0, 1, 0, 2, 1, 3, 1], [0, 0, 1, 1], 2, 1);
		const polynomial = client.train({
			algorithm: 'polynomial-regression',
			data: regressionData(),
			options: { degree: 2 }
		});
		const treeClassifier = client.train({
			algorithm: 'decision-tree-classifier',
			data: classificationData(),
			classLabels: ['left', 'right'],
			options: { maxDepth: 2 }
		});
		const treeRegressor = client.train({
			algorithm: 'decision-tree-regressor',
			data: regressionData(),
			options: { maxDepth: 2 }
		});
		const neighborsClassifier = client.train({
			algorithm: 'k-neighbors-classifier',
			data: classificationData(),
			classLabels: ['left', 'right'],
			options: { nNeighbors: 1 }
		});
		const neighborsRegressor = client.train({
			algorithm: 'k-neighbors-regressor',
			data: regressionData(),
			options: { nNeighbors: 1 }
		});
		const gaussian = client.train({
			algorithm: 'gaussian-nb',
			data: classificationData(),
			classLabels: ['left', 'right']
		});
		const multinomial = client.train({
			algorithm: 'multinomial-nb',
			data: classificationData(),
			classLabels: ['left', 'right']
		});
		const bernoulli = client.train({
			algorithm: 'bernoulli-nb',
			data: classificationData(),
			classLabels: ['left', 'right']
		});
		const wrapped = await Promise.all([
			polynomial.result,
			treeClassifier.result,
			treeRegressor.result,
			neighborsClassifier.result,
			neighborsRegressor.result,
			gaussian.result,
			multinomial.result,
			bernoulli.result
		]);
		for (const result of wrapped) expect(Object.keys(result)).toEqual(['model']);
		const [
			{ model: poly },
			{ model: classifier },
			{ model: treeReg },
			{ model: knnClassifier },
			{ model: knnRegressor },
			{ model: gnb },
			{ model: mnb },
			{ model: bnb }
		] = wrapped;
		expect(Number(poly.predict([[4]]).iget(0))).toBeCloseTo(16, 0);
		expect(
			classifier.predict([
				[0, 0],
				[3, 1]
			])
		).toEqual(['left', 'right']);
		expect(treeReg.predict([[3]])).toBeDefined();
		expect(knnClassifier.predict([[0, 0]])).toEqual(['left']);
		expect(knnRegressor.predict([[2]])).toBeDefined();
		expect(gnb.predict([[0, 0]])).toEqual(['left']);
		expect(mnb.predict([[0, 0]])).toEqual(['left']);
		expect(bnb.predict([[0, 0]])).toEqual(['left']);
	});

	test('uses several ordered compute shards for large k-neighbors training and transfers ownership', async () => {
		const sampleCount = 4096;
		const features = new Float64Array(sampleCount);
		const targets = new Float64Array(sampleCount);
		for (let row = 0; row < sampleCount; row += 1) {
			features[row] = row;
			targets[row] = row % 2;
		}
		const source = {
			sampleCount,
			featureCount: 1,
			targetCount: 1,
			batches: (async function* () {
				yield { rowCount: sampleCount, features, targets };
			})()
		};
		const run = createTrainingClient().train({
			algorithm: 'k-neighbors-classifier',
			data: source,
			classLabels: ['even', 'odd'],
			options: { nNeighbors: 1 }
		});
		const eventsPromise = collect(run.events);
		const model = (await run.result).model;
		const events = await eventsPromise;
		const initializing = events.find(
			(event) => event.type === 'progress' && event.phase === 'initializing'
		);
		expect(initializing?.type === 'progress' ? initializing.total : 0).toBeGreaterThan(1);
		expect(model.nSamplesFit_).toBe(sampleCount);
		expect(features.byteLength).toBe(0);
		expect(targets.byteLength).toBe(0);
	});

	test('scores tree feature candidates across multiple workers and reduces ties deterministically', async () => {
		const sampleCount = 2048;
		const features = new Float64Array(sampleCount * 2);
		const targets = new Float64Array(sampleCount);
		for (let row = 0; row < sampleCount; row += 1) {
			const value = row - sampleCount / 2;
			features[row * 2] = value;
			features[row * 2 + 1] = -value;
			targets[row] = value < 0 ? 0 : 1;
		}
		const run = createTrainingClient().train({
			algorithm: 'decision-tree-classifier',
			classLabels: ['negative', 'positive'],
			options: { maxDepth: 2, criterion: 'entropy' },
			data: {
				sampleCount,
				featureCount: 2,
				targetCount: 1,
				batches: (async function* () {
					yield { rowCount: sampleCount, features, targets };
				})()
			}
		});
		const eventsPromise = collect(run.events);
		const model = (await run.result).model;
		const events = await eventsPromise;
		const initializing = events.find(
			(event) => event.type === 'progress' && event.phase === 'initializing'
		);
		expect(initializing?.type === 'progress' ? initializing.total : 0).toBeGreaterThan(1);
		expect(
			model.predict([
				[-1, 1],
				[1, -1]
			])
		).toEqual(['negative', 'positive']);
		expect(features.byteLength).toBe(0);
		expect(targets.byteLength).toBe(0);
	});

	test('applies logistic L2, intercept, tolerance, and iteration alias options in the worker', async () => {
		const X = [[-2], [-1], [1], [2]];
		const y = [0, 0, 1, 1];
		const options = {
			penalty: 'l2' as const,
			C: 2,
			fitIntercept: false,
			solver: 'sgd' as const,
			learningRate: 0.1,
			maxIter: 20,
			tol: 0.00001
		};
		const worker = (
			await createTrainingClient().train({
				algorithm: 'logistic-regression',
				options,
				data: data([-2, -1, 1, 2], y, 1, 1)
			}).result
		).model;
		expect(worker.predict(X)).toEqual(y);
		expect(Number(worker.coef_?.iget(0))).toBeGreaterThan(0);
		expect(worker.getBias()).toBe(0);
		expect(worker.getTrainingHistory()).toHaveLength(options.maxIter);
	});

	test('rejects options that public estimator types no longer claim to support', async () => {
		const unsupportedMlp = createTrainingClient().train({
			algorithm: 'mlp-regressor',
			options: { solver: 'invalid' } as never,
			data: data([0, 1], [0, 1], 1, 1)
		});
		await expect(unsupportedMlp.result).rejects.toMatchObject({ code: 'invalid-request' });
		const unsupportedLogistic = createTrainingClient().train({
			algorithm: 'logistic-regression',
			options: { multiClass: 'ovo' } as never,
			data: data([-1, 1], [0, 1], 1, 1)
		});
		await expect(unsupportedLogistic.result).rejects.toMatchObject({ code: 'invalid-request' });
	});

	test('returns bestTrialId and foldScores through the state cache, and tolerates legacy entries', async () => {
		const isTuning = (
			model: FittedModelFor<TrainingAlgorithm>
		): model is TuningResult<'linear-regression'> =>
			typeof model === 'object' && model !== null && 'trials' in model;
		const request = () => ({
			algorithm: 'hyperparameter-tuning' as const,
			targetAlgorithm: 'linear-regression' as const,
			data: data([0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7], 1, 1),
			trainingSampleCount: 6,
			validationSampleCount: 2,
			baseOptions: { solver: 'ols' as const },
			searchSpace: { alpha: { kind: 'categorical' as const, values: [0, 0.1] } },
			scoring: 'r2' as const,
			strategy: { kind: 'random-search' as const, nTrials: 2 }
		});
		const key = `tuning-fields-${crypto.randomUUID()}`;
		const fresh = await createTrainingClient().train(request(), { cacheKey: key }).result;
		fresh.bestModel.dispose?.();
		const stored = await createTrainingClient().checkTrainingState(key);
		if (!stored || stored.status !== 'completed') throw new Error('Expected completed state.');
		if (stored.result.algorithm !== 'hyperparameter-tuning' || !isTuning(stored.model))
			throw new Error('Expected tuning result.');
		expect(stored.result.bestTrialId).toBe(fresh.bestTrialId);
		expect(stored.model.bestTrialId).toBe(fresh.bestTrialId);
		expect(fresh.bestTrialId).toBeDefined();
		for (const trial of stored.result.trials) expect(trial.foldScores?.length).toBe(1);
		for (const trial of stored.model.trials) expect(trial.foldScores?.length).toBe(1);
		await stored.clear();

		const legacyKey = `tuning-legacy-${crypto.randomUUID()}`;
		const original = TrainingStateCache.prototype.markCompleted;
		const spy = spyOn(TrainingStateCache.prototype, 'markCompleted').mockImplementation(
			async function (this: TrainingStateCache, key, metadata, result, metrics) {
				if (result.algorithm !== 'hyperparameter-tuning')
					return original.call(this, key, metadata, result, metrics);
				const { bestTrialId: _dropped, ...rest } = result;
				const trials = result.trials.map(({ foldScores: _scores, ...trial }) => trial);
				return original.call(this, key, metadata, { ...rest, trials }, metrics);
			}
		);
		try {
			await createTrainingClient().train(request(), { cacheKey: legacyKey }).result;
		} finally {
			spy.mockRestore();
		}
		const legacy = await createTrainingClient().checkTrainingState(legacyKey);
		if (!legacy || legacy.status !== 'completed') throw new Error('Expected completed state.');
		if (legacy.result.algorithm !== 'hyperparameter-tuning' || !isTuning(legacy.model))
			throw new Error('Expected tuning result.');
		expect(legacy.result.bestTrialId).toBeUndefined();
		expect('bestTrialId' in legacy.result).toBe(false);
		expect('bestTrialId' in legacy.model).toBe(false);
		for (const trial of legacy.result.trials) expect(trial.foldScores).toBeUndefined();
		for (const trial of legacy.model.trials) expect(trial.foldScores).toBeUndefined();
		await legacy.clear();
	});
});

describe('live metrics request admission', () => {
	test('rejects invalid values and placements before reading the provider', async () => {
		let loads = 0;
		const provider = {
			sampleCount: 4,
			featureCount: 2,
			targetCount: 1,
			async load() {
				loads++;
			}
		};
		const requests = [
			{ algorithm: 'linear-regression', data: provider, liveMetrics: 'yes' },
			{
				algorithm: 'pca-pipeline',
				data: provider,
				estimator: { algorithm: 'linear-regression', liveMetrics: true }
			},
			{ algorithm: 'hyperparameter-tuning', data: provider, liveMetrics: false }
		];
		for (const request of requests) {
			const run = createTrainingClient().train(
				request as unknown as import('./types').TrainingRequest
			);
			await expect(run.result).rejects.toMatchObject({ code: 'invalid-request' });
		}
		expect(loads).toBe(0);
	});
	test('preserves ordinary and pipeline results with the flag on and off', async () => {
		const input = () => data([-2, -1, -1, -2, 1, 2, 2, 1], [-3, -3, 3, 3], 2, 1);
		for (const pipeline of [false, true]) {
			const fit = async (liveMetrics: boolean) => {
				const request = pipeline
					? {
							algorithm: 'pca-pipeline' as const,
							pcaOptions: { nComponents: 1 },
							estimator: {
								algorithm: 'mlp-regressor' as const,
								options: { hiddenLayerSizes: [2], maxIter: 2, randomState: 5 }
							},
							data: input(),
							liveMetrics
						}
					: {
							algorithm: 'mlp-regressor' as const,
							options: { hiddenLayerSizes: [2], maxIter: 2, randomState: 5 },
							data: input(),
							liveMetrics
						};
				const run = createTrainingClient().train(request);
				const events = collect(run.events);
				const result = await run.result;
				return {
					state: result.model.toJSON(),
					events: await events,
					timing: await run.trainingMetrics
				};
			};
			const off = await fit(false);
			const on = await fit(true);
			expect(on.state).toEqual(off.state);
			expect(
				off.events
					.filter((event) => event.type === 'progress')
					.every(
						(event) =>
							event.type === 'progress' &&
							(!event.metrics ||
								Object.keys(event.metrics).every((key) => key === 'loss'))
					)
			).toBe(true);
			for (const { timing } of [off, on]) {
				expect(Number.isFinite(timing.fitDurationMs)).toBe(true);
				expect(timing.fitDurationMs!).toBeGreaterThanOrEqual(0);
				expect(timing.fitDurationMs!).toBeLessThanOrEqual(timing.durationMs);
			}
		}
	});
});

describe('tree KNN integration', () => {
	test('hydrates exact worker indexes and compact JSON for both estimators', async () => {
		const neighbors = (model: {
			kneighbors(input: number[][]): {
				distances: import('../types').NumericTensor;
				indices: import('../types').NumericTensor;
			};
		}) => {
			const result = model.kneighbors([[0], [3]]);
			return [result.distances.tolist(), result.indices.tolist()];
		};
		for (const algorithm of ['kd_tree', 'ball_tree'] as const) {
			const makeData = () => data([0, 0, 1, 2, 10, 20], [0, 1, 1, 1, 0, 0], 1, 1);
			const options = {
				algorithm,
				leafSize: 1,
				nNeighbors: 2,
				weights: 'distance' as const,
				metric: 'euclidean' as const
			};
			const bruteOptions = { ...options, algorithm: 'brute' as const };
			const cls = (
				await createTrainingClient().train({
					algorithm: 'k-neighbors-classifier',
					data: makeData(),
					classLabels: [0, 1],
					options
				}).result
			).model;
			const brute = (
				await createTrainingClient().train({
					algorithm: 'k-neighbors-classifier',
					data: makeData(),
					classLabels: [0, 1],
					options: bruteOptions
				}).result
			).model;
			expect(neighbors(cls)).toEqual(neighbors(brute));
			expect(cls.predict([[0], [3]])).toEqual(brute.predict([[0], [3]]));
			expect(cls.predictProba([[0], [3]]).tolist()).toEqual(
				brute.predictProba([[0], [3]]).tolist()
			);
			const json = JSON.parse(JSON.stringify(cls.toJSON()));
			const restored = (
				await import('../models/distance-based/k-neighbors-classifier')
			).KNeighborsClassifier.fromJSON(json);
			expect(neighbors(restored)).toEqual(neighbors(brute));
			expect(Object.keys(json.index).sort()).toEqual([
				'algorithm',
				'leafSize',
				'levels',
				'permutation',
				'version'
			]);
			const reg = (
				await createTrainingClient().train({
					algorithm: 'k-neighbors-regressor',
					data: makeData(),
					options
				}).result
			).model;
			const baseline = (
				await createTrainingClient().train({
					algorithm: 'k-neighbors-regressor',
					data: makeData(),
					options: bruteOptions
				}).result
			).model;
			expect(neighbors(reg)).toEqual(neighbors(baseline));
			expect(reg.predict([[0], [3]]).tolist()).toEqual(baseline.predict([[0], [3]]).tolist());
			const regJson = JSON.parse(JSON.stringify(reg.toJSON()));
			const imported = (
				await import('../models/distance-based/k-neighbors-regressor')
			).KNeighborsRegressor.fromJSON(regJson);
			expect(imported.predict([[0], [3]]).tolist()).toEqual(
				baseline.predict([[0], [3]]).tolist()
			);
		}
	});
	test('cold cache restore discards tampered pruning arrays and performs no index fitting', async () => {
		const callbacks: Array<(event: { persisted?: boolean }) => void> = [];
		const eventDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'addEventListener');
		const sharedDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'SharedWorker');
		Object.defineProperty(globalThis, 'addEventListener', {
			configurable: true,
			value: (type: string, callback: (event: { persisted?: boolean }) => void) => {
				if (type === 'pagehide') callbacks.push(callback);
			}
		});
		const counters = { builds: 0, certifications: 0, geometries: 0 };
		setNeighborIndexCounters(counters);
		const key = 'knn-cold-' + crypto.randomUUID();
		try {
			const features = Array.from({ length: 128 }, (_, row) => row * 10);
			const targets = features.map((_, row) => row % 2);
			const first = createTrainingClient();
			const request = {
				algorithm: 'k-neighbors-classifier' as const,
				classLabels: [0, 1],
				data: data(features, targets, 1, 1),
				options: {
					algorithm: 'ball_tree' as const,
					leafSize: 2,
					nNeighbors: 3,
					metric: 'euclidean' as const
				},
				validation: { data: data([0, 10], [0, 1], 1, 1) }
			};
			const run = first.train(request, { cacheKey: key });
			const fresh = await run.result;
			const timing = await run.trainingMetrics;
			expect(timing.durationMs).toBeGreaterThanOrEqual(0);
			expect(callbacks.length).toBeGreaterThan(0);
			const liveState = getNeighborModelState(fresh.model);
			if (!liveState?.runtime) throw Error('Missing worker index');
			const cache = new TrainingStateCache();
			const entry = await cache.get(key);
			if (
				!entry ||
				entry.status !== 'completed' ||
				entry.result.algorithm !== 'k-neighbors-classifier'
			)
				throw Error('Missing cached result');
			const runtime = entry.result.modelState
				.runtimeIndex as import('../models/distance-based/neighbor-index').RuntimeNeighborIndexState;
			expect(liveState.runtime.lower).toEqual(runtime.lower);
			expect(liveState.runtime.upper).toEqual(runtime.upper);
			const freshCount = { count: 0 };
			setNeighborDistanceCounter(freshCount);
			const expected = fresh.model.kneighbors([[0]]);
			const expectedProbabilities = fresh.model.predictProba([[0]]).tolist();
			setNeighborDistanceCounter();
			expect(freshCount.count).toBeLessThan(128);
			expect(counters).toEqual({ builds: 0, certifications: 0, geometries: 0 });
			callbacks[0]!({ persisted: false });
			const changed = {
				...runtime,
				lower: new Float64Array(runtime.lower.length),
				upper: new Float64Array(runtime.upper.length),
				centroids: new Float64Array(runtime.centroids!.length),
				radii: new Float64Array(runtime.radii!.length),
				permutation: runtime.permutation.slice().reverse()
			};
			const forgedResult = {
				...entry.result,
				modelState: {
					...entry.result.modelState,
					runtimeIndex: changed,
					origin: 'worker-result'
				}
			};
			await cache.markCompleted(key, entry.request, forgedResult, entry.validationMetrics);
			Reflect.deleteProperty(globalThis, 'SharedWorker');
			const before = getDedicatedWorkerCountForTests();
			const execute = spyOn(WorkerPool.prototype, 'execute');
			const map = spyOn(WorkerPool.prototype, 'map');
			try {
				const cold = createTrainingClient();
				const restored = await cold.checkTrainingState(key);
				expect(getDedicatedWorkerCountForTests()).toBe(before + 1);
				if (!restored || restored.status !== 'completed')
					throw Error('Expected cached completion');
				expect(restored.metrics).toEqual(fresh.metrics);
				expect(restored.result.algorithm).toBe('k-neighbors-classifier');
				const model =
					restored.model as import('../models/distance-based/k-neighbors-classifier').KNeighborsClassifier;
				const restoredCount = { count: 0 };
				setNeighborDistanceCounter(restoredCount);
				const actual = model.kneighbors([[0]]);
				setNeighborDistanceCounter();
				expect(actual.distances.tolist()).toEqual(expected.distances.tolist());
				expect(actual.indices.tolist()).toEqual(expected.indices.tolist());
				expect(model.predictProba([[0]]).tolist()).toEqual(expectedProbabilities);
				expect(restoredCount.count).toBe(128);
				expect(counters).toEqual({ builds: 0, certifications: 0, geometries: 0 });
				expect(execute.mock.calls.some((call) => call[1].kind === 'knn-build-index')).toBe(
					false
				);
				expect(
					map.mock.calls.some((call) =>
						call[1].some((task) => task.kind === 'knn-prepare')
					)
				).toBe(false);
				expect(model.getParams().algorithm).toBe('ball_tree');
				await cache.markCompleted(
					key,
					entry.request,
					{
						...entry.result,
						modelState: {
							...entry.result.modelState,
							runtimeIndex: { ...runtime, version: 99 }
						}
					},
					entry.validationMetrics
				);
				await expect(cold.checkTrainingState(key)).rejects.toBeDefined();
				await restored.clear();
			} finally {
				execute.mockRestore();
				map.mockRestore();
			}
		} finally {
			setNeighborDistanceCounter();
			setNeighborIndexCounters();
			if (eventDescriptor)
				Object.defineProperty(globalThis, 'addEventListener', eventDescriptor);
			else Reflect.deleteProperty(globalThis, 'addEventListener');
			if (sharedDescriptor)
				Object.defineProperty(globalThis, 'SharedWorker', sharedDescriptor);
			else Reflect.deleteProperty(globalThis, 'SharedWorker');
		}
	});

	test('propagates provenance through PCA pipelines and tuning winners', async () => {
		const features = Array.from({ length: 128 }, (_, row) => row * 10),
			targets = features.map((_, row) => row % 2);
		for (const wrapper of ['pipeline', 'tuning'] as const) {
			const key = 'knn-wrapper-' + crypto.randomUUID();
			const options = {
				algorithm: 'kd_tree' as const,
				leafSize: 2,
				nNeighbors: 3,
				metric: 'euclidean' as const
			};
			const source = () => data(features, targets, 1, 1);
			const client = createTrainingClient();
			let freshModel:
				| import('../models/distance-based/k-neighbors-regressor').KNeighborsRegressor
				| import('../models/distance-based/k-neighbors-classifier').KNeighborsClassifier;
			let query: number[][] = [[0]];
			if (wrapper === 'pipeline') {
				const run = client.train(
					{
						algorithm: 'pca-pipeline',
						data: source(),
						pcaOptions: { nComponents: 1 },
						estimator: { algorithm: 'k-neighbors-regressor', options }
					},
					{ cacheKey: key }
				);
				const pipeline = (await run.result).model;
				freshModel =
					pipeline.estimator as import('../models/distance-based/k-neighbors-regressor').KNeighborsRegressor;
				query = [[Number(pipeline.pca.transform([[0]]).get([0, 0]))]];
			} else {
				const run = client.train(
					{
						algorithm: 'hyperparameter-tuning',
						targetAlgorithm: 'k-neighbors-classifier',
						classLabels: [0, 1],
						data: source(),
						trainingSampleCount: 100,
						validationSampleCount: 28,
						baseOptions: options,
						searchSpace: {
							algorithm: { kind: 'categorical', values: ['kd_tree'] },
							leafSize: { kind: 'categorical', values: [2] }
						},
						scoring: 'accuracy',
						strategy: { kind: 'random-search', nTrials: 1 }
					},
					{ cacheKey: key }
				);
				freshModel = (await run.result).bestModel;
			}
			const live = getNeighborModelState(freshModel);
			if (!live?.runtime || !live.certified) throw Error('Fresh leaf lost worker origin');
			const liveCount = { count: 0 };
			setNeighborDistanceCounter(liveCount);
			const expected = freshModel.kneighbors(query);
			setNeighborDistanceCounter();
			expect(liveCount.count).toBeLessThan(freshModel.nSamplesFit_);
			const cache = new TrainingStateCache();
			const entry = await cache.get(key);
			if (!entry || entry.status !== 'completed') throw Error('Missing wrapper cache');
			const outer = entry.result;
			if (outer.algorithm === 'pca-pipeline') {
				const leaf = outer.estimator;
				if (!('modelState' in leaf)) throw Error('Missing PCA leaf');
				const runtime = leaf.modelState
					.runtimeIndex as import('../models/distance-based/neighbor-index').RuntimeNeighborIndexState;
				expect(live.runtime.lower).toEqual(runtime.lower);
				expect(live.runtime.upper).toEqual(runtime.upper);
				const forged = {
					...outer,
					estimator: {
						...leaf,
						modelState: { ...leaf.modelState, origin: 'worker-result' }
					},
					origin: 'worker-result'
				};
				await cache.markCompleted(key, entry.request, forged, entry.validationMetrics);
			} else if (outer.algorithm === 'hyperparameter-tuning') {
				const leaf = outer.bestResult;
				if (!('modelState' in leaf)) throw Error('Missing tuning leaf');
				const runtime = leaf.modelState
					.runtimeIndex as import('../models/distance-based/neighbor-index').RuntimeNeighborIndexState;
				expect(live.runtime.lower).toEqual(runtime.lower);
				expect(live.runtime.upper).toEqual(runtime.upper);
				const forged = {
					...outer,
					bestResult: {
						...leaf,
						modelState: { ...leaf.modelState, origin: 'worker-result' }
					},
					origin: 'worker-result'
				};
				await cache.markCompleted(key, entry.request, forged, entry.validationMetrics);
			} else throw Error('Unexpected wrapper');
			const execute = spyOn(WorkerPool.prototype, 'execute');
			try {
				const cached = await createTrainingClient().checkTrainingState(key);
				if (!cached || cached.status !== 'completed') throw Error('Missing cache');
				const model =
					wrapper === 'pipeline'
						? (cached.model as PCAPipeline).estimator
						: (cached.model as TuningResult<'k-neighbors-classifier'>).bestModel;
				const leaf = model as typeof freshModel;
				const state = getNeighborModelState(leaf);
				expect(state?.certified).toBe(false);
				expect(state?.runtime).toBeUndefined();
				const count = { count: 0 };
				setNeighborDistanceCounter(count);
				const actual = leaf.kneighbors(query);
				setNeighborDistanceCounter();
				expect(count.count).toBe(leaf.nSamplesFit_);
				expect(actual.distances.tolist()).toEqual(expected.distances.tolist());
				expect(actual.indices.tolist()).toEqual(expected.indices.tolist());
				expect(execute.mock.calls.some((call) => call[1].kind === 'knn-build-index')).toBe(
					false
				);
				await cached.clear();
			} finally {
				execute.mockRestore();
				setNeighborDistanceCounter();
			}
		}
	});

	test('preserves brute leaf size and validates compact metadata', async () => {
		const { KNeighborsClassifier } =
			await import('../models/distance-based/k-neighbors-classifier');
		const old = KNeighborsClassifier.fromJSON({
			params: { nNeighbors: 1 },
			classes: [0, 1],
			trainPoints: [[0], [1]],
			trainLabels: [0, 1],
			nFeatures: 1
		});
		expect(old.getParams().leafSize).toBe(30);
		const key = 'knn-brute-' + crypto.randomUUID();
		const model = (
			await createTrainingClient().train(
				{
					algorithm: 'k-neighbors-classifier',
					classLabels: [0, 1],
					data: data([0, 1], [0, 1], 1, 1),
					options: { nNeighbors: 1, leafSize: 7 }
				},
				{ cacheKey: key }
			).result
		).model;
		expect(model.getParams().leafSize).toBe(7);
		expect(
			KNeighborsClassifier.fromJSON(JSON.parse(JSON.stringify(model.toJSON()))).getParams()
				.leafSize
		).toBe(7);
		const cached = await createTrainingClient().checkTrainingState(key);
		if (!cached || cached.status !== 'completed') throw Error('Missing brute cache');
		expect((cached.model as typeof model).getParams().leafSize).toBe(7);
		await cached.clear();
		const tree = (
			await createTrainingClient().train({
				algorithm: 'k-neighbors-classifier',
				classLabels: [0, 1],
				data: data([0, 1], [0, 1], 1, 1),
				options: { nNeighbors: 1, algorithm: 'kd_tree', leafSize: 1 }
			}).result
		).model.toJSON();
		const index = tree.index as Record<string, unknown>;
		const counters = { builds: 0, certifications: 0, geometries: 0 };
		setNeighborIndexCounters(counters);
		const workerDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
		const sharedDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'SharedWorker');
		Object.defineProperty(globalThis, 'Worker', {
			configurable: true,
			value: class {
				constructor() {
					throw Error('Unexpected worker');
				}
			}
		});
		Object.defineProperty(globalThis, 'SharedWorker', {
			configurable: true,
			value: class {
				constructor() {
					throw Error('Unexpected worker');
				}
			}
		});
		try {
			const external = KNeighborsClassifier.fromJSON(JSON.parse(JSON.stringify(tree)));
			const count = { count: 0 };
			setNeighborDistanceCounter(count);
			external.kneighbors([[0]]);
			setNeighborDistanceCounter();
			expect(count.count).toBe(2);
			expect(counters).toEqual({ builds: 0, certifications: 0, geometries: 0 });
		} finally {
			setNeighborDistanceCounter();
			setNeighborIndexCounters();
			if (workerDescriptor) Object.defineProperty(globalThis, 'Worker', workerDescriptor);
			else Reflect.deleteProperty(globalThis, 'Worker');
			if (sharedDescriptor)
				Object.defineProperty(globalThis, 'SharedWorker', sharedDescriptor);
			else Reflect.deleteProperty(globalThis, 'SharedWorker');
		}
		expect(() =>
			KNeighborsClassifier.fromJSON({ ...tree, index: { ...index, lower: [0] } })
		).toThrow();
		expect(() => KNeighborsClassifier.fromJSON({ ...tree, index: undefined })).toThrow();
		expect(() =>
			KNeighborsClassifier.fromJSON({ ...tree, index: { ...index, permutation: [0, 0] } })
		).toThrow();
		expect(() =>
			KNeighborsClassifier.fromJSON({
				...tree,
				params: { nNeighbors: 1, algorithm: 'brute' }
			})
		).toThrow();
	});

	test('round-trips an actually overflowing worker ball radius', async () => {
		const { KNeighborsRegressor } =
			await import('../models/distance-based/k-neighbors-regressor');
		const points = [-Number.MAX_VALUE, Number.MAX_VALUE];
		const key = 'knn-overflow-' + crypto.randomUUID();
		const model = (
			await createTrainingClient().train(
				{
					algorithm: 'k-neighbors-regressor',
					data: data(points, [0, 1], 1, 1),
					options: {
						nNeighbors: 1,
						algorithm: 'ball_tree',
						leafSize: 2,
						metric: 'euclidean'
					}
				},
				{ cacheKey: key }
			).result
		).model;
		const runtime = getNeighborModelState(model)?.runtime;
		expect(runtime?.radii?.[0]).toBe(Infinity);
		const json = JSON.parse(JSON.stringify(model.toJSON()));
		expect(Object.keys(json.index).sort()).toEqual([
			'algorithm',
			'leafSize',
			'levels',
			'permutation',
			'version'
		]);
		expect(JSON.stringify(json)).not.toContain('null');
		const restored = KNeighborsRegressor.fromJSON(json);
		const cached = await createTrainingClient().checkTrainingState(key);
		if (!cached || cached.status !== 'completed') throw Error('Missing overflow cache');
		const cachedModel = cached.model as KNeighborsRegressor;
		expect(cachedModel.predict([[Number.MAX_VALUE]]).tolist()).toEqual(
			model.predict([[Number.MAX_VALUE]]).tolist()
		);
		await cached.clear();
		expect(restored.predict([[Number.MAX_VALUE]]).tolist()).toEqual(
			model.predict([[Number.MAX_VALUE]]).tolist()
		);
	});
	test('keeps duplicate, Minkowski and unusual query parity through JSON and cache', async () => {
		const { KNeighborsRegressor } =
			await import('../models/distance-based/k-neighbors-regressor');
		for (const algorithm of ['kd_tree', 'ball_tree'] as const) {
			const source = () => data([0, 0, 1, 2, 5, 9], [0, 1, 2, 3, 4, 5], 1, 1);
			const options = {
				algorithm,
				leafSize: 1,
				nNeighbors: 2,
				metric: 'minkowski' as const,
				p: 1.5
			};
			const key = 'knn-parity-' + crypto.randomUUID();
			const model = (
				await createTrainingClient().train(
					{ algorithm: 'k-neighbors-regressor', data: source(), options },
					{ cacheKey: key }
				).result
			).model;
			const brute = (
				await createTrainingClient().train({
					algorithm: 'k-neighbors-regressor',
					data: source(),
					options: { ...options, algorithm: 'brute' }
				}).result
			).model;
			const json = KNeighborsRegressor.fromJSON(JSON.parse(JSON.stringify(model.toJSON())));
			const cached = await createTrainingClient().checkTrainingState(key);
			if (!cached || cached.status !== 'completed') throw Error('Missing cache');
			const restored = cached.model as KNeighborsRegressor;
			for (const value of [0, 3, NaN, Infinity, -Infinity])
				for (const k of [1, 2, -1, 1.5, NaN, 10]) {
					const values = (candidate: KNeighborsRegressor) => {
						const result = candidate.kneighbors([[value]], k);
						return [result.distances.tolist(), result.indices.tolist()];
					};
					const expected = values(brute);
					expect(values(model)).toEqual(expected);
					expect(values(json)).toEqual(expected);
					expect(values(restored)).toEqual(expected);
				}
			await cached.clear();
		}
	});
});
