import 'fake-indexeddb/auto';
import { afterAll, beforeAll, describe, test, expect, mock } from 'bun:test';
import { TrainingStateCache } from './TrainingStateCache';
import {
	attachTrainingClient,
	createTrainingOrchestratorRuntime
} from './training-orchestrator-runtime';
import { ORCHESTRATOR_PROTOCOL_VERSION as PROTOCOL_VERSION } from './orchestrator-protocol';
import type { TrainingOrchestratorEndpoint } from './training-orchestrator-runtime';
import type {
	OrchestratorRequestMessage,
	OrchestratorResponseMessage
} from './orchestrator-protocol';
import { fakeLockManager } from '../../test/training-harness';

let releaseTestClient!: () => void;
let testClientLock: Promise<void>;
beforeAll(() => {
	const holder = new Promise<void>((resolve) => {
		releaseTestClient = resolve;
	});
	testClientLock = fakeLockManager
		.view('runtime-test-page')
		.request(
			'web-ml:client:runtime-test:1',
			{ mode: 'exclusive', signal: new AbortController().signal },
			() => holder
		);
});
afterAll(async () => {
	releaseTestClient();
	await testClientLock;
});

describe('TrainingOrchestrator Diagnostics', () => {
	test('a live page can delay input for several queue observation intervals', async () => {
		let listener!: (event: MessageEvent<OrchestratorRequestMessage>) => void;
		const messages: OrchestratorResponseMessage[] = [];
		const endpoint: TrainingOrchestratorEndpoint = {
			postMessage: (message) => {
				messages.push(message);
			},
			addEventListener: (_type, value) => {
				listener = value;
			}
		};
		createTrainingOrchestratorRuntime({
			scope: { navigator: { locks: fakeLockManager.view('slow-live-worker') } },
			queuePollIntervalMs: 5
		}).attachTrainingClient(endpoint, 'dedicated');
		const send = (message: OrchestratorRequestMessage) =>
			listener(new MessageEvent('message', { data: message }));
		const wait = async (predicate: () => boolean) => {
			const deadline = Date.now() + 3000;
			while (!predicate()) {
				if (Date.now() > deadline)
					throw new Error(`Timed out: ${JSON.stringify(messages)}`);
				await new Promise<void>((resolve) => setTimeout(resolve, 2));
			}
		};
		try {
			send({
				type: 'run-start',
				version: PROTOCOL_VERSION,
				runId: 971,
				clientLock: 'web-ml:client:runtime-test:1',
				request: {
					algorithm: 'decision-tree-classifier',
					classLabels: ['a', 'b'],
					data: { kind: 'batches', sampleCount: 2, featureCount: 1, targetCount: 1 }
				}
			});
			await wait(() => messages.some((m) => m.type === 'run-input-ready' && m.runId === 971));
			await new Promise<void>((resolve) => setTimeout(resolve, 30));
			expect(messages.some((m) => m.type === 'failure' && m.runId === 971)).toBe(false);
			expect(
				messages.some(
					(m) => m.type === 'event' && m.runId === 971 && m.event.type === 'cancelled'
				)
			).toBe(false);
			send({
				type: 'run-batch',
				version: PROTOCOL_VERSION,
				runId: 971,
				sequence: 0,
				batch: {
					rowCount: 2,
					features: new Float64Array([0, 1]),
					targets: new Float64Array([0, 1])
				}
			});
			send({ type: 'run-input-complete', version: PROTOCOL_VERSION, runId: 971 });
			await wait(() => messages.some((m) => m.type === 'result' && m.runId === 971));
		} finally {
			send({ type: 'disconnect', version: PROTOCOL_VERSION });
		}
	});
	test('release and disconnect preserve incomplete cache unless cancel was processed first', async () => {
		for (const order of [
			'cancel-first',
			'release-first',
			'disconnect-first',
			'release-then-disconnect'
		] as const) {
			const messages: OrchestratorResponseMessage[] = [];
			const listeners: Array<(event: MessageEvent<OrchestratorRequestMessage>) => void> = [];
			const runtime = createTrainingOrchestratorRuntime({
				scope: { navigator: { locks: fakeLockManager.view(`cache-worker-${order}`) } },
				queuePollIntervalMs: 5
			});
			for (let i = 0; i < 2; i++)
				runtime.attachTrainingClient(
					{
						postMessage: (message) => {
							messages.push(message);
						},
						addEventListener: (_type, listener) => {
							listeners.push(listener);
						}
					},
					'dedicated'
				);
			const send = (i: number, message: OrchestratorRequestMessage) =>
				listeners[i]!(new MessageEvent('message', { data: message }));
			let releasePage!: () => void;
			const lockName = `web-ml:client:cache:${order}`;
			const lock = fakeLockManager.view(`cache-page-${order}`).request(
				lockName,
				{ mode: 'exclusive', signal: new AbortController().signal },
				() =>
					new Promise<void>((resolve) => {
						releasePage = resolve;
					})
			);
			await Promise.resolve();
			const cacheKey = `release-cache-${order}-${crypto.randomUUID()}`;
			const cache = new TrainingStateCache();
			const start = (runId: number, clientLock: string): OrchestratorRequestMessage => ({
				type: 'run-start',
				version: PROTOCOL_VERSION,
				runId,
				clientLock,
				request: {
					algorithm: 'decision-tree-classifier',
					classLabels: ['a', 'b'],
					data: { kind: 'batches', sampleCount: 2, featureCount: 1, targetCount: 1 }
				},
				...(runId === 961 ? { cacheKey } : {})
			});
			const wait = async (predicate: () => boolean) => {
				const deadline = Date.now() + 2000;
				while (!predicate()) {
					if (Date.now() > deadline)
						throw new Error(`${order}: ${JSON.stringify(messages)}`);
					await new Promise<void>((resolve) => setTimeout(resolve, 2));
				}
			};
			const ready = (runId: number) =>
				messages.some((m) => m.type === 'run-input-ready' && m.runId === runId);
			try {
				send(0, start(961, lockName));
				await wait(() => ready(961));
				expect((await cache.get(cacheKey))?.status).toBe('incomplete');
				send(0, start(963, lockName));
				send(1, start(962, 'web-ml:client:runtime-test:1'));
				const beforeClose = messages.length;
				if (order === 'cancel-first')
					send(0, { type: 'cancel', version: PROTOCOL_VERSION, runId: 961 });
				if (order === 'disconnect-first')
					send(0, { type: 'disconnect', version: PROTOCOL_VERSION });
				releasePage();
				await lock;
				await wait(() => ready(962));
				if (order === 'disconnect-first')
					expect(
						messages
							.slice(beforeClose)
							.some((m) => 'runId' in m && (m.runId === 961 || m.runId === 963))
					).toBe(false);
				if (order === 'release-first')
					send(0, { type: 'cancel', version: PROTOCOL_VERSION, runId: 961 });
				if (order === 'release-then-disconnect')
					send(0, { type: 'disconnect', version: PROTOCOL_VERSION });
				expect((await cache.get(cacheKey))?.status).toBe(
					order === 'cancel-first' ? undefined : 'incomplete'
				);
				send(1, { type: 'cancel', version: PROTOCOL_VERSION, runId: 962 });
			} finally {
				releasePage();
				await lock;
				send(0, { type: 'disconnect', version: PROTOCOL_VERSION });
				send(1, { type: 'disconnect', version: PROTOCOL_VERSION });
				await cache.clear(cacheKey);
			}
		}
	});
	test('a lost diagnostics client emits no result or acknowledgement and releases training', async () => {
		let listener!: (event: MessageEvent<OrchestratorRequestMessage>) => void;
		const messages: OrchestratorResponseMessage[] = [];
		const endpoint: TrainingOrchestratorEndpoint = {
			postMessage: (message) => {
				messages.push(message);
			},
			addEventListener: (_type, value) => {
				listener = value;
			}
		};
		let releasePage!: () => void;
		const pageLock = fakeLockManager.view('diagnostics-loss-page').request(
			'web-ml:client:diagnostics-loss:1',
			{ mode: 'exclusive', signal: new AbortController().signal },
			() =>
				new Promise<void>((resolve) => {
					releasePage = resolve;
				})
		);
		await Promise.resolve();
		createTrainingOrchestratorRuntime({
			scope: { navigator: { locks: fakeLockManager.view('diagnostics-loss-worker') } },
			queuePollIntervalMs: 5
		}).attachTrainingClient(endpoint, 'dedicated');
		const send = (message: OrchestratorRequestMessage) =>
			listener(new MessageEvent('message', { data: message }));
		const wait = async (predicate: () => boolean) => {
			const deadline = Date.now() + 2000;
			while (!predicate()) {
				if (Date.now() > deadline)
					throw new Error(`Timed out: ${JSON.stringify(messages)}`);
				await new Promise<void>((resolve) => setTimeout(resolve, 2));
			}
		};
		try {
			send({
				type: 'run-start',
				version: PROTOCOL_VERSION,
				runId: 951,
				clientLock: 'web-ml:client:diagnostics-loss:1',
				mode: 'dataset-diagnostics',
				request: {
					data: { sampleCount: 2, featureCount: 1, targetCount: 1 },
					model: { algorithm: 'k-means', options: { nClusters: 2 } }
				}
			});
			await wait(() => messages.some((m) => m.type === 'run-input-ready' && m.runId === 951));
			send({
				type: 'run-start',
				version: PROTOCOL_VERSION,
				runId: 952,
				clientLock: 'web-ml:client:runtime-test:1',
				request: {
					algorithm: 'decision-tree-classifier',
					classLabels: ['a', 'b'],
					data: { kind: 'batches', sampleCount: 2, featureCount: 1, targetCount: 1 }
				}
			});
			const beforeRelease = messages.length;
			releasePage();
			await pageLock;
			await wait(() => messages.some((m) => m.type === 'run-input-ready' && m.runId === 952));
			expect(messages.slice(beforeRelease).some((m) => 'runId' in m && m.runId === 951)).toBe(
				false
			);
			expect(
				messages.some(
					(m) => m.type === 'event' && m.runId === 951 && m.event.type === 'queue'
				)
			).toBe(false);
			send({ type: 'cancel', version: PROTOCOL_VERSION, runId: 952 });
		} finally {
			releasePage();
			await pageLock;
			send({ type: 'disconnect', version: PROTOCOL_VERSION });
		}
	});
	test('disconnect suppresses a pending cache response and all later replies', async () => {
		let listener!: (event: MessageEvent<OrchestratorRequestMessage>) => void;
		const messages: OrchestratorResponseMessage[] = [];
		const endpoint: TrainingOrchestratorEndpoint = {
			postMessage: (message) => {
				messages.push(message);
			},
			addEventListener: (_type, value) => {
				listener = value;
			}
		};
		createTrainingOrchestratorRuntime({
			scope: { navigator: { locks: fakeLockManager.view('closed-cache-worker') } }
		}).attachTrainingClient(endpoint, 'dedicated');
		const send = (message: OrchestratorRequestMessage) =>
			listener(new MessageEvent('message', { data: message }));
		send({
			type: 'cache-check',
			version: PROTOCOL_VERSION,
			requestId: 1,
			cacheKey: 'closed-endpoint'
		});
		send({ type: 'disconnect', version: PROTOCOL_VERSION });
		const afterClose = messages.length;
		send({ type: 'status-request', version: PROTOCOL_VERSION, requestId: 2 });
		await new Promise<void>((resolve) => setTimeout(resolve, 20));
		expect(messages).toHaveLength(afterClose);
	});
	test('a released run posts nothing and another busy period on the endpoint keeps working', async () => {
		let listener!: (event: MessageEvent<OrchestratorRequestMessage>) => void;
		const messages: OrchestratorResponseMessage[] = [];
		const endpoint: TrainingOrchestratorEndpoint = {
			postMessage: (message) => {
				messages.push(message);
			},
			addEventListener: (_type, value) => {
				listener = value;
			}
		};
		let releaseA!: () => void;
		let releaseB!: () => void;
		const page = fakeLockManager.view('gating-page');
		const pageA = page.request(
			'web-ml:client:gating:1',
			{ mode: 'exclusive', signal: new AbortController().signal },
			() =>
				new Promise<void>((resolve) => {
					releaseA = resolve;
				})
		);
		const pageB = page.request(
			'web-ml:client:gating:2',
			{ mode: 'exclusive', signal: new AbortController().signal },
			() =>
				new Promise<void>((resolve) => {
					releaseB = resolve;
				})
		);
		await Promise.resolve();
		createTrainingOrchestratorRuntime({
			scope: { navigator: { locks: fakeLockManager.view('gating-worker') } },
			queuePollIntervalMs: 5
		}).attachTrainingClient(endpoint, 'dedicated');
		const send = (message: OrchestratorRequestMessage) =>
			listener(new MessageEvent('message', { data: message }));
		const start = (runId: number, clientLock: string): OrchestratorRequestMessage => ({
			type: 'run-start',
			version: PROTOCOL_VERSION,
			runId,
			clientLock,
			request: {
				algorithm: 'decision-tree-classifier',
				classLabels: ['a', 'b'],
				data: { kind: 'batches', sampleCount: 2, featureCount: 1, targetCount: 1 }
			}
		});
		const wait = async (predicate: () => boolean) => {
			const deadline = Date.now() + 2000;
			while (!predicate()) {
				if (Date.now() > deadline)
					throw new Error(`Timed out: ${JSON.stringify(messages)}`);
				await new Promise<void>((resolve) => setTimeout(resolve, 2));
			}
		};
		const ready = (id: number) =>
			messages.some((m) => m.type === 'run-input-ready' && m.runId === id);
		try {
			send(start(901, 'web-ml:client:gating:1'));
			await wait(() => ready(901));
			send(start(902, 'web-ml:client:gating:2'));
			const watcherGate = fakeLockManager.holdCallbacks('web-ml:client:gating:1');
			releaseA();
			await pageA;
			const beforeRelease = messages.length;
			watcherGate.release();
			await wait(() => ready(902));
			send({ type: 'cancel', version: PROTOCOL_VERSION, runId: 901 });
			await new Promise<void>((resolve) => setTimeout(resolve, 10));
			expect(messages.slice(beforeRelease).some((m) => 'runId' in m && m.runId === 901)).toBe(
				false
			);
			send({ type: 'cancel', version: PROTOCOL_VERSION, runId: 902 });
		} finally {
			releaseA();
			releaseB();
			await Promise.all([pageA, pageB]);
			send({ type: 'disconnect', version: PROTOCOL_VERSION });
		}
	});
	test('cancelling a pending request removes it and admits the next run', async () => {
		let listener!: (event: MessageEvent<OrchestratorRequestMessage>) => void;
		const messages: OrchestratorResponseMessage[] = [];
		const endpoint: TrainingOrchestratorEndpoint = {
			postMessage: (message) => {
				messages.push(message);
			},
			addEventListener: (_type, value) => {
				listener = value;
			}
		};
		const view = fakeLockManager.view('pending-cancel');
		createTrainingOrchestratorRuntime({
			scope: { navigator: { locks: view } },
			queuePollIntervalMs: 5
		}).attachTrainingClient(endpoint, 'dedicated');
		const send = (message: OrchestratorRequestMessage) =>
			listener(new MessageEvent('message', { data: message }));
		const start = (runId: number): OrchestratorRequestMessage => ({
			type: 'run-start',
			clientLock: 'web-ml:client:runtime-test:1',
			version: PROTOCOL_VERSION,
			runId,
			request: {
				algorithm: 'decision-tree-classifier',
				classLabels: ['a', 'b'],
				data: { kind: 'batches', sampleCount: 2, featureCount: 1, targetCount: 1 }
			}
		});
		const wait = async (predicate: () => boolean) => {
			const deadline = Date.now() + 2000;
			while (!predicate()) {
				if (Date.now() > deadline)
					throw new Error(`Timed out: ${JSON.stringify(messages)}`);
				await new Promise<void>((resolve) => setTimeout(resolve, 2));
			}
		};
		const ready = (id: number) =>
			messages.some((m) => m.type === 'run-input-ready' && m.runId === id);
		try {
			send(start(801));
			await wait(() => ready(801));
			send(start(802));
			send(start(803));
			await wait(() =>
				messages.some(
					(m) =>
						m.type === 'event' &&
						m.runId === 802 &&
						m.event.type === 'queue' &&
						m.event.state === 'waiting'
				)
			);
			send({ type: 'cancel', version: PROTOCOL_VERSION, runId: 802 });
			await wait(() =>
				messages.some(
					(m) => m.type === 'event' && m.runId === 802 && m.event.type === 'cancelled'
				)
			);
			expect(
				(await view.query()).pending.filter((entry) => entry.name === 'web-ml:training')
			).toHaveLength(1);
			expect(
				messages.some(
					(m) =>
						m.type === 'event' &&
						m.runId === 802 &&
						m.event.type === 'queue' &&
						m.event.state === 'started'
				)
			).toBe(false);
			send({ type: 'cancel', version: PROTOCOL_VERSION, runId: 801 });
			await wait(() => ready(803));
			send({ type: 'cancel', version: PROTOCOL_VERSION, runId: 803 });
		} finally {
			send({ type: 'disconnect', version: PROTOCOL_VERSION });
		}
	});
	test('runtime caches its discovered lock client id across idle periods', async () => {
		let listener!: (event: MessageEvent<OrchestratorRequestMessage>) => void;
		const messages: OrchestratorResponseMessage[] = [];
		const names: string[] = [];
		const endpoint: TrainingOrchestratorEndpoint = {
			postMessage: (message) => {
				messages.push(message);
			},
			addEventListener: (_type, value) => {
				listener = value;
			}
		};
		let releaseBlocker!: () => void;
		const hold = new Promise<void>((resolve) => {
			releaseBlocker = resolve;
		});
		const blockerDone = fakeLockManager
			.view('marker-blocker')
			.request(
				'web-ml:training',
				{ mode: 'exclusive', signal: new AbortController().signal },
				() => hold
			);
		const view = fakeLockManager.view('marker-client');
		let releaseFirstPage!: () => void;
		let releaseSecondPage!: () => void;
		const pageView = fakeLockManager.view('marker-page');
		const firstPage = pageView.request(
			'web-ml:client:marker:701',
			{ mode: 'exclusive', signal: new AbortController().signal },
			() =>
				new Promise<void>((resolve) => {
					releaseFirstPage = resolve;
				})
		);
		const secondPage = pageView.request(
			'web-ml:client:marker:702',
			{ mode: 'exclusive', signal: new AbortController().signal },
			() =>
				new Promise<void>((resolve) => {
					releaseSecondPage = resolve;
				})
		);
		await Promise.resolve();
		createTrainingOrchestratorRuntime({
			scope: {
				navigator: {
					locks: {
						request: (name, options, callback) => {
							names.push(name);
							return view.request(name, options, callback);
						},
						query: () => view.query()
					}
				}
			},
			queuePollIntervalMs: 5
		}).attachTrainingClient(endpoint, 'dedicated');
		const send = (message: OrchestratorRequestMessage) =>
			listener(new MessageEvent('message', { data: message }));
		const start = (runId: number): OrchestratorRequestMessage => ({
			type: 'run-start',
			clientLock: `web-ml:client:marker:${runId}`,
			version: PROTOCOL_VERSION,
			runId,
			request: {
				algorithm: 'decision-tree-classifier',
				classLabels: ['a', 'b'],
				data: { kind: 'batches', sampleCount: 2, featureCount: 1, targetCount: 1 }
			}
		});
		const wait = async (predicate: () => boolean) => {
			const deadline = Date.now() + 2000;
			while (!predicate()) {
				if (Date.now() > deadline)
					throw new Error(`Timed out: ${JSON.stringify(messages)}`);
				await new Promise<void>((resolve) => setTimeout(resolve, 2));
			}
		};
		const waiting = (id: number) =>
			messages.some(
				(m) =>
					m.type === 'event' &&
					m.runId === id &&
					m.event.type === 'queue' &&
					m.event.state === 'waiting' &&
					m.event.runsAhead === 1
			);
		const cancelled = (id: number) =>
			messages.some(
				(m) => m.type === 'event' && m.runId === id && m.event.type === 'cancelled'
			);
		try {
			send(start(701));
			await wait(() => waiting(701));
			expect(
				(await view.query()).held.some((entry) =>
					entry.name.startsWith('web-ml:orchestrator:')
				)
			).toBe(false);
			send({ type: 'cancel', version: PROTOCOL_VERSION, runId: 701 });
			await wait(() => cancelled(701));
			releaseFirstPage();
			await firstPage;
			await new Promise<void>((resolve) => setTimeout(resolve, 2));
			const snapshot = await view.query();
			expect(
				[...snapshot.held, ...snapshot.pending].some(
					(entry) =>
						entry.clientId === 'marker-client' && entry.name.startsWith('web-ml:')
				)
			).toBe(false);
			send(start(702));
			await wait(() => waiting(702));
			expect(names.filter((name) => name.startsWith('web-ml:orchestrator:'))).toHaveLength(1);
			send({ type: 'cancel', version: PROTOCOL_VERSION, runId: 702 });
			await wait(() => cancelled(702));
		} finally {
			releaseFirstPage();
			releaseSecondPage();
			await Promise.all([firstPage, secondPage]);
			releaseBlocker();
			await blockerDone;
			send({ type: 'disconnect', version: PROTOCOL_VERSION });
		}
	});
	test('a snapshot resolving after grant cannot emit a stale waiting event', async () => {
		let listener!: (event: MessageEvent<OrchestratorRequestMessage>) => void;
		const messages: OrchestratorResponseMessage[] = [];
		const endpoint: TrainingOrchestratorEndpoint = {
			postMessage: (message) => {
				messages.push(message);
			},
			addEventListener: (_type, value) => {
				listener = value;
			}
		};
		let releaseBlocker!: () => void;
		const hold = new Promise<void>((resolve) => {
			releaseBlocker = resolve;
		});
		const blockerDone = fakeLockManager
			.view('late-grant-blocker')
			.request(
				'web-ml:training',
				{ mode: 'exclusive', signal: new AbortController().signal },
				() => hold
			);
		const view = fakeLockManager.view('late-grant-waiter');
		let releaseQuery!: () => void;
		let calls = 0;
		const queryGate = new Promise<void>((resolve) => {
			releaseQuery = resolve;
		});
		createTrainingOrchestratorRuntime({
			scope: {
				navigator: {
					locks: {
						request: view.request.bind(view),
						query: async () => {
							calls++;
							const snapshot = await view.query();
							await queryGate;
							return snapshot;
						}
					}
				}
			},
			queuePollIntervalMs: 5
		}).attachTrainingClient(endpoint, 'dedicated');
		const send = (message: OrchestratorRequestMessage) =>
			listener(new MessageEvent('message', { data: message }));
		try {
			send({
				type: 'run-start',
				clientLock: 'web-ml:client:runtime-test:1',
				version: PROTOCOL_VERSION,
				runId: 601,
				request: {
					algorithm: 'decision-tree-classifier',
					classLabels: ['a', 'b'],
					data: { kind: 'batches', sampleCount: 2, featureCount: 1, targetCount: 1 }
				}
			});
			releaseBlocker();
			const deadline = Date.now() + 2000;
			while (!messages.some((m) => m.type === 'run-input-ready' && m.runId === 601)) {
				if (Date.now() > deadline)
					throw new Error(`Timed out: ${JSON.stringify(messages)}`);
				await new Promise<void>((resolve) => setTimeout(resolve, 2));
			}
			releaseQuery();
			await new Promise<void>((resolve) => setTimeout(resolve, 20));
			expect(calls).toBe(1);
			expect(
				messages.filter(
					(m) =>
						m.type === 'event' &&
						m.runId === 601 &&
						m.event.type === 'queue' &&
						m.event.state === 'waiting'
				)
			).toHaveLength(0);
			send({ type: 'cancel', version: PROTOCOL_VERSION, runId: 601 });
		} finally {
			releaseQuery();
			releaseBlocker();
			await blockerDone;
			send({ type: 'disconnect', version: PROTOCOL_VERSION });
		}
	});
	test('a granted but not yet invoked lock is counted ahead of later requests', async () => {
		const gate = fakeLockManager.holdCallbacks('web-ml:training');
		const messages: OrchestratorResponseMessage[] = [];
		let listener!: (event: MessageEvent<OrchestratorRequestMessage>) => void;
		const endpoint: TrainingOrchestratorEndpoint = {
			postMessage: (message) => {
				messages.push(message);
			},
			addEventListener: (_type, value) => {
				listener = value;
			}
		};
		createTrainingOrchestratorRuntime({
			scope: { navigator: { locks: fakeLockManager.view('grant-gap') } },
			queuePollIntervalMs: 5
		}).attachTrainingClient(endpoint, 'dedicated');
		const send = (message: OrchestratorRequestMessage) =>
			listener(new MessageEvent('message', { data: message }));
		const start = (runId: number): OrchestratorRequestMessage => ({
			type: 'run-start',
			clientLock: 'web-ml:client:runtime-test:1',
			version: PROTOCOL_VERSION,
			runId,
			request: {
				algorithm: 'decision-tree-classifier',
				classLabels: ['a', 'b'],
				data: { kind: 'batches', sampleCount: 2, featureCount: 1, targetCount: 1 }
			}
		});
		try {
			send(start(501));
			send(start(502));
			const deadline = Date.now() + 2000;
			while (
				!messages.some(
					(m) =>
						m.type === 'event' &&
						m.runId === 502 &&
						m.event.type === 'queue' &&
						m.event.state === 'waiting'
				)
			) {
				if (Date.now() > deadline)
					throw new Error(`Timed out: ${JSON.stringify(messages)}`);
				await new Promise<void>((resolve) => setTimeout(resolve, 2));
			}
			const waits = messages.filter(
				(m) =>
					m.type === 'event' &&
					m.runId === 502 &&
					m.event.type === 'queue' &&
					m.event.state === 'waiting'
			);
			expect(
				waits.every(
					(m) =>
						m.type === 'event' &&
						m.event.type === 'queue' &&
						m.event.state === 'waiting' &&
						m.event.runsAhead === 1
				)
			).toBe(true);
			send({ type: 'cancel', version: PROTOCOL_VERSION, runId: 501 });
			send({ type: 'cancel', version: PROTOCOL_VERSION, runId: 502 });
		} finally {
			gate.release();
			send({ type: 'disconnect', version: PROTOCOL_VERSION });
		}
	});
	test('a late lock snapshot cannot emit waiting after cancellation', async () => {
		let listener!: (event: MessageEvent<OrchestratorRequestMessage>) => void;
		const messages: OrchestratorResponseMessage[] = [];
		const endpoint: TrainingOrchestratorEndpoint = {
			postMessage: (message) => {
				messages.push(message);
			},
			addEventListener: (_type, value) => {
				listener = value;
			}
		};
		const blocker = new AbortController();
		let releaseBlocker!: () => void;
		const hold = new Promise<void>((resolve) => {
			releaseBlocker = resolve;
		});
		const blockerDone = fakeLockManager
			.view('snapshot-blocker')
			.request('web-ml:training', { mode: 'exclusive', signal: blocker.signal }, () => hold);
		const view = fakeLockManager.view('snapshot-waiter');
		const names: string[] = [];
		let releaseQuery!: () => void;
		let calls = 0;
		const queryGate = new Promise<void>((resolve) => {
			releaseQuery = resolve;
		});
		createTrainingOrchestratorRuntime({
			scope: {
				navigator: {
					locks: {
						request: (name, options, callback) => {
							names.push(name);
							return view.request(name, options, callback);
						},
						query: async () => {
							calls++;
							const snapshot = await view.query();
							await queryGate;
							return snapshot;
						}
					}
				}
			},
			queuePollIntervalMs: 5
		}).attachTrainingClient(endpoint, 'dedicated');
		const send = (message: OrchestratorRequestMessage) =>
			listener(new MessageEvent('message', { data: message }));
		try {
			send({
				type: 'run-start',
				clientLock: 'web-ml:client:runtime-test:1',
				version: PROTOCOL_VERSION,
				runId: 401,
				request: {
					algorithm: 'decision-tree-classifier',
					classLabels: ['a', 'b'],
					data: { kind: 'batches', sampleCount: 2, featureCount: 1, targetCount: 1 }
				}
			});
			send({ type: 'cancel', version: PROTOCOL_VERSION, runId: 401 });
			const deadline = Date.now() + 2000;
			while (
				!messages.some(
					(m) => m.type === 'event' && m.runId === 401 && m.event.type === 'cancelled'
				)
			) {
				if (Date.now() > deadline)
					throw new Error(`Timed out: ${JSON.stringify(messages)}`);
				await new Promise<void>((resolve) => setTimeout(resolve, 2));
			}
			releaseQuery();
			await new Promise<void>((resolve) => setTimeout(resolve, 20));
			expect(calls).toBe(1);
			expect(
				messages.some(
					(m) => m.type === 'event' && m.runId === 401 && m.event.type === 'queue'
				)
			).toBe(false);
			expect(
				(await view.query()).held.some((entry) => entry.clientId === 'snapshot-waiter')
			).toBe(false);
			send({
				type: 'run-start',
				clientLock: 'web-ml:client:runtime-test:1',
				version: PROTOCOL_VERSION,
				runId: 402,
				request: {
					algorithm: 'decision-tree-classifier',
					classLabels: ['a', 'b'],
					data: { kind: 'batches', sampleCount: 2, featureCount: 1, targetCount: 1 }
				}
			});
			expect(names.filter((name) => name.startsWith('web-ml:orchestrator:'))).toHaveLength(2);
			send({ type: 'cancel', version: PROTOCOL_VERSION, runId: 402 });
		} finally {
			releaseQuery();
			releaseBlocker();
			await blockerDone;
			send({ type: 'disconnect', version: PROTOCOL_VERSION });
		}
	});
	test('a lock manager without query reports one uncounted waiting event', async () => {
		let listener!: (event: MessageEvent<OrchestratorRequestMessage>) => void;
		const messages: OrchestratorResponseMessage[] = [];
		const endpoint: TrainingOrchestratorEndpoint = {
			postMessage: (message) => {
				messages.push(message);
			},
			addEventListener: (_type, value) => {
				listener = value;
			}
		};
		const view = fakeLockManager.view('no-query');
		createTrainingOrchestratorRuntime({
			scope: { navigator: { locks: { request: view.request.bind(view) } } }
		}).attachTrainingClient(endpoint, 'dedicated');
		const send = (message: OrchestratorRequestMessage) =>
			listener(new MessageEvent('message', { data: message }));
		try {
			send({
				type: 'run-start',
				clientLock: 'web-ml:client:runtime-test:1',
				version: PROTOCOL_VERSION,
				runId: 301,
				request: {
					algorithm: 'decision-tree-classifier',
					classLabels: ['a', 'b'],
					data: { kind: 'batches', sampleCount: 2, featureCount: 1, targetCount: 1 }
				}
			});
			const deadline = Date.now() + 2000;
			while (!messages.some((m) => m.type === 'run-input-ready' && m.runId === 301)) {
				if (Date.now() > deadline)
					throw new Error(`Timed out: ${JSON.stringify(messages)}`);
				await new Promise<void>((resolve) => setTimeout(resolve, 2));
			}
			const queue = messages.filter(
				(m) => m.type === 'event' && m.runId === 301 && m.event.type === 'queue'
			);
			expect(queue.map((m) => (m.type === 'event' ? m.event : undefined))).toEqual([
				{ type: 'queue', state: 'waiting' },
				expect.objectContaining({ type: 'queue', state: 'started' })
			]);
			send({ type: 'cancel', version: PROTOCOL_VERSION, runId: 301 });
		} finally {
			send({ type: 'disconnect', version: PROTOCOL_VERSION });
		}
	});
	test('cancellation during the started post prevents input and releases the lock', async () => {
		let listener!: (event: MessageEvent<OrchestratorRequestMessage>) => void;
		const messages: OrchestratorResponseMessage[] = [];
		const endpoint: TrainingOrchestratorEndpoint = {
			postMessage: (message) => {
				messages.push(message);
				if (
					message.type === 'event' &&
					message.runId === 201 &&
					message.event.type === 'queue' &&
					message.event.state === 'started'
				)
					listener(
						new MessageEvent('message', {
							data: { type: 'cancel', version: PROTOCOL_VERSION, runId: 201 }
						})
					);
			},
			addEventListener: (_type, value) => {
				listener = value;
			}
		};
		const view = fakeLockManager.view('sync-cancel');
		createTrainingOrchestratorRuntime({
			scope: { navigator: { locks: view } },
			queuePollIntervalMs: 5
		}).attachTrainingClient(endpoint, 'dedicated');
		const send = (message: OrchestratorRequestMessage) =>
			listener(new MessageEvent('message', { data: message }));
		const start = (runId: number): OrchestratorRequestMessage => ({
			type: 'run-start',
			clientLock: 'web-ml:client:runtime-test:1',
			version: PROTOCOL_VERSION,
			runId,
			request: {
				algorithm: 'decision-tree-classifier',
				classLabels: ['a', 'b'],
				data: { kind: 'batches', sampleCount: 2, featureCount: 1, targetCount: 1 }
			}
		});
		try {
			send(start(201));
			send(start(202));
			const deadline = Date.now() + 2000;
			while (!messages.some((m) => m.type === 'run-input-ready' && m.runId === 202)) {
				if (Date.now() > deadline)
					throw new Error(`Timed out: ${JSON.stringify(messages)}`);
				await new Promise<void>((resolve) => setTimeout(resolve, 2));
			}
			expect(messages.some((m) => m.type === 'run-input-ready' && m.runId === 201)).toBe(
				false
			);
			expect(
				messages.some(
					(m) => m.type === 'event' && m.runId === 201 && m.event.type === 'cancelled'
				)
			).toBe(true);
			send({ type: 'cancel', version: PROTOCOL_VERSION, runId: 202 });
		} finally {
			send({ type: 'disconnect', version: PROTOCOL_VERSION });
		}
	});
	test('independent runtimes expose pending order and start after the preceding run cancels', async () => {
		const messages: OrchestratorResponseMessage[] = [];
		const listeners: Array<(event: MessageEvent<OrchestratorRequestMessage>) => void> = [];
		for (const clientId of ['queue-a', 'queue-b']) {
			const endpoint: TrainingOrchestratorEndpoint = {
				postMessage: (message) => {
					messages.push(message);
				},
				addEventListener: (_type, listener) => {
					listeners.push(listener);
				}
			};
			createTrainingOrchestratorRuntime({
				scope: { navigator: { locks: fakeLockManager.view(clientId) } },
				queuePollIntervalMs: 5
			}).attachTrainingClient(endpoint, 'dedicated');
		}
		const send = (index: number, message: OrchestratorRequestMessage) =>
			listeners[index]!(new MessageEvent('message', { data: message }));
		const wait = async (predicate: () => boolean) => {
			const deadline = Date.now() + 2000;
			while (!predicate()) {
				if (Date.now() > deadline)
					throw new Error(`Timed out: ${JSON.stringify(messages)}`);
				await new Promise<void>((resolve) => setTimeout(resolve, 2));
			}
		};
		const start = (runId: number): OrchestratorRequestMessage => ({
			type: 'run-start',
			clientLock: 'web-ml:client:runtime-test:1',
			version: PROTOCOL_VERSION,
			runId,
			request: {
				algorithm: 'decision-tree-classifier',
				classLabels: ['a', 'b'],
				data: { kind: 'batches', sampleCount: 2, featureCount: 1, targetCount: 1 }
			}
		});
		const hasEvent = (runId: number, state: 'waiting' | 'started', ahead?: number) =>
			messages.some(
				(m) =>
					m.type === 'event' &&
					m.runId === runId &&
					m.event.type === 'queue' &&
					m.event.state === state &&
					(ahead === undefined || ('runsAhead' in m.event && m.event.runsAhead === ahead))
			);
		try {
			send(0, start(101));
			await wait(() => messages.some((m) => m.type === 'run-input-ready' && m.runId === 101));
			send(0, start(102));
			send(1, start(103));
			await wait(() => hasEvent(102, 'waiting', 1) && hasEvent(103, 'waiting', 2));
			const snapshot = await fakeLockManager.query();
			expect(
				snapshot.pending
					.filter((item) => item.name === 'web-ml:training')
					.map((item) => item.clientId)
			).toEqual(['queue-a', 'queue-b']);
			expect(snapshot.held.some((item) => item.name.startsWith('web-ml:orchestrator:'))).toBe(
				false
			);
			send(0, { type: 'cancel', version: PROTOCOL_VERSION, runId: 101 });
			await wait(() => hasEvent(102, 'started') && hasEvent(103, 'waiting', 1));
			send(0, { type: 'cancel', version: PROTOCOL_VERSION, runId: 102 });
			await wait(() => hasEvent(103, 'started'));
			expect(
				messages.filter(
					(m) =>
						m.type === 'event' &&
						m.runId === 103 &&
						m.event.type === 'queue' &&
						m.event.state === 'started'
				)
			).toHaveLength(1);
			send(1, { type: 'cancel', version: PROTOCOL_VERSION, runId: 103 });
		} finally {
			for (let i = 0; i < 2; i++) send(i, { type: 'disconnect', version: PROTOCOL_VERSION });
		}
	});
	test('runtime instances maintain separate registries for the same endpoint and run id', async () => {
		const listeners: Array<(event: MessageEvent<OrchestratorRequestMessage>) => void> = [];
		const messages: OrchestratorResponseMessage[] = [];
		const endpoint: TrainingOrchestratorEndpoint = {
			postMessage: (message) => {
				messages.push(message);
			},
			addEventListener: (_type, listener) => {
				listeners.push(listener);
			}
		};
		const a = createTrainingOrchestratorRuntime({
			scope: { navigator: { locks: fakeLockManager.view('instance-a') } }
		});
		const b = createTrainingOrchestratorRuntime({
			scope: { navigator: { locks: fakeLockManager.view('instance-b') } }
		});
		a.attachTrainingClient(endpoint, 'dedicated');
		b.attachTrainingClient(endpoint, 'dedicated');
		expect(listeners).toHaveLength(2);
		const send = (index: number, message: OrchestratorRequestMessage) =>
			listeners[index]!(new MessageEvent('message', { data: message }));
		const waitForCount = async (type: OrchestratorResponseMessage['type'], count: number) => {
			const deadline = Date.now() + 2000;
			while (messages.filter((message) => message.type === type).length < count) {
				if (Date.now() > deadline)
					throw new Error(`Timed out waiting for ${count} ${type} replies`);
				await new Promise<void>((resolve) => setTimeout(resolve, 1));
			}
		};
		const start: OrchestratorRequestMessage = {
			type: 'run-start',
			clientLock: 'web-ml:client:runtime-test:1',
			version: PROTOCOL_VERSION,
			runId: 91,
			request: {
				algorithm: 'decision-tree-classifier',
				classLabels: ['a', 'b'],
				data: { kind: 'batches', sampleCount: 2, featureCount: 1, targetCount: 1 }
			}
		};
		try {
			send(0, start);
			await waitForCount('run-input-ready', 1);
			send(1, start);
			send(0, { type: 'cancel', version: PROTOCOL_VERSION, runId: 91 });
			await waitForCount('run-input-ready', 2);
			expect(messages.filter((message) => message.type === 'failure')).toHaveLength(0);
			send(1, { type: 'cancel', version: PROTOCOL_VERSION, runId: 91 });
		} finally {
			send(0, { type: 'disconnect', version: PROTOCOL_VERSION });
			send(1, { type: 'disconnect', version: PROTOCOL_VERSION });
		}
	});
	test('diagnostics runtime message trace, failures, cancellation and lock release', async () => {
		for (const scenario of ['success', 'invalid', 'cancel', 'sequence'] as const) {
			const channel = new MessageChannel();
			attachTrainingClient(
				channel.port1 as unknown as TrainingOrchestratorEndpoint,
				'dedicated'
			);
			const messages: Array<{
				type: string;
				runId?: number;
				code?: string;
				event?: { type: string };
			}> = [];
			let wake: (() => void) | undefined;
			channel.port2.onmessage = ({ data }) => {
				messages.push(data);
				wake?.();
			};
			const wait = async (type: string, runId?: number) => {
				while (
					!messages.some(
						(item) =>
							item.type === type && (runId === undefined || item.runId === runId)
					)
				)
					await new Promise<void>((resolve, reject) => {
						const timer = setTimeout(
							() =>
								reject(
									new Error(
										`${scenario}: waiting for ${type}/${runId}; got ${JSON.stringify(messages)}`
									)
								),
							2000
						);
						wake = () => {
							clearTimeout(timer);
							resolve();
						};
					});
				return messages.find(
					(item) => item.type === type && (runId === undefined || item.runId === runId)
				)!;
			};
			const post = (message: object) =>
				channel.port2.postMessage({ version: PROTOCOL_VERSION, ...message });
			await wait('ready');
			post({
				type: 'run-start',
				runId: 51,
				clientLock: 'web-ml:client:runtime-test:1',
				mode: 'dataset-diagnostics',
				request: {
					data: { sampleCount: 2, featureCount: 1, targetCount: 1 },
					model: { algorithm: 'k-means', options: { nClusters: 2 } },
					...(scenario === 'invalid' ? { thresholds: { vif: 1 } } : {})
				}
			});
			if (scenario === 'invalid')
				expect((await wait('failure', 51)).code).toBe('invalid-request');
			else {
				await wait('run-input-ready', 51);
				if (scenario === 'cancel') {
					post({ type: 'cancel', runId: 51 });
					expect((await wait('event', 51)).event?.type).toBe('cancelled');
				} else {
					post({
						type: 'run-batch',
						runId: 51,
						sequence: scenario === 'sequence' ? 1 : 0,
						batch: {
							rowCount: 2,
							features: new Float64Array([1, 2]),
							targets: new Float64Array([0, 1])
						}
					});
					if (scenario === 'sequence')
						expect((await wait('failure', 51)).code).toBe('invalid-request');
					else {
						await wait('batch-ack', 51);
						post({ type: 'run-input-complete', runId: 51 });
						await wait('diagnostics-result', 51);
					}
				}
			}
			const types = messages.filter((m) => m.runId === 51).map((m) => m.type);
			expect(types).toEqual(
				scenario === 'success'
					? ['run-input-ready', 'batch-ack', 'diagnostics-result']
					: scenario === 'invalid'
						? ['failure']
						: scenario === 'cancel'
							? ['run-input-ready', 'event']
							: ['run-input-ready', 'failure']
			);
			post({
				type: 'run-start',
				runId: 52,
				clientLock: 'web-ml:client:runtime-test:1',
				request: {
					algorithm: 'decision-tree-classifier',
					classLabels: ['a', 'b'],
					data: { sampleCount: 2, featureCount: 1, targetCount: 1 }
				}
			});
			await wait('run-input-ready', 52);
			post({ type: 'cancel', runId: 52 });
			while (
				!messages.some(
					(m) => m.runId === 52 && m.type === 'event' && m.event?.type === 'cancelled'
				)
			)
				await new Promise<void>((resolve, reject) => {
					const timer = setTimeout(
						() =>
							reject(new Error(`${scenario}: training cancellation did not settle`)),
						2000
					);
					wake = () => {
						clearTimeout(timer);
						resolve();
					};
				});
			post({ type: 'disconnect' });
			channel.port1.close();
			channel.port2.close();
		}
	}, 30000);
	test('rejects out-of-order and incomplete validation partitions', async () => {
		for (const malformed of ['wrong-partition', 'short-partition'] as const) {
			const channel = new MessageChannel();
			attachTrainingClient(
				channel.port1 as unknown as TrainingOrchestratorEndpoint,
				'dedicated'
			);
			const incoming: Array<{ type: string; code?: string }> = [];
			let wake: (() => void) | undefined;
			channel.port2.onmessage = (event) => {
				incoming.push(event.data as { type: string; code?: string });
				wake?.();
			};
			const waitFor = async (type: string) => {
				while (!incoming.some((item) => item.type === type))
					await new Promise<void>((resolve) => {
						wake = resolve;
					});
				return incoming.find((item) => item.type === type)!;
			};
			await waitFor('ready');
			channel.port2.postMessage({
				type: 'run-start',
				clientLock: 'web-ml:client:runtime-test:1',
				version: PROTOCOL_VERSION,
				runId: 31,
				request: {
					algorithm: 'decision-tree-classifier',
					classLabels: ['A', 'B'],
					data: { kind: 'batches', sampleCount: 2, featureCount: 1, targetCount: 1 },
					validation: { kind: 'batches', sampleCount: 1, featureCount: 1, targetCount: 1 }
				}
			});
			await waitFor('run-input-ready');
			if (malformed === 'wrong-partition')
				channel.port2.postMessage({
					type: 'run-batch',
					version: PROTOCOL_VERSION,
					runId: 31,
					partition: 'validation',
					sequence: 0,
					batch: {
						rowCount: 1,
						features: new Float64Array([0]),
						targets: new Float64Array([0])
					}
				});
			else
				channel.port2.postMessage({
					type: 'run-partition-end',
					version: PROTOCOL_VERSION,
					runId: 31,
					partition: 'training'
				});
			expect((await waitFor('failure')).code).toBe('invalid-request');
			channel.port2.postMessage({ type: 'disconnect', version: PROTOCOL_VERSION });
			channel.port1.close();
			channel.port2.close();
		}
	});
	test('handles status-request message', () => {
		let messageListener: ((event: any) => void) | undefined;
		const postMessageMock = mock((message: any) => {});

		const endpoint: TrainingOrchestratorEndpoint = {
			postMessage: postMessageMock,
			addEventListener: (type, listener) => {
				if (type === 'message') {
					messageListener = listener;
				}
			}
		};

		attachTrainingClient(endpoint, 'dedicated');

		expect(messageListener).toBeDefined();
		expect(postMessageMock).toHaveBeenCalledWith({
			type: 'ready',
			version: PROTOCOL_VERSION,
			workerMode: 'dedicated'
		});

		postMessageMock.mockClear();
		messageListener!({
			data: { type: 'status-request', version: PROTOCOL_VERSION - 1, requestId: 41 }
		} as MessageEvent<OrchestratorRequestMessage>);
		expect(postMessageMock).not.toHaveBeenCalled();

		// Send a status-request
		messageListener!({
			data: {
				type: 'status-request',
				version: PROTOCOL_VERSION,
				requestId: 42
			}
		} as any);

		expect(postMessageMock).toHaveBeenCalledWith({
			type: 'status-response',
			version: PROTOCOL_VERSION,
			requestId: 42,
			status: {
				activeComputeWorkers: 0,
				queuedJobs: 0
			}
		});
	});
});
