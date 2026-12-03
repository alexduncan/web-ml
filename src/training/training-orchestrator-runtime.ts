/// <reference lib="webworker" />

import {
	createTrainingEngine,
	validateMetadata,
	computeDatasetDiagnostics
} from './training-engine';
import { resolveDatasetDiagnosticsRequest } from './dataset-diagnostics-kernel';
import type { DatasetDiagnosticsRequest } from './dataset-diagnostics-types';
import { TrainingError, createAbortError } from './errors';
import { TrainingStateCache } from './TrainingStateCache';
import { ORCHESTRATOR_PROTOCOL_VERSION as PROTOCOL_VERSION } from './orchestrator-protocol';
import type {
	OrchestratorRequestMessage,
	OrchestratorResponseMessage,
	TrainingRequestMetadata,
	DatasetDiagnosticsRunMetadata
} from './orchestrator-protocol';
import type { InputPartition, PartitionMetadata } from './orchestrator-protocol';
import type { TrainingBatch, TrainingData, TrainingRequest, TrainingResult } from './types';

/**
 * Internal message endpoint contract shared by the two orchestrator shells.
 * @internal
 */
export interface TrainingOrchestratorEndpoint {
	postMessage(message: OrchestratorResponseMessage, transfer?: Transferable[]): void;
	addEventListener(
		type: 'message',
		listener: (event: MessageEvent<OrchestratorRequestMessage>) => void
	): void;
	start?(): void;
}

interface BatchEntry {
	readonly sequence: number;
	readonly batch: TrainingBatch;
}

interface BatchWaiter {
	readonly resolve: (entry: BatchEntry | undefined) => void;
	readonly reject: (error: unknown) => void;
}

/** Internal subset of the browser Web Locks API. @internal */
export interface LockManagerLike {
	request<T>(
		name: string,
		options: { readonly mode: 'exclusive'; readonly signal: AbortSignal },
		callback: () => Promise<T>
	): Promise<T>;
	query?(): Promise<{
		readonly held?: readonly {
			readonly name?: string;
			readonly mode?: 'exclusive' | 'shared';
			readonly clientId?: string;
		}[];
		readonly pending?: readonly {
			readonly name?: string;
			readonly mode?: 'exclusive' | 'shared';
			readonly clientId?: string;
		}[];
	}>;
}

/** Injected runtime environment; timing options are used by queue observation. @internal */
export interface TrainingOrchestratorRuntimeOptions {
	readonly scope: { readonly navigator?: { readonly locks?: LockManagerLike } };
	readonly queuePollIntervalMs?: number;
	readonly now?: () => number;
}

/** An independently scoped orchestrator runtime. @internal */
export interface TrainingOrchestratorRuntime {
	attachTrainingClient(...args: Parameters<typeof attachTrainingClient>): void;
}

class BatchChannel {
	private readonly values: BatchEntry[] = [];
	private readonly waiters: BatchWaiter[] = [];
	private ended = false;
	private failure?: Error;

	constructor(
		private readonly endpoint: TrainingOrchestratorEndpoint,
		private readonly runId: number,
		private readonly send: (
			endpoint: TrainingOrchestratorEndpoint,
			message: OrchestratorResponseMessage,
			transfer?: Transferable[]
		) => void,
		private readonly partition?: InputPartition
	) {}
	private loan?: {
		resolve: (value: { features: Float64Array; targets?: Float64Array }) => void;
		reject: (error: unknown) => void;
		metadata: PartitionMetadata;
	};

	async loadProvider(
		metadata: PartitionMetadata,
		features: Float64Array,
		targets?: Float64Array,
		rawFeatures = false
	): Promise<void> {
		if (!this.partition || this.loan || this.ended || this.failure)
			throw new TrainingError('invalid-request', 'Invalid provider loan state.');
		let loanFeatures: Float64Array, loanTargets: Float64Array | undefined;
		try {
			loanFeatures = new Float64Array(metadata.sampleCount * metadata.featureCount);
			loanTargets = metadata.targetCount
				? new Float64Array(metadata.sampleCount * metadata.targetCount)
				: undefined;
		} catch {
			throw new TrainingError(
				'wasm-out-of-memory',
				'Unable to allocate provider destination.'
			);
		}
		// Raw tabular rows use NaN for a missing value, so an unfilled cell is marked +Infinity.
		loanFeatures.fill(rawFeatures ? Number.POSITIVE_INFINITY : Number.NaN);
		loanTargets?.fill(NaN);
		const received = new Promise<{ features: Float64Array; targets?: Float64Array }>(
			(resolve, reject) => {
				this.loan = { resolve, reject, metadata };
			}
		);
		this.send(
			this.endpoint,
			{
				type: 'provider-destination',
				version: PROTOCOL_VERSION,
				runId: this.runId,
				partition: this.partition,
				features: loanFeatures,
				...(loanTargets ? { targets: loanTargets } : {})
			},
			[loanFeatures.buffer, ...(loanTargets ? [loanTargets.buffer] : [])]
		);
		const filled = await received;
		features.set(filled.features);
		if (targets && filled.targets) targets.set(filled.targets);
		this.send(this.endpoint, {
			type: 'provider-ack',
			version: PROTOCOL_VERSION,
			runId: this.runId,
			partition: this.partition
		});
	}

	fillProvider(features: Float64Array, targets?: Float64Array): boolean {
		const loan = this.loan;
		if (!loan) {
			this.fail(new TrainingError('invalid-request', 'Unexpected provider reply.'));
			return false;
		}
		this.loan = undefined;
		if (
			!(features instanceof Float64Array) ||
			features.byteOffset !== 0 ||
			!(features.buffer instanceof ArrayBuffer) ||
			features.byteLength !== features.buffer.byteLength ||
			features.length !== loan.metadata.sampleCount * loan.metadata.featureCount ||
			(loan.metadata.targetCount
				? !(targets instanceof Float64Array) ||
					targets.byteOffset !== 0 ||
					!(targets.buffer instanceof ArrayBuffer) ||
					targets.byteLength !== targets.buffer.byteLength ||
					targets.length !== loan.metadata.sampleCount * loan.metadata.targetCount
				: targets !== undefined)
		) {
			loan.reject(new TrainingError('invalid-request', 'Invalid provider reply buffers.'));
			return false;
		}
		loan.resolve({ features, targets });
		return true;
	}

	push(entry: BatchEntry): void {
		if (this.ended || this.failure) return;
		const waiter = this.waiters.shift();
		if (waiter) waiter.resolve(entry);
		else this.values.push(entry);
	}

	end(): void {
		this.ended = true;
		while (this.waiters.length > 0) this.waiters.shift()?.resolve(undefined);
	}

	fail(error: Error): void {
		this.failure = error;
		this.ended = true;
		this.loan?.reject(error);
		this.loan = undefined;
		while (this.waiters.length > 0) this.waiters.shift()?.reject(error);
	}

	async *iterate(): AsyncIterable<TrainingBatch> {
		while (true) {
			const entry = await this.next();
			if (!entry) return;
			yield entry.batch;
			this.send(this.endpoint, {
				type: 'batch-ack',
				version: PROTOCOL_VERSION,
				runId: this.runId,
				sequence: entry.sequence,
				...(this.partition ? { partition: this.partition } : {})
			});
		}
	}

	private next(): Promise<BatchEntry | undefined> {
		if (this.values.length > 0) return Promise.resolve(this.values.shift());
		if (this.failure) return Promise.reject(this.failure);
		if (this.ended) return Promise.resolve(undefined);
		return new Promise((resolve, reject) => this.waiters.push({ resolve, reject }));
	}
}

interface OrchestratedRun {
	readonly mode: 'train' | 'dataset-diagnostics';
	readonly clientLock: string;
	released: boolean;
	readonly channel: BatchChannel;
	readonly validationChannel?: BatchChannel;
	readonly controller: AbortController;
	readonly cacheKey?: string;
	acceptingInput: boolean;
	clearCacheOnCancel: boolean;
	activePartition?: InputPartition;
	lastSequence: number;
	readonly metadata: TrainingRequestMetadata | DatasetDiagnosticsRunMetadata;
	readonly partitionRows: Record<InputPartition, number>;
	readonly providerDone: Set<InputPartition>;
	protocolFailure?: TrainingError;
}

/** Create a runtime with its own engine, cache and client registry. @internal */
export function createTrainingOrchestratorRuntime(
	options: TrainingOrchestratorRuntimeOptions
): TrainingOrchestratorRuntime {
	const scope = options.scope;
	const engine = createTrainingEngine();
	const trainingStateCache = new TrainingStateCache();
	const runs = new Map<
		TrainingOrchestratorEndpoint,
		{
			readonly runs: Map<number, OrchestratedRun>;
			readonly watchers: Map<string, AbortController>;
			closed: boolean;
		}
	>();
	const closedEndpoints = new WeakSet<TrainingOrchestratorEndpoint>();
	/** Send a typed response to one page client connected to this orchestrator. */
	function post(
		endpoint: TrainingOrchestratorEndpoint,
		message: OrchestratorResponseMessage,
		transfer?: Transferable[],
		run?: OrchestratedRun
	): void {
		if (closedEndpoints.has(endpoint) || run?.released) return;
		if (transfer) endpoint.postMessage(message, transfer);
		else endpoint.postMessage(message);
	}
	const TRAINING_LOCK = 'web-ml:training';
	type WaitingRun = {
		readonly endpoint: TrainingOrchestratorEndpoint;
		readonly runId: number;
		readonly state: OrchestratedRun;
		readonly requestedAt: number;
		lastAhead?: number;
		timer?: ReturnType<typeof setTimeout>;
	};
	const outstanding: WaitingRun[] = [];
	const now = options.now ?? (() => performance.now());
	const pollInterval = options.queuePollIntervalMs ?? 1000;
	let callbackRunning = false;
	let clientId: string | undefined;
	let marker:
		| {
				readonly name: string;
				readonly controller: AbortController;
				readonly release: () => void;
		  }
		| undefined;

	function releaseMarker(): void {
		const current = marker;
		if (!current) return;
		marker = undefined;
		current.release();
		current.controller.abort();
	}

	function releaseMarkerIfIdle(): void {
		if (outstanding.length === 0 && !callbackRunning) releaseMarker();
	}

	function removeOutstanding(waiting: WaitingRun): void {
		const index = outstanding.indexOf(waiting);
		if (index !== -1) outstanding.splice(index, 1);
		if (waiting.timer !== undefined) clearTimeout(waiting.timer);
		waiting.timer = undefined;
		releaseMarkerIfIdle();
	}

	function ensureMarker(locks: LockManagerLike): void {
		if (!locks.query || clientId !== undefined || marker) return;
		const controller = new AbortController();
		let release!: () => void;
		const holder = new Promise<void>((resolve) => {
			release = resolve;
		});
		const current = { name: `web-ml:orchestrator:${crypto.randomUUID()}`, controller, release };
		marker = current;
		try {
			void locks
				.request(
					current.name,
					{ mode: 'exclusive', signal: controller.signal },
					() => holder
				)
				.catch(() => {
					if (marker === current) marker = undefined;
				});
		} catch {
			if (marker === current) marker = undefined;
		}
	}

	function observeWaiting(waiting: WaitingRun, locks: LockManagerLike): void {
		const active = () =>
			outstanding.includes(waiting) &&
			!waiting.state.controller.signal.aborted &&
			!waiting.state.released &&
			!closedEndpoints.has(waiting.endpoint);
		if (!locks.query) {
			if (active() && waiting.state.mode === 'train')
				post(
					waiting.endpoint,
					{
						type: 'event',
						version: PROTOCOL_VERSION,
						runId: waiting.runId,
						event: { type: 'queue', state: 'waiting' }
					},
					undefined,
					waiting.state
				);
			return;
		}
		const query = locks.query.bind(locks);
		const poll = async (): Promise<void> => {
			if (!active()) return;
			try {
				const snapshot = await query();
				if (!active()) return;
				const current = marker;
				const discovered =
					current && snapshot.held?.find((item) => item.name === current.name)?.clientId;
				if (discovered !== undefined) {
					clientId = discovered;
					releaseMarker();
				}
				if (clientId !== undefined && snapshot.held && snapshot.pending) {
					const held = snapshot.held.filter((item) => item.name === TRAINING_LOCK);
					const pending = snapshot.pending.filter((item) => item.name === TRAINING_LOCK);
					const ours = pending.filter((item) => item.clientId === clientId);
					let candidates = outstanding.filter(
						(item) => !item.state.controller.signal.aborted
					);
					if (!callbackRunning && held.some((item) => item.clientId === clientId))
						candidates = candidates.slice(1);
					const index = candidates.indexOf(waiting);
					if (index !== -1 && candidates.length === ours.length) {
						const ahead = held.length + pending.indexOf(ours[index]!);
						if (
							ahead > 0 &&
							waiting.lastAhead !== ahead &&
							waiting.state.mode === 'train' &&
							active()
						) {
							waiting.lastAhead = ahead;
							post(
								waiting.endpoint,
								{
									type: 'event',
									version: PROTOCOL_VERSION,
									runId: waiting.runId,
									event: { type: 'queue', state: 'waiting', runsAhead: ahead }
								},
								undefined,
								waiting.state
							);
						}
					}
				}
			} catch {
				// A failed snapshot cannot identify a run; retry on the next tick.
			}
			if (active())
				waiting.timer = setTimeout(() => {
					void poll();
				}, pollInterval);
		};
		void poll();
	}

	/** Execute one command while holding the origin-wide exclusive web-ml training lock. */
	async function startRun(
		endpoint: TrainingOrchestratorEndpoint,
		runId: number,
		metadata: TrainingRequestMetadata | DatasetDiagnosticsRunMetadata,
		state: OrchestratedRun
	): Promise<void> {
		let lockAcquired = false;
		let waiting: WaitingRun | undefined;
		try {
			const locks = getLockManager();
			if (!locks)
				throw new TrainingError('environment-not-supported', webLocksUnavailableMessage());
			waiting = { endpoint, runId, state, requestedAt: now() };
			outstanding.push(waiting);
			const entry = waiting;
			const requested = locks.request(
				TRAINING_LOCK,
				{ mode: 'exclusive', signal: state.controller.signal },
				async () => {
					callbackRunning = true;
					removeOutstanding(entry);
					try {
						if (state.controller.signal.aborted) throw createAbortError();
						lockAcquired = true;
						if (state.mode === 'train')
							post(
								endpoint,
								{
									type: 'event',
									version: PROTOCOL_VERSION,
									runId,
									event: {
										type: 'queue',
										state: 'started',
										waitedMs: Math.max(0, now() - entry.requestedAt)
									}
								},
								undefined,
								state
							);
						if (state.controller.signal.aborted) throw createAbortError();
						const diagnostics =
							state.mode === 'dataset-diagnostics'
								? diagnosticsRequestFromMetadata(
										metadata as DatasetDiagnosticsRunMetadata,
										state
									)
								: undefined;
						const resolved = diagnostics
							? resolveDatasetDiagnosticsRequest(diagnostics)
							: undefined;
						if (!diagnostics) {
							validateMetadata(
								requestFromMetadata(metadata as TrainingRequestMetadata, state)
							);
							if (state.cacheKey) await markIncompleteBestEffort(state.cacheKey);
						}
						if (state.controller.signal.aborted) throw createAbortError();
						state.acceptingInput = true;
						post(
							endpoint,
							{
								type: 'run-input-ready',
								version: PROTOCOL_VERSION,
								runId
							},
							undefined,
							state
						);
						if (diagnostics && resolved) {
							const result = await computeDatasetDiagnostics(diagnostics, resolved, {
								signal: state.controller.signal
							});
							if (state.controller.signal.aborted) throw createAbortError();
							const transfer: Transferable[] = [];
							if (result.correlation)
								transfer.push(result.correlation.matrix.data.buffer as ArrayBuffer);
							if (result.varianceInflation)
								transfer.push(
									result.varianceInflation.values.buffer as ArrayBuffer
								);
							post(
								endpoint,
								{
									type: 'diagnostics-result',
									version: PROTOCOL_VERSION,
									runId,
									result
								},
								transfer,
								state
							);
						} else
							await trainUnderLock(
								endpoint,
								runId,
								metadata as TrainingRequestMetadata,
								state
							);
					} finally {
						callbackRunning = false;
						releaseMarkerIfIdle();
					}
				}
			);
			ensureMarker(locks);
			if (state.mode === 'train') observeWaiting(entry, locks);
			await requested;
		} catch (error) {
			if (state.protocolFailure) {
				post(
					endpoint,
					{
						type: 'failure',
						version: PROTOCOL_VERSION,
						runId,
						code: state.protocolFailure.code,
						message: state.protocolFailure.message
					},
					undefined,
					state
				);
			} else if (state.controller.signal.aborted || isAbort(error)) {
				if (state.clearCacheOnCancel && state.cacheKey)
					await clearBestEffort(state.cacheKey);
				post(
					endpoint,
					{
						type: 'event',
						version: PROTOCOL_VERSION,
						runId,
						event: { type: 'cancelled' }
					},
					undefined,
					state
				);
			} else {
				const failure =
					error instanceof TrainingError
						? error.toFailure()
						: new TrainingError(
								lockAcquired ? 'numerical-failure' : 'environment-not-supported',
								lockAcquired
									? errorMessage(error)
									: `Web Locks API could not grant the exclusive training lock: ${errorMessage(error)}`
							).toFailure();
				post(
					endpoint,
					{
						type: 'failure',
						version: PROTOCOL_VERSION,
						runId,
						code: failure.code,
						message: failure.message
					},
					undefined,
					state
				);
			}
		} finally {
			if (waiting) removeOutstanding(waiting);
			runs.get(endpoint)?.runs.delete(runId);
		}
	}

	function diagnosticsRequestFromMetadata(
		metadata: DatasetDiagnosticsRunMetadata,
		state: OrchestratedRun
	): DatasetDiagnosticsRequest & { readonly data: TrainingData } {
		return { ...metadata, data: { ...metadata.data, batches: state.channel.iterate() } };
	}

	/** Run the numerical engine and forward its events while the exclusive lock is held. */
	async function trainUnderLock(
		endpoint: TrainingOrchestratorEndpoint,
		runId: number,
		metadata: TrainingRequestMetadata,
		state: OrchestratedRun
	): Promise<void> {
		const request = requestFromMetadata(metadata, state);
		const run = engine.train(request, { signal: state.controller.signal });
		const forwardEvents = (async () => {
			for await (const event of run.events) {
				if (event.type === 'phase' && event.phase === 'queued') continue;
				if (
					state.protocolFailure &&
					(event.type === 'cancelled' || event.type === 'failed')
				)
					continue;
				post(
					endpoint,
					{ type: 'event', version: PROTOCOL_VERSION, runId, event },
					undefined,
					state
				);
			}
		})();
		try {
			const { result, trainingMetrics, validationMetrics } = await run.outcome;
			await forwardEvents;
			if (state.controller.signal.aborted) throw createAbortError();
			if (state.cacheKey)
				await markCompletedBestEffort(state.cacheKey, metadata, result, validationMetrics);
			if (state.controller.signal.aborted) {
				if (state.cacheKey) await clearBestEffort(state.cacheKey);
				throw createAbortError();
			}
			post(
				endpoint,
				{
					type: 'result',
					version: PROTOCOL_VERSION,
					runId,
					result,
					trainingMetrics,
					...(validationMetrics ? { validationMetrics } : {})
				},
				undefined,
				state
			);
		} catch (error) {
			await forwardEvents.catch(() => undefined);
			if (state.protocolFailure) {
				post(
					endpoint,
					{
						type: 'failure',
						version: PROTOCOL_VERSION,
						runId,
						code: state.protocolFailure.code,
						message: state.protocolFailure.message
					},
					undefined,
					state
				);
			} else if (state.controller.signal.aborted || isAbort(error)) {
				if (state.clearCacheOnCancel && state.cacheKey)
					await clearBestEffort(state.cacheKey);
				post(
					endpoint,
					{
						type: 'event',
						version: PROTOCOL_VERSION,
						runId,
						event: { type: 'cancelled' }
					},
					undefined,
					state
				);
			} else {
				const failure =
					error instanceof TrainingError
						? error.toFailure()
						: new TrainingError('numerical-failure', errorMessage(error)).toFailure();
				post(
					endpoint,
					{
						type: 'failure',
						version: PROTOCOL_VERSION,
						runId,
						code: failure.code,
						message: failure.message
					},
					undefined,
					state
				);
			}
		} finally {
			await run.finished;
		}
	}

	function rejectInput(state: OrchestratedRun, message: string): void {
		if (state.protocolFailure) return;
		state.protocolFailure = new TrainingError('invalid-request', message);
		state.channel.fail(state.protocolFailure);
		state.validationChannel?.fail(state.protocolFailure);
		state.controller.abort();
	}

	function requestFromMetadata(
		metadata: TrainingRequestMetadata,
		state: OrchestratedRun
	): TrainingRequest {
		if (
			metadata.validation &&
			((metadata.data.kind !== 'provider' && metadata.data.kind !== 'batches') ||
				(metadata.validation.kind !== 'provider' && metadata.validation.kind !== 'batches'))
		)
			throw new TrainingError('invalid-request', 'Invalid partition source kind.');
		const partition = (
			data: PartitionMetadata | TrainingRequestMetadata['data'],
			channel: BatchChannel
		): TrainingData | import('./types').DatasetProvider => {
			const { kind, ...dimensions } = data;
			if (kind === 'provider')
				return {
					...dimensions,
					load: (features, targets) =>
						channel.loadProvider(
							data as PartitionMetadata,
							features,
							targets,
							metadata.preprocessing !== undefined
						)
				};
			return { ...dimensions, batches: channel.iterate() };
		};
		const { validation, ...rest } = metadata;
		return {
			...rest,
			data: partition(metadata.data, state.channel),
			...(validation
				? {
						validation: {
							data: partition(validation, state.validationChannel!),
							...(validation.completeMetrics !== undefined
								? { completeMetrics: validation.completeMetrics }
								: {}),
							...(validation.positiveLabel !== undefined
								? { positiveLabel: validation.positiveLabel }
								: {})
						}
					}
				: {})
		} as TrainingRequest;
	}

	/** Route batch, cancellation, and request messages from one connected page client. */
	function handleMessage(
		endpoint: TrainingOrchestratorEndpoint,
		message: OrchestratorRequestMessage
	): void {
		if (!message || message.version !== PROTOCOL_VERSION) return;
		const record = runs.get(endpoint);
		if (!record || record.closed) return;
		const clientRuns = record.runs;
		switch (message.type) {
			case 'cache-check':
				void checkCachedState(endpoint, message.requestId, message.cacheKey);
				break;
			case 'cache-clear':
				void clearCachedState(endpoint, message.requestId, message.cacheKey);
				break;
			case 'run-start': {
				if (clientRuns.has(message.runId)) return;
				const training = message.mode !== 'dataset-diagnostics' ? message : undefined;
				let state!: OrchestratedRun;
				const send = (
					target: TrainingOrchestratorEndpoint,
					response: OrchestratorResponseMessage,
					transfer?: Transferable[]
				) => post(target, response, transfer, state);
				state = {
					mode: training ? 'train' : 'dataset-diagnostics',
					clientLock: message.clientLock,
					released: false,
					channel: new BatchChannel(
						endpoint,
						message.runId,
						send,
						training?.request.validation ? 'training' : undefined
					),
					...(training?.request.validation
						? {
								validationChannel: new BatchChannel(
									endpoint,
									message.runId,
									send,
									'validation'
								),
								activePartition: 'training' as const
							}
						: {}),
					controller: new AbortController(),
					cacheKey: training?.cacheKey,
					acceptingInput: false,
					clearCacheOnCancel: false,
					lastSequence: -1,
					metadata: message.request,
					partitionRows: { training: 0, validation: 0 },
					providerDone: new Set()
				};
				clientRuns.set(message.runId, state);
				void startRun(endpoint, message.runId, message.request, state).catch(
					(error: unknown) => {
						clientRuns.delete(message.runId);
						const failure =
							error instanceof TrainingError
								? error.toFailure()
								: new TrainingError(
										'numerical-failure',
										errorMessage(error)
									).toFailure();
						post(
							endpoint,
							{
								type: 'failure',
								version: PROTOCOL_VERSION,
								runId: message.runId,
								code: failure.code,
								message: failure.message
							},
							undefined,
							state
						);
					}
				);
				watchClientLock(endpoint, message.clientLock);
				break;
			}
			case 'run-batch': {
				const state = clientRuns.get(message.runId);
				if (state?.acceptingInput) {
					const channel =
						message.partition === 'validation'
							? state.validationChannel
							: state.channel;
					if (
						(state.validationChannel && !message.partition) ||
						message.partition !== state.activePartition ||
						message.sequence !== state.lastSequence + 1 ||
						!channel
					) {
						rejectInput(state, 'Unexpected partition or batch sequence.');
						break;
					}
					if (message.partition) {
						const meta =
							message.partition === 'training'
								? (state.metadata as TrainingRequestMetadata).data
								: (state.metadata as TrainingRequestMetadata).validation!;
						const batch = message.batch;
						const exact = (v: Float64Array | undefined, size: number): boolean =>
							v instanceof Float64Array &&
							v.buffer instanceof ArrayBuffer &&
							v.byteOffset === 0 &&
							v.byteLength === v.buffer.byteLength &&
							v.length === size;
						if (
							meta.kind !== 'batches' ||
							!Number.isSafeInteger(batch.rowCount) ||
							batch.rowCount < 1 ||
							!exact(batch.features, batch.rowCount * meta.featureCount) ||
							(meta.targetCount
								? !exact(batch.targets, batch.rowCount * meta.targetCount)
								: !!batch.targets?.length) ||
							state.partitionRows[message.partition] + batch.rowCount >
								meta.sampleCount
						) {
							rejectInput(state, 'Invalid partition batch.');
							break;
						}
						state.partitionRows[message.partition] += batch.rowCount;
					}
					state.lastSequence = message.sequence;
					channel.push({ sequence: message.sequence, batch: message.batch });
				}
				break;
			}
			case 'run-partition-end': {
				const state = clientRuns.get(message.runId);
				if (!state?.acceptingInput || state.activePartition !== message.partition) {
					if (state) rejectInput(state, 'Unexpected partition end.');
					break;
				}
				const meta =
					message.partition === 'training'
						? (state.metadata as TrainingRequestMetadata).data
						: (state.metadata as TrainingRequestMetadata).validation!;
				const channel = (
					message.partition === 'training' ? state.channel : state.validationChannel
				)!;
				if (
					meta.kind === 'provider'
						? !state.providerDone.has(message.partition)
						: state.partitionRows[message.partition] !== meta.sampleCount
				) {
					rejectInput(state, 'Incomplete partition.');
					break;
				}
				channel.end();
				state.activePartition = message.partition === 'training' ? 'validation' : undefined;
				break;
			}
			case 'run-provider-filled': {
				const state = clientRuns.get(message.runId);
				if (!state?.acceptingInput || state.activePartition !== message.partition) {
					if (state) rejectInput(state, 'Unexpected provider partition.');
					break;
				}
				const meta =
					message.partition === 'training'
						? (state.metadata as TrainingRequestMetadata).data
						: (state.metadata as TrainingRequestMetadata).validation!;
				const channel = (
					message.partition === 'training' ? state.channel : state.validationChannel
				)!;
				if (meta.kind !== 'provider' || state.providerDone.has(message.partition)) {
					rejectInput(state, 'Unexpected provider reply.');
					break;
				}
				if (channel.fillProvider(message.features, message.targets))
					state.providerDone.add(message.partition);
				else rejectInput(state, 'Invalid provider reply buffers.');
				break;
			}
			case 'run-input-complete':
				if (clientRuns.get(message.runId)?.acceptingInput) {
					const state = clientRuns.get(message.runId)!;
					if (state.validationChannel) {
						rejectInput(state, 'Expected partition end messages.');
					} else state.channel.end();
				}
				break;
			case 'run-input-error':
				if (clientRuns.get(message.runId)?.acceptingInput) {
					rejectInput(clientRuns.get(message.runId)!, message.message);
				}
				break;
			case 'cancel': {
				const state = clientRuns.get(message.runId);
				if (state && !state.released) {
					state.clearCacheOnCancel = true;
					state.channel.fail(createAbortError());
					state.validationChannel?.fail(createAbortError());
					state.controller.abort();
				}
				break;
			}
			case 'status-request':
				post(endpoint, {
					type: 'status-response',
					version: PROTOCOL_VERSION,
					requestId: message.requestId,
					status: engine.getDiagnostics()
				});
				break;
			case 'disconnect':
				closeClient(endpoint);
				break;
		}
	}

	/** Read cached state and report storage failures through the cache protocol.
	 * @param endpoint - Client connection that requested the lookup.
	 * @param requestId - Cache operation identifier to include in the response.
	 * @param cacheKey - Application-provided cache identity.
	 * @returns A promise resolved after the state response is sent.
	 * @throws This function reports storage failures through a protocol response.
	 * @example
	 * ```ts
	 * await checkCachedState(endpoint, requestId, cacheKey);
	 * ```
	 * @internal
	 */
	async function checkCachedState(
		endpoint: TrainingOrchestratorEndpoint,
		requestId: number,
		cacheKey: string
	): Promise<void> {
		try {
			const entry = await trainingStateCache.get(cacheKey);
			post(endpoint, {
				type: 'cache-state',
				version: PROTOCOL_VERSION,
				requestId,
				state: entry
					? entry.status === 'incomplete'
						? { status: 'incomplete' }
						: {
								status: 'completed',
								request: entry.request,
								result: entry.result,
								...(entry.validationMetrics
									? { validationMetrics: entry.validationMetrics }
									: {})
							}
					: false
			});
		} catch (error) {
			postCacheError(endpoint, requestId, error);
		}
	}

	/** Delete cached state and report storage failures through the cache protocol.
	 * @param endpoint - Client connection that requested deletion.
	 * @param requestId - Cache operation identifier to include in the response.
	 * @param cacheKey - Application-provided cache identity.
	 * @returns A promise resolved after deletion or an error response is sent.
	 * @throws This function reports storage failures through a protocol response.
	 * @example
	 * ```ts
	 * await clearCachedState(endpoint, requestId, cacheKey);
	 * ```
	 * @internal
	 */
	async function clearCachedState(
		endpoint: TrainingOrchestratorEndpoint,
		requestId: number,
		cacheKey: string
	): Promise<void> {
		try {
			await trainingStateCache.clear(cacheKey);
			post(endpoint, { type: 'cache-cleared', version: PROTOCOL_VERSION, requestId });
		} catch (error) {
			postCacheError(endpoint, requestId, error);
		}
	}

	/** Persist an incomplete marker without turning a storage failure into a training failure.
	 * @param cacheKey - Application-provided cache identity.
	 * @returns A promise resolved after the best-effort write.
	 * @throws This function suppresses storage errors.
	 * @example
	 * ```ts
	 * await markIncompleteBestEffort(cacheKey);
	 * ```
	 * @internal
	 */
	async function markIncompleteBestEffort(cacheKey: string): Promise<void> {
		try {
			await trainingStateCache.markIncomplete(cacheKey);
		} catch {
			// Caching is optional; training continues when browser storage is unavailable.
		}
	}

	/** Persist a completed result without turning a storage failure into a training failure.
	 * @param cacheKey - Application-provided cache identity.
	 * @param request - Request options and dimensions needed for hydration.
	 * @param result - Portable result returned by the engine.
	 * @returns A promise resolved after the best-effort write.
	 * @throws This function suppresses storage errors.
	 * @example
	 * ```ts
	 * await markCompletedBestEffort(cacheKey, metadata, result);
	 * ```
	 * @internal
	 */
	async function markCompletedBestEffort(
		cacheKey: string,
		request: TrainingRequestMetadata,
		result: TrainingResult,
		validationMetrics?:
			| import('../metrics/types').ClassificationMetrics
			| import('../metrics/types').RegressionMetrics
	): Promise<void> {
		try {
			await trainingStateCache.markCompleted(cacheKey, request, result, validationMetrics);
		} catch {
			// Caching is optional; the current page still receives the fitted model.
		}
	}

	/** Clear a cancelled run's marker without delaying cancellation on storage failures.
	 * @param cacheKey - Application-provided cache identity.
	 * @returns A promise resolved after the best-effort deletion.
	 * @throws This function suppresses storage errors.
	 * @example
	 * ```ts
	 * await clearBestEffort(cacheKey);
	 * ```
	 * @internal
	 */
	async function clearBestEffort(cacheKey: string): Promise<void> {
		try {
			await trainingStateCache.clear(cacheKey);
		} catch {
			// The entry can be cleared explicitly later if browser storage is temporarily unavailable.
		}
	}

	/** Send a typed failure response for a cache operation.
	 * @param endpoint - Client connection that requested the operation.
	 * @param requestId - Cache operation identifier to include in the response.
	 * @param error - The storage failure to report.
	 * @returns This function does not return a value.
	 * @throws This function does not throw.
	 * @example
	 * ```ts
	 * postCacheError(endpoint, requestId, error);
	 * ```
	 * @internal
	 */
	function postCacheError(
		endpoint: TrainingOrchestratorEndpoint,
		requestId: number,
		error: unknown
	): void {
		const failure =
			error instanceof TrainingError
				? error.toFailure()
				: new TrainingError('storage-unavailable', errorMessage(error)).toFailure();
		post(endpoint, {
			type: 'cache-error',
			version: PROTOCOL_VERSION,
			requestId,
			code: failure.code,
			message: failure.message
		});
	}

	function releaseRunsOf(endpoint: TrainingOrchestratorEndpoint, name: string): void {
		for (const state of runs.get(endpoint)?.runs.values() ?? []) {
			if (state.clientLock !== name || state.released) continue;
			state.released = true;
			state.channel.fail(createAbortError());
			state.validationChannel?.fail(createAbortError());
			state.controller.abort();
		}
	}

	function watchClientLock(endpoint: TrainingOrchestratorEndpoint, name: string): void {
		const locks = getLockManager();
		if (!locks || closedEndpoints.has(endpoint)) return;
		const byName = runs.get(endpoint)?.watchers;
		if (!byName) return;
		if (byName.has(name)) return;
		const controller = new AbortController();
		byName.set(name, controller);
		const current = byName;
		try {
			void locks
				.request(name, { mode: 'exclusive', signal: controller.signal }, async () => {
					if (current.get(name) !== controller || closedEndpoints.has(endpoint)) return;
					releaseRunsOf(endpoint, name);
					current.delete(name);
				})
				.catch(() => {
					if (current.get(name) === controller) current.delete(name);
				});
		} catch {
			current.delete(name);
		}
	}

	/** Cancel only the disconnected page's work and let any active run release its lock. */
	function closeClient(endpoint: TrainingOrchestratorEndpoint): void {
		if (closedEndpoints.has(endpoint)) return;
		const record = runs.get(endpoint);
		if (record) record.closed = true;
		closedEndpoints.add(endpoint);
		for (const watcher of record?.watchers.values() ?? []) watcher.abort();
		record?.watchers.clear();
		if (!record) return;
		runs.delete(endpoint);
		for (const state of record.runs.values()) {
			state.released = true;
			state.channel.fail(createAbortError());
			state.validationChannel?.fail(createAbortError());
			state.controller.abort();
		}
	}

	/**
	 * Attach a SharedWorker port or dedicated-worker scope to the common orchestrator.
	 *
	 * @param endpoint - Message endpoint owned by one page client.
	 * @param workerMode - Whether this endpoint is shared, dedicated, or requesting fallback.
	 * @returns This function does not return a value.
	 * @throws This function reports missing Web Locks through the ready message.
	 * @example
	 * ```ts
	 * attachTrainingClient(self as unknown as TrainingOrchestratorEndpoint, 'dedicated');
	 * ```
	 * @internal
	 */
	function attachClient(
		endpoint: TrainingOrchestratorEndpoint,
		workerMode: 'shared' | 'dedicated' | 'fallback-required'
	): void {
		if (!getLockManager()) {
			post(endpoint, {
				type: 'ready',
				version: PROTOCOL_VERSION,
				error: { code: 'environment-not-supported', message: webLocksUnavailableMessage() }
			});
			return;
		}
		if (workerMode === 'fallback-required') {
			post(endpoint, { type: 'ready', version: PROTOCOL_VERSION, workerMode });
			return;
		}
		runs.set(endpoint, { runs: new Map(), watchers: new Map(), closed: false });
		endpoint.addEventListener('message', (messageEvent) =>
			handleMessage(endpoint, messageEvent.data)
		);
		endpoint.start?.();
		post(endpoint, { type: 'ready', version: PROTOCOL_VERSION, workerMode });
	}

	function getLockManager(): LockManagerLike | undefined {
		const candidate = (
			scope as unknown as { readonly navigator?: { readonly locks?: unknown } }
		).navigator?.locks;
		if (typeof candidate !== 'object' || candidate === null) return undefined;
		if (typeof (candidate as { readonly request?: unknown }).request !== 'function')
			return undefined;
		return candidate as LockManagerLike;
	}

	function webLocksUnavailableMessage(): string {
		return 'The Web Locks API is required inside the training worker to guarantee exclusive training, but it is unavailable. Use a secure context (HTTPS or localhost) and a browser that supports Web Locks.';
	}

	function errorMessage(error: unknown): string {
		return error instanceof Error ? error.message : String(error);
	}

	function isAbort(error: unknown): boolean {
		return error instanceof Error && error.name === 'AbortError';
	}

	return { attachTrainingClient: attachClient };
}

let defaultRuntime: TrainingOrchestratorRuntime | undefined;

/** Attach a page endpoint to the lazily created default runtime. @internal */
export function attachTrainingClient(
	endpoint: TrainingOrchestratorEndpoint,
	workerMode: 'shared' | 'dedicated' | 'fallback-required'
): void {
	defaultRuntime ??= createTrainingOrchestratorRuntime({
		scope: self as unknown as TrainingOrchestratorRuntimeOptions['scope']
	});
	defaultRuntime.attachTrainingClient(endpoint, workerMode);
}
