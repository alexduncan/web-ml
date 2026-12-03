import { createAbortError, TrainingError } from './errors';
import { assertOriginalClassOptions } from './class-label-options';
import type { DiagnosticsOrchestratorEndpoint } from '../diagnostics/tracker';
import { TrainingEventStream } from './event-stream';
import { hydrateTrainingResultWithOrigin, restoreTabularPreprocessor } from './hydrate';
import { ORCHESTRATOR_PROTOCOL_VERSION as PROTOCOL_VERSION } from './orchestrator-protocol';
import type { DatasetDiagnostics, DatasetDiagnosticsRequest } from './dataset-diagnostics-types';
import type {
	BaseTrainingAlgorithm,
	CompletedTrainingState,
	FittedModelFor,
	HyperparameterTuningTrainingRequest,
	IncompleteTrainingState,
	TrainingAlgorithm,
	TrainingClient,
	TrainingBatch,
	TrainingData,
	TrainingEvent,
	TrainingMetrics,
	TrainingRequest,
	TrainingRequestFor,
	TrainingResult,
	TrainingRun,
	TrainingRunResultFor,
	TrainingRunOptions,
	TuningTrainingRun
} from './types';
import type {
	OrchestratorRequestMessage,
	OrchestratorResponseMessage,
	OrchestratorWorkerMode,
	TrainingRequestMetadata
} from './orchestrator-protocol';
import type { InputPartition } from './orchestrator-protocol';
import type { LockManagerLike } from './training-orchestrator-runtime';

interface Deferred<T> {
	readonly promise: Promise<T>;
	readonly resolve: (value: T) => void;
	readonly reject: (reason: unknown) => void;
}

interface ClientMessageEndpoint extends DiagnosticsOrchestratorEndpoint {
	postMessage(message: OrchestratorRequestMessage, transfer?: Transferable[]): void;
	addEventListener(
		type: 'message',
		listener: (event: MessageEvent<OrchestratorResponseMessage>) => void
	): void;
	addEventListener(type: 'messageerror', listener: () => void): void;
	close?(): void;
}

interface WorkerErrorSource {
	addEventListener(type: 'error', listener: (event: { readonly message?: string }) => void): void;
}

interface SharedWorkerLike extends WorkerErrorSource {
	readonly port: ClientMessageEndpoint;
}

interface DedicatedWorkerLike {
	postMessage(message: OrchestratorRequestMessage, transfer?: Transferable[]): void;
	addEventListener(
		type: 'message',
		listener: (event: MessageEvent<OrchestratorResponseMessage>) => void
	): void;
	addEventListener(type: 'messageerror', listener: () => void): void;
	removeEventListener(
		type: 'message',
		listener: (event: MessageEvent<OrchestratorResponseMessage>) => void
	): void;
	addEventListener(type: 'error', listener: (event: { readonly message?: string }) => void): void;
	start?(): void;
	close?(): void;
	terminate(): void;
}

interface SharedWorkerConstructorLike {
	new (
		scriptURL: URL,
		options: { readonly type: 'module'; readonly name: string }
	): SharedWorkerLike;
}

interface DedicatedWorkerConstructorLike {
	new (
		scriptURL: URL,
		options: { readonly type: 'module'; readonly name: string }
	): DedicatedWorkerLike;
}

interface ClientRun {
	readonly kind: 'train' | 'dataset-diagnostics';
	readonly id: number;
	readonly request: TrainingRequest | DatasetDiagnosticsRequest;
	readonly cacheKey?: string;
	readonly stream: TrainingEventStream;
	readonly deferred: Deferred<unknown>;
	/** Settles together with `deferred`, after hydration, with orchestrator-side timing. */
	readonly trainingMetrics: Deferred<TrainingMetrics>;
	readonly inputReady: Deferred<void>;
	readonly signal?: AbortSignal;
	abortHandler?: () => void;
	nextSequence: number;
	readonly acknowledgements: Map<number, Deferred<void>>;
	readonly providerDestinations: Map<
		InputPartition,
		Deferred<{ features: Float64Array; targets?: Float64Array }>
	>;
	readonly providerAcknowledgements: Map<InputPartition, Deferred<void>>;
	readonly providerSeen: Set<InputPartition>;
	readonly providerAckSeen: Set<InputPartition>;
	activePartition?: InputPartition;
	settled: boolean;
	period?: BusyPeriod;
	startPosted?: boolean;
	terminalReceived?: boolean;
	awaitTerminal?: boolean;
}

interface BusyPeriod {
	readonly name: string;
	readonly runs: Set<number>;
	readonly awaitingTerminal: Set<number>;
	readonly granted: Deferred<void>;
	readonly holder: Deferred<void>;
	readonly abort: AbortController;
	ended: boolean;
}

interface PendingCacheRequest {
	readonly resolve: (
		message: Extract<OrchestratorResponseMessage, { type: 'cache-state' | 'cache-cleared' }>
	) => void;
	readonly reject: (error: unknown) => void;
}

/** Dispose native resources in a hydrated result no longer owned by a caller. @internal */
export function disposeHydratedResult(value: unknown): void {
	if (typeof value !== 'object' || value === null) return;
	if ('dispose' in value && typeof value.dispose === 'function') {
		value.dispose();
		return;
	}
	if ('estimator' in value) disposeHydratedResult(value.estimator);
	if ('bestModel' in value) disposeHydratedResult(value.bestModel);
}

/**
 * Create a browser-only training client backed by the shared orchestrator or its dedicated fallback.
 *
 * @returns A client that connects to the selected orchestrator and exposes run event streams.
 * @throws {Error} This function does not throw; unsupported browser APIs and run failures reject
 *   `TrainingRun.result`.
 * @example
 * ```ts
 * const client = createTrainingClient();
 * const run = client.train(request);
 * const { model } = await run.result;
 * ```
 */
export function createTrainingClient(): TrainingClient {
	return createTrainingClientWithEnvironment({ locks: globalLockManager });
}

/** Construct a client with an injected lock-manager source. @internal */
export function createTrainingClientWithEnvironment(environment: {
	readonly locks: () => LockManagerLike | undefined;
}): TrainingClient {
	return new BrowserTrainingClient(environment);
}

function globalLockManager(): LockManagerLike | undefined {
	return globalThis.navigator?.locks as unknown as LockManagerLike | undefined;
}

/** Submit a diagnostics run through the existing client lifecycle. @internal */
export function runDatasetDiagnostics(
	request: DatasetDiagnosticsRequest,
	options: { readonly signal?: AbortSignal }
): Promise<DatasetDiagnostics> {
	return BrowserTrainingClient.runDiagnostics(request, options.signal);
}

function diagnosticsRequestMetadata(
	request: DatasetDiagnosticsRequest
): import('./orchestrator-protocol').DatasetDiagnosticsRunMetadata {
	const { data, ...metadata } = request;
	return {
		...metadata,
		data: {
			sampleCount: data.sampleCount,
			featureCount: data.featureCount,
			targetCount: data.targetCount
		}
	};
}

class BrowserTrainingClient implements TrainingClient {
	constructor(
		private readonly environment: { readonly locks: () => LockManagerLike | undefined } = {
			locks: globalLockManager
		}
	) {}
	private readonly runs = new Map<number, ClientRun>();
	private clientId?: string;
	private epoch = 0;
	private period?: BusyPeriod;
	private readonly terminalPeriods = new Map<number, BusyPeriod>();
	private worker?: SharedWorkerLike | DedicatedWorkerLike;
	private endpoint?: ClientMessageEndpoint;
	private workerReady?: Promise<void>;
	private nextRunId = 1;
	private nextCacheRequestId = 1;
	private readonly cacheRequests = new Map<number, PendingCacheRequest>();
	private readonly pageHideHandler = (event: { readonly persisted?: boolean }) => {
		if (event.persisted) {
			addPageHideListener(this.pageHideHandler);
			return;
		}
		this.post({ type: 'disconnect', version: PROTOCOL_VERSION });
		if (this.period) this.endPeriod(this.period);
		this.endpoint?.close?.();
		this.endpoint = undefined;
		this.worker = undefined;
		this.workerReady = undefined;
		for (const request of this.cacheRequests.values())
			request.reject(
				new TrainingError(
					'worker-crashed',
					'The page closed before the cache request completed.'
				)
			);
		this.cacheRequests.clear();
	};

	/** Queue one request with the orchestrator and stream its batches without copying them. */
	train<TTarget extends BaseTrainingAlgorithm>(
		request: HyperparameterTuningTrainingRequest<TTarget>,
		options?: TrainingRunOptions
	): TuningTrainingRun<TTarget>;
	train<A extends TrainingAlgorithm>(
		request: TrainingRequestFor<A>,
		options?: TrainingRunOptions
	): TrainingRun<A>;
	train<A extends TrainingAlgorithm>(
		request: TrainingRequestFor<A>,
		options: TrainingRunOptions = {}
	): TrainingRun<A> {
		const stream = new TrainingEventStream();
		const deferred = createDeferred<unknown>();
		const trainingMetrics = createDeferred<TrainingMetrics>();
		// Mirrors `result` rejections; most callers never read metrics, so pre-handle them.
		trainingMetrics.promise.catch(() => undefined);
		const run: ClientRun = {
			kind: 'train',
			id: this.nextRunId++,
			request,
			cacheKey: options.cacheKey,
			stream,
			deferred,
			trainingMetrics,
			inputReady: createDeferred<void>(),
			signal: options.signal,
			nextSequence: 0,
			acknowledgements: new Map(),
			providerDestinations: new Map([
				['training', createDeferred()],
				['validation', createDeferred()]
			]),
			providerAcknowledgements: new Map([
				['training', createDeferred()],
				['validation', createDeferred()]
			]),
			providerSeen: new Set(),
			providerAckSeen: new Set(),
			settled: false
		};
		for (const pending of [
			...run.providerDestinations.values(),
			...run.providerAcknowledgements.values()
		])
			pending.promise.catch(() => undefined);
		stream.push({ type: 'phase', phase: 'queued' });
		this.runs.set(run.id, run);
		run.abortHandler = () => this.cancel(run);
		options.signal?.addEventListener('abort', run.abortHandler, { once: true });
		if (options.signal?.aborted) this.cancel(run);
		else void this.startRun(run, request);
		return {
			// The orchestrator routes events by run ID, which belongs to this request's algorithm.
			events: stream as AsyncIterable<TrainingEvent<A>>,
			// Hydration matches the request algorithm, including the tuning target overload.
			result: deferred.promise as Promise<TrainingRunResultFor<A>>,
			trainingMetrics: trainingMetrics.promise
		};
	}

	static runDiagnostics(
		request: DatasetDiagnosticsRequest,
		signal?: AbortSignal
	): Promise<DatasetDiagnostics> {
		return new BrowserTrainingClient().diagnose(request, signal);
	}

	private diagnose(
		request: DatasetDiagnosticsRequest,
		signal?: AbortSignal
	): Promise<DatasetDiagnostics> {
		const deferred = createDeferred<unknown>();
		const trainingMetrics = createDeferred<TrainingMetrics>();
		trainingMetrics.promise.catch(() => undefined);
		const run: ClientRun = {
			kind: 'dataset-diagnostics',
			id: this.nextRunId++,
			request,
			stream: new TrainingEventStream(),
			deferred,
			trainingMetrics,
			inputReady: createDeferred<void>(),
			signal,
			nextSequence: 0,
			acknowledgements: new Map(),
			providerDestinations: new Map(),
			providerAcknowledgements: new Map(),
			providerSeen: new Set(),
			providerAckSeen: new Set(),
			settled: false
		};
		this.runs.set(run.id, run);
		run.abortHandler = () => this.cancel(run);
		signal?.addEventListener('abort', run.abortHandler, { once: true });
		if (signal?.aborted) this.cancel(run);
		else void this.startRun(run, request);
		return deferred.promise as Promise<DatasetDiagnostics>;
	}

	private joinPeriod(run: ClientRun): BusyPeriod {
		const locks = this.environment.locks();
		if (typeof locks?.request !== 'function')
			throw new TrainingError(
				'environment-not-supported',
				'The Web Locks API is required for web-ml training but is unavailable. Use a secure context (HTTPS or localhost) and a browser that supports Web Locks.'
			);
		let period = this.period;
		if (!period || period.ended) {
			if (!this.clientId) {
				if (typeof globalThis.crypto?.randomUUID !== 'function')
					throw new TrainingError(
						'environment-not-supported',
						'The Web Crypto randomUUID API is required for web-ml training.'
					);
				this.clientId = globalThis.crypto.randomUUID();
			}
			period = {
				name: `web-ml:client:${this.clientId}:${++this.epoch}`,
				runs: new Set(),
				awaitingTerminal: new Set(),
				granted: createDeferred<void>(),
				holder: createDeferred<void>(),
				abort: new AbortController(),
				ended: false
			};
			this.period = period;
			const current = period;
			try {
				void locks
					.request(
						current.name,
						{ mode: 'exclusive', signal: current.abort.signal },
						async () => {
							current.granted.resolve();
							await current.holder.promise;
						}
					)
					.catch((error: unknown) => {
						if (!current.ended)
							current.granted.reject(
								new TrainingError(
									'environment-not-supported',
									`Web Locks API could not grant the client lock: ${errorMessage(error)}`
								)
							);
					});
			} catch (error) {
				current.granted.reject(
					new TrainingError(
						'environment-not-supported',
						`Web Locks API could not grant the client lock: ${errorMessage(error)}`
					)
				);
			}
		}
		period.runs.add(run.id);
		run.period = period;
		return period;
	}

	private endPeriod(period: BusyPeriod): void {
		if (period.ended) return;
		period.ended = true;
		period.holder.resolve();
		period.abort.abort();
		period.granted.resolve();
		for (const id of period.awaitingTerminal) this.terminalPeriods.delete(id);
		period.awaitingTerminal.clear();
		if (this.period === period) this.period = undefined;
	}

	private endPeriodIfIdle(period: BusyPeriod): void {
		if (period.runs.size === 0 && period.awaitingTerminal.size === 0) this.endPeriod(period);
	}

	private async startRun(
		run: ClientRun,
		request: TrainingRequest | DatasetDiagnosticsRequest
	): Promise<void> {
		try {
			if (run.cacheKey !== undefined && run.cacheKey.trim().length === 0)
				throw new TrainingError('invalid-request', 'cacheKey must be a non-empty string.');
			await this.ensureWorker();
			if (run.settled || run.signal?.aborted) return;
			const endpoint = this.endpoint;
			const period = this.joinPeriod(run);
			await period.granted.promise;
			if (run.settled) return;
			if (run.signal?.aborted) {
				this.cancel(run);
				return;
			}
			if (period.ended || this.endpoint !== endpoint) return;
			const message: OrchestratorRequestMessage =
				run.kind === 'dataset-diagnostics'
					? {
							type: 'run-start',
							version: PROTOCOL_VERSION,
							runId: run.id,
							clientLock: period.name,
							mode: 'dataset-diagnostics',
							request: diagnosticsRequestMetadata(
								request as DatasetDiagnosticsRequest
							)
						}
					: {
							type: 'run-start',
							version: PROTOCOL_VERSION,
							runId: run.id,
							clientLock: period.name,
							request: requestMetadata(request as TrainingRequest),
							...(run.cacheKey ? { cacheKey: run.cacheKey } : {})
						};
			if (run.settled) return;
			if (run.signal?.aborted) {
				this.cancel(run);
				return;
			}
			if (period.ended || this.endpoint !== endpoint) return;
			run.startPosted = true;
			this.post(message);
			await run.inputReady.promise;
			if (run.settled || run.signal?.aborted) return;
			if (run.kind === 'train' && 'validation' in request && request.validation) {
				await this.streamPartition(run, 'training', request.data);
				await this.streamPartition(run, 'validation', request.validation.data);
			} else await this.streamBatches(run, request.data);
		} catch (error) {
			if (run.settled) return;
			if (run.signal?.aborted) this.finishCancelled(run);
			else
				this.finishFailed(
					run,
					error instanceof TrainingError
						? error
						: new TrainingError('worker-startup-failed', errorMessage(error))
				);
		}
	}

	/**
	 * Look up a cached completion or interrupted marker through the orchestrator.
	 *
	 * @param cacheKey - Stable application-provided identity for the training request.
	 * @returns False when no state exists, or a state object with actions and cached output.
	 * @throws {TrainingError} If the worker, IndexedDB, or cached-result hydration fails.
	 * @example
	 * ```ts
	 * const state = await client.checkTrainingState('iris-logistic-v1');
	 * if (state && state.status === 'incomplete') state.clear();
	 * ```
	 */
	async checkTrainingState(
		cacheKey: string
	): Promise<false | IncompleteTrainingState | CompletedTrainingState> {
		const message = await this.requestCacheOperation('cache-check', cacheKey);
		if (message.type !== 'cache-state')
			throw new TrainingError(
				'worker-protocol-error',
				'Expected cached training state response.'
			);
		if (message.state === false) return false;
		if (message.state.status === 'incomplete') {
			return {
				status: 'incomplete',
				resume: (request, options = {}) => this.train(request, { ...options, cacheKey }),
				clear: () => this.clearTrainingState(cacheKey)
			};
		}
		try {
			const request = requestForHydration(message.state.request);
			const model = await hydrateTrainingResultWithOrigin(
				request,
				message.state.result,
				'untrusted-state'
			);
			let preprocessor: ReturnType<typeof restoreTabularPreprocessor>;
			try {
				preprocessor = restoreTabularPreprocessor(message.state.result);
			} catch (error) {
				disposeHydratedResult(model);
				throw error;
			}
			return {
				status: 'completed',
				result: message.state.result,
				model: model as FittedModelFor<TrainingAlgorithm>,
				...(preprocessor
					? {
							preprocessor,
							featureNamesOut: preprocessor.featureNamesOut,
							outputColumns: preprocessor.outputColumns
						}
					: {}),
				...(message.state.validationMetrics
					? { metrics: message.state.validationMetrics }
					: {}),
				clear: () => this.clearTrainingState(cacheKey)
			};
		} catch (error) {
			throw new TrainingError('numerical-failure', errorMessage(error));
		}
	}

	/** Clear one cache key through the orchestrator.
	 * @param cacheKey - Application-provided cache identity.
	 * @returns A promise resolved after the entry has been deleted.
	 * @throws {TrainingError} If the worker or IndexedDB cannot clear the entry.
	 * @example
	 * ```ts
	 * await this.clearTrainingState('iris-logistic-v1');
	 * ```
	 * @internal
	 */
	private async clearTrainingState(cacheKey: string): Promise<void> {
		const message = await this.requestCacheOperation('cache-clear', cacheKey);
		if (message.type !== 'cache-cleared')
			throw new TrainingError(
				'worker-protocol-error',
				'Expected cached training state deletion response.'
			);
	}

	/** Send one cache operation and wait for its matching orchestrator response.
	 * @param type - Cache operation to request.
	 * @param cacheKey - Application-provided cache identity.
	 * @returns The matching cache response.
	 * @throws {TrainingError} If the worker or IndexedDB cannot complete the operation.
	 * @example
	 * ```ts
	 * const response = await this.requestCacheOperation('cache-check', 'iris-v1');
	 * ```
	 * @internal
	 */
	private async requestCacheOperation(
		type: 'cache-check' | 'cache-clear',
		cacheKey: string
	): Promise<Extract<OrchestratorResponseMessage, { type: 'cache-state' | 'cache-cleared' }>> {
		await this.ensureWorker();
		const requestId = this.nextCacheRequestId++;
		const deferred =
			createDeferred<
				Extract<OrchestratorResponseMessage, { type: 'cache-state' | 'cache-cleared' }>
			>();
		this.cacheRequests.set(requestId, {
			resolve: deferred.resolve,
			reject: deferred.reject
		});
		this.post({ type, version: PROTOCOL_VERSION, requestId, cacheKey });
		try {
			return await deferred.promise;
		} finally {
			this.cacheRequests.delete(requestId);
		}
	}

	private async streamPartition(
		run: ClientRun,
		partition: InputPartition,
		data: import('./types').TrainingData | import('./types').DatasetProvider
	): Promise<void> {
		try {
			run.activePartition = partition;
			if ('load' in data) {
				const loan = await run.providerDestinations.get(partition)!.promise;
				if (
					loan.features.length !== data.sampleCount * data.featureCount ||
					(data.targetCount > 0
						? loan.targets?.length !== data.sampleCount * data.targetCount
						: loan.targets !== undefined)
				)
					throw new TrainingError(
						'worker-protocol-error',
						'Invalid provider destination.'
					);
				await data.load(loan.features, loan.targets, run.signal);
				if (run.settled || run.signal?.aborted) return;
				this.post(
					{
						type: 'run-provider-filled',
						version: PROTOCOL_VERSION,
						runId: run.id,
						partition,
						features: loan.features,
						...(loan.targets ? { targets: loan.targets } : {})
					},
					[
						loan.features.buffer as ArrayBuffer,
						...(loan.targets ? [loan.targets.buffer as ArrayBuffer] : [])
					]
				);
				await run.providerAcknowledgements.get(partition)!.promise;
			} else {
				let rows = 0;
				for await (const batch of data.batches) {
					if (run.settled || run.signal?.aborted) return;
					validateTransferableBatch(batch);
					if (
						!Number.isSafeInteger(batch.rowCount) ||
						batch.rowCount < 1 ||
						batch.features.length !== batch.rowCount * data.featureCount ||
						(data.targetCount
							? batch.targets?.length !== batch.rowCount * data.targetCount
							: !!batch.targets?.length) ||
						rows + batch.rowCount > data.sampleCount
					)
						throw new TrainingError(
							'invalid-request',
							'Invalid partition batch dimensions.'
						);
					rows += batch.rowCount;
					const sequence = run.nextSequence++,
						acknowledgement = createDeferred<void>();
					run.acknowledgements.set(sequence, acknowledgement);
					this.post(
						{
							type: 'run-batch',
							version: PROTOCOL_VERSION,
							runId: run.id,
							partition,
							sequence,
							batch
						},
						transferableBuffers(batch)
					);
					await acknowledgement.promise;
				}
				if (rows !== data.sampleCount)
					throw new TrainingError(
						'invalid-request',
						'Partition row count does not match its declaration.'
					);
			}
			if (!run.settled && !run.signal?.aborted)
				this.post({
					type: 'run-partition-end',
					version: PROTOCOL_VERSION,
					runId: run.id,
					partition
				});
		} catch (error) {
			if (!run.settled && !run.signal?.aborted)
				this.post({
					type: 'run-input-error',
					version: PROTOCOL_VERSION,
					runId: run.id,
					message: errorMessage(error)
				});
			if (error instanceof TrainingError || run.signal?.aborted) throw error;
			throw new TrainingError('invalid-request', errorMessage(error));
		}
	}

	private async streamBatches(
		run: ClientRun,
		data: import('./types').TrainingData | import('./types').DatasetProvider
	): Promise<void> {
		let sequence = 0;
		try {
			if ('load' in data) {
				const features = new Float64Array(data.sampleCount * data.featureCount);
				const targets =
					data.targetCount > 0
						? new Float64Array(data.sampleCount * data.targetCount)
						: new Float64Array(0);
				if (run.request.preprocessing || run.kind === 'dataset-diagnostics') {
					// Missing raw values are NaN, so mark unwritten cells with +Infinity instead.
					features.fill(Number.POSITIVE_INFINITY);
					targets.fill(Number.NaN);
				}
				await data.load(features, targets.length > 0 ? targets : undefined, run.signal);

				const BATCH_ROWS = 256;
				for (let start = 0; start < data.sampleCount; start += BATCH_ROWS) {
					if (run.settled || run.signal?.aborted) return;
					const rowCount = Math.min(BATCH_ROWS, data.sampleCount - start);
					const batchFeatures = features.subarray(
						start * data.featureCount,
						(start + rowCount) * data.featureCount
					);
					const batchTargets =
						data.targetCount > 0
							? targets.subarray(
									start * data.targetCount,
									(start + rowCount) * data.targetCount
								)
							: undefined;

					const batch = {
						rowCount,
						features: batchFeatures,
						targets: batchTargets
					};

					const acknowledgement = createDeferred<void>();
					run.acknowledgements.set(sequence, acknowledgement);
					this.post(
						{
							type: 'run-batch',
							version: PROTOCOL_VERSION,
							runId: run.id,
							sequence,
							batch
						},
						[]
					);
					await acknowledgement.promise;
					sequence += 1;
					run.nextSequence = sequence;
				}
			} else {
				for await (const batch of data.batches) {
					if (run.settled || run.signal?.aborted) return;
					validateTransferableBatch(batch);
					const acknowledgement = createDeferred<void>();
					run.acknowledgements.set(sequence, acknowledgement);
					this.post(
						{
							type: 'run-batch',
							version: PROTOCOL_VERSION,
							runId: run.id,
							sequence,
							batch
						},
						transferableBuffers(batch)
					);
					await acknowledgement.promise;
					sequence += 1;
					run.nextSequence = sequence;
				}
			}
			if (!run.settled && !run.signal?.aborted)
				this.post({ type: 'run-input-complete', version: PROTOCOL_VERSION, runId: run.id });
		} catch (error) {
			if (!run.settled) {
				this.post({
					type: 'run-input-error',
					version: PROTOCOL_VERSION,
					runId: run.id,
					message: errorMessage(error)
				});
			}
			throw error;
		}
	}

	private ensureWorker(): Promise<void> {
		if (this.workerReady) return this.workerReady;
		if (typeof this.environment.locks()?.request !== 'function')
			return Promise.reject(
				new TrainingError(
					'environment-not-supported',
					'The Web Locks API is required for web-ml training but is unavailable. Use a secure context (HTTPS or localhost) and a browser that supports Web Locks.'
				)
			);
		if (globalThis.crossOriginIsolated !== true)
			return Promise.reject(
				new TrainingError(
					'environment-not-supported',
					'Cross-Origin-Opener-Policy and Cross-Origin-Embedder-Policy headers are required for web-ml to function.'
				)
			);
		const SharedWorkerApi = (
			globalThis as typeof globalThis & {
				readonly SharedWorker?: SharedWorkerConstructorLike;
			}
		).SharedWorker;
		this.workerReady =
			typeof SharedWorkerApi === 'function'
				? this.connectSharedWorker(SharedWorkerApi)
				: this.connectDedicatedWorker();
		return this.workerReady;
	}

	/**
	 * Connect to the origin's SharedWorker and select fallback only when its probe requires it.
	 *
	 * @param SharedWorkerApi - Available SharedWorker constructor.
	 * @returns A promise that settles when the selected orchestrator is ready.
	 * @throws {TrainingError} If the SharedWorker cannot start or does not become ready.
	 * @example
	 * ```ts
	 * await this.connectSharedWorker(SharedWorker);
	 * ```
	 */
	private connectSharedWorker(SharedWorkerApi: SharedWorkerConstructorLike): Promise<void> {
		const file = import.meta.url.endsWith('.ts')
			? './training-orchestrator.ts'
			: './training-orchestrator.js';
		let worker: SharedWorkerLike;
		try {
			worker = new SharedWorkerApi(new URL(file, import.meta.url), {
				type: 'module',
				name: 'web-ml-training-orchestrator'
			});
		} catch (error) {
			return Promise.reject(
				new TrainingError(
					'worker-startup-failed',
					`Could not start the SharedWorker orchestrator: ${errorMessage(error)}`
				)
			);
		}
		this.worker = worker;
		this.endpoint = worker.port;
		addPageHideListener(this.pageHideHandler);
		return this.waitForReady(worker, worker.port, 'SharedWorker').then((workerMode) => {
			if (workerMode !== 'fallback-required') {
				import('../diagnostics/tracker').then((m) =>
					m.diagnosticsTracker.setLocalOrchestrator(worker.port, true)
				);
				return;
			}
			worker.port.postMessage({ type: 'disconnect', version: PROTOCOL_VERSION });
			worker.port.close?.();
			this.worker = undefined;
			this.endpoint = undefined;
			return this.connectDedicatedWorker();
		});
	}

	/**
	 * Start the page-scoped orchestrator used when SharedWorker nesting is unavailable.
	 *
	 * @returns A promise that settles when the dedicated orchestrator is ready.
	 * @throws {TrainingError} If Web Workers are unavailable or startup fails.
	 * @example
	 * ```ts
	 * await this.connectDedicatedWorker();
	 * ```
	 */
	private connectDedicatedWorker(): Promise<void> {
		const WorkerApi = (
			globalThis as typeof globalThis & { readonly Worker?: DedicatedWorkerConstructorLike }
		).Worker;
		if (typeof WorkerApi !== 'function')
			return Promise.reject(
				new TrainingError(
					'environment-not-supported',
					'Training requires Web Workers and the Web Locks API. This browser provides neither a usable SharedWorker compute path nor dedicated workers.'
				)
			);
		const file = import.meta.url.endsWith('.ts')
			? './training-orchestrator-dedicated.ts'
			: './training-orchestrator-dedicated.js';
		let worker: DedicatedWorkerLike;
		try {
			worker = new WorkerApi(new URL(file, import.meta.url), {
				type: 'module',
				name: 'web-ml-training-orchestrator'
			});
		} catch (error) {
			return Promise.reject(
				new TrainingError(
					'worker-startup-failed',
					`Could not start the dedicated training orchestrator: ${errorMessage(error)}`
				)
			);
		}
		this.worker = worker;
		this.endpoint = worker;
		addPageHideListener(this.pageHideHandler);
		return this.waitForReady(worker, worker, 'dedicated Worker').then((workerMode) => {
			if (workerMode !== 'dedicated')
				throw new Error(
					'The dedicated training orchestrator returned an invalid ready mode.'
				);
			import('../diagnostics/tracker').then((m) =>
				m.diagnosticsTracker.setLocalOrchestrator(worker, false)
			);
		});
	}

	/**
	 * Wait for an orchestrator handshake and route later responses to active runs.
	 *
	 * @param worker - Worker object used to listen for errors.
	 * @param endpoint - Message endpoint used for the ready handshake and run protocol.
	 * @param workerLabel - Human-readable endpoint type used in startup errors.
	 * @returns The selected worker mode reported by the endpoint.
	 * @throws {TrainingError} If the endpoint reports an unsupported environment.
	 * @example
	 * ```ts
	 * const mode = await this.waitForReady(worker, worker.port, 'SharedWorker');
	 * ```
	 */
	private waitForReady(
		worker: WorkerErrorSource,
		endpoint: ClientMessageEndpoint,
		workerLabel: string
	): Promise<OrchestratorWorkerMode> {
		return new Promise((resolve, reject) => {
			const timer = setTimeout(() => {
				const error = new Error(`The ${workerLabel} orchestrator did not become ready.`);
				reject(error);
				this.failAll(error);
			}, 10000);
			endpoint.addEventListener('message', (event) => {
				const message = event.data;
				if (message?.type === 'ready') {
					clearTimeout(timer);
					const version: unknown = message.version;
					if (version !== PROTOCOL_VERSION)
						reject(
							new TrainingError(
								'worker-protocol-error',
								`The ${workerLabel} orchestrator speaks protocol version ${String(version)}, but this training client requires version ${PROTOCOL_VERSION}. Deploy matching web-ml client and orchestrator files.`
							)
						);
					else if (message.error)
						reject(new TrainingError(message.error.code, message.error.message));
					else resolve(message.workerMode ?? 'shared');
					return;
				}
				this.receive(message);
			});
			endpoint.addEventListener('messageerror', () => {
				clearTimeout(timer);
				const error = new Error(`The ${workerLabel} returned an unreadable message.`);
				reject(error);
				this.failAll(error);
			});
			worker.addEventListener('error', (event) => {
				clearTimeout(timer);
				const error = new Error(
					event.message || `The ${workerLabel} orchestrator crashed.`
				);
				reject(error);
				this.failAll(error);
			});
			endpoint.start?.();
		});
	}

	private receive(message: OrchestratorResponseMessage): void {
		if (!message || message.version !== PROTOCOL_VERSION || message.type === 'ready') return;
		if (message.type === 'cache-state' || message.type === 'cache-cleared') {
			this.cacheRequests.get(message.requestId)?.resolve(message);
			return;
		}
		if (message.type === 'cache-error') {
			this.cacheRequests
				.get(message.requestId)
				?.reject(new TrainingError(message.code, message.message));
			return;
		}
		if (message.type === 'status-response') {
			return; // Handled elsewhere by ephemeral diagnostics clients
		}
		const run = this.runs.get(message.runId);
		if (!run) {
			const terminal =
				message.type === 'failure' ||
				message.type === 'result' ||
				message.type === 'diagnostics-result' ||
				(message.type === 'event' &&
					(message.event.type === 'cancelled' || message.event.type === 'failed'));
			const period = this.terminalPeriods.get(message.runId);
			if (terminal && period) {
				this.terminalPeriods.delete(message.runId);
				period.awaitingTerminal.delete(message.runId);
				this.endPeriodIfIdle(period);
			}
			return;
		}
		switch (message.type) {
			case 'run-input-ready':
				run.inputReady.resolve();
				break;
			case 'batch-ack':
				if (
					message.partition !== run.activePartition ||
					!run.acknowledgements.has(message.sequence)
				) {
					this.finishFailed(
						run,
						new TrainingError(
							'worker-protocol-error',
							'Unexpected batch acknowledgement.'
						)
					);
					break;
				}
				run.acknowledgements.get(message.sequence)?.resolve();
				run.acknowledgements.delete(message.sequence);
				break;
			case 'provider-destination':
				if (
					message.partition !== run.activePartition ||
					run.providerSeen.has(message.partition) ||
					!isOwnedBuffer(message.features) ||
					(message.targets && !isOwnedBuffer(message.targets))
				) {
					this.finishFailed(
						run,
						new TrainingError(
							'worker-protocol-error',
							'Unexpected provider destination.'
						)
					);
					break;
				}
				run.providerSeen.add(message.partition);
				run.providerDestinations
					.get(message.partition)
					?.resolve({ features: message.features, targets: message.targets });
				break;
			case 'provider-ack':
				if (
					message.partition !== run.activePartition ||
					!run.providerSeen.has(message.partition) ||
					run.providerAckSeen.has(message.partition)
				) {
					this.finishFailed(
						run,
						new TrainingError(
							'worker-protocol-error',
							'Unexpected provider acknowledgement.'
						)
					);
					break;
				}
				run.providerAckSeen.add(message.partition);
				run.providerAcknowledgements.get(message.partition)?.resolve();
				break;
			case 'event':
				if (message.event.type === 'completed') return;
				if (message.event.type === 'cancelled') this.finishCancelled(run);
				else if (message.event.type === 'failed')
					this.finishFailed(
						run,
						new TrainingError(message.event.error.code, message.event.error.message)
					);
				else if (run.kind === 'train') run.stream.push(message.event);
				break;
			case 'result':
				run.terminalReceived = true;
				if (run.kind !== 'train') {
					this.finishFailed(
						run,
						new TrainingError(
							'numerical-failure',
							'Unexpected training result for diagnostics run.'
						)
					);
					break;
				}
				void this.hydrateAndFinish(
					run,
					message.result,
					message.trainingMetrics,
					message.validationMetrics
				);
				break;
			case 'diagnostics-result':
				if (run.kind !== 'dataset-diagnostics') {
					this.finishFailed(
						run,
						new TrainingError(
							'numerical-failure',
							'Unexpected diagnostics result for training run.'
						)
					);
					break;
				}
				if (!run.settled) {
					run.settled = true;
					this.detachAbort(run);
					run.deferred.resolve(message.result);
					this.cleanup(run);
				}
				break;
			case 'failure':
				this.finishFailed(run, new TrainingError(message.code, message.message));
				break;
		}
	}

	/**
	 * Hydrate a portable result, then settle the run's model and metrics promises together.
	 *
	 * @param run - Client run awaiting its result.
	 * @param result - Portable model state from the orchestrator.
	 * @param trainingMetrics - Orchestrator-side measurements from the result envelope.
	 * @returns A promise that settles once the run has been resolved or failed.
	 * @throws This method does not throw; hydration failures fail the run.
	 * @example
	 * ```ts
	 * await this.hydrateAndFinish(run, message.result, message.trainingMetrics);
	 * ```
	 */
	private async hydrateAndFinish(
		run: ClientRun,
		result: TrainingResult,
		trainingMetrics: TrainingMetrics,
		validationMetrics?:
			| import('../metrics/types').ClassificationMetrics
			| import('../metrics/types').RegressionMetrics
	): Promise<void> {
		if (run.settled) return;
		try {
			const request = run.request as TrainingRequest;
			const model = await hydrateTrainingResultWithOrigin(request, result, 'worker-result');
			let preprocessor: ReturnType<typeof restoreTabularPreprocessor>;
			try {
				preprocessor = restoreTabularPreprocessor(result);
			} catch (error) {
				disposeHydratedResult(model);
				throw error;
			}
			if (run.settled) {
				disposeHydratedResult(model);
				return;
			}
			run.settled = true;
			this.detachAbort(run);
			run.deferred.resolve(
				request.algorithm === 'hyperparameter-tuning'
					? model
					: {
							model,
							...(validationMetrics ? { metrics: validationMetrics } : {}),
							...(preprocessor
								? {
										preprocessor,
										featureNamesOut: preprocessor.featureNamesOut,
										outputColumns: preprocessor.outputColumns
									}
								: {})
						}
			);
			run.trainingMetrics.resolve(trainingMetrics);
			run.stream.push({ type: 'completed' });
			this.cleanup(run);
		} catch (error) {
			this.finishFailed(run, new TrainingError('numerical-failure', errorMessage(error)));
		}
	}

	private cancel(run: ClientRun): void {
		if (run.settled) return;
		this.post({ type: 'cancel', version: PROTOCOL_VERSION, runId: run.id });
		run.awaitTerminal = run.startPosted === true && !run.terminalReceived;
		for (const pending of run.acknowledgements.values()) pending.reject(createAbortError());
		this.finishCancelled(run);
	}

	private finishCancelled(run: ClientRun): void {
		if (run.settled) return;
		run.settled = true;
		this.detachAbort(run);
		run.stream.push({ type: 'cancelled' });
		const error = createAbortError();
		run.deferred.reject(error);
		run.trainingMetrics.reject(error);
		this.cleanup(run);
	}

	private finishFailed(run: ClientRun, error: TrainingError): void {
		if (run.settled) return;
		run.settled = true;
		this.detachAbort(run);
		run.stream.push({ type: 'failed', error: error.toFailure() });
		run.deferred.reject(error);
		run.trainingMetrics.reject(error);
		this.cleanup(run);
	}

	private closeStream(run: ClientRun): void {
		run.stream.close();
	}

	private cleanup(run: ClientRun): void {
		run.inputReady.resolve();
		if (run.activePartition) {
			run.providerDestinations.get(run.activePartition)?.reject(createAbortError());
			run.providerAcknowledgements.get(run.activePartition)?.reject(createAbortError());
		}
		run.stream.close();
		this.runs.delete(run.id);
		if (run.period) {
			run.period.runs.delete(run.id);
			if (run.awaitTerminal && !run.period.ended) {
				run.period.awaitingTerminal.add(run.id);
				this.terminalPeriods.set(run.id, run.period);
			}
			this.endPeriodIfIdle(run.period);
		}
		for (const pending of run.acknowledgements.values()) pending.reject(createAbortError());
		run.acknowledgements.clear();
	}

	private detachAbort(run: ClientRun): void {
		if (run.abortHandler) run.signal?.removeEventListener('abort', run.abortHandler);
		run.abortHandler = undefined;
	}

	private failAll(error: Error): void {
		if (this.period) this.endPeriod(this.period);
		this.endpoint?.close?.();
		this.endpoint = undefined;
		this.worker = undefined;
		this.workerReady = undefined;
		for (const run of this.runs.values())
			this.finishFailed(run, new TrainingError('worker-crashed', error.message));
		for (const request of this.cacheRequests.values())
			request.reject(new TrainingError('worker-crashed', error.message));
		this.cacheRequests.clear();
	}

	private post(message: OrchestratorRequestMessage, transfer: Transferable[] = []): void {
		this.endpoint?.postMessage(message, transfer);
	}
}

function addPageHideListener(handler: (event: { readonly persisted?: boolean }) => void): void {
	const eventTarget = globalThis as typeof globalThis & {
		addEventListener?: (
			type: 'pagehide',
			listener: (event: { readonly persisted?: boolean }) => void,
			options?: { readonly once?: boolean }
		) => void;
	};
	eventTarget.addEventListener?.('pagehide', handler, { once: true });
}

function requestMetadata(request: TrainingRequest): TrainingRequestMetadata {
	assertOriginalClassOptions(request);
	const { data, ...optionsWithValidation } = request;
	const { validation, ...options } = optionsWithValidation as typeof optionsWithValidation & {
		validation?: import('./types').ValidationOptions;
	};
	if (
		validation !== undefined &&
		(request.algorithm === 'k-means' ||
			request.algorithm === 'pca' ||
			request.algorithm === 'hyperparameter-tuning')
	)
		throw new TrainingError(
			'invalid-request',
			'Validation is supported only for supervised training.'
		);
	if (
		request.algorithm === 'pca-pipeline' &&
		('validation' in request.estimator || 'data' in request.estimator)
	)
		throw new TrainingError(
			'invalid-request',
			'Pipeline estimator must not contain data or validation.'
		);
	const embedded =
		request.algorithm === 'pca-pipeline'
			? request.estimator
			: request.algorithm === 'hyperparameter-tuning'
				? request.pipelineEstimator
				: undefined;
	if (embedded && Object.prototype.hasOwnProperty.call(embedded, 'preprocessing'))
		throw new TrainingError(
			'invalid-request',
			'preprocessing belongs to the outer request, not its embedded pipeline estimator.'
		);
	if (
		validation !== undefined &&
		(!validation ||
			typeof validation !== 'object' ||
			!validation.data ||
			typeof validation.data !== 'object')
	)
		throw new TrainingError('invalid-request', 'Validation data is required.');
	return {
		...options,
		data: {
			sampleCount: data.sampleCount,
			featureCount: data.featureCount,
			targetCount: data.targetCount,
			...(validation ? { kind: 'load' in data ? 'provider' : 'batches' } : {})
		},
		...(validation
			? {
					validation: {
						kind: 'load' in validation.data ? 'provider' : 'batches',
						sampleCount: validation.data.sampleCount,
						featureCount: validation.data.featureCount,
						targetCount: validation.data.targetCount,
						...(validation.completeMetrics !== undefined
							? { completeMetrics: validation.completeMetrics }
							: {}),
						...(validation.positiveLabel !== undefined
							? { positiveLabel: validation.positiveLabel }
							: {})
					}
				}
			: {})
	} as TrainingRequestMetadata;
}

/** Rebuild the request shape needed for cached result hydration without restoring any dataset.
 * @param metadata - Persisted request options and dimensions.
 * @returns A training request with an empty, unconsumed batch source.
 * @throws This function does not throw.
 * @example
 * ```ts
 * const request = requestForHydration(cachedRequestMetadata);
 * ```
 * @internal
 */
function requestForHydration(metadata: TrainingRequestMetadata): TrainingRequest {
	const { validation: _validation, ...withoutValidation } = metadata;
	return {
		...withoutValidation,
		data: { ...metadata.data, batches: emptyTrainingBatches() }
	} as TrainingRequest;
}

/** Provide an empty async iterable for hydration, which does not access training batches.
 * @returns An empty asynchronous batch source.
 * @throws This function does not throw.
 * @example
 * ```ts
 * const batches = emptyTrainingBatches();
 * ```
 * @internal
 */
async function* emptyTrainingBatches(): AsyncIterable<TrainingBatch> {
	return;
}

function validateTransferableBatch(batch: TrainingBatch): void {
	if (!(batch.features instanceof Float64Array) || !isOwnedBuffer(batch.features))
		throw new TrainingError(
			'invalid-request',
			'Feature batches must use owned contiguous ArrayBuffers.'
		);
	if (
		batch.targets &&
		(!(batch.targets instanceof Float64Array) || !isOwnedBuffer(batch.targets))
	)
		throw new TrainingError(
			'invalid-request',
			'Target batches must use owned contiguous ArrayBuffers.'
		);
}

function isOwnedBuffer(values: Float64Array): boolean {
	return (
		values.buffer instanceof ArrayBuffer &&
		values.byteOffset === 0 &&
		values.byteLength === values.buffer.byteLength
	);
}

function transferableBuffers(batch: TrainingBatch): Transferable[] {
	return [batch.features.buffer, batch.targets?.buffer].filter(
		(buffer): buffer is ArrayBuffer => buffer instanceof ArrayBuffer
	);
}

function createDeferred<T>(): Deferred<T> {
	let resolve!: (value: T) => void;
	let reject!: (reason: unknown) => void;
	const promise = new Promise<T>((accept, decline) => {
		resolve = accept;
		reject = decline;
	});
	return { promise, resolve, reject };
}

function errorMessage(error: unknown): string {
	return error instanceof Error ? error.message : String(error);
}
