import {
	compactNeighborIndex,
	neighborIndexLayout,
	unpackNeighborIndex
} from '../models/distance-based/neighbor-index';
import {
	buildNaiveBayesScoring,
	mergeGaussianStatistics
} from '../models/bayesian/sufficient-statistics';
import { effectivePriorOption, resolveClassPrior } from '../models/bayesian/class-prior';
import {
	finiteNorm,
	finiteR2,
	finiteParameterChange,
	finiteRegularizedGradient,
	sumFiniteVectors
} from './live-metrics';
import { TrainingError, createAbortError } from './errors';
import {
	MIN_ROWS_PER_WORKER,
	canShareMemory,
	computeTuningMemory,
	effectiveTuningConcurrency,
	resolveTuningEnvironment,
	tallyFoldSizes,
	tuningMemoryExceededMessage,
	workerSlotCount
} from './tuning-memory';
import { MAX_DIAGNOSTIC_CLASSES } from '../metrics/diagnostics';
import {
	computeDiagnosticsKernel,
	type ResolvedDatasetDiagnosticsRequest
} from './dataset-diagnostics-kernel';
import type { DatasetDiagnostics, DatasetDiagnosticsRequest } from './dataset-diagnostics-types';
import {
	assertClassWeight,
	assertObservedPriors,
	assertOriginalClassOptions,
	assertPriors,
	observedClassAxis,
	ownClassWeight,
	priorCandidates,
	resolvePipelineClassAxis
} from './class-label-options';
import { TrainingEventStream } from './event-stream';
import { createStagePoolHolder } from './stage-pool';
import {
	executeTuningSearch,
	sampleSearchSpace,
	validateTuningRequest,
	resolveTuningMultiLabel,
	MULTINOMIAL_MULTI_LABEL_MESSAGE,
	validateMultiLabelAssignments,
	captureTrialReport
} from './Tuner';
import type { TuningEvaluation } from './Tuner';
import { WeightCache, type TuningCheckpoint } from './WeightCache';
import { hydrateTrainingResult } from './hydrate';
import {
	fitTabularPreprocessor,
	assertTabularOptions,
	type FittedTabularPreprocessor,
	type TabularColumn,
	type TabularPreprocessingOptions
} from './tabular-preprocessing';
import {
	adjustedR2FeatureCount,
	alignProbabilityColumns,
	createClassificationExtraction,
	createRegressionExtraction,
	decodeClassificationTargets,
	extractClassificationStep,
	extractRegressionStep
} from './model-evaluation';
import {
	evaluateClassification,
	evaluateClassificationInternal
} from '../metrics/classification-report';
import { evaluateRegression, evaluateRegressionInternal } from '../metrics/regression-report';
import { canonicalScoring, SCORER_DEFINITIONS, selectSingleLabelScore } from '../metrics/scorers';
import type { BinaryThresholdSamples } from '../core/classification-threshold';
import type { ClassificationLabel } from '../metrics';
import {
	add,
	array,
	divide,
	matmul,
	mean as tensorMean,
	multiply,
	reshape,
	sqrt,
	square,
	subtract,
	sum,
	transpose,
	take
} from 'numpy-ts/core';
import type { NDArrayCore } from 'numpy-ts/core';
import type { NumericTensorInput } from '../types';
import type {
	SVMWorkerTask,
	WorkerExecutionTask,
	WorkerResponseMessage,
	WorkerProfile,
	WorkerRuntime,
	WorkerTask
} from './worker-protocol';
import { workerProfileForAlgorithm } from './worker-profiles';
import { backendIdentityForAlgorithm } from './model-backends';
import { nodeImpurity } from '../models/trees/node-impurity';
import { decodeCategoryBitset, routeCategorical } from '../models/trees/categorical-split';
import { validTreeMinimum } from '../models/trees/tree-minimums';
import { resolveTreeMinimums } from '../models/trees/tree-minimums';
import {
	classWeightedCounts,
	resolveTreeClassWeights,
	weightedCountTotal
} from '../models/trees/class-weighted-counts';
import { regressorNodeImpurity } from '../models/trees/regressor-node-impurity';
import { BestFirstFrontier } from '../models/trees/best-first-frontier';
import { pruneToAlpha, type PruningNode } from '../models/trees/cost-complexity-pruning';
import { splitMlpValidationRows } from '../models/neural-networks/validation-split';
import type { SVMModelState } from '../models/support-vector-machines/types';
import { validateSVMOptions } from '../models/support-vector-machines/adapter';
import type {
	BaseTrainingAlgorithm,
	KMeansTrainingRequest,
	MLPClassifierTrainingRequest,
	MLPRegressorTrainingRequest,
	PCATrainingRequest,
	SupportVectorClassifierTrainingRequest,
	SupportVectorRegressorTrainingRequest,
	TrainingEngine,
	TrainingEvent,
	TrainingBatch,
	TrainingPhase,
	TrainingRequest,
	TrainingResult,
	FittedTrainingResult,
	HyperparameterTuningTrainingRequest,
	NonTuningTrainingRequest,
	TrainingEngineRun,
	TrainingMetrics,
	TrainingOutcome,
	TrainedMLPLayer
} from './types';
import type { MLPStopReason } from '../models/neural-networks';

const PROGRESS_INTERVAL_MS = 50;
const CANCEL_GRACE_MS = 1000;
const POOL_IDLE_TIMEOUT_MS = 5000;
const WORKER_STARTUP_TIMEOUT_MS = 10000;

/** @internal Controlled clock and stage delays for timing-boundary tests. */
let timingTestSeam: { now: () => number; stage: (name: string) => void } | undefined;
/** @internal */
export function setTimingTestSeam(seam?: typeof timingTestSeam): void {
	timingTestSeam = seam;
}
function timingStage(name: string): void {
	timingTestSeam?.stage(name);
}

/** @internal One estimator fit dispatched by the orchestrator, as seen by the test observer. */
export interface FitObservation {
	readonly kind: 'candidate' | 'refit' | 'request';
	readonly algorithm: string;
}
/** @internal Test-only observer invoked once per fit; production code installs none. */
let fitObserverTestSeam: ((fit: FitObservation) => void) | null = null;
/** @internal */
export function setFitObserverTestSeam(observer: ((fit: FitObservation) => void) | null): void {
	fitObserverTestSeam = observer;
}

interface Deferred<T> {
	readonly promise: Promise<T>;
	readonly resolve: (value: T) => void;
	readonly reject: (reason: unknown) => void;
}

interface QueuedRun {
	readonly id: number;
	/**
	 * Request seen by the solver. For an opt-in tabular fit this is replaced after ingestion by an
	 * encoded-width child request without `preprocessing`, so no stage can preprocess twice.
	 */
	request: TrainingRequest;
	/** Raw-width transport schema and options, kept while `request` is the encoded child. */
	preprocessing?: TabularPreprocessingOptions;
	/** Transformer fitted from this run's training rows. */
	preprocessor?: FittedTabularPreprocessor;
	readonly signal?: AbortSignal;
	readonly stream: TrainingEventStream;
	readonly deferred: Deferred<TrainingOutcome>;
	readonly finished: Deferred<void>;
	cancelled: boolean;
	started: boolean;
	settled: boolean;
	pool?: WorkerPool;
	abortHandler?: () => void;
	lastProgressAt: number;
	resume?: TrainingResumeState;
	optimizerState?: InternalOptimizerState;
	validationData?: PackedTrainingData;
}

type InternalOptimizerState =
	| {
			solver: 'adam';
			step: number;
			firstMoment: Float64Array;
			secondMoment: Float64Array;
	  }
	| {
			solver: 'lbfgs';
			historyS: Float64Array;
			historyY: Float64Array;
			historyRho: Float64Array;
			historyCount: number;
	  }
	| { solver: 'coordinate_descent'; maxKktViolation: number };

interface TrainingResumeState {
	readonly parameters: Float64Array;
	readonly completedIterations: number;
	readonly history: readonly {
		readonly iteration: number;
		readonly loss: number;
	}[];
	readonly optimizerState?: InternalOptimizerState;
}

interface PackedTrainingData {
	readonly features: Float64Array;
	readonly targets?: Float64Array;
	readonly shared: boolean;
}

interface Shard {
	readonly start: number;
	readonly rows: number;
}

interface WorkerSlotWaiter {
	readonly resolve: (slotIndex: number) => void;
	readonly reject: (error: unknown) => void;
	readonly signal?: AbortSignal;
	abort?: () => void;
}

/**
 * Create the browser-only multi-worker training facade.
 *
 * @returns A client that owns worker, WASM, scheduling, and memory lifecycles.
 * @throws This function does not throw; individual run failures reject `TrainingRun.result`.
 * @example
 * ```ts
 * const client = createTrainingClient();
 * const run = client.train(request);
 * ```
 */
export function createTrainingEngine(): TrainingEngine {
	return new BrowserTrainingClient();
}

class BrowserTrainingClient implements TrainingEngine {
	private readonly queue: QueuedRun[] = [];
	private active = false;
	private nextRunId = 1;
	private retainedPool?: WorkerPool;
	private idlePoolTimer?: ReturnType<typeof setTimeout>;

	getDiagnostics(): { readonly activeComputeWorkers: number; readonly queuedJobs: number } {
		if (this.retainedPool) {
			return this.retainedPool.getDiagnostics();
		}
		// If we are active but don't have a pool, there might be 1 queued job being prepared
		return { activeComputeWorkers: 0, queuedJobs: this.queue.length + (this.active ? 1 : 0) };
	}

	/** Queue a training command and return its event/result handles immediately. */
	train(request: TrainingRequest, options: { signal?: AbortSignal } = {}): TrainingEngineRun {
		const stream = new TrainingEventStream();
		const deferred = createDeferred<TrainingOutcome>();
		const finished = createDeferred<void>();
		const run: QueuedRun = {
			id: this.nextRunId++,
			request,
			signal: options.signal,
			stream,
			deferred,
			finished,
			cancelled: options.signal?.aborted ?? false,
			started: false,
			settled: false,
			lastProgressAt: Number.NEGATIVE_INFINITY
		};
		stream.push({ type: 'phase', phase: 'queued' });
		this.queue.push(run);
		run.abortHandler = () => this.cancel(run);
		options.signal?.addEventListener('abort', run.abortHandler, { once: true });
		void this.pump();
		const result = deferred.promise.then((outcome): TrainingResult => outcome.result);
		const trainingMetrics = deferred.promise.then(
			(outcome): TrainingMetrics => outcome.trainingMetrics
		);
		// Callers commonly await only `result`; keep the mirrored rejection from going unhandled.
		trainingMetrics.catch(() => undefined);
		result.catch(() => undefined);
		return {
			events: stream,
			outcome: deferred.promise,
			result,
			trainingMetrics,
			finished: finished.promise
		};
	}

	private cancel(run: QueuedRun): void {
		if (run.cancelled) return;
		run.cancelled = true;
		run.pool?.cancel(run.id);
		if (!run.started) {
			const index = this.queue.indexOf(run);
			if (index >= 0) this.queue.splice(index, 1);
			this.finishCancelled(run);
			run.finished.resolve();
		}
	}

	private async pump(): Promise<void> {
		if (this.active) return;
		this.active = true;
		try {
			while (this.queue.length > 0) {
				const run = this.queue.shift()!;
				run.started = true;
				let succeeded = false;
				try {
					if (run.cancelled) {
						this.finishCancelled(run);
						continue;
					}
					const outcome = await executeRun(
						run,
						(size, shared, profile, backendIdentity) =>
							this.acquirePool(run, size, shared, profile, backendIdentity)
					);
					if (run.cancelled) throw createAbortError();
					run.settled = true;
					this.detachAbort(run);
					run.stream.push({ type: 'completed' });
					run.stream.close();
					run.deferred.resolve(outcome);
					succeeded = true;
				} catch (error) {
					if (isAbort(error) || run.cancelled) this.finishCancelled(run);
					else this.finishFailed(run, normalizeError(error));
				} finally {
					try {
						if (!succeeded && run.pool) {
							if (run.cancelled) await run.pool.waitForCancellationGrace();
							run.pool.terminate();
							if (this.retainedPool === run.pool) this.retainedPool = undefined;
						}
						if (this.queue.length === 0) this.schedulePoolTermination();
						run.pool = undefined;
					} finally {
						run.finished.resolve();
					}
				}
			}
		} finally {
			this.active = false;
		}
	}

	private finishCancelled(run: QueuedRun): void {
		if (run.settled) return;
		run.settled = true;
		this.detachAbort(run);
		run.stream.push({ type: 'cancelled' });
		run.stream.close();
		run.deferred.reject(createAbortError());
	}

	private finishFailed(run: QueuedRun, error: TrainingError): void {
		if (run.settled) return;
		run.settled = true;
		this.detachAbort(run);
		run.stream.push({ type: 'failed', error: error.toFailure() });
		run.stream.close();
		run.deferred.reject(error);
	}

	private async acquirePool(
		run: QueuedRun,
		size: number,
		shared: boolean,
		profile: WorkerProfile,
		backendIdentity: string
	): Promise<WorkerPool> {
		if (this.idlePoolTimer) clearTimeout(this.idlePoolTimer);
		this.idlePoolTimer = undefined;
		if (this.retainedPool?.matches(size, shared, profile, backendIdentity)) {
			this.retainedPool.beginRun((event) => run.stream.push(event), run.signal);
			run.pool = this.retainedPool;
			return this.retainedPool;
		}
		this.retainedPool?.terminate();
		this.retainedPool = undefined;
		const pool = new WorkerPool(size, shared, profile, backendIdentity);
		this.retainedPool = pool;
		run.pool = pool;
		pool.beginRun((event) => run.stream.push(event), run.signal);
		await pool.initialize();
		return pool;
	}

	private schedulePoolTermination(): void {
		if (this.idlePoolTimer) clearTimeout(this.idlePoolTimer);
		const pool = this.retainedPool;
		if (!pool) return;
		this.idlePoolTimer = setTimeout(() => {
			this.idlePoolTimer = undefined;
			if (this.retainedPool === pool && this.queue.length === 0 && !this.active) {
				pool.terminate();
				this.retainedPool = undefined;
			}
		}, POOL_IDLE_TIMEOUT_MS);
	}

	private detachAbort(run: QueuedRun): void {
		if (run.abortHandler) run.signal?.removeEventListener('abort', run.abortHandler);
		run.abortHandler = undefined;
	}
}

/**
 * Execute one queued training request and measure its orchestrator-side duration.
 *
 * The duration starts before request validation and ends once the portable result is ready,
 * so it includes data ingest, cold worker-pool startup, training, reductions, and (for tuning)
 * the whole search. It excludes queue and Web Lock waits, result transfer, and page hydration.
 *
 * @param run - Queued request, event stream, and cancellation state.
 * @param acquirePool - Gets a pool matching profile, memory mode, and backend identity.
 * @returns Portable training result state and its run-level training metrics.
 * @throws {TrainingError} If validation, worker execution, cancellation, or numerical work fails.
 * @example
 * ```ts
 * const { result, trainingMetrics } = await executeRun(run, acquirePool);
 * ```
 */
async function executeRun(
	run: QueuedRun,
	acquirePool: (
		size: number,
		shared: boolean,
		profile: WorkerProfile,
		backendIdentity: string
	) => Promise<WorkerPool>
): Promise<TrainingOutcome> {
	const startedAt = now();
	timingStage('ingestion');
	const { result: portable, fitDurationMs } = await executeRequest(run, acquirePool);
	const result: TrainingResult =
		run.preprocessor && portable.algorithm !== 'hyperparameter-tuning'
			? { ...portable, preprocessorState: run.preprocessor.toJSON() }
			: portable;
	if ('validation' in run.request && run.request.validation) {
		const evaluationStarted = now();
		timingStage('validation');
		const validationMetrics = await evaluateValidation(run, result);
		const evaluationDurationMs = now() - evaluationStarted;
		timingStage('finalization');
		phase(run, 'finalizing');
		progress(run, 'finalizing', 1, 1, 1, true);
		return {
			result,
			validationMetrics,
			trainingMetrics: {
				durationMs: now() - startedAt,
				evaluationDurationMs,
				...(fitDurationMs === undefined ? {} : { fitDurationMs })
			}
		};
	}
	return {
		result,
		trainingMetrics: {
			durationMs: now() - startedAt,
			...(fitDurationMs === undefined ? {} : { fitDurationMs })
		}
	};
}

/**
 * Validate and execute one queued training request with a backend-matched worker pool.
 *
 * @param run - Queued request, event stream, and cancellation state.
 * @param acquirePool - Gets a pool matching profile, memory mode, and backend identity.
 * @returns Portable training result state for hydration by the client.
 * @throws {TrainingError} If validation, worker execution, cancellation, or numerical work fails.
 * @example
 * ```ts
 * const result = await executeRequest(run, acquirePool);
 * ```
 */
async function executeRequest(
	run: QueuedRun,
	acquirePool: (
		size: number,
		shared: boolean,
		profile: WorkerProfile,
		backendIdentity: string
	) => Promise<WorkerPool>
): Promise<{ readonly result: TrainingResult; readonly fitDurationMs?: number }> {
	validateMetadata(run.request);
	if (run.request.algorithm === 'hyperparameter-tuning') {
		// An opt-in search learns its widths from the data; one column is the smallest it can have.
		planTuningMemory(
			run.request,
			canShareMemory(),
			run.request.preprocessing ? { encodedWidth: 1, rawBytes: 0 } : undefined
		);
		phase(run, 'loading-data');
		const packed = await ingest(run);
		throwIfCancelled(run);
		phase(run, 'tuning');
		return { result: await executeTuningRun(run, run.request, packed) };
	}
	if (run.request.algorithm === 'pca-pipeline') {
		phase(run, 'loading-data');
		const packed = await ingestTraining(run);
		await ingestValidation(run, packed);
		throwIfCancelled(run);
		assertObservedPriors(
			run.request.estimator.algorithm,
			run.request.estimator.options as Record<string, unknown> | undefined,
			classLabelsFor(run.request) as readonly ClassificationLabel[] | undefined,
			packed.targets ?? [],
			'training rows'
		);
		if (fitObserverTestSeam)
			fitObserverTestSeam({ kind: 'request', algorithm: run.request.algorithm });
		const result = await trainPcaPipeline(run, acquirePool, packed);
		if (!run.request.validation) {
			phase(run, 'finalizing');
			progress(run, 'finalizing', 1, 1, 1, true);
		}
		return result;
	}
	const profile = workerProfileForAlgorithm(run.request.algorithm);
	const backendIdentity = backendIdentityForAlgorithm(run.request.algorithm);
	const isSvm = profile === 'svm';

	phase(run, 'loading-data');
	const packed = await ingestTraining(run);
	await ingestValidation(run, packed);
	throwIfCancelled(run);
	const shards = createShards(
		run.request.data.sampleCount,
		isSvm ? 1 : workerCount(run.request.data.sampleCount)
	);
	phase(run, 'initializing');
	const pool = await acquirePool(shards.length, packed.shared, profile, backendIdentity);
	timingStage('initial-pool');
	const fitStartedAt = now();
	progress(run, 'initializing', 0.15, shards.length, shards.length, true);
	throwIfCancelled(run);
	phase(run, 'training');

	let result: TrainingResult;
	timingStage('dispatch-preparation');
	if (fitObserverTestSeam)
		fitObserverTestSeam({ kind: 'request', algorithm: run.request.algorithm });
	switch (run.request.algorithm) {
		case 'linear-regression':
			result = await trainLinear(run, pool, packed, shards);
			break;
		case 'logistic-regression':
			result = await trainLogistic(run, pool, packed, shards);
			break;
		case 'mlp-regressor':
			result = await trainMlp(run, pool, packed, shards, run.request);
			break;
		case 'mlp-classifier':
			result = await trainMlp(run, pool, packed, shards, run.request);
			break;
		case 'k-means':
			result = await trainKMeans(run, pool, packed, shards, run.request);
			break;
		case 'pca':
			result = await trainPca(run, pool, packed, shards, run.request);
			break;
		case 'support-vector-classifier':
			result = await trainSvmClassifier(run, pool, packed, run.request);
			break;
		case 'support-vector-regressor':
			result = await trainSvmRegressor(run, pool, packed, run.request);
			break;
		case 'decision-tree-classifier':
		case 'decision-tree-regressor':
			result = await trainDecisionTree(run, pool, packed, shards);
			break;
		case 'k-neighbors-classifier':
		case 'k-neighbors-regressor':
			result = await trainKNeighbors(run, pool, packed, shards);
			break;
		case 'polynomial-regression':
			result = await trainPolynomial(run, pool, packed, shards);
			break;
		case 'gaussian-nb':
		case 'multinomial-nb':
		case 'bernoulli-nb':
			result = await trainNaiveBayes(run, pool, packed, shards);
			break;
		default:
			throw new TrainingError(
				'unsupported-algorithm',
				'The requested algorithm is unsupported.'
			);
	}

	const fitDurationMs = now() - fitStartedAt;
	if (!('validation' in run.request) || !run.request.validation) {
		timingStage('finalization');
		phase(run, 'finalizing');
		progress(run, 'finalizing', 1, 1, 1, true);
	}
	return { result, fitDurationMs };
}

/** Fit PCA, then fit the selected supervised estimator on its projection.
 * @param run - Parent request, cancellation, and event context.
 * @param acquirePool - Acquires the correct profile for each sequential stage.
 * @param packed - Fully ingested original features and targets.
 * @returns Portable PCA and estimator state.
 * @throws {TrainingError} If validation, cancellation, worker execution, or numerical work fails.
 * @example
 * ```ts
 * const result = await trainPcaPipeline(run, acquirePool, packed);
 * ```
 * @internal
 */
async function trainPcaPipeline(
	run: QueuedRun,
	acquirePool: (
		size: number,
		shared: boolean,
		profile: WorkerProfile,
		backendIdentity: string
	) => Promise<WorkerPool>,
	packed: PackedTrainingData
): Promise<{ readonly result: TrainingResult; readonly fitDurationMs: number }> {
	const request = run.request as Extract<TrainingRequest, { algorithm: 'pca-pipeline' }>;
	const rows = request.data.sampleCount;
	const sourceColumns = request.data.featureCount;
	const componentCount = request.pcaOptions?.nComponents ?? Math.min(rows, sourceColumns);
	const pcaRequest = {
		algorithm: 'pca' as const,
		options: request.pcaOptions,
		data: { ...request.data, targetCount: 0, batches: emptyBatches() }
	};
	const pcaShards = createShards(rows, workerCount(rows));
	phase(run, 'initializing');
	const pcaPool = await acquirePool(pcaShards.length, packed.shared, 'pca', 'typescript@1');
	timingStage('pca-pool-and-shards');
	throwIfCancelled(run);
	phase(run, 'training');
	const pcaStartedAt = now();
	timingStage('pca-fit');
	const pca = await trainPca(run, pcaPool, packed, pcaShards, pcaRequest);
	const pcaDurationMs = now() - pcaStartedAt;
	if (pca.algorithm !== 'pca') throw new Error('PCA stage returned an invalid result.');
	throwIfCancelled(run);
	const estimatorRequest = {
		...request.estimator,
		liveMetrics: request.liveMetrics,
		data: {
			sampleCount: rows,
			featureCount: componentCount,
			targetCount: request.data.targetCount,
			batches: emptyBatches()
		}
	} as NonTuningTrainingRequest;
	validateMetadata(estimatorRequest);
	timingStage('estimator-metadata-and-shards');
	const estimatorProfile = workerProfileForAlgorithm(estimatorRequest.algorithm);
	const estimatorShards = createShards(rows, estimatorProfile === 'svm' ? 1 : workerCount(rows));
	const estimatorPool = await acquirePool(
		estimatorShards.length,
		false,
		estimatorProfile,
		backendIdentityForAlgorithm(estimatorRequest.algorithm)
	);
	timingStage('estimator-pool');
	throwIfCancelled(run);
	phase(run, 'training');
	const projected: PackedTrainingData = {
		features: pca.transformed.data,
		...(packed.targets ? { targets: packed.targets } : {}),
		shared: false
	};
	const childRun = { ...run, request: estimatorRequest } as QueuedRun;
	timingStage('projection-handoff');
	const estimatorStartedAt = now();
	timingStage('estimator-fit');
	const estimator = (await trainCandidate(
		childRun,
		estimatorPool,
		projected,
		estimatorShards
	)) as Extract<TrainingResult, { algorithm: 'pca-pipeline' }>['estimator'];
	const estimatorDurationMs = now() - estimatorStartedAt;
	const { transformed: _trainingProjection, ...portablePcaState } = pca;
	return {
		fitDurationMs: pcaDurationMs + estimatorDurationMs,
		result: {
			algorithm: 'pca-pipeline',
			pca: portablePcaState,
			estimator,
			iterations: 'iterations' in estimator ? estimator.iterations : 1
		}
	};
}

/** Check class-option requirements that depend on each distinct fitting subset before any candidate runs.
 * Covers the fixed options and every admissible categorical domain member for Naive Bayes priors.
 * @param request - Validated tuning command.
 * @param targets - Encoded targets of the search-training partition.
 * @param targetCount - Target columns per row; multi-label requests are skipped.
 * @returns Nothing.
 * @throws {TrainingError} With `invalid-request` naming the fitting subset that violates an option.
 * @example
 * ```ts
 * preflightTuningClassOptions(request, trainingData.targets, 1);
 * ```
 * @internal
 */
function preflightTuningClassOptions(
	request: HyperparameterTuningTrainingRequest,
	targets: Float64Array | undefined,
	targetCount: number
): void {
	if (!targets || targetCount !== 1) return;
	const labels = classLabelsFor(request) as readonly ClassificationLabel[] | undefined;
	if (!labels) return;
	const priorPlan = priorCandidates(request);
	if (!priorPlan) return;
	const { algorithm, candidates } = priorPlan;
	const subsets: { readonly context: string; readonly codes: number[] }[] = [];
	const assignments = request.innerFoldAssignments;
	if (assignments) {
		for (let fold = 0; fold < request.innerFoldCount!; fold += 1) {
			const codes: number[] = [];
			for (let row = 0; row < assignments.length; row += 1)
				if (assignments[row] !== fold) codes.push(targets[row]!);
			subsets.push({ context: `training complement of inner fold ${fold}`, codes });
		}
		subsets.push({ context: 'search-training partition', codes: Array.from(targets) });
	} else
		subsets.push({
			context: 'explicit-holdout training partition',
			codes: Array.from(targets.subarray(0, request.trainingSampleCount))
		});
	for (const subset of subsets)
		for (const options of candidates)
			assertObservedPriors(algorithm, options, labels, subset.codes, subset.context);
}

/** One fitted transform used by an evaluation, with the partition it was learnt from. */
interface TabularFit {
	readonly key: string;
	/** Human-readable partition name used in error messages. */
	readonly label: string;
	readonly preprocessor: FittedTabularPreprocessor;
	readonly width: number;
}

/** Per-split transforms learnt, checked and budgeted before any candidate runs. */
interface TabularTuningPlan {
	readonly columns: readonly TabularColumn[];
	readonly rawColumns: number;
	readonly widest: number;
	/** The transform for an inner fold, or the explicit holdout when `foldIndex` is undefined. */
	fitFor(foldIndex: number | undefined): TabularFit;
	/** Fit on the whole search-training partition; present for inner-fold searches only. */
	readonly finalFit?: TabularFit;
}

/** Resolve source names against the mapping learned for this specific training partition. */
function resolveCategoricalFeatures<T extends object>(
	options: T,
	preprocessor: FittedTabularPreprocessor
): T {
	const value = (options as { readonly categoricalFeatures?: unknown }).categoricalFeatures;
	if (value == null || Array.isArray(value)) return options;
	const sourceColumns = (value as { readonly sourceColumns: readonly string[] }).sourceColumns;
	const indices = sourceColumns.map((source) => {
		const index = preprocessor.outputColumns.findIndex(
			(column) => column.source === source && column.role === 'value'
		);
		if (index < 0) throw invalid(`No ordinal output found for source column ${source}.`);
		return index;
	});
	return { ...options, categoricalFeatures: indices };
}

/** Create a tuning request whose feature width is the encoded width of one fit.
 * @param request - Original raw-width request.
 * @param width - Encoded width for this fit.
 * @returns A request that candidate construction can use for solver, PCA and scoring widths.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const candidate = createCandidateRequest(withEncodedWidth(request, 4), options, rows);
 * ```
 * @internal
 */
function withEncodedWidth(
	request: HyperparameterTuningTrainingRequest,
	width: number
): HyperparameterTuningTrainingRequest {
	return {
		...request,
		data: {
			sampleCount: request.data.sampleCount,
			featureCount: width,
			targetCount: request.data.targetCount,
			batches: emptyBatches()
		}
	};
}

/** Transform rows into a freshly allocated shared matrix for one live fit.
 * @param fit - Fit that supplies the frozen transform.
 * @param plan - Raw transport schema.
 * @param raw - Raw coded rows.
 * @param targets - Targets for those rows.
 * @param rows - Number of rows.
 * @returns Shared encoded rows with their targets.
 * @throws {TrainingError} With `wasm-out-of-memory` or `numerical-failure`.
 * @example
 * ```ts
 * const data = encodeTabularRows(fit, plan, rawFeatures, targets, rows);
 * ```
 * @internal
 */
function encodeTabularRows(
	fit: TabularFit,
	plan: TabularTuningPlan,
	raw: Float64Array,
	targets: Float64Array | undefined,
	rows: number
): PackedTrainingData {
	const bytes = rows * fit.width * Float64Array.BYTES_PER_ELEMENT;
	if (!Number.isSafeInteger(bytes))
		throw new TrainingError(
			'wasm-out-of-memory',
			'The encoded feature matrix is too large to allocate.'
		);
	let features: Float64Array;
	try {
		features = new Float64Array(new SharedArrayBuffer(bytes));
	} catch (error) {
		throw new TrainingError(
			'wasm-out-of-memory',
			error instanceof Error ? error.message : 'Unable to allocate the encoded features.'
		);
	}
	fit.preprocessor.transformCoded(raw, rows, plan.columns, features, fit.label);
	return { features, targets, shared: true };
}

/** Encode one evaluation's fitting rows into shared memory and its holdout rows into scratch.
 * @param fit - Fit for this split.
 * @param plan - Tabular plan for the search.
 * @param rawFold - Gathered raw inner-fold rows, or undefined for the explicit holdout.
 * @param trainingData - Raw training view for an explicit holdout.
 * @param validationData - Raw holdout view for an explicit holdout.
 * @returns Encoded fitting rows and encoded holdout rows.
 * @throws {TrainingError} With `wasm-out-of-memory` or `numerical-failure`.
 * @example
 * ```ts
 * const { training, validation } = encodeTabularSplit(fit, plan, rawFold, training, holdout);
 * ```
 * @internal
 */
function encodeTabularSplit(
	fit: TabularFit,
	plan: TabularTuningPlan,
	rawFold: InnerFoldData | undefined,
	trainingData: PackedTrainingData,
	validationData: PackedTrainingData
): { training: PackedTrainingData; validation: PackedTrainingData } {
	const rawTraining = rawFold?.training ?? trainingData;
	const rawValidation = rawFold?.validation ?? validationData;
	const trainingRows = rawTraining.features.length / plan.rawColumns;
	const validationRows = rawValidation.features.length / plan.rawColumns;
	const training = encodeTabularRows(
		fit,
		plan,
		rawTraining.features,
		rawTraining.targets,
		trainingRows
	);
	let held: Float64Array;
	try {
		held = new Float64Array(validationRows * fit.width);
	} catch {
		throw new TrainingError('wasm-out-of-memory', 'Unable to allocate encoded holdout rows.');
	}
	fit.preprocessor.transformCoded(
		rawValidation.features,
		validationRows,
		plan.columns,
		held,
		fit.label
	);
	return {
		training,
		validation: { features: held, targets: rawValidation.targets, shared: false }
	};
}

/** Learn and check one transform per distinct fitting partition of an opt-in search.
 * Fits use the partition's own rows, finiteness of every transformed fit and holdout row is
 * scanned in bounded chunks, and the PCA component domain, class options and memory budget
 * are checked against the actual encoded widths before any candidate is dispatched.
 * @param run - Active run, used for cancellation and phase events.
 * @param request - Validated raw-width tuning request.
 * @param trainingData - Raw search-training view.
 * @param validationData - Raw holdout view (empty for inner-fold searches).
 * @returns The per-split fits.
 * @throws {TrainingError} With `invalid-request`, `numerical-failure` or `wasm-out-of-memory`.
 * @example
 * ```ts
 * const plan = prepareTabularTuning(run, request, training, holdout);
 * ```
 * @internal
 */
function prepareTabularTuning(
	run: QueuedRun,
	request: HyperparameterTuningTrainingRequest,
	trainingData: PackedTrainingData,
	validationData: PackedTrainingData
): TabularTuningPlan {
	phase(run, 'transforming');
	const options = request.preprocessing!;
	const rawColumns = request.data.featureCount;
	const targetCount = request.data.targetCount;
	const trainingRows = request.trainingSampleCount;
	const assignments = request.innerFoldAssignments;
	const fits = new Map<string, TabularFit>();
	const scan = (fit: TabularFit, values: Float64Array, rows: number): void => {
		const chunkRows = 2048;
		const scratchLength = Math.min(rows, chunkRows) * fit.width;
		if (!Number.isSafeInteger(scratchLength * Float64Array.BYTES_PER_ELEMENT))
			throw new TrainingError(
				'wasm-out-of-memory',
				`The ${fit.label}'s encoded scan scratch exceeds the safe integer range.`
			);
		let scratch: Float64Array;
		try {
			scratch = new Float64Array(scratchLength);
		} catch (error) {
			throw new TrainingError(
				'wasm-out-of-memory',
				error instanceof Error
					? error.message
					: 'Unable to allocate the encoded scan scratch.'
			);
		}
		for (let start = 0; start < rows; start += chunkRows) {
			throwIfCancelled(run);
			const count = Math.min(chunkRows, rows - start);
			fit.preprocessor.transformCoded(
				values.subarray(start * rawColumns, (start + count) * rawColumns),
				count,
				options.columns,
				scratch.subarray(0, count * fit.width),
				fit.label
			);
		}
	};
	const learn = (
		key: string,
		label: string,
		fitRows: Float64Array,
		fitCount: number,
		holdRows: Float64Array,
		holdCount: number
	): TabularFit => {
		throwIfCancelled(run);
		const preprocessor = fitTabularPreprocessor(fitRows, fitCount, options, label);
		const fit: TabularFit = {
			key,
			label,
			preprocessor,
			width: preprocessor.featureNamesOut.length
		};
		scan(fit, fitRows, fitCount);
		scan(fit, holdRows, holdCount);
		fits.set(key, fit);
		return fit;
	};
	let finalFit: TabularFit | undefined;
	if (assignments) {
		const folds = request.innerFoldCount!;
		const everything = trainingData.features;
		for (let fold = 0; fold < folds; fold += 1) {
			const inner = selectInnerFold(
				trainingData,
				assignments,
				folds,
				fold,
				rawColumns,
				targetCount
			);
			try {
				learn(
					`fold:${fold}`,
					`inner fold ${fold} training complement`,
					inner.training.features,
					inner.training.features.length / rawColumns,
					inner.validation.features,
					inner.validation.features.length / rawColumns
				);
			} finally {
				disposeFoldData(inner);
			}
		}
		finalFit = learn(
			'final',
			'search-training partition',
			everything,
			trainingRows,
			everything.subarray(0, 0),
			0
		);
	} else
		learn(
			'holdout',
			'explicit-holdout training partition',
			trainingData.features,
			trainingRows,
			validationData.features,
			request.validationSampleCount
		);
	const all = [...fits.values()];
	preflightComponentCounts(request, all, trainingRows, assignments);
	const widest = all.reduce((maximum, fit) => Math.max(maximum, fit.width), 1);
	return {
		columns: options.columns,
		rawColumns,
		widest,
		fitFor: (foldIndex) => {
			const fit = fits.get(foldIndex === undefined ? 'holdout' : `fold:${foldIndex}`);
			if (!fit) throw invalid('No fitted transform exists for this evaluation split.');
			return fit;
		},
		...(finalFit ? { finalFit } : {})
	};
}

/** Reject a whole opt-in PCA search when any admissible component count cannot fit any partition.
 * @param request - Validated tuning request.
 * @param fits - Fitted transforms, one per distinct fitting partition.
 * @param searchRows - Number of rows in the search-training partition.
 * @param assignments - Inner fold assignment, when the search is fold-aware.
 * @returns Nothing.
 * @throws {TrainingError} With `invalid-request` naming the partition, the count and the limit.
 * @example
 * ```ts
 * preflightComponentCounts(request, fits, rows, assignments);
 * ```
 * @internal
 */
function preflightComponentCounts(
	request: HyperparameterTuningTrainingRequest,
	fits: readonly TabularFit[],
	searchRows: number,
	assignments: Uint32Array | undefined
): void {
	const pipeline = request.targetAlgorithm === 'pca-pipeline';
	if (request.targetAlgorithm !== 'pca' && !pipeline) return;
	const key = pipeline ? 'pca.nComponents' : 'nComponents';
	const base = pipeline
		? (
				request.baseOptions as
					{ readonly pcaOptions?: { readonly nComponents?: number } } | undefined
			)?.pcaOptions?.nComponents
		: (request.baseOptions as { readonly nComponents?: number } | undefined)?.nComponents;
	const domain = (request.searchSpace as Record<string, unknown>)[key] as
		| {
				readonly kind?: string;
				readonly values?: readonly unknown[];
				readonly min?: unknown;
				readonly max?: unknown;
		  }
		| undefined;
	const requested: number[] = [];
	if (domain) {
		if (domain.kind === 'categorical')
			for (const value of domain.values ?? []) requested.push(Number(value));
		else requested.push(Number(domain.min), Number(domain.max));
	} else if (base !== undefined) requested.push(Number(base));
	if (requested.length === 0) return;
	const foldSizes = new Map<number, number>();
	if (assignments)
		for (const fold of assignments) foldSizes.set(fold, (foldSizes.get(fold) ?? 0) + 1);
	for (const fit of fits) {
		const rows =
			fit.key === 'holdout' || fit.key === 'final'
				? request.trainingSampleCount
				: searchRows - (foldSizes.get(Number(fit.key.slice(5))) ?? 0);
		const limit = Math.min(rows, fit.width);
		for (const count of requested)
			if (!Number.isInteger(count) || count < 1 || count > limit)
				throw invalid(
					`PCA nComponents ${count} is outside 1..${limit} for the ${fit.label} (${rows} rows, encoded width ${fit.width}).`
				);
	}
}

/** Execute one full tuning search inside the locked orchestrator runtime.
 * Each trial summary carries the summed fit-plus-score duration of its inner folds; the
 * search-wide duration is measured by {@link executeRun}.
 * @param run - Active parent run and its cancellation/event state.
 * @param request - Validated tuning command with explicit train/validation row counts.
 * @param packed - Contiguous full dataset in shared or transferable memory mode.
 * @returns Portable best model state and compact trial summaries.
 * @throws {TrainingError} If memory, storage, worker, scoring, or candidate work fails.
 * @example
 * ```ts
 * const result = await executeTuningRun(run, request, packed);
 * ```
 * @internal
 */
async function executeTuningRun(
	run: QueuedRun,
	request: HyperparameterTuningTrainingRequest,
	packed: PackedTrainingData
): Promise<TrainingResult> {
	const trainingRows = request.trainingSampleCount;
	const validationRows = request.validationSampleCount;
	const columns = request.data.featureCount;
	const targetCount = request.data.targetCount;
	const trainingData = packedView(packed, 0, trainingRows, columns, targetCount);
	const validationData = packedView(packed, trainingRows, validationRows, columns, targetCount);
	preflightTuningClassOptions(request, trainingData.targets, targetCount);
	const tabular = request.preprocessing
		? prepareTabularTuning(run, request, trainingData, validationData)
		: undefined;
	if (resolveTuningMultiLabel(request) && request.innerFoldAssignments)
		validateMultiLabelAssignments(
			trainingData.targets!,
			targetCount,
			request.innerFoldAssignments,
			request.innerFoldCount!
		);
	if (!request.innerFoldAssignments && validationData.targets) {
		const selection = request.scoring;
		if (
			resolveTuningMultiLabel(request) &&
			(selection === 'roc-auc' || selection === 'average-precision')
		) {
			let defined = false;
			for (let c = 0; c < targetCount; c++) {
				let positives = 0;
				for (let row = 0; row < validationRows; row++)
					positives += validationData.targets[row * targetCount + c]!;
				if (
					positives > 0 &&
					(selection === 'average-precision' || positives < validationRows)
				)
					defined = true;
			}
			if (!defined) throw invalid(`${selection} is undefined for the validation indicators.`);
		}
		const classificationScores = ['log-loss', 'brier-score', 'roc-auc', 'average-precision'];
		const effectiveLabels =
			request.classLabels ??
			(
				request.pipelineEstimator as
					{ classLabels?: readonly ClassificationLabel[] } | undefined
			)?.classLabels;
		if (classificationScores.includes(selection) && effectiveLabels && targetCount === 1) {
			const seen = new Set(trainingData.targets);
			for (const value of validationData.targets)
				if (!seen.has(value))
					throw invalid('Validation contains labels absent from training.');
			if (selection === 'roc-auc' || selection === 'average-precision') {
				const k = effectiveLabels.length,
					positive = request.thresholdTuning?.positiveLabel ?? effectiveLabels[1],
					positiveIndex = effectiveLabels.indexOf(positive!);
				const columns = k === 2 ? [positiveIndex] : Array.from({ length: k }, (_, i) => i);
				const defined = columns.some((c) => {
					let count = 0;
					for (const value of validationData.targets!) if (value === c) count++;
					return (
						count > 0 && (selection === 'average-precision' || count < validationRows)
					);
				});
				if (!defined)
					throw invalid(`${selection} is undefined for the validation classes.`);
			}
		}
		if (
			selection === 'mean-absolute-percentage-error' &&
			validationData.targets.every((value) => value === 0)
		)
			throw invalid('mean-absolute-percentage-error requires a nonzero target.');
		if (
			(selection === 'mean-squared-log-error' ||
				selection === 'root-mean-squared-log-error') &&
			validationData.targets.some((value) => value < 0)
		)
			throw invalid(`${selection} requires non-negative targets.`);
	}
	const memoryPlan = tabular
		? planTuningMemory(request, packed.shared, {
				encodedWidth: tabular.widest,
				rawBytes: request.data.sampleCount * columns * Float64Array.BYTES_PER_ELEMENT
			})
		: planTuningMemory(request, packed.shared);
	const { requestedWorkers, workersPerTrial, poolSize } = memoryPlan;
	const concurrency = effectiveTuningConcurrency(request.targetAlgorithm, memoryPlan.concurrency);
	const estimatorAlgorithm =
		request.targetAlgorithm === 'pca-pipeline'
			? request.pipelineEstimator!.algorithm
			: request.targetAlgorithm;
	const profile = workerProfileForAlgorithm(estimatorAlgorithm);
	const backendIdentity = backendIdentityForAlgorithm(estimatorAlgorithm);
	const stagePool = createStagePoolHolder(
		(key, size) => {
			const pool = new WorkerPool(size, key.shared, key.profile, key.backendIdentity);
			pool.beginRun((event) => run.stream.push(event), run.signal);
			run.pool = pool;
			return pool;
		},
		(pool) => {
			if (run.pool === pool) run.pool = undefined;
		}
	);
	const releaseRung = async (resource?: number): Promise<void> => stagePool.release(resource);
	const acquireStagePool = async (
		resource?: number,
		requestedProfile: WorkerProfile = profile,
		requestedBackendIdentity: string = backendIdentity,
		requestedSize: number = poolSize,
		requestedShared: boolean = packed.shared
	): Promise<WorkerPool> => {
		return stagePool.acquire(
			{
				resource,
				profile: requestedProfile,
				backendIdentity: requestedBackendIdentity,
				shared: requestedShared
			},
			requestedSize
		);
	};
	const cache = new WeightCache();
	const search = await executeTuningSearch({
		runId: run.id,
		request,
		signal: run.signal,
		cache,
		concurrency,
		releaseRung,
		progress: (event) => run.stream.push({ type: 'tuning-progress', ...event }),
		evaluate: async (
			trialId,
			sampledOptions,
			resource,
			previous,
			foldIndex,
			recordDuration
		) => {
			throwIfCancelled(run);
			const options = {
				...request.baseOptions,
				...sampledOptions,
				...(resource === undefined
					? {}
					: resourceOptions(request.targetAlgorithm, resource))
			};
			const split = tabular?.fitFor(foldIndex);
			if (
				split &&
				previous &&
				JSON.stringify(previous.result.preprocessorState) !==
					JSON.stringify(split.preprocessor.toJSON())
			)
				throw new TrainingError(
					'numerical-failure',
					`The stored checkpoint does not belong to the ${split.label}'s fitted transform.`
				);
			const rawFold =
				foldIndex === undefined
					? undefined
					: selectInnerFold(
							trainingData,
							request.innerFoldAssignments!,
							request.innerFoldCount!,
							foldIndex,
							columns,
							targetCount
						);
			const encoded = split
				? encodeTabularSplit(split, tabular!, rawFold, trainingData, validationData)
				: undefined;
			const foldData = encoded ? undefined : rawFold;
			const candidateTraining = encoded?.training ?? foldData?.training ?? trainingData;
			const candidateValidation =
				encoded?.validation ?? foldData?.validation ?? validationData;
			const candidateColumns = split ? split.width : columns;
			const candidateRows = candidateTraining.features.length / candidateColumns;
			const candidateRequest = createCandidateRequest(
				split ? withEncodedWidth(request, split.width) : request,
				split ? resolveCategoricalFeatures(options, split.preprocessor) : options,
				candidateRows
			);
			validateMetadata(candidateRequest);
			const childRun = createCandidateRun(run, candidateRequest, previous);
			// Trial timing covers stage-pool acquisition, compute-slot waits, fitting and scoring; see the `TuningTrialSummary.durationMs` definition.
			const evaluationStartedAt = now();
			try {
				const candidateWorkerCount = workerCount(candidateRows, workersPerTrial);
				const shards = createShards(candidateRows, candidateWorkerCount);
				const candidatePool =
					candidateRequest.algorithm === 'pca-pipeline'
						? undefined
						: await acquireStagePool(resource);
				if (fitObserverTestSeam)
					fitObserverTestSeam({
						kind: 'candidate',
						algorithm: candidateRequest.algorithm
					});
				const fitted = await trainCandidate(
					childRun,
					candidatePool,
					candidateTraining,
					shards,
					(size, shared, requestedProfile, identity) =>
						acquireStagePool(
							resource,
							requestedProfile,
							identity,
							Math.min(size, workersPerTrial),
							shared
						)
				);
				const result: FittedTrainingResult = split
					? { ...fitted, preprocessorState: split.preprocessor.toJSON() }
					: fitted;
				throwIfCancelled(run);
				const score = await scoreCandidate(
					candidateRequest,
					result,
					candidateTraining,
					candidateValidation,
					request.scoring,
					request.thresholdTuning,
					request.trialMetrics
				);
				return {
					result,
					...score,
					optimizerState: childRun.optimizerState as
						Readonly<Record<string, unknown>> | undefined
				};
			} finally {
				recordDuration?.(now() - evaluationStartedAt);
				childRun.stream.close();
				if (foldData) disposeFoldData(foldData);
				if (encoded && rawFold) disposeFoldData(rawFold);
			}
		},
		finalize:
			request.innerFoldAssignments === undefined
				? undefined
				: async (bestParams) => {
						throwIfCancelled(run);
						const resource =
							request.strategy.kind === 'hyperband'
								? request.strategy.maxResource
								: undefined;
						const finalFit = tabular?.finalFit;
						const finalData = finalFit
							? encodeTabularRows(
									finalFit,
									tabular!,
									trainingData.features,
									trainingData.targets,
									trainingRows
								)
							: trainingData;
						const candidateRequest = createCandidateRequest(
							finalFit ? withEncodedWidth(request, finalFit.width) : request,
							finalFit
								? resolveCategoricalFeatures(bestParams, finalFit.preprocessor)
								: bestParams,
							trainingRows
						);
						validateMetadata(candidateRequest);
						const childRun = createCandidateRun(run, candidateRequest);
						try {
							const shards = createShards(
								trainingRows,
								workerCount(trainingRows, workersPerTrial)
							);
							const candidatePool =
								candidateRequest.algorithm === 'pca-pipeline'
									? undefined
									: await acquireStagePool(resource);
							if (fitObserverTestSeam)
								fitObserverTestSeam({
									kind: 'refit',
									algorithm: candidateRequest.algorithm
								});
							const refit = await trainCandidate(
								childRun,
								candidatePool,
								finalData,
								shards,
								(size, shared, requestedProfile, identity) =>
									acquireStagePool(
										resource,
										requestedProfile,
										identity,
										Math.min(size, workersPerTrial),
										shared
									)
							);
							return finalFit
								? { ...refit, preprocessorState: finalFit.preprocessor.toJSON() }
								: refit;
						} finally {
							childRun.stream.close();
						}
					}
	});
	phase(run, 'finalizing');
	return {
		algorithm: 'hyperparameter-tuning',
		targetAlgorithm: request.targetAlgorithm,
		bestParams: search.bestParams,
		bestScore: search.bestScore,
		bestDecisionThreshold: search.bestDecisionThreshold,
		decisionThresholdPositiveLabel: search.decisionThresholdPositiveLabel,
		bestResult: search.bestResult,
		bestTrialId: search.bestTrialId,
		trials: search.trials
	};
}

/** Dispatch one candidate through the existing algorithm training functions.
 * @param run - Candidate request, resume state, and cancellation context.
 * @param pool - Fairly queued stage worker pool.
 * @param data - Candidate's training-only view of the packed dataset.
 * @param shards - Ordered row shards for its tasks.
 * @returns Portable fitted candidate state.
 * @throws {TrainingError} If the algorithm or worker fails.
 * @example
 * ```ts
 * const result = await trainCandidate(run, pool, trainingData, shards);
 * ```
 * @internal
 */
async function trainCandidate(
	run: QueuedRun,
	pool: WorkerPool | undefined,
	data: PackedTrainingData,
	shards: Shard[],
	acquireProfilePool?: (
		size: number,
		shared: boolean,
		profile: WorkerProfile,
		backendIdentity: string
	) => Promise<WorkerPool>
): Promise<FittedTrainingResult> {
	if (run.request.algorithm === 'pca-pipeline') {
		if (!acquireProfilePool)
			throw new Error('PCA pipeline candidates require sequential worker-profile access.');
		return (await trainPcaPipeline(run, acquireProfilePool, data))
			.result as FittedTrainingResult;
	}
	if (!pool) throw new Error('A worker pool is required for estimator training.');
	switch (run.request.algorithm) {
		case 'linear-regression':
			return (await trainLinear(run, pool, data, shards)) as FittedTrainingResult;
		case 'logistic-regression':
			return (await trainLogistic(run, pool, data, shards)) as FittedTrainingResult;
		case 'mlp-regressor':
		case 'mlp-classifier':
			return (await trainMlp(run, pool, data, shards, run.request)) as FittedTrainingResult;
		case 'k-means':
			return (await trainKMeans(
				run,
				pool,
				data,
				shards,
				run.request
			)) as FittedTrainingResult;
		case 'pca':
			return (await trainPca(run, pool, data, shards, run.request)) as FittedTrainingResult;
		case 'support-vector-classifier':
			return (await trainSvmClassifier(run, pool, data, run.request)) as FittedTrainingResult;
		case 'support-vector-regressor':
			return (await trainSvmRegressor(run, pool, data, run.request)) as FittedTrainingResult;
		case 'decision-tree-classifier':
		case 'decision-tree-regressor':
			return (await trainDecisionTree(run, pool, data, shards)) as FittedTrainingResult;
		case 'k-neighbors-classifier':
		case 'k-neighbors-regressor':
			return (await trainKNeighbors(run, pool, data, shards)) as FittedTrainingResult;
		case 'polynomial-regression':
			return (await trainPolynomial(run, pool, data, shards)) as FittedTrainingResult;
		case 'gaussian-nb':
		case 'multinomial-nb':
		case 'bernoulli-nb':
			return (await trainNaiveBayes(run, pool, data, shards)) as FittedTrainingResult;
		default:
			throw new TrainingError('unsupported-algorithm', 'Nested tuning is not supported.');
	}
}

/** Set the estimator's iteration option to the current Hyperband resource.
 * @param algorithm - Resumable target algorithm.
 * @param resource - Absolute update budget for this rung.
 * @returns Iteration options understood by the existing trainer.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const options = resourceOptions('logistic-regression', 27);
 * ```
 * @internal
 */
function resourceOptions(
	algorithm: BaseTrainingAlgorithm,
	resource: number
): Record<string, number> {
	if (algorithm === 'logistic-regression') return { maxIter: resource, nIterations: resource };
	if (algorithm === 'linear-regression') return { maxIter: resource };
	return { maxIter: resource };
}

/** Build a normal estimator request from one sampled tuning candidate.
 * @param request - Parent tuning request.
 * @param options - Candidate options merged with the rung budget.
 * @param sampleCount - Number of fitting rows.
 * @returns An ordinary estimator request with an empty batch source.
 * @throws This helper does not throw for a validated parent request.
 * @example
 * ```ts
 * const candidate = createCandidateRequest(request, options, 100);
 * ```
 * @internal
 */
function createCandidateRequest(
	request: HyperparameterTuningTrainingRequest,
	options: Readonly<Record<string, unknown>>,
	sampleCount: number
): NonTuningTrainingRequest {
	const data = {
		sampleCount,
		featureCount: request.data.featureCount,
		targetCount: request.data.targetCount,
		batches: emptyBatches()
	};
	if (request.targetAlgorithm === 'pca-pipeline') {
		const pipelineEstimator = request.pipelineEstimator;
		if (!pipelineEstimator)
			throw invalid('pipelineEstimator is required when tuning a PCA pipeline.');
		const base = request.baseOptions as
			| {
					readonly pcaOptions?: Readonly<Record<string, unknown>>;
					readonly estimatorOptions?: Readonly<Record<string, unknown>>;
			  }
			| undefined;
		const pcaOverrides: Record<string, unknown> = {};
		const estimatorOverrides: Record<string, unknown> = {};
		for (const [key, value] of Object.entries(options)) {
			if (key.startsWith('pca.')) pcaOverrides[key.slice(4)] = value;
			else if (key.startsWith('estimator.')) estimatorOverrides[key.slice(10)] = value;
		}
		const pipelineAxis = resolvePipelineClassAxis(
			request.classLabels,
			(pipelineEstimator as { readonly classLabels?: readonly ClassificationLabel[] })
				.classLabels
		);
		return {
			algorithm: 'pca-pipeline',
			pcaOptions: { ...base?.pcaOptions, ...pcaOverrides },
			estimator: {
				...pipelineEstimator,
				...(pipelineAxis ? { classLabels: pipelineAxis } : {}),
				options: {
					...(pipelineEstimator.options as Record<string, unknown> | undefined),
					...base?.estimatorOptions,
					...estimatorOverrides
				}
			},
			data
		} as unknown as NonTuningTrainingRequest;
	}
	const candidate = {
		algorithm: request.targetAlgorithm,
		options,
		data,
		classLabels:
			request.classLabels ??
			(request.targetAlgorithm === 'logistic-regression' ? [0, 1] : undefined)
	};
	return candidate as unknown as NonTuningTrainingRequest;
}

/** Create isolated progress and resume state for one candidate while sharing parent cancellation.
 * @param parent - Parent tuning run.
 * @param request - Candidate estimator request.
 * @param resume - Optional checkpoint from the preceding rung.
 * @returns Candidate execution state with an independent event stream.
 * @throws {TrainingError} If checkpoint state cannot be converted to resumable parameters.
 * @example
 * ```ts
 * const candidate = createCandidateRun(parent, request, checkpoint);
 * ```
 * @internal
 */
function createCandidateRun(
	parent: QueuedRun,
	request: TrainingRequest,
	resume?: TuningCheckpoint
): QueuedRun {
	return {
		id: parent.id,
		request,
		signal: parent.signal,
		stream: new TrainingEventStream(),
		deferred: createDeferred<TrainingOutcome>(),
		finished: createDeferred<void>(),
		cancelled: false,
		started: true,
		settled: false,
		lastProgressAt: Number.NEGATIVE_INFINITY,
		resume: resume ? resumeStateFromResult(resume.result, resume.optimizerState) : undefined
	};
}

/** Flatten a portable iterative result into the next rung's parameter vector and history.
 * @param result - Previous fitted candidate checkpoint.
 * @returns Resume parameters, completed update count, and ordered loss history.
 * @throws {TrainingError} If the result's algorithm is not resumable.
 * @example
 * ```ts
 * const resume = resumeStateFromResult(checkpoint);
 * ```
 * @internal
 */
function resumeStateFromResult(
	result: FittedTrainingResult,
	optimizerState?: Readonly<Record<string, unknown>>
): TrainingResumeState {
	const savedOptimizer = optimizerState as InternalOptimizerState | undefined;
	if (result.algorithm === 'linear-regression' || result.algorithm === 'logistic-regression') {
		if (result.algorithm === 'logistic-regression') {
			const outputs =
				result.coefficients.shape.length > 1 ? result.coefficients.shape[0]! : 1;
			const columns = result.coefficients.shape.at(-1)!;
			const parameters = new Float64Array(outputs * (columns + 1));
			for (let output = 0; output < outputs; output += 1) {
				parameters.set(
					result.coefficients.data.subarray(output * columns, (output + 1) * columns),
					output * (columns + 1)
				);
				parameters[output * (columns + 1) + columns] =
					result.intercepts?.data[output] ?? result.intercept;
			}
			return {
				parameters,
				completedIterations: result.iterations,
				history: result.history,
				optimizerState: savedOptimizer
			};
		}
		const parameters = new Float64Array(result.coefficients.data.length + 1);
		parameters.set(result.coefficients.data);
		parameters[parameters.length - 1] = result.intercept;
		return {
			parameters,
			completedIterations: result.iterations,
			history: result.history,
			optimizerState: savedOptimizer
		};
	}
	if (result.algorithm === 'mlp-classifier' || result.algorithm === 'mlp-regressor') {
		const parameterCount = result.layers.reduce(
			(total, layer) => total + layer.weights.data.length + layer.biases.data.length,
			0
		);
		const parameters = new Float64Array(parameterCount);
		let offset = 0;
		for (const layer of result.layers) {
			parameters.set(layer.weights.data, offset);
			offset += layer.weights.data.length;
			parameters.set(layer.biases.data, offset);
			offset += layer.biases.data.length;
		}
		return {
			parameters,
			completedIterations: result.iterations,
			history: result.history,
			optimizerState: savedOptimizer
		};
	}
	if (result.algorithm === 'polynomial-regression') {
		const linearState = result.modelState.linearState as
			| {
					readonly weights?: readonly number[];
					readonly bias?: number;
					readonly history?: readonly { iteration: number; loss: number }[];
			  }
			| undefined;
		if (
			!linearState ||
			!Array.isArray(linearState.weights) ||
			typeof linearState.bias !== 'number'
		)
			throw new TrainingError(
				'invalid-request',
				'PolynomialRegression checkpoint state is invalid.'
			);
		const parameters = new Float64Array(linearState.weights.length + 1);
		parameters.set(linearState.weights);
		parameters[parameters.length - 1] = linearState.bias;
		return {
			parameters,
			completedIterations: result.iterations,
			history: linearState.history ?? [],
			optimizerState: savedOptimizer
		};
	}
	throw new TrainingError(
		'invalid-request',
		'This estimator does not provide resumable weights.'
	);
}

/** Create a zero-copy view over a contiguous range of rows.
 * @param data - Packed dataset backing the view.
 * @param rowOffset - First source row to include.
 * @param rows - Number of rows in the view.
 * @param columns - Feature count per row.
 * @param targetCount - Target count per row.
 * @returns Feature and target subarrays without copying their storage.
 * @throws This helper does not throw for valid offsets and dimensions.
 * @example
 * ```ts
 * const validation = packedView(data, 80, 20, 4, 1);
 * ```
 * @internal
 */
function packedView(
	data: PackedTrainingData,
	rowOffset: number,
	rows: number,
	columns: number,
	targetCount: number
): PackedTrainingData {
	return {
		features: data.features.subarray(rowOffset * columns, (rowOffset + rows) * columns),
		targets: data.targets?.subarray(rowOffset * targetCount, (rowOffset + rows) * targetCount),
		shared: data.shared
	};
}

interface InnerFoldData {
	readonly training: PackedTrainingData;
	readonly validation: PackedTrainingData;
}

/** Gather one inner fold into temporary contiguous arrays for an ordinary estimator fit.
 * @param data - Full packed outer-training dataset.
 * @param assignments - Fold ID for each row in `data`.
 * @param foldCount - Number of folds.
 * @param foldIndex - Fold held out for validation.
 * @param columns - Feature values per row.
 * @param targetCount - Target values per row.
 * @returns Training and validation arrays for one inner fold.
 * @throws {TrainingError} If the fold assignment cannot produce non-empty partitions.
 * @example
 * ```ts
 * const split = selectInnerFold(data, foldAssignments, 3, 1, 4, 1);
 * ```
 * @internal
 */
function selectInnerFold(
	data: PackedTrainingData,
	assignments: Uint32Array,
	foldCount: number,
	foldIndex: number,
	columns: number,
	targetCount: number
): InnerFoldData {
	const validationIndices = new Int32Array(assignments.length);
	const trainingIndices = new Int32Array(assignments.length);
	let validationRows = 0;
	let trainingRows = 0;
	for (let row = 0; row < assignments.length; row += 1) {
		const assignment = assignments[row]!;
		if (assignment >= foldCount)
			throw invalid('An inner fold assignment is outside the configured fold range.');
		if (assignment === foldIndex) validationIndices[validationRows++] = row;
		else trainingIndices[trainingRows++] = row;
	}
	if (validationRows === 0 || trainingRows === 0)
		throw invalid('Every inner fold must have non-empty training and validation rows.');
	return {
		training: {
			features: gatherRows(
				data.features,
				assignments.length,
				columns,
				trainingIndices.subarray(0, trainingRows)
			),
			targets: data.targets
				? gatherRows(
						data.targets,
						assignments.length,
						targetCount,
						trainingIndices.subarray(0, trainingRows)
					)
				: undefined,
			shared: false
		},
		validation: {
			features: gatherRows(
				data.features,
				assignments.length,
				columns,
				validationIndices.subarray(0, validationRows)
			),
			targets: data.targets
				? gatherRows(
						data.targets,
						assignments.length,
						targetCount,
						validationIndices.subarray(0, validationRows)
					)
				: undefined,
			shared: false
		}
	};
}

/** Copy selected row indices from a row-major matrix using the numeric backend's gather kernel.
 * @param values - Row-major source matrix.
 * @param rows - Source row count.
 * @param columns - Values per row.
 * @param indices - Zero-based rows to copy, in output order.
 * @returns An owned contiguous Float64Array.
 * @throws {TrainingError} If dimensions or selected rows are invalid.
 * @example
 * ```ts
 * const selected = gatherRows(values, 5, 2, new Int32Array([0, 3]));
 * ```
 * @internal
 */
function gatherRows(
	values: Float64Array,
	rows: number,
	columns: number,
	indices: Int32Array
): Float64Array {
	const source = array(values) as NDArrayCore;
	const matrix = reshape(source, [rows, columns]) as NDArrayCore;
	const indexTensor = array(indices, 'int32') as NDArrayCore;
	let selected: NDArrayCore | undefined;
	try {
		selected = take(matrix, indexTensor, 0) as NDArrayCore;
		return selected.data.slice() as Float64Array;
	} finally {
		const seen = new Set<object>();
		if (selected) disposeTree(selected, seen);
		disposeTree(indexTensor, seen);
		disposeTree(matrix, seen);
		disposeTree(source, seen);
	}
}

/** Drop temporary references after one fold fit and score has completed.
 * @param fold - Temporary feature and target matrices.
 * @returns Nothing.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * disposeFoldData(fold);
 * ```
 * @internal
 */
function disposeFoldData(fold: InnerFoldData): void {
	const seen = new Set<object>();
	disposeTree(fold.training.features, seen);
	disposeTree(fold.training.targets, seen);
	disposeTree(fold.validation.features, seen);
	disposeTree(fold.validation.targets, seen);
}

/** Provide the unused batch source on candidate metadata after the parent data is packed.
 * @returns An empty asynchronous batch iterable.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const batches = emptyBatches();
 * ```
 * @internal
 */
function emptyBatches(): AsyncIterable<import('./types').TrainingBatch> {
	return (async function* () {})();
}

/** Evaluate one fitted portable candidate against validation data inside the orchestrator worker.
 * @param request - Candidate estimator request and options.
 * @param result - Portable state returned from its compute workers.
 * @param training - Training view used for PCA scaling statistics.
 * @param validation - Held-out rows used for the score.
 * @param scoring - Built-in metric selected by the caller.
 * @returns The scalar score or binary probability samples needed for cutoff selection.
 * @throws {TrainingError} If the scorer, estimator output, or numeric result is invalid.
 * @example
 * ```ts
 * const score = await scoreCandidate(request, result, training, validation, 'r2');
 * ```
 * @internal
 */
async function scoreCandidate(
	request: NonTuningTrainingRequest,
	result: FittedTrainingResult,
	training: PackedTrainingData,
	validation: PackedTrainingData,
	scoring: HyperparameterTuningTrainingRequest['scoring'],
	thresholdTuning?: HyperparameterTuningTrainingRequest['thresholdTuning'],
	trialMetrics?: HyperparameterTuningTrainingRequest['trialMetrics']
): Promise<{
	readonly score: number;
	readonly thresholdSamples?: BinaryThresholdSamples;
	readonly metrics?: TuningEvaluation['metrics'];
	readonly pooled?: TuningEvaluation['pooled'];
}> {
	scoring = canonicalScoring(scoring);
	const rows = validation.features.length / request.data.featureCount;
	const temporaries: unknown[] = [];
	const track = <T>(value: T): T => {
		temporaries.push(value);
		return value;
	};
	const featureStorage = track(array(validation.features));
	const features = track(reshape(featureStorage, [rows, request.data.featureCount]));
	let model: unknown;
	try {
		if (request.algorithm !== 'pca')
			model = await hydrateTrainingResult(request as never, result as never);
		if (
			SCORER_DEFINITIONS[scoring].task === 'classification' ||
			SCORER_DEFINITIONS[scoring].task === 'binary'
		) {
			if (request.algorithm === 'logistic-regression' && request.options?.multiLabel) {
				const labels = (request.classLabels ?? [0, 1]) as readonly ClassificationLabel[];
				if (!trialMetrics && !['roc-auc', 'average-precision'].includes(scoring)) {
					const width = labels.length,
						counts = new Uint32Array(width * 4),
						needsProbability = scoring === 'log-loss' || scoring === 'brier-score';
					let correct = 0,
						total = 0;
					for (let start = 0; start < rows; start += 4096) {
						const count = Math.min(4096, rows - start),
							state = createClassificationExtraction(
								model as never,
								{
									values: validation.features.subarray(
										start * request.data.featureCount,
										(start + count) * request.data.featureCount
									),
									rows: count,
									columns: request.data.featureCount
								},
								undefined,
								{ probabilities: needsProbability, decisionScores: false }
							);
						extractClassificationStep(state, 0);
						const predicted = state.predictions as Uint8Array;
						for (let row = 0; row < count; row++) {
							let match = true;
							for (let c = 0; c < width; c++) {
								const truth = validation.targets![(start + row) * width + c]!,
									pred = predicted[row * width + c]!;
								if (pred !== truth) match = false;
								counts[c * 4 + (truth ? (pred ? 0 : 2) : pred ? 1 : 3)]!++;
								if (needsProbability) {
									const p = state.probabilities![row * width + c]!,
										clipped = Math.max(1e-15, Math.min(1 - 1e-15, p));
									total +=
										scoring === 'log-loss'
											? -(
													truth * Math.log(clipped) +
													(1 - truth) * Math.log(1 - clipped)
												)
											: (p - truth) ** 2;
								}
							}
							if (match) correct++;
						}
					}
					if (scoring === 'accuracy') return { score: correct / rows };
					if (needsProbability) return { score: total / (rows * width) };
					const ratio = (a: number, b: number) => (b ? a / b : 0);
					for (let c = 0; c < width; c++) {
						const tp = counts[c * 4]!,
							fp = counts[c * 4 + 1]!,
							fn = counts[c * 4 + 2]!,
							tn = counts[c * 4 + 3]!;
						total +=
							scoring === 'f1-macro'
								? ratio(2 * tp, 2 * tp + fp + fn)
								: scoring === 'precision-macro'
									? ratio(tp, tp + fp)
									: scoring === 'recall-macro'
										? ratio(tp, tp + fn)
										: ratio(
												tp * tn - fp * fn,
												Math.sqrt(
													(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
												)
											);
					}
					return { score: total / width };
				}
				const state = createClassificationExtraction(model as never, {
					values: validation.features,
					rows,
					columns: request.data.featureCount
				});
				for (let offset = 0; offset < rows;)
					offset = extractClassificationStep(state, offset);
				const truth = Uint8Array.from(validation.targets!),
					predicted = state.predictions as Uint8Array;
				const input = {
					task: 'multi-label' as const,
					classes: labels,
					yTrue: truth,
					yPred: predicted,
					probabilities: state.probabilities
				};
				const selection = evaluateClassificationInternal(
					input,
					scoring === 'roc-auc'
						? ['rocAuc']
						: scoring === 'average-precision'
							? ['averagePrecision']
							: []
				);
				const selected =
					selection[SCORER_DEFINITIONS[scoring].field as keyof typeof selection];
				const score =
					typeof selected === 'number'
						? selected
						: selected &&
							  typeof selected === 'object' &&
							  'available' in selected &&
							  selected.available &&
							  typeof selected.value === 'number'
							? selected.value
							: undefined;
				if (score === undefined)
					throw new TrainingError(
						'numerical-failure',
						`${scoring}: ${selected && typeof selected === 'object' && 'reason' in selected ? selected.reason : 'unavailable'}`
					);
				if (!trialMetrics) return { score };
				const report = evaluateClassification({
					...input,
					completeMetrics: trialMetrics.completeMetrics
				});
				return {
					score,
					metrics: report,
					pooled: {
						task: 'multi-label',
						classes: labels,
						truth,
						predicted,
						probabilities: state.probabilities
					}
				};
			}
			const labels = classLabelsFor(request) as readonly ClassificationLabel[];
			const countScorers = [
				'accuracy',
				'f1',
				'precision',
				'recall',
				'true-negative-rate',
				'false-positive-rate',
				'false-negative-rate',
				'f1-macro',
				'precision-macro',
				'recall-macro',
				'matthews-correlation'
			];
			if (!trialMetrics && !thresholdTuning && countScorers.includes(scoring)) {
				const macro = scoring.endsWith('-macro') || scoring === 'matthews-correlation';
				const width = macro ? labels.length : scoring === 'accuracy' ? 0 : 1;
				const truthCount = new Float64Array(width),
					predictedCount = new Float64Array(width),
					hits = new Float64Array(width);
				const labelIndices = macro
					? new Map(labels.map((label, i) => [label, i]))
					: undefined;
				const positive = labels[1];
				let correct = 0;
				for (let start = 0; start < rows; start += 4096) {
					const count = Math.min(4096, rows - start);
					const extracted = createClassificationExtraction(
						model as never,
						{
							values: validation.features.subarray(
								start * request.data.featureCount,
								(start + count) * request.data.featureCount
							),
							rows: count,
							columns: request.data.featureCount
						},
						undefined,
						{ probabilities: false, decisionScores: false }
					);
					if (extracted.multiLabel)
						throw invalid('Multi-label tuning is not supported by this scorer.');
					extractClassificationStep(extracted, 0);
					const predicted = extracted.predictions as ClassificationLabel[];
					for (let i = 0; i < count; i++) {
						const encoded = validation.targets![start + i]!,
							actual = labels[encoded]!,
							prediction = predicted[i]!;
						if (actual === prediction) correct++;
						if (macro) {
							const p = labelIndices!.get(prediction);
							if (p === undefined) throw invalid('Unknown predicted label.');
							truthCount[encoded]!++;
							predictedCount[p]!++;
							if (encoded === p) hits[p]!++;
						} else if (width) {
							const a = actual === positive,
								p = prediction === positive;
							if (a) truthCount[0]!++;
							if (p) predictedCount[0]!++;
							if (a && p) hits[0]!++;
						}
					}
				}
				if (scoring === 'accuracy') return { score: correct / rows };
				const ratio = (a: number, b: number) => (b ? a / b : 0);
				if (scoring === 'matthews-correlation') {
					let dot = 0,
						a = 0,
						p = 0;
					for (let c = 0; c < width; c++) {
						dot += truthCount[c]! * predictedCount[c]!;
						a += truthCount[c]! ** 2;
						p += predictedCount[c]! ** 2;
					}
					return {
						score: ratio(
							correct * rows - dot,
							Math.sqrt((rows * rows - a) * (rows * rows - p))
						)
					};
				}
				let value = 0;
				for (let c = 0; c < width; c++) {
					const tp = hits[c]!,
						fp = predictedCount[c]! - tp,
						fn = truthCount[c]! - tp,
						tn = rows - tp - fp - fn;
					value += scoring.startsWith('f1')
						? ratio(2 * tp, 2 * tp + fp + fn)
						: scoring.startsWith('precision')
							? ratio(tp, tp + fp)
							: scoring.startsWith('recall')
								? ratio(tp, tp + fn)
								: scoring === 'true-negative-rate'
									? ratio(tn, tn + fp)
									: scoring === 'false-positive-rate'
										? ratio(fp, fp + tn)
										: ratio(fn, fn + tp);
				}
				return { score: value / width };
			}
			if (
				!trialMetrics &&
				!thresholdTuning &&
				(scoring === 'log-loss' || scoring === 'brier-score')
			) {
				let total = 0;
				for (let start = 0; start < rows; start += 4096) {
					const count = Math.min(4096, rows - start);
					const extracted = createClassificationExtraction(
						model as never,
						{
							values: validation.features.subarray(
								start * request.data.featureCount,
								(start + count) * request.data.featureCount
							),
							rows: count,
							columns: request.data.featureCount
						},
						undefined,
						{ decisionScores: false }
					);
					if (extracted.multiLabel || !extracted.probabilities)
						throw invalid('probabilities-unavailable');
					extractClassificationStep(extracted, 0);
					const width = extracted.classes.length,
						positive = extracted.classes.indexOf(labels[1]!);
					for (let row = 0; row < count; row++) {
						const encoded = validation.targets![start + row]!,
							column = extracted.classes.indexOf(labels[encoded]!);
						if (column < 0)
							throw new TrainingError(
								'numerical-failure',
								'unseen-validation-labels'
							);
						const probability = extracted.probabilities[row * width + column]!;
						if (scoring === 'log-loss')
							total -= Math.log(Math.max(1e-15, Math.min(1 - 1e-15, probability)));
						else if (labels.length === 2) {
							const p =
								positive < 0 ? 0 : extracted.probabilities[row * width + positive]!;
							total += (p - Number(encoded === 1)) ** 2;
						} else {
							let squares = 1 - 2 * probability;
							for (let c = 0; c < width; c++)
								squares += extracted.probabilities[row * width + c]! ** 2;
							total += squares;
						}
					}
				}
				return { score: total / rows };
			}
			const decoded = Array.from(validation.targets!, (encoded) => labels[encoded]!);
			if (thresholdTuning) {
				const positiveLabel = thresholdTuning.positiveLabel ?? labels[1]!;
				const dense = {
					values: validation.features,
					rows,
					columns: request.data.featureCount
				};
				const extracted = createClassificationExtraction(
					model as never,
					dense,
					positiveLabel
				);
				if (
					extracted.multiLabel ||
					extracted.classes.length !== 2 ||
					!extracted.probabilities
				)
					throw invalid('Threshold tuning requires a two-class fit with probabilities.');
				for (let offset = 0; offset < rows;)
					offset = extractClassificationStep(extracted, offset);
				const positiveIndex = extracted.classes.indexOf(positiveLabel);
				const probabilities = new Float64Array(rows);
				const positiveTargets = new Uint8Array(rows);
				for (let row = 0; row < rows; row += 1) {
					probabilities[row] = extracted.probabilities[row * 2 + positiveIndex]!;
					positiveTargets[row] = decoded[row] === positiveLabel ? 1 : 0;
				}
				if (!trialMetrics)
					return { score: 0, thresholdSamples: { probabilities, positiveTargets } };
				return {
					score: 0,
					thresholdSamples: { probabilities, positiveTargets },
					pooled: {
						task: 'classification',
						classes: labels,
						truth: decoded,
						predicted: extracted.predictions as ClassificationLabel[],
						probabilities: alignProbabilityColumns(
							extracted.probabilities,
							rows,
							extracted.classes,
							labels
						),
						decisionScores: extracted.decisionScores,
						probabilitySource: extracted.probabilitySource,
						unseenTruth: decoded.some((label) => !extracted.classes.includes(label))
					}
				};
			}
			const dense = { values: validation.features, rows, columns: request.data.featureCount };
			let extracted = createClassificationExtraction(model as never, dense);
			const positive = labels.length === 2 ? labels[1] : undefined;
			if (
				positive !== undefined &&
				extracted.classes.includes(positive) &&
				extracted.positiveLabel !== positive
			)
				extracted = createClassificationExtraction(model as never, dense, positive);
			for (let offset = 0; offset < rows;)
				offset = extractClassificationStep(extracted, offset);
			if (extracted.multiLabel)
				throw invalid('Multi-label tuning is not supported by this scorer.');
			const predicted = extracted.predictions as ClassificationLabel[];
			const aligned = extracted.probabilities
				? alignProbabilityColumns(extracted.probabilities, rows, extracted.classes, labels)
				: undefined;
			const unseenTruth = decoded.some((label) => !extracted.classes.includes(label));
			const score = selectSingleLabelScore({
				scoring,
				classes: labels,
				truth: decoded,
				predicted,
				probabilities: aligned,
				scores: extracted.decisionScores,
				positiveLabel: positive,
				unseenTruth
			});
			const captured = trialMetrics
				? captureTrialReport(() =>
						evaluateClassification({
							task: 'single-label',
							classes: extracted.classes,
							yTrue: decoded,
							yPred: predicted,
							probabilities: extracted.probabilities,
							probabilitySource: extracted.probabilitySource,
							binaryDecisionScores: extracted.decisionScores,
							positiveLabel: extracted.positiveLabel,
							completeMetrics: trialMetrics.completeMetrics
						})
					)
				: undefined;
			const report = captured?.report,
				metricsError = captured?.error;
			return {
				score,
				...(report ? { metrics: report } : {}),
				...(metricsError === undefined ? {} : { metricsError }),
				...(trialMetrics
					? {
							pooled: {
								task: 'classification' as const,
								classes: labels,
								truth: decoded,
								predicted,
								probabilities: aligned,
								decisionScores: extracted.decisionScores,
								probabilitySource: extracted.probabilitySource,
								unseenTruth
							}
						}
					: {})
			};
		}
		if (SCORER_DEFINITIONS[scoring].task === 'regression') {
			if (!trialMetrics && scoring !== 'median-absolute-error') {
				const m = request.data.targetCount,
					truth = validation.targets!,
					mean = new Float64Array(m),
					variance = new Float64Array(m),
					residual = new Float64Array(m),
					squared = new Float64Array(m),
					absolute = new Float64Array(m),
					maxima = new Float64Array(m),
					percentage = new Float64Array(m),
					logarithmic = new Float64Array(m),
					counts = new Uint32Array(m),
					constant = new Uint8Array(m).fill(1),
					exact = new Uint8Array(m).fill(1);
				if (
					(scoring === 'mean-squared-log-error' ||
						scoring === 'root-mean-squared-log-error') &&
					truth.some((value) => value < 0)
				)
					throw new TrainingError('numerical-failure', `${scoring}: negative-targets`);
				for (let row = 0; row < rows; row++)
					for (let c = 0; c < m; c++) {
						const value = truth[row * m + c]!;
						mean[c]! += value;
						if (value !== truth[c]) constant[c] = 0;
					}
				for (let c = 0; c < m; c++) mean[c]! /= rows;
				for (let start = 0; start < rows; start += 4096) {
					const count = Math.min(4096, rows - start),
						state = createRegressionExtraction(
							model as never,
							{
								values: validation.features.subarray(
									start * request.data.featureCount,
									(start + count) * request.data.featureCount
								),
								rows: count,
								columns: request.data.featureCount
							},
							m
						);
					extractRegressionStep(state, 0);
					for (let row = 0; row < count; row++)
						for (let c = 0; c < m; c++) {
							const actual = truth[(start + row) * m + c]!,
								predicted = state.predictions[row * m + c]!,
								delta = actual - predicted,
								magnitude = Math.abs(delta);
							residual[c]! += delta;
							squared[c]! += delta * delta;
							absolute[c]! += magnitude;
							maxima[c] = Math.max(maxima[c]!, magnitude);
							variance[c]! += (actual - mean[c]!) ** 2;
							if (actual !== predicted) exact[c] = 0;
							if (actual !== 0) {
								percentage[c]! += magnitude / Math.abs(actual);
								counts[c]!++;
							}
							if (actual >= 0)
								logarithmic[c]! +=
									(Math.log1p(actual) - Math.log1p(Math.max(0, predicted))) ** 2;
						}
				}
				let total = 0,
					defined = 0;
				for (let c = 0; c < m; c++) {
					if (scoring === 'mean-absolute-percentage-error' && !counts[c]) continue;
					const mse = squared[c]! / rows;
					const value =
						scoring === 'mean-squared-error'
							? mse
							: scoring === 'root-mean-squared-error'
								? Math.sqrt(mse)
								: scoring === 'mean-absolute-error'
									? absolute[c]! / rows
									: scoring === 'max-error'
										? maxima[c]!
										: scoring === 'mean-absolute-percentage-error'
											? percentage[c]! / counts[c]!
											: scoring === 'mean-squared-log-error'
												? logarithmic[c]! / rows
												: scoring === 'root-mean-squared-log-error'
													? Math.sqrt(logarithmic[c]! / rows)
													: constant[c] || variance[c] === 0
														? exact[c]
															? 1
															: 0
														: scoring === 'r2'
															? 1 - squared[c]! / variance[c]!
															: 1 -
																Math.max(
																	0,
																	squared[c]! -
																		residual[c]! ** 2 / rows
																) /
																	variance[c]!;
					total += value;
					defined++;
				}
				if (!defined)
					throw new TrainingError('numerical-failure', `${scoring}: all-targets-zero`);
				return { score: total / defined };
			}
			const state = createRegressionExtraction(
				model as never,
				{ values: validation.features, rows, columns: request.data.featureCount },
				request.data.targetCount
			);
			for (let offset = 0; offset < rows;) offset = extractRegressionStep(state, offset);
			const values = state.predictions;
			const adjustedR2 = adjustedR2FeatureCount(state);
			const report = evaluateRegressionInternal(
				{
					yTrue: validation.targets!,
					yPred: values,
					sampleCount: rows,
					outputCount: request.data.targetCount,
					adjustedR2FeatureCount: adjustedR2
				},
				scoring === 'median-absolute-error'
			);
			const field = SCORER_DEFINITIONS[scoring].field as keyof typeof report;
			const selected = report[field];
			const reportForCaller = trialMetrics
				? evaluateRegressionInternal({
						yTrue: validation.targets!,
						yPred: values,
						sampleCount: rows,
						outputCount: request.data.targetCount,
						adjustedR2FeatureCount: adjustedR2,
						completeMetrics: trialMetrics.completeMetrics
					})
				: undefined;
			const pooled = reportForCaller
				? {
						task: 'regression' as const,
						truth: validation.targets!.slice(),
						predicted: values,
						outputCount: request.data.targetCount,
						adjustedR2FeatureCount: adjustedR2
					}
				: undefined;
			if (typeof selected === 'number')
				return {
					score: selected,
					...(reportForCaller ? { metrics: reportForCaller, pooled } : {})
				};
			if (
				selected &&
				typeof selected === 'object' &&
				'available' in selected &&
				selected.available &&
				typeof selected.value === 'number'
			)
				return {
					score: selected.value,
					...(reportForCaller ? { metrics: reportForCaller, pooled } : {})
				};
			throw new TrainingError(
				'numerical-failure',
				`Scorer ${scoring} is unavailable${selected && typeof selected === 'object' && 'reason' in selected ? `: ${selected.reason}` : ''}.`
			);
		}
		if (scoring === 'validation-inertia') {
			if (result.algorithm !== 'k-means')
				throw invalid('validation-inertia requires k-means.');
			const predictor = model as {
				predict: (x: typeof features) => NumericTensorInput;
			};
			const labels = track(predictor.predict(features));
			return {
				score: validationInertia(
					validation.features,
					labels,
					result.clusterCenters.data,
					rows,
					request.data.featureCount
				)
			};
		}
		if (scoring === 'reconstruction-error') {
			if (result.algorithm !== 'pca') throw invalid('reconstruction-error requires PCA.');
			const options = (request as PCATrainingRequest).options ?? {};
			const center = options.center ?? true;
			const scale = options.scale ?? false;
			const meanVector = track(array(result.mean.data));
			const componentStorage = track(array(result.components.data));
			const components = track(reshape(componentStorage, [...result.components.shape]));
			let transformed = features;
			let standardDeviation: unknown;
			if (center) transformed = track(subtract(transformed, meanVector));
			if (scale) {
				standardDeviation = track(array(result.standardDeviation.data));
				transformed = track(divide(transformed, standardDeviation as never));
			}
			const transposedComponents = track(transpose(components));
			const projection = track(matmul(transformed, transposedComponents));
			let reconstruction = track(matmul(projection, components));
			if (scale && standardDeviation)
				reconstruction = track(multiply(reconstruction, standardDeviation as never));
			if (center) reconstruction = track(add(reconstruction, meanVector));
			const reconstructionError = track(subtract(features, reconstruction));
			const squaredError = track(square(reconstructionError));
			return { score: scalarNumber(tensorMean(squaredError as never)) };
		}
		throw invalid(`Unsupported tuning metric ${scoring}.`);
	} finally {
		const seen = new Set<object>();
		disposeTree(model, seen);
		for (const temporary of temporaries) disposeTree(temporary, seen);
	}
}

/** Convert a scalar or rank-zero numerical tensor into a JavaScript number.
 * @param value - Scalar result from a numerical reduction.
 * @returns Its numeric value.
 * @throws This conversion does not throw for valid numeric values.
 * @example
 * ```ts
 * const result = scalarNumber(0.5);
 * ```
 * @internal
 */
function scalarNumber(value: unknown): number {
	if (typeof value === 'number') return value;
	if (value && typeof value === 'object' && 'iget' in value)
		return Number((value as { iget(index: number): unknown }).iget(0));
	return Number(value);
}

/** Calculate normalized multiclass log loss from a probability tensor.
 * @param truth - Validation labels decoded from the request's label map.
 * @param labels - Declared label domain.
 * @param probabilities - Probability output from the fitted classifier.
 * @param probabilityLabels - Class ordering used by the classifier output columns.
 * @returns Mean negative log probability for the true classes.
 * @throws {TrainingError} If labels or probability tensor values are invalid.
 * @example
 * ```ts
 * const loss = classificationLogLoss(actual, labels, probabilities, model.classes_);
 * ```
 * @internal
 */
function classificationLogLoss(
	truth: readonly ClassificationLabel[],
	labels: readonly ClassificationLabel[],
	probabilities: NumericTensorInput,
	probabilityLabels: readonly ClassificationLabel[]
): number {
	const rows = truth.length;
	const columns = probabilities.ndim === 1 ? 1 : (probabilities.shape[1] ?? 0);
	if (probabilities.shape[0] !== rows || columns < 1)
		throw invalid('Classifier probability output has an invalid shape.');
	let loss = 0;
	for (let row = 0; row < rows; row += 1) {
		let rowSum = 0;
		for (let column = 0; column < columns; column += 1) {
			const value = Number(probabilities.iget(row * columns + column));
			if (!Number.isFinite(value) || value < 0)
				throw invalid('Classifier probabilities must be finite and non-negative.');
			rowSum += value;
		}
		if (columns > 1 && (!Number.isFinite(rowSum) || rowSum <= 0))
			throw invalid('Classifier probabilities must have a finite positive row sum.');
		const targetLabel = truth[row]!;
		if (!labels.includes(targetLabel))
			throw invalid('Validation labels are outside classLabels.');
		const classIndex = probabilityLabels.indexOf(targetLabel);
		if (classIndex < 0)
			throw invalid('Classifier probability labels do not match validation labels.');
		let probability = Number(
			probabilities.iget(row * columns + (columns === 1 ? 0 : classIndex))
		);
		if (columns > 1) probability /= rowSum;
		else if (classIndex === 0) probability = 1 - probability;
		loss -= Math.log(Math.max(1e-15, Math.min(1 - 1e-15, probability)));
	}
	return loss / Math.max(1, rows);
}

/** Calculate mean squared error or uniformly averaged coefficient of determination.
 * @param truth - Row-major validation target values.
 * @param predictions - Regressor output tensor.
 * @param rows - Number of validation examples.
 * @param columns - Target dimensions per example.
 * @param scoring - Regression metric to calculate.
 * @returns The requested scalar regression score.
 * @throws {TrainingError} If prediction and target shapes differ.
 * @example
 * ```ts
 * const mse = regressionScore(actual, predicted, 12, 1, 'mean-squared-error');
 * ```
 * @internal
 */
function regressionScore(
	truth: Float64Array,
	predictions: NumericTensorInput,
	rows: number,
	columns: number,
	scoring: 'r2' | 'mean-squared-error'
): number {
	if (predictions.size !== rows * columns)
		throw invalid('Regression prediction shape does not match validation targets.');
	if (scoring === 'mean-squared-error') {
		let squaredError = 0;
		for (let index = 0; index < truth.length; index += 1) {
			const delta = truth[index]! - Number(predictions.iget(index));
			squaredError += delta * delta;
		}
		return squaredError / truth.length;
	}
	let score = 0;
	for (let column = 0; column < columns; column += 1) {
		let mean = 0;
		for (let row = 0; row < rows; row += 1) mean += truth[row * columns + column]!;
		mean /= rows;
		let residual = 0;
		let total = 0;
		for (let row = 0; row < rows; row += 1) {
			const actual = truth[row * columns + column]!;
			const delta = actual - Number(predictions.iget(row * columns + column));
			residual += delta * delta;
			const centered = actual - mean;
			total += centered * centered;
		}
		score += total === 0 ? (residual === 0 ? 1 : 0) : 1 - residual / total;
	}
	return score / columns;
}

/** Calculate validation-set k-means inertia using stored centers and predicted labels.
 * @param features - Row-major validation features.
 * @param labels - Cluster index for each validation row.
 * @param centers - Row-major cluster center values.
 * @param rows - Number of validation examples.
 * @param columns - Feature count per row.
 * @returns Sum of squared distances to assigned centers.
 * @throws {TrainingError} If the model returns an invalid cluster index.
 * @example
 * ```ts
 * const inertia = validationInertia(features, labels, centers, 20, 3);
 * ```
 * @internal
 */
function validationInertia(
	features: Float64Array,
	labels: NumericTensorInput,
	centers: Float64Array,
	rows: number,
	columns: number
): number {
	let inertia = 0;
	for (let row = 0; row < rows; row += 1) {
		const label = Number(labels.iget(row));
		if (!Number.isInteger(label) || label < 0 || label * columns >= centers.length)
			throw invalid('KMeans returned an invalid validation cluster label.');
		for (let column = 0; column < columns; column += 1) {
			const delta = features[row * columns + column]! - centers[label * columns + column]!;
			inertia += delta * delta;
		}
	}
	return inertia;
}

/** Explicitly release disposable objects reachable from a candidate or score tensor.
 * @param value - Model, tensor, or nested model state to tear down.
 * @param seen - Identity set preventing duplicate disposal through aliased views.
 * @returns Nothing.
 * @throws This helper suppresses no resource teardown errors.
 * @example
 * ```ts
 * disposeTree(model);
 * ```
 * @internal
 */
export function disposeTree(value: unknown, seen = new Set<object>()): void {
	if (!value || typeof value !== 'object' || seen.has(value)) return;
	seen.add(value);
	if (ArrayBuffer.isView(value) || value instanceof ArrayBuffer) return;
	if ('flags' in value && 'base' in value) {
		const tensor = value as {
			readonly flags?: { readonly OWNDATA?: boolean };
			readonly base?: unknown;
		};
		if (tensor.flags?.OWNDATA === false) {
			disposeTree(tensor.base, seen);
			return;
		}
	}
	const candidate = value as { dispose?: unknown; free?: unknown };
	const teardown = typeof candidate.dispose === 'function' ? candidate.dispose : candidate.free;
	if (typeof teardown === 'function') {
		teardown.call(value);
		return;
	}
	for (const descriptor of Object.values(Object.getOwnPropertyDescriptors(value)))
		if ('value' in descriptor) disposeTree(descriptor.value, seen);
}

async function trainDecisionTree(
	run: QueuedRun,
	pool: WorkerPool,
	data: PackedTrainingData,
	shards: Shard[]
): Promise<TrainingResult> {
	const request = run.request;
	const classifier = request.algorithm === 'decision-tree-classifier';
	if (!classifier && request.algorithm !== 'decision-tree-regressor')
		throw invalid('Unsupported decision-tree request.');
	const columns = request.data.featureCount;
	const options = request.options ?? {};
	if (options.categoricalFeatures != null && !Array.isArray(options.categoricalFeatures))
		throw invalid('Source categoricalFeatures require preprocessing resolution.');
	const categoricalFeatures = [
		...((options.categoricalFeatures ?? []) as readonly number[])
	].sort((a, b) => a - b);
	const categoricalMask = categoricalFeatures.length ? new Uint8Array(columns) : undefined;
	if (categoricalMask)
		for (const column of categoricalFeatures) {
			categoricalMask[column] = 1;
			for (let row = 0; row < request.data.sampleCount; row++) {
				const code = data.features[row * columns + column]!;
				if (!Number.isInteger(code) || code < 0 || code > 255)
					throw invalid(`Invalid categorical code in input column ${column}.`);
			}
		}
	const classLabels = classifier
		? [
				...new Set(
					(request as Extract<TrainingRequest, { algorithm: 'decision-tree-classifier' }>)
						.classLabels
				)
			].sort(compareLabels)
		: [];
	const labelIndex = new Map(classLabels.map((label, index) => [label, index]));
	const targets = classifier
		? Float64Array.from(data.targets!, (encoded) => {
				const label = (
					request as Extract<TrainingRequest, { algorithm: 'decision-tree-classifier' }>
				).classLabels[encoded]!;
				return labelIndex.get(label)!;
			})
		: new Float64Array(data.targets!);
	const classCount = classLabels.length;
	const { minSamplesLeaf, minSamplesSplit } = resolveTreeMinimums(options, targets.length);
	const classCountsAtRoot = new Float64Array(classCount);
	if (classifier) for (const target of targets) classCountsAtRoot[target]!++;
	const configuredWeight =
		request.algorithm === 'decision-tree-classifier' ? request.options?.classWeight : null;
	const classWeights = classifier
		? resolveTreeClassWeights(configuredWeight, classLabels, classCountsAtRoot, targets.length)
		: new Float64Array();
	const rootWeight = classifier
		? weightedCountTotal(classWeightedCounts(classCountsAtRoot, classWeights))
		: targets.length;
	const weighted = classifier && classWeights.some((weight) => weight !== 1);
	const maxDepth = options.maxDepth ?? null;
	const minImpurityDecrease = options.minImpurityDecrease ?? 0;
	const criterion = classifier
		? ((
				options as Extract<
					TrainingRequest,
					{ algorithm: 'decision-tree-classifier' }
				>['options']
			)?.criterion ?? 'gini')
		: ((
				options as Extract<
					TrainingRequest,
					{ algorithm: 'decision-tree-regressor' }
				>['options']
			)?.criterion ?? 'squared_error');
	const splitWorkers = Math.min(shards.length, columns);
	let nodeCount = 0;
	let achievedDepth = 0;
	let leafCount = 0;
	let impurityDecrease = 0;
	let rootImpurity = 0;
	interface TreeNodeState {
		isLeaf: boolean;
		samples: number;
		impurity: number;
		prediction: string | number | boolean;
		classCounts?: number[];
		probabilities?: number[];
		featureIndex?: number;
		threshold?: number;
		leftCategories?: number[];
		left?: TreeNodeState;
		right?: TreeNodeState;
	}
	interface PendingSplit {
		node: TreeNodeState;
		leftFeatures: Float64Array;
		rightFeatures: Float64Array;
		leftTargets: Float64Array;
		rightTargets: Float64Array;
		depth: number;
		feature: number;
		threshold: number;
		leftCategories?: number[];
	}
	const frontier =
		options.maxLeafNodes != null ? new BestFirstFrontier<PendingSplit>() : undefined;
	const emitTree = (force = false) =>
		progress(
			run,
			'training',
			force ? 0.95 : Math.min(0.9, 0.15 + nodeCount / (2 * request.data.sampleCount)),
			nodeCount,
			force ? nodeCount : 2 * request.data.sampleCount,
			force,
			request.liveMetrics
				? () => ({
						treeDepth: achievedDepth,
						nodeCount,
						leafCount,
						...(Number.isFinite(impurityDecrease) ? { impurityDecrease } : {}),
						...(Number.isFinite(rootImpurity - impurityDecrease)
							? { weightedImpurity: rootImpurity - impurityDecrease }
							: {})
					})
				: undefined
		);

	const buildNode = async (
		features: Float64Array,
		nodeTargets: Float64Array,
		depth: number
	): Promise<TreeNodeState> => {
		throwIfCancelled(run);
		nodeCount += 1;
		achievedDepth = Math.max(achievedDepth, depth);
		const rows = nodeTargets.length;
		if (!classifier && criterion === 'poisson' && nodeTargets.some((target) => target < 0))
			throw invalid('Poisson tree targets must be non-negative.');
		const candidateTasks = Array.from({ length: splitWorkers }, (_, index) => ({
			kind: 'tree-split-candidates' as const,
			mode: classifier ? ('classification' as const) : ('regression' as const),
			features,
			targets: nodeTargets,
			rows,
			columns,
			featureStart: Math.floor((index * columns) / splitWorkers),
			featureEnd: Math.floor(((index + 1) * columns) / splitWorkers),
			classCount,
			criterion,
			minSamplesLeaf,
			...(weighted ? { classWeights } : {}),
			...(categoricalMask ? { categoricalMask } : {})
		}));
		const candidates = await pool.map(
			run.id,
			candidateTasks,
			classCount + (categoricalMask ? 14 : 6),
			undefined,
			depth
		);
		throwIfCancelled(run);
		const stats = candidates[0]!;
		if (depth === 0 && request.liveMetrics) rootImpurity = stats[classCount + 5]!;
		const classCounts = stats.subarray(0, classCount);
		const targetSum = stats[classCount]!;
		const targetSquareSum = stats[classCount + 1]!;
		let mean = rows > 0 ? targetSum / rows : 0;
		let runningMean = 0;
		let runningM2 = 0;
		let targetCount = 0;
		if (!classifier) {
			for (const target of nodeTargets) {
				targetCount += 1;
				const difference = target - runningMean;
				runningMean += difference / targetCount;
				runningM2 += difference * (target - runningMean);
			}
		}
		let prediction: string | number | boolean =
			!classifier && criterion === 'absolute_error' ? medianValue(nodeTargets) : mean;
		let probabilities: number[] | undefined;
		let nodeClassCounts: number[] | undefined;
		let impurity = 0;
		let isPure = false;
		if (classifier) {
			let majority = 0;
			let nonzeroClasses = 0;
			const weightedCounts = classWeightedCounts(classCounts, classWeights);
			const weightedTotal = weightedCountTotal(weightedCounts);
			for (let index = 0; index < classCount; index += 1) {
				if (classCounts[index]! > 0) nonzeroClasses += 1;
				if (weightedCounts[index]! > weightedCounts[majority]!) majority = index;
			}
			prediction = classLabels[majority]!;
			probabilities = Array.from(weightedCounts, (count) => count / weightedTotal);
			nodeClassCounts = Array.from(classCounts);
			impurity = nodeImpurity(
				weightedCounts,
				weightedTotal,
				criterion as 'gini' | 'entropy' | 'log_loss'
			);
			isPure = nonzeroClasses <= 1;
			mean = 0;
		} else {
			isPure = runningM2 === 0;
			impurity = regressorNodeImpurity(
				nodeTargets,
				criterion as 'squared_error' | 'friedman_mse' | 'absolute_error' | 'poisson'
			);
		}
		emitTree();
		if (isPure || (maxDepth !== null && depth >= maxDepth) || rows < minSamplesSplit) {
			if (request.liveMetrics) leafCount++;
			emitTree();
			return classifier
				? {
						isLeaf: true,
						samples: rows,
						classCounts: nodeClassCounts,
						impurity,
						prediction,
						probabilities
					}
				: { isLeaf: true, samples: rows, impurity, prediction };
		}
		let best: { gain: number; feature: number; threshold: number; leftCategories?: number[] } =
			{
				gain: -1,
				feature: -1,
				threshold: 0
			};
		for (const candidate of candidates) {
			const gain = candidate[classCount + 2]!;
			const feature = candidate[classCount + 3]!;
			const threshold = candidate[classCount + 4]!;
			if (
				gain > best.gain ||
				(gain === best.gain &&
					feature >= 0 &&
					(feature < best.feature ||
						(feature === best.feature && threshold < best.threshold)))
			)
				best = {
					gain,
					feature,
					threshold,
					...(categoricalMask?.[feature]
						? {
								leftCategories: Array.from(
									decodeCategoryBitset(candidate, classCount + 6)
								)
							}
						: {})
				};
		}
		if (best.feature < 0 || best.gain < minImpurityDecrease) {
			if (request.liveMetrics) leafCount++;
			emitTree();
			return classifier
				? {
						isLeaf: true,
						samples: rows,
						classCounts: nodeClassCounts,
						impurity,
						prediction,
						probabilities
					}
				: { isLeaf: true, samples: rows, impurity, prediction };
		}
		let leftCount = 0;
		for (let row = 0; row < rows; row += 1)
			if (
				best.leftCategories
					? routeCategorical(features[row * columns + best.feature]!, best.leftCategories)
					: features[row * columns + best.feature]! <= best.threshold
			)
				leftCount += 1;
		const rightCount = rows - leftCount;
		if (leftCount < minSamplesLeaf || rightCount < minSamplesLeaf) {
			if (request.liveMetrics) leafCount++;
			emitTree();
			return classifier
				? {
						isLeaf: true,
						samples: rows,
						classCounts: nodeClassCounts,
						impurity,
						prediction,
						probabilities
					}
				: { isLeaf: true, samples: rows, impurity, prediction };
		}
		const leftFeatures = share(new Float64Array(leftCount * columns), data.shared);
		const rightFeatures = share(new Float64Array(rightCount * columns), data.shared);
		const leftTargets = share(new Float64Array(leftCount), data.shared);
		const rightTargets = share(new Float64Array(rightCount), data.shared);
		let leftRow = 0;
		let rightRow = 0;
		for (let row = 0; row < rows; row += 1) {
			const left = best.leftCategories
				? routeCategorical(features[row * columns + best.feature]!, best.leftCategories)
				: features[row * columns + best.feature]! <= best.threshold;
			const featureOffset = row * columns;
			if (left) {
				leftFeatures.set(
					features.subarray(featureOffset, featureOffset + columns),
					leftRow * columns
				);
				leftTargets[leftRow++] = nodeTargets[row]!;
			} else {
				rightFeatures.set(
					features.subarray(featureOffset, featureOffset + columns),
					rightRow * columns
				);
				rightTargets[rightRow++] = nodeTargets[row]!;
			}
		}
		if (frontier) {
			const node: TreeNodeState = classifier
				? {
						isLeaf: true,
						samples: rows,
						classCounts: nodeClassCounts,
						impurity,
						prediction,
						probabilities
					}
				: { isLeaf: true, samples: rows, impurity, prediction };
			const nodeWeight = classifier
				? weightedCountTotal(classWeightedCounts(classCounts, classWeights))
				: rows;
			frontier.push({
				priority: (nodeWeight / rootWeight) * best.gain,
				sequence: nodeCount,
				value: {
					node,
					leftFeatures,
					rightFeatures,
					leftTargets,
					rightTargets,
					depth,
					feature: best.feature,
					threshold: best.threshold,
					...(best.leftCategories ? { leftCategories: best.leftCategories } : {})
				}
			});
			if (request.liveMetrics) leafCount++;
			emitTree();
			return node;
		}
		if (request.liveMetrics)
			impurityDecrease +=
				((classifier
					? weightedCountTotal(classWeightedCounts(classCounts, classWeights))
					: rows) /
					rootWeight) *
				best.gain;
		emitTree();
		const left = await buildNode(leftFeatures, leftTargets, depth + 1);
		const right = await buildNode(rightFeatures, rightTargets, depth + 1);
		return classifier
			? {
					isLeaf: false,
					samples: rows,
					classCounts: nodeClassCounts,
					impurity,
					featureIndex: best.feature,
					...(best.leftCategories
						? { leftCategories: best.leftCategories }
						: { threshold: best.threshold }),
					prediction,
					probabilities,
					left,
					right
				}
			: {
					isLeaf: false,
					samples: rows,
					impurity,
					featureIndex: best.feature,
					...(best.leftCategories
						? { leftCategories: best.leftCategories }
						: { threshold: best.threshold }),
					prediction,
					left,
					right
				};
	};

	const root = await buildNode(data.features, targets, 0);
	if (frontier) {
		let leaves = 1;
		while (leaves < options.maxLeafNodes!) {
			const pending = frontier.pop();
			if (!pending) break;
			const item = pending.value;
			item.node.isLeaf = false;
			item.node.featureIndex = item.feature;
			if (item.leftCategories) item.node.leftCategories = item.leftCategories;
			else item.node.threshold = item.threshold;
			if (request.liveMetrics) {
				leafCount--;
				impurityDecrease += pending.priority;
			}
			item.node.left = await buildNode(item.leftFeatures, item.leftTargets, item.depth + 1);
			item.node.right = await buildNode(
				item.rightFeatures,
				item.rightTargets,
				item.depth + 1
			);
			leaves++;
		}
	}
	let finalNodes = nodeCount;
	let finalDepth = achievedDepth;
	if ((options.ccpAlpha ?? 0) > 0) {
		const nodes: TreeNodeState[] = [];
		const table: PruningNode[] = [];
		const visit = (node: TreeNodeState): number => {
			const index = nodes.length;
			nodes.push(node);
			const weight = classifier
				? weightedCountTotal(classWeightedCounts(node.classCounts!, classWeights))
				: node.samples;
			table.push({ left: -1, right: -1, weight, impurity: node.impurity, payload: index });
			if (!node.isLeaf) {
				table[index]!.left = visit(node.left!);
				table[index]!.right = visit(node.right!);
			}
			return index;
		};
		visit(root);
		const pruned = pruneToAlpha(table, options.ccpAlpha!);
		for (let index = 0; index < pruned.length; index++) {
			if (pruned[index]!.removed || table[index]!.left < 0 || pruned[index]!.left >= 0)
				continue;
			const node = nodes[index]!;
			node.isLeaf = true;
			delete node.featureIndex;
			delete node.threshold;
			delete node.leftCategories;
			delete node.left;
			delete node.right;
		}
		finalNodes = 0;
		finalDepth = 0;
		const count = (node: TreeNodeState, depth: number): void => {
			finalNodes++;
			finalDepth = Math.max(finalDepth, depth);
			if (!node.isLeaf) {
				count(node.left!, depth + 1);
				count(node.right!, depth + 1);
			}
		};
		count(root, 0);
	}
	const modelState = classifier
		? {
				params: options,
				classes: classLabels,
				nFeatures: columns,
				depth: finalDepth,
				nodes: finalNodes,
				...(categoricalFeatures.length ? { categoricalFeatures } : {}),
				...(configuredWeight != null ? { classWeights: Array.from(classWeights) } : {}),
				root
			}
		: {
				params: options,
				nFeatures: columns,
				depth: finalDepth,
				nodes: finalNodes,
				...(categoricalFeatures.length ? { categoricalFeatures } : {}),
				root
			};
	emitTree(true);
	return {
		algorithm: request.algorithm,
		iterations: nodeCount,
		modelState
	};
}

async function trainKNeighbors(
	run: QueuedRun,
	pool: WorkerPool,
	data: PackedTrainingData,
	shards: Shard[]
): Promise<TrainingResult> {
	const request = run.request;
	if (
		request.algorithm !== 'k-neighbors-classifier' &&
		request.algorithm !== 'k-neighbors-regressor'
	)
		throw invalid('Unsupported k-neighbors request.');
	const columns = request.data.featureCount;
	const tasks = shards.map((shard) => ({
		kind: 'knn-prepare' as const,
		features: featureShard(data.features, shard, columns),
		targets: targetShard(data.targets!, shard, 1),
		rows: shard.rows,
		columns
	}));
	const partials = await pool.map(
		run.id,
		tasks,
		0,
		(index) => shards[index]!.rows * (columns + 1),
		0
	);
	throwIfCancelled(run);
	const points: number[][] = [];
	const values: number[] = [];
	for (let shardIndex = 0; shardIndex < partials.length; shardIndex += 1) {
		const partial = partials[shardIndex]!;
		const rows = shards[shardIndex]!.rows;
		const featureLength = rows * columns;
		for (let row = 0; row < rows; row += 1) {
			const offset = row * columns;
			points.push(Array.from(partial.subarray(offset, offset + columns)));
			values.push(partial[featureLength + row]!);
		}
	}
	const algorithm = request.options?.algorithm ?? 'brute';
	const leafSize = request.options?.leafSize ?? 30;
	const params = { ...request.options, algorithm, leafSize };
	let runtimeIndex:
		import('../models/distance-based/neighbor-index').RuntimeNeighborIndexState | undefined;
	if (algorithm !== 'brute') {
		const layout = neighborIndexLayout(request.data.sampleCount, columns, leafSize, algorithm);
		const packedIndex = await pool.execute(
			run.id,
			{
				kind: 'knn-build-index',
				features: data.features,
				rows: request.data.sampleCount,
				columns,
				algorithm,
				leafSize,
				metric: request.options?.metric ?? 'minkowski',
				p: request.options?.p ?? 2,
				liveMetrics: request.liveMetrics === true
			},
			layout.length,
			0,
			(update) =>
				progress(
					run,
					'training',
					0.2 + (0.75 * update.completed) / update.total,
					update.completed,
					update.total,
					update.force ?? false,
					update.metrics
				)
		);
		runtimeIndex = unpackNeighborIndex(
			packedIndex,
			request.data.sampleCount,
			columns,
			algorithm,
			leafSize
		);
	}
	let modelState: Record<string, unknown>;
	if (request.algorithm === 'k-neighbors-classifier') {
		const trainLabels = values.map((index) => request.classLabels[index]!);
		const classes = [...new Set(trainLabels)].sort(compareLabels);
		modelState = {
			params,
			...(runtimeIndex ? { index: compactNeighborIndex(runtimeIndex), runtimeIndex } : {}),
			classes,
			trainPoints: points,
			trainLabels,
			nFeatures: columns
		};
	} else {
		modelState = {
			params,
			...(runtimeIndex ? { index: compactNeighborIndex(runtimeIndex), runtimeIndex } : {}),
			trainPoints: points,
			trainTargets: values,
			nFeatures: columns
		};
	}
	if (algorithm === 'brute') progress(run, 'training', 0.95, shards.length, shards.length, true);
	return {
		algorithm: request.algorithm,
		iterations: 1,
		modelState
	};
}

async function trainPolynomial(
	run: QueuedRun,
	pool: WorkerPool,
	data: PackedTrainingData,
	shards: Shard[]
): Promise<TrainingResult> {
	if (run.request.algorithm !== 'polynomial-regression')
		throw invalid('Unsupported polynomial request.');
	const request = run.request;
	const options = request.options ?? {};
	const expandedColumns = polynomialFeatureCount(
		request.data.featureCount,
		options.degree ?? 2,
		options.interactionOnly ?? false,
		options.includeBias ?? false
	);
	if (!Number.isSafeInteger(request.data.sampleCount * expandedColumns))
		throw invalid('The expanded polynomial tensor is too large.');
	const tasks = shards.map((shard) => ({
		kind: 'polynomial-expand' as const,
		features: featureShard(data.features, shard, request.data.featureCount),
		rows: shard.rows,
		columns: request.data.featureCount,
		options: options as Record<string, unknown>
	}));
	let expandedRows = 0;
	progress(run, 'training', 0.15, 0, request.data.sampleCount, true);
	const partials = await Promise.all(
		tasks.map((task, index) =>
			pool.execute(run.id, task, shards[index]!.rows * expandedColumns, 0).then((value) => {
				expandedRows += shards[index]!.rows;
				progress(
					run,
					'training',
					0.15,
					expandedRows,
					request.data.sampleCount,
					expandedRows === request.data.sampleCount
				);
				return value;
			})
		)
	);
	throwIfCancelled(run);
	const expanded = share(
		new Float64Array(request.data.sampleCount * expandedColumns),
		data.shared
	);
	for (let index = 0; index < partials.length; index += 1)
		expanded.set(partials[index]!, shards[index]!.start * expandedColumns);
	const linearOptions = {
		...options,
		fitIntercept: options.fitIntercept ?? !options.includeBias,
		unregularizedFeatures: options.includeBias ? [0] : []
	} as NonNullable<Extract<TrainingRequest, { algorithm: 'linear-regression' }>['options']>;
	const linearRequest = {
		algorithm: 'linear-regression' as const,
		liveMetrics: request.liveMetrics,
		options: linearOptions,
		data: { ...request.data, featureCount: expandedColumns, targetCount: 1 }
	};
	const linearRun: QueuedRun = { ...run, request: linearRequest };
	const linearResult = await trainLinear(
		linearRun,
		pool,
		{ ...data, features: expanded },
		shards
	);
	run.optimizerState = linearRun.optimizerState;
	if (!('coefficients' in linearResult))
		throw new TrainingError(
			'worker-protocol-error',
			'Polynomial reduction returned an unexpected result.'
		);
	return {
		algorithm: 'polynomial-regression',
		iterations: linearResult.iterations,
		modelState: {
			params: options,
			inputFeatures: request.data.featureCount,
			outputFeatures: expandedColumns,
			linearState: {
				params: linearOptions,
				weights: Array.from(linearResult.coefficients.data),
				bias: linearResult.intercept,
				history: linearResult.history
			}
		}
	};
}

function polynomialFeatureCount(
	features: number,
	degree: number,
	interactionOnly: boolean,
	includeBias: boolean
): number {
	let total = includeBias ? 1 : 0;
	for (let current = 1; current <= degree; current += 1)
		total += interactionOnly
			? binomial(features, current)
			: binomial(features + current - 1, current);
	return total;
}

function binomial(n: number, k: number): number {
	if (k < 0 || k > n) return 0;
	let result = 1;
	for (let index = 1; index <= Math.min(k, n - k); index += 1)
		result = (result * (n - index + 1)) / index;
	return result;
}

async function trainNaiveBayes(
	run: QueuedRun,
	pool: WorkerPool,
	data: PackedTrainingData,
	shards: Shard[]
): Promise<TrainingResult> {
	const request = run.request;
	if (
		request.algorithm !== 'gaussian-nb' &&
		request.algorithm !== 'multinomial-nb' &&
		request.algorithm !== 'bernoulli-nb'
	)
		throw invalid('Unsupported Naive Bayes request.');
	const encodedTargets = data.targets!;
	const observed = [...new Set(Array.from(encodedTargets, (value) => Number(value)))];
	if (observed.length < 2)
		throw invalid(`${request.algorithm} requires at least two observed classes.`);
	const axis = request.classLabels;
	const classes = observedClassAxis(axis, observed);
	const effectivePrior = effectivePriorOption(request.algorithm, request.options);
	let resolvedPrior: Float64Array | null;
	try {
		resolvedPrior = resolveClassPrior(effectivePrior.value, effectivePrior.name, classes, axis);
	} catch (error) {
		throw invalid(error instanceof Error ? error.message : String(error));
	}
	const sortedIndex = new Map(classes.map((label, index) => [label, index]));
	const classOrder = Uint32Array.from(axis, (label) => sortedIndex.get(label) ?? classes.length);
	const columns = request.data.featureCount;
	const outputLength =
		request.algorithm === 'gaussian-nb'
			? classes.length + 2 * classes.length * columns + 2 * columns
			: classes.length + classes.length * columns;
	const binarize =
		request.algorithm === 'bernoulli-nb'
			? request.options?.binarize === undefined
				? 0
				: request.options.binarize
			: null;
	const chunkSize = Math.max(64, Math.ceil(request.data.sampleCount / 32));
	let totals: Float64Array = new Float64Array(outputLength);
	let processed = 0;
	let scoredSamples = 0,
		scoreSum = 0,
		scoreUnavailable = false;
	for (let chunkStart = 0; chunkStart < request.data.sampleCount; chunkStart += chunkSize) {
		throwIfCancelled(run);
		const chunkRows = Math.min(chunkSize, request.data.sampleCount - chunkStart);
		const chunkShards = createShards(
			chunkRows,
			Math.min(shards.length, Math.ceil(chunkRows / MIN_ROWS_PER_WORKER))
		).map((shard) => ({ start: shard.start + chunkStart, rows: shard.rows }));
		const previousTotals = totals;
		const scoring =
			request.liveMetrics && processed > 0 && request.algorithm !== 'gaussian-nb'
				? buildNaiveBayesScoring(
						request.algorithm,
						totals,
						classes.length,
						columns,
						processed,
						{ ...request.options, classPrior: resolvedPrior }
					)
				: undefined;
		const tasks = chunkShards.map((shard) => ({
			kind: 'naive-bayes-stats' as const,
			algorithm: request.algorithm,
			features: featureShard(data.features, shard, columns),
			targets: targetShard(encodedTargets, shard, 1),
			rows: shard.rows,
			columns,
			classCount: classes.length,
			classOrder,
			binarize,
			...(scoring ? { scoring } : {})
		}));
		const partials = await pool.map(
			run.id,
			tasks,
			outputLength + (scoring ? 3 : 0),
			undefined,
			processed
		);
		throwIfCancelled(run);
		let chunkTotals: Float64Array = new Float64Array(outputLength);
		let mergedRows = 0;
		for (let index = 0; index < partials.length; index++) {
			const output = partials[index]!;
			const partial = output.subarray(0, outputLength);
			if (scoring) {
				scoredSamples += output[outputLength + 1]!;
				scoreSum += output[outputLength]!;
				if (output[outputLength + 2] === 1 || !Number.isFinite(scoreSum))
					scoreUnavailable = true;
			}
			if (request.algorithm === 'gaussian-nb')
				chunkTotals = mergeGaussianStatistics(
					chunkTotals,
					partial,
					classes.length,
					columns,
					mergedRows,
					chunkShards[index]!.rows
				);
			else
				for (let offset = 0; offset < outputLength; offset++)
					chunkTotals[offset] = chunkTotals[offset]! + partial[offset]!;
			mergedRows += chunkShards[index]!.rows;
		}
		if (request.algorithm === 'gaussian-nb')
			totals = mergeGaussianStatistics(
				totals,
				chunkTotals,
				classes.length,
				columns,
				processed,
				chunkRows
			);
		else
			for (let offset = 0; offset < outputLength; offset++)
				totals[offset] = totals[offset]! + chunkTotals[offset]!;
		processed += chunkRows;
		progress(
			run,
			'training',
			0.15 + (0.8 * processed) / request.data.sampleCount,
			processed,
			request.data.sampleCount,
			processed === request.data.sampleCount,
			request.liveMetrics
				? () => {
						if (request.algorithm === 'gaussian-nb') {
							const changes = new Float64Array(classes.length * columns);
							let changeCount = 0;
							let zeroVarianceCount = 0;
							const m2Offset = classes.length + classes.length * columns;
							for (let cls = 0; cls < classes.length; cls++) {
								const currentCount = totals[cls]!,
									oldCount = previousTotals[cls]!;
								if (currentCount === 0) continue;
								for (let col = 0; col < columns; col++) {
									const offset = m2Offset + cls * columns + col;
									if (totals[offset] === 0) zeroVarianceCount++;
									if (oldCount > 0)
										changes[changeCount++] =
											totals[offset]! / currentCount -
											previousTotals[offset]! / oldCount;
								}
							}
							const varianceChange = changeCount
								? finiteNorm(changes.subarray(0, changeCount))
								: undefined;
							return {
								zeroVarianceCount,
								...(varianceChange !== undefined ? { varianceChange } : {})
							};
						}
						if (!scoring) return {};
						const mean = scoreSum / scoredSamples;
						return {
							scoredSamples,
							...(!scoreUnavailable && scoredSamples > 0 && Number.isFinite(mean)
								? request.algorithm === 'bernoulli-nb'
									? { prequentialLogLikelihood: mean }
									: { prequentialCrossEntropy: mean }
								: {})
						};
					}
				: undefined
		);
	}
	const classCount = classes.length;
	const featureOffset = classCount;
	const classCounts = Array.from(totals.subarray(0, classCount));
	const options = request.options ?? {};
	let modelState: Record<string, unknown>;
	if (request.algorithm === 'gaussian-nb') {
		const gaussianOptions = options as {
			varSmoothing?: number;
		};
		const squareOffset = featureOffset + classCount * columns;
		const globalSumOffset = squareOffset + classCount * columns;
		const globalSquareOffset = globalSumOffset + columns;
		let maxVariance = 0;
		for (let feature = 0; feature < columns; feature += 1) {
			const variance = totals[globalSquareOffset + feature]! / request.data.sampleCount;
			if (variance > maxVariance) maxVariance = variance;
		}
		const epsilon =
			(gaussianOptions.varSmoothing ?? 1e-9) * (maxVariance > 0 ? maxVariance : 1);
		const varianceFloor = Number.EPSILON * (maxVariance > 0 ? maxVariance : 1);
		const theta: number[][] = [];
		const variance: number[][] = [];
		const classPriors: number[] = [];
		for (let classIndex = 0; classIndex < classCount; classIndex += 1) {
			const count = classCounts[classIndex]!;
			const means: number[] = [];
			const vars: number[] = [];
			for (let feature = 0; feature < columns; feature += 1) {
				const mean = totals[featureOffset + classIndex * columns + feature]!;
				means.push(mean);
				const squares = totals[squareOffset + classIndex * columns + feature]!;
				vars.push(Math.max((count > 0 ? squares / count : 0) + epsilon, varianceFloor));
			}
			theta.push(means);
			variance.push(vars);
			classPriors.push(resolvedPrior?.[classIndex] ?? count / request.data.sampleCount);
		}
		modelState = {
			params: options,
			classes,
			theta,
			variance,
			classPriors,
			nFeatures: columns
		};
	} else {
		const bayesOptions = options as {
			alpha?: number;
			forceAlpha?: boolean;
			fitPrior?: boolean;
		};
		const effectiveAlpha = Math.max(
			bayesOptions.alpha ?? 1,
			bayesOptions.forceAlpha === false ? 1e-10 : 0
		);
		const featureCounts: number[][] = [];
		const featureLogProb: number[][] = [];
		const classLogPrior: number[] = [];
		const negFeatureLogProb: number[][] = [];
		for (let classIndex = 0; classIndex < classCount; classIndex += 1) {
			const counts = Array.from(
				totals.subarray(
					featureOffset + classIndex * columns,
					featureOffset + (classIndex + 1) * columns
				)
			);
			featureCounts.push(counts);
			const count = classCounts[classIndex]!;
			const prior =
				resolvedPrior?.[classIndex] ??
				(bayesOptions.fitPrior === false
					? 1 / classCount
					: count / request.data.sampleCount);
			classLogPrior.push(Math.log(prior));
			if (request.algorithm === 'multinomial-nb') {
				const denominator =
					counts.reduce((sum, value) => sum + value, 0) + effectiveAlpha * columns;
				featureLogProb.push(
					counts.map((value) =>
						denominator === 0
							? -Math.log(columns)
							: Math.log((value + effectiveAlpha) / denominator)
					)
				);
			} else {
				const logProbabilities: number[] = [];
				const negativeLogProbabilities: number[] = [];
				for (const value of counts) {
					const probability = (value + effectiveAlpha) / (count + 2 * effectiveAlpha);
					logProbabilities.push(Math.log(probability));
					negativeLogProbabilities.push(Math.log(1 - probability));
				}
				featureLogProb.push(logProbabilities);
				negFeatureLogProb.push(negativeLogProbabilities);
			}
		}
		modelState =
			request.algorithm === 'multinomial-nb'
				? {
						params: options,
						classes,
						featureCounts,
						featureLogProb,
						classLogPrior,
						classCounts,
						nFeatures: columns
					}
				: {
						params: options,
						classes,
						featureCounts,
						featureLogProb,
						negFeatureLogProb,
						classLogPrior,
						classCounts,
						nFeatures: columns
					};
	}
	return {
		algorithm: request.algorithm,
		iterations: 1,
		modelState
	};
}

function medianValue(values: Float64Array): number {
	const sorted = Array.from(values).sort((left, right) => left - right);
	const middle = Math.floor(sorted.length / 2);
	return sorted.length % 2 === 0 ? (sorted[middle - 1]! + sorted[middle]!) / 2 : sorted[middle]!;
}

function compareLabels(left: string | number | boolean, right: string | number | boolean): number {
	if (typeof left === 'number' && typeof right === 'number') return left - right;
	return String(left).localeCompare(String(right));
}

/** Load the training rows and, for an opt-in request, fit and apply the tabular transformer.
 * @param run - Active run whose request may carry `preprocessing`.
 * @returns Finite training rows at the width the solver will see.
 * @throws {TrainingError} If ingestion, fitting, allocation or transformation fails.
 * @example
 * ```ts
 * const packed = await ingestTraining(run);
 * ```
 * @internal
 */
async function ingestTraining(run: QueuedRun): Promise<PackedTrainingData> {
	const packed = await ingest(run);
	if (!run.request.preprocessing) return packed;
	return encodeTrainingRows(run, packed);
}

/** Fit the transformer on raw training rows and write the encoded matrix into shared memory.
 * @param run - Active run; its request is replaced by the encoded-width child request.
 * @param raw - Raw coded rows from ingestion.
 * @returns The encoded rows in one shared buffer, with the original targets.
 * @throws {TrainingError} With `invalid-request`, `numerical-failure` or `wasm-out-of-memory`.
 * @example
 * ```ts
 * const encoded = encodeTrainingRows(run, raw);
 * ```
 * @internal
 */
function encodeTrainingRows(run: QueuedRun, raw: PackedTrainingData): PackedTrainingData {
	const request = run.request;
	const options = request.preprocessing!;
	throwIfCancelled(run);
	const rows = request.data.sampleCount;
	const fitted = fitTabularPreprocessor(raw.features, rows, options);
	throwIfCancelled(run);
	const width = fitted.featureNamesOut.length;
	const bytes = rows * width * 8;
	if (!Number.isSafeInteger(bytes))
		throw new TrainingError(
			'wasm-out-of-memory',
			'The encoded feature matrix is too large to allocate.'
		);
	let features: Float64Array;
	try {
		features = new Float64Array(new SharedArrayBuffer(bytes));
	} catch (error) {
		throw new TrainingError(
			'wasm-out-of-memory',
			error instanceof Error ? error.message : 'Unable to allocate the encoded features.'
		);
	}
	fitted.transformCoded(raw.features, rows, options.columns, features);
	throwIfCancelled(run);
	if (request.algorithm === 'multinomial-nb')
		for (let index = 0; index < features.length; index += 1)
			if (features[index]! < 0)
				throw invalid('MultinomialNB requires non-negative feature values (counts).');
	const { preprocessing: _omitted, ...withoutPreprocessing } = request;
	const child = {
		...withoutPreprocessing,
		...(request.algorithm === 'decision-tree-classifier' ||
		request.algorithm === 'decision-tree-regressor'
			? { options: resolveCategoricalFeatures(request.options ?? {}, fitted) }
			: {}),
		data: { ...request.data, featureCount: width }
	} as unknown as TrainingRequest;
	// Validate at the encoded width; held-out data is checked against it after transformation.
	validateMetadata({ ...child, validation: undefined } as unknown as TrainingRequest);
	run.preprocessing = options;
	run.preprocessor = fitted;
	run.request = child;
	return { features, targets: raw.targets, shared: true };
}

/** Reject non-finite targets and any feature that is not a finite number or an explicit missing `NaN`. */
function validateRawFeatures(values: Float64Array, label: string): void {
	for (let index = 0; index < values.length; index += 1) {
		const value = values[index]!;
		if (value === Number.POSITIVE_INFINITY || value === Number.NEGATIVE_INFINITY)
			throw invalid(
				`${label} contain an infinite value or a cell the provider never filled.`
			);
	}
}

async function loadRunInput(
	data: import('./types').DatasetProvider | import('./types').TrainingData,
	raw: boolean,
	signal?: AbortSignal,
	onProgress?: (fraction: number) => void
): Promise<PackedTrainingData> {
	let shared = canShareMemory();
	let featureBuffer: ArrayBufferLike;
	let targetBuffer: ArrayBufferLike | undefined;
	try {
		featureBuffer = shared
			? new SharedArrayBuffer(data.sampleCount * data.featureCount * 8)
			: new ArrayBuffer(data.sampleCount * data.featureCount * 8);
		targetBuffer =
			data.targetCount > 0
				? shared
					? new SharedArrayBuffer(data.sampleCount * data.targetCount * 8)
					: new ArrayBuffer(data.sampleCount * data.targetCount * 8)
				: undefined;
	} catch (error) {
		if (!shared)
			throw new TrainingError(
				'wasm-out-of-memory',
				error instanceof Error ? error.message : 'Unable to allocate training data.'
			);
		shared = false;
		try {
			featureBuffer = new ArrayBuffer(data.sampleCount * data.featureCount * 8);
			targetBuffer =
				data.targetCount > 0
					? new ArrayBuffer(data.sampleCount * data.targetCount * 8)
					: undefined;
		} catch (fallbackError) {
			throw new TrainingError(
				'wasm-out-of-memory',
				fallbackError instanceof Error
					? fallbackError.message
					: 'Unable to allocate training data.'
			);
		}
	}

	const features = new Float64Array(featureBuffer);
	const targets = targetBuffer ? new Float64Array(targetBuffer) : undefined;
	if (raw) {
		// An unwritten cell must not look like a missing value (NaN) or a real zero.
		features.fill(Number.POSITIVE_INFINITY);
		targets?.fill(Number.NaN);
	}
	const isDatasetProvider = 'load' in data;
	const provider = isDatasetProvider
		? (data as import('./types').DatasetProvider)
		: new (await import('./DatasetProvider')).BatchDatasetProvider(
				data as import('./types').TrainingData
			);

	await provider.load(features, targets, signal, onProgress);
	return { features, targets, shared };
}

/** Compute one diagnostics run under the orchestrator lock. @internal */
export async function computeDatasetDiagnostics(
	request: DatasetDiagnosticsRequest & { readonly data: import('./types').TrainingData },
	resolved: ResolvedDatasetDiagnosticsRequest,
	options: { readonly signal: AbortSignal }
): Promise<DatasetDiagnostics> {
	const check = () => {
		if (options.signal.aborted) throw createAbortError();
	};
	check();
	if (request.preprocessing && !canShareMemory())
		throw new TrainingError(
			'environment-not-supported',
			'Tabular preprocessing requires SharedArrayBuffer and cross-origin isolation.'
		);
	const { features, targets } = await loadRunInput(request.data, true, options.signal);
	check();
	validateRawFeatures(features, 'features');
	if (resolved.usesTargets) {
		validateFinite(targets!, 'targets');
		for (const target of targets!)
			if (!Number.isInteger(target) || target < 0 || target >= MAX_DIAGNOSTIC_CLASSES)
				throw invalid('Classification targets must be non-negative integers.');
		if (request.classLabels && targets!.some((target) => target >= request.classLabels!.length))
			throw invalid('Invalid classLabels or target indices.');
	}
	const preprocessor = request.preprocessing
		? fitTabularPreprocessor(features, request.data.sampleCount, request.preprocessing)
		: undefined;
	return computeDiagnosticsKernel(
		features,
		resolved.usesTargets ? targets : undefined,
		resolved,
		preprocessor,
		async () => {
			await new Promise<void>((resolve) => setTimeout(resolve, 0));
			check();
		}
	);
}

async function ingest(run: QueuedRun): Promise<PackedTrainingData> {
	const { data } = run.request;
	const raw = run.request.preprocessing !== undefined;
	if (raw && !canShareMemory())
		throw new TrainingError(
			'environment-not-supported',
			'Tabular preprocessing requires SharedArrayBuffer and cross-origin isolation.'
		);
	const { features, targets, shared } = await loadRunInput(data, raw, run.signal, (fraction) => {
		progress(
			run,
			'loading-data',
			0.1 * fraction,
			Math.round(fraction * data.sampleCount),
			data.sampleCount
		);
	});
	const observedSvmClasses = new Set<number>();
	let tuningTrainingRows = 0;
	let tuningValidationRows = 0;
	let tuningValidationStarted = false;

	if (raw) validateRawFeatures(features, 'features');
	else {
		const categorical =
			run.request.algorithm === 'decision-tree-classifier' ||
			run.request.algorithm === 'decision-tree-regressor'
				? run.request.options?.categoricalFeatures
				: run.request.algorithm === 'hyperparameter-tuning' &&
					  (run.request.targetAlgorithm === 'decision-tree-classifier' ||
							run.request.targetAlgorithm === 'decision-tree-regressor')
					? (
							run.request.baseOptions as
								{ categoricalFeatures?: readonly number[] | null } | undefined
						)?.categoricalFeatures
					: undefined;
		if (categorical != null && !Array.isArray(categorical))
			throw invalid('Source categoricalFeatures require preprocessing resolution.');
		for (const column of (categorical ?? []) as readonly number[])
			for (let row = 0; row < data.sampleCount; row++) {
				const value = features[row * data.featureCount + column]!;
				if (!Number.isInteger(value) || value < 0 || value > 255)
					throw invalid(`Invalid categorical code in input column ${column}.`);
			}
		validateFinite(features, 'features');
	}
	if (data.targetCount > 0) {
		validateFinite(targets!, 'targets');
		const targetRequest =
			run.request.algorithm === 'pca-pipeline'
				? ({ ...run.request.estimator, data: run.request.data } as NonTuningTrainingRequest)
				: run.request;
		validateClassificationBatch(targetRequest, targets!);
		const algorithm = effectiveAlgorithm(run.request);
		if (
			algorithm === 'decision-tree-regressor' &&
			(run.request.algorithm === 'decision-tree-regressor'
				? run.request.options?.criterion
				: undefined) === 'poisson' &&
			targets!.some((target) => target < 0)
		)
			throw invalid('Poisson tree targets must be non-negative.');
	}

	const effectiveAlgo = effectiveAlgorithm(run.request);
	if (effectiveAlgo === 'support-vector-classifier') {
		const trainingRows =
			run.request.algorithm === 'hyperparameter-tuning'
				? run.request.trainingSampleCount
				: data.sampleCount;
		for (let i = 0; i < trainingRows; i++) {
			observedSvmClasses.add(targets![i]!);
		}
	}
	if (effectiveAlgo === 'support-vector-classifier' && observedSvmClasses.size < 2)
		throw invalid('SVC requires at least two observed classes.');
	return { features, targets, shared };
}

async function ingestValidation(run: QueuedRun, training: PackedTrainingData): Promise<void> {
	if (!('validation' in run.request) || !run.request.validation) return;
	const { data, positiveLabel } = run.request.validation;
	let features: Float64Array, targets: Float64Array;
	try {
		features = new Float64Array(data.sampleCount * data.featureCount);
		targets = new Float64Array(data.sampleCount * data.targetCount);
	} catch {
		throw new TrainingError('wasm-out-of-memory', 'Unable to allocate validation data.');
	}
	const transformer = run.preprocessor;
	features.fill(transformer ? Number.POSITIVE_INFINITY : Number.NaN);
	targets.fill(NaN);
	const provider =
		'load' in data ? data : new (await import('./DatasetProvider')).BatchDatasetProvider(data);
	try {
		await provider.load(features, targets, run.signal);
	} catch (error) {
		if (run.cancelled || run.signal?.aborted || isAbort(error)) throw createAbortError();
		if (error instanceof TrainingError) throw error;
		throw invalid(error instanceof Error ? error.message : String(error));
	}
	throwIfCancelled(run);
	if (transformer) validateRawFeatures(features, 'validation features');
	else validateFinite(features, 'validation features');
	validateFinite(targets, 'validation targets');
	const effectiveRequest =
		run.request.algorithm === 'pca-pipeline'
			? ({ ...run.request.estimator, data: run.request.data } as NonTuningTrainingRequest)
			: run.request;
	validateClassificationBatch(effectiveRequest, targets);
	if (positiveLabel !== undefined) {
		const labels = classLabelsFor(effectiveRequest)!,
			index = labels.indexOf(positiveLabel);
		if (!training.targets?.some((value) => value === index))
			throw invalid('positiveLabel must occur in the training rows.');
	}
	if (transformer) {
		// Apply the frozen training state once; a failure here precedes any prediction.
		const width = transformer.featureNamesOut.length;
		let encoded: Float64Array;
		try {
			encoded = new Float64Array(data.sampleCount * width);
		} catch {
			throw new TrainingError('wasm-out-of-memory', 'Unable to allocate validation data.');
		}
		transformer.transformCoded(
			features,
			data.sampleCount,
			run.preprocessing!.columns,
			encoded,
			'validation rows'
		);
		features = encoded;
	}
	run.validationData = { features, targets, shared: false };
}

async function evaluateValidation(
	run: QueuedRun,
	result: TrainingResult
): Promise<
	import('../metrics/types').ClassificationMetrics | import('../metrics/types').RegressionMetrics
> {
	if (!('validation' in run.request) || !run.request.validation || !run.validationData?.targets)
		throw invalid('Missing validation data.');
	const options = run.request.validation,
		packed = run.validationData,
		dims = options.data;
	const validationTargets = packed.targets!;
	const effectiveRequest =
		run.request.algorithm === 'pca-pipeline'
			? ({ ...run.request.estimator, data: run.request.data } as NonTuningTrainingRequest)
			: run.request;
	phase(run, 'evaluating');
	const model = await hydrateTrainingResult(run.request, result);
	try {
		throwIfCancelled(run);
		const features = {
			values: packed.features,
			rows: dims.sampleCount,
			columns: packed.features.length / dims.sampleCount
		};
		let report:
			| import('../metrics/types').ClassificationMetrics
			| import('../metrics/types').RegressionMetrics;
		if (isClassifierAlgorithm(effectiveRequest.algorithm)) {
			const classes = classLabelsFor(effectiveRequest) as readonly ClassificationLabel[];
			const estimator = 'estimator' in model ? model.estimator : model;
			const fittedLabels = 'classes_' in estimator ? estimator.classes_ : undefined;
			const preferred =
				classes.length <= 2 &&
				!(
					effectiveRequest.algorithm === 'logistic-regression' &&
					effectiveRequest.options?.multiLabel
				)
					? (options.positiveLabel ?? classes[1])
					: undefined;
			const positive =
				Array.isArray(fittedLabels) &&
				preferred !== undefined &&
				fittedLabels.includes(preferred)
					? preferred
					: undefined;
			const state = createClassificationExtraction(
				model as Parameters<typeof createClassificationExtraction>[0],
				features,
				positive
			);
			for (let next = 0; next < dims.sampleCount;) {
				next = extractClassificationStep(state, next);
				progress(
					run,
					'evaluating',
					0.95 + (0.04 * next) / dims.sampleCount,
					next,
					dims.sampleCount,
					true
				);
				await new Promise<void>((resolve) => setTimeout(resolve, 0));
				throwIfCancelled(run);
			}
			if (state.multiLabel)
				report = evaluateClassification({
					task: 'multi-label',
					classes: state.classes,
					yTrue: Uint8Array.from(validationTargets),
					yPred: state.predictions as Uint8Array,
					probabilities: state.probabilities,
					completeMetrics: options.completeMetrics
				});
			else
				report = evaluateClassification({
					task: 'single-label',
					classes: state.classes,
					yTrue: decodeClassificationTargets(validationTargets, classes),
					yPred: state.predictions as ClassificationLabel[],
					probabilities: state.probabilities,
					probabilitySource: state.probabilitySource,
					binaryDecisionScores: state.decisionScores,
					positiveLabel: state.positiveLabel,
					completeMetrics: options.completeMetrics
				});
		} else {
			const state = createRegressionExtraction(
				model as Parameters<typeof createRegressionExtraction>[0],
				features,
				dims.targetCount
			);
			for (let next = 0; next < dims.sampleCount;) {
				next = extractRegressionStep(state, next);
				progress(
					run,
					'evaluating',
					0.95 + (0.04 * next) / dims.sampleCount,
					next,
					dims.sampleCount,
					true
				);
				await new Promise<void>((resolve) => setTimeout(resolve, 0));
				throwIfCancelled(run);
			}
			report = evaluateRegression({
				yTrue: validationTargets,
				yPred: state.predictions,
				sampleCount: dims.sampleCount,
				outputCount: dims.targetCount,
				completeMetrics: options.completeMetrics,
				adjustedR2FeatureCount: adjustedR2FeatureCount(state)
			});
		}
		await new Promise<void>((resolve) => setTimeout(resolve, 0));
		throwIfCancelled(run);
		return report;
	} finally {
		disposeEvaluationModel(model);
	}
}

function disposeEvaluationModel(value: unknown): void {
	if (typeof value !== 'object' || value === null) return;
	if ('dispose' in value && typeof value.dispose === 'function') {
		value.dispose();
		return;
	}
	if ('estimator' in value) disposeEvaluationModel(value.estimator);
}

/**
 * Train one SVC on the complete dataset in one background worker.
 *
 * @param run - Active client run.
 * @param pool - One-slot LIBSVM worker pool.
 * @param data - Fully ingested contiguous feature and target arrays.
 * @param request - SVC options and encoded class-label mapping.
 * @returns The portable SVC model state.
 * @throws {TrainingError} If the worker fails, the input is invalid, or the run is cancelled.
 * @example
 * ```ts
 * const result = await runSvmClassifier(run, pool, data, request);
 * ```
 */
async function trainSvmClassifier(
	run: QueuedRun,
	pool: WorkerPool,
	data: PackedTrainingData,
	request: SupportVectorClassifierTrainingRequest
): Promise<TrainingResult> {
	if (!data.targets) throw invalid('SVC requires targets.');
	const task: SVMWorkerTask = {
		kind: 'svc-train',
		liveMetrics: request.liveMetrics,
		features: data.features,
		targets: data.targets,
		rows: request.data.sampleCount,
		columns: request.data.featureCount,
		options: request.options ?? {},
		classLabels: request.classLabels
	};
	const observedClasses = new Set(data.targets).size;
	const total = (observedClasses * (observedClasses - 1)) / 2;
	progress(run, 'training', 0.2, 0, total, true);
	const model = await pool.executeModel(run.id, task, (update) =>
		progress(
			run,
			'training',
			0.2 + (0.75 * update.completed) / update.total,
			update.completed,
			update.total,
			Boolean(update.force),
			update.metrics
		)
	);
	throwIfCancelled(run);
	return {
		algorithm: 'support-vector-classifier',
		model
	};
}

/**
 * Train one SVR on the complete dataset in one background worker.
 *
 * @param run - Active client run.
 * @param pool - One-slot LIBSVM worker pool.
 * @param data - Fully ingested contiguous feature and target arrays.
 * @param request - SVR configuration and input metadata.
 * @returns The portable SVR model state.
 * @throws {TrainingError} If the worker fails, the input is invalid, or the run is cancelled.
 * @example
 * ```ts
 * const result = await runSvmRegressor(run, pool, data, request);
 * ```
 */
async function trainSvmRegressor(
	run: QueuedRun,
	pool: WorkerPool,
	data: PackedTrainingData,
	request: SupportVectorRegressorTrainingRequest
): Promise<TrainingResult> {
	if (!data.targets) throw invalid('SVR requires targets.');
	const task: SVMWorkerTask = {
		kind: 'svr-train',
		liveMetrics: request.liveMetrics,
		features: data.features,
		targets: data.targets,
		rows: request.data.sampleCount,
		columns: request.data.featureCount,
		options: request.options ?? {}
	};
	progress(run, 'training', 0.2, 0, 1, true);
	const model = await pool.executeModel(run.id, task, (update) =>
		progress(
			run,
			'training',
			0.2 + (0.75 * update.completed) / update.total,
			update.completed,
			update.total,
			Boolean(update.force),
			update.metrics
		)
	);
	throwIfCancelled(run);
	return {
		algorithm: 'support-vector-regressor',
		model
	};
}

async function trainLinear(
	run: QueuedRun,
	pool: WorkerPool,
	data: PackedTrainingData,
	shards: Shard[]
): Promise<TrainingResult> {
	const request = run.request as Extract<TrainingRequest, { algorithm: 'linear-regression' }>;
	const solver = request.options?.solver ?? 'ols';
	if (solver === 'ols') return trainLinearOls(run, pool, data, shards, request);
	const columns = request.data.featureCount;
	const adam = solver === 'adam';
	const learningRate = adam ? 0.001 : (request.options?.learningRate ?? 0.01);
	const maxIterations = request.options?.maxIter ?? request.options?.maxIterations ?? 1000;
	const tolerance = request.options?.tol ?? request.options?.tolerance ?? 1e-6;
	const fitIntercept = request.options?.fitIntercept ?? true;
	const startIteration = run.resume?.completedIterations ?? 0;
	let state = share(run.resume?.parameters.slice() ?? new Float64Array(columns + 1), data.shared);
	if (state.length !== columns + 1)
		throw invalid('LinearRegression checkpoint shape does not match the data.');
	const savedAdam =
		run.resume?.optimizerState?.solver === 'adam' ? run.resume.optimizerState : undefined;
	let firstMoment = savedAdam?.firstMoment.slice() ?? new Float64Array(columns + 1);
	let secondMoment = savedAdam?.secondMoment.slice() ?? new Float64Array(columns + 1);
	let adamStep = savedAdam?.step ?? 0;
	let previousLoss = run.resume?.history.at(-1)?.loss ?? Number.POSITIVE_INFINITY;
	const history: Array<{ iteration: number; loss: number }> = [...(run.resume?.history ?? [])];

	for (let iteration = startIteration; iteration < maxIterations; iteration += 1) {
		throwIfCancelled(run);
		const previousState = state;
		const tasks = shards.map((shard) => ({
			kind: 'linear-gradient' as const,
			features: featureShard(data.features, shard, columns),
			targets: targetShard(data.targets!, shard, 1),
			rows: shard.rows,
			columns,
			totalRows: request.data.sampleCount,
			weights: state.subarray(0, columns),
			bias: state[columns]!
		}));
		const partials = await pool.map(run.id, tasks, columns + 2, undefined, iteration);
		const common = {
			state,
			partials,
			parameterCount: columns + 1,
			learningRate,
			lossDivisor: request.data.sampleCount,
			l1Rate: 0,
			l2Rate:
				(request.options?.penalty ?? 'none') === 'l2' ? (request.options?.alpha ?? 1) : 0,
			unregularizedParameters: Uint32Array.from([
				...(request.options?.unregularizedFeatures ?? []),
				columns
			])
		};
		const reduced = adam
			? await pool.execute(
					run.id,
					{
						kind: 'adam-update',
						...common,
						firstMoment,
						secondMoment,
						step: adamStep + 1
					},
					3 * (columns + 1) + 1,
					iteration
				)
			: await pool.execute(
					run.id,
					{ kind: 'optimizer-update', ...common },
					columns + 2,
					iteration
				);
		state = share(reduced.subarray(0, columns + 1), data.shared);
		if (!fitIntercept) state[columns] = 0;
		const loss = reduced[columns + 1]!;
		if (adam) {
			firstMoment = reduced.slice(columns + 2, 2 * (columns + 1) + 1);
			secondMoment = reduced.slice(2 * (columns + 1) + 1);
			adamStep += 1;
			run.optimizerState = {
				solver: 'adam',
				step: adamStep,
				firstMoment,
				secondMoment
			};
		}
		history.push({ iteration, loss });
		const stop = tolerance > 0 && Math.abs(previousLoss - loss) <= tolerance;
		progress(
			run,
			'training',
			0.15 + (0.8 * (iteration + 1)) / maxIterations,
			iteration + 1,
			maxIterations,
			stop || iteration + 1 === maxIterations,
			() => {
				if (!request.liveMetrics) return { loss };
				const gradient = sumFiniteVectors(
					partials.map((partial) => partial.slice(0, columns + 1))
				);
				const mask = new Float64Array(columns + 1).fill(1);
				for (const index of common.unregularizedParameters) mask[index] = 0;
				if (gradient && !fitIntercept) gradient[columns] = 0;
				const gradientNorm =
					gradient &&
					finiteRegularizedGradient(gradient, previousState, mask, common.l2Rate);
				const weightNorm = finiteNorm(state.subarray(0, columns));
				const convergence = Math.abs(previousLoss - loss);
				return {
					loss,
					...(gradientNorm !== undefined ? { gradientNorm } : {}),
					...(weightNorm !== undefined ? { weightNorm } : {}),
					...(Number.isFinite(convergence) ? { convergence } : {})
				};
			}
		);
		if (stop) break;
		previousLoss = loss;
	}
	return {
		algorithm: 'linear-regression',
		coefficients: tensor(state.slice(0, columns), [columns]),
		intercept: state[columns]!,
		history,
		iterations: history.length
	};
}

async function trainLinearOls(
	run: QueuedRun,
	pool: WorkerPool,
	data: PackedTrainingData,
	shards: Shard[],
	request: Extract<TrainingRequest, { algorithm: 'linear-regression' }>
): Promise<TrainingResult> {
	const columns = request.data.featureCount;
	const fitIntercept = request.options?.fitIntercept ?? true;
	const designColumns = columns + (fitIntercept ? 1 : 0);
	const tasks = shards.map((shard) => ({
		kind: 'linear-qr-partial' as const,
		features: featureShard(data.features, shard, columns),
		targets: targetShard(data.targets!, shard, 1),
		rows: shard.rows,
		columns,
		fitIntercept
	}));
	let resolved = 0;
	progress(run, 'training', 0.15, 0, shards.length + 1, true);
	const partials = await Promise.all(
		tasks.map((task) =>
			pool
				.execute(run.id, task, designColumns * designColumns + designColumns + 1, 0)
				.then((value) => {
					resolved++;
					progress(
						run,
						'training',
						0.15 + (0.7 * resolved) / shards.length,
						resolved,
						shards.length + 1,
						resolved === shards.length
					);
					return value;
				})
		)
	);
	const penalty = request.options?.penalty ?? 'none';
	const regularization = penalty === 'l2' ? (request.options?.alpha ?? 1) : 0;
	const solution = await pool.execute(
		run.id,
		{
			kind: 'linear-qr-solve',
			partials,
			rows: request.data.sampleCount,
			columns,
			fitIntercept,
			regularization,
			unregularizedFeatures: Uint32Array.from(request.options?.unregularizedFeatures ?? []),
			rankTolerance: Number.EPSILON * Math.max(request.data.sampleCount, designColumns)
		},
		columns + 3,
		1
	);
	const history = [{ iteration: 0, loss: solution[columns + 1]! }];
	const condition = request.liveMetrics
		? (
				await pool.execute(
					run.id,
					{
						kind: 'linear-condition-number',
						partials,
						fitRows: request.data.sampleCount,
						designColumns
					},
					1,
					2
				)
			)[0]
		: undefined;
	progress(run, 'training', 0.95, shards.length + 1, shards.length + 1, true, () => ({
		loss: history[0]!.loss,
		...(request.liveMetrics && Number.isFinite(solution[columns + 2])
			? { rank: solution[columns + 2]! }
			: {}),
		...(request.liveMetrics &&
		condition !== undefined &&
		(Number.isFinite(condition) || condition === Infinity)
			? { conditionNumber: condition }
			: {})
	}));
	return {
		algorithm: 'linear-regression',
		coefficients: tensor(solution.slice(0, columns), [columns]),
		intercept: solution[columns]!,
		history,
		iterations: 1
	};
}

async function trainLogistic(
	run: QueuedRun,
	pool: WorkerPool,
	data: PackedTrainingData,
	shards: Shard[]
): Promise<TrainingResult> {
	const request = run.request as Extract<TrainingRequest, { algorithm: 'logistic-regression' }>;
	const columns = request.data.featureCount;
	const classLabels = request.classLabels ?? [0, 1];
	const sampleCount = request.data.sampleCount;
	const multiLabel = request.options?.multiLabel ?? false;
	const outputs = multiLabel
		? classLabels.length
		: classLabels.length === 2
			? 1
			: classLabels.length;
	const multinomial =
		request.options?.multiClass === 'multinomial' && !multiLabel && classLabels.length >= 3;
	const parameterCount = outputs * (columns + 1);
	const solver = request.options?.solver ?? 'adam';
	const adam = solver === 'adam';
	const learningRate = adam ? 0.001 : (request.options?.learningRate ?? 0.01);
	const iterations = request.options?.nIterations ?? request.options?.maxIter ?? 1000;
	const tolerance = request.options?.tol ?? (solver === 'sgd' || solver === 'adam' ? 1e-6 : 1e-4);
	const fitIntercept = request.options?.fitIntercept ?? true;
	const regularization =
		(request.options?.penalty ?? 'none') === 'none' ? 0 : 1 / (request.options?.C ?? 1);
	const l1Ratio =
		(request.options?.penalty ?? 'none') === 'l1'
			? 1
			: (request.options?.penalty ?? 'none') === 'elasticnet'
				? (request.options?.l1Ratio ?? 0.5)
				: 0;
	const l2Ratio = (request.options?.penalty ?? 'none') === 'l2' ? 1 : 1 - l1Ratio;
	const l1Rate = regularization * l1Ratio;
	const l2Rate = regularization * l2Ratio;
	const targets = new Float64Array(sampleCount * outputs);
	const sampleWeights = new Float64Array(sampleCount * outputs);
	const normalizers = new Float64Array(outputs);
	const classCounts = new Float64Array(classLabels.length);
	if (!multiLabel) {
		for (const encoded of data.targets!) {
			if (!Number.isInteger(encoded) || encoded < 0 || encoded >= classLabels.length)
				throw invalid('Logistic targets must be integer indices into classLabels.');
			classCounts[encoded]! += 1;
		}
		if (classCounts.some((count) => count === 0))
			throw invalid(
				'LogisticRegression requires every configured class to appear in the data.'
			);
		for (let row = 0; row < sampleCount; row += 1) {
			const encoded = data.targets![row]!;
			for (let output = 0; output < outputs; output += 1) {
				const positive = classLabels.length === 2 ? encoded === 1 : encoded === output;
				targets[row * outputs + output] = positive ? 1 : 0;
				const weight = getClassWeight(
					request.options?.classWeight,
					classLabels[encoded]!,
					classCounts[encoded]!,
					sampleCount,
					classLabels.length
				);
				sampleWeights[row * outputs + output] = weight;
				normalizers[output]! += weight;
			}
		}
	} else {
		for (let output = 0; output < outputs; output += 1) {
			let positives = 0;
			for (let row = 0; row < sampleCount; row += 1) {
				const value = data.targets![row * outputs + output]!;
				if (value !== 0 && value !== 1)
					throw invalid('Multi-label targets must contain only zero or one.');
				targets[row * outputs + output] = value;
				if (value === 1) positives += 1;
			}
			const negatives = sampleCount - positives;
			for (let row = 0; row < sampleCount; row += 1) {
				const positive = targets[row * outputs + output] === 1;
				let weight = 1;
				if (request.options?.classWeight === 'balanced')
					weight = positive
						? positives
							? sampleCount / (2 * positives)
							: 1
						: negatives
							? sampleCount / (2 * negatives)
							: 1;
				else if (request.options?.classWeight && positive)
					weight = ownClassWeight(request.options.classWeight, classLabels[output]!) ?? 1;
				sampleWeights[row * outputs + output] = weight;
				normalizers[output]! += weight;
			}
		}
	}
	if (normalizers.some((value) => !Number.isFinite(value) || value <= 0))
		throw invalid('Every LogisticRegression output must have positive total sample weight.');
	const startIteration = run.resume?.completedIterations ?? 0;
	let state = share(
		run.resume?.parameters.slice() ?? new Float64Array(parameterCount),
		data.shared
	);
	if (state.length !== parameterCount)
		throw invalid('LogisticRegression checkpoint shape does not match the data.');
	const history: Array<{ iteration: number; loss: number }> = [...(run.resume?.history ?? [])];
	let previousLoss = run.resume?.history.at(-1)?.loss ?? Number.POSITIVE_INFINITY;
	const savedAdam =
		run.resume?.optimizerState?.solver === 'adam' ? run.resume.optimizerState : undefined;
	let firstMoment = savedAdam?.firstMoment.slice() ?? new Float64Array(parameterCount);
	let secondMoment = savedAdam?.secondMoment.slice() ?? new Float64Array(parameterCount);
	let adamStep = savedAdam?.step ?? 0;
	const savedLbfgs =
		run.resume?.optimizerState?.solver === 'lbfgs' ? run.resume.optimizerState : undefined;
	let historyS = savedLbfgs?.historyS.slice() ?? new Float64Array(10 * parameterCount);
	let historyY = savedLbfgs?.historyY.slice() ?? new Float64Array(10 * parameterCount);
	let historyRho = savedLbfgs?.historyRho.slice() ?? new Float64Array(10);
	let historyCount = savedLbfgs?.historyCount ?? 0;
	for (let iteration = startIteration; iteration < iterations; iteration += 1) {
		throwIfCancelled(run);
		const previousState = state;
		let loss: number;
		let convergenceValue: number | undefined;
		if (solver === 'lbfgs') {
			const reduced = await pool.execute(
				run.id,
				{
					kind: 'logistic-lbfgs-step',
					features: data.features,
					targets,
					sampleWeights,
					normalizers,
					rows: sampleCount,
					columns,
					outputs,
					state,
					historyS,
					historyY,
					historyRho,
					historyCount,
					l2Rate,
					fitIntercept,
					...(multinomial ? { objective: 'multinomial' as const } : {})
				},
				22 * parameterCount + 14,
				iteration
			);
			if (reduced[22 * parameterCount + 13] !== 1)
				throw new TrainingError(
					'numerical-failure',
					'L-BFGS line search failed to find an acceptable step within 20 evaluations.'
				);
			state = share(reduced.slice(0, parameterCount), data.shared);
			loss = reduced[parameterCount]!;
			convergenceValue = reduced[parameterCount + 1]!;
			historyCount = reduced[parameterCount + 2]!;
			const historyOffset = 2 * parameterCount + 3;
			historyS = reduced.slice(historyOffset, historyOffset + 10 * parameterCount);
			historyY = reduced.slice(
				historyOffset + 10 * parameterCount,
				historyOffset + 20 * parameterCount
			);
			historyRho = reduced.slice(
				historyOffset + 20 * parameterCount,
				historyOffset + 20 * parameterCount + 10
			);
			run.optimizerState = { solver: 'lbfgs', historyS, historyY, historyRho, historyCount };
		} else if (solver === 'coordinate_descent') {
			const reduced = await pool.execute(
				run.id,
				{
					kind: 'logistic-coordinate-sweep',
					features: data.features,
					targets,
					sampleWeights,
					normalizers,
					rows: sampleCount,
					columns,
					outputs,
					state,
					l1Rate,
					l2Rate,
					fitIntercept,
					...(multinomial ? { objective: 'multinomial' as const } : {})
				},
				parameterCount + 2,
				iteration
			);
			state = share(reduced.slice(0, parameterCount), data.shared);
			loss = reduced[parameterCount]!;
			convergenceValue = reduced[parameterCount + 1]!;
			run.optimizerState = {
				solver: 'coordinate_descent',
				maxKktViolation: convergenceValue
			};
		} else {
			const weights = new Float64Array(outputs * columns);
			const biases = new Float64Array(outputs);
			for (let output = 0; output < outputs; output += 1) {
				weights.set(
					state.subarray(output * (columns + 1), output * (columns + 1) + columns),
					output * columns
				);
				biases[output] = state[output * (columns + 1) + columns]!;
			}
			const tasks = shards.map((shard) => ({
				kind: (multinomial ? 'softmax-gradient' : 'logistic-gradient') as
					'softmax-gradient' | 'logistic-gradient',
				features: featureShard(data.features, shard, columns),
				targets: targetShard(targets, shard, outputs),
				sampleWeights: targetShard(sampleWeights, shard, outputs),
				normalizers,
				rows: shard.rows,
				columns,
				outputs,
				weights,
				biases
			}));
			const partials = await pool.map(
				run.id,
				tasks,
				outputs * (columns + 2),
				undefined,
				iteration
			);
			const updatePartials = adam
				? partials.map((partial) => {
						const packed = packLogisticAdamPartial(partial, columns, outputs);
						if (!fitIntercept)
							for (let output = 0; output < outputs; output += 1)
								packed[output * (columns + 1) + columns] = 0;
						return packed;
					})
				: partials;
			const update = {
				state,
				partials: updatePartials,
				parameterCount,
				learningRate,
				lossDivisor: multinomial ? 1 : outputs,
				l1Rate,
				l2Rate,
				unregularizedParameters: Uint32Array.from(
					Array.from({ length: outputs }, (_, output) => output * (columns + 1) + columns)
				)
			};
			const reduced = adam
				? await pool.execute(
						run.id,
						{
							kind: 'adam-update',
							...update,
							firstMoment,
							secondMoment,
							step: adamStep + 1
						},
						3 * parameterCount + 1,
						iteration
					)
				: await pool.execute(
						run.id,
						{
							kind: 'logistic-update',
							state,
							partials,
							columns,
							outputs,
							learningRate,
							l1Rate,
							l2Rate,
							fitIntercept
						},
						parameterCount + 1,
						iteration
					);
			state = share(reduced.slice(0, parameterCount), data.shared);
			loss = reduced[parameterCount]!;
			if (multinomial) {
				let dataLoss = 0;
				if (adam) dataLoss = loss;
				else for (const partial of partials) dataLoss += partial[columns + 1]!;
				loss = dataLoss + softmaxPenalty(previousState, columns, outputs, l1Rate, l2Rate);
			}
			if (adam) {
				firstMoment = reduced.slice(parameterCount + 1, 2 * parameterCount + 1);
				secondMoment = reduced.slice(2 * parameterCount + 1);
				adamStep += 1;
				run.optimizerState = { solver: 'adam', step: adamStep, firstMoment, secondMoment };
			}
		}
		history.push({ iteration, loss });
		const convergence =
			solver === 'lbfgs' || solver === 'coordinate_descent'
				? convergenceValue
				: Math.abs(previousLoss - loss);
		const stop = tolerance > 0 && (convergence ?? Infinity) <= tolerance;
		progress(
			run,
			'training',
			0.15 + (0.8 * (iteration + 1)) / iterations,
			iteration + 1,
			iterations,
			stop || iteration + 1 === iterations,
			() => {
				if (!request.liveMetrics) return { loss };
				const parameterChange = finiteParameterChange(state, previousState);
				return {
					loss,
					...(parameterChange !== undefined ? { parameterChange } : {}),
					...(convergence !== undefined && Number.isFinite(convergence)
						? { convergence }
						: {})
				};
			}
		);
		if (stop) break;
		previousLoss = loss;
	}
	if (multinomial)
		state = canonicalizeMultinomialState(
			state,
			columns,
			outputs,
			fitIntercept,
			request.options?.penalty ?? 'none'
		);
	return {
		algorithm: 'logistic-regression',
		coefficients: tensor(
			outputs === 1
				? state.slice(0, columns)
				: Float64Array.from(
						{ length: outputs * columns },
						(_, index) =>
							state[Math.floor(index / columns) * (columns + 1) + (index % columns)]!
					),
			outputs === 1 ? [columns] : [outputs, columns]
		),
		intercept: state[columns]!,
		intercepts:
			outputs > 1
				? tensor(
						Float64Array.from(
							{ length: outputs },
							(_, output) => state[output * (columns + 1) + columns]!
						),
						[outputs]
					)
				: undefined,
		classLabels,
		history,
		iterations: history.length
	};
}

/**
 * Penalty term `0.5 * l2Rate * ||W||_F^2 + l1Rate * ||W||_1` of a head-major multinomial state.
 *
 * @param state - Parameters `[W_k0 ... W_k(C-1), b_k]` for each head `k`.
 * @param columns - Feature count `C`.
 * @param outputs - Class count `K`.
 * @param l1Rate - L1 penalty rate.
 * @param l2Rate - L2 penalty rate.
 * @returns The penalty value; intercepts are not penalised.
 * @example
 * ```ts
 * softmaxPenalty(new Float64Array(8), 1, 4, 0.1, 0.1); // 0
 * ```
 * @internal
 */
function softmaxPenalty(
	state: Float64Array,
	columns: number,
	outputs: number,
	l1Rate: number,
	l2Rate: number
): number {
	let squares = 0;
	let magnitudes = 0;
	for (let k = 0; k < outputs; k += 1)
		for (let j = 0; j < columns; j += 1) {
			const value = state[k * (columns + 1) + j]!;
			squares += value * value;
			magnitudes += Math.abs(value);
		}
	return 0.5 * l2Rate * squares + l1Rate * magnitudes;
}

/**
 * Apply the canonical form of a multinomial fit.
 *
 * Intercepts are centred when fitted. For `none` and `l2` penalties each coefficient column is
 * also centred across classes; L1 and elastic-net coefficients are left as fitted.
 *
 * @param state - Fitted head-major parameters.
 * @param columns - Feature count.
 * @param outputs - Class count.
 * @param fitIntercept - Whether intercepts were fitted.
 * @param penalty - Configured penalty.
 * @returns A new centred state array.
 * @example
 * ```ts
 * canonicalizeMultinomialState(new Float64Array(6), 1, 3, true, 'none');
 * ```
 * @internal
 */
function canonicalizeMultinomialState(
	state: Float64Array,
	columns: number,
	outputs: number,
	fitIntercept: boolean,
	penalty: string
): Float64Array {
	const centred = state.slice();
	const stride = columns + 1;
	const centre = (offset: number) => {
		let total = 0;
		for (let k = 0; k < outputs; k += 1) total += centred[k * stride + offset]!;
		const mean = total / outputs;
		for (let k = 0; k < outputs; k += 1) centred[k * stride + offset]! -= mean;
	};
	if (fitIntercept) centre(columns);
	if (penalty === 'none' || penalty === 'l2') for (let j = 0; j < columns; j += 1) centre(j);
	return centred;
}

/** Repack per-output LogisticRegression gradients into Adam's parameter-vector layout.
 * @param partial - WASM output arranged as one coefficient/bias/loss block per output.
 * @param columns - Feature count per output.
 * @param outputs - Independent binary outputs.
 * @returns Coefficient and bias gradients followed by summed output loss.
 * @throws {TrainingError} If the WASM partial has an unexpected shape.
 * @example
 * ```ts
 * const packed = packLogisticAdamPartial(partial, 2, 1);
 * ```
 * @internal
 */
function packLogisticAdamPartial(
	partial: Float64Array,
	columns: number,
	outputs: number
): Float64Array {
	const parameterCount = outputs * (columns + 1);
	if (partial.length !== outputs * (columns + 2))
		throw new TrainingError(
			'worker-protocol-error',
			'Logistic gradient partial has an invalid shape.'
		);
	const packed = new Float64Array(parameterCount + 1);
	let loss = 0;
	for (let output = 0; output < outputs; output += 1) {
		const sourceOffset = output * (columns + 2);
		const targetOffset = output * (columns + 1);
		packed.set(partial.subarray(sourceOffset, sourceOffset + columns), targetOffset);
		packed[targetOffset + columns] = partial[sourceOffset + columns]!;
		loss += partial[sourceOffset + columns + 1]!;
	}
	packed[parameterCount] = loss;
	return packed;
}

function getClassWeight(
	classWeight: 'balanced' | Record<string, number> | null | undefined,
	label: ClassificationLabel,
	count: number,
	sampleCount: number,
	classCount: number
): number {
	if (classWeight === 'balanced') return sampleCount / (classCount * count);
	if (classWeight) return ownClassWeight(classWeight, label) ?? 1;
	return 1;
}

async function trainMlp(
	run: QueuedRun,
	pool: WorkerPool,
	data: PackedTrainingData,
	allShards: Shard[],
	request: MLPRegressorTrainingRequest | MLPClassifierTrainingRequest
): Promise<TrainingResult> {
	timingStage('mlp-preparation');
	const hidden = normalizeHiddenLayers(request.options?.hiddenLayerSizes ?? [100]);
	const outputCount =
		request.algorithm === 'mlp-classifier'
			? request.classLabels.length === 2
				? 1
				: request.classLabels.length
			: request.data.targetCount;
	const binaryClassification =
		request.algorithm === 'mlp-classifier' && request.classLabels.length === 2;
	const layerSizes = [request.data.featureCount, ...hidden, outputCount];
	const classifierRequest = request.algorithm === 'mlp-classifier';
	const validationFraction = request.options?.validationFraction ?? null;
	const featureColumns = request.data.featureCount;
	const targetColumns = request.data.targetCount;
	let trainFeatures = data.features;
	let trainTargets = data.targets!;
	let sampleCount = request.data.sampleCount;
	let shards = allShards;
	let validation: {
		features: Float64Array;
		targets: Float64Array;
		rows: number;
		shards: Shard[];
	} | null = null;
	if (validationFraction !== null) {
		if (run.resume) throw invalid('validationFraction does not support resumed runs.');
		const split = splitMlpValidationRows({
			task: classifierRequest ? 'classification' : 'regression',
			rowCount: sampleCount,
			targetCodes: classifierRequest ? data.targets!.subarray(0, sampleCount) : undefined,
			validationFraction,
			randomState: request.options?.randomState
		});
		const gather = (values: Float64Array, columns: number, indices: Uint32Array) => {
			const out = share(new Float64Array(indices.length * columns), data.shared);
			for (let row = 0; row < indices.length; row += 1) {
				const source = indices[row]! * columns;
				out.set(values.subarray(source, source + columns), row * columns);
			}
			return out;
		};
		trainFeatures = gather(data.features, featureColumns, split.trainIndices);
		trainTargets = gather(data.targets!, targetColumns, split.trainIndices);
		sampleCount = split.trainIndices.length;
		shards = createShards(sampleCount, workerCount(sampleCount));
		validation = {
			features: gather(data.features, featureColumns, split.validationIndices),
			targets: gather(data.targets!, targetColumns, split.validationIndices),
			rows: split.validationIndices.length,
			shards: createShards(
				split.validationIndices.length,
				workerCount(split.validationIndices.length)
			)
		};
	}
	const sst =
		request.liveMetrics && !classifierRequest ? new Float64Array(targetColumns) : undefined;
	if (sst) {
		const means = new Float64Array(targetColumns);
		for (let row = 0; row < sampleCount; row++)
			for (let column = 0; column < targetColumns; column++) {
				const value = trainTargets[row * targetColumns + column]!;
				const delta = value - means[column]!;
				means[column] = means[column]! + delta / (row + 1);
				sst[column] = sst[column]! + delta * (value - means[column]!);
			}
	}
	const validationHistory: number[] = [];
	const count = mlpParameterCount(layerSizes);
	let state = run.resume
		? share(run.resume.parameters.slice(), data.shared)
		: share(
				await pool.execute(
					run.id,
					{
						kind: 'mlp-initialize',
						layerSizes,
						randomState: request.options?.randomState
					},
					count
				),
				data.shared
			);
	if (state.length !== count) throw invalid('MLP checkpoint shape does not match the network.');
	const iterations = request.options?.maxIter ?? 200;
	const startIteration = run.resume?.completedIterations ?? 0;
	const solver = request.options?.solver ?? 'adam';
	const adam = solver === 'adam';
	const learningRate = adam ? 0.001 : (request.options?.learningRate ?? 0.001);
	const tolerance = request.options?.tol ?? 1e-6;
	const alpha = request.options?.alpha ?? 0;
	const earlyStopping = request.options?.earlyStopping ?? false;
	const patience = request.options?.nIterNoChange ?? 10;
	const restoreBest =
		validation !== null && (request.options?.restoreBestWeights ?? earlyStopping);
	const trackValidation = validation !== null && (earlyStopping || restoreBest);
	const l2Rate = alpha > 0 ? alpha / sampleCount : 0;
	// Every bias index of the flat parameter vector; biases are never decayed.
	const biasIndices = alpha > 0 ? mlpBiasIndices(layerSizes) : undefined;
	let bestValidation = Number.POSITIVE_INFINITY;
	let noImprovement = 0;
	let snapshot: Float64Array | null = null;
	let stopReason: MLPStopReason | null = null;
	const activation = request.options?.activation ?? 'relu';
	const history: Array<{ iteration: number; loss: number }> = [...(run.resume?.history ?? [])];
	const savedAdam =
		run.resume?.optimizerState?.solver === 'adam' ? run.resume.optimizerState : undefined;
	let firstMoment = savedAdam?.firstMoment.slice() ?? new Float64Array(count);
	let secondMoment = savedAdam?.secondMoment.slice() ?? new Float64Array(count);
	let adamStep = savedAdam?.step ?? 0;
	let previousLoss = run.resume?.history.at(-1)?.loss ?? Number.POSITIVE_INFINITY;
	for (let iteration = startIteration; iteration < iterations; iteration += 1) {
		throwIfCancelled(run);
		const tasks = shards.map((shard) => ({
			kind: 'mlp-gradient' as const,
			mode:
				request.algorithm === 'mlp-classifier'
					? ('classification' as const)
					: ('regression' as const),
			binaryClassification,
			activation,
			features: featureShard(trainFeatures, shard, featureColumns),
			targets: targetShard(trainTargets, shard, targetColumns),
			rows: shard.rows,
			columns: featureColumns,
			targetCount: outputCount,
			totalRows: sampleCount,
			liveStatistics: request.liveMetrics === true,
			state: { layerSizes, parameters: state }
		}));
		const partials = await pool.map(
			run.id,
			tasks,
			count + 1 + (request.liveMetrics ? (classifierRequest ? 1 : targetColumns) : 0),
			undefined,
			iteration
		);
		const divisor =
			request.algorithm === 'mlp-classifier' ? sampleCount : sampleCount * targetColumns;
		if (validation) {
			// Same pre-update parameters; gradients are discarded and only the loss partials are used.
			const validationPartials = await pool.map(
				run.id,
				validation.shards.map((shard) => ({
					kind: 'mlp-gradient' as const,
					mode: classifierRequest ? ('classification' as const) : ('regression' as const),
					binaryClassification,
					activation,
					features: featureShard(validation!.features, shard, featureColumns),
					targets: targetShard(validation!.targets, shard, targetColumns),
					rows: shard.rows,
					columns: featureColumns,
					targetCount: outputCount,
					totalRows: validation!.rows,
					state: { layerSizes, parameters: state }
				})),
				count + 1,
				undefined,
				iteration
			);
			let validationSum = 0;
			for (const partial of validationPartials) validationSum += partial[count]!;
			const validationLoss =
				validationSum /
				(classifierRequest ? validation.rows : validation.rows * targetColumns);
			validationHistory.push(validationLoss);
			if (trackValidation) {
				const finite = Number.isFinite(validationLoss);
				if (earlyStopping) {
					if (finite && validationLoss < bestValidation - tolerance) noImprovement = 0;
					else noImprovement += 1;
				}
				if (finite && validationLoss < bestValidation) {
					bestValidation = validationLoss;
					if (restoreBest) snapshot = state.slice();
				}
			}
			throwIfCancelled(run);
		}
		const update = {
			state,
			partials: request.liveMetrics
				? partials.map((partial) => partial.slice(0, count + 1))
				: partials,
			parameterCount: count,
			learningRate,
			lossDivisor: divisor,
			l1Rate: 0,
			l2Rate,
			...(biasIndices ? { unregularizedParameters: biasIndices } : {})
		};
		const penalty = biasIndices ? mlpL2Penalty(state, layerSizes, l2Rate) : 0;
		const reduced = adam
			? await pool.execute(
					run.id,
					{
						kind: 'adam-update',
						...update,
						firstMoment,
						secondMoment,
						step: adamStep + 1
					},
					3 * count + 1,
					iteration
				)
			: await pool.execute(
					run.id,
					{ kind: 'optimizer-update', ...update },
					count + 1,
					iteration
				);
		state = share(reduced.subarray(0, count), data.shared);
		const loss = penalty > 0 ? reduced[count]! + penalty : reduced[count]!;
		if (adam) {
			firstMoment = reduced.slice(count + 1, 2 * count + 1);
			secondMoment = reduced.slice(2 * count + 1);
			adamStep += 1;
			run.optimizerState = { solver: 'adam', step: adamStep, firstMoment, secondMoment };
		}
		history.push({ iteration, loss });
		const convergence = Math.abs(previousLoss - loss);
		const toleranceStop = tolerance > 0 && convergence <= tolerance;
		const earlyStop = !toleranceStop && earlyStopping && noImprovement >= patience;
		const stop = toleranceStop || earlyStop;
		if (stop) stopReason = toleranceStop ? 'tol' : 'early-stopping';
		progress(
			run,
			'training',
			0.15 + (0.8 * (iteration + 1)) / iterations,
			iteration + 1,
			iterations,
			stop || iteration + 1 === iterations,
			() => {
				if (!request.liveMetrics) return { loss };
				const gradient = sumFiniteVectors(
					partials.map((partial) => partial.slice(0, count))
				);
				const gradientNorm = gradient && finiteNorm(gradient);
				const statistics = sumFiniteVectors(
					partials.map((partial) => partial.slice(count + 1))
				);
				const trainingAccuracy =
					classifierRequest && statistics ? statistics[0]! / sampleCount : undefined;
				const trainingR2 =
					!classifierRequest && statistics && sst ? finiteR2(statistics, sst) : undefined;
				return {
					loss,
					...(gradientNorm !== undefined ? { gradientNorm } : {}),
					...(Number.isFinite(convergence) ? { convergence } : {}),
					...(trainingAccuracy !== undefined && Number.isFinite(trainingAccuracy)
						? { trainingAccuracy }
						: {}),
					...(trainingR2 !== undefined ? { trainingR2 } : {})
				};
			}
		);
		if (stop) break;
		previousLoss = loss;
	}
	// The snapshot exists only when a finite validation loss was seen, i.e. `bestEpoch_` is not null.
	const layers = trainedLayers(snapshot ?? state, layerSizes);
	const common = {
		layers,
		history,
		iterations: history.length,
		stopReason: stopReason ?? ('max-iter' as const),
		...(validation ? { validationLossCurve: validationHistory } : {})
	};
	return request.algorithm === 'mlp-classifier'
		? {
				algorithm: 'mlp-classifier',
				classLabels: [...request.classLabels],
				...common
			}
		: { algorithm: 'mlp-regressor', ...common };
}

/** Indices of every bias entry in the flat per-layer `[W row-major, b]` parameter vector. */
function mlpBiasIndices(layerSizes: readonly number[]): Uint32Array {
	const indices: number[] = [];
	let offset = 0;
	for (let layer = 0; layer + 1 < layerSizes.length; layer += 1) {
		const fanIn = layerSizes[layer]!;
		const fanOut = layerSizes[layer + 1]!;
		offset += fanIn * fanOut;
		for (let unit = 0; unit < fanOut; unit += 1) indices.push(offset + unit);
		offset += fanOut;
	}
	return Uint32Array.from(indices);
}

/** L2 penalty `(l2Rate / 2) * sum(W^2)` over weight entries only. */
function mlpL2Penalty(
	parameters: Float64Array,
	layerSizes: readonly number[],
	l2Rate: number
): number {
	let total = 0;
	let offset = 0;
	for (let layer = 0; layer + 1 < layerSizes.length; layer += 1) {
		const weights = layerSizes[layer]! * layerSizes[layer + 1]!;
		for (let index = offset; index < offset + weights; index += 1)
			total += parameters[index]! * parameters[index]!;
		offset += weights + layerSizes[layer + 1]!;
	}
	return (l2Rate / 2) * total;
}

async function trainKMeans(
	run: QueuedRun,
	pool: WorkerPool,
	data: PackedTrainingData,
	shards: Shard[],
	request: KMeansTrainingRequest
): Promise<TrainingResult> {
	const { nClusters } = request.options;
	const columns = request.data.featureCount;
	const maxIterations = request.options.maxIterations ?? 300;
	const tolerance = request.options.tolerance ?? 1e-4;
	const initialized = await pool.execute(
		run.id,
		{
			kind: 'kmeans-initialize',
			features: data.features,
			rows: request.data.sampleCount,
			columns,
			clusters: nClusters,
			randomState: request.options.randomState ?? 0
		},
		nClusters * columns + 1
	);
	let centers = share(initialized.slice(0, nClusters * columns), data.shared);
	const toleranceScale = initialized[nClusters * columns]!;
	let iterations = 0;
	for (let iteration = 0; iteration < maxIterations; iteration += 1) {
		throwIfCancelled(run);
		const partials = await kmeansAssignments(
			pool,
			run.id,
			data.features,
			shards,
			columns,
			centers,
			nClusters,
			iteration,
			true
		);
		const reduced = await pool.execute(
			run.id,
			{
				kind: 'kmeans-reduce',
				partials,
				shardRows: Uint32Array.from(shards, (shard) => shard.rows),
				centers,
				clusters: nClusters,
				columns
			},
			nClusters * columns + 2,
			iteration
		);
		centers = share(reduced.subarray(0, nClusters * columns), data.shared);
		iterations = iteration + 1;
		const inertia = reduced[nClusters * columns]!;
		const movement = reduced[nClusters * columns + 1]!;
		progress(
			run,
			'training',
			0.15 + (0.75 * iterations) / maxIterations,
			iterations,
			maxIterations,
			movement <= tolerance * toleranceScale || iteration + 1 === maxIterations,
			() => ({
				inertia,
				...(request.liveMetrics && Number.isFinite(movement)
					? { centroidShift: movement }
					: {})
			})
		);
		if (movement <= tolerance * toleranceScale) break;
	}
	const finalPartials = await kmeansAssignments(
		pool,
		run.id,
		data.features,
		shards,
		columns,
		centers,
		nClusters,
		iterations,
		false
	);
	const labelOffset = nClusters * columns + nClusters + 1;
	const labels = new Uint32Array(request.data.sampleCount);
	let rowOffset = 0;
	let inertia = 0;
	for (let index = 0; index < finalPartials.length; index += 1) {
		const partial = finalPartials[index]!;
		inertia += partial[nClusters * columns + nClusters]!;
		const rows = shards[index]!.rows;
		labels.set(Uint32Array.from(partial.subarray(labelOffset, labelOffset + rows)), rowOffset);
		rowOffset += rows;
	}
	return {
		algorithm: 'k-means',
		clusterCenters: tensor(centers.slice(), [nClusters, columns]),
		labels: tensor(labels, [labels.length]),
		inertia,
		iterations
	};
}

async function trainPca(
	run: QueuedRun,
	pool: WorkerPool,
	data: PackedTrainingData,
	shards: Shard[],
	request: PCATrainingRequest
): Promise<TrainingResult> {
	const rows = request.data.sampleCount;
	const columns = request.data.featureCount;
	const componentCount = request.options?.nComponents ?? Math.min(rows, columns);
	const center = request.options?.center ?? true;
	const scale = request.options?.scale ?? false;
	if (scale && !center)
		throw invalid('PCA scaling requires centering; set center: true when scale: true.');
	const momentTasks = shards.map((shard) => ({
		kind: 'pca-moments' as const,
		features: featureShard(data.features, shard, columns),
		rows: shard.rows,
		columns
	}));
	const moments = await pool.map(run.id, momentTasks, columns * 2, undefined, 0);
	progress(run, 'training', 0.35, 1, 4, true);
	const prepared = await pool.execute(
		run.id,
		{ kind: 'pca-prepare', partials: moments, rows, columns, scale },
		columns * 2,
		1
	);
	const mean = share(prepared.subarray(0, columns), data.shared);
	const standardDeviation = share(prepared.subarray(columns), data.shared);
	const covarianceTasks = shards.map((shard) => ({
		kind: 'pca-covariance' as const,
		features: featureShard(data.features, shard, columns),
		rows: shard.rows,
		columns,
		mean,
		standardDeviation,
		center,
		scale
	}));
	const covariance = await pool.map(run.id, covarianceTasks, columns * columns, undefined, 2);
	progress(run, 'training', 0.55, 2, 4, true);
	const decompositionLength = componentCount * columns + componentCount * 3 + columns;
	const decomposition = await pool.execute(
		run.id,
		{
			kind: 'pca-decompose',
			partials: covariance,
			rows,
			columns,
			components: componentCount,
			mean,
			center
		},
		decompositionLength,
		3
	);
	const componentLength = componentCount * columns;
	const components = share(decomposition.subarray(0, componentLength), data.shared);
	phase(run, 'transforming');
	const transformTasks = shards.map((shard) => ({
		kind: 'pca-transform' as const,
		features: featureShard(data.features, shard, columns),
		rows: shard.rows,
		columns,
		components,
		componentCount,
		mean,
		standardDeviation,
		center,
		scale
	}));
	const projected = await pool.map(
		run.id,
		transformTasks,
		0,
		(index) => shards[index]!.rows * componentCount,
		4
	);
	timingStage('pca-transform');
	const transformed = new Float64Array(rows * componentCount);
	let offset = 0;
	for (const values of projected) {
		transformed.set(values, offset);
		offset += values.length;
	}
	timingStage('pca-assembly');
	progress(run, 'transforming', 0.95, 4, 4, true);
	let cursor = componentLength;
	const explainedVariance = decomposition.slice(cursor, (cursor += componentCount));
	const explainedVarianceRatio = decomposition.slice(cursor, (cursor += componentCount));
	const singularValues = decomposition.slice(cursor, (cursor += componentCount));
	const reportedMean = decomposition.slice(cursor, cursor + columns);
	return {
		algorithm: 'pca',
		components: tensor(components.slice(), [componentCount, columns]),
		explainedVariance: tensor(explainedVariance, [componentCount]),
		explainedVarianceRatio: tensor(explainedVarianceRatio, [componentCount]),
		singularValues: tensor(singularValues, [componentCount]),
		mean: tensor(reportedMean, [columns]),
		standardDeviation: tensor(standardDeviation.slice(), [columns]),
		transformed: tensor(transformed, [rows, componentCount]),
		iterations: 1
	};
}

async function kmeansAssignments(
	pool: WorkerPool,
	runId: number,
	features: Float64Array,
	shards: Shard[],
	columns: number,
	centers: Float64Array,
	clusters: number,
	iteration: number,
	includeCandidates: boolean
): Promise<Float64Array[]> {
	const tasks = shards.map((shard) => ({
		kind: 'kmeans-assign' as const,
		features: featureShard(features, shard, columns),
		rows: shard.rows,
		rowOffset: shard.start,
		includeCandidates,
		columns,
		centers,
		clusters
	}));
	return pool.map(
		runId,
		tasks,
		0,
		(index) =>
			clusters * columns +
			clusters +
			1 +
			shards[index]!.rows +
			(includeCandidates ? Math.min(shards[index]!.rows, clusters) * (columns + 2) : 0),
		iteration
	);
}

type WorkerSlotResult =
	| { readonly kind: 'numeric'; readonly values: Float64Array }
	| { readonly kind: 'model'; readonly model: SVMModelState };

/** @internal */
export class WorkerPool {
	private readonly slots: WorkerSlot[] = [];
	private readonly slotBusy: boolean[] = [];
	private readonly slotWaiters: WorkerSlotWaiter[] = [];
	private taskId = 0;
	private cancelTimer?: ReturnType<typeof setTimeout>;
	private cancellationGrace?: Promise<void>;
	private resolveCancellationGrace?: () => void;
	private readonly cancelFlag: Int32Array | undefined;
	private readonly runtime: WorkerRuntime;
	private emit: (event: TrainingEvent) => void = () => undefined;
	private signal?: AbortSignal;

	getDiagnostics(): { readonly activeComputeWorkers: number; readonly queuedJobs: number } {
		const activeComputeWorkers = this.slotBusy.filter((busy) => busy).length;
		const queuedJobs = this.slotWaiters.length;
		return { activeComputeWorkers, queuedJobs };
	}

	constructor(
		private readonly size: number,
		private readonly shared: boolean,
		private readonly profile: WorkerProfile,
		private readonly backendIdentity: string
	) {
		this.runtime = profile === 'svm' ? 'svm' : 'numeric';
		this.cancelFlag = shared ? new Int32Array(new SharedArrayBuffer(4)) : undefined;
	}

	/**
	 * Check whether this pool can be reused for the requested worker and backend identity.
	 *
	 * @param size - Required number of compute workers.
	 * @param shared - Whether task buffers use shared memory.
	 * @param profile - Grouped worker profile required for the run.
	 * @param backendIdentity - Versioned backend set loaded by that profile.
	 * @returns True when every identity field matches and all slots are initialized.
	 * @throws This method does not throw.
	 * @example
	 * ```ts
	 * const reusable = pool.matches(2, true, 'linear', 'linear-regression-wasm@2');
	 * ```
	 */
	matches(
		size: number,
		shared: boolean,
		profile: WorkerProfile,
		backendIdentity: string
	): boolean {
		return (
			this.size === size &&
			this.shared === shared &&
			this.profile === profile &&
			this.backendIdentity === backendIdentity &&
			this.slots.length === size
		);
	}

	beginRun(emit: (event: TrainingEvent) => void, signal?: AbortSignal): void {
		this.emit = emit;
		this.signal = signal;
		if (this.cancelFlag) Atomics.store(this.cancelFlag, 0, 0);
	}

	async initialize(): Promise<void> {
		const attempts = await Promise.allSettled(
			Array.from({ length: this.size }, () => createWorkerSlot(this.profile))
		);
		const failure = attempts.find(
			(result): result is PromiseRejectedResult => result.status === 'rejected'
		);
		if (failure) {
			for (const result of attempts)
				if (result.status === 'fulfilled') result.value.terminate();
			this.terminate();
			throw normalizeStartupError(failure.reason);
		}
		this.slots.push(
			...attempts.map((result) => (result as PromiseFulfilledResult<WorkerSlot>).value)
		);
		this.slotBusy.push(...Array.from({ length: this.size }, () => false));
	}

	async map(
		runId: number,
		tasks: readonly WorkerTask[],
		outputLength: number,
		outputLengthAt?: (index: number) => number,
		iteration = 0
	): Promise<Float64Array[]> {
		return Promise.all(
			tasks.map((task, index) =>
				this.executeOn(runId, task, outputLengthAt?.(index) ?? outputLength, iteration)
			)
		);
	}

	async execute(
		runId: number,
		task: WorkerTask,
		outputLength: number,
		iteration = 0,
		onProgress?: (update: import('./worker-protocol').WorkerProgressUpdate) => void
	): Promise<Float64Array> {
		return this.executeOn(runId, task, outputLength, iteration, onProgress);
	}

	async executeModel(
		runId: number,
		task: SVMWorkerTask,
		onProgress?: (update: import('./worker-protocol').WorkerProgressUpdate) => void
	): Promise<SVMModelState> {
		return this.executeModelOn(runId, task, onProgress);
	}

	private async executeOn(
		runId: number,
		task: WorkerTask,
		outputLength: number,
		iteration: number,
		onProgress?: (update: import('./worker-protocol').WorkerProgressUpdate) => void
	): Promise<Float64Array> {
		const slotIndex = await this.acquireSlot();
		let result: WorkerSlotResult;
		try {
			result = await this.executeWithRetry(
				slotIndex,
				runId,
				task,
				outputLength,
				iteration,
				false,
				onProgress
			);
		} finally {
			this.releaseSlot(slotIndex);
		}
		if (result.kind !== 'numeric')
			throw new WorkerComputationError(
				'Worker returned a model where numeric output was expected.'
			);
		return result.values;
	}

	private async executeModelOn(
		runId: number,
		task: SVMWorkerTask,
		onProgress?: (update: import('./worker-protocol').WorkerProgressUpdate) => void
	): Promise<SVMModelState> {
		const slotIndex = await this.acquireSlot();
		let result: WorkerSlotResult;
		try {
			result = await this.executeWithRetry(slotIndex, runId, task, 0, 0, true, onProgress);
		} finally {
			this.releaseSlot(slotIndex);
		}
		if (result.kind !== 'model')
			throw new WorkerComputationError(
				'Worker returned numeric output where a model was expected.'
			);
		return result.model;
	}

	/** Lease one worker slot in FIFO order, waiting if every slot is occupied.
	 * @returns A promise for the acquired slot index.
	 * @throws {DOMException} With name `AbortError` if the parent run is cancelled.
	 * @example
	 * ```ts
	 * const slotIndex = await pool.acquireSlot();
	 * ```
	 * @internal
	 */
	private acquireSlot(): Promise<number> {
		if (this.signal?.aborted) return Promise.reject(createAbortError());
		if (this.slotWaiters.length === 0) {
			const available = this.slotBusy.findIndex((busy) => !busy);
			if (available >= 0) {
				this.slotBusy[available] = true;
				return Promise.resolve(available);
			}
		}
		return new Promise((resolve, reject) => {
			const waiter: WorkerSlotWaiter = { resolve, reject, signal: this.signal };
			waiter.abort = () => {
				const index = this.slotWaiters.indexOf(waiter);
				if (index >= 0) this.slotWaiters.splice(index, 1);
				reject(createAbortError());
			};
			waiter.signal?.addEventListener('abort', waiter.abort, { once: true });
			this.slotWaiters.push(waiter);
		});
	}

	/** Release a slot and transfer it to the oldest active waiter.
	 * @param slotIndex - Worker slot returned by {@link acquireSlot}.
	 * @returns Nothing.
	 * @throws This method does not throw.
	 * @example
	 * ```ts
	 * pool.releaseSlot(slotIndex);
	 * ```
	 * @internal
	 */
	private releaseSlot(slotIndex: number): void {
		if (slotIndex < 0 || slotIndex >= this.slotBusy.length) return;
		this.slotBusy[slotIndex] = false;
		while (this.slotWaiters.length > 0) {
			const waiter = this.slotWaiters.shift()!;
			waiter.signal?.removeEventListener('abort', waiter.abort!);
			if (waiter.signal?.aborted) {
				waiter.reject(createAbortError());
				continue;
			}
			this.slotBusy[slotIndex] = true;
			waiter.resolve(slotIndex);
			return;
		}
	}

	/** Reject queued operations when the pool terminates.
	 * @param error - Failure delivered to each queued operation.
	 * @returns Nothing.
	 * @throws This method does not throw.
	 * @example
	 * ```ts
	 * pool.rejectSlotWaiters(new Error('Worker pool closed.'));
	 * ```
	 * @internal
	 */
	private rejectSlotWaiters(error: unknown): void {
		for (const waiter of this.slotWaiters.splice(0)) {
			waiter.signal?.removeEventListener('abort', waiter.abort!);
			waiter.reject(error);
		}
	}

	private async executeWithRetry(
		slotIndex: number,
		runId: number,
		task: WorkerExecutionTask,
		outputLength: number,
		iteration: number,
		modelResult: boolean,
		onProgress?: (update: import('./worker-protocol').WorkerProgressUpdate) => void
	): Promise<WorkerSlotResult> {
		const taskId = ++this.taskId;
		for (let attempt = 0; attempt < 2; attempt += 1) {
			if (this.signal?.aborted) throw createAbortError();
			try {
				const execution = this.slots[slotIndex]!.execute(
					runId,
					taskId,
					attempt,
					iteration,
					task,
					outputLength,
					this.shared,
					this.cancelFlag,
					modelResult,
					onProgress
				);
				if (this.runtime === 'svm')
					void execution.then(
						() => {
							if (this.cancellationGrace) this.finishCancellationGrace();
						},
						() => {
							if (this.cancellationGrace) this.finishCancellationGrace();
						}
					);
				const result = await raceAbort(execution, this.signal);
				if (this.runtime === 'svm' && this.cancellationGrace)
					this.finishCancellationGrace();
				return result;
			} catch (error) {
				if (isAbort(error) || error instanceof WorkerComputationError) throw error;
				if (attempt === 1)
					throw new TrainingError(
						'worker-crashed',
						error instanceof Error ? error.message : String(error)
					);
				this.emit({
					type: 'warning',
					code: 'worker-retried',
					message: `Worker task ${taskId} failed and is being retried once.`
				});
				this.slots[slotIndex]?.terminate();
				this.slots[slotIndex] = await createWorkerSlot(this.profile);
			}
		}
		throw new TrainingError('worker-crashed', 'Worker retry was exhausted.');
	}

	cancel(runId: number): void {
		if (this.cancelFlag) Atomics.store(this.cancelFlag, 0, 1);
		for (const slot of this.slots) slot.cancel(runId);
		this.cancellationGrace = new Promise((resolve) => {
			this.resolveCancellationGrace = resolve;
		});
		this.cancelTimer = setTimeout(() => {
			this.cancelTimer = undefined;
			this.terminateSlots();
			this.finishCancellationGrace();
		}, CANCEL_GRACE_MS);
	}

	waitForCancellationGrace(): Promise<void> {
		return this.runtime === 'svm'
			? (this.cancellationGrace ?? Promise.resolve())
			: Promise.resolve();
	}

	terminate(): void {
		if (this.cancelTimer) clearTimeout(this.cancelTimer);
		this.cancelTimer = undefined;
		this.terminateSlots();
		this.rejectSlotWaiters(createAbortError());
		this.finishCancellationGrace();
	}

	private terminateSlots(): void {
		for (const slot of this.slots) slot.terminate();
		this.slots.length = 0;
		this.slotBusy.length = 0;
	}

	private finishCancellationGrace(): void {
		if (this.cancelTimer) clearTimeout(this.cancelTimer);
		this.cancelTimer = undefined;
		this.resolveCancellationGrace?.();
		this.resolveCancellationGrace = undefined;
		this.cancellationGrace = undefined;
	}
}

/** @internal */
export class WorkerSlot {
	private pending?: {
		readonly expected: 'ready' | 'result';
		readonly runId?: number;
		readonly taskId?: number;
		readonly iteration?: number;
		readonly attempt?: number;
		readonly output?: Float64Array;
		readonly modelResult?: boolean;
		readonly onProgress?: (update: import('./worker-protocol').WorkerProgressUpdate) => void;
		readonly resolve: (value: WorkerSlotResult) => void;
		readonly reject: (reason: unknown) => void;
	};

	constructor(
		private readonly worker: Worker,
		private readonly workerFile: string
	) {
		worker.addEventListener('message', (event: MessageEvent<WorkerResponseMessage>) =>
			this.receive(event.data)
		);
		worker.addEventListener('error', (event) => {
			const message =
				this.pending?.expected === 'ready'
					? `Compute worker ${this.workerFile} failed before it became ready. ${event.message || 'The browser provided no error details. Check the browser’s Network and Console panels for the worker script and its dependencies.'}`
					: event.message || 'Worker crashed.';
			this.fail(new Error(message));
		});
		worker.addEventListener('messageerror', () =>
			this.fail(new Error('Worker returned an unreadable message.'))
		);
	}

	static async create(profile: WorkerProfile): Promise<WorkerSlot> {
		if (typeof Worker === 'undefined') {
			throw new TrainingError(
				'environment-not-supported',
				'This browser does not support starting compute workers from the training orchestrator.'
			);
		}
		const workerFile = import.meta.url.endsWith('.ts')
			? `./training-worker-${profile}.ts`
			: `./training-worker-${profile}.js`;
		const slot = new WorkerSlot(
			new Worker(new URL(workerFile, import.meta.url), {
				type: 'module',
				name: `web-ml-training-${profile}`
			}),
			workerFile.slice(2)
		);
		try {
			await slot.initialize(profile === 'svm' ? 'svm' : 'numeric');
			return slot;
		} catch (error) {
			slot.terminate();
			throw error;
		}
	}

	private initialize(runtime: WorkerRuntime): Promise<void> {
		return new Promise((resolve, reject) => {
			const timer = setTimeout(
				() => this.fail(new Error('Worker initialization timed out.')),
				WORKER_STARTUP_TIMEOUT_MS
			);
			this.pending = {
				expected: 'ready',
				resolve: () => {
					clearTimeout(timer);
					resolve();
				},
				reject: (error) => {
					clearTimeout(timer);
					reject(error);
				}
			};
			this.worker.postMessage({ type: 'initialize', version: 2, runtime });
		});
	}

	execute(
		runId: number,
		taskId: number,
		attempt: number,
		iteration: number,
		task: WorkerExecutionTask,
		outputLength: number,
		shared: boolean,
		cancelFlag?: Int32Array,
		modelResult = false,
		onProgress?: (update: import('./worker-protocol').WorkerProgressUpdate) => void
	): Promise<WorkerSlotResult> {
		return new Promise((resolve, reject) => {
			let output: Float64Array | undefined;
			try {
				output =
					shared && !modelResult
						? new Float64Array(new SharedArrayBuffer(outputLength * 8))
						: undefined;
			} catch (error) {
				reject(
					new WorkerComputationError(
						error instanceof Error
							? `Out of memory: ${error.message}`
							: 'Out of memory.'
					)
				);
				return;
			}
			this.pending = {
				expected: 'result',
				runId,
				taskId,
				iteration,
				attempt,
				output,
				modelResult,
				onProgress,
				resolve,
				reject
			};
			const clonedTask = shared ? task : cloneTaskViews(task);
			const transfer = shared && !modelResult ? [] : collectTransferables(clonedTask);
			this.worker.postMessage(
				{
					type: 'execute',
					version: 2,
					runId,
					taskId,
					iteration,
					attempt,
					task: clonedTask,
					output: output
						? { runId, taskId, iteration, attempt, values: output }
						: undefined,
					modelResult,
					cancelFlag
				},
				transfer
			);
		});
	}

	cancel(runId: number): void {
		this.worker.postMessage({ type: 'cancel', version: 2, runId });
	}

	terminate(): void {
		this.worker.terminate();
		this.fail(new Error('Worker terminated.'));
	}

	private receive(message: WorkerResponseMessage): void {
		const pending = this.pending;
		if (!pending) return;
		if (!message || message.version !== 2) {
			if (pending.expected === 'ready')
				this.fail(new Error('Worker returned a malformed protocol message.'));
			return;
		}
		if (pending.expected === 'ready') {
			if (message.type !== 'ready')
				return this.fail(new Error('Worker initialization protocol failed.'));
			this.pending = undefined;
			pending.resolve({ kind: 'numeric', values: new Float64Array() });
			return;
		}
		if (message.type === 'ready') return;
		if (
			message.runId !== pending.runId ||
			message.taskId !== pending.taskId ||
			message.iteration !== pending.iteration ||
			message.attempt !== pending.attempt
		)
			return;
		if (message.type === 'progress') {
			if (
				Number.isSafeInteger(message.completed) &&
				Number.isSafeInteger(message.total) &&
				message.completed >= 0 &&
				message.total >= 0 &&
				message.completed <= message.total &&
				(message.force === undefined || typeof message.force === 'boolean') &&
				(message.metrics === undefined ||
					(typeof message.metrics === 'object' &&
						message.metrics !== null &&
						!Array.isArray(message.metrics) &&
						Object.values(message.metrics).every(Number.isFinite)))
			)
				pending.onProgress?.(message);
			return;
		}
		this.pending = undefined;
		if (message.type === 'cancelled') {
			pending.reject(createAbortError());
			return;
		}
		if (message.type === 'error') pending.reject(new WorkerComputationError(message.message));
		else if (pending.output) pending.resolve({ kind: 'numeric', values: pending.output });
		else if (pending.modelResult && message.model)
			pending.resolve({ kind: 'model', model: message.model });
		else if (!pending.modelResult && message.values instanceof Float64Array)
			pending.resolve({ kind: 'numeric', values: message.values });
		else pending.reject(new Error('Worker result did not contain the expected output.'));
	}

	private fail(error: Error): void {
		const pending = this.pending;
		this.pending = undefined;
		pending?.reject(error);
	}
}

class WorkerComputationError extends Error {}

async function createWorkerSlot(profile: WorkerProfile): Promise<WorkerSlot> {
	let lastError: unknown;
	for (let attempt = 0; attempt < 2; attempt += 1) {
		try {
			return await WorkerSlot.create(profile);
		} catch (error) {
			lastError = error;
		}
	}
	throw normalizeStartupError(lastError);
}

function normalizeStartupError(error: unknown): TrainingError {
	return error instanceof TrainingError
		? error
		: new TrainingError(
				'worker-startup-failed',
				error instanceof Error ? error.message : String(error)
			);
}

export function validateMetadata(request: TrainingRequest): void {
	const { data } = request;
	if (request.algorithm === 'hyperparameter-tuning' && 'liveMetrics' in request)
		throw invalid('liveMetrics is not supported for tuning.');
	if (request.liveMetrics !== undefined && typeof request.liveMetrics !== 'boolean')
		throw invalid('liveMetrics must be boolean.');
	if (request.algorithm === 'pca-pipeline' && 'liveMetrics' in request.estimator)
		throw invalid('Pipeline estimator must not contain liveMetrics.');
	if (
		request.algorithm === 'hyperparameter-tuning' &&
		request.pipelineEstimator &&
		'liveMetrics' in request.pipelineEstimator
	)
		throw invalid('Pipeline estimator must not contain liveMetrics.');
	const validation = (
		request as TrainingRequest & { readonly validation?: import('./types').ValidationOptions }
	).validation;
	if (validation !== undefined) {
		if (
			request.algorithm === 'k-means' ||
			request.algorithm === 'pca' ||
			request.algorithm === 'hyperparameter-tuning'
		)
			throw invalid('Validation is supported only for supervised training.');
		if (!validation || typeof validation !== 'object' || !validation.data)
			throw invalid('Validation data is required.');
		const held = validation.data;
		if (
			!Number.isSafeInteger(held.sampleCount) ||
			held.sampleCount < 1 ||
			held.featureCount !== data.featureCount ||
			held.targetCount !== data.targetCount ||
			!Number.isSafeInteger(held.sampleCount * held.featureCount * 8) ||
			!Number.isSafeInteger(held.sampleCount * held.targetCount * 8)
		)
			throw invalid('Validation dimensions must match training dimensions.');
		if (
			validation.completeMetrics !== undefined &&
			typeof validation.completeMetrics !== 'boolean'
		)
			throw invalid('completeMetrics must be boolean.');
		const target =
			request.algorithm === 'pca-pipeline'
				? ({ ...request.estimator, data } as NonTuningTrainingRequest)
				: request;
		if (validation.positiveLabel !== undefined) {
			const labels = classLabelsFor(target);
			if (
				!isClassifierAlgorithm(target.algorithm) ||
				(target.algorithm === 'logistic-regression' && target.options?.multiLabel) ||
				!labels ||
				labels.length > 2 ||
				!labels.includes(validation.positiveLabel)
			)
				throw invalid('positiveLabel must identify a configured binary class.');
		}
	}
	validateOptionKeys(request);
	if (!Number.isInteger(data.sampleCount) || data.sampleCount < 1)
		throw invalid('sampleCount must be a positive integer.');
	if (!Number.isInteger(data.featureCount) || data.featureCount < 1)
		throw invalid('featureCount must be a positive integer.');
	if (!Number.isInteger(data.targetCount) || data.targetCount < 0)
		throw invalid('targetCount must be a non-negative integer.');
	if (!Number.isSafeInteger(data.sampleCount * data.featureCount * 8))
		throw invalid('The declared feature tensor is too large.');
	if (!Number.isSafeInteger(data.sampleCount * data.targetCount * 8))
		throw invalid('The declared target tensor is too large.');
	validatePreprocessingMetadata(request);
	if (request.algorithm === 'pca-pipeline') {
		if (
			'options' in request.estimator &&
			request.estimator.options &&
			'categoricalFeatures' in request.estimator.options &&
			request.estimator.options.categoricalFeatures != null
		)
			throw invalid('PCA pipeline estimators cannot use categoricalFeatures.');
		if ('validation' in request.estimator || 'data' in request.estimator)
			throw invalid('Pipeline estimator must not contain data or validation.');
		if ((request.estimator as { readonly algorithm: string }).algorithm === 'multinomial-nb')
			throw invalid(
				'PCA pipelines do not support MultinomialNB because PCA scores can be negative.'
			);
		const pcaOptions = request.pcaOptions ?? {};
		for (const option of Object.keys(pcaOptions))
			if (option !== 'nComponents' && option !== 'center' && option !== 'scale')
				throw invalid(`Unsupported PCA option: ${option}.`);
		if (pcaOptions.center !== undefined && typeof pcaOptions.center !== 'boolean')
			throw invalid('center must be boolean.');
		if (pcaOptions.scale !== undefined && typeof pcaOptions.scale !== 'boolean')
			throw invalid('scale must be boolean.');
		if (data.sampleCount < 2) throw invalid('PCA requires at least two samples.');
		if (pcaOptions.scale && pcaOptions.center === false)
			throw invalid('PCA scaling requires centering; set center: true when scale: true.');
		if (request.preprocessing) {
			// The encoded width is unknown until the training rows are fitted; the encoded child
			// request repeats these checks then. Keep the width-independent ones.
			if (
				pcaOptions.nComponents !== undefined &&
				(!Number.isInteger(pcaOptions.nComponents) ||
					pcaOptions.nComponents < 1 ||
					pcaOptions.nComponents > data.sampleCount)
			)
				throw invalid('PCA nComponents is outside the valid range.');
			validateMetadata({
				...request.estimator,
				data: { ...data, featureCount: pcaOptions.nComponents ?? 1 }
			} as NonTuningTrainingRequest);
			return;
		}
		const componentCount =
			pcaOptions.nComponents ?? Math.min(data.sampleCount, data.featureCount);
		if (
			!Number.isInteger(componentCount) ||
			componentCount < 1 ||
			componentCount > Math.min(data.sampleCount, data.featureCount)
		)
			throw invalid('PCA nComponents is outside the valid range.');
		const estimatorRequest = {
			...request.estimator,
			data: { ...data, featureCount: componentCount }
		} as NonTuningTrainingRequest;
		validateMetadata(estimatorRequest);
		return;
	}
	if (request.algorithm === 'hyperparameter-tuning') {
		if (
			Object.keys(request.searchSpace).some(
				(key) => key === 'categoricalFeatures' || key === 'estimator.categoricalFeatures'
			)
		)
			throw invalid('categoricalFeatures cannot be searched.');
		if (!Number.isInteger(request.trainingSampleCount) || request.trainingSampleCount < 1)
			throw invalid('trainingSampleCount must be a positive integer.');
		const innerCrossValidation = request.innerFoldAssignments !== undefined;
		if (innerCrossValidation) {
			if (
				request.validationSampleCount !== 0 ||
				request.trainingSampleCount !== data.sampleCount ||
				request.innerFoldAssignments!.length !== data.sampleCount
			)
				throw invalid(
					'Fold-aware tuning requires the complete dataset as trainingData, no holdout rows, and one fold ID per row.'
				);
		} else {
			if (
				!Number.isInteger(request.validationSampleCount) ||
				request.validationSampleCount < 1
			)
				throw invalid('validationSampleCount must be a positive integer.');
			if (request.trainingSampleCount + request.validationSampleCount !== data.sampleCount)
				throw invalid(
					'Training and validation sample counts must sum to data.sampleCount.'
				);
		}
		const estimator =
			request.targetAlgorithm === 'pca-pipeline'
				? request.pipelineEstimator?.algorithm
				: request.targetAlgorithm;
		if (
			estimator === 'gaussian-nb' ||
			estimator === 'multinomial-nb' ||
			estimator === 'bernoulli-nb'
		)
			assertOriginalClassOptions(request);
		validateTuningRequest(request);
		const representative = {
			...request.baseOptions,
			...sampleSearchSpace(request.searchSpace, () => 0.5)
		};
		// An opt-in search keeps the raw-width component checks for its encoded-width preflight.
		const candidateFor = (
			options: Readonly<Record<string, unknown>>
		): NonTuningTrainingRequest => {
			const candidate = createCandidateRequest(request, options, request.trainingSampleCount);
			return request.preprocessing
				? ({
						...candidate,
						preprocessing: request.preprocessing
					} as NonTuningTrainingRequest)
				: candidate;
		};
		validateMetadata(candidateFor(representative));
		for (const [key, rawDomain] of Object.entries(request.searchSpace)) {
			const domain = rawDomain as {
				readonly kind?: string;
				readonly values?: readonly unknown[];
				readonly min?: unknown;
				readonly max?: unknown;
			};
			const values = domain.kind === 'categorical' ? domain.values : [domain.min, domain.max];
			for (const value of values ?? [])
				validateMetadata(candidateFor({ ...representative, [key]: value }));
		}
		return;
	}
	const targetFree = request.algorithm === 'k-means' || request.algorithm === 'pca';
	if (targetFree && data.targetCount !== 0)
		throw invalid(`${request.algorithm} requires targetCount to be zero.`);
	if (!targetFree && data.targetCount < 1)
		throw invalid(`${request.algorithm} requires targets.`);
	if (
		request.algorithm !== 'mlp-regressor' &&
		targetFree === false &&
		request.algorithm !== 'logistic-regression' &&
		data.targetCount !== 1
	)
		throw invalid(`${request.algorithm} requires targetCount to be one.`);
	if (request.algorithm === 'logistic-regression') {
		const labels = request.classLabels ?? [0, 1];
		const expectedTargets = request.options?.multiLabel ? labels.length : 1;
		if (data.targetCount !== expectedTargets)
			throw invalid(
				request.options?.multiLabel
					? 'Multi-label LogisticRegression targetCount must match classLabels.'
					: 'Single-label LogisticRegression requires targetCount to be one.'
			);
	}
	if (isClassifierAlgorithm(request.algorithm)) {
		const labels = classLabelsFor(request);
		const minimumLabels = request.algorithm === 'decision-tree-classifier' ? 1 : 2;
		if (!labels || labels.length < minimumLabels)
			throw invalid(
				`${request.algorithm} requires at least ${minimumLabels} class label(s).`
			);
		if (!labels.every(isClassificationLabel))
			throw invalid(
				`${request.algorithm} classLabels must be finite string, number, or boolean labels.`
			);
		if (new Set(labels).size !== labels.length)
			throw invalid(`${request.algorithm} classLabels must be unique.`);
		if (request.algorithm === 'logistic-regression' && labels.length < 2)
			throw invalid('LogisticRegression requires at least two class labels.');
	}
	if (request.algorithm === 'support-vector-classifier') {
		if (request.classLabels.length < 2)
			throw invalid('SVC requires at least two class labels.');
		if (!request.classLabels.every(isClassificationLabel))
			throw invalid('SVC classLabels must be finite string, number, or boolean labels.');
		if (new Set(request.classLabels).size !== request.classLabels.length)
			throw invalid('SVC classLabels must be unique.');
		try {
			validateSVMOptions('svc', request.options ?? {});
		} catch (error) {
			throw invalid(error instanceof Error ? error.message : String(error));
		}
		assertClassWeight(request.options?.classWeight, request.classLabels);
	}
	if (request.algorithm === 'support-vector-regressor') {
		try {
			validateSVMOptions('svr', request.options ?? {});
		} catch (error) {
			throw invalid(error instanceof Error ? error.message : String(error));
		}
	}
	if (request.algorithm === 'k-means' && request.options.nClusters > data.sampleCount)
		throw invalid('nClusters cannot exceed sampleCount.');
	if (request.algorithm === 'pca') {
		if (data.sampleCount < 2) throw invalid('PCA requires at least two samples.');
		if (request.options?.scale && request.options.center === false)
			throw invalid('PCA scaling requires centering; set center: true when scale: true.');
		const count = request.options?.nComponents ?? Math.min(data.sampleCount, data.featureCount);
		const upper = request.preprocessing
			? data.sampleCount
			: Math.min(data.sampleCount, data.featureCount);
		if (
			(request.options?.nComponents !== undefined || !request.preprocessing) &&
			(!Number.isInteger(count) || count < 1 || count > upper)
		)
			throw invalid('PCA nComponents is outside the valid range.');
	}
	validateAlgorithmOptions(request);
}

/** Validate the opt-in `preprocessing` field and the placement of any embedded schema.
 * @param request - Request whose data dimensions have already been checked.
 * @returns Nothing.
 * @throws {TrainingError} With `invalid-request` for a malformed schema, a width that differs from
 * the declared feature count, a second schema inside a PCA pipeline estimator, or tuning use before
 * the tuning path supports it.
 * @example
 * ```ts
 * validatePreprocessingMetadata(request);
 * ```
 * @internal
 */
function validatePreprocessingMetadata(request: TrainingRequest): void {
	const embedded =
		request.algorithm === 'pca-pipeline'
			? request.estimator
			: request.algorithm === 'hyperparameter-tuning'
				? request.pipelineEstimator
				: undefined;
	if (embedded && Object.prototype.hasOwnProperty.call(embedded, 'preprocessing'))
		throw invalid(
			'preprocessing belongs to the outer request, not its embedded pipeline estimator.'
		);
	const hasField = Object.prototype.hasOwnProperty.call(request, 'preprocessing');
	if (!hasField || request.preprocessing === undefined) return;
	assertTabularOptions(request.preprocessing, request.data.featureCount);
}

function validateAlgorithmOptions(request: TrainingRequest): void {
	if (request.algorithm === 'linear-regression') {
		if (request.options?.loss !== undefined && request.options.loss !== 'squared_error')
			throw invalid('Only squared_error loss is supported.');
		if (
			request.options?.penalty !== undefined &&
			request.options.penalty !== 'none' &&
			request.options.penalty !== 'l2'
		)
			throw invalid('Only none and l2 penalties are supported.');
		if (
			request.options?.solver !== undefined &&
			request.options.solver !== 'ols' &&
			request.options.solver !== 'sgd' &&
			request.options.solver !== 'adam'
		)
			throw invalid('solver must be ols, sgd, or adam.');
		if (
			request.options?.solver === 'adam' &&
			request.options.learningRate !== undefined &&
			request.options.learningRate !== 0.001
		)
			throw invalid('Adam uses the fixed learningRate 0.001.');
		positive(request.options?.learningRate ?? 0.01, 'learningRate');
		positiveInteger(
			request.options?.maxIter ?? request.options?.maxIterations ?? 1000,
			'maxIter'
		);
		nonNegative(request.options?.tol ?? request.options?.tolerance ?? 1e-6, 'tol');
		nonNegative(request.options?.alpha ?? 1, 'alpha');
		if (
			request.options?.fitIntercept !== undefined &&
			typeof request.options.fitIntercept !== 'boolean'
		)
			throw invalid('fitIntercept must be boolean.');
		return;
	}
	if (request.algorithm === 'polynomial-regression') {
		positiveInteger(request.options?.degree ?? 2, 'degree');
		if (
			request.options?.interactionOnly !== undefined &&
			typeof request.options.interactionOnly !== 'boolean'
		)
			throw invalid('interactionOnly must be boolean.');
		if (
			request.options?.includeBias !== undefined &&
			typeof request.options.includeBias !== 'boolean'
		)
			throw invalid('includeBias must be boolean.');
		validateLinearOptions(request.options ?? {});
		return;
	}
	if (request.algorithm === 'logistic-regression') {
		if (
			request.options?.multiClass !== undefined &&
			request.options.multiClass !== 'ovr' &&
			request.options.multiClass !== 'multinomial'
		)
			throw invalid("multiClass must be 'ovr' or 'multinomial'.");
		if (request.options?.multiClass === 'multinomial' && request.options.multiLabel === true)
			throw invalid(MULTINOMIAL_MULTI_LABEL_MESSAGE);
		if (
			request.options?.penalty !== undefined &&
			!['none', 'l1', 'l2', 'elasticnet'].includes(request.options.penalty)
		)
			throw invalid('penalty must be none, l1, l2, or elasticnet.');
		const solver = request.options?.solver ?? 'adam';
		if (!['sgd', 'adam', 'lbfgs', 'coordinate_descent'].includes(solver))
			throw invalid('solver must be sgd, adam, lbfgs, or coordinate_descent.');
		if (
			solver === 'lbfgs' &&
			request.options?.penalty !== undefined &&
			request.options.penalty !== 'none' &&
			request.options.penalty !== 'l2'
		)
			throw invalid('L-BFGS supports only none and l2 penalties.');
		if (
			solver === 'adam' &&
			request.options?.learningRate !== undefined &&
			request.options.learningRate !== 0.001
		)
			throw invalid('Adam uses the fixed learningRate 0.001.');
		if (
			(solver === 'lbfgs' || solver === 'coordinate_descent') &&
			request.options?.learningRate !== undefined
		)
			throw invalid(`${solver} does not accept learningRate.`);
		positive(request.options?.C ?? 1, 'C');
		const l1Ratio = request.options?.l1Ratio ?? 0.5;
		if (!Number.isFinite(l1Ratio) || l1Ratio < 0 || l1Ratio > 1)
			throw invalid('l1Ratio must be between zero and one.');
		if (
			request.options?.multiLabel !== undefined &&
			typeof request.options.multiLabel !== 'boolean'
		)
			throw invalid('multiLabel must be boolean.');
		assertClassWeight(request.options?.classWeight, request.classLabels ?? [0, 1]);
		positive(request.options?.learningRate ?? 0.01, 'learningRate');
		positiveInteger(
			request.options?.nIterations ?? request.options?.maxIter ?? 1000,
			'nIterations'
		);
		nonNegative(
			request.options?.tol ?? (solver === 'sgd' || solver === 'adam' ? 1e-6 : 1e-4),
			'tol'
		);
		if (
			request.options?.fitIntercept !== undefined &&
			typeof request.options.fitIntercept !== 'boolean'
		)
			throw invalid('fitIntercept must be boolean.');
		const threshold = request.options?.threshold ?? 0.5;
		if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1)
			throw invalid('threshold must be between zero and one.');
		if (request.classLabels && request.classLabels[0] === request.classLabels[1])
			throw invalid('Logistic classLabels must be distinct.');
		return;
		return;
	}
	if (request.algorithm === 'mlp-regressor' || request.algorithm === 'mlp-classifier') {
		const solver = request.options?.solver ?? 'adam';
		if (solver !== 'sgd' && solver !== 'adam') throw invalid('solver must be sgd or adam.');
		if (
			solver === 'adam' &&
			request.options?.learningRate !== undefined &&
			request.options.learningRate !== 0.001
		)
			throw invalid('Adam uses the fixed learningRate 0.001.');
		positive(request.options?.learningRate ?? 0.001, 'learningRate');
		positiveInteger(request.options?.maxIter ?? 200, 'maxIter');
		nonNegative(request.options?.tol ?? 1e-6, 'tol');
		const activation = request.options?.activation ?? 'relu';
		if (!['identity', 'logistic', 'tanh', 'relu'].includes(activation))
			throw invalid('activation is unsupported.');
		if (
			request.options?.randomState !== undefined &&
			!Number.isFinite(request.options.randomState)
		)
			throw invalid('randomState must be finite.');
		const validationFraction = request.options?.validationFraction;
		if (
			validationFraction !== undefined &&
			validationFraction !== null &&
			(typeof validationFraction !== 'number' ||
				!Number.isFinite(validationFraction) ||
				validationFraction <= 0 ||
				validationFraction >= 1)
		)
			throw invalid('validationFraction must be a finite number strictly between 0 and 1.');
		const { alpha, earlyStopping, nIterNoChange, restoreBestWeights } = request.options ?? {};
		if (
			alpha !== undefined &&
			(typeof alpha !== 'number' || !Number.isFinite(alpha) || alpha < 0)
		)
			throw invalid('alpha must be a non-negative finite number.');
		if (earlyStopping !== undefined && typeof earlyStopping !== 'boolean')
			throw invalid('earlyStopping must be a boolean.');
		if (restoreBestWeights !== undefined && typeof restoreBestWeights !== 'boolean')
			throw invalid('restoreBestWeights must be a boolean.');
		if (
			nIterNoChange !== undefined &&
			(typeof nIterNoChange !== 'number' ||
				!Number.isInteger(nIterNoChange) ||
				nIterNoChange < 1)
		)
			throw invalid('nIterNoChange must be an integer of at least 1.');
		if (earlyStopping === true && (validationFraction ?? null) === null)
			throw invalid('earlyStopping requires validationFraction.');
		if (restoreBestWeights === true && (validationFraction ?? null) === null)
			throw invalid('restoreBestWeights requires validationFraction.');
		if (
			request.algorithm === 'mlp-classifier' &&
			new Set(request.classLabels).size !== request.classLabels.length
		)
			throw invalid('classLabels must be unique.');
		return;
	}
	if (
		request.algorithm === 'decision-tree-classifier' ||
		request.algorithm === 'decision-tree-regressor'
	) {
		const options = request.options ?? {};
		const categoricalFeatures = options.categoricalFeatures;
		if (categoricalFeatures != null) {
			if (!Array.isArray(categoricalFeatures)) {
				const source = categoricalFeatures as { readonly sourceColumns?: unknown };
				const names = source.sourceColumns;
				if (
					!request.preprocessing ||
					!Array.isArray(names) ||
					names.length === 0 ||
					names.some((name) => typeof name !== 'string') ||
					new Set(names).size !== names.length ||
					Object.keys(source).some((key) => key !== 'sourceColumns')
				)
					throw invalid(
						'categoricalFeatures sourceColumns require unique source names and preprocessing.'
					);
				for (const name of names) {
					const column = request.preprocessing.columns.find(
						(entry) => entry.name === name
					);
					const overrides = request.preprocessing.columnOptions;
					const option =
						overrides && Object.prototype.propertyIsEnumerable.call(overrides, name)
							? overrides[name]
							: undefined;
					if (
						column?.kind !== 'categorical' ||
						option?.kind !== 'categorical' ||
						option.encoding?.kind !== 'ordinal' ||
						(option.scaling ?? 'none') !== 'none' ||
						option.encoding.order.length > 256 ||
						(option.encoding.unknownValue !== undefined &&
							Number.isInteger(option.encoding.unknownValue) &&
							option.encoding.unknownValue >= 0 &&
							option.encoding.unknownValue <= 255)
					)
						throw invalid(
							`Source column ${name} must use unscaled ordinal encoding with at most 256 levels and an out-of-range unknownValue.`
						);
				}
			} else if (
				Array.from(categoricalFeatures).some(
					(index) =>
						!Number.isInteger(index) ||
						index < 0 ||
						(request.preprocessing === undefined && index >= request.data.featureCount)
				) ||
				new Set(categoricalFeatures).size !== categoricalFeatures.length
			)
				throw invalid(
					'categoricalFeatures must contain unique valid input column indices.'
				);
		}
		if (options.maxDepth !== undefined && options.maxDepth !== null)
			positiveInteger(options.maxDepth, 'maxDepth');
		if (!validTreeMinimum(options.minSamplesSplit ?? 2, 2))
			throw invalid('minSamplesSplit must be an integer >= 2 or a number in (0, 1).');
		if (!validTreeMinimum(options.minSamplesLeaf ?? 1, 1))
			throw invalid('minSamplesLeaf must be an integer >= 1 or a number in (0, 1).');
		nonNegative(options.minImpurityDecrease ?? 0, 'minImpurityDecrease');
		nonNegative(options.ccpAlpha ?? 0, 'ccpAlpha');
		if (
			options.maxLeafNodes != null &&
			(!Number.isInteger(options.maxLeafNodes) || options.maxLeafNodes < 2)
		)
			throw invalid('maxLeafNodes must be an integer >= 2 or null.');
		if (request.algorithm === 'decision-tree-classifier')
			assertClassWeight(request.options?.classWeight, request.classLabels);
		if (
			request.algorithm === 'decision-tree-classifier' &&
			options.criterion !== undefined &&
			!['gini', 'entropy', 'log_loss'].includes(options.criterion)
		)
			throw invalid('Unsupported decision-tree classifier criterion.');
		if (
			request.algorithm === 'decision-tree-regressor' &&
			options.criterion !== undefined &&
			!['squared_error', 'friedman_mse', 'absolute_error', 'poisson'].includes(
				options.criterion
			)
		)
			throw invalid('Unsupported decision-tree regressor criterion.');
		return;
	}
	if (
		request.algorithm === 'k-neighbors-classifier' ||
		request.algorithm === 'k-neighbors-regressor'
	) {
		const options = request.options ?? {};
		positiveInteger(options.nNeighbors ?? 5, 'nNeighbors');
		if (!['brute', 'kd_tree', 'ball_tree'].includes(options.algorithm ?? 'brute'))
			throw invalid('Unsupported neighbor algorithm.');
		if (!Number.isSafeInteger(options.leafSize ?? 30) || (options.leafSize ?? 30) < 1)
			throw invalid('leafSize must be a positive safe integer.');
		if (options.algorithm && options.algorithm !== 'brute') {
			try {
				neighborIndexLayout(
					request.data.sampleCount,
					request.data.featureCount,
					options.leafSize ?? 30,
					options.algorithm
				);
			} catch {
				throw invalid('Neighbour index dimensions exceed safe allocation limits.');
			}
		}
		if (
			options.weights !== undefined &&
			options.weights !== 'uniform' &&
			options.weights !== 'distance'
		)
			throw invalid('weights must be uniform or distance.');
		if (
			options.metric !== undefined &&
			!['minkowski', 'euclidean', 'manhattan'].includes(options.metric)
		)
			throw invalid('Unsupported neighbor distance metric.');
		if (options.p !== undefined && (!Number.isFinite(options.p) || options.p < 1))
			throw invalid('p must be a finite number greater than or equal to one.');
		if ((options.nNeighbors ?? 5) > request.data.sampleCount)
			throw invalid('nNeighbors cannot exceed sampleCount.');
		return;
	}
	if (request.algorithm === 'gaussian-nb') {
		const options = request.options ?? {};
		nonNegative(options.varSmoothing ?? 1e-9, 'varSmoothing');
		const axis = request.classLabels ?? null;
		validatePriorArray(options.classPrior, 'classPrior', axis);
		validatePriorArray(options.priors, 'priors', axis);
		return;
	}
	if (request.algorithm === 'multinomial-nb' || request.algorithm === 'bernoulli-nb') {
		const options = request.options ?? {};
		nonNegative(options.alpha ?? 1, 'alpha');
		if (options.forceAlpha !== undefined && typeof options.forceAlpha !== 'boolean')
			throw invalid('forceAlpha must be boolean.');
		if (options.fitPrior !== undefined && typeof options.fitPrior !== 'boolean')
			throw invalid('fitPrior must be boolean.');
		validatePriorArray(options.classPrior, 'classPrior', request.classLabels ?? null);
		if (request.algorithm === 'bernoulli-nb') {
			const binarize = request.options?.binarize;
			if (binarize !== undefined && binarize !== null && !Number.isFinite(binarize))
				throw invalid('binarize must be finite or null.');
		}
		return;
	}
	if (request.algorithm === 'k-means') {
		positiveInteger(request.options.nClusters, 'nClusters');
		positiveInteger(request.options.maxIterations ?? 300, 'maxIterations');
		nonNegative(request.options.tolerance ?? 1e-4, 'tolerance');
		if (
			request.options.randomState !== undefined &&
			!Number.isFinite(request.options.randomState)
		)
			throw invalid('randomState must be finite.');
		return;
	}
	if (request.algorithm === 'pca') {
		if (request.options?.center !== undefined && typeof request.options.center !== 'boolean')
			throw invalid('center must be boolean.');
		if (request.options?.scale !== undefined && typeof request.options.scale !== 'boolean')
			throw invalid('scale must be boolean.');
	}
}

function validateLinearOptions(
	options: NonNullable<Extract<TrainingRequest, { algorithm: 'linear-regression' }>['options']>
): void {
	if (options.loss !== undefined && options.loss !== 'squared_error')
		throw invalid('Only squared_error loss is supported.');
	if (options.penalty !== undefined && options.penalty !== 'none' && options.penalty !== 'l2')
		throw invalid('Only none and l2 penalties are supported.');
	if (
		options.solver !== undefined &&
		options.solver !== 'ols' &&
		options.solver !== 'sgd' &&
		options.solver !== 'adam'
	)
		throw invalid('solver must be ols, sgd, or adam.');
	if (
		options.solver === 'adam' &&
		options.learningRate !== undefined &&
		options.learningRate !== 0.001
	)
		throw invalid('Adam uses the fixed learningRate 0.001.');
	positive(options.learningRate ?? 0.01, 'learningRate');
	positiveInteger(options.maxIter ?? options.maxIterations ?? 1000, 'maxIter');
	nonNegative(options.tol ?? options.tolerance ?? 1e-6, 'tol');
	nonNegative(options.alpha ?? 1, 'alpha');
}

function validatePriorArray(
	values: unknown,
	name: string,
	labels: readonly ClassificationLabel[] | null
): void {
	assertPriors(values, name, labels);
}

function validateOptionKeys(request: TrainingRequest): void {
	if (!('options' in request) || request.options === undefined) return;
	const options = request.options as unknown;
	if (options === null || typeof options !== 'object' || Array.isArray(options))
		throw invalid(`${request.algorithm} options must be an object.`);
	const commonLinear = [
		'loss',
		'penalty',
		'alpha',
		'solver',
		'learningRate',
		'maxIter',
		'maxIterations',
		'tol',
		'tolerance',
		'fitIntercept'
	];
	const allowed: Record<TrainingRequest['algorithm'], readonly string[]> = {
		'linear-regression': commonLinear,
		'polynomial-regression': [...commonLinear, 'degree', 'interactionOnly', 'includeBias'],
		'logistic-regression': [
			'multiClass',
			'multiLabel',
			'penalty',
			'C',
			'l1Ratio',
			'classWeight',
			'solver',
			'fitIntercept',
			'learningRate',
			'maxIter',
			'nIterations',
			'tol',
			'threshold'
		],
		'mlp-regressor': [
			'hiddenLayerSizes',
			'activation',
			'solver',
			'learningRate',
			'maxIter',
			'tol',
			'randomState',
			'validationFraction',
			'alpha',
			'earlyStopping',
			'nIterNoChange',
			'restoreBestWeights'
		],
		'mlp-classifier': [
			'hiddenLayerSizes',
			'activation',
			'solver',
			'learningRate',
			'maxIter',
			'tol',
			'randomState',
			'validationFraction',
			'alpha',
			'earlyStopping',
			'nIterNoChange',
			'restoreBestWeights'
		],
		'k-means': ['nClusters', 'maxIterations', 'tolerance', 'randomState'],
		pca: ['nComponents', 'center', 'scale'],
		'pca-pipeline': [],
		'decision-tree-classifier': [
			'criterion',
			'maxDepth',
			'minSamplesSplit',
			'minSamplesLeaf',
			'minImpurityDecrease',
			'ccpAlpha',
			'maxLeafNodes',
			'classWeight',
			'categoricalFeatures'
		],
		'decision-tree-regressor': [
			'criterion',
			'maxDepth',
			'minSamplesSplit',
			'minSamplesLeaf',
			'minImpurityDecrease',
			'ccpAlpha',
			'maxLeafNodes',
			'categoricalFeatures'
		],
		'k-neighbors-classifier': ['nNeighbors', 'weights', 'algorithm', 'leafSize', 'metric', 'p'],
		'k-neighbors-regressor': ['nNeighbors', 'weights', 'algorithm', 'leafSize', 'metric', 'p'],
		'gaussian-nb': ['classPrior', 'priors', 'varSmoothing'],
		'multinomial-nb': ['alpha', 'forceAlpha', 'fitPrior', 'classPrior'],
		'bernoulli-nb': ['alpha', 'forceAlpha', 'binarize', 'fitPrior', 'classPrior'],
		'support-vector-classifier': [
			'C',
			'kernel',
			'degree',
			'gamma',
			'coef0',
			'tol',
			'classWeight',
			'probability'
		],
		'support-vector-regressor': ['C', 'epsilon', 'kernel', 'degree', 'gamma', 'coef0', 'tol'],
		'hyperparameter-tuning': []
	};
	for (const key of Object.keys(options as Record<string, unknown>))
		if (!allowed[request.algorithm].includes(key))
			throw invalid(`Unsupported ${request.algorithm} option: ${key}.`);
}

function positive(value: number, name: string): void {
	if (!Number.isFinite(value) || value <= 0)
		throw invalid(`${name} must be a positive finite number.`);
}

function positiveInteger(value: number, name: string): void {
	if (!Number.isInteger(value) || value < 1) throw invalid(`${name} must be a positive integer.`);
}

function nonNegative(value: number, name: string): void {
	if (!Number.isFinite(value) || value < 0)
		throw invalid(`${name} must be a non-negative finite number.`);
}

function validateClassificationBatch(request: TrainingRequest, targets?: Float64Array): void {
	const algorithm = effectiveAlgorithm(request);
	if (!targets || !isClassifierAlgorithm(algorithm)) return;
	if (algorithm === 'logistic-regression') {
		const options =
			request.algorithm === 'logistic-regression'
				? request.options
				: request.algorithm === 'hyperparameter-tuning' &&
					  request.targetAlgorithm === 'logistic-regression'
					? (request.baseOptions as Record<string, unknown> | undefined)
					: undefined;
		const isMultiLabel =
			request.algorithm === 'hyperparameter-tuning'
				? resolveTuningMultiLabel(request)
				: (options as { multiLabel?: boolean } | undefined)?.multiLabel === true;
		if (isMultiLabel) {
			for (const target of targets)
				if (target !== 0 && target !== 1)
					throw invalid('Multi-label targets must contain only zero or one.');
			return;
		}
		const classCount = classLabelsFor(request)?.length ?? 2;
		for (const target of targets)
			if (!Number.isInteger(target) || target < 0 || target >= classCount)
				throw invalid(
					`Logistic targets must be integer indices from 0 to ${classCount - 1}.`
				);
		return;
	}
	const classCount = classLabelsFor(request)!.length;
	for (const target of targets)
		if (!Number.isInteger(target) || target < 0 || target >= classCount)
			throw invalid(
				`Classification targets must be integer indices from 0 to ${classCount - 1}.`
			);
}

function isClassifierAlgorithm(algorithm: BaseTrainingAlgorithm): boolean {
	return (
		algorithm === 'logistic-regression' ||
		algorithm === 'mlp-classifier' ||
		algorithm === 'support-vector-classifier' ||
		algorithm === 'decision-tree-classifier' ||
		algorithm === 'k-neighbors-classifier' ||
		algorithm === 'gaussian-nb' ||
		algorithm === 'multinomial-nb' ||
		algorithm === 'bernoulli-nb'
	);
}

function classLabelsFor(request: TrainingRequest): readonly unknown[] | undefined {
	if (request.algorithm === 'hyperparameter-tuning') {
		const embedded = (
			request.pipelineEstimator as
				{ readonly classLabels?: readonly ClassificationLabel[] } | undefined
		)?.classLabels;
		return (
			(request.targetAlgorithm === 'pca-pipeline'
				? resolvePipelineClassAxis(request.classLabels, embedded)
				: request.classLabels) ??
			(request.targetAlgorithm === 'logistic-regression' ||
			(request.targetAlgorithm === 'pca-pipeline' &&
				request.pipelineEstimator?.algorithm === 'logistic-regression')
				? [0, 1]
				: undefined)
		);
	}
	if (request.algorithm === 'pca-pipeline') {
		if ('classLabels' in request.estimator && request.estimator.classLabels)
			return request.estimator.classLabels;
		return request.estimator.algorithm === 'logistic-regression' ? [0, 1] : undefined;
	}
	if (request.algorithm === 'logistic-regression') return request.classLabels ?? [0, 1];
	if ('classLabels' in request) return request.classLabels;
	return undefined;
}

/** Resolve the estimator beneath a tuning wrapper.
 * @param request - Training command from the worker protocol.
 * @returns Its estimator discriminator.
 * @throws This resolver does not throw for a valid request union member.
 * @example
 * ```ts
 * const algorithm = effectiveAlgorithm(request);
 * ```
 * @internal
 */
function effectiveAlgorithm(request: TrainingRequest): BaseTrainingAlgorithm {
	return request.algorithm === 'hyperparameter-tuning'
		? request.targetAlgorithm
		: request.algorithm;
}

function validateFinite(values: Float64Array, label: string): void {
	for (const value of values)
		if (!Number.isFinite(value)) throw invalid(`${label} must not contain NaN or infinity.`);
}

function isClassificationLabel(value: unknown): value is string | number | boolean {
	return (
		typeof value === 'string' ||
		typeof value === 'boolean' ||
		(typeof value === 'number' && Number.isFinite(value))
	);
}

function trainedLayers(parameters: Float64Array, sizes: readonly number[]): TrainedMLPLayer[] {
	const result: TrainedMLPLayer[] = [];
	let offset = 0;
	for (let index = 0; index < sizes.length - 1; index += 1) {
		const input = sizes[index]!;
		const output = sizes[index + 1]!;
		const weightCount = input * output;
		result.push({
			weights: tensor(parameters.slice(offset, offset + weightCount), [input, output]),
			biases: tensor(parameters.slice(offset + weightCount, offset + weightCount + output), [
				output
			])
		});
		offset += weightCount + output;
	}
	return result;
}

function normalizeHiddenLayers(value: number | readonly number[]): number[] {
	const layers = typeof value === 'number' ? [value] : [...value];
	if (layers.length === 0 || layers.some((size) => !Number.isInteger(size) || size < 1))
		throw invalid('hiddenLayerSizes must contain positive integers.');
	return layers;
}

function mlpParameterCount(sizes: readonly number[]): number {
	let count = 0;
	for (let index = 0; index < sizes.length - 1; index += 1)
		count += sizes[index]! * sizes[index + 1]! + sizes[index + 1]!;
	return count;
}

function createShards(samples: number, count: number): Shard[] {
	const shards: Shard[] = [];
	for (let index = 0; index < count; index += 1) {
		const start = Math.floor((index * samples) / count);
		const end = Math.floor(((index + 1) * samples) / count);
		shards.push({ start, rows: end - start });
	}
	return shards;
}

export interface TuningMemoryPlan {
	readonly requestedWorkers: number;
	readonly concurrency: number;
	readonly workersPerTrial: number;
	readonly poolSize: number;
}

/** Preflight dataset and candidate state estimates, then choose trial and worker concurrency.
 * @param request - Tuning metadata and caller budget options.
 * @param shared - Whether workers can share the packed dataset without transferable copies.
 * @param encoded - Encoded width and raw storage bytes for an opt-in preprocessing search.
 * @returns Bounded worker and concurrency settings for the search.
 * @throws {TrainingError} If limits are invalid or one estimated candidate exceeds the budget.
 * @example
 * ```ts
 * const plan = planTuningMemory(request, canShareMemory());
 * ```
 * @internal
 */
export function planTuningMemory(
	request: HyperparameterTuningTrainingRequest,
	shared: boolean,
	encoded?: { readonly encodedWidth: number; readonly rawBytes: number }
): TuningMemoryPlan {
	const assignments = request.innerFoldAssignments;
	const estimate = computeTuningMemory(
		{
			request,
			innerFolds: assignments
				? {
						count: request.innerFoldCount,
						// Tallied lazily: the planner reads the sizes only without reports or thresholds.
						sizes: () => tallyFoldSizes(assignments, request.innerFoldCount)
					}
				: undefined,
			shared,
			encoded
		},
		resolveTuningEnvironment()
	);
	if (!estimate.withinSafeRange || estimate.checkedBytes > estimate.budgetBytes)
		throw new TrainingError(
			'wasm-out-of-memory',
			tuningMemoryExceededMessage(estimate.checkedBytes, estimate.budgetBytes)
		);
	return {
		requestedWorkers: estimate.requestedWorkers,
		concurrency: estimate.concurrency,
		workersPerTrial: estimate.workersPerTrial,
		poolSize: estimate.poolSize
	};
}

/** Bound one stage's worker count by rows, logical cores, and the caller's slot limit.
 * @param samples - Number of rows assigned to the stage.
 * @param maxSlots - Maximum worker slots permitted by the caller.
 * @returns A worker count between one and the supplied limits.
 * @throws This helper does not throw for positive integer inputs.
 * @example
 * ```ts
 * const count = workerCount(4096, 3);
 * ```
 * @internal
 */
function workerCount(samples: number, maxSlots = 4): number {
	return workerSlotCount(samples, maxSlots, resolveTuningEnvironment());
}

function featureShard(values: Float64Array, shard: Shard, columns: number): Float64Array {
	return values.subarray(shard.start * columns, (shard.start + shard.rows) * columns);
}

function targetShard(values: Float64Array, shard: Shard, columns: number): Float64Array {
	return values.subarray(shard.start * columns, (shard.start + shard.rows) * columns);
}

function share(values: Float64Array, sharedMemory: boolean): Float64Array {
	if (!sharedMemory || values.buffer instanceof SharedArrayBuffer) return values;
	try {
		const output = new Float64Array(new SharedArrayBuffer(values.byteLength));
		output.set(values);
		return output;
	} catch (error) {
		throw new TrainingError(
			'wasm-out-of-memory',
			error instanceof Error ? error.message : 'Unable to allocate shared model state.'
		);
	}
}

function tensor<T extends Float64Array | Uint32Array>(
	data: T,
	shape: readonly number[]
): { data: T; shape: readonly number[] } {
	return { data, shape };
}

function phase(run: QueuedRun, value: TrainingPhase): void {
	run.stream.push({ type: 'phase', phase: value });
}

/** @internal */
export function progress(
	run: QueuedRun,
	phaseValue: TrainingPhase,
	fraction: number,
	completed: number,
	total: number,
	force = false,
	metrics?: Readonly<Record<string, number>> | (() => Readonly<Record<string, number>>)
): void {
	const current = now();
	if (!force && current - run.lastProgressAt < PROGRESS_INTERVAL_MS) return;
	run.lastProgressAt = current;
	run.stream.push({
		type: 'progress',
		phase: phaseValue,
		fraction: Math.min(1, Math.max(0, fraction)),
		completed,
		total,
		metrics: typeof metrics === 'function' ? metrics() : metrics
	});
}

function throwIfCancelled(run: QueuedRun): void {
	if (run.cancelled || run.signal?.aborted) throw createAbortError();
}

function collectTransferables(
	value: unknown,
	found: ArrayBuffer[] = [],
	seen = new Set<unknown>()
): ArrayBuffer[] {
	if (value === null || typeof value !== 'object' || seen.has(value)) return found;
	seen.add(value);
	if (value instanceof ArrayBuffer) {
		found.push(value);
		return found;
	}
	if (ArrayBuffer.isView(value) && value.buffer instanceof ArrayBuffer) {
		if (!found.includes(value.buffer)) found.push(value.buffer);
		return found;
	}
	for (const child of Object.values(value as Record<string, unknown>))
		collectTransferables(child, found, seen);
	return found;
}

function cloneTaskViews<T>(value: T): T {
	if (
		value instanceof Float64Array ||
		value instanceof Uint32Array ||
		value instanceof Int32Array
	)
		return value.slice() as T;
	if (Array.isArray(value)) return value.map((child) => cloneTaskViews(child)) as T;
	if (value !== null && typeof value === 'object') {
		const clone: Record<string, unknown> = {};
		for (const [key, child] of Object.entries(value as Record<string, unknown>))
			clone[key] = cloneTaskViews(child);
		return clone as T;
	}
	return value;
}

function raceAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
	if (!signal) return promise;
	if (signal.aborted) return Promise.reject(createAbortError());
	return new Promise((resolve, reject) => {
		const abort = () => reject(createAbortError());
		signal.addEventListener('abort', abort, { once: true });
		promise.then(resolve, reject).finally(() => signal.removeEventListener('abort', abort));
	});
}

function createDeferred<T>(): Deferred<T> {
	let resolve!: (value: T) => void;
	let reject!: (reason: unknown) => void;
	const promise = new Promise<T>((resolvePromise, rejectPromise) => {
		resolve = resolvePromise;
		reject = rejectPromise;
	});
	return { promise, resolve, reject };
}

function invalid(message: string): TrainingError {
	return new TrainingError('invalid-request', message);
}

function normalizeError(error: unknown): TrainingError {
	if (error instanceof TrainingError) return error;
	if (error instanceof WorkerComputationError) {
		const code = /out of memory|oom/i.test(error.message)
			? 'wasm-out-of-memory'
			: 'numerical-failure';
		return new TrainingError(code, error.message);
	}
	return new TrainingError(
		'worker-protocol-error',
		error instanceof Error ? error.message : String(error)
	);
}

function isAbort(error: unknown): boolean {
	return error instanceof DOMException && error.name === 'AbortError';
}

function now(): number {
	return (
		timingTestSeam?.now() ??
		(typeof performance === 'undefined' ? Date.now() : performance.now())
	);
}
