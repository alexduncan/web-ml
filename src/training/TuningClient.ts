import { BatchDatasetProvider, CombinedDatasetProvider } from './DatasetProvider';

import { createTrainingClient } from './training-client';
import { TrainingError, createAbortError } from './errors';
import { TrainingEventStream } from './event-stream';
import { tuningPlannerFields } from './fit-schedule';
import type { TabularPreprocessingOptions } from './tabular-preprocessing';
import type { ClassificationLabel } from '../metrics';
import type {
	HyperparameterTuningTrainingRequest,
	TrainingBatch,
	TrainingData,
	DatasetProvider,
	TrainingRequest,
	TrainingRun,
	TrainingEvent,
	TrainingAlgorithm,
	TrainingOptionsFor,
	TuningResult,
	TuningScoring,
	TuningSearchSpace,
	RandomSearchStrategy,
	HyperbandStrategy,
	TrainingMetrics
} from './types';

/** Search strategy used to allocate work to estimator candidates. */
export type TuningStrategy = RandomSearchStrategy | HyperbandStrategy;

/** Shared search fields for one estimator family.
 * @typeParam A - Estimator discriminator that determines valid options and result type.
 */
export interface TunerSearchRequestBase<
	A extends Exclude<TrainingAlgorithm, 'hyperparameter-tuning'>
> {
	/** Estimator family selected for each candidate. */
	readonly algorithm: A;
	/** Required when searching a PCA pipeline. */
	readonly pipelineEstimator?: import('./types').PCAPipelineEstimatorRequest;
	/** Candidate domains keyed by valid estimator options. */
	readonly searchSpace: TuningSearchSpace<A>;
	/** Fixed options merged into each sampled candidate. */
	readonly baseOptions?: Partial<TrainingOptionsFor<A>>;
	/** Built-in metric to compute over validation rows. */
	readonly scoring: TuningScoring;
	/** Include a report for each completed candidate evaluation. */
	readonly trialMetrics?: { readonly completeMetrics?: boolean };
	/** Select a binary decision cutoff from held-out or pooled out-of-fold predictions. */
	readonly thresholdTuning?: import('./types').ThresholdTuningOptions;
	/** Random Search or resumable Hyperband configuration. */
	readonly strategy: TuningStrategy;
	/** Mapping for encoded classification target values. */
	readonly classLabels?: readonly ClassificationLabel[];
	/** Maximum compute-worker slots assigned to this search. */
	readonly maxWorkers?: number;
	/** Peak memory budget in bytes; defaults from device memory or 128 MiB. */
	readonly memoryBudgetBytes?: number;
	/**
	 * Opt-in tabular preprocessing. Every source carries raw codes, and each fit (the explicit
	 * holdout's training partition, every inner fold's complement and the final refit) learns its
	 * own transformer from its own training rows only. PCA pipelines take this field here, never on
	 * their embedded estimator.
	 */
	readonly preprocessing?: TabularPreprocessingOptions;
}

/** Public search request for a holdout split or fold-aware inner cross-validation. */
export type TunerSearchRequest<A extends Exclude<TrainingAlgorithm, 'hyperparameter-tuning'>> =
	| (TunerSearchRequestBase<A> & {
			/** Single-use stream containing fitting rows only. */
			readonly trainingData: TrainingData;
			/** Single-use stream reserved for candidate scoring. */
			readonly validationData: TrainingData;
			readonly innerFoldAssignments?: never;
			readonly innerFoldCount?: never;
	  })
	| (TunerSearchRequestBase<A> & {
			/** Full inner-CV fitting dataset, yielded once in original row order. */
			readonly trainingData: TrainingData;
			/** Fold ID for each row in `trainingData`, in the same row order. */
			readonly innerFoldAssignments: Uint32Array;
			/** Number of folds represented by `innerFoldAssignments`. */
			readonly innerFoldCount: number;
			readonly validationData?: never;
	  });

/** Asynchronous result and event stream for a tuning search.
 * @typeParam A - Estimator discriminator returned by the successful search.
 */
export interface TuningRun<A extends Exclude<TrainingAlgorithm, 'hyperparameter-tuning'>> {
	/** Progress, warning, and terminal events emitted by the orchestrator. */
	readonly events: AsyncIterable<TrainingEvent>;
	/** Resolves to the best hydrated model and compact trial summaries. */
	readonly result: Promise<TuningResult<A>>;
	/** Resolves to overall training performance metrics. */
	readonly trainingMetrics: Promise<TrainingMetrics>;
}

/** Observable tuner facade that routes its command through the training client. */
export interface Tuner {
	/**
	 * Search an estimator's hyperparameter space in background workers.
	 * Each search requests the origin lock separately, allowing other runs between searches.
	 *
	 * @param request - Estimator, holdout or fold-aware data, scoring, and search strategy.
	 * @param options - Optional cancellation signal.
	 * @returns An event stream and a promise for the best hydrated estimator and trial summaries.
	 * @throws {Error} Synchronously, and only for a dense explicit-holdout search (no
	 * `preprocessing`) whose training and validation sources declare different feature or target
	 * widths, or that has no `validationData`. Every other failure, including the same
	 * mismatches when `preprocessing` is set, rejects `result` with a `TrainingError`.
	 * @example
	 * ```ts
	 * const run = createTuner().search({
	 *   algorithm: 'linear-regression',
	 *   trainingData,
	 *   validationData,
	 *   searchSpace: { learningRate: { kind: 'log-uniform', min: 0.001, max: 0.1 } },
	 *   scoring: 'r2',
	 *   strategy: { kind: 'random-search', nTrials: 12, randomState: 7 }
	 * });
	 * const result = await run.result;
	 * ```
	 */
	search<A extends Exclude<TrainingAlgorithm, 'hyperparameter-tuning'>>(
		request: TunerSearchRequest<A>,
		options?: { readonly signal?: AbortSignal }
	): TuningRun<A>;
}

/**
 * Create a tuner facade backed by the origin's existing worker orchestrator.
 *
 * @returns A tuner whose requests and cancellation use the training client protocol.
 * @throws This function does not throw. Environment failures reject `search().result`; the
 * synchronous dense explicit-holdout errors are documented on `Tuner.search`.
 * @example
 * ```ts
 * const tuner = createTuner();
 * ```
 */
export function createTuner(): Tuner {
	const client = createTrainingClient();
	return {
		search<A extends Exclude<TrainingAlgorithm, 'hyperparameter-tuning'>>(
			request: TunerSearchRequest<A>,
			options: { readonly signal?: AbortSignal } = {}
		): TuningRun<A> {
			const fields = tuningPlannerFields(request);
			const crossValidated = fields.crossValidated;
			if (request.preprocessing !== undefined && !crossValidated) {
				// Opt-in searches report holdout schema problems through the run, before any source is read.
				if (options.signal?.aborted) return cancelledRun<A>();
				const problem = holdoutProblem(request);
				if (problem) return failedRun<A>(new TrainingError('invalid-request', problem));
			}
			const trainProvider: DatasetProvider = new BatchDatasetProvider(request.trainingData);
			let combinedData: DatasetProvider;
			if (crossValidated) {
				combinedData = trainProvider;
			} else {
				const validationData = request.validationData;
				if (!validationData) throw new Error('Holdout tuning requires validation data.');
				const validationProvider = new BatchDatasetProvider(validationData);
				combinedData = new CombinedDatasetProvider([trainProvider, validationProvider]);
			}
			const validationSampleCount = fields.validationSampleCount!;
			const command: HyperparameterTuningTrainingRequest<A> = {
				algorithm: 'hyperparameter-tuning',
				targetAlgorithm: request.algorithm,
				pipelineEstimator: request.pipelineEstimator,
				trainingSampleCount: fields.trainingSampleCount,
				validationSampleCount,
				innerFoldAssignments: fields.innerFoldAssignments,
				innerFoldCount: fields.innerFoldCount,
				searchSpace: request.searchSpace,
				baseOptions: request.baseOptions,
				scoring: request.scoring,
				trialMetrics: request.trialMetrics,
				thresholdTuning: request.thresholdTuning,
				strategy: request.strategy,
				classLabels: request.classLabels,
				maxWorkers: request.maxWorkers,
				memoryBudgetBytes: request.memoryBudgetBytes,
				...(request.preprocessing === undefined
					? {}
					: { preprocessing: request.preprocessing }),
				data: combinedData
			};
			const run = client.train(
				command as TrainingRequest,
				options
			) as TrainingRun<'hyperparameter-tuning'>;
			return {
				events: run.events,
				result: run.result as Promise<TuningResult<A>>,
				trainingMetrics: run.trainingMetrics
			};
		}
	};
}

/**
 * Describe a mismatch between an opt-in holdout search's two sources and its schema.
 *
 * @param request - Public search request with explicit holdout data.
 * @returns A message when the sources cannot be combined, otherwise `undefined`.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const problem = holdoutProblem(request);
 * ```
 * @internal
 */
function holdoutProblem<A extends Exclude<TrainingAlgorithm, 'hyperparameter-tuning'>>(
	request: TunerSearchRequest<A>
): string | undefined {
	const training = request.trainingData;
	const validation = request.validationData;
	if (!validation) return 'Holdout tuning requires validation data.';
	const columns = request.preprocessing?.columns;
	const declared = Array.isArray(columns) ? columns.length : undefined;
	if (training.featureCount !== validation.featureCount)
		return `Training and validation sources declare ${training.featureCount} and ${validation.featureCount} features.`;
	if (declared !== undefined && training.featureCount !== declared)
		return `The sources declare ${training.featureCount} features but preprocessing describes ${declared} source columns.`;
	if (training.targetCount !== validation.targetCount)
		return `Training and validation sources declare ${training.targetCount} and ${validation.targetCount} targets.`;
	return undefined;
}

/**
 * Build the normal run handle for a search that failed before any data was requested.
 *
 * @param error - The request error shared by `result` and `trainingMetrics`.
 * @returns A handle that emits `queued`, a single `failed` event, and then closes.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * return failedRun(new TrainingError('invalid-request', 'Bad schema.'));
 * ```
 * @internal
 */
function failedRun<A extends Exclude<TrainingAlgorithm, 'hyperparameter-tuning'>>(
	error: TrainingError
): TuningRun<A> {
	const events = new TrainingEventStream();
	events.push({ type: 'phase', phase: 'queued' });
	events.push({ type: 'failed', error: error.toFailure() });
	events.close();
	const result = Promise.reject<TuningResult<A>>(error);
	const trainingMetrics = Promise.reject<TrainingMetrics>(error);
	// An unread timing promise must not surface as an unhandled rejection.
	trainingMetrics.catch(() => undefined);
	result.catch(() => undefined);
	return { events, result, trainingMetrics };
}

/**
 * Build the run handle for a search whose signal was already aborted.
 *
 * @returns A handle that emits `queued`, then `cancelled`, and rejects with an `AbortError`.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * if (signal.aborted) return cancelledRun();
 * ```
 * @internal
 */
function cancelledRun<
	A extends Exclude<TrainingAlgorithm, 'hyperparameter-tuning'>
>(): TuningRun<A> {
	const events = new TrainingEventStream();
	events.push({ type: 'phase', phase: 'queued' });
	events.push({ type: 'cancelled' });
	events.close();
	const error = createAbortError();
	const result = Promise.reject<TuningResult<A>>(error);
	const trainingMetrics = Promise.reject<TrainingMetrics>(error);
	trainingMetrics.catch(() => undefined);
	result.catch(() => undefined);
	return { events, result, trainingMetrics };
}
