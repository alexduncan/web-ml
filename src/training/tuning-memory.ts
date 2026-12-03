import { neighborIndexLayout } from '../models/distance-based/neighbor-index';
import { canonicalScoring } from '../metrics/scorers';
import { TrainingError } from './errors';
import {
	hyperbandBrackets,
	plannedTuningEvaluations,
	resolveTuningMultiLabel
} from './tuning-schedule';
import type { HyperparameterTuningTrainingRequest } from './types';

/**
 * Page-safe tuning memory arithmetic. The orchestrator's budget check (`planTuningMemory`) and
 * `estimateTrainingCost` both call `computeTuningMemory`, so the figure the run compares with
 * `memoryBudgetBytes` and the figure the estimator reports are the same computation. This module
 * reads no rows and must not import orchestrator code.
 */

/** Rows a worker should hold at least before another compute worker is worth starting. */
export const MIN_ROWS_PER_WORKER = 1024;

/** Device values that size the default worker count and memory budget. */
export interface TuningEnvironment {
	/** Resolved logical processor count (`navigator.hardwareConcurrency || 2`). */
	readonly hardwareConcurrency: number;
	/** Reported device memory in GiB, or `null` when missing, non-finite or not positive. */
	readonly deviceMemoryGiB: number | null;
}

/** Fields of a tuning request that the memory arithmetic reads. */
export type TuningMemoryRequest = Pick<
	HyperparameterTuningTrainingRequest,
	| 'targetAlgorithm'
	| 'pipelineEstimator'
	| 'trainingSampleCount'
	| 'validationSampleCount'
	| 'searchSpace'
	| 'baseOptions'
	| 'scoring'
	| 'trialMetrics'
	| 'thresholdTuning'
	| 'strategy'
	| 'classLabels'
	| 'maxWorkers'
	| 'memoryBudgetBytes'
> & {
	/** Counts only; the arithmetic never reads rows. */
	readonly data: {
		readonly sampleCount: number;
		readonly featureCount: number;
		readonly targetCount: number;
	};
};

/** Input of {@link computeTuningMemory}. */
export interface TuningMemoryInput {
	readonly request: TuningMemoryRequest;
	/** Present exactly when the planner's request has `innerFoldAssignments`. */
	readonly innerFolds?: {
		/** The request's `innerFoldCount`, unvalidated as in the planner. */
		readonly count: number | undefined;
		/**
		 * Per-fold row counts, or a thunk that tallies them. The planner reads them only when
		 * neither `trialMetrics` nor `thresholdTuning` is set, and a thunk is invoked only then.
		 */
		readonly sizes?: readonly number[] | (() => readonly number[]);
	};
	/** Whether workers can share the packed dataset without transferable copies. */
	readonly shared: boolean;
	/** Opt-in preprocessing: the encoded width and the raw storage term. */
	readonly encoded?: { readonly encodedWidth: number; readonly rawBytes: number };
}

/** The byte terms and concurrency of one tuning memory check. */
export interface TuningMemoryEstimate {
	readonly datasetBytes: number;
	readonly retainedReportBytes: number;
	readonly perTrialBytes: number;
	/** `datasetBytes + retainedReportBytes + perTrialBytes`, the value compared with the budget. */
	readonly checkedBytes: number;
	/** `false` exactly when a retained, scratch, per-trial or total term is not a safe integer. */
	readonly withinSafeRange: boolean;
	readonly budgetBytes: number;
	readonly plannedEvaluations: number;
	readonly requestedWorkers: number;
	/** Planner concurrency; `0` when `checkedBytes > budgetBytes` or `!withinSafeRange`. */
	readonly concurrency: number;
	readonly workersPerTrial: number;
	readonly poolSize: number;
}

/** Message of the over-budget `wasm-out-of-memory` error.
 * @param checkedBytes - The estimated bytes for one trial, its dataset and retained reports.
 * @param budgetBytes - The memory budget in bytes.
 * @returns The exact message text thrown by the tuning memory check.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const message = tuningMemoryExceededMessage(2_000_000, 1_000_000);
 * ```
 * @internal
 */
export function tuningMemoryExceededMessage(checkedBytes: number, budgetBytes: number): string {
	return `One tuning trial is estimated to require ${checkedBytes} bytes, including fold assembly and reports, exceeding memoryBudgetBytes (${budgetBytes}).`;
}

/** Message of the unsafe dataset or model term error. @internal */
export const TUNING_MEMORY_RANGE_MESSAGE = 'The tuning memory estimate exceeds safe integer range.';

/** Resolve device values, probing `navigator` only for fields the caller does not override.
 * @param overrides - Values to use instead of probing.
 * @returns Logical processors (a missing or zero probe resolves to 2) and device memory or `null`.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const environment = resolveTuningEnvironment({ deviceMemoryGiB: 8 });
 * ```
 * @internal
 */
export function resolveTuningEnvironment(
	overrides: Partial<TuningEnvironment> = {}
): TuningEnvironment {
	const hardwareConcurrency =
		overrides.hardwareConcurrency ??
		(typeof navigator === 'undefined' ? 2 : navigator.hardwareConcurrency || 2);
	let deviceMemoryGiB = overrides.deviceMemoryGiB;
	if (deviceMemoryGiB === undefined) {
		const deviceMemory =
			typeof navigator === 'undefined'
				? undefined
				: (navigator as Navigator & { readonly deviceMemory?: number }).deviceMemory;
		deviceMemoryGiB =
			typeof deviceMemory !== 'number' || !Number.isFinite(deviceMemory) || deviceMemory <= 0
				? null
				: deviceMemory;
	}
	return { hardwareConcurrency, deviceMemoryGiB };
}

/** Whether compute workers can share memory with the orchestrator.
 * @returns `true` when `SharedArrayBuffer` exists and the context is cross-origin isolated.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const shared = canShareMemory();
 * ```
 * @internal
 */
export function canShareMemory(): boolean {
	return typeof SharedArrayBuffer !== 'undefined' && globalThis.crossOriginIsolated === true;
}

/** Reserve one logical processor and return the default tuning worker target.
 * @param environment - Resolved device values.
 * @returns At least one worker, or one fewer than the logical processor count.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const workers = defaultWorkerCount({ hardwareConcurrency: 8, deviceMemoryGiB: null });
 * ```
 * @internal
 */
export function defaultWorkerCount(environment: TuningEnvironment): number {
	return Math.max(1, environment.hardwareConcurrency - 1);
}

/** Resolve the tuning budget from device memory or the conservative fallback.
 * @param environment - Resolved device values.
 * @returns The smaller of 256 MiB and a tenth of device memory, or 128 MiB without device memory.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const budgetBytes = defaultTuningMemoryBudget({ hardwareConcurrency: 4, deviceMemoryGiB: 8 });
 * ```
 * @internal
 */
export function defaultTuningMemoryBudget(environment: TuningEnvironment): number {
	const deviceMemory = environment.deviceMemoryGiB;
	if (deviceMemory === null) return 128 * 1024 * 1024;
	return Math.min(256 * 1024 * 1024, Math.floor(deviceMemory * 1024 * 1024 * 1024 * 0.1));
}

/** Bound one stage's worker count by rows, logical cores, and the caller's slot limit.
 * @param samples - Number of rows assigned to the stage.
 * @param maxSlots - Maximum worker slots permitted by the caller.
 * @param environment - Resolved device values.
 * @returns A worker count between one and the supplied limits.
 * @throws This helper does not throw for positive integer inputs.
 * @example
 * ```ts
 * const count = workerSlotCount(4096, 3, { hardwareConcurrency: 8, deviceMemoryGiB: null });
 * ```
 * @internal
 */
export function workerSlotCount(
	samples: number,
	maxSlots: number,
	environment: TuningEnvironment
): number {
	return Math.min(
		maxSlots,
		Math.max(1, environment.hardwareConcurrency - 1),
		Math.max(1, Math.ceil(samples / MIN_ROWS_PER_WORKER))
	);
}

/** Count the rows of each inner fold from a per-row assignment array.
 * @param assignments - Zero-based fold of every row.
 * @param foldCount - The request's `innerFoldCount`, used as given.
 * @returns One count per fold; empty when `foldCount` is `undefined`.
 * @throws {RangeError} If `foldCount` is negative, as `new Uint32Array` rejects it.
 * @example
 * ```ts
 * tallyFoldSizes(new Uint32Array([0, 1, 1]), 2); // [1, 2]
 * ```
 * @internal
 */
export function tallyFoldSizes(assignments: Uint32Array, foldCount: number | undefined): number[] {
	const sizes = new Uint32Array(foldCount!);
	for (const fold of assignments) sizes[fold]!++;
	return Array.from(sizes);
}

/** Apply the PCA pipeline concurrency rule of the post-ingest caller.
 * @param targetAlgorithm - Estimator family being searched.
 * @param concurrency - The planner's concurrency.
 * @returns `1` for a `pca-pipeline` search, otherwise `concurrency`.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * effectiveTuningConcurrency('pca-pipeline', 4); // 1
 * ```
 * @internal
 */
export function effectiveTuningConcurrency(targetAlgorithm: string, concurrency: number): number {
	return targetAlgorithm === 'pca-pipeline' ? 1 : concurrency;
}

/** Bytes one evaluation keeps for predictions and retained rows while it is scored.
 * @param input - Task shape, scorer and report options.
 * @returns Scratch bytes: prediction buffers, retained rows (when the scorer or reports keep them) and reports.
 * @throws This helper does not throw; the caller rejects unsafe figures.
 * @example
 * ```ts
 * evaluationScratchBytes({
 * 	classification: false, width: 1, targetCount: 1, scoring: 'r2',
 * 	trialMetrics: false, thresholdTuning: false, nEval: 5000, reportBytes: 0
 * }); // 32768
 * ```
 * @internal
 */
export function evaluationScratchBytes(input: {
	readonly classification: boolean;
	readonly width: number;
	readonly targetCount: number;
	readonly scoring: string | undefined;
	readonly trialMetrics: boolean;
	readonly thresholdTuning: boolean;
	readonly nEval: number;
	readonly reportBytes: number;
}): number {
	const { classification, width, targetCount, scoring, trialMetrics, thresholdTuning } = input;
	const retainsRows =
		trialMetrics ||
		thresholdTuning ||
		scoring === 'roc-auc' ||
		scoring === 'average-precision' ||
		scoring === 'median-absolute-error';
	const probabilityScores = ['log-loss', 'brier-score', 'roc-auc', 'average-precision'].includes(
		scoring as string
	);
	const predictionWidth =
		classification && (trialMetrics || thresholdTuning || probabilityScores)
			? width
			: Math.max(1, targetCount);
	// Reports may temporarily retain fitted-axis and aligned fold outputs while
	// the source-ordered pool is assembled. Ranking and threshold selection
	// retain scores and sorting indices in addition to the chunk buffers.
	const retainedWidth = trialMetrics
		? classification
			? 3 * predictionWidth + 6
			: 4 * predictionWidth + 2
		: 2 * predictionWidth + 4;
	return (
		Math.min(input.nEval, 4096) * predictionWidth * 8 +
		(retainsRows ? input.nEval * retainedWidth * 8 : 0) +
		input.reportBytes
	);
}

/** Replace a request's feature width, keeping its other counts.
 * @param request - Request whose column-dependent terms should use the encoded width.
 * @param width - Encoded width for one fit.
 * @returns A request with `data.featureCount` set to `width`.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const sized = withEncodedWidth(request, 4);
 * ```
 * @internal
 */
function withEncodedWidth(request: TuningMemoryRequest, width: number): TuningMemoryRequest {
	return {
		...request,
		data: {
			sampleCount: request.data.sampleCount,
			featureCount: width,
			targetCount: request.data.targetCount
		}
	};
}

/** Preflight dataset and candidate state estimates for one tuning search.
 * @param input - Request counts and fields, optional inner-fold sizes, sharing and encoded width.
 * @param environment - Resolved device values for the defaults.
 * @returns Every byte term, the compared total, and the planner's concurrency (0 when the check fails).
 * @throws {TrainingError} `invalid-request` for a bad `maxWorkers` or `memoryBudgetBytes`, or `wasm-out-of-memory` when the dataset or model term is not a safe integer.
 * @example
 * ```ts
 * const estimate = computeTuningMemory({ request, shared: true }, resolveTuningEnvironment());
 * ```
 * @internal
 */
export function computeTuningMemory(
	input: TuningMemoryInput,
	environment: TuningEnvironment
): TuningMemoryEstimate {
	const { request, innerFolds, shared, encoded } = input;
	const scoring = canonicalScoring(request.scoring);
	// An opt-in search budgets every column-dependent term at the encoded width, plus the raw rows.
	const sized = encoded ? withEncodedWidth(request, encoded.encodedWidth) : request;
	const requestedWorkers = request.maxWorkers ?? defaultWorkerCount(environment);
	if (!Number.isSafeInteger(requestedWorkers) || requestedWorkers < 1)
		throw new TrainingError('invalid-request', 'maxWorkers must be a positive integer.');
	const budgetBytes = request.memoryBudgetBytes ?? defaultTuningMemoryBudget(environment);
	if (!Number.isSafeInteger(budgetBytes) || budgetBytes < 1)
		throw new TrainingError(
			'invalid-request',
			'memoryBudgetBytes must be a positive safe integer.'
		);
	const { sampleCount, featureCount, targetCount } = sized.data;
	const datasetBytes =
		sampleCount * (featureCount + targetCount) * Float64Array.BYTES_PER_ELEMENT +
		(encoded?.rawBytes ?? 0);
	const poolSize = workerSlotCount(request.trainingSampleCount, requestedWorkers, environment);
	const modelBytes = computeCandidateMemory(sized, poolSize);
	if (!Number.isSafeInteger(datasetBytes) || !Number.isSafeInteger(modelBytes))
		throw new TrainingError('wasm-out-of-memory', TUNING_MEMORY_RANGE_MESSAGE);
	const inner = innerFolds !== undefined;
	// Fold subsets are freshly gathered ordinary buffers even when the source
	// dataset uses SharedArrayBuffer, so compute workers clone those task views.
	const transferCopies = shared && !inner ? 0 : datasetBytes;
	const foldScratchBytes = inner ? datasetBytes : 0;
	const labels =
		request.classLabels ??
		(request.pipelineEstimator as { classLabels?: readonly unknown[] } | undefined)
			?.classLabels;
	const multiLabel = resolveTuningMultiLabel(request);
	const classification = multiLabel || !!labels?.length;
	const width = classification ? (labels?.length ?? targetCount) : Math.max(1, targetCount);
	const reportBytes = !request.trialMetrics
		? 0
		: classification
			? multiLabel
				? 60 * width
				: 4 * width * width + 40 * width
			: 256 + (targetCount > 1 ? 44 * targetCount : 0);
	const plannedEvaluations = plannedTuningEvaluations(request.strategy);
	const retainedReportBytes = reportBytes * plannedEvaluations;
	let nEval = inner ? request.trainingSampleCount : request.validationSampleCount;
	if (inner && !request.trialMetrics && !request.thresholdTuning) {
		const given = innerFolds.sizes;
		const sizes = typeof given === 'function' ? given() : given;
		nEval = (sizes ?? []).reduce((maximum, value) => Math.max(maximum, value), 0);
	}
	const evalScratchBytes = evaluationScratchBytes({
		classification,
		width,
		targetCount,
		scoring,
		trialMetrics: !!request.trialMetrics,
		thresholdTuning: !!request.thresholdTuning,
		nEval,
		reportBytes
	});
	// An explicit-holdout opt-in evaluation encodes its own training matrix (shared memory) and
	// holdout scratch, so every concurrent evaluation keeps one encoded copy live. Fold searches
	// already count their encoded copies through the fold scratch terms above.
	const encodedCopyBytes =
		encoded && !inner
			? (request.trainingSampleCount + request.validationSampleCount) *
				(encoded.encodedWidth + targetCount) *
				Float64Array.BYTES_PER_ELEMENT
			: 0;
	const perTrialBytes =
		modelBytes + transferCopies + foldScratchBytes + evalScratchBytes + encodedCopyBytes;
	const checkedBytes = datasetBytes + retainedReportBytes + perTrialBytes;
	const withinSafeRange = [
		retainedReportBytes,
		evalScratchBytes,
		perTrialBytes,
		checkedBytes
	].every(Number.isSafeInteger);
	const base = {
		datasetBytes,
		retainedReportBytes,
		perTrialBytes,
		checkedBytes,
		withinSafeRange,
		budgetBytes,
		plannedEvaluations,
		requestedWorkers,
		poolSize
	};
	if (!withinSafeRange || checkedBytes > budgetBytes)
		return { ...base, concurrency: 0, workersPerTrial: 1 };
	const maxCandidates =
		request.strategy.kind === 'random-search'
			? request.strategy.nTrials
			: Math.max(
					...hyperbandBrackets(request.strategy).map((bracket) => bracket.initialTrials)
				);
	const memoryConcurrency = Math.floor(
		(budgetBytes - datasetBytes - retainedReportBytes) / Math.max(1, perTrialBytes)
	);
	const concurrency = Math.min(requestedWorkers, maxCandidates, memoryConcurrency);
	return {
		...base,
		concurrency: Math.max(1, concurrency),
		workersPerTrial: Math.max(1, Math.floor(requestedWorkers / Math.max(1, concurrency)))
	};
}

/** Count the columns a decision tree treats as categorical, from either option form.
 * @param options - Fixed estimator options.
 * @returns The number of listed input indices or source columns, or 0 when none.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * countCategoricalFeatures({ categoricalFeatures: [0, 3] }); // 2
 * ```
 * @internal
 */
export function countCategoricalFeatures(options: Readonly<Record<string, unknown>>): number {
	const value = options.categoricalFeatures;
	if (Array.isArray(value)) return value.length;
	const sources = (value as { readonly sourceColumns?: unknown } | null | undefined)
		?.sourceColumns;
	return Array.isArray(sources) ? sources.length : 0;
}

/** Conservative upper bound on the full-width covariance buffers one PCA fit holds at once.
 * Every shard builds a squared Float64 partial, each is copied back to the orchestrator while
 * the others are still live, the retained partials are summed into one dense covariance, and the
 * eigensolver adds its input copy, vectors and scratch.
 * @param columns - Feature width the PCA stage sees.
 * @param workers - Concurrent compute workers.
 * @returns Estimated bytes, possibly beyond the safe integer range for absurd widths.
 * @throws This helper does not throw; the caller rejects unsafe estimates.
 * @example
 * ```ts
 * const bytes = covarianceBytes(1024, 1);
 * ```
 * @internal
 */
export function covarianceBytes(columns: number, workers: number): number {
	return columns * columns * 8 * Math.max(8, 2 * workers + 5);
}

/** Estimate the largest configured model and per-worker scratch state for one candidate.
 * @param request - Candidate family, dimensions, options, and domains.
 * @param workers - Maximum compute workers assigned to one stage.
 * @returns Estimated model and scratch bytes, excluding the packed dataset.
 * @throws This estimator does not throw; unsafe estimates are rejected by the caller.
 * @example
 * ```ts
 * const estimate = computeCandidateMemory(request, 2);
 * ```
 * @internal
 */
export function computeCandidateMemory(request: TuningMemoryRequest, workers: number): number {
	const columns = request.data.featureCount;
	const rows = request.trainingSampleCount;
	const validationRows = request.validationSampleCount;
	const targetCount = request.data.targetCount;
	const trainingBytes = rows * (columns + targetCount) * Float64Array.BYTES_PER_ELEMENT;
	const validationBytes =
		validationRows * (columns + targetCount) * Float64Array.BYTES_PER_ELEMENT;
	let estimate = Math.max(1024 * 1024, columns * Math.max(1, request.data.targetCount) * 8 * 32);
	const domains = request.searchSpace as Readonly<Record<string, unknown>>;
	const baseOptions = request.baseOptions as Readonly<Record<string, unknown>> | undefined;
	const maximumOption = (key: string, fallback: number): number => {
		const domain = domains[key] as
			| {
					readonly kind?: string;
					readonly min?: number;
					readonly max?: number;
					readonly values?: readonly unknown[];
			  }
			| undefined;
		const baseSize = numericOptionSize(baseOptions?.[key], fallback);
		if (!domain) return baseSize;
		if (domain.kind === 'categorical' && domain.values?.length) {
			return Math.max(
				baseSize,
				...domain.values.map((value) => numericOptionSize(value, fallback))
			);
		}
		return Math.max(baseSize, numericOptionSize(domain.max, fallback));
	};
	// Whether a categorical search domain offers `value` for `key`.
	const domainHas = (key: string, value: unknown): boolean => {
		const domain = domains[key] as
			{ readonly kind?: string; readonly values?: readonly unknown[] } | undefined;
		return domain?.kind === 'categorical' && !!domain.values?.some((entry) => entry === value);
	};
	if (
		request.targetAlgorithm === 'linear-regression' ||
		request.targetAlgorithm === 'logistic-regression' ||
		request.targetAlgorithm === 'mlp-classifier' ||
		request.targetAlgorithm === 'mlp-regressor'
	) {
		const defaultUpdates =
			request.targetAlgorithm === 'mlp-classifier' ||
			request.targetAlgorithm === 'mlp-regressor'
				? 200
				: 1000;
		const maximumUpdates =
			request.strategy.kind === 'hyperband'
				? request.strategy.maxResource
				: Math.max(
						numericOptionSize(baseOptions?.maxIter, defaultUpdates),
						numericOptionSize(baseOptions?.maxIterations, defaultUpdates),
						numericOptionSize(baseOptions?.nIterations, defaultUpdates),
						maximumOption('maxIter', defaultUpdates),
						maximumOption('maxIterations', defaultUpdates),
						maximumOption('nIterations', defaultUpdates)
					);
		// Loss history keeps one JS record per completed update; include object overhead conservatively.
		estimate += maximumUpdates * 128;
	}
	const classCount = request.classLabels?.length ?? 0;
	if (
		request.targetAlgorithm === 'logistic-regression' &&
		classCount > 2 &&
		(baseOptions?.multiClass === 'multinomial' || domainHas('multiClass', 'multinomial'))
	) {
		// One softmax model holds K × (C + 1) parameters. Bound the optimiser state over solvers:
		// Adam moments (2 vectors) and the L-BFGS history (2 × 10 vectors) on the orchestrator.
		estimate += classCount * (columns + 1) * 8 * 22;
		// Coordinate descent keeps an n × K logit buffer in its compute worker.
		if (
			baseOptions?.solver === 'coordinate_descent' ||
			domainHas('solver', 'coordinate_descent')
		)
			estimate += rows * classCount * 8;
	}
	if (
		request.targetAlgorithm === 'support-vector-classifier' ||
		request.targetAlgorithm === 'support-vector-regressor'
	) {
		// LIBSVM currently allocates a fixed 100 MiB kernel cache per active fit.
		estimate = Math.max(estimate, 100 * 1024 * 1024 + rows * (columns + 4) * 8);
	}
	if (request.targetAlgorithm === 'pca') {
		const components = Math.min(
			rows,
			columns,
			maximumOption('nComponents', Math.min(rows, columns))
		);
		estimate = Math.max(
			estimate,
			columns * components * 8 * 4 +
				rows * components * 8 +
				validationRows * columns * 8 * 8 +
				covarianceBytes(columns, workers)
		);
	}
	if (request.targetAlgorithm === 'pca-pipeline') {
		const components = Math.min(
			rows,
			columns,
			maximumOption('pca.nComponents', Math.min(rows, columns))
		);
		// PCA currently forms a dense feature covariance matrix. Include its eigensolver
		// scratch space, the projected training rows, and the downstream fit buffers.
		estimate = Math.max(
			estimate,
			covarianceBytes(columns, workers) +
				rows * columns * 8 * 3 +
				rows * components * 8 * 3 +
				validationRows * columns * 8 * 2 +
				validationRows * components * 8 * 2
		);
	}
	if (request.targetAlgorithm === 'k-means') {
		const clusters = maximumOption('nClusters', 8);
		estimate = Math.max(
			estimate,
			clusters * columns * 8 * 4 + rows * 8 * 4 + validationRows * 8 * 2
		);
	}
	if (
		request.targetAlgorithm === 'k-neighbors-classifier' ||
		request.targetAlgorithm === 'k-neighbors-regressor' ||
		(request.targetAlgorithm === 'pca-pipeline' &&
			(request.pipelineEstimator?.algorithm === 'k-neighbors-classifier' ||
				request.pipelineEstimator?.algorithm === 'k-neighbors-regressor'))
	) {
		const pipeline = request.targetAlgorithm === 'pca-pipeline';
		const key = pipeline ? 'estimator.algorithm' : 'algorithm';
		const domain = domains[key] as
			{ readonly kind?: string; readonly values?: readonly unknown[] } | undefined;
		const pipelineBase = request.baseOptions as
			{ readonly estimatorOptions?: { readonly algorithm?: unknown } } | undefined;
		const estimator = request.pipelineEstimator;
		const pipelineAlgorithm =
			estimator &&
			(estimator.algorithm === 'k-neighbors-classifier' ||
				estimator.algorithm === 'k-neighbors-regressor')
				? estimator.options?.algorithm
				: undefined;
		const fixed = pipeline
			? (pipelineBase?.estimatorOptions?.algorithm ?? pipelineAlgorithm)
			: baseOptions?.algorithm;
		const hasTree =
			fixed === 'kd_tree' ||
			fixed === 'ball_tree' ||
			(domain?.kind === 'categorical' &&
				domain.values?.some((value) => value === 'kd_tree' || value === 'ball_tree'));
		let indexBytes = 0;
		if (hasTree) {
			try {
				indexBytes = neighborIndexLayout(rows, columns, 1, 'ball_tree').length * 8;
			} catch {
				indexBytes = Infinity;
			}
		}
		estimate = Math.max(
			estimate,
			trainingBytes * 2 + validationBytes * 4 + indexBytes * 3 + (hasTree ? rows * 8 : 0)
		);
	}
	if (
		request.targetAlgorithm === 'decision-tree-classifier' ||
		request.targetAlgorithm === 'decision-tree-regressor'
	) {
		estimate = Math.max(estimate, rows * (columns * 16 * workers + 128));
		// Native categorical splits keep a level table of at most 256 × K doubles per such feature
		// for the node being split.
		estimate +=
			countCategoricalFeatures(baseOptions ?? {}) *
			256 *
			Math.max(1, request.classLabels?.length ?? 1) *
			8;
	}
	if (request.targetAlgorithm === 'polynomial-regression') {
		const degree = maximumOption('degree', 2);
		const interactionDomain = domains.interactionOnly as
			{ readonly kind?: string; readonly values?: readonly unknown[] } | undefined;
		const interactionOnly =
			interactionDomain?.kind === 'categorical'
				? Boolean(interactionDomain.values?.length) &&
					interactionDomain.values!.every((value) => value === true)
				: baseOptions?.interactionOnly === true;
		const includeBiasDomain = domains.includeBias as
			{ readonly kind?: string; readonly values?: readonly unknown[] } | undefined;
		const includeBias = Boolean(
			baseOptions?.includeBias === true ||
			(includeBiasDomain?.kind === 'categorical' &&
				includeBiasDomain.values?.some((value) => value === true))
		);
		const expandedColumns = polynomialFeatureEstimate(
			columns,
			degree,
			interactionOnly,
			includeBias
		);
		estimate = Math.max(
			estimate,
			rows * expandedColumns * 8 * (workers + 2) + validationRows * expandedColumns * 8 * 2
		);
	}
	if (
		request.targetAlgorithm === 'mlp-classifier' ||
		request.targetAlgorithm === 'mlp-regressor'
	) {
		const baseHidden = (request.baseOptions as Readonly<Record<string, unknown>> | undefined)
			?.hiddenLayerSizes;
		const domain = domains.hiddenLayerSizes as
			| {
					readonly kind?: string;
					readonly max?: number;
					readonly values?: readonly unknown[];
			  }
			| undefined;
		const outputWidth =
			request.targetAlgorithm === 'mlp-classifier'
				? request.classLabels?.length === 2
					? 1
					: Math.max(2, request.classLabels?.length ?? 2)
				: request.data.targetCount;
		const hiddenValues =
			domain?.kind === 'categorical'
				? [...(domain.values ?? []), ...(baseHidden === undefined ? [] : [baseHidden])]
				: domain && domain.kind !== 'categorical'
					? [domain.max, ...(baseHidden === undefined ? [] : [baseHidden])]
					: [baseHidden ?? 100];
		let maxParameterCount = 0;
		let maxActivationWidth = outputWidth;
		for (const value of hiddenValues) {
			const hidden = typeof value === 'number' ? [value] : Array.isArray(value) ? value : [];
			if (
				hidden.length === 0 ||
				hidden.some((width) => typeof width !== 'number' || !Number.isFinite(width))
			)
				continue;
			const sizes = [columns, ...(hidden as number[]), outputWidth];
			let parameterCount = 0;
			let activationWidth = outputWidth;
			for (let index = 0; index < sizes.length - 1; index += 1) {
				const inputWidth = sizes[index]!;
				const layerWidth = sizes[index + 1]!;
				parameterCount += inputWidth * layerWidth + layerWidth;
				if (index > 0) activationWidth += inputWidth;
			}
			maxParameterCount = Math.max(maxParameterCount, parameterCount);
			maxActivationWidth = Math.max(maxActivationWidth, activationWidth);
		}
		// Best-weight restoration keeps one owned copy of every parameter (8 · P bytes).
		const restoration =
			baseOptions?.restoreBestWeights === true ||
			(baseOptions?.restoreBestWeights === undefined &&
				baseOptions?.earlyStopping === true) ||
			domainHas('restoreBestWeights', true) ||
			(baseOptions?.restoreBestWeights === undefined && domainHas('earlyStopping', true));
		estimate = Math.max(
			estimate,
			maxParameterCount * 8 * (workers + 2) +
				(restoration ? maxParameterCount * 8 : 0) +
				rows * maxActivationWidth * 8 * 2 +
				validationRows * outputWidth * 8
		);
	}
	return estimate;
}

/** Estimate polynomial expansion width without allocating an expanded matrix.
 * @param features - Input feature dimension.
 * @param degree - Largest candidate polynomial degree.
 * @param interactionOnly - Whether repeated powers are excluded.
 * @param includeBias - Whether a constant expansion column is included.
 * @returns Estimated number of polynomial feature columns, or infinity when unsafe.
 * @throws This helper does not throw for non-negative integer inputs.
 * @example
 * ```ts
 * const columns = polynomialFeatureEstimate(4, 3, false, false);
 * ```
 * @internal
 */
export function polynomialFeatureEstimate(
	features: number,
	degree: number,
	interactionOnly: boolean,
	includeBias: boolean
): number {
	if (!Number.isSafeInteger(features) || !Number.isSafeInteger(degree))
		return Number.POSITIVE_INFINITY;
	if (interactionOnly) {
		let total = includeBias ? 1 : 0;
		for (let current = 1; current <= Math.min(features, degree); current += 1) {
			total += boundedBinomial(features, current);
			if (!Number.isSafeInteger(total)) return Number.POSITIVE_INFINITY;
		}
		return total;
	}
	const total = boundedBinomial(features + degree, Math.min(features, degree)) - 1;
	return total + (includeBias ? 1 : 0);
}

/** Calculate a binomial coefficient until it exceeds JavaScript's safe integer range.
 * @param n - Number of available elements.
 * @param k - Number of selected elements.
 * @returns The exact safe coefficient or infinity when it is too large.
 * @throws This helper does not throw for non-negative integer inputs.
 * @example
 * ```ts
 * const combinations = boundedBinomial(8, 2);
 * ```
 * @internal
 */
function boundedBinomial(n: number, k: number): number {
	if (!Number.isSafeInteger(n) || !Number.isSafeInteger(k) || n < 0 || k < 0 || k > n)
		return Number.POSITIVE_INFINITY;
	let result = 1;
	for (let index = 1; index <= Math.min(k, n - k); index += 1) {
		result = (result * (n - index + 1)) / index;
		if (!Number.isSafeInteger(result)) return Number.POSITIVE_INFINITY;
	}
	return result;
}

/** Read a numeric shape option when estimating model memory.
 * @param value - Candidate numeric option value.
 * @param fallback - Safe size used for non-numeric inputs.
 * @returns At least one and at least the fallback value.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const size = numericOptionSize(32, 8);
 * ```
 * @internal
 */
export function numericOptionSize(value: unknown, fallback: number): number {
	if (typeof value === 'number' && Number.isFinite(value)) return Math.max(1, value);
	return fallback;
}
