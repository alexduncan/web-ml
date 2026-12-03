import { CROSS_VALIDATION_ALGORITHMS } from './supervised-algorithms';
import type { TabularOutputColumn } from './tabular-preprocessing';
import {
	alignProbabilityColumns,
	createClassificationExtraction,
	extractClassificationStep,
	type ClassificationExtraction
} from './model-evaluation';
import { canonicalScoring, SCORER_DEFINITIONS, selectSingleLabelScore } from '../metrics/scorers';
import { SVC } from '../models/support-vector-machines/support-vector-classifier';
import {
	allocateEvaluationFloat,
	checkEvaluationFloatExtent,
	evaluationAllocation,
	baselineEvaluationBlock,
	buildClassifierEvaluationResult,
	classificationPartitionReport,
	makeEvaluationBlock,
	validateClassifierEvaluation,
	type ClassificationEvaluationBlock,
	type ClassificationPartitionReport,
	type ClassificationBaseline,
	type PartitionedClassifierEvaluationOptions,
	type ClassifierEvaluationResult
} from './classifier-evaluation';
import { array, reshape, type NDArrayCore } from 'numpy-ts/core';
import { accuracyScore, f1Score } from '../metrics/classification';
import {
	classificationDiagnosticsFromIndices,
	classificationDiagnostics,
	MAX_DIAGNOSTIC_CLASSES,
	regressionDiagnostics
} from '../metrics/diagnostics';
import type { ClassificationDiagnostics, RegressionDiagnostics } from '../metrics/diagnostics';
import { evaluateClassification } from '../metrics/classification-report';
import { evaluateRegression, evaluateRegressionInternal } from '../metrics/regression-report';
import type { ClassificationLabel, Classifier, Regressor } from '../types';
import { createAbortError, TrainingError } from './errors';
import { isCoalescibleTrainingEvent } from './event-stream';
import {
	assertFittedModelHook,
	buildHookPreprocessing,
	invokeFittedModelHook,
	type FittedModelHook,
	type FittedModelPreprocessingContext
} from './fitted-model-hook';
import { firstClassBelow, foldCountIssue } from './partition-feasibility';
import {
	assertPartitionRows,
	assertPartitionTargets,
	computePartitionKey,
	kFoldStep,
	partitionPlanForRequest,
	targetDigest,
	type KFoldPartitionPlan
} from './partition-plan';
import {
	assertClassWeight,
	assertObservedPriors,
	assertOriginalClassOptions
} from './class-label-options';
import {
	assertTabularOptions,
	type FittedTabularPreprocessor,
	type TabularPreprocessingOptions
} from './tabular-preprocessing';
import { createTrainingClient, disposeHydratedResult } from './training-client';
import {
	indexedTrainingData,
	indicesForFold,
	isClassifier,
	resolveClassLabels
} from './cross-validation';
import type {
	ClassificationScoring,
	RegressionScoring,
	NestedCVAlgorithm,
	NestedCVClassifier,
	NestedCVRegressor
} from './cross-validation';
import type {
	DatasetProvider,
	FittedModelFor,
	TrainingData,
	TrainingEvent,
	TrainingMetrics,
	TrainingOptionsFor,
	TrainingRequestFor
} from './types';

/** Supervised estimator families supported by fixed-option cross-validation. */
export type CrossValidationAlgorithm = Exclude<NestedCVAlgorithm, 'pca-pipeline'>;
export interface CrossValidationClassificationMetrics {
	readonly accuracy: number;
	readonly precision: number;
	readonly recall: number;
	readonly f1: number;
	readonly logLoss: number;
}
export interface CrossValidationRegressionMetrics {
	readonly r2: number;
	readonly meanAbsoluteError: number;
	readonly meanSquaredError: number;
	readonly rootMeanSquaredError: number;
	readonly rootMeanSquaredLogarithmicError: number;
}
/** Classifiers use exactly the tuning catalogue's ClassificationScoring and regressors use RegressionScoring. */
export type CrossValidationScoring<A extends CrossValidationAlgorithm> =
	A extends NestedCVClassifier ? ClassificationScoring : RegressionScoring;

/** Score a fixed-CV fold using the shared supervised scorer rules. @internal */
export function scoreCrossValidationFold(input: {
	readonly model: FittedModelFor<NestedCVClassifier> | FittedModelFor<NestedCVRegressor>;
	readonly features: {
		readonly values: Float64Array;
		readonly rows: number;
		readonly columns: number;
	};
	readonly targets: ArrayLike<number>;
	readonly labels?: readonly ClassificationLabel[];
	readonly scoring: CrossValidationScoring<CrossValidationAlgorithm>;
	readonly foldIndex: number;
	readonly extraction?: ClassificationExtraction;
	readonly predicted?: ClassificationLabel[];
}): number {
	const { model, features, labels, foldIndex } = input;
	const scoring = canonicalScoring(input.scoring);
	try {
		if (labels) {
			const needsProbability = [
				'log-loss',
				'brier-score',
				'roc-auc',
				'average-precision'
			].includes(scoring);
			const margins =
				(scoring === 'roc-auc' || scoring === 'average-precision') &&
				labels.length === 2 &&
				model instanceof SVC &&
				!model.probability;
			let extraction = input.extraction;
			if (
				margins &&
				(!model.classes_.includes(labels[0]!) || !model.classes_.includes(labels[1]!))
			)
				throw new Error('undefined-for-validation-classes');
			if (!extraction && needsProbability) {
				extraction = createClassificationExtraction(
					model as FittedModelFor<NestedCVClassifier>,
					features,
					margins ? labels[1] : undefined,
					{ probabilities: !margins, decisionScores: margins }
				);
				for (let start = 0; start < features.rows;)
					start = extractClassificationStep(extraction, start, !!input.predicted);
			}
			let predicted: ClassificationLabel[];
			if (input.predicted) predicted = input.predicted;
			else if (
				extraction?.predictions.length === features.rows &&
				Array.isArray(extraction.predictions)
			)
				predicted = extraction.predictions;
			else {
				const source = array(features.values),
					matrix = reshape(source, [features.rows, features.columns]);
				try {
					predicted = (model as Classifier).predict(matrix);
				} finally {
					if (matrix !== source) matrix.dispose();
					source.dispose();
				}
			}
			const probabilities =
				extraction?.probabilities &&
				alignProbabilityColumns(
					extraction.probabilities,
					features.rows,
					extraction.classes,
					labels
				);
			const scores =
				margins && extraction?.decisionScores
					? Float64Array.from(extraction.decisionScores, (value) =>
							extraction!.positiveLabel === labels[1] ? value : -value
						)
					: undefined;
			return selectSingleLabelScore({
				scoring,
				classes: labels,
				truth: Array.from(input.targets, (value) => labels[value]!),
				predicted,
				probabilities,
				scores,
				positiveLabel: labels.length === 2 ? labels[1] : undefined
			});
		}
		const source = array(features.values),
			matrix = reshape(source, [features.rows, features.columns]);
		try {
			const prediction = (model as Regressor).predict(matrix);
			try {
				const report = evaluateRegressionInternal(
					{
						yTrue: Float64Array.from(input.targets),
						yPred: Float64Array.from({ length: prediction.size }, (_, i) =>
							Number(prediction.iget(i))
						),
						sampleCount: features.rows,
						outputCount: 1
					},
					scoring === 'median-absolute-error'
				);
				const field = SCORER_DEFINITIONS[scoring].field as keyof typeof report;
				const value = report[field];
				if (typeof value === 'number') return value;
				if (value && typeof value === 'object' && 'available' in value) {
					if (value.available) return value.value;
					throw new Error(value.reason);
				}
				throw new Error('unavailable');
			} finally {
				prediction.dispose();
			}
		} finally {
			if (matrix !== source) matrix.dispose();
			source.dispose();
		}
	} catch (error) {
		if (error instanceof TrainingError) throw error;
		throw new TrainingError(
			'numerical-failure',
			`Fold ${foldIndex} scorer ${input.scoring}: ${error instanceof Error ? error.message : String(error)}`
		);
	}
}
export type CrossValidationMetrics<A extends CrossValidationAlgorithm> =
	A extends NestedCVClassifier
		? CrossValidationClassificationMetrics
		: CrossValidationRegressionMetrics;
export type CrossValidationDiagnostics<A extends CrossValidationAlgorithm> =
	A extends NestedCVClassifier ? ClassificationDiagnostics : RegressionDiagnostics;

function averageFixedMetrics<
	M extends CrossValidationClassificationMetrics | CrossValidationRegressionMetrics
>(values: readonly M[]): M {
	const first = values[0];
	if (!first) throw new TrainingError('numerical-failure', 'No fixed-CV metrics to average.');
	const result: Record<string, number> = {};
	for (const key of Object.keys(first))
		result[key] =
			values.reduce((sum, value) => sum + Number(value[key as keyof M]), 0) / values.length;
	return result as unknown as M;
}

/** Options shared by seeded and planned fixed cross-validation. */
export interface CrossValidationRequestBase<
	A extends CrossValidationAlgorithm = CrossValidationAlgorithm
> {
	readonly algorithm: A;
	readonly data: DatasetProvider;
	readonly options?: Partial<TrainingOptionsFor<A>>;
	readonly scoring: CrossValidationScoring<A>;
	readonly classLabels?: readonly ClassificationLabel[];
	readonly includeMetrics?: boolean;
	readonly evaluation?: A extends NestedCVClassifier
		? PartitionedClassifierEvaluationOptions
		: never;
	/** Fit one final model on all rows. Defaults to false. */
	readonly refit?: boolean;
	/**
	 * Opt-in tabular preprocessing. `data` then carries raw codes; each fold learns its own
	 * transformer from its training complement and applies it to its held-out rows.
	 */
	readonly preprocessing?: TabularPreprocessingOptions;
}
/** Fixed-option cross-validation request. */
export type CrossValidationRequest<A extends CrossValidationAlgorithm = CrossValidationAlgorithm> =
	CrossValidationRequestBase<A> &
		(
			| { readonly folds: number; readonly randomState?: number; readonly partitions?: never }
			| {
					readonly folds?: number;
					readonly randomState?: never;
					readonly partitions: KFoldPartitionPlan;
			  }
		);
/** Results for one held-out fold. */
export interface CrossValidationFoldResult {
	readonly foldIndex: number;
	readonly score: number;
	/** Page-side wall-clock milliseconds for this fold, measured with `performance.now()`. It starts when the fold begins, before its `fold-start` event, and ends when the fold's score and any requested evaluation outputs and reports have been collected. It includes selecting and streaming the fold's training rows, the fold's worker training request with its lock and queue waits, worker-pool startup, worker data loading, fitting, result transfer, hydration and scoring. It excludes the `onModel` hook and model disposal. */
	readonly durationMs: number;
	readonly validationSampleCount: number;
	readonly validationIndices: Uint32Array;
	/** Encoded feature names of this fold's fit; present when `preprocessing` was requested. */
	readonly featureNamesOut?: readonly string[];
	/** Source-column mapping aligned with featureNamesOut. */
	readonly outputColumns?: readonly TabularOutputColumn[];
}
/** Caller-owned full-data model; dispose SVC and SVR models when finished. */
export interface CrossValidationRefit<A extends CrossValidationAlgorithm> {
	readonly model: FittedModelFor<A>;
	/** Page-side wall-clock milliseconds for the full-data refit, measured with `performance.now()`. It starts after the `refit-start` event, when the refit begins building its training rows and worker request, and ends after the refit model has been hydrated and its forwarded worker event stream has drained. It includes the request's lock and queue waits, worker-pool startup, worker data loading, fitting and result transfer. It excludes the folds and the `onModel` hook. */
	readonly durationMs: number;
	readonly sampleCount: number;
	/** Transformer fitted on all rows; present when `preprocessing` was requested. */
	readonly preprocessor?: FittedTabularPreprocessor;
	/** Encoded feature names of the full-data fit; present with `preprocessor`. */
	readonly featureNamesOut?: readonly string[];
	/** Source-column mapping aligned with featureNamesOut. */
	readonly outputColumns?: readonly TabularOutputColumn[];
}
/** Aggregate out-of-fold result. */
export interface CrossValidationResult<
	A extends CrossValidationAlgorithm = CrossValidationAlgorithm
> {
	readonly algorithm: A;
	readonly scoring: CrossValidationScoring<A>;
	readonly options: Readonly<Partial<TrainingOptionsFor<A>>>;
	/** Identifier of the target binding and validation fold assignments. */
	readonly partitionKey: string;
	readonly folds: readonly CrossValidationFoldResult[];
	readonly meanScore: number;
	readonly standardDeviation: number;
	readonly diagnostics: CrossValidationDiagnostics<A>;
	readonly metrics?: CrossValidationMetrics<A>;
	readonly evaluation?: A extends NestedCVClassifier ? ClassifierEvaluationResult : never;
	readonly refit?: CrossValidationRefit<A>;
}
/** Events emitted by a fixed-option cross-validation run. */
export type CrossValidationEvent =
	| { readonly type: 'fold-start'; readonly foldIndex: number; readonly foldCount: number }
	| { readonly type: 'fold-progress'; readonly foldIndex: number; readonly event: TrainingEvent }
	| {
			readonly type: 'fold-complete';
			readonly foldIndex: number;
			readonly score: number;
			readonly meanScore: number;
	  }
	| { readonly type: 'refit-start'; readonly sampleCount: number }
	| { readonly type: 'refit-progress'; readonly event: TrainingEvent }
	| {
			readonly type: 'refit-complete';
			/** The same value as `CrossValidationRefit.durationMs`. */
			readonly durationMs: number;
	  }
	| { readonly type: 'completed' }
	| { readonly type: 'cancelled' }
	| {
			readonly type: 'failed';
			readonly error: { readonly code: string; readonly message: string };
	  };
/** Observable and cancellable cross-validation run. */
export interface CrossValidationRun<A extends CrossValidationAlgorithm = CrossValidationAlgorithm> {
	readonly events: AsyncIterable<CrossValidationEvent>;
	readonly result: Promise<CrossValidationResult<A>>;
	readonly trainingMetrics: Promise<TrainingMetrics>;
	cancel(): void;
}

/** Queue that coalesces matching trailing progress and waiting updates only. @internal */
export class CrossValidationEventStream<
	E extends CrossValidationEvent = CrossValidationEvent
> implements AsyncIterable<E> {
	private readonly values: E[] = [];
	private readonly waiters: Array<(result: IteratorResult<E>) => void> = [];
	private closed = false;
	push(event: E): void {
		if (this.closed) return;
		const waiter = this.waiters.shift();
		if (waiter) {
			waiter({ done: false, value: event });
			return;
		}
		const last = this.values.at(-1);
		if (
			event.type === 'fold-progress' &&
			last?.type === 'fold-progress' &&
			last.foldIndex === event.foldIndex &&
			isCoalescibleTrainingEvent(event.event) &&
			isCoalescibleTrainingEvent(last.event) &&
			last.event.type === event.event.type
		)
			this.values[this.values.length - 1] = event;
		else if (
			event.type === 'refit-progress' &&
			last?.type === 'refit-progress' &&
			isCoalescibleTrainingEvent(event.event) &&
			isCoalescibleTrainingEvent(last.event) &&
			last.event.type === event.event.type
		)
			this.values[this.values.length - 1] = event;
		else this.values.push(event);
	}
	close(): void {
		this.closed = true;
		while (this.waiters.length) this.waiters.shift()?.({ done: true, value: undefined });
	}
	[Symbol.asyncIterator](): AsyncIterator<E> {
		return {
			next: () => {
				const value = this.values.shift();
				if (value) return Promise.resolve({ done: false, value });
				if (this.closed) return Promise.resolve({ done: true, value: undefined });
				return new Promise((resolve) => this.waiters.push(resolve));
			}
		};
	}
}

/**
 * Evaluate a supervised estimator with fixed options on held-out folds from a seed or a supplied plan.
 * Each fold and optional refit requests the origin lock separately, so other runs may interleave.
 *
 * @param request - Data, estimator options, scoring and partition settings.
 * @param options - Optional external cancellation signal.
 * @returns A cancellable run with events, result, and timing.
 * @throws {Error} Failures are returned through the run promises. An unscorable
 * fold fails with `numerical-failure` and `Fold ${foldIndex} scorer ${scoring}: ${reason}`.
 * @example
 * ```ts
 * import { ArrayDatasetProvider, crossValidate } from 'web-ml';
 *
 * const data = new ArrayDatasetProvider(
 *   6, 1, 1,
 *   new Float64Array([1, 2, 3, 4, 5, 6]),
 *   new Float64Array([3, 5, 7, 9, 11, 13])
 * );
 * const result = await crossValidate({
 *   algorithm: 'linear-regression', data, folds: 3, scoring: 'r2',
 *   options: { solver: 'ols' }, randomState: 7
 * }).result;
 * console.log(result.meanScore, result.diagnostics.residuals);
 * ```
 */
export function crossValidate<A extends CrossValidationAlgorithm>(
	request: CrossValidationRequest<A>,
	options: {
		readonly signal?: AbortSignal;
		/** Awaited page-side hook called with every fitted fold and refit model before disposal. */
		readonly onModel?: FittedModelHook<FittedModelFor<A>>;
	} = {}
): CrossValidationRun<A> {
	const controller = new AbortController(),
		stream = new CrossValidationEventStream();
	const abort = () => controller.abort();
	if (options.signal?.aborted) abort();
	else options.signal?.addEventListener('abort', abort, { once: true });
	const outcome = runCrossValidation(request, controller.signal, stream, options.onModel)
		.then((value) => {
			if (controller.signal.aborted) {
				if (value.result.refit) disposeHydratedResult(value.result.refit.model);
				throw createAbortError();
			}
			stream.push({ type: 'completed' });
			return value;
		})
		.catch((error: unknown) => {
			if (
				controller.signal.aborted ||
				(error instanceof Error && error.name === 'AbortError')
			) {
				const e =
					error instanceof Error && error.name === 'AbortError'
						? error
						: createAbortError();
				stream.push({ type: 'cancelled' });
				throw e;
			}
			stream.push({
				type: 'failed',
				error: {
					code: error instanceof TrainingError ? error.code : 'numerical-failure',
					message: error instanceof Error ? error.message : String(error)
				}
			});
			throw error;
		})
		.finally(() => {
			options.signal?.removeEventListener('abort', abort);
			stream.close();
		});
	const result = outcome.then((value) => value.result),
		trainingMetrics = outcome.then((value) => value.trainingMetrics);
	trainingMetrics.catch(() => undefined);
	return { events: stream, result, trainingMetrics, cancel: abort };
}

const algorithms: readonly CrossValidationAlgorithm[] = CROSS_VALIDATION_ALGORITHMS;
function invalid(message: string): never {
	throw new TrainingError('invalid-request', message);
}
/** Gather raw coded rows by source index into a fresh row-major buffer. @internal */
function gatherCodes(
	features: Float64Array,
	featureCount: number,
	indices: Uint32Array
): Float64Array {
	const codes = new Float64Array(indices.length * featureCount);
	for (let row = 0; row < indices.length; row++)
		codes.set(
			features.subarray(indices[row]! * featureCount, (indices[row]! + 1) * featureCount),
			row * featureCount
		);
	return codes;
}
function checkAbort(signal: AbortSignal): void {
	if (signal.aborted) throw createAbortError();
}

function buildTrainingRequest<A extends CrossValidationAlgorithm>(
	algorithm: A,
	data: TrainingData,
	options: Partial<TrainingOptionsFor<A>>,
	labels?: readonly ClassificationLabel[],
	preprocessing?: TabularPreprocessingOptions
): TrainingRequestFor<A> {
	// The algorithm discriminant determines the corresponding option and model types.
	return {
		algorithm,
		data,
		options,
		...(labels ? { classLabels: labels } : {}),
		...(preprocessing ? { preprocessing } : {})
	} as TrainingRequestFor<A>;
}

/** @internal */
export async function extractEvaluationRows(
	model: FittedModelFor<NestedCVClassifier>,
	values: Float64Array,
	rows: number,
	columns: number,
	positive: ClassificationLabel | null,
	signal: AbortSignal,
	skipPredictions: boolean,
	binaryAxis: boolean,
	scores = true
) {
	const fitted = model as Classifier;
	const effectivePositive =
		positive !== null && fitted.classes_.includes(positive) ? positive : undefined;
	checkEvaluationFloatExtent(rows * fitted.classes_.length);
	const state = evaluationAllocation(() =>
		createClassificationExtraction(model, { values, rows, columns }, effectivePositive, {
			probabilities: scores,
			decisionScores: scores && binaryAxis
		})
	);
	for (let offset = 0; offset < rows;) {
		checkAbort(signal);
		offset = extractClassificationStep(state, offset, skipPredictions, evaluationAllocation);
		if (offset < rows) await new Promise<void>((resolve) => setTimeout(resolve, 0));
	}
	checkAbort(signal);
	return state;
}

async function runCrossValidation<A extends CrossValidationAlgorithm>(
	input: CrossValidationRequest<A>,
	signal: AbortSignal,
	stream: CrossValidationEventStream,
	hook?: FittedModelHook<FittedModelFor<A>>
): Promise<{ result: CrossValidationResult<A>; trainingMetrics: TrainingMetrics }> {
	const started = performance.now();
	checkAbort(signal);
	assertFittedModelHook(hook);
	if (!input || !algorithms.includes(input.algorithm))
		invalid('Unsupported cross-validation algorithm.');
	if ('maxWorkers' in input || 'memoryBudgetBytes' in input)
		invalid('Tuning resource controls are not supported.');
	const plan = partitionPlanForRequest(input.partitions, 'k-fold', input.randomState);
	if (plan && input.folds !== undefined && input.folds !== plan.folds)
		invalid('folds does not match the partition plan.');
	const request = plan ? { ...input, folds: plan.folds } : input;
	const { data, folds } = request;
	if (
		!data ||
		folds === undefined ||
		foldCountIssue(folds, data.sampleCount) !== undefined ||
		!Number.isSafeInteger(data.sampleCount) ||
		!Number.isSafeInteger(data.featureCount) ||
		data.featureCount < 1 ||
		data.targetCount !== 1
	)
		invalid('Invalid data dimensions or fold count.');
	if (plan) assertPartitionRows(plan, data.sampleCount);
	if (request.randomState !== undefined && !Number.isFinite(request.randomState))
		invalid('randomState must be finite.');
	assertOriginalClassOptions(request);
	if (request.preprocessing !== undefined)
		assertTabularOptions(request.preprocessing, data.featureCount);
	if (request.includeMetrics !== undefined && typeof request.includeMetrics !== 'boolean')
		invalid('includeMetrics must be boolean.');
	if (request.refit !== undefined && typeof request.refit !== 'boolean')
		invalid('refit must be boolean.');
	const classifier = isClassifier(request.algorithm);
	const fixedOptions: Partial<TrainingOptionsFor<A>> = { ...request.options };
	const definition = Object.hasOwn(SCORER_DEFINITIONS, request.scoring)
		? SCORER_DEFINITIONS[request.scoring]
		: undefined;
	if (classifier) {
		if (!definition || (definition.task !== 'classification' && definition.task !== 'binary'))
			invalid('Invalid classifier scoring.');
		if (
			request.algorithm === 'logistic-regression' &&
			'multiLabel' in fixedOptions &&
			fixedOptions.multiLabel !== undefined &&
			fixedOptions.multiLabel !== false
		)
			invalid('Multi-label classifiers are not supported.');
		if (
			request.algorithm === 'support-vector-classifier' &&
			request.includeMetrics &&
			(!('probability' in fixedOptions) || fixedOptions.probability !== true)
		)
			invalid('SVC metrics require probability: true.');
	} else {
		if (request.evaluation !== undefined) invalid('Evaluation requires a classifier.');
		if (request.classLabels !== undefined || !definition || definition.task !== 'regression')
			invalid('Invalid regressor scoring or classLabels.');
	}
	const features = new Float64Array(data.sampleCount * data.featureCount),
		targets = new Float64Array(data.sampleCount);
	const preprocessing = request.preprocessing;
	if (preprocessing) {
		// Raw rows use NaN for a missing value, so an unwritten cell is marked +Infinity instead.
		features.fill(Number.POSITIVE_INFINITY);
		targets.fill(Number.NaN);
	}
	await data.load(features, targets, signal);
	checkAbort(signal);
	if (
		features.some((value) =>
			preprocessing ? value === Infinity || value === -Infinity : !Number.isFinite(value)
		) ||
		targets.some((value) => !Number.isFinite(value))
	)
		invalid(
			preprocessing
				? 'Raw features must be finite or NaN (missing), unwritten cells are rejected, and targets must be finite.'
				: 'Features and targets must be finite.'
		);
	let labels: readonly ClassificationLabel[] | undefined;
	if (classifier) {
		if (targets.some((t) => !Number.isInteger(t) || t < 0 || t >= MAX_DIAGNOSTIC_CLASSES))
			invalid('Classification targets must be non-negative integers.');
		labels = resolveClassLabels({
			algorithm: request.algorithm,
			classLabels: request.classLabels,
			targets
		});
		if (
			labels.length < 2 ||
			labels.length > MAX_DIAGNOSTIC_CLASSES ||
			labels.some(
				(label) =>
					!(
						typeof label === 'string' ||
						typeof label === 'boolean' ||
						(typeof label === 'number' && Number.isFinite(label))
					)
			) ||
			targets.some((t) => t >= labels!.length)
		)
			invalid('Invalid classLabels or target indices.');
		if (request.scoring === 'f1' && labels.length !== 2)
			invalid('F1 scoring requires two classes.');
		if (definition?.task === 'binary' && labels.length !== 2)
			invalid(`${request.scoring} scoring requires two classes.`);
		if (
			request.algorithm === 'support-vector-classifier' &&
			(!('probability' in fixedOptions) || fixedOptions.probability !== true) &&
			(request.scoring === 'log-loss' ||
				request.scoring === 'brier-score' ||
				(labels.length > 2 &&
					(request.scoring === 'roc-auc' || request.scoring === 'average-precision')))
		)
			invalid('SVC log-loss requires probability: true in baseOptions or searchSpace.');
	} else {
		if (request.includeMetrics && targets.some((t) => t < 0))
			invalid('Regression metrics require non-negative targets.');
		if (
			(request.scoring === 'mean-squared-log-error' ||
				request.scoring === 'root-mean-squared-log-error') &&
			targets.some((t) => t < 0)
		)
			invalid(`${request.scoring} scoring requires non-negative targets.`);
	}
	if (plan) assertPartitionTargets(plan, targets, data.targetCount);
	else if (classifier && labels) {
		const rowsPerClass = new Array<number>(labels.length).fill(0);
		for (const target of targets) rowsPerClass[target] = rowsPerClass[target]! + 1;
		const observed = rowsPerClass.flatMap((count, classIndex) =>
			count > 0 ? [{ classIndex, count }] : []
		);
		const short = firstClassBelow(observed, folds);
		if (short !== undefined)
			invalid(`Class ${short} needs at least ${folds} rows for stratified folds.`);
	}
	const evaluationOptions = request.evaluation as
		PartitionedClassifierEvaluationOptions | undefined;
	const evaluationPositive =
		evaluationOptions !== undefined && labels
			? validateClassifierEvaluation(evaluationOptions, labels)
			: null;
	const evaluationBlocks: ClassificationEvaluationBlock[] = [];
	const evaluationTrainingReports: ClassificationPartitionReport[] = [];
	const evaluationBaselines = (evaluationOptions?.baselines ?? []).map((strategy) => ({
		strategy,
		blocks: [] as ClassificationEvaluationBlock[]
	}));
	const assignments =
		plan?.assignments ??
		kFoldStep(
			targets,
			data.targetCount,
			folds,
			request.randomState ?? 0,
			classifier ? 'classification' : 'regression'
		);
	if (classifier && labels) {
		if (
			request.algorithm === 'logistic-regression' ||
			request.algorithm === 'support-vector-classifier' ||
			request.algorithm === 'decision-tree-classifier'
		)
			assertClassWeight(
				(fixedOptions as { readonly classWeight?: unknown }).classWeight,
				labels
			);
		for (let foldIndex = 0; foldIndex < folds; foldIndex += 1)
			assertObservedPriors(
				request.algorithm,
				fixedOptions as Readonly<Record<string, unknown>>,
				labels,
				indicesForFold(assignments, foldIndex, false).map((row) => targets[row]!),
				`training complement of outer fold ${foldIndex}`
			);
	}
	const partitionKey =
		plan?.partitionKey ??
		computePartitionKey(
			{
				sampleCount: data.sampleCount,
				targets: { width: data.targetCount, digest: targetDigest(targets) }
			},
			{ kind: 'k-fold', folds, assignments }
		);
	const predictions = classifier
		? new Uint32Array(data.sampleCount)
		: new Float64Array(data.sampleCount);
	const lookup = labels && new Map(labels.map((label, index) => [label, index]));
	const results: CrossValidationFoldResult[] = [],
		metrics: CrossValidationMetrics<A>[] = [];
	const client = createTrainingClient();
	for (let foldIndex = 0; foldIndex < folds; foldIndex++) {
		checkAbort(signal);
		const foldStart = performance.now();
		stream.push({ type: 'fold-start', foldIndex, foldCount: folds });
		const trainIndices = indicesForFold(assignments, foldIndex, false),
			validationIndices = indicesForFold(assignments, foldIndex, true);
		const trainData = indexedTrainingData(
			features,
			targets,
			data.sampleCount,
			data.featureCount,
			1,
			trainIndices
		);
		const trainRequest = buildTrainingRequest(
			request.algorithm,
			trainData,
			fixedOptions,
			labels,
			preprocessing
		);
		const run = client.train(trainRequest, { signal });
		const forwarding = (async () => {
			for await (const event of run.events)
				stream.push({ type: 'fold-progress', foldIndex, event });
		})();
		let model: FittedModelFor<A> | undefined;
		let foldPreprocessor: FittedTabularPreprocessor | undefined;
		try {
			const fitted = await run.result;
			model = fitted.model as FittedModelFor<A>;
			foldPreprocessor = (fitted as { readonly preprocessor?: FittedTabularPreprocessor })
				.preprocessor;
			await forwarding;
		} catch (error) {
			await forwarding.catch(() => undefined);
			if (model) disposeHydratedResult(model);
			throw error;
		}
		let score: number;
		let foldDurationMs = 0;
		try {
			checkAbort(signal);
			const values = evaluationOptions
				? allocateEvaluationFloat(validationIndices.length * data.featureCount)
				: new Float64Array(validationIndices.length * data.featureCount);
			for (let row = 0; row < validationIndices.length; row++)
				values.set(
					features.subarray(
						validationIndices[row]! * data.featureCount,
						(validationIndices[row]! + 1) * data.featureCount
					),
					row * data.featureCount
				);
			let scored = values;
			let scoredWidth = data.featureCount;
			if (preprocessing && foldPreprocessor) {
				// Apply this fold's frozen state in the scoring realm; an overflow fails before predict.
				scoredWidth = foldPreprocessor.featureNamesOut.length;
				scored = evaluationOptions
					? allocateEvaluationFloat(validationIndices.length * scoredWidth)
					: new Float64Array(validationIndices.length * scoredWidth);
				foldPreprocessor.transformCoded(
					values,
					validationIndices.length,
					preprocessing.columns,
					scored,
					`outer fold ${foldIndex}`,
					evaluationOptions ? evaluationAllocation : undefined
				);
			}
			const hookValidation =
				hook && preprocessing && foldPreprocessor ? scored.slice() : undefined;
			let source: NDArrayCore | undefined;
			let matrix: NDArrayCore | undefined;
			try {
				if (
					!classifier ||
					!evaluationOptions ||
					(request.includeMetrics &&
						!(evaluationOptions.outputs || evaluationOptions.reports))
				) {
					const allocate = evaluationOptions
						? evaluationAllocation
						: <T>(fn: () => T) => fn();
					source = allocate(() => array(scored) as NDArrayCore);
					matrix = allocate(
						() =>
							reshape(source!, [validationIndices.length, scoredWidth]) as NDArrayCore
					);
				}
				if (classifier) {
					const fitted = model as Classifier;
					const actual = evaluationOptions
						? evaluationAllocation(
								() =>
									Array.from({
										length: validationIndices.length
									}) as ClassificationLabel[]
							)
						: Array.from(validationIndices, (row) => labels![targets[row]!]!);
					if (evaluationOptions)
						for (let i = 0; i < validationIndices.length; i++)
							actual[i] = labels![targets[validationIndices[i]!]!]!;
					let predicted: ClassificationLabel[];
					if (evaluationOptions) {
						predicted = evaluationAllocation(
							() =>
								Array.from({
									length: validationIndices.length
								}) as ClassificationLabel[]
						);
						for (let start = 0; start < validationIndices.length; start += 4096) {
							checkAbort(signal);
							const count = Math.min(4096, validationIndices.length - start);
							const chunk = evaluationAllocation(
								() =>
									array(
										scored.subarray(
											start * scoredWidth,
											(start + count) * scoredWidth
										)
									) as NDArrayCore
							);
							let input: NDArrayCore | undefined;
							try {
								input = evaluationAllocation(
									() => reshape(chunk, [count, scoredWidth]) as NDArrayCore
								);
								const batch = fitted.predict(input);
								if (batch.length !== count) invalid('Invalid prediction count.');
								for (let index = 0; index < count; index++) {
									const label = batch[index]!;
									if (!lookup!.has(label))
										invalid('Predicted label absent from classLabels.');
									predicted[start + index] = label;
								}
							} finally {
								if (input !== chunk) input?.dispose();
								chunk.dispose();
							}
							checkAbort(signal);
							if (start + count < validationIndices.length)
								await new Promise<void>((resolve) => setTimeout(resolve, 0));
						}
					} else predicted = fitted.predict(matrix!);
					if (predicted.length !== validationIndices.length)
						invalid('Invalid prediction count.');
					for (let i = 0; i < validationIndices.length; i++) {
						const index = lookup!.get(predicted[i]!);
						if (index === undefined)
							invalid('Predicted label absent from classLabels.');
						predictions[validationIndices[i]!] = index;
					}
					score =
						request.scoring === 'f1'
							? f1Score(actual, predicted, {
									average: 'binary',
									positiveLabel: labels![1]
								})
							: accuracyScore(actual, predicted);
					const needRows = !!(evaluationOptions?.outputs || evaluationOptions?.reports);
					const sharedProbability =
						!!request.includeMetrics &&
						['log-loss', 'brier-score', 'roc-auc', 'average-precision'].includes(
							request.scoring
						);
					const evaluationState =
						needRows || sharedProbability
							? await extractEvaluationRows(
									model as FittedModelFor<NestedCVClassifier>,
									scored,
									validationIndices.length,
									scoredWidth,
									evaluationPositive,
									signal,
									true,
									labels!.length === 2
								)
							: undefined;
					if (request.scoring !== 'accuracy' && request.scoring !== 'f1')
						score = scoreCrossValidationFold({
							model: model as FittedModelFor<NestedCVClassifier>,
							features: {
								values: scored,
								rows: validationIndices.length,
								columns: scoredWidth
							},
							targets: Float64Array.from(validationIndices, (row) => targets[row]!),
							labels,
							scoring: request.scoring,
							foldIndex,
							extraction: evaluationState,
							predicted
						});
					if (request.includeMetrics) {
						const probabilities = evaluationState
							? undefined
							: fitted.predictProba?.(matrix!);
						if (!probabilities && !evaluationState?.probabilities)
							invalid('Metrics require predictProba.');
						try {
							const values =
								evaluationState?.probabilities ??
								Float64Array.from({ length: probabilities!.size }, (_, i) =>
									Number(probabilities!.iget(i))
								);
							const report = evaluateClassification({
								task: 'single-label',
								classes: fitted.classes_,
								yTrue: actual,
								yPred: predicted,
								probabilities: values,
								probabilitySource: 'native'
							});
							if (!report.logLoss.available)
								invalid(`Metrics log loss unavailable: ${report.logLoss.reason}.`);
							const diagnostics = classificationDiagnostics(
								actual,
								predicted,
								labels!
							);
							metrics.push({
								accuracy: diagnostics.accuracy,
								precision: diagnostics.precision,
								recall: diagnostics.recall,
								f1: diagnostics.f1,
								logLoss: report.logLoss.value
							} as CrossValidationMetrics<A>);
						} finally {
							probabilities?.dispose();
						}
					}
					if (evaluationState && needRows)
						evaluationBlocks.push(
							makeEvaluationBlock({
								sourceRowIndex: validationIndices,
								partitionIndex: foldIndex,
								truth: actual,
								predictions: predicted,
								fittedLabels: evaluationState.classes,
								classLabels: labels!,
								positiveLabel: evaluationPositive,
								probabilities: evaluationState.probabilities,
								probabilitySource: evaluationState.probabilitySource,
								decisionScores: evaluationState.decisionScores,
								decisionPositiveLabel: evaluationState.positiveLabel,
								signal
							})
						);
					for (const baseline of evaluationBaselines) {
						checkAbort(signal);
						baseline.blocks.push(
							baselineEvaluationBlock(
								baseline.strategy,
								foldIndex,
								evaluationAllocation(() =>
									Uint32Array.from(trainIndices, (row, i) => {
										if (i % 4096 === 0) checkAbort(signal);
										return targets[row]!;
									})
								),
								evaluationAllocation(() =>
									Uint32Array.from(validationIndices, (row, i) => {
										if (i % 4096 === 0) checkAbort(signal);
										return targets[row]!;
									})
								),
								validationIndices,
								labels!,
								evaluationPositive,
								request.randomState,
								signal
							)
						);
					}
					if (evaluationOptions?.trainingReports) {
						let trainValues = allocateEvaluationFloat(
							trainIndices.length * data.featureCount
						);
						for (let row = 0; row < trainIndices.length; row++)
							trainValues.set(
								features.subarray(
									trainIndices[row]! * data.featureCount,
									(trainIndices[row]! + 1) * data.featureCount
								),
								row * data.featureCount
							);
						let trainWidth = data.featureCount;
						if (preprocessing && foldPreprocessor) {
							trainWidth = foldPreprocessor.featureNamesOut.length;
							const encoded = allocateEvaluationFloat(
								trainIndices.length * trainWidth
							);
							foldPreprocessor.transformCoded(
								trainValues,
								trainIndices.length,
								preprocessing.columns,
								encoded,
								'outer fold ' + foldIndex + ' training',
								evaluationAllocation
							);
							trainValues = encoded;
						}
						const trainState = await extractEvaluationRows(
							model as FittedModelFor<NestedCVClassifier>,
							trainValues,
							trainIndices.length,
							trainWidth,
							evaluationPositive,
							signal,
							false,
							labels!.length === 2
						);
						const trainBlock = makeEvaluationBlock({
							sourceRowIndex: trainIndices,
							partitionIndex: foldIndex,
							truth: evaluationAllocation(() =>
								Array.from(trainIndices, (row) => labels![targets[row]!]!)
							),
							predictions: trainState.predictions as ClassificationLabel[],
							fittedLabels: trainState.classes,
							classLabels: labels!,
							positiveLabel: evaluationPositive,
							probabilities: trainState.probabilities,
							probabilitySource: trainState.probabilitySource,
							decisionScores: trainState.decisionScores,
							decisionPositiveLabel: trainState.positiveLabel,
							signal
						});
						evaluationTrainingReports.push(
							classificationPartitionReport(trainBlock, labels!, evaluationPositive)
						);
					}
				} else {
					const prediction = (model as Regressor).predict(matrix!);
					try {
						if (prediction.size !== validationIndices.length)
							invalid('Invalid prediction count.');
						const actual = Float64Array.from(validationIndices, (row) => targets[row]!);
						for (let i = 0; i < validationIndices.length; i++) {
							const value = Number(prediction.iget(i));
							if (!Number.isFinite(value))
								throw new TrainingError(
									'numerical-failure',
									'Predictions must be finite.'
								);
							predictions[validationIndices[i]!] = value;
						}
						const values = Float64Array.from({ length: prediction.size }, (_, i) =>
							Number(prediction.iget(i))
						);
						const summary = evaluateRegression({
							yTrue: actual,
							yPred: values,
							sampleCount: actual.length,
							outputCount: 1
						});
						score = request.scoring === 'r2' ? summary.r2 : summary.meanSquaredError;
						if (request.scoring !== 'r2' && request.scoring !== 'mean-squared-error')
							score = scoreCrossValidationFold({
								model: model as FittedModelFor<NestedCVRegressor>,
								features: {
									values: scored,
									rows: validationIndices.length,
									columns: scoredWidth
								},
								targets: actual,
								scoring: request.scoring,
								foldIndex
							});
						if (request.includeMetrics) {
							if (!summary.rootMeanSquaredLogarithmicError.available)
								invalid(
									`Metrics RMSLE unavailable: ${summary.rootMeanSquaredLogarithmicError.reason}.`
								);
							metrics.push({
								r2: summary.r2,
								meanAbsoluteError: summary.meanAbsoluteError,
								meanSquaredError: summary.meanSquaredError,
								rootMeanSquaredError: summary.rootMeanSquaredError,
								rootMeanSquaredLogarithmicError:
									summary.rootMeanSquaredLogarithmicError.value
							} as CrossValidationMetrics<A>);
						}
					} finally {
						prediction.dispose();
					}
				}
			} finally {
				if (matrix !== source) matrix?.dispose();
				source?.dispose();
			}
			// Scoring is complete: the fold's duration excludes the hook and the disposal below.
			foldDurationMs = performance.now() - foldStart;
			if (hook) {
				let hookPreprocessing: FittedModelPreprocessingContext | undefined;
				if (preprocessing && foldPreprocessor)
					hookPreprocessing = buildHookPreprocessing(
						foldPreprocessor,
						preprocessing.columns,
						gatherCodes(features, data.featureCount, trainIndices),
						trainIndices.length,
						hookValidation,
						`outer fold ${foldIndex}`
					);
				await invokeFittedModelHook(
					hook,
					model,
					{
						kind: 'fold',
						foldIndex,
						trainingIndices: trainIndices.slice(),
						validationIndices: validationIndices.slice(),
						...(hookPreprocessing ? { preprocessing: hookPreprocessing } : {})
					},
					signal
				);
			}
		} finally {
			disposeHydratedResult(model);
		}
		if (!Number.isFinite(score))
			throw new TrainingError('numerical-failure', 'Fold score must be finite.');
		results.push({
			foldIndex,
			score,
			durationMs: foldDurationMs,
			validationSampleCount: validationIndices.length,
			validationIndices,
			...(foldPreprocessor
				? {
						featureNamesOut: foldPreprocessor.featureNamesOut,
						outputColumns: foldPreprocessor.outputColumns
					}
				: {})
		});
		stream.push({
			type: 'fold-complete',
			foldIndex,
			score,
			meanScore: results.reduce((sum, fold) => sum + fold.score, 0) / results.length
		});
	}
	checkAbort(signal);
	const meanScore = results.reduce((sum, fold) => sum + fold.score, 0) / results.length;
	const diagnostics =
		predictions instanceof Uint32Array
			? classificationDiagnosticsFromIndices(Uint32Array.from(targets), predictions, labels!)
			: regressionDiagnostics(targets, predictions);
	const evaluationResult =
		evaluationOptions && labels
			? buildClassifierEvaluationResult(
					evaluationOptions,
					labels,
					evaluationBlocks,
					evaluationTrainingReports,
					evaluationBaselines,
					signal
				)
			: undefined;
	let refit: CrossValidationRefit<A> | undefined;
	if (request.refit === true) {
		checkAbort(signal);
		stream.push({ type: 'refit-start', sampleCount: data.sampleCount });
		const refitStart = performance.now();
		const allRows = Uint32Array.from({ length: data.sampleCount }, (_, i) => i);
		const refitData = indexedTrainingData(
			features,
			targets,
			data.sampleCount,
			data.featureCount,
			1,
			allRows
		);
		const refitRun = client.train(
			buildTrainingRequest(request.algorithm, refitData, fixedOptions, labels, preprocessing),
			{ signal }
		);
		const forwarding = (async () => {
			for await (const event of refitRun.events)
				stream.push({ type: 'refit-progress', event });
		})();
		const refitResult = await refitRun.result.catch(async (error: unknown) => {
			await forwarding.catch(() => undefined);
			throw error;
		});
		const model = refitResult.model as FittedModelFor<A>;
		try {
			await forwarding;
			checkAbort(signal);
			const durationMs = performance.now() - refitStart;
			const refitPreprocessor = (
				refitResult as { readonly preprocessor?: FittedTabularPreprocessor }
			).preprocessor;
			if (hook)
				await invokeFittedModelHook(
					hook,
					model,
					{
						kind: 'refit',
						trainingIndices: allRows.slice(),
						...(preprocessing && refitPreprocessor
							? {
									preprocessing: buildHookPreprocessing(
										refitPreprocessor,
										preprocessing.columns,
										features,
										data.sampleCount,
										undefined,
										'refit'
									)
								}
							: {})
					},
					signal
				);
			refit = {
				model,
				durationMs,
				sampleCount: data.sampleCount,
				...(refitPreprocessor
					? {
							preprocessor: refitPreprocessor,
							featureNamesOut: refitPreprocessor.featureNamesOut,
							outputColumns: refitPreprocessor.outputColumns
						}
					: {})
			};
			stream.push({ type: 'refit-complete', durationMs });
		} catch (error) {
			disposeHydratedResult(model);
			throw error;
		}
	}
	return {
		result: {
			algorithm: request.algorithm,
			scoring: request.scoring,
			options: fixedOptions,
			partitionKey,
			folds: results,
			meanScore,
			standardDeviation: Math.sqrt(
				results.reduce((sum, fold) => sum + (fold.score - meanScore) ** 2, 0) /
					results.length
			),
			diagnostics: diagnostics as CrossValidationDiagnostics<A>,
			...(refit ? { refit } : {}),
			...(evaluationResult
				? { evaluation: evaluationResult as CrossValidationResult<A>['evaluation'] }
				: {}),
			...(metrics.length ? { metrics: averageFixedMetrics(metrics) } : {})
		},
		trainingMetrics: { durationMs: performance.now() - started }
	};
}
