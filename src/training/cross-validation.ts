import { isClassifier } from './supervised-algorithms';
/** @internal */
export { isClassifier } from './supervised-algorithms';
/** @internal */
export {
	createFoldAssignments,
	createMultiLabelFoldAssignments,
	deriveSeed,
	indicesForFold
} from './fold-assignments';
import type { TabularOutputColumn } from './tabular-preprocessing';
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
	type PartitionedClassifierEvaluationOptions,
	type ClassifierEvaluationResult
} from './classifier-evaluation';
import { array, reshape, take, type NDArrayCore } from 'numpy-ts/core';
import { SCORER_DEFINITIONS, selectSingleLabelScore } from '../metrics/scorers';
import {
	evaluateClassification,
	evaluateClassificationInternal
} from '../metrics/classification-report';
import { evaluateRegressionInternal } from '../metrics/regression-report';
import type { ClassificationMetrics, RegressionMetrics, ProbabilitySource } from '../metrics/types';
import {
	adjustedR2FeatureCount,
	alignProbabilityColumns,
	createClassificationExtraction,
	createRegressionExtraction,
	extractClassificationStep,
	extractRegressionStep
} from './model-evaluation';
import type { ClassificationLabel } from '../types';
import { createAbortError, TrainingError } from './errors';
import { isCoalescibleTrainingEvent } from './event-stream';
import {
	assertFittedModelHook,
	buildHookPreprocessing,
	invokeFittedModelHook,
	type FittedModelHook
} from './fitted-model-hook';
import {
	assertObservedPriors,
	assertOriginalClassOptions,
	priorCandidates
} from './class-label-options';
import {
	assertNoEmbeddedPreprocessing,
	assertTabularOptions,
	type FittedTabularPreprocessor,
	type TabularColumn,
	type TabularPreprocessingOptions
} from './tabular-preprocessing';
import { indicesForFold, validateMultiLabelAssignments } from './fold-assignments';
import {
	firstClassBelow,
	firstOuterTrainingShortfall,
	foldCountIssue
} from './partition-feasibility';
import {
	assertPartitionRows,
	assertPartitionTargets,
	computeRefitKey,
	createNestedPartitionKeyHasher,
	gatherPartitionTargets,
	nestedInnerStep,
	nestedOuterStep,
	nestedRefitStep,
	partitionPlanForRequest,
	targetDigest,
	type NestedPartitionPlan,
	type PartitionTask
} from './partition-plan';
import { createTuner, type TunerSearchRequest, type TuningStrategy } from './TuningClient';
import { resolveTuningMultiLabel } from './Tuner';
import type {
	TrainingData,
	TrainingEvent,
	TrainingOptionsFor,
	TuningScoring,
	TuningSearchSpace,
	TuningResult,
	TuningTrialSummary,
	TrainingMetrics
} from './types';

import type {
	NestedCVAlgorithm,
	NestedCVClassifier,
	NestedCVRegressor
} from './supervised-algorithms';
export type {
	NestedCVAlgorithm,
	NestedCVClassifier,
	NestedCVRegressor
} from './supervised-algorithms';

/** Regression scorers in the tuning catalogue. */
export type RegressionScoring = Extract<
	TuningScoring,
	| 'r2'
	| 'explained-variance'
	| 'mean-squared-error'
	| 'root-mean-squared-error'
	| 'mean-absolute-error'
	| 'median-absolute-error'
	| 'mean-absolute-percentage-error'
	| 'max-error'
	| 'mean-squared-log-error'
	| 'root-mean-squared-log-error'
>;
/**
 * Classification scorers in the tuning catalogue for single-label and multi-label targets.
 * For single-label targets, `'balanced-accuracy'` is an alias of `'recall-macro'`.
 * Multi-label targets support `'recall-macro'` for per-label macro recall.
 */
export type ClassificationScoring = Exclude<
	TuningScoring,
	RegressionScoring | 'validation-inertia' | 'reconstruction-error'
>;
/** Classifiers use exactly the tuning catalogue's ClassificationScoring and regressors use RegressionScoring. */
export type NestedCVScoring<A extends NestedCVAlgorithm> = A extends NestedCVClassifier
	? ClassificationScoring
	: A extends 'pca-pipeline'
		? ClassificationScoring | RegressionScoring
		: RegressionScoring;

/** Metric summary selected from the classifier or regressor family. */
export type NestedCrossValidationMetrics<A extends NestedCVAlgorithm> = A extends NestedCVClassifier
	? ClassificationMetrics
	: A extends 'pca-pipeline'
		? ClassificationMetrics | RegressionMetrics
		: RegressionMetrics;

/** Input data and tuning configuration for one nested cross-validation run.
 * @typeParam A - Supervised estimator family selected for each outer fold.
 */
interface NestedCrossValidationRequestBase<A extends NestedCVAlgorithm> {
	/** Estimator family fitted and tuned independently within every outer fold. */
	readonly algorithm: A;
	/** Required when `algorithm` is `pca-pipeline`. */
	readonly pipelineEstimator?: import('./types').PCAPipelineEstimatorRequest;
	/** Unified dataset provider for cross-validation data. */
	readonly data?: import('./types').DatasetProvider;
	/** Contiguous row-major source features. @deprecated Use `data` DatasetProvider instead. */
	readonly features?: Float64Array;
	/** Contiguous row-major targets. @deprecated Use `data` DatasetProvider instead. */
	readonly targets?: Float64Array;
	/** Number of rows represented by the source arrays. @deprecated Use `data` DatasetProvider instead. */
	readonly sampleCount?: number;
	/** Number of feature values per row. @deprecated Use `data` DatasetProvider instead. */
	readonly featureCount?: number;
	/** Number of target values per row. @deprecated Use `data` DatasetProvider instead. */
	readonly targetCount?: number;
	/** Candidate parameter domains passed to the worker-backed tuner. */
	readonly searchSpace: TuningSearchSpace<A>;
	/** Fixed estimator options applied to every candidate. */
	readonly baseOptions?: Partial<TrainingOptionsFor<A>>;
	/** One metric used for inner candidate selection and outer reporting. */
	readonly scoring: NestedCVScoring<A>;
	/** Select one binary decision cutoff from each inner search's pooled out-of-fold probabilities. */
	readonly thresholdTuning?: import('./types').ThresholdTuningOptions;
	/** Random Search or resumable Hyperband configuration. */
	readonly strategy: TuningStrategy;
	/** Mapping for zero-based encoded classification target values. */
	readonly classLabels?: readonly ClassificationLabel[];
	/** Maximum compute-worker slots assigned to each inner search. */
	readonly maxWorkers?: number;
	/** Peak worker memory budget in bytes. */
	readonly memoryBudgetBytes?: number;
	/** Include the full built-in metric summary from synchronous outer-fold predictions. */
	readonly includeMetrics?: boolean;
	readonly evaluation?: A extends NestedCVClassifier | 'pca-pipeline'
		? PartitionedClassifierEvaluationOptions
		: never;
	/** Include ranking and other complete-tier report fields. */
	readonly completeMetrics?: boolean;
	/**
	 * Opt-in tabular preprocessing. The sources then carry raw codes. Every inner fit and every
	 * outer winner learns its transformer from its own training rows, and the outer holdout is
	 * scored with the winner's transformer. PCA pipelines take this field here, never on their
	 * embedded estimator.
	 */
	readonly preprocessing?: TabularPreprocessingOptions;
	/**
	 * Keep each outer fold's inner search history on its fold result (`trials`, `bestTrialId`).
	 * Memory grows with `outerFolds x trials x innerFolds` doubles plus parameter objects.
	 * Defaults to `false`.
	 */
	readonly includeTrials?: boolean;
	/**
	 * After the outer folds, run the same inner search over all rows and return the winner fitted
	 * on all of them as `result.refit`. Seeded runs derive the refit seed using partition argument
	 * `outerFolds + 1`. Runs with a supplied plan use its `refitAssignments`. The caller owns the
	 * returned model. Defaults to `false`.
	 */
	readonly refit?: boolean;
}

type SeededNestedFolds = {
	/** Outer evaluation folds; must be at least two. */
	readonly outerFolds: number;
	/** Inner model-selection folds; must be at least two. */
	readonly innerFolds: number;
	/** Seed for repeatable outer and inner fold assignment; defaults to zero. */
	readonly randomState?: number;
	readonly partitions?: never;
};

/** Options for nested validation using seeded folds or a supplied plan. */
export type NestedCrossValidationRequest<A extends NestedCVAlgorithm> =
	NestedCrossValidationRequestBase<A> &
		(
			| SeededNestedFolds
			| {
					readonly outerFolds?: number;
					readonly innerFolds?: number;
					readonly randomState?: never;
					readonly partitions: NestedPartitionPlan;
			  }
		);

type EffectiveNestedCrossValidationRequest<A extends NestedCVAlgorithm> =
	NestedCrossValidationRequestBase<A> & Omit<SeededNestedFolds, 'partitions'>;

type ReadyNestedCrossValidationRequest<A extends NestedCVAlgorithm> = Omit<
	EffectiveNestedCrossValidationRequest<A>,
	'features' | 'targets' | 'sampleCount' | 'featureCount' | 'targetCount'
> & {
	readonly features: Float64Array;
	readonly targets: Float64Array;
	readonly sampleCount: number;
	readonly featureCount: number;
	readonly targetCount: number;
};

/** One outer fold's tuning choice and untouched validation score. */
export interface NestedCVFoldResult<A extends NestedCVAlgorithm> {
	/** Zero-based outer fold number. */
	readonly foldIndex: number;
	/** Mean inner-fold score of the selected candidate. */
	readonly innerScore: number;
	/** Score on this fold's outer validation rows. */
	readonly score: number;
	/** Optional report for this fold's fitted model. */
	readonly metrics?: NestedCrossValidationMetrics<A>;
	/** Effective options used to refit the selected candidate. */
	readonly bestParams: Readonly<TrainingOptionsFor<A>>;
	/** Cutoff chosen inside this outer fold, when threshold tuning was requested. */
	readonly bestDecisionThreshold?: number;
	/** Positive class represented by the selected cutoff. */
	readonly decisionThresholdPositiveLabel?: ClassificationLabel;
	/** Page-side wall-clock milliseconds for this outer fold, measured with `performance.now()`. It starts when the outer fold begins, before its start event, and ends when its winner has been scored on the outer validation rows and any requested reports and baselines have been collected. It includes selecting this fold's training and validation rows, creating its inner-fold assignments when they were not precomputed, the inner search with each of its worker requests' lock and queue waits, worker-pool startup, worker data loading, fitting, result transfer and hydration, and outer scoring. It excludes outer-fold assignment, precomputed multi-label inner-fold assignments, the `onModel` hook and disposal of the winner. */
	readonly durationMs: number;
	/** Source rows held out by this outer fold, ascending, in a freshly owned array. */
	readonly validationIndices: Uint32Array;
	/** Encoded feature names of this fold's winning fit; present when `preprocessing` was requested. */
	readonly featureNamesOut?: readonly string[];
	/** Source-column mapping aligned with featureNamesOut. */
	readonly outputColumns?: readonly TabularOutputColumn[];
	/**
	 * Inner search history of this fold, including pruned and failed trials; present only with
	 * `includeTrials`. Summaries carry `foldScores` but no `metrics`.
	 */
	readonly trials?: readonly TuningTrialSummary[];
	/** `trialId` of this fold's winning inner trial; present only with `includeTrials`. */
	readonly bestTrialId?: number;
}

/** Model refit by the same inner search on every row; the caller owns `model`. */
export interface NestedCVRefitResult<A extends NestedCVAlgorithm> {
	/** Winner of the refit search, fitted on all rows. Dispose native (SVC/SVR) models yourself. */
	readonly model: TuningResult<A>['bestModel'];
	/** Effective options of the refit winner, including any terminal Hyperband resource. */
	readonly bestParams: TuningResult<A>['bestParams'];
	/** Mean inner-fold score (`bestScore`) of the refit search. */
	readonly innerScore: number;
	/** Cutoff chosen by the refit search, when threshold tuning was requested. */
	readonly bestDecisionThreshold?: number;
	/** Positive class represented by the selected cutoff. */
	readonly decisionThresholdPositiveLabel?: ClassificationLabel;
	/** Page-side wall-clock milliseconds for the refit, measured with `performance.now()`. It starts when the refit begins, before its `refit-start` event, and ends after the refit search's winning model has been hydrated and its forwarded worker event stream has drained. It includes the refit search and its final fit with every worker request's lock and queue waits, worker-pool startup, data loading, fitting, result transfer and hydration. It excludes the outer folds, precomputed refit inner-fold assignments and the `onModel` hook. */
	readonly durationMs: number;
	/** Number of rows the refit used (all rows). */
	readonly sampleCount: number;
	/** Frozen transformer of the refit; present when `preprocessing` was requested. */
	readonly preprocessor?: FittedTabularPreprocessor;
	/** Encoded feature names of the refit; present with `preprocessor`. */
	readonly featureNamesOut?: readonly string[];
	/** Source-column mapping aligned with featureNamesOut. */
	readonly outputColumns?: readonly TabularOutputColumn[];
	/** Refit search history; present only with `includeTrials`. */
	readonly trials?: readonly TuningTrialSummary[];
	/** `trialId` of the refit winner; present only with `includeTrials`. */
	readonly bestTrialId?: number;
}

/** Aggregate nested cross-validation outcome without retaining fitted models. */
export interface NestedCrossValidationResult<A extends NestedCVAlgorithm> {
	/** Estimator family evaluated. */
	readonly algorithm: A;
	/** Metric used for tuning and outer scoring. */
	readonly scoring: NestedCVScoring<A>;
	/** Identifier of the outer and inner assignments that determine the reported scores. */
	readonly partitionKey: string;
	/** Identifier of the full-data search assignment, present when refit runs. */
	readonly refitKey?: string;
	/** Per-outer-fold score and selected parameters. */
	readonly folds: readonly NestedCVFoldResult<A>[];
	/** Arithmetic mean of outer-fold scores. */
	readonly meanScore: number;
	/** Population standard deviation of outer-fold scores. */
	readonly standardDeviation: number;
	/** Optional report pooled from source-ordered outer-fold predictions. */
	readonly metrics?: NestedCrossValidationMetrics<A>;
	readonly evaluation?: A extends NestedCVClassifier | 'pca-pipeline'
		? ClassifierEvaluationResult
		: never;
	/** Inner search repeated on all rows; present only when `refit` is true. */
	readonly refit?: NestedCVRefitResult<A>;
}

/** Outer-loop progress and forwarded inner-search events. */
export type NestedCVEvent =
	| {
			readonly type: 'outer-fold-start';
			readonly foldIndex: number;
			readonly foldCount: number;
	  }
	| {
			readonly type: 'inner-progress';
			readonly foldIndex: number;
			readonly event: TrainingEvent;
	  }
	| {
			readonly type: 'outer-fold-complete';
			readonly foldIndex: number;
			readonly score: number;
			readonly meanScore: number;
	  }
	| { readonly type: 'refit-start' }
	| { readonly type: 'refit-progress'; readonly event: TrainingEvent }
	| {
			readonly type: 'refit-complete';
			/** The same value as `NestedCVRefitResult.durationMs`. */
			readonly durationMs: number;
	  }
	| { readonly type: 'completed' }
	| { readonly type: 'cancelled' }
	| {
			readonly type: 'failed';
			readonly error: { readonly code: string; readonly message: string };
	  };

/** Asynchronous observable run returned by {@link nestedCrossValidate}. */
export interface NestedCrossValidationRun<A extends NestedCVAlgorithm> {
	/** Outer-fold and inner-search progress events. */
	readonly events: AsyncIterable<NestedCVEvent>;
	/** Resolves to per-fold scores and their aggregate statistics. */
	readonly result: Promise<NestedCrossValidationResult<A>>;
	/** Resolves to overall training performance metrics. */
	readonly trainingMetrics: Promise<TrainingMetrics>;
}

/**
 * Estimate generalization performance while tuning exclusively inside each outer training fold.
 * Seeded runs stratify classifier folds and shuffle regression folds. Runs with a supplied
 * nested partition plan use its outer and inner assignments.
 * Each selected candidate is refit on all outer-training rows before its synchronous prediction.
 * Each inner search and refit requests the origin lock separately, allowing other runs between them.
 *
 * @typeParam A - Supervised estimator family to tune and evaluate.
 * @param request - Data, fold counts or a nested partition plan, search space, strategy, and scorer.
 * @param options - Optional cancellation signal shared with every worker-backed run.
 * @returns An event stream and a promise for fold results and aggregate metrics.
 * @throws This function does not throw synchronously; invalid inputs and run failures reject `result`.
 * @example
 * ```ts
 * const run = nestedCrossValidate({
 *   algorithm: 'linear-regression', features, targets, sampleCount: 100,
 *   featureCount: 4, targetCount: 1, outerFolds: 5, innerFolds: 3,
 *   searchSpace: { alpha: { kind: 'uniform', min: 0, max: 0.1 } },
 *   scoring: 'r2', strategy: { kind: 'random-search', nTrials: 8 }
 * });
 * const result = await run.result;
 * ```
 */
export function nestedCrossValidate<A extends NestedCVAlgorithm>(
	request: NestedCrossValidationRequest<A>,
	options: {
		readonly signal?: AbortSignal;
		/**
		 * Awaited page-side hook called with each outer fold's winner and the refit model before
		 * disposal or return. Never called for models inside the inner searches.
		 */
		readonly onModel?: FittedModelHook<TuningResult<A>['bestModel']>;
	} = {}
): NestedCrossValidationRun<A> {
	const stream = new NestedCVEventStream();
	const outcome = runNestedCrossValidation(request, options.signal, stream, options.onModel)
		.then((value) => {
			throwIfAborted(options.signal);
			stream.push({ type: 'completed' });
			return value;
		})
		.catch((error: unknown) => {
			if (isAbort(error, options.signal)) stream.push({ type: 'cancelled' });
			else stream.push({ type: 'failed', error: toFailure(error) });
			throw error;
		})
		.finally(() => stream.close());
	const result = outcome.then((o) => o.result);
	const trainingMetrics = outcome.then((o) => o.trainingMetrics);
	trainingMetrics.catch(() => undefined);
	return { events: stream, result, trainingMetrics };
}

/** Run each outer fold sequentially and release its model before advancing.
 * @param input - Validated-by-this-function nested CV options.
 * @param signal - Optional caller cancellation signal.
 * @param stream - Observable event queue owned by the public run.
 * @returns Aggregate nested CV results.
 * @throws {TrainingError} If the data, fold constraints, worker run, or score is invalid.
 * @example
 * ```ts
 * const result = await runNestedCrossValidation(request, signal, stream);
 * ```
 * @internal
 */
async function runNestedCrossValidation<A extends NestedCVAlgorithm>(
	input: NestedCrossValidationRequest<A>,
	signal: AbortSignal | undefined,
	stream: NestedCVEventStream,
	hook?: FittedModelHook<TuningResult<A>['bestModel']>
): Promise<{
	result: NestedCrossValidationResult<A>;
	trainingMetrics: TrainingMetrics;
}> {
	const startedAt = performance.now();
	assertFittedModelHook(hook);
	throwIfAborted(signal);
	assertOriginalClassOptions({
		algorithm: 'hyperparameter-tuning',
		targetAlgorithm: input.algorithm,
		baseOptions: input.baseOptions,
		searchSpace: input.searchSpace,
		pipelineEstimator: input.pipelineEstimator,
		classLabels: input.classLabels
	});
	const preprocessing = input.preprocessing;
	if (preprocessing !== undefined) {
		assertNoEmbeddedPreprocessing(input.pipelineEstimator);
		assertTabularOptions(
			preprocessing,
			input.data ? input.data.featureCount : (input.featureCount ?? -1)
		);
	} else assertNoEmbeddedPreprocessing(input.pipelineEstimator);
	const plan = partitionPlanForRequest(input.partitions, 'nested', input.randomState);
	if (plan) {
		if (input.outerFolds !== undefined && input.outerFolds !== plan.outerFolds)
			throw new TrainingError(
				'invalid-request',
				'outerFolds does not match the partition plan.'
			);
		if (input.innerFolds !== undefined && input.innerFolds !== plan.innerFolds)
			throw new TrainingError(
				'invalid-request',
				'innerFolds does not match the partition plan.'
			);
		if (input.refit === true && !plan.refitAssignments)
			throw new TrainingError(
				'invalid-request',
				'The partition plan has no refitAssignments, which refit requires.'
			);
	}
	const request: EffectiveNestedCrossValidationRequest<A> = plan
		? { ...input, outerFolds: plan.outerFolds, innerFolds: plan.innerFolds }
		: (input as NestedCrossValidationRequestBase<A> & SeededNestedFolds);
	let req: ReadyNestedCrossValidationRequest<A>;
	if (request.data) {
		const { sampleCount, featureCount, targetCount } = request.data;
		const features = new Float64Array(sampleCount * featureCount);
		const targets = new Float64Array(sampleCount * targetCount);
		if (preprocessing) {
			// An unwritten cell must not pass for a missing value (NaN) or a real zero.
			features.fill(Number.POSITIVE_INFINITY);
			targets.fill(Number.NaN);
		}
		await request.data.load(features, targetCount > 0 ? targets : undefined, signal);
		req = { ...request, sampleCount, featureCount, targetCount, features, targets };
	} else {
		if (
			request.sampleCount === undefined ||
			request.featureCount === undefined ||
			request.targetCount === undefined ||
			request.features === undefined ||
			request.targets === undefined
		)
			throw new TrainingError(
				'invalid-request',
				'Nested CV data or complete source arrays are required.'
			);
		req = {
			...request,
			sampleCount: request.sampleCount,
			featureCount: request.featureCount,
			targetCount: request.targetCount,
			features: request.features,
			targets: request.targets
		};
	}
	validateNestedRequest(req, plan === undefined);
	throwIfAborted(signal);
	if (plan) {
		assertPartitionRows(plan, req.sampleCount);
		assertPartitionTargets(plan, req.targets, req.targetCount);
	}
	const classifier = isClassifier(req.algorithm, req.pipelineEstimator?.algorithm);
	const multiLabel = resolveTuningMultiLabel({
		targetAlgorithm: req.algorithm,
		baseOptions: req.baseOptions,
		searchSpace: req.searchSpace,
		pipelineEstimator: req.pipelineEstimator
	});
	if (plan && multiLabel) {
		validateMultiLabelAssignments(
			req.targets,
			req.targetCount,
			plan.outerAssignments,
			plan.outerFolds
		);
		for (let fold = 0; fold < plan.outerFolds; fold++) {
			const rows = indicesForFold(plan.outerAssignments, fold, false);
			validateMultiLabelAssignments(
				gatherPartitionTargets(req.targets, req.targetCount, rows),
				req.targetCount,
				plan.innerAssignments[fold]!,
				plan.innerFolds
			);
		}
		if (request.refit && plan.refitAssignments)
			validateMultiLabelAssignments(
				req.targets,
				req.targetCount,
				plan.refitAssignments,
				plan.innerFolds
			);
	}
	const classLabels = classifier
		? multiLabel
			? resolveMultiLabelLabels(req)
			: resolveClassLabels(req)
		: undefined;
	const evaluationOptions = req.evaluation as PartitionedClassifierEvaluationOptions | undefined;
	if (evaluationOptions !== undefined && (!classifier || multiLabel))
		throw new TrainingError(
			'invalid-request',
			'Evaluation requires a single-label classifier.'
		);
	const evaluationPositive =
		evaluationOptions !== undefined && classLabels
			? validateClassifierEvaluation(evaluationOptions, classLabels)
			: null;
	const evaluationBlocks: ClassificationEvaluationBlock[] = [];
	const evaluationTrainingReports: ClassificationPartitionReport[] = [];
	const evaluationBaselines = (evaluationOptions?.baselines ?? []).map((strategy) => ({
		strategy,
		blocks: [] as ClassificationEvaluationBlock[]
	}));
	const task: PartitionTask = multiLabel
		? 'multi-label'
		: classifier
			? 'classification'
			: 'regression';
	const seed = req.randomState ?? 0;
	const outerAssignments =
		plan?.outerAssignments ??
		nestedOuterStep(req.targets, req.targetCount, req.outerFolds, seed, task);
	if (!plan && !multiLabel) validateAllFoldCapacities(req, outerAssignments, classifier);
	const priorPlan =
		classifier && !multiLabel && classLabels && req.targetCount === 1
			? priorCandidates({
					targetAlgorithm: req.algorithm,
					baseOptions: req.baseOptions,
					searchSpace: req.searchSpace,
					pipelineEstimator: req.pipelineEstimator
				})
			: undefined;
	if (priorPlan)
		// Every outer complement's observed class axis is known now, so reject before any search.
		for (let fold = 0; fold < req.outerFolds; fold += 1) {
			const codes = indicesForFold(outerAssignments, fold, false).map(
				(row) => req.targets[row]!
			);
			for (const options of priorPlan.candidates)
				assertObservedPriors(
					priorPlan.algorithm,
					options,
					classLabels,
					codes,
					`training complement of outer fold ${fold}`
				);
		}
	const preparedInnerAssignments =
		plan?.innerAssignments ??
		(multiLabel
			? Array.from({ length: req.outerFolds }, (_, fold) =>
					nestedInnerStep(
						req.targets,
						req.targetCount,
						outerAssignments,
						fold,
						req.innerFolds,
						seed,
						task
					)
				)
			: undefined);
	let refitAssignments: Uint32Array | undefined;
	if (request.refit) {
		if (plan) refitAssignments = plan.refitAssignments;
		else {
			if (classifier && !multiLabel) {
				const labels = Array.from(
					{ length: req.sampleCount },
					(_, row) => req.targets[row * req.targetCount]!
				);
				validateClassFoldCapacity(labels, req.innerFolds, -1, 'the refit training data');
			}
			refitAssignments = nestedRefitStep(
				req.targets,
				req.targetCount,
				req.outerFolds,
				req.innerFolds,
				seed,
				task
			);
		}
	}
	const binding = plan ?? {
		sampleCount: req.sampleCount,
		targets: { width: req.targetCount, digest: targetDigest(req.targets) }
	};
	const partitionKeyHasher = plan
		? undefined
		: createNestedPartitionKeyHasher(binding, req.outerFolds, req.innerFolds, outerAssignments);
	const buildSearchRequest = (
		trainingData: TrainingData,
		innerAssignments: Uint32Array
	): TunerSearchRequest<A> =>
		({
			algorithm: request.algorithm,
			trainingData,
			innerFoldAssignments: innerAssignments,
			innerFoldCount: request.innerFolds,
			searchSpace: request.searchSpace,
			baseOptions: request.baseOptions,
			scoring: request.scoring as TuningScoring,
			thresholdTuning: request.thresholdTuning,
			strategy: request.strategy,
			classLabels,
			...(preprocessing ? { preprocessing } : {}),
			pipelineEstimator:
				request.algorithm === 'pca-pipeline' && request.pipelineEstimator
					? { ...request.pipelineEstimator, ...(classLabels ? { classLabels } : {}) }
					: undefined,
			maxWorkers: request.maxWorkers,
			memoryBudgetBytes: request.memoryBudgetBytes
		}) as TunerSearchRequest<A>;
	const outerResults: NestedCVFoldResult<A>[] = [];
	const pooledRows: Array<{ indices: Uint32Array; rows: OuterRows }> = [];
	const tuner = createTuner();
	for (let outerFold = 0; outerFold < req.outerFolds; outerFold += 1) {
		const foldStart = performance.now();
		throwIfAborted(signal);
		stream.push({
			type: 'outer-fold-start',
			foldIndex: outerFold,
			foldCount: req.outerFolds
		});
		const trainingIndices = indicesForFold(outerAssignments, outerFold, false);
		const validationIndices = indicesForFold(outerAssignments, outerFold, true);
		const innerLabels =
			!plan && classifier && !multiLabel
				? Array.from(trainingIndices, (row) => req.targets[row * req.targetCount]!)
				: undefined;
		if (innerLabels) validateClassFoldCapacity(innerLabels, request.innerFolds, outerFold);
		const innerAssignments =
			preparedInnerAssignments?.[outerFold] ??
			nestedInnerStep(
				req.targets,
				req.targetCount,
				outerAssignments,
				outerFold,
				req.innerFolds,
				seed,
				task
			);
		partitionKeyHasher?.appendInnerAssignments(innerAssignments);
		const trainingData = indexedTrainingData(
			req.features,
			req.targets,
			req.sampleCount,
			req.featureCount,
			req.targetCount,
			trainingIndices
		);
		const searchRequest = buildSearchRequest(trainingData, innerAssignments);
		const search = tuner.search(searchRequest, { signal });
		const forwardEvents = (async () => {
			for await (const event of search.events)
				stream.push({ type: 'inner-progress', foldIndex: outerFold, event });
		})();
		let tuned: TuningResult<A>;
		try {
			tuned = await search.result;
			await forwardEvents;
		} catch (error) {
			await forwardEvents.catch(() => undefined);
			throw error;
		}
		let evaluation: OuterFoldEvaluation<A>;
		let foldDurationMs = 0;
		try {
			throwIfAborted(signal);
			evaluation = await scoreOuterFold(
				req,
				tuned.bestModel,
				validationIndices,
				classLabels,
				outerFold,
				multiLabel,
				preprocessing && tuned.preprocessor
					? { preprocessor: tuned.preprocessor, columns: preprocessing.columns }
					: undefined,
				signal,
				evaluationPositive,
				Boolean(hook && preprocessing && tuned.preprocessor)
			);
			if (evaluation.evaluationBlock) evaluationBlocks.push(evaluation.evaluationBlock);
			for (const baseline of evaluationBaselines) {
				throwIfAborted(signal);
				baseline.blocks.push(
					baselineEvaluationBlock(
						baseline.strategy,
						outerFold,
						evaluationAllocation(() =>
							Uint32Array.from(trainingIndices, (row, i) => {
								if (i % 4096 === 0) throwIfAborted(signal);
								return req.targets[row]!;
							})
						),
						evaluationAllocation(() =>
							Uint32Array.from(validationIndices, (row, i) => {
								if (i % 4096 === 0) throwIfAborted(signal);
								return req.targets[row]!;
							})
						),
						validationIndices,
						classLabels!,
						evaluationPositive,
						req.randomState,
						signal
					)
				);
			}
			if (evaluationOptions?.trainingReports) {
				const block = await collectNestedTrainingBlock(
					req,
					tuned.bestModel,
					trainingIndices,
					classLabels!,
					outerFold,
					evaluationPositive,
					preprocessing && tuned.preprocessor
						? { preprocessor: tuned.preprocessor, columns: preprocessing.columns }
						: undefined,
					signal
				);
				evaluationTrainingReports.push(
					classificationPartitionReport(block, classLabels!, evaluationPositive)
				);
			}
			// Scoring is complete: the fold's duration excludes the hook and the disposal below.
			foldDurationMs = performance.now() - foldStart;
			// A non-finite outer score fails the fold before the hook sees its model.
			if (!Number.isFinite(evaluation.score))
				throw new TrainingError(
					'numerical-failure',
					'An outer fold produced a non-finite score.'
				);
			if (hook) {
				const preprocessingContext =
					preprocessing && tuned.preprocessor
						? buildHookPreprocessing(
								tuned.preprocessor,
								preprocessing.columns,
								gatherSourceRows(
									req.features,
									req.sampleCount,
									req.featureCount,
									Int32Array.from(trainingIndices)
								),
								trainingIndices.length,
								evaluation.validationFeatures,
								`outer fold ${outerFold}`
							)
						: undefined;
				await invokeFittedModelHook(
					hook,
					tuned.bestModel,
					{
						kind: 'fold',
						foldIndex: outerFold,
						trainingIndices: trainingIndices.slice(),
						validationIndices: validationIndices.slice(),
						...(preprocessingContext ? { preprocessing: preprocessingContext } : {})
					},
					signal
				);
			}
		} finally {
			disposeResources(tuned.bestModel);
		}
		const score = evaluation.score;
		if (evaluation.rows) pooledRows.push({ indices: validationIndices, rows: evaluation.rows });
		outerResults.push({
			foldIndex: outerFold,
			innerScore: tuned.bestScore,
			score,
			...(evaluation.metrics ? { metrics: evaluation.metrics } : {}),
			bestParams: tuned.bestParams,
			bestDecisionThreshold: tuned.bestDecisionThreshold,
			decisionThresholdPositiveLabel: tuned.decisionThresholdPositiveLabel,
			durationMs: foldDurationMs,
			validationIndices: validationIndices.slice(),
			...(tuned.featureNamesOut
				? { featureNamesOut: tuned.featureNamesOut, outputColumns: tuned.outputColumns }
				: {}),
			...(request.includeTrials
				? {
						trials: tuned.trials,
						...(tuned.bestTrialId === undefined
							? {}
							: { bestTrialId: tuned.bestTrialId })
					}
				: {})
		});
		const meanScore = mean(outerResults.map((fold) => fold.score));
		stream.push({
			type: 'outer-fold-complete',
			foldIndex: outerFold,
			score,
			meanScore
		});
	}
	throwIfAborted(signal);
	const pooledMetrics = pooledRows.length
		? (pooledOuterMetrics(req, pooledRows, classLabels) as NestedCrossValidationMetrics<A>)
		: undefined;
	let refit: NestedCVRefitResult<A> | undefined;
	if (request.refit && refitAssignments) {
		const refitStart = performance.now();
		throwIfAborted(signal);
		stream.push({ type: 'refit-start' });
		const allRows = Uint32Array.from({ length: req.sampleCount }, (_, row) => row);
		const search = tuner.search(
			buildSearchRequest(
				indexedTrainingData(
					req.features,
					req.targets,
					req.sampleCount,
					req.featureCount,
					req.targetCount,
					allRows
				),
				refitAssignments
			),
			{ signal }
		);
		const forwardEvents = (async () => {
			for await (const event of search.events) stream.push({ type: 'refit-progress', event });
		})();
		let tuned: TuningResult<A>;
		try {
			tuned = await search.result;
			await forwardEvents;
		} catch (error) {
			await forwardEvents.catch(() => undefined);
			throw error;
		}
		try {
			throwIfAborted(signal);
		} catch (error) {
			disposeResources(tuned.bestModel);
			throw error;
		}
		const durationMs = performance.now() - refitStart;
		if (hook) {
			try {
				await invokeFittedModelHook(
					hook,
					tuned.bestModel,
					{
						kind: 'refit',
						trainingIndices: allRows.slice(),
						...(preprocessing && tuned.preprocessor
							? {
									preprocessing: buildHookPreprocessing(
										tuned.preprocessor,
										preprocessing.columns,
										req.features,
										req.sampleCount,
										undefined,
										'refit'
									)
								}
							: {})
					},
					signal
				);
			} catch (error) {
				disposeResources(tuned.bestModel);
				throw error;
			}
		}
		refit = {
			model: tuned.bestModel,
			bestParams: tuned.bestParams,
			innerScore: tuned.bestScore,
			...(tuned.bestDecisionThreshold === undefined
				? {}
				: {
						bestDecisionThreshold: tuned.bestDecisionThreshold,
						decisionThresholdPositiveLabel: tuned.decisionThresholdPositiveLabel
					}),
			durationMs,
			sampleCount: req.sampleCount,
			...(tuned.preprocessor
				? {
						preprocessor: tuned.preprocessor,
						featureNamesOut: tuned.featureNamesOut,
						outputColumns: tuned.outputColumns
					}
				: {}),
			...(request.includeTrials
				? {
						trials: tuned.trials,
						...(tuned.bestTrialId === undefined
							? {}
							: { bestTrialId: tuned.bestTrialId })
					}
				: {})
		};
		stream.push({ type: 'refit-complete', durationMs });
	}
	const meanScore = mean(outerResults.map((fold) => fold.score));
	const standardDeviation = Math.sqrt(
		mean(outerResults.map((fold) => (fold.score - meanScore) ** 2))
	);
	const partitionKey = plan?.partitionKey ?? partitionKeyHasher!.finish();
	const refitKey = refitAssignments
		? (plan?.refitKey ?? computeRefitKey(binding, req.innerFolds, refitAssignments))
		: undefined;
	return {
		result: {
			algorithm: request.algorithm,
			scoring: request.scoring,
			partitionKey,
			...(refitKey === undefined ? {} : { refitKey }),
			folds: outerResults,
			meanScore,
			standardDeviation,
			...(evaluationOptions && classLabels
				? {
						evaluation: buildClassifierEvaluationResult(
							evaluationOptions,
							classLabels,
							evaluationBlocks,
							evaluationTrainingReports,
							evaluationBaselines,
							signal
						) as NestedCrossValidationResult<A>['evaluation']
					}
				: {}),
			...(pooledMetrics ? { metrics: pooledMetrics } : {}),
			...(refit ? { refit } : {})
		},
		trainingMetrics: { durationMs: performance.now() - startedAt }
	};
}

/** Validate dimensions, supported metric, and enough rows to create every reqed split.
 * @param request - Public nested CV configuration.
 * @param checkStratifiedCapacity - Whether outer folds still need to be stratified.
 * @returns Nothing when the request can be split safely.
 * @throws {TrainingError} If shapes, options, labels, or fold counts are invalid.
 * @example
 * ```ts
 * validateNestedRequest(request, true);
 * ```
 * @internal
 */
function validateNestedRequest<A extends NestedCVAlgorithm>(
	request: ReadyNestedCrossValidationRequest<A>,
	checkStratifiedCapacity: boolean
): void {
	if (!request || typeof request !== 'object')
		throw new TrainingError(
			'invalid-request',
			'A nested cross-validation request is required.'
		);
	if (request.includeTrials !== undefined && typeof request.includeTrials !== 'boolean')
		throw new TrainingError('invalid-request', 'includeTrials must be a boolean.');
	if (request.refit !== undefined && typeof request.refit !== 'boolean')
		throw new TrainingError('invalid-request', 'refit must be a boolean.');
	for (const [name, value] of [
		['sampleCount', request.sampleCount],
		['featureCount', request.featureCount],
		['targetCount', request.targetCount],
		['outerFolds', request.outerFolds],
		['innerFolds', request.innerFolds]
	] as const)
		if (!Number.isSafeInteger(value) || value < 1)
			throw new TrainingError('invalid-request', `${name} must be a positive safe integer.`);
	if (foldCountIssue(request.outerFolds, request.sampleCount) !== undefined)
		throw new TrainingError(
			'invalid-request',
			'outerFolds must be between two and sampleCount.'
		);
	if (foldCountIssue(request.innerFolds, request.sampleCount - 1) !== undefined)
		throw new TrainingError(
			'invalid-request',
			'innerFolds must be between two and sampleCount - 1.'
		);
	if (
		!(request.features instanceof Float64Array) ||
		!Number.isSafeInteger(request.sampleCount * request.featureCount) ||
		request.features.length !== request.sampleCount * request.featureCount
	)
		throw new TrainingError(
			'invalid-request',
			'features must have sampleCount * featureCount values.'
		);
	if (
		!(request.targets instanceof Float64Array) ||
		!Number.isSafeInteger(request.sampleCount * request.targetCount) ||
		request.targets.length !== request.sampleCount * request.targetCount
	)
		throw new TrainingError(
			'invalid-request',
			'targets must have sampleCount * targetCount values.'
		);
	if (request.sampleCount > 0x7fffffff)
		throw new TrainingError(
			'invalid-request',
			'sampleCount exceeds the supported row-index range.'
		);
	if (
		!request.features.every(
			request.preprocessing
				? (value) => value !== Infinity && value !== -Infinity
				: Number.isFinite
		) ||
		!request.targets.every(Number.isFinite)
	)
		throw new TrainingError(
			'invalid-request',
			request.preprocessing
				? 'features must be finite or NaN (missing), unwritten cells are rejected, and targets must be finite.'
				: 'features and targets must contain only finite values.'
		);
	if (request.randomState !== undefined && !Number.isFinite(request.randomState))
		throw new TrainingError('invalid-request', 'randomState must be finite.');
	if (request.includeMetrics !== undefined && typeof request.includeMetrics !== 'boolean')
		throw new TrainingError(
			'invalid-request',
			'includeMetrics must be a boolean when provided.'
		);
	if (request.completeMetrics !== undefined && typeof request.completeMetrics !== 'boolean')
		throw new TrainingError(
			'invalid-request',
			'completeMetrics must be a boolean when provided.'
		);
	if (!request.searchSpace || Object.keys(request.searchSpace).length === 0)
		throw new TrainingError('invalid-request', 'searchSpace must contain at least one option.');
	const multiLabel = resolveTuningMultiLabel({
		targetAlgorithm: request.algorithm,
		baseOptions: request.baseOptions,
		searchSpace: request.searchSpace,
		pipelineEstimator: request.pipelineEstimator
	});
	const estimatorAlgorithm =
		request.algorithm === 'pca-pipeline'
			? request.pipelineEstimator?.algorithm
			: request.algorithm;
	if (request.algorithm === 'pca-pipeline' && !request.pipelineEstimator)
		throw new TrainingError(
			'invalid-request',
			'pipelineEstimator is required for PCA pipeline cross-validation.'
		);
	if (
		request.algorithm === 'pca-pipeline' &&
		(request.pipelineEstimator as { readonly algorithm: string } | undefined)?.algorithm ===
			'multinomial-nb'
	)
		throw new TrainingError(
			'unsupported-algorithm',
			'PCA pipelines do not support MultinomialNB because PCA scores can be negative.'
		);
	if (isClassifier(request.algorithm, request.pipelineEstimator?.algorithm)) {
		if (!multiLabel && request.targetCount !== 1)
			throw new TrainingError(
				'invalid-request',
				'Classifiers require targetCount to be one.'
			);
		const labels = multiLabel ? resolveMultiLabelLabels(request) : resolveClassLabels(request);
		if (labels.length < 2)
			throw new TrainingError(
				'invalid-request',
				'Classification requires at least two classes.'
			);
		for (const value of request.targets)
			if (
				multiLabel
					? value !== 0 && value !== 1
					: !Number.isInteger(value) || value < 0 || value >= labels.length
			)
				throw new TrainingError(
					'invalid-request',
					'Target values must be zero-based integer indices into classLabels.'
				);
		if (multiLabel && request.scoring === 'balanced-accuracy')
			throw new TrainingError(
				'invalid-request',
				"'balanced-accuracy' is defined for single-label classification; use 'recall-macro' for the per-label macro recall."
			);
		if (
			multiLabel &&
			(request.thresholdTuning !== undefined ||
				SCORER_DEFINITIONS[request.scoring as TuningScoring].task === 'binary')
		)
			throw new TrainingError(
				'invalid-request',
				'Multi-label scoring does not support threshold tuning or binary-only scorers.'
			);
		if (
			(!multiLabel && !Object.hasOwn(SCORER_DEFINITIONS, request.scoring)) ||
			!['classification', 'binary'].includes(
				SCORER_DEFINITIONS[request.scoring as TuningScoring].task
			)
		)
			throw new TrainingError(
				'invalid-request',
				'Classifiers require a classification scorer.'
			);
		if (
			(request.thresholdTuning ||
				SCORER_DEFINITIONS[request.scoring as TuningScoring].task === 'binary') &&
			labels.length !== 2
		)
			throw new TrainingError(
				'invalid-request',
				'Threshold tuning and binary f1 scoring require exactly two class labels.'
			);
		if (
			request.thresholdTuning?.positiveLabel !== undefined &&
			!labels.includes(request.thresholdTuning.positiveLabel)
		)
			throw new TrainingError(
				'invalid-request',
				'thresholdTuning.positiveLabel must be in classLabels.'
			);
	} else {
		if (request.targetCount !== 1 && estimatorAlgorithm !== 'mlp-regressor')
			throw new TrainingError(
				'invalid-request',
				`${request.algorithm} requires targetCount to be one.`
			);
		if (
			!Object.hasOwn(SCORER_DEFINITIONS, request.scoring) ||
			SCORER_DEFINITIONS[request.scoring as TuningScoring].task !== 'regression'
		)
			throw new TrainingError('invalid-request', 'Regressors require a regression scorer.');
		if (request.classLabels !== undefined)
			throw new TrainingError(
				'invalid-request',
				'classLabels are valid only for classifiers.'
			);
	}
	if (request.targetCount < 1)
		throw new TrainingError('invalid-request', 'Supervised estimators require target values.');
	const classes =
		checkStratifiedCapacity &&
		!multiLabel &&
		isClassifier(request.algorithm, request.pipelineEstimator?.algorithm)
			? resolveClassLabels(request).length
			: undefined;
	if (classes !== undefined) {
		const counts = new Uint32Array(classes);
		for (const value of request.targets) counts[value]! += 1;
		const short = firstClassBelow(
			Array.from(counts, (count, classIndex) => ({ classIndex, count })),
			request.outerFolds
		);
		if (short !== undefined)
			throw new TrainingError(
				'invalid-request',
				`Class ${short} needs at least outerFolds (${request.outerFolds}) rows for stratification.`
			);
	}
}

/** Map optional encoded class labels to a complete zero-based class table.
 * @param request - Classification request whose targets contain encoded class IDs.
 * @returns Original label for each encoded target value.
 * @throws {TrainingError} If encoded targets or supplied labels are not contiguous.
 * @example
 * ```ts
 * const labels = resolveClassLabels(request);
 * ```
 * @internal
 */
export function resolveClassLabels<A extends NestedCVAlgorithm>(
	request: Pick<
		ReadyNestedCrossValidationRequest<A>,
		'algorithm' | 'classLabels' | 'pipelineEstimator' | 'targets'
	>
): readonly ClassificationLabel[] {
	const configured =
		request.classLabels ??
		(request.algorithm === 'pca-pipeline'
			? (
					request.pipelineEstimator as
						{ readonly classLabels?: readonly ClassificationLabel[] } | undefined
				)?.classLabels
			: undefined);
	if (configured) {
		if (new Set(configured).size !== configured.length)
			throw new TrainingError('invalid-request', 'classLabels must not contain duplicates.');
		return configured;
	}
	const maximum = request.targets.reduce((current, value) => Math.max(current, value), -1);
	if (!Number.isInteger(maximum) || maximum < 0)
		throw new TrainingError(
			'invalid-request',
			'Classification targets must be non-negative integers.'
		);
	return Array.from({ length: maximum + 1 }, (_, index) => index);
}

/** Resolve indicator column labels without inferring them from indicator values.
 * @param request - Optional label vocabulary and target width.
 * @returns The configured labels, or the two-column default.
 * @throws {TrainingError} If labels are absent for another width or invalid.
 * @example
 * ```ts
 * resolveMultiLabelLabels({ targetCount: 2 }); // [0, 1]
 * ```
 * @internal
 */
function resolveMultiLabelLabels(request: {
	readonly classLabels?: readonly ClassificationLabel[];
	readonly targetCount: number;
}): readonly ClassificationLabel[] {
	const labels = request.classLabels ?? (request.targetCount === 2 ? [0, 1] : undefined);
	if (
		!labels ||
		labels.length !== request.targetCount ||
		new Set(labels).size !== labels.length ||
		labels.some(
			(label) =>
				!(
					typeof label === 'string' ||
					typeof label === 'boolean' ||
					(typeof label === 'number' && Number.isFinite(label))
				)
		)
	)
		throw new TrainingError(
			'invalid-request',
			'Multi-label classLabels must match indicator width.'
		);
	return labels;
}

/** Check every outer-training complement can contain the reqed inner folds before dispatch.
 * @param request - Data dimensions and nested fold configuration.
 * @param assignments - Outer-fold ID for every source row.
 * @param classifier - Whether the assignments must preserve encoded class groups.
 * @returns Nothing when all outer complements can be split.
 * @throws {TrainingError} If an outer complement is too small for its inner folds.
 * @example
 * ```ts
 * validateAllFoldCapacities(request, assignments, false);
 * ```
 * @internal
 */
function validateAllFoldCapacities<A extends NestedCVAlgorithm>(
	request: ReadyNestedCrossValidationRequest<A>,
	assignments: Uint32Array,
	classifier: boolean
): void {
	if (!classifier) {
		const validationCounts = new Uint32Array(request.outerFolds);
		for (const fold of assignments) validationCounts[fold] = validationCounts[fold]! + 1;
		for (let fold = 0; fold < request.outerFolds; fold += 1)
			if (request.sampleCount - validationCounts[fold]! < request.innerFolds)
				throw new TrainingError(
					'invalid-request',
					`Outer fold ${fold} leaves too few training rows for ${request.innerFolds} inner folds.`
				);
		return;
	}
	const classCount = resolveClassLabels(request).length;
	const totals = new Uint32Array(classCount);
	for (let row = 0; row < request.sampleCount; row += 1) {
		const label = request.targets[row]!;
		totals[label] = totals[label]! + 1;
	}
	const shortfall = firstOuterTrainingShortfall(
		Array.from(totals, (count, classIndex) => ({ classIndex, count })),
		request.outerFolds,
		request.innerFolds
	);
	if (shortfall)
		throw new TrainingError(
			'invalid-request',
			`Class ${shortfall.classIndex} leaves too few training rows in outer fold ${shortfall.outerFold} for ${request.innerFolds} inner folds.`
		);
}

/** Create a chunked, fresh-buffer TrainingData stream for selected source rows.
 * @param features - Caller-owned row-major source feature array.
 * @param targets - Caller-owned row-major source target array.
 * @param sampleCount - Source row count.
 * @param featureCount - Source feature width.
 * @param targetCount - Source target width.
 * @param indices - Source rows selected for this training stream.
 * @returns A single-use TrainingData iterable yielding owned Float64Array buffers.
 * @throws {TrainingError} If a gathered batch cannot be represented by the backend.
 * @example
 * ```ts
 * const data = indexedTrainingData(features, targets, 10, 2, 1, indices);
 * ```
 * @internal
 */
export function indexedTrainingData(
	features: Float64Array,
	targets: Float64Array,
	sampleCount: number,
	featureCount: number,
	targetCount: number,
	indices: Uint32Array,
	allocation: <T>(allocate: () => T) => T = (allocate) => allocate()
): TrainingData {
	return {
		sampleCount: indices.length,
		featureCount,
		targetCount,
		batches: (async function* () {
			for (let start = 0; start < indices.length; start += BATCH_ROWS) {
				const batchIndices = allocation(() =>
					Int32Array.from(indices.subarray(start, start + BATCH_ROWS))
				);
				const rowCount = batchIndices.length;
				yield {
					rowCount,
					features: allocation(() =>
						gatherSourceRows(features, sampleCount, featureCount, batchIndices)
					),
					targets: allocation(() =>
						gatherSourceRows(targets, sampleCount, targetCount, batchIndices)
					)
				};
			}
		})()
	};
}

const BATCH_ROWS = 256;

/** Gather row-major Float64 values into a fresh contiguous array with the backend take operation.
 * @param values - Caller-owned source matrix values.
 * @param rowCount - Number of source rows.
 * @param columnCount - Number of values in each row.
 * @param rowIndices - Zero-based source rows to copy.
 * @returns Fresh contiguous values in reqed row order.
 * @throws {TrainingError} If numeric gather fails.
 * @example
 * ```ts
 * const batch = gatherSourceRows(values, 10, 2, new Int32Array([1, 4]));
 * ```
 * @internal
 */
function gatherSourceRows(
	values: Float64Array,
	rowCount: number,
	columnCount: number,
	rowIndices: Int32Array
): Float64Array {
	let source: NDArrayCore | undefined;
	let matrix: NDArrayCore | undefined;
	let indices: NDArrayCore | undefined;
	let gathered: NDArrayCore | undefined;
	try {
		source = array(values) as NDArrayCore;
		matrix = reshape(source, [rowCount, columnCount]) as NDArrayCore;
		indices = array(rowIndices, 'int32') as NDArrayCore;
		gathered = take(matrix, indices, 0) as NDArrayCore;
		return gathered.data.slice() as Float64Array;
	} finally {
		gathered?.dispose();
		if (indices !== gathered) indices?.dispose();
		if (matrix !== gathered && matrix !== indices) matrix?.dispose();
		if (source !== gathered && source !== indices && source !== matrix) source?.dispose();
	}
}

/** Internal selected score and optional metric values for one outer holdout. */
interface OuterFoldEvaluation<A extends NestedCVAlgorithm> {
	readonly score: number;
	readonly metrics?: NestedCrossValidationMetrics<A>;
	readonly rows?: OuterRows;
	readonly evaluationBlock?: ClassificationEvaluationBlock;
	/** Caller-owned copy of the transformed validation rows, set only when requested for the hook. */
	readonly validationFeatures?: Float64Array;
}
type OuterRows =
	| {
			readonly task: 'multi-label';
			readonly truth: Uint8Array;
			readonly predicted: Uint8Array;
			readonly probabilities?: Float64Array;
	  }
	| {
			readonly task: 'classification';
			readonly truth: readonly ClassificationLabel[];
			readonly predicted: readonly ClassificationLabel[];
			readonly probabilities?: Float64Array;
			readonly decisionScores?: Float64Array;
			readonly probabilitySource?: ProbabilitySource;
			readonly unseenTruth: boolean;
	  }
	| {
			readonly task: 'regression';
			readonly truth: Float64Array;
			readonly predicted: Float64Array;
			readonly outputCount: number;
			readonly adjustedR2FeatureCount?: number;
	  };

/** Build one source-ordered report and reject missing or duplicate holdout rows. @internal */
export function pooledOuterMetrics<A extends NestedCVAlgorithm>(
	request: ReadyNestedCrossValidationRequest<A>,
	folds: readonly { indices: Uint32Array; rows: OuterRows }[],
	labels?: readonly ClassificationLabel[]
): ClassificationMetrics | RegressionMetrics {
	const first = folds[0]!.rows,
		n = request.sampleCount,
		seen = new Uint8Array(n);
	for (const fold of folds)
		for (const row of fold.indices) {
			if (row >= n || seen[row])
				throw new TrainingError(
					'numerical-failure',
					'Duplicate or invalid pooled validation row.'
				);
			seen[row] = 1;
		}
	if (seen.some((value) => !value))
		throw new TrainingError('numerical-failure', 'Missing pooled validation rows.');
	if (first.task === 'multi-label') {
		if (!labels) throw new TrainingError('numerical-failure', 'Missing multi-label classes.');
		const k = labels.length,
			truth = new Uint8Array(n * k),
			predicted = new Uint8Array(n * k);
		const probabilities = folds.every(
			(fold) => fold.rows.task === 'multi-label' && fold.rows.probabilities
		)
			? new Float64Array(n * k)
			: undefined;
		for (const fold of folds) {
			const rows = fold.rows;
			if (
				rows.task !== 'multi-label' ||
				rows.truth.length !== fold.indices.length * k ||
				rows.predicted.length !== rows.truth.length ||
				(rows.probabilities && rows.probabilities.length !== rows.truth.length)
			)
				throw new TrainingError('numerical-failure', 'Invalid pooled multi-label rows.');
			fold.indices.forEach((row, i) => {
				truth.set(rows.truth.subarray(i * k, (i + 1) * k), row * k);
				predicted.set(rows.predicted.subarray(i * k, (i + 1) * k), row * k);
				if (probabilities && rows.probabilities)
					probabilities.set(rows.probabilities.subarray(i * k, (i + 1) * k), row * k);
			});
		}
		return evaluateClassification({
			task: 'multi-label',
			classes: labels,
			yTrue: truth,
			yPred: predicted,
			probabilities,
			completeMetrics: request.completeMetrics
		});
	}
	if (first.task === 'regression') {
		const m = first.outputCount,
			truth = new Float64Array(n * m),
			predicted = new Float64Array(n * m);
		let adjusted = first.adjustedR2FeatureCount;
		for (const fold of folds) {
			if (
				fold.rows.task !== 'regression' ||
				fold.rows.outputCount !== m ||
				fold.rows.truth.length !== fold.indices.length * m ||
				fold.rows.predicted.length !== fold.rows.truth.length
			)
				throw new TrainingError('numerical-failure', 'Invalid pooled regression rows.');
			if (adjusted !== fold.rows.adjustedR2FeatureCount) adjusted = undefined;
			fold.indices.forEach((row, i) => {
				truth.set(
					(fold.rows as Extract<OuterRows, { task: 'regression' }>).truth.subarray(
						i * m,
						(i + 1) * m
					),
					row * m
				);
				predicted.set(
					(fold.rows as Extract<OuterRows, { task: 'regression' }>).predicted.subarray(
						i * m,
						(i + 1) * m
					),
					row * m
				);
			});
		}
		return evaluateRegressionInternal({
			yTrue: truth,
			yPred: predicted,
			sampleCount: n,
			outputCount: m,
			adjustedR2FeatureCount: adjusted,
			completeMetrics: request.completeMetrics
		});
	}
	if (!labels)
		throw new TrainingError('numerical-failure', 'Missing pooled classification labels.');
	const k = labels.length,
		truth = Array<ClassificationLabel>(n),
		predicted = Array<ClassificationLabel>(n);
	const probabilities = folds.every(
		(fold) => fold.rows.task === 'classification' && fold.rows.probabilities
	)
		? new Float64Array(n * k)
		: undefined;
	const scores = folds.every(
		(fold) => fold.rows.task === 'classification' && fold.rows.decisionScores
	)
		? new Float64Array(n)
		: undefined;
	let unseen = false;
	for (const fold of folds) {
		const rows = fold.rows;
		if (
			rows.task !== 'classification' ||
			rows.truth.length !== fold.indices.length ||
			rows.predicted.length !== fold.indices.length ||
			(rows.probabilities && rows.probabilities.length !== fold.indices.length * k) ||
			(rows.decisionScores && rows.decisionScores.length !== fold.indices.length)
		)
			throw new TrainingError('numerical-failure', 'Invalid pooled classification rows.');
		unseen ||= rows.unseenTruth;
		fold.indices.forEach((row, i) => {
			truth[row] = rows.truth[i]!;
			predicted[row] = rows.predicted[i]!;
			if (probabilities && rows.probabilities)
				probabilities.set(rows.probabilities.subarray(i * k, (i + 1) * k), row * k);
			if (scores && rows.decisionScores) scores[row] = rows.decisionScores[i]!;
		});
	}
	const positiveLabel =
		k === 2 ? (request.thresholdTuning?.positiveLabel ?? labels[1]) : undefined;
	const report = evaluateClassification({
		task: 'single-label',
		classes: labels,
		yTrue: truth,
		yPred: predicted,
		probabilities,
		probabilitySource: probabilities ? first.probabilitySource : undefined,
		binaryDecisionScores: scores,
		positiveLabel,
		completeMetrics: request.completeMetrics
	});
	if (!unseen || report.task === 'multi-label') return report;
	const unavailable = { available: false, reason: 'unseen-validation-labels' } as const;
	return {
		...report,
		logLoss: unavailable,
		brierScore: unavailable,
		...(request.completeMetrics
			? {
					rocAuc: unavailable,
					averagePrecision: unavailable,
					...(report.task === 'multiclass'
						? { rocAucPerClass: unavailable, averagePrecisionPerClass: unavailable }
						: {})
				}
			: {})
	};
}

/** Score one outer holdout using the hydrated estimator's synchronous predict method.
 * @param request - Feature dimensions, target values, and selected scorer.
 * @param model - Best candidate refit on all rows outside the outer holdout.
 * @param validationIndices - Source rows reserved for this outer fold.
 * @param classLabels - Original classifier labels for encoded target values.
 * @returns The selected finite score and optional additional built-in metrics.
 * @throws {TrainingError} If prediction shape or scoring is invalid.
 * @example
 * ```ts
 * const { score } = scoreOuterFold(request, model, validationIndices, labels);
 * ```
 * @internal
 */
async function collectNestedTrainingBlock<A extends NestedCVAlgorithm>(
	request: ReadyNestedCrossValidationRequest<A>,
	model: TuningResult<A>['bestModel'],
	indices: Uint32Array,
	labels: readonly ClassificationLabel[],
	foldIndex: number,
	positive: ClassificationLabel | null,
	transform?: {
		readonly preprocessor: FittedTabularPreprocessor;
		readonly columns: readonly TabularColumn[];
	},
	signal?: AbortSignal
): Promise<ClassificationEvaluationBlock> {
	let values = evaluationAllocation(() =>
		gatherSourceRows(
			request.features,
			request.sampleCount,
			request.featureCount,
			Int32Array.from(indices)
		)
	);
	let width = request.featureCount;
	if (transform) {
		width = transform.preprocessor.featureNamesOut.length;
		const encoded = allocateEvaluationFloat(indices.length * width);
		transform.preprocessor.transformCoded(
			values,
			indices.length,
			transform.columns,
			encoded,
			'outer fold ' + foldIndex + ' training',
			evaluationAllocation
		);
		values = encoded;
	}
	checkEvaluationFloatExtent(indices.length * labels.length);
	let state = evaluationAllocation(() =>
		createClassificationExtraction(
			model as never,
			{ values, rows: indices.length, columns: width },
			undefined,
			{ decisionScores: labels.length === 2 }
		)
	);
	if (positive !== null && state.classes.includes(positive) && state.positiveLabel !== positive)
		state = evaluationAllocation(() =>
			createClassificationExtraction(
				model as never,
				{ values, rows: indices.length, columns: width },
				positive,
				{ decisionScores: labels.length === 2 }
			)
		);
	for (let offset = 0; offset < indices.length;) {
		throwIfAborted(signal);
		offset = extractClassificationStep(state, offset, false, evaluationAllocation);
		if (offset < indices.length) await new Promise<void>((resolve) => setTimeout(resolve, 0));
	}
	throwIfAborted(signal);
	return makeEvaluationBlock({
		sourceRowIndex: indices,
		partitionIndex: foldIndex,
		truth: evaluationAllocation(() =>
			Array.from(indices, (row) => labels[request.targets[row]!]!)
		),
		predictions: state.predictions as ClassificationLabel[],
		fittedLabels: state.classes,
		classLabels: labels,
		positiveLabel: positive,
		probabilities: state.probabilities,
		probabilitySource: state.probabilitySource,
		decisionScores: state.decisionScores,
		decisionPositiveLabel: state.positiveLabel,
		signal
	});
}

async function scoreOuterFold<A extends NestedCVAlgorithm>(
	request: ReadyNestedCrossValidationRequest<A>,
	model: TuningResult<A>['bestModel'],
	validationIndices: Uint32Array,
	classLabels?: readonly ClassificationLabel[],
	foldIndex = 0,
	multiLabel = false,
	transform?: {
		readonly preprocessor: FittedTabularPreprocessor;
		readonly columns: readonly TabularColumn[];
	},
	signal?: AbortSignal,
	evaluationPositive: ClassificationLabel | null = null,
	copyValidationFeatures = false
): Promise<OuterFoldEvaluation<A>> {
	let copied: { readonly validationFeatures?: Float64Array } = {};
	const gather = () =>
		gatherSourceRows(
			request.features,
			request.sampleCount,
			request.featureCount,
			Int32Array.from(validationIndices)
		);
	let featureValues = request.evaluation !== undefined ? evaluationAllocation(gather) : gather();
	let width = request.featureCount;
	if (transform) {
		// The winner's frozen transform runs here, before any prediction; failures keep their code.
		width = transform.preprocessor.featureNamesOut.length;
		const encoded =
			request.evaluation !== undefined
				? allocateEvaluationFloat(validationIndices.length * width)
				: new Float64Array(validationIndices.length * width);
		transform.preprocessor.transformCoded(
			featureValues,
			validationIndices.length,
			transform.columns,
			encoded,
			`outer fold ${foldIndex}`,
			request.evaluation !== undefined ? evaluationAllocation : (allocate) => allocate()
		);
		featureValues = encoded;
		// Hand the hook its own copy of the transformed rows; scoring keeps using the original.
		if (copyValidationFeatures) copied = { validationFeatures: encoded.slice() };
	}
	const dense = {
		values: featureValues,
		rows: validationIndices.length,
		columns: width
	};
	try {
		if (isClassifier(request.algorithm, request.pipelineEstimator?.algorithm)) {
			if (multiLabel) {
				const truth = Uint8Array.from(
					gatherSourceRows(
						request.targets,
						request.sampleCount,
						request.targetCount,
						Int32Array.from(validationIndices)
					)
				);
				const state = createClassificationExtraction(model as never, dense);
				for (let offset = 0; offset < dense.rows;)
					offset = extractClassificationStep(state, offset);
				const predicted = state.predictions as Uint8Array;
				const input = {
					task: 'multi-label' as const,
					classes: classLabels!,
					yTrue: truth,
					yPred: predicted,
					probabilities: state.probabilities
				};
				const selection = evaluateClassificationInternal(
					input,
					request.scoring === 'roc-auc'
						? ['rocAuc']
						: request.scoring === 'average-precision'
							? ['averagePrecision']
							: []
				);
				const selected =
					selection[
						SCORER_DEFINITIONS[request.scoring as TuningScoring]
							.field as keyof typeof selection
					];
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
					throw new Error(
						selected && typeof selected === 'object' && 'reason' in selected
							? selected.reason
							: 'unavailable'
					);
				if (!request.includeMetrics) return { score, ...copied };
				const metrics = evaluateClassification({
					...input,
					completeMetrics: request.completeMetrics
				});
				return {
					...copied,
					score,
					metrics: metrics as NestedCrossValidationMetrics<A>,
					rows: {
						task: 'multi-label',
						truth,
						predicted,
						probabilities: state.probabilities
					}
				};
			}
			const actual = Array.from(
				validationIndices,
				(row) => classLabels![request.targets[row * request.targetCount]!]!
			);
			const positive =
				classLabels!.length === 2
					? (request.thresholdTuning?.positiveLabel ?? classLabels![1])
					: undefined;
			if (request.evaluation !== undefined)
				checkEvaluationFloatExtent(dense.rows * classLabels!.length);
			let state =
				request.evaluation !== undefined
					? evaluationAllocation(() =>
							createClassificationExtraction(model as never, dense)
						)
					: createClassificationExtraction(model as never, dense);
			if (
				positive !== undefined &&
				state.classes.includes(positive) &&
				state.positiveLabel !== positive
			)
				state =
					request.evaluation !== undefined
						? evaluationAllocation(() =>
								createClassificationExtraction(model as never, dense, positive)
							)
						: createClassificationExtraction(model as never, dense, positive);
			if (state.multiLabel) throw new Error('Multi-label outer scoring is unavailable.');
			for (let offset = 0; offset < dense.rows;) {
				throwIfAborted(signal);
				offset = extractClassificationStep(
					state,
					offset,
					false,
					request.evaluation !== undefined ? evaluationAllocation : undefined
				);
				if (request.evaluation !== undefined && offset < dense.rows)
					await new Promise<void>((resolve) => setTimeout(resolve, 0));
			}
			throwIfAborted(signal);
			const predicted = state.predictions as ClassificationLabel[];
			const probabilities = state.probabilities
				? (request.evaluation !== undefined
						? evaluationAllocation
						: <T>(allocate: () => T) => allocate())(() =>
						alignProbabilityColumns(
							state.probabilities!,
							dense.rows,
							state.classes,
							classLabels!
						)
					)
				: undefined;
			const unseenTruth = actual.some((label) => !state.classes.includes(label));
			const score = selectSingleLabelScore({
				scoring: request.scoring,
				classes: classLabels!,
				truth: actual,
				predicted,
				probabilities,
				scores: state.decisionScores,
				positiveLabel: positive,
				unseenTruth
			});
			const metrics = request.includeMetrics
				? evaluateClassification({
						task: 'single-label',
						classes: state.classes,
						yTrue: actual,
						yPred: predicted,
						probabilities: state.probabilities,
						probabilitySource: state.probabilitySource,
						binaryDecisionScores: state.decisionScores,
						positiveLabel: state.positiveLabel,
						completeMetrics: request.completeMetrics
					})
				: undefined;
			throwIfAborted(signal);
			const evaluationBlock =
				request.evaluation?.outputs || request.evaluation?.reports
					? makeEvaluationBlock({
							sourceRowIndex: validationIndices,
							partitionIndex: foldIndex,
							truth: actual,
							predictions: predicted,
							fittedLabels: state.classes,
							classLabels: classLabels!,
							positiveLabel: evaluationPositive,
							probabilities: state.probabilities,
							probabilitySource: state.probabilitySource,
							decisionScores: state.decisionScores,
							decisionPositiveLabel: state.positiveLabel,
							signal
						})
					: undefined;
			return {
				...copied,
				score,
				...(metrics
					? {
							metrics: metrics as NestedCrossValidationMetrics<A>,
							rows: {
								task: 'classification' as const,
								truth: actual,
								predicted,
								probabilities,
								decisionScores: state.decisionScores,
								probabilitySource: state.probabilitySource,
								unseenTruth
							}
						}
					: {}),
				...(evaluationBlock ? { evaluationBlock } : {})
			};
		}
		const truthValues = gatherSourceRows(
			request.targets,
			request.sampleCount,
			request.targetCount,
			Int32Array.from(validationIndices)
		);
		const state = createRegressionExtraction(model as never, dense, request.targetCount);
		for (let offset = 0; offset < dense.rows;) offset = extractRegressionStep(state, offset);
		const adjustedR2 = adjustedR2FeatureCount(state);
		const input = {
			yTrue: truthValues,
			yPred: state.predictions,
			sampleCount: dense.rows,
			outputCount: request.targetCount,
			adjustedR2FeatureCount: adjustedR2
		};
		const selectionReport = evaluateRegressionInternal(
			input,
			request.scoring === 'median-absolute-error'
		);
		const selected =
			selectionReport[
				SCORER_DEFINITIONS[request.scoring as TuningScoring]
					.field as keyof RegressionMetrics
			];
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
			throw new Error(
				selected && typeof selected === 'object' && 'reason' in selected
					? selected.reason
					: 'unavailable'
			);
		if (!request.includeMetrics) return { score, ...copied };
		const metrics = evaluateRegressionInternal({
			...input,
			completeMetrics: request.completeMetrics
		});
		return {
			...copied,
			score,
			metrics: metrics as NestedCrossValidationMetrics<A>,
			rows: {
				task: 'regression',
				truth: truthValues,
				predicted: state.predictions,
				outputCount: request.targetCount,
				adjustedR2FeatureCount: adjustedR2
			}
		};
	} catch (error) {
		if (
			isAbort(error, signal) ||
			(request.evaluation !== undefined &&
				error instanceof TrainingError &&
				error.code === 'wasm-out-of-memory')
		)
			throw error;
		throw new TrainingError(
			'numerical-failure',
			`Outer fold ${foldIndex} scorer ${request.scoring}: ${error instanceof Error ? error.message : String(error)}`
		);
	}
}

/** Validate that every outer training complement can hold all stratified inner folds.
 * @param labels - Encoded class labels in one outer-training partition.
 * @param innerFolds - Requested inner fold count.
 * @param outerFold - Outer fold whose training rows were checked.
 * @returns Nothing when every class can appear in all inner folds.
 * @throws {TrainingError} If a class has too few remaining rows.
 * @example
 * ```ts
 * validateClassFoldCapacity(labels, 3, 0);
 * ```
 * @internal
 */
function validateClassFoldCapacity(
	labels: readonly number[],
	innerFolds: number,
	outerFold: number,
	subject = `outer fold ${outerFold}'s training data`
): void {
	const counts = new Map<number, number>();
	for (const label of labels) counts.set(label, (counts.get(label) ?? 0) + 1);
	for (const [label, count] of counts)
		if (count < innerFolds)
			throw new TrainingError(
				'invalid-request',
				`Class ${label} has ${count} rows in ${subject}; innerFolds requires at least ${innerFolds}.`
			);
}

/** Calculate the arithmetic mean of a non-empty number sequence.
 * @param values - Finite fold scores.
 * @returns Their arithmetic mean.
 * @throws {TrainingError} If the sequence is empty or non-finite.
 * @example
 * ```ts
 * const average = mean([0.8, 0.9]);
 * ```
 * @internal
 */
function mean(values: readonly number[]): number {
	if (values.length === 0 || values.some((value) => !Number.isFinite(value)))
		throw new TrainingError(
			'numerical-failure',
			'Nested CV cannot aggregate empty or non-finite scores.'
		);
	return values.reduce((total, value) => total + value, 0) / values.length;
}

/** Throw a standardized abort error when the caller cancelled the composed run.
 * @param signal - Optional run cancellation signal.
 * @returns Nothing if the run remains active.
 * @throws {DOMException} If cancellation was reqed.
 * @example
 * ```ts
 * throwIfAborted(signal);
 * ```
 * @internal
 */
function throwIfAborted(signal?: AbortSignal): void {
	if (signal?.aborted) throw createAbortError();
}

/** Identify cancellation errors from the composed tuner and training client.
 * @param error - Rejected result value.
 * @param signal - Optional caller cancellation signal.
 * @returns True when the run was cancelled.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const cancelled = isAbort(error, signal);
 * ```
 * @internal
 */
function isAbort(error: unknown, signal?: AbortSignal): boolean {
	return signal?.aborted === true || (error instanceof Error && error.name === 'AbortError');
}

/** Convert an error into a stable event-safe failure payload.
 * @param error - Error caught from validation or a nested worker run.
 * @returns Serializable code and message.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const failure = toFailure(new Error('invalid data'));
 * ```
 * @internal
 */
function toFailure(error: unknown): {
	readonly code: string;
	readonly message: string;
} {
	return error instanceof TrainingError
		? { code: error.code, message: error.message }
		: {
				code: 'numerical-failure',
				message: error instanceof Error ? error.message : String(error)
			};
}

/** Dispose model and tensor objects without walking typed-array storage.
 * @param value - Model, tensor, or nested prediction value to release.
 * @param seen - Identity set preventing duplicate teardown through aliases.
 * @returns Nothing.
 * @throws This helper propagates failures from a resource's teardown hook.
 * @example
 * ```ts
 * disposeResources(model);
 * ```
 * @internal
 */
function disposeResources(value: unknown, seen = new Set<object>()): void {
	if (!value || typeof value !== 'object' || seen.has(value)) return;
	seen.add(value);
	if (ArrayBuffer.isView(value) || value instanceof ArrayBuffer) return;
	if ('flags' in value && 'base' in value) {
		const tensor = value as {
			readonly flags?: { readonly OWNDATA?: boolean };
			readonly base?: unknown;
		};
		if (tensor.flags?.OWNDATA === false) {
			disposeResources(tensor.base, seen);
			return;
		}
	}
	const resource = value as { dispose?: unknown; free?: unknown };
	const teardown = typeof resource.dispose === 'function' ? resource.dispose : resource.free;
	if (typeof teardown === 'function') {
		teardown.call(value);
		return;
	}
	for (const descriptor of Object.values(Object.getOwnPropertyDescriptors(value)))
		if ('value' in descriptor) disposeResources(descriptor.value, seen);
}

/** Single-consumer queue that coalesces unread inner updates by type and waiting updates by fold. @internal */
export class NestedCVEventStream implements AsyncIterable<NestedCVEvent> {
	private readonly values: NestedCVEvent[] = [];
	private readonly waiters: Array<(value: IteratorResult<NestedCVEvent>) => void> = [];
	private closed = false;

	/** Queue one CV event, removing a matching unread inner update before appending it.
	 * @param event - Event to append to the stream.
	 * @returns Nothing.
	 * @throws This method does not throw.
	 * @example
	 * ```ts
	 * stream.push({ type: 'completed' });
	 * ```
	 */
	push(event: NestedCVEvent): void {
		if (this.closed) return;
		const waiter = this.waiters.shift();
		if (waiter) {
			waiter({ done: false, value: event });
			return;
		}
		if (event.type === 'inner-progress' && isCoalescibleTrainingEvent(event.event)) {
			const existing = this.values.findIndex(
				(queued) =>
					queued.type === 'inner-progress' &&
					isCoalescibleTrainingEvent(queued.event) &&
					queued.event.type === event.event.type &&
					(event.event.type !== 'queue' || queued.foldIndex === event.foldIndex)
			);
			if (existing >= 0) {
				this.values.splice(existing, 1);
			}
		}
		this.values.push(event);
	}

	/** Close the stream after all queued events have been consumed.
	 * @returns Nothing.
	 * @throws This method does not throw.
	 * @example
	 * ```ts
	 * stream.close();
	 * ```
	 */
	close(): void {
		this.closed = true;
		while (this.waiters.length > 0) this.waiters.shift()?.({ done: true, value: undefined });
	}

	/** Return this event queue as a single asynchronous iterator.
	 * @returns An iterator over queued CV events.
	 * @throws This method does not throw.
	 * @example
	 * ```ts
	 * const iterator = stream[Symbol.asyncIterator]();
	 * ```
	 */
	[Symbol.asyncIterator](): AsyncIterator<NestedCVEvent> {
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
