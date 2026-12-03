import { canonicalScoring } from '../metrics/scorers';
import type { NestedCrossValidationRequest } from './cross-validation';
import type { CrossValidationAlgorithm, CrossValidationRequest } from './cross-validate';
import { TrainingError } from './errors';
import { foldSizes, holdoutSizes, nestedSearchShapes, tuningFitCount } from './fit-schedule';
import type { HoldoutValidationRequest } from './holdout-validate';
import {
	isClassifier,
	type NestedCVAlgorithm,
	type NestedCVClassifier
} from './supervised-algorithms';
import { labelKey, resolveTabularOptions, type TabularColumn } from './tabular-preprocessing';
import {
	fitsPerEstimatorFit as modelFitsPerEstimatorFit,
	lookupCostModel,
	type CostLookup,
	type CostOptions,
	type CostShape,
	type TrainingCostModel
} from './training-cost-models';
import type { TunerSearchRequest } from './TuningClient';
import {
	canShareMemory,
	computeCandidateMemory,
	computeTuningMemory,
	effectiveTuningConcurrency,
	evaluationScratchBytes,
	resolveTuningEnvironment,
	tallyFoldSizes,
	tuningMemoryExceededMessage,
	workerSlotCount,
	type TuningEnvironment,
	type TuningMemoryRequest
} from './tuning-memory';
import {
	plannedEvaluationGroups,
	plannedTuningEvaluations,
	resolveTuningMultiLabel
} from './tuning-schedule';
import type { TrainingAlgorithm, TrainingRequest } from './types';
import { datetimeOutputs } from './tabular-datetime';

/**
 * `estimateTrainingCost`: a synchronous, side-effect-free estimate of the fits, memory and work of
 * one training, cross-validation, holdout, tuning or nested request. It reads counts and request
 * fields only, never rows, and must not import orchestrator code (`training-engine.ts`,
 * `Tuner.ts`, `WeightCache.ts` or a worker entrypoint).
 */

/** Algorithms a tuning request can target. */
type TuningAlgorithm = Exclude<TrainingAlgorithm, 'hyperparameter-tuning'>;

/** Estimate of a plain `train` request (a tuning request is estimated as `tune`). */
export interface TrainCostEstimateInput {
	/** Entry point the request is for. */
	readonly kind: 'train';
	/** The request passed to `train`. */
	readonly request: TrainingRequest;
}

/** Estimate of a `crossValidate` request. */
export interface CrossValidationCostEstimateInput<
	A extends CrossValidationAlgorithm = CrossValidationAlgorithm
> {
	/** Entry point the request is for. */
	readonly kind: 'cross-validate';
	/** The request passed to `crossValidate`. */
	readonly request: CrossValidationRequest<A>;
}

/** Estimate of a `holdoutValidate` request. */
export interface HoldoutCostEstimateInput<A extends NestedCVClassifier = NestedCVClassifier> {
	/** Entry point the request is for. */
	readonly kind: 'holdout';
	/** The request passed to `holdoutValidate`. */
	readonly request: HoldoutValidationRequest<A>;
}

/** Estimate of a `createTuner().search` request. */
export interface TuningCostEstimateInput<A extends TuningAlgorithm = TuningAlgorithm> {
	/** Entry point the request is for. */
	readonly kind: 'tune';
	/** The request passed to `search`. */
	readonly request: TunerSearchRequest<A>;
}

/** Estimate of a `nestedCrossValidate` request. */
export interface NestedCostEstimateInput<A extends NestedCVAlgorithm = NestedCVAlgorithm> {
	/** Entry point the request is for. */
	readonly kind: 'nested';
	/** The request passed to `nestedCrossValidate`. */
	readonly request: NestedCrossValidationRequest<A>;
}

/** Any request `estimateTrainingCost` accepts, tagged with its entry point. */
export type TrainingCostEstimateInput =
	| TrainCostEstimateInput
	| CrossValidationCostEstimateInput
	| HoldoutCostEstimateInput
	| TuningCostEstimateInput
	| NestedCostEstimateInput;

/** Optional knowledge the request itself does not carry. */
export interface TrainingCostEstimateOptions {
	/**
	 * Rows per encoded class (index = class code). Makes stratified fold shapes exact and, when
	 * the request declares no `classLabels`, defines the class axis of a nested classifier.
	 */
	readonly classCounts?: readonly number[];
	/** Device values to estimate for; omitted fields are probed on the calling thread. */
	readonly environment?: {
		/** Logical processors: a positive integer. */
		readonly hardwareConcurrency?: number;
		/** Device memory in GiB: positive and finite. */
		readonly deviceMemoryGiB?: number;
		/** Whether workers can share memory (`SharedArrayBuffer` with cross-origin isolation). */
		readonly sharedMemory?: boolean;
	};
}

/** One stage of the execution plan. */
export interface TrainingCostStage {
	/** What the stage does. */
	readonly kind: 'fit' | 'folds' | 'search' | 'refit' | 'refit-search';
	/** Nested searches only: the 0-based outer fold. */
	readonly outerFold?: number;
	/** Rows this stage fits on (the largest partition). */
	readonly sampleCount: number;
	/** Scheduled fits of the stage. */
	readonly fitCount: number;
	/** Bytes of the stage's peak (for a search stage, the value the budget check compares). */
	readonly peakMemoryBytes: number;
	/** Bytes at the concurrency the run uses; never below `peakMemoryBytes`. */
	readonly plannedMemoryBytes: number;
	/** Concurrent evaluations: 0 for a search stage over budget, 1 for advisory stages. */
	readonly concurrentEvaluations: number;
	/** Unitless work of the stage. */
	readonly workCost: number;
}

/** Result of {@link estimateTrainingCost}. */
export interface TrainingCostEstimate {
	/** Scheduled fits: an upper bound that equals the real count when no fit fails. */
	readonly fitCount: number;
	/** Largest stage peak, in bytes. */
	readonly peakMemoryBytes: number;
	/** Largest stage figure at the concurrency the run uses. */
	readonly plannedMemoryBytes: number;
	/** `'exact'` when every input is determined by the request, else a monotone upper bound. */
	readonly memoryBound: 'exact' | 'upper-bound';
	/** `'budget-check'` for tuning and nested runs, `'advisory'` for the others. */
	readonly memoryBasis: 'budget-check' | 'advisory';
	/** Resolved budget of a budgeted run, else `null`. */
	readonly memoryBudgetBytes: number | null;
	/** Whether the budget check would fail. */
	readonly exceedsBudget: boolean;
	/** Unitless, worst-case work, comparable only within one model family. */
	readonly workCost: number;
	/** Model family of `workCost`. */
	readonly workCostFamily: string;
	/** Resolved requested workers of a budgeted run, else `null`. */
	readonly maxWorkers: number | null;
	/** Largest stage concurrency; 0 only when every search stage exceeds the budget. */
	readonly concurrentEvaluations: number;
	/** The device values the estimate used, after fallbacks. */
	readonly environment: {
		readonly hardwareConcurrency: number;
		readonly deviceMemoryGiB: number | null;
		readonly sharedMemory: boolean;
	};
	/** Execution plan. */
	readonly stages: readonly TrainingCostStage[];
}

type Loose = Readonly<Record<string, unknown>>;

const MEMORY_RANGE_MESSAGE =
	'estimateTrainingCost: the memory estimate exceeds safe integer range.';
const FIT_RANGE_MESSAGE = 'the fit count exceeds safe integer range.';
const WORK_MESSAGE = 'the work cost is not finite.';
const PREPROCESSING_ENVIRONMENT_MESSAGE =
	'estimateTrainingCost: tabular preprocessing requires SharedArrayBuffer and cross-origin isolation; pass options.environment.sharedMemory to estimate for another environment.';
const MIN_FOLDS = 2;

function invalid(message: string): TrainingError {
	return new TrainingError('invalid-request', `estimateTrainingCost: ${message}`);
}

function asObject(value: unknown, name: string): Loose {
	if (typeof value !== 'object' || value === null || Array.isArray(value))
		throw invalid(`${name} must be an object.`);
	return value as Loose;
}

function isCount(value: unknown): value is number {
	return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

function count(value: unknown, name: string): number {
	if (!isCount(value)) throw invalid(`${name} must be a non-negative safe integer.`);
	return value;
}

function foldCount(value: unknown, name: string): number {
	if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < MIN_FOLDS)
		throw invalid(`${name} must be an integer of at least 2.`);
	return value;
}

interface DataCounts {
	readonly sampleCount: number;
	readonly featureCount: number;
	readonly targetCount: number;
}

function dataCounts(source: Loose, name: string): DataCounts {
	return {
		sampleCount: count(source.sampleCount, `${name}.sampleCount`),
		featureCount: count(source.featureCount, `${name}.featureCount`),
		targetCount: count(source.targetCount, `${name}.targetCount`)
	};
}

interface ResolvedEnvironment {
	readonly tuning: TuningEnvironment;
	readonly sharedMemory: boolean;
}

function resolveEnvironment(options: Loose): ResolvedEnvironment {
	const given =
		options.environment === undefined ? {} : asObject(options.environment, 'environment');
	const overrides: { hardwareConcurrency?: number; deviceMemoryGiB?: number } = {};
	if (given.hardwareConcurrency !== undefined) {
		const value = given.hardwareConcurrency;
		if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 1)
			throw invalid('environment.hardwareConcurrency must be a positive integer.');
		overrides.hardwareConcurrency = value;
	}
	if (given.deviceMemoryGiB !== undefined) {
		const value = given.deviceMemoryGiB;
		if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0)
			throw invalid('environment.deviceMemoryGiB must be positive and finite.');
		overrides.deviceMemoryGiB = value;
	}
	if (given.sharedMemory !== undefined && typeof given.sharedMemory !== 'boolean')
		throw invalid('environment.sharedMemory must be boolean.');
	return {
		tuning: resolveTuningEnvironment(overrides),
		sharedMemory: given.sharedMemory === undefined ? canShareMemory() : given.sharedMemory
	};
}

function readClassCounts(options: Loose): readonly number[] | undefined {
	const value = options.classCounts;
	if (value === undefined) return undefined;
	if (!Array.isArray(value) || !value.every(isCount))
		throw invalid('options.classCounts must be an array of non-negative safe integers.');
	return [...value];
}

/** Check supplied class counts against the rows and the declared class axis. */
function checkClassCounts(
	counts: readonly number[] | undefined,
	rows: number,
	declared: number | undefined
): void {
	if (counts === undefined) return;
	if (declared !== undefined && counts.length !== declared)
		throw invalid('options.classCounts must have one entry per declared class.');
	if (counts.reduce((sum, value) => sum + value, 0) !== rows)
		throw invalid('options.classCounts must sum to the sample count.');
}

function readStrategy(value: unknown): { kind: 'random-search'; nTrials: number } | Loose {
	const strategy = asObject(value, 'strategy');
	if (strategy.kind === 'random-search') {
		const trials = strategy.nTrials;
		if (typeof trials !== 'number' || !Number.isSafeInteger(trials) || trials < 1)
			throw invalid('strategy.nTrials must be a positive safe integer.');
		return strategy as { kind: 'random-search'; nTrials: number };
	}
	if (strategy.kind !== 'hyperband')
		throw invalid('strategy.kind must be random-search or hyperband.');
	return strategy;
}

type Strategy = Parameters<typeof plannedTuningEvaluations>[0];

function strategyOf(value: unknown): Strategy {
	const strategy = readStrategy(value) as unknown as Strategy;
	// Validates the Hyperband resource range and reduction factor with the scheduler's messages.
	plannedTuningEvaluations(strategy);
	return strategy;
}

interface EncodedWidth {
	readonly width: number;
	readonly exact: boolean;
}

/**
 * Encoded feature width of an opt-in preprocessing schema, from column metadata alone. Numeric,
 * ordinal and datetime widths are exact; a one-hot column is bounded by its transport dictionary
 * (plus one for a constant fill outside it), capped by `maxCategories`.
 */
function encodedWidth(preprocessing: unknown, featureCount: number): EncodedWidth {
	if (preprocessing === undefined) return { width: featureCount, exact: true };
	const resolved = resolveTabularOptions(preprocessing);
	if (resolved.length !== featureCount)
		throw invalid(
			`preprocessing declares ${resolved.length} source columns but featureCount is ${featureCount}.`
		);
	const columns = (preprocessing as { readonly columns: readonly TabularColumn[] }).columns;
	let width = 0;
	let exact = true;
	resolved.forEach((options, index) => {
		const column = columns[index]!;
		let value: number;
		if (options.kind === 'numeric') value = 1;
		else if (options.kind === 'datetime') value = datetimeOutputs(options.features).length;
		else if (options.encoding.kind === 'ordinal') value = 1;
		else {
			exact = false;
			const dictionary = column.kind === 'categorical' ? column.categories : [];
			const keys = new Set(dictionary.map(labelKey));
			const outside =
				options.imputation.strategy === 'constant' &&
				!keys.has(labelKey(options.imputation.fillValue))
					? 1
					: 0;
			value = Math.min(
				dictionary.length + outside,
				options.encoding.maxCategories ?? Infinity
			);
		}
		width += value + (options.missingIndicator ? 1 : 0);
	});
	return { width, exact };
}

/** A budgeted stage's memory figures. */
interface SearchMemory {
	readonly peak: number;
	readonly planned: number;
	readonly concurrency: number;
	readonly budgetBytes: number;
	readonly requestedWorkers: number;
}

/** A stage's memory figures; advisory stages carry no budget. */
interface StageMemory {
	readonly peak: number;
	readonly planned: number;
	readonly concurrency: number;
	readonly budget?: { readonly budgetBytes: number; readonly requestedWorkers: number };
}

interface StageSpec {
	readonly kind: TrainingCostStage['kind'];
	readonly outerFold?: number;
	readonly sampleCount: number;
	/** Bytes (rules (a) and (b)); evaluated first, stages in order. */
	readonly memory: () => StageMemory;
	/** Scheduled fits before the overflow check (rule (c)). */
	readonly fitCount: () => number;
	/** Work (finite check last). */
	readonly work: () => number;
}

interface EstimatePlan {
	readonly family: string;
	readonly budgeted: boolean;
	readonly preprocessing: boolean;
	readonly memoryBound: 'exact' | 'upper-bound';
	readonly stages: readonly StageSpec[];
}

interface Context {
	readonly environment: ResolvedEnvironment;
	readonly lookup: CostLookup;
	readonly classCounts: readonly number[] | undefined;
}

function modelOf(context: Context, algorithm: unknown): TrainingCostModel {
	if (typeof algorithm !== 'string') throw invalid('the request algorithm must be a string.');
	try {
		return context.lookup(algorithm);
	} catch {
		throw invalid(`${algorithm} has no training cost model.`);
	}
}

function declaredLabelCount(request: Loose): number | undefined {
	const labels = request.classLabels;
	if (Array.isArray(labels)) return labels.length;
	const estimator = (request.pipelineEstimator ?? request.estimator) as Loose | undefined;
	const nested = estimator?.classLabels;
	return Array.isArray(nested) ? nested.length : undefined;
}

function shapeOf(rows: number, width: number, targetCount: number, classCount: number): CostShape {
	return { rows, width, targetCount, classCount };
}

/** Work-cost options of a supervised or pipeline request (fixed values only). */
function costOptionsOf(request: Loose, tuning: boolean): CostOptions {
	if (request.algorithm === 'pca-pipeline' || request.targetAlgorithm === 'pca-pipeline') {
		const estimator = (tuning ? request.pipelineEstimator : request.estimator) as
			Loose | undefined;
		const base = (tuning ? request.baseOptions : undefined) as Loose | undefined;
		return {
			pcaOptions: {
				...((tuning ? base?.pcaOptions : request.pcaOptions) as Loose | undefined)
			},
			estimatorAlgorithm: estimator?.algorithm,
			estimatorOptions: {
				...(estimator?.options as Loose | undefined),
				...(tuning ? (base?.estimatorOptions as Loose | undefined) : undefined)
			}
		};
	}
	return { ...((tuning ? request.baseOptions : request.options) as Loose | undefined) };
}

function withOption(options: CostOptions, key: string, value: unknown): CostOptions {
	if (options.estimatorAlgorithm !== undefined) {
		if (key.startsWith('pca.'))
			return {
				...options,
				pcaOptions: { ...(options.pcaOptions as Loose), [key.slice(4)]: value }
			};
		if (key.startsWith('estimator.'))
			return {
				...options,
				estimatorOptions: { ...(options.estimatorOptions as Loose), [key.slice(10)]: value }
			};
		return options;
	}
	return { ...options, [key]: value };
}

function domainValues(domain: unknown): readonly unknown[] {
	if (typeof domain !== 'object' || domain === null) return [];
	const { kind, values, min, max } = domain as Loose;
	if (kind === 'categorical' && Array.isArray(values)) return values;
	return typeof min === 'number' && typeof max === 'number' ? [min, max] : [];
}

/**
 * Worst-case options of one evaluation: each searched key takes the domain value with the most
 * fit work (greedy, key by key, at the largest fit shape), then a Hyperband resource replaces the
 * iteration limit.
 */
function worstCaseOptions(
	model: TrainingCostModel,
	context: Context,
	base: CostOptions,
	searchSpace: unknown,
	shape: CostShape,
	resource: number | undefined
): CostOptions {
	let options = base;
	const space =
		typeof searchSpace === 'object' && searchSpace !== null ? (searchSpace as Loose) : {};
	for (const key of Object.keys(space)) {
		let best = options;
		let bestWork = -1;
		for (const value of domainValues(space[key])) {
			const candidate = withOption(options, key, value);
			const work = model.fitWork(shape, candidate, context.lookup);
			if (work > bestWork) {
				best = candidate;
				bestWork = work;
			}
		}
		options = best;
	}
	if (resource === undefined) return options;
	return options.estimatorAlgorithm !== undefined
		? withOption(
				withOption(options, 'estimator.maxIter', resource),
				'estimator.nIterations',
				resource
			)
		: { ...options, maxIter: resource, nIterations: resource };
}

interface FoldRows {
	readonly fitRows: number;
	readonly scoreRows: number;
}

interface SearchSpec {
	readonly request: TuningMemoryRequest;
	readonly algorithm: string;
	readonly model: TrainingCostModel;
	readonly baseOptions: CostOptions;
	readonly searchSpace: unknown;
	readonly strategy: Strategy;
	readonly sampleCount: number;
	readonly folds: readonly FoldRows[];
	readonly finalizeRows: number | null;
	readonly innerFolds: { readonly count: number; readonly sizes: readonly number[] } | null;
	readonly plannerRows: number;
	readonly encoded: EncodedWidth;
	readonly sourceFeatureCount: number;
	readonly preprocessing: boolean;
	readonly targetCount: number;
	readonly classCount: number;
}

function searchMemory(spec: SearchSpec, context: Context): SearchMemory {
	const { request } = spec;
	const estimate = computeTuningMemory(
		{
			request,
			...(spec.innerFolds ? { innerFolds: spec.innerFolds } : {}),
			shared: context.environment.sharedMemory,
			...(spec.preprocessing
				? {
						encoded: {
							encodedWidth: spec.encoded.width,
							rawBytes:
								spec.plannerRows *
								spec.sourceFeatureCount *
								Float64Array.BYTES_PER_ELEMENT
						}
					}
				: {})
		},
		context.environment.tuning
	);
	if (!estimate.withinSafeRange)
		throw new TrainingError(
			'wasm-out-of-memory',
			tuningMemoryExceededMessage(estimate.checkedBytes, estimate.budgetBytes)
		);
	const over = estimate.checkedBytes > estimate.budgetBytes;
	const concurrency = over
		? 0
		: effectiveTuningConcurrency(request.targetAlgorithm, estimate.concurrency);
	return {
		peak: estimate.checkedBytes,
		planned: over
			? estimate.checkedBytes
			: estimate.datasetBytes +
				estimate.retainedReportBytes +
				concurrency * estimate.perTrialBytes,
		concurrency,
		budgetBytes: estimate.budgetBytes,
		requestedWorkers: estimate.requestedWorkers
	};
}

/** Work of one search: every planned evaluation over its folds, plus the winner's refit. */
function searchWork(
	spec: SearchSpec,
	context: Context
): { readonly work: number; readonly finalOptions: CostOptions } {
	const widest = spec.folds.reduce((maximum, fold) => Math.max(maximum, fold.fitRows), 0);
	const probe = shapeOf(
		Math.max(widest, spec.finalizeRows ?? 0),
		spec.encoded.width,
		spec.targetCount,
		spec.classCount
	);
	const shapeFor = (rows: number): CostShape => ({ ...probe, rows });
	let work = 0;
	for (const group of plannedEvaluationGroups(spec.strategy)) {
		const options = worstCaseOptions(
			spec.model,
			context,
			spec.baseOptions,
			spec.searchSpace,
			probe,
			group.resource
		);
		let perEvaluation = 0;
		for (const fold of spec.folds)
			perEvaluation +=
				spec.model.fitWork(shapeFor(fold.fitRows), options, context.lookup) +
				spec.model.predictWorkPerRow(shapeFor(fold.fitRows), options, context.lookup) *
					fold.scoreRows;
		work += group.count * perEvaluation;
	}
	const finalResource =
		spec.strategy.kind === 'hyperband' ? spec.strategy.maxResource : undefined;
	const finalOptions = worstCaseOptions(
		spec.model,
		context,
		spec.baseOptions,
		spec.searchSpace,
		probe,
		finalResource
	);
	if (spec.finalizeRows !== null)
		work += spec.model.fitWork(shapeFor(spec.finalizeRows), finalOptions, context.lookup);
	return { work, finalOptions };
}

function searchFitCount(spec: SearchSpec): number {
	const fits = tuningFitCount(spec.strategy, spec.innerFolds ? spec.innerFolds.count : null);
	return fits * modelFitsPerEstimatorFit(spec.model, spec.baseOptions);
}

function searchStage(
	kind: 'search' | 'refit-search',
	outerFold: number | undefined,
	spec: SearchSpec,
	context: Context,
	extraWork: (finalOptions: CostOptions) => number
): StageSpec {
	return {
		kind,
		...(outerFold === undefined ? {} : { outerFold }),
		sampleCount: spec.sampleCount,
		memory: () => {
			const figure = searchMemory(spec, context);
			return {
				peak: figure.peak,
				planned: figure.planned,
				concurrency: figure.concurrency,
				budget: {
					budgetBytes: figure.budgetBytes,
					requestedWorkers: figure.requestedWorkers
				}
			};
		},
		fitCount: () => searchFitCount(spec),
		work: () => {
			const { work, finalOptions } = searchWork(spec, context);
			return work + extraWork(finalOptions);
		}
	};
}

/** Fields shared by every search the estimator builds a planner input for. */
interface PlannerFields {
	readonly algorithm: string;
	readonly pipelineEstimator: unknown;
	readonly searchSpace: unknown;
	readonly baseOptions: unknown;
	readonly scoring: unknown;
	readonly trialMetrics: unknown;
	readonly thresholdTuning: unknown;
	readonly classLabels: unknown;
	readonly maxWorkers: unknown;
	readonly memoryBudgetBytes: unknown;
}

function plannerRequest(
	fields: PlannerFields,
	strategy: Strategy,
	counts: {
		readonly rows: number;
		readonly trainingSampleCount: number;
		readonly validationSampleCount: number;
		readonly featureCount: number;
		readonly targetCount: number;
	}
): TuningMemoryRequest {
	return {
		targetAlgorithm: fields.algorithm,
		pipelineEstimator: fields.pipelineEstimator,
		trainingSampleCount: counts.trainingSampleCount,
		validationSampleCount: counts.validationSampleCount,
		searchSpace: fields.searchSpace,
		baseOptions: fields.baseOptions,
		scoring: fields.scoring,
		trialMetrics: fields.trialMetrics,
		thresholdTuning: fields.thresholdTuning,
		strategy,
		classLabels: fields.classLabels,
		maxWorkers: fields.maxWorkers,
		memoryBudgetBytes: fields.memoryBudgetBytes,
		data: {
			sampleCount: counts.rows,
			featureCount: counts.featureCount,
			targetCount: counts.targetCount
		}
	} as unknown as TuningMemoryRequest;
}

/** Validate caller-supplied inner-fold assignments and return their fold sizes. */
function innerFoldSizesOf(
	assignments: unknown,
	foldsValue: unknown,
	rows: number
): { readonly count: number; readonly sizes: readonly number[] } {
	if (!(assignments instanceof Uint32Array))
		throw invalid('innerFoldAssignments must be a Uint32Array.');
	if (foldsValue === undefined) throw invalid('innerFoldAssignments requires innerFoldCount.');
	const folds = foldCount(foldsValue, 'innerFoldCount');
	if (assignments.length !== rows)
		throw invalid('innerFoldAssignments must have one entry per training row.');
	if (assignments.some((fold) => fold >= folds))
		throw invalid('innerFoldAssignments entries must be below innerFoldCount.');
	const sizes = tallyFoldSizes(assignments, folds);
	if (sizes.some((size) => size === 0))
		throw invalid('innerFoldAssignments leaves a fold empty.');
	return { count: folds, sizes };
}

function foldRowsOf(total: number, sizes: readonly number[]): FoldRows[] {
	return sizes.map((size) => ({ fitRows: total - size, scoreRows: size }));
}

/** Spec of a `tune` request or a tuning `train` request. */
function tuningSpec(
	request: Loose,
	fields: PlannerFields,
	data: DataCounts,
	rows: {
		readonly trainingSampleCount: number;
		readonly validationSampleCount: number;
		readonly plannerRows: number;
		readonly assignments: unknown;
		readonly innerFoldCount: unknown;
		readonly assignmentRows: number;
	},
	context: Context
): SearchSpec {
	const strategy = strategyOf(request.strategy);
	const algorithm = fields.algorithm;
	const model = modelOf(context, algorithm);
	const encoded = encodedWidth(request.preprocessing, data.featureCount);
	const inner =
		rows.assignments === undefined
			? null
			: innerFoldSizesOf(rows.assignments, rows.innerFoldCount, rows.assignmentRows);
	const memoryRequest = plannerRequest(fields, strategy, {
		rows: rows.plannerRows,
		trainingSampleCount: rows.trainingSampleCount,
		validationSampleCount: inner ? 0 : rows.validationSampleCount,
		featureCount: data.featureCount,
		targetCount: data.targetCount
	});
	const declared =
		declaredLabelCount({
			classLabels: fields.classLabels,
			pipelineEstimator: fields.pipelineEstimator
		}) ?? context.classCounts?.length;
	return {
		request: memoryRequest,
		algorithm,
		model,
		baseOptions: costOptionsOf(request, true),
		searchSpace: fields.searchSpace,
		strategy,
		sampleCount: rows.trainingSampleCount,
		folds: inner
			? foldRowsOf(rows.trainingSampleCount, inner.sizes)
			: [{ fitRows: rows.trainingSampleCount, scoreRows: rows.validationSampleCount }],
		finalizeRows: inner ? rows.trainingSampleCount : null,
		innerFolds: inner,
		plannerRows: rows.plannerRows,
		encoded,
		sourceFeatureCount: data.featureCount,
		preprocessing: request.preprocessing !== undefined,
		targetCount: data.targetCount,
		classCount: declared ?? 2
	};
}

function plannerFieldsOf(request: Loose, algorithm: unknown): PlannerFields {
	if (typeof algorithm !== 'string') throw invalid('the request algorithm must be a string.');
	return {
		algorithm,
		pipelineEstimator: request.pipelineEstimator,
		searchSpace: request.searchSpace ?? {},
		baseOptions: request.baseOptions,
		scoring: request.scoring,
		trialMetrics: request.trialMetrics,
		thresholdTuning: request.thresholdTuning,
		classLabels: request.classLabels,
		maxWorkers: request.maxWorkers,
		memoryBudgetBytes: request.memoryBudgetBytes
	};
}

function planTune(request: Loose, context: Context): EstimatePlan {
	const training = asObject(request.trainingData, 'trainingData');
	const data = dataCounts(training, 'trainingData');
	const crossValidated = request.innerFoldAssignments !== undefined;
	let validationRows = 0;
	let plannerRows = data.sampleCount;
	if (!crossValidated) {
		const validation = asObject(request.validationData, 'validationData');
		validationRows = count(validation.sampleCount, 'validationData.sampleCount');
		plannerRows = data.sampleCount + validationRows;
	}
	const spec = tuningSpec(
		request,
		plannerFieldsOf(request, request.algorithm),
		data,
		{
			trainingSampleCount: data.sampleCount,
			validationSampleCount: validationRows,
			plannerRows,
			assignments: request.innerFoldAssignments,
			innerFoldCount: request.innerFoldCount,
			assignmentRows: data.sampleCount
		},
		context
	);
	return {
		family: spec.model.family,
		budgeted: true,
		preprocessing: spec.preprocessing,
		memoryBound: spec.encoded.exact ? 'exact' : 'upper-bound',
		stages: [searchStage('search', undefined, spec, context, () => 0)]
	};
}

function planTuningTrain(request: Loose, context: Context): EstimatePlan {
	const data = dataCounts(asObject(request.data, 'data'), 'data');
	const trainingSampleCount = count(request.trainingSampleCount, 'trainingSampleCount');
	const validationSampleCount = count(request.validationSampleCount, 'validationSampleCount');
	const crossValidated = request.innerFoldAssignments !== undefined;
	if (!crossValidated && trainingSampleCount + validationSampleCount !== data.sampleCount)
		throw invalid('data.sampleCount must equal trainingSampleCount + validationSampleCount.');
	const spec = tuningSpec(
		request,
		plannerFieldsOf(request, request.targetAlgorithm),
		data,
		{
			trainingSampleCount,
			validationSampleCount,
			plannerRows: data.sampleCount,
			assignments: request.innerFoldAssignments,
			innerFoldCount: request.innerFoldCount,
			assignmentRows: data.sampleCount
		},
		context
	);
	return {
		family: spec.model.family,
		budgeted: true,
		preprocessing: spec.preprocessing,
		memoryBound: spec.encoded.exact ? 'exact' : 'upper-bound',
		stages: [searchStage('search', undefined, spec, context, () => 0)]
	};
}

/** Rows and class axis shared by the advisory kinds. */
interface AdvisoryFit {
	readonly algorithm: string;
	readonly model: TrainingCostModel;
	readonly data: DataCounts;
	readonly encoded: EncodedWidth;
	readonly preprocessing: boolean;
	readonly baseOptions: Loose | undefined;
	readonly pipelineEstimator: Loose | undefined;
	readonly classLabels: unknown;
	readonly scoring: unknown;
	readonly costOptions: CostOptions;
	readonly classCount: number;
}

function advisoryFit(request: Loose, context: Context): AdvisoryFit {
	const algorithm = request.algorithm;
	const model = modelOf(context, algorithm);
	const data = dataCounts(asObject(request.data, 'data'), 'data');
	const pipeline = algorithm === 'pca-pipeline';
	return {
		algorithm: algorithm as string,
		model,
		data,
		encoded: encodedWidth(request.preprocessing, data.featureCount),
		preprocessing: request.preprocessing !== undefined,
		baseOptions: (pipeline ? { pcaOptions: request.pcaOptions } : request.options) as
			Loose | undefined,
		pipelineEstimator: (pipeline ? request.estimator : undefined) as Loose | undefined,
		classLabels: request.classLabels,
		scoring: request.scoring,
		costOptions: costOptionsOf(request, false),
		classCount: declaredLabelCount(request) ?? context.classCounts?.length ?? 2
	};
}

/**
 * Advisory peak bytes of one fit: candidate state, the materialised dataset, a partition copy
 * and evaluation scratch, each in the planner's own term form.
 */
function advisoryPeak(
	fit: AdvisoryFit,
	context: Context,
	rows: {
		readonly materialised: number;
		readonly fitRows: number;
		readonly scoreRows: number;
		readonly partition: boolean;
		readonly trainValidationRows: number;
	}
): number {
	const { data, encoded } = fit;
	const bytes = Float64Array.BYTES_PER_ELEMENT;
	const datasetBytes =
		rows.materialised * (encoded.width + data.targetCount) * bytes +
		(fit.preprocessing ? rows.materialised * data.featureCount * bytes : 0);
	const partitionBytes = rows.partition ? datasetBytes : 0;
	const candidate = {
		targetAlgorithm: fit.algorithm,
		pipelineEstimator: fit.pipelineEstimator,
		baseOptions: fit.baseOptions,
		searchSpace: {},
		strategy: { kind: 'random-search', nTrials: 1 },
		classLabels: fit.classLabels,
		scoring: fit.scoring ?? 'r2',
		trainingSampleCount: rows.fitRows,
		validationSampleCount: rows.trainValidationRows,
		data: {
			sampleCount: rows.fitRows,
			featureCount: encoded.width,
			targetCount: data.targetCount
		}
	} as unknown as TuningMemoryRequest;
	const workers = fit.algorithm.startsWith('support-vector')
		? 1
		: workerSlotCount(rows.fitRows, 4, context.environment.tuning);
	const candidateBytes = computeCandidateMemory(candidate, workers);
	const labels =
		candidate.classLabels ??
		(candidate.pipelineEstimator as { classLabels?: readonly unknown[] } | undefined)
			?.classLabels;
	const multiLabel = resolveTuningMultiLabel(candidate);
	const classification = multiLabel || !!labels?.length;
	const scratch = evaluationScratchBytes({
		classification,
		width: classification
			? (labels?.length ?? data.targetCount)
			: Math.max(1, data.targetCount),
		targetCount: data.targetCount,
		scoring: canonicalScoring(candidate.scoring),
		trialMetrics: false,
		thresholdTuning: false,
		nEval: rows.scoreRows,
		reportBytes: 0
	});
	const peak = candidateBytes + datasetBytes + partitionBytes + scratch;
	if (![candidateBytes, datasetBytes, partitionBytes, scratch, peak].every(Number.isSafeInteger))
		throw new TrainingError('wasm-out-of-memory', MEMORY_RANGE_MESSAGE);
	return peak;
}

function advisoryMemory(peak: number): StageMemory {
	return { peak, planned: peak, concurrency: 1 };
}

function fitWorkAt(fit: AdvisoryFit, context: Context, rows: number): number {
	return fit.model.fitWork(
		shapeOf(rows, fit.encoded.width, fit.data.targetCount, fit.classCount),
		fit.costOptions,
		context.lookup
	);
}

function predictWorkAt(fit: AdvisoryFit, context: Context, rows: number, scored: number): number {
	return (
		fit.model.predictWorkPerRow(
			shapeOf(rows, fit.encoded.width, fit.data.targetCount, fit.classCount),
			fit.costOptions,
			context.lookup
		) * scored
	);
}

function planTrain(request: Loose, context: Context): EstimatePlan {
	if (request.algorithm === 'hyperparameter-tuning') return planTuningTrain(request, context);
	const fit = advisoryFit(request, context);
	const validationData =
		request.validation === undefined
			? undefined
			: dataCounts(
					asObject(asObject(request.validation, 'validation').data, 'validation.data'),
					'validation.data'
				);
	const validationRows = validationData?.sampleCount ?? 0;
	const rows = fit.data.sampleCount;
	return {
		family: fit.model.family,
		budgeted: false,
		preprocessing: fit.preprocessing,
		memoryBound: fit.encoded.exact ? 'exact' : 'upper-bound',
		stages: [
			{
				kind: 'fit',
				sampleCount: rows,
				memory: () =>
					advisoryMemory(
						advisoryPeak(fit, context, {
							materialised: rows + validationRows,
							fitRows: rows,
							scoreRows: validationRows,
							partition: false,
							trainValidationRows: validationRows
						})
					),
				fitCount: () => modelFitsPerEstimatorFit(fit.model, fit.costOptions),
				work: () =>
					fitWorkAt(fit, context, rows) +
					predictWorkAt(fit, context, rows, validationRows)
			}
		]
	};
}

function partitionObject(value: unknown, kind: string): Loose | undefined {
	if (value === undefined) return undefined;
	const plan = asObject(value, 'partitions');
	if (plan.kind !== kind) throw invalid(`partitions must be a ${kind} partition plan.`);
	return plan;
}

function planCrossValidate(request: Loose, context: Context): EstimatePlan {
	const fit = advisoryFit(request, context);
	const rows = fit.data.sampleCount;
	const plan = partitionObject(request.partitions, 'k-fold');
	let folds: number;
	let sizes: readonly number[] | null;
	if (plan) {
		folds = foldCount(plan.folds, 'partitions.folds');
		if (request.folds !== undefined && request.folds !== folds)
			throw invalid('folds does not match the partition plan.');
		if (plan.sampleCount !== rows)
			throw invalid('partitions.sampleCount must equal data.sampleCount.');
		sizes = innerFoldSizesOf(plan.assignments, folds, rows).sizes;
	} else {
		folds = foldCount(request.folds, 'folds');
		const classifier = isClassifier(fit.algorithm as NestedCVAlgorithm);
		if (classifier) {
			checkClassCounts(context.classCounts, rows, declaredLabelCount(request));
			sizes = context.classCounts ? foldSizes(context.classCounts, folds) : null;
		} else sizes = foldSizes([rows], folds);
	}
	const refit = request.refit === true;
	const known = sizes !== null;
	const per: readonly FoldRows[] =
		sizes !== null
			? foldRowsOf(rows, sizes)
			: [{ fitRows: rows, scoreRows: Math.max(0, rows - (folds - 1)) }];
	const stages: StageSpec[] = [
		{
			kind: 'folds',
			sampleCount: per.reduce((maximum, fold) => Math.max(maximum, fold.fitRows), 0),
			memory: () =>
				advisoryMemory(
					per.reduce(
						(maximum, fold) =>
							Math.max(
								maximum,
								advisoryPeak(fit, context, {
									materialised: rows,
									fitRows: fold.fitRows,
									scoreRows: fold.scoreRows,
									partition: true,
									trainValidationRows: 0
								})
							),
						0
					)
				),
			fitCount: () => folds * modelFitsPerEstimatorFit(fit.model, fit.costOptions),
			work: () =>
				known
					? per.reduce(
							(total, fold) =>
								total +
								fitWorkAt(fit, context, fold.fitRows) +
								predictWorkAt(fit, context, fold.fitRows, fold.scoreRows),
							0
						)
					: folds * fitWorkAt(fit, context, rows) +
						predictWorkAt(fit, context, rows, rows)
		}
	];
	if (refit)
		stages.push({
			kind: 'refit',
			sampleCount: rows,
			memory: () =>
				advisoryMemory(
					advisoryPeak(fit, context, {
						materialised: rows,
						fitRows: rows,
						scoreRows: 0,
						partition: true,
						trainValidationRows: 0
					})
				),
			fitCount: () => modelFitsPerEstimatorFit(fit.model, fit.costOptions),
			work: () => fitWorkAt(fit, context, rows)
		});
	return {
		family: fit.model.family,
		budgeted: false,
		preprocessing: fit.preprocessing,
		memoryBound: fit.encoded.exact && known ? 'exact' : 'upper-bound',
		stages
	};
}

function planHoldout(request: Loose, context: Context): EstimatePlan {
	const fit = advisoryFit(request, context);
	const rows = fit.data.sampleCount;
	const plan = partitionObject(request.partitions, 'holdout');
	let testRows: number;
	if (plan) {
		if (plan.sampleCount !== rows)
			throw invalid('partitions.sampleCount must equal data.sampleCount.');
		if (!(plan.validationIndices instanceof Uint32Array))
			throw invalid('partitions.validationIndices must be a Uint32Array.');
		testRows = plan.validationIndices.length;
	} else {
		const ratio = request.testRatio;
		if (typeof ratio !== 'number' || !Number.isFinite(ratio) || !(ratio > 0 && ratio < 1))
			throw invalid('testRatio must be finite and between 0 and 1.');
		testRows = holdoutSizes(rows, ratio).testRows;
	}
	checkClassCounts(context.classCounts, rows, declaredLabelCount(request));
	const trainRows = rows - testRows;
	return {
		family: fit.model.family,
		budgeted: false,
		preprocessing: fit.preprocessing,
		memoryBound: fit.encoded.exact ? 'exact' : 'upper-bound',
		stages: [
			{
				kind: 'fit',
				sampleCount: trainRows,
				memory: () =>
					advisoryMemory(
						advisoryPeak(fit, context, {
							materialised: rows,
							fitRows: trainRows,
							scoreRows: testRows,
							partition: true,
							trainValidationRows: 0
						})
					),
				fitCount: () => modelFitsPerEstimatorFit(fit.model, fit.costOptions),
				work: () =>
					fitWorkAt(fit, context, trainRows) +
					predictWorkAt(fit, context, trainRows, testRows)
			}
		]
	};
}

/** Search shapes of a nested run taken from a caller-supplied partition plan. */
function nestedPlanShapes(
	plan: Loose,
	rows: number,
	refit: boolean
): {
	readonly outerFolds: number;
	readonly innerFolds: number;
	readonly outer: readonly { sampleCount: number; innerFoldSizes: readonly number[] }[];
	readonly refit?: { sampleCount: number; innerFoldSizes: readonly number[] };
} {
	const outerFolds = foldCount(plan.outerFolds, 'partitions.outerFolds');
	const innerFolds = foldCount(plan.innerFolds, 'partitions.innerFolds');
	if (plan.sampleCount !== rows) throw invalid('partitions.sampleCount must equal sampleCount.');
	const outerSizes = innerFoldSizesOf(plan.outerAssignments, outerFolds, rows).sizes;
	const inner = plan.innerAssignments;
	if (!Array.isArray(inner) || inner.length !== outerFolds)
		throw invalid('partitions.innerAssignments must have one entry per outer fold.');
	const outer = outerSizes.map((size, fold) => {
		const sampleCount = rows - size;
		return {
			sampleCount,
			innerFoldSizes: innerFoldSizesOf(inner[fold], innerFolds, sampleCount).sizes
		};
	});
	if (!refit) return { outerFolds, innerFolds, outer };
	return {
		outerFolds,
		innerFolds,
		outer,
		refit: {
			sampleCount: rows,
			innerFoldSizes: innerFoldSizesOf(plan.refitAssignments, innerFolds, rows).sizes
		}
	};
}

function planNested(request: Loose, context: Context): EstimatePlan {
	const algorithm = request.algorithm;
	const model = modelOf(context, algorithm);
	const source = request.data === undefined ? request : asObject(request.data, 'data');
	const data = dataCounts(source, request.data === undefined ? 'request' : 'data');
	const rows = data.sampleCount;
	const strategy = strategyOf(request.strategy);
	const refit = request.refit === true;
	const plan = partitionObject(request.partitions, 'nested');
	const pipelineEstimator = request.pipelineEstimator as Loose | undefined;
	const classifier = isClassifier(
		algorithm as NestedCVAlgorithm,
		pipelineEstimator?.algorithm as string | undefined
	);
	const multiLabel = resolveTuningMultiLabel({
		targetAlgorithm: algorithm as string,
		baseOptions: request.baseOptions,
		searchSpace: request.searchSpace ?? {},
		pipelineEstimator: pipelineEstimator as { algorithm: string; options?: unknown } | undefined
	});
	const declared = declaredLabelCount(request);
	let classLabels: readonly number[] | undefined;
	let groups: readonly number[] | 'unknown' = [rows];
	if (multiLabel) {
		classLabels = Array.from({ length: data.targetCount }, (_, index) => index);
		groups = 'unknown';
	} else if (classifier) {
		const counts = context.classCounts;
		if (declared === undefined && counts === undefined)
			throw invalid('nested classification needs classLabels or options.classCounts.');
		checkClassCounts(counts, rows, declared);
		if (declared === undefined && counts!.length === 0)
			throw invalid('nested classification needs classLabels or options.classCounts.');
		if (declared === undefined && counts![counts!.length - 1] === 0)
			throw invalid(
				'the last classCounts entry must be positive when classLabels is not declared.'
			);
		classLabels = Array.from({ length: declared ?? counts!.length }, (_, index) => index);
		groups = counts ?? 'unknown';
	}
	const shapes = plan
		? nestedPlanShapes(plan, rows, refit)
		: (() => {
				const outerFolds = foldCount(request.outerFolds, 'outerFolds');
				const innerFolds = foldCount(request.innerFolds, 'innerFolds');
				return {
					outerFolds,
					innerFolds,
					...nestedSearchShapes(rows, outerFolds, innerFolds, refit, groups)
				};
			})();
	if (plan && (request.outerFolds !== undefined || request.innerFolds !== undefined)) {
		if (request.outerFolds !== undefined && request.outerFolds !== shapes.outerFolds)
			throw invalid('outerFolds does not match the partition plan.');
		if (request.innerFolds !== undefined && request.innerFolds !== shapes.innerFolds)
			throw invalid('innerFolds does not match the partition plan.');
	}
	const encoded = encodedWidth(request.preprocessing, data.featureCount);
	const fields: PlannerFields = {
		algorithm: algorithm as string,
		pipelineEstimator:
			algorithm === 'pca-pipeline' && pipelineEstimator
				? { ...pipelineEstimator, ...(classLabels ? { classLabels } : {}) }
				: undefined,
		searchSpace: request.searchSpace ?? {},
		baseOptions: request.baseOptions,
		scoring: request.scoring,
		trialMetrics: undefined,
		thresholdTuning: request.thresholdTuning,
		classLabels,
		maxWorkers: request.maxWorkers,
		memoryBudgetBytes: request.memoryBudgetBytes
	};
	const specFor = (shape: {
		readonly sampleCount: number;
		readonly innerFoldSizes: readonly number[];
	}): SearchSpec => ({
		request: plannerRequest(fields, strategy, {
			rows: shape.sampleCount,
			trainingSampleCount: shape.sampleCount,
			validationSampleCount: 0,
			featureCount: data.featureCount,
			targetCount: data.targetCount
		}),
		algorithm: algorithm as string,
		model,
		baseOptions: costOptionsOf(
			{ ...request, targetAlgorithm: algorithm, pipelineEstimator },
			true
		),
		searchSpace: fields.searchSpace,
		strategy,
		sampleCount: shape.sampleCount,
		folds: foldRowsOf(shape.sampleCount, shape.innerFoldSizes),
		finalizeRows: shape.sampleCount,
		innerFolds: { count: shapes.innerFolds, sizes: shape.innerFoldSizes },
		plannerRows: shape.sampleCount,
		encoded,
		sourceFeatureCount: data.featureCount,
		preprocessing: request.preprocessing !== undefined,
		targetCount: data.targetCount,
		classCount: declared ?? context.classCounts?.length ?? 2
	});
	const stages: StageSpec[] = shapes.outer.map((shape, fold) => {
		const spec = specFor(shape);
		// Each outer validation fold is scored once by the search's winner.
		const scored =
			groups === 'unknown' ? Math.ceil(rows / shapes.outerFolds) : rows - shape.sampleCount;
		return searchStage(
			'search',
			fold,
			spec,
			context,
			(finalOptions) =>
				spec.model.predictWorkPerRow(
					shapeOf(shape.sampleCount, encoded.width, data.targetCount, spec.classCount),
					finalOptions,
					context.lookup
				) * scored
		);
	});
	if (shapes.refit)
		stages.push(
			searchStage('refit-search', undefined, specFor(shapes.refit), context, () => 0)
		);
	return {
		family: model.family,
		budgeted: true,
		preprocessing: request.preprocessing !== undefined,
		memoryBound: encoded.exact && groups !== 'unknown' ? 'exact' : 'upper-bound',
		stages
	};
}

/** Internal entry point with an injectable cost-table lookup (tests register compositions). @internal */
export function estimateWithCostModels(
	input: { readonly kind: string; readonly request: object },
	options: TrainingCostEstimateOptions | undefined,
	lookup: CostLookup
): TrainingCostEstimate {
	const tagged = asObject(input, 'input');
	const request = asObject(tagged.request, 'request');
	const given = options === undefined ? {} : asObject(options, 'options');
	const context: Context = {
		environment: resolveEnvironment(given),
		lookup,
		classCounts: readClassCounts(given)
	};
	let plan: EstimatePlan;
	switch (tagged.kind) {
		case 'train':
			plan = planTrain(request, context);
			break;
		case 'cross-validate':
			plan = planCrossValidate(request, context);
			break;
		case 'holdout':
			plan = planHoldout(request, context);
			break;
		case 'tune':
			plan = planTune(request, context);
			break;
		case 'nested':
			plan = planNested(request, context);
			break;
		default:
			throw invalid('kind must be train, cross-validate, holdout, tune or nested.');
	}
	if (plan.preprocessing && !context.environment.sharedMemory)
		throw new TrainingError('environment-not-supported', PREPROCESSING_ENVIRONMENT_MESSAGE);
	// Overflow order: every memory figure (rules (a), (b)), then the fit count (c), then work.
	const memories = plan.stages.map((stage) => stage.memory());
	const fits = plan.stages.map((stage) => stage.fitCount());
	const totalFits = fits.reduce((sum, value) => sum + value, 0);
	if (![...fits, totalFits].every(Number.isSafeInteger)) throw invalid(FIT_RANGE_MESSAGE);
	const works = plan.stages.map((stage) => stage.work());
	const totalWork = works.reduce((sum, value) => sum + value, 0);
	if (![...works, totalWork].every((value) => Number.isFinite(value) && value >= 0))
		throw invalid(WORK_MESSAGE);
	const budget = memories.find((memory) => memory.budget !== undefined)?.budget;
	const stages: TrainingCostStage[] = plan.stages.map((stage, index) => ({
		kind: stage.kind,
		...(stage.outerFold === undefined ? {} : { outerFold: stage.outerFold }),
		sampleCount: stage.sampleCount,
		fitCount: fits[index]!,
		peakMemoryBytes: memories[index]!.peak,
		plannedMemoryBytes: memories[index]!.planned,
		concurrentEvaluations: memories[index]!.concurrency,
		workCost: works[index]!
	}));
	return {
		fitCount: totalFits,
		peakMemoryBytes: Math.max(...memories.map((memory) => memory.peak)),
		plannedMemoryBytes: Math.max(...memories.map((memory) => memory.planned)),
		memoryBound: plan.memoryBound,
		memoryBasis: plan.budgeted ? 'budget-check' : 'advisory',
		memoryBudgetBytes: budget?.budgetBytes ?? null,
		exceedsBudget: memories.some(
			(memory) => memory.budget !== undefined && memory.peak > memory.budget.budgetBytes
		),
		workCost: totalWork,
		workCostFamily: plan.family,
		maxWorkers: budget?.requestedWorkers ?? null,
		concurrentEvaluations: Math.max(...memories.map((memory) => memory.concurrency)),
		environment: {
			hardwareConcurrency: context.environment.tuning.hardwareConcurrency,
			deviceMemoryGiB: context.environment.tuning.deviceMemoryGiB,
			sharedMemory: context.environment.sharedMemory
		},
		stages
	};
}

/**
 * Estimate the fits, memory and work of a request before running it. The estimate reads counts
 * and request fields only: it never loads rows, starts a worker, takes a lock or touches storage.
 *
 * `fitCount` is the scheduled number of model fits (an upper bound that a run attains when no
 * fit fails). `peakMemoryBytes` of a tuning or nested run is exactly the value the memory budget
 * check compares; for `train`, `crossValidate` and `holdoutValidate` it is an advisory figure.
 * `workCost` is unitless and worst-case, comparable only within one model family.
 *
 * @param input - The entry point (`kind`) and the request passed to it.
 * @param options - Optional class counts and device values to estimate for.
 * @returns A fresh plain object with the totals and the per-stage plan.
 * @throws {TrainingError} `invalid-request` for a request or option this function reads and
 * cannot use, `environment-not-supported` when `preprocessing` is set but shared memory is
 * unavailable, and `wasm-out-of-memory` when a memory figure exceeds the safe integer range.
 * @example
 * ```ts
 * const estimate = estimateTrainingCost({ kind: 'cross-validate', request: crossValidationRequest });
 * if (estimate.peakMemoryBytes > 512 * 2 ** 20) console.warn('Large run', estimate.fitCount);
 * ```
 */
export function estimateTrainingCost(
	input: TrainCostEstimateInput,
	options?: TrainingCostEstimateOptions
): TrainingCostEstimate;
export function estimateTrainingCost<A extends CrossValidationAlgorithm>(
	input: CrossValidationCostEstimateInput<A>,
	options?: TrainingCostEstimateOptions
): TrainingCostEstimate;
export function estimateTrainingCost<A extends NestedCVClassifier>(
	input: HoldoutCostEstimateInput<A>,
	options?: TrainingCostEstimateOptions
): TrainingCostEstimate;
export function estimateTrainingCost<A extends TuningAlgorithm>(
	input: TuningCostEstimateInput<A>,
	options?: TrainingCostEstimateOptions
): TrainingCostEstimate;
export function estimateTrainingCost<A extends NestedCVAlgorithm>(
	input: NestedCostEstimateInput<A>,
	options?: TrainingCostEstimateOptions
): TrainingCostEstimate;
export function estimateTrainingCost(
	input: TrainingCostEstimateInput,
	options?: TrainingCostEstimateOptions
): TrainingCostEstimate;
export function estimateTrainingCost(
	input: { readonly kind: string; readonly request: object },
	options?: TrainingCostEstimateOptions
): TrainingCostEstimate {
	return estimateWithCostModels(input, options, lookupCostModel);
}
