import { countCategoricalFeatures, polynomialFeatureEstimate } from './tuning-memory';
import type { TrainingAlgorithm } from './types';

/**
 * Per-family work-cost table for `estimateTrainingCost`. The figures are unitless, worst-case
 * orders of magnitude (iteration limits, balanced-depth trees), comparable only between
 * configurations of one model family. This module reads no rows and must not import orchestrator
 * code.
 *
 * Extension point: a meta-estimator registers a {@link TrainingCostModel} whose `fitWork` and
 * `predictWorkPerRow` call `lookup(baseAlgorithm)` at each sub-fit's own rows, sets
 * `fitsPerEstimatorFit` only when each sub-model is dispatched as its own orchestrator fit, and
 * reports the number of sub-models one fit trains through `subModelsPerFit`. The estimator never
 * multiplies `fitWork` by `subModelsPerFit`; the entry's own formulas use it.
 */

/** Algorithms that have a cost entry. */
export type CostAlgorithm = Exclude<TrainingAlgorithm, 'hyperparameter-tuning'>;

/** Rows and widths one fit sees. */
export interface CostShape {
	/** Rows the fit trains on (`n`). */
	readonly rows: number;
	/** Delivered feature width (`p`): the encoded width upper bound when preprocessing is set. */
	readonly width: number;
	/** Target columns per row. */
	readonly targetCount: number;
	/**
	 * Classes (`K`): the declared label count, else the supplied class-count length, else 2. It
	 * feeds work only, never a memory width.
	 */
	readonly classCount: number;
}

/** Fixed estimator options of one fit (`options`, or an evaluation's merged `baseOptions`). */
export type CostOptions = Readonly<Record<string, unknown>>;

/** Resolve the entry of another algorithm, or a registered composition. */
export type CostLookup = (algorithm: string) => TrainingCostModel;

/** Work model of one algorithm. */
export interface TrainingCostModel {
	/** Model family ID from the model inventory; work is comparable only within one family. */
	readonly family: string;
	/** Work of one fit (see the per-algorithm notes in the table below). */
	readonly fitWork: (shape: CostShape, options: CostOptions, lookup: CostLookup) => number;
	/** Work to predict one row. */
	readonly predictWorkPerRow: (
		shape: CostShape,
		options: CostOptions,
		lookup: CostLookup
	) => number;
	/**
	 * Orchestrator fits per estimator fit (default 1). Multiplies `fitCount` only when a
	 * meta-estimator dispatches each sub-model as its own orchestrator fit.
	 */
	readonly fitsPerEstimatorFit?: (options: CostOptions) => number;
	/** Sub-models one fit trains (default 1); used by the entry's own formulas only. */
	readonly subModelsPerFit?: (options: CostOptions, shape: CostShape) => number;
}

/** Orchestrator fits per estimator fit of `model`. @internal */
export function fitsPerEstimatorFit(model: TrainingCostModel, options: CostOptions): number {
	return model.fitsPerEstimatorFit?.(options) ?? 1;
}

/** Sub-models one fit of `model` trains. @internal */
export function subModelsPerFit(
	model: TrainingCostModel,
	options: CostOptions,
	shape: CostShape
): number {
	return model.subModelsPerFit?.(options, shape) ?? 1;
}

function positive(value: unknown, fallback: number): number {
	return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : fallback;
}

function log2Rows(rows: number): number {
	return Math.ceil(Math.log2(rows + 1));
}

// Iteration defaults repeat the engine's literals (there are no shared constants to import).
/** `request.options?.maxIter ?? request.options?.maxIterations ?? 1000` (training-engine `trainLinear`). */
function linearIterations(options: CostOptions): number {
	return positive(options.maxIter ?? options.maxIterations, 1000);
}
/** `request.options?.nIterations ?? request.options?.maxIter ?? 1000` (training-engine `trainLogistic`). */
function logisticIterations(options: CostOptions): number {
	return positive(options.nIterations ?? options.maxIter, 1000);
}
/** `request.options?.maxIter ?? 200` (training-engine `trainMlp`). `earlyStopping` never raises the bound. */
function mlpIterations(options: CostOptions): number {
	return positive(options.maxIter, 200);
}
/** `request.options.maxIterations ?? 300` (training-engine `trainKMeans`). */
function kMeansIterations(options: CostOptions): number {
	return positive(options.maxIterations, 300);
}
/** `request.options?.hiddenLayerSizes ?? [100]` (training-engine `trainMlp`). */
const DEFAULT_HIDDEN_LAYERS: readonly number[] = [100];
/** `nClusters ?? 8` (memory estimator and `KMeansOptions`). */
const DEFAULT_CLUSTERS = 8;

function olsWork(rows: number, width: number): number {
	return rows * width * width + width * width * width;
}

/** Width a linear or polynomial fit works at: the polynomial expansion for polynomial regression. */
function polynomialWidth(shape: CostShape, options: CostOptions): number {
	const expanded = polynomialFeatureEstimate(
		shape.width,
		positive(options.degree, 2),
		options.interactionOnly === true,
		options.includeBias === true
	);
	return Number.isFinite(expanded) ? Math.max(1, expanded) : Number.MAX_VALUE;
}

function linearFitWork(rows: number, width: number, options: CostOptions): number {
	const solver = options.solver ?? 'ols';
	return solver === 'ols' ? olsWork(rows, width) : rows * width * linearIterations(options);
}

function logisticSubModels(options: CostOptions, shape: CostShape): number {
	if (options.multiLabel === true) return Math.max(1, shape.targetCount);
	return shape.classCount <= 2 ? 1 : shape.classCount;
}

function mlpParameterCount(shape: CostShape, options: CostOptions, classifier: boolean): number {
	const hiddenOption = options.hiddenLayerSizes;
	const hidden = (
		typeof hiddenOption === 'number'
			? [hiddenOption]
			: Array.isArray(hiddenOption) && hiddenOption.length > 0
				? (hiddenOption as number[])
				: DEFAULT_HIDDEN_LAYERS
	).map((size) => positive(size, 100));
	const output = classifier
		? shape.classCount === 2
			? 1
			: Math.max(2, shape.classCount)
		: Math.max(1, shape.targetCount);
	const sizes = [shape.width, ...hidden, output];
	let parameters = 0;
	for (let index = 0; index < sizes.length - 1; index += 1)
		parameters += sizes[index]! * sizes[index + 1]! + sizes[index + 1]!;
	return parameters;
}

function treeDepth(shape: CostShape, options: CostOptions): number {
	let depth = positive(options.maxDepth, log2Rows(shape.rows));
	// A leaf budget bounds best-first growth to `maxLeafNodes - 1` splits along any path.
	if (typeof options.maxLeafNodes === 'number' && options.maxLeafNodes >= 2)
		depth = Math.min(depth, options.maxLeafNodes - 1);
	return Math.max(1, depth);
}

function treeNodeBound(shape: CostShape, options: CostOptions): number {
	if (typeof options.maxLeafNodes === 'number' && options.maxLeafNodes >= 2)
		return 2 * options.maxLeafNodes - 1;
	return Math.min(2 * shape.rows - 1, 2 ** Math.min(1000, treeDepth(shape, options) + 1) - 1);
}

function treeFitWork(shape: CostShape, options: CostOptions): number {
	const depth = treeDepth(shape, options);
	let work = shape.rows * shape.width * log2Rows(shape.rows) * depth;
	const nodes = Math.max(1, treeNodeBound(shape, options));
	// Cost-complexity pruning walks the grown tree once per weakest-link step: O(nodes).
	if (typeof options.ccpAlpha === 'number' && options.ccpAlpha > 0) work += nodes;
	// Native categorical splits sort at most 256 levels at every node for each such feature.
	work += nodes * countCategoricalFeatures(options) * 256 * Math.log2(256);
	return work;
}

function pcaComponents(shape: CostShape, options: CostOptions): number {
	return Math.min(
		shape.width,
		shape.rows,
		Math.max(1, Math.floor(positive(options.nComponents, Math.min(shape.rows, shape.width))))
	);
}

function naiveBayes(): Pick<TrainingCostModel, 'family' | 'fitWork' | 'predictWorkPerRow'> {
	return {
		family: 'bayesian',
		fitWork: (shape) => shape.rows * shape.width * Math.max(1, shape.classCount),
		predictWorkPerRow: (shape) => shape.width * Math.max(1, shape.classCount)
	};
}

function kNeighbors(): Pick<TrainingCostModel, 'family' | 'fitWork' | 'predictWorkPerRow'> {
	return {
		family: 'distance-based',
		fitWork: (shape, options) =>
			options.algorithm === 'kd_tree' || options.algorithm === 'ball_tree'
				? shape.rows * shape.width * log2Rows(shape.rows)
				: shape.rows * shape.width,
		predictWorkPerRow: (shape) => shape.rows * shape.width
	};
}

function supportVector(): Pick<TrainingCostModel, 'family' | 'fitWork' | 'predictWorkPerRow'> {
	return {
		family: 'support-vector-machines',
		fitWork: (shape) => shape.rows * shape.rows * shape.width,
		// Support vectors are bounded by the training rows.
		predictWorkPerRow: (shape) => shape.rows * shape.width
	};
}

const pca: TrainingCostModel = {
	family: 'dimensionality-reduction',
	fitWork: (shape) => shape.rows * shape.width * shape.width + shape.width ** 3,
	predictWorkPerRow: (shape, options) => shape.width * pcaComponents(shape, options)
};

/**
 * The cost table. `satisfies` makes `bun run typecheck` fail when an algorithm lacks an entry.
 * Options of a `pca-pipeline` entry are `{ pcaOptions?, estimatorAlgorithm, estimatorOptions? }`.
 */
export const TRAINING_COST_MODELS = {
	'linear-regression': {
		family: 'linear',
		fitWork: (shape, options) => linearFitWork(shape.rows, shape.width, options),
		predictWorkPerRow: (shape) => shape.width
	},
	'polynomial-regression': {
		family: 'linear',
		fitWork: (shape, options) =>
			linearFitWork(shape.rows, polynomialWidth(shape, options), options),
		predictWorkPerRow: (shape, options) => polynomialWidth(shape, options)
	},
	'logistic-regression': {
		family: 'linear',
		fitWork: (shape, options) => {
			const subModels = logisticSubModels(options, shape);
			const iterations = logisticIterations(options);
			const solver = options.solver ?? 'adam';
			const multinomial = options.multiClass === 'multinomial' && shape.classCount > 2;
			if (solver === 'coordinate_descent')
				// One sweep touches every coordinate once per row; multinomial couples the K logits.
				return multinomial
					? shape.rows * shape.classCount * shape.classCount * shape.width * iterations
					: shape.rows * shape.width * subModels * iterations;
			// L-BFGS spends at most 20 objective evaluations per iteration (line search).
			const evaluations = solver === 'lbfgs' ? 20 : 1;
			return shape.rows * shape.width * subModels * iterations * evaluations;
		},
		predictWorkPerRow: (shape, options) => shape.width * logisticSubModels(options, shape),
		subModelsPerFit: logisticSubModels
	},
	'mlp-classifier': {
		family: 'neural-networks',
		fitWork: (shape, options) =>
			shape.rows * mlpParameterCount(shape, options, true) * mlpIterations(options),
		predictWorkPerRow: (shape, options) => mlpParameterCount(shape, options, true)
	},
	'mlp-regressor': {
		family: 'neural-networks',
		fitWork: (shape, options) =>
			shape.rows * mlpParameterCount(shape, options, false) * mlpIterations(options),
		predictWorkPerRow: (shape, options) => mlpParameterCount(shape, options, false)
	},
	'support-vector-classifier': supportVector(),
	'support-vector-regressor': supportVector(),
	'k-neighbors-classifier': kNeighbors(),
	'k-neighbors-regressor': kNeighbors(),
	'decision-tree-classifier': {
		family: 'trees',
		fitWork: treeFitWork,
		predictWorkPerRow: treeDepth
	},
	'decision-tree-regressor': {
		family: 'trees',
		fitWork: treeFitWork,
		predictWorkPerRow: treeDepth
	},
	'gaussian-nb': naiveBayes(),
	'multinomial-nb': naiveBayes(),
	'bernoulli-nb': naiveBayes(),
	'k-means': {
		family: 'clustering',
		fitWork: (shape, options) =>
			shape.rows *
			shape.width *
			positive(options.nClusters, DEFAULT_CLUSTERS) *
			kMeansIterations(options),
		predictWorkPerRow: (shape, options) =>
			shape.width * positive(options.nClusters, DEFAULT_CLUSTERS)
	},
	pca,
	'pca-pipeline': {
		family: 'dimensionality-reduction',
		fitWork: (shape, options, lookup) => {
			const pcaOptions = (options.pcaOptions ?? {}) as CostOptions;
			const components = pcaComponents(shape, pcaOptions);
			const estimator = lookup(String(options.estimatorAlgorithm));
			return (
				pca.fitWork(shape, pcaOptions, lookup) +
				estimator.fitWork(
					{ ...shape, width: components },
					(options.estimatorOptions ?? {}) as CostOptions,
					lookup
				)
			);
		},
		predictWorkPerRow: (shape, options, lookup) => {
			const pcaOptions = (options.pcaOptions ?? {}) as CostOptions;
			const components = pcaComponents(shape, pcaOptions);
			return (
				pca.predictWorkPerRow(shape, pcaOptions, lookup) +
				lookup(String(options.estimatorAlgorithm)).predictWorkPerRow(
					{ ...shape, width: components },
					(options.estimatorOptions ?? {}) as CostOptions,
					lookup
				)
			);
		}
	}
} as const satisfies Record<CostAlgorithm, TrainingCostModel>;

/** Default lookup: the built-in entry of `algorithm`.
 * @param algorithm - Estimator discriminator.
 * @returns The cost entry.
 * @throws {Error} If no entry exists for `algorithm`.
 * @example
 * ```ts
 * const family = lookupCostModel('k-means').family; // 'clustering'
 * ```
 * @internal
 */
export function lookupCostModel(algorithm: string): TrainingCostModel {
	const model = (TRAINING_COST_MODELS as Readonly<Record<string, TrainingCostModel>>)[algorithm];
	if (!model) throw new Error(`No training cost model for ${algorithm}.`);
	return model;
}
