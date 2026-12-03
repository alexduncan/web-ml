import type { TabularPreprocessingOptions } from '../src/training/tabular-preprocessing';
import type { HyperparameterTuningTrainingRequest, TrainingData } from '../src/training/types';

/**
 * Golden fixtures for the tuning memory planner. The requests are built here; the literal
 * expected plans, errors and over-budget figures live in `tuning-memory-golden-expected.ts`
 * and were captured by running `planTuningMemory` before the extraction into
 * `src/training/tuning-memory.ts`. They are never recomputed through `computeTuningMemory`.
 */

/** Metadata-only training data whose rows are never read. */
export function metadataOnly(
	sampleCount: number,
	featureCount: number,
	targetCount: number
): TrainingData {
	return {
		sampleCount,
		featureCount,
		targetCount,
		batches: {
			[Symbol.asyncIterator](): AsyncIterator<never> {
				throw new Error('Golden fixture rows must not be read.');
			}
		}
	};
}

/** Chunk-rule fold assignments: fold `f` holds `floor((f+1)·n/k) − floor(f·n/k)` rows. */
export function chunkFoldAssignments(rows: number, folds: number): Uint32Array {
	const assignments = new Uint32Array(rows);
	for (let fold = 0; fold < folds; fold += 1) {
		const start = Math.floor((fold * rows) / folds);
		const end = Math.floor(((fold + 1) * rows) / folds);
		assignments.fill(fold, start, end);
	}
	return assignments;
}

/** Numeric-only preprocessing over `columns` columns named `c0…`. */
export function numericPreprocessing(columns: number): TabularPreprocessingOptions {
	return {
		columns: Array.from({ length: columns }, (_, index) => ({
			name: `c${index}`,
			kind: 'numeric' as const
		}))
	};
}

export interface GoldenEnvironment {
	/** Stub for `navigator.hardwareConcurrency`; `0` resolves to 2 workers. */
	readonly hardwareConcurrency: number;
	/** Stub for `navigator.deviceMemory`; `'missing'` removes it (128 MiB budget). */
	readonly deviceMemory: number | 'missing';
}

export interface GoldenCase {
	readonly id: string;
	readonly request: HyperparameterTuningTrainingRequest;
	readonly shared: boolean;
	readonly encoded?: { readonly encodedWidth: number; readonly rawBytes: number };
	readonly environment: GoldenEnvironment;
}

const ENV: GoldenEnvironment = { hardwareConcurrency: 8, deviceMemory: 8 };

/** Geometry of the four named fixtures that the estimator tests reuse. */
export const FOLD_DENSE = { rows: 3000, featureCount: 5, targetCount: 1, folds: 3 } as const;
export const HOLDOUT_DENSE = {
	training: 1200,
	validation: 500,
	featureCount: 5,
	targetCount: 1
} as const;

function base(
	overrides: Partial<HyperparameterTuningTrainingRequest> & {
		readonly data: TrainingData;
	}
): HyperparameterTuningTrainingRequest {
	return {
		algorithm: 'hyperparameter-tuning',
		targetAlgorithm: 'linear-regression',
		trainingSampleCount: overrides.data.sampleCount,
		validationSampleCount: 0,
		searchSpace: {},
		scoring: 'r2',
		strategy: { kind: 'random-search', nTrials: 4 },
		maxWorkers: 4,
		...overrides
	} as HyperparameterTuningTrainingRequest;
}

/** `foldDense`: random search, 3 chunk-rule inner folds, no reports. */
export function foldDenseRequest(
	overrides: Partial<HyperparameterTuningTrainingRequest> = {}
): HyperparameterTuningTrainingRequest {
	const { rows, featureCount, targetCount, folds } = FOLD_DENSE;
	return base({
		data: metadataOnly(rows, featureCount, targetCount),
		innerFoldAssignments: chunkFoldAssignments(rows, folds),
		innerFoldCount: folds,
		...overrides
	});
}

/** Holdout request as the client builds it: `data.sampleCount = t + v`, `t ≠ v`. */
export function holdoutRequest(
	training: number,
	validation: number,
	featureCount: number,
	targetCount: number,
	overrides: Partial<HyperparameterTuningTrainingRequest> = {}
): HyperparameterTuningTrainingRequest {
	return base({
		data: metadataOnly(training + validation, featureCount, targetCount),
		trainingSampleCount: training,
		validationSampleCount: validation,
		...overrides
	});
}

/** `holdoutDense`: random search holdout, linear regression. */
export function holdoutDenseRequest(
	overrides: Partial<HyperparameterTuningTrainingRequest> = {}
): HyperparameterTuningTrainingRequest {
	const { training, validation, featureCount, targetCount } = HOLDOUT_DENSE;
	return holdoutRequest(training, validation, featureCount, targetCount, overrides);
}

/** `holdoutLogistic`: holdout, logistic regression with three declared classes. */
export function holdoutLogisticRequest(
	overrides: Partial<HyperparameterTuningTrainingRequest> = {}
): HyperparameterTuningTrainingRequest {
	const { training, validation, featureCount } = HOLDOUT_DENSE;
	return holdoutRequest(training, validation, featureCount, 1, {
		targetAlgorithm: 'logistic-regression',
		classLabels: [0, 1, 2],
		scoring: 'accuracy',
		...overrides
	});
}

/**
 * Over-budget figures (`checkedBytes`) in the message thrown by the unrefactored planner with
 * `memoryBudgetBytes: 1`, with the sizes of the matching `TunerSearchRequest` providers.
 */
export const GOLDEN_CHECKED_BYTES = {
	foldDense: 1_616_576,
	holdoutDense: 1_262_176,
	holdoutNumericPreprocessing: 1_411_776,
	holdoutLogistic: 1_262_176
} as const;

/** Post-ingest preprocessing arguments of `holdoutNumericPreprocessing`. */
export const HOLDOUT_NUMERIC_ENCODED = {
	encodedWidth: HOLDOUT_DENSE.featureCount,
	rawBytes: (HOLDOUT_DENSE.training + HOLDOUT_DENSE.validation) * HOLDOUT_DENSE.featureCount * 8
} as const;

/** `holdoutNumericPreprocessing`: the dense holdout with numeric-only preprocessing. */
export function holdoutNumericPreprocessingRequest(): HyperparameterTuningTrainingRequest {
	return holdoutDenseRequest({
		preprocessing: numericPreprocessing(HOLDOUT_DENSE.featureCount)
	});
}

function rows(count: number): TrainingData {
	return metadataOnly(count, 6, 1);
}

function foldRequest(
	count: number,
	folds: number,
	overrides: Partial<HyperparameterTuningTrainingRequest>
): HyperparameterTuningTrainingRequest {
	return base({
		data: rows(count),
		innerFoldAssignments: chunkFoldAssignments(count, folds),
		innerFoldCount: folds,
		...overrides
	});
}

/** The fixture matrix. Ids are the keys of the expected-value table. */
export const goldenCases: readonly GoldenCase[] = [
	{ id: 'foldDense', request: foldDenseRequest(), shared: true, environment: ENV },
	{
		id: 'foldDense-unshared',
		request: foldDenseRequest(),
		shared: false,
		environment: ENV
	},
	{
		id: 'foldDense-budget-3-trials',
		request: foldDenseRequest({ memoryBudgetBytes: 3_000_000 }),
		shared: true,
		environment: ENV
	},
	{
		id: 'foldDense-trialMetrics',
		request: foldDenseRequest({ trialMetrics: {} }),
		shared: true,
		environment: ENV
	},
	{
		id: 'foldDense-defaults-hc0-memory-missing',
		request: foldDenseRequest({ maxWorkers: undefined }),
		shared: true,
		environment: { hardwareConcurrency: 0, deviceMemory: 'missing' }
	},
	{
		id: 'foldDense-defaults-hc16-memory-1',
		request: foldDenseRequest({ maxWorkers: undefined }),
		shared: true,
		environment: { hardwareConcurrency: 16, deviceMemory: 1 }
	},
	{
		id: 'foldDense-memory-invalid',
		request: foldDenseRequest({ maxWorkers: undefined }),
		shared: true,
		environment: { hardwareConcurrency: 4, deviceMemory: 'missing' }
	},
	{
		id: 'foldDense-maxWorkers-invalid',
		request: foldDenseRequest({ maxWorkers: 0 }),
		shared: true,
		environment: ENV
	},
	{
		id: 'foldDense-budget-invalid',
		request: foldDenseRequest({ memoryBudgetBytes: 1.5 }),
		shared: true,
		environment: ENV
	},
	{ id: 'holdoutDense', request: holdoutDenseRequest(), shared: true, environment: ENV },
	{
		id: 'holdoutDense-unshared',
		request: holdoutDenseRequest(),
		shared: false,
		environment: ENV
	},
	{
		id: 'holdoutDense-trialMetrics',
		request: holdoutDenseRequest({ trialMetrics: { completeMetrics: true } }),
		shared: true,
		environment: ENV
	},
	{
		id: 'holdoutDense-hyperband',
		request: holdoutDenseRequest({
			strategy: { kind: 'hyperband', maxResource: 9, eta: 3 },
			maxWorkers: 6
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'holdoutDense-hyperband-eta-default',
		request: holdoutDenseRequest({
			strategy: { kind: 'hyperband', maxResource: 27, minResource: 3, eta: 2 }
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'holdoutNumericPreprocessing',
		request: holdoutNumericPreprocessingRequest(),
		shared: true,
		encoded: HOLDOUT_NUMERIC_ENCODED,
		environment: ENV
	},
	{
		id: 'holdoutNumericPreprocessing-wide',
		request: holdoutNumericPreprocessingRequest(),
		shared: true,
		encoded: {
			encodedWidth: 17,
			rawBytes: HOLDOUT_NUMERIC_ENCODED.rawBytes
		},
		environment: ENV
	},
	{
		id: 'preIngest-placeholder',
		request: holdoutNumericPreprocessingRequest(),
		shared: true,
		encoded: { encodedWidth: 1, rawBytes: 0 },
		environment: ENV
	},
	{
		id: 'foldNumericPreprocessing',
		request: foldDenseRequest({
			preprocessing: numericPreprocessing(FOLD_DENSE.featureCount)
		}),
		shared: true,
		encoded: {
			encodedWidth: 9,
			rawBytes: FOLD_DENSE.rows * FOLD_DENSE.featureCount * 8
		},
		environment: ENV
	},
	{
		id: 'holdoutLogistic',
		request: holdoutLogisticRequest(),
		shared: true,
		environment: ENV
	},
	{
		id: 'holdoutLogistic-thresholdTuning',
		request: holdoutLogisticRequest({
			classLabels: [0, 1],
			thresholdTuning: {}
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'holdoutLogistic-roc-auc',
		request: holdoutLogisticRequest({ scoring: 'roc-auc', classLabels: [0, 1] }),
		shared: true,
		environment: ENV
	},
	{
		id: 'holdoutLogistic-log-loss-trialMetrics',
		request: holdoutLogisticRequest({
			scoring: 'log-loss',
			trialMetrics: {}
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'foldLogistic-multiLabel',
		request: foldRequest(900, 3, {
			targetAlgorithm: 'logistic-regression',
			data: metadataOnly(900, 6, 4),
			baseOptions: { multiLabel: true },
			scoring: 'f1',
			trialMetrics: {}
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'foldLogistic-multiLabel-domain',
		request: foldRequest(900, 3, {
			targetAlgorithm: 'logistic-regression',
			data: metadataOnly(900, 6, 4),
			searchSpace: { multiLabel: { kind: 'categorical', values: [true] } }
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'foldLogistic-iterations-domain',
		request: foldRequest(900, 3, {
			targetAlgorithm: 'logistic-regression',
			classLabels: [0, 1],
			searchSpace: { maxIter: { kind: 'int', min: 10, max: 4000 } },
			scoring: 'accuracy'
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'foldPolynomial',
		request: foldRequest(600, 3, {
			targetAlgorithm: 'polynomial-regression',
			baseOptions: { degree: 3, interactionOnly: false, includeBias: true },
			searchSpace: { degree: { kind: 'int', min: 2, max: 4 } }
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'foldPolynomial-interaction-domain',
		request: foldRequest(600, 3, {
			targetAlgorithm: 'polynomial-regression',
			searchSpace: {
				degree: { kind: 'int', min: 2, max: 3 },
				interactionOnly: { kind: 'categorical', values: [true] },
				includeBias: { kind: 'categorical', values: [false, true] }
			}
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'holdoutMlpClassifier',
		request: holdoutRequest(800, 300, 6, 1, {
			targetAlgorithm: 'mlp-classifier',
			classLabels: [0, 1, 2],
			scoring: 'accuracy',
			baseOptions: { hiddenLayerSizes: [16, 8] },
			searchSpace: { hiddenLayerSizes: { kind: 'categorical', values: [[8], [32, 16]] } }
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'holdoutMlpClassifier-binary',
		request: holdoutRequest(800, 300, 6, 1, {
			targetAlgorithm: 'mlp-classifier',
			classLabels: [0, 1],
			scoring: 'accuracy'
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'holdoutMlpRegressor-hyperband',
		request: holdoutRequest(800, 300, 6, 2, {
			targetAlgorithm: 'mlp-regressor',
			strategy: { kind: 'hyperband', maxResource: 50, eta: 3 },
			searchSpace: { hiddenLayerSizes: { kind: 'int', min: 4, max: 24 } }
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'foldSvc',
		request: foldRequest(1500, 3, {
			targetAlgorithm: 'support-vector-classifier',
			classLabels: [0, 1],
			scoring: 'accuracy'
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'holdoutSvr',
		request: holdoutRequest(700, 200, 6, 1, { targetAlgorithm: 'support-vector-regressor' }),
		shared: true,
		environment: ENV
	},
	{
		id: 'foldKnn-ball-tree',
		request: foldRequest(2000, 3, {
			targetAlgorithm: 'k-neighbors-classifier',
			classLabels: [0, 1],
			scoring: 'accuracy',
			baseOptions: { algorithm: 'ball_tree' }
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'foldKnn-tree-domain',
		request: foldRequest(2000, 3, {
			targetAlgorithm: 'k-neighbors-regressor',
			searchSpace: { algorithm: { kind: 'categorical', values: ['brute', 'kd_tree'] } }
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'foldKnn-brute',
		request: foldRequest(2000, 3, {
			targetAlgorithm: 'k-neighbors-regressor',
			baseOptions: { algorithm: 'brute' }
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'foldDecisionTree',
		request: foldRequest(5000, 5, {
			targetAlgorithm: 'decision-tree-classifier',
			classLabels: [0, 1, 2],
			scoring: 'accuracy',
			maxWorkers: 8
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'holdoutDecisionTree-regressor',
		request: holdoutRequest(4000, 1000, 6, 1, {
			targetAlgorithm: 'decision-tree-regressor',
			maxWorkers: 8
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'foldGaussianNb',
		request: foldRequest(900, 3, {
			targetAlgorithm: 'gaussian-nb',
			classLabels: [0, 1, 2],
			scoring: 'accuracy'
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'holdoutKMeans',
		request: holdoutRequest(900, 300, 6, 0, {
			targetAlgorithm: 'k-means',
			scoring: 'silhouette' as never,
			searchSpace: { nClusters: { kind: 'int', min: 2, max: 12 } }
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'holdoutPca',
		request: holdoutRequest(900, 300, 6, 0, {
			targetAlgorithm: 'pca',
			scoring: 'explained-variance' as never,
			searchSpace: { nComponents: { kind: 'int', min: 1, max: 4 } }
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'foldPcaPipeline',
		request: foldRequest(900, 3, {
			targetAlgorithm: 'pca-pipeline',
			pipelineEstimator: { algorithm: 'linear-regression' },
			searchSpace: { 'pca.nComponents': { kind: 'int', min: 1, max: 5 } },
			maxWorkers: 8
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'foldPcaPipeline-knn',
		request: foldRequest(900, 3, {
			targetAlgorithm: 'pca-pipeline',
			pipelineEstimator: {
				algorithm: 'k-neighbors-classifier',
				classLabels: [0, 1],
				options: { algorithm: 'kd_tree' }
			},
			scoring: 'accuracy',
			baseOptions: { pcaOptions: { nComponents: 3 } },
			maxWorkers: 8
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'holdoutPcaPipeline-logistic',
		request: holdoutRequest(800, 300, 6, 1, {
			targetAlgorithm: 'pca-pipeline',
			pipelineEstimator: { algorithm: 'logistic-regression', classLabels: [0, 1, 2] },
			scoring: 'accuracy'
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'unsafe-dataset-term',
		request: base({
			data: metadataOnly(2 ** 52, 4, 1),
			trainingSampleCount: 2 ** 52,
			validationSampleCount: 0
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'unsafe-model-term',
		request: base({
			data: metadataOnly(100, 50, 1),
			targetAlgorithm: 'polynomial-regression',
			baseOptions: { degree: 1000 }
		}),
		shared: true,
		environment: ENV
	},
	{
		id: 'unsafe-evaluation-scratch',
		request: base({
			data: metadataOnly(1000, 4, 1),
			trainingSampleCount: 800,
			validationSampleCount: 2 ** 52,
			targetAlgorithm: 'logistic-regression',
			classLabels: [0, 1],
			scoring: 'roc-auc'
		}),
		shared: true,
		environment: ENV
	}
];
