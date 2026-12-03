import type { TabularOutputColumn } from './tabular-preprocessing';
import type {
	FittedTabularPreprocessor,
	FittedTabularPreprocessorState,
	TabularPreprocessingOptions
} from './tabular-preprocessing';
import type { KMeans, KMeansOptions } from '../models/clustering';
import type { PCA, PCAOptions, PCAResult } from '../models/dimensionality-reduction';
import type {
	LinearRegression,
	LinearRegressionOptions,
	LogisticRegression,
	LogisticRegressionOptions,
	PolynomialRegression,
	PolynomialRegressionOptions
} from '../models/linear';
import type { ClassificationLabel } from '../metrics';
import type { ClassWeight } from '../types';
import type {
	BernoulliNB,
	BernoulliNBOptions,
	GaussianNB,
	GaussianNBOptions,
	MultinomialNB,
	MultinomialNBOptions
} from '../models/bayesian';
import type {
	KNeighborsClassifier,
	KNeighborsClassifierOptions,
	KNeighborsRegressor,
	KNeighborsRegressorOptions
} from '../models/distance-based';
import type {
	MLPClassifier,
	MLPClassifierOptions,
	MLPRegressor,
	MLPRegressorOptions,
	MLPStopReason
} from '../models/neural-networks';
import type {
	SVC,
	SVCOptions,
	SVMModelState,
	SVR,
	SVROptions
} from '../models/support-vector-machines';
import type {
	DecisionTreeClassifier,
	DecisionTreeClassifierOptions,
	DecisionTreeRegressor,
	DecisionTreeRegressorOptions
} from '../models/trees';

/** Estimators that can be tuned by the search engine. */
export type BaseTrainingAlgorithm =
	| 'linear-regression'
	| 'logistic-regression'
	| 'polynomial-regression'
	| 'mlp-regressor'
	| 'mlp-classifier'
	| 'k-means'
	| 'pca'
	| 'pca-pipeline'
	| 'decision-tree-classifier'
	| 'decision-tree-regressor'
	| 'k-neighbors-classifier'
	| 'k-neighbors-regressor'
	| 'gaussian-nb'
	| 'multinomial-nb'
	| 'bernoulli-nb'
	| 'support-vector-classifier'
	| 'support-vector-regressor';

/** A contiguous row-major batch supplied to a training request. */
export interface TrainingBatch {
	/** Number of sample rows in this batch. */
	readonly rowCount: number;
	/** Row-major feature values with length `rowCount * featureCount`. */
	readonly features: Float64Array;
	/** Optional row-major target values with length `rowCount * targetCount`. */
	readonly targets?: Float64Array;
}

/**
 * Unified dataset provider for web-ml.
 *
 * Row `i` of a provider is the row at zero-based position `i` in the arrays it fills through `load`. When an API uses a provider, every row index it reports (`validationIndices`, `trainIndices`, `sourceRowIndex`, hook `trainingIndices` and `validationIndices`) refers to those loaded positions. For nested cross-validation supplied with source arrays instead, indices refer to the row positions in those arrays. A provider should write the same rows in the same order on every load.
 */
export interface DatasetProvider {
	/** Total number of samples in the dataset. */
	readonly sampleCount: number;
	/** Number of feature values in each row. */
	readonly featureCount: number;
	/** Number of target values in each row, or zero for target-free algorithms. */
	readonly targetCount: number;
	/**
	 * Populates pre-allocated dense arrays with the dataset's features and targets.
	 * @param features Pre-allocated Float64Array for features (size: sampleCount * featureCount).
	 * @param targets Optional pre-allocated Float64Array for targets (size: sampleCount * targetCount).
	 * @param signal AbortSignal to cancel loading.
	 * @param onProgress Callback to report loading progress (0.0 to 1.0).
	 */
	load(
		features: Float64Array,
		targets?: Float64Array,
		signal?: AbortSignal,
		onProgress?: (fraction: number) => void
	): Promise<void>;
}

/** Metadata and a single-use asynchronous source of training batches. */
export interface TrainingData {
	/** Total number of samples yielded by `batches`. */
	readonly sampleCount: number;
	/** Number of feature values in each row. */
	readonly featureCount: number;
	/** Number of target values in each row, or zero for target-free algorithms. */
	readonly targetCount: number;
	/** Ordered asynchronous stream of contiguous batches.
	 * @deprecated Use DatasetProvider instead. */
	readonly batches: AsyncIterable<TrainingBatch>;
}

/** Shared fields present on every training command. */
interface BaseTrainingRequest {
	/** Dataset consumed once by this command. */
	readonly data: DatasetProvider | TrainingData;
	/**
	 * Opt-in tabular preprocessing fitted inside this command from its own training rows.
	 *
	 * When present, every source in the request carries raw codes (see `encodeTabularFeatures`),
	 * missing values travel as `NaN`, and the fitted transformer is returned beside the model.
	 * It belongs to the outermost request: PCA pipeline estimators must not repeat it.
	 */
	readonly preprocessing?: TabularPreprocessingOptions;
	/** Opt in to model-specific training diagnostics. */
	readonly liveMetrics?: boolean;
}

/** Optional held-out data evaluated after fitting. */
export interface ValidationOptions {
	readonly data: DatasetProvider | TrainingData;
	readonly completeMetrics?: boolean;
	readonly positiveLabel?: ClassificationLabel;
}

interface SupervisedTrainingRequest extends BaseTrainingRequest {
	readonly validation?: ValidationOptions;
}

/** Train an ordinary linear regression model. */
export interface LinearRegressionTrainingRequest extends SupervisedTrainingRequest {
	readonly algorithm: 'linear-regression';
	readonly options?: LinearRegressionOptions;
}

/** Train a binary, multiclass (one-vs-rest or multinomial softmax), or multi-label logistic regression model. */
export interface LogisticRegressionTrainingRequest extends SupervisedTrainingRequest {
	readonly algorithm: 'logistic-regression';
	readonly options?: LogisticRegressionOptions;
	/** Ordered labels for encoded targets or multi-label indicator columns. Default: `[0, 1]`. */
	readonly classLabels?: readonly ClassificationLabel[];
}

/** Train a polynomial regression model. */
export interface PolynomialRegressionTrainingRequest extends SupervisedTrainingRequest {
	readonly algorithm: 'polynomial-regression';
	readonly options?: PolynomialRegressionOptions;
}

/** Train a multi-output perceptron regressor. */
export interface MLPRegressorTrainingRequest extends SupervisedTrainingRequest {
	readonly algorithm: 'mlp-regressor';
	readonly options?: MLPRegressorOptions;
}

/** Train a perceptron classifier using integer-encoded targets. */
export interface MLPClassifierTrainingRequest extends SupervisedTrainingRequest {
	readonly algorithm: 'mlp-classifier';
	readonly options?: MLPClassifierOptions;
	/** Label represented by each zero-based encoded target. */
	readonly classLabels: readonly ClassificationLabel[];
}

/** Fit a k-means clustering model. */
export interface KMeansTrainingRequest extends BaseTrainingRequest {
	readonly algorithm: 'k-means';
	readonly options: KMeansOptions;
}

/** Execute principal component analysis. */
export interface PCATrainingRequest extends BaseTrainingRequest {
	readonly algorithm: 'pca';
	readonly options?: PCAOptions;
}

/** Downstream supervised estimator accepted after PCA. */
export type PCAPipelineEstimatorRequest = (
	| Omit<LinearRegressionTrainingRequest, 'data' | 'validation' | 'preprocessing'>
	| Omit<LogisticRegressionTrainingRequest, 'data' | 'validation' | 'preprocessing'>
	| Omit<PolynomialRegressionTrainingRequest, 'data' | 'validation' | 'preprocessing'>
	| Omit<MLPRegressorTrainingRequest, 'data' | 'validation' | 'preprocessing'>
	| Omit<MLPClassifierTrainingRequest, 'data' | 'validation' | 'preprocessing'>
	| Omit<DecisionTreeClassifierTrainingRequest, 'data' | 'validation' | 'preprocessing'>
	| Omit<DecisionTreeRegressorTrainingRequest, 'data' | 'validation' | 'preprocessing'>
	| Omit<KNeighborsClassifierTrainingRequest, 'data' | 'validation' | 'preprocessing'>
	| Omit<KNeighborsRegressorTrainingRequest, 'data' | 'validation' | 'preprocessing'>
	| Omit<GaussianNBTrainingRequest, 'data' | 'validation' | 'preprocessing'>
	| Omit<BernoulliNBTrainingRequest, 'data' | 'validation' | 'preprocessing'>
	| Omit<SupportVectorClassifierTrainingRequest, 'data' | 'validation' | 'preprocessing'>
	| Omit<SupportVectorRegressorTrainingRequest, 'data' | 'validation' | 'preprocessing'>
) & { readonly preprocessing?: never; readonly liveMetrics?: never };

/** Fit PCA and then one supervised estimator inside the same worker-backed run. */
export interface PCAPipelineTrainingRequest extends SupervisedTrainingRequest {
	readonly algorithm: 'pca-pipeline';
	readonly pcaOptions?: PCAOptions;
	readonly estimator: PCAPipelineEstimatorRequest;
}

/** Train a decision tree classifier using integer-encoded class targets. */
export interface DecisionTreeClassifierTrainingRequest extends SupervisedTrainingRequest {
	readonly algorithm: 'decision-tree-classifier';
	readonly options?: DecisionTreeClassifierOptions;
	readonly classLabels: readonly ClassificationLabel[];
}

/** Train a decision tree regressor. */
export interface DecisionTreeRegressorTrainingRequest extends SupervisedTrainingRequest {
	readonly algorithm: 'decision-tree-regressor';
	readonly options?: DecisionTreeRegressorOptions;
}

/** Train a k-neighbors classifier using integer-encoded class targets. */
export interface KNeighborsClassifierTrainingRequest extends SupervisedTrainingRequest {
	readonly algorithm: 'k-neighbors-classifier';
	readonly options?: KNeighborsClassifierOptions;
	readonly classLabels: readonly ClassificationLabel[];
}

/** Train a k-neighbors regressor. */
export interface KNeighborsRegressorTrainingRequest extends SupervisedTrainingRequest {
	readonly algorithm: 'k-neighbors-regressor';
	readonly options?: KNeighborsRegressorOptions;
}

/** Train a Gaussian Naive Bayes classifier using integer-encoded class targets. */
export interface GaussianNBTrainingRequest extends SupervisedTrainingRequest {
	readonly algorithm: 'gaussian-nb';
	readonly options?: GaussianNBOptions;
	readonly classLabels: readonly ClassificationLabel[];
}

/** Train a Multinomial Naive Bayes classifier using integer-encoded class targets. */
export interface MultinomialNBTrainingRequest extends SupervisedTrainingRequest {
	readonly algorithm: 'multinomial-nb';
	readonly options?: MultinomialNBOptions;
	readonly classLabels: readonly ClassificationLabel[];
}

/** Train a Bernoulli Naive Bayes classifier using integer-encoded class targets. */
export interface BernoulliNBTrainingRequest extends SupervisedTrainingRequest {
	readonly algorithm: 'bernoulli-nb';
	readonly options?: BernoulliNBOptions;
	readonly classLabels: readonly ClassificationLabel[];
}

/** Train a support-vector classifier using integer-encoded class targets. */
export interface SupportVectorClassifierTrainingRequest extends SupervisedTrainingRequest {
	readonly algorithm: 'support-vector-classifier';
	readonly options?: SVCOptions;
	/** Original label represented by each zero-based encoded target. */
	readonly classLabels: readonly ClassificationLabel[];
}

/** Train an epsilon support-vector regressor. */
export interface SupportVectorRegressorTrainingRequest extends SupervisedTrainingRequest {
	readonly algorithm: 'support-vector-regressor';
	readonly options?: SVROptions;
}

/** A finite or numeric hyperparameter domain used by the seeded sampler.
 * Numeric range alternatives distribute over union members of `T`.
 * @typeParam T - Value type accepted by the corresponding estimator option.
 */
export type HyperparameterDomain<T> =
	| {
			/** Select one value from a fixed list. */
			readonly kind: 'categorical';
			/** Candidate values for the parameter. */
			readonly values: readonly T[];
	  }
	| (T extends number
			? | {
						/** Sample an inclusive integer in the closed bounds. */
						readonly kind: 'integer';
						/** Inclusive lower bound. */
						readonly min: number;
						/** Inclusive upper bound. */
						readonly max: number;
				  }
				| {
						/** Sample a floating-point value uniformly in the closed bounds. */
						readonly kind: 'uniform';
						/** Lower bound. */
						readonly min: number;
						/** Upper bound. */
						readonly max: number;
				  }
				| {
						/** Sample a positive floating-point value uniformly in log space. */
						readonly kind: 'log-uniform';
						/** Positive lower bound. */
						readonly min: number;
						/** Positive upper bound. */
						readonly max: number;
				  }
			: never);

/** Option shape associated with one estimator algorithm. */
export type TrainingOptionsFor<A extends BaseTrainingAlgorithm> = A extends 'linear-regression'
	? LinearRegressionOptions
	: A extends 'logistic-regression'
		? LogisticRegressionOptions
		: A extends 'polynomial-regression'
			? PolynomialRegressionOptions
			: A extends 'mlp-regressor'
				? MLPRegressorOptions
				: A extends 'mlp-classifier'
					? MLPClassifierOptions
					: A extends 'k-means'
						? KMeansOptions
						: A extends 'pca'
							? PCAOptions
							: A extends 'pca-pipeline'
								? PCAPipelineTuningOptions
								: A extends 'decision-tree-classifier'
									? DecisionTreeClassifierOptions
									: A extends 'decision-tree-regressor'
										? DecisionTreeRegressorOptions
										: A extends 'k-neighbors-classifier'
											? KNeighborsClassifierOptions
											: A extends 'k-neighbors-regressor'
												? KNeighborsRegressorOptions
												: A extends 'gaussian-nb'
													? GaussianNBOptions
													: A extends 'multinomial-nb'
														? MultinomialNBOptions
														: A extends 'bernoulli-nb'
															? BernoulliNBOptions
															: A extends 'support-vector-classifier'
																? SVCOptions
																: SVROptions;

/** Search domains keyed by supported options for the selected estimator. */
export type TuningSearchSpace<A extends BaseTrainingAlgorithm> = A extends 'pca-pipeline'
	? PCAPipelineTuningSearchSpace
	: {
			readonly [K in keyof TrainingOptionsFor<A>]?: HyperparameterDomain<
				NonNullable<TrainingOptionsFor<A>[K]>
			>;
		};

/** Fixed options for Random Search over a PCA pipeline. */
export interface PCAPipelineTuningOptions {
	readonly pcaOptions?: PCAOptions;
	readonly estimatorOptions?: Readonly<Record<string, unknown>>;
}

/** Scalar search domain used by namespaced pipeline option paths. */
export type PCAPipelineTuningDomain =
	| { readonly kind: 'categorical'; readonly values: readonly (string | number | boolean)[] }
	| {
			readonly kind: 'integer' | 'uniform' | 'log-uniform';
			readonly min: number;
			readonly max: number;
	  };

/** Search paths use `pca.<option>` and `estimator.<option>`. */
export type PCAPipelineTuningSearchSpace = Readonly<Record<string, PCAPipelineTuningDomain>>;

/** Built-in validation metrics supported by the tuning worker. */
export type TuningScoring =
	| 'accuracy'
	| 'f1'
	| 'precision'
	| 'recall'
	| 'true-negative-rate'
	| 'false-positive-rate'
	| 'false-negative-rate'
	| 'f1-macro'
	| 'precision-macro'
	| 'recall-macro'
	| 'balanced-accuracy'
	| 'matthews-correlation'
	| 'log-loss'
	| 'brier-score'
	| 'roc-auc'
	| 'average-precision'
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
	| 'validation-inertia'
	| 'reconstruction-error';

/** Cutoff objectives for binary decision-threshold tuning. A higher score is better for every objective. */
export type ThresholdTuningScoring =
	| 'accuracy'
	| 'balanced-accuracy'
	| 'recall-macro'
	| 'f1'
	| 'f1-macro'
	| 'precision-macro'
	| 'matthews-correlation';

/** Random Search configuration. */
export interface RandomSearchStrategy {
	/** Selects seeded random search. */
	readonly kind: 'random-search';
	/** Number of candidate parameter sets to evaluate. */
	readonly nTrials: number;
	/** Optional deterministic sampling seed. */
	readonly randomState?: number;
}

/** Full Hyperband configuration; resource is measured in gradient updates. */
export interface HyperbandStrategy {
	/** Selects resumable Hyperband. */
	readonly kind: 'hyperband';
	/** Maximum number of gradient updates. */
	readonly maxResource: number;
	/** Initial resource budget; defaults to one update. */
	readonly minResource?: number;
	/** Promotion reduction factor; defaults to three. */
	readonly eta?: number;
	/** Optional deterministic sampling seed. */
	readonly randomState?: number;
	/** Pause between rungs in milliseconds; defaults to 100. */
	readonly cooldownMs?: number;
}

/** Enables validation-based selection of one binary prediction cutoff. */
export interface ThresholdTuningOptions {
	/** Label counted as positive; defaults to the second configured class label. */
	readonly positiveLabel?: ClassificationLabel;
}

/** Search request submitted through the existing worker-only training route. */
export interface HyperparameterTuningTrainingRequest<
	A extends BaseTrainingAlgorithm = BaseTrainingAlgorithm
> extends BaseTrainingRequest {
	readonly algorithm: 'hyperparameter-tuning';
	readonly liveMetrics?: never;
	/** Estimator family being searched. */
	readonly targetAlgorithm: A;
	/** Required for `pca-pipeline`; identifies the final supervised estimator. */
	readonly pipelineEstimator?: PCAPipelineEstimatorRequest;
	/** Number of leading rows in `data` reserved for fitting. */
	readonly trainingSampleCount: number;
	/** Number of trailing rows in `data` reserved for validation. */
	readonly validationSampleCount: number;
	/** Optional zero-based inner-fold assignment for every row in `data`. */
	readonly innerFoldAssignments?: Uint32Array;
	/** Number of inner folds when this is a fold-aware search. */
	readonly innerFoldCount?: number;
	/** Candidate domains keyed by the target estimator's supported options. */
	readonly searchSpace: TuningSearchSpace<A>;
	/** Fixed options merged into each sampled candidate. */
	readonly baseOptions?: Partial<TrainingOptionsFor<A>>;
	/** Built-in validation metric and its optimization direction. */
	readonly scoring: TuningScoring;
	/** Include a report for each completed candidate evaluation. */
	readonly trialMetrics?: { readonly completeMetrics?: boolean };
	/** Select a binary classifier cutoff from held-out or pooled out-of-fold predictions. */
	readonly thresholdTuning?: ThresholdTuningOptions;
	/** Search algorithm and iteration resource limits. */
	readonly strategy: RandomSearchStrategy | HyperbandStrategy;
	/** Mapping from encoded classification targets to returned labels. */
	readonly classLabels?: readonly ClassificationLabel[];
	/** Maximum total worker slots available to the search. */
	readonly maxWorkers?: number;
	/** Estimated peak memory limit in bytes. */
	readonly memoryBudgetBytes?: number;
}

/** Every command accepted by a {@link TrainingClient}. */
export type TrainingRequest =
	| LinearRegressionTrainingRequest
	| LogisticRegressionTrainingRequest
	| PolynomialRegressionTrainingRequest
	| MLPRegressorTrainingRequest
	| MLPClassifierTrainingRequest
	| KMeansTrainingRequest
	| PCATrainingRequest
	| PCAPipelineTrainingRequest
	| DecisionTreeClassifierTrainingRequest
	| DecisionTreeRegressorTrainingRequest
	| KNeighborsClassifierTrainingRequest
	| KNeighborsRegressorTrainingRequest
	| GaussianNBTrainingRequest
	| MultinomialNBTrainingRequest
	| BernoulliNBTrainingRequest
	| SupportVectorClassifierTrainingRequest
	| SupportVectorRegressorTrainingRequest
	| HyperparameterTuningTrainingRequest;

/** Ordinary estimator request accepted by one compute profile. */
export type NonTuningTrainingRequest = Exclude<
	TrainingRequest,
	{ readonly algorithm: 'hyperparameter-tuning' }
>;

/** A typed result tensor with explicit row-major shape metadata. */
export interface TrainingTensor<T extends Float64Array | Uint32Array = Float64Array> {
	readonly data: T;
	readonly shape: readonly number[];
}

/** Loss observation shared by iterative supervised models. */
export interface TrainingLossItem {
	readonly iteration: number;
	readonly loss: number;
}

/**
 * Run-level measurements reported beside a training result.
 *
 * Every run handle (`TrainingRun`, `TuningRun`, `CrossValidationRun`, `HoldoutValidationRun` and `NestedCrossValidationRun`) exposes
 * one of these through its `trainingMetrics` promise, which settles together with `result`.
 * Model payloads and fitted estimators never carry wall-clock timing.
 *
 * @example
 * ```ts
 * const run = createTrainingClient().train(request);
 * const { model } = await run.result;
 * const { durationMs } = await run.trainingMetrics;
 * ```
 */
export interface TrainingMetrics {
	/** Elapsed wall-clock milliseconds for the whole run, measured with `performance.now()`. For `TrainingRun` and `TuningRun` it is measured in the orchestrator worker: it starts when the orchestrator begins executing the run, after the run holds the `web-ml:training` lock, after any wait behind other runs and after the lock-grant metadata check and cache bookkeeping, and before request validation; it ends when the portable result is ready. It includes request validation, data loading, worker-pool startup, fitting, reductions, held-out evaluation and, for tuning, the search and any final refit; it excludes waiting for the lock or behind other runs, result transfer to the page and page-side hydration. For `CrossValidationRun`, `HoldoutValidationRun` and `NestedCrossValidationRun` it is measured on the page: it starts when the run begins, before request validation and data loading, and ends when the run's result is ready. It includes request validation, any data loading, every worker request with its lock and queue waits, worker-pool startup, result transfer and hydration, scoring, requested evaluation, any refit, `onModel` hooks and the disposal of models the run does not return. Page-measured and orchestrator-measured values are not directly comparable. */
	readonly durationMs: number;
	/**
	 * Orchestrator wall-clock milliseconds around algorithm dispatch in an ordinary `TrainingRun`, measured with `performance.now()`. It starts after the initial worker pool has been acquired and ends when fitting returns. It includes branch preparation and reductions, and excludes request validation, data loading, initial pool acquisition, finalisation and held-out evaluation. For a PCA pipeline it is the sum of the PCA and estimator fit intervals: PCA transformation and projection assembly are included, while both pools, shard creation, metadata validation and projected-data hand-off are excluded. It is not pure compute time. It is absent for every other run kind.
	 *
	 * @example
	 * ```ts
	 * const run = createTrainingClient().train(request);
	 * const { fitDurationMs } = await run.trainingMetrics;
	 * console.log(fitDurationMs);
	 * ```
	 */
	readonly fitDurationMs?: number;
	/** Orchestrator wall-clock milliseconds for held-out evaluation of an ordinary `TrainingRun`, measured with `performance.now()` and included in `durationMs`. The interval starts when fitted-model evaluation begins and ends when it returns. It includes evaluation-local model hydration, scoring, report assembly and cleanup. It excludes validation data loading, fitting and later run finalisation. It is absent when held-out validation is not requested. */
	readonly evaluationDurationMs?: number;

	/**
	 * Identifier of the backend used for computation (e.g. 'wasm', 'typescript').
	 * If multiple were used, this represents the primary training kernel.
	 */
	readonly computeBackend?: 'wasm' | 'typescript';

	/**
	 * Approximate time spent in milliseconds transferring and serializing dataset batches
	 * across worker boundaries before and during training.
	 */
	readonly ipcSerializationMs?: number;
}

/** Fields returned for every successful command. */
interface BaseTrainingResult {
	readonly iterations: number;
	/** Portable snapshot of the tabular transformer fitted with this model, when preprocessing was requested. */
	readonly preprocessorState?: FittedTabularPreprocessorState;
}

/** Fitted linear regression result. */
export interface LinearRegressionTrainingResult extends BaseTrainingResult {
	readonly algorithm: 'linear-regression';
	readonly coefficients: TrainingTensor;
	readonly intercept: number;
	readonly history: readonly TrainingLossItem[];
}

/** Fitted logistic regression result. */
export interface LogisticRegressionTrainingResult extends BaseTrainingResult {
	readonly algorithm: 'logistic-regression';
	readonly coefficients: TrainingTensor;
	readonly intercept: number;
	/** Per-class intercepts for multi-output models. */
	readonly intercepts?: TrainingTensor;
	readonly classLabels: readonly ClassificationLabel[];
	readonly history: readonly TrainingLossItem[];
}

/** One fitted dense MLP layer. */
export interface TrainedMLPLayer {
	readonly weights: TrainingTensor;
	readonly biases: TrainingTensor;
}

/** Fitted MLP regression result. */
export interface MLPRegressorTrainingResult extends BaseTrainingResult {
	readonly algorithm: 'mlp-regressor';
	readonly layers: readonly TrainedMLPLayer[];
	readonly history: readonly TrainingLossItem[];
	/** Per-epoch held-out loss aligned with `history`; present only with `validationFraction`. */
	readonly validationLossCurve?: readonly number[];
	/** Why training ended: iteration budget, `tol`, or validation early stopping. */
	readonly stopReason: MLPStopReason;
}

/** Fitted MLP classification result. */
export interface MLPClassifierTrainingResult extends BaseTrainingResult {
	readonly algorithm: 'mlp-classifier';
	readonly layers: readonly TrainedMLPLayer[];
	readonly classLabels: readonly ClassificationLabel[];
	readonly history: readonly TrainingLossItem[];
	/** Per-epoch held-out loss aligned with `history`; present only with `validationFraction`. */
	readonly validationLossCurve?: readonly number[];
	/** Why training ended: iteration budget, `tol`, or validation early stopping. */
	readonly stopReason: MLPStopReason;
}

/** Fitted k-means result. */
export interface KMeansTrainingResult extends BaseTrainingResult {
	readonly algorithm: 'k-means';
	readonly clusterCenters: TrainingTensor;
	readonly labels: TrainingTensor<Uint32Array>;
	readonly inertia: number;
}

/** Principal component analysis result. */
export interface PCATrainingResult extends BaseTrainingResult {
	readonly algorithm: 'pca';
	readonly components: TrainingTensor;
	readonly explainedVariance: TrainingTensor;
	readonly explainedVarianceRatio: TrainingTensor;
	readonly singularValues: TrainingTensor;
	readonly mean: TrainingTensor;
	readonly standardDeviation: TrainingTensor;
	readonly transformed: TrainingTensor;
}

/** Fitted PCA state paired with the portable downstream estimator state. */
export interface PCAPipelineTrainingResult extends BaseTrainingResult {
	readonly algorithm: 'pca-pipeline';
	readonly pca: Omit<PCATrainingResult, 'transformed'>;
	readonly estimator: Exclude<
		FittedTrainingResult,
		{ algorithm: 'pca' | 'k-means' | 'pca-pipeline' }
	>;
}

/** Fitted support-vector classifier model returned by the training client. */
export interface SupportVectorClassifierTrainingResult {
	readonly algorithm: 'support-vector-classifier';
	readonly model: SVMModelState;
	/** Portable snapshot of the tabular transformer fitted with this model, when preprocessing was requested. */
	readonly preprocessorState?: FittedTabularPreprocessorState;
}

/** Fitted support-vector regressor model returned by the training client. */
export interface SupportVectorRegressorTrainingResult {
	readonly algorithm: 'support-vector-regressor';
	readonly model: SVMModelState;
	/** Portable snapshot of the tabular transformer fitted with this model, when preprocessing was requested. */
	readonly preprocessorState?: FittedTabularPreprocessorState;
}

/** Portable serialized model payload produced for algorithms delegated to one compute worker. */
export interface PortableModelTrainingResult {
	readonly algorithm:
		| 'polynomial-regression'
		| 'decision-tree-classifier'
		| 'decision-tree-regressor'
		| 'k-neighbors-classifier'
		| 'k-neighbors-regressor'
		| 'gaussian-nb'
		| 'multinomial-nb'
		| 'bernoulli-nb';
	readonly iterations: number;
	readonly modelState: Record<string, unknown>;
	/** Portable snapshot of the tabular transformer fitted with this model, when preprocessing was requested. */
	readonly preprocessorState?: FittedTabularPreprocessorState;
}

/** One candidate's compact outcome without its model weights. */
export interface TuningTrialSummary {
	/** Held-out or pooled report, when requested and fully evaluated. */
	readonly metrics?:
		| import('../metrics/types').ClassificationMetrics
		| import('../metrics/types').RegressionMetrics;
	/**
	 * Why the requested report could not be built for a completed evaluation. Absent when the
	 * evaluation failed (see `error`) or when the report was built.
	 */
	readonly metricsError?: string;
	/** Stable candidate identifier assigned in search order. */
	readonly trialId: number;
	/** Sampled estimator parameters. */
	readonly params: Readonly<Record<string, unknown>>;
	/** Validation score, present when evaluation completed. */
	readonly score?: number;
	/**
	 * Score on each validation partition, in partition order; present exactly when `score` is
	 * present. Absent whenever the evaluation failed (status `failed`, or a Hyperband `pruned`
	 * entry carrying `error`), and in results stored under a `cacheKey` before this field
	 * existed. Length is the inner fold count, or `1` for a holdout search. Without threshold
	 * tuning `score` is the mean of these values. With `thresholdTuning`, each partition is
	 * scored at the selected pooled cutoff, so `score` generally differs from their mean.
	 */
	readonly foldScores?: Float64Array;
	/** Candidate outcome after evaluation and promotion. */
	readonly status: 'completed' | 'pruned' | 'failed';
	/** Hyperband update budget used for this evaluation. */
	readonly resource?: number;
	/** Failure message for a candidate that could not be scored. */
	readonly error?: string;
	/** Orchestrator milliseconds spent fitting and scoring this evaluation, measured with `performance.now()` and summed over its partitions (the validation partition, or each inner fold in turn). A partition's interval starts after selection and candidate request preparation. It ends after partition-local fitting and scoring or threshold sample collection, before partition cleanup. Each partition's interval includes acquiring a stage worker pool. Pool acquisitions and releases are processed in the order requested, including any pool startup. An acquisition reuses the held pool if its Hyperband `resource`, worker profile, model backend and shared-memory mode match. Otherwise it terminates the held pool, if any, and starts a new one. A PCA pipeline acquires a pool for its PCA stage and then one for its estimator under the same rule. The interval also includes waiting for a compute-worker slot shared with concurrent trials, fitting and scoring. It excludes partition row selection, IndexedDB checkpoint reads and writes, the gaps between partitions, pooled threshold selection and re-scoring, the pooled `trialMetrics` report and any final winner refit. A resumed Hyperband rung reports only the updates added by that rung and their scoring. A failed trial summary retains the elapsed time accumulated in its measured intervals, and a pruned trial keeps the duration of the evaluation that was pruned. */
	readonly durationMs: number;
}

/** Portable winner payload returned by the tuning worker. */
export interface HyperparameterTuningTrainingResult {
	readonly algorithm: 'hyperparameter-tuning';
	/** Estimator discriminator of the portable winner. */
	readonly targetAlgorithm: BaseTrainingAlgorithm;
	/** Effective winning options, including the terminal Hyperband resource when applicable. */
	readonly bestParams: Readonly<Record<string, unknown>>;
	/** Validation score of the winning candidate. */
	readonly bestScore: number;
	/** Validation-selected binary decision cutoff, when threshold tuning was requested. */
	readonly bestDecisionThreshold?: number;
	/** Positive class represented by `bestDecisionThreshold`. */
	readonly decisionThresholdPositiveLabel?: ClassificationLabel;
	/** Portable model state hydrated by the client before resolving its result promise. */
	readonly bestResult: FittedTrainingResult;
	/** `trialId` of the winning trial, set by the library for every computed result. */
	readonly bestTrialId?: number;
	/** Compact evaluation history without candidate model weights. */
	readonly trials: readonly TuningTrialSummary[];
}

/** Every fitted-estimator result returned by one ordinary candidate. */
export type FittedTrainingResult =
	| LinearRegressionTrainingResult
	| LogisticRegressionTrainingResult
	| MLPRegressorTrainingResult
	| MLPClassifierTrainingResult
	| KMeansTrainingResult
	| PCATrainingResult
	| PCAPipelineTrainingResult
	| SupportVectorClassifierTrainingResult
	| SupportVectorRegressorTrainingResult
	| PortableModelTrainingResult;

/** Every successful result returned by the orchestrator. */
export type TrainingResult = FittedTrainingResult | HyperparameterTuningTrainingResult;

/** Algorithm name accepted by the training client. */
export type TrainingAlgorithm = BaseTrainingAlgorithm | 'hyperparameter-tuning';

/** Request type associated with one algorithm discriminator. */
export type TrainingRequestFor<A extends TrainingAlgorithm> = Extract<
	TrainingRequest,
	{ algorithm: A }
>;

/** Fitted model type associated with one algorithm discriminator. */
export type FittedModelFor<A extends TrainingAlgorithm> = A extends 'linear-regression'
	? LinearRegression
	: A extends 'logistic-regression'
		? LogisticRegression
		: A extends 'polynomial-regression'
			? PolynomialRegression
			: A extends 'mlp-classifier'
				? MLPClassifier
				: A extends 'mlp-regressor'
					? MLPRegressor
					: A extends 'k-means'
						? KMeans
						: A extends 'pca'
							? PCA
							: A extends 'pca-pipeline'
								? import('../models/dimensionality-reduction').PCAPipeline
								: A extends 'decision-tree-classifier'
									? DecisionTreeClassifier
									: A extends 'decision-tree-regressor'
										? DecisionTreeRegressor
										: A extends 'k-neighbors-classifier'
											? KNeighborsClassifier
											: A extends 'k-neighbors-regressor'
												? KNeighborsRegressor
												: A extends 'gaussian-nb'
													? GaussianNB
													: A extends 'multinomial-nb'
														? MultinomialNB
														: A extends 'bernoulli-nb'
															? BernoulliNB
															: A extends 'support-vector-classifier'
																? SVC
																: A extends 'support-vector-regressor'
																	? SVR
																	: A extends 'hyperparameter-tuning'
																		? TuningResult<BaseTrainingAlgorithm>
																		: never;

/** Evaluation report type associated with a supervised algorithm. */
export type ValidationMetricsFor<A extends BaseTrainingAlgorithm> =
	A extends import('./supervised-algorithms').NestedCVClassifier
		? import('../metrics/types').ClassificationMetrics
		: A extends import('./supervised-algorithms').NestedCVRegressor
			? import('../metrics/types').RegressionMetrics
			: A extends 'pca-pipeline'
				? | import('../metrics/types').ClassificationMetrics
					| import('../metrics/types').RegressionMetrics
				: never;

/** Hydrated model and its optional held-out evaluation. */
export interface FittedRun<A extends BaseTrainingAlgorithm> {
	readonly model: FittedModelFor<A>;
	readonly metrics?: ValidationMetricsFor<A>;
	/** Frozen transformer fitted on this run's training rows; present when `preprocessing` was requested. */
	readonly preprocessor?: FittedTabularPreprocessor;
	/** Encoded feature names, one per column the model consumes; present with `preprocessor`. */
	readonly featureNamesOut?: readonly string[];
	/** Source-column mapping aligned with featureNamesOut. */
	readonly outputColumns?: readonly TabularOutputColumn[];
}

/** Public result for an ordinary or tuning training command. */
export type TrainingRunResultFor<A extends TrainingAlgorithm> = A extends 'hyperparameter-tuning'
	? TuningResult<BaseTrainingAlgorithm>
	: FittedRun<Exclude<A, 'hyperparameter-tuning'>>;

/** Hydrated best estimator and compact tuning history.
 * The search-wide duration is reported by `TuningRun.trainingMetrics`, and each trial summary
 * carries its own fit-plus-score `durationMs`.
 */
export interface TuningResult<A extends BaseTrainingAlgorithm> {
	readonly algorithm: A;
	readonly bestModel: FittedModelFor<A>;
	readonly bestParams: Readonly<TrainingOptionsFor<A>>;
	readonly bestScore: number;
	/** Validation-selected binary decision cutoff, when threshold tuning was requested. */
	readonly bestDecisionThreshold?: number;
	/** Positive class represented by `bestDecisionThreshold`. */
	readonly decisionThresholdPositiveLabel?: ClassificationLabel;
	/**
	 * `trialId` of the winning trial. The `trials` entry with that id (for Hyperband, the one with
	 * `resource === maxResource`) is `completed` and has `score === bestScore`. For Random Search
	 * its `params` deep-equal `bestParams`. For Hyperband `bestParams` equals its `params` plus
	 * the resource parameters at `maxResource` (`maxIter`, and `nIterations` for
	 * `logistic-regression`). Absent only in results stored under a `cacheKey` before this field
	 * existed, and from custom `TrainingClient` implementations that do not set it.
	 */
	readonly bestTrialId?: number;
	/**
	 * Every evaluation in ascending `trialId`, then ascending `resource`. `trialId` is the
	 * sampling and dispatch order; trials in one Random Search batch may run concurrently.
	 */
	readonly trials: readonly TuningTrialSummary[];
	/** Frozen transformer of the winning fit; present when `preprocessing` was requested. */
	readonly preprocessor?: FittedTabularPreprocessor;
	/** Encoded feature names of the winning fit; present with `preprocessor`. */
	readonly featureNamesOut?: readonly string[];
	/** Source-column mapping aligned with featureNamesOut. */
	readonly outputColumns?: readonly TabularOutputColumn[];
}

/** Stable phases suitable for UI labels and progress bars. */
export type TrainingPhase =
	| 'queued'
	| 'loading-data'
	| 'initializing'
	| 'training'
	| 'transforming'
	| 'tuning'
	| 'evaluating'
	| 'finalizing';

/** Stable machine-readable training failure codes. */
export type TrainingErrorCode =
	| 'invalid-request'
	| 'unsupported-algorithm'
	| 'environment-not-supported'
	| 'worker-startup-failed'
	| 'worker-crashed'
	| 'worker-protocol-error'
	| 'numerical-failure'
	| 'wasm-out-of-memory'
	| 'worker-timeout'
	| 'storage-unavailable'
	| 'callback-failed';

/** Serializable failure information included in a terminal event. */
export interface TrainingFailure {
	readonly code: TrainingErrorCode;
	readonly message: string;
	readonly retriable: false;
}

/** Existing regression objective reported during fitting. */
export interface LinearProgressMetrics {
	readonly loss?: number;
	readonly gradientNorm?: number;
	readonly weightNorm?: number;
	readonly convergence?: number;
	readonly rank?: number;
	readonly conditionNumber?: number;
}
/** Existing logistic objective reported during fitting. */
export interface LogisticRegressionProgressMetrics {
	readonly loss?: number;
	readonly parameterChange?: number;
	readonly convergence?: number;
}
/** Existing classifier objective reported during fitting. */
export interface MLPClassifierProgressMetrics {
	readonly loss?: number;
	readonly trainingAccuracy?: number;
	readonly gradientNorm?: number;
	readonly convergence?: number;
}
/** Existing regressor objective reported during fitting. */
export interface MLPRegressorProgressMetrics {
	readonly loss?: number;
	readonly trainingR2?: number;
	readonly gradientNorm?: number;
	readonly convergence?: number;
}
/** Existing clustering objective reported during fitting. */
export interface KMeansProgressMetrics {
	readonly inertia?: number;
	readonly centroidShift?: number;
}
/** Decision-tree progress diagnostics. */
export interface DecisionTreeProgressMetrics {
	readonly treeDepth?: number;
	readonly nodeCount?: number;
	readonly leafCount?: number;
	readonly impurityDecrease?: number;
	readonly weightedImpurity?: number;
}
/** Neighbour-index progress diagnostics. */
export interface KNeighborsProgressMetrics {
	readonly indexDepth?: number;
	readonly indexNodes?: number;
	readonly indexLeaves?: number;
}
/** Gaussian Naive Bayes progress diagnostics. */
export interface GaussianNBProgressMetrics {
	readonly varianceChange?: number;
	readonly zeroVarianceCount?: number;
}
/** Bernoulli Naive Bayes progress diagnostics. */
export interface BernoulliNBProgressMetrics {
	readonly prequentialLogLikelihood?: number;
	readonly scoredSamples?: number;
}
/** Multinomial Naive Bayes progress diagnostics. */
export interface MultinomialNBProgressMetrics {
	readonly prequentialCrossEntropy?: number;
	readonly scoredSamples?: number;
}
/** Support-vector progress diagnostics. */
export interface SVMProgressMetrics {
	readonly maxKktViolation?: number;
	readonly supportVectors?: number;
	readonly boundedSupportVectors?: number;
	readonly solverIterations?: number;
	readonly calibrating?: 0 | 1;
}

/** Progress metrics selected by algorithm. */
export type ProgressMetricsFor<A extends TrainingAlgorithm> = A extends 'pca-pipeline'
	? ProgressMetricsFor<PCAPipelineEstimatorRequest['algorithm']>
	: A extends 'linear-regression' | 'polynomial-regression'
		? LinearProgressMetrics
		: A extends 'logistic-regression'
			? LogisticRegressionProgressMetrics
			: A extends 'mlp-classifier'
				? MLPClassifierProgressMetrics
				: A extends 'mlp-regressor'
					? MLPRegressorProgressMetrics
					: A extends 'k-means'
						? KMeansProgressMetrics
						: A extends 'decision-tree-classifier' | 'decision-tree-regressor'
							? DecisionTreeProgressMetrics
							: A extends 'k-neighbors-classifier' | 'k-neighbors-regressor'
								? KNeighborsProgressMetrics
								: A extends 'gaussian-nb'
									? GaussianNBProgressMetrics
									: A extends 'bernoulli-nb'
										? BernoulliNBProgressMetrics
										: A extends 'multinomial-nb'
											? MultinomialNBProgressMetrics
											: A extends
														| 'support-vector-classifier'
														| 'support-vector-regressor'
												? SVMProgressMetrics
												: never;

/** Events emitted during a training run. */
/** Waiting for, or admitted after grant of, the origin's exclusive training lock.
 * Waiting snapshots and their counts are optional. Cancellation before admission may
 * end a run without started; `waitedMs` measures request to grant callback entry.
 * @example
 * ```ts
 * import type { TrainingQueueEvent } from 'web-ml';
 * const event: TrainingQueueEvent = { type: 'queue', state: 'waiting', runsAhead: 2 };
 * console.log(event.runsAhead);
 * ```
 */
export type TrainingQueueEvent =
	| {
			readonly type: 'queue';
			readonly state: 'waiting';
			/**
			 * Requests ahead in the origin's latest training-lock snapshot: its current holder
			 * plus earlier pending requests, including diagnostics and other library copies.
			 * Omitted when the lock manager cannot query. Snapshots are checked about once
			 * per second and emitted again when the count changes.
			 */
			readonly runsAhead?: number;
	  }
	| {
			readonly type: 'queue';
			readonly state: 'started';
			/**
			 * Milliseconds spent waiting for the lock. This run's orchestrator durationMs
			 * excludes the wait; page-side composition durations include it.
			 */
			readonly waitedMs: number;
	  };

export type TrainingEvent<A extends TrainingAlgorithm = TrainingAlgorithm> =
	| { readonly type: 'phase'; readonly phase: TrainingPhase }
	| TrainingQueueEvent
	| {
			readonly type: 'progress';
			readonly phase: TrainingPhase;
			readonly fraction: number;
			readonly completed: number;
			readonly total: number;
			readonly metrics?: ProgressMetricsFor<A>;
	  }
	| {
			readonly type: 'tuning-progress';
			/** Number of candidate evaluations completed so far. */
			readonly trialsCompleted: number;
			/** Maximum scheduled candidate evaluations for this search. */
			readonly totalTrials: number;
			/** Evaluations currently running or waiting for a worker slot. */
			readonly activeTrials: number;
			/** Current Hyperband rung; Random Search reports zero. */
			readonly rung: number;
			/** Best validation score observed so far. */
			readonly bestScore?: number;
	  }
	| {
			readonly type: 'warning';
			readonly code: 'reduced-performance-mode' | 'worker-retried';
			readonly message: string;
	  }
	| { readonly type: 'completed' }
	| { readonly type: 'cancelled' }
	| { readonly type: 'failed'; readonly error: TrainingFailure };

/** Handle returned synchronously for one queued or active command. */
export interface TrainingRun<A extends TrainingAlgorithm = TrainingAlgorithm> {
	readonly events: AsyncIterable<TrainingEvent<A>>;
	readonly result: Promise<TrainingRunResultFor<A>>;
	/**
	 * Run-level measurements, settled at the same moment as `result` (after hydration).
	 * Rejects with the same error as `result` on failure or cancellation; the library pre-handles
	 * that rejection, so callers who never read this promise see no unhandled-rejection warning.
	 */
	readonly trainingMetrics: Promise<TrainingMetrics>;
}

/** Training handle preserving the target algorithm of a tuning request. */
export interface TuningTrainingRun<TTarget extends BaseTrainingAlgorithm = BaseTrainingAlgorithm> {
	readonly events: AsyncIterable<TrainingEvent>;
	readonly result: Promise<TuningResult<TTarget>>;
	readonly trainingMetrics: Promise<TrainingMetrics>;
}

/** Portable result paired with the measurements taken while producing it.
 * @internal
 */
export interface TrainingOutcome {
	readonly result: TrainingResult;
	readonly trainingMetrics: TrainingMetrics;
	readonly validationMetrics?:
		| import('../metrics/types').ClassificationMetrics
		| import('../metrics/types').RegressionMetrics;
}

/** Internal result handle used between the orchestrator and its compute engine.
 * @internal
 */
export interface TrainingEngineRun {
	readonly events: AsyncIterable<TrainingEvent>;
	readonly outcome: Promise<TrainingOutcome>;
	readonly result: Promise<TrainingResult>;
	/** Orchestrator-side measurements; settles and rejects together with `result`. */
	readonly trainingMetrics: Promise<TrainingMetrics>;
	/** Resolves after cancellation cleanup and worker termination have finished. */
	readonly finished: Promise<void>;
}

/** Internal engine interface used only inside the orchestration worker.
 * @internal
 */
export interface TrainingEngine {
	train(request: TrainingRequest, options?: { signal?: AbortSignal }): TrainingEngineRun;
	getDiagnostics(): { readonly activeComputeWorkers: number; readonly queuedJobs: number };
}

/** Options accepted by a public training run. */
export interface TrainingRunOptions {
	/** Optional cancellation signal. */
	readonly signal?: AbortSignal;
	/** Explicit identity used to persist and look up this run's state. */
	readonly cacheKey?: string;
}

/** Cached completion returned by {@link TrainingClient.checkTrainingState}. */
export interface CompletedTrainingState {
	readonly status: 'completed';
	/** Portable result that was stored in IndexedDB. */
	readonly result: TrainingResult;
	/** Hydrated estimator or PCA result restored from the stored portable state. */
	readonly model: FittedModelFor<TrainingAlgorithm>;
	/** Frozen transformer restored from the stored snapshot; absent for dense and legacy records. */
	readonly preprocessor?: FittedTabularPreprocessor;
	/** Encoded feature names derived from the restored transformer; present with `preprocessor`. */
	readonly featureNamesOut?: readonly string[];
	/** Source-column mapping aligned with featureNamesOut. */
	readonly outputColumns?: readonly TabularOutputColumn[];
	readonly metrics?:
		| import('../metrics/types').ClassificationMetrics
		| import('../metrics/types').RegressionMetrics;
	/**
	 * Remove the cached result associated with the key passed to the state check.
	 *
	 * @returns A promise resolved after the cached result is deleted.
	 * @throws {TrainingError} If the orchestrator or IndexedDB cannot clear the entry.
	 * @example
	 * ```ts
	 * await state.clear();
	 * ```
	 */
	clear(): Promise<void>;
}

/** Interrupted run returned by {@link TrainingClient.checkTrainingState}. */
export interface IncompleteTrainingState {
	readonly status: 'incomplete';
	/**
	 * Restart training from the beginning using a caller-supplied request and batch stream.
	 *
	 * @param request - The original algorithm/options and a fresh batch stream.
	 * @param options - Optional cancellation signal.
	 * @returns A run resolving to a fitted model wrapper or a tuning result.
	 * @throws This method does not throw synchronously; failures reject `result`.
	 * @example
	 * ```ts
	 * const run = state.resume(request, { signal: controller.signal });
	 * const { model } = await run.result;
	 * ```
	 */
	resume<A extends TrainingAlgorithm>(
		request: TrainingRequestFor<A>,
		options?: Omit<TrainingRunOptions, 'cacheKey'>
	): TrainingRun<A>;
	/**
	 * Remove the interrupted marker associated with the key passed to the state check.
	 *
	 * @returns A promise resolved after the marker is deleted.
	 * @throws {TrainingError} If the orchestrator or IndexedDB cannot clear the entry.
	 * @example
	 * ```ts
	 * await state.clear();
	 * ```
	 */
	clear(): Promise<void>;
}

/** Browser training facade that serializes commands and hides worker management. */
export interface TrainingClient {
	/**
	 * Queue one command for background execution.
	 * Requests wait in origin-wide lock request order; a lost page's runs are released.
	 * Custom structural implementations must satisfy both overloads.
	 *
	 * @param request - Algorithm, data stream, and hyperparameters.
	 * @param options - Optional cancellation signal and persistent cache identity.
	 * @returns A run exposing its event stream and result promise.
	 * @throws This method does not throw synchronously; failures reject `result`.
	 * @example
	 * ```ts
	 * import { ArrayDatasetProvider, createTrainingClient } from 'web-ml';
	 * const data = new ArrayDatasetProvider(2, 1, 1, new Float64Array([1, 2]), new Float64Array([2, 4]));
	 * const run = createTrainingClient().train({ algorithm: 'linear-regression', data }, { signal: AbortSignal.timeout(30_000) });
	 * for await (const event of run.events) console.log(event);
	 * const result = await run.result;
	 * ```
	 */
	train<TTarget extends BaseTrainingAlgorithm>(
		request: HyperparameterTuningTrainingRequest<TTarget>,
		options?: TrainingRunOptions
	): TuningTrainingRun<TTarget>;
	train<A extends TrainingAlgorithm>(
		request: TrainingRequestFor<A>,
		options?: TrainingRunOptions
	): TrainingRun<A>;

	/**
	 * Check persistent state for an explicitly keyed training run.
	 *
	 * @param cacheKey - Stable application-provided identity for dataset and options.
	 * @returns False when no state exists, or a state object with resume/clear or cached result/model.
	 * @throws {TrainingError} If the orchestrator or IndexedDB cannot perform the lookup, or cached
	 *   model hydration fails.
	 * @example
	 * ```ts
	 * const state = await client.checkTrainingState('iris-logistic-v1');
	 * if (state && state.status === 'completed') console.log(state.model);
	 * ```
	 */
	checkTrainingState(
		cacheKey: string
	): Promise<false | IncompleteTrainingState | CompletedTrainingState>;
}
