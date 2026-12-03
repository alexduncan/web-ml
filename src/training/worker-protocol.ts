import type { ActivationFunction } from '../models/neural-networks/_base';
import type { ClassificationLabel } from '../types';
import type {
	SVCOptions,
	SVROptions,
	SVMModelState
} from '../models/support-vector-machines/types';

/** Earlier-chunk probabilities used only for internal prequential scoring. */
export interface NaiveBayesScoring {
	readonly algorithm: 'bernoulli-nb' | 'multinomial-nb';
	readonly active: Uint8Array;
	readonly featureLogProb: Float64Array;
	readonly negFeatureLogProb?: Float64Array;
	readonly classLogPrior?: Float64Array;
}

/** Dense numeric model state for one MLP. */
export interface MLPStatePayload {
	readonly layerSizes: readonly number[];
	readonly parameters: Float64Array;
}

/** Tasks understood by the numerical worker executor. */
export type WorkerTask =
	| { readonly kind: 'warmup' }
	| {
			readonly kind: 'tree-split-candidates';
			readonly mode: 'classification' | 'regression';
			readonly features: Float64Array;
			readonly targets: Float64Array;
			readonly rows: number;
			readonly columns: number;
			readonly featureStart: number;
			readonly featureEnd: number;
			readonly classCount: number;
			readonly criterion:
				| 'gini'
				| 'entropy'
				| 'log_loss'
				| 'squared_error'
				| 'friedman_mse'
				| 'absolute_error'
				| 'poisson';
			readonly minSamplesLeaf: number;
			readonly classWeights?: Float64Array;
			readonly categoricalMask?: Uint8Array;
	  }
	| {
			readonly kind: 'knn-build-index';
			readonly features: Float64Array;
			readonly rows: number;
			readonly columns: number;
			readonly algorithm: 'kd_tree' | 'ball_tree';
			readonly leafSize: number;
			readonly metric: import('../models/distance-based/types').DistanceMetric;
			readonly p: number;
			readonly liveMetrics: boolean;
	  }
	| {
			readonly kind: 'knn-prepare';
			readonly features: Float64Array;
			readonly targets: Float64Array;
			readonly rows: number;
			readonly columns: number;
	  }
	| {
			readonly kind: 'polynomial-expand';
			readonly features: Float64Array;
			readonly rows: number;
			readonly columns: number;
			readonly options: Record<string, unknown>;
	  }
	| {
			readonly kind: 'naive-bayes-stats';
			readonly algorithm: 'gaussian-nb' | 'multinomial-nb' | 'bernoulli-nb';
			readonly features: Float64Array;
			readonly targets: Float64Array;
			readonly rows: number;
			readonly columns: number;
			readonly classCount: number;
			readonly classOrder: Uint32Array;
			readonly binarize: number | null;
			readonly scoring?: NaiveBayesScoring;
	  }
	| {
			readonly kind: 'linear-gradient';
			readonly features: Float64Array;
			readonly targets: Float64Array;
			readonly rows: number;
			readonly columns: number;
			readonly totalRows: number;
			readonly weights: Float64Array;
			readonly bias: number;
	  }
	| {
			readonly kind: 'linear-ols-statistics';
			readonly features: Float64Array;
			readonly targets: Float64Array;
			readonly rows: number;
			readonly columns: number;
	  }
	| {
			readonly kind: 'linear-ols-solve';
			readonly statistics: Float64Array;
			readonly rows: number;
			readonly columns: number;
			readonly fitIntercept: boolean;
			readonly regularization: number;
			readonly unregularizedFeatures?: Uint32Array;
	  }
	| {
			/** One row-shard QR factorization. Output is padded R, Qᵀy, and ||y||². */
			readonly kind: 'linear-qr-partial';
			readonly features: Float64Array;
			readonly targets: Float64Array;
			readonly rows: number;
			readonly columns: number;
			readonly fitIntercept: boolean;
	  }
	| {
			/** Singular-value condition of the unregularized stacked QR factors. */
			readonly kind: 'linear-condition-number';
			readonly partials: readonly Float64Array[];
			readonly fitRows: number;
			readonly designColumns: number;
	  }
	| {
			/** Deterministically reduce QR partials and solve the regularized least-squares problem. */
			readonly kind: 'linear-qr-solve';
			readonly partials: readonly Float64Array[];
			readonly rows: number;
			readonly columns: number;
			readonly fitIntercept: boolean;
			readonly regularization: number;
			readonly unregularizedFeatures?: Uint32Array;
			readonly rankTolerance: number;
	  }
	| {
			readonly kind: 'logistic-gradient';
			readonly features: Float64Array;
			readonly targets: Float64Array;
			readonly sampleWeights: Float64Array;
			readonly normalizers: Float64Array;
			readonly rows: number;
			readonly columns: number;
			readonly outputs: number;
			readonly weights: Float64Array;
			readonly biases: Float64Array;
	  }
	| {
			/**
			 * Multinomial (softmax) data-term gradient. Fields are identical to `logistic-gradient`;
			 * targets are one-hot rows and `sampleWeights`/`normalizers` use the single-label encoding.
			 */
			readonly kind: 'softmax-gradient';
			readonly features: Float64Array;
			readonly targets: Float64Array;
			readonly sampleWeights: Float64Array;
			readonly normalizers: Float64Array;
			readonly rows: number;
			readonly columns: number;
			readonly outputs: number;
			readonly weights: Float64Array;
			readonly biases: Float64Array;
	  }
	| {
			readonly kind: 'logistic-update';
			readonly state: Float64Array;
			readonly partials: readonly Float64Array[];
			readonly columns: number;
			readonly outputs: number;
			readonly learningRate: number;
			readonly l1Rate: number;
			readonly l2Rate: number;
			readonly fitIntercept: boolean;
	  }
	| {
			readonly kind: 'mlp-initialize';
			readonly layerSizes: readonly number[];
			readonly randomState?: number;
	  }
	| {
			readonly kind: 'mlp-gradient';
			readonly mode: 'regression' | 'classification';
			readonly binaryClassification: boolean;
			readonly activation: ActivationFunction;
			readonly features: Float64Array;
			readonly targets: Float64Array;
			readonly rows: number;
			readonly columns: number;
			readonly targetCount: number;
			readonly totalRows: number;
			readonly state: MLPStatePayload;
			/** Append fit-subset scoring statistics to the gradient output. */
			readonly liveStatistics?: boolean;
	  }
	| {
			/** Reduce seeded shard gradients and apply the shared proximal SGD update contract. */
			readonly kind: 'optimizer-update';
			readonly state: Float64Array;
			readonly partials: readonly Float64Array[];
			readonly parameterCount: number;
			readonly learningRate: number;
			readonly lossDivisor: number;
			readonly l1Rate: number;
			readonly l2Rate: number;
			readonly unregularizedParameters?: Uint32Array;
	  }
	| {
			/** Reduce full-batch gradients and apply one portable Adam update. */
			readonly kind: 'adam-update';
			readonly state: Float64Array;
			readonly partials: readonly Float64Array[];
			readonly parameterCount: number;
			readonly learningRate: number;
			readonly lossDivisor: number;
			readonly l1Rate: number;
			readonly l2Rate: number;
			readonly firstMoment: Float64Array;
			readonly secondMoment: Float64Array;
			readonly step: number;
			readonly unregularizedParameters?: Uint32Array;
	  }
	| {
			/** One L-BFGS step with a bounded Armijo backtracking line search. */
			readonly kind: 'logistic-lbfgs-step';
			readonly features: Float64Array;
			readonly targets: Float64Array;
			readonly sampleWeights: Float64Array;
			readonly normalizers: Float64Array;
			readonly rows: number;
			readonly columns: number;
			readonly outputs: number;
			readonly state: Float64Array;
			readonly historyS: Float64Array;
			readonly historyY: Float64Array;
			readonly historyRho: Float64Array;
			readonly historyCount: number;
			readonly l2Rate: number;
			readonly fitIntercept: boolean;
			/** Objective family; absent means `'ovr'`. */
			readonly objective?: 'ovr' | 'multinomial';
	  }
	| {
			/** One complete cyclic proximal-Newton coordinate sweep for logistic regression. */
			readonly kind: 'logistic-coordinate-sweep';
			readonly features: Float64Array;
			readonly targets: Float64Array;
			readonly sampleWeights: Float64Array;
			readonly normalizers: Float64Array;
			readonly rows: number;
			readonly columns: number;
			readonly outputs: number;
			readonly state: Float64Array;
			readonly l1Rate: number;
			readonly l2Rate: number;
			readonly fitIntercept: boolean;
			/** Objective family; absent means `'ovr'`. */
			readonly objective?: 'ovr' | 'multinomial';
	  }
	| {
			readonly kind: 'kmeans-initialize';
			readonly features: Float64Array;
			readonly rows: number;
			readonly columns: number;
			readonly clusters: number;
			readonly randomState: number;
	  }
	| {
			readonly kind: 'kmeans-assign';
			readonly features: Float64Array;
			readonly rows: number;
			readonly rowOffset: number;
			readonly includeCandidates: boolean;
			readonly columns: number;
			readonly centers: Float64Array;
			readonly clusters: number;
	  }
	| {
			readonly kind: 'kmeans-reduce';
			readonly partials: readonly Float64Array[];
			readonly shardRows: Uint32Array;
			readonly centers: Float64Array;
			readonly clusters: number;
			readonly columns: number;
	  }
	| {
			readonly kind: 'pca-moments';
			readonly features: Float64Array;
			readonly rows: number;
			readonly columns: number;
	  }
	| {
			readonly kind: 'pca-prepare';
			readonly partials: readonly Float64Array[];
			readonly rows: number;
			readonly columns: number;
			readonly scale: boolean;
	  }
	| {
			readonly kind: 'pca-covariance';
			readonly features: Float64Array;
			readonly rows: number;
			readonly columns: number;
			readonly mean: Float64Array;
			readonly standardDeviation: Float64Array;
			readonly center: boolean;
			readonly scale: boolean;
	  }
	| {
			readonly kind: 'pca-decompose';
			readonly partials: readonly Float64Array[];
			readonly rows: number;
			readonly columns: number;
			readonly components: number;
			readonly mean: Float64Array;
			readonly center: boolean;
	  }
	| {
			readonly kind: 'pca-transform';
			readonly features: Float64Array;
			readonly rows: number;
			readonly columns: number;
			readonly components: Float64Array;
			readonly componentCount: number;
			readonly mean: Float64Array;
			readonly standardDeviation: Float64Array;
			readonly center: boolean;
			readonly scale: boolean;
	  };

/** Full-dataset SVM task; LIBSVM training is dispatched to one worker slot. */
export type SVMWorkerTask =
	| {
			readonly kind: 'svc-train';
			readonly liveMetrics?: boolean;
			readonly features: Float64Array;
			readonly targets: Float64Array;
			readonly rows: number;
			readonly columns: number;
			readonly options: SVCOptions;
			readonly classLabels: readonly ClassificationLabel[];
	  }
	| {
			readonly kind: 'svr-train';
			readonly liveMetrics?: boolean;
			readonly features: Float64Array;
			readonly targets: Float64Array;
			readonly rows: number;
			readonly columns: number;
			readonly options: SVROptions;
	  };

export type WorkerExecutionTask = WorkerTask | SVMWorkerTask;

/** Runtime initialized by one worker slot. */
export type WorkerRuntime = 'numeric' | 'svm';

/** A tree-shaken compute-worker bundle for one related group of algorithms. */
export type WorkerProfile =
	| 'linear'
	| 'logistic'
	| 'mlp'
	| 'clustering'
	| 'pca'
	| 'tree'
	| 'neighbors'
	| 'naive-bayes'
	| 'svm';

/** Message used to initialize a worker's private WASM runtime. */
export interface WorkerInitMessage {
	readonly type: 'initialize';
	readonly version: 2;
	readonly runtime?: WorkerRuntime;
}

/** Shared result slot tagged with the task identifiers that own it. */
export interface WorkerOutputSlot {
	readonly runId: number;
	readonly taskId: number;
	readonly iteration: number;
	readonly attempt: number;
	readonly values: Float64Array;
}

/** Versioned worker command with stale-response identifiers. */
export interface WorkerExecuteMessage {
	readonly type: 'execute';
	readonly version: 2;
	readonly runId: number;
	readonly taskId: number;
	readonly iteration: number;
	readonly attempt: number;
	readonly task: WorkerExecutionTask;
	/** True when the task replies with portable SVM model state instead of numeric values. */
	readonly modelResult?: boolean;
	readonly output?: WorkerOutputSlot;
	readonly cancelFlag?: Int32Array;
}

/** Cooperative cancellation notification. */
export interface WorkerCancelMessage {
	readonly type: 'cancel';
	readonly version: 2;
	readonly runId: number;
}

/** Every command accepted by the worker shell. */
export type WorkerRequestMessage = WorkerInitMessage | WorkerExecuteMessage | WorkerCancelMessage;

/** Internal numeric snapshot emitted by a compute task. */
export interface WorkerProgressUpdate {
	readonly completed: number;
	readonly total: number;
	readonly metrics?: Readonly<Record<string, number>>;
	readonly force?: boolean;
}

/** Every reply emitted by the worker shell. */
export type WorkerResponseMessage =
	| { readonly type: 'ready'; readonly version: 2 }
	| ({
			readonly type: 'progress';
			readonly version: 2;
			readonly runId: number;
			readonly taskId: number;
			readonly iteration: number;
			readonly attempt: number;
	  } & WorkerProgressUpdate)
	| {
			readonly type: 'cancelled';
			readonly version: 2;
			readonly runId: number;
			readonly taskId: number;
			readonly iteration: number;
			readonly attempt: number;
	  }
	| {
			readonly type: 'result';
			readonly version: 2;
			readonly runId: number;
			readonly taskId: number;
			readonly iteration: number;
			readonly attempt: number;
			readonly values?: Float64Array;
			readonly model?: SVMModelState;
	  }
	| {
			readonly type: 'error';
			readonly version: 2;
			readonly runId: number;
			readonly taskId: number;
			readonly iteration: number;
			readonly attempt: number;
			readonly message: string;
	  };
