import type { ClassificationLabel } from '../types';
import type { PCAOptions } from '../models/dimensionality-reduction';
import type {
	DatasetProvider,
	TrainingData,
	TrainingTensor,
	NonTuningTrainingRequest,
	PCAPipelineEstimatorRequest
} from './types';
import type { TabularOutputColumn, TabularPreprocessingOptions } from './tabular-preprocessing';
import type { StratifiedPartitionIssue, StratifiedPartitionRequest } from './partition-feasibility';
import type { InputScaleSensitivity } from './input-scale-sensitivity';

type OrdinaryModel<R> = R extends { readonly algorithm: infer A; readonly options?: infer O }
	? { readonly algorithm: A; readonly options?: O }
	: never;
/** Model information used by the diagnostics rules without fitting a model. */
export type DatasetDiagnosticsModel =
	| OrdinaryModel<Exclude<NonTuningTrainingRequest, { readonly algorithm: 'pca-pipeline' }>>
	| {
			readonly algorithm: 'pca-pipeline';
			readonly pcaOptions?: PCAOptions;
			readonly estimator?: { readonly algorithm: PCAPipelineEstimatorRequest['algorithm'] };
	  };

/** Dataset Diagnostics Thresholds. */
export interface DatasetDiagnosticsThresholds {
	readonly scaleRatio?: number; // default 10; finite > 1
	readonly correlation?: number; // default 0.8; in (0, 1]; compared with |r|
	readonly vif?: number; // default 5; finite > 1
	readonly dimensionalityRatio?: number; // default 0.5; in (0, 1)
	readonly minEventsPerVariable?: number; // default 10; finite > 0
	readonly imbalanceRatio?: number; // default 3; finite >= 1
	readonly rareLevelMinFrequency?: number; // default 5; integer >= 1 (count) or in (0, 1) (fraction of n)
	readonly oneHotWidth?: number; // default 20; integer >= 2
	readonly highMissingRate?: number; // default 0.5; in (0, 1]
}

/** Dataset Diagnostics Limits. */
export interface DatasetDiagnosticsLimits {
	readonly maxCorrelationColumns?: number; // default 200; integer >= 2
	readonly maxVifColumns?: number; // default 50; integer >= 2
}

/** Dataset Diagnostics Request. */
export interface DatasetDiagnosticsRequest {
	readonly data: DatasetProvider | TrainingData;
	readonly preprocessing?: TabularPreprocessingOptions;
	readonly classLabels?: readonly ClassificationLabel[];
	readonly model?: DatasetDiagnosticsModel;
	readonly partition?: StratifiedPartitionRequest;
	readonly thresholds?: DatasetDiagnosticsThresholds;
	readonly limits?: DatasetDiagnosticsLimits;
}

/** Dataset Diagnostics Options. */
export interface DatasetDiagnosticsOptions {
	readonly signal?: AbortSignal;
}

/** Numeric Column Summary. */
export interface NumericColumnSummary {
	readonly index: number; // source column index
	readonly name: string | null; // preprocessing column name; null for dense data
	readonly kind: 'numeric';
	readonly missingCount: number;
	readonly missingRate: number; // missingCount / n (n >= 1)
	readonly observedCount: number;
	readonly mean: number | null;
	readonly standardDeviation: number | null; // population (ddof = 0)
	readonly min: number | null;
	readonly q1: number | null;
	readonly median: number | null;
	readonly q3: number | null;
	readonly max: number | null;
	readonly iqr: number | null;
}

/** Categorical Column Summary. */
export interface CategoricalColumnSummary {
	readonly index: number;
	readonly name: string;
	readonly kind: 'categorical';
	readonly missingCount: number;
	readonly missingRate: number;
	readonly observedCount: number;
	readonly levelCount: number; // levels with count > 0
	readonly levels: readonly { readonly label: ClassificationLabel; readonly count: number }[]; // transport-dictionary order, count > 0 only
	readonly rareLevelCount: number;
	readonly encoding: 'one-hot' | 'ordinal';
	readonly infrequentLevelCount: number; // fitted one-hot grouping; 0 for ordinal
	readonly encodedWidth: number; // outputColumns with this sourceIndex, indicator included
}

/** Datetime Column Summary. */
export interface DatetimeColumnSummary {
	readonly index: number;
	readonly name: string;
	readonly kind: 'datetime';
	readonly missingCount: number;
	readonly missingRate: number;
	readonly observedCount: number;
	readonly min: number | null; // observed epoch milliseconds, before imputation
	readonly max: number | null;
	readonly timeZone: string; // resolved supplied time zone from the fitted state
	readonly encodedWidth: number; // all outputColumns for this source, including indicator
}

/** Dataset Column Summary. */
export type DatasetColumnSummary =
	NumericColumnSummary | CategoricalColumnSummary | DatetimeColumnSummary;

/** Dataset Correlation. */
export interface DatasetCorrelation {
	readonly columns: readonly number[]; // source indices, ascending
	readonly matrix: TrainingTensor<Float64Array>; // shape [k, k]
	readonly rowsUsed: number;
}

/** Dataset Variance Inflation. */
export interface DatasetVarianceInflation {
	readonly columns: readonly number[]; // same order as DatasetCorrelation.columns
	readonly values: Float64Array; // VIF per column; Infinity for perfect collinearity
}

/** Dataset Excluded Column. */
export interface DatasetExcludedColumn {
	readonly index: number;
	readonly reason: 'constant' | 'no-observed-values';
}

/** Dataset Dimensionality. */
export interface DatasetDimensionality {
	readonly rowCount: number; // n
	readonly sourceColumnCount: number; // featureCount
	readonly encodedColumnCount: number; // p_eff
	readonly featureNamesOut: readonly string[] | null; // null without preprocessing
	readonly outputColumns: readonly TabularOutputColumn[] | null;
	readonly minTrainingRows: number | null; // null: infeasible (partitionIssue set) or fewer than two resolved labels for k-fold/nested (partitionIssue null)
	readonly partitionStratified: boolean | null; // null without partition
	readonly partitionIssue: StratifiedPartitionIssue | null;
	readonly minorityClassCount: number | null; // classification only
	readonly eventsPerVariable: number | null; // minorityClassCount / p_eff
}

/** Dataset Class Balance. */
export interface DatasetClassBalance {
	readonly labels: readonly ClassificationLabel[]; // classLabels, or inferred integer codes 0..max(target)
	readonly counts: readonly number[]; // aligned with labels
	readonly minorityClassIndex: number; // first index of the smallest count
	readonly majorityClassIndex: number; // first index of the largest count
	readonly imbalanceRatio: number; // max / min; Infinity when a declared class is empty
}

/** Dataset Finding Code. */
export type DatasetFindingCode =
	| 'missing-without-imputation'
	| 'high-missing-rate'
	| 'missing-values'
	| 'constant-column'
	| 'scale-disparity'
	| 'perfect-collinearity'
	| 'high-vif'
	| 'high-correlation'
	| 'correlation-skipped'
	| 'vif-skipped'
	| 'vif-insufficient-rows'
	| 'features-exceed-rows'
	| 'features-approach-rows'
	| 'low-events-per-variable'
	| 'single-observed-class'
	| 'empty-class'
	| 'class-imbalance'
	| 'large-one-hot-expansion'
	| 'rare-levels';

/** Dataset Finding. */
export interface DatasetFinding {
	readonly code: DatasetFindingCode;
	readonly severity: 'info' | 'warning';
	readonly columns: readonly number[]; // source column indices, ascending unless stated
	readonly classIndex?: number;
	readonly value: number;
	readonly threshold: number | null;
}

/** Dataset Diagnostics. */
export interface DatasetDiagnostics {
	readonly columns: readonly DatasetColumnSummary[]; // source order
	readonly excludedFromCorrelation: readonly DatasetExcludedColumn[];
	readonly correlation: DatasetCorrelation | null;
	readonly varianceInflation: DatasetVarianceInflation | null;
	readonly scale: {
		readonly ratio: number;
		readonly largestColumn: number;
		readonly smallestColumn: number;
	} | null; // null with fewer than two value columns of SD > 0
	readonly inputScaleSensitivity: InputScaleSensitivity | null; // null without model
	readonly dimensionality: DatasetDimensionality;
	readonly classBalance: DatasetClassBalance | null; // null unless classLabels or a classifier model
	readonly thresholds: Required<DatasetDiagnosticsThresholds>;
	readonly limits: Required<DatasetDiagnosticsLimits>;
	readonly findings: readonly DatasetFinding[];
}
