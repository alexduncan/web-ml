import type { ClassificationLabel } from '../types';

export type MetricUnavailableReason =
	| 'not-requested' // complete-tier metric while completeMetrics is false
	| 'probabilities-unavailable' // SVC trained without probability: true
	| 'unseen-validation-labels' // validation labels absent from fitted classes_
	| 'undefined-for-validation-classes' // no defined ROC-AUC (needs P and N), or AP (needs P)
	| 'all-targets-zero' // MAPE
	| 'negative-targets' // MSLE / RMSLE
	| 'not-applicable' // adjusted R² for an ineligible estimator
	| 'insufficient-degrees-of-freedom'; // adjusted R² with n - p - 1 <= 0
export type MetricValue<T> =
	| { readonly available: true; readonly value: T }
	| { readonly available: false; readonly reason: MetricUnavailableReason };
export type ProbabilitySource =
	'native' | 'leaf-frequency' | 'neighbor-vote' | 'network-output' | 'platt';
export type RankingScoreSource = 'probability' | 'decision-function';

export interface EvaluationOptions {
	readonly completeMetrics?: boolean;
}
export interface ClassifierEvaluationOptions extends EvaluationOptions {
	readonly positiveLabel?: ClassificationLabel;
}
export interface RegressionEvaluationInput extends EvaluationOptions {
	readonly yTrue: Float64Array;
	readonly yPred: Float64Array;
	readonly sampleCount: number;
	readonly outputCount: number;
	readonly adjustedR2FeatureCount?: number;
}
export type ClassificationEvaluationInput =
	| (ClassifierEvaluationOptions & {
			readonly task: 'single-label';
			readonly classes: readonly ClassificationLabel[];
			readonly yTrue: readonly ClassificationLabel[];
			readonly yPred: readonly ClassificationLabel[];
			readonly probabilities?: Float64Array;
			readonly probabilitySource?: ProbabilitySource;
			readonly binaryDecisionScores?: Float64Array;
	  })
	| (EvaluationOptions & {
			readonly task: 'multi-label';
			readonly classes: readonly ClassificationLabel[];
			readonly yTrue: Uint8Array;
			readonly yPred: Uint8Array;
			readonly probabilities?: Float64Array;
	  });

interface SingleLabelMetricsBase {
	readonly sampleCount: number;
	readonly classes: readonly ClassificationLabel[]; // fitted order for one model, configured order for pooled CV
	readonly unseenLabels: readonly ClassificationLabel[];
	readonly labels: readonly ClassificationLabel[]; // classes, then unseenLabels
	readonly confusionMatrix: Uint32Array; // row-major labels.length²; rows = true, columns = predicted
	readonly support: Uint32Array; // true-row count per label
	readonly accuracy: number; // exact label match, unseen rows count as wrong
	readonly matthewsCorrelation: number;
	readonly probabilitySource?: ProbabilitySource; // absent when no probabilities exist for the full row set
	readonly rankingScoreSource?: RankingScoreSource;
	readonly logLoss: MetricValue<number>;
	readonly brierScore: MetricValue<number>;
	readonly rocAuc: MetricValue<number>;
	readonly averagePrecision: MetricValue<number>;
}
export interface BinaryClassificationMetrics extends SingleLabelMetricsBase {
	readonly task: 'binary'; // classes.length === 1 or 2; positive-vs-rest counts
	readonly positiveLabel: ClassificationLabel;
	readonly precision: number;
	readonly recall: number;
	readonly f1: number;
	readonly truePositiveRate: number;
	readonly trueNegativeRate: number;
	readonly falsePositiveRate: number;
	readonly falseNegativeRate: number;
}
export interface MulticlassClassificationMetrics extends SingleLabelMetricsBase {
	readonly task: 'multiclass'; // classes.length > 2
	readonly precision: number;
	readonly recall: number;
	readonly f1: number; // macro over labels
	readonly precisionPerClass: Float32Array;
	readonly recallPerClass: Float32Array;
	readonly f1PerClass: Float32Array;
	readonly truePositiveRate: Float32Array;
	readonly trueNegativeRate: Float32Array; // one-vs-rest, labels order
	readonly falsePositiveRate: Float32Array;
	readonly falseNegativeRate: Float32Array;
	readonly rocAucPerClass: MetricValue<Float32Array>; // NaN where a class lacks positives or negatives
	readonly averagePrecisionPerClass: MetricValue<Float32Array>; // NaN where a class lacks positives
}
export interface MultiLabelClassificationMetrics {
	readonly task: 'multi-label';
	readonly sampleCount: number;
	readonly labels: readonly ClassificationLabel[]; // indicator column order
	readonly accuracy: number; // exact-set match
	readonly labelAccuracy: number; // element-wise match (1 − Hamming loss)
	readonly support: Uint32Array; // positives per label
	readonly labelConfusion: Uint32Array; // row-major [labels.length, 4]: TP, FP, FN, TN
	readonly precision: number;
	readonly recall: number;
	readonly f1: number;
	readonly matthewsCorrelation: number; // macro
	readonly precisionPerLabel: Float32Array;
	readonly recallPerLabel: Float32Array;
	readonly f1PerLabel: Float32Array;
	readonly matthewsCorrelationPerLabel: Float32Array;
	readonly truePositiveRate: Float32Array;
	readonly trueNegativeRate: Float32Array;
	readonly falsePositiveRate: Float32Array;
	readonly falseNegativeRate: Float32Array;
	readonly probabilitySource?: 'native'; // present with indicator probabilities
	readonly rankingScoreSource?: 'probability';
	readonly logLoss: MetricValue<number>;
	readonly brierScore: MetricValue<number>; // element-wise means
	readonly rocAuc: MetricValue<number>;
	readonly averagePrecision: MetricValue<number>; // macro over defined labels
	readonly rocAucPerLabel: MetricValue<Float32Array>;
	readonly averagePrecisionPerLabel: MetricValue<Float32Array>;
}
export type ClassificationMetrics =
	BinaryClassificationMetrics | MulticlassClassificationMetrics | MultiLabelClassificationMetrics;

export interface RegressionMetrics {
	readonly task: 'regression';
	readonly sampleCount: number;
	readonly outputCount: number;
	readonly meanSquaredError: number;
	readonly rootMeanSquaredError: number;
	readonly meanAbsoluteError: number;
	readonly r2: number;
	readonly explainedVariance: number;
	readonly maxError: number;
	readonly meanAbsolutePercentageError: MetricValue<number>;
	readonly mapeExcludedCount: number;
	readonly meanSquaredLogarithmicError: MetricValue<number>;
	readonly rootMeanSquaredLogarithmicError: MetricValue<number>;
	readonly medianAbsoluteError: MetricValue<number>; // complete tier
	readonly adjustedR2: MetricValue<number>;
	readonly perOutput?: RegressionPerOutputMetrics; // present when outputCount > 1
}
export interface RegressionPerOutputMetrics {
	readonly meanSquaredError: Float32Array;
	readonly rootMeanSquaredError: Float32Array;
	readonly meanAbsoluteError: Float32Array;
	readonly r2: Float32Array;
	readonly explainedVariance: Float32Array;
	readonly maxError: Float32Array;
	readonly mapeExcludedCount: Uint32Array;
	readonly meanAbsolutePercentageError?: Float32Array;
	readonly meanSquaredLogarithmicError?: Float32Array;
	readonly rootMeanSquaredLogarithmicError?: Float32Array;
	readonly medianAbsoluteError?: Float32Array;
}
