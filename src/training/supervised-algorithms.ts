import type { PCAPipelineEstimatorRequest } from './types';

/** Classifier families supported by nested cross-validation. */
export type NestedCVClassifier =
	| 'logistic-regression'
	| 'mlp-classifier'
	| 'decision-tree-classifier'
	| 'k-neighbors-classifier'
	| 'gaussian-nb'
	| 'multinomial-nb'
	| 'bernoulli-nb'
	| 'support-vector-classifier';

/** Regressor families supported by nested cross-validation. */
export type NestedCVRegressor =
	| 'linear-regression'
	| 'polynomial-regression'
	| 'mlp-regressor'
	| 'decision-tree-regressor'
	| 'k-neighbors-regressor'
	| 'support-vector-regressor';

/** Supervised estimator families supported by nested cross-validation. */
export type NestedCVAlgorithm = NestedCVClassifier | NestedCVRegressor | 'pca-pipeline';

/** @internal */
export const CROSS_VALIDATION_ALGORITHMS = [
	'logistic-regression',
	'mlp-classifier',
	'decision-tree-classifier',
	'k-neighbors-classifier',
	'gaussian-nb',
	'multinomial-nb',
	'bernoulli-nb',
	'support-vector-classifier',
	'linear-regression',
	'polynomial-regression',
	'mlp-regressor',
	'decision-tree-regressor',
	'k-neighbors-regressor',
	'support-vector-regressor'
] as const;
/** @internal */
export const HOLDOUT_ALGORITHMS = CROSS_VALIDATION_ALGORITHMS.slice(0, 8);
/** @internal */
export const NESTED_CV_ALGORITHMS = [
	...CROSS_VALIDATION_ALGORITHMS,
	'pca-pipeline'
] as const satisfies readonly NestedCVAlgorithm[];
/** @internal */
export const PCA_PIPELINE_ESTIMATOR_ALGORITHMS = [
	'logistic-regression',
	'mlp-classifier',
	'decision-tree-classifier',
	'k-neighbors-classifier',
	'gaussian-nb',
	'bernoulli-nb',
	'support-vector-classifier',
	'linear-regression',
	'polynomial-regression',
	'mlp-regressor',
	'decision-tree-regressor',
	'k-neighbors-regressor',
	'support-vector-regressor'
] as const satisfies readonly PCAPipelineEstimatorRequest['algorithm'][];
/** @internal */
type Complete<T extends true> = T;
/** @internal */
type NestedCoverage = Complete<
	Exclude<NestedCVAlgorithm, (typeof NESTED_CV_ALGORITHMS)[number]> extends never ? true : false
>;
/** @internal */
type EstimatorCoverage = Complete<
	Exclude<
		PCAPipelineEstimatorRequest['algorithm'],
		(typeof PCA_PIPELINE_ESTIMATOR_ALGORITHMS)[number]
	> extends never
		? true
		: false
>;
/** @internal */
export type { NestedCoverage, EstimatorCoverage };

/** Classify one algorithm discriminator as a classifier family.
 * @param algorithm - Estimator family discriminator.
 * @returns True for classification estimators.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const isClassification = isClassifier('mlp-classifier');
 * ```
 * @internal
 */
export function isClassifier(algorithm: NestedCVAlgorithm, pipelineEstimator?: string): boolean {
	if (algorithm === 'pca-pipeline') algorithm = pipelineEstimator as NestedCVAlgorithm;
	if (!algorithm) return false;
	return (
		algorithm === 'logistic-regression' ||
		algorithm.endsWith('classifier') ||
		algorithm === 'gaussian-nb' ||
		algorithm === 'multinomial-nb' ||
		algorithm === 'bernoulli-nb'
	);
}
