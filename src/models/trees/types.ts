import type { ClassWeight } from '../../types';

/** Impurity criteria for decision tree classification splits. */
export type TreeSplitCriterionClf = 'gini' | 'entropy' | 'log_loss';

/** Loss criteria for decision tree regression splits. */
export type TreeSplitCriterionReg = 'squared_error' | 'friedman_mse' | 'absolute_error' | 'poisson';

/**
 * Common structural hyperparameters for decision trees.
 *
 * @example
 * ```ts
 * import type { BaseTreeOptions } from 'web-ml';
 * const options: BaseTreeOptions = { minSamplesLeaf: 0.1, maxLeafNodes: 8, ccpAlpha: 0.01 };
 * console.log(options);
 * ```
 */
export interface BaseTreeOptions {
	/** Model input indices, or ordinal source-column names when preprocessing is enabled. Default: `null`.
	 * @example
	 * ```ts
	 * const options: BaseTreeOptions = { categoricalFeatures: [0, 2] };
	 * const source: BaseTreeOptions = { categoricalFeatures: { sourceColumns: ['group'] } };
	 * console.log(options.categoricalFeatures);
	 * console.log(source.categoricalFeatures);
	 * ```
	 */
	categoricalFeatures?: readonly number[] | { readonly sourceColumns: readonly string[] } | null;
	/** Maximum tree depth; null indicates unbounded growth until pure leaves. Default: `null`. */
	maxDepth?: number | null;
	/** Integer ≥ 2, or fraction in (0, 1), resolved to max(2, ceil(fraction × fit rows)). Default: `2`. */
	minSamplesSplit?: number;
	/** Integer ≥ 1, or fraction in (0, 1), resolved to ceil(fraction × fit rows). Default: `1`. */
	minSamplesLeaf?: number;
	/** A node will be split if this split induces a decrease of the impurity >= this value. Default: `0.0`. */
	minImpurityDecrease?: number;
	/** Finite non-negative cost-complexity pruning parameter. Zero disables pruning. Default: `0`. */
	ccpAlpha?: number;
	/** Integer ≥ 2 leaf budget, or null for depth-first growth. Default: `null`. */
	maxLeafNodes?: number | null;
}

/** Configuration options for DecisionTreeClassifier. */
export interface DecisionTreeClassifierOptions extends BaseTreeOptions {
	/** Impurity criterion to measure split quality. Default: `'gini'`. */
	criterion?: TreeSplitCriterionClf;
	/** Class-label weights, `'balanced'`, or null. Default: `null`. */
	classWeight?: ClassWeight;
}

/** Weakest-link pruning sequence of a fitted decision tree. */
export interface CostComplexityPruningPath {
	/** Non-decreasing effective alphas, beginning with zero. */
	readonly ccpAlphas: Float64Array;
	/** Total weighted leaf impurity at each step. */
	readonly impurities: Float64Array;
	/** Leaf count at each step, ending at one. */
	readonly nLeaves: Uint32Array;
}

/** Configuration options for DecisionTreeRegressor. */
export interface DecisionTreeRegressorOptions extends BaseTreeOptions {
	/** Loss criterion to measure split quality. Default: `'squared_error'`. */
	criterion?: TreeSplitCriterionReg;
}
