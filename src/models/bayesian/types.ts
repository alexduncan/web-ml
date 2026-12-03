import type { ClassPrior } from '../../types';

/**
 * Configuration options for Gaussian Naive Bayes classifier.
 */
export interface GaussianNBOptions {
	/**
	 * Prior probabilities of the classes. If specified, the priors are not
	 * adjusted according to the data, and the supplied values are used as given
	 * (they are not rescaled to sum to one; normalised probabilities are recommended).
	 *
	 * Provide one finite, non-negative number for every **observed** class of the fitting rows.
	 * Position `i` belongs to the `i`th distinct observed label in portable order: booleans
	 * (`false`, `true`), then finite numbers ascending, then strings by UTF-16 code units.
	 * For example `[2, 10]`, `['B', 'a']` and `[false, true, 2, 10, '10', '2']`. Fitting only the
	 * labels `10` and `2` with `[0.8, 0.2]` therefore gives label `2` the prior `0.8`.
	 * A plain or null-prototype record can instead use `String(label)` keys.
	 * Every own enumerable key must match exactly one class label and every observed class
	 * needs an entry. At least one observed prior must be positive. A zero prior gives
	 * an exact zero posterior probability. Default: `null`.
	 *
	 * @example
	 * ```ts
	 * const options: GaussianNBOptions = { classPrior: { '2': 0.8, '10': 0.2 } }
	 * ```
	 */
	classPrior?: ClassPrior;

	/**
	 * Alias of `classPrior`. A non-null `classPrior` takes precedence.
	 *
	 * @example
	 * ```ts
	 * const options: GaussianNBOptions = { priors: [0.8, 0.2] }
	 * ```
	 */
	priors?: ClassPrior;

	/**
	 * Fraction of the largest global feature variance added to each class variance.
	 * Let `s` be that largest variance, or 1 when it is zero. The effective variance
	 * is `max(classVariance + varSmoothing * s, Number.EPSILON * s)`.
	 * Default: `1e-9`.
	 */
	varSmoothing?: number;
}

/**
 * Configuration options for Multinomial Naive Bayes classifier.
 */
export interface MultinomialNBOptions {
	/**
	 * Additive (Laplace/Lidstone) smoothing parameter (0 for no smoothing).
	 * Default: `1.0`.
	 */
	alpha?: number;

	/**
	 * If false and alpha is very close to zero, alpha will be set to 1e-10.
	 * Default: `true`.
	 */
	forceAlpha?: boolean;

	/**
	 * Whether to learn class prior probabilities or use uniform priors.
	 * Default: `true`.
	 */
	fitPrior?: boolean;

	/**
	 * Prior probabilities of the classes. If specified, the priors are not
	 * adjusted according to the data, and the supplied values are used as given
	 * (they are not rescaled to sum to one; normalised probabilities are recommended).
	 *
	 * Provide one finite, non-negative number for every **observed** class of the fitting rows.
	 * Position `i` belongs to the `i`th distinct observed label in portable order: booleans
	 * (`false`, `true`), then finite numbers ascending, then strings by UTF-16 code units.
	 * For example `[2, 10]`, `['B', 'a']` and `[false, true, 2, 10, '10', '2']`. Fitting only the
	 * labels `10` and `2` with `[0.8, 0.2]` therefore gives label `2` the prior `0.8`.
	 * A plain or null-prototype record can instead use `String(label)` keys.
	 * Every own enumerable key must match exactly one class label and every observed class
	 * needs an entry. At least one observed prior must be positive. A zero prior gives
	 * an exact zero posterior probability. An explicit prior overrides `fitPrior`.
	 * Default: `null`.
	 *
	 * @example
	 * ```ts
	 * const options = { classPrior: [0.8, 0.2] }
	 * ```
	 */
	classPrior?: ClassPrior;
}

/**
 * Configuration options for Bernoulli Naive Bayes classifier.
 */
export interface BernoulliNBOptions {
	/**
	 * Additive (Laplace/Lidstone) smoothing parameter (0 for no smoothing).
	 * Default: `1.0`.
	 */
	alpha?: number;

	/**
	 * If false and alpha is very close to zero, alpha will be set to 1e-10.
	 * Default: `true`.
	 */
	forceAlpha?: boolean;

	/**
	 * Threshold for binarizing (mapping to booleans) of sample features.
	 * If null, input is presumed to already consist of binary vectors.
	 * Default: `0.0`.
	 */
	binarize?: number | null;

	/**
	 * Whether to learn class prior probabilities or not.
	 * Default: `true`.
	 */
	fitPrior?: boolean;

	/**
	 * Prior probabilities of the classes. If specified, the priors are not
	 * adjusted according to the data, and the supplied values are used as given
	 * (they are not rescaled to sum to one; normalised probabilities are recommended).
	 *
	 * Provide one finite, non-negative number for every **observed** class of the fitting rows.
	 * Position `i` belongs to the `i`th distinct observed label in portable order: booleans
	 * (`false`, `true`), then finite numbers ascending, then strings by UTF-16 code units.
	 * For example `[2, 10]`, `['B', 'a']` and `[false, true, 2, 10, '10', '2']`. Fitting only the
	 * labels `10` and `2` with `[0.8, 0.2]` therefore gives label `2` the prior `0.8`.
	 * A plain or null-prototype record can instead use `String(label)` keys.
	 * Every own enumerable key must match exactly one class label and every observed class
	 * needs an entry. At least one observed prior must be positive. A zero prior gives
	 * an exact zero posterior probability. An explicit prior overrides `fitPrior`.
	 * Default: `null`.
	 *
	 * @example
	 * ```ts
	 * const options = { classPrior: [0.8, 0.2] }
	 * ```
	 */
	classPrior?: ClassPrior;
}
