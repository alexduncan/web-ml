import { to2DArray } from '../core/array-inputs';
import { BernoulliNB } from '../models/bayesian/bernoulli-nb';
import { GaussianNB } from '../models/bayesian/gaussian-nb';
import { MultinomialNB } from '../models/bayesian/multinomial-nb';
import { LogisticRegression } from '../models/linear/logistic-regression';
import type { ClassificationLabel, MatrixLike } from '../types';

/**
 * Models whose scores decompose exactly into a base term plus one term per input column.
 */
export type ContributionModel = GaussianNB | MultinomialNB | BernoulliNB | LogisticRegression;

/**
 * Additive decomposition of a model score for a batch of rows.
 *
 * With `C = columnLabels.length` and `T = featureCount + 1`, `values[(row * C + c) * T]` is the
 * base term for score column `c` and `values[(row * C + c) * T + 1 + j]` is the term for input
 * column `j`. The left-to-right sum of a block reproduces the model's own score bit for bit.
 */
export interface FeatureContributions {
	/** Which score is decomposed. */
	readonly score: 'joint-log-likelihood' | 'decision-function';
	/** Number of input rows. */
	readonly rowCount: number;
	/** Number of input columns the model expects. */
	readonly featureCount: number;
	/** One label per score column. */
	readonly columnLabels: readonly ClassificationLabel[];
	/** Flat `rowCount x columnLabels.length x (featureCount + 1)` Float64 layout. */
	readonly values: Float64Array;
}

/**
 * Decompose a fitted model's score exactly into a base term plus one term per input column.
 *
 * Naive Bayes models decompose the joint log-likelihood returned by `predictJointLogProba`.
 * The base term is the class log prior, `log(prior)`, with `-Infinity` for a zero prior.
 * The column argmax of the sums agrees with `predict` on rows that `unsupportedRows`
 * leaves unflagged when the model has no decision threshold. A BernoulliNB column that
 * is absent contributes its stored negative log probability.
 *
 * Logistic regression decomposes `decisionFunction`. The base term is the intercept
 * and column `j` contributes `coef_kj * x_j`.
 *
 * @param model - A fitted `GaussianNB`, `MultinomialNB`, `BernoulliNB` or `LogisticRegression`.
 * @param X - Feature matrix with shape `[nSamples, nFeatures]` in the model's input space.
 * @returns Contributions with freshly allocated values owned by the caller.
 * @throws {TypeError} If `model` is not one of the supported models.
 * @throws {Error} If the model is not fitted or `X` has the wrong number of columns.
 * @throws {RangeError} If the `rows x columns x (features + 1)` layout exceeds `2 ** 31 - 1` elements.
 * @example
 * ```ts
 * import { GaussianNB, createTrainingClient, featureContributions } from 'web-ml';
 *
 * const run = createTrainingClient().train({
 *   algorithm: 'gaussian-nb',
 *   classLabels: ['a', 'b'],
 *   data: {
 *     sampleCount: 4,
 *     featureCount: 1,
 *     targetCount: 1,
 *     batches: (async function* () {
 *       yield {
 *         rowCount: 4,
 *         features: new Float64Array([0, 1, 4, 5]),
 *         targets: new Float64Array([0, 0, 1, 1])
 *       };
 *     })()
 *   }
 * });
 * const { model } = await run.result;
 * const contributions = featureContributions(model as GaussianNB, [[0.5]]);
 * console.log(contributions.columnLabels, contributions.values);
 * ```
 */
export function featureContributions(
	model: ContributionModel,
	X: MatrixLike
): FeatureContributions {
	let score: FeatureContributions['score'];
	let binaryLogistic = false;
	if (
		model instanceof GaussianNB ||
		model instanceof MultinomialNB ||
		model instanceof BernoulliNB
	) {
		score = 'joint-log-likelihood';
	} else if (model instanceof LogisticRegression) {
		score = 'decision-function';
		binaryLogistic = !model.multiLabel && model.classes_.length <= 2;
	} else {
		throw new TypeError(
			'featureContributions supports GaussianNB, MultinomialNB, BernoulliNB and LogisticRegression models.'
		);
	}
	// The model validates fit state, input shape and the layout size before allocating.
	const values = model.additiveScoreTerms(X);
	const matrix = to2DArray(X);
	const classes = model.classes_;
	const columnLabels: readonly ClassificationLabel[] = binaryLogistic
		? [classes[1] ?? 1]
		: [...classes];
	return {
		score,
		rowCount: matrix.shape[0]!,
		featureCount: matrix.shape[1]!,
		columnLabels,
		values
	};
}
