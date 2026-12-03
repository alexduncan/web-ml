import type { ClassificationLabel, NumericTensorInput } from '../types';
import { compareClassificationLabels } from './labels';
import { probabilityLoss } from './probability';
export type { ClassificationLabel };

export interface LogLossOptions {
	multiLabel?: boolean;
	eps?: number;
	labels?: ClassificationLabel[];
}

export type F1Average = 'binary' | 'macro' | 'micro' | 'weighted';

export interface ClassificationAverageOptions {
	average?: F1Average;
	positiveLabel?: ClassificationLabel;
	labels?: ClassificationLabel[];
}
export type F1ScoreOptions = ClassificationAverageOptions;

/**
 * Calculates the classification accuracy score.
 *
 * Accuracy is the proportion of correct predictions among the total number of cases examined:
 * $$ \text{Accuracy} = \frac{1}{n_{\text{samples}}} \sum_{i=0}^{n_{\text{samples}}-1} 1(\hat{y}_i = y_i) $$
 *
 * @param yTrue - A 1D array of true class labels.
 * @param yPred - A 1D array of predicted class labels.
 * @returns The fraction of correctly classified samples.
 * @throws {Error} If `yTrue` and `yPred` have different lengths.
 * @throws {Error} If the input arrays are empty.
 *
 * @example
 * ```ts
 * const yTrue = [0, 1, 1, 0];
 * const yPred = [0, 1, 0, 0];
 * const accuracy = accuracyScore(yTrue, yPred); // 0.75
 * ```
 */
export function accuracyScore<T extends ClassificationLabel>(
	yTrue: readonly T[],
	yPred: readonly T[]
): number {
	validateSameLength(yTrue, yPred);

	if (yTrue.length === 0) {
		throw new Error('accuracyScore requires at least one sample.');
	}

	let correct = 0;
	for (let i = 0; i < yTrue.length; i += 1) {
		if (yTrue[i] === yPred[i]) {
			correct += 1;
		}
	}

	return correct / yTrue.length;
}

/**
 * Calculates balanced accuracy as macro recall over the class axis.
 *
 * $$ BA = \frac{1}{K} \sum_{k=1}^{K} \frac{c_k}{t_k} $$
 *
 * Here `c_k` counts correct predictions of class `k` and `t_k` its truth
 * samples. A listed class with no truth samples contributes zero. Unlike
 * scikit-learn's balanced accuracy, zero-support listed classes are retained.
 * Without `labels`, the distinct truth labels form the axis.
 *
 * @param yTrue - Ground-truth class labels.
 * @param yPred - Predicted class labels.
 * @param options - Optional class axis.
 * @returns Macro recall on the class axis.
 * @throws {Error} If inputs are empty, lengths differ, or labels are invalid, empty or duplicated.
 * @example
 * ```ts
 * const score = balancedAccuracyScore([0, 0, 1, 1], [0, 1, 1, 1]); // 0.75
 * ```
 */
export function balancedAccuracyScore(
	yTrue: readonly ClassificationLabel[],
	yPred: readonly ClassificationLabel[],
	options: { readonly labels?: readonly ClassificationLabel[] } = {}
): number {
	validateSameLength(yTrue, yPred);
	if (!yTrue.length) throw new Error('balancedAccuracyScore requires at least one sample.');
	for (const label of [...yTrue, ...yPred, ...(options.labels ?? [])])
		compareClassificationLabels(label, label);
	const labels = options.labels ?? uniqueLabels(yTrue);
	if (!labels.length || new Set(labels).size !== labels.length)
		throw new Error('Labels must be unique and nonempty.');
	const index = new Map(labels.map((label, i) => [label, i]));
	const support = new Float64Array(labels.length);
	const correct = new Float64Array(labels.length);
	for (let i = 0; i < yTrue.length; i++) {
		const k = index.get(yTrue[i]!);
		if (k !== undefined) {
			support[k]!++;
			if (yTrue[i] === yPred[i]) correct[k]!++;
		}
	}
	let sum = 0;
	for (let k = 0; k < labels.length; k++) if (support[k]) sum += correct[k]! / support[k]!;
	return sum / labels.length;
}

/**
 * Calculates the log loss, aka logistic loss or cross-entropy loss.
 *
 * This is the loss function used in (multinomial) logistic regression and extensions of it such as neural networks:
 * $$ L_{\log}(Y, P) = - \log \operatorname{Pr}(Y|P) = - \frac{1}{N} \sum_{i=0}^{N-1} \sum_{k=0}^{K-1} y_{i,k} \log p_{i,k} $$
 *
 * @param yTrue - True labels or binary label indicators.
 * @param yPred - Predicted probabilities, as returned by a classifier's predict_proba method.
 * @param options - Configuration options for the log loss calculation.
 * @returns The log loss.
 * @throws {Error} If `yTrue` and `yPred` have different lengths.
 * @throws {Error} If the inputs are empty.
 * @throws {Error} If any predicted probability is negative or non-finite, or a row has a non-finite or zero sum.
 *
 * @example
 * ```ts
 * const yTrue = [1, 0, 1];
 * const yPred = [0.9, 0.1, 0.8];
 * const loss = logLoss(yTrue, yPred);
 * ```
 */
export function logLoss(
	yTrue: readonly ClassificationLabel[] | readonly number[][] | NumericTensorInput,
	yPred: readonly number[] | readonly number[][] | NumericTensorInput,
	options: LogLossOptions = {}
): number {
	return probabilityLoss(yTrue, yPred, options, 'log');
}

/**
 * Calculates the F1 score, also known as balanced F-score or F-measure.
 *
 * The F1 score can be interpreted as a harmonic mean of the precision and recall:
 * $$ F_1 = 2 \cdot \frac{\text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}} $$
 *
 * @param yTrue - A 1D array of true class labels.
 * @param yPred - A 1D array of predicted class labels.
 * @param options - Configuration options for the F1 score calculation.
 * @returns The F1 score.
 * @throws {Error} If `yTrue` and `yPred` have different lengths.
 * @throws {Error} If the input arrays are empty.
 *
 * @example
 * ```ts
 * const yTrue = [0, 1, 1, 0, 1];
 * const yPred = [0, 1, 0, 0, 1];
 * const score = f1Score(yTrue, yPred); // 0.8
 * ```
 */
export function f1Score<T extends ClassificationLabel>(
	yTrue: readonly T[],
	yPred: readonly T[],
	options: F1ScoreOptions = {}
): number {
	validateSameLength(yTrue, yPred);

	if (yTrue.length === 0) {
		throw new Error('f1Score requires at least one sample.');
	}

	const labels = options.labels ?? uniqueLabels(yTrue, yPred);
	const average = options.average ?? 'binary';

	if (average === 'micro') {
		let totalTruePositive = 0;
		let totalFalsePositive = 0;
		let totalFalseNegative = 0;

		for (const label of labels) {
			const counts = confusionCounts(yTrue, yPred, label);
			totalTruePositive += counts.truePositive;
			totalFalsePositive += counts.falsePositive;
			totalFalseNegative += counts.falseNegative;
		}

		return f1FromCounts(totalTruePositive, totalFalsePositive, totalFalseNegative);
	}

	if (average === 'binary') {
		const positiveLabel = options.positiveLabel ?? labels[labels.length - 1];
		if (positiveLabel === undefined) {
			throw new Error('f1Score requires a positiveLabel for binary averaging.');
		}

		const counts = confusionCounts(yTrue, yPred, positiveLabel);
		return f1FromCounts(counts.truePositive, counts.falsePositive, counts.falseNegative);
	}

	let weightedTotal = 0;
	let supportTotal = 0;

	for (const label of labels) {
		const counts = confusionCounts(yTrue, yPred, label);
		const score = f1FromCounts(counts.truePositive, counts.falsePositive, counts.falseNegative);
		const support = counts.truePositive + counts.falseNegative;

		weightedTotal += average === 'weighted' ? score * support : score;
		supportTotal += average === 'weighted' ? support : 1;
	}

	return supportTotal === 0 ? 0 : weightedTotal / supportTotal;
}

function validateSameLength(yTrue: readonly unknown[], yPred: readonly unknown[]): void {
	if (yTrue.length !== yPred.length) {
		throw new Error('yTrue and yPred must contain the same number of samples.');
	}
}

function uniqueLabels<T extends ClassificationLabel>(
	...labelCollections: Array<readonly T[]>
): T[] {
	const seen = new Set<T>();
	const labels: T[] = [];

	for (const collection of labelCollections) {
		for (const label of collection) {
			if (!seen.has(label)) {
				seen.add(label);
				labels.push(label);
			}
		}
	}

	return labels.sort((a, b) => String(a).localeCompare(String(b)));
}

function confusionCounts<T extends ClassificationLabel>(
	yTrue: readonly T[],
	yPred: readonly T[],
	label: ClassificationLabel
): {
	truePositive: number;
	falsePositive: number;
	falseNegative: number;
} {
	let truePositive = 0;
	let falsePositive = 0;
	let falseNegative = 0;

	for (let i = 0; i < yTrue.length; i += 1) {
		const actual = yTrue[i];
		const predicted = yPred[i];

		if (actual === label && predicted === label) {
			truePositive += 1;
		} else if (actual !== label && predicted === label) {
			falsePositive += 1;
		} else if (actual === label && predicted !== label) {
			falseNegative += 1;
		}
	}

	return { truePositive, falsePositive, falseNegative };
}

function f1FromCounts(truePositive: number, falsePositive: number, falseNegative: number): number {
	const denominator = 2 * truePositive + falsePositive + falseNegative;
	return denominator === 0 ? 0 : (2 * truePositive) / denominator;
}

function averagedCountScore(
	yTrue: readonly ClassificationLabel[],
	yPred: readonly ClassificationLabel[],
	options: ClassificationAverageOptions,
	kind: 'precision' | 'recall'
): number {
	validateSameLength(yTrue, yPred);
	if (!yTrue.length) throw new Error('At least one sample is required.');
	const labels = options.labels ?? uniqueLabels(yTrue, yPred);
	const average = options.average ?? 'binary';
	const selected =
		average === 'binary' ? [options.positiveLabel ?? labels[labels.length - 1]!] : labels;
	let numerator = 0,
		denominator = 0;
	for (const label of selected) {
		const {
			truePositive: tp,
			falsePositive: fp,
			falseNegative: fn
		} = confusionCounts(yTrue, yPred, label);
		const d = tp + (kind === 'precision' ? fp : fn);
		if (average === 'micro') {
			numerator += tp;
			denominator += d;
		} else {
			const weight = average === 'weighted' ? tp + fn : 1;
			numerator += (d ? tp / d : 0) * weight;
			denominator += weight;
		}
	}
	return denominator ? numerator / denominator : 0;
}

/**
 * Compute precisionScore.
 *
 * $$ P = TP/(TP+FP) $$
 *
 * @param yTrue - Ground-truth class labels.
 * @param yPred - Predicted class labels.
 * @param options - Scoring options.
 * @returns The computed score.
 * @throws {Error} If inputs are invalid.
 * @example
 * ```ts
 * precisionScore([0, 1], [0, 1]);
 * ```
 */
export function precisionScore(
	yTrue: readonly ClassificationLabel[],
	yPred: readonly ClassificationLabel[],
	options: ClassificationAverageOptions = {}
): number {
	return averagedCountScore(yTrue, yPred, options, 'precision');
}

/**
 * Compute recallScore.
 *
 * $$ R = TP/(TP+FN) $$
 *
 * @param yTrue - Ground-truth class labels.
 * @param yPred - Predicted class labels.
 * @param options - Scoring options.
 * @returns The computed score.
 * @throws {Error} If inputs are invalid.
 * @example
 * ```ts
 * recallScore([0, 1], [0, 1]);
 * ```
 */
export function recallScore(
	yTrue: readonly ClassificationLabel[],
	yPred: readonly ClassificationLabel[],
	options: ClassificationAverageOptions = {}
): number {
	return averagedCountScore(yTrue, yPred, options, 'recall');
}

type RateOptions = Pick<ClassificationAverageOptions, 'labels' | 'positiveLabel'>;
function rate(
	yTrue: readonly ClassificationLabel[],
	yPred: readonly ClassificationLabel[],
	options: RateOptions,
	kind: 'tpr' | 'tnr' | 'fpr' | 'fnr'
): number {
	validateSameLength(yTrue, yPred);
	if (!yTrue.length) throw new Error('At least one sample is required.');
	const labels = options.labels ?? uniqueLabels(yTrue, yPred);
	const label = options.positiveLabel ?? labels[labels.length - 1];
	if (label === undefined) throw new Error('A positive label is required.');
	const {
		truePositive: tp,
		falsePositive: fp,
		falseNegative: fn
	} = confusionCounts(yTrue, yPred, label);
	const tn = yTrue.length - tp - fp - fn;
	const numerator = kind === 'tpr' ? tp : kind === 'tnr' ? tn : kind === 'fpr' ? fp : fn;
	const denominator = kind === 'tpr' || kind === 'fnr' ? tp + fn : tn + fp;
	return denominator ? numerator / denominator : 0;
}

/**
 * Compute truePositiveRate.
 *
 * $$ TPR = TP/(TP+FN) $$
 *
 * @param yTrue - Ground-truth class labels.
 * @param yPred - Predicted class labels.
 * @param options - Scoring options.
 * @returns The computed score.
 * @throws {Error} If inputs are invalid.
 * @example
 * ```ts
 * truePositiveRate([0, 1], [0, 1]);
 * ```
 */
export function truePositiveRate(
	yTrue: readonly ClassificationLabel[],
	yPred: readonly ClassificationLabel[],
	options: RateOptions = {}
): number {
	return rate(yTrue, yPred, options, 'tpr');
}
/**
 * Compute trueNegativeRate.
 *
 * $$ TNR = TN/(TN+FP) $$
 *
 * @param yTrue - Ground-truth class labels.
 * @param yPred - Predicted class labels.
 * @param options - Scoring options.
 * @returns The computed score.
 * @throws {Error} If inputs are invalid.
 * @example
 * ```ts
 * trueNegativeRate([0, 1], [0, 1]);
 * ```
 */
export function trueNegativeRate(
	yTrue: readonly ClassificationLabel[],
	yPred: readonly ClassificationLabel[],
	options: RateOptions = {}
): number {
	return rate(yTrue, yPred, options, 'tnr');
}
/**
 * Compute falsePositiveRate.
 *
 * $$ FPR = FP/(FP+TN) $$
 *
 * @param yTrue - Ground-truth class labels.
 * @param yPred - Predicted class labels.
 * @param options - Scoring options.
 * @returns The computed score.
 * @throws {Error} If inputs are invalid.
 * @example
 * ```ts
 * falsePositiveRate([0, 1], [0, 1]);
 * ```
 */
export function falsePositiveRate(
	yTrue: readonly ClassificationLabel[],
	yPred: readonly ClassificationLabel[],
	options: RateOptions = {}
): number {
	return rate(yTrue, yPred, options, 'fpr');
}
/**
 * Compute falseNegativeRate.
 *
 * $$ FNR = FN/(FN+TP) $$
 *
 * @param yTrue - Ground-truth class labels.
 * @param yPred - Predicted class labels.
 * @param options - Scoring options.
 * @returns The computed score.
 * @throws {Error} If inputs are invalid.
 * @example
 * ```ts
 * falseNegativeRate([0, 1], [0, 1]);
 * ```
 */
export function falseNegativeRate(
	yTrue: readonly ClassificationLabel[],
	yPred: readonly ClassificationLabel[],
	options: RateOptions = {}
): number {
	return rate(yTrue, yPred, options, 'fnr');
}

export interface PerClassClassificationScores {
	readonly labels: readonly ClassificationLabel[];
	readonly precision: Float32Array;
	readonly recall: Float32Array;
	readonly f1: Float32Array;
	readonly truePositiveRate: Float32Array;
	readonly trueNegativeRate: Float32Array;
	readonly falsePositiveRate: Float32Array;
	readonly falseNegativeRate: Float32Array;
}

/**
 * Compute perClassClassificationScores.
 *
 * $$ P_k = TP_k/(TP_k+FP_k),\ R_k = TP_k/(TP_k+FN_k),\ F1_k = 2TP_k/(2TP_k+FP_k+FN_k),\ TPR_k=R_k,\ TNR_k=TN_k/(TN_k+FP_k),\ FPR_k=FP_k/(FP_k+TN_k),\ FNR_k=FN_k/(FN_k+TP_k) $$
 *
 * @param yTrue - Ground-truth class labels.
 * @param yPred - Predicted class labels.
 * @param options - Scoring options.
 * @returns The computed score.
 * @throws {Error} If inputs are invalid.
 * @example
 * ```ts
 * perClassClassificationScores([0, 1], [0, 1]);
 * ```
 */
export function perClassClassificationScores(
	yTrue: readonly ClassificationLabel[],
	yPred: readonly ClassificationLabel[],
	options: { labels?: ClassificationLabel[] } = {}
): PerClassClassificationScores {
	validateSameLength(yTrue, yPred);
	if (!yTrue.length) throw new Error('At least one sample is required.');
	for (const label of [...yTrue, ...yPred, ...(options.labels ?? [])])
		compareClassificationLabels(label, label);
	const labels =
		options.labels ?? [...new Set([...yTrue, ...yPred])].sort(compareClassificationLabels);
	if (!labels.length || new Set(labels).size !== labels.length)
		throw new Error('Labels must be unique and nonempty.');
	const precision = new Float32Array(labels.length),
		recall = new Float32Array(labels.length),
		f1 = new Float32Array(labels.length);
	const tpr = new Float32Array(labels.length),
		tnr = new Float32Array(labels.length),
		fpr = new Float32Array(labels.length),
		fnr = new Float32Array(labels.length);
	for (const [i, label] of labels.entries()) {
		const {
			truePositive: tp,
			falsePositive: fp,
			falseNegative: fn
		} = confusionCounts(yTrue, yPred, label);
		const tn = yTrue.length - tp - fp - fn;
		precision[i] = tp + fp ? tp / (tp + fp) : 0;
		recall[i] = tpr[i] = tp + fn ? tp / (tp + fn) : 0;
		f1[i] = f1FromCounts(tp, fp, fn);
		tnr[i] = tn + fp ? tn / (tn + fp) : 0;
		fpr[i] = tn + fp ? fp / (tn + fp) : 0;
		fnr[i] = tp + fn ? fn / (tp + fn) : 0;
	}
	return {
		labels: [...labels],
		precision,
		recall,
		f1,
		truePositiveRate: tpr,
		trueNegativeRate: tnr,
		falsePositiveRate: fpr,
		falseNegativeRate: fnr
	};
}

/**
 * Compute matthewsCorrelationCoefficient.
 *
 * $$ MCC = (c n - \sum_k t_k p_k)/\sqrt{(n^2-\sum_k t_k^2)(n^2-\sum_k p_k^2)} $$
 *
 * Here n is the sample count, c the number correct, and t_k and p_k the true and predicted counts for class k. A zero denominator returns 0.
 * @param yTrue - Ground-truth class labels.
 * @param yPred - Predicted class labels.
 * @returns The computed score.
 * @throws {Error} If inputs are invalid.
 * @example
 * ```ts
 * matthewsCorrelationCoefficient([0, 1], [0, 1]);
 * ```
 */
export function matthewsCorrelationCoefficient(
	yTrue: readonly ClassificationLabel[],
	yPred: readonly ClassificationLabel[]
): number {
	validateSameLength(yTrue, yPred);
	if (!yTrue.length) throw new Error('At least one sample is required.');
	const labels = [...new Set([...yTrue, ...yPred])];
	let correct = 0,
		product = 0,
		trueSquares = 0,
		predSquares = 0;
	for (let i = 0; i < yTrue.length; i++) if (yTrue[i] === yPred[i]) correct++;
	for (const label of labels) {
		const {
			truePositive: tp,
			falsePositive: fp,
			falseNegative: fn
		} = confusionCounts(yTrue, yPred, label);
		const t = tp + fn,
			p = tp + fp;
		product += t * p;
		trueSquares += t * t;
		predSquares += p * p;
	}
	const denominator = Math.sqrt(
		(yTrue.length ** 2 - trueSquares) * (yTrue.length ** 2 - predSquares)
	);
	return denominator ? (correct * yTrue.length - product) / denominator : 0;
}

/**
 * Compute brierScoreLoss.
 *
 * $$ Brier = n^{-1}\sum_{i=1}^{n}(p_i-y_i)^2 \quad\text{(binary)},\qquad Brier = n^{-1}\sum_{i=1}^{n}\sum_{k=1}^{K}(p_{ik}-y_{ik})^2 \quad\text{(multiclass)} $$
 *
 * For multi-label inputs, average the squared errors over all rows and labels.
 * Single-label probability rows are normalized before scoring.
 * @param yTrue - Ground-truth class labels or binary indicator rows.
 * @param yPred - Predicted probabilities, as a binary vector or row-major class/indicator matrix.
 * @param options - Scoring options.
 * @returns The computed score.
 * @throws {Error} If inputs are invalid.
 * @example
 * ```ts
 * brierScoreLoss([0, 1], [0.1, 0.9]);
 * ```
 */
export function brierScoreLoss(
	yTrue: readonly ClassificationLabel[] | readonly number[][] | NumericTensorInput,
	yPred: readonly number[] | readonly number[][] | NumericTensorInput,
	options: Omit<LogLossOptions, 'eps'> = {}
): number {
	return probabilityLoss(yTrue, yPred, options, 'brier');
}
