import type { ClassificationLabel, NumericTensorInput } from '../types';
import type { ThresholdTuningScoring } from '../training/types';

/** A classifier carrying an optional post-fit binary prediction cutoff. */
export interface ThresholdableClassifier {
	readonly classes_: readonly ClassificationLabel[];
	decisionThreshold?: number;
	decisionThresholdPositiveLabel?: ClassificationLabel;
}

/** Classification metrics that can select a binary prediction cutoff. */
export type BinaryThresholdScoring = ThresholdTuningScoring;

/** Validation probabilities and positive-class indicators used during cutoff selection. */
export interface BinaryThresholdSamples {
	readonly probabilities: Float64Array;
	readonly positiveTargets: Uint8Array;
}

/** Result of choosing a cutoff against held-out binary classification rows. */
export interface BinaryThresholdSelection {
	readonly threshold: number;
	readonly score: number;
}

/** Return binary labels from class probabilities and a selected score cutoff.
 * @param probabilities - Matrix shaped `[nSamples, 2]` in `classes` order.
 * @param classes - Class labels corresponding to the probability columns.
 * @param threshold - Finite cutoff; values outside `[0, 1]` represent an all-positive or all-negative rule.
 * @param positiveLabel - Label treated as positive; defaults to the second class.
 * @returns One predicted class label per probability row.
 * @throws {Error} If the labels, cutoff, or probability matrix are invalid.
 * @example
 * ```ts
 * const labels = predictBinaryWithThreshold(probabilities, ['no', 'yes'], 0.7);
 * ```
 */
export function predictBinaryWithThreshold(
	probabilities: NumericTensorInput,
	classes: readonly ClassificationLabel[],
	threshold: number,
	positiveLabel: ClassificationLabel | undefined = undefined
): ClassificationLabel[] {
	if (classes.length !== 2)
		throw new Error('A decision threshold can only be applied to binary classification.');
	if (!Number.isFinite(threshold)) throw new Error('decisionThreshold must be finite.');
	if (probabilities.ndim !== 2 || probabilities.shape[1] !== 2)
		throw new Error('Binary decision thresholds require probabilities shaped [nSamples, 2].');
	const positive = positiveLabel ?? classes[1]!;
	const positiveIndex = classes.indexOf(positive);
	if (positiveIndex < 0) throw new Error('decisionThreshold positiveLabel is not a known class.');
	const negative = classes[1 - positiveIndex]!;
	const predictions: ClassificationLabel[] = [];
	for (let row = 0; row < probabilities.shape[0]!; row += 1) {
		const probability = Number(probabilities.iget(row * 2 + positiveIndex));
		if (!Number.isFinite(probability) || probability < 0 || probability > 1)
			throw new Error('Class probabilities must be finite values between zero and one.');
		predictions.push(probability >= threshold ? positive : negative);
	}
	return predictions;
}

/** Apply a model's configured cutoff, or return undefined when it uses its original rule.
 * @param classifier - Fitted binary classifier with class labels.
 * @param probabilities - Class probability matrix.
 * @returns Thresholded class labels, or undefined when no cutoff is configured.
 * @throws {Error} If the configured cutoff or probabilities are invalid.
 * @example
 * ```ts
 * const predictions = thresholdedPrediction(model, model.predictProba(X));
 * ```
 */
export function thresholdedPrediction(
	classifier: ThresholdableClassifier,
	probabilities: NumericTensorInput
): ClassificationLabel[] | undefined {
	if (classifier.decisionThreshold === undefined) return undefined;
	return predictBinaryWithThreshold(
		probabilities,
		classifier.classes_,
		classifier.decisionThreshold,
		classifier.decisionThresholdPositiveLabel
	);
}

/** Return optional cutoff metadata for a portable estimator state.
 * @param classifier - Classifier whose post-fit cutoff should be persisted.
 * @returns JSON-safe cutoff metadata, or an empty object when no cutoff is set.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const state = decisionThresholdState(model);
 * ```
 */
export function decisionThresholdState(
	classifier: ThresholdableClassifier
): Record<string, unknown> {
	return classifier.decisionThreshold === undefined
		? {}
		: {
				decisionThreshold: classifier.decisionThreshold,
				...(classifier.decisionThresholdPositiveLabel === undefined
					? {}
					: { decisionThresholdPositiveLabel: classifier.decisionThresholdPositiveLabel })
			};
}

/** Restore validated cutoff metadata from a portable estimator state.
 * @param classifier - Classifier being rehydrated.
 * @param state - Serialized estimator state.
 * @returns Nothing when state has no cutoff metadata.
 * @throws {Error} If cutoff metadata is malformed.
 * @example
 * ```ts
 * restoreDecisionThreshold(model, state);
 * ```
 */
export function restoreDecisionThreshold(
	classifier: ThresholdableClassifier,
	state: Record<string, unknown>
): void {
	if (state.decisionThreshold === undefined) return;
	if (typeof state.decisionThreshold !== 'number' || !Number.isFinite(state.decisionThreshold))
		throw new Error('Serialized decisionThreshold must be finite.');
	const positiveLabel = state.decisionThresholdPositiveLabel;
	if (
		positiveLabel !== undefined &&
		typeof positiveLabel !== 'string' &&
		typeof positiveLabel !== 'boolean' &&
		!(typeof positiveLabel === 'number' && Number.isFinite(positiveLabel))
	)
		throw new Error('Serialized decisionThresholdPositiveLabel is invalid.');
	if (classifier.classes_.length !== 2)
		throw new Error('Serialized decisionThreshold requires a binary classifier.');
	if (
		positiveLabel !== undefined &&
		!classifier.classes_.includes(positiveLabel as ClassificationLabel)
	)
		throw new Error('Serialized decisionThresholdPositiveLabel is not a known class.');
	classifier.decisionThreshold = state.decisionThreshold;
	classifier.decisionThresholdPositiveLabel = positiveLabel as ClassificationLabel | undefined;
}

/** Select the score cutoff maximizing binary accuracy or F1.
 * @param samples - Validation probabilities and binary positive indicators.
 * @param scoring - Objective to maximize.
 * @returns The best cutoff and its validation score.
 * @throws {Error} If samples are empty, invalid, or do not contain both classes.
 * @example
 * ```ts
 * const choice = selectBinaryDecisionThreshold(samples, 'f1');
 * ```
 */
export function selectBinaryDecisionThreshold(
	samples: BinaryThresholdSamples,
	scoring: BinaryThresholdScoring
): BinaryThresholdSelection {
	const { probabilities, positiveTargets } = samples;
	if (probabilities.length === 0 || probabilities.length !== positiveTargets.length)
		throw new Error('Threshold selection requires equally sized, non-empty validation arrays.');
	let totalPositive = 0;
	const sorted: { probability: number; positive: boolean }[] = [];
	for (let index = 0; index < probabilities.length; index += 1) {
		const probability = probabilities[index]!;
		const target = positiveTargets[index]!;
		if (!Number.isFinite(probability) || probability < 0 || probability > 1)
			throw new Error('Validation probabilities must be finite values between zero and one.');
		if (target !== 0 && target !== 1)
			throw new Error('Threshold targets must contain only zero or one.');
		if (target === 1) totalPositive += 1;
		sorted.push({ probability, positive: target === 1 });
	}
	if (totalPositive === 0 || totalPositive === probabilities.length)
		throw new Error('Threshold validation data must contain both classes.');
	sorted.sort((left, right) => left.probability - right.probability);

	let truePositive = totalPositive;
	let falsePositive = probabilities.length - totalPositive;
	let best: BinaryThresholdSelection = {
		threshold: 0,
		score: binaryThresholdScore(scoring, truePositive, falsePositive, 0, probabilities.length)
	};
	let halfThresholdTruePositive = 0;
	let halfThresholdFalsePositive = 0;
	for (let index = 0; index < probabilities.length; index += 1) {
		if (probabilities[index]! >= 0.5) {
			if (positiveTargets[index] === 1) halfThresholdTruePositive += 1;
			else halfThresholdFalsePositive += 1;
		}
	}
	const halfThreshold = {
		threshold: 0.5,
		score: binaryThresholdScore(
			scoring,
			halfThresholdTruePositive,
			halfThresholdFalsePositive,
			totalPositive - halfThresholdTruePositive,
			probabilities.length
		)
	};
	if (isPreferredThreshold(halfThreshold.score, halfThreshold.threshold, best))
		best = halfThreshold;
	let cursor = 0;
	while (cursor < sorted.length) {
		const probability = sorted[cursor]!.probability;
		let groupPositive = 0;
		let groupNegative = 0;
		while (cursor < sorted.length && sorted[cursor]!.probability === probability) {
			if (sorted[cursor]!.positive) groupPositive += 1;
			else groupNegative += 1;
			cursor += 1;
		}
		truePositive -= groupPositive;
		falsePositive -= groupNegative;
		const threshold = nextRepresentableNumber(probability);
		const score = binaryThresholdScore(
			scoring,
			truePositive,
			falsePositive,
			totalPositive - truePositive,
			probabilities.length
		);
		if (isPreferredThreshold(score, threshold, best)) best = { threshold, score };
	}
	return best;
}

/** Compute a binary objective from confusion counts.
 * @param scoring - Accuracy or F1 objective.
 * @param truePositive - Positive rows predicted positive.
 * @param falsePositive - Negative rows predicted positive.
 * @param falseNegative - Positive rows predicted negative.
 * @param total - Number of validation rows.
 * @returns The selected metric value.
 * @throws This helper does not throw for valid counts.
 * @example
 * ```ts
 * const score = binaryThresholdScore('accuracy', 4, 1, 2, 8);
 * ```
 * @internal
 */
export function binaryThresholdScore(
	scoring: BinaryThresholdScoring,
	truePositive: number,
	falsePositive: number,
	falseNegative: number,
	total: number
): number {
	const tp = truePositive,
		fp = falsePositive,
		fn = falseNegative;
	const tn = total - tp - fp - fn;
	const ratio = (numerator: number, denominator: number) =>
		denominator ? numerator / denominator : 0;
	if (scoring === 'accuracy') return (total - fp - fn) / total;
	if (scoring === 'balanced-accuracy' || scoring === 'recall-macro')
		return (ratio(tp, tp + fn) + ratio(tn, tn + fp)) / 2;
	if (scoring === 'precision-macro') return (ratio(tp, tp + fp) + ratio(tn, tn + fn)) / 2;
	if (scoring === 'matthews-correlation')
		return ratio(tp * tn - fp * fn, Math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)));
	const positiveF1 = ratio(2 * tp, 2 * tp + fp + fn);
	return scoring === 'f1' ? positiveF1 : (positiveF1 + ratio(2 * tn, 2 * tn + fp + fn)) / 2;
}

/** Compare a threshold with the current best using score then cutoff proximity.
 * @param score - Candidate objective value.
 * @param threshold - Candidate probability cutoff.
 * @param incumbent - Current best result.
 * @returns True when the candidate is preferred.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const preferred = isPreferredThreshold(0.9, 0.6, incumbent);
 * ```
 * @internal
 */
function isPreferredThreshold(
	score: number,
	threshold: number,
	incumbent: BinaryThresholdSelection
): boolean {
	return (
		score > incumbent.score ||
		(score === incumbent.score &&
			(Math.abs(threshold - 0.5) < Math.abs(incumbent.threshold - 0.5) ||
				(Math.abs(threshold - 0.5) === Math.abs(incumbent.threshold - 0.5) &&
					threshold < incumbent.threshold)))
	);
}

/** Return the next floating-point value above a non-negative probability.
 * @param value - Probability score in `[0, 1]`.
 * @returns The nearest representable number greater than `value`.
 * @throws This helper does not throw for finite probabilities.
 * @example
 * ```ts
 * const exclusiveBoundary = nextRepresentableNumber(0.7);
 * ```
 * @internal
 */
function nextRepresentableNumber(value: number): number {
	if (value === 0) return Number.MIN_VALUE;
	const buffer = new ArrayBuffer(8);
	const view = new DataView(buffer);
	view.setFloat64(0, value);
	let bits = view.getBigUint64(0);
	bits += value > 0 ? 1n : -1n;
	view.setBigUint64(0, bits);
	return view.getFloat64(0);
}
