import type { ClassificationLabel } from '../types';
import { compareClassificationLabels } from './labels';

export interface RankingOptions {
	readonly labels: readonly ClassificationLabel[];
	readonly positiveLabel?: ClassificationLabel;
	readonly multiLabel?: boolean;
	readonly average?: 'macro' | 'none';
}

/** @internal Returns undefined for a mathematically undefined statistic. */
export function rankBinary(truth: Uint8Array, scores: Float64Array): { auc?: number; ap?: number } {
	if (truth.length !== scores.length || scores.some((score) => !Number.isFinite(score)))
		throw new Error('Invalid binary ranking scores.');
	const order = Uint32Array.from({ length: truth.length }, (_, i) => i);
	order.sort((a, b) => scores[b]! - scores[a]!);
	let positives = 0;
	for (const value of truth) positives += value;
	const negatives = truth.length - positives;
	let seen = 0,
		seenPositives = 0,
		concordant = 0,
		ap = 0;
	for (let i = 0; i < order.length;) {
		let j = i,
			groupPositives = 0;
		while (j < order.length && scores[order[j]!] === scores[order[i]!]) {
			groupPositives += truth[order[j]!]!;
			j++;
		}
		const groupNegatives = j - i - groupPositives;
		concordant += groupNegatives * (seenPositives + groupPositives / 2);
		seen += j - i;
		seenPositives += groupPositives;
		if (positives) ap += (groupPositives / positives) * (seenPositives / seen);
		i = j;
	}
	return {
		auc: positives && negatives ? concordant / (positives * negatives) : undefined,
		ap: positives ? ap : undefined
	};
}

function ranking(
	truth: readonly ClassificationLabel[] | Uint8Array,
	scores: Float64Array,
	options: RankingOptions,
	metric: 'auc' | 'ap'
): number | Float32Array {
	const { labels } = options;
	if (!labels.length || new Set(labels).size !== labels.length)
		throw new Error('Labels must be nonempty and unique.');
	for (const label of labels) compareClassificationLabels(label, label);
	const width = options.multiLabel || labels.length > 2 ? labels.length : 1;
	const rows = options.multiLabel ? truth.length / labels.length : truth.length;
	if (!Number.isInteger(rows) || !rows || scores.length !== rows * width)
		throw new Error('Invalid ranking input shape.');
	for (const score of scores)
		if (!Number.isFinite(score)) throw new Error('Scores must be finite.');
	if (!options.multiLabel)
		for (const label of truth)
			if (!labels.includes(label)) throw new Error('Unknown truth label.');
	if (options.multiLabel)
		for (const value of truth)
			if (value !== 0 && value !== 1) throw new Error('Indicators must be binary.');
	const positive = options.positiveLabel ?? labels[labels.length - 1]!;
	if (width === 1 && !labels.includes(positive)) throw new Error('Unknown positive label.');
	const output = new Float32Array(width);
	let total = 0,
		count = 0;
	for (let column = 0; column < width; column++) {
		const binary = new Uint8Array(rows),
			values = new Float64Array(rows);
		for (let row = 0; row < rows; row++) {
			binary[row] = options.multiLabel
				? Number(truth[row * width + column])
				: Number(truth[row] === (width === 1 ? positive : labels[column]));
			values[row] = scores[row * width + column]!;
		}
		const value = rankBinary(binary, values)[metric];
		output[column] = value ?? NaN;
		if (value !== undefined) {
			total += value;
			count++;
		}
	}
	if (!count) throw new Error('Ranking metric is undefined for these classes.');
	return options.average === 'none' ? output : total / count;
}

/**
 * Compute rocAucScore from ranking scores.
 *
 * $$ AUC = (N_+N_-)^{-1}\sum_{i:y_i=1}\sum_{j:y_j=0}(\mathbf{1}[s_i>s_j]+\tfrac12\mathbf{1}[s_i=s_j]) $$
 *
 * @param yTrue - Truth labels or multi-label indicators.
 * @param scores - Row-major ranking scores.
 * @param options - Class vocabulary and averaging options.
 * @returns The macro score or per-class scores.
 * @throws {Error} If inputs are invalid or the score is undefined.
 * @example
 * ```ts
 * rocAucScore([0, 1], new Float64Array([0.1, 0.9]), { labels: [0, 1] });
 * ```
 */
export function rocAucScore(
	yTrue: readonly ClassificationLabel[] | Uint8Array,
	scores: Float64Array,
	options: RankingOptions & { average: 'none' }
): Float32Array;
export function rocAucScore(
	yTrue: readonly ClassificationLabel[] | Uint8Array,
	scores: Float64Array,
	options: RankingOptions & { average?: 'macro' }
): number;
export function rocAucScore(
	yTrue: readonly ClassificationLabel[] | Uint8Array,
	scores: Float64Array,
	options: RankingOptions
): number | Float32Array {
	return ranking(yTrue, scores, options, 'auc');
}

/**
 * Compute averagePrecisionScore from ranking scores.
 *
 * $$ AP = \sum_j(R_j-R_{j-1})P_j $$
 *
 * @param yTrue - Truth labels or multi-label indicators.
 * @param scores - Row-major ranking scores.
 * @param options - Class vocabulary and averaging options.
 * @returns The macro score or per-class scores.
 * @throws {Error} If inputs are invalid or the score is undefined.
 * @example
 * ```ts
 * averagePrecisionScore([0, 1], new Float64Array([0.1, 0.9]), { labels: [0, 1] });
 * ```
 */
export function averagePrecisionScore(
	yTrue: readonly ClassificationLabel[] | Uint8Array,
	scores: Float64Array,
	options: RankingOptions & { average: 'none' }
): Float32Array;
export function averagePrecisionScore(
	yTrue: readonly ClassificationLabel[] | Uint8Array,
	scores: Float64Array,
	options: RankingOptions & { average?: 'macro' }
): number;
export function averagePrecisionScore(
	yTrue: readonly ClassificationLabel[] | Uint8Array,
	scores: Float64Array,
	options: RankingOptions
): number | Float32Array {
	return ranking(yTrue, scores, options, 'ap');
}
