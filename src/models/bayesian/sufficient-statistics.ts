/** Merge Gaussian Welford summaries in deterministic order.
 *
 * For nonempty groups A and B, δ = meanB − meanA,
 * mean = meanA + δ nB/(nA+nB), and
 * M2 = M2A + M2B + δ² nA nB/(nA+nB). Empty groups are identities.
 * The packed layout contains class counts, class means, class M2, global means and global M2.
 *
 * @param left - Cumulative packed summary.
 * @param right - Next packed shard summary.
 * @param classes - Number of observed classes.
 * @param columns - Number of features.
 * @param leftRows - Number of rows represented by left.
 * @param rightRows - Number of rows represented by right.
 * @returns An owned merged summary.
 * @throws {RangeError} If packed dimensions or row counts are invalid.
 * @example
 * ```ts
 * const merged = mergeGaussianStatistics(left, right, 2, 3, 10, 5);
 * ```
 * @internal
 */
export function mergeGaussianStatistics(
	left: Float64Array,
	right: Float64Array,
	classes: number,
	columns: number,
	leftRows: number,
	rightRows: number
): Float64Array {
	const width = classes + 2 * classes * columns + 2 * columns;
	if (
		!Number.isSafeInteger(classes) ||
		classes < 1 ||
		!Number.isSafeInteger(columns) ||
		columns < 1 ||
		!Number.isSafeInteger(width) ||
		left.length !== width ||
		right.length !== width ||
		!Number.isSafeInteger(leftRows) ||
		leftRows < 0 ||
		!Number.isSafeInteger(rightRows) ||
		rightRows < 0
	)
		throw new RangeError('Gaussian summary dimensions are invalid.');
	const result = left.slice();
	const meanOffset = classes;
	const m2Offset = meanOffset + classes * columns;
	const globalMeanOffset = m2Offset + classes * columns;
	const globalM2Offset = globalMeanOffset + columns;
	const merge = (meanIndex: number, m2Index: number, nA: number, nB: number) => {
		if (nB === 0) return;
		if (nA === 0) {
			result[meanIndex] = right[meanIndex]!;
			result[m2Index] = right[m2Index]!;
			return;
		}
		const total = nA + nB;
		const delta = right[meanIndex]! - left[meanIndex]!;
		result[meanIndex] = left[meanIndex]! + delta * (nB / total);
		result[m2Index] = left[m2Index]! + right[m2Index]! + delta * delta * ((nA * nB) / total);
	};
	for (let classIndex = 0; classIndex < classes; classIndex++) {
		const nA = left[classIndex]!,
			nB = right[classIndex]!;
		for (let column = 0; column < columns; column++) {
			const offset = classIndex * columns + column;
			merge(meanOffset + offset, m2Offset + offset, nA, nB);
		}
		result[classIndex] = nA + nB;
	}
	for (let column = 0; column < columns; column++)
		merge(globalMeanOffset + column, globalM2Offset + column, leftRows, rightRows);
	return result;
}

/** Build an earlier-chunk discrete model for prequential scoring.
 * @param algorithm - Discrete Naive Bayes family.
 * @param totals - Class and feature counts accumulated before the next chunk.
 * @param classes - Final observed class count.
 * @param columns - Feature count.
 * @param rows - Earlier rows represented by totals.
 * @param options - Existing smoothing and prior settings.
 * @returns Owned scoring arrays on the final observed class axis.
 * @throws {RangeError} If the counts have an invalid shape.
 * @example
 * ```ts
 * buildNaiveBayesScoring('multinomial-nb', totals, 2, 3, 10, {});
 * ```
 * @internal
 */
export function buildNaiveBayesScoring(
	algorithm: 'bernoulli-nb' | 'multinomial-nb',
	totals: Float64Array,
	classes: number,
	columns: number,
	rows: number,
	options: {
		readonly alpha?: number;
		readonly forceAlpha?: boolean;
		readonly fitPrior?: boolean;
		readonly classPrior?: ArrayLike<number> | null;
	}
): import('../../training/worker-protocol').NaiveBayesScoring {
	if (totals.length !== classes + classes * columns || rows < 1)
		throw new RangeError('Scoring dimensions are invalid.');
	const alpha = Math.max(options.alpha ?? 1, options.forceAlpha === false ? 1e-10 : 0);
	const active = Uint8Array.from(totals.subarray(0, classes), (count) => (count > 0 ? 1 : 0));
	const activeCount = active.reduce((sum, value) => sum + value, 0);
	const featureLogProb = new Float64Array(classes * columns);
	const negFeatureLogProb =
		algorithm === 'bernoulli-nb' ? new Float64Array(classes * columns) : undefined;
	const classLogPrior = algorithm === 'multinomial-nb' ? new Float64Array(classes) : undefined;
	for (let cls = 0; cls < classes; cls++) {
		if (!active[cls]) continue;
		const count = totals[cls]!;
		let featureTotal = 0;
		for (let col = 0; col < columns; col++)
			featureTotal += totals[classes + cls * columns + col]!;
		if (classLogPrior) {
			const prior =
				options.classPrior?.[cls] ??
				(options.fitPrior === false ? 1 / activeCount : count / rows);
			classLogPrior[cls] = Math.log(prior + 1e-15);
		}
		for (let col = 0; col < columns; col++) {
			const index = cls * columns + col;
			const value = totals[classes + index]!;
			if (algorithm === 'bernoulli-nb') {
				const probability = (value + alpha) / (count + 2 * alpha);
				featureLogProb[index] = Math.log(probability);
				negFeatureLogProb![index] = Math.log(1 - probability);
			} else {
				const denominator = featureTotal + alpha * columns;
				featureLogProb[index] =
					denominator === 0
						? -Math.log(columns)
						: Math.log((value + alpha) / denominator);
			}
		}
	}
	return {
		algorithm,
		active,
		featureLogProb,
		...(negFeatureLogProb ? { negFeatureLogProb } : {}),
		...(classLogPrior ? { classLogPrior } : {})
	};
}

/** Score one eligible row against an earlier discrete model.
 * @param scoring - Earlier-chunk probabilities and active class mask.
 * @param features - Row-major features.
 * @param row - Row index.
 * @param columns - Feature count.
 * @param trueClass - Final-axis class index.
 * @param binarize - Bernoulli threshold, or null for the existing positive rule.
 * @returns The score, including possible non-finite values, or undefined for an unseen class.
 * @throws This function does not throw.
 * @example
 * ```ts
 * scoreNaiveBayesRow(scoring, features, 0, 2, 0, 0);
 * ```
 * @internal
 */
export function scoreNaiveBayesRow(
	scoring: import('../../training/worker-protocol').NaiveBayesScoring,
	features: Float64Array,
	row: number,
	columns: number,
	trueClass: number,
	binarize: number | null
): number | undefined {
	if (!scoring.active[trueClass]) return undefined;
	if (scoring.algorithm === 'bernoulli-nb') {
		let score = 0;
		for (let col = 0; col < columns; col++) {
			const value = features[row * columns + col]!;
			const one = binarize === null ? value > 0 : value > binarize;
			const index = trueClass * columns + col;
			score += one ? scoring.featureLogProb[index]! : scoring.negFeatureLogProb![index]!;
		}
		return score;
	}
	const scores = new Float64Array(scoring.active.length);
	let max = -Infinity;
	let activeCount = 0;
	for (let cls = 0; cls < scores.length; cls++) {
		if (!scoring.active[cls]) {
			scores[cls] = -Infinity;
			continue;
		}
		activeCount++;
		let value = scoring.classLogPrior![cls]!;
		for (let col = 0; col < columns; col++) {
			const feature = features[row * columns + col]!;
			if (feature !== 0) value += feature * scoring.featureLogProb[cls * columns + col]!;
		}
		if (Number.isNaN(value)) return NaN;
		scores[cls] = value;
		max = Math.max(max, value);
	}
	if (max === -Infinity) return Math.log(activeCount);
	let sum = 0;
	for (const value of scores) sum += Math.exp(value - max);
	return max + Math.log(sum) - scores[trueClass]!;
}
