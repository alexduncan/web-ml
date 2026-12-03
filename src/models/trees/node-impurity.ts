/**
 * Impurity of one decision-tree node computed from its integer class counts.
 *
 * Gini is `1 - sum(p^2)`. `entropy` and `log_loss` are the base-2 entropy `-sum(p * log2 p)`,
 * the units both split searches use, with `0 * log 0 = 0`. A node whose rows all share one
 * class has impurity exactly `0`.
 *
 * The loops run over class indices in ascending order so the worker and direct fit paths
 * record bit-identical values for equal counts.
 *
 * @param classCounts - Training rows per class reaching the node.
 * @param samples - Total rows reaching the node (at least 1).
 * @param criterion - `'gini'`, `'entropy'` or `'log_loss'`.
 * @returns The node impurity.
 * @throws {RangeError} If `samples` is not a positive number.
 * @example
 * ```ts
 * nodeImpurity([2, 2], 4, 'gini'); // 0.5
 * nodeImpurity([2, 2], 4, 'entropy'); // 1
 * ```
 * @internal
 */
export function nodeImpurity(
	classCounts: ArrayLike<number>,
	samples: number,
	criterion: 'gini' | 'entropy' | 'log_loss'
): number {
	if (!(samples > 0)) throw new RangeError('nodeImpurity requires a positive sample count.');
	if (criterion === 'gini') {
		let squares = 0;
		for (let index = 0; index < classCounts.length; index += 1) {
			const probability = classCounts[index]! / samples;
			squares += probability * probability;
		}
		return 1 - squares;
	}
	let sum = 0;
	let nonZero = 0;
	for (let index = 0; index < classCounts.length; index += 1) {
		const count = classCounts[index]!;
		if (count === 0) continue;
		nonZero += 1;
		const probability = count / samples;
		if (probability === 0) continue;
		sum += probability * Math.log2(probability);
	}
	return nonZero <= 1 ? 0 : -sum;
}
