import type { ClassificationLabel, ClassWeight } from '../../types';
import { ownClassWeight } from '../../training/class-label-options';
import { TrainingError } from '../../training/errors';
import { nodeImpurity } from './node-impurity';
import type { TreeSplitCriterionClf } from './types';

/** @internal Resolve tree weights using the present classes, retaining absent axis slots. */
export function resolveTreeClassWeights(
	classWeight: ClassWeight | undefined,
	classes: readonly ClassificationLabel[],
	classCounts: ArrayLike<number>,
	rows: number
): Float64Array {
	let present = 0;
	for (let index = 0; index < classes.length; index++) if (classCounts[index]! > 0) present++;
	return Float64Array.from(classes, (label, index) => {
		if (classWeight === 'balanced')
			return classCounts[index]! > 0 ? rows / (present * classCounts[index]!) : 1;
		return classWeight ? (ownClassWeight(classWeight, label) ?? 1) : 1;
	});
}

/** @internal Calculate weighted counts once per class and reject arithmetic overflow. */
export function classWeightedCounts(
	counts: ArrayLike<number>,
	weights: Float64Array
): Float64Array {
	const result = new Float64Array(counts.length);
	let total = 0;
	for (let index = 0; index < counts.length; index++) {
		const value = counts[index]! * weights[index]!;
		total += value;
		if (!Number.isFinite(value) || !Number.isFinite(total))
			throw new TrainingError('numerical-failure', 'Weighted tree counts are non-finite.');
		result[index] = value;
	}
	return result;
}

/** @internal Sum counts in class order. */
export function weightedCountTotal(counts: ArrayLike<number>): number {
	let total = 0;
	for (let index = 0; index < counts.length; index++) total += counts[index]!;
	return total;
}

/** @internal Shared candidate gain for weighted direct and worker classifiers. */
export function weightedClassifierGain(
	parentCounts: ArrayLike<number>,
	leftCounts: ArrayLike<number>,
	weights: Float64Array,
	criterion: TreeSplitCriterionClf
): number {
	const rightCounts = Float64Array.from(
		parentCounts,
		(count, index) => count - leftCounts[index]!
	);
	const parent = classWeightedCounts(parentCounts, weights);
	const left = classWeightedCounts(leftCounts, weights);
	const right = classWeightedCounts(rightCounts, weights);
	const total = weightedCountTotal(parent);
	const leftTotal = weightedCountTotal(left);
	const rightTotal = weightedCountTotal(right);
	const gain =
		nodeImpurity(parent, total, criterion) -
		(leftTotal / total) * nodeImpurity(left, leftTotal, criterion) -
		(rightTotal / total) * nodeImpurity(right, rightTotal, criterion);
	if (!Number.isFinite(gain))
		throw new TrainingError('numerical-failure', 'Weighted tree gain is non-finite.');
	return gain;
}
