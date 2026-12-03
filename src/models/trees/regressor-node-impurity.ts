import type { TreeSplitCriterionReg } from './types';

/** @internal Reproduce the direct impurity on sorted targets for path-independent statistics. */
export function regressorNodeImpurity(
	targets: ArrayLike<number>,
	criterion: TreeSplitCriterionReg
): number {
	const values = Array.from(targets).sort((a, b) => a - b);
	if (values.length === 0) return 0;
	if (criterion === 'absolute_error') {
		const middle = Math.floor(values.length / 2);
		const median =
			values.length % 2 ? values[middle]! : (values[middle - 1]! + values[middle]!) / 2;
		return (
			values.reduce((total, target) => total + Math.abs(target - median), 0) / values.length
		);
	}
	const mean = values.reduce((total, target) => total + target, 0) / values.length;
	if (criterion === 'poisson') {
		if (mean === 0) return 0;
		return (
			(2 *
				values.reduce((total, target) => {
					const term = target === 0 ? 0 : target * Math.log(target / mean);
					return total + term - target + mean;
				}, 0)) /
			values.length
		);
	}
	return values.reduce((total, target) => total + (target - mean) ** 2, 0) / values.length;
}
