import { expect, test } from 'bun:test';
import { DecisionTreeRegressor } from './decision-tree-regressor';
import { regressorNodeImpurity } from './regressor-node-impurity';

test('matches direct impurity and is invariant to target order', () => {
	const targets = [0, 1, 5, 9, 11];
	for (const criterion of [
		'squared_error',
		'friedman_mse',
		'absolute_error',
		'poisson'
	] as const) {
		const model = new DecisionTreeRegressor({ criterion }) as unknown as {
			impurity(targets: number[]): number;
		};
		const actual = regressorNodeImpurity(targets, criterion);
		expect(actual).toBeCloseTo(model.impurity(targets), 12);
		expect(regressorNodeImpurity([...targets].reverse(), criterion)).toBe(actual);
		expect(regressorNodeImpurity([2, 2, 2], criterion)).toBe(0);
	}
	expect(regressorNodeImpurity([0, 0, 0], 'poisson')).toBe(0);
});
