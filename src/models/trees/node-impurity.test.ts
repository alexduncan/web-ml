import { describe, expect, test } from 'bun:test';
import { nodeImpurity } from './node-impurity';

describe('nodeImpurity', () => {
	test('integer count representations are bit-identical and underflow stays finite', () => {
		for (const criterion of ['gini', 'entropy', 'log_loss'] as const) {
			expect(nodeImpurity(new Uint32Array([6, 0, 2]), 8, criterion)).toBe(
				nodeImpurity(new Float64Array([6, 0, 2]), 8, criterion)
			);
			expect(
				Number.isFinite(
					nodeImpurity(new Float64Array([Number.MIN_VALUE, 1e308]), 1e308, criterion)
				)
			).toBe(true);
		}
	});
	test('matches hand-computed Gini values', () => {
		expect(Math.abs(nodeImpurity([2, 2], 4, 'gini') - 0.5)).toBeLessThan(1e-15);
		// three classes 6, 3, 1 of 10: 1 - (0.36 + 0.09 + 0.01) = 0.54
		expect(Math.abs(nodeImpurity([6, 3, 1], 10, 'gini') - 0.54)).toBeLessThan(1e-15);
	});

	test('matches hand-computed base-2 entropy values', () => {
		expect(Math.abs(nodeImpurity([2, 2], 4, 'entropy') - 1)).toBeLessThan(1e-15);
		const expected = -(0.6 * Math.log2(0.6) + 0.3 * Math.log2(0.3) + 0.1 * Math.log2(0.1));
		expect(Math.abs(nodeImpurity([6, 3, 1], 10, 'entropy') - expected)).toBeLessThan(1e-15);
		expect(Math.abs(expected - 1.2954618442383219)).toBeLessThan(1e-14);
	});

	test('returns exactly zero for a pure node and treats zero counts as 0 log 0', () => {
		for (const criterion of ['gini', 'entropy', 'log_loss'] as const) {
			expect(nodeImpurity([5, 0, 0], 5, criterion)).toBe(0);
			expect(Object.is(nodeImpurity([0, 7], 7, criterion), 0)).toBe(true);
		}
		expect(nodeImpurity([4, 0, 4], 8, 'entropy')).toBe(1);
	});

	test('entropy and log_loss are identical', () => {
		expect(nodeImpurity([6, 3, 1], 10, 'log_loss')).toBe(
			nodeImpurity([6, 3, 1], 10, 'entropy')
		);
	});

	test('rejects a non-positive sample count', () => {
		expect(() => nodeImpurity([0, 0], 0, 'gini')).toThrow(RangeError);
	});
});
