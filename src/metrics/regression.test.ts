import { describe, expect, test } from 'bun:test';
import { r2Score } from './regression';

describe('r2Score', () => {
	test('uniformly averages output scores for multi-output regression', () => {
		const score = r2Score(
			[
				[0, 0],
				[1, 100],
				[2, 200]
			],
			[
				[0, 0],
				[0, 100],
				[2, 200]
			]
		);
		expect(score).toBeCloseTo(0.75, 12);
	});

	test('returns finite scores for constant target columns', () => {
		expect(r2Score([[4], [4]], [[4], [4]])).toBeCloseTo(1, 12);
		expect(r2Score([[4], [4]], [[3], [4]])).toBeCloseTo(0, 12);
	});
});
