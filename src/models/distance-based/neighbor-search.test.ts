import { describe, expect, test } from 'bun:test';
import { buildNeighborIndex } from './neighbor-index';
import { queryNeighbors } from './neighbor-search';

describe('exact neighbour search', () => {
	test('matches brute ordering over seeded dimensions, metrics, leaf sizes and ties', () => {
		let seed = 12345;
		const random = () => {
			seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
			return seed / 4294967296;
		};
		for (const columns of [2, 10, 50]) {
			const rows = 35;
			const points = Float64Array.from(
				{ length: rows * columns },
				() => Math.floor(random() * 7) - 3
			);
			points.set(points.subarray(0, columns), columns);
			const query = Float64Array.from(
				{ length: columns },
				() => Math.floor(random() * 7) - 3
			);
			for (const algorithm of ['kd_tree', 'ball_tree'] as const)
				for (const [metric, p] of [
					['euclidean', 2],
					['manhattan', 1],
					['minkowski', 1],
					['minkowski', 1.5],
					['minkowski', 2],
					['minkowski', 3],
					['minkowski', 1e6]
				] as const)
					for (const leafSize of [1, 2, 30, 40]) {
						const index = buildNeighborIndex(
							points,
							rows,
							columns,
							algorithm,
							leafSize,
							metric,
							p
						);
						for (const k of [1, 5, rows])
							expect(
								queryNeighbors(
									points,
									rows,
									columns,
									query,
									k,
									metric,
									p,
									index,
									true
								)
							).toEqual(queryNeighbors(points, rows, columns, query, k, metric, p));
					}
		}
	});
	test('uses the legacy scan for non-finite queries and unusual k values', () => {
		const points = new Float64Array([0, 1, 2, 3]);
		const index = buildNeighborIndex(points, 4, 1, 'kd_tree', 1, 'euclidean', 2);
		for (const value of [NaN, Infinity, -Infinity, 0.5])
			for (const k of [0, -1, 1.5, NaN, 8]) {
				const query = new Float64Array([value]);
				expect(queryNeighbors(points, 4, 1, query, k, 'euclidean', 2, index, true)).toEqual(
					queryNeighbors(points, 4, 1, query, k, 'euclidean', 2)
				);
			}
	});
	test('safely handles signed zero, subnormals, offsets and infinite distances', () => {
		const points = new Float64Array([
			-Number.MAX_VALUE,
			Number.MAX_VALUE,
			-0,
			0,
			Number.MIN_VALUE,
			1e9,
			1e9 + 1
		]);
		for (const algorithm of ['kd_tree', 'ball_tree'] as const)
			for (const metric of ['euclidean', 'manhattan'] as const) {
				const index = buildNeighborIndex(points, points.length, 1, algorithm, 1, metric, 2);
				for (const value of [
					-Number.MAX_VALUE,
					Number.MAX_VALUE,
					-0,
					Number.MIN_VALUE,
					1e9
				])
					for (const k of [1, 5, points.length]) {
						const query = new Float64Array([value]);
						expect(
							queryNeighbors(
								points,
								points.length,
								1,
								query,
								k,
								metric,
								2,
								index,
								true
							)
						).toEqual(queryNeighbors(points, points.length, 1, query, k, metric, 2));
					}
			}
	});
	test('prunes separated data for Euclidean and Manhattan in both trees', () => {
		const points = Float64Array.from({ length: 256 }, (_, row) => row * 10);
		for (const algorithm of ['kd_tree', 'ball_tree'] as const)
			for (const metric of ['euclidean', 'manhattan'] as const) {
				const index = buildNeighborIndex(points, points.length, 1, algorithm, 2, metric, 2);
				const counter = { count: 0 },
					query = new Float64Array([0]);
				expect(
					queryNeighbors(
						points,
						points.length,
						1,
						query,
						1,
						metric,
						2,
						index,
						true,
						counter
					)
				).toEqual(queryNeighbors(points, points.length, 1, query, 1, metric, 2));
				expect(counter.count).toBeLessThan(points.length);
			}
	});
	test('does not prune Minkowski or equal-bound ties', () => {
		const points = new Float64Array(64).fill(7);
		for (const algorithm of ['kd_tree', 'ball_tree'] as const) {
			const index = buildNeighborIndex(points, 64, 1, algorithm, 1, 'euclidean', 2);
			for (const metric of ['euclidean', 'minkowski'] as const) {
				const counter = { count: 0 };
				expect(
					queryNeighbors(
						points,
						64,
						1,
						new Float64Array([7]),
						5,
						metric,
						2,
						index,
						true,
						counter
					)
				).toEqual(queryNeighbors(points, 64, 1, new Float64Array([7]), 5, metric, 2));
				expect(counter.count).toBe(64);
			}
		}
	});
});
