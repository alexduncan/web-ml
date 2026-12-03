import { describe, expect, test } from 'bun:test';
import {
	buildNeighborIndex,
	certifyNeighborIndex,
	compactNeighborIndex,
	copyRuntimeNeighborIndex,
	neighborIndexLayout,
	packNeighborIndex,
	parseCompactNeighborIndex,
	setNeighborIndexCounters,
	unpackNeighborIndex
} from './neighbor-index';
import { queryNeighbors } from './neighbor-search';

describe('portable neighbour indexes', () => {
	test('builds and certifies once before exporting runtime arrays', () => {
		const counters = { builds: 0, certifications: 0, geometries: 0 };
		setNeighborIndexCounters(counters);
		try {
			const points = new Float64Array([0, 1, 2, 3]);
			buildNeighborIndex(points, 4, 1, 'kd_tree', 1, 'euclidean', 2);
			expect(counters.builds).toBe(1);
			expect(counters.certifications).toBe(1);
			expect(counters.geometries).toBeGreaterThan(0);
		} finally {
			setNeighborIndexCounters();
		}
	});
	test('builds deterministic complete layouts and emits final build counts', () => {
		const points = Float64Array.from({ length: 41 * 2 }, (_, i) => (i * 37) % 17);
		for (const algorithm of ['kd_tree', 'ball_tree'] as const) {
			const snapshots: number[] = [];
			let last: import('./neighbor-index').NeighborBuildProgress | undefined;
			const build = () =>
				buildNeighborIndex(
					points,
					41,
					2,
					algorithm,
					2,
					'euclidean',
					2,
					() => false,
					(update) => {
						last = update;
						snapshots.push(update.completed);
					}
				);
			const first = build(),
				second = build(),
				layout = neighborIndexLayout(41, 2, 2, algorithm);
			expect(packNeighborIndex(first)).toEqual(packNeighborIndex(second));
			expect(first.permutation.length).toBe(41);
			expect(Array.from(first.permutation).sort((a, b) => a - b)).toEqual(
				Array.from({ length: 41 }, (_, i) => i)
			);
			expect(snapshots.at(-1)).toBe(41);
			expect(last).toMatchObject({
				completed: 41,
				total: 41,
				indexDepth: layout.levels - 1,
				indexNodes: layout.nodes,
				indexLeaves: 2 ** (layout.levels - 1)
			});
			const ranges: [number, number, number][] = [[0, 41, 0]];
			const sizes: number[] = [];
			while (ranges.length) {
				const [start, end, depth] = ranges.pop()!;
				if (depth === layout.levels - 1) sizes.push(end - start);
				else {
					const middle = start + Math.floor((end - start) / 2);
					ranges.push([start, middle, depth + 1], [middle, end, depth + 1]);
				}
			}
			expect(sizes.reduce((sum, size) => sum + size, 0)).toBe(41);
			expect(Math.min(...sizes)).toBeGreaterThanOrEqual(2);
			expect(packNeighborIndex(first).length).toBe(layout.length);
			expect(unpackNeighborIndex(packNeighborIndex(first), 41, 2, algorithm, 2)).toEqual(
				first
			);
			const compact = JSON.parse(JSON.stringify(compactNeighborIndex(first)));
			expect(parseCompactNeighborIndex(compact, 41, 2, algorithm, 2)).toEqual(compact);
		}
	});
	test('rejects invalid dimensions, metadata and semantic bounds', () => {
		expect(() => neighborIndexLayout(Number.MAX_SAFE_INTEGER, 2, 1, 'kd_tree')).toThrow();
		expect(() => neighborIndexLayout(10, 2, 0, 'kd_tree')).toThrow();
		const points = new Float64Array([0, 1, 2, 3]);
		const index = buildNeighborIndex(points, 4, 1, 'kd_tree', 1, 'euclidean', 2);
		const compact = compactNeighborIndex(index);
		expect(() =>
			parseCompactNeighborIndex({ ...compact, derived: [] }, 4, 1, 'kd_tree', 1)
		).toThrow();
		expect(() =>
			parseCompactNeighborIndex({ ...compact, permutation: [0, 0, 2, 3] }, 4, 1, 'kd_tree', 1)
		).toThrow();
		expect(() =>
			copyRuntimeNeighborIndex({ ...index, lower: new Float64Array(1) }, 4, 1, 'kd_tree', 1)
		).toThrow();
		expect(() =>
			copyRuntimeNeighborIndex({ ...index, levels: 1 }, 4, 1, 'kd_tree', 1)
		).toThrow();
		expect(() =>
			copyRuntimeNeighborIndex(
				{ ...index, permutation: new Uint32Array([0, 0, 2, 3]) },
				4,
				1,
				'kd_tree',
				1
			)
		).toThrow();
		const lower = index.lower.slice();
		lower[0] = 1;
		expect(() =>
			certifyNeighborIndex({ ...index, lower }, points, 4, 1, 'euclidean', 2)
		).toThrow();
		const ball = buildNeighborIndex(points, 4, 1, 'ball_tree', 1, 'euclidean', 2);
		const radii = ball.radii!.slice();
		radii[0] = 0;
		expect(() =>
			certifyNeighborIndex({ ...ball, radii }, points, 4, 1, 'euclidean', 2)
		).toThrow();
	});
	test('keeps overflowing radii out of JSON and untrusted bounds out of queries', () => {
		const points = new Float64Array([-Number.MAX_VALUE, Number.MAX_VALUE]);
		const index = buildNeighborIndex(points, 2, 1, 'ball_tree', 2, 'euclidean', 2);
		expect(Number.isFinite(index.centroids![0])).toBe(true);
		expect(index.radii![0]).toBe(Infinity);
		const runtime = unpackNeighborIndex(packNeighborIndex(index), 2, 1, 'ball_tree', 2);
		expect(runtime.radii![0]).toBe(Infinity);
		const compact = JSON.parse(JSON.stringify(compactNeighborIndex(index)));
		expect(Object.keys(compact).sort()).toEqual([
			'algorithm',
			'leafSize',
			'levels',
			'permutation',
			'version'
		]);
		parseCompactNeighborIndex(compact, 2, 1, 'ball_tree', 2);
		const forged = {
			...runtime,
			lower: new Float64Array([0]),
			upper: new Float64Array([0]),
			centroids: new Float64Array([0]),
			radii: new Float64Array([0])
		};
		const structural = copyRuntimeNeighborIndex(forged, 2, 1, 'ball_tree', 2);
		const query = new Float64Array([Number.MAX_VALUE]);
		expect(queryNeighbors(points, 2, 1, query, 1, 'euclidean', 2, structural, false)).toEqual(
			queryNeighbors(points, 2, 1, query, 1, 'euclidean', 2)
		);
		expect(() => certifyNeighborIndex(structural, points, 2, 1, 'euclidean', 2)).toThrow();
	});
	test('checks cancellation at nodes and during partition work', () => {
		const points = Float64Array.from({ length: 10000 }, (_, row) => 10000 - row);
		expect(() =>
			buildNeighborIndex(points, points.length, 1, 'kd_tree', 1, 'euclidean', 2, () => true)
		).toThrow('__WEB_ML_CANCELLED__');
		let checks = 0;
		expect(() =>
			buildNeighborIndex(
				points,
				points.length,
				1,
				'kd_tree',
				1,
				'euclidean',
				2,
				() => ++checks >= 2
			)
		).toThrow('__WEB_ML_CANCELLED__');
	});
});
