import { describe, expect, test } from 'bun:test';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { parseCli } from './cli';
import { datasetHash, sha256Canonical, type MaterialisedDataset } from './manifest';
import {
	requireChromium,
	makeSchedule,
	runBrowserBenchmark,
	startBenchmarkServer,
	timingCsv,
	timingSummary,
	TIMING_COLUMNS
} from './browser-benchmark';

const nativeRows = () => [
	{ phase: 'cold' as const, repeat_index: 0, fit_native_ms: 2, predict_ms: 1 },
	...(['warmup', 'warmup', 'warm', 'warm', 'warm', 'warm', 'warm'] as const).map((phase, i) => ({
		phase,
		repeat_index: i,
		fit_native_ms: 1,
		predict_ms: 0.5
	}))
];

describe('browser benchmark infrastructure', () => {
	test('archives the native tree seed without adding a web tree option', () => {
		for (const id of ['decision-tree-classifier', 'decision-tree-regressor']) {
			const cases = makeSchedule(parseCli('browser', ['--model', id, '--seed', '431']));
			expect(cases.length).toBeGreaterThan(0);
			for (const item of cases) {
				expect(item.sklearn_options.random_state).toBe(431);
				expect(item.work.options.randomState).toBeUndefined();
				expect(item.fixture.sklearn_options).toEqual(item.sklearn_options);
			}
		}
	});
	test('covers the catalogue and records expensive-model caps', () => {
		const fast = makeSchedule(parseCli('browser', ['--profile', 'fast']));
		expect(new Set(fast.map((c) => c.work.model_id)).size).toBe(16);
		expect(fast).toHaveLength(48);
		expect(
			fast
				.filter((c) => c.work.model_id === 'mlp-regressor')
				.every((c) => c.work.repeats === 3)
		).toBe(true);
		const long = makeSchedule(
			parseCli('browser', [
				'--model',
				'support-vector-regressor',
				'--profile',
				'dissertation'
			])
		);
		expect(long.some((c) => c.work.n === 5000 && c.excluded)).toBe(true);
		expect(long.filter((c) => !c.excluded).every((c) => c.work.repeats === 5)).toBe(true);
	});
	test('builds a browser harness and serves isolated JavaScript and packaged assets', async () => {
		const server = await startBenchmarkServer();
		try {
			for (const path of [
				'/',
				'/harness.js',
				'/dist/index.js',
				'/dist/training-worker-pca.js',
				'/dist/wasm/linear-regression.v2.wasm',
				'/not-found'
			]) {
				const response = await fetch(server.url + path);
				expect(response.headers.get('cross-origin-opener-policy')).toBe('same-origin');
				expect(response.headers.get('cross-origin-embedder-policy')).toBe('require-corp');
				expect(response.headers.get('cross-origin-resource-policy')).toBe('same-origin');
				expect(response.status).toBe(path === '/not-found' ? 404 : 200);
				if (path === '/harness.js') {
					expect(response.headers.get('content-type')).toContain(
						'application/javascript'
					);
					const js = await response.text();
					expect(js).toContain('/dist/index.js');
					expect(js).toContain('import(');
				}
				if (path === '/dist/wasm/linear-regression.v2.wasm')
					expect(response.headers.get('content-type')).toBe('application/wasm');
			}
			const invalid = await fetch(server.url + '/dist/%2e%2e%2fpackage.json');
			expect(invalid.status).toBe(404);
		} finally {
			await server.stop();
		}
	}, 30000);
	test('summarises timing samples and explains small samples', () => {
		expect(timingSummary([1, 2, 3, 4])).toEqual({
			count: 4,
			median: 2.5,
			q1: 1.75,
			q3: 3.25,
			p95: 3.8499999999999996,
			caveat: 'p95 is unstable with fewer than 20 samples'
		});
		expect(timingSummary([]).median).toBeNull();
		expect(() => timingSummary([NaN])).toThrow();
		expect(timingCsv([]).trim()).toBe(TIMING_COLUMNS.join(','));
	});
	test('reports missing Chromium with actionable setup', async () => {
		await expect(requireChromium('/definitely/missing/chromium')).rejects.toThrow(
			'bunx playwright-core install chromium'
		);
		await expect(
			runBrowserBenchmark({ ...parseCli('browser', ['--native-only']), datasets: ['iris'] })
		).rejects.toMatchObject({ exitCode: 2 });
	});
	test('native-only keeps browser rows explicitly unmeasured and never needs Chromium', async () => {
		const output = await mkdtemp(join(tmpdir(), 'browser-native-'));
		try {
			const config = parseCli('browser', [
				'--model',
				'linear-regression',
				'--native-only',
				'--output',
				output
			]);
			const result = await runBrowserBenchmark(config, {
				native: async (item) => ({
					schema_version: 1,
					model_id: item.work.model_id,
					rows: nativeRows(),
					environment: { sklearn: '1.9.1', threadpools: [] }
				})
			});
			expect(result.exitCode).toBe(0);
			expect(
				result.rows
					.filter((r) => r.runtime === 'browser-chromium-web-ml')
					.every((r) => r.status === 'unsupported' && r.fit_worker_ms === 'not-measured')
			).toBe(true);
			expect(
				result.rows
					.filter((r) => r.runtime === 'native-python-sklearn')
					.every(
						(r) =>
							r.fit_native_ms !== 'not-measured' && r.cold_start_ms === 'not-measured'
					)
			).toBe(true);
			const csv = await Bun.file(`${output}/timings.csv`).text();
			expect(csv.split('\n')[0]).toBe(TIMING_COLUMNS.join(','));
			expect(await Bun.file(`${output}/manifest.json`).exists()).toBe(true);
			const manifest = await Bun.file(`${output}/manifest.json`).json();
			for (const item of manifest.cases as { case_sha256: string; path: string }[]) {
				const fixture = await Bun.file(`${output}/${item.path}`).json();
				expect(sha256Canonical(fixture)).toBe(item.case_sha256);
				const input = await Bun.file(
					`${output}/inputs/${fixture.input_sha256}.json`
				).json();
				expect(sha256Canonical(input)).toBe(fixture.input_sha256);
			}
			for (const item of manifest.datasets as { sha256: string; path: string }[]) {
				const data = (await Bun.file(
					`${output}/${item.path}`
				).json()) as MaterialisedDataset;
				expect(datasetHash(data)).toBe(item.sha256);
			}
		} finally {
			await rm(output, { recursive: true, force: true });
		}
	});
	test('retains unavailable memory and warm repeat fields from a browser adapter', async () => {
		const output = await mkdtemp(join(tmpdir(), 'browser-mock-'));
		try {
			const config = parseCli('browser', [
				'--model',
				'linear-regression',
				'--output',
				output
			]);
			const result = await runBrowserBenchmark(config, {
				chromiumPath: process.execPath,
				browser: async () => ({
					version: 'test',
					diagnostics: [],
					memory: [],
					rows: [
						{
							phase: 'cold',
							repeat_index: 0,
							esm_load_ms: 1,
							client_construct_ms: 1,
							cold_start_ms: 10,
							pure_compute_fit_ms: 'not-measured',
							ready_before_fit_ms: 'not-measured',
							fit_worker_ms: 2,
							orchestrator_duration_ms: 3,
							train_end_to_end_ms: 5,
							predict_ms: 1,
							max_frame_gap_ms: 4,
							p95_frame_gap_ms: 3,
							long_frame_count: 0,
							sampled_memory_max_bytes: 'not-measured',
							memory_sample_count: 0,
							inter_fit_gap_ms: 'not-measured'
						} as const,
						{
							phase: 'memory-probe',
							repeat_index: 0,
							esm_load_ms: 'not-measured',
							client_construct_ms: 'not-measured',
							cold_start_ms: 'not-measured',
							pure_compute_fit_ms: 'not-measured',
							ready_before_fit_ms: 'not-measured',
							fit_worker_ms: 'not-measured',
							orchestrator_duration_ms: 'not-measured',
							train_end_to_end_ms: 'not-measured',
							predict_ms: 'not-measured',
							max_frame_gap_ms: 'not-measured',
							p95_frame_gap_ms: 'not-measured',
							long_frame_count: 'not-measured',
							sampled_memory_max_bytes: 'not-measured',
							memory_sample_count: 0,
							inter_fit_gap_ms: 2
						} as const,
						...(
							['warmup', 'warmup', 'warm', 'warm', 'warm', 'warm', 'warm'] as const
						).map((phase, i) => ({
							phase,
							repeat_index: i,
							esm_load_ms: 'not-measured' as const,
							client_construct_ms: 'not-measured' as const,
							cold_start_ms: 'not-measured' as const,
							pure_compute_fit_ms: 'not-measured' as const,
							ready_before_fit_ms: 'not-measured' as const,
							fit_worker_ms: 2,
							orchestrator_duration_ms: 3,
							train_end_to_end_ms: 5,
							predict_ms: 1,
							max_frame_gap_ms: 4,
							p95_frame_gap_ms: 3,
							long_frame_count: 0,
							sampled_memory_max_bytes: 'not-measured' as const,
							memory_sample_count: 0,
							inter_fit_gap_ms: 2
						}))
					].sort(
						(a, b) =>
							['cold', 'warmup', 'warm', 'memory-probe'].indexOf(a.phase) -
							['cold', 'warmup', 'warm', 'memory-probe'].indexOf(b.phase)
					)
				}),
				native: async (item) => ({
					schema_version: 1,
					model_id: item.work.model_id,
					rows: nativeRows(),
					environment: { sklearn: '1.9.1' }
				})
			});
			expect(result.exitCode).toBe(0);
			expect(
				result.rows
					.filter((r) => r.phase === 'memory-probe')
					.every(
						(r) =>
							r.sampled_memory_max_bytes === 'not-measured' &&
							r.memory_sample_count === 0
					)
			).toBe(true);
		} finally {
			await rm(output, { recursive: true, force: true });
		}
	}, 30000);
});
