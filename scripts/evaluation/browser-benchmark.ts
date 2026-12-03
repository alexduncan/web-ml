import { chromium } from 'playwright-core';
import { mkdtemp, realpath, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { catalogue, seededQualityOptions } from './catalogue';
import { parseCli, csvCell, CliError, type EvaluationOptions } from './cli';
import { buildScalingDataset } from './datasets';
import {
	canonicalJson,
	collectRunManifest,
	nonQualityResultFields,
	datasetHash,
	sha256Canonical,
	type MaterialisedDataset,
	type TimingRow
} from './manifest';
import type { BrowserMeasurement, BrowserWork } from './browser-harness';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const requiredAssets = [
	'index.js',
	'training-orchestrator.js',
	'training-orchestrator-dedicated.js',
	'training-worker-probe.js',
	...[
		'linear',
		'logistic',
		'mlp',
		'clustering',
		'pca',
		'tree',
		'neighbors',
		'naive-bayes',
		'svm'
	].map((p) => `training-worker-${p}.js`),
	'wasm/linear-regression.v2.wasm',
	'wasm/logistic-regression.v1.wasm',
	'wasm/libsvm.js',
	'wasm/libsvm.wasm'
];
const headers = {
	'Cross-Origin-Opener-Policy': 'same-origin',
	'Cross-Origin-Embedder-Policy': 'require-corp',
	'Cross-Origin-Resource-Policy': 'same-origin'
};
export const TIMING_COLUMNS = [
	'schema_version',
	'run_id',
	'case_sha256',
	'input_sha256',
	'runtime',
	'model_id',
	'dataset_id',
	'n_samples',
	'n_features',
	'phase',
	'repeat_index',
	'esm_load_ms',
	'client_construct_ms',
	'cold_start_ms',
	'pure_compute_fit_ms',
	'ready_before_fit_ms',
	'fit_worker_ms',
	'orchestrator_duration_ms',
	'train_end_to_end_ms',
	'fit_native_ms',
	'predict_ms',
	'max_frame_gap_ms',
	'p95_frame_gap_ms',
	'long_frame_count',
	'sampled_memory_max_bytes',
	'memory_sample_count',
	'requested_native_threads',
	'effective_native_threads',
	'web_ml_worker_policy',
	'status',
	'reason'
] as const;
type NativeRow = {
	phase: 'cold' | 'warmup' | 'warm';
	repeat_index: number;
	fit_native_ms: number;
	predict_ms: number;
};
interface NativeOutput {
	schema_version: 1;
	model_id: string;
	rows: NativeRow[];
	environment: Record<string, unknown>;
}
type BrowserOutput = {
	rows: BrowserMeasurement[];
	memory: { timestamp_ms: number; bytes: number; overhead_ms: number; scope: string }[];
	version: string;
	diagnostics: string[];
};
interface TimingCase {
	work: BrowserWork;
	dataset: MaterialisedDataset;
	fixture: Record<string, unknown>;
	case_sha256: string;
	input_sha256: string;
	sklearn_options: Record<string, unknown>;
	excluded: boolean;
	exclusion_reason: string | null;
}
type NativeAdapter = (
	item: TimingCase,
	threads: number,
	timeout: number,
	signal: AbortSignal
) => Promise<NativeOutput>;
type BrowserAdapter = (
	item: TimingCase,
	url: string,
	executable: string,
	timeout: number,
	signal: AbortSignal
) => Promise<BrowserOutput>;
export interface BrowserDependencies {
	native?: NativeAdapter;
	browser?: BrowserAdapter;
	chromiumPath?: string;
	now?: () => number;
}
function validateBrowserOutput(output: BrowserOutput, work: BrowserWork): void {
	if (
		!output ||
		typeof output.version !== 'string' ||
		!Array.isArray(output.rows) ||
		!Array.isArray(output.memory) ||
		!Array.isArray(output.diagnostics)
	)
		throw new Error('Invalid browser output');
	for (const [phase, count] of [
		['cold', 1],
		['warmup', work.warmups],
		['warm', work.repeats],
		['memory-probe', 1]
	] as const)
		if (output.rows.filter((row) => row.phase === phase).length !== count)
			throw new Error(`Invalid browser ${phase} row count`);
	const expectedPhases = [
		'cold',
		...Array(work.warmups).fill('warmup'),
		...Array(work.repeats).fill('warm'),
		'memory-probe'
	];
	if (output.rows.some((row, i) => row.phase !== expectedPhases[i]))
		throw new Error('Browser phases are out of order');
	for (const row of output.rows) {
		if (
			row.pure_compute_fit_ms !== 'not-measured' ||
			row.ready_before_fit_ms !== 'not-measured'
		)
			throw new Error('Browser readiness or pure compute was mislabelled');
		const timing = [
			row.esm_load_ms,
			row.client_construct_ms,
			row.cold_start_ms,
			row.fit_worker_ms,
			row.orchestrator_duration_ms,
			row.train_end_to_end_ms,
			row.predict_ms,
			row.max_frame_gap_ms,
			row.p95_frame_gap_ms,
			row.long_frame_count,
			row.sampled_memory_max_bytes,
			row.inter_fit_gap_ms
		];
		if (
			timing.some(
				(v) =>
					v !== 'not-measured' && (typeof v !== 'number' || !Number.isFinite(v) || v < 0)
			)
		)
			throw new Error('Invalid browser timing');
		if (
			row.phase !== 'memory-probe' &&
			(typeof row.fit_worker_ms !== 'number' ||
				typeof row.orchestrator_duration_ms !== 'number' ||
				typeof row.train_end_to_end_ms !== 'number' ||
				typeof row.predict_ms !== 'number' ||
				row.sampled_memory_max_bytes !== 'not-measured' ||
				row.memory_sample_count !== 0)
		)
			throw new Error('Invalid timed browser row');
		if (
			row.phase === 'memory-probe' &&
			(row.train_end_to_end_ms !== 'not-measured' ||
				row.fit_worker_ms !== 'not-measured' ||
				row.memory_sample_count !== output.memory.length)
		)
			throw new Error('Invalid separate memory probe');
	}
	if (
		output.memory.some(
			(s) =>
				!Number.isSafeInteger(s.bytes) ||
				s.bytes < 0 ||
				!Number.isFinite(s.timestamp_ms) ||
				!Number.isFinite(s.overhead_ms) ||
				s.overhead_ms < 0 ||
				s.scope !== 'total-page'
		)
	)
		throw new Error('Invalid memory samples');
}
function validateNativeOutput(output: NativeOutput, work: BrowserWork): void {
	if (
		output.schema_version !== 1 ||
		output.model_id !== work.model_id ||
		output.environment?.sklearn !== '1.9.1' ||
		!Array.isArray(output.rows)
	)
		throw new Error('Invalid native reference output');
	const phases = [
		'cold',
		...Array(work.warmups).fill('warmup'),
		...Array(work.repeats).fill('warm')
	];
	if (
		output.rows.length !== phases.length ||
		output.rows.some(
			(r, i) =>
				r.phase !== phases[i] ||
				!Number.isFinite(r.fit_native_ms) ||
				r.fit_native_ms < 0 ||
				!Number.isFinite(r.predict_ms) ||
				r.predict_ms < 0
		)
	)
		throw new Error('Invalid native timing rows');
}

export function timingCsv(rows: readonly TimingRow[]): string {
	return (
		[
			TIMING_COLUMNS.join(','),
			...rows.map((r) => TIMING_COLUMNS.map((c) => csvCell(r[c])).join(','))
		].join('\n') + '\n'
	);
}
export function timingSummary(values: readonly number[]): {
	count: number;
	median: number | null;
	q1: number | null;
	q3: number | null;
	p95: number | null;
	caveat: string | null;
} {
	if (values.some((v) => !Number.isFinite(v) || v < 0))
		throw new Error('Timings must be finite and non-negative');
	const sorted = [...values].sort((a, b) => a - b);
	const q = (p: number) => {
		const pos = (sorted.length - 1) * p,
			lo = Math.floor(pos),
			hi = Math.ceil(pos);
		return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (pos - lo);
	};
	return {
		count: sorted.length,
		median: sorted.length ? q(0.5) : null,
		q1: sorted.length ? q(0.25) : null,
		q3: sorted.length ? q(0.75) : null,
		p95: sorted.length ? q(0.95) : null,
		caveat: sorted.length < 20 ? 'p95 is unstable with fewer than 20 samples' : null
	};
}
export function requireChromium(path: string): Promise<string> {
	return Bun.file(path)
		.exists()
		.then((exists) => {
			if (!exists)
				throw new Error(
					'Chromium unavailable. Run bunx playwright-core install chromium or provide --chromium-path / WEB_ML_CHROMIUM_PATH.'
				);
			return path;
		});
}
export async function startBenchmarkServer(
	distRoot = join(root, 'dist')
): Promise<{ url: string; stop: () => Promise<void> }> {
	for (const asset of requiredAssets)
		if (!(await Bun.file(join(distRoot, asset)).exists()))
			throw new Error(`Missing dist/${asset}; run bun run build first.`);
	const temp = await mkdtemp(join(tmpdir(), 'web-ml-browser-harness-'));
	try {
		const build = await Bun.build({
			entrypoints: [join(root, 'scripts/evaluation/browser-harness.ts')],
			outdir: temp,
			target: 'browser',
			format: 'esm',
			naming: 'harness.js'
		});
		if (!build.success)
			throw new Error(`Cannot build browser harness: ${build.logs.join('; ')}`);
		const distCanonical = await realpath(distRoot),
			harness = join(temp, 'harness.js'),
			html = join(root, 'scripts/evaluation/browser-harness.html');
		const server = Bun.serve({
			hostname: '127.0.0.1',
			port: 0,
			async fetch(request) {
				const url = new URL(request.url);
				let file: string | undefined;
				if (url.pathname === '/') file = html;
				else if (url.pathname === '/harness.js') file = harness;
				else if (url.pathname.startsWith('/dist/')) {
					try {
						const decoded = decodeURIComponent(url.pathname.slice('/dist/'.length));
						if (
							decoded.includes('\\') ||
							decoded.split('/').some((x) => x === '..' || x === '.' || !x)
						)
							throw new Error('Invalid path');
						const candidate = resolve(distCanonical, decoded);
						if (!candidate.startsWith(distCanonical + sep))
							throw new Error('Invalid path');
						const canonical = await realpath(candidate);
						if (!canonical.startsWith(distCanonical + sep))
							throw new Error('Invalid path');
						file = canonical;
					} catch {
						file = undefined;
					}
				}
				if (!file || !(await Bun.file(file).exists()))
					return new Response('Not found', { status: 404, headers });
				const mime = file.endsWith('.js')
					? 'application/javascript; charset=utf-8'
					: file.endsWith('.wasm')
						? 'application/wasm'
						: file.endsWith('.html')
							? 'text/html; charset=utf-8'
							: 'application/octet-stream';
				return new Response(Bun.file(file), {
					headers: { ...headers, 'Content-Type': mime }
				});
			}
		});
		return {
			url: `http://127.0.0.1:${server.port}`,
			stop: async () => {
				server.stop(true);
				await rm(temp, { recursive: true, force: true });
			}
		};
	} catch (e) {
		await rm(temp, { recursive: true, force: true });
		throw e;
	}
}

async function realBrowser(
	item: TimingCase,
	url: string,
	executable: string,
	timeout: number,
	signal: AbortSignal
): Promise<BrowserOutput> {
	const deadline = Date.now() + timeout;
	const browser = await chromium.launch({ executablePath: executable, headless: true, timeout });
	let context: Awaited<ReturnType<typeof browser.newContext>> | undefined;
	let timer: ReturnType<typeof setTimeout> | undefined;
	const diagnostics: string[] = [];
	try {
		context = await browser.newContext();
		const page = await context.newPage();
		page.on('pageerror', (e) => diagnostics.push(`pageerror: ${e.message}`));
		page.on('console', (m) => {
			if (m.type() === 'error') diagnostics.push(`console: ${m.text()}`);
		});
		await page.goto(url, { waitUntil: 'load', timeout: Math.max(1, deadline - Date.now()) });
		const abort = () => {
			void page.evaluate(() => window.abortBrowserEvaluation?.()).catch(() => undefined);
		};
		signal.addEventListener('abort', abort, { once: true });
		const evaluation = page.evaluate((work) => window.runBrowserEvaluation(work), item.work);
		try {
			const timed = new Promise<never>((_, reject) => {
				timer = setTimeout(
					() => {
						abort();
						reject(new Error('case-timeout'));
					},
					Math.max(1, deadline - Date.now())
				);
			});
			const result = await Promise.race([evaluation, timed]);
			if (signal.aborted) throw new Error('interrupted');
			return { ...result, version: browser.version(), diagnostics };
		} catch (e) {
			abort();
			await Promise.race([
				evaluation.catch(() => undefined),
				new Promise<void>((resolve) => setTimeout(resolve, 5000))
			]);
			const stage = await Promise.race([
				page.evaluate(() => window.benchmarkStage ?? 'unknown').catch(() => 'unknown'),
				new Promise<string>((resolve) => setTimeout(() => resolve('unknown'), 1000))
			]);
			throw new Error(
				`${e instanceof Error ? e.message : String(e)} (stage: ${stage})${diagnostics.length ? `; ${diagnostics.join('; ')}` : ''}`
			);
		} finally {
			signal.removeEventListener('abort', abort);
			if (timer) clearTimeout(timer);
		}
	} finally {
		if (context)
			await Promise.race([
				context.close().catch(() => undefined),
				new Promise<void>((resolve) => setTimeout(resolve, 5000))
			]);
		await Promise.race([
			browser.close().catch(() => undefined),
			new Promise<void>((resolve) => setTimeout(resolve, 5000))
		]);
	}
}
async function nativeReference(
	item: TimingCase,
	threads: number,
	timeout: number,
	signal: AbortSignal
): Promise<NativeOutput> {
	const child = Bun.spawn({
		cmd: [
			process.env.WEB_ML_SKLEARN_PYTHON ?? 'python3',
			join(root, 'scripts/sklearn-reference/reference_benchmark.py')
		],
		stdin: 'pipe',
		stdout: 'pipe',
		stderr: 'pipe'
	});
	let timed = false;
	let force: ReturnType<typeof setTimeout> | undefined;
	const stop = () => {
		child.kill('SIGTERM');
		force ??= setTimeout(() => child.kill('SIGKILL'), 5000);
	};
	const timer = setTimeout(() => {
		timed = true;
		stop();
	}, timeout);
	if (signal.aborted) stop();
	else signal.addEventListener('abort', stop, { once: true });
	try {
		child.stdin.write(
			JSON.stringify({
				schema_version: 1,
				...item.work,
				sklearn_options: item.sklearn_options,
				threads
			})
		);
		child.stdin.end();
		const [out, err, code] = await Promise.all([
			new Response(child.stdout).text(),
			new Response(child.stderr).text(),
			child.exited
		]);
		if (timed) throw new Error('case-timeout');
		if (signal.aborted) throw new Error('interrupted');
		if (code !== 0) throw new Error(`Native reference failed (${code}): ${err || out}`);
		const value = JSON.parse(out) as NativeOutput;
		validateNativeOutput(value, item.work);
		if (err.trim()) value.environment.stderr = err.trim();
		return value;
	} finally {
		clearTimeout(timer);
		if (force) clearTimeout(force);
		signal.removeEventListener('abort', stop);
		if (child.exitCode === null) {
			child.kill('SIGKILL');
			await child.exited;
		}
	}
}

export function makeSchedule(config: EvaluationOptions): TimingCase[] {
	const entries = catalogue.filter(
		(e) => e.id !== 'pca-pipeline' && (!config.models.length || config.models.includes(e.id))
	);
	const sizes = config.profile === 'fast' ? [100, 500, 1000] : [100, 1000, 5000];
	const shapes = [
		...sizes.map((n) => ({ n, p: 10 })),
		...(config.profile === 'dissertation' ? [5, 20, 50].map((p) => ({ n: 1000, p })) : [])
	];
	return config.seeds.flatMap((seed) =>
		entries.flatMap((entry) =>
			shapes.map(({ n, p }) => {
				const task =
					entry.task === 'classification'
						? 'classification'
						: entry.task === 'regression'
							? 'regression'
							: 'clustering';
				const identified = (d: MaterialisedDataset, s: number) => {
					const base = { ...d, dataset_id: `${d.dataset_id}-seed-${s}`, sha256: '' };
					return { ...base, sha256: datasetHash(base) };
				};
				let dataset = identified(buildScalingDataset(n, p, task, seed), seed);
				let holdout = identified(
					buildScalingDataset(50, p, task, (seed + 1) >>> 0),
					(seed + 1) >>> 0
				);
				if (entry.id === 'multinomial-nb' || entry.id === 'bernoulli-nb') {
					const update = (d: MaterialisedDataset) => {
						const base = {
							...d,
							dataset_id: `${d.dataset_id}-nonnegative`,
							x: d.x.map(Math.abs),
							sha256: ''
						};
						return { ...base, sha256: datasetHash(base) };
					};
					dataset = update(dataset);
					holdout = update(holdout);
				}
				const options = seededQualityOptions(entry.id, n, seed);
				const costly = [
						'mlp-classifier',
						'mlp-regressor',
						'support-vector-classifier',
						'support-vector-regressor'
					].includes(entry.id),
					warmups = config.profile === 'fast' ? 2 : 3,
					repeats = costly
						? config.profile === 'fast'
							? 3
							: 5
						: config.profile === 'fast'
							? 5
							: 15,
					excluded = costly && n > 1000;
				const input = {
						schema_version: 1,
						model_id: entry.id,
						n,
						p,
						train_x: dataset.x,
						train_y: dataset.y,
						test_x: holdout.x,
						class_labels: dataset.class_labels
					},
					input_sha256 = sha256Canonical(input);
				const fixture = {
					schema_version: 1,
					model_id: entry.id,
					dataset_sha256: dataset.sha256,
					input_sha256,
					n,
					p,
					seed,
					web_options: options.web,
					sklearn_options: options.sklearn,
					warmups,
					repeats,
					excluded,
					exclusion_reason: excluded ? 'Cost cap: MLP/SVC/SVR maximum n=1000.' : null
				};
				const case_sha256 = sha256Canonical(fixture);
				const work: BrowserWork = {
					model_id: entry.id,
					task: entry.task,
					options: options.web,
					n,
					p,
					train_x: dataset.x,
					train_y: dataset.y as number[] | null,
					test_x: holdout.x,
					class_labels: dataset.class_labels as number[] | null,
					warmups,
					repeats,
					case_sha256,
					input_sha256
				};
				return {
					work,
					dataset,
					fixture,
					case_sha256,
					input_sha256,
					sklearn_options: options.sklearn,
					excluded,
					exclusion_reason: fixture.exclusion_reason
				};
			})
		)
	);
}
const absent = 'not-measured' as const;
function blank(
	item: TimingCase,
	run_id: string,
	runtime: TimingRow['runtime'],
	phase: TimingRow['phase'],
	status: TimingRow['status'],
	reason: string | null,
	threads: number
): TimingRow {
	return {
		schema_version: 1,
		run_id,
		case_sha256: item.case_sha256,
		input_sha256: item.input_sha256,
		runtime,
		model_id: item.work.model_id,
		dataset_id: item.dataset.dataset_id,
		n_samples: item.work.n,
		n_features: item.work.p,
		phase,
		repeat_index: 0,
		esm_load_ms: absent,
		client_construct_ms: absent,
		cold_start_ms: absent,
		pure_compute_fit_ms: absent,
		ready_before_fit_ms: absent,
		fit_worker_ms: absent,
		orchestrator_duration_ms: absent,
		train_end_to_end_ms: absent,
		fit_native_ms: absent,
		predict_ms: absent,
		max_frame_gap_ms: absent,
		p95_frame_gap_ms: absent,
		long_frame_count: absent,
		sampled_memory_max_bytes: absent,
		memory_sample_count: 0,
		requested_native_threads: runtime === 'native-python-sklearn' ? threads : absent,
		effective_native_threads: absent,
		web_ml_worker_policy: 'dynamic maximum four',
		status,
		reason
	};
}
export async function runBrowserBenchmark(
	config: EvaluationOptions,
	dependencies: BrowserDependencies = {}
): Promise<{ exitCode: number; rows: TimingRow[] }> {
	if (config.datasets.length || config.datasetManifests.length)
		throw new CliError('Dataset filters are inapplicable to the fixed scaling benchmark.');
	const now = dependencies.now ?? Date.now,
		started = now(),
		started_utc = new Date().toISOString(),
		run_id = `browser-${crypto.randomUUID()}`,
		schedule = makeSchedule(config),
		controller = new AbortController(),
		stop = () => controller.abort();
	process.once('SIGINT', stop);
	process.once('SIGTERM', stop);
	let server: Awaited<ReturnType<typeof startBenchmarkServer>> | undefined;
	try {
		let executable = 'not-measured';
		if (!config.nativeOnly) {
			executable = await requireChromium(
				dependencies.chromiumPath ??
					config.chromiumPath ??
					process.env.WEB_ML_CHROMIUM_PATH ??
					chromium.executablePath()
			);
			server = await startBenchmarkServer();
		}
		const design = {
			schema_version: 1,
			id: 'browser-timing-v1',
			profile: config.profile,
			seeds: config.seeds,
			cases: schedule.map((s) => ({
				case_sha256: s.case_sha256,
				input_sha256: s.input_sha256,
				model_id: s.work.model_id,
				n: s.work.n,
				p: s.work.p,
				options: s.work.options,
				sklearn_options: s.sklearn_options,
				warmups: s.work.warmups,
				repeats: s.work.repeats,
				excluded: s.excluded,
				reason: s.exclusion_reason
			}))
		};
		const design_sha256 = sha256Canonical(design);
		await Bun.write(`${config.output}/design.json`, canonicalJson(design) + '\n');
		const datasets = new Map(schedule.map((s) => [s.dataset.sha256, s.dataset]));
		for (const d of datasets.values())
			await Bun.write(`${config.output}/datasets/${d.sha256}.json`, canonicalJson(d) + '\n');
		const rows: TimingRow[] = [],
			records: Record<string, unknown>[] = [],
			refs: { id: string; case_sha256: string; path: string }[] = [];
		let chromiumVersion = 'not-measured',
			nativeEnvironment: Record<string, unknown> | undefined;
		for (const item of schedule) {
			const fixture = item.fixture;
			const input = {
				schema_version: 1,
				model_id: item.work.model_id,
				n: item.work.n,
				p: item.work.p,
				train_x: item.work.train_x,
				train_y: item.work.train_y,
				test_x: item.work.test_x,
				class_labels: item.work.class_labels
			};
			await Bun.write(
				`${config.output}/cases/${item.case_sha256}.json`,
				canonicalJson(fixture) + '\n'
			);
			await Bun.write(
				`${config.output}/inputs/${item.input_sha256}.json`,
				canonicalJson(input) + '\n'
			);
			refs.push({
				id: `${item.work.model_id}/${item.work.n}/${item.work.p}/${item.case_sha256}`,
				case_sha256: item.case_sha256,
				path: `cases/${item.case_sha256}.json`
			});
			let status: 'pass' | 'warn' | 'unsupported' | 'error' = 'pass',
				reason: string | null = null;
			const diagnostics: string[] = [];
			const caseStarted = now();
			const timeout = () =>
				Math.max(
					1,
					Math.min(
						config.caseTimeoutMs - (now() - caseStarted),
						config.maxRuntimeMs - (now() - started)
					)
				);
			if (item.excluded) {
				status = 'unsupported';
				reason = item.exclusion_reason;
				rows.push(
					blank(
						item,
						run_id,
						'browser-chromium-web-ml',
						'cold',
						status,
						reason,
						config.threads
					),
					blank(
						item,
						run_id,
						'native-python-sklearn',
						'cold',
						status,
						reason,
						config.threads
					)
				);
			} else if (controller.signal.aborted || now() - started >= config.maxRuntimeMs) {
				status = 'error';
				reason = controller.signal.aborted ? 'interrupted' : 'budget-exceeded';
				rows.push(
					blank(
						item,
						run_id,
						'browser-chromium-web-ml',
						'cold',
						status,
						reason,
						config.threads
					),
					blank(
						item,
						run_id,
						'native-python-sklearn',
						'cold',
						status,
						reason,
						config.threads
					)
				);
			} else {
				if (config.nativeOnly) {
					status = 'unsupported';
					reason = 'native-only; browser not measured';
					rows.push(
						blank(
							item,
							run_id,
							'browser-chromium-web-ml',
							'cold',
							'unsupported',
							reason,
							config.threads
						)
					);
				} else
					try {
						const adapter = dependencies.browser ?? realBrowser;
						let measured = await adapter(
							item,
							server!.url,
							executable,
							timeout(),
							controller.signal
						);
						validateBrowserOutput(measured, item.work);
						if (
							measured.rows.some(
								(r) =>
									(r.phase === 'warm' || r.phase === 'warmup') &&
									typeof r.inter_fit_gap_ms === 'number' &&
									r.inter_fit_gap_ms >= 5000
							)
						) {
							diagnostics.push(
								'Warm fit gap reached pool idle timeout; restarting case.'
							);
							if (timeout() > 5000)
								measured = await adapter(
									item,
									server!.url,
									executable,
									timeout(),
									controller.signal
								);
							validateBrowserOutput(measured, item.work);
							if (
								measured.rows.some(
									(r) =>
										(r.phase === 'warm' || r.phase === 'warmup') &&
										typeof r.inter_fit_gap_ms === 'number' &&
										r.inter_fit_gap_ms >= 5000
								)
							)
								throw new Error('Warm fit gap exceeded pool idle timeout');
						}
						chromiumVersion = measured.version;
						diagnostics.push(...measured.diagnostics);
						if (measured.diagnostics.length) status = 'warn';
						await Bun.write(
							`${config.output}/memory/${item.case_sha256}.json`,
							canonicalJson({
								schema_version: 1,
								case_sha256: item.case_sha256,
								samples: measured.memory
							}) + '\n'
						);
						await Bun.write(
							`${config.output}/browser-raw/${item.case_sha256}.json`,
							canonicalJson({ schema_version: 1, ...measured }) + '\n'
						);
						for (const b of measured.rows)
							rows.push({
								...blank(
									item,
									run_id,
									'browser-chromium-web-ml',
									b.phase,
									status,
									null,
									config.threads
								),
								...b,
								fit_native_ms: absent
							});
					} catch (e) {
						status = 'error';
						reason = e instanceof Error ? e.message : String(e);
						rows.push(
							blank(
								item,
								run_id,
								'browser-chromium-web-ml',
								'cold',
								'error',
								reason,
								config.threads
							)
						);
					}
				if (now() - started >= config.maxRuntimeMs || controller.signal.aborted) {
					status = 'error';
					reason = controller.signal.aborted ? 'interrupted' : 'budget-exceeded';
					rows.push(
						blank(
							item,
							run_id,
							'native-python-sklearn',
							'cold',
							'error',
							reason,
							config.threads
						)
					);
				} else
					try {
						const native = await (dependencies.native ?? nativeReference)(
							item,
							config.threads,
							timeout(),
							controller.signal
						);
						validateNativeOutput(native, item.work);
						nativeEnvironment ??= native.environment;
						const threadCounts = Array.isArray(native.environment.threadpools)
							? native.environment.threadpools
									.map((p: unknown) =>
										typeof p === 'object' && p !== null && 'num_threads' in p
											? Number(p.num_threads)
											: NaN
									)
									.filter(Number.isFinite)
							: [];
						const effective = threadCounts.length ? Math.max(...threadCounts) : absent;
						const warning =
							typeof native.environment.stderr === 'string'
								? native.environment.stderr
								: null;
						if (warning) {
							diagnostics.push(warning);
							if (status === 'pass') status = 'warn';
						}
						await Bun.write(
							`${config.output}/native-raw/${item.case_sha256}.json`,
							canonicalJson(native) + '\n'
						);
						for (const n of native.rows)
							rows.push({
								...blank(
									item,
									run_id,
									'native-python-sklearn',
									n.phase,
									warning ? 'warn' : 'pass',
									warning,
									config.threads
								),
								...n,
								effective_native_threads: effective
							});
					} catch (e) {
						status = 'error';
						reason = e instanceof Error ? e.message : String(e);
						rows.push(
							blank(
								item,
								run_id,
								'native-python-sklearn',
								'cold',
								'error',
								reason,
								config.threads
							)
						);
					}
			}
			records.push({
				...nonQualityResultFields(),
				schema_version: 1,
				run_id,
				id: `${item.work.model_id}/${item.work.n}/${item.work.p}/${item.case_sha256}`,
				case_sha256: item.case_sha256,
				input_sha256: item.input_sha256,
				dataset_sha256: item.dataset.sha256,
				design_sha256,
				model_id: item.work.model_id,
				dataset_id: item.dataset.dataset_id,
				family: 'browser',
				status,
				reason,
				diagnostics: diagnostics.map((message) => ({
					code: 'browser-diagnostic',
					severity: 'warn',
					message,
					expected: null,
					observed: null,
					specification_ref: null,
					known_discrepancy: false
				})),
				notes: `warmups ${item.work.warmups}, repeats ${item.work.repeats}; ${['mlp-classifier', 'mlp-regressor', 'support-vector-classifier', 'support-vector-regressor'].includes(item.work.model_id) ? 'expensive-model repeat reduction and n<=1000 cap' : 'standard profile'}`
			});
		}
		const manifest = collectRunManifest({
			run_id,
			family: 'browser',
			started_utc,
			command: process.argv.slice(1),
			resolved_config: { ...config },
			threads: {
				requested_native: config.threads,
				effective_native: 'unknown',
				web_ml_policy: 'dynamic maximum four',
				hardware_concurrency: 'unknown'
			},
			profile: config.profile,
			seeds: config.seeds,
			budgets: {
				run_ms: config.maxRuntimeMs,
				case_ms: config.caseTimeoutMs,
				teardown_ms: config.teardownMs
			},
			datasets: [...datasets.values()].map((d) => ({
				id: d.dataset_id,
				sha256: d.sha256,
				path: `datasets/${d.sha256}.json`
			})),
			cases: refs,
			design_sha256,
			metric_policy_version: 'browser-timing-v1',
			source_runs: []
		});
		manifest.environment.chromium = chromiumVersion;
		manifest.environment.browser_executable = executable;
		manifest.environment.playwright_core = '1.65.1';
		manifest.environment.browser_flags = 'Playwright default headless flags';
		for (const key of ['python', 'numpy', 'scipy', 'sklearn'] as const)
			if (typeof nativeEnvironment?.[key] === 'string')
				manifest.environment[key] = nativeEnvironment[key] as string;
		if (Array.isArray(nativeEnvironment?.threadpools)) {
			const counts = nativeEnvironment.threadpools
				.map((pool: unknown) =>
					typeof pool === 'object' && pool !== null && 'num_threads' in pool
						? Number(pool.num_threads)
						: NaN
				)
				.filter(Number.isFinite);
			if (counts.length) manifest.threads.effective_native = Math.max(...counts);
		}
		await Bun.write(`${config.output}/manifest.json`, canonicalJson(manifest) + '\n');
		await Bun.write(
			`${config.output}/cases.jsonl`,
			records.map(canonicalJson).join('\n') + '\n'
		);
		await Bun.write(`${config.output}/timings.csv`, timingCsv(rows));
		const lines = [
			'# Browser and native timing',
			'',
			`Chromium: ${chromiumVersion}; native threads requested: ${config.threads}.`,
			'Browser wall intervals and native fit intervals have different runtime boundaries and are not algorithmic speed comparisons. HTTP/OS cache state, power mode and thermal state are uncontrolled. Memory values are sampled page totals, not peak process memory.',
			'',
			'| Runtime | Model | n | p | Warm fit median ms | n | p95 caveat |',
			'| --- | --- | --- | --- | --- | --- | --- |'
		];
		for (const item of schedule)
			for (const runtime of ['browser-chromium-web-ml', 'native-python-sklearn'] as const) {
				const values = rows
					.filter(
						(r) =>
							r.case_sha256 === item.case_sha256 &&
							r.runtime === runtime &&
							r.phase === 'warm' &&
							(r.status === 'pass' || r.status === 'warn')
					)
					.map((r) =>
						runtime === 'browser-chromium-web-ml'
							? r.train_end_to_end_ms
							: r.fit_native_ms
					)
					.filter((v): v is number => typeof v === 'number');
				const summary = timingSummary(values);
				lines.push(
					`| ${runtime} | ${item.work.model_id} | ${item.work.n} | ${item.work.p} | ${summary.median ?? 'not-measured'} | ${summary.count} | ${summary.caveat ?? ''} |`
				);
			}
		lines.push(
			'',
			'## Non-passing cases',
			'',
			...records
				.filter((r) => r.status !== 'pass')
				.map(
					(r) =>
						`- ${r.model_id}/${r.id}: ${r.status} ${r.reason ?? ''} ${Array.isArray(r.diagnostics) ? r.diagnostics.map((d: { message: string }) => d.message).join('; ') : ''}`
				),
			''
		);
		await Bun.write(`${config.output}/report.md`, lines.join('\n'));
		return { exitCode: records.some((r) => r.status === 'error') ? 1 : 0, rows };
	} finally {
		if (server) await server.stop();
		process.removeListener('SIGINT', stop);
		process.removeListener('SIGTERM', stop);
	}
}
if (import.meta.main) {
	try {
		const config = parseCli('browser', Bun.argv.slice(2));
		if (config.help) {
			await Bun.stdout.write(
				'Usage: bun run evaluation:browser -- [--model ID] [--profile fast|dissertation] [--seed N] [--output DIR] [--format json|csv|md] [--max-runtime-ms N] [--threads N] [--chromium-path PATH] [--native-only]\n'
			);
			process.exit(0);
		}
		const result = await runBrowserBenchmark(config);
		await Bun.stdout.write(
			config.format === 'json'
				? JSON.stringify({ schema_version: 1, ...result }) + '\n'
				: config.format === 'csv'
					? await Bun.file(`${config.output}/timings.csv`).text()
					: await Bun.file(`${config.output}/report.md`).text()
		);
		process.exit(result.exitCode);
	} catch (e) {
		await Bun.stderr.write(`${e instanceof Error ? e.message : String(e)}\n`);
		process.exit(e && typeof e === 'object' && 'exitCode' in e ? Number(e.exitCode) : 1);
	}
}
