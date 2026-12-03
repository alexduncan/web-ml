import type { TrainingRequest } from '../../src/training/types';

export interface BrowserWork {
	model_id: string;
	task: string;
	options: Record<string, unknown>;
	n: number;
	p: number;
	train_x: number[];
	train_y: number[] | null;
	test_x: number[];
	class_labels: number[] | null;
	warmups: number;
	repeats: number;
	case_sha256: string;
	input_sha256: string;
}
type Measurement = number | 'not-measured';
export interface BrowserMeasurement {
	phase: 'cold' | 'warmup' | 'warm' | 'memory-probe';
	repeat_index: number;
	esm_load_ms: Measurement;
	client_construct_ms: Measurement;
	cold_start_ms: Measurement;
	pure_compute_fit_ms: 'not-measured';
	ready_before_fit_ms: 'not-measured';
	fit_worker_ms: Measurement;
	orchestrator_duration_ms: Measurement;
	train_end_to_end_ms: Measurement;
	predict_ms: Measurement;
	max_frame_gap_ms: Measurement;
	p95_frame_gap_ms: Measurement;
	long_frame_count: Measurement;
	sampled_memory_max_bytes: Measurement;
	memory_sample_count: number;
	inter_fit_gap_ms: Measurement;
}
interface MemorySample {
	timestamp_ms: number;
	bytes: number;
	overhead_ms: number;
	scope: 'total-page';
}
type Tensor = { data: ArrayLike<number>; shape: readonly number[] };
type Model = {
	predict(x: number[][]): unknown;
	transform?(x: number[][]): Tensor;
	dispose?(): void;
};
declare global {
	interface Window {
		runBrowserEvaluation: (
			work: BrowserWork
		) => Promise<{ rows: BrowserMeasurement[]; memory: MemorySample[] }>;
		abortBrowserEvaluation: () => void;
		benchmarkStage?: string;
	}
}
let current: AbortController | undefined;
window.abortBrowserEvaluation = () => current?.abort();
window.runBrowserEvaluation = async (work) => {
	if (!window.crossOriginIsolated)
		throw new Error('Browser must be cross-origin isolated with COOP/COEP headers.');
	current = new AbortController();
	const trainX = Float64Array.from(work.train_x),
		trainY = work.train_y ? Float64Array.from(work.train_y) : null;
	const queries = Array.from({ length: work.test_x.length / work.p }, (_, i) =>
		work.test_x.slice(i * work.p, (i + 1) * work.p)
	);
	const buffers = Array.from({ length: 1 + work.warmups + work.repeats + 1 }, () => ({
		features: trainX.slice(),
		targets: trainY?.slice()
	}));
	const startCold = performance.now();
	const publicBundleUrl: string = '/dist/index.js';
	window.benchmarkStage = 'loading-module';
	const publicBundle = await (import(publicBundleUrl) as Promise<
		typeof import('../../index.ts')
	>);
	const esmLoad = performance.now() - startCold,
		clientStart = performance.now(),
		client = publicBundle.createTrainingClient(),
		clientConstruct = performance.now() - clientStart;
	const rows: BrowserMeasurement[] = [];
	const memory: MemorySample[] = [];
	let previousEnd: number | undefined;
	const memoryAPI = performance as Performance & {
		measureUserAgentSpecificMemory?: () => Promise<{ bytes: number }>;
	};
	let memoryDisabled = false;
	const sampleMemory = async () => {
		if (memoryDisabled || !memoryAPI.measureUserAgentSpecificMemory) return;
		const at = performance.now();
		let timer: ReturnType<typeof setTimeout> | undefined;
		try {
			const value = await Promise.race([
				memoryAPI.measureUserAgentSpecificMemory(),
				new Promise<null>((resolve) => {
					timer = setTimeout(() => resolve(null), 500);
				})
			]);
			if (value === null) {
				memoryDisabled = true;
				return;
			}
			if (Number.isFinite(value.bytes) && value.bytes >= 0)
				memory.push({
					timestamp_ms: at,
					bytes: Math.floor(value.bytes),
					overhead_ms: performance.now() - at,
					scope: 'total-page'
				});
		} catch {
			memoryDisabled = true;
		} finally {
			if (timer) clearTimeout(timer);
		}
	};
	const runOne = async (index: number, phase: BrowserMeasurement['phase']) => {
		window.benchmarkStage = `${phase}-${index}:preparing`;
		const b = buffers[index]!,
			query = queries.map((r) => [...r]);
		const request = {
			algorithm: work.model_id,
			options: work.options,
			...(work.class_labels ? { classLabels: work.class_labels } : {}),
			data: {
				sampleCount: work.n,
				featureCount: work.p,
				targetCount: b.targets ? 1 : 0,
				batches: (async function* () {
					yield {
						rowCount: work.n,
						features: b.features,
						...(b.targets ? { targets: b.targets } : {})
					};
				})()
			}
		} as unknown as TrainingRequest;
		const gap = previousEnd === undefined ? 'not-measured' : performance.now() - previousEnd;
		const frameGaps: number[] = [];
		let lastFrame = performance.now(),
			lastTimer = lastFrame,
			raf = 0;
		const onFrame = () => {
			const now = performance.now();
			frameGaps.push(now - lastFrame);
			lastFrame = now;
			raf = requestAnimationFrame(onFrame);
		};
		const onTimer = () => {
			const now = performance.now();
			frameGaps.push(now - lastTimer);
			lastTimer = now;
		};
		let timer: ReturnType<typeof setInterval> | undefined;
		if (phase !== 'memory-probe') {
			raf = requestAnimationFrame(onFrame);
			timer = setInterval(onTimer, 16);
		}
		let sampling = true;
		let memoryTask: Promise<void> | undefined;
		if (phase === 'memory-probe') {
			window.benchmarkStage = 'memory-probe:before';
			await sampleMemory();
			memoryTask = (async () => {
				while (sampling && !memoryDisabled) {
					await sampleMemory();
					await new Promise<void>((resolve) => setTimeout(resolve, 50));
				}
			})();
		}
		const trainStart = performance.now(),
			run = client.train(request, { signal: current!.signal });
		window.benchmarkStage = `${phase}-${index}:training`;
		const events = (async () => {
			for await (const _ of run.events) {
			}
		})();
		let result;
		let end: number;
		try {
			result = await run.result;
			end = performance.now();
			await events;
			if (phase !== 'memory-probe')
				await Promise.race([
					new Promise<void>((resolve) => requestAnimationFrame(() => resolve())),
					new Promise<void>((resolve) => setTimeout(resolve, 100))
				]);
		} finally {
			sampling = false;
			if (memoryTask) await memoryTask;
			if (timer) clearInterval(timer);
			if (raf) cancelAnimationFrame(raf);
		}
		const timing = await run.trainingMetrics;
		if (!('model' in result)) throw new Error('Unexpected tuning result');
		window.benchmarkStage = `${phase}-${index}:predicting`;
		const model = result.model as unknown as Model;
		let predict: Measurement = 'not-measured';
		try {
			if (phase !== 'memory-probe') {
				const t = performance.now();
				if (work.task === 'dimensionality-reduction') model.transform!(query);
				else model.predict(query);
				predict = performance.now() - t;
			}
		} finally {
			model.dispose?.();
		}
		if (phase === 'memory-probe') await sampleMemory();
		const sorted = [...frameGaps].sort((a, b) => a - b),
			p95 = sorted.length
				? sorted[Math.min(sorted.length - 1, Math.ceil(sorted.length * 0.95) - 1)]!
				: 'not-measured';
		rows.push({
			phase,
			repeat_index:
				phase === 'cold'
					? 0
					: phase === 'warmup'
						? index - 1
						: phase === 'warm'
							? index - 1 - work.warmups
							: 0,
			esm_load_ms: phase === 'cold' ? esmLoad : 'not-measured',
			client_construct_ms: phase === 'cold' ? clientConstruct : 'not-measured',
			cold_start_ms: phase === 'cold' ? end - startCold : 'not-measured',
			pure_compute_fit_ms: 'not-measured',
			ready_before_fit_ms: 'not-measured',
			fit_worker_ms:
				phase === 'memory-probe'
					? 'not-measured'
					: (timing.fitDurationMs ?? 'not-measured'),
			orchestrator_duration_ms: phase === 'memory-probe' ? 'not-measured' : timing.durationMs,
			train_end_to_end_ms: phase === 'memory-probe' ? 'not-measured' : end - trainStart,
			predict_ms: predict,
			max_frame_gap_ms:
				phase === 'memory-probe' || !sorted.length ? 'not-measured' : sorted.at(-1)!,
			p95_frame_gap_ms: phase === 'memory-probe' ? 'not-measured' : p95,
			long_frame_count:
				phase === 'memory-probe' ? 'not-measured' : frameGaps.filter((v) => v > 50).length,
			sampled_memory_max_bytes:
				phase === 'memory-probe' && memory.length
					? Math.max(...memory.map((s) => s.bytes))
					: 'not-measured',
			memory_sample_count: phase === 'memory-probe' ? memory.length : 0,
			inter_fit_gap_ms: gap
		});
		previousEnd = end;
	};
	try {
		await runOne(0, 'cold');
		for (let i = 0; i < work.warmups; i++) await runOne(1 + i, 'warmup');
		for (let i = 0; i < work.repeats; i++) await runOne(1 + work.warmups + i, 'warm');
		await runOne(buffers.length - 1, 'memory-probe');
		window.benchmarkStage = 'complete';
		return { rows, memory };
	} finally {
		current = undefined;
	}
};
