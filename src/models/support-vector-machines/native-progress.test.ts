import { beforeAll, describe, expect, test } from 'bun:test';
import {
	assertSvmBridgeAbi,
	destroyNativeSvm,
	initializeSvmWasm,
	svmTestOwnership,
	trainNativeSvm,
	withFreshSvmTestModule,
	withSvmTestRegistrationFailure,
	withSvmTestSettings
} from './libsvm-wasm';
import type { WorkerProgressUpdate } from '../../training/worker-protocol';

const rows = 180;
const features = Float64Array.from({ length: rows * 2 }, (_, i) =>
	Math.sin((Math.floor(i / 2) * (i % 2 ? 31 : 17) + 3) * 1.231)
);
const targets = Float64Array.from({ length: rows }, (_, i) => i % 3);
const options = { kernel: 'rbf' as const, C: 10, probability: false, tol: 1e-5 };

function fit(progress: Parameters<typeof trainNativeSvm>[9], probability = false) {
	return trainNativeSvm(
		'svc',
		features,
		targets,
		rows,
		2,
		{ ...options, probability },
		0.5,
		[0, 1, 2],
		[],
		progress
	);
}
function releaseFit(progress: Parameters<typeof trainNativeSvm>[9], probability = false) {
	const result = fit(progress, probability);
	destroyNativeSvm(result.handle);
	return result.state;
}

describe('LIBSVM native progress and abort', () => {
	beforeAll(async () => initializeSvmWasm());
	test('rejects missing and stale bridge ABIs before fitting', () => {
		expect(() => assertSvmBridgeAbi({})).toThrow('bridge ABI');
		expect(() =>
			assertSvmBridgeAbi({
				_webml_svm_bridge_abi_version: () => 1,
				_webml_svm_was_cancelled: () => 0,
				addFunction() {},
				removeFunction() {}
			})
		).toThrow('bridge ABI');
	});
	test('honours poll bits and forces only successfully finished pair snapshots', () => {
		const updates: WorkerProgressUpdate[] = [];
		releaseFit({
			total: 3,
			liveMetrics: true,
			testPoll: () => 0,
			report: (u) => updates.push(u)
		});
		expect(updates).toHaveLength(0);
		releaseFit({
			total: 3,
			liveMetrics: true,
			testPoll: () => 2,
			report: (u) => updates.push(u)
		});
		expect(updates.filter((u) => u.force).map((u) => u.completed)).toEqual([1, 2, 3]);
		for (const update of updates) expect(update.total).toBe(3);
		for (const flags of [1, 3]) {
			let emits = 0;
			expect(() =>
				fit({ total: 3, liveMetrics: true, testPoll: () => flags, report: () => emits++ })
			).toThrow('__WEB_ML_CANCELLED__');
			expect(emits).toBe(0);
			releaseFit({ total: 3, liveMetrics: false });
		}
	});
	test('cleans up aborts during iterations, after a pair, and in calibration', () => {
		releaseFit({ total: 3, liveMetrics: true }, true); // Warm native allocation and error paths.
		for (const scenario of ['entry', 'iterations', 'pair', 'calibration'] as const) {
			let ordinaryPolls = 0,
				completed = 0,
				calibrationFinal = 0,
				emitsAfterAbort = 0;
			let aborted = false;
			const before = svmTestOwnership();
			expect(() =>
				fit(
					{
						total: 3,
						liveMetrics: true,
						testPoll: (calibrating, finalCall) => {
							if (!calibrating && !finalCall) ordinaryPolls++;
							if (
								scenario === 'entry' ||
								(scenario === 'iterations' && ordinaryPolls === 2) ||
								(scenario === 'pair' && completed === 1) ||
								(scenario === 'calibration' && calibrating && calibrationFinal > 0)
							) {
								aborted = true;
								return scenario === 'iterations' ? 3 : 1;
							}
							return 2;
						},
						report: (u) => {
							if (aborted) emitsAfterAbort++;
							completed = u.completed;
							if (u.force && u.metrics?.calibrating === 1) calibrationFinal++;
						}
					},
					scenario === 'calibration'
				)
			).toThrow('__WEB_ML_CANCELLED__');
			if (scenario === 'iterations') expect(ordinaryPolls).toBe(2);
			if (scenario === 'pair') expect(completed).toBe(1);
			if (scenario === 'calibration') expect(calibrationFinal).toBeGreaterThan(0);
			expect(emitsAfterAbort).toBe(0);
			expect(svmTestOwnership()).toEqual(before);
			releaseFit({ total: 3, liveMetrics: false });
		}
	});
	test('omits unavailable gaps and distinguishes an iteration cap', () => {
		const updates: WorkerProgressUpdate[] = [];
		const capped = withSvmTestSettings(1, true, () =>
			releaseFit({
				total: 3,
				liveMetrics: true,
				testPoll: () => 2,
				report: (u) => updates.push(u)
			})
		);
		expect(capped.termination).toBe(2);
		expect(updates.length).toBeGreaterThan(0);
		for (const update of updates) expect(update.metrics?.maxKktViolation).toBeUndefined();
	});
	test('keeps probability state bitwise equal from equally initialized native modules', async () => {
		const off = await withFreshSvmTestModule(() =>
			releaseFit({ total: 3, liveMetrics: false }, true)
		);
		const updates: WorkerProgressUpdate[] = [];
		const on = await withFreshSvmTestModule(() =>
			releaseFit(
				{ total: 3, liveMetrics: true, testPoll: () => 2, report: (u) => updates.push(u) },
				true
			)
		);
		expect(on).toEqual(off);
		expect(updates.some((u) => u.metrics?.calibrating === 1)).toBe(true);
		expect(
			updates.filter((u) => u.force && u.metrics?.calibrating === 0).map((u) => u.completed)
		).toEqual([1, 2, 3]);
	});
	test('rethrows callback exceptions after cleanup and allows the next fit', () => {
		const failure = new Error('report failed');
		const before = svmTestOwnership();
		expect(() =>
			fit({
				total: 3,
				liveMetrics: true,
				testPoll: () => 2,
				report: () => {
					throw failure;
				}
			})
		).toThrow(failure);
		expect(svmTestOwnership()).toEqual(before);
		releaseFit({ total: 3, liveMetrics: false });
	});
	test('releases the first callback and heap allocations when second registration fails', () => {
		const before = svmTestOwnership();
		const removals = withSvmTestRegistrationFailure(() => {
			expect(() => fit({ total: 3, liveMetrics: true })).toThrow(
				'callback registration failed'
			);
		});
		expect(removals).toBe(1);
		expect(svmTestOwnership()).toEqual(before);
		releaseFit({ total: 3, liveMetrics: false });
	});
	test('keeps ordinary native errors distinct from cancellation', () => {
		const before = svmTestOwnership();
		expect(() =>
			trainNativeSvm(
				'svc',
				features,
				targets,
				rows,
				2,
				{ ...options, C: -1 },
				0.5,
				[0, 1, 2],
				[],
				{ total: 3, liveMetrics: false }
			)
		).toThrow('C <= 0');
		expect(svmTestOwnership().liveModels).toBe(before.liveModels);
		releaseFit({ total: 3, liveMetrics: false });
	});
	test('reports final SVR support counts and finite converged gap', () => {
		const updates: WorkerProgressUpdate[] = [];
		const y = Float64Array.from({ length: rows }, (_, i) => Math.sin(i / 20));
		const result = trainNativeSvm(
			'svr',
			features,
			y,
			rows,
			2,
			{ kernel: 'rbf', C: 10, tol: 1e-4 },
			0.5,
			undefined,
			[],
			{ total: 1, liveMetrics: true, testPoll: () => 2, report: (u) => updates.push(u) }
		);
		try {
			const final = updates.at(-1)!;
			expect(final.completed).toBe(1);
			expect(final.metrics?.supportVectors).toBe(result.state.supportVectors.length / 2);
			expect(final.metrics?.boundedSupportVectors).toBe(
				Array.from(result.state.dualCoefficients).filter((value) => Math.abs(value) >= 10)
					.length
			);
			expect(final.metrics?.maxKktViolation).toBeLessThan(1e-4);
		} finally {
			destroyNativeSvm(result.handle);
		}
	});
	test('reports binary SVC final support and bounded counts from the fitted state', () => {
		const updates: WorkerProgressUpdate[] = [];
		const binary = Float64Array.from(targets, (value) => (value === 2 ? 1 : value));
		const result = trainNativeSvm('svc', features, binary, rows, 2, options, 0.5, [0, 1], [], {
			total: 1,
			liveMetrics: true,
			testPoll: () => 2,
			report: (u) => updates.push(u)
		});
		try {
			const final = updates.at(-1)!;
			expect(final.completed).toBe(1);
			expect(final.metrics?.supportVectors).toBe(result.state.supportVectors.length / 2);
			expect(final.metrics?.boundedSupportVectors).toBe(
				Array.from(result.state.dualCoefficients).filter((value) => Math.abs(value) >= 10)
					.length
			);
			expect(final.metrics?.maxKktViolation).toBeLessThan(options.tol);
		} finally {
			destroyNativeSvm(result.handle);
		}
	});
	test('multiclass final counts belong to the last pair, not the aggregate model', () => {
		const updates: WorkerProgressUpdate[] = [];
		const multi = fit({
			total: 3,
			liveMetrics: true,
			testPoll: () => 2,
			report: (u) => updates.push(u)
		});
		const pairRows = Array.from({ length: rows }, (_, i) => i).filter((i) => targets[i] !== 0);
		const pairFeatures = Float64Array.from(
			pairRows.flatMap((i) => [features[2 * i]!, features[2 * i + 1]!])
		);
		const pairTargets = Float64Array.from(pairRows, (i) => targets[i]! - 1);
		const pair = trainNativeSvm(
			'svc',
			pairFeatures,
			pairTargets,
			pairRows.length,
			2,
			options,
			0.5,
			[1, 2],
			[]
		);
		try {
			const final = updates.at(-1)!;
			expect(final.completed).toBe(3);
			expect(final.metrics?.supportVectors).toBe(pair.state.supportVectors.length / 2);
			expect(final.metrics?.boundedSupportVectors).toBe(
				Array.from(pair.state.dualCoefficients).filter((value) => Math.abs(value) >= 10)
					.length
			);
		} finally {
			destroyNativeSvm(multi.handle);
			destroyNativeSvm(pair.handle);
		}
	});
	test('keeps SVR state equal with live diagnostics on and off', async () => {
		const y = Float64Array.from({ length: rows }, (_, i) => Math.cos(i / 20));
		const solve = (liveMetrics: boolean) => {
			const result = trainNativeSvm(
				'svr',
				features,
				y,
				rows,
				2,
				{ kernel: 'rbf' },
				0.5,
				undefined,
				[],
				{ total: 1, liveMetrics, testPoll: () => 2 }
			);
			destroyNativeSvm(result.handle);
			return result.state;
		};
		expect(await withFreshSvmTestModule(() => solve(true))).toEqual(
			await withFreshSvmTestModule(() => solve(false))
		);
	});
});
