import { afterEach, describe, expect, test } from 'bun:test';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, relative, resolve } from 'node:path';
import { TrainingError } from './errors';
import { planTuningMemory } from './training-engine';
import {
	MIN_ROWS_PER_WORKER,
	computeCandidateMemory,
	computeTuningMemory,
	defaultTuningMemoryBudget,
	defaultWorkerCount,
	effectiveTuningConcurrency,
	evaluationScratchBytes,
	resolveTuningEnvironment,
	tallyFoldSizes,
	workerSlotCount,
	type TuningMemoryInput
} from './tuning-memory';
import { collectModuleGraph } from '../../test/module-imports';
import {
	GOLDEN_CHECKED_BYTES,
	goldenCases,
	holdoutDenseRequest,
	type GoldenCase,
	type GoldenEnvironment
} from '../../test/tuning-memory-golden';
import { goldenExpected, goldenOverBudget } from '../../test/tuning-memory-golden-expected';

const originals = new Map<string, PropertyDescriptor | undefined>();

function stubNavigator(environment: GoldenEnvironment): void {
	for (const key of ['hardwareConcurrency', 'deviceMemory'] as const) {
		if (!originals.has(key))
			originals.set(key, Object.getOwnPropertyDescriptor(navigator, key));
	}
	Object.defineProperty(navigator, 'hardwareConcurrency', {
		value: environment.hardwareConcurrency,
		configurable: true
	});
	Object.defineProperty(navigator, 'deviceMemory', {
		value: environment.deviceMemory === 'missing' ? undefined : environment.deviceMemory,
		configurable: true
	});
}

afterEach(() => {
	for (const [key, descriptor] of originals) {
		if (descriptor) Object.defineProperty(navigator, key, descriptor);
		else delete (navigator as unknown as Record<string, unknown>)[key];
	}
	originals.clear();
});

function outcome(
	run: () => unknown
): { plan: unknown } | { error: { code: string; message: string } } {
	try {
		return { plan: run() };
	} catch (error) {
		if (!(error instanceof TrainingError)) throw error;
		return { error: { code: error.code, message: error.message } };
	}
}

describe('planTuningMemory golden matrix', () => {
	for (const golden of goldenCases) {
		test(`${golden.id}: plan or error is unchanged`, () => {
			stubNavigator(golden.environment);
			expect(
				outcome(() => planTuningMemory(golden.request, golden.shared, golden.encoded))
			).toEqual(goldenExpected[golden.id]!);
		});
		test(`${golden.id}: over-budget outcome is unchanged`, () => {
			stubNavigator(golden.environment);
			expect(
				outcome(() =>
					planTuningMemory(
						{ ...golden.request, memoryBudgetBytes: 1 },
						golden.shared,
						golden.encoded
					)
				)
			).toEqual({ error: goldenOverBudget[golden.id]! });
		});
	}

	test('holdout rows count training plus validation rows', () => {
		stubNavigator({ hardwareConcurrency: 8, deviceMemory: 8 });
		const rows = holdoutDenseRequest().data.sampleCount;
		expect(rows).toBe(1700);
		const message = goldenOverBudget.holdoutDense!.message;
		expect(message).toContain(String(GOLDEN_CHECKED_BYTES.holdoutDense));
	});
});

function inputFor(
	golden: GoldenCase,
	overrides: Partial<TuningMemoryInput['request']> = {}
): TuningMemoryInput {
	const { request } = golden;
	const assignments = request.innerFoldAssignments;
	return {
		request: { ...request, ...overrides },
		innerFolds: assignments
			? {
					count: request.innerFoldCount,
					sizes: tallyFoldSizes(assignments, request.innerFoldCount)
				}
			: undefined,
		shared: golden.shared,
		encoded: golden.encoded
	};
}

function figureIn(message: string): number {
	return Number(/require (\d+) bytes/.exec(message)![1]);
}

describe('computeTuningMemory', () => {
	for (const golden of goldenCases) {
		const expected = goldenExpected[golden.id]!;
		const overBudget = goldenOverBudget[golden.id]!;
		test(`${golden.id}: reports the golden figure`, () => {
			stubNavigator(golden.environment);
			const environment = resolveTuningEnvironment();
			const compute = (budget: number | undefined) =>
				computeTuningMemory(inputFor(golden, { memoryBudgetBytes: budget }), environment);
			if ('error' in expected && !/require/.test(expected.error.message)) {
				// Invalid limits and the range error are thrown by computeTuningMemory itself.
				const error = (() => {
					try {
						compute(golden.request.memoryBudgetBytes);
					} catch (thrown) {
						return thrown as TrainingError;
					}
					return undefined;
				})();
				expect(error).toBeInstanceOf(TrainingError);
				expect({ code: error!.code, message: error!.message }).toEqual(expected.error);
				return;
			}
			const tight = compute(1);
			expect(tight.checkedBytes).toBe(figureIn(overBudget.message));
			expect(tight.concurrency).toBe(0);
			if ('plan' in expected) {
				const estimate = compute(golden.request.memoryBudgetBytes);
				expect(estimate.withinSafeRange).toBe(true);
				expect(estimate.checkedBytes).toBeLessThanOrEqual(estimate.budgetBytes);
				expect(estimate.checkedBytes).toBe(
					estimate.datasetBytes + estimate.retainedReportBytes + estimate.perTrialBytes
				);
				expect({
					requestedWorkers: estimate.requestedWorkers,
					concurrency: estimate.concurrency,
					workersPerTrial: estimate.workersPerTrial,
					poolSize: estimate.poolSize
				}).toEqual(expected.plan);
			} else {
				expect(compute(golden.request.memoryBudgetBytes).withinSafeRange).toBe(false);
			}
		});
	}

	test('the four named fixtures match the captured over-budget figures', () => {
		for (const [id, bytes] of Object.entries(GOLDEN_CHECKED_BYTES)) {
			const golden = goldenCases.find((candidate) => candidate.id === id)!;
			stubNavigator(golden.environment);
			expect(
				computeTuningMemory(
					inputFor(golden, { memoryBudgetBytes: 1 }),
					resolveTuningEnvironment()
				).checkedBytes
			).toBe(bytes);
		}
	});

	test('a holdout search budgets training plus validation rows', () => {
		const golden = goldenCases.find((candidate) => candidate.id === 'holdoutDense')!;
		stubNavigator(golden.environment);
		const trainingOnly = holdoutDenseRequest();
		const narrowed = computeTuningMemory(
			{
				request: {
					...trainingOnly,
					data: { ...trainingOnly.data, sampleCount: trainingOnly.trainingSampleCount }
				},
				shared: true
			},
			resolveTuningEnvironment()
		);
		expect(narrowed.checkedBytes).not.toBe(GOLDEN_CHECKED_BYTES.holdoutDense);
		expect(narrowed.checkedBytes).toBeLessThan(GOLDEN_CHECKED_BYTES.holdoutDense);
	});

	test('the inner-fold tally is read lazily, as the planner always did', () => {
		stubNavigator({ hardwareConcurrency: 8, deviceMemory: 8 });
		const golden = goldenCases.find((candidate) => candidate.id === 'foldDense')!;
		const invalidWorkers = { ...golden.request, maxWorkers: 0, innerFoldCount: -1 };
		expect(() => planTuningMemory(invalidWorkers, true)).toThrow(
			'maxWorkers must be a positive integer.'
		);
		expect(() => planTuningMemory({ ...golden.request, innerFoldCount: -1 }, true)).toThrow(
			RangeError
		);
		// Reports make the tally unnecessary, so a negative count is never reached.
		expect(
			planTuningMemory({ ...golden.request, innerFoldCount: -1, trialMetrics: {} }, true)
		).toBeDefined();
	});
});

describe('shared helpers', () => {
	test('effectiveTuningConcurrency forces one evaluation only for pca-pipeline', () => {
		expect(effectiveTuningConcurrency('pca-pipeline', 4)).toBe(1);
		for (const algorithm of ['linear-regression', 'k-means', 'mlp-classifier', 'pca'])
			expect(effectiveTuningConcurrency(algorithm, 4)).toBe(4);
	});

	test('resolveTuningEnvironment probes only omitted fields and normalises them', () => {
		stubNavigator({ hardwareConcurrency: 0, deviceMemory: 'missing' });
		expect(resolveTuningEnvironment()).toEqual({
			hardwareConcurrency: 2,
			deviceMemoryGiB: null
		});
		stubNavigator({ hardwareConcurrency: 6, deviceMemory: 4 });
		expect(resolveTuningEnvironment()).toEqual({ hardwareConcurrency: 6, deviceMemoryGiB: 4 });
		expect(resolveTuningEnvironment({ hardwareConcurrency: 3 })).toEqual({
			hardwareConcurrency: 3,
			deviceMemoryGiB: 4
		});
		expect(resolveTuningEnvironment({ deviceMemoryGiB: 2 })).toEqual({
			hardwareConcurrency: 6,
			deviceMemoryGiB: 2
		});
		expect(resolveTuningEnvironment({ hardwareConcurrency: 5, deviceMemoryGiB: 1 })).toEqual({
			hardwareConcurrency: 5,
			deviceMemoryGiB: 1
		});
		for (const memory of [0, -1, Number.POSITIVE_INFINITY, Number.NaN]) {
			stubNavigator({ hardwareConcurrency: 4, deviceMemory: memory });
			expect(resolveTuningEnvironment().deviceMemoryGiB).toBeNull();
		}
		Object.defineProperty(navigator, 'hardwareConcurrency', {
			value: undefined,
			configurable: true
		});
		expect(resolveTuningEnvironment().hardwareConcurrency).toBe(2);
	});

	test('defaults follow the documented rules', () => {
		expect(defaultWorkerCount({ hardwareConcurrency: 1, deviceMemoryGiB: null })).toBe(1);
		expect(defaultWorkerCount({ hardwareConcurrency: 8, deviceMemoryGiB: null })).toBe(7);
		expect(defaultTuningMemoryBudget({ hardwareConcurrency: 2, deviceMemoryGiB: null })).toBe(
			134217728
		);
		expect(defaultTuningMemoryBudget({ hardwareConcurrency: 2, deviceMemoryGiB: 8 })).toBe(
			268435456
		);
		expect(defaultTuningMemoryBudget({ hardwareConcurrency: 2, deviceMemoryGiB: 1 })).toBe(
			107374182
		);
	});

	test('workerSlotCount equals a hand-computed table', () => {
		expect(MIN_ROWS_PER_WORKER).toBe(1024);
		// min(maxSlots, max(1, cores - 1), max(1, ceil(n / 1024))), columns are cores 1, 3, 16.
		const table: readonly (readonly [number, number, readonly [number, number, number]])[] = [
			[1, 1, [1, 1, 1]],
			[1, 4, [1, 1, 1]],
			[1024, 1, [1, 1, 1]],
			[1024, 4, [1, 1, 1]],
			[1025, 1, [1, 1, 1]],
			[1025, 4, [1, 2, 2]],
			[5000, 1, [1, 1, 1]],
			[5000, 4, [1, 2, 4]]
		];
		for (const [samples, maxSlots, expected] of table)
			[1, 3, 16].forEach((cores, index) =>
				expect(
					workerSlotCount(samples, maxSlots, {
						hardwareConcurrency: cores,
						deviceMemoryGiB: null
					})
				).toBe(expected[index]!)
			);
	});

	test('evaluationScratchBytes returns hand-computed values', () => {
		const regression = {
			classification: false,
			width: 1,
			targetCount: 1,
			scoring: 'r2',
			trialMetrics: false,
			thresholdTuning: false,
			nEval: 5000,
			reportBytes: 0
		};
		expect(evaluationScratchBytes(regression)).toBe(4096 * 1 * 8);
		const accuracy = {
			...regression,
			classification: true,
			width: 3,
			scoring: 'accuracy',
			nEval: 15
		};
		expect(evaluationScratchBytes(accuracy)).toBe(15 * 1 * 8);
		expect(evaluationScratchBytes({ ...accuracy, scoring: 'log-loss' })).toBe(15 * 3 * 8);
		expect(evaluationScratchBytes({ ...accuracy, scoring: 'roc-auc' })).toBe(
			15 * 3 * 8 + 15 * (2 * 3 + 4) * 8
		);
		expect(
			evaluationScratchBytes({
				...accuracy,
				scoring: 'accuracy',
				trialMetrics: true,
				reportBytes: 100
			})
		).toBe(15 * 3 * 8 + 15 * (3 * 3 + 6) * 8 + 100);
	});

	test('tallyFoldSizes counts rows per fold', () => {
		expect(tallyFoldSizes(new Uint32Array([0, 1, 1, 2, 1]), 3)).toEqual([1, 3, 1]);
		expect(tallyFoldSizes(new Uint32Array([0, 0]), 3)).toEqual([2, 0, 0]);
		expect(tallyFoldSizes(new Uint32Array([0, 1, 1]), undefined)).toEqual([]);
		// An assignment at or beyond the count is ignored, as in the typed-array tally.
		expect(tallyFoldSizes(new Uint32Array([0, 5]), 2)).toEqual([1, 0]);
	});
});

function mulberry32(seed: number): () => number {
	let state = seed >>> 0;
	return () => {
		state = (state + 0x6d2b79f5) >>> 0;
		let t = state;
		t = Math.imul(t ^ (t >>> 15), t | 1);
		t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

describe('checkedBytes is monotone', () => {
	const random = mulberry32(20260312);
	const usable = goldenCases.filter(
		(golden) => 'plan' in goldenExpected[golden.id]! && golden.id !== 'preIngest-placeholder'
	);
	const budget = 2 ** 40;

	function checked(
		golden: GoldenCase,
		rows: number,
		width: number | undefined,
		largestFold: number | undefined
	): number {
		const { request } = golden;
		const added = rows - request.data.sampleCount;
		const encoded =
			golden.encoded && width !== undefined
				? {
						encodedWidth: width,
						rawBytes: golden.encoded.rawBytes + added * request.data.featureCount * 8
					}
				: golden.encoded;
		const sizes = request.innerFoldAssignments ? [largestFold ?? 1, 1, 1] : undefined;
		return computeTuningMemory(
			{
				request: {
					...request,
					memoryBudgetBytes: budget,
					data: { ...request.data, sampleCount: rows },
					trainingSampleCount: request.trainingSampleCount + added
				},
				innerFolds: request.innerFoldAssignments
					? { count: request.innerFoldCount, sizes }
					: undefined,
				shared: golden.shared,
				encoded
			},
			{ hardwareConcurrency: 8, deviceMemoryGiB: 8 }
		).checkedBytes;
	}

	for (const golden of usable) {
		test(`${golden.id}: non-decreasing in rows, encoded width and largest fold`, () => {
			const base = golden.request.data.sampleCount;
			for (let round = 0; round < 5; round += 1) {
				const rows = [0, 1, 2]
					.map(() => base + Math.floor(random() * 3000))
					.sort((a, b) => a - b);
				const values = rows.map((count) => checked(golden, count, undefined, undefined));
				expect(values[0]!).toBeLessThanOrEqual(values[1]!);
				expect(values[1]!).toBeLessThanOrEqual(values[2]!);
				if (golden.encoded) {
					const widths = [0, 1, 2]
						.map(() => 1 + Math.floor(random() * 40))
						.sort((a, b) => a - b);
					const byWidth = widths.map((width) => checked(golden, base, width, undefined));
					expect(byWidth[0]!).toBeLessThanOrEqual(byWidth[1]!);
					expect(byWidth[1]!).toBeLessThanOrEqual(byWidth[2]!);
				}
				if (
					golden.request.innerFoldAssignments &&
					!golden.request.trialMetrics &&
					!golden.request.thresholdTuning
				) {
					const folds = [0, 1, 2]
						.map(() => 1 + Math.floor(random() * 5000))
						.sort((a, b) => a - b);
					const byFold = folds.map((size) => checked(golden, base, undefined, size));
					expect(byFold[0]!).toBeLessThanOrEqual(byFold[1]!);
					expect(byFold[1]!).toBeLessThanOrEqual(byFold[2]!);
				}
			}
		});
	}
});

describe('module graph', () => {
	const forbidden = [
		'src/training/training-engine.ts',
		'src/training/Tuner.ts',
		'src/training/WeightCache.ts',
		...[
			'training-orchestrator',
			'training-orchestrator-dedicated',
			'training-worker-probe',
			'training-worker-linear',
			'training-worker-logistic',
			'training-worker-mlp',
			'training-worker-clustering',
			'training-worker-pca',
			'training-worker-tree',
			'training-worker-neighbors',
			'training-worker-naive-bayes',
			'training-worker-svm'
		].map((name) => `src/training/${name}.ts`)
	].map((path) => resolve(path));

	for (const entry of ['src/training/tuning-memory.ts', 'src/training/tuning-schedule.ts'])
		test(`${entry} stays page-safe`, () => {
			const graph = collectModuleGraph(entry);
			expect(graph).toContain(resolve(entry));
			for (const file of forbidden) expect(graph).not.toContain(file);
		});

	test('the walker follows an import of the engine added to a fixture module', () => {
		const directory = mkdtempSync(join(tmpdir(), 'module-graph-'));
		try {
			mkdirSync(directory, { recursive: true });
			const engine = relative(directory, resolve('src/training/training-engine')).replaceAll(
				'\\',
				'/'
			);
			const fixture = join(directory, 'fixture.ts');
			writeFileSync(
				fixture,
				`import { planTuningMemory } from '${engine}';\nexport { planTuningMemory };\n`
			);
			expect(collectModuleGraph(fixture)).toContain(
				resolve('src/training/training-engine.ts')
			);
			writeFileSync(
				fixture,
				`import type { TuningMemoryPlan } from '${engine}';\nexport type { TuningMemoryPlan };\n`
			);
			expect(collectModuleGraph(fixture)).not.toContain(
				resolve('src/training/training-engine.ts')
			);
		} finally {
			rmSync(directory, { recursive: true, force: true });
		}
	});
});

describe('terms from implemented sibling plans', () => {
	const request = (overrides: Record<string, unknown>) =>
		({
			targetAlgorithm: 'linear-regression',
			trainingSampleCount: 3000,
			validationSampleCount: 0,
			data: { sampleCount: 3000, featureCount: 6, targetCount: 1 },
			searchSpace: {},
			scoring: 'accuracy',
			strategy: { kind: 'random-search', nTrials: 1 },
			...overrides
		}) as Parameters<typeof computeCandidateMemory>[0];

	test('MLP best-weight restoration adds 8 · P bytes only when it is enabled', () => {
		// Hidden [100], one output: P = 6·100 + 100 + 100·1 + 1 = 801 for six features, so 6408 bytes.
		const plain = computeCandidateMemory(request({ targetAlgorithm: 'mlp-regressor' }), 1);
		const restored = (baseOptions: Record<string, unknown>, searchSpace = {}) =>
			computeCandidateMemory(
				request({ targetAlgorithm: 'mlp-regressor', baseOptions, searchSpace }),
				1
			);
		expect(restored({ restoreBestWeights: true }) - plain).toBe(6408);
		expect(restored({ earlyStopping: true }) - plain).toBe(6408);
		expect(restored({ earlyStopping: true, restoreBestWeights: false }) - plain).toBe(0);
		expect(restored({ earlyStopping: false }) - plain).toBe(0);
		expect(
			restored({}, { restoreBestWeights: { kind: 'categorical', values: [false, true] } }) -
				plain
		).toBe(6408);
	});

	test('native categorical splits add a 256 · K level table per feature', () => {
		const tree = (baseOptions: Record<string, unknown>) =>
			computeCandidateMemory(
				request({
					targetAlgorithm: 'decision-tree-classifier',
					trainingSampleCount: 5000,
					classLabels: [0, 1, 2],
					baseOptions
				}),
				2
			);
		const plain = tree({});
		// 5000 · (6·16·2 + 128) = 1,600,000 exceeds the 1 MiB floor; two features, K = 3.
		expect(plain).toBe(1_600_000);
		expect(tree({ categoricalFeatures: [0, 2] }) - plain).toBe(2 * 256 * 3 * 8);
		expect(tree({ categoricalFeatures: { sourceColumns: ['a'] } }) - plain).toBe(256 * 3 * 8);
	});

	test('multinomial logistic regression adds optimiser state and the coordinate-descent logits', () => {
		const logistic = (baseOptions: Record<string, unknown>, searchSpace = {}) =>
			computeCandidateMemory(
				request({
					targetAlgorithm: 'logistic-regression',
					trainingSampleCount: 1000,
					data: { sampleCount: 1000, featureCount: 6, targetCount: 1 },
					classLabels: [0, 1, 2],
					baseOptions,
					searchSpace
				}),
				1
			);
		// 1 MiB floor plus 1000 · 128 loss records for the default iteration bound.
		expect(logistic({})).toBe(1_048_576 + 128_000);
		expect(logistic({ multiClass: 'ovr', solver: 'coordinate_descent' })).toBe(1_176_576);
		// K · (C + 1) = 21 parameters, 22 vectors of 8 bytes.
		expect(logistic({ multiClass: 'multinomial' })).toBe(1_176_576 + 21 * 8 * 22);
		// The n · K logit buffer: 1000 · 3 · 8 = 24,000 more.
		expect(logistic({ multiClass: 'multinomial', solver: 'coordinate_descent' })).toBe(
			1_176_576 + 21 * 8 * 22 + 24_000
		);
		expect(
			logistic(
				{},
				{
					multiClass: { kind: 'categorical', values: ['multinomial'] },
					solver: { kind: 'categorical', values: ['adam', 'coordinate_descent'] }
				}
			)
		).toBe(1_176_576 + 21 * 8 * 22 + 24_000);
	});
});
