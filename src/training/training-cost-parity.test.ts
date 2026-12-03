import 'fake-indexeddb/auto';
import { describe, expect, test } from 'bun:test';
import { rawSource } from '../../test/tabular-fixtures';
import { ArrayDatasetProvider } from './DatasetProvider';
import { crossValidate } from './cross-validate';
import { nestedCrossValidate } from './cross-validation';
import { TrainingError } from './errors';
import { holdoutValidate } from './holdout-validate';
import { createTrainingClient } from './training-client';
import { estimateTrainingCost } from './training-cost';
import type { TrainingCostEstimate, TrainingCostEstimateOptions } from './training-cost';
import { setFitObserverTestSeam, type FitObservation } from './training-engine';
import { canShareMemory } from './tuning-memory';
import { createTuner } from './TuningClient';
import type { TrainingData } from './types';

/**
 * Parity of `estimateTrainingCost` with real runs. The in-process harness (`test/setup.ts`) runs
 * the orchestrator in the test process, so the estimator's environment probe reads the same
 * `navigator` and `crossOriginIsolated` values as the engine. Fixtures are small and seeded.
 */

function lcg(seed: number): () => number {
	let state = seed >>> 0;
	return () => {
		state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
		return state / 2 ** 32;
	};
}

/** Re-readable regression data: `y = 2·x0 + x1 − x2` plus a little noise. */
function regressionData(rows: number, seed = 7): TrainingData {
	const random = lcg(seed);
	const features = new Float64Array(rows * 3).map(() => random());
	const targets = Float64Array.from(
		{ length: rows },
		(_, row) =>
			2 * features[row * 3]! +
			features[row * 3 + 1]! -
			features[row * 3 + 2]! +
			0.01 * random()
	);
	return reusable(rows, 3, 1, features, targets);
}

/** Re-readable balanced binary data: row parity is the label. */
function classificationData(rows: number, seed = 11): TrainingData {
	const random = lcg(seed);
	const features = new Float64Array(rows * 3);
	const targets = new Float64Array(rows);
	for (let row = 0; row < rows; row += 1) {
		targets[row] = row % 2;
		for (let column = 0; column < 3; column += 1)
			features[row * 3 + column] = (row % 2) * 2 + random();
	}
	return reusable(rows, 3, 1, features, targets);
}

function reusable(
	sampleCount: number,
	featureCount: number,
	targetCount: number,
	features: Float64Array,
	targets: Float64Array
): TrainingData {
	return {
		sampleCount,
		featureCount,
		targetCount,
		get batches() {
			return (async function* () {
				yield {
					rowCount: sampleCount,
					features: Float64Array.from(features),
					targets: Float64Array.from(targets)
				};
			})();
		}
	};
}

/** Array-backed regression provider with the same generating rule as `regressionData`. */
function regressionProvider(rows: number): ArrayDatasetProvider {
	const random = lcg(2);
	const features = new Float64Array(rows * 3).map(() => random());
	const targets = Float64Array.from(
		{ length: rows },
		(_, row) => 2 * features[row * 3]! + features[row * 3 + 1]! - features[row * 3 + 2]!
	);
	return new ArrayDatasetProvider(rows, 3, 1, features, targets);
}

/** Array-backed balanced binary provider: row parity is the label. */
function classifierProvider(rows: number): ArrayDatasetProvider {
	const random = lcg(3);
	const features = new Float64Array(rows * 3).map(
		(_, index) => (Math.floor(index / 3) % 2) * 2 + random()
	);
	const targets = Float64Array.from({ length: rows }, (_, row) => row % 2);
	return new ArrayDatasetProvider(rows, 3, 1, features, targets);
}

/** A real search needs a non-empty space; ridge strength does not change any schedule. */
const linearSpace = {
	searchSpace: { alpha: { kind: 'categorical', values: [0.01, 0.1] } },
	baseOptions: { penalty: 'l2', solver: 'ols' }
};

/** Hyperband adds iterations as its resource, so the solver must be iterative. */
const iterativeOptions = { penalty: 'l2', solver: 'sgd' };

const sequentialFolds = (rows: number, folds: number) =>
	Uint32Array.from({ length: rows }, (_, row) => row % folds);

function estimate(
	kind: string,
	request: unknown,
	options?: TrainingCostEstimateOptions
): TrainingCostEstimate {
	return estimateTrainingCost({ kind, request } as never, options);
}

interface Observed {
	readonly fits: FitObservation[];
	readonly outcome: PromiseSettledResult<unknown>;
}

/** Run with the fit observer installed; `failOn(call, fit)` throws a non-fatal fit failure. */
async function observe(
	run: () => PromiseLike<unknown>,
	failOn: (call: number, fit: FitObservation) => boolean = () => false
): Promise<Observed> {
	const fits: FitObservation[] = [];
	setFitObserverTestSeam((fit) => {
		fits.push(fit);
		if (failOn(fits.length, fit))
			throw new TrainingError('numerical-failure', 'simulated fit failure');
	});
	try {
		const [outcome] = await Promise.allSettled([run()]);
		return { fits, outcome: outcome! };
	} finally {
		setFitObserverTestSeam(null);
	}
}

const countOf = (observed: Observed, kind?: FitObservation['kind']) =>
	observed.fits.filter((fit) => kind === undefined || fit.kind === kind).length;

describe('observed fits equal fitCount without failures', () => {
	const logisticSearch = (extra: object = {}) => ({
		algorithm: 'logistic-regression',
		trainingData: classificationData(30),
		innerFoldAssignments: sequentialFolds(30, 3),
		innerFoldCount: 3,
		classLabels: [0, 1],
		searchSpace: { maxIter: { kind: 'categorical', values: [20, 40] } },
		scoring: 'accuracy',
		strategy: { kind: 'random-search', nTrials: 3, randomState: 1 },
		maxWorkers: 1,
		...extra
	});
	const holdoutSearch = (extra: object = {}) => ({
		algorithm: 'linear-regression',
		trainingData: regressionData(30),
		validationData: regressionData(12, 9),
		...linearSpace,
		scoring: 'r2',
		strategy: { kind: 'random-search', nTrials: 3, randomState: 1 },
		maxWorkers: 1,
		...extra
	});

	async function expectParity(
		kind: string,
		request: unknown,
		run: () => PromiseLike<unknown>,
		fitCount: number,
		options?: TrainingCostEstimateOptions
	): Promise<Observed> {
		expect(estimate(kind, request, options).fitCount).toBe(fitCount);
		const observed = await observe(run);
		expect(observed.outcome.status).toBe('fulfilled');
		expect(observed.fits).toHaveLength(fitCount);
		return observed;
	}

	test('random search with three inner folds', async () => {
		const request = logisticSearch();
		// 3 trials × 3 folds + 1 refit.
		const observed = await expectParity(
			'tune',
			request,
			() => createTuner().search(request as never).result,
			10
		);
		expect(countOf(observed, 'candidate')).toBe(9);
		expect(countOf(observed, 'refit')).toBe(1);
	}, 60_000);

	test('random-search holdout', async () => {
		const request = holdoutSearch();
		const observed = await expectParity(
			'tune',
			request,
			() => createTuner().search(request as never).result,
			3
		);
		expect(countOf(observed, 'refit')).toBe(0);
	}, 60_000);

	test('pca-pipeline random search', async () => {
		const request = {
			algorithm: 'pca-pipeline',
			pipelineEstimator: { algorithm: 'linear-regression' },
			trainingData: regressionData(24),
			innerFoldAssignments: sequentialFolds(24, 2),
			innerFoldCount: 2,
			searchSpace: { 'pca.nComponents': { kind: 'integer', min: 1, max: 2 } },
			scoring: 'r2',
			strategy: { kind: 'random-search', nTrials: 2, randomState: 1 },
			maxWorkers: 1
		};
		// 2 trials × 2 folds + 1 refit.
		await expectParity('tune', request, () => createTuner().search(request as never).result, 5);
	}, 60_000);

	test('crossValidate with and without refit', async () => {
		const request = (refit: boolean) => ({
			algorithm: 'linear-regression',
			data: regressionProvider(24),
			folds: 3,
			scoring: 'r2',
			randomState: 5,
			refit
		});
		await expectParity(
			'cross-validate',
			request(false),
			() => crossValidate(request(false) as never).result,
			3
		);
		await expectParity(
			'cross-validate',
			request(true),
			() => crossValidate(request(true) as never).result,
			4
		);
	}, 60_000);

	test('holdoutValidate with returnFit', async () => {
		const request = {
			algorithm: 'logistic-regression',
			data: classifierProvider(24),
			classLabels: [0, 1],
			testRatio: 0.25,
			randomState: 5,
			returnFit: true
		};
		await expectParity('holdout', request, () => holdoutValidate(request as never).result, 1);
	}, 60_000);

	test('plain train, top-level pca-pipeline and a tuning request', async () => {
		const plain = { algorithm: 'linear-regression' as const, data: regressionData(12) };
		await expectParity('train', plain, () => createTrainingClient().train(plain).result, 1);
		const pipeline = {
			algorithm: 'pca-pipeline',
			pcaOptions: { nComponents: 1 },
			estimator: { algorithm: 'linear-regression' },
			data: regressionData(12)
		};
		await expectParity(
			'train',
			pipeline,
			() => createTrainingClient().train(pipeline as never).result,
			1
		);
		const tuning = {
			algorithm: 'hyperparameter-tuning',
			targetAlgorithm: 'linear-regression',
			data: regressionData(12),
			trainingSampleCount: 12,
			validationSampleCount: 0,
			innerFoldAssignments: sequentialFolds(12, 2),
			innerFoldCount: 2,
			searchSpace: { alpha: { kind: 'categorical', values: [0.01, 0.1] } },
			baseOptions: { penalty: 'l2', solver: 'ols' },
			scoring: 'r2',
			strategy: { kind: 'random-search', nTrials: 2, randomState: 3 },
			maxWorkers: 1
		};
		// 2 trials × 2 folds + 1 refit.
		await expectParity(
			'train',
			tuning,
			() => createTrainingClient().train(tuning as never).result,
			5
		);
	}, 60_000);

	test('nested regression with and without refit', async () => {
		const request = (refit: boolean) => ({
			algorithm: 'linear-regression',
			data: regressionProvider(24),
			outerFolds: 2,
			innerFolds: 2,
			...linearSpace,
			scoring: 'r2',
			strategy: { kind: 'random-search', nTrials: 2, randomState: 1 },
			maxWorkers: 1,
			randomState: 4,
			refit
		});
		// 2 outer × (2 trials × 2 inner folds + 1); a refit search adds 2 × 2 + 1.
		await expectParity(
			'nested',
			request(false),
			() => nestedCrossValidate(request(false) as never).result,
			10
		);
		await expectParity(
			'nested',
			request(true),
			() => nestedCrossValidate(request(true) as never).result,
			15
		);
	}, 120_000);

	test('nested classifier with classCounts', async () => {
		const request = {
			algorithm: 'logistic-regression',
			data: classifierProvider(36),
			classLabels: [0, 1],
			outerFolds: 2,
			innerFolds: 2,
			searchSpace: { maxIter: { kind: 'categorical', values: [20, 40] } },
			scoring: 'accuracy',
			strategy: { kind: 'random-search', nTrials: 2, randomState: 1 },
			maxWorkers: 1,
			randomState: 4
		};
		const options = { classCounts: [18, 18] };
		const result = estimate('nested', request, options);
		expect(result.memoryBound).toBe('exact');
		const observed = await observe(() => nestedCrossValidate(request as never).result);
		expect(observed.outcome.status).toBe('fulfilled');
		expect(observed.fits).toHaveLength(result.fitCount);
		expect(result.fitCount).toBe(10);
	}, 120_000);

	test('Hyperband without failures', async () => {
		const request = holdoutSearch({
			strategy: { kind: 'hyperband', maxResource: 9, eta: 3 },
			baseOptions: iterativeOptions
		});
		// 13 + 7 + 3 evaluations of the three brackets.
		await expectParity(
			'tune',
			request,
			() => createTuner().search(request as never).result,
			23
		);
	}, 120_000);
});

describe('fit failures never raise the observed count', () => {
	const randomSearch = () => ({
		algorithm: 'logistic-regression',
		trainingData: classificationData(30),
		innerFoldAssignments: sequentialFolds(30, 3),
		innerFoldCount: 3,
		classLabels: [0, 1],
		searchSpace: { maxIter: { kind: 'categorical', values: [20, 40] } },
		scoring: 'accuracy',
		strategy: { kind: 'random-search', nTrials: 3, randomState: 1 },
		maxWorkers: 1
	});

	test('a failing fold skips the rest of its trial', async () => {
		const request = randomSearch();
		const { fitCount } = estimate('tune', request);
		// Calls 1-3 are trial 1; call 4 is trial 2's first fold, which fails and skips two folds.
		const observed = await observe(
			() => createTuner().search(request as never).result,
			(call) => call === 4
		);
		expect(observed.outcome.status).toBe('fulfilled');
		expect(observed.fits).toHaveLength(fitCount - 2);
	}, 60_000);

	test('every candidate failing leaves one call per trial and no refit', async () => {
		const request = randomSearch();
		const observed = await observe(
			() => createTuner().search(request as never).result,
			(_, fit) => fit.kind === 'candidate'
		);
		expect(observed.fits).toHaveLength(3);
		expect(countOf(observed, 'refit')).toBe(0);
		expect(observed.outcome).toMatchObject({
			status: 'rejected',
			reason: { message: 'Every hyperparameter tuning trial failed.' }
		});
	}, 60_000);

	const hyperband = (innerFolds?: number) => ({
		algorithm: 'linear-regression',
		trainingData: regressionData(30),
		...(innerFolds
			? { innerFoldAssignments: sequentialFolds(30, innerFolds), innerFoldCount: innerFolds }
			: { validationData: regressionData(12, 9) }),
		...linearSpace,
		scoring: 'r2',
		strategy: { kind: 'hyperband', maxResource: 9, eta: 3 },
		baseOptions: iterativeOptions,
		maxWorkers: 1
	});

	test('Hyperband (a): one failed entrant of nine still promotes three', async () => {
		const request = hyperband();
		expect(estimate('tune', request).fitCount).toBe(23);
		// 8 of 9 entrants complete and keepCount = max(1, ceil(9 / 3)) = 3, so the bound is attained.
		const observed = await observe(
			() => createTuner().search(request as never).result,
			(call) => call === 1
		);
		expect(observed.outcome.status).toBe('fulfilled');
		expect(observed.fits).toHaveLength(23);
	}, 120_000);

	test('Hyperband (b): seven failed entrants drop one evaluation', async () => {
		const request = hyperband();
		// Calls 1-7 fail: 2 complete, promoted = 2 entrants, the next rung keeps
		// max(1, ceil(2 / 3)) = 1, so the first bracket runs 9 + 2 + 1 = 12 instead of 13
		// evaluations and the observed count is 23 - 1 = 22.
		const observed = await observe(
			() => createTuner().search(request as never).result,
			(call) => call <= 7
		);
		expect(observed.outcome.status).toBe('fulfilled');
		expect(observed.fits).toHaveLength(22);
	}, 120_000);

	test("Hyperband (c): a fold search skips the failed trial's second fold", async () => {
		const request = hyperband(2);
		// 23 evaluations × 2 inner folds + 1 refit = 47; call 1 is fold 0 of trial 1, whose second
		// fold is skipped, and the 8 completed entrants still promote 3.
		expect(estimate('tune', request).fitCount).toBe(47);
		const observed = await observe(
			() => createTuner().search(request as never).result,
			(call) => call === 1
		);
		expect(observed.outcome.status).toBe('fulfilled');
		expect(observed.fits).toHaveLength(46);
	}, 120_000);
});

describe('the budget check fails and passes at the estimated peak', () => {
	const WORKERS = 2;

	/** Run with a budget one byte below and exactly at `peakMemoryBytes`. */
	async function expectBudgetParity(
		kind: string,
		request: Record<string, unknown>,
		run: (budgeted: Record<string, unknown>) => PromiseLike<unknown>,
		options?: TrainingCostEstimateOptions
	): Promise<TrainingCostEstimate> {
		const result = estimate(kind, request, options);
		expect(result.environment.sharedMemory).toBe(canShareMemory());
		const peak = result.peakMemoryBytes;
		const below = await observe(() => run({ ...request, memoryBudgetBytes: peak - 1 }));
		expect(below.outcome.status).toBe('rejected');
		const reason = (below.outcome as PromiseRejectedResult).reason as TrainingError;
		expect(reason.code).toBe('wasm-out-of-memory');
		expect(reason.message).toContain(`require ${peak} bytes`);
		expect(below.fits).toHaveLength(0);
		const at = await observe(() => run({ ...request, memoryBudgetBytes: peak }));
		const code =
			at.outcome.status === 'rejected' ? (at.outcome.reason as TrainingError).code : '';
		expect(code).not.toBe('wasm-out-of-memory');
		expect(at.outcome.status).toBe('fulfilled');
		return result;
	}

	const search = (extra: Record<string, unknown> = {}) => ({
		algorithm: 'linear-regression',
		...linearSpace,
		scoring: 'r2',
		strategy: { kind: 'random-search', nTrials: 2, randomState: 1 },
		maxWorkers: WORKERS,
		...extra
	});
	const tune = (request: Record<string, unknown>) => (budgeted: Record<string, unknown>) =>
		createTuner().search({ ...request, ...budgeted } as never).result;

	test('dense fold search', async () => {
		const request = search({
			trainingData: regressionData(30),
			innerFoldAssignments: sequentialFolds(30, 3),
			innerFoldCount: 3
		});
		await expectBudgetParity('tune', request, tune(request));
	}, 120_000);

	test('dense holdout search with different training and validation sizes', async () => {
		const request = search({
			trainingData: regressionData(30),
			validationData: regressionData(11, 9)
		});
		// The planner sees the combined provider: 30 + 11 rows, not 30.
		await expectBudgetParity('tune', request, tune(request));
	}, 120_000);

	const columns = [
		{ name: 'a', kind: 'numeric' as const },
		{ name: 'b', kind: 'numeric' as const }
	];
	const numericRows = (count: number, seed: number) => {
		const random = lcg(seed);
		return Array.from({ length: count }, () => [random(), random()]);
	};
	const targetsFor = (rows: number[][]) => rows.map(([a, b]) => 2 * a! + b!);

	test('numeric-preprocessing holdout search', async () => {
		const training = numericRows(24, 3);
		const validation = numericRows(10, 4);
		const request = search({
			trainingData: rawSource(training, columns, targetsFor(training)).make(),
			validationData: rawSource(validation, columns, targetsFor(validation)).make(),
			preprocessing: { columns: rawSource(training, columns).columns }
		});
		await expectBudgetParity('tune', request, tune(request));
	}, 120_000);

	test('numeric-preprocessing fold search', async () => {
		const rows = numericRows(24, 5);
		const request = search({
			trainingData: rawSource(rows, columns, targetsFor(rows)).make(),
			innerFoldAssignments: sequentialFolds(24, 3),
			innerFoldCount: 3,
			preprocessing: { columns: rawSource(rows, columns).columns }
		});
		await expectBudgetParity('tune', request, tune(request));
	}, 120_000);

	test('Hyperband search', async () => {
		const request = search({
			trainingData: regressionData(30),
			validationData: regressionData(11, 9),
			strategy: { kind: 'hyperband', maxResource: 3, eta: 3 },
			baseOptions: iterativeOptions
		});
		await expectBudgetParity('tune', request, tune(request));
	}, 120_000);

	test('pca-pipeline search', async () => {
		const request = search({
			algorithm: 'pca-pipeline',
			pipelineEstimator: { algorithm: 'linear-regression' },
			trainingData: regressionData(24),
			innerFoldAssignments: sequentialFolds(24, 2),
			innerFoldCount: 2,
			searchSpace: { 'pca.nComponents': { kind: 'integer', min: 1, max: 2 } }
		});
		await expectBudgetParity('tune', request, tune(request));
	}, 120_000);

	test('nested regression', async () => {
		const request = {
			algorithm: 'linear-regression',
			data: regressionProvider(24),
			outerFolds: 2,
			innerFolds: 2,
			...linearSpace,
			scoring: 'r2',
			strategy: { kind: 'random-search', nTrials: 2, randomState: 1 },
			maxWorkers: WORKERS,
			randomState: 4
		};
		await expectBudgetParity(
			'nested',
			request,
			(budgeted) => nestedCrossValidate({ ...request, ...budgeted } as never).result
		);
	}, 120_000);

	test('nested classifier with classCounts', async () => {
		const request = {
			algorithm: 'logistic-regression',
			data: classifierProvider(36),
			classLabels: [0, 1],
			outerFolds: 2,
			innerFolds: 2,
			searchSpace: { maxIter: { kind: 'categorical', values: [20, 40] } },
			scoring: 'accuracy',
			strategy: { kind: 'random-search', nTrials: 2, randomState: 1 },
			maxWorkers: WORKERS,
			randomState: 4
		};
		await expectBudgetParity(
			'nested',
			request,
			(budgeted) => nestedCrossValidate({ ...request, ...budgeted } as never).result,
			{ classCounts: [18, 18] }
		);
	}, 120_000);

	test('a categorical preprocessing search never exceeds its estimated peak', async () => {
		const categorical = [
			{ name: 'a', kind: 'numeric' as const },
			{ name: 'c', kind: 'categorical' as const, categories: ['p', 'q', 'r', 'unused'] }
		];
		const random = lcg(8);
		const rows = Array.from({ length: 24 }, (_, row) => [random(), ['p', 'q', 'r'][row % 3]!]);
		const source = rawSource(
			rows,
			categorical,
			rows.map((row) => (row[0] as number) * 3)
		);
		const request = search({
			trainingData: source.make(),
			innerFoldAssignments: sequentialFolds(24, 3),
			innerFoldCount: 3,
			preprocessing: { columns: source.columns }
		});
		const result = estimate('tune', request);
		expect(result.memoryBound).toBe('upper-bound');
		const tight = await observe(
			() => createTuner().search({ ...request, memoryBudgetBytes: 1 } as never).result
		);
		const reason = (tight.outcome as PromiseRejectedResult).reason as TrainingError;
		expect(reason.code).toBe('wasm-out-of-memory');
		const figure = Number(/require (\d+) bytes/.exec(reason.message)![1]);
		expect(result.peakMemoryBytes).toBeGreaterThanOrEqual(figure);
		// A budget at the estimate is guaranteed to pass the real check.
		const at = await observe(
			() =>
				createTuner().search({
					...request,
					memoryBudgetBytes: result.peakMemoryBytes
				} as never).result
		);
		expect(at.outcome.status).toBe('fulfilled');
	}, 120_000);
});
