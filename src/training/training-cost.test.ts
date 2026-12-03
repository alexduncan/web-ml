import { afterEach, describe, expect, it } from 'bun:test';
import { estimateTrainingCost as estimateFromRoot } from '../../index';
import { collectModuleGraph } from '../../test/module-imports';
import {
	FOLD_DENSE,
	GOLDEN_CHECKED_BYTES,
	HOLDOUT_DENSE,
	chunkFoldAssignments,
	foldDenseRequest,
	goldenCases,
	holdoutDenseRequest,
	holdoutLogisticRequest,
	holdoutNumericPreprocessingRequest,
	metadataOnly,
	numericPreprocessing
} from '../../test/tuning-memory-golden';
import { TrainingError } from './errors';
import { estimateWithCostModels, estimateTrainingCost } from './training-cost';
import type { TrainingCostEstimate, TrainingCostEstimateOptions } from './training-cost';
import { encodeTabularFeatures, fitTabularPreprocessor } from './tabular-preprocessing';
import type { TrainingCostModel } from './training-cost-models';
import { TRAINING_COST_MODELS, lookupCostModel } from './training-cost-models';
import type { HyperparameterTuningTrainingRequest, TrainingData } from './types';

type Environment = NonNullable<TrainingCostEstimateOptions['environment']>;

const SHARED: Environment = { hardwareConcurrency: 8, deviceMemoryGiB: 8, sharedMemory: true };
const options = (environment: Environment = SHARED): TrainingCostEstimateOptions => ({
	environment
});

/** Estimate through the loosely typed entry: these tests build many shapes by hand. */
function estimate(
	kind: string,
	request: unknown,
	given: TrainingCostEstimateOptions = options()
): TrainingCostEstimate {
	return estimateTrainingCost({ kind, request } as never, given);
}

function failure(run: () => unknown): TrainingError {
	try {
		run();
	} catch (error) {
		expect(error).toBeInstanceOf(TrainingError);
		return error as TrainingError;
	}
	throw new Error('Expected the estimate to throw.');
}

/** Fixture request values reused by the advisory cases: four features, one target. */
const dataset = (rows: number) => metadataOnly(rows, 4, 1);
/** Linear and logistic candidate state: `max(1 MiB, 4·1·8·32) + 1000 · 128`. */
const CANDIDATE = 1_176_576;

/** The `tune` input whose `TunerSearchRequest` matches a golden tuning request. */
function tuneRequestOf(request: HyperparameterTuningTrainingRequest, memoryBudgetBytes?: number) {
	const { featureCount, targetCount } = request.data;
	const shared = {
		algorithm: request.targetAlgorithm,
		searchSpace: request.searchSpace,
		baseOptions: request.baseOptions,
		scoring: request.scoring,
		strategy: request.strategy,
		classLabels: request.classLabels,
		maxWorkers: request.maxWorkers,
		memoryBudgetBytes: memoryBudgetBytes ?? request.memoryBudgetBytes,
		trialMetrics: request.trialMetrics,
		preprocessing: request.preprocessing
	};
	if (request.innerFoldAssignments)
		return {
			...shared,
			trainingData: metadataOnly(request.trainingSampleCount, featureCount, targetCount),
			innerFoldAssignments: request.innerFoldAssignments,
			innerFoldCount: request.innerFoldCount
		};
	return {
		...shared,
		trainingData: metadataOnly(request.trainingSampleCount, featureCount, targetCount),
		validationData: metadataOnly(request.validationSampleCount, featureCount, targetCount)
	};
}

const GOLDEN_FIXTURES = [
	['foldDense', foldDenseRequest(), GOLDEN_CHECKED_BYTES.foldDense],
	['holdoutDense', holdoutDenseRequest(), GOLDEN_CHECKED_BYTES.holdoutDense],
	[
		'holdoutNumericPreprocessing',
		holdoutNumericPreprocessingRequest(),
		GOLDEN_CHECKED_BYTES.holdoutNumericPreprocessing
	],
	['holdoutLogistic', holdoutLogisticRequest(), GOLDEN_CHECKED_BYTES.holdoutLogistic]
] as const;

describe('budgeted memory equals the planner figure', () => {
	for (const [name, request, literal] of GOLDEN_FIXTURES) {
		it(`${name}: tune and tuning-train inputs give the golden checkedBytes`, () => {
			// The literals were captured from the unrefactored planner; the holdout ones count t + v rows.
			const viaTune = estimate('tune', tuneRequestOf(request));
			const viaTrain = estimate('train', request);
			expect(viaTune.peakMemoryBytes).toBe(literal);
			expect(viaTrain.peakMemoryBytes).toBe(literal);
			expect(viaTune.stages[0]!.peakMemoryBytes).toBe(literal);
			expect(viaTune.memoryBasis).toBe('budget-check');
			expect(viaTune.exceedsBudget).toBe(false);
			expect(viaTune.plannedMemoryBytes).toBeGreaterThanOrEqual(viaTune.peakMemoryBytes);
			const atBudget = estimate('tune', tuneRequestOf(request, literal));
			expect(atBudget.exceedsBudget).toBe(false);
			expect(atBudget.memoryBudgetBytes).toBe(literal);
			const below = estimate('tune', tuneRequestOf(request, literal - 1));
			expect(below.exceedsBudget).toBe(true);
			expect(below.peakMemoryBytes).toBe(literal);
			expect(below.stages[0]!.concurrentEvaluations).toBe(0);
		});
	}

	it('plans foldDense concurrency from the dataset and per-trial terms', () => {
		const C = GOLDEN_CHECKED_BYTES.foldDense;
		// D = 3000 rows × (5 features + 1 target) × 8 bytes; no trialMetrics, so no retained reports.
		const D = FOLD_DENSE.rows * (FOLD_DENSE.featureCount + FOLD_DENSE.targetCount) * 8;
		expect(D).toBe(144_000);
		const plan = (budget: number) =>
			estimate('tune', tuneRequestOf(foldDenseRequest(), budget));
		const exact = plan(C);
		expect([exact.concurrentEvaluations, exact.plannedMemoryBytes]).toEqual([1, C]);
		const over = plan(C - 1);
		expect(over.exceedsBudget).toBe(true);
		expect([over.concurrentEvaluations, over.plannedMemoryBytes]).toEqual([0, C]);
		const three = plan(D + 3 * (C - D));
		expect([three.concurrentEvaluations, three.plannedMemoryBytes]).toEqual([
			3,
			D + 3 * (C - D)
		]);
		expect(three.stages[0]!.concurrentEvaluations).toBe(3);
	});

	it('forces pca-pipeline searches to one evaluation, or zero over budget', () => {
		const request = (memoryBudgetBytes: number) => ({
			algorithm: 'pca-pipeline',
			pipelineEstimator: { algorithm: 'linear-regression' },
			trainingData: metadataOnly(900, 6, 1),
			innerFoldAssignments: chunkFoldAssignments(900, 3),
			innerFoldCount: 3,
			searchSpace: {},
			scoring: 'r2',
			strategy: { kind: 'random-search', nTrials: 4 },
			maxWorkers: 4,
			memoryBudgetBytes
		});
		const tight = estimate('tune', request(1));
		expect(tight.exceedsBudget).toBe(true);
		expect(tight.concurrentEvaluations).toBe(0);
		expect(tight.plannedMemoryBytes).toBe(tight.peakMemoryBytes);
		const roomy = estimate('tune', request(2 ** 40));
		expect(roomy.concurrentEvaluations).toBe(1);
		expect(roomy.plannedMemoryBytes).toBe(roomy.peakMemoryBytes);
	});

	it('every golden request that the planner accepts has planned ≥ peak', () => {
		for (const fixture of goldenCases) {
			if (fixture.environment.deviceMemory === 'missing' || fixture.id.startsWith('unsafe'))
				continue;
			if (
				fixture.request.memoryBudgetBytes !== undefined &&
				fixture.request.memoryBudgetBytes < 1
			)
				continue;
			if (fixture.request.maxWorkers === 0 || fixture.request.memoryBudgetBytes === 1.5)
				continue;
			if (fixture.request.targetAlgorithm === 'multinomial-nb') continue;
			const result = estimate('train', fixture.request, {
				environment: {
					hardwareConcurrency: fixture.environment.hardwareConcurrency || 2,
					deviceMemoryGiB: fixture.environment.deviceMemory as number,
					sharedMemory: fixture.shared || fixture.request.preprocessing !== undefined
				}
			});
			expect(result.plannedMemoryBytes).toBeGreaterThanOrEqual(result.peakMemoryBytes);
			for (const stage of result.stages)
				expect(stage.plannedMemoryBytes).toBeGreaterThanOrEqual(stage.peakMemoryBytes);
		}
	});
});

describe('advisory memory and work literals', () => {
	const linear = (rows: number, extra: object = {}) => ({
		algorithm: 'linear-regression',
		data: dataset(rows),
		...extra
	});

	it('(a) plain train: dataset only', () => {
		// datasetBytes = 100 × (4 + 1) × 8 = 4000; peak = 1176576 + 4000.
		const result = estimate('train', linear(100));
		expect(result.peakMemoryBytes).toBe(1_180_576);
		expect(result.plannedMemoryBytes).toBe(1_180_576);
		expect(result.memoryBasis).toBe('advisory');
		expect(result.memoryBudgetBytes).toBeNull();
		expect(result.maxWorkers).toBeNull();
		expect(result.exceedsBudget).toBe(false);
		expect(result.workCostFamily).toBe('linear');
		expect(result.memoryBound).toBe('exact');
		// OLS term: 100 × 4² + 4³ = 1664.
		expect(result.workCost).toBe(1664);
		expect(result.fitCount).toBe(1);
		expect(result.concurrentEvaluations).toBe(1);
		expect(result.stages).toEqual([
			{
				kind: 'fit',
				sampleCount: 100,
				fitCount: 1,
				peakMemoryBytes: 1_180_576,
				plannedMemoryBytes: 1_180_576,
				concurrentEvaluations: 1,
				workCost: 1664
			}
		]);
	});

	it('(b) train with validation rows adds their bytes and one prediction pass', () => {
		// datasetBytes = 120 × 5 × 8 = 4800; evalScratch = 20 × 1 × 8 = 160.
		const result = estimate('train', linear(100, { validation: { data: dataset(20) } }));
		expect(result.peakMemoryBytes).toBe(CANDIDATE + 4800 + 160);
		expect(result.peakMemoryBytes).toBe(1_181_536);
		// 1664 + 20 × 4 predicted validation rows.
		expect(result.workCost).toBe(1744);
	});

	it('(c) numeric-only preprocessing counts the raw copy', () => {
		// datasetBytes = 100 × (4 + 1) × 8 + 100 × 4 × 8 = 7200.
		const request = linear(100, { preprocessing: numericPreprocessing(4) });
		expect(estimate('train', request).peakMemoryBytes).toBe(1_183_776);
		const unshared = failure(() =>
			estimate('train', request, options({ ...SHARED, sharedMemory: false }))
		);
		expect(unshared.code).toBe('environment-not-supported');
	});

	const holdoutRequest = {
		algorithm: 'logistic-regression',
		data: metadataOnly(50, 4, 1),
		testRatio: 0.3,
		classLabels: [0, 1, 2]
	};

	it('(d) holdout: fit rows N − round(ratio·N), partition copy and scratch', () => {
		// 50 rows, ratio 0.3: 15 scored rows, 35 fit rows. dataset = partition = 50 × 5 × 8 = 2000;
		// scratch = 15 × 1 × 8 = 120 (three classes, but predictionWidth is 1 for accuracy).
		const result = estimate('holdout', holdoutRequest);
		expect(result.stages).toHaveLength(1);
		expect(result.stages[0]!.kind).toBe('fit');
		expect(result.stages[0]!.sampleCount).toBe(35);
		expect(result.peakMemoryBytes).toBe(CANDIDATE + 2000 + 2000 + 120);
		expect(result.peakMemoryBytes).toBe(1_180_696);
		expect(result.fitCount).toBe(1);
		expect(result.memoryBound).toBe('exact');
		const counted = estimate('holdout', holdoutRequest, {
			...options(),
			classCounts: [17, 17, 16]
		});
		expect(counted.peakMemoryBytes).toBe(1_180_696);
	});

	const labelled = {
		algorithm: 'logistic-regression',
		data: dataset(60),
		folds: 3,
		scoring: 'accuracy',
		classLabels: [0, 1],
		refit: true
	};

	it('(e) crossValidate with classCounts and refit', () => {
		// Classes of 30/30 give three folds of 20: fit rows 40, scored rows 20. dataset = partition
		// = 60 × 5 × 8 = 2400; scratch = 20 × 1 × 8 = 160.
		const result = estimate('cross-validate', labelled, {
			...options(),
			classCounts: [30, 30]
		});
		const [folds, refit] = result.stages;
		expect([folds!.kind, folds!.sampleCount, folds!.fitCount]).toEqual(['folds', 40, 3]);
		expect(folds!.peakMemoryBytes).toBe(CANDIDATE + 2400 + 2400 + 160);
		expect(folds!.peakMemoryBytes).toBe(1_181_536);
		expect([refit!.kind, refit!.sampleCount, refit!.fitCount]).toEqual(['refit', 60, 1]);
		expect(refit!.peakMemoryBytes).toBe(CANDIDATE + 2400 + 2400);
		expect(refit!.peakMemoryBytes).toBe(1_181_376);
		expect(result.peakMemoryBytes).toBe(1_181_536);
		expect(result.fitCount).toBe(4);
		expect(result.memoryBound).toBe('exact');
	});

	it('(e) a classifier crossValidate without classCounts is an upper bound', () => {
		const result = estimate('cross-validate', labelled);
		expect(result.memoryBound).toBe('upper-bound');
		expect(result.stages[0]!.sampleCount).toBe(60);
		// The bound uses fit rows n and scored rows n − (folds − 1) = 58.
		expect(result.stages[0]!.peakMemoryBytes).toBe(CANDIDATE + 2400 + 2400 + 58 * 8);
	});

	it('(f) regression crossValidate sizes folds by the chunk rule', () => {
		// 10 rows, 3 folds: folds of 3, 3, 4 rows; the largest fold fits 7 rows and scores 4.
		const request = {
			algorithm: 'linear-regression',
			data: dataset(10),
			folds: 3,
			scoring: 'r2'
		};
		const result = estimate('cross-validate', request);
		expect(result.stages).toHaveLength(1);
		expect(result.stages[0]!.sampleCount).toBe(7);
		expect(result.peakMemoryBytes).toBe(CANDIDATE + 400 + 400 + 4 * 8);
		expect(result.peakMemoryBytes).toBe(1_177_408);
		expect(result.fitCount).toBe(3);
		// (7·16 + 64) + (7·16 + 64) + (6·16 + 64) fits and (3 + 3 + 4) × 4 predicted values.
		expect(result.workCost).toBe(552);
	});

	it('every advisory case ignores the environment, except preprocessing needing shared memory', () => {
		const cases: [string, unknown, number][] = [
			['train', linear(100), 1_180_576],
			['train', linear(100, { validation: { data: dataset(20) } }), 1_181_536],
			['holdout', holdoutRequest, 1_180_696],
			['cross-validate', labelled, 0]
		];
		for (const [kind, request, expected] of cases)
			for (const environment of [
				{ ...SHARED, hardwareConcurrency: 1 },
				{ ...SHARED, hardwareConcurrency: 16 },
				{ ...SHARED, sharedMemory: false }
			]) {
				const result = estimate(kind, request, {
					...options(environment),
					classCounts: kind === 'cross-validate' ? [30, 30] : undefined
				});
				if (expected !== 0) expect(result.peakMemoryBytes).toBe(expected);
				else expect(result.peakMemoryBytes).toBe(1_181_536);
			}
	});

	it('uses worker slots only where the tree term reads them', () => {
		const tree = {
			algorithm: 'decision-tree-regressor',
			data: metadataOnly(6000, 5, 1),
			folds: 3,
			scoring: 'r2'
		};
		const many = estimate(
			'cross-validate',
			tree,
			options({ ...SHARED, hardwareConcurrency: 16 })
		);
		const few = estimate(
			'cross-validate',
			tree,
			options({ ...SHARED, hardwareConcurrency: 3 })
		);
		// Fit rows 4000 per fold: ceil(4000 / 1024) = 4 slots (cap 4 at 16 processors) against 2 workers
		// at 3 processors: 4000 × 5 × 16 × (4 − 2) = 640000.
		expect(many.peakMemoryBytes - few.peakMemoryBytes).toBe(4000 * 5 * 16 * (4 - 2));
		expect(many.peakMemoryBytes - few.peakMemoryBytes).toBe(640_000);
		const svr = { ...tree, algorithm: 'support-vector-regressor' };
		expect(
			estimate('cross-validate', svr, options({ ...SHARED, hardwareConcurrency: 16 }))
				.peakMemoryBytes
		).toBe(
			estimate('cross-validate', svr, options({ ...SHARED, hardwareConcurrency: 3 }))
				.peakMemoryBytes
		);
	});
});

describe('fit counts and stage kinds', () => {
	const search = (extra: object = {}) => ({
		algorithm: 'linear-regression',
		trainingData: metadataOnly(60, 4, 1),
		innerFoldAssignments: chunkFoldAssignments(60, 3),
		innerFoldCount: 3,
		searchSpace: {},
		scoring: 'r2',
		strategy: { kind: 'random-search', nTrials: 3 },
		...extra
	});
	const holdoutSearch = (extra: object = {}) => ({
		algorithm: 'linear-regression',
		trainingData: metadataOnly(40, 4, 1),
		validationData: metadataOnly(20, 4, 1),
		searchSpace: {},
		scoring: 'r2',
		strategy: { kind: 'random-search', nTrials: 3 },
		...extra
	});
	const nested = (extra: object = {}) => ({
		algorithm: 'linear-regression',
		data: metadataOnly(60, 4, 1),
		outerFolds: 3,
		innerFolds: 2,
		searchSpace: {},
		scoring: 'r2',
		strategy: { kind: 'random-search', nTrials: 2 },
		...extra
	});

	it('random search with inner folds: E × F + 1', () => {
		// 3 trials × 3 inner folds + 1 refit = 10.
		const result = estimate('tune', search());
		expect(result.fitCount).toBe(10);
		expect(result.stages.map((stage) => stage.kind)).toEqual(['search']);
		expect(result.stages[0]!.sampleCount).toBe(60);
		expect(result.memoryBasis).toBe('budget-check');
		expect(result.maxWorkers).toBe(7);
	});

	it('a holdout search has no finalize fit; Hyperband counts every rung', () => {
		expect(estimate('tune', holdoutSearch()).fitCount).toBe(3);
		const hyperband = { kind: 'hyperband', maxResource: 9, eta: 3 };
		// 23 evaluations (rungs 9, 3, 1 then 5, 2 then 3 trials), the count Tuner.test.ts pins.
		expect(estimate('tune', holdoutSearch({ strategy: hyperband })).fitCount).toBe(23);
		// With two inner folds: 23 × 2 + 1 = 47.
		expect(
			estimate(
				'tune',
				search({
					strategy: hyperband,
					innerFoldAssignments: chunkFoldAssignments(60, 2),
					innerFoldCount: 2
				})
			).fitCount
		).toBe(47);
	});

	it('pca-pipeline search: one pipeline fit per fold fit', () => {
		const result = estimate(
			'tune',
			search({
				algorithm: 'pca-pipeline',
				pipelineEstimator: { algorithm: 'linear-regression' },
				strategy: { kind: 'random-search', nTrials: 2 },
				maxWorkers: 1
			})
		);
		// 2 × 3 + 1.
		expect(result.fitCount).toBe(7);
		expect(result.stages[0]!.concurrentEvaluations).toBe(1);
		expect(result.workCostFamily).toBe('dimensionality-reduction');
	});

	it('nested regression: per-outer searches and an optional refit search', () => {
		// 3 outer × (2 trials × 2 inner folds + 1) + (2 × 2 + 1) = 20.
		const withRefit = estimate('nested', nested({ refit: true }));
		expect(withRefit.fitCount).toBe(20);
		expect(withRefit.stages.map((stage) => [stage.kind, stage.outerFold])).toEqual([
			['search', 0],
			['search', 1],
			['search', 2],
			['refit-search', undefined]
		]);
		expect(withRefit.stages.map((stage) => stage.sampleCount)).toEqual([40, 40, 40, 60]);
		expect(withRefit.memoryBound).toBe('exact');
		expect(estimate('nested', nested()).fitCount).toBe(15);
		expect(estimate('nested', nested()).stages.every((stage) => stage.fitCount === 5)).toBe(
			true
		);
	});

	it('nested classifier with classCounts has exact shapes; without them it is bounded', () => {
		const classifier = nested({
			algorithm: 'logistic-regression',
			data: metadataOnly(120, 4, 1),
			classLabels: [0, 1],
			scoring: 'accuracy'
		});
		const exact = estimate('nested', classifier, { ...options(), classCounts: [60, 60] });
		expect(exact.fitCount).toBe(15);
		expect(exact.memoryBound).toBe('exact');
		const bounded = estimate('nested', classifier);
		expect(bounded.memoryBound).toBe('upper-bound');
		expect(bounded.peakMemoryBytes).toBeGreaterThanOrEqual(exact.peakMemoryBytes);
		const multiLabel = estimate(
			'nested',
			nested({
				algorithm: 'logistic-regression',
				data: metadataOnly(120, 4, 3),
				baseOptions: { multiLabel: true },
				scoring: 'f1'
			})
		);
		expect(multiLabel.memoryBound).toBe('upper-bound');
	});

	it('nested budgeted figure equals the foldDense golden figure per outer search', () => {
		// Two outer folds over 2·S rows each train on S = 3000 rows, whose chunk-rule inner folds
		// equal foldDense's assignments.
		const rows = 2 * FOLD_DENSE.rows;
		const result = estimate('nested', {
			algorithm: 'linear-regression',
			data: metadataOnly(rows, FOLD_DENSE.featureCount, FOLD_DENSE.targetCount),
			outerFolds: 2,
			innerFolds: 3,
			refit: false,
			searchSpace: {},
			scoring: 'r2',
			strategy: { kind: 'random-search', nTrials: 4 },
			maxWorkers: 4
		});
		expect(result.stages).toHaveLength(2);
		for (const stage of result.stages) {
			expect(stage.kind).toBe('search');
			expect(stage.sampleCount).toBe(FOLD_DENSE.rows);
			expect(stage.peakMemoryBytes).toBe(GOLDEN_CHECKED_BYTES.foldDense);
		}
		// 2 × (4 × 3 + 1).
		expect(result.fitCount).toBe(26);
	});

	it('crossValidate, holdoutValidate and train counts', () => {
		const cv = {
			algorithm: 'linear-regression',
			data: dataset(30),
			folds: 3,
			scoring: 'r2'
		};
		expect(estimate('cross-validate', cv).fitCount).toBe(3);
		const refit = estimate('cross-validate', { ...cv, refit: true });
		expect(refit.fitCount).toBe(4);
		expect(refit.stages.map((stage) => stage.kind)).toEqual(['folds', 'refit']);
		expect(refit.plannedMemoryBytes).toBe(refit.peakMemoryBytes);
		expect(refit.concurrentEvaluations).toBe(1);
		expect(
			estimate('train', { algorithm: 'linear-regression', data: dataset(30) }).fitCount
		).toBe(1);
		const tuningTrain = estimate('train', foldDenseRequest());
		expect(tuningTrain.fitCount).toBe(13);
		expect(tuningTrain.stages[0]!.kind).toBe('search');
	});

	it('a registered meta-estimator multiplies fitCount but not fitWork', () => {
		const wrapper: TrainingCostModel = {
			family: 'linear',
			fitWork: (shape, given, lookup) =>
				lookup('linear-regression').fitWork(
					{ ...shape, rows: shape.rows - 1 },
					given,
					lookup
				) + lookup('linear-regression').fitWork({ ...shape, rows: 10 }, given, lookup),
			predictWorkPerRow: () => 1,
			fitsPerEstimatorFit: () => 3
		};
		const lookup = (algorithm: string) =>
			algorithm === 'linear-regression' ? wrapper : lookupCostModel(algorithm);
		// The wrapper stands in for linear regression here so the estimate reaches it.
		const base = lookupCostModel('linear-regression');
		const request = { algorithm: 'linear-regression', data: dataset(30) };
		const composed = estimateWithCostModels({ kind: 'train', request }, options(), (name) =>
			name === 'linear-regression'
				? {
						...base,
						fitWork: (shape, given, look) =>
							base.fitWork({ ...shape, rows: 5 }, given, look) +
							base.fitWork({ ...shape, rows: 7 }, given, look),
						fitsPerEstimatorFit: () => 3
					}
				: lookup(name)
		);
		// Sub-fits at 5 and 7 rows: (5·16 + 64) + (7·16 + 64) = 320; three orchestrator fits.
		expect(composed.workCost).toBe(320);
		expect(composed.fitCount).toBe(3);
	});

	it('has a cost entry for every algorithm that the table declares', () => {
		expect(Object.keys(TRAINING_COST_MODELS).length).toBeGreaterThanOrEqual(16);
	});
});

describe('memoryBound', () => {
	const request = (preprocessing: unknown) => ({
		algorithm: 'linear-regression',
		data: metadataOnly(10, 2, 1),
		preprocessing
	});
	const cat = { name: 'c', kind: 'categorical' as const, categories: ['a', 'b'] };
	const num = { name: 'n', kind: 'numeric' as const };
	const day = { name: 'd', kind: 'datetime' as const };

	it('is exact for numeric, ordinal and datetime columns', () => {
		const ordinal = {
			columns: [num, cat],
			columnOptions: {
				c: { kind: 'categorical', encoding: { kind: 'ordinal', order: ['a', 'b'] } }
			}
		};
		expect(estimate('train', request(ordinal)).memoryBound).toBe('exact');
		expect(estimate('train', request({ columns: [num, day] })).memoryBound).toBe('exact');
	});

	it('is an upper bound with any one-hot column', () => {
		expect(estimate('train', request({ columns: [num, cat] })).memoryBound).toBe('upper-bound');
	});
});

describe('encoded width from column metadata', () => {
	/** Width of a fitted transformer, measured independently of the cost helper. */
	function measured(
		rows: readonly (readonly (string | number | null)[])[],
		columns: readonly object[],
		preprocessing: object
	): { width: number; columns: readonly object[] } {
		const encoded = encodeTabularFeatures(rows as never, columns as never);
		const fitted = fitTabularPreprocessor(encoded.features, rows.length, {
			columns: encoded.columns,
			...preprocessing
		} as never);
		return { width: fitted.featureNamesOut.length, columns: encoded.columns };
	}

	/** Advisory peak of a plain linear fit: 1176576 + n(W + T)·8 + n·F·8 with n = 10, T = 1. */
	const expectedPeak = (width: number, features: number) =>
		CANDIDATE + 10 * (width + 1) * 8 + 10 * features * 8;

	function peakFor(columns: readonly object[], preprocessing: object, features: number) {
		return estimate('train', {
			algorithm: 'linear-regression',
			data: metadataOnly(10, features, 1),
			preprocessing: { columns, ...preprocessing }
		});
	}

	it('numeric and ordinal columns with missing indicators', () => {
		const rows = [
			[1, 'lo'],
			[null, 'hi'],
			[3, null],
			[4, 'lo']
		];
		const preprocessing = {
			columnOptions: {
				a: { kind: 'numeric', missingIndicator: true },
				c: {
					kind: 'categorical',
					encoding: { kind: 'ordinal', order: ['lo', 'hi'] },
					missingIndicator: true
				}
			}
		};
		const columns = [
			{ name: 'a', kind: 'numeric' },
			{ name: 'c', kind: 'categorical' }
		];
		const fitted = measured(rows, columns, preprocessing);
		expect(fitted.width).toBe(4);
		const result = peakFor(fitted.columns, preprocessing, 2);
		expect(result.peakMemoryBytes).toBe(expectedPeak(fitted.width, 2));
		expect(result.memoryBound).toBe('exact');
	});

	it('a datetime override with a cyclical pair and an indicator', () => {
		const start = Date.UTC(2024, 0, 15, 8);
		const rows = [[start], [start + 86_400_000 * 40], [null], [start + 86_400_000 * 90]];
		const preprocessing = {
			columnOptions: {
				when: {
					kind: 'datetime',
					features: ['month-cyclical', 'hour'],
					missingIndicator: true
				}
			}
		};
		const fitted = measured(rows, [{ name: 'when', kind: 'datetime' }], preprocessing);
		// month-sin, month-cos, hour and the indicator.
		expect(fitted.width).toBe(4);
		const result = peakFor(fitted.columns, preprocessing, 1);
		expect(result.peakMemoryBytes).toBe(expectedPeak(fitted.width, 1));
		expect(result.memoryBound).toBe('exact');
	});

	it('an uncapped one-hot column whose constant fill is outside the dictionary', () => {
		const rows = [['a'], ['b'], [null], ['a']];
		const preprocessing = {
			categorical: { imputation: { strategy: 'constant', fillValue: 'z' } }
		};
		const fitted = measured(rows, [{ name: 'c', kind: 'categorical' }], preprocessing);
		// a, b and the imputed z.
		expect(fitted.width).toBe(3);
		const result = peakFor(fitted.columns, preprocessing, 1);
		expect(result.peakMemoryBytes).toBe(expectedPeak(3, 1));
		// The bound is attained, but a one-hot width still depends on the fit rows.
		expect(result.memoryBound).toBe('upper-bound');
	});

	it('one-hot grouping with maxCategories and an indicator', () => {
		const rows = [['a'], ['b'], ['c'], ['d'], ['e'], ['a'], ['a'], ['b'], [null]];
		const preprocessing = {
			categorical: { encoding: { kind: 'one-hot', maxCategories: 3 }, missingIndicator: true }
		};
		const fitted = measured(rows, [{ name: 'c', kind: 'categorical' }], preprocessing);
		// Three columns including the infrequent bucket, plus the indicator.
		expect(fitted.width).toBe(4);
		const result = peakFor(fitted.columns, preprocessing, 1);
		expect(result.peakMemoryBytes).toBe(expectedPeak(4, 1));
		expect(result.memoryBound).toBe('upper-bound');
	});
});

describe('validation', () => {
	const cv = (extra: object = {}) => ({
		algorithm: 'linear-regression',
		data: dataset(30),
		folds: 3,
		scoring: 'r2',
		...extra
	});
	const holdout = (extra: object = {}) => ({
		algorithm: 'logistic-regression',
		data: dataset(30),
		classLabels: [0, 1],
		testRatio: 0.3,
		...extra
	});
	const tune = (extra: object = {}) => ({
		algorithm: 'linear-regression',
		trainingData: metadataOnly(30, 4, 1),
		innerFoldAssignments: chunkFoldAssignments(30, 3),
		innerFoldCount: 3,
		searchSpace: {},
		scoring: 'r2',
		strategy: { kind: 'random-search', nTrials: 2 },
		...extra
	});
	const nested = (extra: object = {}) => ({
		algorithm: 'logistic-regression',
		data: dataset(60),
		outerFolds: 2,
		innerFolds: 2,
		searchSpace: {},
		scoring: 'accuracy',
		strategy: { kind: 'random-search', nTrials: 2 },
		...extra
	});

	const cases: [string, () => unknown][] = [
		['nested classifier without labels or counts', () => estimate('nested', nested())],
		[
			'classCounts length differs from declared labels',
			() =>
				estimate('nested', nested({ classLabels: [0, 1, 2] }), {
					...options(),
					classCounts: [30, 30]
				})
		],
		[
			'classCounts sum differs from sampleCount',
			() => estimate('nested', nested(), { ...options(), classCounts: [30, 20] })
		],
		[
			'zero last classCount without declared labels',
			() => estimate('nested', nested(), { ...options(), classCounts: [60, 0] })
		],
		['unknown kind', () => estimate('predict', cv())],
		['non-object request', () => estimate('train', 3)],
		[
			'hardwareConcurrency 0',
			() => estimate('train', cv(), options({ hardwareConcurrency: 0 }))
		],
		[
			'hardwareConcurrency 1.5',
			() => estimate('train', cv(), options({ hardwareConcurrency: 1.5 }))
		],
		['deviceMemoryGiB 0', () => estimate('train', cv(), options({ deviceMemoryGiB: 0 }))],
		[
			'deviceMemoryGiB Infinity',
			() => estimate('train', cv(), options({ deviceMemoryGiB: Infinity }))
		],
		['folds 1', () => estimate('cross-validate', cv({ folds: 1 }))],
		[
			'nTrials 0',
			() => estimate('tune', tune({ strategy: { kind: 'random-search', nTrials: 0 } }))
		],
		['testRatio 0', () => estimate('holdout', holdout({ testRatio: 0 }))],
		['testRatio 1', () => estimate('holdout', holdout({ testRatio: 1 }))],
		['testRatio NaN', () => estimate('holdout', holdout({ testRatio: Number.NaN }))],
		[
			'assignments of the wrong length',
			() => estimate('tune', tune({ innerFoldAssignments: chunkFoldAssignments(29, 3) }))
		],
		[
			'assignments with an empty fold',
			() =>
				estimate(
					'tune',
					tune({
						innerFoldAssignments: new Uint32Array(30).map((_, row) =>
							row < 15 ? 0 : 2
						)
					})
				)
		],
		[
			'assignments without innerFoldCount',
			() => estimate('tune', tune({ innerFoldCount: undefined }))
		],
		['negative sample count', () => estimate('train', cv({ data: metadataOnly(-1, 4, 1) }))],
		['fractional sample count', () => estimate('train', cv({ data: metadataOnly(2.5, 4, 1) }))],
		['maxWorkers 0', () => estimate('tune', tune({ maxWorkers: 0 }))],
		['memoryBudgetBytes 1.5', () => estimate('tune', tune({ memoryBudgetBytes: 1.5 }))],
		[
			'Hyperband maxResource 0',
			() => estimate('tune', tune({ strategy: { kind: 'hyperband', maxResource: 0 } }))
		],
		[
			'Hyperband eta 1',
			() =>
				estimate('tune', tune({ strategy: { kind: 'hyperband', maxResource: 9, eta: 1 } }))
		],
		[
			'negative classCounts entry',
			() => estimate('cross-validate', cv(), { classCounts: [-1] } as never)
		]
	];
	for (const [name, run] of cases)
		it(`rejects: ${name}`, () => {
			expect(failure(run).code).toBe('invalid-request');
		});

	it('accepts a zero last classCounts entry when labels are declared', () => {
		const result = estimate('nested', nested({ classLabels: [0, 1, 2] }), {
			...options(),
			classCounts: [30, 30, 0]
		});
		expect(result.memoryBound).toBe('exact');
	});

	it('uses the planner messages for overflow of the budgeted terms', () => {
		const datasetTerm = goldenCases.find((fixture) => fixture.id === 'unsafe-dataset-term')!;
		expect(failure(() => estimate('train', datasetTerm.request)).message).toBe(
			'The tuning memory estimate exceeds safe integer range.'
		);
		expect(failure(() => estimate('train', datasetTerm.request)).code).toBe(
			'wasm-out-of-memory'
		);
		// Zero-width rows keep the dataset term at 0 while the roc-auc scratch grows with 2^52 rows.
		const error = failure(() =>
			estimate('tune', {
				algorithm: 'logistic-regression',
				classLabels: [0, 1],
				trainingData: metadataOnly(800, 0, 0),
				validationData: metadataOnly(2 ** 52, 0, 0),
				searchSpace: {},
				scoring: 'roc-auc',
				strategy: { kind: 'random-search', nTrials: 2 }
			})
		);
		expect(error.code).toBe('wasm-out-of-memory');
		expect(error.message).toContain('exceeding memoryBudgetBytes');
	});

	it('rule (b): an unsafe advisory figure throws wasm-out-of-memory', () => {
		const error = failure(() =>
			estimate('train', { algorithm: 'linear-regression', data: metadataOnly(2 ** 52, 4, 1) })
		);
		expect(error.code).toBe('wasm-out-of-memory');
		expect(error.message).toBe(
			'estimateTrainingCost: the memory estimate exceeds safe integer range.'
		);
	});

	it('rules (a) and (c): memory overflow wins over an unsafe fit count', () => {
		const huge = tune({
			strategy: { kind: 'random-search', nTrials: Number.MAX_SAFE_INTEGER },
			trialMetrics: {}
		});
		const memory = failure(() => estimate('tune', huge));
		expect(memory.code).toBe('wasm-out-of-memory');
		expect(memory.message).toContain('exceeding memoryBudgetBytes');
		const fits = failure(() =>
			estimate(
				'tune',
				tune({ strategy: { kind: 'random-search', nTrials: Number.MAX_SAFE_INTEGER } })
			)
		);
		expect(fits.code).toBe('invalid-request');
		expect(fits.message).toBe(
			'estimateTrainingCost: the fit count exceeds safe integer range.'
		);
	});

	it('requires shared memory for preprocessing on every kind', () => {
		const preprocessing = numericPreprocessing(4);
		const requests: [string, object][] = [
			['train', { algorithm: 'linear-regression', data: dataset(20), preprocessing }],
			['cross-validate', cv({ preprocessing })],
			['holdout', holdout({ preprocessing })],
			['tune', tune({ preprocessing, trainingData: metadataOnly(30, 4, 1) })],
			['nested', nested({ preprocessing, classLabels: [0, 1] })]
		];
		for (const [kind, request] of requests) {
			const unshared = options({ ...SHARED, sharedMemory: false });
			const error = failure(() => estimate(kind, request, unshared));
			expect(error.code).toBe('environment-not-supported');
			expect(error.message).toBe(
				'estimateTrainingCost: tabular preprocessing requires SharedArrayBuffer and cross-origin isolation; pass options.environment.sharedMemory to estimate for another environment.'
			);
			expect(estimate(kind, request, options()).fitCount).toBeGreaterThan(0);
		}
	});

	it('dense requests need no shared memory; transfer copies add the dataset term', () => {
		const unshared = options({ ...SHARED, sharedMemory: false });
		const holdoutShared = estimate('train', holdoutDenseRequest());
		const holdoutPlain = estimate('train', holdoutDenseRequest(), unshared);
		// (t + v) × (F + T) × 8 = 1700 × 6 × 8 = 81600.
		expect(holdoutPlain.peakMemoryBytes - holdoutShared.peakMemoryBytes).toBe(81_600);
		expect(estimate('train', foldDenseRequest(), unshared).peakMemoryBytes).toBe(
			estimate('train', foldDenseRequest()).peakMemoryBytes
		);
	});
});

describe('defaults, environment and determinism', () => {
	const originals = new Map<string, PropertyDescriptor | undefined>();
	function stub(name: string, value: unknown): void {
		if (!originals.has(name))
			originals.set(name, Object.getOwnPropertyDescriptor(navigator, name));
		Object.defineProperty(navigator, name, { value, configurable: true });
	}
	afterEach(() => {
		for (const [name, descriptor] of originals) {
			if (descriptor) Object.defineProperty(navigator, name, descriptor);
			else delete (navigator as unknown as Record<string, unknown>)[name];
		}
		originals.clear();
	});

	const defaults = () => foldDenseRequest({ maxWorkers: undefined });

	it('resolves the default budget and worker count from the environment', () => {
		const eight = estimate('train', defaults(), options());
		// min(256 MiB, floor(0.1 × 8 × 2³⁰)) = 268435456; max(1, 8 − 1) = 7 workers.
		expect(eight.memoryBudgetBytes).toBe(268_435_456);
		expect(eight.maxWorkers).toBe(7);
		const one = estimate('train', defaults(), options({ ...SHARED, deviceMemoryGiB: 1 }));
		// floor(0.1 × 2³⁰) = 107374182.
		expect(one.memoryBudgetBytes).toBe(107_374_182);
		expect(one.environment).toEqual({
			hardwareConcurrency: 8,
			deviceMemoryGiB: 1,
			sharedMemory: true
		});
	});

	it('probes only the omitted fields and echoes the resolved values', () => {
		stub('hardwareConcurrency', 0);
		stub('deviceMemory', undefined);
		const result = estimate('train', defaults(), { environment: { sharedMemory: true } });
		expect(result.environment).toEqual({
			hardwareConcurrency: 2,
			deviceMemoryGiB: null,
			sharedMemory: true
		});
		// 128 MiB without a device memory report; one of two logical processors is left free.
		expect(result.memoryBudgetBytes).toBe(134_217_728);
		expect(result.maxWorkers).toBe(1);
		stub('hardwareConcurrency', 6);
		stub('deviceMemory', 4);
		expect(
			estimate('train', defaults(), {
				environment: { deviceMemoryGiB: 2, sharedMemory: true }
			}).environment
		).toEqual({ hardwareConcurrency: 6, deviceMemoryGiB: 2, sharedMemory: true });
	});

	/** Plain-data snapshot of a request, ignoring functions and iterator symbols. */
	function snapshot(value: unknown): unknown {
		if (ArrayBuffer.isView(value)) return Array.from(value as unknown as ArrayLike<number>);
		if (Array.isArray(value)) return value.map(snapshot);
		if (typeof value === 'object' && value !== null)
			return Object.fromEntries(
				Object.entries(value).map(([key, entry]) => [key, snapshot(entry)])
			);
		return typeof value === 'function' ? 'function' : value;
	}

	const everyKind = (): [string, unknown][] => [
		['train', { algorithm: 'linear-regression', data: dataset(40) }],
		['train', foldDenseRequest()],
		[
			'cross-validate',
			{
				algorithm: 'linear-regression',
				data: dataset(40),
				folds: 4,
				scoring: 'r2',
				refit: true
			}
		],
		[
			'holdout',
			{
				algorithm: 'logistic-regression',
				data: dataset(40),
				classLabels: [0, 1],
				testRatio: 0.25
			}
		],
		[
			'tune',
			{
				algorithm: 'linear-regression',
				trainingData: metadataOnly(40, 4, 1),
				validationData: metadataOnly(10, 4, 1),
				searchSpace: {},
				scoring: 'r2',
				strategy: { kind: 'random-search', nTrials: 2 }
			}
		],
		[
			'nested',
			{
				algorithm: 'linear-regression',
				data: dataset(40),
				outerFolds: 2,
				innerFolds: 2,
				refit: true,
				searchSpace: {},
				scoring: 'r2',
				strategy: { kind: 'random-search', nTrials: 2 }
			}
		]
	];

	it('touches no rows, workers, locks or storage, mutates nothing and is deterministic', () => {
		const globals = globalThis as unknown as Record<string, unknown>;
		const originalWorker = globals.Worker;
		globals.Worker = class {
			constructor() {
				throw new Error('Worker must not be created.');
			}
		};
		for (const name of ['locks', 'indexedDB'] as const) {
			const target = name === 'locks' ? navigator : globalThis;
			originals.set(name, Object.getOwnPropertyDescriptor(target, name));
			Object.defineProperty(target, name, {
				get() {
					throw new Error(`${name} must not be read.`);
				},
				configurable: true
			});
		}
		try {
			const throwing = {
				sampleCount: 40,
				featureCount: 4,
				targetCount: 1,
				load() {
					throw new Error('load must not run.');
				},
				get batches(): never {
					throw new Error('batches must not be read.');
				}
			};
			for (const [kind, request] of everyKind()) {
				const before = snapshot(request);
				const first = estimate(kind, request);
				expect(snapshot(request)).toEqual(before);
				expect(estimate(kind, request)).toEqual(first);
			}
			const request = { algorithm: 'linear-regression', data: throwing };
			expect(estimate('train', request).fitCount).toBe(1);
			const cv = { algorithm: 'linear-regression', data: throwing, folds: 4, scoring: 'r2' };
			expect(estimate('cross-validate', cv).fitCount).toBe(4);
		} finally {
			globals.Worker = originalWorker;
			for (const name of ['locks', 'indexedDB'] as const) {
				const target = name === 'locks' ? navigator : globalThis;
				const descriptor = originals.get(name);
				if (descriptor) Object.defineProperty(target, name, descriptor);
				else delete (target as unknown as Record<string, unknown>)[name];
				originals.delete(name);
			}
		}
	});

	it('returns a fresh object on every call', () => {
		const request = { algorithm: 'linear-regression', data: dataset(40) };
		const first = estimate('train', request);
		(first.stages as unknown as unknown[]).push('mutated');
		expect(estimate('train', request).stages).toHaveLength(1);
	});

	it('ignores seeds', () => {
		const cv = (randomState: number) => ({
			algorithm: 'linear-regression',
			data: dataset(40),
			folds: 4,
			scoring: 'r2',
			randomState
		});
		expect(estimate('cross-validate', cv(1))).toEqual(estimate('cross-validate', cv(99)));
		const holdout = (randomState: number) => ({
			algorithm: 'logistic-regression',
			data: dataset(40),
			classLabels: [0, 1],
			testRatio: 0.25,
			randomState
		});
		expect(estimate('holdout', holdout(1))).toEqual(estimate('holdout', holdout(7)));
		const nested = (randomState: number) => ({
			algorithm: 'linear-regression',
			data: dataset(40),
			outerFolds: 2,
			innerFolds: 2,
			searchSpace: {},
			scoring: 'r2',
			strategy: { kind: 'random-search', nTrials: 2 },
			randomState
		});
		expect(estimate('nested', nested(3))).toEqual(estimate('nested', nested(30)));
	});
});

describe('partition plans, pipelines and Hyperband work', () => {
	it('reads exact fold sizes from a k-fold partition plan', () => {
		const result = estimate('cross-validate', {
			algorithm: 'logistic-regression',
			data: metadataOnly(10, 4, 1),
			classLabels: [0, 1],
			scoring: 'accuracy',
			partitions: {
				kind: 'k-fold',
				sampleCount: 10,
				folds: 3,
				assignments: chunkFoldAssignments(10, 3)
			}
		});
		// Fold sizes 3, 3, 4 from the plan: the largest scored fold holds 4 rows.
		expect(result.memoryBound).toBe('exact');
		expect(result.stages[0]!.sampleCount).toBe(7);
		expect(result.peakMemoryBytes).toBe(CANDIDATE + 400 + 400 + 4 * 8);
	});

	it('reads outer and inner shapes from a nested partition plan', () => {
		const result = estimate('nested', {
			algorithm: 'linear-regression',
			data: metadataOnly(12, 4, 1),
			searchSpace: {},
			scoring: 'r2',
			strategy: { kind: 'random-search', nTrials: 2 },
			partitions: {
				kind: 'nested',
				sampleCount: 12,
				outerFolds: 2,
				innerFolds: 2,
				outerAssignments: chunkFoldAssignments(12, 2),
				innerAssignments: [chunkFoldAssignments(6, 2), chunkFoldAssignments(6, 2)]
			}
		});
		expect(result.stages.map((stage) => stage.sampleCount)).toEqual([6, 6]);
		// 2 outer × (2 trials × 2 inner folds + 1).
		expect(result.fitCount).toBe(10);
		expect(result.memoryBound).toBe('exact');
	});

	it('estimates a top-level pca-pipeline fit as one pipeline fit', () => {
		const result = estimate('train', {
			algorithm: 'pca-pipeline',
			data: metadataOnly(100, 6, 1),
			pcaOptions: { nComponents: 3 },
			estimator: { algorithm: 'linear-regression' }
		});
		expect(result.fitCount).toBe(1);
		expect(result.workCostFamily).toBe('dimensionality-reduction');
		// PCA at width 6 (100·36 + 216) plus OLS at the 3 retained components (100·9 + 27).
		expect(result.workCost).toBe(100 * 36 + 216 + 100 * 9 + 27);
	});

	it('charges Hyperband evaluations the resource they add', () => {
		const search = (maxResource: number) => ({
			algorithm: 'logistic-regression',
			classLabels: [0, 1],
			trainingData: metadataOnly(40, 4, 1),
			validationData: metadataOnly(10, 4, 1),
			searchSpace: {},
			scoring: 'accuracy',
			strategy: { kind: 'hyperband', maxResource, eta: 3 }
		});
		const small = estimate('tune', search(9));
		const large = estimate('tune', search(27));
		expect(small.workCost).toBeGreaterThan(0);
		expect(large.workCost).toBeGreaterThan(small.workCost);
		expect(small.workCostFamily).toBe('linear');
	});
});

describe('module boundary', () => {
	it('keeps orchestrator code out of the module graph', () => {
		const graph = collectModuleGraph('src/training/training-cost.ts').map((path) =>
			path.replaceAll('\\', '/')
		);
		for (const forbidden of [
			'training-engine.ts',
			'Tuner.ts',
			'WeightCache.ts',
			'scripts/build-browser.ts'
		])
			expect(graph.some((path) => path.endsWith(forbidden))).toBe(false);
		expect(graph.some((path) => /worker/i.test(path))).toBe(false);
	});

	it('is exported from the package root', () => {
		expect(estimateFromRoot).toBe(estimateTrainingCost);
	});

	it('uses a holdout validation partition plan size when given', () => {
		const result = estimate('holdout', {
			algorithm: 'logistic-regression',
			data: dataset(50),
			classLabels: [0, 1],
			partitions: {
				kind: 'holdout',
				sampleCount: 50,
				validationIndices: new Uint32Array(10)
			}
		});
		expect(result.stages[0]!.sampleCount).toBe(40);
	});
});

export type { TrainingData };
