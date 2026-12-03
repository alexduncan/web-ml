import { expect, test } from 'bun:test';
import ts from 'typescript';
import {
	crossValidate,
	createTrainingClient,
	createTuner,
	estimateTrainingCost,
	holdoutValidate,
	nestedCrossValidate,
	type CrossValidationCostEstimateInput,
	type CrossValidationRequest,
	type DatasetProvider,
	type HoldoutCostEstimateInput,
	type HoldoutValidationRequest,
	type NestedCVAlgorithm,
	type NestedCostEstimateInput,
	type NestedCrossValidationRequest,
	type TrainCostEstimateInput,
	type TrainingAlgorithm,
	type TrainingCostEstimate,
	type TrainingCostEstimateInput,
	type TrainingCostEstimateOptions,
	type TrainingCostStage,
	type TrainingData,
	type TrainingRequest,
	type TunerSearchRequest,
	type TuningCostEstimateInput
} from '../../index';

/**
 * Compile-time contract of `estimateTrainingCost`. `bun run typecheck` excludes test files, so the
 * last test compiles this file through the TypeScript compiler API. Every `@ts-expect-error` line
 * is a real error (TS2578 reports an unused marker).
 */

type TuningAlgorithm = Exclude<TrainingAlgorithm, 'hyperparameter-tuning'>;

const trainingData: TrainingData = {
	sampleCount: 10,
	featureCount: 2,
	targetCount: 1,
	batches: {
		async *[Symbol.asyncIterator]() {
			yield* [];
		}
	}
};
const provider: DatasetProvider = {
	sampleCount: 10,
	featureCount: 2,
	targetCount: 1,
	async load() {}
};

declare const wideCrossValidation: CrossValidationRequest;
declare const wideHoldout: HoldoutValidationRequest;
declare const wideTuning: TunerSearchRequest<TuningAlgorithm>;
declare const wideNested: NestedCrossValidationRequest<NestedCVAlgorithm>;
declare const wideTrain: TrainingRequest;
declare const union: TrainingCostEstimateInput;
declare const members: [
	TrainCostEstimateInput,
	CrossValidationCostEstimateInput,
	HoldoutCostEstimateInput,
	TuningCostEstimateInput,
	NestedCostEstimateInput
];

// (a) A literal request for one algorithm per kind.
function estimateEveryKind() {
	const trainLiteral = estimateTrainingCost({
		kind: 'train',
		request: { algorithm: 'linear-regression', data: provider }
	});
	const trainPipelineLiteral = estimateTrainingCost({
		kind: 'train',
		request: {
			algorithm: 'pca-pipeline',
			data: provider,
			estimator: { algorithm: 'linear-regression' }
		}
	});
	const crossValidateLiteral = estimateTrainingCost(
		{
			kind: 'cross-validate',
			request: {
				algorithm: 'logistic-regression',
				data: provider,
				folds: 3,
				scoring: 'accuracy',
				classLabels: [0, 1]
			}
		},
		{ classCounts: [5, 5], environment: { hardwareConcurrency: 4, sharedMemory: true } }
	);
	const holdoutLiteral = estimateTrainingCost({
		kind: 'holdout',
		request: {
			algorithm: 'logistic-regression',
			data: provider,
			testRatio: 0.3,
			classLabels: [0, 1]
		}
	});
	const tuneLiteral = estimateTrainingCost({
		kind: 'tune',
		request: {
			algorithm: 'linear-regression',
			trainingData,
			validationData: trainingData,
			searchSpace: {},
			scoring: 'r2',
			strategy: { kind: 'random-search', nTrials: 2 }
		}
	});
	const nestedLiteral = estimateTrainingCost({
		kind: 'nested',
		request: {
			algorithm: 'linear-regression',
			data: provider,
			outerFolds: 2,
			innerFolds: 2,
			searchSpace: {},
			scoring: 'r2',
			strategy: { kind: 'random-search', nTrials: 2 }
		}
	});

	// (b) A variable typed with each entry point's widest instantiation.
	const widest = [
		estimateTrainingCost({ kind: 'cross-validate', request: wideCrossValidation }),
		estimateTrainingCost({ kind: 'holdout', request: wideHoldout }),
		estimateTrainingCost({ kind: 'tune', request: wideTuning }),
		estimateTrainingCost({ kind: 'nested', request: wideNested }),
		estimateTrainingCost({ kind: 'train', request: wideTrain })
	];

	// (c) A widened union value, and each per-kind member with its constraint as the default.
	const fromUnion = estimateTrainingCost(union);
	const fromMembers = members.map((member) => estimateTrainingCost(member));
	return [
		trainLiteral,
		trainPipelineLiteral,
		crossValidateLiteral,
		holdoutLiteral,
		tuneLiteral,
		nestedLiteral,
		widest,
		fromUnion,
		fromMembers
	];
}

// The same request values reach the entry points (declared, never called) so the signatures
// cannot drift apart.
async function entryPointsAcceptTheSameRequests(): Promise<void> {
	createTrainingClient().train(wideTrain);
	crossValidate(wideCrossValidation);
	holdoutValidate(wideHoldout);
	createTuner().search(wideTuning);
	nestedCrossValidate(wideNested);
}

// Result shape.
function resultShape(
	estimate: TrainingCostEstimate,
	stage: TrainingCostStage,
	options: TrainingCostEstimateOptions
): void {
	const fits: number = estimate.fitCount;
	const bound: 'exact' | 'upper-bound' = estimate.memoryBound;
	const basis: 'budget-check' | 'advisory' = estimate.memoryBasis;
	const budget: number | null = estimate.memoryBudgetBytes;
	const workers: number | null = estimate.maxWorkers;
	const memory: number | null = estimate.environment.deviceMemoryGiB;
	const kind: 'fit' | 'folds' | 'search' | 'refit' | 'refit-search' = stage.kind;
	const outer: number | undefined = stage.outerFold;
	const counts: readonly number[] | undefined = options.classCounts;
	void [fits, bound, basis, budget, workers, memory, kind, outer, counts];
}

// Negative cases: each line carries exactly one real error.
function negatives(): void {
	// prettier-ignore
	// @ts-expect-error a holdout run takes a classifier request
	estimateTrainingCost({ kind: 'holdout', request: { algorithm: 'linear-regression', data: provider, testRatio: 0.3 } });
	// prettier-ignore
	// @ts-expect-error cross-validation excludes pca-pipeline
	estimateTrainingCost({ kind: 'cross-validate', request: { algorithm: 'pca-pipeline', data: provider, folds: 3, scoring: 'r2' } });
	// @ts-expect-error unknown entry point
	estimateTrainingCost({ kind: 'predict', request: wideTrain });
}

void [estimateEveryKind, entryPointsAcceptTheSameRequests, resultShape, negatives];

test('the root exports estimateTrainingCost', () => {
	expect(typeof estimateTrainingCost).toBe('function');
});

test('type assertions compile with the installed TypeScript compiler', () => {
	const config = ts.readConfigFile('tsconfig.test.json', ts.sys.readFile);
	if (config.error)
		throw new Error(ts.flattenDiagnosticMessageText(config.error.messageText, '\n'));
	const parsed = ts.parseJsonConfigFileContent(config.config, ts.sys, '.');
	const program = ts.createProgram(['src/training/training-cost-types.test.ts'], parsed.options);
	const diagnostics = ts.getPreEmitDiagnostics(program);
	expect(
		ts.formatDiagnosticsWithColorAndContext(diagnostics, {
			getCurrentDirectory: ts.sys.getCurrentDirectory,
			getCanonicalFileName: (name) => name,
			getNewLine: () => '\n'
		})
	).toBe('');
}, 30_000);
