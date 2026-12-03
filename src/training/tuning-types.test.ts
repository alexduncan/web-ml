import { test, expect } from 'bun:test';
import ts from 'typescript';
import { createTrainingClient } from './training-client';
import { evaluateClassifier, evaluateRegressor } from './model-evaluation';
import type { PCAPipeline } from '../models/dimensionality-reduction';
import type {
	LinearRegression,
	LogisticRegression,
	LogisticRegressionOptions
} from '../models/linear';
import { createTuner } from './TuningClient';
import { nestedCrossValidate } from './cross-validation';
import type {
	ClassificationScoring,
	NestedCVFoldResult,
	NestedCVScoring
} from './cross-validation';
import type { CrossValidationFoldResult, CrossValidationRefit } from './cross-validate';
import { hydrateTrainingResult } from './hydrate';
import {
	FittedTabularPreprocessor,
	type FittedTabularPreprocessorState,
	type TabularPreprocessingOptions
} from './tabular-preprocessing';
import type { SVC } from '../models/support-vector-machines';
import type {
	BaseTrainingAlgorithm,
	CompletedTrainingState,
	FittedTrainingResult,
	LinearRegressionTrainingResult,
	PortableModelTrainingResult,
	SupportVectorClassifierTrainingResult,
	SupportVectorRegressorTrainingResult,
	TrainingAlgorithm,
	TrainingClient,
	TrainingData,
	TrainingRequest,
	TrainingRequestFor,
	TrainingResult,
	TrainingRun,
	TrainingRunResultFor,
	TuningResult,
	TuningSearchSpace
} from './types';

const numeric = { kind: 'log-uniform', min: 1e-4, max: 10 } as const;
function scorerTypeAssertions(
	classification: ClassificationScoring,
	nested: NestedCVScoring<'decision-tree-classifier'>
) {
	const fromClassification: NestedCVScoring<'decision-tree-classifier'> = classification;
	const fromNested: ClassificationScoring = nested;
	const alias: NestedCVScoring<'decision-tree-classifier'> = 'balanced-accuracy';
	// @ts-expect-error regression scorers are not classifier scorers
	const invalid: NestedCVScoring<'decision-tree-classifier'> = 'r2';
	void [fromClassification, fromNested, alias, invalid];
}
void scorerTypeAssertions;
const categorical = { kind: 'categorical', values: ['scale', 'auto', 0.1] } as const;
const svc: TuningSearchSpace<'support-vector-classifier'> = { gamma: numeric };
const svcCategorical: TuningSearchSpace<'support-vector-classifier'> = { gamma: categorical };
const svr: TuningSearchSpace<'support-vector-regressor'> = { gamma: numeric };
const svrCategorical: TuningSearchSpace<'support-vector-regressor'> = { gamma: categorical };
const invalidKernel: TuningSearchSpace<'support-vector-classifier'> = {
	// @ts-expect-error kernels cannot use numeric domains
	kernel: { kind: 'uniform', min: 0, max: 1 }
};
// @ts-expect-error string-only solver cannot use numeric domains
const invalidSolver: TuningSearchSpace<'logistic-regression'> = { solver: numeric };

function typeAssertions(data: TrainingData, wide: TrainingRequest, client: TrainingClient) {
	const run = createTrainingClient().train({
		algorithm: 'hyperparameter-tuning',
		targetAlgorithm: 'logistic-regression',
		data,
		trainingSampleCount: 2,
		validationSampleCount: 2,
		searchSpace: {},
		scoring: 'accuracy',
		strategy: { kind: 'random-search', nTrials: 1 }
	});
	const promise: Promise<TuningResult<'logistic-regression'>> = run.result;
	void promise.then((result) => {
		const model: LogisticRegression = result.bestModel;
		const params: Readonly<LogisticRegressionOptions> = result.bestParams;
		// @ts-expect-error logistic model is not SVC
		const invalid: SVC = result.bestModel;
		void [model, params, invalid];
	});
	client.train(wide);
	const ordinary: TrainingRun<'linear-regression'> = client.train({
		algorithm: 'linear-regression',
		data
	});
	void ordinary.result.then(({ model }) => evaluateRegressor(model, [[0]], [0]));
	const classifier = client.train({
		algorithm: 'logistic-regression',
		classLabels: [0, 1],
		data
	});
	void classifier.result.then(({ model }) => evaluateClassifier(model, [[0]], [0]));
	const pipeline = client.train({
		algorithm: 'pca-pipeline',
		estimator: { algorithm: 'linear-regression' },
		data
	});
	void pipeline.result.then(({ model }) => {
		const fitted: PCAPipeline = model;
		evaluateRegressor(fitted, [[0]], [0]);
	});
	const union: TrainingRun<'linear-regression' | 'hyperparameter-tuning'> = client.train(
		wide as TrainingRequestFor<'linear-regression' | 'hyperparameter-tuning'>
	);
	void union.result.then((result) => {
		if ('model' in result) evaluateRegressor(result.model, [[0]], [0]);
		else result.bestModel;
	});
	void ordinary;
}
function generic<A extends TrainingAlgorithm>(
	client: TrainingClient,
	request: TrainingRequestFor<A>
): TrainingRun<A> {
	const run = client.train(request);
	const result: Promise<TrainingRunResultFor<A>> = run.result;
	void result;
	return run;
}
function structural(
	train: TrainingClient['train'],
	checkTrainingState: TrainingClient['checkTrainingState']
): TrainingClient {
	return { train, checkTrainingState };
}
function legacy(
	train: <A extends TrainingAlgorithm>(request: TrainingRequestFor<A>) => TrainingRun<A>,
	checkTrainingState: TrainingClient['checkTrainingState']
) {
	// @ts-expect-error legacy signature does not preserve the tuning target
	const client: TrainingClient = { train, checkTrainingState };
	return client;
}

/** The preprocessing schema belongs to the outermost request only. */
function preprocessingPlacement(
	client: TrainingClient,
	data: TrainingData,
	schema: TabularPreprocessingOptions
) {
	const embedded = {
		algorithm: 'linear-regression',
		preprocessing: schema
	} as const;
	client.train({
		algorithm: 'pca-pipeline',
		preprocessing: schema,
		estimator: { algorithm: 'linear-regression' },
		data
	});
	// @ts-expect-error a literal schema inside the embedded estimator is rejected
	client.train({
		algorithm: 'pca-pipeline',
		estimator: {
			algorithm: 'linear-regression',
			preprocessing: schema
		},
		data
	});
	// @ts-expect-error a pre-typed variable carrying a second schema is rejected
	client.train({
		algorithm: 'pca-pipeline',
		estimator: embedded,
		data
	});
	client.train({
		algorithm: 'hyperparameter-tuning',
		targetAlgorithm: 'pca-pipeline',
		// @ts-expect-error direct tuning rejects an embedded schema
		pipelineEstimator: embedded,
		data,
		trainingSampleCount: 2,
		validationSampleCount: 2,
		searchSpace: {},
		scoring: 'r2',
		strategy: { kind: 'random-search', nTrials: 1 }
	});
	client.train({
		algorithm: 'hyperparameter-tuning',
		targetAlgorithm: 'pca-pipeline',
		pipelineEstimator: {
			algorithm: 'linear-regression',
			// @ts-expect-error a literal schema in direct tuning's embedded estimator is rejected
			preprocessing: schema
		},
		data,
		trainingSampleCount: 2,
		validationSampleCount: 2,
		searchSpace: {},
		scoring: 'r2',
		strategy: { kind: 'random-search', nTrials: 1 }
	});
	createTuner().search({
		algorithm: 'pca-pipeline',
		// @ts-expect-error the facade rejects an embedded schema
		pipelineEstimator: embedded,
		trainingData: data,
		validationData: data,
		searchSpace: {},
		scoring: 'r2',
		strategy: { kind: 'random-search', nTrials: 1 }
	});
	createTuner().search({
		algorithm: 'pca-pipeline',
		pipelineEstimator: {
			algorithm: 'linear-regression',
			// @ts-expect-error a literal schema in the facade's embedded estimator is rejected
			preprocessing: schema
		},
		trainingData: data,
		validationData: data,
		searchSpace: {},
		scoring: 'r2',
		strategy: { kind: 'random-search', nTrials: 1 }
	});
	nestedCrossValidate({
		algorithm: 'pca-pipeline',
		// @ts-expect-error nested cross-validation rejects an embedded schema
		pipelineEstimator: embedded,
		features: new Float64Array(0),
		targets: new Float64Array(0),
		sampleCount: 0,
		featureCount: 1,
		targetCount: 1,
		outerFolds: 2,
		innerFolds: 2,
		searchSpace: {},
		scoring: 'r2',
		strategy: { kind: 'random-search', nTrials: 1 }
	});
	nestedCrossValidate({
		algorithm: 'pca-pipeline',
		pipelineEstimator: {
			algorithm: 'linear-regression',
			// @ts-expect-error a literal schema in nested cross-validation's estimator is rejected
			preprocessing: schema
		},
		features: new Float64Array(0),
		targets: new Float64Array(0),
		sampleCount: 0,
		featureCount: 1,
		targetCount: 1,
		outerFolds: 2,
		innerFolds: 2,
		searchSpace: {},
		scoring: 'r2',
		strategy: { kind: 'random-search', nTrials: 1 }
	});
}

/** The portable state and hydrated pair are optional and strictly typed. */
async function preprocessingResults(
	client: TrainingClient,
	data: TrainingData,
	result: TrainingResult,
	fitted: FittedTrainingResult,
	cached: false | CompletedTrainingState | { readonly status: 'incomplete' }
) {
	const state: FittedTabularPreprocessorState | undefined = fitted.preprocessorState;
	const linear: LinearRegressionTrainingResult = {
		algorithm: 'linear-regression',
		coefficients: { data: new Float64Array(0), shape: [0] },
		intercept: 0,
		history: [],
		iterations: 0,
		preprocessorState: state
	};
	// Every variant exposes the field after narrowing by `algorithm`, with no assertion.
	let svcResult: FittedTabularPreprocessorState | undefined;
	let svrResult: FittedTabularPreprocessorState | undefined;
	let portable: FittedTabularPreprocessorState | undefined;
	let others: FittedTabularPreprocessorState | undefined;
	switch (fitted.algorithm) {
		case 'support-vector-classifier':
			svcResult = fitted.preprocessorState;
			break;
		case 'support-vector-regressor':
			svrResult = fitted.preprocessorState;
			break;
		case 'polynomial-regression':
		case 'decision-tree-classifier':
		case 'decision-tree-regressor':
		case 'k-neighbors-classifier':
		case 'k-neighbors-regressor':
		case 'gaussian-nb':
		case 'multinomial-nb':
		case 'bernoulli-nb':
			portable = fitted.preprocessorState;
			break;
		case 'linear-regression':
		case 'logistic-regression':
		case 'mlp-regressor':
		case 'mlp-classifier':
		case 'k-means':
		case 'pca':
		case 'pca-pipeline':
			others = fitted.preprocessorState;
			break;
		default: {
			const exhaustive: never = fitted;
			void exhaustive;
		}
	}
	// A presence guard narrows the optional snapshot before restoring it.
	const guarded: FittedTabularPreprocessor | undefined =
		state === undefined ? undefined : FittedTabularPreprocessor.fromJSON(state);
	// @ts-expect-error an optional snapshot cannot be passed where a transformer is required
	const unguarded: FittedTabularPreprocessor = state;
	const narrowed =
		result.algorithm === 'hyperparameter-tuning'
			? result.bestResult.preprocessorState
			: result.preprocessorState;
	const badState: FittedTabularPreprocessorState = {
		// @ts-expect-error only versions 1 and 2 exist
		version: 3,
		standardize: false,
		columns: []
	};
	const run = await client.train({ algorithm: 'linear-regression', data }).result;
	const preprocessor: FittedTabularPreprocessor | undefined = run.preprocessor;
	const names: readonly string[] | undefined = run.featureNamesOut;
	if (cached !== false && cached.status === 'completed') {
		const restored: FittedTabularPreprocessor | undefined = cached.preprocessor;
		const mapping: readonly string[] | undefined = cached.featureNamesOut;
		void [restored, mapping];
	}
	const model: LinearRegression = await hydrateTrainingResult(
		{ algorithm: 'linear-regression', data },
		linear
	);
	void [
		svcResult,
		svrResult,
		portable,
		others,
		guarded,
		unguarded,
		narrowed,
		badState,
		preprocessor,
		names,
		model
	];
}
/** Both tuning entry points type the optional transformer pair and the target-specific winner. */
async function tuningPreprocessingResults(
	client: TrainingClient,
	data: TrainingData,
	schema: TabularPreprocessingOptions
) {
	const direct = await client.train({
		algorithm: 'hyperparameter-tuning',
		targetAlgorithm: 'logistic-regression',
		classLabels: [0, 1],
		preprocessing: schema,
		data,
		trainingSampleCount: 2,
		validationSampleCount: 2,
		searchSpace: {},
		scoring: 'accuracy',
		strategy: { kind: 'random-search', nTrials: 1 }
	}).result;
	const directPair: TuningResult<'logistic-regression'> = direct;
	const directModel: LogisticRegression = direct.bestModel;
	const directTransformer: FittedTabularPreprocessor | undefined = direct.preprocessor;
	const directNames: readonly string[] | undefined = direct.featureNamesOut;
	// @ts-expect-error the winner is a logistic model, not a linear one
	const wrongDirect: LinearRegression = direct.bestModel;
	const facade = await createTuner().search({
		algorithm: 'linear-regression',
		preprocessing: schema,
		trainingData: data,
		validationData: data,
		searchSpace: {},
		scoring: 'r2',
		strategy: { kind: 'random-search', nTrials: 1 }
	}).result;
	const facadePair: TuningResult<'linear-regression'> = facade;
	const facadeModel: LinearRegression = facade.bestModel;
	const facadeTransformer: FittedTabularPreprocessor | undefined = facade.preprocessor;
	const facadeNames: readonly string[] | undefined = facade.featureNamesOut;
	// @ts-expect-error the winner is a linear model, not a logistic one
	const wrongFacade: LogisticRegression = facade.bestModel;
	if (facade.preprocessor !== undefined) {
		const rows: readonly string[] = facade.preprocessor.featureNamesOut;
		void rows;
	}
	void [
		directPair,
		directModel,
		directTransformer,
		directNames,
		wrongDirect,
		facadePair,
		facadeModel,
		facadeTransformer,
		facadeNames,
		wrongFacade
	];
}

/** Both cross-validation APIs expose optional, strictly typed mappings. */
function crossValidationMappings(
	fixedFold: CrossValidationFoldResult,
	nestedFold: NestedCVFoldResult<'logistic-regression'>,
	refit: CrossValidationRefit<'logistic-regression'>
) {
	const fixed: readonly string[] | undefined = fixedFold.featureNamesOut;
	const nested: readonly string[] | undefined = nestedFold.featureNamesOut;
	const transformer: FittedTabularPreprocessor | undefined = refit.preprocessor;
	const names: readonly string[] | undefined = refit.featureNamesOut;
	const model: LogisticRegression = refit.model;
	const indices: Uint32Array = nestedFold.validationIndices;
	void [fixed, nested, transformer, names, model, indices];
}
void [
	typeAssertions,
	generic,
	structural,
	legacy,
	preprocessingPlacement,
	preprocessingResults,
	tuningPreprocessingResults,
	crossValidationMappings
];
test('tuning domain fixtures', () => {
	expect([svc, svcCategorical, svr, svrCategorical, invalidKernel, invalidSolver]).toHaveLength(
		6
	);
});

test('type assertions compile with the installed TypeScript compiler', () => {
	const config = ts.readConfigFile('tsconfig.test.json', ts.sys.readFile);
	if (config.error)
		throw new Error(ts.flattenDiagnosticMessageText(config.error.messageText, '\n'));
	const parsed = ts.parseJsonConfigFileContent(config.config, ts.sys, '.');
	const program = ts.createProgram(['src/training/tuning-types.test.ts'], parsed.options);
	const diagnostics = ts.getPreEmitDiagnostics(program);
	expect(
		ts.formatDiagnosticsWithColorAndContext(diagnostics, {
			getCurrentDirectory: ts.sys.getCurrentDirectory,
			getCanonicalFileName: (name) => name,
			getNewLine: () => '\n'
		})
	).toBe('');
}, 15_000);
