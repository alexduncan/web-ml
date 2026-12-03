import { MODEL_WASM_MODULES } from '../src/training/model-backends';
import { assertModelSpecificationsPackage } from './model-specifications-package';
import ts from 'typescript';
import { compileGuideExamples } from './public-guide-examples';

const manifest = await Bun.file('package.json').json();

const modelSpecificationIndex = await Bun.file(
	'specification/public-api/model-specifications/index.json'
).json();
const modelSpecificationDocuments = await Promise.all(
	modelSpecificationIndex.models.map(async ({ id }: { id: string }) =>
		Bun.file(`specification/public-api/model-specifications/models/${id}.json`).json()
	)
);
const metadataDocumentPaths = modelSpecificationDocuments.flatMap(
	(model: { documentation: Record<string, string> }) => Object.values(model.documentation)
);
const availableModelSpecificationFiles = new Set<string>([
	'specification/public-api/model-specifications/index.json',
	'specification/public-api/model-specifications/schema.json',
	'specification/public-api/models.md',
	'specification/public-api/hyperparameters.md',
	'specification/public-api/metrics.md',
	'user-guide/model-specifications.md',
	...modelSpecificationIndex.models.map(
		({ id }: { id: string }) =>
			`specification/public-api/model-specifications/models/${id}.json`
	),
	...(
		await Promise.all(
			metadataDocumentPaths.map(async (path) =>
				(await Bun.file(path).exists()) ? path : null
			)
		)
	).filter((path): path is string => path !== null)
]);
assertModelSpecificationsPackage(
	manifest,
	modelSpecificationDocuments,
	availableModelSpecificationFiles
);

if (manifest.dependencies?.['numpy-ts'])
	throw new Error('numpy-ts must not be a production dependency of web-ml.');
if (!manifest.devDependencies?.['numpy-ts'])
	throw new Error('numpy-ts must remain available as a development dependency.');

const requiredDeclarations = {
	'src/metrics/classification.d.ts': ['balancedAccuracyScore'],
	'index.d.ts': [
		"export * from './src/training'",
		"export * from './src/metrics'",
		"export * from './src/inspection'"
	],
	'src/inspection/feature-contributions.d.ts': [
		'featureContributions',
		'FeatureContributions',
		'ContributionModel'
	],
	'src/inspection/permutation-importance.d.ts': [
		'permutationImportance',
		'PermutationImportanceScoring',
		'PermutationImportanceData',
		'PermutationImportanceOptions',
		'PermutationImportanceResult'
	],
	'src/models/trees/decision-tree-classifier.d.ts': [
		'DecisionTreeStructure',
		'DecisionTreePath',
		'tree_',
		'nLeaves_',
		'featureImportances_',
		'weightedNodeSamples',
		'weightedClassCounts',
		'categorical',
		'leftCategoriesIndptr',
		'leftCategories',
		'categoricalFeatures_',
		'costComplexityPruningPath',
		'apply',
		'decisionPath'
	],
	'src/models/trees/decision-tree-regressor.d.ts': [
		'nLeaves_',
		'costComplexityPruningPath',
		'categoricalFeatures_'
	],
	'src/models/trees/types.d.ts': [
		'ccpAlpha',
		'maxLeafNodes',
		'classWeight',
		'categoricalFeatures',
		'CostComplexityPruningPath'
	],
	'src/models/bayesian/gaussian-nb.d.ts': [
		'predictJointLogProba',
		'predictLogProba',
		'unsupportedRows'
	],
	'src/models/bayesian/multinomial-nb.d.ts': [
		'classLogPrior_',
		'predictJointLogProba',
		'predictLogProba',
		'unsupportedRows'
	],
	'src/models/bayesian/bernoulli-nb.d.ts': [
		'classLogPrior_',
		'featureLogProb_',
		'predictJointLogProba',
		'predictLogProba',
		'unsupportedRows'
	],
	'src/models/linear/logistic-regression.d.ts': ['decisionFunction'],
	'src/models/neural-networks/_base.d.ts': [
		'validationFraction',
		'validationLossCurve_',
		'bestEpoch_',
		'MLPStopReason',
		'earlyStopping',
		'restoreBestWeights',
		'stopReason_'
	],
	'src/training/index.d.ts': [
		"export type * from './types'",
		'diagnoseDataset',
		'DatasetDiagnostics',
		'DatasetDiagnosticsRequest',
		'DatasetDiagnosticsOptions',
		'DatasetDiagnosticsModel',
		'DatasetDiagnosticsThresholds',
		'DatasetDiagnosticsLimits',
		'DatasetColumnSummary',
		'NumericColumnSummary',
		'CategoricalColumnSummary',
		'DatetimeColumnSummary',
		'DatasetCorrelation',
		'DatasetVarianceInflation',
		'DatasetExcludedColumn',
		'DatasetDimensionality',
		'DatasetClassBalance',
		'DatasetFinding',
		'DatasetFindingCode',
		'InputScaleSensitivity',
		'estimateTrainingCost',
		'TrainingCostEstimateInput',
		'TrainCostEstimateInput',
		'CrossValidationCostEstimateInput',
		'HoldoutCostEstimateInput',
		'TuningCostEstimateInput',
		'NestedCostEstimateInput',
		'TrainingCostEstimateOptions',
		'TrainingCostEstimate',
		'TrainingCostStage',
		'crossValidate',
		'holdoutValidate',
		'HoldoutValidationRequest',
		'HoldoutValidationFit',
		'HoldoutValidationResult',
		'ClassifierEvaluationResult',
		'PartitionedClassifierEvaluationOptions',
		'diagnoseModel',
		'evaluateClassifier',
		'evaluateRegressor',
		'nestedCrossValidate',
		'NestedCVScoring',
		'ClassificationScoring',
		'RegressionScoring',
		'NestedCrossValidationMetrics',
		'NestedCVRefitResult',
		'FittedModelContext',
		'FittedModelHook',
		'FittedModelPreprocessingContext',
		'DiagnoseModelOptions',
		'DiagnoseClassifierOptions',
		'CrossValidationAlgorithm',
		'CrossValidationScoring',
		'CrossValidationMetrics',
		'CrossValidationDiagnostics',
		'CrossValidationRequest',
		'CrossValidationFoldResult',
		'CrossValidationRefit',
		'CrossValidationResult',
		'CrossValidationEvent',
		'CrossValidationRun',
		'stratifiedTrainTestSplit',
		'StratifiedTrainTestSplit',
		'checkStratifiedPartition',
		'StratifiedPartitionRequest',
		'StratifiedPartitionIssueCode',
		'StratifiedPartitionIssue',
		'StratifiedPartitionLimits',
		'StratifiedPartitionFeasibility',
		'encodeTabularFeatures',
		'FittedTabularPreprocessor',
		'FittedTabularPreprocessorState',
		'TabularColumn',
		'TabularColumnInput',
		'TabularPreprocessingOptions',
		'TabularRows'
	],
	'src/training/types.d.ts': [
		'TuningTrainingRun',
		'TuningScoring',
		'ThresholdTuningScoring',
		'FittedRun',
		'TrainingRunResultFor',
		'preprocessorState',
		'featureNamesOut',
		"'callback-failed'"
	],
	'src/metrics/index.d.ts': [
		'classificationDiagnostics',
		'regressionDiagnostics',
		'MAX_DIAGNOSTIC_CLASSES',
		'ClassificationDiagnostics',
		'RegressionDiagnostics',
		'ModelDiagnostics',
		'evaluateClassification',
		'evaluateRegression',
		'rocAucScore',
		'averagePrecisionScore',
		"export * from './model-comparison'"
	],
	'src/metrics/model-comparison.d.ts': [
		'bayesianCorrelatedTTest',
		'correctedResampledTTest',
		'BayesianCorrelatedTTestOptions',
		'BayesianCorrelatedTTestResult',
		'CorrectedResampledTTestOptions',
		'CorrectedResampledTTestResult',
		'TTestAlternative'
	],
	'src/metrics/classification-curves.d.ts': [
		'rocCurve',
		'precisionRecallCurve',
		'oneVsRestCurves',
		'calibrationCurve',
		'confusionMatrix',
		'binaryThresholdSweep',
		'BinaryCurveOptions',
		'CalibrationCurveOptions',
		'CurveUnavailable',
		'RocCurveResult',
		'PrecisionRecallCurveResult',
		'OneVsRestClassCurves',
		'CalibrationCurveResult',
		'BinaryThresholdSweepResult'
	],
	'src/metrics/types.d.ts': [
		'MetricValue',
		'MetricUnavailableReason',
		'ClassificationMetrics',
		'BinaryClassificationMetrics',
		'MulticlassClassificationMetrics',
		'MultiLabelClassificationMetrics',
		'RegressionMetrics',
		'ClassifierEvaluationOptions'
	]
};
for (const [path, entries] of Object.entries(requiredDeclarations)) {
	const source = await Bun.file(`dist/${path}`).text();
	for (const entry of entries) {
		if (!source.includes(entry))
			throw new Error(`Published declaration ${path} is missing ${entry}.`);
	}
}

const internalDeclarations = [
	'INPUT_SCALE_SENSITIVITY',
	'resolveInputScaleSensitivity',
	'resolveDatasetDiagnosticsRequest',
	'runDatasetDiagnostics',
	'computeDatasetDiagnostics',
	'diagnosticsRequestMetadata',
	'CROSS_VALIDATION_ALGORITHMS',
	'NESTED_CV_ALGORITHMS',
	'PCA_PIPELINE_ESTIMATOR_ALGORITHMS',
	'HOLDOUT_ALGORITHMS',
	'studentTCdf',
	'createFoldAssignments',
	'fitTabularPreprocessor',
	'assertTabularOptions',
	'assertNoEmbeddedPreprocessing',
	'validateTabularColumns',
	'transformCoded',
	'assertOriginalClassOptions',
	'assertClassWeight',
	'observedClassAxis',
	'indicesForFold',
	'indexedTrainingData',
	'resolveClassLabels',
	'isClassifier',
	'classificationMetrics',
	'regressionMetrics',
	'averageNestedMetrics',
	'NestedCVEventStream',
	'CrossValidationEventStream',
	'classificationDiagnosticsFromIndices',
	'disposeHydratedResult',
	'SCORER_DEFINITIONS',
	'selectSingleLabelScore',
	'createClassificationExtraction',
	'createRegressionExtraction',
	'evaluateClassificationInternal',
	'evaluateRegressionInternal',
	'resolveTuningMultiLabel',
	'validateMultiLabelAssignments',
	'createMultiLabelFoldAssignments',
	'pooledOuterMetrics',
	'foldCountIssue',
	'firstClassBelow',
	'firstOuterTrainingShortfall',
	'isValidTestRatio',
	'holdoutQuotaBounds',
	'additiveScoreTerms',
	'nodeImpurity',
	'splitMlpValidationRows',
	'logClassPriors',
	'normaliseLogPriors',
	'logPosteriorRow',
	'predictedClassIndex',
	'classPriorProblem',
	'resolveClassPrior',
	'effectivePriorOption'
];
const declarationPattern = /^\s*import\s+[^;\n]*?\s+from\s*['"]numpy-ts(?:\/[^'"]*)?['"]/m;
for await (const path of new Bun.Glob('**/*.d.ts').scan({ cwd: 'dist' })) {
	const source = await Bun.file(`dist/${path}`).text();
	if (declarationPattern.test(source))
		throw new Error(`Published declaration ${path} depends on numpy-ts.`);
	for (const name of internalDeclarations) {
		if (source.includes(name))
			throw new Error(`Published declaration ${path} exposes ${name}.`);
	}
}
const declarationProgram = ts.createProgram(['dist/index.d.ts'], {
	noEmit: true,
	strict: true,
	skipLibCheck: false,
	target: ts.ScriptTarget.ESNext,
	module: ts.ModuleKind.ESNext,
	moduleResolution: ts.ModuleResolutionKind.Bundler,
	lib: ['lib.esnext.d.ts', 'lib.dom.d.ts', 'lib.dom.iterable.d.ts'],
	types: []
});
const declarationDiagnostics = ts.getPreEmitDiagnostics(declarationProgram);
if (declarationDiagnostics.length)
	throw new Error(
		`Published declarations do not resolve:\n${ts.formatDiagnosticsWithColorAndContext(declarationDiagnostics, { getCurrentDirectory: ts.sys.getCurrentDirectory, getCanonicalFileName: (name) => name, getNewLine: () => '\n' })}`
	);
console.info('Verified published diagnostics and cross-validation declarations.');

const runtime = await import('../dist/index.js');
for (const name of [
	'diagnoseDataset',
	'holdoutValidate',
	'rocCurve',
	'precisionRecallCurve',
	'oneVsRestCurves',
	'calibrationCurve',
	'confusionMatrix',
	'binaryThresholdSweep',
	'evaluateClassifier',
	'rocAucScore',
	'stratifiedTrainTestSplit'
]) {
	if (typeof (runtime as Record<string, unknown>)[name] !== 'function')
		throw new Error(`Published runtime is missing ${name}.`);
}

// Compile the documented examples as separate consumer modules against the emitted declarations.
const guideDiagnostics = compileGuideExamples('.', { kind: 'package' });
if (guideDiagnostics)
	throw new Error(
		`Documented examples do not compile against dist/index.d.ts:\n${guideDiagnostics}`
	);
console.info('Verified documented examples compile against the emitted declarations.');

// Bundled runtime files may contain an error string that mentions a `numpy-ts` import example.
// Match actual top-level module declarations instead of arbitrary occurrences in string literals.
const runtimePattern = /^\s*import\s+[^;\n]*?\s+from\s*['"]numpy-ts(?:\/[^'"]*)?['"]/m;
for await (const path of new Bun.Glob('**/*.js').scan({ cwd: 'dist' })) {
	const source = await Bun.file(`dist/${path}`).text();
	if (runtimePattern.test(source))
		throw new Error(`Published runtime artifact ${path} has an external numpy-ts import.`);
}

console.info('Verified the published package has no external numpy-ts dependency.');

const linearWasmPath = `dist/wasm/${MODEL_WASM_MODULES['linear-regression']!.artifact}`;
const linearWasmSubpath = `./wasm/${MODEL_WASM_MODULES['linear-regression']!.artifact}`;
if (manifest.exports?.[linearWasmSubpath] !== `./${linearWasmPath}`)
	throw new Error(
		`The LinearRegression WASM module is missing package export ${linearWasmSubpath}.`
	);
const linearWasmFile = Bun.file(linearWasmPath);
if (!(await linearWasmFile.exists()))
	throw new Error(`Missing versioned LinearRegression module ${linearWasmPath}.`);
const linearWasmBytes = await linearWasmFile.bytes();
const linearWasmModule = await WebAssembly.compile(linearWasmBytes);
if (WebAssembly.Module.imports(linearWasmModule).length !== 0)
	throw new Error('LinearRegression WASM must not require external imports.');
const wasmExports = new Set(WebAssembly.Module.exports(linearWasmModule).map(({ name }) => name));
for (const name of [
	'abi_version',
	'linear_ols_statistics',
	'linear_ols_solve',
	'linear_qr_partial',
	'linear_qr_solve',
	'linear_optimizer_update',
	'linear_gradient',
	'linear_predict'
]) {
	if (!wasmExports.has(name)) throw new Error(`LinearRegression WASM module is missing ${name}.`);
}
const { instance } = await WebAssembly.instantiate(linearWasmBytes);
const abiVersion = (instance.exports.abi_version as () => number)();
if (abiVersion !== 2)
	throw new Error(`Expected LinearRegression WASM ABI 2, received ${abiVersion}.`);
console.info('Verified the versioned LinearRegression WASM module exports.');

const logisticWasmPath = `dist/wasm/${MODEL_WASM_MODULES['logistic-regression']!.artifact}`;
const logisticWasmSubpath = `./wasm/${MODEL_WASM_MODULES['logistic-regression']!.artifact}`;
if (manifest.exports?.[logisticWasmSubpath] !== `./${logisticWasmPath}`)
	throw new Error(
		`The LogisticRegression WASM module is missing package export ${logisticWasmSubpath}.`
	);
const logisticWasmBytes = await Bun.file(logisticWasmPath).bytes();
const logisticWasmModule = await WebAssembly.compile(logisticWasmBytes);
if (WebAssembly.Module.imports(logisticWasmModule).length !== 0)
	throw new Error('LogisticRegression WASM must not require external imports.');
const logisticExports = new Set(
	WebAssembly.Module.exports(logisticWasmModule).map(({ name }) => name)
);
for (const name of ['abi_version', 'logistic_gradient', 'logistic_update', 'logistic_predict'])
	if (!logisticExports.has(name))
		throw new Error(`LogisticRegression WASM module is missing ${name}.`);
const logisticInstance = await WebAssembly.instantiate(logisticWasmBytes);
if ((logisticInstance.instance.exports.abi_version as () => number)() !== 1)
	throw new Error('Expected LogisticRegression WASM ABI 1.');
console.info('Verified the versioned LogisticRegression WASM module exports.');
