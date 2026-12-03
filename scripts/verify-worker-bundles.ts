import { MODEL_WASM_MODULES } from '../src/training/model-backends';

const profileRequirements: Record<
	string,
	{ readonly includes: string; readonly excludes: string[] }
> = {
	linear: {
		includes: 'executeLinearTaskThroughWasm',
		excludes: [
			'logisticGradient',
			'mlpGradient',
			'kmeansAssign',
			'pcaCovariance',
			'treeSplitCandidates',
			'prepareKnnShard',
			'naiveBayesStatistics'
		]
	},
	logistic: {
		includes: 'executeLogisticWasmTask',
		excludes: [
			'linearGradient',
			'mlpGradient',
			'kmeansAssign',
			'pcaCovariance',
			'treeSplitCandidates',
			'prepareKnnShard',
			'naiveBayesStatistics',
			'expandPolynomialShard'
		]
	},
	mlp: {
		includes: 'mlpGradient',
		excludes: [
			'linearGradient',
			'logisticGradient',
			'kmeansAssign',
			'pcaCovariance',
			'treeSplitCandidates',
			'prepareKnnShard',
			'naiveBayesStatistics',
			'expandPolynomialShard'
		]
	},
	clustering: {
		includes: 'kmeansAssign',
		excludes: [
			'linearGradient',
			'logisticGradient',
			'mlpGradient',
			'pcaCovariance',
			'treeSplitCandidates',
			'prepareKnnShard',
			'naiveBayesStatistics',
			'expandPolynomialShard'
		]
	},
	pca: {
		includes: 'pcaCovariance',
		excludes: [
			'linearGradient',
			'logisticGradient',
			'mlpGradient',
			'kmeansAssign',
			'treeSplitCandidates',
			'prepareKnnShard',
			'naiveBayesStatistics',
			'expandPolynomialShard'
		]
	},
	tree: {
		includes: 'treeSplitCandidates',
		excludes: [
			'linearGradient',
			'logisticGradient',
			'mlpGradient',
			'kmeansAssign',
			'pcaCovariance',
			'prepareKnnShard',
			'naiveBayesStatistics',
			'expandPolynomialShard'
		]
	},
	neighbors: {
		includes: 'prepareKnnShard',
		excludes: [
			'linearGradient',
			'logisticGradient',
			'mlpGradient',
			'kmeansAssign',
			'pcaCovariance',
			'treeSplitCandidates',
			'naiveBayesStatistics',
			'expandPolynomialShard'
		]
	},
	'naive-bayes': {
		includes: 'naiveBayesStatistics',
		excludes: [
			'linearGradient',
			'logisticGradient',
			'mlpGradient',
			'kmeansAssign',
			'pcaCovariance',
			'treeSplitCandidates',
			'prepareKnnShard',
			'expandPolynomialShard'
		]
	},
	svm: {
		includes: 'executeSVMWorkerTask',
		excludes: [
			'linearGradient',
			'logisticGradient',
			'mlpGradient',
			'kmeansAssign',
			'pcaCovariance',
			'treeSplitCandidates',
			'prepareKnnShard',
			'naiveBayesStatistics',
			'expandPolynomialShard'
		]
	}
};
const profilesUsingSvd = new Set(['linear', 'pca']);

for (const artifact of [
	'dist/training-orchestrator.js',
	'dist/training-orchestrator-dedicated.js',
	'dist/training-worker-probe.js'
]) {
	if (!(await Bun.file(artifact).exists()))
		throw new Error(`Missing worker artifact ${artifact}.`);
}

for (const artifact of [
	'dist/training-orchestrator.js',
	'dist/training-orchestrator-dedicated.js'
]) {
	const contents = await Bun.file(artifact).text();
	if (!contents.includes('diagnostics-result'))
		throw new Error(`Worker artifact ${artifact} is missing the diagnostics lifecycle.`);
	for (const forbidden of [
		'function createTrainingClient',
		'function createTuner',
		'The page closed before the cache request completed.',
		'Holdout tuning requires validation data.'
	])
		if (contents.includes(forbidden))
			throw new Error(
				`Worker artifact ${artifact} includes page-only substring ${forbidden}.`
			);
}

for (const [profile, requirements] of Object.entries(profileRequirements)) {
	const file = Bun.file(`dist/training-worker-${profile}.js`);
	if (!(await file.exists())) throw new Error(`Missing grouped worker artifact for ${profile}.`);
	const contents = await file.text();
	if (!contents.includes(requirements.includes))
		throw new Error(`Worker artifact ${profile} is missing its expected task executor.`);
	const includedUnrelatedTask = requirements.excludes.find((task) => contents.includes(task));
	if (includedUnrelatedTask)
		throw new Error(
			`Worker artifact ${profile} includes unrelated task implementation ${includedUnrelatedTask}.`
		);
	if (profile !== 'svm' && contents.includes('svmModelTransferables'))
		throw new Error(`Worker artifact ${profile} includes SVM-only model transfer code.`);
	if (!profilesUsingSvd.has(profile) && contents.includes('svd.wasm.js'))
		throw new Error(
			`Worker artifact ${profile} includes the unused numpy-ts SVD implementation.`
		);
}

const linearWorker = await Bun.file('dist/training-worker-linear.js').text();
if (
	!linearWorker.includes(MODEL_WASM_MODULES['linear-regression']!.artifact) ||
	!linearWorker.includes('initializeLinearRegressionWasm') ||
	!linearWorker.includes('executeLinearTaskThroughWasm')
)
	throw new Error(
		'Linear worker bundle does not initialize its versioned WASM module and dispatch tasks through it.'
	);

const logisticWorker = await Bun.file('dist/training-worker-logistic.js').text();
if (!logisticWorker.includes(MODEL_WASM_MODULES['logistic-regression']!.artifact))
	throw new Error('Logistic worker bundle does not resolve its versioned WASM module.');

console.info('Verified grouped worker artifacts contain only their task-family handlers.');
