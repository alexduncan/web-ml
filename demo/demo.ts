import {
	diagnostics,
	nestedCrossValidate,
	type NestedCVAlgorithm,
	type NestedCVClassifier,
	type NestedCVRegressor,
	type NestedCrossValidationMetrics,
	type NestedCrossValidationRequest
} from '../index';
import { loadDiabetes, loadIris } from '../test/datasets';
import { models, type Model } from './models';
import { modelMetrics, modelProgress } from './ui';

const OUTER_FOLDS = 5;
const INNER_FOLDS = 5;
const CLASSIFICATION_SEED = 42;
const REGRESSION_SEED = 43;
const SEARCH_TRIALS = 2;

const classificationTraining = document.getElementById('classificationTraining');
const regressionTraining = document.getElementById('regressionTraining');
const pageStatus = document.getElementById('pageStatus');
const pageProgress = document.getElementById('pageProgress');

const cacheButton = document.getElementById('clearCacheItems');
if (cacheButton instanceof HTMLButtonElement) {
	cacheButton.addEventListener('click', () => {});
}

if (
	!(classificationTraining instanceof HTMLElement) ||
	!(regressionTraining instanceof HTMLElement) ||
	!(pageProgress instanceof HTMLProgressElement)
)
	throw new Error('The demo is missing its model result sections.');

const classifiers = models.filter((model) => model.type === 'classifier');
const regressors = models.filter((model) => model.type === 'regressor');
pageProgress.max = models.length;
pageProgress.value = 0;

// Setup diagnostics live UI
const workerTypeEl = document.getElementById('workerType');
const activeWorkersEl = document.getElementById('activeWorkers');
const queuedJobsEl = document.getElementById('queuedJobs');
const memoryUsageEl = document.getElementById('memoryUsage');
const cacheItemsEl = document.getElementById('cacheItems');
const errorsEl = document.getElementById('errors');

let errorCount = 0;
diagnostics.onError((context) => {
	errorCount++;
	if (errorsEl) {
		errorsEl.textContent = `${errorCount} error(s)`;
	}
	console.error(
		`[Diagnostics] Component: ${context.component}, Job: ${context.jobId}`,
		context.error
	);
});

diagnostics.subscribeToStatus(
	(status) => {
		console.log('[diagnostic]', status);

		if (workerTypeEl) {
			workerTypeEl.textContent = status.orchestrator.isSharedWorker
				? 'SharedWorker'
				: 'WebWorker';
		}
		if (activeWorkersEl) {
			activeWorkersEl.textContent = `${status.orchestrator.activeComputeWorkers} / ${status.hardwareConcurrency}`;
		}
		if (queuedJobsEl) {
			queuedJobsEl.textContent = String(status.orchestrator.queuedJobs);
		}
		if (memoryUsageEl) {
			const mb = (status.memory.managedBufferBytes / (1024 * 1024)).toFixed(2);
			memoryUsageEl.textContent = `${mb} MB`;
		}
		if (cacheItemsEl) {
			const weights = status.cache.weights;
			cacheItemsEl.textContent = `${weights.items}`;
		}
	},
	{ throttleMs: 250 }
);

for (const model of classifiers) {
	const [container, progress] = modelProgress(model);
	classificationTraining.appendChild(container);
}

for (const model of regressors) {
	const [container] = modelProgress(model);
	regressionTraining.appendChild(container);
}

const iris = loadIris();
const irisFeatures = iris.data.data.slice();
const irisTargets = iris.target.data.slice();
const irisClassLabels = [...new Set(iris.targetLabels)];
const irisFeatureCount = iris.data.shape[1] ?? 0;

const diabetes = loadDiabetes();
const diabetesFeatures = diabetes.data.data.slice();
const diabetesTargets = diabetes.target.data.slice();
const diabetesFeatureCount = diabetes.data.shape[1] ?? 0;

void runModelsSequentially();

async function runModelsSequentially(): Promise<void> {
	for (const [index, model] of models.entries()) {
		if (pageStatus)
			pageStatus.textContent = `Running ${model.name} (${index + 1}/${models.length})…`;
		await runModel(model);
		if (pageProgress && pageProgress instanceof HTMLProgressElement) {
			pageProgress.value = index + 1;
		}
	}
	if (pageStatus) {
		const failedCount = models.filter(
			(model) => model.container?.dataset.state === 'failed'
		).length;
		pageStatus.textContent = failedCount
			? `${failedCount} model run${failedCount === 1 ? '' : 's'} failed. See the model cards for details.`
			: 'All nested cross-validation runs are complete.';
	}
}

async function runModel(model: Model): Promise<void> {
	const progress = model.progress!;
	const status = model.status!;
	let progressTask: Promise<void> = Promise.resolve();

	try {
		const seed = model.type === 'classifier' ? CLASSIFICATION_SEED : REGRESSION_SEED;
		const request = createRequest(model, seed);
		status.textContent = `Running ${OUTER_FOLDS} outer folds with ${INNER_FOLDS} inner folds…`;

		const run = nestedCrossValidate(request, {});
		progressTask = (async () => {
			for await (const event of run.events) {
				if (event.type === 'outer-fold-start') {
					status.textContent = `Tuning outer fold ${event.foldIndex + 1}/${event.foldCount}…`;
				} else if (event.type === 'inner-progress') {
					const inner = event.event;
					if (inner.type === 'tuning-progress' && inner.totalTrials > 0) {
						const foldFraction = inner.trialsCompleted / inner.totalTrials;
						progress.value = ((event.foldIndex + foldFraction) / OUTER_FOLDS) * 100;
					}
				} else if (event.type === 'outer-fold-complete') {
					progress.value = ((event.foldIndex + 1) / OUTER_FOLDS) * 100;
					status.textContent = `Completed outer fold ${event.foldIndex + 1}/${OUTER_FOLDS}.`;
				} else if (event.type === 'failed') {
					status.textContent = `Failed (${event.error.code}): ${event.error.message}`;
					model.container!.dataset.state = 'failed';
				} else if (event.type === 'cancelled') {
					status.textContent = 'Cancelled.';
					model.container!.dataset.state = 'failed';
				}
			}
		})();

		const result = await run.result;
		const { durationMs } = await run.trainingMetrics;
		await progressTask;
		if (!result.metrics)
			throw new Error('The run completed without returning the requested metrics.');
		progress.value = 100;
		model.container!.dataset.state = 'complete';
		const metricSummary = displayMetricValues(result.metrics);
		const headline = model.type === 'classifier' ? 'accuracy' : 'R²';
		const headlineScore =
			result.metrics.task === 'regression' ? result.metrics.r2 : result.metrics.accuracy;
		status.textContent = `Complete · ${headline} ${formatScore(headlineScore)} · ${formatScore(durationMs / 1000)} seconds`;
		modelMetrics(model.container!, {
			...metricSummary,
			'duration seconds': durationMs / 1000
		});
	} catch (error) {
		await progressTask.catch(() => undefined);
		model.container!.dataset.state = 'failed';
		status.textContent = `Failed: ${error instanceof Error ? error.message : String(error)}`;
		console.error(`Nested cross-validation failed for ${model.name}:`, error);
	}
}

function createRequest(
	model: Model,
	seed: number
): NestedCrossValidationRequest<NestedCVAlgorithm> {
	if (model.type === 'classifier') {
		const sampleCount = model.binaryIrisOnly ? 100 : irisTargets.length;
		const request = {
			algorithm: model.algorithm as NestedCVClassifier,
			features: model.binaryIrisOnly
				? irisFeatures.slice(0, sampleCount * irisFeatureCount)
				: irisFeatures,
			targets: model.binaryIrisOnly ? irisTargets.slice(0, sampleCount) : irisTargets,
			sampleCount,
			featureCount: irisFeatureCount,
			targetCount: 1,
			outerFolds: OUTER_FOLDS,
			innerFolds: INNER_FOLDS,
			searchSpace: model.searchSpace,
			baseOptions: model.baseOptions,
			scoring: 'accuracy' as const,
			strategy: { kind: 'random-search' as const, nTrials: SEARCH_TRIALS, randomState: seed },
			classLabels: model.binaryIrisOnly ? irisClassLabels.slice(0, 2) : irisClassLabels,
			randomState: seed,
			maxWorkers: 2,
			includeMetrics: true
		};
		return request as NestedCrossValidationRequest<NestedCVAlgorithm>;
	}

	const request = {
		algorithm: model.algorithm as NestedCVRegressor,
		features: diabetesFeatures,
		targets: diabetesTargets,
		sampleCount: diabetesTargets.length,
		featureCount: diabetesFeatureCount,
		targetCount: 1,
		outerFolds: OUTER_FOLDS,
		innerFolds: INNER_FOLDS,
		searchSpace: model.searchSpace,
		baseOptions: model.baseOptions,
		scoring: 'r2' as const,
		strategy: { kind: 'random-search' as const, nTrials: SEARCH_TRIALS, randomState: seed },
		randomState: seed,
		maxWorkers: 2,
		includeMetrics: true
	};
	return request as NestedCrossValidationRequest<NestedCVAlgorithm>;
}

function displayMetricValues(
	metrics: NestedCrossValidationMetrics<NestedCVAlgorithm>
): Record<string, number> {
	if (metrics.task !== 'regression')
		return {
			Accuracy: metrics.accuracy,
			Precision: metrics.precision,
			Recall: metrics.recall,
			F1: metrics.f1,
			...(metrics.logLoss.available ? { 'Logarithmic Loss': metrics.logLoss.value } : {})
		};
	return {
		R2: metrics.r2,
		'Mean Absolute Error': metrics.meanAbsoluteError,
		'Mean Squared Error': metrics.meanSquaredError,
		'Root Mean Squared Error': metrics.rootMeanSquaredError,
		...(metrics.rootMeanSquaredLogarithmicError.available
			? {
					'Root Mean Squared Logarithmic Error':
						metrics.rootMeanSquaredLogarithmicError.value
				}
			: {})
	};
}

function formatScore(value: number): string {
	return Number.isFinite(value) ? value.toFixed(3) : 'not available';
}
